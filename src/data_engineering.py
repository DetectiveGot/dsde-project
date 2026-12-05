"""Manage the persistent DuckLake catalog and transform its Bronze, Silver, and Gold data."""

import argparse
from contextlib import contextmanager
from datetime import date, datetime, timezone
import hashlib
import io
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa

from src._common import INVENTORY_DIR, RAW_DIR, ROOT, file_digest, run_stage, write_atomic, write_csv, write_json
from src.data_analysis import (
    COARSE_CLASSES_SQL, DEFAULT_OUTPUT, HOUR_KEY, RELATIONSHIP_TABLES, relationship_queries, write_gzip_csv,
)
from src.data_extraction import EXTERNAL_DIR, parse_calendar, road_records, verified_response, weather_records
from src.spatial_analysis import assign_camera_roads, camera_metadata, normalized_road, road_crosswalk


# 1. Catalog initialization

LAKE_DIR = ROOT / "data/lakehouse"
CATALOG = "cctv"
LAYERS = ("bronze", "silver", "gold")


def identifier(name):
    return '"' + name.replace('"', '""') + '"'


def open_lake(directory=LAKE_DIR, *, create=False):
    from pyducklake import Catalog

    directory = Path(directory).resolve()
    protected = (RAW_DIR.resolve(), (ROOT / "BKK_CCTV").resolve())
    if create and any(directory.is_relative_to(path) for path in protected):
        raise ValueError("The DuckLake must be outside the official raw and reference directories.")
    catalog_file = directory / "catalog.ducklake"
    if not create and not catalog_file.is_file():
        raise FileNotFoundError(f"No DuckLake catalog at {catalog_file}. Run the pipeline first.")
    directory.mkdir(parents=True, exist_ok=True)
    lake = Catalog(CATALOG, catalog_file.as_posix().replace("'", "''"),
                   data_path=(directory / "parquet").as_posix() + "/")
    if create:
        for layer in LAYERS:
            if not lake.namespace_exists(layer):
                with lake.begin_transaction():
                    lake.set_commit_message(f"Create {layer} namespace", author="cctv-pipeline")
                    lake.create_namespace(layer)
    return lake


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


@contextmanager
def commit(lake, message):
    with lake.begin_transaction():
        lake.set_commit_message(message, author="cctv-pipeline")
        yield lake.connection


def stage_is_current(lake, layer, version, tables, state="build_state"):
    return (lake.table_exists((layer, state)) and
            all(lake.table_exists((layer, name)) for name in tables) and
            lake.connection.execute(f"SELECT fingerprint FROM cctv.{layer}.{state}").fetchone() == (version,))


# 2. Table schemas and namespaces

EXTERNAL = {
    "osm_ways": ("openstreetmap", "raw.json"),
    "weather_hours": ("open_meteo", "raw.json"),
    "holiday_entries": ("bank_of_thailand", "raw.pdf"),
}


INFERENCE_EXPORTS = {
    "image_results": "image_results.csv",
    "image_counts": "image_counts.csv",
    "detections": "detections.csv",
    "rejected_images": "rejected_images.csv",
}


LEDGER_SCHEMA = pa.schema([
    ("source_name", pa.string()), ("source_file", pa.string()), ("source_sha256", pa.string()),
    ("ingested_at", pa.timestamp("us", tz="UTC")), ("provenance", pa.string()), ("source_kind", pa.string()),
])


SILVER_TABLES = ("cameras", "images", "inference_results", "detections", "roads", "weather", "holidays",
          "camera_roads", "rejected_records", "duplicate_records", "validation_results")


CHECKED_SOURCES = {
    "cameras": "cctv_metadata", "images": "image_inventory", "inference_results": "image_results",
    "detections": "detections", "roads": "osm_ways", "weather": "weather_hours", "holidays": "holiday_entries",
}


REVIEWED_ROADS = ROOT / "docs/reviewed_roads.csv"


GOLD_TABLES = ("camera_hour", "vehicle_composition", "road_statistics", "hourly_statistics",
          "daily_statistics") + RELATIONSHIP_TABLES


QUALITY_SCHEMA = pa.schema([
    ("layer", pa.string()), ("table_name", pa.string()), ("metric", pa.string()),
    ("column_name", pa.string()), ("value", pa.float64()), ("denominator", pa.int64()), ("detail", pa.string()),
])


def replace(lake, layer, table, query):
    """Replace rows without discarding DuckLake table identity or historical versions."""
    target = lake.fully_qualified_name(layer, table)
    sql = lake.connection
    if lake.table_exists((layer, table)):
        sql.execute(f"DELETE FROM {target}")
        sql.execute(f"INSERT INTO {target} BY NAME {query}")
    else:
        sql.execute(f"CREATE TABLE {target} AS {query}")


def save_stage(lake, layer, version, state="build_state"):
    lake.connection.execute("CREATE OR REPLACE TEMP TABLE stage_fingerprint AS SELECT ? AS fingerprint", [version])
    replace(lake, layer, state, "SELECT * FROM stage_fingerprint")


# 3. Bronze ingestion

def bronze_sources(metadata, work):
    records = [
        ("cctv_metadata", "raw/cctv_info.csv", metadata, "official CSV", metadata),
        ("image_inventory", "inventory/manifest.csv", work / "inventory/manifest.csv",
         "complete archive inventory", work / "inventory/inventory.json"),
    ]
    for name, filename in INFERENCE_EXPORTS.items():
        records.append((name, "inference/" + filename, work / "inference" / filename,
                        "saved independent inference export after filtering", work / "inference/run.json"))
    for name, (provider, filename) in EXTERNAL.items():
        records.append((name, f"external/{provider}/{filename}", work / "external" / provider / filename,
                        "verified provider response", work / "external" / provider / "provenance.json"))
    return records


def external_records(name, payload):
    if name == "osm_ways":
        return json.loads(payload)["elements"]
    if name == "weather_hours":
        hourly = json.loads(payload)["hourly"]
        return [dict(zip(hourly, values)) for values in zip(*hourly.values(), strict=True)]
    from pypdf import PdfReader

    text = "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(payload)).pages)
    return parse_calendar(text).to_dict("records")


def append_bronze(lake, table, arrow):
    sql = lake.connection
    sql.register("incoming_bronze", arrow)
    try:
        if not lake.table_exists(("bronze", table)):
            sql.execute(f"CREATE TABLE cctv.bronze.{table} AS SELECT * FROM incoming_bronze LIMIT 0")
        if arrow.num_rows:
            lake.load_table(("bronze", table)).append(arrow)
    finally:
        sql.unregister("incoming_bronze")


def ingest_bronze(lake, metadata, work):
    files = bronze_sources(metadata, work)
    active = {name: file_digest(path) for name, _, path, _, _ in files}
    sql = lake.connection
    if lake.table_exists(("bronze", "source_files")):
        existing = set(sql.execute("SELECT source_name, source_sha256 FROM cctv.bronze.source_files").fetchall())
        current = dict(sql.execute("SELECT source_name, source_sha256 FROM cctv.bronze.active_sources").fetchall())
        if active == current:
            return False
    else:
        existing = set()
    with commit(lake, "Bronze source revisions"):
        entries = []
        for name, logical_path, path, kind, receipt in files:
            digest = active[name]
            if (name, digest) in existing:
                continue
            provenance = {"origin": kind} if receipt == path else json.loads(receipt.read_text(encoding="utf-8"))
            seen = datetime.now(timezone.utc)
            entries.append((name, logical_path, digest, seen, json.dumps(provenance, default=str), kind))
            if name in EXTERNAL:
                payload = path.read_bytes()
                if provenance["sha256"] != digest:
                    raise ValueError(f"{logical_path} disagrees with its provider receipt.")
                append_bronze(lake, "external_payloads", pa.table({
                    "source_name": [name], "source_sha256": [digest], "payload": pa.array([payload], type=pa.binary()),
                }))
                records = external_records(name, payload)
                arrow = pa.table({
                    "source_sha256": pa.array([digest] * len(records), type=pa.string()),
                    "source_row": pa.array(range(1, len(records) + 1), type=pa.int64()),
                    "record": pa.array([json.dumps(row, default=str) for row in records], type=pa.string()),
                })
            else:
                arrow = sql.execute("""
                    SELECT ?::VARCHAR AS source_sha256, row_number() OVER () AS source_row, to_json(row_data)::VARCHAR AS record
                    FROM read_csv(?, header=true, all_varchar=true, null_padding=true, parallel=false) row_data
                """, [digest, str(path)]).to_arrow_table()
            append_bronze(lake, name, arrow)
        ledger = pa.Table.from_pylist([dict(zip(LEDGER_SCHEMA.names, row)) for row in entries], schema=LEDGER_SCHEMA)
        append_bronze(lake, "source_files", ledger)
        sql.register("active_bronze_sources", pa.table({"source_name": list(active), "source_sha256": list(active.values())}))
        try:
            replace(lake, "bronze", "active_sources", "SELECT * FROM active_bronze_sources")
        finally:
            sql.unregister("active_bronze_sources")
    return True


def active_rows(name):
    return (f"SELECT source_row, record::JSON AS record FROM cctv.bronze.{name} "
            f"WHERE source_sha256 = (SELECT source_sha256 FROM cctv.bronze.active_sources WHERE source_name = '{name}')")


# 4. Silver transformation

def candidates(sql, name, projection, *, keys, reference="", invalid="FALSE", foreign="FALSE"):
    """Classify every active source row before retaining clean rows."""
    query = f"""
        CREATE OR REPLACE TEMP TABLE candidate_{name} AS
        WITH typed AS (SELECT source_row, {projection} FROM ({active_rows(CHECKED_SOURCES[name])})),
        checked AS (
            SELECT typed.*, coalesce(({invalid}), TRUE) AS invalid,
                   coalesce(({foreign}), TRUE) AS bad_reference
            FROM typed {reference}
        ),
        numbered AS (
            SELECT *, row_number() OVER (PARTITION BY {keys}
                  ORDER BY invalid OR bad_reference, source_row) AS key_order
            FROM checked
        )
        SELECT * EXCLUDE(invalid, bad_reference, key_order),
               CASE WHEN bad_reference THEN 'foreign_key'
                    WHEN invalid THEN 'invalid_fields'
                    WHEN key_order > 1 THEN 'duplicate_key' END AS issue
        FROM numbered
    """
    sql.execute(query)


def entity_checks(lake):
    sql = lake.connection
    candidates(sql, "cameras", """
          nullif(trim(record->>'camera_id'), '') AS camera_id,
          nullif(trim(record->>'location'), '') AS location_th,
          CASE WHEN lower(trim(record->>'location_en')) NOT IN ('', '0', 'connect bmacctv')
               THEN trim(record->>'location_en') END AS location_en,
          CASE WHEN lower(trim(record->>'location_detail_en')) NOT IN ('', '0', 'connect bmacctv')
               THEN trim(record->>'location_detail_en') END AS location_detail_en,
          try_cast(record->>'latitude' AS DOUBLE) AS latitude,
          try_cast(record->>'longitude' AS DOUBLE) AS longitude,
          CASE WHEN regexp_full_match(trim(record->>'image_count'), '[0-9]+')
               THEN try_cast(record->>'image_count' AS BIGINT) END AS declared_images
    """, keys="camera_id", invalid="""NOT (regexp_full_match(camera_id, '[0-9]+') AND
        latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180 AND declared_images >= 0)""")
    sql.execute("""
        CREATE OR REPLACE TEMP TABLE clean_cameras AS
        SELECT * EXCLUDE(issue), coalesce(location_en, location_th, 'Camera ' || camera_id) AS camera_name
        FROM candidate_cameras WHERE issue IS NULL
    """)
    candidates(sql, "images", """
          nullif(record->>'path', '') AS path, record->>'camera_id' AS camera_id,
          try_cast(record->>'timestamp' AS TIMESTAMPTZ) AS captured_at,
          record->>'decode_status' AS decode_status, record->>'quality_status' AS quality_status,
          nullif(record->>'reject_reason','') AS reject_reason,
          try_cast(record->>'width' AS INTEGER) AS width, try_cast(record->>'height' AS INTEGER) AS height,
          try_cast(record->>'size_bytes' AS BIGINT) AS size_bytes,
          nullif(record->>'sha256','') AS sha256, nullif(record->>'decoded_sha256','') AS decoded_sha256,
          try_cast(record->>'mean_luminance' AS DOUBLE) AS mean_luminance,
          nullif(record->>'duplicate_of','') AS duplicate_of
    """, keys="path", reference="LEFT JOIN clean_cameras c ON typed.camera_id = c.camera_id",
        foreign="c.camera_id IS NULL", invalid="""NOT (
            regexp_full_match(typed.path, '[0-9]+/[^/]+') AND split_part(typed.path,'/',1)=typed.camera_id
            AND (quality_status = 'rejected' AND reject_reason IS NOT NULL OR
                 quality_status IN ('usable','low_light') AND captured_at IS NOT NULL
                 AND width > 0 AND height > 0 AND decode_status = 'ok'))""")
    replace(lake, "silver", "images", """
        SELECT * EXCLUDE(issue), timezone('Asia/Bangkok', captured_at) AS bangkok_time,
               timezone('Asia/Bangkok', captured_at)::DATE AS date,
               hour(timezone('Asia/Bangkok', captured_at)) AS hour
        FROM candidate_images WHERE issue IS NULL
    """)
    candidates(sql, "inference_results", """
          record->>'path' AS path, record->>'camera_id' AS camera_id,
          try_cast(record->>'timestamp' AS TIMESTAMPTZ) AS captured_at, record->>'status' AS status,
          nullif(record->>'reason','') AS reason, try_cast(record->>'n_vehicles_clean' AS BIGINT) AS reported_detections,
          try_cast(record->>'discarded_boxes' AS BIGINT) AS discarded_boxes
    """, keys="path", reference="LEFT JOIN cctv.silver.images i ON typed.path = i.path",
        foreign="""i.path IS NULL OR typed.camera_id IS DISTINCT FROM i.camera_id
                   OR typed.captured_at IS DISTINCT FROM i.captured_at""",
        invalid="""NOT (status = 'analyzed' AND quality_status <> 'rejected' AND reported_detections >= 0
              OR status = 'rejected' AND quality_status = 'rejected' AND reason IS NOT DISTINCT FROM reject_reason
              OR status = 'inference_error' AND quality_status <> 'rejected')""")
    replace(lake, "silver", "inference_results", "SELECT * EXCLUDE(issue) FROM candidate_inference_results WHERE issue IS NULL")
    candidates(sql, "detections", """
          record->>'path' AS path, record->>'camera_id' AS camera_id,
          try_cast(record->>'timestamp' AS TIMESTAMPTZ) AS captured_at, record->>'class_name' AS class_name,
          try_cast(record->>'conf' AS DOUBLE) AS conf, try_cast(record->>'x1' AS DOUBLE) AS x1,
          try_cast(record->>'y1' AS DOUBLE) AS y1, try_cast(record->>'x2' AS DOUBLE) AS x2,
          try_cast(record->>'y2' AS DOUBLE) AS y2
    """, keys="path, class_name, conf, x1, y1, x2, y2",
        reference="""LEFT JOIN cctv.silver.images i ON typed.path=i.path
                     LEFT JOIN cctv.silver.inference_results r ON typed.path=r.path""",
        foreign="""i.path IS NULL OR r.path IS NULL OR r.status <> 'analyzed' OR
                   typed.camera_id IS DISTINCT FROM i.camera_id OR typed.captured_at IS DISTINCT FROM i.captured_at""",
        invalid="""NOT (class_name IN ('car','motorcycle','truck','bus') AND conf BETWEEN 0 AND 1 AND
                   x1 >= 0 AND x1 < x2 AND x2 <= i.width AND y1 >= 0 AND y1 < y2 AND y2 <= i.height)""")
    replace(lake, "silver", "detections", "SELECT * EXCLUDE(issue) FROM candidate_detections WHERE issue IS NULL")


def external_checks(lake):
    sql = lake.connection
    candidates(sql, "roads", """
        try_cast(record->>'id' AS BIGINT) AS osm_way_id, record->>'type' AS way_type,
        nullif(record->>'$.tags.name','') AS name, nullif(record->>'$.tags."name:en"','') AS name_en,
        nullif(record->>'$.tags."name:th"','') AS name_th, nullif(record->>'$.tags.alt_name','') AS alt_name,
        nullif(record->>'$.tags.highway','') AS highway, (record->'geometry')::VARCHAR AS geometry_json,
        try_cast(record->'geometry' AS STRUCT(lat DOUBLE, lon DOUBLE)[]) AS geometry
    """, keys="osm_way_id", invalid="""NOT (osm_way_id > 0 AND way_type = 'way' AND name IS NOT NULL
         AND highway IS NOT NULL AND len(geometry) >= 2 AND len(list_filter(geometry,
             point -> NOT coalesce(point.lat BETWEEN -90 AND 90 AND point.lon BETWEEN -180 AND 180, FALSE))) = 0)""")
    candidates(sql, "weather", """
        try_cast(record->>'time' AS TIMESTAMP) AS bangkok_time,
        try_cast(record->>'temperature_2m' AS DOUBLE) AS temperature_2m,
        try_cast(record->>'precipitation' AS DOUBLE) AS precipitation,
        try_cast(record->>'cloud_cover' AS DOUBLE) AS cloud_cover,
        record->>'temperature_2m' AS raw_temperature, record->>'precipitation' AS raw_precipitation,
        record->>'cloud_cover' AS raw_cloud_cover
    """, keys="bangkok_time", invalid="""bangkok_time IS NULL OR bangkok_time <> date_trunc('hour', bangkok_time)
         OR (raw_temperature IS NOT NULL AND NOT coalesce(isfinite(temperature_2m), FALSE))
         OR (raw_precipitation IS NOT NULL AND NOT coalesce(isfinite(precipitation) AND precipitation >= 0, FALSE))
         OR (raw_cloud_cover IS NOT NULL AND NOT coalesce(cloud_cover BETWEEN 0 AND 100, FALSE))""")
    candidates(sql, "holidays", """
        try_cast(record->>'entry' AS INTEGER) AS entry,
        try_cast(record->>'date' AS DATE) AS date,
        nullif(trim(record->>'name'),'') AS name
    """, keys="date", invalid="NOT (entry > 0 AND year(date) = 2026 AND name IS NOT NULL)")
    replace(lake, "silver", "roads", "SELECT * EXCLUDE(issue, geometry, way_type) FROM candidate_roads WHERE issue IS NULL")
    replace(lake, "silver", "weather", """
        SELECT * EXCLUDE(issue, raw_temperature, raw_precipitation, raw_cloud_cover),
               bangkok_time::DATE AS date, hour(bangkok_time) AS hour
        FROM candidate_weather WHERE issue IS NULL
    """)
    replace(lake, "silver", "holidays", "SELECT * EXCLUDE(issue) FROM candidate_holidays WHERE issue IS NULL")


def assign_roads(lake, reviews):
    sql = lake.connection
    source = sql.sql("SELECT * FROM clean_cameras").df()
    if source.empty:
        raise ValueError("No valid camera metadata survived Silver validation.")
    official = assign_camera_roads(source)
    cameras = assign_camera_roads(source, reviews, restrict_to_scope=True)
    relation = sql.sql("SELECT * EXCLUDE(source_row) FROM cctv.silver.roads")
    ways = [dict(zip(relation.columns, row)) for row in relation.fetchall()]
    for way in ways:
        way["geometry"] = [(p["lat"], p["lon"]) for p in json.loads(way.pop("geometry_json"))]
        for field in ("name_en", "name_th", "alt_name"):
            way[field] = way[field] or ""
    crosswalk = road_crosswalk(cameras, ways)
    crosswalk["reviewed_road_label"] = cameras["road"].where(cameras["road_source"].eq("Road override"))
    crosswalk["official_road_label"] = crosswalk["camera_id"].map(official.set_index("camera_id")["road"])
    crosswalk["osm_way_id"] = crosswalk["osm_way_id"].astype("Int64")
    sql.register("camera_road_labels", cameras)
    sql.register("confirmed_road_crosswalk", crosswalk)
    try:
        replace(lake, "silver", "cameras", "SELECT * FROM camera_road_labels")
        replace(lake, "silver", "camera_roads", "SELECT * FROM confirmed_road_crosswalk")
    finally:
        sql.unregister("camera_road_labels")
        sql.unregister("confirmed_road_crosswalk")


# 5. Silver validation

def validation_tables(lake):
    invalid = [f"SELECT '{name}' AS source_table, source_row, issue AS reason FROM candidate_{name} WHERE issue IS NOT NULL"
               for name in CHECKED_SOURCES]
    invalid.append("""SELECT 'images', source_row, reject_reason FROM cctv.silver.images
                      WHERE quality_status = 'rejected'""")
    replace(lake, "silver", "rejected_records", " UNION ALL ".join(invalid))
    replace(lake, "silver", "duplicate_records", """
        SELECT r.*, i.path, i.duplicate_of FROM cctv.silver.rejected_records r
        LEFT JOIN cctv.silver.images i ON r.source_table = 'images' AND r.source_row = i.source_row
        WHERE r.reason LIKE 'duplicate%'
    """)
    keys = {"cameras": "camera_id", "images": "path", "inference_results": "path",
            "detections": "source_row", "roads": "osm_way_id", "weather": "date, hour",
            "holidays": "date", "camera_roads": "camera_id"}
    checks = [
        f"""SELECT 'primary_key' AS check_name, '{name}' AS table_name, count(*) AS violations
            FROM (SELECT {key} FROM cctv.silver.{name} GROUP BY {key} HAVING count(*) > 1
                  OR {' OR '.join(f'{field.strip()} IS NULL' for field in key.split(','))})"""
        for name, key in keys.items()
    ]
    for name, key, reference, reference_key in (
        ("images", "camera_id", "cameras", "camera_id"), ("detections", "path", "images", "path"),
        ("images", "duplicate_of", "images", "path"), ("detections", "camera_id", "cameras", "camera_id"),
        ("inference_results", "path", "images", "path"), ("camera_roads", "camera_id", "cameras", "camera_id"),
        ("camera_roads", "osm_way_id", "roads", "osm_way_id"),
    ):
        checks.append(f"""SELECT 'foreign_key', '{name}.{key}', count(*) FROM cctv.silver.{name} s
                          WHERE s.{key} IS NOT NULL AND NOT EXISTS
                              (SELECT 1 FROM cctv.silver.{reference} r WHERE r.{reference_key}=s.{key})""")
    replace(lake, "silver", "validation_results", " UNION ALL ".join(checks))
    if lake.connection.execute("SELECT count(*) FROM cctv.silver.validation_results WHERE violations > 0").fetchone()[0]:
        raise ValueError("Silver failed its logical primary or foreign key constraints.")


def build_silver(lake, reviews=REVIEWED_ROADS):
    active = lake.connection.execute("SELECT * FROM cctv.bronze.active_sources ORDER BY source_name").fetchall()
    version = signature([2, active, file_digest(reviews) if reviews else None])
    if stage_is_current(lake, "silver", version, SILVER_TABLES):
        return False
    with commit(lake, "Silver validated source records"):
        entity_checks(lake)
        external_checks(lake)
        assign_roads(lake, reviews)
        validation_tables(lake)
        save_stage(lake, "silver", version)
    return True


# 6. Gold aggregation and enrichment

def camera_hours(lake):
    replace(lake, "gold", "camera_hour", """
        WITH bounds AS (
            SELECT min(date)::TIMESTAMP AS first_day, max(date)::TIMESTAMP AS last_day FROM cctv.silver.images
        ), calendar AS (
            SELECT day::DATE AS date FROM bounds, generate_series(first_day,last_day,INTERVAL 1 DAY) t(day)
        ), grid AS (
            SELECT c.camera_id, d.date, h.hour FROM cctv.silver.cameras c CROSS JOIN calendar d
            CROSS JOIN range(24) h(hour)
        ), boxes AS (
            SELECT path, count(*) AS vehicles, count(*) FILTER (class_name='car') AS cars,
                   count(*) FILTER (class_name='motorcycle') AS motorcycles,
                   count(*) FILTER (class_name='truck') AS trucks, count(*) FILTER (class_name='bus') AS buses
            FROM cctv.silver.detections GROUP BY path
        ), counts AS (
            SELECT i.camera_id, i.date, i.hour, count(*) AS raw_images,
                   count(*) FILTER (i.quality_status='rejected') AS rejected_images,
                   count(*) FILTER (r.status='inference_error') AS inference_errors,
                   count(*) FILTER (i.quality_status <> 'rejected' AND r.path IS NULL) AS missing_inference_images,
                   count(*) FILTER (r.status='analyzed') AS images,
                   count(*) FILTER (r.status='analyzed' AND b.path IS NULL) AS zero_vehicle_images,
                   sum(b.vehicles)::BIGINT AS vehicles, sum(b.cars)::BIGINT AS cars,
                   sum(b.motorcycles)::BIGINT AS motorcycles, sum(b.trucks)::BIGINT AS trucks,
                   sum(b.buses)::BIGINT AS buses
            FROM cctv.silver.images i LEFT JOIN cctv.silver.inference_results r USING(path)
            LEFT JOIN boxes b USING(path)
            WHERE i.captured_at IS NOT NULL GROUP BY i.camera_id,i.date,i.hour
        )
        SELECT g.camera_id, g.date::VARCHAR AS date, g.hour, c.camera_name, c.location_detail_en,
               c.road, c.road_source, c.latitude, c.longitude, 'independent_full' AS dataset_version,
               coalesce(n.images,0) AS images, coalesce(n.raw_images,0) AS raw_images,
               coalesce(n.rejected_images,0) AS rejected_images, coalesce(n.inference_errors,0) AS inference_errors,
               coalesce(n.missing_inference_images,0) AS missing_inference_images,
               coalesce(n.zero_vehicle_images,0) AS zero_vehicle_images, coalesce(n.vehicles,0) AS vehicles,
               coalesce(n.cars,0) AS "yolo:Car", coalesce(n.motorcycles,0) AS "yolo:Motorcycle",
               coalesce(n.trucks,0) AS "yolo:Truck", coalesce(n.buses,0) AS "yolo:Bus",
               coalesce(n.cars,0) AS "detail:Car (YOLO)", coalesce(n.motorcycles,0) AS "detail:Motorcycle (YOLO)",
               coalesce(n.trucks,0) AS "detail:Truck (YOLO)", coalesce(n.buses,0) AS "detail:Bus (YOLO)",
               0::BIGINT AS accepted_labels, 0::BIGINT AS classifier_rows, w.precipitation, w.temperature_2m,
               w.cloud_cover, CASE WHEN year(g.date)=2026 THEN h.date IS NOT NULL END AS financial_holiday,
               x.* EXCLUDE(camera_id)
        FROM grid g JOIN cctv.silver.cameras c USING(camera_id) LEFT JOIN counts n USING(camera_id,date,hour)
        LEFT JOIN cctv.silver.camera_roads x USING(camera_id) LEFT JOIN cctv.silver.weather w ON w.date=g.date AND w.hour=g.hour
        LEFT JOIN cctv.silver.holidays h ON h.date=g.date
    """)
    sql = lake.connection
    grain, expected, actual = sql.execute("""
        SELECT count(DISTINCT (camera_id,date,hour)),
               (SELECT count(*) FROM cctv.silver.cameras) * count(DISTINCT date) * 24, count(*)
        FROM cctv.gold.camera_hour
    """).fetchone()
    if not actual or actual != grain or actual != expected:
        raise ValueError("Gold camera-hour join changed the expected grid cardinality.")


def build_gold(lake):
    silver = lake.connection.execute("SELECT fingerprint FROM cctv.silver.build_state").fetchone()[0]
    version = signature([1, silver])
    if stage_is_current(lake, "gold", version, GOLD_TABLES):
        return False
    with commit(lake, "Gold camera hours and statistical relationships"):
        camera_hours(lake)
        replace(lake, "gold", "vehicle_composition", f"""
            SELECT vehicle_type, sum(detections)::BIGINT AS detections, sum(images)::BIGINT AS images,
                   sum(detections)::DOUBLE / nullif(sum(vehicles),0) AS share,
                   avg(detections::DOUBLE/nullif(images,0)) AS detections_per_image
            FROM cctv.gold.camera_hour, LATERAL (VALUES {COARSE_CLASSES_SQL[1:-1]}) v(vehicle_type,detections)
            GROUP BY vehicle_type
        """)
        for name, column in (("road_statistics", "road"), ("hourly_statistics", "hour"), ("daily_statistics", "date")):
            replace(lake, "gold", name, f"""
                SELECT {column}, sum(images)::BIGINT AS images, sum(vehicles)::BIGINT AS detections,
                       sum(zero_vehicle_images)::BIGINT AS zero_vehicle_images,
                       avg(vehicles::DOUBLE/nullif(images,0)) AS detections_per_image,
                       count(*) FILTER (images > 0) AS observed_camera_hours
                FROM cctv.gold.camera_hour GROUP BY {column}
            """)
        for table, query in relationship_queries():
            replace(lake, "gold", table, query)
        save_stage(lake, "gold", version)
    return True


def join_providers(cells, crosswalk, weather, coverage):
    if cells.duplicated(HOUR_KEY).any():
        raise ValueError("Camera-hour dataset contains duplicate keys.")
    result = cells.merge(crosswalk, on="camera_id", how="left", validate="many_to_one")
    # Never attach a road class to a different existing label or an unknown observed approach.
    match_label = result["official_road_label"]
    if "reviewed_road_label" in result:
        match_label = result["reviewed_road_label"].fillna(match_label)
    different_road = result["road"].map(normalized_road).ne(match_label.fillna("").map(normalized_road))
    conflict = different_road & result["road_match_status"].eq("name_and_geometry")
    result.loc[conflict, ["road_match_status", "road_confidence"]] = ["dataset_road_conflict", "unverified"]
    status = result["road_match_status"].ne("name_and_geometry")
    for field in ("road_class", "osm_way_id", "osm_road_name", "road_distance_m"):
        result[field] = result[field].where(~status)
    result["road_match_status"] = result["road_match_status"].fillna("no_official_camera")
    result = result.merge(weather.drop(columns="time"), on=["date", "hour"], how="left", validate="many_to_one")
    result = result.merge(coverage, on="date", how="left", validate="many_to_one")
    return result


def enrich(input_file, output, external, inventory, roads_path=None):
    from pypdf import PdfReader

    cells = pd.read_csv(input_file, dtype={"camera_id": "string", "location_detail_en": "string"})
    if "road_match_status" in cells:
        raise ValueError("Use a camera-hour input before external enrichment.")
    cells["dataset_version"] = cells.get("dataset_version", "legacy_export")
    if cells["dataset_version"].nunique() != 1:
        raise ValueError("Enrich one dataset version and scope at a time.")

    raw_roads, road_source = verified_response(external / "openstreetmap", "raw.json")
    raw_weather, weather_source = verified_response(external / "open_meteo", "raw.json")
    raw_calendar, calendar_source = verified_response(external / "bank_of_thailand", "raw.pdf")
    roads, _ = road_records(raw_roads)
    parameters = weather_source["parameters"]
    weather, _ = weather_records(raw_weather, date.fromisoformat(parameters["start_date"]), date.fromisoformat(parameters["end_date"]))
    calendar = parse_calendar("\n".join(page.extract_text() for page in PdfReader(io.BytesIO(raw_calendar)).pages))
    dates = pd.DataFrame({"date": pd.date_range(parameters["start_date"], parameters["end_date"]).strftime("%Y-%m-%d")})
    dates["financial_holiday"] = dates["date"].isin(calendar["date"])
    metadata = inventory / "cameras_clean.csv"
    official = camera_metadata(metadata)
    if roads_path is None:
        crosswalk = road_crosswalk(official, roads)
    else:
        reviewed = camera_metadata(metadata, roads_path)
        crosswalk = road_crosswalk(reviewed, roads)
        overrides = reviewed.loc[reviewed["road_source"].eq("Road override")].set_index("camera_id")["road"]
        crosswalk["reviewed_road_label"] = crosswalk["camera_id"].map(overrides)
        if crosswalk.loc[crosswalk["reviewed_road_label"].notna(), "road_match_status"].ne("name_and_geometry").any():
            raise ValueError("Each reviewed road assignment must match nearby OSM geometry.")
        crosswalk["official_road_label"] = crosswalk["camera_id"].map(official.set_index("camera_id")["road"])
    result = join_providers(cells, crosswalk, weather, dates)
    if len(result) != len(cells) or not result[HOUR_KEY + ["images", "vehicles"]].equals(cells[HOUR_KEY + ["images", "vehicles"]]):
        # Pandas may change string storage when joining, so verify values independently of storage dtype.
        pd.testing.assert_frame_equal(result[HOUR_KEY + ["images", "vehicles"]], cells[HOUR_KEY + ["images", "vehicles"]],
                                      check_dtype=False)

    supported = result[result["images"].gt(0)]
    info = {"dataset_version": result["dataset_version"].iloc[0], "rows": len(result),
            "input_sha256": file_digest(input_file), "observed_cells": len(supported),
            "weather_matched_observed_cells": int(supported["precipitation"].notna().sum()),
            "calendar_matched_observed_cells": int(supported["financial_holiday"].notna().sum()),
            "financial_holiday_dates": int(supported.loc[supported["financial_holiday"].eq(True), "date"].nunique()),
            "road_status_by_camera": result[["camera_id", "road_match_status"]].drop_duplicates()["road_match_status"].value_counts().to_dict(),
            "road_matched_observed_cells": int(supported["road_class"].notna().sum()),
            "provider_hashes": {source["provider"]: source["sha256"] for source in (road_source, weather_source, calendar_source)}}
    write_atomic(output, lambda pending: write_gzip_csv(pending, result))
    write_csv(output.with_suffix("").with_suffix(".road-crosswalk.csv"), crosswalk)
    info["output_sha256"] = file_digest(output)
    if roads_path is not None:
        info["road_overrides_sha256"] = file_digest(roads_path)
    write_json(output.with_suffix("").with_suffix(".provenance.json"), info)
    return info


# 7. Data quality metrics

def build_quality(lake):
    sql = lake.connection
    gold = sql.execute("SELECT fingerprint FROM cctv.gold.build_state").fetchone()[0]
    evaluation = (sql.execute("SELECT fingerprint FROM cctv.gold.evaluation_state").fetchone()[0]
                  if lake.table_exists(("gold", "evaluation_state")) else None)
    version = signature([3, gold, evaluation])
    tables = ("data_quality", "confidence_distribution")
    if stage_is_current(lake, "gold", version, tables, state="quality_state"):
        return False
    rows = []

    def record(layer, table, metric, value, denominator=None, column=None, detail=None):
        rows.append(dict(zip(QUALITY_SCHEMA.names, (layer, table, metric, column, value, denominator, detail))))

    with commit(lake, "Gold data quality and reconciliation metrics"):
        replace(lake, "gold", "confidence_distribution", """
            SELECT class_name, least(floor(conf*10)::INTEGER,9)/10.0 AS bin_start,
                   bin_start+.1 AS bin_end, count(*) AS detections
            FROM cctv.silver.detections GROUP BY class_name,bin_start
        """)
        for layer in LAYERS:
            for _, table in sorted(lake.list_tables(layer)):
                if table in {"data_quality", "quality_state"}:
                    continue
                qualified = lake.fully_qualified_name(layer, table)
                columns = [item[0] for item in sql.execute(f"DESCRIBE {qualified}").fetchall()]
                missing = ", ".join(f"count(*) - count({identifier(col)})" for col in columns)
                count, *nulls = sql.execute(f"SELECT count(*), {missing} FROM {qualified}").fetchone()
                record(layer, table, "row_count", count)
                for column, absent in zip(columns, nulls):
                    record(layer, table, "missing_values", absent, count, column)

        for check, table, violations in sql.execute("SELECT * FROM cctv.silver.validation_results").fetchall():
            record("silver", table, check + "_violations", violations)
        for table, reason, count in sql.execute("""
            SELECT source_table, reason, count(*) FROM cctv.silver.rejected_records GROUP BY source_table,reason
        """).fetchall():
            record("silver", table, "rejected_records", count, detail=reason)
        duplicates = dict(sql.execute("""
            SELECT source_table, count(*) FROM cctv.silver.duplicate_records GROUP BY source_table
        """).fetchall())

        captures = sql.execute(f"SELECT count(*) FROM ({active_rows('image_inventory')})").fetchone()[0]
        analyzed, failures, zero, missing, rejected, timestamped = sql.execute("""
            SELECT sum(images), sum(inference_errors), sum(zero_vehicle_images), sum(missing_inference_images),
                   sum(rejected_images), sum(raw_images) FROM cctv.gold.camera_hour
        """).fetchone()
        for key, value, base in (("image_processing_success_rate", analyzed, captures),
                                 ("inference_error_rate", failures, analyzed + failures),
                                 ("zero_detection_rate", zero, analyzed)):
            record("gold", "camera_hour", key, value / base if base else None, base)
        record("gold", "camera_hour", "missing_inference_images", missing, captures)
        record("gold", "camera_hour", "rejected_images", rejected, captures)
        record("gold", "camera_hour", "untimestamped_or_invalid_inventory_rows", captures - timestamped, captures)
        observed, wet, holiday, roads = sql.execute("""
            SELECT count(*), count(precipitation), count(financial_holiday), count(road_class)
            FROM cctv.gold.camera_hour WHERE images > 0
        """).fetchone()
        for source, matches in (("weather", wet), ("calendar", holiday), ("OSM roads", roads)):
            record("gold", "camera_hour", "join_coverage", matches, observed, detail=source)
        rows_out, keys, days, cameras = sql.execute("""
            SELECT count(*), count(DISTINCT (camera_id,date,hour)), count(DISTINCT date),
                   (SELECT count(*) FROM cctv.silver.cameras) FROM cctv.gold.camera_hour
        """).fetchone()
        record("gold", "camera_hour", "join_output_rows", rows_out, days * cameras * 24, detail="dense grid")
        record("gold", "camera_hour", "duplicate_join_keys", rows_out - keys, rows_out)
        for source, table in (("cctv_metadata","cameras"), ("image_inventory","images"),
                              ("image_results","inference_results"), ("detections","detections"),
                              ("osm_ways","roads"), ("weather_hours","weather"), ("holiday_entries","holidays")):
            before = sql.execute(f"SELECT count(*) FROM ({active_rows(source)})").fetchone()[0]
            after = sql.execute(f"SELECT count(*) FROM cctv.silver.{table}").fetchone()[0]
            count = duplicates.get(table, 0)
            record("silver", table, "duplicate_count", count, before)
            record("silver", table, "duplicate_rate", count / before if before else None, before)
            omitted = sql.execute("""
                SELECT count(*) FROM cctv.silver.rejected_records
                WHERE source_table=? AND reason IN ('invalid_fields','foreign_key','duplicate_key')
            """, [table]).fetchone()[0]
            record("silver", table, "bronze_silver_unaccounted", before - after - omitted, before)
        expected_images, reported_boxes = sql.execute("""
            SELECT count(*) FILTER (status='analyzed'), coalesce(sum(reported_detections) FILTER(status='analyzed'),0)
            FROM cctv.silver.inference_results
        """).fetchone()
        boxes, aggregated = sql.execute("""
            SELECT (SELECT count(*) FROM cctv.silver.detections), sum(vehicles) FROM cctv.gold.camera_hour
        """).fetchone()
        record("gold", "camera_hour", "silver_gold_image_difference", expected_images - analyzed, expected_images)
        record("gold", "camera_hour", "silver_gold_detection_difference", boxes - aggregated, boxes)
        record("silver", "detections", "inference_reported_count_difference", reported_boxes - boxes, reported_boxes)
        if lake.table_exists(("gold", "model_reviews")):
            sample, reviewed = sql.execute("SELECT sample_images, reviewed_images FROM cctv.gold.model_status").fetchone()
            empty_frames = sql.execute("SELECT count(*) FROM cctv.gold.model_reviews WHERE ground_truth_boxes=0").fetchone()[0]
            record("gold", "model_reviews", "annotation_review_coverage", reviewed, sample,
                   detail="Manually reviewed full frames")
            record("gold", "model_reviews", "reviewed_empty_frames", empty_frames, reviewed)
        record("gold", "data_quality", "row_count", len(rows) + 2)
        record("gold", "quality_state", "row_count", 1)
        sql.register("quality_metric_rows", pa.Table.from_pylist(rows, schema=QUALITY_SCHEMA))
        try:
            replace(lake, "gold", "data_quality", "SELECT * FROM quality_metric_rows")
            save_stage(lake, "gold", version, state="quality_state")
        finally:
            sql.unregister("quality_metric_rows")
    return True


# 8. Snapshot history and time travel

def snapshots(lake):
    return lake.connection.sql("""
        SELECT * REPLACE(changes::VARCHAR AS changes) FROM cctv.snapshots() ORDER BY snapshot_id DESC
    """).to_arrow_table().to_pandas()


def preview(lake, layer, table, limit=100, snapshot_id=None):
    scan = lake.load_table((layer, table)).scan().with_limit(limit)
    if snapshot_id is not None:
        scan = scan.with_snapshot(snapshot_id)
    return scan.to_arrow().to_pandas()


# Command-line entry points

def bronze_cli(argv=None):
    parser = argparse.ArgumentParser(description='Ingest verified sources into Bronze.')
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data/interim/pipeline")
    parser.add_argument("--metadata", type=Path, default=RAW_DIR / "cctv_info.csv")
    args = parser.parse_args(argv)
    with open_lake(args.lake_dir, create=True) as lake:
        print("Bronze committed." if ingest_bronze(lake, args.metadata, args.work_dir) else "Bronze already current.")


def silver_cli(argv=None):
    parser = argparse.ArgumentParser(description='Build validated Silver entities.')
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR)
    args = parser.parse_args(argv)
    with open_lake(args.lake_dir) as lake:
        print("Silver committed." if build_silver(lake) else "Silver already current.")


def gold_cli(argv=None):
    parser = argparse.ArgumentParser(description='Build the Gold analytical tables.')
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR)
    args = parser.parse_args(argv)
    with open_lake(args.lake_dir) as lake:
        print("Gold committed." if build_gold(lake) else "Gold already current.")


def quality_cli(argv=None):
    parser = argparse.ArgumentParser(description='Refresh and display the data quality metrics.')
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR)
    args = parser.parse_args(argv)
    with open_lake(args.lake_dir) as lake:
        build_quality(lake)
        print(lake.connection.sql("SELECT * FROM cctv.gold.data_quality WHERE metric <> 'missing_values'").df().to_string(index=False))


def history_cli(argv=None):
    parser = argparse.ArgumentParser(description='Display the DuckLake snapshot history.')
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR)
    args = parser.parse_args(argv)
    with open_lake(args.lake_dir) as lake:
        print(snapshots(lake).to_string(index=False))


def relationships_cli(argv=None):
    parser = argparse.ArgumentParser(description="Display Gold's Pearson and Spearman correlations.")
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR)
    args = parser.parse_args(argv)
    with open_lake(args.lake_dir) as lake:
        build_gold(lake)
        print(lake.connection.sql("SELECT * FROM cctv.gold.correlations ORDER BY x,y").df().to_string(index=False))


def enrich_cli(argv=None):
    parser = argparse.ArgumentParser(description='Enrich a compatible camera-hour CSV with verified provider data.')
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external-dir", type=Path, default=EXTERNAL_DIR)
    parser.add_argument("--inventory-dir", type=Path, default=INVENTORY_DIR)
    parser.add_argument("--roads", type=Path, help="Use the same reviewed road assignments as the camera-hour build.")
    args = parser.parse_args(argv)
    if (not args.output.name.endswith(".csv.gz") or args.output.resolve() in {args.input.resolve(), DEFAULT_OUTPUT.resolve()} or
            args.output.resolve().is_relative_to(RAW_DIR)):
        parser.error("Specify a separate .csv.gz output outside the official raw inputs.")
    print(json.dumps(enrich(args.input, args.output, args.external_dir, args.inventory_dir, args.roads), indent=2))


def main():
    run_stage(__doc__, {
        'bronze': bronze_cli,
        'silver': silver_cli,
        'gold': gold_cli,
        'quality': quality_cli,
        'history': history_cli,
        'relationships': relationships_cli,
        'enrich-csv': enrich_cli,
    })


if __name__ == "__main__":
    main()
