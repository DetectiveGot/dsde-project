"""Type and validate the active Bronze records, retaining rejection evidence."""

import argparse
import json
from pathlib import Path

from src.bronze import active_rows
from src.cctv_ingest import ROOT, file_digest
from src.enrich_traffic import road_crosswalk
from src.lakehouse import LAKE_DIR, commit, open_lake, replace, save_stage, signature, stage_is_current
from src.traffic_analysis import assign_camera_roads


REVIEWED_ROADS = ROOT / "docs/reviewed_roads.csv"
TABLES = ("cameras", "images", "inference_results", "detections", "roads", "weather", "holidays",
          "camera_roads", "rejected_records", "duplicate_records", "validation_results")
CHECKED_SOURCES = {
    "cameras": "cctv_metadata", "images": "image_inventory", "inference_results": "image_results",
    "detections": "detections", "roads": "osm_ways", "weather": "weather_hours", "holidays": "holiday_entries",
}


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


def build(lake, reviews=REVIEWED_ROADS):
    active = lake.connection.execute("SELECT * FROM cctv.bronze.active_sources ORDER BY source_name").fetchall()
    version = signature([2, active, file_digest(reviews) if reviews else None])
    if stage_is_current(lake, "silver", version, TABLES):
        return False
    with commit(lake, "Silver validated source records"):
        entity_checks(lake)
        external_checks(lake)
        assign_roads(lake, reviews)
        validation_tables(lake)
        save_stage(lake, "silver", version)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR)
    args = parser.parse_args()
    with open_lake(args.lake_dir) as lake:
        print("Silver committed." if build(lake) else "Silver already current.")


if __name__ == "__main__":
    main()
