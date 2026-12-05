"""Materialize data quality checks, reconciliation, and detection confidence distributions."""

import argparse
from pathlib import Path

import pyarrow as pa

from src.bronze import active_rows
from src.lakehouse import LAKE_DIR, LAYERS, commit, identifier, open_lake, replace, save_stage, signature, stage_is_current


METRICS = pa.schema([
    ("layer", pa.string()), ("table_name", pa.string()), ("metric", pa.string()),
    ("column_name", pa.string()), ("value", pa.float64()), ("denominator", pa.int64()), ("detail", pa.string()),
])


def build(lake):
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
        rows.append(dict(zip(METRICS.names, (layer, table, metric, column, value, denominator, detail))))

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
        sql.register("quality_metric_rows", pa.Table.from_pylist(rows, schema=METRICS))
        try:
            replace(lake, "gold", "data_quality", "SELECT * FROM quality_metric_rows")
            save_stage(lake, "gold", version, state="quality_state")
        finally:
            sql.unregister("quality_metric_rows")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR)
    args = parser.parse_args()
    with open_lake(args.lake_dir) as lake:
        build(lake)
        print(lake.connection.sql("SELECT * FROM cctv.gold.data_quality WHERE metric <> 'missing_values'").df().to_string(index=False))


if __name__ == "__main__":
    main()
