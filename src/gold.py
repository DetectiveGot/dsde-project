"""Produce dashboard-ready analytical tables in the DuckLake Gold namespace."""

import argparse
from pathlib import Path

from src import relationship_analysis
from src.lakehouse import LAKE_DIR, commit, open_lake, replace, save_stage, signature, stage_is_current


TABLES = ("camera_hour", "vehicle_composition", "road_statistics", "hourly_statistics",
          "daily_statistics") + relationship_analysis.TABLES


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


def build(lake):
    silver = lake.connection.execute("SELECT fingerprint FROM cctv.silver.build_state").fetchone()[0]
    version = signature([1, silver])
    if stage_is_current(lake, "gold", version, TABLES):
        return False
    with commit(lake, "Gold camera hours and statistical relationships"):
        camera_hours(lake)
        replace(lake, "gold", "vehicle_composition", f"""
            SELECT vehicle_type, sum(detections)::BIGINT AS detections, sum(images)::BIGINT AS images,
                   sum(detections)::DOUBLE / nullif(sum(vehicles),0) AS share,
                   avg(detections::DOUBLE/nullif(images,0)) AS detections_per_image
            FROM cctv.gold.camera_hour, LATERAL (VALUES {relationship_analysis.COARSE[1:-1]}) v(vehicle_type,detections)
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
        relationship_analysis.build(lake)
        save_stage(lake, "gold", version)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR)
    args = parser.parse_args()
    with open_lake(args.lake_dir) as lake:
        print("Gold committed." if build(lake) else "Gold already current.")


if __name__ == "__main__":
    main()
