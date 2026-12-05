"""Build descriptive relationships with one weather observation per shared grid hour."""

import argparse
from pathlib import Path

from src.lakehouse import LAKE_DIR, open_lake, replace


TABLES = ("weather_exposure", "correlations", "weather_comparison", "weekday_comparison",
          "road_class_composition", "hour_vehicle")
VARIABLES = ("normalized_rate", "mean_rate", "precipitation", "temperature_2m", "cloud_cover")
COARSE = "(('Car', \"yolo:Car\"), ('Motorcycle', \"yolo:Motorcycle\"), ('Truck', \"yolo:Truck\"), ('Bus', \"yolo:Bus\"))"


def build(lake):
    replace(lake, "gold", "weather_exposure", """
        WITH observed AS (
            SELECT *, vehicles::DOUBLE / images AS rate FROM cctv.gold.camera_hour WHERE images > 0
        ), normalized AS (
            SELECT *, rate - avg(rate) OVER (PARTITION BY camera_id, hour) AS anomaly FROM observed
        )
        SELECT date, hour, max(precipitation) AS precipitation, max(temperature_2m) AS temperature_2m,
               max(cloud_cover) AS cloud_cover, avg(rate) AS mean_rate, avg(anomaly) AS normalized_rate,
               count(*) AS cameras, sum(images)::BIGINT AS images
        FROM normalized GROUP BY date, hour
    """)
    pairs = ", ".join(f"('{name}', {name})" for name in VARIABLES)
    labels = ", ".join(f"('{name}')" for name in VARIABLES)
    replace(lake, "gold", "correlations", f"""
        WITH numbers AS (
            SELECT date, hour, variable, value
            FROM cctv.gold.weather_exposure, LATERAL (VALUES {pairs}) v(variable, value)
            WHERE isfinite(value)
        ), paired AS (
            SELECT a.variable AS x, b.variable AS y, a.value AS vx, b.value AS vy
            FROM numbers a JOIN numbers b USING(date, hour)
        ), ranked AS (
            SELECT *, rank() OVER (PARTITION BY x,y ORDER BY vx)
                       + (count(*) OVER (PARTITION BY x,y,vx) - 1) / 2.0 AS rank_x,
                      rank() OVER (PARTITION BY x,y ORDER BY vy)
                       + (count(*) OVER (PARTITION BY x,y,vy) - 1) / 2.0 AS rank_y
            FROM paired
        ), measured AS (
            SELECT x, y, count(*) AS grid_hours,
                   CASE WHEN count(*) >= 2 AND stddev_pop(vx) > 0 AND stddev_pop(vy) > 0
                        THEN corr(vx, vy) END AS pearson,
                   CASE WHEN count(*) >= 2 AND stddev_pop(rank_x) > 0 AND stddev_pop(rank_y) > 0
                        THEN corr(rank_x, rank_y) END AS spearman
            FROM ranked GROUP BY x,y
        )
        SELECT a.x, b.y, coalesce(m.grid_hours, 0) AS grid_hours, m.pearson, m.spearman
        FROM (VALUES {labels}) a(x) CROSS JOIN (VALUES {labels}) b(y)
        LEFT JOIN measured m ON m.x=a.x AND m.y=b.y
    """)
    replace(lake, "gold", "weather_comparison", """
        WITH observed AS (
            SELECT *, CASE WHEN precipitation >= .1 THEN 'Rainy' ELSE 'Dry' END AS period
            FROM cctv.gold.camera_hour WHERE images > 0 AND precipitation IS NOT NULL
        ), eligible AS (
            SELECT camera_id, hour FROM observed GROUP BY camera_id, hour HAVING count(DISTINCT period)=2
        ), matched AS (
            SELECT o.* FROM observed o JOIN eligible e USING(camera_id,hour)
        ), pairs AS (
            SELECT period, camera_id, hour, avg(vehicles::DOUBLE/images) AS rate
            FROM matched GROUP BY period,camera_id,hour
        ), rates AS (
            SELECT period, avg(rate) AS detections_per_image, count(*) AS camera_clock_pairs FROM pairs GROUP BY period
        ), coverage AS (
            SELECT period, sum(images)::BIGINT AS images, sum(vehicles)::BIGINT AS detections, count(*) AS camera_hours,
                   count(DISTINCT (date,hour)) AS grid_hours FROM matched GROUP BY period
        )
        SELECT * FROM rates JOIN coverage USING(period)
    """)
    replace(lake, "gold", "weekday_comparison", """
        WITH eligible AS (
            SELECT camera_id, hour FROM cctv.gold.camera_hour WHERE images > 0 GROUP BY camera_id,hour
            HAVING count(DISTINCT date) = (SELECT count(DISTINCT date) FROM cctv.gold.camera_hour)
        ), matched AS (
            SELECT h.*, CASE WHEN isodow(date::DATE) >= 6 THEN 'Weekend' ELSE 'Weekday' END AS period
            FROM cctv.gold.camera_hour h JOIN eligible e USING(camera_id,hour)
        )
        SELECT period, avg(vehicles::DOUBLE/images) AS detections_per_image, sum(images)::BIGINT AS images,
               sum(vehicles)::BIGINT AS detections, count(*) AS camera_hours,
               count(DISTINCT (camera_id,hour)) AS camera_clock_pairs, count(DISTINCT date) AS dates
        FROM matched GROUP BY period
    """)
    for table, group, condition in (("road_class_composition", "road_class", "road_class IS NOT NULL"),
                                    ("hour_vehicle", "hour", "TRUE")):
        replace(lake, "gold", table, f"""
            SELECT {group}, vehicle_type, sum(detections)::BIGINT AS detections, sum(images)::BIGINT AS images,
                   sum(vehicles)::BIGINT AS total_detections,
                   sum(detections)::DOUBLE / nullif(sum(vehicles), 0) AS share,
                   avg(detections::DOUBLE / images) AS detections_per_image, count(*) AS camera_hours,
                   count(DISTINCT camera_id) AS cameras
            FROM cctv.gold.camera_hour, LATERAL (VALUES {COARSE[1:-1]}) v(vehicle_type,detections)
            WHERE images > 0 AND {condition} GROUP BY {group},vehicle_type
        """)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR)
    args = parser.parse_args()
    from src.gold import build as build_gold

    with open_lake(args.lake_dir) as lake:
        build_gold(lake)
        print(lake.connection.sql("SELECT * FROM cctv.gold.correlations ORDER BY x,y").df().to_string(index=False))


if __name__ == "__main__":
    main()
