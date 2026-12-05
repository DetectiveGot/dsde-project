"""Summarize sampled vehicle detections and matched relationships."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from src._common import ROOT, read_csv, run_stage
from src.spatial_analysis import UNKNOWN_ROAD, camera_metadata
from src.vehicle_detection import IMAGE_KEY, archive_coverage, archive_timestamps, image_keys, validate_run


# 1. Descriptive statistics and camera-hour datasets

DEFAULT_SOURCE = ROOT / "other/BKK_CCTV"


DEFAULT_OUTPUT = ROOT / "data/processed/traffic_analysis/camera_hour.csv.gz"


BOX_KEY = IMAGE_KEY + ["class_name", "conf", "x1", "y1", "x2", "y2"]


HOUR_KEY = ["camera_id", "date", "hour"]


YOLO_PREFIX = "yolo:"


DETAIL_PREFIX = "detail:"


YOLO_CLASSES = {"car": "Car", "motorcycle": "Motorcycle", "truck": "Truck", "bus": "Bus"}


YOLO_COLUMNS = [YOLO_PREFIX + label for label in YOLO_CLASSES.values()]


EQUAL_HOURS = "Equal camera-hour weight"


EQUAL_IMAGES = "Equal image weight"


def detection_images(processed, independent=False):
    count_file = "image_counts.csv" if independent else "detection_image_counts_full_yolo26l_clean.csv"
    box_file = "detections.csv" if independent else "detections_full_yolo26l_clean.csv"
    images = image_keys(read_csv(
        processed / count_file, IMAGE_KEY + ["n_vehicles_clean"]
    ))
    boxes = image_keys(read_csv(processed / box_file, BOX_KEY))
    classified = (boxes.head(0).assign(type_final=pd.Series(dtype="string")) if independent else
                  image_keys(read_csv(processed / "detections_full_classified.csv", BOX_KEY + ["type_final"])))
    if images.empty or images.duplicated(IMAGE_KEY).any() or boxes.duplicated(BOX_KEY).any():
        raise ValueError("Expected a nonempty image manifest and unique image and detection keys.")
    if boxes[BOX_KEY].isna().any().any() or not boxes["class_name"].isin(YOLO_CLASSES).all():
        raise ValueError("Clean detections contain missing box coordinates or unsupported YOLO classes.")

    if classified.empty:
        # Header-only detector and classifier exports still describe valid zero-detection images.
        boxes = boxes.assign(type_final=classified["type_final"].reindex(boxes.index), _merge="left_only")
    else:
        boxes = boxes.merge(classified, on=BOX_KEY, how="outer", validate="one_to_one", indicator=True)
        if boxes["_merge"].eq("right_only").any():
            raise ValueError("Some classifier rows do not match the full clean detection export.")
    boxes = boxes.merge(images[IMAGE_KEY], on=IMAGE_KEY, how="left", validate="many_to_one", indicator="_image")
    if boxes["_image"].ne("both").any():
        raise ValueError("Some detections have no matching processed image row.")

    coarse = boxes["class_name"].map(YOLO_CLASSES)
    final_type = boxes["type_final"].str.strip()
    accepted = final_type.notna() & final_type.ne("") & final_type.str.casefold().ne("unknown")
    # Preserve one detection in both views, falling back to a labeled YOLO class.
    boxes["yolo"] = YOLO_PREFIX + coarse
    boxes["detail"] = DETAIL_PREFIX + final_type.where(accepted, coarse + " (YOLO)")
    boxes["classifier_rows"] = boxes["_merge"].eq("both")
    boxes["accepted_labels"] = accepted
    grouped = boxes.groupby(IMAGE_KEY, observed=True)
    by_yolo = boxes.groupby(IMAGE_KEY + ["yolo"], observed=True).size().unstack(fill_value=0)
    by_detail = boxes.groupby(IMAGE_KEY + ["detail"], observed=True).size().unstack(fill_value=0)
    by_yolo = by_yolo.reindex(columns=YOLO_COLUMNS, fill_value=0)
    fallback = [DETAIL_PREFIX + label + " (YOLO)" for label in YOLO_CLASSES.values()]
    by_detail = by_detail.reindex(columns=sorted(set(by_detail.columns) | set(fallback)), fill_value=0)
    counts = pd.concat([by_yolo, by_detail, grouped[["classifier_rows", "accepted_labels"]].sum()], axis=1)
    images = images.join(counts, on=IMAGE_KEY)
    count_columns = counts.columns.tolist()
    images[count_columns] = images[count_columns].fillna(0).astype("int64")
    images = images.rename(columns={"n_vehicles_clean": "vehicles"})
    if not images["vehicles"].eq(images[YOLO_COLUMNS].sum(axis=1)).all():
        raise ValueError("Per-image detection totals disagree with n_vehicles_clean.")
    images["images"] = 1
    images["zero_vehicle_images"] = images["vehicles"].eq(0).astype(int)
    return images


def build_camera_hours(processed, metadata_path, roads_path=None, images_dir=None, independent=False, *, manifest=None):
    images = detection_images(processed, independent=independent)
    cameras = camera_metadata(metadata_path, roads_path)
    rejected = archive_timestamps(read_csv(processed / "rejected_images.csv", ["camera_id", "path"]))
    processed_paths = pd.MultiIndex.from_arrays([images["camera_id"], images["path"].str.rsplit("/", n=1).str[-1]])
    if pd.MultiIndex.from_frame(rejected[["camera_id", "filename"]]).isin(processed_paths).any():
        raise ValueError("A capture appears in both the processed image and rejected image exports.")

    observed = add_local_hours(images)
    rejects = add_local_hours(rejected)
    spans = [observed["date"], rejects["date"]]
    counts = observed.drop(columns=["timestamp", "path"]).groupby(HOUR_KEY, observed=True).sum()
    counts = counts.join(rejects.groupby(HOUR_KEY, observed=True).size().rename("rejected_images"), how="outer")
    if manifest is not None or images_dir is not None:
        if manifest is not None:
            # Full-run validation reconciles the manifest to inference before aggregation.
            timestamped = read_csv(manifest, IMAGE_KEY).dropna(subset=["timestamp"])
            archive = add_local_hours(image_keys(timestamped))
        else:
            archive = add_local_hours(archive_coverage(images, rejected, images_dir))
        spans.append(archive["date"])
        counts = counts.join(archive.groupby(HOUR_KEY, observed=True).size().rename("raw_images"), how="outer")

    days = pd.concat(spans).dropna()
    dates = pd.date_range(days.min(), days.max()).strftime("%Y-%m-%d")
    camera_ids = sorted(set(cameras["camera_id"]) | set(counts.index.get_level_values("camera_id")))
    grid = pd.MultiIndex.from_product([camera_ids, dates, range(24)], names=HOUR_KEY)
    cells = counts.reindex(grid).fillna(0).astype("int64").reset_index()
    if manifest is None and images_dir is None:
        cells["raw_images"] = pd.NA

    cells = cells.merge(cameras, on="camera_id", how="left", validate="many_to_one")
    cells["camera_name"] = cells["camera_name"].fillna("Camera " + cells["camera_id"])
    cells["road"] = cells["road"].fillna(UNKNOWN_ROAD)
    cells["road_source"] = cells["road_source"].fillna("Unspecified")
    return cells


def summarize(cells, group, type_columns, weighting):
    """Summarize the selected types while retaining all processed images and vehicles."""
    rows = cells.assign(selected_detections=cells[type_columns].sum(axis=1))
    rows["cell_mean"] = rows["selected_detections"].div(rows["images"].where(rows["images"].gt(0)))
    keys = group or ["_all"]
    if not group:
        rows["_all"] = "All"
    result = rows.groupby(keys, observed=True).agg(
        images=("images", "sum"),
        zero_vehicle_images=("zero_vehicle_images", "sum"),
        detections=("selected_detections", "sum"),
        all_detections=("vehicles", "sum"),
        observed_camera_hours=("cell_mean", "count"),
        camera_hours=("images", "size"),
        vehicles_per_image=("cell_mean", "mean"),
    )
    if weighting == EQUAL_IMAGES:
        result["vehicles_per_image"] = result["detections"].div(result["images"].where(result["images"].gt(0)))
    result["detection_share"] = result["detections"].div(result["all_detections"].where(result["all_detections"].gt(0)))
    return result.reset_index().drop(columns="_all", errors="ignore")


def write_gzip_csv(path, frame):
    with path.open("wb") as output, gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed:
        frame.to_csv(compressed, index=False, encoding="utf-8", lineterminator="\n")


# 2. Vehicle composition

def type_mix(cells, group, type_columns, weighting):
    totals = cells.groupby(group, observed=True)[["vehicles", "images", *type_columns]].sum().reset_index()
    mix = totals.melt(id_vars=[*group, "vehicles", "images"], var_name="vehicle_type", value_name="detections")
    mix["share"] = mix["detections"].div(mix["vehicles"].where(mix["vehicles"].gt(0)))
    if weighting == EQUAL_HOURS:
        rates = cells[type_columns].div(cells["images"].where(cells["images"].gt(0)), axis=0)
        rates = pd.concat([cells[group], rates], axis=1).groupby(group, observed=True).mean().reset_index()
        rates = rates.melt(id_vars=group, var_name="vehicle_type", value_name="vehicles_per_image")
        mix = mix.merge(rates, on=[*group, "vehicle_type"], validate="one_to_one")
    else:
        mix["vehicles_per_image"] = mix["detections"].div(mix["images"].where(mix["images"].gt(0)))
    mix["vehicle_type"] = mix["vehicle_type"].str.split(":", n=1).str[-1]
    return mix


# 3. Temporal patterns

def add_local_hours(rows):
    return rows.assign(date=rows["timestamp"].dt.strftime("%Y-%m-%d"), hour=rows["timestamp"].dt.hour)


def filter_cells(data, date_range, hour_range, weekdays=(), roads=(), camera_ids=()):
    start, end = (day.isoformat() for day in date_range)
    mask = data["date"].between(start, end) & data["hour"].between(*hour_range)
    if weekdays:
        mask &= data["weekday"].isin(weekdays)
    if roads:
        mask &= data["road"].isin(roads)
    if camera_ids:
        mask &= data["camera_id"].isin(camera_ids)
    return data.loc[mask]


# 4. Pearson and Spearman correlation

VARIABLES = ("normalized_rate", "mean_rate", "precipitation", "temperature_2m", "cloud_cover")


def correlation_query():
    pairs = ", ".join(f"('{name}', {name})" for name in VARIABLES)
    labels = ", ".join(f"('{name}')" for name in VARIABLES)
    return f"""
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
    """


# 5. Weather relationships

def weather_exposure_query():
    return """
        WITH observed AS (
            SELECT *, vehicles::DOUBLE / images AS rate FROM cctv.gold.camera_hour WHERE images > 0
        ), normalized AS (
            SELECT *, rate - avg(rate) OVER (PARTITION BY camera_id, hour) AS anomaly FROM observed
        )
        SELECT date, hour, max(precipitation) AS precipitation, max(temperature_2m) AS temperature_2m,
               max(cloud_cover) AS cloud_cover, avg(rate) AS mean_rate, avg(anomaly) AS normalized_rate,
               count(*) AS cameras, sum(images)::BIGINT AS images
        FROM normalized GROUP BY date, hour
    """


def weather_comparison_query():
    return """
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
    """


RAIN_THRESHOLD_MM = 0.1


def rainy_hours(precipitation):
    """Classify measured grid hours while preserving unavailable readings."""
    return precipitation.ge(RAIN_THRESHOLD_MM).astype("boolean").where(precipitation.notna())


def rain_comparison(cells, classes):
    if "precipitation" not in cells:
        return None
    observed = cells[cells["images"].gt(0) & cells["precipitation"].notna()].copy()
    observed["period"] = rainy_hours(observed["precipitation"]).map({True: "Wet grid hour", False: "Dry grid hour"})
    pair = ["camera_id", "hour"]
    matched = observed[observed.groupby(pair, observed=True)["period"].transform("nunique").eq(2)].copy()
    if matched.empty:
        return None
    matched["detections"] = matched[classes].sum(axis=1)
    matched["rate"] = matched["detections"].div(matched["images"])
    means = matched.groupby([*pair, "period"], observed=True)["rate"].mean().groupby("period").mean()
    periods = []
    for name, rows in matched.groupby("period", observed=True):
        periods.append({"period": name, "images": int(rows["images"].sum()), "camera_hours": len(rows),
                        "detections": int(rows["detections"].sum()), "distinct_grid_hours": len(rows[["date", "hour"]].drop_duplicates()),
                        "detections_per_image": round(means[name], 4)})
    return {"rain_threshold_mm": RAIN_THRESHOLD_MM, "matched_camera_clock_hours": len(matched[pair].drop_duplicates()),
            "periods": periods}


# 6. Weekday and weekend comparisons

def weekday_comparison_query():
    return """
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
    """


def weekday_weekend(cells, classes):
    dates = sorted(cells["date"].unique())
    if not dates:
        return None
    common = matched_camera_hours(cells, dates).assign(
        period=lambda frame: pd.to_datetime(frame["date"]).dt.day_of_week.ge(5).map({True: "Weekend", False: "Weekday"})
    )
    if common["period"].nunique() != 2:
        return None
    return {"camera_clock_hour_pairs_per_day": len(common[["camera_id", "hour"]].drop_duplicates()),
            "weekday_dates": common.loc[common["period"].eq("Weekday"), "date"].nunique(),
            "weekend_dates": common.loc[common["period"].eq("Weekend"), "date"].nunique(),
            "periods": observation_summary(common, "period", classes)}


# 7. Matched comparisons

def matched_camera_hours(cells, dates):
    """Keep camera and clock-hour pairs represented on every chosen date."""
    observed = cells[cells["images"].gt(0) & cells["date"].isin(dates)]
    days = observed.groupby(["camera_id", "hour"], observed=True)["date"].transform("nunique")
    return observed[days.eq(len(dates))]


def observation_summary(cells, group, classes):
    stats = summarize(cells, [group], classes, EQUAL_HOURS)
    records = []
    for row in stats.itertuples(index=False):
        records.append({"period": getattr(row, group), "images": int(row.images), "detections": int(row.detections),
                        "camera_hours": int(row.observed_camera_hours), "detections_per_image": round(row.vehicles_per_image, 4)})
    return records


def morning_evening(cells, classes):
    chosen = cells[cells["images"].gt(0) & cells["hour"].isin([7, 8, 9, 16, 17, 18])].copy()
    hours = chosen.groupby(["camera_id", "date"], observed=True)["hour"].transform("nunique")
    chosen = chosen[hours.eq(6)].assign(period=chosen["hour"].le(9).map({True: "07:00–09:59", False: "16:00–18:59"}))
    if chosen.empty:
        return None
    return {"matched_camera_dates": len(chosen[["camera_id", "date"]].drop_duplicates()),
            "periods": observation_summary(chosen, "period", classes)}


# 8. Insights and Gold analytical queries

def findings(cells, classes=YOLO_COLUMNS):
    version = cells["dataset_version"].iloc[0] if "dataset_version" in cells and not cells.empty else "legacy_export"
    if "dataset_version" in cells and cells["dataset_version"].nunique() > 1:
        raise ValueError("Findings require one dataset version.")
    columns = [column for column in classes if column in YOLO_COLUMNS]
    if not columns:
        raise ValueError("Findings require a selected coarse YOLO class.")
    counts = cells[columns].sum()
    total = int(cells["vehicles"].sum())
    percentages = {key.split(":", 1)[1]: {"detections": int(value), "share": round(float(value / total), 6) if total else None}
                   for key, value in counts.items()}
    road_classes = []
    if "road_class" in cells:
        verified = cells[cells["road_class"].notna() & cells["images"].gt(0)]
        road_classes = observation_summary(verified.rename(columns={"road_class": "period"}), "period", columns)
        camera_counts = verified.groupby("road_class", observed=True)["camera_id"].nunique()
        for entry in road_classes:
            entry["cameras"] = int(camera_counts[entry["period"]])
    return {"dataset_version": version, "classes": [key.split(":", 1)[1] for key in columns],
            "composition": {"all_detections": total, "images": int(cells["images"].sum()), "classes": percentages},
            "morning_evening": morning_evening(cells, columns), "weekday_weekend": weekday_weekend(cells, columns),
            "rain_comparison": rain_comparison(cells, columns), "verified_road_classes": road_classes}


RELATIONSHIP_TABLES = ("weather_exposure", "correlations", "weather_comparison", "weekday_comparison",
          "road_class_composition", "hour_vehicle")


COARSE_CLASSES_SQL = "(('Car', \"yolo:Car\"), ('Motorcycle', \"yolo:Motorcycle\"), ('Truck', \"yolo:Truck\"), ('Bus', \"yolo:Bus\"))"


def relationship_queries():
    """Yield SQL in dependency order for the transactional Gold build."""
    yield "weather_exposure", weather_exposure_query()
    yield "correlations", correlation_query()
    yield "weather_comparison", weather_comparison_query()
    yield "weekday_comparison", weekday_comparison_query()
    for table, group, condition in (("road_class_composition", "road_class", "road_class IS NOT NULL"),
                                    ("hour_vehicle", "hour", "TRUE")):
        yield table, f"""
            SELECT {group}, vehicle_type, sum(detections)::BIGINT AS detections, sum(images)::BIGINT AS images,
                   sum(vehicles)::BIGINT AS total_detections,
                   sum(detections)::DOUBLE / nullif(sum(vehicles), 0) AS share,
                   avg(detections::DOUBLE / images) AS detections_per_image, count(*) AS camera_hours,
                   count(DISTINCT camera_id) AS cameras
            FROM cctv.gold.camera_hour, LATERAL (VALUES {COARSE_CLASSES_SQL[1:-1]}) v(vehicle_type,detections)
            WHERE images > 0 AND {condition} GROUP BY {group},vehicle_type
        """


# Command-line entry points

def camera_hours_cli(argv=None):
    parser = argparse.ArgumentParser(description='Build a compatible camera-hour CSV from a saved inference export.')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source-dir", type=Path, help="Directory containing validated legacy exports.")
    inputs.add_argument("--run-dir", type=Path, help="Directory exported by the independent inference command.")
    parser.add_argument("--images-dir", type=Path, help="Optional archive directory containing camera folders.")
    parser.add_argument("--roads", type=Path, help="Optional camera_id,road CSV of verified road assignments.")
    parser.add_argument("--output", type=Path, help="Output gzip-compressed CSV path.")
    args = parser.parse_args(argv)
    if args.run_dir is not None:
        if args.output is None or args.output.resolve() == DEFAULT_OUTPUT.resolve():
            parser.error("Independent runs require a separate explicit --output to preserve the baseline.")
        run = validate_run(args.run_dir)
        if run["scope"] == "pilot" and args.images_dir is not None:
            parser.error("Pilot statistics cannot include full-archive denominators.")
        cells = build_camera_hours(args.run_dir, args.run_dir / "cameras_clean.csv", args.roads,
                                   args.images_dir, independent=True)
        cells["dataset_version"] = f"independent_{run['scope']}"
    else:
        source = args.source_dir or DEFAULT_SOURCE
        cells = build_camera_hours(source / "data/processed", source / "processed/cameras_clean.csv",
                                   args.roads, args.images_dir)
    args.output = args.output or DEFAULT_OUTPUT
    if args.output.resolve().is_relative_to(ROOT / "data/raw"):
        parser.error("Analysis output must be outside the official raw inputs.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".tmp", delete=False) as output:
        temporary = Path(output.name)
    try:
        write_gzip_csv(temporary, cells)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {cells['images'].sum():,} processed images from {cells['camera_id'].nunique()} cameras to {args.output}")
    print(f"{cells['vehicles'].sum():,} detections, {cells['zero_vehicle_images'].sum():,} zero-vehicle images, "
          f"{cells['accepted_labels'].sum():,} accepted detailed labels")
    if args.images_dir is not None:
        print(f"{cells['raw_images'].sum():,} archived images, {cells['rejected_images'].sum():,} known rejects")


def insights_cli(argv=None):
    parser = argparse.ArgumentParser(description='Report descriptive findings for a saved camera-hour dataset.')
    parser.add_argument("--dataset", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--vehicle", choices=[key.split(":", 1)[1] for key in YOLO_COLUMNS], action="append")
    args = parser.parse_args(argv)
    cells = pd.read_csv(args.dataset, dtype={column: "string" for column in
                                           ("camera_id", "location_detail_en", "road_class", "osm_road_name",
                                            "reviewed_road_label")})
    types = ["yolo:" + vehicle for vehicle in args.vehicle] if args.vehicle else YOLO_COLUMNS
    print(json.dumps(findings(cells, types), indent=2, ensure_ascii=True))


def main():
    run_stage(__doc__, {
        'camera-hours': camera_hours_cli,
        'insights': insights_cli,
    })


if __name__ == "__main__":
    main()
