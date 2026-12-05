"""Build and summarize Bangkok CCTV snapshot observations from saved results."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "other/BKK_CCTV"
DEFAULT_OUTPUT = ROOT / "data/processed/traffic_analysis/camera_hour.csv.gz"
TIME_ZONE = "Asia/Bangkok"
IMAGE_KEY = ["camera_id", "timestamp", "path"]
BOX_KEY = IMAGE_KEY + ["class_name", "conf", "x1", "y1", "x2", "y2"]
HOUR_KEY = ["camera_id", "date", "hour"]
YOLO_PREFIX = "yolo:"
DETAIL_PREFIX = "detail:"
YOLO_CLASSES = {"car": "Car", "motorcycle": "Motorcycle", "truck": "Truck", "bus": "Bus"}
YOLO_COLUMNS = [YOLO_PREFIX + label for label in YOLO_CLASSES.values()]
UNKNOWN_ROAD = "Road unspecified"
EQUAL_HOURS = "Equal camera-hour weight"
EQUAL_IMAGES = "Equal image weight"


def read_csv(path, columns):
    text_columns = {
        "camera_id", "timestamp", "path", "road", "class_name", "type_final",
        "camera_name", "location_en", "location_detail_en",
    }
    return pd.read_csv(path, usecols=columns, dtype={col: "string" for col in columns if col in text_columns})


def image_keys(rows):
    rows["path"] = rows["path"].str.replace("\\", "/", regex=False)
    if rows[IMAGE_KEY].isna().any().any():
        raise ValueError("Image keys must include camera ID, timestamp, and path.")
    if not rows["timestamp"].str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$").all():
        raise ValueError("Detection timestamps must include a UTC offset.")
    rows["timestamp"] = pd.to_datetime(rows["timestamp"], format="ISO8601", utc=True).dt.tz_convert(TIME_ZONE)
    return rows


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


def camera_metadata(path, roads_path=None):
    columns = ["camera_id", "camera_name", "location_en", "location_detail_en", "latitude", "longitude"]
    return assign_camera_roads(read_csv(path, columns), roads_path)


def assign_camera_roads(cameras, roads_path=None, *, restrict_to_scope=False):
    cameras = cameras.copy()
    if cameras["camera_id"].isna().any() or cameras["camera_id"].duplicated().any():
        raise ValueError("Camera metadata must have one row per camera ID.")

    # Use the camera location itself. Direction descriptions can name a different road.
    location = cameras["location_en"].fillna("").str.strip()
    road = location.str.extract(r"\bon\s+([\w /'’-]+\s+Road)\b", expand=False)
    named_road = location.str.extract(r"(?:^|,\s*)([\w /'’-]+\s+Road)(?:\s*\([^)]*\))?$", expand=False)
    road = road.fillna(named_road).replace({"Ratchapruek Road": "Ratchaphruek Road"})
    cameras["road"] = road.fillna(UNKNOWN_ROAD)
    cameras["road_source"] = road.notna().map({True: "Camera location", False: "Unspecified"})
    if roads_path is not None:
        roads = read_csv(roads_path, ["camera_id", "road"])
        roads["road"] = roads["road"].str.strip()
        if restrict_to_scope:
            roads = roads.loc[roads["camera_id"].isin(cameras["camera_id"])]
        if (roads["camera_id"].isna().any() or roads["camera_id"].duplicated().any()
                or not roads["camera_id"].isin(cameras["camera_id"]).all()
                or roads["road"].isna().any() or roads["road"].eq("").any()):
            raise ValueError("Road overrides require unique known camera IDs and nonempty road names.")
        override = cameras["camera_id"].map(roads.set_index("camera_id")["road"])
        cameras["road"] = override.fillna(cameras["road"])
        cameras.loc[override.notna(), "road_source"] = "Road override"

    valid_coordinates = cameras["latitude"].between(-90, 90) & cameras["longitude"].between(-180, 180)
    cameras.loc[~valid_coordinates, ["latitude", "longitude"]] = float("nan")
    return cameras.drop(columns="location_en")


def archive_timestamps(rows):
    rows["filename"] = rows["path"].str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[-1]
    stamp = rows["filename"].str.extract(r"_(\d{8}_\d{6})\.[^.]+$", expand=False)
    if rows[["camera_id", "filename"]].isna().any().any() or stamp.isna().any():
        raise ValueError("Archive filenames must end in _YYYYMMDD_HHMMSS.<extension> and have a camera ID.")
    rows["timestamp"] = pd.to_datetime(stamp, format="%Y%m%d_%H%M%S").dt.tz_localize(TIME_ZONE)
    if rows.duplicated(["camera_id", "filename"]).any():
        raise ValueError("Duplicate capture filenames within a camera.")
    return rows


def archive_coverage(images, rejected, images_dir):
    captures = pd.DataFrame(
        [(path.parent.name, path.name) for path in images_dir.glob("*/*")
         if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and path.is_file()],
        columns=["camera_id", "path"], dtype="string",
    )
    if captures.empty:
        raise ValueError(f"No images in {images_dir}. Pass the directory containing the camera folders.")
    captures = archive_timestamps(captures)
    coverage_key = ["camera_id", "filename", "timestamp"]
    archived = pd.MultiIndex.from_frame(captures[coverage_key])
    observed = archive_timestamps(images[IMAGE_KEY].copy())
    if not observed["timestamp"].eq(images["timestamp"]).all():
        raise ValueError("Processed timestamps disagree with archive filenames.")
    for rows in (observed, rejected):
        if not pd.MultiIndex.from_frame(rows[coverage_key]).isin(archived).all():
            raise ValueError("The archive must contain all processed and rejected captures.")
    return captures


def add_local_hours(rows):
    return rows.assign(date=rows["timestamp"].dt.strftime("%Y-%m-%d"), hour=rows["timestamp"].dt.hour)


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


def matched_camera_hours(cells, dates):
    """Keep camera and clock-hour pairs represented on every chosen date."""
    observed = cells[cells["images"].gt(0) & cells["date"].isin(dates)]
    days = observed.groupby(["camera_id", "hour"], observed=True)["date"].transform("nunique")
    return observed[days.eq(len(dates))]


def validate_run(run_dir):
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("scope") not in {"pilot", "full"}:
        raise ValueError("Inference scope is missing or invalid.")
    for name in ("cameras_clean.csv", "image_counts.csv", "detections.csv", "rejected_images.csv", "image_results.csv"):
        digest = hashlib.sha256()
        with (run_dir / name).open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != run["outputs"].get(name):
            raise ValueError(f"Inference run output changed since export: {name}")
    return run


def write_gzip_csv(path, frame):
    with path.open("wb") as output, gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed:
        frame.to_csv(compressed, index=False, encoding="utf-8", lineterminator="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source-dir", type=Path, help="Directory containing validated legacy exports.")
    inputs.add_argument("--run-dir", type=Path, help="Directory exported by the independent inference command.")
    parser.add_argument("--images-dir", type=Path, help="Optional archive directory containing camera folders.")
    parser.add_argument("--roads", type=Path, help="Optional camera_id,road CSV of verified road assignments.")
    parser.add_argument("--output", type=Path, help="Output gzip-compressed CSV path.")
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
