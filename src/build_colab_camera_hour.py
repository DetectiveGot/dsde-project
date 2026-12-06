"""Build the dashboard's camera-hour table from the Colab outputs (YOLO26l + SigLIP + Open-Meteo).

Files expected in --drive-dir (the BKK_CCTV folder on Google Drive, or a local copy of it):
    cctv_info.xlsx
    data/processed/detections_full_yolo26l_clean.csv     (required)
    data/processed/detections_classified.csv             (optional, SigLIP vehicle types)
    data/processed/images_index.csv                      (optional, every captured image + usable_detect)
    data/processed/detection_image_counts_full_yolo26l.csv (optional, analyzed images incl. empty frames)
    data/external/ext_weather_openmeteo.csv              (optional, hourly precipitation)
    data/external/ext_osm_roads.csv                      (optional, OSM road type / name)

Usage (from the project root):
    python -m src.build_colab_camera_hour --drive-dir /content/drive/MyDrive/BKK_CCTV
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_analysis import DEFAULT_OUTPUT, DETAIL_PREFIX, YOLO_COLUMNS
from src.spatial_analysis import LOCATION_FIELDS

OUTPUT = DEFAULT_OUTPUT.with_name("camera_hour_colab.csv.gz")
STAMP = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})[T_\- ]?(\d{2})[-_:]?(\d{2})")
TEXT_COLUMNS = ("camera_id", "date", "location_detail_en", "road_class", "osm_road_name", "reviewed_road_label")


def stamps(paths):
    """Return Bangkok local date and hour parsed from image file names."""
    parts = paths.astype(str).str.extract(STAMP)
    ok = parts.notna().all(axis=1)
    date = (parts[0] + "-" + parts[1] + "-" + parts[2]).where(ok)
    hour = pd.to_numeric(parts[3], errors="coerce")
    return date, hour


def image_table(frame, flag=None):
    """Unique images with camera, date and hour. `flag` keeps only rows where that column is true."""
    path = "path" if "path" in frame else "image_path"
    if flag and flag in frame:
        frame = frame[frame[flag].astype(str).str.lower().isin(["true", "1", "yes"])]
    images = frame[["camera_id", path]].drop_duplicates(path).rename(columns={path: "path"})
    images["camera_id"] = images["camera_id"].astype(str).str.strip()
    images["date"], images["hour"] = stamps(images["path"])
    images = images.dropna(subset=["date", "hour"])
    return images.assign(hour=images["hour"].astype(int))


def per_hour(frame, name):
    return frame.groupby(["camera_id", "date", "hour"]).size().rename(name)


def yolo_column(class_name):
    lookup = {col.split(":", 1)[1].lower(): col for col in YOLO_COLUMNS}
    return class_name.map(lambda value: lookup.get(str(value).lower().strip()))


def camera_metadata(drive, old):
    """Camera-level fields. Reuse the old dataset's location fields when available, else build them."""
    info = pd.read_excel(drive / "cctv_info.xlsx", sheet_name="cctv_info")
    info["camera_id"] = info["camera_id"].astype(str).str.strip()
    meta = info.drop_duplicates("camera_id").set_index("camera_id")
    osm_file = drive / "data/external/ext_osm_roads.csv"
    if osm_file.is_file():
        osm = pd.read_csv(osm_file, dtype={"camera_id": str}).drop_duplicates("camera_id").set_index("camera_id")
        meta = meta.join(osm[["road_type", "osm_road_name"]], how="left")

    if old is not None:
        constant = [col for col in old if col != "camera_id"
                    and old.groupby("camera_id")[col].nunique(dropna=False).le(1).all()]
        kept = old.drop_duplicates("camera_id").set_index("camera_id")[constant]
        return kept, meta

    fallback = pd.DataFrame(index=meta.index)
    fallback["camera_name"] = meta.get("location", pd.Series(index=meta.index, dtype="string")).fillna(
        "Cam " + meta.index.to_series())
    fallback["latitude"] = meta.get("latitude")
    fallback["longitude"] = meta.get("longitude")
    road = meta.get("osm_road_name", pd.Series(index=meta.index, dtype="string")).replace("", np.nan)
    fallback["road"] = road.fillna(fallback["camera_name"])
    fallback["road_class"] = meta.get("road_type")
    fallback["osm_road_name"] = meta.get("osm_road_name")
    fallback["road_source"] = np.where(road.notna(), "OpenStreetMap", "CCTV location")
    for col in LOCATION_FIELDS:
        if col != "camera_id" and col not in fallback:
            # Same-named column in cctv_info.xlsx if there is one, otherwise left empty.
            fallback[col] = meta[col] if col in meta else pd.NA
            if col not in meta:
                print(f"Note: no source for location field '{col}'. It is left empty.")
    return fallback, meta


def build(drive):
    processed, external = drive / "data/processed", drive / "data/external"
    old = None
    candidates = [DEFAULT_OUTPUT] + sorted(DEFAULT_OUTPUT.parent.glob("camera_hour*.csv.gz"))
    for candidate in candidates:
        if candidate.is_file() and candidate.name != OUTPUT.name:
            old = pd.read_csv(candidate, dtype={col: "string" for col in TEXT_COLUMNS})
            old["camera_id"] = old["camera_id"].astype(str).str.strip()
            print(f"Reusing camera metadata from {candidate.name}")
            break
    else:
        print("No old camera-hour dataset found. Camera metadata is built from cctv_info.xlsx and OSM.")

    det = pd.read_csv(processed / "detections_full_yolo26l_clean.csv", dtype={"camera_id": str})
    det["camera_id"] = det["camera_id"].astype(str).str.strip()
    det["date"], det["hour"] = stamps(det["path"])
    det["yolo_col"] = yolo_column(det["class_name"])
    det = det.dropna(subset=["date", "hour", "yolo_col"])
    det["hour"] = det["hour"].astype(int)

    # Analyzed images (denominator) and every captured image (raw).
    index_file = processed / "images_index.csv"
    counts_file = processed / "detection_image_counts_full_yolo26l.csv"
    index = pd.read_csv(index_file, dtype={"camera_id": str}) if index_file.is_file() else None
    if index is not None and "usable_detect" in index:
        analyzed = image_table(index, "usable_detect")
    elif counts_file.is_file():
        analyzed = image_table(pd.read_csv(counts_file, dtype={"camera_id": str}))
    else:
        print("Warning: no image index found. Images without detections are not counted.")
        analyzed = image_table(det)
    raw = image_table(index) if index is not None else analyzed
    # Captured images that the quality check rejected (not usable for detection).
    rejected = raw[~raw["path"].isin(analyzed["path"])]

    # Detailed SigLIP labels where the classifier was confident; YOLO class otherwise.
    det["detail"] = det["class_name"].astype(str).str.strip().str.capitalize() + " (YOLO only)"
    det["accepted"] = False
    cls_file = processed / "detections_classified.csv"
    if cls_file.is_file():
        cls = pd.read_csv(cls_file).set_index("det_index")["type_final"]
        label = cls.reindex(det.index)
        accepted = label.notna() & label.ne("Unknown")
        det.loc[accepted, "detail"] = label[accepted]
        det["accepted"] = accepted
    else:
        print("Warning: detections_classified.csv not found. Detailed labels fall back to YOLO classes.")
    det["detail"] = DETAIL_PREFIX + det["detail"]

    # Analyzed images where no vehicle was detected (matched by file name).
    with_vehicles = set(det["path"].astype(str).map(lambda value: re.split(r"[\\/]", value)[-1]))
    names = analyzed["path"].astype(str).map(lambda value: re.split(r"[\\/]", value)[-1])
    empty = analyzed[~names.isin(with_vehicles)]

    keys = ["camera_id", "date", "hour"]
    yolo = det.pivot_table(index=keys, columns="yolo_col", aggfunc="size", fill_value=0)
    detail = det.pivot_table(index=keys, columns="detail", aggfunc="size", fill_value=0)
    cells = pd.concat([
        per_hour(analyzed, "images"), per_hour(raw, "raw_images"), per_hour(empty, "zero_vehicle_images"),
        per_hour(rejected, "rejected_images"),
        yolo.reindex(columns=YOLO_COLUMNS, fill_value=0), detail,
        det.groupby(keys)["accepted"].sum().rename("accepted_labels"),
    ], axis=1)

    # Full grid: every camera × day × hour, so Coverage can show gaps.
    cameras = sorted(set(analyzed["camera_id"]) | set(raw["camera_id"]))
    days = pd.date_range(raw["date"].min(), raw["date"].max()).strftime("%Y-%m-%d")
    grid = pd.MultiIndex.from_product([cameras, days, range(24)], names=keys)
    cells = cells.reindex(grid).fillna(0)
    count_cols = [col for col in cells if col != "accepted_labels"] + ["accepted_labels"]
    cells[count_cols] = cells[count_cols].astype(int)
    cells["vehicles"] = cells[YOLO_COLUMNS].sum(axis=1)
    cells = cells.reset_index()

    weather_file = external / "ext_weather_openmeteo.csv"
    if weather_file.is_file():
        weather = pd.read_csv(weather_file)
        stamp = pd.to_datetime(weather["time_hour"])
        weather = pd.DataFrame({"date": stamp.dt.strftime("%Y-%m-%d"), "hour": stamp.dt.hour,
                                "precipitation": weather["precipitation"],
                                "temperature_2m": weather.get("temperature_2m")})
        cells = cells.merge(weather, on=["date", "hour"], how="left")

    location, _ = camera_metadata(drive, old)
    cells = cells.merge(location.drop(columns=[c for c in location if c in cells], errors="ignore"),
                        left_on="camera_id", right_index=True, how="left")
    unknown = cells[LOCATION_FIELDS[1:]].isna().all(axis=1)
    if unknown.any():
        print(f"Warning: {cells.loc[unknown, 'camera_id'].nunique()} cameras have no location metadata.")
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive-dir", type=Path, default=Path("/content/drive/MyDrive/BKK_CCTV"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    cells = build(args.drive_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(args.output, index=False)
    print(f"Wrote {len(cells):,} camera-hours · {cells['camera_id'].nunique()} cameras · "
          f"{cells['images'].sum():,} analyzed images · {cells['vehicles'].sum():,} vehicles -> {args.output}")


if __name__ == "__main__":
    main()
