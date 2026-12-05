"""Compute reproducible descriptive findings from one identified camera-hour dataset."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.traffic_analysis import DEFAULT_OUTPUT, EQUAL_HOURS, YOLO_COLUMNS, matched_camera_hours, summarize


RAIN_THRESHOLD_MM = 0.1


def rainy_hours(precipitation):
    """Classify measured grid hours while preserving unavailable readings."""
    return precipitation.ge(RAIN_THRESHOLD_MM).astype("boolean").where(precipitation.notna())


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--vehicle", choices=[key.split(":", 1)[1] for key in YOLO_COLUMNS], action="append")
    args = parser.parse_args()
    cells = pd.read_csv(args.dataset, dtype={column: "string" for column in
                                           ("camera_id", "location_detail_en", "road_class", "osm_road_name",
                                            "reviewed_road_label")})
    types = ["yolo:" + vehicle for vehicle in args.vehicle] if args.vehicle else YOLO_COLUMNS
    print(json.dumps(findings(cells, types), indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
