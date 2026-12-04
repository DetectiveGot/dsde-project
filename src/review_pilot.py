"""Reproduce the visual-anchor and optional paired legacy count checks for the pilot."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.cctv_ingest import INVENTORY_DIR, ROOT
from src.traffic_analysis import validate_run


KEYS = ["camera_id", "timestamp"]


def check_anchors(run_dir, inventory, anchor_file):
    dimensions = pd.read_csv(inventory / "manifest.csv", usecols=[*KEYS, "width", "height"], dtype={"camera_id": "string"})
    anchors = pd.read_csv(anchor_file, dtype={"camera_id": "string"}).merge(dimensions, on=KEYS, validate="many_to_one")
    boxes = pd.read_csv(run_dir / "detections.csv", dtype={"camera_id": "string"})
    records = []
    for anchor in anchors.itertuples(index=False):
        x, y = anchor.x_fraction * anchor.width, anchor.y_fraction * anchor.height
        inside = boxes.loc[boxes["camera_id"].eq(anchor.camera_id) & boxes["timestamp"].eq(anchor.timestamp)
                           & boxes["x1"].le(x) & boxes["x2"].ge(x) & boxes["y1"].le(y) & boxes["y2"].ge(y)]
        records.append({"camera_id": anchor.camera_id, "timestamp": anchor.timestamp, "expected": anchor.expected_class,
                        "covering_classes": inside["class_name"].tolist(),
                        "coarse_match": bool(inside["class_name"].eq(anchor.expected_class).any())})
    return records


def compare_legacy(run_dir, legacy_file):
    current = pd.read_csv(run_dir / "image_counts.csv", dtype={"camera_id": "string"})
    legacy = pd.read_csv(legacy_file, usecols=[*KEYS, "path", "n_vehicles_clean"], dtype={"camera_id": "string"})
    for frame in (current, legacy):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601")
        frame["filename"] = frame["path"].str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[-1]
    matched = current.merge(legacy, on=[*KEYS, "filename"], suffixes=("_pilot", "_legacy"), validate="one_to_one")
    differences = matched["n_vehicles_clean_pilot"] - matched["n_vehicles_clean_legacy"]
    return {"paired_images": len(matched), "pilot_images": len(current),
            "pilot_detections_on_pairs": int(matched["n_vehicles_clean_pilot"].sum()),
            "legacy_detections_on_pairs": int(matched["n_vehicles_clean_legacy"].sum()),
            "equal_image_counts": int(differences.eq(0).sum()),
            "mean_absolute_count_difference": round(float(differences.abs().mean()), 3) if len(matched) else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--inventory-dir", type=Path, default=INVENTORY_DIR)
    parser.add_argument("--anchors", type=Path, default=ROOT / "docs/pilot_visual_anchors.csv")
    parser.add_argument("--legacy-counts", type=Path)
    args = parser.parse_args()
    if validate_run(args.run_dir)["scope"] != "pilot":
        parser.error("Use the documented pilot run for this anchor review.")
    anchors = check_anchors(args.run_dir, args.inventory_dir, args.anchors)
    evidence = {"manual_anchors": len(anchors), "matched_coarse_labels": sum(row["coarse_match"] for row in anchors),
                "frames": len({(row["camera_id"], row["timestamp"]) for row in anchors}), "anchors": anchors}
    if args.legacy_counts:
        evidence["paired_legacy_counts"] = compare_legacy(args.run_dir, args.legacy_counts)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
