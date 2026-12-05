"""Validate a completed full inference export against the official capture inventory."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.cctv_ingest import INVENTORY_DIR, file_digest
from src.cctv_inference import IMAGE_FIELDS, VEHICLES
from src.review_pilot import check_anchors
from src.traffic_analysis import ROOT, validate_run


def validate_full_run(run_dir, inventory_dir):
    run = validate_run(run_dir)
    manifest_path = inventory_dir / "manifest.csv"
    inventory = json.loads((inventory_dir / "inventory.json").read_text(encoding="utf-8"))
    if (run["scope"] != "full" or inventory["scope"] != "full" or
            run["manifest_sha256"] != inventory["manifest_sha256"] or
            file_digest(manifest_path) != run["manifest_sha256"]):
        raise ValueError("Full inference and the verified full inventory must have the same manifest.")
    keys = {field: "string" for field in IMAGE_FIELDS}
    values = ["conf", "x1", "y1", "x2", "y2"]
    manifest = pd.read_csv(manifest_path, dtype=keys)
    results = pd.read_csv(run_dir / "image_results.csv", dtype=keys)
    counts = pd.read_csv(run_dir / "image_counts.csv", dtype=keys)
    boxes = pd.read_csv(run_dir / "detections.csv", dtype={**keys, **dict.fromkeys(values, "float64")})
    capture = manifest.merge(results, on=IMAGE_FIELDS, how="outer", validate="one_to_one", indicator=True)
    expected = capture["quality_status"].eq("rejected").map({True: "rejected", False: "analyzed"})
    ids = set(capture["camera_id"])
    if (len(capture) != inventory["manifest_rows"] or not capture["_merge"].eq("both").all() or
            ids != set(inventory["camera_ids"]) or capture["path"].duplicated().any() or
            not capture["status"].eq(expected).all() or
            not capture["reason"].fillna("").eq(capture["reject_reason"].fillna("")).all()):
        raise ValueError("Full inference is incomplete, has errors, or disagrees with the inventory.")
    analyzed = capture.loc[capture["status"].eq("analyzed")].set_index("path")
    by_image = counts.set_index("path")
    fields = ["camera_id", "timestamp", "n_vehicles_clean"]
    pd.testing.assert_frame_equal(analyzed[fields].sort_index(), by_image[fields].sort_index(), check_dtype=False)
    reject_columns = ["camera_id", "path", "reject_reason"]
    rejects = pd.read_csv(run_dir / "rejected_images.csv", dtype=dict.fromkeys(reject_columns, "string"))
    expected_rejects = capture.loc[expected.eq("rejected") & capture["timestamp"].notna(), reject_columns]
    pd.testing.assert_frame_equal(expected_rejects.set_index("path").sort_index(),
                                  rejects.set_index("path").sort_index(), check_dtype=False)
    official = pd.read_csv(inventory_dir / "cameras_clean.csv", dtype={"camera_id": "string"})
    exported = pd.read_csv(run_dir / "cameras_clean.csv", dtype={"camera_id": "string"})
    pd.testing.assert_frame_equal(official, exported)
    checks = boxes.merge(analyzed.reset_index()[IMAGE_FIELDS + ["width", "height"]],
                         on=IMAGE_FIELDS, how="left", validate="many_to_one")
    valid = (np.isfinite(checks[values]).all(axis=1) & checks["class_name"].isin(VEHICLES)
             & checks["conf"].between(run["settings"]["conf"], 1)
             & checks["x1"].ge(0) & checks["x1"].lt(checks["x2"]) & checks["x2"].le(checks["width"])
             & checks["y1"].ge(0) & checks["y1"].lt(checks["y2"]) & checks["y2"].le(checks["height"]))
    per_image = checks.groupby("path").size().reindex(by_image.index, fill_value=0)
    zero_images = int(per_image.eq(0).sum())
    class_counts = boxes["class_name"].value_counts().to_dict()
    if (not valid.all() or boxes.duplicated().any() or not per_image.eq(by_image["n_vehicles_clean"]).all()
            or zero_images != run["zero_detection_images"] or len(boxes) != run["detections"]
            or class_counts != run["class_counts"] or capture["status"].value_counts().to_dict() != run["image_status"]):
        raise ValueError("Full inference has inconsistent clean box or capture counts.")
    return {"manifest_sha256": run["manifest_sha256"], "captures": len(capture), "cameras": len(ids),
            "analyzed": len(analyzed), "rejected": int(expected.eq("rejected").sum()), "detections": len(boxes),
            "class_counts": class_counts, "zero_detection_images": zero_images,
            "low_light_analyzed": int(analyzed["quality_status"].eq("low_light").sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--inventory-dir", type=Path, default=INVENTORY_DIR)
    args = parser.parse_args()
    summary = validate_full_run(args.run_dir, args.inventory_dir)
    anchors = check_anchors(args.run_dir, args.inventory_dir, ROOT / "docs/pilot_visual_anchors.csv")
    counts = pd.read_csv(args.run_dir / "image_counts.csv", dtype={"camera_id": "string"})
    analyzed_keys = set(zip(counts["camera_id"], counts["timestamp"]))
    eligible = [row for row in anchors if (row["camera_id"], row["timestamp"]) in analyzed_keys]
    summary["visual_anchor_matches"] = sum(row["coarse_match"] for row in eligible)
    summary["visual_anchors"] = len(eligible)
    summary["visual_anchors_excluded"] = len(anchors) - len(eligible)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
