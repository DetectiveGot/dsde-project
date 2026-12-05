"""Sample real captures and evaluate their saved detections against reviewed COCO boxes."""

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa

from src.cctv_ingest import ROOT
from src.lakehouse import LAKE_DIR, commit, open_lake, replace, save_stage, signature, stage_is_current


ANNOTATIONS = ROOT / "data/annotations/ground_truth.json"
CLASSES = ("car", "motorcycle", "truck", "bus")
CATEGORY_IDS = {name: index for index, name in enumerate(CLASSES, 1)}
IOU = .5
CONFIDENCE = .15
REVIEW_SOURCE = "manual_full_frame"
TABLES = ("model_sample", "model_status", "model_metrics", "model_confusion", "model_errors", "model_ground_truth",
          "model_reviews")
COORDINATES = [(key, pa.float64()) for key in ("x1", "y1", "x2", "y2")]


def sample_captures(lake):
    replace(lake, "gold", "model_sample", """
        WITH counts AS (
            SELECT path, count(*) FILTER (class_name='bus') AS buses, count(*) FILTER (class_name='truck') AS trucks,
                   count(*) FILTER (class_name='motorcycle') AS motorcycles, count(*) AS detections
            FROM cctv.silver.detections GROUP BY path
        ), labeled AS (
            SELECT i.path, i.camera_id, i.width, i.height, i.date::VARCHAR AS date, i.hour, i.mean_luminance,
                   CASE WHEN mean_luminance IS NULL THEN 'Unknown' WHEN mean_luminance < 35 THEN 'Low light'
                        WHEN mean_luminance < 80 THEN 'Dim' ELSE 'Bright' END AS lighting,
                   CASE WHEN hour < 10 THEN 'Morning' WHEN hour < 17 THEN 'Daytime' ELSE 'Evening' END AS time_window,
                   CASE WHEN buses>0 THEN 'bus' WHEN trucks>0 THEN 'truck' WHEN motorcycles>0 THEN 'motorcycle'
                        WHEN detections>0 THEN 'car' ELSE 'zero detections' END AS predicted_stratum,
                   coalesce(detections,0) AS detections
            FROM cctv.silver.images i JOIN cctv.silver.inference_results r USING(path)
            LEFT JOIN counts d USING(path) WHERE r.status='analyzed'
        ), ranked AS (
            SELECT *, row_number() OVER (PARTITION BY camera_id ORDER BY md5(path), path) AS by_camera,
                   row_number() OVER (PARTITION BY lighting,time_window,predicted_stratum ORDER BY md5(path), path) AS by_stratum
            FROM labeled
        )
        SELECT * EXCLUDE(by_camera,by_stratum) FROM ranked WHERE by_camera=1 OR by_stratum<=3
    """)


def template(lake):
    rows = lake.connection.execute("""
        SELECT s.path, s.width, s.height, i.sha256 FROM cctv.gold.model_sample s
        JOIN cctv.silver.images i USING(path) ORDER BY s.camera_id,s.date,s.hour,s.path
    """).fetchall()
    return {
        "info": {"annotation_source": "", "review_notes": ""},
        "images": [{"id": n, "file_name": path, "width": width, "height": height,
                    "sha256": sha256, "reviewed": False}
                   for n, (path, width, height, sha256) in enumerate(rows, 1)],
        "categories": [{"id": category, "name": name} for name, category in CATEGORY_IDS.items()],
        "annotations": [],
    }


def load_reviewed(document, eligible):
    """Read reviewed full frames bound to the inference inventory, including empty scenes."""
    expected = {row["file_name"]: row for row in eligible["images"]}
    category_map = {row["id"]: row["name"].strip().lower() for row in document["categories"]}
    if len(category_map) != len(document["categories"]) or len(category_map) != len(CLASSES) or set(category_map.values()) != set(CLASSES):
        raise ValueError("Annotation categories must specify the four unique dashboard vehicle classes.")
    manifest = {}
    paths = set()
    for image in document["images"]:
        path = image["file_name"]
        reference = expected.get(path)
        if (reference is None or image["id"] in manifest or path in paths or type(image["id"]) is not int or
                (image["width"], image["height"]) != (reference["width"], reference["height"])):
            raise ValueError("Annotation images must have unique IDs and match sampled paths and pixel dimensions.")
        manifest[image["id"]] = image
        paths.add(path)
    reviewed = {key: image for key, image in manifest.items() if image.get("reviewed") is True}
    if reviewed:
        info = document.get("info")
        if (not isinstance(info, dict) or info.get("annotation_source") != REVIEW_SOURCE or
                not isinstance(info.get("review_notes"), str) or not info["review_notes"].strip()):
            raise ValueError("Reviewed images require manual_full_frame provenance and review notes in COCO info.")
        for image in reviewed.values():
            sha256 = expected[image["file_name"]].get("sha256")
            if not sha256 or image.get("sha256") != sha256:
                raise ValueError("Reviewed image SHA-256 must match the inference inventory.")
    ground = []
    used = set()
    reviewed_boxes = set()
    for row in document["annotations"]:
        if row["id"] in used or row["image_id"] not in manifest or row["category_id"] not in category_map:
            raise ValueError("An annotation has a duplicate ID or an unknown image or category.")
        used.add(row["id"])
        image = manifest[row["image_id"]]
        x, y, w, h = row["bbox"]
        if (any(isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value)
                for value in (x, y, w, h)) or x < 0 or y < 0 or w <= 0 or h <= 0 or
                x+w > image["width"] or y+h > image["height"] or row.get("iscrowd", 0) != 0):
            raise ValueError("Ground-truth boxes must be finite, in bounds, positive-area, and individual vehicles.")
        if row["image_id"] in reviewed:
            box_key = (row["image_id"], x, y, w, h)
            if box_key in reviewed_boxes:
                raise ValueError("Reviewed images cannot contain duplicate ground-truth boxes.")
            reviewed_boxes.add(box_key)
            ground.append({"path": image["file_name"], "class_name": category_map[row["category_id"]],
                           "x1": x, "y1": y, "x2": x+w, "y2": y+h})
    return list(reviewed.values()), ground


def box_iou(a, b):
    w = max(0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    h = max(0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    area = (a["x2"]-a["x1"])*(a["y2"]-a["y1"]) + (b["x2"]-b["x1"])*(b["y2"]-b["y1"]) - w*h
    return w*h / area


def matches(predictions, ground, *, class_aware):
    by_path = defaultdict(list)
    for index, label in enumerate(ground):
        by_path[label["path"]].append((index, label))
    assigned = set()
    for prediction in sorted(predictions, key=lambda row: -row["confidence"]):
        if prediction["confidence"] < CONFIDENCE:
            continue
        eligible = [(box_iou(prediction, label), index, label)
                    for index, label in by_path[prediction["path"]] if index not in assigned
                    and (not class_aware or label["class_name"] == prediction["class_name"])]
        best = max(eligible, default=None, key=lambda match: match[0])
        if best is not None and best[0] >= IOU:
            assigned.add(best[1])
            yield prediction, best[2]
        else:
            yield prediction, None
    for index, label in enumerate(ground):
        if index not in assigned:
            yield None, label


def average_precision(images, predictions, ground):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    image_ids = {row["file_name"]: row["id"] for row in images}
    categories = [{"id": number, "name": name} for name, number in CATEGORY_IDS.items()]

    def coco_box(row):
        return {"image_id": image_ids[row["path"]], "category_id": CATEGORY_IDS[row["class_name"]],
                "bbox": [row["x1"], row["y1"], row["x2"]-row["x1"], row["y2"]-row["y1"]]}

    labels = []
    for number, row in enumerate(ground, 1):
        item = coco_box(row)
        labels.append(dict(item, id=number, iscrowd=0, area=item["bbox"][2]*item["bbox"][3]))
    with redirect_stdout(StringIO()):
        truth = COCO()
        truth.dataset = {"images": images, "categories": categories, "annotations": labels, "info": {}}
        truth.createIndex()
        if predictions:
            saved = truth.loadRes([dict(coco_box(row), score=row["confidence"]) for row in predictions])
        else:
            saved = COCO()
            saved.dataset = dict(truth.dataset, annotations=[])
            saved.createIndex()
        evaluator = COCOeval(truth, saved, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]

    def mean(eligible):
        values = eligible[eligible >= 0]
        return float(np.mean(values)) if values.size else None

    by_class = {name: (mean(precision[0, :, i]), mean(precision[:, :, i]))
                for i, name in enumerate(CLASSES)}
    by_class["All"] = mean(precision[0]), mean(precision)
    return by_class


def evaluate(images, predictions, ground):
    counts = {name: Counter() for name in (*CLASSES, "All")}
    errors = []
    for prediction, label in matches(predictions, ground, class_aware=True):
        state = "tp" if prediction and label else "fp" if prediction else "fn"
        row = prediction or label
        counts[row["class_name"]][state] += 1
        counts["All"][state] += 1
        if state != "tp":
            errors.append(dict(row, error=state.upper()))
    confusion = Counter(((label or {}).get("class_name", "background"),
                         (prediction or {}).get("class_name", "background"))
                        for prediction, label in matches(predictions, ground, class_aware=False))
    ap = average_precision(images, predictions, ground)
    records = []
    for name, count in counts.items():
        tp, fp, fn = (count[key] for key in ("tp", "fp", "fn"))
        p = tp/(tp+fp) if tp+fp else None
        r = tp/(tp+fn) if tp+fn else None
        f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
        records.append({"vehicle_class": name, "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
                        "f1": f1, "ap50": ap[name][0], "ap50_95": ap[name][1]})
    return records, [{"actual": row[0], "predicted": row[1], "count": value}
                     for row, value in confusion.items()], errors


def write_rows(lake, table, rows, fields):
    sql = lake.connection
    sql.register("evaluation_rows", pa.Table.from_pylist(rows, schema=pa.schema(fields)))
    try:
        replace(lake, "gold", table, "SELECT * FROM evaluation_rows")
    finally:
        sql.unregister("evaluation_rows")


def build(lake, annotation_path=ANNOTATIONS):
    payload = annotation_path.read_bytes() if annotation_path and annotation_path.is_file() else None
    gold = lake.connection.execute("SELECT fingerprint FROM cctv.gold.build_state").fetchone()[0]
    annotation_digest = hashlib.sha256(payload).hexdigest() if payload is not None else None
    version = signature([2, gold, annotation_digest])
    if stage_is_current(lake, "gold", version, TABLES, state="evaluation_state"):
        return False
    with commit(lake, "Gold evaluation sample and ground-truth metrics"):
        sample_captures(lake)
        selected = template(lake)
        images, ground = load_reviewed(json.loads(payload), selected) if payload is not None else ([], [])
        predictions = []
        if images:
            relation = lake.connection
            result = relation.execute("""SELECT path,class_name,conf AS confidence,x1,y1,x2,y2
                                         FROM cctv.silver.detections WHERE path IN (SELECT unnest(?))
                                         ORDER BY source_row""", [[row["file_name"] for row in images]])
            fields = [column[0] for column in result.description]
            predictions = [dict(zip(fields, row)) for row in result.fetchall()]
        metrics, confusion, errors = evaluate(images, predictions, ground) if images else ([], [], [])
        write_rows(lake, "model_status", [{"status": "Evaluated" if images else "Not Evaluated",
                                          "sample_images": len(selected["images"]), "reviewed_images": len(images),
                                          "ground_truth_boxes": len(ground), "saved_predictions": len(predictions),
                                          "iou": IOU, "confidence": CONFIDENCE}],
                   [("status", pa.string()), ("sample_images", pa.int64()), ("reviewed_images", pa.int64()),
                    ("ground_truth_boxes", pa.int64()), ("saved_predictions", pa.int64()),
                    ("iou", pa.float64()), ("confidence", pa.float64())])
        write_rows(lake, "model_metrics", metrics, [("vehicle_class", pa.string())] +
                   [(key, pa.int64()) for key in ("tp", "fp", "fn")] +
                   [(key, pa.float64()) for key in ("precision", "recall", "f1", "ap50", "ap50_95")])
        write_rows(lake, "model_confusion", confusion,
                   [("actual", pa.string()), ("predicted", pa.string()), ("count", pa.int64())])
        fields = [("path", pa.string()), ("class_name", pa.string()), *COORDINATES]
        write_rows(lake, "model_errors", errors, fields + [("error", pa.string()), ("confidence", pa.float64())])
        write_rows(lake, "model_ground_truth", ground, fields)
        boxes_by_image = Counter(row["path"] for row in ground)
        write_rows(lake, "model_reviews",
                   [{"path": row["file_name"], "image_sha256": row["sha256"],
                     "annotation_sha256": annotation_digest, "ground_truth_boxes": boxes_by_image[row["file_name"]]}
                    for row in images],
                   [("path", pa.string()), ("image_sha256", pa.string()), ("annotation_sha256", pa.string()),
                    ("ground_truth_boxes", pa.int64())])
        save_stage(lake, "gold", version, state="evaluation_state")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--export-template", type=Path)
    args = parser.parse_args()
    from src.data_quality import build as build_quality

    with open_lake(args.lake_dir) as lake:
        build(lake, args.annotations)
        build_quality(lake)
        if args.export_template:
            with args.export_template.open("x", encoding="utf-8") as target:
                json.dump(template(lake), target, indent=2)
        print(lake.connection.sql("SELECT * FROM cctv.gold.model_status").df().to_string(index=False))


if __name__ == "__main__":
    main()
