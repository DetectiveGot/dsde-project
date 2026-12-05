from datetime import date
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src import data_engineering, model_evaluation
from src._common import ROOT
from src.data_engineering import build_gold, build_quality, build_silver, ingest_bronze, open_lake, preview, snapshots


def csv_file(path, names, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(names.split(","))
        writer.writerows(rows)


def fixture(root):
    work = root / "work"
    metadata = root / "metadata.csv"
    csv_file(metadata, "camera_id,location,location_en,location_detail_en,latitude,longitude,ip_address,image_count", [
        ("1", "Test", "On Example Road", "", 13.75, 100.5, "192.0.2.1", 6),
        ("1", "Duplicate camera", "", "", 13.75, 100.5, "", 6),
        ("2", "Invalid coordinate", "", "", "", 100.5, "", 1),
    ])
    stamp = "2026-08-25T06:00:00+07:00"
    rows = [
        ("1/a.jpg", "usable", "", stamp, ""),
        ("1/duplicate.jpg", "rejected", "duplicate_pixels", stamp, "1/a.jpg"),
        ("1/error.jpg", "usable", "", stamp, ""),
        ("1/missing.jpg", "usable", "", stamp, ""),
        ("1/not-timestamped.jpg", "rejected", "invalid_capture_key", "", ""),
        ("1/zero.jpg", "usable", "", "2026-08-26T06:00:00+07:00", ""),
    ]
    csv_file(work / "inventory/manifest.csv",
             "camera_id,path,timestamp,decode_status,quality_status,reject_reason,width,height,size_bytes,sha256,decoded_sha256,mean_luminance,duplicate_of",
            [("1", path, time, "ok", state, reason, 16, 16, 20, hashlib.sha256(path.encode()).hexdigest(),
              "y", 70, duplicate)
              for path, state, reason, time, duplicate in rows])
    (work / "inventory/inventory.json").write_text("{}", encoding="utf-8")
    csv_file(work / "inference/image_results.csv",
             "path,camera_id,timestamp,status,reason,n_vehicles_clean,discarded_boxes", [
                 ("1/a.jpg", "1", stamp, "analyzed", "", 1, 0),
                 ("1/duplicate.jpg", "1", stamp, "rejected", "duplicate_pixels", "", ""),
                 ("1/error.jpg", "1", stamp, "inference_error", "RuntimeError", "", ""),
                 ("1/not-timestamped.jpg", "1", "", "rejected", "invalid_capture_key", "", ""),
                 ("1/zero.jpg", "1", rows[-1][3], "analyzed", "", 0, 0),
             ])
    csv_file(work / "inference/image_counts.csv", "camera_id,timestamp,path,n_vehicles_clean", [
        ("1", stamp, "1/a.jpg", 1), ("1", rows[-1][3], "1/zero.jpg", 0),
    ])
    csv_file(work / "inference/detections.csv", "camera_id,timestamp,path,class_name,conf,x1,y1,x2,y2", [
        ("1", stamp, "1/a.jpg", "car", .8, 1, 1, 9, 9),
        ("1", stamp, "1/a.jpg", "car", .8, 1, 1, 9, 9),
        ("1", stamp, "1/a.jpg", "bus", .8, 1, 1, 17, 9),
        ("1", stamp, "1/absent.jpg", "car", .7, 1, 1, 9, 9),
    ])
    csv_file(work / "inference/rejected_images.csv", "camera_id,path,reject_reason", [
        ("1", "1/duplicate.jpg", "duplicate_pixels"),
    ])
    (work / "inference/run.json").write_text("{}", encoding="utf-8")
    for provider, name, raw in (
        ("openstreetmap", "raw.json", json.dumps({"elements": [
            {"id": 10, "type": "way", "tags": {"name": "Example Road", "highway": "primary"},
             "geometry": [{"lat": 13.75, "lon": 100.50}, {"lat": 13.75, "lon": 100.51}]},
        ]}).encode()),
        ("open_meteo", "raw.json", json.dumps({"hourly": {
            "time": ["2026-08-25T06:00", "2026-08-26T06:00"],
            "temperature_2m": [22, 22], "precipitation": [None, .2], "cloud_cover": [20, 30],
        }}).encode()),
        ("bank_of_thailand", "raw.pdf", b"synthetic PDF fixture"),
    ):
        folder = work / "external" / provider
        folder.mkdir(parents=True)
        (folder / name).write_bytes(raw)
        (folder / "provenance.json").write_text(json.dumps({"sha256": hashlib.sha256(raw).hexdigest()}), encoding="utf-8")
    return metadata, work


def populate(lake, metadata, work):
    parse = data_engineering.external_records
    with patch("src.data_engineering.external_records", side_effect=lambda name, payload: (
            [{"entry": 1, "date": date(2026, 1, 1), "name": "Fixture holiday"}] if name == "holiday_entries"
            else parse(name, payload))):
        ingest_bronze(lake, metadata, work)
    build_silver(lake, reviews=None)
    build_gold(lake)
    model_evaluation.build(lake, annotation_path=None)
    build_quality(lake)


class LakehouseTest(unittest.TestCase):
    def test_medallion_retains_rejects_matches_grain_and_supports_time_travel(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata, work = fixture(root)
            with open_lake(root / "lake", create=True) as lake:
                populate(lake, metadata, work)
                sql = lake.connection
                self.assertEqual(sql.execute("SELECT count(*) FROM cctv.bronze.cctv_metadata").fetchone(), (3,))
                start = int(snapshots(lake).iloc[0].snapshot_id)
                self.assertFalse(ingest_bronze(lake, metadata, work))
                self.assertFalse(build_silver(lake, reviews=None))
                self.assertFalse(build_gold(lake))
                self.assertFalse(build_quality(lake))
                self.assertEqual(int(snapshots(lake).iloc[0].snapshot_id), start)
                self.assertEqual(sql.execute("SELECT count(*) FROM cctv.silver.detections").fetchone(), (1,))
                reasons = sql.execute("SELECT reason FROM cctv.silver.rejected_records").fetchall()
                for reason in ("invalid_fields", "duplicate_key", "duplicate_pixels", "foreign_key"):
                    self.assertIn((reason,), reasons)
                summary = sql.execute("""
                    SELECT sum(images), sum(vehicles), sum(zero_vehicle_images), sum(inference_errors),
                           sum(missing_inference_images), sum(raw_images)
                    FROM cctv.gold.camera_hour
                """).fetchone()
                self.assertEqual(summary, (2, 1, 1, 1, 1, 5))
                self.assertEqual(sql.execute("SELECT hour FROM cctv.silver.images WHERE path='1/a.jpg'").fetchone(), (6,))
                self.assertEqual(sql.execute("""
                    SELECT pearson, spearman, grid_hours FROM cctv.gold.correlations
                    WHERE x='temperature_2m' AND y='normalized_rate'
                """).fetchone(), (None, None, 2))
                self.assertEqual(sql.execute("""
                    SELECT value, denominator FROM cctv.gold.data_quality WHERE metric='join_coverage' AND detail='weather'
                """).fetchone(), (1, 2))
                metadata.write_text(metadata.read_text(encoding="utf-8").replace("Example Road", "Changed Road"), encoding="utf-8")
                self.assertTrue(ingest_bronze(lake, metadata, work))
                self.assertEqual(len(preview(lake, "bronze", "cctv_metadata")), 6)
                self.assertEqual(len(preview(lake, "bronze", "cctv_metadata", snapshot_id=start)), 3)
                self.assertEqual(snapshots(lake).iloc[0].commit_message, "Bronze source revisions")

    def test_gold_is_primary_and_all_lakehouse_tabs_render(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata, work = fixture(root)
            directory = root / "lake"
            with open_lake(directory, create=True) as lake:
                populate(lake, metadata, work)
            with patch.dict("os.environ", {"CCTV_LAKE_DIR": str(directory)}):
                app = AppTest.from_file(str(ROOT / "traffic_dashboard.py"), default_timeout=90).run()
                self.assertFalse(app.exception, list(app.exception))
                self.assertEqual([tab.label for tab in app.tabs][-4:],
                                 ["Lakehouse Explorer", "Data Quality", "Model Evaluation", "Relationships"])
                self.assertEqual(next(w for w in app.selectbox if w.label == "Dataset").value,
                                 "Gold · independent full archive")
                self.assertEqual(next(w for w in app.metric if w.label == "Images analyzed").value, "2")

    def test_coco_ap_and_matching_use_reviewed_annotations(self):
        image = {"id": 1, "file_name": "1/a.jpg", "width": 16, "height": 16, "reviewed": True, "sha256": "a" * 64}
        eligible = {"images": [image], "categories": [{"id": i, "name": name}
                    for name, i in model_evaluation.CATEGORY_IDS.items()]}
        annotation = dict(eligible, info={"annotation_source": "manual_full_frame", "review_notes": "Test fixture"},
                          annotations=[{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 8, 8]}])
        images, truth = model_evaluation.load_reviewed(annotation, eligible)
        predictions = [dict(truth[0], confidence=.9), dict(truth[0], class_name="bus", confidence=.7)]
        metrics, confusion, errors = model_evaluation.evaluate(images, predictions, truth)
        overall = next(row for row in metrics if row["vehicle_class"] == "All")
        self.assertEqual((overall["tp"], overall["fp"], overall["fn"]), (1, 1, 0))
        self.assertAlmostEqual(overall["ap50"], 1.0)
        self.assertAlmostEqual(overall["ap50_95"], 1.0)
        self.assertEqual(errors[0]["error"], "FP")
        self.assertIn({"actual": "background", "predicted": "bus", "count": 1}, confusion)
        image["reviewed"] = False
        self.assertEqual(model_evaluation.load_reviewed(annotation, eligible), ([], []))

    def test_evaluation_rejects_crop_provenance_and_bad_image_identity(self):
        image = {"id": 1, "file_name": "1/a.jpg", "width": 16, "height": 16, "sha256": "a" * 64}
        sample = {"images": [image], "categories": [{"id": i, "name": name}
                  for name, i in model_evaluation.CATEGORY_IDS.items()]}
        annotation = dict(sample, images=[dict(image, reviewed=True)], annotations=[])
        for source in ("", "model_crop"):
            annotation["info"] = {"annotation_source": source, "review_notes": "Test fixture"}
            with self.assertRaisesRegex(ValueError, "manual_full_frame"):
                model_evaluation.load_reviewed(annotation, sample)
        annotation["info"]["annotation_source"] = "manual_full_frame"
        annotation["images"][0]["sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            model_evaluation.load_reviewed(annotation, sample)
        annotation["images"][0]["sha256"] = image["sha256"]
        box = {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 8, 8]}
        annotation["annotations"] = [box, dict(box, id=2)]
        with self.assertRaisesRegex(ValueError, "duplicate ground-truth boxes"):
            model_evaluation.load_reviewed(annotation, sample)

    def test_reviewed_empty_frame_is_logged_and_counted_without_truth_boxes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata, work = fixture(root)
            with open_lake(root / "lake", create=True) as lake:
                populate(lake, metadata, work)
                annotation = model_evaluation.template(lake)
                annotation["info"] = {"annotation_source": "manual_full_frame", "review_notes": "Test fixture"}
                frame = next(row for row in annotation["images"] if row["file_name"] == "1/zero.jpg")
                frame["reviewed"] = True
                path = root / "annotations.json"
                path.write_text(json.dumps(annotation), encoding="utf-8")
                self.assertTrue(model_evaluation.build(lake, path))
                self.assertTrue(build_quality(lake))
                sql = lake.connection
                self.assertEqual(sql.execute("SELECT path,image_sha256,ground_truth_boxes FROM cctv.gold.model_reviews")
                                 .fetchall(), [("1/zero.jpg", frame["sha256"], 0)])
                self.assertEqual(sql.execute("SELECT value,denominator FROM cctv.gold.data_quality "
                                             "WHERE metric='annotation_review_coverage'").fetchone(), (1, 2))
                self.assertEqual(sql.execute("SELECT ap50,ap50_95 FROM cctv.gold.model_metrics WHERE vehicle_class='All'")
                                 .fetchone(), (None, None))
