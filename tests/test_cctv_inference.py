from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import pandas as pd

from src.cctv_inference import clean_boxes, detect_batch, export_run, open_run, write_result
from src.cctv_ingest import file_digest, write_json
from src.traffic_analysis import detection_images, validate_run, write_gzip_csv
from src.validate_inference import validate_full_run


class InferenceOutputTest(unittest.TestCase):
    def test_failed_batch_leaves_no_partial_checkpoint(self):
        with TemporaryDirectory() as folder, closing(open_run(Path(folder) / "checkpoint.sqlite3", {})) as db:
            names = dict(enumerate(["car", "motorcycle", "bus", "truck"]))
            boxes = SimpleNamespace(data=SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=list)))
            result = SimpleNamespace(boxes=boxes, names=names)
            model = SimpleNamespace(names=names, predict=lambda *args, **kwargs: [result, result])
            photo = SimpleNamespace(width=16, height=16)
            stamp = "2026-08-25T07:00:00+07:00"
            first = SimpleNamespace(path="1/first.jpg", camera_id="1", timestamp=stamp)
            second = SimpleNamespace(path="1/second.jpg", camera_id=None, timestamp=stamp)
            settings = {"conf": .15, "iou": .45, "imgsz": 960, "max_det": 300, "device": "cpu", "agnostic_nms": True}
            with self.assertRaises(sqlite3.IntegrityError):
                detect_batch(model, db, [(first, photo), (second, photo)], settings)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM images").fetchone()[0], 0)
            second.camera_id = "1"
            detect_batch(model, db, [(first, photo), (second, photo)], settings)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM images").fetchone()[0], 2)

    def test_full_validation_reconciles_rejects_and_image_dimensions(self):
        with TemporaryDirectory() as folder:
            inventory = Path(folder)
            run = inventory / "run"
            run.mkdir()
            row = SimpleNamespace(path="1/valid.jpg", camera_id="1", timestamp="2026-08-25T07:00:00+07:00")
            reject = SimpleNamespace(path="1/frozen.jpg", camera_id="1", timestamp="2026-08-25T07:10:00+07:00")
            manifest = inventory / "manifest.csv"
            pd.DataFrame([dict(vars(row), width=16, height=16, quality_status="usable", reject_reason=""),
                          dict(vars(reject), width=16, height=16, quality_status="rejected",
                               reject_reason="duplicate_pixels")]).to_csv(manifest, index=False)
            cameras = pd.DataFrame({"camera_id": ["1"]})
            cameras.to_csv(inventory / "cameras_clean.csv", index=False)
            config = {"scope": "full", "manifest_sha256": file_digest(manifest), "settings": {"conf": .15}}
            write_json(inventory / "inventory.json", {**config, "manifest_rows": 2, "camera_ids": ["1"]})
            db = open_run(run / "checkpoint.sqlite3", config)
            with db:
                write_result(db, row, "analyzed", detections=[], discarded=0)
                write_result(db, reject, "rejected", "duplicate_pixels")
            export_run(db, run, cameras, config, 0)
            checked = validate_full_run(run, inventory)
            self.assertEqual((checked["analyzed"], checked["rejected"], checked["zero_detection_images"]), (1, 1, 1))
            write_result(db, row, "analyzed", detections=[("car", .9, 1, 1, 17, 15)], discarded=0)
            export_run(db, run, cameras, config, 0)
            db.close()
            with self.assertRaisesRegex(ValueError, "inconsistent clean box"):
                validate_full_run(run, inventory)

    def test_gzip_output_is_independent_of_temporary_filename(self):
        with TemporaryDirectory() as folder:
            first = Path(folder) / "first.csv.gz"
            second = Path(folder) / "second.csv.gz"
            frame = pd.DataFrame({"camera_id": ["001"], "images": [1], "vehicles": [0]})
            write_gzip_csv(first, frame)
            write_gzip_csv(second, frame)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(pd.read_csv(first)["vehicles"].tolist(), [0])

    def test_clean_boxes_clips_and_rejects_invalid_boxes(self):
        rows = [(-4, 3, 18, 22, .9, 1), (1, 1, 4, 4, .9, 2),
                (10, 10, 8, 20, .7, 1), (float("nan"), 1, 3, 4, .9, 1)]
        clean, discarded = clean_boxes(rows, {1: "car", 2: "person"}, 16, 16, .15)
        self.assertEqual(clean, [("car", .9, 0, 3, 16, 16)])
        self.assertEqual(discarded, 3)

    def test_run_resumes_and_exports_zeros_separately_from_errors(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            config = {"scope": "pilot"}
            stamp = "2026-08-25T07:00:00+07:00"
            zero = SimpleNamespace(path="1/zero.jpg", camera_id="1", timestamp=stamp)
            retry = SimpleNamespace(path="1/retry.jpg", camera_id="1", timestamp=stamp)
            failure = SimpleNamespace(path="1/error.jpg", camera_id="1", timestamp=stamp)
            db = open_run(run / "checkpoint.sqlite3", config)
            write_result(db, zero, "analyzed", detections=[], discarded=0)
            write_result(db, retry, "inference_error", "RuntimeError")
            write_result(db, failure, "inference_error", "RuntimeError")
            db.close()
            with self.assertRaisesRegex(ValueError, "Run settings changed"):
                open_run(run / "checkpoint.sqlite3", {"scope": "full"})
            db = open_run(run / "checkpoint.sqlite3", config)
            box = ("bus", .82, 2, 3, 14, 15)
            write_result(db, retry, "analyzed", detections=[box], discarded=0)
            write_result(db, retry, "analyzed", detections=[box], discarded=0)
            summary = export_run(db, run, pd.DataFrame({"camera_id": ["1"]}), config, 0)
            db.close()
            self.assertEqual(summary["image_status"], {"analyzed": 2, "inference_error": 1})
            self.assertEqual(validate_run(run)["detections"], 1)
            images = detection_images(run, independent=True)
            self.assertEqual(sorted(images["vehicles"].tolist()), [0, 1])
            self.assertEqual(images["accepted_labels"].sum(), 0)
            (run / "detections.csv").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "output changed"):
                validate_run(run)
