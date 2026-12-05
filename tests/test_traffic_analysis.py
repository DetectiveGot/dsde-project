import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.data_analysis import (
    BOX_KEY,
    EQUAL_HOURS,
    EQUAL_IMAGES,
    YOLO_COLUMNS,
    build_camera_hours,
    detection_images,
    matched_camera_hours,
    summarize,
    type_mix,
)
from src.spatial_analysis import UNKNOWN_ROAD
from src.vehicle_detection import IMAGE_KEY


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


class TrafficAnalysisTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "archive"
        self.metadata = self.root / "metadata.csv"
        self.count_file = self.root / "detection_image_counts_full_yolo26l_clean.csv"
        self.box_file = self.root / "detections_full_yolo26l_clean.csv"
        self.classifier_file = self.root / "detections_full_classified.csv"
        cameras = [
            ("001", "Lat Phrao footbridge", "Footbridge on Lat Phrao Road", "From Rama 9 Road", 13.81, 100.56),
            ("002", "A junction", "A junction", "From Rama 9 Road", 13.74, 100.53),
        ]
        write_csv(self.metadata, ["camera_id", "camera_name", "location_en", "location_detail_en", "latitude", "longitude"], cameras)
        first = self.capture("001", "20260825_060000")
        second = self.capture("001", "20260825_061000")
        empty = self.capture("002", "20260825_061000")
        unmatched = self.capture("001", "20260825_080000")
        next_day = self.capture("001", "20260826_060000")
        second_day = self.capture("002", "20260826_060000")
        reject = self.capture("002", "20260825_070000")
        self.capture("001", "20260825_062000")  # Present in archive and absent from either result file.
        self.images = [
            ("001", "2026-08-24T23:00:00Z", first, 2),
            ("001", "2026-08-25T06:10:00+07:00", second, 1),
            ("002", "2026-08-25T06:10:00+07:00", empty, 0),
            ("001", "2026-08-25T08:00:00+07:00", unmatched, 0),
            ("001", "2026-08-26T06:00:00+07:00", next_day, 0),
            ("002", "2026-08-26T06:00:00+07:00", second_day, 1),
        ]
        self.boxes = [
            ("001", "2026-08-25T06:00:00+07:00", first, "car", 0.9, 1, 2, 6, 7),
            ("001", "2026-08-25T06:00:00+07:00", first, "truck", 0.9, 8, 2, 10, 7),
            (*self.images[1][:3], "car", 0.8, 4, 5, 6, 7),
            (*self.images[-1][:3], "motorcycle", 0.7, 4, 5, 6, 7),
        ]
        write_csv(self.count_file, [*IMAGE_KEY, "n_vehicles_clean"], self.images)
        write_csv(self.box_file, BOX_KEY, self.boxes)
        write_csv(self.classifier_file, [*BOX_KEY, "type_final"], [
            (*self.boxes[0], "Taxi"), (*self.boxes[-1], "Unknown"),
        ])
        write_csv(self.root / "rejected_images.csv", ["camera_id", "path"], [("002", reject.replace("/", "\\"))])

    def capture(self, camera, stamp):
        path = self.archive / camera / f"{camera}_test_{stamp}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return f"data/raw/cctv_images/{camera}/{path.name}"

    def test_reconcile_existing_classes_and_archive_coverage(self):
        cells = build_camera_hours(self.root, self.metadata, images_dir=self.archive)
        self.assertEqual(len(cells), 96)
        self.assertEqual(cells["images"].sum(), 6)
        self.assertEqual(cells["zero_vehicle_images"].sum(), 3)
        self.assertEqual(cells["vehicles"].sum(), 4)
        self.assertEqual(cells["raw_images"].sum(), 8)
        self.assertEqual(cells["rejected_images"].sum(), 1)
        self.assertEqual(cells["classifier_rows"].sum(), 2)
        self.assertEqual(cells["accepted_labels"].sum(), 1)
        self.assertEqual(cells["detail:Taxi"].sum(), 1)
        self.assertEqual(cells["detail:Motorcycle (YOLO)"].sum(), 1)
        for prefix in ("yolo:", "detail:"):
            self.assertTrue(cells.filter(like=prefix).sum(axis=1).eq(cells["vehicles"]).all())
        indexed = cells.set_index(["camera_id", "date", "hour"])
        hour = indexed.loc[("001", "2026-08-25", 6)]
        self.assertEqual((hour["raw_images"], hour["images"], hour["vehicles"]), (3, 2, 3))
        self.assertEqual(hour["road"], "Lat Phrao Road")
        self.assertEqual(indexed.loc[("002", "2026-08-25", 6), "road"], UNKNOWN_ROAD)

    def test_missing_and_zero_images_and_weighted_type_averages(self):
        cells = build_camera_hours(self.root, self.metadata)
        self.assertTrue(cells["raw_images"].isna().all())
        first_day = cells[cells["date"].eq("2026-08-25")]
        by_hour = summarize(first_day, ["hour"], ["yolo:Car"], EQUAL_HOURS).set_index("hour")
        self.assertEqual(by_hour.loc[6, "images"], 3)
        self.assertEqual(by_hour.loc[6, "vehicles_per_image"], 0.5)
        self.assertAlmostEqual(by_hour.loc[6, "detection_share"], 2 / 3)
        self.assertTrue(pd.isna(by_hour.loc[7, "vehicles_per_image"]))
        self.assertEqual(by_hour.loc[8, "vehicles_per_image"], 0)
        self.assertTrue(pd.isna(by_hour.loc[8, "detection_share"]))
        direct = summarize(first_day, ["hour"], ["yolo:Car"], EQUAL_IMAGES).set_index("hour")
        self.assertAlmostEqual(direct.loc[6, "vehicles_per_image"], 2 / 3)
        mix = type_mix(first_day, ["hour"], YOLO_COLUMNS, EQUAL_HOURS)
        self.assertAlmostEqual(mix.query("hour == 6")["share"].sum(), 1)
        self.assertEqual(mix.query("hour == 6 and vehicle_type == 'Car'")["vehicles_per_image"].iloc[0], 0.5)

    def test_matched_days_require_the_same_camera_and_clock_hour(self):
        cells = build_camera_hours(self.root, self.metadata)
        matched = matched_camera_hours(cells, ["2026-08-25", "2026-08-26"])
        self.assertEqual(set(matched["hour"]), {6})
        self.assertEqual(matched.groupby("date")["camera_id"].nunique().tolist(), [2, 2])
        self.assertEqual(matched["images"].sum(), 5)

    def test_verified_road_override(self):
        overrides = self.root / "roads.csv"
        write_csv(overrides, ["camera_id", "road"], [("002", "Verified Road")])
        cells = build_camera_hours(self.root, self.metadata, roads_path=overrides)
        second = cells[cells["camera_id"].eq("002")]
        self.assertEqual(second["road"].unique().tolist(), ["Verified Road"])
        self.assertEqual(second["road_source"].unique().tolist(), ["Road override"])

    def test_reject_inconsistent_detector_exports(self):
        write_csv(self.box_file, BOX_KEY, self.boxes[:-2] + self.boxes[-1:])
        with self.assertRaisesRegex(ValueError, "Per-image detection totals disagree"):
            detection_images(self.root)

    def test_reject_classifier_rows_from_a_different_run(self):
        write_csv(self.classifier_file, [*BOX_KEY, "type_final"], [(*self.boxes[0][:-1], 999, "Taxi")])
        with self.assertRaisesRegex(ValueError, "do not match"):
            detection_images(self.root)

    def test_keep_processed_images_when_all_detections_are_zero(self):
        write_csv(self.count_file, [*IMAGE_KEY, "n_vehicles_clean"], [(*row[:3], 0) for row in self.images])
        write_csv(self.box_file, BOX_KEY, [])
        write_csv(self.classifier_file, [*BOX_KEY, "type_final"], [])
        cells = build_camera_hours(self.root, self.metadata)
        details = cells.filter(like="detail:").columns.tolist()
        stats = summarize(cells, [], details, EQUAL_HOURS).iloc[0]
        self.assertEqual(len(details), 4)
        self.assertEqual(stats["images"], 6)
        self.assertEqual(stats["zero_vehicle_images"], 6)
        self.assertEqual(stats["vehicles_per_image"], 0)
        self.assertTrue(pd.isna(stats["detection_share"]))


if __name__ == "__main__":
    unittest.main()
