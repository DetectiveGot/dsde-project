from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.traffic_analysis import ROOT


class DashboardSmokeTest(unittest.TestCase):
    def test_weather_filters_enriched_scopes_and_keeps_the_matched_comparison(self):
        with TemporaryDirectory() as temp:
            baseline = Path(temp) / "data/processed/traffic_analysis/camera_hour.csv.gz"
            baseline.parent.mkdir(parents=True)
            samples = pd.DataFrame({
                "camera_id": ["1", "1", "1", "2"], "camera_name": ["A", "A", "A", "B"],
                "road": ["East", "East", "East", "West"], "road_source": "Camera location",
                "latitude": [13.7, 13.7, 13.7, 13.8], "longitude": [100.5, 100.5, 100.5, 100.6],
                "location_detail_en": "", "date": ["2026-08-25", "2026-08-26", "2026-08-27", "2026-08-26"],
                "hour": 6, "images": [2, 3, 5, 4], "vehicles": [5, 0, 9, 8],
                "zero_vehicle_images": [0, 3, 0, 0], "raw_images": [2, 3, 5, 4], "rejected_images": 0,
                "accepted_labels": 0, "yolo:Car": [5, 0, 9, 8], "yolo:Motorcycle": 0, "yolo:Truck": 0, "yolo:Bus": 0,
            })
            samples.to_csv(baseline, index=False)
            samples.assign(precipitation=[.09, .1, None, 1]).to_csv(
                baseline.with_name("camera_hour_external.csv.gz"), index=False)
            with patch("src.traffic_analysis.DEFAULT_OUTPUT", baseline):
                app = AppTest.from_file(str(ROOT / "traffic_dashboard.py"), default_timeout=30).run()
                self.assertFalse(app.exception)
                self.assertFalse(any(field.label == "Weather" for field in app.selectbox))
                next(field for field in app.selectbox if field.label == "Dataset").select(
                    "Enriched baseline · inherited detections")
                app.run()
                next(field for field in app.multiselect if field.label == "Roads").set_value(["East"])
                app.run()
                next(field for field in app.multiselect if field.label == "Cameras").set_value(["1"])
                app.run()
                for weather, images, detections in [("All weather", 10, 14), ("Rainy", 3, 0), ("Dry", 2, 5)]:
                    next(field for field in app.selectbox if field.label == "Weather").select(weather)
                    app.run()
                    self.assertFalse(app.exception)
                    metrics = {metric.label: metric.value for metric in app.metric}
                    self.assertEqual(metrics["Images analyzed"], str(images))
                    self.assertEqual(metrics["Vehicle detections"], str(detections))
                    coverage = next(frame.value for frame in app.dataframe if "raw_images" in frame.value)
                    self.assertEqual(coverage["images"].sum(), images)
                    matched = next(frame.value for frame in app.dataframe if "Weather" in frame.value)
                    self.assertEqual(matched.set_index("Weather")["Analyzed images"].to_dict(), {"Dry": 2, "Rainy": 3})
                app.date_input[0].set_value((date(2026, 8, 26), date(2026, 8, 26)))
                app.run()
                self.assertFalse(app.exception)
                self.assertTrue(any("No camera-hours match" in message.value for message in app.warning))
                self.assertTrue(any("comparison needs analyzed images" in message.value for message in app.info))

    def test_baseline_independent_runs_and_empty_selection(self):
        with TemporaryDirectory() as temp:
            data = Path(temp) / "data"
            baseline = data / "processed/traffic_analysis/camera_hour.csv.gz"
            pilot = data / "interim/pilot/camera_hour.csv.gz"
            baseline.parent.mkdir(parents=True)
            pilot.parent.mkdir(parents=True)
            samples = pd.DataFrame({
                "camera_id": ["1", "1"], "camera_name": ["Sample", "Sample"],
                "road": ["Sample Road", "Sample Road"], "road_source": ["Camera location", "Camera location"],
                "latitude": [13.7, 13.7], "longitude": [100.5, 100.5], "location_detail_en": ["", ""],
                "date": ["2026-08-25", "2026-08-25"], "hour": [0, 6], "images": [0, 2], "vehicles": [0, 3],
                "zero_vehicle_images": [0, 1], "raw_images": [0, 2], "rejected_images": [0, 0],
                "accepted_labels": [0, 0], "yolo:Car": [0, 3], "yolo:Motorcycle": [0, 0],
                "yolo:Truck": [0, 0], "yolo:Bus": [0, 0],
            })
            samples.to_csv(baseline, index=False)
            full = baseline.with_name("camera_hour_independent.csv.gz")
            samples.assign(images=[0, 4], raw_images=[0, 4], dataset_version="independent_full").to_csv(full, index=False)
            samples.assign(images=[0, 1], vehicles=[0, 0], zero_vehicle_images=[0, 1], raw_images=None,
                           dataset_version="independent_pilot", **{"yolo:Car": [0, 0]}).to_csv(pilot, index=False)
            with patch("src.traffic_analysis.DEFAULT_OUTPUT", baseline):
                app = AppTest.from_file(str(ROOT / "traffic_dashboard.py"), default_timeout=30).run()
                self.assertFalse(app.exception)
                self.assertEqual({metric.label: metric.value for metric in app.metric}["Vehicle detections"], "3")
                next(field for field in app.selectbox if field.label == "Dataset").select("Independent full archive")
                app.run()
                self.assertFalse(app.exception)
                self.assertEqual({metric.label: metric.value for metric in app.metric}["Images analyzed"], "4")
                next(field for field in app.selectbox if field.label == "Dataset").select("Independent pilot")
                app.run()
                self.assertFalse(app.exception)
                self.assertEqual({metric.label: metric.value for metric in app.metric}["Vehicle detections"], "0")
                next(field for field in app.slider if field.label == "Hour of day (Bangkok)").set_value((0, 0))
                app.run()
                self.assertFalse(app.exception)
                self.assertEqual({metric.label: metric.value for metric in app.metric}["Vehicle detections"], "—")
