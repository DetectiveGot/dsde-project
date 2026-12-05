from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.traffic_analysis import ROOT


class DashboardSmokeTest(unittest.TestCase):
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
