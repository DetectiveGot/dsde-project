from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from PIL import Image

from src.data_extraction import collect_providers, save_provenance
from src.vehicle_detection import prepare_inventory


class PipelineRunnerTest(unittest.TestCase):
    def test_reuses_checked_inventory_and_rejects_changed_inputs(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "images"
            camera = archive / "1"
            camera.mkdir(parents=True)
            source = camera / "1_view_20260825_060000.png"
            Image.new("RGB", (16, 16), "white").save(source)
            metadata = root / "cctv_info.csv"
            pd.DataFrame([{"camera_id": "1", "location": "Test", "location_en": "",
                           "location_detail_en": "", "latitude": 13.7, "longitude": 100.5,
                           "image_count": 1}]).to_csv(metadata, index=False)
            work = root / "pipeline"
            work.mkdir()
            with patch("src.vehicle_detection.verify_weights", return_value={"sha256": "model"}):
                inventory = prepare_inventory(work, metadata, archive, workers=1)
                self.assertTrue((inventory / "manifest.csv").is_file())
                with patch("src.vehicle_detection.build_inventory") as rebuild:
                    self.assertEqual(prepare_inventory(work, metadata, archive, workers=1), inventory)
                    rebuild.assert_not_called()
                Image.new("RGB", (24, 24), "blue").save(source)
                with self.assertRaisesRegex(ValueError, "Inputs changed"):
                    prepare_inventory(work, metadata, archive, workers=1)

    def test_collection_resume_reuses_only_verified_responses(self):
        with TemporaryDirectory() as temp:
            external = Path(temp)
            start = date(2026, 8, 25)
            endpoint = "https://example.com/overpass"

            def save(folder, name, filename, url):
                save_provenance(folder / name, name, url, {}, b"test response", "test", filename, 1)

            save(external, "openstreetmap", "raw.json", endpoint)
            save(external, "open_meteo", "raw.json", "https://example.com/weather")
            (external / "open_meteo/raw.json").write_bytes(b"changed")
            with (patch("src.data_extraction.capture_dates", return_value=(start, start)),
                  patch("src.data_extraction.collect_roads") as roads,
                  patch("src.data_extraction.collect_weather") as weather,
                  patch("src.data_extraction.collect_calendar") as calendar):
                collect_providers(Path("inventory"), external, endpoint)
                roads.assert_not_called()
                weather.assert_called_once_with(external, start, start)
                calendar.assert_called_once_with(external, start, start)
