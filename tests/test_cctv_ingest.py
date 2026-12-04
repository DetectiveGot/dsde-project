from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
from PIL import Image

from src.cctv_ingest import build_inventory, capture_time, official_cameras


class CCTVIngestTest(unittest.TestCase):
    def test_metadata_capture_keys_and_quality_states(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            metadata = root / "cctv_info.csv"
            pd.DataFrame([{
                "camera_id": "001", "location": "Local name", "location_en": "connect BMAcctv",
                "location_detail_en": "0", "latitude": 13.7, "longitude": 100.5, "image_count": 5,
                "ip_address": "omitted",
            }]).to_csv(metadata, index=False)
            cameras = official_cameras(metadata)
            self.assertEqual(cameras.loc[0, "camera_name"], "Local name")
            self.assertEqual(cameras.loc[0, "camera_id"], "001")
            self.assertNotIn("ip_address", cameras.columns)
            folder = root / "images" / "001"
            folder.mkdir(parents=True)
            first = folder / "001_a_20260825_062000.jpg"
            Image.new("RGB", (16, 16), (20, 20, 20)).save(first)
            (folder / "001_a_20260825_063000.jpg").write_bytes(first.read_bytes())
            Image.new("RGB", (16, 16), "white").save(folder / "001_b_20260825_062000.jpg")
            (folder / "001_bad_20260825_064000.jpg").write_bytes(b"not a JPEG")
            (folder / "002_wrong_20260825_065000.jpg").write_bytes(first.read_bytes())
            result = build_inventory(metadata, root / "images", root / "output", workers=2)
            self.assertEqual(result["scope"], "full")
            self.assertEqual(result["archived_images"], 5)
            self.assertEqual(result["status_counts"], {"rejected": 4, "low_light": 1})
            self.assertEqual(result["rejection_counts"], {
                "invalid_capture_key": 1, "duplicate_timestamp": 1, "duplicate_image": 1, "decode_failed": 1,
            })
            manifest = pd.read_csv(root / "output/manifest.csv")
            low_light = manifest.loc[manifest["quality_status"].eq("low_light")].iloc[0]
            self.assertEqual(low_light["timestamp"], "2026-08-25T06:20:00+07:00")
            self.assertEqual(low_light["decode_status"], "ok")

    def test_reject_impossible_calendar_date(self):
        self.assertIsNone(capture_time("001", "001_a_20260230_060000.jpg"))
