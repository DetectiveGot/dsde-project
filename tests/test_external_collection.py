from datetime import date
import json
import unittest

from src.collect_external import WEATHER_UNITS, parse_calendar, road_records, weather_records


class CollectionValidationTest(unittest.TestCase):
    def test_weather_checks_local_hours_and_keeps_missing_values_distinct(self):
        today = date(2026, 8, 25)
        doc = {"timezone": "Asia/Bangkok", "utc_offset_seconds": 25200, "hourly_units": WEATHER_UNITS,
               "latitude": 13.75, "longitude": 100.5,
               "hourly": {"time": [f"2026-08-25T{hour:02d}:00" for hour in range(24)],
                          "temperature_2m": [27.5] * 24, "cloud_cover": [60] * 24,
                          "precipitation": [0, None] + [1] * 22}}
        rows, _ = weather_records(json.dumps(doc), today, today)
        self.assertEqual(rows["hour"].tolist(), list(range(24)))
        self.assertEqual(rows["precipitation"].isna().sum(), 1)
        self.assertEqual(rows.loc[0, "precipitation"], 0)
        doc["hourly"]["time"][1] = doc["hourly"]["time"][0]
        with self.assertRaisesRegex(ValueError, "missing, duplicate"):
            weather_records(json.dumps(doc), today, today)

    def test_roads_reject_incomplete_results(self):
        with self.assertRaisesRegex(ValueError, "complete road response"):
            road_records(json.dumps({"remark": "Timeout", "elements": []}))
        with self.assertRaisesRegex(ValueError, "no named roads"):
            road_records(json.dumps({"osm3s": {"timestamp_osm_base": "2026-08-25T08:00:00Z"}, "elements": []}))

    def test_calendar_does_not_turn_unvalidated_document_into_no_holiday(self):
        with self.assertRaisesRegex(ValueError, "2026 financial-institutions circular"):
            parse_calendar("No valid source")
        with self.assertRaisesRegex(ValueError, "19 unique"):
            parse_calendar("No. 31/2568 (2026)\n 1. Thursday 1st January New Year's Day")
