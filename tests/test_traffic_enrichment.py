import unittest

import pandas as pd

from src.enrich_traffic import join_providers, road_crosswalk
from src.traffic_analysis import UNKNOWN_ROAD
from src.traffic_insights import findings, rainy_hours


class TrafficEnrichmentTest(unittest.TestCase):
    def test_weather_classification_keeps_unknown_separate_from_dry(self):
        readings = pd.Series([0, .09, .1, .4, None], dtype="Float64")
        expected = pd.Series([False, False, True, True, pd.NA], dtype="boolean")
        pd.testing.assert_series_equal(rainy_hours(readings), expected)

    def test_road_crosswalk_requires_an_official_name_match(self):
        cameras = pd.DataFrame({"camera_id": ["1", "2"], "latitude": [13.7, 13.7], "longitude": [100.5, 100.5],
                                "road": ["Sam Sen Road", UNKNOWN_ROAD]})
        roads = [{"osm_way_id": 10, "name": "Nearby", "name_en": "Nearby Road", "name_th": "", "alt_name": "",
                  "highway": "residential", "geometry": [[13.699, 100.5], [13.701, 100.5]]},
                 {"osm_way_id": 11, "name": "Samsen", "name_en": "Samsen Rd", "name_th": "", "alt_name": "",
                  "highway": "primary", "geometry": [[13.699, 100.5002], [13.701, 100.5002]]}]
        crosswalk = road_crosswalk(cameras, roads)
        self.assertEqual(crosswalk["nearest_candidate"].tolist(), ["Nearby Road", "Nearby Road"])
        self.assertEqual(crosswalk["road_match_status"].tolist(), ["name_and_geometry", "review_required"])
        self.assertEqual(crosswalk.loc[0, "road_class"], "primary")
        self.assertTrue(pd.isna(crosswalk.loc[1, "road_class"]))

        cells = cameras[["camera_id", "road"]].assign(date="2026-08-25", hour=6, images=[1, 0], vehicles=[0, 0])
        weather = pd.DataFrame({"date": ["2026-08-25"], "hour": [6], "time": ["2026-08-25T06:00"], "precipitation": [0]})
        calendar = pd.DataFrame({"date": ["2026-08-25"], "financial_holiday": [False]})
        joined = join_providers(cells, crosswalk, weather, calendar)
        self.assertEqual(joined["images"].tolist(), [1, 0])
        self.assertEqual(joined["precipitation"].tolist(), [0, 0])
        self.assertEqual(joined["financial_holiday"].tolist(), [False, False])
        reviewed = crosswalk.assign(official_road_label=[UNKNOWN_ROAD, UNKNOWN_ROAD],
                                    reviewed_road_label=["Sam Sen Road", None])
        self.assertEqual(join_providers(cells, reviewed, weather, calendar).loc[0, "road_class"], "primary")

    def test_rain_comparison_matches_conditions_per_camera_and_hour(self):
        rows = pd.DataFrame({
            "camera_id": ["1", "1", "2", "2"], "date": ["2026-08-25", "2026-08-26"] * 2,
            "hour": [6, 6, 6, 6], "images": [4, 1, 5, 0], "vehicles": [8, 0, 50, 0],
            "yolo:Car": [8, 0, 50, 0], "precipitation": [0, 1, 0, 1],
        })
        result = findings(rows, ["yolo:Car"])["rain_comparison"]
        self.assertEqual(result["matched_camera_clock_hours"], 1)
        self.assertEqual([row["detections_per_image"] for row in result["periods"]], [2, 0])
        self.assertEqual([row["images"] for row in result["periods"]], [4, 1])
