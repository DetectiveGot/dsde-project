from datetime import date
import json
import unittest

import pandas as pd

from src.data_analysis import filter_cells
from src.data_visualization import (
    MISSING, OUTSIDE_SELECTION, VEHICLE_COLORS, camera_map,
    hour_heatmap, road_composition, selection_color, time_line, vehicle_bars, vehicle_family,
)


class TrafficVisualizationTest(unittest.TestCase):
    def test_vehicle_colors_stay_fixed_in_filtered_views(self):
        mix = pd.DataFrame({"vehicle_type": ["Bus"], "share": [.2], "images": [1],
                            "detections": [1], "vehicles_per_image": [1.0]})
        encoding = vehicle_bars(mix).to_dict()["encoding"]["color"]["scale"]
        actual = dict(zip(encoding["domain"], encoding["range"]))
        self.assertEqual({key: actual[key] for key in VEHICLE_COLORS}, VEHICLE_COLORS)
        self.assertEqual(vehicle_family("detail:Van / Minibus"), "Van")
        self.assertEqual(vehicle_family("detail:Taxi"), "Car")
        self.assertEqual(selection_color(["detail:City Bus"]), VEHICLE_COLORS["Bus"])

    def test_composition_uses_all_detections_for_each_road(self):
        mix = pd.DataFrame({
            "road": ["A", "A", "A", "B", "C"], "vehicle_type": ["Sedan", "Car (YOLO)", "Tuk-Tuk", "Taxi", "Taxi"],
            "detections": [4, 2, 1, 0, 0], "vehicles": [10, 10, 10, 8, 0], "images": [5, 5, 5, 3, 1],
        })
        result = road_composition(mix).set_index(["road", "family"])
        self.assertAlmostEqual(result.loc[("A", "Car"), "share"], .6)
        self.assertAlmostEqual(result.loc[("A", "Other"), "share"], .1)
        self.assertAlmostEqual(result.loc[("A", OUTSIDE_SELECTION), "share"], .3)
        self.assertEqual(result.loc[("B", OUTSIDE_SELECTION), "share"], 1)
        self.assertEqual(result.groupby(level="road")["share"].sum().tolist(), [1, 1])

    def test_combined_calendar_and_camera_filters_keep_observed_zeros(self):
        rows = pd.DataFrame({"date": ["2026-08-25", "2026-08-26", "2026-08-26"], "weekday": [1, 2, 2],
                             "hour": [6, 7, 8], "road": ["A", "A", "B"], "camera_id": ["1", "1", "2"],
                             "images": [1, 4, 1], "vehicles": [1, 0, 1]})
        selected = filter_cells(rows, (date(2026, 8, 25), date(2026, 8, 26)), (6, 8), [2], ["A"], ["1"])
        self.assertEqual(selected["images"].tolist(), [4])
        self.assertEqual(selected["vehicles"].tolist(), [0])

    def test_lines_break_and_heatmaps_separate_missing_and_zero(self):
        stats = pd.DataFrame({"date": ["2026-08-25"] * 3, "hour": [6, 7, 8], "images": [1, 0, 1],
                              "detections": [0, 0, 2], "vehicles_per_image": [0, None, 2]})
        line = time_line(stats, "hour", 2, VEHICLE_COLORS["Car"]).to_dict()
        points = next(iter(line["datasets"].values()))
        self.assertEqual([(point["hour"], point["segment"]) for point in points], [(6, 1), (8, 2)])
        heat = hour_heatmap(stats, "date", "Date", 2).to_dict()
        self.assertEqual(heat["layer"][0]["mark"]["color"], MISSING)
        self.assertEqual(heat["layer"][1]["transform"][0]["filter"], "datum.images > 0")
        cells = next(iter(heat["datasets"].values()))
        self.assertEqual([cell["detections"] for cell in cells], [0, None, 2])

    def test_map_uses_proportional_pixel_area_and_separate_status_symbols(self):
        points = pd.DataFrame({
            "camera_id": ["1", "2", "3", "4"], "camera_name": ["A", "B", "C", "D"], "road": ["Road"] * 4,
            "latitude": [13.7, 13.75, 13.8, 13.76], "longitude": [100.49, 100.53, 100.54, 100.55],
            "vehicles_per_image": [1, 4, 0, None], "images": [1, 1, 1, 0], "detections": [1, 4, 0, 0],
        })
        deck = json.loads(camera_map(points, 4, VEHICLE_COLORS["Car"]).to_json())
        layers = {layer["id"]: layer for layer in deck["layers"]}
        self.assertTrue(all(layer["opacity"] == 0.8 for layer in layers.values()))
        positive = layers["positive-rate"]
        one, four = [point["marker_radius"] for point in positive["data"]]
        self.assertAlmostEqual((four / one) ** 2, 4)
        self.assertEqual(positive["radiusUnits"], "pixels")
        self.assertEqual(layers["observed-zero"]["data"][0]["camera_id"], "3")
        self.assertEqual(layers["missing-observation"]["data"][0]["camera_id"], "4")
        self.assertGreaterEqual(deck["initialViewState"]["zoom"], 10)
        self.assertEqual(deck["initialViewState"]["minZoom"], 10)
        self.assertTrue(deck["views"][0]["controller"]["scrollZoom"])
