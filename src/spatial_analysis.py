"""Use camera coordinates and named roads to compare detections across Bangkok."""

from math import cos, radians
import re
import unicodedata

import numpy as np
import pandas as pd

from src._common import read_csv


# Geographic coordinates and camera road labels

UNKNOWN_ROAD = "Road unspecified"

LOCATION_FIELDS = [
    "camera_id", "camera_name", "road", "road_source", "latitude", "longitude", "location_detail_en",
]


def camera_metadata(path, roads_path=None):
    columns = ["camera_id", "camera_name", "location_en", "location_detail_en", "latitude", "longitude"]
    return assign_camera_roads(read_csv(path, columns), roads_path)


def assign_camera_roads(cameras, roads_path=None, *, restrict_to_scope=False):
    cameras = cameras.copy()
    if cameras["camera_id"].isna().any() or cameras["camera_id"].duplicated().any():
        raise ValueError("Camera metadata must have one row per camera ID.")

    # Use the camera location itself. Direction descriptions can name a different road.
    location = cameras["location_en"].fillna("").str.strip()
    road = location.str.extract(r"\bon\s+([\w /'’-]+\s+Road)\b", expand=False)
    named_road = location.str.extract(r"(?:^|,\s*)([\w /'’-]+\s+Road)(?:\s*\([^)]*\))?$", expand=False)
    road = road.fillna(named_road).replace({"Ratchapruek Road": "Ratchaphruek Road"})
    cameras["road"] = road.fillna(UNKNOWN_ROAD)
    cameras["road_source"] = road.notna().map({True: "Camera location", False: "Unspecified"})
    if roads_path is not None:
        roads = read_csv(roads_path, ["camera_id", "road"])
        roads["road"] = roads["road"].str.strip()
        if restrict_to_scope:
            roads = roads.loc[roads["camera_id"].isin(cameras["camera_id"])]
        if (roads["camera_id"].isna().any() or roads["camera_id"].duplicated().any()
                or not roads["camera_id"].isin(cameras["camera_id"]).all()
                or roads["road"].isna().any() or roads["road"].eq("").any()):
            raise ValueError("Road overrides require unique known camera IDs and nonempty road names.")
        override = cameras["camera_id"].map(roads.set_index("camera_id")["road"])
        cameras["road"] = override.fillna(cameras["road"])
        cameras.loc[override.notna(), "road_source"] = "Road override"

    valid_coordinates = cameras["latitude"].between(-90, 90) & cameras["longitude"].between(-180, 180)
    cameras.loc[~valid_coordinates, ["latitude", "longitude"]] = float("nan")
    return cameras.drop(columns="location_en")


# Road matching by name and geometry, with corroborated road classification

SEARCH_RADIUS_M = 90


def normalized_road(name):
    name = unicodedata.normalize("NFKC", name).casefold().strip()
    name = re.sub(r"^ถนน\s*|\s+(?:road|rd)\.?$", "", name)
    return "".join(character for character in name if character.isalnum() or unicodedata.category(character).startswith("M"))


def segment_distance(latitude, longitude, geometry):
    # Local metric approximation over a small neighborhood in Bangkok.
    points = np.asarray(geometry) - [latitude, longitude]
    points *= [111195, 111195 * cos(radians(latitude))]
    origin = points[:-1]
    segment = np.diff(points, axis=0)
    lengths = (segment * segment).sum(axis=1)
    position = np.divide(-(origin * segment).sum(axis=1), lengths, out=np.zeros(len(lengths)), where=lengths > 0)
    return float(np.linalg.norm(origin + segment * position.clip(0, 1)[:, None], axis=1).min())


def road_crosswalk(cameras, roads):
    bounds = np.asarray([
        [min(lat for lat, _ in road["geometry"]), min(lon for _, lon in road["geometry"]),
         max(lat for lat, _ in road["geometry"]), max(lon for _, lon in road["geometry"])] for road in roads
    ]).reshape(-1, 4)
    rows = []
    for camera in cameras.itertuples(index=False):
        lat, lon = camera.latitude, camera.longitude
        label = camera.road
        desired_name = normalized_road(label) if label != UNKNOWN_ROAD else ""
        dlat = SEARCH_RADIUS_M / 111195
        dlon = dlat / cos(radians(lat))
        nearby = np.flatnonzero((bounds[:, 0] <= lat + dlat) & (bounds[:, 2] >= lat - dlat) &
                                (bounds[:, 1] <= lon + dlon) & (bounds[:, 3] >= lon - dlon))
        candidates = []
        for index in nearby:
            road = roads[index]
            distance = segment_distance(lat, lon, road["geometry"])
            if distance <= SEARCH_RADIUS_M:
                names = {normalized_road(name) for name in (road["name"], road["name_en"], road["name_th"],
                                                            *road["alt_name"].split(";")) if name}
                candidates.append((distance, road, bool(desired_name and desired_name in names)))
        candidates.sort(key=lambda item: (item[0], item[1]["osm_way_id"]))
        matched = next((candidate for candidate in candidates if candidate[2]), None)
        nearest = candidates[0] if candidates else None
        status = ("name_and_geometry" if matched else "metadata_only" if desired_name else
                  "review_required" if nearest else "no_nearby_candidate")
        rows.append({"camera_id": camera.camera_id, "official_road_label": label,
                     "road_match_status": status, "road_confidence": "corroborated" if matched else "unverified",
                     "road_class": matched[1]["highway"] if matched else None,
                     "osm_way_id": matched[1]["osm_way_id"] if matched else None,
                     "osm_road_name": (matched[1]["name_en"] or matched[1]["name"]) if matched else None,
                     "road_distance_m": round(matched[0], 2) if matched else None,
                     "nearest_candidate": (nearest[1]["name_en"] or nearest[1]["name"]) if nearest else None,
                     "nearest_candidate_distance_m": round(nearest[0], 2) if nearest else None})
    return pd.DataFrame(rows)


# Spatial vehicle distribution and geographic comparisons

def spatial_statistics(camera_rates, road_rates, cameras):
    """Return camera rates with coordinates and the ranked rates of named roads."""
    camera_stats = camera_rates.merge(cameras, on="camera_id", validate="one_to_one")
    named_roads = road_rates[road_rates["road"].ne(UNKNOWN_ROAD)].dropna(subset=["vehicles_per_image"])
    return camera_stats, named_roads.sort_values(["vehicles_per_image", "road"], ascending=[False, True])
