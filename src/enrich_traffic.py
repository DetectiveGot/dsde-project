"""Join verified local provider snapshots to an explicitly selected camera-hour dataset."""

import argparse
from datetime import date
import hashlib
import io
import json
from math import cos, radians
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from src.cctv_ingest import INVENTORY_DIR, RAW_DIR, file_digest, write_atomic, write_csv, write_json
from src.collect_external import EXTERNAL_DIR, parse_calendar, road_records, weather_records
from src.traffic_analysis import DEFAULT_OUTPUT, HOUR_KEY, UNKNOWN_ROAD, camera_metadata, write_gzip_csv


SEARCH_RADIUS_M = 90


def verified_response(folder, filename):
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    payload = (folder / filename).read_bytes()
    if provenance["source_file"] != filename or hashlib.sha256(payload).hexdigest() != provenance["sha256"]:
        raise ValueError(f"Provider response checksum changed: {provenance['provider']}")
    return payload, provenance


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


def join_providers(cells, crosswalk, weather, coverage):
    if cells.duplicated(HOUR_KEY).any():
        raise ValueError("Camera-hour dataset contains duplicate keys.")
    result = cells.merge(crosswalk, on="camera_id", how="left", validate="many_to_one")
    # Never attach a road class to a different existing label or an unknown observed approach.
    match_label = result["official_road_label"]
    if "reviewed_road_label" in result:
        match_label = result["reviewed_road_label"].fillna(match_label)
    different_road = result["road"].map(normalized_road).ne(match_label.fillna("").map(normalized_road))
    conflict = different_road & result["road_match_status"].eq("name_and_geometry")
    result.loc[conflict, ["road_match_status", "road_confidence"]] = ["dataset_road_conflict", "unverified"]
    status = result["road_match_status"].ne("name_and_geometry")
    for field in ("road_class", "osm_way_id", "osm_road_name", "road_distance_m"):
        result[field] = result[field].where(~status)
    result["road_match_status"] = result["road_match_status"].fillna("no_official_camera")
    result = result.merge(weather.drop(columns="time"), on=["date", "hour"], how="left", validate="many_to_one")
    result = result.merge(coverage, on="date", how="left", validate="many_to_one")
    return result


def enrich(input_file, output, external, inventory, roads_path=None):
    from pypdf import PdfReader

    cells = pd.read_csv(input_file, dtype={"camera_id": "string", "location_detail_en": "string"})
    if "road_match_status" in cells:
        raise ValueError("Use a camera-hour input before external enrichment.")
    cells["dataset_version"] = cells.get("dataset_version", "legacy_export")
    if cells["dataset_version"].nunique() != 1:
        raise ValueError("Enrich one dataset version and scope at a time.")

    raw_roads, road_source = verified_response(external / "openstreetmap", "raw.json")
    raw_weather, weather_source = verified_response(external / "open_meteo", "raw.json")
    raw_calendar, calendar_source = verified_response(external / "bank_of_thailand", "raw.pdf")
    roads, _ = road_records(raw_roads)
    parameters = weather_source["parameters"]
    weather, _ = weather_records(raw_weather, date.fromisoformat(parameters["start_date"]), date.fromisoformat(parameters["end_date"]))
    calendar = parse_calendar("\n".join(page.extract_text() for page in PdfReader(io.BytesIO(raw_calendar)).pages))
    dates = pd.DataFrame({"date": pd.date_range(parameters["start_date"], parameters["end_date"]).strftime("%Y-%m-%d")})
    dates["financial_holiday"] = dates["date"].isin(calendar["date"])
    metadata = inventory / "cameras_clean.csv"
    official = camera_metadata(metadata)
    if roads_path is None:
        crosswalk = road_crosswalk(official, roads)
    else:
        reviewed = camera_metadata(metadata, roads_path)
        crosswalk = road_crosswalk(reviewed, roads)
        overrides = reviewed.loc[reviewed["road_source"].eq("Road override")].set_index("camera_id")["road"]
        crosswalk["reviewed_road_label"] = crosswalk["camera_id"].map(overrides)
        if crosswalk.loc[crosswalk["reviewed_road_label"].notna(), "road_match_status"].ne("name_and_geometry").any():
            raise ValueError("Each reviewed road assignment must match nearby OSM geometry.")
        crosswalk["official_road_label"] = crosswalk["camera_id"].map(official.set_index("camera_id")["road"])
    result = join_providers(cells, crosswalk, weather, dates)
    if len(result) != len(cells) or not result[HOUR_KEY + ["images", "vehicles"]].equals(cells[HOUR_KEY + ["images", "vehicles"]]):
        # Pandas may change string storage when joining, so verify values independently of storage dtype.
        pd.testing.assert_frame_equal(result[HOUR_KEY + ["images", "vehicles"]], cells[HOUR_KEY + ["images", "vehicles"]],
                                      check_dtype=False)

    supported = result[result["images"].gt(0)]
    info = {"dataset_version": result["dataset_version"].iloc[0], "rows": len(result),
            "input_sha256": file_digest(input_file), "observed_cells": len(supported),
            "weather_matched_observed_cells": int(supported["precipitation"].notna().sum()),
            "calendar_matched_observed_cells": int(supported["financial_holiday"].notna().sum()),
            "financial_holiday_dates": int(supported.loc[supported["financial_holiday"].eq(True), "date"].nunique()),
            "road_status_by_camera": result[["camera_id", "road_match_status"]].drop_duplicates()["road_match_status"].value_counts().to_dict(),
            "road_matched_observed_cells": int(supported["road_class"].notna().sum()),
            "provider_hashes": {source["provider"]: source["sha256"] for source in (road_source, weather_source, calendar_source)}}
    write_atomic(output, lambda pending: write_gzip_csv(pending, result))
    write_csv(output.with_suffix("").with_suffix(".road-crosswalk.csv"), crosswalk)
    info["output_sha256"] = file_digest(output)
    if roads_path is not None:
        info["road_overrides_sha256"] = file_digest(roads_path)
    write_json(output.with_suffix("").with_suffix(".provenance.json"), info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external-dir", type=Path, default=EXTERNAL_DIR)
    parser.add_argument("--inventory-dir", type=Path, default=INVENTORY_DIR)
    parser.add_argument("--roads", type=Path, help="Use the same reviewed road assignments as the camera-hour build.")
    args = parser.parse_args()
    if (not args.output.name.endswith(".csv.gz") or args.output.resolve() in {args.input.resolve(), DEFAULT_OUTPUT.resolve()} or
            args.output.resolve().is_relative_to(RAW_DIR)):
        parser.error("Specify a separate .csv.gz output outside the official raw inputs.")
    print(json.dumps(enrich(args.input, args.output, args.external_dir, args.inventory_dir, args.roads), indent=2))


if __name__ == "__main__":
    main()
