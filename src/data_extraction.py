"""Access, parse, and load the official metadata and three independent sources."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from src._common import BANGKOK, INVENTORY_DIR, ROOT, write_atomic, write_csv, write_json


# 1. Data accessing

EXTERNAL_DIR = ROOT / "data/external"


OVERPASS = "https://maps.mail.ru/osm/tools/overpass/api/interpreter"


WEATHER = "https://archive-api.open-meteo.com/v1/archive"


CALENDAR = "https://www.bot.or.th/content/dam/bot/fipcs/documents/FPG/2568/EngPDF/25680162.pdf"


ROAD_CLASSES = "motorway|trunk|primary|secondary|tertiary|residential|unclassified|living_street"


WEATHER_UNITS = {"temperature_2m": "°C", "precipitation": "mm", "cloud_cover": "%"}


WEEKDAYS = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"


def retrieve(url, attempts=3):
    headers = {"User-Agent": "dsde-project/1.0 (github.com/DetectiveGot/dsde-project)", "Accept-Encoding": "gzip"}
    request = Request(url, headers=headers)
    max_bytes = 32 * 1024 * 1024
    for attempt in range(attempts):
        try:
            with urlopen(request, timeout=40) as response:
                stream = gzip.GzipFile(fileobj=response) if response.headers.get("Content-Encoding") == "gzip" else response
                data = stream.read(max_bytes + 1)
                if not data or len(data) > max_bytes:
                    raise ValueError("Provider response is empty or exceeds 32 MiB.")
                return data, datetime.now(timezone.utc).isoformat()
        except HTTPError as error:
            if (error.code != 429 and error.code < 500) or attempt + 1 == attempts:
                raise
            requested = error.headers.get("Retry-After", "")
            delay = max(2 ** attempt, int(requested)) if requested.isdecimal() else 2 ** attempt
            if delay > 30:
                raise
            time.sleep(delay)
        except (URLError, TimeoutError):
            if attempt + 1 == attempts:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("No provider response.")


def capture_dates(inventory):
    identity = json.loads((inventory / "inventory.json").read_text(encoding="utf-8"))
    if identity["scope"] != "full":
        raise ValueError("External acquisition requires a full inventory; pilot dates may be sparse.")
    times = pd.read_csv(inventory / "manifest.csv", usecols=["timestamp"])["timestamp"].dropna()
    days = pd.to_datetime(times, utc=True, format="ISO8601").dt.tz_convert(BANGKOK).dt.date
    if days.empty:
        raise ValueError("Inventory has no valid capture dates.")
    return days.min(), days.max()


def road_query(cameras):
    south, west = cameras["latitude"].min() - .002, cameras["longitude"].min() - .002
    north, east = cameras["latitude"].max() + .002, cameras["longitude"].max() + .002
    box = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"
    return f'[out:json][timeout:45];way["highway"~"^({ROAD_CLASSES})(_link)?$"]["name"]({box});out geom;'


# 2. Data parsing

# Official camera metadata

def official_cameras(path):
    columns = ["camera_id", "location", "location_en", "location_detail_en", "latitude", "longitude", "image_count"]
    text = {field: "string" for field in columns[:4]}
    cameras = pd.read_csv(path, usecols=columns, dtype=text)
    for field in text:
        cameras[field] = cameras[field].str.strip()
    ids = cameras["camera_id"]
    if cameras.empty or not ids.str.fullmatch(r"[0-9]+").fillna(False).all() or ids.duplicated().any():
        raise ValueError("Official metadata needs unique numeric camera IDs.")

    for field, limit in [("latitude", 90), ("longitude", 180)]:
        values = pd.to_numeric(cameras[field], errors="coerce")
        if not values.between(-limit, limit).all():
            raise ValueError(f"Official metadata has an invalid {field}.")
        cameras[field] = values
    counts = pd.to_numeric(cameras["image_count"], errors="coerce")
    if not (counts.ge(0) & counts.mod(1).eq(0)).all():
        raise ValueError("Official metadata needs nonnegative integer image counts.")
    cameras["image_count"] = counts.astype("int64")

    for field in ["location_en", "location_detail_en"]:
        values = cameras[field]
        cameras[field] = values.mask(values.str.casefold().isin(["connect bmacctv", "0", ""]))
    names = cameras["location_en"].fillna(cameras["location"].replace("", pd.NA))
    cameras["name_source"] = names.notna().map({True: "official_metadata", False: "camera_id"})
    cameras["camera_name"] = names.fillna("Camera " + ids)
    return cameras.sort_values("camera_id").reset_index(drop=True)


# OpenStreetMap / Overpass API

def road_records(payload):
    data = json.loads(payload)
    if data.get("remark") or not data.get("osm3s", {}).get("timestamp_osm_base"):
        raise ValueError("Overpass did not return a complete road response with a base timestamp.")
    records = []
    seen = set()
    for way in data["elements"]:
        tags = way.get("tags", {})
        geometry = [[point["lat"], point["lon"]] for point in way.get("geometry", [])]
        if way["type"] != "way" or not tags.get("name") or not tags.get("highway") or len(geometry) < 2:
            raise ValueError("Incomplete named road or geometry in Overpass output.")
        if way["id"] in seen or not all(-90 <= lat <= 90 and -180 <= lon <= 180 for lat, lon in geometry):
            raise ValueError("Duplicate way ID or invalid coordinate in Overpass output.")
        seen.add(way["id"])
        records.append(dict(osm_way_id=way["id"], name=tags["name"], name_en=tags.get("name:en", ""),
                            name_th=tags.get("name:th", ""), alt_name=tags.get("alt_name", ""),
                            highway=tags["highway"], geometry=geometry))
    if not records:
        raise ValueError("Overpass returned no named roads.")
    return sorted(records, key=lambda row: row["osm_way_id"]), data["osm3s"]["timestamp_osm_base"]


# Open-Meteo API

def weather_records(payload, start, end):
    data = json.loads(payload)
    if data.get("timezone") != str(BANGKOK) or data.get("utc_offset_seconds") != 25200:
        raise ValueError("Weather response does not use Bangkok local time.")
    if any(data["hourly_units"].get(field) != unit for field, unit in WEATHER_UNITS.items()):
        raise ValueError("Weather units differ from the expected Celsius, millimeters and percentage.")
    rows = pd.DataFrame({key: data["hourly"][key] for key in ("time", *WEATHER_UNITS)})
    hours = pd.to_datetime(rows["time"], format="%Y-%m-%dT%H:%M")
    expected = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    if len(hours) != len(expected) or not (hours.to_numpy() == expected.to_numpy()).all():
        raise ValueError("Weather response has missing, duplicate, or out-of-order hours.")
    for field in WEATHER_UNITS:
        rows[field] = pd.to_numeric(rows[field], errors="raise")
    if (rows["precipitation"].dropna().lt(0).any() or
            not rows["cloud_cover"].dropna().between(0, 100).all()):
        raise ValueError("Weather values are outside expected bounds.")
    rows.insert(0, "date", hours.dt.strftime("%Y-%m-%d"))
    rows.insert(1, "hour", hours.dt.hour)
    return rows, {"latitude": data["latitude"], "longitude": data["longitude"], "elevation_m": data.get("elevation")}


# Bank of Thailand

def parse_calendar(text):
    if "No. 31/2568" not in text or "(2026)" not in text:
        raise ValueError("Expected the Bank of Thailand 2026 financial-institutions circular.")
    table = text.split("4.  Financial Institutions", 1)[-1].split("For Islamic Bank of Thailand", 1)[0]
    table = re.sub(r"(?m)^\s*[0-9]+[ \t]*$", "", table)
    line = rf"^\s*(\d+)\.\s+({WEEKDAYS})\s+(\d+)(?:st|nd|rd|th)\s+([A-Za-z]+)\s+(.+?)(?=^\s*\d+\.\s+(?:{WEEKDAYS})|\Z)"
    records = []
    for number, day, day_number, month, name in re.findall(line, table, flags=re.MULTILINE | re.DOTALL):
        holiday = datetime.strptime(f"2026 {month} {day_number}", "%Y %B %d").date()
        if holiday.strftime("%A") != day:
            raise ValueError("Calendar date disagrees with its published weekday.")
        records.append(dict(entry=int(number), date=holiday.isoformat(), name=" ".join(name.split())))
    if [record["entry"] for record in records] != list(range(1, 20)) or len({r["date"] for r in records}) != 19:
        raise ValueError("Expected 19 unique dated entries from the 2026 base circular.")
    return pd.DataFrame(records)


# 3. Data loading and provenance

def save_provenance(folder, provider, url, parameters, data, retrieved, filename, rows, **details):
    write_atomic(folder / filename, lambda pending: pending.write_bytes(data))
    info = {"provider": provider, "url": url, "parameters": parameters, "retrieved_utc": retrieved,
            "source_file": filename, "sha256": hashlib.sha256(data).hexdigest(), "normalized_rows": rows, **details}
    write_json(folder / "provenance.json", info)
    return info


def verified_response(folder, filename):
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    payload = (folder / filename).read_bytes()
    if provenance["source_file"] != filename or hashlib.sha256(payload).hexdigest() != provenance["sha256"]:
        raise ValueError(f"Provider response checksum changed: {provenance['provider']}")
    return payload, provenance


# OpenStreetMap / Overpass API

def collect_roads(inventory, output, endpoint):
    cameras = pd.read_csv(inventory / "cameras_clean.csv")
    query = road_query(cameras)
    data, retrieved = retrieve(endpoint + "?" + urlencode({"data": query}))
    roads, snapshot = road_records(data)
    folder = output / "openstreetmap"
    write_json(folder / "roads.json", roads)
    return save_provenance(folder, "OpenStreetMap via Overpass", endpoint, {"data": query}, data, retrieved,
                           "raw.json", len(roads), method="GET", osm_base_utc=snapshot, license="ODbL 1.0",
                           attribution="© OpenStreetMap contributors")


# Open-Meteo API

def collect_weather(output, start, end):
    parameters = dict(latitude=13.76, longitude=100.53, start_date=start.isoformat(), end_date=end.isoformat(),
                      hourly=",".join(WEATHER_UNITS), models="era5", timezone=str(BANGKOK))
    data, retrieved = retrieve(WEATHER + "?" + urlencode(parameters))
    hourly, grid = weather_records(data, start, end)
    folder = output / "open_meteo"
    write_csv(folder / "hourly.csv", hourly)
    missing = hourly[list(WEATHER_UNITS)].isna().sum().to_dict()
    return save_provenance(folder, "Open-Meteo Historical Weather API", WEATHER, parameters, data, retrieved,
                           "raw.json", len(hourly), method="GET", grid=grid, units=WEATHER_UNITS,
                           missing_values=missing, license="CC BY 4.0", purpose="Shared Bangkok ERA5 grid exposure")


# Bank of Thailand

def collect_calendar(output, start, end):
    from pypdf import PdfReader

    if start.year != 2026 or end.year != 2026:
        raise ValueError("The verified financial-institutions circular covers 2026 only.")
    data, retrieved = retrieve(CALENDAR)
    text = "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(data)).pages)
    holidays = parse_calendar(text)
    dates = pd.DataFrame({"date": pd.date_range(start, end).strftime("%Y-%m-%d")})
    dates["financial_holiday"] = dates["date"].isin(holidays["date"])
    folder = output / "bank_of_thailand"
    write_csv(folder / "holidays.csv", holidays)
    write_csv(folder / "capture_dates.csv", dates)
    return save_provenance(folder, "Bank of Thailand", CALENDAR, {}, data, retrieved, "raw.pdf", len(holidays),
                           method="GET and PDF extraction", license="Public circular; redistribution terms not verified",
                           capture_dates=len(dates), matching_holidays=int(dates["financial_holiday"].sum()),
                           scope="2026 base circular for financial institutions, not a general public holiday calendar")


def collect_providers(inventory, external, overpass_url):
    start, end = capture_dates(inventory)
    providers = (
        ("openstreetmap", "raw.json", collect_roads, (inventory, external, overpass_url)),
        ("open_meteo", "raw.json", collect_weather, (external, start, end)),
        ("bank_of_thailand", "raw.pdf", collect_calendar, (external, start, end)),
    )
    for name, filename, collect, arguments in providers:
        try:
            _, receipt = verified_response(external / name, filename)
        except (OSError, ValueError, KeyError):
            receipt = None
        if receipt is not None and (name != "openstreetmap" or receipt["url"] == overpass_url):
            print(f"{name} already collected and verified.", flush=True)
        else:
            print(f"Collecting {name}", flush=True)
            collect(*arguments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-dir", type=Path, default=INVENTORY_DIR)
    parser.add_argument("--output-dir", type=Path, default=EXTERNAL_DIR)
    parser.add_argument("--provider", choices=["all", "roads", "weather", "calendar"], default="all")
    parser.add_argument("--overpass-url", default=OVERPASS)
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to((ROOT / "data/raw").resolve()):
        parser.error("Collection output must be outside the official raw inputs.")
    start, end = capture_dates(args.inventory_dir)
    jobs = {
        "roads": (collect_roads, (args.inventory_dir, args.output_dir, args.overpass_url)),
        "weather": (collect_weather, (args.output_dir, start, end)),
        "calendar": (collect_calendar, (args.output_dir, start, end)),
    }
    selected = jobs if args.provider == "all" else {args.provider: jobs[args.provider]}
    failures = []
    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        pending = {name: pool.submit(function, *values) for name, (function, values) in selected.items()}
        for name, future in pending.items():
            try:
                evidence = future.result()
                print(f"{name}: {evidence['normalized_rows']:,} records, SHA-256 {evidence['sha256']}")
            except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
                failures.append(f"{name}: {type(error).__name__}: {error}")
    if failures:
        parser.exit(1, "\n".join(failures) + "\n")


if __name__ == "__main__":
    main()
