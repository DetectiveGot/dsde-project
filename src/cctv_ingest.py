"""Validate official camera metadata and inventory CCTV image captures."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import pandas as pd
from PIL import Image, ImageStat, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data/raw"
INVENTORY_DIR = ROOT / "data/interim/inventory"
BANGKOK = ZoneInfo("Asia/Bangkok")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
CAPTURE_SUFFIX = re.compile(r"_(\d{8}_\d{6})\.[^.]+$")
MANIFEST_COLUMNS = [
    "camera_id", "path", "timestamp", "decode_status", "quality_status", "reject_reason",
    "width", "height", "size_bytes", "sha256", "decoded_sha256", "mean_luminance", "duplicate_of",
]


def write_atomic(path, writer):
    """Write a single output safely, leaving previous output intact on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        pending = Path(handle.name)
    try:
        writer(pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def write_json(path, value):
    write_atomic(path, lambda pending: pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8"))


def write_csv(path, frame):
    write_atomic(path, lambda pending: frame.to_csv(pending, index=False, encoding="utf-8"))


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def capture_time(camera_id, name):
    stamp = CAPTURE_SUFFIX.search(name)
    if not name.startswith(camera_id + "_") or stamp is None:
        return None
    try:
        return datetime.strptime(stamp[1], "%Y%m%d_%H%M%S").replace(tzinfo=BANGKOK).isoformat()
    except ValueError:
        return None


def inspect_capture(entry):
    camera_id, path = entry
    timestamp = capture_time(camera_id, path.name)
    row = dict(camera_id=camera_id, path=f"{camera_id}/{path.name}", timestamp=timestamp,
               decode_status="not_attempted", quality_status="rejected", reject_reason="",
               width=None, height=None, size_bytes=None, sha256="", decoded_sha256="", mean_luminance=None, duplicate_of="")
    if timestamp is None:
        return dict(row, reject_reason="invalid_capture_key")
    try:
        payload = path.read_bytes()
    except OSError:
        return dict(row, decode_status="unavailable", reject_reason="image_unavailable")
    row.update(size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
            brightness = ImageStat.Stat(image.resize((64, 64)).convert("L")).mean[0]
            pixels = hashlib.sha256(f"{image.width}x{image.height}:RGB\n".encode("ascii"))
            pixels.update(image.convert("RGB").tobytes())
            row.update(width=image.width, height=image.height, decoded_sha256=pixels.hexdigest(),
                       mean_luminance=round(brightness, 2))
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        return dict(row, decode_status="failed", reject_reason="decode_failed")
    # Low luminance is a quality flag, not a reason to discard an otherwise decodable capture.
    return dict(row, decode_status="ok", quality_status="low_light" if brightness < 35 else "usable")


def deduplicate(rows):
    first_capture = {}
    first_content = {}
    first_pixels = {}
    for row in rows:
        if row["decode_status"] != "ok":
            continue
        capture = (row["camera_id"], row["timestamp"])
        content = (row["camera_id"], row["sha256"])
        pixels = (row["camera_id"], row["decoded_sha256"])
        if capture in first_capture:
            row.update(quality_status="rejected", reject_reason="duplicate_timestamp", duplicate_of=first_capture[capture])
        elif content in first_content:
            row.update(quality_status="rejected", reject_reason="duplicate_image", duplicate_of=first_content[content])
        elif pixels in first_pixels:
            row.update(quality_status="rejected", reject_reason="duplicate_pixels", duplicate_of=first_pixels[pixels])
        else:
            first_capture[capture] = row["path"]
            first_content[content] = row["path"]
            first_pixels[pixels] = row["path"]


def select_files(paths, limit):
    if limit is None or len(paths) <= limit:
        return paths
    if limit == 1:
        return [paths[len(paths) // 2]]
    return [paths[round(index * (len(paths) - 1) / (limit - 1))] for index in range(limit)]


def build_inventory(metadata, archive, output, camera_ids=(), per_camera=None, workers=4):
    cameras = official_cameras(metadata)
    unknown = set(camera_ids) - set(cameras["camera_id"])
    if unknown:
        raise ValueError(f"Unrecognized camera IDs: {', '.join(sorted(unknown))}")
    if per_camera is not None and per_camera < 1 or workers < 1:
        raise ValueError("Sample size and worker count must be positive.")
    if not archive.is_dir():
        raise ValueError("Image archive directory is missing.")
    all_ids = set(cameras["camera_id"])
    unknown_folders = sorted(folder.name for folder in archive.iterdir() if folder.is_dir() and folder.name.isdecimal()
                             and folder.name not in all_ids)
    if unknown_folders:
        raise ValueError(f"Numeric camera directories lack official metadata: {', '.join(unknown_folders)}")
    if camera_ids:
        cameras = cameras[cameras["camera_id"].isin(camera_ids)].copy()

    entries = []
    coverage = []
    for camera in cameras.itertuples(index=False):
        folder = archive / camera.camera_id
        paths = sorted((path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
                       key=lambda path: (capture_time(camera.camera_id, path.name) or "", path.name)) if folder.is_dir() else []
        selected = select_files(paths, per_camera)
        coverage.append((camera.camera_id, camera.image_count, len(paths), len(selected), folder.is_dir()))
        entries.extend((camera.camera_id, path) for path in selected)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(inspect_capture, entries))
    deduplicate(rows)
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    counts = pd.DataFrame(coverage, columns=["camera_id", "declared_images", "archived_images", "selected_images", "folder_present"])
    scope = "pilot" if camera_ids or per_camera is not None else "full"
    summary = {
        "schema_version": 1, "scope": scope, "timezone": str(BANGKOK), "metadata_sha256": file_digest(metadata),
        "camera_ids": cameras["camera_id"].tolist(), "sample_per_camera": per_camera,
        "declared_images": int(counts["declared_images"].sum()), "archived_images": int(counts["archived_images"].sum()),
        "manifest_rows": len(manifest), "status_counts": dict(Counter(manifest["quality_status"])),
        "rejection_counts": dict(Counter(reason for reason in manifest["reject_reason"] if reason)),
        "camera_count_mismatches": int(counts["declared_images"].ne(counts["archived_images"]).sum()),
    }
    write_csv(output / "cameras_clean.csv", cameras)
    write_csv(output / "archive_camera_counts.csv", counts)
    write_csv(output / "manifest.csv", manifest)
    summary["manifest_sha256"] = file_digest(output / "manifest.csv")
    write_json(output / "inventory.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=RAW_DIR / "cctv_info.csv")
    parser.add_argument("--images-dir", type=Path, default=RAW_DIR / "cctv_images")
    parser.add_argument("--output-dir", type=Path, default=INVENTORY_DIR)
    parser.add_argument("--camera", action="append", default=[], help="Repeat to select a pilot camera.")
    parser.add_argument("--per-camera", type=int, help="Select evenly spaced archive images per camera for a pilot.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for source in (args.metadata.parent.resolve(), args.images_dir.resolve()):
        if args.output_dir.resolve().is_relative_to(source):
            parser.error("Inventory output must be outside the raw input directories.")
    result = build_inventory(args.metadata, args.images_dir, args.output_dir, args.camera, args.per_camera, args.workers)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
