"""Inventory, detect, and verify vehicles in the official CCTV snapshot archive."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image, ImageStat, UnidentifiedImageError

from src._common import (
    BANGKOK, INVENTORY_DIR, RAW_DIR, ROOT, TIME_ZONE, file_digest, run_stage, write_csv, write_json,
)
from src.data_extraction import official_cameras


# Image inventory, validation, and deduplication

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


CAPTURE_SUFFIX = re.compile(r"_(\d{8}_\d{6})\.[^.]+$")


MANIFEST_COLUMNS = [
    "camera_id", "path", "timestamp", "decode_status", "quality_status", "reject_reason",
    "width", "height", "size_bytes", "sha256", "decoded_sha256", "mean_luminance", "duplicate_of",
]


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


INVENTORY_FILES = ("inventory.json", "manifest.csv", "cameras_clean.csv", "archive_camera_counts.csv")


def archive_signature(archive):
    """Detect changes to the set of raw image files between invocations."""
    digest = hashlib.sha256()
    for path in sorted(archive.glob("*/*")):
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file():
            stat = path.stat()
            entry = (path.relative_to(archive).as_posix(), stat.st_size, stat.st_mtime_ns)
            digest.update(json.dumps(entry).encode("utf-8") + b"\n")
    return digest.hexdigest()


def input_identity(metadata, archive):
    return {
        "metadata_sha256": file_digest(metadata),
        "weights_sha256": verify_weights(WEIGHTS)["sha256"],
        "archive_signature": archive_signature(archive),
    }


def prepare_inventory(work, metadata, archive, workers):
    identity = input_identity(metadata, archive)
    inputs = work / "inputs.json"
    if inputs.is_file():
        if json.loads(inputs.read_text(encoding="utf-8")) != identity:
            raise ValueError("Inputs changed since this run started. Use a new --work-dir.")
    else:
        if any(work.iterdir()):
            raise ValueError("The work directory contains files from another run. Use an empty --work-dir.")
        write_json(inputs, identity)

    inventory = work / "inventory"
    checkpoint = work / "inventory-checkpoint.json"
    if checkpoint.is_file():
        expected = json.loads(checkpoint.read_text(encoding="utf-8"))
        if any(file_digest(inventory / name) != expected.get(name) for name in INVENTORY_FILES):
            raise ValueError("Inventory checkpoint files changed. Use a new --work-dir to rebuild.")
        print("Inventory already complete.", flush=True)
    else:
        print("Inventory and image quality checks", flush=True)
        result = build_inventory(metadata, archive, inventory, workers=workers)
        if result["camera_count_mismatches"] or not result["archived_images"]:
            raise ValueError("Archive files must reconcile with the official per-camera image counts.")
        if result["status_counts"].get("rejected", 0) == result["manifest_rows"]:
            raise ValueError("The official archive has no usable captures.")
        write_json(checkpoint, {name: file_digest(inventory / name) for name in INVENTORY_FILES})
        print(f"{result['archived_images']:,} archive files. Rejections {result['rejection_counts']}.", flush=True)
    return inventory


# Model provenance, image loading, and detection cleaning

MODEL_CARD = ROOT / "models/yolo26l.provenance.json"


WEIGHTS = ROOT / "models/yolo26l.pt"


VEHICLES = {"car", "motorcycle", "truck", "bus"}


BOX_FIELDS = ["class_name", "conf", "x1", "y1", "x2", "y2"]


IMAGE_FIELDS = ["camera_id", "timestamp", "path"]


def verify_weights(weights):
    card = json.loads(MODEL_CARD.read_text(encoding="utf-8"))
    if weights.suffix.lower() != ".pt" or not weights.is_file():
        raise ValueError("A local copy of the official YOLO26l checkpoint is required.")
    if weights.stat().st_size != card["size_bytes"] or file_digest(weights) != card["sha256"]:
        raise ValueError("Checkpoint does not match the pinned official release. No model was loaded.")
    return card


def pilot_selection(manifest, cameras, limit, low_light_extra):
    if not cameras and limit is None and low_light_extra == 0:
        return manifest
    scoped = manifest[manifest["camera_id"].isin(cameras)] if cameras else manifest
    chosen = [index for _, group in scoped.groupby("camera_id", sort=True) for index in select_files(group.index.tolist(), limit)]
    dim = manifest.index[manifest["quality_status"].eq("low_light") & ~manifest.index.isin(chosen)].tolist()
    if low_light_extra:
        chosen += select_files(dim, low_light_extra)
    return manifest.loc[sorted(set(chosen))]


def load_capture(archive, row):
    relative = PurePosixPath(row.path)
    if (len(relative.parts) != 2 or relative.parts[0] != row.camera_id or
            any(part in (".", "..") or "\\" in part or ":" in part for part in relative.parts)):
        raise ValueError("Invalid relative capture path.")
    location = (archive / Path(*relative.parts)).resolve()
    if not location.is_relative_to(archive.resolve()):
        raise ValueError("Capture path resolves outside the archive.")
    payload = location.read_bytes()
    if hashlib.sha256(payload).hexdigest() != row.sha256:
        raise ValueError("Capture bytes changed after inventory validation.")
    with Image.open(io.BytesIO(payload)) as image:
        return image.convert("RGB")


def clean_boxes(rows, names, width, height, threshold):
    """Keep finite, in-range boxes for the four COCO vehicle classes."""
    detections = []
    discarded = 0
    for x1, y1, x2, y2, confidence, index in rows:
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2, confidence, index)):
            discarded += 1
            continue
        label = names.get(int(index)) if float(index).is_integer() else None
        x1, x2 = (min(width, max(0, value)) for value in (x1, x2))
        y1, y2 = (min(height, max(0, value)) for value in (y1, y2))
        if label not in VEHICLES or not threshold <= confidence <= 1 or x1 >= x2 or y1 >= y2:
            discarded += 1
            continue
        detections.append((label, confidence, x1, y1, x2, y2))
    return detections, discarded


# Checkpointing, batch inference, and deterministic exports

def open_run(path, configuration):
    db = sqlite3.connect(path)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY CHECK (id=1), value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS images (
                path TEXT PRIMARY KEY, camera_id TEXT NOT NULL, timestamp TEXT, status TEXT NOT NULL,
                reason TEXT NOT NULL, n_vehicles_clean INTEGER, discarded_boxes INTEGER);
            CREATE TABLE IF NOT EXISTS boxes (
                path TEXT REFERENCES images(path) ON DELETE CASCADE, box_index INTEGER,
                class_name TEXT NOT NULL, conf REAL NOT NULL, x1 REAL NOT NULL, y1 REAL NOT NULL,
                x2 REAL NOT NULL, y2 REAL NOT NULL, PRIMARY KEY (path, box_index));
        """)
        config = json.dumps(configuration, sort_keys=True)
        prior = db.execute("SELECT value FROM config WHERE id=1").fetchone()
        if prior and prior[0] != config:
            raise ValueError("Run settings changed. Use a new run directory.")
        if not prior:
            with db:
                db.execute("INSERT INTO config VALUES (1, ?)", (config,))
    except BaseException:
        db.close()
        raise
    return db


def _store_result(db, row, status, reason="", detections=None, discarded=None):
    db.execute("DELETE FROM images WHERE path=?", (row.path,))
    db.execute("INSERT INTO images VALUES (?, ?, ?, ?, ?, ?, ?)",
               (row.path, row.camera_id, row.timestamp or None, status, reason,
                len(detections) if detections is not None else None, discarded))
    if detections:
        db.executemany("INSERT INTO boxes VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       [(row.path, index, *box) for index, box in enumerate(detections)])


def write_result(db, row, status, reason="", detections=None, discarded=None):
    with db:
        _store_result(db, row, status, reason, detections, discarded)


def detect_batch(model, db, batch, settings):
    images = [image for _, image in batch]
    try:
        model_classes = sorted(int(index) for index, name in model.names.items() if name in VEHICLES)
        if len(model_classes) != len(VEHICLES):
            raise ValueError("Loaded checkpoint does not expose all four expected vehicle classes.")
        results = model.predict(images, conf=settings["conf"], iou=settings["iou"], imgsz=settings["imgsz"],
                                max_det=settings["max_det"], device=settings["device"], nms=True,
                                agnostic_nms=settings["agnostic_nms"], classes=model_classes, verbose=False,
                                quantize=16 if settings.get("half") else None, save=False)
        if len(results) != len(batch):
            raise RuntimeError("Model did not return an output for every supplied image.")
        cleaned = [clean_boxes(result.boxes.data.cpu().tolist(), result.names, image.width, image.height,
                               settings["conf"]) for (_, image), result in zip(batch, results)]
    except (RuntimeError, ValueError, OSError) as error:
        if len(batch) == 1:
            write_result(db, batch[0][0], "inference_error", type(error).__name__)
        else:
            for item in batch:
                detect_batch(model, db, [item], settings)
        return
    # A successful batch is committed together so interruptions cannot publish part of it.
    with db:
        for (row, _), (detections, discarded) in zip(batch, cleaned):
            _store_result(db, row, "analyzed", detections=detections, discarded=discarded)


def export_run(db, output, cameras, configuration, elapsed):
    images = pd.read_sql_query("SELECT * FROM images ORDER BY camera_id,timestamp,path", db)
    boxes = pd.read_sql_query("""SELECT i.camera_id, i.timestamp, b.path, b.class_name, b.conf, b.x1, b.y1, b.x2, b.y2
                                FROM boxes b JOIN images i USING(path) ORDER BY i.camera_id,i.timestamp,b.path,b.box_index""", db)
    processed = images.loc[images["status"].eq("analyzed"), IMAGE_FIELDS + ["n_vehicles_clean"]].copy()
    processed["n_vehicles_clean"] = processed["n_vehicles_clean"].astype("int64")
    rejections = images.loc[images["status"].eq("rejected") & images["timestamp"].notna(), ["camera_id", "path", "reason"]]
    tables = {"image_results.csv": images, "image_counts.csv": processed, "detections.csv": boxes,
              "rejected_images.csv": rejections.rename(columns={"reason": "reject_reason"}), "cameras_clean.csv": cameras}
    for name, data in tables.items():
        write_csv(output / name, data)
    info = {**configuration, "elapsed_seconds_this_invocation": round(elapsed, 2),
            "image_status": images["status"].value_counts().to_dict(), "detections": len(boxes),
            "zero_detection_images": int(processed["n_vehicles_clean"].eq(0).sum()),
            "class_counts": boxes["class_name"].value_counts().to_dict(),
            "discarded_boxes": int(images["discarded_boxes"].sum()),
            "outputs": {name: file_digest(output / name) for name in tables}}
    write_json(output / "run.json", info)
    return info


def run_inference(args):
    card = verify_weights(args.weights)
    inventory = json.loads((args.inventory_dir / "inventory.json").read_text(encoding="utf-8"))
    if args.full and inventory["scope"] != "full":
        raise ValueError("A full run requires a full official archive inventory.")
    manifest_path = args.inventory_dir / "manifest.csv"
    manifest_digest = file_digest(manifest_path)
    if manifest_digest != inventory["manifest_sha256"]:
        raise ValueError("The manifest no longer matches its recorded checksum.")
    string_fields = {field: "string" for field in [*IMAGE_FIELDS, "sha256", "quality_status", "reject_reason"]}
    manifest = pd.read_csv(manifest_path, dtype=string_fields, keep_default_na=False)
    if (manifest.empty or manifest["path"].duplicated().any() or len(manifest) != inventory["manifest_rows"] or
            set(args.camera) - set(manifest["camera_id"])):
        raise ValueError("Invalid manifest rows, duplicate paths, or unrecognized selected cameras.")
    selected = pilot_selection(manifest, args.camera, args.pilot_per_camera, args.low_light_extra)
    cameras = pd.read_csv(args.inventory_dir / "cameras_clean.csv", dtype={"camera_id": "string", "location_detail_en": "string"})
    scoped = bool(args.camera or args.pilot_per_camera is not None or args.low_light_extra)
    if scoped:
        cameras = cameras[cameras["camera_id"].isin(selected["camera_id"])]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str((args.output_dir / "ultralytics_config").resolve()))
    import torch
    from ultralytics import YOLO, __version__, settings as ultra_settings

    torch.set_num_threads(args.threads)
    ultra_settings.update({"sync": False})
    detector_settings = {key: getattr(args, key) for key in ("conf", "iou", "imgsz", "batch", "device", "threads",
                                                              "max_det", "agnostic_nms")}
    if args.half:
        if not args.device.isdecimal() or not torch.cuda.is_available() or int(args.device) >= torch.cuda.device_count():
            raise ValueError("Half-precision inference requires a valid CUDA device index.")
        detector_settings["half"] = True
    configuration = {"schema_version": 1, "scope": "pilot" if scoped else inventory["scope"],
                     "manifest_sha256": manifest_digest, "checkpoint": card,
                     "selected_paths_sha256": hashlib.sha256("\n".join(selected["path"]).encode()).hexdigest(),
                     "settings": detector_settings, "versions": {"torch": torch.__version__, "ultralytics": __version__},
                     "non_end_to_end": True, "camera_subset": sorted(args.camera),
                     "pilot_per_camera": args.pilot_per_camera, "low_light_extra": args.low_light_extra}
    start = perf_counter()
    with closing(open_run(args.output_dir / "checkpoint.sqlite3", configuration)) as db:
        done = {path for path, status in db.execute("SELECT path,status FROM images")
                if status != "inference_error" or not args.retry_errors}
        model = None
        batch = []
        if args.full:
            print(f"Checkpoint has {len(done):,}/{len(selected):,} completed captures.", file=sys.stderr, flush=True)
        next_report = len(done) + 500
        completed = len(done)
        for row in selected.itertuples(index=False):
            if row.path in done:
                continue
            if row.quality_status == "rejected":
                write_result(db, row, "rejected", row.reject_reason)
                completed += 1
                continue
            try:
                image = load_capture(args.images_dir, row)
            except (OSError, ValueError) as error:
                write_result(db, row, "inference_error", "capture_" + type(error).__name__)
                completed += 1
                continue
            if model is None:
                model = YOLO(str(args.weights.resolve()))
            batch.append((row, image))
            if len(batch) == args.batch:
                detect_batch(model, db, batch, detector_settings)
                completed += len(batch)
                batch.clear()
                if args.full and completed >= next_report:
                    print(f"Checkpointed {completed:,}/{len(selected):,} captures in {perf_counter() - start:.1f}s this invocation.",
                          file=sys.stderr, flush=True)
                    next_report += 500
        if batch:
            detect_batch(model, db, batch, detector_settings)
        return export_run(db, args.output_dir, cameras, configuration, perf_counter() - start)


# Saved inference validation and pilot review

IMAGE_KEY = ["camera_id", "timestamp", "path"]


def validate_run(run_dir):
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("scope") not in {"pilot", "full"}:
        raise ValueError("Inference scope is missing or invalid.")
    for name in ("cameras_clean.csv", "image_counts.csv", "detections.csv", "rejected_images.csv", "image_results.csv"):
        if file_digest(run_dir / name) != run["outputs"].get(name):
            raise ValueError(f"Inference run output changed since export: {name}")
    return run


def validate_full_run(run_dir, inventory_dir):
    run = validate_run(run_dir)
    manifest_path = inventory_dir / "manifest.csv"
    inventory = json.loads((inventory_dir / "inventory.json").read_text(encoding="utf-8"))
    if (run["scope"] != "full" or inventory["scope"] != "full" or
            run["manifest_sha256"] != inventory["manifest_sha256"] or
            file_digest(manifest_path) != run["manifest_sha256"]):
        raise ValueError("Full inference and the verified full inventory must have the same manifest.")
    keys = {field: "string" for field in IMAGE_FIELDS}
    values = ["conf", "x1", "y1", "x2", "y2"]
    manifest = pd.read_csv(manifest_path, dtype=keys)
    results = pd.read_csv(run_dir / "image_results.csv", dtype=keys)
    counts = pd.read_csv(run_dir / "image_counts.csv", dtype=keys)
    boxes = pd.read_csv(run_dir / "detections.csv", dtype={**keys, **dict.fromkeys(values, "float64")})
    capture = manifest.merge(results, on=IMAGE_FIELDS, how="outer", validate="one_to_one", indicator=True)
    expected = capture["quality_status"].eq("rejected").map({True: "rejected", False: "analyzed"})
    ids = set(capture["camera_id"])
    if (len(capture) != inventory["manifest_rows"] or not capture["_merge"].eq("both").all() or
            ids != set(inventory["camera_ids"]) or capture["path"].duplicated().any() or
            not capture["status"].eq(expected).all() or
            not capture["reason"].fillna("").eq(capture["reject_reason"].fillna("")).all()):
        raise ValueError("Full inference is incomplete, has errors, or disagrees with the inventory.")
    analyzed = capture.loc[capture["status"].eq("analyzed")].set_index("path")
    by_image = counts.set_index("path")
    fields = ["camera_id", "timestamp", "n_vehicles_clean"]
    pd.testing.assert_frame_equal(analyzed[fields].sort_index(), by_image[fields].sort_index(), check_dtype=False)
    reject_columns = ["camera_id", "path", "reject_reason"]
    rejects = pd.read_csv(run_dir / "rejected_images.csv", dtype=dict.fromkeys(reject_columns, "string"))
    expected_rejects = capture.loc[expected.eq("rejected") & capture["timestamp"].notna(), reject_columns]
    pd.testing.assert_frame_equal(expected_rejects.set_index("path").sort_index(),
                                  rejects.set_index("path").sort_index(), check_dtype=False)
    official = pd.read_csv(inventory_dir / "cameras_clean.csv", dtype={"camera_id": "string"})
    exported = pd.read_csv(run_dir / "cameras_clean.csv", dtype={"camera_id": "string"})
    pd.testing.assert_frame_equal(official, exported)
    checks = boxes.merge(analyzed.reset_index()[IMAGE_FIELDS + ["width", "height"]],
                         on=IMAGE_FIELDS, how="left", validate="many_to_one")
    valid = (np.isfinite(checks[values]).all(axis=1) & checks["class_name"].isin(VEHICLES)
             & checks["conf"].between(run["settings"]["conf"], 1)
             & checks["x1"].ge(0) & checks["x1"].lt(checks["x2"]) & checks["x2"].le(checks["width"])
             & checks["y1"].ge(0) & checks["y1"].lt(checks["y2"]) & checks["y2"].le(checks["height"]))
    per_image = checks.groupby("path").size().reindex(by_image.index, fill_value=0)
    zero_images = int(per_image.eq(0).sum())
    class_counts = boxes["class_name"].value_counts().to_dict()
    if (not valid.all() or boxes.duplicated().any() or not per_image.eq(by_image["n_vehicles_clean"]).all()
            or zero_images != run["zero_detection_images"] or len(boxes) != run["detections"]
            or class_counts != run["class_counts"] or capture["status"].value_counts().to_dict() != run["image_status"]):
        raise ValueError("Full inference has inconsistent clean box or capture counts.")
    return {"manifest_sha256": run["manifest_sha256"], "captures": len(capture), "cameras": len(ids),
            "analyzed": len(analyzed), "rejected": int(expected.eq("rejected").sum()), "detections": len(boxes),
            "class_counts": class_counts, "zero_detection_images": zero_images,
            "low_light_analyzed": int(analyzed["quality_status"].eq("low_light").sum())}


KEYS = ["camera_id", "timestamp"]


def check_anchors(run_dir, inventory, anchor_file):
    dimensions = pd.read_csv(inventory / "manifest.csv", usecols=[*KEYS, "width", "height"], dtype={"camera_id": "string"})
    anchors = pd.read_csv(anchor_file, dtype={"camera_id": "string"}).merge(dimensions, on=KEYS, validate="many_to_one")
    boxes = pd.read_csv(run_dir / "detections.csv", dtype={"camera_id": "string"})
    records = []
    for anchor in anchors.itertuples(index=False):
        x, y = anchor.x_fraction * anchor.width, anchor.y_fraction * anchor.height
        inside = boxes.loc[boxes["camera_id"].eq(anchor.camera_id) & boxes["timestamp"].eq(anchor.timestamp)
                           & boxes["x1"].le(x) & boxes["x2"].ge(x) & boxes["y1"].le(y) & boxes["y2"].ge(y)]
        records.append({"camera_id": anchor.camera_id, "timestamp": anchor.timestamp, "expected": anchor.expected_class,
                        "covering_classes": inside["class_name"].tolist(),
                        "coarse_match": bool(inside["class_name"].eq(anchor.expected_class).any())})
    return records


def compare_legacy(run_dir, legacy_file):
    current = pd.read_csv(run_dir / "image_counts.csv", dtype={"camera_id": "string"})
    legacy = pd.read_csv(legacy_file, usecols=[*KEYS, "path", "n_vehicles_clean"], dtype={"camera_id": "string"})
    for frame in (current, legacy):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601")
        frame["filename"] = frame["path"].str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[-1]
    matched = current.merge(legacy, on=[*KEYS, "filename"], suffixes=("_pilot", "_legacy"), validate="one_to_one")
    differences = matched["n_vehicles_clean_pilot"] - matched["n_vehicles_clean_legacy"]
    return {"paired_images": len(matched), "pilot_images": len(current),
            "pilot_detections_on_pairs": int(matched["n_vehicles_clean_pilot"].sum()),
            "legacy_detections_on_pairs": int(matched["n_vehicles_clean_legacy"].sum()),
            "equal_image_counts": int(differences.eq(0).sum()),
            "mean_absolute_count_difference": round(float(differences.abs().mean()), 3) if len(matched) else None}


def image_keys(rows):
    rows["path"] = rows["path"].str.replace("\\", "/", regex=False)
    if rows[IMAGE_KEY].isna().any().any():
        raise ValueError("Image keys must include camera ID, timestamp, and path.")
    if not rows["timestamp"].str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$").all():
        raise ValueError("Detection timestamps must include a UTC offset.")
    rows["timestamp"] = pd.to_datetime(rows["timestamp"], format="ISO8601", utc=True).dt.tz_convert(TIME_ZONE)
    return rows


def archive_timestamps(rows):
    rows["filename"] = rows["path"].str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[-1]
    stamp = rows["filename"].str.extract(r"_(\d{8}_\d{6})\.[^.]+$", expand=False)
    if rows[["camera_id", "filename"]].isna().any().any() or stamp.isna().any():
        raise ValueError("Archive filenames must end in _YYYYMMDD_HHMMSS.<extension> and have a camera ID.")
    rows["timestamp"] = pd.to_datetime(stamp, format="%Y%m%d_%H%M%S").dt.tz_localize(TIME_ZONE)
    if rows.duplicated(["camera_id", "filename"]).any():
        raise ValueError("Duplicate capture filenames within a camera.")
    return rows


def archive_coverage(images, rejected, images_dir):
    captures = pd.DataFrame(
        [(path.parent.name, path.name) for path in images_dir.glob("*/*")
         if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and path.is_file()],
        columns=["camera_id", "path"], dtype="string",
    )
    if captures.empty:
        raise ValueError(f"No images in {images_dir}. Pass the directory containing the camera folders.")
    captures = archive_timestamps(captures)
    coverage_key = ["camera_id", "filename", "timestamp"]
    archived = pd.MultiIndex.from_frame(captures[coverage_key])
    observed = archive_timestamps(images[IMAGE_KEY].copy())
    if not observed["timestamp"].eq(images["timestamp"]).all():
        raise ValueError("Processed timestamps disagree with archive filenames.")
    for rows in (observed, rejected):
        if not pd.MultiIndex.from_frame(rows[coverage_key]).isin(archived).all():
            raise ValueError("The archive must contain all processed and rejected captures.")
    return captures


# Command-line entry points

def inventory_cli(argv=None):
    parser = argparse.ArgumentParser(description='Build the official camera inventory.')
    parser.add_argument("--metadata", type=Path, default=RAW_DIR / "cctv_info.csv")
    parser.add_argument("--images-dir", type=Path, default=RAW_DIR / "cctv_images")
    parser.add_argument("--output-dir", type=Path, default=INVENTORY_DIR)
    parser.add_argument("--camera", action="append", default=[], help="Repeat to select a pilot camera.")
    parser.add_argument("--per-camera", type=int, help="Select evenly spaced archive images per camera for a pilot.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    for source in (args.metadata.parent.resolve(), args.images_dir.resolve()):
        if args.output_dir.resolve().is_relative_to(source):
            parser.error("Inventory output must be outside the raw input directories.")
    result = build_inventory(args.metadata, args.images_dir, args.output_dir, args.camera, args.per_camera, args.workers)
    print(json.dumps(result, indent=2))


def infer_cli(argv=None):
    parser = argparse.ArgumentParser(description='Run or resume a scope of checksum-pinned YOLO inference.')
    parser.add_argument("--inventory-dir", type=Path, default=INVENTORY_DIR)
    parser.add_argument("--images-dir", type=Path, default=RAW_DIR / "cctv_images")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--camera", action="append", default=[])
    parser.add_argument("--pilot-per-camera", type=int)
    parser.add_argument("--low-light-extra", type=int, default=0)
    parser.add_argument("--full", action="store_true", help="Explicitly permit an unscoped full-inventory run.")
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--half", action="store_true", help="Use FP16 on the selected CUDA device.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--agnostic-nms", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args(argv)
    if not args.full and not (args.camera or args.pilot_per_camera):
        parser.error("Specify a pilot camera or per-camera limit, or explicitly request --full.")
    if args.full and (args.camera or args.pilot_per_camera is not None or args.low_light_extra):
        parser.error("--full cannot be combined with pilot options.")
    if not (0 < args.conf <= 1 and 0 < args.iou <= 1 and min(args.imgsz, args.batch, args.threads, args.max_det) >= 1
            and (args.pilot_per_camera is None or args.pilot_per_camera >= 1) and args.low_light_extra >= 0):
        parser.error("Invalid inference or sampling parameters.")
    if any(args.output_dir.resolve().is_relative_to(source.resolve()) for source in (RAW_DIR, args.images_dir, args.inventory_dir)):
        parser.error("Inference output must be outside the raw inputs and inventory.")
    result = run_inference(args)
    print(json.dumps(result, indent=2))
    if result["image_status"].get("inference_error"):
        parser.exit(1, "Inference errors were saved. Inspect image_results.csv and retry recoverable errors explicitly.\n")


def validate_cli(argv=None):
    parser = argparse.ArgumentParser(description='Validate a full set of saved detections.')
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--inventory-dir", type=Path, default=INVENTORY_DIR)
    args = parser.parse_args(argv)
    summary = validate_full_run(args.run_dir, args.inventory_dir)
    anchors = check_anchors(args.run_dir, args.inventory_dir, ROOT / "docs/pilot_visual_anchors.csv")
    counts = pd.read_csv(args.run_dir / "image_counts.csv", dtype={"camera_id": "string"})
    analyzed_keys = set(zip(counts["camera_id"], counts["timestamp"]))
    eligible = [row for row in anchors if (row["camera_id"], row["timestamp"]) in analyzed_keys]
    summary["visual_anchor_matches"] = sum(row["coarse_match"] for row in eligible)
    summary["visual_anchors"] = len(eligible)
    summary["visual_anchors_excluded"] = len(anchors) - len(eligible)
    print(json.dumps(summary, indent=2))


def review_cli(argv=None):
    parser = argparse.ArgumentParser(description='Review pilot anchor boxes and compare legacy counts.')
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--inventory-dir", type=Path, default=INVENTORY_DIR)
    parser.add_argument("--anchors", type=Path, default=ROOT / "docs/pilot_visual_anchors.csv")
    parser.add_argument("--legacy-counts", type=Path)
    args = parser.parse_args(argv)
    if validate_run(args.run_dir)["scope"] != "pilot":
        parser.error("Use the documented pilot run for this anchor review.")
    anchors = check_anchors(args.run_dir, args.inventory_dir, args.anchors)
    evidence = {"manual_anchors": len(anchors), "matched_coarse_labels": sum(row["coarse_match"] for row in anchors),
                "frames": len({(row["camera_id"], row["timestamp"]) for row in anchors}), "anchors": anchors}
    if args.legacy_counts:
        evidence["paired_legacy_counts"] = compare_legacy(args.run_dir, args.legacy_counts)
    print(json.dumps(evidence, indent=2))


def main():
    run_stage(__doc__, {
        'inventory': inventory_cli,
        'infer': infer_cli,
        'validate': validate_cli,
        'review': review_cli,
    })


if __name__ == "__main__":
    main()
