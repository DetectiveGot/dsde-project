"""Run or resume verified YOLO26l inference on a validated capture inventory."""

import argparse
from contextlib import closing
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import sqlite3
import sys
from time import perf_counter

import pandas as pd
from PIL import Image

from src.cctv_ingest import INVENTORY_DIR, RAW_DIR, ROOT, file_digest, select_files, write_csv, write_json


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
