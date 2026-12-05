"""Build the CCTV Bronze, Silver, and Gold DuckLake from official inputs."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import duckdb

from src import bronze, data_quality, gold, model_evaluation, silver
from src.cctv_inference import WEIGHTS, verify_weights
from src.cctv_ingest import IMAGE_SUFFIXES, RAW_DIR, ROOT, build_inventory, file_digest, write_json
from src.collect_external import OVERPASS, capture_dates, collect_calendar, collect_roads, collect_weather
from src.enrich_traffic import verified_response
from src.lakehouse import LAKE_DIR, open_lake, snapshots
from src.validate_inference import validate_full_run


INTERIM = ROOT / "data/interim"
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


def infer(args, archive, inventory, run_dir):
    device = args.device
    if device == "auto":
        import torch

        device = "0" if torch.cuda.is_available() else "cpu"
    batch = args.batch or (4 if device == "cpu" else 8)
    precision = [] if device == "cpu" else ["--half"]
    print(f"YOLO inference on device {device} with batch {batch}", flush=True)
    subprocess.run(
        [sys.executable, "-m", "src.cctv_inference", "--inventory-dir", str(inventory),
         "--images-dir", str(archive), "--weights", str(WEIGHTS), "--output-dir", str(run_dir),
         "--full", "--device", device, "--batch", str(batch), "--retry-errors", *precision],
        cwd=ROOT, check=True,
    )


def prepared_inputs(args, metadata, archive):
    if args.prepared_dir:
        work = args.prepared_dir
        recorded = json.loads((work / "inputs.json").read_text(encoding="utf-8"))
        if recorded != input_identity(metadata, archive):
            raise ValueError("Prepared exports do not match the official metadata, archive signature, and weights.")
        summary = validate_full_run(work / "inference", work / "inventory")
        print(f"Reused verified results for {summary['analyzed']:,} images from {work}.", flush=True)
        return work

    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(INTERIM / "pipeline-writer.sqlite3", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        inventory = prepare_inventory(work, metadata, archive, args.workers)
        run_dir = work / "inference"
        try:
            summary = validate_full_run(run_dir, inventory)
        except (FileNotFoundError, AssertionError, ValueError, KeyError):
            infer(args, archive, inventory, run_dir)
            summary = validate_full_run(run_dir, inventory)
        else:
            print(f"Reused verified results for {summary['analyzed']:,} images.", flush=True)
        write_json(work / "validation.json", summary)
        collect_providers(inventory, work / "external", args.overpass_url)
    return work


def run_pipeline(args):
    metadata = RAW_DIR / "cctv_info.csv"
    archive = RAW_DIR / "cctv_images"
    if not metadata.is_file() or not archive.is_dir() or not WEIGHTS.is_file():
        raise ValueError("Place cctv_info.csv, cctv_images/, and models/yolo26l.pt in their documented locations.")
    work = prepared_inputs(args, metadata, archive)
    with open_lake(args.lake_dir, create=True) as lake:
        for layer, operation in (
            ("Bronze", lambda: bronze.ingest(lake, metadata, work)),
            ("Silver", lambda: silver.build(lake)),
            ("Gold", lambda: gold.build(lake)),
            ("Model evaluation", lambda: model_evaluation.build(lake, args.annotations)),
            ("Quality metrics", lambda: data_quality.build(lake)),
        ):
            print(f"{layer}: {'committed' if operation() else 'already current'}.", flush=True)
        count, images, detections = lake.connection.sql(
            "SELECT count(*), sum(images), sum(vehicles) FROM cctv.gold.camera_hour").fetchone()
        print(f"Gold snapshot {int(snapshots(lake).iloc[0].snapshot_id)} has {count:,} camera-hours, "
              f"{images:,} analyzed images, and {detections:,} detections in {args.lake_dir}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a numeric CUDA device index")
    parser.add_argument("--batch", type=int, help="inference batch size")
    parser.add_argument("--workers", type=int, default=8, help="image inventory worker count")
    parser.add_argument("--work-dir", type=Path, default=INTERIM / "pipeline", help="run state under data/interim/")
    parser.add_argument("--prepared-dir", type=Path, help="read-only completed run with inventory, inference, and provider receipts")
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR, help="persistent DuckLake directory")
    parser.add_argument("--annotations", type=Path, default=model_evaluation.ANNOTATIONS, help="reviewed COCO annotation JSON")
    parser.add_argument("--overpass-url", default=OVERPASS, help="OpenStreetMap Overpass endpoint")
    args = parser.parse_args()
    args.work_dir = (ROOT / args.work_dir).resolve()
    if args.work_dir == INTERIM or not args.work_dir.is_relative_to(INTERIM):
        parser.error("--work-dir must be a subdirectory of data/interim/")
    if args.device not in {"auto", "cpu"} and not args.device.isdecimal():
        parser.error("--device must be auto, cpu, or a numeric CUDA device index")
    if args.workers < 1 or (args.batch is not None and args.batch < 1):
        parser.error("Worker and batch counts must be positive")
    try:
        run_pipeline(args)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"Inference exited with status {error.returncode}. Correct the error and rerun to resume.\n")
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, AssertionError, sqlite3.Error, duckdb.Error) as error:
        parser.exit(1, f"Pipeline stopped. {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nInterrupted. Rerun the same command to resume.\n")


if __name__ == "__main__":
    main()
