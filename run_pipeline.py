"""Build the CCTV Bronze, Silver, and Gold DuckLake from official inputs."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import duckdb

from src import model_evaluation
from src._common import RAW_DIR, ROOT, write_json
from src.data_engineering import LAKE_DIR, build_gold, build_quality, build_silver, ingest_bronze, open_lake, snapshots
from src.data_extraction import OVERPASS, collect_providers
from src.vehicle_detection import WEIGHTS, input_identity, prepare_inventory, validate_full_run


INTERIM = ROOT / "data/interim"


def infer(args, archive, inventory, run_dir):
    device = args.device
    if device == "auto":
        import torch

        device = "0" if torch.cuda.is_available() else "cpu"
    batch = args.batch or (4 if device == "cpu" else 8)
    precision = [] if device == "cpu" else ["--half"]
    print(f"YOLO inference on device {device} with batch {batch}", flush=True)
    subprocess.run(
        [sys.executable, "-m", "src.vehicle_detection", "infer", "--inventory-dir", str(inventory),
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
            ("Bronze", lambda: ingest_bronze(lake, metadata, work)),
            ("Silver", lambda: build_silver(lake)),
            ("Gold", lambda: build_gold(lake)),
            ("Model evaluation", lambda: model_evaluation.build(lake, args.annotations)),
            ("Quality metrics", lambda: build_quality(lake)),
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
