"""Shared project paths and file I/O for reproducible pipeline artifacts."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data/raw"
INVENTORY_DIR = ROOT / "data/interim/inventory"
TIME_ZONE = "Asia/Bangkok"
BANGKOK = ZoneInfo(TIME_ZONE)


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


def read_csv(path, columns):
    import pandas as pd

    text_columns = {
        "camera_id", "timestamp", "path", "road", "class_name", "type_final",
        "camera_name", "location_en", "location_detail_en",
    }
    return pd.read_csv(path, usecols=columns, dtype={col: "string" for col in columns if col in text_columns})


def run_stage(description, stages):
    """Dispatch a course-module command while preserving its existing options."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("stage", choices=tuple(stages))
    args = parser.parse_args(sys.argv[1:2])
    stages[args.stage](sys.argv[2:])
