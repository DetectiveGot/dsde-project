"""Ingest source revisions into Bronze with row provenance and retained payloads."""

import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path

import pyarrow as pa

from src.cctv_ingest import RAW_DIR, ROOT, file_digest
from src.lakehouse import LAKE_DIR, commit, open_lake, replace


EXTERNAL = {
    "osm_ways": ("openstreetmap", "raw.json"),
    "weather_hours": ("open_meteo", "raw.json"),
    "holiday_entries": ("bank_of_thailand", "raw.pdf"),
}
INFERENCE_EXPORTS = {
    "image_results": "image_results.csv",
    "image_counts": "image_counts.csv",
    "detections": "detections.csv",
    "rejected_images": "rejected_images.csv",
}
LEDGER_SCHEMA = pa.schema([
    ("source_name", pa.string()), ("source_file", pa.string()), ("source_sha256", pa.string()),
    ("ingested_at", pa.timestamp("us", tz="UTC")), ("provenance", pa.string()), ("source_kind", pa.string()),
])


def sources(metadata, work):
    records = [
        ("cctv_metadata", "raw/cctv_info.csv", metadata, "official CSV", metadata),
        ("image_inventory", "inventory/manifest.csv", work / "inventory/manifest.csv",
         "complete archive inventory", work / "inventory/inventory.json"),
    ]
    for name, filename in INFERENCE_EXPORTS.items():
        records.append((name, "inference/" + filename, work / "inference" / filename,
                        "saved independent inference export after filtering", work / "inference/run.json"))
    for name, (provider, filename) in EXTERNAL.items():
        records.append((name, f"external/{provider}/{filename}", work / "external" / provider / filename,
                        "verified provider response", work / "external" / provider / "provenance.json"))
    return records


def external_records(name, payload):
    if name == "osm_ways":
        return json.loads(payload)["elements"]
    if name == "weather_hours":
        hourly = json.loads(payload)["hourly"]
        return [dict(zip(hourly, values)) for values in zip(*hourly.values(), strict=True)]
    from pypdf import PdfReader
    from src.collect_external import parse_calendar

    text = "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(payload)).pages)
    return parse_calendar(text).to_dict("records")


def append(lake, table, arrow):
    sql = lake.connection
    sql.register("incoming_bronze", arrow)
    try:
        if not lake.table_exists(("bronze", table)):
            sql.execute(f"CREATE TABLE cctv.bronze.{table} AS SELECT * FROM incoming_bronze LIMIT 0")
        if arrow.num_rows:
            lake.load_table(("bronze", table)).append(arrow)
    finally:
        sql.unregister("incoming_bronze")


def ingest(lake, metadata, work):
    files = sources(metadata, work)
    active = {name: file_digest(path) for name, _, path, _, _ in files}
    sql = lake.connection
    if lake.table_exists(("bronze", "source_files")):
        existing = set(sql.execute("SELECT source_name, source_sha256 FROM cctv.bronze.source_files").fetchall())
        current = dict(sql.execute("SELECT source_name, source_sha256 FROM cctv.bronze.active_sources").fetchall())
        if active == current:
            return False
    else:
        existing = set()
    with commit(lake, "Bronze source revisions"):
        entries = []
        for name, logical_path, path, kind, receipt in files:
            digest = active[name]
            if (name, digest) in existing:
                continue
            provenance = {"origin": kind} if receipt == path else json.loads(receipt.read_text(encoding="utf-8"))
            seen = datetime.now(timezone.utc)
            entries.append((name, logical_path, digest, seen, json.dumps(provenance, default=str), kind))
            if name in EXTERNAL:
                payload = path.read_bytes()
                if provenance["sha256"] != digest:
                    raise ValueError(f"{logical_path} disagrees with its provider receipt.")
                append(lake, "external_payloads", pa.table({
                    "source_name": [name], "source_sha256": [digest], "payload": pa.array([payload], type=pa.binary()),
                }))
                records = external_records(name, payload)
                arrow = pa.table({
                    "source_sha256": pa.array([digest] * len(records), type=pa.string()),
                    "source_row": pa.array(range(1, len(records) + 1), type=pa.int64()),
                    "record": pa.array([json.dumps(row, default=str) for row in records], type=pa.string()),
                })
            else:
                arrow = sql.execute("""
                    SELECT ?::VARCHAR AS source_sha256, row_number() OVER () AS source_row, to_json(row_data)::VARCHAR AS record
                    FROM read_csv(?, header=true, all_varchar=true, null_padding=true, parallel=false) row_data
                """, [digest, str(path)]).to_arrow_table()
            append(lake, name, arrow)
        ledger = pa.Table.from_pylist([dict(zip(LEDGER_SCHEMA.names, row)) for row in entries], schema=LEDGER_SCHEMA)
        append(lake, "source_files", ledger)
        sql.register("active_bronze_sources", pa.table({"source_name": list(active), "source_sha256": list(active.values())}))
        try:
            replace(lake, "bronze", "active_sources", "SELECT * FROM active_bronze_sources")
        finally:
            sql.unregister("active_bronze_sources")
    return True


def active_rows(name):
    return (f"SELECT source_row, record::JSON AS record FROM cctv.bronze.{name} "
            f"WHERE source_sha256 = (SELECT source_sha256 FROM cctv.bronze.active_sources WHERE source_name = '{name}')")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data/interim/pipeline")
    parser.add_argument("--metadata", type=Path, default=RAW_DIR / "cctv_info.csv")
    args = parser.parse_args()
    with open_lake(args.lake_dir, create=True) as lake:
        print("Bronze committed." if ingest(lake, args.metadata, args.work_dir) else "Bronze already current.")


if __name__ == "__main__":
    main()
