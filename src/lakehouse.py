"""Open the persistent CCTV DuckLake catalog and publish transactional SQL stages."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

from src.cctv_ingest import ROOT


LAKE_DIR = ROOT / "data/lakehouse"
CATALOG = "cctv"
LAYERS = ("bronze", "silver", "gold")


def identifier(name):
    return '"' + name.replace('"', '""') + '"'


def open_lake(directory=LAKE_DIR, *, create=False):
    from pyducklake import Catalog

    directory = Path(directory).resolve()
    if create and directory.is_relative_to(ROOT / "data/raw"):
        raise ValueError("The DuckLake must be outside the official raw input directory.")
    catalog_file = directory / "catalog.ducklake"
    if not create and not catalog_file.is_file():
        raise FileNotFoundError(f"No DuckLake catalog at {catalog_file}. Run the pipeline first.")
    directory.mkdir(parents=True, exist_ok=True)
    lake = Catalog(CATALOG, catalog_file.as_posix().replace("'", "''"),
                   data_path=(directory / "parquet").as_posix() + "/")
    if create:
        for layer in LAYERS:
            if not lake.namespace_exists(layer):
                with lake.begin_transaction():
                    lake.set_commit_message(f"Create {layer} namespace", author="cctv-pipeline")
                    lake.create_namespace(layer)
    return lake


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


@contextmanager
def commit(lake, message):
    with lake.begin_transaction():
        lake.set_commit_message(message, author="cctv-pipeline")
        yield lake.connection


def stage_is_current(lake, layer, version, tables, state="build_state"):
    return (lake.table_exists((layer, state)) and
            all(lake.table_exists((layer, name)) for name in tables) and
            lake.connection.execute(f"SELECT fingerprint FROM cctv.{layer}.{state}").fetchone() == (version,))


def replace(lake, layer, table, query):
    """Replace rows without discarding DuckLake table identity or historical versions."""
    target = lake.fully_qualified_name(layer, table)
    sql = lake.connection
    if lake.table_exists((layer, table)):
        sql.execute(f"DELETE FROM {target}")
        sql.execute(f"INSERT INTO {target} BY NAME {query}")
    else:
        sql.execute(f"CREATE TABLE {target} AS {query}")


def save_stage(lake, layer, version, state="build_state"):
    lake.connection.execute("CREATE OR REPLACE TEMP TABLE stage_fingerprint AS SELECT ? AS fingerprint", [version])
    replace(lake, layer, state, "SELECT * FROM stage_fingerprint")


def snapshots(lake):
    return lake.connection.sql("""
        SELECT * REPLACE(changes::VARCHAR AS changes) FROM cctv.snapshots() ORDER BY snapshot_id DESC
    """).to_arrow_table().to_pandas()


def preview(lake, layer, table, limit=100, snapshot_id=None):
    scan = lake.load_table((layer, table)).scan().with_limit(limit)
    if snapshot_id is not None:
        scan = scan.with_snapshot(snapshot_id)
    return scan.to_arrow().to_pandas()


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-dir", type=Path, default=LAKE_DIR)
    args = parser.parse_args()
    with open_lake(args.lake_dir) as lake:
        print(snapshots(lake).to_string(index=False))


if __name__ == "__main__":
    main()
