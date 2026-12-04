# Handoff

The audited baseline is `1579f0b`. The dashboard works from `data/processed/traffic_analysis/camera_hour.csv.gz`, which is distributed outside Git. The official raw files are already under `data/raw/`. The backup and legacy model are separate from the repository. The audit verified 12 tests and a matching in-memory rebuild from five legacy exports.

Current milestone: official metadata and archive intake. `python -m src.cctv_ingest --workers 6` decoded and reconciled 61,319 images across 100 cameras. The 36-image pilot inventory is separate. See [status](PROJECT_STATUS.md) and [pipeline](DATA_PIPELINE.md).

Next: the weather and calendar are present in `data/external/`. Finish validating an Overpass road response, then run the trusted-checkpoint inference pilot. Preserve baseline and pilot artifacts separately. The local checkout and GitHub use different Git object formats. A SHA-256 publication checkout of the same verified remote carries tree-equivalent history from the existing SHA-1 checkout. A teammate can start with a fresh clone of remote `main`.

Commands: `python -m unittest discover -s tests -v` and `python -m streamlit run traffic_dashboard.py`. The independent run commands will be added when their entry points are tested.
