# Handoff

The audited baseline is `1579f0b`. The dashboard works from `data/processed/traffic_analysis/camera_hour.csv.gz`, which is distributed outside Git. The official raw files are already under `data/raw/`. The backup and legacy model are separate from the repository. The audit verified 12 tests and a matching in-memory rebuild from five legacy exports.

Current milestone: official metadata and archive intake. `python -m src.cctv_ingest --workers 6` decoded and reconciled 61,319 images across 100 cameras. The 36-image pilot inventory is separate. See [status](PROJECT_STATUS.md) and [pipeline](DATA_PIPELINE.md).

Next: collect the three independent sources, then build and test the trusted-checkpoint inference pilot. Preserve the baseline and keep pilot artifacts out of Git. The local checkout and GitHub use different Git object formats. A temporary publication checkout for the same verified remote carried the documentation history to SHA-256 without changing the original SHA-1 objects.

Commands: `python -m unittest discover -s tests -v` and `python -m streamlit run traffic_dashboard.py`. The independent run commands will be added when their entry points are tested.
