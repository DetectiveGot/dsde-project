# Handoff

The audited baseline is `1579f0b`. The dashboard works from `data/processed/traffic_analysis/camera_hour.csv.gz`, which is distributed outside Git. The official raw files are already under `data/raw/`. The backup and legacy model are separate from the repository. The audit verified 12 tests and a matching in-memory rebuild from five legacy exports.

Current milestone: establish shared instructions before independent implementation. See [status](PROJECT_STATUS.md) and [pipeline](DATA_PIPELINE.md).

Next: validate official metadata and image manifests, verify a trusted checkpoint, collect three independent sources, and test a scoped inference pilot. Preserve the baseline and keep pilot artifacts out of Git.

Commands: `python -m unittest discover -s tests -v` and `python -m streamlit run traffic_dashboard.py`. The independent run commands will be added when their entry points are tested.
