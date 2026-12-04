# Handoff

The audited baseline is `1579f0b`. The dashboard works from `data/processed/traffic_analysis/camera_hour.csv.gz`, which is distributed outside Git. The official raw files are already under `data/raw/`. The backup and legacy model are separate from the repository. The audit verified 12 tests and a matching in-memory rebuild from five legacy exports.

Current milestone: scoped independent YOLO pipeline. The full inventory decoded 61,319 captures. The 40-image pilot and its generated camera-hour artifact are under `data/interim/`. See [status](PROJECT_STATUS.md) and [pipeline](DATA_PIPELINE.md).

Next: integrate three verified provider snapshots, continue conservative road review, and add the Insights view. Full archive inference remains pending. Keep the baseline and pilot separate. The local checkout and GitHub use different Git object formats. A SHA-256 publication checkout of the same verified remote carries tree-equivalent history from the existing SHA-1 checkout. A teammate can start with a fresh clone of remote `main`.

Commands: `python -m unittest discover -s tests -v` and `python -m streamlit run traffic_dashboard.py`. The independent run commands will be added when their entry points are tested.
