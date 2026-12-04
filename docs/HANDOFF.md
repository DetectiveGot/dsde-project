# Handoff

The audited baseline is `1579f0b`. The dashboard works from `data/processed/traffic_analysis/camera_hour.csv.gz`, which is distributed outside Git. The official raw files are already under `data/raw/`. The backup and legacy model are separate from the repository. The audit verified 12 tests and a matching in-memory rebuild from five legacy exports.

Current milestone: the independent 40-image YOLO pilot and enriched legacy and pilot datasets are available locally. The full inventory decoded 61,319 captures. The pilot artifacts are under `data/interim/`. Use `python -m src.traffic_insights --dataset data/processed/traffic_analysis/camera_hour_external.csv.gz` to reproduce the full-scope weather and road findings. See [status](PROJECT_STATUS.md) and [pipeline](DATA_PIPELINE.md).

Dashboard verification: 22 automated tests passed, and Streamlit smoke checks covered the baseline, enriched baseline, enriched pilot, and a selection with no analyzed images. The localhost health check returned HTTP 200. The browser preview host was unavailable, so rendering and keyboard checks remain pending.

Next: verify the package from a clean clone. Full archive inference and review of uncorroborated cameras remain pending. Keep the baseline and pilot separate. The local checkout and GitHub use different Git object formats. A SHA-256 publication checkout of the same verified remote carries tree-equivalent history from the existing SHA-1 checkout. A teammate can start with a fresh clone of remote `main`.

Commands: `python -m unittest discover -s tests -v` and `python -m streamlit run traffic_dashboard.py`. The independent run commands will be added when their entry points are tested.
