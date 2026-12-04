# Handoff

The audited baseline is `1579f0b`. The dashboard works from `data/processed/traffic_analysis/camera_hour.csv.gz`, which is distributed outside Git. The official raw files are already under `data/raw/`. The backup and legacy model are separate from the repository. The audit verified 12 tests and a matching in-memory rebuild from five legacy exports.

Current milestone: the independent 40-image YOLO pilot and enriched legacy and pilot datasets are available locally. The full inventory decoded 61,319 captures. The pilot artifacts are under `data/interim/`. Use `python -m src.traffic_insights --dataset data/processed/traffic_analysis/camera_hour_external.csv.gz` to reproduce the full-scope weather and road findings. See [status](PROJECT_STATUS.md) and [pipeline](DATA_PIPELINE.md).

Verification: 23 automated tests passed. Streamlit smoke checks covered the baseline, enriched baseline, enriched pilot, and a selection with no analyzed images. The localhost health check returned HTTP 200. The browser preview host was unavailable, so rendering and keyboard checks remain pending.

The clean GitHub clone smoke-tested dashboard commit `10b9434c5645b544a21ae43c0856ec0e5438361eef05800695e219ee0413b143` (local `e242f3e`). It rebuilt, enriched, and rendered the saved independent pilot from staged outputs and verified provider snapshots. That simulated a teammate setup without BKK_CCTV, raw photos, or weights in the clone. A real second-machine run is unverified.

Next: complete independent full-archive inference on a tested GPU, review the uncorroborated cameras and embedded timestamp discrepancies, then produce and verify the presentation package. Keep the baseline and pilot separate. The local checkout and GitHub use different object formats. For fresh work, clone the remote with SHA-256-capable Git. For this existing SHA-1 checkout, a publication copy of the same verified remote used `git fast-export` and `git fast-import`, compared trees, fetched remote `main`, and published only fast-forwards. `main` is the GitHub default branch.

Commands: `python -m unittest discover -s tests -v` and `python -m streamlit run traffic_dashboard.py`. The independent run commands will be added when their entry points are tested.
