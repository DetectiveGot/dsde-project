# Handoff

The audited baseline is `1579f0b`. The dashboard works from `data/processed/traffic_analysis/camera_hour.csv.gz`, which is distributed outside Git. The official raw files are already under `data/raw/`. The backup and legacy model are separate from the repository. The audit verified 12 tests and a matching in-memory rebuild from five legacy exports.

The independent 40-image YOLO pilot and enriched inherited and pilot datasets are available locally. The reviewed inventory in `data/interim/inventory-reviewed/` accounts for 61,319 files, including 988 pixel-identical repeats. The RTX 4060 benchmark processed the 300-image sample in 13.83 seconds. The full GPU run started on December 5, 2026, and writes checkpoints in `data/interim/runs/yolo26l-full-01/`. See [status](PROJECT_STATUS.md) and [pipeline](DATA_PIPELINE.md) for the exact resume and validation commands.

The current branch passed 25 automated tests, including the independent full scope and an empty selection on synthetic fixtures. Earlier Streamlit smoke checks on saved files covered the inherited baseline, enriched baseline and enriched pilot. The localhost health check returned HTTP 200. The browser preview host was unavailable in that test.

The clean GitHub clone smoke-tested dashboard commit `10b9434c5645b544a21ae43c0856ec0e5438361eef05800695e219ee0413b143` (local `e242f3e`). It rebuilt, enriched, and rendered the saved independent pilot from staged outputs and verified provider snapshots. That simulated a teammate setup without BKK_CCTV, raw photos, or weights in the clone. A real second-machine run is unverified.

Next, validate the checkpoint export, build both independent camera-hour scopes, reproduce the findings, and verify the dashboard. The local checkout and GitHub use different object formats. For fresh work, clone the remote with SHA-256-capable Git. For this existing SHA-1 checkout, a publication copy of the same verified remote used `git fast-export` and `git fast-import`, compared trees, fetched remote `main`, and published only fast-forwards. `main` is the GitHub default branch.

Run the checks with `python -m unittest discover -s tests -v` and the dashboard with `python -m streamlit run traffic_dashboard.py`.
