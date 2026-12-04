# Data pipeline

| Stage | Input and output | Current command or gap |
| --- | --- | --- |
| Official intake | `data/raw/cctv_info.csv` and `data/raw/cctv_images/` → `data/interim/inventory/{manifest.csv,cameras_clean.csv,archive_camera_counts.csv,inventory.json}` | `python -m src.cctv_ingest --workers 6`. Use `--camera` and `--per-camera` with a separate `--output-dir` for pilot scope. |
| Detection and cleaning | Images and checksum-pinned model → `image_results.csv`, `image_counts.csv`, `detections.csv`, `rejected_images.csv`, and run provenance | `python -m src.cctv_inference` with a scoped pilot or explicit `--full`. Defaults keep finite coarse vehicle boxes, clip to image bounds, and reject degenerate or low-confidence boxes. |
| External collection and integration | Verified provider responses → `data/external/` raw responses, normalized tables and provenance | `python -m src.collect_external`, then `python -m src.enrich_traffic --output data/processed/traffic_analysis/camera_hour_external.csv.gz`. |
| Camera-hour analysis | Counts, boxes, labels, rejections and cleaned cameras → `data/processed/traffic_analysis/camera_hour.csv.gz` | `python src/traffic_analysis.py --source-dir path/to/validated-export --images-dir data/raw/cctv_images` |
| Dashboard and results | Prepared camera-hour file → charts, sample coverage, and CSV breakdown | `python -m streamlit run traffic_dashboard.py` |

The baseline build never opens the images to run YOLO. The `--source-dir` option must point to the validated exports when `other/BKK_CCTV` is absent. Use `--output` to build comparison datasets without overwriting the baseline. The [validation guide](DATA_VALIDATION.md) explains how to interpret coverage.

## Independent run

1. Install `requirements-inference.txt`. For the pilot CPU build, install `torch==2.9.1+cpu` and `torchvision==0.24.1+cpu` from `https://download.pytorch.org/whl/cpu` before installing the project requirements. Copy the SHA-256-verified [official model asset](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt) to `models/yolo26l.pt`.
2. Run `python -m src.cctv_ingest --workers 6` if the full inventory is missing.
3. For the documented sample use `python -m src.cctv_inference --camera 277 --camera 126 --camera 112 --camera 150 --camera 206 --camera 939 --pilot-per-camera 6 --low-light-extra 4 --output-dir data/interim/runs/yolo26l-pilot-01`.
4. Run `python -m src.review_pilot --run-dir data/interim/runs/yolo26l-pilot-01`. Supply `--legacy-counts` optionally to compare image-level counts with the matched legacy manifest.
5. Run `python -m src.traffic_analysis --run-dir data/interim/runs/yolo26l-pilot-01 --output data/interim/pilot/camera_hour.csv.gz`. Pilot data cannot overwrite the saved baseline or use full-archive image coverage.
6. For an enriched pilot run `python -m src.enrich_traffic --input data/interim/pilot/camera_hour.csv.gz --output data/interim/pilot/camera_hour_external.csv.gz`. The original inference and camera-hour artifacts remain separate. Generate findings with `python -m src.traffic_insights --dataset data/interim/pilot/camera_hour_external.csv.gz`.

After validating the device and review scope, run `python -m src.cctv_inference --full --device 0 --batch 8 --output-dir data/interim/runs/yolo26l-full-01` in a CUDA-enabled environment. Repeat the identical command to resume. Use `--retry-errors` to retry recorded inference failures. CPU is the default; the tested pilot rate would imply roughly 134 hours on this CPU at the same settings. GPU throughput has not been measured. The full inference run has not been executed.

## Package verification

Use the prepared baseline checksum `d44b0046f41d88abfc7ea48d9c5bd7880e8b8df311a09a2c01ca1270ec607344` for the inherited artifact in this handoff. Provider raw artifacts have separate receipts in [sources](DATA_SOURCES.md). Every independent inference export has a digest in `run.json`; every enriched artifact has a companion provenance JSON. Generated camera-hour gzip exports omit temporary names and timestamps for reproducibility. Transfer the required outputs out of band, with their manifests.

The clean clone verified aggregation, enrichment and dashboard rendering through Streamlit's automated interface. Tested runtime versions included Python 3.12.15 with Pandas 3.0.6 for intake/inference and Streamlit 1.68.0, Altair 6.3.0, PyDeck 0.9.3 and Pandas 3.1.2 for dashboard checks. The same-host clone reused known Python environments.
