# Data pipeline

## One-command independent build

With the official images, camera metadata, and pinned model in their [required locations](../README.md#run-locally), run `uv run python run_pipeline.py` after installing `requirements-pipeline.txt`. The runner calls the existing inventory, inference, validation, provider, aggregation, and enrichment code. It builds the two independent dashboard CSVs from raw inputs and live provider responses.

The default state directory is `data/interim/pipeline/`. The runner saves input fingerprints and an inventory receipt, reuses the inference SQLite checkpoint, and retains checksum-verified responses from providers that have already succeeded. Repeat the command with the same inputs and settings to resume. After an input change, use a new work directory under `data/interim/`. The inventory tracks captures whose filename time is invalid. Camera-hour coverage uses timestamped captures from the validated manifest.

The runner stages the dashboard artifacts before publishing them to `data/processed/traffic_analysis/`. The enriched file has a companion provider provenance JSON and a road crosswalk CSV. A provider failure stops publication and leaves the completed inference checkpoint ready for retry. The existing dashboard artifacts remain available throughout staging.

## Individual stages

| Stage | Input and output | Current command or gap |
| --- | --- | --- |
| Official intake | `data/raw/cctv_info.csv` and `data/raw/cctv_images/` → `data/interim/inventory/{manifest.csv,cameras_clean.csv,archive_camera_counts.csv,inventory.json}` | `python -m src.cctv_ingest --workers 6`. Use `--camera` and `--per-camera` with a separate `--output-dir` for pilot scope. |
| Detection and cleaning | Images and checksum-pinned model → `image_results.csv`, `image_counts.csv`, `detections.csv`, `rejected_images.csv`, and run provenance | `python -m src.cctv_inference` with a scoped pilot or explicit `--full`. Defaults keep finite coarse vehicle boxes, clip to image bounds, and reject degenerate or low-confidence boxes. |
| External collection and integration | Verified provider responses → `data/external/` raw responses, normalized tables and provenance | `python -m src.collect_external`, then `python -m src.enrich_traffic --output data/processed/traffic_analysis/camera_hour_external.csv.gz`. |
| Camera-hour analysis | Counts, boxes, labels, rejections and cleaned cameras → `data/processed/traffic_analysis/camera_hour.csv.gz` | `python src/traffic_analysis.py --source-dir path/to/validated-export --images-dir data/raw/cctv_images` |
| Dashboard and results | Prepared camera-hour file → charts, sample coverage, and CSV breakdown | `python -m streamlit run traffic_dashboard.py` |

The baseline build never opens the images to run YOLO. The `--source-dir` option must point to the validated exports when `other/BKK_CCTV` is absent. Use `--output` to build comparison datasets without overwriting the baseline. The [validation guide](DATA_VALIDATION.md) explains how to interpret coverage.

## Independent pilot

1. Install `requirements-inference.txt` in Python 3.12. The inference CLI defaults to CPU even if the environment has CUDA wheels. Copy the SHA-256-verified [official model asset](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt) to `models/yolo26l.pt`.
2. The recorded CPU pilot used the original byte-checksum inventory in `data/interim/inventory/`. Use the reviewed inventory below for new runs. Its additional pixel check may reject pilot captures that the original accepted.
3. For the documented sample use `python -m src.cctv_inference --camera 277 --camera 126 --camera 112 --camera 150 --camera 206 --camera 939 --pilot-per-camera 6 --low-light-extra 4 --output-dir data/interim/runs/yolo26l-pilot-01`.
4. Run `python -m src.review_pilot --run-dir data/interim/runs/yolo26l-pilot-01`. Supply `--legacy-counts` optionally to compare image-level counts with the matched legacy manifest.
5. Run `python -m src.traffic_analysis --run-dir data/interim/runs/yolo26l-pilot-01 --output data/interim/pilot/camera_hour.csv.gz`. Pilot data cannot overwrite the saved baseline or use full-archive image coverage.
6. For an enriched pilot run `python -m src.enrich_traffic --input data/interim/pilot/camera_hour.csv.gz --output data/interim/pilot/camera_hour_external.csv.gz`. The original inference and camera-hour artifacts remain separate. Generate findings with `python -m src.traffic_insights --dataset data/interim/pilot/camera_hour_external.csv.gz`.

## Independent full archive

With Python 3.12 on Windows x64, the pipeline requirements install the pinned PyTorch and TorchVision CUDA 12.8 wheels. A compatible NVIDIA driver enables GPU inference. The [PyTorch version matrix](https://pytorch.org/get-started/previous-versions/) lists other builds.

```powershell
python -m pip install -r requirements-pipeline.txt
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0)); print(torch.ones(2, device='cuda').sum().item())"
python -m src.cctv_ingest --output-dir data/interim/inventory-reviewed --workers 8
python -m src.cctv_inference --inventory-dir data/interim/inventory-reviewed --pilot-per-camera 3 --device 0 --batch 8 --half --output-dir data/interim/runs/yolo26l-gpu-check
python -m src.cctv_inference --inventory-dir data/interim/inventory-reviewed --full --device 0 --batch 8 --half --output-dir data/interim/runs/yolo26l-full-01
```

The inventory maintains raw-file and decoded RGB checksums. Within each camera it retains the first usable copy of a pixel-identical frame by archive timestamp. Later copies remain in the inventory and acquire a rejection reason and a link to the retained capture. Low luminance alone does not exclude a decodable image.

Repeat the full command with the same settings and output directory to resume. SQLite commits each successful batch together and records rejected captures and inference failures individually. Add `--retry-errors` to reprocess saved failures after diagnosing them. Use a different output directory when changing the manifest, model, precision, or inference settings. The benchmark measured 300 images from all 100 cameras in 13.83 seconds, including model setup, file validation, decode, cleaning, and checkpoint writes. CSV export follows the measured interval. At 21.7 images/s the 61,319-image projection was about 47 minutes. The initial full run took 32 minutes 4 seconds in the same measured interval and about 32 minutes 29 seconds including startup and export.

Proceed with the camera-hour build after the full validation command succeeds. Collect or transfer the three verified provider snapshots before enrichment. Use the same reviewed road assignments for aggregation and enrichment.

```powershell
python -m src.validate_inference --inventory-dir data/interim/inventory-reviewed --run-dir data/interim/runs/yolo26l-full-01
python -m src.traffic_analysis --run-dir data/interim/runs/yolo26l-full-01 --images-dir data/raw/cctv_images --roads docs/reviewed_roads.csv --output data/processed/traffic_analysis/camera_hour_independent.csv.gz
python -m src.enrich_traffic --input data/processed/traffic_analysis/camera_hour_independent.csv.gz --inventory-dir data/interim/inventory-reviewed --roads docs/reviewed_roads.csv --output data/processed/traffic_analysis/camera_hour_independent_external.csv.gz
python -m src.traffic_insights --dataset data/processed/traffic_analysis/camera_hour_independent_external.csv.gz
python -m unittest discover -s tests -v
python -m streamlit run traffic_dashboard.py
```

## Package verification

Use the prepared baseline checksum `d44b0046f41d88abfc7ea48d9c5bd7880e8b8df311a09a2c01ca1270ec607344` for the inherited artifact in this handoff. Provider raw artifacts have separate receipts in [sources](DATA_SOURCES.md). Every independent inference export has a digest in `run.json`; every enriched artifact has a companion provenance JSON. Generated camera-hour gzip exports omit temporary names and timestamps for reproducibility. Transfer the required outputs out of band, with their manifests.

| Independent artifact | SHA-256 |
| --- | --- |
| Original reviewed `manifest.csv` | `d0d14233fdf3dc611745053a995a00b0704a81ffbd237ea1225deeaed40e2c8e` |
| Clean runner `manifest.csv` | `3e15c8b27474cc599113462ad8326d7ea4d1aa33be8e8f43f62da9b144e8b073` |
| `camera_hour_independent.csv.gz` | `71ab1e30debaf32916a5217fa34396b355e2007194d252190329a543e0c71ef3` |
| `camera_hour_independent_external.csv.gz` | `dd54b1095dc6a9fa6e5eac1e24d49c504111e77183665791bdd3915ab89a1bbe` |

The full run's `first-invocation.json` preserves the initial elapsed time locally. A completed-checkpoint replay found all 61,319 terminal statuses in 0.23 seconds before export and produced the same five CSV checksums.

The clean runner on Python 3.12.16 started with the 61,319 official files, official metadata, and pinned model. It resumed after an interruption, collected new provider responses, and reproduced both dashboard file digests above. Streamlit 1.68.0 served the resulting artifacts and AppTest verified both independent scopes. See [clean runner validation](DATA_VALIDATION.md#clean-runner-verification).
