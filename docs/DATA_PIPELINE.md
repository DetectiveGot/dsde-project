# Data pipeline

| Stage | Input and output | Current command or gap |
| --- | --- | --- |
| Official intake | `data/raw/cctv_info.csv` and `data/raw/cctv_images/` → `data/interim/inventory/{manifest.csv,cameras_clean.csv,archive_camera_counts.csv,inventory.json}` | `python -m src.cctv_ingest --workers 6`. Use `--camera` and `--per-camera` with a separate `--output-dir` for pilot scope. |
| Detection and cleaning | Images and trusted model → analyzed image counts, box records, and explicit failures | Independent inference pending. The baseline uses saved clean boxes and detailed labels from the backup. |
| External collection and integration | Verified provider responses → `data/external/` raw responses, normalized tables and provenance | `python -m src.collect_external` or `--provider roads`, `weather`, or `calendar`. Only verified outputs are eligible for later joins. |
| Camera-hour analysis | Counts, boxes, labels, rejections and cleaned cameras → `data/processed/traffic_analysis/camera_hour.csv.gz` | `python src/traffic_analysis.py --source-dir path/to/validated-export --images-dir data/raw/cctv_images` |
| Dashboard and results | Prepared camera-hour file → charts, sample coverage, and CSV breakdown | `python -m streamlit run traffic_dashboard.py` |

The baseline build never opens the images to run YOLO. The `--source-dir` option must point to the validated exports when `other/BKK_CCTV` is absent. Use `--output` to build comparison datasets without overwriting the baseline. The [validation guide](DATA_VALIDATION.md) explains how to interpret coverage.
