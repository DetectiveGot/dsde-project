# Bangkok Vehicle Traffic Pattern Analysis

The dashboard explores vehicle detections in CCTV snapshots across Bangkok. All timestamps use Bangkok local time (UTC+7). Filter dates, hours, weekdays, roads, cameras, and vehicle labels from the sidebar. Enriched datasets also offer a weather filter.

Shared instructions are in [AGENTS.md](AGENTS.md). See the [project status](docs/PROJECT_STATUS.md), [architecture](docs/ARCHITECTURE.md), [pipeline](docs/DATA_PIPELINE.md), [sources](docs/DATA_SOURCES.md), and [handoff](docs/HANDOFF.md) for implementation and provenance.

The source is organized by course topic. Start with the [source map](docs/ARCHITECTURE.md#course-source-map) for the responsibility and output of each module.

| Dashboard section | What it shows |
| --- | --- |
| Overview | Vehicle detections, cameras with observations, analyzed images, average detections per image, and overall composition. |
| Spatial Analysis | Camera locations, proportional symbols, and road and camera rankings on a common rate scale. |
| Temporal Analysis | Chronological hourly and daily lines, peak observation periods, date and road heatmaps on a shared color scale, and matched-day profiles on a shared vertical scale. |
| Road and Vehicle Analysis | 100% composition bars, the most observed labels on each road, distributions of camera-hour averages, and downloadable breakdowns. |
| Coverage | Analyzed images, zero-detection images, observed camera-hours, and archive coverage. |
| Insights | Filtered composition and matched time and weekend comparisons. Enriched datasets also show a rainy/dry comparison chart and sample counts. |
| Lakehouse Explorer | Bronze, Silver, and Gold schemas, record previews, DuckLake snapshots, and commit history. |
| Data Quality | Coverage, rejected and duplicate records, reconciliation, and saved confidence distributions. |
| Model Evaluation | Real sample captures, saved boxes, a COCO annotation template, and metrics after review. |
| Relationships | Grid-hour Pearson and Spearman matrices, rainfall and temperature plots, composition, and matched comparisons. |

The dashboard defaults to **Gold · independent full archive** when the catalog is present. It retains prepared CSVs as alternate scopes. The Gold run includes 60,331 analyzed images and 571,434 detections across 100 cameras. Bronze and Silver account for the 988 excluded exact-pixel repeats. See the [DuckLake workflow](docs/DATA_PIPELINE.md) and [findings](docs/ANALYSIS_INSIGHTS.md).

### Filter by weather

Choose an enriched dataset, then select **All weather**, **Rainy**, or **Dry** in the sidebar. Rainy hours have at least 0.1 mm of precipitation in the shared Open-Meteo ERA5 grid near Bangkok. Dry hours have a measured value below 0.1 mm. All weather includes unavailable readings.

The selection applies to the overview, map, time and road charts, CSV export, coverage, and other findings. In **Insights**, **Rainy vs. dry grid hours** shows both conditions for the selected dates, hours, weekdays, roads, cameras, and vehicle types. It compares camera and clock-hour pairs observed under both conditions and gives each pair equal weight.

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open a terminal at the repository root. Place the three supplied inputs here:

```text
data/raw/cctv_images/<camera_id>/<capture>.jpg
data/raw/cctv_info.csv
models/yolo26l.pt
```

```powershell
uv venv
uv pip install -r requirements-pipeline.txt
uv run --no-project python run_pipeline.py
uv run --no-project streamlit run traffic_dashboard.py
```

The repository pins Python 3.12. The pipeline requirements install inference, data processing, PDF parsing, and Streamlit. The runner automatically selects CUDA device 0 with FP16 when PyTorch detects a compatible NVIDIA GPU. It falls back to CPU when CUDA is unavailable. Use `--device cpu` to opt into CPU or `--device 1` to select a second CUDA device. The full archive takes substantially longer on CPU. The first run needs internet access to collect OpenStreetMap, Open-Meteo, and Bank of Thailand data.

PyDuckLake manages the persistent `data/lakehouse/catalog.ducklake`. DuckDB SQL transforms the source records into Silver and Gold tables. Table data lives in `data/lakehouse/parquet/`. The original images stay in the archive and DuckLake stores their relative paths. Keep raw inputs, model weights, and generated artifacts outside Git.

Run the same command again after an interruption. `data/interim/pipeline/` holds the inventory, SQLite inference checkpoint, provider responses, and validation receipt. Completed images and verified provider responses are reused. To start separately, pass `--work-dir data/interim/pipeline-new`. Keep inputs and model settings consistent when resuming.

This checkout uses `.python-version` and the requirements files. The `--no-project` flag uses the environment installed by `uv pip` even when a parent folder has its own uv project. In a standalone checkout, uv may report that no project was found and still run the command. [Pipeline commands and reuse options](docs/DATA_PIPELINE.md)

If this checkout already has a managed `.venv`, use a separate environment from PowerShell.

```powershell
uv venv .venv-lakehouse
$env:VIRTUAL_ENV = (Resolve-Path .venv-lakehouse).Path
uv pip install -r requirements-pipeline.txt
uv run --no-project streamlit run traffic_dashboard.py
```

### Review detections

In **Model Evaluation**, choose a sample camera and capture to inspect the saved boxes. Export a fresh COCO template and retain its image checksums. Annotate every visible target vehicle independently and mark the full frame `"reviewed": true` after review. A reviewed image may have zero vehicles. Fill the provenance fields in `info`, save the file as `data/annotations/ground_truth.json`, and run `uv run --no-project python -m src.model_evaluation`. The dashboard displays **Not Evaluated** until reviewed full-frame annotations are available. [Annotation and metric rules](docs/DATA_VALIDATION.md#model-evaluation) · [Inherited reference audit](docs/BKK_CCTV_REFERENCE_AUDIT.md)

### Reuse a prepared dataset

When an authorized prepared dataset is already available, install `requirements-traffic.txt` instead and start Streamlit. Transfer the independent CSVs with their provenance for a reproducible demo. The inherited baseline described below remains a separate option.

The prepared dashboard dataset is at `data/processed/traffic_analysis/camera_hour.csv.gz`. Running the dashboard only requires this prepared file. To rebuild it when the source exports are available, pass their location and optionally the raw archive directory.

```powershell
uv run --no-project python -m src.data_analysis camera-hours --source-dir path/to/validated-export --images-dir data/raw/cctv_images
```

Omit `--images-dir` if you only have the CSV exports. This retains the processed-image counts and known rejection counts, with archive totals blank. `--images-dir` accepts the directory containing the camera-ID folders. The legacy build reads filenames for coverage. Supply `--source-dir` if the default `other/BKK_CCTV` is unavailable. The independent inference workflow and collection status are tracked in the [pipeline](docs/DATA_PIPELINE.md).

## Inherited baseline inputs

| Path relative to the source root | Use |
| --- | --- |
| `data/processed/detection_image_counts_full_yolo26l_clean.csv` | One row per processed image, including images with `n_vehicles_clean = 0`. |
| `data/processed/detections_full_yolo26l_clean.csv` | Retained YOLO26L detections with camera ID, capture time, image path, detector class, confidence, and box coordinates. |
| `data/processed/detections_full_classified.csv` | Saved detailed labels, matched to full-run boxes by their image and detection fields. |
| `data/processed/rejected_images.csv` | Captures with explicit rejection records. |
| `processed/cameras_clean.csv` | Camera names, description, and coordinates keyed by camera ID. |

The inherited baseline build uses the saved full detection run and its detailed classifier export. The independent runner uses the official raw captures and pinned weights to produce fresh coarse vehicle detections.

The metadata has no dedicated road column. Silver uses explicit names in the camera location and the reviewed assignments in `docs/reviewed_roads.csv`. An OSM road class is assigned only when the name and nearby geometry agree. Ambiguous locations remain visible in the dashboard.

## Read the metrics

- **Detections per image.** The default first computes a mean within each observed camera, date, and hour, then gives those camera-hours equal weight. **Equal image weight** divides selected detections by analyzed images directly. Both include observed images with zero detections and exclude unprocessed images. Choosing a vehicle type changes the numerator while keeping every analyzed image in the denominator.
- **Vehicle-type shares.** The numerator is detections of that type. The denominator is all detections in the same scope, regardless of the selected types or average weighting. Shares are blank when the total is zero. The four YOLO classes cover the full dataset. The optional detailed view uses the notebook's confidence-filtered labels and marks the remaining groups with a `(YOLO)` suffix. Detailed proportions describe the labels available for those detections. The notebook applied crop-size and edge exclusions, so fine-label coverage varies with visibility and image composition.
- **Colors and composition.** Vehicle labels retain their family colors across filters. Car, motorcycle, truck, bus, van, and other use distinct hues. Detailed buckets such as taxi and sedan share the car color. Tuk-tuk uses other. Road composition groups labels by family and uses a light-gray segment for detections outside the active vehicle filter, so each bar still represents all detections on that road. The two heatmaps use the same sequential scale. Gray indicates unavailable cells, while observed zero uses the lightest blue.
- **Map and distributions.** Camera symbol area is proportional to detections per image. Its scale is fixed to the largest observed camera-hour rate in the dataset. An outlined circle indicates an observed zero and a gray dot indicates missing observations. Road box plots show the distribution of observed camera-hour averages with equal weight per camera-hour. The whiskers show the observed minimum and maximum.
- **Day comparisons.** By default, the comparison uses only camera and clock-hour pairs with at least one processed image on every selected day. The day table includes the actual image count for each day. You can turn off matching to see each day's available observations.
- **Coverage.** The coverage table reports processed images, observed camera-hours, known rejects, and archived image totals when provided. Captures that never reached the archive cannot be counted without a capture schedule. Empty hours remain blank in averages. The supplied archive covers August 25–31, 2026, with captures in the 06:00–21:59 hour bins. The 21:00 bin has relatively few images.
- **Interpretation.** Snapshot detections measure vehicles visible in a camera view at capture time. The same vehicle can appear repeatedly. Camera framing, image quality, and detection errors affect comparisons. These counts cannot establish traffic flow, speed, or unique vehicles moving through a road segment.

The inherited build contains 60,147 processed images from 100 cameras, including 2,943 zero-vehicle images and 560,062 retained detections. Of 61,319 archived images, 504 are known rejects and 668 have no matching image result or rejection record. The detailed export matches 10,915 detections, with 10,342 accepted labels. Fifty-eight cameras have explicit road names in their metadata. Cameras without a named road remain in the overall analysis and map. The seven sampled dates support day comparisons and give one occurrence of each weekday. A recurring weekly pattern would require repeated weeks.

## Run the tests

```powershell
uv run --no-project python -m unittest discover -s tests -v
```

The tests check source reconciliation, timestamp conversion, archive coverage, zero-vehicle images, missing hours, weighting, road overrides, and matched-day comparisons. Visualization tests check color stability, road composition denominators, filter intersections, gaps in time series, and proportional map symbols.
