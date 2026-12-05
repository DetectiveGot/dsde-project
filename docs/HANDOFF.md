# Handoff

On December 5, 2026, the independent YOLO26l run reconciled all 61,319 official captures across 100 cameras. The reviewed inventory identified 988 later copies with identical decoded pixels. The GPU analyzed 60,331 images, returned 571,434 detections, and recorded 2,976 analyzed images with zero detections. The run took about 32 minutes 29 seconds on the RTX 4060 Laptop GPU, including startup and export. The exact resume command reproduced all five exported CSV checksums.

For the demo, select **Enriched independent full archive** in Streamlit. Its data is `data/processed/traffic_analysis/camera_hour_independent_external.csv.gz`. The corresponding unjoined data is `camera_hour_independent.csv.gz`. Both inherited baseline artifacts remain available with their original checksums. The prepared data, raw files, provider snapshots, and model weights are outside Git. Transfer authorized copies with their provenance or follow the [rebuild instructions](DATA_PIPELINE.md).

The reviewed manifest is `data/interim/inventory-reviewed/manifest.csv`. Full inference and the resumable SQLite checkpoint are under `data/interim/runs/yolo26l-full-01/`. The initial timing receipt is `first-invocation.json`. Review the [sources](DATA_SOURCES.md), [validation evidence](DATA_VALIDATION.md), and [independent findings](ANALYSIS_INSIGHTS.md) before presenting.

The pipeline implementation milestone is local commit `948c0f1`. The completed results passed 25 automated tests, Streamlit AppTest across all six saved dataset options, combined filters, an empty period, and local HTTP health. Browser preview was unavailable, and a second physical machine has yet to run the full pipeline. A prior clean clone smoke-tested the saved pilot workflow at GitHub commit `10b9434c5645b544a21ae43c0856ec0e5438361eef05800695e219ee0413b143`.

The dashboard weather update passed 27 automated tests. Saved-artifact checks verified all three weather choices on each enriched scope and confirmed that the corresponding non-enriched scopes omit the control. The Insights comparison retains both conditions within the other selections. See the [dashboard weather instructions](../README.md#filter-by-weather).

The previous runner produced the independent CSVs in local commit `5049af6`. The current runner builds a persistent DuckLake at `data/lakehouse/catalog.ducklake` using Parquet under `data/lakehouse/parquet/`. It imported the previously verified full inference exports without running the model again. Gold is the preferred dashboard scope. A clean 200-image Windows build verified the new stages, live provider acquisition, and unchanged snapshot on replay. See [validation](DATA_VALIDATION.md#medallion-verification) and [run instructions](../README.md#run-locally).

The Model Evaluation tab contains a 161-image sample. The real catalog is **Not Evaluated** until manual COCO annotations are reviewed. Save them outside Git in `data/annotations/ground_truth.json` and run the evaluator after review.

For a fresh checkout, use SHA-256-capable Git with the authorized dsde-project repository. The existing SHA-1 workspace publishes through a SHA-256 checkout of the same verified remote. Compare trees and check upstream ancestry before pushing fast-forwards. GitHub's default branch is `main`.

The December 6 submission checklist remains open for the presentation PDF, video, Google Drive permissions, myCourseVille link, Discord post, and signed-out verification. See [requirements](PROJECT_REQUIREMENTS.md).
