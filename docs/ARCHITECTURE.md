# Architecture

```mermaid
flowchart LR
    Official[Official metadata and raw images] --> Intake[Official intake and manifest]
    Intake --> Infer[Independent YOLO run]
    Infer --> Validate[Full export and inventory validation]
    Official --> Bronze[Bronze retained input records]
    Intake --> Bronze
    Validate --> Bronze
    Providers[Verified web responses] --> Bronze
    Bronze --> Silver[Silver typed and validated entities]
    Silver --> Gold[Gold analytical tables and measures]
    Review[Reviewed COCO annotations] --> Gold
    Gold --> Dashboard[Streamlit dashboard]
    Legacy[Prepared CSV exports] --> Dashboard
```

The catalog is a persistent DuckLake database at `data/lakehouse/catalog.ducklake`, with Parquet tables in `data/lakehouse/parquet/`. PyDuckLake opens the catalog, manages the three namespaces, appends source data, and handles transactions, commit messages, and snapshot reads. DuckDB SQL types and validates the records, enforces the logical key checks, and builds the Gold grid and summaries.

`run_pipeline.py` invokes the existing archive inventory, detection, and source collection code when inputs are missing. It can import a validated independent checkpoint through `--prepared-dir`. The three layer commits are separate so an interrupted pipeline keeps its completed stages. Within each stage, related table changes and their build fingerprint commit together. Gold preserves the existing dashboard grain and supplies the original visualization functions.

Only saved detection exports after filtering were available for migration. Bronze identifies their origin and retains all of their rows. The original CCTV photos stay outside the catalog. See [pipeline](DATA_PIPELINE.md) and [relational schema](DATA_DICTIONARY.md).

## Course source map

| Source file | Course topic | Responsibility and output |
| --- | --- | --- |
| [data_extraction.py](../src/data_extraction.py) | Data Extraction | Accesses sources, parses official metadata, Overpass JSON, ERA5 hourly JSON, and the Bank of Thailand PDF, then loads normalized records, raw responses, and provenance receipts. |
| [vehicle_detection.py](../src/vehicle_detection.py) | Computer Vision and input validation | Inventories captures, identifies exact duplicates, verifies the pinned YOLO model, resumes SQLite checkpoints, and writes validated per-image and per-box CSVs. |
| [data_engineering.py](../src/data_engineering.py) | Data Engineering and PyDuckLake | Initializes the catalog, records source files and source rows in Bronze, validates typed entities in Silver, aggregates and enriches Gold, and exposes data quality, snapshots, and time travel. |
| [data_analysis.py](../src/data_analysis.py) | Data Science | Defines camera-hour grain, descriptive statistics, composition, time profiles, Pearson and Spearman correlations, and matched weather and day comparisons. |
| [spatial_analysis.py](../src/spatial_analysis.py) | Spatial Analysis | Validates coordinates, matches reviewed road labels against nearby OSM geometry, assigns corroborated road classes, and prepares comparable camera and road rankings. |
| [data_visualization.py](../src/data_visualization.py) | Data Visualization | Builds Altair bars, lines, box plots, heatmaps, and correlation matrices, and PyDeck camera maps. Renders the traffic and DuckLake views. |
| [run_pipeline.py](../run_pipeline.py) | Reproducible pipeline | Runs the complete pipeline from the official inputs, automatically collects the three external sources, and reuses compatible checkpoints. |
| [traffic_dashboard.py](../traffic_dashboard.py) | Business Intelligence | Selects the dataset and filters, lays out Streamlit tabs, and calls the analytical and visualization functions. |
| [model_evaluation.py](../src/model_evaluation.py) | Model review | Retains the COCO review workflow, annotation validation, and separate model metrics. The local status reflects available reviewed annotations. |
| [_common.py](../src/_common.py) | Shared implementation | Defines project-relative paths, file hashing, atomic writes, typed CSV reads, and command dispatch used by multiple course modules. |
