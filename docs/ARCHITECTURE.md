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
