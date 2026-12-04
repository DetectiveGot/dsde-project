# Architecture

```mermaid
flowchart LR
    Official[Official metadata and raw images] --> Intake[Official intake and manifest]
    Intake --> Infer[Independent YOLO run]
    Legacy[Validated legacy exports] --> Aggregate[Camera-hour aggregation]
    Infer --> Aggregate
    Providers[Independent web providers] --> External[Verified provider joins]
    Aggregate --> External
    Aggregate --> Dashboard[Streamlit dashboard]
    External --> Dashboard
    Dashboard --> Findings[Findings and coverage]
```

`src/traffic_analysis.py` validates detection exports and produces camera-hour data. `src/enrich_traffic.py` verifies snapshots and joins the retained keys. `src/traffic_insights.py` computes matched comparisons from one dataset scope. `src/traffic_visualization.py` builds chart specifications and applies filters. `traffic_dashboard.py` uses an explicit dataset selector and the shared chart and analysis functions. `tests/` covers processing, analytical, and visualization invariants. See [pipeline](DATA_PIPELINE.md) and [dictionary](DATA_DICTIONARY.md).
