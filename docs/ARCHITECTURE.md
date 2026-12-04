# Architecture

```mermaid
flowchart LR
    Official[Official metadata and raw images] --> Intake[Official intake and manifest]
    Intake --> Infer[Planned independent YOLO run]
    Legacy[Validated legacy exports] --> Aggregate[Camera-hour aggregation]
    Infer --> Aggregate
    Providers[Independent web providers] --> External[Planned external validation and joins]
    Aggregate --> External
    Aggregate --> Dashboard[Streamlit dashboard]
    External --> Dashboard
    Dashboard --> Findings[Findings and coverage]
```

`src/traffic_analysis.py` validates detection exports and produces camera-hour data. `src/traffic_visualization.py` builds chart specifications and applies filters. `traffic_dashboard.py` reads the prepared artifact and calls the chart and statistics functions. `tests/` covers analytical and visualization invariants. The existing stack uses Pandas, Streamlit, Altair, PyDeck, and tzdata. See [pipeline](DATA_PIPELINE.md) and [dictionary](DATA_DICTIONARY.md).
