# Data sources

| Source | Acquisition and storage | Validation, purpose, and limits |
| --- | --- | --- |
| Instructor-provided BMA CCTV archive | Supplied course resource, `data/raw/cctv_images/` | 61,319 filenames across 100 camera folders reconciled with metadata and archive index. Archive acquisition parameters and redistribution license unverified. |
| Instructor-provided camera CSV | Supplied course resource, `data/raw/cctv_info.csv` | 100 unique IDs. Coordinates match the legacy cleaned camera export. Use the official CSV directly in the independent build. |
| Inherited BKK_CCTV exports | `detection_image_counts_full_yolo26l_clean.csv`, `detections_full_yolo26l_clean.csv`, `detections_full_classified.csv`, `rejected_images.csv`, `cameras_clean.csv` | Reconstructed the saved camera-hour dataset. Run-linked checkpoint provenance, quality decisions and classifier training provenance remain incomplete. |
| Inherited weights | Backup `yolo26l.pt`; SHA-256 `9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26` | Metadata identifies Ultralytics YOLO26l. Exact upstream release match and run linkage pending. |
| Inherited weather and GIS CSVs | Legacy notebook reads `api_bkk_visibility_lighting.csv`, `gis_bkk_escape_junctions.csv` and `gis_bkk_police_stations.csv` | No verified URLs, request parameters, acquisition times, or collector. Excluded from qualifying-source evidence. |
| CARTO Positron | [Basemap style](https://basemaps.cartocdn.com/gl/positron-gl-style/style.json), loaded for display | Presentation dependency only. |
| Generated camera-hour artifact | `data/processed/traffic_analysis/camera_hour.csv.gz`, built by `src/traffic_analysis.py` | One cell per camera, Bangkok date and hour. Baseline is derived from legacy detections. |

For independent sources record the provider, URL, script, parameters, retrieval time, time zone, units, row counts, license/attribution, saved raw response, and join coverage.
