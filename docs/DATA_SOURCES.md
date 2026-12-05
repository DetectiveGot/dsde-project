# Data sources

| Source | Acquisition and storage | Validation, purpose, and limits |
| --- | --- | --- |
| Instructor-provided BMA CCTV archive | Supplied course resource, `data/raw/cctv_images/` | 61,319 filenames across 100 camera folders reconciled with metadata and archive index. Archive acquisition parameters and redistribution license unverified. |
| Instructor-provided camera CSV | Supplied course resource, `data/raw/cctv_info.csv` | 100 unique IDs. Coordinates match the legacy cleaned camera export. Use the official CSV directly in the independent build. |
| Inherited BKK_CCTV exports | `detection_image_counts_full_yolo26l_clean.csv`, `detections_full_yolo26l_clean.csv`, `detections_full_classified.csv`, `rejected_images.csv`, `cameras_clean.csv` | Reconstructed the saved camera-hour dataset. Run-linked checkpoint provenance, quality decisions and classifier training provenance remain incomplete. |
| [Ultralytics YOLO26l weights](https://github.com/ultralytics/assets/releases/tag/v8.4.0) | Backup bytes matched the official asset digest and were copied to ignored `models/yolo26l.pt`. See `models/yolo26l.provenance.json`. | Official COCO detection asset; AGPL-3.0. The checkpoint identity is verified for the independent run. Its linkage to the legacy run remains unverified. |
| Inherited weather and GIS CSVs | Legacy notebook reads `api_bkk_visibility_lighting.csv`, `gis_bkk_escape_junctions.csv` and `gis_bkk_police_stations.csv` | No verified URLs, request parameters, acquisition times, or collector. Excluded from qualifying-source evidence. |
| CARTO Positron | [Basemap style](https://basemaps.cartocdn.com/gl/positron-gl-style/style.json), loaded for display | Presentation dependency only. |
| Generated camera-hour artifact | `data/processed/traffic_analysis/camera_hour.csv.gz`, built by `src/traffic_analysis.py` | One cell per camera, Bangkok date and hour. Baseline is derived from legacy detections. |
| Independent full-archive artifacts | `camera_hour_independent.csv.gz` and `camera_hour_independent_external.csv.gz` in the same directory | 60,331 analyzed images and 571,434 detections from the pinned GPU run. The enriched artifact includes OSM, ERA5, and the Bank of Thailand calendar, with provenance and an auditable road crosswalk. |
| [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) | `src/collect_external.py` queries the [historical endpoint](https://archive-api.open-meteo.com/v1/archive) for ERA5 near 13.76, 100.53 in Asia/Bangkok. Saved raw JSON, `hourly.csv`, and provenance. | 168 hourly records, August 25–31, 2026, with no nulls. Returned grid at 13.75, 100.50. CC BY 4.0. Shared grid exposure, not camera-level measurement. |
| [Bank of Thailand](https://www.bot.or.th/en/financial-institutions-holiday.html) | `src/collect_external.py` fetches and parses [Circular 31/2568](https://www.bot.or.th/content/dam/bot/fipcs/documents/FPG/2568/EngPDF/25680162.pdf). Saved raw PDF and validated date tables. | 19 records in the base circular and zero matching dates in the seven-day CCTV window. Financial-institution scope. Redistribution terms unverified. |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) via Overpass | The [VK Maps public instance](https://maps.mail.ru/osm/tools/overpass/api/interpreter) returned the named-road query bounded by official camera coordinates with 0.002° padding. Reproduce by passing this URL to `--overpass-url`. | 17,737 unique ways with valid geometries. Base timestamp `2026-12-04T15:57:50Z`. This is a current map snapshot, not August imagery. ODbL and OpenStreetMap contributor attribution apply. |

For independent sources record the provider, URL, script, parameters, retrieval time, time zone, units, row counts, license/attribution, saved raw response, and join coverage.

## Verified acquisition receipts

| Provider | Retrieval UTC on December 4, 2026 | Raw artifact SHA-256 |
| --- | --- | --- |
| OpenStreetMap | 16:01:31 | `b415f58f267ab3d19be6dae4f23d9139717e54e1e4ebace36589c4eea2af6a25` |
| Open-Meteo | 15:55:51 | `24a937b193b18eb99805a9650f3002e0dace1fb931ea3dd0ce9b4ca0d4f8d39d` |
| Bank of Thailand | 15:55:50 | `8f117e59bba96aa36267a4f481d751c671714620c997b65597257b37bbf3b08f` |

Each provider's `provenance.json` stores the exact timestamp, URL, request parameters, license status and result size. Share local generated artifacts outside Git as allowed by each provider. The Kumi instance returned an upstream database error, so the project uses the tested VK Maps Overpass endpoint. Recollection can produce a later OSM snapshot and a different digest.
