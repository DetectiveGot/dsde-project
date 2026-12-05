# Data dictionary

## DuckLake relational schema

Names below are qualified as `cctv.<layer>.<table>`. DuckLake tables are stored as Parquet. SQL checks enforce logical keys and cardinalities before publishing derived tables.

| Namespace and tables | Grain and relationships |
| --- | --- |
| Bronze `source_files`, `active_sources` | Source revision keyed by `source_name, source_sha256`. The ledger stores the logical filename, ingestion timestamp, kind, and receipt. The active map has one SHA-256 per source name. |
| Bronze `cctv_metadata`, `image_inventory`, `image_results`, `image_counts`, `detections`, `rejected_images`, `osm_ways`, `weather_hours`, `holiday_entries` | Each table has one untyped JSON record per `source_sha256, source_row`, linked to its source ledger entry. Row numbers are one-based data records. The detection table contains the supplied filtered exports. |
| Bronze `external_payloads` | Exact original response bytes for each provider and source digest. The Bank of Thailand PDF is retained with the extracted holiday records. |
| Silver `cameras`, `images` | `cameras.camera_id` is unique. `images.path` is an archive-relative primary key with a foreign key to the camera and an optional `duplicate_of` self-reference. The validated inventory retains rejected captures with their reason. Offset-qualified instants are exposed as Bangkok date and clock hour. |
| Silver `inference_results`, `detections` | One inference result per image path. Each detection uses its unique active source row and references an analyzed image by path. Camera ID, capture time, supported class, confidence, and box bounds are checked. Missing results appear as unmatched paths. Valid zeros are analyzed rows without boxes. |
| Silver `roads`, `camera_roads` | Unique OSM way IDs, validated geometry, and one crosswalk row per camera. Only corroborated matches have a verified road class and associated way ID. |
| Silver `weather`, `holidays` | Weather has one row per Bangkok date and hour, with nullable temperature, precipitation, and cloud cover. Holidays have one row per date in the 2026 Bank of Thailand circular. |
| Silver `rejected_records`, `duplicate_records`, `validation_results` | Source row IDs and reasons identify invalid fields, broken links, and duplicates. Duplicate inventory rows link to retained paths. Validation stores violation counts for cleaned key constraints. |
| Gold `camera_hour` | One row per `camera_id, date, hour`. Camera, road, weather, and calendar joins preserve the grid. Separate counts identify archive files, analyzed images, valid zeros, rejects, inference errors, and missing inference. Four YOLO class counts sum to `vehicles`. |
| Gold `vehicle_composition`, `road_statistics`, `hourly_statistics`, `daily_statistics` | Aggregate class shares and detection rates with image and camera-hour counts. Rates exclude unobserved cells and include valid zeros. |
| Gold `weather_exposure`, `correlations` | One exposure row per observed Bangkok grid hour shared across cameras. Pairwise correlations store Pearson and Spearman coefficients with complete grid-hour counts. |
| Gold `weather_comparison`, `weekday_comparison`, `road_class_composition`, `hour_vehicle` | Matched period rates with sample sizes, confirmed road-class vehicle shares, and clock-hour rates by class. |
| Gold `data_quality`, `confidence_distribution` | Count, missingness, rejection, duplicate, constraint, coverage, rate, and reconciliation metrics. Confidence histograms are binned by YOLO class. |
| Gold `model_sample`, `model_status`, `model_ground_truth`, `model_metrics`, `model_confusion`, `model_errors` | Stratified image paths linked to Silver, evaluation status, reviewed boxes, per-class and overall metrics, confusion counts, and FP/FN rows. Metric tables are empty before ground truth is reviewed. |
| Gold `model_reviews` | One row per manually reviewed archive path with the image and annotation file SHA-256 and the labeled box count, including reviewed empty frames. |
| Silver and Gold `build_state`, Gold `evaluation_state`, `quality_state` | Fingerprints for stage inputs and build revisions that permit no-op replays. |

## Source and compatibility files

| Dataset | Key | Fields and conventions |
| --- | --- | --- |
| Official camera CSV | `camera_id` string | `location`, `location_detail` and English equivalents; `latitude`, `longitude` WGS84 degrees; `image_count` declared image count. `ip_address` is unused by analysis. |
| Independent manifest | `path` relative to the archive root | `camera_id`, Bangkok-local `timestamp`, decode/quality state, nullable pixel dimensions and 0–255 mean luminance, byte size, raw `sha256`, normalized RGB `decoded_sha256`, rejection reason, and canonical path for duplicates. `duplicate_pixels` marks later byte-distinct files with exactly the same decoded pixels and dimensions from the same camera. |
| Independent inference output | `path` and, for boxes, implicit per-image box order | `image_results.csv` has `analyzed`, `rejected`, or `inference_error` status; counts are blank for non-analyzed captures. `image_counts.csv` contains successfully analyzed captures and retains zeros. `detections.csv` contains coarse class, confidence and pixel coordinates. `run.json` declares scope and checksums. |
| Legacy image counts | `camera_id`, `timestamp`, `path` | `timestamp` ISO 8601 with offset. `n_vehicles` and `n_vehicles_clean` are nonnegative counts. Zero is a processed observation. |
| Legacy boxes and labels | Image key plus `class_name`, `conf`, `x1`, `y1`, `x2`, `y2` | Confidence is a fraction; box coordinates are pixels. `type_final` is a nullable detailed label; missing or `Unknown` preserves the coarse class. |
| Legacy rejects | `camera_id`, `path` | `reject_reason` is the logged decision. `tiny_file` is a size rule. |
| Camera-hour dataset | `camera_id`, `date`, `hour` | Bangkok date (`2026-08-25`) and hour (`6` = 06:00–06:59). Counts include `images`, `vehicles`, `zero_vehicle_images`, `yolo:*`, `detail:*`, `classifier_rows`, `accepted_labels`, `rejected_images`, and nullable `raw_images`. The remaining columns describe camera and road metadata. |
| Open-Meteo hourly | `date`, `hour` in Asia/Bangkok | `temperature_2m` °C, `precipitation` mm, `cloud_cover` percent, source timestamp string. Null readings remain unavailable. |
| Financial holiday coverage | `date` ISO date string | `financial_holiday` Boolean for dates covered by the Bank of Thailand circular. The separate holiday table has `entry`, `date`, and `name`. |
| Road crosswalk | `camera_id` string | `official_road_label`, optional `reviewed_road_label`, `road_match_status`, `road_confidence`, nullable OSM way, name, geometry distance (meters), and `road_class`. The nearest candidate is for review. `name_and_geometry` requires an explicit official or manually reviewed label matching nearby geometry within 90 m. |
| Enriched camera-hour data | `camera_id`, `date`, `hour` | All original metrics plus one `dataset_version`, provider readings and road status. Unmatched weather/calendar values and uncorroborated road classes are null. |

Example convention: a cell with `images=1`, `vehicles=0` has a rate of zero. `images=0`, `vehicles=0` has an unavailable rate. `Road unspecified` is an unverified road name. Vehicle-family shares use all detections in the selected scope; a zero denominator yields a blank share.
