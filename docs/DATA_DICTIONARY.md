# Data dictionary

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
