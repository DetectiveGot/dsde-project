# Analysis insights

These are audited results on inherited YOLO detections for August 25–31, 2026 (Bangkok time). The reproducible baseline file is `data/processed/traffic_analysis/camera_hour.csv.gz`. Use the four `yolo:*` columns and `summarize()` from `src/traffic_analysis.py` with equal camera-hour weighting unless stated otherwise.

| Question | Method, evidence, and sample | Use and limitation |
| --- | --- | --- |
| What dominates composition? | Pool detections over 60,147 analyzed images. Cars 77.14%, motorcycles 10.76%, trucks 8.92%, buses 3.18% of 560,062 boxes. | Provides a baseline mix for sampled views. |
| Are motorcycles more visible in the morning? | Compare 07:00–09:59 and 16:00–18:59 using 592 camera-date pairs with all six hours. 1.37 vs 0.94 motorcycle detections/image on 10,111 vs 10,573 images. | Candidate windows for reviewing motorcycle-heavy views. Matching excludes incomplete camera-days. |
| Does the weekend differ? | `matched_camera_hours()` holds 1,242 camera-and-hour pairs fixed across all seven dates. Weekdays 9.96 detections/image on 36,532 images; weekend 8.40 on 14,715 images. | Show separate summaries for this week. Only one weekend is observed. |
| Where are trucks prominent? | Among roads with at least two cameras, Sam Sen has the highest retained truck share (15.67%, 1,217 images); Mahai Sawan has 1.81 truck detections/image (1,198 images). | Useful for targeted visual review. Sam Sen's share was 18.35% before filtering, and both roads have two cameras. |

## Findings with independent external data

| Question | Method and evidence | Use and limitation |
| --- | --- | --- |
| How do wet and dry grid hours differ? | On the enriched **legacy export**, match 1,574 camera-and-clock-hour pairs with observed wet and dry dates. Average each condition within pair, then weight pairs equally. At a 0.1 mm threshold, dry hours averaged 9.47 detections/image (31,640 images, 60 distinct grid hours) and wet hours averaged 8.79 (28,369 images, 51 grid hours). | Use the periods to review visibility and detector performance. One shared ERA5 grid describes exposure, not rainfall at each camera. The difference is descriptive and cannot establish a rain effect. |
| Which road classes are represented? | OSM name-and-geometry corroboration supports 46 cameras. Primary views averaged 9.88 detections/image across 28 cameras and 16,973 images. Secondary views averaged 10.36 across 11 cameras and 6,654 images. | Identify camera samples for follow-up. The views have differing fields of view and the nearest matched segment may be adjacent to an intersection. |
| Is there a financial-holiday contrast? | The Bank of Thailand base circular covers all seven dates. It lists zero holidays in the window. | Provides calendar context only. A holiday effect is unavailable. |

Reproduce with `python -m src.traffic_insights --dataset data/processed/traffic_analysis/camera_hour_external.csv.gz`. Add `--vehicle Motorcycle` for the matched motorcycle summaries. Use `data/interim/pilot/camera_hour_external.csv.gz` to inspect the **independent pilot** separately. The pilot is sparse and cannot replace the full-week results. Sampling, camera framing and lighting, embedded timestamp discrepancies, and detector accuracy affect comparisons.
