# Analysis insights

These are audited results on inherited YOLO detections for August 25–31, 2026 (Bangkok time). The reproducible baseline file is `data/processed/traffic_analysis/camera_hour.csv.gz`. Use the four `yolo:*` columns and `summarize()` from `src/traffic_analysis.py` with equal camera-hour weighting unless stated otherwise.

| Question | Method, evidence, and sample | Use and limitation |
| --- | --- | --- |
| What dominates composition? | Pool detections over 60,147 analyzed images. Cars 77.14%, motorcycles 10.76%, trucks 8.92%, buses 3.18% of 560,062 boxes. | Provides a baseline mix for sampled views. |
| Are motorcycles more visible in the morning? | Compare 07:00–09:59 and 16:00–18:59 using 592 camera-date pairs with all six hours. 1.37 vs 0.94 motorcycle detections/image on 10,111 vs 10,573 images. | Candidate windows for reviewing motorcycle-heavy views. Matching excludes incomplete camera-days. |
| Does the weekend differ? | `matched_camera_hours()` holds 1,242 camera-and-hour pairs fixed across all seven dates. Weekdays 9.96 detections/image on 36,532 images; weekend 8.40 on 14,715 images. | Show separate summaries for this week. Only one weekend is observed. |
| Where are trucks prominent? | Among roads with at least two cameras, Sam Sen has the highest retained truck share (15.67%, 1,217 images); Mahai Sawan has 1.81 truck detections/image (1,198 images). | Useful for targeted visual review. Sam Sen's share was 18.35% before filtering, and both roads have two cameras. |

Sampling, camera framing and lighting, and detector accuracy affect every comparison. The figures describe visible detections in snapshots. A weather association has yet to be evaluated.
