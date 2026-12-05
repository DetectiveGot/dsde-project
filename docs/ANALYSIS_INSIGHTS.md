# Analysis insights

## Gold relationship analysis

The full catalog aggregates weather relationships to **111 observed ERA5 grid hours**. For each camera and clock hour, the calculation subtracts that camera's mean detection rate for the clock hour across observed dates. Each grid-hour value is the mean of those camera-level differences. This accounts for unequal image counts within a camera-hour and keeps shared weather readings at their actual grid grain.

| Comparison with the normalized rate | Grid hours | Pearson | Spearman |
| --- | ---: | ---: | ---: |
| Precipitation | 111 | −0.216 | −0.242 |
| Temperature | 111 | 0.218 | 0.074 |

Gold stores the complete pairwise matrices in `correlations`. Each coefficient uses complete pairs and becomes null for constant variables. The observed hours form a single, potentially autocorrelated week. These descriptive relationships support reviewing changes in camera visibility and sampled vehicle presence. They cannot establish weather effects or traffic flow.

The confirmed-road composition covers 64 cameras. The hour-by-class heatmap uses detections per analyzed image with equal weight per observed camera-hour. Gold's matched periods reproduce the full independent findings below.

## Independent full archive

The August 25–31, 2026 analysis uses independently generated YOLO26l detections from 60,331 images across 100 cameras. The 10,580 observed camera-hours include zero-detection images. Rates weight each observed camera-date-hour equally unless stated otherwise. Use the **Enriched independent full archive** dataset in the dashboard.

| Question | Result and sample | Interpretation |
| --- | --- | --- |
| What dominates composition? | Of 571,434 detections, cars accounted for 76.89% (439,353), motorcycles 10.53% (60,149), trucks 9.29% (53,077), and buses 3.30% (18,855). The overall mean was 9.37 detections/image across observed camera-hours and 9.47 with equal image weight. | Compare sample composition with the same camera and time selection. |
| How do morning and evening differ? | In 592 camera-date pairs with all six hours observed, the 07:00–09:59 and 16:00–18:59 windows averaged 9.71 and 10.33 total detections/image over 10,217 and 10,589 images. Motorcycles showed the opposite direction at 1.35 and 0.94 detections/image. | Compare morning and evening motorcycle visibility using matched views. |
| How does this weekend differ? | Holding 1,243 camera-and-clock-hour pairs fixed across all seven dates, weekdays averaged 10.14 detections/image over 36,585 images and weekend days averaged 8.57 over 14,741 images. | This week contains one weekend. Repeated weeks would be needed to estimate a recurring pattern. |
| How do dry and wet grid hours compare? | Across 1,574 camera-and-clock-hour pairs with both conditions, dry hours averaged 9.61 detections/image over 31,772 images and 60 grid hours. Wet hours (at least 0.1 mm) averaged 8.95 over 28,421 images and 51 grid hours. | A shared ERA5 grid approximates exposure. Visibility and other conditions can affect the observed difference. |
| How do verified road classes compare? | OSM corroborated 64 cameras. Primary averaged 9.93 detections/image (38 cameras, 23,024 images), secondary 10.13 (18 cameras, 10,825 images), tertiary 9.00 (7 cameras, 4,266 images), and secondary link 7.41 (1 camera, 608 images). | These rankings summarize the sampled views, which differ in framing and visibility. |
| Where were trucks prominent? | Among named roads with at least two cameras, Sam Sen Road had the largest truck share (18.53%, 1,219 images). Mahai Sawan Road had the largest mean of 1.80 truck detections/image (1,201 images). | The two roads each represent two cameras and are candidates for checking how camera placement affects the truck mix. |
| Is there a financial-holiday contrast? | The Bank of Thailand calendar covered all seven dates and listed zero holidays in the capture window. | A holiday comparison requires observations on covered holidays. |

Reproduce the results with `python -m src.data_analysis insights --dataset data/processed/traffic_analysis/camera_hour_independent_external.csv.gz`. Add `--vehicle Motorcycle` for its matched results. For the truck rankings, use `summarize()` with `["road"]`, `["yolo:Truck"]`, and equal camera-hour weighting after limiting to roads with at least two observed cameras. The [validation notes](DATA_VALIDATION.md) describe the frozen-frame exclusions, camera-clock offsets, and model errors. Snapshot detections describe sampled views and can count the same vehicle repeatedly.

In the dashboard, **Weather** filters the analytical views and downloads by grid exposure. The **Rainy vs. dry grid hours** chart in Insights uses the same date, hour, weekday, road, camera, and vehicle selections and displays both weather conditions. Its image counts describe the matched sample. The full archive weather filter returns 28,508 rainy and 31,823 dry images before matching.

## Inherited baseline

The inherited results use `data/processed/traffic_analysis/camera_hour.csv.gz` and the matching enriched baseline file. They remain independently selectable for comparison.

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

Reproduce with `python -m src.data_analysis insights --dataset data/processed/traffic_analysis/camera_hour_external.csv.gz`. Add `--vehicle Motorcycle` for the matched motorcycle summaries. Use `data/interim/pilot/camera_hour_external.csv.gz` to inspect the **independent pilot** separately. The pilot is sparse and cannot replace the full-week results. Sampling, camera framing and lighting, embedded timestamp discrepancies, and detector accuracy affect comparisons.
