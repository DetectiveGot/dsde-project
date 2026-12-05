# Data validation

## Course refactor verification

On December 5, 2026, the production catalog and all 54 Parquet files retained their SHA-256 hashes. The before-and-after read-only comparison matched all 47 table counts, the 16,800 Gold camera-hours, 60,331 analyzed images, 571,434 detections, 2,976 zero-detection images, and 10,580 observed camera-hours. The saved composition, Pearson and Spearman matrix, weather and weekday comparisons, model status, and prepared dashboard files matched. The 1,286-file reference fingerprint also matched. Model evaluation retained **Not Evaluated** with zero reviewed images. Production inference and model scoring were not rerun.

Two isolated Windows checkouts used the same 12 captures from four cameras, the pinned model, and metadata with fixture image counts. The documented uv setup installed both environments. Both runs completed CUDA inference, collected live Overpass, Open-Meteo, and Bank of Thailand responses, and produced 141 detections and 96 Gold camera-hours. All five inference export digests, all 47 table counts, and the checked analytical results matched. Replay reused the inventory, inference, and provider records and stayed at snapshot 8. The renamed validation, camera-hour CSV, enrichment, and insights commands ran on the fixture.

All 35 tests passed. Streamlit returned HTTP 200 from its local health endpoint. AppTest matched the production dashboard's ten tabs, default controls, displayed metrics, and Rainy selection before and after the refactor. Manual browser, keyboard, and mobile checks were outside this verification.

## Medallion verification

The persistent catalog at `data/lakehouse/catalog.ducklake` was built from the validated full independent run. No full-archive inference was repeated. Its Parquet files are under `data/lakehouse/parquet/`. Bronze preserves complete source records from the saved inference exports, which were already filtered. Unfiltered model outputs were unavailable.

| Layer | Actual rows in key tables |
| --- | --- |
| Bronze | 100 `cctv_metadata`, 61,319 each in `image_inventory` and `image_results`, 60,331 `image_counts`, 571,434 `detections`, 988 `rejected_images`, 17,737 `osm_ways`, 168 `weather_hours`, 19 `holiday_entries`, 3 `external_payloads`, 9 each in `source_files` and `active_sources` |
| Silver | 100 each in `cameras` and `camera_roads`, 61,319 each in `images` and `inference_results`, 571,434 `detections`, 988 each in `rejected_records` and `duplicate_records`, 17,737 `roads`, 168 `weather`, 19 `holidays`, 15 `validation_results` |
| Gold analytics | 16,800 `camera_hour`, 4 `vehicle_composition`, 33 `road_statistics`, 24 `hourly_statistics`, 7 `daily_statistics`, 111 `weather_exposure`, 25 `correlations`, 2 each in `weather_comparison` and `weekday_comparison`, 16 `road_class_composition`, 64 `hour_vehicle` |
| Gold validation and evaluation | 382 `data_quality`, 36 `confidence_distribution`, 161 `model_sample`, 1 `model_status`, and zero rows in `model_ground_truth`, `model_metrics`, `model_confusion`, and `model_errors`. The four build and evaluation state tables across Silver and Gold each hold one fingerprint. |

- The cleaned tables passed all 15 logical key checks. Bronze-to-Silver accounted for all records across the seven classified source tables. Silver-to-Gold reconciliation matched **60,331 analyzed images** and **571,434 detections**. I also compared all 16,800 Gold rows with the previous independent CSV across 12 count and provider fields.
- The image processing success rate was **98.39%** of archived captures. The exact-pixel duplicate rate was **1.61%** of the archive. Inference errors were **0**. **2,976** analyzed images (**4.93%**) had zero detections. The observed camera-hour coverage was **10,580 / 10,580** for weather and calendar and **6,792 / 10,580** for corroborated road classes.
- The full catalog recorded namespace creation in snapshots **1–3**, Bronze ingestion in **4**, and the first Silver, Gold analytics, evaluation, and quality commits in **5–8**. Snapshots **9–12** record the refined Silver checks and downstream rebuilds. The actual Bronze source ledger returned nine rows at snapshot 4. A controlled test appended a revised metadata source and verified that the earlier snapshot retained its original three rows.
- A fresh Windows environment with only the three required inputs for **200 captures across all 100 cameras** completed CUDA inference, live collection, and all DuckLake stages. It generated **907 detections**. Replaying the same command reused inference, all three verified provider responses, and all DuckLake stages, leaving the latest snapshot at **8**. Automated tests covered raw duplicates, coercion failures, orphan records, null weather, cardinality, time travel, rollback-safe stages, COCO metrics, and all ten dashboard tabs.

The data quality census reports missing values for stored columns. Bronze's untyped record payloads retain fields as JSON and are counted at the record level. Silver reports nulls for typed analytical columns. The quality metrics table counts its own rows without recursively profiling its own metadata fields.

### Model evaluation

The real evaluation sample contains **161 images across all 100 cameras**. The selection includes a deterministic draw per camera and supplements it across lighting bands, time windows, and predicted vehicle strata, including zero detections. This supports inspection across conditions. It is a coverage sample rather than a random estimate of archive-wide accuracy.

Download a fresh COCO template from the dashboard or use the CLI below. Keep each image's archive-relative path, pixel dimensions, and SHA-256. Annotate the full image without copying detector boxes. Use `[x, y, width, height]` boxes and the four template category IDs. Set `"reviewed": true` after checking every in-scope vehicle. Reviewed empty scenes are valid. Supply `info.annotation_source` as `manual_full_frame` and record the review procedure and training or tuning exclusions in `info.review_notes`. Duplicate boxes, invalid geometry, crowd annotations, and mismatched image identities are rejected. Gold records each reviewed image and annotation file digest.

```powershell
New-Item -ItemType Directory -Force -Path data/annotations
uv run --no-project python -m src.model_evaluation --export-template data/annotations/cctv-ground-truth-template.json
uv run --no-project python -m src.model_evaluation --annotations data/annotations/ground_truth.json
```

Precision, recall, and F1 use one-to-one, class-aware IoU matching at 0.50 and confidence at least 0.15. COCO AP uses its standard score-ranked evaluation at IoU 0.50 and 0.50–0.95 with the 100-detection limit. Classes without ground truth have undefined AP. The confusion matrix matches boxes by overlap across classes and includes a background category for unmatched boxes. False-positive and false-negative rows link back to sample images. Because the input detections were saved after filtering, these measurements describe that saved detector output and cannot recover predictions below its original cutoff. [COCO evaluation implementation](https://github.com/ppwwyyxx/cocoapi)

The real sample has **zero reviewed images**, so the persisted status is **Not Evaluated**. The [reference audit](BKK_CCTV_REFERENCE_AUDIT.md) traced the inherited crop boxes to model predictions. The two completed crop-label batches supply type and color labels for selected predictions. Synthetic tests verify AP, matching, provenance checks, and empty-frame coverage in isolated test catalogs.

## Clean runner verification

On December 5, 2026, the exact four README commands worked in an isolated Windows checkout with 200 official captures across all 100 cameras, fixture metadata with adjusted image counts, and the pinned model. The environment used Python 3.12.16, PyTorch `2.9.1+cu128`, and Streamlit 1.68.0. The runner used live responses from all three providers, validated 907 detections and 40 zero-detection images, and published both independent datasets with 16,800 camera-hour rows. Replay reused inference and provider receipts and reproduced both dashboard dataset hashes.

The 30-test suite passed, including batch rollback, inventory checkpoint reuse, and provider recovery. Streamlit's health endpoint returned HTTP 200 and AppTest rendered both datasets, defaulting to the enriched independent one. Dependency resolution also passed for Apple Silicon macOS and x86-64 Linux. Runtime verification used Windows.

The separate clean full-archive run also completed on December 5. Restarting after an interruption restored 1,554 checkpointed captures. The final run reconciled all 61,319 files, excluded 988 repeat frames, and validated 571,434 detections from 60,331 analyzed images. It collected all three provider responses live and generated 16,800 camera-hour rows. Weather and calendar matched all 10,580 observed rows, and 64 cameras had corroborated road metadata. Both published dashboard CSVs matched the original full-run SHA-256 digests. The main workspace opened these files through Streamlit and returned HTTP 200. AppTest verified the 60,331-image and 571,434-detection totals on the default enriched scope.


- The first independent inventory decoded all 61,319 files and reconciled all 100 metadata counts. The reviewed inventory added decoded-pixel checks and identified 988 repeated captures across the 100 cameras. It retained 60,331 files, including nine below grayscale mean luminance 35. Exact equality does not detect near-identical re-encodes, slowly updating cameras, or blurred images.

- Raw image filenames, camera IDs, and sizes matched the available archive index. The audit decoded 100 processed images, 30 logged rejects, and 30 other unprocessed images as a spot-check. Every sampled image decoded. This does not establish the quality of all images.
- The baseline reconciles 61,319 filenames with 60,147 analyzed images, 504 `tiny_file` rejects, and 668 unclassified omissions. It retains 2,943 analyzed images that have zero clean boxes. The saved and in-memory builds matched all 16,800 camera-hour rows.
- [Model registry](DATA_SOURCES.md) records the inherited checkpoint hash. The saved run settings were YOLO26l, 960 pixels, confidence 0.15, IoU 0.45, batch 16, class-agnostic NMS, and end-to-end inference disabled. Run linkage and independent accuracy remain unverified.
- Legacy filtering removed 11,305 of 571,367 boxes. Its class effect was uneven: approximately 5.67% of trucks, 5.55% of buses, 1.65% of cars, and 0.005% of motorcycles. Validate any proposed replacement on a varied labeled sample.
- The detailed export matches 10,915 boxes and supplies 10,342 non-Unknown labels. It differs from the notebook output and declared confidence cutoff. Use it for exploration only.
- Fifty-eight cameras are assigned to 28 named roads based on location text. Verify ambiguous road associations before expanding them.
- Keep observed zero, missing capture, invalid decode, quality exclusion, and inference error distinct. Record duplicate rules, joins, and unmatched counts. Snapshot comparisons remain sensitive to sampling, lighting, framing, and detector accuracy.

## Independent inference pilot

- The official release hash matched the inherited file before Ultralytics loaded the model. CPU pilot settings were PyTorch `2.9.1+cpu`, Ultralytics `8.4.216`, confidence 0.15, IoU 0.45, 960 pixels, batch 4, and four CPU threads. Inference used the external NMS path.
- Independently analyzed 40 frames from seven cameras (36 evenly sampled frames plus four low-light frames). All succeeded in 313.79 seconds. There were 387 boxes (318 car, 31 truck, 21 bus, 17 motorcycle) and six valid zeros.
- The [visual anchors](pilot_visual_anchors.csv) identify nine clear targets across six reviewed frames. Eight had a box covering the anchor with the expected coarse class. A distant motorcycle at camera 206 had no covering box. This is a targeted spot-check without exhaustive human annotation. It does not estimate precision or mAP.
- The paired count comparison matched 37 pilot images to the inherited manifest by camera, timestamp, and filename. There were 336 independent versus 314 legacy boxes, 30 identical image counts, and a mean absolute difference of 0.595 detections per image. The older output includes additional filtering rules.
- Running the same pilot command again returned the same output checksums in 0.07 seconds of processing, without another inference pass.
- A manually reviewed camera 150 frame named August 27 at 18:16:04 displays an embedded August 26 time on screen. Filename timestamps organize archive captures and can differ from embedded camera time. Temporal claims need this caveat. The full archive has not been checked for overlay-clock discrepancies.

## GPU benchmark and quality review

- The RTX 4060 Laptop GPU had 8,188 MiB of VRAM and driver 616.56. PyTorch `2.9.1+cu128` and Ultralytics `8.4.216` ran the pinned YOLO26l model with the pilot's 960-pixel size and thresholds. GPU FP32 with batch 8 processed the same 40 frames in 25.49 seconds and returned 388 boxes. GPU FP16 with batch 8 took 5.54 seconds and returned 387 boxes. Each found six zero-detection images and matched eight of nine visual anchors. FP16 matched the CPU pilot's class totals and paired count comparison.
- A separate FP16 sample of 300 evenly spaced frames across all 100 cameras took 13.83 seconds and produced 2,093 boxes plus 41 zero-detection images. All completed successfully. At 21.7 images/s, 61,319 nominal captures would take about 47 minutes at this benchmark rate. The measured interval includes in-process model setup, I/O and checkpointing. CSV export follows the measured interval. The small FP32 trial had a longer CUDA startup interval, so the two pilot timings include different startup costs.
- A second visual spot-check reviewed 11 images from 11 cameras, selected across daytime, evening, dense scenes, and zero results during the full run. Camera 1039's August 28 09:45 image included a box truck labeled car. At camera 1028 on August 29 at 20:15 the detector returned zero despite approaching headlights. The two early-morning zero examples at cameras 1060 and 1063 showed substantially clearer, sparsely occupied views. Glare, occlusion, and class confusion remain present. A zero records the model result. This targeted check provides examples without measuring archive-wide precision or recall.
- Nine additional views selected for bus, truck, and motorcycle predictions included a yellow-green taxi labeled truck at camera 177 on August 25 at 06:56, an unboxed curbside bus at camera 186 on August 25 at 11:00, and a correctly boxed delivery truck at camera 230 on August 27 at 13:05. All 20 spot-check images came from different cameras.

## Reviewed timestamps and road assignments

- In camera 150, 100 decoded-identical files span filename times August 26 at 19:41:04 through August 28 at 06:11:03. The pixels show August 26 at 19:41:12. The first capture is retained and the 99 later copies are excluded. A separate camera 150 group contained 26 identical files late on August 31. The reviewed inventory records each exclusion and links to the retained path.
- Spot checks also saw unfrozen sub-minute and multi-minute offsets. Camera 1070's August 26 filename time 16:51:09 has overlay 16:51:08. Camera 112's August 27 filename time 20:35:39 has overlay 20:36:35. Camera 1076's August 30 filename time 16:11:12 has overlay 16:16:47. The analysis retains filename timestamps as the consistent archive reference. Repeated-pixel exclusion fixes known stale repeats. Remaining clock offsets may affect hour assignments near boundaries.
- The review compared all 54 previously uncorroborated cameras against Thai and English camera locations, view descriptions where informative, and nearby named OSM geometry. [Reviewed roads](reviewed_roads.csv) records 18 supported assignments and their evidence. Camera 1039 has conflicting location evidence and retains its uncorroborated label. Camera 1103's plausible Ratchadaphisek segment is 78.84 m away while its closest named road is Ratchaphruek. Camera 1188's location naming conflicts and the named Phutthamonthon Sai 2 segment was absent within the search radius. These cases remain outside corroborated road-class findings.

## Independent full export

- The full run processed 60,331 images in 1,924.29 seconds before CSV export. It checkpointed 61,319 terminal statuses, including 988 rejections and zero inference errors. The validator checked the manifest hash, each capture key and state, metadata equality, all five output digests, box bounds and confidence, per-image class reconciliation, and 2,976 analyzed images with zero detections. All nine low-light images were analyzed.
- Seven of the eight eligible visual anchors matched. Camera 206's distant motorcycle was missed again. The ninth anchor appeared on a frozen repeat excluded from the full dataset.
- The filename, timestamp, and camera match paired all 60,147 analyzed legacy images with the independent run. On those frames the independent run produced 571,029 boxes and the legacy export produced 560,062. Exactly 49,543 frame counts matched. The mean absolute difference was 0.227 boxes per matched frame. This checks agreement with a differently cleaned inherited export rather than measuring accuracy against manual annotations.
- Completed-checkpoint replay retained all 61,319 statuses and regenerated all five CSVs with identical SHA-256 digests. The inherited baseline and its enriched copy also retained their original digests.
- The 16,800 camera-hour cells reconcile each hour's archive count to analyzed images plus known rejects. All 10,580 observed cells joined to ERA5 and the Bank of Thailand calendar. Road corroboration covered 64 cameras and 6,792 observed cells. Thirty-five cameras remained unspecified and one named camera remained without OSM corroboration.
- Twenty-five automated tests passed. Streamlit AppTest covered six saved scopes, combined road, camera, date, hour, and vehicle filters, and an empty period. The localhost health endpoint returned HTTP 200. Visual browser rendering and keyboard access remain unverified because the preview host was unavailable.

## External joins

The enriched baseline retains all 16,800 unique camera-hour rows and original counts. Weather and the financial-institution calendar match all 10,578 observed cells. OSM corroborates 46 camera labels and covers 4,909 observed cells. Twelve metadata labels lack corroboration and 42 cameras still require road review. A nearest geometry is shown as a review candidate only. The enriched independent pilot has 40 weather and calendar matches and 12 corroborated road cells.
