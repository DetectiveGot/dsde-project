# BKK_CCTV reference audit

Examined the copy at the repository root on December 5, 2026. It contains 1,286 files. The reference was read in place. The independent DuckLake remains the production source for the Bangkok snapshot analysis.

## What the copy contains

| Path under `BKK_CCTV/` | Evidence |
| --- | --- |
| `yolo26l.pt` | 53,211,173 bytes. SHA-256 `9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26` matches the current checkpoint and the pinned Ultralytics COCO release in [the model registry](../models/yolo26l.provenance.json). The reference has no dataset-specific detector training record. |
| `src/02b_quality_flags.py`, `src/03_detect_vehicles.py`, `src/03_preview_tune.py`, `src/03b_filter_detections.py` | Image quality heuristics, YOLO inference, settings preview, and post-inference filtering. The imported `config` and `vehicle_detector` modules are absent. This copy contains no Jupyter notebooks, training scripts, YOLO annotation files or dataset YAML, detector split manifests, or detector evaluation runs. |
| `data/processed/detections_by_camera_full_yolo26l/_config.json` | Recorded inference settings include 960 px, confidence 0.15, IoU 0.45, class-agnostic NMS, batch 16, and end-to-end mode disabled. This file gives the historical settings and original weight path. It supplies no hash tying the historical detections to a specific run. |
| `data/processed/` and `processed/` | Raw, flagged, and cleaned predictions, per-image and per-camera counts, rejection and quality summaries, and partial feature checkpoints. Full-run filtering kept 560,062 of 571,367 boxes, flagged 11,205 as static, and flagged 100 as oversized. |
| `labeling/` | Four crop lists, 998 JPEG crops, 36 contact sheets, a 1,988 × 1,152 embedding array, and a serialized classifier. Static inspection of `vehicle_clf.joblib` identified scikit-learn pipeline, scaler, and logistic regression identifiers. The joblib artifact was not loaded. The feature generation, embedding-to-crop ordering, fitted label mapping, and split procedure could not be reconstructed from the supplied files. |
| `data/processed/detections_full_classified.csv` | 10,915 model predictions for detailed type and color. 10,342 rows have a non-Unknown final type. This is a prediction export. |
| `data/external_tracking/` | Historical visibility and road-junction exports with separate objectives. They were not imported into the current warehouse. |

## Annotation provenance and split checks

| File under `BKK_CCTV/labeling/` | Rows | Contents |
| --- | ---: | --- |
| `labels_done_b2.csv` | 200 | Training crop labels with populated `true_type` and `true_color`. |
| `labels_done_b4.csv` | 200 | Training crop labels with populated `true_type` and `true_color`. |
| `labels_todo_b5.csv` | 200 | Training crop candidates with both human-label fields blank. |
| `labels_todo_test_fixed.csv` | 1,000 | Test crop candidates from 989 captures with both human-label fields blank. |

The completed batches provide apparent manual ground truth for detailed **crop attributes**. The folder lacks annotator records and an independently verifiable labeled classifier test set. A few completed color labels explicitly say `Unknown`. Detailed type labels include Sedan, SUV / PPV, Taxi, Van / Minibus, Pickup Truck, Box / Delivery Truck, Heavy Truck / Lorry, City Bus, Motorcycle, and Tuk-Tuk. The detailed taxonomy differs from the detector's four COCO classes. In particular, Pickup Truck, Van / Minibus, and Tuk-Tuk do not have a single reliable coarse mapping in these files.

All 1,587 distinct archive paths resolved to unique current Silver image records, and every listed box fit the recorded dimensions. All 1,600 crop rows matched the coordinates of a same-class prediction in the inherited raw and cleaned YOLO exports after truncating each coordinate to an integer. The test list did not overlap the available training lists by exact image path, file SHA-256, or decoded-pixel SHA-256. It shared 83 cameras with those lists, and its labels are missing. The surviving lists therefore cannot substantiate the plots' unseen-camera claim. The missing original split could differ from these lists.

No file supplies exhaustive manual full-frame bounding boxes, including reviewed empty frames. The crop lists cannot measure misses, localization accuracy, or detector mAP. The completed crop lists can help develop or inspect a crop classifier. They cannot independently score a model trained on those rows without a separate labeled evaluation set.

## Historical metrics and safe reuse

`labeling/learning_curve.png` plots crop classifier macro-F1 on an asserted fixed test set. At 1,000 training crops it shows roughly **0.73 for type** and **0.68 for color**, read visually. `labeling/confusion_matrices.png` shows row-normalized type and color matrices. Neither plot supplies the labeled test rows, prediction rows, or raw confusion counts needed to reproduce the scores. No supported precision, recall, F1, mAP, or confusion matrix for the detector was found.

The checkpoint bytes duplicate the verified current model. The historical predicted boxes, flags, and quality plots can serve as diagnostic references. The original image quality script flags near-freeze, darkness, and low visibility, with relative sharpness and contrast baselines by camera and period. Its detector filtering can also remove real vehicles occupying the same part of successive frames. The current independent pipeline excludes exact capture repeats, retains valid low-light captures, and filters box coordinates and confidence without applying those static-location or oversized heuristics. Any change to these rules needs an exhaustive labeled sample to compare error rates.

Bronze retains the checksum-linked independent inputs and source records. Silver links typed image, inference, and box records and accounts for duplicates and rejections. Gold produces camera-hour analytics and keeps model review distinct from data quality. The review workflow now requires full-frame provenance and an image checksum matching Silver. It records reviewed frames, including those with zero annotated vehicles, and reports review coverage in the Data Quality tab. These checks bind the submission to the saved evaluation inputs. Review notes still need to document how independence from model training and tuning was established.

## Generated local results

- `data/annotations/cctv-ground-truth-template.json` contains 161 official image paths with dimensions and hashes. Every image is unreviewed and the annotations list is empty.
- `data/lakehouse/catalog.ducklake` at snapshot 14 contains `gold.model_status` (**Not Evaluated**), an empty `gold.model_reviews` ledger, and empty metrics and confusion tables. `gold.data_quality` contains 389 rows, including 0 of 161 reviewed captures.
- The 571,434 independent Silver detections and 16,800 Gold camera-hour rows retained their original active Parquet file hashes. No inference was rerun.
- All 35 tests passed. Streamlit AppTest against the full catalog rendered all ten tabs and confirmed the updated Model Evaluation message.
- Before and after the audit, the reference contained 1,286 files and 1,461,862,992 bytes. The SHA-256 of the ordered relative paths and file digests matched both times: `e548c6eaf591dac3b52824aa42065d46803ccc0be999b64c56350f9fb6f3b413`. The root reference folder is ignored by Git.
