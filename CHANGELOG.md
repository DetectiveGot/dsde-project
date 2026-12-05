# Changelog

## Unreleased

- Added a locked uv project setup with Windows x64 CUDA wheels and standard PyTorch sources on other platforms.

- Organized the source into the six course topics and grouped pipeline stage commands under the corresponding modules.

- Audited the read-only BKK_CCTV reference, verified its crop label provenance, and added hash-bound full-frame review and coverage reporting to model evaluation.
- Added a persistent PyDuckLake Bronze, Silver, and Gold catalog, including source revisions, SQL data-quality checks, model sample and COCO evaluation support, and grid-hour relationship metrics.
- Made Gold the dashboard default and added the Lakehouse Explorer, Data Quality, Model Evaluation, and Relationships tabs.
- Added a resumable root pipeline runner and a complete uv requirements file for building both independent dashboard datasets from course inputs.
- Added Rainy and Dry filtering for enriched datasets and a matched weather comparison chart with image and camera-hour counts.
- Established shared agent instructions, provenance, validation, architecture, and submission documentation.
- Added official camera intake and a decode- and checksum-validated Bangkok-local image inventory.
- Added reproducible OpenStreetMap, Open-Meteo, and Bank of Thailand collectors with raw-response provenance and schema checks.
- Added checksum-pinned, resumable YOLO26l inference and a separate independent camera-hour build.
- Joined verified weather and calendar data, corroborated road classifications with OSM geometry, and added matched descriptive result generation.
- Added explicit baseline and pilot selection, filter-aware Insights, a proportional-symbol size legend, and a dashboard smoke test.
- Made camera-hour gzip exports independent of temporary filenames and documented clean-clone handoff and submission checks.
- Added CUDA FP16 full-run settings and checkpoint progress, decoded-pixel repeat checks, full-export validation, and independently reviewed road assignments.
- Added separate full-archive datasets to the dashboard selector alongside the inherited and pilot scopes.

## Existing baseline

- Built a camera-hour analysis dataset from validated legacy exports and official image coverage.
- Added the Streamlit dashboard, normalized comparisons, proportional camera markers, and exportable vehicle breakdowns.
- Added regression tests for aggregation, filtering, missing observations, colors, and map encodings.
