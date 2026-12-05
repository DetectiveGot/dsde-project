# Decisions

## 2026-12-05

- Use the benchmarked CUDA FP16 inference settings for the full run. Keep the checksum-pinned checkpoint, 960-pixel input limit, confidence and IoU thresholds, four classes, and class-agnostic NMS. Record precision in the resumable run configuration.
- Preserve the original inventory and dashboard artifacts. For the independent full analysis, reject subsequent exact RGB repeats within each camera and retain the earliest capture. Preserve the rejected filename and reference in the reviewed inventory. Continue organizing time by filename rather than imputing camera-clock corrections from sampled overlays.
- Apply the reviewed road assignments only to the independent full artifacts. An OSM proximity candidate requires corroborating metadata before it can affect road-class findings.

## 2026-12-04

- Preserve the working full-sample artifact for the dashboard while building an independent pipeline. Keep pilot results in a distinct run and compare only corresponding image keys.
- Use the instructor's raw CSV and archive as source of truth for camera identity and capture inventory. The inherited cleaned geometry matched these coordinates, but road names still require review.
- Use the four YOLO classes for main findings. Detailed labels are sparse and their calibration run could not be verified.
- Keep Pandas and the existing dashboard stack. Use staged files and manifests for reproducibility. Revisit a database engine only if repeated queries justify it.
- Collect three genuinely independent sources with evidence. Road geometry and historical weather address known gaps; select the third provider based on relevant coverage and reproducibility.
- The official YOLO26l asset digest matched the inherited file exactly, so the independent pilot reuses those bytes with pinned provenance. Runtime rejects any mismatched checkpoint before loading.
- Use the Bank of Thailand circular as financial-calendar context. It covers the seven capture dates with no matching holidays; a holiday contrast would be unsupported.
- Road corroboration requires official location text plus an OSM name match within 90 meters. Geometry gives a review candidate where names are absent or conflicting. Weather strata are averaged within the same camera and clock hour before comparing conditions.
- Preserve the inherited artifact and independently generated pilot as explicit dashboard scopes. The pilot tests the workflow and supplies validation evidence for 40 images; an archive-wide replacement requires a separate validated full run.
