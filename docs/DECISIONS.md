# Decisions

## 2026-12-04

- Preserve the working full-sample artifact for the dashboard while building an independent pipeline. Keep pilot results in a distinct run and compare only corresponding image keys.
- Use the instructor's raw CSV and archive as source of truth for camera identity and capture inventory. The inherited cleaned geometry matched these coordinates, but road names still require review.
- Use the four YOLO classes for main findings. Detailed labels are sparse and their calibration run could not be verified.
- Keep Pandas and the existing dashboard stack. Use staged files and manifests for reproducibility. Revisit a database engine only if repeated queries justify it.
- Collect three genuinely independent sources with evidence. Road geometry and historical weather address known gaps; select the third provider based on relevant coverage and reproducibility.
