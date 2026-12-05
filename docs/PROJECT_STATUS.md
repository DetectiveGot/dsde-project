# Project status

| Requirement | Status | Evidence and next work |
| --- | --- | --- |
| Web collection | Completed | Validated 17,737 OSM named ways, 168 Open-Meteo hourly records, and 19 Bank of Thailand calendar entries. Provenance is in `data/external/`. |
| Data Engineering | Completed | The persistent Bronze, Silver, and Gold DuckLake was built from the verified independent run. It accounts for 61,319 archive files, 60,331 analyzed images, 988 pixel-identical repeats, and 571,434 retained detections. Current verification is snapshot 14. |
| Data Science | Completed | The independent build has 16,800 camera-hour rows, of which 10,580 are observed. All observed rows matched weather and calendar data. OSM corroborated 64 cameras and 6,792 observed rows. Enrichment preserved every input camera-hour row and count. |
| BI Dashboard | Completed | Gold is the default analytical source. Ten tabs retain the existing filters and charts and add the Lakehouse Explorer, Data Quality, Model Evaluation, and Relationships views. |
| Model evaluation | Not Evaluated | Gold has 161 samples across 100 cameras and zero reviewed full frames. The [reference audit](BKK_CCTV_REFERENCE_AUDIT.md) found 400 labeled training crops and verified that their coordinates came from detector predictions. A SHA-256-bound template is available at `data/annotations/cctv-ground-truth-template.json`. |
| Insights | Completed | The independent results reproduce composition, matched morning and evening, weekday and weekend, wet and dry, and road findings. See [analysis insights](ANALYSIS_INSIGHTS.md). |
| Submission package | Pending verification | Verify the PDF slides, video, Drive permissions, myCourseVille submission, and Discord post. See [requirements](PROJECT_REQUIREMENTS.md). |

The independently generated CSVs remain available as alternate scopes. A clean Windows environment with 200 captures from 100 cameras built the complete DuckLake using live provider collection. Replay produced no additional snapshot. The latest local suite passed 35 tests, and Streamlit AppTest rendered all ten tabs against the full catalog. Browser and keyboard interaction did not receive a manual check. [Pipeline guide](DATA_PIPELINE.md) · [Validation results](DATA_VALIDATION.md#medallion-verification)

The source now follows the six course topics. The production catalog is still at snapshot 14. Before and after the refactor, its checksum, all 54 Parquet checksums, prepared files, 47 table counts, and sampled analytical results matched. The 12-image refactor fixture completed all pipeline stages on Windows with CUDA and live collection from all three providers. [Source map](ARCHITECTURE.md#course-source-map) · [Refactor verification](DATA_VALIDATION.md#course-refactor-verification)

The project now provides `pyproject.toml` and `uv.lock` for teammates. A fresh locked Windows environment loaded the pinned CUDA wheels and rebuilt a separate DuckLake from the verified 12-image fixture. Locked dependency selection also passed dry runs for Linux x64 and Apple Silicon. [Setup instructions](../README.md#run-locally)
