# Project status

| Requirement | Status | Evidence and next work |
| --- | --- | --- |
| Web collection | Completed | Validated 17,737 OSM named ways, 168 Open-Meteo hourly records, and 19 Bank of Thailand calendar entries. Provenance is in `data/external/`. |
| Data Engineering | Completed | The persistent Bronze, Silver, and Gold DuckLake was built from the verified independent run. It accounts for 61,319 archive files, 60,331 analyzed images, 988 pixel-identical repeats, and 571,434 retained detections. Current verification is snapshot 12. |
| Data Science | Completed | The independent build has 16,800 camera-hour rows, of which 10,580 are observed. All observed rows matched weather and calendar data. OSM corroborated 64 cameras and 6,792 observed rows. Enrichment preserved every input camera-hour row and count. |
| BI Dashboard | Completed | Gold is the default analytical source. Ten tabs retain the existing filters and charts and add the Lakehouse Explorer, Data Quality, Model Evaluation, and Relationships views. |
| Model evaluation | Not Evaluated | Gold has 161 samples across 100 cameras and an annotation template. There are zero reviewed ground-truth images. Automated tests verify the evaluation logic on synthetic data. |
| Insights | Completed | The independent results reproduce composition, matched morning and evening, weekday and weekend, wet and dry, and road findings. See [analysis insights](ANALYSIS_INSIGHTS.md). |
| Submission package | Pending verification | Verify the PDF slides, video, Drive permissions, myCourseVille submission, and Discord post. See [requirements](PROJECT_REQUIREMENTS.md). |

The independently generated CSVs remain available as alternate scopes. A clean Windows environment with 200 captures from 100 cameras built the complete DuckLake using live provider collection. Replay produced no additional snapshot. The local suite passed 33 tests. Browser and keyboard interaction did not receive a manual check. See the [pipeline guide](DATA_PIPELINE.md) and [validation results](DATA_VALIDATION.md#medallion-verification).
