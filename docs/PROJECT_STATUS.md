# Project status

| Requirement | Status | Evidence and next work |
| --- | --- | --- |
| Web collection | Completed | Validated 17,737 OSM named ways, 168 Open-Meteo hourly records, and 19 Bank of Thailand calendar entries. Provenance is in `data/external/`. |
| Data Engineering | Completed | All 61,319 official files across 100 cameras reconciled. Full independent inference analyzed 60,331 images, excluded 988 exact-pixel repeats, and exported 571,434 validated detections. Completed-checkpoint replay reproduced all five CSV checksums. |
| Data Science | Completed | The independent build has 16,800 camera-hour rows, of which 10,580 are observed. All observed rows matched weather and calendar data. OSM corroborated 64 cameras and 6,792 observed rows. Enrichment preserved every input camera-hour row and count. |
| BI Dashboard | Completed | Six tabs. The three enriched scopes support Rainy and Dry filters and a matched weather comparison. Automated smoke checks covered all six saved dataset options, combined filters, and an empty period. The Streamlit health endpoint returned HTTP 200 during the full-archive verification. |
| Insights | Completed | The independent results reproduce composition, matched morning and evening, weekday and weekend, wet and dry, and road findings. See [analysis insights](ANALYSIS_INSIGHTS.md). |
| Submission package | Pending verification | Verify the PDF slides, video, Drive permissions, myCourseVille submission, and Discord post. See [requirements](PROJECT_REQUIREMENTS.md). |

The inherited baseline and its enriched copy were preserved with matching original checksums. The independent archive contains 2,976 analyzed images with zero detections. The root pipeline runner builds both independent dashboard datasets from the three course inputs. The four README commands and 30 tests passed in a clean Windows environment using 200 captures across 100 cameras and live provider collection. A separate clean run completed all 61,319 files after a checkpoint restart and reproduced the two published dashboard digests. Streamlit served those datasets from the main workspace. Browser rendering and keyboard access remain unverified. See the [pipeline guide](DATA_PIPELINE.md).
