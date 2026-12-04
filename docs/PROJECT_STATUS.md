# Project status

| Requirement | Status | Evidence and next work |
| --- | --- | --- |
| Web collection | Missing | No verified collectors in the audited baseline. Acquire and validate three independent sources. |
| Data Engineering | Partially Completed | An in-memory build matched 16,800 saved camera-hour rows using five legacy inputs. Implement official intake, decode/manifest, and independent inference. |
| Data Science | Completed | Normalized and matched-sample comparisons are implemented and reproduced on saved detections. Recalculate after data changes. |
| BI Dashboard | Completed | Five tabs generated 17 charts and one map in the audit smoke test. Test browser rendering and accessibility. |
| Insights | Partially Completed | Audited findings are documented in [analysis insights](ANALYSIS_INSIGHTS.md). Add reproducible results and the dashboard view. |
| Submission package | Cannot Verify | The workspace does not verify presentation slides, video, or uploaded links. |

Latest baseline evidence: 12 passing tests and an automated Streamlit smoke test at `1579f0b`. The prepared dataset contains 60,147 analyzed images and 560,062 retained detections across 100 cameras. Keep it as a fallback while validating new outputs.
