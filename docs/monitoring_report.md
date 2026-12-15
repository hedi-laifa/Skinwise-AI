# Monitoring and performance report

Measured on 15 December 2026 with the model served by the API (`490e5dece2cf`, MLflow version 1).
The production traffic below is **simulated** with the 209 test photos. No real user data was available.

## 1. Model against its targets

Targets are in `configs/monitoring.yaml`. They were written down after this model was trained, so they are a
floor for the next models rather than a goal set in advance.

| Metric (test set, 209 photos) | Target | Result |
|---|---:|---:|
| Macro-F1 | ≥ 0.70 | 0.729 |
| Accuracy | ≥ 0.75 | 0.770 |
| Inference time, one photo on CPU | ≤ 100 ms | about 10 ms |

Weak point: the *severe* grade has an F1 of 0.58 (27 test photos).

## 2. What is monitored

| What | How | Where |
|---|---|---|
| Requests, errors, latency, confidence, grades | Prometheus metrics from `/metrics` | Grafana |
| Each prediction | JSON line: statistics of the photo, grade, confidence, latency, model version. Never the photo | `predictions.jsonl` |
| Data drift | KS test on 5 image statistics, p < 0.01. Drift when at least half of them change | Evidently report |
| Prediction drift | KS test on the confidence, chi-square on the grades, p < 0.01 | Evidently report |
| Performance in production | Macro-F1 on the predictions labelled through `POST /feedback` | Grafana |

The reference is the validation split (205 photos).

## 3. Does it detect a problem?

The 209 test photos were compared with the reference three times: unchanged, darkened by half, and blurred
(Gaussian blur, radius 12).

| Photos | Accuracy | Macro-F1 | Image statistics that changed | Data drift | Prediction drift |
|---|---:|---:|---|---|---|
| Unchanged | 77.0 % | 0.729 | none | no | no |
| Darkened | 67.5 % | 0.582 | 4 of 5 | **yes** | **yes** |
| Blurred | 43.5 % | 0.334 | 1 of 5 (sharpness) | no | **yes** |

- There is no false alarm on normal photos.
- Both problems are detected, and both really lower the accuracy.
- Blur only changes one image statistic. It is caught by the predictions, which is why both checks are needed.

To reproduce the table, use `predict_split(..., transform=...)` in `src/monitoring/reference.py` and
`detect_drift` in `src/monitoring/drift.py`.

## 4. Test of the full loop

200 normal photos, then 200 blurred ones, were sent to the running API with their true grades.

| Step | Result |
|---|---|
| Normal traffic | Macro-F1 0.719 in production, flow result `healthy` |
| Blurred traffic | Macro-F1 0.340, alerts `PredictionDrift` and `ModelPerformanceDegraded` firing |
| Retraining that gives a bad model (Macro-F1 0.129) | Rejected by the quality gate, the API kept the previous model |
| Accepted model | Loaded by the API without a restart, then rolled back with one command |

For the last two rows, the training was cut to 1 epoch from random weights to get a bad model on purpose, and
the gate was opened by hand to test the deployment.

![Alerts firing in Prometheus](images/prom_alerts.png)
![Retraining flow in Prefect](images/prefect_run.png)

## 5. What to do when an alert fires

| Alert | Action |
|---|---|
| `ApiDown`, `ModelNotLoaded`, `HighErrorRate` | Read the backend logs. If a release caused it, roll back |
| `HighLatency` | Check the CPU of the machine and the number of requests |
| `DataDrift`, `PredictionDrift` | Open `monitoring/logs/drift_report.html` to see which statistic changed. Bad photos: tell the users. New population: collect and label photos |
| `ModelPerformanceDegraded` | Add labelled photos to `data/incoming/` and run `weekly-retrain` |

## 6. Limits

- Retraining on the same data cannot fix drift. New labelled photos are needed.
- The performance in production depends on feedback. With fewer than 30 labels, it is not computed.
- The photos used here come from one dataset. Other cameras or skin tones have not been measured.
- `/feedback` has no authentication. It must be protected before any public use.
