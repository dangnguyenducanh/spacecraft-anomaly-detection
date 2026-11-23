# Spec: Spacecraft Anomaly Detection

Status: draft, 2026-11-23. Code runs end to end; numbers below are from the first runs.

## Goal

Flag anomalous periods in real NASA spacecraft telemetry without using labels to pick the threshold.
The approach is the one from Hundman et al., *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric
Dynamic Thresholding* (KDD 2018): one LSTM per channel predicts the next telemetry value, and the
prediction error is thresholded.

The baseline to beat is a 3-sigma z-score on the raw value.

## Data

| Item | Value |
|---|---|
| Source | NASA JPL telemanom release: SMAP satellite and Curiosity rover (MSL) |
| Channels | 82 (55 SMAP, 27 MSL). One `.npy` per channel in `data/train` and `data/test`, shape `(steps, 1 + commands)` |
| Column 0 | Telemetry value, already scaled to [-1, 1] by JPL. Every other column is a one-hot command |
| Labels | `data/labeled_anomalies.csv`: `chan_id, spacecraft, anomaly_sequences, class, num_values` |
| Anomalies | 105 in the test files (point and contextual) |
| Fetch | `./download.sh`. The original S3 zip returns 403, so it pulls from a Hugging Face mirror; labels come from GitHub |

There is no extra scaling. JPL already scaled the data. Any future scaler must be fit on the train file only.

## Protocol

1. **Train data is normal data.** The model only ever sees `data/train/<chan>.npy`. The last 20% of that
   file (in time order) is validation for early stopping.
2. **Labels are used only for scoring.** Window length, smoothing span, the z grid and pruning `p` are
   fixed to the paper's values. They are not tuned on the 105 labelled anomalies. If they are ever tuned,
   tune them on a channel subset and report on the rest.
3. **Window offset.** Predictions start `L = 250` steps into the test file. Flagged indices are shifted
   by 250 before they are compared with `anomaly_sequences`.
4. **Event-level scoring.** A true anomaly counts as found if any flagged sequence overlaps it. A flagged
   sequence that overlaps no true anomaly is one false positive.

## Pipeline (`src/`)

| Step | File | Details |
|---|---|---|
| Windows | `telemetry.windows` | Last 250 steps of all columns, used to predict the next column-0 value |
| Model | `train.LSTM` | 2 layers × 80 units, dropout 0.3, Adam 1e-3, MSE, batch 64, ≤35 epochs, patience 10, min delta 3e-4 |
| Errors | `telemetry.smooth_errors` | `abs(y - y_hat)` smoothed with an EWMA, span 30 |
| Threshold | `telemetry.dynamic_threshold` | eps = mean + z·std for z in 2.5…10. Pick the z that maximises the removed share of mean and std, divided by (flagged points + sequences²) |
| Pruning | `telemetry.prune` | Sort sequence peaks, append the largest normal error, and drop the sequences after the last relative drop above p = 0.13 |
| Score | `telemetry.score`, `summarize` | Counts TP, FP and FN for ALL, SMAP, MSL, point and contextual |
| Baseline | `baseline.py` | Flags a step when its value is more than 3 std from the train mean, scored the same way |
| Figure | `plot.py` | Telemetry, prediction, smoothed error, threshold line, and true and flagged spans |

Every run appends its rows to `runs/results.csv`, which feeds the README table.

### Known differences from the paper

The paper (and the telemanom code) does a few things this version skips. The simplifications are on
purpose; each can be added if results trail the paper.

- **Threshold window.** The paper picks a threshold per window of errors (windows of about 70 × 30 steps).
  Here there is one threshold per channel.
- **Error buffer.** The paper pads flagged sequences with an error buffer. Here there is none.
- **Smoothing span.** The paper smooths with span = 5% of 70 × 30 steps, which is about 105. Here it is
  30, as the guide uses. Both values are worth reporting.

## Metrics

- **Headline:** precision and recall at the event level, overall and for SMAP and MSL separately.
- **Recall by anomaly class:** point and contextual. False alarms have no class, so these rows report
  recall only.
- **Accuracy is not reported.** Anomalies are a tiny share of the steps, so accuracy says nothing.

## Results so far

| Model | Precision | Recall | Recall SMAP | Recall MSL | Point recall | Contextual recall |
|---|---|---|---|---|---|---|
| z-score, 3σ (baseline) | 0.049 | 0.552 | 0.522 | 0.611 | 0.774 | 0.233 |
| LSTM + dynamic threshold + pruning (run 20261123-144828) | 0.900 | 0.257 | 0.290 | 0.194 | 0.403 | 0.047 |
| Paper (Hundman et al. 2018) | 0.875 | 0.800 | 0.855 | 0.694 | – | – |

### Diagnostic: re-scoring the saved errors, no retraining

These rows were picked after looking at labels, so they are diagnostics, not results.

| Pruning | Span | Precision | Recall | TP | FP |
|---|---|---|---|---|---|
| on | 30 | 0.900 | 0.257 | 27 | 3 |
| off | 30 | 0.667 | 0.571 | 60 | 30 |
| on | 105 | 0.765 | 0.124 | 13 | 4 |
| off | 105 | 0.605 | 0.467 | 49 | 32 |

**Finding.** Pruning is what costs the recall. With one threshold and one prune per channel, the largest
peak sets the scale, and smaller real anomalies fall under the 13% drop rule.

**Next step.** Thresholds and pruning per window of errors, as in the paper (windows of 70 batches × 30
steps). After that, add the error buffer. Re-run the full 82 channels with the parameters fixed in advance.

## Done criteria

- [x] Data downloaded and validated: 82 channels and 105 anomalies, with test lengths matching `num_values`.
- [x] Self-check for threshold, sequences, pruning, scoring and windows (`python src/telemetry.py`).
- [x] Baseline numbers in `runs/results.csv`.
- [x] Full 82-channel LSTM run end to end. Precision 0.90 vs 0.05 for the baseline, but recall 0.26 vs 0.55.
- [ ] Windowed threshold and pruning, so recall at least matches the baseline while precision stays well above it.
- [ ] One figure each for a point anomaly and a contextual anomaly, saved into the README.
- [ ] Ablation: no pruning, and span 30 vs 105.

## Risks

- **Small, uneven anomaly counts per channel.** MSL has 36 anomalies, so one miss moves recall by about
  3 points. Report counts next to the percentages.
- **Test anomalies inside the first 250 steps can't be found by the LSTM.** Count them and mention it.
- **Seeds.** Model fit is seeded with seed 0 per channel. GPU nondeterminism still moves the borderline
  channels.
