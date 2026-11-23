# Spec: Spacecraft Anomaly Detection

Status: draft, 2026-11-23. Full 82-channel run done. Windowed detection beats the baseline on both precision and recall.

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
| Errors | `telemetry.smooth_errors` | `abs(y - y_hat)` smoothed with an EWMA. Span 105 = 5% of 70 × 30, the paper's value (default). Span 30 is the guide's value |
| Threshold | `telemetry.dynamic_threshold` | eps = mean + z·std for z in 2.5…10. Pick the z that maximises the removed share of mean and std, divided by (flagged points + sequences²) |
| Pruning | `telemetry.prune` | Sort sequence peaks, append the largest normal error, and drop the sequences after the last relative drop above p = 0.13 |
| Detection | `telemetry.detect` | Default mode. Windows of 30 × 70 = 2,100 error steps, sliding by 70. Each window: skip it if its errors are small relative to the signal (std ≤ 5% of the signal std and max ≤ 5% of the 5–95 percentile range, or max ≤ 0.05). Otherwise threshold it, pad flagged steps by ±100, and prune inside the window. Flags are the union over windows. `--mode channel` keeps the old one-threshold-per-channel version |
| Score | `telemetry.score`, `summarize` | Counts TP, FP and FN for ALL, SMAP, MSL, point and contextual |
| Baseline | `baseline.py` | Flags a step when its value is more than 3 std from the train mean, scored the same way |
| Figure | `plot.py` | Telemetry, prediction, smoothed error, and labelled (orange) and flagged (red) spans. Thresholds are per window, so there is no single threshold line |
| Re-score | `train.py --rescore runs/<run>` | Reuses saved `y` and `y_hat` to try detection settings without retraining |

Every run appends its rows to `runs/results.csv`, which feeds the README table.

### Known differences from the paper

- **Windowed thresholds, buffer and pruning** follow telemanom's defaults.
- **Inverse thresholds are not implemented.** Telemanom also thresholds unusually *low* errors.
- **One LSTM fit per channel** (seed 0), not averaged over seeds.

## Metrics

- **Headline:** precision and recall at the event level, overall and for SMAP and MSL separately.
- **Recall by anomaly class:** point and contextual. False alarms have no class, so these rows report
  recall only.
- **Accuracy is not reported.** Anomalies are a tiny share of the steps, so accuracy says nothing.

## Results so far

Main config, declared before scoring: windowed detection, span 105, p 0.13, buffer 100, all paper values.
LSTM predictions come from run `20261123-144828`.

| Model | Precision | Recall | Recall SMAP | Recall MSL | Point recall | Contextual recall | TP / FP |
|---|---|---|---|---|---|---|---|
| z-score, 3σ (baseline) | 0.049 | 0.552 | 0.522 | 0.611 | 0.774 | 0.233 | 58 / 1132 |
| **LSTM, windowed, span 105 (main)** | **0.711** | **0.657** | 0.768 | 0.444 | 0.758 | 0.512 | 69 / 28 |
| LSTM, windowed, span 30 (guide value, declared in advance) | 0.527 | 0.733 | 0.841 | 0.528 | 0.839 | 0.581 | 77 / 69 |
| LSTM, one threshold per channel, span 30 (first draft) | 0.900 | 0.257 | 0.290 | 0.194 | 0.403 | 0.047 | 27 / 3 |
| Paper (Hundman et al. 2018) | 0.875 | 0.800 | 0.855 | 0.694 | – | – | – |

### How we got here

The first draft used one threshold per channel. Re-scoring its saved errors with pruning off went from
recall 0.26 to 0.57 (those diagnostic rows were picked after looking at labels, so they aren't results).
That showed pruning over a whole channel was suppressing the smaller real anomalies. The fix was the
paper's own windowed scheme, and its parameters were fixed before re-scoring.

### Remaining gap to the paper

The gap is mostly MSL recall (0.44 vs 0.69) and precision (0.71 vs 0.88). Candidates:

- inverse thresholds
- averaging several LSTM seeds per channel
- checking how many MSL misses sit in channels where the LSTM fit poorly, i.e. where validation MSE is high

## Done criteria

- [x] Data downloaded and validated: 82 channels and 105 anomalies, with test lengths matching `num_values`.
- [x] Self-check for threshold, sequences, pruning, scoring and windows (`python src/telemetry.py`).
- [x] Baseline numbers in `runs/results.csv`.
- [x] Full 82-channel LSTM run end to end. Precision 0.90 vs 0.05 for the baseline, but recall 0.26 vs 0.55.
- [x] Windowed threshold and pruning: precision 0.71 and recall 0.66, both above the baseline (0.05 / 0.55).
- [x] Contextual-anomaly figure (MSL T-12) in the README.
- [ ] Point-anomaly figure.
- [x] Span 30 vs 105. Per-channel vs windowed.
- [ ] Inverse thresholds. Seed averaging.

## Risks

- **Small, uneven anomaly counts per channel.** MSL has 36 anomalies, so one miss moves recall by about
  3 points. Report counts next to the percentages.
- **Test anomalies inside the first 250 steps can't be found by the LSTM.** Count them and mention it.
- **Seeds.** Model fit is seeded with seed 0 per channel. GPU nondeterminism still moves the borderline
  channels.
