# Spacecraft Anomaly Detection

An LSTM learns what normal telemetry looks like for each channel of NASA's SMAP satellite and Curiosity
rover (MSL). It flags the moments where the real signal stops matching the prediction, and the alarm
threshold is set without looking at a single label. Mission operations teams could use it to triage
anomaly reports.

Method: Hundman et al., KDD 2018 ([paper](https://arxiv.org/abs/1802.04431)). Full spec, protocol and
known differences are in [docs/spec.md](docs/spec.md).

## Results

Event-level scoring: an anomaly counts as found if any flagged sequence overlaps it. 105 expert-labelled
anomalies across 82 channels.

| Model | Precision | Recall | SMAP recall | MSL recall | Point recall | Contextual recall |
|---|---|---|---|---|---|---|
| z-score > 3σ on the raw value (baseline) | 0.049 | 0.552 | 0.522 | 0.611 | 0.774 | 0.233 |
| LSTM + dynamic threshold + pruning (first draft run) | 0.900 | 0.257 | 0.290 | 0.194 | 0.403 | 0.047 |
| same errors, pruning off (ablation) | 0.667 | 0.571 | | | | |
| Paper | 0.875 | 0.800 | 0.855 | 0.694 | | |

The draft keeps precision but loses recall. The paper thresholds and prunes inside windows of errors. This
version uses one threshold per channel, so a single large peak prunes away the smaller real anomalies.
Windowed thresholds are the next step (see [docs/spec.md](docs/spec.md)). The pruning-off row was picked
after looking at labels, so it is an ablation, not a reportable result.

Every run appends its rows to `runs/results.csv`.

<!-- figure: python src/plot.py runs/<run> <chan> -> runs/<run>/<chan>.png -->

## Quickstart

```bash
pip install -r requirements.txt
./download.sh                     # 82 channels + labeled_anomalies.csv (~175 MB)
python src/telemetry.py           # self-check
python src/baseline.py            # z-score baseline
python src/train.py               # one LSTM per channel, ~20 min on a GPU
python src/plot.py runs/<run> P-1 # telemetry / prediction / error / threshold figure
```

## Layout

```
src/telemetry.py  windows, error smoothing, dynamic threshold, pruning, event scoring
src/baseline.py   3-sigma baseline
src/train.py      LSTM per channel -> flags -> scores
src/plot.py       per-channel figure
docs/spec.md      spec
data/  runs/      gitignored
```

## Limitations

- **Two missions only.** All 82 channels come from SMAP and MSL, and the commands are one-hot encoded
  without semantics.
- **Small anomaly counts.** There are 105 anomalies in total and 36 on MSL, so recall moves in steps of
  about 1–3 points.
- **Simplified threshold.** One threshold per channel, rather than the paper's windowed thresholds and
  error buffer (see the spec).
