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
| **LSTM + windowed dynamic threshold + pruning (paper settings, span 105)** | **0.711** | **0.657** | 0.768 | 0.444 | 0.758 | **0.512** |
| same predictions, span 30 (the guide's value, declared in advance) | 0.527 | 0.733 | 0.841 | 0.528 | 0.839 | 0.581 |
| one threshold per channel, span 30 (first draft) | 0.900 | 0.257 | 0.290 | 0.194 | 0.403 | 0.047 |
| Paper | 0.875 | 0.800 | 0.855 | 0.694 | | |

Against the baseline, precision goes from 0.05 to 0.71 and recall from 0.55 to 0.66. Contextual-anomaly
recall more than doubles (0.23 → 0.51). Thresholds come from the errors alone, and every parameter is the
paper's value, fixed before scoring.

MSL is the hard spacecraft, as in the paper. The remaining gap to the paper is mostly MSL recall
(0.44 vs 0.69).

Every run appends its rows to `runs/results.csv`.

![MSL channel T-12: a contextual anomaly (extra step in a sawtooth) caught with no false alarm](docs/img/T-12_contextual.png)

## Quickstart

```bash
pip install -r requirements.txt
./download.sh                     # 82 channels + labeled_anomalies.csv (~175 MB)
python src/telemetry.py           # self-check
python src/baseline.py            # z-score baseline
python src/train.py               # one LSTM per channel, ~20 min on a GPU (windowed, span 105)
python src/train.py --rescore runs/<run> --span 30   # re-score saved predictions, no retraining
python src/plot.py runs/<run> P-1 # telemetry / prediction / error / threshold figure
```

### Train in Docker

Needs the NVIDIA container toolkit. Code, `data/` and `runs/` are bind-mounted, so results land in the repo.
The container restarts on failure.

```bash
./download.sh
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose up -d --build   # train in the background
docker compose logs -f                                             # watch progress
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
- **Not a full replication.** The LSTM settings follow the paper, but there is one training run per
  channel with no seeds averaged, and the paper's low-error ("inverse") thresholds are not implemented.
