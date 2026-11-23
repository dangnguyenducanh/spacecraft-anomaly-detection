"""Baseline: flag test steps where the raw value is > 3 std from the TRAINING mean, score by event."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from telemetry import load_channel, load_labels, score, summarize, to_sequences

RUNS = Path(__file__).resolve().parent.parent / "runs"


def main(z=3.0):
    events, fps = [], []
    for _, row in load_labels().iterrows():
        train, test = load_channel(row.chan_id)
        mu, sd = train[:, 0].mean(), train[:, 0].std() + 1e-9
        pred = to_sequences(np.abs(test[:, 0] - mu) > z * sd)
        found, fp = score(pred, row.anomaly_sequences)
        events += [dict(spacecraft=row.spacecraft, **{"class": c}, found=f) for c, f in zip(row["class"], found)]
        fps.append(dict(spacecraft=row.spacecraft, fp=fp))
    res = summarize(events, fps).assign(model=f"zscore_{z}", run=time.strftime("%Y%m%d-%H%M%S"))
    RUNS.mkdir(exist_ok=True)
    out = RUNS / "results.csv"
    (pd.concat([pd.read_csv(out), res]) if out.exists() else res).to_csv(out, index=False)  # columns may differ per model
    print(res.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=float, default=3.0)
    main(ap.parse_args().z)
