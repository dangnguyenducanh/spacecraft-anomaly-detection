"""One LSTM per channel -> predict next value -> smoothed error -> dynamic threshold -> prune -> event score.

python src/train.py                 # all 82 channels
python src/train.py --chan P-1 M-6  # a few channels (smoke test)
python src/train.py --rescore runs/<run> --span 30  # re-score saved predictions, no retraining
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from telemetry import (L, detect, dynamic_threshold, load_channel, load_labels, prune, score,
                       smooth_errors, summarize, to_sequences, windows)

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class LSTM(nn.Module):
    def __init__(self, n_in, hidden=80, layers=2, dropout=0.3):  # paper settings
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1]).squeeze(-1)


def predict(model, X, bs=1024):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(X[i:i + bs]).to(DEV)).cpu().numpy()
                               for i in range(0, len(X), bs)])


def fit(train, epochs=35, patience=10, bs=64, val_frac=0.2, seed=0):
    torch.manual_seed(seed)
    X, y = windows(train)
    cut = int(len(X) * (1 - val_frac))  # last 20% of the training file = validation (time order kept)
    Xt, yt = torch.from_numpy(X[:cut]), torch.from_numpy(y[:cut])
    model = LSTM(X.shape[2]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, best_state, wait = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xt)).split(bs):
            loss = nn.functional.mse_loss(model(Xt[idx].to(DEV)), yt[idx].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = np.mean((predict(model, X[cut:]) - y[cut:]) ** 2)
        if val < best - 3e-4:  # paper: min delta 0.0003
            best, best_state, wait = val, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model


def main(chans=None, span=105, p=0.13, mode="windowed", rescore=None):
    """mode: windowed = paper (threshold/buffer/prune per window); channel = one threshold per channel.
    rescore: path of an earlier run -> reuse its saved y / y_hat instead of retraining."""
    run = time.strftime("%Y%m%d-%H%M%S")
    out_dir = RUNS / run
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    if chans:
        labels = labels[labels.chan_id.isin(chans)]
    events, fps = [], []
    for _, row in labels.iterrows():
        if rescore:
            d = np.load(Path(rescore) / f"{row.chan_id}.npz")
            y, y_hat = d["y"], d["y_hat"]
        else:
            train, test = load_channel(row.chan_id)
            X, y = windows(test)
            y_hat = predict(fit(train), X)
        e = smooth_errors(y, y_hat, span)
        # thresholds come from the errors only, never from labels
        if mode == "windowed":
            pred = detect(e, y, p=p)
        else:
            flags = e > dynamic_threshold(e)
            pred = prune(to_sequences(flags, offset=L), e, flags, offset=L, p=p)
        found, fp = score(pred, row.anomaly_sequences)
        events += [dict(spacecraft=row.spacecraft, **{"class": c}, found=f) for c, f in zip(row["class"], found)]
        fps.append(dict(spacecraft=row.spacecraft, fp=fp))
        np.savez(out_dir / f"{row.chan_id}.npz", y=y, y_hat=y_hat, e=e, pred=np.array(pred).reshape(-1, 2))
        print(f"{row.chan_id}: found {sum(found)}/{len(found)}, false alarms {fp}", flush=True)
    res = summarize(events, fps).assign(model=f"lstm_{mode}_span{span}_p{p}", run=run, n_channels=len(labels),
                                        predictions_from=Path(rescore).name if rescore else run)
    out = RUNS / "results.csv"
    (pd.concat([pd.read_csv(out), res]) if out.exists() else res).to_csv(out, index=False)  # columns may differ per model
    print(res.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chan", nargs="*")
    ap.add_argument("--span", type=int, default=105, help="EWMA span; paper: 5%% of 70x30 = 105")
    ap.add_argument("--p", type=float, default=0.13)
    ap.add_argument("--mode", choices=["windowed", "channel"], default="windowed")
    ap.add_argument("--rescore", help="runs/<run> with saved predictions; skips training")
    a = ap.parse_args()
    main(a.chan, a.span, a.p, a.mode, a.rescore)
