"""Data loading, error smoothing, dynamic threshold, pruning and event scoring.

Follows Hundman et al. 2018 (telemanom), KDD: "Detecting Spacecraft Anomalies
Using LSTMs and Nonparametric Dynamic Thresholding".
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
L = 250  # history window, same as the paper


def load_labels():
    labels = pd.read_csv(DATA / "labeled_anomalies.csv")
    labels["anomaly_sequences"] = labels.anomaly_sequences.apply(ast.literal_eval)
    # class column is "[point, contextual]" without quotes, so parse by hand
    labels["class"] = labels["class"].str.strip("[]").str.split(", ")
    return labels


def load_channel(chan_id):
    # column 0 = telemetry value, other columns = one-hot commands. Already scaled to [-1, 1] by JPL.
    return np.load(DATA / "train" / f"{chan_id}.npy"), np.load(DATA / "test" / f"{chan_id}.npy")


def windows(x, length=L):
    """Last `length` steps of every column -> next telemetry value."""
    X = np.lib.stride_tricks.sliding_window_view(x, length, axis=0)[:-1]  # (n, cols, length)
    return np.ascontiguousarray(X.transpose(0, 2, 1), dtype=np.float32), x[length:, 0].astype(np.float32)


def smooth_errors(y_true, y_pred, span=30):
    return pd.Series(np.abs(y_true - y_pred)).ewm(span=span).mean().values


def dynamic_threshold(e, zs=np.arange(2.5, 10.5, 0.5)):
    """Nonparametric threshold: pick z that removes the most error mass with the fewest flagged points/sequences."""
    best, best_score = e.mean() + zs[-1] * e.std(), -np.inf
    for z in zs:
        eps = e.mean() + z * e.std()
        below, above = e[e < eps], e > eps
        if not above.any():
            continue
        n_seq = np.sum(np.diff(above.astype(int)) == 1) + above[0]
        score = ((e.mean() - below.mean()) / e.mean() + (e.std() - below.std()) / e.std()) \
            / (above.sum() + n_seq ** 2)
        if score > best_score:
            best, best_score = eps, score
    return best


def to_sequences(flags, offset=0):
    """Boolean flags -> [[start, end], ...] in test-file step numbers (inclusive)."""
    idx = np.flatnonzero(flags)
    if len(idx) == 0:
        return []
    splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return [[int(s[0]) + offset, int(s[-1]) + offset] for s in splits]


def prune(seqs, e, flags, offset=0, p=0.13):
    """Drop flagged sequences whose peak error is within p of the next-smaller peak (paper, section 3.3)."""
    if not seqs:
        return []
    peaks = np.array([e[s - offset:t - offset + 1].max() for s, t in seqs])
    ordered = np.sort(peaks)[::-1]
    if (~flags).any():
        ordered = np.append(ordered, e[~flags].max())  # highest normal error closes the list
    drops = (ordered[:-1] - ordered[1:]) / ordered[:-1]
    big = np.flatnonzero(drops > p)
    if len(big) == 0:
        return []
    cutoff = ordered[big[-1]]  # keep everything at least as large as the last big drop
    return [s for s, pk in zip(seqs, peaks) if pk >= cutoff]


def detect(e, y, window=30 * 70, step=70, buffer=100, p=0.13, offset=L):
    """Paper-style detection: threshold, buffer and prune inside sliding windows of errors, then union.

    Defaults are telemanom's (window_size 30 batches x batch_size 70, error_buffer 100, p 0.13),
    fixed before looking at any label. y = true telemetry values aligned with e.
    """
    flagged = np.zeros(len(e), bool)
    starts = list(range(0, max(len(e) - window, 0), step)) + [max(len(e) - window, 0)]
    for s in starts:
        w, yw = e[s:s + window], y[s:s + window]
        inter = np.percentile(yw, 95) - np.percentile(yw, 5)
        # skip windows whose errors are too small to matter relative to the signal (telemanom)
        if not (w.std() > 0.05 * yw.std() or w.max() > 0.05 * inter) or w.max() <= 0.05:
            continue
        fl = w > dynamic_threshold(w)
        for i in np.flatnonzero(fl).tolist():  # error buffer around each flagged step
            fl[max(0, i - buffer):i + buffer + 1] = True
        for a, b in prune(to_sequences(fl), w, fl, p=p):
            flagged[s + a:s + b + 1] = True
    return to_sequences(flagged, offset)


def score(pred_seqs, true_seqs):
    """Event-level scoring: a true anomaly is found if any predicted sequence overlaps it.

    Returns (found flag per true sequence, number of false-positive predicted sequences).
    """
    hit = lambda a, b: a[0] <= b[1] and b[0] <= a[1]
    found = [any(hit(p, t) for p in pred_seqs) for t in true_seqs]
    fp = sum(not any(hit(p, t) for t in true_seqs) for p in pred_seqs)
    return found, fp


def summarize(events, fps):
    """events: one dict per true anomaly {spacecraft, class, found}; fps: one dict per channel {spacecraft, fp}.

    Returns tp/fp/fn/precision/recall for ALL, SMAP, MSL, point and contextual
    (false alarms have no class, so point/contextual only get recall).
    """
    ev, fp = pd.DataFrame(events), pd.DataFrame(fps)
    out = []
    for name, emask, fmask in [
        ("ALL", slice(None), slice(None)),
        ("SMAP", ev.spacecraft == "SMAP", fp.spacecraft == "SMAP"),
        ("MSL", ev.spacecraft == "MSL", fp.spacecraft == "MSL"),
        ("point", ev["class"] == "point", None),
        ("contextual", ev["class"] == "contextual", None),
    ]:
        tp, fn = int(ev.found[emask].sum()), int((~ev.found[emask]).sum())
        f = int(fp.fp[fmask].sum()) if fmask is not None else None
        prec = tp / (tp + f) if f is not None and tp + f else None
        out.append(dict(group=name, tp=tp, fp=f, fn=fn, precision=prec, recall=tp / max(tp + fn, 1)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    # self-check on synthetic errors
    e = np.full(1000, 0.1) + np.random.default_rng(0).normal(0, 0.01, 1000)
    e[400:420] = 1.0
    e[700:705] = 0.9  # comparable spike: the threshold penalizes extra sequences, so a weak one would be dropped
    flags = e > dynamic_threshold(e)
    seqs = to_sequences(flags, offset=L)
    assert seqs == [[650, 669], [950, 954]], seqs
    assert prune(seqs, e, flags, offset=L) == seqs  # both peaks far above noise
    found, fp = score(seqs, [[640, 660], [2000, 2100]])
    assert found == [True, False] and fp == 1
    # windowed detection: a small spike late in a long series must survive next to a big early one
    rng = np.random.default_rng(1)
    e = np.abs(rng.normal(0.1, 0.01, 6000))
    e[500:520] = 2.0
    e[5000:5010] = 0.6
    found, fp = score(detect(e, np.sin(np.arange(6000) / 50)), [[750, 770], [5250, 5260]])
    assert found == [True, True] and fp == 0, (found, fp)
    X, y = windows(np.arange(300 * 2, dtype=float).reshape(300, 2))
    assert X.shape == (50, L, 2) and y[0] == 500 and X[0, -1, 0] == 498
    print("telemetry self-check ok")
