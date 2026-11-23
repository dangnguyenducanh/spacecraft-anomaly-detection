"""Telemetry, LSTM prediction, smoothed error, labeled (orange) and flagged (red) spans for one channel.

python src/plot.py runs/<run> P-1
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from telemetry import L, load_labels

run, chan = Path(sys.argv[1]), sys.argv[2]
d = np.load(run / f"{chan}.npz")
true = load_labels().set_index("chan_id").anomaly_sequences[chan]
t = np.arange(L, L + len(d["y"]))

fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
a1.plot(t, d["y"], lw=0.8, label="telemetry")
a1.plot(t, d["y_hat"], lw=0.8, label="LSTM prediction")
a2.plot(t, d["e"], lw=0.8, color="k", label="smoothed error")
# thresholds are per window in the default (windowed) mode, so flagged spans are shaded instead of one line
for ax in (a1, a2):
    for s, e in true:
        ax.axvspan(s, e, color="orange", alpha=0.3)
for s, e in d["pred"]:
    a2.axvspan(s, e, color="red", alpha=0.2)
a1.set_title(f"{chan}: orange = labeled anomaly, red = flagged")
a1.legend(loc="upper right"); a2.legend(loc="upper right"); a2.set_xlabel("test step")
fig.tight_layout()
fig.savefig(run / f"{chan}.png", dpi=120)
print(run / f"{chan}.png")
