#!/usr/bin/env bash
# SMAP + MSL telemetry (82 channels) and expert anomaly labels -> data/
# Source: NASA JPL telemanom release. The original S3 link (s3-us-west-2.amazonaws.com/telemanom/data.zip)
# now returns 403, so the .npy files come from a Hugging Face mirror of that zip (shapes match labeled_anomalies.csv).
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p data/train data/test
MIRROR=https://huggingface.co/datasets/appleparan/telemanom/resolve/main/data/data
curl -sfL -o data/labeled_anomalies.csv https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv
python3 -c "import csv; [print(r['chan_id']) for r in csv.DictReader(open('data/labeled_anomalies.csv'))]" |
  xargs -P 8 -I{} sh -c "curl -sfL -o data/train/{}.npy $MIRROR/train/{}.npy && curl -sfL -o data/test/{}.npy $MIRROR/test/{}.npy"
echo "$(ls data/train | wc -l) train / $(ls data/test | wc -l) test channels"
