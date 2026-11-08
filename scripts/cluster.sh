#!/bin/bash
# Waits for the embedding run to finish (or die), then clusters every available view.
cd "$(dirname "$0")/.."
while [ ! -f data/emb_perch.npy ] && pgrep -f "orcacalls.embed" >/dev/null || [ ! -f data/contours.parquet ]; do sleep 60; done
sleep 5
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4
exec nice -n 10 uv run --no-sync python -m orcacalls.cluster
