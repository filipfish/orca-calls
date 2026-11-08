#!/bin/bash
# Waits for the embedding run to finish (or die), then clusters every available view.
cd "$(dirname "$0")/.."
while pgrep -f "scripts/embed.sh" >/dev/null; do sleep 60; done
sleep 5
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4
nice -n 10 uv run --no-sync python -m orcacalls.cluster && exec ./scripts/after_cluster.sh
