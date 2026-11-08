#!/bin/bash
# Waits for contours, then computes AVES and Perch embeddings one after the other (4 threads each).
cd "$(dirname "$0")/.."
while [ ! -f data/contours.parquet ]; do sleep 30; done
export OMP_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=2
nice -n 10 uv run --no-sync python -m orcacalls.embed aves
nice -n 10 uv run --no-sync python -m orcacalls.embed perch
