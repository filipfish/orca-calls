#!/bin/bash
# Starts the live listener once the overnight embedding and clustering jobs are finished.
cd "$(dirname "$0")/.."
while pgrep -f "scripts/(embed|cluster).sh" >/dev/null || pgrep -f "orcacalls.(embed|cluster|catalog)" >/dev/null; do sleep 60; done
export OMP_NUM_THREADS=1
exec nice -n 10 uv run --no-sync python -m orcacalls.listener
