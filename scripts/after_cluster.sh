#!/bin/bash
# After clustering: match every view to the call catalogue, then serve the label tool on the chosen view.
cd "$(dirname "$0")/.."
while ! grep -q "montages done" data/cluster.out 2>/dev/null; do
  pgrep -f "orcacalls.cluster" >/dev/null || pgrep -f "scripts/(embed|cluster).sh" >/dev/null || { echo "clustering is not running and did not finish"; exit 1; }
  sleep 60
done
for f in data/clusters_*.parquet; do
  v=$(basename "$f" .parquet); v=${v#clusters_}
  case "$v" in *preview*|aves_leaf|aves_centered) continue;; esac
  nice -n 10 uv run --no-sync python -m orcacalls.catalog match "$v"
done
pkill -f "orcacalls.labelserve" ; sleep 2
exec uv run --no-sync python -m orcacalls.labelserve
