#!/bin/bash
# Full DCLDE SRKW clip download. Resumable: rerun to continue after an interruption.
cd "$(dirname "$0")/.."
exec nice -n 10 uv run python -m orcacalls.fetch --csv data/Annotations.csv --workers 16
