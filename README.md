# orca-calls

Call-type and pod classification for Southern Resident killer whales (SRKW), built on top of
existing orca detectors. Design: `docs/superpowers/specs/2026-11-07-srkw-calltype-design.md`.
Plan: `docs/superpowers/plans/2026-11-08-srkw-calltype.md`.

## Pipeline

| Stage | Command | Output |
|---|---|---|
| Fetch 13,629 expert-boxed SRKW calls (NOAA DCLDE) | `scripts/fetch.sh` | `data/clips/`, `data/manifest.parquet` |
| Pitch contours (Fathom tracker) | `uv run python -m orcacalls.contour` | `data/contours.parquet` |
| Embeddings | `scripts/embed.sh` (AVES, Perch 2.0) | `data/emb_*.npy` |
| Cluster + catalogue match | `scripts/cluster.sh` | `data/clusters_<view>.parquet`, montages, `data/bakeoff.json` |
| Name clusters | `uv run python -m orcacalls.labelserve` → http://127.0.0.1:8790 | `data/labels.json` |
| Train + evaluate | `uv run python -m orcacalls.evaluate` | `models/calltype.joblib`, `reports/eval.md` |
| Live listener | `scripts/listen.sh` → http://127.0.0.1:8766 | `data/live.sqlite`, `data/live/clips/` |

Use `uv run --no-sync` while long jobs run. Tests: `uv run pytest -m "not slow"`.

## Data and model sources

- NOAA DCLDE 2027 killer whale annotations and audio, CC BY 4.0.
- Orcasound live hydrophone audio, CC BY-NC-SA 4.0.
- Call reference catalogue: Ford, J.K.B., Deecke, V.B. & Pilkington, J.F. 2026. *Dialects of Killer Whales
  in Coastal Northeastern Pacific Waters: A Catalogue of Call Types* [Interactive call library].
  https://orca.research.sfu.ca/call-library. Contains information licensed under the Open Government
  Licence – Canada 2.0. Pod usage per call type: `reference/repertoire.csv`.
- Orcasound digital version of the Ford (1987) catalogue clips (local only; no licence stated).
- Embeddings: Perch 2.0 (Google DeepMind) and AVES (Earth Species Project, `avex`).
- Live detector: PODS-AI (`davethaler/whale-call-detector`, Orcasound, BSD-3-Clause).

Results are not expert-validated until reviewed by Orcasound moderators or the Center for Whale Research.
