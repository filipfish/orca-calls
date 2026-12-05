# orca-calls

Tags Southern Resident killer whale calls with their call type (S1, S19, S36 and so on) and makes a
running guess at which pod is vocalising. It listens to the live [Orcasound](https://www.orcasound.net)
hydrophone streams, runs their PODS-AI detector to find resident orca calls, and then classifies each
call.

Right now Orcasound moderators identify call types by ear. The goal is to give them a first guess
they can confirm or correct.

## How well it works

The training labels came from clustering about 13,600 expert-boxed calls from NOAA's DCLDE dataset
and naming the clusters by hand. They are not expert labels, so the held-out F1 in
[reports/eval.md](reports/eval.md) (0.997) is optimistic. The more honest number is
[reports/expert.md](reports/expert.md): 76 reference calls labelled by researchers (SFU call library
and Orcasound reference clips), none of them used in training.

| | Calls | Answers given | Right when answering | Forced best guess |
|---|---|---|---|---|
| All reference calls | 76 | 59% | 91% (41/45) | 72% |

It is weakest on S12, S22 and S44, which it mixes up with S1 and S18. The sample is small (4 to 10
calls per type) and the recordings are clean, so expect lower numbers on noisy live audio.

## Detector speed-up

PODS-AI was trained on 3 s clips zero-padded to 1024 spectrogram frames, so the audio only fills the
first ~300 frames. Upstream interpolates the position embeddings to fit. Feeding just those 300
frames and cropping the position-embedding grid matches full-length inference more closely
(r = 0.986 vs 0.934 for bilinear interpolation, on 40 Orcasound-site calls plus 20 noise windows) and
uses about 4.7x less CPU. See [orcacalls/detector.py](orcacalls/detector.py).

## Running it

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest -m "not slow"        # fast tests
```

| Step | Command | Output |
|---|---|---|
| Download the DCLDE SRKW calls | `scripts/fetch.sh` | `data/clips/`, `data/manifest.parquet` |
| Pitch contours | `uv run python -m orcacalls.contour` | `data/contours.parquet` |
| Embeddings (AVES, Perch 2.0) | `scripts/embed.sh` | `data/emb_*.npy` |
| Cluster and match against the call catalogue | `scripts/cluster.sh` | `data/clusters_<view>.parquet` |
| Name clusters in the browser | `uv run python -m orcacalls.labelserve` (http://127.0.0.1:8790) | `data/labels.json` |
| Train and evaluate | `uv run python -m orcacalls.evaluate` | `models/calltype.joblib`, `reports/eval.md` |
| Check against expert-labelled calls | `uv run python -m orcacalls.expert_check` | `reports/expert.md` |
| Live listener | `scripts/listen.sh` (http://127.0.0.1:8766) | `data/live.sqlite`, `data/live/clips/` |

The full dataset is about 4 GB and is not in the repo. The live listener stays near one CPU core: if
scoring falls behind, it drops the oldest waiting windows instead of queueing them.

Design notes are in [docs/design.md](docs/design.md), and the build log is in
[docs/build-plan.md](docs/build-plan.md).

## Related

[fathom.filip.fish](https://fathom.filip.fish) streams every online Orcasound hydrophone in the
browser, tracks the pitch of each call and compares it to 700 reference calls. The contour code in
`vendor/dsp.js` is shared with it.

## Data and models

- NOAA DCLDE 2027 killer whale annotations and audio, CC BY 4.0.
- Orcasound live hydrophone audio, CC BY-NC-SA 4.0.
- Call reference catalogue: Ford, J.K.B., Deecke, V.B. & Pilkington, J.F. 2026. *Dialects of Killer
  Whales in Coastal Northeastern Pacific Waters: A Catalogue of Call Types* [Interactive call
  library]. https://orca.research.sfu.ca/call-library. Contains information licensed under the Open
  Government Licence – Canada 2.0. Pod usage per call type: `reference/repertoire.csv`.
- Embeddings: Perch 2.0 (Google DeepMind) and AVES (Earth Species Project).
- Detector: PODS-AI (`davethaler/whale-call-detector`, Orcasound, BSD-3-Clause).

Results have not been validated by Orcasound moderators or the Center for Whale Research.

## License

Code is MIT (see [LICENSE](LICENSE)). The data and models listed above keep their own licences.
