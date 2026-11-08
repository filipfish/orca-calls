# SRKW Call-Type Classifier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the ~14,000 expert-boxed SRKW calls in the NOAA DCLDE set into a labeled call-type dataset, a call-type classifier with an "unknown" outcome, bout-level pod inference, and a local live listener.

**Architecture:** One Python package (`orcacalls/`) with one module per spec unit. Every stage reads and writes files under `data/` so any stage reruns alone. Pitch contours reuse the Fathom DSP (vendored JavaScript run by Node) so contours match the live page exactly.

**Tech Stack:** Python 3.12 via uv (system Python 3.15 is unsupported by torch/tensorflow), numpy, pandas, pyarrow, soundfile, scikit-learn (HDBSCAN), umap-learn, torch (MPS), tensorflow (Perch), matplotlib (montages), pytest; Node 20+ for contours; ffmpeg for decode/resample.

**Spec:** `docs/superpowers/specs/2026-11-07-srkw-calltype-design.md`

## Global Constraints

- Call rows: `Ecotype == "SRKW"`, `AnnotationLevel == "Call"`, `KW_certain == 1`.
- WAV: range-request only the call plus 0.5 s padding on each side. FLAC: download whole, slice, delete.
- Clips stored as 32 kHz mono 32-bit float WAV (quiet 24-bit sources lose detail at 16-bit) at `data/clips/<id>.wav`; manifest at `data/manifest.parquet`.
- Never stop or restart the Subliminal SMP server. Heavy stages run under `nice -n 10` with `OMP_NUM_THREADS=4`, `torch.set_num_threads(4)`, and peak RSS under 5 GB.
- Headless: nothing opens a window or browser. The label tool binds 127.0.0.1 only.
- Classes need at least 30 labeled examples; the rest fold into "unknown".
- Splits by site and date, never random clips.
- Results are labeled "not expert-validated" until an expert checks them.
- Nothing is sent, published or pushed without the user's go-ahead.

## Review Focus

1. **WAV variants:** WAVE_FORMAT_EXTENSIBLE headers, 24-bit and 32-bit float data, and multichannel files must decode correctly, taking channel 0.
2. **Calls at file edges:** padding that runs before 0 s or past the end of the data chunk must clamp, not crash or read the next chunk.
3. **Interrupted runs:** a killed fetch must resume, skip finished clips and never leave a half-written clip (write to `.part`, then rename).
4. **Short clips vs model windows:** clips shorter than an embedding model's window must be zero-padded centrally, not tiled or rejected.
5. **Duplicate annotations:** the same call annotated twice must produce one clip id.

---

### Task 1: Scaffold, annotations, fetch

**Files:**
- Create: `pyproject.toml`, `orcacalls/__init__.py`, `orcacalls/annotations.py`, `orcacalls/fetch.py`, `scripts/fetch.sh`
- Test: `tests/test_annotations.py`, `tests/test_fetch.py`

**Interfaces:**
- Produces: `load_calls(csv_path: str) -> pd.DataFrame` with columns `id, soundfile, provider, dataset, t0, t1, flo, fhi, utc`; `call_id(soundfile: str, t0: float) -> str` = `"c" + sha1(f"{soundfile}|{t0:.3f}")[:12]`.
- Produces: `parse_wav_header(buf: bytes) -> WavInfo(fmt, channels, rate, bits, data_offset, data_size)`; `byte_span(info, t0, t1) -> (start, end, clip_t0)` clamped to the data chunk and aligned to frames.
- Produces: `data/manifest.parquet` (load_calls columns + `clip_t0, clip_t1, path`), `data/clips/<id>.wav`.

- [ ] **Step 1: Failing tests.** `test_call_id_stable` (same input same id, 13 chars, starts with "c"); `test_filter` on a 5-row fixture CSV keeps only the SRKW/Call/KW_certain=1 rows and dedupes a duplicated row; `test_header_pcm16`, `test_header_extensible_24bit` (build headers with `struct`); `test_span_clamps_start` (t0=0.2 gives start == data_offset); `test_span_clamps_end`; `test_span_frame_aligned` ((start - data_offset) % block_align == 0).
- [ ] **Step 2:** `uv run pytest -q` fails on imports.
- [ ] **Step 3: Implement.** Proper CSV parsing via pandas. Object paths from the GCS JSON listing (cached at `data/objects.json`). WAV: 64 KiB header read, range GET, decode with numpy (int16/int24/int32/float32), channel 0, resample to 32 kHz with ffmpeg via stdin. FLAC: grouped by file, download to `data/tmp/`, slice with soundfile, delete. 8 concurrent workers, 4 retries with backoff. Skip ids whose clip exists; write `.part` then rename. Log progress lines `done/total, GB, rate` to `data/fetch.log`.
- [ ] **Step 4:** `uv run pytest -q` passes; `uv run python -m orcacalls.fetch --limit 20` writes 20 playable clips and a 20-row manifest.
- [ ] **Step 5:** Commit, then launch the full fetch in tmux session `orca` via `scripts/fetch.sh`.

### Task 2: Contours

**Files:**
- Create: `vendor/dsp.js` (copied from `~/Documents/fathom/js/dsp.js`, source noted at top), `tools/contours.mjs`, `orcacalls/contour.py`
- Test: `tests/test_contour.py`

**Interfaces:**
- Consumes: manifest, clips.
- Produces: `data/contours.parquet` (`id, contour: list[float] len 40 in semitones re 1 kHz, fmed, tonal, strength`); `contour_dtw(a, b) -> float` (band 6, same as Fathom).

- [ ] **Step 1: Failing test.** `test_rising_sweep` synthesises a 0.8 s pulsed sweep 1→2 kHz at 32 kHz; contour[-1] - contour[0] is between 10 and 14 semitones. `test_dtw_identity` is 0 for identical arrays.
- [ ] **Step 2:** run, fails.
- [ ] **Step 3: Implement.** `tools/contours.mjs` reads a list of `(path, call_start, call_end)` from stdin as JSON lines, resamples to 48 kHz via ffmpeg, calls `contourOf` inside the expert boundaries, writes JSON lines. Python batches 500 clips per Node process.
- [ ] **Step 4:** tests pass; full run over all clips.
- [ ] **Step 5:** commit.

### Task 3: Embeddings bake-off

**Files:**
- Create: `orcacalls/embed.py`
- Test: `tests/test_embed.py`

**Interfaces:**
- Produces: `data/emb_perch.npy`, `data/emb_aves.npy` (float32, row order = `data/emb_ids.json`).
- Produces: `center_pad(x: np.ndarray, n: int) -> np.ndarray`.

- [ ] **Step 1: Failing tests.** `test_center_pad` (0.7 s into 5 s: original sits in the middle, zeros either side, length exact); `test_long_clip_center_crop`; `test_embed_shape` on 3 synthetic clips per model returns `(3, D)` finite values.
- [ ] **Step 2:** fails.
- [ ] **Step 3: Implement.** Perch 2.0 (5 s at 32 kHz) and an AVES-family model (16 kHz, resample in-process, mean-pool frames). Batches of 32, 4 threads, MPS where it works. If a model cannot be obtained without an account, record that in the commit message and continue with the other.
- [ ] **Step 4:** tests pass; full run.
- [ ] **Step 5:** commit.

### Task 4: Cluster and montages

**Files:**
- Create: `orcacalls/cluster.py`
- Test: `tests/test_cluster.py`

**Interfaces:**
- Produces: `data/clusters_<view>.parquet` (`id, cluster, strength`) for views `perch`, `aves`, `contour`, `perch+contour`; `data/montages/<view>/<cluster>.png`; `data/bakeoff.json`.

- [ ] **Step 1: Failing tests.** `test_blobs` (three Gaussian blobs in 64-D recover three clusters with ARI > 0.9); `test_noise_is_minus_one`.
- [ ] **Step 2:** fails.
- [ ] **Step 3: Implement.** UMAP to 10-D (n_neighbors 30, min_dist 0, cosine), HDBSCAN (min_cluster_size 25). Contour view uses a precomputed DTW distance matrix on a 4,000-clip sample, then assigns the rest to the nearest medoid. Bake-off score per view: fraction of clustered clips, plus contour agreement (median within-cluster contour DTW / median between-cluster DTW, lower is better). Montage = 24 spectrograms per cluster, 300 Hz to 12 kHz log axis.
- [ ] **Step 4:** tests pass; full run; `bakeoff.json` names the chosen view.
- [ ] **Step 5:** commit.

### Task 5: Label tool

**Files:**
- Create: `orcacalls/labelserve.py`, `labeltool/index.html`, `labeltool/app.js`
- Test: `tests/test_labelserve.py`

**Interfaces:**
- Consumes: chosen clusters, montages, clips.
- Produces: `data/labels.json` = `{"clusters": {cid: {"name", "by", "at"}}, "clips": {id: {"label", "source": "cluster"|"reviewed"|"rejected", "by", "at"}}, "ops": [...]}`.

- [ ] **Step 1: Failing tests.** `test_name_cluster` (POST name; every member clip gets source "cluster"); `test_reject_clip`; `test_split` (split cluster into two lists gives two new ids); `test_merge`; `test_atomic_write` (file is valid JSON after each op).
- [ ] **Step 2:** fails.
- [ ] **Step 3: Implement.** Stdlib `http.server` on 127.0.0.1:8790, static page in the Fathom visual style, cluster list with montage, playable clips, name field, split by click-select, merge by drag, reject per clip. Writes are tmp-then-rename. Not opened automatically.
- [ ] **Step 4:** tests pass; serve and load the page headless, screenshot one cluster.
- [ ] **Step 5:** commit. **Stop here until the user names clusters.**

### Task 6: Classifier and evaluation

**Files:** Create `orcacalls/split.py`, `orcacalls/classifier.py`, `orcacalls/evaluate.py`; Test `tests/test_split.py`, `tests/test_classifier.py`

**Interfaces:**
- Produces: `split_by_site_date(df) -> (train_ids, val_ids, test_ids)` with no `(dataset, date)` group in two splits; `models/calltype.joblib`; `predict(features) -> (label, prob)` returning `"unknown"` below threshold; `reports/eval.md`.

- [ ] **Step 1: Failing tests.** `test_no_group_leak`; `test_min_examples` (a class with 29 examples is mapped to unknown); `test_open_set` (a far-away point predicts unknown).
- [ ] **Step 2:** fails.
- [ ] **Step 3: Implement.** Logistic regression on standardised chosen embedding plus contour (40 values). Threshold chosen on validation so abstention ≤ 30%. Report per-class precision/recall, confusion matrix, coverage vs abstention, Orcasound-site shift test, and the "not expert-validated" banner.
- [ ] **Step 4:** tests pass; report written.
- [ ] **Step 5:** commit; active-learning queue (100 least-confident clips) added to the label tool.

### Task 7: Pod inference

**Files:** Create `data/repertoire.csv` (`call_type, clan, pods, citation`), `orcacalls/pods.py`; Test `tests/test_pods.py`

**Interfaces:**
- Produces: `bouts(events, gap_s=300) -> list[list[event]]`; `pod_guess(bout) -> {"J": p, "K": p, "L": p, "abstain": bool}`.

- [ ] **Step 1: Failing tests.** `test_bout_gap`; `test_j_only_types` give J highest; `test_shared_types_abstain`.
- [ ] **Step 2–4:** implement (multiplicative evidence over repertoire rows, abstain when max p < 0.6), pass.
- [ ] **Step 5:** commit.

### Task 8: Live listener

**Files:** Create `orcacalls/listener.py`, `orcacalls/orcahello.py`; Test `tests/test_listener.py`

**Interfaces:**
- Produces: `data/live.sqlite` table `events(node, utc, label, score, clip, call_type, prob, pods)`; status page on 127.0.0.1:8766. Detector: PODS-AI on 3 s windows (see spec, Changes made during the build).

- [ ] **Step 1: Failing tests.** `test_parse_m3u8` (segment list from a fixture); `test_new_segments_only`; `test_window_2s`.
- [ ] **Step 2–4:** implement (poll every 10 s, ffmpeg decode, OrcaHello v1 on 2 s windows, classifier on positives, bouts to pods), pass. Measure sustained CPU < 1 core and RSS < 1 GB over 10 minutes.
- [ ] **Step 5:** commit.
