# SRKW call-type and pod classifier — design

Date: 2026-11-07
Status: approved 2026-11-08

## Goal

Build the missing layer above existing orca detectors: given a detected Southern
Resident killer whale (SRKW) call, say which stereotyped call type it is
(S1, S2, ... from the Ford catalogue) and, over a bout of calls, which pod(s)
are probably present (J, K, L).

Today OrcaHello moderators type call types and pods by hand, and rarely: of 265
written human notes on Orcasite detections between 2026-10-01 and 2026-11-07,
one named a call type and nine named a pod. No public dataset labels SRKW calls
by type at scale. Producing that labeled set is the core of this project.

## Deliverables

1. **Labeled call dataset**: clipped SRKW calls with call-type labels, provenance
   (provider, site, file, offsets) and label source (cluster-named, reviewed,
   expert-checked).
2. **Call-type classifier** with an explicit "unknown" outcome, plus a model card.
3. **Pod inference** over bouts, with abstention when the evidence is ambiguous.
4. **Live listener** that runs on this Mac against the six Orcasound nodes and
   logs detections with call type and pod guesses locally.
5. **Evaluation report** with honest held-out numbers.

Contributing upstream (pull request to Orcasound, Hugging Face release, preprint)
happens only after the evaluation report exists and the user approves.

## Data sources (verified 2026-11-07)

| Source | What we use | License |
|---|---|---|
| NOAA DCLDE killer whale set, `gs://noaa-passive-bioacoustic/dclde/2027/dclde_2027_killer_whales/` | `Annotations.csv` rows with Ecotype=SRKW, AnnotationLevel=Call, KW_certain=1: about 14,240 calls in 531 audio files (396 WAV, 135 FLAC; 66.5 GB if downloaded whole). Median call 0.73 s. | CC BY 4.0 |
| Orcasound live audio, `s3://audio-orcasound-net/<node>/hls/` | Live listener input only (six nodes: Port Townsend, Sunset Bay, Andrews Bay, Orcasound Lab, Bush Point, North San Juan Channel) | CC BY-NC-SA 4.0 |
| OrcaHello SRKW detector v1 (Hugging Face `orcasound/orcahello-srkw-detector-v1`) | Stage-one detector in the live listener | OrcaHello RAIL |
| Call catalogue references (Ford; SFU call library) | Anchors for naming clusters | Check terms before redistributing |

Annotations carry no call-type field. They mark where a call is, not which call.

## Architecture

Seven units, each a separate module with one job and a file-based interface, so
any stage can be rerun alone.

### 1. fetch
- Filter `Annotations.csv` to the rows above.
- WAV: read the header, then HTTP range-request only the bytes for each call
  plus 0.5 s padding on each side. FLAC: download whole file, slice, delete.
- Resample to 32 kHz mono, write `data/clips/<id>.wav`, and a manifest
  `data/manifest.parquet` (id, provider, site, source file, offsets, low/high
  frequency box, UTC time).
- Resumable and idempotent. Expected download: a few GB, not 66.5 GB.

### 2. features
Two views of each clip, because neither is trustworthy alone:
- **Pretrained embedding.** Bake-off between Perch 2.0 and an AVES-family model
  on a small subset; keep whichever gives tighter agreement with catalogue
  anchors. Frozen, no fine-tuning at this stage.
- **Contour features.** Extract the pulse-repetition / dominant-frequency contour
  inside the annotation's frequency box, normalise in time, compare with dynamic
  time warping. This mirrors how call types are defined by humans.

### 3. cluster
- UMAP to low dimension, then HDBSCAN. Clips HDBSCAN calls noise stay unlabeled.
- Output `data/clusters.parquet` (clip id, cluster id, membership strength) and
  per-cluster spectrogram montages.

### 4. label tool
A local static web page served from this Mac (not opened automatically) showing,
per cluster: a spectrogram montage, playable clips, and the nearest catalogue
reference. The user can name a cluster, split it, merge it, or reject clips.
Writes `data/labels.json` with who labeled what and how.
After a first naming pass, the tool surfaces the classifier's least confident
clips for review (active learning).

### 5. classifier
- Start with a small head (logistic regression or MLP) on the frozen embedding
  plus contour features. Fine-tune a small CNN on mel spectrograms only if the
  head is clearly not enough.
- Open-set: below a calibrated confidence threshold, output "unknown".
- Only call types with at least 30 labeled examples get a class; the rest fold
  into "unknown".

### 6. pod inference
- A repertoire table mapping call types to clans and pods, built from the
  catalogue literature with a citation per row.
- Over a bout (calls within a short gap), combine call-type evidence into pod
  probabilities. Abstain when the calls seen are shared across pods.

### 7. live listener
- Every few seconds, read each node's `latest.txt`, pull new HLS segments, decode
  with ffmpeg.
- Run OrcaHello v1 on 2 s windows; send positive windows to the call-type
  classifier; aggregate bouts for pod inference.
- Log to local SQLite and a small local status page. Sends nothing anywhere.
- Budget: under one CPU core and under 1 GB RAM sustained.

## Evaluation

- **Splits by site and date, never by random clip.** Calls from one encounter are
  near-duplicates, so random splits would inflate every number.
- Report per-class precision and recall, the confusion matrix, and coverage
  versus abstention rate.
- **Gold set**: a few hundred clips reviewed independently of the cluster labels.
  An expert spot-check (Orcasound moderators or the Center for Whale Research) is
  requested by email; until one happens, results are labeled "not expert-validated".
- **Pod check**: compare bout-level pod guesses with published Center for Whale
  Research encounter records for matching dates and sites, where available.

Targets (to revise after the first clustering pass, not promises):
- At least 10 call types with 30+ labeled examples each.
- Macro-F1 of at least 0.8 on held-out sites for covered types, with abstention
  at or below 30%.

## Constraints

- Hardware: Apple M5, 24 GB RAM, which is nearly full while the Subliminal SMP
  server runs. Never stop or restart that server. Use small batches and memory
  caps; heavy runs go overnight on mains power.
- Python in a project virtualenv; PyTorch with MPS.
- Headless: nothing opens windows or browsers on the user's screen.
- Licensing: any released dataset containing Orcasound audio is CC BY-NC-SA 4.0;
  DCLDE-only derivatives can be CC BY 4.0 with attribution.

## Out of scope

- Training a new orca detector.
- Sending alerts to anyone.
- Ecotypes other than SRKW, except as "not SRKW" negatives if needed.
- Publishing or contacting anyone without the user's go-ahead.

## Risks

- **Clusters may not match call types.** Variants, overlapping calls and noise can
  split or merge types. Mitigation: two feature views, manual split/merge, and
  contour-based checks.
- **Catalogue access.** The SFU call library is a JavaScript app; audio export is
  unverified. Fallback: published catalogue spectrograms as visual anchors.
- **No expert on hand.** The user is not a bioacoustician. Mitigation: gold set,
  expert email, and clear "not validated" labels until checked.
- **Domain shift.** DCLDE is mostly Canadian sites; the live listener runs on
  Orcasound nodes. Orcasound Lab and Bush Point clips in DCLDE (about 1,500 calls)
  serve as the shift test.

## Changes made during the build (2026-11-08)

- **Embeddings are centered per recording before clustering.** Raw AVES embeddings grouped calls
  by recording site (41 of 65 preview clusters were over 90% one site). HDBSCAN uses leaf
  selection so clusters stay call-type sized.
- **Catalogue matching uses embeddings, not contours.** Leave-one-out on the SFU catalogue:
  AVES top-1 57%, top-3 81%; contour DTW top-1 11%, top-3 26%. Across sources (Orcasound clips
  against SFU samples) AVES reaches top-1 61%, top-3 74%.
- **Repertoire source.** reference/repertoire.csv comes from Ford, Deecke & Pilkington (2026),
  SFU call library (Open Government Licence – Canada 2.0): 30 call types with the pods recorded
  using each.
- **Live detector is PODS-AI, not OrcaHello v1.** PODS-AI (Orcasound, BSD-3-Clause) separates
  residents from transients and humpbacks, and its licence permits modification. OrcaHello's
  RAIL licence forbids derivatives and its loader is separate source code. PODS-AI runs on 3 s
  windows with the position-embedding grid cropped to the 300 audio frames it was trained on
  (r = 0.986 with full-length inference at 4.7x less CPU; Orcasound's interpolation: r = 0.934).
- **Splits are stratified by call type** across site/date groups (StratifiedGroupKFold), so
  every type can reach train, validation and test.
