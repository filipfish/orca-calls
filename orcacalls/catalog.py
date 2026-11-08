"""Match clusters to reference SRKW call catalogues.

Two sources, both kept local under data/:
- SFU: Ford, J.K.B., Deecke, V.B. & Pilkington, J.F. 2026. Dialects of Killer Whales in Coastal
  Northeastern Pacific Waters: A Catalogue of Call Types [Interactive call library].
  https://orca.research.sfu.ca/call-library. Contains information licensed under the Open
  Government Licence - Canada 2.0. Samples carry call type and pods.
- Orcasound: digital version of the Ford (1987) catalogue clips, orcasound.net (no licence stated,
  never redistributed).

    python -m orcacalls.catalog prepare      decode clips, render spectrograms, extract contours,
                                             write reference/repertoire.csv
    python -m orcacalls.catalog match VIEW   write data/catalog_matches_<view>.json
"""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from .contour import extract_contours

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CAT = DATA / "catalog"
SR = 32000
HIGHPASS = butter(4, 400, "highpass", fs=32000, output="sos")


def type_name(filename: str) -> str:
    """'FO-S06-L.mp3' -> 'S6'."""
    m = re.match(r"FO-S0*(\d+)", Path(filename).name)
    if not m:
        raise ValueError(filename)
    return f"S{m.group(1)}"


def norm_type(t: str) -> str:
    """'S02iii' -> 'S2iii', 'S01' -> 'S1'."""
    m = re.match(r"S0*(\d+)([iv]*)$", t)
    if not m:
        raise ValueError(t)
    return f"S{m.group(1)}{m.group(2)}"


def repertoire_rows(calls: list) -> list:
    """One row per call type with the union of pods across SFU samples."""
    agg = {}
    for c in calls:
        t = norm_type(c["call_type"])
        a = agg.setdefault(t, {"clan": c.get("clan"), "pods": set(), "samples": 0})
        a["pods"].update(c.get("pod") or [])
        a["samples"] += 1
    key = lambda t: (int(re.match(r"S(\d+)", t).group(1)), t)
    return [{"call_type": t, "clan": agg[t]["clan"], "pods": " ".join(sorted(agg[t]["pods"])),
             "samples": agg[t]["samples"], "source": "SFU"} for t in sorted(agg, key=key)]


def _sources() -> list:
    """(id, source, type, pods, mp3 path) for every reference clip."""
    refs = [(mp3.stem, "Orcasound", type_name(mp3.name), "", mp3) for mp3 in sorted(CAT.glob("FO-*.mp3"))]
    sfu = DATA / "catalog_sfu"
    if (sfu / "southern_resident.json").exists():
        calls = json.loads((sfu / "southern_resident.json").read_text().replace("NaN", "null"))["calls"]
        for c in calls:
            mp3 = sfu / f"{c['filename']}-{c['sample']}.mp3"
            if mp3.exists():
                rid = "SFU-" + re.sub(r"[^A-Za-z0-9-]", "", f"{c['filename']}-{c['sample']}")
                refs.append((rid, "SFU", norm_type(c["call_type"]), " ".join(c.get("pod") or []), mp3))
        write_repertoire(calls)
    return refs


def write_repertoire(calls: list) -> None:
    out = ROOT / "reference" / "repertoire.csv"
    out.parent.mkdir(exist_ok=True)
    rows = repertoire_rows(calls)
    with open(out, "w", newline="") as f:
        f.write("# Southern Resident call types and the pods recorded using them.\n")
        f.write("# Source: Ford, J.K.B., Deecke, V.B. & Pilkington, J.F. 2026. Dialects of Killer Whales in Coastal\n")
        f.write("# Northeastern Pacific Waters: A Catalogue of Call Types [Interactive call library].\n")
        f.write("# https://orca.research.sfu.ca/call-library (retrieved 2026-11-08).\n")
        f.write("# Contains information licensed under the Open Government Licence - Canada 2.0.\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _unit_centered(E: np.ndarray) -> np.ndarray:
    X = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    X = X - X.mean(0)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def match_embeddings(members: np.ndarray, refs: np.ndarray, types: list, k: int = 3,
                     domain: np.ndarray | None = None) -> list:
    """Cosine similarity of the cluster's mean (unit, domain-centred) embedding to each reference;
    the best reference per call type. Leave-one-out on the SFU catalogue with AVES: top-1 57%, top-3 81%
    (pitch-contour DTW: 11% and 26%).

    domain: embeddings of the whole recording set the members come from. Members are centred on
    its mean. A cluster is mostly one call type, so centring it on its own mean would cancel the
    shared signal that identifies it (the old behaviour: the mean vector had norm ~0.03)."""
    R = _unit_centered(refs)
    D = np.asarray(domain if domain is not None else members, np.float64)
    mu = (D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)).mean(0)
    M = members / (np.linalg.norm(members, axis=1, keepdims=True) + 1e-12) - mu
    M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
    c = M.mean(0)
    c /= np.linalg.norm(c) + 1e-12
    sim = R @ c
    best = {}
    for i in np.argsort(-sim):
        best.setdefault(types[i], (float(sim[i]), i))
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:k]
    return [{"type": t, "ref": int(i), "sim": round(v, 3)} for t, (v, i) in ranked]


def loo_top1(D: np.ndarray, types: list) -> float:
    """Leave-one-out nearest-neighbour accuracy by call type from a distance matrix,
    over references whose type has at least one other example."""
    D = np.array(D, float)
    np.fill_diagonal(D, np.inf)
    t = np.array(types)
    rows = [i for i in range(len(t)) if (t == t[i]).sum() > 1]
    return float(np.mean([t[D[i].argmin()] == t[i] for i in rows])) if rows else 0.0


def view_identifies_types(view: str) -> float:
    """How well a clustering view's own features identify SFU catalogue calls (leave-one-out
    top-1). The neutral yardstick for choosing a view: catalogue labels are independent of
    every view, unlike contour tightness or coverage."""
    meta = json.loads((CAT / "catalog.json").read_text())
    sfu = [i for i, m in enumerate(meta) if m["source"] == "SFU" and m["contour"]]
    types = [meta[i]["type"] for i in sfu]
    C = np.array([meta[i]["contour"] for i in sfu], float)
    if view == "contour":
        from .cluster import dtw_to_many
        return loo_top1(np.stack([dtw_to_many(c, C) for c in C]), types)
    name, _, extra = view.partition("+")
    E = embed_refs(name)[sfu]
    if not extra:
        X = _unit_centered(E)
        return loo_top1(1 - X @ X.T, types)
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    Ez = StandardScaler().fit_transform(PCA(min(50, len(E) - 1), random_state=0).fit_transform(E))
    X = np.hstack([Ez, StandardScaler().fit_transform(C)])
    return loo_top1(np.linalg.norm(X[:, None] - X[None], axis=-1), types)


def embed_refs(name: str) -> np.ndarray:
    """Embeddings of every reference clip in catalog.json order (cached)."""
    from .embed import call_segment, load_embedder
    meta = json.loads((CAT / "catalog.json").read_text())
    out = CAT / f"emb_{name}.npy"
    if out.exists() and len(np.load(out)) == len(meta):
        return np.load(out)
    emb, segs = load_embedder(name), []
    for m in meta:
        x, sr = sf.read(CAT / f"{m['file']}.wav", dtype="float32")
        segs.append(call_segment(x, sr, 0, len(x) / sr))
    E = np.concatenate([emb(segs[i:i + 8]) for i in range(0, len(segs), 8)])
    np.save(out, E)
    return E


def prepare() -> None:
    items, meta = [], []
    for rid, source, ctype, pods, mp3 in _sources():
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp3), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                           capture_output=True, check=True)
        x = sosfiltfilt(HIGHPASS, np.frombuffer(r.stdout, np.float32)).astype(np.float32)
        wav = CAT / f"{rid}.wav"
        sf.write(wav, x, SR, subtype="FLOAT")
        if mp3.parent != CAT:
            (CAT / f"{rid}.mp3").write_bytes(mp3.read_bytes())
        # The tracker learns the background from what precedes the call. Silence would leave it
        # locked onto old-tape hum, so it hears the clip twice and is read on the third copy.
        rep = CAT / f"{rid}.x3.wav"
        sf.write(rep, np.concatenate([x, x, x]), SR, subtype="FLOAT")
        n = len(x) / SR
        items.append((rid, str(rep), 2 * n + 0.02, 3 * n - 0.05))
        meta.append({"file": rid, "source": source, "type": ctype, "pods": pods, "duration": round(n, 3),
                     "spectrogram": f"catalog/{rid}.png"})
    render_pngs()
    cont = extract_contours(items)
    for m in meta:
        c = cont.get(m["file"])
        m["contour"] = c["contour"] if c else None
    (CAT / "catalog.json").write_text(json.dumps(meta, indent=1))
    print(f"{sum(m['contour'] is not None for m in meta)} of {len(meta)} reference calls have a contour")


def render_pngs() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .cluster import draw_spec
    for wav in sorted(CAT.glob("*.wav")):
        if wav.name.endswith(".x3.wav"):
            continue
        x, sr = sf.read(wav, dtype="float32")
        fig, ax = plt.subplots(figsize=(2.4, 1.3), facecolor="#0b0d10")
        draw_spec(ax, x, sr)
        fig.subplots_adjust(0, 0, 1, 1)
        fig.savefig(wav.with_suffix(".png"), dpi=80, facecolor=fig.get_facecolor())
        plt.close(fig)


def match(view: str, per_cluster: int = 60) -> None:
    """Top-3 catalogue types per cluster from embeddings (Perch if available, else AVES)."""
    meta = json.loads((CAT / "catalog.json").read_text())
    name = "perch" if (DATA / "emb_perch.npy").exists() else "aves"
    R = embed_refs(name)
    types = [m["type"] for m in meta]
    ids = json.loads((DATA / "emb_ids.json").read_text())
    E = np.load(DATA / f"emb_{name}.npy")
    pos = {i: k for k, i in enumerate(ids)}
    cl = pd.read_parquet(DATA / f"clusters_{view}.parquet")
    out = {}
    for c, g in cl[cl.cluster >= 0].sort_values("strength", ascending=False).groupby("cluster"):
        rows = [pos[i] for i in g.id.head(per_cluster) if i in pos]
        if rows:
            top = match_embeddings(E[rows], R, types, k=3, domain=E)
            out[str(int(c))] = [{"type": t["type"], "file": meta[t["ref"]]["file"], "pods": meta[t["ref"]]["pods"],
                                 "sim": t["sim"]} for t in top]
    (DATA / f"catalog_matches_{view}.json").write_text(json.dumps({"model": name, "clusters": out}, indent=1))
    print(f"matched {len(out)} clusters for view {view} using {name}")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        match(sys.argv[2])
