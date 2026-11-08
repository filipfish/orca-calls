"""Frozen pretrained embeddings of each call (the expert-marked span only).

    python -m orcacalls.embed aves|perch
writes data/emb_<name>.npy (float32, rows in data/emb_ids.json order). Resumable in chunks.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SR = 32000
CHUNK = 1000
THREADS = 4


def center_pad(x: np.ndarray, n: int) -> np.ndarray:
    """Zero-pad x symmetrically to length n, or crop its centre if longer."""
    if len(x) >= n:
        a = (len(x) - n) // 2
        return x[a:a + n].copy()
    out = np.zeros(n, np.float32)
    a = (n - len(x)) // 2
    out[a:a + len(x)] = x
    return out


def call_segment(x: np.ndarray, sr: int, a: float, b: float) -> np.ndarray:
    """The call span [a, b) seconds, peak-normalised to 0.25."""
    seg = x[max(0, int(a * sr)):int(b * sr)].astype(np.float32)
    peak = np.abs(seg).max() if len(seg) else 0
    return seg * (0.25 / peak) if peak > 0 else seg


def load_embedder(name: str):
    """Return f(list of 32 kHz segments) -> (n, D) float32."""
    if name == "aves":
        import torch
        from avex import load_model
        from scipy.signal import resample_poly
        torch.set_num_threads(THREADS)
        model = load_model("esp_aves2_sl_beats_all", device="cpu", return_features_only=True).eval()

        def f(segs):
            out = []
            with torch.no_grad():
                for s in segs:
                    s16 = resample_poly(center_pad(s, max(len(s), SR // 2)), 1, 2).astype(np.float32)
                    out.append(model(torch.from_numpy(s16)[None]).mean(1)[0].numpy())
            return np.stack(out).astype(np.float32)
        return f
    if name == "perch":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(THREADS)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        from perch_hoplite.zoo import model_configs
        model = model_configs.load_model_by_name("perch_v2")

        def f(segs):
            x = np.stack([center_pad(s, 5 * SR) for s in segs])
            return np.asarray(model.batch_embed(x).embeddings).reshape(len(segs), -1).astype(np.float32)
        return f
    raise ValueError(name)


def main(name: str) -> None:
    m = pd.read_parquet(DATA / "manifest.parquet")
    ids = list(m.id)
    (DATA / "emb_ids.json").write_text(json.dumps(ids))
    parts = DATA / f"emb_{name}.parts"
    parts.mkdir(exist_ok=True)
    emb = load_embedder(name)
    batch = 8 if name == "perch" else 1
    for k in range(0, len(m), CHUNK):
        p = parts / f"{k // CHUNK:03d}.npy"
        if p.exists():
            continue
        rows, vecs = m.iloc[k:k + CHUNK], []
        segs = []
        for r in rows.itertuples():
            x, sr = sf.read(ROOT / r.path, dtype="float32")
            segs.append(call_segment(x, sr, r.t0 - r.clip_t0, r.t1 - r.clip_t0))
        for i in range(0, len(segs), batch):
            vecs.append(emb(segs[i:i + batch]))
        np.save(p.with_suffix(".tmp.npy"), np.concatenate(vecs))
        os.replace(p.with_suffix(".tmp.npy"), p)
        print(f"{name} {min(k + CHUNK, len(m))}/{len(m)}", flush=True)
    full = np.concatenate([np.load(parts / f"{i:03d}.npy") for i in range((len(m) + CHUNK - 1) // CHUNK)])
    np.save(DATA / f"emb_{name}.npy", full)
    print(f"{name}: {full.shape}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
