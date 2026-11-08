"""Pitch contours of each call via Fathom's tracker (vendor/dsp.js, run with Node).

    python -m orcacalls.contour [--workers 4]
writes data/contours.parquet: id, contour (40 semitones re 1 kHz), fmed, fmin, fmax, tonal, strength.
"""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "contours.mjs"
BATCH = 500


def extract_contours(items: list[tuple[str, str, float, float]]) -> dict:
    """items: (id, wav path, call start s, call end s). Returns id -> dict or None."""
    payload = "".join(json.dumps({"id": i, "path": p, "a": a, "b": b}) + "\n" for i, p, a, b in items)
    r = subprocess.run(["node", str(TOOL)], input=payload, capture_output=True, text=True, check=True)
    out = {}
    for line in r.stdout.splitlines():
        d = json.loads(line)
        out[d.pop("id")] = d if d.get("contour") else None
    return out


def contour_dtw(a, b, band: int = 6) -> float:
    """Banded DTW, mean absolute semitone difference along the best path (matches dsp.js dtw)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    L = np.zeros((n + 1, m + 1))
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            c = abs(a[i - 1] - b[j - 1])
            best, ln = D[i - 1, j - 1], L[i - 1, j - 1]
            if D[i - 1, j] < best:
                best, ln = D[i - 1, j], L[i - 1, j]
            if D[i, j - 1] < best:
                best, ln = D[i, j - 1], L[i, j - 1]
            D[i, j], L[i, j] = best + c, ln + 1
    return float(D[n, m] / L[n, m])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    m = pd.read_parquet(ROOT / "data" / "manifest.parquet")
    items = [(r.id, str(ROOT / r.path), r.t0 - r.clip_t0, r.t1 - r.clip_t0) for r in m.itertuples()]
    batches = [items[i:i + BATCH] for i in range(0, len(items), BATCH)]
    res = {}
    with ThreadPoolExecutor(a.workers) as pool:
        for k, part in enumerate(pool.map(extract_contours, batches)):
            res.update(part)
            print(f"contours {min((k + 1) * BATCH, len(items))}/{len(items)}", flush=True)
    rows = [{"id": i, **v} for i, v in res.items() if v]
    df = pd.DataFrame(rows)[["id", "contour", "fmed", "fmin", "fmax", "tonal", "strength"]]
    df.to_parquet(ROOT / "data" / "contours.parquet", index=False)
    print(f"{len(df)} of {len(items)} calls have a contour", flush=True)


if __name__ == "__main__":
    main()
