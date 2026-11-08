"""Match clusters to the Orcasound digital version of the Ford (1987) SRKW call catalogue.

The catalogue clips (data/catalog/*.mp3, from orcasound.net, no license stated) stay local.
    python -m orcacalls.catalog prepare      decode clips and extract their pitch contours
    python -m orcacalls.catalog match VIEW   write data/catalog_matches_<view>.json
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from .contour import contour_dtw, extract_contours

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CAT = DATA / "catalog"
SR = 32000
HIGHPASS = butter(4, 400, "highpass", fs=32000, output="sos")
SPECTROGRAMS = "https://orcasound.net/data/product/SRKW/call-catalog/no-narration_flac+mp3+ogg+spectrograms/spectrogram-pngs/"


def type_name(filename: str) -> str:
    """'FO-S06-L.mp3' -> 'S6'."""
    m = re.match(r"FO-S0*(\d+)", Path(filename).name)
    if not m:
        raise ValueError(filename)
    return f"S{m.group(1)}"


def match_cluster(member_contours: list, refs: dict, k: int = 3) -> list:
    """Rank catalogue types by median DTW (semitones) to the cluster's member contours.
    The tracker sometimes locks onto the second harmonic, so each reference is also
    tried one octave down and up."""
    scores = []
    for t, ref in refs.items():
        d = float(np.median([min(contour_dtw(c, ref + o) for o in (-12, 0, 12)) for c in member_contours]))
        scores.append({"type": t, "dtw": round(d, 2)})
    return sorted(scores, key=lambda s: s["dtw"])[:k]


def prepare() -> None:
    items, meta = [], []
    for mp3 in sorted(CAT.glob("FO-*.mp3")):
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp3), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                           capture_output=True, check=True)
        x = sosfiltfilt(HIGHPASS, np.frombuffer(r.stdout, np.float32)).astype(np.float32)
        wav = mp3.with_suffix(".wav")
        sf.write(wav, x, SR, subtype="FLOAT")
        # The tracker learns the background from what precedes the call. Silence would leave it
        # locked onto old-tape hum, so it hears the clip twice and is read on the third copy.
        rep = mp3.with_suffix(".x3.wav")
        sf.write(rep, np.concatenate([x, x, x]), SR, subtype="FLOAT")
        n = len(x) / SR
        items.append((mp3.stem, str(rep), 2 * n + 0.02, 3 * n - 0.05))
        meta.append({"file": mp3.stem, "type": type_name(mp3.name), "duration": round(n, 3),
                     "spectrogram": f"catalog/{mp3.stem}.png", "source_spectrogram": SPECTROGRAMS + mp3.stem + ".png"})
    render_pngs()
    cont = extract_contours(items)
    for m in meta:
        c = cont.get(m["file"])
        m["contour"] = c["contour"] if c else None
    (CAT / "catalog.json").write_text(json.dumps(meta, indent=1))
    print(f"{sum(m['contour'] is not None for m in meta)} of {len(meta)} catalogue calls have a contour")


def render_pngs() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .cluster import draw_spec
    for wav in sorted(CAT.glob("FO-*.wav")):
        if wav.name.endswith(".x3.wav"):
            continue
        x, sr = sf.read(wav, dtype="float32")
        fig, ax = plt.subplots(figsize=(2.4, 1.3), facecolor="#0b0d10")
        draw_spec(ax, x, sr)
        fig.subplots_adjust(0, 0, 1, 1)
        fig.savefig(wav.with_suffix(".png"), dpi=80, facecolor=fig.get_facecolor())
        plt.close(fig)


def match(view: str, per_cluster: int = 40) -> None:
    cat = [m for m in json.loads((CAT / "catalog.json").read_text()) if m["contour"]]
    refs = {m["file"]: np.array(m["contour"]) for m in cat}
    types = {m["file"]: m["type"] for m in cat}
    cl = pd.read_parquet(DATA / f"clusters_{view}.parquet")
    cont = pd.read_parquet(DATA / "contours.parquet").set_index("id").contour
    out = {}
    for c, g in cl[cl.cluster >= 0].sort_values("strength", ascending=False).groupby("cluster"):
        members = [np.array(cont[i]) for i in g.id.head(per_cluster) if i in cont.index]
        if members:
            ranked = match_cluster(members, refs, k=len(refs))
            seen, top = set(), []
            for r in ranked:  # best file per catalogue type
                if types[r["type"]] not in seen:
                    seen.add(types[r["type"]])
                    top.append({"type": types[r["type"]], "file": r["type"], "dtw": r["dtw"]})
            out[str(int(c))] = top[:3]
    (DATA / f"catalog_matches_{view}.json").write_text(json.dumps(out, indent=1))
    print(f"matched {len(out)} clusters for view {view}")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        match(sys.argv[2])
