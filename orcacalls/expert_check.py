"""Score the trained call-type model on expert-labelled reference calls it never saw.

The model's own test split uses labels that came from embedding clusters, so it mostly measures
how well the classifier reproduces the clustering. The SFU call library (Ford, Deecke &
Pilkington 2026) and the Orcasound reference clips are labelled by researchers, which makes them
the only independent check available. Each catalogue source is centred as one recording.
"""
import json
from collections import Counter

import joblib
import numpy as np

from .catalog import CAT, norm_type
from .cluster import center_by_group
from .evaluate import ROOT

UNKNOWN = "unknown"


def score(model, X: np.ndarray, truth: np.ndarray) -> dict:
    """Coverage and accuracy when the model answers, plus forced top-1 accuracy."""
    lab, _ = model.predict(X)
    lab = np.array([str(x) for x in lab])
    k, _, _ = model.scores(X)
    forced = np.array([str(model.classes[j]) for j in k])
    ans = lab != UNKNOWN
    return {"n": int(len(truth)), "answered": float(ans.mean()) if len(truth) else 0.0,
            "right_when_answering": float((lab[ans] == truth[ans]).mean()) if ans.any() else None,
            "right_answered": int((lab[ans] == truth[ans]).sum()), "n_answered": int(ans.sum()),
            "forced_top1": float((forced == truth).mean()) if len(truth) else None,
            "per_type": {t: [int((forced[truth == t] == t).sum()), int((truth == t).sum())] for t in sorted(set(truth))},
            "confusions": [[a, b, n] for (a, b), n in Counter(
                (a, b) for a, b in zip(truth, forced) if a != b).most_common(8)]}


def main() -> None:
    model = joblib.load(ROOT / "models" / "calltype.joblib")
    meta = json.loads((CAT / "catalog.json").read_text())
    R = np.load(CAT / "emb_perch.npy")
    src = np.array([m["source"] for m in meta])
    truth = np.array([norm_type(m["type"]) for m in meta])
    C = np.stack([np.array(m["contour"]) if m.get("contour") else np.zeros(40) for m in meta])
    X = np.hstack([center_by_group(R, src), C]).astype(np.float32)
    known = np.isin(truth, [str(c) for c in model.classes])
    res = {s: score(model, X[known & (src == s)], truth[known & (src == s)]) for s in ("SFU", "Orcasound")}
    res["all"] = score(model, X[known], truth[known])
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "expert.json").write_text(json.dumps(res, indent=1))
    lines = ["# Expert-labelled check", "",
             "Model scored on reference calls labelled by researchers (SFU call library, Ford, Deecke & "
             "Pilkington 2026, OGL-Canada 2.0; Orcasound reference clips). None were used in training. "
             "Small sample: 4-10 calls per type, clean recordings.", "",
             "| Source | Calls | Answered | Right when answering | Forced top-1 |", "|---|---|---|---|---|"]
    for s in ("SFU", "Orcasound", "all"):
        r = res[s]
        rwa = f"{r['right_when_answering']:.0%} ({r['right_answered']}/{r['n_answered']})" if r["n_answered"] else "-"
        lines.append(f"| {s} | {r['n']} | {r['answered']:.0%} | {rwa} | {r['forced_top1']:.0%} |")
    lines += ["", "| Type | Forced top-1 right |", "|---|---|"]
    lines += [f"| {t} | {a}/{b} |" for t, (a, b) in res["all"]["per_type"].items()]
    lines += ["", "Most common confusions (expert label -> model): " +
              ", ".join(f"{a} -> {b} ({n})" for a, b, n in res["all"]["confusions"])]
    (out / "expert.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
