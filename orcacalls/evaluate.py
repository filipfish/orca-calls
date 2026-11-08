"""Train the call-type classifier on named clips and write an honest held-out report.

    python -m orcacalls.evaluate
reads data/labels.json, the chosen view's embedding (centered per recording) and contours;
writes models/calltype.joblib and reports/eval.md.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from .classifier import UNKNOWN, calibrate_threshold, train
from .split import split_by_site_date

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ORCASOUND_SITES = ("orcasound_lab", "bush_point", "port_townsend")


def run(df: pd.DataFrame, X: np.ndarray):
    """df: id, dataset, utc, label (row-aligned with X). Returns (model, results)."""
    tr, va, te = split_by_site_date(df)
    pos = pd.Series(range(len(df)), index=df.id)
    y = df.label.to_numpy()
    itr, iva, ite = (pos[s].to_numpy() for s in (tr, va, te))
    model = calibrate_threshold(train(X[itr], y[itr]), X[iva], y[iva])
    pred, prob = model.predict(X[ite])
    yt = y[ite]
    known = np.isin(yt, model.classes)
    cover = (pred != UNKNOWN) & known
    p, r, f, n = precision_recall_fscore_support(yt[cover], pred[cover], labels=model.classes, zero_division=0)
    site = df.dataset.to_numpy()[ite]
    shift = cover & np.isin(np.char.lower(site.astype(str)), ORCASOUND_SITES)
    res = {
        "classes": model.classes, "dropped": model.info["dropped"],
        "train_calls": len(itr), "val_calls": len(iva), "test_calls": int(len(ite)),
        "abstention": float((pred[known] == UNKNOWN).mean()) if known.any() else 1.0,
        "macro_f1_covered": float(f1_score(yt[cover], pred[cover], average="macro", zero_division=0)) if cover.any() else 0.0,
        "threshold": model.threshold, "radius_scale": model.radius_scale,
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "n": int(n[i])}
                      for i, c in enumerate(model.classes)},
        "confusion": confusion_matrix(yt[cover], pred[cover], labels=model.classes).tolist() if cover.any() else [],
        "orcasound_sites": {"n": int(shift.sum()),
                            "accuracy": float((yt[shift] == pred[shift]).mean()) if shift.any() else None},
    }
    return model, res


def report_markdown(res: dict) -> str:
    L = ["# Call-type classifier evaluation", "",
         "**Status: not expert-validated.** Labels come from named clusters, not from an expert.", "",
         f"Split by site and date: {res['train_calls']} train, {res['val_calls']} validation, "
         f"{res['test_calls']} test calls.", "",
         f"- Macro-F1 on covered test calls: **{res['macro_f1_covered']:.3f}** (target 0.8)",
         f"- Abstention on known types: **{res['abstention']:.1%}** (cap 30%)",
         f"- Orcasound-site test calls: {res['orcasound_sites']['n']}, accuracy "
         f"{res['orcasound_sites']['accuracy'] if res['orcasound_sites']['accuracy'] is None else round(res['orcasound_sites']['accuracy'], 3)}",
         f"- Types with fewer than 30 examples (folded into unknown): {', '.join(res['dropped']) or 'none'}", "",
         "| Type | Precision | Recall | F1 | Test n |", "|---|---|---|---|---|"]
    for c, v in res["per_class"].items():
        L.append(f"| {c} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} | {v['n']} |")
    L += ["", "## Confusion (rows true, columns predicted)", "", "| | " + " | ".join(res["classes"]) + " |",
          "|---" * (len(res["classes"]) + 1) + "|"]
    for c, row in zip(res["classes"], res["confusion"]):
        L.append(f"| {c} | " + " | ".join(map(str, row)) + " |")
    return "\n".join(L) + "\n"


def load_features(ids: list, view: str) -> np.ndarray:
    """Chosen embedding (centered per recording) plus the 40-point contour."""
    from .cluster import center_by_group
    m = pd.read_parquet(DATA / "manifest.parquet").set_index("id")
    all_ids = json.loads((DATA / "emb_ids.json").read_text())
    name = view.split("+")[0] if view != "contour" else "perch"
    E = center_by_group(np.load(DATA / f"emb_{name}.npy"), m.loc[all_ids].soundfile.to_numpy())
    E = pd.DataFrame(E, index=all_ids).loc[ids].to_numpy()
    C = pd.read_parquet(DATA / "contours.parquet").set_index("id").contour
    Cm = np.stack([C[i] if i in C.index else np.zeros(40) for i in ids])
    return np.hstack([E, Cm]).astype(np.float32)


def write_review_queue(model, labels: dict, n: int = 100) -> None:
    """The n unlabeled calls the classifier is least sure about, for the label tool."""
    ids = json.loads((DATA / "emb_ids.json").read_text())
    done = {i for i, v in labels["clips"].items() if v.get("source") in ("reviewed", "rejected", "cluster")}
    todo = [i for i in ids if i not in done]
    if not todo:
        return
    k, p, rel = model.scores(load_features(todo, labels["view"]))
    order = np.argsort(p)[:n]
    queue = [{"id": todo[j], "guess": model.classes[k[j]], "prob": float(p[j])} for j in order]
    (DATA / "review.json").write_text(json.dumps(queue))


def main() -> None:
    labels = json.loads((DATA / "labels.json").read_text())
    named = {i: v["label"] for i, v in labels["clips"].items() if v.get("label")}
    m = pd.read_parquet(DATA / "manifest.parquet").set_index("id").loc[list(named)].reset_index()
    m["label"] = m.id.map(named)
    X = load_features(list(m.id), labels["view"])
    model, res = run(m, X)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "calltype.joblib")
    (ROOT / "reports" / "eval.md").write_text(report_markdown(res))
    (ROOT / "reports" / "eval.json").write_text(json.dumps(res, indent=1))
    write_review_queue(model, labels)
    print(report_markdown(res))


if __name__ == "__main__":
    main()
