"""Group calls into candidate call types: UMAP then HDBSCAN, per feature view.

    python -m orcacalls.cluster
writes data/clusters_<view>.parquet (id, cluster, strength), data/montages/<view>/<cluster>.png
and data/bakeoff.json naming the chosen view.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SR = 32000
CONTOUR_SAMPLE = 4000
SEED = 0


def center_by_group(X: np.ndarray, groups: np.ndarray, min_size: int = 5) -> np.ndarray:
    """Subtract each recording's mean vector so clusters follow the call, not the site.
    Recordings with fewer than min_size calls use the global mean instead."""
    X = np.asarray(X, np.float64)
    out, glob = X.copy(), X.mean(0)
    for g in np.unique(groups):
        i = groups == g
        out[i] -= X[i].mean(0) if i.sum() >= min_size else glob
    return out.astype(np.float32)


def cluster_matrix(X: np.ndarray, metric: str = "cosine", min_cluster_size: int = 25,
                   precomputed: bool = False, selection: str = "eom"):
    """UMAP to 10-D then HDBSCAN. Returns (labels with -1 = noise, membership strength).
    selection="leaf" picks the finest stable clusters (call types) over the largest ones."""
    import umap
    from sklearn.cluster import HDBSCAN
    reducer = umap.UMAP(n_components=10, n_neighbors=30, min_dist=0.0,
                        metric="precomputed" if precomputed else metric, random_state=SEED)
    Z = reducer.fit_transform(X)
    hd = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=10,
                 cluster_selection_method=selection).fit(Z)
    labels, strength = hd.labels_.astype(int), hd.probabilities_.astype(np.float32)
    return drop_outliers(X, labels, strength, metric, precomputed)


def drop_outliers(X, labels, strength, metric="cosine", precomputed=False, k=3.0):
    """UMAP pulls stray points into the nearest cluster. Re-check membership in the
    original space: a member farther from its cluster centre (medoid when precomputed)
    than median + k * MAD of that cluster becomes noise."""
    labels, strength = labels.copy(), strength.copy()
    if not precomputed and metric == "cosine":
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    for c in set(labels) - {-1}:
        idx = np.where(labels == c)[0]
        if precomputed:
            sub = X[np.ix_(idx, idx)]
            d = sub[sub.sum(1).argmin()]
        else:
            d = np.linalg.norm(X[idx] - X[idx].mean(0), axis=1)
        med = np.median(d)
        mad = 1.4826 * np.median(np.abs(d - med)) + 1e-12
        out = idx[d > med + k * mad]
        labels[out], strength[out] = -1, 0.0
    return labels, strength


def dtw_to_many(q: np.ndarray, R: np.ndarray, band: int = 6) -> np.ndarray:
    """Banded DTW (mean |semitone| along best path) from q to every row of R at once."""
    n, m, k = len(q), R.shape[1], len(R)
    D = np.full((n + 1, m + 1, k), np.inf)
    L = np.zeros((n + 1, m + 1, k))
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            c = np.abs(q[i - 1] - R[:, j - 1])
            cand = np.stack([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
            lens = np.stack([L[i - 1, j - 1], L[i - 1, j], L[i, j - 1]])
            # ties resolve to the first option, matching the scalar version
            pick = np.argmin(cand, axis=0)
            D[i, j] = cand[pick, np.arange(k)] + c
            L[i, j] = lens[pick, np.arange(k)] + 1
    return D[n, m] / L[n, m]


def dtw_matrix(C: np.ndarray) -> np.ndarray:
    M = np.stack([dtw_to_many(c, C) for c in C])
    return np.minimum(M, M.T)


def contour_view(cont: pd.DataFrame):
    """Cluster a sample on DTW distance, then assign the rest to the nearest medoid."""
    C = np.stack(cont.contour.to_numpy()).astype(float)
    rng = np.random.default_rng(SEED)
    sample = np.sort(rng.choice(len(C), min(CONTOUR_SAMPLE, len(C)), replace=False))
    M = dtw_matrix(C[sample])
    lab_s, str_s = cluster_matrix(M, precomputed=True, selection="leaf")
    labels = np.full(len(C), -1)
    strength = np.zeros(len(C), np.float32)
    labels[sample], strength[sample] = lab_s, str_s
    medoids, radius = {}, {}
    for c in set(lab_s) - {-1}:
        idx = np.where(lab_s == c)[0]
        sub = M[np.ix_(idx, idx)]
        medoids[c] = sample[idx[sub.sum(1).argmin()]]
        radius[c] = np.percentile(sub[sub.sum(1).argmin()], 90)
    rest = np.setdiff1d(np.arange(len(C)), sample)
    keys = list(medoids)
    if keys:
        Dm = np.stack([dtw_to_many(C[medoids[c]], C[rest]) for c in keys])
        best = Dm.argmin(0)
        for r, b in zip(rest, best):
            d = Dm[b, np.searchsorted(rest, r)]
            if d <= radius[keys[b]]:
                labels[r], strength[r] = keys[b], float(max(0.0, 1 - d / (radius[keys[b]] + 1e-9)))
    return list(cont.id), labels, strength


def contour_agreement(ids, labels, cont: pd.DataFrame, pairs: int = 4000) -> float:
    """Median within-cluster contour DTW over median between-cluster DTW (lower = tighter)."""
    c = cont.set_index("id").contour
    lab = pd.Series(labels, index=ids)
    lab = lab[(lab >= 0) & lab.index.isin(c.index)]
    if lab.nunique() < 2:
        return 1.0
    rng = np.random.default_rng(SEED)
    idx = lab.index.to_numpy()
    a, b = rng.choice(idx, pairs), rng.choice(idx, pairs)
    from .contour import contour_dtw
    within, between = [], []
    groups = {k: v.index.to_numpy() for k, v in lab.groupby(lab)}
    for x in a[: pairs // 2]:
        y = rng.choice(groups[lab[x]])
        within.append(contour_dtw(c[x], c[y]))
    for x, y in zip(a[pairs // 2:], b[pairs // 2:]):
        if lab[x] != lab[y]:
            between.append(contour_dtw(c[x], c[y]))
    return float(np.median(within) / np.median(between))


def draw_spec(ax, x: np.ndarray, sr: int) -> None:
    """Whitened log-frequency spectrogram (300 Hz to 12 kHz), the style used everywhere in the label tool."""
    from scipy.signal import spectrogram
    f, t, S = spectrogram(x, sr, nperseg=1024, noverlap=896)
    keep = (f >= 300) & (f <= 12000)
    S = 10 * np.log10(S[keep] + 1e-14)
    S = S - np.median(S, axis=1, keepdims=True)  # whiten: remove each band's background level
    ax.pcolormesh(t, f[keep], S, vmin=3, vmax=max(9.0, np.percentile(S, 99.5)), cmap="magma", shading="auto")
    ax.set_yscale("log")
    ax.axis("off")


def montage(view: str, cluster: int, rows: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf
    rows = rows.sort_values("strength", ascending=False).head(24)
    fig, axes = plt.subplots(4, 6, figsize=(12, 6.4), facecolor="#0b0d10")
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), rows.itertuples()):
        x, sr = sf.read(ROOT / r.path, dtype="float32")
        draw_spec(ax, x, sr)
        ax.axvspan(r.t0 - r.clip_t0, r.t1 - r.clip_t0, color="#ff5a28", alpha=0.08)
    fig.suptitle(f"{view} cluster {cluster} ({len(rows)} shown)", color="#f2efe6", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=80, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    m = pd.read_parquet(DATA / "manifest.parquet")
    cont = pd.read_parquet(DATA / "contours.parquet")
    ids = json.loads((DATA / "emb_ids.json").read_text())
    recording = m.set_index("id").loc[ids].soundfile.to_numpy()
    views = {}
    for name in ("aves", "perch"):
        p = DATA / f"emb_{name}.npy"
        if p.exists():
            # raw embeddings cluster by recording site (preview: 41 of 65 AVES clusters were
            # >90% one site), so remove each recording's mean first
            E = center_by_group(np.load(p), recording)
            print(f"clustering {name} {E.shape}", flush=True)
            views[name] = (ids, *cluster_matrix(E, selection="leaf"))
            # embedding + contour: PCA-50 of the embedding beside the contour, same scale
            pos = pd.Series(range(len(ids)), index=ids)
            both = cont[cont.id.isin(pos.index)]
            Ez = StandardScaler().fit_transform(PCA(50, random_state=SEED).fit_transform(E[pos[both.id]]))
            Cz = StandardScaler().fit_transform(np.stack(both.contour.to_numpy()))
            print(f"clustering {name}+contour", flush=True)
            views[f"{name}+contour"] = (list(both.id), *cluster_matrix(np.hstack([Ez, Cz]), metric="euclidean",
                                                                      selection="leaf"))
    print("clustering contour (DTW)", flush=True)
    views["contour"] = contour_view(cont)
    report = {}
    for view, (vids, labels, strength) in views.items():
        df = pd.DataFrame({"id": vids, "cluster": labels, "strength": strength})
        df.to_parquet(DATA / f"clusters_{view}.parquet", index=False)
        cov = float((labels >= 0).mean())
        ratio = contour_agreement(vids, labels, cont)
        from .catalog import view_identifies_types
        ident = view_identifies_types(view)
        # Chosen by how well the view's features identify catalogue calls (independent labels),
        # weighted by coverage. Contour tightness is reported but not scored: it is circular
        # for the contour view itself.
        report[view] = {"clips": len(vids), "clusters": int(labels.max() + 1), "coverage": round(cov, 3),
                        "contour_ratio": round(ratio, 3), "catalogue_top1": round(ident, 3),
                        "score": round(ident * np.sqrt(cov), 3)}
        print(view, report[view], flush=True)
    chosen = max(report, key=lambda v: report[v]["score"])
    (DATA / "bakeoff.json").write_text(json.dumps({"chosen": chosen, "views": report}, indent=1))
    print("chosen view:", chosen, flush=True)
    for view, (vids, labels, strength) in views.items():
        df = pd.DataFrame({"id": vids, "cluster": labels, "strength": strength}).merge(m, on="id")
        for c, g in df[df.cluster >= 0].groupby("cluster"):
            montage(view, int(c), g, DATA / "montages" / view.replace("+", "_") / f"{c:03d}.png")
    print("montages done", flush=True)


if __name__ == "__main__":
    main()
