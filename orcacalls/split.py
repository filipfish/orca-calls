"""Train/validation/test split by recording site and date, never by clip.

Calls from one encounter are near-duplicates, so a random clip split would leak.
"""
import numpy as np
import pandas as pd

SEED = 0


def split_by_site_date(df: pd.DataFrame, frac=(0.7, 0.15, 0.15)):
    """Assign whole (dataset, date) groups to splits. Returns three sorted id lists.
    With a label column, groups are spread so each call type reaches every split
    where the data allows (stratified group folds); otherwise a size-balanced greedy split."""
    key = df.dataset.astype(str) + "|" + df.utc.astype(str).str[:10]
    if "label" in df and df.label.nunique() > 1:
        from sklearn.model_selection import StratifiedGroupKFold
        n = max(3, round(1 / min(frac[1], frac[2])))
        folds = list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED)
                     .split(np.zeros(len(df)), df.label.to_numpy(), key.to_numpy()))
        te, va = folds[0][1], folds[1][1]
        split = np.zeros(len(df), int)
        split[va], split[te] = 1, 2
        return tuple(sorted(df.id[split == k]) for k in range(3))
    sizes = df.groupby(key).size()
    groups = sizes.index.to_numpy()
    rng = np.random.default_rng(SEED)
    rng.shuffle(groups)
    target = np.array(frac) * len(df)
    filled = np.zeros(3)
    assign = {}
    # largest groups first so the small ones can even out the proportions
    for g in sorted(groups, key=lambda g: -sizes[g]):
        k = int(np.argmax(target - filled))
        assign[g] = k
        filled[k] += sizes[g]
    split = key.map(assign).to_numpy()
    return tuple(sorted(df.id[split == k]) for k in range(3))
