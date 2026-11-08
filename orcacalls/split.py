"""Train/validation/test split by recording site and date, never by clip.

Calls from one encounter are near-duplicates, so a random clip split would leak.
"""
import numpy as np
import pandas as pd

SEED = 0


def split_by_site_date(df: pd.DataFrame, frac=(0.7, 0.15, 0.15)):
    """Assign whole (dataset, date) groups to splits. Returns three sorted id lists."""
    key = df.dataset.astype(str) + "|" + df.utc.astype(str).str[:10]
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
