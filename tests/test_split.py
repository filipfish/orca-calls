import numpy as np
import pandas as pd

from orcacalls.split import split_by_site_date


def frame(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for site in ("A", "B", "C", "D"):
        for day in range(10):
            for k in range(rng.integers(5, 40)):
                rows.append({"id": f"{site}{day}-{k}", "dataset": site, "utc": f"2020-01-{day + 1:02d} 00:00:00"})
    return pd.DataFrame(rows)


def test_no_group_leak():
    df = frame()
    tr, va, te = split_by_site_date(df)
    group = dict(zip(df.id, df.dataset + df.utc.str[:10]))
    seen = [{group[i] for i in s} for s in (tr, va, te)]
    assert not (seen[0] & seen[1]) and not (seen[0] & seen[2]) and not (seen[1] & seen[2])
    assert len(tr) + len(va) + len(te) == len(df)


def test_split_sizes_and_determinism():
    df = frame()
    tr, va, te = split_by_site_date(df)
    n = len(df)
    assert 0.6 < len(tr) / n < 0.8 and 0.08 < len(va) / n < 0.22 and 0.08 < len(te) / n < 0.22
    assert (tr, va, te) == split_by_site_date(df)


def test_stratified_when_labels_given():
    rng = np.random.default_rng(5)
    rows = []
    for g in range(40):
        lab = ["S1", "S2i", "S4", "S16"][g % 4]
        for k in range(int(rng.integers(5, 200))):
            rows.append({"id": f"g{g}-{k}", "dataset": f"site{g % 5}", "utc": f"2020-03-{g // 5 + 1:02d} 00:00:00",
                         "label": lab})
    df = pd.DataFrame(rows)
    tr, va, te = split_by_site_date(df)
    lab = dict(zip(df.id, df.label))
    for s in (tr, va, te):
        assert {lab[i] for i in s} == {"S1", "S2i", "S4", "S16"}
    assert 0.55 < len(tr) / len(df) < 0.85
