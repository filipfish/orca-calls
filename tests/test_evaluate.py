import numpy as np
import pandas as pd

from orcacalls.evaluate import report_markdown, run


def fake(n_per=80, seed=0):
    rng = np.random.default_rng(seed)
    rows, X = [], []
    for ci, c in enumerate(["S1", "S2i", "S4"]):
        for k in range(n_per):
            day, site = k % 8, ["A", "B", "orcasound_lab"][k % 3]
            rows.append({"id": f"{c}-{k}", "dataset": site, "utc": f"2020-02-{day + 1:02d} 01:00:00", "label": c})
            X.append(np.eye(6)[ci] * 3 + rng.normal(0, 0.6, 6))
    return pd.DataFrame(rows), np.array(X)


def test_run_reports_held_out_numbers():
    df, X = fake()
    model, res = run(df, X)
    assert set(res["per_class"]) == {"S1", "S2i", "S4"}
    assert res["test_calls"] > 0 and 0 <= res["abstention"] <= 0.3 + 1e-9
    assert res["macro_f1_covered"] > 0.9
    md = report_markdown(res)
    assert "not expert-validated" in md and "| S1 |" in md and "Confusion" in md
