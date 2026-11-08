import numpy as np

from orcacalls.classifier import UNKNOWN, calibrate_threshold, train


def data(seed=0, n=60):
    rng = np.random.default_rng(seed)
    centers = {"S1": np.zeros(8), "S2i": np.full(8, 4.0), "S4": np.r_[np.full(4, 4.0), np.zeros(4)]}
    X, y = [], []
    for k, c in centers.items():
        X.append(c + rng.normal(0, 0.5, (n, 8)))
        y += [k] * n
    return np.concatenate(X), np.array(y)


def test_min_examples():
    X, y = data()
    X = np.concatenate([X, np.full((29, 8), -4.0)])
    y = np.concatenate([y, ["S7"] * 29])
    m = train(X, y, min_examples=30)
    assert "S7" not in m.classes and set(m.classes) == {"S1", "S2i", "S4"}


def test_predicts_known_classes():
    X, y = data()
    m = train(X, y)
    Xt, yt = data(seed=1, n=20)
    pred, prob = m.predict(Xt)
    assert (pred == yt).mean() > 0.95 and prob.shape == (len(Xt),)


def test_open_set():
    X, y = data()
    m = train(X, y)
    pred, _ = m.predict(np.full((1, 8), 40.0))
    assert pred[0] == UNKNOWN


def test_calibrated_abstention_cap():
    X, y = data()
    m = train(X, y)
    Xv, yv = data(seed=2, n=30)
    Xv = Xv + np.random.default_rng(3).normal(0, 1.0, Xv.shape)  # noisier validation set
    calibrate_threshold(m, Xv, yv, max_abstain=0.3)
    pred, _ = m.predict(Xv)
    assert (pred == UNKNOWN).mean() <= 0.3 + 1e-9
