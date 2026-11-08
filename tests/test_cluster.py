import numpy as np
from sklearn.metrics import adjusted_rand_score

from orcacalls.cluster import cluster_matrix, dtw_to_many
from orcacalls.contour import contour_dtw


def blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1, (3, 64))
    X = np.concatenate([c + rng.normal(0, 0.05, (200, 64)) for c in centers])
    y = np.repeat([0, 1, 2], 200)
    return X, y


def test_blobs():
    X, y = blobs()
    labels, strength = cluster_matrix(X, min_cluster_size=25)
    keep = labels >= 0
    assert keep.mean() > 0.9
    assert adjusted_rand_score(y[keep], labels[keep]) > 0.9
    assert strength.shape == labels.shape and (strength[keep] > 0).all()


def test_noise_is_minus_one():
    X, y = blobs()
    rng = np.random.default_rng(1)
    # fewer stray points than min_cluster_size: they must not be absorbed into real clusters
    noise = rng.uniform(-20, 20, (15, 64))
    labels, _ = cluster_matrix(np.concatenate([X, noise]), min_cluster_size=25)
    assert (labels[-15:] == -1).mean() > 0.8
    assert (labels[:-15] >= 0).mean() > 0.9


def test_dtw_to_many_matches_scalar():
    rng = np.random.default_rng(2)
    q = np.cumsum(rng.normal(0, 1, 40))
    R = np.cumsum(rng.normal(0, 1, (5, 40)), axis=1)
    d = dtw_to_many(q, R)
    assert np.allclose(d, [contour_dtw(q, r) for r in R])


def test_center_by_group_removes_recording_offset():
    from orcacalls.cluster import center_by_group
    rng = np.random.default_rng(3)
    calls = rng.normal(0, 1, (2, 16))
    # two recordings with very different backgrounds, each containing both call types
    X = np.concatenate([calls[[0, 1, 0, 1, 0, 1]] + 50, calls[[0, 1, 0, 1, 0, 1]] - 50])
    groups = np.repeat(["a.wav", "b.wav"], 6)
    Xc = center_by_group(X, groups, min_size=5)
    assert np.allclose(Xc[0], Xc[6]) and np.allclose(Xc[1], Xc[7])
    # tiny recordings fall back to the global mean
    Xs = center_by_group(X[:8], np.array(["a"] * 6 + ["z"] * 2), min_size=5)
    assert np.allclose(Xs[6:], X[6:8] - X[:8].mean(0))
