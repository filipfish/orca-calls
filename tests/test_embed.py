import numpy as np
import pytest

from orcacalls.embed import call_segment, center_pad


def test_center_pad_short():
    x = np.ones(7, np.float32)
    y = center_pad(x, 15)
    assert len(y) == 15
    assert y[:4].sum() == 0 and y[11:].sum() == 0 and (y[4:11] == 1).all()


def test_center_crop_long():
    x = np.arange(20, dtype=np.float32)
    assert list(center_pad(x, 10)) == list(range(5, 15))


def test_call_segment_normalised():
    sr = 32000
    x = np.zeros(sr * 2, np.float32)
    x[sr // 2: sr] = 0.003
    seg = call_segment(x, sr, 0.5, 1.0)
    assert len(seg) == sr // 2
    assert abs(np.abs(seg).max() - 0.25) < 1e-6


@pytest.mark.slow
@pytest.mark.parametrize("name", ["aves", "perch"])
def test_embed_shape(name):
    from orcacalls.embed import load_embedder
    emb = load_embedder(name)
    rng = np.random.default_rng(0)
    segs = [rng.normal(0, 0.1, int(32000 * d)).astype(np.float32) for d in (0.4, 0.8, 3.0)]
    e = emb(segs)
    assert e.shape[0] == 3 and e.shape[1] >= 512 and np.isfinite(e).all()
    assert np.allclose(e, emb(segs), atol=1e-4)
