import numpy as np

from orcacalls.catalog import type_name


def test_type_name():
    assert type_name("FO-S01.mp3") == "S1"
    assert type_name("FO-S06-L.mp3") == "S6"
    assert type_name("FO-S35-R-a.mp3") == "S35"
    assert type_name("FO-S22-b.mp3") == "S22"


def test_norm_type():
    from orcacalls.catalog import norm_type
    assert norm_type("S01") == "S1"
    assert norm_type("S02iii") == "S2iii"
    assert norm_type("S37ii") == "S37ii"
    assert norm_type("S10") == "S10"


def test_repertoire_rows(tmp_path):
    from orcacalls.catalog import repertoire_rows
    calls = [{"call_type": "S01", "clan": "J", "pod": ["J", "L"]},
             {"call_type": "S01", "clan": "J", "pod": ["J"]},
             {"call_type": "S19", "clan": "J", "pod": ["L"]}]
    rows = repertoire_rows(calls)
    assert rows == [
        {"call_type": "S1", "clan": "J", "pods": "J L", "samples": 2, "source": "SFU"},
        {"call_type": "S19", "clan": "J", "pods": "L", "samples": 1, "source": "SFU"},
    ]


def test_match_embeddings_best_per_type():
    from orcacalls.catalog import match_embeddings
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 16), rng.normal(0, 1, 16)
    refs = np.stack([a, a + 0.1, b, -a])
    types = ["S1", "S1", "S16", "S19"]
    members = np.stack([a + rng.normal(0, 0.05, 16) for _ in range(5)])
    m = match_embeddings(members, refs, types, k=3)
    assert [x["type"] for x in m][0] == "S1" and len(m) == 3
    assert len({x["type"] for x in m}) == 3
    assert m[0]["sim"] > m[1]["sim"]


def test_loo_top1_from_distances():
    from orcacalls.catalog import loo_top1
    types = ["S1", "S1", "S16", "S16", "S19"]
    D = np.array([[0, 1, 5, 5, 5],
                  [1, 0, 5, 5, 5],
                  [5, 5, 0, 1, 5],
                  [5, 5, 9, 0, 0.5],   # nearest to the S16 at row 3 is the S19: a miss
                  [5, 5, 5, 0.5, 0]], float)
    # S19 has no partner and is skipped; 3 of 4 scored rows hit
    assert loo_top1(D, types) == 0.75
