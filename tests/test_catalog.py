import numpy as np

from orcacalls.catalog import match_cluster, type_name


def test_type_name():
    assert type_name("FO-S01.mp3") == "S1"
    assert type_name("FO-S06-L.mp3") == "S6"
    assert type_name("FO-S35-R-a.mp3") == "S35"
    assert type_name("FO-S22-b.mp3") == "S22"


def test_match_ranks_closest_reference_first():
    ramp = np.linspace(0, 12, 40)
    refs = {"S1": ramp, "S16": -ramp, "S19": np.zeros(40)}
    members = [ramp + 0.2, ramp - 0.3, ramp + np.random.default_rng(0).normal(0, 0.2, 40)]
    m = match_cluster(members, refs, k=3)
    assert [x["type"] for x in m] == ["S1", "S19", "S16"]
    assert m[0]["dtw"] < 0.5


def test_match_tolerates_octave_errors():
    shape = np.sin(np.linspace(0, 3, 40)) * 4
    refs = {"S16": shape + 12, "S1": np.linspace(-6, 6, 40)}  # reference traced an octave high
    m = match_cluster([shape, shape + 0.3], refs, k=2)
    assert m[0]["type"] == "S16" and m[0]["dtw"] < 0.5
