from orcacalls.pods import bouts, load_repertoire, pod_guess

REP = {"S1": {"J", "L"}, "S2i": {"J"}, "S3": {"J"}, "S4": {"J"}, "S10": {"J", "K", "L"},
       "S16": {"K", "L"}, "S19": {"L"}}


def ev(t, call, p=0.9):
    return {"t": t, "call_type": call, "prob": p}


def test_bout_gap():
    evs = [ev(0, "S1"), ev(100, "S1"), ev(500, "S1"), ev(700, "S1"), ev(1300, "S1")]
    b = bouts(evs, gap_s=300)
    assert [len(x) for x in b] == [2, 2, 1]


def test_j_only_types():
    g = pod_guess([ev(0, "S2i"), ev(10, "S3"), ev(20, "S4"), ev(30, "S1")], REP)
    assert g["J"] > 0.8 and g["J"] > g["K"] and g["J"] > g["L"] and not g["abstain"]


def test_shared_types_abstain():
    g = pod_guess([ev(t, "S10") for t in range(0, 200, 10)], REP)
    assert g["abstain"]


def test_unknown_and_low_confidence_ignored():
    g = pod_guess([ev(0, "unknown"), ev(5, "S99"), ev(9, "S19", p=0.1)], REP)
    assert g["abstain"] and g["L"] < 0.2


def test_two_pods_present():
    g = pod_guess([ev(0, "S2i"), ev(5, "S3"), ev(9, "S19"), ev(12, "S19", 0.95)], REP)
    assert g["J"] > 0.8 and g["L"] > 0.8 and g["K"] < 0.5


def test_load_repertoire_from_reference():
    rep = load_repertoire()
    assert rep["S1"] == {"J", "L"} and rep["S19"] == {"L"} and rep["S16"] == {"K", "L"}
