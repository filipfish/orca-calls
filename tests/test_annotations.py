from pathlib import Path

from orcacalls.annotations import call_id, load_calls

FIX = Path(__file__).parent / "fixtures" / "ann.csv"


def test_call_id_stable():
    a = call_id("a.wav", 12.0)
    assert a == call_id("a.wav", 12.0004)
    assert a != call_id("a.wav", 12.1)
    assert len(a) == 13 and a.startswith("c")


def test_filter_and_dedupe():
    df = load_calls(str(FIX))
    assert sorted(df.soundfile) == ["a.wav", "b.flac"]
    assert df.id.is_unique
    row = df[df.soundfile == "a.wav"].iloc[0]
    assert row.t0 == 12.0 and row.t1 == 12.8
    assert row.flo == 500 and row.fhi == 6000
    assert row.provider == "Orcasound" and row.dataset == "Bush"
