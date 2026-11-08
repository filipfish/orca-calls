import json

import pandas as pd
import pytest

from orcacalls.labelserve import Labels


@pytest.fixture
def labels(tmp_path):
    clusters = pd.DataFrame({"id": [f"c{i}" for i in range(9)],
                             "cluster": [0, 0, 0, 1, 1, 1, 2, 2, -1],
                             "strength": [0.9] * 9})
    return Labels.create(tmp_path / "labels.json", clusters, view="perch")


def test_name_cluster(labels):
    labels.name_cluster(0, "S1", by="filip")
    for i in ("c0", "c1", "c2"):
        assert labels.data["clips"][i] == {**labels.data["clips"][i], "label": "S1", "source": "cluster"}
    assert labels.data["clusters"]["0"]["name"] == "S1"
    assert "c3" not in labels.data["clips"]


def test_reject_clip(labels):
    labels.name_cluster(0, "S1", by="filip")
    labels.reject("c1", by="filip")
    assert labels.data["clips"]["c1"]["source"] == "rejected"
    assert labels.data["clips"]["c1"]["label"] is None
    assert "c1" not in labels.data["members"]["0"]


def test_split(labels):
    labels.name_cluster(1, "S2i", by="filip")
    new = labels.split(1, ["c5"], by="filip")
    assert labels.data["members"][str(new)] == ["c5"]
    assert labels.data["members"]["1"] == ["c3", "c4"]
    assert "c5" not in labels.data["clips"]  # moved clips lose the cluster name
    assert new not in (0, 1, 2)


def test_merge(labels):
    labels.name_cluster(1, "S4", by="filip")
    labels.merge(1, 2, by="filip")
    assert "2" not in labels.data["members"]
    assert labels.data["members"]["1"] == ["c3", "c4", "c5", "c6", "c7"]
    assert labels.data["clips"]["c7"]["label"] == "S4"


def test_atomic_write_and_reload(labels, tmp_path):
    labels.name_cluster(0, "S1", by="filip")
    labels.split(0, ["c0"], by="filip")
    d = json.loads((tmp_path / "labels.json").read_text())
    assert d["clusters"]["0"]["name"] == "S1" and len(d["ops"]) == 2
    again = Labels.load(tmp_path / "labels.json")
    assert again.data == labels.data
    assert not list(tmp_path.glob("*.tmp"))


def test_review_labels_single_clips(labels):
    labels.name_cluster(0, "S1", by="filip")
    labels.review(["c1", "c8"], "S3", by="filip")
    assert labels.data["clips"]["c1"] == {**labels.data["clips"]["c1"], "label": "S3", "source": "reviewed"}
    assert labels.data["clips"]["c8"]["label"] == "S3"
    # renaming the cluster later must not overwrite a reviewed clip
    labels.name_cluster(0, "S2i", by="filip")
    assert labels.data["clips"]["c1"]["label"] == "S3" and labels.data["clips"]["c0"]["label"] == "S2i"


def test_playable_wav_boosts_quiet_clip(tmp_path):
    import io

    import numpy as np
    import soundfile as sf

    from orcacalls.labelserve import playable_wav
    sr = 32000
    tt = np.arange(sr) / sr
    quiet = 0.01 * np.sin(2 * np.pi * 2000 * tt) + 0.05 * np.sin(2 * np.pi * 20 * tt)  # call + rumble
    f = tmp_path / "q.wav"
    sf.write(f, quiet.astype(np.float32), sr, subtype="FLOAT")
    y, ysr = sf.read(io.BytesIO(playable_wav(f)))
    assert ysr == sr and 0.6 < np.abs(y).max() <= 0.71
    spec = np.abs(np.fft.rfft(y))
    assert spec[2000] > 20 * spec[20]  # the call, not the rumble, is what got loud


def test_playable_wav_silence(tmp_path):
    import io

    import numpy as np
    import soundfile as sf

    from orcacalls.labelserve import playable_wav
    f = tmp_path / "z.wav"
    sf.write(f, np.zeros(3200, np.float32), 32000, subtype="FLOAT")
    y, _ = sf.read(io.BytesIO(playable_wav(f)))
    assert np.abs(y).max() == 0
