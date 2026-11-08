import sqlite3

import numpy as np

from orcacalls.listener import DropQueue, NodeState, open_db, parse_m3u8, save_event, windows

M3U8 = """#EXTM3U
#EXT-X-VERSION:3
#EXT-X-MEDIA-SEQUENCE:0
#EXT-X-TARGETDURATION:11
#EXTINF:10.0054,
live000.ts
#EXTINF:10.0054,
live001.ts
#EXTINF:9.9841,
live002.ts
"""


def test_parse_m3u8():
    segs = parse_m3u8(M3U8)
    assert [s.name for s in segs] == ["live000.ts", "live001.ts", "live002.ts"]
    assert segs[0].offset == 0 and abs(segs[2].offset - 20.0108) < 1e-6
    assert abs(segs[2].duration - 9.9841) < 1e-9


def test_new_segments_only():
    st = NodeState("rpi_bush_point")
    first = st.new_segments("1794124818", parse_m3u8(M3U8))
    assert [s.name for s in first] == ["live002.ts"]  # no backfill on start
    more = parse_m3u8(M3U8 + "#EXTINF:10.0,\nlive003.ts\n#EXTINF:10.0,\nlive004.ts\n")
    assert [s.name for s in st.new_segments("1794124818", more)] == ["live003.ts", "live004.ts"]
    assert st.new_segments("1794124818", more) == []
    # stream restarted: new folder, start from its latest segment again
    assert [s.name for s in st.new_segments("1794200000", parse_m3u8(M3U8))] == ["live002.ts"]


def test_windows_carry_remainder():
    sr = 16000
    st = NodeState("n")
    w1 = windows(st, np.ones(int(7.5 * sr), np.float32), sr, t_start=100.0, win_s=3.0)
    assert [t for t, _ in w1] == [100.0, 103.0] and all(len(w) == 3 * sr for _, w in w1)
    w2 = windows(st, np.ones(int(2.5 * sr), np.float32), sr, t_start=107.5, win_s=3.0)
    assert [t for t, _ in w2] == [106.0] and len(st.carry) == sr * 1


def test_drop_queue_keeps_newest_and_counts():
    q = DropQueue(maxsize=3)
    for i in range(5):
        q.put(i)
    assert q.dropped == 2 and [q.get() for _ in range(3)] == [2, 3, 4]


def test_save_event(tmp_path):
    db = open_db(tmp_path / "live.sqlite")
    save_event(db, node="rpi_bush_point", utc=1794124818.5, label="resident", score=0.93,
               clip="data/live/clips/x.wav", call_type=None, prob=None, pods=None)
    rows = sqlite3.connect(tmp_path / "live.sqlite").execute("select node, label, score, call_type from events").fetchall()
    assert rows == [("rpi_bush_point", "resident", 0.93, None)]


SLIDING = """#EXTM3U
#EXT-X-TARGETDURATION:10
#EXT-X-MEDIA-SEQUENCE:1148
#EXTINF:10.0053,
#EXT-X-PROGRAM-DATE-TIME:2026-11-08T03:11:34.831-0800
live1148.ts
#EXTINF:10.0053,
live1149.ts
"""


def test_sliding_playlist_uses_sequence_and_clock():
    segs = parse_m3u8(SLIDING)
    assert segs[0].utc == 1794136294.831  # 2026-11-08T11:11:34.831Z
    assert abs(segs[1].utc - (1794136294.831 + 10.0053)) < 1e-6
    # without a clock tag, the media sequence still places segments after the stream start
    plain = parse_m3u8(SLIDING.replace("#EXT-X-PROGRAM-DATE-TIME:2026-11-08T03:11:34.831-0800\n", ""))
    assert plain[0].utc is None and abs(plain[0].offset - 1148 * 10.0053) < 1e-6


def test_confirmer_needs_two_hits_in_a_minute():
    from orcacalls.listener import Confirmer
    c = Confirmer(window_s=60, min_hits=2)
    assert c.add("n", "resident", 0.0, "a") == []
    assert c.add("n", "resident", 90.0, "b") == []  # first hit expired
    assert c.add("n", "resident", 120.0, "c") == ["b", "c"]  # both released together
    assert c.add("n", "resident", 125.0, "d") == ["d"]  # already confirmed: released at once
    assert c.add("n", "transient", 126.0, "e") == []  # classes and nodes are counted separately
    assert c.add("m", "resident", 126.0, "f") == []


def test_live_centring_matches_training():
    # Training subtracts each recording's mean call embedding (global mean below 5 calls),
    # so live calls must be centred on the node's recent calls the same way.
    import numpy as np

    from orcacalls.cluster import center_by_group
    from orcacalls.listener import LiveCentre
    rng = np.random.default_rng(0)
    glob = rng.normal(0, 1, 8)
    calls = rng.normal(0, 1, (7, 8)) + 5.0
    lc = LiveCentre(glob, min_size=5, keep=50)
    out = [lc("node", e) for e in calls]
    assert np.allclose(out[0], calls[0] - glob)                 # too few calls yet: global mean
    assert np.allclose(out[6], calls[6] - calls[:7].mean(0))     # enough: the node's own mean
    want = center_by_group(calls, np.zeros(7), min_size=5)[6]
    assert np.allclose(out[6], want, atol=1e-5)
    assert np.allclose(lc("other", calls[0]), calls[0] - glob)   # nodes are independent
