"""Live listener: follow the Orcasound hydrophone streams, detect whale calls, log them locally.

    python -m orcacalls.listener [--port 8766]

Each node's HLS playlist (10 s AAC segments) is polled every 10 s. New segments are decoded to
16 kHz, cut into 3 s windows and scored by PODS-AI on a single thread. A detection is logged only
when the same node has two positive windows of the same class within 60 s. If scoring falls behind,
the oldest waiting windows are dropped and counted, so CPU stays near one core. Resident
detections are saved as clips; when models/calltype.joblib exists they also get a call type and
a running pod guess. Everything stays on this Mac: data/live.sqlite, data/live/clips/, and a
status page on 127.0.0.1. Audio: Orcasound, CC BY-NC-SA 4.0.
"""
import argparse
import collections
import json
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
S3 = "https://audio-orcasound-net.s3.us-west-2.amazonaws.com"
NODES = {"rpi_port_townsend": "Port Townsend", "rpi_sunset_bay": "Sunset Bay", "rpi_andrews_bay": "Andrews Bay",
         "rpi_orcasound_lab": "Orcasound Lab", "rpi_bush_point": "Bush Point", "rpi_north_sjc": "North San Juan Channel"}
SR = 16000
WIN_S = 3.0
THRESHOLD = 0.5


@dataclass
class Segment:
    name: str
    offset: float  # seconds since the stream folder's start
    duration: float
    utc: float | None = None  # absolute start from EXT-X-PROGRAM-DATE-TIME, when the playlist has it


def parse_m3u8(text: str) -> list:
    """Segments of a live HLS playlist. Handles full playlists (sequence 0) and sliding ones
    (EXT-X-MEDIA-SEQUENCE > 0, often with EXT-X-PROGRAM-DATE-TIME clock tags)."""
    from datetime import datetime
    segs, dur, clock, seq = [], None, None, 0
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#EXT-X-MEDIA-SEQUENCE:"):
            seq = int(line.split(":")[1])
        elif line.startswith("#EXTINF:"):
            dur = float(line[8:].split(",")[0])
        elif line.startswith("#EXT-X-PROGRAM-DATE-TIME:"):
            clock = datetime.fromisoformat(line.split(":", 1)[1]).timestamp()
        elif line and not line.startswith("#") and dur is not None:
            if not segs:
                off = seq * dur
            else:
                off = segs[-1].offset + segs[-1].duration
            if clock is None and segs and segs[-1].utc is not None:
                clock = segs[-1].utc + segs[-1].duration
            segs.append(Segment(line, off, dur, clock))
            dur = clock = None
    return segs


@dataclass
class NodeState:
    node: str
    folder: str | None = None
    seen: set = field(default_factory=set)
    carry: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    carry_t: float | None = None
    last_segment_utc: float | None = None
    windows: int = 0
    errors: int = 0

    def new_segments(self, folder: str, segs: list) -> list:
        if folder != self.folder:  # first poll or stream restart: start live, no backfill
            self.folder, self.seen = folder, {s.name for s in segs[:-1]}
            self.carry, self.carry_t = np.zeros(0, np.float32), None
        new = [s for s in segs if s.name not in self.seen]
        self.seen.update(s.name for s in new)
        return new


def windows(st: NodeState, x: np.ndarray, sr: int, t_start: float, win_s: float = WIN_S) -> list:
    """Append audio starting at t_start (epoch s) and return complete (t, window) pairs."""
    if st.carry_t is None or abs(st.carry_t + len(st.carry) / sr - t_start) > 0.5:
        st.carry, st.carry_t = np.zeros(0, np.float32), t_start
    buf = np.concatenate([st.carry, x.astype(np.float32)])
    n, out = int(win_s * sr), []
    k = 0
    while (k + 1) * n <= len(buf):
        out.append((st.carry_t + k * win_s, buf[k * n:(k + 1) * n]))
        k += 1
    st.carry = buf[k * n:]
    st.carry_t = st.carry_t + k * win_s
    return out


class DropQueue:
    """Bounded queue that drops the oldest item when full (live audio: newest matters)."""

    def __init__(self, maxsize: int):
        self.q = collections.deque()
        self.maxsize, self.dropped = maxsize, 0
        self.cv = threading.Condition()

    def put(self, item) -> None:
        with self.cv:
            if len(self.q) >= self.maxsize:
                self.q.popleft()
                self.dropped += 1
            self.q.append(item)
            self.cv.notify()

    def get(self, timeout: float | None = None):
        with self.cv:
            if not self.q:
                self.cv.wait(timeout)
            return self.q.popleft() if self.q else None

    def __len__(self) -> int:
        return len(self.q)


class Confirmer:
    """Release detections only after min_hits windows of the same class on the same node within
    window_s seconds (the rule Orcasound's PODS-AI uses), so single noisy windows are not logged."""

    def __init__(self, window_s: float = 60, min_hits: int = 2):
        self.window_s, self.min_hits = window_s, min_hits
        self.pending = collections.defaultdict(list)  # (node, label) -> [(t, item, released)]

    def add(self, node: str, label: str, t: float, item) -> list:
        hits = [h for h in self.pending[(node, label)] if t - h[0] <= self.window_s] + [[t, item, False]]
        self.pending[(node, label)] = hits
        if len(hits) < self.min_hits:
            return []
        out = [h[1] for h in hits if not h[2]]
        for h in hits:
            h[2] = True
        return out


def open_db(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("""create table if not exists events (node text, utc real, label text, score real, clip text,
                  call_type text, prob real, pods text)""")
    db.commit()
    return db


def save_event(db, node, utc, label, score, clip, call_type, prob, pods) -> None:
    db.execute("insert into events values (?,?,?,?,?,?,?,?)",
               (node, utc, label, score, clip, call_type, prob, json.dumps(pods) if pods else None))
    db.commit()


def decode(url: str) -> np.ndarray:
    data = requests.get(url, timeout=30).content
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       input=data, capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32)


def poll_node(st: NodeState, q: DropQueue, stop: threading.Event) -> None:
    http = requests.Session()
    while not stop.is_set():
        try:
            folder = http.get(f"{S3}/{st.node}/latest.txt", timeout=15).text.strip()
            segs = parse_m3u8(http.get(f"{S3}/{st.node}/hls/{folder}/live.m3u8", timeout=15).text)
            for s in st.new_segments(folder, segs):
                x = decode(f"{S3}/{st.node}/hls/{folder}/{s.name}")
                t0 = s.utc if s.utc is not None else float(folder) + s.offset
                st.last_segment_utc = t0
                for t, w in windows(st, x, SR, t0):
                    q.put((st.node, t, w))
                    st.windows += 1
        except Exception:  # noqa: BLE001  network hiccups and offline nodes are normal
            st.errors += 1
        stop.wait(10)


class LiveCentre:
    """Per-node centring of live call embeddings, mirroring cluster.center_by_group in training:
    subtract the mean of the node's recent calls, or the global mean while it has fewer than min_size."""

    def __init__(self, glob: np.ndarray, min_size: int = 5, keep: int = 50):
        self.glob, self.min_size = np.asarray(glob, np.float64), min_size
        self.hist = collections.defaultdict(lambda: collections.deque(maxlen=keep))

    def __call__(self, node: str, e: np.ndarray) -> np.ndarray:
        h = self.hist[node]
        h.append(np.asarray(e, np.float64))
        mean = np.mean(h, axis=0) if len(h) >= self.min_size else self.glob
        return (np.asarray(e, np.float64) - mean).astype(np.float32)


class Classifier:
    """Optional second stage, loaded only when a trained call-type model exists."""

    def __init__(self):
        import joblib
        from .embed import call_segment, load_embedder
        from .pods import bouts, load_repertoire, pod_guess
        self.model = joblib.load(ROOT / "models" / "calltype.joblib")
        view = json.loads((DATA / "labels.json").read_text())["view"]
        name = "perch" if view.startswith("perch") or view == "contour" else "aves"
        self.embed = load_embedder(name)
        # training features are centred per recording; live ones are centred per node to match
        self.centre = LiveCentre(np.load(DATA / f"emb_{name}.npy", mmap_mode="r").mean(0))
        self.call_segment, self.bouts, self.pod_guess = call_segment, bouts, pod_guess
        self.rep = load_repertoire()
        self.recent = collections.defaultdict(list)

    def __call__(self, node: str, t: float, w16: np.ndarray, clip: Path):
        from scipy.signal import resample_poly
        from .contour import extract_contours
        x32 = resample_poly(w16, 2, 1).astype(np.float32)
        e = self.embed([self.call_segment(x32, 32000, 0, len(x32) / 32000)])
        c = extract_contours([("w", str(clip), 0.2, WIN_S - 0.2)]).get("w")
        feat = np.hstack([self.centre(node, e[0]), np.array(c["contour"]) if c else np.zeros(40)])[None].astype(np.float32)
        label, prob = self.model.predict(feat)
        ev = {"t": t, "call_type": str(label[0]), "prob": float(prob[0])}
        self.recent[node] = [r for r in self.recent[node] if t - r["t"] <= 300] + [ev]
        return ev["call_type"], ev["prob"], self.pod_guess(self.bouts(self.recent[node])[-1], self.rep)


def score_loop(q: DropQueue, db, stats: dict, stop: threading.Event) -> None:
    from .detector import PodsAIDetector
    det = PodsAIDetector(threads=1)
    ri = det.labels.index("resident")
    clf = Classifier() if (ROOT / "models" / "calltype.joblib").exists() else None
    (DATA / "live" / "clips").mkdir(parents=True, exist_ok=True)
    confirm = Confirmer()
    while not stop.is_set():
        batch = [b for b in (q.get(timeout=1) for _ in range(1)) if b]
        while batch and len(batch) < 8 and len(q):
            batch.append(q.get())
        if not batch:
            continue
        t0 = time.time()
        P = det.scores([w for _, _, w in batch])
        stats["busy_s"] += time.time() - t0
        stats["scored"] += len(batch)
        for (node, t, w), p in zip(batch, P):
            k = int(p.argmax())
            stats["last"][node] = {"t": t, "label": det.labels[k], "p": round(float(p[k]), 3)}
            if det.labels[k] in ("resident", "transient", "humpback") and p[k] >= THRESHOLD:
                for node_, t_, w_, k_, score in confirm.add(node, det.labels[k], t, (node, t, w, k, float(p[k]))):
                    clip = DATA / "live" / "clips" / f"{node_}_{int(t_)}.wav"
                    sf.write(clip, w_, SR, subtype="FLOAT")
                    call_type = prob = pods = None
                    if clf and k_ == ri:
                        try:
                            call_type, prob, pods = clf(node_, t_, w_, clip)
                        except Exception:  # noqa: BLE001
                            pass
                    save_event(db, node_, t_, det.labels[k_], round(score, 4), str(clip.relative_to(ROOT)),
                               call_type, prob, pods)


def status_page(states: dict, q: DropQueue, stats: dict, db) -> str:
    up = max(1.0, time.time() - stats["started"])
    rows = "".join(
        f"<tr><td>{NODES[n]}</td><td>{time.strftime('%H:%M:%S', time.localtime(s.last_segment_utc)) if s.last_segment_utc else '-'}"
        f"</td><td>{s.windows}</td><td>{s.errors}</td><td>{stats['last'].get(n, {}).get('label', '-')}</td></tr>"
        for n, s in states.items())
    ev = db.execute("select node, utc, label, score, call_type, prob from events order by utc desc limit 30").fetchall()
    evrows = "".join(f"<tr><td>{time.strftime('%m-%d %H:%M:%S', time.localtime(u))}</td><td>{NODES.get(n, n)}</td>"
                     f"<td>{lab} {sc:.2f}</td><td>{ct or '-'}{f' {p:.0%}' if p else ''}</td></tr>" for n, u, lab, sc, ct, p in ev)
    produced = sum(s.windows for s in states.values())
    return f"""<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=10><title>Live Listener</title>
<style>body{{background:#0b0d10;color:#f2efe6;font:13px 'Geist Mono',monospace;padding:20px}}td,th{{padding:4px 12px;text-align:left}}
th{{color:#8b919a;font-weight:400}}h1{{font:600 16px Geist,sans-serif}}</style>
<h1>Live Listener</h1><p>scored {stats['scored']} of {produced} windows ({stats['scored'] / max(produced, 1):.0%} coverage),
dropped {q.dropped}, detector busy {stats['busy_s'] / up:.0%} of one core</p>
<table><tr><th>Node</th><th>Last segment</th><th>Windows</th><th>Errors</th><th>Last label</th></tr>{rows}</table>
<h1>Detections</h1><table><tr><th>Time</th><th>Node</th><th>Detector</th><th>Call type</th></tr>{evrows}</table>
<p style=color:#8b919a>Audio: Orcasound hydrophones, CC BY-NC-SA 4.0. Detector: PODS-AI (Orcasound, BSD-3-Clause).</p>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    stop = threading.Event()
    q = DropQueue(maxsize=40)
    db = open_db(DATA / "live.sqlite")
    stats = {"scored": 0, "busy_s": 0.0, "last": {}, "started": time.time()}
    states = {n: NodeState(n) for n in NODES}
    for st in states.values():
        threading.Thread(target=poll_node, args=(st, q, stop), daemon=True).start()
    threading.Thread(target=score_loop, args=(q, db, stats, stop), daemon=True).start()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = status_page(states, q, stats, db).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

    print(f"live listener status on http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
