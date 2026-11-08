"""Local label tool: name, split, merge and reject call clusters.

    python -m orcacalls.labelserve [--view perch] [--port 8790]
Serves http://127.0.0.1:8790 (not opened automatically). Writes data/labels.json.
"""
import argparse
import json
import os
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import io

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class Labels:
    """labels.json: clusters {cid: {name, by, at}}, members {cid: [ids]},
    clips {id: {label, source, by, at}}, ops [...]."""

    def __init__(self, path: Path, data: dict):
        self.path, self.data = Path(path), data

    @classmethod
    def create(cls, path, clusters: pd.DataFrame, view: str) -> "Labels":
        members = {}
        for c, g in clusters[clusters.cluster >= 0].sort_values("strength", ascending=False).groupby("cluster"):
            members[str(int(c))] = sorted(g.id) if g.strength.nunique() == 1 else list(g.id)
        lab = cls(path, {"view": view, "clusters": {}, "members": members, "clips": {}, "ops": []})
        lab.save()
        return lab

    @classmethod
    def load(cls, path) -> "Labels":
        return cls(path, json.loads(Path(path).read_text()))

    def save(self) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        os.replace(tmp, self.path)

    def _op(self, kind: str, by: str, **kw) -> None:
        self.data["ops"].append({"op": kind, "by": by, "at": now(), **kw})
        self.save()

    def _label_members(self, cid: str, by: str) -> None:
        name = self.data["clusters"].get(cid, {}).get("name")
        if not name:
            return
        for i in self.data["members"][cid]:
            cur = self.data["clips"].get(i)
            if cur and cur["source"] in ("reviewed", "rejected"):
                continue
            self.data["clips"][i] = {"label": name, "source": "cluster", "by": by, "at": now()}

    def name_cluster(self, cid, name: str, by: str) -> None:
        cid = str(cid)
        self.data["clusters"][cid] = {"name": name.strip(), "by": by, "at": now()}
        self._label_members(cid, by)
        self._op("name", by, cluster=cid, name=name.strip())

    def reject(self, clip_id: str, by: str) -> None:
        for m in self.data["members"].values():
            if clip_id in m:
                m.remove(clip_id)
        self.data["clips"][clip_id] = {"label": None, "source": "rejected", "by": by, "at": now()}
        self._op("reject", by, clip=clip_id)

    def review(self, ids: list, label: str, by: str) -> None:
        """Label individual clips by hand (active-learning queue). Reviewed labels win over cluster names."""
        for i in ids:
            self.data["clips"][i] = {"label": label.strip(), "source": "reviewed", "by": by, "at": now()}
        self._op("review", by, clips=list(ids), label=label.strip())

    def split(self, cid, ids: list, by: str) -> int:
        cid = str(cid)
        new = max([int(k) for k in self.data["members"]] + [int(k) for k in self.data["clusters"]] + [-1]) + 1
        moved = [i for i in self.data["members"][cid] if i in set(ids)]
        self.data["members"][cid] = [i for i in self.data["members"][cid] if i not in set(moved)]
        self.data["members"][str(new)] = moved
        for i in moved:
            if self.data["clips"].get(i, {}).get("source") == "cluster":
                del self.data["clips"][i]
        self._op("split", by, cluster=cid, new=str(new), clips=moved)
        return new

    VERDICTS = ("same", "junk", "none", "skip", "undo")

    def verdict(self, cid, verdict: str, call_type: str | None, by: str) -> None:
        """Yes/no check of a cluster against its suggested catalogue type.
        same: name the cluster call_type. junk: name it noise. none/skip: leave it unnamed.
        undo: forget the verdict and the cluster name (hand-labelled clips are kept)."""
        cid = str(cid)
        if verdict not in self.VERDICTS:
            raise ValueError(f"unknown verdict {verdict}")
        if verdict == "same" and not (call_type or "").strip():
            raise ValueError("same needs a call type")
        verify = self.data.setdefault("verify", {})
        if verdict == "undo":
            verify.pop(cid, None)
            self.data["clusters"].pop(cid, None)
            for i in self.data["members"].get(cid, []):
                if self.data["clips"].get(i, {}).get("source") == "cluster":
                    del self.data["clips"][i]
            self._op("verdict", by, cluster=cid, verdict="undo")
            return
        verify[cid] = {"verdict": verdict, "type": call_type, "by": by, "at": now()}
        if verdict in ("same", "junk"):
            name = call_type.strip() if verdict == "same" else "noise"
            self.data["clusters"][cid] = {"name": name, "by": by, "at": now()}
            self._label_members(cid, by)
        self._op("verdict", by, cluster=cid, verdict=verdict, type=call_type)

    def merge(self, into, other, by: str) -> None:
        into, other = str(into), str(other)
        self.data["members"][into] += self.data["members"].pop(other)
        self.data["clusters"].pop(other, None)
        self._label_members(into, by)
        self._op("merge", by, into=into, other=other)


def build_state(lab: Labels, manifest: pd.DataFrame) -> dict:
    meta = manifest.set_index("id")
    mpath = DATA / f"catalog_matches_{lab.data['view']}.json"
    matches = json.loads(mpath.read_text()).get("clusters", {}) if mpath.exists() else {}
    cpath = DATA / "catalog" / "catalog.json"
    allcat = json.loads(cpath.read_text()) if cpath.exists() else []
    catalog = [{k: m[k] for k in ("file", "type", "spectrogram", "source", "pods")}
               for m in allcat if m["source"] == "SFU"]
    spec = {m["file"]: m["spectrogram"] for m in allcat}
    # per-call labels typed by hand (these win over the cluster name)
    hand = {i: v["label"] for i, v in lab.data["clips"].items() if v["source"] == "reviewed"}
    clusters = []
    for cid, ids in sorted(lab.data["members"].items(), key=lambda kv: -len(kv[1])):
        if not ids:
            continue
        sites = meta.loc[ids].dataset.value_counts().head(3).to_dict()
        clusters.append({"id": cid, "size": len(ids), "name": lab.data["clusters"].get(cid, {}).get("name"),
                         "catalog": [{**m, "spectrogram": spec.get(m["file"])} for m in matches.get(cid, [])],
                         "verdict": lab.data.get("verify", {}).get(cid),
                         "sites": sites, "montage": f"montages/{lab.data['view'].replace('+', '_')}/{int(cid):03d}.png",
                         "members": [{"id": i, "a": round(meta.t0[i] - meta.clip_t0[i], 3),
                                      "b": round(meta.t1[i] - meta.clip_t0[i], 3),
                                      "site": meta.dataset[i], "utc": meta.utc[i][:16],
                                      "label": hand.get(i)} for i in ids[:60]]})
    review_path = DATA / "review.json"
    if review_path.exists():
        done = {i for i, v in lab.data["clips"].items() if v["source"] in ("reviewed", "rejected")}
        queue = [r for r in json.loads(review_path.read_text()) if r["id"] in meta.index and r["id"] not in done]
        if queue:
            clusters.insert(0, {"id": "review", "size": len(queue), "name": None, "review": True,
                                "sites": meta.loc[[r["id"] for r in queue]].dataset.value_counts().head(3).to_dict(),
                                "montage": None,
                                "members": [{"id": r["id"], "a": round(meta.t0[r["id"]] - meta.clip_t0[r["id"]], 3),
                                             "b": round(meta.t1[r["id"]] - meta.clip_t0[r["id"]], 3),
                                             "site": meta.dataset[r["id"]],
                                             "utc": f"guess {r['guess']} {r['prob']:.0%}"} for r in queue[:60]]})
    named = sum(1 for v in lab.data["clips"].values() if v["label"])
    return {"view": lab.data["view"], "clusters": clusters, "named_clips": named, "catalog": catalog,
            "rejected": sum(1 for v in lab.data["clips"].values() if v["source"] == "rejected")}


def focus_band(flo: float, fhi: float, sr: int, min_width: float = 1000.0) -> tuple | None:
    """Pass band around an annotated frequency box, or None when the box is missing or degenerate
    (22% of DCLDE boxes have flo == fhi; Orcasound rows have none)."""
    if not (np.isfinite(flo) and np.isfinite(fhi)) or fhi - flo < 200:
        return None
    lo, hi = max(flo * 0.7, 300.0), min(fhi * 1.3, 0.45 * sr)
    if hi - lo < min_width:
        mid = (lo + hi) / 2
        lo, hi = max(mid - min_width / 2, 300.0), min(mid + min_width / 2, 0.45 * sr)
    return (lo, hi) if hi > lo else None


def playable_wav(path: Path, target: float = 0.7, highpass_hz: float = 300.0,
                 band: tuple | None = None) -> bytes:
    """Clip as 16-bit WAV that is audible on laptop speakers.

    Hydrophone clips often peak at 1% of full scale, and low-frequency flow noise
    dominates the peak, so remove the rumble first and then normalise the peak.
    With band=(lo, hi), keep only the call's own frequency range, which takes out the
    broadband hiss that buries faint high calls."""
    x, sr = sf.read(path, dtype="float64")
    if x.ndim > 1:
        x = x[:, 0]
    if len(x) > 30:
        sos = (butter(4, list(band), "bandpass", fs=sr, output="sos") if band
               else butter(4, highpass_hz, "highpass", fs=sr, output="sos"))
        x = sosfiltfilt(sos, x)
    peak = np.abs(x).max()
    if peak > 0:
        x = x * (target / peak)
    buf = io.BytesIO()
    sf.write(buf, x.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def serve(view: str, port: int, by: str, path: Path = DATA / "labels.json") -> None:
    lab = Labels.load(path) if path.exists() else Labels.create(
        path, pd.read_parquet(DATA / f"clusters_{view}.parquet"), view)
    manifest = pd.read_parquet(DATA / "manifest.parquet")
    meta = manifest.set_index("id")
    static = {"/": ROOT / "labeltool" / "index.html", "/app.js": ROOT / "labeltool" / "app.js",
              "/verify": ROOT / "labeltool" / "verify.html"}

    class H(SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = urlparse(self.path).path
            if p in static:
                ctype = "text/javascript" if p.endswith(".js") else "text/html"
                return self.send(200, static[p].read_bytes(), ctype + "; charset=utf-8")
            if p == "/api/state":
                return self.send(200, json.dumps(build_state(lab, manifest)).encode(), "application/json")
            for prefix, base, ctype in (("/clips/", DATA / "clips", "audio/wav"),
                                        ("/catalog/", DATA / "catalog", None),
                                        ("/montages/", DATA / "montages", "image/png")):
                if p.startswith(prefix):
                    f = (base / p[len(prefix):]).resolve()
                    if base.resolve() in f.parents and f.exists():
                        if prefix == "/clips/":
                            band = None
                            if f.stem in meta.index:
                                r = meta.loc[f.stem]
                                band = focus_band(float(r.flo), float(r.fhi), 32000)
                            return self.send(200, playable_wav(f, band=band), "audio/wav")
                        t = ctype or {".mp3": "audio/mpeg", ".png": "image/png"}.get(f.suffix, "application/octet-stream")
                        return self.send(200, f.read_bytes(), t)
            self.send(404, b"not found", "text/plain")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            op = urlparse(self.path).path.rsplit("/", 1)[-1]
            try:
                if op == "name":
                    lab.name_cluster(body["cluster"], body["name"], by)
                elif op == "reject":
                    for i in body["ids"]:
                        lab.reject(i, by)
                elif op == "review":
                    lab.review(body["ids"], body["label"], by)
                elif op == "split":
                    lab.split(body["cluster"], body["ids"], by)
                elif op == "verdict":
                    lab.verdict(body["cluster"], body["verdict"], body.get("type"), by)
                elif op == "merge":
                    lab.merge(body["into"], body["other"], by)
                else:
                    return self.send(404, b"unknown op", "text/plain")
            except (KeyError, ValueError) as e:
                return self.send(400, str(e).encode(), "text/plain")
            self.send(200, json.dumps(build_state(lab, manifest)).encode(), "application/json")

    print(f"label tool on http://127.0.0.1:{port}  (view {lab.data['view']})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--view")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--by", default="filip")
    ap.add_argument("--labels", default=str(DATA / "labels.json"))
    a = ap.parse_args()
    view = a.view or json.loads((DATA / "bakeoff.json").read_text())["chosen"]
    serve(view, a.port, a.by, Path(a.labels))
