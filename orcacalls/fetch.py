"""Download SRKW call clips from the DCLDE killer whale set.

WAV recordings are read with HTTP range requests so only the bytes around each
call come down. FLAC recordings are downloaded whole, sliced, then deleted.
Clips are written as 32 kHz mono 32-bit float WAV. The run is resumable.

    python -m orcacalls.fetch --csv <Annotations.csv> [--limit N] [--workers 16]
"""
import argparse
import json
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import soundfile as sf
from scipy.signal import resample_poly

from .annotations import load_calls

BUCKET = "https://storage.googleapis.com/noaa-passive-bioacoustic/"
ROOT = "dclde/2027/dclde_2027_killer_whales/"
PROVIDERS = ["vfpa", "simres", "orcasound", "smru", "onc", "scripps", "dfo_wdlp", "dfo_crp", "uaf"]
OUT_SR = 32000
PAD = 0.5
DATA = Path("data")


@dataclass
class WavInfo:
    fmt: int  # 1 = integer PCM, 3 = IEEE float
    channels: int
    rate: int
    bits: int
    data_offset: int
    data_size: int

    @property
    def block(self) -> int:
        return self.channels * self.bits // 8


def parse_wav_header(buf: bytes) -> WavInfo:
    """Parse a RIFF/RF64 WAV header from the first bytes of a file."""
    tag = buf[:4]
    if tag not in (b"RIFF", b"RF64") or buf[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    o, fmt, ds64 = 12, None, None
    while o + 8 <= len(buf):
        cid, size = buf[o:o + 4], struct.unpack_from("<I", buf, o + 4)[0]
        if cid == b"ds64":
            ds64 = struct.unpack_from("<Q", buf, o + 16)[0]
        elif cid == b"fmt ":
            tag_, ch, rate, _, _, bits = struct.unpack_from("<HHIIHH", buf, o + 8)
            if tag_ == 0xFFFE:
                tag_ = struct.unpack_from("<H", buf, o + 8 + 24)[0]
            fmt = (tag_, ch, rate, bits)
        elif cid == b"data":
            if fmt is None:
                raise ValueError("data before fmt")
            if size == 0xFFFFFFFF and ds64 is not None:
                size = ds64
            return WavInfo(*fmt, data_offset=o + 8, data_size=size)
        o += 8 + size + (size & 1)
    raise ValueError("no data chunk in header")


def byte_span(info: WavInfo, t0: float, t1: float, pad: float = PAD):
    """Byte range [start, end) covering the call plus padding, clamped and frame aligned."""
    frames = info.data_size // info.block
    f0 = max(0, int((t0 - pad) * info.rate))
    f1 = min(frames, int(np.ceil((t1 + pad) * info.rate)))
    return info.data_offset + f0 * info.block, info.data_offset + f1 * info.block, f0 / info.rate


def decode_pcm(raw: bytes, info: WavInfo) -> np.ndarray:
    """Decode interleaved PCM bytes to channel 0 as float32 in [-1, 1]."""
    n = len(raw) // info.block * info.block
    raw = raw[:n]
    if info.fmt == 3:
        x = np.frombuffer(raw, dtype="<f4" if info.bits == 32 else "<f8").astype(np.float32)
    elif info.bits == 8:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif info.bits == 16:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    elif info.bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = (np.where(v >= 1 << 23, v - (1 << 24), v)).astype(np.float32) / (1 << 23)
    elif info.bits == 32:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2**31
    else:
        raise ValueError(f"unsupported bit depth {info.bits}")
    return x[:: info.channels].copy()


def to_out_rate(x: np.ndarray, rate: int) -> np.ndarray:
    if rate == OUT_SR:
        return x
    g = gcd(OUT_SR, rate)
    return resample_poly(x, OUT_SR // g, rate // g).astype(np.float32)


def write_clip(path: Path, x: np.ndarray) -> None:
    part = path.with_suffix(".wav.part")
    sf.write(part, x.astype(np.float32), OUT_SR, subtype="FLOAT", format="WAV")
    os.replace(part, path)


def list_objects(session: requests.Session) -> dict:
    """Map file name to {path, size} for every DCLDE killer whale audio object (cached)."""
    cache = DATA / "objects.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out = {}
    for prov in PROVIDERS:
        token = None
        while True:
            params = {"prefix": ROOT + prov + "/", "fields": "items(name,size),nextPageToken",
                      "maxResults": "1000"}
            if token:
                params["pageToken"] = token
            d = session.get("https://storage.googleapis.com/storage/v1/b/noaa-passive-bioacoustic/o",
                            params=params, timeout=60).json()
            for it in d.get("items", []):
                out[it["name"].rsplit("/", 1)[-1]] = {"path": it["name"], "size": int(it["size"])}
            token = d.get("nextPageToken")
            if not token:
                break
    cache.write_text(json.dumps(out))
    return out


class Fetcher:
    def __init__(self, workers: int):
        self.local = threading.local()
        self.lock = threading.Lock()
        self.workers = workers
        self.done = self.failed = self.bytes = 0
        self.start = time.time()
        self.total = 0
        self.log = open(DATA / "fetch.log", "a")
        self.ok = open(DATA / "fetched.jsonl", "a")
        self.err = open(DATA / "fetch_errors.jsonl", "a")

    def http(self) -> requests.Session:
        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
        return self.local.s

    def get(self, url: str, rng=None) -> bytes:
        headers = {"Range": f"bytes={rng[0]}-{rng[1] - 1}"} if rng else {}
        for i in range(5):
            try:
                r = self.http().get(url, headers=headers, timeout=120)
                if r.status_code in (200, 206):
                    with self.lock:
                        self.bytes += len(r.content)
                    return r.content
            except requests.RequestException:
                pass
            time.sleep(1.5 * (i + 1))
        raise IOError(f"GET failed {url} {rng}")

    def record(self, row, clip_t0: float, src_rate: int, n: int) -> None:
        rec = {"id": row.id, "clip_t0": round(clip_t0, 6), "clip_t1": round(clip_t0 + n / OUT_SR, 6),
               "src_rate": src_rate, "path": f"data/clips/{row.id}.wav"}
        with self.lock:
            self.ok.write(json.dumps(rec) + "\n")
            self.ok.flush()
            self.done += 1
            self.progress()

    def fail(self, row, e: Exception) -> None:
        with self.lock:
            self.err.write(json.dumps({"id": row.id, "soundfile": row.soundfile, "error": str(e)}) + "\n")
            self.err.flush()
            self.failed += 1
            self.progress()

    def progress(self) -> None:
        k = self.done + self.failed
        if k % 100 == 0 or k == self.total:
            dt = time.time() - self.start
            line = (f"{time.strftime('%H:%M:%S')} {k}/{self.total} ok={self.done} failed={self.failed} "
                    f"{self.bytes / 1e9:.2f} GB {self.bytes / 1e6 / max(dt, 1):.1f} MB/s")
            print(line, flush=True)
            self.log.write(line + "\n")
            self.log.flush()

    def wav_file(self, url: str, rows: list) -> None:
        try:
            info = parse_wav_header(self.get(url, (0, 65536)))
        except Exception as e:  # noqa: BLE001
            for r in rows:
                self.fail(r, e)
            return
        for r in rows:
            try:
                a, b, clip_t0 = byte_span(info, r.t0, r.t1)
                x = to_out_rate(decode_pcm(self.get(url, (a, b)), info), info.rate)
                write_clip(DATA / "clips" / f"{r.id}.wav", x)
                self.record(r, clip_t0, info.rate, len(x))
            except Exception as e:  # noqa: BLE001
                self.fail(r, e)

    def flac_file(self, url: str, name: str, rows: list) -> None:
        tmp = DATA / "tmp" / name
        try:
            part = tmp.with_suffix(".flac.part")
            part.write_bytes(self.get(url))
            os.replace(part, tmp)
            with sf.SoundFile(tmp) as f:
                for r in rows:
                    try:
                        f0 = max(0, int((r.t0 - PAD) * f.samplerate))
                        f1 = min(f.frames, int(np.ceil((r.t1 + PAD) * f.samplerate)))
                        f.seek(f0)
                        x = f.read(f1 - f0, dtype="float32", always_2d=True)[:, 0]
                        x = to_out_rate(x, f.samplerate)
                        write_clip(DATA / "clips" / f"{r.id}.wav", x)
                        self.record(r, f0 / f.samplerate, f.samplerate, len(x))
                    except Exception as e:  # noqa: BLE001
                        self.fail(r, e)
        except Exception as e:  # noqa: BLE001
            for r in rows:
                self.fail(r, e)
        finally:
            tmp.unlink(missing_ok=True)
            tmp.with_suffix(".flac.part").unlink(missing_ok=True)

    def run(self, calls: pd.DataFrame, objects: dict) -> None:
        todo = calls[[not (DATA / "clips" / f"{i}.wav").exists() for i in calls.id]]
        self.total = len(todo)
        print(f"{len(calls)} calls, {len(calls) - len(todo)} already fetched, {len(todo)} to go", flush=True)
        groups = [(name, list(g.itertuples())) for name, g in todo.groupby("soundfile")]
        # big FLAC downloads first so they overlap with the many small range requests
        groups.sort(key=lambda g: (not g[0].endswith(".flac"), g[0]))
        with ThreadPoolExecutor(self.workers) as pool:
            futs = []
            for name, rows in groups:
                obj = objects.get(name)
                if obj is None:
                    for r in rows:
                        self.fail(r, KeyError("object not in bucket listing"))
                    continue
                url = BUCKET + obj["path"]
                if name.lower().endswith(".flac"):
                    futs.append(pool.submit(self.flac_file, url, name, rows))
                else:
                    futs.append(pool.submit(self.wav_file, url, rows))
            for f in as_completed(futs):
                f.result()


def write_manifest(calls: pd.DataFrame) -> pd.DataFrame:
    """Join fetched clip records onto the call table and save data/manifest.parquet."""
    recs = [json.loads(l) for l in open(DATA / "fetched.jsonl")] if (DATA / "fetched.jsonl").exists() else []
    got = pd.DataFrame(recs, columns=["id", "clip_t0", "clip_t1", "src_rate", "path"]).drop_duplicates("id", keep="last")
    got = got[[Path(p).exists() for p in got.path]]
    m = calls.merge(got, on="id")
    m.to_parquet(DATA / "manifest.parquet", index=False)
    return m


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    for d in ("clips", "tmp"):
        (DATA / d).mkdir(parents=True, exist_ok=True)
    calls = load_calls(a.csv)
    if a.limit:
        calls = calls.sample(a.limit, random_state=0)
    objects = list_objects(requests.Session())
    Fetcher(a.workers).run(calls, objects)
    m = write_manifest(load_calls(a.csv))
    print(f"manifest: {len(m)} clips", flush=True)


if __name__ == "__main__":
    sys.exit(main())
