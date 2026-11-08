import struct

import numpy as np

from orcacalls.fetch import WavInfo, byte_span, decode_pcm, parse_wav_header


def riff(fmt_tag, ch, rate, bits, extensible=False, data_size=1000, junk=0):
    block = ch * bits // 8
    if extensible:
        fmt = struct.pack("<HHIIHHHHIH14s", 0xFFFE, ch, rate, rate * block, block, bits,
                          22, bits, 0, fmt_tag, b"\x00" * 14)
    else:
        fmt = struct.pack("<HHIIHH", fmt_tag, ch, rate, rate * block, block, bits)
    body = b"WAVE"
    if junk:
        body += b"JUNK" + struct.pack("<I", junk) + b"\x00" * junk
    body += b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", data_size)
    return b"RIFF" + struct.pack("<I", 4 + len(body) + data_size) + body


def test_header_pcm16():
    info = parse_wav_header(riff(1, 1, 48000, 16))
    assert (info.fmt, info.channels, info.rate, info.bits) == (1, 1, 48000, 16)
    assert info.data_offset == 44 and info.data_size == 1000


def test_header_extensible_24bit_with_junk():
    info = parse_wav_header(riff(1, 2, 96000, 24, extensible=True, junk=10))
    assert (info.fmt, info.channels, info.rate, info.bits) == (1, 2, 96000, 24)
    assert info.data_offset == 12 + 18 + 8 + 40 + 8


def info(rate=1000, ch=2, bits=16, size=10_000):
    return WavInfo(fmt=1, channels=ch, rate=rate, bits=bits, data_offset=100, data_size=size)


def test_span_clamps_start():
    start, end, clip_t0 = byte_span(info(), 0.2, 0.5, pad=0.5)
    assert start == 100 and clip_t0 == 0.0
    assert end == 100 + 1000 * 4  # 1.0 s * 1000 Hz * 4 bytes


def test_span_clamps_end():
    start, end, _ = byte_span(info(), 2.3, 2.45, pad=0.5)
    assert end == 100 + 10_000


def test_span_frame_aligned():
    start, end, clip_t0 = byte_span(info(rate=999, ch=3, bits=24), 1.2345, 1.9, pad=0.5)
    assert (start - 100) % 9 == 0 and (end - 100) % 9 == 0
    assert abs(clip_t0 - (start - 100) / 9 / 999) < 1e-9


def test_decode_24bit_channel0():
    vals = np.array([[1 << 22, -(1 << 22)], [-(1 << 23), 5]], dtype=np.int32)
    raw = b"".join(int(v).to_bytes(3, "little", signed=True) for v in vals.ravel())
    x = decode_pcm(raw, WavInfo(1, 2, 1000, 24, 0, len(raw)))
    assert np.allclose(x, [0.5, -1.0])


def test_decode_float32():
    raw = np.array([0.25, 9, -0.5, 9], dtype="<f4").tobytes()
    x = decode_pcm(raw, WavInfo(3, 2, 1000, 32, 0, len(raw)))
    assert np.allclose(x, [0.25, -0.5])
