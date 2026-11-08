import numpy as np
import soundfile as sf

from orcacalls.contour import contour_dtw, extract_contours


def pulsed_sweep(sr=32000, dur=0.8, f0=1000.0, f1=2000.0, pad=0.5):
    t = np.arange(int(dur * sr)) / sr
    f = f0 * (f1 / f0) ** (t / dur)
    phase = 2 * np.pi * np.cumsum(f) / sr
    call = sum(0.84 ** k * np.sin((k + 1) * phase) for k in range(6)) * 0.1
    rng = np.random.default_rng(0)
    x = np.concatenate([np.zeros(int(pad * sr)), call, np.zeros(int(pad * sr))])
    return (x + rng.normal(0, 0.002, len(x))).astype(np.float32)


def test_rising_sweep(tmp_path):
    p = tmp_path / "s.wav"
    sf.write(p, pulsed_sweep(), 32000, subtype="FLOAT")
    out = extract_contours([("s", str(p), 0.5, 1.3)])
    c = out["s"]["contour"]
    assert len(c) == 40
    assert 10 <= c[-1] - c[0] <= 14
    assert abs(c[0]) < 2  # starts near 1 kHz = 0 semitones


def test_silence_gives_none(tmp_path):
    p = tmp_path / "z.wav"
    sf.write(p, np.zeros(32000 * 2, np.float32), 32000, subtype="FLOAT")
    assert extract_contours([("z", str(p), 0.5, 1.3)])["z"] is None


def test_dtw_identity_and_shift():
    ramp = np.linspace(0, 12, 40)
    assert contour_dtw(ramp, ramp) == 0
    flat = np.zeros(40)
    assert abs(contour_dtw(flat, flat + 3) - 3) < 1e-9
    # warping absorbs a small time shift of the same shape
    assert contour_dtw(ramp[:-3], ramp[3:]) < contour_dtw(flat, flat + 3)
