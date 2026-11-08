// Vendored from ~/Documents/fathom/js/dsp.js (fathom.filip.fish) so contours here match the live page.
// Update both copies together.
// Fathom signal processing. Pure functions, shared by the browser and the Node
// build scripts so live calls and reference calls are measured the same way.

export const SR = 48000;      // all audio is resampled to this
export const N = 4096;        // FFT size (85 ms window, 11.7 Hz bins)
export const HOP = 1024;      // ~47 frames per second
export const FMAX = 12000;    // ignore everything above this
export const NB = Math.ceil(FMAX / (SR / N)); // bins kept (1024)
export const FPS = SR / HOP;

const HANN = new Float32Array(N).map((_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N - 1)));

// In-place iterative radix-2 FFT.
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
}

const _re = new Float32Array(N), _im = new Float32Array(N);
// One frame of samples (length N) -> dB magnitudes for bins 0..NB-1.
export function spectrumDb(frame, out = new Float32Array(NB)) {
  for (let i = 0; i < N; i++) { _re[i] = frame[i] * HANN[i]; _im[i] = 0; }
  fft(_re, _im);
  for (let b = 0; b < NB; b++) out[b] = 10 * Math.log10(_re[b] * _re[b] + _im[b] * _im[b] + 1e-12);
  return out;
}

// Candidate fundamentals: 250 Hz .. 2.5 kHz, 1/24 octave steps.
export const F0 = [];
for (let f = 250; f <= 2500; f *= 2 ** (1 / 24)) F0.push(f);
// Strongest continuous path through per-frame harmonic salience over the F0 grid (Viterbi). Jumps cost `pen`
// per grid step and are limited to `maxJump` steps (a quarter octave) per frame.
export function ridge(frames, pen = 0.6, maxJump = 4) {
  const GRID = F0, G = GRID.length, T = frames.length;
  let prev = Float32Array.from(frames[0]);
  const back = [];
  for (let t = 1; t < T; t++) {
    const cur = new Float32Array(G), bk = new Int16Array(G);
    for (let g = 0; g < G; g++) {
      let best = -1e9, bi = g;
      for (let d = -maxJump; d <= maxJump; d++) {
        const h = g + d; if (h < 0 || h >= G) continue;
        const v = prev[h] - pen * Math.abs(d); if (v > best) { best = v; bi = h; }
      }
      cur[g] = best + frames[t][g]; bk[g] = bi;
    }
    back.push(bk); prev = cur;
  }
  let g = 0; for (let i = 1; i < G; i++) if (prev[i] > prev[g]) g = i;
  const path = [g];
  for (let t = T - 2; t >= 0; t--) { g = back[t][g]; path.push(g); }
  return path.reverse().map(i => GRID[i]);
}

const HARM = 6, HW = Array.from({ length: HARM }, (_, k) => 0.84 ** k);

// Stateful per-stream tracker: adaptive noise floor, pitch per frame, call events.
export class Tracker {
  constructor(opts = {}) {
    // Gate on ridge continuity: spectral peaks (400 Hz-8 kHz) that persist from the
    // previous frame, weighted by how far they stand above the noise floor.
    // Calibrated with tools/features.mjs on 200 NOAA DCLDE SRKW calls vs 143 clean
    // background windows: on=80 is the background's 98th percentile and about a
    // third of annotated calls reach it (the clearer ones).
    this.on = opts.on ?? 80;
    this.off = opts.off ?? 72;
    this.prevPk = [];
    this.minDur = opts.minDur ?? 0.3;
    this.maxDur = opts.maxDur ?? 4;
    this.floor = null;
    this.ex = new Float32Array(NB);
    this.t = 0;                   // frames seen
    this.cur = null;              // open event
    this.quiet = 0;
  }
  // Feed one dB spectrum. Returns {f0, strength, ex, event?} where event is a finished call.
  push(db) {
    const fl = this.floor || (this.floor = Float32Array.from(db));
    const ex = this.ex;
    for (let b = 0; b < NB; b++) {
      const d = db[b] - fl[b];
      fl[b] += d < 0 ? d * 0.2 : d * 0.004;          // falls fast, rises slowly (~5 s)
      ex[b] = 0.5 * ex[b] + 0.5 * Math.max(0, d - 3); // light temporal smoothing
    }
    // ignore the bottom 300 Hz where boats live
    for (let b = 0; b < 26; b++) ex[b] = 0;
    let best = 0, bestF = 0, sum = 0;
    const bw = SR / N, sal = this.sal || (this.sal = new Float32Array(F0.length));
    for (let fi = 0; fi < F0.length; fi++) { const f = F0[fi];
      let s = 0, w = 0;
      for (let k = 0; k < HARM; k++) {
        const c = Math.round(((k + 1) * f) / bw);
        if (c >= NB - 1) break;
        s += HW[k] * Math.max(ex[c - 1], ex[c], ex[c + 1]); w += HW[k];
      }
      s /= w || 1; sum += s; sal[fi] = s;
      if (s > best) { best = s; bestF = f; }
    }
    const tonal = best - sum / F0.length;             // harmonic peakiness
    const pk = [];
    for (let b = 34; b < 683; b++)
      if (ex[b] > 4 && ex[b] >= ex[b - 1] && ex[b] > ex[b + 1] && ex[b] >= ex[b - 2] && ex[b] > ex[b + 2]) pk.push([b, ex[b]]);
    pk.sort((a, b) => b[1] - a[1]);
    const top = pk.slice(0, 6);
    let cont = 0;
    for (const [b, v] of top) if (this.prevPk.some(([p]) => Math.abs(p - b) <= 2)) cont += v;
    this.prevPk = top;
    // smooth over ~100 ms so single noisy frames cannot open an event
    const strength = (this.sm = 0.75 * (this.sm || 0) + 0.25 * cont);
    const t = this.t++ / FPS;
    this.lastF = bestF; this.lastS = strength; this.lastT = tonal;
    let event = null;
    if (this.cur) {
      if (strength >= this.off) { this.cur.pts.push([t, bestF, strength, tonal]); this.cur.frames.push(Float32Array.from(sal)); this.quiet = 0; }
      else if (++this.quiet > 0.08 * FPS) event = this._close();
      if (this.cur && t - this.cur.t0 > this.maxDur) event = this._close();
    } else if (strength >= this.on) {
      this.cur = { t0: t, pts: [[t, bestF, strength, tonal]], frames: [Float32Array.from(sal)] }; this.quiet = 0;
    }
    return { t, f0: strength >= this.off ? bestF : 0, strength, tonal, ex, event };
  }
  _close() {
    const e = this.cur; this.cur = null; this.quiet = 0;
    const dur = e.pts[e.pts.length - 1][0] - e.t0 + 1 / FPS;
    if (dur < this.minDur || e.pts.length < 6) return null;
    const ev = makeEvent(e.pts, e.t0, dur, e.frames);
    // Filters chosen with tools/event_feats.mjs: on 107 caught DCLDE calls vs 20 minutes
    // of live Orcasound background they keep 70% of calls and cut background catches
    // from ~13 to ~2 per hydrophone-minute. The first 2 s are the noise floor settling.
    if (!ev || ev.dur < this.minDur || ev.t0 < 2) return null;
    if (ev.fmed < 550 || ev.tonal < 4.5) return null;
    return ev;
  }
}

// Median-filter the raw pitch track and summarise it.
export function makeEvent(pts, t0, dur, frames) {
  // trim weak frames off both ends (events tend to swallow some noise at the edges)
  if (frames && frames.length > 6) {
    const m = frames.map(f => Math.max(...f)), thr = 0.5 * [...m].sort((a, b) => a - b)[m.length >> 1];
    let a = 0, b = m.length - 1;
    while (a < b && m[a] < thr) a++;
    while (b > a && m[b] < thr) b--;
    if (b - a + 1 < 6) return null;
    pts = pts.slice(a, b + 1); frames = frames.slice(a, b + 1);
    t0 = pts[0][0]; dur = pts[pts.length - 1][0] - t0 + 1 / FPS;
  }
  const raw = frames && frames.length > 2 ? ridge(frames) : pts.map(p => p[1]);
  const f = raw.map((_, i) => {
    const w = raw.slice(Math.max(0, i - 2), i + 3).sort((a, b) => a - b);
    return w[w.length >> 1];
  });
  const strength = pts.reduce((a, p) => a + p[2], 0) / pts.length;
  const tonal = pts.reduce((a, p) => a + (p[3] || 0), 0) / pts.length;
  return { t0, dur, contour: f, times: pts.map(p => p[0] - t0), strength, tonal,
    fmin: Math.min(...f), fmax: Math.max(...f), fmed: [...f].sort((a, b) => a - b)[f.length >> 1] };
}

// Contour (Hz) -> fixed-length semitone vector relative to 1 kHz.
export const CLEN = 40;
export function shape(contour, len = CLEN) {
  const st = contour.map(f => 12 * Math.log2(f / 1000)), out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    const x = (i * (st.length - 1)) / (len - 1), a = Math.floor(x), b = Math.min(a + 1, st.length - 1);
    out[i] = st[a] + (st[b] - st[a]) * (x - a);
  }
  return out;
}

// Banded DTW, mean absolute semitone difference along the best path.
export function dtw(a, b, band = 6) {
  const n = a.length, m = b.length, INF = 1e9;
  const D = Array.from({ length: n + 1 }, () => new Float64Array(m + 1).fill(INF));
  const L = Array.from({ length: n + 1 }, () => new Float64Array(m + 1));
  D[0][0] = 0;
  for (let i = 1; i <= n; i++)
    for (let j = Math.max(1, i - band); j <= Math.min(m, i + band); j++) {
      const c = Math.abs(a[i - 1] - b[j - 1]);
      let best = D[i - 1][j - 1], len = L[i - 1][j - 1];
      if (D[i - 1][j] < best) { best = D[i - 1][j]; len = L[i - 1][j]; }
      if (D[i][j - 1] < best) { best = D[i][j - 1]; len = L[i][j - 1]; }
      D[i][j] = best + c; L[i][j] = len + 1;
    }
  return D[n][m] / L[n][m];
}

// 0..100. 1 semitone average gap ~ 72, 3 semitones ~ 37. Mild duration penalty.
export function similarity(ea, eb) {
  const d = dtw(ea.shape || shape(ea.contour), eb.shape || shape(eb.contour));
  const dr = Math.abs(Math.log(ea.dur / eb.dur));
  return Math.round(100 * Math.exp(-d / 3) * Math.exp(-dr / 1.5));
}

// Rank references by similarity to an event.
export function nearest(ev, refs, k = 3) {
  const s = ev.shape || (ev.shape = shape(ev.contour));
  return refs.map(r => ({ r, score: similarity({ ...ev, shape: s }, r) }))
    .sort((x, y) => y.score - x.score).slice(0, k);
}

// Run a whole buffer (Float32 at SR) through a fresh tracker. Used by the build scripts.
export function analyse(samples, opts) {
  const tr = new Tracker(opts), frame = new Float32Array(N), events = [], track = [];
  for (let s = 0; s + N <= samples.length; s += HOP) {
    frame.set(samples.subarray(s, s + N));
    const r = tr.push(spectrumDb(frame));
    track.push([r.t, r.f0, r.strength]);
    if (r.event) events.push(r.event);
  }
  if (tr.cur) { const e = tr._close(); if (e) events.push(e); }
  return { events, track };
}

// Pitch contour of a call whose boundaries are already known (expert annotations).
// The tracker runs over the whole buffer so its noise floor is warmed up first.
export function contourOf(samples, a, b) {
  const tr = new Tracker({ on: 1e9, off: 1e9 }), frame = new Float32Array(N), pts = [], frames = [];
  for (let s = 0; s + N <= samples.length; s += HOP) {
    frame.set(samples.subarray(s, s + N));
    tr.push(spectrumDb(frame));
    const t = (s + N / 2) / SR;
    if (t >= a && t <= b) { pts.push([t, tr.lastF, tr.lastS, tr.lastT]); frames.push(Float32Array.from(tr.sal)); }
  }
  if (pts.length < 6) return null;
  return makeEvent(pts, pts[0][0], pts[pts.length - 1][0] - pts[0][0] + 1 / FPS, frames);
}

// 64 x 40 spectrogram thumbnail (300 Hz..9 kHz, log axis, row 0 = top), uint8.
export const TH_W = 64, TH_H = 40, TH_LO = 300, TH_HI = 9000;
export function thumb(x) {
  const frames = [], fr = new Float32Array(N);
  for (let s = 0; s + N <= x.length; s += HOP) { fr.set(x.subarray(s, s + N)); frames.push(Float32Array.from(spectrumDb(fr))); }
  const out = new Uint8Array(TH_W * TH_H);
  if (!frames.length) return out;
  const bw = SR / N, all = [];
  for (const f of frames) for (let b = 26; b < 768; b += 3) all.push(f[b]);
  all.sort((a, b) => a - b);
  const lo = all[Math.floor(all.length * 0.7)], hi = all[Math.floor(all.length * 0.997)];
  for (let c = 0; c < TH_W; c++) {
    const f = frames[Math.min(frames.length - 1, Math.floor((c * frames.length) / TH_W))];
    for (let r = 0; r < TH_H; r++) {
      const hz = TH_LO * (TH_HI / TH_LO) ** (1 - r / (TH_H - 1)), b = Math.round(hz / bw);
      out[r * TH_W + c] = Math.max(0, Math.min(255, Math.round(((f[b] - lo) / (hi - lo)) * 255)));
    }
  }
  return out;
}

// Float32 mono -> 16-bit WAV bytes (for replaying caught calls).
export function wavBytes(x, sr = SR) {
  const b = new ArrayBuffer(44 + x.length * 2), v = new DataView(b);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, 'RIFF'); v.setUint32(4, 36 + x.length * 2, true); w(8, 'WAVEfmt '); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, x.length * 2, true);
  let peak = 1e-6; for (const s of x) peak = Math.max(peak, Math.abs(s));
  const g = 0.9 / peak;
  for (let i = 0; i < x.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i] * g)) * 32767, true);
  return new Uint8Array(b);
}
