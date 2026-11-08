// Pitch contour for each call, using the same tracker as fathom.filip.fish.
// stdin: JSON lines {id, path, a, b} (a, b = call start/end in seconds within the clip)
// stdout: JSON lines {id, contour[40] semitones re 1 kHz, fmed, fmin, fmax, tonal, strength} or {id, contour: null}
import { spawnSync } from 'node:child_process';
import readline from 'node:readline';
import { SR, contourOf, shape } from '../vendor/dsp.js';

const rl = readline.createInterface({ input: process.stdin });
for await (const line of rl) {
  if (!line.trim()) continue;
  const { id, path, a, b } = JSON.parse(line);
  let out = { id, contour: null };
  try {
    const r = spawnSync('ffmpeg', ['-v', 'error', '-i', path, '-ac', '1', '-ar', String(SR), '-f', 'f32le', '-'], { maxBuffer: 1 << 28 });
    if (r.status === 0) {
      const x = new Float32Array(r.stdout.buffer, r.stdout.byteOffset, r.stdout.length >> 2);
      const ev = contourOf(x, a, b);
      if (ev && ev.strength > 0 && ev.contour.every(Number.isFinite)) {
        out = { id, contour: Array.from(shape(ev.contour), v => +v.toFixed(3)),
          fmed: ev.fmed, fmin: ev.fmin, fmax: ev.fmax, tonal: ev.tonal, strength: ev.strength };
      }
    } else out.error = String(r.stderr).slice(0, 200);
  } catch (e) { out.error = String(e).slice(0, 200); }
  process.stdout.write(JSON.stringify(out) + '\n');
}
