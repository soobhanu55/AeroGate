// The same steps as features.py and model.py, so a scan never has to leave the browser.

const mirror = (i, n) => (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i);

function blur({ a, h, w }, sigma) {
  const r = (Math.round(sigma * 8 + 1) | 1) >> 1;
  const k = Float64Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)));
  const sum = k.reduce((p, q) => p + q);
  const t = new Float64Array(h * w), out = new Float64Array(h * w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = 0;
    for (let i = -r; i <= r; i++) v += k[i + r] * a[y * w + mirror(x + i, w)];
    t[y * w + x] = v / sum;
  }
  for (let y = 0; y < h; y++) for (let i = -r; i <= r; i++) {
    const row = mirror(y + i, h) * w, f = k[i + r] / sum;
    for (let x = 0; x < w; x++) out[y * w + x] += f * t[row + x];
  }
  return { a: out, h, w };
}

function solve(A, b) {
  const n = b.length;
  for (let i = 0; i < n; i++) {
    let p = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r;
    [A[i], A[p]] = [A[p], A[i]]; [b[i], b[p]] = [b[p], b[i]];
    for (let r = i + 1; r < n; r++) {
      const f = A[r][i] / A[i][i];
      for (let c = i; c < n; c++) A[r][c] -= f * A[i][c];
      b[r] -= f * b[i];
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let c = i + 1; c < n; c++) b[i] -= A[i][c] * b[c];
    b[i] /= A[i][i];
  }
  return b;
}

/** Average a fine scan to about 0.19 mm between points. Missing points get the median. */
export function grid(a, h, w, mm) {
  const n = Math.max(1, Math.round(0.19 / mm)), H = Math.floor(h / n), W = Math.floor(w / n);
  const known = a.filter(Number.isFinite).sort(), mid = known[known.length >> 1] ?? 0;
  const out = new Float64Array(H * W);
  for (let y = 0; y < H * n; y++) for (let x = 0; x < W * n; x++) {
    const v = a[y * w + x];
    out[Math.floor(y / n) * W + Math.floor(x / n)] += (Number.isFinite(v) ? v : mid) / (n * n);
  }
  return { a: out, h: H, w: W, mm: n * mm };
}

/** Surface heights in mm (pushed in = positive) to a flat surface and a few physical numbers. */
export function describe({ a, h, w, mm }) {
  const cy = (h * mm) / 2, cx = (w * mm) / 2, N = h * w;
  const terms = (y, x) => { const u = (y * mm - cy) / 40, v = (x * mm - cx) / 40; return [1, u, v, u * u, v * v, u * v, u ** 3, v ** 3, u * u * v, u * v * v]; };
  const mid = (i) => Math.hypot(Math.floor(i / w) * mm - cy, (i % w) * mm - cx);
  const A = Array.from({ length: 10 }, () => new Array(10).fill(0)), b = new Array(10).fill(0), far = [];
  for (let i = 0; i < N; i++) if (mid(i) > 20 && mid(i) < 38) {
    far.push(i);
    const t = terms(Math.floor(i / w), i % w);
    for (let p = 0; p < 10; p++) { b[p] += t[p] * a[i]; for (let q = 0; q < 10; q++) A[p][q] += t[p] * t[q]; }
  }
  if (far.length < 1000) throw new Error("small");
  const bend = solve(A, b), flat = new Float64Array(N);
  for (let i = 0; i < N; i++) { const t = terms(Math.floor(i / w), i % w); flat[i] = a[i] - t.reduce((s, v, p) => s + v * bend[p], 0); }

  const s = blur({ a: flat, h, w }, 1.5).a, wide = blur({ a: flat, h, w }, 4).a;
  let top = 0, best = -1;
  for (let i = 0; i < N; i++) if (mid(i) < 9 && Math.abs(s[i]) > best) { best = Math.abs(s[i]); top = i; }
  const py = Math.floor(top / w), px = top % w, area = mm * mm;
  const rings = [[0, 2], [2, 4], [4, 7], [7, 11], [11, 16]], sum = rings.map(() => 0), count = rings.map(() => 0);
  const f = { depth: -Infinity, raised: -Infinity, dent_volume: 0, raised_volume: 0, slope: 0, rough: 0, ring: 0 };
  for (const t of ["0.01", "0.03", "0.1"]) { f["dent_" + t] = 0; f["raised_" + t] = 0; }
  const slopes = [], d = (i, p, n, step) => (p === 0 ? s[i + step] - s[i] : p === n - 1 ? s[i] - s[i - step] : (s[i + step] - s[i - step]) / 2) / mm;
  let zone = 0, ring = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const r = Math.hypot((y - py) * mm, (x - px) * mm);
    if (r >= 18) continue;
    const i = y * w + x, v = s[i], fine = Math.abs(flat[i] - wide[i]);
    zone++; f.rough += fine;
    if (r > 7 && r < 12) { ring++; f.ring += fine; }
    f.depth = Math.max(f.depth, v); f.raised = Math.max(f.raised, -v);
    if (v > 0) f.dent_volume += v * area; else f.raised_volume -= v * area;
    slopes.push(Math.hypot(d(i, y, h, w), d(i, x, w, 1)));
    for (const t of ["0.01", "0.03", "0.1"]) { if (v > +t) f["dent_" + t] += area; if (v < -t) f["raised_" + t] += area; }
    rings.forEach(([lo, hi], k) => { if (r >= lo && r < hi) { sum[k] += v; count[k]++; } });
  }
  slopes.sort((p, q) => p - q);
  const at = 0.995 * (slopes.length - 1), lo = Math.floor(at);
  f.slope = slopes[lo] + (at - lo) * ((slopes[lo + 1] ?? slopes[lo]) - slopes[lo]);
  f.rough /= zone; f.ring /= ring;
  rings.forEach(([p], k) => (f["h_" + p] = sum[k] / count[k]));
  return { numbers: f, flat, smooth: s, at: [py, px] };
}

/** Estimate the hidden damage in mm², a careful range, and whether this kind of part is known. plate: correction from reference parts of a new plate type. */
export function judge(m, numbers, plies, quasi, plate) {
  const extra = { plies: plies / 8, quasi, pq: (plies / 8) * quasi };
  const z = m.features.map((n, i) => ((n in extra ? extra[n] : Math.sign(numbers[n]) * Math.log1p(Math.abs(numbers[n]) / m.unit[n])) - m.mean[i]) / m.sd[i]);
  const far = (t) => t.reduce((s, v, i) => s + (v - z[i]) ** 2, 0), d2 = m.train.map(far);
  const k = d2.map((d) => m.c * Math.exp(-d / (2 * m.l * m.l)));
  let mean = m.y_mean + m.y_sd * k.reduce((s, v, i) => s + v * m.alpha[i], 0);
  let less = 0;
  for (let i = 0; i < k.length; i++) { let v = 0; for (let j = 0; j < k.length; j++) v += m.inverse[i][j] * k[j]; less += k[i] * v; }
  let sd = m.y_sd * Math.sqrt(Math.max(0, m.c + m.noise - less));
  if (plate) { sd = Math.sqrt(sd * sd + plate.v * mean * mean); mean *= plate.scale; }
  const distance = d2.concat(plate ? plate.z.map(far) : []).map(Math.sqrt).sort((p, q) => p - q).slice(0, 3).reduce((p, q) => p + q) / 3 / m.far;
  const area = (v) => Math.max(0, v) ** 2;
  return { estimate: area(mean), low: area(mean + sd * m.low), high: area(mean + sd * m.high), distance, unknown: distance > 1 };
}

export const verdict = (j, limit) => (j.unknown ? "ultrasound" : j.high < limit ? "release" : j.low > limit ? "hold" : "ultrasound");
