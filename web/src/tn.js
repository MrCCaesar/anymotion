// PMSM torque-speed (T-N) telemetry scope: Panel A (4-quadrant operating envelope) + Panel B (peak ratios over time).
// Envelope (anyto.unified.compiler): |u| <= 1, |w| <= 1, |(1 - knee) u + w| <= 1 with u = tau / tau_max, w = qd / w_max.
(() => {
'use strict';
const SCALE = 16000, INK = '#1d1d1f', INK2 = '#6e6e73', GRID = 'rgba(0,0,0,.07)', AXIS = 'rgba(0,0,0,.28)';
const LIMIT = '#e5534b', MARGIN = '#3f7fc0', C_TAU = '#d55e00', C_ENV = '#1a9e77', C_VEL = '#7570b3';
const PALETTE = ['#2f80c8', '#e8743b', '#2aa876', '#8e6cc9', '#d14d8c', '#c9a227', '#3fb5c4', '#b5651d'], FLIGHT = '#a1a7b0';
const FONT = '500 11px Inter, system-ui, -apple-system, sans-serif', MONO = '500 10.5px "JetBrains Mono", ui-monospace, monospace';
const b64Bytes = (t) => Uint8Array.from(atob(t), (c) => c.charCodeAt(0));
const pretty = (n) => String(n).replace(/_joint$/i, '').replace(/_/g, ' ').toLowerCase();
const baseName = (n) => String(n).replace(/^(cycle|floor)\s*\d+\s*·\s*/i, '').trim();
const fx = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : '—');

function decode(rec, phasesOverride) {
  const n = rec.n, J = rec.joints.length, raw = b64Bytes(rec.b64), i16 = new Int16Array(raw.buffer, raw.byteOffset, raw.byteLength >> 1);
  const u = new Float32Array(n * J), w = new Float32Array(n * J), k1 = 1 - (rec.knee ?? 0.7);
  for (let i = 0; i < n * J; i++) { u[i] = i16[2 * i] / SCALE; w[i] = i16[2 * i + 1] / SCALE; }
  const mU = new Float32Array(n), mW = new Float32Array(n), mE = new Float32Array(n);
  for (let f = 0; f < n; f++) {
    let a = 0, b = 0, c = 0;
    for (let j = 0; j < J; j++) { const x = u[f * J + j], y = w[f * J + j]; a = Math.max(a, Math.abs(x)); b = Math.max(b, Math.abs(y)); c = Math.max(c, Math.abs(k1 * x + y)); }
    mU[f] = a; mW[f] = b; mE[f] = c;
  }
  const dur = (n - 1) / rec.fps, phases = (phasesOverride?.length ? phasesOverride : rec.phases || []).filter((p) => p.t1 > p.t0);
  const names = [...new Set(phases.map((p) => baseName(p.name)))], colorOf = new Map();
  let k = 0; for (const nm of names) colorOf.set(nm, /flight|aerial|air/i.test(nm) ? FLIGHT : PALETTE[k++ % PALETTE.length]);
  const fPhase = new Int16Array(n).fill(-1);
  phases.forEach((p, pi) => { const a = Math.max(0, Math.round(p.t0 * rec.fps)), b = Math.min(n - 1, Math.round(p.t1 * rec.fps)); for (let f = a; f <= b; f++) fPhase[f] = pi; });
  const pk = rec.peak || {};
  const arg = (xs) => xs?.length ? xs.reduce((bi, v, i, a) => (v > a[bi] ? i : bi), 0) : -1;
  return { ...rec, J, u, w, mU, mW, mE, k1, dur, phases, colorOf, fPhase, peakJ: { u: arg(pk.u), w: arg(pk.w), e: arg(pk.e) } };
}

function hexagon(knee) { return [[knee, 1], [1, 0], [1, -1], [-knee, -1], [-1, 0], [-1, 1]]; }
function marginHex(knee, lim) {
  // inner region |u| <= tau, |w| <= vel, |(1-knee) u + w| <= env, traced as a convex polygon in (w, u)
  const k1 = 1 - knee, T = lim.tau, V = lim.vel, E = lim.env, pts = [];
  const add = (w, u) => pts.push([w, u]);
  const wTop = Math.min(V, E - k1 * T), wBot = Math.max(-V, -E + k1 * T);
  add(wTop, T);
  if (wTop < V) add(V, (E - V) / k1 < T ? Math.max(-T, (E - V) / k1) : T); else add(V, T);
  add(V, -T); add(wBot, -T);
  if (wBot > -V) add(-V, Math.min(T, (-E + V) / k1)); else add(-V, -T);
  add(-V, T);
  return pts;
}
function niceTicks(lo, hi, count = 5) {
  const span = hi - lo, raw = span / count, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) || raw;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.abs(v) < 1e-9 ? 0 : v); return out;
}

function mkLayer(host) {
  const base = document.createElement('canvas'), top = document.createElement('canvas');
  base.className = 'tn-base'; top.className = 'tn-top'; host.replaceChildren(base, top);
  const L = { host, base, top, w: 0, h: 0, dpr: 1 };
  L.size = () => {
    const w = host.clientWidth, h = host.clientHeight, dpr = Math.min(2, window.devicePixelRatio || 1);
    if (!w || !h) return false;
    if (w !== L.w || h !== L.h || dpr !== L.dpr) { for (const c of [base, top]) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); } Object.assign(L, { w, h, dpr }); }
    return true;
  };
  L.ctx = (c) => { const g = c.getContext('2d'); g.setTransform(L.dpr, 0, 0, L.dpr, 0, 0); return g; };
  return L;
}

function create(prefix, opts = {}) {
  const $ = (s) => document.getElementById(prefix + s), card = document.getElementById(prefix);
  if (!card) return null;
  const A = mkLayer($('A')), B = mkLayer($('B')), sel = $('Joint'), btn = $(opts.btn || 'Btn');
  const S = { data: null, joint: -1, t: 0, visible: true, open: opts.defaultOpen ?? (window.innerWidth >= 1040), mapA: null, mapB: null };
  const syncOpen = () => {
    const show = Boolean(S.data && S.open);
    card.hidden = !show;
    if (btn) { btn.hidden = !S.data; btn.setAttribute('aria-pressed', String(S.open)); }
    if (show) requestAnimationFrame(redraw);
  };
  btn?.addEventListener('click', () => { S.open = !S.open; syncOpen(); });
  const frameAt = (t) => { const d = S.data; return Math.max(0, Math.min(d.n - 1, t * d.fps)); };
  const lerp = (arr, fi, stride = 1, off = 0) => { const i0 = Math.floor(fi), i1 = Math.min(i0 + 1, S.data.n - 1), a = fi - i0; return arr[i0 * stride + off] * (1 - a) + arr[i1 * stride + off] * a; };
  const phaseColor = (f) => { const d = S.data, pi = d.fPhase[Math.round(f)]; return pi >= 0 ? d.colorOf.get(baseName(d.phases[pi].name)) : '#4b5563'; };

  function drawA() {
    if (!S.data || !S.open || !A.size()) return;
    const d = S.data, g = A.ctx(A.base), W = A.w, H = A.h, j = S.joint, phys = j >= 0, compact = W < 330;
    g.clearRect(0, 0, W, H);
    const sw = phys ? d.wMax[j] : 1, su = phys ? d.tauMax[j] : 1, R = 1.08;
    const padL = compact ? 32 : 44, padR = 8, padT = 8, padB = compact ? 26 : 34, x0 = padL, x1 = W - padR, y0 = padT, y1 = H - padB;
    const sx = (w) => x0 + ((w / sw + R) / (2 * R)) * (x1 - x0), sy = (u) => y1 - ((u / su + R) / (2 * R)) * (y1 - y0);
    S.mapA = { sx, sy, sw, su };
    g.font = compact ? '500 9.5px Inter, system-ui, sans-serif' : FONT; g.fillStyle = INK2; g.lineWidth = 1;
    const tx = phys ? niceTicks(-R * sw, R * sw, compact ? 3 : 4) : (compact ? [-1, 0, 1] : [-1, -0.5, 0, 0.5, 1]);
    const ty = phys ? niceTicks(-R * su, R * su, compact ? 3 : 4) : (compact ? [-1, 0, 1] : [-1, -0.5, 0, 0.5, 1]);
    for (const v of tx) { const x = Math.round(sx(v)) + 0.5; g.strokeStyle = v === 0 ? AXIS : GRID; g.beginPath(); g.moveTo(x, y0); g.lineTo(x, y1); g.stroke(); g.textAlign = 'center'; g.fillText(phys ? String(+v.toFixed(1)) : String(v), x, y1 + 11); }
    for (const v of ty) { const y = Math.round(sy(v)) + 0.5; g.strokeStyle = v === 0 ? AXIS : GRID; g.beginPath(); g.moveTo(x0, y); g.lineTo(x1, y); g.stroke(); g.textAlign = 'right'; g.fillText(phys ? String(+v.toFixed(0)) : String(v), x0 - 4, y + 3); }
    g.textAlign = 'center'; g.fillStyle = INK2; g.fillText(phys ? 'Vel [rad/s]' : 'q̇ / ω_max', (x0 + x1) / 2, H - 2);
    g.save(); g.translate(9, (y0 + y1) / 2); g.rotate(-Math.PI / 2); g.fillText(phys ? 'Torque [N·m]' : 'τ / τ_max', 0, 0); g.restore();
    const poly = (pts) => { g.beginPath(); pts.forEach(([w, u], i) => (i ? g.lineTo(sx(w * sw), sy(u * su)) : g.moveTo(sx(w * sw), sy(u * su)))); g.closePath(); };
    poly(marginHex(d.knee, d.lim)); g.fillStyle = 'rgba(63,127,192,.07)'; g.fill(); g.strokeStyle = MARGIN; g.lineWidth = 1.5; g.setLineDash([]); g.stroke();
    poly(hexagon(d.knee)); g.strokeStyle = LIMIT; g.lineWidth = 1.6; g.setLineDash([6, 4]); g.stroke(); g.setLineDash([]);
    const joints = phys ? [j] : [...Array(d.J).keys()];
    g.lineJoin = 'round'; g.lineCap = 'round';
    for (const jj of joints) {
      g.lineWidth = phys ? 1.8 : 1; g.globalAlpha = phys ? 0.95 : 0.42;
      let prevC = null; g.beginPath();
      for (let f = 0; f < d.n; f++) {
        const c = phaseColor(f), x = sx(d.w[f * d.J + jj] * sw), y = sy(d.u[f * d.J + jj] * su);
        if (c !== prevC) { if (prevC) { g.lineTo(x, y); g.strokeStyle = prevC; g.stroke(); g.beginPath(); } g.moveTo(x, y); prevC = c; } else g.lineTo(x, y);
      }
      if (prevC) { g.strokeStyle = prevC; g.stroke(); }
    }
    g.globalAlpha = 1;
    if (!phys) {
      const mark = (jj, key) => { if (jj < 0) return; let bf = 0, bv = -1; for (let f = 0; f < d.n; f++) { const x = d.u[f * d.J + jj], y = d.w[f * d.J + jj], v = key === 'u' ? Math.abs(x) : key === 'w' ? Math.abs(y) : Math.abs(d.k1 * x + y); if (v > bv) (bv = v, bf = f); }
        const X = sx(d.w[bf * d.J + jj]), Y = sy(d.u[bf * d.J + jj]); g.strokeStyle = INK; g.lineWidth = 2; g.beginPath(); g.moveTo(X - 4, Y - 4); g.lineTo(X + 4, Y + 4); g.moveTo(X + 4, Y - 4); g.lineTo(X - 4, Y + 4); g.stroke(); };
      mark(d.peakJ.u, 'u'); mark(d.peakJ.w, 'w'); mark(d.peakJ.e, 'e');
    }
  }

  function seriesFor() {
    const d = S.data, j = S.joint;
    if (j < 0) return [d.mU, d.mW, d.mE];
    const U = new Float32Array(d.n), Wv = new Float32Array(d.n), E = new Float32Array(d.n);
    for (let f = 0; f < d.n; f++) { const x = d.u[f * d.J + j], y = d.w[f * d.J + j]; U[f] = Math.abs(x); Wv[f] = Math.abs(y); E[f] = Math.abs(d.k1 * x + y); }
    return [U, Wv, E];
  }

  function drawB() {
    if (!S.data || !S.open || !B.size()) return;
    const d = S.data, g = B.ctx(B.base), W = B.w, H = B.h, compact = W < 340, [U, Wv, E] = (S.series = seriesFor());
    g.clearRect(0, 0, W, H);
    const peak = Math.max(1.0, ...[U, Wv, E].map((a) => a.reduce((m, v) => Math.max(m, v), 0)));
    const ymax = Math.max(1.12, Math.ceil(peak * 1.06 * 20) / 20), padL = compact ? 28 : 36, padR = 8, padT = compact ? 18 : 32, padB = compact ? 26 : 34;
    const x0 = padL, x1 = W - padR, y0 = padT, y1 = H - padB, sx = (t) => x0 + (t / Math.max(1e-6, d.dur)) * (x1 - x0), sy = (v) => y1 - (v / ymax) * (y1 - y0);
    S.mapB = { sx, sy, x0, x1, y0, y1 };
    for (const p of d.phases) {
      const a = sx(Math.max(0, p.t0)), b = sx(Math.min(d.dur, p.t1)), c = d.colorOf.get(baseName(p.name));
      g.fillStyle = c; g.globalAlpha = 0.1; g.fillRect(a, y0, Math.max(0, b - a), y1 - y0); g.globalAlpha = 1;
      if (!compact && b - a > 40) { g.font = '600 10.5px Inter, system-ui, sans-serif'; g.fillStyle = c; g.textAlign = 'center'; const lbl = baseName(p.name); const tw = g.measureText(lbl).width; if (tw < b - a - 4) g.fillText(lbl, (a + b) / 2, y0 - 5); }
    }
    g.font = compact ? '500 9.5px Inter, system-ui, sans-serif' : FONT; g.lineWidth = 1;
    for (const v of niceTicks(0, ymax, compact ? 4 : 5)) { const y = Math.round(sy(v)) + 0.5; g.strokeStyle = GRID; g.beginPath(); g.moveTo(x0, y); g.lineTo(x1, y); g.stroke(); g.fillStyle = INK2; g.textAlign = 'right'; g.fillText(v.toFixed(v % 1 ? 1 : 0), x0 - 4, y + 3); }
    for (const v of niceTicks(0, d.dur, Math.max(3, Math.min(6, Math.floor((x1 - x0) / 52))))) { const x = Math.round(sx(v)) + 0.5; g.strokeStyle = AXIS; g.beginPath(); g.moveTo(x, y1); g.lineTo(x, y1 + 3); g.stroke(); g.fillStyle = INK2; g.textAlign = 'center'; g.fillText(String(+v.toFixed(1)), x, y1 + 12); }
    g.strokeStyle = AXIS; g.beginPath(); g.moveTo(x0, Math.round(y1) + 0.5); g.lineTo(x1, Math.round(y1) + 0.5); g.stroke();
    g.fillStyle = INK2; g.textAlign = 'center'; g.fillText('Time [s]', (x0 + x1) / 2, H - 2);
    const hl = (v, c, dash) => { const y = Math.round(sy(v)) + 0.5; g.strokeStyle = c; g.setLineDash(dash); g.lineWidth = 1.4; g.beginPath(); g.moveTo(x0, y); g.lineTo(x1, y); g.stroke(); g.setLineDash([]); };
    hl(1.0, LIMIT, [6, 4]); hl(d.lim.tau, MARGIN, [2, 3]); if (Math.abs(d.lim.env - d.lim.tau) > 0.004) hl(d.lim.env, MARGIN, [2, 3]);
    const buckets = Math.max(200, Math.round((x1 - x0) * 1.5));
    for (const [arr, c] of [[Wv, C_VEL], [E, C_ENV], [U, C_TAU]]) {
      g.strokeStyle = c; g.lineWidth = 1.7; g.lineJoin = 'round'; g.beginPath();
      if (d.n <= buckets * 2) {
        for (let f = 0; f < d.n; f++) { const x = sx(f / d.fps), y = sy(arr[f]); f ? g.lineTo(x, y) : g.moveTo(x, y); }
      } else {
        // Min/max peak-preserving envelope downsampling so narrow spikes on long trajectories are never missed.
        g.moveTo(sx(0), sy(arr[0]));
        for (let bi = 0; bi < buckets; bi++) {
          const f0 = Math.floor((bi * d.n) / buckets), f1 = Math.min(d.n, Math.floor(((bi + 1) * d.n) / buckets));
          if (f0 >= f1) continue;
          let loI = f0, hiI = f0, loV = arr[f0], hiV = arr[f0];
          for (let f = f0 + 1; f < f1; f++) {
            const v = arr[f];
            if (v < loV) (loV = v, loI = f);
            if (v > hiV) (hiV = v, hiI = f);
          }
          if (loI <= hiI) { g.lineTo(sx(loI / d.fps), sy(loV)); if (hiI !== loI) g.lineTo(sx(hiI / d.fps), sy(hiV)); }
          else { g.lineTo(sx(hiI / d.fps), sy(hiV)); g.lineTo(sx(loI / d.fps), sy(loV)); }
        }
        g.lineTo(sx((d.n - 1) / d.fps), sy(arr[d.n - 1]));
      }
      g.stroke();
    }
  }

  function overlay() {
    if (!S.data || !S.visible || !S.open) return;
    const d = S.data, fi = frameAt(S.t), f = Math.round(fi);
    if (S.mapA && A.w) {
      const g = A.ctx(A.top), { sx, sy, sw, su } = S.mapA; g.clearRect(0, 0, A.w, A.h);
      const joints = S.joint >= 0 ? [S.joint] : [...Array(d.J).keys()], col = phaseColor(fi);
      if (S.joint >= 0) {
        g.strokeStyle = col; g.lineWidth = 3.2; g.globalAlpha = 0.55; g.lineCap = 'round'; g.beginPath();
        const f0 = Math.max(0, Math.floor(fi - 0.35 * d.fps));
        for (let k = f0; k <= Math.floor(fi); k++) { const x = sx(d.w[k * d.J + S.joint] * sw), y = sy(d.u[k * d.J + S.joint] * su); k === f0 ? g.moveTo(x, y) : g.lineTo(x, y); }
        g.stroke(); g.globalAlpha = 1;
      }
      for (const j of joints) {
        const x = sx(lerp(d.w, fi, d.J, j) * sw), y = sy(lerp(d.u, fi, d.J, j) * su);
        g.beginPath(); g.arc(x, y, S.joint >= 0 ? 6 : 3.6, 0, 2 * Math.PI); g.fillStyle = col; g.fill(); g.lineWidth = 1.5; g.strokeStyle = '#fff'; g.stroke();
      }
    }
    if (S.mapB && B.w && S.series) {
      const g = B.ctx(B.top), { sx, sy, y0, y1 } = S.mapB, x = sx(fi / d.fps); g.clearRect(0, 0, B.w, B.h);
      g.strokeStyle = INK; g.lineWidth = 1.2; g.beginPath(); g.moveTo(Math.round(x) + 0.5, y0); g.lineTo(Math.round(x) + 0.5, y1); g.stroke();
      const vals = S.series.map((a) => lerp(a, fi));
      [[vals[1], C_VEL], [vals[2], C_ENV], [vals[0], C_TAU]].forEach(([v, c]) => { g.beginPath(); g.arc(x, sy(v), 4, 0, 2 * Math.PI); g.fillStyle = c; g.fill(); g.lineWidth = 1.5; g.strokeStyle = '#fff'; g.stroke(); });
      const compact = B.w < 340;
      g.font = compact ? '500 9.5px "JetBrains Mono", ui-monospace, monospace' : MONO; g.textAlign = 'left';
      const txt = compact ? `τ ${fx(vals[0])}  ω ${fx(vals[1])}  TN ${fx(vals[2])}` : `t ${fx(fi / d.fps)} s   τ ${fx(vals[0])}   ω ${fx(vals[1])}   T–N ${fx(vals[2])}`;
      const tw = g.measureText(txt).width, rx = Math.max(S.mapB.x0, S.mapB.x1 - tw - 6);
      g.fillStyle = 'rgba(255,255,255,.92)'; g.fillRect(rx, 1, tw + 6, 13); g.fillStyle = INK; g.fillText(txt, rx + 3, 11);
      void f;
    }
  }

  function pills() {
    const d = S.data, j = S.joint, pk = d.peak || {}, box = $('Pills');
    const pick = (key, arr) => (j >= 0 ? pk[key]?.[j] : Math.max(...(pk[key] || [0]))) ?? arr.reduce((m, v) => Math.max(m, v), 0);
    const items = [['τ', pick('u', d.mU), C_TAU, 'Peak |τ| / τ_max'], ['ω', pick('w', d.mW), C_VEL, 'Peak |q̇| / ω_max'], ['T–N', pick('e', d.mE), C_ENV, 'Peak |0.3 u + w| (PMSM envelope ratio)']];
    box.replaceChildren(...items.map(([k, v, c, tt]) => {
      const s = document.createElement('span'), b = document.createElement('b');
      s.className = 'tn-pill'; s.title = tt + (j < 0 ? ` · ${pretty(d.joints[d.peakJ[k === 'τ' ? 'u' : k === 'ω' ? 'w' : 'e']] || '')}` : '');
      s.style.setProperty('--c', c); b.textContent = fx(v);
      s.append(document.createElement('i'), document.createTextNode(`${k} `), b);
      return s;
    }));
  }

  function legend() {
    const d = S.data, box = $('Leg'), names = [...d.colorOf.keys()];
    const sw = (cls, txt, c) => {
      const s = document.createElement('span');
      s.className = 'tn-li ' + cls;
      if (c) s.style.setProperty('--c', c);
      s.append(document.createElement('i'), document.createTextNode(String(txt)));
      return s;
    };
    box.replaceChildren(sw('lim', 'Limit'), sw('mar', 'Margin'), sw('ln', 'τ', C_TAU), sw('ln', 'ω', C_VEL), sw('ln', 'T–N', C_ENV),
      ...names.slice(0, 5).map((n) => sw('ph', n, d.colorOf.get(n))));
  }

  function fillJoints() {
    const d = S.data, prev = S.joint >= 0 ? d.joints[S.joint] : null;
    const o = (v, t) => { const n = document.createElement('option'); n.value = String(v); n.textContent = t; return n; };
    sel.replaceChildren(o(-1, `All ${d.J} joints (normalized)`), ...d.joints.map((n, i) => o(i, `${pretty(n)}${d.peak?.e ? ` · T–N ${fx(d.peak.e[i])}` : ''}`)));
    S.joint = prev && d.joints.includes(prev) ? d.joints.indexOf(prev) : -1; sel.value = String(S.joint);
  }

  const redraw = () => { if (!S.data) return; drawA(); drawB(); overlay(); };
  sel.addEventListener('change', () => { S.joint = Number(sel.value); pills(); redraw(); });
  new ResizeObserver(() => requestAnimationFrame(redraw)).observe(card);
  new IntersectionObserver(([e]) => { S.visible = e.isIntersecting; if (S.visible) overlay(); }, { rootMargin: '120px 0px' }).observe(card);
  const scrubAt = (clientX) => { if (!S.data || !S.mapB || !opts.onScrub) return; const r = B.host.getBoundingClientRect(), { x0, x1 } = S.mapB; opts.onScrub(Math.max(0, Math.min(S.data.dur, ((clientX - r.left - x0) / Math.max(1, x1 - x0)) * S.data.dur))); };
  let drag = false;
  B.host.addEventListener('pointerdown', (e) => { if (!opts.canScrub?.()) return; drag = true; B.host.setPointerCapture?.(e.pointerId); scrubAt(e.clientX); });
  B.host.addEventListener('pointermove', (e) => { if (drag) scrubAt(e.clientX); });
  for (const ev of ['pointerup', 'pointercancel']) B.host.addEventListener(ev, () => { drag = false; });
  const syncAria = () => {
    if (!S.data) return;
    const pct = S.data.dur > 0 ? Math.round(100 * (S.t / S.data.dur)) : 0;
    B.host.setAttribute('aria-valuenow', String(pct));
    B.host.setAttribute('aria-valuetext', `${S.t.toFixed(2)} s of ${S.data.dur.toFixed(2)} s`);
  };
  B.host.addEventListener('keydown', (e) => {
    if (!S.data || !opts.canScrub?.() || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
    e.preventDefault();
    const next = e.key === 'Home' ? 0 : e.key === 'End' ? S.data.dur : Math.max(0, Math.min(S.data.dur, S.t + (e.key === 'ArrowLeft' ? -0.05 : 0.05)));
    opts.onScrub(next);
  });

  return {
    setData(rec, phases, sub) {
      if (!rec) return this.clear(sub);
      S.data = decode(rec, phases); S.t = 0; card.classList.remove('tn-empty');
      if (sub && $('Sub')) $('Sub').textContent = sub;
      B.host.classList.toggle('can-scrub', Boolean(opts.canScrub?.()));
      syncAria();
      fillJoints(); pills(); legend(); sel.disabled = false; syncOpen();
    },
    clear(msg) {
      S.data = null; S.mapA = S.mapB = null; card.hidden = true; card.classList.add('tn-empty');
      B.host.setAttribute('aria-valuenow', '0'); B.host.removeAttribute('aria-valuetext');
      if (btn) btn.hidden = true;
      for (const L of [A, B]) if (L.size()) for (const c of [L.base, L.top]) L.ctx(c).clearRect(0, 0, L.w, L.h);
      $('Pills').replaceChildren(); $('Leg').replaceChildren(); sel.replaceChildren(); sel.disabled = true;
      if (msg && $('Sub')) $('Sub').textContent = msg;
    },
    setOpen(on) { S.open = Boolean(on); syncOpen(); },
    isOpen() { return S.open; },
    setTime(t) { if (!S.data) return; S.t = Math.max(0, Math.min(S.data.dur, t)); syncAria(); overlay(); },
    syncScrub() { B.host.classList.toggle('can-scrub', Boolean(opts.canScrub?.())); },
    get data() { return S.data; },
  };
}

window.TNScope = { create, decode, hexagon, marginHex };
})();
