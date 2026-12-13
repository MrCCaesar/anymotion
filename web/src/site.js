// AnyMotion project page: AnyTO engine + AnyFlip live WASM/ONNX sandbox + AnyTask 3D playground.
(() => {
'use strict';
const $ = (id) => document.getElementById(id), site = window.SiteData;
const { bindSeg, setPlayBtn, tickCtrl, bindTransport, decodeTrack: _decodeTrack } = window.AnyMotionStage;
const decodeTrack = (bytes, frames, joints, fps, posScale) => _decodeTrack(bytes, frames, joints, fps, site.units, posScale);
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches, VQ = '?v=__BUILD_HASH__';
const NS = 'http://www.w3.org/2000/svg', GLYPH = { pause: 'M4 2.5h3.4v13H4zM10.6 2.5H14v13h-3.4z', play: 'M5 2.5v13l10.5-6.5z' };
const store = { get: (k) => { try { return localStorage.getItem('anymotion.' + k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem('anymotion.' + k, v); } catch {} } };
const fmt = (x, d = 1) => (x == null || !Number.isFinite(x) ? '—' : Number(x).toFixed(d));
const b64Bytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
const once = (fn) => { let p = null; return () => (p ||= fn().catch((e) => { p = null; throw e; })); };
const cache = new Map(), meshProgress = new Map(), readyModels = new Set(), readyClips = new Set();
const memo = (key, fn) => { if (!cache.has(key)) { const p = fn(); p.catch(() => cache.delete(key)); cache.set(key, p); } return cache.get(key); };
function el(tag, props = {}, ...kids) {
  const n = Object.assign(document.createElement(tag), props);
  for (const k of kids.flat()) if (k != null) n.append(k);
  return n;
}
function svgEl(tag, attrs = {}, parent = null) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) n.setAttribute(k, String(v));
  if (parent) parent.appendChild(n);
  return n;
}
const loadScript = (src) => new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = () => (s.remove(), res()); s.onerror = () => (s.remove(), rej(Error('failed: ' + src))); document.head.append(s); });
const loadEngine = once(async () => { await loadScript('vendor/three/three.min.js'); await loadScript('viewer.js' + VQ); await loadScript('live.js' + VQ); });
async function gunzip(blob) {
  const h = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
  return (h[0] === 0x1f && h[1] === 0x8b) ? new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer() : blob.arrayBuffer();
}
const rawMesh = (name) => memo('mesh:' + name, async () => {
  const res = await fetch(`data/${name}.mesh${VQ}`); if (!res.ok) throw Error(`mesh ${name}: HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length')), rd = res.body.getReader(), chunks = [];
  for (let got = 0; ;) {
    const { done, value } = await rd.read(); if (done) break;
    chunks.push(value); got += value.byteLength; if (total) meshProgress.get(name)?.(Math.min(1, got / total));
  }
  return gunzip(new Blob(chunks));
});
const robotMeta = (name) => memo('meta:' + name, async () => {
  if (!site.robots[name]) await loadScript(`data/${name}.js${VQ}`);
  const r = site.robots[name]; if (!r.byId) r.byId = new Map(r.rows.map((row) => [row.id, row])); return r;
});
const clipTrack = (robot, row) => memo('clip:' + row.asset, async () => {
  if (!site.clips[row.asset]) await loadScript(`clips/${row.asset}.js${VQ}`);
  const out = decodeTrack(b64Bytes(site.clips[row.asset]), row.frames, robot.model.jointCount, site.fps, site.units.position);
  readyClips.add(row.asset); return out;
});

// ------------------------------------------------------------------ naming & nav
const MOTIONS = [['pitch', 'Flip'], ['twist', 'Flip + half twist'], ['roll', 'Side flip'], ['jump', 'Jump'], ['none', 'Transition']];
const DIR_ORDER = { pitch: ['back', 'front'], twist: ['back', 'front'], roll: ['left', 'right'], jump: ['0', '180', '360'], none: [''] };
const DIR_NAME = { back: 'Backward', front: 'Forward', left: 'Left', right: 'Right', '0': 'None', '180': '180°', '360': '360°', '': '' };
const dirOf = (r) => (r.middle.action === 'jump' ? String(Math.round(r.middle.yaw || 0)) : r.middle.direction || ''), windOf = (r) => r.middle.winding || 0;
function actionName(row) {
  const m = row.middle, a = m.action, deg = row.angle || 360;
  if (a === 'none') return 'Stance change';
  if (a === 'jump') return m.yaw ? `${Math.round(m.yaw)}° spin jump` : 'Jump';
  if (a === 'roll') return (m.direction === 'left' ? 'Left' : 'Right') + ' side flip' + (deg === 360 ? '' : ` ${deg}°`);
  const base = m.direction === 'back' ? 'Backflip' : 'Frontflip';
  return (deg === 360 ? base : deg === 720 ? 'Double ' + base.toLowerCase() : `${deg}° ${base.toLowerCase()}`) + (a === 'twist' ? ' with half twist' : '');
}
function stanceName(robot, code) {
  const w = (site.summary[robot]?.spec?.wheels ?? 0) > 0;
  return ({ Q: w ? 'Four wheels' : 'Four feet', H: w ? 'Rear wheels' : 'Hind feet', F: w ? 'Front wheels' : 'Front feet', stand: 'Standing', all4: 'All fours', handstand: 'Handstand' })[code] || code;
}
(() => {
  const nav = document.querySelector('.nav'), toggle = $('navToggle'), drawer = $('mobileNav');
  let lastY = scrollY, tick = false;
  const setDrawer = (open) => {
    if (!toggle || !drawer) return;
    drawer.hidden = !open;
    toggle.setAttribute('aria-expanded', String(open));
    if (open) nav.classList.remove('away');
  };
  toggle?.addEventListener('click', (e) => { e.stopPropagation(); setDrawer(drawer.hidden); });
  drawer?.addEventListener('click', (e) => { if (e.target.closest('a')) setDrawer(false); });
  document.addEventListener('click', (e) => { if (drawer && !drawer.hidden && !drawer.contains(e.target) && !nav.contains(e.target)) setDrawer(false); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && drawer && !drawer.hidden) { setDrawer(false); toggle?.focus(); } });
  addEventListener('resize', () => { if (innerWidth > 920 && drawer && !drawer.hidden) setDrawer(false); });
  addEventListener('scroll', () => {
    if (tick) return; tick = true;
    requestAnimationFrame(() => {
      const y = scrollY, drawerOpen = drawer && !drawer.hidden;
      if (y < 80 || y < lastY - 24 || drawerOpen) (nav.classList.remove('away'), (lastY = y));
      else if (y > lastY + 24 && !nav.contains(document.activeElement)) (nav.classList.add('away'), (lastY = y));
      tick = false;
    });
  }, { passive: true });
  const rv = new IntersectionObserver((es) => { for (const e of es) if (e.isIntersecting) (e.target.classList.add('in'), rv.unobserve(e.target)); }, { rootMargin: '0px 0px -6% 0px' });
  document.querySelectorAll('.rv').forEach((n) => rv.observe(n));
  const links = [...document.querySelectorAll('#pillarNav a[data-pillar], #mobileNav a[data-pillar]')];
  const owner = { anyto: 'anyto', anyflip: 'anyflip', results: 'results', anytask: 'anytask', citation: 'citation' };
  const pObs = new IntersectionObserver((es) => {
    for (const e of es) if (e.isIntersecting) links.forEach((a) => a.classList.toggle('active', a.dataset.pillar === owner[e.target.id]));
  }, { rootMargin: '-35% 0px -55% 0px' });
  Object.keys(owner).forEach((id) => { const s = $(id); if (s) pObs.observe(s); });
})();

// ------------------------------------------------------------------ overview: hero banner, trilogy cards & shared numbers
const flipTot = () => {
  const rows = site.order.map((n) => site.summary[n]).filter(Boolean), t = rows.map((s) => s.tracker).filter(Boolean), sum = (xs, k) => xs.reduce((a, x) => a + (x?.[k] || 0), 0);
  const fb = site.anyflipBench || {}, to = fb.to || {}, mi = fb.mimic || {};
  return { robots: rows.length, tasks: to.tasks ?? sum(rows.map((s) => s.study), 'tasks'), converged: to.converged ?? sum(rows.map((s) => s.study), 'converged'),
    clips: mi.clips ?? sum(t, 'clips'), gpu: mi.gpuStrict ?? sum(t, 'success'), cpu: mi.cpuStrict ?? sum(t, 'cpuSuccess'), agree: mi.agree ?? sum(t, 'agree'), to, mi };
};
const hms = (s) => { if (s == null) return '—'; s = Math.round(s); const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60; return h ? `${h}h ${String(m).padStart(2, '0')}m` : `${m}m ${String(r).padStart(2, '0')}s`; };
const HOST_FALLBACK = 'AMD Ryzen 9 9950X (16 cores), 1× RTX 4090, Ubuntu 22.04, Python 3.13, CasADi 3.8.2, IPOPT 3.14.19 + MUMPS';
const envLine = (e) => { e = e || {}; return [e.cpu, e.gpu, e.os, e.python && `Python ${e.python}`, e.casadi && `CasADi ${e.casadi}`, e.ipopt && `IPOPT ${e.ipopt} + ${e.linear_solver}`, e.mujoco && `MuJoCo ${e.mujoco}`, e.pytorch && `PyTorch ${e.pytorch}`, e.date_utc && `measured ${e.date_utc}`].filter(Boolean).join(' · '); };
const dlRows = (rows) => rows.filter(Boolean).map(([k, v]) => el('div', {}, el('dt', { textContent: k }), el('dd', { textContent: v })));
const setStatus = (st, lbl, cls, text) => { st.hidden = false; st.className = 'status' + (cls ? ' ' + cls : ''); lbl.textContent = text; };
const liveStatus = (st, lbl, m, passText) => (m.error ? setStatus(st, lbl, 'bad', 'Policy error') : !m.done ? setStatus(st, lbl, '', m.pushed ? `Pushed ${m.pushed}×` : 'Live') : m.success ? setStatus(st, lbl, 'good', passText)
  : setStatus(st, lbl, 'bad', m.failedAt >= 0 ? `Fell ${(m.failedAt * m.dt).toFixed(1)} s` : 'Missed'));
const kpiList = (host, items) => { if (host) host.replaceChildren(...items.filter(Boolean).map(([v, k]) => el('div', {}, el('dd', { textContent: v }), el('dt', { textContent: k })))); };
function setupOverview() {
  const m = site.media || {}, L = site.links || {}, f = flipTot(), a = site.anyto || {}, b = a.batch || {}, exts = site.extensions || [];
  const extCount = exts.length || 15, totalTasks = (f.tasks || 489) + extCount;
  document.querySelectorAll('[data-k="flipTasks"]').forEach((n) => (n.textContent = String(f.tasks)));
  document.querySelectorAll('[data-k="taskCount"]').forEach((n) => (n.textContent = String(extCount)));
  document.querySelectorAll('[data-k="totalTasks"]').forEach((n) => (n.textContent = String(totalTasks)));
  const at = site.anytask || {};
  document.querySelectorAll('[data-k="taskPass"]').forEach((n) => (n.textContent = String(at.mimicLiveCount ?? at.mimicPassed ?? '—')));
  document.querySelectorAll('a[data-link]').forEach((n) => { const u = L[n.dataset.link] || L[n.dataset.link.replace('Bench', '')]; if (u) n.href = u; });
  if (m.heroImage) {
    const img = $('heroImg'); if (m.heroSize) { img.width = m.heroSize[0]; img.height = m.heroSize[1]; }
    img.src = m.heroImage + VQ; $('heroArt').hidden = false;
  } else if (m.hero) $('heroStage').hidden = false;
  const tags = (id, xs) => { const n = $(id); if (n) n.replaceChildren(...xs.filter(Boolean).map((t) => el('span', { textContent: t }))); };
  const B = a.bench || {};
  tags('tcTagsAnyto', [`${totalTasks} tasks`, '0 custom constraints', '1 shared cost']);
  tags('tcTagsAnyflip', [`${f.robots} robots`, `${f.gpu}/${f.clips} closed-loop pass`]);
  const atLive = at.mimicLiveCount ?? at.mimicPassed;
  tags('tcTagsAnytask', [`${extCount} tasks`, atLive != null ? `${atLive}/${extCount} CPU ONNX live` : null]);
}

function setupAnyTO() {
  const a = site.anyto || {}, B = a.bench || {}, b = a.batch || {}, pol = a.policy || {}, uni = a.unified || {};
  if ($('anytoCode') && a.codeUrl) $('anytoCode').href = a.codeUrl;
  const totalTasks = uni.totalTasks, nCustom = uni.customConstraints;
  const sym = (a.formulation || []).find((x) => x.k === 'Symmetry'), symX = sym?.v?.match(/^[\d.–-]+×/)?.[0];
  const qMeds = ['l2', 'l2w', 'as2', 'as2w'].map((r) => site.summary[r]?.study?.solveMedian).filter((v) => v != null);
  const g1Med = site.summary.g1?.study?.solveMedian;
  const medKpi = qMeds.length && g1Med != null
    ? [`${fmt(Math.min(...qMeds), 1)}–${fmt(Math.max(...qMeds), 1)} s · ${fmt(g1Med, 0)} s`, 'median single-stunt solve, quadrupeds / 29-DoF G1 (parametric v5 + adaptive interior)']
    : (pol.defaultS != null ? [`${fmt(pol.defaultS, 1)} s · ${fmt(pol.g1DefaultS, 0)} s`, 'single-stunt solve, quadruped / 29-DoF humanoid (idle CPU)'] : null);
  kpiList($('anytoKpis'), [
    [`${nCustom} / ${totalTasks}`, 'tasks needing a custom constraint'],
    medKpi,
    B.audit_250hz_ms != null ? [`${fmt(B.audit_250hz_ms, 2)} ms`, `250 Hz physics audit of a G1 trajectory (${fmt(B.audit_speedup_x, 1)}× over scalar RNEA)`] : null,
    symX ? [symX, 'smaller NLP from the exact sagittal mirror subspace'] : null,
  ]);
  const head = (...h) => el('thead', {}, el('tr', {}, ...h.map((x) => { const th = el('th'); th.innerHTML = x; return th; })));
  $('anytoUnifiedFlow').replaceChildren(...uni.flow.map((s) => el('div', { className: 'unified-step' }, el('span', { textContent: s.step }), el('b', { textContent: s.title }), el('p', { textContent: s.detail }))));
  $('anytoPrimitives').replaceChildren(head('Primitive', 'Declarative Spec', 'Physical Semantics', 'Task Coverage'),
    el('tbody', {}, ...uni.primitives.map((p) => el('tr', {}, ...[p.kind, p.spec, p.semantics, p.coverage].map((t) => el('td', { textContent: t }))))));
  $('anytoProofs')?.replaceChildren(...(a.proofs || []).map((p) => el('div', { className: 'proof-item' }, el('span', { className: 'proof-id', textContent: p.id }), el('div', {}, el('b', { textContent: `${p.name} · ` }), el('span', { textContent: p.detail })))));
  const tr = (...c) => el('tr', {}, ...c.map((x, i) => (i === 1 && typeof x === 'string' ? el('td', {}, el('b', { className: 'hi', textContent: x })) : el('td', { textContent: x ?? '—' }))));
  const g1 = (a.scaling || []).find((r) => r.robot === 'g1'), ms = B.monoped_standalone, ct = B.coupled_toss_standalone, sv = a.solvers || [];
  const hot = [
    B.load_robot_g1_ms != null ? tr('load_robot("g1")', `${fmt(B.load_robot_g1_ms, 2)} ms`, 'Single-parse MJCF, cached collision spheres') : null,
    B.audit_250hz_ms != null ? tr('250 Hz audit, G1 (29 DoF)', `${fmt(B.audit_250hz_ms, 2)} ms`, `${fmt(B.audit_speedup_x, 1)}× over scalar RNEA`) : null,
    g1?.rneaMs != null ? tr('RNEA batch, G1', `${fmt(g1.rneaMs * 1000, 0)} µs`, `${fmt(g1.rneaX, 1)}× over scalar`) : null,
    ms ? tr('Minimal hopper TO', `${fmt(ms.vm_wall_s, 2)} s`, `${ms.iters} IPOPT iterations`) : null,
    ct ? tr('Coupled toss TO (2 bodies)', `${fmt(ct.vm_wall_s, 2)} s`, `${ct.iters} IPOPT iterations`) : null,
    ...sv.map((x) => tr(`Linear solver: ${String(x.solver).toUpperCase()}`, `${fmt(x.wall_s, 2)} s`, x.solver === 'mumps' ? `default (hopper, ${x.iters} iters)` : `hopper, same ${x.iters} iterations`)),
  ].filter(Boolean);
  $('anytoBench')?.replaceChildren(head('Hot path', 'Measured', 'Notes'), el('tbody', {}, ...hot));
  if ($('anytoPolicy')) {
    if (pol.hopper && pol.coupled) {
      const hp = pol.hopper, ct2 = pol.coupled;
      $('anytoPolicy').replaceChildren(head('Configuration', `minimal_hopper (${hp.iters} iters)`, `coupled_toss (${ct2.iters} iters)`), el('tbody', {},
        tr(`Default C-JIT ${pol.cacheVer || 'v5'} (ANYTO_JIT=1)`, `${fmt(hp.o2_disk_wall_s, 2)} s (${fmt(hp.o2_disk_setup_s * 1000, 1)} ms setup)`, `${fmt(ct2.o2_disk_wall_s, 2)} s (${fmt(ct2.o2_disk_setup_s * 1000, 1)} ms setup)`),
        tr('Opt-out SX VM (ANYTO_JIT=0)', `${fmt(hp.vm_wall_s, 2)} s (${fmt(hp.vm_setup_s * 1000, 1)} ms setup)`, `${fmt(ct2.vm_wall_s, 2)} s (${fmt(ct2.vm_setup_s * 1000, 1)} ms setup)`),
        tr('Setup / total speedup (v5 JIT)', `${fmt(hp.setup_speedup_x, 1)}× / ${fmt(hp.vm_wall_s / hp.o2_disk_wall_s, 1)}×`, `${fmt(ct2.setup_speedup_x, 1)}× / ${fmt(ct2.vm_wall_s / ct2.o2_disk_wall_s, 1)}×`)));
    } else if (pol.task) {
      $('anytoPolicy').replaceChildren(head('Configuration', `${pol.task}`, 'g1 stand_back360'), el('tbody', {},
        tr('Default (ANYTO_JIT=0)', `${fmt(pol.defaultS, 1)} s`, `${fmt(pol.g1DefaultS, 1)} s`),
        tr('C-JIT warm (ANYTO_JIT=1)', `${fmt(pol.warmJitS, 1)} s`, `${fmt(pol.g1WarmJitS, 1)} s`),
        tr('C-JIT cold (compile included)', `${fmt(pol.coldJitS, 1)} s`, '—')));
    }
    $('anytoPolicyNote').textContent = pol.note || '';
  }
  const ps = a.proofSummary || {};
  const proofTxt = ps.sympy ? `${ps.sympy} SymPy proofs · ${ps.range || ps.total} invariants` : `${(a.proofs || []).length} proved invariants`;
  $('anytoEngSum').textContent = `Measured hot paths · solver speed · Pinocchio 4.1.0 parity · ${proofTxt}`;
  $('anytoScaling').replaceChildren(head('Robot', 'DoF / n<sub>v</sub>', 'Mass', 'Load', 'FK', 'RNEA', 'CRBA'), el('tbody', {}, ...a.scaling.map((r) => el('tr', {},
    ...[site.summary[r.robot].name, `${r.nj} / ${r.nv}`, `${fmt(r.mass, 1)} kg`, `${fmt(r.load, 1)} ms`, ...['fk', 'rnea', 'crba'].map((k) => `${fmt(r[k + 'Ms'] * 1000, 0)} µs · ${fmt(r[k + 'X'], 0)}×`)].map((t) => el('td', { textContent: t }))))));
  if ($('anytoPin') && a.pinocchio?.length) {
    $('anytoPinBox').hidden = false;
    $('anytoPin').replaceChildren(
      head('Robot', 'DoF', 'Max rel. err', 'RNEA [µs]<br>AnyTO / Pin-SX-C / Pin C++', 'CRBA [µs]<br>AnyTO / Pin-SX-C / Pin C++', '∂RNEA CasADi [µs]<br>AnyTO / Pin-SX (ana.)', 'Hessian [k]<br>AnyTO / Pin-SX', 'Hessian C [µs]<br>AnyTO / Pin-SX'),
      el('tbody', {}, ...a.pinocchio.map((r) => el('tr', {},
        ...[site.summary[r.robot]?.name || r.robot, String(r.dof), r.maxRelErr.toExponential(0),
          `${fmt(r.anytoRneaUs, 2)} / ${fmt(r.pinSxRneaUs, 2)} / ${fmt(r.pinRneaUs, 2)}`,
          `${fmt(r.anytoCrbaUs, 2)} / ${fmt(r.pinSxCrbaUs, 2)} / ${fmt(r.pinCrbaUs, 2)}`,
          `${fmt(r.anytoJacUs, 1)} / ${fmt(r.pinSxJacUs, 1)} (${fmt(r.pinAnaUs, 1)})`,
          `${r.anytoHessK} / ${r.pinHessK}`,
          `${fmt(r.anytoHessUs, 1)} / ${fmt(r.pinHessUs, 1)}`].map((t) => el('td', { textContent: t }))))));
  }
}

// ------------------------------------------------------------------ videos & film modal
function attachVideoLoading(v, host) {
  if (!v || !host) return () => {};
  let b = host.querySelector(':scope > .vload');
  if (!b) { b = el('span', { className: 'vload' }, el('span', { className: 'spin' }), el('span', { textContent: 'Loading' })); b.setAttribute('aria-hidden', 'true'); host.append(b); }
  const set = (on) => host.classList.toggle('is-vloading', Boolean(on));
  v.addEventListener('waiting', () => { if (!v.paused) set(true); });
  v.addEventListener('loadstart', () => { if (v.src && !v.paused) set(true); });
  for (const ev of ['playing', 'pause', 'error']) v.addEventListener(ev, () => set(false));
  v.addEventListener('canplay', () => { if (v.readyState >= 3) set(false); });
  return set;
}
function bindLoopVideo(v, src, poster, opts = {}) {
  if (!v || !src) return;
  const host = v.parentElement, setL = attachVideoLoading(v, host); let btn = opts.button, want = !reduceMotion;
  if (!btn && host) {
    btn = el('button', { className: 'vbtn paused', type: 'button' }); btn.setAttribute('aria-label', 'Play video');
    btn.innerHTML = `<svg viewBox="0 0 18 18" aria-hidden="true"><path class="i-pause" d="${GLYPH.pause}" fill="currentColor"/><path class="i-play" d="${GLYPH.play}" fill="currentColor"/></svg>`;
    host.append(btn);
  }
  if (poster) v.poster = poster;
  const paint = () => { if (btn) { btn.classList.toggle('paused', v.paused); btn.setAttribute('aria-label', v.paused ? 'Play video' : 'Pause video'); } };
  const playSafe = () => { if (!v.src) v.src = src; if (v.readyState < 3) setL(true); v.play?.().catch(() => { setL(false); paint(); }); };
  const toggle = () => { want = v.paused; if (want) playSafe(); else { v.pause(); setL(false); } paint(); };
  for (const ev of ['play', 'playing', 'pause']) v.addEventListener(ev, paint);
  v.addEventListener('click', toggle); btn?.addEventListener('click', (e) => { e.stopPropagation(); toggle(); });
  new IntersectionObserver(([e]) => { if (e.isIntersecting && want) playSafe(); else if (v.src) { v.pause(); setL(false); } paint(); }, { threshold: 0.2 }).observe(v);
  paint();
}
function setupVideosAndFilm() {
  const m = site.media || {};
  if (m.hero && !m.heroImage) bindLoopVideo($('heroV'), m.hero + VQ, m.heroPoster ? m.heroPoster + VQ : '', { button: $('heroBtn') });
  const dlg = $('filmDlg'), fv = $('filmV'), fx = $('filmX');
  const chaps = (m.chapters || []).map((ch) => {
    const b = el('button', { type: 'button', textContent: `${ch.num} · ${ch.title}` });
    b.addEventListener('click', () => { const seek = () => (fv.currentTime = Number(ch.time) || 0); if (fv.readyState >= 1) seek(); else fv.addEventListener('loadedmetadata', seek, { once: true }); fv.play().catch(() => {}); });
    $('filmChaps').append(b); return { btn: b, time: Number(ch.time) || 0 };
  });
  fv.addEventListener('timeupdate', () => { let act = 0; chaps.forEach((c, i) => { if (fv.currentTime >= c.time - 0.15) act = i; }); chaps.forEach((c, i) => c.btn.classList.toggle('on', i === act)); });
  const close = () => { if (dlg.open) dlg.close(); };
  dlg.addEventListener('close', () => { fv.pause(); fv.removeAttribute('src'); fv.load(); document.documentElement.style.overflow = ''; });
  fx.addEventListener('click', close); dlg.addEventListener('click', (e) => { if (e.target === dlg) close(); });
  document.querySelectorAll('[data-film]').forEach((a) => {
    if (m.video) a.href = m.video;
    a.addEventListener('click', (e) => {
      if (!m.video || typeof dlg.showModal !== 'function') return;
      e.preventDefault(); if (m.poster) fv.poster = m.poster + VQ;
      fv.src = m.video + VQ; dlg.showModal(); document.documentElement.style.overflow = 'hidden';
      const st = Number(a.dataset.filmTime) || 0; if (st > 0) fv.addEventListener('loadedmetadata', () => (fv.currentTime = st), { once: true });
      fv.play().catch(() => {}); fx.focus();
    });
  });
}

// ------------------------------------------------------------------ convergence chart & benchmark tables
function setupConvergenceAndStudy() {
  const GROUPS = { all: ['tron2_sf', 'tron2_wf', 'l2w', 'as2w', 'beni', 'l2', 'as2', 'g1'], quad_w: ['l2w', 'as2w'], quad_p: ['l2', 'as2'], biped: ['tron2_sf', 'tron2_wf', 'beni'], humanoid: ['g1'] };
  const COLORS = { l2w: '#0071e3', as2w: '#2b8ef3', beni: '#0284c7', tron2_wf: '#38bdf8', l2: '#1d1d1f', as2: '#52525b', tron2_sf: '#71717a', g1: '#334155' };
  const box = $('convChart'), tip = el('div', { className: 'tip' }, el('i'), el('b'), el('span'));
  let curGrp = 'all', activeX = null; tip.setAttribute('aria-hidden', 'true'); box.append(tip);
  function drawConvergence() {
    const W = box.clientWidth, H = box.clientHeight || 320; if (!W) return;
    box.querySelector('svg')?.remove();
    const svg = svgEl('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}` }); box.insertBefore(svg, tip);
    const series = GROUPS[curGrp].filter((r) => site.summary[r]?.tracker?.clips > 0 && Array.isArray(site.summary[r]?.tracker?.strictCurve) && site.summary[r].tracker.strictCurve.length > 0).map((r) => {
      const s = site.summary[r], tr = s.tracker, pts = [[0, 0], ...(tr.strictCurve || []).filter((p) => p[1] != null).map((p) => [p[1], p[2] / p[3], p[0], p[2], p[3]])];
      return { key: r, name: s.name, pts, minM: tr.minMinutes, best: tr.success, clips: tr.clips, color: COLORS[r] };
    });
    if (!series.length) return;
    const maxX = Math.max(22, ...series.flatMap((s) => s.pts.map((p) => p[0]))) * 1.04, L = 46, R = W - 18, T = 72, B = H - 32;
    const sx = (v) => L + (v / maxX) * (R - L), sy = (v) => B - Math.max(0, Math.min(1, v)) * (B - T);
    [0, 0.25, 0.5, 0.75, 1.0].forEach((yv) => { const y = Math.round(sy(yv)) + 0.5; svgEl('line', { x1: L, y1: y, x2: R, y2: y, class: 'gl' }, svg); svgEl('text', { x: L - 10, y: y + 4, 'text-anchor': 'end' }, svg).textContent = `${Math.round(yv * 100)}%`; });
    svgEl('line', { x1: L, y1: Math.round(B) + 0.5, x2: R, y2: Math.round(B) + 0.5, class: 'ax' }, svg);
    const stepX = maxX > 32 ? 10 : 5;
    for (let xv = 0; xv <= maxX; xv += stepX) { const x = sx(xv); svgEl('line', { x1: x, y1: B, x2: x, y2: B + 5, class: 'tM' }, svg); svgEl('text', { x, y: B + 19, 'text-anchor': 'middle' }, svg).textContent = xv + (xv + stepX > maxX ? ' min' : ''); }
    series.forEach((s, idx) => {
      svgEl('path', { d: s.pts.map((pt, i) => `${i ? 'L' : 'M'}${sx(pt[0]).toFixed(1)} ${sy(pt[1]).toFixed(1)}`).join(''), class: 'ln', 'stroke-width': series.length <= 3 ? 2.8 : 2.1 }, svg).style.stroke = s.color;
      if (s.minM != null) { const mx = sx(s.minM); svgEl('line', { x1: mx, y1: T + 8, x2: mx, y2: B, 'stroke-dasharray': '3 3', 'stroke-width': 1.2, opacity: series.length > 4 ? 0.55 : 0.9 }, svg).style.stroke = s.color; }
      if (series.length <= 3) { const lb = svgEl('text', { x: Math.min(R - 4, (s.minM != null ? sx(s.minM) : R - 220) + 6), y: T + 18 + idx * 18, class: 'lb' }, svg); lb.style.fill = s.color; lb.textContent = s.minM != null ? `${s.name}: 100% @ ${s.minM.toFixed(1)} min` : `${s.name}: best ${s.best}/${s.clips}`; }
    });
    const stem = svgEl('line', { x1: 0, y1: T - 4, x2: 0, y2: B, stroke: '#aeaeb2', 'stroke-width': 1 }, svg);
    const dot = svgEl('circle', { cx: 0, cy: 0, r: 6, fill: '#0071e3', stroke: '#ffffff', 'stroke-width': 2.5 }, svg);
    const near = (s, x) => s.pts.reduce((a, q) => (Math.abs(q[0] - x) < Math.abs(a[0] - x) ? q : a));
    const showAt = (targetM) => {
      let bestS = series[0], bestP = series[0].pts[0], bd = Infinity;
      if (targetM == null) { bestS = series.find((s) => s.key === 'l2w' && s.minM != null) || series.find((s) => s.minM != null) || series[0]; bestP = near(bestS, bestS.minM ?? bestS.pts[bestS.pts.length - 1][0]); }
      else series.forEach((s) => { const p = near(s, targetM); const d = Math.abs(p[0] - targetM) + Math.abs(sy(p[1]) - sy(1)) * 1e-6; if (d < bd) (bd = d, bestS = s, bestP = p); });
      const px = sx(bestP[0]), py = sy(bestP[1]);
      stem.setAttribute('x1', px); stem.setAttribute('x2', px); stem.setAttribute('y2', py); dot.setAttribute('cx', px); dot.setAttribute('cy', py); dot.setAttribute('fill', bestS.color);
      tip.children[0].textContent = bestP[2] != null ? `${bestS.name} · iteration ${bestP[2].toLocaleString('en-US')}` : `${bestS.name} · start`;
      tip.children[1].textContent = bestP[3] != null ? `${bestP[3]}/${bestP[4]} strict` : '0%';
      tip.children[2].textContent = `${bestP[0].toFixed(1)} min wall-clock` + (bestS.minM != null ? ` · 100% first at ${bestS.minM.toFixed(1)} min` : ` · best ${bestS.best}/${bestS.clips}`);
      box.setAttribute('aria-valuenow', String(Math.round(100 * (bestP[0] / Math.max(1e-6, maxX)))));
      box.setAttribute('aria-valuetext', `${bestS.name}, ${bestP[0].toFixed(1)} min, ${tip.children[1].textContent}`);
      const tw = tip.offsetWidth || 190; tip.style.transform = `translate(${Math.max(0, Math.min(W - tw, px - tw / 2)).toFixed(1)}px, 0)`;
    };
    box._maxX = maxX;
    box._pickX = (cx) => showAt(activeX = Math.max(0, Math.min(maxX, ((cx - box.getBoundingClientRect().left - L) / Math.max(1, R - L)) * maxX)));
    box._step = (dir) => {
      const cur = activeX == null ? 0 : activeX;
      const next = dir === 'home' ? 0 : dir === 'end' ? maxX : Math.max(0, Math.min(maxX, cur + dir * Math.max(0.5, maxX / 20)));
      showAt(activeX = next);
    };
    box._reset = () => showAt(activeX = null); showAt(activeX);
  }
  for (const ev of ['pointermove', 'pointerdown']) box.addEventListener(ev, (e) => box._pickX?.(e.clientX));
  box.addEventListener('pointerleave', () => box._reset?.());
  box.addEventListener('keydown', (e) => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
    e.preventDefault();
    box._step?.(e.key === 'ArrowLeft' ? -1 : e.key === 'ArrowRight' ? 1 : e.key === 'Home' ? 'home' : 'end');
  });
  bindSeg($('convSeg'), (b) => { curGrp = b.dataset.grp; activeX = null; drawConvergence(); });
  drawConvergence(); addEventListener('resize', () => requestAnimationFrame(drawConvergence)); document.fonts?.ready?.then(drawConvergence);

  const rows = site.order.map((n) => [n, site.summary[n]]).filter(([, s]) => s.study); if (!rows.length) return;
  const st = rows.map(([, s]) => s.study), sum = (k) => st.reduce((a, x) => a + (x[k] || 0), 0);
  const range = (xs, d = 0) => { const v = xs.filter((x) => x != null && Number.isFinite(x)); if (!v.length) return '—'; const lo = Math.min(...v), hi = Math.max(...v); return lo === hi ? fmt(lo, d) : `${fmt(lo, d)}–${fmt(hi, d)}`; };
  const tsum = (k) => rows.reduce((a, [, s]) => a + (s.tracker?.[k] || 0), 0), trOk = tsum('success'), trCpu = tsum('cpuSuccess'), trAgree = tsum('agree'), trTot = tsum('clips');
  const F = flipTot(), TO = F.to || {}, MI = F.mi || {}, E = site.anyflipBench?.env || {};
  kpiList($('flipKpis'), [[`${F.converged}/${F.tasks}`, `Stage-1 solves converged${TO.wallS != null ? ` (${hms(TO.wallS)} on ${TO.workers} workers)` : (TO.cpuS != null ? ` (${hms(TO.cpuS)} CPU total)` : '')}`],
    [`${F.gpu}/${F.clips}`, 'closed-loop strict pass on GPU'], [`${F.cpu}/${F.clips}`, `strict pass as FP32 ONNX on CPU (${F.agree}/${F.clips} verdicts agree)`],
    MI.trainS != null ? [hms(MI.trainS), `to train all ${F.robots} policies on 1× RTX 4090`] : null]);
  const host = envLine(E) || HOST_FALLBACK;
  $('flipEnv').textContent = `All numbers are generated at build time from solver receipts and evaluation logs. Host: ${host}.`;
  const td = (v) => el('td', { textContent: v }), tdh = (h) => { const n = el('td'); n.innerHTML = h; return n; };
  const mkTable = (head, body, foot = null) => [el('thead', {}, el('tr', {}, ...head.map((h) => { const th = el('th'); th.innerHTML = h; return th; }))), el('tbody', {}, ...body), ...(foot ? [el('tfoot', {}, foot)] : [])];
  const MORPH = { quad_wheel: 'Wheeled quad', quad_point: 'Point-foot quad', biped_wheel: 'Wheeled biped', biped_point: 'Point-foot biped', biped_sole: 'Sole-foot biped', humanoid: 'Humanoid' };
  const views = {
    overview() {
      const body = rows.map(([, s]) => { const x = s.study, t = s.tracker, sp = s.spec || {};
        return el('tr', {}, td(s.name), td(`${MORPH[sp.morphology] || sp.morphology || '—'} (${sp.mass ?? '—'} kg / ${sp.dof ?? '—'})`), td(x.tasks), td(`${x.optimal ?? x.converged}/${x.tasks}`),
          td(x.envPeakPct != null ? `${fmt(x.envPeakPct, 0)}% (${x.envOver ?? 0})` : `${fmt(x.torqueMaxPct, 0)}%`), td(x.replayRotMedian != null ? `${fmt(x.replayRotMedian, 1)}°` : '—'),
          td(`${fmt(x.solveMedian, 0)} (${fmt(x.solveMax, 0)})`), tdh(t?.clips ? `<b class="hi">${t.success} / ${t.cpuSuccess}</b>${t.current ? '' : '<sup>†</sup>'} <small>of ${t.clips}</small>` : 'Pending'), td(t?.minMinutes != null ? `${fmt(t.minMinutes, 1)} (${t.minutes ?? '—'})` : `— (${t?.minutes ?? '—'})`)); });
      const envs = st.map((x) => x.envPeakPct).filter((v) => v != null), ols = st.map((x) => x.replayRotMedian).filter((v) => v != null), envOverTot = sum('envOver');
      const foot = el('tr', {}, td('Total / Range'), td(`${range(rows.map(([, s]) => s.spec?.mass), 1)} kg · ${range(rows.map(([, s]) => s.spec?.dof), 0)} DoF`), td(sum('tasks')), td(`${sum('converged')}/${sum('tasks')}`),
        td(envs.length ? `≤ ${fmt(Math.max(...envs), 0)}% (${envOverTot})` : `≤ 101% (${envOverTot})`), td(ols.length ? `${range(ols, 1)}°` : '—'), td(`${range(st.map((x) => x.solveMedian), 0)} (${range(st.map((x) => x.solveMax), 0)})`),
        td(`${trOk} / ${trCpu} of ${trTot}`), td(`${range(rows.map(([, s]) => s.tracker?.minMinutes), 1)} (${range(rows.map(([, s]) => s.tracker?.minutes), 0)})`));
      $('study').replaceChildren(...mkTable(['Robot', 'Morphology<br>(Mass / DoF)', 'Tasks', 'Stage-1<br>Optimal', 'PMSM env. peak<br>(> 105%)', 'Open-loop att.<br>drift med, °', 'TO solve<br>med (max), s', 'Strict pass<br>GPU / CPU ONNX', 'First 100%<br>(total), min'], body, foot));
      $('study-sub').textContent = 'Cross-morphology summary across Stage-1 trajectory optimization and Stage-2 closed-loop tracking';
      const stale = rows.filter(([, s]) => s.tracker?.clips && !s.tracker.current).map(([, s]) => s.name);
      $('study-note').textContent = `Strict pass: the rollout finishes without falling, with |Δrot| < 30°, final attitude error < 30° and peak height error < min(10 cm, 0.25 h₀). PMSM env. peak: highest motor torque–speed envelope use of the Stage-1 plan; (n) = clips above 105%. First 100%: training minutes until every clip passes ("—" = never reached 100%); (total) = full training budget.${stale.length ? ` † ${stale.join(', ')}: policies evaluated against the previous Stage-1 export; re-evaluation on the current export is pending.` : ''}`;
    },
    stage1() {
      const pr = TO.perRobot || {}, ks = site.order.filter((n) => pr[n]);
      const s1 = (k) => ks.reduce((a, n) => a + (pr[n][k] || 0), 0);
      const body = ks.map((n) => { const r = pr[n]; return el('tr', {}, td(site.summary[n]?.name || n), td(r.n), tdh(`<b class="hi">${r.converged}/${r.n}</b>`), td(`${r.quality_ok}/${r.n}`),
        td(fmt(r.median_solve_s, 1)), td(fmt(r.p95_solve_s, 1)), td(fmt(r.max_solve_s, 1)), td(hms(r.sum_solve_s)), td(r.median_iters), td(fmt(r.median_base_resid_mg, 4))); });
      const foot = el('tr', {}, td('Total'), td(s1('n')), td(`${s1('converged')}/${s1('n')}`), td(`${s1('quality_ok')}/${s1('n')}`), td('—'), td('—'), td(fmt(Math.max(...ks.map((n) => pr[n].max_solve_s || 0)), 1)), td(hms(s1('sum_solve_s'))), td('—'), td('—'));
      $('study').replaceChildren(...mkTable(['Robot', 'Tasks', 'Converged', 'Quality<br>gate', 'Solve med<br>[s]', 'Solve p95<br>[s]', 'Solve max<br>[s]', 'Summed<br>solve', 'Iters<br>med', 'Base resid.<br>med [mg]'], body, foot));
      $('study-sub').textContent = TO.wallS != null
        ? `Cold-start Stage-1 sweep: ${TO.tasks} tasks on ${TO.workers} workers (${TO.cap ? `cap ${TO.cap}` : 'uncapped'}), ${hms(TO.wallS)} wall`
        : `Cold-start Stage-1 sweep: ${TO.converged}/${TO.tasks} Solve_Succeeded (${TO.qualityOk}/${TO.tasks} quality gate), ${hms(TO.cpuS)} cumulative CPU under parametric v5 auto-JIT + adaptive interior`;
      $('study-note').textContent = 'Converged: IPOPT Solve_Succeeded. Quality gate: stricter post-hoc smoothness and envelope screen used for reporting; every converged clip is still exported and tracked. Base residual: unactuated base wrench at 250 Hz, in units of body weight (mg).';
    },
    stage2() {
      const ks = site.order.filter((n) => site.summary[n]?.tracker?.itPerS != null);
      const T = (n) => site.summary[n].tracker, s2 = (k) => ks.reduce((a, n) => a + (T(n)[k] || 0), 0);
      const body = ks.map((n) => { const t = T(n); return el('tr', {}, td(site.summary[n]?.name || n), td(t.clips), td((t.runIters ?? 0).toLocaleString('en-US')), td(t.firstStrictIter != null ? t.firstStrictIter.toLocaleString('en-US') : '—'),
        tdh(`<b class="hi">${(t.maxIters ?? 0).toLocaleString('en-US')}</b>`), td(hms(t.trainS)), td(fmt(t.itPerS, 2)), td(t.vramMiB != null ? `${fmt(t.vramMiB / 1024, 1)} GiB` : '—'),
        tdh(`<b class="hi">${t.benchGpuStrict}/${t.clips}</b>`), td(`${t.benchCpuStrict}/${t.clips}`), td(fmt(t.trackingScore, 3))); });
      const foot = el('tr', {}, td('Total'), td(s2('clips')), td(s2('runIters').toLocaleString('en-US')), td('—'), td(s2('maxIters').toLocaleString('en-US')), td(hms(s2('trainS'))), td('—'),
        td(MI.peakVramMiB != null ? `≤ ${fmt(MI.peakVramMiB / 1024, 1)} GiB` : '—'), td(`${s2('benchGpuStrict')}/${s2('clips')}`), td(`${s2('benchCpuStrict')}/${s2('clips')}`), td('—'));
      $('study').replaceChildren(...mkTable(['Robot', 'Clips', 'Sweep<br>iters', 'First 100%<br>strict iter', 'Default<br>max_iters', 'Train<br>wall', 'Steady<br>it/s', 'Peak<br>VRAM', 'GPU<br>strict', 'CPU ONNX<br>strict', 'Tracking<br>score'], body, foot));
      $('study-sub').textContent = 'From-scratch Mimic training on 1× RTX 4090 (4096 envs, bf16, CUDA Graphs), then deterministic GPU evaluation and CPU MuJoCo + ONNX verification';
      $('study-note').textContent = `Every 500-iteration checkpoint was scanned to find the first 100% strict iteration and the reward plateau; the converged budget is stored per robot as mimic.iterations. Train wall uses the full sweep budget.`;
    },
    tracker() {
      const trs = rows.map(([, s]) => s.tracker).filter((t) => t?.clips > 0);
      const body = rows.map(([, s]) => { const t = s.tracker || {}, has = t.clips != null;
        return el('tr', {}, td(`${s.name} (${t.clips ?? s.study.tasks})`), td(`${fmt(t.rotMedian, 1)} / ${fmt(t.rotMax, 1)}`), td(`${fmt(t.oriMaxMedian, 1)} / ${fmt(t.oriEndMedian, 1)}`),
          td(t.jointMedian != null ? `${fmt(t.jointMedian, 1)}°` : '—'), td(`${fmt(t.zMedianCm, 1)} / ${fmt(t.zMaxCm, 1)}`), tdh(has ? `<b class="hi">${t.success}/${t.clips}</b>` : 'Pending'),
          td(has ? `${t.cpuSuccess}/${t.clips} (${t.agree})` : 'Pending'), td(t.cpuRotDiffMedian != null ? `${fmt(t.cpuRotDiffMedian, 2)}°` : '—'), td(`${fmt(t.minMinutes, 1)} / ${t.minutes ?? '—'}`)); });
      const foot = el('tr', {}, td(`Total (${trTot})`), td(`${range(trs.map((t) => t.rotMedian), 1)} med`), td(`${range(trs.map((t) => t.oriMaxMedian), 1)} / ${range(trs.map((t) => t.oriEndMedian), 1)}`),
        td(`≤ ${fmt(Math.max(0, ...trs.map((t) => t.jointMedian || 0)), 1)}°`), td(`≤ ${fmt(Math.max(0, ...trs.map((t) => t.zMaxCm || 0)), 1)} cm`),
        td(`${trOk}/${trTot}`), td(`${trCpu}/${trTot} (${trAgree})`), td(`${range(trs.map((t) => t.cpuRotDiffMedian), 2)}°`), td(`${range(trs.map((t) => t.minMinutes), 1)} / ${range(trs.map((t) => t.minutes), 0)}`));
      $('study').replaceChildren(...mkTable(['Robot (Tasks)', '|Δθ_rot| med / max<br>[deg]', 'Ori peak / end<br>med [deg]', 'Leg joint MAE<br>med [deg]', 'Peak |e_z| med / max<br>[cm]', 'GPU Warp<br>strict', 'FP32 CPU ONNX<br>strict (agree)', 'CPU–GPU<br>|Δrot| med [deg]', 'Min 100% / Total<br>[min]'], body, foot));
      $('study-sub').textContent = 'Closed-loop single-run tracking errors and deterministic cross-backend parity on 1× RTX 4090';
      $('study-note').textContent = `All ${trs.length} trained policies are learned from scratch with identical hyperparameters and evaluated deterministically without per-task retuning.`;
    },
    baselines() {
      const bl = site.baselines || {}, cmp = bl.tracking || [], pd = bl.pd_all || [];
      const body = cmp.map((r) => el('tr', {},
        td(r.robot_name), td(r.method), td(r.budget),
        td(`${r.tracked}/${r.clips}`),
        tdh(r.highlight ? `<b class="hi">${r.strict}/${r.clips} (${fmt(100 * r.strict / r.clips, 1)}%)</b>` : `${r.strict}/${r.clips} (${fmt(100 * r.strict / r.clips, 1)}%)`),
        td(r.note || '—')));
      const pdSum = pd.length ? `All 8 robots open-loop PD replay: ${pd.reduce((s, r) => s + r.strict, 0)}/${pd.reduce((s, r) => s + r.clips, 0)} strict (${pd.map((r) => `${r.name} ${r.strict}/${r.clips}`).join(', ')}).` : '';
      $('study').replaceChildren(...mkTable(['Robot', 'Method', 'Training budget', 'Completed', 'Strict pass', 'Notes'], body));
      $('study-sub').textContent = 'External Stage-2 baselines on the identical MuJoCo Warp environment, reward, DR, and strict evaluation gate';
      $('study-note').textContent = `${pdSum} Model-free PPO (asym.) uses a capacity-matched asymmetric actor-critic (separate actor/critic optimizers, per-joint KL early stop, sagittal mirror symmetry loss, identical observation history, goal encoder, contact reward, and reference skip).`;
    },
    ablations() {
      const abl = site.ablations || {}, toA = abl.to_ablation || {}, prj = abl.projection || {}, wsp = abl.wheel_spin_ablation || {};
      const box = (h4, p, head, rws) => el('div', { className: 'abl-box' }, el('h4', { textContent: h4 }), el('p', { textContent: p }), el('div', { className: 'table-scroll' }, el('table', { className: 'data' }, ...mkTable(head, rws))));
      const vars = [['full', 'Full AnyTO', null], ['no_motor_env', '− PMSM envelope', 'env'], ['no_interior', '− 4-pt INT_NODES', 'env'], ['no_off_sym', '− off-axis / symmetry', 'asym'], ['no_ori', '− attitude hold', 'ori'], ['no_land', '− landing damping', 'post'], ['none', 'Constraints only', 'both']];
      const b1 = box('Stage-1 Conditioning (L2-W · 84/84 Optimal)', 'Isolating PMSM back-EMF limits, 4-point INT_NODES bounds, off-axis/symmetry regularization, attitude-hold anchoring, and landing damping across 12 3D stunts.',
        ['Variant', 'Med [s]', 'OL rot<br>[deg]', 'Pre med/max<br>[deg]', 'Post med/max<br>[deg]', 'L/R Asym<br>max', 'PMSM pk<br>(>1.05)'],
        vars.filter(([k]) => toA[k]).map(([k, l, fl]) => { const r = toA[k], es = `${fmt(r.env_peak, 2)} (${r.env_over})`;
          return el('tr', {}, td(l), td(fmt(r.solve_med, 1)),
            tdh((fl === 'asym' || fl === 'post') ? `<b class="warn">${fmt(r.ol_rot_med, 1)}°</b>` : `${fmt(r.ol_rot_med, 1)}°`),
            tdh((fl === 'ori' || fl === 'post') ? `<b class="warn">${fmt(r.pre_med, 1)}/${fmt(r.pre_max, 1)}</b>` : `${fmt(r.pre_med, 1)}/${fmt(r.pre_max, 1)}`),
            tdh((fl === 'ori' || fl === 'post' || fl === 'both') ? `<b class="warn">${fmt(r.post_med, 1)}/${fmt(r.post_max, 1)}</b>` : `${fmt(r.post_med, 1)}/${fmt(r.post_max, 1)}`),
            tdh((fl === 'asym' || fl === 'both') ? `<b class="warn">${fmt(r.asym_max, 0)}°</b>` : `${fmt(r.asym_max, 1)}°`), tdh((fl === 'env' && r.env_peak > 1) ? `<b class="warn">${es}</b>` : k === 'full' ? `<b class="hi">${es}</b>` : es)); }));
      const nf = prj.projNflight, wf = wsp.full || {}, wn = wsp.no_wheel_spin || {};
      const texSci = (s) => (s == null ? '—' : String(s).replace(/\\times\s*10\^\{([^}]+)\}/g, (_, e) => `e${e.replace(/-/g, '−')}`));
      const azLin = texSci(prj.projAzLinMax), azPrj = texSci(prj.projAzPrjMax);
      const linOver = prj.projOlZLinOverTen ?? 0, prjOver = prj.projOlZPrjOverTen ?? 0;
      const b2 = box(`Stage-2 Free-Flight Projection (L2 · ${nf} Flights)`, 'Apex-matched CoM projection & SU(2) integration (historical pre-PMSM 104-clip policy); raw TO fails both 720° double-frontflips in closed loop.',
        ['Projection', '|c̈_z+g|<br>[m/s²]', 'OL |e_z| med/max<br>cm (>10)', 'OL<br>Pass', 'CL<br>Strict'], [
          el('tr', {}, td('Raw Stage-1 TO'), tdh(`<b class="warn">${prj.projAzRawMax}</b>`), tdh(`<b class="warn">${prj.projOlZRawMed}/${prj.projOlZRawMax} (${prj.projOlZRawOverTen})</b>`), td(`${nf - prj.projOlZRawOverTen}/${nf}`), tdh('<b class="warn">102/104</b>')),
          el('tr', {}, td('Linear CoM only'), td(azLin), td(`${prj.projOlZLinMed}/${prj.projOlZLinMax} (${linOver})`), td(`${nf - linOver}/${nf}`), td('—')),
          el('tr', {}, td('Full 6-DoF AnyFlip'), tdh(`<b class="hi">${azPrj}</b>`), tdh(`<b class="hi">${prj.projOlZPrjMed}/${prj.projOlZPrjMax} (${prjOver})</b>`), tdh(`<b class="hi">${nf - prjOver}/${nf}</b>`), tdh('<b class="hi">104/104</b>')),
        ]);
      const wspRatio = (wn.wheel_hold_p95 > 0 && wf.wheel_hold_p95 > 0) ? `${Math.round(wn.wheel_hold_p95 / wf.wheel_hold_p95)}×` : '—';
      const b3 = box('Axisymmetric Wheels & Hub Damping (L2-W · 104 Stunts)', `Masking q_w = 0 ensures exact phase invariance while hub-adaptive damping cuts hold spin ${wspRatio}.`,
        ['Tracker Variant', 'CL Strict<br>(π / 2π / 12.5 rad)', 'Hold |q̇_w|<br>p95 / p99', 'All |q̇_w|<br>p99 / max [rad/s]'], [
          el('tr', {}, td('Naive Pos. Wheels (w/o q_w=0)'), tdh('<b class="warn">70 / 35 / 0</b>'), td('—'), td('fails at 0.25 / 0.5 / 1.0 m roll')),
          el('tr', {}, td('w/o Hub Damping'), td(`${wn.strict}/${wn.n_clips}`), tdh(`<b class="warn">${fmt(wn.wheel_hold_p95, 1)} / ${fmt(wn.wheel_hold_p99, 1)}</b>`), tdh(`<b class="warn">${fmt(wn.wheel_p99, 0)} / ${fmt(wn.wheel_max, 0)}</b>`)),
          el('tr', {}, td('AnyFlip Axisym. + Damping'), tdh(`<b class="hi">${wf.strict}/${wf.n_clips} (all offsets)</b>`), tdh(`<b class="hi">${fmt(wf.wheel_hold_p95, 1)} / ${fmt(wf.wheel_hold_p99, 1)} (${wspRatio}↓)</b>`), tdh(`<b class="hi">${fmt(wf.wheel_p99, 1)} / ${fmt(wf.wheel_max, 1)}</b>`)),
        ]);
      $('ablWrap').replaceChildren(b1, el('div', { className: 'abl-col' }, b2, b3));
      $('study-sub').textContent = 'Controlled ablations of Stage-1 collocation conditioning, Stage-2 ballistic projection, and hub wheel damping';
      $('study-note').textContent = 'Pre/Post excess: integrated body excursion outside flight; L/R Asym: peak leg spread; PMSM (>1.05): peak envelope utilization at 250 Hz.';
    },
  };
  const setTab = (t) => { $('studyWrap').hidden = t === 'ablations'; $('ablWrap').hidden = t !== 'ablations'; views[t](); };
  bindSeg($('studySeg'), (b) => setTab(b.dataset.tab)); setTab('overview');
}

// ------------------------------------------------------------------ shared 3D player + Demo + ExtPlayground
const thumbOf = (n) => site.media?.thumbs?.[n] || null;

// ------------------------------------------------------------------ PMSM T-N telemetry (lazy per clip / per task)
const loadTn = (key, src) => memo('tn:' + key, async () => { site.tn ||= {}; if (!site.tn[key]) await loadScript(src); return site.tn[key] || null; });
const flipTn = () => (FlipTN ||= window.TNScope?.create('flipTn', { canScrub: () => Boolean(Stage.source && !Stage.source.live), onScrub: (t) => { if (!Stage.source || Stage.source.live) return; Stage.time = t; Stage.holdUntil = 0; Stage.paint(); } }));
const extTn = () => (ExtTN ||= window.TNScope?.create('extTn', { canScrub: () => Boolean(ExtPlayground.payload && !ExtPlayground.source?.live), onScrub: (t) => { if (ExtPlayground.source?.live) return; ExtPlayground.time = t; ExtPlayground.holdUntil = 0; ExtPlayground.paint(); } }));
let FlipTN = null, ExtTN = null;

const Stage = {
  viewer: null, source: null, time: 0, playing: false, visible: false, last: 0, holdUntil: 0, speed: 1, ghost: true,
  hasData() { return Boolean(this.source); }, getDur() { return this.source?.duration || 0; },
  init() {
    if (this.viewer) return;
    this.viewer = new window.RobotViewer.Viewer($('stage-canvas'), { fov: 30 });
    this.viewer.onPick = (hit) => this.source?.push?.(hit.direction); this.viewer.onOrbit = () => { if (!this.playing) this.viewer?.render(); }; this.viewer.theme(false);
    $('stageReset')?.addEventListener('click', () => { this.viewer?.reset(); this.viewer?.render(); });
    new IntersectionObserver(([e]) => (this.visible = e.isIntersecting)).observe($('stage'));
    bindTransport(this, { play: 'play', restart: 'restart', speed: 'speed', scrub: 'scrub' }, { isLocked: () => this.source?.live });
    $('ghost').addEventListener('click', () => { this.ghost = !this.ghost; $('ghost').setAttribute('aria-pressed', String(this.ghost)); $('legend').querySelector('.lg-ghost').hidden = !this.ghost; this.viewer.dirty = true; this.paint(); });
    const loop = (now) => (this.tick(now), requestAnimationFrame(loop)); requestAnimationFrame(loop);
  },
  clear() {
    this.source?.dispose?.(); this.source = null; this.playing = false; this.time = this.holdUntil = 0;
    $('play').disabled = $('restart').disabled = $('scrub').disabled = $('ghost').disabled = true;
    $('play').classList.add('paused'); $('clock').textContent = '0.00 s'; $('scrub').value = '0';
    if (this.viewer) { this.viewer.setActors([]); this.viewer.setTrails([]); this.viewer.render(); }
  },
  set(model, source, keepPlay = true) {
    if (this.source !== source) this.source?.dispose?.();
    this.viewer.setModel(model); this.source = source; this.time = this.holdUntil = 0;
    if (source.bounds) this.viewer.frame(source.bounds, source.fill || 0.88);
    $('play').disabled = $('restart').disabled = false; $('scrub').disabled = !!source.live; $('ghost').disabled = !source.live;
    this.paint(); if (keepPlay) this.setPlay(!reduceMotion); FlipTN?.syncScrub();
  },
  restart() { if (!this.source) return; this.source.live && this.source.restart(); this.time = this.holdUntil = 0; this.paint(); },
  setPlay(on) { this.playing = Boolean(on && this.source); this.last = 0; setPlayBtn('play', this.playing); },
  tick(now) { tickCtrl(this, now, 900, (dt) => (this.source.live ? this.source.advance(dt) : Math.min(this.source.duration, this.time + dt))); },
  paint() {
    if (!this.source) return;
    const { solid, ghost } = this.source.poses(this.time);
    this.viewer.setPoses(solid, this.ghost && ghost ? ghost : null); this.viewer.render();
    $('clock').textContent = this.time.toFixed(2) + ' s'; $('scrub').value = String(this.source.duration ? this.time / this.source.duration : 0);
    FlipTN?.setTime(this.time);
  },
};

function loader(frac, text, thumb = null) {
  const box = $('loader'), img = $('loader-thumb');
  if (frac == null) { box.hidden = true; box.classList.remove('opaque'); if (img) img.hidden = true; return; }
  box.hidden = false; box.classList.toggle('opaque', Boolean(thumb));
  if (img) { if (thumb) { if (img.getAttribute('src') !== thumb) img.src = thumb; img.hidden = false; } else img.hidden = true; }
  if (text) $('loader-text').textContent = text;
  $('loader-bar').style.width = Math.round(100 * Math.max(0, Math.min(1, frac))) + '%';
}
const canon = (s) => (s === 'Q' ? 'stand' : s), taskKey = (r) => [canon(r.start), r.middle.action, dirOf(r), windOf(r), canon(r.end)].join('|');
const DIMS = ['start', 'kind', 'end', 'dir', 'wind'], dimsOf = (r) => ({ start: r.start, kind: r.middle.action, end: r.end, dir: dirOf(r), wind: windOf(r) });
const Metrics = {
  clear() { $('metrics').replaceChildren(); $('status').hidden = true; },
  loading(pct) { setStatus($('status'), $('status-text'), 'loading', `Loading ${Math.round(100 * pct)}%`); },
  show(m) {
    liveStatus($('status'), $('status-text'), m, 'Strict pass'); if (m.error) return;
    $('metrics').replaceChildren(...dlRows([['Rotation error', fmt(Math.abs(m.rot)) + '°'], ['Orientation error', fmt(m.ori) + '°'], ['Height error', fmt(100 * Math.abs(m.z)) + ' cm'], ['Joint error', fmt(m.joint) + '°']]));
  },
};

const Demo = {
  name: null, robot: null, row: null, mode: 'policy', ticket: 0, booted: false, engineReady: false, robotBtns: new Map(), policyTimer: 0,
  initUI() {
    const saved = store.get('robot'); this.name = site.order.includes(saved) ? saved : 'l2w';
    if (store.get('mode') === 'reference') this.mode = 'reference';
    for (const b of $('mode').children) { b.setAttribute('aria-pressed', String(b.dataset.mode === this.mode)); b.addEventListener('click', () => this.setMode(b.dataset.mode)); }
    this.robotBtns.clear();
    $('robots').replaceChildren(...site.order.map((n) => {
      const src = thumbOf(n), sp = el('span', { className: 'rspin' }, el('span', { className: 'spin' })); sp.setAttribute('aria-hidden', 'true');
      const b = el('button', { type: 'button' }, el('div', { className: 'rthumb' }, src ? el('img', { src, alt: '', decoding: 'async', draggable: false }) : null, sp), el('span', { textContent: site.summary[n].name }));
      b.setAttribute('role', 'tab'); b.setAttribute('aria-selected', String(n === this.name));
      b.addEventListener('pointerenter', () => { if (this.booted) robotMeta(n).catch(() => {}); });
      b.addEventListener('click', () => this.pickRobot(n)); this.robotBtns.set(n, b); return b;
    }));
  },
  syncRobotCards(loading = null) { for (const [n, b] of this.robotBtns) { b.setAttribute('aria-selected', String(n === this.name)); b.classList.toggle('is-loading', n === loading); } },
  async ensureEngine() { if (!this.engineReady) { await loadEngine(); Stage.init(); this.engineReady = true; } },
  async start() { if (!this.booted) await this.pickRobot(this.name || 'l2w', true); },
  label(r) { return `${actionName(r)} · ${r.start === r.end ? stanceName(this.name, r.start) : `${stanceName(this.name, r.start)} → ${stanceName(this.name, r.end)}`}`; },
  setMode(mode) {
    if (this.mode === mode) return;
    this.mode = mode; store.set('mode', mode);
    for (const b of $('mode').children) b.setAttribute('aria-pressed', String(b.dataset.mode === mode));
    if (this.booted && this.row) this.loadAndShow(this.row, { mine: ++this.ticket });
  },
  async openTask(name, taskId) {
    if (name === this.name && this.booted && this.robot) { const row = this.robot.byId.get(taskId); if (row && row !== this.row) { this.renderComposer(row); await this.loadAndShow(row, { mine: ++this.ticket }); } return; }
    await this.pickRobot(name, true, taskId);
  },
  async pickRobot(name, force = false, targetId = null) {
    if (name === this.name && this.booted && !force) return;
    demoObs.disconnect(); this.booted = true; this.name = name; store.set('robot', name);
    const mine = ++this.ticket; clearTimeout(this.policyTimer); window.LiveTracker?.cancelOtherLoads?.(name);
    const sum = site.summary[name], thumb = thumbOf(name), warm = this.engineReady && readyModels.has(name) && Boolean(site.robots[name]);
    Metrics.clear(); $('legend').hidden = true; Stage.clear(); this.syncRobotCards(warm ? null : name);
    if (!warm) loader(0.14, `Loading ${sum.name}…`, thumb);
    if (!site.robots[name]) { $('composer').classList.add('is-loading'); $('rot').textContent = ''; this.note(`Loading ${sum.name}…`); }
    meshProgress.set(name, (f) => { if (this.ticket === mine) loader(0.16 + 0.78 * f, `Loading ${sum.name}…`, thumb); });
    const engP = this.ensureEngine(), meshP = rawMesh(name), r = await robotMeta(name).catch(() => null);
    if (this.ticket !== mine) return;
    $('composer').classList.remove('is-loading');
    if (!r?.rows.length) { this.syncRobotCards(null); loader(null); return void this.note('No trajectories for this robot yet.'); }
    this.robot = r; const prev = this.row;
    const row = (targetId && r.byId.get(targetId)) || (prev && r.rows.find((x) => taskKey(x) === taskKey(prev))) || r.byId.get('Q2Q_back360') || r.byId.get('stand_back360') || r.rows[0];
    this.renderComposer(row); await this.loadAndShow(row, { mine, engP, meshP, isRobotSwitch: true });
  },
  fit(dim, value, cur = dimsOf(this.row)) { const i = DIMS.indexOf(dim); return this.robot.rows.filter((r) => { const d = dimsOf(r); return d[dim] === value && DIMS.slice(0, i).every((k) => d[k] === cur[k]); }); },
  pick(dim, value) {
    if (!this.robot || !this.row) return;
    const cur = dimsOf(this.row), i = DIMS.indexOf(dim), ord = (r) => { const d = dimsOf(r); return [DIR_ORDER[d.kind].indexOf(d.dir), d.wind]; };
    let best = null, bs = -1;
    for (const r of this.fit(dim, value, cur)) {
      const d = dimsOf(r); let sc = 0; DIMS.slice(i + 1).forEach((k, j, rest) => { if (d[k] === cur[k]) sc += 2 ** (rest.length - j); });
      const [o1, o2] = ord(r), bo = best && ord(best);
      if (sc > bs || (sc === bs && (o1 < bo[0] || (o1 === bo[0] && o2 < bo[1])))) (best = r, bs = sc);
    }
    if (best && best !== this.row) { this.renderComposer(best); this.loadAndShow(best, { mine: ++this.ticket }); }
  },
  renderComposer(row) {
    this.row = row; const R = this.robot.rows, name = this.name, cur = dimsOf(row), LG = window.LiquidGlass;
    const syncOpts = (box, items) => {
      const ex = new Map([...box.children].map((c) => [c.dataset.optKey, c])), keep = new Set(items.map((it) => it.key));
      for (const [k, node] of ex) if (!keep.has(k)) { node.remove(); ex.delete(k); }
      items.forEach((it, idx) => {
        let b = ex.get(it.key); const on = cur[it.dim] === it.value, ok = this.fit(it.dim, it.value, cur).length > 0;
        if (!b) { b = el('button', { type: 'button' }, el('span', { textContent: it.text })); b.dataset.optKey = it.key; b.addEventListener('click', () => this.pick(b._dim, b._value)); box.insertBefore(b, box.children[idx] || null); LG?.attachGlass(b, { kind: 'tinted' }); }
        else { if (b.firstChild.textContent !== it.text) b.firstChild.textContent = it.text; if (box.children[idx] !== b) box.insertBefore(b, box.children[idx] || null); }
        b._dim = it.dim; b._value = it.value; b.disabled = !ok; b.title = ok ? '' : (it.title || ''); b.setAttribute('aria-pressed', String(on));
      });
    };
    const stances = this.robot.stances.filter((k) => R.some((r) => r.start === k));
    syncOpts($('starts'), stances.map((k) => ({ key: `start:${k}`, dim: 'start', value: k, text: stanceName(name, k) })));
    syncOpts($('ends'), stances.map((k) => ({ key: `end:${k}`, dim: 'end', value: k, text: stanceName(name, k), title: 'Not available' })));
    syncOpts($('motions'), MOTIONS.filter(([k]) => R.some((r) => r.middle.action === k)).map(([k, text]) => ({ key: `kind:${k}`, dim: 'kind', value: k, text, title: 'Not available' })));
    const same = R.filter((r) => r.middle.action === cur.kind), dirs = DIR_ORDER[cur.kind].filter((d) => same.some((r) => dirOf(r) === d));
    $('dir-row').hidden = dirs.length < 2; $('dir-label').textContent = cur.kind === 'jump' ? 'Spin' : 'Direction';
    syncOpts($('dirs'), dirs.map((d) => ({ key: `dir:${d}`, dim: 'dir', value: d, text: DIR_NAME[d], title: 'Not available' })));
    const winds = [...new Set(same.map(windOf))].sort(); $('turn-row').hidden = winds.length < 2;
    syncOpts($('turns'), winds.map((w) => ({ key: `wind:${w}`, dim: 'wind', value: w, text: w ? 'Double' : 'Single', title: 'Not available' })));
    $('rot').textContent = row.angle ? `Net aerial rotation ${row.angle}°, determined automatically by start/end stances and turn count.` : '';
  },
  note(text) { $('note').textContent = text || ''; },
  loadTelemetry(row, mine) {
    const tn = flipTn(); if (!tn) return;
    if (!row.tn) return tn.clear('No torque telemetry exported for this stunt.');
    loadTn(row.tn, `clips/tn_${row.tn}.js${VQ}`).then((rec) => {
      if (this.ticket !== mine || this.row !== row) return;
      tn.setData(rec, null, `${site.summary[this.name]?.name || this.name} · ${this.label(row)} · ${rec?.joints?.length || 0} joints, Stage-1 feed-forward at ${rec?.fps || 50} Hz`);
      tn.setTime(Stage.time);
    }).catch(() => this.ticket === mine && tn.clear('Could not load torque telemetry.'));
  },
  async loadAndShow(row, { mine, engP = null, meshP = null, isRobotSwitch = false } = {}) {
    clearTimeout(this.policyTimer);
    for (const b of $('mode').children) b.setAttribute('aria-pressed', String(b.dataset.mode === this.mode));
    if (!row) return;
    const name = this.name, sum = site.summary[name], thumb = thumbOf(name), warm = this.engineReady && readyModels.has(name);
    Metrics.clear(); this.loadTelemetry(row, mine);
    if (!warm || !readyClips.has(row.asset)) {
      if (isRobotSwitch) { this.syncRobotCards(name); loader(warm ? 0.55 : 0.22, `Loading ${sum.name}…`, thumb); }
      else { Stage.setPlay(false); loader(0.45, `Loading ${actionName(row)}…`); }
    }
    try {
      const [, buf, track] = await Promise.all([engP || this.ensureEngine(), meshP || rawMesh(name), clipTrack(this.robot, row)]);
      if (this.ticket !== mine) return;
      const V = window.RobotViewer, L = window.LiveTracker;
      if (!this.robot.model.prepared) V.prepareModel(this.robot.model, buf);
      readyModels.add(name); this.syncRobotCards(null);
      const wantPolicy = this.mode === 'policy' && Boolean(sum.live && L?.available(name) && L.hasClip(name, row.id));
      const bounds = V.motionBounds(this.robot.model, track); bounds.min.z = Math.min(bounds.min.z, 0) - 0.04;
      const preview = { duration: row.duration, poses: (t) => ({ solid: V.sample(track, t) }), bounds, fill: 0.86 };
      if (!wantPolicy) {
        loader(null); $('legend').hidden = true;
        this.note(`${this.label(row)} · ${this.mode === 'policy' ? 'Stage-1 optimized trajectory (Mimic pending).' : 'Stage-1 optimized reference trajectory.'}`);
        return void Stage.set(this.robot.model, preview);
      }
      try {
        if (!L.ready(name) || !L.hasRef(name, row.id)) {
          loader(null); $('legend').hidden = true;
          this.note(`${this.label(row)} · Playing instant 3D preview while Web Worker loads live MuJoCo + policy…`);
          Stage.set(this.robot.model, preview);
          if (!L.ready(name)) {
            let best = 0.02; Metrics.loading(best);
            await new Promise((res) => { this.policyTimer = setTimeout(res, 150); });
            if (this.ticket !== mine) return;
            await L.load(name, sum.live, (f) => { best = Math.max(best, f); if (this.ticket === mine) Metrics.loading(best); });
            if (this.ticket !== mine) return;
          }
        }
        const src = await L.source({ name, row }, (m) => this.ticket === mine && Metrics.show(m), bounds, []);
        if (this.ticket !== mine) return src.dispose();
        loader(null); $('legend').hidden = false;
        this.note(`${this.label(row)} · Live in MuJoCo WASM. The policy is an ${sum.live.onnx.toUpperCase()}-compressed copy of the FP32 ONNX policy verified on CPU. Click the robot to push it.`);
        src.fill = 0.86; Stage.set(this.robot.model, src);
      } catch (liveErr) {
        if (liveErr?.aborted) return;
        console.error('[LiveDemo]', liveErr);
        if (this.ticket === mine) {
          loader(null); $('legend').hidden = true;
          if (!Stage.source) Stage.set(this.robot.model, preview);
          setStatus($('status'), $('status-text'), 'bad', 'WASM unavailable');
          this.note(`${this.label(row)} · Live WASM worker failed (${liveErr?.message || 'load error'}). Showing Stage-1 reference preview; switch mode or re-select a robot to retry.`);
        }
      }
    } catch (e) {
      if (e?.aborted) return; console.error(e);
      if (this.ticket === mine) { this.syncRobotCards(null); loader(0, 'Could not load this task. Please refresh.'); }
    }
  },
};

const loadExtData = (ext) => memo('ext:' + ext.id, async () => { site.extData ||= {}; if (!site.extData[ext.id]) await loadScript(ext.script + VQ); return site.extData[ext.id]; });
const ExtPlayground = {
  exts: [], domain: 'all', viewer: null, current: null, payload: null, tracks: [], movingTracks: [], models: [], source: null, mode: 'mimic', ghost: true, liveTimer: 0,
  camKey: 'iso', showTrail: true, playing: false, visible: false, booted: false, time: 0, duration: 0, speed: 1, last: 0, holdUntil: 0, ticket: 0, tabBtns: new Map(), bounds: null,
  hasData() { return Boolean(this.payload); }, getDur() { return this.source?.live ? this.source.duration : this.duration; },
  renderTabs() {
    const list = this.domain === 'all' ? this.exts : this.exts.filter((x) => x.domain === this.domain);
    this.tabBtns.clear();
    $('extTabs').replaceChildren(...list.map((ext) => {
      const hasLive = Boolean(ext.mimicLive);
      const bdg = el('span', { className: 'ext-tab-badge' + (hasLive ? ' is-live' : ''), textContent: hasLive ? `${ext.badge || ext.robotLabel} · Live` : (ext.badge || ext.robotLabel) });
      const btn = el('button', { type: 'button', className: 'ext-tab' }, bdg, el('span', { textContent: ext.short || ext.title }));
      btn.setAttribute('role', 'tab'); btn.setAttribute('aria-selected', String(this.current?.id === ext.id));
      btn.addEventListener('click', () => this.select(ext.id)); this.tabBtns.set(ext.id, btn);
      window.LiquidGlass?.attachGlass(btn, { kind: 'tinted' }); return btn;
    }));
    if (list.length && !list.some((x) => x.id === this.current?.id)) this.select(list[0].id);
  },
  init() {
    const exts = site.extensions || [], sec = $('anytask'), tabs = $('extTabs');
    if (!sec || !tabs || !exts.length) return;
    this.exts = exts; sec.hidden = false;
    this.current = exts.find((x) => x.mimicLive) || exts[0];
    const counts = { all: exts.length, parkour: exts.filter((x) => x.domain === 'parkour').length, apparatus: exts.filter((x) => x.domain === 'apparatus').length, multibody: exts.filter((x) => x.domain === 'multibody').length };
    for (const b of $('extDomainSeg').querySelectorAll('button')) { const d = b.dataset.dom; if (counts[d] != null) b.textContent = `${b.textContent.split(' (')[0]} (${counts[d]})`; }
    bindSeg($('extDomainSeg'), (b) => { this.domain = b.dataset.dom; this.renderTabs(); });
    for (const b of $('extMode').children) b.addEventListener('click', () => this.setMode(b.dataset.mode));
    $('extGhost').addEventListener('click', () => {
      this.ghost = !this.ghost; $('extGhost').setAttribute('aria-pressed', String(this.ghost)); $('extLegend').querySelector('.lg-ghost').hidden = !this.ghost;
      if (this.viewer) this.viewer.dirty = true; this.paint();
    });
    this.renderTracking();
    this.renderTabs();
    bindTransport(this, { play: 'extPlay', restart: 'extRestart', speed: 'extSpeed', scrub: 'extScrub' }, { isLocked: () => Boolean(this.source?.live) });
    $('extTrail').addEventListener('click', () => { this.showTrail = !this.showTrail; $('extTrail').setAttribute('aria-pressed', String(this.showTrail)); this.syncTrails(); this.viewer?.render(); });
    $('extReset').addEventListener('click', () => this.applyCamera(this.camKey));
    const bootId = () => (this.current || this.exts[0]).id;
    const bootObs = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting) && !this.booted) { bootObs.disconnect(); this.select(bootId()); } }, { rootMargin: '280px 0px' });
    bootObs.observe(sec);
    new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; if (this.visible && !this.booted) { bootObs.disconnect(); this.select(bootId()); } }, { rootMargin: '80px 0px' }).observe($('extStage'));
    if (location.hash === '#anytask' || location.hash === '#extensions') this.select(bootId());
  },
  setMode(mode) {
    if (this.mode === mode) return;
    this.mode = mode; this.pressMode(mode);
    if (this.booted && this.current) this.select(this.current.id);
  },
  openLive(extId, mode = 'mimic') {
    if (this.domain !== 'all') $('extDomainSeg').querySelector('button[data-dom="all"]').click();
    this.mode = mode; this.pressMode(mode); this.select(extId);
    $('extCard').scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'center' });
  },
  pressMode(mode) { for (const b of $('extMode').children) b.setAttribute('aria-pressed', String(b.dataset.mode === mode)); },
  setLiveLoading(pct) { setStatus($('extStatus'), $('extStatusText'), 'loading', `Loading ${Math.round(100 * pct)}%`); },
  showLiveMetrics(m) {
    liveStatus($('extStatus'), $('extStatusText'), m, 'Mimic pass'); if (m.error) return;
    const box = $('extMetrics'); box.classList.add('is-live');
    box.replaceChildren(...dlRows([['Tracked so far', `${Math.round(100 * m.completion)}%`], ['Mean pos error', `${fmt(100 * m.posMean, 1)} cm`],
      ['Mean ori error', `${fmt(m.oriMean, 1)}°`], ['Key-body error', `${fmt(100 * m.bodyMean, 1)} cm`]]));
  },
  renderTracking() {
    const box = $('extTrack');
    const mimicRows = this.exts.filter((x) => x.mimicEval);
    if (!box || !mimicRows.length) return;
    box.hidden = false; const badge = $('extTrackBadge');
    const nGpu = mimicRows.filter((x) => x.mimicEval?.tracked_full).length;
    const nLive = mimicRows.filter((x) => x.mimicLive).length;
    badge.className = 'status ' + (nLive > 0 ? 'good' : 'loading');
    badge.textContent = `${nGpu}/${mimicRows.length} GPU · ${nLive}/${mimicRows.length} CPU Live`;
    $('extTrackSub').textContent = 'One BlinkMimic 2 policy per task, trained on MuJoCo-Warp and re-checked as FP32 ONNX on CPU MuJoCo. Red = did not track the full reference.';
    const td = (v) => el('td', { textContent: v ?? '—' });
    const rows = mimicRows.map((x) => {
      const m = x.mimicEval, ok = Boolean(m.tracked_full);
      const cpuStr = m.cpu_onnx_tracked_full == null ? '—' : (m.cpu_onnx_tracked_full ? `Pass (${fmt((m.cpu_onnx_pos_err_m || 0) * 100, 1)} cm)` : 'Fail');
      const actCell = x.mimicLive
        ? el('td', {}, el('button', { type: 'button', className: 'run-live-btn', textContent: 'Run live ↗', onclick: () => this.openLive(x.id, 'mimic') }))
        : td('—');
      return el('tr', {}, td(x.short || x.title),
        el('td', {}, el('b', { className: ok ? 'hi' : 'warn', textContent: m.completion != null ? `${Math.round(m.completion * 100)}%` : '—' })),
        td(m.robust_success_pct != null ? `${fmt(m.robust_success_pct, 0)}%` : '—'),
        td(m.mean_pos_err_m != null ? `${fmt(m.mean_pos_err_m * 100, 1)} cm` : '—'),
        td(m.mean_ori_err_deg != null ? `${fmt(m.mean_ori_err_deg, 1)}°` : '—'),
        td(cpuStr),
        td(m.train_s != null ? `${fmt(m.train_s / 60, 1)} min` : '—'),
        actCell);
    });
    $('extTrackTable').replaceChildren(
      el('thead', {}, el('tr', {}, ...['Task', 'Completion', 'Robust', 'Mean Pos Err', 'Mean Ori Err', 'CPU ONNX', 'Train Time', 'Browser WASM'].map((h) => el('th', { textContent: h })))),
      el('tbody', {}, ...rows));
    $('extTrackNote').textContent = `Completion: fraction of the reference tracked before failure. Robust: survival rate over 32 held-out DR rollouts (friction, mass, PD gain, delay, sensor noise). ${nGpu} of ${mimicRows.length} pass GPU Warp and ${nLive} of ${mimicRows.length} pass pure CPU FP32 ONNX; only CPU-verified policies run live above.`;
  },
  ensureViewer() {
    if (this.viewer) return;
    this.viewer = new window.RobotViewer.Viewer($('ext-canvas'), { fov: 32 }); this.viewer.theme(false);
    this.viewer.onPick = (hit) => this.source?.push?.(hit.direction);
    this.viewer.onOrbit = () => { if (!this.playing) this.viewer?.render(); };
    const loop = (now) => (this.tick(now), requestAnimationFrame(loop)); requestAnimationFrame(loop);
  },
  setPlay(on) { this.playing = Boolean(on && this.payload); this.last = 0; setPlayBtn('extPlay', this.playing); },
  restart() { if (this.source?.live) this.source.restart(); this.time = this.holdUntil = 0; this.paint(); },
  syncTrails() { if (this.viewer && this.payload) this.viewer.setTrails(this.showTrail ? (this.payload.trails || []).map((points, i) => ({ points, ghost: i > 0 })) : []); },
  applyCamera(key) {
    if (!this.viewer || !this.current || !this.bounds) return;
    const cam = this.current.cameras?.[key] || this.current.cameras?.iso || [-1.15, 0.20];
    this.viewer.homeAz = this.viewer.az = cam[0]; this.viewer.homeEl = this.viewer.el = cam[1]; this.viewer.zoom = 1;
    this.viewer.frame(this.bounds, 0.86); this.viewer.render();
  },
  async select(extId) {
    const ext = this.exts.find((x) => x.id === extId); if (!ext) return;
    this.booted = true; this.current = ext; const mine = ++this.ticket;
    clearTimeout(this.liveTimer);
    if (this.source) { this.source.dispose?.(); this.source = null; }
    for (const [id, b] of this.tabBtns) b.setAttribute('aria-selected', String(id === extId));
    $('extDesc').textContent = ext.summary || ''; $('extCode').href = ext.codeUrl || '#';
    $('extRobotBadge').textContent = ext.badge || ext.robotLabel; $('extRobotBadge').hidden = false;
    $('extStatus').hidden = $('extLegend').hidden = true;
    $('extMetrics').classList.remove('is-live');
    $('extMetrics').replaceChildren(...dlRows(ext.metrics));
    $('extLoader').hidden = false; $('extLoaderText').textContent = `Loading ${ext.short || ext.title}…`;
    try {
      await loadEngine();
      const [payload, ...loadedRobots] = await Promise.all([loadExtData(ext), ...ext.robots.map(async (rn) => {
        const [meta, buf] = await Promise.all([robotMeta(rn), rawMesh(rn)]);
        window.RobotViewer.prepareModel(meta.model, buf); readyModels.add(rn); return meta.model;
      })]);
      if (this.ticket !== mine) return;
      this.ensureViewer(); const V = window.RobotViewer, L = window.LiveTracker;
      this.payload = payload; this.duration = payload.duration || 0; this.time = this.holdUntil = 0;
      const mmap = new Map(ext.robots.map((rn, i) => [rn, loadedRobots[i]])), fps = payload.fps || V.FPS;
      this.models = payload.actors.map((a) => mmap.get(a.robot));
      this.tracks = payload.actors.map((a) => decodeTrack(b64Bytes(a.b64), a.frames, a.joints, fps, a.posScale));
      this.movingTracks = (payload.movingProps || []).map((mp) => decodeTrack(b64Bytes(mp.b64), mp.frames, mp.joints, fps, mp.posScale));
      this.viewer.setActors(this.models.map((model) => ({ model, offset: [0, 0, 0] }))); this.viewer.setMovingProps(payload.movingProps || []);
      const box = V.multiMotionBounds(this.models.map((model, i) => ({ model, offset: [0, 0, 0], tracks: [this.tracks[i]] })));
      if (payload.propBounds) box.union(V.makeBox(payload.propBounds[0], payload.propBounds[1]));
      const span = Math.max(2.4, Math.hypot(box.max.x - box.min.x, box.max.y - box.min.y, box.max.z - box.min.z) * 0.62);
      this.viewer.setProps(payload.props || [], { floorZ: payload.floorZ || 0, shadowSpan: span });
      this.bounds = box; this.syncTrails(); this.applyCamera(this.camKey);
      const hasMimic = Boolean(ext.mimicLive && L?.mimicAvailable?.());
      const effMode = hasMimic ? this.mode : 'reference';
      $('extMode').hidden = $('extGhost').hidden = !hasMimic; this.pressMode(effMode);
      $('extGhost').disabled = true; $('extGhost').setAttribute('aria-pressed', String(this.ghost));
      $('extPlay').disabled = $('extRestart').disabled = $('extScrub').disabled = false;
      $('extLoader').hidden = true; this.paint(); this.setPlay(!reduceMotion); this.loadTelemetry(ext, payload, mine);
      ExtTN?.syncScrub();
      if (effMode === 'mimic' && hasMimic) {
        const liveInfo = ext.mimicLive;
        $('extDesc').textContent = `${ext.short || ext.title} · Playing instant 3D preview while Web Worker loads live MuJoCo + BlinkMimic 2 policy…`;
        let best = 0.02;
        try {
          if (!L.mimicReady(ext.id)) {
            this.setLiveLoading(best);
            await new Promise((res) => { this.liveTimer = setTimeout(res, 120); });
            if (this.ticket !== mine) return;
            await L.loadMimic(ext.id, liveInfo, (f) => { best = Math.max(best, f); if (this.ticket === mine) this.setLiveLoading(best); });
            if (this.ticket !== mine) return;
          }
          const src = await L.mimicSource(ext.id, liveInfo, (m) => this.ticket === mine && this.showLiveMetrics(m), box, []);
          if (this.ticket !== mine) return src.dispose();
          this.source = src; this.time = this.holdUntil = 0;
          $('extScrub').disabled = true;
          $('extGhost').disabled = $('extLegend').hidden = false; $('extLegend').querySelector('.lg-ghost').hidden = !this.ghost;
          $('extDesc').textContent = `${ext.short || ext.title} · Live MuJoCo WASM + ${liveInfo.onnx.toUpperCase()} ONNX BlinkMimic 2 policy running in Web Worker (click robot to push).`;
          this.paint(); this.setPlay(!reduceMotion); ExtTN?.syncScrub();
        } catch (liveErr) {
          if (liveErr?.aborted) return;
          console.error('[ExtPlayground live]', liveErr);
          if (this.ticket === mine) {
            setStatus($('extStatus'), $('extStatusText'), 'bad', 'WASM unavailable');
            $('extDesc').textContent = `${ext.short || ext.title} · Live WASM worker failed (${liveErr?.message || 'load error'}). Showing Stage-1 reference preview; select the task again to retry.`;
          }
        }
      }
    } catch (err) {
      if (this.ticket === mine) { $('extLoader').hidden = false; $('extLoaderText').textContent = 'Failed to load 3D scene.'; console.error('[ExtPlayground]', err); }
    }
  },
  loadTelemetry(ext, payload, mine) {
    const tn = extTn(); if (!tn) return;
    if (!ext.tn) return tn.clear(`${ext.short || ext.title}: no torque telemetry exported for this task yet.`);
    loadTn('ext:' + ext.id, ext.tn + VQ).then((rec) => {
      if (this.ticket !== mine) return;
      tn.setData(rec, payload.phases || [], `${ext.short || ext.title} · ${rec?.who || ext.badge} · ${rec?.joints?.length || 0} joints at ${rec?.fps || 50} Hz`); tn.setTime(this.time);
    }).catch(() => this.ticket === mine && tn.clear('Could not load torque telemetry.'));
  },
  tick(now) { tickCtrl(this, now, 950, (dt) => (this.source?.live ? this.source.advance(dt) : Math.min(this.duration, this.time + dt))); },
  paint() {
    if (!this.payload || !this.viewer) return;
    const V = window.RobotViewer, dur = this.getDur();
    if (this.source?.live) {
      const { solid, ghost } = this.source.poses(this.time);
      if (solid.actors) {
        this.viewer.setActorPoses(solid.actors.map((s, i) => ({ solid: s, ghost: this.ghost && ghost?.actors?.[i] ? ghost.actors[i] : null })));
      } else {
        this.viewer.setActorPoses([{ solid, ghost: this.ghost && ghost ? ghost : null }]);
      }
      if (solid.movingProps?.length) this.viewer.setMovingPropPoses(solid.movingProps);
      else if (this.movingTracks.length) this.viewer.setMovingPropPoses(this.movingTracks.map((tr) => V.sample(tr, this.time)));
      if (solid.tether) this.viewer.setTether(solid.tether.anchor, solid.tether.hand);
      else if (this.payload.tether?.active?.length) this.viewer.setTether(null, null);
    } else {
      this.viewer.setActorPoses(this.tracks.map((tr) => ({ solid: V.sample(tr, this.time), ghost: null })));
      if (this.movingTracks.length) this.viewer.setMovingPropPoses(this.movingTracks.map((tr) => V.sample(tr, this.time)));
      const teth = this.payload.tether;
      if (teth?.active?.length) {
        const fi = Math.min(teth.active.length - 1, Math.max(0, Math.round(this.time * (this.payload.fps || V.FPS))));
        this.viewer.setTether(teth.active[fi] ? teth.anchor : null, teth.active[fi] ? teth.hand[fi] : null);
      } else this.viewer.setTether(null, null);
    }
    this.viewer.render();
    $('extClock').textContent = `${this.time.toFixed(2)} / ${dur.toFixed(2)} s`; $('extScrub').value = String(dur ? this.time / dur : 0);
    const ph = (this.payload.phases || []).find((p) => this.time >= p.t0 - 1e-4 && this.time <= p.t1 + 1e-4);
    $('extPhase').textContent = ph ? ph.name : ''; $('extPhase').hidden = !ph;
    ExtTN?.setTime(this.time);
  },
};

// ------------------------------------------------------------------ AnyMotion BibTeX, Liquid Glass & boot
$('bibTitle').textContent = 'BibTeX · AnyMotion';
$('bib').textContent = `@misc{fan2026anymotion,\n  title   = {AnyMotion: One Declarative Trajectory Optimizer for Cross-Morphology Acrobatics and Multi-Body Tasks},\n  author  = {Fan, Ziqi},\n  year    = {2026},\n  url     = {https://fan-ziqi.github.io/anymotion/}\n}`;
$('copy').addEventListener('click', async () => {
  const text = $('bib').textContent;
  const lbl = $('copy').querySelector('span') || $('copy');
  try {
    if (!navigator.clipboard?.writeText) throw new Error('Clipboard API unavailable');
    await navigator.clipboard.writeText(text);
    lbl.textContent = 'Copied';
  } catch {
    const sel = window.getSelection?.(), r = document.createRange?.();
    if (sel && r) { r.selectNodeContents($('bib')); sel.removeAllRanges(); sel.addRange(r); }
    lbl.textContent = 'Selected';
  }
  setTimeout(() => (lbl.textContent = 'Copy'), 1500);
});
function setupLiquidGlass() {
  const LG = window.LiquidGlass; if (!LG) return;
  for (const [sel, opts] of [
    ['.nav', { kind: 'nav', swell: false }], ['.vbtn', { kind: 'vbtn' }], ['#filmX', { kind: 'dark' }],
    ['.nav .pill.out:not(.disabled), .hero-actions .btn:not(.solid):not(.disabled), #extCode, #copy', { kind: 'clear' }],
    ['.pill.solid, .btn.solid, #robots button, #extTabs button, #play, #restart, #speed, #ghost, #flipTnBtn, #stageReset, #extPlay, #extRestart, #extSpeed, #extGhost, #extTnBtn, #extTrail, #extReset', { kind: 'tinted' }],
    ['.trilogy-card, .composer .pick, .bench-card, .pipe-step', { kind: 'card', swell: false }],
    
    ['#legend, #status, #extRobotBadge, #extPhase, #extLegend, #extStatus, .tn-sel', { kind: 'clear', swell: false }],
  ]) document.querySelectorAll(sel).forEach((n) => LG.attachGlass(n, opts));
  const tabs = ['#mode', '#extMode', '#extDomainSeg', '#convSeg', '#studySeg', '#filmChaps'].map((s) => LG.attachGlassTabs(document.querySelector(s), { highlightClass: 'glass-hl' })).filter(Boolean);
  if ($('filmDlg') && tabs.length) new MutationObserver(() => { if ($('filmDlg').open) requestAnimationFrame(() => tabs[tabs.length - 1].sync(false)); }).observe($('filmDlg'), { attributes: true, attributeFilter: ['open'] });
  document.fonts?.ready?.then(() => tabs.forEach((t) => t.sync(false)));
}

setupOverview(); setupAnyTO(); setupVideosAndFilm(); setupConvergenceAndStudy(); ExtPlayground.init();
const demoObs = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) (demoObs.disconnect(), Demo.start()); }, { rootMargin: '180px 0px' });
Demo.initUI(); setupLiquidGlass(); demoObs.observe($('demo'));
window.AnyFlipDemo = Demo; window.AnyFlipStage = Stage; window.AnyFlipExt = ExtPlayground;
})();
