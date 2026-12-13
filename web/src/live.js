// In-browser closed-loop policy inference: MuJoCo WASM physics + ONNX Runtime Web actor.
// Runs in a dedicated Web Worker on http(s):// (0 ms main-thread cost).
(function (root) {
  'use strict';
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x)), clamp1 = (c) => clamp(c, -1, 1);
  const quatMat = (w, x, y, z, out = new Float64Array(9)) => (
    out[0] = 1 - 2 * (y * y + z * z), out[1] = 2 * (x * y - w * z), out[2] = 2 * (x * z + w * y),
    out[3] = 2 * (x * y + w * z), out[4] = 1 - 2 * (x * x + z * z), out[5] = 2 * (y * z - w * x),
    out[6] = 2 * (x * z - w * y), out[7] = 2 * (y * z + w * x), out[8] = 1 - 2 * (x * x + y * y), out);
  const mulTN = (A, B, out = new Float64Array(9)) => { for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) out[3 * i + j] = A[i] * B[j] + A[3 + i] * B[3 + j] + A[6 + i] * B[6 + j]; return out; };
  const mulNT = (A, B, out = new Float64Array(9)) => { for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) out[3 * i + j] = A[3 * i] * B[3 * j] + A[3 * i + 1] * B[3 * j + 1] + A[3 * i + 2] * B[3 * j + 2]; return out; };
  function rotvec(R) {
    const th = Math.acos(clamp1((R[0] + R[4] + R[8] - 1) / 2));
    if (th < 1e-6) return [(R[7] - R[5]) * 0.5, (R[2] - R[6]) * 0.5, (R[3] - R[1]) * 0.5];
    const s = Math.sin(th);
    if (s > 1e-6) { const k = th / (2 * s); return [(R[7] - R[5]) * k, (R[2] - R[6]) * k, (R[3] - R[1]) * k]; }
    const ax = Math.sqrt(Math.max(0, (R[0] + 1) * 0.5)), ay = Math.sqrt(Math.max(0, (R[4] + 1) * 0.5)), az = Math.sqrt(Math.max(0, (R[8] + 1) * 0.5));
    let ux = ax, uy = ay, uz = az;
    if (ax >= ay && ax >= az) { uy = (R[1] + R[3] >= 0 ? 1 : -1) * ay; uz = (R[2] + R[6] >= 0 ? 1 : -1) * az; }
    else if (ay >= az) { ux = (R[1] + R[3] >= 0 ? 1 : -1) * ax; uz = (R[5] + R[7] >= 0 ? 1 : -1) * az; }
    else { ux = (R[2] + R[6] >= 0 ? 1 : -1) * ax; uy = (R[5] + R[7] >= 0 ? 1 : -1) * ay; }
    const n = Math.hypot(ux, uy, uz) || 1;
    return [(ux / n) * th, (uy / n) * th, (uz / n) * th];
  }
  const zeros3 = (n) => Array.from({ length: n }, () => [0, 0, 0]);
  const DEG = 180 / Math.PI, PRE = 2, VQ = '?v=__BUILD_HASH__', MAX_CACHED_ROBOTS = 3;
  const STRICT = { rot: 30, ori: 30, zCap: 0.1, zFrac: 0.25, xyFloor: 0.35, xyFrac: 0.75 };
  const geoDeg = (A, B) => { const M = mulTN(A, B); return Math.acos(clamp1((M[0] + M[4] + M[8] - 1) / 2)) * DEG; };

  function pmsmTorqueBounds(qd, tauMax, wMax, knee = 0.7) {
    if (!(wMax > 0) || !Number.isFinite(wMax)) return [-tauMax, tauMax];
    const inv = 1 / Math.max(1e-6, 1 - knee), w = qd / wMax;
    return [clamp((-1 - w) * inv, -1, 1) * tauMax, clamp((1 - w) * inv, -1, 1) * tauMax];
  }
  function applyPmsmClip(m, d, clip, aidx, dadr) {
    if (!clip || clip.enabled === false) return;
    const knee = Number.isFinite(clip.motor_knee) ? clip.motor_knee : 0.7;
    const inv = 1 / Math.max(1e-6, 1 - knee), wMax = clip.w_max, tauMax = clip.tau_max;
    const fr = m.actuator_forcerange, fl = m.actuator_forcelimited, qv = d.qvel;
    for (let i = 0; i < aidx.length; i++) {
      const a = aidx[i], tm = Number(tauMax?.[i]);
      if (!(tm > 0) || !Number.isFinite(tm)) continue;
      const wm = Number(wMax?.[i]);
      let lo = -tm, hi = tm;
      if (wm > 0 && Number.isFinite(wm)) {
        const w = qv[dadr[i]] / wm;
        lo = clamp((-1 - w) * inv, -1, 1) * tm;
        hi = clamp((1 - w) * inv, -1, 1) * tm;
      }
      fl[a] = 1; fr[2 * a] = lo; fr[2 * a + 1] = hi;
    }
  }
  function subtreeMass(model, rootBody) {
    if (model.body_subtreemass && rootBody >= 0 && rootBody < model.body_subtreemass.length && model.body_subtreemass[rootBody] > 0) {
      return model.body_subtreemass[rootBody];
    }
    const mass = model.body_mass, par = model.body_parentid;
    let sum = 0;
    for (let b = 0; b < mass.length; b++) {
      let cur = b;
      while (cur > 0 && cur !== rootBody) cur = par[cur];
      if (cur === rootBody) sum += mass[b];
    }
    return sum > 0 ? sum : Array.from(mass).reduce((a, b) => a + b, 0);
  }

  class Reference {
    constructor(data, J) {
      this.J = J; this.cols = PRE + 13 + 2 * J; this.data = data; this.frames = data.length / this.cols;
      if (!Number.isInteger(this.frames)) throw new Error('bad reference size');
      this.R = Array.from({ length: this.frames }, (_, f) => { const o = f * this.cols + PRE; return quatMat(data[o + 3], data[o + 4], data[o + 5], data[o + 6]); });
    }
    at(f, k) { return this.data[f * this.cols + PRE + k]; }
    heading(f) { return [this.data[f * this.cols], this.data[f * this.cols + 1]]; }
  }

  class Episode {
    constructor(mj, model, spec, ref) {
      const j = spec.joints, adr = Array.from(model.jnt_qposadr), range = Array.from(model.jnt_range), lim = Array.from(model.jnt_limited);
      Object.assign(this, {
        mj, m: model, spec, ref, J: j.names.length, L: ref.frames, H: spec.hist, K: spec.goal_frames, obsDim: spec.obs_dim, goalDim: spec.goal_dim,
        rq: j.root_qpos_adr, rd: j.root_dof_adr, qadr: j.qpos_adr, dadr: j.dof_adr, aidx: j.actuator,
        vel: j.names.map((n) => j.velocity_joints.includes(n)), q0: spec.action.default_q, alpha: spec.action.action_scale,
        vlim: spec.action.velocity_limit.map((v) => (v == null ? Infinity : v)), decimation: spec.timing.decimation, dt: spec.timing.control_dt,
      });
      if (this.obsDim !== 3 * this.J + 12 || this.goalDim !== this.K * (15 + 2 * this.J)) throw new Error('unexpected obs/goal layout');
      this.lo = this.qadr.map((a) => { const id = adr.indexOf(a); return lim[id] ? range[2 * id] : -Infinity; });
      this.hi = this.qadr.map((a) => { const id = adr.indexOf(a); return lim[id] ? range[2 * id + 1] : Infinity; });
      this.rootBody = model.jnt_bodyid[adr.indexOf(this.rq)];
      this.legs = this.vel.map((v, i) => (v ? -1 : i)).filter((i) => i >= 0);
      const h0Raw = Number(spec.h0 ?? spec.init_height_m);
      this.h0 = Number.isFinite(h0Raw) && h0Raw > 0 ? h0Raw : Math.max(0.1, ref.at(0, 2));
      this.maxDz = Math.min(STRICT.zCap, STRICT.zFrac * this.h0);
      this.maxXy = Math.max(STRICT.xyFloor, STRICT.xyFrac * this.h0);
      this.pmsmClip = spec.pmsm_clip && spec.pmsm_clip.enabled !== false ? spec.pmsm_clip : null;
      if (this.pmsmClip) {
        this._origForcerange = Array.from(model.actuator_forcerange);
        this._origForcelimited = Array.from(model.actuator_forcelimited);
      }
      this.data = new mj.MjData(model); this.reset();
    }
    _restoreForcerange() {
      if (!this._origForcerange) return;
      for (let i = 0; i < this._origForcerange.length; i++) this.m.actuator_forcerange[i] = this._origForcerange[i];
      for (let i = 0; i < this._origForcelimited.length; i++) this.m.actuator_forcelimited[i] = this._origForcelimited[i];
    }
    dispose() { this._restoreForcerange(); this.data.delete?.(); }
    reset() {
      this._restoreForcerange();
      const { mj, m, data: d, ref, J } = this, { qpos, qvel, ctrl } = d, R = ref.R[0];
      mj.mj_resetData(m, d);
      for (let k = 0; k < 3; k++) (qpos[this.rq + k] = ref.at(0, k), qvel[this.rd + k] = ref.at(0, 7 + k));
      for (let k = 0; k < 4; k++) qpos[this.rq + 3 + k] = ref.at(0, 3 + k);
      const w = [ref.at(0, 10), ref.at(0, 11), ref.at(0, 12)];
      for (let k = 0; k < 3; k++) qvel[this.rd + 3 + k] = R[k] * w[0] + R[3 + k] * w[1] + R[6 + k] * w[2];
      ctrl.fill(0);
      for (let i = 0; i < J; i++) {
        const q = this.vel[i] ? 0 : clamp(ref.at(0, 13 + i), this.lo[i], this.hi[i]);
        qpos[this.qadr[i]] = q; qvel[this.dadr[i]] = ref.at(0, 13 + J + i); if (!this.vel[i]) ctrl[this.aidx[i]] = q;
      }
      mj.mj_forward(m, d);
      Object.assign(this, { f: 0, aPrev: new Float32Array(J), hist: null, done: false, failedAt: -1, pushed: 0, pushLeft: 0, force: [0, 0, 0],
        acc: { T: 0, cr: [0, 0, 0], cf: [0, 0, 0], zMax: 0, qSum: 0, ori: 0, xy: 0, prevR: null, prevRef: null } });
      this.prevPose = this.curPose = this.snapshot();
    }
    state() { const q = this.data.qpos, rq = this.rq, quat = [q[rq + 3], q[rq + 4], q[rq + 5], q[rq + 6]]; return { p: [q[rq], q[rq + 1], q[rq + 2]], quat, R: quatMat(...quat) }; }
    observe(st = this.state()) {
      const { J, data: d } = this, { qpos, qvel } = d, o = new Float32Array(this.obsDim), R = st.R;
      for (let i = 0; i < J; i++) (o[i] = (this.vel[i] ? 0 : qpos[this.qadr[i]]) - this.q0[i], o[J + i] = qvel[this.dadr[i]]);
      for (let k = 0; k < 3; k++) (o[2 * J + k] = qvel[this.rd + 3 + k], o[2 * J + 3 + k] = -R[6 + k]);
      o.set(this.aPrev, 2 * J + 6);
      const M = mulTN(R, this.ref.R[this.f]), b = 3 * J + 6;
      o[b] = M[0]; o[b + 1] = M[1]; o[b + 2] = M[3]; o[b + 3] = M[4]; o[b + 4] = M[6]; o[b + 5] = M[7]; return o;
    }
    goal(f = this.f) {
      const { ref, J, K } = this, g = new Float32Array(this.goalDim), [c, s] = ref.heading(f), per = 15 + 2 * J;
      for (let k = 1; k <= K; k++) {
        const t = Math.min(f + k, this.L - 1), R = ref.R[t], o = (k - 1) * per, dx = ref.at(t, 0) - ref.at(f, 0), dy = ref.at(t, 1) - ref.at(f, 1);
        g[o] = c * dx + s * dy; g[o + 1] = -s * dx + c * dy; g[o + 2] = ref.at(t, 2) - ref.at(f, 2);
        g[o + 3] = c * R[0] + s * R[3]; g[o + 4] = c * R[1] + s * R[4]; g[o + 5] = -s * R[0] + c * R[3]; g[o + 6] = -s * R[1] + c * R[4];
        g[o + 7] = R[6]; g[o + 8] = R[7];
        for (let a = 0; a < 3; a++) {
          let v = 0, w = 0; for (let b = 0; b < 3; b++) (v += R[3 * b + a] * ref.at(t, 7 + b), w += R[3 * b + a] * ref.at(t, 10 + b));
          g[o + 9 + a] = v; g[o + 12 + a] = w;
        }
        for (let i = 0; i < J; i++) {
          g[o + 15 + i] = this.vel[i] ? 0 : ref.at(t, 13 + i);
          g[o + 15 + J + i] = this.vel[i] ? 0 : 0.1 * ref.at(t, 13 + J + i);
        }
      }
      return g;
    }
    inputs() {
      const st = this.state(), ob = this.observe(st), D = this.obsDim;
      if (!this.hist) { this.hist = new Float32Array(this.H * D); for (let h = 0; h < this.H; h++) this.hist.set(ob, h * D); }
      else { this.hist.copyWithin(0, D); this.hist.set(ob, (this.H - 1) * D); }
      this.record(st); return { obs: ob, obsHist: this.hist.slice(), goal: this.goal() };
    }
    step(action) {
      if (this.done) return { ctrl: Float64Array.from(this.data.ctrl), terminated: this.failedAt >= 0 };
      const { mj, m, data: d, J } = this, ctrl = d.ctrl;
      for (let i = 0; i < J; i++) { const a = this.alpha[i] * action[i]; ctrl[this.aidx[i]] = this.vel[i] ? clamp(a, -this.vlim[i], this.vlim[i]) : this.q0[i] + a; }
      const ctrlCopy = Float64Array.from(ctrl);
      for (let s = 0; s < this.decimation; s++) {
        if (this.pmsmClip) applyPmsmClip(m, d, this.pmsmClip, this.aidx, this.dadr);
        if (this.pushed) { const on = this.pushLeft > 0; for (let k = 0; k < 3; k++) d.xfrc_applied[6 * this.rootBody + k] = on ? this.force[k] : 0; if (on) this.pushLeft -= 1; }
        mj.mj_step(m, d);
      }
      this.aPrev = Float32Array.from(action); this.f += 1;
      const st = this.state(), rR = this.ref.R[this.f], T = this.spec.termination;
      let term = Math.abs(this.ref.at(this.f, 2) - st.p[2]) > T.height_m || Math.abs(rR[8] - st.R[8]) > T.tilt;
      if (!term && T.ori_rad > 0) { const M = mulTN(rR, st.R); term = Math.acos(clamp((M[0] + M[4] + M[8] - 1) / 2, -1 + 1e-6, 1 - 1e-6)) > T.ori_rad; }
      if (term) this.failedAt = this.f; if (term || this.f >= this.L - 1) this.done = true;
      this.prevPose = this.curPose; this.curPose = this.snapshot(); return { ctrl: ctrlCopy, terminated: term };
    }
    push(force, steps = 20) { this.force = force.slice(); this.pushLeft = steps; this.pushed += 1; }
    record(st) {
      const a = this.acc, ref = this.ref, f = this.f, Rr = ref.R[f];
      if (a.prevR) { const v = rotvec(mulNT(st.R, a.prevR)), u = rotvec(mulNT(Rr, a.prevRef)); for (let k = 0; k < 3; k++) (a.cr[k] += v[k], a.cf[k] += u[k]); }
      a.prevR = st.R; a.prevRef = Rr; a.T += 1; a.zMax = Math.max(a.zMax, Math.abs(st.p[2] - ref.at(f, 2)));
      a.ori = geoDeg(st.R, Rr); a.xy = Math.hypot(st.p[0] - ref.at(f, 0), st.p[1] - ref.at(f, 1));
      for (const i of this.legs) a.qSum += Math.abs(this.data.qpos[this.qadr[i]] - ref.at(f, 13 + i));
    }
    metrics() {
      const a = this.acc, n = Math.hypot(...a.cf), refTurn = n * DEG;
      const drot = refTurn < 30 ? Math.hypot(a.cr[0] - a.cf[0], a.cr[1] - a.cf[1], a.cr[2] - a.cf[2]) * DEG
        : (((a.cr[0] - a.cf[0]) * a.cf[0] + (a.cr[1] - a.cf[1]) * a.cf[1] + (a.cr[2] - a.cf[2]) * a.cf[2]) / Math.max(n, 1e-9)) * DEG;
      const full = a.T >= this.L - 1 && this.failedAt < 0, joint = a.T ? (a.qSum / (a.T * this.legs.length)) * DEG : 0;
      return { done: this.done, frame: this.f, frames: this.L, dt: this.dt, failedAt: this.failedAt, pushed: this.pushed, refTurn, rot: drot,
        ori: a.ori, z: a.zMax, xy: a.xy, maxDz: this.maxDz, maxXy: this.maxXy, joint, full,
        success: full && Math.abs(drot) < STRICT.rot && a.ori < STRICT.ori && a.zMax < this.maxDz && a.xy < this.maxXy };
    }
    snapshot() { const q = this.data.qpos, rq = this.rq; return { position: [q[rq], q[rq + 1], q[rq + 2]], quaternion: [q[rq + 3], q[rq + 4], q[rq + 5], q[rq + 6]], joints: this.spec.display.map((i) => q[this.qadr[i]]) }; }
    refPose(f) { const r = this.ref; f = clamp(f, 0, this.L - 1); return { position: [r.at(f, 0), r.at(f, 1), r.at(f, 2)], quaternion: [r.at(f, 3), r.at(f, 4), r.at(f, 5), r.at(f, 6)], joints: this.spec.display.map((i) => (this.vel[i] ? 0 : r.at(f, 13 + i))) }; }
  }

  class TaskMimicEpisode {
    constructor(mj, model, spec) {
      const j = spec.joints;
      if (!Number.isInteger(spec.hist) || spec.hist < 1) throw new Error(`${spec.task}: policy_spec.hist missing; re-export with anytask/mimic/export_web.py`);
      Object.assign(this, {
        mj, m: model, spec, nu: spec.nu, obsDim: spec.obs_dim, L: spec.frames, ffScale: spec.ff_scale,
        qadr: j.qpos_adr, vadr: j.dof_adr, rootQ: j.root_qpos_adr, rootV: j.root_dof_adr, rootBody: j.root_body,
        wheel: j.wheel, kp: j.kp, kd: j.kd, kv: j.kv, actScale: j.act_scale,
        actors: spec.actors, movingProps: spec.moving_props, bodyIds: spec.body_ids, H: spec.hist, gInfo: spec.grips, gItems: spec.grips.items,
        decim: spec.timing.decimation, phyDt: spec.timing.physics_dt, dt: spec.timing.control_dt,
        rQpos: spec.ref_qpos, rQvel: spec.ref_qvel, rTau: spec.ref_tau_ff, rBody: spec.ref_body_pos,
      });
      this.ng = this.gItems.length;
      this.aidx = Array.from({ length: this.nu }, (_, i) => i);
      this.pmsmClip = spec.pmsm_clip && spec.pmsm_clip.enabled !== false ? spec.pmsm_clip : null;
      if (this.pmsmClip) {
        this._origForcerange = Array.from(model.actuator_forcerange);
        this._origForcelimited = Array.from(model.actuator_forcelimited);
      }
      const nQuat = (q) => { const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1; return quatMat(q[0] / n, q[1] / n, q[2] / n, q[3] / n); };
      this.rRootR = this.rootQ.map((rq) => Array.from({ length: this.L }, (_, t) => nQuat([this.rQpos[t][rq + 3], this.rQpos[t][rq + 4], this.rQpos[t][rq + 5], this.rQpos[t][rq + 6]])));
      this.data = new mj.MjData(model);
      this.reset();
    }
    _restoreForcerange() {
      if (!this._origForcerange) return;
      for (let i = 0; i < this._origForcerange.length; i++) this.m.actuator_forcerange[i] = this._origForcerange[i];
      for (let i = 0; i < this._origForcelimited.length; i++) this.m.actuator_forcelimited[i] = this._origForcelimited[i];
    }
    dispose() { this._restoreForcerange(); this.data.delete?.(); }
    reset() {
      this._restoreForcerange();
      const { mj, m, data: d, spec } = this;
      mj.mj_resetData(m, d);
      for (let i = 0; i < spec.qpos0.length; i++) d.qpos[i] = spec.qpos0[i];
      for (let i = 0; i < spec.qvel0.length; i++) d.qvel[i] = spec.qvel0[i];
      d.ctrl.fill(0);
      mj.mj_forward(m, d);
      Object.assign(this, {
        f: 0, aPrev: new Float32Array(this.nu), done: false, failedAt: -1, pushed: 0, pushLeft: 0, force: [0, 0, 0],
        gOn: new Array(this.ng).fill(false), gAncBody: new Array(this.ng).fill(0), gAncLocal: zeros3(this.ng), gPrev: zeros3(this.ng), gAncPrev: zeros3(this.ng),
        obsHist: null, acc: { T: 0, posSum: 0, posMax: 0, oriSum: 0, bodySum: 0 },
      });
      this.gripLatch(0);
      this.prevPose = this.curPose = this.snapshot();
    }
    // World point of body-local offset l on body b (xmat row-major).
    bodyPt(b, l) {
      const { xpos, xmat } = this.data, o3 = 3 * b, o9 = 9 * b;
      return [0, 1, 2].map((r) => xpos[o3 + r] + xmat[o9 + 3 * r] * l[0] + xmat[o9 + 3 * r + 1] * l[1] + xmat[o9 + 3 * r + 2] * l[2]);
    }
    gripPts() { return this.gItems.map((gi) => this.bodyPt(gi.body, gi.local)); }
    ancPts() { return this.gItems.map((gi, i) => (gi.kind === 'tether' ? gi.anchor_world : this.bodyPt(this.gAncBody[i], this.gAncLocal[i]))); }
    // Control-rate latch (anytask/mimic/sim.py `_grip_latch`): engage near reference grips; re-seed both prevs for new/off grips so v_rel = 0.
    gripLatch(fi) {
      if (!this.ng) return;
      const ff = Math.min(fi, this.L - 1), pts = this.gripPts(), { xpos, xmat } = this.data, isNew = [];
      for (let i = 0; i < this.ng; i++) {
        const gi = this.gItems[i], act = Boolean(gi.active[ff]), ab = gi.anchor_bodies[ff], p = pts[i];
        const rp = (ab > 0 && gi.ref_anc_local) ? this.bodyPt(ab, gi.ref_anc_local[ff]) : gi.ref_pt[ff];
        isNew[i] = act && !this.gOn[i] && (Math.hypot(p[0] - rp[0], p[1] - rp[1], p[2] - rp[2]) < this.gInfo.capture_m || gi.kind === 'tether');
        if (isNew[i]) {
          const o3 = 3 * ab, o9 = 9 * ab, dx = p[0] - xpos[o3], dy = p[1] - xpos[o3 + 1], dz = p[2] - xpos[o3 + 2];
          this.gAncBody[i] = ab;
          this.gAncLocal[i] = [0, 1, 2].map((c) => xmat[o9 + c] * dx + xmat[o9 + 3 + c] * dy + xmat[o9 + 6 + c] * dz);
        }
        this.gOn[i] = (this.gOn[i] || isNew[i]) && act;
      }
      const anc = this.ancPts();
      for (let i = 0; i < this.ng; i++) if (isNew[i] || !this.gOn[i]) { this.gPrev[i] = pts[i]; this.gAncPrev[i] = anc[i].slice(); }
      const conns = this.gInfo.connects;
      if (conns && conns.length) {
        const eqA = this.data.eq_active, eqD = this.m.eq_data;
        for (const [gi, ab, eqId] of conns) {
          const on = Boolean(this.gOn[gi]) && this.gAncBody[gi] === ab;
          eqA[eqId] = on ? 1 : 0;
          if (on) { const al = this.gAncLocal[gi], o = 11 * eqId; eqD[o + 3] = al[0]; eqD[o + 4] = al[1]; eqD[o + 5] = al[2]; }
        }
      }
    }
    // Galilean-invariant spring-damper / tension-only tether (sim.py `_grip_forces`): v_rel = ((p - gPrev) - (anc - gAncPrev)) / dt.
    gripForces(fi) {
      const ff = Math.min(fi, this.L - 1), pts = this.gripPts(), ancs = this.ancPts(), d = this.data, xipos = d.xipos, X = d.xfrc_applied;
      const { k: gk, c: gc, fmax, connects: conns } = this.gInfo, hasConn = Boolean(conns && conns.length);
      const wrench = (b, P, F, sgn) => {
        const o = 6 * b, r = [P[0] - xipos[3 * b], P[1] - xipos[3 * b + 1], P[2] - xipos[3 * b + 2]];
        X[o] += sgn * F[0]; X[o + 1] += sgn * F[1]; X[o + 2] += sgn * F[2];
        X[o + 3] += sgn * (r[1] * F[2] - r[2] * F[1]); X[o + 4] += sgn * (r[2] * F[0] - r[0] * F[2]); X[o + 5] += sgn * (r[0] * F[1] - r[1] * F[0]);
      };
      for (let i = 0; i < this.ng; i++) {
        const gi = this.gItems[i], p = pts[i], anc = ancs[i], pr = this.gPrev[i], ap = this.gAncPrev[i];
        const v = [0, 1, 2].map((k) => ((p[k] - pr[k]) - (anc[k] - ap[k])) / this.phyDt);
        this.gPrev[i] = p; this.gAncPrev[i] = anc.slice();
        if (!this.gOn[i] || (hasConn && gi.kind !== 'tether')) continue;
        const dv = [anc[0] - p[0], anc[1] - p[1], anc[2] - p[2]];
        let F;
        if (gi.kind === 'tether') {
          const dist = Math.max(Math.hypot(...dv), 1e-6), u = dv.map((x) => x / dist);
          const mag = Math.max(0, gk * (dist - gi.length[ff]) - gc * (v[0] * u[0] + v[1] * u[1] + v[2] * u[2]));
          F = u.map((x) => mag * x);
        } else F = dv.map((x, k) => gk * x - gc * v[k]);
        const fmax_i = gi.fmax ?? fmax;
        const fn = Math.hypot(...F); if (fn > fmax_i) F = F.map((x) => x * (fmax_i / fn));
        wrench(gi.body, p, F, 1);
        if (gi.kind !== 'tether' && this.gAncBody[i] > 0) wrench(this.gAncBody[i], anc, F, -1);
      }
    }
    // BlinkMimic 2 ONNX contract (anytask/mimic/export_web.py): `obs` (1, hist * obs_dim) -> `action` (1, nu); oldest frame first.
    policyInput() {
      const o = this.inputs(), D = this.obsDim, H = this.H;
      if (H === 1) return o;
      if (!this.obsHist) { this.obsHist = new Float32Array(H * D); for (let h = 0; h < H; h++) this.obsHist.set(o, h * D); }
      else { this.obsHist.copyWithin(0, D); this.obsHist.set(o, (H - 1) * D); }
      return this.obsHist.slice();
    }
    inputs() {
      const d = this.data, { qpos, qvel, xpos } = d, f = Math.min(this.f, this.L - 1), f1 = Math.min(this.f + 1, this.L - 1), f4 = Math.min(this.f + 4, this.L - 1);
      const out = new Float32Array(this.obsDim);
      let off = 0, R0 = null;
      for (let k = 0; k < this.rootQ.length; k++) {
        const rq = this.rootQ[k], rv = this.rootV[k];
        const px = qpos[rq], py = qpos[rq + 1], pz = qpos[rq + 2];
        const qw = qpos[rq + 3], qx = qpos[rq + 4], qy = qpos[rq + 5], qz = qpos[rq + 6], qn = Math.hypot(qw, qx, qy, qz) || 1;
        const R = quatMat(qw / qn, qx / qn, qy / qn, qz / qn);
        if (k === 0) R0 = R;
        for (const ff of [f1, f4]) {
          const dx = this.rQpos[ff][rq] - px, dy = this.rQpos[ff][rq + 1] - py, dz = this.rQpos[ff][rq + 2] - pz;
          out[off++] = R[0] * dx + R[3] * dy + R[6] * dz;
          out[off++] = R[1] * dx + R[4] * dy + R[7] * dz;
          out[off++] = R[2] * dx + R[5] * dy + R[8] * dz;
          const M = mulTN(R, this.rRootR[k][ff]);
          out[off++] = M[0]; out[off++] = M[1]; out[off++] = M[3]; out[off++] = M[4]; out[off++] = M[6]; out[off++] = M[7];
        }
        const vx = qvel[rv], vy = qvel[rv + 1], vz = qvel[rv + 2];
        const vrx = this.rQvel[f1][rv], vry = this.rQvel[f1][rv + 1], vrz = this.rQvel[f1][rv + 2];
        out[off++] = pz;
        out[off++] = R[6]; out[off++] = R[7]; out[off++] = R[8];
        out[off++] = R[0] * vx + R[3] * vy + R[6] * vz; out[off++] = R[1] * vx + R[4] * vy + R[7] * vz; out[off++] = R[2] * vx + R[5] * vy + R[8] * vz;
        out[off++] = qvel[rv + 3]; out[off++] = qvel[rv + 4]; out[off++] = qvel[rv + 5];
        out[off++] = R[0] * vrx + R[3] * vry + R[6] * vrz; out[off++] = R[1] * vrx + R[4] * vry + R[7] * vrz; out[off++] = R[2] * vrx + R[5] * vry + R[8] * vrz;
        out[off++] = this.rQvel[f1][rv + 3]; out[off++] = this.rQvel[f1][rv + 4]; out[off++] = this.rQvel[f1][rv + 5];
      }
      const nu = this.nu;
      for (let i = 0; i < nu; i++) out[off++] = this.wheel[i] ? 0 : qpos[this.qadr[i]] - this.rQpos[f][this.qadr[i]];
      for (let i = 0; i < nu; i++) out[off++] = this.wheel[i] ? 0 : this.rQpos[f1][this.qadr[i]] - qpos[this.qadr[i]];
      for (let i = 0; i < nu; i++) out[off++] = this.wheel[i] ? 0 : this.rQpos[f4][this.qadr[i]] - qpos[this.qadr[i]];
      for (let i = 0; i < nu; i++) out[off++] = 0.1 * qvel[this.vadr[i]];
      for (let i = 0; i < nu; i++) out[off++] = 0.1 * this.rQvel[f1][this.vadr[i]];
      for (let i = 0; i < nu; i++) out[off++] = this.aPrev[i];
      for (let bi = 0; bi < this.bodyIds.length; bi++) {
        const b3 = 3 * this.bodyIds[bi], rb = this.rBody[f1][bi];
        const dx = rb[0] - xpos[b3], dy = rb[1] - xpos[b3 + 1], dz = rb[2] - xpos[b3 + 2];
        out[off++] = R0[0] * dx + R0[3] * dy + R0[6] * dz;
        out[off++] = R0[1] * dx + R0[4] * dy + R0[7] * dz;
        out[off++] = R0[2] * dx + R0[5] * dy + R0[8] * dz;
      }
      const ph = f / Math.max(this.L - 1, 1);
      out[off++] = ph; out[off++] = Math.sin(2 * Math.PI * ph); out[off++] = Math.cos(2 * Math.PI * ph);
      for (let i = 0; i < this.ng; i++) out[off++] = this.gOn[i] ? 1 : 0;
      for (let i = 0; i < this.ng; i++) out[off++] = this.gItems[i].active[f1] ? 1 : 0;
      for (let i = 0; i < out.length; i++) out[i] = Number.isFinite(out[i]) ? clamp(out[i], -100, 100) : 0;
      return out;
    }
    step(action) {
      if (this.done) return;
      const { mj, m, data: d, nu } = this, f0 = Math.min(this.f, this.L - 1), f1 = Math.min(this.f + 1, this.L - 1);
      for (let i = 0; i < nu; i++) {
        const a = clamp(action[i], -4, 4), tau = this.ffScale * this.rTau[f0][i];
        const qr = this.rQpos[f1][this.qadr[i]], qdr = this.rQvel[f1][this.vadr[i]];
        d.ctrl[i] = this.wheel[i]
          ? qdr + this.actScale[i] * a + tau / Math.max(this.kv[i], 1e-6)
          : qr + this.actScale[i] * a + (tau + this.kd[i] * qdr) / Math.max(this.kp[i], 1e-6);
        this.aPrev[i] = a;
      }
      for (let s = 0; s < this.decim; s++) {
        if (this.pmsmClip) applyPmsmClip(m, d, this.pmsmClip, this.aidx, this.vadr);
        if (this.ng || this.pushed) d.xfrc_applied.fill(0);
        if (this.ng) { this.gripLatch(f0); this.gripForces(f0); }
        if (this.pushed) {
          const on = this.pushLeft > 0;
          for (let k = 0; k < 3; k++) d.xfrc_applied[6 * this.rootBody + k] += on ? this.force[k] : 0;
          if (on) this.pushLeft -= 1;
        }
        mj.mj_step(m, d);
        if (this.ng) mj.mj_kinematics(m, d);
      }
      if (!this.ng) mj.mj_kinematics(m, d);
      this.f += 1;
      this.gripLatch(this.f);
      const rf = Math.min(this.f, this.L - 1);
      let pe = 0, oeDeg = 0;
      for (let k = 0; k < this.rootQ.length; k++) {
        const rq = this.rootQ[k];
        const dpk = Math.hypot(d.qpos[rq] - this.rQpos[rf][rq], d.qpos[rq + 1] - this.rQpos[rf][rq + 1], d.qpos[rq + 2] - this.rQpos[rf][rq + 2]);
        const qw = d.qpos[rq + 3], qx = d.qpos[rq + 4], qy = d.qpos[rq + 5], qz = d.qpos[rq + 6], qn = Math.hypot(qw, qx, qy, qz) || 1;
        const R1 = quatMat(qw / qn, qx / qn, qy / qn, qz / qn);
        pe = Math.max(pe, dpk);
        oeDeg = Math.max(oeDeg, geoDeg(R1, this.rRootR[k][rf]));
      }
      let bMax = 0, bSum = 0;
      for (let bi = 0; bi < this.bodyIds.length; bi++) {
        const b3 = 3 * this.bodyIds[bi], rb = this.rBody[rf][bi];
        const bd = Math.hypot(d.xpos[b3] - rb[0], d.xpos[b3 + 1] - rb[1], d.xpos[b3 + 2] - rb[2]);
        bMax = Math.max(bMax, bd); bSum += bd;
      }
      const bMean = this.bodyIds.length ? bSum / this.bodyIds.length : 0, a = this.acc;
      a.T += 1; a.posSum += pe; a.posMax = Math.max(a.posMax, pe); a.oriSum += oeDeg; a.bodySum += bMean;
      const T = this.spec.termination;
      const term = !Number.isFinite(pe) || pe > T.pos_m || (oeDeg / DEG) > T.ori_rad || bMax > T.body_m;
      if (term) this.failedAt = this.f;
      if (term || this.f >= this.L - 1) this.done = true;
      this.prevPose = this.curPose; this.curPose = this.snapshot();
    }
    push(force, steps = 20) { this.force = force.slice(); this.pushLeft = steps; this.pushed += 1; }
    metrics() {
      const a = this.acc, full = a.T >= this.L - 1 && this.failedAt < 0;
      return {
        mimic: true, done: this.done, frame: this.f, frames: this.L, dt: this.dt, failedAt: this.failedAt, pushed: this.pushed,
        posMean: a.T ? a.posSum / a.T : 0, posMax: a.posMax, oriMean: a.T ? a.oriSum / a.T : 0, bodyMean: a.T ? a.bodySum / a.T : 0,
        completion: Math.min(1, this.f / Math.max(1, this.L - 1)), full, success: full,
      };
    }
    snapshot() {
      const q = this.data.qpos, { xpos, xquat } = this.data;
      const actors = this.actors.map((ac) => {
        const rq = ac.root_qpos_adr;
        return { position: [q[rq], q[rq + 1], q[rq + 2]], quaternion: [q[rq + 3], q[rq + 4], q[rq + 5], q[rq + 6]], joints: ac.joint_qpos_adr.map((i) => q[i]) };
      });
      const movingProps = this.movingProps.map((mp) => {
        const b3 = 3 * mp.body_id, b4 = 4 * mp.body_id;
        return { position: [xpos[b3], xpos[b3 + 1], xpos[b3 + 2]], quaternion: [xquat[b4], xquat[b4 + 1], xquat[b4 + 2], xquat[b4 + 3]], joints: [] };
      });
      let tether = null;
      if (this.ng && this.gItems[0].kind === 'tether' && this.gOn[0]) {
        const pts = this.gripPts();
        tether = { anchor: this.gItems[0].anchor_world, hand: pts[0] };
      }
      return { ...actors[0], actors, movingProps, tether };
    }
    refPose(f) {
      f = clamp(f, 0, this.L - 1);
      const q = this.rQpos[f];
      const actors = this.actors.map((ac) => {
        const rq = ac.root_qpos_adr;
        return { position: [q[rq], q[rq + 1], q[rq + 2]], quaternion: [q[rq + 3], q[rq + 4], q[rq + 5], q[rq + 6]], joints: ac.joint_qpos_adr.map((i) => q[i]) };
      });
      return { ...actors[0], actors };
    }
  }

  function lerpOne(a, b, u) {
    let dot = 0; for (let k = 0; k < 4; k++) dot += a.quaternion[k] * b.quaternion[k];
    const s = dot < 0 ? -1 : 1, q = a.quaternion.map((x, k) => x * (1 - u) + b.quaternion[k] * u * s), n = Math.hypot(...q) || 1;
    return { position: a.position.map((x, k) => x + (b.position[k] - x) * u), quaternion: q.map((x) => x / n), joints: (a.joints || []).map((x, k) => x + (b.joints[k] - x) * u) };
  }
  function lerpPose(a, b, u) {
    const base = lerpOne(a, b, u);
    if (a.actors && b.actors) base.actors = a.actors.map((pa, i) => lerpOne(pa, b.actors[i], u));
    if (a.movingProps && b.movingProps) base.movingProps = a.movingProps.map((pa, i) => lerpOne(pa, b.movingProps[i], u));
    if (a.tether && b.tether) base.tether = { anchor: a.tether.anchor, hand: a.tether.hand.map((x, k) => x + (b.tether.hand[k] - x) * u) };
    else if (a.tether || b.tether) base.tether = u < 0.5 ? a.tether : b.tether;
    return base;
  }
  const decodeBytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
  async function fetchBytes(url, onProgress, signal) {
    const res = await fetch(url, signal ? { signal } : undefined);
    if (!res.ok) throw new Error('failed to load ' + url);
    const total = Number(res.headers.get('content-length')) || 0, reader = res.body.getReader(), chunks = [];
    let loaded = 0;
    try { for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); loaded += value.byteLength; onProgress?.(loaded, total); } }
    catch (e) { try { reader.cancel(); } catch {} throw e; }
    let blob = new Blob(chunks); const head = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
    if (head[0] === 0x1f && head[1] === 0x8b) blob = await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).blob();
    return new Uint8Array(await blob.arrayBuffer());
  }

  class RuntimeLoader {
    constructor({ onEvict = null, getProtected = null } = {}) {
      Object.assign(this, { runtime: null, rtPromise: null, robots: new Map(), loads: new Map(), aborts: new Map(), progressCb: new Map(), rawRefs: new Map(), onEvict, getProtected });
      root.__ANYFLIP_LIVE_REF = (robotName, clipId, b64) => this.rawRefs.set(`${robotName}/${clipId}`, b64);
    }
    async ensureRuntime(onProgress) {
      if (this.runtime) return this.runtime;
      return (this.rtPromise ||= (async () => {
        const got = { mj: 0, ort: 0 }, size = { mj: 2.7e6, ort: 3.0e6 };
        const rep = (k) => (l, t) => { got[k] = l; if (t) size[k] = t; onProgress?.(0.9 * clamp((got.mj + got.ort) / (size.mj + size.ort), 0, 1), 'Loading WebAssembly runtime'); };
        if (!root.__loadMujoco) root.importScripts('vendor/mujoco.loader.js');
        if (!root.ort) root.importScripts('vendor/ort.loader.js');
        const [mjWasm, ortWasm] = await Promise.all([fetchBytes('vendor/mujoco.wasm.gz', rep('mj')), fetchBytes('vendor/ort.wasm.gz', rep('ort'))]);
        onProgress?.(0.92, 'Starting WebAssembly');
        const mj = await root.__loadMujoco({ wasmBinary: mjWasm, locateFile: (p) => p }), ort = root.ort;
        Object.assign(ort.env.wasm, { numThreads: 1, proxy: false, wasmPaths: { mjs: URL.createObjectURL(new Blob([root.__ORT_MJS], { type: 'text/javascript' })) }, wasmBinary: ortWasm });
        root.__ORT_MJS = null; return (this.runtime = { mj, ort });
      })().catch((e) => { this.rtPromise = null; throw e; }));
    }
    evict(keepName = null) {
      const protectedKeys = new Set(this.getProtected?.() || []);
      if (keepName) protectedKeys.add(keepName);
      for (const [key, entry] of [...this.robots.entries()]) {
        if (this.robots.size <= MAX_CACHED_ROBOTS) break;
        if (protectedKeys.has(key)) continue;
        this.robots.delete(key);
        this.loads.delete(key);
        entry.refs?.clear?.();
        try { entry.model?.delete?.(); } catch {}
        try { Promise.resolve(entry.session?.release?.()).catch(() => {}); } catch {}
        this.onEvict?.(key);
      }
    }
    loadRobot(name, base, displayName, onProgress) {
      if (this.robots.has(name)) {
        const entry = this.robots.get(name);
        this.robots.delete(name);
        this.robots.set(name, entry);
        return Promise.resolve(entry);
      }
      if (onProgress) this.progressCb.set(name, onProgress);
      if (!this.loads.has(name)) {
        const ctrl = new AbortController(), progress = (f, t) => this.progressCb.get(name)?.(clamp(f, 0, 1), t);
        this.aborts.set(name, ctrl);
        const p = (async () => {
          const [{ mj, ort }, [meta, onnx]] = await Promise.all([
            this.ensureRuntime((f, l) => progress(0.55 * f, l)),
            Promise.all([fetch(`${base}meta.json${VQ}`, { signal: ctrl.signal }).then((r) => (r.ok ? r.json() : Promise.reject(new Error('meta ' + name)))),
              fetchBytes(`${base}policy.onnx.gz${VQ}`, (l, t) => progress(0.55 + 0.35 * clamp(t ? l / t : 0.5, 0, 1), `Loading ${displayName} policy`), ctrl.signal)]),
          ]);
          if (ctrl.signal.aborted) { const ab = new Error('aborted'); ab.name = 'AbortError'; throw ab; }
          progress(0.94, 'Compiling policy');
          const model = mj.MjModel.from_xml_string(meta.xml), session = await ort.InferenceSession.create(onnx, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
          const entry = { spec: meta.spec, model, session, base, refs: new Map() };
          this.robots.set(name, entry);
          this.evict(name);
          progress(1.0, 'Ready'); return entry;
        })();
        p.catch(() => this.loads.delete(name)); p.finally(() => { if (this.aborts.get(name) === ctrl) this.aborts.delete(name); });
        this.loads.set(name, p);
      }
      return this.loads.get(name);
    }
    loadRef(r, name, clipId) {
      if (r.refs.has(clipId)) return r.refs.get(clipId);
      const key = `${name}/${clipId}`; if (!this.rawRefs.has(key)) root.importScripts(`${r.base}ref/${clipId}.js${VQ}`);
      const bytes = decodeBytes(this.rawRefs.get(key)); this.rawRefs.delete(key);
      const ref = new Reference(new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4), r.spec.joints.names.length);
      r.refs.set(clipId, ref); return ref;
    }
    cancelOtherLoads(keep) { for (const [n, ctrl] of this.aborts.entries()) if (n !== keep) ctrl.abort(); }
  }

  // One closed-loop runner for both AnyFlip (obs history + goal) and AnyTask BlinkMimic 2 (`obs` -> `action`) episodes.
  class Runner {
    constructor(ort, r, ep, J, emit) {
      const s = r.spec, sess = r.session;
      const infer = ep instanceof TaskMimicEpisode
        ? async () => { const obs = ep.policyInput(); return (await sess.run({ obs: new ort.Tensor('float32', obs, [1, obs.length]) })).action.data; }
        : async () => {
          const x = ep.inputs(), [inObs, inGoal] = Object.keys(s.onnx.inputs);
          return (await sess.run({ [inObs]: new ort.Tensor('float32', x.obsHist, [1, s.hist, s.obs_dim]), [inGoal]: new ort.Tensor('float32', x.goal, [1, x.goal.length]) }))[Object.keys(s.onnx.outputs)[0]].data;
        };
      Object.assign(this, { r, ep, J, emit, infer, pushMassKg: subtreeMass(r.model, ep.rootBody), gen: 1, targetClock: 0.04, busy: false, msSum: 0, msN: 0 });
    }
    startInfo() { const ep = this.ep; return { gen: this.gen, L: ep.L, dt: ep.dt, J: this.J, pose0: ep.curPose, refPoses: Array.from({ length: ep.L }, (_, f) => ep.refPose(f)), metrics: ep.metrics() }; }
    async pump() {
      if (this.busy) return;
      this.busy = true;
      const { ep, gen } = this;
      try {
        while (this.gen === gen && !ep.done && ep.f * ep.dt < this.targetClock + 3 * ep.dt) {
          const t0 = performance.now(), action = await this.infer();
          if (this.gen !== gen) break;
          ep.step(action); this.msSum += performance.now() - t0; this.msN += 1;
          this.emit('step', { gen, f: ep.f, pose: ep.curPose, done: ep.done, failedAt: ep.failedAt, metrics: ep.metrics(), ms: this.msSum / this.msN });
        }
      } catch (err) { this.emit('error', { message: String(err?.message || err) }); } finally { this.busy = false; }
    }
    setClock(clock) { this.targetClock = clock; this.pump(); }
    restart() { this.gen += 1; this.ep.reset(); this.targetClock = 0.04; this.emit('restarted', { gen: this.gen, pose0: this.ep.curPose, metrics: this.ep.metrics() }); this.pump(); }
    push(direction) { if (!this.ep.done) { const F = 0.6 * 9.81 * this.pushMassKg; this.ep.push([direction[0] * F, direction[1] * F, 0], 20); this.emit('metrics', { gen: this.gen, metrics: this.ep.metrics() }); } }
    dispose() { this.gen += 1; this.ep.dispose(); }
  }

  root.LiveCore = { Episode, TaskMimicEpisode, Reference, quatMat, rotvec, lerpPose, STRICT, pmsmTorqueBounds, applyPmsmClip, subtreeMass, MAX_CACHED_ROBOTS };
  if (typeof WorkerGlobalScope !== 'undefined' && root instanceof WorkerGlobalScope) {
    const reqIds = new Map(), activeMap = new Map();
    const loader = new RuntimeLoader({
      getProtected: () => [...activeMap.values()].map((e) => e.robotKey),
      onEvict: (name) => root.postMessage({ evt: 'evicted', name }),
    });
    const begin = (m, slot, robotKey, r, ep, J) => {
      activeMap.get(slot)?.runner.dispose();
      const runner = new Runner(loader.runtime.ort, r, ep, J, (evt, data) => root.postMessage({ evt, epId: m.epId, ...data }));
      activeMap.set(slot, { epId: m.epId, robotKey, runner });
      loader.evict(robotKey);
      root.postMessage({ evt: 'started', epId: m.epId, ...runner.startInfo() }); runner.pump();
    };
    root.onmessage = async ({ data: m = {} }) => {
      try {
        if (m.cmd === 'load') {
          if (m.reqId) reqIds.set(m.name, m.reqId);
          const r = await loader.loadRobot(m.name, m.base, m.displayName || m.name, (frac, text) => { const rid = reqIds.get(m.name) || m.reqId; if (rid) root.postMessage({ evt: 'progress', reqId: rid, frac, text }); });
          root.postMessage({ evt: 'loaded', reqId: m.reqId, name: m.name, clips: r.spec.clips || {}, dt: r.spec.timing.control_dt });
        } else if (m.cmd === 'start') {
          const r = await loader.loadRobot(m.name, m.base, m.name);
          begin(m, m.slot || 'flip', m.name, r, new Episode(loader.runtime.mj, r.model, r.spec, loader.loadRef(r, m.name, m.clipId)), r.spec.display.length);
        } else if (m.cmd === 'start_mimic') {
          const key = 'mimic:' + m.task;
          const r = await loader.loadRobot(key, m.base, m.task), ep = new TaskMimicEpisode(loader.runtime.mj, r.model, r.spec);
          begin(m, 'ext', key, r, ep, ep.nu);
        } else if (m.cmd === 'cancel_other_loads') loader.cancelOtherLoads(m.keep);
        else {
          for (const [slot, entry] of activeMap.entries()) {
            if (entry.epId !== m.epId) continue;
            if (m.cmd === 'clock') entry.runner.setClock(m.clock);
            else if (m.cmd === 'restart') entry.runner.restart();
            else if (m.cmd === 'push') entry.runner.push(m.direction);
            else if (m.cmd === 'dispose') { entry.runner.dispose(); activeMap.delete(slot); loader.evict(); }
          }
        }
      } catch (err) { root.postMessage(err?.name === 'AbortError' ? { evt: 'aborted', reqId: m.reqId, epId: m.epId, name: m.name } : { evt: 'error', reqId: m.reqId, epId: m.epId, message: String(err?.message || err) }); }
    };
    return;
  }
  if (typeof document === 'undefined') return;

  const site = root.SiteData, CAN_WORKER = typeof fetch === 'function' && /^https?:/.test(location.protocol) && typeof DecompressionStream === 'function' && typeof Worker === 'function' && typeof WebAssembly === 'object';
  let worker = null, nextId = 1;
  const pendingReqs = new Map(), activeEps = new Map(), loadedRobots = new Set(), loadingRobots = new Map(), loadedRefs = new Set();
  const popReq = (id) => { const r = pendingReqs.get(id); pendingReqs.delete(id); return r; };

  function getWorker() {
    if (worker) return worker;
    const w = new Worker('live.js' + VQ);
    const failWorker = (msg) => {
      if (worker !== w) return;
      worker = null;
      const err = new Error(msg);
      for (const [id, r] of [...pendingReqs.entries()]) { pendingReqs.delete(id); r.reject(err); }
      for (const [epId, h] of [...activeEps.entries()]) { activeEps.delete(epId); h.onError?.(err); }
      loadedRobots.clear(); loadingRobots.clear(); loadedRefs.clear();
      try { w.terminate(); } catch {}
    };
    w.onerror = (e) => { e?.preventDefault?.(); failWorker(e?.message || 'WebAssembly worker failed (out of memory or load error)'); };
    w.onmessageerror = () => failWorker('WebAssembly worker message error');
    w.onmessage = ({ data: m = {} }) => {
      if (m.evt === 'progress') return void pendingReqs.get(m.reqId)?.onProgress?.(m.frac, m.text);
      if (m.evt === 'loaded') { loadedRobots.add(m.name); return void popReq(m.reqId)?.resolve(m); }
      if (m.evt === 'evicted') {
        loadedRobots.delete(m.name);
        for (const k of [...loadedRefs]) if (k.startsWith(m.name + '/')) loadedRefs.delete(k);
        return;
      }
      if (m.evt === 'aborted') { const r = popReq(m.reqId); if (r) { const ab = new Error('aborted'); ab.aborted = true; r.reject(ab); } return; }
      if (m.evt === 'error') { const err = new Error(m.message); popReq(m.reqId)?.reject(err); activeEps.get(m.epId)?.onError?.(err); return; }
      const h = activeEps.get(m.epId); if (!h) return;
      if (m.evt === 'started') h.onStarted(m);
      else if (m.evt === 'step' && h.gen === m.gen) h.onStep(m);
      else if (m.evt === 'restarted') h.onRestarted(m);
      else if (m.evt === 'metrics' && h.gen === m.gen) h.onMetrics?.(m.metrics, { ms: h.ms });
    };
    worker = w;
    return worker;
  }
  function load(key, base, displayName, onProgress) {
    if (loadedRobots.has(key)) return Promise.resolve();
    if (!loadingRobots.has(key)) {
      const reqId = nextId++;
      const p = new Promise((resolve, reject) => { pendingReqs.set(reqId, { resolve, reject, onProgress }); getWorker().postMessage({ cmd: 'load', reqId, name: key, base, displayName }); });
      p.finally(() => loadingRobots.delete(key)); loadingRobots.set(key, { promise: p, reqId });
    } else if (onProgress) { const e = pendingReqs.get(loadingRobots.get(key).reqId); if (e) e.onProgress = onProgress; }
    return loadingRobots.get(key).promise;
  }
  // Start a worker episode and wrap it as an interpolating Stage source (solid = live policy, ghost = reference).
  async function startSource(msg, onStarted, bounds, trails, onMetrics) {
    const w = getWorker(), epId = nextId++;
    let started;
    try {
      started = await new Promise((resolve, reject) => {
        activeEps.set(epId, { gen: 1, onStarted: (m) => { onStarted?.(); resolve(m); }, onError: reject, onStep() {}, onRestarted() {} });
        w.postMessage({ ...msg, epId });
      });
    } catch (err) {
      activeEps.delete(epId);
      throw err;
    }
    const { L, dt, refPoses } = started;
    let frames = [started.pose0], maxF = 0, done = false, clock = 0, ms = null;
    const post = (cmd, extra) => { if (worker === w) w.postMessage({ cmd, epId, ...extra }); };
    const src = {
      live: true, duration: (L - 1) * dt, bounds, fill: 0.90, trails,
      episode: { L, refPose: (f) => refPoses[clamp(f, 0, L - 1)] }, stats: () => ({ ms }),
      poses(time) {
        const fr = clamp(time, 0, maxF * dt) / dt, i0 = Math.min(maxF, Math.floor(fr)), i1 = Math.min(maxF, i0 + 1), rf = Math.min(L - 1, time / dt), ri = Math.floor(rf);
        return { solid: i0 === i1 ? frames[i0] : lerpPose(frames[i0], frames[i1], fr - i0), ghost: lerpPose(refPoses[ri], refPoses[Math.min(L - 1, ri + 1)], rf - ri) };
      },
      advance(dtStep) { clock = Math.min(clock + dtStep, maxF * dt + 0.08); post('clock', { clock }); if (done) src.duration = Math.min(src.duration, maxF * dt); return Math.min(clock, maxF * dt); },
      restart() { clock = 0; src.duration = (L - 1) * dt; post('restart'); }, push(direction) { if (!done) post('push', { direction }); },
      dispose() { activeEps.delete(epId); post('dispose'); },
    };
    const hooks = {
      gen: started.gen, get ms() { return ms; }, onMetrics,
      onError(err) { console.error('[LiveTracker]', err); activeEps.delete(epId); done = true; onMetrics?.({ done: true, error: String(err.message) }, { ms }); },
      onStep(m) { frames[m.f] = m.pose; maxF = Math.max(maxF, m.f); done = m.done; ms = m.ms; onMetrics?.(m.metrics, { ms }); },
      onRestarted(m) { hooks.gen = m.gen; frames = [m.pose0]; maxF = 0; done = false; clock = 0; onMetrics?.(m.metrics, { ms }); },
    };
    activeEps.set(epId, hooks); onMetrics?.(started.metrics, { ms: null }); return src;
  }

  root.LiveTracker = {
    available: (n) => CAN_WORKER && !!site.summary[n]?.live,
    hasClip: (n, c) => Boolean(site.summary[n]?.live?.ids?.includes(c)),
    hasRef: (n, c) => loadedRefs.has(`${n}/${c}`),
    cancelOtherLoads: (keep) => worker?.postMessage({ cmd: 'cancel_other_loads', keep }),
    downloadMB: (n) => site.summary[n]?.live?.mb ?? '?',
    ready: (n) => loadedRobots.has(n),
    load: (name, info, onProgress) => load(name, info.base, site.summary[name]?.name || name, onProgress),
    source: (cur, onMetrics, bounds, trails = []) => startSource({ cmd: 'start', name: cur.name, base: site.summary[cur.name].live.base, clipId: cur.row.id },
      () => loadedRefs.add(`${cur.name}/${cur.row.id}`), bounds, trails, onMetrics),
    mimicAvailable: () => CAN_WORKER,
    mimicReady: (task) => loadedRobots.has('mimic:' + task),
    loadMimic: (task, info, onProgress) => load('mimic:' + task, info.base, task + ' BlinkMimic 2', onProgress),
    mimicSource: (task, info, onMetrics, bounds, trails = []) => startSource({ cmd: 'start_mimic', task, base: info.base }, null, bounds, trails, onMetrics),
  };
})(typeof self !== 'undefined' ? self : globalThis);
