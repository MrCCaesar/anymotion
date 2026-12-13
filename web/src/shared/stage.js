// Shared 3D stage transport, segmented-control wiring, and int16 trajectory decoder for AnyMotion portal.
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);

  function bindSeg(root, onPick) {
    const btns = [...root.querySelectorAll('button')];
    btns.forEach((b) => b.addEventListener('click', () => {
      btns.forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
      onPick(b);
    }));
  }

  function setPlayBtn(id, on) {
    const el = $(id);
    if (!el) return;
    el.classList.toggle('paused', !on);
    el.setAttribute('aria-label', on ? 'Pause' : 'Play');
  }

  function tickCtrl(c, now, holdMs, step) {
    if (!c.hasData() || !c.visible) return void (c.last = 0);
    if (c.playing) {
      const dt = c.last ? Math.min(0.1, (now - c.last) / 1000) * c.speed : 0;
      c.last = now;
      if (c.holdUntil) {
        if (now >= c.holdUntil) c.restart();
      } else {
        c.time = step(dt);
        if (c.time >= c.getDur() - 1e-6) c.holdUntil = now + holdMs;
      }
      c.paint();
    } else if (c.viewer?.dirty) {
      c.paint();
    }
  }

  function bindTransport(ctrl, ids, opts = {}) {
    $(ids.play).addEventListener('click', () => {
      if (!ctrl.hasData()) return;
      if (ctrl.time >= ctrl.getDur() - 1e-6) ctrl.restart();
      ctrl.setPlay(!ctrl.playing);
    });
    $(ids.restart).addEventListener('click', () => (ctrl.restart(), ctrl.setPlay(true)));
    $(ids.speed).addEventListener('click', () => {
      const steps = [1, 0.5, 0.25];
      ctrl.speed = steps[(steps.indexOf(ctrl.speed) + 1) % steps.length];
      ($(ids.speed).querySelector('span') || $(ids.speed)).textContent = ctrl.speed + '×';
    });
    $(ids.scrub).addEventListener('input', (e) => {
      if (!ctrl.hasData() || opts.isLocked?.()) return;
      ctrl.setPlay(false);
      ctrl.holdUntil = 0;
      ctrl.time = Number(e.target.value) * ctrl.getDur();
      ctrl.paint();
    });
    document.addEventListener('visibilitychange', () => (ctrl.last = 0));
  }

  function decodeTrack(bytes, frames, joints, fps, units, posScale) {
    const ch = 7 + joints, stride = ch + 1, ps = posScale || units.position;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const values = new Float32Array(frames * stride);
    for (let f = 0; f < frames; f++) {
      values[f * stride] = f / fps;
      for (let k = 0; k < ch; k++) {
        values[f * stride + 1 + k] = view.getInt16(2 * (f * ch + k), true) / (k < 3 ? ps : k < 7 ? units.quaternion : units.angle);
      }
    }
    return { frames, stride, fps, values };
  }

  window.AnyMotionStage = { bindSeg, setPlayBtn, tickCtrl, bindTransport, decodeTrack };
})();
