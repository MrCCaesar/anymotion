/* Lightweight Liquid Glass UI (CSS Fresnel rims + native transitions + sliding tab pill) */
(() => {
  'use strict';
  const handles = new WeakMap(), tabHandles = new WeakMap();
  const reducedMotion = typeof window !== 'undefined' ? window.matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };

  function inferKind(host, opts) {
    if (opts.kind) return opts.kind;
    if (opts.material === 'tinted') return 'tinted';
    if (opts.cardShadow) return 'card';
    for (const [c, k] of [['nav', 'nav'], ['vbtn', 'vbtn'], ['film-x', 'dark']]) if (host.classList.contains(c)) return k;
    return 'clear';
  }

  function attachGlass(host, opts = {}) {
    if (!host) return null;
    if (handles.has(host)) return handles.get(host);
    const kind = inferKind(host, opts), interactive = opts.swell ?? (kind !== 'card' && kind !== 'nav');
    host.dataset.lgHost = ''; host.dataset.lgKind = kind;
    const cleanBase = () => { handles.delete(host); delete host.dataset.lgHost; delete host.dataset.lgKind; };
    if (!interactive) { const h = { destroy: cleanBase }; handles.set(host, h); return h; }
    host.dataset.lgInteractive = '';
    const isDisabled = () => host.matches(':disabled, [aria-disabled="true"], .disabled');
    let rect = null;
    const setPos = (e) => {
      if (!rect) return;
      host.style.setProperty('--lg-mx', `${(e.clientX - rect.left).toFixed(1)}px`);
      host.style.setProperty('--lg-my', `${(e.clientY - rect.top).toFixed(1)}px`);
    };
    const onEnter = (e) => { if (e.pointerType === 'mouse' && !isDisabled()) { rect = host.getBoundingClientRect(); setPos(e); host.style.setProperty('--lg-hot', '0.92'); } };
    const onMove = (e) => { if (e.pointerType === 'mouse' && rect) setPos(e); };
    const onLeave = () => { rect = null; host.style.setProperty('--lg-hot', '0'); };
    const evs = [['pointerenter', onEnter], ['pointermove', onMove], ['pointerleave', onLeave]];
    for (const [t, fn] of evs) host.addEventListener(t, fn, { passive: true });
    const h = {
      destroy() {
        cleanBase(); delete host.dataset.lgInteractive;
        for (const [t, fn] of evs) host.removeEventListener(t, fn);
        for (const p of ['--lg-mx', '--lg-my', '--lg-hot']) host.style.removeProperty(p);
      },
    };
    handles.set(host, h);
    return h;
  }

  const defaultSelected = (el) => ['aria-pressed', 'aria-selected', 'aria-checked'].some((a) => el.getAttribute(a) === 'true') || el.classList.contains('on');

  function attachGlassTabs(root, opts = {}) {
    if (!root) return null;
    const existing = tabHandles.get(root);
    if (existing) { existing.sync(false); return existing; }
    const itemSelector = opts.itemSelector ?? '[role="radio"], [role="tab"], button', isSelected = opts.isSelected ?? defaultSelected;
    root.dataset.glassTabs = '';
    const pill = document.createElement('span');
    pill.setAttribute('aria-hidden', 'true'); pill.dataset.glassPill = '';
    pill.className = opts.highlightClass ?? 'glass-hl'; pill.style.opacity = '0';
    root.insertBefore(pill, root.firstChild);
    let last = null, initialized = false, syncing = false;
    const sync = (slide = true) => {
      if (syncing) return;
      syncing = true;
      try {
        const items = [...root.querySelectorAll(itemSelector)];
        for (const b of items) if (b.dataset.glassTab === undefined) b.dataset.glassTab = '';
        const active = items.find(isSelected);
        if (!active) { last = null; pill.style.opacity = '0'; return; }
        const a = root.getBoundingClientRect(), b = active.getBoundingClientRect();
        if (b.width < 2 || b.height < 2) return;
        const next = { x: b.left - a.left - root.clientLeft, y: b.top - a.top - root.clientTop, w: b.width, h: b.height };
        if (last && initialized && ['x', 'y', 'w', 'h'].every((k) => Math.abs(next[k] - last[k]) < 0.5)) return;
        const animate = slide && initialized && !reducedMotion.matches;
        pill.style.transition = animate ? '' : 'none';
        pill.style.width = `${next.w.toFixed(2)}px`; pill.style.height = `${next.h.toFixed(2)}px`;
        pill.style.transform = `translate3d(${next.x.toFixed(2)}px, ${next.y.toFixed(2)}px, 0)`;
        pill.style.opacity = '1';
        if (!animate) void pill.offsetWidth;
        last = next; initialized = true;
      } finally { syncing = false; }
    };
    const ro = new ResizeObserver(() => sync(false)); ro.observe(root);
    const mo = new MutationObserver(() => { if (!syncing) sync(true); });
    mo.observe(root, { subtree: true, childList: true, attributes: true, attributeFilter: ['aria-pressed', 'aria-selected', 'aria-checked', 'class'] });
    sync(false);
    const h = { sync, destroy() { tabHandles.delete(root); ro.disconnect(); mo.disconnect(); pill.remove(); delete root.dataset.glassTabs; } };
    tabHandles.set(root, h);
    return h;
  }

  globalThis.LiquidGlass = { attachGlass, attachGlassTabs };
})();
