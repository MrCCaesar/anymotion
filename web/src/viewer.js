window.RobotViewer = (() => {
// three.js robot viewport: MJCF link hierarchy, visual meshes (world z-up), solid + translucent ghost reference.
const T = window.THREE, FPS = 50;
const decodeBytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
const quat = (q) => new T.Quaternion(q[1], q[2], q[3], q[0]);
const FALLBACK = { body: 0xdadde2, axle: 0x50555d, wheel: 0x1d1f23 };

function prepareModel(model, buffer) {
  if (model.prepared) return model;
  const bytes = new Uint8Array(buffer);
  model.geometries = model.meshes.map((m) => {
    const p = m.offset, C = 3 * m.vertices, I = 3 * m.faces, scale = m.scale / 32767;
    const pos = new Float32Array(C), nrm = new Float32Array(C), nrmSrc = new Int8Array(buffer, p + 2 * C, C);
    for (let i = 0; i < C; i++) {
      const raw = (bytes[p + C + i] << 8) | bytes[p + i];
      pos[i] = m.center[i % 3] + (raw >= 32768 ? raw - 65536 : raw) * scale; nrm[i] = nrmSrc[i] / 127;
    }
    const idx = m.wide ? new Uint32Array(I) : new Uint16Array(I), q0 = p + 3 * C;
    for (let i = 0, acc = 0; i < I; i++) {
      let u = bytes[q0 + i] | (bytes[q0 + I + i] << 8);
      if (m.wide) u = (u | (bytes[q0 + 2 * I + i] << 16) | (bytes[q0 + 3 * I + i] << 24)) >>> 0;
      idx[i] = (acc += (u >>> 1) ^ -(u & 1));
    }
    const g = new T.BufferGeometry();
    if (m.uv) {
      const t0 = q0 + I * (m.wide ? 4 : 2), n = m.vertices, uv = new Float32Array(2 * n);
      for (let c = 0; c < 2; c++) for (let i = 0; i < n; i++) uv[2 * i + c] = m.uv[c] + m.uv[2 + c] * ((bytes[t0 + 2 * c * n + i] | (bytes[t0 + (2 * c + 1) * n + i] << 8)) / 65535);
      g.setAttribute('uv', new T.BufferAttribute(uv, 2));
    }
    g.setAttribute('position', new T.BufferAttribute(pos, 3)); g.setAttribute('normal', new T.BufferAttribute(nrm, 3));
    g.setIndex(new T.BufferAttribute(idx, 1)); g.computeBoundingBox(); return g;
  });
  model.maps = {};
  for (const [id, uri] of Object.entries(model.textures || {})) {
    const tex = new T.TextureLoader().load(uri, () => model.onTexture?.());
    tex.flipY = false; tex.wrapS = tex.wrapT = T.RepeatWrapping; tex.anisotropy = 4; model.maps[id] = tex;
  }
  model.linksMap = new Map(model.links.map((l) => [l.name, l])); model.children = new Map();
  for (const j of model.joints) (model.children.get(j.parent) || model.children.set(j.parent, []).get(j.parent)).push(j);
  model.prepared = true; return model;
}

function sample(track, time) {
  const { frames: n, stride, values: a } = track, fps = track.fps || FPS;
  const u = Math.min(n - 1, Math.max(0, time * fps)), i = Math.floor(u), f = u - i, o = i * stride, b = Math.min(i + 1, n - 1) * stride;
  let dot = 0; for (let k = 4; k < 8; k++) dot += a[o + k] * a[b + k];
  const sgn = dot < 0 ? -1 : 1, q = [0, 1, 2, 3].map((k) => a[o + k + 4] * (1 - f) + a[b + k + 4] * f * sgn), d = Math.hypot(...q);
  return {
    position: [1, 2, 3].map((k) => a[o + k] + (a[b + k] - a[o + k]) * f), quaternion: q.map((x) => x / d),
    joints: Array.from({ length: stride - 8 }, (_, j) => { const from = a[o + 8 + j], dl = a[b + 8 + j] - from; return from + f * (dl > Math.PI ? dl - 2 * Math.PI : dl < -Math.PI ? dl + 2 * Math.PI : dl); }),
  };
}
const poseOf = (model, code) => model.nodes[code];

function paint(hex, cls, map, emissiveMap) {
  if (map) {
    const tex = new T.MeshStandardMaterial({ color: new T.Color(hex || '#ffffff'), map, roughness: 0.48, metalness: 0.02, envMapIntensity: 0.85 });
    map.colorSpace = T.SRGBColorSpace;
    if (emissiveMap) (Object.assign(tex, { emissiveMap, emissive: new T.Color(0xffffff), emissiveIntensity: 0.9 }), (emissiveMap.colorSpace = T.SRGBColorSpace));
    return tex;
  }
  const color = new T.Color(hex ?? FALLBACK[cls]), hsl = {}; color.getHSL(hsl);
  return new T.MeshStandardMaterial({ color, roughness: hsl.l < 0.22 ? 0.68 : 0.38, metalness: cls === 'axle' && !hex ? 0.55 : 0.06, envMapIntensity: 0.85 });
}

function studioEnvironment(renderer) {
  const scene = new T.Scene();
  scene.add(new T.Mesh(new T.BoxGeometry(12, 12, 12), new T.MeshBasicMaterial({ color: 0x5c6068, side: T.BackSide })));
  const floor = new T.Mesh(new T.PlaneGeometry(12, 12), new T.MeshBasicMaterial({ color: 0x2a2c30 })); floor.position.z = -1.5; scene.add(floor);
  for (const [w, h, pos, k] of [[7, 3.5, [0.5, -1, 5.9], 7], [3, 4.5, [5.9, -2.5, 1.5], 3.2], [2.5, 4, [-5.9, 2, 1.2], 1.6], [5, 1.4, [0, 5.9, 2.4], 2.2]]) {
    const m = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ color: new T.Color(k, k, k), side: T.DoubleSide }));
    m.position.set(...pos); m.lookAt(0, 0, 0); scene.add(m);
  }
  const pm = new T.PMREMGenerator(renderer), env = pm.fromScene(scene, 0.04).texture;
  pm.dispose(); scene.traverse((o) => (o.geometry?.dispose(), o.material?.dispose())); return env;
}

class Robot {
  constructor(model, ghost) {
    this.model = model; this.root = new T.Group(); this.rotors = [];
    const cache = new Map(), off = { polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 6 };
    const solid = (link, v) => {
      const k = `${v.color || ''}|${link.material}|${v.map || ''}|${v.emissiveMap || ''}`;
      return cache.has(k) ? cache.get(k) : cache.set(k, paint(v.color, link.material, model.maps?.[v.map], model.maps?.[v.emissiveMap])).get(k);
    };
    const tint = ghost && new T.MeshStandardMaterial({ color: 0x74b3ff, roughness: 0.55, metalness: 0, transparent: true, opacity: 0.42, depthWrite: false, emissive: 0x2a6fd0, emissiveIntensity: 0.25, ...off });
    const depthOnly = ghost && new T.MeshBasicMaterial({ colorWrite: false, depthWrite: true, ...off });
    this.materials = ghost ? [tint, depthOnly] : cache;
    const addLink = (parent, name) => {
      const link = model.linksMap.get(name);
      for (const v of link.visuals) {
        const geom = model.geometries[v.mesh], place = (m) => (m.position.set(...v.xyz), m.quaternion.copy(quat(v.quat)), parent.add(m), m);
        if (ghost) (place(new T.Mesh(geom, depthOnly)).renderOrder = 1, place(new T.Mesh(geom, tint)).renderOrder = 2);
        else { const m = place(new T.Mesh(geom, solid(link, v))); m.castShadow = true; m.receiveShadow = false; }
      }
      for (const j of model.children.get(name) || []) {
        const frame = new T.Group(), rotor = new T.Group();
        frame.position.set(...j.xyz); frame.quaternion.copy(quat(j.quat)); frame.add(rotor); parent.add(frame);
        this.rotors.push({ rotor, axis: new T.Vector3(...j.axis), index: j.index }); addLink(rotor, j.child);
      }
    };
    addLink(this.root, model.root);
  }
  set(pose) {
    this.root.position.set(...pose.position); this.root.quaternion.copy(quat(pose.quaternion));
    for (const r of this.rotors) r.rotor.quaternion.setFromAxisAngle(r.axis, r.index < 0 ? 0 : pose.joints[r.index]);
  }
  dispose() { for (const m of this.materials.values()) m.dispose(); }
}

const motionBounds = (model, ...tracks) => multiMotionBounds([{ model, offset: [0, 0, 0], tracks }]);
function multiMotionBounds(items) {
  const box = new T.Box3(), shift = new T.Vector3(), tmp = new T.Box3();
  for (const { model, offset = [0, 0, 0], tracks } of items) {
    const probe = new Robot(model, false), meshes = [], sub = new T.Box3();
    probe.root.traverse((o) => { if (o.isMesh && o.geometry?.boundingBox) meshes.push(o); });
    for (const track of tracks) {
      const fps = track.fps || FPS, step = Math.max(1, Math.floor(track.frames / 16));
      for (let i = 0; i < track.frames; i += step) {
        probe.set(sample(track, i / fps)); probe.root.updateMatrixWorld(true);
        for (const m of meshes) sub.union(tmp.copy(m.geometry.boundingBox).applyMatrix4(m.matrixWorld));
      }
    }
    box.union(sub.translate(shift.set(...offset))); probe.dispose();
  }
  return box;
}

class Viewer {
  constructor(canvas, { orbit = true, fov = 30, az = -1.2, el = 0.2 } = {}) {
    this.canvas = canvas; this.renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'default' });
    this.renderer.setClearColor(0x000000, 0);
    Object.assign(this.renderer, { outputColorSpace: T.SRGBColorSpace, toneMapping: T.ACESFilmicToneMapping, toneMappingExposure: 1.04 });
    Object.assign(this.renderer.shadowMap, { enabled: true, type: T.PCFSoftShadowMap });
    this.scene = new T.Scene(); this.camera = new T.PerspectiveCamera(fov, 1, 0.05, 100); this.camera.up.set(0, 0, 1);
    Object.assign(this, { homeAz: az, az, homeEl: el, el, zoom: 1, target: new T.Vector3(0, 0, 0.3), homeTarget: new T.Vector3(0, 0, 0.3), halfH: 0.45, halfW: 0.45, floorZ: 0, shadowSpan: 2.2, actors: [], movingProps: [], tether: null });
    this.scene.environment = studioEnvironment(this.renderer);
    this.hemi = new T.HemisphereLight(0xffffff, 0x8690a0, 0.55); this.hemi.position.set(0, 0, 1);
    this.key = new T.DirectionalLight(0xffffff, 1.9); this.key.castShadow = true; this.key.shadow.mapSize.set(1024, 1024);
    Object.assign(this.key.shadow, { bias: -0.0003, normalBias: 0.006, radius: 3 });
    Object.assign(this.key.shadow.camera, { left: -2.2, right: 2.2, top: 2.2, bottom: -2.2, near: 0.1, far: 14 });
    this.fill = new T.DirectionalLight(0xdce8ff, 0.35); this.rim = new T.DirectionalLight(0xf2f6ff, 0.7);
    this.scene.add(this.hemi, this.key, this.key.target, this.fill, this.fill.target, this.rim, this.rim.target);
    this.floor = new T.Mesh(new T.PlaneGeometry(60, 60), new T.ShadowMaterial({ opacity: 0.15 })); this.floor.receiveShadow = true;
    this.grid = new T.Mesh(new T.PlaneGeometry(40, 40), new T.ShaderMaterial({
      transparent: true, depthWrite: false,
      uniforms: { color: { value: new T.Color() }, opacity: { value: 0.1 }, radius: { value: 3 }, center: { value: new T.Vector2() } },
      vertexShader: 'varying vec2 vW;void main(){vec4 w=modelMatrix*vec4(position,1.0);vW=w.xy;gl_Position=projectionMatrix*viewMatrix*w;}',
      fragmentShader: 'uniform vec3 color;uniform float opacity;uniform float radius;uniform vec2 center;varying vec2 vW;void main(){vec2 c=vW/0.25;vec2 g=abs(fract(c-0.5)-0.5)/fwidth(c);float line=1.0-min(min(g.x,g.y),1.0);float fade=1.0-smoothstep(0.3*radius,radius,length(vW-center));gl_FragColor=vec4(color,line*opacity*fade);}',
    }));
    this.grid.position.z = 0.0005; this.trails = new T.Group(); this.props = new T.Group();
    this.scene.add(this.floor, this.grid, this.trails, this.props);
    this.theme(document.documentElement.dataset.theme === 'dark'); if (orbit) this.attachOrbit();
  }
  theme(dark) {
    this.dark = dark; this.grid.material.uniforms.color.value.set(dark ? 0xffffff : 0x1d2430);
    this.grid.material.uniforms.opacity.value = dark ? 0.11 : 0.12; this.floor.material.opacity = dark ? 0.40 : 0.15;
    this.hemi.intensity = dark ? 0.45 : 0.55; this.dirty = true;
  }
  setActors(specs) {
    if (this.actors.length === specs.length && this.actors.every((a, i) => a.model === specs[i].model))
      return specs.forEach((s, i) => this.actors[i].group.position.set(...(s.offset || [0, 0, 0])));
    for (const a of this.actors) (this.scene.remove(a.group), a.solid.dispose(), a.ghost?.dispose());
    this.actors = specs.map((s) => {
      s.model.onTexture = () => (this.dirty = true);
      const group = new T.Group(), solid = new Robot(s.model, false);
      group.position.set(...(s.offset || [0, 0, 0])); group.add(solid.root); this.scene.add(group);
      return { group, model: s.model, solid, ghost: null };
    });
    this.dirty = true;
  }
  setActorPoses(list) {
    list.forEach((p, i) => {
      const a = this.actors[i]; if (!a) return;
      if (p.solid) a.solid.set(p.solid); a.solid.root.visible = !!p.solid;
      if (p.ghost && !a.ghost) (a.ghost = new Robot(a.model, true), a.group.add(a.ghost.root));
      if (a.ghost) { a.ghost.root.visible = !!p.ghost; if (p.ghost) a.ghost.set(p.ghost); }
    });
    this.dirty = true;
  }
  setModel(model) { this.setActors([{ model, offset: [0, 0, 0] }]); }
  setPoses(solid, ghost = null) { this.setActorPoses([{ solid, ghost }]); }
  setTrails(trails = []) {
    this._disposeGroup(this.trails);
    for (const t of trails) {
      if (t.points.length < 2) continue;
      const g = new T.BufferGeometry().setFromPoints(t.points.map((p) => new T.Vector3(...p)));
      const m = t.ghost ? new T.LineDashedMaterial({ color: 0x3d9bff, dashSize: 0.03, gapSize: 0.025, transparent: true, opacity: 0.75 })
        : new T.LineBasicMaterial({ color: this.dark ? 0x9cc4ff : 0x2c64a8, transparent: true, opacity: 0.6 });
      const line = new T.Line(g, m); if (t.ghost) line.computeLineDistances(); this.trails.add(line);
    }
    this.dirty = true;
  }
  _buildPropGroup(geoms = []) {
    const group = new T.Group(), mc = new Map();
    const gm = (h, op, met, rgh) => { const k = `${h}|${op}|${met}|${rgh}`; return mc.has(k) ? mc.get(k) : mc.set(k, new T.MeshStandardMaterial({ color: new T.Color(h || '#64748b'), roughness: rgh, metalness: met, transparent: op < 0.99, opacity: op, envMapIntensity: 0.85 })).get(k); };
    for (const g of geoms) {
      const s = g.s || [0.1, 0.1, 0.1];
      const geom = g.t === 'box' ? new T.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]) : g.t === 'cyl' ? new T.CylinderGeometry(s[0], s[0], 2 * s[1], 24).rotateX(Math.PI / 2)
        : g.t === 'cap' ? new T.CapsuleGeometry(s[0], 2 * s[1], 8, 20).rotateX(Math.PI / 2) : g.t === 'sph' ? new T.SphereGeometry(s[0], 20, 14) : null;
      if (!geom) continue;
      const op = g.a ?? 1, mesh = new T.Mesh(geom, gm(g.c, op, g.m ?? 0.12, g.r ?? 0.48));
      mesh.position.set(...g.p); mesh.quaternion.copy(quat(g.q));
      mesh.castShadow = op > 0.7 && !(g.t === 'box' && s[2] < 0.015); mesh.receiveShadow = true; group.add(mesh);
    }
    return group;
  }
  _disposeGroup(group) {
    const mats = new Set();
    for (const ch of [...group.children]) (group.remove(ch), ch.geometry?.dispose(), ch.material && mats.add(ch.material));
    for (const m of mats) m.dispose();
  }
  setProps(geoms = [], { floorZ = 0, shadowSpan = 2.2 } = {}) {
    this._disposeGroup(this.props); const built = this._buildPropGroup(geoms);
    while (built.children.length) this.props.add(built.children[0]);
    this.floorZ = floorZ; this.shadowSpan = Math.max(2.2, shadowSpan);
    Object.assign(this.key.shadow.camera, { left: -this.shadowSpan, right: this.shadowSpan, top: this.shadowSpan, bottom: -this.shadowSpan, near: 0.1, far: Math.max(18, this.shadowSpan * 5) });
    this.key.shadow.camera.updateProjectionMatrix(); this.dirty = true;
  }
  setMovingProps(specs = []) {
    for (const g of this.movingProps) (this._disposeGroup(g), this.scene.remove(g));
    this.movingProps = specs.map((sp) => { const g = this._buildPropGroup(sp.geoms || []); this.scene.add(g); return g; }); this.dirty = true;
  }
  setMovingPropPoses(poses = []) { poses.forEach((p, i) => { const g = this.movingProps[i]; if (g && p) (g.position.set(...p.position), g.quaternion.copy(quat(p.quaternion))); }); this.dirty = true; }
  setTether(pA, pB, { radius = 0.011, color = 0x94a3b8 } = {}) {
    if (!pA || !pB) { if (this.tether) this.tether.visible = false; return void (this.dirty = true); }
    if (!this.tether) this.scene.add(this.tether = new T.Mesh(new T.CylinderGeometry(1, 1, 1, 12), new T.MeshStandardMaterial({ color, emissive: 0xe2e8f0, emissiveIntensity: 0.22, roughness: 0.35, metalness: 0.25 })));
    const a = new T.Vector3(...pA), b = new T.Vector3(...pB), diff = new T.Vector3().subVectors(b, a), len = diff.length();
    if (this.tether.visible = len >= 1e-4) {
      this.tether.position.addVectors(a, b).multiplyScalar(0.5); this.tether.scale.set(radius, len, radius);
      this.tether.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), diff.divideScalar(len));
    }
    this.dirty = true;
  }
  frame(box, fill = 1) {
    box.getCenter(this.target); this.homeTarget.copy(this.target);
    const { x: hx, y: hy, z: hz } = box.getSize(new T.Vector3()).multiplyScalar(0.5);
    const sa = Math.sin(this.az), ca = Math.cos(this.az), se = Math.sin(this.el), ce = Math.cos(this.el);
    this.halfW = (Math.abs(-sa) * hx + Math.abs(ca) * hy) / fill;
    this.halfH = (Math.abs(-ca * se) * hx + Math.abs(-sa * se) * hy + Math.abs(ce) * hz) / fill; this.dirty = true;
  }
  _dist() {
    const tanHalf = Math.tan((this.camera.fov * Math.PI) / 360);
    return Math.max(0.25, Math.max(this.halfH, this.halfW / Math.max(0.45, this.camera.aspect)) / tanHalf) * this.zoom;
  }
  reset() {
    this.az = this.homeAz; this.el = this.homeEl; this.zoom = 1;
    this.target.copy(this.homeTarget); this.dirty = true;
  }
  attachOrbit() {
    const c = this.canvas, ptrs = new Map();
    let drag = null, pinch = null, wasPinch = false;
    const pairDist = () => {
      const [a, b] = ptrs.values();
      return Math.hypot(a.x - b.x, a.y - b.y);
    };
    const startDrag = (mode, x, y, moved = false) => {
      drag = { mode, x, y, az: this.az, el: this.el, target: this.target.clone(), moved };
      c.classList.toggle('is-panning', mode === 'pan');
    };
    c.addEventListener('contextmenu', (e) => e.preventDefault());
    c.addEventListener('dblclick', () => { this.reset(); this.onOrbit?.(); });
    c.addEventListener('wheel', (e) => {
      e.preventDefault();
      const dy = Math.max(-140, Math.min(140, e.deltaY * (e.deltaMode === 1 ? 16 : 1)));
      this.zoom = Math.max(0.22, Math.min(4.5, this.zoom * Math.exp(dy * 0.0014)));
      this.dirty = true; this.onOrbit?.();
    }, { passive: false });
    c.addEventListener('pointerdown', (e) => {
      const mode = (e.button === 2 || e.button === 1 || (e.button === 0 && e.shiftKey)) ? 'pan' : e.button === 0 ? 'orbit' : null;
      if (!mode) return;
      if (mode === 'pan') e.preventDefault();
      ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
      c.setPointerCapture(e.pointerId);
      if (ptrs.size === 1) {
        pinch = null; wasPinch = false;
        startDrag(mode, e.clientX, e.clientY, false);
      } else if (ptrs.size === 2) {
        drag = null; wasPinch = true; c.classList.remove('is-panning');
        pinch = { dist: Math.max(1, pairDist()), zoom: this.zoom };
      }
    });
    const endPtr = (e, allowPick) => {
      if (!ptrs.has(e.pointerId)) return;
      if (allowPick && ptrs.size === 1 && drag && drag.mode === 'orbit' && !drag.moved && !wasPinch && this.onPick) {
        const hit = this.pick(e); if (hit) this.onPick(hit);
      }
      ptrs.delete(e.pointerId);
      if (ptrs.size >= 2) {
        drag = null;
        pinch = { dist: Math.max(1, pairDist()), zoom: this.zoom };
      } else if (ptrs.size === 1) {
        pinch = null;
        const [rem] = ptrs.values();
        startDrag('orbit', rem.x, rem.y, true);
      } else {
        pinch = null; drag = null; wasPinch = false;
        c.classList.remove('is-panning');
      }
    };
    c.addEventListener('pointerup', (e) => endPtr(e, true));
    c.addEventListener('pointercancel', (e) => endPtr(e, false));
    c.addEventListener('lostpointercapture', (e) => endPtr(e, false));
    c.addEventListener('pointermove', (e) => {
      if (!ptrs.has(e.pointerId)) return;
      ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (ptrs.size >= 2 && pinch) {
        const d = pairDist();
        if (d > 4) {
          this.zoom = Math.max(0.22, Math.min(4.5, pinch.zoom * (pinch.dist / d)));
          this.dirty = true; this.onOrbit?.();
        }
        return;
      }
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
      if (drag.mode === 'pan') {
        const dist = this._dist(), tanHalf = Math.tan((this.camera.fov * Math.PI) / 360);
        const scale = (2 * dist * tanHalf) / Math.max(1, c.clientHeight);
        const sa = Math.sin(this.az), ca = Math.cos(this.az), se = Math.sin(this.el), ce = Math.cos(this.el);
        // Right vector in world z-up: (-sin(az), cos(az), 0); camera up: (-sin(el)*cos(az), -sin(el)*sin(az), cos(el))
        this.target.set(
          drag.target.x - (-sa * dx + (-se * ca) * (-dy)) * scale,
          drag.target.y - (ca * dx + (-se * sa) * (-dy)) * scale,
          drag.target.z - (ce * (-dy)) * scale,
        );
      } else {
        this.az = drag.az - dx * 0.008;
        this.el = Math.max(-0.08, Math.min(1.42, drag.el + dy * 0.006));
      }
      this.dirty = true; this.onOrbit?.();
    });
  }
  pick(e) {
    const solid = this.actors[0]?.solid; if (!solid?.root.visible) return null;
    const r = this.canvas.getBoundingClientRect(), ray = new T.Raycaster();
    ray.setFromCamera(new T.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), this.camera);
    const hit = ray.intersectObject(solid.root, true)[0]; if (!hit) return null;
    const d = ray.ray.direction, n = Math.hypot(d.x, d.y) || 1;
    return { point: [hit.point.x, hit.point.y, hit.point.z], direction: [d.x / n, d.y / n, 0] };
  }
  resize() {
    const w = Math.max(1, this.canvas.clientWidth), h = Math.max(1, this.canvas.clientHeight);
    if (w !== this.w || h !== this.h) { this.w = w; this.h = h; this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5)); this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.dirty = true; }
  }
  render() {
    this.resize();
    const dist = this._dist(), ce = Math.cos(this.el), t = this.target;
    this.camera.position.set(t.x + dist * ce * Math.cos(this.az), t.y + dist * ce * Math.sin(this.az), t.z + dist * Math.sin(this.el));
    this.camera.lookAt(t); this.camera.updateProjectionMatrix();
    const s = Math.max(1, this.shadowSpan / 2.2);
    for (const [light, dx, dy, dz] of [[this.key, 1.8, -2.6, 4.4], [this.fill, -3.0, -1.5, 1.6], [this.rim, -1.8, 3.0, 2.5]]) { light.position.set(t.x + dx * s, t.y + dy * s, t.z + dz * s); light.target.position.copy(t); }
    this.grid.material.uniforms.center.value.set(t.x, t.y); this.grid.material.uniforms.radius.value = Math.max(1.4, dist * 0.92);
    this.grid.position.z = this.floorZ + 0.0005; this.floor.position.set(t.x, t.y, this.floorZ);
    this.camera.updateMatrixWorld(); this.renderer.render(this.scene, this.camera); this.dirty = false;
  }
}

const makeBox = (min3, max3) => new T.Box3(new T.Vector3(...min3), new T.Vector3(...max3));
return { decodeBytes, prepareModel, Viewer, sample, poseOf, motionBounds, multiMotionBounds, makeBox, FPS };
})();
