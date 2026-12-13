# `anyto.unified` & 3D Apparatus API Reference

Complete reference for authoring brand-new whole-body trajectories in AnyMotion.

---

## 1. Declarative IR (`anyto.unified`)

### `MotionSpec`
```python
MotionSpec(
    name='my_motion',
    bodies=(body,),                 # tuple[BodySpec, ...]
    phases=tuple(phases),           # tuple[PhaseSpec, ...]
    cost=DimensionlessCostCfg(),    # universal Froude-nondimensionalized cost
    spin_goals=(),                  # optional tuple[SpinGoal, ...]
    periodic_goals=(),              # optional tuple[PeriodicGoal, ...]
)
```

### `BodySpec`
```python
BodySpec(
    name='robot',                   # body key referenced by contacts, clearances, goals
    robot=r,                        # anyto.Robot or anytask.robots.ApparatusRobot
    q_nom=q_start.copy(),           # nominal configuration (nq,)
    h_ref=None,                     # Froude length scale; defaults to max(q_nom[2], 0.12)
    sv=5.0, sa=50.0, sl=100.0,      # velocity / acceleration / force decision scaling
    compact_fn=None,                # optional custom compactness fn(q_j) for aerial tuck
    pos_bounds=None,                # optional ((xlo,ylo,zlo),(xhi,yhi,zhi))
    use_symmetry_cost=True,
    use_non_pitch_cost=True,
    mirror_subspace=False,          # exact sagittal mirror reduction (requires symmetric q_nom & task)
    planar_lat_weight=0.0,          # optional lateral/yaw regularization for planar aerial bodies
)
```

### `PhaseSpec`
```python
PhaseSpec(
    name='push',
    n=12,                           # collocation intervals (n + 1 knots, n midpoints)
    T=(0.20, 0.55),                 # (T_min, T_max) phase duration bounds [s]
    contacts=(...),                 # empty tuple () => airborne flight phase
    clearances=(...),
    goals=(...),
    q_nom_override={'robot': q_ref},     # per-phase nominal posture: array or (q0, q1) interpolated pair
    tuck_bodies={'robot': 1.0},          # aerial compactness bell (float amp or callable(s)->bell)
    sym_scale={'robot': 1.0},            # per-phase scale on symmetry cost
    np_scale={'robot': 1.0},             # per-phase scale on non-pitch cost
    swim_scale={'robot': 1.0},           # anti-limb-swimming (defaults 1.0 in flight, 0.0 in stance)
    posture_scale={'robot': 1.0},        # per-phase scale on nominal posture cost
    grid_weights=None,                   # optional length-n step weights (auto-normalized)
    int_nodes=None,                      # None inherits (1/6,2/6,4/6,5/6); () disables interior nodes
    inactive_bodies=(),                  # bodies absent in this phase
    metadata={'mode': 'push'},           # copied to unpacked phase dict['mode']
)
```

Impact impulses (`M * dv = J^T * P_imp`) are inserted **automatically** whenever a body transitions from airborne (`contacts=()` for that body) in phase `ip - 1` to in-contact in phase `ip`. Override per contact with `impact=True/False`.

---

## 2. The 5 `ContactSpec` Kinds

| `kind` | Physical contact | Required / key fields |
|---|---|---|
| `'ee'` | Flat ground (`z = 0`) using `robot.ee` indices (point, flat sole, line sole, rolling wheel with hub-radius moment) | `ee_indices=(0, 1, ...)`, `pt_only=()`, `friction=r.mu`, `z_st_box=3e-3`, optional `roll_box` (in-place wheel hub excursion cap `× h_ref` + scoped `w_hub_hold`/`w_pad_wz` braking) |
| `'surface'` | 3D horizontal, vertical, or tilted plane, or arbitrary curved manifold | `frame_ids=(...)`, `vel_frame_ids=(...)` (6-DoF if set, else 3-DoF on `frame_ids`), `z_plane=0.0` or `plane_point` + `plane_normal`, `pos_tol=2e-3`, `friction=0.85`, optional `disk=(cx,cy,r)`, `extra_disk_frame_ids`, `box_xy=((x0,x1),(y0,y1))`, `box_xyz`, `pin_xy`, `pin_xyz`, `pin_tol=3e-3`, `pos_at_start_only=False`, `ori_fn`/`ori_min`, custom `surface_pos_fn`/`surface_vel_fn`/`surface_cone_fn`/`wrench_fn` |
| `'bar_grip'` | Hands gripping a horizontal cylindrical bar along Y | `frame_ids=(lh, rh)`, `bar_center=(x, 0, z)`, `y_bounds=((yL0,yL1),(yR0,yR1))`, `grip_max_n=1050.0`, `friction=0.90`, `pos_tol=2e-3`, `ori_fn`, `ori_min=0.88` |
| `'tether'` | Unilateral tension-only cable/rope from a fixed world anchor | `frame_ids=(...)`, `anchor_world=(ax, ay, az)`, `cable_length=L`, `cable_tol=5e-3`, `tension_min_n=0.0`, `tension_max_n=2500.0` |
| `'coupled'` | Newton's-third-law bilateral contact (`-f` on `body`, `+f` on `body_b`) | `body='g1'`, `body_b='beni'`, `frame_ids=(...)`, `frame_ids_b=(...)`, optional `cone_fn(q_b, f)`, `pos_err_fn`, `vel_err_fn`, `coupled_ori_fn`, `coupled_ori_bounds`, `wrench_fn`/`wrench_fn_b` |

---

## 3. `ClearanceSpec` & 3D SDF Primitives

```python
ClearanceSpec(
    bodies=('robot',),  # tuple of body names matching fn(*qs) arguments
    fn=clear_fn,        # CasADi Function or callable -> SX vector constrained >= lb
    lb=0.01,            # minimum signed distance [m]
    at='both',          # 'nodes' | 'mid' | 'both' | 'interior' | 'all'
    knot_slice=None,    # optional slice into knots or intervals
    skip_first=True,
    skip_start_fixed=True,
)
```

Co-located smooth conservative SDF + MuJoCo XML primitives (`anytask.apparatus.primitives`):
- `Plane(name='floor', z=0.0)`
- `Box(name, center=(x,y,z), half_size=(hx,hy,hz), material=..., friction=0.85, collide=True)`
- `Cylinder(name, center_xy=(x,y), z_lo=..., z_hi=..., radius=..., ...)`
- `Capsule(name, a=(x0,y0,z0), b=(x1,y1,z1), radius=..., ...)`
- `Scene(primitives)`:
  - `scene.sx_min_clearance(p, sphere_radius=0.0, exclude=(), beta=KS_BETA)` -> conservative smooth min SDF for CasADi
  - `scene.np_min_clearance(p, sphere_radius=0.0, exclude=())` -> exact NumPy clearance for IK / audits
  - `scene.emit_xml(worldbody_or_body)` -> emits matching `<geom>` elements into MuJoCo XML

Lower-level SDF kernels in `anyto`: `sx_box_dist`, `sx_capsule_dist`, `sx_cylinder_dist`, `sx_ks_min`, `np_box_dist`, `np_capsule_dist`, `np_cylinder_dist`.

---

## 4. Declarative Goal Primitives

`at` accepts `'start'`, `'end'`, `'mid'`, `'all'`, an integer knot index (negative allowed), or a `slice`.

| Class | Constraint / Cost |
|---|---|
| `StateFix(body, q=None, v=None, at='start')` | Fix full `q` and/or `v` at knot(s) |
| `BoxGoal(body, idx, lo, hi, at='end', is_vel=False)` | Box bounds on `q[idx]` (or `v[idx]` if `is_vel=True`); `idx` is int or tuple of ints |
| `OrientFix(body, q_ref, at='end')` | Exact sign-invariant SO(3) orientation `quat_err(q_ref, q[3:7]) == 0` |
| `QuatCone(body, q_ref, min_dot, at='end', sign_invariant=False)` | Orientation cone around `q_ref` (`xyzw`) |
| `RotEntry(body, row, col, lo=-INF, hi=INF, at='end')` | Bound base rotation matrix entry `R[row, col]` (e.g. `R[2,2] <= -0.6` for inverted apex) |
| `JointBox(body, q_ref_j, tol, at='end')` | Finite joint box `|q_j - q_ref_j| <= tol` |
| `PostureHint(body, q_ref_j, knot_slice, weight=None)` | DoF-normalized (`÷ max(n_fin, 1)`) soft posture guidance over a knot slice (`weight=None` uses `cost.w_hint=0.20`) |
| `RefTrackGoal(body, Q_ref, w_pos=10, w_ori=5, w_joint=2, knot_slice=None, pos_axes=(0,1,2))` | Dimensionless reference tracking over `Q_ref` of shape `(nq, n+1)` with selective `pos_axes` |
| `FrameGoal(body, frame_id, idx, lo, hi, at='end')` | 3D frame position `oMf_p[frame_id][idx] in [lo, hi]` |
| `FrameDiffGoal(body, frame_a, frame_b, idx, lo, hi, at='end')` | Relative position `p[frame_a] - p[frame_b]` (`frame_b=None` means root `q[:3]`) |
| `MidpointGoal(body, frame_a, frame_b, idx, lo, hi, at='end')` | Midpoint `0.5 * (p[frame_a] + p[frame_b])[idx] in [lo, hi]` |
| `BodyVelGoal(body, idx, lo, hi, at='end')` | Body-frame linear velocity `(R^T v[:3])[idx] in [lo, hi]` |
| `SpinGoal(body, axis, theta, anti_windup=0.65, td_tol=0.60, tol=0.0, pure_axis=False, axis_body=None, pre_tol=None)` | Global monotone accumulated spin angle with optional pure-axis damping & body-axis alignment (pass in `MotionSpec.spin_goals`) |
| `PeriodicGoal(body, shift_xyz=(0,0,0), match_acc=True, match_forces=True, ignore_continuous=True)` | Exact C1-periodic boundary between first and last phase (pass in `MotionSpec.periodic_goals`) |

---

## 5. Pattern A: Flat-Ground Custom Motion (`ContactSpec(kind='ee')`)

Example: wheeled quadruped `l2w` jumping forward 0.80 m cleanly from scratch (`mirror_subspace=True`, ~7 s solve):

```python
from pathlib import Path
import json
import numpy as np

from anyto import (
    G, Robot, align_quat_hemi, audit_mujoco_penetration, dense_check,
    export_to_packet, fd_vel_acc, interp_q, jit_batch, sample_multiphase_250hz,
)
from anyto.unified import (
    BodySpec, BoxGoal, ClearanceSpec, ContactSpec, DimensionlessCostCfg,
    JointBox, MotionSpec, OrientFix, PhaseSpec, StateFix,
    compile_motion, preflight_check, solve_motion,
)

r = Robot('assets/l2w/robot.json', asset_root=Path('.'), symmetrize=True)
r_sym = r.symbolic()
q_start = r.stance_q('Q'); q_start[1] = 0.0
q_end = q_start.copy(); q_end[0] = 0.80

all_ee = tuple(range(len(r.ee)))
clrs = tuple(
    [ClearanceSpec(('robot',), r_sym['clear'], r.clear_min, at='nodes')]
    + ([ClearanceSpec(('robot',), r_sym['selfcol'], 0.0, at='both')] if r_sym['selfcol'] is not None else [])
)

spec = MotionSpec(
    name='l2w_forward_jump',
    bodies=(BodySpec('robot', r, q_start.copy(), mirror_subspace=True),),
    phases=(
        PhaseSpec('push', 10, (0.20, 0.50),
                  contacts=(ContactSpec('ground_ee', 'robot', 'ee', ee_indices=all_ee, friction=r.mu),),
                  clearances=clrs, goals=(StateFix('robot', q=q_start, v=np.zeros(r.nv), at='start'),),
                  metadata={'mode': 'push'}),
        PhaseSpec('flight', 14, (0.28, 0.65), contacts=(), clearances=clrs,
                  goals=(BoxGoal('robot', 2, float(q_start[2]) + 0.25, 1.50, at='mid'),),
                  metadata={'mode': 'flight'}),
        PhaseSpec('land', 12, (0.35, 0.90),
                  contacts=(ContactSpec('ground_ee', 'robot', 'ee', ee_indices=all_ee, friction=r.mu),),
                  clearances=clrs,
                  goals=(BoxGoal('robot', 0, q_end[0] - 0.05, q_end[0] + 0.05, at='end'),
                         BoxGoal('robot', 2, float(q_end[2]), float(q_end[2]), at='end'),
                         OrientFix('robot', q_end[3:7], at='end'),
                         JointBox('robot', q_end[r.iq], tol=0.0, at='end'),
                         StateFix('robot', v=np.zeros(r.nv), at='end')),
                  metadata={'mode': 'land'}),
    ),
    cost=DimensionlessCostCfg(),
)
compiled = compile_motion(spec)

mg = r.mass * G
f_stat = np.tile([0.0, 0.0, mg / r.npts], r.npts)[:, None]
t0 = np.linspace(0.0, 0.35, 11); Q0 = np.tile(q_start[:, None], (1, 11)); V0, A0 = fd_vel_acc(r.tree, Q0, t0, v0=0.0)
T1 = 0.45; t1 = np.linspace(0.0, T1, 15)
Q1 = np.column_stack([interp_q(r.tree, q_start, q_end, s) for s in t1 / T1]); Q1[2] += 0.5 * G * t1 * (T1 - t1)
for k in range(1, 15): Q1[3:7, k] = align_quat_hemi(Q1[3:7, k], Q1[3:7, k - 1])
V1, A1 = fd_vel_acc(r.tree, Q1, t1)
t2 = np.linspace(0.0, 0.55, 13); Q2 = np.tile(q_end[:, None], (1, 13)); V2, A2 = fd_vel_acc(r.tree, Q2, t2, v1=0.0)
p_imp = np.tile([0.0, 0.0, mg * T1 / 2.0 / r.npts], r.npts)
guess = [
    dict(T=0.35, bodies={'robot': dict(Q=Q0, V=V0, A=A0)}, contacts={'ground_ee': dict(F=np.repeat(f_stat, 11, axis=1))}),
    dict(T=T1,   bodies={'robot': dict(Q=Q1, V=V1, A=A1)}, contacts={}),
    dict(T=0.55, bodies={'robot': dict(Q=Q2, V=V2, A=A2)}, contacts={'ground_ee': dict(F=np.repeat(f_stat, 13, axis=1), P_imp=p_imp)}),
]

preflight_check(compiled, guess)
sol, meta = solve_motion(compiled, guess, max_iter=2000)

sol_std = [
    dict(name=s['name'], mode=s['mode'], T=s['T'], **s['bodies']['robot'],
         L=s['contacts']['ground_ee']['F'] if 'ground_ee' in s['contacts'] else np.zeros((0, s['bodies']['robot']['Q'].shape[1])),
         Lm=s['contacts']['ground_ee']['Fm'] if 'ground_ee' in s['contacts'] else np.zeros((0, s['bodies']['robot']['Am'].shape[1])),
         P_imp=s['contacts']['ground_ee']['P_imp'] if 'ground_ee' in s['contacts'] else None)
    for s in sol
]
traj = sample_multiphase_250hz(
    r, sol_std, force_channels={'contact_force': 3 * r.npts},
    assign_force_fn=lambda o, gi, m, v: o['contact_force'].__setitem__(gi, v) if m != 'flight' else None,
)
tau_ff = jit_batch(r_sym['inv_dyn'])(traj['Q'], traj['V'], traj['A'], traj['contact_force'])[:, r.iv]
dense = export_to_packet(r, traj['t'], traj['Q'], traj['V'], traj['A'], tau_ff, traj['phase_idx'],
                         extra={'contact_force': traj['contact_force']})
audit = dense_check(r, dense)
pen = audit_mujoco_penetration(r, traj['Q'], stride=4)

out = Path('outputs/l2w_forward_jump'); out.mkdir(parents=True, exist_ok=True)
np.savez(out / 'dense.npz', **dense)
np.savez(out / 'packet.npz', **export_to_packet(r, traj['t'], traj['Q'], traj['V'], traj['A'], tau_ff, traj['phase_idx'], fps=50.0))
(out / 'receipt.json').write_text(json.dumps(dict(solver=meta, audit=audit, pen=pen), indent=2) + '\n')
```

---

## 6. Pattern B: Custom 3D Arena & Studio Rendering (`ContactSpec(kind='surface')`)

For a new 3D terrain/obstacle motion (e.g., `g1` jumping onto a raised box or vaulting a hurdle):

1. **Define a paired `Scene`** with `Plane('floor')` + `Box` / `Cylinder` / `Capsule` from `anytask.apparatus.primitives`.
2. **Build symbolic clearances** from `ApparatusRobot.symbolic_base()`:
   ```python
   q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, base = r.symbolic_base()
   bh = r.hand_body_spheres()
   clear_air = r.clear_fn('clear_air', q, oMf_p, bh + list(r.foot_spheres), scene.sx_min_clearance)
   clear_stance = r.clear_fn('clear_st', q, oMf_p, bh, scene.sx_min_clearance)  # exclude active contact feet
   ```
3. **Attach `ContactSpec(kind='surface')`** using `frame_ids=tuple(r.foot_frames[nm] for nm in FOOT_PTS)`, `vel_frame_ids=(lf_id, rf_id)`, `z_plane=<ledge_z>` (or `plane_point` + `plane_normal` for tilted/vertical walls), `box_xy=((xmin, xmax), (ymin, ymax))`, `pos_at_start_only=True`.
4. **Emit matching MuJoCo scene XML & render studio media:**
   ```python
   import os, xml.etree.ElementTree as ET
   os.environ.setdefault('MUJOCO_GL', 'egl')
   from anyto.viz import finalize_studio_scene, init_studio_scene, render_studio_media, xml_camera, xml_lights

   root, asset, wb = init_studio_scene(r.mjcf_path, out / 'scene.xml', add_floor=True, friction=0.85)
   comp = root.find('compiler')
   if comp is not None and comp.get('texturedir'):
       comp.set('texturedir', str((Path(r.mjcf_path).resolve().parent / comp.get('texturedir')).resolve()))
   obs_body = ET.SubElement(wb, 'body', {'name': 'arena_obstacles', 'pos': '0 0 0'})
   scene.emit_xml(obs_body)
   xml_lights(wb, [('-3 -5 6', '0.4 0.6 -0.8', '0.8 0.8 0.8', True, {'directional': 'true'})])
   xml_camera(wb, 'iso', '-2.5 -4.2 1.8', '0.86 -0.51 0.00 0.08 0.14 0.987', 46)
   scene_xml = finalize_studio_scene(root, out / 'scene.xml')
   media = render_studio_media(r, traj, scene_xml, out, 'my_motion', {'iso': 'iso'},
                               poster_idx=len(traj['t']) // 2,
                               strip_idxs=np.linspace(0, len(traj['t']) - 1, 12).round().astype(int).tolist())
   ```
5. **Audit at 250 Hz** using `audit_single_body_250hz` from `anytask.apparatus.builder` (computes batched RNEA `tau_ff`, base residual, actuator ratios, PMSM envelope, friction-cone violations, SDF clearances, and full MuJoCo collision-geom penetration scan).
