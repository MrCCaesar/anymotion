---
name: anymotion
description: >-
  Synthesize, audit, export, and render brand-new whole-body robot trajectories
  in AnyMotion from scratch using the declarative `anyto.unified` compiler
  (`MotionSpec`), smooth 3D SDF apparatus primitives, and MuJoCo verification.
  Use this skill whenever the user asks to create a new robot motion, stunt,
  parkour maneuver, apparatus skill, obstacle jump, periodic gait, or coupled
  multi-body trajectory not already present in the repository.
---

# AnyMotion: Synthesizing New Whole-Body Trajectories

Design and solve **new** dynamically feasible $\mathbb{R}^3 \times \mathrm{SO}(3)$ trajectories from scratch using AnyMotion's unified symbolic trajectory-optimization compiler (`anyto.unified`). Always run Python via `.venv/bin/python` from the repository root and write generated artifacts under `outputs/<motion_name>/` (never `~/.cache`).

## Core Principles

1. **One compiler, universal cost:** Compile every trajectory through `anyto.unified.compile_motion(MotionSpec(...))` with the default Froude-nondimensionalized `DimensionlessCostCfg()`. Do not hand-tune cost weights before fixing geometry, contact phases, goals, or initial guesses.
2. **Zero custom constraints:** Express contacts via the 5 `ContactSpec` kinds (`ee`, `surface`, `bar_grip`, `tether`, `coupled`), obstacle/self-collision avoidance via `ClearanceSpec`, and task targets via the 14 declarative Goal primitives (`compiled.telemetry['n_custom_constraints'] == 0`).
3. **Co-located geometry:** For 3D obstacles, ledges, walls, poles, or bars, build a single `Scene([Plane, Box, Cylinder, Capsule])` (from `anytask.apparatus.primitives`) so optimization SDFs and MuJoCo audit/render XML match 1:1.
4. **State conventions:** Internal `anyto` state `q` has length `nq = 7 + nj` with base `[px, py, pz, qx, qy, qz, qw]` (**xyzw** quaternion); `v` has length `nv = 6 + nj` with `[v_world(3), omega_body(3), qd_j...]`; joint slices are `r.iq`, `r.iv`. `export_to_packet` and MuJoCo use **wxyz** quaternions (`r.q_to_mj(q)`).
5. **Package boundaries:** Never import `anyflip`, `anytask`, `torch`, or `mjlab` inside `anyto/`. Place ad-hoc scripts under `outputs/<motion_name>/` unless the user asks to register a permanent task in `anytask/tasks/` or target in `anyflip/configs/`.

---

## Workflow: Creating a Brand-New Trajectory

### 1. Load Robot & Build Keyframe Poses

Read [robots_and_examples.md](./references/robots_and_examples.md) for the 8 bundled robots (`l2`, `l2w`, `as2`, `as2w`, `beni`, `tron2_sf`, `tron2_wf`, `g1`), their stances, end-effectors, and reference task patterns.

- **Flat-ground motions** (or any robot using `assets/<robot>/robot.json`):
  ```python
  from pathlib import Path
  from anyto import Robot
  r = Robot('assets/l2w/robot.json', asset_root=Path('.'), symmetrize=True)
  q0 = r.stance_q('Q')
  ```
- **3D terrain / parkour / apparatus / hand-grip motions** (adds foot corner frames, hand collision spheres, and `robot_gym.json` limits for `g1`):
  ```python
  from anytask.robots import ApparatusRobot
  r = ApparatusRobot('g1', gym_limits=True, add_spec_frames=True, symmetrize_inertia=True)
  ```
- **Custom pose synthesis:** Use `set_joints`, `r.place_soles_on(q, xyz)`, `r.place_foot_on(q, pts, xyz)`, and `solve_pose_ik` (`anyto.ik`) to obtain collision-free, limit-safe keyframe poses (`q_start`, `q_contact`, `q_land`, `q_tuck_j`).
- **New custom MJCF robot:** Either pass a `robot.json` to `Robot(...)` or build directly with `RigidBodyTree(mjcf_path_or_xml)` (see `anyto/examples/minimal_hopper.py`).

### 2. Author the Declarative `MotionSpec`

Read [motion_spec_api.md](./references/motion_spec_api.md) for the exact signatures of `MotionSpec`, `BodySpec`, `PhaseSpec`, all 5 `ContactSpec` kinds, `ClearanceSpec`, all 14 Goal primitives, and runnable templates.

- **Contact schedule:** Split the maneuver into sequential `PhaseSpec` segments (`contacts=()` denotes flight). Impact impulses (`M dv = J^T P_imp`) are inferred automatically whenever a body transitions from flight to contact.
- **Sagittal symmetry:** Set `mirror_subspace=True` on `BodySpec` whenever the robot has `r.mirror` and the motion (`q_nom`, contacts, goals) is sagittally symmetric (`y = 0`, pitch-only rotation) for a ~1.8–2.0x variable reduction.
- **Clearances:** Always attach floor/obstacle clearance (`ClearanceSpec`) and self-collision (`r.symbolic()['selfcol']` or `r.selfcol_fn(q, oMf_p)`). Use `at='both'` (knots + midpoints) or `at='all'` (knots + midpoints + Hermite--Simpson interior nodes `INT_NODES`) when clearing tight obstacles.
- **Fast flat-ground custom stunts:** If the new motion is a flat-ground `(start_stance, action, end_stance)` stunt (`pitch`, `roll`, `twist`, `jump`, `none`), you can reuse `anyflip.to.tasks.parse` + `make_problem` + `anyflip.to.solve` directly without manually writing phases, or pass a custom targets JSON to `scripts/anyflip.sh to --robot <name> --targets <file.json> --out <dir>`.

### 3. Build a Physics-Consistent Initial Guess

IPOPT converges reliably when the initial guess has smooth positions, continuous quaternion signs, and weight-supporting contact forces:
- **Quaternion continuity:** Always pass successive knot quaternions through `align_quat_hemi(q_next, q_prev)`.
- **Stance phases:** Interpolate `Q` with `interp_q` (or `stance_guess` / `smooth_stance_guess` in `anytask.apparatus.builder`), compute `V, A = fd_vel_acc(r.tree, Q, t, v0=..., v1=...)`, and initialize vertical contact forces to `m * g / n_pts` (plus upward `P_imp` on landing/impact phases).
- **Flight phases:** Use `ballistic_flight_guess(r, com_fn, q0, q1, n, T, th0, th1, ...)` or add a parabolic z arc `0.5 * G * t * (T - t)`.
- **From kinematic keyframes:** Use `ref_track_guess(spec, Q_refs, phase_Ts)` from `anyto.unified` to build `V, A, F` automatically.

### 4. Preflight, Compile, and Solve

```python
from anyto.unified import compile_motion, preflight_check, solve_motion

compiled = compile_motion(spec)
assert compiled.telemetry['n_custom_constraints'] == 0
warns = preflight_check(compiled, guess)   # catches infeasible StateFix limits/clearances in <1 s
sol, meta = solve_motion(
    compiled, guess,
    max_iter=2000,
    adaptive_int=True, # default: solves coarse first, audits at 7 pts/int, selectively enables INT_NODES
    two_stage=False,   # set True to force full interior re-solve on every interval for large NLPs
    ipopt={'ipopt.output_file': str(out_dir / 'ipopt.log'), 'ipopt.file_print_level': 5},
)
```

### 5. Sample at 250 Hz, Audit, Export & Render

1. **Dense 250 Hz sampling:** Use `sample_multiphase_250hz` (single body) or `sample_coupled_250hz` (multi-body / periodic cycles).
2. **Physics & geometry audit:**
   - Flat-ground `ee` motions: `dense_check(r, dense)` + `audit_mujoco_penetration(r, traj['Q'], stride=2)`.
   - 3D arena motions: `audit_single_body_250hz(...)` (or `audit_body_step` + `pyramid_cone_viol` + `mujoco_penetration_scan`).
   - Generic diagnostics (`anyto.audit`): `tree_collision_pairs` (hop-distance self-collision discovery), `audit_visual_clearance` (visual mesh convex-hull clearance), `audit_contact_quality` (`hover_max_mm`, `pen_max_mm`, `ground_slip_cms`), and `asset_fingerprints` (recursive MJCF `<include>`/mesh MD5 provenance).
   - Optional Stage-1.5 geometry polish (`anyto.refine`): `refine_trajectory_mj` removes proxy-to-mesh MuJoCo witness-point overlaps with analytical manifold Jacobians (note: kinematic refinement raises RNEA residual and requires dynamic re-projection or Stage-2 tracking).
3. **Export artifacts** under `outputs/<motion_name>/`:
   - `dense.npz` (250 Hz) and `packet.npz` (50 Hz via `export_to_packet(..., fps=50.0)`)
   - `receipt.json` (solver status, phase durations, 250 Hz audit, MuJoCo penetration metrics)
4. **Render preview media** (set `MUJOCO_GL=egl` on headless Linux):
   - Build scene XML with `init_studio_scene` + `scene.emit_xml(...)` + `xml_lights` + `xml_camera` + `finalize_studio_scene` (`anyto.viz`). If the robot MJCF declares `<compiler texturedir="...">` (e.g. `beni`), resolve `texturedir` to an absolute path before compiling.
   - Render MP4, poster JPG, and 12-frame filmstrip PNG with `render_studio_media` (`anyto.viz`).

---

## Quality Gates

Before accepting a generated trajectory, verify:
- **Convergence:** `meta['ok'] == True` (`Solve_Succeeded` preferred, or `Solved_To_Acceptable_Level`).
- **Actuation & dynamics (250 Hz):** `tau_ratio_max <= 1.0` (target `<= 0.95`), `vel_ratio_max <= 1.0` (target `<= 0.97`), `motor_env_max <= 1.0`, `base_resid_mg` small (`< 0.05` in stance/transitions, `< 0.01` in free flight).
- **Geometry (250 Hz + MuJoCo):** `clear_margin_m >= 0` (or `min_env_clear_mm >= 0`), `selfcol_margin >= 0`, `max_mujoco_self_pen_mm < 5.0`, `max_mujoco_env_pen_mm < 5.0`.

## Troubleshooting Non-Convergence

- **Preflight warning on `StateFix`:** Joint angle violates `[r.qlo, r.qhi]` or start/end pose penetrates an obstacle — re-solve keyframe pose with `solve_pose_ik`.
- **`Infeasible_Problem_Detected` or stuck `inf_pr > 1e-2`:**
  1. Check `T=(T_min, T_max)` bounds allow physically realistic ballistic flight time (`T >= sqrt(2*dz_up/g) + sqrt(2*dz_down/g)`) and spin speed.
  2. Check contact `pos_tol` / `box_xy` / `box_xyz` are mutually reachable with `StateFix` / `JointBox`.
  3. Check quaternion signs in the guess (`align_quat_hemi`) and verify `QuatCone` / `OrientFix` target quaternions lie on the intended rotation branch (`RotEntry` helps disambiguate >180° flips).
  4. Keep `adaptive_int=True` (default: activates automatically on single-body `<= 4`-phase tasks without explicit interior clearances—solves coarse first with coarse-only airborne Newtonian `ballistic_cost` and full IPOPT iterative refinement, strictly honors `ClearanceSpec.at`, enforces auto-promoted `>5 mm` inter-knot clearance tunneling at exact Hermite quarter-knots `fq ∈ {0.25, 0.75}` with Froude-degree-0 elastic slacks initialized feasible via `eval_hermite_batch`, promotes to full `INT_NODES` under `two_stage=True` when `>=25%` intervals violate, uses fresh duals when Stage-1→2 interior violation `>0.35`, and includes wide-barrier `mu_init=1.0` cold-start recovery; multi-body and `> 4`-phase tasks run full `INT_NODES` directly) or set `two_stage=True, clip_box=True`. Parametric `v5` C-JIT (`ANYTO_JIT=1`) is enabled by default in `outputs/anyto/cache/`; set `ANYTO_JIT=0` to run on the CasADi SX VM.
- **High `inf_du` / `Maximum_Iterations_Exceeded`:** Increase `max_iter` (e.g. `3000–5000`), ensure `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, and inspect `ipopt.log`.
- **Contact ringing / foot slip:** Keep `cost.w_cv_int` at default (`250.0`) for `ee`, or add `vel_frame_ids` (full 6-DoF sole velocity = 0) and `pos_at_start_only=True` for `surface` contacts.
