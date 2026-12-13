# Bundled Robots & Reference Task Patterns

Use this reference to pick a robot descriptor and locate the closest existing task implementation in the repo when designing a brand-new trajectory.

---

## 1. Bundled Robots (`assets/<robot>/robot.json`)

| Robot | Type | DoF (`nj`) | Continuous | `base_link` | Stances | End-effectors (`index: name (kind, frame)`) |
|---|---|---:|---:|---|---|---|
| `l2` | Quadruped | 12 | 0 | `BASE_LINK` | `Q`, `H`, `F` | `0: FBL`, `1: FAR`, `2: RBL`, `3: RAR` (`wheel`, `*_FOOT_LINK`) |
| `l2w` | Wheeled quadruped | 16 | 4 | `BASE_LINK` | `Q`, `H`, `F` | `0: FBL`, `1: FAR`, `2: RBL`, `3: RAR` (`wheel`, `*_FOOT_LINK`) |
| `as2` | Quadruped | 12 | 0 | `base_link` | `Q`, `H`, `F` | `0: FL`, `1: FR`, `2: RL`, `3: RR` (`wheel`, `*_foot`) |
| `as2w` | Wheeled quadruped | 16 | 4 | `base_link` | `Q`, `H`, `F` | `0: FL`, `1: FR`, `2: RL`, `3: RR` (`wheel`, `*_foot`) |
| `tron2_sf` | Biped (sole feet) | 10 | 0 | `base_Link` | `stand` | `0: L` (`line`, `ankle_pitch_L_Link`), `1: R` (`line`, `ankle_pitch_R_Link`) |
| `tron2_wf` | Biped (wheel feet) | 10 | 2 | `base_Link` | `stand` | `0: L` (`wheel`, `wheel_L_Link`), `1: R` (`wheel`, `wheel_R_Link`) |
| `beni` | Small wheel-biped | 6 | 2 | `base_link` | `stand` | `0: L` (`wheel`, `LW_Link`), `1: R` (`wheel`, `RW_Link`) |
| `g1` | Humanoid | 29 | 0 | `pelvis` | `stand`, `all4`, `handstand` | `0: L` (`foot`, `left_ankle_roll_link`), `1: R` (`foot`, `right_ankle_roll_link`), `2: LH` (`wheel`, `left_hand_point_contact`), `3: RH` (`wheel`, `right_hand_point_contact`) |

Notes:
- `assets/g1/robot_gym.json` provides expanded gymnastics joint limits for `g1` (loaded automatically by `ApparatusRobot('g1', gym_limits=True)`).
- Wheeled robots (`l2w`, `as2w`, `tron2_wf`, `beni`) model ground contact at `p_hub - r_w e_z` with exact rolling moments automatically when using `ContactSpec(kind='ee')`.
- Any custom MJCF robot can also be used directly via `RigidBodyTree(mjcf)` or a new `robot.json` following `assets/<robot>/robot.json`.

---

## 2. Reference Implementations by Physics Pattern

Before coding a brand-new trajectory from scratch, read the closest existing module in this repository to reuse proven contact setups, initial-guess strategies, and clearance patterns:

| New motion pattern | Best reference in repo | Key techniques demonstrated |
|---|---|---|
| Flat-ground flip / roll / twist / jump / stance change | `anyflip/to/unified.py`, `anyflip/to/tasks.py` | `ContactSpec(kind='ee')`, `SpinGoal`, `mirror_subspace=True`, automatic push/pivot phases |
| Stepping / jumping across elevated boxes or poles | `anytask/tasks/parkour/poles.py` | `ContactSpec(kind='surface')` with `disk=(cx, cy, r)`, `extra_disk_frame_ids`, multi-step parkour |
| Vertical wall kick / wall-bounce / vaulting walls | `anytask/tasks/parkour/wallflip.py`, `wallbounce.py`, `vault.py` | Tilted/vertical `plane_normal`, `multi_cone_3d`, staged multi-NLP chaining (`vault.py`) |
| Overhanging climbing / hand + foot 3D holds | `anytask/tasks/parkour/climb.py` | `pin_xyz` / tilted surface grips, hand + foot multi-contact transitions |
| High bar swing, release, aerial flip, re-grasp | `anytask/tasks/apparatus/twinbar.py` | `ContactSpec(kind='bar_grip')`, pendulum ODE initial guess, `hand_ori` constraint, `RotEntry` + `QuatCone` |
| Periodic locomotion / acrobatic cycle | `anytask/tasks/apparatus/thomas.py`, `ladder.py` | `PeriodicGoal(shift_xyz=...)`, `sample_coupled_250hz(..., n_cycles=...)` |
| Unilateral rope / cable pendulum swing | `anytask/tasks/apparatus/spiderman.py` | `ContactSpec(kind='tether')` with tension bounds |
| Curved manifold / halfpipe / loop-the-loop | `anytask/tasks/apparatus/halfpipe.py` | `surface_pos_fn`, `surface_vel_fn`, `surface_cone_fn`, wheeled `l2w` on curved track |
| High-elevation diving / multi-revolution 3D spin | `anytask/tasks/apparatus/diving.py` | Multi-turn `ballistic_flight_guess`, `RotEntry` + `QuatCone` waypoints |
| Two robots interacting (toss-catch / hand-to-hand) | `anytask/tasks/multibody/tosscatch.py`, `trapeze.py` | Multi-`BodySpec`, `ContactSpec(kind='coupled')` (Newton's 3rd law), `sample_coupled_250hz` |
| Robot manipulating a passive 6-DoF prop/tool | `anytask/tasks/multibody/hookladder.py` | Passive `BodySpec` (`nj == 0`), coupled contact + environment hooks |
| Minimal zero-asset custom MJCF prototype | `anyto/examples/minimal_hopper.py`, `minimal_coupled_toss.py` | Inline MJCF XML + `RigidBodyTree` without external assets |
