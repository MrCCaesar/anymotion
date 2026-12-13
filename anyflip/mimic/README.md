# `mimic/`: BlinkMimic 2 Axisymmetric World-Model Tracker

Projects Stage-1 TO references onto exact 6-DoF ballistic CoM and $\mathrm{SU}(2)$ angular-momentum conservation laws (50 Hz `.npz` clips under `outputs/anyflip/motions/<robot>/`) and trains one **BlinkMimic 2** (built on **SuperMimic** differentiable world-model BPTT) policy per robot across its entire stunt library, exporting FP32 ONNX models and deterministic CPU MuJoCo verification rollouts.

| File / Directory | Role |
|---|---|
| [`task.py`](task.py) | Derives `RobotDescription`, `RobotSpec`, actuators, symmetry maps, and clip loaders from [`configs/<name>.json`](../configs/) + MJCF |
| [`env.py`](env.py) | Parallel GPU simulation environment on `mujoco_warp` / `mjlab` with CUDA-graph execution and actuator-delay ring buffer |
| [`mdp/`](mdp/) | Motion buffer ([`motion.py`](mdp/motion.py)), kinematics ([`kinematics.py`](mdp/kinematics.py)), rewards/observations/terminations ([`mdp.py`](mdp/mdp.py)), sensing ([`sensing.py`](mdp/sensing.py)), unified DR ([`dr.py`](mdp/dr.py)), symmetry ([`mirror.py`](mdp/mirror.py)), rotations ([`rotations.py`](mdp/rotations.py)) |
| [`rl/`](rl/) | SuperMimic-based differentiable world model & actor-critic ([`networks.py`](rl/networks.py)), replay buffer ([`buffer.py`](rl/buffer.py)), BPTT objectives ([`objective.py`](rl/objective.py)), optimizer ([`optim.py`](rl/optim.py)), training loop ([`train.py`](rl/train.py)) |
| [`scripts/`](scripts/) | [`export_motions.py`](scripts/export_motions.py), [`eval.py`](scripts/eval.py), [`render_video.py`](scripts/render_video.py), [`export_web.py`](scripts/export_web.py) |
| [`../../scripts/anyflip.sh`](../../scripts/anyflip.sh) | Unified CLI wrapper for TO, verification, export, training, evaluation, rendering, and web deployment |

## Pipeline Commands

```bash
# 1. Export TO solutions with 6-DoF flight projection -> outputs/anyflip/motions/<robot>/*.npz
scripts/anyflip.sh export --robot l2w --to outputs/anyflip/to/l2w

# 2. Train from scratch with BlinkMimic 2 (uses converged mimic.iterations default) -> outputs/anyflip/mimic/<robot>/
scripts/anyflip.sh train --robot l2w

# 3. Strict closed-loop GPU evaluation (stature-normalized tracking, PMSM & self-collision audits)
scripts/anyflip.sh eval --robot l2w

# 4. Render comparison strips (solid: policy, ghost: reference)
scripts/anyflip.sh video --robot l2w --clips Q2Q_back360 H2H_jump Q2F

# 5. Export FP32 ONNX models, CPU ONNX parity check, and rollout playback cache
scripts/anyflip.sh web --run outputs/anyflip/mimic/l2w
scripts/anyflip.sh rollouts --run outputs/anyflip/mimic/l2w
```

## Cross-Morphology Adaptation, DR, and Audits

- **Axisymmetric wheel embedding & spin damping:** Wheel spin angles are zero-masked in observations, rewards, world-model drift, and targets while preserving wheel angular velocities under pure velocity control ($k_p = 0$), paired with hub-adaptive Charbonnier spin damping on unloaded wheels.
- **Implicit position PD joints:** Leg and body joints derive PD gains from reflected rotor armature and `action_scale = 0.25 * effort / kp`.
- **Unified sim-to-real DR (`mdp/dr.py`):** Per-environment ground/robot friction, CoM offset, `±10%` mass/inertia scaling, `±15%` PD-gain scaling, per-episode joint offsets, and a `0–20 ms` (`0..4` substeps) actuator-delay ring buffer exposed through normalized sim-context $\xi$.
- **Physical 4-quadrant PMSM clipping & non-adjacent self-collision (`env.py`, `task.py`):** Every physics substep enforces $|\tau/\tau_{\max}| \le 1$ and $|(1 - \text{MOTOR\_KNEE})\,\tau/\tau_{\max} + \dot{q}/\omega_{\max}| \le 1$ ($\text{MOTOR\_KNEE} = 0.70$) via exact implicit-PD target clamping, while non-adjacent intra-robot self-collision (`hops >= 3` via `anyto.audit.tree_collision_pairs`) is physically enabled in GPU training and CPU/WASM deployment.
- **Stature-normalized strict metrics & physical audits (`scripts/eval.py`, `scripts/export_web.py`):** Vertical and lateral tracking gates scale with standing height (`max_dz = min(0.10, 0.25 * h0)`, `max_xy = max(0.35, 0.75 * h0)`), complemented by substep-resolution (200 Hz) closed-loop PMSM torque--speed (`pmsm_audit`) and intra-robot self-collision (`self_collision_audit`) checks on GPU and CPU ONNX rollouts.

License notices are provided in [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
