# AnyTask Performance Benchmark

Single-provenance cold-start trajectory optimization (TO), 250 Hz physics & MuJoCo penetration audits, solved parameterized arena sweeps, and Stage-2 BlinkMimic 2 (SuperMimic-based Differentiable World-Model BPTT) closed-loop benchmarks across all 15 AnyTask arenas (6 parkour, 6 apparatus, 3 coupled multi-body up to 58 DoF) on pure MJCF models (`g1_29dof_mode_15_spherehand` and `l2w`). Every task compiles through `anyto.unified.compile_motion` with the identical default `DimensionlessCostCfg()` and `n_custom_constraints = 0`.

Related pages: [`README.md`](README.md) (AnyTask usage) · [`../anyto/BENCHMARK.md`](../anyto/BENCHMARK.md) (engine-level benchmarks) · [`../anyflip/BENCHMARK.md`](../anyflip/BENCHMARK.md) (flat-ground acrobatics benchmarks) · [`../README.md`](../README.md) (AnyMotion overview).

---

## 1. System & Software Environment

| Component | Specification |
|---|---|
| **OS / Kernel** | Ubuntu 22.04.5 LTS (`Linux 6.8.0-149-generic x86_64`) |
| **CPU** | AMD Ryzen 9 9950X (`16` physical cores / `32` threads, up to `5.75 GHz`) |
| **System RAM** | `60 GiB` DDR5 (`0 B` swap) |
| **GPU** | NVIDIA GeForce RTX 4090 (`49,140 MiB` VRAM, CUDA `13.2`) — used only for Stage-2 BlinkMimic 2 training; all TO & audits run CPU-only |
| **Python / Core** | Python `3.13.15`, NumPy `2.5.5`, SciPy `1.18.1` |
| **TO Solver** | CasADi `3.8.2`, IPOPT `3.14.19`, MUMPS `5.8.2` (parametric `v5` auto-JIT default `ANYTO_JIT=1`, `ANYTO_JIT=0` opts out to SX VM) |
| **Simulation / RL** | MuJoCo `3.11.0`, PyTorch `2.15.0+cu132`, ONNX Runtime (CPU FP32) |
| **JIT Cache** | Strictly workspace-local in `outputs/anyto/cache/` (`0 B` under `~/.cache`) |

---

## 2. Stage-1 Cold-Start Unified TO Benchmark (15 Tasks, 3 Domains)

All 15 tasks were solved cold from scratch in a single-provenance sweep on the current unified compiler (4th-order $\mathrm{SO}(3)$ Magnus, wheel/rounded-hand contact-patch rolling moments, full 4-node interior envelope collocation across all 15 AnyTask arenas, Gauss-Legendre `RING_NODES`, frozen gentle Froude `DimensionlessCostCfg()`, parametric `v5` auto-JIT), recorded in `outputs/anytask/benchmarks/anytask_to_bench.json` and matching [`../paper/figures/tab_anytask_body.tex`](../paper/figures/tab_anytask_body.tex):

- **`15 / 15` (`100%`) converged cold & visually verified** (`13` `Solve_Succeeded` + `2` `Solved_To_Acceptable_Level` on 58-DoF dual-G1 `trapeze` [`0.02 mg` base residual, `0.71` PMSM] and `vault` seg. 2), all **`15 / 15` audited at 250 Hz**: total single-process end-to-end CPU wall time **`8.6 h` (`31,000.2 s`)**, median `13.7 min`, range `5.0–148.4 min`, median base residual `0.03 mg`, max PMSM `0.96` across all 15 tasks, `n_custom_constraints = 0`.

| Domain | Task | Robot | Duration | Phases | Cumul. `nx` (Calls) | IPOPT Iters | Wall [min] | Peak `\|τ\|/τ_max` | Peak PMSM | Base Resid [`mg`] | Max MuJoCo Pen [`mm`] | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Parkour** | `poles` | `g1` | `5.17 s` | 9 | `23,458` (1) | 950 | `66.2` | `1.01` | `0.95` | `0.06` | `3.3` | `Solve_Succeeded` |
|  | `climb` | `g1` | `3.87 s` | 8 | `16,520` (1) | 163 | `13.7` | `0.95` | `0.90` | `0.03` | `0.0` | `Solve_Succeeded` |
|  | `wallbounce` | `g1` | `3.76 s` | 15 | `25,845` (1) | 479 | `38.4` | `0.96` | `0.95` | `0.09` | `80.8` | `Solve_Succeeded` |
|  | `wallflip` | `g1` | `2.94 s` | 9 | `21,619` (1) | 115 | `6.5` | `0.96` | `0.87` | `0.02` | `6.2` | `Solve_Succeeded` |
|  | `webster` | `g1` | `2.27 s` | 4 | `14,796` (1) | 231 | `16.7` | `0.99` | `0.95` | `0.29` | `5.0` | `Solve_Succeeded` |
|  | `vault` | `g1` | `8.36 s` | 27 | `214,054` (15) | 4,166 | `148.4` | `1.27` | `0.96` | `0.63` | `83.8` | `Solved_To_Acceptable_Level` |
| **Apparatus** | `twinbar` | `g1` | `4.87 s` | 5 | `25,468` (1) | 404 | `37.4` | `0.95` | `0.51` | `0.01` | `2.8` | `Solve_Succeeded` |
|  | `thomas` | `g1` | `4.30 s` | 4 | `14,845` (1) | 217 | `13.3` | `0.96` | `0.66` | `0.02` | `25.9` | `Solve_Succeeded` |
|  | `diving` | `g1` | `2.32 s` | 3 | `14,756` (1) | 225 | `9.8` | `0.97` | `0.94` | `0.04` | `7.2` | `Solve_Succeeded` |
|  | `ladder` | `g1` | `7.89 s` | 8 | `15,747` (1) | 163 | `11.1` | `0.82` | `0.27` | `0.00` | `0.0` | `Solve_Succeeded` |
|  | `spiderman` | `g1` | `3.80 s` | 6 | `16,278` (1) | 145 | `5.0` | `0.95` | `0.72` | `0.01` | `6.9` | `Solve_Succeeded` |
|  | `halfpipe` | `l2w` | `5.12 s` | 6 | `22,577` (1) | 323 | `12.9` | `0.96` | `0.94` | `0.15` | `14.9` | `Solve_Succeeded` |
| **Multi-body** | `tosscatch` | `g1` + `beni` | `2.79 s` | 3 | `27,266` (1) | 93 | `7.3` | `0.95` | `0.53` | `0.01` | `10.9` | `Solve_Succeeded` |
|  | `hookladder` | `g1` + ladder | `31.90 s` | 15 | `51,682` (2) | 999 | `31.3` | `1.06` | `0.94` | `0.26` | `123.3` | `Solve_Succeeded` |
|  | `trapeze` | `g1` × 2 (58 DoF) | `4.06 s` | 5 | `30,438` (1) | 882 | `98.6` | `0.96` | `0.71` | `0.02` | `22.0` | `Solved_To_Acceptable_Level` |

Newton's third-law coupling force residual is `0.0 N` identically on all three multi-body tasks (`tosscatch`, `hookladder`, `trapeze`). Unmasked audits now report full wrist/hand/ankle collision geometry on `vault` and `hookladder`, and G1+Beni self-collision (`0.50 mm`) on `tosscatch`.

---

## 3. Solved Parameterized Arena Sweep (`poles`, 3 Friction Coefficients)

Measured from `outputs/anytask/sweeps/poles/sweep.json` (`run_friction_sweep()`, single-process CPU solves, identical sparsity `nx = 24,501`, `9` phases, `ClearanceSpec(at='all')` across all flight phases):

| `μ` | Status | IPOPT Iters | Wall [s] | Base Resid [`mg`] | Peak `\|τ\|/τ_max` | Peak PMSM | Cone Viol [`mg`] | Max CoP Radius [`mm` / 160] | MuJoCo Env / Self Pen [`mm`] |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.75` | `Solve_Succeeded` | 139 | `477.3` | `0.068` | `0.987` | `0.951` | `0.056` | `133` | `2.92 / 3.05` |
| `0.85` | `Solve_Succeeded` | 192 | `696.4` | `0.068` | `0.968` | `0.951` | `0.068` | `135` | `2.87 / 1.28` |
| `0.95` | `Solve_Succeeded` | 157 | `549.5` | `0.068` | `0.968` | `0.951` | `0.057` | `133` | `2.85 / 0.61` |

---

## 4. Stage-2 Unified BlinkMimic 2 World-Model BPTT (All 15 Arenas, 1× RTX 4090)

AnyTask uses the exact same Stage-2 paradigm as AnyFlip: **BlinkMimic 2** (SuperMimic-based differentiable world-model BPTT), implemented in `anytask/mimic/{wm,track,sim,export_web,eval_dr}.py` with:
- Elementwise `mm3`/`mv3` fused `DiffFK` (`forward_all`) + contiguous span updates + `bf16` AMP + `torch.compile` + per-task `torch._dynamo.reset()` + fused `MuonAdam` + CUDA stream-synchronized MuJoCo-Warp stepping (`solver_iters=10, ls_iters=20` matched across GPU/CPU).
- Time-invariant autonomous grip-conditioned semi-implicit residual `WorldModel` taking body-frame velocities, exact actuator commands `u_cur = u_base(f) + act_scale * a` / `u_prev` (indexed at `ff-1`), and differentiable active grip-stretch features (`wm_window = 8`), masking invalid (`bad`) transitions in the replay buffer, paired with a `(1024, 512, 256)` residual `Policy` with `hist = 4` observation history, norm-before-value gradient clipping (`1.0` / `0.1`), physics-derived `_auto_horizon` (`H ∈ [32, 64]`, `pad = 12`), tightened `0.50 m/s` / `1.50 rad/s` velocity kernels, multi-scale grip-approach bonus (`0.25 m + 0.08 m` + 2-frame lookahead), gripped free-body prop root tracking, `dt`-scaled non-negative reward, rollout observation noise, and a two-phase uniform-to-frontier curriculum (5-bin frontier lookback `10–60` frames).
- **Universal RMS-weighted kinematic pivot identification, native implicit `mjEQ_CONNECT` bilateral grips, and generic `prop_latches` (`reference.py`, `sim.py`, `export_web.py`, `web/src/live.js`)**: ridge-regularized linear least squares across multi-frame grip spans (RMS-weighted acceptance `new_sq < 0.72 * old_sq`) automatically recovers exact Stage-1 TO contact pivots with zero task/robot hardcoding (`twinbar` drift `93.3 → 0.2 mm`, `trapeze` ankles `35.9 → 0.1 mm`, `hookladder` `61.3 → 7.5 mm`), followed by refined `0.25 m/s` kinematic no-slip segmentation and a 3-frame (`< 60 ms`) transient proximity glitch filter. Generic `prop_latches` latch mechanically hooked passive props (`hookladder` hook-on-sill during static climb/straddle phases, releasing to full 6-DoF dynamics during hoists). Bilateral rigid grips run natively inside MuJoCo's Newton solver via per-world `eq_active` + tiled `eq_data` (`solref=[0.004,1.0]`, `solimp=[0.95,0.99,0.001,0.5,2.0]`, substep-rate latching at `dt=5 ms × 4`, `2.5×` faster with bit-for-bit GPU/CPU/WASM parity) whenever Stage-1 TO uses a wrap/hook cone—including `vault`'s `1.36 m` high wall (`f=286..364` on `right_palm`, matching Stage-1 `_edge_hook_cone`), while `vault`'s `0.58 m` and `0.88 m` walls (`f=0..280`, zero grips) remain 100% pure unilateral MuJoCo contact, and unilateral ropes (`spiderman`) keep the Galilean-invariant tension-only tether (`dt=2 ms × 10`).
- Physical **4-quadrant PMSM voltage-speed clipping (`MOTOR_KNEE = 0.70`)** and **gimbal-collapsed non-adjacent intra-robot self-collision (`hops >= 3`, `min_link_len = 0.045 m`)** enforced at every substep across GPU Warp, CPU FP32 ONNX, and browser WASM (`pmsm_clip: true`), full-command actuator delay ring (`0–20 ms`), `MjSpec.from_file` pre-compile BVH hold/rung collision loading + generic wrap-around `<exclude>` pairs derived from `ref.grips`, and independent held-out 32-env DR evaluation (`seed+1009`).

All 15 tasks were trained 100% from scratch on 1× RTX 4090 (`10.60 GPU-h` = `636.2 min` total, recorded in `outputs/anytask/benchmarks/anytask_rl_bench.json` and matching [`../paper/figures/tab_anytask_mimic_body.tex`](../paper/figures/tab_anytask_mimic_body.tex)):

- **`14 / 15` GPU and `13 / 15` pure CPU FP32 ONNX tasks reach `100.0%` full-episode tracking** under real 4-quadrant PMSM clipping, gimbal-collapsed non-adjacent self-collision, full-command delay ring, and native implicit `mjEQ_CONNECT` bilateral grips — including **`vault`** (`100.0%` GPU / `100.0%` CPU ONNX, `4.3 cm`, `56.2%` held-out DR; pure unilateral contact on the `0.58 m`/`0.88 m` walls and `mjEQ_CONNECT` high-ledge grasp matching Stage-1 `_edge_hook_cone` on the `1.36 m` wall), **`twinbar`** (`100.0%` GPU / `100.0%` CPU ONNX, `2.3 cm`, `2.1 mm` self-pen, `1106 N` grip), and **58-DoF (`nq = 86`) dual-humanoid `trapeze`** (`100.0%` GPU / `100.0%` CPU ONNX, `3.6 cm`, `0.83×` PMSM, `14.9 mm` self-pen, `889 N` grip, **`90.6%` held-out 32-env DR**). Peak PMSM stays `<= 1.00` on `11 / 15` tasks (the four exceptions—`thomas` at `1.08`, `halfpipe` at `1.15`, `vault` at `1.47`, and `twinbar` at `2.25`—come from brief passive overspeed `|qdot|/qdot_max > 1.30` under external impacts/swings while the 4-quadrant clipper drives active motor torque to full opposing regenerative braking `u = -sign(qdot)`), and peak self-collision penetration is capped at `32.9 mm` (vs. `105.3 mm` without Stage-2 self-collision).
- On `poles`, GPU Warp reaches `100.0%` (`2.2 cm / 3.0°`, `43.8%` held-out DR), while deterministic CPU FP32 ONNX completes `67.8%`; on the `31.9 s` 3-story `hookladder`, GPU and CPU reach `10.0%` / `9.8%`.
- BlinkMimic 2 beats the open-loop PD+FF baseline on every single task.

| Domain | Task | Robot | Iters | Train [min] | PD Baseline [%] | GPU [%] | CPU ONNX [%] | Held-Out DR32 [%] | CPU Pos Err [cm] | Peak PMSM | Self Pen [mm] | Peak Grip [N] | Live Web |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Parkour** | `poles` | `g1` | 22,000 | `50.0` | `12.4` | **`100.0`** | `67.8` | `43.8` | `7.3` | `1.00` | `28.0` | — | Ref |
|  | `climb` | `g1` | 16,000 | `63.4` | `9.3` | **`100.0`** | **`100.0`** | `21.9` | `4.4` | `1.00` | `12.0` | `2446` | **Live** |
|  | `wallbounce` | `g1` | 10,200 | `24.6` | `14.4` | **`100.0`** | **`100.0`** | `84.4` | `3.0` | `1.00` | `15.4` | — | **Live** |
|  | `wallflip` | `g1` | 2,600 | `6.6` | `37.7` | **`100.0`** | **`100.0`** | **`100.0`** | `1.0` | `0.86` | `6.3` | — | **Live** |
|  | `webster` | `g1` | 2,800 | `7.3` | `26.6` | **`100.0`** | **`100.0`** | **`100.0`** | `1.9` | `0.97` | `9.4` | — | **Live** |
|  | `vault` | `g1` | 22,000 | `80.2` | `13.7` | **`100.0`** | **`100.0`** | `56.2` | `4.3` | `1.47` | `18.8` | `3679` | **Live** |
| **Apparatus** | `twinbar` | `g1` | 16,000 | `77.6` | `47.3` | **`100.0`** | **`100.0`** | `18.8` | `2.3` | `2.25` | `2.1` | `1106` | **Live** |
|  | `thomas` | `g1` | 4,200 | `10.5` | `9.8` | **`100.0`** | **`100.0`** | **`100.0`** | `2.1` | `1.08` | `3.5` | — | **Live** |
|  | `diving` | `g1` | 2,600 | `6.5` | `36.5` | **`100.0`** | **`100.0`** | `96.9` | `2.8` | `0.94` | `10.9` | — | **Live** |
|  | `ladder` | `g1` | 1,000 | `5.9` | `24.6` | **`100.0`** | **`100.0`** | **`100.0`** | `1.1` | `0.33` | `0.0` | `277` | **Live** |
|  | `spiderman` | `g1` | 16,000 | `55.2` | `24.7` | **`100.0`** | **`100.0`** | **`100.0`** | `5.5` | `1.00` | `32.9` | `1176` | **Live** |
|  | `halfpipe` | `l2w` | 1,000 | `4.4` | `44.1` | **`100.0`** | **`100.0`** | `96.9` | `2.1` | `1.15` | `3.3` | — | **Live** |
| **Multi-body** | `tosscatch` | `g1` + `beni` | 16,000 | `61.1` | `14.4` | **`100.0`** | **`100.0`** | `71.9` | `2.9` | `0.53` | `15.8` | — | **Live** |
|  | `hookladder` | `g1` + ladder | 16,000 | `63.0` | `2.1` | `10.0` | `9.8` | `0.0` | `6.2` | `1.00` | `15.5` | `2439` | Ref |
|  | `trapeze` | `2×g1` | 16,000 | `119.8` | `45.3` | **`100.0`** | **`100.0`** | `90.6` | `3.6` | `0.83` | `14.9` | `889` | **Live** |

### 4.1 9-Axis + Elliptic + 7-Axis Combined CPU ONNX DR Stress Evaluation (`103 / 135` = `76.3%` DR9, `12 / 15` Elliptic & 7-Axis Combined)

Deterministic CPU MuJoCo + FP32 ONNX perturbations (`python -m anytask.mimic.eval_dr` → `outputs/anytask/benchmarks/anytask_dr_eval.json`) across all 15 freshly trained policies (`combined` applies simultaneous 7-axis stress: `μ = 0.8`, `+5%` mass, `-10%` PD, sensor noise `0.01`, `10 ms` delay, `0.20 m/s` mid-clip push, and elliptic friction cone):

| Task | Passed / 9 | Elliptic Cone | 7-Axis Combined | Failed 9-Axis Scenarios |
|---|---:|:---:|:---:|---|
| `webster` | **9/9 (100.0%)** | PASS | PASS | — |
| `twinbar` | **9/9 (100.0%)** | PASS | PASS | — |
| `diving` | **9/9 (100.0%)** | PASS | PASS | — |
| `ladder` | **9/9 (100.0%)** | PASS | PASS | — |
| `trapeze` | **9/9 (100.0%)** | PASS | PASS | — |
| `wallbounce` | **8/9 (88.9%)** | PASS | PASS | `fric_05` |
| `wallflip` | **8/9 (88.9%)** | PASS | PASS | `fric_05` |
| `thomas` | **8/9 (88.9%)** | PASS | PASS | `fric_05` |
| `spiderman` | **8/9 (88.9%)** | PASS | PASS | `fric_05` |
| `halfpipe` | **8/9 (88.9%)** | PASS | PASS | `fric_05` |
| `tosscatch` | **8/9 (88.9%)** | PASS | FAIL | `fric_05` |
| `poles` | **5/9 (55.6%)** | FAIL | FAIL | `fric_05`, `mass_p10`, `mass_m10`, `pd_m15` |
| `vault` | **3/9 (33.3%)** | PASS | PASS | `fric_05`, `fric_14`, `mass_p10`, `pd_p15`, `pd_m15`, `delay_20ms` |
| `climb` | **2/9 (22.2%)** | FAIL | PASS | `fric_05`, `fric_14`, `mass_p10`, `mass_m10`, `pd_m15`, `delay_10ms`, `delay_20ms` |
| `hookladder` | **0/9 (0.0%)** | FAIL | FAIL | all 9 (`9.8%` nominal) |

---

## 5. Reproduce

```bash
# List all 15 tasks
scripts/anytask.sh list

# Solve & 250 Hz audit a single task (CPU only)
CUDA_VISIBLE_DEVICES="" scripts/anytask.sh run wallflip
CUDA_VISIBLE_DEVICES="" scripts/anytask.sh run trapeze

# Solve the 3-friction poles sweep -> outputs/anytask/sweeps/poles/sweep.json
CUDA_VISIBLE_DEVICES="" scripts/anytask.sh sweep poles --param friction --values 0.75,0.85,0.95 --solve

# Train & export Stage-2 BlinkMimic 2 world-model policies (requires GPU)
scripts/anytask.sh mimic wallflip webster diving halfpipe thomas ladder spiderman
```
