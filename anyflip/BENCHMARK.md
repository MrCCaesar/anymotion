# AnyFlip Performance Benchmark

End-to-end Stage-1 trajectory optimization (TO), 250 Hz MuJoCo physics verification, Stage-2 6-DoF free-flight motion export, DR BlinkMimic 2 (SuperMimic-based delay-Markovian differentiable world-model BPTT with active 4-quadrant PMSM clipping and non-adjacent self-collision) training, and 16-scenario sim-to-real robustness benchmarks across all 8 robots and 489 stunts.

Related pages: [`README.md`](README.md) (AnyFlip usage) · [`../anyto/BENCHMARK.md`](../anyto/BENCHMARK.md) (engine-level kinematics/dynamics/AD/solver benchmarks) · [`../anytask/BENCHMARK.md`](../anytask/BENCHMARK.md) (3D task benchmarks) · [`../README.md`](../README.md) (AnyMotion overview).

> **Full per-task and per-clip records (all 489 stunts)** are not checked into git. They are published as **GitHub Release assets** and staged locally under `outputs/anyflip/benchmarks/`:
>
> | File | Contents |
> |---|---|
> | `anyflip_to_tasks.csv` | Stage-1 TO per task: status, `solve_s`, iterations, objective, torque/velocity/motor-envelope ratios, base residual, clearance and self-collision margins, rotation/position errors, `quality_ok` |
> | `bench_to.json`, `mem_trace.csv` | Stage-1 run metadata (workers, wall times, cache footprint) and system RAM trace |
> | `anyflip_mimic_clips.csv` | Stage-2 per clip: GPU and CPU ONNX strict pass, failure step, rotation/orientation/height/joint tracking errors |
> | `anyflip_mimic_convergence.csv`, `convergence_summary.json` | Strict pass count, normalized return and tracking errors at every 500-iteration checkpoint (`274` DR checkpoints) |
> | `bench_mimic.json` | Stage-2 DR run metadata, per-robot timing, throughput, and GPU/CPU strict counts |

---

## 1. System & Software Environment

| Component | Specification |
|---|---|
| **OS / Kernel** | Ubuntu 22.04.5 LTS (`Linux 6.8.0-149-generic x86_64`) |
| **CPU** | AMD Ryzen 9 9950X (`16` physical cores / `32` threads, up to `5.75 GHz`) |
| **System RAM** | `60 GiB` DDR5 (`0 B` swap) |
| **GPU** | NVIDIA GeForce RTX 4090 (`49,140 MiB` / `48 GiB` VRAM, Driver `595.112.07`, CUDA `13.2`) |
| **Python / Core** | Python `3.13.15`, NumPy `2.5.5`, SciPy `1.18.1` |
| **TO Solver** | CasADi `3.8.2`, IPOPT `3.14.19`, MUMPS `5.8.2` |
| **Simulation / RL** | MuJoCo `3.11.0`, PyTorch `2.15.0+cu132`, MuJoCo Warp / `mjlab` |
| **Benchmark Date** | `2026-12-13` (`v0.1.0`: single-provenance Stage-1 TO `489/489` and from-scratch Stage-2 BlinkMimic 2 + 16-scenario DR finalized) |

---

## 2. Stage-1 TO Full-Suite Benchmark (8 Robots, 489 Tasks)

### Execution Configuration & Resource Footprint

All 489 tasks compile through `anyto.unified.compile_motion` with the fourth-order $\mathrm{SO}(3)$ Magnus update, wheel and rounded-hand contact-patch rolling moments (`p_hub - r_w e_z`), parametric `NLP.params` + `v5` auto-JIT (`ANYTO_JIT=1`), single-body `<= 4`-phase adaptive four-node interior envelope collocation `INT_NODES = (1/6, 2/6, 4/6, 5/6)` with Froude-scaled interior base-wrench bounds (`R_int ∈ [-0.55, 0.55]^6`, `w_res_int = 500`), coarse-only airborne Newtonian `ballistic_cost`, exact Hermite quarter-knot (`fq ∈ {0.25, 0.75}`) elastic-L1/L2 promoted clearances, and wide-barrier (`mu_init = 1.0`) cold-start recovery, 2-point Gauss-Legendre `RING_NODES` contact-velocity damping, frozen gentle Froude `DimensionlessCostCfg()`, declarative `roll_box`-scoped wheel braking (`0.08` push / `0.12` landing/pivot), upright landing knee-bend cushion `BoxGoal`, twist/pitch `sym_scale=25`, push/landing `QuatCone` + `RefTrackGoal` priors, pure-axis `SpinGoal`, phase-interpolated `q_nom_override`, exact sagittal mirror reduction on `236 / 489` stunts, and `n_custom_constraints = 0`.

```bash
scripts/anyflip.sh to \
  --robot g1 beni tron2_wf tron2_sf l2w as2w l2 as2 \
  --out 'outputs/anyflip/to/{robot}' \
  --workers 12 --cap g1=5
```

| Metric | Measured Value | Notes |
|---|---|---|
| **Cores / Workers** | `12` workers (`--workers 12 --cap g1=5`) | `ANYTO_THREADS=1` per worker; `maxtasksperchild=32` (`run.py`) |
| **NLP Block C-JIT** | **On by default (`ANYTO_JIT=1`, `_CACHE_VER='v5'`)** | Parametric `NLP.params` archetypes (`blk_*.so`, `-march=native`); opt out via `ANYTO_JIT=0` |
| **Convergence** | **`489 / 489` (`100.0%`)** | All `489` exited IPOPT strictly `Solve_Succeeded` (`0` Acceptable, `0` failed; closes both `l2/H2H_front720` and `as2/H2H_front720`) |
| **Quality Gate Pass** | **`468 / 489` (`95.7%`)** | Up from `361 / 489` (`73.8%`) pre-parametric baseline (`104/104` L2-W, `104/104` As2-W, `9/9` TRON 2-WF) |
| **Stage-1 TO Wall Time** | **`3,879.7 s` (`64 min 40 s`)** | **`2.40×` faster wall-clock** than pre-parametric baseline (`9,305.7 s`); `8.26×` parallel speedup on 12 workers (`3,891.7 s` incl. verify `3.5 s` + export `8.5 s`) |
| **Stage-1 Cumulative CPU** | **`32,037.3 s` (`8.90 CPU-h`)** | **`2.12×` faster** than pre-parametric baseline (`67,970.5 s` / `18.88 CPU-h`) |
| **Peak System RAM** | **`32.4 GiB` (`33,219.8 MiB`)** | Under `12` workers (`--cap g1=5`) |
| **Reusable Audit Cache** | **`14.2 MiB` (`bf_*.so`)** | Strictly workspace-local in `outputs/anyto/cache/` (`9,481` files / `24.09 GB` incl. parametric `blk_*.so`; `0 B` under `~/.cache`) |

### Per-Robot Breakdown

| Robot | Tasks | Converged | Quality OK | Exported | Median `solve_s` | Mean `solve_s` | P95 `solve_s` | Max `solve_s` | Sum `solve_s` | Median Iters | Median Resid (`mg`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `l2w` | 104 | 104/104 | **104/104** | 104 | `20.6 s` | `22.9 s` | `45.6 s` | `159.3 s` | `2,379.1 s` | 81 | `0.0123` |
| `l2` | 104 | 104/104 | 95/104 | 104 | `17.3 s` | `45.0 s` | `274.6 s` | `483.5 s` | `4,678.7 s` | 84 | `0.0077` |
| `as2w` | 104 | 104/104 | **104/104** | 104 | `20.8 s` | `21.6 s` | `49.5 s` | `83.2 s` | `2,246.1 s` | 78 | `0.0119` |
| `as2` | 104 | 104/104 | 98/104 | 104 | `17.1 s` | `29.1 s` | `74.3 s` | `692.2 s` | `3,031.5 s` | 84 | `0.0059` |
| `beni` | 11 | 11/11 | 9/11 | 11 | `6.6 s` | `41.5 s` | `158.1 s` | `209.0 s` | `456.5 s` | 76 | `0.0670` |
| `tron2_wf` | 9 | 9/9 | **9/9** | 9 | `15.2 s` | `44.3 s` | `183.4 s` | `286.5 s` | `398.5 s` | 83 | `0.0168` |
| `tron2_sf` | 9 | 9/9 | 8/9 | 9 | `42.9 s` | `174.9 s` | `651.5 s` | `708.2 s` | `1,573.8 s` | 127 | `0.0203` |
| `g1` | 44 | 44/44 | 41/44 | 44 | `229.4 s` | `392.6 s` | `1,551.4 s` | `2,079.2 s` | `17,273.1 s` | 224 | `0.0118` |
| **Total** | **489** | **489/489** | **468/489** | **489** | — | — | — | `2,079.2 s` | **`32,037.3 s`** | — | — |

At 250 Hz across all 489 converged trajectories, median base-wrench residual is `0.010 mg` (p95 `0.11 mg`, max `0.607 mg`), **zero tasks exceed the `1.05` PMSM envelope gate** between knots (peak `1.012`; `3` tasks briefly touch `1.00–1.012`), and only `2` tasks (`tron2_sf` 1 at `1.012`, `g1` 1 at `1.056`) briefly exceed `1.00` peak torque between knots. All four quadrupeds, Open-Beni, and TRON 2-WF show zero torque or PMSM gate violations.

**Full-corpus export (`489 / 489` = `100.0%` exported):** Under `--max-base-resid 0.65`, every single converged stunt clears the export gate (peak residual `0.6069 mg` on `l2/H2H_front720`) with zero clips excluded.

---

## 3. Evaluation Back-End & Parametric `v5` C-JIT Policy

Engine-level standalone ablations live in [`../anyto/BENCHMARK.md`](../anyto/BENCHMARK.md#6-parametric-c-jit-v5-vs-sx-vm-policy).
- Separating runtime numeric constants into `NLP.params` allows all 489 AnyFlip stunts to reuse a compact set of compiled block archetypes (`blk_*.so`, `-march=native`, size-tiered `-O2/-O1/-O0` for `8k–2.2M` ops) with direct `nlp_grad` injection. Combined with single-body `<= 4`-phase adaptive interior collocation (`solve_motion(..., adaptive_int=True)`), $O(N)$ `joint_momentum_fn`, local-FK `selfcol_fn`, and merged Simpson stage costs, total Stage-1 CPU time drops **`2.12×`** (`67,970.5 s → 32,037.3 s`) and wall time drops **`2.40×`** (`9,305.7 s → 3,879.7 s`) while reaching `489 / 489` (`100.0%`) strict `Solve_Succeeded` and `468 / 489` (`95.7%`) strict motion-quality pass rate.
- Set `ANYTO_JIT=0` to opt out cleanly to CasADi's multi-threaded SX VM with zero compiled NLP `.so` files. All compiled artifacts live strictly inside `outputs/anyto/cache/` (`bf_*.so` batched audit kernels are `14.2 MiB`).

---

## 4. Stage-2 DR BlinkMimic 2 Full-Suite Benchmark (8 Robots, 1× RTX 4090)

All 8 robots were trained from scratch on all `489` freshly exported Stage-1 clips with **BlinkMimic 2** (SuperMimic-based differentiable world-model BPTT) with **physics-derived action headroom (`A_LIM`)**, **active 4-quadrant PMSM voltage-speed clipping (`MOTOR_KNEE = 0.70`)**, **gimbal-collapsed non-adjacent intra-robot self-collision (`hops >= 3`)**, and **unified sim-to-real DR** (`0–20 ms` actuator-delay ring buffer, delay-Markovian `(a_t, a_{t-1})` world-model conditioning, `±10%` body mass/inertia, `±15%` PD gains, ground/robot friction) (`num_envs=4096`, `bf16` AMP, CUDA Graphs), using `select-best` (`best.pt`), deterministic GPU evaluation (`scripts/anyflip.sh eval`), and parallel float64 CPU MuJoCo + FP32 ONNX verification (`scripts/anyflip.sh web`).

All `274` saved 500-iteration DR checkpoints across the 8 robots were scanned (`anyflip_mimic_convergence.csv`, `convergence_summary.json`, `137,000` total run iterations / `120,500` recommended):

| Robot | Clips | `run_iters` (`rec`) | First 100% Strict | Converged Iter | Train Wall | Steady `it/s` | GPU Strict | CPU ONNX Strict | GPU–CPU Agree | Peak PMSM | Self-Pen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `l2w` | 104 | `14,000` (`14,000`) | `3,500` (`7.4m`) | `7,000` | `26m 21s` | `8.85` | **104/104** | **104/104** | **104/104** | `1.00` | `7.66 mm` |
| `l2` | 104 | `30,000` (`18,000`) | — (`100/104` pk) | `18,000` | `50m 49s` | `9.84` | `99/104` | `98/104` | `103/104` | `1.14` | `18.55 mm` |
| `as2w` | 104 | `16,000` (`14,500`) | `3,500` (`7.4m`) | `5,000` | `30m 08s` | `8.85` | **104/104** | **104/104** | **104/104** | `1.00` | `8.36 mm` |
| `as2` | 104 | `22,000` (`22,000`) | — (`102/104` pk) | `22,000` | `39m 34s` | `9.27` | `102/104` | `101/104` | `103/104` | `1.11` | `25.83 mm` |
| `beni` | 11 | `14,000` (`13,500`) | `13,000` (`21.3m`) | `13,500` | `23m 30s` | `9.93` | `10/11` | **11/11** | `10/11` | `0.60` | `0.00 mm` |
| `tron2_wf` | 9 | `9,000` (`8,000`) | `3,500` (`7.2m`) | `4,000` | `16m 35s` | `9.05` | **9/9** | **9/9** | **9/9** | `1.00` | `0.00 mm` |
| `tron2_sf` | 9 | `12,000` (`10,500`) | `4,500` (`8.6m`) | `6,500` | `21m 09s` | `9.46` | **9/9** | **9/9** | **9/9** | `1.07` | `17.78 mm` |
| `g1` | 44 | `20,000` (`20,000`) | `13,000` (`31.4m`) | `14,500` | `47m 10s` | `7.07` | **44/44** | **44/44** | **44/44** | `1.00` | `42.71 mm` |
| **Total** | **489** | **`137,000` (`120,500`)** | **`7.2–31.4m` (`6/8`)** | — | **`4h 15m 16s`** | — | **481/489 (98.4%)** | **480/489 (98.2%)** | **486/489 (99.4%)** | **≤1.14** | **≤42.71 mm** |

**Key observations:**
- **Cross-backend tracking:** Five of eight morphologies achieve **`100.0%` GPU + `100.0%` CPU FP32 ONNX + `100.0%` AGREE** (`l2w 104/104`, `as2w 104/104`, `tron2_wf 9/9`, `tron2_sf 9/9`, `g1 44/44`), and `beni` achieves **`11/11` (`100.0%`)** CPU ONNX (`10/11` GPU, borderline discrepancy on `stand_front360_twist180`). Across all `489` clips, BlinkMimic 2 reaches **`481 / 489` (`98.4%`)** GPU strict, **`480 / 489` (`98.2%`)** deterministic float64 CPU MuJoCo + FP32 ONNX Runtime strict (`max_abs_diff <= 4.20e-05`), and **`486 / 489` (`99.4%`)** GPU↔CPU pass/fail agreement in **`4h 15m 16s`** (`15,316 s` = `4.25 GPU-h`, peak VRAM `26.8 GiB` on G1 at `4,096` envs). Remaining failures are confined to hard multi-turn `540°–810°` point-foot flips on `l2` (`99/104` GPU, `98/104` CPU: `F2F_front720`, `F2H_front540`, `F2Q_front630`, `H2H_front720`, `Q2Q_front720`, plus CPU-only `H2H_right360`) and `as2` (`102/104` GPU, `101/104` CPU: `F2F_front720`, `H2H_front720`, plus CPU-only `Q2F_front810`). Browser WASM deploys block-quantized INT8 weights derived from these CPU-verified FP32 ONNX models.
- **Physical compliance:** Active 4-quadrant PMSM voltage-speed clipping holds peak PMSM `<= 1.00` on `5/8` robots (`l2w`, `as2w`, `beni 0.60`, `tron2_wf`, `g1`) and `1.074–1.139` on `tron2_sf`, `as2`, `l2` from brief passive impact overspeed (`max_tau_ratio = 1.00`), while gimbal-collapsed non-adjacent self-collision holds max penetration from `0.00 mm` (`beni`, `tron2_wf`) and `7.66–8.36 mm` (`l2w`, `as2w`) up to `42.71 mm` (`g1`).
- **External baselines (`outputs/baselines/tracking_summary.json`):** Refreshed open-loop PD replay across all `489` clips passes only `4 / 489` (`0.8%`) strict (`6 / 489` = `1.2%` completed: `l2 1/104`, `as2 3/104`; `0` strict on `l2w`, `as2w`, `g1`, `beni`, `tron2`). Asymmetric model-free PPO on the identical MuJoCo Warp environment (with separate `AdamW` actor/critic optimizers, physics-derived `A_LIM`, and `2,000`-iter fail-penalty warmup—corresponding to `196.6M` env steps on PPO vs. `20.5M` on BlinkMimic 2, and FP32 without CUDA Graphs) reaches `13 / 104` (`12.5%`, `1/35` flips, `0/36` twists/rolls) on L2-W at `243.0M` steps (`57.8 min` — `1.7×` steps and `2.3×` wall time of BlinkMimic 2's `best.pt`) and `2 / 44` (`4.5%`, `0/24` aerial stunts) on G1 at `148.0M` steps (`46.7 min` vs. BlinkMimic 2 `44/44` in `46.5 min`).

---

## 5. 16-Scenario Sim-to-Real Perturbation Robustness (7,824 CPU ONNX Rollouts)

Evaluated on deterministic float64 CPU MuJoCo FP32 ONNX (with exact `_pmsm_clip_ctrl_np` 4-quadrant PMSM clipping and full-`50 Hz` `stride=1` non-adjacent self-collision, matching `export_web.py` bit-for-bit) across all 8 DR-trained policies (`489` clips × `16` scenarios = `7,824` rollouts, stature-normalized strict gate, stored in [`../paper/figures/robustness_stats.json`](../paper/figures/robustness_stats.json)):

| Scenario | Perturbation | All Strict | All Completed | G1 Strict | L2-W Strict | TRON 2 Strict |
|---|---|---:|---:|---:|---:|---:|
| `nominal` | 0 ms delay, `μ = 1.0` | **480/489 (98.2%)** | 483/489 (98.8%) | 44/44 | 104/104 | 18/18 |
| `delay_5ms` | 5 ms actuator delay (ID) | 478/489 (97.8%) | 480/489 (98.2%) | 44/44 | 104/104 | 18/18 |
| `delay_10ms` | 10 ms actuator delay (ID) | 477/489 (97.5%) | 479/489 (98.0%) | 44/44 | 104/104 | 17/18 |
| `delay_15ms` | 15 ms actuator delay (ID) | 482/489 (98.6%) | 482/489 (98.6%) | 44/44 | 104/104 | 18/18 |
| `delay_20ms` | 20 ms actuator delay (ID) | **479/489 (98.0%)** | 479/489 (98.0%) | 44/44 | 104/104 | 16/18 |
| `delay_25ms` | 25 ms actuator delay (OOD) | **474/489 (96.9%)** | 478/489 (97.8%) | 42/44 | 103/104 | 18/18 |
| `mass_p10` | Body mass `+10%` | 472/489 (96.5%) | 478/489 (97.8%) | 44/44 | 104/104 | 18/18 |
| `mass_m10` | Body mass `-10%` | 479/489 (98.0%) | 483/489 (98.8%) | 44/44 | 104/104 | 18/18 |
| `pd_p15` | PD gains `+15%` | 479/489 (98.0%) | 480/489 (98.2%) | 44/44 | 104/104 | 18/18 |
| `pd_m15` | PD gains `-15%` | 479/489 (98.0%) | 481/489 (98.4%) | 44/44 | 104/104 | 18/18 |
| `sensor_noise` | Uniform IMU / encoder noise | 479/489 (98.0%) | 481/489 (98.4%) | 43/44 | 104/104 | 18/18 |
| `push_025` | Mid-clip velocity pushes (`+0.25 m/s` at 30%, `+0.20 m/s` at 65%) | 463/489 (94.7%) | 480/489 (98.2%) | 42/44 | 104/104 | 18/18 |
| `elliptic` | MuJoCo elliptic friction cone (OOD) | 462/489 (94.5%) | 473/489 (96.7%) | 44/44 | 104/104 | 18/18 |
| `fric_14` | High friction (`μ = 1.4`) | 468/489 (95.7%) | 479/489 (98.0%) | 42/44 | 104/104 | 17/18 |
| `fric_05` | Low friction (`μ = 0.5`) | 404/489 (82.6%) | 420/489 (85.9%) | 36/44 | 99/104 | 11/18 |
| `combined` | 7-axis simultaneous stress (`μ=0.8`, `+5%` mass, `-10%` PD, noise, `10 ms`, push, elliptic) | **429/489 (87.7%)** | **473/489 (96.7%)** | 43/44 | 103/104 | 18/18 |

---

## 6. Reproduce

```bash
# Stage 1: TO for all 8 robots (12 workers, at most 5 concurrent G1 solves), cold cache
scripts/anyflip.sh to --robot g1 beni tron2_wf tron2_sf l2w as2w l2 as2 \
  --out 'outputs/anyflip/to/{robot}' --workers 12 --cap g1=5
for r in g1 beni tron2_wf tron2_sf l2w as2w l2 as2; do
  scripts/anyflip.sh verify outputs/anyflip/to/$r --robot $r        # 250 Hz MuJoCo audit
  scripts/anyflip.sh export --robot $r --to outputs/anyflip/to/$r   # -> outputs/anyflip/motions/<robot>/
done

# Stage 2: per-robot DR BlinkMimic 2 training (uses mimic.iterations), GPU eval, CPU MuJoCo + ONNX export/verification
for r in g1 beni tron2_wf tron2_sf l2w as2w l2 as2; do
  scripts/anyflip.sh train --robot $r
  scripts/anyflip.sh eval  --robot $r
  scripts/anyflip.sh web   --run outputs/anyflip/mimic/$r
done
```

Keep the TO sweep at or below 12 workers with `--cap g1=5` on a 60 GiB host (`32.4 GiB` peak usage).
