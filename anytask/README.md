# AnyTask

**Cold-start whole-body trajectory optimization and BlinkMimic 2 differentiable world-model tracking for 3D parkour, apparatus gymnastics, and coupled multi-body motion, built directly on `anyto.unified`.**

Part of [AnyMotion](../README.md) · built on [`anyto`](../anyto/README.md) · [Benchmarks](BENCHMARK.md) · [Paper](../paper/main.tex) · [Live demo](https://fan-ziqi.github.io/anymotion/#anytask)

Every task starts from scratch (no motion capture, no reference trajectory). Each arena is built from provably conservative smooth signed-distance primitives co-located with matching MuJoCo XML geometry, lowered via `build_motion_spec()` into `anyto.unified.compile_motion()` with the universal Froude `DimensionlessCostCfg()` and `n_custom_constraints = 0`, audited at 250 Hz, and tracked in closed loop using the same **BlinkMimic 2** (SuperMimic-based differentiable world-model BPTT) Stage-2 paradigm as AnyFlip. `anytask` imports only `anyto`, never `anyflip`.

## Tasks (15 across 3 domains)

| Domain | Task | Description | Robot |
|---|---|---|---|
| **Parkour** | `poles` | Plum-blossom poles parkour (plus solved 3-$\mu$ friction sweep) | `g1` |
| | `climb` | 8° overhanging bouldering dyno | `g1` |
| | `wallbounce` | Four-kick chimney wall-bounce | `g1` |
| | `wallflip` | Two-step wall-kick backflip | `g1` |
| | `webster` | One-leg-takeoff Webster front flip | `g1` |
| | `vault` | Three-wall parkour vault (27 phases, 3 staged NLPs) | `g1` |
| **Apparatus** | `twinbar` | Twin high-bar Kovacs release, re-grasp & dismount | `g1` |
| | `thomas` | Periodic Thomas flair | `g1` |
| | `diving` | 10 m platform diving (4.95 total 3D revolutions) | `g1` |
| | `ladder` | Periodic inverted four-limb ladder climb | `g1` |
| | `spiderman` | Unilateral tension-only pendulum web-swing | `g1` |
| | `halfpipe` | 360° wheeled vertical loop-the-loop, gap jump & backflip | `l2w` |
| **Coupled multi-body** | `tosscatch` | G1 + Open-Beni 1080° toss-and-catch | `g1`, `beni` |
| | `hookladder` | Three-story firefighter pompier hook-ladder (passive 6-DoF ladder) | `g1` + ladder |
| | `trapeze` | Dual-G1 flying trapeze (58 actuated DoF) | `g1` × 2 |

The registry in [`registry.py`](registry.py) is the source of truth for names, domains, and output folders.

## Package Layout

| Path | Role |
|---|---|
| `tasks/{parkour,apparatus,multibody}/` | One module per task, exposing `build_motion_spec()` and `run_extension(...)` compiled through `anyto.unified` |
| `apparatus/primitives.py` | Conservative smooth SDF primitives paired with matching MuJoCo `to_xml()` geometry |
| `apparatus/builder.py` | Shared unified-compiler helpers, 250 Hz physics audit, and studio rendering pipeline |
| `apparatus/coupling.py` | Newton's-third-law action-reaction constraints and 250 Hz coupling residual audits |
| `robots.py` | `ApparatusRobot`: loads `assets/<robot>/robot.json` directly (gym limits, hand collision spheres, foot frames) |
| `mimic/wm.py` | BlinkMimic 2 differentiable full-scene world-model BPTT components (`DiffFK`, residual `WorldModel`, `Policy`, `Critic`, `SceneMDP`, `MuonAdam`) |
| `mimic/sim.py` | Batched MuJoCo-Warp 3D arena simulator with `MjSpec` BVH hold/rung compilation, 4-quadrant PMSM clipping (`MOTOR_KNEE=0.7`), non-adjacent self-collision (`hops >= 3`), full-command delay ring (`0–20 ms`), native implicit `mjEQ_CONNECT` bilateral grips (`dt=5 ms × 4`, substep-rate latching), unilateral Galilean-invariant tethers, and unified DR (`±10%` mass, `±15%` PD) |
| `mimic/track.py` | Unified Stage-2 BlinkMimic 2 differentiable world-model BPTT trainer (`hist=4`, physics-derived `_auto_horizon` in `[32, 64]`, multi-scale grip-approach reward, 5-bin frontier lookback, `bad`-transition replay masking) and independent held-out DR evaluator |
| `mimic/reference.py` | 250 Hz TO -> 50 Hz full-scene MuJoCo reference builder with universal RMS-weighted ridge least-squares kinematic pivot identification, `0.25 m/s` kinematic no-slip segmentation + 3-frame glitch filter, generic `prop_latches` (mechanically hooked props), and high-ledge `_edge_hook_cone` grasping on `vault` (`0.58 m`/`0.88 m` walls pure unilateral contact) |
| `mimic/export_web.py` | Standalone FP32 ONNX + stripped mesh-free MuJoCo XML exporter (`pmsm_clip: true`, `mjEQ_CONNECT` equality constraints) and pure-CPU tracking, PMSM, and self-collision verifier |
| `mimic/eval_dr.py` | Reproducible 9-axis + elliptic-cone + combined CPU FP32 ONNX DR stress evaluator (`outputs/anytask/benchmarks/anytask_dr_eval.json`) |
| `registry.py`, `cli.py` | Task catalog and the `python -m anytask` command line |

## Usage

```bash
scripts/anytask.sh list                                                         # tasks grouped by domain
scripts/anytask.sh run twinbar                                                  # -> outputs/anytask/tasks/apparatus/twinbar/
scripts/anytask.sh run trapeze --render-only                                    # re-render from a saved solution
scripts/anytask.sh parkour                                                      # every task in a domain (parkour | apparatus | multibody)
scripts/anytask.sh all                                                          # all 15 tasks
scripts/anytask.sh sweep poles --param friction --values 0.75,0.85,0.95 --solve # solved 3-mu friction sweep
scripts/anytask.sh mimic wallflip webster poles                                 # BlinkMimic 2 WM BPTT -> outputs/anytask/mimic/<task>/
.venv/bin/python -m anytask.mimic.export_web wallflip                           # FP32 ONNX + CPU MuJoCo PMSM/self-col audit
```

Common flags: `--out DIR`, `--max-iter N`, `--fps N`, `--quiet`.

## Benchmarks

Per-task unified-compiler TO solve times (**`15 / 15` (`100%`) converged cold**: `13` `Solve_Succeeded` + `2` `Solved_To_Acceptable_Level` on `trapeze` and `vault` seg. 2, `8.6 h` total end-to-end CPU, all `15 / 15` audited at 250 Hz & visually verified), solved 3-$\mu$ `poles` friction sweep (frozen-geometry mesh, `1.28 mm` self-penetration at $\mu=0.85$), and full 15-task from-scratch Stage-2 BlinkMimic 2 world-model BPTT results under 4-quadrant PMSM clipping, gimbal-collapsed non-adjacent self-collision, RMS-weighted kinematic pivot identification, native implicit `mjEQ_CONNECT` bilateral grips, generic `prop_latches`, and full-command delay ring (**`14 / 15`** GPU and **`13 / 15`** CPU FP32 ONNX at `100%` in `10.60 GPU-h`, including `vault` [`56.2%` DR], `twinbar`, and 58-DoF dual-humanoid `trapeze` [`90.6%` DR]; **`103 / 135` (`76.3%`)** 9-axis CPU DR, **`12 / 15`** elliptic & **`12 / 15`** 7-axis combined), with hardware details and reproduction commands, are in **[`BENCHMARK.md`](BENCHMARK.md)**. Engine-level kinematics, dynamics, and solver benchmarks are in [`../anyto/BENCHMARK.md`](../anyto/BENCHMARK.md).
