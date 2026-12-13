<div align="center">

<img src="web/src/anymotion.svg" alt="AnyMotion Logo" width="76" height="76" />

# AnyMotion

**One Declarative Trajectory Optimizer for Cross-Morphology Acrobatics and Multi-Body Tasks**

<p>
  <a href="https://fan-ziqi.github.io/anymotion/"><b>Live Demo</b></a> ·
  <a href="https://github.com/fan-ziqi/anymotion/releases/latest/download/paper.pdf"><b>Paper (PDF)</b></a> ·
  <a href="anyto/README.md">AnyTO</a> ·
  <a href="anyflip/README.md">AnyFlip</a> ·
  <a href="anytask/README.md">AnyTask</a>
</p>
<br />

<a href="https://fan-ziqi.github.io/anymotion/">
  <img src="docs/anymotion_hero.png" alt="AnyMotion: AnyTO, AnyFlip, and AnyTask showcase" width="100%" />
</a>

</div>

---

**AnyMotion** is a flat-root monorepo of three Python packages sharing **one unified symbolic trajectory-optimization compiler** (`anyto.unified`) and **one unified Stage-2 closed-loop paradigm** (**BlinkMimic 2**, built on **SuperMimic** differentiable world-model BPTT):

- **[AnyTO](anyto/README.md)**: a standalone, robot-agnostic $\mathbb{R}^3 \times \mathrm{SO}(3)$ multi-body, multi-contact TO engine in pure Python + CasADi, with a typed declarative IR (`MotionSpec`), universal Froude-nondimensionalized cost (`DimensionlessCostCfg()`), fourth-order body-frame Magnus $\mathrm{SO}(3)$ integration, wheel/rounded-hand contact-patch rolling moments, adaptive interior envelope collocation, parametric runtime block compilation (`NLP.params` + `v5` auto-JIT), and exact sagittal mirror subspace reduction.
- **[AnyFlip](anyflip/README.md)**: declarative cross-morphology flat-ground acrobatics for 8 robots (6–29 DoF, 489 stunts), followed by 6-DoF free-flight projection, BlinkMimic 2 axisymmetric world-model BPTT tracking, and browser ONNX deployment.
- **[AnyTask](anytask/README.md)**: cold-start 3D parkour, apparatus gymnastics, and coupled multi-body tasks (15 tasks up to 58 DoF) compiled through the exact same `anyto.unified` IR and tracked with the same BlinkMimic 2 differentiable world-model BPTT paradigm.

All three come with an [interactive Three.js + MuJoCo WebAssembly portal](https://fan-ziqi.github.io/anymotion/) and one unified LaTeX manuscript ([`paper/main.tex`](paper/main.tex)).

## Architecture

```text
                       assets/<robot>/robot.json   (single source of truth: MJCF, limits, contacts)
                                     │
                                     ▼
                ┌────────────────────────────────────────────────┐
                │  anyto/  Unified R^3 x SO(3) TO Compiler       │   no robot-, task- or ML-specific code
                │  MotionSpec + Froude DimensionlessCostCfg()    │
                └────────────────────────────────────────────────┘
                           ▲                        ▲
                           │ imports                │ imports
           ┌───────────────┴────────────┐  ┌────────┴────────────────────────────┐
           │ anyflip/                   │  │ anytask/                            │
           │ 3-word stunt grammar,      │  │ 15 cold-start 3D tasks, SDF arenas, │
           │ 6-DoF flight proj.,        │  │ multi-body coupling, BlinkMimic 2   │
           │ BlinkMimic 2 WM BPTT, ONNX │  │ full-scene WM BPTT & CPU ONNX audit │
           └────────────────────────────┘  └─────────────────────────────────────┘
                           │                        │
                           └───────────┬────────────┘
                                       ▼
                        web/   unified static portal (#anyto · #anyflip · #anytask)
```

The dependency graph is strictly one-way: `anyto <- {anyflip, anytask}`. `anyto` never imports `anyflip`, `anytask`, `torch`, or `mjlab`, and `anyflip` and `anytask` never import each other. [`tests/test_boundaries.py`](tests/test_boundaries.py) enforces this automatically.

## Packages at a Glance

| Package | Scope | Headline results | Benchmarks | Paper |
|---|---|---|---|---|
| **[`anyto/`](anyto/README.md)** | Unified symbolic $\mathbb{R}^3 \times \mathrm{SO}(3)$ TO compiler (`MotionSpec` + frozen `DimensionlessCostCfg()`), 4th-order Magnus, adaptive interior, parametric `v5` auto-JIT, smooth SDFs, IPOPT | Compiles all `504 / 504` tasks with `n_custom_constraints = 0`; batched C RNEA in `1.03 µs`/call and 10-param CRBA in `1.07 µs`/call (G1); vectorized hot paths (`sample_coupled_250hz` `36.7–45.7×`, `export` `26.2–28.4×`, `dense_check` `9.6×`); `28` SymPy proofs, `33` Hypothesis suites & bilateral canary tests (`168` tests) | [`anyto/BENCHMARK.md`](anyto/BENCHMARK.md) | [`paper/main.tex`](paper/main.tex) (Sec. 3) |
| **[`anyflip/`](anyflip/README.md)** | Flat-ground acrobatics on 8 robots (quadrupeds, wheeled quadrupeds, bipeds, humanoid) | **`489 / 489` (`100.0%`)** cold-start `Solve_Succeeded` in `8.9 CPU-h` (`64.7 min` wall-clock on 12 workers, `2.12×` CPU speedup; **`468 / 489` = `95.7%`** strict quality gate; zero PMSM `>1.05` violations; **`489 / 489` = `100%`** exported); Stage-2 from-scratch BlinkMimic 2 with 4-quadrant PMSM clipping & gimbal-collapsed self-collision: **`481 / 489` (`98.4%`)** GPU / **`480 / 489` (`98.2%`)** pure CPU FP32 ONNX strict (**`486 / 489` = `99.4%`** agreement; `5/8` robots at `100%` GPU & CPU; `4.25 GPU-h`; `97.8%` at `5 ms` delay, `98.0%` at `20 ms`, `96.9%` at `25 ms` OOD, `94.5%` elliptic, `87.7%` strict / `96.7%` completed under 7-axis combined stress across `7,824` rollouts) | [`anyflip/BENCHMARK.md`](anyflip/BENCHMARK.md) | [`paper/main.tex`](paper/main.tex) (Sec. 4) |
| **[`anytask/`](anytask/README.md)** | 6 parkour, 6 apparatus, 3 coupled multi-body tasks + BlinkMimic 2 3D-arena WM BPTT | **`15 / 15` (`100%`)** cold-start TO converged (`13` `Solve_Succeeded` + `2` `Solved_To_Acceptable_Level` on `trapeze` & `vault` seg. 2, `8.6 h` total CPU, all `15` audited at 250 Hz & visually verified, up to `58 DoF`, solved 3-$\mu$ sweep); `15 / 15` from-scratch BlinkMimic 2 policies in `10.60 GPU-h` under 4-quadrant PMSM clipping, gimbal-collapsed self-collision, RMS-weighted kinematic pivot ID, native implicit `mjEQ_CONNECT` bilateral grips & generic `prop_latches`: **`14 / 15`** GPU / **`13 / 15`** CPU FP32 ONNX at `100%` (`vault`, `twinbar`, and 58-DoF `trapeze` [`90.6%` DR] all `100%`), **`103 / 135` (`76.3%`)** 9-axis CPU DR, **`12 / 15`** elliptic & **`12 / 15`** 7-axis combined | [`anytask/BENCHMARK.md`](anytask/BENCHMARK.md) | [`paper/main.tex`](paper/main.tex) (Sec. 5) |

All benchmarks run on one workstation: AMD Ryzen 9 9950X (16 cores / 32 threads), 60 GiB RAM, one NVIDIA RTX 4090, Ubuntu 22.04.5, Python 3.13.15, CasADi 3.8.2, IPOPT 3.14.19 with MUMPS 5.8.2.

## Setup

```bash
uv sync                       # Python 3.13 environment in .venv/
scripts/fetch_web_vendor.sh   # three.js / mujoco-wasm / onnxruntime-web into web/vendor/ (portal only)
```

## Quickstart

```bash
# 1. AnyTO: zero-asset examples and the CPU benchmark suite
scripts/anyto.sh demo                                    # pendulum swing-up, monoped jump, coupled toss
scripts/anyto.sh bench                                   # -> outputs/anyto/bench/

# 2. AnyFlip: TO -> 6-DoF projection export -> BlinkMimic 2 WM BPTT -> CPU MuJoCo + ONNX web export
scripts/anyflip.sh to     --robot l2w --ids Q2Q_back360 --out outputs/anyflip/to/l2w
scripts/anyflip.sh export --robot l2w --to outputs/anyflip/to/l2w   # -> outputs/anyflip/motions/l2w/
scripts/anyflip.sh train  --robot l2w                    # -> outputs/anyflip/mimic/l2w/ (uses mimic.iterations)
scripts/anyflip.sh web    --run outputs/anyflip/mimic/l2w

# 3. AnyTask: 3D parkour, apparatus, coupled multi-body TO, sweeps, and BlinkMimic 2 WM BPTT
scripts/anytask.sh list                                  # all 15 tasks across 3 domains
scripts/anytask.sh run twinbar                           # -> outputs/anytask/tasks/apparatus/twinbar/
scripts/anytask.sh sweep poles --param friction --values 0.75,0.85,0.95 --solve
scripts/anytask.sh mimic wallflip webster poles          # BlinkMimic 2 3D-arena WM BPTT -> outputs/anytask/mimic/

# 4. Web portal & Paper
scripts/web.sh build                                     # -> outputs/web/site/
scripts/web.sh serve 8782                                # http://localhost:8782
scripts/paper.sh                                         # -> paper/build/main.pdf

# 5. Verification suite: SymPy proofs, Hypothesis properties, 504-task unified compiler & boundary checks
.venv/bin/python -m unittest discover -s tests -p "test_*.py"
```

## Agent Skill

AnyMotion ships a reusable [Agent Skill](skills/anymotion/SKILL.md) under [`skills/anymotion/`](skills/anymotion/) so coding agents (Claude Code, Codex, Antigravity, Cursor, etc.) can author, solve, audit, export, and render brand-new whole-body trajectories from scratch using `anyto.unified` (`MotionSpec`), co-located 3D SDF apparatus primitives, and MuJoCo verification. Point your agent to `skills/anymotion/SKILL.md` (or symlink/install `skills/anymotion` into your agent's skill directory).

## Repository Layout

| Path | Contents |
|---|---|
| [`anyto/`](anyto/README.md) | Unified TO engine: `unified/{spec,compiler}`, `dynamics`, `nlp`, `collocation`, `math`, `robot`, `ik`, `audit`, `refine`, `viz`, `bench/`, `examples/` |
| [`anyflip/`](anyflip/README.md) | Stunt compiler (`to/`), per-robot overlays (`configs/`), BlinkMimic 2 world-model BPTT and ONNX export (`mimic/`) |
| [`anytask/`](anytask/README.md) | 15 3D tasks (`tasks/{parkour,apparatus,multibody}/`), SDF + MJCF primitives (`apparatus/`), BlinkMimic 2 full-scene WM BPTT & CPU audit (`mimic/`) |
| [`skills/`](skills/anymotion/SKILL.md) | Agent Skill (`skills/anymotion/`): `SKILL.md` plus `MotionSpec` API and robot/task-pattern references for synthesizing new trajectories |
| [`assets/`](assets/) | Robot descriptors (`assets/<robot>/robot.json`), MJCF models, and meshes for all 8 robots |
| [`web/`](web/) | Static portal builder (`build.py`, `builders/`, `render.py`) and Three.js + MuJoCo WASM viewer (`src/`) |
| [`paper/`](paper/) | Unified AnyMotion arXiv manuscript (`main.tex`), bibliography (`refs.bib`), and CPU figure/table generators (`figures/scripts/`) |
| [`scripts/`](scripts/) | CLI entrypoints: `anyto.sh`, `anyflip.sh`, `anytask.sh`, `web.sh`, `paper.sh`, `fetch_web_vendor.sh` |
| [`tests/`](tests/) | `test_invariants.py` (SymPy), `test_properties.py` (Hypothesis), `test_unified_to.py` (504-task compiler), `test_boundaries.py`, package tests |

All generated files go under `outputs/` (git-ignored), including the C-JIT cache `outputs/anyto/cache/`. Nothing is written to `~/.cache`.

## Design Rules

- **One-way dependencies:** `anyto <- {anyflip, anytask}`; no imports between `anyflip` and `anytask`.
- **One hardware description per robot:** `assets/<robot>/robot.json` holds hardware facts; `anyflip/configs/<robot>.json` only adds simulation, training budget (`mimic.iterations`), and stunt lists via `"extends"`.
- **One unified Stage-1 compiler and one Stage-2 paradigm:** all 504 tasks compile via `anyto.unified.compile_motion` with `DimensionlessCostCfg()` and `n_custom_constraints = 0`, and both AnyFlip and AnyTask track references using BlinkMimic 2 (SuperMimic-based differentiable world-model BPTT).
- **Formal checks & reproducible benchmarks:** SymPy proofs and Hypothesis property tests guard the math and dynamics kernels; every number in a `BENCHMARK.md` comes with the command that produced it.

## References & Acknowledgements

AnyMotion builds on and draws inspiration from the following open-source projects and research works:

- **Stage-1 Dynamics, Optimization & Geometry Audit:**
  - [CasADi](https://github.com/casadi/casadi) & [IPOPT](https://github.com/coin-or/Ipopt) — symbolic automatic differentiation and sparse interior-point NLP solver powering `anyto`.
  - [Pinocchio](https://github.com/stack-of-tasks/pinocchio) — rigid-body dynamics reference, external Stage-1 benchmark baseline, and 10-parameter spatial-inertia CRBA inspiration.
  - [roto](https://github.com/qiayuanl/roto) (Qiayuan Liao) — whole-trajectory MuJoCo SQP collision refinement and kinematic-tree / visual-mesh / contact / provenance audit inspiration for `anyto/refine.py` and `anyto/audit.py`.
  - [SymPy](https://github.com/sympy/sympy) & [Hypothesis](https://github.com/HypothesisWorks/hypothesis) — machine-checked algebraic invariant proofs and property-based testing.
- **Stage-2 Differentiable World-Model Tracking & Simulation:**
  - [SuperMimic](https://github.com/HybridRobotics/supermimic) — differentiable world-model whole-body tracking foundation.
  - [BlinkMimic 2](https://github.com/jyl681/blinkmimic2) — fast SuperMimic-based differentiable world-model BPTT tracker extended across `anyflip/mimic/` and `anytask/mimic/` (upstream lineage: [BlinkMimic](https://github.com/fuyichen0725/blinkmimic), [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed), and [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack); see [`anyflip/mimic/THIRD_PARTY_NOTICES.md`](anyflip/mimic/THIRD_PARTY_NOTICES.md)).
  - [mjlab](https://github.com/mujocolab/mjlab), [MuJoCo](https://github.com/google-deepmind/mujoco), and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) — GPU-accelerated simulation, exact geometry queries (`mj_geomDistance`), and browser WebAssembly playback.
  - [rsl_rl](https://github.com/leggedrobotics/rsl_rl) — model-free PPO tracking baseline.
- **Community:** We thank all members of [miao-org](https://github.com/miao-org), an independent community of leading robotics researchers and engineers, for their help.

## Citation

Preprint submitted to arXiv (`cs.RO`, public ID pending announcement); the identical compiled PDF is attached to the [latest release](https://github.com/fan-ziqi/anymotion/releases/latest/download/paper.pdf).

```bibtex
@misc{fan2026anymotion,
  title  = {AnyMotion: One Declarative Trajectory Optimizer for Cross-Morphology Acrobatics and Multi-Body Tasks},
  author = {Fan, Ziqi},
  year   = {2026},
  url    = {https://fan-ziqi.github.io/anymotion/}
}
```

## License

[Apache-2.0](LICENSE).
