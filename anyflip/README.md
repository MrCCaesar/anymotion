# AnyFlip

**Declarative cross-morphology flat-ground acrobatics: one `(start, action, end)` triple compiles via `anyto.unified` into a dynamically feasible stunt, then into a BlinkMimic 2 world-model policy and browser demo.**

Part of [AnyMotion](../README.md) · built on [`anyto`](../anyto/README.md) · [Benchmarks](BENCHMARK.md) · [Paper](../paper/main.tex) · [Live demo](https://fan-ziqi.github.io/anymotion/#anyflip)

## Highlights

| | |
|---|---|
| **Coverage** | 8 robots, 6–29 DoF, 489 stunts: front/back flips up to 810°, side rolls, twisting flips, yaw jumps, stance transitions, handstands |
| **Stage 1: Unified TO** | **`489 / 489` (`100.0%`)** cold-start `Solve_Succeeded` in `8.90 CPU-h` (`32,037.3 s` CPU / `64.7 min` wall on 12 workers, `2.12×` faster CPU than the pre-parametric baseline; **`468 / 489` = `95.7%`** strict quality gate; zero PMSM `>1.05` violations; **`489 / 489` = `100%`** exported via `--max-base-resid 0.65`), compiled via `anyto.unified` with frozen gentle Froude `DimensionlessCostCfg()`, parametric `v5` auto-JIT (`NLP.params`), single-body `<= 4`-phase adaptive interior collocation + coarse-only airborne `ballistic_cost`, `roll_box`-scoped wheel braking, upright landing knee cushions, twist/pitch `sym_scale=25`, pure-axis `SpinGoal`, phase-interpolated `q_nom_override`, and `n_custom_constraints = 0` (`236 / 489` auto-projected onto exact sagittal mirror subspace) |
| **Stage 2: BlinkMimic 2** | SuperMimic-based delay-Markovian differentiable world-model BPTT trained from scratch on all `489` clips with axisymmetric wheel embedding, physics-derived action headroom (`A_LIM`), active 4-quadrant PMSM clipping, gimbal-collapsed non-adjacent self-collision, and unified DR (`0–20 ms` delay, `±10%` mass, `±15%` PD): **`481 / 489` (`98.4%`)** GPU and **`480 / 489` (`98.2%`)** pure CPU FP32 ONNX strict tracking (**`486 / 489` = `99.4%`** exact agreement; `5/8` robots at `100.0%` GPU & CPU ONNX, `beni` `11/11` CPU), `97.8%` at `5 ms` delay, `98.0%` at `20 ms`, `96.9%` at `25 ms` OOD, `94.5%` elliptic, and `87.7%` strict (`96.7%` completed) under 7-axis combined stress (`4 h 15 min` total on 1× RTX 4090) |
| **Deployment** | Parallel CPU MuJoCo + ONNX Runtime verification (stature-normalized strict metrics, closed-loop PMSM & self-collision audits) and in-browser MuJoCo WebAssembly replay |

## Robots

| Robot | Type | DoF | Stunts | Start / end stances |
|---|---|---:|---:|---|
| `l2`, `as2` | Quadruped | 12 | 104 each | `Q` (quadruped), `H` (hind-leg stand), `F` (front-leg handstand) |
| `l2w`, `as2w` | Wheeled quadruped | 16 | 104 each | `Q`, `H`, `F` |
| `tron2_sf`, `tron2_wf` | Biped (sole feet / wheel feet) | 10 | 9 each | `stand` |
| `beni` | Small wheel-biped | 6 | 11 | `stand` |
| `g1` | Humanoid | 29 | 44 | `stand`, `all4`, `handstand` (hemispherical hands `r = 0.04 m`) |

Hardware facts (MJCF, limits, contacts) come from `assets/<robot>/robot.json`. Each `configs/<robot>.json` only adds simulation settings, the converged training budget `mimic.iterations`, and the stunt list via `"extends"`.

## Pipeline

```text
configs/<robot>.json targets   ("Q2Q_back360" = start Q, pitch back one turn, end Q)
        │  to/tasks.py         parse (start, action, end) -> phases, spin bounds, contact schedule
        ▼  to/unified.py       lower directly to anyto.unified.MotionSpec (mirror subspace when symmetric)
to/solve.py, to/run.py         batch IPOPT via compile_motion() + vectorized 4th-order Magnus export
        ▼  to/verify.py        250 Hz batched C-JIT + MuJoCo physics audit
mimic/scripts/export_motions.py   exact 6-DoF CoM & SU(2) free-flight projection -> 50 Hz .npz clips
        ▼  mimic/rl/           BlinkMimic 2 (SuperMimic-based) world-model BPTT with axisymmetric wheels & DR
mimic/scripts/eval.py          GPU strict evaluation, checkpoint averaging, PMSM & self-collision audits
        ▼
mimic/scripts/export_web.py    parallel CPU MuJoCo + FP32 ONNX verification and browser export
```

Actions in a target's `middle` field are `pitch` (front/back), `roll` (left/right), `twist` (pitch with a 180° yaw), `jump` (optional yaw 0/180/360°), and `none` (a pure stance transition), with `winding` adding full extra turns.

## Usage

```bash
# Stage 1: trajectory optimization -> audit -> 6-DoF flight-projected export
scripts/anyflip.sh to     --robot l2w --ids Q2Q_back360 --out outputs/anyflip/to/l2w
scripts/anyflip.sh to     --robot l2w as2w --out 'outputs/anyflip/to/{robot}' --workers 12   # all stunts
scripts/anyflip.sh verify outputs/anyflip/to/l2w --robot l2w
scripts/anyflip.sh export --robot l2w --to outputs/anyflip/to/l2w        # -> outputs/anyflip/motions/l2w/

# Stage 2: BlinkMimic 2 training (default budget = mimic.iterations), evaluate, export for the web
scripts/anyflip.sh train  --robot l2w                                    # -> outputs/anyflip/mimic/l2w/
scripts/anyflip.sh train  --robot l2 --early_stop_patience 2000          # optional online early stop
scripts/anyflip.sh eval   --robot l2w
scripts/anyflip.sh web    --run outputs/anyflip/mimic/l2w
scripts/anyflip.sh video  --robot l2w --clips Q2Q_back360
```

**Training budget.** `train` reads `mimic.iterations` from `configs/<robot>.json` when `--iterations` is not given (and supports lossless `--resume` plus strict-metric `select-best` -> `best.pt`). The single-provenance `v0.1.0` benchmark swept `137,000` total iterations from scratch across all `489` clips (`274` saved 500-iteration checkpoints; recommended `120,500` iterations: `l2w 14,000`, `l2 18,000`, `as2w 14,500`, `as2 22,000`, `beni 13,500`, `tron2_wf 8,000`, `tron2_sf 10,500`, `g1 20,000`).

## Benchmarks

Full tables, 16-scenario sim-to-real robustness results (`7,824` rollouts including 7-axis combined stress), and reproduction steps: **[`BENCHMARK.md`](BENCHMARK.md)**. Per-task and per-clip CSV/JSON records are published as GitHub Release assets (staged under `outputs/anyflip/benchmarks/`). Engine-level benchmarks are in [`../anyto/BENCHMARK.md`](../anyto/BENCHMARK.md), and tracker details are in [`mimic/README.md`](mimic/README.md).

| Stage | Result (Ryzen 9 9950X, 1× RTX 4090) |
|---|---|
| Stage-1 TO, 489 tasks (parametric `v5` auto-JIT + adaptive interior) | **`489 / 489` (`100.0%`)** `Solve_Succeeded` in `8.90 CPU-h` (`32,037.3 s` CPU / `64.7 min` wall on 12 workers, `2.12×` CPU speedup), **`468 / 489` (`95.7%`)** pass strict quality gate, zero PMSM `>1.05`, **`489 / 489`** exported |
| Verify + export | `3.5 s` + `8.5 s` |
| Stage-2 DR BlinkMimic 2, 8 robots, sequential (all `489` clips from scratch) | `4 h 15 min 16 s` (`15,316 s`, `137,000` run iters), peak VRAM `26.8 GiB` (G1, `4,096` envs) |
| Strict closed-loop success | **`481 / 489` (`98.4%`)** GPU and **`480 / 489` (`98.2%`)** pure CPU FP32 ONNX (**`486 / 489` = `99.4%`** agreement; `5/8` robots at `100%` GPU & CPU); `97.8%` at `5 ms`, `98.0%` at `20 ms`, `96.9%` at `25 ms` OOD, `87.7%` strict (`96.7%` completed) on 7-axis combined stress |

## License

The repository is Apache-2.0 ([`../LICENSE`](../LICENSE)). The BlinkMimic 2 / SuperMimic world-model tracker in `mimic/` builds on MIT-licensed third-party code; see [`mimic/LICENSE`](mimic/LICENSE) and [`mimic/THIRD_PARTY_NOTICES.md`](mimic/THIRD_PARTY_NOTICES.md).
