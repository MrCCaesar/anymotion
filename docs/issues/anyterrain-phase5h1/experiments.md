# Phase 5H.1 evidence | 2026-12-25

Original archive outputs/experiment-evidence.zip, members outputs/anyterrain/phase5/work-g/{kfh0,kfhy0,kfhf0}.npz. These are the last rough Walk, Stable and Free iterates. Prior diagnostics in ../anyterrain-tron2-sf-analysis/experiments.md. Mesh 130 intervals at 8.2, 8.4 and 8.1 s. Same robot, seed-9 rough, Section 12. Work directory outputs/anyterrain/phase5h1/work. Single CPU thread per solve, ANYTO_JIT=0.

- Checked six existing stair/ramp meshes with the verify CLI in isolated copies. [Every old field unchanged](regression.json).
- wa started from kfh0. Added 185 constraints at near-ground positions identified on an 8x grid for all spheres and sampled capsule axes. With original five-knot vertical complementarity and an extra 2000 state regularization weight, after 45 iterations penetration fell from 1.116 to 0.200 mm, endpoint error to 3.50 micrometres. Rejected. Investigate shorter weight support and a separate relinearization / warm restart.
- wb started from kfh0 with three rather than five vertical weights, retaining the full horizontal complementarity stencil. Solve_Succeeded after 51 iterations. All checks passed, peak loaded gap 0.843 mm. wc kept five weights, restarted from wa with changed slack initialization and a smaller state penalty. It also passed after another 54 iterations. The wider stencil did not make the course infeasible.
- Compare the three-weight single solve via the public CLI with a direct five-weight retry using the changed slack initialization. Use fresh output paths and the original failed meshes as initializations.

## Production runs

The direct five-weight comparison with changed slack initialization hit 110 iterations on all three seeds. Walk passed the numerical audit but was unconverged. Stable and Free failed friction. None were published. This comparison changes both coupling and initialization and does not isolate a single cause.

With three vertical weights, standard IPOPT settings and 2070 total warm-state penalty, the public solve CLI returned Solve_Succeeded on all three first attempts. No mesh growth, duration change, added force points or post-processing was needed. [Full metrics, inputs, seed hashes and solver history](results.json).

| Style | Iterations | Added clearance rows | Previous penetration mm | New penetration mm | Force residual % | Moment residual % | Loaded gap mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Walk | 51 | 185 | 1.116 | 0 | 1.346 | 0.587 | 0.843 |
| Stable | 56 | 183 | 1.072 | 0 | 1.257 | 0.558 | 0.852 |
| Free | 52 | 186 | 1.118 | 0 | 1.364 | 0.610 | 0.843 |

- Repeated verification using the CLI gave identical fields at 1 kHz. All 8,320 support intervals per trajectory passed. An independent repeat with 16,640 cells per trajectory gave the same minimum of one foot and no uncertified cells. No flight even for Free. Max off-surface force bound below 0.114 N versus a 5.2476633 N threshold.
- Evaluated new constraint rows on the final meshes at the seed-selected points. CasADi directional derivatives vs centered differences (step 1e-6, random seed 1) had maximum absolute errors 2.95e-10, 2.06e-10 and 2.18e-10 for Walk, Stable and Free. Added constraints were satisfied in all cases.
- Foot contact point speeds remain nonzero. The peak from the dense audit is 0.243 to 0.255 m/s. The 95th percentile across active foot samples at the 250 Hz replay rate is 0.0415 to 0.0427 m/s. The rolling-slip target applies to wheels. No claim of strict sticking or hardware performance.
- Repeated the [six saved stair and ramp mesh audits](regression.json) with final solver code and obtained unchanged reports. No stair or ramp reoptimization. Step Stone remains outside this issue.
- To reproduce, follow [AnyTerrain](../../../anyterrain/README.md) with outputs/anyterrain/phase5h1/tron2_sf/rough/{free,walk,stable}. Run verify after unpacking to recreate the machine-specific scene before rerendering. Previous reports and rejected meshes remain separate.

## Delivery checks

- Offline comparison tested in Chrome. Checked 3 decoded videos, 9 canvases, play and pause, matched progress, real-time seek (all three at 1.54 s), synchronized loaded-slip chart selection, single style and all styles, and a 390 px viewport. No page errors. Preview captured in preview.png.
- The separate real-time comparison.mp4 holds the final frame for shorter runs and displays live support, vertical load, pitch and contact timelines. Decoded 252 frames at 30 fps. The portable archive phase5h1.zip contains 31 files and passed CRC checks.
- 65 tests passed across AnyTerrain, stairs and pole experiments. Ruff and scoped diff checks passed. Logs under outputs/anyterrain/phase5h1/work include tests.log, pair-final.log, grad.log, regress2.log, boundaries.log and pre-commit2.log.
- Repository-wide pre-commit run --all-files blocked twice by missing .pre-commit-config.yaml. Three of four boundary tests passed. One found 20 existing CJK-containing files outside this change. Full git diff --check reports existing trailing whitespace in assets/l2w/robot.json line 200. No unrelated files edited.
