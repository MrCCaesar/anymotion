# Phase 5H.2 experiments | 2026-12-25

Read original failed Step Stone meshes from outputs/experiment-evidence.zip under outputs/anyterrain/phase5/work-g/. Walk wfs0, Stable xfs0, Free yfs0. See [previous analysis](../anyterrain-tron2-sf-analysis/experiments.md). Re-audited at 1 kHz in outputs/anyterrain/phase5h2/work/{walk,stable,free}. The original seven boxes have 0.45 m depth, 0.15 m void, 1 m width and heights [0,0.055,0.08,0.01,-0.08,-0.045,0] m. Baseline T=10 s, 144 intervals. Single thread BLAS and ANYTO_THREADS=1 ANYTO_JIT=0. Preserved prior runs.

## Walk experiments

- a: inserted knots with pair_refine.double (144 to 288). Kept the five-load height and four-load horizontal stencils. Increased SF edge reach from 97 to 106 mm and checked 8 points per interval. Standard warm cost 70 and eps=5e-6. The 95-iteration limit produced an unconverged but physically promising mesh. Kept only for initialization of all three styles. No support schedule or fixed load values.
- b through f and j: tested shorter or tapered coupling on 144 intervals. b eliminated penetration but the dense audit still detected 52.8 N of invalid load after correction. e converged with tapered outer weights, yet after correction the off-surface interval bound was 8.34 N vs 5.25 N. Rejected. The 288-interval solution had better between-knot behavior and did not need relaxation of the coupling stencils.
- On the 288 mesh the previous two-level defect correction raised peak torque to 3.20 times the limit on a. One subdivision with less aggressive residual scaling retained 0.951 peak torque ratio and 0.612 percent force residual. The archived warm iterate was never published as a solution. Trial h used a proximal full-body solve and an early acceptable stop. The production CLI retains the standard IPOPT convergence settings and independent audits.

## Final production runs

Public solve CLI with portable sibling seed a and unchanged task geometry, T=10 s. Same warm start for all styles. See [machine-readable inputs, solver history and before/after audits](results.json). Reproduce from [AnyTerrain instructions](../../../anyterrain/README.md). Detailed logs under outputs/anyterrain/phase5h2/work/final{free,walk,stable}.log.

| Style | IPOPT steps | Previous / final penetration mm | Previous / final peak invalid load N at 1 kHz | Previous / final force residual percent | Previous / final moment residual percent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Free | 44 | 5.272 / 0 | 393.94 / 0.068 | 3.74 / 0.598 | 2.31 / 0.348 |
| Walk | 44 | 5.039 / 0 | 147.68 / 0.068 | 3.60 / 0.598 | 2.21 / 0.348 |
| Stable | 70 | 5.057 / 0 | 111.27 / 0.058 | 3.87 / 0.633 | 2.10 / 0.324 |

- All returned Solve_Succeeded. Each foot visited all seven platforms. No flights, no uncertified support cells in either the 13,824-cell standard audit or the 73,728-cell repeat. Peak invalid load bound below 0.071 N vs 5.2476633 N. The verify CLI reproduced all fields. The 1 kHz MJCF clearance checks are sampled. Support intervals use conservative bounds. Nonzero contact speeds remain and no claim of hardware tracking is made.
- Free and Walk have nearly identical stance timing. Stable has 33.76 percent double support vs 30.30 percent, slightly higher peak torque and lower peak pitch. Loaded foot point speed peaks at 0.277 to 0.285 m/s. The 250 Hz replay 95th percentile is about 0.061 m/s for Stable vs 0.039 for Free and Walk.
- Replayed the final refinement from each coarse mesh with exact array equality. Default local preset resolution matched all three bundled tasks. Directional derivative check of the eight-sample clearance block on final coarse states (random seed 17, central difference step 1e-7) gave worst absolute error 2.37e-8. See work/finalcheck.log.
- [Nine previous stair, ramp and rough audits](regression.json) reproduced all old fields before and after the change on copies. No reoptimization of those cases. The rough results JSON was briefly overwritten by an export path error and restored byte-for-byte from the existing H.1 report, verified against its original ZIP.
- Chrome tested 3 videos, 9 canvases, 21 platform tiles, play/pause, progress and time sync, seeking, slip series, style switching and a 390 px viewport. The separate MP4 decoded all 300 frames at 30 fps. ZIP CRC passed for 31 entries.
