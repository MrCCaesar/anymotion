# AnyTerrain

AnyTerrain is a first step toward locomotion across complex terrain in AnyMotion.
It solves a single full-body contact-implicit problem with AnyTO. Contact times,
support order and footholds are free. Numerical seeds and the straight crossing
lanes can influence which local solution is found.

Run from the repository root with the project environment. Choose an empty
output directory for each new solve.

```sh
./scripts/anyterrain.sh solve --robot g1 --terrain poles --style free --out outputs/g1-example
./scripts/anyterrain.sh verify outputs/g1-example
./scripts/anyterrain.sh compare outputs/g1-example --out outputs/g1-example.html
```

Use `--ordered` for the G1 pole visitation constraint. For a wheel example,
use `--robot l2w --terrain step_stone --style hybrid --min-support 2`.
The support count is a lower bound. The Free preset permits flight.
Use `--scale 0.3` for the smaller Beni courses.

## Replay and reproduction

The shared G1 pole initialization is bundled in `g1_poles_seed.npz`.
Other experiments retain their numerical initializations locally. A cold
start may converge to a different solution or fail to converge. To repeat
a saved run, keep its config and seed together and pass `solve --config
<case>/config.json --out <new-directory>`. Use `verify <case>` to audit an
existing mesh without rerunning optimization. Use `compare` with multiple
case directories to generate a synchronized offline comparison.

See the [phase index](../docs/issues/anyterrain-design/roadmap.md) and
[Phase 5 reports](../docs/issues/anyterrain-phase5/phase5g.json).
Generated outputs remain local. The combined Phase 5 viewer is
`outputs/anyterrain/phase5/phase5g.html`. The corresponding ZIP contains
the case inputs and replay data. Only accepted trajectories are replayed.
A failed solve does not establish infeasibility. Dense audits are numerical
checks, not a hardware validation.
