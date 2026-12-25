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

### Combined Phase 5 replay

Open `outputs/anyterrain/phase5/phase5g.html` offline. The existing filename
now includes [Phase 5H](../docs/issues/anyterrain-phase5h-release/experiments.md).
Use the acceptance count to jump to the full table. Choose a robot, terrain
and style to inspect the replay, contact traces and audit.

Of 72 cases, 55/60 standard and 12/12 scaled runs passed the physical gates.
Five standard Beni attempts remain unsuccessful. They have no replay and do
not establish infeasibility. The [phase index](../docs/issues/anyterrain-design/roadmap.md)
links the historical results. These numerical checks do not validate hardware tracking.

The local `phase5g.zip` contains `index.html`, `report.json` and portable
case directories. To regenerate the viewer from an extracted bundle, run

```sh
cases=outputs/anyterrain/phase5
./scripts/anyterrain.sh compare "$cases"/*/*/*/ --out outputs/phase5-replay.html
```

### Tron2 SF on rough terrain

The [Phase 5H.1 results](../docs/issues/anyterrain-phase5h1/experiments.md)
use the original three failed iterates as numerical seeds. With the local
bundle under `outputs/anyterrain/phase5`, the rough preset picks up each
style's seed and mesh. Passing an explicit config also works after relocation.

```sh
cases=outputs/anyterrain/phase5/tron2_sf/rough
ANYTO_JIT=0 ANYTO_THREADS=1 ./scripts/anyterrain.sh solve --config "$cases/walk/config.json" --out outputs/repeat-walk
./scripts/anyterrain.sh compare "$cases/free" "$cases/walk" "$cases/stable" --out outputs/sf-rough.html
```

Two toe/heel force points per foot remain independent of the collision
samples on the four spheres and two capsules. The loaded slip plot shows
the maximum speed of the loaded points of each foot during stance.

### Tron2 SF on Step Stone

The [Phase 5H.2 cases](../docs/issues/anyterrain-phase5h2/experiments.md)
use a shared 288-interval warm start. Each style solves for its own motion
and reactions over 10 seconds, followed by a full-body correction on 576
intervals. The seven numbered tiles in the viewer track the platforms under
the loaded feet. An unmarked tile has no counted support.

```sh
cases=outputs/anyterrain/phase5/tron2_sf/step_stone
ANYTO_JIT=0 ANYTO_THREADS=1 ./scripts/anyterrain.sh solve --config "$cases/walk/config.json" --out outputs/repeat-stones
./scripts/anyterrain.sh verify outputs/repeat-stones
./scripts/anyterrain.sh compare "$cases/free" "$cases/walk" "$cases/stable" --out outputs/sf-stones.html
```
