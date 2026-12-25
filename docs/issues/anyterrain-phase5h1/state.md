# Phase 5H.1 | 2026-12-25

[Revision 1](requirements.md) physical and visualization targets met. Repository checks remain open. See [experiments](experiments.md), [results](results.json), [regression](regression.json) and [decisions](decisions.md).

- All three Tron2 SF rough cases converged from rejected Phase 5G iterates. Verified at 1 kHz and with two support subdivisions (64 and 128 per mesh interval). No flight. Nonzero loaded foot slip remains. Cold-start performance untested.
- Local outputs/anyterrain/phase5h1/ contains index.html, preview.png, comparison.mp4, results.json, phase5h1.zip and the case directories under tron2_sf/rough. Browser and archive checks passed. The original Phase 5G results remain intact. No Step Stone changes.
- 65 related tests, six previous trajectory audits, Ruff and scoped whitespace checks passed. Repository gate blocked by missing pre-commit configuration, 20 existing CJK files and pre-existing L2W whitespace. Next action is to restore the repository check configuration and resolve those unrelated hygiene issues separately before rerunning global checks. No commit or push requested.

2026-12-25 integration. The active cases now live under outputs/anyterrain/phase5/tron2_sf/rough/ with compatibility links from the original local paths. The work directory was retired. [Cleanup and evidence locations](../anyterrain-phase5h-release/experiments.md) supersede scratch references above.
