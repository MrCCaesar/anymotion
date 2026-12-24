# AnyTerrain cleanup | 2026-12-24

[Revision 1](requirements.md) approved. Cleanup and [result verification](experiments.md) complete. Retained 107 active presets and their seeds, 96 accepted AnyTerrain results, historical experiments, physical reports and interactive replays. The combined Phase 5 page and package are in outputs/anyterrain/phase5/phase5g.{html,zip}. Selected failed trial evidence is in outputs/experiment-evidence.zip. See [decisions](decisions.md) for the bundled G1 seed and local-only materials.

The single local feature commit includes the code, tests, AnyTerrain records and lightweight reports. No push. Working tree: 62 related tests passed. Clean staged snapshot: 59 passed, 3 skipped because the archived AnyTask results are local, all 4 boundary checks passed. Ruff and the staged whitespace check passed.

Repository gates remain open. Restore the missing pre-commit configuration before rerunning pre-commit run --all-files. The original 20 local CJK research records and unstaged L2W whitespace still affect full working-tree checks. No changes to these files or editor settings.
