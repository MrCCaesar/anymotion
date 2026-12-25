# Phase 5H integration checks | 2026-12-25

[5G baseline](../anyterrain-phase5/phase5g.json) and [diagnostics](../anyterrain-tron2-sf-analysis/experiments.md). Replaced Tron2 SF [rough](../anyterrain-phase5h1/results.json) and [Step Stone](../anyterrain-phase5h2/results.json) Free, Walk and Stable. All 66 other report entries remain identical.

| Cases | 5G accepted | After 5H |
| --- | ---: | ---: |
| Standard | 49/60 | 55/60 |
| Beni at 0.3 scale | 12/12 | 12/12 |
| Combined | 61/72 | 67/72 (93.1%) |

Five standard Beni cases remain unresolved. These are all three stair styles plus Hybrid and Stable on Step Stone. All 12 Tron2 SF cases passed.

- Re-ran the verify CLI on copies of all 67 accepted meshes. All gates passed with unchanged report fields. Decoded all 67 videos with FFmpeg error checking. [Per-case SHA-256 and status](regression.json). No new optimization or hardware testing.
- Tested all 24 robot/course groups offline in Chrome. Checked 67 replays, five failure rows, support labels, slip traces, synchronized play/pause and seeking, per-style selection, overview navigation and a 390 px viewport. Rebuilt the page after consolidation. The SHA-256 matched the browser-tested file.
- Local outputs/anyterrain/phase5/phase5g.html and phase5g.zip retain their original paths. The ZIP contains 533 members. All case files match report hashes and all ZIP entries passed CRC verification. The two standalone 5H ZIPs matched their original files.
- Under the same folder, phase5h-evidence.zip contains the old report and six replaced cases, selected trial meshes, diagnostic reports, logs, historical previews and a manifest. Original rejected meshes also remain in outputs/experiment-evidence.zip. Work references in the earlier experiment logs describe the original setup. Checked the archive before removing the two work trees (352 files, 111,587,800 bytes), redundant previews and superseded copies.
- Working tree passed 67 related tests. The exported index without local artifacts passed 64 and skipped three tests requiring prior AnyTask results. All four boundary tests passed in the export. Ruff, formatting and the staged whitespace check passed.
- Two attempts to run pre-commit run --all-files stopped at the missing .pre-commit-config.yaml. The full working tree also has 20 historical local files flagged by the CJK check and unrelated trailing whitespace in assets/l2w/robot.json line 200. None belong to the commit.
