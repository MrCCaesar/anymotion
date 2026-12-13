#!/usr/bin/env python3
"""Fast standalone repository & manuscript consistency validator (CPU only).

Exits 0 iff all checks pass; exits 1 with a per-check diagnostic report otherwise.

Checks:
  1. Every local markdown/HTML link in README.md, anyto/README.md, anyflip/README.md,
     anytask/README.md resolves to an existing git-tracked (or staged) file or directory.
  2. pyproject.toml version matches latest CHANGELOG.md entry (vX.Y.Z == X.Y.Z).
  3. No physically impossible parallel speedup (speedup > workers) in numbers_to.tex / bench_to.json.
  4. No contradictory PMSM statements in paper/main.tex when env violations > 0.
  5. paper/figures/numbers_anytask.tex matches outputs/anytask/benchmarks/anytask_to_bench.json,
     no task has mismatched top-level vs audit duration_s (> 0.05 s), and solve_s <= total_s + 1.0 s.
  6. paper/refs.bib has zero unused entries (and zero missing cited keys) vs paper/main.tex.
  7. web/src/index.html has no 'noindex' and web/src/robots.txt does not 'Disallow: /'.
  8. Zero CJK characters and zero private domain references across tracked code/paper/web/docs.
  9. Web ablation/scaling scripts and figures remain consistent with on-disk benchmark receipts.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CJK_RE = re.compile(r'[\u4e00-\u9fff]')
PRIVATE_DOMAIN = 'ziqi.' + 'fan'
PEN_KEYS = ('max_self_pen_mm', 'max_env_pen_mm', 'max_mujoco_self_pen_mm', 'max_mujoco_env_pen_mm')
WORDS = {0: 'zero', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight'}


def _git_ls_files() -> set[str]:
    proc = subprocess.run(
        ['git', 'ls-files'],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return {line.strip() for line in proc.stdout.splitlines() if line.strip()}


def _parse_tex_macros(path: Path) -> dict[str, str]:
    macros: dict[str, str] = {}
    if not path.is_file():
        return macros
    for line in path.read_text(encoding='utf-8').splitlines():
        m = re.match(r'^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$', line.strip())
        if m:
            macros[m.group(1)] = m.group(2)
    return macros


def _strip_tex_comments(text: str) -> str:
    return '\n'.join(re.sub(r'(?<!\\)%.*$', '', ln) for ln in text.splitlines())


def check_markdown_links(tracked: set[str]) -> list[str]:
    errors: list[str] = []
    readmes = ('README.md', 'anyto/README.md', 'anyflip/README.md', 'anytask/README.md')
    md_link_re = re.compile(r'!?\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)')
    html_link_re = re.compile(r'(?:href|src)=["\']([^"\']+)["\']')

    for rel_md in readmes:
        p = ROOT / rel_md
        if not p.is_file():
            errors.append(f'Missing README: {rel_md}')
            continue
        text = p.read_text(encoding='utf-8')
        # Strip fenced code blocks so illustrative examples do not create false positives.
        text_no_code = re.sub(r'```.*?```', '', text, flags=re.S)
        targets = md_link_re.findall(text_no_code) + html_link_re.findall(text_no_code)
        for raw in targets:
            if raw.startswith(('http://', 'https://', 'mailto:', '#', 'data:')):
                continue
            clean = raw.split('#', 1)[0].split('?', 1)[0]
            if not clean:
                continue
            resolved = (p.parent / clean).resolve()
            try:
                rel_target = resolved.relative_to(ROOT).as_posix()
            except ValueError:
                errors.append(f'{rel_md}: link escapes repo root: {raw}')
                continue
            if not resolved.exists():
                errors.append(f'{rel_md}: broken link (missing on disk): {raw} -> {rel_target}')
                continue
            if resolved.is_file():
                if rel_target not in tracked:
                    errors.append(f'{rel_md}: link target is untracked in git (404 on GitHub): {raw} -> {rel_target}')
            elif resolved.is_dir():
                prefix = rel_target.rstrip('/') + '/'
                if not any(f.startswith(prefix) for f in tracked):
                    errors.append(f'{rel_md}: linked directory has no tracked files in git (404 on GitHub): {raw} -> {rel_target}')
    return errors


def check_version_sync() -> list[str]:
    errors: list[str] = []
    pp = ROOT / 'pyproject.toml'
    cl = ROOT / 'CHANGELOG.md'
    if not pp.is_file():
        return ['Missing pyproject.toml']
    if not cl.is_file():
        return ['Missing CHANGELOG.md']
    py_ver = tomllib.loads(pp.read_text(encoding='utf-8')).get('project', {}).get('version')
    m = re.search(r'^## \[v(\d+\.\d+\.\d+)\]', cl.read_text(encoding='utf-8'), flags=re.M)
    if not py_ver:
        errors.append('pyproject.toml missing [project].version')
    if not m:
        errors.append('CHANGELOG.md missing ## [vX.Y.Z] heading')
    if py_ver and m and py_ver != m.group(1):
        errors.append(f'Version mismatch: pyproject.toml={py_ver} vs latest CHANGELOG.md=v{m.group(1)}')
    return errors


def check_parallel_speedup() -> list[str]:
    errors: list[str] = []
    nt = _parse_tex_macros(ROOT / 'paper/figures/numbers_to.tex')
    if 'bchWorkers' in nt and 'bchParSpeedup' in nt:
        w = float(nt['bchWorkers'])
        sp = float(nt['bchParSpeedup'])
        if sp > w + 0.1:
            errors.append(f'paper/figures/numbers_to.tex: impossible speedup bchParSpeedup={sp}x > bchWorkers={w:g}')
    else:
        errors.append('paper/figures/numbers_to.tex missing bchWorkers or bchParSpeedup')

    na = _parse_tex_macros(ROOT / 'paper/figures/numbers_anyto.tex')
    if 'anytoBatchWorkers' in na and 'anytoBatchParX' in na:
        w = float(na['anytoBatchWorkers'])
        sp = float(na['anytoBatchParX'])
        if sp > w + 0.1:
            errors.append(f'paper/figures/numbers_anyto.tex: impossible speedup anytoBatchParX={sp}x > anytoBatchWorkers={w:g}')

    bt_path = ROOT / 'outputs/anyflip/benchmarks/bench_to.json'
    if bt_path.is_file():
        bt = json.loads(bt_path.read_text(encoding='utf-8'))
        w = float(bt['workers'])
        sp = float(bt['total_cpu_solve_s']) / float(bt['to_wall_s'])
        if sp > w + 0.1:
            errors.append(
                f'outputs/anyflip/benchmarks/bench_to.json: impossible speedup {sp:.2f}x '
                f'(total_cpu_solve_s={bt["total_cpu_solve_s"]}s / to_wall_s={bt["to_wall_s"]}s) > workers={w:g}'
            )
    return errors


def check_pmsm_consistency() -> list[str]:
    errors: list[str] = []
    main_tex = ROOT / 'paper/main.tex'
    if not main_tex.is_file():
        return ['Missing paper/main.tex']
    na = _parse_tex_macros(ROOT / 'paper/figures/numbers_anyto.tex')
    nt = _parse_tex_macros(ROOT / 'paper/figures/numbers_to.tex')
    env_over = max(
        int(na['anytoEnvOver']) if 'anytoEnvOver' in na else 0,
        int(nt['statEnvOverTotal']) if 'statEnvOverTotal' in nt else 0,
        int(nt['statEnvOverN']) if 'statEnvOverN' in nt else 0,
    )
    if env_over > 0:
        tex_clean = _strip_tex_comments(main_tex.read_text(encoding='utf-8'))
        contra = re.search(
            r'\b(zero|no|0)\s+PMSM\s+(?:envelope\s+)?violations?\b',
            tex_clean,
            flags=re.IGNORECASE,
        )
        if contra:
            errors.append(
                f'paper/main.tex contradicts \\anytoEnvOver={env_over} with "{contra.group(0)}"'
            )
    return errors


def check_anytask_bench_sync() -> list[str]:
    errors: list[str] = []
    bench_path = ROOT / 'outputs/anytask/benchmarks/anytask_to_bench.json'
    tex_path = ROOT / 'paper/figures/numbers_anytask.tex'
    if not bench_path.is_file():
        return ['Missing outputs/anytask/benchmarks/anytask_to_bench.json']
    if not tex_path.is_file():
        return ['Missing paper/figures/numbers_anytask.tex']

    bench = json.loads(bench_path.read_text(encoding='utf-8'))
    tasks = bench['tasks']
    pens: dict[str, float] = {}
    taus: dict[str, float] = {}
    pms: dict[str, float] = {}
    ress: dict[str, float] = {}
    walls: list[float] = []

    for r in tasks:
        t = r['task']
        a = r.get('audit') or {}
        d_top = r.get('duration_s')
        for label in ('audit', 'audit_250hz'):
            sub = r.get(label) or {}
            d_sub = sub.get('duration_s')
            if d_top is not None and d_sub is not None and abs(float(d_top) - float(d_sub)) > 0.05:
                errors.append(
                    f'anytask_to_bench.json[{t}]: mixed duration_s={float(d_top):.4f}s vs '
                    f'{label}.duration_s={float(d_sub):.4f}s'
                )
        pen_vals = [float(a[k]) for k in PEN_KEYS if a.get(k) is not None]
        if not pen_vals:
            errors.append(f'anytask_to_bench.json[{t}]: audit missing penetration keys')
            continue
        pens[t] = max(pen_vals)
        taus[t] = float(a['max_tau_ratio'])
        pms[t] = float(a['max_pmsm_ratio'])
        ress[t] = float(a['max_base_wrench_mg'])
        if float(r['solve_s']) > float(r['total_s']) + 1.0:
            errors.append(
                f'anytask_to_bench.json[{t}]: solve_s={float(r["solve_s"]):.2f}s > total_s={float(r["total_s"]):.2f}s'
            )
        if r.get('calls'):
            c_iters = sum(int(c.get('iters', 0)) for c in r['calls'])
            if abs(c_iters - int(r['iters'])) > 0:
                errors.append(
                    f'anytask_to_bench.json[{t}]: calls sum(iters)={c_iters} != top-level iters={r["iters"]}'
                )
        walls.append(float(r['total_s']))

    if len(pens) == len(tasks):
        macros = _parse_tex_macros(tex_path)
        tau_over = sorted(t for t, v in taus.items() if v > 1.0)
        pen_over = sorted(t for t, v in pens.items() if v > 10.0)
        walls_sorted = sorted(walls)
        expected = {
            'atNtasks': str(len(tasks)),
            'atNsolved': str(sum(bool(r['ok']) for r in tasks)),
            'atNsucc': str(sum(r['status'] == 'Solve_Succeeded' for r in tasks)),
            'atWallMinMin': f'{walls_sorted[0] / 60:.1f}',
            'atWallMaxMin': f'{walls_sorted[-1] / 60:.1f}',
            'atWallMedMin': f'{walls_sorted[len(walls_sorted) // 2] / 60:.1f}',
            'atWallTotalH': f'{sum(walls_sorted) / 3600:.1f}',
            'atResMax': f'{max(ress.values()):.2f}',
            'atResMed': f'{sorted(ress.values())[len(ress) // 2]:.2f}',
            'atPmMax': f'{max(pms.values()):.2f}',
            'atTauMax': f'{max(taus.values()):.3f}',
            'atTauOverN': WORDS.get(len(tau_over), str(len(tau_over))),
            'atTauOverList': ', '.join(f'\\texttt{{{t}}}' for t in tau_over),
            'atPenOverN': WORDS.get(len(pen_over), str(len(pen_over))),
            'atPenOverList': ', '.join(f'\\texttt{{{t}}}' for t in pen_over),
            'atPenMax': f'{max(pens.values()):.0f}',
            'atPenCleanN': str(sum(v <= 5.0 for v in pens.values())),
        }
        for k, exp in expected.items():
            got = macros.get(k)
            if got != exp:
                errors.append(f'numbers_anytask.tex \\{k}={got!r} != expected {exp!r} from anytask_to_bench.json')
    return errors


def check_refs_bib() -> list[str]:
    errors: list[str] = []
    bib_path = ROOT / 'paper/refs.bib'
    tex_path = ROOT / 'paper/main.tex'
    if not bib_path.is_file():
        return ['Missing paper/refs.bib']
    if not tex_path.is_file():
        return ['Missing paper/main.tex']

    bib_text = bib_path.read_text(encoding='utf-8')
    keys = [
        m.group(2)
        for m in re.finditer(r'@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,', bib_text)
        if m.group(1).lower() not in ('comment', 'preamble', 'string')
    ]
    tex_clean = _strip_tex_comments(tex_path.read_text(encoding='utf-8'))
    cited: set[str] = set()
    for m in re.finditer(r'\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)*\{([^}]+)\}', tex_clean):
        for k in m.group(1).split(','):
            k = k.strip()
            if k:
                cited.add(k)

    unused = [k for k in keys if k not in cited]
    missing = sorted(k for k in cited if k not in set(keys))
    if unused:
        errors.append(f'Unused entries in paper/refs.bib: {", ".join(unused)}')
    if missing:
        errors.append(f'Cited keys missing from paper/refs.bib: {", ".join(missing)}')
    return errors


def check_web_seo_robots() -> list[str]:
    errors: list[str] = []
    idx = ROOT / 'web/src/index.html'
    rob = ROOT / 'web/src/robots.txt'
    if not idx.is_file():
        errors.append('Missing web/src/index.html')
    elif 'noindex' in idx.read_text(encoding='utf-8').lower():
        errors.append('web/src/index.html contains noindex meta directive')
    if not rob.is_file():
        errors.append('Missing web/src/robots.txt')
    else:
        for line in rob.read_text(encoding='utf-8').splitlines():
            if re.match(r'^\s*disallow:\s*/\s*$', line, flags=re.IGNORECASE):
                errors.append('web/src/robots.txt blocks all crawlers with "Disallow: /"')
                break
    return errors


def check_cjk_and_private_domain(tracked: set[str]) -> list[str]:
    errors: list[str] = []
    scan_prefixes = (
        'anyto/', 'anyflip/', 'anytask/', 'paper/', 'web/', 'docs/',
        'scripts/', 'tests/', 'skills/',
    )
    scan_exact = {'README.md', 'CHANGELOG.md', 'pyproject.toml'}
    text_exts = {'.py', '.md', '.tex', '.bib', '.html', '.js', '.css', '.sh', '.json', '.toml', '.txt', '.yml', '.yaml'}

    candidates = set(tracked)
    # Also scan working-tree files in skills/ and scripts/ before they are staged.
    for extra_dir in ('skills', 'scripts'):
        base = ROOT / extra_dir
        if base.is_dir():
            for p in base.rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts:
                    candidates.add(p.relative_to(ROOT).as_posix())

    for rel in sorted(candidates):
        if rel not in scan_exact and not rel.startswith(scan_prefixes):
            continue
        if rel.startswith('web/vendor/') or '/__pycache__/' in rel:
            continue
        p = ROOT / rel
        if not p.is_file() or p.suffix.lower() not in text_exts:
            continue
        txt = p.read_text(encoding='utf-8', errors='ignore')
        if CJK_RE.search(txt):
            errors.append(f'CJK character found in {rel}')
        if PRIVATE_DOMAIN in txt:
            errors.append(f'Private domain reference found in {rel}')
    return errors


def check_web_ablation_and_scaling_sync() -> list[str]:
    errors: list[str] = []
    abl_p = ROOT / 'paper/figures/ablation_stats.json'
    site_p = ROOT / 'web/src/site.js'
    if abl_p.is_file() and site_p.is_file():
        abl_keys = set(json.loads(abl_p.read_text(encoding='utf-8')).get('to_ablation', {}).keys())
        m = re.search(r'const\s+vars\s*=\s*\[(.*?)\];', site_p.read_text(encoding='utf-8'), flags=re.S)
        if not m:
            errors.append('web/src/site.js: could not locate ablation vars array')
        else:
            js_keys = set(re.findall(r"\[\s*'([a-z0-9_]+)'\s*,", m.group(1)))
            missing = sorted(abl_keys - js_keys)
            extra = sorted(js_keys - abl_keys)
            if missing:
                errors.append(f'web/src/site.js drops ablation_stats.json keys: {missing}')
            if extra:
                errors.append(f'web/src/site.js references unknown ablation_stats.json keys: {extra}')
    rs_p = ROOT / 'outputs/anyto/bench/robot_scaling.json'
    pin_p = ROOT / 'outputs/baselines/pinocchio/results.json'
    if rs_p.is_file() and pin_p.is_file():
        rs = {r['robot']: r for r in json.loads(rs_p.read_text(encoding='utf-8')).get('robots', [])}
        pin = json.loads(pin_p.read_text(encoding='utf-8')).get('robots', {})
        for rname, rv in rs.items():
            if rname in pin and abs(float(rv.get('mass_kg', 0)) - float(pin[rname].get('mass_kg', 0))) > 0.1:
                errors.append(
                    f'robot_scaling.json[{rname}].mass_kg={rv.get("mass_kg")} != pinocchio results.json '
                    f'mass_kg={pin[rname].get("mass_kg")} (re-run anyto/bench/robot_scaling.py)'
                )
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description='Validate AnyMotion repository & manuscript consistency.')
    ap.add_argument('--json', action='store_true', help='Emit machine-readable JSON report.')
    args = ap.parse_args()

    tracked = _git_ls_files()
    checks = [
        ('1.markdown_links', check_markdown_links(tracked)),
        ('2.version_sync', check_version_sync()),
        ('3.parallel_speedup', check_parallel_speedup()),
        ('4.pmsm_consistency', check_pmsm_consistency()),
        ('5.anytask_bench_sync', check_anytask_bench_sync()),
        ('6.refs_bib_unused', check_refs_bib()),
        ('7.web_seo_robots', check_web_seo_robots()),
        ('8.zero_cjk_and_private_domain', check_cjk_and_private_domain(tracked)),
        ('9.web_ablation_and_scaling_sync', check_web_ablation_and_scaling_sync()),
    ]

    if args.json:
        report = {name: {'ok': len(errs) == 0, 'errors': errs} for name, errs in checks}
        print(json.dumps(report, indent=2))
    else:
        for name, errs in checks:
            status = 'PASS' if not errs else 'FAIL'
            print(f'[{status}] {name}')
            for e in errs:
                print(f'  - {e}')

    n_fail = sum(1 for _, errs in checks if errs)
    if not args.json:
        print(f'\nSummary: {len(checks) - n_fail}/{len(checks)} checks passed.')
    return 0 if n_fail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
