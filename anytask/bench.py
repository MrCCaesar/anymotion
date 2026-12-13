"""From-scratch AnyTask TO benchmark: cold-cache solve of every task with exact per-task timing and 250 Hz audit metrics.

    python -m anytask benchmark [task ...] [--workers 6] [--threads 2]
"""
from __future__ import annotations

import csv, json, multiprocessing as mp, os, platform, resource, shutil, subprocess, sys, time, traceback
from pathlib import Path

from .robots import ROOT
from .registry import TASKS

BENCH_DIR = ROOT / 'outputs' / 'anytask' / 'benchmarks'
RUNS_DIR = BENCH_DIR / 'runs'
CACHE_ROOT = ROOT / 'outputs' / 'anyto' / 'cache' / 'anytask_bench'


def _max_key(audit: dict, pred) -> float | None:
    vals = [float(v) for k, v in audit.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and pred(k)]
    return max(vals) if vals else None


def audit_digest(audit: dict) -> dict:
    """Collapse task-specific audit keys (single-robot, ``g1_*``, ``flyer_*`` ...) into uniform physics metrics."""
    return dict(
        max_base_wrench_mg=_max_key(audit, lambda k: k.endswith('base_wrench_mg')),
        max_tau_ratio=_max_key(audit, lambda k: k.endswith('max_tau_ratio')),
        max_pmsm_ratio=_max_key(audit, lambda k: k.endswith('pmsm_ratio')),
        max_self_pen_mm=_max_key(audit, lambda k: 'self_pen_mm' in k),
        max_env_pen_mm=_max_key(audit, lambda k: k.startswith('max_mujoco') and k.endswith('_pen_mm') and 'self' not in k),
        max_cone_viol_mg=_max_key(audit, lambda k: 'cone_viol' in k),
    )


def _worker(task: str, out_dir: str, cache_dir: str, threads: int, max_iter: int | None, jit: str = '1') -> dict:
    """Run one task end-to-end inside a fresh process and return its timing, nx/nx_max, and audit record."""
    t_proc = time.perf_counter()
    os.environ.update(ANYTO_JIT=jit, ANYTO_JIT_DIR=cache_dir, ANYTO_THREADS=str(threads), MPLBACKEND='Agg',
                      OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    import anyto.viz as _viz, anyto.nlp as _anlp
    _viz.render_studio_media = lambda *a, **k: {}
    calls, clock = [], {'last_end': None}
    _orig_solver, _orig_solve = _anlp.NLP.solver, _anlp.NLP.solve

    def _solver(self, opts):
        t0 = time.perf_counter(); s = _orig_solver(self, opts)
        calls.append(dict(nx=int(self.nx), ng=int(len(self.lbg)), setup_s=time.perf_counter() - t0))
        return s

    def _solve(self, solver, x0, **kw):
        t0 = time.perf_counter(); res = _orig_solve(self, solver, x0, **kw); t1 = time.perf_counter(); st = solver.stats()
        calls[-1].update(solve_s=t1 - t0, iters=int(st.get('iter_count', 0)), status=str(st.get('return_status')),
                   ok=st.get('return_status') in ('Solve_Succeeded', 'Solved_To_Acceptable_Level'), objective=float(res['f']))
        clock['last_end'] = t1
        return res

    _anlp.NLP.solver, _anlp.NLP.solve = _solver, _solve
    t_import = time.perf_counter()
    from anytask.registry import load_task_module
    mod = load_task_module(task)
    if hasattr(mod, 'render_media'): mod.render_media = lambda *a, **k: {}
    import_s = time.perf_counter() - t_import
    err, receipt, t0 = None, {}, time.perf_counter()
    try:
        receipt = mod.run_extension(out_dir=Path(out_dir), max_iter=max_iter, render_only=False, verbose=False) or {}
    except Exception:
        err = traceback.format_exc(limit=6)
    t_end = time.perf_counter()
    if not receipt and (Path(out_dir) / 'receipt.json').is_file():
        receipt = json.loads((Path(out_dir) / 'receipt.json').read_text())
    solve_s, setup_s, last = sum(c.get('solve_s', 0.0) for c in calls), sum(c.get('setup_s', 0.0) for c in calls), clock['last_end'] or t_end
    audit = receipt.get('audit_250hz', {}) if isinstance(receipt, dict) else {}
    solver_meta = receipt.get('solver', {}) if isinstance(receipt, dict) else {}
    nx_total, nx_peak = sum(c['nx'] for c in calls), max((c['nx'] for c in calls), default=0)
    status = sorted({c.get('status', 'NotRun') for c in calls}) or ['NotRun']
    final_ok = bool(solver_meta.get('ok')) if 'ok' in solver_meta else bool(calls and calls[-1].get('ok'))
    return dict(
        task=task, domain=TASKS[task].domain, robot=TASKS[task].robot, title=TASKS[task].title,
        ok=bool(calls) and final_ok and err is None,
        status=str(solver_meta.get('status') or (calls[-1].get('status', 'NotRun') if calls else 'NotRun')), n_ipopt_calls=len(calls), nx=nx_total, nx_max=nx_peak,
        ng=int(sum(c['ng'] for c in calls)), iters=int(sum(c.get('iters', 0) for c in calls)),
        solve_s=round(solve_s, 3), setup_s=round(setup_s, 3), build_s=round(max(0.0, (last - t0) - solve_s - setup_s), 3),
        post_s=round(t_end - last, 3), import_s=round(import_s, 3), total_s=round(t_end - t0, 3), proc_s=round(t_end - t_proc, 3),
        peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        objective=float(sum(c.get('objective', 0.0) for c in calls)), duration_s=float(audit.get('duration_s', 0.0) or 0.0),
        audit=audit_digest(audit), audit_250hz=audit, solver_status_receipt=solver_meta.get('status'),
        calls=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()} for c in calls],
        threads=threads, error=err,
    )


def _run_one(args) -> dict:
    try: return _worker(*args)
    except Exception: return dict(task=args[0], ok=False, error=traceback.format_exc(limit=6))


def system_info() -> dict:
    def _sh(cmd):
        try: return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception: return ''
    import casadi, numpy
    info = dict(
        host_os=_sh('lsb_release -ds') or platform.platform(), kernel=platform.release(),
        cpu=_sh("lscpu | sed -n 's/^Model name:[ ]*//p'"), physical_cores=int(_sh("lscpu -p=core | grep -v '^#' | sort -u | wc -l") or 0),
        logical_cpus=os.cpu_count(), ram_gib=round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30, 1),
        gpu=_sh('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader'),
        python=platform.python_version(), numpy=numpy.__version__, casadi=casadi.__version__,
    )
    try:
        import mujoco; info['mujoco'] = mujoco.__version__
    except Exception: pass
    return info


def _mem_used_gib() -> float:
    with open('/proc/meminfo') as f:
        kv = {ln.split(':')[0]: float(ln.split()[1]) for ln in f}
    return round((kv['MemTotal'] - kv['MemAvailable']) / 2**20, 2)


def write_tables(records: list[dict], meta: dict, out_dir: Path = BENCH_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    order = {k: i for i, k in enumerate(TASKS)}
    records = sorted(records, key=lambda r: order.get(r['task'], 99))
    summary = dict(n_tasks=len(records), n_converged=sum(bool(r.get('ok')) for r in records),
                   sum_solve_s=round(sum(r.get('solve_s', 0.0) for r in records), 2),
                   sum_total_s=round(sum(r.get('total_s', 0.0) for r in records), 2))
    (out_dir / 'anytask_to_bench.json').write_text(json.dumps(dict(meta=meta, summary=summary, tasks=records), indent=2) + '\n')
    cols = ['task', 'domain', 'robot', 'ok', 'status', 'n_ipopt_calls', 'nx', 'nx_max', 'ng', 'iters', 'build_s', 'setup_s', 'solve_s', 'post_s', 'total_s', 'peak_rss_mib', 'duration_s']
    acols = ['max_base_wrench_mg', 'max_tau_ratio', 'max_pmsm_ratio', 'max_self_pen_mm', 'max_env_pen_mm', 'max_cone_viol_mg']
    with open(out_dir / 'anytask_to_tasks.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(cols + acols)
        for r in records:
            a = r.get('audit', {}) or {}
            w.writerow([r.get(c, '') for c in cols] + [('' if a.get(c) is None else round(a[c], 4)) for c in acols])


def run_benchmark(tasks: list[str] | None = None, *, workers: int = 6, threads: int = 2, max_iter: int | None = None,
                  runs_dir: Path = RUNS_DIR, merge: bool = True) -> dict:
    tasks = list(tasks or TASKS)
    for t in tasks:
        if t not in TASKS: raise KeyError(f'Unknown task {t!r}')
    def _est(t):
        try: return float(json.loads((ROOT / 'outputs/anytask/tasks' / TASKS[t].out_subdir / 'receipt.json').read_text()).get('solver', {}).get('wall_s', 0.0))
        except Exception: return 0.0
    tasks.sort(key=_est, reverse=True)
    stamp, jobs = time.strftime('%Y%m%dT%H%M%S'), []
    jit_mode = os.environ.get('ANYTO_JIT', '1')
    shared_cache = CACHE_ROOT / f'run_{stamp}'
    shutil.rmtree(shared_cache, ignore_errors=True)
    shared_cache.mkdir(parents=True)
    for t in tasks:
        od = runs_dir / TASKS[t].out_subdir
        shutil.rmtree(od, ignore_errors=True)
        od.mkdir(parents=True)
        jobs.append((t, str(od), str(shared_cache), threads, max_iter, jit_mode))
    mem0 = peak_mem = _mem_used_gib(); t0, results = time.perf_counter(), []
    with mp.get_context('spawn').Pool(processes=min(workers, len(jobs)), maxtasksperchild=1) as pool:
        it, pending = pool.imap_unordered(_run_one, jobs), len(jobs)
        while pending:
            try: r = it.next(timeout=5.0)
            except mp.TimeoutError: peak_mem = max(peak_mem, _mem_used_gib()); continue
            pending -= 1; peak_mem = max(peak_mem, _mem_used_gib()); results.append(r)
            (Path(runs_dir) / TASKS[r['task']].out_subdir / 'bench.json').write_text(json.dumps(r, indent=2) + '\n')
            print(f"[bench] {r['task']:<11s} ok={r.get('ok')} solve={r.get('solve_s')}s iters={r.get('iters')} nx={r.get('nx')} total={r.get('total_s')}s err={'yes' if r.get('error') else 'no'}", flush=True)
    wall = time.perf_counter() - t0; cache_files = [p for p in shared_cache.rglob('*') if p.is_file()]
    blk_files = [p for p in cache_files if p.name.startswith('blk_')]
    bf_files = [p for p in cache_files if p.name.startswith('bf_')]
    run_meta = dict(date=time.strftime('%Y-%m-%d'), stamp=stamp, workers=workers, threads_per_worker=threads, anyto_jit=jit_mode,
                    cache_root=str(shared_cache.relative_to(ROOT)), wall_s=round(wall, 2), tasks=tasks, mem_used_before_gib=mem0, mem_used_peak_gib=peak_mem,
                    cache_files=len(cache_files), cache_mib=round(sum(p.stat().st_size for p in cache_files) / 2**20, 2),
                    nlp_cache_files=len(blk_files), nlp_cache_mib=round(sum(p.stat().st_size for p in blk_files) / 2**20, 2),
                    audit_cache_files=len(bf_files), audit_cache_mib=round(sum(p.stat().st_size for p in bf_files) / 2**20, 2),
                    home_cache_anyto_jit_exists=(Path.home() / '.cache' / 'anyto_jit').exists())
    prev, runs = {}, []
    if merge and (BENCH_DIR / 'anytask_to_bench.json').is_file():
        try:
            old = json.loads((BENCH_DIR / 'anytask_to_bench.json').read_text())
            prev, runs = {r['task']: r for r in old.get('tasks', [])}, old.get('meta', {}).get('runs', [])
        except Exception: pass
    prev.update({r['task']: r for r in results}); meta = dict(system=system_info(), runs=runs + [run_meta])
    write_tables(list(prev.values()), meta)
    return dict(meta=meta, results=results)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Cold-start AnyTask TO benchmark')
    ap.add_argument('tasks', nargs='*'); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--threads', type=int, default=2); ap.add_argument('--max-iter', type=int, default=None); ap.add_argument('--no-merge', action='store_true')
    a = ap.parse_args(argv)
    run_benchmark(a.tasks or None, workers=a.workers, threads=a.threads, max_iter=a.max_iter, merge=not a.no_merge)


if __name__ == '__main__':
    main(sys.argv[1:])
