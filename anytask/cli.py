"""Unified CLI for AnyTask: python -m anytask <task|domain|all|list|sweep|mimic|benchmark|train> [options]."""
import argparse, dataclasses, json
from pathlib import Path
from .registry import DOMAINS, TASKS, default_out_dir, load_task_module, tasks_in_domain


def _run_sweep(task: str, param: str, values: list[float], out_dir: Path | None, dry_run: bool, max_iter: int | None):
    mod = load_task_module(task)
    out = out_dir or (Path('outputs/anytask/sweeps') / task)
    out.mkdir(parents=True, exist_ok=True)
    pb0 = mod.make_problem()
    results = []
    for val in values:
        arena = dataclasses.replace(pb0.arena, **{param: val}) if hasattr(pb0.arena, param) else pb0.arena
        pb = dataclasses.replace(pb0, arena=arena)
        nlp, ph = mod.build(pb)
        row = dict(task=task, param=param, value=val, nx=int(nlp.nx), n_phases=len(ph), mode='build_only' if dry_run else 'solve')
        if not dry_run and hasattr(mod, 'solve'):
            _, meta = mod.solve(pb, max_iter=max_iter or 400, verbose=False)
            row.update(ok=bool(meta.get('ok')), iters=int(meta.get('iters', 0)), wall_s=round(float(meta.get('wall_s', 0.0)), 3))
        results.append(row)
    summary = dict(task=task, param=param, values=values, results=results)
    (out / 'sweep.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    import sys
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in ('benchmark', 'train'):
        if raw_argv[0] == 'benchmark':
            from .bench import main as bench_main
            bench_main(raw_argv[1:])
            return
        from .mimic.track import main as train_main
        train_main(raw_argv[1:])
        return
    ap = argparse.ArgumentParser(description='AnyTask: 3D terrain, apparatus, live-tool, and multi-robot trajectory synthesis')
    ap.add_argument('target', help=f'Task name, domain {DOMAINS}, "all", "list", "sweep", "mimic", "benchmark", or "train"')
    ap.add_argument('extra', nargs='*', help='For sweep/mimic/benchmark/train: task names')
    ap.add_argument('--param', default='friction', help='Arena parameter name for sweep')
    ap.add_argument('--values', default='0.75,0.85,0.95', help='Comma-separated float values for sweep')
    ap.add_argument('--dry-run', action='store_true', help='Build-only validation for sweep')
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--max-iter', type=int, default=None)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--render-only', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    args, unknown = ap.parse_known_args(raw_argv)
    if unknown:
        ap.error(f'unrecognized arguments: {" ".join(unknown)}')
    if args.target == 'list':
        for dom in DOMAINS:
            print(f'[{dom}] ' + ', '.join(tasks_in_domain(dom)))
        return
    if args.target == 'sweep':
        task = args.extra[0] if args.extra else 'poles'
        vals = [float(v) for v in args.values.split(',') if v.strip()]
        _run_sweep(task, args.param, vals, args.out, args.dry_run, args.max_iter)
        return
    if args.target == 'mimic':
        from .mimic.export_web import export_mimic_web
        names = args.extra or ['poles', 'wallflip', 'halfpipe', 'twinbar']
        for nm in names:
            res = export_mimic_web(nm, verify=True)
            print(json.dumps(res, indent=2))
        return
    names = list(TASKS) if args.target == 'all' else (tasks_in_domain(args.target) if args.target in DOMAINS else [args.target])
    for nm in names:
        mod = load_task_module(nm)
        out_dir = args.out if (args.out is not None and len(names) == 1) else (args.out / TASKS[nm].out_subdir if args.out else default_out_dir(nm))
        mod.run_extension(out_dir=out_dir, max_iter=args.max_iter, fps=args.fps, render_only=args.render_only, verbose=not args.quiet)


if __name__ == '__main__':
    main()
