"""CLI batch runner: .venv/bin/python -m anyflip.to.run --robot l2w [g1 ...] --out DIR [--workers N]."""
import argparse, gc, json, multiprocessing as mp, os, queue
from pathlib import Path

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import numpy as np
from anyflip import load_robot
from anyto import dense_check
from . import tasks
from .solve import export, initial_guess, solve


_ROBOT_CACHE: dict[str, object] = {}


def _get_robot(name: str):
    if name not in _ROBOT_CACHE:
        if len(_ROBOT_CACHE) >= 2:
            _ROBOT_CACHE.pop(next(iter(_ROBOT_CACHE)))
        _ROBOT_CACHE[name] = load_robot(name)
    return _ROBOT_CACHE[name]


def run_one(args):
    robot_name, row, out, max_iter, extra = args
    out = Path(out) / row['id']
    out.mkdir(parents=True, exist_ok=True)
    robot = _get_robot(robot_name)
    task = tasks.parse(row, robot)
    pb = tasks.make_problem(task, robot)
    res = solve(pb, initial_guess(pb), max_iter=max_iter, verbose=False, task_id=task.id,
                ipopt={'ipopt.output_file': str(out / 'ipopt.log'), 'ipopt.file_print_level': 5, **extra})
    dense = export(pb, res, fps=250)
    info = dict(id=task.id, converged=res['ok'], status=res['status'], iters=res['iters'],
                solve_s=round(res['wall'], 1), objective=res['objective'],
                unified=True, n_custom_constraints=res.get('telemetry', {}).get('n_custom_constraints', 0),
                durations=[round(p['T'], 3) for p in res['phases']], **dense_check(robot, dense))
    np.savez(out / 'packet.npz', **export(pb, res))
    np.savez(out / 'dense.npz', **dense)
    (out / 'receipt.json').write_text(json.dumps(info, indent=1))
    gc.collect()
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--robot', nargs='+', required=True)
    ap.add_argument('--targets', type=Path, default=None, help='Optional targets JSON (defaults to anyflip/configs/<robot>.json)')
    ap.add_argument('--out', required=True, help='Output dir; may contain {robot}')
    ap.add_argument('--ids', nargs='*')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--max-iter', type=int, default=5000)
    ap.add_argument('--ipopt', type=json.loads, default={})
    ap.add_argument('--cap', nargs='*', default=[])
    ap.add_argument('--skip-done', action='store_true')
    ap.add_argument('--hint', default=None)
    a = ap.parse_args()
    if len(a.robot) > 1 and '{robot}' not in a.out:
        ap.error('--out must contain {robot} when several robots are given')
    jobs = [(rb, r, Path(a.out.format(robot=rb)), a.max_iter, a.ipopt)
            for rb in a.robot
            for r in (json.loads(a.targets.read_text()) if a.targets else load_robot(rb).spec['targets'])
            if not a.ids or r['id'] in a.ids]
    if a.skip_done:
        jobs = [j for j in jobs if not (j[2] / j[1]['id'] / 'receipt.json').exists()]
    if a.hint:
        jobs.sort(key=lambda j: json.loads(f.read_text())['solve_s'] if (f := Path(a.hint.format(robot=j[0])) / j[1]['id'] / 'receipt.json').exists() else float('inf'), reverse=True)
    cap = {k: int(v) for k, v in (c.split('=') for c in a.cap)}
    busy, running, done = {}, [], queue.Queue()
    if a.workers > 1:
        os.environ.setdefault('ANYTO_THREADS', str(max(1, min(4, max(1, (os.cpu_count() or 4) // 2) // a.workers))))
    with mp.get_context('spawn').Pool(a.workers, maxtasksperchild=32) as pool:
        while jobs or running:
            while len(running) < a.workers:
                k = next((i for i, j in enumerate(jobs) if busy.get(j[0], 0) < cap.get(j[0], a.workers)), None)
                if k is None:
                    break
                j = jobs.pop(k)
                busy[j[0]] = busy.get(j[0], 0) + 1
                running.append(j[0])
                pool.apply_async(run_one, (j,), callback=lambda info, rb=j[0]: done.put((rb, info)),
                                 error_callback=lambda e, rb=j[0], i=j[1]['id']: done.put((rb, dict(id=i, error=repr(e)))))
            rb, info = done.get()
            running.remove(rb)
            busy[rb] -= 1
            print(json.dumps(dict(robot=rb, **info)), flush=True)


if __name__ == '__main__':
    main()
