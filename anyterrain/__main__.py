"""Run a traversal, recheck a saved mesh or bundle an interactive comparison."""

import argparse
import json
import sys
from pathlib import Path

from . import (
    MotionStyle,
    SolverConfig,
    Stairs,
    TerrainTask,
    crossing_task,
    g1_task,
    solve,
)
from .solver import read_mesh
from .spec import PAIR, ROBOTS


def main():
    parser = argparse.ArgumentParser(prog='python -m anyterrain')
    sub = parser.add_subparsers(dest='action', required=True)
    run = sub.add_parser('solve')
    run.add_argument('--config', type=Path, help='Use a JSON task in place of command-line task settings')
    run.add_argument('--robot', choices=ROBOTS, default='as2')
    run.add_argument(
        '--terrain', choices=['stairs', 'ramp', 'rough', 'step_stone', 'poles'], default='stairs'
    )
    run.add_argument('--style', choices=['free', 'walk', 'hybrid', 'crawl', 'stable'])
    run.add_argument('--ordered', action='store_true')
    run.add_argument('--steps', type=int, default=6)
    run.add_argument('--depth', type=float, default=0.30)
    run.add_argument('--height', type=float, default=0.15)
    run.add_argument(
        '--scale', type=float, choices=[0.3, 1.0], default=1.0, help='Scale Beni course geometry only'
    )
    run.add_argument('--min-support', type=int)
    force = run.add_mutually_exclusive_group()
    force.add_argument('--min-normal-force-n', type=float)
    force.add_argument('--min-normal-force-bw', type=float)
    run.add_argument('--max-time', type=float)
    run.add_argument('--warm-start')
    run.add_argument('--out', type=Path)
    check = sub.add_parser('verify')
    check.add_argument('folder', type=Path)
    view = sub.add_parser('compare')
    view.add_argument('folders', type=Path, nargs='+')
    view.add_argument('--out', type=Path, default=Path('comparison.html'))
    args = parser.parse_args()
    if args.action == 'compare':
        from .view import compare

        print(compare(args.folders, args.out))
    elif args.action == 'verify':
        from .verify import verify

        task = TerrainTask.read(args.folder / 'config.json')
        if task.robot == 'g1':
            from .g1 import verify_g1

            report = verify_g1(task, args.folder)
        else:
            report = verify(task, read_mesh(args.folder / 'solution.npz'), args.folder)
        print(json.dumps(report, indent=2))
        if report['failures']:
            raise SystemExit(1)
    else:
        if args.scale != 1 and args.robot != 'beni':
            parser.error('Only Beni supports --scale 0.3')
        if args.config:
            if any(
                arg.startswith('--') and arg.split('=')[0] not in ('--config', '--out')
                for arg in sys.argv[2:]
            ):
                parser.error('Use --config with --out only, or specify the task via flags')
            try:
                task = TerrainTask.read(args.config)
            except ValueError as exc:
                parser.error(str(exc))
        elif args.robot in (*PAIR, 'l2', 'l2w') and args.terrain != 'stairs':
            if (
                args.ordered
                or args.terrain == 'poles'
                or (args.steps, args.depth, args.height) != (6, 0.30, 0.15)
            ):
                parser.error('These options do not apply to straight crossings')
            style = MotionStyle(
                args.style or ('walk' if args.robot in ('l2', 'tron2_sf') else 'hybrid'),
                args.min_support,
                min_normal_force_n=args.min_normal_force_n,
                min_normal_force_bw=args.min_normal_force_bw,
            )
            try:
                task = crossing_task(
                    args.robot, args.terrain, style, args.warm_start, args.max_time, args.scale
                )
            except ValueError as exc:
                parser.error(str(exc))
        elif args.robot in PAIR:
            if args.terrain != 'stairs' or args.ordered:
                parser.error('Use stairs for Tron2 and Beni')
            from .spec import load_robot, profile

            presets = profile(load_robot(args.robot)).styles
            name = args.style or list(presets)[1]
            if name not in presets:
                parser.error(f'Available styles: {list(presets)}')
            stairs = Stairs(
                args.steps,
                round(args.depth * args.scale, 10),
                round(args.height * args.scale, 10),
                2 * args.scale,
            )
            course = 'stairs_03' if args.scale == 0.3 else 'stairs'
            path = Path('outputs/anyterrain/phase5') / args.robot / course / name
            source = args.warm_start
            budget = SolverConfig().max_iter
            n, T = {
                'tron2_sf': (288, 6.3),
                'tron2_wf': (180, 8.0),
                'beni': (120, 2.4 if args.scale == 0.3 else 4.0),
            }[args.robot]
            if (path / 'config.json').is_file() and not source:
                saved = TerrainTask.read(path / 'config.json')
                if saved.terrain == stairs:
                    budget = saved.solver.max_iter
                    n, T, source = saved.solver.intervals, saved.duration[1], saved.solver.warm_start
            if source:
                import numpy as np

                with np.load(source) as initial:
                    n = initial['F'].shape[1] - 1
            style = MotionStyle(
                name,
                args.min_support,
                min_normal_force_n=args.min_normal_force_n,
                min_normal_force_bw=args.min_normal_force_bw,
            )
            task = TerrainTask(
                args.robot,
                stairs,
                style,
                (1.5, T if args.max_time is None else args.max_time),
                SolverConfig(n, source, budget),
            )
        elif args.robot == 'g1':
            from dataclasses import replace

            if args.min_normal_force_n is not None or args.min_normal_force_bw is not None:
                parser.error('G1 uses the original 5 N gate')
            if (args.steps, args.depth, args.height) != (6, 0.30, 0.15):
                parser.error('G1 supports the original six-step course only')
            if args.terrain == 'step_stone':
                parser.error('Use --terrain poles for G1')
            try:
                task = g1_task(args.terrain, args.style or 'free', args.ordered, args.warm_start)
            except ValueError as exc:
                parser.error(str(exc))
            if args.min_support is not None and args.min_support != task.style.min_support:
                parser.error('G1 Free uses minimum 0 and Walk/Stable use minimum 1')
            if args.max_time is not None:
                if args.terrain == 'poles':
                    parser.error('The original jump regression optimizes time in [2.35,6] s')
                task = replace(task, duration=(1.5, args.max_time))
        else:
            if args.ordered or args.terrain == 'poles' or args.style == 'stable':
                parser.error('Use --robot g1 for these options')
            if args.robot == 'l2' and (args.terrain != 'stairs' or args.style == 'hybrid'):
                parser.error('Use Free/Walk/Crawl stairs for L2')
            if args.robot == 'l2w' and (args.terrain != 'stairs' or args.style == 'walk'):
                parser.error('Use Free/Hybrid/Crawl stairs for L2W')
            style = MotionStyle(
                args.style or ('hybrid' if args.robot in ('as2w', 'l2w') else 'walk'),
                args.min_support,
                min_normal_force_n=args.min_normal_force_n,
                min_normal_force_bw=args.min_normal_force_bw,
            )

            if (
                args.robot in ('l2', 'l2w')
                and not args.warm_start
                and (args.steps, args.depth, args.height) == (6, 0.3, 0.15)
            ):
                seed = Path('outputs/anyterrain/phase5') / args.robot / 'stairs' / style.preset / 'seed.npz'
                if seed.exists():
                    args.warm_start = str(seed)
            task = (
                crossing_task(args.robot, args.terrain, style, args.warm_start, args.max_time)
                if args.terrain != 'stairs'
                else TerrainTask(
                    args.robot,
                    Stairs(args.steps, args.depth, args.height),
                    style,
                    duration=(1.5, args.max_time) if args.max_time is not None else None,
                    solver=SolverConfig(warm_start=args.warm_start),
                )
            )
        print(json.dumps(solve(task, args.out).report, indent=2))


if __name__ == '__main__':
    main()
