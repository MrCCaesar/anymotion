"""Declarative terrain courses and full-body stair and terrain traversal."""

from dataclasses import dataclass
from pathlib import Path

from .g1 import g1_task, solve_g1
from .solver import compile_terrain, optimize, save_mesh
from .spec import (
    PAIR,
    ROBOTS,
    MotionStyle,
    RobotProfile,
    SolverConfig,
    SupportSpec,
    TerrainTask,
    load_robot,
    profile,
    support_loads,
    supports,
)
from .terrain import (
    Flat,
    Poles,
    Ramp,
    RoughTerrain,
    Stairs,
    SteppingStones,
    StepStone,
    TerrainSequence,
)
from .traverse import course, crossing_task
from .wheel import kinematics as contact_kinematics

__all__ = [
    'ROBOTS',
    'Flat',
    'MotionStyle',
    'Poles',
    'Ramp',
    'RobotProfile',
    'RoughTerrain',
    'SolverConfig',
    'Stairs',
    'StepStone',
    'SteppingStones',
    'SupportSpec',
    'TerrainResult',
    'TerrainSequence',
    'TerrainTask',
    'compile_terrain',
    'contact_kinematics',
    'course',
    'crossing_task',
    'g1_task',
    'load_robot',
    'profile',
    'solve',
    'support_loads',
    'supports',
]


@dataclass(frozen=True)
class TerrainResult:
    folder: Path
    report: dict

    def visualize(self):
        from .view import compare

        return compare([self.folder], self.folder / 'viewer.html')


def solve(task, out=None):
    from .verify import verify

    folder = (
        Path(out)
        if out
        else Path('outputs/anyterrain')
        / task.robot
        / task.course_id
        / ('ordered' if getattr(task.terrain, 'ordered', False) else task.style.preset)
    )
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f'Choose an empty output directory: {folder}')
    if task.robot in PAIR:
        from .pair import optimize_pair

        report = optimize_pair(task, folder)
        if report['failures']:
            raise RuntimeError(f'Failed checks {report["failures"]}. See {folder / "verification.json"}')
        return TerrainResult(folder, report)
    if task.robot == 'g1':
        report = solve_g1(task, folder)
        if report['failures']:
            raise RuntimeError(f'Failed G1 checks {report["failures"]}. See {folder}/verification.json')
        return TerrainResult(folder, report)
    phase = optimize(task, folder)
    report = verify(task, phase, folder)
    if report['failures']:
        raise RuntimeError(f'Failed checks {report["failures"]}. See {folder / "verification.json"}')
    save_mesh(folder / 'solution.npz', phase)
    return TerrainResult(folder, report)
