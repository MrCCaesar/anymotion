"""Unified task registry and domain catalog for AnyTask.

Explicit bar/rung/hold/trapeze/high-ledge ``sim_cfg['grip']`` entries represent sim-only bilateral
latch abstractions for finger-less rigid palm proxies whenever Stage-1 TO uses a wrap/hook force cone
(and tension-only tethers for ``spiderman``). Coulomb-friction ground, pole, wall, and low/medium vault
contacts use pure unilateral MuJoCo contact.
"""
import importlib
from dataclasses import dataclass, field
from pathlib import Path
from anytask.robots import ROOT


@dataclass(frozen=True)
class TaskEntry:
    name: str
    domain: str
    module: str
    out_subdir: str
    title: str
    robot: str = 'g1'
    actors: tuple[tuple[str, str, str], ...] = ()
    props: tuple[tuple[str, str], ...] = ()
    traj_file: str = 'trajectory_250hz.npz'
    time_key: str = 't'
    tau_keys: tuple[str, ...] = ('tau_ff',)
    sim_cfg: dict = field(default_factory=dict)

    @property
    def actor_specs(self) -> tuple[tuple[str, str, str], ...]:
        return self.actors or ((self.robot, '', 'Q'),)


TASKS: dict[str, TaskEntry] = {
    # Parkour & complex 3D terrain
    'poles': TaskEntry('poles', 'parkour', 'anytask.tasks.parkour.poles', 'parkour/poles', 'Plum-Blossom Poles Parkour'),
    'climb': TaskEntry('climb', 'parkour', 'anytask.tasks.parkour.climb', 'parkour/climb', 'Overhanging Bouldering Dyno',
                       sim_cfg=dict(grip=('hand',), grip_geoms=('hold_',), grip_dist=0.06)),
    'wallbounce': TaskEntry('wallbounce', 'parkour', 'anytask.tasks.parkour.wallbounce', 'parkour/wallbounce', 'Chimney Wall-Bounce'),
    'wallflip': TaskEntry('wallflip', 'parkour', 'anytask.tasks.parkour.wallflip', 'parkour/wallflip', 'Wall-Kick Backflip'),
    'webster': TaskEntry('webster', 'parkour', 'anytask.tasks.parkour.webster', 'parkour/webster', 'Webster Frontflip'),
    'vault': TaskEntry('vault', 'parkour', 'anytask.tasks.parkour.vault', 'parkour/vault', '3-Wall Parkour Vault',
                       sim_cfg=dict(grip=('hand',), grip_geoms=('wall_high',), grip_dist=0.065)),
    # 3D apparatus & non-classical physics
    'twinbar': TaskEntry('twinbar', 'apparatus', 'anytask.tasks.apparatus.twinbar', 'apparatus/twinbar', 'Twin High-Bar Kovacs',
                         sim_cfg=dict(grip=('hand',), grip_bodies=('twinbar',))),
    'thomas': TaskEntry('thomas', 'apparatus', 'anytask.tasks.apparatus.thomas', 'apparatus/thomas', 'Periodic Thomas Flair'),
    'diving': TaskEntry('diving', 'apparatus', 'anytask.tasks.apparatus.diving', 'apparatus/diving', '10 m Platform Diving'),
    'ladder': TaskEntry('ladder', 'apparatus', 'anytask.tasks.apparatus.ladder', 'apparatus/ladder', 'Inverted 4-Limb Ladder Climb',
                        actors=(('g1', '', 'q_full'),), traj_file='dense.npz', time_key='time_s', tau_keys=('joint_torque_ff',),
                        sim_cfg=dict(grip=('hand',), grip_bodies=('ladder',))),
    'spiderman': TaskEntry('spiderman', 'apparatus', 'anytask.tasks.apparatus.spiderman', 'apparatus/spiderman', 'Pendulum Web-Swing',
                           sim_cfg=dict(tether=True)),
    'halfpipe': TaskEntry('halfpipe', 'apparatus', 'anytask.tasks.apparatus.halfpipe', 'apparatus/halfpipe', '360-Deg Loop-the-Loop', 'l2w'),
    # Coupled multi-body & multi-robot
    'tosscatch': TaskEntry('tosscatch', 'multibody', 'anytask.tasks.multibody.tosscatch', 'multibody/tosscatch', 'Coupled G1+Beni 1080 Toss-Catch',
                           actors=(('g1', '', 'Qg'), ('beni', 'beni_', 'Qb')), tau_keys=('tau_g', 'tau_b')),
    'hookladder': TaskEntry('hookladder', 'multibody', 'anytask.tasks.multibody.hookladder', 'multibody/hookladder', '3-Story Firefighter Hook-Ladder',
                            props=(('hook_ladder', 'Q_lad'),),
                            sim_cfg=dict(grip=('hand',), grip_bodies=('hook_ladder',), grip_geoms=('sill_ledge_',), grip_dist=0.075,
                                         prop_latches=(('hook_ladder', ('sill_ledge_',), 0.08,
                                                        ((-0.125, -0.10, 0.033), (-0.125, 0.10, 0.033), (0.0, 0.0, -0.50))),))),
    'trapeze': TaskEntry('trapeze', 'multibody', 'anytask.tasks.multibody.trapeze', 'multibody/trapeze', 'Dual-G1 Flying Trapeze',
                         actors=(('g1', '', 'Q_fly'), ('g1', 'cat_', 'Q_cat')),
                         props=(('fly_trapeze_rig', 'Q_rig_fly'), ('cat_trapeze_rig', 'Q_rig_cat')),
                         tau_keys=('tau_f', 'tau_c'),
                         sim_cfg=dict(grip=('hand', 'foot'), grip_geoms=('fly_bar', 'cat_bar', 'cat_cradle_', 'cat_left_hand_col', 'cat_right_hand_col'), grip_dist=0.06)),
}

DOMAINS = ('parkour', 'apparatus', 'multibody')


def default_out_dir(name: str) -> Path:
    return ROOT / 'outputs' / 'anytask' / 'tasks' / TASKS[name].out_subdir


def load_task_module(name: str):
    if name not in TASKS:
        raise KeyError(f'Unknown AnyTask task {name!r}; choose from {sorted(TASKS)}')
    return importlib.import_module(TASKS[name].module)


def tasks_in_domain(domain: str) -> list[str]:
    return [k for k, v in TASKS.items() if v.domain == domain]
