"""G1 single-mesh regression using the AnyTask pole formulation."""

import json
from pathlib import Path

import casadi as ca
import numpy as np

from anytask.tasks.parkour import four_poles_implicit as legacy
from anyto.collocation import run_ipopt_nlp
from anyto.unified import unpack_motion


def load_seed(path=None):
    # The ordered and autonomous runs share the same numerical initial guess.
    with np.load(path or Path(__file__).with_name('g1_poles_seed.npz')) as data:
        return data['x']


def problem(ordered, seed):
    r, arena = legacy.PolesRobot(), legacy.PolesArena()
    base = legacy.base
    mesh, _ = base.build(r, arena, 42, 5e-6, duration=legacy.DURATION)
    near = base.close_pairs(r, arena, unpack_motion(mesh, seed))
    c, loads = base.build(
        r,
        arena,
        42,
        5e-6,
        4,
        near,
        duration=legacy.DURATION,
        body_interior=True,
        sole_nodes=(1 / 24, 1 / 12, 11 / 12, 23 / 24),
    )
    # An interval with a loaded midpoint must keep the whole sole near
    # its cap even at the unloading endpoint, where endpoint force vanishes.
    fk = r.symbolic(arena)['foot_kin']

    def edges(q, w):
        points = fk(q, ca.SX.zeros(r.nv))[0]
        return [
            (w[i * 4 + j] * (points[9 * i + 2 : 9 * i + 9 : 3] - pole.z_top - 0.00086), -np.inf, 5e-6)
            for i in range(2)
            for j, pole in enumerate(arena.poles)
        ]

    nodes = c.phases[0]['bodies']['g1']['Q']
    for edge in (nodes[:, :-1], nodes[:, 1:]):
        c.nlp.subject_to(edges, [edge, loads[:, 1::2]])
    if ordered:
        # Spatial impulse lower bounds, no time windows or prescribed support assignments.
        for i in range(4):
            c.nlp.subject_to(
                lambda column: [(ca.sum1(column), 0.5, np.inf)], [loads[[i, i + 4]].reshape(-1, 1)]
            )
    return r, arena, c, loads


def solve_jump(out, ordered, seed_path=None, max_iter=180):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    x0 = load_seed(seed_path)
    r, arena, c, loads = problem(ordered, x0)
    options = {
        'ipopt.mu_strategy': 'adaptive',
        'ipopt.mu_max': 2e-7,
        'ipopt.bound_relax_factor': 1e-10,
        'ipopt.bound_push': 1e-8,
        'ipopt.bound_frac': 1e-8,
        'ipopt.slack_bound_push': 1e-8,
        'ipopt.slack_bound_frac': 1e-8,
    }
    x, info = run_ipopt_nlp(c.nlp, x0, max_iter=max_iter, tol=1e-6, ipopt=options)
    print(info, flush=True)
    (out / 'history.json').write_text(json.dumps(info, indent=2))
    if not info['ok']:
        np.savez_compressed(out / 'candidate.npz', x=x)
        raise RuntimeError(f'Unconverged G1 jump. See {out}/history.json')
    np.savez_compressed(out / 'solution.npz', x=x)
    return audit(out, ordered, x, r, arena, c, loads)


def audit(out, ordered, x, r, arena, c, loads):
    base = legacy.base
    xml = arena.build_mujoco_scene(r.mjcf_path, out / 'scene.xml')
    sites, checks = base.inspect_sites(r, arena, c, x, loads)
    tr, events, summary = base.audit(r, arena, unpack_motion(c, x)[0], xml)
    tr['weight_N'] = summary['weight_N']
    flights = [base.flight_metrics(c, tr, e)[0] for e in events if max(e['caps']) < 0]
    if ordered:
        legacy.route(events)
    np.savez_compressed(out / 'collocation.npz', **sites)
    np.savez_compressed(out / 'trajectory.npz', **tr)
    report = dict(collocation=checks, events=events, flights=flights, **summary)
    (out / 'audit.json').write_text(json.dumps(report, indent=2))
    return report
