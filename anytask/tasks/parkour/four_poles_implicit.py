"""Single full-body contact-implicit mesh across all four AnyTask poles."""

import json
from pathlib import Path

import numpy as np

from anytask import G, fd_vel_acc, run_ipopt_nlp
from anytask.tasks.parkour import two_poles_implicit as base
from anytask.tasks.parkour.poles import PolesArena, PolesRobot
from anyto.unified import unpack_motion

OUT = Path("outputs/anytask/four_poles_implicit")
DURATION = (2.35, 6.0)


def initial_guess(r, arena, n):
    """Smooth spatial interpolation only. No support labels or zero-force window."""
    q0, _ = base.endpoints(r, arena)
    T = 4.1
    t = np.linspace(0, 1, n + 1)
    Q = np.repeat(q0[:, None], n + 1, axis=1)
    for j in range(arena.n_poles - 1):
        u = np.clip((arena.n_poles - 1) * t - j, 0, 1)
        s = (1 + np.tanh(7 * (u - 0.5)) / np.tanh(3.5)) / 2
        Q[:3] += (arena.pole_top(j + 1) - arena.pole_top(j))[:, None] * s
        Q[2] += 1.25 * s * (1 - s)
    V, A = fd_vel_acc(r.tree, Q, T * t, v0=0.0, v1=0.0)
    F = np.zeros((9, n + 1))
    F[2::3] = r.mass * G / 6
    return [
        {
            "T": T,
            "bodies": {"g1": {"Q": Q, "V": V, "A": A}},
            "contacts": {s: {"F": F} for s in ("left", "right")},
        }
    ]


def route(events):
    """Collapse foot switches on a single cap. Reject bridges and skipped poles."""
    runs = []
    for event in events:
        caps = set(event["caps"]) - {-1}
        if len(caps) > 1:
            raise ValueError(f"Simultaneous support across poles: {event}")
        if runs and max(runs[-1]["caps"]) == max(event["caps"]):
            runs[-1]["end_s"] = event["end_s"]
        else:
            runs.append(event.copy())
    sequence = [max(e["caps"]) for e in runs]
    if sequence != [0, -1, 1, -1, 2, -1, 3] or events[-1]["caps"] != [3, 3]:
        raise ValueError(f"Incomplete jump sequence: {events}")
    return runs


def measure(c, tr, events, sites):
    """Check all flights against independent ballistic arcs and quantify each support."""
    runs = route(events)
    flights, supports = [], []
    tr["ballistic_com"] = np.full_like(tr["com"], np.nan)
    tr["flight_id"] = np.full(len(tr["t"]), -1, dtype=int)
    for run in runs:
        cap = max(run["caps"])
        if cap < 0:
            values, ii, reference = base.flight_metrics(c, tr, run)
            tr["ballistic_com"][ii] = reference
            tr["flight_id"][ii] = len(flights)
            flights.append(values)
        else:
            t = tr["t"]
            active = (t >= run["start_s"]) & (t <= run["end_s"])
            f = tr["fz_N"][active].sum(axis=1)
            load = sites["load_bw"][:, :, cap].sum(axis=1) * tr["weight_N"]
            # Simpson integration on the complete mesh, independent of the threshold.
            impulse = (
                (load[0] + load[-1] + 4 * load[1::2].sum() + 2 * load[2:-1:2].sum())
                * t[-1]
                / (3 * (len(load) - 1))
            )
            supports.append(
                {
                    "pole": cap,
                    "start_s": run["start_s"],
                    "end_s": run["end_s"],
                    "peak_N": float(f.max()),
                    "impulse_Ns": float(impulse),
                }
            )
    return runs, flights, supports


def export(r, arena, c, x, L, history):
    from anytask.tasks.parkour.four_poles_viz import ballistic_plot, render

    xml = arena.build_mujoco_scene(r.mjcf_path, OUT / "work" / "scene.xml")
    sites, checks = base.inspect_sites(r, arena, c, x, L)
    tr, events, summary = base.audit(r, arena, unpack_motion(c, x)[0], xml)
    tr["weight_N"] = summary["weight_N"]
    runs, flights, supports = measure(c, tr, events, sites)
    report = {
        "solver": history,
        "collocation": checks,
        "audit_250hz": summary,
        "threshold_N": 5.0,
        "timeline": events,
        "supports": supports,
        "flights": flights,
    }
    data = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "report.json").write_text(data + "\n", encoding="utf-8")
    print(data, flush=True)
    np.savez_compressed(OUT / "collocation.npz", **sites)
    np.savez_compressed(OUT / "trajectory_250hz.npz", **tr)
    base.diagnostics(tr, sites, events, OUT)
    ballistic_plot(tr, flights, OUT)
    render(r, xml, tr, runs, OUT)


def solve(r, arena):
    # Add the last sole checks only after the full interior envelope is feasible.
    n = 42
    c, x, _, history = base.solve(r, arena, n, guess=initial_guess, duration=DURATION, body_interior=True)
    near = base.close_pairs(r, arena, unpack_motion(c, x))
    eps = history[-1]["eps_m"]
    samples = (1 / 24, 1 / 12, 11 / 12, 23 / 24)
    refined, loads = base.build(
        r, arena, n, eps, 4, near, duration=DURATION, body_interior=True, sole_nodes=samples
    )
    # Only constraints were added, so all decision variables retain their original indices.
    options = {
        "ipopt.mu_strategy": "adaptive",
        "ipopt.mu_max": 2e-7,
        "ipopt.bound_relax_factor": 1e-10,
        "ipopt.bound_push": 1e-8,
        "ipopt.bound_frac": 1e-8,
        "ipopt.slack_bound_push": 1e-8,
        "ipopt.slack_bound_frac": 1e-8,
    }
    x, info = run_ipopt_nlp(refined.nlp, x, max_iter=400, tol=1e-6, ipopt=options)
    if not info["ok"]:
        raise RuntimeError(info)
    history.append({"eps_m": eps, "interior_nodes": 4, "extra_sole_nodes": samples, **info})
    return refined, x, loads, history


def main():
    (OUT / "work").mkdir(parents=True, exist_ok=True)
    r, arena = PolesRobot(), PolesArena()
    export(r, arena, *solve(r, arena))


if __name__ == "__main__":
    main()
