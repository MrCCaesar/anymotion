"""Render matched AS2 replays and export the diagnostic data for an offline comparison."""

import base64
import json

import casadi as ca
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from anytask.tasks.parkour import stairs_implicit as base
from anytask.tasks.parkour.stairs_viz import COLORS, scene
from anytask.tasks.parkour.stairs_walk import OUT
from anyto.viz import save_studio_mp4


def movie(r, tr, path, fps=30):
    model = scene(r, path.parent)
    data, cam = mj.MjData(model), mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 108, -13, 1.93
    if r.name == 'as2w':
        cam.distance = 2.18
    t = tr['t']
    indices = np.rint(np.interp(np.arange(0, t[-1], 1 / fps), t, np.arange(len(t)))).astype(int)
    frames = []
    colors = [np.array([int(x[i : i + 2], 16) / 255 for i in (1, 3, 5)] + [1.0], np.float32) for x in COLORS]
    with mj.Renderer(model, 448, 800) as renderer:
        for i in indices:
            q = tr['Q'][i]
            cam.lookat[:] = [q[0] + 0.06, 0, q[2] - 0.105]
            data.qpos[:] = r.q_to_mj(q)
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            sc = renderer.scene
            if r.name == 'as2w':
                for ee in r.ee:
                    wheel = data.body(ee.name + '_foot')
                    R = wheel.xmat.reshape(3, 3)
                    side = 1 if ee.name.endswith('L') else -1
                    # A visible spoke fixed to the wheel frame, outside the sidewall.
                    start = wheel.xpos + side * 0.082 * R[:, 1]
                    geom = sc.geoms[sc.ngeom]
                    mj.mjv_initGeom(
                        geom,
                        mj.mjtGeom.mjGEOM_CAPSULE,
                        np.zeros(3),
                        start,
                        np.eye(3).ravel(),
                        np.array([1.0, 0.60, 0.07, 1.0], np.float32),
                    )
                    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, 0.004, start, start + 0.074 * R[:, 0])
                    sc.ngeom += 1
            for j, code in enumerate(tr['contact'][i]):
                if code < 0:
                    continue
                start = np.r_[tr['xy'][i, j], code * base.RISE + 0.003]
                geom = sc.geoms[sc.ngeom]
                mj.mjv_initGeom(
                    geom, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), start, np.eye(3).ravel(), colors[j]
                )
                mj.mjv_connector(
                    geom,
                    mj.mjtGeom.mjGEOM_ARROW,
                    0.009,
                    start,
                    start + 0.0015 * tr['F'][i, 3 * j : 3 * j + 3],
                )
                sc.ngeom += 1
            frames.append(renderer.render())
    save_studio_mp4(frames, path, fps=fps)


def strides(xy, active):
    lengths = []
    for j in range(4):
        swings = np.flatnonzero(np.diff(np.r_[False, ~active[:, j], False])).reshape(-1, 2)
        for a, b in swings:
            if a > 0 and b < len(xy):
                lengths.append(np.linalg.norm(xy[b, j] - xy[a - 1, j]))
    return lengths


def diagnostics(r, tr):
    q = ca.SX.sym('q', r.nq)
    com = r.com_fn(q, *r.tree.sx_frames_fk(q)[:2])
    t = tr['t']
    height = np.asarray(com.map(len(t))(tr['Q'].T))[2]
    roll, pitch, _ = Rotation.from_quat(tr['Q'][:, 3:7]).as_euler('xyz', degrees=True).T
    f = tr['fz']
    active = tr['contact'] >= 0
    count = active.sum(axis=1)
    total = f.sum(axis=1)
    # The linear RNEA residual is returned in world axes.
    az = (total + tr['base_residual'][:, 2]) / r.mass - base.G

    def duration(n):
        return np.diff(t)[count[:-1] == n].sum()

    lengths = strides(tr['xy'], active)
    stats = {
        'time_s': t[-1],
        'flight_s': duration(0),
        'single_s': duration(1),
        'min_support': int(count.min()),
        'peak_mg': total.max() / (r.mass * base.G),
        'peak_pitch_deg': abs(pitch).max(),
        'peak_roll_deg': abs(roll).max(),
        'peak_az': abs(az).max(),
        'rms_az': np.sqrt(np.mean(az**2)),
        'stride_cm': max(lengths) * 100,
        'swings': len(lengths),
        'max_force_pct': tr['force_ratio'].max() * 100,
        'max_moment_pct': tr['moment_ratio'].max() * 100,
        'gap_mm': abs(tr['gap'][active]).max() * 1000,
        'slip_mps': tr['speed'][active].max(),
        'depth_mm': tr['penetration'].max() * 1000,
    }
    data = np.column_stack(
        [
            t,
            f,
            tr['contact'],
            height,
            az,
            pitch,
            roll,
            100 * tr['force_ratio'],
            100 * tr['moment_ratio'],
            count,
        ]
    )
    return stats, data.round(6).tolist()


def page(r, out=OUT, measure=diagnostics):
    stats, rows = [], []
    for path in [base.OUT / r.name, out]:
        with np.load(path / 'trajectory_250hz.npz') as tr:
            metrics, data = measure(r, tr)
        stats.append(metrics)
        rows.append(data)
    results = {
        'original': stats[0],
        'walk': stats[1],
        'validation': json.loads((out / 'coverage.json').read_text()),
    }
    (out / 'comparison.json').write_text(json.dumps(results, indent=2) + '\n')
    html = (out / 'work/comparison.html').read_text()
    for key in ['original', 'walk']:
        html = html.replace('@' + key + '@', base64.b64encode((out / (key + '.mp4')).read_bytes()).decode())
    for key, item in [('data', rows), ('stats', stats), ('bounds', results['validation'])]:
        html = html.replace('@' + key + '@', json.dumps(item, separators=(',', ':')))
    (out / 'comparison.html').write_text(html)


if __name__ == '__main__':
    r = base.robot('as2')
    for path, name in [(base.OUT / 'as2', 'original'), (OUT, 'walk')]:
        movie(r, dict(np.load(path / 'trajectory_250hz.npz')), OUT / (name + '.mp4'))
    page(r)
