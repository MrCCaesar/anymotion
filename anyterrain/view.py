"""Offline, synchronized MuJoCo replay and contact diagnostics."""

import base64
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from .spec import TerrainTask, load_robot, profile, supports

COLORS = ('#008478', '#d66623', '#3f67c8', '#a34c97')


def render(folder, fps=30):
    import mujoco as mj

    folder = Path(folder)
    task = TerrainTask.read(folder / 'config.json')
    r = load_robot(task.robot)
    model = mj.MjModel.from_xml_path(str(folder / 'scene.xml'))
    data = mj.MjData(model)
    # Spokes follow the actual rolling bodies in support order, including
    # models whose joint and force arrays use different permutations.
    wheels = []
    for spec in supports(r):
        if spec.rolling_joint:
            body = model.joint(spec.rolling_joint).bodyid[0]
            wheels.append((data.body(int(body)), spec))
    traj = np.load(folder / 'dense.npz')
    t = traj['time_s']
    q = np.empty((len(t), r.nq))
    q[:, :3] = traj['root_position']
    q[:, 3:7] = traj['root_quaternion_wxyz'][:, [1, 2, 3, 0]]
    q[:, r.iq] = traj['joint_position']
    forces = traj['contact_force'].reshape(len(t), -1, 3)
    points = traj['contact_position']
    support = traj['support_mask']
    colors = np.array([[int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)] + [1] for c in COLORS], np.float32)
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 104, -11, 1.68
    if r.name.startswith('tron2_'):
        camera.distance = 2.30
    if r.name == 'beni':
        camera.distance = 0.58 if task.terrain.width < 1.0 or task.terrain.kind != 'stairs' else 0.85
    if r.name == 'g1':
        camera.azimuth, camera.elevation, camera.distance = 105, -10, 3.15
    model.vis.headlight.diffuse[:] = 0.38
    model.vis.headlight.ambient[:] = 0.26
    model.vis.quality.shadowsize = 1024
    model.vis.quality.offsamples = 2 if task.terrain.kind == 'stairs' and r.name != 'g1' else 0
    if r.name == 'tron2_sf' and task.terrain.kind == 'rough':
        camera.azimuth, camera.elevation, camera.distance = 119, -17, 1.86
        model.vis.headlight.diffuse[:] = 0.5
        model.vis.headlight.ambient[:] = 0.38
        model.vis.quality.offsamples = 2
        floor = model.material('studio_floor_mat')
        floor.texrepeat[:] = 4
        model.geom_matid[model.geom_type == mj.mjtGeom.mjGEOM_HFIELD] = floor.id
    if r.name == 'tron2_sf' and task.terrain.kind == 'step_stone':
        camera.azimuth, camera.elevation, camera.distance = 115, -13, 2.0
        model.vis.headlight.diffuse[:] = 0.5
        model.vis.headlight.ambient[:] = 0.38
        # Lighter platforms make the dark sole and its clearance visible.
        platforms = (model.geom_bodyid == 0) & (model.geom_type == mj.mjtGeom.mjGEOM_BOX)
        model.geom_rgba[platforms, :3] += 0.22
    frames = round(t[-1] * fps)
    ids = np.rint(np.interp(np.linspace(0, t[-1], frames), t, np.arange(len(t)))).astype(int)
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        '-v',
        'error',
        '-y',
        '-f',
        'rawvideo',
        '-pix_fmt',
        'rgb24',
        '-s',
        '640x416',
        '-r',
        str(fps),
        '-i',
        '-',
        '-c:v',
        'libx264',
        '-pix_fmt',
        'yuv420p',
        '-crf',
        '17',
        '-preset',
        'fast',
        '-g',
        '12',
        '-threads',
        '2',
        '-movflags',
        '+faststart',
        str(folder / 'ascent.mp4'),
    ]
    with mj.Renderer(model, 416, 640) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in ids:
            data.qpos[:] = r.q_to_mj(q[i])
            camera.lookat[:] = q[i, :3] + ([0.01, 0, -0.012] if r.name == 'beni' else [0.04, 0, -0.10])
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            sc = renderer.scene
            for wheel, e in wheels:
                R = wheel.xmat.reshape(3, 3)
                offset = np.asarray(e.hub_offset)
                side = np.sign(offset[1])
                start = wheel.xpos + R @ offset + side * (e.half_width + 0.003) * R[:, 1]
                g = sc.geoms[sc.ngeom]
                kind = mj.mjtGeom.mjGEOM_CAPSULE
                mj.mjv_initGeom(
                    g,
                    kind,
                    np.zeros(3),
                    start,
                    np.eye(3).ravel(),
                    np.array([1.0, 0.55, 0.035, 1.0], np.float32),
                )
                mj.mjv_connector(
                    g, kind, min(0.005, e.radius * 0.055), start, start + 0.88 * e.radius * R[:, 0]
                )
                sc.ngeom += 1
            for j in np.flatnonzero(support[i]):
                pos = points[i, j] + [0, 0, 0.004]
                g = sc.geoms[sc.ngeom]
                mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), pos, np.eye(3).ravel(), colors[j])
                mj.mjv_connector(
                    g,
                    mj.mjtGeom.mjGEOM_ARROW,
                    0.003 if r.name == 'beni' else 0.008,
                    pos,
                    pos
                    + (
                        0.005
                        if r.name == 'beni'
                        else 0.0008
                        if r.name == 'g1' or r.name.startswith('tron2_')
                        else 0.00135
                    )
                    * forces[i, j],
                )
                sc.ngeom += 1
            proc.stdin.write(renderer.render().tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Video encoding failed')
    return folder / 'ascent.mp4'


def description(t):
    if t.kind == 'stairs':
        return 'Stair ascent', f'{t.steps} steps · {100 * t.depth:g} cm tread · {100 * t.height:g} cm rise'
    if t.kind == 'step_stone':
        return (
            'Step Stone',
            f'{len(t.heights)} stones · {100 * t.depth:g} × {100 * t.width:g} cm · {100 * t.gap:g} cm gaps · {min(t.heights) * 100:g} to {max(t.heights) * 100:g} cm',
        )
    size = f'{t.length:g} × {t.width:g} m'
    if t.kind == 'rough':
        return (
            'Rough terrain',
            f'{size} · ±{100 * t.amplitude:g} cm · {100 * t.correlation_length:g} cm scale · Seed {t.seed}',
        )
    return 'Ramp', f'{size} · {t.angle_deg:g}° · {t.rise:.2f} m rise'


def compare(folders, output):
    """Bundle native videos, synchronized traces and audit results in one offline page."""
    folders = list(map(Path, folders))
    if any(TerrainTask.read(p / 'config.json').robot == 'g1' for p in folders):
        from .g1_view import compare_g1

        return compare_g1(folders, output)
    groups = {}
    courses = {}
    unsolved = []
    for folder in folders:
        config = TerrainTask.read(folder / 'config.json')
        key = (config.robot, config.terrain, config.style.min_normal_force_n, config.style.contact_gap_tol_m)
        scaled = config.course_id.endswith('_03')
        group = (config.robot, config.terrain.kind, scaled)
        if courses.setdefault(group, key) != key:
            raise ValueError('Use the same geometry and thresholds within each comparison group')
        label, dimensions = description(config.terrain)
        if scaled:
            label += ' (0.3x)'
        robot = load_robot(config.robot)
        model = profile(robot)
        runs = groups.setdefault(
            group,
            {
                'robot': config.robot.upper(),
                'legs': [s.name for s in model.supports],
                'label': label,
                'dimensions': dimensions,
                'stones': len(config.terrain.heights) if config.terrain.kind == 'step_stone' else 0,
                'force': config.style.min_normal_force_n,
                'gap': 1000 * config.style.contact_gap_tol_m,
                'runs': [],
                'rejected': [],
            },
        )['runs']
        audit = folder / 'verification.json'
        meta = json.loads(audit.read_text()) if audit.exists() else None
        if not (folder / 'solution.npz').exists() and (folder / 'history.json').exists():
            last = json.loads((folder / 'history.json').read_text())[-1]
            reason = last['status']
            if meta and meta['failures']:
                reason = 'Failed checks · ' + ', '.join(meta['failures'])
            elif last['ok']:
                raise ValueError(f'Missing accepted mesh: {folder}')
            unsolved.append(
                [config.robot.upper(), label + ' · ' + dimensions, config.style.preset, reason, last['iters']]
            )
            groups[group]['rejected'].append(config.style.preset + ' · ' + reason.replace('_', ' '))
            continue
        if meta is None:
            raise ValueError(f'Missing audit: {folder}')
        if meta['failures']:
            raise ValueError(f'Unverified trajectory: {folder}')
        if not (folder / 'ascent.mp4').exists():
            render(folder)
        tr = np.load(folder / 'dense.npz')
        traces = np.column_stack(
            (
                tr['time_s'],
                tr['support_count'],
                tr['contact_force'][:, 2::3],
                tr['support_mask'],
                tr['pitch_deg'],
                tr['com'][:, 2],
                tr['com_accel_z'],
                tr['force_residual'] * 100,
                tr['contact_surface_id'],
            )
        )
        if 'wheel_speed' in tr:
            traces = np.column_stack(
                (
                    traces,
                    tr['wheel_speed'],
                    tr['rolling_distance'],
                    np.where(tr['support_mask'], tr['slip_speed'], 0),
                    tr['hub_speed_x'],
                    100
                    * abs(
                        tr['joint_torque_ff'][:, model.wheel_indices]
                        / robot.tau_max[list(model.wheel_indices)]
                    ),
                )
            )
        elif config.robot == 'tron2_sf' and 'slip_speed' in tr:
            traces = np.column_stack((traces, tr['slip_speed']))
        # Keep vertical total separate from local normal loads on inclined surfaces.
        if 'normal_force' in tr:
            traces[:, 2 : 2 + len(model.supports)] = tr['normal_force']
        traces = np.column_stack((traces, tr['contact_force'][:, 2::3].sum(axis=1)))
        runs.append(
            {
                'weight': robot.mass * 9.81,
                'name': config.style.preset,
                'minimum': config.style.min_support,
                'stats': meta,
                'data': traces.round(5).tolist(),
                'video': base64.b64encode((folder / 'ascent.mp4').read_bytes()).decode(),
            }
        )
    if not groups:
        raise ValueError('No trajectories')
    template = Path(__file__).with_name('viewer.html').read_text()
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        template.replace('/*UNSOLVED*/', json.dumps(unsolved).replace('<', r'\u003c'))
        .replace('/*GROUPS*/', json.dumps(list(groups.values()), separators=(',', ':')))
        .replace('/*COLORS*/', json.dumps(COLORS))
    )
    return path
