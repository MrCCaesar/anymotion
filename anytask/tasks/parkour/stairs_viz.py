"""Physical stair geometry, dense inverse dynamics checks and joint replay."""

import itertools
import json

import mujoco as mj
import numpy as np

from anytask.tasks.parkour.stairs_implicit import DEPTH, EDGES, RISE, STEPS, G, dense
from anyto.math import MOTOR_KNEE
from anyto.viz import finalize_studio_scene, init_studio_scene, xml_geom, xml_lights


def scene(r, out):
    xml = out / 'scene.xml'
    root, _, world = init_studio_scene(
        r.mjcf_path,
        xml,
        friction=r.mu,
        shadowsize=2048,
        headlight={'diffuse': '.42 .42 .42', 'ambient': '.31 .31 .31', 'specular': '.12 .12 .12'},
    )
    xml_lights(world, [((1, -1, 4), (-0.2, 0.3, -1), (0.38, 0.38, 0.38))])
    for j, x in enumerate(EDGES):
        length = DEPTH if j < STEPS - 1 else 1.6
        z = (j + 1) * RISE
        xml_geom(
            world,
            f'step{j + 1}',
            'box',
            pos=(x + length / 2, 0, z / 2),
            size=(length / 2, 1.0, z / 2),
            rgba='0.20 0.32 0.46 1' if j % 2 else '0.28 0.44 0.57 1',
            collide=True,
            friction=r.mu,
        )
        xml_geom(
            world,
            f'edge{j + 1}',
            'box',
            pos=(x + 0.009, 0, z + 0.0002),
            size=(0.009, 1.0, 0.0002),
            rgba='0.98 0.72 0.26 1',
        )
    return mj.MjModel.from_xml_path(str(finalize_studio_scene(root, xml, ensure_actuators=False)))


def penetration(r, model, Q):
    data = mj.MjData(model)
    depths = np.zeros((len(Q), 2))
    for k, q in enumerate(Q):
        data.qpos[:] = r.q_to_mj(q)
        mj.mj_fwdPosition(model, data)
        for contact in data.contact:
            col = int(all(model.geom_bodyid[contact.geom]))
            depths[k, col] = max(depths[k, col], -contact.dist)
    return depths


def audit(r, p, model, *, finite_wheels=False):
    tr = dense(r, p)
    t, Q, V, A, F = (tr[key] for key in ('t', 'Q', 'V', 'A', 'F'))
    kin = r.symbolic()
    n = len(t)
    mg = r.mass * G
    inv = np.asarray(kin['inv_dyn'].map(n)(Q.T, V.T, A.T, F.T)).T
    z, vel = kin['kin'].map(n)(Q.T, V.T)
    speed = np.linalg.norm(np.array(vel).T.reshape(n, 4, 3), axis=2)
    xy = np.array(kin['ee_xy'].map(n)(Q.T)).T.reshape(n, 4, 2)
    tread = np.searchsorted(EDGES, xy[:, :, 0], side='right')
    gap = np.asarray(z).T - RISE * tread
    if finite_wheels:
        from anytask.tasks.parkour.stairs_roll_check import cylinder_gap

        gap, tread = cylinder_gap(r, Q, xy[:, :, 0], np.asarray(z).T)
    fz = F[:, 2::3]
    active = fz > 5
    forces = F.reshape(n, 4, 3)
    depth = penetration(r, model, Q)
    torque = inv[:, r.iv]
    rates = V[:, r.iv] / r.w_max
    normalized = torque / r.tau_max
    joints = Q[:, r.iq]
    base_force = np.linalg.norm(inv[:, :3], axis=1) / mg
    base_moment = np.linalg.norm(inv[:, 3:6], axis=1) / (mg * r.stance_q('Q')[2])
    tr.update(
        fz=fz,
        xy=xy,
        gap=gap,
        speed=speed,
        tau=torque,
        base_residual=inv[:, :6],
        force_ratio=base_force,
        moment_ratio=base_moment,
        contact=np.where(active, tread, -1),
        penetration=depth,
    )
    events = {}
    for i, e in enumerate(r.ee):
        codes = tr['contact'][:, i]
        edges = np.r_[0, np.flatnonzero(np.diff(codes)) + 1, n]
        events[e.name] = [
            {
                'start_s': t[a],
                'end_s': t[min(b, n - 1)],
                'step': int(codes[a]),
                'peak_N': fz[a:b, i].max(),
                'advance_m': xy[b - 1, i, 0] - xy[a, i, 0],
            }
            for a, b in itertools.pairwise(edges)
            if codes[a] >= 0
        ]
    stats = {
        'duration_s': t[-1],
        'samples': n,
        'weight_N': mg,
        'peak_Fz_N': fz.max(),
        'max_force_error_mg': base_force.max(),
        'rms_force_error_mg': np.sqrt(np.mean(base_force**2)),
        'max_moment_error_mgh': base_moment.max(),
        'peak_speed_ratio': abs(rates).max(),
        'peak_torque_ratio': abs(normalized).max(),
        'motor_envelope': abs((1 - MOTOR_KNEE) * normalized + rates).max(),
        'joint_violation_rad': max(0.0, (r.qlo - joints).max(), (joints - r.qhi).max()),
        'friction_violation_N': max(0.0, (abs(forces[:, :, :2]).max(axis=2) - r.mu * fz / np.sqrt(2)).max()),
        'penetration_mm': depth[:, 0].max() * 1000,
        'self_penetration_mm': depth[:, 1].max() * 1000,
        'endpoint_speed': abs(V[[0, -1]]).max(),
        'endpoint_accel': abs(A[[0, -1]]).max(),
        'endpoint_fz_N': fz[[0, -1]].tolist(),
        'max_loaded_gap_mm': 1000 * abs(gap[active]).max(),
        'max_loaded_slip_mps': speed[active].max(),
        'max_weighted_slip_mps': (speed * fz / mg).max(),
        'force_above_1mm_N': fz[gap > 0.001].max(initial=0.0),
        'peak_load_gap_mm': 1000 * abs(fz * gap / mg).max(),
        'support_levels': np.unique(tread[active]).tolist(),
        'events_5N': events,
    }
    return tr, stats


def export(r, phase, history, out, *, finite_wheels=False):
    model = scene(r, out)
    tr, stats = audit(r, phase, model, finite_wheels=finite_wheels)
    np.savez_compressed(out / 'trajectory_250hz.npz', **tr)
    np.savez_compressed(
        out / 'mesh.npz', T=phase['T'], **phase['bodies']['robot'], **phase['contacts']['feet']
    )
    (out / 'report.json').write_text(
        json.dumps(dict(robot=r.name, history=history, **stats), indent=2) + '\n'
    )
    return model, tr, stats


COLORS = ['#1762bc', '#d95729', '#008171', '#8951be']
INK = '#142a40'


def charts(r, tr, out):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    fig = Figure(figsize=(7.04, 7.2), dpi=100, facecolor='white')
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(3, 1, sharex=True, gridspec_kw={'height_ratios': [1.2, 1, 1]})
    fig.subplots_adjust(left=0.115, right=0.94, top=0.79, bottom=0.095, hspace=0.60)
    fig.text(0.06, 0.927, f'{r.name.upper()}   /   Stair ascent', size=22, weight='bold', color=INK)
    fig.text(
        0.06,
        0.874,
        'AnyTO    /    Contact-implicit    /    6 × 0.30 m run, 0.15 m rise',
        size=12,
        color='#566c83',
    )
    t = tr['t']
    a, b, c = axes
    for i, (ee, color) in enumerate(zip(r.ee, COLORS)):
        a.plot(t, tr['fz'][:, i], color=color, label=ee.name, lw=1.65, ls='--' if i % 2 else '-')
        code = tr['contact'][:, i]
        u = np.r_[0, 1 + np.flatnonzero(np.diff(code)), len(t)]
        for j, k in itertools.pairwise(u):
            if code[j] < 0:
                continue
            stop = t[min(k, len(t) - 1)]
            b.barh(i, stop - t[j], left=t[j], height=0.74, color=color)
            if stop - t[j] > 0.035 * t[-1]:
                b.text(
                    (t[j] + stop) / 2, i, str(code[j]), ha='center', va='center', color='white', weight='bold'
                )
    a.legend(
        ncol=4, loc='lower right', bbox_to_anchor=(1, 1), frameon=False, handlelength=1.5, columnspacing=0.95
    )
    a.set_ylim(bottom=0)
    b.set_yticks(range(4), [ee.name for ee in r.ee])
    b.invert_yaxis()
    c.plot(t, tr['force_ratio'] * 100, color=INK, label='Force / mg', lw=1.45)
    c.plot(t, tr['moment_ratio'] * 100, color='#c48612', label='Moment / mgh', lw=1.2)
    c.legend(loc='lower right', bbox_to_anchor=(1, 1), frameon=False, ncol=2)
    c.set_xlim(0, t[-1])
    c.set_ylim(bottom=0)
    c.set_xlabel('Time (s)', color=INK)
    for ax, title in zip(
        axes, ['Vertical force (N)', 'Support above 5 N   /   0 = floor, 1–6 = tread', 'Base residual (%)']
    ):
        ax.set_title(title, loc='left', color=INK, size=12, weight='bold', pad=9)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors='#526a80', length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis='x' if ax is b else 'both', color='#e2e9f0')
    canvas.draw()
    pixels = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert('RGB')
    boxes = [ax.get_window_extent().frozen() for ax in axes]
    fig.savefig(out / 'diagnostics.png', dpi=180)
    return pixels, boxes


def render(r, model, tr, out):
    from matplotlib.colors import to_rgb
    from matplotlib.font_manager import FontProperties, findfont
    from PIL import Image, ImageDraw, ImageFont

    from anyto.viz import save_studio_mp4

    chart, boxes = charts(r, tr, out)
    t = tr['t']
    d, cam = mj.MjData(model), mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 102, -12, 2.12
    font = ImageFont.truetype(findfont(FontProperties(weight='bold')), 18)
    fps = 30
    indices = np.rint(
        np.interp(np.linspace(0, t[-1], 1 + round(t[-1] * 2 * fps)), t, np.arange(len(t)))
    ).astype(int)
    frames = []
    with mj.Renderer(model, 720, 896) as renderer:
        for k, i in enumerate(indices):
            q = tr['Q'][i]
            cam.lookat[:] = [q[0] + 0.06, 0, q[2] - 0.1]
            d.qpos[:] = r.q_to_mj(q)
            mj.mj_forward(model, d)
            renderer.update_scene(d, camera=cam)
            sc = renderer.scene
            for j, code in enumerate(tr['contact'][i]):
                if code < 0:
                    continue
                start = np.r_[tr['xy'][i, j], code * RISE + 0.003]
                geom = sc.geoms[sc.ngeom]
                mj.mjv_initGeom(
                    geom,
                    mj.mjtGeom.mjGEOM_ARROW,
                    np.zeros(3),
                    start,
                    np.eye(3).ravel(),
                    np.array([*to_rgb(COLORS[j]), 1.0], np.float32),
                )
                mj.mjv_connector(
                    geom,
                    mj.mjtGeom.mjGEOM_ARROW,
                    0.008,
                    start,
                    start + 0.0012 * tr['F'][i, 3 * j : 3 * j + 3],
                )
                sc.ngeom += 1
            frame = Image.new('RGB', (1600, 720))
            frame.paste(Image.fromarray(renderer.render()))
            frame.paste(chart, (896, 0))
            draw = ImageDraw.Draw(frame)
            for box in boxes:
                x = 896 + box.x0 + box.width * t[i] / t[-1]
                draw.line((x, 720 - box.y1, x, 720 - box.y0), fill=INK, width=2)
            draw.rounded_rectangle((24, 24, 298, 68), 10, fill=INK)
            draw.text((40, 35), f'{t[i]:.2f} / {t[-1]:.2f} s    •    0.5×', fill='white', font=font)
            if k == np.argmin(abs(tr['Q'][indices, 0] - 0.43)):
                frame.save(out / 'preview.png')
            frames.append(np.asarray(frame))
    save_studio_mp4([frames[0]] * 12 + frames + [frames[-1]] * 24, out / 'ascent.mp4', fps=fps)
