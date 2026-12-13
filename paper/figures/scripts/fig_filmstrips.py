"""Multi-exposure filmstrips across all 8 robots (take-off and touch-down marked)."""
import argparse
from pathlib import Path

import numpy as np

import common
from common import C, Scene, cam_basis, composite_exposures, crop, load_packet

QUAD_TASKS = ['Q2Q_back360', 'Q2Q_back360_twist180_approx', 'Q2Q_left360', 'Q2Q_jump_yaw360', 'F2H']
HEX = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
COL = dict(push=HEX('#8aa4bd'), takeoff=HEX(C['takeoff']), flight=HEX('#56B4E9'), touchdown=HEX(C['touchdown']),
           land=HEX('#5d9c78'))


def lerp(a, b, s):
    return tuple(int(round(x + (y - x) * s)) for x, y in zip(a, b))


def pick_frames(p):
    n = len(p['time_s'])
    if 'takeoff_t' in p:
        k0 = int(round(float(p['takeoff_t']) / 0.02))
        k1 = int(round(float(p['touchdown_t']) / 0.02))
        mid = [int(round(k0 + (k1 - k0) * s)) for s in (0.25, 0.5, 0.75)]
        seq = [(max(k0 - 12, 0), 'push'), (k0, 'takeoff')] + [(k, 'flight') for k in mid] + [(k1, 'touchdown'), (n - 1, 'land')]
    else:
        ks = np.linspace(0, n - 1, 7).round().astype(int)
        seq = [(int(k), 'push' if i < 3 else 'land') for i, k in enumerate(ks)]
    return seq


def panel(robot, lib, tid, W=1100, H=620):
    p = load_packet(lib, tid)
    seq = pick_frames(p)
    sc = Scene(robot, W, H)
    sc.set_names(p['joint_names'])
    az = 0 if ('left' in tid or 'right' in tid) else 90
    f, right, _ = cam_basis(az, 0)
    rp = p['root_position']
    c0 = np.array([rp[:, 0].mean(), rp[:, 1].mean(), 0.0])
    if robot == 'beni':
        step, top, dist = 0.24, np.max(rp[:, 2]) + 0.16, 1.45
    elif robot in ('tron2_wf', 'tron2_sf'):
        step, top, dist = 0.58, np.max(rp[:, 2]) + 0.52, 3.6
    elif robot == 'g1':
        step = 0.95 if ('back' in tid or 'front' in tid) else (0.60 if 'jump' in tid else 0.75)
        top, dist = np.max(rp[:, 2]) + 0.9, 5.6
    else:
        step = 0.68 if ('back' in tid or 'front' in tid) else (0.50 if 'jump' in tid else 0.55)
        top, dist = np.max(rp[:, 2]) + 0.5, 4.5
    ctr = (len(seq) - 1) / 2
    frames = []
    for i, (k, key) in enumerate(seq):
        rgb = COL[key] if key in ('push', 'takeoff', 'touchdown', 'land') else lerp(HEX('#9fd3f2'), HEX('#2a7fba'), (i - 2) / 2)
        frames.append(dict(pose=(rp[k], p['root_quaternion_wxyz'][k], p['joint_position'][k]),
                           dx=(i - ctr) * step * right, rgb=rgb))
    sc.camera(c0 + np.array([0, 0, 0.45 * top]), dist, az, -6)
    img = composite_exposures(sc, frames, W, H)
    return crop(img, pad=14), p


def main():
    ap = argparse.ArgumentParser()
    for r in common.ROBOTS:
        ap.add_argument(f'--{r}', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    common.setup_mpl()
    import matplotlib.pyplot as plt
    import matplotlib.patches as mp

    fig = plt.figure(figsize=(7.16, 1.98))
    gs = fig.add_gridspec(3, 5, left=0.062, right=0.995, top=0.935, bottom=0.085, wspace=0.015, hspace=0.14)
    for ri, r in enumerate(('l2w', 'l2')):
        lib = getattr(a, r)
        for ci, tid in enumerate(QUAD_TASKS):
            ax = fig.add_subplot(gs[ri, ci])
            img, _ = panel(r, lib, tid)
            ax.imshow(img)
            ax.set_axis_off()
            ax.set_title(tid.replace('_approx', ''), fontsize=5.3, pad=1.5, color=C['ink'])
        pos = gs[ri, 0].get_position(fig)
        fig.text(0.004, 0.5 * (pos.y0 + pos.y1), common.ROBOT_LABEL[r], fontsize=7.0, fontweight='bold', color=C[r], va='center', ha='left')

    # Row 2: G1 (2 tasks) + Beni + TRON 2-WF + TRON 2-SF
    row_bi = [
        ('g1', 'stand_back360', 'G1: stand_back360'),
        ('g1', 'stand2all4_back270', 'G1: stand2all4_back270'),
        ('beni', 'stand_back360', 'Beni: stand_back360'),
        ('tron2_wf', 'stand_back360', 'TRON 2-WF: stand_back360'),
        ('tron2_sf', 'stand_back360', 'TRON 2-SF: stand_back360'),
    ]
    for ci, (r, tid, title) in enumerate(row_bi):
        ax = fig.add_subplot(gs[2, ci])
        img, _ = panel(r, getattr(a, r), tid)
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(title, fontsize=5.1, pad=1.5, color=C[r], fontweight='bold')
    pos = gs[2, 0].get_position(fig)
    fig.text(0.004, 0.5 * (pos.y0 + pos.y1), 'Bipeds /\nHuman.', fontsize=6.4, fontweight='bold', color=C['ink'], va='center', ha='left')

    axl = fig.add_axes([0.06, 0.006, 0.935, 0.056])
    axl.set_axis_off()
    items = [('push / start', COL['push']), ('take-off', COL['takeoff']), ('flight', COL['flight']),
             ('touch-down', COL['touchdown']), ('landing / end', COL['land'])]
    xcur = 0.0
    for lab, rgb in items:
        axl.add_patch(mp.FancyBboxPatch((xcur, 0.25), 0.020, 0.50, boxstyle='round,pad=0,rounding_size=0.008',
                                        fc=np.array(rgb) / 255, ec='none', transform=axl.transAxes))
        axl.text(xcur + 0.026, 0.50, lab, transform=axl.transAxes, va='center', fontsize=5.6)
        xcur += 0.116
    axl.text(0.995, 0.50, 'left $\\rightarrow$ right in time; transitions stay grounded', transform=axl.transAxes,
             va='center', ha='right', fontsize=5.2, color=C['grey'])

    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=300)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
