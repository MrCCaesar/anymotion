"""Support point kinematics and virtual work on horizontal treads."""

from xml.etree import ElementTree

import casadi as ca
import numpy as np


def setup(r, path):
    root = ElementTree.parse(path)
    for e in r.ee:
        frame = r.tree.frames[e.frame].name
        geom = root.find(f".//body[@name='{frame}']/geom[@type='cylinder']")
        if geom is None:
            raise ValueError(f'No wheel cylinder on {frame}')
        offset = np.fromstring(geom.get('pos', '0 0 0'), sep=' ')
        e.hub_offset = tuple(offset)
        e.radius, e.half_width = np.fromstring(geom.attrib['size'], sep=' ')
        e.frame = r.add_contact_frame(e.name + '_hub', e.frame, offset.tolist())
        e.points = [e.frame]


def axle(r, rotations, e):
    parent = r.tree.frames[e.frame].parent_joint
    return rotations[parent] @ ca.DM(r.tree.joints[parent].axis)


def rim_clearance(stairs, front, bottom, correction, radius):
    """Distance to solid stair corners using an enclosing axial projection."""
    # Keep the ground and riser constraints separate so both normals
    # are visible to the solver when the tire approaches a corner.
    gaps = [bottom + correction]
    for i, edge in enumerate(stairs.edges):
        # Ahead of the lip use a full disk. Once above the tread, blend
        # back to the exact vertical support function of the finite cylinder.
        s = ca.fmin(1, ca.fmax(0, (front - edge) / 0.028))
        a = ca.fmax(0, edge - front)
        b = ca.fmax(0, bottom + correction * s * s * (3 - 2 * s) - (i + 1) * stairs.height)
        gaps.append(ca.sqrt(a * a + b * b + 1e-12))
    # Adjacent levels can both be active. Group only nonadjacent
    # levels to avoid six extra constraints per geometric sample.
    margins = ca.vertcat(*gaps) - radius
    return ca.vertcat(ca.mmin(margins[::2]), ca.mmin(margins[1::2]))


def kinematics(r):
    kin = r.symbolic()
    if not r.spec['continuous'] and r.npts == len(r.ee):
        return kin
    tree = r.tree
    q, v, a = ca.SX.sym('q', r.nq), ca.SX.sym('v', r.nv), ca.SX.sym('a', r.nv)
    if not r.spec['continuous']:
        # A line or sole contributes multiple point forces. Use only the
        # stance's candidate limbs (e.g. exclude G1 hands), in support order.
        from .spec import profile

        ids = [fid for s in profile(r).supports for fid in s.frames]
        rotations, origins, frames = tree.sx_frames_fk(q)
        J = ca.vertcat(*[tree.sx_frame_jacobian_lwa(rotations, origins, frames[i], i)[:3, :] for i in ids])
        f = ca.SX.sym('f', 3 * len(ids))
        xyz = ca.horzcat(*[frames[i] for i in ids])
        return dict(
            kin,
            ee_xy=ca.Function('point_xy', [q], [ca.vec(xyz[:2, :])]),
            kin=ca.Function('points', [q, v], [xyz[2, :].T, J @ v]),
            inv_dyn=ca.Function('point_dyn', [q, v, a, f], [tree.sx_rnea(q, v, a) - J.T @ f]),
        )
    f = ca.SX.sym('f', 3 * len(r.ee))
    rotations, origins, frames = tree.sx_frames_fk(q)
    axes, offsets, speeds = [], [], []
    torque = tree.sx_rnea(q, v, a)
    for i, e in enumerate(r.ee):
        axis = axle(r, rotations, e)
        az = axis[2]
        # Radial support point of the disk, with a smooth center of pressure
        # across the contact line around zero camber.
        arm = e.radius * (az * axis - ca.vertcat(0, 0, 1)) / ca.sqrt(1 - az**2 + 1e-10)
        arm -= e.half_width * axis * ca.tanh(az / 0.022)
        J = tree.sx_frame_jacobian_lwa(rotations, origins, frames[e.frame], e.frame)
        force = f[3 * i : 3 * i + 3]
        torque -= J.T @ ca.vertcat(force, ca.cross(arm, force))
        speeds.append(J[:3, :] @ v + ca.cross(J[3:, :] @ v, arm))
        axes.append(axis)
        offsets.append(arm)
    return dict(
        kin,
        axes=ca.Function('axes', [q], [ca.vertcat(*axes)]),
        offsets=ca.Function('offsets', [q], [ca.vertcat(*offsets)]),
        kin=ca.Function('patch', [q, v], [kin['kin'](q, v)[0], ca.vertcat(*speeds)]),
        inv_dyn=ca.Function('rolling_dyn', [q, v, a, f], [torque]),
    )


def rolling_distance(t, x, vx, patch, active):
    # Limit travel by both actual hub displacement and surface rotation.
    # Count only same-wheel loaded, low-slip intervals.
    dx = np.maximum(0, np.diff(x, axis=0))
    spin = np.maximum(0, vx - patch[:, :, 0])
    dr = np.diff(t)[:, None] * (spin[1:] + spin[:-1]) / 2
    low = active & (np.linalg.norm(patch, axis=2) <= 0.05)
    advance = np.where(low[1:] & low[:-1], np.minimum(dx, dr), 0)
    cum = np.vstack([np.zeros(x.shape[1]), np.cumsum(advance, axis=0)])
    return cum, float(advance.sum() / max(dx.sum(), 1e-12))
