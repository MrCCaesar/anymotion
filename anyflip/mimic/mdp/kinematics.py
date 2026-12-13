"""Differentiable forward kinematics in torch, built from the robot MJCF."""
from __future__ import annotations
import mujoco, numpy as np, torch
from anyflip.mimic.task import RobotSpec
from .rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat

class Kinematics:
    def __init__(self, robot: RobotSpec, device: str):
        m = mujoco.MjModel.from_xml_path(robot.mjcf_path); self.device, tracked = device, robot.tracked_bodies
        j2i = {n: i for i, n in enumerate(robot.joint_names)}
        bodies, parent, jidx, axes, offs_p, offs_R, mj_to_local = [], [], [], [], [], [], {}
        for b in range(1, m.nbody):
            name = m.body(b).name
            if m.body_jntnum[b] == 0:
                if name not in tracked: continue
                mj_to_local[b] = len(bodies); bodies.append(name); parent.append(mj_to_local[m.body_parentid[b]]); jidx.append(-2)
                axes.append(np.zeros(3)); offs_p.append(m.body_pos[b].copy()); offs_R.append(m.body_quat[b].copy()); continue
            jid = m.body_jntadr[b]; mj_to_local[b] = len(bodies); bodies.append(name)
            if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE: parent.append(-1); jidx.append(-1)
            else:
                pb = m.body_parentid[b]
                if pb not in mj_to_local: raise RuntimeError(f"fixed parent for {name}")
                parent.append(mj_to_local[pb]); jidx.append(j2i[m.joint(jid).name])
            axes.append(m.jnt_axis[jid].copy()); offs_p.append(m.body_pos[b].copy()); offs_R.append(m.body_quat[b].copy())
        self.body_names, self.parent, self.joint_idx, self.tracked_idx, self.num_bodies = bodies, parent, jidx, [bodies.index(n) for n in tracked], len(bodies)
        t32 = lambda a: torch.tensor(np.array(a), dtype=torch.float32, device=device)
        self.axes, self.off_p, self.off_R = t32(axes), t32(offs_p), quat_to_mat(t32(offs_R))
        lo, hi = np.zeros(robot.num_joints), np.zeros(robot.num_joints)
        for j in range(m.njnt):
            n = m.joint(j).name
            if n in j2i: lo[j2i[n]], hi[j2i[n]] = m.jnt_range[j] if m.jnt_limited[j] else (-1e6, 1e6)
        self.q_lo, self.q_hi = t32(lo), t32(hi)
        self.vel_mask = torch.tensor(robot.velocity_mask(), dtype=torch.bool, device=device)
        self.has_vel, self.pos_mask = bool(self.vel_mask.any()), (~self.vel_mask).float()
        if self.has_vel:
            self.vel_idx = self.vel_mask.nonzero(as_tuple=False).flatten()
            cz_seq = robot.contact_z if isinstance(robot.contact_z, tuple) else None; vb, vr, vcz = [], [], []
            for vj in self.vel_idx.tolist():
                bl = self.joint_idx.index(vj); bn = self.body_names[bl]; rad = 1.0 / float(robot.action_scale[robot.joint_names[vj]])
                vb.append(self.tracked_idx.index(bl)); vr.append(rad)
                vcz.append(float(cz_seq[robot.feet.index(bn)]) if cz_seq and bn in robot.feet else float(robot.contact_z) if cz_seq is None else rad + 0.025)
            self.vel_body_idx, self.vel_radius, self.vel_contact_z = torch.tensor(vb, dtype=torch.long, device=device), t32(vr), t32(vcz)

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False):
        n = self.num_bodies; P, Rs, V, W = [None] * n, [None] * n, [None] * n, [None] * n
        for i in range(n):
            par = self.parent[i]
            if par < 0: P[i], Rs[i], V[i], W[i] = p, R, v, w; continue
            j, Rp = self.joint_idx[i], Rs[par]; pi = P[par] + mv3(Rp, self.off_p[i])
            R_off, vi = mm3(Rp, self.off_R[i]), V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            if j == -2: P[i], Rs[i], V[i], W[i] = pi, R_off, vi, W[par]
            else:
                P[i], Rs[i], V[i] = pi, mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., j])), vi
                W[i] = W[par] + mv3(R_off, self.axes[i]) * qd[..., j : j + 1]
        idx = range(n) if all_bodies else self.tracked_idx
        return (torch.stack([P[i] for i in idx], -2), torch.stack([Rs[i] for i in idx], -3),
                torch.stack([V[i] for i in idx], -2), torch.stack([W[i] for i in idx], -2))
