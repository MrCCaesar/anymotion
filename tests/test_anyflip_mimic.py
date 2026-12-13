"""Tracker robot description and task consistency checks (.venv/bin/python -m unittest discover tests)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import mujoco
    from anyflip import load_spec
    from anyflip.mimic.task import describe, get_robot
    HAVE_MJ = True
except ImportError:
    HAVE_MJ = False


@unittest.skipUnless(HAVE_MJ, 'needs mujoco and mjlab')
class Describe(unittest.TestCase):
    def test_describe_all_robots(self):
        for name in ('l2w', 'l2', 'as2w', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1'):
            rd = describe(name)
            sp = get_robot(name)
            spec = load_spec(name)
            self.assertEqual(list(rd.joints), spec['joints'], name)
            self.assertEqual(set(rd.continuous), set(spec['continuous']), name)
            self.assertEqual(rd.tracked_bodies[0], spec['base_link'], name)
            self.assertEqual(len(rd.feet), len(spec['end_effectors']), name)
            self.assertTrue(all(rd.kp[j] >= 0 and rd.effort[j] > 0 for j in rd.joints), name)
            self.assertEqual(sp.name, name)
            self.assertEqual(sp.motion_dir, str(ROOT / 'outputs/motions' / name))
            m = mujoco.MjModel.from_xml_path(rd.mjcf)
            for j in rd.joints:
                self.assertGreaterEqual(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 0, (name, j))
        self.assertFalse((ROOT / 'data').exists())

    def test_wheel_spin_regularization(self):
        import torch
        from anyflip.mimic.mdp.kinematics import Kinematics
        from anyflip.mimic.mdp.mdp import MDP, reward_cfg
        from anyflip.mimic.mdp.motion import MotionLib

        for name in ('l2w', 'as2w', 'beni', 'tron2_wf'):
            sp = get_robot(name)
            kin = Kinematics(sp, 'cpu')
            self.assertTrue(kin.has_vel, name)
            self.assertEqual(len(kin.vel_idx), len(sp.velocity_joints), name)
            for k, vj in enumerate(kin.vel_idx.tolist()):
                jname = sp.joint_names[vj]
                self.assertAlmostEqual(float(kin.vel_radius[k]), 1.0 / sp.action_scale[jname], places=6)

        sp = get_robot('l2w')
        kin = Kinematics(sp, 'cpu')
        J = sp.num_joints
        q0 = torch.tensor(sp.default_joint_pos_list(), dtype=torch.float32)
        ps = [torch.tensor([[0.0, 0.0, 0.35], [0.0, 0.0, 0.35]], dtype=torch.float32)]
        qs = [torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)]
        js = [q0.unsqueeze(0).repeat(2, 1) * kin.pos_mask]
        motion = MotionLib.from_clips(['hold'], ps, qs, js, kin, 'cpu')
        mdp = MDP(kin, motion, q0, xi_dim=4, cfg=reward_cfg(sp))

        f = torch.tensor([0, 0], dtype=torch.long)
        p, R, v, w, q, qd = (x.clone() for x in motion.ref_state(f))
        # Row 0: stationary wheel; Row 1: unloaded wheel spinning at 50 rad/s
        qd_spin = qd.clone()
        qd_spin[1, kin.vel_idx[0]] = 50.0
        qd_spin.requires_grad_(True)
        a = torch.zeros(2, J, requires_grad=True)
        a_prev = torch.zeros(2, J)
        r = mdp.reward((p, R, v, w, q, qd_spin), f, a, a_prev)
        self.assertGreater(r[0].detach().item(), r[1].detach().item() + 0.01)
        r.sum().backward()
        self.assertTrue(torch.isfinite(qd_spin.grad).all())
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertLess(qd_spin.grad[1, kin.vel_idx[0]].item(), 0.0)
        self.assertAlmostEqual(qd_spin.grad[0, kin.vel_idx[0]].item(), 0.0, places=6)

    def test_dr_xi_layout_and_stature_normalized_eval(self):
        import numpy as np
        import torch
        from anyflip.mimic.mdp.dr import XiLayout
        from anyflip.mimic.scripts.eval import clip_metrics, pmsm_audit

        sp = get_robot('l2w')
        lay = XiLayout(sp, 'cpu')
        for key in ('friction', 'joint_offset', 'com', 'delay', 'mass_scale', 'pd_scale'):
            self.assertIn(key, lay.slices)
        self.assertEqual(lay.dim, 7 + sp.num_joints)
        xi = lay.center.unsqueeze(0).clone()
        self.assertTrue(torch.allclose(lay.normalize(xi), torch.zeros_like(xi), atol=1e-6))

        # Stature-normalized dz/xy thresholds scale strictly with init_height
        T, J = 20, 6
        rp = np.tile([0.0, 0.0, 0.20], (T, 1))
        rq = np.tile([1.0, 0.0, 0.0, 0.0], (T, 1))
        rR = np.repeat(np.eye(3)[None], T, axis=0)
        q = np.zeros((T, J))
        p_off = rp.copy()
        p_off[:, 2] += 0.06  # 6 cm > 0.25 * 0.20 m = 5 cm for small robot, but < 10 cm for tall robot
        m_small = clip_metrics(p_off, rq, q, rp, rR, q, list(range(J)), T, init_height=0.20)
        m_tall = clip_metrics(p_off, rq, q, rp, rR, q, list(range(J)), T, init_height=0.80)
        self.assertAlmostEqual(m_small['max_dz_m'], 0.05, places=6)
        self.assertAlmostEqual(m_tall['max_dz_m'], 0.10, places=6)
        self.assertFalse(m_small['task_success'])
        self.assertTrue(m_tall['task_success'])

        # Closed-loop PMSM audit catches motor envelope violations accurately
        pa = pmsm_audit(np.array([[10.0, 0.0]]), np.array([[5.0, 0.0]]), np.array([10.0, 10.0]), np.array([10.0, 10.0]), knee=0.70)
        self.assertAlmostEqual(pa['max_tau_ratio'], 1.0, places=4)
        self.assertAlmostEqual(pa['max_pmsm_env'], 0.8, places=4)
        self.assertEqual(pa['pct_env_over_1'], 0.0)

        # DomainRandCfg defaults (0-25 ms delay, +-10% mass, +-15% PD) & Mirror involution across all 8 robots
        from anyflip.mimic.env import DECIMATION, PHYSICS_DT
        from anyflip.mimic.mdp.dr import DomainRandCfg
        from anyflip.mimic.mdp.mirror import Mirror

        dr_cfg = DomainRandCfg()
        self.assertEqual(dr_cfg.action_delay_substeps, (0, 4))
        self.assertAlmostEqual(dr_cfg.action_delay_substeps[1] * PHYSICS_DT, 0.020, places=9)
        self.assertEqual(DECIMATION, 4)
        self.assertEqual(dr_cfg.mass_scale_range, (0.90, 1.10))
        self.assertEqual(dr_cfg.pd_gain_scale_range, (0.85, 1.15))

        g = torch.Generator().manual_seed(42)
        for rname in ('l2w', 'l2', 'as2w', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1'):
            rsp = get_robot(rname)
            rlay = XiLayout(rsp, 'cpu')
            mir = Mirror(rsp, rlay.slices, 'cpu')
            xi_r = torch.randn(4, rlay.dim, generator=g)
            self.assertTrue(torch.allclose(mir.xi(mir.xi(xi_r)), xi_r, atol=1e-6), rname)
            xi_m = mir.xi(xi_r)
            for k in ('friction', 'delay', 'mass_scale', 'pd_scale'):
                self.assertTrue(torch.allclose(rlay.get(xi_m, k), rlay.get(xi_r, k), atol=1e-6), (rname, k))


if __name__ == '__main__':
    unittest.main()
