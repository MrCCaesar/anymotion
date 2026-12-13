"""Regression tests for AnyFlip Stage-2 PMSM clipping, non-adjacent self-collision, and fair PPO mirror symmetry."""
from __future__ import annotations

import inspect
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

from anyto.math import MOTOR_KNEE
from anyflip.mimic.mdp.dr import XiLayout
from anyflip.mimic.mdp.kinematics import Kinematics
from anyflip.mimic.mdp.mdp import MDP, reward_cfg
from anyflip.mimic.mdp.mirror import Mirror
from anyflip.mimic.mdp.motion import MotionLib
from anyflip.mimic.mdp.rotations import mat_to_quat
from anyflip.mimic.rl.ppo import mirror_goal, mirror_obs
from anyflip.mimic.scripts.eval import pmsm_audit
from anyflip.mimic.scripts.export_web import _pmsm_clip_ctrl_np
from anyflip.mimic.task import describe, get_robot, self_col_exclude_pairs

ROOT = Path(__file__).resolve().parents[1]


class TestAnyFlipStage2PhysicsAndPPO(unittest.TestCase):
    def test_self_collision_enabled_non_adjacent_all_robots(self):
        for rname in ('l2w', 'l2', 'as2w', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1'):
            sp = get_robot(rname)
            excl = self_col_exclude_pairs(sp.mjcf_path)
            self.assertGreaterEqual(len(excl), 6, rname)
            mjs = sp.robot_cfg().spec_fn()
            col_geoms = [g for g in mjs.geoms if g.contype or g.conaffinity]
            self.assertTrue(all(g.contype == 1 and g.conaffinity == 1 for g in col_geoms), rname)
            m = mjs.compile()
            self.assertGreaterEqual(m.nexclude, len(excl), rname)

    def test_pmsm_4q_ctrl_clipping_guarantees_envelope_le_1(self):
        rd = describe('g1')
        m = mujoco.MjModel.from_xml_path(rd.mjcf)
        from mjlab.scene import Scene
        from anyflip.mimic.env import make_scene_cfg, make_sim
        sp = get_robot('g1')
        sc = Scene(make_scene_cfg(sp, 1), device='cpu')
        m = sc.compile()
        make_sim(sp).mujoco.apply(m)
        d = mujoco.MjData(m)
        jn = list(sp.joint_names)
        jid = [m.joint('robot/' + n).id for n in jn]
        qadr = np.array([m.jnt_qposadr[j] for j in jid])
        dadr = np.array([m.jnt_dofadr[j] for j in jid])
        act_of = {int(m.actuator_trnid[u, 0]): u for u in range(m.nu)}
        aidx = np.array([act_of[j] for j in jid])
        kp = np.array([m.actuator_gainprm[u, 0] for u in aidx])
        kd = np.array([-m.actuator_biasprm[u, 2] for u in aidx])
        vel = np.array(sp.velocity_mask(), bool)
        tau_max = np.array([m.actuator_forcerange[u, 1] for u in aidx])
        w_max = np.array([rd.velocity_limit[n] for n in jn])

        rng = np.random.default_rng(123)
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 3.0
        taus, qds = [], []
        for _ in range(100):
            u_des = d.qpos[qadr] + rng.uniform(-3.0, 3.0, len(jn))
            q_now, qd_now = d.qpos[qadr].copy(), d.qvel[dadr].copy()
            d.ctrl[aidx] = _pmsm_clip_ctrl_np(u_des, q_now, qd_now, kp, kd, vel, tau_max, w_max, MOTOR_KNEE)
            qds.append(qd_now)
            mujoco.mj_step(m, d)
            taus.append(d.actuator_force[aidx].copy())
        taus_a, qds_a = np.asarray(taus), np.asarray(qds)
        u = taus_a / tau_max
        w = qds_a / w_max
        env = np.abs((1.0 - MOTOR_KNEE) * u + w)
        in_range = np.abs(w) <= 1.0 + (1.0 - MOTOR_KNEE)
        self.assertTrue(bool(in_range.any()))
        self.assertLessEqual(float(np.abs(u).max()), 1.0001)
        self.assertLessEqual(float(env[in_range].max()), 1.0001)
        if (~in_range).any():
            # Whenever external impulse pushes |qd| > (1 + (1-knee))*w_max, motor applies full opposing braking torque
            self.assertTrue(np.allclose(u[~in_range], -np.sign(w[~in_range]), atol=1e-4))

    def test_ppo_mirror_obs_and_goal_exact_equivariance(self):
        rng = torch.Generator().manual_seed(7)
        for rname in ('l2w', 'g1'):
            sp = get_robot(rname)
            kin = Kinematics(sp, 'cpu')
            lay = XiLayout(sp, 'cpu')
            mir = Mirror(sp, lay.slices, 'cpu')
            J, K = sp.num_joints, 4
            # Create a clip and its exact L/R mirrored clip
            T = 12
            p = torch.randn(T, 3, generator=rng) * 0.2
            p[:, 2] += 0.8
            q_raw = torch.randn(T, 4, generator=rng)
            q_raw = q_raw / q_raw.norm(dim=-1, keepdim=True)
            jq = torch.randn(T, J, generator=rng) * 0.2
            if kin.has_vel:
                jq = jq * kin.pos_mask
            mot = MotionLib.from_clips(['c0'], [p], [q_raw], [jq], kin, 'cpu')
            S_all = mot.ref_state(torch.arange(T))
            Sm_all = mir.state(S_all)
            mot_m = MotionLib.from_clips(['c0_m'], [Sm_all[0]], [mat_to_quat(Sm_all[1])], [Sm_all[4]], kin, 'cpu')

            q0 = torch.tensor(sp.default_joint_pos_list(), dtype=torch.float32)
            mdp = MDP(kin, mot, q0, lay.dim, sp.sensing, reward_cfg(sp))
            mdp_m = MDP(kin, mot_m, q0, lay.dim, sp.sensing, reward_cfg(sp))

            f = torch.tensor([2, 5], dtype=torch.long)
            S = tuple(x + 0.01 * torch.randn_like(x) if i != 1 else x for i, x in enumerate(mot.ref_state(f)))
            ap = torch.randn(2, J, generator=rng)
            xi = lay.center.unsqueeze(0).repeat(2, 1) + 0.01 * torch.randn(2, lay.dim, generator=rng)
            o_orig = mdp.obs(S, ap, xi, f)
            o_mir_analytic = mirror_obs(o_orig, mir, J)
            o_mir_state = mdp_m.obs(mir.state(S), mir.joints(ap), mir.xi(xi), f)
            self.assertTrue(torch.allclose(o_mir_analytic, o_mir_state, atol=1e-5), rname)
            self.assertTrue(torch.allclose(mirror_obs(o_mir_analytic, mir, J), o_orig, atol=1e-6), rname)

            g_orig = mot.goal(f, K)
            g_mir_analytic = mirror_goal(g_orig, mir, K, J)
            g_mir_state = mot_m.goal(f, K)
            self.assertTrue(torch.allclose(g_mir_analytic, g_mir_state, atol=1e-4), rname)
            self.assertTrue(torch.allclose(mirror_goal(g_mir_analytic, mir, K, J), g_orig, atol=1e-6), rname)

    def test_ppo_fair_baseline_fixes_locked_in(self):
        from anyflip.mimic.rl import ppo as ppo_mod
        src = inspect.getsource(ppo_mod.main)
        self.assertNotIn('.sum(-1).mean()', src, 'PPO KL must use per-joint mean, not joint sum')
        self.assertIn('opt_pi = torch.optim.AdamW(', src)
        self.assertIn('opt_v = torch.optim.AdamW(', src)
        self.assertIn('fail_penalty_warmup', src)
        self.assertIn('early_stop_actor', src)
        self.assertIn('a_raw = dd.sample()', src)
        self.assertIn('bound_loss', src)
        self.assertIn('motion.set_ref_contact(FEET)', src)
        self.assertIn('args.fail_penalty', src)
        self.assertNotIn('v_clip', src, 'Destructive v_clip must be removed')

    def test_exported_motions_match_converged_receipts(self):
        import json
        motions_root = ROOT / 'outputs/anyflip/motions'
        if not motions_root.is_dir():
            self.skipTest('exported AnyFlip motions not present')
        for rdir in sorted(p for p in motions_root.iterdir() if p.is_dir()):
            to_dir = ROOT / 'outputs/anyflip/to' / rdir.name
            if not to_dir.is_dir():
                continue
            for mp in sorted(rdir.glob('*.npz')):
                meta_p = to_dir / mp.stem / 'receipt.json'
                self.assertTrue(meta_p.is_file(), f'Missing TO receipt for exported motion {mp}')
                meta = json.loads(meta_p.read_text())
                self.assertEqual(meta.get('status'), 'Solve_Succeeded', f'Exported motion {mp} has non-converged TO receipt: {meta.get("status")}')


if __name__ == '__main__':
    unittest.main()
