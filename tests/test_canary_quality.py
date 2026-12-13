"""Bilateral Canary Regression Gate: protects both AnyTask expressiveness and AnyFlip acrobatics.

Prevents whack-a-mole cost regressions by enforcing two orthogonal invariants:
  1. TestCostIsolationContract: guarantees `DimensionlessCostCfg()` stays in the gentle
     Froude-balanced physics regularization regime (so global physics weights never overpower
     Newtonian residuals `w_res_int` or per-task declarative `PostureHint` / `sym_scale` goals).
  2. TestOnDiskBilateralCanary: verifies pose-fidelity and physics-audit invariants across
     both AnyTask expressive canaries (`wallflip`, `webster`, `spiderman`, `poles`, `trapeze`,
     `hookladder`) and AnyFlip acrobatics canaries (`tron2_sf`, `tron2_wf`, `g1`, `l2w`)
     whenever solved trajectories exist under `outputs/`.
"""
from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]


class TestCostIsolationContract(unittest.TestCase):
    """Fast (<2 s) architectural guard preventing over-stiffened global cost regressions."""

    def test_universal_cost_stays_in_gentle_physics_regime(self):
        from anyto.unified.spec import DimensionlessCostCfg

        cfg = DimensionlessCostCfg()
        # Newtonian interior dynamics & contact-velocity damping must dominate stage regularization.
        self.assertGreaterEqual(cfg.w_res_int, 400.0)
        self.assertGreaterEqual(cfg.w_cv_int, 200.0)
        # Task-declared PostureHint must remain stronger than per-joint nominal posture prior.
        self.assertGreaterEqual(cfg.w_hint, 0.15)
        self.assertLessEqual(cfg.w_post, 0.50)
        self.assertLessEqual(cfg.w_post_air, 0.50)
        self.assertLessEqual(cfg.w_free_post, 0.50)
        # Impact impulse, swimming, rolling wheel drag, and lateral walls must not suppress athletic motions.
        self.assertLessEqual(cfg.w_imp, 0.10)
        self.assertLessEqual(cfg.w_swim, 5.0)
        self.assertLessEqual(cfg.w_hub, 0.25)
        self.assertLessEqual(cfg.w_wheel, 0.10)
        self.assertEqual(cfg.w_lat_q, 0.0)
        self.assertEqual(cfg.w_td_z, 0.0)
        self.assertEqual(cfg.w_td_f, 0.0)

    def test_posture_hint_is_dof_normalized(self):
        from anyto import Robot
        from anyto.unified import BodySpec, DimensionlessCostCfg, MotionSpec, PhaseSpec, PostureHint, compile_motion

        r = Robot('assets/g1/robot.json')
        q0 = r.stance_q('stand').copy()
        cfg = replace(DimensionlessCostCfg(), w_u=0.0, w_post=0.0, w_post_air=0.0, w_qd=0.0, w_qd_air=0.0,
                      w_acc=0.0, w_base_v=0.0, w_swim=0.0, w_sym_q=0.0, w_sym_v=0.0, w_np=0.0, w_np_v=0.0,
                      w_time=0.0, w_jerk=0.0, w_da=0.0, w_am=0.0, w_du=0.0, w_res_int=0.0, w_hint=0.20)
        ph = PhaseSpec('hint_only', 2, (0.3, 0.5),
                       goals=(PostureHint('g1', q0[r.iq], slice(0, 1)),),
                       int_nodes=())
        c = compile_motion(MotionSpec('hint_norm', (BodySpec('g1', r, q0),), (ph,), cfg))
        sb = c.body_syms['g1']
        x = np.zeros(c.nlp.nx)
        q_shift = q0.copy()
        q_shift[sb['fin_iq']] += 0.5 * sb['post_s']
        x[c.phases[0]['bodies']['g1']['Q'][:, 0]] = q_shift
        x[c.phases[0]['T']] = 0.4
        total = 0.0
        for fn, idx, _, _, is_c, p_mat in c.nlp.blocks:
            if not is_c:
                continue
            vals = fn(x[idx]) if p_mat is None else fn(x[idx], p_mat)
            total += float(np.sum(np.asarray(vals, float)))
        # Mean per joint: w_hint * (0.5^2) = 0.20 * 0.25 = 0.05 (NOT 29x = 1.45).
        self.assertAlmostEqual(total, 0.05, places=9)

    def test_sym_scale_zero_disables_scissor_penalty(self):
        from anyto import Robot
        from anyto.unified import BodySpec, DimensionlessCostCfg, MotionSpec, PhaseSpec, compile_motion

        r = Robot('assets/g1/robot.json')
        q0 = r.stance_q('stand').copy()
        cfg_scis = replace(DimensionlessCostCfg(), w_scissor_air=20.0)
        cfg_zero = replace(DimensionlessCostCfg(), w_scissor_air=0.0)
        ph = PhaseSpec('air_asym', 3, (0.3, 0.5), sym_scale={'g1': 0.0}, int_nodes=())
        sp_scis = MotionSpec('asym_scis', (BodySpec('g1', r, q0),), (ph,), cfg_scis)
        sp_zero = MotionSpec('asym_zero', (BodySpec('g1', r, q0),), (ph,), cfg_zero)
        c_scis = compile_motion(sp_scis)
        c_zero = compile_motion(sp_zero)
        # Evaluate both objectives at an asymmetric split configuration: must match identically.
        x = np.zeros(c_scis.nlp.nx)
        idx_l = r.names.index('left_hip_pitch_joint')
        idx_r = r.names.index('right_hip_pitch_joint')
        q_split = q0.copy()
        q_split[r.iq[idx_l]] = -1.2
        q_split[r.iq[idx_r]] = +0.6
        Q_blk = c_scis.phases[0]['bodies']['g1']['Q']
        for k in range(Q_blk.shape[1]):
            x[Q_blk[:, k]] = q_split
        x[c_scis.phases[0]['T']] = 0.4
        def _eval_cost(nlp, x_vec):
            total = 0.0
            for fn, idx, _, _, is_c, p_mat in nlp.blocks:
                if not is_c:
                    continue
                vals = fn(x_vec[idx]) if p_mat is None else fn(x_vec[idx], p_mat)
                total += float(np.sum(np.asarray(vals, float)))
            return total

        f_scis = _eval_cost(c_scis.nlp, x)
        f_zero = _eval_cost(c_zero.nlp, x)
        self.assertAlmostEqual(f_scis, f_zero, places=9,
                               msg='w_scissor_air leaked into a phase declaring sym_scale=0.0')


class TestOnDiskBilateralCanary(unittest.TestCase):
    """Quantitative pose & physics canary across both AnyTask and AnyFlip on-disk outputs."""

    @staticmethod
    def _load_anytask(subdir: str):
        base = ROOT / 'outputs/anytask/tasks' / subdir
        rec_p = base / 'receipt.json'
        tr_p = base / 'trajectory_250hz.npz'
        if not (rec_p.is_file() and tr_p.is_file()):
            return None, None
        return json.loads(rec_p.read_text()), np.load(tr_p, allow_pickle=True)

    @staticmethod
    def _r22(Q: np.ndarray) -> np.ndarray:
        return np.array([Rot.from_quat(Q[i, 3:7]).as_matrix()[2, 2] for i in range(len(Q))])

    def test_anytask_wallflip_canary(self):
        rec, tr = self._load_anytask('parkour/wallflip')
        if rec is None:
            self.skipTest('wallflip trajectory not on disk')
        aud = rec['audit_250hz']
        self.assertTrue(rec['solver']['ok'], 'wallflip solver must succeed')
        self.assertLessEqual(aud['max_base_wrench_mg'], 0.08)
        self.assertLessEqual(aud['max_tau_ratio'], 1.05)
        Q, pidx = tr['Q'], tr['phase_idx']
        r22 = self._r22(Q)
        # Backflip phase (7) must invert cleanly; landing phase (8) must stay upright with real knee crouch.
        self.assertLessEqual(float(np.min(r22[pidx == 7])), -0.60, 'wallflip lost aerial inversion')
        self.assertGreaterEqual(float(np.min(r22[pidx == 8])), 0.72, 'wallflip bent torso flat on landing')
        # G1 knee indices in Q: left_knee (3) and right_knee (9) after 7 base coords -> Q[:, 7+3], Q[:, 7+9]
        from anytask.tasks.parkour import wallflip as wf
        r = wf.WallFlipRobot('g1')
        lk = r.iq[r.names.index('left_knee_joint')]
        rk = r.iq[r.names.index('right_knee_joint')]
        max_knee = float(np.max(0.5 * (Q[pidx == 8, lk] + Q[pidx == 8, rk])))
        self.assertGreaterEqual(max_knee, 0.90, f'wallflip landing knee bend too shallow ({max_knee:.2f} rad)')

    def test_anytask_webster_canary(self):
        rec, tr = self._load_anytask('parkour/webster')
        if rec is None:
            self.skipTest('webster trajectory not on disk')
        aud = rec['audit_250hz']
        self.assertTrue(rec['solver']['ok'], 'webster solver must succeed')
        self.assertLessEqual(aud['max_base_wrench_mg'], 0.35)
        self.assertLessEqual(aud['max_tau_ratio'], 1.05)
        Q, pidx = tr['Q'], tr['phase_idx']
        r22 = self._r22(Q)
        self.assertLessEqual(float(np.min(r22[pidx == 1])), -0.65, 'webster lost frontflip inversion')
        from anytask.tasks.parkour import webster as wb
        pb = wb.make_problem()
        hero_err = float(np.max(np.abs(Q[-1, pb.robot.iq] - pb.q_hero[pb.robot.iq])))
        self.assertLessEqual(hero_err, 0.35, f'webster final Superhero Pose drifted ({hero_err:.2f} rad)')

    def test_anytask_spiderman_canary(self):
        rec, tr = self._load_anytask('apparatus/spiderman')
        if rec is None:
            self.skipTest('spiderman trajectory not on disk')
        aud = rec['audit_250hz']
        self.assertTrue(rec['solver']['ok'], 'spiderman solver must succeed')
        self.assertLessEqual(aud['max_base_wrench_mg'], 0.06)
        self.assertLessEqual(aud['max_mujoco_self_pen_mm'], 8.0)
        self.assertLessEqual(aud['min_flip_r22'], -0.60, 'spiderman lost aerial flip inversion')
        from anytask.tasks.apparatus import spiderman as sm
        pb = sm.make_problem()
        hero_err = float(np.max(np.abs(tr['Q'][-1, pb.robot.iq] - pb.q_hero[pb.robot.iq])))
        self.assertLessEqual(hero_err, 0.30, f'spiderman final Hero Pose drifted ({hero_err:.2f} rad)')

    def test_anytask_poles_canary(self):
        rec, tr = self._load_anytask('parkour/poles')
        if rec is None:
            self.skipTest('poles trajectory not on disk')
        aud = rec['audit_250hz']
        self.assertTrue(rec['solver']['ok'], 'poles solver must succeed')
        self.assertLessEqual(aud['max_base_wrench_mg'], 0.15)
        self.assertLessEqual(aud['max_mujoco_self_pen_mm'], 6.0)
        self.assertLessEqual(aud['max_mujoco_env_pen_mm'], 6.0)
        self.assertLessEqual(aud['min_flip23_r22'], -0.65)
        self.assertLessEqual(aud['min_dismount_r22'], -0.65)
        Q, pidx = tr['Q'], tr['phase_idx']
        r22 = self._r22(Q)
        self.assertGreaterEqual(float(np.min(r22[pidx == 8])), 0.72, 'poles mat landing fell off vertical')

    def test_anytask_trapeze_canary(self):
        rec, tr = self._load_anytask('multibody/trapeze')
        if rec is None:
            self.skipTest('trapeze trajectory not on disk')
        aud = rec['audit_250hz']
        self.assertTrue(rec['solver']['ok'], 'trapeze solver must succeed')
        self.assertLessEqual(aud['flyer_max_base_wrench_mg'], 0.08)
        self.assertLessEqual(aud['flyer_max_tau_ratio'], 1.05)
        from anytask.tasks.multibody import trapeze as tp
        pb = tp.make_problem()
        Qf, pidx = tr['Q_fly'], tr['phase_idx']
        lk = pb.robot.iq[pb.robot.names.index('left_knee_joint')]
        rk = pb.robot.iq[pb.robot.names.index('right_knee_joint')]
        max_knee = float(np.max(0.5 * (Qf[pidx == 4, lk] + Qf[pidx == 4, rk])))
        self.assertGreaterEqual(max_knee, 0.90, f'trapeze landing knee cushion too shallow ({max_knee:.2f} rad)')
        self.assertGreaterEqual(float(Qf[-1, 0]), pb.arena.land_x_min + 0.45)

    def test_anytask_hookladder_canary(self):
        rec, _ = self._load_anytask('multibody/hookladder')
        if rec is None:
            self.skipTest('hookladder trajectory not on disk')
        aud = rec['audit_250hz']
        self.assertTrue(rec['solver']['ok'], 'hookladder solver must succeed')
        self.assertLessEqual(aud['g1_max_base_wrench_mg'], 0.28)
        self.assertLessEqual(aud['g1_max_tau_ratio'], 1.12)
        self.assertLessEqual(aud['max_mujoco_hoist_lad_pen_mm'], 15.0)

    def test_anytask_halfpipe_canary(self):
        rec, _ = self._load_anytask('apparatus/halfpipe')
        if rec is None:
            self.skipTest('halfpipe trajectory not on disk')
        aud = rec['audit_250hz']
        self.assertTrue(rec['solver']['ok'], 'halfpipe solver must succeed')
        self.assertLessEqual(aud['max_base_wrench_mg'], 0.20)
        self.assertLessEqual(aud['max_mujoco_self_pen_mm'], 5.0)
        self.assertLessEqual(aud['min_backflip_r22'], -0.80)
        self.assertLessEqual(aud['duration_s'], 5.8)

    def test_anyflip_acrobatics_canaries(self):
        canaries = [
            ('l2w', 'Q2Q_back360', 0.20, 10.0),
            ('tron2_sf', 'stand_jump_yaw360', 0.25, 10.0),
            ('tron2_wf', 'stand_front360', 0.60, 15.0),
            ('g1', 'stand_back360', 0.60, 15.0),
            ('g1', 'all42stand_front270', 0.35, 15.0),
        ]
        found = 0
        for robot, clip, max_res, max_sp in canaries:
            rdir = ROOT / 'outputs/anyflip/to' / robot
            if not rdir.is_dir():
                continue
            vp = rdir / clip / 'verify.json'
            self.assertTrue(vp.is_file(), f'Missing canary receipt {vp}')
            found += 1
            d = json.loads(vp.read_text())
            self.assertTrue(d.get('converged'), f'{robot}/{clip} did not converge')
            self.assertLessEqual(float(d.get('id_base_resid', 0.0)), max_res, f'{robot}/{clip} base_resid too high')
            self.assertLessEqual(float(d.get('self_pen_mm', 0.0)), max_sp, f'{robot}/{clip} self_pen too high')
        if found == 0:
            self.skipTest('AnyFlip TO receipts not on disk')


if __name__ == '__main__':
    unittest.main()
