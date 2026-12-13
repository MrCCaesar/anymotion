"""Unit and integration tests for the unified declarative TO compiler (anyto.unified)."""
from __future__ import annotations

import unittest

from anyto import dense_check
from anyto.unified import DimensionlessCostCfg, compile_motion


class TestUnifiedTO(unittest.TestCase):
    def test_dimensionless_cost_defaults(self):
        cfg = DimensionlessCostCfg()
        self.assertGreater(cfg.w_u, 0.0)
        self.assertGreater(cfg.w_time, 0.0)
        self.assertLess(cfg.tau_margin, 1.0)
        self.assertLess(cfg.env_margin, 1.0)

    def test_compile_all_four_domains_zero_custom_constraints(self):
        from anyflip import load_robot
        from anyflip.to import tasks as af_tasks, unified as af_u
        from anytask.registry import load_task_module

        r = load_robot('l2')
        row = next(x for x in r.spec['targets'] if x['id'] == 'Q2Q_back360')
        pb_l2 = af_tasks.make_problem(af_tasks.parse(row, r), r)
        specs = [
            ('anyflip_l2', af_u.problem_to_motion_spec(pb_l2, task_id=row['id'])),
            ('poles', load_task_module('poles').build_motion_spec(load_task_module('poles').make_problem())),
            ('twinbar', load_task_module('twinbar').build_motion_spec(load_task_module('twinbar').make_problem())),
            ('tosscatch', load_task_module('tosscatch').build_motion_spec(load_task_module('tosscatch').make_problem())),
        ]
        for name, spec in specs:
            with self.subTest(task=name):
                compiled = compile_motion(spec)
                self.assertEqual(compiled.telemetry['n_custom_constraints'], 0)
                self.assertGreater(compiled.nlp.nx, 0)
                self.assertEqual(len(compiled.phases), len(spec.phases))

    def test_solve_and_audit_anyflip_l2_back360(self):
        from anyflip import load_robot
        from anyflip.to import tasks as af_tasks
        from anyflip.to.solve import export, initial_guess, solve

        r = load_robot('l2')
        row = next(x for x in r.spec['targets'] if x['id'] == 'Q2Q_back360')
        pb = af_tasks.make_problem(af_tasks.parse(row, r), r)
        res = solve(pb, initial_guess(pb), max_iter=300, verbose=False, task_id=row['id'])
        self.assertTrue(res['ok'], f'IPOPT failed: {res["status"]}')
        self.assertEqual(res['telemetry']['n_custom_constraints'], 0)
        audit = dense_check(r, export(pb, res, fps=250))
        self.assertLess(audit['base_resid_mg'], 0.05)
        self.assertLessEqual(audit['tau_ratio_max'], 1.0)
        self.assertLessEqual(audit['motor_env_max'], 1.0)

    def test_all_504_tasks_use_default_cost_and_zero_custom_constraints(self):
        from anyflip import load_robot
        from anyflip.to import tasks as af_tasks, unified as af_u
        from anytask.registry import TASKS, load_task_module

        default_cost = DimensionlessCostCfg()
        for name in TASKS:
            with self.subTest(anytask=name):
                mod = load_task_module(name)
                sp = mod.build_motion_spec(mod.make_problem())
                self.assertEqual(sp.cost, default_cost)
                compiled = compile_motion(sp)
                self.assertEqual(compiled.telemetry['n_custom_constraints'], 0)
                self.assertGreater(compiled.telemetry['nx'], 0)

        for rb in ('l2w', 'l2', 'as2w', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1'):
            with self.subTest(anyflip=rb):
                r = load_robot(rb)
                for row in r.spec['targets']:
                    pb = af_tasks.make_problem(af_tasks.parse(row, r), r)
                    sp = af_u.problem_to_motion_spec(pb, task_id=row['id'])
                    self.assertEqual(sp.cost, default_cost)
                for is_m in (True, False):
                    row = next(
                        (x for x in r.spec['targets']
                         if bool(af_tasks.make_problem(af_tasks.parse(x, r), r).mirror) == is_m),
                        None,
                    )
                    if row is not None:
                        pb = af_tasks.make_problem(af_tasks.parse(row, r), r)
                        compiled = compile_motion(af_u.problem_to_motion_spec(pb, task_id=row['id']))
                        self.assertEqual(compiled.telemetry['n_custom_constraints'], 0)

    def test_per_phase_int_nodes_and_two_stage_and_ref_track(self):
        from dataclasses import replace
        import casadi as ca
        import numpy as np
        from anyto import Robot, audit_mujoco_penetration, quat_dist_sq
        from anyto.unified import (
            BodySpec, ClearanceSpec, ContactSpec, MotionSpec, PhaseSpec, RefTrackGoal,
            StateFix, preflight_check, ref_track_guess, solve_motion,
        )

        # 1. quat_dist_sq double-cover invariance & smooth zero gradient at identity
        qs = ca.SX.sym('q', 4)
        qref = np.array([0.0, 0.0, 0.0, 1.0])
        qd_fn = ca.Function('qd', [qs], [quat_dist_sq(qs, qref), ca.gradient(quat_dist_sq(qs, qref), qs)])
        d_pos, g_pos = qd_fn(qref)
        d_neg, g_neg = qd_fn(-qref)
        self.assertAlmostEqual(float(d_pos), 0.0, places=12)
        self.assertAlmostEqual(float(d_neg), 0.0, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(np.array(g_pos))), 0.0, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(np.array(g_neg))), 0.0, places=12)

        # 2. Pure MJCF G1 limits + ground_clearance_fn + audit_mujoco_penetration
        r_g1 = Robot('assets/g1/robot.json')
        self.assertLess(r_g1.qlo[r_g1.names.index('left_hip_roll_joint')], -0.4)
        self.assertGreater(r_g1.qhi[r_g1.names.index('left_hip_roll_joint')], 2.0)
        gc_all = r_g1.ground_clearance_fn(include_feet=True)
        gc_ex = r_g1.ground_clearance_fn(exclude_links=('left_wrist_yaw_link', 'right_wrist_yaw_link'), include_feet=False)
        self.assertGreater(gc_all.size1_out(0), gc_ex.size1_out(0))
        q_cross = r_g1.stance_q('stand').copy()
        q_cross[r_g1.iq[r_g1.names.index('left_hip_roll_joint')]] = -0.45
        q_cross[r_g1.iq[r_g1.names.index('right_hip_roll_joint')]] = 0.45
        aud = audit_mujoco_penetration(r_g1, np.stack([r_g1.stance_q('stand'), q_cross]))
        self.assertGreater(aud['n_robot_geoms'], 20)
        self.assertGreater(aud['self_pen_max_mm'], 40.0)

        # 3. RefTrackGoal + PhaseSpec.int_nodes + preflight_check + two_stage solve on Beni
        r = Robot('assets/beni/robot.json')
        q0 = r.stance_q('stand')
        Q_ref = np.repeat(q0[:, None], 7, axis=1)
        Q_ref[0, :] = np.linspace(0.0, 0.15, 7)
        p_full = PhaseSpec(
            name='roll', n=6, T=(0.35, 0.45),
            contacts=(ContactSpec(name='w', body='beni', kind='ee', ee_indices=(0, 1), friction=0.8),),
            clearances=(ClearanceSpec(bodies=('beni',), fn=r.ground_clearance_fn(include_feet=False), lb=0.0),),
            goals=(StateFix(body='beni', q=q0, v=np.zeros(r.nv), at='start'),
                   RefTrackGoal(body='beni', Q_ref=Q_ref)),
        )
        sp_full = MotionSpec(name='beni_ref', bodies=(BodySpec(name='beni', robot=r, q_nom=q0),), phases=(p_full,))
        sp_noint = replace(sp_full, phases=(replace(p_full, int_nodes=()),))
        c_full, c_noint = compile_motion(sp_full), compile_motion(sp_noint)
        ng_full = sum(int(np.sum(np.isfinite(lb) | np.isfinite(ub))) for _, _, lb, ub, ic, *_ in c_full.nlp.blocks if not ic)
        ng_noint = sum(int(np.sum(np.isfinite(lb) | np.isfinite(ub))) for _, _, lb, ub, ic, *_ in c_noint.nlp.blocks if not ic)
        self.assertGreater(ng_full, ng_noint)

        # Preflight detects bad StateFix clearance (< 1 s)
        q_bad = q0.copy(); q_bad[2] -= 0.25
        sp_bad = replace(sp_noint, phases=(replace(p_full, int_nodes=(), goals=(StateFix(body='beni', q=q_bad, at='start'),)),))
        warns = preflight_check(compile_motion(sp_bad), ref_track_guess(sp_bad, {'beni': [Q_ref]}, [0.4]), verbose=False)
        self.assertTrue(any('clearance' in w for w in warns))

        # Two-stage solve succeeds cleanly
        guess = ref_track_guess(sp_full, {'beni': [Q_ref]}, [0.4])
        sol, meta = solve_motion(c_full, guess, max_iter=150, verbose=False, two_stage=True)
        self.assertTrue(meta['ok'], f'Two-stage RefTrack failed: {meta["status"]}')
        self.assertIn('stage1', meta)
        self.assertEqual(len(sol), 1)

    def test_clearance_slices_invalid_at_ee_skip_flags_and_auto_quat_norm(self):
        import casadi as ca
        import numpy as np
        from anyto import Robot
        from anyto.unified import (
            BodySpec, ClearanceSpec, ContactSpec, DimensionlessCostCfg, MotionSpec, PhaseSpec, StateFix, compile_motion,
        )

        r = Robot('assets/beni/robot.json')
        # Lazy symbolic(): CRBA-based 'impact' is deferred until accessed
        sym = r.symbolic()
        self.assertIn('impact', sym)
        self.assertNotIn('impact', dict.keys(sym))
        imp_fn = sym['impact']
        self.assertIsNotNone(imp_fn)
        self.assertIn('impact', dict.keys(sym))

        q0 = r.stance_q('stand')
        qs = ca.SX.sym('q', r.nq)
        clr_fn = ca.Function('z_clr', [qs], [qs[2]])

        # 1. ClearanceSpec(at='all'/'interior') with arbitrary knot_slice never mismatches shapes
        for at_mode in ('interior', 'all'):
            for sl in (slice(1, 7), slice(-2, None), slice(0, 6, 2), slice(1, 6, 2), slice(6, 7)):
                with self.subTest(at=at_mode, sl=sl):
                    sp = MotionSpec(
                        'sl_test', (BodySpec('b', r, q0),),
                        (PhaseSpec('p0', 6, (0.3, 0.6), clearances=(ClearanceSpec(('b',), clr_fn, 0.05, at_mode, sl),),
                                   goals=(StateFix('b', q=q0, v=np.zeros(r.nv), at='start'),)),),
                        DimensionlessCostCfg(),
                    )
                    cm = compile_motion(sp)
                    self.assertGreater(cm.nlp.nx, 0)

        # 2. Invalid ClearanceSpec.at raises ValueError
        sp_bad_at = MotionSpec(
            'bad_at', (BodySpec('b', r, q0),),
            (PhaseSpec('p0', 4, (0.3, 0.6), clearances=(ClearanceSpec(('b',), clr_fn, 0.05, 'invalid_mode'),)),),
            DimensionlessCostCfg(),
        )
        with self.assertRaises(ValueError):
            compile_motion(sp_bad_at)

        def _count_constraints(compiled):
            return sum(int(np.sum(np.isfinite(lb) | np.isfinite(ub))) for _, _, lb, ub, ic, *_ in compiled.nlp.blocks if not ic)

        # 3. ee contact obeys skip_start_fixed and skip_end_fixed_v
        mk_ee = lambda ss, se: compile_motion(MotionSpec(
            'ee_skip', (BodySpec('b', r, q0),),
            (PhaseSpec('p0', 4, (0.3, 0.6),
                       contacts=(ContactSpec('w', 'b', 'ee', ee_indices=(0, 1), friction=0.8,
                                             skip_start_fixed=ss, skip_end_fixed_v=se),),
                       goals=(StateFix('b', q=q0, v=np.zeros(r.nv), at='start'),), int_nodes=()),),
            DimensionlessCostCfg(),
        ))
        ng_skip_both = _count_constraints(mk_ee(True, True))
        ng_keep_start = _count_constraints(mk_ee(False, True))
        ng_keep_end_v = _count_constraints(mk_ee(True, False))
        self.assertGreater(ng_keep_start, ng_skip_both)
        self.assertGreater(ng_keep_end_v, ng_skip_both)

        # 4. Floating-base body without StateFix(q=...) at ip=0, k=0 and without PeriodicGoal auto-adds ||q0[3:7]||^2 == 1
        sp_free_q0 = MotionSpec('free_q0', (BodySpec('b', r, q0),), (PhaseSpec('p0', 3, (0.3, 0.6), int_nodes=()),), DimensionlessCostCfg())
        sp_fix_q0 = MotionSpec('fix_q0', (BodySpec('b', r, q0),),
                               (PhaseSpec('p0', 3, (0.3, 0.6), goals=(StateFix('b', q=q0, at='start'),), int_nodes=()),),
                               DimensionlessCostCfg())
        c_free, c_fix = compile_motion(sp_free_q0), compile_motion(sp_fix_q0)
        self.assertEqual(_count_constraints(c_free) - _count_constraints(c_fix), 1)

    def test_nlp_params_on_momentum_local_selfcol_adaptive_int_and_mjcf_fingerprint(self):
        import tempfile
        from pathlib import Path
        import casadi as ca
        import numpy as np
        from anyto import NLP, Robot, dense_check
        from anyto.robot import _mjcf_fingerprint
        from anyto.unified import compile_motion, solve_motion
        from anyflip import load_robot
        from anyflip.to import tasks as af_tasks, unified as af_u
        from anyflip.to.solve import export as af_export, initial_guess as af_guess

        # 1. NLP runtime params (not allocated as decision variables, exact value & gradient)
        z = ca.SX.sym('z', 2)
        p = ca.SX.sym('p', 2)
        f_cost = ca.Function('fc', [z, p], [ca.sumsqr(z - p)])
        nlp = NLP()
        X = nlp.var(2, 3, lb=-10.0, ub=10.0)
        targets = np.array([[1.0, -2.0, 3.0], [0.5, 1.5, -0.5]])
        nlp.minimize(f_cost, [X], params=[targets])
        self.assertEqual(nlp.nx, 6)
        sol = nlp.solve(nlp.solver({'print_time': False, 'ipopt.print_level': 0, 'ipopt.sb': 'yes'}), np.zeros(nlp.nx))
        np.testing.assert_allclose(np.asarray(sol['x']).reshape(2, 3, order='F'), targets, atol=1e-7)

        # 2. O(N) joint_momentum_fn matches dense CRBA to machine precision and local-FK selfcol is SE(3)-invariant
        r = Robot('assets/g1/robot.json')
        rng = np.random.default_rng(7)
        q = r.stance_q('stand').copy()
        q[r.iq] = np.clip(q[r.iq] + 0.15 * rng.standard_normal(r.nj), r.qlo + 0.05, r.qhi - 0.05)
        v = 0.4 * rng.standard_normal(r.nv)
        l_on = np.asarray(r.joint_momentum_fn()(q[r.iq], v[r.iv])).ravel()
        qs = ca.SX.sym('q', r.nq)
        q_loc = q.copy(); q_loc[:3] = 0.0; q_loc[3:7] = np.array([0.0, 0.0, 0.0, 1.0])
        M = np.asarray(ca.Function('crba_num', [qs], [r.tree.sx_crba(qs)])(q_loc), float)
        oMi_R, oMi_p, _ = r.tree.sx_frames_fk(qs)
        c_loc = np.asarray(r.com_fn(qs, oMi_R, oMi_p)(q_loc)).ravel()
        l_ref = M[3:6, 6:] @ v[6:] - np.cross(c_loc, M[0:3, 6:] @ v[6:])
        np.testing.assert_allclose(l_on, l_ref, atol=1e-11)

        sc_fn = r.symbolic()['selfcol']
        q_shift = q.copy()
        q_shift[:3] += np.array([4.2, -3.1, 1.7])
        q_shift[3:7] = np.array([0.5, -0.5, 0.5, 0.5])
        np.testing.assert_allclose(np.asarray(sc_fn(q)).ravel(), np.asarray(sc_fn(q_shift)).ravel(), atol=1e-12)

        # 3. _mjcf_fingerprint detects changes inside <include> sub-files
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            inc = d / 'part.xml'
            main = d / 'root.xml'
            inc.write_text('<mujocoinclude><geom type="sphere" size="0.1"/></mujocoinclude>')
            main.write_text('<mujoco><worldbody><include file="part.xml"/></worldbody></mujoco>')
            fp1 = _mjcf_fingerprint(main)
            inc.write_text('<mujocoinclude><geom type="sphere" size="0.2"/></mujocoinclude>')
            fp2 = _mjcf_fingerprint(main)
            self.assertNotEqual(fp1, fp2)

        # 4. adaptive_int solves Beni backflip cleanly with dense gates satisfied
        rb = load_robot('beni')
        row = next(x for x in rb.spec['targets'] if x['id'] == 'stand_back360')
        pb = af_tasks.make_problem(af_tasks.parse(row, rb), rb)
        spec = af_u.problem_to_motion_spec(pb, task_id=row['id'])
        guess = af_u.convert_initial_guess(pb, af_guess(pb))
        sol_u, meta = solve_motion(compile_motion(spec), guess, max_iter=500, verbose=False, preflight=False, adaptive_int=True)
        self.assertTrue(meta['ok'], f'adaptive_int failed: {meta["status"]}')
        self.assertIn('adaptive_active_intervals', meta)
        chk = dense_check(rb, af_export(pb, dict(phases=af_u.unpack_to_anyflip(pb, sol_u), ok=True), fps=250))
        self.assertLess(chk['base_resid_mg'], 0.10)
        self.assertLessEqual(chk['tau_ratio_max'], 1.0)
        self.assertLessEqual(chk['motor_env_max'], 1.0)


if __name__ == '__main__':
    unittest.main()
