"""Unit tests for AnyFlip unified to.ext engine and Stage-1 3D apparatus extensions."""
import json
import tempfile
import unittest
from pathlib import Path

import casadi as ca
import numpy as np

from anyflip import load_robot as CoreRobot
from anyflip.to.problem import Phase, Problem
from anyflip.to.unified import problem_to_motion_spec
from anyto.unified import compile_motion
from anytask import (
    ApparatusRobot,
    friction_cone_3d,
    load_task_module,
    np_box_dist,
    np_capsule_dist,
    ry_rz_quat,
    sx_box_dist,
    sx_capsule_dist,
    sx_ks_min,
)
from anytask.tasks.apparatus.halfpipe import (
    build as build_halfpipe,
    initial_guess as halfpipe_initial_guess,
    make_problem as make_halfpipe_problem,
)
from anytask.tasks.apparatus.ladder import (
    LIMB_NAMES,
    Ladder,
    LadderRobot,
    build as build_ladder,
    initial_guess as ladder_initial_guess,
    make_problem as make_ladder_problem,
)
from anytask.tasks.apparatus.spiderman import (
    build as build_spiderman,
    initial_guess as spiderman_initial_guess,
    make_problem as make_spiderman_problem,
)
from anytask.tasks.apparatus.twinbar import (
    build as build_twinbar,
    initial_guess as twinbar_initial_guess,
    make_problem as make_twinbar_problem,
)
from anytask.tasks.multibody.hookladder import (
    HookLadderArena,
    HookLadderSystem,
    build as build_hookladder,
    initial_guess as hookladder_initial_guess,
    make_hookladder_problem,
)
from anytask.tasks.multibody.tosscatch import (
    CoupledRobots,
    TossCatchArena,
    build as build_tosscatch,
    initial_guess as tosscatch_initial_guess,
    make_problem as make_tosscatch_problem,
)
from anytask.tasks.parkour.poles import (
    build as build_poles,
    initial_guess as poles_initial_guess,
    make_problem as make_poles_problem,
)
from anyto import Robot as BaseAnyTORobot

ROOT = Path(__file__).resolve().parents[1]


class TestToExtCore(unittest.TestCase):
    def test_sdf_and_cone_primitives(self):
        rng = np.random.default_rng(7)
        ps = ca.SX.sym('p', 3)
        center = np.array([0.2, -0.1, 0.5])
        half = np.array([0.3, 0.25, 0.15])
        f_box = ca.Function('b', [ps], [sx_box_dist(ps, center, half)])
        a, b, rad = np.array([-0.2, -0.3, 0.4]), np.array([0.3, 0.4, 0.9]), 0.05
        f_cap = ca.Function('c', [ps], [sx_capsule_dist(ps, a, b, rad)])
        for _ in range(10):
            p = rng.uniform([-0.8, -0.8, 0.0], [0.8, 0.8, 1.5])
            self.assertAlmostEqual(np_box_dist(p, center, half), float(f_box(p)), places=4)
            self.assertAlmostEqual(np_capsule_dist(p, a, b, rad), float(f_cap(p)), places=4)

        fs = ca.SX.sym('f', 3)
        cone_fn = ca.Function('cone', [fs], [friction_cone_3d(fs, np.array([0., 0., 1.]),
                                                              np.array([1., 0., 0.]), np.array([0., 1., 0.]), 0.8, 8)])
        self.assertTrue(np.all(np.array(cone_fn([10.0, -5.0, 100.0])).ravel() >= 0.0))
        self.assertTrue(np.any(np.array(cone_fn([100.0, 0.0, 10.0])).ravel() < 0.0))

        g = ca.SX.sym('g', 3)
        ks_fn = ca.Function('ks', [g], [sx_ks_min([g[0], g[1], g[2]], beta=50.0)])
        self.assertLessEqual(float(ks_fn([0.5, 0.1, 0.8])), 0.1)
        self.assertGreater(float(ks_fn([0.5, 0.1, 0.8])), 0.07)

    def test_apparatus_robot_inherits_to_robot(self):
        r = ApparatusRobot('g1')
        self.assertIsInstance(r, BaseAnyTORobot)
        self.assertEqual(len(r.hand_link_frames), 2)
        self.assertEqual(len(r.foot_frames), 6)
        self.assertEqual(len(r.spheres), len(r.sphere_links))

    def test_core_to_pt_only_and_res_box_fl(self):
        r = CoreRobot('tron2_sf')
        q0 = r.stance_q('stand')
        pb = Problem(
            robot=r,
            phases=[
                Phase('push', (0, 1), 6, (0.35, 0.65)),
                Phase('toeoff', (0, 1), 4, (0.08, 0.25), pt_only=(0, 1)),
                Phase('flight', (), 8, (0.45, 0.70)),
                Phase('land', (0, 1), 6, (0.45, 0.85)),
            ],
            q_start=q0,
            q_end=q0.copy(),
            axis=np.array([0.0, -1.0, 0.0]),
            theta=2.0 * np.pi,
            mirror=r.mirror,
        )
        spec = problem_to_motion_spec(pb, task_id='tron2_sf_pt_only_test')
        compiled = compile_motion(spec)
        nlp, ph = compiled.nlp, compiled.phases
        self.assertEqual(len(ph), 4)
        # Toe-off phase uses pt_only=(0, 1): 1 toe contact point per foot instead of 2
        self.assertEqual(len(ph[1]['contacts']), 1)
        c_var = next(iter(ph[1]['contacts'].values()))
        self.assertEqual(c_var['F'].shape[0], 3)  # mirrored: 1 indep foot x 1 toe x 3
        lbx = np.concatenate(nlp.lbx)
        ubx = np.concatenate(nlp.ubx)
        self.assertTrue(np.all(lbx <= ubx + 1e-12))


class TestLadderExtension(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ladder = Ladder(n_rungs=11, rung_dx=0.04, rung_dz=0.22)
        cls.robot = LadderRobot()
        cls.fn = cls.robot.symbolic(cls.ladder)

    def test_capsule_sdf_matches_numpy(self):
        rng = np.random.default_rng(42)
        ps = ca.SX.sym('p', 3)
        for k in range(self.ladder.n_rungs):
            a, b = self.ladder.rung_endpoints(k)
            f = ca.Function('d', [ps], [sx_capsule_dist(ps, a, b, self.ladder.rung_radius)])
            for _ in range(5):
                p = rng.uniform([-0.4, -0.5, 0.0], [0.6, 0.5, 2.5])
                self.assertAlmostEqual(
                    np_capsule_dist(p, a, b, self.ladder.rung_radius),
                    float(f(p)),
                    places=5,
                )

    def test_inverted_anchor_pose_facing_ladder_and_clear(self):
        q = self.robot.inverted_anchor_pose(self.ladder, rung_hand=1, rung_foot=5)
        lp = self.robot.limb_positions(q)
        xf, zf = self.ladder.heel_hook_target(5)
        xh, zh = self.ladder.hand_hook_target(1)
        for nm in ('LF', 'RF'):
            self.assertAlmostEqual(lp[nm][0], xf, delta=0.01)
            self.assertAlmostEqual(lp[nm][2], zf, delta=0.01)
        for nm in ('LH', 'RH'):
            self.assertAlmostEqual(lp[nm][0], xh, delta=0.01)
            self.assertAlmostEqual(lp[nm][2], zh, delta=0.01)
        self.assertLess(q[0], 0.0)
        self.assertGreater(lp['LF'][2], lp['LH'][2] + 0.7)
        bc = np.array(self.fn['body_clear'](q)).ravel()
        self.assertGreater(float(bc.min()), 0.01)
        for nm in LIMB_NAMES:
            lc = np.array(self.fn['limb_clear'][nm](q)).ravel()
            self.assertGreater(float(lc.min()), 0.0)
        sc = np.array(self.fn['selfcol'](q)).ravel()
        self.assertGreater(float(sc.min()), 0.0)

    def test_mujoco_scene_loads(self):
        import mujoco
        with tempfile.TemporaryDirectory() as tmp:
            xml = self.ladder.build_mujoco_scene(self.robot.mjcf_path, Path(tmp) / 'scene.xml')
            m = mujoco.MjModel.from_xml_path(str(xml))
            self.assertGreater(m.ngeom, 30)
            self.assertGreaterEqual(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'ladder_rung_9'), 0)

    def test_8phase_nlp_builds_cleanly(self):
        pb = make_ladder_problem(self.robot, self.ladder, rung_hand_start=1, rung_span=4, n_steps=1)
        self.assertEqual(len(pb.phases), 8)
        g = ladder_initial_guess(pb)
        self.assertEqual(len(g), 8)
        nlp, ph = build_ladder(pb)
        self.assertEqual(len(ph), 8)
        self.assertGreater(nlp.nx, 10000)

    def test_staged_receipt_if_present(self):
        rec_path = ROOT / 'outputs/anytask/tasks/apparatus/ladder/receipt.json'
        if not rec_path.exists():
            self.skipTest('No staged ladder receipt')
        rec = json.loads(rec_path.read_text())
        self.assertTrue(rec['solver']['ok'])
        self.assertEqual(rec['solver']['status'], 'Solve_Succeeded')
        audit = rec['audit_250hz']
        self.assertLessEqual(audit['max_tau_ratio'], 1.00)
        self.assertLessEqual(audit['max_pmsm_ratio'], 1.00)
        self.assertLess(audit['max_base_wrench_mg'], 0.10)
        self.assertLess(audit['max_contact_pos_err_mm'], 6.0)
        self.assertGreater(audit['min_self_clear_mm'], -2.0)
        self.assertGreater(audit['min_body_clear_mm'], 0.0)


class TestTwinBarExtension(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pb = make_twinbar_problem()
        cls.robot = cls.pb.robot
        cls.arena = cls.pb.arena

    def test_hanging_and_crouch_poses(self):
        r, a, pb = self.robot, self.arena, self.pb
        for q, bid in ((pb.q_hang1, 1), (pb.q_top1, 1), (pb.q_hang2, 2)):
            _, _, _, oMf_p = r.tree.frame_placements(q)
            hp = {nm: oMf_p[fid] for nm, fid in r.hand_frames.items()}
            bc = a.bar_center(bid)
            for nm in ('LH', 'RH'):
                err = np.hypot(hp[nm][0] - bc[0], hp[nm][2] - bc[2])
                self.assertLess(err, 0.004, f'Bar {bid} {nm} err={err:.4f} m')
        self.assertGreater(pb.q_land[2] - pb.q_crouch[2], 0.18)
        ik = r.iq[r.names.index('left_knee_joint')]
        self.assertGreater(pb.q_crouch[ik], 1.40)
        for q in (pb.q_crouch, pb.q_land):
            fp = r.foot_positions(q)
            self.assertAlmostEqual(min(p[2] for p in fp.values()), 0.0, places=3)

    def test_quaternion_continuity_across_all_5_phases(self):
        gs = twinbar_initial_guess(self.pb)
        for i, g in enumerate(gs):
            Q = g['Q']
            for k in range(Q.shape[1] - 1):
                dot = float(Q[3:7, k] @ Q[3:7, k + 1])
                self.assertGreater(dot, 0.55, f'Phase {i} step {k} quaternion jump dot={dot:.3f}')
        q_end = gs[-1]['Q'][3:7, -1]
        self.assertGreater(float(q_end @ ry_rz_quat(-10.0 * np.pi, 2.0 * np.pi)), 0.99)

    def test_mujoco_arena_loads(self):
        import mujoco
        with tempfile.TemporaryDirectory() as tmp:
            xml = self.arena.build_mujoco_scene(self.robot.mjcf_path, Path(tmp) / 'arena.xml')
            m = mujoco.MjModel.from_xml_path(str(xml))
            self.assertGreater(m.ngeom, 30)

    def test_nlp_builds_cleanly(self):
        nlp, ph = build_twinbar(self.pb)
        self.assertEqual(len(ph), 5)
        self.assertTrue(ph[2]['has_impact'])
        self.assertTrue(ph[4]['has_impact'])
        lbx = np.concatenate(nlp.lbx)
        ubx = np.concatenate(nlp.ubx)
        self.assertTrue(np.all(lbx <= ubx + 1e-12))
        self.assertGreater(nlp.nx, 18000)

    def test_biomechanical_priors_well_defined(self):
        Lj = self.robot.joint_momentum_fn()
        comp = self.robot.compactness_fn()
        qj = self.pb.q_land[self.robot.iq]
        L0 = np.array(Lj(qj, np.zeros_like(qj))).ravel()
        self.assertTrue(np.allclose(L0, 0.0, atol=1e-10))
        self.assertGreater(float(comp(qj)), 0.1)

    def test_staged_receipt_if_present(self):
        rec_path = ROOT / 'outputs/anytask/tasks/apparatus/twinbar/receipt.json'
        if not rec_path.exists():
            self.skipTest('No staged cold-start twinbar receipt')
        rec = json.loads(rec_path.read_text())
        self.assertTrue(rec['solver']['ok'])
        self.assertEqual(rec['solver']['status'], 'Solve_Succeeded')
        audit = rec['audit_250hz']
        self.assertLessEqual(audit['max_pmsm_ratio'], 1.00)
        self.assertLess(audit['min_p3_twist_fwd_dot'], -0.90)
        self.assertGreater(audit['min_self_clear_mm'], -5.0)
        self.assertLess(audit['max_mujoco_self_pen_mm'], 5.0)


class TestExtremeApparatusExtensions(unittest.TestCase):
    def _assert_valid_nlp(self, nlp):
        lbx = np.concatenate(nlp.lbx)
        ubx = np.concatenate(nlp.ubx)
        self.assertTrue(np.all(lbx <= ubx + 1e-12))
        self.assertGreater(nlp.nx, 5000)

    def test_halfpipe_nlp_and_receipt(self):
        pb = make_halfpipe_problem()
        gs = halfpipe_initial_guess(pb)
        self.assertEqual(len(gs), len(pb.phases))
        nlp, ph = build_halfpipe(pb)
        self.assertEqual(len(ph), len(pb.phases))
        self._assert_valid_nlp(nlp)
        rec_path = ROOT / 'outputs/anytask/tasks/apparatus/halfpipe/receipt.json'
        if rec_path.exists():
            rec = json.loads(rec_path.read_text())
            self.assertTrue(rec['solver']['ok'])
            self.assertLessEqual(rec['audit_250hz']['max_tau_ratio'], 1.02)
            self.assertLessEqual(rec['audit_250hz']['max_pmsm_ratio'], 0.98)
            self.assertGreater(rec['audit_250hz']['min_loop_total_fn_n'], 50.0)

    def test_poles_nlp_and_receipt(self):
        pb = make_poles_problem()
        gs = poles_initial_guess(pb)
        self.assertEqual(len(gs), len(pb.phases))
        nlp, ph = build_poles(pb)
        self.assertEqual(len(ph), len(pb.phases))
        self._assert_valid_nlp(nlp)
        rec_path = ROOT / 'outputs/anytask/tasks/parkour/poles/receipt.json'
        if rec_path.exists():
            rec = json.loads(rec_path.read_text())
            self.assertTrue(rec['solver']['ok'])
            self.assertLessEqual(rec['audit_250hz']['max_tau_ratio'], 1.02)
            self.assertLessEqual(rec['audit_250hz']['max_pmsm_ratio'], 0.98)
            self.assertLess(rec['audit_250hz']['max_pole_cop_radius_m'], rec['audit_250hz']['pole_cap_radius_m'])

    def test_spiderman_nlp_and_receipt(self):
        pb = make_spiderman_problem()
        gs = spiderman_initial_guess(pb)
        self.assertEqual(len(gs), len(pb.phases))
        nlp, ph = build_spiderman(pb)
        self.assertEqual(len(ph), len(pb.phases))
        self._assert_valid_nlp(nlp)
        rec_path = ROOT / 'outputs/anytask/tasks/apparatus/spiderman/receipt.json'
        if rec_path.exists():
            rec = json.loads(rec_path.read_text())
            self.assertTrue(rec['solver']['ok'])
            self.assertLessEqual(rec['audit_250hz']['max_tau_ratio'], 1.02)
            self.assertLessEqual(rec['audit_250hz']['max_pmsm_ratio'], 0.98)
            self.assertGreater(rec['audit_250hz']['min_web_tension_n'], 0.0)

    def test_tosscatch_nlp_and_receipt(self):
        arena = TossCatchArena()
        robots = CoupledRobots()
        pb = make_tosscatch_problem(robots, arena)
        gs = tosscatch_initial_guess(pb)
        self.assertEqual(len(gs), len(pb.phases))
        nlp, ph = build_tosscatch(pb)
        self.assertEqual(len(ph), len(pb.phases))
        self._assert_valid_nlp(nlp)
        rec_path = ROOT / 'outputs/anytask/tasks/multibody/tosscatch/receipt.json'
        if rec_path.exists():
            rec = json.loads(rec_path.read_text())
            self.assertTrue(rec['solver']['ok'])
            self.assertEqual(rec['audit_250hz']['newton_3rd_law_max_res_n'], 0.0)
            self.assertGreater(rec['audit_250hz']['beni_revolutions'], 2.5)

    def test_hookladder_arena_and_system(self):
        import mujoco
        arena = HookLadderArena()
        system = HookLadderSystem(arena)
        self.assertEqual(system.lad.nq, 7)
        self.assertEqual(system.lad.nv, 6)
        with tempfile.TemporaryDirectory() as tmp:
            xml = arena.build_mujoco_scene(system.g1.mjcf_path, Path(tmp) / 'hookladder.xml')
            m = mujoco.MjModel.from_xml_path(str(xml))
            self.assertGreaterEqual(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'hook_ladder'), 0)
        rec_path = ROOT / 'outputs/anytask/tasks/multibody/hookladder/receipt.json'
        if rec_path.exists():
            rec = json.loads(rec_path.read_text())
            self.assertTrue(rec['solver']['ok'])
            self.assertEqual(rec['audit_250hz']['newton_3rd_law_max_res_n'], 0.0)
            self.assertLessEqual(rec['audit_250hz']['g1_max_tau_ratio'], 1.08)
            self.assertLessEqual(rec['audit_250hz']['g1_max_pmsm_ratio'], 0.98)
            self.assertGreater(rec['audit_250hz']['total_climb_m'], 4.0)

    def test_trapeze_arena_and_system(self):
        import mujoco
        from anytask.tasks.multibody.trapeze import TrapezeArena, make_trapeze_problem
        pb = make_trapeze_problem(TrapezeArena())
        with tempfile.TemporaryDirectory() as tmp:
            xml = pb.arena.build_mujoco_scene(pb.robot.mjcf_path, Path(tmp) / 'trapeze.xml')
            m = mujoco.MjModel.from_xml_path(str(xml))
            self.assertEqual(m.nq, 2 * (7 + pb.robot.nj) + 14)
            self.assertGreaterEqual(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'fly_trapeze_rig'), 0)
            self.assertGreaterEqual(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'cat_trapeze_rig'), 0)
        rec_path = ROOT / 'outputs/anytask/tasks/multibody/trapeze/receipt.json'
        if rec_path.exists():
            rec = json.loads(rec_path.read_text())
            self.assertTrue(rec['solver']['ok'])
            self.assertIn(rec['solver']['status'], ('Solve_Succeeded', 'Solved_To_Acceptable_Level'))
            self.assertEqual(rec['audit_250hz']['newton_3rd_law_max_res_n'], 0.0)
            self.assertLessEqual(rec['audit_250hz']['flyer_max_tau_ratio'], 1.00)
            self.assertLessEqual(rec['audit_250hz']['catcher_max_tau_ratio'], 1.00)
            self.assertLess(rec['audit_250hz']['max_mujoco_fly_cat_pen_mm'], 15.0)

    def test_new_parkour_and_gymnastics_extensions_build_and_receipts(self):
        import importlib
        import mujoco
        specs = (
            ('diving', 'apparatus/diving', 'diving_arena.xml'),
            ('wallflip', 'parkour/wallflip', 'wallflip_arena.xml'),
            ('webster', 'parkour/webster', 'webster_arena.xml'),
            ('thomas', 'apparatus/thomas', 'thomas_arena.xml'),
            ('climb', 'parkour/climb', 'climb_arena.xml'),
            ('wallbounce', 'parkour/wallbounce', 'wallbounce_arena.xml'),
            ('vault', 'parkour/vault', 'vault_arena.xml'),
        )
        for mod_name, out_name, xml_name in specs:
            mod = load_task_module(mod_name)
            pb = mod.make_problem()
            nlp, ph = mod.build(pb)
            if mod_name == 'vault':
                self.assertEqual(len(ph), 9)
            else:
                self.assertEqual(len(ph), len(pb.phases))
            self._assert_valid_nlp(nlp)
            with tempfile.TemporaryDirectory() as tmp:
                xml = pb.arena.build_mujoco_scene(pb.robot.mjcf_path, Path(tmp) / xml_name)
                m = mujoco.MjModel.from_xml_path(str(xml))
                self.assertGreater(m.ngeom, 30)
            rec_path = ROOT / 'outputs' / 'anytask' / 'tasks' / out_name / 'receipt.json'
            if rec_path.exists():
                rec = json.loads(rec_path.read_text())
                a = rec['audit_250hz']
                self.assertTrue(rec['solver']['ok'], mod_name)
                self.assertLessEqual(a['max_tau_ratio'], 1.30 if mod_name == 'vault' else 1.05, mod_name)
                self.assertLessEqual(a['max_pmsm_ratio'], 0.98, mod_name)
                if mod_name == 'wallflip':
                    self.assertEqual(a['approach_steps'], 2)
                    self.assertGreater(a['approach_arm_swing_deg'], 45.0)
                elif mod_name == 'webster':
                    self.assertLess(a['max_takeoff_waist_yaw_deg'], 12.0)
                    self.assertLess(abs(a['travel_x_m']), 0.35)
                    self.assertLess(a['final_pelvis_z_m'], 0.52)
                    self.assertGreater(a['peak_fwd_rf_dx_m'], 0.25)
                    self.assertLess(a['peak_back_rf_dx_m'], -0.20)
                elif mod_name == 'thomas':
                    self.assertGreater(a['total_flair_revolutions'], 2.95)
                    self.assertLess(a['max_vel_ratio'], 0.97)
                    self.assertLess(a['max_mujoco_self_pen_mm'], 30.0)
                    self.assertEqual(a['max_mujoco_floor_pen_mm'], 0.0)
                elif mod_name == 'climb':
                    self.assertGreater(a['dyno_air_time_s'], 0.20)
                    self.assertLess(a['max_mujoco_self_pen_mm'], 5.0)
                elif mod_name == 'wallbounce':
                    self.assertEqual(a['n_wall_kicks'], 4)
                    self.assertGreater(a['min_wall_facing_cos'], 0.80)
                    self.assertLess(a['max_mujoco_env_pen_mm'], 5.0)
                elif mod_name == 'vault':
                    self.assertEqual(a['n_walls'], 3)
                    self.assertEqual(a['n_run_strides'], 8)
                    self.assertGreater(a['avg_run_speed_m_s'], 0.8)
                    self.assertGreater(a['run_arm_swing_deg'], 50.0)
                    self.assertLess(a['run_arm_swing_deg'], 140.0)
                    self.assertGreater(a['low_vault_peak_pelvis_z_m'], 0.95)
                    self.assertLess(a['high_grab_pelvis_z_m'], 1.10)
                    self.assertGreater(a['high_climb_gain_z_m'], 0.12)
                    self.assertGreater(a['min_upright_r22'], 0.30)
                    # Unmasked wrist/hand/ankle audit honestly reports full collision-geom overlap during vaulting
                    self.assertLess(a['max_mujoco_env_pen_mm'], 120.0)


class TestAnyTaskBenchmarkAndBlinkMimic2(unittest.TestCase):
    """Cold-start TO benchmark records and unified BlinkMimic 2 differentiable world-model BPTT stack."""
    ROOT = Path(__file__).resolve().parents[1]

    def test_audit_digest_collapses_task_keys(self):
        from anytask.bench import audit_digest
        d = audit_digest({'g1_max_tau_ratio': 0.8, 'flyer_max_tau_ratio': 0.95, 'max_mujoco_self_pen_mm': 2.0,
                          'max_mujoco_env_pen_mm': 0.5, 'max_base_wrench_mg': 0.1})
        self.assertAlmostEqual(d['max_tau_ratio'], 0.95)
        self.assertAlmostEqual(d['max_self_pen_mm'], 2.0)
        self.assertAlmostEqual(d['max_env_pen_mm'], 0.5)

    def test_task_sim_covers_registry_and_ladder_is_hand_only(self):
        from anytask.registry import TASKS
        for name, entry in TASKS.items():
            self.assertIsInstance(entry.sim_cfg, dict, name)
            self.assertTrue(len(entry.actor_specs) >= 1, name)
        # Ladder must NEVER use bilateral magnetic foot boots
        self.assertEqual(TASKS['ladder'].sim_cfg['grip'], ('hand',))

    def test_blinkmimic2_wm_difffk_policy_and_onnx_cpu(self):
        import mujoco
        import torch
        from anytask.mimic.export_web import BlinkMimicWebPolicy
        from anytask.mimic.wm import Critic, DiffFK, Policy, WorldModel

        m = mujoco.MjModel.from_xml_path(str(self.ROOT / 'assets/beni/mjcf/beni.xml'))
        d = mujoco.MjData(m)
        rng = np.random.default_rng(7)
        qpos = m.qpos0.copy()
        qpos[:3] += rng.uniform(-0.3, 0.3, 3)
        q_rand = rng.normal(size=4)
        qpos[3:7] = q_rand / np.linalg.norm(q_rand)
        qpos[7:] += rng.uniform(-0.3, 0.3, m.nq - 7)
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)

        body_ids = np.arange(1, m.nbody, dtype=int)
        fk = DiffFK(m, body_ids, torch.device('cpu'))
        q_t = torch.tensor(qpos, dtype=torch.float32, requires_grad=True)
        xpos_t = fk(q_t)
        self.assertTrue(np.allclose(xpos_t.detach().numpy(), d.xpos[body_ids], atol=1e-5))
        xpos_t.sum().backward()
        self.assertTrue(bool(q_t.grad.isfinite().all()))

        nu_b = max(int(m.nu), int(m.nv) - 6)
        r_base = torch.randn(50, nu_b)
        act_scale = torch.full((nu_b,), 0.25)
        wm = WorldModel(m, nu=nu_b, xi_dim=4, Tn=50, hidden=(64, 64), r_base_ctrl=r_base, act_scale=act_scale)
        s = torch.cat([torch.tensor(qpos, dtype=torch.float32), torch.zeros(m.nv)]).unsqueeze(0).repeat(3, 1)
        a = torch.zeros(3, nu_b, requires_grad=True)
        a_prev = torch.zeros(3, nu_b)
        f = torch.tensor([0, 10, 20])
        xi = torch.zeros(3, 4)
        # Autonomous control input: WorldModel.inputs embeds u_cur(f) and u_prev(max(f-1,0)) identically
        w_in = wm.inputs(s, a, a_prev, f, xi)
        self.assertTrue(torch.allclose(w_in[:, wm.feat_dim:wm.feat_dim + nu_b], r_base[f], atol=1e-6))
        self.assertTrue(torch.allclose(w_in[:, wm.feat_dim + nu_b:wm.feat_dim + 2 * nu_b], r_base[(f - 1).clamp(min=0)], atol=1e-6))
        s1 = wm.step(s, a, a_prev, f, xi)
        self.assertEqual(tuple(s1.shape), (3, m.nq + m.nv))
        self.assertTrue(bool(s1.isfinite().all()))
        # Grip-conditioned WorldModel: inactive grip zeroes stretch features, active grip exposes anchor vector & grads
        g_body = torch.tensor([int(body_ids[-1])], dtype=torch.long)
        g_local = torch.zeros(1, 3)
        g_tether = torch.tensor([False])
        g_aw = torch.zeros(1, 3)
        g_len = torch.zeros(50, 1)
        wm_g = WorldModel(m, nu=nu_b, xi_dim=4, Tn=50, hidden=(32, 32), r_base_ctrl=r_base, act_scale=act_scale,
                          grip_fk=fk, g_body=g_body, g_local=g_local, g_kind_tether=g_tether,
                          g_anchor_world=g_aw, g_len=g_len)
        g_on = torch.tensor([[False], [True], [True]])
        g_ab = torch.zeros(3, 1, dtype=torch.long)
        g_al = torch.tensor([[[1.0, 0.0, 1.0]], [[1.0, 0.0, 1.0]], [[0.5, 0.5, 0.5]]])
        s_g = s.detach().clone().requires_grad_(True)
        in_g = wm_g.inputs(s_g, a, a_prev, f, xi, g_on=g_on, g_anc_body=g_ab, g_anc_local=g_al)
        gf = in_g[:, wm_g.feat_dim + 2 * nu_b:wm_g.feat_dim + 2 * nu_b + 5]
        self.assertTrue(torch.allclose(gf[0], torch.zeros(5), atol=1e-7))
        self.assertGreater(float(gf[1, 1:4].detach().norm()), 1e-3)
        in_g.sum().backward()
        self.assertTrue(bool(s_g.grad.isfinite().all()))
        # Round-trip targets <-> integrate recovers s1 identically
        tgt = wm.targets(s, s1.detach())
        s1_rt = wm.integrate(s, tgt)
        self.assertTrue(torch.allclose(s1_rt[:, :3], s1.detach()[:, :3], atol=1e-5))
        self.assertTrue(torch.allclose(s1_rt[:, m.nq:], s1.detach()[:, m.nq:], atol=1e-5))

        pi = Policy(obs_dim=24, act_dim=nu_b, hidden=(32, 32))
        cr = Critic(in_dim=28, hidden=(32, 16))
        obs = torch.randn(4, 24)
        self.assertEqual(tuple(pi.act(obs).shape), (4, nu_b))
        self.assertEqual(tuple(cr(torch.randn(4, 28)).shape), (4,))
        wrap = BlinkMimicWebPolicy(pi).eval()
        self.assertTrue(torch.allclose(wrap(obs), pi.act(obs), atol=1e-6))
        # History-conditioned policy (hist=4) matches BlinkMimicWebPolicy identically
        pi4 = Policy(obs_dim=24, act_dim=nu_b, hidden=(32, 32), hist=4)
        obs4 = torch.randn(4, 96)
        wrap4 = BlinkMimicWebPolicy(pi4).eval()
        self.assertTrue(torch.allclose(wrap4(obs4), pi4.act(obs4), atol=1e-6))

    def test_to_benchmark_records_if_present(self):
        p = self.ROOT / 'outputs/anytask/benchmarks/anytask_to_bench.json'
        if not p.is_file():
            self.skipTest('TO benchmark not run')
        from anytask.registry import TASKS
        b = json.loads(p.read_text())
        recs = {r['task']: r for r in b['tasks']}
        self.assertTrue(set(recs).issubset(set(TASKS)))
        self.assertGreater(len(recs), 0)
        for t, r in recs.items():
            self.assertGreater(r['solve_s'], 0.0, t)
            self.assertGreater(r['iters'], 0, t)
        for run in b['meta']['runs']:
            self.assertTrue(run['cache_root'].startswith('outputs/anyto/cache'), run['cache_root'])
            self.assertIn(str(run['anyto_jit']), ('0', '1'))

    def test_regression_cuda_stream_sync_and_bptt_clip_order(self):
        """Lock in Bug #1 (CUDA stream race in TrackingEnv.step) and Bug #2 (BPTT norm-before-value clip order)."""
        import inspect
        from anytask.mimic import sim as sim_mod, track as track_mod

        step_src = inspect.getsource(sim_mod.TrackingEnv.step)
        self.assertIn('self.stream.wait_stream(', step_src)
        self.assertIn('action.record_stream(self.stream)', step_src)
        self.assertLess(step_src.index('self.stream.wait_stream('), step_src.index('with torch.cuda.stream(self.stream):'))

        train_src = inspect.getsource(track_mod.train_mimic_task)
        i_norm = train_src.index('clip_grad_norm_(pi.parameters()')
        i_val = train_src.index('clip_grad_value_(pi.parameters()')
        self.assertLess(i_norm, i_val, 'clip_grad_norm_ must run before clip_grad_value_ to avoid SignSGD collapse')

    def test_regression_grip_noslip_release_and_vault_pure_contact(self):
        """Lock in GRIP_DIST_M=0.055 continuous Bar-2 grip, kinematic no-slip release, and wall_high-only vault ledge grip."""
        from anytask.mimic.reference import GRIP_DIST_M, GRIP_MAX_SLIP_V, build_reference
        from anytask.registry import TASKS

        self.assertGreaterEqual(GRIP_DIST_M, 0.05)
        self.assertGreater(GRIP_MAX_SLIP_V, 0.0)
        self.assertLessEqual(GRIP_MAX_SLIP_V, 1.0)

        # Vault low/med walls must be pure unilateral contact; only 1.36 m wall_high (_edge_hook_cone) uses ledge latch
        vcfg = TASKS['vault'].sim_cfg
        self.assertEqual(vcfg.get('grip_geoms'), ('wall_high',))
        if (self.ROOT / 'outputs/anytask/tasks/parkour/vault/vault_arena.xml').is_file():
            r_v = build_reference('vault', cache=False)
            self.assertIn(len(r_v.grips), (1, 2))
            for g in r_v.grips:
                self.assertFalse(bool(np.any(g['active'][:280])), 'vault low/med walls must have zero grips')
                self.assertTrue(bool(np.any(g['active'][285:355])), 'vault high_wall _edge_hook_cone grip missing')

        def _runs(mask):
            on = np.where(mask)[0]
            if not len(on):
                return []
            out, s = [], int(on[0])
            for k in range(1, len(on)):
                if int(on[k]) != int(on[k - 1]) + 1:
                    out.append((s, int(on[k - 1])))
                    s = int(on[k])
            out.append((s, int(on[-1])))
            return out

        # Trapeze: flyer must release fly_bar cleanly before mid-air flight and catch catcher cleanly
        if (self.ROOT / 'outputs/anytask/tasks/multibody/trapeze/trapeze_arena.xml').is_file():
            r_tr = build_reference('trapeze', cache=True)
            for g in r_tr.grips[:2]:
                runs = _runs(g['active'])
                self.assertEqual(len(runs), 2, g['name'])
                self.assertLessEqual(runs[0][1], 65, f'{g["name"]} held past fly_bar release: {runs}')
                self.assertGreaterEqual(runs[1][0] - runs[0][1], 25, f'{g["name"]} missing airborne flight gap: {runs}')
                self.assertGreaterEqual(runs[1][0], 83, f'{g["name"]} latched catcher too early: {runs}')
                self.assertLessEqual(runs[1][1], 145, f'{g["name"]} held past catcher release: {runs}')

        # Twinbar: bilateral 2-run symmetry (no mid-swing Bar-2 dropout on LH) and clean Bar-1 release
        if (self.ROOT / 'outputs/anytask/tasks/apparatus/twinbar/twinbar_arena.xml').is_file():
            r_tb = build_reference('twinbar', cache=True)
            self.assertEqual(len(r_tb.grips), 2)
            for g in r_tb.grips:
                runs = _runs(g['active'])
                self.assertEqual(len(runs), 2, f'twinbar {g["name"]} fragmented: {runs}')
                self.assertLessEqual(runs[0][1], 80)
                self.assertGreaterEqual(runs[1][0] - runs[0][1], 10)
                self.assertGreaterEqual(runs[1][1] - runs[1][0], 18)

        # Hookladder: hand grips cover hook_ladder and window sill ledges, plus hook-on-sill prop latches
        hcfg = TASKS['hookladder'].sim_cfg
        self.assertEqual(hcfg.get('grip_bodies'), ('hook_ladder',))
        self.assertEqual(hcfg.get('grip_geoms'), ('sill_ledge_',))
        if (self.ROOT / 'outputs/anytask/tasks/multibody/hookladder/hookladder_arena.xml').is_file():
            r_hl = build_reference('hookladder', cache=False)
            self.assertEqual(len(r_hl.grips), 5)
            self.assertTrue(all(int(g['active'].sum()) > 500 for g in r_hl.grips))

    def test_regression_delay_full_command_pmsm_and_self_col_enabled(self):
        """Verify full-command delay ring buffer, aligned solver defaults, PMSM clipping, and self-collision excludes."""
        import inspect
        from anytask.mimic import sim as sim_mod

        sig = inspect.signature(sim_mod.TrackingEnv.__init__)
        self.assertEqual(sig.parameters['solver_iters'].default, 10)
        self.assertEqual(sig.parameters['ls_iters'].default, 20)
        self.assertEqual(sig.parameters['max_delay_ms'].default, 20.0)
        self.assertTrue(sig.parameters['pmsm_clip'].default)
        step_src = inspect.getsource(sim_mod.TrackingEnv.step)
        self.assertIn('u_cmd = u_base + self.act_scale * a', step_src)
        self.assertIn('self._act_ring.copy_(torch.cat((u_cmd.unsqueeze(1)', step_src)
        self.assertIn('self.pmsm_clip', step_src)


if __name__ == '__main__':
    unittest.main()
