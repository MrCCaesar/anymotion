"""Phase 5 support mapping and work-conjugacy tests."""

import unittest

import casadi as ca
import mujoco as mj
import numpy as np

from anyterrain import (
    ROBOTS,
    MotionStyle,
    Stairs,
    TerrainTask,
    compile_terrain,
    contact_kinematics,
    load_robot,
    profile,
    support_loads,
)
from anyterrain.solver import seed, support_rows
from anyterrain.verify import motion_bounds
from anyto import G


class TestProfiles(unittest.TestCase):
    def test_support_order_and_bounds(self):
        r = load_robot('l2')
        model = profile(r)
        self.assertEqual([s.name for s in model.supports], ['FBL', 'FAR', 'RBL', 'RAR'])
        self.assertEqual(model.leg_indices[:, 0].tolist(), [3, 0, 9, 6])
        self.assertEqual(profile(load_robot('l2w')).wheel_indices, (7, 3, 15, 11))
        b = seed(r, 5, TerrainTask('l2', Stairs()))[0]['bodies']['robot']
        b['A'][:] = b['V'][:] = 0
        b['Am'] = b['A'][:, :-1]
        b['V'][6] = 1
        _, acc = motion_bounds(r, b, 0.1)
        np.testing.assert_array_equal(acc[:, 0] > 0, [False, True, False, False])

    def test_thresholds(self):
        for name in ROBOTS:
            r = load_robot(name)
            task = TerrainTask(name, Stairs())
            expected = 5 if name in ('as2', 'as2w', 'g1') else 0.015 * r.mass * G
            self.assertAlmostEqual(task.style.min_normal_force_n, expected)
        for style, expected in [
            (MotionStyle(min_normal_force_n=5), 5),
            (MotionStyle(min_normal_force_bw=0.02), 0.02 * load_robot('l2').mass * G),
        ]:
            self.assertAlmostEqual(TerrainTask('l2', Stairs(), style).style.min_normal_force_n, expected)
        self.assertEqual(MotionStyle(min_normal_force_bw=0.02).load_threshold(100), 2)
        with self.assertRaises(ValueError):
            MotionStyle(min_normal_force_bw=0.02).load_threshold()
        with self.assertRaises(ValueError):
            MotionStyle(min_normal_force_n=1, min_normal_force_bw=0.02)
        with self.assertRaises(ValueError):
            TerrainTask('l2', Stairs(), MotionStyle(contact_gap_tol_m=0.002))
        with self.assertRaises(ValueError):
            TerrainTask('l2', Stairs(), MotionStyle('hybrid'))

    def test_multi_point_aggregation(self):
        style = TerrainTask('tron2_sf', Stairs()).style
        force = np.array([[[3, 3], [3, 3]]])
        active, off = support_loads(force, np.array([[[0, 0.001], [0.0011, 0]]]), True, style)
        np.testing.assert_array_equal(active, [[True, False]])
        self.assertEqual(off, 3)
        self.assertEqual(profile(load_robot('tron2_sf')).styles['walk'], 1)
        self.assertEqual(profile(load_robot('beni')).styles['hybrid'], 1)
        self.assertEqual(TerrainTask('beni', Stairs(), MotionStyle('hybrid')).style.min_support, 1)
        for k in [1, 2]:
            rows = support_rows(ca.DM([0, 1]), MotionStyle('walk', k, 0.25), 16)
            self.assertEqual(all(np.all(np.asarray(v) >= lo) for v, lo, _ in rows), k == 1)

    def test_contact_power(self):
        rng = np.random.default_rng(14)
        for name in ROBOTS:
            with self.subTest(name=name):
                r = load_robot(name)
                m = profile(r)
                kin = contact_kinematics(r)
                q = r.stance_q(m.stance)
                q[r.iq] += rng.normal(0, 0.04, len(r.iq))
                v, a = rng.normal(size=(2, r.nv))
                n = sum(len(s.frames) for s in m.supports)
                f = rng.normal(size=3 * n)
                z, speed = kin['kin'](q, v)
                self.assertEqual(z.numel(), n)
                dyn = kin['inv_dyn']
                tau = dyn(q, v, a, 0) - dyn(q, v, a, f)
                self.assertAlmostEqual(float(ca.dot(tau, v)), float(ca.dot(speed, f)), places=9)

    def test_wheel_hubs_and_signed_axes(self):
        for name in ('as2w', 'l2w', 'tron2_wf', 'beni'):
            with self.subTest(name=name):
                r = load_robot(name)
                model = profile(r)
                q = r.stance_q(model.stance)
                q[r.iq] += np.linspace(-0.15, 0.18, len(r.iq))
                m = mj.MjModel.from_xml_path(str(r.mjcf_path))
                d = mj.MjData(m)
                d.qpos[:] = r.q_to_mj(q)
                mj.mj_forward(m, d)
                kin = contact_kinematics(r)
                xy = np.asarray(kin['ee_xy'](q)).reshape(-1, 2)
                z = np.asarray(kin['kin'](q, 0)[0]).ravel()
                axes = np.asarray(kin['axes'](q)).reshape(-1, 3)
                for i, s in enumerate(model.supports):
                    joint = m.joint(s.rolling_joint).id
                    body = m.jnt_bodyid[joint]
                    (gid,) = np.flatnonzero(
                        (m.geom_bodyid == body) & (m.geom_type == mj.mjtGeom.mjGEOM_CYLINDER)
                    )
                    np.testing.assert_allclose(d.geom_xpos[gid], np.r_[xy[i], z[i] + s.radius], atol=1e-7)
                    np.testing.assert_allclose(axes[i], d.xaxis[joint], atol=1e-7)
                    np.testing.assert_allclose(m.geom_size[gid, :2], [s.radius, s.half_width])
                    self.assertEqual(s.axis[1], -1 if name == 'beni' else 1)

    def test_stairs_have_no_schedule(self):
        for robot in ('l2', 'l2w'):
            self.check_stair_styles(robot)

    def check_stair_styles(self, robot):
        for preset, k in profile(load_robot(robot)).styles.items():
            task = TerrainTask(robot, Stairs(), MotionStyle(preset))
            self.assertEqual(task.style.min_support, k)
            problem = compile_terrain(task, n=4)
            self.assertEqual(len(problem.phases), 1)
            self.assertEqual(problem.phases[0]['contacts']['feet']['F'].shape, (12, 5))

    def test_l2w_support_and_wheel_order(self):
        r = load_robot('l2w')
        model = profile(r)
        self.assertEqual(model.styles, {'free': 0, 'hybrid': 2, 'crawl': 3})
        self.assertEqual(
            [r.names[i] for i in model.wheel_indices],
            ['FBL_FOOT_JOINT', 'FAR_FOOT_JOINT', 'RBL_FOOT_JOINT', 'RAR_FOOT_JOINT'],
        )
        task = TerrainTask('l2w', Stairs(), MotionStyle('hybrid'))
        self.assertAlmostEqual(task.style.min_normal_force_n, 4.188874151592)
        q = r.stance_q('Q')
        v = np.zeros(r.nv)
        v[0] = 0.3
        ids = list(model.wheel_indices)
        v[r.iv[ids]] = v[0] / 0.0799
        k = contact_kinematics(r)
        np.testing.assert_allclose(k['kin'](q, v)[1], 0, atol=1e-9)
        v[r.iv[r.names.index('FAR_FOOT_JOINT')]] = 0
        slip = np.asarray(k['kin'](q, v)[1]).reshape(-1, 3)
        np.testing.assert_allclose(slip[:, 0], [0, 0.3, 0, 0], atol=1e-9)
        with self.assertRaises(ValueError):
            TerrainTask('l2w', Stairs(), MotionStyle('walk'))

    def test_free_wheel_residual_initialization(self):
        from anyterrain.solver import endpoints, interior_residuals

        r = load_robot('l2w')
        task = TerrainTask('l2w', Stairs(), MotionStyle('free'))
        q = endpoints(r, task.terrain)[0]
        phase = seed(r, 4, task)[0]
        body = phase['bodies']['robot']
        body['Q'][:] = q[:, None]
        body['V'][:] = body['A'][:] = 0
        body['Am'] = body['A'][:, :-1]
        f = phase['contacts']['feet']
        f['Fm'] = f['F'][:, :-1].copy()
        residual = interior_residuals(r, phase, q[2])
        np.testing.assert_allclose(residual[:3], 0, atol=1e-10)
        f['F'][:] = f['Fm'][:] = 0
        residual = interior_residuals(r, phase, q[2])
        np.testing.assert_allclose(residual[2], 1, atol=1e-10)
