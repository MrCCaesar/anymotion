"""Small independent geometry, transcription and certification tests."""

import json
import tempfile
import unittest
from pathlib import Path

import casadi as ca
import mujoco as mj
import numpy as np

from anyterrain import (
    ROBOTS,
    Flat,
    MotionStyle,
    Ramp,
    RoughTerrain,
    SolverConfig,
    Stairs,
    SteppingStones,
    TerrainSequence,
    TerrainTask,
    compile_terrain,
    load_robot,
    supports,
)
from anyterrain.solver import endpoints, geometry, seed, support_rows
from anyterrain.verify import coverage
from anyto import G
from anyto.unified import pack_initial_guess


class TerrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_robot('as2')

    def test_profiles(self):
        self.assertEqual(
            set(ROBOTS),
            {p.stem for p in (Path(__file__).resolve().parents[1] / 'anyflip/configs').glob('*.json')},
        )
        for name in ROBOTS:
            robot = load_robot(name)
            feet = supports(robot)
            self.assertEqual(len(feet), 4 if 'Q' in robot.stances else 2)
            self.assertEqual(
                {s.rolling_joint for s in feet if s.rolling_joint}, set(robot.spec['continuous'])
            )
            if name == 'g1':
                self.assertEqual([len(s.frames) for s in feet], [4, 4])
            if name in ('as2', 'l2'):
                self.assertEqual({s.geometry for s in feet}, {'sphere'})

    def test_config_validation(self):
        for values in [{'steps': 0}, {'depth': 0}, {'width': -1}, {'height': float('nan')}]:
            with self.assertRaises(ValueError):
                Stairs(**values)
        with self.assertRaises(ValueError):
            TerrainTask('g1', Stairs(), MotionStyle('crawl'))
        with self.assertRaises(ValueError):
            MotionStyle(min_support=2.5)
        with self.assertRaises(ValueError):
            SolverConfig(intervals=0)
        with self.assertRaises(ValueError):
            SteppingStones(spacing=0.1)

    def test_finite_domains(self):
        t = Stairs()
        for j in range(6):
            p = [j * 0.30 + 0.15, 0.0, (j + 1) * 0.15]
            candidates = [s for s in t.query(p) if s.boundary_margin > 0]
            self.assertEqual(len(candidates), 1)
            self.assertAlmostEqual(float(candidates[0].gap), 0.0)
            self.assertEqual(candidates[0].surface_id, j)
        self.assertTrue(all(s.boundary_margin < 0 for s in t.query([0.15, 1.5, 0.15])))
        stones = SteppingStones(stones=((0.0, 0.0, 0.6, 0.15), (0.8, 0.0, 0.8, 0.15)))
        self.assertTrue(all(s.boundary_margin < 0 for s in stones.query([0.4, 0, 0.8])))
        self.assertEqual(stones.query([0.8, 0, 0.8])[1].gap, 0)

    def test_slope_and_rough_gradients(self):
        for terrain in (Flat(), Ramp(angle_deg=22), RoughTerrain(seed=3)):
            x = ca.SX.sym('x', 3)
            s = terrain.query(x)[0]
            f = ca.Function('check', [x], [s.gap, ca.gradient(s.gap, x), s.normal, s.tangent])
            p = np.array([0.358, 0.081, 0.18])
            _, grad, n, P = f(p)
            eye = np.eye(3) * 1.0e-6
            fd = [float(f(p + e)[0] - f(p - e)[0]) / 2e-6 for e in eye]
            np.testing.assert_allclose(np.array(grad).ravel(), fd, atol=1.0e-7)
            np.testing.assert_allclose(P @ n, 0.0, atol=1e-12)
            np.testing.assert_allclose(float(ca.norm_2(n)), 1.0)
        self.assertAlmostEqual(float(Ramp(length=2.0, angle_deg=30).query([1, 0, 0])[0].gap), -0.5)

    def test_stair_contact_derivative(self):
        fn = geometry(self.r, Stairs())[0]
        q = ca.SX.sym('q', self.r.nq)
        delta = ca.DM.ones(self.r.nq, 1)
        jac = ca.Function('dg', [q], [ca.jtimes(fn(q)[1], q, delta)])
        v = endpoints(self.r, Stairs())[0]
        np.testing.assert_allclose(jac(v), (fn(v + 1e-7)[1] - fn(v - 1e-7)[1]) / 2e-7, atol=1.0e-7)

    def test_sequence_scene_and_roundtrip(self):
        rough = RoughTerrain(seed=6)
        course = TerrainSequence([Flat(), Stairs(), Ramp(), rough, SteppingStones()])
        task = TerrainTask('as2', course)
        self.assertAlmostEqual(float(course.query([1.15, 0, 0.15])[1].gap), 0.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'task.json'
            path.write_text(json.dumps(task.config()))
            restored = TerrainTask.read(path)
            self.assertEqual(restored.terrain.length, course.length)
            np.testing.assert_array_equal(restored.terrain.parts[3].grid[2], rough.grid[2])
            scene = course.build_mjcf(self.r, Path(folder) / 'scene.xml')
            m = mj.MjModel.from_xml_path(str(scene))
            self.assertEqual(m.nhfield, 1)
            self.assertAlmostEqual(m.geom('segment1_5').pos[2] + m.geom('segment1_5').size[2], 0.9)
            h = rough.grid[2]
            np.testing.assert_allclose(m.hfield_data.reshape(h.T.shape).T * np.ptp(h) + h.min(), h, atol=1e-7)

    def test_no_modes_or_footholds(self):
        for style, k in (('free', 0), ('walk', 2), ('crawl', 3)):
            task = TerrainTask('as2', Stairs(), MotionStyle(style))
            self.assertEqual(task.style.min_support, k)
            c = compile_terrain(task, 6, 2.0e-5, 80, True)
            self.assertEqual(len(c.phases), 1)
            feet = c.phases[0]['contacts']['feet']
            self.assertEqual(feet['F'].shape, (12, 7))
            self.assertEqual(feet['Fm'].shape, (12, 6))
            g = seed(self.r, 6, task)
            np.testing.assert_allclose(g[0]['contacts']['feet']['F'][2::3], self.r.mass * G / 4)
            self.assertTrue(np.isfinite(pack_initial_guess(c, g)).all())

    def test_wheel_wrench_and_rolling(self):
        from anyterrain.wheel import kinematics

        r = load_robot('as2w')
        k = kinematics(r)
        q = endpoints(r, Stairs())[0]
        v = np.zeros(r.nv)
        v[0] = 0.30
        v[r.iv[3::4]] = v[0] / r.ee[0].radius
        np.testing.assert_allclose(k['kin'](q, v)[1], 0, atol=1e-9)
        self.assertAlmostEqual(r.ee[0].radius, 0.0859272)
        self.assertAlmostEqual(r.ee[0].half_width, 0.0259075)
        np.testing.assert_allclose(
            np.asarray(k['ee_xy'](q)).ravel()[1::2], [0.2200143, -0.2200143] * 2, atol=1e-6
        )
        # Force power at the rolling patch equals generalized contact power
        # for arbitrary angular rates and a cambered wheel.
        q[r.iq[0]] += 0.15
        f = np.arange(12, dtype=float) + 1
        v = np.linspace(-1, 1, r.nv)
        applied = k['inv_dyn'](q, v, 0, 0) - k['inv_dyn'](q, v, 0, f)
        self.assertAlmostEqual(float(ca.dot(applied, v)), float(ca.dot(f, k['kin'](q, v)[1])), places=10)
        self.assertGreater(abs(float(k['offsets'](q)[1])), 0.005)

    def test_rolling_excludes_slip_and_unloaded_spin(self):
        from anyterrain.wheel import rolling_distance

        t = np.arange(5)
        x = np.tile(t[:, None], (1, 4)).astype(float)
        patch = np.zeros((5, 4, 3))
        patch[:, 0, 0] = 0.06
        patch[:, 1, 0] = 0.04
        active = np.ones_like(x, dtype=bool)
        active[1:3, 2] = False
        dist, ratio = rolling_distance(t, x, np.ones_like(x), patch, active)
        np.testing.assert_allclose(dist[-1], [0.0, 3.84, 1.0, 4.0])
        self.assertAlmostEqual(ratio, 8.84 / 16)

    def test_rim_ground_and_riser_normals(self):
        from anyterrain.wheel import rim_clearance

        xz = ca.SX.sym('xz', 2)
        radius = 0.0859272
        gap = rim_clearance(Stairs(), xz[0], xz[1], 0, radius)
        f = ca.Function('corners', [xz], [gap, ca.jacobian(gap, xz)])
        # A level wheel can touch the floor and the riser simultaneously.
        value, jac = f([-radius, radius])
        np.testing.assert_allclose(np.asarray(value)[:2], 0, atol=1e-10)
        np.testing.assert_allclose(np.asarray(jac)[:2], [[0, 1], [-1, 0]], atol=1e-9)
        self.assertLess(float(f([-radius + 0.001, radius])[0][1]), 0)
        self.assertLess(float(f([-radius, radius - 0.001])[0][0]), 0)

    def test_wheel_styles(self):
        r = load_robot('as2w')
        for name, lower, cap in [('free', 0, 12), ('hybrid', 2, 15), ('crawl', 3, 25)]:
            task = TerrainTask('as2w', Stairs(), MotionStyle(name))
            self.assertEqual(task.duration[1], cap)
            self.assertEqual(task.style.min_support, lower)
            c = compile_terrain(task, 6, 1.1e-5, 180, name == 'free')
            self.assertEqual(len(c.phases), 1)
            self.assertEqual(c.phases[0]['contacts']['feet']['F'].shape, (12, 7))
            self.assertTrue(np.isfinite(pack_initial_guess(c, seed(r, 6, task))).all())

    def test_all_subsets(self):
        for k in range(5):
            for mask in range(16):
                force = ca.DM([(mask >> i & 1) * 0.25 for i in range(4)])
                rows = support_rows(force, MotionStyle(min_support=k), self.r.mass * G)
                ok = all(
                    (np.asarray(value) >= lo).all() and (np.asarray(value) <= hi).all()
                    for value, lo, hi in rows
                )
                self.assertEqual(ok, mask.bit_count() >= k)

    def test_continuous_support(self):
        for robot in ('as2', 'as2w', 'l2w'):
            self.check_coverage(load_robot(robot))

    def check_coverage(self, r):
        task = TerrainTask(r.name, Stairs(), MotionStyle('crawl'))
        p = seed(r, 1, task)[0]
        b = p['bodies']['robot']
        b['Q'][:] = endpoints(r, task.terrain)[0][:, None]
        b['V'][:] = b['A'][:] = 0.0
        b['Am'] = np.zeros((r.nv, 1))
        feet = p['contacts']['feet']
        feet['Fm'] = feet['F'][:, :1].copy()
        self.assertEqual(coverage(task, r, p)['min_support'], 4)
        feet['Fm'][8::3] = 0.0
        self.assertGreater(coverage(task, r, p)['uncertified_cells'], 0)
        feet['Fm'][:] = feet['F'][:, :1]
        b['Q'][2] += 0.002
        self.assertEqual(coverage(task, r, p)['min_support'], 0)
