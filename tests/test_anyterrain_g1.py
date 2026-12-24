"""Regression tests for G1 contact geometry, dynamics and problem definitions."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from anyterrain import MotionStyle, TerrainTask, compile_terrain, g1_task, load_robot
from anyterrain.biped import robot_fn
from anyterrain.g1 import flight_checks, stair_forces, support_loads, validate
from anyto import G


class TestG1(unittest.TestCase):
    def test_pole_seed_without_experiment_outputs(self):
        from anyterrain.g1_jump import load_seed

        seed = load_seed()
        self.assertTrue(np.isfinite(seed).all())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'seed.npz'
            np.savez(path, x=seed + 1)
            np.testing.assert_array_equal(load_seed(path), seed + 1)
        task = g1_task('poles')
        task = replace(task, solver=replace(task.solver, warm_start=None))
        _, _, mesh, _ = compile_terrain(task)
        self.assertEqual(mesh.nlp.nx, seed.size)

    def test_matrix(self):
        tasks = [g1_task('poles', ordered=True), g1_task('poles')]
        for kind in ('stairs', 'rough', 'ramp'):
            for style in ('free', 'walk', 'stable'):
                task = g1_task(kind, style)
                self.assertEqual(task.style.min_support, int(style != 'free'))
                tasks.append(task)
        self.assertEqual(len(tasks), 11)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'config.json'
            for task in tasks:
                validate(task)
                path.write_text(json.dumps(task.config()))
                self.assertEqual(TerrainTask.read(path), task)

    def test_poles_only_allow_free(self):
        for ordered in (True, False):
            task = g1_task('poles', ordered=ordered)
            for preset in ('walk', 'stable'):
                with self.assertRaises(ValueError):
                    g1_task('poles', preset, ordered=ordered)
                with self.assertRaises(ValueError):
                    replace(task, style=MotionStyle(preset, 1))
        with self.assertRaises(ValueError):
            validate(replace(g1_task('ramp'), style=MotionStyle('walk', 2)))

    def test_finite_caps(self):
        terrain = g1_task('poles').terrain
        for i, point in enumerate([(0, 0, 1.1), (1.1, 0.22, 1.45), (2.25, -0.2, 1.8), (3.45, 0, 2.1)]):
            caps = terrain.query(point)
            self.assertEqual(len(caps), 4)
            self.assertAlmostEqual(float(caps[i].gap), 0)
            self.assertAlmostEqual(float(caps[i].boundary_margin), 0.16)
        self.assertTrue(all(float(c.boundary_margin) < 0 for c in terrain.query((0.17, 0, 1.1))))

    def test_independent_loads(self):
        _, _, u, _, f, w, _ = compile_terrain(g1_task('ramp', 'walk'), n=12)
        self.assertEqual(u.shape, (20, 15))
        self.assertEqual(f.shape, (24, 13))
        self.assertEqual(w.shape, (2, 13))
        self.assertEqual(np.unique(f).size, f.size)

    def test_false_support(self):
        load = np.array([[[3, 3, 4], [0, 0, 180]]])
        gap = np.array([[[0.0002, 0.0005, 0], [0.0001, 0.0004, 0.0013]]])
        active, off = support_loads(load, gap, True, MotionStyle())
        np.testing.assert_array_equal(active, [[True, False]])
        self.assertEqual(off, 180)
        active, off = support_loads(load, gap, np.zeros_like(load, dtype=bool), MotionStyle())
        self.assertFalse(active.any())
        self.assertEqual(off, 190)

    def test_reactions(self):
        r = load_robot('g1')
        fn = robot_fn(r)
        x = np.zeros(20)
        x[2] = 0.76
        v = np.linspace(-0.2, 0.2, len(x))
        eps = 1e-6
        y = fn(x, v, 0, 0)
        df = (fn(x + eps * v, 0, 0, 0)[5] - fn(x - eps * v, 0, 0, 0)[5]) / (2 * eps)
        np.testing.assert_allclose(df, y[6], atol=1.0e-8)
        f = np.zeros(24)
        f[2::3] = r.mass * G / 8
        tau = np.array(fn(x, 0, 0, f)[3])
        np.testing.assert_allclose(tau[:3], 0, atol=1e-9)
        self.assertEqual(tau.shape, (35, 1))

    def test_interpolation_preserves_zero_pressure_and_limits(self):
        f = np.zeros((24, 3))
        f[[2, 5], 1:] = 0.5
        delta = np.array([[0, 0, 1], [0, 0, 0.1], [2, 0, 1]])
        p = stair_forces(f, delta, 0.6, 1.4)
        np.testing.assert_allclose(p[:, 0], 0)
        np.testing.assert_allclose(p[6:], 0)
        np.testing.assert_allclose(p[2::3].sum(axis=0), [0, 1.1, 1.4])
        self.assertTrue(np.all(np.hypot(p[0::3], p[1::3]) <= 0.6 * p[2::3] + 1e-10))

    def test_ballistics(self):
        r = load_robot('g1')
        t = np.linspace(0, 0.15, 20)
        q = np.tile(r.stance_q('stand'), (len(t), 1))
        v = np.zeros((len(t), r.nv))
        q[:, 2] -= 0.5 * G * t * t
        v[:, 2] = -G * t
        for bias in [0.0, 0.01]:
            q[-1, 2] += bias
            _, events = flight_checks(r, q, v, t, np.zeros((len(t), 2)), np.zeros(len(t)))
            self.assertEqual(len(events), 1)
            self.assertAlmostEqual(events[0]['peak_com_error_mm'], 1000 * bias)
