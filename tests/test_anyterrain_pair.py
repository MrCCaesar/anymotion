"""Checks on full-body stair collocation and off-knot support accounting."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from anyterrain import Flat, MotionStyle, Stairs, TerrainTask, load_robot, profile
from anyterrain.crossing_check import interpolate
from anyterrain.pair import build, model
from anyterrain.pair_check import intervals
from anyterrain.pair_refine import double
from anyterrain.spec import PAIR


class PairStairs(unittest.TestCase):
    def test_task_roundtrip(self):
        for name in PAIR:
            r = load_robot(name)
            for style, count in profile(r).styles.items():
                t = Stairs(depth=0.09, height=0.045, width=0.6) if name == 'beni' else Stairs()
                task = TerrainTask(name, t, MotionStyle(style))
                self.assertEqual(task.style.min_support, count)
                self.assertAlmostEqual(task.style.min_normal_force_n, 0.015 * r.mass * 9.81)
                with TemporaryDirectory() as path:
                    cfg = Path(path) / 'config.json'
                    cfg.write_text(json.dumps(task.config()))
                    self.assertEqual(task, TerrainTask.read(cfg))
            with self.assertRaisesRegex(ValueError, 'supports stairs'):
                TerrainTask(name, Flat())
            with self.assertRaises(ValueError):
                TerrainTask(name, Stairs(), MotionStyle('crawl'))
            with self.assertRaises(ValueError):
                TerrainTask(name, Stairs(), MotionStyle('stable', 0))

    def test_collocation_has_point_forces_and_no_schedule(self):
        for name in PAIR:
            task = TerrainTask(name, Stairs(), MotionStyle('free'))
            n = 36
            opt, x, ids = build(task, n, 4.0, 5e-6)
            self.assertEqual(ids['F'].shape, (12 if name == 'tron2_sf' else 6, n + 1))
            self.assertTrue(np.isfinite(x).all())
            w = ids['W'][:, 1:-1]
            self.assertTrue((np.concatenate(opt.lbx)[w] == 0).all())
            self.assertTrue((np.concatenate(opt.ubx)[w] > 0).all())

    def test_body_rates_and_virtual_work(self):
        rng = np.random.default_rng(2026)
        for name in PAIR:
            r = load_robot(name)
            fun = model(r)
            u = rng.normal(0, 0.1, r.nv)
            v, a = rng.normal(size=(2, r.nv))
            f = rng.normal(size=fun.size1_in(3))
            q, V, A, tau, _, _, velocity, _ = fun(u, v, a, f)
            h = 1e-6
            plus = fun(u + h * v, v + h * a, a, f)
            minus = fun(u - h * v, v - h * a, a, f)
            np.testing.assert_allclose((plus[1] - minus[1]) / (2 * h), A, atol=1e-8)
            R = Rotation.from_quat(np.array(q).ravel()[3:7])
            R1 = Rotation.from_quat(np.array(plus[0]).ravel()[3:7])
            np.testing.assert_allclose((R.inv() * R1).as_rotvec() / h, np.array(V).ravel()[3:6], atol=4e-6)
            self.assertAlmostEqual(float((fun(u, v, a, 0)[3] - tau).T @ V), float(velocity.T @ f), places=9)

    def test_insert_knots_does_not_change_motion(self):
        rng = np.random.default_rng(4)
        d = {
            'T': 2.0,
            'U': rng.normal(size=(12, 13)),
            'P': rng.normal(size=(4, 13)),
            'W': rng.normal(size=(2, 11)),
            'F': rng.normal(size=(6, 11)),
        }
        grid = np.linspace(0, 2, 101)
        e = double(d)
        for l, h in zip(interpolate(d['U'], d['F'], 2.0, grid), interpolate(e['U'], e['F'], 2.0, grid)):
            np.testing.assert_allclose(l, h, atol=1e-11)

    def test_interval_rejects_lost_contact_between_valid_knots(self):
        task = TerrainTask('beni', Stairs(), MotionStyle('stable'))
        r = load_robot('beni')
        q = r.stance_q('stand')
        u = np.r_[[-0.2, 0, q[2] + 0.0004, 0, 0, 0], q[7:]]
        phase = {'U': np.tile(u[:, None], (1, 7)), 'T': 2.0, 'F': np.zeros((6, 5))}
        phase['F'][2] = 0.5
        self.assertEqual(intervals(task, r, phase, 16)['min_support'], 1)
        phase['F'][2] = [0.02, 0, 0.02, 0, 0.02]
        phase['F'][5] = 0.02 - phase['F'][2]
        self.assertTrue(np.all(phase['F'][2::3].max(axis=0) > 0.015))
        self.assertGreater(intervals(task, r, phase, 16)['uncertified_cells'], 0)
