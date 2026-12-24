"""Straight crossing geometry, rolling kinematics and continuous support checks."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from anyterrain import (
    MotionStyle,
    StepStone,
    TerrainTask,
    compile_terrain,
    course,
    crossing_task,
    load_robot,
)
from anyterrain import (
    profile as robot_profile,
)
from anyterrain.crossing_check import coverage, interpolate
from anyterrain.solver import read_mesh, save_mesh
from anyterrain.traverse import model, profile, spline, start
from anyto import G


class CrossingTest(unittest.TestCase):
    def test_course(self):
        terrain = course('step_stone')
        self.assertIsInstance(terrain, StepStone)
        self.assertAlmostEqual(terrain.length, 4.05)
        self.assertEqual(len(terrain.heights), 7)
        self.assertTrue(all(float(p.boundary_margin) < 0 for p in terrain.query([0.525, 0, 0])))
        self.assertAlmostEqual(course('ramp').rise, 3 * np.tan(np.deg2rad(25)))
        self.assertAlmostEqual(abs(course('rough').grid[2]).max(), 0.1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'task.json'
            task = crossing_task('as2w', 'step_stone', MotionStyle('crawl'))
            path.write_text(json.dumps(task.config()))
            self.assertEqual(TerrainTask.read(path), task)

    def test_extended_courses(self):
        for robot in ('l2', 'l2w', 'tron2_sf', 'tron2_wf', 'beni'):
            r = load_robot(robot)
            for terrain in ('ramp', 'rough', 'step_stone'):
                for style, minimum in robot_profile(r).styles.items():
                    task = crossing_task(robot, terrain, MotionStyle(style))
                    self.assertEqual(task.style.min_support, minimum)
                    self.assertAlmostEqual(task.style.min_normal_force_n, 0.015 * r.mass * G)
                    self.assertEqual(task.course_id, terrain)
                scaled = crossing_task('beni', terrain, scale=0.3)
                self.assertEqual(scaled.course_id, terrain + '_03')
                self.assertAlmostEqual(scaled.terrain.length, course(terrain).length * 0.3)
        np.testing.assert_allclose(course('rough', 0.3).grid[2], course('rough').grid[2] * 0.3, atol=1e-12)
        with self.assertRaises(ValueError):
            crossing_task('l2', 'ramp', scale=0.3)

    def test_mapped_crossing_ik(self):
        for robot in ('l2', 'l2w'):
            task = TerrainTask(robot, course('ramp'))
            r = load_robot(robot)
            U = start(task, 10)
            q, _, _, _, _, hubs, _, patch, _ = model(r, task.terrain)(U[:, 5], U[:, 6] - U[:, 5], 0, 0)
            np.testing.assert_allclose(
                np.array(r.symbolic()['ee_xy'](q)).reshape(4, 2),
                np.array(hubs).reshape(4, 3)[:, :2],
                atol=1e-10,
            )
            if robot == 'l2w':
                np.testing.assert_allclose(patch, 0, atol=1e-9)

    def test_pair_ignores_force_over_void(self):
        from anyterrain.pair_check import intervals

        r = load_robot('beni')
        q = r.stance_q('stand')
        u = np.r_[0.54, 0, q[2] + 0.0004, 0, 0, 0, q[7:]]
        mesh = {'U': np.tile(u[:, None], (1, 7)), 'F': np.zeros((6, 5)), 'T': 2.0}
        mesh['F'][2::3] = 0.5
        task = TerrainTask('beni', StepStone(), MotionStyle('stable'))
        self.assertEqual(intervals(task, r, mesh, 8)['min_support'], 0)
        mesh['U'][0] = 0.24
        self.assertEqual(intervals(task, r, mesh, 8)['min_support'], 2)

    def test_slope_rolling_virtual_work(self):
        from anyterrain.pair import model as pair_model

        for robot in ['beni', 'tron2_wf']:
            r = load_robot(robot)
            fn = pair_model(r, course('ramp'))
            u = np.r_[0.5, 0, 0.6, 0, 0, 0, r.stance_q('stand')[7:]]
            v = np.linspace(-0.1, 0.2, r.nv)
            f = np.arange(6.0)
            _, V, _, tau, _, _, speed, _ = fn(u, v, 0, f)
            self.assertAlmostEqual(float((fn(u, v, 0, 0)[3] - tau).T @ V), float(speed.T @ f), places=9)

    def test_free_forces(self):
        for kind in ['ramp', 'rough', 'step_stone']:
            task = TerrainTask('as2w', course(kind), MotionStyle('free'))
            opt, u, f = compile_terrain(task, 8)
            self.assertEqual(f.shape, (12, 9))
            self.assertEqual(u.shape, (12, 11))
            self.assertEqual(opt.nx, u.size + f.size)

    def test_cubic(self):
        rng = np.random.default_rng(2)
        phase = {'U': rng.normal(size=(12, 11)), 'F': rng.normal(size=(12, 9)), 'T': 2.0}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'mesh.npz'
            save_mesh(path, phase)
            u, v, a, f = interpolate(**read_mesh(path), t=np.arange(9) / 4)
        U = phase['U']
        expected = spline(U[:, :-2], U[:, 1:-1], U[:, 2:], 0.25)
        np.testing.assert_allclose((u, v, a), expected, atol=1.0e-12)
        np.testing.assert_allclose(f, phase['F'])

    def test_wheel_rolling(self):
        task = TerrainTask('as2w', course('ramp'))
        r = load_robot(task.robot)
        u = start(task, 10)
        v = (u[:, 6] - u[:, 4]) / 2
        fn = model(r, task.terrain)
        q, _, _, _, normals, hubs, _, patch, _ = fn(u[:, 5], v, np.zeros(12), np.zeros(12))
        np.testing.assert_allclose(patch, 0, atol=1e-10)
        self.assertAlmostEqual(float(normals[0]), -np.sin(np.deg2rad(25)))
        xy = np.asarray(r.symbolic()['ee_xy'](q)).reshape(4, 2)
        np.testing.assert_allclose(xy, np.array(hubs).reshape(4, 3)[:, :2], atol=1e-10)
        for track in profile(r, course('rough'))[:2]:
            arm = np.asarray(track(np.linspace(0.06, 2.94, 1001)[None, :])[1])
            self.assertLessEqual(abs(arm[1]).max(), r.ee[0].half_width)

    def test_gap_force_does_not_count(self):
        task = TerrainTask('as2', StepStone(), MotionStyle('crawl'))
        r = load_robot(task.robot)
        u = np.zeros((12, 11))
        u[4:8] = 0.25
        u[8:] = 0.00032
        f = np.zeros((12, 9))
        f[2::3] = 0.25
        self.assertEqual(coverage(task, r, u, f, 1.0)['min_support'], 4)
        u[4:6] = 0.525
        report = coverage(task, r, u, f, 1.0)
        self.assertEqual(report['min_support'], 2)
        self.assertGreater(report['uncertified_cells'], 0)
        self.assertAlmostEqual(report['max_off_tread_N'], r.mass * G / 4)


if __name__ == '__main__':
    unittest.main()
