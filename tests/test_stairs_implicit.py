"""Small transcription tests. The end-to-end solve is a separate experiment."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from anytask.tasks.parkour.stairs_implicit import (
    DEPTH,
    EDGES,
    PAD,
    RISE,
    STEPS,
    G,
    build,
    clearance,
    endpoints,
    geometry,
    levels,
    robot,
    seed,
    stabilize,
    subdivide,
)
from anytask.tasks.parkour.stairs_viz import penetration, scene
from anyto.unified import pack_initial_guess, unpack_motion


class TestStairAscent(unittest.TestCase):
    def test_stair_geometry(self):
        self.assertEqual(STEPS, 6)
        self.assertAlmostEqual(DEPTH * STEPS, 1.8)
        self.assertAlmostEqual(RISE * STEPS, 0.9)
        for radius in [0.028, 0.0859272]:
            for i, x in enumerate(EDGES):
                top = (i + 1) * RISE
                self.assertAlmostEqual(float(clearance(x + 0.15, top + radius, radius)), 0.0)
                self.assertLess(float(clearance(x - 0.5 * radius, top - 0.05, radius)), 0.0)
                self.assertLess(float(clearance(x, top + radius - 0.002, radius)), 0.0)

    def test_stands(self):
        for name in ('as2', 'as2w'):
            r = robot(name)
            a, b = endpoints(r)
            fn, _ = geometry(r)
            self.assertAlmostEqual(b[2] - a[2], 0.9)
            for q in (a, b):
                np.testing.assert_allclose(np.array(fn(q)[1]), PAD, atol=1e-10)
            self.assertLess(r.ee_positions(a)[0][:, 0].max(), 0.0)
            self.assertGreater(r.ee_positions(b)[0][:, 0].min(), 1.80)
            with tempfile.TemporaryDirectory() as tmp:
                m = scene(r, Path(tmp))
                np.testing.assert_array_equal(penetration(r, m, [a, b]), 0.0)
                q = a.copy()
                q[2] -= 0.005
                self.assertGreater(penetration(r, m, [q])[0, 0], 0.004)

    def test_independent_contacts_and_wrench(self):
        for name in ('as2', 'as2w'):
            r = robot(name)
            eps, nodes, weight, _ = levels(r)[-1]
            c = build(r, 6, eps, nodes, weight, max_time=8 if name == 'as2w' else 6)
            self.assertEqual(len(c.phases), 1)
            f = c.phases[0]['contacts']['feet']
            self.assertEqual(f['F'].shape, (12, 7))
            self.assertEqual(f['Fm'].shape, (12, 6))
            guess = seed(r, 6)
            if name == 'as2w':
                stabilize(c, guess)
            x = pack_initial_guess(c, guess)
            phase = unpack_motion(c, x)[0]
            finer = subdivide(r, phase, 12)[0]
            np.testing.assert_allclose(finer['contacts']['feet']['F'][2::3], r.mass * G / 4)
            inv, _ = c.inv_dyn_fns[0]['robot']
            q = guess[0]['bodies']['robot']['Q'][:, 3]
            v = np.linspace(-0.3, 0.4, r.nv)
            force = np.arange(12.0) + 5
            np.testing.assert_allclose(
                inv(q, v, -v, force), r.symbolic()['inv_dyn'](q, v, -v, force), atol=1e-11
            )

    def test_rolling_patch(self):
        r = robot('as2w')
        q = endpoints(r)[0]
        v = np.zeros(r.nv)
        v[0] = 0.5
        kin = r.symbolic()['kin']
        np.testing.assert_allclose(np.array(kin(q, v)[1]).ravel()[::3], 0.5)
        v[r.iv[~np.isfinite(r.qlo)]] = 0.5 / r.ee[0].radius
        np.testing.assert_allclose(kin(q, v)[1], 0.0, atol=1e-12)
        v[1] = 0.3
        np.testing.assert_allclose(np.array(kin(q, v)[1]).ravel()[1::3], 0.3)
