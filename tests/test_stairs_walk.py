"""AS2 support across continuous intervals and comparison metrics."""

import unittest

import numpy as np

from anytask.tasks.parkour import stairs_implicit as base
from anytask.tasks.parkour import stairs_walk as walk
from anytask.tasks.parkour.stairs_walk_check import coverage
from anytask.tasks.parkour.stairs_walk_viz import strides
from anyto.unified import pack_initial_guess, unpack_motion


class TestWalk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = base.robot('as2')

    def test_unlabeled_seed(self):
        r = self.r
        g = walk.seed(r, 8)
        np.testing.assert_allclose(g[0]['contacts']['feet']['F'][2::3], r.mass * base.G / 4)
        self.assertGreater(walk.MIN_LOAD * (1 - walk.SHARE) * r.mass * base.G / 3, 5)
        c = walk.build(r, 8, 0.00002, 80, True)
        self.assertEqual(len(c.phases), 1)
        f = c.phases[0]['contacts']['feet']
        self.assertEqual(f['F'].shape, (12, 9))
        self.assertEqual(f['Fm'].shape, (12, 8))
        x = pack_initial_guess(c, g)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(unpack_motion(c, x)[0]['bodies']['robot']['Q'].shape, (19, 9))

    def test_support_interior(self):
        r = self.r
        phase = walk.seed(r, 1)[0]
        b = phase['bodies']['robot']
        b['Q'][:] = base.endpoints(r)[0][:, None]
        b['V'][:] = b['A'][:] = 0
        b['Am'] = np.zeros((18, 1))
        f = phase['contacts']['feet']
        f['Fm'] = f['F'][:, :1].copy()
        self.assertEqual(coverage(r, phase)['min_support'], 4)
        # All four loads at knots, only one inside the interval.
        f['Fm'][5::3] = 0
        self.assertEqual(coverage(r, phase)['min_support'], 1)
        f['Fm'] = f['F'][:, :1].copy()
        b['Q'][2] += 0.002
        self.assertEqual(coverage(r, phase)['min_support'], 0)

    def test_swing_distance(self):
        xy = np.zeros((5, 4, 2))
        xy[3:, 1] = [0.3, 0.4]
        mask = np.ones((5, 4), bool)
        mask[1:3, 1] = False
        self.assertEqual(strides(xy, mask), [0.5])
