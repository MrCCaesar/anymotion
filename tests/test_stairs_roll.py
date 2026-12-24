"""Regression tests for AS2W rolling, full-body contact decisions and continuous coverage."""

import unittest

import casadi as ca
import numpy as np

from anytask.tasks.parkour import stairs_implicit as base
from anytask.tasks.parkour import stairs_walk as walk
from anytask.tasks.parkour.stairs_roll_check import wheels
from anytask.tasks.parkour.stairs_walk_check import coverage
from anyto.unified import pack_initial_guess


class TestStairRoll(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = base.robot('as2w')

    def stationary(self):
        r = self.r
        p = walk.seed(r, 1)[0]
        b = p['bodies']['robot']
        b['Q'][:] = base.endpoints(r)[0][:, None]
        b['V'][:] = b['A'][:] = 0
        b['Am'] = np.zeros((r.nv, 1))
        f = p['contacts']['feet']
        f['Fm'] = f['F'][:, 0:1].copy()
        return p

    def test_support_and_gap(self):
        p = self.stationary()
        check = coverage(self.r, p)
        self.assertEqual(check['min_support'], 4)
        self.assertGreater(check['foot_clearance_lower_mm'], 0)
        p['contacts']['feet']['Fm'][5::3] = 0
        self.assertEqual(coverage(self.r, p)['min_support'], 1)
        p = self.stationary()
        p['bodies']['robot']['Q'][2] += 0.002
        self.assertEqual(coverage(self.r, p)['min_support'], 0)

    def test_real_rolling_only(self):
        r = self.r
        p = self.stationary()
        tr = base.dense(r, p, 0.02)
        # 5 cm pure roll on the flat ground before the first riser.
        v = 0.05 / p['T']
        tr['Q'][:, 0] += tr['t'] * v
        tr['V'][:, 0] = v
        tr['V'][:, r.iv[3::4]] = v / r.ee[0].radius
        tr['Q'][:, r.iq[3::4]] = tr['t'][:, None] * v / r.ee[0].radius
        w = wheels(r, tr)
        self.assertAlmostEqual(w['ratio'], 1)
        np.testing.assert_allclose(w['roll'][-1], 0.05, atol=1e-10)
        tr['F'][:, 2] = 0
        self.assertAlmostEqual(wheels(r, tr)['ratio'], 0.75)
        tr['V'][:, 1] = 0.1
        self.assertEqual(wheels(r, tr)['ratio'], 0)
        tr['V'][:, 1] = 0
        tr['Q'][:, 2] += 0.003
        self.assertEqual(wheels(r, tr)['ratio'], 0)
        tr['Q'][:, 2] -= 0.003
        tr['V'][:, r.iv[3::4]] = 0
        self.assertAlmostEqual(wheels(r, tr)['ratio'], 0)

    def test_full_body_and_derivatives(self):
        r = self.r
        g = walk.seed(r, 6)
        c = walk.build(r, 6, 1.1e-5, 180, False)
        walk.stabilize(c, g, 1.1e-5)
        x = pack_initial_guess(c, g)
        self.assertEqual(len(c.phases), 1)
        self.assertEqual(c.phases[0]['contacts']['feet']['F'].shape, (12, 7))
        self.assertEqual(c.phases[0]['bodies']['robot']['Q'].shape, (23, 7))
        np.testing.assert_allclose(g[0]['contacts']['feet']['F'][2::3], r.mass * base.G / 4)
        # Directional derivatives on rolling, load and proximal terms. Avoid
        # exactly touching a hinge when comparing to central differences.
        rng = np.random.default_rng(158)
        for fun, idx, _, _, _, params in c.nlp.blocks[-10:]:
            z = x[idx[:, 2]] + rng.normal(size=len(idx)) * 0.003
            delta = rng.normal(size=len(z))
            extra = [] if params is None else [params[:, 2]]
            symbolic = ca.SX.sym('x', len(z))
            deriv = ca.Function('d', [symbolic], [ca.jtimes(fun(symbolic, *extra), symbolic, ca.DM(delta))])
            h = 1e-6
            numerical = (fun(z + h * delta, *extra) - fun(z - h * delta, *extra)) / (2 * h)
            np.testing.assert_allclose(deriv(z), numerical, rtol=1e-6, atol=1e-7)
