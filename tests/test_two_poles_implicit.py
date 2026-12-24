"""Single mesh structure, complementarity and saved-solution regression checks."""

import json
import unittest

import numpy as np

from anytask.tasks.parkour.two_poles_implicit import (
    OUT,
    PolesArena,
    PolesRobot,
    build,
    initial_guess,
    timeline,
)


class TestImplicitPoles(unittest.TestCase):
    def test_all_candidates_present(self):
        r = PolesRobot()
        arena = PolesArena(poles=PolesArena().poles[:2])
        n = 6
        c, loads = build(r, arena, n, 1e-3)
        self.assertEqual(len(c.phases), 1)
        self.assertEqual(loads.shape, (4, 2 * n + 1))
        self.assertEqual(np.unique(loads).size, loads.size)
        np.testing.assert_array_equal(np.concatenate(c.nlp.lbx)[loads], 0)
        self.assertTrue(np.all(np.concatenate(c.nlp.ubx)[loads] > 0))
        guess = initial_guess(r, arena, n)[0]
        for side in ('left', 'right'):
            self.assertTrue(np.all(guess['contacts'][side]['F'][2::3] > 0))
            self.assertIsNone(c.phases[0]['contacts'][side]['P_imp'])

    def test_threshold_does_not_impose_an_order(self):
        force = np.array([[0.0, 8.0], [0.0, 7.0], [7.0, 2.0], [0.0, 0.0]])
        nearest = np.array([[0, 1], [0, 1], [0, 1], [1, 1]])
        events = timeline(np.arange(4), force, nearest, 5.0)
        self.assertEqual([e['caps'] for e in events], [[-1, 1], [0, -1], [-1, -1]])
        self.assertEqual(events[1]['start_s'], 1.5)

    @unittest.skipUnless((OUT / 'report.json').exists(), 'Run the implicit solver first')
    def test_implicit_jump(self):
        report = json.loads((OUT / 'report.json').read_text())
        for step in report['solver']:
            self.assertTrue(step['ok'])
        eps = report['solver'][-1]['eps_m']
        with np.load(OUT / 'collocation.npz') as z:
            self.assertLessEqual(z['complementarity_m'].max(), eps + 1e-7)
            self.assertLessEqual(z['weighted_speed_mps'].max(), 16 * eps + 1e-7)
            self.assertTrue(np.all(z['load_bw'] >= -1e-8))
            np.testing.assert_allclose(
                z['load_bw'].sum(axis=2) * report['audit_250hz']['weight_N'],
                z['F_foot'][:, 2::3].reshape(-1, 2, 3).sum(axis=2),
                atol=1e-4,
            )
        with np.load(OUT / 'trajectory_250hz.npz') as z:
            np.testing.assert_allclose(z['V'][[0, -1]], 0, atol=1e-6)
            np.testing.assert_allclose(z['A'][-1], 0, atol=1e-6)
            np.testing.assert_allclose(z['fz_N'][-1].sum(), z['weight_N'], atol=1e-4)
            flight = np.all(z['fz_N'] < report['threshold_N'], axis=1)
            self.assertTrue(np.any(flight & (z['gap_m'] > 0).all(axis=1)))
            for i, xy in [(0, [0, 0]), (-1, [1.1, 0.22])]:
                self.assertLess(np.linalg.norm(z['sole_points'][i, :, :, :2] - xy, axis=2).max(), 0.16)
            for key in ('tau_ratio', 'vel_ratio', 'pmsm_ratio'):
                self.assertLessEqual(z[key].max(), 1.0)
        for key in ('joint_violation_rad', 'max_cone_viol_mg'):
            self.assertLessEqual(report['audit_250hz'][key], 1e-6)
        audit = report['audit_250hz']
        self.assertGreater(audit['min_cap_margin_mm'], 0)
        self.assertGreater(audit['min_self_clear_mm'], 0)
        for key in ('max_mujoco_self_pen_mm', 'max_mujoco_env_pen_mm'):
            self.assertEqual(audit[key], 0)
        self.assertLess(report['flight']['peak_total_normal_N'], report['threshold_N'])
        self.assertEqual(report['timeline'][-1]['caps'], [1, 1])
