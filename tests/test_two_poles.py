"""Regression tests for the standalone G1 two-pole experiment."""
import json
import unittest

import numpy as np

from anytask.tasks.parkour.two_poles import OUT, contact_runs


class TestTwoPoles(unittest.TestCase):
    def test_independent_contact_runs(self):
        loads = np.zeros((6, 2, 2, 3))
        loads[:2, 0, 0, 2] = 1
        loads[1:3, 1, 0, 2] = 1
        loads[3, 1, 0, 2] = 1e-5
        loads[4:, 1, 1, 2] = 1
        seed = {'loads': loads}
        self.assertEqual(
            contact_runs(seed),
            [((0, -1), 1), ((0, 0), 1), ((-1, 0), 1), ((-1, -1), 1), ((-1, 1), 2)],
        )
        loads[4, 1, 0, 2] = 1
        with self.assertRaises(ValueError):
            contact_runs(seed)

    @unittest.skipUnless((OUT / 'report.json').exists(), 'Run the two-pole experiment first')
    def test_saved_solution(self):
        report = json.loads((OUT / 'report.json').read_text())
        for stage in report['discovery'] + report['full_body']:
            self.assertTrue(stage['ok'])
        with np.load(OUT / 'discovery.npz') as seed:
            runs = contact_runs(seed)
            self.assertEqual([list(caps) for caps, _ in runs], [e['caps'] for e in report['timeline']])
        with np.load(OUT / 'trajectory_250hz.npz') as tr:
            np.testing.assert_allclose(tr['V'][[0, -1]], 0, atol=1e-6)
            np.testing.assert_allclose(tr['A'][-1], 0, atol=1e-6)
            np.testing.assert_allclose(tr['fz_N'][-1].sum(), report['audit']['weight_N'], atol=1e-4)
            air = np.all(tr['fz_N'] == 0, axis=1)
            self.assertTrue(air.any())
            self.assertGreater(tr['gap_m'][air].min(axis=1).max(), 0)
            self.assertTrue(np.any(tr['impulses_Ns'][:, 2::3] > 0))
            for index, xy in [(0, [0, 0]), (-1, [1.10, 0.22])]:
                radii = np.linalg.norm(tr['sole_points'][index, :, :, :2] - xy, axis=-1)
                self.assertLess(radii.max(), 0.16)
            for key in ('tau_ratio', 'vel_ratio', 'pmsm_ratio'):
                self.assertLessEqual(tr[key].max(), 1)
        self.assertLessEqual(report['audit']['joint_violation_rad'], 1e-6)
        self.assertLessEqual(report['audit']['max_cone_viol_mg'], 1e-6)
