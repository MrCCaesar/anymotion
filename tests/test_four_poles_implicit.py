"""Model structure, event extraction and optional saved trajectory checks."""

import json
import unittest

import numpy as np

from anytask.tasks.parkour import four_poles_implicit as task
from anytask.tasks.parkour import two_poles_implicit as base


class TestFourPoles(unittest.TestCase):
    def test_all_contacts_available(self):
        r, arena = task.PolesRobot(), task.PolesArena()
        n = 9
        c, idx = base.build(r, arena, n, 0.008, duration=task.DURATION)
        self.assertEqual(len(c.phases), 1)
        self.assertEqual(idx.shape, (8, 2 * n + 1))
        self.assertEqual(idx.size, np.unique(idx).size)
        np.testing.assert_array_equal(np.concatenate(c.nlp.lbx)[idx], 0)
        self.assertTrue((np.concatenate(c.nlp.ubx)[idx] > 0).all())
        guess = task.initial_guess(r, arena, n)[0]
        for side, contact in c.phases[0]["contacts"].items():
            self.assertIsNone(contact["P_imp"])
            self.assertTrue((guess["contacts"][side]["F"][2::3] > 0).all())
        start, end = base.endpoints(r, arena)
        np.testing.assert_allclose(guess["bodies"]["g1"]["Q"][:, 0], start, atol=1e-12)
        np.testing.assert_allclose(guess["bodies"]["g1"]["Q"][:, -1], end, atol=1e-12)
        np.testing.assert_allclose(end[:3] - start[:3], [3.45, 0, 1.0])

    def test_rejects_missing_jumps_and_bridges(self):
        caps = [[0, 0], [-1, -1], [1, -1], [1, 1], [-1, -1], [-1, 2], [-1, -1], [3, 3]]
        events = [{"start_s": i, "end_s": i + 1, "caps": v} for i, v in enumerate(caps)]
        self.assertEqual(len(task.route(events)), 7)
        self.assertEqual(events[2]["end_s"], 3)
        for invalid in (
            events[:2] + events[5:],
            events[:4] + events[5:],
            [*events[:-1], dict(events[-1], caps=[3, -1])],
            [*events[:4], dict(events[4], caps=[1, 2]), *events[5:]],
        ):
            with self.assertRaises(ValueError):
                task.route(invalid)

    @unittest.skipUnless(
        (task.OUT / "report.json").exists(), "Generate the four-pole solution first"
    )
    def test_saved_solution(self):
        report = json.loads((task.OUT / "report.json").read_text())
        self.assertTrue(report["solver"][-1]["ok"])
        self.assertEqual(len(report["flights"]), 3)
        self.assertEqual([s["pole"] for s in report["supports"]], list(range(4)))
        for s in report["supports"]:
            self.assertGreater(s["impulse_Ns"], 0)
            self.assertGreater(s["peak_N"], report["threshold_N"])
        with np.load(task.OUT / "collocation.npz") as c:
            self.assertEqual(c["load_bw"].shape[1:], (2, 4))
            eps = report["solver"][-1]["eps_m"]
            self.assertLessEqual(c["complementarity_m"].max(), eps + 1e-7)
            self.assertLessEqual(c["weighted_speed_mps"].max(), 16 * eps + 1e-7)
            fz = c["F_foot"][:, 2::3].reshape(-1, 2, 3).sum(axis=2)
            np.testing.assert_allclose(
                c["load_bw"].sum(axis=2) * report["audit_250hz"]["weight_N"],
                fz,
                atol=1e-4,
            )
        with np.load(task.OUT / "trajectory_250hz.npz") as tr:
            events = base.timeline(
                tr["t"], tr["fz_N"], tr["nearest"], report["threshold_N"]
            )
            self.assertEqual(events, report["timeline"])
            self.assertEqual(len(task.route(events)), 7)
            for i, info in enumerate(report["flights"]):
                ix = tr["flight_id"] == i
                self.assertTrue((tr["gap_m"][ix] > 0).all(axis=1).any())
                force = tr["fz_N"][ix].sum(axis=1)
                self.assertAlmostEqual(force.max(), info["peak_total_normal_N"])
                self.assertLess(force.max(), report["threshold_N"])
                err = np.linalg.norm(tr["com"][ix] - tr["ballistic_com"][ix], axis=1)
                self.assertAlmostEqual(1000 * err.max(), info["peak_com_error_mm"])
            np.testing.assert_allclose(tr["V"][[0, -1]], 0, atol=1e-6)
            np.testing.assert_allclose(tr["A"][-1], 0, atol=1e-6)
            np.testing.assert_allclose(tr["fz_N"][-1].sum(), tr["weight_N"], atol=1e-4)
            for key in ("tau_ratio", "vel_ratio", "pmsm_ratio"):
                self.assertLessEqual(tr[key].max(), 1.0)
        audit = report["audit_250hz"]
        self.assertGreater(audit["min_cap_margin_mm"], 0)
        self.assertGreater(audit["min_self_clear_mm"], 0)
        for key in (
            "joint_violation_rad",
            "max_cone_viol_mg",
            "max_mujoco_self_pen_mm",
            "max_mujoco_env_pen_mm",
        ):
            self.assertLessEqual(audit[key], 1e-6)
