"""Stage-1 trajectory optimization layer checks (CPU, build-only; needs casadi)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import numpy as np
    from anyflip import load_robot as Robot
    from anyflip.to import tasks
    HAVE_TO = True
except ImportError:
    HAVE_TO = False

# Representative task per robot (None selects the first target in configs/<name>.json)
CASES = {
    'l2w': 'Q2Q_back360',
    'l2': 'Q2Q_back360',
    'as2w': 'Q2Q_jump_yaw180',
    'as2': 'Q2Q_jump_yaw180',
    'beni': 'stand_back360',
    'tron2_wf': 'stand_back360',
    'tron2_sf': 'stand_back360',
    'g1': None,
}


@unittest.skipUnless(HAVE_TO, 'needs casadi (.venv)')
class ToLayer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robots = {n: Robot(n) for n in CASES}

    def test_mirror_is_involution(self):
        for name, r in self.robots.items():
            if r.mirror is None:
                continue
            perm = {i: (j, s) for i, j, s in r.mirror}
            self.assertEqual(sorted(perm), list(range(len(r.names))), name)
            for i, (j, s) in perm.items():
                k, t = perm[j]
                self.assertEqual((k, s * t), (i, 1), (name, r.names[i]))
            em = r.ee_mirror
            self.assertTrue(all(em[em[e]] == e for e in range(len(em))), name)

    def test_quadruped_mirror_exists(self):
        for name in ('l2w', 'l2', 'as2w', 'as2', 'tron2_wf', 'tron2_sf'):
            self.assertIsNotNone(self.robots[name].mirror, name)

    def test_biped_stand_is_static_equilibrium(self):
        for name in ('beni', 'tron2_wf', 'tron2_sf'):
            r = self.robots[name]
            self.assertEqual(list(r.stances), ['stand'], name)
            q = r.stance_q('stand')
            P, c = r.ee_positions(q)
            self.assertLess(abs(c[0] - P[:, 0].mean()), 1e-3, name)
        r = self.robots['beni']
        self.assertAlmostEqual(r.mass, 1.677, places=2)
        self.assertEqual(list(r.tau_max), [1.375, 3.6, 0.6, 1.375, 3.6, 0.6])

    def test_task_builds_problem(self):
        for name, tid in CASES.items():
            r = self.robots[name]
            rows = r.spec['targets']
            row = next(x for x in rows if x['id'] == tid) if tid else rows[0]
            task = tasks.parse(row, r)
            self.assertEqual((task.start, task.end), (row['start'], row['end']))
            pb = tasks.make_problem(task, r)
            self.assertGreaterEqual(len(pb.phases), 1)
            self.assertEqual(pb.phases[-1].contact, r.stances[task.end]['contact'])
            self.assertEqual(task.flight, any(not p.contact for p in pb.phases))

    def test_one_nlp_per_robot_is_deterministic(self):
        """Generality check: unified NLP build dimension and phase schedule remain deterministic across mirror & asymmetric tasks."""
        from anyflip.to.unified import problem_to_motion_spec
        from anyto.unified import compile_motion
        extra = {
            'l2': ('F2F_back720', 'Q2F', 'Q2Q_back360', 'Q2Q_left360'),
            'g1': ('stand_back360', 'all42stand', 'stand2handstand', 'stand_left360'),
        }
        for name, tid in CASES.items():
            r = self.robots[name]
            rows = r.spec['targets']
            tids = extra.get(name, (tid,))
            for t in tids:
                row = next(x for x in rows if x['id'] == t) if t else rows[0]
                sizes = []
                for _ in range(2):
                    spec = problem_to_motion_spec(tasks.make_problem(tasks.parse(row, r), r), task_id=row['id'])
                    compiled = compile_motion(spec)
                    sizes.append((len(compiled.phases), compiled.nlp.nx))
                self.assertEqual(sizes[0], sizes[1], (name, t))

    def test_all_tasks_parse(self):
        for name in CASES:
            for row in self.robots[name].spec['targets']:
                task = tasks.parse(row, self.robots[name])
                self.assertTrue(np.isfinite(task.theta) and task.rot >= 0, (name, row['id']))


if __name__ == '__main__':
    unittest.main()
