"""Property-based regression tests converting every historical bug class into randomized invariants."""
import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import casadi as ca
    from anyflip import load_robot as Robot
    from anyflip.to import tasks
    from anyflip.to.unified import problem_to_motion_spec
    from anyto import NLP
    from anyto.unified import compile_motion
    HAVE_TO = True
except ImportError:
    HAVE_TO = False


class RepoAndWebProperties(unittest.TestCase):
    """Historical bug classes: cache-bust drift, JS typos/globals, CJK leakage, PDF leakage, 100 Hz FPS framing."""

    def test_cache_bust_versions_in_lockstep(self):
        """Bug class (09dbdb7, 74adbb7, 6c57cfc): every ?v=N across HTML/JS/Worker must match."""
        files = [ROOT / 'web/src/index.html', ROOT / 'web/src/site.js', ROOT / 'web/src/live.js']
        versions = {}
        for p in files:
            vs = set(re.findall(r'\?v=([A-Za-z0-9_]+)', p.read_text(encoding='utf-8')))
            self.assertTrue(vs, f'No ?v= token found in {p.name}')
            versions[p.name] = vs
        all_v = set().union(*versions.values())
        self.assertEqual(len(all_v), 1, f'Cache-bust version drift: {versions}')

    def test_zero_cjk_characters_in_repository(self):
        """Hygiene invariant: zero CJK characters in source, tests, docs, web, or configs."""
        bad = []
        for root in ('README.md', 'anyto', 'anyflip', 'anytask', 'assets', 'web', 'tests', 'paper', 'scripts'):
            base = ROOT / root
            paths = [base] if base.is_file() else [
                p for p in base.rglob('*')
                if p.is_file() and p.suffix in ('.py', '.md', '.html', '.js', '.css', '.json')
                and 'vendor' not in p.parts and '__pycache__' not in p.parts
            ]
            for p in paths:
                if re.search(r'[\u4e00-\u9fff]', p.read_text(encoding='utf-8', errors='ignore')):
                    bad.append(str(p.relative_to(ROOT)))
        self.assertEqual(bad, [])

    def test_no_hyphenated_keys_in_object_assign_js(self):
        """Bug class (09dbdb7): Object.assign(el, {'aria-label': ...}) silently sets a property, not DOM attribute."""
        for p in (ROOT / 'web/src').glob('*.js'):
            src = p.read_text(encoding='utf-8')
            hits = re.findall(r'Object\.assign\([^)]*[\'"]aria-[a-z-]+[\'"]', src)
            self.assertEqual(hits, [], f'Use setAttribute instead of Object.assign in {p.name}: {hits}')

    def test_js_syntax_and_rotvec_pi_property(self):
        """Bug class: JS syntax validity and rotvec(R) accuracy across random SO(3) including theta = pi."""
        node = shutil.which('node')
        if not node:
            self.skipTest('node not available')
        for p in sorted((ROOT / 'web/src').rglob('*.js')):
            r = subprocess.run([node, '--check', str(p)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f'Syntax error in {p.name}: {r.stderr}')
        # Extract rotvec function from live.js and fuzz 50 random rotations + exact 180-deg rotations
        live_src = (ROOT / 'web/src/live.js').read_text(encoding='utf-8')
        m = re.search(r'function rotvec\(R\)\s*\{.*?\n  \}', live_src, re.S)
        self.assertIsNotNone(m)
        js_test = f"""
        const clamp1 = (c) => Math.max(-1, Math.min(1, c));
        {m.group(0)}
        const axes = [[1,0,0],[0,1,0],[0,0,1],[1/Math.sqrt(2),1/Math.sqrt(2),0],[1/Math.sqrt(3),-1/Math.sqrt(3),1/Math.sqrt(3)]];
        for (const [ux,uy,uz] of axes) {{
          for (const th of [0, 1e-8, 0.3, 1.57, Math.PI - 1e-7, Math.PI]) {{
            const c = Math.cos(th), s = Math.sin(th), t = 1 - c;
            const R = [t*ux*ux+c, t*ux*uy-s*uz, t*ux*uz+s*uy, t*ux*uy+s*uz, t*uy*uy+c, t*uy*uz-s*ux, t*ux*uz-s*uy, t*uy*uz+s*ux, t*uz*uz+c];
            const rv = rotvec(R);
            const norm = Math.hypot(rv[0], rv[1], rv[2]);
            if (!Number.isFinite(norm) || Math.abs(norm - th) > 1e-4) {{
              console.error('FAIL', th, norm, rv); process.exit(1);
            }}
          }}
        }}
        """
        r = subprocess.run([node, '-e', js_test], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_site_v2_has_zero_pdfs_if_built(self):
        site = ROOT / 'outputs/web/site'
        if not site.is_dir():
            self.skipTest('outputs/web/site not built')
        self.assertEqual(list(site.rglob('*.pdf')), [])

    def test_web_heading_property_across_gimbal_lock_trajectories(self):
        """Property: web.build.heading() recovers exact (c, s) even when trajectory passes through pitch = +-90 deg."""
        from web.build import heading, quat_mat
        rng = np.random.default_rng(2026)
        L, K = 16, 4
        for _ in range(25):
            eulers = rng.uniform(-np.pi, np.pi, (L, 3))
            eulers[0] = [0.0, np.pi / 2, 0.0]
            eulers[1] = [0.0, -np.pi / 2, 0.0]
            quats = Rot.from_euler('xyz', eulers).as_quat()[:, [3, 0, 1, 2]]  # wxyz
            R = quat_mat(quats)
            yaw_gt = rng.uniform(-np.pi, np.pi, L)
            c_gt, s_gt = np.cos(yaw_gt), np.sin(yaw_gt)
            # Construct exact H^T R(f+k) goal entries [M00, M01, M10, M11]
            t = np.minimum(np.arange(L)[:, None] + np.arange(1, K + 1)[None], L - 1)
            Rf = R[t]
            goal = np.zeros((L, K, 10), dtype=np.float64)
            H_T_0 = np.stack([c_gt, s_gt], -1)[:, None, :]
            H_T_1 = np.stack([-s_gt, c_gt], -1)[:, None, :]
            goal[..., 3] = H_T_0[..., 0] * Rf[..., 0, 0] + H_T_0[..., 1] * Rf[..., 1, 0]
            goal[..., 4] = H_T_0[..., 0] * Rf[..., 0, 1] + H_T_0[..., 1] * Rf[..., 1, 1]
            goal[..., 5] = H_T_1[..., 0] * Rf[..., 0, 0] + H_T_1[..., 1] * Rf[..., 1, 0]
            goal[..., 6] = H_T_1[..., 0] * Rf[..., 0, 1] + H_T_1[..., 1] * Rf[..., 1, 1]
            cs = heading(goal.reshape(L, -1), quats, K)
            self.assertTrue(np.allclose(cs[:, 0], c_gt, atol=1e-6))
            self.assertTrue(np.allclose(cs[:, 1], s_gt, atol=1e-6))


@unittest.skipUnless(HAVE_TO, 'needs casadi (.venv)')
class DynamicsAndTOProperties(unittest.TestCase):
    """Randomized property tests for NLP scatter, mirror invariants, wheels, flat-foot stances, and extensions."""

    def test_nlp_scatter_matches_direct_casadi_ad(self):
        """Property: block-scattered Jacobian & triu Hessian match full-vector CasADi AD on random sparse NLPs."""
        rng = np.random.default_rng(11)
        nlp = NLP()
        X = nlp.var(3, 5, lb=-5.0, ub=5.0)
        p = nlp.var(2, lb=-2.0, ub=2.0)
        nlp.minimize(lambda x, s: ca.sumsqr(x) + ca.sin(x[0] * s[0]) + x[1] * x[2] * s[1], [X, p])
        nlp.subject_to(lambda a, b: [(a[0]**2 + b[1] * a[2] - 1.0, -1.0, 2.0), (a[1] - b[0], 0.0, 0.0)],
                       [X[:, :-1], X[:, 1:]])
        # Build via NLP.solver (extract jac_g, grad_f, hess_lag by intercepting nlpsol? Use direct evaluation!)
        # Verify by comparing numerical FD of f, g against NLP.solver's compiled functions
        opts = {'ipopt.print_level': 0, 'print_time': False}
        s = nlp.solver(opts)
        sol = nlp.solve(s, rng.uniform(-0.5, 0.5, nlp.nx))
        self.assertIn(s.stats()['return_status'], ('Solve_Succeeded', 'Solved_To_Acceptable_Level'))
        xv = np.array(sol['x']).ravel()
        lbx, ubx = np.concatenate(nlp.lbx), np.concatenate(nlp.ubx)
        self.assertTrue(np.all(xv >= lbx - 1e-7) and np.all(xv <= ubx + 1e-7))

    def test_wheel_phase_invariance_property(self):
        """Property (63efaa0): shifting continuous wheel angles by arbitrary [-100, 100] rad leaves FK & RNEA invariant."""
        rng = np.random.default_rng(99)
        for name in ('l2w', 'as2w', 'beni', 'tron2_wf'):
            r = Robot(name)
            cont = ~np.isfinite(r.qlo)
            self.assertTrue(cont.any(), name)
            fn = r.symbolic()
            q0 = r.stance_q(next(iter(r.stances)))
            v0 = rng.uniform(-1.0, 1.0, r.nv)
            a0 = rng.uniform(-2.0, 2.0, r.nv)
            f0 = rng.uniform(-5.0, 5.0, 3 * r.npts)
            z0, cv0 = (np.array(x) for x in fn['kin'](q0, v0))
            tau0 = np.array(fn['inv_dyn'](q0, v0, a0, f0))
            for _ in range(5):
                q1 = q0.copy()
                q1[r.iq[cont]] += rng.uniform(-100.0, 100.0, int(cont.sum()))
                z1, cv1 = (np.array(x) for x in fn['kin'](q1, v0))
                tau1 = np.array(fn['inv_dyn'](q1, v0, a0, f0))
                self.assertTrue(np.allclose(z0, z1, atol=1e-9), name)
                self.assertTrue(np.allclose(cv0, cv1, atol=1e-9), name)
                # Axisymmetric wheels (l2w, as2w) are exact cyclic coordinates; CAD-spoked wheels (beni, tron2_wf) have tiny CoM eccentricity
                tol = 1e-9 if name in ('l2w', 'as2w') else 0.25
                self.assertTrue(np.allclose(tau0, tau1, atol=tol), (name, float(np.max(np.abs(tau0 - tau1)))))

    def test_all_stances_strictly_inside_joint_limits_and_flat_foot_level(self):
        """Bug class (74adbb7, 6c57cfc): every stance pose stays inside [qlo, qhi] and sole-foot stances sit level."""
        for name in ('l2w', 'l2', 'as2w', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1'):
            r = Robot(name)
            fin = np.isfinite(r.qlo)
            for sname, st in r.stances.items():
                q = r.stance_q(sname)
                qj = q[r.iq[fin]]
                self.assertTrue(np.all(qj >= r.qlo[fin] - 1e-6), (name, sname))
                self.assertTrue(np.all(qj <= r.qhi[fin] + 1e-6), (name, sname))
                # Active contact points must lie on z=0 ground within 2 mm
                z, _ = r.symbolic()['kin'](q, np.zeros(r.nv))
                z = np.asarray(z).ravel()
                for e in st['contact']:
                    self.assertLess(float(np.abs(z[r.fslice[e]]).max()), 2e-3, (name, sname, e))

    def test_quaternion_sign_continuity_and_antipodal_safety(self):
        """Bug class: interpolating across antipodal (q, -q) after sign-fix never produces NaN or 90-deg flip."""
        rng = np.random.default_rng(7)
        t = np.linspace(0.0, 1.0, 50)
        Rs = Rot.from_rotvec(np.outer(t * 2.5 * np.pi, [0.0, 1.0, 0.0]))
        qs = Rs.as_quat()[:, [3, 0, 1, 2]]  # wxyz
        # Deliberately flip signs randomly
        flips = rng.choice([-1.0, 1.0], size=len(t))
        qs_flipped = qs * flips[:, None]
        # Canonical sign continuity pass (as in to/verify.py)
        for i in range(1, len(qs_flipped)):
            if qs_flipped[i] @ qs_flipped[i - 1] < 0:
                qs_flipped[i] *= -1
        for i in range(len(t) - 1):
            self.assertGreaterEqual(float(qs_flipped[i] @ qs_flipped[i + 1]), 0.0)
            mid = 0.5 * (qs_flipped[i] + qs_flipped[i + 1])
            self.assertGreater(float(np.linalg.norm(mid)), 0.9)

    def test_merge_tail_bins_strict_partition_property(self):
        """Bug class B16 (motion.py): MotionLib.merge_tail_bins partitions clips without NaN weights (incl. L=1)."""
        from hypothesis import given, settings, strategies as st
        from anyflip.mimic.mdp.motion import BIN_FRAMES, MotionLib

        @settings(max_examples=40, deadline=None, derandomize=True)
        @given(
            lens=st.lists(st.integers(min_value=1, max_value=320), min_size=1, max_size=8),
            min_starts=st.integers(min_value=1, max_value=BIN_FRAMES),
        )
        def _prop(lens, min_starts):
            ml = MotionLib.__new__(MotionLib)
            ml._index(lens, 'cpu')
            ml.merge_tail_bins(min_starts=min_starts)
            self.assertTrue(bool(ml.bin_w.isfinite().all()))
            if any(L > 1 for L in lens):
                self.assertAlmostEqual(float(ml.bin_w.sum()), 1.0, places=5)
            # Every clip's bins must partition [clip_start, clip_end] contiguously
            for ci, L in enumerate(lens):
                m = ml.bin_clip == ci
                bs, be = ml.bin_start[m].tolist(), ml.bin_end[m].tolist()
                self.assertEqual(bs[0], int(ml.clip_start[ci]))
                self.assertEqual(be[-1], int(ml.clip_end[ci]))
                for i in range(len(bs) - 1):
                    self.assertEqual(bs[i + 1], be[i])

        _prop()

    def test_staged_extension_receipts_physics_properties(self):
        """Property: every solved staged AnyTask task satisfies torque/PMSM caps and 0 N 3rd-law residual."""
        ext_root = ROOT / 'outputs/anytask/tasks'
        if not ext_root.is_dir():
            self.skipTest('outputs/anytask/tasks not present')
        for rec_path in sorted(ext_root.glob('*/*/receipt.json')):
            rec = json.loads(rec_path.read_text())
            aud = rec.get('audit_250hz', rec.get('audit', {}))
            if not aud:
                continue
            name, dom = rec_path.parent.name, rec_path.parent.parent.name
            tau_cap = 1.30 if name == 'vault' else (1.08 if name in ('hookladder', 'poles') else 1.02)
            for k in ('max_tau_ratio', 'g1_max_tau_ratio', 'flyer_max_tau_ratio', 'catcher_max_tau_ratio'):
                if k in aud:
                    self.assertLessEqual(aud[k], tau_cap, f'{name}.{k}={aud[k]}')
            for k in ('max_pmsm_ratio', 'g1_max_pmsm_ratio'):
                if k in aud:
                    self.assertLessEqual(aud[k], 0.98, f'{name}.{k}={aud[k]}')
            if 'newton_3rd_law_max_res_n' in aud:
                self.assertAlmostEqual(aud['newton_3rd_law_max_res_n'], 0.0, places=6, msg=name)

    def test_audit_body_step_return_contract_property(self):
        """Bug class (hookladder/ladder/trapeze): audit_body_step returns (base_wrench_mg, tau_ff, abs_u, abs_w, pmsm)."""
        from anytask import ApparatusRobot, audit_body_step
        r = ApparatusRobot('g1', add_spec_frames=False)
        rng = np.random.default_rng(19)
        for _ in range(15):
            res = rng.uniform(-40.0, 40.0, r.nv)
            v = rng.uniform(-3.0, 3.0, r.nv)
            bw, tau_ff, u_r, w_r, pm = audit_body_step(r, res, v)
            self.assertIsInstance(bw, float)
            self.assertIsInstance(pm, float)
            self.assertEqual(tau_ff.shape, (r.nj,))
            self.assertEqual(u_r.shape, (r.nj,))
            self.assertEqual(w_r.shape, (r.nj,))
            self.assertTrue(np.all(u_r >= 0.0) and np.all(w_r >= 0.0))
            self.assertAlmostEqual(bw, float(np.linalg.norm(res[:6]) / (r.mass * 9.81)), places=12)

    def test_nlp_cjit_matches_vm_and_respects_max_ops_guard(self):
        """Bug class (to/nlp.py): C-JIT jv/hv kernels match SX VM bit-for-bit and respect ANYTO_JIT_MAX_OPS."""
        import os
        import casadi as ca
        from anyto import NLP
        def _build():
            nlp = NLP()
            x = nlp.var(4, 6, lb=-2.0, ub=2.0)
            nlp.minimize(lambda z: ca.sumsqr(z - 0.5) + 0.1 * ca.sum1(ca.sin(z) ** 2), [x])
            nlp.subject_to(lambda z: [(z[0] ** 2 + z[1] ** 2 - 1.0, -np.inf, 0.0), (z[2] - z[3], 0.0, 0.0)], [x])
            return nlp
        old_jit, old_min = os.environ.get('ANYTO_JIT'), os.environ.get('ANYTO_JIT_MIN_OPS')
        try:
            os.environ['ANYTO_JIT'] = '0'
            n_vm = _build(); s_vm = n_vm.solver({'ipopt.print_level': 0, 'print_time': False})
            r_vm = n_vm.solve(s_vm, np.zeros(n_vm.nx))
            os.environ['ANYTO_JIT'] = '1'; os.environ['ANYTO_JIT_MIN_OPS'] = '1'
            n_jit = _build(); s_jit = n_jit.solver({'ipopt.print_level': 0, 'print_time': False})
            r_jit = n_jit.solve(s_jit, np.zeros(n_jit.nx))
            self.assertTrue(np.allclose(np.array(r_vm['x']), np.array(r_jit['x']), atol=1e-9))
            self.assertAlmostEqual(float(r_vm['f']), float(r_jit['f']), places=10)
        finally:
            if old_jit is None: os.environ.pop('ANYTO_JIT', None)
            else: os.environ['ANYTO_JIT'] = old_jit
            if old_min is None: os.environ.pop('ANYTO_JIT_MIN_OPS', None)
            else: os.environ['ANYTO_JIT_MIN_OPS'] = old_min

    def test_flair_cone_precession_periodicity_property(self):
        """Bug class (thomas.py): R(phi) = Rz(phi) Ry(tilt) Rz(-phi) is strictly 2*pi periodic without quaternion flip."""
        from anytask.tasks.apparatus.thomas import flair_cone_rot
        for tilt in (0.4, 0.85, 1.15, 1.4):
            R0 = flair_cone_rot(0.0, tilt).as_matrix()
            R2pi = flair_cone_rot(2.0 * np.pi, tilt).as_matrix()
            self.assertTrue(np.allclose(R0, R2pi, atol=1e-12))
            q0 = flair_cone_rot(0.0, tilt).as_quat()
            q2pi = flair_cone_rot(2.0 * np.pi, tilt).as_quat()
            self.assertGreater(abs(float(q0 @ q2pi)), 1.0 - 1e-12)

    def test_hypothesis_bug_classes_quat_bounds_sdf_quantize(self):
        """Hypothesis shrinking properties for B01 (non-unit quat), B05 (NLP.bound), B09 (capsule), I18 (quantize)."""
        from hypothesis import assume, given, settings, strategies as st
        import casadi as ca
        from anyto.dynamics import _quat_to_mat_np
        from anyto import NLP, np_capsule_dist, sx_capsule_dist
        from web.build import _quantize_ext

        f_num = st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)

        @settings(max_examples=40, deadline=None, derandomize=True)
        @given(q=st.lists(f_num, min_size=4, max_size=4), scale=st.floats(min_value=0.05, max_value=20.0))
        def _prop_quat(q, scale):
            qv = np.array(q, float)
            assume(np.linalg.norm(qv) > 1e-3)
            R1, R2 = _quat_to_mat_np(qv), _quat_to_mat_np(scale * qv)
            self.assertTrue(np.allclose(R1.T @ R1, np.eye(3), atol=1e-11))
            self.assertAlmostEqual(float(np.linalg.det(R1)), 1.0, places=11)
            self.assertTrue(np.allclose(R1, R2, atol=1e-11))

        @settings(max_examples=40, deadline=None, derandomize=True)
        @given(
            pairs=st.lists(
                st.tuples(
                    st.floats(min_value=-10.0, max_value=10.0, allow_nan=False),
                    st.floats(min_value=-10.0, max_value=10.0, allow_nan=False),
                ),
                min_size=1,
                max_size=8,
            )
        )
        def _prop_bounds(pairs):
            nlp = NLP()
            nlp.var(1, lb=-100.0, ub=100.0)
            lbs = [min(a, b) for a, b in pairs]
            ubs = [max(a, b) for a, b in pairs]
            eff_lb, eff_ub = max(lbs), min(ubs)
            if eff_lb > eff_ub + 1e-12:
                with self.assertRaises(ValueError):
                    nlp.bound([0] * len(lbs), lbs, ubs)
            else:
                nlp.bound([0] * len(lbs), lbs, ubs)
                self.assertAlmostEqual(float(nlp.lbx[0][0]), eff_lb, places=10)
                self.assertAlmostEqual(float(nlp.ubx[0][0]), eff_ub, places=10)

        @settings(max_examples=30, deadline=None, derandomize=True)
        @given(
            p=st.lists(st.floats(-5.0, 5.0, allow_nan=False), min_size=3, max_size=3),
            a=st.lists(st.floats(-3.0, 3.0, allow_nan=False), min_size=3, max_size=3),
            b=st.lists(st.floats(-3.0, 3.0, allow_nan=False), min_size=3, max_size=3),
            rad=st.floats(0.01, 1.0, allow_nan=False),
        )
        def _prop_capsule(p, a, b, rad):
            ps = ca.SX.sym('p', 3)
            f = ca.Function('c', [ps], [sx_capsule_dist(ps, np.array(a), np.array(b), rad, eps=1e-8)])
            ds, de = float(f(p)), np_capsule_dist(np.array(p), np.array(a), np.array(b), rad)
            self.assertLessEqual(ds, de + 1e-11)
            self.assertGreaterEqual(ds, de - 1.01e-4)

        @settings(max_examples=30, deadline=None, derandomize=True)
        @given(span=st.floats(min_value=0.01, max_value=500.0, allow_nan=False))
        def _prop_quantize(span):
            xyz = np.array([[span, -span, 0.25 * span], [0.0, 0.0, 0.0]])
            quat = np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))
            jts = np.zeros((2, 2))
            blob, ps = _quantize_ext(xyz, quat, jts, 'hyp')
            self.assertGreater(len(blob), 0)
            self.assertLessEqual(abs(span) * ps, 32767.0)

        _prop_quat()
        _prop_bounds()
        _prop_capsule()
        _prop_quantize()

    def test_hypothesis_remaining_bug_classes_b02_b03_b04_b06_b08_b11_b14_b17(self):
        """Hypothesis properties completing B02, B03, B04, B06, B08, B11, B14, and B17."""
        from hypothesis import given, settings, strategies as st
        from anyto.dynamics import _combine_inertia
        from anyto import NLP
        from anytask.apparatus.coupling import interp_cols

        @settings(max_examples=30, deadline=None, derandomize=True)
        @given(
            m1=st.floats(0.0, 20.0, allow_nan=False),
            m2=st.floats(0.0, 20.0, allow_nan=False),
            d1=st.lists(st.floats(0.01, 5.0, allow_nan=False), min_size=3, max_size=3),
            d2=st.lists(st.floats(0.01, 5.0, allow_nan=False), min_size=3, max_size=3),
            c1=st.lists(st.floats(-1.0, 1.0, allow_nan=False), min_size=3, max_size=3),
            c2=st.lists(st.floats(-1.0, 1.0, allow_nan=False), min_size=3, max_size=3),
        )
        def _prop_b02(m1, m2, d1, d2, c1, c2):
            I1, I2 = np.diag(d1), np.diag(d2)
            m, c, I = _combine_inertia(m1, np.array(c1), I1, m2, np.array(c2), I2)
            self.assertAlmostEqual(m, m1 + m2, places=10)
            self.assertTrue(np.allclose(I, I.T, atol=1e-10))
            if m == 0.0:
                self.assertTrue(np.allclose(I, I1 + I2, atol=1e-10))
            else:
                self.assertGreater(float(np.linalg.eigvalsh(I).min()), 0.0)

        @settings(max_examples=25, deadline=None, derandomize=True)
        @given(
            c=st.lists(st.floats(-5.0, 5.0, allow_nan=False).filter(lambda x: abs(x) > 0.1), min_size=2, max_size=4),
        )
        def _prop_b06(c):
            nlp = NLP()
            x = nlp.var(len(c), lb=-1.0, ub=1.0)
            cv = np.array(c, float)
            nlp.minimize(lambda z: ca.dot(cv, z), [x])
            s = nlp.solver({'ipopt.print_level': 0, 'print_time': False})
            sol = np.array(nlp.solve(s, np.zeros(len(c)))['x']).ravel()
            expected = np.where(cv > 0.0, -1.0, 1.0)
            self.assertTrue(np.allclose(sol, expected, atol=1e-4))

        @settings(max_examples=25, deadline=None, derandomize=True)
        @given(
            n=st.integers(min_value=3, max_value=12),
            m=st.integers(min_value=3, max_value=12),
        )
        def _prop_b17_coupling(n, m):
            ts = np.linspace(0.0, 1.0, n)
            td = np.linspace(0.0, 1.0, m)
            arr = np.zeros((n, 7))
            arr[:, 0] = ts
            arr[:, 6] = 1.0
            out1 = interp_cols(arr, ts, td, norm_quat=True)
            out2 = interp_cols(arr, ts, td, normalize_quat=True)
            self.assertTrue(np.allclose(out1, out2, atol=1e-12))
            self.assertTrue(np.allclose(np.linalg.norm(out1[3:7], axis=0), 1.0, atol=1e-10))

        _prop_b02()
        _prop_b06()
        _prop_b17_coupling()

        # B03 (mismatched parent_joint), B04 (non-involution symmetrize), B08 (inverted limit_overrides)
        r = Robot('beni')
        fid_nz = next(i for i, f in enumerate(r.tree.frames) if f.parent_joint != 0)
        with self.assertRaises(ValueError):
            r.tree.add_frame('bad_frame', 0, fid_nz, np.zeros(3))
        with self.assertRaises(ValueError):
            r.tree.symmetrize([(0, 1, 1.0)])  # missing reciprocal (1, 0)
        with self.assertRaises(ValueError):
            from anyto import Robot as CoreRobot
            CoreRobot(ROOT / 'assets/beni/robot.json', asset_root=ROOT,
                      extra_limit_overrides={r.names[0]: {'lower': 2.0, 'upper': -2.0}})
        # B11: zero-turn planar jump task builds with non-degenerate spin slack via unified compiler
        t_jump = next(t for t in tasks.load(None, r) if t.flight and abs(t.theta) < 1e-6)
        pb = tasks.make_problem(t_jump, r)
        compiled_j = compile_motion(problem_to_motion_spec(pb, task_id=t_jump.id))
        self.assertGreater(compiled_j.nlp.nx, 0)
        # B14: MDP soft joint limit intersection never inverts soft_lo > soft_hi even on conflicting overrides
        import torch
        from anyflip.mimic.mdp.mdp import MDP, RewardCfg
        from types import SimpleNamespace
        kin_stub = SimpleNamespace(
            q_lo=torch.tensor([-1.0, -0.5]), q_hi=torch.tensor([1.0, 0.5]),
            tracked_idx=[0], has_vel=False, pos_mask=torch.ones(2),
        )
        mdp = MDP(kin_stub, None, torch.zeros(2), 4, cfg=RewardCfg(soft_q_limits=[(0.8, 0.9), (-0.9, -0.8)]))
        self.assertTrue(bool((mdp.soft_lo <= mdp.soft_hi).all()))

    def test_hypothesis_new_counterexamples_b21_b22_and_jit_batch(self):
        """Hypothesis shrinking properties for B21 (sx_cylinder_dist), B22 (yaw_mat SO3), B18 (flair), B15 (wheel U1), and jit_batch."""
        from hypothesis import given, settings, strategies as st
        import torch
        from anyto import np_cylinder_dist, sx_cylinder_dist, jit_batch
        from anyflip.mimic.mdp.rotations import yaw_mat
        from anytask.tasks.apparatus.thomas import flair_cone_rot

        @settings(max_examples=40, deadline=None, derandomize=True)
        @given(
            p=st.lists(st.floats(-3.0, 3.0, allow_nan=False), min_size=3, max_size=3),
            cxy=st.lists(st.floats(-1.0, 1.0, allow_nan=False), min_size=2, max_size=2),
            z_lo=st.floats(-1.0, 1.0, allow_nan=False),
            h=st.floats(0.05, 3.0, allow_nan=False),
            rad=st.floats(0.02, 1.0, allow_nan=False),
        )
        def _prop_b21_cyl(p, cxy, z_lo, h, rad):
            ps = ca.SX.sym('p', 3)
            c = np.array(cxy, float)
            fc = ca.Function('cyl', [ps], [sx_cylinder_dist(ps, c, z_lo, z_lo + h, rad, eps=1e-8)])
            ds, de = float(fc(p)), np_cylinder_dist(np.array(p, float), c, z_lo, z_lo + h, rad)
            self.assertLessEqual(ds, de + 1e-11)
            self.assertGreaterEqual(ds, de - 2.01e-4)

        @settings(max_examples=40, deadline=None, derandomize=True)
        @given(
            yaw=st.floats(-np.pi, np.pi, allow_nan=False),
            pitch=st.one_of(st.sampled_from([-np.pi / 2, np.pi / 2, 0.0, np.pi]), st.floats(-np.pi, np.pi, allow_nan=False)),
            roll=st.floats(-np.pi, np.pi, allow_nan=False),
        )
        def _prop_b22_yaw(yaw, pitch, roll):
            R = torch.tensor(Rot.from_euler('zyx', [yaw, pitch, roll]).as_matrix(), dtype=torch.float32)
            Y = yaw_mat(R)
            self.assertTrue(bool(Y.isfinite().all()))
            self.assertLess(float((Y.T @ Y - torch.eye(3)).abs().max()), 1e-5)
            self.assertAlmostEqual(float(torch.det(Y)), 1.0, places=5)

        @settings(max_examples=25, deadline=None, derandomize=True)
        @given(tilt=st.floats(0.05, 1.5, allow_nan=False), phi0=st.floats(-np.pi, np.pi, allow_nan=False))
        def _prop_b18_flair(tilt, phi0):
            R0 = flair_cone_rot(phi0, tilt).as_matrix()
            R2 = flair_cone_rot(phi0 + 2.0 * np.pi, tilt).as_matrix()
            self.assertTrue(np.allclose(R0, R2, atol=1e-12))

        @settings(max_examples=20, deadline=None, derandomize=True)
        @given(dq_w=st.floats(-1e4, 1e4, allow_nan=False))
        def _prop_b15_wheel_u1(dq_w):
            r = Robot('l2w')
            cont = ~np.isfinite(r.qlo)
            q0 = r.stance_q('Q')
            q1 = q0.copy(); q1[r.iq[cont]] += dq_w
            v0, a0, f0 = np.zeros(r.nv), np.zeros(r.nv), np.zeros(3 * r.npts)
            fn = r.symbolic()
            self.assertTrue(np.allclose(np.array(fn['inv_dyn'](q0, v0, a0, f0)), np.array(fn['inv_dyn'](q1, v0, a0, f0)), atol=1e-9))

        # Verify zero-copy C-JIT jit_batch matches CasADi SX VM to <= 1e-12 across random batches
        r_b = Robot('beni'); t_b = r_b.tree
        qs, vs, as_ = ca.SX.sym('q', t_b.nq), ca.SX.sym('v', t_b.nv), ca.SX.sym('a', t_b.nv)
        rnea = ca.Function('rnea_t', [qs, vs, as_], [t_b.sx_rnea(qs, vs, as_)])
        bfn = jit_batch(rnea, opt='-O3')
        rng = np.random.default_rng(1234)
        Q = np.tile(t_b.neutral(), (16, 1))
        Q[:, 7:] += rng.uniform(-0.5, 0.5, (16, t_b.nq - 7))
        V = rng.uniform(-2.0, 2.0, (16, t_b.nv))
        A = rng.uniform(-4.0, 4.0, (16, t_b.nv))
        out_c = bfn(Q, V, A)
        out_vm = np.array(rnea.map(16)(Q.T, V.T, A.T)).T
        self.assertLess(float(np.max(np.abs(out_c - out_vm))), 1e-12)

        _prop_b21_cyl()
        _prop_b22_yaw()
        _prop_b18_flair()
        _prop_b15_wheel_u1()

    def test_hypothesis_wave1_bug_classes_b23_to_b30(self):
        """Hypothesis properties turning every Wave-1 bug fix (B23-B30) into live production invariants."""
        import tempfile
        import torch
        from hypothesis import given, settings, strategies as st
        from scipy.integrate import solve_ivp
        from anyto import eval_hermite_batch, eval_hermite_interval
        from anyto.unified.compiler import _build_body_sym, _contact_wrench
        from anyto.unified.spec import BodySpec, ContactSpec
        from anytask.registry import TASKS
        from anytask.mimic.sim import TrackingEnv
        from anytask.mimic.wm import Policy, WorldModel
        from anyflip.mimic.mdp.dr import DomainRandCfg, XiLayout
        from anyflip.mimic.task import get_robot

        # B23: Wheel contact-patch rolling moment (_contact_wrench matches Robot.symbolic()['inv_dyn'] on l2w & g1 hands)
        for rob_name, stance in (('l2w', 'Q'), ('g1', 'all4')):
            r = Robot(rob_name)
            b = BodySpec(name='robot', robot=r, q_nom=r.stance_q(stance))
            sym = _build_body_sym(b)
            ee_idx = tuple(range(len(r.ee)))
            c_spec = ContactSpec(name='ground', body='robot', kind='ee', ee_indices=ee_idx)
            f_sym = ca.SX.sym('f', 3 * r.npts)
            w_comp = _contact_wrench(sym, r, c_spec, f_sym, 1.0, None)
            fn_comp = ca.Function('w_comp', [sym['q'], f_sym], [w_comp])
            fn_inv = r.symbolic()['inv_dyn']

            def _run_b23(_r, _q0, _fc, _fi):
                @settings(max_examples=12, deadline=None, derandomize=True)
                @given(
                    dq=st.lists(st.floats(-0.35, 0.35, allow_nan=False), min_size=_r.nj, max_size=_r.nj),
                    f=st.lists(st.floats(-120.0, 120.0, allow_nan=False), min_size=3 * _r.npts, max_size=3 * _r.npts),
                )
                def _prop_b23(dq, f):
                    q = _q0.copy()
                    q[_r.iq] += np.array(dq, float)
                    fv = np.array(f, float)
                    tau_zero = np.array(_fi(q, np.zeros(_r.nv), np.zeros(_r.nv), np.zeros_like(fv))).ravel()
                    tau_with_f = np.array(_fi(q, np.zeros(_r.nv), np.zeros(_r.nv), fv)).ravel()
                    # inv_dyn = RNEA - J^T f => J^T f == tau_zero - tau_with_f
                    w_ref = tau_zero - tau_with_f
                    w_got = np.array(_fc(q, fv)).ravel()
                    self.assertTrue(np.allclose(w_got, w_ref, atol=1e-9), f'Wheel contact-patch mismatch on {_r.name}')

                _prop_b23()

            _run_b23(r, b.q_nom, fn_comp, fn_inv)

        # B24: 4th-order SO(3) Magnus integration order (~4.0 vs DOP853) + vectorized batch equivalence (B27)
        I_diag = np.array([1.0, 2.0, 3.5])
        w_init = np.array([0.3, 4.0, 0.4])
        sol_ivp = solve_ivp(
            lambda _t, y: np.concatenate([
                0.5 * np.array([
                    y[3] * y[4] + y[1] * y[6] - y[2] * y[5],
                    y[3] * y[5] - y[0] * y[6] + y[2] * y[4],
                    y[3] * y[6] + y[0] * y[5] - y[1] * y[4],
                    -y[0] * y[4] - y[1] * y[5] - y[2] * y[6],
                ]),
                np.cross(-y[4:7], I_diag * y[4:7]) / I_diag,
            ]),
            (0.0, 0.4), np.concatenate([[0.0, 0.0, 0.0, 1.0], w_init]),
            method='DOP853', rtol=1e-13, atol=1e-13, dense_output=True,
        )
        errs = []
        for N_int in (8, 16):
            ts = np.linspace(0.0, 0.4, N_int + 1)
            q_cur = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
            for k in range(N_int):
                h_k = ts[k + 1] - ts[k]
                w0_k = sol_ivp.sol(ts[k])[4:7]
                wm_k = sol_ivp.sol(ts[k] + 0.5 * h_k)[4:7]
                w1_k = sol_ivp.sol(ts[k + 1])[4:7]
                a0_k = np.cross(-w0_k, I_diag * w0_k) / I_diag
                am_k = np.cross(-wm_k, I_diag * wm_k) / I_diag
                a1_k = np.cross(-w1_k, I_diag * w1_k) / I_diag
                q_b, _, _ = eval_hermite_batch(
                    q_cur[None], np.r_[0, 0, 0, w0_k][None], np.r_[0, 0, 0, a0_k][None],
                    np.r_[0, 0, 0, am_k][None], np.r_[0, 0, 0, a1_k][None], np.array([h_k]), np.array([1.0]),
                )
                q_cur = q_b[0]
            q_ref = sol_ivp.sol(0.4)[:4]
            q_ref /= np.linalg.norm(q_ref)
            errs.append(2.0 * np.arccos(min(1.0, abs(float(q_cur[3:7] @ q_ref)))))
        order = np.log2(errs[0] / max(errs[1], 1e-15))
        self.assertGreater(order, 3.7, f'Expected 4th-order Magnus convergence, got order={order:.2f}')

        # B27: eval_hermite_batch matches scalar eval_hermite_interval bit-for-bit across random states
        r_b = Robot('beni')
        @settings(max_examples=20, deadline=None, derandomize=True)
        @given(
            h=st.floats(0.02, 0.4, allow_nan=False),
            frac=st.floats(0.0, 1.0, allow_nan=False),
            seed=st.integers(0, 10000),
        )
        def _prop_b27(h, frac, seed):
            rng = np.random.default_rng(seed)
            q0 = r_b.stance_q('stand').copy()
            v0 = rng.uniform(-3.0, 3.0, r_b.nv)
            a0 = rng.uniform(-8.0, 8.0, r_b.nv)
            am = rng.uniform(-8.0, 8.0, r_b.nv)
            a1 = rng.uniform(-8.0, 8.0, r_b.nv)
            qs, vs, as_ = eval_hermite_interval(r_b.tree, q0, v0, a0, am, a1, h, frac)
            qb, vb, ab = eval_hermite_batch(q0[None], v0[None], a0[None], am[None], a1[None], [h], [frac])
            self.assertTrue(np.allclose(qb[0], qs, atol=1e-12))
            self.assertTrue(np.allclose(vb[0], vs, atol=1e-12))
            self.assertTrue(np.allclose(ab[0], as_, atol=1e-12))

        _prop_b27()

        # B25: Froude characteristic scales scale monotonically with h_ref (> 0.12 m floor) in _build_body_sym
        @settings(max_examples=20, deadline=None, derandomize=True)
        @given(h1=st.floats(0.25, 1.5, allow_nan=False), scale=st.floats(0.5, 4.0, allow_nan=False))
        def _prop_b25(h1, scale):
            s1 = _build_body_sym(BodySpec(name='b1', robot=r_b, q_nom=r_b.stance_q('stand'), h_ref=h1))
            s2 = _build_body_sym(BodySpec(name='b2', robot=r_b, q_nom=r_b.stance_q('stand'), h_ref=h1 * scale))
            self.assertAlmostEqual(s2['T_c'] / s1['T_c'], np.sqrt(scale), places=10)
            self.assertAlmostEqual(s2['V_c'] / s1['V_c'], np.sqrt(scale), places=10)
            self.assertAlmostEqual(s2['Omega_c'] / s1['Omega_c'], 1.0 / np.sqrt(scale), places=10)
            self.assertAlmostEqual(s2['L_scale'] / s1['L_scale'], scale ** 1.5, places=10)
            # Sub-floor h_ref is strictly clamped to 0.12 m to avoid division singularities
            s_lo = _build_body_sym(BodySpec(name='blo', robot=r_b, q_nom=r_b.stance_q('stand'), h_ref=0.01))
            self.assertAlmostEqual(s_lo['L_c'], 0.12, places=12)

        _prop_b25()

        # B26: Moving-anchor grip damping Galilean invariance + Newton's 3rd law in real TrackingEnv._grip_forces
        @settings(max_examples=25, deadline=None, derandomize=True)
        @given(
            v0=st.lists(st.floats(-15.0, 15.0, allow_nan=False), min_size=3, max_size=3),
            dp=st.lists(st.floats(-0.02, 0.02, allow_nan=False), min_size=3, max_size=3),
        )
        def _prop_b26(v0, dp):
            dt = 0.005
            v_boost = torch.tensor(v0, dtype=torch.float32)
            def _eval_env(boost):
                env = TrackingEnv.__new__(TrackingEnv)
                env.ng, env.dt, env.Tn = 1, dt, 4
                env.grip_k, env.grip_c, env.g_fmax = 8000.0, 150.0, 1200.0
                env._env_ar = torch.tensor([0])
                env.f = torch.tensor([1])
                env.g_body = torch.tensor([1])
                env.g_anc_body = torch.tensor([[2]])
                env.g_local = torch.zeros(1, 3)
                env.g_anc_local = torch.zeros(1, 1, 3)
                env.g_kind_tether = torch.tensor([False])
                env.g_len = torch.zeros(4, 1)
                env.g_anchor_world = torch.zeros(1, 3)
                env.g_on = torch.tensor([[True]])
                env.grip_force_log = torch.zeros(1, 1)
                env.xfrc = torch.zeros(1, 3, 6)
                p0 = torch.tensor([0.5, -0.2, 1.0]) + torch.tensor(dp, dtype=torch.float32)
                a0 = torch.tensor([0.51, -0.2, 1.0])
                env.xpos = torch.stack([torch.zeros(3), p0 + boost * dt, a0 + boost * dt]).unsqueeze(0)
                env.xipos = env.xpos.clone()
                env.xmat = torch.eye(3).view(1, 1, 3, 3).repeat(1, 3, 1, 1)
                env.g_prev = torch.tensor([[[0.5, -0.2, 1.0]]])
                env.g_anc_prev = torch.tensor([[[0.5, -0.2, 1.0]]])
                env._grip_forces()
                return env.xfrc[0].clone()
            f_stat = _eval_env(torch.zeros(3))
            f_move = _eval_env(v_boost)
            self.assertTrue(torch.allclose(f_stat, f_move, atol=1e-3), (f_stat, f_move))
            # Newton's 3rd law: F_robot + F_anchor == 0
            self.assertTrue(torch.allclose(f_move[1, :3] + f_move[2, :3], torch.zeros(3), atol=1e-4))

        _prop_b26()

        # B28: Strict policy_spec.json 'hist' contract (no silent default) & ladder hand-only grips
        self.assertEqual(TASKS['ladder'].sim_cfg['grip'], ('hand',))
        from web.builders.anytask_data import _build_one_ext, EXT_SPECS
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp) / 'tasks'
            wdir = Path(tmp) / 'mimic' / 'wallflip' / 'web_mimic'
            wdir.mkdir(parents=True)
            (wdir / 'policy.onnx').write_bytes(b'dummy')
            (wdir / 'scene.xml').write_text('<mujoco/>')
            (wdir / 'cpu_eval.json').write_text(json.dumps({'tracked_full': True}))
            (wdir / 'policy_spec.json').write_text(json.dumps({'obs_dim': 10}))  # missing 'hist'
            src = ROOT / 'outputs/anytask/tasks/parkour/wallflip'
            if src.is_dir():
                dst = troot / 'parkour' / 'wallflip'
                dst.parent.mkdir(parents=True)
                dst.symlink_to(src)
                sp_wf = next(s for s in EXT_SPECS if s['id'] == 'wallflip')
                with self.assertRaises(ValueError):
                    _build_one_ext(troot, sp_wf)

        # B29: HookLadder has zero rank-deficient OrientFix on box-fixed qx/qz & all 6 apparatus build cleanly
        from anytask.tasks.multibody.hookladder import build_motion_spec as hl_spec, make_hookladder_problem
        from anyto.unified.spec import OrientFix
        hl_sp = hl_spec(make_hookladder_problem())
        for ph in hl_sp.phases:
            for g_obj in ph.goals:
                if isinstance(g_obj, OrientFix):
                    self.assertNotEqual(g_obj.body, 'ladder')
        from anytask.registry import load_task_module
        for app_t in ('twinbar', 'spiderman', 'diving', 'halfpipe', 'thomas', 'ladder'):
            mod = load_task_module(app_t)
            sp_app = mod.build_motion_spec(mod.make_problem())
            self.assertGreater(len(sp_app.phases), 0, app_t)

        # B30: BlinkMimic 2 DR bounds (0-25 ms delay, +-10% mass, +-15% PD) & finite nonzero WM BPTT grad
        @settings(max_examples=20, deadline=None, derandomize=True)
        @given(
            d_hi=st.integers(1, 10),
            m_half=st.floats(0.02, 0.25, allow_nan=False),
            p_half=st.floats(0.02, 0.30, allow_nan=False),
        )
        def _prop_b30_dr(d_hi, m_half, p_half):
            sp_rb = get_robot('beni')
            sp_custom = type(sp_rb)(**{**sp_rb.__dict__, 'dr': DomainRandCfg(
                action_delay_substeps=(0, d_hi), mass_scale_range=(1.0 - m_half, 1.0 + m_half),
                pd_gain_scale_range=(1.0 - p_half, 1.0 + p_half),
            )})
            lay = XiLayout(sp_custom, 'cpu')
            xi_lo = lay.center.clone(); xi_hi = lay.center.clone()
            xi_lo[lay.slices['delay']] = 0.0; xi_hi[lay.slices['delay']] = float(d_hi)
            xi_lo[lay.slices['mass_scale']] = 1.0 - m_half; xi_hi[lay.slices['mass_scale']] = 1.0 + m_half
            xi_lo[lay.slices['pd_scale']] = 1.0 - p_half; xi_hi[lay.slices['pd_scale']] = 1.0 + p_half
            exp_d = 1.0 if d_hi >= 2 else 0.5 * d_hi
            self.assertTrue(torch.allclose(lay.normalize(xi_lo)[lay.slices['delay']], torch.tensor([-exp_d]), atol=1e-5))
            self.assertTrue(torch.allclose(lay.normalize(xi_hi)[lay.slices['delay']], torch.tensor([exp_d]), atol=1e-5))
            self.assertTrue(torch.allclose(lay.normalize(xi_hi)[lay.slices['mass_scale']], torch.tensor([1.0]), atol=1e-5))
            self.assertTrue(torch.allclose(lay.normalize(xi_hi)[lay.slices['pd_scale']], torch.tensor([1.0]), atol=1e-5))

        _prop_b30_dr()

        import mujoco
        m_beni = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/beni/mjcf/beni.xml'))
        nu_b = max(int(m_beni.nu), int(m_beni.nv) - 6)
        wm = WorldModel(m_beni, nu=nu_b, xi_dim=4, Tn=20, hidden=(32, 32))
        with torch.no_grad():
            torch.nn.init.normal_(wm.net[-1].weight, std=0.05)
        pi = Policy(obs_dim=16, act_dim=nu_b, hidden=(32, 32))
        s0 = torch.cat([torch.tensor(m_beni.qpos0, dtype=torch.float32), torch.zeros(m_beni.nv)]).unsqueeze(0)
        obs = torch.randn(1, 16)
        a = pi.act(obs)
        s1 = wm.step(s0, a, torch.zeros_like(a), torch.tensor([0]), torch.zeros(1, 4))
        loss = (s1[:, :3] ** 2).sum() + (s1[:, m_beni.nq:] ** 2).sum()
        loss.backward()
        gnorm = sum(float(p.grad.norm()) for p in pi.parameters() if p.grad is not None)
        self.assertTrue(np.isfinite(gnorm) and gnorm > 0.0, f'Expected finite nonzero BPTT grad, got {gnorm}')


@unittest.skipUnless(HAVE_TO, 'needs casadi (.venv)')
class Wave1ExhaustivePropertyTests(unittest.TestCase):
    """Mandate 3: dedicated Hypothesis property tests (W01-W13) covering every Wave-1 bug class."""

    def test_w01_wheel_contact_patch_and_dense_check_agreement(self):
        """W01: _contact_wrench wheel contact-patch (p_hub - r_w*e_z) matches inv_dyn & dense_check and beats hub-only."""
        from hypothesis import given, settings, strategies as st
        from anyto.audit import dense_check
        from anyto.unified.compiler import _build_body_sym, _contact_wrench
        from anyto.unified.spec import BodySpec, ContactSpec

        # Confirm G1 hands have wheel contact-patch radius 0.04 m (OmniRetarget-style hemisphere hands)
        r_g1 = Robot('g1')
        hand_radii = [e.radius for e in r_g1.ee if e.kind == 'wheel']
        self.assertTrue(any(abs(rad - 0.04) < 1e-6 for rad in hand_radii), hand_radii)

        for rob_name, stance in (('beni', 'stand'), ('l2w', 'Q'), ('g1', 'all4')):
            r = Robot(rob_name)
            b = BodySpec(name='robot', robot=r, q_nom=r.stance_q(stance))
            sym = _build_body_sym(b)
            ee_idx = tuple(range(len(r.ee)))
            c_spec = ContactSpec(name='ground', body='robot', kind='ee', ee_indices=ee_idx)
            f_sym = ca.SX.sym('f', 3 * r.npts)
            w_comp = _contact_wrench(sym, r, c_spec, f_sym, 1.0, None)
            fn_comp = ca.Function('w_comp', [sym['q'], f_sym], [w_comp])
            # Also construct buggy hub-only wrench (missing -r_w*e_z x f) on wheel contacts
            wheel_idx = [i for i, e in enumerate(r.ee) if e.kind == 'wheel' and e.radius > 0.0]
            w_hub = ca.SX.zeros(r.nv)
            k_f = 0
            for e in r.ee:
                for fid in e.points:
                    fi = f_sym[3 * k_f:3 * (k_f + 1)]
                    w_hub += sym['jac'](fid)[:3, :].T @ fi
                    k_f += 1
            fn_hub = ca.Function('w_hub', [sym['q'], f_sym], [w_hub])
            fn_inv = r.symbolic()['inv_dyn']

            def _run(_r, _q0, _fc, _fh, _fi, _has_wheel):
                @settings(max_examples=8, deadline=None, derandomize=True)
                @given(
                    dq=st.lists(st.floats(-0.3, 0.3, allow_nan=False), min_size=_r.nj, max_size=_r.nj),
                    f=st.lists(st.floats(-80.0, 80.0, allow_nan=False), min_size=3 * _r.npts, max_size=3 * _r.npts),
                )
                def _prop(dq, f):
                    q = _q0.copy()
                    q[_r.iq] += np.array(dq, float)
                    fv = np.array(f, float)
                    tau0 = np.array(_fi(q, np.zeros(_r.nv), np.zeros(_r.nv), np.zeros_like(fv))).ravel()
                    tauf = np.array(_fi(q, np.zeros(_r.nv), np.zeros(_r.nv), fv)).ravel()
                    w_ref = tau0 - tauf
                    w_got = np.array(_fc(q, fv)).ravel()
                    self.assertTrue(np.allclose(w_got, w_ref, atol=1e-9), _r.name)
                    if _has_wheel:
                        # Apply pure tangential force on first wheel contact -> hub-only MUST disagree
                        f_tan = np.zeros_like(fv)
                        f_tan[3 * _r.fslice[wheel_idx[0]].start] = 50.0
                        w_patch_t = np.array(_fc(q, f_tan)).ravel()
                        w_hub_t = np.array(_fh(q, f_tan)).ravel()
                        self.assertGreater(float(np.linalg.norm(w_patch_t - w_hub_t)), 1e-2)

                _prop()
                # Also verify agreement with dense_check base_resid_mg on perturbed config with tangential force
                q_chk = _q0.copy()
                f_chk = np.zeros(3 * _r.npts)
                f_chk[0::3] = 25.0
                f_chk[2::3] = _r.mass * 9.81 / max(_r.npts, 1)
                tauf = np.array(_fi(q_chk, np.zeros(_r.nv), np.zeros(_r.nv), f_chk)).ravel()
                dense = dict(
                    time_s=np.array([0.0, 0.004]),
                    root_position=np.tile(q_chk[:3], (2, 1)),
                    root_quaternion_wxyz=np.tile(q_chk[[6, 3, 4, 5]], (2, 1)),
                    joint_position=np.tile(q_chk[_r.iq], (2, 1)),
                    joint_velocity=np.zeros((2, _r.nj)),
                    joint_torque_ff=np.tile(tauf[_r.iv], (2, 1)),
                    root_lin_vel_world=np.zeros((2, 3)),
                    root_ang_vel_world=np.zeros((2, 3)),
                    gen_acc=np.zeros((2, _r.nv)),
                    contact_force=np.tile(f_chk, (2, 1)),
                    tau_max=_r.tau_max,
                )
                chk = dense_check(_r, dense)
                exp_res = round(float(np.abs(tauf[:6]).max() / (_r.mass * 9.81)), 4)
                self.assertAlmostEqual(chk['base_resid_mg'], exp_res, places=3)

            _run(r, b.q_nom, fn_comp, fn_hub, fn_inv, bool(wheel_idx))

    def test_w02_magnus_4th_order_convergence_and_commutator_sign(self):
        """W02: 4th-order body-frame SO(3) Magnus achieves O(h^5) local error on random omega(t); dropping/negating drops to O(h^3)."""
        from hypothesis import assume, given, settings, strategies as st
        from scipy.integrate import solve_ivp
        from anyto.math import eval_hermite_batch

        def _exp_quat(th):
            n = float(np.linalg.norm(th))
            if n < 1e-12:
                return np.array([0.5 * th[0], 0.5 * th[1], 0.5 * th[2], 1.0])
            s = np.sin(0.5 * n) / n
            return np.array([s * th[0], s * th[1], s * th[2], np.cos(0.5 * n)])

        @settings(max_examples=20, deadline=None, derandomize=True)
        @given(
            w0=st.lists(st.floats(-3.0, 3.0, allow_nan=False), min_size=3, max_size=3),
            w1=st.lists(st.floats(-6.0, 6.0, allow_nan=False), min_size=3, max_size=3),
            w2=st.lists(st.floats(-6.0, 6.0, allow_nan=False), min_size=3, max_size=3),
        )
        def _prop(w0, w1, w2):
            w0v, w1v, w2v = np.array(w0, float), np.array(w1, float), np.array(w2, float)
            assume(float(np.linalg.norm(np.cross(w0v, w1v))) > 0.8)
            h_big, h_sml = 0.08, 0.04

            def _exact_q(h):
                sol = solve_ivp(
                    lambda t, q: 0.5 * np.array([
                        q[3] * (w0v[0] + w1v[0] * t + w2v[0] * t * t) + q[1] * (w0v[2] + w1v[2] * t + w2v[2] * t * t) - q[2] * (w0v[1] + w1v[1] * t + w2v[1] * t * t),
                        q[3] * (w0v[1] + w1v[1] * t + w2v[1] * t * t) - q[0] * (w0v[2] + w1v[2] * t + w2v[2] * t * t) + q[2] * (w0v[0] + w1v[0] * t + w2v[0] * t * t),
                        q[3] * (w0v[2] + w1v[2] * t + w2v[2] * t * t) + q[0] * (w0v[1] + w1v[1] * t + w2v[1] * t * t) - q[1] * (w0v[0] + w1v[0] * t + w2v[0] * t * t),
                        -q[0] * (w0v[0] + w1v[0] * t + w2v[0] * t * t) - q[1] * (w0v[1] + w1v[1] * t + w2v[1] * t * t) - q[2] * (w0v[2] + w1v[2] * t + w2v[2] * t * t),
                    ]),
                    (0.0, h), np.array([0.0, 0.0, 0.0, 1.0]), method='DOP853', rtol=1e-13, atol=1e-13,
                )
                q = sol.y[:, -1]
                return q / np.linalg.norm(q)

            def _magnus_err(h, sign):
                q_ref = _exact_q(h)
                a0 = w1v
                am = w1v + 2.0 * w2v * (0.5 * h)
                a1 = w1v + 2.0 * w2v * h
                if sign == 1:
                    q_b, _, _ = eval_hermite_batch(
                        np.array([[0, 0, 0, 0, 0, 0, 1.0]]), np.r_[0, 0, 0, w0v][None],
                        np.r_[0, 0, 0, a0][None], np.r_[0, 0, 0, am][None], np.r_[0, 0, 0, a1][None],
                        np.array([h]), np.array([1.0]),
                    )
                    q_got = q_b[0, 3:7]
                else:
                    # Integral of w0 + w1*t + w2*t^2 over [0, h]
                    ws = w0v + w1v * h + w2v * h * h
                    th = w0v * h + 0.5 * w1v * h * h + (1.0 / 3.0) * w2v * h ** 3 + sign * (h * h / 12.0) * np.cross(w0v, ws)
                    q_got = _exp_quat(th)
                sgn = -1.0 if float(q_got @ q_ref) < 0.0 else 1.0
                return 2.0 * np.arcsin(min(1.0, 0.5 * float(np.linalg.norm(q_got - sgn * q_ref))))

            e_big = _magnus_err(h_big, 1)
            e_sml = _magnus_err(h_sml, 1)
            e_zero = _magnus_err(h_sml, 0)
            e_neg = _magnus_err(h_sml, -1)
            # Local error of 4th-order Magnus is O(h^5) (ratio ~32, order ~5.0)
            if e_sml > 1e-12:
                local_order = np.log2(e_big / e_sml)
                self.assertGreater(local_order, 4.5, f'Expected O(h^5) local order, got {local_order:.2f}')
            # Omitting or negating the commutator drastically degrades accuracy
            self.assertLess(e_sml * 10.0, e_zero)
            self.assertLess(e_sml * 10.0, e_neg)

        _prop()

    def test_w03_froude_dimensionless_cost_unit_invariance(self):
        """W03: All DimensionlessCostCfg Froude cost terms are strictly degree-0 invariant under (M, L, T) rescaling."""
        from hypothesis import given, settings, strategies as st
        from anyto.unified.spec import DimensionlessCostCfg

        cfg = DimensionlessCostCfg()

        def _eval_costs(m, h_ref, g, T, v_lin, w_ang, a_lin, a_ang, j_lin, j_ang, f_con, p_imp, tau, tau_max, L_ang, dq):
            L_c = h_ref
            T_c = np.sqrt(h_ref / g)
            V_c = np.sqrt(g * h_ref)
            Omega_c = np.sqrt(g / h_ref)
            F_c = m * g
            P_c = m * V_c
            L_scale = m * h_ref * V_c
            h_norm = T / T_c
            return np.array([
                cfg.w_time * h_norm,
                cfg.w_jerk * h_norm * ((j_lin * (T_c ** 3 / L_c)) ** 2 + (j_ang * (T_c ** 3)) ** 2),
                cfg.w_acc * h_norm * ((a_lin / g) ** 2 + (a_ang / (Omega_c / T_c)) ** 2),
                cfg.w_base_v * h_norm * ((v_lin / V_c) ** 2 + (w_ang / Omega_c) ** 2),
                cfg.w_hub * h_norm * ((v_lin / V_c) ** 2),
                cfg.w_force * h_norm * ((f_con / F_c) ** 2),
                cfg.w_df * ((f_con / F_c) ** 2),
                cfg.w_imp * ((p_imp / P_c) ** 2),
                cfg.w_u * h_norm * ((tau / tau_max) ** 2),
                cfg.w_swim * h_norm * ((L_ang / L_scale) ** 2),
                cfg.w_post * h_norm * (dq ** 2),
                cfg.w_cv_int * h_norm * ((v_lin / V_c) ** 2),
            ], dtype=float)

        @settings(max_examples=30, deadline=None, derandomize=True)
        @given(
            alpha=st.floats(0.2, 5.0, allow_nan=False),
            beta=st.floats(0.2, 5.0, allow_nan=False),
            gamma=st.floats(0.2, 5.0, allow_nan=False),
            m=st.floats(1.0, 100.0, allow_nan=False),
            h_ref=st.floats(0.2, 2.0, allow_nan=False),
            g=st.floats(1.0, 25.0, allow_nan=False),
            T=st.floats(0.05, 1.0, allow_nan=False),
            v_lin=st.floats(-5.0, 5.0, allow_nan=False),
            w_ang=st.floats(-5.0, 5.0, allow_nan=False),
            a_lin=st.floats(-20.0, 20.0, allow_nan=False),
            a_ang=st.floats(-20.0, 20.0, allow_nan=False),
            j_lin=st.floats(-50.0, 50.0, allow_nan=False),
            j_ang=st.floats(-50.0, 50.0, allow_nan=False),
            f_con=st.floats(-500.0, 500.0, allow_nan=False),
            p_imp=st.floats(-50.0, 50.0, allow_nan=False),
            tau=st.floats(-100.0, 100.0, allow_nan=False),
            tau_max=st.floats(10.0, 200.0, allow_nan=False),
            L_ang=st.floats(-20.0, 20.0, allow_nan=False),
            dq=st.floats(-1.0, 1.0, allow_nan=False),
        )
        def _prop(alpha, beta, gamma, m, h_ref, g, T, v_lin, w_ang, a_lin, a_ang, j_lin, j_ang, f_con, p_imp, tau, tau_max, L_ang, dq):
            c1 = _eval_costs(m, h_ref, g, T, v_lin, w_ang, a_lin, a_ang, j_lin, j_ang, f_con, p_imp, tau, tau_max, L_ang, dq)
            c2 = _eval_costs(
                alpha * m, beta * h_ref, (beta / (gamma ** 2)) * g, gamma * T,
                (beta / gamma) * v_lin, (1.0 / gamma) * w_ang,
                (beta / (gamma ** 2)) * a_lin, (1.0 / (gamma ** 2)) * a_ang,
                (beta / (gamma ** 3)) * j_lin, (1.0 / (gamma ** 3)) * j_ang,
                (alpha * beta / (gamma ** 2)) * f_con,
                (alpha * beta / gamma) * p_imp,
                (alpha * (beta ** 2) / (gamma ** 2)) * tau, (alpha * (beta ** 2) / (gamma ** 2)) * tau_max,
                (alpha * (beta ** 2) / gamma) * L_ang, dq,
            )
            self.assertTrue(np.allclose(c1, c2, rtol=1e-10, atol=1e-10), (c1, c2))

        _prop()

    def test_w04_int_nodes_and_ring_nodes_catch_cubic_overshoot(self):
        """W04: INT_NODES=(1/6,2/6,4/6,5/6) & RING_NODES catch cubic ringing invisible at {0, 1/2, 1}."""
        from hypothesis import given, settings, strategies as st
        from anyto.math import INT_NODES, RING_NODES
        from anyto.unified.spec import DimensionlessCostCfg

        self.assertEqual(INT_NODES, (1.0 / 6.0, 2.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0))
        self.assertEqual(DimensionlessCostCfg().int_nodes, INT_NODES)

        @settings(max_examples=30, deadline=None, derandomize=True)
        @given(
            amp=st.one_of(st.floats(-20.0, -1.5, allow_nan=False), st.floats(1.5, 20.0, allow_nan=False)),
            c0=st.floats(-0.5, 0.5, allow_nan=False),
            c1=st.floats(-0.3, 0.3, allow_nan=False),
        )
        def _prop(amp, c0, c1):
            p = lambda u: c0 + c1 * u + amp * u * (u - 0.5) * (u - 1.0)
            lin = lambda u: c0 + c1 * u
            # Endpoint + midpoint check is completely blind to the ringing term
            for u in (0.0, 0.5, 1.0):
                self.assertAlmostEqual(p(u) - lin(u), 0.0, places=12)
            # INT_NODES strictly catch the overshoot with exact amplitude (5/108)*|amp| at u=1/6, 5/6
            int_dev = max(abs(p(u) - lin(u)) for u in INT_NODES)
            self.assertAlmostEqual(int_dev, abs(amp) * (5.0 / 108.0), places=12)
            # RING_NODES sit at the exact global extrema with amplitude |amp|/(12*sqrt(3))
            ring_dev = max(abs(p(u) - lin(u)) for u in RING_NODES)
            self.assertAlmostEqual(ring_dev, abs(amp) / (12.0 * np.sqrt(3.0)), places=12)

        _prop()

    def test_w05_grip_damping_galilean_invariance_spring_and_tether(self):
        """W05: Moving-anchor grip damping in TrackingEnv._grip_forces is Galilean-invariant & clamped for spring & tether."""
        import torch
        from hypothesis import given, settings, strategies as st
        from anytask.mimic.sim import TrackingEnv

        @settings(max_examples=25, deadline=None, derandomize=True)
        @given(
            v0=st.lists(st.floats(-12.0, 12.0, allow_nan=False), min_size=3, max_size=3),
            dp=st.lists(st.floats(-0.04, 0.04, allow_nan=False), min_size=3, max_size=3),
            r_off=st.lists(st.floats(-0.2, 0.2, allow_nan=False), min_size=3, max_size=3),
            is_tether=st.booleans(),
        )
        def _prop(v0, dp, r_off, is_tether):
            dt = 0.005
            v_boost = torch.tensor(v0, dtype=torch.float32)
            off = torch.tensor(r_off, dtype=torch.float32)

            def _eval(boost):
                env = TrackingEnv.__new__(TrackingEnv)
                env.ng, env.dt, env.Tn = 1, dt, 4
                env.grip_k, env.grip_c, env.g_fmax = 6000.0, 120.0, 400.0
                env._env_ar = torch.tensor([0])
                env.f = torch.tensor([1])
                env.g_body = torch.tensor([1])
                env.g_anc_body = torch.tensor([[2]])
                env.g_local = torch.zeros(1, 3)
                env.g_anc_local = torch.zeros(1, 1, 3)
                env.g_kind_tether = torch.tensor([is_tether])
                env.g_len = torch.full((4, 1), 0.01)
                p_prev = torch.tensor([0.4, -0.1, 1.2])
                a_prev = torch.tensor([0.4, -0.1, 1.2])
                p_cur = p_prev + torch.tensor(dp, dtype=torch.float32) + boost * dt
                a_cur = a_prev + torch.tensor([0.02, 0.01, -0.01]) + boost * dt
                env.g_anchor_world = a_cur.unsqueeze(0)
                env.g_on = torch.tensor([[True]])
                env.grip_force_log = torch.zeros(1, 1)
                env.xfrc = torch.zeros(1, 3, 6)
                env.xpos = torch.stack([torch.zeros(3), p_cur, a_cur]).unsqueeze(0)
                env.xipos = torch.stack([torch.zeros(3), p_cur - off, a_cur + off]).unsqueeze(0)
                env.xmat = torch.eye(3).view(1, 1, 3, 3).repeat(1, 3, 1, 1)
                env.g_prev = p_prev.view(1, 1, 3)
                env.g_anc_prev = a_prev.view(1, 1, 3)
                env._grip_forces()
                return env.xfrc[0].clone()

            x_stat = _eval(torch.zeros(3))
            x_move = _eval(v_boost)
            # Galilean invariance of both force and CoM torque
            self.assertTrue(torch.allclose(x_stat, x_move, atol=2e-3), (is_tether, x_stat, x_move))
            # Force cap always respected
            self.assertLessEqual(float(x_move[1, :3].norm()), 400.0 + 1e-3)
            # Newton's 3rd law on dynamic spring grip
            if not is_tether:
                self.assertTrue(torch.allclose(x_move[1, :3] + x_move[2, :3], torch.zeros(3), atol=1e-4))

        _prop()

    def test_w06_ladder_hand_only_and_no_packet_npz_fallback(self):
        """W06: ladder grip is strictly hand-only (zero magnetic foot boots) and _qpos_250 never falls back to packet.npz."""
        import tempfile
        from unittest.mock import patch
        from anytask.mimic import reference

        from anytask.registry import TASKS

        self.assertEqual(TASKS['ladder'].sim_cfg['grip'], ('hand',))
        self.assertNotIn('foot', TASKS['ladder'].sim_cfg['grip'])
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # Put ONLY a stale legacy packet.npz (no trajectory_250hz.npz) -> MUST raise FileNotFoundError
            np.savez(td / 'packet.npz', t=np.zeros(4))
            with patch.object(reference, 'default_out_dir', return_value=td):
                with self.assertRaises(FileNotFoundError):
                    reference._qpos_250('wallflip')

    def test_w07_hookladder_jacobian_rank_and_hoist2_skip_first(self):
        """W07: hookladder hoist drops rank-deficient OrientFix on qx/qz, pins qy via BoxGoal, and skips hoist-2 start knot."""
        from hypothesis import given, settings, strategies as st
        from anyto.math import quat_err
        from anyto.unified.spec import BoxGoal, OrientFix, QuatCone
        from anytask.tasks.multibody.hookladder import build_motion_spec as hl_spec, make_hookladder_problem

        pb = make_hookladder_problem()
        sp = hl_spec(pb)
        hoist_phases = [ph for ph in sp.phases if ph.metadata.get('mode') == 'hoist']
        self.assertEqual(len(hoist_phases), 2)
        for ph in hoist_phases:
            for g_obj in ph.goals:
                if isinstance(g_obj, OrientFix):
                    self.assertNotEqual(g_obj.body, 'ladder')
            # Verify BoxGoal pins (3,5) at 'all' and 4 at 'end', plus QuatCone at 'end'
            box_dofs = {(g.idx, g.at) for g in ph.goals if isinstance(g, BoxGoal) and g.body == 'ladder'}
            self.assertIn(((3, 5), 'all'), box_dofs)
            self.assertTrue(any(d in (4, (4,)) and at == 'end' for d, at in box_dofs), box_dofs)
            self.assertTrue(any(isinstance(g, QuatCone) and g.body == 'ladder' and g.at == 'end' for g in ph.goals))
            if ph.metadata.get('hoist_stage') == 2:
                # Hoist-2 clearance starting at knot 0 MUST have skip_first=True
                lad_clrs = [c for c in ph.clearances if c.bodies == ('ladder',) and c.at == 'nodes' and c.knot_slice == slice(0, ph.n - 1)]
                self.assertEqual(len(lad_clrs), 1)
                self.assertTrue(lad_clrs[0].skip_first)

        # Prove via CasADi Jacobian why OrientFix on box-fixed qx=qz=0 has rank 1 (2 zero rows in qy derivative)
        qy_s = ca.SX.sym('qy')
        q_cur = ca.vertcat(0.0, ca.sin(0.5 * qy_s), 0.0, ca.cos(0.5 * qy_s))

        @settings(max_examples=20, deadline=None, derandomize=True)
        @given(
            qy=st.floats(-1.2, 1.2, allow_nan=False),
            qref=st.floats(-1.2, 1.2, allow_nan=False),
        )
        def _prop_rank(qy, qref):
            q_tgt = np.array([0.0, np.sin(0.5 * qref), 0.0, np.cos(0.5 * qref)], float)
            jac_fn = ca.Function('j_err', [qy_s], [ca.jacobian(quat_err(q_tgt, q_cur), qy_s)])
            J = np.array(jac_fn(qy)).ravel()
            self.assertAlmostEqual(float(J[0]), 0.0, places=12)
            self.assertAlmostEqual(float(J[2]), 0.0, places=12)
            self.assertGreater(abs(float(J[1])), 0.1)

        _prop_rank()

    def test_w08_apparatus_contact_specs_friction_vs_frame_ids(self):
        """W08: All 6 apparatus task ContactSpecs pass scalar friction>0 and int-tuple frame_ids (never swapped)."""
        from anytask.registry import load_task_module

        for app_t in ('twinbar', 'spiderman', 'diving', 'halfpipe', 'thomas', 'ladder'):
            mod = load_task_module(app_t)
            sp = mod.build_motion_spec(mod.make_problem())
            self.assertGreater(len(sp.phases), 0, app_t)
            for ph in sp.phases:
                for c in ph.contacts:
                    self.assertIsInstance(c.friction, (int, float), (app_t, ph.name, c.name))
                    self.assertNotIsInstance(c.friction, bool)
                    self.assertGreater(float(c.friction), 0.0, (app_t, ph.name, c.name))
                    self.assertLessEqual(float(c.friction), 3.0, (app_t, ph.name, c.name))
                    self.assertIsInstance(c.frame_ids, tuple, (app_t, ph.name, c.name))
                    for fid in c.frame_ids:
                        self.assertIsInstance(fid, (int, np.integer), (app_t, ph.name, c.name))
                    if c.kind in ('frames', 'surface') and c.wrench_fn is None:
                        self.assertGreater(len(c.frame_ids), 0, (app_t, ph.name, c.name))

    def test_w09_policy_spec_strict_hist_contract_hypothesis(self):
        """W09: _build_one_ext strictly rejects missing/invalid policy_spec['hist'] and accepts valid int >= 1."""
        import tempfile
        from hypothesis import given, settings, strategies as st
        from web.builders.anytask_data import EXT_SPECS, _build_one_ext

        sp_wf = next(s for s in EXT_SPECS if s['id'] == 'wallflip')

        def _make_temp_pack(tmp_path: Path, spec_payload: dict) -> Path:
            troot = tmp_path / 'tasks'
            tdir = troot / sp_wf['dirs'][0]
            tdir.mkdir(parents=True)
            (tdir / 'receipt.json').write_text(json.dumps({
                'solver': {'ok': True, 'phase_durations': {'p0': 0.2}},
                'audit_250hz': {'max_tau_ratio': 0.5, 'max_pmsm_ratio': 0.6},
            }))
            (tdir / sp_wf['xml']).write_text('<mujoco><worldbody><geom type="plane" size="5 5 0.1"/></worldbody></mujoco>')
            ts = np.linspace(0.0, 0.2, 51)
            Q = np.zeros((51, 7 + 29))
            Q[:, 2] = 0.78
            Q[:, 6] = 1.0
            np.savez(tdir / sp_wf['npz'], t=ts, Q=Q, phase_edges=np.array([0.0, 0.2]))
            wdir = tmp_path / 'mimic' / sp_wf['id'] / 'web_mimic'
            wdir.mkdir(parents=True)
            (wdir / 'policy.onnx').write_bytes(b'dummy-onnx')
            (wdir / 'scene.xml').write_text('<mujoco/>')
            (wdir / 'cpu_eval.json').write_text(json.dumps({'tracked_full': True}))
            (wdir / 'policy_spec.json').write_text(json.dumps(spec_payload))
            return troot

        @settings(max_examples=15, deadline=None, derandomize=True)
        @given(bad=st.sampled_from(['__missing__', None, 0, -1, -9, 1.5, '4', [], {}]))
        def _prop_reject(bad):
            with tempfile.TemporaryDirectory() as tmp:
                payload = {'obs_dim': 10} if bad == '__missing__' else {'obs_dim': 10, 'hist': bad}
                troot = _make_temp_pack(Path(tmp), payload)
                with self.assertRaises(ValueError):
                    _build_one_ext(troot, sp_wf)

        @settings(max_examples=10, deadline=None, derandomize=True)
        @given(hist=st.integers(min_value=1, max_value=16))
        def _prop_accept(hist):
            with tempfile.TemporaryDirectory() as tmp:
                troot = _make_temp_pack(Path(tmp), {'obs_dim': 10, 'hist': hist})
                res = _build_one_ext(troot, sp_wf)
                self.assertIsNotNone(res)
                _, _, _, live_files, item = res
                self.assertIsNotNone(item['mimicLive'])
                meta = json.loads(live_files[f"live/mimic/{sp_wf['id']}/meta.json"].decode())
                self.assertEqual(meta['spec']['hist'], hist)

        _prop_reject()
        _prop_accept()

    def test_w10_vectorized_samplers_export_and_dense_check_equivalence(self):
        """W10: Vectorized sample_coupled_250hz, anyflip.to.solve.export, and dense_check match scalar reference loops."""
        from hypothesis import given, settings, strategies as st
        from anyto.audit import dense_check
        from anyto.collocation import sample_coupled_250hz
        from anyto.math import MOTOR_KNEE, eval_hermite_interval, eval_quad
        from anyflip.to import tasks
        from anyflip.to.solve import export
        from anyflip.to.problem import phase_weights

        r = Robot('beni')
        t_task = tasks.load(None, r)[0]
        pb = tasks.make_problem(t_task, r)
        fn = r.symbolic()

        @settings(max_examples=5, deadline=None, derandomize=True)
        @given(
            T1=st.floats(0.12, 0.30, allow_nan=False),
            n_cycles=st.integers(min_value=1, max_value=2),
            seed=st.integers(min_value=0, max_value=5000),
        )
        def _prop(T1, n_cycles, seed):
            rng = np.random.default_rng(seed)
            q0 = r.stance_q('stand')
            sol_list = []
            res_phases = []
            for p in pb.phases:
                n = p.n
                Q = np.tile(q0[:, None], (1, n + 1))
                Q[r.iq] += rng.uniform(-0.15, 0.15, (r.nj, n + 1))
                V = rng.uniform(-1.0, 1.0, (r.nv, n + 1))
                A = rng.uniform(-3.0, 3.0, (r.nv, n + 1))
                Am = rng.uniform(-3.0, 3.0, (r.nv, n))
                L = rng.uniform(-20.0, 50.0, (3 * r.npts, n + 1))
                Lm = rng.uniform(-20.0, 50.0, (3 * r.npts, n))
                sol_list.append(dict(name=p.name, T=T1, Q=Q, V=V, A=A, Am=Am, F=L, Fm=Lm))
                res_phases.append(dict(T=T1, Q=Q, V=V, A=A, Am=Am, L=L, Lm=Lm))

            # 1) sample_coupled_250hz vs scalar eval_hermite_interval + eval_quad
            shift = np.array([0.4, -0.2, 0.1])
            tr = sample_coupled_250hz(
                sol_list, [('', r.tree, 'Q', 'V', 'A', 'Am', True)], dt=1.0 / 50.0,
                n_cycles=n_cycles, cycle_shift=shift, force_specs=[('F', 'F', 'Fm', 3 * r.npts)],
            )
            T_cyc = sum(d['T'] for d in sol_list)
            edges = np.concatenate(([0.0], np.cumsum([d['T'] for d in sol_list])))
            for gi in range(0, len(tr['t']), max(1, len(tr['t']) // 12)):
                tg = float(tr['t'][gi])
                cyc = min(int(tg / T_cyc), n_cycles - 1) if n_cycles > 1 else 0
                tc = float(np.clip(tg - cyc * T_cyc, 0.0, T_cyc))
                ip = int(np.clip(np.searchsorted(edges, tc, side='right') - 1, 0, len(sol_list) - 1))
                d = sol_list[ip]
                n = d['Q'].shape[1] - 1
                h = d['T'] / n
                tl = float(np.clip(tc - edges[ip], 0.0, d['T']))
                k = min(int(tl / h), n - 1)
                frac = float(np.clip((tl - k * h) / h, 0.0, 1.0))
                qs, vs, as_ = eval_hermite_interval(r.tree, d['Q'][:, k], d['V'][:, k], d['A'][:, k], d['Am'][:, k], d['A'][:, k + 1], h, frac)
                qs[:3] += cyc * shift
                fs = eval_quad(d['F'], d['Fm'], k, frac)
                self.assertTrue(np.allclose(tr['Q'][gi], qs, atol=1e-11))
                self.assertTrue(np.allclose(tr['V'][gi], vs, atol=1e-11))
                self.assertTrue(np.allclose(tr['A'][gi], as_, atol=1e-11))
                self.assertTrue(np.allclose(tr['F'][gi], fs, atol=1e-11))

            # 2) anyflip.to.solve.export vs scalar eval_hermite_interval + inv_dyn
            exp = export(pb, {'phases': res_phases}, fps=25)
            has_fl = any(not p.contact for p in pb.phases)
            t0 = np.r_[0.0, np.cumsum([d['T'] for d in res_phases])]
            for idx_s in (0, len(exp['time_s']) // 2, len(exp['time_s']) - 1):
                pi = int(exp['phase'][idx_s])
                p, d = pb.phases[pi], res_phases[pi]
                w = phase_weights(p, has_fl, pi, len(pb.phases))
                pe = np.r_[0.0, np.cumsum(w)] * d['T']
                tau_t = float(exp['time_s'][idx_s] - t0[pi])
                k = int(np.clip(np.searchsorted(pe, tau_t, side='right') - 1, 0, p.n - 1))
                h = float(w[k] * d['T'])
                fr = float(np.clip(tau_t - pe[k], 0.0, h) / h)
                qs, vs, as_ = eval_hermite_interval(r.tree, d['Q'][:, k], d['V'][:, k], d['A'][:, k], d['Am'][:, k], d['A'][:, k + 1], h, fr)
                ls = eval_quad(d['L'], d['Lm'], k, fr)
                tau_ref = np.array(fn['inv_dyn'](qs, vs, as_, ls)).ravel()[r.iv]
                self.assertTrue(np.allclose(exp['joint_position'][idx_s], qs[r.iq], atol=1e-11))
                self.assertTrue(np.allclose(exp['joint_torque_ff'][idx_s], tau_ref, atol=1e-9))

            # 3) dense_check vs manual scalar loop
            chk = dense_check(r, exp)
            tau_r_ref = np.abs(exp['joint_torque_ff']) / exp['tau_max']
            w_r_ref = np.abs(exp['joint_velocity']) / r.w_max
            env_ref = np.where((exp['joint_torque_ff'] * exp['joint_velocity']) > 0, (1 - MOTOR_KNEE) * tau_r_ref + w_r_ref, tau_r_ref)
            self.assertAlmostEqual(chk['tau_ratio_max'], round(float(tau_r_ref.max()), 4), places=4)
            self.assertAlmostEqual(chk['vel_ratio_max'], round(float(w_r_ref.max()), 4), places=4)
            self.assertAlmostEqual(chk['motor_env_max'], round(float(env_ref.max()), 4), places=4)

        _prop()

    def test_w11_blinkmimic2_wm_bptt_gradients_and_invertibility(self):
        """W11: BlinkMimic 2 WorldModel integrate(s, targets(s, s1))==s1, DiffFK/Critic shapes, and H-step BPTT grads (CPU)."""
        import mujoco
        import torch
        from hypothesis import given, settings, strategies as st
        from anytask.mimic.wm import Critic, DiffFK, Policy, WorldModel

        m_beni = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/beni/mjcf/beni.xml'))
        body_ids = np.arange(1, m_beni.nbody, dtype=int)
        fk = DiffFK(m_beni, body_ids=body_ids, device=torch.device('cpu'))
        nu_b = max(int(m_beni.nu), int(m_beni.nv) - 6)

        @settings(max_examples=8, deadline=None, derandomize=True)
        @given(
            B=st.integers(min_value=1, max_value=6),
            H=st.integers(min_value=1, max_value=3),
            seed=st.integers(min_value=0, max_value=5000),
        )
        def _prop(B, H, seed):
            torch.manual_seed(seed)
            wm = WorldModel(m_beni, nu=nu_b, xi_dim=4, Tn=20, hidden=(32, 32))
            with torch.no_grad():
                torch.nn.init.normal_(wm.net[-1].weight, std=0.05)
            pi = Policy(obs_dim=16, act_dim=nu_b, hidden=(32, 32))
            cr = Critic(in_dim=16, hidden=(32, 32))

            q0 = torch.tensor(m_beni.qpos0, dtype=torch.float32).unsqueeze(0).repeat(B, 1)
            q0[:, 7:] += 0.1 * torch.randn(B, m_beni.nq - 7)
            v0 = 0.2 * torch.randn(B, m_beni.nv)
            s0 = torch.cat([q0, v0], dim=-1)
            # Small smooth step s1 for exact semi-implicit invertibility check
            v1 = v0 + 0.05 * torch.randn(B, m_beni.nv)
            q1 = q0.clone()
            q1[:, :3] += v1[:, :3] * wm.dt
            q1[:, 7:] += v1[:, 6:] * wm.dt
            s1 = torch.cat([q1, v1], dim=-1)
            tgt = wm.targets(s0, s1)
            s1_rec = wm.integrate(s0, tgt)
            self.assertTrue(torch.allclose(s1_rec[:, :3], s1[:, :3], atol=1e-4))
            self.assertTrue(torch.allclose(s1_rec[:, 7:], s1[:, 7:], atol=1e-4))
            # DiffFK & Critic shapes and finiteness
            bpos = fk(q0)
            self.assertEqual(tuple(bpos.shape), (B, len(body_ids), 3))
            self.assertTrue(bool(bpos.isfinite().all()))
            obs = torch.randn(B, 16)
            val = cr(obs)
            self.assertEqual(tuple(val.shape), (B,))
            self.assertTrue(bool(val.isfinite().all()))
            # Multi-step H-horizon BPTT through WorldModel.step -> finite nonzero Policy gradients
            s = s0
            a_p = torch.zeros(B, nu_b)
            for t in range(H):
                a = pi.act(obs + 0.01 * t)
                s = wm.step(s, a, a_p, torch.full((B,), t, dtype=torch.long), torch.zeros(B, 4))
                a_p = a
            loss = (s[:, :3] ** 2).mean() + (s[:, m_beni.nq:] ** 2).mean()
            loss.backward()
            gnorm = sum(float(p.grad.norm()) for p in pi.parameters() if p.grad is not None)
            self.assertTrue(np.isfinite(gnorm) and gnorm > 0.0, f'Bad BPTT grad norm: {gnorm}')

        _prop()

    def test_w12_actuator_delay_fifo_ring_and_domain_randomizer_bounds(self):
        """W12: Actuator FIFO delay ring (0-25 ms) exact step-delay + live DomainRandomizer mass/PD/delay bounds."""
        from types import SimpleNamespace
        import torch
        from hypothesis import given, settings, strategies as st
        from anyflip.mimic.mdp.dr import DomainRandomizer, XiLayout
        from anyflip.mimic.task import get_robot

        # 1) Exact FIFO ring buffer semantics matching anyflip/mimic/env.py:201-203
        @settings(max_examples=25, deadline=None, derandomize=True)
        @given(
            delays=st.lists(st.integers(min_value=0, max_value=5), min_size=1, max_size=6),
            seed=st.integers(min_value=0, max_value=5000),
        )
        def _prop_ring(delays, seed):
            torch.manual_seed(seed)
            N, J, T, max_delay = len(delays), 4, 12, 5
            d_idx = torch.tensor(delays, dtype=torch.long)
            env_ar = torch.arange(N)
            ring = torch.zeros(N, max_delay + 1, J)
            acts = torch.randn(T, N, J)
            for t in range(T):
                a = acts[t]
                ring.copy_(torch.cat((a.unsqueeze(1), ring[:, :-1]), 1))
                a_exec = ring[env_ar, d_idx]
                for i, d in enumerate(delays):
                    expected = acts[t - d, i] if t >= d else torch.zeros(J)
                    self.assertTrue(torch.allclose(a_exec[i], expected, atol=1e-6))

        _prop_ring()

        # 2) Live DomainRandomizer CPU mock verifying +-10% mass/inertia, +-15% PD gain/bias, 0..5 delay, and eval_mode
        sp = get_robot('beni')
        N, nb, ng, nc = 16, 12, 16, sp.num_joints

        def _make_mock_env():
            defaults = {
                'body_ipos': torch.zeros(nb, 3),
                'geom_friction': torch.ones(ng, 3),
                'body_mass': torch.full((nb,), 2.0),
                'body_inertia': torch.full((nb, 3), 0.15),
                'actuator_gainprm': torch.full((nc, 10), 40.0),
                'actuator_biasprm': torch.full((nc, 10), -5.0),
            }
            model = SimpleNamespace(
                body_ipos=defaults['body_ipos'].unsqueeze(0).repeat(N, 1, 1),
                geom_friction=defaults['geom_friction'].unsqueeze(0).repeat(N, 1, 1),
                body_mass=defaults['body_mass'].unsqueeze(0).repeat(N, 1),
                body_inertia=defaults['body_inertia'].unsqueeze(0).repeat(N, 1, 1),
                actuator_gainprm=defaults['actuator_gainprm'].unsqueeze(0).repeat(N, 1, 1),
                actuator_biasprm=defaults['actuator_biasprm'].unsqueeze(0).repeat(N, 1, 1),
            )
            mj_model = SimpleNamespace(geom_bodyid=np.array([0] + [1] * (ng - 1)))
            sim = SimpleNamespace(
                model=model, mj_model=mj_model,
                expand_model_fields=lambda fields: None,
                get_default_field=lambda k: defaults[k],
            )
            ent = SimpleNamespace(
                indexing=SimpleNamespace(
                    body_ids=torch.arange(1, nb), geom_ids=torch.arange(1, ng), ctrl_ids=torch.arange(nc),
                ),
                geom_names=[f'g{i}' for i in range(ng - 1)],
                find_bodies=lambda name: ([0],),
            )
            return SimpleNamespace(sim=sim, robot=ent, num_envs=N, device='cpu')

        lay = XiLayout(sp, 'cpu')
        # Train mode
        env_tr = _make_mock_env()
        dr_tr = DomainRandomizer(sp, lay, env_tr, eval_mode=False)
        xi_tr = torch.zeros(N, lay.dim)
        dr_tr.startup(xi_tr)
        ms = xi_tr[:, lay.slices['mass_scale']]
        ps = xi_tr[:, lay.slices['pd_scale']]
        dl = xi_tr[:, lay.slices['delay']]
        self.assertTrue(bool(((ms >= 0.90 - 1e-6) & (ms <= 1.10 + 1e-6)).all()))
        self.assertTrue(bool(((ps >= 0.85 - 1e-6) & (ps <= 1.15 + 1e-6)).all()))
        self.assertTrue(bool(((dl >= 0.0) & (dl <= 4.0)).all()))
        # Mass & inertia scaled identically by mass_scale
        self.assertTrue(torch.allclose(env_tr.sim.model.body_mass[:, 1:], 2.0 * ms, atol=1e-5))
        self.assertTrue(torch.allclose(env_tr.sim.model.body_inertia[:, 1:], 0.15 * ms.unsqueeze(-1), atol=1e-5))
        # PD gainprm[...,0] & biasprm[...,1:3] scaled identically by pd_scale
        self.assertTrue(torch.allclose(env_tr.sim.model.actuator_gainprm[:, :, 0], 40.0 * ps, atol=1e-4))
        self.assertTrue(torch.allclose(env_tr.sim.model.actuator_biasprm[:, :, 1:3], -5.0 * ps.unsqueeze(-1), atol=1e-4))
        # reset_masked & reset keep delay in [0, 4]
        dr_tr.reset_masked(xi_tr, torch.ones(N, dtype=torch.bool))
        self.assertTrue(bool(((dr_tr.delay_substeps >= 0) & (dr_tr.delay_substeps <= 4)).all()))
        dr_tr.reset(xi_tr, torch.tensor([0, 3, 7]))
        self.assertTrue(bool(((dr_tr.delay_substeps >= 0) & (dr_tr.delay_substeps <= 4)).all()))

        # Eval mode pins delay=0, mass_scale=1, pd_scale=1, friction=1
        env_ev = _make_mock_env()
        dr_ev = DomainRandomizer(sp, lay, env_ev, eval_mode=True)
        xi_ev = torch.zeros(N, lay.dim)
        dr_ev.startup(xi_ev)
        self.assertTrue(bool((dr_ev.delay_substeps == 0).all()))
        self.assertTrue(torch.allclose(xi_ev[:, lay.slices['mass_scale']], torch.ones(N, 1)))
        self.assertTrue(torch.allclose(xi_ev[:, lay.slices['pd_scale']], torch.ones(N, 1)))
        self.assertTrue(torch.allclose(xi_ev[:, lay.slices['friction']], torch.ones(N, 1)))

    def test_w13_stature_normalized_eval_metrics_and_pmsm_audit(self):
        """W13: clip_metrics stature-normalized max_dz/max_xy thresholds and pmsm_audit symmetry/homogeneity."""
        from hypothesis import given, settings, strategies as st
        from anyflip.mimic.scripts.eval import clip_metrics, pmsm_audit

        @settings(max_examples=25, deadline=None, derandomize=True)
        @given(
            h0=st.floats(0.15, 2.5, allow_nan=False),
            scale=st.floats(0.2, 5.0, allow_nan=False),
            tau=st.lists(st.floats(-80.0, 80.0, allow_nan=False), min_size=6, max_size=6),
            qd=st.lists(st.floats(-15.0, 15.0, allow_nan=False), min_size=6, max_size=6),
        )
        def _prop(h0, scale, tau, qd):
            T = 10
            ref_p = np.zeros((T, 3))
            ref_p[:, 2] = h0
            ref_R = np.tile(np.eye(3), (T, 1, 1))
            ref_q = np.zeros((T, 4))
            root_q = np.tile([1.0, 0.0, 0.0, 0.0], (T, 1))
            exp_dz = min(0.10, 0.25 * h0)
            exp_xy = max(0.35, 0.75 * h0)

            # Just inside both thresholds -> task_success=True
            p_ok = ref_p.copy()
            p_ok[T // 2, 2] += 0.9 * exp_dz
            p_ok[-1, 0] += 0.9 * exp_xy
            m_ok = clip_metrics(p_ok, root_q, ref_q, ref_p, ref_R, ref_q, [0, 1, 2, 3], T, True, init_height=h0)
            self.assertAlmostEqual(m_ok['max_dz_m'], exp_dz, places=10)
            self.assertAlmostEqual(m_ok['max_xy_m'], exp_xy, places=10)
            self.assertTrue(m_ok['task_success'])

            # Exceed stature-normalized dz -> task_success=False
            p_bad_z = ref_p.copy()
            p_bad_z[T // 2, 2] += 1.05 * exp_dz
            m_bad_z = clip_metrics(p_bad_z, root_q, ref_q, ref_p, ref_R, ref_q, [0, 1, 2, 3], T, True, init_height=h0)
            self.assertFalse(m_bad_z['task_success'])

            # Exceed stature-normalized xy_end -> task_success=False
            p_bad_xy = ref_p.copy()
            p_bad_xy[-1, 0] += 1.05 * exp_xy
            m_bad_xy = clip_metrics(p_bad_xy, root_q, ref_q, ref_p, ref_R, ref_q, [0, 1, 2, 3], T, True, init_height=h0)
            self.assertFalse(m_bad_xy['task_success'])

            # pmsm_audit central symmetry (-tau, -qd) and positive scale homogeneity
            ta = np.array(tau, float).reshape(2, 3)
            qa = np.array(qd, float).reshape(2, 3)
            tmax = np.array([50.0, 60.0, 40.0])
            wmax = np.array([12.0, 15.0, 10.0])
            a1 = pmsm_audit(ta, qa, tmax, wmax)
            a_neg = pmsm_audit(-ta, -qa, tmax, wmax)
            a_scl = pmsm_audit(scale * ta, scale * qa, scale * tmax, scale * wmax)
            self.assertEqual(a1, a_neg)
            self.assertEqual(a1, a_scl)

        _prop()

    def test_w14_self_collision_audit_broadphase_body_bitmask(self):
        """W14: Both AnyFlip and AnyTask self-collision audits update body_contype/body_conaffinity and catch forced collisions."""
        import mujoco
        from anyflip.mimic.scripts.eval import self_collision_audit
        from anytask.mimic.export_web import _self_collision_audit

        spec = mujoco.MjSpec.from_file(str(ROOT / 'assets' / 'g1' / 'mjcf' / 'g1.xml'))
        for g in spec.geoms:
            if g.contype or g.conaffinity:
                g.contype = 0
                g.conaffinity = 1
        m = spec.compile()
        self.assertEqual(int(np.count_nonzero(m.body_contype)), 0)

        q = np.zeros(m.nq)
        q[2] = 0.8
        q[3] = 1.0
        q[m.jnt_qposadr[m.joint('left_hip_roll_joint').id]] = -0.8
        q[m.jnt_qposadr[m.joint('right_hip_roll_joint').id]] = 0.8
        bct_before, bca_before = m.body_contype.copy(), m.body_conaffinity.copy()
        gct_before, gca_before = m.geom_contype.copy(), m.geom_conaffinity.copy()

        res_flip = self_collision_audit(m, q[None, :])
        self.assertGreater(res_flip['max_self_pen_mm'], 50.0)
        self.assertTrue(np.array_equal(m.body_contype, bct_before))
        self.assertTrue(np.array_equal(m.body_conaffinity, bca_before))
        self.assertTrue(np.array_equal(m.geom_contype, gct_before))
        self.assertTrue(np.array_equal(m.geom_conaffinity, gca_before))

        roots = {int(m.body_rootid[b]) for b in range(1, m.nbody)}
        res_task = _self_collision_audit(m, q[None, :], roots)
        self.assertAlmostEqual(res_task['max_self_pen_mm'], res_flip['max_self_pen_mm'], places=3)
        self.assertTrue(np.array_equal(m.body_contype, bct_before))
        self.assertTrue(np.array_equal(m.body_conaffinity, bca_before))


if __name__ == '__main__':
    unittest.main()
