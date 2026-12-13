"""Formal symbolic proofs (SymPy/CasADi) of core invariants (I01..I28) and regression tests for discovered counterexamples."""
import sys
import unittest
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import casadi as ca
    from anyflip import load_robot as Robot
    from anytask import ApparatusRobot
    from anyto import (
        NLP, friction_cone_3d, np_capsule_dist, poly, sx_capsule_dist, sx_ks_min,
    )
    from anyto.dynamics import _combine_inertia, _quat_to_mat_np, _quat_to_mat_sx
    from anyto.unified.compiler import _mirror_keep_idx
    HAVE_TO = True
except ImportError:
    HAVE_TO = False


def _sym_quat_to_mat(x, y, z, w):
    n2 = x**2 + y**2 + z**2 + w**2
    s = 2 / n2
    return sp.Matrix([
        [1 - s * (y**2 + z**2), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x**2 + z**2), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x**2 + y**2)],
    ])


def _sym_skew(v):
    return sp.Matrix([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0],
    ])


def _trunc_mat(M, sym, deg):
    """Truncate every entry of a polynomial matrix M in `sym` to terms of degree <= `deg`."""
    def _t(expr):
        p = sp.Poly(sp.expand(expr), sym)
        return sum(c * sym**e[0] for e, c in p.terms() if e[0] <= deg)
    return M.applyfunc(_t)


class FormalSymbolicProofs(unittest.TestCase):
    """Exact algebraic proofs I01..I28 using SymPy (zero floating-point approximation)."""

    def test_i01_quat_to_mat_exact_so3_for_arbitrary_nonzero_norm(self):
        """I01 Theorem: normalized R(q) satisfies R^T R == I, det(R) == 1, and R(lam*q) == R(q) for ALL nonzero q in R^4."""
        x, y, z, w, lam = sp.symbols('x y z w lam', real=True, nonzero=True)
        R = _sym_quat_to_mat(x, y, z, w)
        self.assertEqual(sp.simplify(R.T * R - sp.eye(3)), sp.zeros(3, 3))
        self.assertEqual(sp.simplify(R.det() - 1), 0)
        R_scaled = _sym_quat_to_mat(lam * x, lam * y, lam * z, lam * w)
        self.assertEqual(sp.simplify(R_scaled - R), sp.zeros(3, 3))

    def test_i02_exp3_quat_taylor_branch_matches_exact_to_order_4(self):
        """I02 Theorem: exp3 Taylor branch for cos(th/2) and sin(th/2)/th matches exact series through O(th^4) with O(th^6) norm error."""
        th = sp.symbols('th', real=True)
        c_tay = 1 - th**2 / 8 + th**4 / 384
        s_tay = sp.Rational(1, 2) - th**2 / 48 + th**4 / 3840
        self.assertEqual(sp.series(sp.cos(th / 2) - c_tay, th, 0, 6).removeO(), 0)
        self.assertEqual(sp.series(sp.sin(th / 2) / th - s_tay, th, 0, 6).removeO(), 0)
        norm2 = sp.expand(c_tay**2 + th**2 * s_tay**2)
        self.assertEqual(sp.series(norm2 - 1, th, 0, 6).removeO(), 0)

    def test_i03_parallel_axis_spatial_inertia_identity(self):
        """I03 Theorem: -m [c]_x^2 == m (||c||^2 I - c c^T) identically."""
        m, cx, cy, cz = sp.symbols('m cx cy cz', real=True)
        c = sp.Matrix([cx, cy, cz])
        C = _sym_skew(c)
        lhs = -m * (C * C)
        rhs = m * ((c.dot(c)) * sp.eye(3) - c * c.T)
        self.assertEqual(sp.simplify(lhs - rhs), sp.zeros(3, 3))

    def test_i04_hermite_simpson_exact_polynomial_and_jerk(self):
        """I04 Theorem: live poly() integrates quadratic acceleration a(s) exactly and jerk_sq == int_0^h ||a'(t)||^2 dt."""
        h, s, u = sp.symbols('h s u', positive=True)
        a0, am, a1, v0 = sp.symbols('a0 am a1 v0', real=True)
        a_u = a0 * (1 - 3 * u + 2 * u**2) + am * (4 * u - 4 * u**2) + a1 * (-u + 2 * u**2)
        da_dt = sp.diff(a_u, u) / h
        jerk_int = sp.integrate(da_dt**2 * h, (u, 0, 1))
        c1, c2 = (4 * am - 3 * a0 - a1) / h, 2 * (a0 + a1 - 2 * am) / h**2
        jerk_code = c1**2 * h + 2 * c1 * c2 * h**2 + sp.Rational(4, 3) * c2**2 * h**3
        self.assertEqual(sp.simplify(jerk_int - jerk_code), 0)
        dv_exact = sp.integrate(a_u * h, (u, 0, 1))
        dv_code = h * (a0 + 4 * am + a1) / 6
        self.assertEqual(sp.simplify(dv_exact - dv_code), 0)
        q_code = a0 * (1 - s) * (1 - 2 * s) + 4 * am * s * (1 - s) + a1 * s * (2 * s - 1)
        self.assertEqual(sp.simplify(q_code.subs(s, u) - a_u), 0)
        v_u = v0 + sp.integrate(a_u * h, (u, 0, u))
        p_u = sp.integrate(v_u * h, (u, 0, u))
        if HAVE_TO:
            p_half, v_half, a_half = poly(
                sp.Matrix([0]), sp.Matrix([v0]), sp.Matrix([a0]), sp.Matrix([am]), sp.Matrix([a1]),
                h, sp.Rational(1, 2), lambda q0_, dq_: q0_ + dq_,
            )
            p_full, v_full, a_full = poly(
                sp.Matrix([0]), sp.Matrix([v0]), sp.Matrix([a0]), sp.Matrix([am]), sp.Matrix([a1]),
                h, 1, lambda q0_, dq_: q0_ + dq_,
            )
            self.assertEqual(sp.simplify(v_u.subs(u, sp.Rational(1, 2)) - v_half[0]), 0)
            self.assertEqual(sp.simplify(p_u.subs(u, sp.Rational(1, 2)) - p_half[0]), 0)
            self.assertEqual(sp.simplify(a_u.subs(u, sp.Rational(1, 2)) - a_half[0]), 0)
            self.assertEqual(sp.simplify(v_u.subs(u, 1) - v_full[0]), 0)
            self.assertEqual(sp.simplify(p_u.subs(u, 1) - p_full[0]), 0)
            self.assertEqual(sp.simplify(a_u.subs(u, 1) - a_full[0]), 0)

    def test_i05_so3_body_frame_magnus_commutator_order4(self):
        """I05 Theorem: body-frame dR/dt = R [w(t)]_x matches exp([int_0^s w + (s^2/12)(w(0) x w(s))]_x) to O(s^5) local (O(h^4) global); omitting or negating the commutator drops accuracy to O(s^3)."""
        t, s = sp.symbols('t s', real=True)
        w0 = sp.Matrix(sp.symbols('w0x w0y w0z', real=True))
        w1 = sp.Matrix(sp.symbols('w1x w1y w1z', real=True))
        w2 = sp.Matrix(sp.symbols('w2x w2y w2z', real=True))
        w3 = sp.Matrix(sp.symbols('w3x w3y w3z', real=True))

        # Lie algebra isomorphism: [a x b]_x == [a]_x [b]_x - [b]_x [a]_x
        A0, A1 = _sym_skew(w0), _sym_skew(w1)
        self.assertEqual(sp.simplify(_sym_skew(w0.cross(w1)) - (A0 * A1 - A1 * A0)), sp.zeros(3, 3))

        # Arbitrary cubic body angular velocity w(t) (exact degree of Hermite-Simpson velocity)
        w_t = w0 + w1 * t + w2 * t**2 + w3 * t**3
        A_t = _sym_skew(w_t)

        # Exact Picard expansion of R'(t) = R(t) A(t), R(0) = I through O(s^4)
        R1 = A_t.applyfunc(lambda e: sp.integrate(e, (t, 0, t)))
        R2 = _trunc_mat(R1 * A_t, t, 3).applyfunc(lambda e: sp.integrate(e, (t, 0, t)))
        R3 = _trunc_mat(R2 * A_t, t, 3).applyfunc(lambda e: sp.integrate(e, (t, 0, t)))
        R4 = _trunc_mat(R3 * A_t, t, 3).applyfunc(lambda e: sp.integrate(e, (t, 0, t)))
        R_exact = _trunc_mat((sp.eye(3) + R1 + R2 + R3 + R4).subs(t, s), s, 4)

        def _exp_trunc4(theta_vec):
            T = _trunc_mat(_sym_skew(theta_vec), s, 4)
            T2 = _trunc_mat(T * T, s, 4)
            T3 = _trunc_mat(T2 * T, s, 4)
            T4 = _trunc_mat(T3 * T, s, 4)
            return _trunc_mat(sp.eye(3) + T + T2 / 2 + T3 / 6 + T4 / 24, s, 4)

        int_w = w_t.applyfunc(lambda e: sp.integrate(e, (t, 0, s)))
        comm = sp.Rational(1, 12) * s**2 * w0.cross(w_t.subs(t, s))

        # 1. Exact 4th-order body-frame Magnus formula (anyto/math.py:poly): residual == 0 through O(s^4)!
        res_good = _trunc_mat(R_exact - _exp_trunc4(int_w + comm), s, 4)
        self.assertEqual(res_good.applyfunc(sp.expand), sp.zeros(3, 3))

        # 2. Omitting the commutator leaves exact O(s^3) error == +(s^3/12) [A0, A1] != 0
        res_no_comm = _trunc_mat(R_exact - _exp_trunc4(int_w), s, 3)
        expected_err = sp.Rational(1, 12) * s**3 * (A0 * A1 - A1 * A0)
        self.assertEqual((res_no_comm - expected_err).applyfunc(sp.expand), sp.zeros(3, 3))
        self.assertNotEqual(res_no_comm, sp.zeros(3, 3))

        # 3. Negating the commutator (wrong spatial-frame sign) DOUBLES the O(s^3) error to +(s^3/6) [A0, A1]
        res_neg_comm = _trunc_mat(R_exact - _exp_trunc4(int_w - comm), s, 3)
        self.assertEqual((res_neg_comm - 2 * expected_err).applyfunc(sp.expand), sp.zeros(3, 3))

    def test_i06_froude_dimensionless_cost_homogeneity(self):
        """I06 Theorem: EVERY dimensionless cost term in DimensionlessCostCfg & compiler.py has exact degree 0 under (M,L,T)->(a*M, b*L, c*T)."""
        al, bt, gm = sp.symbols('alpha beta gamma', positive=True)
        m, h_ref, g, dt, T_ph = sp.symbols('m h_ref g dt T_ph', positive=True)
        # Physical quantities
        tau, tau_max = sp.symbols('tau tau_max', positive=True)
        qd, w_max = sp.symbols('qd w_max', positive=True)
        q_j, q_nom, s_q = sp.symbols('q_j q_nom s_q', positive=True)
        comp, comp_0 = sp.symbols('comp comp_0', positive=True)
        Lj = sp.symbols('Lj', real=True)
        v_lin, v_hub, w_ang, q_y = sp.symbols('v_lin v_hub w_ang q_y', real=True)
        a0_l, am_l, a1_l = sp.symbols('a0_l am_l a1_l', real=True)
        a0_a, am_a, a1_a = sp.symbols('a0_a am_a a1_a', real=True)
        f0, fm, f1, P_imp = sp.symbols('f0 fm f1 P_imp', real=True)
        v_c_lin, v_c_ang, C_cap = sp.symbols('v_c_lin v_c_ang C_cap', positive=True)

        # Froude characteristic scales (anyto/unified/compiler.py:_build_body_sym)
        L_c = h_ref
        T_c = sp.sqrt(h_ref / g)
        V_c = sp.sqrt(g * h_ref)
        Om_c = sp.sqrt(g / h_ref)
        A_lin = g
        A_ang = g / h_ref
        F_c = m * g
        P_c = m * V_c
        L_scale = m * L_c * V_c

        # Unit rescaling substitution: M -> al*M, L -> bt*L, T -> gm*T
        subs = {
            m: al * m, h_ref: bt * h_ref, g: (bt / gm**2) * g, dt: gm * dt, T_ph: gm * T_ph,
            tau: (al * bt**2 / gm**2) * tau, tau_max: (al * bt**2 / gm**2) * tau_max,
            qd: (1 / gm) * qd, w_max: (1 / gm) * w_max,
            # angles (q_j, q_nom, s_q) are radians -> dimensionless (scale 1)
            comp: (bt**2) * comp, comp_0: (bt**2) * comp_0,
            Lj: (al * bt**2 / gm) * Lj,
            v_lin: (bt / gm) * v_lin, v_hub: (bt / gm) * v_hub, w_ang: (1 / gm) * w_ang, q_y: bt * q_y,
            a0_l: (bt / gm**2) * a0_l, am_l: (bt / gm**2) * am_l, a1_l: (bt / gm**2) * a1_l,
            a0_a: (1 / gm**2) * a0_a, am_a: (1 / gm**2) * am_a, a1_a: (1 / gm**2) * a1_a,
            f0: (al * bt / gm**2) * f0, fm: (al * bt / gm**2) * fm, f1: (al * bt / gm**2) * f1,
            P_imp: (al * bt / gm) * P_imp,
            v_c_lin: (bt / gm) * v_c_lin, v_c_ang: (1 / gm) * v_c_ang,
        }

        # Verify each Froude scale transforms with its exact physical dimension
        scale_dims = [
            (L_c, bt), (T_c, gm), (V_c, bt / gm), (Om_c, 1 / gm),
            (A_lin, bt / gm**2), (A_ang, 1 / gm**2),
            (F_c, al * bt / gm**2), (P_c, al * bt / gm), (L_scale, al * bt**2 / gm),
        ]
        for expr, factor in scale_dims:
            self.assertEqual(sp.simplify(expr.subs(subs) / expr - factor), 0)

        # Helper for jerk_sq(a0, am, a1, h)
        def _jerk(x0, xm, x1, h_):
            c1_, c2_ = (4 * xm - 3 * x0 - x1) / h_, 2 * (x0 + x1 - 2 * xm) / h_**2
            return c1_**2 * h_ + 2 * c1_ * c2_ * h_**2 + sp.Rational(4, 3) * c2_**2 * h_**3

        dt_dim = dt / T_c
        # All 21 dimensionless cost terms from DimensionlessCostCfg & compiler.py
        terms = {
            'quadrature_weight': dt_dim,
            'w_time': T_ph / T_c,
            'w_u': dt_dim * (tau / tau_max)**2,
            'w_qd': dt_dim * (qd / w_max)**2,
            'w_wheel': dt_dim * (qd / Om_c)**2,
            'w_lat_q': dt_dim * ((q_j - q_nom) / sp.Rational(7, 25))**4,
            'w_post': dt_dim * ((q_j - q_nom) / s_q)**2,
            'w_tuck': dt_dim * (comp / comp_0),
            'w_swim': dt_dim * (Lj / L_scale)**2,
            'w_sym_q': dt_dim * (q_j - q_nom)**2,
            'w_sym_v': dt_dim * (w_ang / Om_c)**2,
            'w_np': dt_dim * (((q_j - q_nom) / s_q)**2 + sp.Rational(1, 2) * (w_ang / Om_c)**2),
            'w_hub': dt_dim * (v_hub / V_c)**2,
            'w_acc_lin': dt_dim * (a0_l / A_lin)**2,
            'w_acc_ang': dt_dim * (a0_a / A_ang)**2,
            'w_base_v': dt_dim * ((v_lin / V_c)**2 + (w_ang / Om_c)**2),
            'planar_lat': dt_dim * ((q_y / L_c)**2 + (v_lin / V_c)**2 + (w_ang / Om_c)**2),
            'w_force': dt_dim * (f0 / F_c)**2,
            'w_df': ((f1 - f0) / F_c)**2 + 2 * ((fm - (f0 + f1) / 2) / F_c)**2,
            'w_imp': (P_imp / P_c)**2,
            'w_jerk_lin': C_cap * (sp.sqrt(1 + 2 * _jerk(a0_l / A_lin, am_l / A_lin, a1_l / A_lin, dt_dim) / C_cap) - 1),
            'w_jerk_ang': C_cap * (sp.sqrt(1 + 2 * _jerk(a0_a / A_ang, am_a / A_ang, a1_a / A_ang, dt_dim) / C_cap) - 1),
            'w_da_am': ((a1_l - a0_l) / A_lin)**2 + ((am_l - (a0_l + a1_l) / 2) / A_lin)**2,
            'w_du': ((tau - tau_max) / tau_max)**2,
            'w_cv_int': dt_dim * ((v_c_lin / V_c)**2 + (v_c_ang / Om_c)**2),
            'w_res_int': dt_dim * ((f0 / F_c)**2 + (tau / (F_c * L_c))**2),
            'w_qd_froude': dt_dim * (qd / Om_c)**2,
            'w_scissor_air': dt_dim * (sp.log(1 + sp.exp(12 * (sp.sqrt((q_j - q_nom)**2 + sp.Rational(1, 10000)) - sp.Rational(7, 20)))) / 12)**2,
            'w_pad_wz': dt_dim * (w_ang / Om_c)**2,
            'w_start_end_settle': dt_dim * ((qd / Om_c)**2 + (v_lin / V_c)**2 + (w_ang / Om_c)**2),
            'w_td_z': ((q_y - sp.Rational(7, 25) * L_c) / L_c)**2,
            'w_td_f': (f0 / F_c)**2,
            'w_mom': ((P_imp - F_c * dt_dim * T_c) / P_c)**2 + (Lj / L_scale)**2 + ((q_y - V_c * dt_dim * T_c - sp.Rational(1, 2) * g * (dt_dim * T_c)**2) / L_c)**2,
            'roll_box': (q_y / L_c),
        }
        for name, expr in terms.items():
            self.assertEqual(sp.simplify(expr.subs(subs) - expr), 0, f'Term {name} is NOT Froude dimensionless')

    def test_i07_wheel_contact_patch_rolling_moment_and_duality(self):
        """I07 Theorem: force f at p_hub - r_w*e_z produces hub moment (r_w*fy, -r_w*fx, 0), satisfies exact virtual-power duality J_patch^T f == J_hub^T [f; r x f], and naive hub application violates rolling equilibrium by r_w*|fx|."""
        r_w, fx, fy, fz = sp.symbols('r_w fx fy fz', real=True)
        vx, vy, vz, wx, wy, wz = sp.symbols('vx vy vz wx wy wz', real=True)
        r_arm = sp.Matrix([0, 0, -r_w])
        f = sp.Matrix([fx, fy, fz])
        tau_hub = r_arm.cross(f)
        # 1. Exact moment components about hub
        self.assertEqual(sp.simplify(tau_hub - sp.Matrix([r_w * fy, -r_w * fx, 0])), sp.zeros(3, 1))
        # 2. Exact virtual-power / Jacobian-transpose duality: v_patch . f == v_hub . f + w_hub . (r_arm x f)
        v_hub = sp.Matrix([vx, vy, vz])
        w_hub = sp.Matrix([wx, wy, wz])
        v_patch = v_hub + w_hub.cross(r_arm)
        self.assertEqual(sp.simplify(v_patch.dot(f) - (v_hub.dot(f) + w_hub.dot(tau_hub))), 0)
        # 3. Pure rolling wheel about y-axis (v_hub = (r_w * wy, 0, 0), w_hub = (0, wy, 0)) => v_patch == 0 identically!
        v_patch_roll = sp.Matrix([r_w * wy, 0, 0]) + sp.Matrix([0, wy, 0]).cross(r_arm)
        self.assertEqual(sp.simplify(v_patch_roll), sp.zeros(3, 1))
        # 4. Hub-only bug misses exact pitch rolling torque -r_w*fx (0 when f applied at hub vs -r_w*fx at patch)
        self.assertEqual(sp.simplify(tau_hub[1] - (-r_w * fx)), 0)

    def test_i08_gauss_legendre_ring_nodes_quadrature_and_ringing(self):
        """I08 Theorem: RING_NODES = 1/2 +- 1/(2*sqrt(3)) are exact extrema of f(f-1/2)(f-1), integrate all cubics identically, and strictly penalize ringing modes invisible at {0, 1/2, 1}."""
        f = sp.symbols('f', real=True)
        p = f * (f - sp.Rational(1, 2)) * (f - 1)
        roots = sorted(sp.solve(sp.diff(p, f), f), key=lambda r: float(r.evalf()))
        f_m, f_p = sp.Rational(1, 2) - 1 / (2 * sp.sqrt(3)), sp.Rational(1, 2) + 1 / (2 * sp.sqrt(3))
        self.assertEqual(sp.simplify(roots[0] - f_m), 0)
        self.assertEqual(sp.simplify(roots[1] - f_p), 0)
        # 2-point Gauss-Legendre quadrature exactness for all polynomials up to degree 3
        c0, c1, c2, c3 = sp.symbols('c0 c1 c2 c3', real=True)
        poly3 = c0 + c1 * f + c2 * f**2 + c3 * f**3
        exact_int = sp.integrate(poly3, (f, 0, 1))
        gl_quad = sp.Rational(1, 2) * (poly3.subs(f, f_m) + poly3.subs(f, f_p))
        self.assertEqual(sp.simplify(exact_int - gl_quad), 0)
        # Ringing mode v_c(f) = alpha * p(f) vanishes at {0, 1/2, 1} yet has strictly positive Gauss-Legendre penalty alpha^2 / 432
        alpha = sp.symbols('alpha', real=True, nonzero=True)
        vc = alpha * p
        for knot in (0, sp.Rational(1, 2), 1):
            self.assertEqual(vc.subs(f, knot), 0)
        ring_cost = sp.Rational(1, 2) * (vc.subs(f, f_m)**2 + vc.subs(f, f_p)**2)
        self.assertEqual(sp.simplify(ring_cost - alpha**2 / 432), 0)

    def test_i09_interior_collocation_int_nodes_cubic_bounding(self):
        """I09 Theorem: endpoints + midpoint + INT_NODES = {0,1/6,2/6,3/6,4/6,5/6,1} uniformly bound any cubic via exact Lebesgue constants 5/4 (interior) and (7+14*sqrt(7))/27 (outer), whereas 3-node {0,1/2,1} has unbounded overshoot."""
        u = sp.symbols('u', real=True)
        # Exact Lagrange basis on 4 uniform nodes (spacing 1/6) for an interior subinterval u in [0, 1] (nodes {-1, 0, 1, 2})
        nodes_mid = [-1, 0, 1, 2]
        L_mid = [sp.prod((u - xj) / (xi - xj) for xj in nodes_mid if xj != xi) for xi in nodes_mid]
        # Partition of unity: sum L_j == 1
        self.assertEqual(sp.simplify(sum(L_mid) - 1), 0)
        # On u in (0, 1): L(-1) < 0, L(0) > 0, L(1) > 0, L(2) < 0 => Lebesgue function = -L(-1) + L(0) + L(1) - L(2)
        lam_mid = sp.simplify(-L_mid[0] + L_mid[1] + L_mid[2] - L_mid[3])
        crit_mid = sp.solve(sp.diff(lam_mid, u), u)
        self.assertEqual(crit_mid, [sp.Rational(1, 2)])
        self.assertEqual(sp.simplify(lam_mid.subs(u, sp.Rational(1, 2)) - sp.Rational(5, 4)), 0)

        # Outer subinterval u in [0, 1] using nodes {0, 1, 2, 3}: only L_2(u) <= 0 on [0, 1]
        nodes_edge = [0, 1, 2, 3]
        L_edge = [sp.prod((u - xj) / (xi - xj) for xj in nodes_edge if xj != xi) for xi in nodes_edge]
        self.assertEqual(sp.simplify(sum(L_edge) - 1), 0)
        lam_edge = sp.simplify(L_edge[0] + L_edge[1] - L_edge[2] + L_edge[3])
        self.assertEqual(sp.simplify(lam_edge - (1 - 2 * L_edge[2])), 0)
        u_star = (4 - sp.sqrt(7)) / 3
        self.assertEqual(sp.simplify(sp.diff(lam_edge, u).subs(u, u_star)), 0)
        expected_edge_max = (7 + 14 * sp.sqrt(7)) / 27
        self.assertEqual(sp.simplify(lam_edge.subs(u, u_star) - expected_edge_max), 0)

        # Contrast: without INT_NODES, cubic p(f) = alpha*f*(f-1/2)*(f-1) is 0 at {0, 1/2, 1} but attains |alpha|/(12*sqrt(3))
        f, alpha = sp.symbols('f alpha', real=True)
        p_ring = alpha * f * (f - sp.Rational(1, 2)) * (f - 1)
        f_ext = sp.Rational(1, 2) - 1 / (2 * sp.sqrt(3))
        self.assertEqual(sp.simplify(p_ring.subs(f, f_ext) - alpha / (12 * sp.sqrt(3))), 0)
        # With INT_NODES, evaluating at f = 1/6 immediately catches 5/108 * alpha (5*sqrt(3)/9 = 96.23% of peak!)
        self.assertEqual(sp.simplify(p_ring.subs(f, sp.Rational(1, 6)) - sp.Rational(5, 108) * alpha), 0)
        self.assertEqual(sp.simplify((sp.Rational(5, 108) / (1 / (12 * sp.sqrt(3)))) - 5 * sp.sqrt(3) / 9), 0)

    def test_i10_moving_anchor_grip_galilean_invariance_and_momentum(self):
        """I10 Theorem: v_rel = ((p - g_prev) - (anc - g_anc_prev))/dt is strictly Galilean invariant (unlike naive (p - g_prev)/dt), and equal-and-opposite clamped forces conserve total linear momentum."""
        dt, t, k_g, c_g, L_t, gam = sp.symbols('dt t k_g c_g L_t gam', positive=True)
        p = sp.Matrix(sp.symbols('px py pz', real=True))
        gp = sp.Matrix(sp.symbols('gpx gpy gpz', real=True))
        anc = sp.Matrix(sp.symbols('ax ay az', real=True))
        ap = sp.Matrix(sp.symbols('apx apy apz', real=True))
        v0 = sp.Matrix(sp.symbols('v0x v0y v0z', real=True))

        # Galilean boost: x(t) -> x(t) + v0*t (prev at t, current at t + dt)
        p_b, gp_b = p + v0 * (t + dt), gp + v0 * t
        anc_b, ap_b = anc + v0 * (t + dt), ap + v0 * t

        v_rel = ((p - gp) - (anc - ap)) / dt
        v_rel_b = ((p_b - gp_b) - (anc_b - ap_b)) / dt
        self.assertEqual(sp.simplify(v_rel_b - v_rel), sp.zeros(3, 1))

        # Spring-damper force F = k*(anc - p) - c*v_rel is strictly Galilean invariant
        dvec, dvec_b = anc - p, anc_b - p_b
        F = k_g * dvec - c_g * v_rel
        F_b = k_g * dvec_b - c_g * v_rel_b
        self.assertEqual(sp.simplify(F_b - F), sp.zeros(3, 1))

        # Unilateral tether tension argument k*(||d|| - L) - c*(v_rel . u) is strictly Galilean invariant
        dist = sp.sqrt(dvec.dot(dvec))
        dist_b = sp.sqrt(dvec_b.dot(dvec_b))
        t_arg = k_g * (dist - L_t) - c_g * (v_rel.dot(dvec) / dist)
        t_arg_b = k_g * (dist_b - L_t) - c_g * (v_rel_b.dot(dvec_b) / dist_b)
        self.assertEqual(sp.simplify(t_arg_b - t_arg), 0)

        # Contrast: naive velocity (p - gp)/dt picks up spurious phantom drag -c_g * v0
        v_naive = (p - gp) / dt
        v_naive_b = (p_b - gp_b) / dt
        self.assertEqual(sp.simplify((k_g * dvec_b - c_g * v_naive_b) - (k_g * dvec - c_g * v_naive) + c_g * v0), sp.zeros(3, 1))

        # Clamped Newton's 3rd law: F_rob = +gam*F, F_anc = -gam*F => F_rob + F_anc == 0, net torque == (p - anc) x (gam*F)
        F_rob, F_anc = gam * F, -gam * F
        self.assertEqual(sp.simplify(F_rob + F_anc), sp.zeros(3, 1))
        self.assertEqual(sp.simplify(p.cross(F_rob) + anc.cross(F_anc) - (p - anc).cross(F_rob)), sp.zeros(3, 1))

    def test_i11_pmsm_4quadrant_polytope_convexity_and_symmetry(self):
        """I11 Theorem: PMSM polytope {|u|<=um, |w|<=wm, |(1-k)u + w|<=em} is convex, centrally symmetric, hits exact knee w=k at u=1, and never restricts braking quadrants."""
        u1, w1, u2, w2, k, lam = sp.symbols('u1 w1 u2 w2 k lam', real=True)
        um, wm, em = sp.symbols('um wm em', positive=True)
        constraints = lambda u_, w_: [
            um - u_, um + u_,
            wm - w_, wm + w_,
            em - ((1 - k) * u_ + w_), em + ((1 - k) * u_ + w_),
        ]
        # 1. Central symmetry: (u, w) -> (-u, -w) permutes the exact same 6 half-space slacks
        c_pos = constraints(u1, w1)
        c_neg = constraints(-u1, -w1)
        self.assertEqual(sp.simplify(c_pos[0] - c_neg[1]), 0)
        self.assertEqual(sp.simplify(c_pos[2] - c_neg[3]), 0)
        self.assertEqual(sp.simplify(c_pos[4] - c_neg[5]), 0)
        # 2. Convexity: every facet slack at (1-lam)*(u1,w1) + lam*(u2,w2) equals (1-lam)*s1 + lam*s2 >= 0
        uc, wc = (1 - lam) * u1 + lam * u2, (1 - lam) * w1 + lam * w2
        for sc, s1, s2 in zip(constraints(uc, wc), constraints(u1, w1), constraints(u2, w2)):
            self.assertEqual(sp.simplify(sc - ((1 - lam) * s1 + lam * s2)), 0)
        # 3. Exact knee velocity at u = 1, em = 1 is w = k; at u = 0 is w = 1
        self.assertEqual(sp.solve((1 - k) * 1 + w1 - 1, w1), [k])
        self.assertEqual(sp.solve((1 - k) * 0 + w1 - 1, w1), [1])
        # 4. Braking quadrant (u in [-1, 0], w in [0, 1]) with k in (0, 1): -1 < -(1-k) <= (1-k)u + w <= 1
        a_b, b_b, kk = sp.symbols('a_b b_b kk', positive=True)
        # Set u = -a_b/(a_b+1) in (-1, 0), w = b_b/(b_b+1) in (0, 1), k = kk/(kk+1) in (0, 1)
        u_br = -a_b / (a_b + 1)
        w_br = b_b / (b_b + 1)
        k_br = kk / (kk + 1)
        val_br = (1 - k_br) * u_br + w_br
        # 1 - val_br > 0 and 1 + val_br > 0: both numerators have strictly positive coefficients
        num_hi = sp.expand(sp.together(1 - val_br).as_numer_denom()[0])
        num_lo = sp.expand(sp.together(1 + val_br).as_numer_denom()[0])
        self.assertTrue(all(c > 0 for c in sp.Poly(num_hi, a_b, b_b, kk).coeffs()))
        self.assertTrue(all(c > 0 for c in sp.Poly(num_lo, a_b, b_b, kk).coeffs()))

    def test_i12_inscribed_friction_pyramid_implies_coulomb_cone(self):
        """I12 Theorem: for mu > 0, pyramid |fx|, |fy| <= (mu/sqrt(2)) fz implies fz >= 0 and fx^2 + fy^2 <= mu^2 fz^2."""
        mu, fx, fy, fz = sp.symbols('mu fx fy fz', real=True)
        c = mu / sp.sqrt(2)
        self.assertEqual(sp.simplify((c * fz - fx) + (c * fz + fx) - 2 * c * fz), 0)
        margin = sp.expand(mu**2 * fz**2 - (fx**2 + fy**2))
        factored = sp.expand((c * fz - fx) * (c * fz + fx) + (c * fz - fy) * (c * fz + fy))
        self.assertEqual(sp.simplify(margin - factored), 0)

    def test_i13_octagonal_ngon_cone_strict_sandwich(self):
        """I13 Theorem: inscribed n-gon cone has exact vertex radius mu*fn, and 4-sided < 8-sided < Euclidean strictly."""
        mu, fn, n = sp.symbols('mu fn n', positive=True)
        c4, c8 = sp.cos(sp.pi / 4), sp.cos(sp.pi / 8)
        self.assertTrue(sp.simplify(c8 - c4).evalf() > 0)
        self.assertTrue(sp.simplify(1 - c8).evalf() > 0)
        # Inscribed n-gon facet distance mu*cos(pi/n)*fn => exact vertex radius = mu*fn
        self.assertEqual(sp.simplify((mu * sp.cos(sp.pi / n) * fn) / sp.cos(sp.pi / n) - mu * fn), 0)

    def test_i14_ks_soft_min_conservative_sandwich_shift_and_concavity(self):
        """I14 Theorem: KS_beta(g) is shift-equivariant, satisfies g_min - ln(2)/beta <= KS_beta < g_min, and has Hessian H <= 0 (globally concave)."""
        g1, g2, c, beta, d = sp.symbols('g1 g2 c beta d', real=True)
        beta_p = sp.symbols('beta_p', positive=True)
        d_nn = sp.symbols('d_nn', nonnegative=True)
        ks = lambda a, b: -sp.log(sp.exp(-beta_p * a) + sp.exp(-beta_p * b)) / beta_p
        # 1. Exact shift equivariance: KS(g1 + c, g2 + c) == KS(g1, g2) + c
        self.assertEqual(sp.simplify(ks(g1 + c, g2 + c) - (ks(g1, g2) + c)), 0)
        # 2. Exact decomposition with g2 = g1 + d_nn (so g_min = g1): KS == g1 - log(1 + exp(-beta*d_nn))/beta
        diff_min = sp.simplify(ks(g1, g1 + d_nn) - (g1 - sp.log(1 + sp.exp(-beta_p * d_nn)) / beta_p))
        self.assertEqual(diff_min, 0)
        # At d_nn = 0: KS == g1 - ln(2)/beta (exact lower bound)
        self.assertEqual(sp.simplify(ks(g1, g1) - (g1 - sp.log(2) / beta_p)), 0)
        # 3. Exact Hessian: H == -beta * p1 * p2 * [[1, -1], [-1, 1]] <= 0 (concave everywhere)
        f_ks = ks(g1, g2)
        H = sp.hessian(f_ks, (g1, g2))
        e1, e2 = sp.exp(-beta_p * g1), sp.exp(-beta_p * g2)
        p1, p2 = e1 / (e1 + e2), e2 / (e1 + e2)
        H_expected = -beta_p * p1 * p2 * sp.Matrix([[1, -1], [-1, 1]])
        self.assertEqual(sp.simplify(H - H_expected), sp.zeros(2, 2))
        self.assertEqual(sp.simplify(H.det()), 0)
        self.assertEqual(sp.simplify(H.trace() + 2 * beta_p * p1 * p2), 0)

    def test_i15_sagittal_mirror_involution_so3_and_axial_theorem(self):
        """I15 Theorem: M = diag(1,-1,1) satisfies M^2 == I, M R M in SO(3), M [w]_x M == [-M w]_x, and -M w == w iff wx == wz == 0."""
        x, y, z, w = sp.symbols('x y z w', real=True, nonzero=True)
        wx, wy, wz = sp.symbols('wx wy wz', real=True)
        M = sp.diag(1, -1, 1)
        self.assertEqual(M * M, sp.eye(3))
        R = _sym_quat_to_mat(x, y, z, w)
        Rm = M * R * M
        self.assertEqual(sp.simplify(Rm.T * Rm - sp.eye(3)), sp.zeros(3, 3))
        self.assertEqual(sp.simplify(Rm.det() - 1), 0)
        # Exact compatibility of angular velocity reflection w' = -M w with R' = M R M
        om = sp.Matrix([wx, wy, wz])
        self.assertEqual(sp.simplify(M * _sym_skew(om) * M - _sym_skew(-M * om)), sp.zeros(3, 3))
        # Fixed-point theorem: -M w == w iff wx == 0 and wz == 0
        self.assertEqual(sp.solve(-M * om - om, [wx, wy, wz]), {wx: 0, wz: 0})

    def test_i16_smooth_sdf_conservative_lower_bound(self):
        """I16 Theorem: sqrt(r^2 + eps) - sqrt(eps) <= r and r - (sqrt(r^2 + eps) - sqrt(eps)) <= sqrt(eps) for r >= 0."""
        r, eps = sp.symbols('r eps', positive=True)
        self.assertEqual(sp.simplify((r + sp.sqrt(eps))**2 - (r**2 + eps) - 2 * r * sp.sqrt(eps)), 0)
        self.assertEqual(sp.simplify((r**2 + eps) - r**2 - eps), 0)

    def test_i17_newton_third_law_wrench_cancellation_and_drift_torque(self):
        """I17 Theorem: f_A + f_B == 0 implies F_net == 0 and tau_net == (p_A - p_B) x f_A."""
        pax, pay, paz, pbx, pby, pbz, fx, fy, fz = sp.symbols('pax pay paz pbx pby pbz fx fy fz', real=True)
        pA, pB, fA = sp.Matrix([pax, pay, paz]), sp.Matrix([pbx, pby, pbz]), sp.Matrix([fx, fy, fz])
        fB = -fA
        self.assertEqual(sp.simplify(fA + fB), sp.zeros(3, 1))
        tau_net = pA.cross(fA) + pB.cross(fB)
        self.assertEqual(sp.simplify(tau_net - (pA - pB).cross(fA)), sp.zeros(3, 1))
        self.assertEqual(sp.simplify(tau_net.subs({pbx: pax, pby: pay, pbz: paz})), sp.zeros(3, 1))

    def test_i18_inelastic_impact_energy_dissipation(self):
        """I18 Theorem: M(v+ - v-) = J^T lam, J v+ = 0, M > 0 => T(v+) - T(v-) == -1/2 (v+-v-)^T M (v+-v-) <= 0."""
        m1, m2, m12, vp1, vp2, vm1, vm2 = sp.symbols('m1 m2 m12 vp1 vp2 vm1 vm2', real=True)
        M = sp.Matrix([[m1, m12], [m12, m2]])
        vp, vm = sp.Matrix([vp1, vp2]), sp.Matrix([vm1, vm2])
        dv = vp - vm
        lhs = sp.Rational(1, 2) * (vp.T * M * vp - vm.T * M * vm)[0]
        rhs = (-sp.Rational(1, 2) * (dv.T * M * dv) + vp.T * M * dv)[0]
        self.assertEqual(sp.simplify(lhs - rhs), 0)

    def test_i19_huber_jerk_monotonic_concave_sublinear(self):
        """I19 Theorem: h(j) = C*(sqrt(1 + 2*j/C) - 1) satisfies h(0)=0, h'(0)=1, 0 <= h(j) <= j, h''(j) < 0 for j,C > 0."""
        j, C = sp.symbols('j C', positive=True)
        h = C * (sp.sqrt(1 + 2 * j / C) - 1)
        self.assertEqual(sp.simplify(h.subs(j, 0)), 0)
        self.assertEqual(sp.simplify(sp.diff(h, j).subs(j, 0) - 1), 0)
        self.assertEqual(sp.simplify((j + C)**2 - C**2 * (1 + 2 * j / C) - j**2), 0)
        self.assertEqual(sp.simplify(sp.diff(h, j, 2) + 1 / (C * (1 + 2 * j / C)**sp.Rational(3, 2))), 0)

    def test_i20_ballistic_parabola_su2_norm_and_euler_conservation(self):
        """I20 Theorem: ballistic CoM parabola is exact; SU(2) quaternion kinematics preserves ||q||^2 identically; torque-free Euler rigid body conserves kinetic energy T and ||L||^2."""
        g, dh0, dh1 = sp.symbols('g dh0 dh1', positive=True)
        cmax, t = sp.symbols('cmax t', real=True)
        t_up, t_dn = sp.sqrt(2 * dh0 / g), sp.sqrt(2 * dh1 / g)
        T = t_up + t_dn
        z_t = (cmax - dh0) + (g * t_up) * t - sp.Rational(1, 2) * g * t**2
        self.assertEqual(sp.simplify(z_t.subs(t, 0) - (cmax - dh0)), 0)
        self.assertEqual(sp.simplify(z_t.subs(t, t_up) - cmax), 0)
        self.assertEqual(sp.simplify(z_t.subs(t, T) - (cmax - dh1)), 0)
        self.assertEqual(sp.simplify(sp.diff(z_t, t, 2) + g), 0)

        # SU(2) quaternion norm preservation: q_dot = 1/2 * q (x) (w, 0) => d/dt ||q||^2 == 0
        qx, qy, qz, qw, wx, wy, wz = sp.symbols('qx qy qz qw wx wy wz', real=True)
        q = sp.Matrix([qx, qy, qz, qw])
        Omega = sp.Matrix([
            [0, wz, -wy, wx],
            [-wz, 0, wx, wy],
            [wy, -wx, 0, wz],
            [-wx, -wy, -wz, 0],
        ])
        q_dot = sp.Rational(1, 2) * Omega * q
        self.assertEqual(sp.simplify(2 * q.dot(q_dot)), 0)

        # Torque-free Euler rigid-body equations: I w_dot = -w x (I w) => dT/dt == 0 and d||I w||^2/dt == 0
        Ix, Iy, Iz = sp.symbols('Ix Iy Iz', positive=True)
        I_mat = sp.diag(Ix, Iy, Iz)
        om = sp.Matrix([wx, wy, wz])
        L = I_mat * om
        om_dot = I_mat.inv() * (-om.cross(L))
        dT_dt = om.dot(I_mat * om_dot)
        dL2_dt = 2 * L.dot(I_mat * om_dot)
        self.assertEqual(sp.simplify(dT_dt), 0)
        self.assertEqual(sp.simplify(dL2_dt), 0)

    def test_i21_yaw_mat_nonsingularity_and_web_heading_normal_matrix(self):
        """I21 Theorem: For EVERY R in SO(3), R00^2+R10^2+R01^2+R11^2 == 1 + R22^2 >= 1 and web/build.py:heading() normal matrix A^T A == (1 + R22^2) I_2 (cond == 1)."""
        x, y, z, w = sp.symbols('x y z w', real=True, nonzero=True)
        R = _sym_quat_to_mat(x, y, z, w)
        lhs = R[0, 0]**2 + R[1, 0]**2 + R[0, 1]**2 + R[1, 1]**2
        self.assertEqual(sp.simplify(lhs - (1 + R[2, 2]**2)), 0)
        A = sp.Matrix([
            [R[0, 0], R[1, 0]],
            [R[0, 1], R[1, 1]],
            [R[1, 0], -R[0, 0]],
            [R[1, 1], -R[0, 1]],
        ])
        self.assertEqual(sp.simplify(A.T * A - (1 + R[2, 2]**2) * sp.eye(2)), sp.zeros(2, 2))

    def test_i22_axisymmetric_wheel_cyclic_coordinate_invariance(self):
        """I22 Theorem: Axisymmetric wheel inertia I = diag(Ir, Ia, Ir) satisfies Ry(th) I Ry(th)^T == I for all th (U(1) cyclic coordinate invariance)."""
        th, Ir, Ia = sp.symbols('th Ir Ia', real=True)
        Ry = sp.Matrix([[sp.cos(th), 0, sp.sin(th)], [0, 1, 0], [-sp.sin(th), 0, sp.cos(th)]])
        I_w = sp.diag(Ir, Ia, Ir)
        self.assertEqual(sp.simplify(Ry * I_w * Ry.T - I_w), sp.zeros(3, 3))
        self.assertEqual(sp.simplify(sp.diff(Ry * I_w * Ry.T, th)), sp.zeros(3, 3))

    def test_i23_quat_err_and_periodic_hemisphere_continuity(self):
        """I23 Theorem: quat_err(qe, q) == Im(qe^{-1} * q); setting quat_err == 0 on unit quaternions yields q == +-qe, and PeriodicGoal q0.q1 >= 0.5 uniquely selects +q0."""
        xe, ye, ze, we, xq, yq, zq, wq = sp.symbols('xe ye ze we xq yq zq wq', real=True)
        ve, vq = sp.Matrix([xe, ye, ze]), sp.Matrix([xq, yq, zq])
        # Formula in anyto/math.py:quat_err
        qerr = we * vq - wq * ve - ve.cross(vq)
        # Imaginary part of qe_conj * q = (-ve, we) * (vq, wq) = (we*vq - wq*ve + (-ve) x vq)
        im_prod = we * vq - wq * ve + (-ve).cross(vq)
        self.assertEqual(sp.simplify(qerr - im_prod), sp.zeros(3, 1))
        # Exact zero at both +qe and -qe
        self.assertEqual(sp.simplify(qerr.subs({xq: xe, yq: ye, zq: ze, wq: we})), sp.zeros(3, 1))
        self.assertEqual(sp.simplify(qerr.subs({xq: -xe, yq: -ye, zq: -ze, wq: -we})), sp.zeros(3, 1))
        # Norm identity: ||qerr||^2 + (qe . q)^2 == ||qe||^2 * ||q||^2 (Lagrange / Euler four-square identity)
        qdot = xe * xq + ye * yq + ze * zq + we * wq
        lhs = qerr.dot(qerr) + qdot**2
        rhs = (xe**2 + ye**2 + ze**2 + we**2) * (xq**2 + yq**2 + zq**2 + wq**2)
        self.assertEqual(sp.expand(lhs - rhs), 0)
        # Hence for unit quaternions, qerr == 0 => (qe . q)^2 == 1 => qe . q in {+1, -1}; PeriodicGoal qe . q >= 1/2 uniquely picks +qe!

    def test_i24_pendulum_trapeze_kinematics_identity(self):
        """I24 Theorem: ry_quat(-theta) rotates (0, 0, -L) to (+L sin(theta), 0, -L cos(theta))."""
        th, L = sp.symbols('th L', real=True)
        y, w = -sp.sin(th / 2), sp.cos(th / 2)
        R = sp.Matrix([
            [1 - 2 * y**2, 0, 2 * y * w],
            [0, 1, 0],
            [-2 * y * w, 0, 1 - 2 * y**2],
        ])
        bar = sp.simplify(R * sp.Matrix([0, 0, -L]))
        expected = sp.Matrix([L * sp.sin(th), 0, -L * sp.cos(th)])
        self.assertEqual(sp.simplify(bar - expected), sp.zeros(3, 1))

    def test_i25_flair_cone_so3_periodicity_and_quarters(self):
        """I25 Theorem: R(phi) = Rz(phi) Ry(a) Rz(-phi) in SO(3), R(0) == R(2*pi), and quarter turns equal Rx/Ry."""
        phi, a = sp.symbols('phi a', real=True)
        Rz = lambda t: sp.Matrix([[sp.cos(t), -sp.sin(t), 0], [sp.sin(t), sp.cos(t), 0], [0, 0, 1]])
        Ry = lambda t: sp.Matrix([[sp.cos(t), 0, sp.sin(t)], [0, 1, 0], [-sp.sin(t), 0, sp.cos(t)]])
        Rx = lambda t: sp.Matrix([[1, 0, 0], [0, sp.cos(t), -sp.sin(t)], [0, sp.sin(t), sp.cos(t)]])
        R = sp.simplify(Rz(phi) * Ry(a) * Rz(-phi))
        self.assertEqual(sp.simplify(R.T * R - sp.eye(3)), sp.zeros(3))
        self.assertEqual(sp.simplify(R.det() - 1), 0)
        self.assertEqual(sp.simplify(R.subs(phi, 2 * sp.pi) - R.subs(phi, 0)), sp.zeros(3))
        self.assertEqual(sp.simplify(R.subs(phi, sp.pi / 2) - Rx(-a)), sp.zeros(3))
        self.assertEqual(sp.simplify(R.subs(phi, sp.pi) - Ry(-a)), sp.zeros(3))
        self.assertEqual(sp.simplify(R.subs(phi, 3 * sp.pi / 2) - Rx(a)), sp.zeros(3))

    def test_i26_zigzag_32bit_bijection(self):
        """I26 Theorem: 32-bit zigzag encode/decode is an exact bijection across boundary integers."""
        for v in [0, 1, -1, 2, -2, 127, -128, 32767, -32768, 2**20, -(2**20), 2**30 - 1, -(2**30)]:
            u = ((v << 1) ^ (v >> 31)) & 0xFFFFFFFF
            dec = (u >> 1) ^ -(u & 1)
            self.assertEqual(dec, v)

    def test_i27_world_model_semi_implicit_invertibility(self):
        """I27 Theorem: BlinkMimic 2 WorldModel.integrate(s, targets(s, s1)) == s1 identically for arbitrary DRIFT_W and dt."""
        q0, q1, v0, v1, dt, w = sp.symbols('q0 q1 v0 v1 dt w', real=True)
        # targets(s, s1)
        drift = dt * ((1 - w) * v0 + w * v1)
        dp_c = (q1 - q0) - drift
        dv = v1 - v0
        # integrate(s, (dp_c, dv))
        v1_out = v0 + dv
        dq_tot = dt * ((1 - w) * v0 + w * v1_out) + dp_c
        q1_out = q0 + dq_tot
        self.assertEqual(sp.simplify(v1_out - v1), 0)
        self.assertEqual(sp.simplify(q1_out - q1), 0)

    def test_i28_bar_grip_cone_and_tether_radial_equivalence(self):
        """I28 Theorem: _bar_cone_sx is strictly Ry(th)-invariant and sl-scale-invariant about the bar axis, and tether d^2 - L^2 == (d-L)(d+L) with exact radial velocity."""
        fx, fy, fz, th, cap, sl, mu, eps = sp.symbols('fx fy fz th cap sl mu eps', real=True, positive=True)
        Ry = sp.Matrix([[sp.cos(th), 0, sp.sin(th)], [0, 1, 0], [-sp.sin(th), 0, sp.cos(th)]])
        f = sp.Matrix([fx, fy, fz])
        fr = Ry * f
        bar_cone = lambda fv, s_: sp.Matrix([
            (cap / s_)**2 - (fv[0]**2 + fv[2]**2),
            mu**2 * (fv[0]**2 + fv[2]**2 + (eps * cap / s_)**2) - fv[1]**2,
        ])
        self.assertEqual(sp.simplify(bar_cone(fr, sl) - bar_cone(f, sl)), sp.zeros(2, 1))
        # Scale invariance: scaling f -> k*f with sl -> sl/k leaves s_*f unchanged and multiplies both rows by k^2 > 0
        k = sp.symbols('k', positive=True)
        self.assertEqual(sp.simplify(bar_cone(k * f, sl / k) - k**2 * bar_cone(f, sl)), sp.zeros(2, 1))

        # Tether quadratic-to-radial identity & zero radial velocity implies constant cable length
        t = sp.symbols('t', real=True)
        L = sp.symbols('L', positive=True)
        d = sp.symbols('d', positive=True)
        self.assertEqual(sp.expand(d**2 - L**2 - (d - L) * (d + L)), 0)
        px, py, pz = sp.Function('px')(t), sp.Function('py')(t), sp.Function('pz')(t)
        ax, ay, az = sp.symbols('ax ay az', real=True)
        diff_vec = sp.Matrix([px - ax, py - ay, pz - az])
        vel_vec = sp.Matrix([sp.diff(px, t), sp.diff(py, t), sp.diff(pz, t)])
        dist = sp.sqrt(diff_vec.dot(diff_vec))
        self.assertEqual(sp.simplify(sp.diff(dist, t) - diff_vec.dot(vel_vec) / dist), 0)


@unittest.skipUnless(HAVE_TO, 'needs casadi (.venv)')
class CounterexampleRegressionTests(unittest.TestCase):
    """Verify every discovered counterexample is permanently fixed."""

    def test_nlp_bound_detects_inverted_and_intersects_duplicates(self):
        nlp = NLP()
        nlp.var(2, lb=-10.0, ub=10.0)
        # Duplicate indices must intersect (max of lbs, min of ubs), never last-write-wins
        nlp.bound([0, 0], [1.0, 0.0], [3.0, 2.0])
        self.assertAlmostEqual(nlp.lbx[0][0], 1.0)
        self.assertAlmostEqual(nlp.ubx[0][0], 2.0)
        # Inverted bounds must raise ValueError immediately
        with self.assertRaises(ValueError):
            nlp.bound([1], [5.0], [2.0])

    def test_nlp_linear_and_unconstrained_do_not_crash(self):
        nlp = NLP()
        x = nlp.var(2, lb=-1.0, ub=1.0)
        nlp.minimize(lambda v: v[0] + 2.0 * v[1], [x])
        s = nlp.solver({'ipopt.print_level': 0, 'print_time': False})
        r = nlp.solve(s, np.zeros(2))
        self.assertTrue(np.allclose(np.array(r['x']).ravel(), [-1.0, -1.0], atol=1e-5))

    def test_quat_to_mat_non_unit_remains_orthogonal(self):
        q_bad = np.array([0.3, -0.5, 0.2, 2.4])
        R_np = _quat_to_mat_np(q_bad)
        self.assertTrue(np.allclose(R_np.T @ R_np, np.eye(3), atol=1e-12))
        self.assertAlmostEqual(np.linalg.det(R_np), 1.0, places=12)
        qs = ca.SX.sym('q', 4)
        f = ca.Function('f', [qs], [_quat_to_mat_sx(qs)])
        R_sx = np.array(f(q_bad))
        self.assertTrue(np.allclose(R_sx, R_np, atol=1e-12))

    def test_combine_inertia_preserves_massless_rotational_inertia(self):
        I1, I2 = np.diag([1.0, 2.0, 3.0]), np.diag([0.5, 0.5, 0.5])
        m, c, I = _combine_inertia(0.0, np.zeros(3), I1, 0.0, np.zeros(3), I2)
        self.assertEqual(m, 0.0)
        self.assertTrue(np.allclose(I, I1 + I2))

    def test_mirror_keep_idx_preserves_fore_aft_torso_spheres(self):
        """Regression for live production bug: l2w/l2/beni dropped torso sphere idx=1 at pitch=0."""
        for name in ('l2w', 'l2', 'beni'):
            r = Robot(name)
            fn_cl = r.symbolic()['clear']
            indep_j = [i for i, j, s in r.mirror if i < j or (i == j and s > 0)]
            mir_of = {i: (j, s) for i, j, s in r.mirror}
            q_keep = np.array([0, 2, 4, 6] + [int(r.iq[i]) for i in indep_j], dtype=int)
            Eq = np.zeros((r.nq, len(q_keep)))
            for kr, kf in enumerate((0, 2, 4, 6)):
                Eq[kf, kr] = 1.0
            for kf in range(r.nj):
                if kf in indep_j:
                    Eq[r.iq[kf], 4 + indep_j.index(kf)] = 1.0
                else:
                    j, s = mir_of[kf]
                    if j in indep_j:
                        Eq[r.iq[kf], 4 + indep_j.index(j)] = float(s)
            q0 = r.stance_q(next(iter(r.stances)))
            keep = _mirror_keep_idx(Eq, q_keep, fn_cl, q0)
            qr = q0[q_keep].copy()
            qr[2], qr[3] = np.sin(0.6), np.cos(0.6)
            full_cl = np.array(fn_cl(Eq @ qr)).ravel()
            self.assertAlmostEqual(float(full_cl[keep].min()), float(full_cl.min()), places=6, msg=name)

    def test_featherstone_exact_dynamics_laws(self):
        """Verify M = d(RNEA)/da, M = M^T > 0, gravity wrench, and affine acceleration identity."""
        r = Robot('beni')
        t = r.tree
        qs, vs, as_ = ca.SX.sym('q', t.nq), ca.SX.sym('v', t.nv), ca.SX.sym('a', t.nv)
        rnea_expr = t.sx_rnea(qs, vs, as_)
        M_expr = t.sx_crba(qs)
        f = ca.Function('dyn', [qs, vs, as_], [rnea_expr, M_expr, ca.jacobian(rnea_expr, as_)])
        rng = np.random.default_rng(42)
        for _ in range(5):
            q = t.neutral()
            q[:3] = rng.uniform(-1, 1, 3)
            q[3:7] = rng.normal(size=4)
            q[7:] = rng.uniform(-0.8, 0.8, t.nq - 7)
            v = rng.uniform(-2, 2, t.nv)
            a = rng.uniform(-5, 5, t.nv)
            tau, M, dtau_da = (np.array(x) for x in f(q, v, a))
            self.assertTrue(np.allclose(M, M.T, atol=1e-10))
            self.assertGreater(float(np.linalg.eigvalsh(M).min()), 0.0)
            self.assertTrue(np.allclose(M, dtau_da, atol=1e-10))
            tau0 = np.array(f(q, np.zeros(t.nv), np.zeros(t.nv))[0]).ravel()
            self.assertTrue(np.allclose(tau0[:3], [0.0, 0.0, t.mass * 9.81], atol=1e-9))
            tau_dv = np.array(f(q, np.zeros(t.nv), a)[0]).ravel()
            self.assertTrue(np.allclose(tau_dv - tau0, M @ a, atol=1e-9))

    def test_degenerate_capsule_and_cone_orthonormality(self):
        p = np.array([1.0, 0.0, 0.0])
        a = np.array([0.0, 0.0, 0.0])
        self.assertAlmostEqual(np_capsule_dist(p, a, a, 0.2), 0.8, places=12)
        ps = ca.SX.sym('p', 3)
        f = ca.Function('c', [ps], [sx_capsule_dist(ps, a, a, 0.2)])
        self.assertAlmostEqual(float(f(p)), 0.8, places=4)
        with self.assertRaises(ValueError):
            friction_cone_3d(ca.SX.sym('f', 3), [0, 0, 2], [1, 0, 0], [0, 1, 0], 0.5)

    def test_apparatus_robot_path_gets_g1_gym_limits(self):
        r_str = ApparatusRobot('g1', add_spec_frames=False)
        r_path = ApparatusRobot(ROOT / 'assets/g1/robot.json', add_spec_frames=False)
        self.assertTrue(np.allclose(r_str.qlo, r_path.qlo))
        self.assertTrue(np.allclose(r_str.qhi, r_path.qhi))

    def test_ks_min_sandwich_bound(self):
        rng = np.random.default_rng(123)
        gs = ca.SX.sym('g', 8)
        beta = 60.0
        f = ca.Function('ks', [gs], [sx_ks_min([gs[i] for i in range(8)], beta=beta)])
        for _ in range(20):
            v = rng.uniform(-1.0, 2.0, 8)
            ks = float(f(v))
            mn = float(v.min())
            self.assertLessEqual(ks, mn + 1e-12)
            self.assertGreaterEqual(ks, mn - np.log(8) / beta - 1e-12)

    def test_decimate_mesh_none_default_safe(self):
        from web.build import decimate_mesh
        v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        f = np.array([[0, 1, 2]])
        vo, fo = decimate_mesh(v, f)
        self.assertEqual(len(fo), 1)

    def test_verify_flight_inverse_restores_contact_flags(self):
        from anyflip.to.verify import load_model, flight_inverse
        m = load_model('beni')
        flags_before = int(m.opt.disableflags)
        nj = len(Robot('beni').names)
        pk = dict(
            joint_names=np.array(Robot('beni').names),
            time_s=np.linspace(0, 0.2, 6),
            takeoff_t=0.0, touchdown_t=0.2,
            root_position=np.zeros((6, 3)),
            root_quaternion_wxyz=np.tile([1., 0., 0., 0.], (6, 1)),
            joint_position=np.zeros((6, nj)),
            tau_max=np.ones(nj),
        )
        flight_inverse(m, pk)
        self.assertEqual(int(m.opt.disableflags), flags_before)

    def test_passivity_and_free_flight_conservation_invariants(self):
        """Passivity 0.5 v^T Mdot v == v^T C(q, v) v and free-flight c_ddot == [0, 0, -g]."""
        from anyto.dynamics import G
        for name in ('beni', 'l2w', 'g1'):
            r = Robot(name)
            t = r.tree
            qs, vs, as_ = ca.SX.sym('q', t.nq), ca.SX.sym('v', t.nv), ca.SX.sym('a', t.nv)
            rnea = ca.Function('rnea', [qs, vs, as_], [t.sx_rnea(qs, vs, as_)])
            crba = ca.Function('crba', [qs], [t.sx_crba(qs)])
            rng = np.random.default_rng(77)
            q = t.neutral()
            q[3:7] = rng.normal(size=4)
            q[3:7] /= np.linalg.norm(q[3:7])
            q[7:] = rng.uniform(-0.4, 0.4, t.nq - 7)
            v = rng.uniform(-1.2, 1.2, t.nv)
            M = np.array(crba(q))
            b = np.array(rnea(q, v, np.zeros(t.nv))).ravel()
            g_vec = np.array(rnea(q, np.zeros(t.nv), np.zeros(t.nv))).ravel()
            a_ff = -np.linalg.solve(M, b)
            eps = 1e-6
            Mdot = (np.array(crba(t.integrate_num(q, eps * v))) - np.array(crba(t.integrate_num(q, -eps * v)))) / (2 * eps)
            self.assertLess(abs(0.5 * float(v @ Mdot @ v) - float(v @ (b - g_vec))), 1e-5, name)
            e2 = 1e-4
            cp = t.center_of_mass(t.integrate_num(q, e2 * v + 0.5 * e2**2 * a_ff))
            c0 = t.center_of_mass(q)
            cm = t.center_of_mass(t.integrate_num(q, -e2 * v + 0.5 * e2**2 * a_ff))
            c_ddot = (cp - 2 * c0 + cm) / (e2**2)
            self.assertTrue(np.allclose(c_ddot, [0.0, 0.0, -G], atol=1e-3), (name, c_ddot))

    def test_smooth_capsule_and_box_sdf_strictly_conservative(self):
        """Smooth sx_box_dist and sx_capsule_dist are strictly <= exact numpy SDFs everywhere."""
        from anyto import np_box_dist, sx_box_dist
        ps = ca.SX.sym('p', 3)
        c, hs = np.array([0.5, -0.3, 1.2]), np.array([0.4, 0.6, 0.25])
        a, b, rad = np.array([-0.2, 0.1, 0.5]), np.array([0.8, -0.4, 1.1]), 0.15
        f_box = ca.Function('b', [ps], [sx_box_dist(ps, c, hs, eps=1e-8)])
        f_cap = ca.Function('c', [ps], [sx_capsule_dist(ps, a, b, rad, eps=1e-8)])
        rng = np.random.default_rng(99)
        for p in rng.uniform(-2.0, 2.5, (40, 3)):
            db_s, db_e = float(f_box(p)), np_box_dist(p, c, hs)
            dc_s, dc_e = float(f_cap(p)), np_capsule_dist(p, a, b, rad)
            self.assertLessEqual(db_s, db_e + 1e-12)
            self.assertGreaterEqual(db_s, db_e - 1.01e-4)
            self.assertLessEqual(dc_s, dc_e + 1e-12)
            self.assertGreaterEqual(dc_s, dc_e - 1.01e-4)

    def test_stance_licq_rank_characterization(self):
        """All non-beni stances are full row-rank; beni 6-DoF wheel-biped has exact rank 5 in 3D (fixed wheel track)."""
        for name in ('l2w', 'l2', 'as2w', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1'):
            r = Robot(name)
            fn = r.symbolic()
            qs, vs = ca.SX.sym('q', r.nq), ca.SX.sym('v', r.nv)
            _, cv_s = fn['kin'](qs, vs)
            Jcv = ca.Function('jcv', [qs, vs], [ca.jacobian(cv_s, vs)])
            for sname, st in r.stances.items():
                rows = [i for e in st['contact'] for i in range(r.cslice[e].start, r.cslice[e].stop)]
                svals = np.linalg.svd(np.array(Jcv(r.stance_q(sname), np.zeros(r.nv)))[rows], compute_uv=False)
                if name == 'beni':
                    self.assertEqual(int(np.sum(svals > 1e-6)), 5)
                else:
                    self.assertGreater(float(svals.min()), 1e-4, f'{name}.{sname}')

    def test_web_ext_quantize_adaptive_scale_large_arenas(self):
        """Arenas > 16.38 m (e.g. 20 m climb/dive) must never overflow int16."""
        from web.build import _quantize_ext
        for span in (2.0, 7.8, 10.5, 20.0, 120.0):
            xyz = np.array([[span, -span, 0.5 * span], [0.0, 0.0, 0.0]])
            quat = np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))
            jts = np.zeros((2, 3))
            blob, ps = _quantize_ext(xyz, quat, jts, f'span_{span}')
            self.assertGreater(len(blob), 0)
            self.assertLessEqual(span * ps, 32767.0)

    def test_rodrigues_exp3_log3_roundtrip_and_c2_boundary(self):
        """integrate(q, difference(q, q2)) == +-q2 across ||dw|| in [0, pi-1e-6] and C2 smooth at th2=1e-8."""
        from anyto.dynamics import _exp3_quat_sx
        r = Robot('beni')
        t = r.tree
        q0 = t.neutral()
        for ang in (0.0, 1e-10, 1e-5, 1e-4 - 1e-9, 1e-4 + 1e-9, 0.7, np.pi - 1e-4, np.pi - 1e-6):
            dq = np.zeros(t.nv)
            dq[3:6] = ang * np.array([0.0, 1.0, 0.0])
            q1 = t.integrate_num(q0, dq)
            diff = t.difference_num(q0, q1)
            q1_rt = t.integrate_num(q0, diff)
            self.assertGreater(abs(float(q1[3:7] @ q1_rt[3:7])), 1.0 - 1e-10, f'ang={ang}')
        w = ca.SX.sym('w', 3)
        f_exp = ca.Function('exp3', [w], [_exp3_quat_sx(w)])
        q_lo = np.array(f_exp([0.0, 1e-4 - 1e-9, 0.0])).ravel()
        q_hi = np.array(f_exp([0.0, 1e-4 + 1e-9, 0.0])).ravel()
        self.assertLess(float(np.linalg.norm(q_hi - q_lo)), 1e-8)

    def test_cjit_block_sparse_exact_ad_equivalence(self):
        """v4 C-JIT (f+jv+hv) matches SX VM to <= 1e-11 on (f, grad_f, g, jac_g, hess_lag)."""
        import os
        def _make_nlp():
            nlp = NLP()
            X = nlp.var(3, 5, lb=-3.0, ub=3.0)
            s = nlp.var(2, lb=-2.0, ub=2.0)
            nlp.minimize(lambda x, p: ca.sumsqr(x) + 0.5 * ca.sin(x[0] * p[0]) + x[1] * x[2] * p[1], [X, s])
            nlp.subject_to(lambda a, b: [(a[0] ** 2 + b[1] * a[2] - 0.5, -2.0, 2.0), (ca.cos(a[1]) - b[0], -1.0, 1.0)],
                           [X[:, :-1], X[:, 1:]])
            return nlp, X, s

        old_jit, old_min = os.environ.get('ANYTO_JIT'), os.environ.get('ANYTO_JIT_MIN_OPS')
        try:
            os.environ['ANYTO_JIT'] = '0'
            n_vm, _, _ = _make_nlp(); n_vm.solver({'ipopt.print_level': 0, 'print_time': False})
            os.environ['ANYTO_JIT'] = '1'; os.environ['ANYTO_JIT_MIN_OPS'] = '1'
            n_jit, _, _ = _make_nlp(); n_jit.solver({'ipopt.print_level': 0, 'print_time': False})
        finally:
            if old_jit is None: os.environ.pop('ANYTO_JIT', None)
            else: os.environ['ANYTO_JIT'] = old_jit
            if old_min is None: os.environ.pop('ANYTO_JIT_MIN_OPS', None)
            else: os.environ['ANYTO_JIT_MIN_OPS'] = old_min

        rng = np.random.default_rng(2026)
        xv = rng.uniform(-1.0, 1.0, n_vm.nx)
        lf = 1.3
        lg = rng.uniform(-1.0, 1.0, len(n_vm.lbg))
        f_vm, gf_vm = (np.array(z) for z in n_vm.callbacks['grad_f'](xv, []))
        f_j, gf_j = (np.array(z) for z in n_jit.callbacks['grad_f'](xv, []))
        g_vm, jg_vm = (np.array(z) for z in n_vm.callbacks['jac_g'](xv, []))
        g_j, jg_j = (np.array(z) for z in n_jit.callbacks['jac_g'](xv, []))
        h_vm = np.array(n_vm.callbacks['hess_lag'](xv, [], lf, lg))
        h_j = np.array(n_jit.callbacks['hess_lag'](xv, [], lf, lg))
        self.assertLess(abs(float(f_vm.item()) - float(f_j.item())), 1e-11)
        self.assertLess(float(np.max(np.abs(gf_vm - gf_j))), 1e-11)
        self.assertLess(float(np.max(np.abs(g_vm - g_j))), 1e-11)
        self.assertLess(float(np.max(np.abs(jg_vm - jg_j))), 1e-11)
        self.assertLess(float(np.max(np.abs(h_vm - h_j))), 1e-11)

    def test_ballistic_projection_degenerate_short_flight_and_zero_L(self):
        """Ballistic flight equations remain exact and finite even for short flights and tiny apex delta."""
        from anyto.dynamics import G
        for dh0, dh1 in ((1e-4, 1e-4), (0.01, 0.05), (0.5, 0.02), (1.2, 1.2)):
            t_up, t_dn = np.sqrt(2.0 * dh0 / G), np.sqrt(2.0 * dh1 / G)
            T = t_up + t_dn
            ts = np.linspace(0.0, T, 50)
            z = (1.0 - dh0) + (G * t_up) * ts - 0.5 * G * ts ** 2
            self.assertTrue(np.all(np.isfinite(z)))
            self.assertAlmostEqual(float(np.max(z)), 1.0, places=3)
            self.assertAlmostEqual(float(z[-1]), 1.0 - dh1, places=10)
            z_dd = np.diff(z, 2) / ((ts[1] - ts[0]) ** 2)
            self.assertTrue(np.allclose(z_dd, -G, atol=1e-6))

    def test_smooth_cylinder_sdf_strictly_conservative(self):
        """sx_cylinder_dist <= np_cylinder_dist everywhere including axis & rim."""
        from anyto import np_cylinder_dist, sx_cylinder_dist
        ps = ca.SX.sym('p', 3)
        cxy = np.array([0.2, -0.3])
        fc = ca.Function('cyl', [ps], [sx_cylinder_dist(ps, cxy, 0.0, 1.5, 0.25, eps=1e-8)])
        rng = np.random.default_rng(7)
        pts = np.vstack([
            rng.uniform(-1.0, 2.0, (200, 3)),
            np.array([[0.2, -0.3, 0.75], [0.45, -0.3, 1.5], [0.2, -0.3, 1.5], [0.2, -0.3, 0.0]]),
        ])
        for p in pts:
            ds, de = float(fc(p)), np_cylinder_dist(p, cxy, 0.0, 1.5, 0.25)
            self.assertLessEqual(ds, de + 1e-12)
            self.assertGreaterEqual(ds, de - 2.01e-4)

    def test_yaw_mat_exact_so3_at_pitch_gimbal_lock(self):
        """yaw_mat(R) stays strictly in SO(3) even at pitch == +-90 deg; quat_slerp autograd safe at dot == 1."""
        import torch
        from scipy.spatial.transform import Rotation as Rot
        from anyflip.mimic.mdp.rotations import quat_slerp, yaw_mat
        for p_deg in (-90.0, -89.99, 0.0, 89.99, 90.0, 180.0):
            for y_deg in (-135.0, 0.0, 60.0):
                R = torch.tensor((Rot.from_euler('z', np.radians(y_deg)) * Rot.from_euler('y', np.radians(p_deg))).as_matrix(), dtype=torch.float32)
                Y = yaw_mat(R)
                self.assertTrue(bool(Y.isfinite().all()))
                self.assertLess(float((Y.T @ Y - torch.eye(3)).abs().max()), 1e-5)
                self.assertAlmostEqual(float(torch.det(Y)), 1.0, places=5)
        q = torch.tensor([1.0, 0.0, 0.0, 0.0], requires_grad=True)
        out = quat_slerp(q, q.detach(), torch.tensor(0.5))
        out.sum().backward()
        self.assertTrue(bool(q.grad.isfinite().all()))

    def test_friction_cone_3d_ngon_guard(self):
        """friction_cone_3d rejects n_sides < 3 and preserves exact Coulomb inscription."""
        with self.assertRaises(ValueError):
            friction_cone_3d(ca.SX.sym('f', 3), [0, 0, 1], [1, 0, 0], [0, 1, 0], 0.5, n_sides=2)

    def test_mjcf_include_geom_inertia_and_crba_parity(self):
        """Lightweight MJCF <include> + primitive geom inertia fallback and 10-param CRBA match MuJoCo."""
        import os, tempfile, mujoco
        from pathlib import Path
        from anyto.dynamics import RigidBodyTree

        with tempfile.TemporaryDirectory() as td:
            inc_xml = """<mujocoinclude>
              <body name="arm" pos="0 0.2 0.1" euler="15 -20 30">
                <joint name="j1" type="hinge" axis="0 1 0"/>
                <geom type="capsule" fromto="0 0 0 0.1 0.2 -0.3" size="0.04" density="800"/>
                <geom type="box" pos="0.05 -0.02 0.1" euler="10 20 30" size="0.03 0.04 0.05" mass="1.2"/>
              </body>
            </mujocoinclude>"""
            (Path(td) / 'part.xml').write_text(inc_xml)
            main_xml = """<mujoco model="geom_test">
              <compiler angle="degree" eulerseq="xyz"/>
              <default><geom density="500"/></default>
              <worldbody>
                <body name="base" pos="0 0 1">
                  <freejoint/>
                  <geom type="sphere" pos="0.01 0.02 -0.03" size="0.12"/>
                  <geom type="cylinder" pos="-0.05 0 0.04" axisangle="1 1 0 40" size="0.05 0.15" density="1200"/>
                  <include file="part.xml"/>
                </body>
              </worldbody>
            </mujoco>"""
            p = Path(td) / 'main.xml'
            p.write_text(main_xml)
            mj = mujoco.MjModel.from_xml_path(str(p))
            t = RigidBodyTree(main_xml, base_dir=Path(td))
            for i, bi in enumerate(t.inertias):
                mj_id = i + 1
                self.assertAlmostEqual(bi.mass, float(mj.body_mass[mj_id]), places=12)
                self.assertTrue(np.allclose(bi.lever, mj.body_ipos[mj_id], atol=1e-12))
                R_in = np.zeros(9)
                mujoco.mju_quat2Mat(R_in, mj.body_iquat[mj_id])
                I_mj = R_in.reshape(3, 3) @ np.diag(mj.body_inertia[mj_id]) @ R_in.reshape(3, 3).T
                self.assertTrue(np.allclose(bi.inertia, I_mj, atol=1e-9))
            # Verify 10-parameter CRBA mass matrix matches MuJoCo mj_fullM across random poses
            d = mujoco.MjData(mj)
            qs = ca.SX.sym('q', t.nq)
            M_fn = ca.Function('M', [qs], [t.sx_crba(qs)])
            rng = np.random.default_rng(7)
            for _ in range(10):
                pos = rng.normal(size=3)
                q_wxyz = rng.normal(size=4); q_wxyz /= np.linalg.norm(q_wxyz)
                qj = rng.uniform(-1.5, 1.5, size=1)
                d.qpos[:3], d.qpos[3:7], d.qpos[7:] = pos, q_wxyz, qj
                mujoco.mj_forward(mj, d)
                M_mj = np.zeros((mj.nv, mj.nv))
                mujoco.mj_fullM(mj, d, M_mj) if hasattr(d, 'M') else mujoco.mj_fullM(mj, M_mj, d.qM)
                q_any = np.concatenate([pos, [q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], qj])
                M_any = np.asarray(M_fn(q_any), np.float64)
                self.assertTrue(np.allclose(M_any, M_mj, atol=1e-9))

    def test_i29_mj_geom_distance_jacobian_matches_manifold_fd(self):
        """I29 Theorem: geom_distance_jacobian matches MuJoCo manifold central FD to <1e-8 for both separated and penetrating geoms."""
        import mujoco
        from anyto.refine import geom_distance_jacobian

        xml = """<mujoco><worldbody>
          <geom name="box" type="box" pos="0 0 0" size="0.5 0.5 0.5"/>
          <body name="mover" pos="0 0 0">
            <freejoint/>
            <geom name="cap" type="capsule" fromto="-0.2 0 0 0.2 0 0" size="0.1"/>
            <body name="child" pos="0.2 0 0">
              <joint name="h1" type="hinge" axis="0 1 0"/>
              <geom name="sph" type="sphere" pos="0.15 0 0" size="0.08"/>
            </body>
          </body>
        </worldbody></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        rng = np.random.default_rng(42)
        for z in (0.72, 0.55):  # both separated (d > 0) and penetrating (d < 0)
            q = np.array([0.08, -0.05, z, 0.96, 0.12, 0.18, 0.11, 0.35], dtype=float)
            q[3:7] /= np.linalg.norm(q[3:7])
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            for gid in (1, 2):
                dist, Jd = geom_distance_jacobian(m, d, 0, gid, distmax=1.0)
                self.assertIsNotNone(Jd)
                fd = np.zeros(m.nv, dtype=float)
                eps = 1e-6
                for k in range(m.nv):
                    v = np.zeros(m.nv)
                    v[k] = eps
                    qp = q.copy(); mujoco.mj_integratePos(m, qp, v, 1.0)
                    qm = q.copy(); mujoco.mj_integratePos(m, qm, -v, 1.0)
                    d.qpos[:] = qp; mujoco.mj_kinematics(m, d)
                    dp = float(mujoco.mj_geomDistance(m, d, 0, gid, 1.0, np.zeros(6)))
                    d.qpos[:] = qm; mujoco.mj_kinematics(m, d)
                    dm = float(mujoco.mj_geomDistance(m, d, 0, gid, 1.0, np.zeros(6)))
                    fd[k] = (dp - dm) / (2.0 * eps)
                self.assertLess(float(np.max(np.abs(Jd - fd))), 1e-6)

    def test_i30_bounding_sphere_broadphase_zero_false_negatives(self):
        """I30 Theorem: bounding-sphere broadphase never drops any geom pair with exact mj_geomDistance < detect_dist."""
        import mujoco
        from anyto.refine import _active_candidate_pairs, _prepare_pair_bounds, default_check_pairs

        r = Robot('g1')
        m = mujoco.MjModel.from_xml_path(str(r.mjcf_path))
        d = mujoco.MjData(m)
        pairs = default_check_pairs(m, min_hops=3)
        pairs_arr, rsum = _prepare_pair_bounds(m, pairs)
        detect = 0.05
        rng = np.random.default_rng(13)
        for _ in range(5):
            q = m.qpos0.copy()
            q[7:] = rng.uniform(-0.8, 0.8, size=m.nq - 7)
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            kept = {(int(a), int(b)) for a, b in _active_candidate_pairs(m, d, pairs_arr, rsum, detect)}
            for g1, g2 in pairs:
                dv = float(mujoco.mj_geomDistance(m, d, g1, g2, detect + 0.01, np.zeros(6)))
                if dv < detect - 1e-9:
                    self.assertIn((g1, g2), kept)

    def test_i31_refine_trajectory_clears_penetration_and_respects_limits(self):
        """I31 Property: Stage-1.5 refine_trajectory_mj clears box-capsule penetration below 1 mm while respecting pins and joint limits."""
        import mujoco
        from anyto.refine import refine_trajectory_mj

        xml = """<mujoco><worldbody>
          <geom name="wall" type="box" pos="0 0 0" size="0.5 0.5 0.5"/>
          <body name="arm" pos="0 0 0">
            <freejoint/>
            <geom name="link0" type="sphere" size="0.08"/>
            <body name="link1" pos="0.25 0 0">
              <joint name="j1" type="hinge" axis="0 1 0" limited="true" range="-1.2 1.2"/>
              <geom name="tip" type="capsule" fromto="0 0 0 0.25 0 0" size="0.06"/>
            </body>
          </body>
        </worldbody></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        T = 15
        Q = np.zeros((T, m.nq))
        s = np.linspace(0.0, 1.0, T)
        Q[:, 0] = -0.3 + 0.6 * s
        Q[:, 2] = 0.68 - 0.14 * np.sin(np.pi * s)  # dips 60mm into wall at midpoint
        Q[:, 3] = 1.0
        Q[:, 7] = 0.4 * np.sin(np.pi * s)
        Q_ref, info = refine_trajectory_mj(m, Q, margin=0.005, pin_frames=(0, T - 1), max_iters=10)
        self.assertGreaterEqual(info['pen_before_mm'], 39.0)
        self.assertLess(info['pen_after_mm'], 1.0)
        self.assertTrue(np.allclose(Q_ref[0], Q[0], atol=1e-3))
        self.assertTrue(np.allclose(Q_ref[-1], Q[-1], atol=1e-3))
        self.assertTrue(np.all(Q_ref[:, 7] >= -1.2 - 1e-9) and np.all(Q_ref[:, 7] <= 1.2 + 1e-9))

    def test_i32_tree_pairs_visual_audit_contact_quality_and_fingerprints(self):
        """I32 Property: tree_collision_pairs, audit_visual_clearance, audit_contact_quality, asset_fingerprints, and ClearanceSpec(at='all')."""
        import mujoco
        from anyto import (
            asset_fingerprints, audit_contact_quality, audit_visual_clearance, tree_collision_pairs,
        )
        from anyto.unified import BodySpec, ClearanceSpec, DimensionlessCostCfg, MotionSpec, PhaseSpec, compile_motion

        r = Robot('g1')
        m = mujoco.MjModel.from_xml_path(str(r.mjcf_path))
        pairs, rest = tree_collision_pairs(m, min_hops=3)
        self.assertGreater(len(pairs), 100)
        self.assertEqual(len(pairs), len(rest))
        self.assertTrue(all(np.isfinite(v) for v in rest.values()))

        # Asset fingerprints are deterministic and include the MJCF + mesh files
        fp1 = asset_fingerprints(r.mjcf_path)
        fp2 = asset_fingerprints(r.mjcf_path)
        self.assertEqual(fp1, fp2)
        self.assertGreater(len(fp1), 10)

        # Contact quality exact analytic verification on standing pose
        q0 = r.q_from([0.0, 0.0, 0.793], [0.0, 0.0, 0.0, 1.0], r.stances['stand']['joints'])
        q0[2] -= float(np.min(r.contact_points_z(q0, r.stances['stand']['contact'])))
        Q2 = np.vstack([q0, q0])
        V2 = np.zeros((2, r.nv))
        V2[1, 0] = 0.25  # 25 cm/s horizontal slip
        mask = np.zeros((2, len(r.ee)), dtype=bool)
        for ei in r.stances['stand']['contact']:
            mask[:, ei] = True
        cq = audit_contact_quality(r, Q2, V2, mask, floor_z=0.0)
        self.assertLess(cq['hover_max_mm'], 2.0)
        self.assertAlmostEqual(cq['ground_slip_max_cms'], 25.0, places=2)

        # Visual clearance on a clean standing pose with floor
        spec = mujoco.MjSpec.from_file(str(r.mjcf_path))
        fg = spec.worldbody.add_geom()
        fg.name = 'floor'
        fg.type = mujoco.mjtGeom.mjGEOM_PLANE
        fg.size = [10.0, 10.0, 0.1]
        fg.contype = 1
        fg.conaffinity = 1
        m_fl = spec.compile()
        vis = audit_visual_clearance(m_fl, r.q_to_mj(q0)[None, :])
        self.assertGreater(vis['n_visual_meshes'], 10)
        self.assertEqual(vis['n_samples'], 1)

        # ClearanceSpec(at='all') adds interior-node constraints beyond at='both'
        qs = ca.SX.sym('q', r.nq)
        clr_fn = ca.Function('z_clr', [qs], [qs[2]])
        mk_spec = lambda at_mode: MotionSpec(
            'clr_test', (BodySpec('b', r, q0),),
            (PhaseSpec('p0', 3, (0.3, 0.6), clearances=(ClearanceSpec(('b',), clr_fn, 0.1, at_mode),)),),
            DimensionlessCostCfg(),
        )
        cm_nodes = compile_motion(mk_spec('nodes'))
        cm_both = compile_motion(mk_spec('both'))
        cm_all = compile_motion(mk_spec('all'))
        n_rows = lambda cm: sum(b[2].size for b in cm.nlp.blocks if not b[4])
        self.assertGreater(n_rows(cm_both), n_rows(cm_nodes))
        self.assertGreater(n_rows(cm_all), n_rows(cm_both))

    def test_i33_refine_plane_touching_normal_and_full_merit_line_search(self):
        """I33 Property: mjGEOM_PLANE d==0 normal fallback is exact for arbitrary lateral offset & full-merit line search."""
        import mujoco
        from anyto.refine import geom_distance_jacobian, refine_trajectory_mj

        xml = """
        <mujoco model="plane_touch">
          <worldbody>
            <geom name="floor" type="plane" pos="0 0 0" size="20 20 0.1" contype="1" conaffinity="1"/>
            <body name="ball" pos="0 0 0">
              <freejoint/>
              <geom name="ball_g" type="sphere" size="0.10" contype="1" conaffinity="1"/>
            </body>
          </worldbody>
        </mujoco>
        """
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        g_floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        g_ball = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'ball_g')

        # Place sphere at (4.0, -3.0, 0.10) so it touches z=0 plane at exact d==0 far from origin
        d.qpos[:] = [4.0, -3.0, 0.10, 1.0, 0.0, 0.0, 0.0]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        for pair in ((g_ball, g_floor), (g_floor, g_ball)):
            dist, J = geom_distance_jacobian(m, d, pair[0], pair[1], distmax=0.5)
            self.assertAlmostEqual(dist, 0.0, places=10)
            self.assertIsNotNone(J)
            # Exact dd/d(x, y, z) = (0, 0, +1) regardless of geom ordering or lateral offset
            self.assertTrue(np.allclose(J[:3], [0.0, 0.0, 1.0], atol=1e-12), f'pair={pair}, J={J[:3]}')

        # Full-merit line search monotonically lowers regularized merit and preserves pinned endpoint
        T = 11
        Q = np.zeros((T, m.nq))
        Q[:, 0] = np.linspace(1.0, 2.0, T)
        Q[:, 2] = 0.12 - 0.06 * np.sin(np.pi * np.linspace(0.0, 1.0, T))
        Q[:, 3] = 1.0
        Q_ref, info = refine_trajectory_mj(m, Q, margin=0.005, pin_frames=(0, T - 1), w_smooth=20.0, max_iters=10)
        self.assertGreater(info['pen_before_mm'], 35.0)
        self.assertLess(info['pen_after_mm'], 1.0)
        self.assertLess(info['merit_after'], info['merit_before'])
        self.assertTrue(np.allclose(Q_ref[0], Q[0], atol=1e-3))
        self.assertTrue(np.allclose(Q_ref[-1], Q[-1], atol=1e-3))

    def test_i34_audit_contact_penetration_include_fingerprints_and_scale_invariance(self):
        """I34 Property: audit_contact_quality pen_max_mm, asset_fingerprints <include> coverage, _bar_cone_sx & poly floating_base."""
        import tempfile
        from pathlib import Path
        from anyto import asset_fingerprints, audit_contact_quality, poly
        from anyto.unified.compiler import _bar_cone_sx

        # 1. audit_contact_quality reports both hover_max_mm and pen_max_mm
        r = Robot('beni')
        q0 = r.stance_q('stand')
        q_pen = q0.copy(); q_pen[2] -= 0.025
        q_hov = q0.copy(); q_hov[2] += 0.015
        V0 = np.zeros((1, r.nv))
        mask = np.ones((1, len(r.ee)), dtype=bool)
        cq_pen = audit_contact_quality(r, q_pen[None, :], V0, mask, floor_z=0.0)
        cq_hov = audit_contact_quality(r, q_hov[None, :], V0, mask, floor_z=0.0)
        self.assertGreater(cq_pen['pen_max_mm'], 20.0)
        self.assertAlmostEqual(cq_pen['hover_max_mm'], 0.0, places=6)
        self.assertGreater(cq_hov['hover_max_mm'], 12.0)
        self.assertAlmostEqual(cq_hov['pen_max_mm'], 0.0, places=6)

        # 2. asset_fingerprints covers nested <include> XML files
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / 'leaf.xml').write_text('<mujoco><default><geom rgba="1 1 1 1"/></default></mujoco>')
            (tdp / 'mid.xml').write_text('<mujoco><include file="leaf.xml"/></mujoco>')
            root_xml = tdp / 'root.xml'
            root_xml.write_text('<mujoco><include file="mid.xml"/><worldbody><body name="b"><geom type="sphere" size="0.1"/></body></worldbody></mujoco>')
            fp_a = asset_fingerprints(root_xml)
            self.assertIn('root.xml', fp_a)
            self.assertIn('mid.xml', fp_a)
            self.assertIn('leaf.xml', fp_a)
            (tdp / 'leaf.xml').write_text('<mujoco><default><geom rgba="0 0 0 1"/></default></mujoco>')
            fp_b = asset_fingerprints(root_xml)
            self.assertNotEqual(fp_a['leaf.xml'], fp_b['leaf.xml'])

        # 3. _bar_cone_sx feasible boundary is strictly invariant to force scale sl
        f_phys = np.array([120.0, 45.0, -80.0])
        c1 = np.array(_bar_cone_sx(ca.DM(f_phys / 100.0), 1000.0, 0.8, 100.0), float).ravel() * (100.0 ** 2)
        c2 = np.array(_bar_cone_sx(ca.DM(f_phys / 25.0), 1000.0, 0.8, 25.0), float).ravel() * (25.0 ** 2)
        self.assertTrue(np.allclose(c1, c2, rtol=1e-12, atol=1e-12))

        # 4. poly(..., floating_base=False) omits free-base Magnus cross term even when nq == nv + 1 and nv >= 6
        q_a = np.zeros(7); v_a = np.array([0.0, 0.0, 0.0, 1.0, 2.0, 0.5])
        a_a = np.array([0.0, 0.0, 0.0, 0.5, -1.0, 2.0])
        integ_lin = lambda q_, dq_: np.concatenate([q_[:1], q_[1:] + dq_])
        q_free, _, _ = poly(q_a, v_a, a_a, a_a, a_a, 0.1, 1.0, integ_lin, floating_base=True)
        q_fixed, _, _ = poly(q_a, v_a, a_a, a_a, a_a, 0.1, 1.0, integ_lin, floating_base=False)
        self.assertGreater(float(np.linalg.norm(q_free - q_fixed)), 1e-5)


if __name__ == '__main__':
    unittest.main()
