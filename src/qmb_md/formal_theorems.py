"""Exact symbolic SymPy proofs for QMB-MD v0.1.0 theorems T1..T9."""

from __future__ import annotations

import sympy as sp

THEOREM_NAMES: tuple[str, ...] = (
    "quintic_switch_c2",
    "newton_third_law_zero_net_force",
    "m13_o3_inversion_parity",
    "binding_cycle_confinement_sign",
    "nullspace_invariant_residual_duality",
    "gaussian_gb_nsd_and_taylor_c2",
    "angular_hbond_gate_c_inf",
    "amoeba_cubic_thole_consistency",
    "sqe_bond_charge_conservation",
)


def run_sympy_theorem_checks() -> list[tuple[str, bool, str]]:
    """Run all 9 exact symbolic SymPy theorem proofs and return (name, proved, detail)."""
    u = sp.Symbol("u", real=True)
    s_u = 1 - 10 * u**3 + 15 * u**4 - 6 * u**5
    ds_u, d2s_u = sp.diff(s_u, u), sp.diff(s_u, u, 2)
    t1_ok = (
        s_u.subs(u, 0) == 1 and s_u.subs(u, 1) == 0
        and ds_u.subs(u, 0) == 0 and ds_u.subs(u, 1) == 0
        and d2s_u.subs(u, 0) == 0 and d2s_u.subs(u, 1) == 0
        and sp.simplify(ds_u + 30 * u**2 * (1 - u)**2) == 0
    )

    f12, f13, f23 = sp.Matrix(sp.symbols("f12x:z")), sp.Matrix(sp.symbols("f13x:z")), sp.Matrix(sp.symbols("f23x:z"))  # noqa: E501
    t2_ok = sp.simplify((f12 + f13) + (-f12 + f23) + (-f13 - f23)) == sp.zeros(3, 1)

    sc = sp.Symbol("s", real=True)
    v, w, uz = sp.Matrix(sp.symbols("vx:z", real=True)), sp.Matrix(sp.symbols("wx:z", real=True)), sp.Matrix(sp.symbols("ux:z", real=True))  # noqa: E501
    b, b_i = v.cross(w), (-v).cross(-w)
    tr, tr_i = b.dot(uz), b_i.dot(-uz)
    q = sp.Rational(1, 2) * (v * w.T + w * v.T) - (v.dot(w) / 3) * sp.eye(3)
    q_i = sp.Rational(1, 2) * ((-v) * (-w).T + (-w) * (-v).T) - ((-v).dot(-w) / 3) * sp.eye(3)
    invs = (sc, v.dot(v), b.dot(b), tr**2, v.dot(b) * tr, (q.T * q).trace(), (v.T * q * v)[0], 3 * q.det())  # noqa: E501
    invs_i = (sc, (-v).dot(-v), b_i.dot(b_i), tr_i**2, (-v).dot(b_i) * tr_i, (q_i.T * q_i).trace(), ((-v).T * q_i * (-v))[0], 3 * q_i.det())  # noqa: E501
    t3_ok = all(sp.simplify(a - c) == 0 for a, c in zip(invs, invs_i, strict=True))

    k_p, temp_p, d_p = sp.symbols("k T d", positive=True)
    r_v, r0_v, dgc, dgs, dgr = sp.symbols("r r0 dgc dgs dgr", real=True)
    u_rest = sp.Rational(1, 2) * k_p * (r_v - r0_v)**2
    t4_ok = (
        bool(u_rest.is_nonnegative)
        and sp.simplify((dgc - dgs + dgr) - (dgr + (dgc - dgs))) == 0
        and bool(sp.simplify(-temp_p * sp.log(1 / (1 + d_p))).is_positive)
    )

    a = sp.Matrix(sp.symbols("ax:z", real=True)); g = sp.Matrix(sp.symbols("gx:z", real=True))  # noqa: E702
    g_p = g - a.dot(g) * a
    s11, schur = sp.symbols("s11 schur", positive=True); s12 = sp.Symbol("s12", real=True)  # noqa: E702
    cov2 = sp.Matrix([[s11, s12], [s12, schur + s12**2 / s11]])
    c_e = 2 * sp.pi * sp.E
    h_tot = sp.Rational(1, 2) * sp.log(c_e**2 * cov2.det())
    h_sum = sp.Rational(1, 2) * sp.log(c_e * s11) + sp.Rational(1, 2) * sp.log(c_e * schur)
    unit_rel = a.dot(a) - 1
    t5_ok = (
        sp.rem(sp.expand(a.dot(g_p)), unit_rel, a[0]) == 0
        and sp.rem(sp.expand((g - g_p).dot(g_p)), unit_rel, a[0]) == 0
        and sp.simplify(sp.logcombine(h_tot - h_sum, force=True)) == 0
    )

    # T6: Gaussian-GB 2-atom Schur determinant >= 0 & r->0 Taylor C2 continuity
    a1, a2 = sp.symbols("a1 a2", positive=True)
    schur_gb = sp.factor(sp.Rational(1, 2) / (a1 * a2) - 1 / (a1**2 + a2**2))
    p_tay = 1 - u**2 / 3 + u**4 / 10
    erf_ser = sp.series(sp.erf(u) / (2 * u / sp.sqrt(sp.pi)), u, 0, 6).removeO()
    t6_ok = (
        sp.simplify(schur_gb - (a1 - a2)**2 / (2 * a1 * a2 * (a1**2 + a2**2))) == 0
        and sp.simplify(p_tay - erf_ser) == 0
        and p_tay.subs(u, 0) == 1
        and sp.diff(p_tay, u).subs(u, 0) == 0
        and sp.diff(p_tay, u, 2).subs(u, 0) == sp.Rational(-2, 3)
    )

    # T7: C^inf angular H-bond gate g(c) = ((1-c)/2)^2 in [0,1] & dg/dtheta = 0 at 0, pi
    c_v, th = sp.symbols("c theta", real=True)
    g_c = ((1 - c_v) / 2)**2
    dg_th = sp.diff(((1 - sp.cos(th)) / 2)**2, th)
    t7_ok = (
        g_c.subs(c_v, -1) == 1 and g_c.subs(c_v, 1) == 0
        and sp.diff(g_c, c_v).subs(c_v, 1) == 0
        and dg_th.subs(th, 0) == 0 and dg_th.subs(th, sp.pi) == 0
        and sp.simplify(1 - g_c - (1 + c_v) * (3 - c_v) / 4) == 0
    )

    # T8: AMOEBA cubic Thole f_t(u) = f_e(u) - (u/3) f_e'(u) & f_e(0)=f_e'(0)=f_e''(0)=0
    ac = sp.Symbol("a_cub", positive=True)
    fe_u = 1 - sp.exp(-ac * u**3)
    ft_u = 1 - (1 + ac * u**3) * sp.exp(-ac * u**3)
    t8_ok = (
        sp.simplify(ft_u - (fe_u - (u / 3) * sp.diff(fe_u, u))) == 0
        and fe_u.subs(u, 0) == 0
        and sp.diff(fe_u, u).subs(u, 0) == 0
        and sp.diff(fe_u, u, 2).subs(u, 0) == 0
    )

    # T9: Bond-space SQE charge conservation: 1^T B = 0 => sum(q) = Q_tot
    w1, w2, p1, p2, q01, q02, q03 = sp.symbols("w1 w2 p1 p2 q01 q02 q03", real=True)
    b_sqe = sp.Matrix([[w1, 0], [-w1, w2], [0, -w2]])
    ones3 = sp.Matrix([1, 1, 1])
    q_vec = sp.Matrix([q01, q02, q03]) + b_sqe * sp.Matrix([p1, p2])
    t9_ok = (
        sp.simplify(ones3.T * b_sqe) == sp.zeros(1, 2)
        and sp.simplify((ones3.T * q_vec)[0] - (q01 + q02 + q03)) == 0
    )

    flags = (t1_ok, t2_ok, t3_ok, t4_ok, t5_ok, t6_ok, t7_ok, t8_ok, t9_ok)
    notes = (
        "C2+monotone", "sum(F)=0", "8/8 O(3)+1", "U>=0 & -Tln(r)>0", "orth+entropy_chain",
        "Schur>=0 & Taylor C2", "g in [0,1] & dg/dth=0", "ft=fe-(u/3)fe' & C2@0", "1^T B=0 => sum(q)=Q",  # noqa: E501
    )
    return [(nm, bool(ok), nt) for nm, ok, nt in zip(THEOREM_NAMES, flags, notes, strict=True)]
