#!/usr/bin/env python3
"""Comprehensive symbolic and numerical verification suite (11 suites) for:
《几何代数力学全书：基于统一几何积的物理学重构与动力学解析》

Run via:
    sage -python verification/verify_ga_mechanics.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from sage.all import (
    CliffordAlgebra,
    QuadraticForm,
    SR,
    assume,
    cos,
    cosh,
    diff,
    expand,
    forget,
    function,
    integral,
    pi,
    sin,
    sinh,
    solve,
    sqrt,
    var,
)


def make_cl3():
    Q3 = QuadraticForm(SR, 3, [1, 0, 0, 1, 0, 1])
    Cl3 = CliffordAlgebra(Q3)
    e1, e2, e3 = Cl3.gens()
    return Cl3, (e1, e2, e3)


def make_cl13():
    Q13 = QuadraticForm(SR, 4, [1, 0, 0, 0, -1, 0, 0, -1, 0, -1])
    Cl13 = CliffordAlgebra(Q13)
    g0, g1, g2, g3 = Cl13.gens()
    return Cl13, (g0, g1, g2, g3)


def make_cl301():
    # 3D PGA Cl(3,0,1): degenerate e0^2 = 0, Euclidean e1^2=e2^2=e3^2 = +1
    Q301 = QuadraticForm(SR, 4, [0, 0, 0, 0, 1, 0, 0, 1, 0, 1])
    Cl301 = CliffordAlgebra(Q301)
    e0, e1, e2, e3 = Cl301.gens()
    return Cl301, (e0, e1, e2, e3)


def grade(cl, x, k: int):
    return sum(
        (c * cl.monomial(m) for m, c in x.monomial_coefficients().items() if len(m) == k),
        cl.zero(),
    )


def reversion(cl, x):
    return sum(
        (
            c * ((-1) ** (len(m) * (len(m) - 1) // 2)) * cl.monomial(m)
            for m, c in x.monomial_coefficients().items()
        ),
        cl.zero(),
    )


def grade_involution(cl, x):
    return sum(
        (c * ((-1) ** len(m)) * cl.monomial(m) for m, c in x.monomial_coefficients().items()),
        cl.zero(),
    )


def cl_subs(cl, x, subs_dict: Dict[Any, Any]):
    return sum(
        (SR(c).subs(subs_dict) * cl.monomial(m_k) for m_k, c in x.monomial_coefficients().items()),
        cl.zero(),
    )


def cl_diff(cl, x, sym):
    return sum(
        (diff(SR(c), sym) * cl.monomial(m_k) for m_k, c in x.monomial_coefficients().items()),
        cl.zero(),
    )


def _is_expr_zero(c) -> bool:
    s = SR(c).simplify_full()
    if s.is_zero():
        return True
    try:
        sp_expr = sp.sympify(str(s))
        if sp.trigsimp(sp_expr) == 0:
            return True
    except Exception:
        pass
    return False


def assert_cl_zero(expr, msg: str = "") -> None:
    for m, c in expr.monomial_coefficients().items():
        if not _is_expr_zero(c):
            raise AssertionError(f"Non-zero monomial {m}: {SR(c).simplify_full()}. {msg}")


def scalar_part(x) -> Any:
    for m, c in x.monomial_coefficients().items():
        if len(m) == 0:
            return SR(c).simplify_full()
    return SR(0)


def cl_coeff(x, idx_tuple: tuple[int, ...]) -> Any:
    for m, c in x.monomial_coefficients().items():
        if tuple(m) == idx_tuple:
            return SR(c).simplify_full()
    return SR(0)


# ==============================================================================
# Suite 1: Cl(3,0) axioms, BAC-CAB, grade involution M*, rot-scale, mirror, H
# ==============================================================================
def check_cl3_axioms_and_quaternions() -> Dict[str, Any]:
    Cl3, (e1, e2, e3) = make_cl3()
    e12, e23, e31 = e1 * e2, e2 * e3, e3 * e1
    I3 = e1 * e2 * e3

    assert scalar_part(I3 * I3) == -1
    for e in (e1, e2, e3, e12, e23, e31):
        assert_cl_zero(I3 * e - e * I3, "I3 must commute in Cl(3,0)")

    # Projection / Rejection decomposition a = (a.n)n^{-1} + (a^n)n^{-1}
    ax, ay, az, nx, ny, nz = var("ax ay az nx ny nz")
    a = ax * e1 + ay * e2 + az * e3
    n = nx * e1 + ny * e2 + nz * e3
    n_sq = nx**2 + ny**2 + nz**2
    proj = grade(Cl3, a * n, 0) * n
    rej = grade(Cl3, a * n, 2) * n
    assert_cl_zero((proj + rej) - a * n_sq, "Projection + rejection = a * n^2")

    # Lemma a . (b ^ c) = (a.b)c - (a.c)b and BAC-CAB
    bx, by, bz, cx, cy, cz = var("bx by bz cx cy cz")
    b = bx * e1 + by * e2 + bz * e3
    c = cx * e1 + cy * e2 + cz * e3
    b_wedge_c = grade(Cl3, b * c, 2)
    a_dot_bc = grade(Cl3, a * b_wedge_c, 1)  # 1/2 (a B - B a)
    expected_bc = scalar_part(a * b) * c - scalar_part(a * c) * b
    assert_cl_zero(a_dot_bc - expected_bc, "a . (b ^ c) = (a.b)c - (a.c)b")

    # Gibbs cross product a x_G b = -I3 (a ^ b)
    def gibbs_cross(u, v):
        return -I3 * grade(Cl3, u * v, 2)

    bac_cab = gibbs_cross(a, gibbs_cross(b, c))
    assert_cl_zero(bac_cab + a_dot_bc, "a x_G (b x_G c) = -a . (b ^ c)")
    assert_cl_zero(
        bac_cab - (scalar_part(a * c) * b - scalar_part(a * b) * c),
        "BAC-CAB identity",
    )

    # Grade involution M* preserves products: (A B)* = A* B*
    M1 = SR(2) + a + 3 * b_wedge_c + 5 * I3
    M2 = SR(-1) + b + 2 * grade(Cl3, a * c, 2) - 4 * I3
    assert_cl_zero(
        grade_involution(Cl3, M1 * M2) - grade_involution(Cl3, M1) * grade_involution(Cl3, M2),
        "Grade involution M* must be an automorphism",
    )

    # General 3D bivector B^2 = -(b1^2 + b2^2 + b3^2)
    b1_g, b2_g, b3_g = var("b1_g b2_g b3_g")
    B_gen3 = b1_g * e23 + b2_g * e31 + b3_g * e12
    assert_cl_zero(B_gen3 * B_gen3 + (b1_g**2 + b2_g**2 + b3_g**2), "General 3D bivector B^2 = -|B|^2")

    # Geometric product as rotate-and-scale operator on a general non-axis plane: a^{-1} b = (|b|/|a|) exp(B_hat theta)
    r_a, r_b, th = var("r_a r_b theta")
    u_pln = (2 * e1 + e2 + 2 * e3) / 3
    v_pln = (-2 * e1 + 2 * e2 + e3) / 3
    B_pln = grade(Cl3, u_pln * v_pln, 2)
    va = r_a * u_pln
    vb = r_b * (cos(th) * u_pln + sin(th) * v_pln)
    op = (va / (r_a**2)) * vb
    assert_cl_zero(op - (r_b / r_a) * (cos(th) + B_pln * sin(th)), "General plane a^{-1} b = |b|/|a| exp(B theta)")

    # Mirror reflection wrt xz plane (normal e2): x' = -e2 x e2
    px, py, pz = var("px py pz")
    r = ax * e1 + ay * e2 + az * e3
    p = px * e1 + py * e2 + pz * e3
    L_biv = grade(Cl3, r * p, 2)
    r_m = -e2 * r * e2
    p_m = -e2 * p * e2
    assert_cl_zero(r_m - (ax * e1 - ay * e2 + az * e3))
    assert_cl_zero(grade(Cl3, r_m * p_m, 2) - e2 * L_biv * e2)
    L_xy = (ax * py - ay * px) * e12
    L_xy_m = grade(Cl3, (ax * e1 - ay * e2) * (px * e1 - py * e2), 2)
    assert_cl_zero(L_xy_m + L_xy)

    # Universal k-blade mirror reflection formula: M' = +n M* n for ARBITRARY unit normal n on S^2!
    c0_m, c3_m, s_n, t_n = var("c0_m c3_m s_n t_n")
    den_n = 1 + s_n**2 + t_n**2
    n_gen = ((2 * s_n) * e1 + (2 * t_n) * e2 + (1 - s_n**2 - t_n**2) * e3) / den_n
    assert scalar_part(n_gen * n_gen) == 1
    M_gen = c0_m + r + L_biv + c3_m * I3
    M_reflect_true = (
        c0_m
        + (-n_gen * r * n_gen)
        + grade(Cl3, (-n_gen * r * n_gen) * (-n_gen * p * n_gen), 2)
        + c3_m * (-n_gen * e1 * n_gen) * (-n_gen * e2 * n_gen) * (-n_gen * e3 * n_gen)
    )
    M_reflect_formula = n_gen * grade_involution(Cl3, M_gen) * n_gen
    assert_cl_zero(M_reflect_formula - M_reflect_true, "Universal reflection must be +n M* n for general unit normal")
    assert not _is_expr_zero(scalar_part(-n_gen * grade_involution(Cl3, M_gen) * n_gen - M_reflect_true))

    # 3D duality contraction identities: a . (I B) = I (a ^ B) and a ^ (I B) = I (a . B)
    IB_gen = I3 * b_wedge_c
    assert_cl_zero(grade(Cl3, a * IB_gen, 0) - I3 * grade(Cl3, a * b_wedge_c, 3), "a.(IB) = I(a^B)")
    assert_cl_zero(grade(Cl3, a * IB_gen, 2) - I3 * grade(Cl3, a * b_wedge_c, 1), "a^(IB) = I(a.B)")

    # Quaternion isomorphism: i=-e23, j=-e31, k=-e12
    qi, qj, qk = -e23, -e31, -e12
    assert scalar_part(qi * qi) == -1
    assert scalar_part(qj * qj) == -1
    assert scalar_part(qk * qk) == -1
    assert_cl_zero(qi * qj - qk)
    assert_cl_zero(qj * qk - qi)
    assert_cl_zero(qk * qi - qj)
    assert scalar_part(qi * qj * qk) == -1

    # Exercise 1.2: 3D magnetic force sign v x_3 B = -v . (I B) = +(I B) . v and mirror covariance
    vx_m, vy_m, vz_m, Bx_m, By_m, Bz_m = var("vx_m vy_m vz_m Bx_m By_m Bz_m")
    v_m = vx_m * e1 + vy_m * e2 + vz_m * e3
    B_ax = Bx_m * e1 + By_m * e2 + Bz_m * e3
    B_biv_gen = I3 * B_ax
    assert_cl_zero(gibbs_cross(v_m, B_ax) + grade(Cl3, v_m * B_biv_gen, 1), "v x_3 B == -v . (I B)")
    assert_cl_zero(gibbs_cross(v_m, B_ax) - grade(Cl3, B_biv_gen * v_m, 1), "v x_3 B == +(I B) . v")
    # Explicit CCW q>0 orbit at r=rho*e1, v=v0*e2 => B_biv = -B0*e12, mirror n=e1 => B'_biv = +B0*e12
    B0_m, v0_m = var("B0_m v0_m")
    B_ccw = -B0_m * e12
    assert_cl_zero(grade(Cl3, B_ccw * (v0_m * e2), 1) - (-v0_m * B0_m * e1), "CCW inward force along -e1")
    B_ccw_mir = e1 * grade_involution(Cl3, B_ccw) * e1
    assert_cl_zero(B_ccw_mir - B0_m * e12, "Mirror n=e1 flips B_biv to +B0 e12")
    assert_cl_zero(grade(Cl3, B_ccw_mir * (v0_m * e2), 1) - (v0_m * B0_m * e1), "Mirror inward force along +e1")

    # 2.4.6 Outermorphism determinant & coordinate-free inverse on a general symbolic parametric 3x3 operator
    from sage.all import Matrix
    m11, m12, m13, m21, m22, m23, m31, m32, m33 = var("m11 m12 m13 m21 m22 m23 m31 m32 m33")
    M_lin = Matrix(SR, [[m11, m12, m13], [m21, m22, m23], [m31, m32, m33]])
    Mt_lin = M_lin.transpose()
    def om_vec(mat, vec):
        cs = [scalar_part(vec * e1), scalar_part(vec * e2), scalar_part(vec * e3)]
        res = mat * Matrix(SR, 3, 1, cs)
        return res[0, 0] * e1 + res[1, 0] * e2 + res[2, 0] * e3
    def om_biv(mat, biv):
        b23 = -scalar_part(biv * e23)
        b31 = -scalar_part(biv * e31)
        b12 = -scalar_part(biv * e12)
        return (
            b23 * grade(Cl3, om_vec(mat, e2) * om_vec(mat, e3), 2)
            + b31 * grade(Cl3, om_vec(mat, e3) * om_vec(mat, e1), 2)
            + b12 * grade(Cl3, om_vec(mat, e1) * om_vec(mat, e2), 2)
        )
    det_M = M_lin.det()
    f_I3 = grade(Cl3, om_vec(M_lin, e1) * om_vec(M_lin, e2) * om_vec(M_lin, e3), 3)
    assert_cl_zero(f_I3 - det_M * I3, "Outermorphism f(I) = det(f) I")
    a_inv_f = (SR(1) / det_M) * om_biv(Mt_lin, a * I3) * (-I3)
    assert_cl_zero(om_vec(M_lin, a_inv_f) - a, "Outermorphism inverse f(f^{-1}(a)) == a")

    # 2.2.3 Non-simple bivector in R^4: J = e1^f1 + e2^f2 => J^2 = -2 + 2 e1 f1 e2 f2
    Q4_ns = QuadraticForm(SR, 4, [1, 0, 0, 0, 1, 0, 0, 1, 0, 1])
    Cl4_ns = CliffordAlgebra(Q4_ns)
    e1_4, f1_4, e2_4, f2_4 = Cl4_ns.gens()
    J_ns = e1_4 * f1_4 + e2_4 * f2_4
    assert_cl_zero(J_ns * J_ns - (-2 + 2 * e1_4 * f1_4 * e2_4 * f2_4), "R^4 non-simple bivector square")

    return {
        "I3_square": -1,
        "bac_cab_and_grade_involution": "verified",
        "rot_scale_operator": "a^{-1} b = (|b|/|a|) exp(B theta) verified",
        "bivector_mirror_and_universal_nMn": "M' = n M* n & duality contractions verified",
        "magnetic_force_sign_and_outermorphism": "v x_3 B = +B_biv . v, outermorphism inverse & R^4 non-simple bivector verified",
        "quaternion_iso": "i=-e23, j=-e31, k=-e12 -> i^2=j^2=k^2=ijk=-1",
    }


# ==============================================================================
# Suite 2: Frenet-Serret + Darboux, Projectile & Median, Twin-Spinor Oscillator
# ==============================================================================
def check_frenet_projectile_and_oscillator() -> Dict[str, Any]:
    Cl3, (e1, e2, e3) = make_cl3()
    e12 = e1 * e2
    rho, v_spd, t = var("rho v_spd t")

    # 1. Frenet-Serret curvature sign & 3D Darboux bivector on circular helix
    theta_fn = v_spd * t / rho
    vhat = -sin(theta_fn) * e1 + cos(theta_fn) * e2
    dvhat_dt = cl_diff(Cl3, vhat, t)
    Om_v = grade(Cl3, vhat * dvhat_dt, 2)
    assert_cl_zero(Om_v - (v_spd / rho) * e12)
    assert_cl_zero(dvhat_dt - grade(Cl3, vhat * Om_v, 1))
    assert_cl_zero(dvhat_dt - (v_spd / rho) * (vhat * e12))
    assert_cl_zero(dvhat_dt + (v_spd / rho) * (e12 * vhat))

    # 3D Helix Darboux check: r(s) = R_h cos(w s) e1 + R_h sin(w s) e2 + h_pitch * s e3
    s, a_h, b_h = var("s a_h b_h")
    denom_h = sqrt(a_h**2 + b_h**2)
    th_s = s / denom_h
    T_h = (-a_h * sin(th_s) * e1 + a_h * cos(th_s) * e2 + b_h * e3) / denom_h
    dT_ds = cl_diff(Cl3, T_h, s)
    kappa = a_h / (a_h**2 + b_h**2)
    tau = b_h / (a_h**2 + b_h**2)
    N_h = -cos(th_s) * e1 - sin(th_s) * e2
    B_h = (b_h * sin(th_s) * e1 - b_h * cos(th_s) * e2 + a_h * e3) / denom_h
    Om_FS = kappa * grade(Cl3, T_h * N_h, 2) + tau * grade(Cl3, N_h * B_h, 2)
    assert_cl_zero(dT_ds - grade(Cl3, T_h * Om_FS, 1), "dT/ds = T . Omega_FS")
    assert_cl_zero(cl_diff(Cl3, N_h, s) - grade(Cl3, N_h * Om_FS, 1), "dN/ds = N . Omega_FS")
    assert_cl_zero(cl_diff(Cl3, B_h, s) - grade(Cl3, B_h * Om_FS, 1), "dB/ds = B . Omega_FS")

    # 2. Projectile parallelogram & Thales right-triangle median angle bisector
    v0x, v0y, g_val, t_var, m_val = var("v0x v0y g t m")
    v0 = v0x * e1 + v0y * e2
    g = -g_val * e2
    v = v0 + g * t_var
    r = v0 * t_var + SR(1) / 2 * g * t_var**2
    lhs = (v - v0) * (v + v0)
    rhs = 2 * g * r
    assert_cl_zero(lhs - rhs, "Parallelogram identity (v-v0)(v+v0)=2gr")
    assert SR(scalar_part(lhs) - 2 * scalar_part(g * r)).simplify_full().is_zero()
    assert_cl_zero(
        SR(1) / 2 * m_val * grade(Cl3, v0 * v, 2) - SR(1) / 2 * grade(Cl3, r * (m_val * g), 2),
        "Time-average torque bivector identity",
    )

    from scipy.optimize import minimize_scalar
    alpha = math.radians(20.0)
    v0_mag = 30.0
    g_num = 9.81
    beta_opt = math.pi / 4.0 + alpha / 2.0
    R_max_analytic = v0_mag**2 / (g_num * (1.0 + math.sin(alpha)))

    def slope_range(beta_val: float) -> float:
        tf_b = 2.0 * v0_mag * math.sin(beta_val - alpha) / (g_num * math.cos(alpha))
        return v0_mag * math.cos(beta_val) * tf_b / math.cos(alpha)

    opt_res = minimize_scalar(lambda b: -slope_range(b), bounds=(alpha + 1e-4, math.pi / 2.0 - 1e-4), method="bounded", options={"xatol": 1e-13})
    assert opt_res.success
    R_num = -float(opt_res.fun)
    opt_err_m = abs(R_num - R_max_analytic)
    assert abs(opt_res.x - beta_opt) < 1e-9, f"Numerical optimal angle mismatch: {opt_res.x} vs {beta_opt}"
    assert opt_err_m < 1e-10, f"Numerical max range mismatch: {R_num} vs {R_max_analytic}"

    t_f = 2.0 * v0_mag * math.sin(beta_opt - alpha) / (g_num * math.cos(alpha))
    v0_opt = np.array([v0_mag * math.cos(beta_opt), v0_mag * math.sin(beta_opt)])
    v_end = v0_opt + np.array([0.0, -g_num * t_f])
    assert abs(float(np.dot(v0_opt, v_end))) < 1e-12, "At envelope optimum, v0 . v = 0"
    r_end = 0.5 * (v0_opt + v_end) * t_f
    r_num = float(np.hypot(r_end[0], r_end[1]))
    assert abs(r_num - R_max_analytic) < 1e-12
    assert abs(math.atan2(r_end[1], r_end[0]) - alpha) < 1e-12
    # Sufficiency check on envelope boundary: double root t* = sqrt(2 |r| / |g|) > 0 yields real v0
    t_star = math.sqrt(2.0 * R_max_analytic / g_num)
    assert abs(t_star - t_f) < 1e-12

    # 3. Planar circular-phasor general damped elliptical oscillator solution:
    # r(t) = exp(-gam*t/2) * (r_plus * exp(wd * e12 * t) + r_minus * exp(-wd * e12 * t))
    gam, wd = var("gamma omega_d")
    w0_sq = wd**2 + gam**2 / 4
    px_p, py_p, px_m, py_m = var("px_p py_p px_m py_m")
    r_plus = px_p * e1 + py_p * e2
    r_minus = px_m * e1 + py_m * e2
    from sage.all import exp

    exp_d = exp(-gam * t / 2)
    r_osc = exp_d * (
        r_plus * (cos(wd * t) + e12 * sin(wd * t))
        + r_minus * (cos(wd * t) - e12 * sin(wd * t))
    )
    dr_osc = cl_diff(Cl3, r_osc, t)
    ddr_osc = cl_diff(Cl3, dr_osc, t)
    ode_res = ddr_osc + gam * dr_osc + w0_sq * r_osc
    assert_cl_zero(ode_res, "Planar phasor damped elliptical oscillator solves ODE identically")

    # Exercise 3.8: compare the two grades separately, starting at the origin.
    ax, ay, gx, gy, tau, drag = sp.symbols("ax ay gx gy tau drag", real=True)
    initial, gravity = sp.Matrix([ax, ay]), sp.Matrix([gx, gy])
    decay = sp.exp(-drag * tau)
    ht = (1 - decay) / drag
    vel = decay * initial + ht * gravity
    pos = ht * initial + (tau - ht) * gravity / drag
    assert (pos.diff(tau) - vel).applyfunc(sp.simplify).is_zero_matrix
    assert sp.simplify(vel.row_join(initial).det() - gravity.row_join(pos).det()) == 0
    work = vel.dot(vel) - initial.dot(initial) - 2 * gravity.dot(pos)
    assert work.subs(tau, 0) == 0
    assert sp.simplify(work.diff(tau) + 2 * drag * vel.dot(vel)) == 0

    return {
        "linear_drag_wedge_and_dissipation": "verified",
        "osculating_frame_and_3d_curvature_bivector": "verified",
        "projectile_right_triangle_orthogonality_dot": float(np.dot(v0_opt, v_end)),
        "inclined_plane_max_range_m": R_max_analytic,
        "inclined_plane_opt_err_m": opt_err_m,
        "planar_phasor_damped_oscillator_ode": "verified",
    }


# ==============================================================================
# Suite 3: Cartan Rotors, Real ZYZ Gimbal Lock, Rotating Frames & Foucault
# ==============================================================================
def check_rotors_zyz_and_noninertial() -> Dict[str, Any]:
    Cl3, (e1, e2, e3) = make_cl3()
    e12, e23, e31 = e1 * e2, e2 * e3, e3 * e1
    I3 = e1 * e2 * e3
    th, w, t = var("theta omega t")

    # 1. Double reflection active rotor R = n m = exp(-1/2 B theta)
    m = e1
    n = cos(th / 2) * e1 + sin(th / 2) * e2
    R = n * m
    Rrev = reversion(Cl3, R)
    assert scalar_part(R * Rrev) == 1
    assert_cl_zero(R * e1 * Rrev - (cos(th) * e1 + sin(th) * e2))
    assert_cl_zero(cl_subs(Cl3, R, {th: 2 * pi}) + 1)
    assert_cl_zero(cl_subs(Cl3, R, {th: 4 * pi}) - 1)

    # 2. Rotor kinematics with TIME-VARYING angular velocity (testing Euler acceleration r_b . Om_dot!)
    alpha_ang = var("alpha_ang")
    phi_t = w * t + SR(1) / 2 * alpha_ang * t**2
    R_t = cos(phi_t / 2) - e12 * sin(phi_t / 2)
    R_t_rev = reversion(Cl3, R_t)
    dR_dt = cl_diff(Cl3, R_t, t)
    Om_s = -2 * dR_dt * R_t_rev
    assert_cl_zero(Om_s - (w + alpha_ang * t) * e12)
    Om_b = R_t_rev * Om_s * R_t
    dOm_b = cl_diff(Cl3, Om_b, t)
    assert_cl_zero(dOm_b - alpha_ang * e12)

    # General body-frame trajectory r_b(t): verify d^2/dt^2(R r_b R~) = R (D_t^2 r_b) R~
    c1, c2, v1, v2, a1, a2 = var("c1 c2 v1 v2 a1 a2")
    r_b_expr = (c1 + v1 * t + SR(1) / 2 * a1 * t**2) * e1 + (c2 + v2 * t + SR(1) / 2 * a2 * t**2) * e2 + t * e3
    r_s_expr = R_t * r_b_expr * R_t_rev
    dd_r_s = cl_diff(Cl3, cl_diff(Cl3, r_s_expr, t), t)

    dr_b = cl_diff(Cl3, r_b_expr, t)
    D1_rb = dr_b + grade(Cl3, r_b_expr * Om_b, 1)
    D2_rb = cl_diff(Cl3, D1_rb, t) + grade(Cl3, D1_rb * Om_b, 1)
    assert_cl_zero(dd_r_s - R_t * D2_rb * R_t_rev, "d^2/dt^2(R r_b R~) == R (D_t^2 r_b) R~ with Euler term")

    # 2b. Non-abelian 3D axis-varying ZYZ Euler-angle rotor factorization in Cl3:
    #     R(psi, theta, phi) = exp(-psi/2 e12) exp(-theta/2 e31) exp(-phi/2 e12)
    psi_s, th_s, phi_s, dpsi_s, dth_s, dphi_s = var("psi_s th_s phi_s dpsi_s dth_s dphi_s")
    Rz1 = cos(psi_s / 2) - e12 * sin(psi_s / 2)
    Ry2 = cos(th_s / 2) - e31 * sin(th_s / 2)
    Rz3 = cos(phi_s / 2) - e12 * sin(phi_s / 2)
    R_zyz = Rz1 * Ry2 * Rz3
    R_zyz_rev = reversion(Cl3, R_zyz)
    dR_zyz = (
        cl_diff(Cl3, R_zyz, psi_s) * dpsi_s
        + cl_diff(Cl3, R_zyz, th_s) * dth_s
        + cl_diff(Cl3, R_zyz, phi_s) * dphi_s
    )
    Om_s_zyz = -2 * dR_zyz * R_zyz_rev
    Om_b_zyz = -2 * R_zyz_rev * dR_zyz
    om_s_vec = -I3 * Om_s_zyz
    om_b_vec = -I3 * Om_b_zyz
    om_s_exp = (
        (-dth_s * sin(psi_s) + dphi_s * sin(th_s) * cos(psi_s)) * e1
        + (dth_s * cos(psi_s) + dphi_s * sin(th_s) * sin(psi_s)) * e2
        + (dpsi_s + dphi_s * cos(th_s)) * e3
    )
    om_b_exp = (
        (-dpsi_s * sin(th_s) * cos(phi_s) + dth_s * sin(phi_s)) * e1
        + (dpsi_s * sin(th_s) * sin(phi_s) + dth_s * cos(phi_s)) * e2
        + (dpsi_s * cos(th_s) + dphi_s) * e3
    )

    def _assert_trig_cl_zero(expr, msg):
        for m_k, c_k in expr.monomial_coefficients().items():
            if not SR(c_k).trig_reduce().expand().is_zero():
                raise AssertionError(f"Non-zero ZYZ monomial {m_k}: {SR(c_k).trig_reduce()}. {msg}")

    _assert_trig_cl_zero(R_zyz * R_zyz_rev - 1, "ZYZ rotor R R~ == 1")
    _assert_trig_cl_zero(om_s_vec - om_s_exp, "Non-abelian ZYZ spatial angular velocity vector")
    _assert_trig_cl_zero(om_b_vec - om_b_exp, "Non-abelian ZYZ body angular velocity vector")
    # Also check inverse rate equations exhibiting 1/sin(theta) & cot(theta) singularity:
    wsx, wsy, wsz = scalar_part(om_s_exp * e1), scalar_part(om_s_exp * e2), scalar_part(om_s_exp * e3)
    assert (dth_s - (-wsx * sin(psi_s) + wsy * cos(psi_s))).trig_reduce().expand().is_zero(), "ZYZ inverse theta_dot"
    assert (dphi_s * sin(th_s) - (wsx * cos(psi_s) + wsy * sin(psi_s))).trig_reduce().expand().is_zero(), (
        "ZYZ inverse phi_dot 1/sin(th)"
    )
    assert (
        dpsi_s * sin(th_s) - (wsz * sin(th_s) - (wsx * cos(psi_s) + wsy * sin(psi_s)) * cos(th_s))
    ).trig_reduce().expand().is_zero(), "ZYZ inverse psi_dot cot(th)"

    # 3. Real ZYZ Euler inversion spike near theta_min = 2 deg along constant-speed SLERP
    def mul_even(a, b):
        a0, a1, a2, a3 = a
        b0, b1, b2, b3 = b
        return np.array([
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 - (a2 * b3 - a3 * b2),
            a0 * b2 + a2 * b0 - (a3 * b1 - a1 * b3),
            a0 * b3 + a3 * b0 - (a1 * b2 - a2 * b1),
        ])

    def rotor_to_mat(Rv):
        wq, xq, yq, zq = Rv[0], -Rv[1], -Rv[2], -Rv[3]
        return np.array([
            [1 - 2 * (yq**2 + zq**2), 2 * (xq * yq - zq * wq), 2 * (xq * zq + yq * wq)],
            [2 * (xq * yq + zq * wq), 1 - 2 * (xq**2 + zq**2), 2 * (yq * zq - xq * wq)],
            [2 * (xq * zq - yq * wq), 2 * (yq * zq + xq * wq), 1 - 2 * (xq**2 + yq**2)],
        ])

    ts_num = np.linspace(0.0, 1.0, 501)
    th_min = math.radians(2.0)
    R_mid = np.array([math.cos(th_min / 2), math.sin(th_min / 2), 0.0, 0.0])
    ang_sweep = math.radians(60.0)
    psis = []
    for tv in ts_num:
        phi_v = (tv - 0.5) * ang_sweep
        R_y = np.array([math.cos(phi_v / 2), 0.0, math.sin(phi_v / 2), 0.0])
        M = rotor_to_mat(mul_even(R_y, R_mid))
        psis.append(math.atan2(M[1, 2], M[0, 2]))
    psis = np.unwrap(np.array(psis))
    psi_dot_ratio = np.max(np.abs(np.gradient(psis, ts_num)) / ang_sweep)
    assert psi_dot_ratio > 25.0, f"Expected real ZYZ gimbal spike > 25, got {psi_dot_ratio}"

    # 4. Coriolis eastward deflection (1/3 factor) & Foucault precession rate
    lam_lat, w_earth, g_val, h_val = var("lambda_lat w_earth g h")
    # Local ENU basis: e1=East, e2=North, e3=Up, I3 = e1 e2 e3
    k_axis = sin(lam_lat) * e3 + cos(lam_lat) * e2
    Om_earth = w_earth * I3 * k_axis
    v_fall = -g_val * t * e3
    a_cor = -2 * grade(Cl3, v_fall * Om_earth, 1)
    assert_cl_zero(a_cor - 2 * g_val * w_earth * cos(lam_lat) * t * e1, "Eastward Coriolis accel")
    from sage.all import assume as _assume, forget as _forget
    tau_d = var("tau_d")
    _assume(g_val > 0, h_val > 0)
    try:
        t_fall_sym = sqrt(2 * h_val / g_val)
        x_east_sym = integral(integral(scalar_part(a_cor * e1), (t, 0, tau_d)), (tau_d, 0, t_fall_sym))
        x_east_exp = SR(1) / 3 * w_earth * cos(lam_lat) * sqrt(8 * h_val**3 / g_val)
        assert _is_expr_zero((x_east_sym - x_east_exp).canonicalize_radical()), "Eastward deflection 1/3 factor"
    finally:
        _forget()

    # Foucault horizontal equation: I_h = e1 * e2
    I_h = e1 * e2
    w_F = w_earth * sin(lam_lat)
    w0_pend = var("omega_0")
    u_x, u_y = var("u_x u_y")
    # Check small-omega_F limit: u(t) = (cos(w0 t) e1) => r_b(t) = u(t) * exp(-w_F I_h t)
    u_vec = cos(w0_pend * t) * e1 + SR(1) / 2 * sin(w0_pend * t) * e2
    r_pend = u_vec * (cos(w_F * t) - I_h * sin(w_F * t))
    dd_r_pend = cl_diff(Cl3, cl_diff(Cl3, r_pend, t), t)
    d_r_pend = cl_diff(Cl3, r_pend, t)
    foucault_res = dd_r_pend + 2 * w_F * (d_r_pend * I_h) + w0_pend**2 * r_pend
    # Exact residual is +w_F^2 * r_pend!
    assert_cl_zero(foucault_res - (w_F**2 * r_pend), "Foucault rotor exact up to O(w_F^2)")

    return {
        "rotor_formula": "x'' = R x R~ with R = nm = exp(-B*theta/2) verified",
        "spin3_double_cover": "R(2pi)=-1, R(4pi)=+1 verified",
        "zyz_rotor_factorization_and_kinematics": "non-abelian ZYZ R=Rz Ry Rz & 1/sin(th) inverse rates verified",
        "zyz_real_gimbal_spike_ratio": float(psi_dot_ratio),
        "covariant_rotating_derivative": "verified",
        "eastward_deflection_and_rotating_pendulum": "verified",
    }


# ==============================================================================
# Suite 4: Inertia Operator, Energy Trace, Heavy Top Commutator & Dzhanibekov
# ==============================================================================
def check_rigid_body_and_dzhanibekov() -> Dict[str, Any]:
    Cl3, (e1, e2, e3) = make_cl3()
    e12, e23, e31 = e1 * e2, e2 * e3, e3 * e1
    I3 = e1 * e2 * e3

    rx, ry, rz, w1, w2, w3, L1, L2, L3 = var("rx ry rz w1 w2 w3 L1 L2 L3")
    r = rx * e1 + ry * e2 + rz * e3
    Om = w1 * e23 + w2 * e31 + w3 * e12

    # 1. Inertia operator exact identity: r ^ (r . Om) = 1/2 (r^2 Om - r Om r)
    r_dot_Om = grade(Cl3, r * Om, 1)
    L_def = grade(Cl3, r * r_dot_Om, 2)
    L_id = SR(1) / 2 * (r * r * Om - r * Om * r)
    assert_cl_zero(L_def - L_id, "Inertia bivector formula")
    w_vec = w1 * e1 + w2 * e2 + w3 * e3
    L_gibbs_dual = I3 * ((rx**2 + ry**2 + rz**2) * w_vec - (rx * w1 + ry * w2 + rz * w3) * r)
    assert_cl_zero(L_def - L_gibbs_dual)

    # Rotational kinetic energy trace identity: 1/2 (r . Om)^2 == -1/2 <L Om>_0
    T_direct = SR(1) / 2 * scalar_part(r_dot_Om * r_dot_Om)
    T_trace = -SR(1) / 2 * scalar_part(L_def * Om)
    assert _is_expr_zero(T_direct - T_trace), "Kinetic energy T = -1/2 <L Om>_0"

    # Symmetry & positive-definiteness of I(Om): -<Om1 I(Om2)>_0 == (r.Om1).(r.Om2)
    u1_s, u2_s, u3_s = var("u1_s u2_s u3_s")
    Om2 = u1_s * e23 + u2_s * e31 + u3_s * e12
    I_Om2 = grade(Cl3, r * grade(Cl3, r * Om2, 1), 2)
    assert _is_expr_zero(-scalar_part(Om * I_Om2) - scalar_part(r_dot_Om * grade(Cl3, r * Om2, 1))), "Inertia symmetry"

    # Bivector parallel-axis theorem on two-mass system: I_O(Om) == I_cm(Om) + M R_cm ^ (R_cm . Om)
    m_a, m_b = var("m_a m_b")
    Rx_cm, Ry_cm, Rz_cm, dx_p, dy_p, dz_p = var("Rx_cm Ry_cm Rz_cm dx_p dy_p dz_p")
    R_cm = Rx_cm * e1 + Ry_cm * e2 + Rz_cm * e3
    d_p = dx_p * e1 + dy_p * e2 + dz_p * e3
    r1_pa = R_cm + m_b * d_p
    r2_pa = R_cm - m_a * d_p
    def inertia_pt(m_pt, rv, Om_v):
        return m_pt * grade(Cl3, rv * grade(Cl3, rv * Om_v, 1), 2)
    I_O_tot = inertia_pt(m_a, r1_pa, Om) + inertia_pt(m_b, r2_pa, Om)
    I_cm_tot = inertia_pt(m_a, m_b * d_p, Om) + inertia_pt(m_b, -m_a * d_p, Om)
    I_shift = inertia_pt(m_a + m_b, R_cm, Om)
    assert_cl_zero(I_O_tot - (I_cm_tot + I_shift), "Bivector parallel-axis theorem")

    # Counterexample for on-axis particle
    L_on_axis_true = cl_subs(Cl3, L_id, {rx: 0, ry: 0, rz: 1, w1: 0, w2: 0, w3: 1})
    assert_cl_zero(L_on_axis_true, "On-axis particle contributes zero inertia")

    # 2. Body-frame Euler commutator matches Gibbs cross product
    Lb = L1 * e23 + L2 * e31 + L3 * e12
    comm_b = SR(1) / 2 * (Lb * Om - Om * Lb)
    gibbs_biv = (w2 * L3 - w3 * L2) * e23 + (w3 * L1 - w1 * L3) * e31 + (w1 * L2 - w2 * L1) * e12
    assert_cl_zero(comm_b - gibbs_biv, "Euler commutator matches Gibbs cross product")

    # 3. Heavy symmetric top fast-spin precession commutator & exact steady precession quadratic!
    # Tilt angle theta in yz plane (rotor R = exp(+theta/2 * e23) tilts e3 -> -sin(th)e2 + cos(th)e3,
    # wait: let's tilt e3 -> sin(th) e2 + cos(th) e3 via R = exp(-1/2 * (-th) * e23)?
    # Check: e23 = e2 e3. (e3) e23 = -e2! So R = exp(-1/2 * (-th) * e23) = cos(th/2) + sin(th/2) e23
    # rotates e3 -> cos(th) e3 - sin(th) e2; and R = exp(-1/2 * th * e23) rotates e2 -> e3, wait:
    # Let us use s_hat = sin(th)*e1 + cos(th)*e3 (in xz plane)!
    # Symmetry plane bivector: I_sym = I3 * s_hat = sin(th)*e23 + cos(th)*e12 !
    # Let us verify I3 * s_hat = sin(th)*e23 + cos(th)*e12 and L_s x Om_p = N_s!
    th_top, w_s, w_p, I_par, I_perp, Mgl = var("theta_top w_s w_p I_par I_perp Mgl")
    s_hat = sin(th_top) * e1 + cos(th_top) * e3
    L_fast = I_par * w_s * (I3 * s_hat)  # = I_par * w_s * (sin(th)*e23 + cos(th)*e12)
    Om_prec = w_p * e12
    N_grav = grade(Cl3, s_hat * (-Mgl * e3), 2)  # = -Mgl * sin(th) * e13 = +Mgl * sin(th) * e31!
    # Wait: check sign of L_s_dot = L_s x Om_p (because L_s(t) = R_p L_0 R_p~ => dL_s/dt = -1/2(Om_p L_s - L_s Om_p) = L_s x Om_p)!
    L_fast_dot = SR(1) / 2 * (L_fast * Om_prec - Om_prec * L_fast)
    assert_cl_zero(
        L_fast_dot - (I_par * w_s * w_p * sin(th_top)) * e31,
        "Fast top L_s x Om_p must lie in e31 horizontal-precession plane",
    )
    assert_cl_zero(N_grav - Mgl * sin(th_top) * e31, "Gravity torque N_s = Mgl sin(th) e31")
    # Equating L_fast_dot == N_grav gives w_p = Mgl / (I_par * w_s) with sin(th) cancelling identically!

    # Steady precession in the precessing meridian frame (tilted by R_tilt, NOT spinning at w_s, so dL_mer/dt = 0):
    R_tilt = cos(th_top / 2) - sin(th_top / 2) * e31
    assert_cl_zero(R_tilt * e3 * reversion(Cl3, R_tilt) - s_hat, "R_tilt e3 R_tilt~ = s_hat")
    Om_prec_mer = reversion(Cl3, R_tilt) * (w_p * e12) * R_tilt
    Om_total_mer = Om_prec_mer + w_s * e12  # total angular velocity expressed in meridian frame
    w1_m = -scalar_part(Om_total_mer * e23)
    w2_m = -scalar_part(Om_total_mer * e31)
    w3_m = -scalar_part(Om_total_mer * e12)
    L_mer = I_perp * w1_m * e23 + I_perp * w2_m * e31 + I_par * w3_m * e12
    N_mer = reversion(Cl3, R_tilt) * N_grav * R_tilt
    # Since L_s = R_prec L_mer R_prec~ with d(L_mer)/dt = 0, Newton's law dL_s/dt = N_s gives L_mer x Om_prec_mer = N_mer
    steady_res = SR(1) / 2 * (L_mer * Om_prec_mer - Om_prec_mer * L_mer) - N_mer
    c_e31 = scalar_part(steady_res * (-e31))
    expected_quad = sin(th_top) * (I_perp * w_p**2 * cos(th_top) - I_par * (w_s + w_p * cos(th_top)) * w_p + Mgl)
    # Note steady_res = +(I_par (w_s + w_p cos th) w_p - I_perp w_p^2 cos th - Mgl) sin(th) e31 = -expected_quad * e31
    diff_quad = sp.simplify(sp.expand_trig(sp.sympify(str((c_e31 + expected_quad).subs({th_top: 2 * var("h_th")})))))
    assert diff_quad == 0, f"Steady precession quadratic mismatch: {c_e31} vs -{expected_quad}"
    # Conserved total axial spin w3 = w_s + w_p cos(th_top) quadratic check:
    w3_cons = var("w3_cons")
    expected_w3_quad = sin(th_top) * (I_perp * cos(th_top) * w_p**2 - I_par * w3_cons * w_p + Mgl)
    diff_w3 = sp.simplify(sp.expand_trig(sp.sympify(str((c_e31.subs({w_s: w3_cons - w_p * cos(th_top)}) + expected_w3_quad).subs({th_top: 2 * var("h_th")})))))
    assert diff_w3 == 0, "Conserved w3 heavy-top quadratic mismatch"

    # 4. Numerical comparison: Lie-group Rotor RK4 vs Naive 3x3 Matrix RK4 over 40 s Dzhanibekov
    I_vals = np.array([1.0, 4.0, 4.8])
    # The mass second moments must be nonnegative in every principal direction.
    moments = I_vals.sum() / 2 - I_vals
    assert np.all(moments >= 0) and np.all(I_vals > 0)
    assert np.allclose(moments.sum() - moments, I_vals)

    def cl3_even_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a0, a1, a2, a3 = a
        b0, b1, b2, b3 = b
        return np.array([
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 - (a2 * b3 - a3 * b2),
            a0 * b2 + a2 * b0 - (a3 * b1 - a1 * b3),
            a0 * b3 + a3 * b0 - (a1 * b2 - a2 * b1),
        ])

    def euler_omega_dot(w_b: np.ndarray) -> np.ndarray:
        return np.array([
            (I_vals[1] - I_vals[2]) * w_b[1] * w_b[2] / I_vals[0],
            (I_vals[2] - I_vals[0]) * w_b[2] * w_b[0] / I_vals[1],
            (I_vals[0] - I_vals[1]) * w_b[0] * w_b[1] / I_vals[2],
        ])

    def rotor_exp_biv(b: np.ndarray) -> np.ndarray:
        ang = np.linalg.norm(b)
        if ang < 1e-14:
            return np.array([1.0, b[0], b[1], b[2]])
        s = math.sin(ang) / ang
        return np.array([math.cos(ang), b[0] * s, b[1] * s, b[2] * s])

    def skew(w_b: np.ndarray) -> np.ndarray:
        return np.array([[0.0, -w_b[2], w_b[1]], [w_b[2], 0.0, -w_b[0]], [-w_b[1], w_b[0], 0.0]])

    dt = 0.01
    steps = 4000
    w_r = np.array([0.08, 4.0, 0.05])
    R_cur = np.array([1.0, 0.0, 0.0, 0.0])
    w_m = w_r.copy()
    M_cur = np.eye(3)

    flips = 0
    prev_sign = math.copysign(1.0, w_r[1])
    max_rotor_norm_err = 0.0
    max_mat_orth_err = 0.0

    for _ in range(steps):
        k1 = euler_omega_dot(w_r)
        k2 = euler_omega_dot(w_r + 0.5 * dt * k1)
        k3 = euler_omega_dot(w_r + 0.5 * dt * k2)
        k4 = euler_omega_dot(w_r + dt * k3)
        w_next = w_r + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        step_rot = rotor_exp_biv(-0.5 * dt * 0.5 * (w_r + w_next))
        R_cur = cl3_even_mul(R_cur, step_rot)
        norm_err = abs(float(np.dot(R_cur, R_cur)) - 1.0)
        max_rotor_norm_err = max(max_rotor_norm_err, norm_err)

        if math.copysign(1.0, w_next[1]) != prev_sign and abs(w_next[1]) > 1.0:
            flips += 1
            prev_sign = math.copysign(1.0, w_next[1])
        w_r = w_next

        mk1 = M_cur @ skew(w_m)
        mk2 = (M_cur + 0.5 * dt * mk1) @ skew(w_m + 0.5 * dt * k1)
        mk3 = (M_cur + 0.5 * dt * mk2) @ skew(w_m + 0.5 * dt * k2)
        mk4 = (M_cur + dt * mk3) @ skew(w_m + dt * k3)
        M_cur = M_cur + (dt / 6.0) * (mk1 + 2 * mk2 + 2 * mk3 + mk4)
        w_m = w_next
        orth_err = float(np.linalg.norm(M_cur.T @ M_cur - np.eye(3)))
        max_mat_orth_err = max(max_mat_orth_err, orth_err)

    assert flips == 10
    assert max_rotor_norm_err < 1e-11

    # Example 4.4 heavy-top steady precession & sleeping threshold quantitative check
    M_ex, g_ex, l_ex = 3.0, 9.8, 0.01
    Iperp_ex, Ipar_ex = 6.0e-4, 4.0e-4
    Icm_ex = Iperp_ex - M_ex * l_ex**2
    assert Icm_ex >= Ipar_ex / 2 > 0
    assert math.isclose(Icm_ex, 3e-4)
    th0_ex = math.pi / 6.0
    w3_ex = 200.0
    Mgl_ex = M_ex * g_ex * l_ex
    w_sleep_ex = (2.0 / Ipar_ex) * math.sqrt(Iperp_ex * Mgl_ex)
    w3_crit_ex = (2.0 / Ipar_ex) * math.sqrt(Iperp_ex * Mgl_ex * math.cos(th0_ex))
    a_q = Iperp_ex * math.cos(th0_ex)
    b_q = -Ipar_ex * w3_ex
    disc_q = math.sqrt(b_q**2 - 4.0 * a_q * Mgl_ex)
    wp_slow_ex = (-b_q - disc_q) / (2.0 * a_q)
    wp_fast_ex = (-b_q + disc_q) / (2.0 * a_q)
    assert abs(Mgl_ex - 0.294) < 1e-12
    assert abs(w_sleep_ex - 66.40783086353596) < 1e-10
    assert abs(w3_crit_ex - 61.79945008403694) < 1e-10
    assert abs(a_q * wp_slow_ex**2 + b_q * wp_slow_ex + Mgl_ex) < 1e-12
    assert abs(a_q * wp_fast_ex**2 + b_q * wp_fast_ex + Mgl_ex) < 1e-12
    assert abs(wp_slow_ex - 3.7671773074084585) < 1e-10 and abs(wp_fast_ex - 150.19289447649177) < 1e-10

    # Independent event detection for Exercise 4.7, without the lab's hysteresis.
    events = solve_ivp(lambda t, w: euler_omega_dot(w), (0.0, 40.0), [0.08, 4.0, 0.05],
                       events=lambda t, w: w[1], method="DOP853", rtol=1e-11, atol=1e-13)
    crossings = events.t_events[0]
    assert events.success and len(crossings) == flips == 10
    assert np.allclose(np.diff(crossings), 3.93020837, rtol=0, atol=1e-7)

    return {
        "flip_interval_s": round(float(np.mean(np.diff(crossings))), 7),
        "inertia_and_kinetic_energy_trace": "verified",
        "heavy_top_commutator_and_steady_quadratic": "verified",
        "principal_moments": I_vals.tolist(),
        "ex44_cm_transverse_inertia": Icm_ex,
        "intermediate_axis_flips_in_40s": flips,
        "group_rotor_max_norm_err": max_rotor_norm_err,
        "naive_matrix_explicit4_orth_err": max_mat_orth_err,
        "ex44_heavy_top_wp_slow": wp_slow_ex,
        "ex44_heavy_top_wp_fast": wp_fast_ex,
        "ex44_w_sleep": w_sleep_ex,
    }


# ==============================================================================
# Suite 5: Kepler Hodograph, Rutherford (+/- k), GR Mercury, KS Spinor ODE
# ==============================================================================
def check_kepler_rutherford_mercury_ks() -> Dict[str, Any]:
    Cl3, (e1, e2, e3) = make_cl3()
    e12, e23, e31 = e1 * e2, e2 * e3, e3 * e1

    # 1. Non-tautological Kepler first integral & DOP853 numerical hodograph verification
    # 1a. Symbolic first integral from Newton's equation m vdot = -k rhat / r^2:
    t_k, m_k_s, k_val, L_val, eps_val, th = var("t_k m_k_s k_val L_val eps theta")
    r_ft = function("r_ft")(t_k)
    th_ft = function("th_ft")(t_k)
    rhat_t = cos(th_ft) * e1 + sin(th_ft) * e2
    drhat_dt = cl_diff(Cl3, rhat_t, t_k)
    r_vec_t = r_ft * rhat_t
    v_vec_t = cl_diff(Cl3, r_vec_t, t_k)
    L_biv_t = m_k_s * grade(Cl3, r_vec_t * v_vec_t, 2)
    assert_cl_zero(L_biv_t - m_k_s * (r_ft**2) * diff(th_ft, t_k) * e12, "L = m r^2 theta_dot e12")
    # Conservation of L requires r_ft^2 * th_ft'' + 2 * r_ft * r_ft' * th_ft' = 0; Newton eom gives v_dot = -(k / (m r^2)) rhat:
    vdot_newton = -(k_val / (m_k_s * r_ft**2)) * rhat_t
    d_Lv_minus_krhat_dt = L_biv_t * vdot_newton - k_val * drhat_dt
    assert_cl_zero(d_Lv_minus_krhat_dt, "d/dt(L v - k rhat) == 0 from Newton's inverse-square law")

    # 1b. Non-tautological numerical hodograph circle on actual DOP853 Newtonian trajectory (eps_gr = 0)
    mu_h, p_h, e_h = 1.0, 1.0, 0.55
    L_h = math.sqrt(mu_h * p_h)
    r_p_h = p_h / (1.0 + e_h)
    v_p_h = L_h / r_p_h
    T_h = 2.0 * math.pi * (p_h / (1.0 - e_h**2)) ** 1.5
    sol_h = solve_ivp(
        lambda _t, s: [s[2], s[3], -mu_h * s[0] / (s[0]**2 + s[1]**2)**1.5, -mu_h * s[1] / (s[0]**2 + s[1]**2)**1.5],
        (0.0, 2.5 * T_h),
        [r_p_h, 0.0, 0.0, v_p_h],
        method="DOP853",
        rtol=1e-12,
        atol=1e-13,
    )
    # Since L = +L_h e12 and L v = k (rhat + eps_vec) with eps_vec = e_h e1, center u = L^{-1} k eps_vec = -e12 * e_h * mu_h / L_h * e1 = +(mu_h * e_h / L_h) e2
    vx_num, vy_num = sol_h.y[2], sol_h.y[3]
    u_cx, u_cy = 0.0, mu_h * e_h / L_h
    hodo_radii = np.hypot(vx_num - u_cx, vy_num - u_cy)
    hodograph_num_err = float(np.max(np.abs(hodo_radii - mu_h / L_h)))
    assert hodograph_num_err < 1e-10, f"Numerical hodograph circle error too large: {hodograph_num_err}"

    # 2. Rutherford scattering spinor formula for BOTH attractive (k > 0) and repulsive (k < 0)
    # Wait: incoming along +e1 at impact parameter y = -b (below scatterer) -> r ^ v = (-b e2) ^ (+v0 e1) = +b v0 e12 => L = m b v0 e12!
    b_val, v0_spd, m_val, k_pos = var("b v0_spd m k_pos")
    L_ruth = m_val * b_val * v0_spd * e12
    vhat_0 = e1

    # Attractive (k = +k_pos > 0): particle pulls inward (+y direction when y = -b below origin!)
    denom_sq = (m_val * b_val * v0_spd**2) ** 2 + k_pos**2
    vhat_f_attr = ((-L_ruth * v0_spd - k_pos) * (L_ruth * v0_spd + k_pos) * vhat_0) / denom_sq
    cos_attr = scalar_part(vhat_f_attr * vhat_0)
    sin_attr = scalar_part(grade(Cl3, vhat_0 * vhat_f_attr, 2) * (-e12))
    tan_half_attr = ((1 - cos_attr) / sin_attr).simplify_full()
    assert (tan_half_attr - k_pos / (m_val * b_val * v0_spd**2)).simplify_full().is_zero()

    # Repulsive (k = -k_pos < 0): particle deflects outward (-y direction when y = -b below origin!)
    k_rep = -k_pos
    vhat_f_rep = ((-L_ruth * v0_spd - k_rep) * (L_ruth * v0_spd + k_rep) * vhat_0) / denom_sq
    cos_rep = scalar_part(vhat_f_rep * vhat_0)
    sin_rep = scalar_part(grade(Cl3, vhat_0 * vhat_f_rep, 2) * (-e12))
    # Deflection angle magnitude Theta = -atan2(sin_rep, cos_rep) > 0 since sin_rep < 0 (downward deflection)
    tan_half_rep = ((1 - cos_rep) / (-sin_rep)).simplify_full()
    assert (tan_half_rep - k_pos / (m_val * b_val * v0_spd**2)).simplify_full().is_zero()

    # 3. GR Mercury precession DOP853 numerical integration
    mu, p_orb, e_orb = 1.0, 1.0, 0.4
    L_ang = math.sqrt(mu * p_orb)
    eps_gr = 0.0005
    r_p = p_orb / (1.0 + e_orb)
    v_p = L_ang / r_p

    def rhs(_t, state):
        x, y, vx, vy = state
        r2 = x * x + y * y
        r = math.sqrt(r2)
        acc_mag = -(mu / r2 + 3.0 * eps_gr * L_ang**2 / (r2 * r2)) / r
        return [vx, vy, acc_mag * x, acc_mag * y]

    T_approx = 2.0 * math.pi * (p_orb / (1.0 - e_orb**2)) ** 1.5
    sol = solve_ivp(rhs, (0.0, 6.2 * T_approx), [r_p, 0.0, 0.0, v_p], method="DOP853", rtol=1e-12, atol=1e-13, max_step=T_approx / 400.0)
    rs = np.hypot(sol.y[0], sol.y[1])
    thetas = np.unwrap(np.arctan2(sol.y[1], sol.y[0]))
    peri_angles = []
    for idx in range(1, len(rs) - 1):
        if rs[idx] < rs[idx - 1] and rs[idx] < rs[idx + 1]:
            r_m1, r_0, r_p1 = rs[idx - 1], rs[idx], rs[idx + 1]
            t_m1, t_0, t_p1 = thetas[idx - 1], thetas[idx], thetas[idx + 1]
            denom = 2.0 * (r_m1 - 2.0 * r_0 + r_p1)
            if abs(denom) > 1e-18:
                peri_angles.append(float(t_0 + 0.5 * ((r_m1 - r_p1) / denom) * (t_p1 - t_m1)))
    dtheta_num = (peri_angles[-1] - peri_angles[0]) / (len(peri_angles) - 1) - 2.0 * math.pi
    dtheta_analytic = 6.0 * math.pi * eps_gr
    rel_err = abs(dtheta_num - dtheta_analytic) / dtheta_analytic
    assert rel_err < 0.015

    G_si, M_sun, c_si = 6.67430e-11, 1.98847e30, 2.99792458e8
    a_merc, e_merc, T_merc_yr = 5.790905e10, 0.205630, 0.2408467
    p_merc = a_merc * (1.0 - e_merc**2)
    arcsec_per_century = (6.0 * math.pi * G_si * M_sun / (c_si**2 * p_merc)) * (180.0 / math.pi) * 3600.0 * (100.0 / T_merc_yr)

    # 4. KS Spinor Regularization exact dynamical ODE proof
    u0, u1, u2, u3 = var("u0 u1 u2 u3")
    up0, up1, up2, up3 = var("up0 up1 up2 up3")
    U = u0 + u1 * e23 + u2 * e31 + u3 * e12
    Up = up0 + up1 * e23 + up2 * e31 + up3 * e12
    # Gauge condition: <Up e1 U~>_3 = 0  <=>  Up e1 U~ = U e1 Up~
    diff_gauge = Up * e1 * reversion(Cl3, U) - U * e1 * reversion(Cl3, Up)
    c123 = list(diff_gauge.monomial_coefficients().values())[0]
    sol_up0 = solve(c123 == 0, up0)[0].rhs()
    Up_g = cl_subs(Cl3, Up, {up0: sol_up0})

    r_vec = U * e1 * reversion(Cl3, U)
    r_scal = scalar_part(U * reversion(Cl3, U))
    rp = Up_g * e1 * reversion(Cl3, U) + U * e1 * reversion(Cl3, Up_g)
    assert_cl_zero(rp - 2 * Up_g * e1 * reversion(Cl3, U), "r' = 2 U' e1 U~")
    assert_cl_zero(rp * U * e1 - 2 * r_scal * Up_g, "r' U e1 = 2 r U'")

    W = reversion(Cl3, U) * Up_g
    assert_cl_zero(W * e1 - e1 * reversion(Cl3, W), "W e1 = e1 W~")
    dr_ds = scalar_part(W + reversion(Cl3, W))
    Up_sq = scalar_part(Up_g * reversion(Cl3, Up_g))
    assert_cl_zero(
        r_scal * (Up_g * e1 * reversion(Cl3, Up_g)) - dr_ds * (Up_g * e1 * reversion(Cl3, U)) + Up_sq * r_vec,
        "KS quadratic velocity-radius identity",
    )
    # Substitute U'' = (E/(2m)) U into Newton equation d^2 r / dt^2 = (r r'' - r_s r') / r^3:
    E_val, m_ks, k_ks = var("E_ks m_ks k_ks")
    lam_ks = E_val / (2 * m_ks)
    rpp_ks = 2 * (lam_ks * U * e1 * reversion(Cl3, U) + Up_g * e1 * reversion(Cl3, Up_g))
    newton_num = r_scal * rpp_ks - dr_ds * rp
    # Using energy relation 2 |U'|^2 - (E/m) r = k/m  =>  (E/m) r - 2 |U'|^2 = -k/m:
    assert_cl_zero(
        newton_num - (2 * lam_ks * r_scal - 2 * Up_sq) * r_vec,
        "U'' = (E/(2m)) U implies exactly d^2 r/dt^2 = -(k/m) r / r^3",
    )
    # Reverse-direction energy conservation check: d/ds (2 |U'|^2 - (E/m)|U|^2) == 0 along U'' = (E/(2m)) U
    Upp_eom = lam_ks * U
    d_energy_inv_ds = (
        4 * scalar_part(Upp_eom * reversion(Cl3, Up))
        - (E_val / m_ks) * scalar_part(Up * reversion(Cl3, U) + U * reversion(Cl3, Up))
    )
    assert _is_expr_zero(d_energy_inv_ds), "KS reverse-direction energy invariant d/ds(2|U'|^2 - (E/m)|U|^2) == 0"

    # 4b. General power-law potential V(r) = sgn(n) * C * r^n closed-orbit frequency ratio & KS orbital time equation
    r_p_var, n_pow, C_pot = var("r_p_var n_pow C_pot")
    V_pow = n_pow * C_pot * r_p_var**n_pow  # any sign convention where V'(r0) > 0 => C_pot * n_pow^2 > 0
    Vp = diff(V_pow, r_p_var)
    Vpp = diff(Vp, r_p_var)
    ratio_sq = (3 + r_p_var * Vpp / Vp).simplify_full()
    assert _is_expr_zero(ratio_sq - (n_pow + 2)), "Power-law radial/orbital frequency ratio^2 = n + 2"

    # Eccentric anomaly E_anom = 2 * w_reg * s => r = a(1 - e cos E_anom), dt = r dE_anom / (2 w_reg)
    from sage.all import assume, forget
    a_orb, e_ecc, E_anom, E_dum, k_orb, m_orb = var("a_orb e_ecc E_anom E_dum k_orb m_orb")
    assume(a_orb > 0, k_orb > 0, m_orb > 0, E_anom > 0)
    try:
        w_reg_sym = sqrt(k_orb / (4 * m_orb * a_orb))
        w_bar_sym = sqrt(k_orb / (m_orb * a_orb**3))
        r_anom = a_orb * (1 - e_ecc * cos(E_dum))
        t_anom = integral(r_anom / (2 * w_reg_sym), (E_dum, 0, E_anom))
        diff_time_eq = (w_bar_sym * t_anom - (E_anom - e_ecc * sin(E_anom))).canonicalize_radical().simplify_full()
    finally:
        forget()
    assert _is_expr_zero(diff_time_eq), "Orbital time equation w_bar * t = E - e sin E"

    return {
        "hodograph_circle_radius": "k/|L| exact & DOP853 numerical",
        "hodograph_numerical_max_err": hodograph_num_err,
        "inv_square_attractive_and_repulsive_scattering": "verified",
        "gr_precession_weak_field_toy_rel_err": rel_err,
        "mercury_gr_theory_arcsec_per_century": arcsec_per_century,
        "four_dim_spinor_regularization_and_orbital_time": "verified",
    }


# ==============================================================================
# Suite 6: Analytical Mechanics — Noether Theorem, Spin(3) Variation & Poisson
# ==============================================================================
def check_analytical_mechanics() -> Dict[str, Any]:
    Cl3, (e1, e2, e3) = make_cl3()
    e12, e23, e31 = e1 * e2, e2 * e3, e3 * e1

    # 1. Non-tautological Noether rotational invariance from an explicit central Lagrangian L(r^2, rdot^2)
    rx, ry, rz, vx_l, vy_l, vz_l, m_l, b1, b2, b3 = var("rx ry rz vx_l vy_l vz_l m_l b1 b2 b3")
    r = rx * e1 + ry * e2 + rz * e3
    v_l = vx_l * e1 + vy_l * e2 + vz_l * e3
    p = m_l * v_l
    B = b1 * e23 + b2 * e31 + b3 * e12
    r_sq_sym = rx**2 + ry**2 + rz**2
    V_cent = function("V_cent")(var("r_sq_arg"))
    # Explicit Lagrangian L = 1/2 m v^2 - V(r^2):
    L_lag_sym = SR(1) / 2 * m_l * (vx_l**2 + vy_l**2 + vz_l**2) - V_cent.subs({var("r_sq_arg"): r_sq_sym})
    dL_dr = diff(L_lag_sym, rx) * e1 + diff(L_lag_sym, ry) * e2 + diff(L_lag_sym, rz) * e3
    dL_dv = diff(L_lag_sym, vx_l) * e1 + diff(L_lag_sym, vy_l) * e2 + diff(L_lag_sym, vz_l) * e3
    r_dot_B = grade(Cl3, r * B, 1)
    v_dot_B = grade(Cl3, v_l * B, 1)
    # Variation delta L = dL/dr . (r . B) + dL/dv . (v . B) must vanish identically!
    delta_L_rot = scalar_part(dL_dr * r_dot_B) + scalar_part(dL_dv * v_dot_B)
    assert _is_expr_zero(delta_L_rot), "Central Lagrangian rotational variation delta L == 0"
    # Using Euler-Lagrange pdot = dL/dr, verify d/dt(p.(r.B)) = dL/dr.(r.B) + p.(v.B) == 0 and L_biv = r ^ p conservation
    L_biv = grade(Cl3, r * p, 2)
    assert _is_expr_zero(scalar_part(p * r_dot_B) + scalar_part(L_biv * B)), "p . (r . B) == -<(r^p) B>_0"
    assert_cl_zero(grade(Cl3, r * dL_dr, 2), "Ldot = r ^ (dL/dr) == 0")

    # 2. Spin(3) right-multiplicative variation R_eps = R * exp(-eps/2 * eta_b):
    # Verify delta Omega_b = d(eta_b)/dt + eta_b x Omega_b to O(eps),
    # and integration-by-parts cyclic trace yields dL_b/dt + L_b x Omega_b = N_b
    eps_v = var("eps_v")
    eta1, eta2, eta3, deta1, deta2, deta3 = var("eta1 eta2 eta3 deta1 deta2 deta3")
    w1, w2, w3, dw1, dw2, dw3 = var("w1 w2 w3 dw1 dw2 dw3")
    L1, L2, L3, N1, N2, N3 = var("L1 L2 L3 N1 N2 N3")

    Om_b = w1 * e23 + w2 * e31 + w3 * e12
    eta_b = eta1 * e23 + eta2 * e31 + eta3 * e12
    d_eta_b = deta1 * e23 + deta2 * e31 + deta3 * e12
    L_b = L1 * e23 + L2 * e31 + L3 * e12

    # Let R~ R_dot = -1/2 Om_b; under R_eps = R * (1 - eps/2 eta_b),
    # R_eps~ = (1 + eps/2 eta_b) R~, R_eps_dot = R_dot (1 - eps/2 eta_b) - eps/2 R d_eta_b
    # So Om_{b,eps} = -2 R_eps~ R_eps_dot = -2 (1 + eps/2 eta_b) [ -1/2 Om_b (1 - eps/2 eta_b) - eps/2 d_eta_b ]
    # O(eps) coefficient of Om_{b,eps}: d_eta_b + 1/2 (eta_b Om_b - Om_b eta_b) = d_eta_b + eta_b x Om_b = d_eta_b - Om_b x eta_b
    prod_eps = -2 * (1 + eps_v / 2 * eta_b) * (-SR(1) / 2 * Om_b * (1 - eps_v / 2 * eta_b) - eps_v / 2 * d_eta_b)
    delta_Om = sum(
        (diff(SR(c), eps_v).subs({eps_v: 0}) * Cl3.monomial(m_k) for m_k, c in prod_eps.monomial_coefficients().items()),
        Cl3.zero(),
    )
    expected_delta_Om = d_eta_b + SR(1) / 2 * (eta_b * Om_b - Om_b * eta_b)
    assert_cl_zero(delta_Om - expected_delta_Om, "delta Omega_b = eta_dot + eta_b x Omega_b")

    # Verify trace identity for variation: -<(eta_b x Om_b) L_b>_0 == +<eta_b (L_b x Om_b)>_0
    comm_eta_Om = SR(1) / 2 * (eta_b * Om_b - Om_b * eta_b)
    comm_L_Om = SR(1) / 2 * (L_b * Om_b - Om_b * L_b)
    assert _is_expr_zero(
        -scalar_part(comm_eta_Om * L_b) - scalar_part(eta_b * comm_L_Om)
    ), "Variation cyclic trace identity"

    # 2b. Reciprocal-basis multivector derivative: d_B <B C>_0 == +C (NOT C~)
    B_c1, B_c2, B_c3, C_c1, C_c2, C_c3, I1_v, I2_v, I3_v = var("B_c1 B_c2 B_c3 C_c1 C_c2 C_c3 I1_v I2_v I3_v")
    B_var = B_c1 * e23 + B_c2 * e31 + B_c3 * e12
    C_const = C_c1 * e23 + C_c2 * e31 + C_c3 * e12
    recip_biv = (-e23, -e31, -e12)
    for e_up, e_dn in zip(recip_biv, (e23, e31, e12)):
        assert scalar_part(e_up * e_dn) == 1
    f_BC = scalar_part(B_var * C_const)
    dB_fBC = sum(e_up * diff(f_BC, c_sym) for e_up, c_sym in zip(recip_biv, (B_c1, B_c2, B_c3)))
    assert_cl_zero(dB_fBC - C_const, "partial_B <B C>_0 == +C")

    I_B_var = I1_v * B_c1 * e23 + I2_v * B_c2 * e31 + I3_v * B_c3 * e12
    T_rot_b = -SR(1) / 2 * scalar_part(B_var * I_B_var)
    dB_Trot = sum(e_up * diff(T_rot_b, c_sym) for e_up, c_sym in zip(recip_biv, (B_c1, B_c2, B_c3)))
    assert_cl_zero(dB_Trot + I_B_var, "partial_B (-1/2 <B I(B)>_0) == -I(B)")

    # 2c. External torque virtual work identity: F_b . (r_0 . eta_b) == -<(r_0 ^ F_b) eta_b>_0
    Fx_b, Fy_b, Fz_b = var("Fx_b Fy_b Fz_b")
    F_b = Fx_b * e1 + Fy_b * e2 + Fz_b * e3
    r0_dot_eta = grade(Cl3, r * eta_b, 1)
    N_biv = grade(Cl3, r * F_b, 2)
    assert _is_expr_zero(scalar_part(F_b * r0_dot_eta) + scalar_part(N_biv * eta_b)), "Virtual work -<N_b eta_b>_0"

    # 3. 4D Symplectic Bivector Phase Flow in Cl(4,0): zdot = J . (d_z H) = -(d_z H) . J
    Q4 = QuadraticForm(SR, 4, [1, 0, 0, 0, 1, 0, 0, 1, 0, 1])
    Cl4 = CliffordAlgebra(Q4)
    eq1, eq2, fp1, fp2 = Cl4.gens()
    J_symp = eq1 * fp1 + eq2 * fp2
    Hq1, Hq2, Hp1, Hp2 = var("Hq1 Hq2 Hp1 Hp2")
    Fq1, Fq2, Fp1, Fp2, Gq1, Gq2, Gp1, Gp2 = var("Fq1 Fq2 Fp1 Fp2 Gq1 Gq2 Gp1 Gp2")
    dzH = Hq1 * eq1 + Hq2 * eq2 + Hp1 * fp1 + Hp2 * fp2
    J_dot_dzH = grade(Cl4, J_symp * dzH, 1)
    dzH_dot_J = grade(Cl4, dzH * J_symp, 1)
    assert_cl_zero(J_dot_dzH + dzH_dot_J, "J . (d_z H) = -(d_z H) . J")
    assert_cl_zero(J_dot_dzH - (Hp1 * eq1 + Hp2 * eq2 - Hq1 * fp1 - Hq2 * fp2), "Hamilton flow zdot = J . (d_z H)")

    dzF = Fq1 * eq1 + Fq2 * eq2 + Fp1 * fp1 + Fp2 * fp2
    dzG = Gq1 * eq1 + Gq2 * eq2 + Gp1 * fp1 + Gp2 * fp2
    dF_wedge_dG = grade(Cl4, dzF * dzG, 2)
    pb_expected = (Fq1 * Gp1 + Fq2 * Gp2) - (Fp1 * Gq1 + Fp2 * Gq2)
    assert _is_expr_zero(scalar_part(dF_wedge_dG * reversion(Cl4, J_symp)) - pb_expected), "{F,G} = <(dF^dG) J~>_0"

    # 3b. Rotating-frame Jacobi Hamiltonian H = E_lab + <L_b Omega_b>_0
    m_rot, vx_b, vy_b, vz_b, w1_r, w2_r, w3_r = var("m_rot vx_b vy_b vz_b w1_r w2_r w3_r")
    vb_vec = vx_b * e1 + vy_b * e2 + vz_b * e3
    Om_rot = w1_r * e23 + w2_r * e31 + w3_r * e12
    v_abs_rot = vb_vec + grade(Cl3, r * Om_rot, 1)
    pb_rot = m_rot * v_abs_rot
    T_lab_rot = SR(1) / 2 * m_rot * scalar_part(v_abs_rot * v_abs_rot)
    H_rot_gen = scalar_part(pb_rot * vb_vec) - T_lab_rot
    Lb_rot = grade(Cl3, r * pb_rot, 2)
    assert _is_expr_zero(H_rot_gen - (T_lab_rot + scalar_part(Lb_rot * Om_rot))), "Rotating frame H == E_lab + <L_b Om_b>_0"

    # 3c. Canonical outermorphism criterion S(J . Sbar(w)) == J . w <=> S(J) == J
    # First on 2D phase space (det S = 1)
    Q2_c = QuadraticForm(SR, 2, [1, 0, 1])
    Cl2_c = CliffordAlgebra(Q2_c)
    qc, pc = Cl2_c.gens()
    J2_c = qc * pc
    sa, sb, sc_c, sd, wq_c, wp_c = var("sa sb sc_c sd wq_c wp_c")
    sd_sub = (1 + sb * sc_c) / sa  # enforce det(S) = sa*sd - sb*sc_c = 1
    def S_can(v):
        vq = scalar_part(v * qc)
        vp = scalar_part(v * pc)
        return (sa * vq + sb * vp) * qc + (sc_c * vq + sd_sub * vp) * pc
    def S_can_adj(v):
        vq = scalar_part(v * qc)
        vp = scalar_part(v * pc)
        return (sa * vq + sc_c * vp) * qc + (sb * vq + sd_sub * vp) * pc
    w_c = wq_c * qc + wp_c * pc
    assert_cl_zero(S_can(grade(Cl2_c, J2_c * S_can_adj(w_c), 1)) - grade(Cl2_c, J2_c * w_c, 1), "Canonical outermorphism criterion (2D)")

    # Second on 4D (n=2) phase space: nontrivial coupled Sp(4, R) map (rotation + anisotropic squeeze + symm shear)
    alp_s, lam1_s, lam2_s, k12_s, w4_1, w4_2, w4_3, w4_4 = var("alp_s lam1_s lam2_s k12_s w4_1 w4_2 w4_3 w4_4")
    from sage.all import Matrix as SageMat
    c_a, s_a = cos(alp_s), sin(alp_s)
    S_rot4 = SageMat(SR, [
        [c_a, -s_a, 0, 0],
        [s_a, c_a, 0, 0],
        [0, 0, c_a, -s_a],
        [0, 0, s_a, c_a],
    ])
    S_sqz4 = SageMat(SR, [
        [lam1_s, 0, 0, 0],
        [0, lam2_s, 0, 0],
        [0, 0, 1 / lam1_s, 0],
        [0, 0, 0, 1 / lam2_s],
    ])
    S_shr4 = SageMat(SR, [
        [1, 0, 0, k12_s],
        [0, 1, k12_s, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])
    S4_mat = S_shr4 * S_sqz4 * S_rot4
    S4_adj_mat = S4_mat.transpose()
    basis4 = (eq1, eq2, fp1, fp2)
    def S4_vec(mat, v):
        cs = [scalar_part(v * b_i) for b_i in basis4]
        res = mat * SageMat(SR, 4, 1, cs)
        return sum((res[idx, 0] * basis4[idx] for idx in range(4)), Cl4.zero())
    S4_J = (
        grade(Cl4, S4_vec(S4_mat, eq1) * S4_vec(S4_mat, fp1), 2)
        + grade(Cl4, S4_vec(S4_mat, eq2) * S4_vec(S4_mat, fp2), 2)
    )
    assert_cl_zero(S4_J - J_symp, "4D Sp(4,R) outermorphism preserves J: S(J) == J")
    w4_vec = w4_1 * eq1 + w4_2 * eq2 + w4_3 * fp1 + w4_4 * fp2
    assert_cl_zero(
        S4_vec(S4_mat, grade(Cl4, J_symp * S4_vec(S4_adj_mat, w4_vec), 1)) - grade(Cl4, J_symp * w4_vec, 1),
        "4D Sp(4,R) outermorphism criterion S(J . Sbar(w)) == J . w",
    )
    # Equivalence S(J) == J <=> Sbar(J) == J via Sbar = -J . S^{-1} . J:
    S4_bar_J = (
        grade(Cl4, S4_vec(S4_adj_mat, eq1) * S4_vec(S4_adj_mat, fp1), 2)
        + grade(Cl4, S4_vec(S4_adj_mat, eq2) * S4_vec(S4_adj_mat, fp2), 2)
    )
    assert_cl_zero(S4_bar_J - J_symp, "4D Sp(4,R) adjoint also preserves J: Sbar(J) == J")
    S4_inv_mat = S4_mat.inverse()
    S4_bar_via_inv = -grade(Cl4, J_symp * S4_vec(S4_inv_mat, grade(Cl4, J_symp * w4_vec, 1)), 1)
    assert_cl_zero(S4_vec(S4_adj_mat, w4_vec) - S4_bar_via_inv, "Sbar(w) == -J . S^{-1}(J . w)")

    # 3d. Non-tautological Galilean boost symmetry from an explicit 2-body Lagrangian L2 = T - V(|r1 - r2|^2)
    m1_b, m2_b, t_b, vx_0, vy_0, vz_0 = var("m1_b m2_b t_b vx_0 vy_0 vz_0")
    x10, y10, z10, x20, y20, z20 = var("x10 y10 z10 x20 y20 z20")
    v1x, v1y, v1z, v2x, v2y, v2z = var("v1x v1y v1z v2x v2y v2z")
    V_int = function("V_int")(var("d_sq_arg"))
    d_sq_2b = (x10 - x20)**2 + (y10 - y20)**2 + (z10 - z20)**2
    L2_sym = (
        SR(1) / 2 * m1_b * (v1x**2 + v1y**2 + v1z**2)
        + SR(1) / 2 * m2_b * (v2x**2 + v2y**2 + v2z**2)
        - V_int.subs({var("d_sq_arg"): d_sq_2b})
    )
    dL2_dr1 = diff(L2_sym, x10) * e1 + diff(L2_sym, y10) * e2 + diff(L2_sym, z10) * e3
    dL2_dr2 = diff(L2_sym, x20) * e1 + diff(L2_sym, y20) * e2 + diff(L2_sym, z20) * e3
    dL2_dv1 = diff(L2_sym, v1x) * e1 + diff(L2_sym, v1y) * e2 + diff(L2_sym, v1z) * e3
    dL2_dv2 = diff(L2_sym, v2x) * e1 + diff(L2_sym, v2y) * e2 + diff(L2_sym, v2z) * e3
    v0_b = vx_0 * e1 + vy_0 * e2 + vz_0 * e3
    r1_0 = x10 * e1 + y10 * e2 + z10 * e3
    r2_0 = x20 * e1 + y20 * e2 + z20 * e3
    v1_0 = v1x * e1 + v1y * e2 + v1z * e3
    v2_0 = v2x * e1 + v2y * e2 + v2z * e3
    # Under delta r_i = eps * v0 * t, delta v_i = eps * v0:
    delta_L2 = scalar_part(dL2_dr1 * (v0_b * t_b) + dL2_dr2 * (v0_b * t_b) + dL2_dv1 * v0_b + dL2_dv2 * v0_b)
    dLambda_dt = scalar_part((m1_b * v1_0 + m2_b * v2_0) * v0_b)
    assert _is_expr_zero(delta_L2 - dLambda_dt), "Galilean boost delta L2 == d/dt(M R_cm . v0)"
    # By Euler-Lagrange d/dt(P) = dL2/dr1 + dL2/dr2: check d/dt(Q) = (dP/dt * t + P - M R_cm_dot) . v0 == 0
    dP_dt_el = dL2_dr1 + dL2_dr2
    P_tot_el = dL2_dv1 + dL2_dv2
    dQ_boost_dt = scalar_part((dP_dt_el * t_b + P_tot_el - (m1_b * v1_0 + m2_b * v2_0)) * v0_b)
    assert _is_expr_zero(dQ_boost_dt), "Galilean Noether boost invariant Q = (P t - M R_cm) . v0 conserved"

    # 4. Symplectic 2-form preservation (harmonic det J == 1 & nonlinear pendulum area == 0.1764)
    q0, p0, w_ho, t_ho, m_sp = var("q0 p0 w_ho t_ho m_sp")
    qt = q0 * cos(w_ho * t_ho) + (p0 / (m_sp * w_ho)) * sin(w_ho * t_ho)
    pt = -m_sp * w_ho * q0 * sin(w_ho * t_ho) + p0 * cos(w_ho * t_ho)
    det_jac = diff(qt, q0) * diff(pt, p0) - diff(qt, p0) * diff(pt, q0)
    assert _is_expr_zero(det_jac - 1), "Liouville symplectic area preservation det J == 1"

    n_edge = 80
    q_min, q_max, p_min, p_max = 0.65, 1.07, 0.35, 0.77
    boundary0 = np.vstack([
        np.column_stack([np.linspace(q_min, q_max, n_edge), np.full(n_edge, p_max)]),
        np.column_stack([np.full(n_edge, q_max), np.linspace(p_max, p_min, n_edge)]),
        np.column_stack([np.linspace(q_max, q_min, n_edge), np.full(n_edge, p_min)]),
        np.column_stack([np.full(n_edge, q_min), np.linspace(p_min, p_max, n_edge)]),
    ])
    pend_areas = []
    for t_eval in (0.0, 1.15, 2.30):
        if t_eval == 0.0:
            pts = boundary0
        else:
            pts = np.array([
                solve_ivp(lambda _t, s: [s[1], -math.sin(s[0])], (0.0, t_eval), [qk, pk], method="DOP853", rtol=1e-10, atol=1e-11).y[:, -1]
                for qk, pk in boundary0
            ])
        area_val = 0.5 * abs(float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])))
        assert abs(area_val - 0.1764) < 1e-6, f"Pendulum area drift at t={t_eval}: {area_val}"
        pend_areas.append(area_val)

    # 4b. Coupled 2-DOF (n=2, 4D phase space) harmonic oscillator:
    # H = 1/2 (p1^2 + p2^2 + q1^2 + q2^2) + kappa q1 q2
    # Scalar symplectic contraction sum A_1(t) + A_2(t) = int <d^2Z J~>_0 IS conserved,
    # whereas individual bivector components A_1(t) and A_2(t) transfer strongly!
    kappa_c = 0.6
    b4_0 = np.column_stack([boundary0[:, 0], boundary0[:, 1], np.zeros(len(boundary0)), np.zeros(len(boundary0))])
    # boundary0 runs clockwise (q_min->q_max at p_max, etc.), so signed shoelace sum gives -0.1764; use CCW orientation
    b4_ccw = b4_0[::-1].copy()
    def signed_area(x_arr: np.ndarray, y_arr: np.ndarray) -> float:
        return 0.5 * float(np.sum(x_arr * np.roll(y_arr, -1) - np.roll(x_arr, -1) * y_arr))
    A0_2dof = signed_area(b4_ccw[:, 0], b4_ccw[:, 1]) + signed_area(b4_ccw[:, 2], b4_ccw[:, 3])
    assert abs(A0_2dof - 0.1764) < 1e-12
    def coupled_rhs(_t, s):
        q1_s, p1_s, q2_s, p2_s = s
        return [p1_s, -q1_s - kappa_c * q2_s, p2_s, -q2_s - kappa_c * q1_s]
    pts_2dof = np.array([
        solve_ivp(coupled_rhs, (0.0, 4.5), row.tolist(), method="DOP853", rtol=1e-11, atol=1e-12).y[:, -1]
        for row in b4_ccw
    ])
    A1_t = signed_area(pts_2dof[:, 0], pts_2dof[:, 1])
    A2_t = signed_area(pts_2dof[:, 2], pts_2dof[:, 3])
    symp_scalar_err = abs((A1_t + A2_t) - A0_2dof)
    assert symp_scalar_err < 1e-8, f"2-DOF scalar symplectic contraction drift: {symp_scalar_err}"
    assert abs(A2_t) > 0.25 * A0_2dof, f"Expected significant mode-2 area transfer, got A2={A2_t}"

    # Exercise 6.5: compare the ODE with the normal modes; the lab uses another kappa.
    def exact_second_area(coupling, time):
        wp, wm = math.sqrt(1 + coupling), math.sqrt(1 - coupling)
        d = 0.5 * (wp / wm + wm / wp)
        overlap = (math.cos(wp*time) * math.cos(wm*time)
                   + d * math.sin(wp*time) * math.sin(wm*time))
        return A0_2dof * (1 - overlap) / 2

    assert abs(exact_second_area(kappa_c, 4.5) - A2_t) < 1e-11
    assert abs(exact_second_area(0, 10)) < 1e-15
    assert abs(exact_second_area(0.35, 10) - 0.17364044699264) < 1e-13

    return {
        "lab_second_area_exact_k035_t10": round(float(exact_second_area(0.35, 10)), 14),
        "symmetry_rotation_conservation_identity": "p.(r.B) = -<L B>_0 verified",
        "multivector_deriv_and_virtual_work": "d_B <BC>_0 = C & dW = -<N_b eta_b>_0 verified",
        "spin3_variational_stationary_action": "verified",
        "symplectic_flow_and_bracket": "zdot = J.(d_z H), {F,G} = <(dF^dG) J~>_0 & 4D S(J)=J verified",
        "phase_space_pendulum_areas": [round(a, 6) for a in pend_areas],
        "coupled_2dof_symplectic_scalar_err": symp_scalar_err,
        "coupled_2dof_mode1_area": round(A1_t, 6),
        "coupled_2dof_mode2_transfer_area": round(A2_t, 6),
    }


# ==============================================================================
# Suite 7: STA Cl(1,3), Inverse Split, Doppler, Maxwell, F^2, Stress-Energy, Lorentz
# ==============================================================================
def check_sta_maxwell_and_doppler() -> Dict[str, Any]:
    Cl13, (g0, g1, g2, g3) = make_cl13()
    I4 = g0 * g1 * g2 * g3
    s1, s2, s3 = g1 * g0, g2 * g0, g3 * g0

    assert scalar_part(I4 * I4) == -1
    assert_cl_zero(s1 * s2 * s3 - I4)
    for si in (s1, s2, s3):
        assert scalar_part(si * si) == 1

    # Inverse space-time split: x_rel * g0 = x^i g_i
    x0, x1, x2, x3 = var("x0 x1 x2 x3")
    x_4 = x0 * g0 + x1 * g1 + x2 * g2 + x3 * g3
    x_split = x_4 * g0
    x_rel = grade(Cl13, x_split, 2)
    assert_cl_zero(x_rel - (x1 * s1 + x2 * s2 + x3 * s3))
    assert_cl_zero(x_rel * g0 - (x1 * g1 + x2 * g2 + x3 * g3), "x_rel * g0 restores spatial 4-vector part")

    # Active boost & collinear addition
    eta1, eta2 = var("eta1 eta2")
    B1 = cosh(eta1 / 2) + s1 * sinh(eta1 / 2)
    B1_rev = reversion(Cl13, B1)
    assert scalar_part(B1 * B1_rev) == 1
    assert_cl_zero(B1 * g0 * B1_rev - (cosh(eta1) * g0 + sinh(eta1) * g1))
    B2_col = cosh(eta2 / 2) + s1 * sinh(eta2 / 2)
    assert_cl_zero(B2_col * B1 - (cosh((eta1 + eta2) / 2) + s1 * sinh((eta1 + eta2) / 2)))

    # Relativistic Doppler shift: omega' = c (k . U)
    om_v, n1, n2, n3, u1, u2, u3, eta_d = var("om_v n1 n2 n3 u1 u2 u3 eta_d")
    n_rel = n1 * s1 + n2 * s2 + n3 * s3
    k_null = om_v * (g0 + n_rel * g0)  # photon wavevector (c=1)
    # Observer boosted along x1 with beta = tanh(eta_d):
    U_obs = cosh(eta_d) * g0 + sinh(eta_d) * g1
    om_prime = scalar_part(k_null * U_obs)
    expected_doppler = om_v * (cosh(eta_d) - sinh(eta_d) * n1)
    assert _is_expr_zero(om_prime - expected_doppler), "Relativistic Doppler shift"

    # Maxwell single-line equation g0 partial F = g0 j -> ALL 4 classical Maxwell PDEs!
    assert_cl_zero(g0 * (-g1) - s1)
    assert_cl_zero(g0 * (-g2) - s2)
    assert_cl_zero(g0 * (-g3) - s3)
    t_m, x_m, y_m, z_m = var("t_m x_m y_m z_m")
    Ex_f = function("Ex_f")(t_m, x_m, y_m, z_m)
    Ey_f = function("Ey_f")(t_m, x_m, y_m, z_m)
    Ez_f = function("Ez_f")(t_m, x_m, y_m, z_m)
    Bx_f = function("Bx_f")(t_m, x_m, y_m, z_m)
    By_f = function("By_f")(t_m, x_m, y_m, z_m)
    Bz_f = function("Bz_f")(t_m, x_m, y_m, z_m)
    F_pde = (Ex_f * s1 + Ey_f * s2 + Ez_f * s3) + I4 * (Bx_f * s1 + By_f * s2 + Bz_f * s3)
    partial_F = (
        g0 * cl_diff(Cl13, F_pde, t_m)
        - g1 * cl_diff(Cl13, F_pde, x_m)
        - g2 * cl_diff(Cl13, F_pde, y_m)
        - g3 * cl_diff(Cl13, F_pde, z_m)
    )
    divE = diff(Ex_f, x_m) + diff(Ey_f, y_m) + diff(Ez_f, z_m)
    divB = diff(Bx_f, x_m) + diff(By_f, y_m) + diff(Bz_f, z_m)
    curlE = (diff(Ez_f, y_m) - diff(Ey_f, z_m), diff(Ex_f, z_m) - diff(Ez_f, x_m), diff(Ey_f, x_m) - diff(Ex_f, y_m))
    curlB = (diff(Bz_f, y_m) - diff(By_f, z_m), diff(Bx_f, z_m) - diff(Bz_f, x_m), diff(By_f, x_m) - diff(Bx_f, y_m))
    maxwell_expected = (
        divE
        + (diff(Ex_f, t_m) - curlB[0]) * s1 + (diff(Ey_f, t_m) - curlB[1]) * s2 + (diff(Ez_f, t_m) - curlB[2]) * s3
        + I4 * ((curlE[0] + diff(Bx_f, t_m)) * s1 + (curlE[1] + diff(By_f, t_m)) * s2 + (curlE[2] + diff(Bz_f, t_m)) * s3)
        + I4 * divB
    )
    assert_cl_zero(g0 * partial_F - maxwell_expected, "g0 partial F expands identically to all 4 Maxwell PDEs")

    # Example 7.2 Plane Wave: k F0 = 0 <=> gamma_0 k F0 = (1 - k_hat)(E0 + I B0) = 0 => B0 = k_hat x E0
    E0y_w, E0z_w = var("E0y_w E0z_w")
    k_wave = om_v * (g0 + g1)  # along +x1
    E0_w = E0y_w * s2 + E0z_w * s3
    B0_w = (-E0z_w) * s2 + (E0y_w) * s3  # s1 x E0_w = e1 x (E0y e2 + E0z e3) = E0y e3 - E0z e2
    F0_w = E0_w + I4 * B0_w
    assert_cl_zero(k_wave * F0_w, "Plane wave k F0 = 0")
    assert_cl_zero((1 - s1) * F0_w, "gamma_0 k F0 = (1 - k_hat)(E0 + I B0) = 0")
    assert_cl_zero(F0_w * F0_w, "Null plane wave F0^2 = 0")

    # Check F^2 invariants: |E|^2 - |B|^2 + 2 (E . B) I4 (c=1)
    Ex, Ey, Ez, Bx, By, Bz, vx, vy, vz = var("Ex Ey Ez Bx By Bz vx vy vz")
    E_biv = Ex * s1 + Ey * s2 + Ez * s3
    B_biv = Bx * s1 + By * s2 + Bz * s3
    F = E_biv + I4 * B_biv
    F_sq = F * F
    expected_F_sq = (Ex**2 + Ey**2 + Ez**2 - Bx**2 - By**2 - Bz**2) + 2 * (Ex * Bx + Ey * By + Ez * Bz) * I4
    assert_cl_zero(F_sq - expected_F_sq, "F^2 = |E|^2 - |B|^2 + 2(E.B) I4")

    # Lorentz force F . U
    U = g0 + vx * g1 + vy * g2 + vz * g3
    F_dot_U = (F * U - U * F) / 2
    expected_force = (
        (Ex * vx + Ey * vy + Ez * vz) * g0
        + (Ex + vy * Bz - vz * By) * g1
        + (Ey + vz * Bx - vx * Bz) * g2
        + (Ez + vx * By - vy * Bx) * g3
    )
    assert_cl_zero(F_dot_U - expected_force)

    # Full 6-component stress-energy tensor T(g0) = -1/2 F g0 F = 1/2(E^2+B^2) g0 + (E x B)^i g_i
    T_full = -SR(1) / 2 * F * g0 * F
    expected_T0 = (
        SR(1) / 2 * (Ex**2 + Ey**2 + Ez**2 + Bx**2 + By**2 + Bz**2) * g0
        + (Ey * Bz - Ez * By) * g1
        + (Ez * Bx - Ex * Bz) * g2
        + (Ex * By - Ey * Bx) * g3
    )
    assert_cl_zero(T_full - expected_T0, "Full 6-component electromagnetic stress-energy T(g0)")

    # Check vacuum stress-energy divergence d_mu T^{mu nu} == 0 for a LINEARLY POLARIZED plane wave
    # (so energy density and momentum flux genuinely oscillate with cos^2(w*(t-x)), non-trivially!)
    w_pw = var("w_pw")
    E_pw = cos(w_pw * (t_m - x_m)) * s2
    B_pw = cos(w_pw * (t_m - x_m)) * s3
    F_pw = E_pw + I4 * B_pw
    T_g0_pw = -SR(1) / 2 * F_pw * g0 * F_pw
    T_g1_pw = -SR(1) / 2 * F_pw * (-g1) * F_pw  # T(gamma^1)
    dt_T0 = cl_diff(Cl13, T_g0_pw, t_m)
    dx_T1 = cl_diff(Cl13, T_g1_pw, x_m)
    assert not _is_expr_zero(scalar_part(dt_T0 * g0)), "Linearly polarized wave energy density must vary in t"
    assert not _is_expr_zero(scalar_part(dx_T1 * g0)), "Linearly polarized wave flux must vary in x"
    div_T_pw = dt_T0 + dx_T1
    assert_cl_zero(div_T_pw, "Linearly polarized plane wave stress-energy divergence vanishes")

    # Stress-energy symmetry T(a).b == a.T(b), tracelessness, & radiation pressure (Exercise 7.8)
    at0, at1, at2, at3, bt0, bt1, bt2, bt3, E0_r = var("at0 at1 at2 at3 bt0 bt1 bt2 bt3 E0_r")
    a_t4 = at0 * g0 + at1 * g1 + at2 * g2 + at3 * g3
    b_t4 = bt0 * g0 + bt1 * g1 + bt2 * g2 + bt3 * g3
    T_a4 = -SR(1) / 2 * F * a_t4 * F
    T_b4 = -SR(1) / 2 * F * b_t4 * F
    assert _is_expr_zero(scalar_part(T_a4 * b_t4) - scalar_part(a_t4 * T_b4)), "T(a).b == a.T(b)"
    trace_T = (
        scalar_part(g0 * (-SR(1) / 2 * F * g0 * F))
        + scalar_part((-g1) * (-SR(1) / 2 * F * g1 * F))
        + scalar_part((-g2) * (-SR(1) / 2 * F * g2 * F))
        + scalar_part((-g3) * (-SR(1) / 2 * F * g3 * F))
    )
    assert _is_expr_zero(trace_T), "EM stress-energy tensor is traceless: gamma^mu . T(gamma_mu) == 0"
    F_rad = E0_r * (s2 + I4 * s3)
    T_rad_g1 = -SR(1) / 2 * F_rad * g1 * F_rad
    T_rad_g1up = -SR(1) / 2 * F_rad * (-g1) * F_rad
    assert _is_expr_zero(scalar_part((-g1) * T_rad_g1) + E0_r**2), "Mixed T^1_1 == -u_em"
    assert _is_expr_zero(scalar_part((-g1) * T_rad_g1up) - E0_r**2), "Contravariant radiation pressure T^{11} == +u_em"

    # 7.4 Constant proper acceleration worldline & 7.5.2 EM 4-potential A + passive field boost B~ F B
    a_prop, tau_p, c_spd = var("a_prop tau_p c_spd")
    L_acc = cosh(a_prop * tau_p / (2 * c_spd)) + s1 * sinh(a_prop * tau_p / (2 * c_spd))
    U_acc = L_acc * g0 * reversion(Cl13, L_acc)
    assert_cl_zero(U_acc - (cosh(a_prop * tau_p / c_spd) * g0 + sinh(a_prop * tau_p / c_spd) * g1), "Hyperbolic accel U(tau)")
    assert scalar_part(U_acc * U_acc) == 1
    dU_acc = cl_diff(Cl13, U_acc, tau_p)
    assert _is_expr_zero(scalar_part(c_spd * dU_acc * (c_spd * dU_acc)) + a_prop**2), "Proper acceleration squared = -a^2"

    # 4-potential F = c * (partial ^ A), partial ^ F = 0, and Lorenz gauge Box A
    phi_f = function("phi_f")(t_m, x_m, y_m, z_m)
    Ax_f = function("Ax_f")(t_m, x_m, y_m, z_m)
    Ay_f = function("Ay_f")(t_m, x_m, y_m, z_m)
    Az_f = function("Az_f")(t_m, x_m, y_m, z_m)
    A4 = (phi_f / c_spd) * g0 + Ax_f * g1 + Ay_f * g2 + Az_f * g3
    def d4_op(expr):
        return (
            g0 * (cl_diff(Cl13, expr, t_m) / c_spd)
            - g1 * cl_diff(Cl13, expr, x_m)
            - g2 * cl_diff(Cl13, expr, y_m)
            - g3 * cl_diff(Cl13, expr, z_m)
        )
    dA4 = d4_op(A4)
    F_from_A = c_spd * grade(Cl13, dA4, 2)
    F_exp_A = (
        ((-diff(phi_f, x_m) - diff(Ax_f, t_m)) * s1 + (-diff(phi_f, y_m) - diff(Ay_f, t_m)) * s2 + (-diff(phi_f, z_m) - diff(Az_f, t_m)) * s3)
        + I4 * c_spd * ((diff(Az_f, y_m) - diff(Ay_f, z_m)) * s1 + (diff(Ax_f, z_m) - diff(Az_f, x_m)) * s2 + (diff(Ay_f, x_m) - diff(Ax_f, y_m)) * s3)
    )
    assert_cl_zero(F_from_A - F_exp_A, "F = c (partial ^ A) matches E and B")
    assert_cl_zero(grade(Cl13, d4_op(F_from_A), 3), "partial ^ F == 0 identically")
    div_A4 = grade(Cl13, dA4, 0)
    assert_cl_zero(div_A4 - (diff(phi_f, t_m) / c_spd**2 + diff(Ax_f, x_m) + diff(Ay_f, y_m) + diff(Az_f, z_m)), "partial . A")
    # Real Lorenz-gauge wave decoupling check: partial F == c (Box A - partial (partial . A))
    box_A4 = (
        cl_diff(Cl13, cl_diff(Cl13, A4, t_m), t_m) / c_spd**2
        - cl_diff(Cl13, cl_diff(Cl13, A4, x_m), x_m)
        - cl_diff(Cl13, cl_diff(Cl13, A4, y_m), y_m)
        - cl_diff(Cl13, cl_diff(Cl13, A4, z_m), z_m)
    )
    assert_cl_zero(
        d4_op(F_from_A) - c_spd * (box_A4 - d4_op(div_A4)),
        "partial F == c (Box A - partial(partial . A)) holds identically",
    )

    # Passive boost F' = B~ F B along s1 (c=1)
    B_pass = cosh(eta1 / 2) + s1 * sinh(eta1 / 2)
    Fp_boost = reversion(Cl13, B_pass) * F * B_pass
    Fp_expected = (
        Ex * s1
        + (cosh(eta1) * Ey - sinh(eta1) * Bz) * s2
        + (cosh(eta1) * Ez + sinh(eta1) * By) * s3
        + I4 * (Bx * s1 + (cosh(eta1) * By + sinh(eta1) * Ez) * s2 + (cosh(eta1) * Bz - sinh(eta1) * Ey) * s3)
    )
    assert_cl_zero(Fp_boost - Fp_expected, "Passive boost F' = B~ F B")

    # Exercise 7.1: a transverse, nonuniform null field in vacuum (cB in field units).
    xx, yy, zz = sp.symbols("xx yy zz")
    e_null, cb_null = sp.Matrix([xx, -yy, 0]), sp.Matrix([yy, xx, 0])
    for field in (e_null, cb_null):
        jac = field.jacobian([xx, yy, zz])
        assert jac.trace() == 0 and jac == jac.T
    assert e_null.dot(cb_null) == 0 and e_null.dot(e_null) == cb_null.dot(cb_null)
    assert e_null.cross(cb_null) == sp.Matrix([0, 0, xx**2 + yy**2])

    return {
        "nonuniform_vacuum_null_field": "verified",
        "sta_split_and_inverse": "verified",
        "relativistic_hyperbolic_accel_and_wave_shift": "verified",
        "em_4_pde_4potential_and_plane_wave": "g0 partial F == 4 PDEs, F=c(partial^A), & passive boost F' verified",
        "em_bivector_invariants": "F^2 = |E|^2 - |B|^2 + 2(E.B)I4 verified",
        "em_force_and_stress_energy": "full 6-component T(g0) & d_mu T^{mu nu}=0 verified",
    }


# ==============================================================================
# Suite 8: Fermi-Walker Transport, Comoving B1*B2 Right Hyperbolic Triangle, Thomas + Larmor: low-speed half factor
# ==============================================================================
def check_fermi_walker_and_thomas_precession() -> Dict[str, Any]:
    Cl13, (g0, g1, g2, g3) = make_cl13()
    s1, s2, s3 = g1 * g0, g2 * g0, g3 * g0
    I4 = g0 * g1 * g2 * g3

    # 1. Exact polar decomposition of comoving double boost L = B1(eta1 s1) * B2(eta2 s2) = B_tot * R_W
    # Triangle vertices in H^2 (Poincare disk): O, B1, B1*B2 -> right angle (90 deg) at B1!
    e1n, e2n = 1.2, 1.05

    def eval_num(expr):
        return sum((float(SR(c)) * Cl13.monomial(m) for m, c in expr.monomial_coefficients().items()), Cl13.zero())

    B1_n = eval_num(cosh(e1n / 2) + s1 * sinh(e1n / 2))
    B2_n = eval_num(cosh(e2n / 2) + s2 * sinh(e2n / 2))
    L_comoving = B1_n * B2_n
    U2 = L_comoving * g0 * reversion(Cl13, L_comoving)
    u0_n = float(scalar_part(U2 * g0))
    B_tot = (1 + U2 * g0) / math.sqrt(2.0 * (1.0 + u0_n))
    R_W = reversion(Cl13, B_tot) * L_comoving

    # Verify R_W = exp(+theta_W/2 * s1*s2) = cos(theta_W/2) - sin(theta_W/2) g1*g2
    # (clockwise / retrograde wrt CCW s1 -> s2 plane!)
    c0_W = float(scalar_part(R_W))
    c12_W = float(cl_coeff(R_W, (1, 2)))
    theta_W_exact = -2.0 * math.atan2(c12_W, c0_W)  # positive angle in retrograde (-s1*s2 = +g1*g2) sense
    delta_hyp = 2.0 * math.atan(math.tanh(e1n / 2) * math.tanh(e2n / 2))
    assert abs(theta_W_exact - delta_hyp) < 1e-13

    # Check triangle side lengths & 90-deg angle at B1 in H^2
    ux_n = float(cl_coeff(U2, (1,)))
    d01 = e1n
    d02 = math.acosh(u0_n)
    d12 = math.acosh(math.cosh(e1n) * u0_n - math.sinh(e1n) * ux_n)
    assert abs(d12 - e2n) < 1e-12
    cos_B1 = (math.cosh(d01) * math.cosh(d12) - math.cosh(d02)) / (math.sinh(d01) * math.sinh(d12))
    assert abs(cos_B1) < 1e-12, f"Angle at B1 must be 90 deg, cos={cos_B1}"
    # Independently compute all three hyperbolic interior angles and compare defect pi - (alpha+beta+phi)
    cos_O = (math.cosh(d01) * math.cosh(d02) - math.cosh(d12)) / (math.sinh(d01) * math.sinh(d02))
    cos_B2 = (math.cosh(d02) * math.cosh(d12) - math.cosh(d01)) / (math.sinh(d02) * math.sinh(d12))
    ang_O = math.acos(cos_O)
    ang_B1 = math.acos(cos_B1)
    ang_B2 = math.acos(cos_B2)
    tri_defect = math.pi - (ang_O + ang_B1 + ang_B2)
    tri_defect_err = abs(theta_W_exact - tri_defect)
    assert tri_defect_err < 1e-13, f"Hyperbolic triangle defect mismatch: {theta_W_exact} vs {tri_defect}"

    # 2. Continuous Fermi-Walker Thomas angular velocity:
    # For v(t) = beta (cos(wt) s1 + sin(wt) s2), a = beta w s2 at t=0:
    # v ^ a = +beta^2 w (s1*s2), a ^ v = -beta^2 w (s1*s2) = +beta^2 w (g1*g2)
    t, beta, w = var("t beta w")
    gam = 1 / sqrt(1 - beta**2)
    v_biv = beta * (cos(w * t) * s1 + sin(w * t) * s2)
    U_t = gam * (1 + v_biv) * g0
    B_t = (1 + gam + gam * v_biv) / sqrt(2 * (1 + gam))
    dU_dt = cl_diff(Cl13, U_t, t)
    dB_dt = cl_diff(Cl13, B_t, t)
    # Fermi-Walker operator: dL/dt = 1/2 (dU/dt ^ U) L = -1/2 (U ^ dU/dt) L
    FW_op = SR(1) / 2 * (dU_dt * U_t)
    # Write L = B_t * R_t => (dR/dt) R~ = B_t~ (FW_op B_t - dB_dt) = -1/2 Omega_T
    half_Om_T_neg = cl_subs(Cl13, reversion(Cl13, B_t) * (FW_op * B_t - dB_dt), {t: 0})
    Om_T = -2 * half_Om_T_neg
    # Compare with + (gamma^2/(gamma+1)) * (a ^ v) at t=0 (c=1):
    # Note at t=0, a ^ v = beta^2 * w * (s2 * s1) = +beta^2 * w * (g1 * g2).
    expected_Om_T = (gam**2 / (gam + 1)) * beta**2 * w * (g1 * g2)
    diff_coeff = (scalar_part(Om_T * (-g1 * g2)) - scalar_part(expected_Om_T * (-g1 * g2))).simplify_full()
    assert _is_expr_zero(diff_coeff), f"Thomas precession formula mismatch: {diff_coeff}"

    # 3. Verify rest-frame magnetic bivector from Lorentz boost B~ F_lab B:
    # E along s2, v along s1 => rest-frame B' has I4 B' = -gamma (v ^ E) / c^2
    E2_val = var("E2_val")
    eta_f = var("eta_f")
    Bf = cosh(eta_f / 2) + s1 * sinh(eta_f / 2)
    F_rest = reversion(Cl13, Bf) * (E2_val * s2) * Bf
    # Compare g1*g2 coefficient with -(sinh(eta_f) * E2_val) * (I4 * s3) = +sinh(eta_f)*E2_val * (g1*g2)
    # Recall v^E = beta * E2 * s1*s2 = -beta * E2 * g1*g2, so -gamma*(v^E) = +sinh(eta)*E2*(g1*g2)!
    assert_cl_zero(F_rest - (cosh(eta_f) * E2_val * s2 + sinh(eta_f) * E2_val * g1 * g2))
    # Executable Thomas + Larmor: low-speed half factor cancellation check:
    # From boosted F_rest: spatial magnetic bivector I4 B' = (F_rest + g0 F_rest g0)/2.
    # For circular motion q E = m gamma a (E2 = m gamma beta w / q), sinh(eta_f) = gamma * beta, g_s = 2:
    # Lab-time Larmor rate Om_L_t = -(g_s q / (2 m gamma)) * (I4 B') = -gamma * beta^2 * w * (g1*g2) = +gamma (v^a),
    # and sum Om_L_t + Om_T = -(gamma/(gamma+1)) beta^2 w (g1*g2) -> +1/2 (v^a) as beta -> 0!
    m_e, q_e = var("m_e q_e")
    Bf_beta = (1 + gam + gam * beta * s1) / sqrt(2 * (1 + gam))
    F_rest_circ = reversion(Cl13, Bf_beta) * ((m_e * gam * beta * w / q_e) * s2) * Bf_beta
    I4_B_rest_circ = SR(1) / 2 * (F_rest_circ + g0 * F_rest_circ * g0)
    Om_L_t = -(2 * q_e / (2 * m_e * gam)) * I4_B_rest_circ
    assert_cl_zero(Om_L_t + gam * beta**2 * w * g1 * g2, "Lab-time Larmor precession Om_L_t = +gamma (v ^ a)")
    Om_total_t = Om_L_t + Om_T
    expected_Om_total_t = -(gam / (gam + 1)) * beta**2 * w * g1 * g2
    tot_diff = (scalar_part(Om_total_t * (-g1 * g2)) - scalar_part(expected_Om_total_t * (-g1 * g2))).simplify_full()
    assert _is_expr_zero(tot_diff), f"Exact BMT Thomas+Larmor sum mismatch: {tot_diff}"
    # Verify non-relativistic Thomas 1/2 ratio: lim_{beta->0} (Om_total_t / Om_L_t) == 1/2
    rate_ratio = (scalar_part(Om_total_t * (-g1 * g2)) / scalar_part(Om_L_t * (-g1 * g2))).simplify_full()
    assert _is_expr_zero((rate_ratio - 1 / (gam + 1)).simplify_full())
    assert _is_expr_zero(rate_ratio.subs({beta: sqrt(SR(3)) / 2}).simplify_full() - SR(1) / 3)
    ratio_12 = rate_ratio.subs({beta: 0}).simplify_full()
    assert _is_expr_zero(ratio_12 - SR(1) / 2), f"Non-rel Thomas 1/2 ratio mismatch: {ratio_12}"

    return {
        "comoving_right_triangle_angle_B1_cos": float(cos_B1),
        "hyperbolic_angular_defect_rad": theta_W_exact,
        "hyperbolic_triangle_area_err": tri_defect_err,
        "twistfree_transport_precession_and_half_factor": "1/(gamma+1) for g_s=2, transverse E; low-speed limit 1/2",
    }


# ==============================================================================
# Suite 9: Geometric Calculus — Laplacian, Cauchy-Riemann, Unified k=1,2,3 Stokes
# ==============================================================================
def check_geometric_calculus() -> Dict[str, Any]:
    Cl3, (e1, e2, e3) = make_cl3()
    e12 = e1 * e2
    I3 = e1 * e2 * e3
    x, y, z = var("x y z")
    vars_xyz = [x, y, z]

    def grad_op(multivec):
        res = Cl3.zero()
        for ei, xi in zip((e1, e2, e3), vars_xyz):
            res = res + ei * cl_diff(Cl3, multivec, xi)
        return res

    # 1. Vector Laplacian identity: nabla^2 A = nabla(nabla.A) + nabla.(nabla^A)
    A_field = (x**2 * y + z**3) * e1 + (y**2 * z + x * y) * e2 + (z * x**2 - y**3) * e3
    nabla_A = grad_op(A_field)
    div_A = grade(Cl3, nabla_A, 0)
    curl_biv_A = grade(Cl3, nabla_A, 2)
    assert_cl_zero(grad_op(nabla_A) - (grade(Cl3, grad_op(div_A), 1) + grade(Cl3, grad_op(curl_biv_A), 1)))
    assert_cl_zero(grade(Cl3, grad_op(curl_biv_A), 3))

    # 2. 2D monogenic function <=> Cauchy-Riemann
    u = x**3 - 3 * x * y**2
    v = 3 * x**2 * y - y**3
    nabla_F_holo = e1 * (diff(u, x) * e1 - diff(v, x) * e2) + e2 * (diff(u, y) * e1 - diff(v, y) * e2)
    assert_cl_zero(nabla_F_holo, "2D Cauchy-Riemann <=> nabla F = 0")

    # 3. Unified Outward-Normal Fundamental Theorem of Geometric Calculus:
    #    int_M (dot_partial_M . d^k X) dot_F = oint_{dM} d^{k-1} X F
    #    where d^{k-1} X = n . d^k X_unit * dS (outward normal induced boundary orientation)
    # k = 1: [a, b] along e1, d^1 X = dx e1 => (dot_nabla . d^1 X) dot_F = ((e1 d_x) . e1) dx F = d_x F dx
    a_1, b_1 = var("a_1 b_1")
    F_1 = (x**3 + 2 * x) * e1 + (x**2) * e12
    nab_dot_d1X = scalar_part(e1 * e1) * cl_diff(Cl3, F_1, x)
    int_1 = sum((integral(SR(c), (x, a_1, b_1)) * Cl3.monomial(m) for m, c in nab_dot_d1X.monomial_coefficients().items()), Cl3.zero())
    bnd_1 = cl_subs(Cl3, F_1, {x: b_1}) - cl_subs(Cl3, F_1, {x: a_1})
    assert_cl_zero(int_1 - bnd_1, "k=1 Fundamental Theorem of Calculus")

    # k = 2: Unit disk with POSITIVE CCW boundary +dr = n . e12 * ds — genuine interior vs boundary quadrature!
    # Interior: int_D (Fy_x - Fx_y) - (Fx_x + Fy_y) e12 dA using polar Gauss-Legendre quadrature
    r_gl, w_r_gl = np.polynomial.legendre.leggauss(48)
    r_pts = 0.5 * (r_gl + 1.0)
    w_r = 0.5 * w_r_gl
    N_th_d = 256
    th_d = np.linspace(0.0, 2.0 * math.pi, N_th_d, endpoint=False)
    dth_d = 2.0 * math.pi / N_th_d
    RR, TT = np.meshgrid(r_pts, th_d, indexing="ij")
    XX, YY = RR * np.cos(TT), RR * np.sin(TT)
    WW = (w_r * r_pts)[:, None] * dth_d
    int_2_scal = float(np.sum((YY**2 - XX**2) * WW))
    int_2_biv = float(np.sum(-(4.0 * XX * YY - 1.0) * WW))

    N_pts = 600
    ts = np.linspace(0.0, 2.0 * math.pi, N_pts, endpoint=False)
    dt_num = 2.0 * math.pi / N_pts
    xs = np.cos(ts)
    ys = np.sin(ts)
    dxs = -np.sin(ts) * dt_num
    dys = np.cos(ts) * dt_num
    Fx = xs**2 * ys + 2.0 * xs
    Fy = xs * ys**2 - 3.0 * ys
    bnd_2_scal = float(np.sum(Fx * dxs + Fy * dys))
    bnd_2_biv = float(np.sum(Fy * dxs - Fx * dys))
    err_2_scal = abs(int_2_scal - bnd_2_scal)
    err_2_biv = abs(int_2_biv - bnd_2_biv)
    assert err_2_scal < 1e-12 and err_2_biv < 1e-12, f"Disk interior vs boundary mismatch: {err_2_scal}, {err_2_biv}"

    # k = 3: Unit cube [0,1]^3 with d^3 X = I3 dV and outward boundary d^2 X = (n . I3) dA
    F3 = (x**2 * y + z) * e1 + (y**2 * z - x * y) * e2 + (z**2 * x + y**2) * e3
    vol_3 = sum(
        (integral(integral(integral(SR(c), (x, 0, 1)), (y, 0, 1)), (z, 0, 1)) * Cl3.monomial(m)
         for m, c in (I3 * grad_op(F3)).monomial_coefficients().items()),
        Cl3.zero(),
    )
    faces = [
        (e1, {x: 1}, y, z), (-e1, {x: 0}, y, z),
        (e2, {y: 1}, x, z), (-e2, {y: 0}, x, z),
        (e3, {z: 1}, x, y), (-e3, {z: 0}, x, y),
    ]
    surf_3 = Cl3.zero()
    for n_out, subs_d, u_v, v_v in faces:
        d2X_unit = grade(Cl3, n_out * I3, 2)
        term = d2X_unit * cl_subs(Cl3, F3, subs_d)
        surf_3 = surf_3 + sum(
            (integral(integral(SR(c), (u_v, 0, 1)), (v_v, 0, 1)) * Cl3.monomial(m)
             for m, c in term.monomial_coefficients().items()),
            Cl3.zero(),
        )
    assert_cl_zero(vol_3 - surf_3, "k=3 3D Stokes/Gauss cube integral")

    # k = 2 curved 2D surface S in R^3: scalar circulation identity & full hemisphere integral
    n_tilt = (2 * e1 + 2 * e2 + e3) / 3
    I_tilt = I3 * n_tilt
    t1_s = (e1 - e2) / sqrt(2)
    t2_s = grade(Cl3, t1_s * I_tilt, 1)
    F_surf = (x * y**2 + z**3) * e1 + (y * z**2 - x**2) * e2 + (z * x**2 + y**3) * e3
    def ddir(t_v, F_e):
        return (
            scalar_part(t_v * e1) * cl_diff(Cl3, F_e, x)
            + scalar_part(t_v * e2) * cl_diff(Cl3, F_e, y)
            + scalar_part(t_v * e3) * cl_diff(Cl3, F_e, z)
        )
    lhs_stokes_pt = scalar_part(t2_s * ddir(t1_s, F_surf) - t1_s * ddir(t2_s, F_surf))
    curl_F_surf = (
        (diff(scalar_part(F_surf * e3), y) - diff(scalar_part(F_surf * e2), z)) * e1
        + (diff(scalar_part(F_surf * e1), z) - diff(scalar_part(F_surf * e3), x)) * e2
        + (diff(scalar_part(F_surf * e2), x) - diff(scalar_part(F_surf * e1), y)) * e3
    )
    assert _is_expr_zero(lhs_stokes_pt - scalar_part(curl_F_surf * n_tilt)), "Tilted plane <(d_S . I_S) F>_0 == (curl F).n"

    # Full upper hemisphere (theta in [0, pi/2], phi in [0, 2*pi])
    th_h, ph_h = var("th_h ph_h")
    x_sph, y_sph, z_sph = sin(th_h) * cos(ph_h), sin(th_h) * sin(ph_h), cos(th_h)
    eth = cos(th_h) * cos(ph_h) * e1 + cos(th_h) * sin(ph_h) * e2 - sin(th_h) * e3
    eph = -sin(ph_h) * e1 + cos(ph_h) * e2
    F_hemi = (z_sph * x_sph + y_sph**2) * e1 + (z_sph**2 - x_sph) * e2 + (x_sph * y_sph + z_sph) * e3
    hemi_lhs_int = (eph * cl_diff(Cl3, F_hemi, th_h) - eth * (1 / sin(th_h)) * cl_diff(Cl3, F_hemi, ph_h)) * sin(th_h)
    hemi_lhs = sum(
        (integral(integral(SR(c), (th_h, 0, pi / 2)), (ph_h, 0, 2 * pi)) * Cl3.monomial(m)
         for m, c in hemi_lhs_int.monomial_coefficients().items()),
        Cl3.zero(),
    )
    hemi_rhs_int = (-sin(ph_h) * e1 + cos(ph_h) * e2) * cl_subs(Cl3, F_hemi, {th_h: pi / 2})
    hemi_rhs = sum(
        (integral(SR(c), (ph_h, 0, 2 * pi)) * Cl3.monomial(m)
         for m, c in hemi_rhs_int.monomial_coefficients().items()),
        Cl3.zero(),
    )
    assert_cl_zero(hemi_lhs - hemi_rhs, "Curved hemisphere k=2 FTGC holds with zero extrinsic curvature terms")

    # Additional curved hemisphere check with NON-ZERO grade-0 AND ALL THREE grade-2 bivector integrals (-pi e12 + pi e23 + pi e31)!
    F_hemi_nz = F_hemi + (x_sph * e1 + 2 * z_sph * e2 + (x_sph + y_sph) * e3)
    hemi_nz_lhs_int = (eph * cl_diff(Cl3, F_hemi_nz, th_h) - eth * (1 / sin(th_h)) * cl_diff(Cl3, F_hemi_nz, ph_h)) * sin(th_h)
    hemi_nz_lhs = sum(
        (integral(integral(SR(c), (th_h, 0, pi / 2)), (ph_h, 0, 2 * pi)) * Cl3.monomial(m)
         for m, c in hemi_nz_lhs_int.monomial_coefficients().items()),
        Cl3.zero(),
    )
    hemi_nz_rhs_int = (-sin(ph_h) * e1 + cos(ph_h) * e2) * cl_subs(Cl3, F_hemi_nz, {th_h: pi / 2})
    hemi_nz_rhs = sum(
        (integral(SR(c), (ph_h, 0, 2 * pi)) * Cl3.monomial(m)
         for m, c in hemi_nz_rhs_int.monomial_coefficients().items()),
        Cl3.zero(),
    )
    assert _is_expr_zero(scalar_part(hemi_nz_rhs) + pi), "Grade-0 hemisphere integral == -pi"
    assert _is_expr_zero(cl_coeff(hemi_nz_rhs, (0, 1)) + pi), "Grade-2 e12 hemisphere integral == -pi"
    assert _is_expr_zero(cl_coeff(hemi_nz_rhs, (1, 2)) - pi), "Grade-2 e23 hemisphere integral == +pi"
    assert _is_expr_zero(cl_coeff(hemi_nz_rhs, (0, 2)) + pi), "Grade-2 e31 (= -e13) hemisphere integral == +pi"
    assert_cl_zero(hemi_nz_lhs - hemi_nz_rhs, "Curved hemisphere k=2 FTGC with all 3 non-zero grade-2 bivectors")

    return {
        "second_order_vector_derivative_identity": "verified",
        "monogenic_2d_conjugate_pde": "verified",
        "directed_integral_k1_k2_curved_k3_unified": "verified",
        "directed_integral_disk_scalar_err": err_2_scal,
        "directed_integral_disk_bivector_err": err_2_biv,
    }


# ==============================================================================
# Suite 10: 3D PGA Cl(3,0,1) Dual Points, Planes & Motor Translation
# ==============================================================================
def check_pga_cl301() -> Dict[str, Any]:
    Cl301, (e0, e1, e2, e3) = make_cl301()
    assert_cl_zero(e0 * e0, "e0^2 must vanish in PGA")
    for ei in (e1, e2, e3):
        assert_cl_zero(e0 * ei + ei * e0, "e0 anticommutes with e_i")

    x, y, z, tx, ty, tz, n1, n2, n3, d_pl = var("x y z tx ty tz n1 n2 n3 d_pl")
    I3 = e1 * e2 * e3
    X_vec = x * e1 + y * e2 + z * e3
    t_vec = tx * e1 + ty * e2 + tz * e3

    # 1. Dual point as intersection of 3 planes: P = (e1 - x e0) ^ (e2 - y e0) ^ (e3 - z e0) = I3 (1 + e0 X)
    P = (e1 - x * e0) * (e2 - y * e0) * (e3 - z * e0)
    P_expected = I3 * (1 + e0 * X_vec)
    assert_cl_zero(P - P_expected, "P = I3(1 + e0 X)")
    P_expanded = I3 - e0 * (x * e2 * e3 + y * e3 * e1 + z * e1 * e2)
    assert_cl_zero(P - P_expanded, "P explicit dual basis")

    # 2. Translator T = exp(-1/2 e0 t) = 1 - 1/2 e0 t
    T = 1 - SR(1) / 2 * e0 * t_vec
    T_rev = reversion(Cl301, T)
    assert_cl_zero(T_rev - (1 + SR(1) / 2 * e0 * t_vec))
    assert_cl_zero(T * T_rev - 1, "Translator unit norm T T~ = 1")

    # Translate dual point: T P T~ = I3 (1 + e0 (X + t))
    P_trans = T * P * T_rev
    assert_cl_zero(P_trans - I3 * (1 + e0 * (X_vec + t_vec)), "T P T~ = I3(1 + e0(x+t))")

    # Translate plane: pi = n - d e0 => T pi T~ = n - (d + t . n) e0
    n_vec = n1 * e1 + n2 * e2 + n3 * e3
    plane = n_vec - d_pl * e0
    plane_trans = T * plane * T_rev
    t_dot_n = tx * n1 + ty * n2 + tz * n3
    assert_cl_zero(plane_trans - (n_vec - (d_pl + t_dot_n) * e0), "T plane T~")

    # 3. Counterexample check: naive non-dual (1 + e0 X) is invariant under T (.) T~
    naive_trans = T * (1 + e0 * X_vec) * T_rev
    assert_cl_zero(naive_trans - (1 + e0 * X_vec), "T (1 + e0 x) T~ does NOT translate!")

    # 4. Composite Screw Motor M = R T (first translate by t, then rotate by theta in e12 plane)
    th_pga = var("theta_pga")
    R_pga = cos(th_pga / 2) - e1 * e2 * sin(th_pga / 2)
    M_pga = R_pga * T
    M_pga_rev = reversion(Cl301, M_pga)
    assert_cl_zero(M_pga * M_pga_rev - 1, "Composite motor M = R T preserves unit norm M M~ = 1")
    X_rot = (x + tx) * cos(th_pga) - (y + ty) * sin(th_pga)
    Y_rot = (x + tx) * sin(th_pga) + (y + ty) * cos(th_pga)
    Z_rot = z + tz
    P_motor = M_pga * P * M_pga_rev
    P_motor_expected = I3 * (1 + e0 * (X_rot * e1 + Y_rot * e2 + Z_rot * e3))
    assert_cl_zero(P_motor - P_motor_expected, "M P M~ agrees with Euclidean translate-then-rotate")
    # Exercise 9.1(b): x=(1,0,0), t=(0,1,0), theta=pi/2 -> (-1,1,0)
    P_ex91 = cl_subs(Cl301, P_motor, {x: 1, y: 0, z: 0, tx: 0, ty: 1, tz: 0, th_pga: pi / 2})
    assert_cl_zero(P_ex91 - I3 * (1 + e0 * (-e1 + e2)), "Exercise 9.1(b) composite motor M=RT exact match")

    # 5. PGA Line 2-blade ell = pi1 ^ pi2, off-origin Screw Motor, Twist velocity & Wrench power pairing
    a_ln, b_ln, d_sc = var("a_ln b_ln d_sc")
    pi_x = e1 - a_ln * e0
    pi_y = e2 - b_ln * e0
    ell = grade(Cl301, pi_x * pi_y, 2)
    p0_ln = a_ln * e1 + b_ln * e2
    T_p0 = 1 - SR(1) / 2 * e0 * p0_ln
    assert_cl_zero(ell - (e1 * e2 - e0 * grade(Cl301, p0_ln * (e1 * e2), 1)), "ell = B_hat - e0 (p0 . B_hat)")
    assert_cl_zero(T_p0 * (e1 * e2) * reversion(Cl301, T_p0) - ell, "ell = T(p0) e12 T~(p0)")
    assert_cl_zero(ell * ell + 1, "Unit line ell^2 == -1")
    M_screw = (cos(th_pga / 2) - ell * sin(th_pga / 2)) * (1 - SR(1) / 2 * d_sc * e0 * e3)
    assert_cl_zero(M_screw * reversion(Cl301, M_screw) - 1, "Screw motor unit norm")
    P_screw = M_screw * P * reversion(Cl301, M_screw)
    P_screw_exp = I3 * (1 + e0 * (
        (a_ln + (x - a_ln) * cos(th_pga) - (y - b_ln) * sin(th_pga)) * e1
        + (b_ln + (x - a_ln) * sin(th_pga) + (y - b_ln) * cos(th_pga)) * e2
        + (z + d_sc) * e3
    ))
    assert_cl_zero(P_screw - P_screw_exp, "Off-origin screw motor exact match")

    # Twist velocity Pdot = P x V_s and Twist ^ Wrench power pairing
    wx, wy, wz, vx_t, vy_t, vz_t, fx_w, fy_w, fz_w, nx_w, ny_w, nz_w = var("wx wy wz vx_t vy_t vz_t fx_w fy_w fz_w nx_w ny_w nz_w")
    om_v = wx * e1 + wy * e2 + wz * e3
    v_tw = vx_t * e1 + vy_t * e2 + vz_t * e3
    V_twist = I3 * om_v + e0 * v_tw
    dP_tw = -SR(1) / 2 * (V_twist * P - P * V_twist)
    cross_om_x = (wy * z - wz * y) * e1 + (wz * x - wx * z) * e2 + (wx * y - wy * x) * e3
    assert_cl_zero(dP_tw - I3 * e0 * (v_tw + cross_om_x), "Twist point velocity Pdot = P x V_s")
    F_wr = fx_w * e1 + fy_w * e2 + fz_w * e3
    N_wr = nx_w * e1 + ny_w * e2 + nz_w * e3
    W_wrench = I3 * F_wr + e0 * N_wr
    power_4 = grade(Cl301, V_twist * W_wrench, 4)
    pow_scalar = vx_t * fx_w + vy_t * fy_w + vz_t * fz_w + wx * nx_w + wy * ny_w + wz * nz_w
    assert_cl_zero(power_4 - pow_scalar * e0 * I3, "Twist ^ Wrench == (v.F + omega.N) e0 I3")

    return {
        "pga_degenerate_metric": "e0^2 = 0 verified",
        "pga_dual_point_intersection": "P = I3(1 + e0 x) verified",
        "pga_translator_point_and_plane": "T P T~ = I3(1 + e0(x+t)) verified",
        "pga_composite_motor_RT": "M = R T exact symbolic & Exercise 9.1(b) verified",
        "pga_line_screw_twist_wrench": "line 2-blade, screw motor, Twist velocity & Wrench power verified",
        "pga_naive_counterexample": "verified",
    }


# ==============================================================================
# Suite 11: P0/P2 Mechanics — GTG, Dirac-Hestenes, PGA Join, Top, Rolling Sphere,
#           Hamilton-Jacobi/Action-Angle, EM Action & Fluid Vorticity
# ==============================================================================
def _assert_cl_poly_zero(expr, msg: str = "") -> None:
    if not hasattr(expr, "monomial_coefficients"):
        if expand(SR(expr)).is_zero():
            return
        sp_c = sp.expand(sp.sympify(str(SR(expr))))
        if sp_c != 0:
            raise AssertionError(f"Non-zero scalar polynomial: {sp_c}. {msg}")
        return
    for m, c in expr.monomial_coefficients().items():
        if expand(SR(c)).is_zero():
            continue
        sp_c = sp.expand(sp.sympify(str(SR(c))))
        if sp_c != 0:
            raise AssertionError(f"Non-zero polynomial monomial {m}: {sp_c}. {msg}")


def check_gtg_dirac_and_p2_mechanics() -> Dict[str, Any]:
    Cl13, (g0, g1, g2, g3) = make_cl13()
    g_up_13 = [g0, -g1, -g2, -g3]
    g_dn_13 = [g0, g1, g2, g3]
    I4 = g0 * g1 * g2 * g3

    def dot13(u, v):
        for m, c in ((u * v + v * u) / 2).monomial_coefficients().items():
            if len(m) == 0:
                return SR(c)
        return SR(0)

    def wedge13(u, v):
        return (u * v - v * u) / 2

    def biv_dot_vec13(B, v):
        return (B * v - v * B) / 2

    # ------------------------------------------------------------------
    # 1. GTG static linearized Schwarzschild gauge in Cl(1,3)
    # ------------------------------------------------------------------
    r_gtg, G_gtg, M_gtg, c_gtg = var("r_gtg G_gtg M_gtg c_gtg")
    phi_fn = function("phi_fn")(r_gtg)
    phi_p = diff(phi_fn, r_gtg)
    er = g1  # radial spacelike unit 1-vector: er^2 = -1, er . g0 = 0

    def hbar_lin(v):
        return v + phi_fn * (dot13(v, g0) * g0 + dot13(v, er) * er)

    a0, a1, a2, a3, b0, b1, b2, b3 = var("a0 a1 a2 a3 b0 b1 b2 b3")
    a_v = a0 * g0 + a1 * g1 + a2 * g2 + a3 * g3
    b_v = b0 * g0 + b1 * g1 + b2 * g2 + b3 * g3
    _assert_cl_poly_zero(
        dot13(b_v, hbar_lin(a_v)) - dot13(a_v, hbar_lin(b_v)),
        "GTG static linearized hbar must be self-adjoint",
    )
    _assert_cl_poly_zero(hbar_lin(g0) - (1 + phi_fn) * g0, "hbar(g0) = (1 + phi) g0")
    _assert_cl_poly_zero(hbar_lin(er) - (1 - phi_fn) * er, "hbar(er) = (1 - phi) er")

    # Induced linearized metric g_mu_nu = h_inv(g_mu) . h_inv(g_nu) to O(phi)
    eps_o = var("eps_o")
    def hunder_lin_eps(v):
        return v + eps_o * phi_fn * (dot13(v, g0) * g0 + dot13(v, er) * er)
    def hinv_lin_eps(v):
        return v - eps_o * phi_fn * (dot13(v, g0) * g0 + dot13(v, er) * er)
    comp_lin = hunder_lin_eps(hinv_lin_eps(a_v)) - a_v
    _assert_cl_poly_zero(cl_subs(Cl13, cl_diff(Cl13, comp_lin, eps_o), {eps_o: 0}), "h_inv linear inverse to O(eps_o)")
    g00_lin = dot13(hinv_lin_eps(g0), hinv_lin_eps(g0))
    grr_lin = dot13(hinv_lin_eps(er), hinv_lin_eps(er))
    g00_o1 = g00_lin.subs({eps_o: 0}) + diff(g00_lin, eps_o).subs({eps_o: 0})
    grr_o1 = grr_lin.subs({eps_o: 0}) + diff(grr_lin, eps_o).subs({eps_o: 0})
    assert expand(g00_o1 - (1 - 2 * phi_fn)).is_zero(), "g_00 = 1 - 2 phi"
    assert expand(grr_o1 + (1 + 2 * phi_fn)).is_zero(), "g_rr = -(1 + 2 phi)"

    # Linearized torsion-free D ^ hbar(a) = 0 at (r, 0, 0) to O(phi):
    # omega_lin(g0) = -phi'(r) (er g0), omega_lin(g1) = 0, omega_lin(g2) = +(phi/r)(g2 g1), omega_lin(g3) = +(phi/r)(g3 g1)
    def omega_lin(gd):
        if gd == g0:
            return -phi_p * (er * g0)
        if gd == g1:
            return Cl13.zero()
        if gd == g2:
            return (phi_fn / r_gtg) * (g2 * g1)
        return (phi_fn / r_gtg) * (g3 * g1)

    d_hbar_lin = [
        lambda a: Cl13.zero(),
        lambda a: phi_p * (dot13(a, g0) * g0 + dot13(a, g1) * g1),
        lambda a: (phi_fn / r_gtg) * (dot13(a, g2) * g1 + dot13(a, g1) * g2),
        lambda a: (phi_fn / r_gtg) * (dot13(a, g3) * g1 + dot13(a, g1) * g3),
    ]
    for a_test in (g0, g1, g2, g3):
        # At O(phi), hbar(g^mu) ^ d_mu hbar(a) + sum_mu g^mu ^ (omega_lin(g_mu) . a) == 0
        lhs_lin = sum(
            (wedge13(gu, df(a_test)) + wedge13(gu, biv_dot_vec13(omega_lin(gd), a_test))
             for gu, gd, df in zip(g_up_13, g_dn_13, d_hbar_lin)),
            Cl13.zero(),
        )
        _assert_cl_poly_zero(lhs_lin, f"Linearized GTG torsion-free failed for {a_test}")

    # Static geodesic limit vdot = -omega(g0) . g0 = -(GM/(c^2 r^2)) er
    phi_newton = G_gtg * M_gtg / (c_gtg**2 * r_gtg)
    vdot_stat = -biv_dot_vec13((-diff(phi_newton, r_gtg)) * (er * g0), g0)
    _assert_cl_poly_zero(vdot_stat - (-(G_gtg * M_gtg / (c_gtg**2 * r_gtg**2)) * er), "GTG static Newtonian acceleration")

    # ------------------------------------------------------------------
    # 2. GTG exact Gullstrand-Painleve Newtonian free-fall gauge
    # ------------------------------------------------------------------
    b_gp = function("b_gp")(r_gtg)  # NOTE: avoid Sage name clash with special function beta!
    b_gp_p = diff(b_gp, r_gtg)

    def hinv_gp(v):
        return v + b_gp * dot13(v, g0) * er

    def hunder_gp(v):
        return v - b_gp * dot13(v, g0) * er

    def hbar_gp(w):
        return w - b_gp * dot13(w, er) * g0

    _assert_cl_poly_zero(hunder_gp(hinv_gp(a_v)) - a_v, "hunder(h_inv(a)) == a")
    _assert_cl_poly_zero(dot13(b_v, hbar_gp(a_v)) - dot13(hunder_gp(b_v), a_v), "Exact GP adjoint b.hbar(a) = hunder(b).a")
    _assert_cl_poly_zero(hbar_gp(g0) - g0, "GP hbar(g0) = g0")
    _assert_cl_poly_zero(hbar_gp(er) - (er + b_gp * g0), "GP hbar(er) = er + b_gp g0")

    g00_gp = expand(dot13(hinv_gp(g0), hinv_gp(g0)))
    g0r_gp = expand(dot13(hinv_gp(g0), hinv_gp(er)))
    grr_gp = expand(dot13(hinv_gp(er), hinv_gp(er)))
    assert expand(g00_gp - (1 - b_gp**2)).is_zero()
    assert expand(g0r_gp + b_gp).is_zero()
    assert expand(grr_gp + 1).is_zero()

    def omega_gp(gd):
        if gd == g0:
            return Cl13.zero()
        if gd == g1:
            return -b_gp_p * (er * g0)
        if gd == g2:
            return -(b_gp / r_gtg) * (g2 * g0)
        return -(b_gp / r_gtg) * (g3 * g0)

    hbar_g_up_gp = [hbar_gp(gu) for gu in g_up_13]
    d_hbar_gp = [
        lambda a: Cl13.zero(),
        lambda a: -b_gp_p * dot13(a, er) * g0,
        lambda a: -(b_gp / r_gtg) * dot13(a, g2) * g0,
        lambda a: -(b_gp / r_gtg) * dot13(a, g3) * g0,
    ]
    for a_test in (g0, g1, g2, g3):
        tor_gp = sum(
            (wedge13(hu, df(a_test)) + wedge13(gu, biv_dot_vec13(omega_gp(gd), hbar_gp(a_test)))
             for hu, gu, gd, df in zip(hbar_g_up_gp, g_up_13, g_dn_13, d_hbar_gp)),
            Cl13.zero(),
        )
        _assert_cl_poly_zero(tor_gp, f"Exact GP torsion-free D ^ hbar({a_test}) == 0 failed")

    # Free-fall particle v = g0 satisfies geodesic eq identically and dr/dtau = -c b_gp => d^2 r / dtau^2 = -GM/r^2
    _assert_cl_poly_zero(biv_dot_vec13(omega_gp(g0), g0), "Free-fall GP geodesic v = g0 satisfied identically")
    _assert_cl_poly_zero(hunder_gp(g0) - (g0 - b_gp * er), "dx/(c dtau) = hunder(g0) = g0 - b_gp er")
    b_gp_val = sqrt(2 * G_gtg * M_gtg / (c_gtg**2 * r_gtg))
    dr_dtau = -c_gtg * b_gp_val
    d2r_dtau2 = dr_dtau * diff(dr_dtau, r_gtg)
    assert sp.simplify(sp.sympify(str(d2r_dtau2)) + sp.sympify(f"{G_gtg}*{M_gtg}/{r_gtg}**2")) == 0

    # 2b. GTG exact GP vacuum Einstein tensor G(a) == 0 via fast 1-jet evaluation at (r_gtg, 0, 0)
    C_vac, eps_jet = var("C_vac eps_jet")
    b_cart_fn = function("b_cart_fn")
    _assume = assume
    _forget = forget
    _assume(r_gtg > 0, C_vac > 0)
    try:
        def eval_hunder_jet(xc, yc, zc, v):
            r_loc = sqrt(xc**2 + yc**2 + zc**2)
            er_loc = (xc * g1 + yc * g2 + zc * g3) / r_loc
            return v - b_cart_fn(r_loc) * dot13(v, g0) * er_loc

        def eval_hinv_jet(xc, yc, zc, v):
            r_loc = sqrt(xc**2 + yc**2 + zc**2)
            er_loc = (xc * g1 + yc * g2 + zc * g3) / r_loc
            return v + b_cart_fn(r_loc) * dot13(v, g0) * er_loc

        def eval_Omega_jet(xc, yc, zc, gd):
            r_loc = sqrt(xc**2 + yc**2 + zc**2)
            er_loc = (xc * g1 + yc * g2 + zc * g3) / r_loc
            a_phys = eval_hinv_jet(xc, yc, zc, gd)
            a_sp = a_phys - dot13(a_phys, g0) * g0
            a_rad = -dot13(a_sp, er_loc) * er_loc
            a_perp = a_sp - a_rad
            b_val = b_cart_fn(r_loc)
            bp_val = diff(b_cart_fn(r_gtg), r_gtg).subs({r_gtg: r_loc})
            return -bp_val * (a_rad * g0) - (b_val / r_loc) * (a_perp * g0)

        Om_jet_0 = [eval_Omega_jet(r_gtg, 0, 0, gd) for gd in g_dn_13]
        dOm_jet = [[Cl13.zero() for _ in range(4)] for _ in range(4)]
        for nu in range(4):
            dOm_jet[1][nu] = cl_subs(Cl13, cl_diff(Cl13, eval_Omega_jet(r_gtg + eps_jet, 0, 0, g_dn_13[nu]), eps_jet), {eps_jet: 0})
            dOm_jet[2][nu] = cl_subs(Cl13, cl_diff(Cl13, eval_Omega_jet(r_gtg, eps_jet, 0, g_dn_13[nu]), eps_jet), {eps_jet: 0})
            dOm_jet[3][nu] = cl_subs(Cl13, cl_diff(Cl13, eval_Omega_jet(r_gtg, 0, eps_jet, g_dn_13[nu]), eps_jet), {eps_jet: 0})

        R_cart_at_pt = [
            [
                dOm_jet[mu][nu] - dOm_jet[nu][mu] + SR(1) / 2 * (Om_jet_0[mu] * Om_jet_0[nu] - Om_jet_0[nu] * Om_jet_0[mu])
                for nu in range(4)
            ]
            for mu in range(4)
        ]

        hu_pt = [eval_hunder_jet(r_gtg, 0, 0, gd) for gd in g_dn_13]
        hu_c = [[dot13(h, gu) for gu in g_up_13] for h in hu_pt]

        def CalR_phys_idx(i_idx, j_idx):
            res = Cl13.zero()
            for mu in range(4):
                for nu in range(4):
                    c_mn = hu_c[i_idx][mu] * hu_c[j_idx][nu]
                    if c_mn != 0:
                        res += c_mn * R_cart_at_pt[mu][nu]
            return res

        def vec_dot_biv13(v, B):
            return (v * B - B * v) / 2

        Ricci_basis = [
            sum((vec_dot_biv13(g_up_13[mu], CalR_phys_idx(mu, a_i)) for mu in range(4)), Cl13.zero())
            for a_i in range(4)
        ]
        R_scalar_phys = sum(dot13(gu, Rc) for gu, Rc in zip(g_up_13, Ricci_basis))
        Einstein_basis = [Rc - SR(1) / 2 * a_b * R_scalar_phys for a_b, Rc in zip(g_dn_13, Ricci_basis)]

        def _assert_sage_cl_zero(expr, msg):
            for m_k, c_k in expr.monomial_coefficients().items():
                if not SR(c_k).simplify_full().is_zero():
                    raise AssertionError(f"Non-zero monomial {m_k}: {SR(c_k).simplify_full()}. {msg}")

        b_r_gtg = b_cart_fn(r_gtg)
        d_rb2_1 = diff(r_gtg * b_r_gtg**2, r_gtg) / r_gtg**2
        d_rb2_2 = diff(r_gtg * b_r_gtg**2, r_gtg, 2) / (2 * r_gtg)
        _assert_sage_cl_zero(Einstein_basis[0] - d_rb2_1 * g0, "GTG GP Einstein G(g0) == (1/r^2) d/dr(r beta^2) g0")
        _assert_sage_cl_zero(Einstein_basis[1] - d_rb2_1 * g1, "GTG GP Einstein G(g1) == (1/r^2) d/dr(r beta^2) g1")
        _assert_sage_cl_zero(Einstein_basis[2] - d_rb2_2 * g2, "GTG GP Einstein G(g2) == 1/(2r) d^2/dr^2(r beta^2) g2")
        _assert_sage_cl_zero(Einstein_basis[3] - d_rb2_2 * g3, "GTG GP Einstein G(g3) == 1/(2r) d^2/dr^2(r beta^2) g3")

        for alpha_i in range(4):
            for m_k, c_k in Einstein_basis[alpha_i].monomial_coefficients().items():
                val_vac = SR(c_k).substitute_function(b_cart_fn, lambda arg: sqrt(C_vac / arg))
                assert val_vac.simplify_full().is_zero(), (
                    f"GP vacuum Einstein G(g_{alpha_i}) != 0 at {m_k}: {val_vac}"
                )
    finally:
        _forget()

    # ------------------------------------------------------------------
    # 3. Dirac-Hestenes real spinor equation & arbitrary-A current conservation
    # ------------------------------------------------------------------
    sigma3 = g3 * g0
    I_s3 = I4 * sigma3
    _assert_cl_poly_zero(I_s3 + g1 * g2, "I*sigma3 == -g1*g2")
    _assert_cl_poly_zero(I_s3 * I_s3 + 1, "(I*sigma3)^2 == -1")
    _assert_cl_poly_zero(I_s3 * g0 - g0 * I_s3, "[I*sigma3, g0] == 0")

    # Plane-wave dispersion check for boosted + rotated Dirac rotor L
    eta_d, th_d, m_d, c_d = var("eta_d th_d m_d c_d")
    B_d = cosh(eta_d / 2) + sinh(eta_d / 2) * (g1 * g0)
    R_d = cos(th_d / 2) - sin(th_d / 2) * (g2 * g3)
    L_d = B_d * R_d
    P_d = m_d * c_d * L_d * g0 * reversion(Cl13, L_d)
    assert_cl_zero(L_d * reversion(Cl13, L_d) - 1, "Dirac Lorentz rotor L L~ = 1")
    assert_cl_zero(P_d * P_d - (m_d * c_d) ** 2, "Plane wave P^2 == m^2 c^2")
    assert_cl_zero(P_d * L_d - m_d * c_d * L_d * g0, "P L == m c L g0")
    # Check hbar * dpsi * I_s3 = P * psi (symbolic factor -P/hbar * psi * I_s3 * I_s3 = +P psi):
    assert_cl_zero(-(P_d * L_d * I_s3) * I_s3 - P_d * L_d, "dpsi*I_s3 == P*psi identity")

    # General 8-component even spinor psi and arbitrary 4-vector A(x):
    p0, p01, p02, p03, p12, p23, p31, p4 = var("p0 p01 p02 p03 p12 p23 p31 p4")
    psi_gen = (
        p0 + p01 * g0 * g1 + p02 * g0 * g2 + p03 * g0 * g3
        + p12 * g1 * g2 + p23 * g2 * g3 + p31 * g3 * g1 + p4 * I4
    )
    psi_gen_rev = reversion(Cl13, psi_gen)
    A_gen = var("A0") * g0 + var("A1") * g1 + var("A2") * g2 + var("A3") * g3
    mass_curr_term = grade(Cl13, psi_gen * I_s3 * psi_gen_rev, 0)
    gauge_curr_term = grade(Cl13, A_gen * psi_gen * I_s3 * g0 * psi_gen_rev, 0)
    _assert_cl_poly_zero(mass_curr_term, "<psi (I sigma3) psi~>_0 == 0 identically")
    _assert_cl_poly_zero(gauge_curr_term, "<A psi (I sigma3) g0 psi~>_0 == 0 identically")

    # U(1) local gauge covariance: psi' = psi exp(-e*chi/hbar * I*sigma3), A' = A + partial chi
    hbar_u, e_u, m_u, c_u, c_al, s_al = var("hbar_u e_u m_u c_u c_al s_al")
    dchi_syms = [var(f"dchi_u{mu}") for mu in range(4)]
    dchi_u = sum(gu * dc for gu, dc in zip(g_up_13, dchi_syms))
    U_ph = c_al - s_al * I_s3
    # Build 4 general 8-component partial derivatives d_mu psi
    dpsi_mu = []
    for mu in range(4):
        dp_vec = (
            var(f"dp{mu}_0")
            + var(f"dp{mu}_01") * g0 * g1 + var(f"dp{mu}_02") * g0 * g2 + var(f"dp{mu}_03") * g0 * g3
            + var(f"dp{mu}_12") * g1 * g2 + var(f"dp{mu}_23") * g2 * g3 + var(f"dp{mu}_31") * g3 * g1
            + var(f"dp{mu}_4") * I4
        )
        dpsi_mu.append(dp_vec)
    dpsi_tot = sum(gu * dpv for gu, dpv in zip(g_up_13, dpsi_mu))
    dpsi_prime_tot = sum(
        gu * (dpv * U_ph - (e_u / hbar_u) * dc * psi_gen * I_s3 * U_ph)
        for gu, dpv, dc in zip(g_up_13, dpsi_mu, dchi_syms)
    )
    psi_prime = psi_gen * U_ph
    A_prime = A_gen + dchi_u
    D_eq = hbar_u * dpsi_tot * I_s3 - e_u * A_gen * psi_gen - m_u * c_u * psi_gen * g0
    D_eq_prime = hbar_u * dpsi_prime_tot * I_s3 - e_u * A_prime * psi_prime - m_u * c_u * psi_prime * g0
    _assert_cl_poly_zero(D_eq_prime - D_eq * U_ph, "Dirac-Hestenes U(1) gauge covariance failed")

    # Wrong-sign counterexample: psi_bad = psi exp(+e*chi/hbar * I*sigma3) leaves non-zero -2 e (partial chi) psi_bad
    U_bad = c_al + s_al * I_s3
    dpsi_bad_tot = sum(
        gu * (dpv * U_bad + (e_u / hbar_u) * dc * psi_gen * I_s3 * U_bad)
        for gu, dpv, dc in zip(g_up_13, dpsi_mu, dchi_syms)
    )
    psi_bad = psi_gen * U_bad
    D_eq_bad = hbar_u * dpsi_bad_tot * I_s3 - e_u * A_prime * psi_bad - m_u * c_u * psi_bad * g0
    bad_rem = D_eq_bad - D_eq * U_bad
    _assert_cl_poly_zero(bad_rem + 2 * e_u * dchi_u * psi_bad, "Wrong-sign U(1) remainder mismatch")
    assert any(not expand(c).is_zero() for c in bad_rem.monomial_coefficients().values()), (
        "Wrong-sign U(1) counterexample must fail gauge covariance"
    )

    # 3b. Dirac-Hestenes mass-sign flip (psi = psi0 * I) vs true charge conjugation (psi_c = psi * sigma2):
    sigma2_d = g2 * g0
    psi_mass_flip = psi_gen * I4
    dpsi_mass_flip = sum(gu * (dpv * I4) for gu, dpv in zip(g_up_13, dpsi_mu))
    # Since I4 commutes with I*sigma3 and anticommutes with gamma_0, (hbar d psi I_s3 - e A psi - mc psi g0) = (hbar d psi0 I_s3 - e A psi0 + mc psi0 g0) I4:
    D_mass_flip = hbar_u * dpsi_mass_flip * I_s3 - e_u * A_gen * psi_mass_flip - m_u * c_u * psi_mass_flip * g0
    D_plus_mc_I4 = (hbar_u * dpsi_tot * I_s3 - e_u * A_gen * psi_gen + m_u * c_u * psi_gen * g0) * I4
    _assert_cl_poly_zero(D_mass_flip - D_plus_mc_I4, "psi = psi0 * I4 flips mass sign only, NOT charge e")

    psi_chg = psi_gen * sigma2_d
    dpsi_chg = sum(gu * (dpv * sigma2_d) for gu, dpv in zip(g_up_13, dpsi_mu))
    # True charge conjugation: sigma2 anticommutes with BOTH I*sigma3 and gamma_0 =>
    # (hbar d(psi_c) I_s3 + e A psi_c - mc psi_c g0) == -(hbar d(psi) I_s3 - e A psi - mc psi g0) sigma2_d!
    D_chg = hbar_u * dpsi_chg * I_s3 + e_u * A_gen * psi_chg - m_u * c_u * psi_chg * g0
    _assert_cl_poly_zero(D_chg + D_eq * sigma2_d, "Dirac-Hestenes charge conjugation psi_c = psi * sigma2 flips e -> -e at fixed +mc")

    # ------------------------------------------------------------------
    # 4. PGA right-complement J_R and Regressive Join (vee) in Cl(3,0,1)
    # ------------------------------------------------------------------
    Cl301, (e0p, e1p, e2p, e3p) = make_cl301()
    gens301 = (e0p, e1p, e2p, e3p)

    def blade301(t: tuple[int, ...]):
        res = Cl301.one()
        for k in t:
            res = res * gens301[k]
        return res

    I3p = e1p * e2p * e3p
    I4_pga = e0p * I3p
    all_tuples = [tuple(k for k in range(4) if (mask >> k) & 1) for mask in range(16)]
    Jr_map = {}
    for A_t in all_tuples:
        B_t = tuple(k for k in range(4) if k not in A_t)
        eA = blade301(A_t)
        eB = blade301(B_t)
        # Compute eA ^ eB (grade len(A_t)+len(B_t) = 4, only e0*I3 monomial possible)
        w = grade(Cl301, eA * eB, 4)
        coeff_I4 = cl_coeff(w, (0, 1, 2, 3))
        assert coeff_I4 in (1, -1), f"Complement failed for {A_t}"
        Jr_map[A_t] = (B_t, int(coeff_I4))

    def J_R(elem):
        res = Cl301.zero()
        for m_k, c_k in elem.monomial_coefficients().items():
            t_k = tuple(m_k)
            b_t, s_k = Jr_map[t_k]
            res += s_k * c_k * blade301(b_t)
        return res

    def J_R_inv(elem):
        # Since J_R is a signed basis permutation, find preimage directly
        inv_lookup = {b_t: (a_t, s_k) for a_t, (b_t, s_k) in Jr_map.items()}
        res = Cl301.zero()
        for m_k, c_k in elem.monomial_coefficients().items():
            t_k = tuple(m_k)
            a_t, s_k = inv_lookup[t_k]
            res += s_k * c_k * blade301(a_t)
        return res

    def wedge301(U, V):
        res = Cl301.zero()
        for m1, c1 in U.monomial_coefficients().items():
            t1 = set(m1)
            for m2, c2 in V.monomial_coefficients().items():
                if not t1.intersection(m2):
                    res += c1 * c2 * blade301(tuple(m1)) * blade301(tuple(m2))
        return res

    assert_cl_zero(J_R(I3p) + e0p, "J_R(I3) == -e0")
    x1_p, y1_p, z1_p, x2_p, y2_p, z2_p = var("x1_p y1_p z1_p x2_p y2_p z2_p")
    Xv1 = x1_p * e1p + y1_p * e2p + z1_p * e3p
    Xv2 = x2_p * e1p + y2_p * e2p + z2_p * e3p
    P1 = I3p * (1 + e0p * Xv1)
    P2 = I3p * (1 + e0p * Xv2)
    assert_cl_zero(J_R(P1) + (e0p + Xv1), "J_R(P(x)) == -(e0 + x)")
    assert_cl_zero(J_R_inv(J_R(P1)) - P1, "J_R_inv(J_R(P1)) == P1")
    line_join = J_R_inv(wedge301(J_R(P1), J_R(P2)))
    cross_12 = (
        (y1_p * z2_p - z1_p * y2_p) * e1p
        + (z1_p * x2_p - x1_p * z2_p) * e2p
        + (x1_p * y2_p - y1_p * x2_p) * e3p
    )
    assert_cl_zero(
        line_join - (I3p * (Xv2 - Xv1) + e0p * cross_12),
        "P(x1) vee P(x2) == I3(x2 - x1) + e0(x1 x x2)",
    )

    # 4b. 3D PGA rigid-body Newton-Euler dynamics in Cl(3,0,1):
    #     Verify P_b_dot + P_b x V_b == W_b (where V_b = I3 w_b + e0 v_b, P_b = I3 (M v_b) + e0 L_b, W_b = I3 F_b + e0 N_b)
    #     is IDENTICAL to M(v_b_dot + w_b x v_b) = F_b and L_b_dot + w_b x L_b = N_b!
    M_pga = var("M_pga")
    wb1, wb2, wb3 = var("wb1 wb2 wb3")
    vb1, vb2, vb3 = var("vb1 vb2 vb3")
    dvb1, dvb2, dvb3 = var("dvb1 dvb2 dvb3")
    Lb1, Lb2, Lb3 = var("Lb1 Lb2 Lb3")
    dLb1, dLb2, dLb3 = var("dLb1 dLb2 dLb3")
    wb_p = wb1 * e1p + wb2 * e2p + wb3 * e3p
    vb_p = vb1 * e1p + vb2 * e2p + vb3 * e3p
    dvb_p = dvb1 * e1p + dvb2 * e2p + dvb3 * e3p
    Lb_p = Lb1 * e1p + Lb2 * e2p + Lb3 * e3p
    dLb_p = dLb1 * e1p + dLb2 * e2p + dLb3 * e3p
    V_b_pga = I3p * wb_p + e0p * vb_p
    P_b_pga = I3p * (M_pga * vb_p) + e0p * Lb_p
    dP_b_pga = I3p * (M_pga * dvb_p) + e0p * dLb_p
    comm_PV = SR(1) / 2 * (P_b_pga * V_b_pga - V_b_pga * P_b_pga)
    # Also verify J_R maps V_b <-> dual kinematic bivector I3 v_b + e0 w_b:
    assert_cl_zero(J_R(V_b_pga) - (I3p * vb_p + e0p * wb_p), "J_R(I3 w_b + e0 v_b) == I3 v_b + e0 w_b")
    wxv_b = (wb2 * vb3 - wb3 * vb2) * e1p + (wb3 * vb1 - wb1 * vb3) * e2p + (wb1 * vb2 - wb2 * vb1) * e3p
    wxL_b = (wb2 * Lb3 - wb3 * Lb2) * e1p + (wb3 * Lb1 - wb1 * Lb3) * e2p + (wb1 * Lb2 - wb2 * Lb1) * e3p
    W_b_expected = I3p * (M_pga * (dvb_p + wxv_b)) + e0p * (dLb_p + wxL_b)
    assert_cl_zero((dP_b_pga + comm_PV) - W_b_expected, "PGA Newton-Euler dP_b/dt + P_b x V_b == W_b failed")

    # ------------------------------------------------------------------
    # 5. Sleeping top effective potential & stability criterion (SymPy)
    # ------------------------------------------------------------------
    I_par_s, I_perp_s, w3_s, M_t, g_t, l_t, th_s = sp.symbols(
        "I_par I_perp w3 M_t g_t l_t th_s", positive=True, real=True
    )
    V_sleep = (I_par_s**2 * w3_s**2 / (2 * I_perp_s)) * (1 - sp.cos(th_s)) / (1 + sp.cos(th_s)) + M_t * g_t * l_t * sp.cos(th_s)
    assert sp.simplify(sp.limit(sp.diff(V_sleep, th_s), th_s, 0)) == 0
    V_sleep_dd = sp.simplify(sp.limit(sp.diff(V_sleep, th_s, 2), th_s, 0))
    assert sp.simplify(V_sleep_dd - (I_par_s**2 * w3_s**2 / (4 * I_perp_s) - M_t * g_t * l_t)) == 0
    V_sleep_dddd = sp.simplify(sp.diff(V_sleep, th_s, 4).subs(th_s, 0))
    V_sleep_dddd_crit = sp.simplify(
        V_sleep_dddd.subs(w3_s, 2 * sp.sqrt(I_perp_s * M_t * g_t * l_t) / I_par_s)
    )
    assert sp.simplify(V_sleep_dddd_crit - 3 * M_t * g_t * l_t) == 0
    critical = 2 * sp.sqrt(I_perp_s * M_t * g_t * l_t) / I_par_s
    height = M_t * g_t * l_t
    gap = V_sleep.subs(w3_s, critical) - height
    assert sp.factor(gap - height * (1 - sp.cos(th_s))**2 / (1 + sp.cos(th_s))) == 0


    # ------------------------------------------------------------------
    # 6. Non-holonomic rolling sphere on rotating turntable (SymPy + DOP853)
    # ------------------------------------------------------------------
    Cl3, (e1, e2, e3) = make_cl3()
    e12 = e1 * e2
    M_sp, a_sp, kI_sp, w_t, fx, fy, vx_r, vy_r = var("M_sp a_sp kI_sp w_t fx fy vx_r vy_r")
    F_f = fx * e1 + fy * e2
    v_cm_s = vx_r * e1 + vy_r * e2
    Om_t_s = w_t * e12
    I0_sp = kI_sp * M_sp * a_sp**2
    Om_dot_s = grade(Cl3, (-a_sp * e3) * F_f, 2) / I0_sp
    v_dot_s = F_f / M_sp
    # Constraint diff: v_dot - a e3 . Om_dot = v_cm . Om_t
    e3_dot_om = grade(Cl3, e3 * Om_dot_s, 1)
    assert_cl_zero(e3_dot_om + F_f / (kI_sp * M_sp * a_sp), "e3 . Om_dot == -F_f / (kI M a)")
    eq_nh = (v_dot_s - a_sp * e3_dot_om) - grade(Cl3, v_cm_s * Om_t_s, 1)
    sol_f = solve(
        [cl_coeff(eq_nh, (0,)) == 0, cl_coeff(eq_nh, (1,)) == 0],
        [fx, fy],
        solution_dict=True,
    )[0]
    v_dot_solved = cl_subs(Cl3, v_dot_s, sol_f)
    v_dot_expected = (kI_sp / (1 + kI_sp)) * grade(Cl3, v_cm_s * Om_t_s, 1)
    assert_cl_zero(v_dot_solved - v_dot_expected, "Rolling sphere v_dot = (kI/(1+kI)) v . Om_t")
    assert expand(cl_subs(Cl3, (kI_sp / (1 + kI_sp)) * e1, {kI_sp: SR(2) / 5}) - SR(2) / 7 * e1).is_zero()

    # Numerical DOP853 verification of circular orbit radius & non-holonomic rolling constraint
    wt_num, kI_num, a_num = 3.0, 2.0 / 5.0, 0.2
    factor_nh = kI_num / (1.0 + kI_num)  # 2/7
    lam_orb = factor_nh * wt_num
    # Initial state at r(0) = (1, 0), r_center = (0, 0), v(0) = (0, -lam_orb)
    # Check v . Om_t = (vx e1 + vy e2) . (wt e12) = -wt vy e1 + wt vx e2 -> with r=(1,0), v=(0, -lam),
    # vdot = (lam * wt, 0)? Wait: r(t) = (cos(-lam t), sin(-lam t)) = (cos(lam t), -sin(lam t)),
    # v(t) = (-lam sin(lam t), -lam cos(lam t)), v . (wt e12) = wt*(+lam cos, -lam sin),
    # so factor * (v . Om_t) = (+lam^2 cos(lam t), -lam^2 sin(lam t))? No: d^2/dt^2 cos(lam t) = -lam^2 cos!
    # Wait: let's compute (v_x e1 + v_y e2) . e12 = v_x e2 - v_y e1! Wait: e1 . (e1 e2) = +e2, e2 . (e1 e2) = -e1!
    # Yes! So v . (wt e12) = (-wt v_y, +wt v_x), which is COUNTERCLOCKWISE rotation by +90 deg!
    # So for orbit with r=(1,0), counterclockwise initial velocity v=(0, +lam_orb) gives v . Om_t = (-wt lam_orb, 0),
    # so vdot = factor * (-wt lam_orb, 0) = (-lam_orb^2, 0), exact centripetal acceleration!
    # Initial spin Omega = [w23, w31, w12]: constraint v - a (e3 . Om) = r . Om_t
    # e3 . (w23 e23 + w31 e31 + w12 e12) = w31 e1 - w23 e2!
    # So v_x - a w31 = -wt r_y,  v_y + a w23 = +wt r_x.
    # At r=(1,0), v=(0, lam_orb): w31(0) = 0, w23(0) = (wt * 1 - lam_orb) / a.
    y0_nh = [1.0, 0.0, 0.0, lam_orb, (wt_num - lam_orb) / a_num, 0.0, 0.0]

    def rhs_nh(_t, s):
        _rx, _ry, vx, vy, _w23, _w31, _w12 = s
        # Compute F_f/M = factor * (v . Om_t) = factor * (-wt * vy, +wt * vx)
        fx_m = -factor_nh * wt_num * vy
        fy_m = +factor_nh * wt_num * vx
        # Om_dot = (-a e3) ^ (F_f) / (kI M a^2) = -(e3 e1 fx_m + e3 e2 fy_m)/(kI a) = (-fy_m e23 + fx_m e31)/(kI a)?
        # Wait: e3 * e1 = +e31, e3 * e2 = -e23 => -(e3 ^ (fx e1 + fy e2)) = +fy e23 - fx e31!
        # Let's check: e3 . (Om_dot) = (+fy/(kI a) e23 - fx/(kI a) e31) * e3 ? No, e3 . e31 = +e1, e3 . e23 = -e2 =>
        # e3 . (+fy e23 - fx e31)/(kI a) = (-fy e2 - fx e1)/(kI a), so -a e3 . Om_dot = (+fx e1 + fy e2)/kI = (F_f/M)/kI!
        dw23 = +fy_m / (kI_num * a_num)
        dw31 = -fx_m / (kI_num * a_num)
        return [vx, vy, fx_m, fy_m, dw23, dw31, 0.0]

    T_nh = 2.0 * math.pi / lam_orb
    sol_nh = solve_ivp(rhs_nh, (0.0, 3.0 * T_nh), y0_nh, method="DOP853", rtol=1e-13, atol=1e-14)
    rx_n, ry_n, vx_n, vy_n, w23_n, w31_n = sol_nh.y[0], sol_nh.y[1], sol_nh.y[2], sol_nh.y[3], sol_nh.y[4], sol_nh.y[5]
    rad_err = float(np.max(np.abs(np.hypot(rx_n, ry_n) - 1.0)))
    noslip_x_err = float(np.max(np.abs((vx_n - a_num * w31_n) - (-wt_num * ry_n))))
    noslip_y_err = float(np.max(np.abs((vy_n + a_num * w23_n) - (wt_num * rx_n))))
    assert rad_err < 1e-13, f"Rolling sphere orbit radius drift {rad_err}"
    assert max(noslip_x_err, noslip_y_err) < 1e-12, f"Non-holonomic no-slip error {max(noslip_x_err, noslip_y_err)}"

    # ------------------------------------------------------------------
    # 7. Hamilton-Jacobi PDE, F1 Canonical Transform & Action-Angle (SymPy)
    # ------------------------------------------------------------------
    x_aa, E_aa, m_aa, w_aa, Q_aa = sp.symbols("x_aa E_aa m_aa w_aa Q_aa", positive=True, real=True)
    x_max_aa = sp.sqrt(2 * E_aa / (m_aa * w_aa**2))
    I_aa = sp.simplify(4 / (2 * sp.pi) * sp.integrate(sp.sqrt(2 * m_aa * E_aa - m_aa**2 * w_aa**2 * x_aa**2), (x_aa, 0, x_max_aa)))
    assert sp.simplify(I_aa - E_aa / w_aa) == 0
    I_sym = sp.symbols("I_sym", positive=True, real=True)
    H_of_I = w_aa * I_sym
    assert sp.simplify(sp.diff(H_of_I, I_sym) - w_aa) == 0

    # 7b. Verify 1D HO complete integral W(x, E) solves stationary HJ PDE (dW/dx)^2/(2m) + 1/2 m w^2 x^2 == E
    W_ho = sp.integrate(sp.sqrt(2 * m_aa * E_aa - m_aa**2 * w_aa**2 * x_aa**2), x_aa)
    dW_dx = sp.simplify(sp.diff(W_ho, x_aa))
    assert sp.simplify(dW_dx**2 / (2 * m_aa) + sp.Rational(1, 2) * m_aa * w_aa**2 * x_aa**2 - E_aa) == 0, "1D HO Hamilton-Jacobi PDE failed"

    # 7c. Verify Type-1 generating function F1(q, Q) = 1/2 m w q^2 cot(Q) maps H(q,p) -> K = w P with {q,p}_{Q,P} == 1
    q_f1, Q_f1, P_f1 = sp.symbols("q_f1 Q_f1 P_f1", positive=True, real=True)
    F1_ho = sp.Rational(1, 2) * m_aa * w_aa * q_f1**2 * sp.cot(Q_f1)
    # P = -dF1/dQ = 1/2 m w q^2 / sin^2(Q) => q(Q,P) = sqrt(2 P / (m w)) * sin(Q)
    P_expr_f1 = sp.simplify(-sp.diff(F1_ho, Q_f1))
    q_of_QP = sp.sqrt(2 * P_f1 / (m_aa * w_aa)) * sp.sin(Q_f1)
    assert sp.simplify(P_expr_f1.subs(q_f1, q_of_QP) - P_f1) == 0
    p_of_QP = sp.simplify(sp.diff(F1_ho, q_f1).subs(q_f1, q_of_QP))
    assert sp.simplify(p_of_QP - sp.sqrt(2 * m_aa * w_aa * P_f1) * sp.cos(Q_f1)) == 0
    pb_q_p = sp.simplify(sp.diff(q_of_QP, Q_f1) * sp.diff(p_of_QP, P_f1) - sp.diff(q_of_QP, P_f1) * sp.diff(p_of_QP, Q_f1))
    assert sp.simplify(pb_q_p - 1) == 0, "F1 canonical Poisson bracket {q,p}_{Q,P} != 1"
    K_ho = sp.simplify(p_of_QP**2 / (2 * m_aa) + sp.Rational(1, 2) * m_aa * w_aa**2 * q_of_QP**2)
    assert sp.simplify(K_ho - w_aa * P_f1) == 0, "F1 transformed Hamiltonian K != w P"

    # At fixed angle the periodic part of W has no frequency dependence for this
    # oscillator. The entire correction comes from the change of q at fixed Q,P.
    G1 = sp.diff(F1_ho, w_aa).subs(q_f1, q_of_QP)
    G2 = -p_of_QP * sp.diff(q_of_QP, w_aa)
    assert sp.trigsimp(G1 - G2) == 0
    assert sp.trigsimp(G2 - P_f1 * sp.sin(2 * Q_f1) / (2 * w_aa)) == 0
    ecc, anomaly = sp.symbols("ecc anomaly", real=True)
    weight = 1 - ecc * sp.cos(anomaly)
    cos_true = (sp.cos(anomaly) - ecc) / weight
    assert sp.integrate(sp.cancel((ecc + cos_true) * weight), (anomaly, 0, 2*sp.pi)) == 0

    # 7d. 2D Kepler action-angle degeneracy: H(Ir, Ith) = -m k^2 / (2 (Ir + Ith)^2) => omega_r == omega_theta
    k_kep, Ir_sym, Ith_sym = sp.symbols("k_kep Ir_sym Ith_sym", positive=True, real=True)
    H_kep_aa = -m_aa * k_kep**2 / (2 * (Ir_sym + Ith_sym) ** 2)
    assert sp.simplify(sp.diff(H_kep_aa, Ir_sym) - sp.diff(H_kep_aa, Ith_sym)) == 0, "Kepler action-angle degeneracy failed"

    # ------------------------------------------------------------------
    # 8. Relativistic EM field action & charged particle action (SymPy + Cl13)
    # ------------------------------------------------------------------
    E1_e, E2_e, E3_e, B1_e, B2_e, B3_e, c_e, eps0_e = var("E1_e E2_e E3_e B1_e B2_e B3_e c_e eps0_e")
    E_s = (E1_e * g1 + E2_e * g2 + E3_e * g3) * g0
    B_s = (B1_e * g1 + B2_e * g2 + B3_e * g3) * g0
    F_s = E_s + I4 * c_e * B_s
    assert expand(scalar_part(F_s * F_s) - (E1_e**2 + E2_e**2 + E3_e**2 - c_e**2 * (B1_e**2 + B2_e**2 + B3_e**2))).is_zero()

    # Euler-Lagrange of L_EM = (eps0 / 2) <F^2>_0 - j . A reproduces d . F = j / (eps0 c) on all 4 spacetime components:
    x0s, x1s, x2s, x3s = sp.symbols("x0s x1s x2s x3s", real=True)
    coords_sp = [x0s, x1s, x2s, x3s]
    eta_sp = [1, -1, -1, -1]
    c_sp, eps0_sp = sp.symbols("c_sp eps0_sp", positive=True, real=True)
    A_sp = [sp.Function(f"A_{mu}")(*coords_sp) for mu in range(4)]
    j_sp = [sp.Function(f"j_{mu}")(*coords_sp) for mu in range(4)]
    # F = c (partial ^ A): components d^mu A_nu - d^nu A_mu = eta^{mu mu} d_mu A_nu - eta^{nu nu} d_nu A_mu
    # Use upper/lower covector A_dn[mu] = A . g_mu, F_{mu nu} = c (d_mu A_nu - d_nu A_mu) where A_nu = eta_{nu nu} A^nu
    # Keep covariant A_mu_sp = eta_sp[mu] * A_sp[mu] so F_{mu nu} = c (d_mu A_nu - d_nu A_mu):
    A_dn_sp = [eta_sp[mu] * A_sp[mu] for mu in range(4)]
    F_mn = [
        [c_sp * (sp.diff(A_dn_sp[nu], coords_sp[mu]) - sp.diff(A_dn_sp[mu], coords_sp[nu])) for nu in range(4)]
        for mu in range(4)
    ]
    # Scalar <F^2>_0 = -1/2 F_{mu nu} F^{mu nu} = -(c^2/2) * ... with (+,-,-,-): F_{0i}^2 = -F_{0i} F^{0i} => +E^2!
    # Check: E_i = F_{i 0} = c(d_i A_0 - d_0 A_i); B_k = F_{i j} terms;
    # Indeed (-1/2) * sum_{mu,nu} eta^{mu mu} eta^{nu nu} F_{mu nu}^2:
    # For (0, i): eta^00 * eta^{ii} = -1, two terms (0,i)&(i,0) give (-1/2)*2*(-1)*F_{0i}^2 = +F_{0i}^2!
    # For (i, j): eta^{ii} * eta^{jj} = +1, two terms give -F_{ij}^2! Matches E^2 - c^2 B^2!
    F_sq_half = sp.Integer(0)
    for mu in range(4):
        for nu in range(4):
            F_sq_half += sp.Rational(-1, 4) * eta_sp[mu] * eta_sp[nu] * F_mn[mu][nu] ** 2
    # Check it equals E^2 - c^2 B^2 with phi = c A_0, vec(A) = (A^1, A^2, A^3) so A_i = -A^i =>
    # F_{i 0} = d_i(c A_0) - d_0(-A^i) = d_i phi + (1/c) d_t A^i? Wait: A^0 = phi/c => phi = c A_0, x0 = c t => d_0 = (1/c) d_t =>
    # c * d_i(A_0) - c * d_0(A_i) = d_i phi + d_t A^i = -E_i! Exact match E^2 = sum_i (-E_i)^2 = sum_i F_{0i}^2!
    L_EM_sp = eps0_sp * F_sq_half - sum(eta_sp[mu] * j_sp[mu] * A_sp[mu] for mu in range(4))
    # Euler-Lagrange w.r.t. d(A_rho): d_alpha (dL / d(d_alpha A_rho)) - dL / d(A_rho) == 0
    # Note dL/d(d_alpha A_rho) = eps0 * sum_{mu,nu} (-1/2) eta^{mu} eta^{nu} F_{mu nu} c (eta_nu dF) ...
    for rho in range(4):
        el_em = -sp.diff(L_EM_sp, A_sp[rho])
        for alpha in range(4):
            dA_sym = sp.Symbol(f"dA_{alpha}_{rho}")
            L_sub = L_EM_sp.subs(sp.diff(A_sp[rho], coords_sp[alpha]), dA_sym)
            el_em += sp.diff(sp.diff(L_sub, dA_sym).subs(dA_sym, sp.diff(A_sp[rho], coords_sp[alpha])), coords_sp[alpha])
        # Direct Maxwell divergence (partial . F) along g_rho component:
        # (partial . F)_rho = sum_alpha eta[alpha] d_alpha F_{alpha rho} (covariant lower index)? Wait:
        # Verify EL(rho) == eta[rho] * (j_rho - eps0 * c * sum_alpha eta[alpha] d_alpha F^{alpha rho}?):
        # Compute F^{alpha rho} = eta[alpha] * eta[rho] * F_{alpha rho} => sum_alpha d_alpha F^{alpha rho} (Wait: partial . F = g^alpha d_alpha . F = (1/2) sum g^alpha (d_alpha F)):
        divF_upper_rho = sum(eta_sp[alpha] * eta_sp[rho] * sp.diff(F_mn[alpha][rho], coords_sp[alpha]) for alpha in range(4))
        expected_el = eta_sp[rho] * (j_sp[rho] - eps0_sp * c_sp * divF_upper_rho)
        assert sp.simplify(el_em - expected_el) == 0, f"EM action EL failed for component {rho}"

    # Charged particle action L_part = -m c sqrt(x'^2) - q A . x' -> Lorentz force m d^2 x / dtau^2 = (q/c) F . x' = q (partial ^ A) . x'
    m_p, q_p = sp.symbols("m_p q_p", positive=True, real=True)
    tau_p = sp.symbols("tau_p", real=True)
    xp_sym = sp.symbols("x0p x1p x2p x3p", real=True)
    xp = [sp.Function(f"xp_{mu}")(tau_p) for mu in range(4)]
    dxp = [sp.diff(xv, tau_p) for xv in xp]
    Axp_field = [sp.Function(f"Apf_{mu}")(*xp_sym) for mu in range(4)]
    Axp_subs = {xp_sym[mu]: xp[mu] for mu in range(4)}
    xp_sq = sum(eta_sp[mu] * dxp[mu] ** 2 for mu in range(4))
    Axp_on_path = [A.subs(Axp_subs) for A in Axp_field]
    L_part_sp = -m_p * c_sp * sp.sqrt(xp_sq) - q_p * sum(eta_sp[mu] * Axp_on_path[mu] * dxp[mu] for mu in range(4))

    # Build Cl13 bivector F_path = c (partial ^ A) at the particle and check Euler-Lagrange for all 4 components:
    A_dn_p = [eta_sp[mu] * Axp_field[mu] for mu in range(4)]
    F_path_cl = Cl13.zero()
    for mu in range(4):
        for nu in range(mu + 1, 4):
            F_mn_p = c_sp * (sp.diff(A_dn_p[nu], xp_sym[mu]) - sp.diff(A_dn_p[mu], xp_sym[nu]))
            F_path_cl += SR(str(F_mn_p)) * wedge13(g_up_13[mu], g_up_13[nu])
    xp_cl = sum(SR(str(dxp[mu])) * g_dn_13[mu] for mu in range(4))
    lorentz_cl = biv_dot_vec13((SR(str(q_p)) / SR(str(c_sp))) * F_path_cl, xp_cl)

    sp_locals_part = {
        "tau_p": tau_p,
        "c_sp": c_sp,
        "m_p": m_p,
        "q_p": q_p,
        **{f"x{k}p": xp_sym[k] for k in range(4)},
        **{f"xp_{k}": xp[k].func for k in range(4)},
        **{f"Apf_{k}": Axp_field[k].func for k in range(4)},
    }

    for rho in range(4):
        v_sym = sp.Symbol(f"v_tmp_{rho}")
        dL_dv = sp.diff(L_part_sp.subs(dxp[rho], v_sym), v_sym).subs(v_sym, dxp[rho])
        # Under proper-time parameterization x'^2 = c^2 => d(x'^2)/dtau = 0 => dL_dv evaluates at sqrt(x'^2) = c:
        dL_dv_proper = (-m_p * eta_sp[rho] * dxp[rho] - q_p * eta_sp[rho] * Axp_on_path[rho])
        assert sp.simplify(dL_dv.subs(sp.sqrt(xp_sq), c_sp) - dL_dv_proper) == 0
        # Evaluate Euler-Lagrange d/dtau(dL/dv^rho) - dL/dx^rho via chain rule on field coordinates xp_sym:
        dL_dv_dtau = -m_p * eta_sp[rho] * sp.diff(dxp[rho], tau_p) - q_p * eta_sp[rho] * sum(
            sp.diff(Axp_field[rho], xp_sym[nu]) * dxp[nu] for nu in range(4)
        )
        dL_dx_rho = -q_p * sum(eta_sp[nu] * sp.diff(Axp_field[nu], xp_sym[rho]) * dxp[nu] for nu in range(4))
        el_cov_rho = dL_dv_dtau - dL_dx_rho
        # Also verify direct SymPy diff(L_part_sp) matches our chain rule at constant |x'| = c:
        el_direct = sp.diff(dL_dv_proper, tau_p) - sp.diff(L_part_sp.subs(xp_sq, c_sp**2), xp[rho])
        assert sp.simplify(el_cov_rho.subs(Axp_subs) - el_direct) == 0
        # Contravariant acceleration - (q/c) (F . x')^rho == -eta[rho] * el_cov_rho:
        lorentz_comp_rho = sp.sympify(str(dot13(lorentz_cl, g_up_13[rho])), locals=sp_locals_part)
        lhs_eom_rho = m_p * sp.diff(dxp[rho], tau_p) - lorentz_comp_rho
        assert sp.simplify(eta_sp[rho] * el_cov_rho + lhs_eom_rho) == 0, f"Particle action EL failed at {rho}"

    # ------------------------------------------------------------------
    # 9. Fluid GA identity & 3D Helmholtz vorticity bivector equation (SymPy)
    # ------------------------------------------------------------------
    xf, yf, zf, tf = sp.symbols("xf yf zf tf", real=True)
    xyz = (xf, yf, zf)
    v1 = sp.Function("v1")(xf, yf, zf, tf)
    v2 = sp.Function("v2")(xf, yf, zf, tf)
    v3 = sp.Function("v3")(xf, yf, zf, tf)
    vf = [v1, v2, v3]

    # (a) Check (v . nabla) v == 1/2 nabla(v^2) + v . (nabla ^ v)  (PLUS sign!)
    v_sq = sum(vi**2 for vi in vf)
    conv_v = [sum(vf[j] * sp.diff(vf[i], xyz[j]) for j in range(3)) for i in range(3)]
    grad_half_vsq = [sp.Rational(1, 2) * sp.diff(v_sq, xyz[i]) for i in range(3)]
    # In 3D Cl(3,0), v . (nabla ^ v) has i-th component sum_j v_j (d_j v_i - d_i v_j):
    v_dot_curl_biv = [sum(vf[j] * (sp.diff(vf[i], xyz[j]) - sp.diff(vf[j], xyz[i])) for j in range(3)) for i in range(3)]
    for i in range(3):
        assert sp.simplify(conv_v[i] - (grad_half_vsq[i] + v_dot_curl_biv[i])) == 0, "Fluid Lamb-Gromeka PLUS sign check"

    # (b) Check d_t Omega_vort + nabla ^ (v . Omega_vort) == 0 <=> I3 [d_t omega + (v.nabla)omega - (omega.nabla)v + omega (nabla.v)] == 0
    # Dualize bivector B = b23 e23 + b31 e31 + b12 e12 = I3 * (b23 e1 + b31 e2 + b12 e3)
    # Vorticity vector omega = curl v = [d_y v3 - d_z v2, d_z v1 - d_x v3, d_x v2 - d_y v1]
    om = [
        sp.diff(v3, yf) - sp.diff(v2, zf),
        sp.diff(v1, zf) - sp.diff(v3, xf),
        sp.diff(v2, xf) - sp.diff(v1, yf),
    ]
    # Note v . (I3 omega) = -v x omega in components: u = v . Omega_vort = [-(v2*om3 - v3*om2), -(v3*om1 - v1*om3), -(v1*om2 - v2*om1)]
    u_cross = [
        -(v2 * om[2] - v3 * om[1]),
        -(v3 * om[0] - v1 * om[2]),
        -(v1 * om[1] - v2 * om[0]),
    ]
    # Dual of nabla ^ u_cross is curl(u_cross):
    curl_u = [
        sp.diff(u_cross[2], yf) - sp.diff(u_cross[1], zf),
        sp.diff(u_cross[0], zf) - sp.diff(u_cross[2], xf),
        sp.diff(u_cross[1], xf) - sp.diff(u_cross[0], yf),
    ]
    div_v = sum(sp.diff(vf[i], xyz[i]) for i in range(3))
    helmholtz_std = [
        sum(vf[j] * sp.diff(om[i], xyz[j]) for j in range(3))
        - sum(om[j] * sp.diff(vf[i], xyz[j]) for j in range(3))
        + om[i] * div_v
        for i in range(3)
    ]
    for i in range(3):
        assert sp.simplify(curl_u[i] - helmholtz_std[i]) == 0, f"Helmholtz bivector/vector equivalence failed at {i}"

    # (c) General 9-component asymmetric Cauchy stress divergence genuinely constructed in Cl3:
    #     under_sigma(v) = sum_{i,j} T_{ij} (v . e_j) e_i; bar_sigma(u) derived strictly via adjoint bar_sigma(u).e_j = u.under_sigma(e_j)
    xf_c, yf_c, zf_c = var("xf_c yf_c zf_c")
    xyz_cl = (xf_c, yf_c, zf_c)
    basis3 = (e1, e2, e3)
    T_fn_cl = [[function(f"T_{i}{j}") for j in range(3)] for i in range(3)]
    T_sr_gen = [[T_fn_cl[i][j](xf_c, yf_c, zf_c) for j in range(3)] for i in range(3)]

    def build_cauchy_ops(T_grid):
        def under_op(v):
            res = Cl3.zero()
            for j in range(3):
                vj = scalar_part(v * basis3[j])
                for i in range(3):
                    res += T_grid[i][j] * vj * basis3[i]
            return res

        def bar_op(u):
            # Construct adjoint purely from definition: bar_sigma(u) . e_j == u . under_sigma(e_j)
            res = Cl3.zero()
            for j in range(3):
                res += scalar_part(u * under_op(basis3[j])) * basis3[j]
            return res

        return under_op, bar_op

    def cl_div3(vec_field):
        return sum(scalar_part(cl_diff(Cl3, vec_field, xyz_cl[j]) * basis3[j]) for j in range(3))

    def _assert_cl_expand_zero(expr, msg):
        for m_k, c_k in expr.monomial_coefficients().items():
            if not SR(c_k).expand().is_zero():
                raise AssertionError(f"Non-zero Cl3 monomial {m_k}: {SR(c_k).expand()}. {msg}")

    under_sigma, bar_sigma = build_cauchy_ops(T_sr_gen)

    # 1) Verify adjoint property for arbitrary u, v in R^3
    u_arb = sum(var(f"ua_{k}") * basis3[k] for k in range(3))
    v_arb = sum(var(f"va_{k}") * basis3[k] for k in range(3))
    assert (scalar_part(u_arb * under_sigma(v_arb)) - scalar_part(v_arb * bar_sigma(u_arb))).expand().is_zero(), (
        "Cauchy stress adjoint property u . under_sigma(v) == v . bar_sigma(u) failed"
    )

    # 2) Verify dot_under_sigma(dot_nabla) == sum_k e_k (nabla . bar_sigma(e_k)) on arbitrary 9-component T_ij(x,y,z)
    div_under_cl = sum((cl_diff(Cl3, under_sigma(basis3[j]), xyz_cl[j]) for j in range(3)), Cl3.zero())
    sum_ek_div_bar_cl = sum((basis3[k] * cl_div3(bar_sigma(basis3[k])) for k in range(3)), Cl3.zero())
    _assert_cl_expand_zero(
        div_under_cl - sum_ek_div_bar_cl,
        "dot_under_sigma(dot_nabla) == sum_k e_k (nabla . bar_sigma(e_k))",
    )

    # 3) Asymmetric counterexample in Cl3: T_10 = xf_c, T_01 = 2*yf_c => dot_under_sigma(dot_nabla) - dot_bar_sigma(dot_nabla) == 2 e1 + e2 != 0
    T_asym = [[SR(0) for _ in range(3)] for _ in range(3)]
    T_asym[0][1] = 2 * yf_c
    T_asym[1][0] = xf_c
    under_asym, bar_asym = build_cauchy_ops(T_asym)
    div_under_asym = sum((cl_diff(Cl3, under_asym(basis3[j]), xyz_cl[j]) for j in range(3)), Cl3.zero())
    div_bar_asym = sum((cl_diff(Cl3, bar_asym(basis3[j]), xyz_cl[j]) for j in range(3)), Cl3.zero())
    _assert_cl_expand_zero((div_under_asym - div_bar_asym) - (2 * e1 + e2), "Asymmetric Cauchy stress Cl3 operator mismatch")

    return {
        "gtg_static_linearized_and_geodesic": "verified",
        "gtg_gullstrand_painleve_exact_torsion_free_and_einstein": "verified",
        "dirac_hestenes_arbitrary_A_conservation": "verified",
        "dirac_hestenes_u1_gauge_and_charge_conjugation": "verified",
        "pga_right_complement_regressive_join_and_newton_euler": "verified",
        "sleeping_top_effective_potential": "critical gap and Taylor coefficients verified",
        "adiabatic_chain_rule_and_kepler_average": "verified",
        "sleeping_top_fourth_derivative_3Mgl": "verified",
        "rolling_sphere_turntable_radius_err": rad_err,
        "rolling_sphere_noslip_err": max(noslip_x_err, noslip_y_err),
        "hamilton_jacobi_f1_and_kepler_action_angle": "verified",
        "relativistic_em_and_particle_action": "verified",
        "fluid_lamb_gromeka_and_helmholtz_vorticity": "verified",
        "cauchy_stress_cl3_asymmetric_divergence": "verified",
    }


def main() -> int:
    tests: List[tuple[str, Callable[[], Dict[str, Any]]]] = [
        ("1. 三维平直几何代数公理、BAC-CAB、阶对合 M*、镜像与四元数", check_cl3_axioms_and_quaternions),
        ("2. 曲线活动标架/旋转双矢量、抛体直角中线与圆偏振振子", check_frenet_projectile_and_oscillator),
        ("3. 双反射旋子、ZYZ 分解、真死锁、旋转系导数与自转平面摆", check_rotors_zyz_and_noninertial),
        ("4. 刚体惯量算子、重陀螺换位子与中轴翻转连续群保模积分", check_rigid_body_and_dzhanibekov),
        ("5. 反平方轨道速端圆、吸引/排斥双曲散射、GR 进动与四维旋量正则化", check_kepler_rutherford_mercury_ks),
        ("6. 分析力学：连续对称守恒律、Spin(3) 变分与辛相空间", check_analytical_mechanics),
        ("7. 时空代数 (1,3)、运动波频移、单行电磁方程、F^2 与能动张量", check_sta_maxwell_and_doppler),
        ("8. 无扭转平行输运、随动双曲直角三角角亏与双推进半因子", check_fermi_walker_and_thomas_precession),
        ("9. 几何微积分二阶导数恒等式、二维单演方程与 k=1,2,3 统一积分定理", check_geometric_calculus),
        ("10. 3D PGA 退化度规、对偶点交线与螺旋子平移", check_pga_cl301),
        ("11. GTG 引力规范、狄拉克实旋量、PGA 右补并、睡眠陀螺、非完整滚球、作用量-角、电磁作用量与流体涡量", check_gtg_dirac_and_p2_mechanics),
    ]

    report: Dict[str, Any] = {"summary": {"total": len(tests), "passed": 0, "failed": 0}, "checks": []}
    for name, fn in tests:
        try:
            details = fn()
            report["summary"]["passed"] += 1
            report["checks"].append({"name": name, "status": "PASS", "details": details})
            print(f"[PASS] {name}")
        except Exception as exc:
            report["summary"]["failed"] += 1
            report["checks"].append({"name": name, "status": "FAIL", "error": repr(exc)})
            print(f"[FAIL] {name}: {exc}")

    out_path = Path(__file__).resolve().with_name("verification_report.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote verification report -> {out_path}")
    return 0 if report["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
