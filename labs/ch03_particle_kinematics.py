#!/usr/bin/env python3
"""Ch 03 — Darboux Frame, Thales Extremum, and Phasor Oscillator

Verifies 3D helix Darboux bivector evolution, Galileo velocity-parallelogram orthogonality (Thales theorem), inclined-plane range optimization, and counter-rotating damped phasor operators.

Part of the companion suite for *Geometric Algebra for Classical and Relativistic Mechanics*
by Zhihua Liang (https://github.com/magicknight/ga-mechanics).
"""

import math
import numpy as np

def gp(A, B):
    out = np.zeros(8)
    for a in range(8):
        for b in range(8):
            swaps = sum(
                (b & ((1 << i) - 1)).bit_count()
                for i in range(3) if (a >> i) & 1
            )
            out[a ^ b] += ((-1) ** swaps) * A[a] * B[b]
    return out

def vec(v):
    return np.array([0.0, v[0], v[1], 0.0, v[2], 0.0, 0.0, 0.0])  # 3-vector

def grade(M, k):
    return np.array([M[m] if m.bit_count() == k else 0.0 for m in range(8)])

def wedge(A, B):
    # Valid for grade-1 vectors A ^ B; higher grades sum by grade parts.
    return grade(gp(A, B), 2)

def dot_vb(v, B):
    return 0.5 * (gp(v, B) - gp(B, v))

def exp_biv(B, ang):
    # Requires unit 2-blade with B^2 == -1.
    e0 = np.array([math.cos(ang), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    return e0 + math.sin(ang) * B

I3 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
e12 = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])

# 1. 3D helix Darboux frame-rotation bivector check (b_hat = -v_hat n_hat I3)
a_h, b_h, s = 1.6, 0.9, 1.37
c_h = math.hypot(a_h, b_h)
kappa, tau, th = a_h / c_h**2, b_h / c_h**2, s / c_h
v_hat = vec([-a_h * math.sin(th) / c_h, a_h * math.cos(th) / c_h, b_h / c_h])
n_hat = vec([-math.cos(th), -math.sin(th), 0.0])
b_hat = -gp(gp(v_hat, n_hat), I3)
dv_ds = vec([-a_h * math.cos(th) / c_h**2, -a_h * math.sin(th) / c_h**2, 0.0])
dn_ds = vec([math.sin(th) / c_h, -math.cos(th) / c_h, 0.0])
db_ds = -gp(gp(dv_ds, n_hat) + gp(v_hat, dn_ds), I3)
Om_curv = kappa * wedge(v_hat, n_hat) + tau * wedge(n_hat, b_hat)
frames = ((v_hat, dv_ds), (n_hat, dn_ds), (b_hat, db_ds))
assert all(np.allclose(de, dot_vb(ek, Om_curv)) for ek, de in frames)

# 2. Projectile velocity-parallelogram product, max range, Thales (v0 . vf == 0)
v0_mag, alpha, g_mag = 30.0, math.radians(20.0), 9.81
beta_opt = math.pi / 4.0 + 0.5 * alpha
R_th = v0_mag**2 / (g_mag * (1.0 + math.sin(alpha)))
t_opt = 2.0 * v0_mag * math.sin(beta_opt - alpha) / (g_mag * math.cos(alpha))
v0_mv = vec([v0_mag * math.cos(beta_opt), v0_mag * math.sin(beta_opt), 0.0])
g_mv = vec([0.0, -g_mag, 0.0])
vf_mv, rf_mv = v0_mv + g_mv * t_opt, v0_mv * t_opt + 0.5 * g_mv * t_opt**2
assert np.allclose(gp(vf_mv - v0_mv, vf_mv + v0_mv), 2.0 * gp(g_mv, rf_mv))
assert abs(float(gp(v0_mv, vf_mv)[0])) < 1e-11
assert abs(R_th - float(np.linalg.norm(rf_mv))) < 1e-12
betas = np.linspace(alpha + 1e-4, math.pi / 2 - 1e-4, 2000)
R_scan = [
    2 * v0_mag**2 * math.sin(b - alpha) * math.cos(b) / (g_mag * math.cos(alpha)**2)
    for b in betas
]
assert R_th >= max(R_scan) - 1e-6

# 3. Damped oscillator counter-rotating phasors ODE check
gam, w0 = 0.45, 2.3
r0_mv, v0_mv_osc = vec([1.2, -0.3, 0.0]), vec([0.4, 2.1, 0.0])
wd = math.sqrt(w0**2 - 0.25 * gam**2)
v_adj = (v0_mv_osc + 0.5 * gam * r0_mv) / wd
r_plus, r_minus = 0.5 * (r0_mv - gp(v_adj, e12)), 0.5 * (r0_mv + gp(v_adj, e12))
def r_osc(t):
    p = gp(r_plus, exp_biv(e12, wd * t))
    m = gp(r_minus, exp_biv(e12, -wd * t))
    return math.exp(-0.5 * gam * t) * (p + m)

h, t_t = 2e-3, 1.82
r_t = r_osc(t_t)
dr_t = (
    -r_osc(t_t + 2*h) + 8*r_osc(t_t + h) - 8*r_osc(t_t - h) + r_osc(t_t - 2*h)
) / (12*h)
d2r_t = (
    -r_osc(t_t + 2*h) + 16*r_osc(t_t + h) - 30*r_t
    + 16*r_osc(t_t - h) - r_osc(t_t - 2*h)
) / (12*h**2)
ode_res = float(np.linalg.norm(d2r_t + gam * dr_t + w0**2 * r_t))
assert ode_res < 1e-9
v0_vf = gp(v0_mv, vf_mv)[0]
print(
    f"Darboux PASS | R_max={R_th:.4f} m, v0.vf={v0_vf:.1e}"
    f" | ODE res={ode_res:.2e}"
)
