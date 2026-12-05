#!/usr/bin/env python3
"""Ch 05 — Kepler Velocity Hodograph and 4D KS Regularization

Verifies inverse-square orbital invariance, Laplace-Runge-Lenz eccentricity vector, circular velocity hodograph, and singularity-free Kustaanheimo-Stiefel 4D spinor integration.

Part of the companion suite for *Geometric Algebra for Classical and Relativistic Mechanics*
by Zhihua Liang (https://github.com/magicknight/ga-mechanics).
"""

import math, numpy as np

a, e, m, k = 1.0, 0.99, 1.0, 1.0
w_reg = math.sqrt(k / (4.0 * m * a))
A = np.array([math.sqrt(a * (1.0 - e)), 0.0, 0.0, 0.0])   # [1, e23, e31, e12]
B = np.array([0.0, 0.0, 0.0, -math.sqrt(a * (1.0 + e))])  # Counterclockwise orbit L = +|L| e12, satisfying KS gauge

def even_e1_odd(U, V):  # U e1 V~ contains grade-1 vector and grade-3 gauge residual
    u0, u1, u2, u3 = U; v0, v1, v2, v3 = V
    r_v = np.array([u0*v0 + u1*v1 - u2*v2 - u3*v3, u1*v2 - u0*v3 + u2*v1 - u3*v0, u0*v2 + u1*v3 + u2*v0 + u3*v1])
    g3 = -u0*v1 + u1*v0 - u2*v3 + u3*v2
    return r_v, g3

ss = np.linspace(0.0, math.pi / w_reg, 200)
L_mag = math.sqrt(m * k * a * (1.0 - e**2))
u_center = np.array([0.0, (k * e) / L_mag, 0.0])         # L^{-1} k eps (L = +|L| e12, eps = e e1)
R_v, max_hodo_err, max_gauge = k / L_mag, 0.0, 0.0
for s in ss:
    U = A * math.cos(w_reg * s) + B * math.sin(w_reg * s)
    Up = w_reg * (-A * math.sin(w_reg * s) + B * math.cos(w_reg * s))
    v_num, g3 = even_e1_odd(Up, U)
    v_vec = 2.0 * v_num / float(np.dot(U, U))
    max_hodo_err = max(max_hodo_err, abs(float(np.linalg.norm(v_vec - u_center)) - R_v))
    max_gauge = max(max_gauge, abs(g3))
assert max_gauge < 1e-15 and max_hodo_err < 1e-13
print(f"KS e=0.99 orbit: max |<U' e1 U~>_3|={max_gauge:.1e}, max hodograph err={max_hodo_err:.3e}")
