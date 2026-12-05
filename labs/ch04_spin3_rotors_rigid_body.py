#!/usr/bin/env python3
"""Ch 04 — Spin(3) Rotor Double Cover and Torque-Free Top Integrator

Demonstrates rotor double cover R = exp(-B*theta/2), gimbal-lock-free sandwich evolution, and manifold-preserving Lie-group integration of rigid-body Dzhanibekov flips.

Part of the companion suite for *Geometric Algebra for Classical and Relativistic Mechanics*
by Zhihua Liang (https://github.com/magicknight/ga-mechanics).
"""

import math, numpy as np

I = np.array([1.0, 2.0, 3.5])
def wdot(w):
    return np.array([(I[1]-I[2])*w[1]*w[2]/I[0], (I[2]-I[0])*w[2]*w[0]/I[1], (I[0]-I[1])*w[0]*w[1]/I[2]])
def even_mul(a, b):  # [s, b23, b31, b12] in Cl+(3,0)
    return np.array([a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3], a[0]*b[1]+a[1]*b[0]-(a[2]*b[3]-a[3]*b[2]),
                     a[0]*b[2]+a[2]*b[0]-(a[3]*b[1]-a[1]*b[3]), a[0]*b[3]+a[3]*b[0]-(a[1]*b[2]-a[2]*b[1])])
def exp_biv(b):
    th = np.linalg.norm(b)
    return np.array([1.0, *b]) if th < 1e-14 else np.array([math.cos(th), *(b * math.sin(th) / th)])

dt, w, R, flips, max_err = 0.01, np.array([0.08, 4.0, 0.05]), np.array([1.0, 0.0, 0.0, 0.0]), 0, 0.0
Ls0 = np.array([0.0, *(I * w)])
prev_sgn, max_Ls_drift = math.copysign(1.0, w[1]), 0.0
for _ in range(4000):
    k1 = wdot(w); k2 = wdot(w + 0.5*dt*k1); k3 = wdot(w + 0.5*dt*k2); k4 = wdot(w + dt*k3)
    w_next = w + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    R = even_mul(R, exp_biv(-0.5 * dt * 0.5 * (w + w_next)))
    max_err = max(max_err, abs(float(np.dot(R, R)) - 1.0))
    Ls = even_mul(even_mul(R, np.array([0.0, *(I * w_next)])), np.array([R[0], -R[1], -R[2], -R[3]]))
    max_Ls_drift = max(max_Ls_drift, float(np.linalg.norm(Ls - Ls0) / np.linalg.norm(Ls0)))
    if math.copysign(1.0, w_next[1]) != prev_sgn and abs(w_next[1]) > 1.0:  # 1.0 is the hysteresis threshold for initial w2 = 4.0
        flips += 1; prev_sgn = math.copysign(1.0, w_next[1])
    w = w_next
assert flips == 10 and max_err < 1e-13 and max_Ls_drift < 1e-3
print(f"Spin(3) 40s flips={flips}, |RR~-1|={max_err:.3e}, Ls_drift={max_Ls_drift:.2e}")
