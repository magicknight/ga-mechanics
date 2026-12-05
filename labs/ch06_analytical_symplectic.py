#!/usr/bin/env python3
"""Ch 06 — Symplectic Area Transfer in a 2-DOF Coupled Oscillator

Demonstrates symplectic velocity-Verlet preservation of wedge-product phase-space 2-forms and Poincare-invariant energy-area exchange.

Part of the companion suite for *Geometric Algebra for Classical and Relativistic Mechanics*
by Zhihua Liang (https://github.com/magicknight/ga-mechanics).
"""

import numpy as np

kappa, dt, steps, A0 = 0.35, 0.02, 500, 0.42 * 0.42
def grad_V(q): return np.array([q[0] + kappa * q[1], kappa * q[0] + q[1]])

def sv_step(z):  # z = [q1, q2, p1, p2], 2nd-order symplectic Stormer-Verlet (linear system: tangent flow = state flow)
    q, p = z[:2].copy(), z[2:].copy()
    p -= 0.5 * dt * grad_V(q); q += dt * p; p -= 0.5 * dt * grad_V(q)
    return np.concatenate([q, p])

def euler_step(z):  # Non-symplectic explicit Euler for comparison
    q, p = z[:2], z[2:]
    return np.concatenate([q + dt * p, p - dt * grad_V(q)])

u_sv, v_sv = np.array([0.42, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.42, 0.0])  # spans S0 in (q1, p1)
u_eu, v_eu = u_sv.copy(), v_sv.copy()
for _ in range(steps):
    u_sv, v_sv = sv_step(u_sv), sv_step(v_sv)
    u_eu, v_eu = euler_step(u_eu), euler_step(v_eu)

A1_sv = u_sv[0] * v_sv[2] - v_sv[0] * u_sv[2]
A2_sv = u_sv[1] * v_sv[3] - v_sv[1] * u_sv[3]
A_eu = (u_eu[0] * v_eu[2] - v_eu[0] * u_eu[2]) + (u_eu[1] * v_eu[3] - v_eu[1] * u_eu[3])
assert abs(A1_sv - A0) > 0.02 and abs(A2_sv) > 0.02            # Single-plane areas transfer strongly; not separately conserved
assert abs((A1_sv + A2_sv) - A0) < 1e-13 and abs(A_eu - A0) > 0.02
print(f"SV: A1={A1_sv:.6f}, A2={A2_sv:.6f}, A1+A2={A1_sv+A2_sv:.6f} (err={abs(A1_sv+A2_sv-A0):.2e}) | Euler err={abs(A_eu-A0):.3f}")
