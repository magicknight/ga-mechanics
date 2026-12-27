#!/usr/bin/env python3
"""Ch 06 — Symplectic Area Transfer in a 2-DOF Coupled Oscillator"""

import numpy as np

kappa, T, side = 0.35, 10.0, 0.42
A0 = side**2
assert abs(kappa) < 1


def exact_areas():
    wp, wm = np.sqrt(1 + kappa), np.sqrt(1 - kappa)
    u, v = wp*T, wm*T
    D = (wp/wm + wm/wp) / 2
    C = np.cos(u)*np.cos(v) + D*np.sin(u)*np.sin(v)
    return A0 * np.array([1 + C, 1 - C]) / 2


def grad(q):
    return q + kappa*q[::-1]


def areas(steps, verlet=True):
    # Rows label oscillators. Columns track edges.
    q = np.array([[side, 0.], [0., 0.]])
    p = np.array([[0., side], [0., 0.]])
    h = T / steps
    for _ in range(steps):
        if verlet:
            p -= (h/2) * grad(q)
            q += h * p
            p -= (h/2) * grad(q)
        else:
            q, p = q + h*p, p - h*grad(q)
    return q[:, 0]*p[:, 1] - q[:, 1]*p[:, 0]


ref = exact_areas()
print("exact:", ref)
for n in (500, 1000, 2000):
    A = areas(n)
    delta = A - ref
    err = abs(A.sum() - A0)
    eu = abs(areas(n, False).sum() - A0)
    assert err < 1e-13
    if kappa == 0:
        assert abs(A[0] - A0) < 1e-13 and A[1] == 0
    if (kappa, T, n, side) == (0.35, 10., 500, 0.42):
        assert A[1] > 0.17 and eu > 0.02
        assert np.max(np.abs(delta)) < 9e-6
    print(f"h={T/n:.3f}  A={A}  delta={delta}")
    print(f"sum err={err:.2e}  Euler err={eu:.3f}")
