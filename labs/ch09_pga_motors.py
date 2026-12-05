#!/usr/bin/env python3
"""Ch 09 — 16D 3D Projective Geometric Algebra (PGA) Motor & Newton-Euler Engine

Builds the full 16-dimensional degenerate Cl(3,0,1) geometric product, combinatorial right complement J_R, join/meet duality, screw motors, and Euler equations.

Part of the companion suite for *Geometric Algebra for Classical and Relativistic Mechanics*
by Zhihua Liang (https://github.com/magicknight/ga-mechanics).
"""

import math, numpy as np

REV = np.array([(-1) ** (m.bit_count() * (m.bit_count() - 1) // 2) for m in range(16)], dtype=float)
def gp(A: np.ndarray, B: np.ndarray, outer: bool = False) -> np.ndarray:
    out = np.zeros(16)
    for a in range(16):
        for b in range(16):
            if (a & b & 1) != 0 or (outer and (a & b) != 0): continue  # e0^2=0; strict meet wedge when outer=True
            swaps = sum((b & ((1 << i) - 1)).bit_count() for i in range(4) if (a >> i) & 1)
            out[a ^ b] += ((-1) ** swaps) * A[a] * B[b]
    return out
def wedge(A, B): return gp(A, B, outer=True)
def basis(idx): v = np.zeros(16); v[idx] = 1.0; return v
e0, e1, e2, e3 = basis(1), basis(2), basis(4), basis(8)
e12, I3 = gp(e1, e2), gp(gp(e1, e2), e3)
# Precompute combinatorial right complement J_R (e_A ^ J_R(e_A) = +e0 I3) and exact inverse J_R_inv:
JR_SIGN = np.zeros(16); [JR_SIGN.__setitem__(a, wedge(basis(a), basis(15 ^ a))[15]) for a in range(16)]
def J_R(X): out = np.zeros(16); [out.__setitem__(15 ^ a, JR_SIGN[a] * X[a]) for a in range(16)]; return out
def J_R_inv(Y): out = np.zeros(16); [out.__setitem__(a, JR_SIGN[a] * Y[15 ^ a]) for a in range(16)]; return out
def join(A, B): return J_R_inv(wedge(J_R(A), J_R(B)))

P = wedge(wedge(e1 - 1.0*e0, e2 - 0.0*e0), e3 - 0.0*e0)  # Dual point P(1,0,0) = I3(1 + e0 e1) via 3-plane meet
T, R = basis(0) - 0.5*gp(e0, e2), math.cos(math.pi/4)*basis(0) - math.sin(math.pi/4)*e12
M = gp(R, T)                                              # M = R T: translate +e2 first, then rotate 90 deg in e12
P_fin = gp(gp(M, P), M * REV)                             # Sandwich image must land at (-1, 1, 0)
assert np.allclose(P_fin, gp(I3, basis(0) + gp(e0, -e1 + e2)))
P2 = wedge(wedge(e1 - 0.0*e0, e2 - 2.0*e0), e3 - 0.0*e0)
assert np.allclose(join(P, P2), gp(I3, e2*2 - e1) + 2.0 * gp(e0, e3))  # (1,0,0) vee (0,2,0) = I3(x2-x1)+e0(x1 x x2)

ell = wedge(e1 - 0.8*e0, e2 - 0.5*e0)                     # Vertical line 2-blade through p0=(0.8, 0.5, 0)
M_sc = gp(math.cos(0.7)*basis(0) - math.sin(0.7)*ell, basis(0) - 0.6*gp(e0, e3))
M_norm = gp(M_sc, M_sc * REV)
assert np.allclose(M_norm, basis(0)) and abs(M_norm[15]) < 1e-15  # Unit norm + Study degenerate pseudoscalar condition
V_tw, W_wr = gp(I3, 2*e1 + e3) + gp(e0, 3*e2 + 4*e3), 5.0 * ell
pwr = wedge(V_tw, W_wr)[15]                               # Grade-4 wedge coefficient of e0*I3 is instantaneous power
assert abs(pwr - 5.0 * (4.0 + 0.5*2.0 - 0.8*0.0)) < 1e-13
wb, vb = 2*e1 - e2 + 0.5*e3, e1 + 3*e2 - 2*e3
Vb_rk, Pb_rk = gp(I3, wb) + gp(e0, vb), gp(I3, 2.5*vb) + gp(e0, 0.4*e1 + 1.2*e2 - 0.3*e3)
comm_PV = 0.5 * (gp(Pb_rk, Vb_rk) - gp(Vb_rk, Pb_rk))     # P_b x V_b gives I3(m w_b x v_b) + e0(w_b x L_b)
assert np.allclose(comm_PV, gp(I3, 2.5*(0.5*e1+4.5*e2+7*e3)) + gp(e0, (-0.3*e1+0.8*e2+2.8*e3)))
print(f"PGA M=RT + Join + Newton-Euler PASS | Study e0I3={M_norm[15]:.1e} | Power={pwr:.2f}")
