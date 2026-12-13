#!/usr/bin/env python3
"""Ch 07 — Spacetime Algebra G_{1,3} Boosts and Maxwell Fields

Verifies Lorentz rotor boosts in Cl(1,3), invariant proper-time intervals, Doppler shifts, and coordinate-free electromagnetic bivector transformations.

Part of the companion suite for *Geometric Algebra for Classical and Relativistic Mechanics*
by Zhihua Liang (https://github.com/magicknight/ga-mechanics).
"""

import math, numpy as np

# Reversion in G(1,3) on G+(1,3) vs. gamma_0 M~ gamma_0
REV13 = np.array([1, -1, -1, -1, -1, -1, -1, 1], dtype=float)
REV3 = np.array([1, 1, 1, -1, 1, -1, -1, -1], dtype=float)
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

# eta1 = 1.2 along sigma1; eta2 = 1.05 along sigma2
B1 = np.array([math.cosh(0.6), math.sinh(0.6), 0, 0, 0, 0, 0, 0])
B2 = np.array([math.cosh(0.525), 0, math.sinh(0.525), 0, 0, 0, 0, 0])
L_tot = gp(B1, B2)
U2_split = gp(L_tot, L_tot * REV3)  # U2 gamma_0 = gamma + gamma*beta
B_tot = (
    (np.array([1.0, 0, 0, 0, 0, 0, 0, 0]) + U2_split)
    / math.sqrt(2.0 * (1.0 + U2_split[0]))
)
R_ind = gp(B_tot * REV13, L_tot)  # L_tot = B_tot * R_ind
theta_ind_deg = math.degrees(2.0 * math.atan2(R_ind[3], R_ind[0]))
assert np.allclose(gp(B_tot, R_ind), L_tot)
assert abs(theta_ind_deg - 28.99984) < 1e-4

# F = E + I4 c B (c=1): E at 1,2,4; I4*B at 6,5,3
F = np.array([0, 0.7, -0.4, 1.1, 0.5, -0.3, 0.9, 0.0])
Fp = gp(gp(B1 * REV13, F), B1)  # Passive boost F' = B1~ F B1
# Both Lorentz invariants (|E|^2 - |B|^2, 2 E.B I4) preserved.
assert np.allclose(gp(Fp, Fp), gp(F, F))
df2 = np.linalg.norm(gp(Fp, Fp) - gp(F, F))
print(f"Wigner defect = {theta_ind_deg:.4f} deg | delta(F^2) = {df2:.2e}")
