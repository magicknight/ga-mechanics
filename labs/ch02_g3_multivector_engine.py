#!/usr/bin/env python3
"""Ch 02 — Pure-NumPy G_3 Multivector Engine"""

import numpy as np

GRADE_SIGN = np.array(
    [(-1) ** m.bit_count() for m in range(8)], dtype=float
)


def gp(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cl(3,0) geometric product on 8-component bitmask multivectors."""
    out = np.zeros(8)
    for a in range(8):
        for b in range(8):
            swaps = sum(
                (b & ((1 << i) - 1)).bit_count()
                for i in range(3)
                if (a >> i) & 1
            )
            out[a ^ b] += ((-1) ** swaps) * A[a] * B[b]
    return out


# bits 1,2,4
def vec(x, y, z):
    return np.array([0.0, x, y, 0.0, z, 0.0, 0.0, 0.0])


def grade(M, k):
    return np.array(
        [M[m] if m.bit_count() == k else 0.0 for m in range(8)]
    )


a, b = vec(2, -1, 2), vec(1, 3, -1)
# Valid for pure nonzero grade-1 vectors
a_inv = a / np.dot(a, a)
# a^{-1} b rotate-scale operator
rot_scale = gp(a_inv, b)
# Invertible vector division
assert np.allclose(gp(a, rot_scale), b)

M1, M2, M3 = (
    np.linspace(0.3, 1.7, 8),
    np.sin(np.arange(8) + 1.0),
    np.cos(np.arange(8) + 0.5),
)
# Associativity check
assert np.allclose(gp(gp(M1, M2), M3), gp(M1, gp(M2, M3)))

# xy orbit, xz mirror
r, p, n = vec(1.2, 0.5, 0.0), vec(-0.4, 1.8, 0.0), vec(0, 1, 0)
L = grade(gp(r, p), 2)
# Universal reflection n M* n
L_reflected = gp(gp(n, L * GRADE_SIGN), n)
# Normal bivector flips sign
assert np.allclose(L_reflected, -L)
print(
    "a^{-1}b =",
    np.round(rot_scale, 4),
    "| dL =",
    np.linalg.norm(L_reflected + L),
)
