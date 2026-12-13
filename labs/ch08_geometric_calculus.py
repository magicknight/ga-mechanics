#!/usr/bin/env python3
"""Ch 08 — Fundamental Theorem of Geometric Calculus & Asymmetric Cauchy Stress

Integrates directed surface derivatives over the flat disk and curved upper hemisphere, matching boundary integrals component-by-component, plus asymmetric Cauchy stress divergence.

Part of the companion suite for *Geometric Algebra for Classical and Relativistic Mechanics*
by Zhihua Liang (https://github.com/magicknight/ga-mechanics).
"""

import math, numpy as np

# 1. Ex 8.1: Polar Gauss-Legendre on disk vs. boundary (0 + pi e12)
rg, wr = np.polynomial.legendre.leggauss(48)
rp, wp = 0.5 * (rg + 1.0), 0.5 * wr
th = np.linspace(0.0, 2.0 * math.pi, 400, endpoint=False)
dt = 2.0 * math.pi / 400
RR, TT = np.meshgrid(rp, th, indexing="ij")
XX, YY = RR * np.cos(TT), RR * np.sin(TT)
WW = (wp * rp)[:, None] * dt
int_g0 = float(np.sum((YY**2 - XX**2) * WW))
int_g2 = float(np.sum(-(4 * XX * YY - 1.0) * WW))
x, y = np.cos(th), np.sin(th)
dx, dy = -np.sin(th) * dt, np.cos(th) * dt
Fx, Fy = x**2 * y + 2.0 * x, x * y**2 - 3.0 * y
bnd_g0 = float(np.sum(Fx * dx + Fy * dy))
bnd_g2 = float(np.sum(Fy * dx - Fx * dy))
assert abs(int_g0 - bnd_g0) < 1e-13 and abs(int_g2 - bnd_g2) < 1e-12

# 2. Ex 8.2 ext: Hemisphere F_nz: g0 (-pi) and g2 (-pi e12 + pi e23 + pi e31)
t_g, w_g = np.polynomial.legendre.leggauss(180)
th_m = 0.25 * math.pi * (t_g + 1.0)
ph_m = np.linspace(0.0, 2.0 * math.pi, 240, endpoint=False)
TH, PH = np.meshgrid(th_m, ph_m, indexing="ij")  # smooth at north pole
W_th = (0.25 * math.pi * w_g)[:, None] * (2.0 * math.pi / 240)
sT, cT, sP, cP = np.sin(TH), np.cos(TH), np.sin(PH), np.cos(PH)
def F_nz_fn(px, py, pz):
    return np.stack([
        pz * px + py**2 + px,
        pz**2 - px + 2 * pz,
        px * py + pz + px + py,
    ], axis=0)
def f_sph(t, p):
    return F_nz_fn(np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t))
# Tangential op (e_ph d_th - (e_th/sin th) d_ph) * sin th vs. dr * F_nz:
h_d = 1e-3
dF_th = (
    -f_sph(TH + 2 * h_d, PH) + 8 * f_sph(TH + h_d, PH)
    - 8 * f_sph(TH - h_d, PH) + f_sph(TH - 2 * h_d, PH)
) / (12 * h_d)
dF_ph = (
    -f_sph(TH, PH + 2 * h_d) + 8 * f_sph(TH, PH + h_d)
    - 8 * f_sph(TH, PH - h_d) + f_sph(TH, PH - 2 * h_d)
) / (12 * h_d)
eth = np.stack([cT * cP, cT * sP, -sT], axis=0)
eph = np.stack([-sP, cP, np.zeros_like(TH)], axis=0)
def mul_0_and_biv(A, B):  # returns [scalar, e12, e23, e31]
    return np.array([
        np.sum(A * B, axis=0),
        A[0] * B[1] - A[1] * B[0],
        A[1] * B[2] - A[2] * B[1],
        A[2] * B[0] - A[0] * B[2],
    ])
integrand = mul_0_and_biv(eph, dF_th) * sT - mul_0_and_biv(eth, dF_ph)
surf_tot = np.sum(integrand * W_th[None, :, :], axis=(1, 2))
F_eq = F_nz_fn(x, y, np.zeros_like(x))
dr_eq = np.stack([dx, dy, np.zeros_like(x)], axis=0)
bnd_tot = np.sum(mul_0_and_biv(dr_eq, F_eq), axis=1)
assert np.max(np.abs(surf_tot - bnd_tot)) < 1e-11
assert abs(bnd_tot[1] + math.pi) < 1e-12
assert abs(bnd_tot[2] - math.pi) < 1e-12
assert abs(bnd_tot[3] - math.pi) < 1e-12

# 3. 2D monogenic function and asymmetric Cauchy stress divergence check
def f_holo(px, py):
    return np.array([px**3 - 3 * px * py**2, -(3 * px**2 * py - py**3)])
px, py, h = 1.37, -0.84, 1e-3
df_dx = (
    -f_holo(px + 2 * h, py) + 8 * f_holo(px + h, py)
    - 8 * f_holo(px - h, py) + f_holo(px - 2 * h, py)
) / (12 * h)
df_dy = (
    -f_holo(px, py + 2 * h) + 8 * f_holo(px, py + h)
    - 8 * f_holo(px, py - h) + f_holo(px, py - 2 * h)
) / (12 * h)
div_fd = float(df_dx[0] + df_dy[1])
curl_fd = float(df_dx[1] - df_dy[0])
xe, ye = 0.4 + 0.7 * np.cos(th), -0.3 + 0.5 * np.sin(th)
dxe, dye = -0.7 * np.sin(th) * dt, 0.5 * np.cos(th) * dt
fex, fey = f_holo(xe, ye)
cauchy_int = math.hypot(
    float(np.sum(fex * dxe + fey * dye)),
    float(np.sum(fey * dxe - fex * dye)),
)
assert abs(div_fd) < 1e-11 and abs(curl_fd) < 1e-11 and cauchy_int < 1e-13
# Asymmetric T(px,py): div_under = sum_j d_j T[:,j], div_bar = sum_j d_j T[j,:]
def T_op(q):
    return np.array([[0.0, 2 * q[1], 0.0], [q[0], 0.0, 0.0], [0.0, 0.0, 0.0]])
q0 = np.array([1.2, -0.7, 0.3])
eye3 = np.eye(3)
div_under = sum(
    (T_op(q0 + h * eye3[j]) - T_op(q0 - h * eye3[j]))[:, j] / (2 * h)
    for j in range(3)
)
div_bar = sum(
    (T_op(q0 + h * eye3[j]) - T_op(q0 - h * eye3[j]))[j, :] / (2 * h)
    for j in range(3)
)
assert np.allclose(div_under - div_bar, np.array([2.0, 1.0, 0.0]))
d_g2 = abs(int_g2 - bnd_g2)
print(
    f"Disk err={d_g2:.2e} | Hemi={np.round(bnd_tot, 4)}"
    f" | Cauchy={cauchy_int:.2e}"
)
