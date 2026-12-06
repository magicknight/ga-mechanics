# Geometric Algebra for Classical and Relativistic Mechanics

**A Coordinate-Free, Machine-Verified Reconstruction from $\mathcal{G}_3$ to Spacetime and Projective Geometry**  
**By Zhihua Liang**

[![CI](https://github.com/magicknight/ga-mechanics/actions/workflows/ci.yml/badge.svg)](https://github.com/magicknight/ga-mechanics/actions/workflows/ci.yml)
[![Interactive Demos](https://img.shields.io/badge/Interactive%20Demos-14%20Live%20Labs-E0A93E)](https://magicknight.github.io/ga-mechanics/#demos)
[![SageMath & SymPy](https://img.shields.io/badge/Verification-11%2F11%20PASS-62C4D0)](verification/verification_report.json)
[![Lean 4](https://img.shields.io/badge/Lean%204-Mathlib%20CliffordAlgebra-4A86E8)](verification/lean4/GeometricRotorNorm.lean)

<p align="center">
  <a href="https://magicknight.github.io/ga-mechanics/">
    <img src="docs/assets/cover_front.jpg" alt="Geometric Algebra for Classical and Relativistic Mechanics by Zhihua Liang" width="280">
  </a>
</p>

> **Live Companion Site & Free Sample:**  
> - **Interactive Companion Website (14 WebGL/Canvas Simulations):** [https://magicknight.github.io/ga-mechanics/](https://magicknight.github.io/ga-mechanics/)  
> - **Free Sample Preview PDF (Preface & Chapters 1–2, Full Color):** [`docs/sample/GA_Mechanics_Sample_Color_7x10.pdf`](docs/sample/GA_Mechanics_Sample_Color_7x10.pdf) *(downloadable directly from the [live site](https://magicknight.github.io/ga-mechanics/sample/GA_Mechanics_Sample_Color_7x10.pdf))*

---

## Why This Book?

Why must physics students learn one algebra for 3D vectors ($\times$), a second for rigid-body orientations (matrices / quaternions), a third for Lorentz boosts ($4\times 4$ tensors), and a fourth for quantum spinors? Based on Clifford's unified geometric product

$$ab = a \cdot b + a \wedge b,$$

this monograph reconstructs classical and relativistic mechanics from first principles without coordinate crutches ("Coordinate Virus"), while pairing every chapter with runnable computational experiments and machine-checked symbolic/formal verification:

- **4 Parts, 12 Units, 76 Solved Exercises** (22 full step-by-step derivations + 54 guided hints/answers) & a 139-entry Subject Index
- **14 Interactive WebGL / HTML5 Canvas Simulations** directly runnable in browser (`docs/demos/` via GitHub Pages)
- **8 Pure-NumPy Computation Labs** with zero external Clifford libraries (`labs/*.py` and `labs/notebooks/*.ipynb`)
- **11 End-to-End Symbolic & Numerical Verification Suites** in SageMath 10.10 / SymPy / SciPy (`verification/verify_ga_mechanics.py`, 11/11 PASS)
- **Lean 4 + Mathlib Formal Proof Certificates** over abstract `CliffordAlgebra Q` (`verification/lean4/GeometricRotorNorm.lean`)
- **100% Deterministic Imagery:** All cover and part-opener plates are procedurally ray-traced in Blender 5.2 LTS Cycles, and all 13 quantitative figures are generated deterministically via Matplotlib/SciPy (0% AI-generated images).

---

## Book Editions

| Edition | Format & Specs | Status / Link |
| :--- | :--- | :--- |
| **Free Sample Excerpt** | Full-Color PDF (`7" × 10"`, **42 pp**, `582 KB`, Preface + Ch. 1–2 + *About the Author*) | [Read / Download Free Sample](https://magicknight.github.io/ga-mechanics/sample/GA_Mechanics_Sample_Color_7x10.pdf) |
| **Amazon KDP B&W Paperback** | `7" × 10"`, 244 pp, high-contrast monochrome figures & plates | `[Coming Soon — Amazon KDP]` |
| **Amazon KDP Premium Color Hardcover** | `7" × 10"`, 244 pp, full-color double-sided interior | `[Coming Soon — Amazon KDP]` |
| **Leanpub Full-Color Digital PDF** | `7" × 10"`, 233 pp, high-res DRM-free PDF (works great on iPad, reMarkable, Kindle Scribe) | `[Coming Soon — Leanpub]` |
| **Kindle Print Replica eBook** | `7" × 10"`, 235 pp, full-color fixed-layout `.kpf` for Fire tablets & Kindle Apps *(note: KDP Store Print Replica does not download to E-Ink Kindles)* | `[Coming Soon — Amazon Kindle]` |

---

## Repository Structure

```text
ga-mechanics/
├── labs/
│   ├── ch02_g3_multivector_engine.py       # 8-basis G_3 engine & H ≅ G_3^+ isomorphism
│   ├── ch03_particle_kinematics.py         # Darboux frames, Thales extremum, damped phasors
│   ├── ch04_spin3_rotors_rigid_body.py     # Spin(3) double cover & Dzhanibekov Lie-group integrator
│   ├── ch05_kepler_hodograph_ks.py         # Eccentricity vector, hodograph & 4D KS regularization
│   ├── ch06_analytical_symplectic.py       # Symplectic Verlet & 2-form phase-space area flow
│   ├── ch07_spacetime_algebra.py           # Cl(1,3) hyperbolic boosts & EM Faraday bivector
│   ├── ch08_geometric_calculus.py          # Fundamental theorem on disk/hemisphere & Cauchy stress
│   ├── ch09_pga_motors.py                  # Full 16D Cl(3,0,1) PGA join, J_R, & screw motors
│   ├── run_all_labs.py                     # Automated test runner for all 8 labs
│   ├── requirements.txt                    # Only requires numpy>=1.24
│   └── notebooks/                          # Executed Jupyter (.ipynb) notebooks for Ch. 2–9
├── verification/
│   ├── verify_ga_mechanics.py              # 11 symbolic & numerical verification suites
│   ├── verification_report.json            # Machine-generated 11/11 PASS audit report
│   └── lean4/
│       ├── lean-toolchain                  # leanprover/lean4:v4.36.0
│       ├── lakefile.toml                   # Mathlib v4.36.0 standalone Lake package
│       └── GeometricRotorNorm.lean         # Formal CliffordAlgebra & Lorentz certificates
└── docs/                                   # GitHub Pages companion portal & interactive demos
    ├── index.html                          # Showcase portal
    ├── viewer.html                         # Unified interactive demo shell
    ├── demos/                              # 14 standalone HTML/WebGL/Canvas simulations
    ├── assets/                             # Cover thumbnail & 4 pure-Blender Cycles plates
    └── sample/                             # Free full-color Preface + Chapters 1–2 PDF
```

---

## Quickstart

### 1. Run All 8 Pure-NumPy Labs (Zero Clifford Dependencies)

```bash
git clone https://github.com/magicknight/ga-mechanics.git
cd ga-mechanics
pip install -r labs/requirements.txt
python labs/run_all_labs.py
```

### 2. Verify Lean 4 Formal Certificates

```bash
cd verification/lean4
lake exe cache get
lake build
```

### 3. Run the 11-Suite Symbolic Verification (Requires SageMath 10.10+, SymPy, SciPy, NumPy)

```bash
sage -python verification/verify_ga_mechanics.py
```

---

## Complete Syllabus (4 Parts, 12 Units)

- **Preface:** Toward a Unified Vision of Physics and Geometry
- **Part I — Algebraic Foundations and Particle Mechanics**
  - **Chapter 1:** The Mathematical Crisis of Classical Mechanics and the Evolution of Spatial Algebra
  - **Chapter 2:** Core Axioms of Geometric Algebra and Physical Pictures of Multivectors
  - **Chapter 3:** Particle Dynamics and Coordinate-Free Geometric Solutions in Kinematics
- **Part II — Rotors, Central Forces, and Analytical Mechanics**
  - **Chapter 4:** Rotor Theory and Rigid-Body Rotational Dynamics
  - **Chapter 5:** Central Force Fields, Inverse-Square Orbits, and Velocity Hodographs
  - **Chapter 6:** Reconstructing Analytical Mechanics with Geometric Algebra: Variational Principles, Symmetry and Conservation, and Symplectic Phase Space
- **Part III — Spacetime, Geometric Calculus, and Modern Frontiers**
  - **Chapter 7:** Spacetime Algebra and a Unified Formulation of Relativistic Mechanics
  - **Chapter 8:** Foundations of Geometric Calculus and the Fundamental Theorem of Directed Integration
  - **Chapter 9:** Projective Geometric Algebra and Modern Frontiers in Physics
- **Part IV — Conceptual Panorama, Glossary, and Verification**
  - **Chapter 10:** Classical Mechanics and Geometric Algebra: Concept Panorama, Technical Glossary, and Reading Guide
  - **Appendix (Chapter 11):** Machine-Verified Symbolic Reports and Selected Exercise Solutions (76 Exercises)

---

## About the Author

**Zhihua Liang, Ph.D.** is a physicist and scientific AI researcher working at the intersection of theoretical physics, scientific computing, geometric deep learning, and formal machine verification. He earned his B.Sc. in Applied Physics from Tsinghua University and his Ph.D. in Physics from Southern Methodist University, where he conducted research with CERN's ATLAS collaboration on Higgs boson searches and co-developed **MEKS** (*Computer Physics Communications*), an NLO QCD jet cross-section code cited in major global parton-distribution benchmarks (CT10, CT14, NNPDF3.0, and PDF4LHC).

Over two decades across the United States and Europe, Dr. Liang has held research appointments at the University of Houston (X-ray phase-contrast and spectral CT), the University of Antwerp's imec-VisionLab (industrial 3D X-ray/CT imaging and AI, where he also served as Partner and Lead AI Engineer of the university spin-off DeltaRay BV and mentored two completed Ph.D. projects), and Italy's National Institute for Nuclear Physics (INFN, Cagliari) on CERN's LHCb experiment, where he developed a 50,000× faster neural sensor-response surrogate and C++ Boole integration pipeline for LHCb Upgrade II alongside deep-learning classifiers for rare *B*-meson decays. He has co-authored over 160 peer-reviewed journal papers across the ATLAS and LHCb collaborations as well as in computational physics and imaging. Supported by multi-year Google TPU Research Cloud grants (exceeding $2 million in equivalent on-demand compute), his recent research spans 8-billion-parameter geometric Transformers, quantum geometry, gauge gravity, and Lean 4 formal verification.

- **ORCID:** [0000-0001-6027-6883](https://orcid.org/0000-0001-6027-6883)
- **INSPIRE-HEP:** [1070885](https://inspirehep.net/authors/1070885)
- **Google Scholar:** [Zhihua Liang](https://scholar.google.com/citations?user=euNshFkAAAAJ)
- **GitHub:** [github.com/magicknight](https://github.com/magicknight)

---

## Citation

```bibtex
@book{liang2026gamechanics,
  title     = {Geometric Algebra for Classical and Relativistic Mechanics: A Coordinate-Free, Machine-Verified Reconstruction from $\mathcal{G}_3$ to Spacetime and Projective Geometry},
  author    = {Liang, Zhihua},
  year      = {2026},
  note      = {Companion code, interactive simulations, and formal proofs at \url{https://github.com/magicknight/ga-mechanics}}
}
```
