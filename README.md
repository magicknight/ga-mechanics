# Geometric Algebra for Classical and Relativistic Mechanics

**Rotors, Orbits, and Spacetime with Eight NumPy Labs**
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

> **Live Companion Site, Storefronts & Free Sample:**  
> - **Eksmu Press Official Book & Interactive Page:** [https://press.eksmu.com/ga-mechanics/](https://press.eksmu.com/ga-mechanics/) *([中文导读](https://press.eksmu.com/zh/ga-mechanics/) · [GitHub Pages mirror](https://magicknight.github.io/ga-mechanics/))*  
> - **Amazon Paperback (`7" × 10"`):** [https://www.amazon.com/dp/B0HY6XWZ84](https://www.amazon.com/dp/B0HY6XWZ84) · **Amazon Kindle Edition:** [https://www.amazon.com/dp/B0HYHQ5P4M](https://www.amazon.com/dp/B0HYHQ5P4M) · **Leanpub Color PDF:** [https://leanpub.com/ga-mechanics](https://leanpub.com/ga-mechanics)  
> - **Free Sample Preview PDF (Preface & Chapters 1–2, Full Color):** [`docs/sample/GA_Mechanics_Sample_Color_7x10.pdf`](docs/sample/GA_Mechanics_Sample_Color_7x10.pdf) *(online reader & PDF at [press.eksmu.com/ga-mechanics](https://press.eksmu.com/ga-mechanics/))*

---

## An ellipse and a circle

A planet follows an ellipse. Why does the tip of its velocity vector trace a circle? Start with three velocities, predict the center, and test your prediction with NumPy. In Chapter 5 you will derive the circle from angular momentum and use it to plan a spacecraft transfer.

For a first calculation, run `python labs/orbit_preview.py`. Change the eccentricity to zero and run it again. Which of the three numbers stay equal? The eight chapter labs start in Chapter 2.

- **4 parts, 10 chapters and Appendix A.** The 76 exercises include 22 worked solutions and 54 sets of hints and answers.
- **14 Interactive WebGL / HTML5 Canvas Simulations** directly runnable in browser (`docs/demos/` via GitHub Pages)
- **8 Pure-NumPy Computation Labs** with zero external Clifford libraries (`labs/*.py` and `labs/notebooks/*.ipynb`)
- **11 End-to-End Symbolic & Numerical Verification Suites** in SageMath 10.10 / SymPy / SciPy (`verification/verify_ga_mechanics.py`, 11/11 PASS)
- **Lean 4 + Mathlib Formal Proof Certificates** over abstract `CliffordAlgebra Q` (`verification/lean4/GeometricRotorNorm.lean`)
- **Illustrations.** Blender plates and 32 individual plots accompany the opening orbit diagram.

---

## Book Editions

| Edition | Format & Specs | Status / Link |
| :--- | :--- | :--- |
| **Free Sample Excerpt** | Full-Color PDF (`7" × 10"`, Preface + Ch. 1–2 + *About the Author*) | [Read / Download Free Sample](https://magicknight.github.io/ga-mechanics/sample/GA_Mechanics_Sample_Color_7x10.pdf) |
| **Amazon KDP B&W Paperback** | `7" × 10"`, grayscale figures and plates (`ISBN: 9798149243808`, `ASIN: B0HY6XWZ84`) | [Buy Paperback on Amazon](https://www.amazon.com/dp/B0HY6XWZ84) |
| **Kindle Print Replica** | Fixed-layout color edition for compatible tablets and apps (`ASIN: B0HYHQ5P4M`) | [Buy Kindle Edition on Amazon](https://www.amazon.com/dp/B0HYHQ5P4M) |
| **Leanpub Full-Color Digital PDF** | `7" × 10"`, high-res DRM-free PDF (works great on iPad, reMarkable, Kindle Scribe) | [Buy on Leanpub](https://leanpub.com/ga-mechanics) |
| **Amazon KDP Premium Color Hardcover** | `7" × 10"`, full-color double-sided interior | `[Planned for Amazon KDP]` |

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

### 1. Run All 8 Pure-NumPy Labs (Python and NumPy)

```bash
git clone https://github.com/magicknight/ga-mechanics.git
cd ga-mechanics
pip install -r labs/requirements.txt
python labs/orbit_preview.py
python labs/run_all_labs.py
```

### 2. Verify Lean 4 Formal Certificates

```bash
cd verification/lean4
lake exe cache get
lake build
```

### 3. Run the 11 symbolic and numerical suites (Requires SageMath 10.10+, SymPy, SciPy, NumPy)

```bash
sage -python verification/verify_ga_mechanics.py
```

---

## Complete Syllabus (4 Parts: Preface, Chapters 1–10 & Appendix A)

- **Preface:** An ellipse and a circle
- **Part I — Algebraic Foundations and Particle Mechanics**
  - **Chapter 1:** Vectors, Planes, and Rotations
  - **Chapter 2:** Core Axioms of Geometric Algebra and Physical Pictures of Multivectors
  - **Chapter 3:** Particle Dynamics and Coordinate-Free Geometric Solutions in Kinematics
- **Part II — Rotors, Central Forces, and Analytical Mechanics**
  - **Chapter 4:** Rotor Theory and Rigid-Body Rotational Dynamics
  - **Chapter 5:** Central Force Fields, Inverse-Square Orbits, and Velocity Hodographs
  - **Chapter 6:** Analytical Mechanics: Variational Principles, Symmetries, and Symplectic Phase Space
- **Part III — Spacetime, Geometric Calculus, and Modern Frontiers**
  - **Chapter 7:** Spacetime Algebra and a Unified Formulation of Relativistic Mechanics
  - **Chapter 8:** Foundations of Geometric Calculus and the Fundamental Theorem of Directed Integration
  - **Chapter 9:** Projective Geometric Algebra and Modern Frontiers in Physics
- **Part IV — Conceptual Panorama, Glossary, and Verification**
  - **Chapter 10:** Classical Mechanics and Geometric Algebra: Concept Panorama, Technical Glossary, and Reading Guide
  - **Appendix A:** Test Reports, Selected Proofs, Answers and Hints (76 Exercises)

---

## About the Author

**Zhihua Liang, Ph.D.** is a physicist and scientific AI researcher working at the intersection of theoretical physics, computational modeling, geometric deep learning, and formal verification. He received his B.Sc. in Applied Physics from Tsinghua University and his Ph.D. in Physics from Southern Methodist University, where he worked with CERN's ATLAS collaboration on Higgs physics and precision QCD phenomenology.

Over two decades across the United States and Europe, he has held research appointments at the University of Houston, the University of Antwerp's imec-VisionLab—where his work on 3D X-ray imaging and AI also spanned university spin-off R&D—and Italy's National Institute for Nuclear Physics (INFN, Cagliari) on CERN's LHCb experiment. He has co-authored over 160 peer-reviewed papers across high-energy physics collaborations, computational imaging, and scientific machine learning. His recent research centers on geometric deep learning, quantum geometry, gauge gravity, and machine-checked mathematics in Lean 4.

- **ORCID:** [0000-0001-6027-6883](https://orcid.org/0000-0001-6027-6883)
- **INSPIRE-HEP:** [1070885](https://inspirehep.net/authors/1070885)
- **Google Scholar:** [Zhihua Liang](https://scholar.google.com/citations?user=euNshFkAAAAJ)
- **GitHub:** [github.com/magicknight](https://github.com/magicknight)

---

## Citation

```bibtex
@book{liang2026gamechanics,
  title     = {Geometric Algebra for Classical and Relativistic Mechanics: Rotors, Orbits, and Spacetime with Eight NumPy Labs},
  author    = {Liang, Zhihua},
  year      = {2026},
  note      = {Companion code, interactive simulations, and formal proofs at \url{https://github.com/magicknight/ga-mechanics}}
}
```
