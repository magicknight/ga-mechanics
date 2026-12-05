import Mathlib.LinearAlgebra.CliffordAlgebra.Basic
import Mathlib.LinearAlgebra.CliffordAlgebra.Conjugation
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

section AbstractGeometricAlgebra
variable {R : Type*} [CommRing R] {M : Type*} [AddCommGroup M] [Module R M]
variable (Q : QuadraticForm R M)

theorem ga_reflection_sq (n : M) (hn : Q n = 1) :
    (-CliffordAlgebra.ι Q n) * (-CliffordAlgebra.ι Q n) = 1 := by
  rw [neg_mul_neg, CliffordAlgebra.ι_sq_scalar, hn, map_one]

theorem ga_reflection_involution (n : M) (hn : Q n = 1) (x : CliffordAlgebra Q) :
    (-CliffordAlgebra.ι Q n) * ((-CliffordAlgebra.ι Q n) * x * (CliffordAlgebra.ι Q n)) * (CliffordAlgebra.ι Q n) = x := by
  have hsq : CliffordAlgebra.ι Q n * CliffordAlgebra.ι Q n = 1 := by
    rw [CliffordAlgebra.ι_sq_scalar, hn, map_one]
  calc (-CliffordAlgebra.ι Q n) * ((-CliffordAlgebra.ι Q n) * x * (CliffordAlgebra.ι Q n)) * (CliffordAlgebra.ι Q n)
      = ((CliffordAlgebra.ι Q n * CliffordAlgebra.ι Q n) * x) * (CliffordAlgebra.ι Q n * CliffordAlgebra.ι Q n) := by
          simp only [neg_mul, mul_neg, neg_neg, mul_assoc]
    _ = (1 * x) * 1 := by rw [hsq]
    _ = x := by simp

theorem ga_universal_reflection_involution (n : M) (hn : Q n = 1) (x : CliffordAlgebra Q) :
    let refl := fun a : CliffordAlgebra Q => CliffordAlgebra.ι Q n * CliffordAlgebra.involute a * CliffordAlgebra.ι Q n
    refl (refl x) = x := by
  dsimp only
  have hsq : CliffordAlgebra.ι Q n * CliffordAlgebra.ι Q n = 1 := by
    rw [CliffordAlgebra.ι_sq_scalar, hn, map_one]
  simp only [map_mul, CliffordAlgebra.involute_ι, CliffordAlgebra.involute_involute]
  calc (CliffordAlgebra.ι Q n * ((-CliffordAlgebra.ι Q n) * x * (-CliffordAlgebra.ι Q n))) * CliffordAlgebra.ι Q n
      = ((CliffordAlgebra.ι Q n * CliffordAlgebra.ι Q n) * x) * (CliffordAlgebra.ι Q n * CliffordAlgebra.ι Q n) := by
          simp only [neg_mul, mul_neg, neg_neg, mul_assoc]
    _ = (1 * x) * 1 := by rw [hsq]
    _ = x := by simp only [one_mul, mul_one]

theorem ga_double_reflection_rotor_norm (m n : M) (hm : Q m = 1) (hn : Q n = 1) :
    (CliffordAlgebra.ι Q n * CliffordAlgebra.ι Q m) *
      CliffordAlgebra.reverse (CliffordAlgebra.ι Q n * CliffordAlgebra.ι Q m) = 1 := by
  rw [CliffordAlgebra.reverse.map_mul, CliffordAlgebra.reverse_ι, CliffordAlgebra.reverse_ι]
  have hmm : CliffordAlgebra.ι Q m * CliffordAlgebra.ι Q m = 1 := by
    rw [CliffordAlgebra.ι_sq_scalar, hm, map_one]
  have hnn : CliffordAlgebra.ι Q n * CliffordAlgebra.ι Q n = 1 := by
    rw [CliffordAlgebra.ι_sq_scalar, hn, map_one]
  calc (CliffordAlgebra.ι Q n * CliffordAlgebra.ι Q m) * (CliffordAlgebra.ι Q m * CliffordAlgebra.ι Q n)
      = CliffordAlgebra.ι Q n * (CliffordAlgebra.ι Q m * CliffordAlgebra.ι Q m) * CliffordAlgebra.ι Q n := by
          simp only [mul_assoc]
    _ = CliffordAlgebra.ι Q n * 1 * CliffordAlgebra.ι Q n := by rw [hmm]
    _ = CliffordAlgebra.ι Q n * CliffordAlgebra.ι Q n := by simp
    _ = 1 := hnn

theorem ga_bivector_anticomm_sq (u v : M) (hu : Q u = 1) (hv : Q v = 1)
    (huv : QuadraticMap.polar Q u v = 0) :
    (CliffordAlgebra.ι Q u * CliffordAlgebra.ι Q v) * (CliffordAlgebra.ι Q u * CliffordAlgebra.ι Q v) = -1 := by
  have huu : CliffordAlgebra.ι Q u * CliffordAlgebra.ι Q u = 1 := by
    rw [CliffordAlgebra.ι_sq_scalar, hu, map_one]
  have hvv : CliffordAlgebra.ι Q v * CliffordAlgebra.ι Q v = 1 := by
    rw [CliffordAlgebra.ι_sq_scalar, hv, map_one]
  have hvu : CliffordAlgebra.ι Q v * CliffordAlgebra.ι Q u = - (CliffordAlgebra.ι Q u * CliffordAlgebra.ι Q v) := by
    rw [CliffordAlgebra.ι_mul_ι_comm, QuadraticMap.polar_comm, huv, map_zero, zero_sub]
  calc (CliffordAlgebra.ι Q u * CliffordAlgebra.ι Q v) * (CliffordAlgebra.ι Q u * CliffordAlgebra.ι Q v)
      = CliffordAlgebra.ι Q u * (CliffordAlgebra.ι Q v * CliffordAlgebra.ι Q u) * CliffordAlgebra.ι Q v := by
          simp only [mul_assoc]
    _ = CliffordAlgebra.ι Q u * (-(CliffordAlgebra.ι Q u * CliffordAlgebra.ι Q v)) * CliffordAlgebra.ι Q v := by
          rw [hvu]
    _ = -((CliffordAlgebra.ι Q u * CliffordAlgebra.ι Q u) * (CliffordAlgebra.ι Q v * CliffordAlgebra.ι Q v)) := by
          simp only [mul_neg, neg_mul, mul_assoc]
    _ = -(1 * 1) := by rw [huu, hvv]
    _ = -1 := by norm_num

theorem ga_pga_dual_point_translation
    (e0 e1 e2 e3 : M)
    (he0 : Q e0 = 0) (he1 : Q e1 = 1) (he2 : Q e2 = 1) (he3 : Q e3 = 1)
    (h01 : QuadraticMap.polar Q e0 e1 = 0)
    (h02 : QuadraticMap.polar Q e0 e2 = 0)
    (h03 : QuadraticMap.polar Q e0 e3 = 0)
    (h12 : QuadraticMap.polar Q e1 e2 = 0)
    (h23 : QuadraticMap.polar Q e2 e3 = 0)
    (h31 : QuadraticMap.polar Q e3 e1 = 0)
    (half x1 x2 x3 t1 t2 t3 : R) (hhalf : half + half = 1) :
    let e_0 := CliffordAlgebra.ι Q e0
    let e_1 := CliffordAlgebra.ι Q e1
    let e_2 := CliffordAlgebra.ι Q e2
    let e_3 := CliffordAlgebra.ι Q e3
    let I3 := e_1 * e_2 * e_3
    let x : M := x1 • e1 + x2 • e2 + x3 • e3
    let t : M := t1 • e1 + t2 • e2 + t3 • e3
    let T : CliffordAlgebra Q := 1 - half • (e_0 * CliffordAlgebra.ι Q t)
    let P := fun (p : M) => I3 * (1 + e_0 * CliffordAlgebra.ι Q p)
    (T * CliffordAlgebra.reverse T = 1) ∧ (T * P x * CliffordAlgebra.reverse T = P (x + t)) := by
  dsimp only
  have he0sq : CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q e0 = 0 := by
    rw [CliffordAlgebra.ι_sq_scalar, he0, map_zero]
  have he1sq : CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e1 = 1 := by
    rw [CliffordAlgebra.ι_sq_scalar, he1, map_one]
  have he2sq : CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e2 = 1 := by
    rw [CliffordAlgebra.ι_sq_scalar, he2, map_one]
  have he3sq : CliffordAlgebra.ι Q e3 * CliffordAlgebra.ι Q e3 = 1 := by
    rw [CliffordAlgebra.ι_sq_scalar, he3, map_one]
  have hc01 : CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e0 = -(CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q e1) := by
    rw [CliffordAlgebra.ι_mul_ι_comm, QuadraticMap.polar_comm, h01, map_zero, zero_sub]
  have hc02 : CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e0 = -(CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q e2) := by
    rw [CliffordAlgebra.ι_mul_ι_comm, QuadraticMap.polar_comm, h02, map_zero, zero_sub]
  have hc03 : CliffordAlgebra.ι Q e3 * CliffordAlgebra.ι Q e0 = -(CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q e3) := by
    rw [CliffordAlgebra.ι_mul_ι_comm, QuadraticMap.polar_comm, h03, map_zero, zero_sub]
  have hc21 : CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e1 = -(CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2) := by
    rw [CliffordAlgebra.ι_mul_ι_comm, QuadraticMap.polar_comm, h12, map_zero, zero_sub]
  have hc32 : CliffordAlgebra.ι Q e3 * CliffordAlgebra.ι Q e2 = -(CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) := by
    rw [CliffordAlgebra.ι_mul_ι_comm, QuadraticMap.polar_comm, h23, map_zero, zero_sub]
  have hc13 : CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e3 = -(CliffordAlgebra.ι Q e3 * CliffordAlgebra.ι Q e1) := by
    rw [CliffordAlgebra.ι_mul_ι_comm, QuadraticMap.polar_comm, h31, map_zero, zero_sub]
  have hc31 : CliffordAlgebra.ι Q e3 * CliffordAlgebra.ι Q e1 = -(CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e3) := by
    rw [hc13, neg_neg]
  have hI3_e0 : (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) * CliffordAlgebra.ι Q e0 =
      -(CliffordAlgebra.ι Q e0 * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3)) := by
    calc (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) * CliffordAlgebra.ι Q e0
        = CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * (CliffordAlgebra.ι Q e3 * CliffordAlgebra.ι Q e0) := by simp only [mul_assoc]
      _ = -(CliffordAlgebra.ι Q e1 * (CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e0) * CliffordAlgebra.ι Q e3) := by
            rw [hc03]; simp only [mul_neg, mul_assoc]
      _ = (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e0) * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3 := by
            rw [hc02]; simp only [mul_neg, neg_mul, neg_neg, mul_assoc]
      _ = -(CliffordAlgebra.ι Q e0 * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3)) := by
            rw [hc01]; simp only [neg_mul, mul_assoc]
  have hI3_e1 : CliffordAlgebra.ι Q e1 * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) =
      (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) * CliffordAlgebra.ι Q e1 := by
    have lhs_e : CliffordAlgebra.ι Q e1 * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) =
        CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3 := by
      calc CliffordAlgebra.ι Q e1 * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3)
          = (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e1) * (CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) := by simp only [mul_assoc]
        _ = CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3 := by rw [he1sq, one_mul]
    have rhs_e : (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) * CliffordAlgebra.ι Q e1 =
        CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3 := by
      calc (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) * CliffordAlgebra.ι Q e1
          = CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * (CliffordAlgebra.ι Q e3 * CliffordAlgebra.ι Q e1) := by simp only [mul_assoc]
        _ = -(CliffordAlgebra.ι Q e1 * (CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e1) * CliffordAlgebra.ι Q e3) := by
              rw [hc31]; simp only [mul_neg, mul_assoc]
        _ = (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e1) * (CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) := by
              rw [hc21]; simp only [mul_neg, neg_mul, neg_neg, mul_assoc]
        _ = CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3 := by rw [he1sq, one_mul]
    rw [lhs_e, rhs_e]
  have hI3_e2 : CliffordAlgebra.ι Q e2 * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) =
      (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) * CliffordAlgebra.ι Q e2 := by
    have lhs_e : CliffordAlgebra.ι Q e2 * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) =
        -(CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e3) := by
      calc CliffordAlgebra.ι Q e2 * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3)
          = (CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e1) * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3 := by simp only [mul_assoc]
        _ = -(CliffordAlgebra.ι Q e1 * (CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e2) * CliffordAlgebra.ι Q e3) := by
              rw [hc21]; simp only [neg_mul, mul_assoc]
        _ = -(CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e3) := by rw [he2sq, mul_one]
    have rhs_e : (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) * CliffordAlgebra.ι Q e2 =
        -(CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e3) := by
      calc (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) * CliffordAlgebra.ι Q e2
          = CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * (CliffordAlgebra.ι Q e3 * CliffordAlgebra.ι Q e2) := by simp only [mul_assoc]
        _ = -(CliffordAlgebra.ι Q e1 * (CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e2) * CliffordAlgebra.ι Q e3) := by
              rw [hc32]; simp only [mul_neg, mul_assoc]
        _ = -(CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e3) := by rw [he2sq, mul_one]
    rw [lhs_e, rhs_e]
  have hI3_e3 : CliffordAlgebra.ι Q e3 * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) =
      (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) * CliffordAlgebra.ι Q e3 := by
    have lhs_e : CliffordAlgebra.ι Q e3 * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) =
        CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 := by
      calc CliffordAlgebra.ι Q e3 * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3)
          = (CliffordAlgebra.ι Q e3 * CliffordAlgebra.ι Q e1) * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3 := by simp only [mul_assoc]
        _ = -(CliffordAlgebra.ι Q e1 * (CliffordAlgebra.ι Q e3 * CliffordAlgebra.ι Q e2) * CliffordAlgebra.ι Q e3) := by
              rw [hc31]; simp only [neg_mul, mul_assoc]
        _ = CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * (CliffordAlgebra.ι Q e3 * CliffordAlgebra.ι Q e3) := by
              rw [hc32]; simp only [mul_neg, neg_mul, neg_neg, mul_assoc]
        _ = CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 := by rw [he3sq, mul_one]
    have rhs_e : (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) * CliffordAlgebra.ι Q e3 =
        CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 := by
      calc (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) * CliffordAlgebra.ι Q e3
          = CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * (CliffordAlgebra.ι Q e3 * CliffordAlgebra.ι Q e3) := by simp only [mul_assoc]
        _ = CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 := by rw [he3sq, mul_one]
    rw [lhs_e, rhs_e]
  have h_span_e0 : ∀ (a1 a2 a3 : R),
      CliffordAlgebra.ι Q (a1 • e1 + a2 • e2 + a3 • e3) * CliffordAlgebra.ι Q e0 =
      -(CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q (a1 • e1 + a2 • e2 + a3 • e3)) := by
    intro a1 a2 a3
    simp only [map_add, map_smul, add_mul, mul_add, smul_mul_assoc, mul_smul_comm]
    rw [hc01, hc02, hc03]
    simp only [smul_neg, neg_add_rev, add_comm, add_assoc]
  have h_span_I3 : ∀ (a1 a2 a3 : R),
      CliffordAlgebra.ι Q (a1 • e1 + a2 • e2 + a3 • e3) * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) =
      (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) * CliffordAlgebra.ι Q (a1 • e1 + a2 • e2 + a3 • e3) := by
    intro a1 a2 a3
    simp only [map_add, map_smul, add_mul, mul_add, smul_mul_assoc, mul_smul_comm]
    rw [hI3_e1, hI3_e2, hI3_e3]
  have h_e0v_sq_zero : ∀ (a1 a2 a3 b1 b2 b3 : R),
      (CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q (a1 • e1 + a2 • e2 + a3 • e3)) *
      (CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q (b1 • e1 + b2 • e2 + b3 • e3)) = 0 := by
    intro a1 a2 a3 b1 b2 b3
    calc (CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q (a1 • e1 + a2 • e2 + a3 • e3)) *
         (CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q (b1 • e1 + b2 • e2 + b3 • e3))
        = CliffordAlgebra.ι Q e0 * (CliffordAlgebra.ι Q (a1 • e1 + a2 • e2 + a3 • e3) * CliffordAlgebra.ι Q e0) *
          CliffordAlgebra.ι Q (b1 • e1 + b2 • e2 + b3 • e3) := by simp only [mul_assoc]
      _ = -( (CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q e0) *
             (CliffordAlgebra.ι Q (a1 • e1 + a2 • e2 + a3 • e3) * CliffordAlgebra.ι Q (b1 • e1 + b2 • e2 + b3 • e3)) ) := by
            rw [h_span_e0]; simp only [mul_neg, neg_mul, mul_assoc]
      _ = 0 := by rw [he0sq, zero_mul, neg_zero]
  have h_comm_I3 : (CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q (t1 • e1 + t2 • e2 + t3 • e3)) *
      (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) =
      -((CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) *
        (CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q (t1 • e1 + t2 • e2 + t3 • e3))) := by
    calc (CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q (t1 • e1 + t2 • e2 + t3 • e3)) *
         (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3)
        = CliffordAlgebra.ι Q e0 * (CliffordAlgebra.ι Q (t1 • e1 + t2 • e2 + t3 • e3) *
          (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3)) := by simp only [mul_assoc]
      _ = (CliffordAlgebra.ι Q e0 * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3)) *
          CliffordAlgebra.ι Q (t1 • e1 + t2 • e2 + t3 • e3) := by rw [h_span_I3]; simp only [mul_assoc]
      _ = -((CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) *
            (CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q (t1 • e1 + t2 • e2 + t3 • e3))) := by
            have h0I : CliffordAlgebra.ι Q e0 * (CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) =
                -((CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3) * CliffordAlgebra.ι Q e0) := by
              rw [hI3_e0, neg_neg]
            rw [h0I]; simp only [neg_mul, mul_assoc]
  set e0t := CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q (t1 • e1 + t2 • e2 + t3 • e3)
  set e0x := CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q (x1 • e1 + x2 • e2 + x3 • e3)
  set I3 := CliffordAlgebra.ι Q e1 * CliffordAlgebra.ι Q e2 * CliffordAlgebra.ι Q e3
  have htt : e0t * e0t = 0 := h_e0v_sq_zero t1 t2 t3 t1 t2 t3
  have htx : e0t * e0x = 0 := h_e0v_sq_zero t1 t2 t3 x1 x2 x3
  have hxt : e0x * e0t = 0 := h_e0v_sq_zero x1 x2 x3 t1 t2 t3
  have hTrev : CliffordAlgebra.reverse (1 - half • e0t) = 1 + half • e0t := by
    have h_rev_e0t : CliffordAlgebra.reverse e0t = -e0t := by
      dsimp only [e0t]
      rw [CliffordAlgebra.reverse.map_mul, CliffordAlgebra.reverse_ι, CliffordAlgebra.reverse_ι, h_span_e0]
    rw [map_sub, CliffordAlgebra.reverse.map_one, map_smul, h_rev_e0t, smul_neg, sub_neg_eq_add]
  rw [hTrev]
  constructor
  · calc (1 - half • e0t) * (1 + half • e0t)
        = (1 + half • e0t) - (half • e0t + (half * half) • (e0t * e0t)) := by
            rw [sub_mul, one_mul, mul_add, mul_one, smul_mul_assoc, mul_smul_comm, smul_smul]
      _ = (1 + half • e0t) - half • e0t := by rw [htt, smul_zero, add_zero]
      _ = 1 := add_sub_cancel_right 1 (half • e0t)
  · have h_step1 : (1 - half • e0t) * I3 = I3 * (1 + half • e0t) := by
      rw [sub_mul, one_mul, smul_mul_assoc, h_comm_I3, smul_neg, sub_neg_eq_add, mul_add, mul_one, mul_smul_comm]
    have h_step2_pre : (1 + half • e0t) * (1 + e0x) = 1 + e0x + half • e0t := by
      calc (1 + half • e0t) * (1 + e0x)
          = (1 + e0x) + (half • e0t + half • (e0t * e0x)) := by
              rw [add_mul, one_mul, mul_add, mul_one, smul_mul_assoc]
        _ = 1 + e0x + half • e0t := by rw [htx, smul_zero, add_zero]
    have h_step2 : (1 + half • e0t) * (1 + e0x) * (1 + half • e0t) = 1 + (e0x + e0t) := by
      calc (1 + half • e0t) * (1 + e0x) * (1 + half • e0t)
          = (1 + e0x + half • e0t) * (1 + half • e0t) := by rw [h_step2_pre]
        _ = (1 + e0x + half • e0t) + (half • e0t + (half • (e0x * e0t) + (half * half) • (e0t * e0t))) := by
              rw [mul_add, mul_one, add_mul, add_mul, one_mul, mul_smul_comm, smul_mul_assoc, mul_smul_comm, smul_smul, add_assoc (half • e0t)]
        _ = (1 + e0x + half • e0t) + half • e0t := by rw [hxt, htt, smul_zero, smul_zero, add_zero, add_zero]
        _ = 1 + e0x + (half + half) • e0t := by rw [add_assoc (1 + e0x), ← add_smul]
        _ = 1 + (e0x + e0t) := by rw [hhalf, one_smul, add_assoc]
    calc (1 - half • e0t) * (I3 * (1 + e0x)) * (1 + half • e0t)
        = ((1 - half • e0t) * I3) * (1 + e0x) * (1 + half • e0t) := by simp only [mul_assoc]
      _ = I3 * ((1 + half • e0t) * (1 + e0x) * (1 + half • e0t)) := by
            rw [h_step1]; simp only [mul_assoc]
      _ = I3 * (1 + (e0x + e0t)) := by rw [h_step2]
      _ = I3 * (1 + CliffordAlgebra.ι Q e0 * CliffordAlgebra.ι Q ((x1 • e1 + x2 • e2 + x3 • e3) + (t1 • e1 + t2 • e2 + t3 • e3))) := by
            congr 2
            rw [map_add, mul_add]

end AbstractGeometricAlgebra

section ComponentCertificates

theorem rotor_norm_multiplicative (a0 a1 a2 a3 b0 b1 b2 b3 : Real) :
    ((a0*b0 - a1*b1 - a2*b2 - a3*b3)^2 +
     (a0*b1 + a1*b0 - a2*b3 + a3*b2)^2 +
     (a0*b2 + a2*b0 - a3*b1 + a1*b3)^2 +
     (a0*b3 + a3*b0 - a1*b2 + a2*b1)^2)
    = (a0^2 + a1^2 + a2^2 + a3^2) * (b0^2 + b1^2 + b2^2 + b3^2) := by
  ring

theorem ga_g3_even_sandwich_norm_scaling
    (r0 r1 r2 r3 x1 x2 x3 : Real) :
    let u0 := r0*x1 + r3*x2 - r2*x3
    let u1 := r0*x2 + r1*x3 - r3*x1
    let u2 := r0*x3 + r2*x1 - r1*x2
    let p := -r1*x1 - r2*x2 - r3*x3
    let y1 := u0*r0 - p*r1 - u2*r2 + u1*r3
    let y2 := u1*r0 - p*r2 - u0*r3 + u2*r1
    let y3 := u2*r0 - p*r3 - u1*r1 + u0*r2
    y1^2 + y2^2 + y3^2 = (r0^2 + r1^2 + r2^2 + r3^2)^2 * (x1^2 + x2^2 + x3^2) := by
  dsimp only
  ring

theorem ga_g3_even_sandwich_preserves_norm
    (r0 r1 r2 r3 x1 x2 x3 : Real)
    (hr : r0^2 + r1^2 + r2^2 + r3^2 = 1) :
    let u0 := r0*x1 + r3*x2 - r2*x3
    let u1 := r0*x2 + r1*x3 - r3*x1
    let u2 := r0*x3 + r2*x1 - r1*x2
    let p := -r1*x1 - r2*x2 - r3*x3
    let y1 := u0*r0 - p*r1 - u2*r2 + u1*r3
    let y2 := u1*r0 - p*r2 - u0*r3 + u2*r1
    let y3 := u2*r0 - p*r3 - u1*r1 + u0*r2
    y1^2 + y2^2 + y3^2 = x1^2 + x2^2 + x3^2 := by
  have hid := ga_g3_even_sandwich_norm_scaling r0 r1 r2 r3 x1 x2 x3
  dsimp only at hid ⊢
  rw [hid, hr]
  ring

theorem ga_g3_even_sandwich_trivector_zero
    (r0 r1 r2 r3 x1 x2 x3 : Real) :
    let u0 := r0*x1 + r3*x2 - r2*x3
    let u1 := r0*x2 + r1*x3 - r3*x1
    let u2 := r0*x3 + r2*x1 - r1*x2
    let p := -r1*x1 - r2*x2 - r3*x3
    (-p)*r0 - u0*r1 - u1*r2 - u2*r3 = 0 := by
  dsimp only
  ring

theorem ga_g3_even_sandwich_rot90_e1_to_e2
    (c : Real) (hc : 2 * c^2 = 1) :
    let r0 := c
    let r1 := (0 : Real)
    let r2 := (0 : Real)
    let r3 := -c
    let u0 := r0*1 + r3*0 - r2*0
    let u1 := r0*0 + r1*0 - r3*1
    let u2 := r0*0 + r2*1 - r1*0
    let p := -r1*1 - r2*0 - r3*0
    let y1 := u0*r0 - p*r1 - u2*r2 + u1*r3
    let y2 := u1*r0 - p*r2 - u0*r3 + u2*r1
    let y3 := u2*r0 - p*r3 - u1*r1 + u0*r2
    y1 = 0 ∧ y2 = 1 ∧ y3 = 0 := by
  dsimp only
  refine ⟨by ring, ?_, by ring⟩
  trans (2 * c^2)
  · ring
  · exact hc

theorem ga_hyperbolic_boost_half_angle_invariance (eta t x : Real) :
    let c := Real.cosh (eta / 2)
    let s := Real.sinh (eta / 2)
    let t' := (c^2 + s^2) * t + (2 * c * s) * x
    let x' := (2 * c * s) * t + (c^2 + s^2) * x
    t'^2 - x'^2 = t^2 - x^2 := by
  dsimp only
  have h : Real.cosh (eta / 2) ^ 2 - Real.sinh (eta / 2) ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq (eta / 2)
  have halg :
      ((Real.cosh (eta / 2) ^ 2 + Real.sinh (eta / 2) ^ 2) * t + 2 * Real.cosh (eta / 2) * Real.sinh (eta / 2) * x) ^ 2 -
      (2 * Real.cosh (eta / 2) * Real.sinh (eta / 2) * t + (Real.cosh (eta / 2) ^ 2 + Real.sinh (eta / 2) ^ 2) * x) ^ 2 =
      (Real.cosh (eta / 2) ^ 2 - Real.sinh (eta / 2) ^ 2) ^ 2 * (t ^ 2 - x ^ 2) := by
    ring
  rw [halg, h]
  ring

end ComponentCertificates
