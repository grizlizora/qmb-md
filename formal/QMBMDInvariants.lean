/-
  QMB-MD v0.2.0 Formal Invariant Specification (Lean 4 Core — no Mathlib required).
  Optional static proof specification checked when `lean` is installed on PATH.
  Live machine-checked verification runs via SymPy + Z3 SMT-LIB2 (`qmb-md verify-formal`).
-/

namespace QMBMD

structure Vec3 where
  x : Int
  y : Int
  z : Int
  deriving Repr, DecidableEq

def dot (a b : Vec3) : Int := a.x * b.x + a.y * b.y + a.z * b.z
def add (a b : Vec3) : Vec3 := ⟨a.x + b.x, a.y + b.y, a.z + b.z⟩
def neg (a : Vec3) : Vec3 := ⟨-a.x, -a.y, -a.z⟩
def sub (a b : Vec3) : Vec3 := ⟨a.x - b.x, a.y - b.y, a.z - b.z⟩
def scale (c : Int) (a : Vec3) : Vec3 := ⟨c * a.x, c * a.y, c * a.z⟩
def cross (a b : Vec3) : Vec3 :=
  ⟨a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x⟩

/-- Quintic switching polynomial s(u) = 1 - 10u^3 + 15u^4 - 6u^5 and derivatives. -/
def quinticSwitch (u : Int) : Int := 1 - 10 * u^3 + 15 * u^4 - 6 * u^5
def quinticDeriv1 (u : Int) : Int := -30 * u^2 + 60 * u^3 - 30 * u^4
def quinticDeriv2 (u : Int) : Int := -60 * u + 180 * u^2 - 120 * u^3

/-- T1: C^2 boundary conditions and unit bounds at endpoints. -/
theorem quintic_switch_bounds :
    quinticSwitch 0 = 1 ∧ quinticSwitch 1 = 0 ∧
    quinticDeriv1 0 = 0 ∧ quinticDeriv1 1 = 0 ∧
    quinticDeriv2 0 = 0 ∧ quinticDeriv2 1 = 0 := by
  decide

/-- T2: Newton's 3rd law yields identically zero net force for any 3-body system. -/
theorem newton_third_law (f12 f13 f23 : Vec3) :
    let F1 := add f12 f13
    let F2 := add (neg f12) f23
    let F3 := add (neg f13) (neg f23)
    add (add F1 F2) F3 = ⟨0, 0, 0⟩ := by
  intro F1 F2 F3
  cases f12 with
  | mk x12 y12 z12 =>
    cases f13 with
    | mk x13 y13 z13 =>
      cases f23 with
      | mk x23 y23 z23 =>
        simp [F1, F2, F3, add, neg]
        omega

/-- Helper: spatial inversion preserves cross product (axial bivector parity +1). -/
theorem cross_neg_neg (v w : Vec3) : cross (neg v) (neg w) = cross v w := by
  cases v with
  | mk vx vy vz =>
    cases w with
    | mk wx wy wz =>
      simp [cross, neg, Int.neg_mul_neg]

/-- Helper: negating the left vector negates the dot product. -/
theorem dot_neg_left (v b : Vec3) : dot (neg v) b = -dot v b := by
  cases v with
  | mk vx vy vz =>
    cases b with
    | mk bx by_ bz =>
      simp [dot, neg, Int.neg_mul]
      omega

/-- T3: Spatial inversion parity (+1) for core M13 O(3) invariants. -/
theorem m13_inversion_parity (s t : Int) (v w : Vec3) :
    let b := cross v w
    let bInv := cross (neg v) (neg w)
    s = s ∧
    dot (neg v) (neg v) = dot v v ∧
    bInv = b ∧
    dot bInv bInv = dot b b ∧
    (-t) * (-t) = t * t ∧
    dot (neg v) bInv * (-t) = dot v b * t := by
  intro b bInv
  have hb : bInv = b := cross_neg_neg v w
  refine ⟨rfl, ?_, hb, ?_, ?_, ?_⟩
  · cases v with
    | mk vx vy vz =>
      simp [dot, neg, Int.neg_mul_neg]
  · rw [hb]
  · exact Int.neg_mul_neg t t
  · rw [hb, dot_neg_left v b]
    exact Int.neg_mul_neg (dot v b) t

/-- T5: Exact nullspace orthogonality a · (g - (a·g)a) = 0 when a·a = 1. -/
theorem nullspace_orthogonality (a g : Vec3) (hunit : dot a a = 1) :
    let ag := dot a g
    let gPerp := sub g (scale ag a)
    dot a gPerp = 0 := by
  intro ag gPerp
  have hlin : dot a gPerp = dot a g - ag * dot a a := by
    cases a with
    | mk ax ay az =>
      cases g with
      | mk gx gy gz =>
        simp [gPerp, dot, sub, scale, Int.mul_sub, Int.mul_add, Int.add_mul,
              Int.sub_mul, Int.mul_left_comm, Int.mul_comm, Int.mul_assoc]
        omega
  rw [hlin, hunit, Int.mul_one]
  exact Int.sub_self ag

end QMBMD
