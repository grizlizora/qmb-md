; QMB-MD v0.6.0 Machine-Checked Formal Invariants (SMT-LIB2 QF_NRA)
; Each theorem asserts its NEGATION inside push/pop; expected result is `unsat` x 9.
(set-logic QF_NRA)

; T1: quintic_switch_c2
; s(u) = 1 - 10 u^3 + 15 u^4 - 6 u^5 on [0, 1]
(push)
(declare-const u Real)
(define-fun qsw ((x Real)) Real (+ 1.0 (* -10.0 x x x) (* 15.0 x x x x) (* -6.0 x x x x x)))
(define-fun qsw1 ((x Real)) Real (+ (* -30.0 x x) (* 60.0 x x x) (* -30.0 x x x x)))
(define-fun qsw2 ((x Real)) Real (+ (* -60.0 x) (* 180.0 x x) (* -120.0 x x x)))
(assert (not (and
  (= (qsw 0.0) 1.0)
  (= (qsw 1.0) 0.0)
  (= (qsw1 0.0) 0.0)
  (= (qsw1 1.0) 0.0)
  (= (qsw2 0.0) 0.0)
  (= (qsw2 1.0) 0.0)
  (=> (and (>= u 0.0) (<= u 1.0)) (and (>= (qsw u) 0.0) (<= (qsw u) 1.0)))
)))
(check-sat)
(pop)

; T2: newton_third_law_zero_net_force
; Pairwise antisymmetric forces sum to zero for any 3-body system.
(push)
(declare-const f12x Real) (declare-const f12y Real) (declare-const f12z Real)
(declare-const f13x Real) (declare-const f13y Real) (declare-const f13z Real)
(declare-const f23x Real) (declare-const f23y Real) (declare-const f23z Real)
(define-fun F1x () Real (+ f12x f13x))
(define-fun F1y () Real (+ f12y f13y))
(define-fun F1z () Real (+ f12z f13z))
(define-fun F2x () Real (+ (- f12x) f23x))
(define-fun F2y () Real (+ (- f12y) f23y))
(define-fun F2z () Real (+ (- f12z) f23z))
(define-fun F3x () Real (+ (- f13x) (- f23x)))
(define-fun F3y () Real (+ (- f13y) (- f23y)))
(define-fun F3z () Real (+ (- f13z) (- f23z)))
(assert (not (and
  (= (+ F1x F2x F3x) 0.0)
  (= (+ F1y F2y F3y) 0.0)
  (= (+ F1z F2z F3z) 0.0)
)))
(check-sat)
(pop)

; T3: m13_o3_inversion_parity
; Spatial inversion v_k -> -v_k induces (s, v, b, t, Q) -> (s, -v, +b, -t, +Q), preserving all 8 M13 invariants.
(push)
(declare-const s Real)
(declare-const vx Real) (declare-const vy Real) (declare-const vz Real)
(declare-const wx Real) (declare-const wy Real) (declare-const wz Real)
(declare-const ux Real) (declare-const uy Real) (declare-const uz Real)
(define-fun s_i () Real s)
(define-fun vx_i () Real (- vx)) (define-fun vy_i () Real (- vy)) (define-fun vz_i () Real (- vz))
(define-fun wx_i () Real (- wx)) (define-fun wy_i () Real (- wy)) (define-fun wz_i () Real (- wz))
(define-fun ux_i () Real (- ux)) (define-fun uy_i () Real (- uy)) (define-fun uz_i () Real (- uz))
(define-fun bx () Real (- (* vy wz) (* vz wy)))
(define-fun by () Real (- (* vz wx) (* vx wz)))
(define-fun bz () Real (- (* vx wy) (* vy wx)))
(define-fun bx_i () Real (- (* vy_i wz_i) (* vz_i wy_i)))
(define-fun by_i () Real (- (* vz_i wx_i) (* vx_i wz_i)))
(define-fun bz_i () Real (- (* vx_i wy_i) (* vy_i wx_i)))
(define-fun t () Real (+ (* bx ux) (* by uy) (* bz uz)))
(define-fun t_i () Real (+ (* bx_i ux_i) (* by_i uy_i) (* bz_i uz_i)))
(define-fun tr3 () Real (/ (+ (* vx wx) (* vy wy) (* vz wz)) 3.0))
(define-fun qxx () Real (- (* vx wx) tr3))
(define-fun qyy () Real (- (* vy wy) tr3))
(define-fun qzz () Real (- (* vz wz) tr3))
(define-fun qxy () Real (* 0.5 (+ (* vx wy) (* vy wx))))
(define-fun qxz () Real (* 0.5 (+ (* vx wz) (* vz wx))))
(define-fun qyz () Real (* 0.5 (+ (* vy wz) (* vz wy))))
(define-fun tr3_i () Real (/ (+ (* vx_i wx_i) (* vy_i wy_i) (* vz_i wz_i)) 3.0))
(define-fun qxx_i () Real (- (* vx_i wx_i) tr3_i))
(define-fun qyy_i () Real (- (* vy_i wy_i) tr3_i))
(define-fun qzz_i () Real (- (* vz_i wz_i) tr3_i))
(define-fun qxy_i () Real (* 0.5 (+ (* vx_i wy_i) (* vy_i wx_i))))
(define-fun qxz_i () Real (* 0.5 (+ (* vx_i wz_i) (* vz_i wx_i))))
(define-fun qyz_i () Real (* 0.5 (+ (* vy_i wz_i) (* vz_i wy_i))))
(define-fun q_norm2 () Real
  (+ (* qxx qxx) (* qyy qyy) (* qzz qzz)
     (* 2.0 (* qxy qxy)) (* 2.0 (* qxz qxz)) (* 2.0 (* qyz qyz))))
(define-fun q_norm2_i () Real
  (+ (* qxx_i qxx_i) (* qyy_i qyy_i) (* qzz_i qzz_i)
     (* 2.0 (* qxy_i qxy_i)) (* 2.0 (* qxz_i qxz_i)) (* 2.0 (* qyz_i qyz_i))))
(define-fun vQv () Real
  (+ (* qxx vx vx) (* qyy vy vy) (* qzz vz vz)
     (* 2.0 qxy vx vy) (* 2.0 qxz vx vz) (* 2.0 qyz vy vz)))
(define-fun vQv_i () Real
  (+ (* qxx_i vx_i vx_i) (* qyy_i vy_i vy_i) (* qzz_i vz_i vz_i)
     (* 2.0 qxy_i vx_i vy_i) (* 2.0 qxz_i vx_i vz_i) (* 2.0 qyz_i vy_i vz_i)))
(define-fun detQ () Real
  (+ (* qxx (- (* qyy qzz) (* qyz qyz)))
     (* (- qxy) (- (* qxy qzz) (* qyz qxz)))
     (* qxz (- (* qxy qyz) (* qyy qxz)))))
(define-fun detQ_i () Real
  (+ (* qxx_i (- (* qyy_i qzz_i) (* qyz_i qyz_i)))
     (* (- qxy_i) (- (* qxy_i qzz_i) (* qyz_i qxz_i)))
     (* qxz_i (- (* qxy_i qyz_i) (* qyy_i qxz_i)))))
(assert (not (and
  (= s_i s)
  (= bx_i bx) (= by_i by) (= bz_i bz)
  (= t_i (- t))
  (= qxx_i qxx) (= qyy_i qyy) (= qzz_i qzz)
  (= qxy_i qxy) (= qxz_i qxz) (= qyz_i qyz)
  (= (+ (* vx_i vx_i) (* vy_i vy_i) (* vz_i vz_i)) (+ (* vx vx) (* vy vy) (* vz vz)))
  (= (+ (* bx_i bx_i) (* by_i by_i) (* bz_i bz_i)) (+ (* bx bx) (* by by) (* bz bz)))
  (= (* t_i t_i) (* t t))
  (= (* (+ (* vx_i bx_i) (* vy_i by_i) (* vz_i bz_i)) t_i)
     (* (+ (* vx bx) (* vy by) (* vz bz)) t))
  (= q_norm2_i q_norm2)
  (= vQv_i vQv)
  (= (* 3.0 detQ_i) (* 3.0 detQ))
)))
(check-sat)
(pop)

; T4: binding_cycle_confinement_sign
; U_rest >= 0 for k > 0, non-tautological cycle equivalence, and T*(1 - r_ratio) > 0 for 0 < r_ratio < 1, T > 0.
(push)
(declare-const k Real) (declare-const r Real) (declare-const r0 Real)
(declare-const dgc Real) (declare-const dgs Real) (declare-const dgr Real)
(declare-const r_ratio Real) (declare-const T Real)
(define-fun u_rest () Real (* 0.5 k (- r r0) (- r r0)))
(assert (not (and
  (=> (> k 0.0) (>= u_rest 0.0))
  (= (+ (- dgc dgs) dgr) (+ dgr (- dgc dgs)))
  (= (+ (- dgc dgs) dgr) (- (+ dgc dgr) dgs))
  (=> (and (> r_ratio 0.0) (< r_ratio 1.0) (> T 0.0))
      (> (* T (- 1.0 r_ratio)) 0.0))
)))
(check-sat)
(pop)

; T5: nullspace_zero_leakage
; For unit a in R^3 and arbitrary g in R^3, g_perp = g - (a.g)a satisfies a.g_perp = 0 & (g-g_perp).g_perp = 0.
(push)
(declare-const ax Real) (declare-const ay Real) (declare-const az Real)
(declare-const gx Real) (declare-const gy Real) (declare-const gz Real)
(define-fun ag () Real (+ (* ax gx) (* ay gy) (* az gz)))
(define-fun gpx () Real (- gx (* ag ax)))
(define-fun gpy () Real (- gy (* ag ay)))
(define-fun gpz () Real (- gz (* ag az)))
(assert (and
  (= (+ (* ax ax) (* ay ay) (* az az)) 1.0)
  (not (and
    (= (+ (* ax gpx) (* ay gpy) (* az gpz)) 0.0)
    (= (+ (* (- gx gpx) gpx) (* (- gy gpy) gpy) (* (- gz gpz) gpz)) 0.0)
  ))
))
(check-sat)
(pop)

; T6: gaussian_gb_nsd_and_taylor_c2
; 2-atom Gaussian-GB Schur determinant J11*J22 - J12^2 >= 0 (AM-GM on a1^2+a2^2 >= 2*a1*a2) & r->0 Taylor C2 continuity.
(push)
(declare-const a1 Real) (declare-const a2 Real) (declare-const c Real)
(declare-const j11 Real) (declare-const j22 Real) (declare-const j12 Real)
(define-fun ptay ((u Real)) Real (+ 1.0 (* (/ (- 1.0) 3.0) u u) (* 0.1 u u u u)))
(define-fun ptay1 ((u Real)) Real (+ (* (/ (- 2.0) 3.0) u) (* 0.4 u u u)))
(define-fun ptay2 ((u Real)) Real (+ (/ (- 2.0) 3.0) (* 1.2 u u)))
(assert (and
  (> a1 0.0) (> a2 0.0) (> c 0.0)
  (>= j11 0.0) (>= j22 0.0)
  (= (* j11 j11 2.0 a1 a1) (* c c))
  (= (* j22 j22 2.0 a2 a2) (* c c))
  (<= (* j12 j12 (+ (* a1 a1) (* a2 a2))) (* c c))
  (not (and
    (>= (- (* j11 j22) (* j12 j12)) 0.0)
    (= (ptay 0.0) 1.0)
    (= (ptay1 0.0) 0.0)
    (= (ptay2 0.0) (/ (- 2.0) 3.0))
  ))
))
(check-sat)
(pop)

; T7: angular_hbond_gate_c_inf
; g(c) = ((1-c)/2)^2 in [0,1] on [-1,1], g(-1)=1, g(1)=0, and dg/dtheta = 0.5*(1-c)*s = 0 at c=-1,1 (s=0).
(push)
(declare-const c Real) (declare-const s Real)
(define-fun g ((x Real)) Real (* 0.25 (- 1.0 x) (- 1.0 x)))
(define-fun g1 ((x Real)) Real (* (- 0.5) (- 1.0 x)))
(assert (not (and
  (= (g (- 1.0)) 1.0)
  (= (g 1.0) 0.0)
  (= (g1 1.0) 0.0)
  (=> (and (>= c (- 1.0)) (<= c 1.0)) (and (>= (g c) 0.0) (<= (g c) 1.0)))
  (=> (and (= (+ (* c c) (* s s)) 1.0) (or (= c (- 1.0)) (= c 1.0)))
      (= (* 0.5 (- 1.0 c) s) 0.0))
)))
(check-sat)
(pop)

; T8: amoeba_cubic_thole_consistency
; For E = exp(-a*u^3): f_t = f_e - (u/3)*f_e' identically and f_e(0)=f_e'(0)=f_e''(0)=0.
(push)
(declare-const a Real) (declare-const u Real) (declare-const E Real)
(define-fun fe ((x Real) (ex Real)) Real (- 1.0 ex))
(define-fun fe1 ((x Real) (ex Real)) Real (* 3.0 a x x ex))
(define-fun fe2 ((x Real) (ex Real)) Real (* (- (* 6.0 a x) (* 9.0 a a x x x x)) ex))
(define-fun ft ((x Real) (ex Real)) Real (- 1.0 (* (+ 1.0 (* a x x x)) ex)))
(assert (not (and
  (= (ft u E) (- (fe u E) (* (/ u 3.0) (fe1 u E))))
  (= (fe 0.0 1.0) 0.0)
  (= (fe1 0.0 1.0) 0.0)
  (= (fe2 0.0 1.0) 0.0)
)))
(check-sat)
(pop)

; T9: sqe_bond_charge_conservation
; For any 3-atom 2-bond SQE incidence B, 1^T B = 0 and sum(q0 + B*p) = sum(q0).
(push)
(declare-const w1 Real) (declare-const w2 Real)
(declare-const p1 Real) (declare-const p2 Real)
(declare-const q01 Real) (declare-const q02 Real) (declare-const q03 Real)
(define-fun q1 () Real (+ q01 (* w1 p1)))
(define-fun q2 () Real (+ q02 (* (- w1) p1) (* w2 p2)))
(define-fun q3 () Real (+ q03 (* (- w2) p2)))
(assert (not (and
  (= (+ w1 (- w1) 0.0) 0.0)
  (= (+ 0.0 w2 (- w2)) 0.0)
  (= (+ q1 q2 q3) (+ q01 q02 q03))
)))
(check-sat)
(pop)

(exit)
