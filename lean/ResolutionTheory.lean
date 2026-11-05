import Mathlib

/-!
# Resolution theory for trainable frequencies

Formalisation of the theory section of *How Far Can a Trainable Frequency Move? Resolution, Grids and
Coupling in Trainable-Frequency Quantum Models*: how far a trainable frequency (a line t·α of a
trainable-frequency model) can be pulled onto a target frequency on the input window [-T, T].
One resolution step is π / T; on the domain [-π, π] it is one frequency unit.

## Parts (one file; each part is a `section`)

| Part | Paper result | Main declarations |
|---|---|---|
| `Sinc` | sinc and its derivative; pointwise bounds | `sinc`, `dsinc`, `hasDerivAt_sinc`, `abs_dsinc_le_near`, `abs_mul_dsinc_le_far` |
| `Integrals` | Lemma 1 (overlap slope), Proposition 1 (exact target term), Corollary 1 (size of each contribution), Corollary 2 (self term: `targetTerm_eq` with the model in place of the target), isolated-line loss | `kernel_eq`, `targetTerm_eq`, `kernel_bound`, `targetTerm_single_bound`, `lineLoss_eq_integral` |
| `IsolatedLine` | Proposition 2 (reach of a complex line): best response, side lobes ("ripples"), first stall, gain | `lineLoss_best_response`, `ripple_unique`, `first_stall_exists`, `gain_half_step` |
| `Flow` | Proposition 2(a), (b): gradient-flow convergence | `br_basin`, `br_stall`, `fixed_in_phase`, `fixed_out_of_phase` |
| `Barrier` | Proposition 2(b): the first side lobe is a barrier | `fixed_amp_barrier`, `fixed_amp_no_reach`, `fixed_amp_barrier_concrete` |
| `Grid` | Corollary 3 (grid condition): balanced ternary covers the band; basin condition | `balanced_ternary_surj`, `grid_cover`, `grid_in_basin`, `gates_suffice_real` |
| `GradientAndPlacement` | Section 3, Eqs. (2) and (3); Proposition 2(b) for negative gaps; Eq. (5), placement, and the mixing algebra (Section 6) | `prefactor_deriv`, `loss_split`, `lineLoss_fixed_amp_sign_neg`, `balanced_ternary_inj`, `placement_iff`, `placement_all_iff_rank`, `placement_rank_le`, `mixing_identity` |
| `LineGradient` | Eq. (6) (Appendix E): gradient through the line frequencies, velocity split | `lineFreqs`, `linePull`, `prefactor_chain_rule`, `velocity_split` |
| `RealLine` | Proposition 3 (reach of a real line): mirror lines and the constant term; (a) exact reach from half a step for targets at least one step from zero frequency; (b) direction and a phase-dependent barrier | `realLoss_eq_integral`, `fixedFieldReal_sub_le`, `real_fixed_barrier`, `realBrLoss_is_min`, `brFieldReal_eq`, `signCond_of_parts`, `real_br_reach`, `real_br_reach_far` |
| `RealLineConst` | Proposition 3(a) with the constant term at its best response; the line stays within half a step | `realBrLossConst_is_min`, `real_br_reach_const`, `signCondEven_of_ge`, `real_br_reach_const_nu`, `real_br_trap_const_nu`, `real_br_prop_const_nu` |

## Conventions

* `sinc u = sin u / u` with `sinc 0 = 1`; `dsinc u = (u cos u - sin u) / u²` with `dsinc 0 = 0`
  (`hasDerivAt_sinc` shows `dsinc` is the derivative of `sinc`).
* `u = (ω* - ω) T` is the gap between a line `ω` and a target `ω*`; `u = π` is one resolution step.
* A *ripple* here is a side lobe of the overlap in the paper (Definition 3); the k-th ripple point is the paper's `u_k`.
* Paper numbering (Lemma 1, Propositions 1-3, Corollaries 1-3, Eqs. (2), (3), (5), (6)) refers to the TMLR submission.
* Nothing here depends on quantum circuits. The circuit enters only through the fact that its output is a
  finite trigonometric sum whose coefficients do not depend on the prefactors (Schuld, Sweke and Meyer, 2021);
  that fact is taken as given. `prefactor_deriv` derives the form `i x G(x)` of the prefactor derivative from it.
* Convergence statements assume a solution of the gradient-flow equation and show where it goes; no
  existence or uniqueness theorem is used.
* The sharp far-field constant `sup |cos u - sinc u| ≈ 1.0631` quoted in the paper is computed numerically
  and is not formalised; `abs_mul_dsinc_le_far` proves the constant 2.

## Status

All 97 theorems are proved (no `sorry`) and use only the standard axioms (`propext`, `Classical.choice`,
`Quot.sound`), see `Axioms.lean`. One input lies outside Lean: `real_br_reach` takes `SignCond Ω` as a hypothesis; for
`Ω ≥ 6π` it is proved (`signCond_of_ge`), and for `π ≤ Ω ≤ 6π` it is verified by interval arithmetic
(`certify_signcond.py`). Statements written by the authors; proofs produced with AI assistance (Aristotle, Harmonic,
for the parts `Sinc` to `LineGradient`; Claude, Anthropic, for `RealLine`) and checked by Lean.
-/

noncomputable section

namespace Resolution

/-! ## sinc and its derivative; pointwise bounds

# sinc and its derivative; pointwise facts used throughout
-/

section Sinc

open Real Set Filter Topology MeasureTheory intervalIntegral

/-- `s(u) = sin u / u`, `s(0) = 1`. -/
def sinc (u : ℝ) : ℝ := if u = 0 then 1 else Real.sin u / u

/-- `s'(u) = (u cos u - sin u)/u²`, `s'(0) = 0`. -/
def dsinc (u : ℝ) : ℝ := if u = 0 then 0 else (u * Real.cos u - Real.sin u) / u ^ 2

lemma sinc_of_ne {u : ℝ} (hu : u ≠ 0) : sinc u = Real.sin u / u := by simp [sinc, hu]

lemma dsinc_of_ne {u : ℝ} (hu : u ≠ 0) :
    dsinc u = (u * Real.cos u - Real.sin u) / u ^ 2 := by simp [dsinc, hu]

@[simp] lemma sinc_zero : sinc 0 = 1 := by simp [sinc]

@[simp] lemma dsinc_zero : dsinc 0 = 0 := by simp [dsinc]

/-- Integral representation `s(u) = ∫₀¹ cos(t u) dt`; all bounds below go through it. -/
theorem sinc_eq_integral (u : ℝ) : sinc u = ∫ t in (0:ℝ)..1, Real.cos (t * u) := by
  by_cases hu : u = 0
  · subst hu; simp
  · rw [intervalIntegral.integral_comp_mul_right (fun x => Real.cos x) hu, integral_cos,
      sinc_of_ne hu]
    simp [div_eq_inv_mul]

/-- `s'(u) = -∫₀¹ t sin(t u) dt`. -/
theorem dsinc_eq_integral (u : ℝ) : dsinc u = -∫ t in (0:ℝ)..1, t * Real.sin (t * u) := by
  by_cases hu : u = 0
  · subst hu; simp
  · have key : ∀ x ∈ uIcc (0:ℝ) 1,
        HasDerivAt (fun t => -t * Real.cos (t * u) / u + Real.sin (t * u) / u ^ 2)
          (x * Real.sin (x * u)) x := by
      intro x _
      have h1 : HasDerivAt (fun t => t * u) u x := by
        simpa using (hasDerivAt_id x).mul_const u
      have h2 := ((h1.cos).fun_mul ((hasDerivAt_id x).neg)).div_const u
      have h3 := (h1.sin).div_const (u ^ 2)
      convert h2.add h3 using 1
      · ext t; simp; ring
      · simp only [id, Pi.neg_apply]; field_simp; ring
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt key (by
      apply Continuous.intervalIntegrable; fun_prop), dsinc_of_ne hu]
    field_simp
    simp
    ring

lemma continuous_sinc : Continuous sinc := by
  have : sinc = fun u => ∫ t in (0:ℝ)..1, Real.cos (t * u) := funext sinc_eq_integral
  rw [this]
  exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
    (f := fun u t => Real.cos (t * u)) (by fun_prop) 0 1

lemma continuous_dsinc : Continuous dsinc := by
  have : dsinc = fun u => -∫ t in (0:ℝ)..1, t * Real.sin (t * u) := funext dsinc_eq_integral
  rw [this]
  exact (intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
    (f := fun u t => t * Real.sin (t * u)) (by fun_prop) 0 1).neg

/-- `|s(h) - 1| ≤ h²/6`. -/
lemma abs_sinc_sub_one_le (h : ℝ) : |sinc h - 1| ≤ h ^ 2 / 6 := by
  have e : sinc h - 1 = ∫ t in (0:ℝ)..1, (Real.cos (t * h) - 1) := by
    rw [intervalIntegral.integral_sub (by apply Continuous.intervalIntegrable; fun_prop)
      (by simp), sinc_eq_integral]
    simp
  rw [e, ← Real.norm_eq_abs]
  have hb : ∫ t in (0:ℝ)..1, t ^ 2 * (h ^ 2 / 2) = h ^ 2 / 6 := by
    rw [intervalIntegral.integral_mul_const, integral_pow]; ring
  rw [← hb]
  apply intervalIntegral.norm_integral_le_of_norm_le (by norm_num)
  · refine Filter.Eventually.of_forall (fun t _ => ?_)
    rw [Real.norm_eq_abs, abs_le]
    have h1 := Real.cos_le_one (t * h)
    have h2 := @Real.one_sub_sq_div_two_le_cos (t * h)
    constructor <;> nlinarith [sq_nonneg (t * h)]
  · apply Continuous.intervalIntegrable; fun_prop

theorem hasDerivAt_sinc (u : ℝ) : HasDerivAt sinc (dsinc u) u := by
  by_cases hu : u = 0
  · subst hu
    rw [dsinc_zero, hasDerivAt_iff_isLittleO_nhds_zero]
    refine Asymptotics.IsBigO.trans_isLittleO (g := fun h : ℝ => h ^ 2) ?_
      (Asymptotics.isLittleO_pow_id (by norm_num))
    refine Asymptotics.IsBigO.of_bound 1 (Filter.Eventually.of_forall fun h => ?_)
    simp only [zero_add, sinc_zero, smul_zero, sub_zero, Real.norm_eq_abs, one_mul]
    rw [abs_of_nonneg (sq_nonneg h)]
    have := abs_sinc_sub_one_le h
    nlinarith [sq_nonneg h]
  · have hd : HasDerivAt (fun v => Real.sin v / v)
        ((Real.cos u * u - Real.sin u * 1) / u ^ 2) u :=
      (Real.hasDerivAt_sin u).div (hasDerivAt_id u) hu
    have heq : sinc =ᶠ[𝓝 u] fun v => Real.sin v / v := by
      filter_upwards [isOpen_ne.mem_nhds hu] with v hv
      exact sinc_of_ne hv
    rw [dsinc_of_ne hu]
    convert hd.congr_of_eventuallyEq heq using 1
    ring

/-- Near field: `|s'(u)| ≤ |u|/3`. -/
theorem abs_dsinc_le_near (u : ℝ) : |dsinc u| ≤ |u| / 3 := by
  rw [dsinc_eq_integral, abs_neg, ← Real.norm_eq_abs]
  have hb : ∫ t in (0:ℝ)..1, t ^ 2 * |u| = |u| / 3 := by
    rw [intervalIntegral.integral_mul_const, integral_pow]; ring
  rw [← hb]
  apply intervalIntegral.norm_integral_le_of_norm_le (by norm_num)
  · refine Filter.Eventually.of_forall (fun t ht => ?_)
    have ht0 : 0 ≤ t := ht.1.le
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg ht0]
    have := @Real.abs_sin_le_abs (t * u)
    rw [abs_mul, abs_of_nonneg ht0] at this
    nlinarith
  · apply Continuous.intervalIntegrable; fun_prop

/-- `|s(u)| ≤ 1`. -/
theorem abs_sinc_le_one (u : ℝ) : |sinc u| ≤ 1 := by
  by_cases hu : u = 0
  · simp [hu]
  · rw [sinc_of_ne hu, abs_div, div_le_one (abs_pos.mpr hu)]
    exact Real.abs_sin_le_abs

/-- `|s(u)| ≤ 1/|u|` (the size of mirror terms for real targets). -/
theorem abs_sinc_le_inv (u : ℝ) (hu : u ≠ 0) : |sinc u| ≤ 1 / |u| := by
  rw [sinc_of_ne hu, abs_div]
  exact div_le_div_of_nonneg_right (Real.abs_sin_le_one u) (abs_nonneg u)

/-- Far field: `|u s'(u)| ≤ 2`, since `u s'(u) = cos u - s(u)`. -/
theorem abs_mul_dsinc_le_far (u : ℝ) : |u * dsinc u| ≤ 2 := by
  by_cases hu : u = 0
  · simp [hu]
  · have e : u * dsinc u = Real.cos u - sinc u := by
      rw [dsinc_of_ne hu, sinc_of_ne hu]; field_simp
    rw [e]
    calc |Real.cos u - sinc u| ≤ |Real.cos u| + |sinc u| := abs_sub _ _
      _ ≤ 1 + 1 := add_le_add (Real.abs_cos_le_one u) (abs_sinc_le_one u)
      _ = 2 := by norm_num

theorem sinc_even (u : ℝ) : sinc (-u) = sinc u := by
  by_cases hu : u = 0
  · simp [hu]
  · rw [sinc_of_ne hu, sinc_of_ne (neg_ne_zero.mpr hu), Real.sin_neg, neg_div_neg_eq]

theorem dsinc_odd (u : ℝ) : dsinc (-u) = -dsinc u := by
  by_cases hu : u = 0
  · simp [hu]
  · rw [dsinc_of_ne hu, dsinc_of_ne (neg_ne_zero.mpr hu), Real.sin_neg, Real.cos_neg]
    ring

/-- **Stalls.** For `u ≠ 0`, `s'(u) = 0` iff `u cos u = sin u`. -/
theorem dsinc_eq_zero_iff {u : ℝ} (hu : u ≠ 0) :
    dsinc u = 0 ↔ u * Real.cos u = Real.sin u := by
  rw [dsinc_of_ne hu, div_eq_zero_iff, sub_eq_zero]
  simp [hu]

theorem cos_ne_zero_of_dsinc_eq_zero {u : ℝ} (hu : u ≠ 0) (h : dsinc u = 0) :
    Real.cos u ≠ 0 := by
  intro hc
  rw [dsinc_eq_zero_iff hu, hc, mul_zero] at h
  have := Real.sin_sq_add_cos_sq u
  rw [← h, hc] at this
  norm_num at this

end Sinc

/-! ## Isolated line: pointwise facts

# Proposition 2 (reach of a complex line): pointwise facts

Closed-form loss, best response, signs of `s` and `s'`, ripple positions, the first stall.
-/

section IsolatedLine

open Real Set Filter Topology

/-- Isolated-line loss in closed form, as a function of the dimensionless gap `u` and the amplitude `c`. -/
def lineLoss (u : ℝ) (c : ℂ) : ℝ := Complex.normSq c - 2 * c.re * sinc u + 1

/-- **(a) Best response.** For fixed `u`, the loss is minimised over `c ∈ ℂ` at `c = s(u)`, with value
  `1 - s(u)²`. -/
theorem lineLoss_best_response (u : ℝ) (c : ℂ) :
    lineLoss u (sinc u) ≤ lineLoss u c ∧ lineLoss u (sinc u) = 1 - sinc u ^ 2 := by
  simp only [lineLoss, Complex.ofReal_re, Complex.ofReal_im, Complex.normSq_apply]
  constructor
  · nlinarith [sq_nonneg (c.re - sinc u), sq_nonneg c.im]
  · ring

/-- Best-response loss `ℓ*(u) = 1 - s(u)²`. -/
def brLoss (u : ℝ) : ℝ := 1 - sinc u ^ 2

theorem brLoss_le_one (u : ℝ) : brLoss u ≤ 1 := by
  unfold brLoss; nlinarith [sq_nonneg (sinc u)]

theorem brLoss_kpi (k : ℕ) (hk : 1 ≤ k) : brLoss (k * π) = 1 := by
  have hne : (k : ℝ) * π ≠ 0 := by
    have : (1 : ℝ) ≤ k := by exact_mod_cast hk
    positivity
  simp [brLoss, sinc_of_ne hne, Real.sin_nat_mul_pi]

/-- **Auxiliary (gain).** Moving a frozen line onto the target gains exactly `1 - s(u)²`. -/
theorem gain_eq (u : ℝ) : brLoss u - brLoss 0 = 1 - sinc u ^ 2 := by
  simp [brLoss]

theorem gain_half_step : 1 - sinc (π / 2) ^ 2 = 1 - 4 / π ^ 2 := by
  rw [sinc_of_ne (by positivity), Real.sin_pi_div_two]
  field_simp
  ring

/-! ### The numerator `φ(u) = u cos u - sin u` of `s'` -/

/-- Numerator of `s'`. -/
def dsincNum (u : ℝ) : ℝ := u * Real.cos u - Real.sin u

lemma dsinc_eq_num_div (u : ℝ) : dsinc u = dsincNum u / u ^ 2 := by
  by_cases hu : u = 0
  · simp [hu]
  · rw [dsinc_of_ne hu, dsincNum]

lemma hasDerivAt_dsincNum (u : ℝ) : HasDerivAt dsincNum (-(u * Real.sin u)) u := by
  have := ((hasDerivAt_id u).mul (Real.hasDerivAt_cos u)).sub (Real.hasDerivAt_sin u)
  convert this using 1
  simp

lemma continuous_dsincNum : Continuous dsincNum := by
  unfold dsincNum; fun_prop

lemma dsinc_neg_iff_of_pos {u : ℝ} (hu : 0 < u) : dsinc u < 0 ↔ dsincNum u < 0 := by
  rw [dsinc_eq_num_div, div_lt_iff₀ (by positivity), zero_mul]

lemma dsinc_pos_iff_of_pos {u : ℝ} (hu : 0 < u) : 0 < dsinc u ↔ 0 < dsincNum u := by
  rw [dsinc_eq_num_div, lt_div_iff₀ (by positivity), zero_mul]

lemma dsinc_eq_zero_iff_num {u : ℝ} (hu : u ≠ 0) : dsinc u = 0 ↔ dsincNum u = 0 := by
  rw [dsinc_eq_num_div, div_eq_zero_iff]; simp [hu]

/-- On `(kπ, (k+1)π)`, `sin` has sign `(-1)^k`. -/
lemma neg_one_pow_mul_sin_pos (k : ℕ) {v : ℝ} (hv : v ∈ Ioo (k * π) ((k + 1) * π)) :
    0 < (-1) ^ k * Real.sin v := by
  have h := Real.sin_add_nat_mul_pi (v - k * π) k
  rw [sub_add_cancel] at h
  rw [h, ← mul_assoc, ← pow_add, ← two_mul, pow_mul]
  norm_num
  apply Real.sin_pos_of_pos_of_lt_pi
  · linarith [hv.1]
  · linarith [hv.2]

/-- `(-1)^k φ` is strictly decreasing on `[kπ, (k+1)π]`. -/
lemma num_strictAntiOn (k : ℕ) :
    StrictAntiOn (fun v => (-1) ^ k * dsincNum v) (Icc (k * π) ((k + 1) * π)) := by
  apply strictAntiOn_of_deriv_neg (convex_Icc _ _)
  · exact (continuous_const.mul continuous_dsincNum).continuousOn
  · intro x hx
    rw [interior_Icc] at hx
    rw [((hasDerivAt_dsincNum x).const_mul _).deriv]
    have h1 := neg_one_pow_mul_sin_pos k hx
    have h2 : 0 < x := lt_of_le_of_lt (by positivity) hx.1
    nlinarith

lemma num_at_kpi (k : ℕ) : (-1) ^ k * dsincNum (k * π) = k * π := by
  simp only [dsincNum, Real.cos_nat_mul_pi, Real.sin_nat_mul_pi]
  rw [sub_zero, mul_comm ((k:ℝ) * π), ← mul_assoc, ← pow_add, ← two_mul, pow_mul]
  norm_num

lemma num_at_succ_kpi (k : ℕ) : (-1) ^ k * dsincNum ((k + 1) * π) = -((k + 1) * π) := by
  have := num_at_kpi (k + 1)
  push_cast at this
  rw [pow_succ] at this
  linarith

/-- `s'(u) < 0` on `(0, π]`. -/
theorem dsinc_neg_of_mem_Ioc {u : ℝ} (hu : u ∈ Ioc 0 π) : dsinc u < 0 := by
  have h := num_strictAntiOn 0 (a := 0) (b := u) (by simp [pi_pos.le])
    (by simp; exact ⟨hu.1.le, hu.2⟩) hu.1
  simp [dsincNum] at h
  rw [dsinc_neg_iff_of_pos hu.1, dsincNum]
  linarith

/-- `s(u) > 0` on `(0, π)`. -/
theorem sinc_pos_of_mem_Ioo {u : ℝ} (hu : u ∈ Ioo 0 π) : 0 < sinc u := by
  rw [sinc_of_ne hu.1.ne']
  exact div_pos (Real.sin_pos_of_pos_of_lt_pi hu.1 hu.2) hu.1

/-- Ripple positions: for every `k ≥ 1`, `s'` has exactly one zero `u_k` in `(kπ, (k+1)π)`. -/
theorem ripple_unique (k : ℕ) (hk : 1 ≤ k) :
    ∃! uk, uk ∈ Ioo (k * π) ((k + 1) * π) ∧ dsinc uk = 0 := by
  have hk' : (1 : ℝ) ≤ k := by exact_mod_cast hk
  have hab : (k : ℝ) * π ≤ (k + 1) * π := by nlinarith [pi_pos]
  have hpos : ∀ v ∈ Ioo ((k : ℝ) * π) ((k + 1) * π), v ≠ 0 := fun v hv =>
    (lt_of_le_of_lt (by positivity) hv.1).ne'
  obtain ⟨uk, huk, h0⟩ := intermediate_value_Ioo' hab
    ((continuous_const.mul continuous_dsincNum).continuousOn
      (f := fun v => (-1) ^ k * dsincNum v))
    (show (0:ℝ) ∈ Ioo _ _ by
      simp only [mem_Ioo]
      rw [num_at_kpi, num_at_succ_kpi]
      constructor <;> nlinarith [pi_pos])
  have hnum : dsincNum uk = 0 := by
    simpa using h0
  refine ⟨uk, ⟨huk, (dsinc_eq_zero_iff_num (hpos uk huk)).mpr hnum⟩, ?_⟩
  rintro y ⟨hy, hy0⟩
  rw [dsinc_eq_zero_iff_num (hpos y hy)] at hy0
  by_contra hne
  have := (num_strictAntiOn k).injOn (Ioo_subset_Icc_self hy) (Ioo_subset_Icc_self huk)
    (by simp [hy0, hnum])
  exact hne this

theorem ripple_mem (k : ℕ) (hk : 1 ≤ k) {uk : ℝ} (h : uk ∈ Ioo (k * π) ((k + 1) * π))
    (h0 : dsinc uk = 0) : uk < k * π + π / 2 := by
  have hne : uk ≠ 0 := (lt_of_le_of_lt (by positivity) h.1).ne'
  rw [dsinc_eq_zero_iff_num hne] at h0
  by_contra hle
  push_neg at hle
  have hmid : (-1) ^ k * dsincNum (k * π + π / 2) = -1 := by
    simp only [dsincNum]
    rw [add_comm, Real.sin_add_nat_mul_pi, Real.cos_add_nat_mul_pi, Real.sin_pi_div_two,
      Real.cos_pi_div_two]
    simp only [mul_zero, zero_sub, mul_one, mul_neg]
    rw [← pow_add, ← two_mul, pow_mul]
    norm_num
  have hmem : (k : ℝ) * π + π / 2 ∈ Icc ((k : ℝ) * π) ((k + 1) * π) := by
    constructor <;> nlinarith [pi_pos]
  have := (num_strictAntiOn k).antitoneOn hmem (Ioo_subset_Icc_self h) hle
  simp only [h0, mul_zero] at this
  linarith

/-- Certified sign of `φ` at `4.49`. -/
lemma dsincNum_449_neg : dsincNum 4.49 < 0 := by
  set y : ℝ := 4.49 - 3 * π / 2 with hy
  have e : (4.49 : ℝ) = (y + π / 2) + π := by rw [hy]; ring
  have hc : Real.cos 4.49 = Real.sin y := by
    rw [e, Real.cos_add_pi, Real.cos_add_pi_div_two]; ring
  have hs : Real.sin 4.49 = -Real.cos y := by
    rw [e, Real.sin_add_pi, Real.sin_add_pi_div_two]
  have p1 := Real.pi_gt_d6
  have p2 := Real.pi_lt_d6
  have hy1 : y < -0.222388 := by rw [hy]; linarith
  have hy2 : -0.2223895 < y := by rw [hy]; linarith
  have hya : |y| ≤ 1 := by rw [abs_le]; constructor <;> linarith
  have bs := Real.sin_bound hya
  have bc := Real.cos_bound hya
  have hy4 : |y| ^ 4 ≤ 0.0025 := by
    rw [abs_of_neg (by linarith)]
    have : (-y) ^ 4 ≤ (0.2223895 : ℝ) ^ 4 := by
      apply pow_le_pow_left₀ <;> linarith
    linarith
  rw [abs_le] at bs bc
  simp only [dsincNum, hc, hs]
  nlinarith [sq_nonneg y, mul_pos (by linarith : (0:ℝ) < -y) (by linarith : (0:ℝ) < -y)]

/-- Certified sign of `φ` at `4.50`. -/
lemma dsincNum_450_pos : 0 < dsincNum 4.50 := by
  set y : ℝ := 4.50 - 3 * π / 2 with hy
  have e : (4.50 : ℝ) = (y + π / 2) + π := by rw [hy]; ring
  have hc : Real.cos 4.50 = Real.sin y := by
    rw [e, Real.cos_add_pi, Real.cos_add_pi_div_two]; ring
  have hs : Real.sin 4.50 = -Real.cos y := by
    rw [e, Real.sin_add_pi, Real.sin_add_pi_div_two]
  have p1 := Real.pi_gt_d6
  have p2 := Real.pi_lt_d6
  have hy1 : y < -0.212388 := by rw [hy]; linarith
  have hy2 : -0.2123895 < y := by rw [hy]; linarith
  have hya : |y| ≤ 1 := by rw [abs_le]; constructor <;> linarith
  have bs := Real.sin_bound hya
  have bc := Real.cos_bound hya
  have hy4 : |y| ^ 4 ≤ 0.0025 := by
    rw [abs_of_neg (by linarith)]
    have : (-y) ^ 4 ≤ (0.2123895 : ℝ) ^ 4 := by
      apply pow_le_pow_left₀ <;> linarith
    linarith
  rw [abs_le] at bs bc
  simp only [dsincNum, hc, hs]
  nlinarith [sq_nonneg y, mul_pos (by linarith : (0:ℝ) < -y) (by linarith : (0:ℝ) < -y)]

/-- The first ripple `u₁ ∈ (4.49, 4.50)`; `s' < 0` on `(0, u₁)` and `s' > 0` on `(u₁, 2π)`. -/
theorem first_stall_exists :
    ∃ u₁ ∈ Ioo (4.49 : ℝ) 4.50, dsinc u₁ = 0 ∧ (∀ v ∈ Ioo 0 u₁, dsinc v < 0) ∧
      (∀ v ∈ Ioo u₁ (2 * π), 0 < dsinc v) := by
  have p1 := Real.pi_gt_d6
  have p2 := Real.pi_lt_d6
  -- on `[π, 2π]`, `φ` is strictly increasing
  have hmono : StrictMonoOn dsincNum (Icc π (2 * π)) := by
    intro a ha b hb hab
    have := num_strictAntiOn 1 (a := a) (b := b) (by norm_num; constructor <;> linarith [ha.1, ha.2])
      (by norm_num; constructor <;> linarith [hb.1, hb.2]) hab
    simp at this
    linarith
  obtain ⟨u₁, hu₁, h0⟩ := intermediate_value_Ioo (by norm_num : (4.49 : ℝ) ≤ 4.50)
    continuous_dsincNum.continuousOn
    (show (0:ℝ) ∈ Ioo (dsincNum 4.49) (dsincNum 4.50) from ⟨dsincNum_449_neg, dsincNum_450_pos⟩)
  have hu₁pos : 0 < u₁ := by linarith [hu₁.1]
  have hu₁I : u₁ ∈ Icc π (2 * π) := ⟨by linarith [hu₁.1], by linarith [hu₁.2]⟩
  refine ⟨u₁, hu₁, (dsinc_eq_zero_iff_num hu₁pos.ne').mpr h0, ?_, ?_⟩
  · intro v hv
    by_cases hvp : v ≤ π
    · exact dsinc_neg_of_mem_Ioc ⟨hv.1, hvp⟩
    · push_neg at hvp
      rw [dsinc_neg_iff_of_pos hv.1, ← h0]
      exact hmono ⟨hvp.le, by linarith [hv.2, hu₁I.2]⟩ hu₁I hv.2
  · intro v hv
    rw [dsinc_pos_iff_of_pos (by linarith [hv.1]), ← h0]
    exact hmono hu₁I ⟨by linarith [hv.1, hu₁I.1], hv.2.le⟩ hv.1

/-- **(b) Fixed amplitude, instantaneous direction.** With `c` fixed, `∂_u ℓ = -2 a s'(u)`, `a = Re c`. -/
theorem lineLoss_fixed_amp_sign (c : ℂ) (u u₁ : ℝ) (hu : u ∈ Ioo 0 u₁)
    (hneg : ∀ v ∈ Ioo 0 u₁, dsinc v < 0) :
    HasDerivAt (fun v => lineLoss v c) (-2 * c.re * dsinc u) u ∧
      (0 < c.re → 0 < -2 * c.re * dsinc u) ∧ (c.re < 0 → -2 * c.re * dsinc u < 0) := by
  have hd := hneg u hu
  refine ⟨?_, fun h => by nlinarith, fun h => by nlinarith⟩
  have := (((hasDerivAt_sinc u).const_mul (2 * c.re)).const_sub (Complex.normSq c)).add_const 1
  convert this using 1
  ring

end IsolatedLine

/-! ## Kernel, exact target term, two-sided bound, overlap and loss

# Lemma 1 (overlap slope), Proposition 1 (exact target term), Corollary 1 (size of each contribution),
# overlap and closed-form isolated-line loss
-/

section Integrals

open Real Complex MeasureTheory intervalIntegral Set Filter Topology

/-- `e^{i n x} = cos(nx) + i sin(nx)` with real `n, x`. -/
lemma cexp_I_mul (n x : ℝ) :
    Complex.exp (Complex.I * n * x) = (Real.cos (n * x) : ℂ) + (Real.sin (n * x) : ℂ) * Complex.I := by
  rw [show Complex.I * n * x = ((n * x : ℝ) : ℂ) * Complex.I by push_cast; ring, Complex.exp_mul_I]
  simp [Complex.ofReal_cos, Complex.ofReal_sin]

lemma hasDerivAt_cexp_I_mul (n x : ℝ) :
    HasDerivAt (fun y : ℝ => Complex.exp (Complex.I * n * y))
      (Complex.I * n * Complex.exp (Complex.I * n * x)) x := by
  have h1 : HasDerivAt (fun y : ℝ => ((y : ℝ) : ℂ)) 1 x := by
    simpa using (hasDerivAt_id x).ofReal_comp
  have h2 := (h1.const_mul (Complex.I * n)).cexp
  convert h2 using 1
  ring

/-- `∫_{-T}^{T} x e^{inx} dx = 2i (sin(nT)/n² - T cos(nT)/n)` for `n ≠ 0`. -/
lemma integral_x_cexp (T n : ℝ) (hn : n ≠ 0) :
    ∫ x in (-T)..T, (x : ℂ) * Complex.exp (Complex.I * n * x)
      = 2 * Complex.I * ((Real.sin (n * T) : ℂ) / (n : ℂ) ^ 2 - (T : ℂ) * Real.cos (n * T) / n) := by
  have hn' : (n : ℂ) ≠ 0 := by exact_mod_cast hn
  have key : ∀ x ∈ uIcc (-T) T,
      HasDerivAt (fun y : ℝ => (y : ℂ) * Complex.exp (Complex.I * n * y) / (Complex.I * n)
          + Complex.exp (Complex.I * n * y) / (n : ℂ) ^ 2)
        ((x : ℂ) * Complex.exp (Complex.I * n * x)) x := by
    intro x _
    have h1 : HasDerivAt (fun y : ℝ => ((y : ℝ) : ℂ)) 1 x := by
      simpa using (hasDerivAt_id x).ofReal_comp
    have h2 := hasDerivAt_cexp_I_mul n x
    have h3 := ((h1.mul h2).div_const (Complex.I * n)).add (h2.div_const ((n : ℂ) ^ 2))
    convert h3 using 1
    field_simp
    ring_nf
    rw [Complex.I_sq]
    ring
  rw [integral_eq_sub_of_hasDerivAt key (by apply Continuous.intervalIntegrable; fun_prop)]
  simp only [cexp_I_mul]
  rw [show n * -T = -(n * T) by ring, Real.cos_neg, Real.sin_neg]
  push_cast
  field_simp
  ring_nf
  rw [Complex.I_sq]
  ring

/-! ## Lemma 1 (overlap slope) -/

/-- Normalised kernel `I_T(n) = (1/2T) ∫_{-T}^{T} x e^{inx} dx`. -/
def kernel (T n : ℝ) : ℂ :=
  (1 / (2 * T) : ℂ) * ∫ x in (-T)..T, (x : ℂ) * Complex.exp (Complex.I * n * x)

/-- **Lemma 1 (overlap slope).** `I_T(n) = -i T s'(nT)` for `T > 0` and every real `n`. -/
theorem kernel_eq (T n : ℝ) (hT : 0 < T) :
    kernel T n = -Complex.I * (T : ℂ) * (dsinc (n * T) : ℂ) := by
  have hT' : (T : ℂ) ≠ 0 := by exact_mod_cast hT.ne'
  by_cases hn : n = 0
  · subst hn
    have key : ∀ x ∈ uIcc (-T) T,
        HasDerivAt (fun y : ℝ => (y : ℂ) ^ 2 / 2) ((x : ℂ) * Complex.exp (Complex.I * (0:ℝ) * x)) x := by
      intro x _
      have h1 : HasDerivAt (fun y : ℝ => ((y : ℝ) : ℂ)) 1 x := by
        simpa using (hasDerivAt_id x).ofReal_comp
      convert (h1.pow 2).div_const 2 using 1
      simp
    unfold kernel
    rw [integral_eq_sub_of_hasDerivAt key (by apply Continuous.intervalIntegrable; fun_prop)]
    simp
  · have hn' : (n : ℂ) ≠ 0 := by exact_mod_cast hn
    unfold kernel
    rw [integral_x_cexp T n hn, dsinc_of_ne (mul_ne_zero hn hT.ne')]
    push_cast
    field_simp
    ring

/-- The kernel is purely imaginary and odd in `n`; its modulus is `T |s'(nT)|`. -/
theorem norm_kernel (T n : ℝ) (hT : 0 < T) : ‖kernel T n‖ = T * |dsinc (n * T)| := by
  rw [kernel_eq T n hT, norm_mul, norm_mul, norm_neg, Complex.norm_I, Complex.norm_real,
    Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos hT, one_mul]

/-! ## Proposition 1 (exact target term) -/

/-- Target-driven term `T_tgt = -(1/2T) ∫_{-T}^{T} h(x) · (i x G(x)) dx` for finite sums `h` and `G`. -/
def targetTerm {ι κ : Type*} (S : Finset ι) (ω : ι → ℝ) (h : ι → ℂ)
    (R : Finset κ) (ν : κ → ℝ) (d : κ → ℂ) (T : ℝ) : ℂ :=
  -(1 / (2 * T) : ℂ) * ∫ x in (-T)..T,
      (∑ i ∈ S, h i * Complex.exp (Complex.I * ω i * x)) *
        (Complex.I * x * ∑ j ∈ R, d j * Complex.exp (Complex.I * ν j * x))

/-- **Proposition 1 (exact target term).**
  `T_tgt = Σ_ω T_tgt^(ω)` with `T_tgt^(ω) = -T h_ω Σ_ν d_ν s'((ω+ν)T)`. -/
theorem targetTerm_eq {ι κ : Type*} (S : Finset ι) (ω : ι → ℝ) (h : ι → ℂ)
    (R : Finset κ) (ν : κ → ℝ) (d : κ → ℂ) (T : ℝ) (hT : 0 < T) :
    targetTerm S ω h R ν d T
      = ∑ i ∈ S, (-(T : ℂ) * h i * ∑ j ∈ R, d j * (dsinc ((ω i + ν j) * T) : ℂ)) := by
  have hT' : (T : ℂ) ≠ 0 := by exact_mod_cast hT.ne'
  have hpt : ∀ x : ℝ, (∑ i ∈ S, h i * Complex.exp (Complex.I * ω i * x)) *
        (Complex.I * x * ∑ j ∈ R, d j * Complex.exp (Complex.I * ν j * x))
      = ∑ i ∈ S, ∑ j ∈ R, (h i * d j * Complex.I) *
          ((x : ℂ) * Complex.exp (Complex.I * ((ω i + ν j : ℝ) : ℂ) * x)) := by
    intro x
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    push_cast
    rw [show Complex.I * (ω i + ν j) * x = Complex.I * ω i * x + Complex.I * ν j * x by ring,
      Complex.exp_add]
    ring
  have hker : ∀ m : ℝ, ∫ x in (-T)..T, (x : ℂ) * Complex.exp (Complex.I * m * x)
      = 2 * T * kernel T m := by
    intro m
    unfold kernel
    rw [← mul_assoc, show (2 : ℂ) * T * (1 / (2 * T)) = 1 by field_simp, one_mul]
  unfold targetTerm
  simp_rw [hpt]
  rw [intervalIntegral.integral_finset_sum (fun i _ => by
    apply Continuous.intervalIntegrable; fun_prop)]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [intervalIntegral.integral_finset_sum (fun j _ => by
    apply Continuous.intervalIntegrable; fun_prop)]
  rw [Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  rw [intervalIntegral.integral_const_mul, hker, kernel_eq T _ hT]
  field_simp
  ring_nf
  rw [Complex.I_sq]
  ring

/-! ## Corollary 1 (size of each contribution) -/

/-- `K_T(n) = min (T²|n|/3) (2/|n|)`. -/
def Kbound (T n : ℝ) : ℝ := min (T ^ 2 * |n| / 3) (2 / |n|)

/-- **Corollary 1, first part.** For `T > 0`, `n ≠ 0`: `T |s'(nT)| ≤ K_T(n)`. -/
theorem kernel_bound (T n : ℝ) (hT : 0 < T) (hn : n ≠ 0) :
    T * |dsinc (n * T)| ≤ Kbound T n := by
  have hn' : 0 < |n| := abs_pos.mpr hn
  apply le_min
  · have := abs_dsinc_le_near (n * T)
    rw [abs_mul, abs_of_pos hT] at this
    calc T * |dsinc (n * T)| ≤ T * (|n| * T / 3) := mul_le_mul_of_nonneg_left this hT.le
      _ = T ^ 2 * |n| / 3 := by ring
  · have := abs_mul_dsinc_le_far (n * T)
    rw [abs_mul, abs_mul, abs_of_pos hT] at this
    rw [le_div_iff₀ hn']
    linarith

/-- **Corollary 1, second part.** If `|ω + ν_j| ≥ δ > 0` for all `j`, then
  `‖T_tgt^(ω)‖ ≤ ‖h_ω‖ Σ_j ‖d_j‖ K_T(ω+ν_j) ≤ (2 ‖h_ω‖ / δ) Σ_j ‖d_j‖`. -/
theorem targetTerm_single_bound {κ : Type*} (R : Finset κ) (ν : κ → ℝ) (d : κ → ℂ)
    (hω : ℂ) (ω T δ : ℝ) (hT : 0 < T) (hδ : 0 < δ) (hsep : ∀ j ∈ R, δ ≤ |ω + ν j|) :
    ‖-(T : ℂ) * hω * ∑ j ∈ R, d j * (dsinc ((ω + ν j) * T) : ℂ)‖
        ≤ ‖hω‖ * ∑ j ∈ R, ‖d j‖ * Kbound T (ω + ν j) ∧
      ‖hω‖ * ∑ j ∈ R, ‖d j‖ * Kbound T (ω + ν j) ≤ 2 * ‖hω‖ / δ * ∑ j ∈ R, ‖d j‖ := by
  have hne : ∀ j ∈ R, ω + ν j ≠ 0 := fun j hj h0 => by
    have := hsep j hj; rw [h0, abs_zero] at this; linarith
  constructor
  · rw [norm_mul, norm_mul, norm_neg, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hT]
    calc T * ‖hω‖ * ‖∑ j ∈ R, d j * (dsinc ((ω + ν j) * T) : ℂ)‖
        ≤ T * ‖hω‖ * ∑ j ∈ R, ‖d j * (dsinc ((ω + ν j) * T) : ℂ)‖ :=
          mul_le_mul_of_nonneg_left (norm_sum_le _ _) (by positivity)
      _ = ‖hω‖ * ∑ j ∈ R, ‖d j‖ * (T * |dsinc ((ω + ν j) * T)|) := by
          rw [Finset.mul_sum, Finset.mul_sum]
          refine Finset.sum_congr rfl (fun j _ => ?_)
          rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]; ring
      _ ≤ ‖hω‖ * ∑ j ∈ R, ‖d j‖ * Kbound T (ω + ν j) := by
          apply mul_le_mul_of_nonneg_left _ (norm_nonneg _)
          apply Finset.sum_le_sum
          intro j hj
          exact mul_le_mul_of_nonneg_left (kernel_bound T _ hT (hne j hj)) (norm_nonneg _)
  · calc ‖hω‖ * ∑ j ∈ R, ‖d j‖ * Kbound T (ω + ν j) ≤ ‖hω‖ * ∑ j ∈ R, ‖d j‖ * (2 / δ) := by
          apply mul_le_mul_of_nonneg_left _ (norm_nonneg _)
          apply Finset.sum_le_sum
          intro j hj
          apply mul_le_mul_of_nonneg_left _ (norm_nonneg _)
          calc Kbound T (ω + ν j) ≤ 2 / |ω + ν j| := min_le_right _ _
            _ ≤ 2 / δ := div_le_div_of_nonneg_left (by norm_num) hδ (hsep j hj)
      _ = 2 * ‖hω‖ / δ * ∑ j ∈ R, ‖d j‖ := by
          rw [← Finset.sum_mul]; ring

/-! ## Overlap and the closed-form isolated-line loss -/

/-- Overlap of two unit lines: `(1/2T) ∫_{-T}^{T} e^{i m x} dx = s(mT)`. -/
theorem overlap_eq (T m : ℝ) (hT : 0 < T) :
    (1 / (2 * T) : ℂ) * ∫ x in (-T)..T, Complex.exp (Complex.I * m * x) = (sinc (m * T) : ℂ) := by
  have hT' : (T : ℂ) ≠ 0 := by exact_mod_cast hT.ne'
  by_cases hm : m = 0
  · subst hm
    simp
    field_simp
    ring
  · have hm' : (m : ℂ) ≠ 0 := by exact_mod_cast hm
    have key : ∀ x ∈ uIcc (-T) T,
        HasDerivAt (fun y : ℝ => Complex.exp (Complex.I * m * y) / (Complex.I * m))
          (Complex.exp (Complex.I * m * x)) x := by
      intro x _
      convert (hasDerivAt_cexp_I_mul m x).div_const (Complex.I * m) using 1
      field_simp
    rw [integral_eq_sub_of_hasDerivAt key (by apply Continuous.intervalIntegrable; fun_prop),
      sinc_of_ne (mul_ne_zero hm hT.ne')]
    simp only [cexp_I_mul]
    rw [show m * -T = -(m * T) by ring, Real.cos_neg, Real.sin_neg]
    push_cast
    field_simp
    ring_nf

/-- `∫_{-T}^{T} cos(mx) dx = 2T s(mT)`. -/
lemma integral_cos_mul (T m : ℝ) (hT : 0 < T) :
    ∫ x in (-T)..T, Real.cos (m * x) = 2 * T * sinc (m * T) := by
  by_cases hm : m = 0
  · subst hm; simp; ring
  · rw [intervalIntegral.integral_comp_mul_left (fun x => Real.cos x) hm, integral_cos,
      sinc_of_ne (mul_ne_zero hm hT.ne'), show m * -T = -(m * T) by ring, Real.sin_neg]
    simp
    field_simp
    ring

/-- `∫_{-T}^{T} sin(mx) dx = 0`. -/
lemma integral_sin_mul (T m : ℝ) : ∫ x in (-T)..T, Real.sin (m * x) = 0 := by
  by_cases hm : m = 0
  · subst hm; simp
  · rw [intervalIntegral.integral_comp_mul_left (fun x => Real.sin x) hm, integral_sin,
      show m * -T = -(m * T) by ring, Real.cos_neg]
    simp

/-- The loss `ℓ(c, ν) = (1/2T) ∫ |c e^{iνx} - e^{iωx}|² dx` equals `|c|² - 2 Re c · s(u) + 1`. -/
theorem lineLoss_eq_integral (T ω ν : ℝ) (c : ℂ) (hT : 0 < T) :
    (1 / (2 * T)) * ∫ x in (-T)..T,
        Complex.normSq (c * Complex.exp (Complex.I * ν * x) - Complex.exp (Complex.I * ω * x))
      = lineLoss ((ω - ν) * T) c := by
  have hpt : ∀ x : ℝ,
      Complex.normSq (c * Complex.exp (Complex.I * ν * x) - Complex.exp (Complex.I * ω * x))
        = (Complex.normSq c + 1) - 2 * c.re * Real.cos ((ω - ν) * x)
            - 2 * c.im * Real.sin ((ω - ν) * x) := by
    intro x
    rw [cexp_I_mul, cexp_I_mul, Complex.normSq_apply, Complex.normSq_apply]
    simp only [Complex.sub_re, Complex.mul_re, Complex.add_re, Complex.ofReal_re,
      Complex.ofReal_im, Complex.I_re, Complex.I_im, Complex.sub_im, Complex.mul_im,
      Complex.add_im]
    rw [show (ω - ν) * x = ω * x - ν * x by ring, Real.cos_sub, Real.sin_sub]
    have hA := Real.sin_sq_add_cos_sq (ν * x)
    have hB := Real.sin_sq_add_cos_sq (ω * x)
    linear_combination (c.re ^ 2 + c.im ^ 2) * hA + hB
  simp_rw [hpt]
  rw [intervalIntegral.integral_sub (by apply Continuous.intervalIntegrable; fun_prop)
      (by apply Continuous.intervalIntegrable; fun_prop),
    intervalIntegral.integral_sub (by apply Continuous.intervalIntegrable; fun_prop)
      (by apply Continuous.intervalIntegrable; fun_prop),
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
    integral_cos_mul T _ hT, integral_sin_mul, intervalIntegral.integral_const]
  unfold lineLoss
  simp
  field_simp
  ring

end Integrals

/-! ## One-dimensional gradient flows

# One-dimensional gradient flows

The paper's convergence statements are for the gradient flow in `ν`; since `u = (ω - ν)T` is affine in
`ν`, `u` solves an autonomous scalar ODE `u' = F(u)`. No existence or uniqueness theory is needed: we
assume a solution and show where it goes.
-/

section Flow

open Real Set Filter Topology

/-- Change of variables, best response: if `ν' = -∂_ν ℓ*(ν)` with `ℓ*(ν) = 1 - s((ω-ν)T)²`, then
  `u = (ω - ν)T` solves `u' = 2T² s(u) s'(u)`. -/
theorem br_flow_in_u (T ω : ℝ) (ν : ℝ → ℝ)
    (hν : ∀ t, 0 ≤ t → HasDerivAt ν (-(deriv (fun μ => brLoss ((ω - μ) * T)) (ν t))) t) :
    ∀ t, 0 ≤ t → HasDerivAt (fun t => (ω - ν t) * T)
      (2 * T ^ 2 * sinc ((ω - ν t) * T) * dsinc ((ω - ν t) * T)) t := by
  intro t ht
  have hd : ∀ μ : ℝ, HasDerivAt (fun μ => brLoss ((ω - μ) * T))
      (2 * T * sinc ((ω - μ) * T) * dsinc ((ω - μ) * T)) μ := by
    intro μ
    have hin : HasDerivAt (fun μ : ℝ => (ω - μ) * T) (-T) μ := by
      simpa using ((hasDerivAt_id μ).const_sub ω).mul_const T
    have := (((hasDerivAt_sinc ((ω - μ) * T)).comp μ hin).pow 2).const_sub 1
    convert this using 1
    simp; ring
  have h := ((hν t ht).const_sub ω).mul_const T
  rw [(hd (ν t)).deriv] at h
  convert h using 1
  ring

/-- Change of variables, fixed amplitude: if `ν' = -∂_ν ℓ(c, ν)`, then `u' = 2 a T² s'(u)`. -/
theorem fixed_flow_in_u (T ω : ℝ) (c : ℂ) (ν : ℝ → ℝ)
    (hν : ∀ t, 0 ≤ t → HasDerivAt ν (-(deriv (fun μ => lineLoss ((ω - μ) * T) c) (ν t))) t) :
    ∀ t, 0 ≤ t → HasDerivAt (fun t => (ω - ν t) * T)
      (2 * c.re * T ^ 2 * dsinc ((ω - ν t) * T)) t := by
  intro t ht
  have hd : ∀ μ : ℝ, HasDerivAt (fun μ => lineLoss ((ω - μ) * T) c)
      (2 * c.re * T * dsinc ((ω - μ) * T)) μ := by
    intro μ
    have hin : HasDerivAt (fun μ : ℝ => (ω - μ) * T) (-T) μ := by
      simpa using ((hasDerivAt_id μ).const_sub ω).mul_const T
    have := ((((hasDerivAt_sinc ((ω - μ) * T)).comp μ hin).const_mul (2 * c.re)).const_sub
      (Complex.normSq c)).add_const 1
    convert this using 1
    ring
  have h := ((hν t ht).const_sub ω).mul_const T
  rw [(hd (ν t)).deriv] at h
  convert h using 1
  ring

/-! ### Barrier lemmas -/

/-- Upper barrier: if `u(0) ≤ c` and `F(c) < 0`, then `u(t) ≤ c` for all `t ≥ 0`. -/
lemma flow_le_of_neg (F : ℝ → ℝ) (u : ℝ → ℝ) (hu : ∀ t, 0 ≤ t → HasDerivAt u (F (u t)) t)
    (c : ℝ) (h0 : u 0 ≤ c) (hc : F c < 0) : ∀ t, 0 ≤ t → u t ≤ c := by
  intro t ht
  refine image_le_of_deriv_right_lt_deriv_boundary (a := 0) (b := t) (f := u)
    (f' := fun s => F (u s)) (B := fun _ => c) (B' := fun _ => 0) ?_ ?_ h0
    (fun x => hasDerivAt_const x c) ?_ ⟨ht, le_rfl⟩
  · exact fun x hx => (hu x hx.1).continuousAt.continuousWithinAt
  · exact fun x hx => (hu x hx.1).hasDerivWithinAt
  · intro x _ hx
    simp only [hx]; exact hc

/-- Lower barrier: if `u(0) ≥ c` and `F(c) > 0`, then `u(t) ≥ c` for all `t ≥ 0`. -/
lemma flow_ge_of_pos (F : ℝ → ℝ) (u : ℝ → ℝ) (hu : ∀ t, 0 ≤ t → HasDerivAt u (F (u t)) t)
    (c : ℝ) (h0 : c ≤ u 0) (hc : 0 < F c) : ∀ t, 0 ≤ t → c ≤ u t := by
  intro t ht
  have hw : ∀ t, 0 ≤ t → HasDerivAt (fun t => -u t) ((fun v => -F (-v)) (-u t)) t := by
    intro t ht
    simpa using (hu t ht).neg
  have := flow_le_of_neg (fun v => -F (-v)) (fun t => -u t) hw (-c) (by simpa using h0)
    (by simpa using hc) t ht
  simpa using this

/-- If `F < 0` just above `c` and `F > 0` just below `c`, a solution starting at `c` stays there. -/
lemma flow_const_of_sign (F : ℝ → ℝ) (u : ℝ → ℝ) (hu : ∀ t, 0 ≤ t → HasDerivAt u (F (u t)) t)
    (c ε : ℝ) (hε : 0 < ε) (habove : ∀ v ∈ Ioo c (c + ε), F v < 0)
    (hbelow : ∀ v ∈ Ioo (c - ε) c, 0 < F v) (h0 : u 0 = c) : ∀ t, 0 ≤ t → u t = c := by
  intro t ht
  apply le_antisymm
  · refine le_of_forall_pos_lt_add (fun η hη => ?_)
    have hη' : 0 < min η (ε / 2) := lt_min hη (by linarith)
    have := flow_le_of_neg F u hu (c + min η (ε / 2) / 2) (by rw [h0]; linarith)
      (habove _ ⟨by linarith, by linarith [min_le_right η (ε / 2)]⟩) t ht
    linarith [min_le_left η (ε / 2)]
  · refine le_of_forall_pos_lt_add (fun η hη => ?_)
    have hη' : 0 < min η (ε / 2) := lt_min hη (by linarith)
    have := flow_ge_of_pos F u hu (c - min η (ε / 2) / 2) (by rw [h0]; linarith)
      (hbelow _ ⟨by linarith [min_le_right η (ε / 2)], by linarith⟩) t ht
    linarith [min_le_left η (ε / 2)]

/-- An odd vector field is preserved by `u ↦ -u`. -/
lemma flow_neg_of_odd (F : ℝ → ℝ) (hF : ∀ x, F (-x) = -F x) (u : ℝ → ℝ)
    (hu : ∀ t, 0 ≤ t → HasDerivAt u (F (u t)) t) :
    ∀ t, 0 ≤ t → HasDerivAt (fun t => -u t) (F (-u t)) t := by
  intro t ht
  rw [hF]
  exact (hu t ht).neg

/-- Decreasing to a left endpoint. If `F < 0` on `(p, q]`, `F(p) = 0`, `F > 0` on `(p - ε, p)`, `F` is
  continuous on `[p, q]`, and `u' = F(u)` for `t ≥ 0` with `u(0) ∈ (p, q]`, then `u(t) → p`.
  (`p < q` is implied by `h0` and kept only for symmetry with `flow_tendsto_right`.) -/
theorem flow_tendsto_left (F : ℝ → ℝ) (p q ε : ℝ) (_hpq : p < q) (hε : 0 < ε)
    (hneg : ∀ v ∈ Ioc p q, F v < 0) (hp : F p = 0) (hleft : ∀ v ∈ Ioo (p - ε) p, 0 < F v)
    (hcont : ContinuousOn F (Icc p q)) (u : ℝ → ℝ)
    (hu : ∀ t, 0 ≤ t → HasDerivAt u (F (u t)) t) (h0 : u 0 ∈ Ioc p q) :
    Tendsto u atTop (𝓝 p) := by
  -- (1) `u` never drops below `p`
  have hlow : ∀ t, 0 ≤ t → p ≤ u t := by
    intro t ht
    refine le_of_forall_pos_lt_add (fun η hη => ?_)
    have hη' : 0 < min η (ε / 2) := lt_min hη (by linarith)
    have := flow_ge_of_pos F u hu (p - min η (ε / 2) / 2) (by linarith [h0.1])
      (hleft _ ⟨by linarith [min_le_right η (ε / 2)], by linarith⟩) t ht
    linarith [min_le_left η (ε / 2)]
  -- (2) `u` never rises above `u 0`
  have hup : ∀ t, 0 ≤ t → u t ≤ u 0 :=
    flow_le_of_neg F u hu (u 0) le_rfl (hneg _ h0)
  have hF : ∀ t, 0 ≤ t → F (u t) ≤ 0 := by
    intro t ht
    rcases (hlow t ht).eq_or_lt with h | h
    · rw [← h, hp]
    · exact (hneg _ ⟨h, (hup t ht).trans h0.2⟩).le
  -- (3) `u` is antitone on `[0, ∞)`
  have hanti : ∀ s t, 0 ≤ s → s ≤ t → u t ≤ u s := by
    intro s t hs hst
    refine image_le_of_deriv_right_le_deriv_boundary (a := s) (b := t) (f := u)
      (f' := fun r => F (u r)) (B := fun _ => u s) (B' := fun _ => 0) ?_ ?_ le_rfl
      continuousOn_const (fun x _ => hasDerivWithinAt_const _ _ _) ?_ ⟨hst, le_rfl⟩
    · exact fun x hx => (hu x (hs.trans hx.1)).continuousAt.continuousWithinAt
    · exact fun x hx => (hu x (hs.trans hx.1)).hasDerivWithinAt
    · exact fun x hx => hF x (hs.trans hx.1)
  -- (4) for every `a > p`, eventually `u < a`
  rw [tendsto_order]
  refine ⟨fun a ha => ?_, fun a ha => ?_⟩
  · filter_upwards [eventually_ge_atTop 0] with t ht
    exact lt_of_lt_of_le ha (hlow t ht)
  · suffices h : ∃ t₀, 0 ≤ t₀ ∧ u t₀ < a by
      obtain ⟨t₀, ht₀, hut₀⟩ := h
      filter_upwards [eventually_ge_atTop t₀] with t ht
      exact lt_of_le_of_lt (hanti t₀ t ht₀ ht) hut₀
    by_contra hcon
    push_neg at hcon
    have hau : a ≤ u 0 := hcon 0 le_rfl
    -- `F` is bounded away from zero on `[a, u 0]`
    obtain ⟨v₀, hv₀, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hau)
      (hcont.mono (Icc_subset_Icc ha.le h0.2))
    have hm : F v₀ < 0 := hneg _ ⟨lt_of_lt_of_le ha hv₀.1, hv₀.2.trans h0.2⟩
    set m := -F v₀ with hm_def
    have hmpos : 0 < m := by linarith
    have hFle : ∀ t, 0 ≤ t → F (u t) ≤ -m := by
      intro t ht
      have := hmax ⟨hcon t ht, hup t ht⟩
      simp only [mem_setOf_eq] at this
      linarith
    -- so `u t ≤ u 0 - m t`
    set t₁ := (u 0 - p + 1) / m with ht₁
    have ht₁pos : 0 ≤ t₁ := by
      rw [ht₁]; apply div_nonneg _ hmpos.le; linarith [h0.1]
    have hlin : u t₁ ≤ u 0 - m * t₁ := by
      refine image_le_of_deriv_right_le_deriv_boundary (a := 0) (b := t₁) (f := u)
        (f' := fun r => F (u r)) (B := fun r => u 0 - m * r) (B' := fun _ => -m) ?_ ?_
        (by simp) (by fun_prop) ?_ ?_ ⟨ht₁pos, le_rfl⟩
      · exact fun x hx => (hu x hx.1).continuousAt.continuousWithinAt
      · exact fun x hx => (hu x hx.1).hasDerivWithinAt
      · intro x _
        have := ((hasDerivAt_id x).const_mul m).const_sub (u 0)
        simpa using this.hasDerivWithinAt
      · exact fun x hx => hFle x hx.1
    have : m * t₁ = u 0 - p + 1 := by rw [ht₁]; field_simp
    linarith [hlow t₁ ht₁pos]

/-- Increasing to a right endpoint (mirror image of `flow_tendsto_left`). -/
theorem flow_tendsto_right (F : ℝ → ℝ) (p q ε : ℝ) (hpq : p < q) (hε : 0 < ε)
    (hpos : ∀ v ∈ Ico p q, 0 < F v) (hq : F q = 0) (hright : ∀ v ∈ Ioo q (q + ε), F v < 0)
    (hcont : ContinuousOn F (Icc p q)) (u : ℝ → ℝ)
    (hu : ∀ t, 0 ≤ t → HasDerivAt u (F (u t)) t) (h0 : u 0 ∈ Ico p q) :
    Tendsto u atTop (𝓝 q) := by
  have hw : ∀ t, 0 ≤ t → HasDerivAt (fun t => -u t) ((fun v => -F (-v)) (-u t)) t := by
    intro t ht
    simpa using (hu t ht).neg
  have h := flow_tendsto_left (fun v => -F (-v)) (-q) (-p) ε (by linarith) hε
    (fun v hv => by
      have := hpos (-v) ⟨by linarith [hv.2], by linarith [hv.1]⟩
      simp only; linarith)
    (by simp [hq])
    (fun v hv => by
      have := hright (-v) ⟨by linarith [hv.2], by linarith [hv.1]⟩
      simp only; linarith)
    (by
      have : ContinuousOn (fun v => F (-v)) (Icc (-q) (-p)) :=
        hcont.comp continuous_neg.continuousOn (fun v hv => ⟨by linarith [hv.2], by linarith [hv.1]⟩)
      exact this.neg)
    (fun t => -u t) hw ⟨by linarith [h0.2], by linarith [h0.1]⟩
  simpa using h.neg

/-! ### Sign facts for the two vector fields -/

lemma sinc_mul_dsinc_odd (x : ℝ) : sinc (-x) * dsinc (-x) = -(sinc x * dsinc x) := by
  rw [sinc_even, dsinc_odd]; ring

/-- On `(kπ, (k+1)π)`, `s s'` is positive before the ripple `u_k` and negative after it. -/
lemma sinc_mul_dsinc_sign (k : ℕ) {uk v : ℝ} (huk : uk ∈ Ioo (k * π) ((k + 1) * π))
    (huk0 : dsinc uk = 0) (hv : v ∈ Ioo (k * π) ((k + 1) * π)) :
    (v < uk → 0 < sinc v * dsinc v) ∧ (uk < v → sinc v * dsinc v < 0) := by
  have hvpos : 0 < v := lt_of_le_of_lt (by positivity) hv.1
  have hukpos : 0 < uk := lt_of_le_of_lt (by positivity) huk.1
  have hnum0 : dsincNum uk = 0 := (dsinc_eq_zero_iff_num hukpos.ne').mp huk0
  have hs := neg_one_pow_mul_sin_pos k hv
  have hpow : ((-1 : ℝ) ^ k) ^ 2 = 1 := by rw [← pow_mul, mul_comm, pow_mul]; norm_num
  have e : sinc v * dsinc v
      = ((-1) ^ k * Real.sin v) * ((-1) ^ k * dsincNum v) / v ^ 3 := by
    rw [sinc_of_ne hvpos.ne', dsinc_eq_num_div]
    field_simp
    linear_combination (Real.sin v * dsincNum v) * hpow.symm
  rw [e]
  constructor
  · intro hlt
    have := num_strictAntiOn k (Ioo_subset_Icc_self hv) (Ioo_subset_Icc_self huk) hlt
    simp only [hnum0, mul_zero] at this
    exact div_pos (mul_pos hs this) (by positivity)
  · intro hlt
    have := num_strictAntiOn k (Ioo_subset_Icc_self huk) (Ioo_subset_Icc_self hv) hlt
    simp only [hnum0, mul_zero] at this
    apply div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hs this) (by positivity)

/-! ### Convergence statements -/

/-- **(a) Basin.** With best-response amplitudes, a line less than one step from the target reaches it:
  if `u' = κ s(u) s'(u)` (κ = 2T² > 0) and `0 < |u(0)| < π`, then `u(t) → 0`. -/
theorem br_basin (κ : ℝ) (hκ : 0 < κ) (u : ℝ → ℝ)
    (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * sinc (u t) * dsinc (u t)) t)
    (h0 : u 0 ≠ 0) (h0' : |u 0| < π) :
    Tendsto u atTop (𝓝 0) := by
  set F : ℝ → ℝ := fun v => κ * sinc v * dsinc v with hF
  have hcont : Continuous F := by
    rw [hF]; exact (continuous_const.mul continuous_sinc).mul continuous_dsinc
  -- `F < 0` on `(0, π)` and `F > 0` on `(-π, 0)`
  have hneg : ∀ v ∈ Ioo 0 π, F v < 0 := by
    intro v hv
    have h1 := sinc_pos_of_mem_Ioo hv
    have h2 := dsinc_neg_of_mem_Ioc ⟨hv.1, hv.2.le⟩
    simp only [hF]
    have := mul_pos hκ h1
    nlinarith
  have hpos : ∀ v ∈ Ioo (-π) 0, 0 < F v := by
    intro v hv
    have := hneg (-v) ⟨by linarith [hv.2], by linarith [hv.1]⟩
    simp only [hF] at this ⊢
    rw [sinc_even, dsinc_odd] at this
    linarith
  have hF0 : F 0 = 0 := by simp [hF]
  rcases lt_or_gt_of_ne h0 with hlt | hgt
  · rw [abs_of_neg hlt] at h0'
    exact flow_tendsto_right F (u 0) 0 π hlt pi_pos
      (fun v hv => hpos v ⟨by linarith [hv.1], hv.2⟩) hF0
      (fun v hv => hneg v ⟨hv.1, by linarith [hv.2]⟩) hcont.continuousOn u hu ⟨le_rfl, hlt⟩
  · rw [abs_of_pos hgt] at h0'
    exact flow_tendsto_left F 0 (u 0) π hgt pi_pos
      (fun v hv => hneg v ⟨hv.1, by linarith [hv.2]⟩) hF0
      (fun v hv => hpos v ⟨by linarith [hv.1], hv.2⟩) hcont.continuousOn u hu ⟨hgt, le_rfl⟩

/-- Positive-start version of `br_stall`. -/
lemma br_stall_pos (κ : ℝ) (hκ : 0 < κ) (k : ℕ) (uk : ℝ)
    (huk : uk ∈ Ioo (k * π) ((k + 1) * π)) (huk0 : dsinc uk = 0) (u : ℝ → ℝ)
    (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * sinc (u t) * dsinc (u t)) t)
    (h0 : u 0 ∈ Ioo (k * π) ((k + 1) * π)) :
    Tendsto u atTop (𝓝 uk) := by
  set F : ℝ → ℝ := fun v => κ * sinc v * dsinc v with hF
  have hcont : Continuous F := by
    rw [hF]; exact (continuous_const.mul continuous_sinc).mul continuous_dsinc
  have hFpos : ∀ v ∈ Ioo (k * π) uk, 0 < F v := by
    intro v hv
    have := (sinc_mul_dsinc_sign k huk huk0 ⟨hv.1, hv.2.trans huk.2⟩).1 hv.2
    simp only [hF, mul_assoc]; positivity
  have hFneg : ∀ v ∈ Ioo uk ((k + 1) * π), F v < 0 := by
    intro v hv
    have := (sinc_mul_dsinc_sign k huk huk0 ⟨huk.1.trans hv.1, hv.2⟩).2 hv.1
    simp only [hF, mul_assoc]; exact mul_neg_of_pos_of_neg hκ this
  have hF0 : F uk = 0 := by simp [hF, huk0]
  rcases lt_trichotomy (u 0) uk with hlt | heq | hgt
  · exact flow_tendsto_right F (u 0) uk ((k + 1) * π - uk) hlt (by linarith [huk.2])
      (fun v hv => hFpos v ⟨by linarith [hv.1, h0.1], hv.2⟩) hF0
      (fun v hv => hFneg v ⟨hv.1, by linarith [hv.2]⟩) hcont.continuousOn u hu ⟨le_rfl, hlt⟩
  · have hc := flow_const_of_sign F u hu uk (min (uk - k * π) ((k + 1) * π - uk))
      (lt_min (by linarith [huk.1]) (by linarith [huk.2]))
      (fun v hv => hFneg v ⟨hv.1, by linarith [hv.2, min_le_right (uk - k * π) ((k + 1) * π - uk)]⟩)
      (fun v hv => hFpos v ⟨by linarith [hv.1, min_le_left (uk - k * π) ((k + 1) * π - uk)], hv.2⟩)
      heq
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [eventually_ge_atTop 0] with t ht
    exact (hc t ht).symm
  · exact flow_tendsto_left F uk (u 0) (uk - k * π) hgt (by linarith [huk.1])
      (fun v hv => hFneg v ⟨hv.1, by linarith [hv.2, h0.2]⟩) hF0
      (fun v hv => hFpos v ⟨by linarith [hv.1], hv.2⟩) hcont.continuousOn u hu ⟨hgt, le_rfl⟩

/-- **(a) Stalls.** With best-response amplitudes, a line between `k` and `k+1` steps from the target
  stops at the ripple: if `kπ < |u(0)| < (k+1)π`, `k ≥ 1`, then `|u(t)| → u_k`. -/
theorem br_stall (κ : ℝ) (hκ : 0 < κ) (k : ℕ) (hk : 1 ≤ k) (uk : ℝ)
    (huk : uk ∈ Ioo (k * π) ((k + 1) * π)) (huk0 : dsinc uk = 0) (u : ℝ → ℝ)
    (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * sinc (u t) * dsinc (u t)) t)
    (h0 : |u 0| ∈ Ioo (k * π) ((k + 1) * π)) :
    Tendsto (fun t => |u t|) atTop (𝓝 uk) := by
  have hukpos : 0 < uk := lt_of_le_of_lt (by positivity) huk.1
  have hu0 : u 0 ≠ 0 := by
    intro h; rw [h, abs_zero] at h0; exact absurd h0.1 (not_lt.mpr (by positivity))
  rcases lt_or_gt_of_ne hu0 with hlt | hgt
  · have hw := flow_neg_of_odd (fun v => κ * sinc v * dsinc v)
      (fun x => by simp only [mul_assoc, sinc_mul_dsinc_odd]; ring) u hu
    rw [abs_of_neg hlt] at h0
    have := br_stall_pos κ hκ k uk huk huk0 (fun t => -u t) hw h0
    have h2 := this.abs
    rw [abs_of_pos hukpos] at h2
    simpa using h2
  · rw [abs_of_pos hgt] at h0
    have h2 := (br_stall_pos κ hκ k uk huk huk0 u hu h0).abs
    rwa [abs_of_pos hukpos] at h2

/-- **(b) Fixed amplitude, in phase.** If `u' = κ a s'(u)` with `κ > 0`, `a > 0`, and
  `0 < |u(0)| < u₁`, then `u(t) → 0`. -/
theorem fixed_in_phase (κ a u₁ : ℝ) (hκ : 0 < κ) (ha : 0 < a)
    (hu₁ : u₁ ∈ Ioo π (2 * π)) (hneg : ∀ v ∈ Ioo 0 u₁, dsinc v < 0) (u : ℝ → ℝ)
    (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * a * dsinc (u t)) t) (h0 : u 0 ≠ 0) (h0' : |u 0| < u₁) :
    Tendsto u atTop (𝓝 0) := by
  have hu₁pos : 0 < u₁ := pi_pos.trans hu₁.1
  set F : ℝ → ℝ := fun v => κ * a * dsinc v with hF
  have hcont : Continuous F := by rw [hF]; exact continuous_const.mul continuous_dsinc
  have hka : 0 < κ * a := mul_pos hκ ha
  have hFneg : ∀ v ∈ Ioo 0 u₁, F v < 0 := fun v hv => mul_neg_of_pos_of_neg hka (hneg v hv)
  have hFpos : ∀ v ∈ Ioo (-u₁) 0, 0 < F v := by
    intro v hv
    have := hneg (-v) ⟨by linarith [hv.2], by linarith [hv.1]⟩
    rw [dsinc_odd] at this
    exact mul_pos hka (by linarith)
  have hF0 : F 0 = 0 := by simp [hF]
  rcases lt_or_gt_of_ne h0 with hlt | hgt
  · rw [abs_of_neg hlt] at h0'
    exact flow_tendsto_right F (u 0) 0 u₁ hlt hu₁pos
      (fun v hv => hFpos v ⟨by linarith [hv.1], hv.2⟩) hF0
      (fun v hv => hFneg v ⟨hv.1, by linarith [hv.2]⟩) hcont.continuousOn u hu ⟨le_rfl, hlt⟩
  · rw [abs_of_pos hgt] at h0'
    exact flow_tendsto_left F 0 (u 0) u₁ hgt hu₁pos
      (fun v hv => hFneg v ⟨hv.1, by linarith [hv.2]⟩) hF0
      (fun v hv => hFpos v ⟨by linarith [hv.1], hv.2⟩) hcont.continuousOn u hu ⟨hgt, le_rfl⟩

/-- Positive-start version of `fixed_out_of_phase`. -/
lemma fixed_out_of_phase_pos (κ a u₁ : ℝ) (hκ : 0 < κ) (ha : a < 0)
    (hu₁ : u₁ ∈ Ioo π (2 * π)) (h1 : dsinc u₁ = 0) (hneg : ∀ v ∈ Ioo 0 u₁, dsinc v < 0)
    (hpos : ∀ v ∈ Ioo u₁ (2 * π), 0 < dsinc v) (u : ℝ → ℝ)
    (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * a * dsinc (u t)) t) (h0 : u 0 ∈ Ioo 0 u₁) :
    Tendsto u atTop (𝓝 u₁) := by
  set F : ℝ → ℝ := fun v => κ * a * dsinc v with hF
  have hcont : Continuous F := by rw [hF]; exact continuous_const.mul continuous_dsinc
  have hka : κ * a < 0 := mul_neg_of_pos_of_neg hκ ha
  exact flow_tendsto_right F (u 0) u₁ (2 * π - u₁) h0.2 (by linarith [hu₁.2])
    (fun v hv => mul_pos_of_neg_of_neg hka (hneg v ⟨by linarith [hv.1, h0.1], hv.2⟩))
    (by simp [hF, h1])
    (fun v hv => mul_neg_of_neg_of_pos hka (hpos v ⟨hv.1, by linarith [hv.2]⟩))
    hcont.continuousOn u hu ⟨le_rfl, h0.2⟩

/-- **(b) Fixed amplitude, out of phase.** If `a < 0` and `0 < |u(0)| < u₁`, then `|u(t)| → u₁`. -/
theorem fixed_out_of_phase (κ a u₁ : ℝ) (hκ : 0 < κ) (ha : a < 0)
    (hu₁ : u₁ ∈ Ioo π (2 * π)) (h1 : dsinc u₁ = 0) (hneg : ∀ v ∈ Ioo 0 u₁, dsinc v < 0)
    (hpos : ∀ v ∈ Ioo u₁ (2 * π), 0 < dsinc v) (u : ℝ → ℝ)
    (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * a * dsinc (u t)) t) (h0 : u 0 ≠ 0) (h0' : |u 0| < u₁) :
    Tendsto (fun t => |u t|) atTop (𝓝 u₁) := by
  have hu₁pos : 0 < u₁ := pi_pos.trans hu₁.1
  rcases lt_or_gt_of_ne h0 with hlt | hgt
  · have hw := flow_neg_of_odd (fun v => κ * a * dsinc v)
      (fun x => by simp only [dsinc_odd]; ring) u hu
    rw [abs_of_neg hlt] at h0'
    have h2 := (fixed_out_of_phase_pos κ a u₁ hκ ha hu₁ h1 hneg hpos (fun t => -u t) hw
      ⟨by linarith, h0'⟩).abs
    rw [abs_of_pos hu₁pos] at h2
    simpa using h2
  · rw [abs_of_pos hgt] at h0'
    have h2 := (fixed_out_of_phase_pos κ a u₁ hκ ha hu₁ h1 hneg hpos u hu ⟨hgt, h0'⟩).abs
    rwa [abs_of_pos hu₁pos] at h2

end Flow

/-! ## The first ripple as a barrier

# Proposition 2(b) continued: the first side lobe (ripple) is a barrier

With the amplitude held fixed, the gap obeys `u' = κ a s'(u)` (`fixed_flow_in_u`, κ = 2T² > 0, a = Re c).
Since `s'(u₁) = 0`, a line that starts **beyond** the first ripple `u₁ ≈ 4.493` (≈ 1.43 resolution steps)
can never get closer to the target than `u₁`, whatever the sign or size of the fixed amplitude:
* `a > 0`: just above `u₁` the field points outward (`s' > 0` on `(u₁, 2π)`), so `u` stays above any
  point `c ∈ (u₁, u(0))` where the field is positive;
* `a < 0`: just below `u₁` the field points outward (`s' < 0` on `(0, u₁)`), so `u` stays above every
  `c < u₁` close to `u₁`, hence `u ≥ u₁`;
* `a = 0`: `u` is constant.
Together with `fixed_in_phase` / `fixed_out_of_phase`: with a fixed amplitude, a line reaches the target from
within `u₁` if it is in phase, and never from beyond `u₁`. The proofs use the barrier lemmas `flow_ge_of_pos` and
`flow_neg_of_odd` of `ResolutionTheory.Flow`.
-/

section Barrier

open Real Set Filter Topology

/-- **Barrier, positive side.** If `u' = κ a s'(u)` with `κ > 0` and any real `a`, and the line starts beyond the
  first ripple, `u₁ < u(0)`, then `u(t) ≥ u₁` for all `t ≥ 0`. -/
theorem fixed_amp_barrier_pos (κ a u₁ : ℝ) (hκ : 0 < κ)
    (hu₁ : u₁ ∈ Ioo π (2 * π)) (hneg : ∀ v ∈ Ioo 0 u₁, dsinc v < 0)
    (hpos : ∀ v ∈ Ioo u₁ (2 * π), 0 < dsinc v) (u : ℝ → ℝ)
    (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * a * dsinc (u t)) t) (h0 : u₁ < u 0) :
    ∀ t, 0 ≤ t → u₁ ≤ u t := by
  intro t ht
  rcases lt_trichotomy a 0 with ha | ha | ha
  · -- out of phase: the field points outward just below `u₁`
    refine le_of_forall_pos_lt_add (fun η hη => ?_)
    have hu₁pos : 0 < u₁ := by linarith [hu₁.1, Real.pi_pos]
    set e := min η u₁ / 2 with he
    have he0 : 0 < e := by positivity
    have he1 : e < u₁ := by have := min_le_right η u₁; linarith
    have heη : e < η := by have := min_le_left η u₁; linarith
    have hF : 0 < κ * a * dsinc (u₁ - e) := by
      have := hneg (u₁ - e) ⟨by linarith, by linarith⟩
      have : κ * a < 0 := mul_neg_of_pos_of_neg hκ ha
      nlinarith
    have := flow_ge_of_pos (fun v => κ * a * dsinc v) u hu (u₁ - e) (by linarith) hF t ht
    linarith
  · -- zero amplitude: `u` is constant
    subst ha
    have hconst := constant_of_has_deriv_right_zero (f := u) (a := 0) (b := t)
      (fun x hx => (hu x hx.1).continuousAt.continuousWithinAt)
      (fun x hx => by simpa using (hu x hx.1).hasDerivWithinAt) t ⟨ht, le_rfl⟩
    rw [hconst]; exact h0.le
  · -- in phase: the field points outward just above `u₁`
    set c := (u₁ + min (u 0) (2 * π)) / 2 with hc
    have hm1 : u₁ < min (u 0) (2 * π) := lt_min h0 hu₁.2
    have hm2 := min_le_left (u 0) (2 * π)
    have hm3 := min_le_right (u 0) (2 * π)
    have hF : 0 < κ * a * dsinc c := by
      have := hpos c ⟨by linarith, by linarith⟩
      have : 0 < κ * a := mul_pos hκ ha
      positivity
    have := flow_ge_of_pos (fun v => κ * a * dsinc v) u hu c (by linarith) hF t ht
    linarith

/-- **Barrier, both sides.** For any fixed amplitude, a line that starts beyond the first ripple, `|u(0)| > u₁`,
  stays at least `u₁` from the target: `|u(t)| ≥ u₁` for all `t ≥ 0`. -/
theorem fixed_amp_barrier (κ a u₁ : ℝ) (hκ : 0 < κ)
    (hu₁ : u₁ ∈ Ioo π (2 * π)) (hneg : ∀ v ∈ Ioo 0 u₁, dsinc v < 0)
    (hpos : ∀ v ∈ Ioo u₁ (2 * π), 0 < dsinc v) (u : ℝ → ℝ)
    (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * a * dsinc (u t)) t) (h0 : u₁ < |u 0|) :
    ∀ t, 0 ≤ t → u₁ ≤ |u t| := by
  -- u(0) > 0: apply `fixed_amp_barrier_pos`; u(0) < 0: apply it to -u (the field is odd).
  intro t ht
  rcases lt_or_gt_of_ne (show u 0 ≠ 0 by
    intro h; rw [h, abs_zero] at h0; linarith [hu₁.1, Real.pi_pos]) with hn | hp
  · have hw := flow_neg_of_odd (fun v => κ * a * dsinc v)
      (fun x => by simp only [dsinc_odd]; ring) u hu
    have h0' : u₁ < -u 0 := by rwa [abs_of_neg hn] at h0
    have := fixed_amp_barrier_pos κ a u₁ hκ hu₁ hneg hpos (fun t => -u t) hw h0' t ht
    exact this.trans (neg_le_abs _)
  · have h0' : u₁ < u 0 := by rwa [abs_of_pos hp] at h0
    exact (fixed_amp_barrier_pos κ a u₁ hκ hu₁ hneg hpos u hu h0' t ht).trans (le_abs_self _)

/-- **Proposition 2(b)(iii), consequence.** With a fixed amplitude, a line that starts beyond the first side lobe never reaches the target. -/
theorem fixed_amp_no_reach (κ a u₁ : ℝ) (hκ : 0 < κ)
    (hu₁ : u₁ ∈ Ioo π (2 * π)) (hneg : ∀ v ∈ Ioo 0 u₁, dsinc v < 0)
    (hpos : ∀ v ∈ Ioo u₁ (2 * π), 0 < dsinc v) (u : ℝ → ℝ)
    (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * a * dsinc (u t)) t) (h0 : u₁ < |u 0|) :
    ¬ Tendsto u atTop (𝓝 0) := by
  intro hlim
  have hu₁pos : 0 < u₁ := by linarith [hu₁.1, Real.pi_pos]
  have h1 : ∀ᶠ t in atTop, |u t| < u₁ := by
    have := hlim.abs
    rw [abs_zero] at this
    exact this.eventually (gt_mem_nhds hu₁pos)
  obtain ⟨t, ht1, ht2⟩ := (h1.and (eventually_ge_atTop 0)).exists
  exact absurd (fixed_amp_barrier κ a u₁ hκ hu₁ hneg hpos u hu h0 t ht2) (not_le.mpr ht1)

/-- **Concrete form** (as stated in the paper): there is a first ripple `u₁ ∈ (4.49, 4.50)` such that for every
  `κ > 0` and every fixed amplitude `a`, any solution of `u' = κ a s'(u)` starting with `|u(0)| > u₁` satisfies
  `|u(t)| ≥ u₁` for all `t ≥ 0`. -/
theorem fixed_amp_barrier_concrete :
    ∃ u₁ ∈ Ioo (4.49 : ℝ) 4.50, dsinc u₁ = 0 ∧
      ∀ (κ a : ℝ), 0 < κ → ∀ (u : ℝ → ℝ),
        (∀ t, 0 ≤ t → HasDerivAt u (κ * a * dsinc (u t)) t) → u₁ < |u 0| →
          ∀ t, 0 ≤ t → u₁ ≤ |u t| := by
  obtain ⟨u₁, hI, hz, hneg, hpos⟩ := first_stall_exists
  have p1 := Real.pi_gt_d6
  have p2 := Real.pi_lt_d6
  refine ⟨u₁, hI, hz, fun κ a hκ u hu h0 => ?_⟩
  have hu₁ : u₁ ∈ Ioo π (2 * π) := ⟨by linarith [hI.1], by linarith [hI.2]⟩
  exact fixed_amp_barrier κ a u₁ hκ hu₁ hneg hpos u hu h0

end Barrier

/-! ## Grid corollary

# Corollary 3 (grid condition)

Balanced ternary: with digits `t_j ∈ {-1, 0, 1}`, the sums `Σ_{j<k} t_j 3^j` are exactly the integers in
`[-(3^k - 1)/2, (3^k - 1)/2]`. A ternary encoding with prefactors `(g, 3g, …, 3^{k-1} g)` therefore
produces every line `m·g` with `|m| ≤ (3^k - 1)/2`, and any frequency in that band is within `g/2` of a
line.
-/

section Grid

open Real

/-- Digit vectors. -/
abbrev Digits (k : ℕ) := Fin k → {z : ℤ // z = -1 ∨ z = 0 ∨ z = 1}

def ternaryValue {k : ℕ} (t : Digits k) : ℤ := ∑ j : Fin k, (t j).1 * 3 ^ (j : ℕ)

lemma ternaryValue_succ {k : ℕ} (t : Digits (k + 1)) :
    ternaryValue t = (t 0).1 + 3 * ternaryValue (fun j : Fin k => t j.succ) := by
  unfold ternaryValue
  rw [Fin.sum_univ_succ, Finset.mul_sum]
  simp only [Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ]
  congr 1
  refine Finset.sum_congr rfl (fun j _ => ?_)
  ring

lemma ternaryValue_zero (t : Digits 0) : ternaryValue t = 0 := by
  simp [ternaryValue]

lemma odd_three_pow (k : ℕ) : (3 : ℤ) ^ k % 2 = 1 := by
  have : Odd ((3 : ℤ) ^ k) := Odd.pow (by decide)
  exact Int.odd_iff.mp this

/-- **Balanced ternary covers the band.** -/
theorem balanced_ternary_surj (k : ℕ) (m : ℤ) (hm : 2 * |m| ≤ 3 ^ k - 1) :
    ∃ t : Digits k, ternaryValue t = m := by
  induction k generalizing m with
  | zero =>
    refine ⟨Fin.elim0, ?_⟩
    rw [ternaryValue_zero]
    simp at hm
    have := abs_nonneg m
    have : |m| = 0 := by linarith
    exact (abs_eq_zero.mp this).symm
  | succ k ih =>
    set q := (m + 1) / 3 with hq
    set r := m - 3 * q with hr
    have hP := odd_three_pow k
    have hpow : (3 : ℤ) ^ (k + 1) = 3 * 3 ^ k := by ring
    rw [hpow] at hm
    have hm1 := le_abs_self m
    have hm2 := neg_abs_le m
    have hrd : r = -1 ∨ r = 0 ∨ r = 1 := by omega
    have hq' : 2 * |q| ≤ 3 ^ k - 1 := by
      generalize hPdef : (3 : ℤ) ^ k = P at *
      rcases abs_cases q with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] <;> omega
    obtain ⟨t, ht⟩ := ih q hq'
    refine ⟨Fin.cons ⟨r, hrd⟩ t, ?_⟩
    rw [ternaryValue_succ]
    simp only [Fin.cons_zero, Fin.cons_succ]
    rw [show (fun j : Fin k => t j) = t from rfl, ht, hr]
    ring

theorem balanced_ternary_bound {k : ℕ} (t : Digits k) : 2 * |ternaryValue t| ≤ 3 ^ k - 1 := by
  induction k with
  | zero => simp [ternaryValue_zero]
  | succ k ih =>
    rw [ternaryValue_succ]
    have h1 := ih (fun j : Fin k => t j.succ)
    have h0 : |(t 0).1| ≤ 1 := by
      rcases (t 0).2 with h | h | h <;> rw [h] <;> norm_num
    have := abs_add_le (t 0).1 (3 * ternaryValue (fun j : Fin k => t j.succ))
    rw [abs_mul, abs_of_pos (by norm_num : (0:ℤ) < 3)] at this
    rw [pow_succ]
    linarith

/-- **Grid corollary.** For spacing `g > 0` and a frequency `ω` with `|ω| ≤ g (3^k - 1)/2`, some ternary
  line `g · ternaryValue t` lies within `g/2` of `ω`. -/
theorem grid_cover (k : ℕ) (g ω : ℝ) (hg : 0 < g) (hω : 2 * |ω| ≤ g * (3 ^ k - 1)) :
    ∃ t : Digits k, |ω - g * (ternaryValue t : ℝ)| ≤ g / 2 := by
  set x := ω / g with hx
  set m := round x with hm
  have hxb : 2 * |x| ≤ 3 ^ k - 1 := by
    rw [hx, abs_div, abs_of_pos hg]
    rw [mul_div_assoc', div_le_iff₀ hg]
    linarith
  have hr := abs_sub_round x
  have hmR : 2 * |(m : ℝ)| ≤ 3 ^ k := by
    have := abs_sub_abs_le_abs_sub (m : ℝ) x
    rw [abs_sub_comm] at this
    linarith
  have hmZ : 2 * |m| ≤ 3 ^ k := by
    have e : ((2 * |m| : ℤ) : ℝ) ≤ ((3 ^ k : ℤ) : ℝ) := by push_cast; exact hmR
    exact_mod_cast e
  have hP := odd_three_pow k
  have hm' : 2 * |m| ≤ 3 ^ k - 1 := by
    generalize hPdef : (3 : ℤ) ^ k = P at *
    omega
  obtain ⟨t, ht⟩ := balanced_ternary_surj k m hm'
  refine ⟨t, ?_⟩
  rw [ht]
  have e : ω - g * (m : ℝ) = g * (x - m) := by rw [hx]; field_simp
  rw [e, abs_mul, abs_of_pos hg]
  nlinarith

/-- **Grid corollary, in steps.** On the window `[-T, T]` one step is `π/T`. If `g < 2π/T`, every target
  frequency in the band starts inside the best-response basin `|u| < π` of some line. -/
theorem grid_in_basin (k : ℕ) (g ω T : ℝ) (hg : 0 < g) (hT : 0 < T) (hgT : g * T < 2 * π)
    (hω : 2 * |ω| ≤ g * (3 ^ k - 1)) :
    ∃ t : Digits k, |(ω - g * (ternaryValue t : ℝ)) * T| < π := by
  obtain ⟨t, ht⟩ := grid_cover k g ω hg hω
  refine ⟨t, ?_⟩
  rw [abs_mul, abs_of_pos hT]
  nlinarith

/-- **Grid corollary (a), general grid.** If some initial line `λ` is within `g/2` of `ω` and `g/2 < π/T`,
  then `ω` starts inside the best-response basin of `λ`. -/
theorem grid_basin_general (g ω lam T : ℝ) (hT : 0 < T) (hgT : g * T < 2 * π)
    (hclose : |ω - lam| ≤ g / 2) :
    |(ω - lam) * T| < π := by
  rw [abs_mul, abs_of_pos hT]
  nlinarith

/-- **Grid corollary (c), real band.** With spacing `g > 0`, if `2N + 1 ≤ 3^k` and `|ω| ≤ N g`, some
  ternary line is within `g/2`. -/
theorem gates_suffice_real (k : ℕ) (N g ω : ℝ) (hg : 0 < g) (hk : 2 * N + 1 ≤ 3 ^ k)
    (hω : |ω| ≤ N * g) :
    ∃ t : Digits k, |ω - g * (ternaryValue t : ℝ)| ≤ g / 2 := by
  apply grid_cover k g ω hg
  nlinarith

/-- Gate count: `k = ⌈log₃(2N + 1)⌉` gates suffice for the integer band `|m| ≤ N`. -/
theorem gates_suffice (N k : ℕ) (hk : 2 * N + 1 ≤ 3 ^ k) (m : ℤ) (hm : |m| ≤ N) :
    ∃ t : Digits k, ternaryValue t = m := by
  apply balanced_ternary_surj
  have : (2 * N + 1 : ℤ) ≤ 3 ^ k := by exact_mod_cast hk
  linarith

end Grid

/-! ## Prefactor gradient, loss split, digit uniqueness, placement

* prefactor derivative of a finite trigonometric sum (Setting, eq. dalpha);
* loss split into target-driven and self terms (Setting, eq. loss);
* fixed-amplitude direction for negative gaps (Proposition 2(b));
* uniqueness of balanced-ternary digits (exact split of the gradient into line pulls);
* placement of several lines by shared prefactors (several lines: levers and placement);
* algebra of the own pull and the pulls of other lines (eq. mixing).
-/

section GradientAndPlacement

open Real Set Filter Topology MeasureTheory intervalIntegral

/-- **Prefactor derivative.** If `f(x) = Σ_t c_t exp(i (t·α) x)` with integer digit vectors `t`, then
  `∂f/∂α_j = i x Σ_t t_j c_t exp(i (t·α) x)`. -/
theorem prefactor_deriv {E : ℕ} (S : Finset (Fin E → ℤ)) (c : (Fin E → ℤ) → ℂ) (α : Fin E → ℝ) (x : ℝ)
    (j : Fin E) :
    HasDerivAt
      (fun a : ℝ => ∑ t ∈ S, c t *
        Complex.exp (Complex.I * ((∑ k, ((t k : ℤ) : ℝ) * Function.update α j a k : ℝ) : ℂ) * x))
      (Complex.I * x * ∑ t ∈ S, (((t j : ℤ) : ℂ) * c t *
        Complex.exp (Complex.I * ((∑ k, ((t k : ℤ) : ℝ) * α k : ℝ) : ℂ) * x)))
      (α j) := by
  rw [Finset.mul_sum]
  refine HasDerivAt.fun_sum fun t _ => ?_
  have hg : HasDerivAt (fun a : ℝ => ∑ k, ((t k : ℤ) : ℝ) * Function.update α j a k)
      ((t j : ℤ) : ℝ) (α j) := by
    have : HasDerivAt (fun a : ℝ => ∑ k, ((t k : ℤ) : ℝ) * Function.update α j a k)
        (∑ k, ((t k : ℤ) : ℝ) * Pi.single (M := fun _ => ℝ) j (1:ℝ) k) (α j) :=
      HasDerivAt.fun_sum fun k _ =>
        HasDerivAt.const_mul _ ((hasDerivAt_pi.mp (hasDerivAt_update α j (α j))) k)
    simpa [Pi.single_apply] using this
  have hc := (hg.ofReal_comp).const_mul Complex.I |>.mul_const (x : ℂ) |>.cexp |>.const_mul (c t)
  simp only [Function.update_eq_self] at hc
  convert hc using 1
  push_cast
  ring

/-- **Loss split.** For `L(a) = (1/4T) ∫_{-T}^{T} (f(a,x) - h(x))² dx` with `f` continuously differentiable,
  `L'(a) = -(1/2T) ∫ h ∂_a f + (1/2T) ∫ f ∂_a f` (target-driven term plus self term). -/
theorem loss_split (T a : ℝ) (hT : 0 < T) (f : ℝ → ℝ → ℝ) (h : ℝ → ℝ)
    (hf : ContDiff ℝ 1 (Function.uncurry f)) (hh : Continuous h) :
    HasDerivAt (fun b => (1 / (4 * T)) * ∫ x in (-T)..T, (f b x - h x) ^ 2)
      (-(1 / (2 * T)) * (∫ x in (-T)..T, h x * deriv (fun b => f b x) a)
        + (1 / (2 * T)) * ∫ x in (-T)..T, f a x * deriv (fun b => f b x) a) a := by
  set D : ℝ → ℝ → ℝ := fun b x => fderiv ℝ (Function.uncurry f) (b, x) (1, 0) with hD
  have hfd : ∀ b x, HasDerivAt (fun b => f b x) (D b x) b := by
    intro b x
    have h1 : HasFDerivAt (Function.uncurry f) (fderiv ℝ (Function.uncurry f) (b, x)) (b, x) :=
      (hf.differentiable one_ne_zero _).hasFDerivAt
    have h2 : HasDerivAt (fun b' : ℝ => (b', x)) ((1 : ℝ), (0 : ℝ)) b :=
      (hasDerivAt_id b).prodMk (hasDerivAt_const b x)
    exact h1.comp_hasDerivAt b h2
  have hderiv : ∀ b x, deriv (fun b => f b x) b = D b x := fun b x => (hfd b x).deriv
  simp_rw [hderiv]
  have hfc : Continuous (Function.uncurry f) := hf.continuous
  have hDc : Continuous (Function.uncurry D) :=
    (hf.continuous_fderiv one_ne_zero).clm_apply continuous_const
  have hfc2 : ∀ b, Continuous (fun x => f b x) := fun b =>
    hfc.comp (continuous_const.prodMk continuous_id)
  have hDc2 : ∀ b, Continuous (fun x => D b x) := fun b =>
    hDc.comp (continuous_const.prodMk continuous_id)
  set G : ℝ × ℝ → ℝ := fun p => 2 * (f p.1 p.2 - h p.2) * D p.1 p.2 with hG
  have hGc : Continuous G := by
    have h1 : Continuous fun p : ℝ × ℝ => f p.1 p.2 := hfc
    have h2 : Continuous fun p : ℝ × ℝ => D p.1 p.2 := hDc
    exact (continuous_const.mul (h1.sub (hh.comp continuous_snd))).mul h2
  obtain ⟨C, hC⟩ := (isCompact_closedBall a 1 |>.prod
    (isCompact_Icc (a := -T) (b := T))).exists_bound_of_continuousOn hGc.continuousOn
  have key := intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume)
    (F := fun b x => (f b x - h x) ^ 2) (F' := fun b x => 2 * (f b x - h x) * D b x)
    (x₀ := a) (a := -T) (b := T) (bound := fun _ => C) (s := Metric.ball a 1)
    (Metric.ball_mem_nhds a one_pos)
    (Filter.Eventually.of_forall fun b => (((hfc2 b).sub hh).pow 2).aestronglyMeasurable)
    ((((hfc2 a).sub hh).pow 2).intervalIntegrable _ _)
    ((continuous_const.mul ((hfc2 a).sub hh)).mul (hDc2 a)).aestronglyMeasurable
    (Filter.Eventually.of_forall fun x hx b hb => by
      have hx' : x ∈ Icc (-T) T := by
        rw [uIoc_of_le (by linarith)] at hx; exact ⟨hx.1.le, hx.2⟩
      exact hC (b, x) ⟨Metric.ball_subset_closedBall hb, hx'⟩)
    intervalIntegral.intervalIntegrable_const
    (Filter.Eventually.of_forall fun x _ b _ => by
      have := ((hfd b x).sub_const (h x)).pow 2
      convert this using 1
      simp)
  have hd := key.2.const_mul (1 / (4 * T))
  convert hd using 1
  have i1 : IntervalIntegrable (fun x => h x * D a x) volume (-T) T :=
    (hh.mul (hDc2 a)).intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun x => f a x * D a x) volume (-T) T :=
    ((hfc2 a).mul (hDc2 a)).intervalIntegrable _ _
  have e : (fun x => 2 * (f a x - h x) * D a x) = fun x => 2 * (f a x * D a x - h x * D a x) := by
    funext x; ring
  rw [e, intervalIntegral.integral_const_mul, intervalIntegral.integral_sub i2 i1]
  field_simp
  ring

/-- **Fixed amplitude, negative gaps.** On `-u₁ < u < 0`, `∂_u ℓ = -2 a s'(u)` is negative for `a > 0`
  (descent increases `u`, toward the target) and positive for `a < 0`. -/
theorem lineLoss_fixed_amp_sign_neg (c : ℂ) (u u₁ : ℝ) (hu : u ∈ Ioo (-u₁) 0)
    (hneg : ∀ v ∈ Ioo 0 u₁, dsinc v < 0) :
    HasDerivAt (fun v => lineLoss v c) (-2 * c.re * dsinc u) u ∧
      (0 < c.re → -2 * c.re * dsinc u < 0) ∧ (c.re < 0 → 0 < -2 * c.re * dsinc u) := by
  have hd := hneg (-u) ⟨by linarith [hu.2], by linarith [hu.1]⟩
  rw [dsinc_odd] at hd
  refine ⟨?_, fun h => by nlinarith, fun h => by nlinarith⟩
  have := (((hasDerivAt_sinc u).const_mul (2 * c.re)).const_sub (Complex.normSq c)).add_const 1
  convert this using 1
  ring

/-- **Balanced-ternary digits are unique:** each line `m g` of a ternary grid comes from exactly one digit
  pattern. -/
theorem balanced_ternary_inj {k : ℕ} (t t' : Digits k) (h : ternaryValue t = ternaryValue t') : t = t' := by
  induction k with
  | zero => funext j; exact j.elim0
  | succ k ih =>
    rw [ternaryValue_succ, ternaryValue_succ t'] at h
    have h0 := (t 0).2
    have h0' := (t' 0).2
    have e0 : (t 0).1 = (t' 0).1 := by omega
    have e1 : ternaryValue (fun j : Fin k => t j.succ) = ternaryValue (fun j : Fin k => t' j.succ) := by
      omega
    have := ih _ _ e1
    funext j
    refine Fin.cases ?_ (fun i => ?_) j
    · exact Subtype.ext e0
    · exact congrFun this i

/-- **Placement.** Lines with digit matrix `P` move by `P Δα`; the offsets `δ` can all be removed exactly iff
  `δ` lies in the range of `P`. -/
theorem placement_iff {m E : ℕ} (P : Matrix (Fin m) (Fin E) ℝ) (δ : Fin m → ℝ) :
    (∃ Δ : Fin E → ℝ, P.mulVec Δ = δ) ↔ δ ∈ LinearMap.range P.mulVecLin := by
  simp [LinearMap.mem_range]

/-- **Placement, all offsets.** Every offset vector can be removed exactly iff `rank P = m`; this needs `m ≤ E`. -/
theorem placement_all_iff_rank {m E : ℕ} (P : Matrix (Fin m) (Fin E) ℝ) :
    (∀ δ : Fin m → ℝ, ∃ Δ : Fin E → ℝ, P.mulVec Δ = δ) ↔ P.rank = m := by
  rw [Matrix.rank]
  constructor
  · intro h
    have : LinearMap.range P.mulVecLin = ⊤ := by
      rw [LinearMap.range_eq_top]; intro δ; simpa using h δ
    rw [this, finrank_top]; simp
  · intro h δ
    have : LinearMap.range P.mulVecLin = ⊤ := by
      apply Submodule.eq_top_of_finrank_eq; simpa using h
    have hδ : δ ∈ LinearMap.range P.mulVecLin := this ▸ Submodule.mem_top
    simpa using hδ

theorem placement_rank_le {m E : ℕ} (P : Matrix (Fin m) (Fin E) ℝ) (h : P.rank = m) : m ≤ E := by
  simpa [h] using P.rank_le_width

/-- **Own pull and pulls of other lines.** If `∂L/∂α_j = Σ_{t∈S} t_j F_t`, the velocity `-t_i · ∇L` of line
  `t_i ∈ S` splits into its own pull and the pulls of the other lines. -/
theorem mixing_identity {E : ℕ} (S : Finset (Fin E → ℝ)) (F : (Fin E → ℝ) → ℝ) (ti : Fin E → ℝ) (hti : ti ∈ S) :
    -(∑ j, ti j * ∑ t ∈ S, t j * F t)
      = -(∑ j, ti j ^ 2) * F ti - ∑ t ∈ S.erase ti, (∑ j, ti j * t j) * F t := by
  have : (∑ j, ti j * ∑ t ∈ S, t j * F t) = ∑ t ∈ S, (∑ j, ti j * t j) * F t := by
    simp_rw [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  rw [this, ← Finset.add_sum_erase S _ hti]
  simp_rw [sq]
  ring

end GradientAndPlacement

/-! ## Gradient through the line frequencies

The coefficients of the model do not depend on the prefactors, so the loss depends on `α` only through the
frequencies `ν_t = t · α` of its lines: `L(α) = Λ(ν(α))`, with `Λ` the loss as a function of the line positions
(one coordinate per line of positive frequency; its mirror line moves with it). `linePull S Λ α t` is
`F_t = ∂Λ/∂ν_t`, the rate at which the loss changes when line `t` alone is moved.
Chain rule: `∂L/∂α_j = Σ_t t_j F_t`. Velocity split (eq. mixing): `-t_i · ∇L` is the own pull of line `t_i`
plus the pulls of the other lines.
-/

section LineGradient

open Classical

/-- Frequencies `ν_t = t · α` of the lines `t ∈ S`. -/
def lineFreqs {E : ℕ} (S : Finset (Fin E → ℝ)) (α : Fin E → ℝ) : S → ℝ :=
  fun t => ∑ k, t.1 k * α k

/-- `F_t = ∂Λ/∂ν_t` at `ν(α)`; zero for `t ∉ S`. -/
def linePull {E : ℕ} (S : Finset (Fin E → ℝ)) (Λ : (S → ℝ) → ℝ) (α : Fin E → ℝ) (t : Fin E → ℝ) : ℝ :=
  if h : t ∈ S then fderiv ℝ Λ (lineFreqs S α) (Pi.single (⟨t, h⟩ : S) 1) else 0

/-- **Chain rule through the lines.** `∂/∂α_j Λ(ν(α)) = Σ_{t∈S} t_j F_t`. -/
theorem prefactor_chain_rule {E : ℕ} (S : Finset (Fin E → ℝ)) (Λ : (S → ℝ) → ℝ) (α : Fin E → ℝ) (j : Fin E)
    (hΛ : DifferentiableAt ℝ Λ (lineFreqs S α)) :
    HasDerivAt (fun a : ℝ => Λ (lineFreqs S (Function.update α j a)))
      (∑ t ∈ S, t j * linePull S Λ α t) (α j) := by
  have hg : HasDerivAt (fun a : ℝ => lineFreqs S (Function.update α j a)) (fun t : S => t.1 j) (α j) := by
    rw [hasDerivAt_pi]
    intro t
    have : HasDerivAt (fun a : ℝ => ∑ k, t.1 k * Function.update α j a k)
        (∑ k, t.1 k * Pi.single (M := fun _ => ℝ) j (1:ℝ) k) (α j) :=
      HasDerivAt.fun_sum fun k _ =>
        HasDerivAt.const_mul _ ((hasDerivAt_pi.mp (hasDerivAt_update α j (α j))) k)
    simpa [Pi.single_apply, lineFreqs] using this
  have hΛ' : HasFDerivAt Λ (fderiv ℝ Λ (lineFreqs S α)) (lineFreqs S (Function.update α j (α j))) := by
    simpa using hΛ.hasFDerivAt
  convert hΛ'.comp_hasDerivAt (α j) hg using 1
  have hv : (fun t : S => t.1 j) = ∑ t : S, (t.1 j) • (Pi.single (M := fun _ : S => ℝ) t (1:ℝ)) := by
    ext s; simp [Finset.sum_apply, Pi.single_apply]
  rw [hv, map_sum]
  simp only [map_smul, smul_eq_mul]
  rw [← Finset.sum_coe_sort S]
  refine Finset.sum_congr rfl fun t _ => ?_
  simp [linePull, t.2]

/-- **Velocity split (eq. mixing).** The velocity `-t_i · ∇L` of line `t_i ∈ S` under gradient descent is its
  own pull `-|t_i|² F_{t_i}` plus the pulls `-(t_i · t) F_t` of the other lines. -/
theorem velocity_split {E : ℕ} (S : Finset (Fin E → ℝ)) (Λ : (S → ℝ) → ℝ) (α : Fin E → ℝ)
    (hΛ : DifferentiableAt ℝ Λ (lineFreqs S α)) (ti : Fin E → ℝ) (hti : ti ∈ S) :
    -(∑ j, ti j * deriv (fun a : ℝ => Λ (lineFreqs S (Function.update α j a))) (α j))
      = -(∑ j, ti j ^ 2) * linePull S Λ α ti
        - ∑ t ∈ S.erase ti, (∑ j, ti j * t j) * linePull S Λ α t := by
  simp_rw [fun j => (prefactor_chain_rule S Λ α j hΛ).deriv]
  exact mixing_identity S (linePull S Λ α) ti hti

end LineGradient

/-! ## Real lines: mirror lines, the constant term, and the isolated-line results

The isolated-line results above (`br_basin`, `fixed_in_phase`, `fixed_amp_barrier`) are for a single complex line
`c e^{iνx}` against `e^{iωx}`. A real model has the line together with its mirror `e^{-iνx}`, and the target has
its mirror `e^{-iωx}`; the circuit also has a constant term. Here the model is the real line
`d + A cos(νx + φ)` and the target is `cos(ωx + ψ)` (unit amplitude; a target amplitude `H > 0` rescales `A` and `d`
by `1/H`). Write `Ω = ωT` for the target's distance from zero frequency (in units of `T`; `Ω/π` steps) and
`u = (ω - ν)T` for the gap, as before.

The loss is the complex-line loss plus terms in `s((ω+ν)T) = s(2Ω - u)`, `s(2νT) = s(2Ω - 2u)` and `s(νT) = s(Ω - u)`,
whose slopes are bounded by `g(z) = (z + 1)/z²` (`abs_dsinc_le_far'`). Every isolated-line statement therefore holds
for the real line up to a perturbation of the vector field of explicit size `O(1/Ω)`:
* `fixedFieldReal_sub_le`: fixed coefficients, the field is `cos(φ-ψ) s'(u)` up to `deltaFixed Ω A d`;
* `real_fixed_direction`, `real_fixed_in_phase`, `real_fixed_barrier`: part (b) for real lines; the barrier is
  not at a fixed distance but between two points `p < q` around the first ripple, which depend on the phases;
* `real_br_reach`, `real_br_reach_far`: part (a) for real lines, exact: a line with best-response coefficients
  that starts within half a step of a target at least one step from zero frequency reaches it. The proof factors
  the field through two numerators `N±` and needs their sign on half a step (`SignCond`). `signCond_of_ge` proves it
  for `Ω ≥ 6π`; for `π ≤ Ω ≤ 6π` it is verified by rigorous interval arithmetic outside Lean (script
  `certify_signcond.py` in the supplementary material), in the form of the hypotheses of `signCond_of_parts`
  with `r = π/5`.
The trapping lemma `flow_trap` is used for the fixed-coefficient in-phase statement, whose perturbed field need not
vanish exactly at the target.
-/

section RealLine

open Real Set Filter Topology MeasureTheory intervalIntegral

/-! ### Pointwise facts about `s` and `s'` -/

/-- `|s(z)| < 1` for `z ≠ 0`. (Proof idea: `|sin z| < |z|` for `z ≠ 0`.) -/
theorem abs_sinc_lt_one {z : ℝ} (hz : z ≠ 0) : |sinc z| < 1 := by
  rw [sinc_of_ne hz, abs_div, div_lt_one (abs_pos.mpr hz)]
  exact Real.abs_sin_lt_abs hz

/-- `|s'(z)| ≤ 1/2`. (Proof idea: `s'(z) = -∫₀¹ t sin(tz) dt` (`dsinc_eq_integral`) and `∫₀¹ t dt = 1/2`.) -/
theorem abs_dsinc_le_half (z : ℝ) : |dsinc z| ≤ 1 / 2 := by
  rw [dsinc_eq_integral, abs_neg, ← Real.norm_eq_abs]
  have hb : ∫ t in (0:ℝ)..1, t = 1 / 2 := by rw [integral_id]; norm_num
  rw [← hb]
  apply intervalIntegral.norm_integral_le_of_norm_le (by norm_num)
  · refine Filter.Eventually.of_forall (fun t ht => ?_)
    have ht0 : 0 ≤ t := ht.1.le
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg ht0]
    have := Real.abs_sin_le_one (t * z)
    nlinarith
  · apply Continuous.intervalIntegrable; fun_prop

/-- Far-field bound with leading constant one: `|s'(z)| ≤ (|z| + 1)/z²` for `z ≠ 0`.
  (Proof idea: `s'(z) = (z cos z - sin z)/z²` and `|z cos z - sin z| ≤ |z| + 1`.) -/
theorem abs_dsinc_le_far' {z : ℝ} (hz : z ≠ 0) : |dsinc z| ≤ (|z| + 1) / z ^ 2 := by
  have hz2 : 0 < z ^ 2 := lt_of_le_of_ne (sq_nonneg z) (Ne.symm (pow_ne_zero 2 hz))
  rw [dsinc_of_ne hz, abs_div, abs_of_pos hz2]
  apply div_le_div_of_nonneg_right _ hz2.le
  calc |z * Real.cos z - Real.sin z| ≤ |z * Real.cos z| + |Real.sin z| := abs_sub _ _
    _ ≤ |z| + 1 := by
        rw [abs_mul]
        have h1 := Real.abs_cos_le_one z
        have h2 := Real.abs_sin_le_one z
        nlinarith [abs_nonneg z, mul_le_mul_of_nonneg_left h1 (abs_nonneg z)]

/-- `g(z) = (z + 1)/z²`, the far-field bound on `|s'|` for `z > 0`. -/
def gFar (z : ℝ) : ℝ := (z + 1) / z ^ 2

lemma gFar_pos {z : ℝ} (hz : 0 < z) : 0 < gFar z := by
  unfold gFar
  exact div_pos (by linarith) (pow_pos hz 2)

/-- `g` is decreasing on `(0, ∞)`. -/
lemma gFar_antitoneOn : AntitoneOn gFar (Ioi 0) := by
  intro a ha b hb hab
  have ha' : 0 < a := ha
  have hb' : 0 < b := hb
  unfold gFar
  rw [div_le_div_iff₀ (pow_pos hb' 2) (pow_pos ha' 2)]
  nlinarith [mul_nonneg (sub_nonneg.mpr hab) (add_pos ha' hb').le,
    mul_nonneg (sub_nonneg.mpr hab) (mul_pos ha' hb').le]

/-- For `z ≥ z₀ > 0`, `|s'(z)| ≤ g(z₀)`. -/
lemma abs_dsinc_le_gFar {z z₀ : ℝ} (hz₀ : 0 < z₀) (hz : z₀ ≤ z) : |dsinc z| ≤ gFar z₀ := by
  have hz0 : 0 < z := lt_of_lt_of_le hz₀ hz
  calc |dsinc z| ≤ (|z| + 1) / z ^ 2 := abs_dsinc_le_far' hz0.ne'
    _ = gFar z := by rw [abs_of_pos hz0]; rfl
    _ ≤ gFar z₀ := gFar_antitoneOn (Set.mem_Ioi.mpr hz₀) (Set.mem_Ioi.mpr hz0) hz

/-- For `z ≥ z₀ > 0`, `|s(z)| ≤ 1/z₀`. -/
lemma abs_sinc_le_inv_of_le {z z₀ : ℝ} (hz₀ : 0 < z₀) (hz : z₀ ≤ z) : |sinc z| ≤ 1 / z₀ := by
  have hz0 : 0 < z := lt_of_lt_of_le hz₀ hz
  calc |sinc z| ≤ 1 / |z| := abs_sinc_le_inv z hz0.ne'
    _ = 1 / z := by rw [abs_of_pos hz0]
    _ ≤ 1 / z₀ := one_div_le_one_div_of_le hz₀ hz

/-! ### The real line with fixed coefficients -/

/-- Closed-form loss of the real line `d + A cos(νx + φ)` against the target `cos(ωx + ψ)` on `[-T, T]`, as a
  function of `Ω = ωT` and the gap `u = (ω - ν)T` (so `νT = Ω - u`, `(ω + ν)T = 2Ω - u`, `2νT = 2Ω - 2u`). -/
def realLoss (Ω ψ A φ d u : ℝ) : ℝ :=
  d ^ 2 + 2 * d * A * Real.cos φ * sinc (Ω - u) - 2 * d * Real.cos ψ * sinc Ω
    + A ^ 2 / 2 * (1 + Real.cos (2 * φ) * sinc (2 * Ω - 2 * u))
    - A * (Real.cos (φ - ψ) * sinc u + Real.cos (φ + ψ) * sinc (2 * Ω - u))
    + (1 + Real.cos (2 * ψ) * sinc (2 * Ω)) / 2

/-- The closed form is the window average of the squared error.
  (Proof idea: expand the square, use `cos a cos b = (cos(a-b) + cos(a+b))/2`, `cos² a = (1 + cos 2a)/2`, and
  `(1/2T) ∫_{-T}^{T} cos(mx + β) dx = cos β · s(mT)`, from `integral_cos_mul` and `integral_sin_mul`.) -/
theorem realLoss_eq_integral (T ω ν ψ A φ d : ℝ) (hT : 0 < T) :
    (1 / (2 * T)) * ∫ x in (-T)..T, (d + A * Real.cos (ν * x + φ) - Real.cos (ω * x + ψ)) ^ 2
      = realLoss (ω * T) ψ A φ d ((ω - ν) * T) := by
  have hT0 : T ≠ 0 := hT.ne'
  have icos : ∀ m β : ℝ, ∫ x in (-T)..T, Real.cos (m * x + β) = 2 * T * Real.cos β * sinc (m * T) := by
    intro m β
    simp_rw [Real.cos_add]
    rw [intervalIntegral.integral_sub (by apply Continuous.intervalIntegrable; fun_prop)
      (by apply Continuous.intervalIntegrable; fun_prop),
      intervalIntegral.integral_mul_const, intervalIntegral.integral_mul_const,
      integral_cos_mul T m hT, integral_sin_mul T m]
    ring
  have pt : ∀ x : ℝ, (d + A * Real.cos (ν * x + φ) - Real.cos (ω * x + ψ)) ^ 2 =
      (d ^ 2 + A ^ 2 / 2 + 1 / 2) + A ^ 2 / 2 * Real.cos ((2 * ν) * x + 2 * φ)
      + 1 / 2 * Real.cos ((2 * ω) * x + 2 * ψ) + 2 * d * A * Real.cos (ν * x + φ)
      - 2 * d * Real.cos (ω * x + ψ) - A * Real.cos ((ν - ω) * x + (φ - ψ))
      - A * Real.cos ((ν + ω) * x + (φ + ψ)) := by
    intro x
    have c1 : Real.cos ((2 * ν) * x + 2 * φ) = 2 * Real.cos (ν * x + φ) ^ 2 - 1 := by
      rw [← Real.cos_two_mul]; congr 1; ring
    have c2 : Real.cos ((2 * ω) * x + 2 * ψ) = 2 * Real.cos (ω * x + ψ) ^ 2 - 1 := by
      rw [← Real.cos_two_mul]; congr 1; ring
    have c3 : Real.cos ((ν - ω) * x + (φ - ψ)) = Real.cos (ν * x + φ) * Real.cos (ω * x + ψ)
        + Real.sin (ν * x + φ) * Real.sin (ω * x + ψ) := by
      rw [← Real.cos_sub]; congr 1; ring
    have c4 : Real.cos ((ν + ω) * x + (φ + ψ)) = Real.cos (ν * x + φ) * Real.cos (ω * x + ψ)
        - Real.sin (ν * x + φ) * Real.sin (ω * x + ψ) := by
      rw [← Real.cos_add]; congr 1; ring
    rw [c1, c2, c3, c4]
    ring
  simp_rw [pt]
  rw [intervalIntegral.integral_sub, intervalIntegral.integral_sub, intervalIntegral.integral_sub,
    intervalIntegral.integral_add, intervalIntegral.integral_add, intervalIntegral.integral_add,
    intervalIntegral.integral_const, intervalIntegral.integral_const_mul,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
    intervalIntegral.integral_const_mul, icos, icos, icos, icos, icos, icos]
  · rw [show 2 * ν * T = 2 * (ω * T) - 2 * ((ω - ν) * T) by ring,
      show 2 * ω * T = 2 * (ω * T) by ring,
      show ν * T = ω * T - (ω - ν) * T by ring,
      show (ν - ω) * T = -((ω - ν) * T) by ring, sinc_even,
      show (ν + ω) * T = 2 * (ω * T) - (ω - ν) * T by ring]
    unfold realLoss
    simp only [smul_eq_mul]
    field_simp
    ring
  all_goals (apply Continuous.intervalIntegrable; fun_prop)

/-- Vector field of the gap for a real line with fixed coefficients, divided by `T² A`: the complex-line field
  `cos(φ - ψ) s'(u)` plus the mirror terms and the constant term. -/
def fixedFieldReal (Ω ψ A φ d u : ℝ) : ℝ :=
  Real.cos (φ - ψ) * dsinc u - Real.cos (φ + ψ) * dsinc (2 * Ω - u)
    + A * Real.cos (2 * φ) * dsinc (2 * Ω - 2 * u) + 2 * d * Real.cos φ * dsinc (Ω - u)

/-- Chain rule for `v ↦ f(a - v)`. -/
lemma hasDerivAt_comp_sub_one (f f' : ℝ → ℝ) (hf : ∀ x, HasDerivAt f (f' x) x) (a u : ℝ) :
    HasDerivAt (fun v => f (a - v)) (-f' (a - u)) u := by
  have h := (hf (a - u)).comp u ((hasDerivAt_id' u).const_sub a)
  exact h.congr_deriv (by ring)

/-- Chain rule for `v ↦ f(a - k v)`. -/
lemma hasDerivAt_comp_sub_mul (f f' : ℝ → ℝ) (hf : ∀ x, HasDerivAt f (f' x) x) (a k u : ℝ) :
    HasDerivAt (fun v => f (a - k * v)) (-k * f' (a - k * u)) u := by
  have h := (hf (a - k * u)).comp u (((hasDerivAt_id' u).const_mul k).const_sub a)
  exact h.congr_deriv (by ring)

/-- `∂_u ℓ = -A · fixedFieldReal`. (Proof idea: `hasDerivAt_sinc` and the chain rule, term by term.) -/
theorem realLoss_hasDerivAt (Ω ψ A φ d u : ℝ) :
    HasDerivAt (realLoss Ω ψ A φ d) (-(A * fixedFieldReal Ω ψ A φ d u)) u := by
  have s1 := hasDerivAt_comp_sub_one sinc dsinc hasDerivAt_sinc Ω u
  have sb := hasDerivAt_comp_sub_one sinc dsinc hasDerivAt_sinc (2 * Ω) u
  have sc := hasDerivAt_comp_sub_mul sinc dsinc hasDerivAt_sinc (2 * Ω) 2 u
  have H := (((((s1.const_mul (2 * d * A * Real.cos φ)).const_add (d ^ 2)).sub_const
      (2 * d * Real.cos ψ * sinc Ω)).add
      (((sc.const_mul (Real.cos (2 * φ))).const_add 1).const_mul (A ^ 2 / 2))).sub
      ((((hasDerivAt_sinc u).const_mul (Real.cos (φ - ψ))).add
        (sb.const_mul (Real.cos (φ + ψ)))).const_mul A)).add_const
      ((1 + Real.cos (2 * ψ) * sinc (2 * Ω)) / 2)
  exact H.congr_deriv (by unfold fixedFieldReal; ring)

lemma continuous_fixedFieldReal (Ω ψ A φ d : ℝ) : Continuous (fixedFieldReal Ω ψ A φ d) := by
  have hd := continuous_dsinc
  unfold fixedFieldReal
  fun_prop

/-- Change of variables, fixed coefficients: if `ν' = -∂_ν ℓ`, then `u = (ω - ν)T` solves
  `u' = T² A · fixedFieldReal(u)`. -/
theorem real_fixed_flow_in_u (T ω ψ A φ d : ℝ) (ν : ℝ → ℝ)
    (hν : ∀ t, 0 ≤ t →
      HasDerivAt ν (-(deriv (fun μ => realLoss (ω * T) ψ A φ d ((ω - μ) * T)) (ν t))) t) :
    ∀ t, 0 ≤ t → HasDerivAt (fun t => (ω - ν t) * T)
      (T ^ 2 * A * fixedFieldReal (ω * T) ψ A φ d ((ω - ν t) * T)) t := by
  intro t ht
  have hd : ∀ μ : ℝ, HasDerivAt (fun μ => realLoss (ω * T) ψ A φ d ((ω - μ) * T))
      (T * A * fixedFieldReal (ω * T) ψ A φ d ((ω - μ) * T)) μ := by
    intro μ
    have hin : HasDerivAt (fun μ : ℝ => (ω - μ) * T) (-T) μ := by
      simpa using ((hasDerivAt_id μ).const_sub ω).mul_const T
    have := (realLoss_hasDerivAt (ω * T) ψ A φ d ((ω - μ) * T)).comp μ hin
    convert this using 1
    ring
  have h := ((hν t ht).const_sub ω).mul_const T
  rw [(hd (ν t)).deriv] at h
  convert h using 1
  ring

/-- Size of the mirror and constant terms of `fixedFieldReal` for `|u| ≤ 5`. -/
def deltaFixed (Ω A d : ℝ) : ℝ := gFar (2 * Ω - 5) + A * gFar (2 * Ω - 10) + 2 * |d| * gFar (Ω - 5)

lemma deltaFixed_pos (Ω A d : ℝ) (hA : 0 ≤ A) (hΩ : 5 < Ω) : 0 < deltaFixed Ω A d := by
  unfold deltaFixed
  have g1 := gFar_pos (show (0:ℝ) < 2 * Ω - 5 by linarith)
  have g2 := gFar_pos (show (0:ℝ) < 2 * Ω - 10 by linarith)
  have g3 := gFar_pos (show (0:ℝ) < Ω - 5 by linarith)
  have h2 := mul_nonneg hA g2.le
  have h3 := mul_nonneg (by positivity : (0:ℝ) ≤ 2 * |d|) g3.le
  linarith

/-- **Perturbation bound, fixed coefficients.** For `|u| ≤ 5` and `Ω > 5`, the real-line field differs from the
  complex-line field `cos(φ - ψ) s'(u)` by at most `deltaFixed Ω A d`.
  (Proof idea: `2Ω - u ≥ 2Ω - 5`, `2Ω - 2u ≥ 2Ω - 10`, `Ω - u ≥ Ω - 5`, all positive; `abs_dsinc_le_gFar`;
  `|cos| ≤ 1`.) -/
theorem fixedFieldReal_sub_le (Ω ψ A φ d u : ℝ) (hA : 0 ≤ A) (hΩ : 5 < Ω) (hu : |u| ≤ 5) :
    |fixedFieldReal Ω ψ A φ d u - Real.cos (φ - ψ) * dsinc u| ≤ deltaFixed Ω A d := by
  have hu' := abs_le.mp hu
  have b1 := abs_dsinc_le_gFar (by linarith : (0:ℝ) < 2 * Ω - 5) (by linarith : 2 * Ω - 5 ≤ 2 * Ω - u)
  have b2 := abs_dsinc_le_gFar (by linarith : (0:ℝ) < 2 * Ω - 10)
    (by linarith : 2 * Ω - 10 ≤ 2 * Ω - 2 * u)
  have b3 := abs_dsinc_le_gFar (by linarith : (0:ℝ) < Ω - 5) (by linarith : Ω - 5 ≤ Ω - u)
  have c1 := Real.abs_cos_le_one (φ + ψ)
  have c2 := Real.abs_cos_le_one (2 * φ)
  have c3 := Real.abs_cos_le_one φ
  have e : fixedFieldReal Ω ψ A φ d u - Real.cos (φ - ψ) * dsinc u =
      -(Real.cos (φ + ψ) * dsinc (2 * Ω - u)) + A * Real.cos (2 * φ) * dsinc (2 * Ω - 2 * u)
        + 2 * d * Real.cos φ * dsinc (Ω - u) := by
    simp only [fixedFieldReal]; ring
  have t1 : |Real.cos (φ + ψ) * dsinc (2 * Ω - u)| ≤ gFar (2 * Ω - 5) := by
    rw [abs_mul]
    nlinarith [mul_le_mul c1 b1 (abs_nonneg _) zero_le_one]
  have t2 : |A * Real.cos (2 * φ) * dsinc (2 * Ω - 2 * u)| ≤ A * gFar (2 * Ω - 10) := by
    rw [abs_mul, abs_mul, abs_of_nonneg hA]
    nlinarith [mul_le_mul_of_nonneg_left (mul_le_mul c2 b2 (abs_nonneg _) zero_le_one) hA]
  have t3 : |2 * d * Real.cos φ * dsinc (Ω - u)| ≤ 2 * |d| * gFar (Ω - 5) := by
    simp only [abs_mul, abs_two]
    nlinarith [mul_le_mul_of_nonneg_left (mul_le_mul c3 b3 (abs_nonneg _) zero_le_one)
      (by positivity : (0:ℝ) ≤ 2 * |d|)]
  rw [e]
  calc |-(Real.cos (φ + ψ) * dsinc (2 * Ω - u)) + A * Real.cos (2 * φ) * dsinc (2 * Ω - 2 * u)
        + 2 * d * Real.cos φ * dsinc (Ω - u)|
      ≤ |-(Real.cos (φ + ψ) * dsinc (2 * Ω - u))| + |A * Real.cos (2 * φ) * dsinc (2 * Ω - 2 * u)|
        + |2 * d * Real.cos φ * dsinc (Ω - u)| := abs_add_three _ _ _
    _ ≤ deltaFixed Ω A d := by rw [abs_neg]; unfold deltaFixed; linarith

/-- **(b) Direction, real line.** Where the complex-line field dominates the perturbation, the real-line field has
  its sign: the line starts toward the target exactly when it is in phase (for `0 < u < u₁`, where `s' < 0`). -/
theorem real_fixed_direction (Ω ψ A φ d u : ℝ) (hA : 0 ≤ A) (hΩ : 5 < Ω) (hu : |u| ≤ 5)
    (hgap : deltaFixed Ω A d < |Real.cos (φ - ψ)| * |dsinc u|) :
    (0 < Real.cos (φ - ψ) * dsinc u → 0 < fixedFieldReal Ω ψ A φ d u) ∧
      (Real.cos (φ - ψ) * dsinc u < 0 → fixedFieldReal Ω ψ A φ d u < 0) := by
  have hb := abs_le.mp (fixedFieldReal_sub_le Ω ψ A φ d u hA hΩ hu)
  rw [← abs_mul] at hgap
  constructor
  · intro hpos
    rw [abs_of_pos hpos] at hgap
    linarith [hb.1]
  · intro hneg
    rw [abs_of_neg hneg] at hgap
    linarith [hb.2]

/-! ### A trapping lemma for perturbed fields -/

/-- **Trapping.** If `F < 0` on `[ε, q]` and `F > 0` on `[-q, -ε]` (continuous there), a solution of `u' = F(u)`
  with `|u(0)| ≤ q` stays in `[-q, q]` and is eventually, and from then on, in `[-ε, ε]`.
  (Proof idea: `flow_le_of_neg` at `q`, `flow_ge_of_pos` at `-q`. If `u(0) > ε`, then while `u > ε` the field is
  `≤ -m < 0` on the compact `[ε, q]`, so `u` reaches `ε` at a finite first time `t₀`; from `t₀` on, `F(ε) < 0` and
  `F(-ε) > 0` keep it in `[-ε, ε]` (the barrier lemmas applied to `t ↦ u(t₀ + t)`). Symmetrically for `u(0) < -ε`;
  if `|u(0)| ≤ ε` take `t₀ = 0`.) -/
theorem flow_trap (F : ℝ → ℝ) (ε q : ℝ) (hε : 0 < ε) (hεq : ε < q)
    (hneg : ∀ v ∈ Icc ε q, F v < 0) (hpos : ∀ v ∈ Icc (-q) (-ε), 0 < F v)
    (hcont : ContinuousOn F (Icc ε q)) (hcont' : ContinuousOn F (Icc (-q) (-ε)))
    (u : ℝ → ℝ) (hu : ∀ t, 0 ≤ t → HasDerivAt u (F (u t)) t) (h0 : |u 0| ≤ q) :
    (∀ t, 0 ≤ t → |u t| ≤ q) ∧ ∃ t₀, 0 ≤ t₀ ∧ ∀ t, t₀ ≤ t → |u t| ≤ ε := by
  have hFq : F q < 0 := hneg q ⟨hεq.le, le_rfl⟩
  have hFmq : 0 < F (-q) := hpos (-q) ⟨le_rfl, by linarith⟩
  have hFe : F ε < 0 := hneg ε ⟨le_rfl, hεq.le⟩
  have hFme : 0 < F (-ε) := hpos (-ε) ⟨by linarith, le_rfl⟩
  have h0' := abs_le.mp h0
  have up := flow_le_of_neg F u hu q h0'.2 hFq
  have lo := flow_ge_of_pos F u hu (-q) h0'.1 hFmq
  refine ⟨fun t ht => abs_le.mpr ⟨lo t ht, up t ht⟩, ?_⟩
  have shift : ∀ s, 0 ≤ s → ∀ t, 0 ≤ t → HasDerivAt (fun r => u (s + r)) (F (u (s + t))) t := by
    intro s hs t ht
    exact ((hu (s + t) (by linarith)).comp t ((hasDerivAt_id' t).const_add s)).congr_deriv (mul_one _)
  have stay : ∀ s, 0 ≤ s → |u s| ≤ ε → ∀ t, s ≤ t → |u t| ≤ ε := by
    intro s hs hus t hst
    have hus' := abs_le.mp hus
    have a1 := flow_le_of_neg F (fun r => u (s + r)) (shift s hs) ε (by simpa using hus'.2) hFe
      (t - s) (by linarith)
    have a2 := flow_ge_of_pos F (fun r => u (s + r)) (shift s hs) (-ε) (by simpa using hus'.1) hFme
      (t - s) (by linarith)
    have e : s + (t - s) = t := by ring
    simp only [e] at a1 a2
    exact abs_le.mpr ⟨a2, a1⟩
  have hcu : ∀ s, 0 ≤ s → ContinuousOn u (Icc 0 s) :=
    fun s _ x hx => (hu x hx.1).continuousAt.continuousWithinAt
  by_cases hin : |u 0| ≤ ε
  · exact ⟨0, le_rfl, fun t ht => stay 0 le_rfl hin t ht⟩
  push_neg at hin
  rcases le_or_gt 0 (u 0) with hge | hlt0
  · have hgt : ε < u 0 := by rwa [abs_of_nonneg hge] at hin
    obtain ⟨v0, hv0, hmax⟩ := (isCompact_Icc).exists_isMaxOn (nonempty_Icc.mpr hεq.le) hcont
    have hMneg : F v0 < 0 := hneg v0 hv0
    have hreach : ∃ s, 0 ≤ s ∧ u s ≤ ε := by
      by_contra hcon
      push_neg at hcon
      have hg : ∀ s, 0 ≤ s → HasDerivAt (fun r => u r - F v0 * r) (F (u s) - F v0) s := by
        intro s hs
        exact ((hu s hs).sub ((hasDerivAt_id' s).const_mul (F v0))).congr_deriv (by ring)
      have hmono : AntitoneOn (fun r => u r - F v0 * r) (Ici 0) := by
        apply antitoneOn_of_deriv_nonpos (convex_Ici 0)
        · intro x hx; exact (hg x hx).continuousAt.continuousWithinAt
        · intro x hx
          rw [interior_Ici] at hx
          exact (hg x (le_of_lt hx)).differentiableAt.differentiableWithinAt
        · intro x hx
          rw [interior_Ici] at hx
          rw [(hg x (le_of_lt hx)).deriv]
          have hux : u x ∈ Icc ε q := ⟨(hcon x (le_of_lt hx)).le, up x (le_of_lt hx)⟩
          have h' : F (u x) ≤ F v0 := hmax hux
          linarith
      have hs1pos : 0 < (u 0 - ε + 1) / (-F v0) := div_pos (by linarith) (by linarith)
      have h1 := hmono (mem_Ici.mpr le_rfl) (mem_Ici.mpr hs1pos.le) hs1pos.le
      simp only [mul_zero, sub_zero] at h1
      have e : F v0 * ((u 0 - ε + 1) / (-F v0)) = -(u 0 - ε + 1) := by
        rw [mul_div_assoc', div_eq_iff (by linarith : -F v0 ≠ 0)]; ring
      have hc := hcon _ hs1pos.le
      linarith
    obtain ⟨s, hs, hus⟩ := hreach
    obtain ⟨s', hs', hus'⟩ := intermediate_value_Icc' hs (hcu s hs) ⟨hus, hgt.le⟩
    refine ⟨s', hs'.1, stay s' hs'.1 ?_⟩
    rw [hus', abs_of_pos hε]
  · have hlt : u 0 < -ε := by rw [abs_of_neg hlt0] at hin; linarith
    obtain ⟨v0, hv0, hmin⟩ := (isCompact_Icc).exists_isMinOn (nonempty_Icc.mpr (by linarith : -q ≤ -ε)) hcont'
    have hMpos : 0 < F v0 := hpos v0 hv0
    have hreach : ∃ s, 0 ≤ s ∧ -ε ≤ u s := by
      by_contra hcon
      push_neg at hcon
      have hg : ∀ s, 0 ≤ s → HasDerivAt (fun r => u r - F v0 * r) (F (u s) - F v0) s := by
        intro s hs
        exact ((hu s hs).sub ((hasDerivAt_id' s).const_mul (F v0))).congr_deriv (by ring)
      have hmono : MonotoneOn (fun r => u r - F v0 * r) (Ici 0) := by
        apply monotoneOn_of_deriv_nonneg (convex_Ici 0)
        · intro x hx; exact (hg x hx).continuousAt.continuousWithinAt
        · intro x hx
          rw [interior_Ici] at hx
          exact (hg x (le_of_lt hx)).differentiableAt.differentiableWithinAt
        · intro x hx
          rw [interior_Ici] at hx
          rw [(hg x (le_of_lt hx)).deriv]
          have hux : u x ∈ Icc (-q) (-ε) := ⟨lo x (le_of_lt hx), (hcon x (le_of_lt hx)).le⟩
          have h' : F v0 ≤ F (u x) := hmin hux
          linarith
      have hs1pos : 0 < (-ε - u 0 + 1) / F v0 := div_pos (by linarith) hMpos
      have h1 := hmono (mem_Ici.mpr le_rfl) (mem_Ici.mpr hs1pos.le) hs1pos.le
      simp only [mul_zero, sub_zero] at h1
      have e : F v0 * ((-ε - u 0 + 1) / F v0) = -ε - u 0 + 1 := by
        rw [mul_div_assoc', div_eq_iff hMpos.ne']; ring
      have hc := hcon _ hs1pos.le
      linarith
    obtain ⟨s, hs, hus⟩ := hreach
    obtain ⟨s', hs', hus'⟩ := intermediate_value_Icc hs (hcu s hs) ⟨hlt.le, hus⟩
    refine ⟨s', hs'.1, stay s' hs'.1 ?_⟩
    rw [hus', abs_neg, abs_of_pos hε]

/-- **(b) In phase, real line.** If the in-phase pull dominates the perturbation on `[ε, q]`, a line that starts
  within `q` ends within `ε` of the target. (Proof idea: `flow_trap` with `F = κ · fixedFieldReal`, using
  `fixedFieldReal_sub_le`, `dsinc_odd`.) -/
theorem real_fixed_in_phase (κ Ω ψ A φ d ε q : ℝ) (hκ : 0 < κ) (hA : 0 ≤ A) (hΩ : 5 < Ω)
    (hε : 0 < ε) (hεq : ε < q) (hq : q ≤ 5)
    (hsep : ∀ v ∈ Icc ε q, deltaFixed Ω A d < Real.cos (φ - ψ) * (-dsinc v))
    (u : ℝ → ℝ) (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * fixedFieldReal Ω ψ A φ d (u t)) t)
    (h0 : |u 0| ≤ q) :
    (∀ t, 0 ≤ t → |u t| ≤ q) ∧ ∃ t₀, 0 ≤ t₀ ∧ ∀ t, t₀ ≤ t → |u t| ≤ ε := by
  apply flow_trap (fun v => κ * fixedFieldReal Ω ψ A φ d v) ε q hε hεq _ _
    ((continuous_const.mul (continuous_fixedFieldReal Ω ψ A φ d)).continuousOn)
    ((continuous_const.mul (continuous_fixedFieldReal Ω ψ A φ d)).continuousOn) u hu h0
  · intro v hv
    have hv5 : |v| ≤ 5 := by rw [abs_of_pos (by linarith [hv.1])]; linarith [hv.2]
    have b := abs_le.mp (fixedFieldReal_sub_le Ω ψ A φ d v hA hΩ hv5)
    have hs := hsep v hv
    exact mul_neg_of_pos_of_neg hκ (by nlinarith [b.2, hs])
  · intro v hv
    have hv5 : |v| ≤ 5 := by rw [abs_of_neg (by linarith [hv.2])]; linarith [hv.1]
    have b := abs_le.mp (fixedFieldReal_sub_le Ω ψ A φ d v hA hΩ hv5)
    have hs := hsep (-v) ⟨by linarith [hv.2], by linarith [hv.1]⟩
    rw [dsinc_odd, neg_neg] at hs
    exact mul_pos hκ (by nlinarith [b.1, hs])

/-- **(b) Barrier, real line.** Let `0 < p < q ≤ 5` with `s'(p) < 0 < s'(q)` (so `p < u₁ < q` when `q < 2π`). If the
  pull at `p` and `q` dominates the perturbation, a line with fixed coefficients that starts at least `q` from the
  target never comes closer than `p`, whatever its phase.
  (Proof idea: `c = cos(φ - ψ) ≠ 0` since `deltaFixed > 0`. `u(0) ≥ q`: if `c > 0`, `F(q) > 0` and `flow_ge_of_pos`
  keeps `u ≥ q`; if `c < 0`, `F(p) > 0` keeps `u ≥ p`. `u(0) ≤ -q`: `s'` is odd, so `F(-q) < 0` (`c > 0`) or
  `F(-p) < 0` (`c < 0`), and `flow_le_of_neg` keeps `u ≤ -p`.) -/
theorem real_fixed_barrier (κ Ω ψ A φ d p q : ℝ) (hκ : 0 < κ) (hA : 0 ≤ A) (hΩ : 5 < Ω)
    (hp0 : 0 < p) (hpq : p < q) (hq5 : q ≤ 5) (hp : dsinc p < 0) (hq : 0 < dsinc q)
    (hgap : deltaFixed Ω A d < |Real.cos (φ - ψ)| * min (-dsinc p) (dsinc q))
    (u : ℝ → ℝ) (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * fixedFieldReal Ω ψ A φ d (u t)) t)
    (h0 : q ≤ |u 0|) :
    ∀ t, 0 ≤ t → p ≤ |u t| := by
  intro t ht
  set c := Real.cos (φ - ψ) with hc
  have hδ := deltaFixed_pos Ω A d hA hΩ
  have hm : 0 < min (-dsinc p) (dsinc q) := lt_min (by linarith) hq
  have hc0 : c ≠ 0 := by
    intro h0
    rw [h0, abs_zero, zero_mul] at hgap
    linarith
  have hminp : min (-dsinc p) (dsinc q) ≤ -dsinc p := min_le_left _ _
  have hminq : min (-dsinc p) (dsinc q) ≤ dsinc q := min_le_right _ _
  have kp := mul_le_mul_of_nonneg_left hminp (abs_nonneg c)
  have kq := mul_le_mul_of_nonneg_left hminq (abs_nonneg c)
  have hp5 : |p| ≤ 5 := by rw [abs_of_pos hp0]; linarith
  have hq5' : |q| ≤ 5 := by rw [abs_of_pos (by linarith)]; exact hq5
  have hmp5 : |-p| ≤ 5 := by rw [abs_neg]; exact hp5
  have hmq5 : |-q| ≤ 5 := by rw [abs_neg]; exact hq5'
  have bp := abs_le.mp (fixedFieldReal_sub_le Ω ψ A φ d p hA hΩ hp5)
  have bq := abs_le.mp (fixedFieldReal_sub_le Ω ψ A φ d q hA hΩ hq5')
  have bmp := abs_le.mp (fixedFieldReal_sub_le Ω ψ A φ d (-p) hA hΩ hmp5)
  have bmq := abs_le.mp (fixedFieldReal_sub_le Ω ψ A φ d (-q) hA hΩ hmq5)
  rw [dsinc_odd] at bmp bmq
  rcases le_or_gt 0 (u 0) with hpos | hneg
  · have hu0 : q ≤ u 0 := by rw [abs_of_nonneg hpos] at h0; exact h0
    rcases lt_or_gt_of_ne hc0 with hcn | hcp
    · rw [abs_of_neg hcn] at kp hgap
      have hF : 0 < κ * fixedFieldReal Ω ψ A φ d p := mul_pos hκ (by nlinarith [bp.1, kp, hgap])
      have := flow_ge_of_pos (fun v => κ * fixedFieldReal Ω ψ A φ d v) u hu p (by linarith) hF t ht
      rw [abs_of_nonneg (by linarith)]; exact this
    · rw [abs_of_pos hcp] at kq hgap
      have hF : 0 < κ * fixedFieldReal Ω ψ A φ d q := mul_pos hκ (by nlinarith [bq.1, kq, hgap])
      have := flow_ge_of_pos (fun v => κ * fixedFieldReal Ω ψ A φ d v) u hu q hu0 hF t ht
      rw [abs_of_nonneg (by linarith)]; linarith
  · have hu0 : u 0 ≤ -q := by rw [abs_of_neg hneg] at h0; linarith
    rcases lt_or_gt_of_ne hc0 with hcn | hcp
    · rw [abs_of_neg hcn] at kp hgap
      have hF : κ * fixedFieldReal Ω ψ A φ d (-p) < 0 :=
        mul_neg_of_pos_of_neg hκ (by nlinarith [bmp.2, kp, hgap])
      have := flow_le_of_neg (fun v => κ * fixedFieldReal Ω ψ A φ d v) u hu (-p) (by linarith) hF t ht
      rw [abs_of_neg (by linarith)]; linarith
    · rw [abs_of_pos hcp] at kq hgap
      have hF : κ * fixedFieldReal Ω ψ A φ d (-q) < 0 :=
        mul_neg_of_pos_of_neg hκ (by nlinarith [bmq.2, kq, hgap])
      have := flow_le_of_neg (fun v => κ * fixedFieldReal Ω ψ A φ d v) u hu (-q) hu0 hF t ht
      rw [abs_of_neg (by linarith)]; linarith

/-! ### The real line with best-response coefficients -/

/-- Best-response loss of the real line `p cos(νx) + q sin(νx)` against `cos(ωx + ψ)`, in closed form. -/
def realBrLoss (Ω ψ u : ℝ) : ℝ :=
  (1 + Real.cos (2 * ψ) * sinc (2 * Ω)
    - Real.cos ψ ^ 2 * (sinc u + sinc (2 * Ω - u)) ^ 2 / (1 + sinc (2 * Ω - 2 * u))
    - Real.sin ψ ^ 2 * (sinc u - sinc (2 * Ω - u)) ^ 2 / (1 - sinc (2 * Ω - 2 * u))) / 2

/-- The real-line loss without constant, in Cartesian coefficients `A cos φ`, `A sin φ`. -/
lemma realLoss_pq (Ω ψ A φ u : ℝ) :
    realLoss Ω ψ A φ 0 u =
      (A * Real.cos φ) ^ 2 * (1 + sinc (2 * Ω - 2 * u)) / 2 + (A * Real.sin φ) ^ 2 * (1 - sinc (2 * Ω - 2 * u)) / 2
        - A * Real.cos φ * Real.cos ψ * (sinc u + sinc (2 * Ω - u))
        - A * Real.sin φ * Real.sin ψ * (sinc u - sinc (2 * Ω - u))
        + (1 + Real.cos (2 * ψ) * sinc (2 * Ω)) / 2 := by
  unfold realLoss
  rw [Real.cos_sub, Real.cos_add, Real.cos_two_mul φ]
  linear_combination (-(A ^ 2 / 2) * (1 - sinc (2 * Ω - 2 * u))) * Real.sin_sq_add_cos_sq φ

/-- Completing the square in clean variables. -/
lemma complete_sq (P Q C S a b c k : ℝ) (h1 : 1 + c ≠ 0) (h2 : 1 - c ≠ 0) :
    P ^ 2 * (1 + c) / 2 + Q ^ 2 * (1 - c) / 2 - P * C * (a + b) - Q * S * (a - b) + k / 2
      = (k - C ^ 2 * (a + b) ^ 2 / (1 + c) - S ^ 2 * (a - b) ^ 2 / (1 - c)) / 2
        + (1 + c) / 2 * (P - C * (a + b) / (1 + c)) ^ 2 + (1 - c) / 2 * (Q - S * (a - b) / (1 - c)) ^ 2 := by
  have e1 : (1 + c) * (1 + c)⁻¹ = 1 := mul_inv_cancel₀ h1
  have e2 : (1 - c) * (1 - c)⁻¹ = 1 := mul_inv_cancel₀ h2
  linear_combination (P * C * (a + b) - C ^ 2 * (a + b) ^ 2 * (1 + c)⁻¹ / 2) * e1
    + (Q * S * (a - b) - S ^ 2 * (a - b) ^ 2 * (1 - c)⁻¹ / 2) * e2

/-- **(a) Best response, real line.** For `ν ≠ 0` (`u ≠ Ω`), `realBrLoss` is the minimum of `realLoss` (with `d = 0`)
  over the amplitude and phase, and it is attained.
  (Proof idea: with `p = A cos φ`, `q = -A sin φ` the loss is `p²(1+c)/2 + q²(1-c)/2 - p cos ψ (a+b) + q sin ψ (a-b)
  + const`, `a = s(u)`, `b = s(2Ω-u)`, `c = s(2Ω-2u)`, `|c| < 1` by `abs_sinc_lt_one`; complete the squares.
  Every `(p, q)` is of this form.) -/
theorem realBrLoss_is_min (Ω ψ u : ℝ) (hu : u ≠ Ω) :
    (∀ A φ, realBrLoss Ω ψ u ≤ realLoss Ω ψ A φ 0 u) ∧
      ∃ A φ, realBrLoss Ω ψ u = realLoss Ω ψ A φ 0 u := by
  have hne : 2 * Ω - 2 * u ≠ 0 := by intro h; apply hu; linarith
  have hc := abs_lt.mp (abs_sinc_lt_one hne)
  have h1 : 0 < 1 + sinc (2 * Ω - 2 * u) := by linarith [hc.1]
  have h2 : 0 < 1 - sinc (2 * Ω - 2 * u) := by linarith [hc.2]
  have h1' := h1.ne'
  have h2' := h2.ne'
  have key : ∀ A φ, realLoss Ω ψ A φ 0 u = realBrLoss Ω ψ u
      + (1 + sinc (2 * Ω - 2 * u)) / 2 *
          (A * Real.cos φ - Real.cos ψ * (sinc u + sinc (2 * Ω - u)) / (1 + sinc (2 * Ω - 2 * u))) ^ 2
      + (1 - sinc (2 * Ω - 2 * u)) / 2 *
          (A * Real.sin φ - Real.sin ψ * (sinc u - sinc (2 * Ω - u)) / (1 - sinc (2 * Ω - 2 * u))) ^ 2 := by
    intro A φ
    rw [realLoss_pq]
    unfold realBrLoss
    exact complete_sq _ _ _ _ _ _ _ _ h1' h2'
  refine ⟨fun A φ => ?_, ?_⟩
  · rw [key A φ]
    have hX := mul_nonneg (div_nonneg h1.le (by norm_num : (0:ℝ) ≤ 2))
      (sq_nonneg (A * Real.cos φ - Real.cos ψ * (sinc u + sinc (2 * Ω - u)) / (1 + sinc (2 * Ω - 2 * u))))
    have hY := mul_nonneg (div_nonneg h2.le (by norm_num : (0:ℝ) ≤ 2))
      (sq_nonneg (A * Real.sin φ - Real.sin ψ * (sinc u - sinc (2 * Ω - u)) / (1 - sinc (2 * Ω - 2 * u))))
    linarith
  · set z : ℂ := ⟨Real.cos ψ * (sinc u + sinc (2 * Ω - u)) / (1 + sinc (2 * Ω - 2 * u)),
      Real.sin ψ * (sinc u - sinc (2 * Ω - u)) / (1 - sinc (2 * Ω - 2 * u))⟩ with hz
    refine ⟨‖z‖, Complex.arg z, ?_⟩
    rw [key, Complex.norm_mul_cos_arg, Complex.norm_mul_sin_arg]
    simp [hz]

/-- The best-response line fits the target exactly at the target: `ℓ*(0) = 0` (for `Ω ≠ 0`). -/
theorem realBrLoss_zero (Ω ψ : ℝ) (hΩ : Ω ≠ 0) : realBrLoss Ω ψ 0 = 0 := by
  have h2 : (2:ℝ) * Ω ≠ 0 := mul_ne_zero two_ne_zero hΩ
  have hs := abs_lt.mp (abs_sinc_lt_one h2)
  have h1 : 1 + sinc (2 * Ω) ≠ 0 := (by linarith [hs.1] : 0 < 1 + sinc (2 * Ω)).ne'
  have h1' : 1 - sinc (2 * Ω) ≠ 0 := (by linarith [hs.2] : 0 < 1 - sinc (2 * Ω)).ne'
  simp only [realBrLoss, sub_zero, mul_zero, sinc_zero]
  rw [Real.cos_two_mul, Real.sin_sq]
  field_simp
  ring

/-- Vector field of the gap with best-response coefficients, divided by `T²` (`= -∂_u ℓ*`). The complex-line
  field is `s(u) s'(u)`. -/
def brFieldReal (Ω ψ u : ℝ) : ℝ :=
  (Real.cos ψ ^ 2 *
      (2 * (sinc u + sinc (2 * Ω - u)) * (dsinc u - dsinc (2 * Ω - u)) / (1 + sinc (2 * Ω - 2 * u))
        + 2 * (sinc u + sinc (2 * Ω - u)) ^ 2 * dsinc (2 * Ω - 2 * u) / (1 + sinc (2 * Ω - 2 * u)) ^ 2)
    + Real.sin ψ ^ 2 *
      (2 * (sinc u - sinc (2 * Ω - u)) * (dsinc u + dsinc (2 * Ω - u)) / (1 - sinc (2 * Ω - 2 * u))
        - 2 * (sinc u - sinc (2 * Ω - u)) ^ 2 * dsinc (2 * Ω - 2 * u) / (1 - sinc (2 * Ω - 2 * u)) ^ 2)) / 2

/-- `∂_u ℓ* = -brFieldReal` for `u ≠ Ω`. (Proof idea: quotient and chain rules with `hasDerivAt_sinc`; the
  denominators are nonzero by `abs_sinc_lt_one`.) -/
theorem realBrLoss_hasDerivAt (Ω ψ u : ℝ) (hu : u ≠ Ω) :
    HasDerivAt (realBrLoss Ω ψ) (-(brFieldReal Ω ψ u)) u := by
  have hne : 2 * Ω - 2 * u ≠ 0 := by intro h; apply hu; linarith
  have hc := abs_lt.mp (abs_sinc_lt_one hne)
  have h1 : 1 + sinc (2 * Ω - 2 * u) ≠ 0 :=
    (by linarith [hc.1] : (0:ℝ) < 1 + sinc (2 * Ω - 2 * u)).ne'
  have h2 : 1 - sinc (2 * Ω - 2 * u) ≠ 0 :=
    (by linarith [hc.2] : (0:ℝ) < 1 - sinc (2 * Ω - 2 * u)).ne'
  have sa := hasDerivAt_sinc u
  have sb := hasDerivAt_comp_sub_one sinc dsinc hasDerivAt_sinc (2 * Ω) u
  have sc := hasDerivAt_comp_sub_mul sinc dsinc hasDerivAt_sinc (2 * Ω) 2 u
  have H := (((((((sa.add sb).pow 2).const_mul (Real.cos ψ ^ 2)).div (sc.const_add 1) h1).const_sub
      (1 + Real.cos (2 * ψ) * sinc (2 * Ω))).sub
      ((((sa.sub sb).pow 2).const_mul (Real.sin ψ ^ 2)).div (sc.const_sub 1) h2)).div_const 2)
  exact H.congr_deriv (by unfold brFieldReal; norm_num; field_simp; ring)

/-- Change of variables, best response: if `ν' = -∂_ν ℓ*` and `ν ≠ 0`, then `u' = T² · brFieldReal(u)`. -/
theorem real_br_flow_in_u (T ω ψ : ℝ) (hT : 0 < T) (ν : ℝ → ℝ) (hne : ∀ t, 0 ≤ t → ν t ≠ 0)
    (hν : ∀ t, 0 ≤ t →
      HasDerivAt ν (-(deriv (fun μ => realBrLoss (ω * T) ψ ((ω - μ) * T)) (ν t))) t) :
    ∀ t, 0 ≤ t → HasDerivAt (fun t => (ω - ν t) * T)
      (T ^ 2 * brFieldReal (ω * T) ψ ((ω - ν t) * T)) t := by
  intro t ht
  have hd : ∀ μ : ℝ, μ ≠ 0 → HasDerivAt (fun μ => realBrLoss (ω * T) ψ ((ω - μ) * T))
      (T * brFieldReal (ω * T) ψ ((ω - μ) * T)) μ := by
    intro μ hμ
    have hin : HasDerivAt (fun μ : ℝ => (ω - μ) * T) (-T) μ := by
      simpa using ((hasDerivAt_id μ).const_sub ω).mul_const T
    have hne' : (ω - μ) * T ≠ ω * T := by
      intro h
      have h0 : μ * T = 0 := by nlinarith [h]
      rcases mul_eq_zero.mp h0 with h' | h'
      · exact hμ h'
      · exact absurd h' hT.ne'
    have := (realBrLoss_hasDerivAt (ω * T) ψ ((ω - μ) * T) hne').comp μ hin
    convert this using 1
    ring
  have h := ((hν t ht).const_sub ω).mul_const T
  rw [(hd (ν t) (hne t ht)).deriv] at h
  convert h using 1
  ring

/-! ### Exact reach of the best-response real line from half a step -/

/-- `s''`: `s''(u) = -s(u) - 2 s'(u)/u` for `u ≠ 0`, `s''(0) = -1/3`. -/
def ddsinc (u : ℝ) : ℝ := if u = 0 then -1 / 3 else -sinc u - 2 * dsinc u / u

/-- `s''(u) = -∫₀¹ t² cos(tu) dt`. -/
theorem ddsinc_eq_integral (u : ℝ) : ddsinc u = -∫ t in (0:ℝ)..1, t ^ 2 * Real.cos (t * u) := by
  by_cases hu : u = 0
  · subst hu
    norm_num [ddsinc, integral_pow]
  · have key : ∀ x ∈ uIcc (0:ℝ) 1,
        HasDerivAt (fun t => t ^ 2 * Real.sin (t * u) / u + 2 * t * Real.cos (t * u) / u ^ 2
            - 2 * Real.sin (t * u) / u ^ 3) (x ^ 2 * Real.cos (x * u)) x := by
      intro x _
      have h1 : HasDerivAt (fun t => t * u) u x := by
        simpa using (hasDerivAt_id x).mul_const u
      have hs := h1.sin
      have hc := h1.cos
      have e1 := (((hasDerivAt_id' x).mul (hasDerivAt_id' x)).mul hs).div_const u
      have e2 := (((hasDerivAt_id' x).const_mul 2).mul hc).div_const (u ^ 2)
      have e3 := (hs.const_mul 2).div_const (u ^ 3)
      have H := (e1.add e2).sub e3
      have hfun : (fun t => t ^ 2 * Real.sin (t * u) / u + 2 * t * Real.cos (t * u) / u ^ 2
          - 2 * Real.sin (t * u) / u ^ 3) = (fun t => t * t * Real.sin (t * u) / u
          + 2 * t * Real.cos (t * u) / u ^ 2 - 2 * Real.sin (t * u) / u ^ 3) := by
        funext t; ring
      rw [hfun]
      convert H using 1
      simp only [Pi.mul_apply]
      field_simp
      ring
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt key (by
      apply Continuous.intervalIntegrable; fun_prop)]
    rw [show ddsinc u = -sinc u - 2 * dsinc u / u from if_neg hu, sinc_of_ne hu, dsinc_of_ne hu]
    norm_num
    field_simp
    ring

/-- `|s'(h) + h/3| ≤ |h|³/30`. -/
lemma abs_dsinc_add_le (h : ℝ) : |dsinc h + h / 3| ≤ |h| ^ 3 / 30 := by
  have e : dsinc h + h / 3 = ∫ t in (0:ℝ)..1, (t ^ 2 * h - t * Real.sin (t * h)) := by
    rw [intervalIntegral.integral_sub (by apply Continuous.intervalIntegrable; fun_prop)
      (by apply Continuous.intervalIntegrable; fun_prop), dsinc_eq_integral,
      intervalIntegral.integral_mul_const, integral_pow]
    ring
  rw [e, ← Real.norm_eq_abs]
  have hb : ∫ t in (0:ℝ)..1, t ^ 4 * (|h| ^ 3 / 6) = |h| ^ 3 / 30 := by
    rw [intervalIntegral.integral_mul_const, integral_pow]; ring
  rw [← hb]
  apply intervalIntegral.norm_integral_le_of_norm_le (by norm_num)
  · refine Filter.Eventually.of_forall (fun t ht => ?_)
    have ht0 : 0 ≤ t := ht.1.le
    have key : t ^ 2 * h - t * Real.sin (t * h) = t ^ 2 * h * (1 - sinc (t * h)) := by
      by_cases th : t * h = 0
      · have e2 : t ^ 2 * h = t * (t * h) := by ring
        rw [e2, th]; simp
      · have ht' : t ≠ 0 := left_ne_zero_of_mul th
        have hh' : h ≠ 0 := right_ne_zero_of_mul th
        rw [sinc_of_ne th]; field_simp
    rw [Real.norm_eq_abs, key, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg t), abs_sub_comm]
    have hb2 := abs_sinc_sub_one_le (t * h)
    have e3 : (t * h) ^ 2 = t ^ 2 * |h| ^ 2 := by rw [mul_pow, sq_abs]
    rw [e3] at hb2
    have := mul_le_mul_of_nonneg_left hb2 (mul_nonneg (sq_nonneg t) (abs_nonneg h))
    nlinarith [this]
  · apply Continuous.intervalIntegrable; fun_prop

/-- `ddsinc` is the derivative of `dsinc`. (Proof idea: differentiate `dsinc_eq_integral` under the integral.) -/
theorem hasDerivAt_dsinc (u : ℝ) : HasDerivAt dsinc (ddsinc u) u := by
  by_cases hu : u = 0
  · subst hu
    have hd0 : ddsinc 0 = -1 / 3 := by simp [ddsinc]
    rw [hd0, hasDerivAt_iff_isLittleO_nhds_zero]
    refine Asymptotics.IsBigO.trans_isLittleO (g := fun h : ℝ => h ^ 3) ?_
      (Asymptotics.isLittleO_pow_id (by norm_num))
    refine Asymptotics.IsBigO.of_bound 1 (Filter.Eventually.of_forall fun h => ?_)
    have key := abs_dsinc_add_le h
    have e : dsinc (0 + h) - dsinc 0 - h • (-1 / 3 : ℝ) = dsinc h + h / 3 := by
      simp only [zero_add, dsinc_zero, sub_zero, smul_eq_mul]; ring
    rw [one_mul, Real.norm_eq_abs, Real.norm_eq_abs, e, abs_pow]
    have : |h| ^ 3 / 30 ≤ |h| ^ 3 := by have := pow_nonneg (abs_nonneg h) 3; linarith
    linarith
  · have h1 := ((hasDerivAt_id' u).mul (Real.hasDerivAt_cos u)).sub (Real.hasDerivAt_sin u)
    have h2 := (hasDerivAt_id' u).mul (hasDerivAt_id' u)
    have hd := h1.div h2 (mul_ne_zero hu hu)
    have heq : dsinc =ᶠ[𝓝 u] fun v => (v * Real.cos v - Real.sin v) / (v * v) := by
      filter_upwards [isOpen_ne.mem_nhds hu] with v hv
      rw [dsinc_of_ne hv, sq]
    convert hd.congr_of_eventuallyEq heq using 1
    rw [show ddsinc u = -sinc u - 2 * dsinc u / u from if_neg hu, sinc_of_ne hu, dsinc_of_ne hu]
    simp only [Pi.mul_apply, Pi.sub_apply]
    field_simp
    ring

lemma continuous_ddsinc : Continuous ddsinc := by
  have : ddsinc = fun u => -∫ t in (0:ℝ)..1, t ^ 2 * Real.cos (t * u) := funext ddsinc_eq_integral
  rw [this]
  exact (intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
    (f := fun u t => t ^ 2 * Real.cos (t * u)) (by fun_prop) 0 1).neg

/-- `|s''(z)| ≤ (z² + 2z + 2)/z³` for `z > 0`. (From `s'' = -s - 2s'/z`, `|s| ≤ 1/z`, `|s'| ≤ (z+1)/z²`.) -/
theorem abs_ddsinc_le_far {z : ℝ} (hz : 0 < z) : |ddsinc z| ≤ (z ^ 2 + 2 * z + 2) / z ^ 3 := by
  have hz0 := hz.ne'
  rw [show ddsinc z = -sinc z - 2 * dsinc z / z from if_neg hz0]
  have h1 : |sinc z| ≤ 1 / z := by
    have := abs_sinc_le_inv z hz0; rwa [abs_of_pos hz] at this
  have h2 : |dsinc z| ≤ (z + 1) / z ^ 2 := by
    have := abs_dsinc_le_far' hz0; rwa [abs_of_pos hz] at this
  calc |-sinc z - 2 * dsinc z / z| ≤ |-sinc z| + |2 * dsinc z / z| := abs_sub _ _
    _ = |sinc z| + 2 * |dsinc z| / z := by rw [abs_neg, abs_div, abs_mul, abs_two, abs_of_pos hz]
    _ ≤ 1 / z + 2 * ((z + 1) / z ^ 2) / z := by gcongr
    _ = (z ^ 2 + 2 * z + 2) / z ^ 3 := by field_simp; ring

/-- `|s''(u)| ≤ 1/3`. -/
theorem abs_ddsinc_le_third (u : ℝ) : |ddsinc u| ≤ 1 / 3 := by
  rw [ddsinc_eq_integral, abs_neg, ← Real.norm_eq_abs]
  have hb : ∫ t in (0:ℝ)..1, t ^ 2 = 1 / 3 := by rw [integral_pow]; norm_num
  rw [← hb]
  apply intervalIntegral.norm_integral_le_of_norm_le (by norm_num)
  · refine Filter.Eventually.of_forall (fun t _ => ?_)
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (sq_nonneg t)]
    have := Real.abs_cos_le_one (t * u)
    nlinarith [sq_nonneg t]
  · apply Continuous.intervalIntegrable; fun_prop

/-- On half a step, `s''(u) ≤ -m₂` with `m₂ = ((π/2)² - 2)/(π/2)³ = ∫₀¹ t² cos(tπ/2) dt ≈ 0.1206`.
  (Proof idea: `ddsinc_eq_integral`; `cos(t u) ≥ cos(t π/2)` for `|u| ≤ π/2`, `t ∈ [0,1]`; evaluate the integral.) -/
theorem ddsinc_le_on_half_step {u : ℝ} (hu : |u| ≤ π / 2) :
    ddsinc u ≤ -(((π / 2) ^ 2 - 2) / (π / 2) ^ 3) := by
  have ha : (π / 2 : ℝ) ≠ 0 := by positivity
  have hval : ddsinc (π / 2) = -(((π / 2) ^ 2 - 2) / (π / 2) ^ 3) := by
    rw [show ddsinc (π / 2) = -sinc (π / 2) - 2 * dsinc (π / 2) / (π / 2) from if_neg ha,
      sinc_of_ne ha, dsinc_of_ne ha, Real.sin_pi_div_two, Real.cos_pi_div_two]
    field_simp
    ring
  rw [← hval, ddsinc_eq_integral, ddsinc_eq_integral, neg_le_neg_iff]
  apply intervalIntegral.integral_mono_on (by norm_num)
  · apply Continuous.intervalIntegrable; fun_prop
  · apply Continuous.intervalIntegrable; fun_prop
  · intro t ht
    apply mul_le_mul_of_nonneg_left _ (sq_nonneg t)
    rw [← Real.cos_abs (t * u)]
    apply Real.cos_le_cos_of_nonneg_of_le_pi (abs_nonneg _)
    · nlinarith [Real.pi_pos, ht.1, ht.2]
    · rw [abs_mul, abs_of_nonneg ht.1]
      exact mul_le_mul_of_nonneg_left hu ht.1

/-- Numerators of the two parts of the best-response field (even part `+`, odd part `-`). With
  `a = s(u)`, `b = s(2Ω-u)`, `c = s(2Ω-2u)`: `brFieldReal = (cos²ψ (a+b) N₊/(1+c)² + sin²ψ (a-b) N₋/(1-c)²)/2`. -/
def Nplus (Ω u : ℝ) : ℝ :=
  2 * (dsinc u - dsinc (2 * Ω - u)) * (1 + sinc (2 * Ω - 2 * u))
    + 2 * (sinc u + sinc (2 * Ω - u)) * dsinc (2 * Ω - 2 * u)

def Nminus (Ω u : ℝ) : ℝ :=
  2 * (dsinc u + dsinc (2 * Ω - u)) * (1 - sinc (2 * Ω - 2 * u))
    - 2 * (sinc u - sinc (2 * Ω - u)) * dsinc (2 * Ω - 2 * u)

/-- `∂_u N₊`. -/
def dNplus (Ω u : ℝ) : ℝ :=
  2 * (ddsinc u + ddsinc (2 * Ω - u)) * (1 + sinc (2 * Ω - 2 * u))
    - 2 * (dsinc u - dsinc (2 * Ω - u)) * dsinc (2 * Ω - 2 * u)
    - 4 * (sinc u + sinc (2 * Ω - u)) * ddsinc (2 * Ω - 2 * u)

/-- `∂_u N₋`. -/
def dNminus (Ω u : ℝ) : ℝ :=
  2 * (ddsinc u - ddsinc (2 * Ω - u)) * (1 - sinc (2 * Ω - 2 * u))
    + 2 * (dsinc u + dsinc (2 * Ω - u)) * dsinc (2 * Ω - 2 * u)
    + 4 * (sinc u - sinc (2 * Ω - u)) * ddsinc (2 * Ω - 2 * u)

theorem hasDerivAt_Nplus (Ω u : ℝ) : HasDerivAt (Nplus Ω) (dNplus Ω u) u := by
  have sa := hasDerivAt_sinc u
  have da := hasDerivAt_dsinc u
  have sb := hasDerivAt_comp_sub_one sinc dsinc hasDerivAt_sinc (2 * Ω) u
  have db := hasDerivAt_comp_sub_one dsinc ddsinc hasDerivAt_dsinc (2 * Ω) u
  have sc := hasDerivAt_comp_sub_mul sinc dsinc hasDerivAt_sinc (2 * Ω) 2 u
  have dc := hasDerivAt_comp_sub_mul dsinc ddsinc hasDerivAt_dsinc (2 * Ω) 2 u
  have H := (((da.sub db).const_mul 2).mul (sc.const_add 1)).add (((sa.add sb).const_mul 2).mul dc)
  exact H.congr_deriv (by unfold dNplus; simp only [Pi.add_apply, Pi.sub_apply]; ring)

theorem hasDerivAt_Nminus (Ω u : ℝ) : HasDerivAt (Nminus Ω) (dNminus Ω u) u := by
  have sa := hasDerivAt_sinc u
  have da := hasDerivAt_dsinc u
  have sb := hasDerivAt_comp_sub_one sinc dsinc hasDerivAt_sinc (2 * Ω) u
  have db := hasDerivAt_comp_sub_one dsinc ddsinc hasDerivAt_dsinc (2 * Ω) u
  have sc := hasDerivAt_comp_sub_mul sinc dsinc hasDerivAt_sinc (2 * Ω) 2 u
  have dc := hasDerivAt_comp_sub_mul dsinc ddsinc hasDerivAt_dsinc (2 * Ω) 2 u
  have H := (((da.add db).const_mul 2).mul (sc.const_sub 1)).sub (((sa.sub sb).const_mul 2).mul dc)
  exact H.congr_deriv (by unfold dNminus; simp only [Pi.add_apply, Pi.sub_apply]; ring)

/-- `N₊(0) = N₋(0) = 0`: the best-response field vanishes at the target. -/
theorem Nplus_zero (Ω : ℝ) : Nplus Ω 0 = 0 := by
  simp only [Nplus, dsinc_zero, sinc_zero, sub_zero, mul_zero]
  ring

theorem Nminus_zero (Ω : ℝ) : Nminus Ω 0 = 0 := by
  simp only [Nminus, dsinc_zero, sinc_zero, sub_zero, mul_zero]
  ring

/-- `s(u) ≥ 2/π` on half a step (Jordan's inequality). -/
lemma sinc_ge_of_half_step {u : ℝ} (hu : |u| ≤ π / 2) : 2 / π ≤ sinc u := by
  by_cases h0 : u = 0
  · subst h0
    rw [sinc_zero, div_le_one Real.pi_pos]
    linarith [Real.pi_gt_three]
  · have hpos : 0 < |u| := abs_pos.mpr h0
    have e : sinc u = Real.sin |u| / |u| := by
      rcases le_or_gt 0 u with h | h
      · rw [abs_of_nonneg h, sinc_of_ne h0]
      · rw [abs_of_neg h, ← sinc_even, sinc_of_ne (neg_ne_zero.mpr h0)]
    rw [e, le_div_iff₀ hpos]
    exact Real.mul_le_sin hpos.le hu

/-- On half a step around a target at least one step from zero frequency, `a ± b > 0` and `|c| < 1`.
  (Proof idea: `s(u) ≥ 2/π` for `|u| ≤ π/2`; `|s(2Ω-u)| ≤ 1/(2Ω-u) ≤ 2/(3π)`; `2Ω - 2u ≥ π`.) -/
theorem half_step_pos (Ω u : ℝ) (hΩ : π ≤ Ω) (hu : |u| ≤ π / 2) :
    0 < sinc u + sinc (2 * Ω - u) ∧ 0 < sinc u - sinc (2 * Ω - u) ∧ |sinc (2 * Ω - 2 * u)| < 1 := by
  have hu' := abs_le.mp hu
  have ha := sinc_ge_of_half_step hu
  have hpi := Real.pi_pos
  have hz0 : (0:ℝ) < 3 * π / 2 := by positivity
  have hz : 3 * π / 2 ≤ 2 * Ω - u := by linarith
  have hb := abs_le.mp (abs_sinc_le_inv_of_le hz0 hz)
  have h23 : 1 / (3 * π / 2) < 2 / π := by
    rw [div_lt_div_iff₀ hz0 hpi]; nlinarith
  have hc0 : 2 * Ω - 2 * u ≠ 0 := (by linarith : (0:ℝ) < 2 * Ω - 2 * u).ne'
  exact ⟨by linarith [hb.1], by linarith [hb.2], abs_sinc_lt_one hc0⟩

/-- Factorisation of the best-response field. -/
theorem brFieldReal_eq (Ω ψ u : ℝ) (hΩ : π ≤ Ω) (hu : |u| ≤ π / 2) :
    brFieldReal Ω ψ u =
      (Real.cos ψ ^ 2 * (sinc u + sinc (2 * Ω - u)) * Nplus Ω u / (1 + sinc (2 * Ω - 2 * u)) ^ 2
        + Real.sin ψ ^ 2 * (sinc u - sinc (2 * Ω - u)) * Nminus Ω u / (1 - sinc (2 * Ω - 2 * u)) ^ 2) / 2 := by
  obtain ⟨_, _, hc⟩ := half_step_pos Ω u hΩ hu
  have hc' := abs_lt.mp hc
  have h1 : 1 + sinc (2 * Ω - 2 * u) ≠ 0 := (by linarith [hc'.1] : 0 < 1 + sinc (2 * Ω - 2 * u)).ne'
  have h2 : 1 - sinc (2 * Ω - 2 * u) ≠ 0 := (by linarith [hc'.2] : 0 < 1 - sinc (2 * Ω - 2 * u)).ne'
  unfold brFieldReal Nplus Nminus
  field_simp

/-- `brFieldReal` is continuous on `[-π/2, π/2]` for `Ω ≥ π` (the denominators stay away from zero). -/
lemma continuousOn_brFieldReal (Ω ψ : ℝ) (hΩ : π ≤ Ω) :
    ContinuousOn (brFieldReal Ω ψ) (Icc (-(π / 2)) (π / 2)) := by
  intro x hx
  have hx' : |x| ≤ π / 2 := abs_le.mpr ⟨hx.1, hx.2⟩
  obtain ⟨_, _, hc⟩ := half_step_pos Ω x hΩ hx'
  have hc' := abs_lt.mp hc
  have h1 : 1 + sinc (2 * Ω - 2 * x) ≠ 0 := (by linarith [hc'.1] : (0:ℝ) < 1 + sinc (2 * Ω - 2 * x)).ne'
  have h2 : 1 - sinc (2 * Ω - 2 * x) ≠ 0 := (by linarith [hc'.2] : (0:ℝ) < 1 - sinc (2 * Ω - 2 * x)).ne'
  have h1' := pow_ne_zero 2 h1
  have h2' := pow_ne_zero 2 h2
  have hs := continuous_sinc
  have hd := continuous_dsinc
  apply ContinuousAt.continuousWithinAt
  unfold brFieldReal
  fun_prop (disch := assumption)

/-- The sign condition: on half a step, both numerators point toward the target. -/
def SignCond (Ω : ℝ) : Prop :=
  ∀ u ∈ Icc (-(π / 2)) (π / 2),
    (0 < u → Nplus Ω u < 0 ∧ Nminus Ω u < 0) ∧ (u < 0 → 0 < Nplus Ω u ∧ 0 < Nminus Ω u)

/-- A function vanishing at `0` with negative derivative on `[-a, a]` is negative on `(0, a]` and positive on
  `[-a, 0)`. -/
lemma sign_of_deriv_neg (f f' : ℝ → ℝ) (a : ℝ) (hf : ∀ x, HasDerivAt f (f' x) x) (h0 : f 0 = 0)
    (hneg : ∀ x ∈ Icc (-a) a, f' x < 0) :
    (∀ u ∈ Ioc 0 a, f u < 0) ∧ (∀ u ∈ Ico (-a) 0, 0 < f u) := by
  have hcont : ContinuousOn f (Icc (-a) a) := fun x _ => (hf x).continuousAt.continuousWithinAt
  have hanti : StrictAntiOn f (Icc (-a) a) := by
    apply strictAntiOn_of_deriv_neg (convex_Icc _ _) hcont
    intro x hx
    rw [interior_Icc] at hx
    rw [(hf x).deriv]
    exact hneg x (Ioo_subset_Icc_self hx)
  constructor
  · intro u hu
    have h := hanti ⟨by linarith [hu.1, hu.2], by linarith [hu.1, hu.2]⟩ ⟨by linarith [hu.1, hu.2], hu.2⟩ hu.1
    rwa [h0] at h
  · intro u hu
    have h := hanti ⟨hu.1, by linarith [hu.1, hu.2]⟩ ⟨by linarith [hu.1, hu.2], by linarith [hu.1, hu.2]⟩ hu.2
    rwa [h0] at h

/-- **Sign condition from two parts** (the form checked by interval arithmetic for `π ≤ Ω ≤ 6π`): `N±' < 0` on
  `[-r, r]`, and `N±` has the right sign on `r ≤ |u| ≤ π/2`. (Proof idea: `N±(0) = 0` and the mean value theorem on
  `[0, u]` and `[u, 0]`.) -/
theorem signCond_of_parts (Ω r : ℝ) (_hr : 0 < r) (_hr' : r ≤ π / 2)
    (hin : ∀ u ∈ Icc (-r) r, dNplus Ω u < 0 ∧ dNminus Ω u < 0)
    (hout : ∀ u ∈ Icc r (π / 2), Nplus Ω u < 0 ∧ Nminus Ω u < 0)
    (hout' : ∀ u ∈ Icc (-(π / 2)) (-r), 0 < Nplus Ω u ∧ 0 < Nminus Ω u) :
    SignCond Ω := by
  have hp := sign_of_deriv_neg (Nplus Ω) (dNplus Ω) r (fun x => hasDerivAt_Nplus Ω x) (Nplus_zero Ω)
    (fun x hx => (hin x hx).1)
  have hm := sign_of_deriv_neg (Nminus Ω) (dNminus Ω) r (fun x => hasDerivAt_Nminus Ω x) (Nminus_zero Ω)
    (fun x hx => (hin x hx).2)
  unfold SignCond
  intro u hu
  constructor
  · intro hu0
    by_cases hur : u ≤ r
    · exact ⟨hp.1 u ⟨hu0, hur⟩, hm.1 u ⟨hu0, hur⟩⟩
    · exact hout u ⟨le_of_lt (not_le.mp hur), hu.2⟩
  · intro hu0
    by_cases hur : -r ≤ u
    · exact ⟨hp.2 u ⟨hur, hu0⟩, hm.2 u ⟨hur, hu0⟩⟩
    · exact hout' u ⟨hu.1, le_of_lt (not_le.mp hur)⟩

/-- For `z ≥ Z > 0`, `|s''(z)| ≤ (Z² + 2Z + 2)/Z³`. -/
lemma abs_ddsinc_le_of_le {z Z : ℝ} (hZ : 0 < Z) (hz : Z ≤ z) :
    |ddsinc z| ≤ (Z ^ 2 + 2 * Z + 2) / Z ^ 3 := by
  have hz0 : 0 < z := lt_of_lt_of_le hZ hz
  have e : ∀ w : ℝ, 0 < w → (w ^ 2 + 2 * w + 2) / w ^ 3 = 1 / w + 2 / w ^ 2 + 2 / w ^ 3 := by
    intro w hw
    have := hw.ne'
    field_simp
  calc |ddsinc z| ≤ (z ^ 2 + 2 * z + 2) / z ^ 3 := abs_ddsinc_le_far hz0
    _ = 1 / z + 2 / z ^ 2 + 2 / z ^ 3 := e z hz0
    _ ≤ 1 / Z + 2 / Z ^ 2 + 2 / Z ^ 3 := by gcongr
    _ = (Z ^ 2 + 2 * Z + 2) / Z ^ 3 := (e Z hZ).symm

/-- `m₂ = ((π/2)² - 2)/(π/2)³ ≥ 0.12`. -/
lemma m2_ge : (0.12 : ℝ) ≤ ((π / 2) ^ 2 - 2) / (π / 2) ^ 3 := by
  have ha1 : (1.5707 : ℝ) ≤ π / 2 := by linarith [Real.pi_gt_d6]
  have ha2 : π / 2 ≤ (1.5708 : ℝ) := by linarith [Real.pi_lt_d6]
  have p3 : (π / 2) ^ 3 ≤ (1.5708 : ℝ) ^ 3 := pow_le_pow_left₀ (by positivity) ha2 3
  have p2 : (1.5707 : ℝ) ^ 2 ≤ (π / 2) ^ 2 := pow_le_pow_left₀ (by norm_num) ha1 2
  rw [le_div_iff₀ (by positivity)]
  norm_num at p2 p3 ⊢
  nlinarith [p2, p3]

/-- For targets at least six steps from zero frequency, `N±' < 0` on half a step.
  (Proof idea: the main term `2 s''(u)(1 ± c) ≤ -2 m₂ (1 - γ)` (`ddsinc_le_on_half_step`), and every other term is
  bounded with `abs_sinc_le_inv_of_le`, `abs_dsinc_le_gFar`, `abs_ddsinc_le_far`, `abs_dsinc_le_half`, using
  `2Ω - u ≥ 2Ω - π/2`, `2Ω - 2u ≥ 2Ω - π`; at `Ω = 6π` the margin is about `0.016`, and every bound decreases in `Ω`.) -/
theorem dN_neg_of_ge (Ω : ℝ) (hΩ : 6 * π ≤ Ω) :
    ∀ u ∈ Icc (-(π / 2)) (π / 2), dNplus Ω u < 0 ∧ dNminus Ω u < 0 := by
  intro u hu
  have hpi := Real.pi_gt_d2
  have hz1b : (34.5:ℝ) ≤ 2 * Ω - u := by linarith [hu.2]
  have hz2b : (34.5:ℝ) ≤ 2 * Ω - 2 * u := by linarith [hu.2]
  have h345 : (0:ℝ) < 34.5 := by norm_num
  have n1 : (1:ℝ) / 34.5 ≤ 0.029 := by norm_num
  have n2 : gFar 34.5 ≤ 0.0299 := by norm_num [gFar]
  have n3 : ((34.5:ℝ) ^ 2 + 2 * 34.5 + 2) / 34.5 ^ 3 ≤ 0.0308 := by norm_num
  have B3 := (abs_sinc_le_inv_of_le h345 hz1b).trans n1
  have C1 := (abs_sinc_le_inv_of_le h345 hz2b).trans n1
  have B2 := (abs_dsinc_le_gFar h345 hz1b).trans n2
  have C2 := (abs_dsinc_le_gFar h345 hz2b).trans n2
  have B1 := (abs_ddsinc_le_of_le h345 hz1b).trans n3
  have C3 := (abs_ddsinc_le_of_le h345 hz2b).trans n3
  have A2 := abs_le.mp (abs_dsinc_le_half u)
  have A3 := abs_le.mp (abs_sinc_le_one u)
  have hu' : |u| ≤ π / 2 := abs_le.mpr ⟨hu.1, hu.2⟩
  have A1 : ddsinc u ≤ -0.12 := by linarith [ddsinc_le_on_half_step hu', m2_ge]
  have hc := abs_le.mp C1
  have B3' := abs_le.mp B3
  have B2' := abs_le.mp B2
  have hyp : |1 + sinc (2 * Ω - 2 * u)| ≤ 1.029 := abs_le.mpr ⟨by linarith [hc.1], by linarith [hc.2]⟩
  have hym : |1 - sinc (2 * Ω - 2 * u)| ≤ 1.029 := abs_le.mpr ⟨by linarith [hc.2], by linarith [hc.1]⟩
  have hsp : |sinc u + sinc (2 * Ω - u)| ≤ 1 + 0.029 :=
    abs_le.mpr ⟨by linarith [A3.1, B3'.1], by linarith [A3.2, B3'.2]⟩
  have hsm : |sinc u - sinc (2 * Ω - u)| ≤ 1 + 0.029 :=
    abs_le.mpr ⟨by linarith [A3.1, B3'.2], by linarith [A3.2, B3'.1]⟩
  have hdp : |dsinc u + dsinc (2 * Ω - u)| ≤ 1 / 2 + 0.0299 :=
    abs_le.mpr ⟨by linarith [A2.1, B2'.1], by linarith [A2.2, B2'.2]⟩
  have hdm : |dsinc u - dsinc (2 * Ω - u)| ≤ 1 / 2 + 0.0299 :=
    abs_le.mpr ⟨by linarith [A2.1, B2'.2], by linarith [A2.2, B2'.1]⟩
  have Q2p : |2 * ddsinc (2 * Ω - u) * (1 + sinc (2 * Ω - 2 * u))| ≤ 2 * 0.0308 * 1.029 := by
    rw [abs_mul, abs_mul, abs_two]; gcongr
  have Q2m : |2 * ddsinc (2 * Ω - u) * (1 - sinc (2 * Ω - 2 * u))| ≤ 2 * 0.0308 * 1.029 := by
    rw [abs_mul, abs_mul, abs_two]; gcongr
  have Q3p : |2 * (dsinc u - dsinc (2 * Ω - u)) * dsinc (2 * Ω - 2 * u)| ≤ 2 * (1 / 2 + 0.0299) * 0.0299 := by
    rw [abs_mul, abs_mul, abs_two]; gcongr
  have Q3m : |2 * (dsinc u + dsinc (2 * Ω - u)) * dsinc (2 * Ω - 2 * u)| ≤ 2 * (1 / 2 + 0.0299) * 0.0299 := by
    rw [abs_mul, abs_mul, abs_two]; gcongr
  have h4 : |(4:ℝ)| = 4 := abs_of_pos (by norm_num)
  have Q4p : |4 * (sinc u + sinc (2 * Ω - u)) * ddsinc (2 * Ω - 2 * u)| ≤ 4 * (1 + 0.029) * 0.0308 := by
    rw [abs_mul, abs_mul, h4]; gcongr
  have Q4m : |4 * (sinc u - sinc (2 * Ω - u)) * ddsinc (2 * Ω - 2 * u)| ≤ 4 * (1 + 0.029) * 0.0308 := by
    rw [abs_mul, abs_mul, h4]; gcongr
  have P1p : 2 * ddsinc u * (1 + sinc (2 * Ω - 2 * u)) ≤ 2 * (-0.12) * 0.971 := by
    have hm := mul_le_mul_of_nonneg_right A1 (show (0:ℝ) ≤ 1 + sinc (2 * Ω - 2 * u) by linarith [hc.1])
    have e : 2 * ddsinc u * (1 + sinc (2 * Ω - 2 * u)) = 2 * (ddsinc u * (1 + sinc (2 * Ω - 2 * u))) := by ring
    rw [e]
    linarith only [hm, hc.1]
  have P1m : 2 * ddsinc u * (1 - sinc (2 * Ω - 2 * u)) ≤ 2 * (-0.12) * 0.971 := by
    have hm := mul_le_mul_of_nonneg_right A1 (show (0:ℝ) ≤ 1 - sinc (2 * Ω - 2 * u) by linarith [hc.2])
    have e : 2 * ddsinc u * (1 - sinc (2 * Ω - 2 * u)) = 2 * (ddsinc u * (1 - sinc (2 * Ω - 2 * u))) := by ring
    rw [e]
    linarith only [hm, hc.2]
  have ep : dNplus Ω u = 2 * ddsinc u * (1 + sinc (2 * Ω - 2 * u))
      + 2 * ddsinc (2 * Ω - u) * (1 + sinc (2 * Ω - 2 * u))
      - 2 * (dsinc u - dsinc (2 * Ω - u)) * dsinc (2 * Ω - 2 * u)
      - 4 * (sinc u + sinc (2 * Ω - u)) * ddsinc (2 * Ω - 2 * u) := by
    unfold dNplus; ring
  have em : dNminus Ω u = 2 * ddsinc u * (1 - sinc (2 * Ω - 2 * u))
      - 2 * ddsinc (2 * Ω - u) * (1 - sinc (2 * Ω - 2 * u))
      + 2 * (dsinc u + dsinc (2 * Ω - u)) * dsinc (2 * Ω - 2 * u)
      + 4 * (sinc u - sinc (2 * Ω - u)) * ddsinc (2 * Ω - 2 * u) := by
    unfold dNminus; ring
  constructor
  · rw [ep]
    linarith only [P1p, Q2p, Q3p, Q4p, le_abs_self (2 * ddsinc (2 * Ω - u) * (1 + sinc (2 * Ω - 2 * u))),
      neg_le_abs (2 * (dsinc u - dsinc (2 * Ω - u)) * dsinc (2 * Ω - 2 * u)),
      neg_le_abs (4 * (sinc u + sinc (2 * Ω - u)) * ddsinc (2 * Ω - 2 * u))]
  · rw [em]
    linarith only [P1m, Q2m, Q3m, Q4m, neg_le_abs (2 * ddsinc (2 * Ω - u) * (1 - sinc (2 * Ω - 2 * u))),
      le_abs_self (2 * (dsinc u + dsinc (2 * Ω - u)) * dsinc (2 * Ω - 2 * u)),
      le_abs_self (4 * (sinc u - sinc (2 * Ω - u)) * ddsinc (2 * Ω - 2 * u))]

theorem signCond_of_ge (Ω : ℝ) (hΩ : 6 * π ≤ Ω) : SignCond Ω := by
  have hd := dN_neg_of_ge Ω hΩ
  have hp := sign_of_deriv_neg (Nplus Ω) (dNplus Ω) (π / 2) (fun x => hasDerivAt_Nplus Ω x)
    (Nplus_zero Ω) (fun x hx => (hd x hx).1)
  have hm := sign_of_deriv_neg (Nminus Ω) (dNminus Ω) (π / 2) (fun x => hasDerivAt_Nminus Ω x)
    (Nminus_zero Ω) (fun x hx => (hd x hx).2)
  unfold SignCond
  intro u hu
  exact ⟨fun h => ⟨hp.1 u ⟨h, hu.2⟩, hm.1 u ⟨h, hu.2⟩⟩, fun h => ⟨hp.2 u ⟨hu.1, h⟩, hm.2 u ⟨hu.1, h⟩⟩⟩

/-- **(a) Reach, real line.** For a target at least one step from zero frequency, if the sign condition holds, a
  real line with best-response coefficients that starts within half a step reaches the target.
  (Proof idea: by `brFieldReal_eq` and `half_step_pos`, `F = κ · brFieldReal` is `< 0` on `(0, π/2]`, `> 0` on
  `[-π/2, 0)`, `F(0) = 0` and `F` is continuous on `[-π/2, π/2]`; apply `flow_tendsto_left`, `flow_tendsto_right`,
  and `flow_const_of_sign` for `u(0) = 0`.) -/
theorem real_br_reach (κ Ω ψ : ℝ) (hκ : 0 < κ) (hΩ : π ≤ Ω) (hS : SignCond Ω)
    (u : ℝ → ℝ) (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * brFieldReal Ω ψ (u t)) t)
    (h0 : |u 0| ≤ π / 2) :
    Tendsto u atTop (𝓝 0) := by
  set F : ℝ → ℝ := fun v => κ * brFieldReal Ω ψ v with hF
  have hpi := Real.pi_pos
  have hcont : ContinuousOn F (Icc (-(π / 2)) (π / 2)) :=
    continuousOn_const.mul (continuousOn_brFieldReal Ω ψ hΩ)
  have hsign : ∀ v ∈ Icc (-(π / 2)) (π / 2), (0 < v → F v < 0) ∧ (v < 0 → 0 < F v) := by
    intro v hv
    have hv' : |v| ≤ π / 2 := abs_le.mpr ⟨hv.1, hv.2⟩
    obtain ⟨hab, hamb, hc⟩ := half_step_pos Ω v hΩ hv'
    have hfe := brFieldReal_eq Ω ψ v hΩ hv'
    have hc' := abs_lt.mp hc
    have d1 : 0 < (1 + sinc (2 * Ω - 2 * v)) ^ 2 := pow_pos (by linarith [hc'.1]) 2
    have d2 : 0 < (1 - sinc (2 * Ω - 2 * v)) ^ 2 := pow_pos (by linarith [hc'.2]) 2
    have cs := sq_nonneg (Real.cos ψ)
    have ss := sq_nonneg (Real.sin ψ)
    have pyth := Real.cos_sq_add_sin_sq ψ
    obtain ⟨hp, hn⟩ := hS v hv
    set t1 := (sinc v + sinc (2 * Ω - v)) * Nplus Ω v / (1 + sinc (2 * Ω - 2 * v)) ^ 2 with ht1
    set t2 := (sinc v - sinc (2 * Ω - v)) * Nminus Ω v / (1 - sinc (2 * Ω - 2 * v)) ^ 2 with ht2
    have hfe' : brFieldReal Ω ψ v = (Real.cos ψ ^ 2 * t1 + Real.sin ψ ^ 2 * t2) / 2 := by
      rw [hfe, ht1, ht2]; ring
    constructor
    · intro h
      obtain ⟨n1, n2⟩ := hp h
      have a1 : t1 < 0 := div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hab n1) d1
      have a2 : t2 < 0 := div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hamb n2) d2
      have m1 := mul_le_mul_of_nonneg_left (le_max_left t1 t2) cs
      have m2 := mul_le_mul_of_nonneg_left (le_max_right t1 t2) ss
      have hmx : max t1 t2 < 0 := max_lt a1 a2
      have e : Real.cos ψ ^ 2 * max t1 t2 + Real.sin ψ ^ 2 * max t1 t2 = max t1 t2 := by
        rw [← add_mul, pyth, one_mul]
      show κ * brFieldReal Ω ψ v < 0
      rw [hfe']
      exact mul_neg_of_pos_of_neg hκ (by linarith)
    · intro h
      obtain ⟨n1, n2⟩ := hn h
      have a1 : 0 < t1 := div_pos (mul_pos hab n1) d1
      have a2 : 0 < t2 := div_pos (mul_pos hamb n2) d2
      have m1 := mul_le_mul_of_nonneg_left (min_le_left t1 t2) cs
      have m2 := mul_le_mul_of_nonneg_left (min_le_right t1 t2) ss
      have hmn : 0 < min t1 t2 := lt_min a1 a2
      have e : Real.cos ψ ^ 2 * min t1 t2 + Real.sin ψ ^ 2 * min t1 t2 = min t1 t2 := by
        rw [← add_mul, pyth, one_mul]
      show 0 < κ * brFieldReal Ω ψ v
      rw [hfe']
      exact mul_pos hκ (by linarith)
  have hF0 : F 0 = 0 := by
    show κ * brFieldReal Ω ψ 0 = 0
    rw [brFieldReal_eq Ω ψ 0 hΩ (by rw [abs_zero]; positivity), Nplus_zero, Nminus_zero]
    ring
  have h0' := abs_le.mp h0
  have hu' : ∀ t, 0 ≤ t → HasDerivAt u (F (u t)) t := hu
  rcases lt_trichotomy (u 0) 0 with hlt | heq | hgt
  · exact flow_tendsto_right F (-(π / 2)) 0 (π / 2) (by linarith) (by linarith)
      (fun v hv => (hsign v ⟨hv.1, by linarith [hv.2]⟩).2 hv.2) hF0
      (fun v hv => (hsign v ⟨by linarith [hv.1], by linarith [hv.2]⟩).1 hv.1)
      (hcont.mono (Icc_subset_Icc le_rfl (by linarith))) u hu' ⟨h0'.1, hlt⟩
  · have hc := flow_const_of_sign F u hu' 0 (π / 2) (by linarith)
      (fun v hv => (hsign v ⟨by linarith [hv.1], by linarith [hv.2]⟩).1 hv.1)
      (fun v hv => (hsign v ⟨by linarith [hv.1], by linarith [hv.2]⟩).2 hv.2) heq
    rw [tendsto_congr' (Filter.eventually_atTop.mpr ⟨0, fun t ht => hc t ht⟩)]
    exact tendsto_const_nhds
  · exact flow_tendsto_left F 0 (π / 2) (π / 2) (by linarith) (by linarith)
      (fun v hv => (hsign v ⟨by linarith [hv.1], hv.2⟩).1 hv.1) hF0
      (fun v hv => (hsign v ⟨by linarith [hv.1], by linarith [hv.2]⟩).2 hv.2)
      (hcont.mono (Icc_subset_Icc (by linarith) le_rfl)) u hu' ⟨hgt, h0'.2⟩

/-- **(a) Reach, real line, far from zero frequency** (no further hypothesis): for `Ω ≥ 6π`. -/
theorem real_br_reach_far (κ Ω ψ : ℝ) (hκ : 0 < κ) (hΩ : 6 * π ≤ Ω)
    (u : ℝ → ℝ) (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * brFieldReal Ω ψ (u t)) t)
    (h0 : |u 0| ≤ π / 2) :
    Tendsto u atTop (𝓝 0) := by
  exact real_br_reach κ Ω ψ hκ (by linarith [Real.pi_pos]) (signCond_of_ge Ω hΩ) u hu h0

end RealLine

end Resolution


/-! ======================================================================================================
   Part `RealLineConst`: Proposition 3(a) with the constant term at its best response
   ====================================================================================================== -/

/-!
# Real line with a best-response constant term (Proposition 3(a), constant included)

Extends the part `RealLine` above. There, the best response of the real line
`d + A cos(νx + φ)` is taken over `A` and `φ` with `d = 0`. Here `d` is at its best response too.

With `a = s(u)`, `b = s(2Ω - u)`, `c = s(2Ω - 2u)`, `s₁ = s(Ω - u)` (overlap of the line with the constant) and
`s₀ = s(Ω)` (overlap of the target with the constant), minimising over `d` and then over `A cos φ` (a Schur
complement) gives

  `ℓ* = (1 + cos 2ψ s(2Ω) - 2 cos²ψ (s₀² + R²/D) - sin²ψ (a - b)²/(1 - c)) / 2`,
  `R = (a + b)/2 - s₀ s₁`, `D = (1 + c)/2 - s₁²` (the variance of `cos νx` over the window).

The odd part (`sin`) does not see the constant and is unchanged, so its numerator is `Nminus` of `RealLine`.
The even part's numerator is `Nconst = 2 R' D - R D'`.

Main results:
* `realBrLossConst_is_min`: the closed form is the minimum over `A`, `φ`, `d` and is attained.
* `real_br_reach_const`: reach from half a step, given the sign conditions `SignCondEven Ω` (new, even part)
  and `SignCond Ω` (from `RealLine`; only its `Nminus` half is used).
* `signCondEven_of_ge`: `SignCondEven Ω` for `Ω ≥ 8π` (analytic). For `π ≤ Ω ≤ 8π` it is verified by interval
  arithmetic in `certify_signcond_const.py`, in the form of `signCondEven_of_parts` with `r = π/8`.
* `real_br_reach_const_nu`: the statement for the line frequency `ν` itself, WITHOUT the hypothesis `ν ≠ 0`:
  the field points inward at `±π/2`, so the line stays within half a step and never reaches zero frequency.
* `real_br_reach_const_far_nu`: the same for `ωT ≥ 8π` with no further hypothesis.
-/

noncomputable section

namespace Resolution

section RealLineConst

open Real Set Filter Topology

/-! ### Small helpers -/

lemma rlc_abs_mul_le {x y X Y : ℝ} (hx : |x| ≤ X) (hy : |y| ≤ Y) : |x * y| ≤ X * Y := by
  rw [abs_mul]
  exact mul_le_mul hx hy (abs_nonneg y) ((abs_nonneg x).trans hx)

lemma rlc_abs_add_le {x y X Y : ℝ} (hx : |x| ≤ X) (hy : |y| ≤ Y) : |x + y| ≤ X + Y := by
  have h1 := abs_le.mp hx
  have h2 := abs_le.mp hy
  exact abs_le.mpr ⟨by linarith [h1.1, h2.1], by linarith [h1.2, h2.2]⟩

lemma rlc_abs_sub_le {x y X Y : ℝ} (hx : |x| ≤ X) (hy : |y| ≤ Y) : |x - y| ≤ X + Y := by
  have h1 := abs_le.mp hx
  have h2 := abs_le.mp hy
  exact abs_le.mpr ⟨by linarith [h1.1, h2.2], by linarith [h1.2, h2.1]⟩

/-! ### The even part: residual `R`, variance `D` and their derivatives -/

/-- `R = (a + b)/2 - s₀ s₁`. -/
def resC (Ω u : ℝ) : ℝ := (sinc u + sinc (2 * Ω - u)) / 2 - sinc Ω * sinc (Ω - u)

/-- `R'`. -/
def dresC (Ω u : ℝ) : ℝ := (dsinc u - dsinc (2 * Ω - u)) / 2 + sinc Ω * dsinc (Ω - u)

/-- `R''`. -/
def ddresC (Ω u : ℝ) : ℝ := (ddsinc u + ddsinc (2 * Ω - u)) / 2 - sinc Ω * ddsinc (Ω - u)

/-- `D = (1 + c)/2 - s₁²`, the variance of `cos νx` over the window. -/
def varC (Ω u : ℝ) : ℝ := (1 + sinc (2 * Ω - 2 * u)) / 2 - sinc (Ω - u) * sinc (Ω - u)

/-- `D'`. -/
def dvarC (Ω u : ℝ) : ℝ := -dsinc (2 * Ω - 2 * u) + 2 * sinc (Ω - u) * dsinc (Ω - u)

/-- `D''`. -/
def ddvarC (Ω u : ℝ) : ℝ :=
  2 * ddsinc (2 * Ω - 2 * u) - 2 * (dsinc (Ω - u) * dsinc (Ω - u) + sinc (Ω - u) * ddsinc (Ω - u))

/-- Numerator of the even part of the best-response field: `N₀ = 2 R' D - R D'`. -/
def Nconst (Ω u : ℝ) : ℝ := 2 * dresC Ω u * varC Ω u - resC Ω u * dvarC Ω u

/-- `N₀' = 2 R'' D + R' D' - R D''`. -/
def dNconst (Ω u : ℝ) : ℝ := 2 * ddresC Ω u * varC Ω u + dresC Ω u * dvarC Ω u - resC Ω u * ddvarC Ω u

theorem hasDerivAt_resC (Ω u : ℝ) : HasDerivAt (resC Ω) (dresC Ω u) u := by
  have sa := hasDerivAt_sinc u
  have sb := hasDerivAt_comp_sub_one sinc dsinc hasDerivAt_sinc (2 * Ω) u
  have s1 := hasDerivAt_comp_sub_one sinc dsinc hasDerivAt_sinc Ω u
  have H := ((sa.add sb).div_const 2).sub (s1.const_mul (sinc Ω))
  exact H.congr_deriv (by unfold dresC; ring)

theorem hasDerivAt_dresC (Ω u : ℝ) : HasDerivAt (dresC Ω) (ddresC Ω u) u := by
  have da := hasDerivAt_dsinc u
  have db := hasDerivAt_comp_sub_one dsinc ddsinc hasDerivAt_dsinc (2 * Ω) u
  have d1 := hasDerivAt_comp_sub_one dsinc ddsinc hasDerivAt_dsinc Ω u
  have H := ((da.sub db).div_const 2).add (d1.const_mul (sinc Ω))
  exact H.congr_deriv (by unfold ddresC; ring)

theorem hasDerivAt_varC (Ω u : ℝ) : HasDerivAt (varC Ω) (dvarC Ω u) u := by
  have sc := hasDerivAt_comp_sub_mul sinc dsinc hasDerivAt_sinc (2 * Ω) 2 u
  have s1 := hasDerivAt_comp_sub_one sinc dsinc hasDerivAt_sinc Ω u
  have H := ((sc.const_add 1).div_const 2).sub (s1.mul s1)
  exact H.congr_deriv (by unfold dvarC; ring)

theorem hasDerivAt_dvarC (Ω u : ℝ) : HasDerivAt (dvarC Ω) (ddvarC Ω u) u := by
  have dc := hasDerivAt_comp_sub_mul dsinc ddsinc hasDerivAt_dsinc (2 * Ω) 2 u
  have s1 := hasDerivAt_comp_sub_one sinc dsinc hasDerivAt_sinc Ω u
  have d1 := hasDerivAt_comp_sub_one dsinc ddsinc hasDerivAt_dsinc Ω u
  have H := dc.neg.add ((s1.const_mul 2).mul d1)
  exact H.congr_deriv (by unfold ddvarC; ring)

theorem hasDerivAt_Nconst (Ω u : ℝ) : HasDerivAt (Nconst Ω) (dNconst Ω u) u := by
  have hR := hasDerivAt_resC Ω u
  have hR1 := hasDerivAt_dresC Ω u
  have hD := hasDerivAt_varC Ω u
  have hD1 := hasDerivAt_dvarC Ω u
  have H := ((hR1.const_mul 2).mul hD).sub (hR.mul hD1)
  exact H.congr_deriv (by unfold dNconst; ring)

lemma continuous_resC (Ω : ℝ) : Continuous (resC Ω) :=
  continuous_iff_continuousAt.mpr fun x => (hasDerivAt_resC Ω x).continuousAt

lemma continuous_varC (Ω : ℝ) : Continuous (varC Ω) :=
  continuous_iff_continuousAt.mpr fun x => (hasDerivAt_varC Ω x).continuousAt

lemma continuous_Nconst (Ω : ℝ) : Continuous (Nconst Ω) :=
  continuous_iff_continuousAt.mpr fun x => (hasDerivAt_Nconst Ω x).continuousAt

lemma continuous_Nminus (Ω : ℝ) : Continuous (Nminus Ω) :=
  continuous_iff_continuousAt.mpr fun x => (hasDerivAt_Nminus Ω x).continuousAt

/-- `N₀(0) = 0`: at `u = 0`, `R = D` and `R' = D'/2`. -/
theorem Nconst_zero (Ω : ℝ) : Nconst Ω 0 = 0 := by
  simp only [Nconst, dresC, resC, varC, dvarC, sub_zero, mul_zero, dsinc_zero, sinc_zero]
  ring

/-! ### Positivity of `D` and `R` on half a step -/

/-- `D > 0` for `z = νT ≥ π/2`. With `s = sin z`, `c = cos z`: `2 z² D = z² + z s c - 2 s²`.
  (Proof idea: for `z ≥ 1.69`, `z s c ≥ -z/2` and `s² ≤ 1`; for `π/2 ≤ z < 1.69`, `c ≤ 0`, `s ≤ 1` give
  `s c ≥ c ≥ -(z - π/2)`, so `2 z² D ≥ z π/2 - 2 ≥ π²/4 - 2 > 0`.) -/
lemma var_pos_of_ge {z : ℝ} (hz : π / 2 ≤ z) : 0 < (1 + sinc (2 * z)) / 2 - sinc z * sinc z := by
  have hpi := Real.pi_gt_d2
  have hz0 : 0 < z := by linarith
  have hz0' := hz0.ne'
  have h2z : 2 * z ≠ 0 := by positivity
  have e : (1 + sinc (2 * z)) / 2 - sinc z * sinc z
      = (z ^ 2 + z * (Real.sin z * Real.cos z) - 2 * Real.sin z ^ 2) / (2 * z ^ 2) := by
    rw [sinc_of_ne h2z, sinc_of_ne hz0', Real.sin_two_mul]
    field_simp
  rw [e]
  apply div_pos _ (by positivity)
  have hs2 : Real.sin z ^ 2 ≤ 1 := by
    nlinarith [Real.sin_sq_add_cos_sq z, sq_nonneg (Real.cos z)]
  rcases le_or_gt (1.69 : ℝ) z with hbig | hsmall
  · have hsc : -(1 / 2) ≤ Real.sin z * Real.cos z := by
      nlinarith [sq_nonneg (Real.sin z + Real.cos z), Real.sin_sq_add_cos_sq z]
    have h1 : -(z / 2) ≤ z * (Real.sin z * Real.cos z) := by
      nlinarith [mul_nonneg hz0.le (by linarith : (0:ℝ) ≤ Real.sin z * Real.cos z + 1 / 2)]
    nlinarith [mul_nonneg (sub_nonneg.mpr hbig) (by linarith : (0:ℝ) ≤ z + 1.19)]
  · have hcos : Real.cos z ≤ 0 := Real.cos_nonpos_of_pi_div_two_le_of_le hz (by linarith)
    have hsin1 : Real.sin z ≤ 1 := Real.sin_le_one z
    have hcosl : -(z - π / 2) ≤ Real.cos z := by
      have h := Real.sin_le (by linarith : (0:ℝ) ≤ z - π / 2)
      rw [Real.sin_sub_pi_div_two] at h
      linarith
    have h1 : Real.cos z ≤ Real.sin z * Real.cos z := by
      nlinarith [mul_nonneg_of_nonpos_of_nonpos hcos (by linarith : Real.sin z - 1 ≤ 0)]
    have h2 : z * Real.cos z ≤ z * (Real.sin z * Real.cos z) := mul_le_mul_of_nonneg_left h1 hz0.le
    have h3 := mul_le_mul_of_nonneg_left hcosl hz0.le
    have h4 := mul_le_mul_of_nonneg_right hz Real.pi_pos.le
    have hpi2 : 9 < π * π := by nlinarith
    nlinarith

/-- `D > 0` on half a step around a target at least one step from zero frequency. -/
lemma varC_pos (Ω u : ℝ) (hΩ : π ≤ Ω) (hu : |u| ≤ π / 2) : 0 < varC Ω u := by
  have hu' := abs_le.mp hu
  unfold varC
  rw [show 2 * Ω - 2 * u = 2 * (Ω - u) by ring]
  exact var_pos_of_ge (by linarith)

/-- `R > 0` on half a step around a target at least one step from zero frequency.
  (Proof idea: `a ≥ 2/π ≥ 0.6349`, `|b| ≤ 1/(3π/2) ≤ 0.2124`, `|s₀| ≤ 1/π ≤ 0.3185`, `|s₁| ≤ 1/(π/2) ≤ 0.6370`;
  `R ≥ (0.6349 - 0.2124)/2 - 0.3185 · 0.6370 > 0.008`.) -/
lemma resC_pos (Ω u : ℝ) (hΩ : π ≤ Ω) (hu : |u| ≤ π / 2) : 0 < resC Ω u := by
  have hu' := abs_le.mp hu
  have p1 := Real.pi_gt_d2
  have p2 := Real.pi_lt_d2
  have hpi := Real.pi_pos
  have ha := sinc_ge_of_half_step hu
  have ha' : (0.6349 : ℝ) ≤ 2 / π := by rw [le_div_iff₀ hpi]; nlinarith
  have hz2 : 3 * π / 2 ≤ 2 * Ω - u := by linarith
  have hb := abs_le.mp (abs_sinc_le_inv_of_le (by positivity) hz2)
  have hb' : 1 / (3 * π / 2) ≤ (0.2124 : ℝ) := by rw [div_le_iff₀ (by positivity)]; nlinarith
  have hs0 := abs_sinc_le_inv_of_le hpi hΩ
  have hs0' : 1 / π ≤ (0.3185 : ℝ) := by rw [div_le_iff₀ hpi]; nlinarith
  have hz1 : π / 2 ≤ Ω - u := by linarith
  have hs1 := abs_sinc_le_inv_of_le (by positivity) hz1
  have hs1' : 1 / (π / 2) ≤ (0.6370 : ℝ) := by rw [div_le_iff₀ (by positivity)]; nlinarith
  have hprod : |sinc Ω * sinc (Ω - u)| ≤ 0.3185 * 0.6370 :=
    rlc_abs_mul_le (hs0.trans hs0') (hs1.trans hs1')
  have hp := le_abs_self (sinc Ω * sinc (Ω - u))
  unfold resC
  linarith [hb.1]

/-! ### The best-response loss with constant -/

/-- Closed-form minimum of the real-line loss over `A`, `φ` and the constant `d`. -/
def realBrLossConst (Ω ψ u : ℝ) : ℝ :=
  (1 + Real.cos (2 * ψ) * sinc (2 * Ω)
    - 2 * Real.cos ψ ^ 2 * (sinc Ω * sinc Ω + resC Ω u * resC Ω u / varC Ω u)
    - Real.sin ψ ^ 2 * ((sinc u - sinc (2 * Ω - u)) * (sinc u - sinc (2 * Ω - u)))
        / (1 - sinc (2 * Ω - 2 * u))) / 2

/-- The real-line loss in Cartesian coefficients `A cos φ`, `A sin φ`, with the constant `d`. -/
lemma realLoss_dpq (Ω ψ A φ d u : ℝ) :
    realLoss Ω ψ A φ d u =
      d ^ 2 + 2 * d * (A * Real.cos φ) * sinc (Ω - u) - 2 * d * Real.cos ψ * sinc Ω
        + (A * Real.cos φ) ^ 2 * (1 + sinc (2 * Ω - 2 * u)) / 2
        + (A * Real.sin φ) ^ 2 * (1 - sinc (2 * Ω - 2 * u)) / 2
        - A * Real.cos φ * Real.cos ψ * (sinc u + sinc (2 * Ω - u))
        - A * Real.sin φ * Real.sin ψ * (sinc u - sinc (2 * Ω - u))
        + (1 + Real.cos (2 * ψ) * sinc (2 * Ω)) / 2 := by
  unfold realLoss
  rw [Real.cos_sub, Real.cos_add, Real.cos_two_mul φ]
  linear_combination (-(A ^ 2 / 2) * (1 - sinc (2 * Ω - 2 * u))) * Real.sin_sq_add_cos_sq φ

/-- Completing the squares in `d`, then `P`, then `Q` (identity checked symbolically). -/
lemma complete_sq_const (P Q C S a b c k s s0 d : ℝ)
    (hD : (1 + c) / 2 - s * s ≠ 0) (h2 : 1 - c ≠ 0) :
    d ^ 2 + 2 * d * P * s - 2 * d * C * s0 + P ^ 2 * (1 + c) / 2 + Q ^ 2 * (1 - c) / 2
        - P * C * (a + b) - Q * S * (a - b) + k / 2
      = (k - 2 * C ^ 2 * (s0 * s0 + ((a + b) / 2 - s0 * s) * ((a + b) / 2 - s0 * s) / ((1 + c) / 2 - s * s))
          - S ^ 2 * ((a - b) * (a - b)) / (1 - c)) / 2
        + (d + P * s - C * s0) ^ 2
        + ((1 + c) / 2 - s * s) * (P - C * ((a + b) / 2 - s0 * s) / ((1 + c) / 2 - s * s)) ^ 2
        + (1 - c) / 2 * (Q - S * (a - b) / (1 - c)) ^ 2 := by
  have e1 : ((1 + c) / 2 - s * s) * ((1 + c) / 2 - s * s)⁻¹ = 1 := mul_inv_cancel₀ hD
  have e2 : (1 - c) * (1 - c)⁻¹ = 1 := mul_inv_cancel₀ h2
  linear_combination (2 * P * C * ((a + b) / 2 - s0 * s)
      - C ^ 2 * ((a + b) / 2 - s0 * s) ^ 2 * ((1 + c) / 2 - s * s)⁻¹) * e1
    + (Q * S * (a - b) - S ^ 2 * (a - b) ^ 2 * (1 - c)⁻¹ / 2) * e2

/-- **(a) Best response with constant.** Where `D > 0` and `|c| < 1` (in particular on half a step, by
  `varC_pos` and `half_step_pos`), `realBrLossConst` is the minimum of `realLoss` over `A`, `φ` and `d`,
  and it is attained. -/
theorem realBrLossConst_is_min (Ω ψ u : ℝ) (hD : 0 < varC Ω u) (hc : |sinc (2 * Ω - 2 * u)| < 1) :
    (∀ A φ d, realBrLossConst Ω ψ u ≤ realLoss Ω ψ A φ d u) ∧
      ∃ A φ d, realBrLossConst Ω ψ u = realLoss Ω ψ A φ d u := by
  have hc' := abs_lt.mp hc
  have h2 : 0 < 1 - sinc (2 * Ω - 2 * u) := by linarith [hc'.2]
  have hD' : (1 + sinc (2 * Ω - 2 * u)) / 2 - sinc (Ω - u) * sinc (Ω - u) ≠ 0 := hD.ne'
  have key : ∀ A φ d, realLoss Ω ψ A φ d u = realBrLossConst Ω ψ u
      + (d + A * Real.cos φ * sinc (Ω - u) - Real.cos ψ * sinc Ω) ^ 2
      + varC Ω u * (A * Real.cos φ - Real.cos ψ * resC Ω u / varC Ω u) ^ 2
      + (1 - sinc (2 * Ω - 2 * u)) / 2 *
          (A * Real.sin φ - Real.sin ψ * (sinc u - sinc (2 * Ω - u)) / (1 - sinc (2 * Ω - 2 * u))) ^ 2 := by
    intro A φ d
    have H := complete_sq_const (A * Real.cos φ) (A * Real.sin φ) (Real.cos ψ) (Real.sin ψ) (sinc u)
      (sinc (2 * Ω - u)) (sinc (2 * Ω - 2 * u)) (1 + Real.cos (2 * ψ) * sinc (2 * Ω)) (sinc (Ω - u))
      (sinc Ω) d hD' h2.ne'
    rw [realLoss_dpq]
    unfold realBrLossConst resC varC
    linear_combination H
  refine ⟨fun A φ d => ?_, ?_⟩
  · rw [key A φ d]
    have hX := sq_nonneg (d + A * Real.cos φ * sinc (Ω - u) - Real.cos ψ * sinc Ω)
    have hY := mul_nonneg hD.le (sq_nonneg (A * Real.cos φ - Real.cos ψ * resC Ω u / varC Ω u))
    have hZ := mul_nonneg (div_nonneg h2.le (by norm_num : (0:ℝ) ≤ 2))
      (sq_nonneg (A * Real.sin φ - Real.sin ψ * (sinc u - sinc (2 * Ω - u)) / (1 - sinc (2 * Ω - 2 * u))))
    linarith
  · set z : ℂ := ⟨Real.cos ψ * resC Ω u / varC Ω u,
      Real.sin ψ * (sinc u - sinc (2 * Ω - u)) / (1 - sinc (2 * Ω - 2 * u))⟩ with hz
    refine ⟨‖z‖, Complex.arg z,
      Real.cos ψ * sinc Ω - ‖z‖ * Real.cos (Complex.arg z) * sinc (Ω - u), ?_⟩
    rw [key, Complex.norm_mul_cos_arg, Complex.norm_mul_sin_arg]
    simp [hz]

/-- `ℓ*(0) = 0`: the best-response line with constant fits the target exactly at the target.
  (Not used below; the sign argument uses `Nconst_zero`.) -/
theorem realBrLossConst_zero (Ω ψ : ℝ) (hΩ : π ≤ Ω) : realBrLossConst Ω ψ 0 = 0 := by
  have h00 : |(0:ℝ)| ≤ π / 2 := by rw [abs_zero]; positivity
  have hD := varC_pos Ω 0 hΩ h00
  obtain ⟨_, _, hc⟩ := half_step_pos Ω 0 hΩ h00
  have hc' := abs_lt.mp hc
  have h2 : 0 < 1 - sinc (2 * Ω - 2 * 0) := by linarith [hc'.2]
  unfold varC at hD
  unfold realBrLossConst resC varC
  simp only [sub_zero, mul_zero, sinc_zero] at hD h2 ⊢
  have hD' := hD.ne'
  have h2' := h2.ne'
  rw [Real.cos_two_mul, Real.sin_sq]
  field_simp
  ring

/-- Field of the gap with best-response coefficients and constant, divided by `T²` (`= -∂_u ℓ*`). -/
def brFieldConst (Ω ψ u : ℝ) : ℝ :=
  Real.cos ψ ^ 2 * resC Ω u * Nconst Ω u / (varC Ω u * varC Ω u)
    + Real.sin ψ ^ 2 * (sinc u - sinc (2 * Ω - u)) * Nminus Ω u
        / (2 * ((1 - sinc (2 * Ω - 2 * u)) * (1 - sinc (2 * Ω - 2 * u))))

/-- `∂_u ℓ* = -brFieldConst` where `D ≠ 0` and `1 - c ≠ 0` (identity checked symbolically). -/
theorem realBrLossConst_hasDerivAt (Ω ψ u : ℝ) (hD : varC Ω u ≠ 0)
    (h2 : 1 - sinc (2 * Ω - 2 * u) ≠ 0) :
    HasDerivAt (realBrLossConst Ω ψ) (-(brFieldConst Ω ψ u)) u := by
  have sa := hasDerivAt_sinc u
  have sb := hasDerivAt_comp_sub_one sinc dsinc hasDerivAt_sinc (2 * Ω) u
  have sc := hasDerivAt_comp_sub_mul sinc dsinc hasDerivAt_sinc (2 * Ω) 2 u
  have hR := hasDerivAt_resC Ω u
  have hV := hasDerivAt_varC Ω u
  have H := ((((((hR.mul hR).div hV hD).const_add (sinc Ω * sinc Ω)).const_mul
      (2 * Real.cos ψ ^ 2)).const_sub (1 + Real.cos (2 * ψ) * sinc (2 * Ω))).sub
      ((((sa.sub sb).mul (sa.sub sb)).const_mul (Real.sin ψ ^ 2)).div (sc.const_sub 1) h2)).div_const 2
  have h2' : (1 - sinc (2 * Ω - 2 * u)) * (1 - sinc (2 * Ω - 2 * u)) ≠ 0 := mul_ne_zero h2 h2
  exact H.congr_deriv (by
    unfold brFieldConst Nconst Nminus
    simp only [Pi.mul_apply, Pi.sub_apply]
    first | ring1 | (field_simp; ring1))

/-! ### Sign condition for the even part -/

/-- The sign condition for the even part: on half a step, `N₀` points toward the target. -/
def SignCondEven (Ω : ℝ) : Prop :=
  ∀ u ∈ Icc (-(π / 2)) (π / 2), (0 < u → Nconst Ω u < 0) ∧ (u < 0 → 0 < Nconst Ω u)

/-- **Sign condition from two parts** (the form checked by interval arithmetic for `π ≤ Ω ≤ 8π`, `r = π/8`):
  `N₀' < 0` on `[-r, r]`, and `N₀` has the right sign on `r ≤ |u| ≤ π/2`. -/
theorem signCondEven_of_parts (Ω r : ℝ) (_hr : 0 < r) (_hr' : r ≤ π / 2)
    (hin : ∀ u ∈ Icc (-r) r, dNconst Ω u < 0)
    (hout : ∀ u ∈ Icc r (π / 2), Nconst Ω u < 0)
    (hout' : ∀ u ∈ Icc (-(π / 2)) (-r), 0 < Nconst Ω u) :
    SignCondEven Ω := by
  have hp := sign_of_deriv_neg (Nconst Ω) (dNconst Ω) r (fun x => hasDerivAt_Nconst Ω x)
    (Nconst_zero Ω) hin
  intro u hu
  constructor
  · intro hu0
    by_cases hur : u ≤ r
    · exact hp.1 u ⟨hu0, hur⟩
    · exact hout u ⟨le_of_lt (not_le.mp hur), hu.2⟩
  · intro hu0
    by_cases hur : -r ≤ u
    · exact hp.2 u ⟨hur, hu0⟩
    · exact hout' u ⟨hu.1, le_of_lt (not_le.mp hur)⟩

/-- For targets at least eight steps from zero frequency, `N₀' < 0` on half a step.
  (Proof idea: `N₀' = s''(u) D + (s''(2Ω-u) - 2 s₀ s''(Ω-u)) D + R' D' - R D''`. The main term is
  `≤ -0.12 · 0.487`; the arguments `Ω - u ≥ 23.5`, `2Ω - u ≥ 48.5`, `2Ω - 2u ≥ 47`, `Ω ≥ 25` bound the rest by
  `0.01294 + 0.00672 + 0.02689`; the margin is about `0.012`.) -/
theorem dNconst_neg_of_ge (Ω : ℝ) (hΩ : 8 * π ≤ Ω) :
    ∀ u ∈ Icc (-(π / 2)) (π / 2), dNconst Ω u < 0 := by
  intro u hu
  have hpi := Real.pi_gt_d2
  have hu' : |u| ≤ π / 2 := abs_le.mpr ⟨hu.1, hu.2⟩
  have hz1 : (23.5:ℝ) ≤ Ω - u := by linarith [hu.2]
  have hz2 : (48.5:ℝ) ≤ 2 * Ω - u := by linarith [hu.2]
  have hz3 : (47:ℝ) ≤ 2 * Ω - 2 * u := by linarith [hu.2]
  have hz0 : (25:ℝ) ≤ Ω := by linarith
  have s1b := (abs_sinc_le_inv_of_le (by norm_num) hz1).trans (by norm_num : (1:ℝ) / 23.5 ≤ 0.0426)
  have S1b := (abs_dsinc_le_gFar (by norm_num) hz1).trans (by norm_num [gFar] : gFar 23.5 ≤ 0.0444)
  have S2b := (abs_ddsinc_le_of_le (by norm_num) hz1).trans
    (by norm_num : ((23.5:ℝ) ^ 2 + 2 * 23.5 + 2) / 23.5 ^ 3 ≤ 0.0464)
  have bb := (abs_sinc_le_inv_of_le (by norm_num) hz2).trans (by norm_num : (1:ℝ) / 48.5 ≤ 0.0207)
  have B1b := (abs_dsinc_le_gFar (by norm_num) hz2).trans (by norm_num [gFar] : gFar 48.5 ≤ 0.0211)
  have B2b := (abs_ddsinc_le_of_le (by norm_num) hz2).trans
    (by norm_num : ((48.5:ℝ) ^ 2 + 2 * 48.5 + 2) / 48.5 ^ 3 ≤ 0.0215)
  have cb := (abs_sinc_le_inv_of_le (by norm_num) hz3).trans (by norm_num : (1:ℝ) / 47 ≤ 0.0213)
  have C1b := (abs_dsinc_le_gFar (by norm_num) hz3).trans (by norm_num [gFar] : gFar 47 ≤ 0.0218)
  have C2b := (abs_ddsinc_le_of_le (by norm_num) hz3).trans
    (by norm_num : ((47:ℝ) ^ 2 + 2 * 47 + 2) / 47 ^ 3 ≤ 0.0223)
  have s0b := (abs_sinc_le_inv_of_le (by norm_num) hz0).trans (by norm_num : (1:ℝ) / 25 ≤ 0.04)
  have A0b := abs_sinc_le_one u
  have A1b := abs_dsinc_le_half u
  have A2 : ddsinc u ≤ -0.12 := by linarith [ddsinc_le_on_half_step hu', m2_ge]
  -- bounds on D
  have s1sq := rlc_abs_mul_le s1b s1b
  have s1sq' := le_abs_self (sinc (Ω - u) * sinc (Ω - u))
  have s1sq0 := mul_self_nonneg (sinc (Ω - u))
  have cb' := abs_le.mp cb
  have hVlo : (0.487:ℝ) ≤ varC Ω u := by unfold varC; linarith [cb'.1]
  have hVhi : varC Ω u ≤ 0.513 := by unfold varC; linarith [cb'.2]
  -- K = s''(2Ω - u) - 2 s₀ s''(Ω - u)
  have hK : |ddsinc (2 * Ω - u) - 2 * sinc Ω * ddsinc (Ω - u)| ≤ 0.0215 + 2 * 0.04 * 0.0464 := by
    have h := rlc_abs_mul_le s0b S2b
    have e : 2 * sinc Ω * ddsinc (Ω - u) = 2 * (sinc Ω * ddsinc (Ω - u)) := by ring
    rw [e]
    have h2 : |2 * (sinc Ω * ddsinc (Ω - u))| ≤ 2 * (0.04 * 0.0464) := by
      rw [abs_mul, abs_two]; linarith
    have := rlc_abs_sub_le B2b h2
    linarith
  have hQ1 : |(ddsinc (2 * Ω - u) - 2 * sinc Ω * ddsinc (Ω - u)) * varC Ω u|
      ≤ (0.0215 + 2 * 0.04 * 0.0464) * 0.513 :=
    rlc_abs_mul_le hK (abs_le.mpr ⟨by linarith, hVhi⟩)
  -- bounds on R', D', R, D''
  have hdres : |dresC Ω u| ≤ (1 / 2 + 0.0211) / 2 + 0.04 * 0.0444 := by
    have h1 := rlc_abs_sub_le A1b B1b
    have h2 := rlc_abs_mul_le s0b S1b
    have h3 : |(dsinc u - dsinc (2 * Ω - u)) / 2| ≤ (1 / 2 + 0.0211) / 2 := by
      rw [abs_div, abs_two]; linarith
    unfold dresC
    exact rlc_abs_add_le h3 h2
  have hdvar : |dvarC Ω u| ≤ 0.0218 + 2 * (0.0426 * 0.0444) := by
    have h2 := rlc_abs_mul_le s1b S1b
    have h3 : |2 * sinc (Ω - u) * dsinc (Ω - u)| ≤ 2 * (0.0426 * 0.0444) := by
      rw [mul_assoc, abs_mul, abs_two]; linarith
    have h4 : |-dsinc (2 * Ω - 2 * u)| ≤ 0.0218 := by rw [abs_neg]; exact C1b
    unfold dvarC
    exact rlc_abs_add_le h4 h3
  have hres : |resC Ω u| ≤ (1 + 0.0207) / 2 + 0.04 * 0.0426 := by
    have h1 := rlc_abs_add_le A0b bb
    have h2 := rlc_abs_mul_le s0b s1b
    have h3 : |(sinc u + sinc (2 * Ω - u)) / 2| ≤ (1 + 0.0207) / 2 := by
      rw [abs_div, abs_two]; linarith
    unfold resC
    exact rlc_abs_sub_le h3 h2
  have hddvar : |ddvarC Ω u| ≤ 2 * 0.0223 + 2 * (0.0444 * 0.0444 + 0.0426 * 0.0464) := by
    have h1 := rlc_abs_mul_le S1b S1b
    have h2 := rlc_abs_mul_le s1b S2b
    have h3 := rlc_abs_add_le h1 h2
    have h4 : |2 * ddsinc (2 * Ω - 2 * u)| ≤ 2 * 0.0223 := by
      rw [abs_mul, abs_two]; linarith
    have h5 : |2 * (dsinc (Ω - u) * dsinc (Ω - u) + sinc (Ω - u) * ddsinc (Ω - u))|
        ≤ 2 * (0.0444 * 0.0444 + 0.0426 * 0.0464) := by
      rw [abs_mul, abs_two]; linarith
    unfold ddvarC
    exact rlc_abs_sub_le h4 h5
  have hQ2 := rlc_abs_mul_le hdres hdvar
  have hQ3 := rlc_abs_mul_le hres hddvar
  have P1 : ddsinc u * varC Ω u ≤ -0.12 * 0.487 := by
    have h := mul_le_mul_of_nonneg_right A2 (by linarith : (0:ℝ) ≤ varC Ω u)
    linarith
  have e : dNconst Ω u = ddsinc u * varC Ω u
      + (ddsinc (2 * Ω - u) - 2 * sinc Ω * ddsinc (Ω - u)) * varC Ω u
      + dresC Ω u * dvarC Ω u - resC Ω u * ddvarC Ω u := by
    unfold dNconst ddresC; ring
  rw [e]
  linarith [le_abs_self ((ddsinc (2 * Ω - u) - 2 * sinc Ω * ddsinc (Ω - u)) * varC Ω u),
    le_abs_self (dresC Ω u * dvarC Ω u), neg_le_abs (resC Ω u * ddvarC Ω u)]

theorem signCondEven_of_ge (Ω : ℝ) (hΩ : 8 * π ≤ Ω) : SignCondEven Ω := by
  have hp := sign_of_deriv_neg (Nconst Ω) (dNconst Ω) (π / 2) (fun x => hasDerivAt_Nconst Ω x)
    (Nconst_zero Ω) (dNconst_neg_of_ge Ω hΩ)
  intro u hu
  exact ⟨fun h => hp.1 u ⟨h, hu.2⟩, fun h => hp.2 u ⟨hu.1, h⟩⟩

/-! ### Sign and continuity of the field -/

/-- On half a step, the field with constant points toward the target. -/
theorem brFieldConst_sign (Ω ψ : ℝ) (hΩ : π ≤ Ω) (hE : SignCondEven Ω) (hS : SignCond Ω) :
    ∀ v ∈ Icc (-(π / 2)) (π / 2), (0 < v → brFieldConst Ω ψ v < 0) ∧ (v < 0 → 0 < brFieldConst Ω ψ v) := by
  intro v hv
  have hv' : |v| ≤ π / 2 := abs_le.mpr ⟨hv.1, hv.2⟩
  obtain ⟨_, hamb, hc⟩ := half_step_pos Ω v hΩ hv'
  have hR := resC_pos Ω v hΩ hv'
  have hD := varC_pos Ω v hΩ hv'
  have hc' := abs_lt.mp hc
  have hm : 0 < 1 - sinc (2 * Ω - 2 * v) := by linarith [hc'.2]
  have d1 : 0 < varC Ω v * varC Ω v := mul_pos hD hD
  have d2 : 0 < 2 * ((1 - sinc (2 * Ω - 2 * v)) * (1 - sinc (2 * Ω - 2 * v))) :=
    mul_pos two_pos (mul_pos hm hm)
  have cs := sq_nonneg (Real.cos ψ)
  have ss := sq_nonneg (Real.sin ψ)
  have pyth := Real.cos_sq_add_sin_sq ψ
  set t1 := resC Ω v * Nconst Ω v / (varC Ω v * varC Ω v) with ht1
  set t2 := (sinc v - sinc (2 * Ω - v)) * Nminus Ω v
    / (2 * ((1 - sinc (2 * Ω - 2 * v)) * (1 - sinc (2 * Ω - 2 * v)))) with ht2
  have hfe : brFieldConst Ω ψ v = Real.cos ψ ^ 2 * t1 + Real.sin ψ ^ 2 * t2 := by
    rw [ht1, ht2]; unfold brFieldConst; ring
  constructor
  · intro h
    have n1 := (hE v hv).1 h
    have n2 := ((hS v hv).1 h).2
    have a1 : t1 < 0 := div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hR n1) d1
    have a2 : t2 < 0 := div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hamb n2) d2
    have m1 := mul_le_mul_of_nonneg_left (le_max_left t1 t2) cs
    have m2 := mul_le_mul_of_nonneg_left (le_max_right t1 t2) ss
    have hmx : max t1 t2 < 0 := max_lt a1 a2
    have e : Real.cos ψ ^ 2 * max t1 t2 + Real.sin ψ ^ 2 * max t1 t2 = max t1 t2 := by
      rw [← add_mul, pyth, one_mul]
    rw [hfe]
    linarith
  · intro h
    have n1 := (hE v hv).2 h
    have n2 := ((hS v hv).2 h).2
    have a1 : 0 < t1 := div_pos (mul_pos hR n1) d1
    have a2 : 0 < t2 := div_pos (mul_pos hamb n2) d2
    have m1 := mul_le_mul_of_nonneg_left (min_le_left t1 t2) cs
    have m2 := mul_le_mul_of_nonneg_left (min_le_right t1 t2) ss
    have hmn : 0 < min t1 t2 := lt_min a1 a2
    have e : Real.cos ψ ^ 2 * min t1 t2 + Real.sin ψ ^ 2 * min t1 t2 = min t1 t2 := by
      rw [← add_mul, pyth, one_mul]
    rw [hfe]
    linarith

lemma continuousOn_brFieldConst (Ω ψ : ℝ) (hΩ : π ≤ Ω) :
    ContinuousOn (brFieldConst Ω ψ) (Icc (-(π / 2)) (π / 2)) := by
  intro x hx
  have hx' : |x| ≤ π / 2 := abs_le.mpr ⟨hx.1, hx.2⟩
  obtain ⟨_, _, hc⟩ := half_step_pos Ω x hΩ hx'
  have hc' := abs_lt.mp hc
  have hm : 0 < 1 - sinc (2 * Ω - 2 * x) := by linarith [hc'.2]
  have hD := varC_pos Ω x hΩ hx'
  have h1 : varC Ω x * varC Ω x ≠ 0 := (mul_pos hD hD).ne'
  have h2 : 2 * ((1 - sinc (2 * Ω - 2 * x)) * (1 - sinc (2 * Ω - 2 * x))) ≠ 0 :=
    (mul_pos two_pos (mul_pos hm hm)).ne'
  have hs := continuous_sinc
  have hR := continuous_resC Ω
  have hV := continuous_varC Ω
  have hN := continuous_Nconst Ω
  have hM := continuous_Nminus Ω
  apply ContinuousAt.continuousWithinAt
  unfold brFieldConst
  fun_prop (disch := assumption)

/-! ### Reach -/

/-- **(a) Reach, real line with constant.** For a target at least one step from zero frequency, if the sign
  conditions hold, a real line with best-response amplitude, phase and constant that starts within half a step
  reaches the target. -/
theorem real_br_reach_const (κ Ω ψ : ℝ) (hκ : 0 < κ) (hΩ : π ≤ Ω) (hE : SignCondEven Ω) (hS : SignCond Ω)
    (u : ℝ → ℝ) (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * brFieldConst Ω ψ (u t)) t)
    (h0 : |u 0| ≤ π / 2) :
    Tendsto u atTop (𝓝 0) := by
  set F : ℝ → ℝ := fun v => κ * brFieldConst Ω ψ v with hF
  have hpi := Real.pi_pos
  have hcont : ContinuousOn F (Icc (-(π / 2)) (π / 2)) :=
    continuousOn_const.mul (continuousOn_brFieldConst Ω ψ hΩ)
  have hsign : ∀ v ∈ Icc (-(π / 2)) (π / 2), (0 < v → F v < 0) ∧ (v < 0 → 0 < F v) := by
    intro v hv
    obtain ⟨h1, h2⟩ := brFieldConst_sign Ω ψ hΩ hE hS v hv
    exact ⟨fun h => mul_neg_of_pos_of_neg hκ (h1 h), fun h => mul_pos hκ (h2 h)⟩
  have hF0 : F 0 = 0 := by
    show κ * brFieldConst Ω ψ 0 = 0
    simp [brFieldConst, Nconst_zero, Nminus_zero]
  have h0' := abs_le.mp h0
  have hu' : ∀ t, 0 ≤ t → HasDerivAt u (F (u t)) t := hu
  rcases lt_trichotomy (u 0) 0 with hlt | heq | hgt
  · exact flow_tendsto_right F (-(π / 2)) 0 (π / 2) (by linarith) (by linarith)
      (fun v hv => (hsign v ⟨hv.1, by linarith [hv.2]⟩).2 hv.2) hF0
      (fun v hv => (hsign v ⟨by linarith [hv.1], by linarith [hv.2]⟩).1 hv.1)
      (hcont.mono (Icc_subset_Icc le_rfl (by linarith))) u hu' ⟨h0'.1, hlt⟩
  · have hc := flow_const_of_sign F u hu' 0 (π / 2) (by linarith)
      (fun v hv => (hsign v ⟨by linarith [hv.1], by linarith [hv.2]⟩).1 hv.1)
      (fun v hv => (hsign v ⟨by linarith [hv.1], by linarith [hv.2]⟩).2 hv.2) heq
    rw [tendsto_congr' (Filter.eventually_atTop.mpr ⟨0, fun t ht => hc t ht⟩)]
    exact tendsto_const_nhds
  · exact flow_tendsto_left F 0 (π / 2) (π / 2) (by linarith) (by linarith)
      (fun v hv => (hsign v ⟨by linarith [hv.1], hv.2⟩).1 hv.1) hF0
      (fun v hv => (hsign v ⟨by linarith [hv.1], by linarith [hv.2]⟩).2 hv.2)
      (hcont.mono (Icc_subset_Icc (by linarith) le_rfl)) u hu' ⟨hgt, h0'.2⟩

/-- **(a) Reach with constant, far from zero frequency** (no further hypothesis): for `Ω ≥ 8π`. -/
theorem real_br_reach_const_far (κ Ω ψ : ℝ) (hκ : 0 < κ) (hΩ : 8 * π ≤ Ω)
    (u : ℝ → ℝ) (hu : ∀ t, 0 ≤ t → HasDerivAt u (κ * brFieldConst Ω ψ (u t)) t)
    (h0 : |u 0| ≤ π / 2) :
    Tendsto u atTop (𝓝 0) :=
  real_br_reach_const κ Ω ψ hκ (by linarith [Real.pi_pos]) (signCondEven_of_ge Ω hΩ)
    (signCond_of_ge Ω (by linarith [Real.pi_pos])) u hu h0

/-- **(a) Reach with constant, in the line frequency, without assuming `ν ≠ 0`.** If `ν' = -∂_ν ℓ*` for
  `t ≥ 0` and the line starts within half a step of a target at least one step from zero frequency, then the gap
  `(ω - ν)T` tends to `0`.
  (Proof idea: `u = (ω - ν)T` is differentiable for `t ≥ 0`; wherever `|u| ≤ π/2` its derivative is
  `T² · brFieldConst(u)`, which is `< 0` at `π/2` and `> 0` at `-π/2`. The boundary form of the mean value
  inequality (`image_le_of_deriv_right_lt_deriv_boundary`) only needs the derivative where `u` touches the
  boundary, so `u` stays in `[-π/2, π/2]`; there `νT ≥ π/2 > 0`, and `real_br_reach_const` applies.) -/
theorem real_br_reach_const_nu (T ω ψ : ℝ) (hT : 0 < T) (hΩ : π ≤ ω * T)
    (hE : SignCondEven (ω * T)) (hS : SignCond (ω * T)) (ν : ℝ → ℝ)
    (hν : ∀ t, 0 ≤ t →
      HasDerivAt ν (-(deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν t))) t)
    (h0 : |(ω - ν 0) * T| ≤ π / 2) :
    Tendsto (fun t => (ω - ν t) * T) atTop (𝓝 0) := by
  obtain ⟨u, hudef⟩ : ∃ u : ℝ → ℝ, u = fun t => (ω - ν t) * T := ⟨_, rfl⟩
  have hu_eq : ∀ t, u t = (ω - ν t) * T := fun t => by rw [hudef]
  have hpi := Real.pi_pos
  have hT2 : 0 < T ^ 2 := by positivity
  -- the loss is differentiable in `μ` on half a step, with derivative `T · brFieldConst`
  have hd : ∀ μ : ℝ, |(ω - μ) * T| ≤ π / 2 →
      HasDerivAt (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T))
        (T * brFieldConst (ω * T) ψ ((ω - μ) * T)) μ := by
    intro μ hμ
    obtain ⟨_, _, hc⟩ := half_step_pos (ω * T) ((ω - μ) * T) hΩ hμ
    have hc' := abs_lt.mp hc
    have hD := (varC_pos (ω * T) ((ω - μ) * T) hΩ hμ).ne'
    have h2 : 1 - sinc (2 * (ω * T) - 2 * ((ω - μ) * T)) ≠ 0 :=
      (by linarith [hc'.2] : (0:ℝ) < 1 - sinc (2 * (ω * T) - 2 * ((ω - μ) * T))).ne'
    have hin : HasDerivAt (fun μ : ℝ => (ω - μ) * T) (-T) μ := by
      simpa using ((hasDerivAt_id μ).const_sub ω).mul_const T
    have := (realBrLossConst_hasDerivAt (ω * T) ψ ((ω - μ) * T) hD h2).comp μ hin
    convert this using 1
    ring
  -- `u` is differentiable for `t ≥ 0`
  have hG : ∀ t, 0 ≤ t → HasDerivAt u
      (deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν t) * T) t := by
    intro t ht
    rw [hudef]
    have h := ((hν t ht).const_sub ω).mul_const T
    convert h using 1
    ring
  -- on half a step the derivative is the field
  have hfield : ∀ t, 0 ≤ t → |u t| ≤ π / 2 →
      deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν t) * T
        = T ^ 2 * brFieldConst (ω * T) ψ (u t) := by
    intro t _ hut
    rw [hu_eq] at hut ⊢
    rw [(hd (ν t) hut).deriv]
    ring
  have hsgn := brFieldConst_sign (ω * T) ψ hΩ hE hS
  have htop : brFieldConst (ω * T) ψ (π / 2) < 0 :=
    (hsgn (π / 2) ⟨by linarith, le_rfl⟩).1 (by linarith)
  have hbot : 0 < brFieldConst (ω * T) ψ (-(π / 2)) :=
    (hsgn (-(π / 2)) ⟨le_rfl, by linarith⟩).2 (by linarith)
  have h0' := abs_le.mp h0
  -- upper barrier at `π/2`
  have up : ∀ t, 0 ≤ t → u t ≤ π / 2 := by
    intro t ht
    refine image_le_of_deriv_right_lt_deriv_boundary (a := 0) (b := t) (f := u)
      (f' := fun s => deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν s) * T)
      (B := fun _ => π / 2) (B' := fun _ => 0) ?_ ?_ ?_ (fun x => hasDerivAt_const x (π / 2)) ?_
      ⟨ht, le_rfl⟩
    · exact fun x hx => (hG x hx.1).continuousAt.continuousWithinAt
    · exact fun x hx => (hG x hx.1).hasDerivWithinAt
    · show u 0 ≤ π / 2
      rw [hu_eq]; exact h0'.2
    · intro x hx hux
      have hux2 : u x = π / 2 := hux
      have hux' : |u x| ≤ π / 2 := by rw [hux2, abs_of_pos (by linarith)]
      show deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν x) * T < 0
      rw [hfield x hx.1 hux', hux2]
      exact mul_neg_of_pos_of_neg hT2 htop
  -- lower barrier at `-π/2` (upper barrier for `-u`)
  have lo : ∀ t, 0 ≤ t → -(π / 2) ≤ u t := by
    intro t ht
    have hw : ∀ s, 0 ≤ s → HasDerivAt (fun r => -u r)
        (-(deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν s) * T)) s :=
      fun s hs => (hG s hs).neg
    have key : -u t ≤ π / 2 := by
      refine image_le_of_deriv_right_lt_deriv_boundary (a := 0) (b := t) (f := fun r => -u r)
        (f' := fun s => -(deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν s) * T))
        (B := fun _ => π / 2) (B' := fun _ => 0) ?_ ?_ ?_ (fun x => hasDerivAt_const x (π / 2)) ?_
        ⟨ht, le_rfl⟩
      · exact fun x hx => (hw x hx.1).continuousAt.continuousWithinAt
      · exact fun x hx => (hw x hx.1).hasDerivWithinAt
      · show -u 0 ≤ π / 2
        rw [hu_eq]; linarith [h0'.1]
      · intro x hx hux
        have hux1 : -u x = π / 2 := hux
        have hux2 : u x = -(π / 2) := by linarith
        have hux' : |u x| ≤ π / 2 := by rw [hux2, abs_neg, abs_of_pos (by linarith)]
        show -(deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν x) * T) < 0
        rw [hfield x hx.1 hux', hux2]
        have := mul_pos hT2 hbot
        linarith
    linarith
  have hut : ∀ t, 0 ≤ t → |u t| ≤ π / 2 := fun t ht => abs_le.mpr ⟨lo t ht, up t ht⟩
  have hu : ∀ t, 0 ≤ t → HasDerivAt u (T ^ 2 * brFieldConst (ω * T) ψ (u t)) t := by
    intro t ht
    rw [← hfield t ht (hut t ht)]
    exact hG t ht
  have hu0 : |u 0| ≤ π / 2 := by rw [hu_eq]; exact h0
  rw [← hudef]
  exact real_br_reach_const (T ^ 2) (ω * T) ψ hT2 hΩ hE hS u hu hu0


/-- **(a) The line stays within half a step.** Under the hypotheses of `real_br_reach_const_nu`, the gap satisfies
  `|(ω - ν t)T| ≤ π/2` for all `t ≥ 0`; in particular `νT ≥ ωT - π/2 ≥ π/2 > 0`, so the line never reaches zero
  frequency. (Same barrier argument as in `real_br_reach_const_nu`, stated separately.) -/
theorem real_br_trap_const_nu (T ω ψ : ℝ) (hT : 0 < T) (hΩ : π ≤ ω * T)
    (hE : SignCondEven (ω * T)) (hS : SignCond (ω * T)) (ν : ℝ → ℝ)
    (hν : ∀ t, 0 ≤ t →
      HasDerivAt ν (-(deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν t))) t)
    (h0 : |(ω - ν 0) * T| ≤ π / 2) :
    ∀ t, 0 ≤ t → |(ω - ν t) * T| ≤ π / 2 := by
  obtain ⟨u, hudef⟩ : ∃ u : ℝ → ℝ, u = fun t => (ω - ν t) * T := ⟨_, rfl⟩
  have hu_eq : ∀ t, u t = (ω - ν t) * T := fun t => by rw [hudef]
  have hpi := Real.pi_pos
  have hT2 : 0 < T ^ 2 := by positivity
  -- the loss is differentiable in `μ` on half a step, with derivative `T · brFieldConst`
  have hd : ∀ μ : ℝ, |(ω - μ) * T| ≤ π / 2 →
      HasDerivAt (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T))
        (T * brFieldConst (ω * T) ψ ((ω - μ) * T)) μ := by
    intro μ hμ
    obtain ⟨_, _, hc⟩ := half_step_pos (ω * T) ((ω - μ) * T) hΩ hμ
    have hc' := abs_lt.mp hc
    have hD := (varC_pos (ω * T) ((ω - μ) * T) hΩ hμ).ne'
    have h2 : 1 - sinc (2 * (ω * T) - 2 * ((ω - μ) * T)) ≠ 0 :=
      (by linarith [hc'.2] : (0:ℝ) < 1 - sinc (2 * (ω * T) - 2 * ((ω - μ) * T))).ne'
    have hin : HasDerivAt (fun μ : ℝ => (ω - μ) * T) (-T) μ := by
      simpa using ((hasDerivAt_id μ).const_sub ω).mul_const T
    have := (realBrLossConst_hasDerivAt (ω * T) ψ ((ω - μ) * T) hD h2).comp μ hin
    convert this using 1
    ring
  -- `u` is differentiable for `t ≥ 0`
  have hG : ∀ t, 0 ≤ t → HasDerivAt u
      (deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν t) * T) t := by
    intro t ht
    rw [hudef]
    have h := ((hν t ht).const_sub ω).mul_const T
    convert h using 1
    ring
  -- on half a step the derivative is the field
  have hfield : ∀ t, 0 ≤ t → |u t| ≤ π / 2 →
      deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν t) * T
        = T ^ 2 * brFieldConst (ω * T) ψ (u t) := by
    intro t _ hut
    rw [hu_eq] at hut ⊢
    rw [(hd (ν t) hut).deriv]
    ring
  have hsgn := brFieldConst_sign (ω * T) ψ hΩ hE hS
  have htop : brFieldConst (ω * T) ψ (π / 2) < 0 :=
    (hsgn (π / 2) ⟨by linarith, le_rfl⟩).1 (by linarith)
  have hbot : 0 < brFieldConst (ω * T) ψ (-(π / 2)) :=
    (hsgn (-(π / 2)) ⟨le_rfl, by linarith⟩).2 (by linarith)
  have h0' := abs_le.mp h0
  -- upper barrier at `π/2`
  have up : ∀ t, 0 ≤ t → u t ≤ π / 2 := by
    intro t ht
    refine image_le_of_deriv_right_lt_deriv_boundary (a := 0) (b := t) (f := u)
      (f' := fun s => deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν s) * T)
      (B := fun _ => π / 2) (B' := fun _ => 0) ?_ ?_ ?_ (fun x => hasDerivAt_const x (π / 2)) ?_
      ⟨ht, le_rfl⟩
    · exact fun x hx => (hG x hx.1).continuousAt.continuousWithinAt
    · exact fun x hx => (hG x hx.1).hasDerivWithinAt
    · show u 0 ≤ π / 2
      rw [hu_eq]; exact h0'.2
    · intro x hx hux
      have hux2 : u x = π / 2 := hux
      have hux' : |u x| ≤ π / 2 := by rw [hux2, abs_of_pos (by linarith)]
      show deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν x) * T < 0
      rw [hfield x hx.1 hux', hux2]
      exact mul_neg_of_pos_of_neg hT2 htop
  -- lower barrier at `-π/2` (upper barrier for `-u`)
  have lo : ∀ t, 0 ≤ t → -(π / 2) ≤ u t := by
    intro t ht
    have hw : ∀ s, 0 ≤ s → HasDerivAt (fun r => -u r)
        (-(deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν s) * T)) s :=
      fun s hs => (hG s hs).neg
    have key : -u t ≤ π / 2 := by
      refine image_le_of_deriv_right_lt_deriv_boundary (a := 0) (b := t) (f := fun r => -u r)
        (f' := fun s => -(deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν s) * T))
        (B := fun _ => π / 2) (B' := fun _ => 0) ?_ ?_ ?_ (fun x => hasDerivAt_const x (π / 2)) ?_
        ⟨ht, le_rfl⟩
      · exact fun x hx => (hw x hx.1).continuousAt.continuousWithinAt
      · exact fun x hx => (hw x hx.1).hasDerivWithinAt
      · show -u 0 ≤ π / 2
        rw [hu_eq]; linarith [h0'.1]
      · intro x hx hux
        have hux1 : -u x = π / 2 := hux
        have hux2 : u x = -(π / 2) := by linarith
        have hux' : |u x| ≤ π / 2 := by rw [hux2, abs_neg, abs_of_pos (by linarith)]
        show -(deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν x) * T) < 0
        rw [hfield x hx.1 hux', hux2]
        have := mul_pos hT2 hbot
        linarith
    linarith
  have hut : ∀ t, 0 ≤ t → |u t| ≤ π / 2 := fun t ht => abs_le.mpr ⟨lo t ht, up t ht⟩
  intro t ht
  rw [← hu_eq t]
  exact hut t ht

/-- **Proposition 3(a) as stated in the paper:** the line stays within half a step of the target and converges to it. -/
theorem real_br_prop_const_nu (T ω ψ : ℝ) (hT : 0 < T) (hΩ : π ≤ ω * T)
    (hE : SignCondEven (ω * T)) (hS : SignCond (ω * T)) (ν : ℝ → ℝ)
    (hν : ∀ t, 0 ≤ t →
      HasDerivAt ν (-(deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν t))) t)
    (h0 : |(ω - ν 0) * T| ≤ π / 2) :
    (∀ t, 0 ≤ t → |(ω - ν t) * T| ≤ π / 2) ∧ Tendsto (fun t => (ω - ν t) * T) atTop (𝓝 0) :=
  ⟨real_br_trap_const_nu T ω ψ hT hΩ hE hS ν hν h0, real_br_reach_const_nu T ω ψ hT hΩ hE hS ν hν h0⟩

/-- **(a) Reach with constant, in the line frequency, far from zero frequency** (no further hypothesis):
  for `ωT ≥ 8π`. -/
theorem real_br_reach_const_far_nu (T ω ψ : ℝ) (hT : 0 < T) (hΩ : 8 * π ≤ ω * T) (ν : ℝ → ℝ)
    (hν : ∀ t, 0 ≤ t →
      HasDerivAt ν (-(deriv (fun μ => realBrLossConst (ω * T) ψ ((ω - μ) * T)) (ν t))) t)
    (h0 : |(ω - ν 0) * T| ≤ π / 2) :
    Tendsto (fun t => (ω - ν t) * T) atTop (𝓝 0) :=
  real_br_reach_const_nu T ω ψ hT (by linarith [Real.pi_pos]) (signCondEven_of_ge (ω * T) hΩ)
    (signCond_of_ge (ω * T) (by linarith [Real.pi_pos])) ν hν h0

end RealLineConst

end Resolution
