import ResolutionTheory

/-!
# Axiom check

Not part of the library build. Run from the project root after `lake build`:

    lake env lean Axioms.lean

Every line must report only `propext`, `Classical.choice` and `Quot.sound`. Any other entry
(in particular `sorryAx`) means a gap.
-/

open Resolution


-- Sinc
#print axioms sinc_eq_integral
#print axioms dsinc_eq_integral
#print axioms hasDerivAt_sinc
#print axioms abs_dsinc_le_near
#print axioms abs_sinc_le_one
#print axioms abs_sinc_le_inv
#print axioms abs_mul_dsinc_le_far
#print axioms sinc_even
#print axioms dsinc_odd
#print axioms dsinc_eq_zero_iff
#print axioms cos_ne_zero_of_dsinc_eq_zero

-- IsolatedLine
#print axioms lineLoss_best_response
#print axioms brLoss_le_one
#print axioms brLoss_kpi
#print axioms gain_eq
#print axioms gain_half_step
#print axioms dsinc_neg_of_mem_Ioc
#print axioms sinc_pos_of_mem_Ioo
#print axioms ripple_unique
#print axioms ripple_mem
#print axioms first_stall_exists
#print axioms lineLoss_fixed_amp_sign

-- Integrals
#print axioms kernel_eq
#print axioms norm_kernel
#print axioms targetTerm_eq
#print axioms kernel_bound
#print axioms targetTerm_single_bound
#print axioms overlap_eq
#print axioms lineLoss_eq_integral

-- Flow
#print axioms br_flow_in_u
#print axioms fixed_flow_in_u
#print axioms flow_tendsto_left
#print axioms flow_tendsto_right
#print axioms br_basin
#print axioms br_stall
#print axioms fixed_in_phase
#print axioms fixed_out_of_phase

-- Barrier
#print axioms fixed_amp_barrier_pos
#print axioms fixed_amp_barrier
#print axioms fixed_amp_no_reach
#print axioms fixed_amp_barrier_concrete

-- Grid
#print axioms balanced_ternary_surj
#print axioms balanced_ternary_bound
#print axioms grid_cover
#print axioms grid_in_basin
#print axioms grid_basin_general
#print axioms gates_suffice_real
#print axioms gates_suffice

-- GradientAndPlacement
#print axioms prefactor_deriv
#print axioms loss_split
#print axioms lineLoss_fixed_amp_sign_neg
#print axioms balanced_ternary_inj
#print axioms placement_iff
#print axioms placement_all_iff_rank
#print axioms placement_rank_le
#print axioms mixing_identity

-- LineGradient
#print axioms prefactor_chain_rule
#print axioms velocity_split

-- RealLine
#print axioms abs_sinc_lt_one
#print axioms abs_dsinc_le_half
#print axioms abs_dsinc_le_far'
#print axioms gFar_pos
#print axioms gFar_antitoneOn
#print axioms abs_dsinc_le_gFar
#print axioms abs_sinc_le_inv_of_le
#print axioms realLoss_eq_integral
#print axioms realLoss_hasDerivAt
#print axioms continuous_fixedFieldReal
#print axioms real_fixed_flow_in_u
#print axioms deltaFixed_pos
#print axioms fixedFieldReal_sub_le
#print axioms real_fixed_direction
#print axioms flow_trap
#print axioms real_fixed_in_phase
#print axioms real_fixed_barrier
#print axioms realBrLoss_is_min
#print axioms realBrLoss_zero
#print axioms realBrLoss_hasDerivAt
#print axioms real_br_flow_in_u
#print axioms continuousOn_brFieldReal
#print axioms ddsinc_eq_integral
#print axioms hasDerivAt_dsinc
#print axioms continuous_ddsinc
#print axioms abs_ddsinc_le_far
#print axioms abs_ddsinc_le_third
#print axioms ddsinc_le_on_half_step
#print axioms hasDerivAt_Nplus
#print axioms hasDerivAt_Nminus
#print axioms Nplus_zero
#print axioms Nminus_zero
#print axioms half_step_pos
#print axioms brFieldReal_eq
#print axioms signCond_of_parts
#print axioms dN_neg_of_ge
#print axioms signCond_of_ge
#print axioms real_br_reach
#print axioms real_br_reach_far

-- RealLineConst
#print axioms Resolution.hasDerivAt_resC
#print axioms Resolution.hasDerivAt_dresC
#print axioms Resolution.hasDerivAt_varC
#print axioms Resolution.hasDerivAt_dvarC
#print axioms Resolution.hasDerivAt_Nconst
#print axioms Resolution.Nconst_zero
#print axioms Resolution.var_pos_of_ge
#print axioms Resolution.varC_pos
#print axioms Resolution.resC_pos
#print axioms Resolution.realLoss_dpq
#print axioms Resolution.complete_sq_const
#print axioms Resolution.realBrLossConst_is_min
#print axioms Resolution.realBrLossConst_zero
#print axioms Resolution.realBrLossConst_hasDerivAt
#print axioms Resolution.signCondEven_of_parts
#print axioms Resolution.dNconst_neg_of_ge
#print axioms Resolution.signCondEven_of_ge
#print axioms Resolution.brFieldConst_sign
#print axioms Resolution.continuousOn_brFieldConst
#print axioms Resolution.real_br_reach_const
#print axioms Resolution.real_br_reach_const_far
#print axioms Resolution.real_br_reach_const_nu
#print axioms Resolution.real_br_reach_const_far_nu
#print axioms Resolution.real_br_trap_const_nu
#print axioms Resolution.real_br_prop_const_nu
