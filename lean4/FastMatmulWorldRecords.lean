/-
  FastMatmulWorldRecords.lean — Master Root Module & Axiom Audit
  ==============================================================
  Imports all 7 standalone zero-dependency Lean 4.37.1 verification modules and runs
  `#print axioms` on EVERY headline theorem to guarantee that every proof depends ONLY
  on standard Lean core axioms (or no axioms at all) with zero compiler-trusted reduction.
-/

import FmmCore
import WR1_Square16
import WR2_Rect18
import WR3_Stability
import Thm4_LWH2Adic
import Thm5_3x3_23
import Recurrences

-- Module 1: Core Soundness & 2-Adic Invariance Theorems
#print axioms FmmCore.brentCheckScaled_sound
#print axioms FmmCore.laurentBrentCheckScaled_sound
#print axioms FmmCore.trace_prod_deGroote_invariant
#print axioms FmmCore.not_isZ2_quarter
#print axioms FmmCore.no_Z2_deGroote_of_quarter_invariant

-- Module 2: WR #1 Square d=16 (168 pure-Z res + 108 conv, det P_cob=-1, 4096/4096 Brent)
#print axioms WR1_Square16.wr1_slp_replay_all
#print axioms WR1_Square16.wr1_op_counts
#print axioms WR1_Square16.wr1_cob_invertibility
#print axioms WR1_Square16.wr1_P_16cob_det_neg_one
#print axioms WR1_Square16.wr1_factorization
#print axioms WR1_Square16.wr1_brent_4096

-- Module 3: WR #2 Rectangular d=(18,18,32) (112 {-1,0,1} res + 115 conv, 4096/4096 Brent)
#print axioms WR2_Rect18.wr2_residual_alphabet_pm1
#print axioms WR2_Rect18.wr2_slp_replay_all
#print axioms WR2_Rect18.wr2_op_counts
#print axioms WR2_Rect18.wr2_factorization
#print axioms WR2_Rect18.wr2_brent_4096

-- Module 4: WR #3A Half-Integer 267 Ops + WR #3B Rational Walsh-Hadamard Stability Family
#print axioms WR3_Stability.wr3a_halfint_alphabet
#print axioms WR3_Stability.wr3a_slp_replay_and_ops
#print axioms WR3_Stability.wr3a_brent_4096
#print axioms WR3_Stability.wr3a_stability_exact_and_beats_2603_18699
#print axioms WR3_Stability.wr3b_a_5_6_brent_4096
#print axioms WR3_Stability.wr3b_a_15_16_brent_4096
#print axioms WR3_Stability.wr3b_a_29_35_brent_4096
#print axioms WR3_Stability.wr3b_strict_stability_ordering

-- Module 5: Theorem 4 Symbolic Q[t, t^-1] 2-Adic Obstruction on Li-Wang-Hu Curve s(t)
#print axioms Thm4_LWH2Adic.lwh_brent_4096_symbolic
#print axioms Thm4_LWH2Adic.lwh_K88_all_64_invariants_quarter
#print axioms Thm4_LWH2Adic.lwh_single_layer_traces_symbolic
#print axioms Thm4_LWH2Adic.lwh_curve_no_Z2_equivalent
#print axioms Thm4_LWH2Adic.lwh_curve_no_Z_equivalent

-- Module 6: Theorem 5 Exact <3x3x3:23> Certificates over {-1,0,1}
#print axioms Thm5_3x3_23.alt51_alphabet_and_unimodular
#print axioms Thm5_3x3_23.alt51_circuits_and_counts
#print axioms Thm5_3x3_23.alt51_brent_729
#print axioms Thm5_3x3_23.alt52_alphabet_and_unimodular
#print axioms Thm5_3x3_23.alt52_circuits_and_counts
#print axioms Thm5_3x3_23.alt52_brent_729
#print axioms Thm5_3x3_23.std55_alphabet_and_circuits
#print axioms Thm5_3x3_23.std55_brent_729

-- Module 7: Exact Inductive Recurrence Closed Forms & Dominance for All k >= 1
#print axioms Recurrences.wr1_recurrence_exact
#print axioms Recurrences.wr1_strictly_beats_2609_12027
#print axioms Recurrences.wr2_recurrence_exact
#print axioms Recurrences.wr2_strictly_beats_2609_12027
