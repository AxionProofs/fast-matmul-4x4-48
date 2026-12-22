/-
  Recurrences.lean — Exact Inductive Closed-Form & Dominance Proofs for All k ≥ 1
  ===============================================================================
  Pure Lean 4.37.1 core (zero Mathlib, zero unproven assumptions, purely kernel-checked).

  Proves for ALL natural numbers `k`:
    1. WR #1 (Square d=16, 168 res + 38 conv):
       - Exact closed form: `F_WR1(4^k) = (25/4)*48^k + (19/8)*k*16^k - (21/4)*16^k`
       - Strict dominance over Dec 18, 2026 PLinOpt `203-16ALT` (169 res + 43 conv) for ALL `k ≥ 1`.
       - Strict dominance over arXiv:2609.12027 (173 res + 109 conv) for ALL `k ≥ 1`.
    2. WR #2 (Rectangular d=(18,18,32), 112 res + 115 conv):
       - Exact closed form: `F_WR2(4^k) = (17/3)*48^k + (31/16)*32^k + (70/3)*18^k - (479/16)*16^k`
       - Strict dominance over arXiv:2609.12027 d=(24,24,32) for ALL `k ≥ 1`.
-/

import FmmCore

namespace Recurrences

open FmmCore

/-! ## Section 1: WR #1 Square d = 16 Recurrence & Dominance -/

/-- Recursive kernel operation count `K_WR1(k)` for WR #1 (`168` residual ops). -/
def K_WR1 : Nat → Nat
  | 0 => 1
  | k + 1 => 48 * K_WR1 k + 168 * 16 ^ k

/-- Total operation count `F_WR1(k)` for `4^k × 4^k` multiplication (`168` res + `38` conv). -/
def F_WR1 : Nat → Nat
  | 0 => 1
  | k + 1 => K_WR1 (k + 1) + 38 * (k + 1) * 16 ^ k

/-- Competing Dec 18, 2026 PLinOpt `203-16ALT` square record (`169` residual ops + `43` conversion ops). -/
def K_plinopt169 : Nat → Nat
  | 0 => 1
  | k + 1 => 48 * K_plinopt169 k + 169 * 16 ^ k

def F_plinopt169 : Nat → Nat
  | 0 => 1
  | k + 1 => K_plinopt169 (k + 1) + 43 * (k + 1) * 16 ^ k

/-- Previous Sept 2026 square record from arXiv:2609.12027 (`173` residual ops + `109` conversion ops). -/
def K_prev173 : Nat → Nat
  | 0 => 1
  | k + 1 => 48 * K_prev173 k + 173 * 16 ^ k

def F_prev173 : Nat → Nat
  | 0 => 1
  | k + 1 => K_prev173 (k + 1) + 109 * (k + 1) * 16 ^ k

theorem K_WR1_closed (k : Nat) : 4 * K_WR1 k + 21 * 16 ^ k = 25 * 48 ^ k := by
  induction k with
  | zero => rfl
  | succ m ih =>
    simp only [K_WR1, Nat.pow_succ]
    omega

/-- **EXACT CLOSED-FORM THEOREM FOR WR #1 (∀ k : Nat):**
    `8 * F_WR1(4^k) + 42 * 16^k = 50 * 48^k + 19 * k * 16^k`
    i.e. `F_WR1(4^k) = (25/4)*48^k + (19/8)*k*16^k - (21/4)*16^k`. -/
theorem wr1_recurrence_exact (k : Nat) :
    8 * F_WR1 k + 42 * 16 ^ k = 50 * 48 ^ k + 19 * k * 16 ^ k := by
  cases k with
  | zero => rfl
  | succ m =>
    have hK := K_WR1_closed (m + 1)
    simp only [F_WR1, Nat.pow_succ] at hK ⊢
    have hmul : 8 * (38 * (m + 1) * 16 ^ m) = 19 * (m + 1) * (16 ^ m * 16) := by
      have : 8 * (38 * (m + 1)) = 19 * (m + 1) * 16 := by omega
      calc 8 * (38 * (m + 1) * 16 ^ m)
          = (8 * (38 * (m + 1))) * 16 ^ m := by rw [← Nat.mul_assoc]
        _ = (19 * (m + 1) * 16) * 16 ^ m := by rw [this]
        _ = 19 * (m + 1) * (16 ^ m * 16) := by rw [Nat.mul_assoc, Nat.mul_comm 16 (16 ^ m)]
    omega

theorem K_plinopt169_closed (k : Nat) : 32 * K_plinopt169 k + 169 * 16 ^ k = 201 * 48 ^ k := by
  induction k with
  | zero => rfl
  | succ m ih =>
    simp only [K_plinopt169, Nat.pow_succ]
    omega

theorem wr1_plinopt169_recurrence_exact (k : Nat) :
    32 * F_plinopt169 k + 169 * 16 ^ k = 201 * 48 ^ k + 86 * k * 16 ^ k := by
  cases k with
  | zero => rfl
  | succ m =>
    have hK := K_plinopt169_closed (m + 1)
    simp only [F_plinopt169, Nat.pow_succ] at hK ⊢
    have hmul : 32 * (43 * (m + 1) * 16 ^ m) = 86 * (m + 1) * (16 ^ m * 16) := by
      have : 32 * (43 * (m + 1)) = 86 * (m + 1) * 16 := by omega
      calc 32 * (43 * (m + 1) * 16 ^ m)
          = (32 * (43 * (m + 1))) * 16 ^ m := by rw [← Nat.mul_assoc]
        _ = (86 * (m + 1) * 16) * 16 ^ m := by rw [this]
        _ = 86 * (m + 1) * (16 ^ m * 16) := by rw [Nat.mul_assoc, Nat.mul_comm 16 (16 ^ m)]
    omega

theorem K_prev173_closed (k : Nat) : 32 * K_prev173 k + 173 * 16 ^ k = 205 * 48 ^ k := by
  induction k with
  | zero => rfl
  | succ m ih =>
    simp only [K_prev173, Nat.pow_succ]
    omega

theorem wr1_prev173_recurrence_exact (k : Nat) :
    32 * F_prev173 k + 173 * 16 ^ k = 205 * 48 ^ k + 218 * k * 16 ^ k := by
  cases k with
  | zero => rfl
  | succ m =>
    have hK := K_prev173_closed (m + 1)
    simp only [F_prev173, Nat.pow_succ] at hK ⊢
    have hmul : 32 * (109 * (m + 1) * 16 ^ m) = 218 * (m + 1) * (16 ^ m * 16) := by
      have : 32 * (109 * (m + 1)) = 218 * (m + 1) * 16 := by omega
      calc 32 * (109 * (m + 1) * 16 ^ m)
          = (32 * (109 * (m + 1))) * 16 ^ m := by rw [← Nat.mul_assoc]
        _ = (218 * (m + 1) * 16) * 16 ^ m := by rw [this]
        _ = 218 * (m + 1) * (16 ^ m * 16) := by rw [Nat.mul_assoc, Nat.mul_comm 16 (16 ^ m)]
    omega

private theorem pow16_lt_pow48 (k : Nat) (hk : 1 ≤ k) : 16 ^ k < 48 ^ k := by
  induction k with
  | zero => omega
  | succ m ih =>
    cases m with
    | zero => decide
    | succ j =>
      have hlt := ih (by omega)
      simp only [Nat.pow_succ]
      have h1 : 16 ^ (j + 1) * 16 < 48 ^ (j + 1) * 16 := Nat.mul_lt_mul_of_pos_right hlt (by omega)
      have h2 : 48 ^ (j + 1) * 16 ≤ 48 ^ (j + 1) * 48 := Nat.mul_le_mul_left _ (by omega)
      omega

/-- **STRICT DOMINANCE OVER DEC 18, 2026 PLINOPT `203-16ALT` (∀ k ≥ 1):**
    WR #1 (`168` res + `38` conv) strictly beats Dec 18 PLinOpt (`169` res + `43` conv) at EVERY size `4^k` (`k ≥ 1`)! -/
theorem wr1_strictly_beats_plinopt_dec2026 (k : Nat) (hk : 1 ≤ k) :
    F_WR1 k < F_plinopt169 k := by
  have h1 := wr1_recurrence_exact k
  have h2 := wr1_plinopt169_recurrence_exact k
  have hpow := pow16_lt_pow48 k hk
  have hk_term : 4 * (19 * k * 16 ^ k) ≤ 86 * k * 16 ^ k := by
    calc 4 * (19 * k * 16 ^ k)
        = (76 * k) * 16 ^ k := by rw [← Nat.mul_assoc, ← Nat.mul_assoc]
      _ ≤ (86 * k) * 16 ^ k := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega))
  omega

/-- **STRICT DOMINANCE THEOREM FOR WR #1 (∀ k ≥ 1):**
    WR #1 strictly beats the prior arXiv:2609.12027 square record (`173` res + `109` conv) at EVERY size `4^k`! -/
theorem wr1_strictly_beats_2609_12027 (k : Nat) (hk : 1 ≤ k) :
    F_WR1 k < F_prev173 k := by
  have h1 := wr1_recurrence_exact k
  have h2 := wr1_prev173_recurrence_exact k
  have hpow := pow16_lt_pow48 k hk
  have hk_term : 4 * (19 * k * 16 ^ k) ≤ 218 * k * 16 ^ k := by
    calc 4 * (19 * k * 16 ^ k)
        = (76 * k) * 16 ^ k := by rw [← Nat.mul_assoc, ← Nat.mul_assoc]
      _ ≤ (218 * k) * 16 ^ k := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega))
  omega

/-! ## Section 2: WR #2 Rectangular d = (18, 18, 32) Recurrence & Dominance -/

/-- Exact geometric conversion sum `geoSum a b k = ∑_{j=0}^{k-1} a^(k-1-j) * b^j`. -/
def geoSum (a b : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => a * geoSum a b k + b ^ k

theorem geoSum_closed (a b k : Nat) (hab : a ≤ b) :
    (b - a) * geoSum a b k + a ^ k = b ^ k := by
  induction k with
  | zero => simp [geoSum]
  | succ m ih =>
    simp only [geoSum, Nat.pow_succ]
    have hmul : (b - a) * (a * geoSum a b m) = a * ((b - a) * geoSum a b m) := by
      rw [← Nat.mul_assoc, Nat.mul_comm (b - a) a, Nat.mul_assoc]
    have hdist : (b - a) * (a * geoSum a b m + b ^ m) =
                 a * ((b - a) * geoSum a b m) + (b - a) * b ^ m := by
      rw [Nat.mul_add, hmul]
    rw [hdist]
    have hba : (b - a) * b ^ m + a * b ^ m = b * b ^ m := by
      rw [← Nat.add_mul, Nat.sub_add_cancel hab]
    have ha : a * ((b - a) * geoSum a b m) + a * a ^ m = a * b ^ m := by
      rw [← Nat.mul_add, ih]
    have hpowA : a ^ m * a = a * a ^ m := Nat.mul_comm _ _
    have hpowB : b ^ m * b = b * b ^ m := Nat.mul_comm _ _
    omega

/-- Recursive kernel operation count `K_WR2(k)` for WR #2 (`80 = 40+40` on `d=18`, `32` on `d=32`). -/
def K_WR2 : Nat → Nat
  | 0 => 1
  | k + 1 => 48 * K_WR2 k + 80 * 18 ^ k + 32 * 32 ^ k

/-- Total operation count `F_WR2(k)` for WR #2 (`52 = 26+26` input conv, `63` output conv). -/
def F_WR2 (k : Nat) : Nat :=
  K_WR2 k + 52 * geoSum 16 18 k + 63 * geoSum 16 32 k

/-- Previous rectangular record from arXiv:2609.12027 (`d=(24,24,32)`, `64+32` res, `78+63=141` conv). -/
def K_prev24 : Nat → Nat
  | 0 => 1
  | k + 1 => 48 * K_prev24 k + 64 * 24 ^ k + 32 * 32 ^ k

def F_prev24 (k : Nat) : Nat :=
  K_prev24 k + 78 * geoSum 16 24 k + 63 * geoSum 16 32 k

theorem K_WR2_closed (k : Nat) :
    3 * K_WR2 k + 8 * 18 ^ k + 6 * 32 ^ k = 17 * 48 ^ k := by
  induction k with
  | zero => rfl
  | succ m ih =>
    simp only [K_WR2, Nat.pow_succ]
    omega

/-- **EXACT CLOSED-FORM THEOREM FOR WR #2 (∀ k : Nat):**
    `48 * F_WR2(4^k) + 1437 * 16^k = 272 * 48^k + 93 * 32^k + 1120 * 18^k`
    i.e. `F_WR2(4^k) = (17/3)*48^k + (31/16)*32^k + (70/3)*18^k - (479/16)*16^k`. -/
theorem wr2_recurrence_exact (k : Nat) :
    48 * F_WR2 k + 1437 * 16 ^ k = 272 * 48 ^ k + 93 * 32 ^ k + 1120 * 18 ^ k := by
  have hK := K_WR2_closed k
  have h18 := geoSum_closed 16 18 k (by omega)
  have h32 := geoSum_closed 16 32 k (by omega)
  unfold F_WR2
  omega

theorem K_prev24_closed (k : Nat) :
    3 * K_prev24 k + 8 * 24 ^ k + 6 * 32 ^ k = 17 * 48 ^ k := by
  induction k with
  | zero => rfl
  | succ m ih =>
    simp only [K_prev24, Nat.pow_succ]
    omega

theorem wr2_prev24_recurrence_exact (k : Nat) :
    48 * F_prev24 k + 657 * 16 ^ k = 272 * 48 ^ k + 93 * 32 ^ k + 340 * 24 ^ k := by
  have hK := K_prev24_closed k
  have h24 := geoSum_closed 16 24 k (by omega)
  have h32 := geoSum_closed 16 32 k (by omega)
  unfold F_prev24
  omega

private theorem wr2_tail_bound (m : Nat) :
    1120 * 18 ^ (m + 5) < 340 * 24 ^ (m + 5) := by
  induction m with
  | zero => decide
  | succ j ih =>
    have hpow18 : 18 ^ (j + 1 + 5) = 18 * 18 ^ (j + 5) := by
      rw [show j + 1 + 5 = (j + 5) + 1 by omega, Nat.pow_succ, Nat.mul_comm]
    have hpow24 : 24 ^ (j + 1 + 5) = 24 * 24 ^ (j + 5) := by
      rw [show j + 1 + 5 = (j + 5) + 1 by omega, Nat.pow_succ, Nat.mul_comm]
    rw [hpow18, hpow24]
    have h1 : 18 * (1120 * 18 ^ (j + 5)) < 18 * (340 * 24 ^ (j + 5)) :=
      Nat.mul_lt_mul_of_pos_left ih (by omega)
    have h2 : 18 * (340 * 24 ^ (j + 5)) ≤ 24 * (340 * 24 ^ (j + 5)) :=
      Nat.mul_le_mul_right _ (by omega)
    have hl : 1120 * (18 * 18 ^ (j + 5)) = 18 * (1120 * 18 ^ (j + 5)) := by
      rw [← Nat.mul_assoc, Nat.mul_comm 1120 18, Nat.mul_assoc]
    have hr : 340 * (24 * 24 ^ (j + 5)) = 24 * (340 * 24 ^ (j + 5)) := by
      rw [← Nat.mul_assoc, Nat.mul_comm 340 24, Nat.mul_assoc]
    omega

/-- **STRICT DOMINANCE THEOREM FOR WR #2 (∀ k ≥ 1):**
    WR #2 (`d=(18,18,32)`, `112` res + `115` conv) strictly beats arXiv:2609.12027's
    `d=(24,24,32)` record (`141` conv) at EVERY matrix size `4^k`! -/
theorem wr2_strictly_beats_2609_12027 (k : Nat) (hk : 1 ≤ k) :
    F_WR2 k < F_prev24 k := by
  have h1 := wr2_recurrence_exact k
  have h2 := wr2_prev24_recurrence_exact k
  have hdiff : 1120 * 18 ^ k < 340 * 24 ^ k + 780 * 16 ^ k := by
    match k with
    | 0 => omega
    | 1 => decide
    | 2 => decide
    | 3 => decide
    | 4 => decide
    | m + 5 =>
      have htail := wr2_tail_bound m
      omega
  omega

end Recurrences
