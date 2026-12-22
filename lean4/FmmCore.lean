/-
  FmmCore.lean — Standalone Zero-Dependency Core Library for Fast Matrix Multiplication
  =====================================================================================
  Pure Lean 4.37.1 core (zero Mathlib, zero unproven assumptions, purely kernel-checked).

  Contents:
    1. Exact integer matrices (`MatInt`), multiplication, transpose, PLU determinant certificates.
    2. Exact Brent tensor equations (`brentSum`) and fast 2D-Kronecker verifier (`brentCheckScaled`)
       with a complete formal soundness proof (`brentCheckScaled_sound`) via balanced base-B uniqueness.
    3. Exact Laurent polynomials (`L3`, `L5`, `L7`, `L13`) over Z[t, t^-1] and symbolic 4x4x4 Brent
       verifier (`laurentBrentCheckScaled`) with formal soundness proof (`laurentBrentCheckScaled_sound`).
    4. Exact SLP gate ADT (`SlpGate`, `SlpProg`, `evalSlpScaled`) and `3x3:23` binary circuit ADT
       (`Gate3`, `Circuit3`, `evalCircuit3`), plus op-count / zero-uneg / zero-scale predicates.
    5. Abstract commutative rings (`CRing`), 4x4 matrices (`Mat4`), symbolic de Groote conjugation +
       layer-scaling invariance theorem (`trace_prod_deGroote_invariant`), exact rational field (`Q`),
       2-adic localization predicate (`isZ2`), closure lemmas, `1/4 ∉ Z_(2)` (`not_isZ2_quarter`),
       Laurent evaluation bridge, and master obstruction theorem (`no_Z2_deGroote_of_quarter_invariant`).
-/

namespace FmmCore

/-! ## Section 1: Exact Integer Matrices & Elementary Helpers -/

abbrev MatInt := List (List Int)

def matAt (M : MatInt) (i j : Nat) : Int :=
  (M.getD i []).getD j 0

def matShape (M : MatInt) (rows cols : Nat) : Bool :=
  M.length == rows && M.all (fun r => r.length == cols)

def matAllIn (M : MatInt) (lo hi : Int) : Bool :=
  M.all (fun r => r.all (fun x => decide (lo ≤ x) && decide (x ≤ hi)))

def transposeGo : Nat → MatInt → MatInt
  | 0, _ => []
  | k + 1, rows =>
    (rows.map (fun row => row.headD 0)) :: transposeGo k (rows.map List.tail)

def transpose (m : MatInt) : MatInt :=
  match m with
  | [] => []
  | r :: _ => transposeGo r.length m

def dotList : List Int → List Int → Int
  | x :: xs, y :: ys => Int.add (Int.mul x y) (dotList xs ys)
  | _, _ => 0

def matMulInt (A B : MatInt) : MatInt :=
  let bT := transpose B
  A.map (fun row => bT.map (fun col => dotList row col))

def matEyeInt (n : Nat) : MatInt :=
  (List.range n).map (fun i => (List.range n).map (fun j => if i == j then (1 : Int) else 0))

def matScaleInt (s : Int) (M : MatInt) : MatInt :=
  M.map (fun row => row.map (fun x => Int.mul s x))

def isUnitLowerTri (M : MatInt) (n : Nat) : Bool :=
  matShape M n n &&
  (List.range n).all (fun i =>
    (List.range n).all (fun j =>
      if i == j then matAt M i j == 1
      else if i < j then matAt M i j == 0
      else true))

def isUpperTriPm1 (M : MatInt) (n : Nat) : Bool :=
  matShape M n n &&
  (List.range n).all (fun i =>
    (List.range n).all (fun j =>
      if i == j then (matAt M i j == 1 || matAt M i j == -1)
      else if j < i then matAt M i j == 0
      else true))

def diagProd (M : MatInt) (n : Nat) : Int :=
  (List.range n).foldl (fun acc i => Int.mul acc (matAt M i i)) 1

def applyRowPerm (perm : List Nat) (M : MatInt) : MatInt :=
  perm.map (fun i => M.getD i [])

def isValidPerm (perm : List Nat) (n : Nat) : Bool :=
  perm.length == n && (List.range n).all (fun i => perm.contains i)

def countInversions : List Nat → Nat
  | [] => 0
  | x :: xs => (xs.filter (fun y => y < x)).length + countInversions xs

def permSign (perm : List Nat) : Int :=
  if countInversions perm % 2 == 0 then 1 else -1

/-! ## Section 2: Balanced Base-B Uniqueness & Soundness of 2D-Kronecker Brent Verifier -/

def intPow (b : Int) : Nat → Int
  | 0 => 1
  | n + 1 => Int.mul b (intPow b n)

def polyEval (base : Int) : List Int → Int
  | [] => 0
  | x :: xs => Int.add x (Int.mul base (polyEval base xs))

def polySum (base : Int) (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => polySum base f n + f n * intPow base n

def polyAdd : List Int → List Int → List Int
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => (x + y) :: polyAdd xs ys

def polyMul : List Int → List Int → List Int
  | [], _ => []
  | a :: as, bs => polyAdd (bs.map (fun b => a * b)) (0 :: polyMul as bs)

theorem ofNat_mul_eq (a b : Nat) : Int.ofNat (a * b) = Int.ofNat a * Int.ofNat b := rfl

theorem natAbs_ofNat_eq (n : Nat) : (Int.ofNat n).natAbs = n := rfl

theorem intPow_ofNat (B n : Nat) : intPow (Int.ofNat B) n = Int.ofNat (Nat.pow B n) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [intPow, ih]
    change Int.ofNat B * Int.ofNat (Nat.pow B k) = Int.ofNat (Nat.pow B k * B)
    rw [← ofNat_mul_eq, Nat.mul_comm]

theorem intPow_add (b : Int) (m n : Nat) : intPow b (m + n) = intPow b m * intPow b n := by
  induction m with
  | zero =>
    simp only [Nat.zero_add, intPow]
    exact (Int.one_mul _).symm
  | succ k ih =>
    rw [Nat.succ_add]
    change b * intPow b (k + n) = (b * intPow b k) * intPow b n
    rw [ih, Int.mul_assoc]

theorem polyEval_nil (b : Int) : polyEval b [] = 0 := rfl

theorem polyEval_cons (b x : Int) (xs : List Int) :
    polyEval b (x :: xs) = x + b * polyEval b xs := rfl

theorem polyEval_polyAdd (b : Int) (xs ys : List Int) :
    polyEval b (polyAdd xs ys) = polyEval b xs + polyEval b ys := by
  induction xs generalizing ys with
  | nil => simp [polyAdd, polyEval]
  | cons x xs' ih =>
    cases ys with
    | nil => simp [polyAdd, polyEval]
    | cons y ys' =>
      simp only [polyAdd, polyEval_cons, ih]
      change (x + y) + b * (polyEval b xs' + polyEval b ys') =
             (x + b * polyEval b xs') + (y + b * polyEval b ys')
      rw [Int.mul_add]; omega

theorem polyEval_map_mul (b c : Int) (xs : List Int) :
    polyEval b (xs.map (fun x => c * x)) = c * polyEval b xs := by
  induction xs with
  | nil => simp [polyEval]
  | cons x xs' ih =>
    simp only [List.map_cons, polyEval_cons, ih]
    rw [Int.mul_add, ← Int.mul_assoc, Int.mul_comm b c, Int.mul_assoc]

theorem polyEval_polyMul (b : Int) (xs ys : List Int) :
    polyEval b (polyMul xs ys) = polyEval b xs * polyEval b ys := by
  induction xs with
  | nil => simp [polyMul, polyEval]
  | cons x xs' ih =>
    simp only [polyMul, polyEval_polyAdd, polyEval_map_mul, polyEval_cons, ih]
    rw [Int.zero_add, Int.add_mul, Int.mul_assoc]

/-- Core balanced base-B uniqueness lemma:
    If `|d_i| < B` for every coefficient and `∑ d_i B^i = 0`, then every `d_i = 0`. -/
theorem polyEval_eq_zero_of_bound (B : Nat) (ds : List Int)
    (hB : ∀ d ∈ ds, d.natAbs < B)
    (hsum : polyEval (Int.ofNat B) ds = 0) :
    ∀ d ∈ ds, d = 0 := by
  induction ds with
  | nil => intro d hd; cases hd
  | cons d rest ih =>
    have hdB : d.natAbs < B := hB d (List.Mem.head rest)
    have hrestB : ∀ x ∈ rest, x.natAbs < B := fun x hx => hB x (List.Mem.tail d hx)
    rw [polyEval_cons] at hsum
    have hneg : d = -(Int.ofNat B * polyEval (Int.ofNat B) rest) := by omega
    have habs : d.natAbs = B * (polyEval (Int.ofNat B) rest).natAbs := by
      rw [hneg, Int.natAbs_neg, Int.natAbs_mul, natAbs_ofNat_eq]
    have hq0 : (polyEval (Int.ofNat B) rest).natAbs = 0 := by
      cases hq : (polyEval (Int.ofNat B) rest).natAbs with
      | zero => rfl
      | succ k =>
        rw [hq] at habs
        have hge : B ≤ B * (k + 1) := Nat.le_mul_of_pos_right B (Nat.succ_pos k)
        omega
    have hrest0 : polyEval (Int.ofNat B) rest = 0 := Int.natAbs_eq_zero.mp hq0
    have hd0 : d = 0 := by
      rw [hrest0, Int.mul_zero, Int.add_zero] at hsum
      exact hsum
    intro x hx
    cases hx with
    | head => exact hd0
    | tail _ hmem => exact ih hrestB hrest0 x hmem

/-- Upper bound on the magnitude of a base-B polynomial with digits bounded by `< B`. -/
theorem polyEval_natAbs_lt (B : Nat) (_hBpos : 0 < B) (ds : List Int)
    (hB : ∀ d ∈ ds, d.natAbs < B) :
    (polyEval (Int.ofNat B) ds).natAbs < Nat.pow B ds.length := by
  induction ds with
  | nil => simp [polyEval]
  | cons d rest ih =>
    have hdB : d.natAbs < B := hB d (List.Mem.head rest)
    have hrestB : ∀ x ∈ rest, x.natAbs < B := fun x hx => hB x (List.Mem.tail d hx)
    have hrest := ih hrestB
    rw [polyEval_cons]
    have htri : (d + Int.ofNat B * polyEval (Int.ofNat B) rest).natAbs ≤
        d.natAbs + (Int.ofNat B * polyEval (Int.ofNat B) rest).natAbs := Int.natAbs_add_le _ _
    rw [Int.natAbs_mul, natAbs_ofNat_eq] at htri
    have hmul : B * (polyEval (Int.ofNat B) rest).natAbs + B ≤ B * Nat.pow B rest.length := by
      have h1 : (polyEval (Int.ofNat B) rest).natAbs + 1 ≤ Nat.pow B rest.length := hrest
      calc B * (polyEval (Int.ofNat B) rest).natAbs + B
          = B * ((polyEval (Int.ofNat B) rest).natAbs + 1) := by rw [Nat.mul_succ]
        _ ≤ B * Nat.pow B rest.length := Nat.mul_le_mul_left B h1
    have hpow : Nat.pow B (d :: rest).length = B * Nat.pow B rest.length := by
      simp [List.length_cons, Nat.pow_succ, Nat.mul_comm]
    rw [hpow]
    omega

def listOfFun (f : Nat → Int) : Nat → List Int
  | 0 => []
  | n + 1 => f 0 :: listOfFun (fun k => f (k + 1)) n

theorem listOfFun_length (f : Nat → Int) (n : Nat) : (listOfFun f n).length = n := by
  induction n generalizing f with
  | zero => rfl
  | succ k ih => simp [listOfFun, ih]

theorem mem_listOfFun (f : Nat → Int) (n : Nat) (x : Int) :
    x ∈ listOfFun f n ↔ ∃ i, i < n ∧ f i = x := by
  induction n generalizing f with
  | zero =>
    constructor
    · intro h; cases h
    · rintro ⟨i, hi, _⟩; omega
  | succ k ih =>
    simp only [listOfFun, List.mem_cons]
    constructor
    · intro h
      cases h with
      | inl h0 => exact ⟨0, Nat.succ_pos k, h0.symm⟩
      | inr htail =>
        rcases (ih (fun j => f (j + 1))).mp htail with ⟨j, hj, hfj⟩
        exact ⟨j + 1, Nat.succ_lt_succ hj, hfj⟩
    · rintro ⟨i, hi, hfi⟩
      cases i with
      | zero => exact Or.inl hfi.symm
      | succ j =>
        exact Or.inr ((ih (fun m => f (m + 1))).mpr ⟨j, Nat.lt_of_succ_lt_succ hi, hfi⟩)

theorem polyEval_listOfFun (b : Int) (f : Nat → Int) (n : Nat) :
    polyEval b (listOfFun f n) = polySum b f n := by
  induction n generalizing f with
  | zero => rfl
  | succ k ih =>
    rw [listOfFun, polyEval_cons, ih (fun j => f (j + 1))]
    clear ih
    induction k with
    | zero => simp [polySum, intPow]
    | succ m ihm =>
      simp only [polySum] at ihm ⊢
      have hpow : intPow b (m + 1) = b * intPow b m := rfl
      have h1 : f 0 + b * (polySum b (fun j => f (j + 1)) m + f (m + 1) * intPow b m) =
                (f 0 + b * polySum b (fun j => f (j + 1)) m) + f (m + 1) * (b * intPow b m) := by
        rw [Int.mul_add, ← Int.add_assoc]
        congr 1
        rw [← Int.mul_assoc, Int.mul_comm b (f (m + 1)), Int.mul_assoc]
      rw [h1, ihm, hpow]

theorem polySum_congr (b : Int) (f g : Nat → Int) (n : Nat)
    (h : ∀ i, i < n → f i = g i) : polySum b f n = polySum b g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [polySum]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

theorem polySum_add (b : Int) (f g : Nat → Int) (n : Nat) :
    polySum b (fun i => f i + g i) n = polySum b f n + polySum b g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [polySum, ih, Int.add_mul]
    omega

theorem polySum_sub (b : Int) (f g : Nat → Int) (n : Nat) :
    polySum b (fun i => f i - g i) n = polySum b f n - polySum b g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [polySum, ih, Int.sub_mul]
    omega

theorem polySum_mul_left (b c : Int) (f : Nat → Int) (n : Nat) :
    polySum b (fun i => c * f i) n = c * polySum b f n := by
  induction n with
  | zero => simp [polySum]
  | succ k ih =>
    simp only [polySum, ih, Int.mul_add, Int.mul_assoc]

theorem polySum_mul_right (b c : Int) (f : Nat → Int) (n : Nat) :
    polySum b (fun i => f i * c) n = polySum b f n * c := by
  induction n with
  | zero => simp [polySum]
  | succ k ih =>
    simp only [polySum, ih, Int.add_mul]
    congr 1
    rw [Int.mul_assoc, Int.mul_comm c (intPow b k), ← Int.mul_assoc]

theorem polySum_zero (b : Int) (n : Nat) : polySum b (fun _ => 0) n = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [polySum, ih]

theorem polySum_ite_eq (b S : Int) (idx n : Nat) (h : idx < n) :
    polySum b (fun i => if i = idx then S else 0) n = S * intPow b idx := by
  induction n with
  | zero => omega
  | succ k ih =>
    simp only [polySum]
    by_cases hk : k = idx
    · subst hk
      have h0 : polySum b (fun i => if i = k then S else 0) k = 0 := by
        rw [polySum_congr b _ (fun _ => 0) k (fun i hi => by simp [show i ≠ k by omega])]
        exact polySum_zero b k
      simp [h0]
    · have hlt : idx < k := by omega
      simp [ih hlt, hk]

theorem polyEval_eq_polySum (b : Int) (xs : List Int) :
    polyEval b xs = polySum b (fun i => xs.getD i 0) xs.length := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    rw [polyEval_cons, ih]
    have hshift : polySum b (fun i => rest.getD i 0) rest.length =
                  polySum b (fun i => (x :: rest).getD (i + 1) 0) rest.length := by
      apply polySum_congr; intro i _; rfl
    rw [hshift, ← polyEval_listOfFun]
    have hcons : x + b * polyEval b (listOfFun (fun i => (x :: rest).getD (i + 1) 0) rest.length) =
                 polyEval b (listOfFun (fun i => (x :: rest).getD i 0) (rest.length + 1)) := rfl
    rw [hcons, polyEval_listOfFun]; rfl

/-- Exact Brent sum up to `t` layers: `∑_{s=0}^{t-1} L_{s,a} R_{s,b} P_{c,s}`. -/
def brentSumUpTo (L R P : MatInt) (a b c : Nat) : Nat → Int
  | 0 => 0
  | t + 1 => brentSumUpTo L R P a b c t + matAt L t a * matAt R t b * matAt P c t

/-- Exact mathematical Brent tensor entry: `∑_{t=0}^{L.length-1} L_{t,a} R_{t,b} P_{c,t}`. -/
def brentSum (L R P : MatInt) (a b c : Nat) : Int :=
  brentSumUpTo L R P a b c L.length

def maxAbsRow : List Int → Nat
  | [] => 0
  | x :: xs => max x.natAbs (maxAbsRow xs)

def maxAbsMat : MatInt → Nat
  | [] => 0
  | r :: rs => max (maxAbsRow r) (maxAbsMat rs)

theorem natAbs_le_maxAbsRow (r : List Int) (j : Nat) : (r.getD j 0).natAbs ≤ maxAbsRow r := by
  induction r generalizing j with
  | nil => simp [List.getD, maxAbsRow]
  | cons x xs ih =>
    cases j with
    | zero =>
      simp only [List.getD, List.getElem?_cons_zero, Option.getD_some, maxAbsRow]
      exact Nat.le_max_left _ _
    | succ j' =>
      simp only [List.getD, List.getElem?_cons_succ, maxAbsRow]
      exact Nat.le_trans (ih j') (Nat.le_max_right _ _)

theorem natAbs_matAt_le_maxAbsMat (M : MatInt) (i j : Nat) :
    (matAt M i j).natAbs ≤ maxAbsMat M := by
  induction M generalizing i with
  | nil => simp [matAt, List.getD, maxAbsMat]
  | cons r rs ih =>
    cases i with
    | zero =>
      simp only [matAt, List.getD, List.getElem?_cons_zero, Option.getD_some, maxAbsMat]
      exact Nat.le_trans (natAbs_le_maxAbsRow r j) (Nat.le_max_left _ _)
    | succ i' =>
      simp only [matAt, List.getD, List.getElem?_cons_succ, maxAbsMat]
      exact Nat.le_trans (ih i') (Nat.le_max_right _ _)

theorem brentSumUpTo_natAbs_le (L R P : MatInt) (a b c t : Nat) :
    (brentSumUpTo L R P a b c t).natAbs ≤ t * (maxAbsMat L * maxAbsMat R * maxAbsMat P) := by
  induction t with
  | zero => simp [brentSumUpTo]
  | succ k ih =>
    simp only [brentSumUpTo]
    have htri := Int.natAbs_add_le (brentSumUpTo L R P a b c k)
        (matAt L k a * matAt R k b * matAt P c k)
    have hterm : (matAt L k a * matAt R k b * matAt P c k).natAbs ≤
        maxAbsMat L * maxAbsMat R * maxAbsMat P := by
      rw [Int.natAbs_mul, Int.natAbs_mul]
      exact Nat.mul_le_mul (Nat.mul_le_mul (natAbs_matAt_le_maxAbsMat L k a)
        (natAbs_matAt_le_maxAbsMat R k b)) (natAbs_matAt_le_maxAbsMat P c k)
    rw [Nat.succ_mul]
    omega

/-! Fast 2D-Kronecker Brent checker (pure kernel `rfl` verifies 4,096 equations in ~1s). -/

def dotSkipZero : List Int → List Int → Int → Int
  | x :: xs, y :: ys, acc =>
    match x with
    | Int.ofNat 0 => dotSkipZero xs ys acc
    | _ => dotSkipZero xs ys (Int.add acc (Int.mul x y))
  | _, _, acc => acc

def targetRowGo (B Bkn S : Int) (i j n : Nat) : Nat → Int → Int
  | 0, acc => acc
  | q + 1, acc =>
    let b := j * n + q
    let c := i * n + q
    targetRowGo B Bkn S i j n q (Int.add acc (Int.mul S (Int.mul (intPow B b) (intPow Bkn c))))

def targetRow (B Bkn : Int) (k n : Nat) (S : Int) (a : Nat) : Int :=
  targetRowGo B Bkn S (a / k) (a % k) n n 0

def checkKronRows (B Bkn : Int) (k n : Nat) (S : Int) (rp : List Int) (a : Nat) :
    List (List Int) → Bool
  | [] => true
  | lCol :: lCols =>
    if dotSkipZero lCol rp 0 == targetRow B Bkn k n S a then
      checkKronRows B Bkn k n S rp (a + 1) lCols
    else false

def brentCheckScaled (L R P : MatInt) (m k n r : Nat) (S : Int) (B : Nat) : Bool :=
  if matShape L r (m * k) && matShape R r (k * n) && matShape P (m * n) r then
    if r * (maxAbsMat L * maxAbsMat R * maxAbsMat P) + S.natAbs < B then
      let Bi : Int := Int.ofNat B
      let Bkn : Int := Int.ofNat (Nat.pow B (k * n))
      let rPacks := R.map (polyEval Bi)
      let pPacks := (transpose P).map (polyEval Bkn)
      let rp := List.zipWith Int.mul rPacks pPacks
      checkKronRows Bi Bkn k n S rp 0 (transpose L)
    else false
  else false

theorem matShape_length (M : MatInt) (rows cols : Nat) (h : matShape M rows cols = true) :
    M.length = rows := by
  simp only [matShape, Bool.and_eq_true, beq_iff_eq] at h
  exact h.1

theorem matShape_row_length (M : MatInt) (rows cols : Nat) (h : matShape M rows cols = true)
    (r : List Int) (hr : r ∈ M) : r.length = cols := by
  simp only [matShape, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at h
  exact h.2 r hr

theorem matShape_getD_length (M : MatInt) (rows cols i : Nat)
    (h : matShape M rows cols = true) (hi : i < rows) :
    (M.getD i []).length = cols := by
  have hlen := matShape_length M rows cols h
  have hlt : i < M.length := by omega
  have hget : M.getD i [] = M[i] := by simp [List.getD, hlt]
  rw [hget]
  exact matShape_row_length M rows cols h M[i] (List.getElem_mem hlt)

theorem transposeGo_length (k : Nat) (rows : MatInt) :
    (transposeGo k rows).length = k := by
  induction k generalizing rows with
  | zero => rfl
  | succ k' ih => simp [transposeGo, ih]

theorem transposeGo_getD (k j : Nat) (rows : MatInt) (hj : j < k) :
    (transposeGo k rows).getD j [] = rows.map (fun row => row.getD j 0) := by
  induction k generalizing j rows with
  | zero => omega
  | succ k' ih =>
    cases j with
    | zero =>
      simp only [transposeGo, List.getD, List.getElem?_cons_zero, Option.getD_some]
      congr 1; funext row; cases row <;> rfl
    | succ j' =>
      simp only [transposeGo, List.getD, List.getElem?_cons_succ]
      rw [show (transposeGo k' (rows.map List.tail))[j']?.getD [] =
              (transposeGo k' (rows.map List.tail)).getD j' [] from rfl]
      rw [ih j' (rows.map List.tail) (Nat.lt_of_succ_lt_succ hj), List.map_map]
      congr 1; funext row; cases row <;> rfl

theorem transpose_getD (M : MatInt) (rows cols j : Nat)
    (h : matShape M rows cols = true) (hpos : 0 < rows) (hj : j < cols) :
    (transpose M).getD j [] = M.map (fun row => row.getD j 0) := by
  cases M with
  | nil =>
    have := matShape_length [] rows cols h
    simp at this; omega
  | cons r rs =>
    have hrlen : r.length = cols := matShape_row_length (r :: rs) rows cols h r (List.Mem.head rs)
    simp only [transpose, hrlen]
    exact transposeGo_getD cols j (r :: rs) hj

theorem transpose_length (M : MatInt) (rows cols : Nat)
    (h : matShape M rows cols = true) (hpos : 0 < rows) :
    (transpose M).length = cols := by
  cases M with
  | nil =>
    have := matShape_length [] rows cols h
    simp at this; omega
  | cons r rs =>
    have hrlen : r.length = cols := matShape_row_length (r :: rs) rows cols h r (List.Mem.head rs)
    simp only [transpose, hrlen]
    exact transposeGo_length cols (r :: rs)

theorem dotSkipZero_eq_add (xs ys : List Int) (acc : Int) :
    dotSkipZero xs ys acc = acc + dotList xs ys := by
  induction xs generalizing ys acc with
  | nil => simp [dotSkipZero, dotList]
  | cons x xs' ih =>
    cases ys with
    | nil => simp [dotSkipZero, dotList]
    | cons y ys' =>
      cases x with
      | ofNat n =>
        cases n with
        | zero =>
          simp only [dotSkipZero, dotList, ih]
          change acc + dotList xs' ys' = acc + (0 * y + dotList xs' ys')
          rw [Int.zero_mul, Int.zero_add]
        | succ k =>
          simp only [dotSkipZero, dotList, ih]
          change acc + Int.ofNat (k + 1) * y + dotList xs' ys' =
                 acc + (Int.ofNat (k + 1) * y + dotList xs' ys')
          rw [Int.add_assoc]
      | negSucc k =>
        simp only [dotSkipZero, dotList, ih]
        change acc + Int.negSucc k * y + dotList xs' ys' =
               acc + (Int.negSucc k * y + dotList xs' ys')
        rw [Int.add_assoc]

theorem checkKronRows_getD (B Bkn : Int) (k n : Nat) (S : Int) (rp : List Int)
    (a0 : Nat) (cols : List (List Int))
    (h : checkKronRows B Bkn k n S rp a0 cols = true)
    (idx : Nat) (hidx : idx < cols.length) :
    dotSkipZero (cols.getD idx []) rp 0 = targetRow B Bkn k n S (a0 + idx) := by
  induction cols generalizing a0 idx with
  | nil => simp at hidx
  | cons c cs ih =>
    simp only [checkKronRows] at h
    split at h
    · rename_i heq
      cases idx with
      | zero =>
        simp only [List.getD, List.getElem?_cons_zero, Option.getD_some, Nat.add_zero]
        exact beq_iff_eq.mp heq
      | succ idx' =>
        simp only [List.getD, List.getElem?_cons_succ]
        have hres := ih (a0 + 1) h idx' (Nat.lt_of_succ_lt_succ hidx)
        rw [show a0 + 1 + idx' = a0 + (idx' + 1) by omega] at hres
        exact hres
    · cases h

def dotSumUpTo (xs ys : List Int) : Nat → Int
  | 0 => 0
  | t + 1 => dotSumUpTo xs ys t + xs.getD t 0 * ys.getD t 0

theorem dotList_eq_dotSumUpTo (xs ys : List Int) (n : Nat) (hx : xs.length = n) (hy : ys.length = n) :
    dotList xs ys = dotSumUpTo xs ys n := by
  induction n generalizing xs ys with
  | zero =>
    cases xs <;> cases ys <;> simp_all [dotList, dotSumUpTo]
  | succ m ih =>
    cases xs with
    | nil => simp at hx
    | cons a us =>
      cases ys with
      | nil => simp at hy
      | cons b vs =>
        simp only [List.length_cons, Nat.add_right_cancel_iff] at hx hy
        have hstep : ∀ k, dotSumUpTo (a :: us) (b :: vs) (k + 1) = a * b + dotSumUpTo us vs k := by
          intro k
          induction k with
          | zero => simp [dotSumUpTo, List.getD]
          | succ j ihj =>
            change dotSumUpTo (a :: us) (b :: vs) (j + 1) +
                   (a :: us).getD (j + 1) 0 * (b :: vs).getD (j + 1) 0 =
                   a * b + (dotSumUpTo us vs j + us.getD j 0 * vs.getD j 0)
            rw [ihj, Int.add_assoc]
            rfl
        rw [hstep m, ← ih us vs hx hy]
        rfl

def targetRowSum (B Bkn : Int) (k n : Nat) (S : Int) (a : Nat) : Nat → Int
  | 0 => 0
  | t + 1 => targetRowSum B Bkn k n S a t + S * (intPow B ((a % k) * n + t) * intPow Bkn ((a / k) * n + t))

theorem targetRowGo_eq (B Bkn : Int) (k n : Nat) (S : Int) (a : Nat) (q : Nat) (acc : Int) :
    targetRowGo B Bkn S (a / k) (a % k) n q acc = acc + targetRowSum B Bkn k n S a q := by
  induction q generalizing acc with
  | zero => simp [targetRowGo, targetRowSum]
  | succ q' ih =>
    simp only [targetRowGo, targetRowSum, ih]
    change acc + S * (intPow B (a % k * n + q') * intPow Bkn (a / k * n + q')) +
           targetRowSum B Bkn k n S a q' =
           acc + (targetRowSum B Bkn k n S a q' +
           S * (intPow B (a % k * n + q') * intPow Bkn (a / k * n + q')))
    omega

theorem targetRow_eq_polySum (B Bkn : Int) (m k n : Nat) (S : Int) (a : Nat)
    (ha : a < m * k) (hkn : 0 < k) (hnn : 0 < n) :
    targetRow B Bkn k n S a =
      polySum Bkn (fun c => polySum B (fun b =>
        if a % k = b / n ∧ c = (a / k) * n + (b % n) then S else 0) (k * n)) (m * n) := by
  unfold targetRow
  rw [targetRowGo_eq, Int.zero_add]
  have hi : a / k < m := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact ha)
  have hj : a % k < k := Nat.mod_lt a hkn
  have hinner : ∀ c, c < m * n →
      polySum B (fun b => if a % k = b / n ∧ c = (a / k) * n + (b % n) then S else 0) (k * n) =
      if (a / k) * n ≤ c ∧ c < (a / k) * n + n then
        S * intPow B ((a % k) * n + (c - (a / k) * n))
      else 0 := by
    intro c _
    by_cases hcr : (a / k) * n ≤ c ∧ c < (a / k) * n + n
    · simp only [hcr, and_self, ↓reduceIte]
      let q0 := c - (a / k) * n
      have hq0_lt : q0 < n := by omega
      have hb0_lt : (a % k) * n + q0 < k * n := by
        have h1 : (a % k + 1) * n ≤ k * n := Nat.mul_le_mul_right n (Nat.succ_le_of_lt hj)
        rw [Nat.add_mul, Nat.one_mul] at h1
        omega
      have hcongr : polySum B (fun b => if a % k = b / n ∧ c = (a / k) * n + (b % n) then S else 0) (k * n) =
                    polySum B (fun b => if b = (a % k) * n + q0 then S else 0) (k * n) := by
        apply polySum_congr
        intro b _
        have hiff : (a % k = b / n ∧ c = (a / k) * n + (b % n)) ↔ b = (a % k) * n + q0 := by
          constructor
          · rintro ⟨h1, h2⟩
            have hmod : b % n = q0 := by omega
            have hdivmod := Nat.div_add_mod b n
            rw [← h1, hmod, Nat.mul_comm] at hdivmod
            omega
          · intro hb
            subst hb
            have hbn : ((a % k) * n + q0) / n = a % k := by
              rw [Nat.mul_comm, Nat.mul_add_div hnn, Nat.div_eq_of_lt hq0_lt, Nat.add_zero]
            have hbm : ((a % k) * n + q0) % n = q0 := by
              rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hq0_lt]
            omega
        by_cases hcond : b = (a % k) * n + q0
        · rw [ite_eq_left_iff.mpr (fun h => absurd (hiff.mpr hcond) h),
              ite_eq_left_iff.mpr (fun h => absurd hcond h)]
        · rw [ite_eq_right_iff.mpr (fun h => absurd (hiff.mp h) hcond),
              ite_eq_right_iff.mpr (fun h => absurd h hcond)]
      rw [hcongr, polySum_ite_eq B S ((a % k) * n + q0) (k * n) hb0_lt]
    · simp only [hcr, ↓reduceIte]
      have hcongr : polySum B (fun b => if a % k = b / n ∧ c = (a / k) * n + (b % n) then S else 0) (k * n) =
                    polySum B (fun _ => 0) (k * n) := by
        apply polySum_congr
        intro b _
        have hneg : ¬(a % k = b / n ∧ c = (a / k) * n + (b % n)) := by
          rintro ⟨_, h2⟩
          have hbmod := Nat.mod_lt b hnn
          omega
        split
        · exact absurd ‹_› hneg
        · rfl
      rw [hcongr, polySum_zero]
  rw [polySum_congr Bkn _ _ (m * n) hinner]
  have hblock : ∀ (N : Nat),
      polySum Bkn (fun c => if (a / k) * n ≤ c ∧ c < (a / k) * n + n then
          S * intPow B ((a % k) * n + (c - (a / k) * n)) else 0) N =
      targetRowSum B Bkn k n S a (min (N - (a / k) * n) n) := by
    intro N
    induction N with
    | zero => simp [polySum, targetRowSum]
    | succ M ih =>
      simp only [polySum, ih]
      by_cases h1 : (a / k) * n ≤ M ∧ M < (a / k) * n + n
      · simp only [h1, and_self, ↓reduceIte]
        have hmin1 : min (M + 1 - (a / k) * n) n = (M - (a / k) * n) + 1 := by omega
        have hmin2 : min (M - (a / k) * n) n = M - (a / k) * n := by omega
        rw [hmin1, hmin2]
        simp only [targetRowSum]
        have hMeq : (a / k) * n + (M - (a / k) * n) = M := by omega
        rw [hMeq, Int.mul_assoc]
      · simp only [h1, ↓reduceIte, Int.zero_mul, Int.add_zero]
        have hmin : min (M + 1 - (a / k) * n) n = min (M - (a / k) * n) n := by omega
        rw [hmin]
  rw [hblock (m * n)]
  have hle : (a / k) * n + n ≤ m * n := by
    have : (a / k + 1) * n ≤ m * n := Nat.mul_le_mul_right n (Nat.succ_le_of_lt hi)
    rw [Nat.add_mul, Nat.one_mul] at this
    exact this
  have hmin : min (m * n - (a / k) * n) n = n := by omega
  rw [hmin]

theorem getD_zipWith_mul (xs ys : List Int) (s : Nat) (h1 : s < xs.length) (h2 : s < ys.length) :
    (List.zipWith Int.mul xs ys).getD s 0 = xs.getD s 0 * ys.getD s 0 := by
  induction xs generalizing ys s with
  | nil => simp at h1
  | cons x xs' ih =>
    cases ys with
    | nil => simp at h2
    | cons y ys' =>
      cases s with
      | zero => rfl
      | succ s' =>
        simp only [List.zipWith_cons_cons, List.getD, List.getElem?_cons_succ]
        exact ih ys' s' (Nat.lt_of_succ_lt_succ h1) (Nat.lt_of_succ_lt_succ h2)

/-- **MASTER SOUNDNESS THEOREM FOR `brentCheckScaled`:**
    If `brentCheckScaled L R P m k n r S B = true`, then EVERY ONE of the `(m*k)*(k*n)*(m*n)`
    exact Brent tensor identities holds over `Int`. -/
theorem brentCheckScaled_sound (L R P : MatInt) (m k n r : Nat) (S : Int) (B : Nat)
    (hr : 0 < r) (hok : brentCheckScaled L R P m k n r S B = true) :
    ∀ (i : Fin m) (j : Fin k) (p : Fin k) (q : Fin n) (u : Fin m) (v : Fin n),
      brentSum L R P (i.val * k + j.val) (p.val * n + q.val) (u.val * n + v.val) =
        if u.val = i.val ∧ j.val = p.val ∧ v.val = q.val then S else 0 := by
  intro i j p q u v
  have hm : 0 < m := Nat.pos_of_ne_zero (by intro h; have := i.isLt; omega)
  have hk : 0 < k := Nat.pos_of_ne_zero (by intro h; have := j.isLt; omega)
  have hn : 0 < n := Nat.pos_of_ne_zero (by intro h; have := q.isLt; omega)
  unfold brentCheckScaled at hok
  split at hok
  · rename_i hshapes
    simp only [Bool.and_eq_true] at hshapes
    rcases hshapes with ⟨⟨hLsh, hRsh⟩, hPsh⟩
    split at hok
    · rename_i hbound
      let Bi : Int := Int.ofNat B
      let Bkn : Int := Int.ofNat (Nat.pow B (k * n))
      let rPacks := R.map (polyEval Bi)
      let pPacks := (transpose P).map (polyEval Bkn)
      let rp := List.zipWith Int.mul rPacks pPacks
      have hBpos : 0 < B := by omega
      have hLlen : L.length = r := matShape_length L r (m * k) hLsh
      have hRlen : R.length = r := matShape_length R r (k * n) hRsh
      have hPlen : P.length = m * n := matShape_length P (m * n) r hPsh
      have hmn_pos : 0 < m * n := Nat.mul_pos hm hn
      let a := i.val * k + j.val
      let b := p.val * n + q.val
      let c := u.val * n + v.val
      have ha_lt : a < m * k := by
        have h1 : (i.val + 1) * k ≤ m * k := Nat.mul_le_mul_right k (Nat.succ_le_of_lt i.isLt)
        rw [Nat.add_mul, Nat.one_mul] at h1
        have := j.isLt; omega
      have hb_lt : b < k * n := by
        have h1 : (p.val + 1) * n ≤ k * n := Nat.mul_le_mul_right n (Nat.succ_le_of_lt p.isLt)
        rw [Nat.add_mul, Nat.one_mul] at h1
        have := q.isLt; omega
      have hc_lt : c < m * n := by
        have h1 : (u.val + 1) * n ≤ m * n := Nat.mul_le_mul_right n (Nat.succ_le_of_lt u.isLt)
        rw [Nat.add_mul, Nat.one_mul] at h1
        have := v.isLt; omega
      have htLlen : (transpose L).length = m * k := transpose_length L r (m * k) hLsh hr
      have hrow_eq := checkKronRows_getD Bi Bkn k n S rp 0 (transpose L) hok a (by rw [htLlen]; exact ha_lt)
      rw [Nat.zero_add, transpose_getD L r (m * k) a hLsh hr ha_lt, dotSkipZero_eq_add, Int.zero_add] at hrow_eq
      have htPlen : (transpose P).length = r := transpose_length P (m * n) r hPsh hmn_pos
      have hrp_len : rp.length = r := by simp [rp, rPacks, pPacks, hRlen, htPlen]
      have hcol_len : (L.map (fun row => row.getD a 0)).length = r := by simp [hLlen]
      rw [dotList_eq_dotSumUpTo _ _ r hcol_len hrp_len] at hrow_eq
      have hdot_expand : ∀ t, t ≤ r →
          dotSumUpTo (L.map (fun row => row.getD a 0)) rp t =
          polySum Bkn (fun cc => polySum Bi (fun bb => brentSumUpTo L R P a bb cc t) (k * n)) (m * n) := by
        intro t ht
        induction t with
        | zero =>
          simp only [dotSumUpTo, brentSumUpTo]
          have h0 : polySum Bkn (fun _ => polySum Bi (fun _ => 0) (k * n)) (m * n) = 0 := by
            rw [polySum_congr Bkn _ (fun _ => 0) (m * n) (fun _ _ => polySum_zero Bi (k * n))]
            exact polySum_zero Bkn (m * n)
          exact h0.symm
        | succ s ih =>
          have hs_lt : s < r := by omega
          have ih' := ih (Nat.le_of_lt hs_lt)
          have hLs : (L.map (fun row => row.getD a 0)).getD s 0 = matAt L s a := by
            have hlt : s < L.length := by omega
            simp [List.getD, hlt, matAt]
          have hRs : rPacks.getD s 0 = polySum Bi (fun bb => matAt R s bb) (k * n) := by
            have hlt : s < R.length := by omega
            have hrlen : (R.getD s []).length = k * n := matShape_getD_length R r (k * n) s hRsh hs_lt
            have hget : rPacks.getD s 0 = polyEval Bi (R.getD s []) := by simp [rPacks, List.getD, hlt]
            rw [hget, polyEval_eq_polySum, hrlen]; rfl
          have hPs : pPacks.getD s 0 = polySum Bkn (fun cc => matAt P cc s) (m * n) := by
            have hlt : s < (transpose P).length := by omega
            have hget : pPacks.getD s 0 = polyEval Bkn ((transpose P).getD s []) := by simp [pPacks, List.getD, hlt]
            rw [hget, transpose_getD P (m * n) r s hPsh hmn_pos hs_lt, polyEval_eq_polySum]
            rw [List.length_map, hPlen]
            apply polySum_congr
            intro cc hcc
            have hltP : cc < P.length := by omega
            simp [List.getD, hltP, matAt]
          have hrps : rp.getD s 0 = rPacks.getD s 0 * pPacks.getD s 0 := by
            have hlt1 : s < rPacks.length := by simp [rPacks, hRlen, hs_lt]
            have hlt2 : s < pPacks.length := by simp [pPacks, htPlen, hs_lt]
            exact getD_zipWith_mul rPacks pPacks s hlt1 hlt2
          have hterm : matAt L s a * (polySum Bi (fun bb => matAt R s bb) (k * n) *
              polySum Bkn (fun cc => matAt P cc s) (m * n)) =
              polySum Bkn (fun cc => polySum Bi (fun bb => matAt L s a * matAt R s bb * matAt P cc s) (k * n)) (m * n) := by
            rw [← polySum_mul_left Bkn _ _ (m * n), ← polySum_mul_left Bkn _ _ (m * n)]
            apply polySum_congr; intro cc _
            rw [← polySum_mul_right Bi _ _ (k * n), ← polySum_mul_left Bi _ _ (k * n)]
            apply polySum_congr; intro bb _
            rw [Int.mul_assoc]
          simp only [dotSumUpTo]
          rw [ih', hLs, hrps, hRs, hPs, hterm, ← polySum_add Bkn _ _ (m * n)]
          apply polySum_congr; intro cc _
          rw [← polySum_add Bi _ _ (k * n)]
          rfl
      rw [hdot_expand r (Nat.le_refl r), targetRow_eq_polySum Bi Bkn m k n S a ha_lt hk hn] at hrow_eq
      let δ : Nat → Nat → Int := fun bb cc => if a % k = bb / n ∧ cc = (a / k) * n + (bb % n) then S else 0
      let D : Nat → Nat → Int := fun bb cc => brentSumUpTo L R P a bb cc r - δ bb cc
      have hzero_outer : polySum Bkn (fun cc => polySum Bi (fun bb => D bb cc) (k * n)) (m * n) = 0 := by
        have hsub : polySum Bkn (fun cc => polySum Bi (fun bb => D bb cc) (k * n)) (m * n) =
            polySum Bkn (fun cc => polySum Bi (fun bb => brentSumUpTo L R P a bb cc r) (k * n)) (m * n) -
            polySum Bkn (fun cc => polySum Bi (fun bb => δ bb cc) (k * n)) (m * n) := by
          rw [← polySum_sub Bkn]
          apply polySum_congr; intro cc _; rw [← polySum_sub Bi]
        rw [hsub, hrow_eq, Int.sub_self]
      have hDbound : ∀ bb cc, (D bb cc).natAbs < B := by
        intro bb cc
        dsimp only [D]
        have h1 := brentSumUpTo_natAbs_le L R P a bb cc r
        have h2 : (δ bb cc).natAbs ≤ S.natAbs := by
          dsimp only [δ]; split; exact Nat.le_refl _; exact Nat.zero_le _
        have htri : (brentSumUpTo L R P a bb cc r - δ bb cc).natAbs ≤
            (brentSumUpTo L R P a bb cc r).natAbs + (δ bb cc).natAbs := by
          rw [Int.sub_eq_add_neg]
          have := Int.natAbs_add_le (brentSumUpTo L R P a bb cc r) (-δ bb cc)
          rw [Int.natAbs_neg] at this; exact this
        omega
      have houter_eval : polyEval (Int.ofNat (Nat.pow B (k * n)))
          (listOfFun (fun cc => polyEval Bi (listOfFun (fun bb => D bb cc) (k * n))) (m * n)) = 0 := by
        rw [polyEval_listOfFun]
        have heq : polySum Bkn (fun cc => polyEval Bi (listOfFun (fun bb => D bb cc) (k * n))) (m * n) =
                   polySum Bkn (fun cc => polySum Bi (fun bb => D bb cc) (k * n)) (m * n) := by
          apply polySum_congr; intro cc _; exact polyEval_listOfFun Bi (fun bb => D bb cc) (k * n)
        exact heq.trans hzero_outer
      have houter_bound : ∀ x ∈ listOfFun (fun cc => polyEval Bi (listOfFun (fun bb => D bb cc) (k * n))) (m * n),
          x.natAbs < Nat.pow B (k * n) := by
        intro x hx
        rcases (mem_listOfFun _ _ _).mp hx with ⟨cc, _, rfl⟩
        have hlt := polyEval_natAbs_lt B hBpos (listOfFun (fun bb => D bb cc) (k * n)) (by
          intro y hy; rcases (mem_listOfFun _ _ _).mp hy with ⟨bb, _, rfl⟩; exact hDbound bb cc)
        rw [listOfFun_length] at hlt; exact hlt
      have hall_c := polyEval_eq_zero_of_bound (Nat.pow B (k * n)) _ houter_bound houter_eval
      have hc_zero : polyEval Bi (listOfFun (fun bb => D bb c) (k * n)) = 0 :=
        hall_c _ ((mem_listOfFun _ _ _).mpr ⟨c, hc_lt, rfl⟩)
      have hinner_bound : ∀ y ∈ listOfFun (fun bb => D bb c) (k * n), y.natAbs < B := by
        intro y hy; rcases (mem_listOfFun _ _ _).mp hy with ⟨bb, _, rfl⟩; exact hDbound bb c
      have hall_b := polyEval_eq_zero_of_bound B _ hinner_bound hc_zero
      have hDbc : D b c = 0 := hall_b _ ((mem_listOfFun _ _ _).mpr ⟨b, hb_lt, rfl⟩)
      have hbrent_eq : brentSum L R P a b c = δ b c := by
        unfold brentSum; rw [hLlen]
        have : brentSumUpTo L R P a b c r - δ b c = 0 := hDbc
        omega
      rw [hbrent_eq]
      have ha_div : a / k = i.val := by
        show (i.val * k + j.val) / k = i.val
        rw [Nat.mul_comm, Nat.mul_add_div hk, Nat.div_eq_of_lt j.isLt, Nat.add_zero]
      have ha_mod : a % k = j.val := by
        show (i.val * k + j.val) % k = j.val
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]
      have hb_div : b / n = p.val := by
        show (p.val * n + q.val) / n = p.val
        rw [Nat.mul_comm, Nat.mul_add_div hn, Nat.div_eq_of_lt q.isLt, Nat.add_zero]
      have hb_mod : b % n = q.val := by
        show (p.val * n + q.val) % n = q.val
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt q.isLt]
      have hc_div : c / n = u.val := by
        show (u.val * n + v.val) / n = u.val
        rw [Nat.mul_comm, Nat.mul_add_div hn, Nat.div_eq_of_lt v.isLt, Nat.add_zero]
      have hc_mod : c % n = v.val := by
        show (u.val * n + v.val) % n = v.val
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt v.isLt]
      dsimp only [δ]
      rw [ha_div, ha_mod, hb_div, hb_mod]
      have hiff : (j.val = p.val ∧ c = i.val * n + q.val) ↔ (u.val = i.val ∧ j.val = p.val ∧ v.val = q.val) := by
        constructor
        · rintro ⟨hjp, hceq⟩
          have hu : u.val = i.val := by
            rw [← hc_div, hceq, Nat.mul_comm, Nat.mul_add_div hn, Nat.div_eq_of_lt q.isLt, Nat.add_zero]
          have hv : v.val = q.val := by
            rw [← hc_mod, hceq, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt q.isLt]
          exact ⟨hu, hjp, hv⟩
        · rintro ⟨hui, hjp, hvq⟩
          exact ⟨hjp, by show u.val * n + v.val = i.val * n + q.val; rw [hui, hvq]⟩
      by_cases hcond : u.val = i.val ∧ j.val = p.val ∧ v.val = q.val
      · simp [hiff.mpr hcond, hcond]
      · simp [show ¬(j.val = p.val ∧ c = i.val * n + q.val) from fun h => hcond (hiff.mp h), hcond]
    · cases hok
  · cases hok

/-! ## Section 3: Exact Laurent Polynomials Z[t, t^-1] & Symbolic 4x4x4 Brent Verifier -/

/-- Exact Laurent polynomial `cm1 * t^-1 + c0 + c1 * t`. -/
structure L3 where
  cm1 : Int
  c0  : Int
  c1  : Int
  deriving BEq, DecidableEq, Repr

/-- Exact Laurent polynomial of degree in `[-2, 2]`. -/
structure L5 where
  cm2 : Int
  cm1 : Int
  c0  : Int
  c1  : Int
  c2  : Int
  deriving BEq, DecidableEq, Repr

/-- Exact Laurent polynomial of degree in `[-3, 3]`. -/
structure L7 where
  cm3 : Int
  cm2 : Int
  cm1 : Int
  c0  : Int
  c1  : Int
  c2  : Int
  c3  : Int
  deriving BEq, DecidableEq, Repr

/-- Exact Laurent polynomial of degree in `[-6, 6]`. -/
structure L13 where
  cm6 : Int
  cm5 : Int
  cm4 : Int
  cm3 : Int
  cm2 : Int
  cm1 : Int
  c0  : Int
  c1  : Int
  c2  : Int
  c3  : Int
  c4  : Int
  c5  : Int
  c6  : Int
  deriving BEq, DecidableEq, Repr

def L3.zero : L3 := ⟨0, 0, 0⟩
def L5.zero : L5 := ⟨0, 0, 0, 0, 0⟩
def L7.zero : L7 := ⟨0, 0, 0, 0, 0, 0, 0⟩
def L7.const (c : Int) : L7 := ⟨0, 0, 0, c, 0, 0, 0⟩
def L13.const (c : Int) : L13 := ⟨0, 0, 0, 0, 0, 0, c, 0, 0, 0, 0, 0, 0⟩

def L3.maxAbs (x : L3) : Nat := max x.cm1.natAbs (max x.c0.natAbs x.c1.natAbs)

def L3.toList (x : L3) : List Int := [x.cm1, x.c0, x.c1]
def L5.toList (x : L5) : List Int := [x.cm2, x.cm1, x.c0, x.c1, x.c2]
def L7.toList (x : L7) : List Int := [x.cm3, x.cm2, x.cm1, x.c0, x.c1, x.c2, x.c3]
def L13.toList (x : L13) : List Int :=
  [x.cm6, x.cm5, x.cm4, x.cm3, x.cm2, x.cm1, x.c0, x.c1, x.c2, x.c3, x.c4, x.c5, x.c6]

def L3.mulL3 (a b : L3) : L5 :=
  ⟨a.cm1 * b.cm1,
   a.cm1 * b.c0 + a.c0 * b.cm1,
   a.cm1 * b.c1 + a.c0 * b.c0 + a.c1 * b.cm1,
   a.c0 * b.c1 + a.c1 * b.c0,
   a.c1 * b.c1⟩

def L5.add (a b : L5) : L5 :=
  ⟨a.cm2 + b.cm2, a.cm1 + b.cm1, a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2⟩

def L5.mulL3 (a : L5) (b : L3) : L7 :=
  ⟨a.cm2 * b.cm1,
   a.cm2 * b.c0 + a.cm1 * b.cm1,
   a.cm2 * b.c1 + a.cm1 * b.c0 + a.c0 * b.cm1,
   a.cm1 * b.c1 + a.c0 * b.c0 + a.c1 * b.cm1,
   a.c0 * b.c1 + a.c1 * b.c0 + a.c2 * b.cm1,
   a.c1 * b.c1 + a.c2 * b.c0,
   a.c2 * b.c1⟩

def L3.mul3 (a b c : L3) : L7 := (L3.mulL3 a b).mulL3 c

def L7.add (a b : L7) : L7 :=
  ⟨a.cm3 + b.cm3, a.cm2 + b.cm2, a.cm1 + b.cm1, a.c0 + b.c0,
   a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3⟩

def L7.sub (a b : L7) : L7 :=
  ⟨a.cm3 - b.cm3, a.cm2 - b.cm2, a.cm1 - b.cm1, a.c0 - b.c0,
   a.c1 - b.c1, a.c2 - b.c2, a.c3 - b.c3⟩

def L7.mulL7 (a b : L7) : L13 :=
  ⟨a.cm3 * b.cm3,
   a.cm3 * b.cm2 + a.cm2 * b.cm3,
   a.cm3 * b.cm1 + a.cm2 * b.cm2 + a.cm1 * b.cm3,
   a.cm3 * b.c0  + a.cm2 * b.cm1 + a.cm1 * b.cm2 + a.c0 * b.cm3,
   a.cm3 * b.c1  + a.cm2 * b.c0  + a.cm1 * b.cm1 + a.c0 * b.cm2 + a.c1 * b.cm3,
   a.cm3 * b.c2  + a.cm2 * b.c1  + a.cm1 * b.c0  + a.c0 * b.cm1 + a.c1 * b.cm2 + a.c2 * b.cm3,
   a.cm3 * b.c3  + a.cm2 * b.c2  + a.cm1 * b.c1  + a.c0 * b.c0  + a.c1 * b.cm1 + a.c2 * b.cm2 + a.c3 * b.cm3,
   a.cm2 * b.c3  + a.cm1 * b.c2  + a.c0  * b.c1  + a.c1 * b.c0  + a.c2 * b.cm1 + a.c3 * b.cm2,
   a.cm1 * b.c3  + a.c0  * b.c2  + a.c1  * b.c1  + a.c2 * b.c0  + a.c3 * b.cm1,
   a.c0  * b.c3  + a.c1  * b.c2  + a.c2  * b.c1  + a.c3 * b.c0,
   a.c1  * b.c3  + a.c2  * b.c2  + a.c3  * b.c1,
   a.c2  * b.c3  + a.c3  * b.c2,
   a.c3  * b.c3⟩

theorem L3.mulL3_toList (a b : L3) : (L3.mulL3 a b).toList = polyMul a.toList b.toList := by
  cases a; cases b
  simp only [L3.mulL3, L5.toList, L3.toList, polyMul, polyAdd, List.map, List.cons.injEq]
  repeat (first | apply And.intro | trivial | omega)

theorem L5.mulL3_toList (a : L5) (b : L3) : (L5.mulL3 a b).toList = polyMul a.toList b.toList := by
  cases a; cases b
  simp only [L5.mulL3, L7.toList, L5.toList, L3.toList, polyMul, polyAdd, List.map, List.cons.injEq]
  repeat (first | apply And.intro | trivial | omega)

theorem L7.mulL7_toList (a b : L7) : (L7.mulL7 a b).toList = polyMul a.toList b.toList := by
  cases a; cases b
  simp only [L7.mulL7, L13.toList, L7.toList, polyMul, polyAdd, List.map, List.cons.injEq]
  repeat (first | apply And.intro | trivial | omega)

def L3.evalBase (B : Int) (x : L3) : Int :=
  Int.add x.cm1 (Int.mul B (Int.add x.c0 (Int.mul B x.c1)))

def L5.evalBase (B : Int) (x : L5) : Int := polyEval B x.toList
def L7.evalBase (B : Int) (x : L7) : Int := polyEval B x.toList

theorem L3.evalBase_eq_polyEval (B : Int) (x : L3) : L3.evalBase B x = polyEval B x.toList := by
  cases x; simp [L3.evalBase, L3.toList, polyEval]

theorem L5.evalBase_mulL3 (B : Int) (a b : L3) :
    L5.evalBase B (L3.mulL3 a b) = L3.evalBase B a * L3.evalBase B b := by
  rw [L5.evalBase, L3.mulL3_toList, polyEval_polyMul, ← L3.evalBase_eq_polyEval, ← L3.evalBase_eq_polyEval]

theorem L7.evalBase_mulL3 (B : Int) (a : L5) (b : L3) :
    L7.evalBase B (L5.mulL3 a b) = L5.evalBase B a * L3.evalBase B b := by
  rw [L7.evalBase, L5.mulL3_toList, polyEval_polyMul, ← L3.evalBase_eq_polyEval]; rfl

theorem L7.evalBase_mul3 (B : Int) (a b c : L3) :
    L7.evalBase B (L3.mul3 a b c) = L3.evalBase B a * L3.evalBase B b * L3.evalBase B c := by
  unfold L3.mul3
  rw [L7.evalBase_mulL3, L5.evalBase_mulL3]

theorem L7.evalBase_add (B : Int) (a b : L7) :
    L7.evalBase B (a.add b) = L7.evalBase B a + L7.evalBase B b := by
  have h : (a.add b).toList = polyAdd a.toList b.toList := by
    cases a; cases b; rfl
  rw [L7.evalBase, h, polyEval_polyAdd]; rfl

theorem L7.evalBase_sub (B : Int) (a b : L7) :
    L7.evalBase B (a.sub b) = L7.evalBase B a - L7.evalBase B b := by
  have h : (a.sub b).add b = a := by
    cases a; cases b
    simp only [L7.sub, L7.add, L7.mk.injEq]
    omega
  have he := L7.evalBase_add B (a.sub b) b
  rw [h] at he
  omega

theorem L7.evalBase_zero (B : Int) : L7.evalBase B L7.zero = 0 := by
  simp [L7.evalBase, L7.zero, L7.toList, polyEval]

theorem L7.evalBase_const (B c : Int) : L7.evalBase B (L7.const c) = c * intPow B 3 := by
  change 0 + B * (0 + B * (0 + B * (c + B * (0 + B * (0 + B * (0 + B * 0)))))) =
         c * (B * (B * (B * 1)))
  grind

theorem L7.eq_zero_of_toList (x : L7) (h : ∀ d ∈ x.toList, d = 0) : x = L7.zero := by
  cases x with | mk a0 a1 a2 a3 a4 a5 a6 =>
  simp only [L7.toList, List.mem_cons, List.not_mem_nil, or_false] at h
  have h0 : a0 = 0 := h a0 (by simp)
  have h1 : a1 = 0 := h a1 (by simp)
  have h2 : a2 = 0 := h a2 (by simp)
  have h3 : a3 = 0 := h a3 (by simp)
  have h4 : a4 = 0 := h a4 (by simp)
  have h5 : a5 = 0 := h a5 (by simp)
  have h6 : a6 = 0 := h a6 (by simp)
  subst h0 h1 h2 h3 h4 h5 h6
  rfl

theorem L7.eq_of_sub_eq_zero (x y : L7) (h : x.sub y = L7.zero) : x = y := by
  cases x; cases y
  simp only [L7.sub, L7.zero, L7.mk.injEq] at h ⊢
  omega

abbrev MatL3 := List (List L3)

def matL3At (M : MatL3) (i j : Nat) : L3 :=
  (M.getD i []).getD j L3.zero

def matL3Shape (M : MatL3) (rows cols : Nat) : Bool :=
  M.length == rows && M.all (fun r => r.length == cols)

def maxAbsRowL3 : List L3 → Nat
  | [] => 0
  | x :: xs => max x.maxAbs (maxAbsRowL3 xs)

def maxAbsMatL3 : MatL3 → Nat
  | [] => 0
  | r :: rs => max (maxAbsRowL3 r) (maxAbsMatL3 rs)

def laurentBrentSumUpTo (U V W : MatL3) (a b c : Nat) : Nat → L7
  | 0 => L7.zero
  | t + 1 => (laurentBrentSumUpTo U V W a b c t).add
               (L3.mul3 (matL3At U t a) (matL3At V t b) (matL3At W c t))

def laurentBrentSum (U V W : MatL3) (a b c : Nat) : L7 :=
  laurentBrentSumUpTo U V W a b c U.length

theorem L3_mul3_bound (a b c : L3) (ma mb mc : Nat)
    (ha : a.maxAbs ≤ ma) (hb : b.maxAbs ≤ mb) (hc : c.maxAbs ≤ mc) :
    ∀ d ∈ (L3.mul3 a b c).toList, d.natAbs ≤ 9 * (ma * mb * mc) := by
  cases a with | mk a0 a1 a2 =>
  cases b with | mk b0 b1 b2 =>
  cases c with | mk c0 c1 c2 =>
  simp only [L3.maxAbs] at ha hb hc
  have ha0 : a0.natAbs ≤ ma := Nat.le_trans (Nat.le_max_left _ _) ha
  have ha1 : a1.natAbs ≤ ma := Nat.le_trans (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)) ha
  have ha2 : a2.natAbs ≤ ma := Nat.le_trans (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)) ha
  have hb0 : b0.natAbs ≤ mb := Nat.le_trans (Nat.le_max_left _ _) hb
  have hb1 : b1.natAbs ≤ mb := Nat.le_trans (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)) hb
  have hb2 : b2.natAbs ≤ mb := Nat.le_trans (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)) hb
  have hc0 : c0.natAbs ≤ mc := Nat.le_trans (Nat.le_max_left _ _) hc
  have hc1 : c1.natAbs ≤ mc := Nat.le_trans (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)) hc
  have hc2 : c2.natAbs ≤ mc := Nat.le_trans (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)) hc
  let M2 := ma * mb
  let M3 := ma * mb * mc
  have hmul2 : ∀ (x y : Int), x.natAbs ≤ ma → y.natAbs ≤ mb → (x * y).natAbs ≤ M2 := fun x y hx hy => by
    rw [Int.natAbs_mul]; exact Nat.mul_le_mul hx hy
  have hprod : ∀ (u z : Int) (k : Nat), u.natAbs ≤ k * M2 → z.natAbs ≤ mc → (u * z).natAbs ≤ k * M3 := by
    intro u z k hu hz; rw [Int.natAbs_mul]
    have h1 := Nat.mul_le_mul hu hz; rw [Nat.mul_assoc] at h1; exact h1
  have hle9 : ∀ (n k : Nat), n ≤ k * M3 → k ≤ 9 → n ≤ 9 * M3 := fun n k hnk hk =>
    Nat.le_trans hnk (Nat.mul_le_mul_right M3 hk)
  have hadd2 : ∀ (u v : Int) (k1 k2 : Nat), u.natAbs ≤ k1 * M3 → v.natAbs ≤ k2 * M3 →
      (u + v).natAbs ≤ (k1 + k2) * M3 := by
    intro u v k1 k2 hu hv
    rw [Nat.add_mul]
    exact Nat.le_trans (Int.natAbs_add_le u v) (Nat.add_le_add hu hv)
  have hadd3 : ∀ (u v w : Int) (k1 k2 k3 : Nat),
      u.natAbs ≤ k1 * M3 → v.natAbs ≤ k2 * M3 → w.natAbs ≤ k3 * M3 →
      (u + v + w).natAbs ≤ (k1 + k2 + k3) * M3 := fun u v w k1 k2 k3 hu hv hw =>
    hadd2 (u + v) w (k1 + k2) k3 (hadd2 u v k1 k2 hu hv) hw
  have m0 : (a0 * b0).natAbs ≤ 1 * M2 := by rw [Nat.one_mul]; exact hmul2 _ _ ha0 hb0
  have m1 : (a0 * b1 + a1 * b0).natAbs ≤ 2 * M2 := by
    have h := Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add (hmul2 _ _ ha0 hb1) (hmul2 _ _ ha1 hb0))
    omega
  have m2 : (a0 * b2 + a1 * b1 + a2 * b0).natAbs ≤ 3 * M2 := by
    have h1 := Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add (hmul2 _ _ ha0 hb2) (hmul2 _ _ ha1 hb1))
    have h2 := Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add h1 (hmul2 _ _ ha2 hb0))
    omega
  have m3 : (a1 * b2 + a2 * b1).natAbs ≤ 2 * M2 := by
    have h := Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add (hmul2 _ _ ha1 hb2) (hmul2 _ _ ha2 hb1))
    omega
  have m4 : (a2 * b2).natAbs ≤ 1 * M2 := by rw [Nat.one_mul]; exact hmul2 _ _ ha2 hb2
  intro d hd
  simp only [L3.mul3, L3.mulL3, L5.mulL3, L7.toList, List.mem_cons, List.not_mem_nil, or_false] at hd
  rcases hd with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact hle9 _ 1 (hprod _ _ 1 m0 hc0) (by omega)
  · exact hle9 _ 3 (hadd2 _ _ 1 2 (hprod _ _ 1 m0 hc1) (hprod _ _ 2 m1 hc0)) (by omega)
  · exact hle9 _ 6 (hadd3 _ _ _ 1 2 3 (hprod _ _ 1 m0 hc2) (hprod _ _ 2 m1 hc1) (hprod _ _ 3 m2 hc0)) (by omega)
  · exact hle9 _ 7 (hadd3 _ _ _ 2 3 2 (hprod _ _ 2 m1 hc2) (hprod _ _ 3 m2 hc1) (hprod _ _ 2 m3 hc0)) (by omega)
  · exact hle9 _ 6 (hadd3 _ _ _ 3 2 1 (hprod _ _ 3 m2 hc2) (hprod _ _ 2 m3 hc1) (hprod _ _ 1 m4 hc0)) (by omega)
  · exact hle9 _ 3 (hadd2 _ _ 2 1 (hprod _ _ 2 m3 hc2) (hprod _ _ 1 m4 hc1)) (by omega)
  · exact hle9 _ 1 (hprod _ _ 1 m4 hc2) (by omega)

theorem matL3At_maxAbs_le (M : MatL3) (i j : Nat) : (matL3At M i j).maxAbs ≤ maxAbsMatL3 M := by
  have hrow : ∀ (r : List L3) (jj : Nat), (r.getD jj L3.zero).maxAbs ≤ maxAbsRowL3 r := by
    intro r
    induction r with
    | nil => intro jj; simp [List.getD, L3.zero, L3.maxAbs, maxAbsRowL3]
    | cons x xs ih =>
      intro jj
      cases jj with
      | zero => simp [List.getD, maxAbsRowL3]; exact Nat.le_max_left _ _
      | succ jj' => simp only [List.getD, List.getElem?_cons_succ, maxAbsRowL3]; exact Nat.le_trans (ih jj') (Nat.le_max_right _ _)
  induction M generalizing i with
  | nil => simp [matL3At, List.getD, L3.zero, L3.maxAbs, maxAbsMatL3]
  | cons r rs ih =>
    cases i with
    | zero =>
      simp only [matL3At, List.getD, List.getElem?_cons_zero, Option.getD_some, maxAbsMatL3]
      exact Nat.le_trans (hrow r j) (Nat.le_max_left _ _)
    | succ i' =>
      simp only [matL3At, List.getD, List.getElem?_cons_succ, maxAbsMatL3]
      exact Nat.le_trans (ih i') (Nat.le_max_right _ _)

theorem laurentBrentSumUpTo_bound (U V W : MatL3) (a b c t : Nat) :
    ∀ d ∈ (laurentBrentSumUpTo U V W a b c t).toList,
      d.natAbs ≤ t * (9 * (maxAbsMatL3 U * maxAbsMatL3 V * maxAbsMatL3 W)) := by
  induction t with
  | zero =>
    intro d hd
    simp only [laurentBrentSumUpTo, L7.zero, L7.toList, List.mem_cons, List.not_mem_nil, or_false] at hd
    rcases hd with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp
  | succ k ih =>
    have hterm := L3_mul3_bound _ _ _ _ _ _ (matL3At_maxAbs_le U k a)
        (matL3At_maxAbs_le V k b) (matL3At_maxAbs_le W c k)
    cases hprev : laurentBrentSumUpTo U V W a b c k with | mk p0 p1 p2 p3 p4 p5 p6 =>
    cases htrm : L3.mul3 (matL3At U k a) (matL3At V k b) (matL3At W c k) with | mk t0 t1 t2 t3 t4 t5 t6 =>
    rw [hprev] at ih
    rw [htrm] at hterm
    simp only [L7.toList, List.mem_cons, List.not_mem_nil, or_false] at ih hterm
    intro d hd
    simp only [laurentBrentSumUpTo, hprev, htrm, L7.add, L7.toList, List.mem_cons, List.not_mem_nil, or_false] at hd
    rw [Nat.succ_mul]
    rcases hd with rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · have := Int.natAbs_add_le p0 t0; have := ih p0 (by simp); have := hterm t0 (by simp); omega
    · have := Int.natAbs_add_le p1 t1; have := ih p1 (by simp); have := hterm t1 (by simp); omega
    · have := Int.natAbs_add_le p2 t2; have := ih p2 (by simp); have := hterm t2 (by simp); omega
    · have := Int.natAbs_add_le p3 t3; have := ih p3 (by simp); have := hterm t3 (by simp); omega
    · have := Int.natAbs_add_le p4 t4; have := ih p4 (by simp); have := hterm t4 (by simp); omega
    · have := Int.natAbs_add_le p5 t5; have := ih p5 (by simp); have := hterm t5 (by simp); omega
    · have := Int.natAbs_add_le p6 t6; have := ih p6 (by simp); have := hterm t6 (by simp); omega

/-- Fast 3-level Kronecker symbolic Laurent Brent checker (`B` for `t`, `B^7` for `b`, `B^112` for `c`). -/
def laurentBrentCheckScaled (U V W : MatL3) (r : Nat) (S : Int) (B : Nat) : Bool :=
  if matL3Shape U r 16 && matL3Shape V r 16 && matL3Shape W 16 r then
    if r * (9 * (maxAbsMatL3 U * maxAbsMatL3 V * maxAbsMatL3 W)) + S.natAbs < B then
      let Bi : Int := Int.ofNat B
      let BtNat : Nat := Nat.pow B 7
      let Bt : Int := Int.ofNat BtNat
      let Bbt : Int := Int.ofNat (Nat.pow BtNat 16)
      let Ueval : MatInt := U.map (fun row => row.map (L3.evalBase Bi))
      let Veval : MatInt := V.map (fun row => row.map (L3.evalBase Bi))
      let Weval : MatInt := W.map (fun row => row.map (L3.evalBase Bi))
      let vPacks := Veval.map (polyEval Bt)
      let wPacks := (transpose Weval).map (polyEval Bbt)
      let vw := List.zipWith Int.mul vPacks wPacks
      let St3 := Int.mul S (intPow Bi 3)
      checkKronRows Bt Bbt 4 4 St3 vw 0 (transpose Ueval)
    else false
  else false

theorem matL3Shape_eval_matShape (M : MatL3) (rows cols : Nat) (B : Int)
    (h : matL3Shape M rows cols = true) :
    matShape (M.map (fun row => row.map (L3.evalBase B))) rows cols = true := by
  simp only [matL3Shape, matShape, Bool.and_eq_true, List.all_eq_true, beq_iff_eq,
             List.length_map, List.mem_map] at h ⊢
  constructor
  · exact h.1
  · rintro _ ⟨row, hrow, rfl⟩
    rw [List.length_map]
    exact h.2 row hrow

private theorem rowL3_getD_eval (r : List L3) (B : Int) (j : Nat) :
    (r.map (L3.evalBase B)).getD j 0 = L3.evalBase B (r.getD j L3.zero) := by
  induction r generalizing j with
  | nil => simp [List.getD, L3.zero, L3.evalBase]
  | cons x xs ih =>
    cases j with
    | zero => simp [List.getD]
    | succ j' =>
      simp only [List.map_cons, List.getD, List.getElem?_cons_succ]
      exact ih j'

theorem matAt_eval_eq (M : MatL3) (B : Int) (i j : Nat) :
    matAt (M.map (fun row => row.map (L3.evalBase B))) i j = L3.evalBase B (matL3At M i j) := by
  induction M generalizing i with
  | nil => simp [matAt, matL3At, List.getD, L3.zero, L3.evalBase]
  | cons r rs ih =>
    cases i with
    | zero =>
      simp only [List.map_cons, matAt, matL3At, List.getD, List.getElem?_cons_zero, Option.getD_some]
      exact rowL3_getD_eval r B j
    | succ i' =>
      simp only [List.map_cons, matAt, matL3At, List.getD, List.getElem?_cons_succ]
      exact ih i'

/-- **MASTER SYMBOLIC LAURENT SOUNDNESS THEOREM:**
    If `laurentBrentCheckScaled U V W r S B = true`, then EVERY ONE of the 4,096 symbolic Brent
    equations holds identically in `Z[t, t^-1]` (all 7 Laurent coefficients `t^-3 .. t^3`). -/
theorem laurentBrentCheckScaled_sound (U V W : MatL3) (r : Nat) (S : Int) (B : Nat)
    (hr : 0 < r) (hok : laurentBrentCheckScaled U V W r S B = true) :
    ∀ (i j p q u v : Fin 4),
      laurentBrentSum U V W (i.val * 4 + j.val) (p.val * 4 + q.val) (u.val * 4 + v.val) =
        if u.val = i.val ∧ j.val = p.val ∧ v.val = q.val then L7.const S else L7.zero := by
  intro i j p q u v
  unfold laurentBrentCheckScaled at hok
  split at hok
  · rename_i hshapes
    simp only [Bool.and_eq_true] at hshapes
    rcases hshapes with ⟨⟨hUsh, hVsh⟩, hWsh⟩
    split at hok
    · rename_i hbound
      let Bi : Int := Int.ofNat B
      let BtNat : Nat := Nat.pow B 7
      let Bt : Int := Int.ofNat BtNat
      let Bbt : Int := Int.ofNat (Nat.pow BtNat 16)
      let Ueval : MatInt := U.map (fun row => row.map (L3.evalBase Bi))
      let Veval : MatInt := V.map (fun row => row.map (L3.evalBase Bi))
      let Weval : MatInt := W.map (fun row => row.map (L3.evalBase Bi))
      let vPacks := Veval.map (polyEval Bt)
      let wPacks := (transpose Weval).map (polyEval Bbt)
      let vw := List.zipWith Int.mul vPacks wPacks
      let St3 := Int.mul S (intPow Bi 3)
      have hBpos : 0 < B := by omega
      have hBtpos : 0 < BtNat := Nat.pow_pos hBpos
      have hUsh' : matShape Ueval r 16 = true := matL3Shape_eval_matShape U r 16 Bi hUsh
      have hVsh' : matShape Veval r 16 = true := matL3Shape_eval_matShape V r 16 Bi hVsh
      have hWsh' : matShape Weval 16 r = true := matL3Shape_eval_matShape W 16 r Bi hWsh
      have hUlen : U.length = r := by simp only [matL3Shape, Bool.and_eq_true, beq_iff_eq] at hUsh; exact hUsh.1
      have hUlen' : Ueval.length = r := matShape_length Ueval r 16 hUsh'
      have hVlen' : Veval.length = r := matShape_length Veval r 16 hVsh'
      have hWlen' : Weval.length = 16 := matShape_length Weval 16 r hWsh'
      let a := i.val * 4 + j.val
      let b := p.val * 4 + q.val
      let c := u.val * 4 + v.val
      have ha_lt : a < 16 := by have := i.isLt; have := j.isLt; omega
      have hb_lt : b < 16 := by have := p.isLt; have := q.isLt; omega
      have hc_lt : c < 16 := by have := u.isLt; have := v.isLt; omega
      have htUlen : (transpose Ueval).length = 16 := transpose_length Ueval r 16 hUsh' hr
      have hrow_eq := checkKronRows_getD Bt Bbt 4 4 St3 vw 0 (transpose Ueval) hok a (by rw [htUlen]; exact ha_lt)
      rw [Nat.zero_add, transpose_getD Ueval r 16 a hUsh' hr ha_lt, dotSkipZero_eq_add, Int.zero_add] at hrow_eq
      have htWlen : (transpose Weval).length = r := transpose_length Weval 16 r hWsh' (by omega)
      have hvw_len : vw.length = r := by simp [vw, vPacks, wPacks, hVlen', htWlen]
      have hcol_len : (Ueval.map (fun row => row.getD a 0)).length = r := by simp [hUlen']
      rw [dotList_eq_dotSumUpTo _ _ r hcol_len hvw_len] at hrow_eq
      have hdot_expand : ∀ t, t ≤ r →
          dotSumUpTo (Ueval.map (fun row => row.getD a 0)) vw t =
          polySum Bbt (fun cc => polySum Bt (fun bb =>
            L7.evalBase Bi (laurentBrentSumUpTo U V W a bb cc t)) 16) 16 := by
        intro t ht
        induction t with
        | zero =>
          simp only [dotSumUpTo, laurentBrentSumUpTo, L7.evalBase_zero]
          have h0 : polySum Bbt (fun _ => polySum Bt (fun _ => 0) 16) 16 = 0 := by
            rw [polySum_congr Bbt _ (fun _ => 0) 16 (fun _ _ => polySum_zero Bt 16)]
            exact polySum_zero Bbt 16
          exact h0.symm
        | succ s ih =>
          have hs_lt : s < r := by omega
          have ih' := ih (Nat.le_of_lt hs_lt)
          have hUs : (Ueval.map (fun row => row.getD a 0)).getD s 0 = matAt Ueval s a := by
            have hlt : s < Ueval.length := by omega
            simp [List.getD, hlt, matAt]
          have hVs : vPacks.getD s 0 = polySum Bt (fun bb => matAt Veval s bb) 16 := by
            have hlt : s < Veval.length := by omega
            have hvlen : (Veval.getD s []).length = 16 := matShape_getD_length Veval r 16 s hVsh' hs_lt
            have hget : vPacks.getD s 0 = polyEval Bt (Veval.getD s []) := by simp [vPacks, List.getD, hlt]
            rw [hget, polyEval_eq_polySum, hvlen]; rfl
          have hWs : wPacks.getD s 0 = polySum Bbt (fun cc => matAt Weval cc s) 16 := by
            have hlt : s < (transpose Weval).length := by omega
            have hget : wPacks.getD s 0 = polyEval Bbt ((transpose Weval).getD s []) := by simp [wPacks, List.getD, hlt]
            rw [hget, transpose_getD Weval 16 r s hWsh' (by omega) hs_lt, polyEval_eq_polySum]
            rw [List.length_map, hWlen']
            apply polySum_congr
            intro cc hcc
            have hltW : cc < Weval.length := by omega
            simp [List.getD, hltW, matAt]
          have hvws : vw.getD s 0 = vPacks.getD s 0 * wPacks.getD s 0 := by
            have hlt1 : s < vPacks.length := by simp [vPacks, hVlen', hs_lt]
            have hlt2 : s < wPacks.length := by simp [wPacks, htWlen, hs_lt]
            exact getD_zipWith_mul vPacks wPacks s hlt1 hlt2
          have hterm : matAt Ueval s a * (polySum Bt (fun bb => matAt Veval s bb) 16 *
              polySum Bbt (fun cc => matAt Weval cc s) 16) =
              polySum Bbt (fun cc => polySum Bt (fun bb =>
                L7.evalBase Bi (L3.mul3 (matL3At U s a) (matL3At V s bb) (matL3At W cc s))) 16) 16 := by
            rw [← polySum_mul_left Bbt _ _ 16, ← polySum_mul_left Bbt _ _ 16]
            apply polySum_congr; intro cc _
            rw [← polySum_mul_right Bt _ _ 16, ← polySum_mul_left Bt _ _ 16]
            apply polySum_congr; intro bb _
            rw [L7.evalBase_mul3, ← matAt_eval_eq U Bi s a, ← matAt_eval_eq V Bi s bb, ← matAt_eval_eq W Bi cc s]
            rw [Int.mul_assoc]
          simp only [dotSumUpTo]
          rw [ih', hUs, hvws, hVs, hWs, hterm, ← polySum_add Bbt _ _ 16]
          apply polySum_congr; intro cc _
          rw [← polySum_add Bt _ _ 16]
          apply polySum_congr; intro bb _
          exact (L7.evalBase_add Bi _ _).symm
      rw [hdot_expand r (Nat.le_refl r), targetRow_eq_polySum Bt Bbt 4 4 4 St3 a ha_lt (by omega) (by omega)] at hrow_eq
      let δL7 : Nat → Nat → L7 := fun bb cc =>
        if a % 4 = bb / 4 ∧ cc = (a / 4) * 4 + (bb % 4) then L7.const S else L7.zero
      let DL7 : Nat → Nat → L7 := fun bb cc =>
        (laurentBrentSumUpTo U V W a bb cc r).sub (δL7 bb cc)
      have hδeval : ∀ bb cc, L7.evalBase Bi (δL7 bb cc) =
          if a % 4 = bb / 4 ∧ cc = (a / 4) * 4 + (bb % 4) then St3 else 0 := by
        intro bb cc
        dsimp only [δL7]
        split
        · exact L7.evalBase_const Bi S
        · exact L7.evalBase_zero Bi
      have hzero_outer : polySum Bbt (fun cc => polySum Bt (fun bb => L7.evalBase Bi (DL7 bb cc)) 16) 16 = 0 := by
        have hsub : polySum Bbt (fun cc => polySum Bt (fun bb => L7.evalBase Bi (DL7 bb cc)) 16) 16 =
            polySum Bbt (fun cc => polySum Bt (fun bb => L7.evalBase Bi (laurentBrentSumUpTo U V W a bb cc r)) 16) 16 -
            polySum Bbt (fun cc => polySum Bt (fun bb => L7.evalBase Bi (δL7 bb cc)) 16) 16 := by
          rw [← polySum_sub Bbt]
          apply polySum_congr; intro cc _
          rw [← polySum_sub Bt]
          apply polySum_congr; intro bb _
          exact L7.evalBase_sub Bi _ _
        have hrhs : polySum Bbt (fun cc => polySum Bt (fun bb => L7.evalBase Bi (δL7 bb cc)) 16) 16 =
            polySum Bbt (fun cc => polySum Bt (fun bb =>
              if a % 4 = bb / 4 ∧ cc = (a / 4) * 4 + (bb % 4) then St3 else 0) 16) 16 := by
          apply polySum_congr; intro cc _
          apply polySum_congr; intro bb _
          exact hδeval bb cc
        rw [hsub, hrhs, hrow_eq, Int.sub_self]
      have hDL7_coeff_lt : ∀ bb cc, ∀ d ∈ (DL7 bb cc).toList, d.natAbs < B := by
        intro bb cc
        have h1 := laurentBrentSumUpTo_bound U V W a bb cc r
        have h2 : ∀ d ∈ (δL7 bb cc).toList, d.natAbs ≤ S.natAbs := by
          intro d hd
          dsimp only [δL7] at hd
          split at hd
          · simp only [L7.const, L7.toList, List.mem_cons, List.not_mem_nil, or_false] at hd
            rcases hd with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp
          · simp only [L7.zero, L7.toList, List.mem_cons, List.not_mem_nil, or_false] at hd
            rcases hd with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp
        cases hsum_eq : laurentBrentSumUpTo U V W a bb cc r with | mk p0 p1 p2 p3 p4 p5 p6 =>
        cases hδ_eq : δL7 bb cc with | mk q0 q1 q2 q3 q4 q5 q6 =>
        rw [hsum_eq] at h1; rw [hδ_eq] at h2
        simp only [L7.toList, List.mem_cons, List.not_mem_nil, or_false] at h1 h2
        intro d hd
        simp only [DL7, hsum_eq, hδ_eq, L7.sub, L7.toList, List.mem_cons, List.not_mem_nil, or_false] at hd
        have hsub_abs : ∀ (x y : Int), (x - y).natAbs ≤ x.natAbs + y.natAbs := by
          intro x y; rw [Int.sub_eq_add_neg]; have := Int.natAbs_add_le x (-y); rw [Int.natAbs_neg] at this; exact this
        rcases hd with rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · have := hsub_abs p0 q0; have := h1 p0 (by simp); have := h2 q0 (by simp); omega
        · have := hsub_abs p1 q1; have := h1 p1 (by simp); have := h2 q1 (by simp); omega
        · have := hsub_abs p2 q2; have := h1 p2 (by simp); have := h2 q2 (by simp); omega
        · have := hsub_abs p3 q3; have := h1 p3 (by simp); have := h2 q3 (by simp); omega
        · have := hsub_abs p4 q4; have := h1 p4 (by simp); have := h2 q4 (by simp); omega
        · have := hsub_abs p5 q5; have := h1 p5 (by simp); have := h2 q5 (by simp); omega
        · have := hsub_abs p6 q6; have := h1 p6 (by simp); have := h2 q6 (by simp); omega
      have hDL7_eval_lt : ∀ bb cc, (L7.evalBase Bi (DL7 bb cc)).natAbs < BtNat := by
        intro bb cc
        have hlt := polyEval_natAbs_lt B hBpos (DL7 bb cc).toList (hDL7_coeff_lt bb cc)
        have hlen : (DL7 bb cc).toList.length = 7 := rfl
        rw [hlen] at hlt
        exact hlt
      have houter_eval : polyEval (Int.ofNat (Nat.pow BtNat 16))
          (listOfFun (fun cc => polyEval Bt (listOfFun (fun bb => L7.evalBase Bi (DL7 bb cc)) 16)) 16) = 0 := by
        rw [polyEval_listOfFun]
        have heq : polySum Bbt (fun cc => polyEval Bt (listOfFun (fun bb => L7.evalBase Bi (DL7 bb cc)) 16)) 16 =
                   polySum Bbt (fun cc => polySum Bt (fun bb => L7.evalBase Bi (DL7 bb cc)) 16) 16 := by
          apply polySum_congr; intro cc _; exact polyEval_listOfFun Bt _ 16
        exact heq.trans hzero_outer
      have houter_bound : ∀ x ∈ listOfFun (fun cc => polyEval Bt (listOfFun (fun bb => L7.evalBase Bi (DL7 bb cc)) 16)) 16,
          x.natAbs < Nat.pow BtNat 16 := by
        intro x hx
        rcases (mem_listOfFun _ _ _).mp hx with ⟨cc, _, rfl⟩
        have hlt := polyEval_natAbs_lt BtNat hBtpos (listOfFun (fun bb => L7.evalBase Bi (DL7 bb cc)) 16) (by
          intro y hy; rcases (mem_listOfFun _ _ _).mp hy with ⟨bb, _, rfl⟩; exact hDL7_eval_lt bb cc)
        rw [listOfFun_length] at hlt; exact hlt
      have hall_c := polyEval_eq_zero_of_bound (Nat.pow BtNat 16) _ houter_bound houter_eval
      have hc_zero : polyEval Bt (listOfFun (fun bb => L7.evalBase Bi (DL7 bb c)) 16) = 0 :=
        hall_c _ ((mem_listOfFun _ _ _).mpr ⟨c, hc_lt, rfl⟩)
      have hmid_bound : ∀ y ∈ listOfFun (fun bb => L7.evalBase Bi (DL7 bb c)) 16, y.natAbs < BtNat := by
        intro y hy; rcases (mem_listOfFun _ _ _).mp hy with ⟨bb, _, rfl⟩; exact hDL7_eval_lt bb c
      have hall_b := polyEval_eq_zero_of_bound BtNat _ hmid_bound hc_zero
      have hbc_zero : L7.evalBase Bi (DL7 b c) = 0 :=
        hall_b _ ((mem_listOfFun _ _ _).mpr ⟨b, hb_lt, rfl⟩)
      have hall_d := polyEval_eq_zero_of_bound B (DL7 b c).toList (hDL7_coeff_lt b c) hbc_zero
      have hDL7_zero : DL7 b c = L7.zero := L7.eq_zero_of_toList (DL7 b c) hall_d
      have hres : laurentBrentSum U V W a b c = δL7 b c := by
        unfold laurentBrentSum; rw [hUlen]
        exact L7.eq_of_sub_eq_zero _ _ hDL7_zero
      rw [hres]
      have ha_div : a / 4 = i.val := by have := j.isLt; omega
      have ha_mod : a % 4 = j.val := by have := j.isLt; omega
      have hb_div : b / 4 = p.val := by have := q.isLt; omega
      have hb_mod : b % 4 = q.val := by have := q.isLt; omega
      dsimp only [δL7]
      rw [ha_div, ha_mod, hb_div, hb_mod]
      have hiff : (j.val = p.val ∧ c = i.val * 4 + q.val) ↔ (u.val = i.val ∧ j.val = p.val ∧ v.val = q.val) := by
        have := i.isLt; have := j.isLt; have := p.isLt; have := q.isLt; have := u.isLt; have := v.isLt
        omega
      by_cases hcond : u.val = i.val ∧ j.val = p.val ∧ v.val = q.val
      · simp [hiff.mpr hcond, hcond]
      · simp [show ¬(j.val = p.val ∧ c = i.val * 4 + q.val) from fun h => hcond (hiff.mp h), hcond]
    · cases hok
  · cases hok

/-! Symbolic 4x4 Laurent matrix multiplication & trace for the 64 K_{8,8} invariants -/

def mm4L3L3Entry (A B : List L3) (i j : Nat) : L5 :=
  (((L3.mulL3 (A.getD (i * 4 + 0) L3.zero) (B.getD (0 * 4 + j) L3.zero)).add
    (L3.mulL3 (A.getD (i * 4 + 1) L3.zero) (B.getD (1 * 4 + j) L3.zero))).add
    (L3.mulL3 (A.getD (i * 4 + 2) L3.zero) (B.getD (2 * 4 + j) L3.zero))).add
    (L3.mulL3 (A.getD (i * 4 + 3) L3.zero) (B.getD (3 * 4 + j) L3.zero))

def tr4L3L3L3 (U V W : List L3) : L7 :=
  let row := fun i =>
    (((L5.mulL3 (mm4L3L3Entry U V i 0) (W.getD (0 * 4 + i) L3.zero)).add
      (L5.mulL3 (mm4L3L3Entry U V i 1) (W.getD (1 * 4 + i) L3.zero))).add
      (L5.mulL3 (mm4L3L3Entry U V i 2) (W.getD (2 * 4 + i) L3.zero))).add
      (L5.mulL3 (mm4L3L3Entry U V i 3) (W.getD (3 * 4 + i) L3.zero))
  (((row 0).add (row 1)).add (row 2)).add (row 3)

def lwhInvariantL13 (Ulayers Vlayers Wlayers : List (List L3)) (i j : Nat) : L13 :=
  let ui := Ulayers.getD i []
  let uj := Ulayers.getD j []
  let vi := Vlayers.getD i []
  let vj := Vlayers.getD j []
  let wi := Wlayers.getD i []
  let wj := Wlayers.getD j []
  (tr4L3L3L3 ui vj wj).mulL7 (tr4L3L3L3 uj vi wi)

/-! ## Section 4: Exact SLP Gate ADT & 3x3 Binary Circuit ADT -/

inductive SlpGate where
  | add     (a b : Nat)  -- +a + b  (1 add_sub)
  | sub     (a b : Nat)  -- +a - b  (1 add_sub)
  | negAdd  (a b : Nat)  -- -a - b  (1 add_sub + 1 unary_neg)
  | mul2    (a : Nat)    -- 2 * a   (1 scale)
  | div2    (a : Nat)    -- a / 2   (1 scale; exact divisibility checked!)
  | copy    (a : Nat)    -- +a      (0 ops)
  | negCopy (a : Nat)    -- -a      (1 unary_neg)
  deriving BEq, DecidableEq, Repr

structure SlpProg where
  nIn     : Nat
  gates   : List SlpGate
  outputs : List (Int × Nat)
  deriving BEq, DecidableEq, Repr

def vecAdd : List Int → List Int → List Int
  | x :: xs, y :: ys => Int.add x y :: vecAdd xs ys
  | _, _ => []

def vecSub : List Int → List Int → List Int
  | x :: xs, y :: ys => Int.sub x y :: vecSub xs ys
  | _, _ => []

def vecNegAdd : List Int → List Int → List Int
  | x :: xs, y :: ys => Int.sub (Int.neg x) y :: vecNegAdd xs ys
  | _, _ => []

def vecMul2 : List Int → List Int
  | [] => []
  | x :: xs => Int.mul 2 x :: vecMul2 xs

def vecDiv2Exact : List Int → Option (List Int)
  | [] => some []
  | x :: xs =>
    if Int.emod x 2 == 0 then
      match vecDiv2Exact xs with
      | some rest => some (Int.ediv x 2 :: rest)
      | none => none
    else none

def vecScale : Int → List Int → List Int
  | _, [] => []
  | s, x :: xs => Int.mul s x :: vecScale s xs

def revLookup (slots : List (List Int)) (sz idx : Nat) : Option (List Int) :=
  if idx < sz then slots[sz - 1 - idx]? else none

def evalSlpStep (slots : List (List Int)) (sz : Nat) (g : SlpGate) : Option (List (List Int)) :=
  match g with
  | .add a b =>
    match revLookup slots sz a, revLookup slots sz b with
    | some va, some vb => some (vecAdd va vb :: slots)
    | _, _ => none
  | .sub a b =>
    match revLookup slots sz a, revLookup slots sz b with
    | some va, some vb => some (vecSub va vb :: slots)
    | _, _ => none
  | .negAdd a b =>
    match revLookup slots sz a, revLookup slots sz b with
    | some va, some vb => some (vecNegAdd va vb :: slots)
    | _, _ => none
  | .mul2 a =>
    match revLookup slots sz a with
    | some va => some (vecMul2 va :: slots)
    | none => none
  | .div2 a =>
    match revLookup slots sz a with
    | some va =>
      match vecDiv2Exact va with
      | some v => some (v :: slots)
      | none => none
    | none => none
  | .copy a =>
    match revLookup slots sz a with
    | some va => some (va :: slots)
    | none => none
  | .negCopy a =>
    match revLookup slots sz a with
    | some va => some (vecScale (-1) va :: slots)
    | none => none

def evalSlpGates (slots : List (List Int)) (sz : Nat) : List SlpGate → Option (List (List Int) × Nat)
  | [] => some (slots, sz)
  | g :: gs =>
    match evalSlpStep slots sz g with
    | some slots' => evalSlpGates slots' (sz + 1) gs
    | none => none

def evalSlpGather (slots : List (List Int)) (sz : Nat) (acc : MatInt) : List (Int × Nat) → Option MatInt
  | [] => some acc.reverse
  | (sgn, idx) :: rest =>
    match revLookup slots sz idx with
    | some v =>
      let row := if sgn == 1 then v else vecScale sgn v
      evalSlpGather slots sz (row :: acc) rest
    | none => none

def evalSlpScaled (scale : Int) (p : SlpProg) : Option MatInt :=
  let init : List (List Int) := (matScaleInt scale (matEyeInt p.nIn)).reverse
  match evalSlpGates init p.nIn p.gates with
  | none => none
  | some (slots, sz) => evalSlpGather slots sz [] p.outputs

def gateAddSubCount : SlpGate → Nat
  | .add _ _ | .sub _ _ | .negAdd _ _ => 1
  | _ => 0

def gateScaleCount : SlpGate → Nat
  | .mul2 _ | .div2 _ => 1
  | _ => 0

def gateUnegCount : SlpGate → Nat
  | .negAdd _ _ | .negCopy _ => 1
  | _ => 0

def slpAddSubCount (p : SlpProg) : Nat :=
  p.gates.foldl (fun acc g => acc + gateAddSubCount g) 0

def slpScaleCount (p : SlpProg) : Nat :=
  p.gates.foldl (fun acc g => acc + gateScaleCount g) 0

def slpUnegCount (p : SlpProg) : Nat :=
  let gUneg := p.gates.foldl (fun acc g => acc + gateUnegCount g) 0
  let oUneg := p.outputs.foldl (fun acc o => acc + (if o.1 == -1 then 1 else 0)) 0
  gUneg + oUneg

def slpTotalOps (p : SlpProg) : Nat :=
  slpAddSubCount p + slpScaleCount p + slpUnegCount p

def slpZeroUneg (p : SlpProg) : Bool := slpUnegCount p == 0
def slpZeroScale (p : SlpProg) : Bool := slpScaleCount p == 0

/-- Exact binary `±u ± v` circuit ADT for `3x3:23` certificates (Theorem 5). -/
structure Gate3 where
  left      : Nat
  leftSign  : Int
  right     : Nat
  rightSign : Int
  deriving BEq, DecidableEq, Repr

structure Circuit3 where
  nIn     : Nat
  gates   : List Gate3
  outputs : List (Int × Nat)
  deriving BEq, DecidableEq, Repr

def vecLinComb (ls : Int) (u : List Int) (rs : Int) (v : List Int) : List Int :=
  List.zipWith (fun x y => Int.add (Int.mul ls x) (Int.mul rs y)) u v

def evalCircuit3Run (slots : List (List Int)) (sz : Nat) : List Gate3 → Option (List (List Int) × Nat)
  | [] => some (slots, sz)
  | g :: gs =>
    match revLookup slots sz g.left, revLookup slots sz g.right with
    | some vu, some vv =>
      evalCircuit3Run (vecLinComb g.leftSign vu g.rightSign vv :: slots) (sz + 1) gs
    | _, _ => none

def evalCircuit3 (c : Circuit3) : Option MatInt :=
  let init : List (List Int) := (matEyeInt c.nIn).reverse
  match evalCircuit3Run init c.nIn c.gates with
  | none => none
  | some (slots, sz) => evalSlpGather slots sz [] c.outputs

def circuit3GateCount (c : Circuit3) : Nat := c.gates.length

/-! ## Section 5: Abstract Commutative Rings, 4x4 Symbolic de Groote Invariance, Q & 2-Adic Obstruction -/

/-- Minimal standalone commutative ring typeclass (ZERO Mathlib). -/
class CRing (R : Type) where
  zero : R
  one  : R
  add  : R → R → R
  neg  : R → R
  mul  : R → R → R
  add_comm  : ∀ a b : R, add a b = add b a
  add_assoc : ∀ a b c : R, add (add a b) c = add a (add b c)
  zero_add  : ∀ a : R, add zero a = a
  add_neg   : ∀ a : R, add a (neg a) = zero
  mul_comm  : ∀ a b : R, mul a b = mul b a
  mul_assoc : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  one_mul   : ∀ a : R, mul one a = a
  mul_add   : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)

section CRingTheory
variable {R : Type} [CRing R]

local infixl:65 " +ᵣ " => CRing.add
local infixl:70 " *ᵣ " => CRing.mul

theorem cr_add_zero (a : R) : a +ᵣ CRing.zero = a := by
  rw [CRing.add_comm, CRing.zero_add]

theorem cr_mul_one (a : R) : a *ᵣ CRing.one = a := by
  rw [CRing.mul_comm, CRing.one_mul]

theorem cr_add_mul (a b c : R) : (a +ᵣ b) *ᵣ c = a *ᵣ c +ᵣ b *ᵣ c := by
  rw [CRing.mul_comm, CRing.mul_add, CRing.mul_comm c a, CRing.mul_comm c b]

theorem cr_mul_zero (a : R) : a *ᵣ CRing.zero = CRing.zero := by
  have h1 : a *ᵣ CRing.zero +ᵣ a *ᵣ CRing.zero = a *ᵣ CRing.zero := by
    rw [← CRing.mul_add, CRing.zero_add]
  have h2 := congrArg (fun x => x +ᵣ CRing.neg (a *ᵣ CRing.zero)) h1
  simp only [CRing.add_assoc, CRing.add_neg, cr_add_zero] at h2
  exact h2

theorem cr_zero_mul (a : R) : CRing.zero *ᵣ a = CRing.zero := by
  rw [CRing.mul_comm, cr_mul_zero]

/-- 4x4 matrices over any commutative ring `R`. -/
abbrev Mat4 (R : Type) := Fin 4 → Fin 4 → R

def id4 : Mat4 R := fun i j => if i = j then CRing.one else CRing.zero

def mm4 (A B : Mat4 R) : Mat4 R :=
  fun i j =>
    ((A i 0 *ᵣ B 0 j +ᵣ A i 1 *ᵣ B 1 j) +ᵣ A i 2 *ᵣ B 2 j) +ᵣ A i 3 *ᵣ B 3 j

def tr4 (A : Mat4 R) : R :=
  ((A 0 0 +ᵣ A 1 1) +ᵣ A 2 2) +ᵣ A 3 3

def smul4 (c : R) (A : Mat4 R) : Mat4 R :=
  fun i j => c *ᵣ A i j

private theorem cr_swap2 (a b c d : R) : (a +ᵣ b) +ᵣ (c +ᵣ d) = (a +ᵣ c) +ᵣ (b +ᵣ d) := by
  rw [CRing.add_assoc, ← CRing.add_assoc b c d, CRing.add_comm b c,
      CRing.add_assoc c b d, ← CRing.add_assoc]

private theorem cr_sum4_add (a0 a1 a2 a3 b0 b1 b2 b3 : R) :
    (((a0 +ᵣ a1) +ᵣ a2) +ᵣ a3) +ᵣ (((b0 +ᵣ b1) +ᵣ b2) +ᵣ b3) =
    (((a0 +ᵣ b0) +ᵣ (a1 +ᵣ b1)) +ᵣ (a2 +ᵣ b2)) +ᵣ (a3 +ᵣ b3) := by
  rw [cr_swap2 ((a0 +ᵣ a1) +ᵣ a2) a3 ((b0 +ᵣ b1) +ᵣ b2) b3,
      cr_swap2 (a0 +ᵣ a1) a2 (b0 +ᵣ b1) b2,
      cr_swap2 a0 a1 b0 b1]

private theorem sum4_swap_left (f : Fin 4 → Fin 4 → R) :
    (((((f 0 0 +ᵣ f 0 1) +ᵣ f 0 2) +ᵣ f 0 3) +ᵣ
      (((f 1 0 +ᵣ f 1 1) +ᵣ f 1 2) +ᵣ f 1 3)) +ᵣ
      (((f 2 0 +ᵣ f 2 1) +ᵣ f 2 2) +ᵣ f 2 3)) +ᵣ
      (((f 3 0 +ᵣ f 3 1) +ᵣ f 3 2) +ᵣ f 3 3) =
    (((((f 0 0 +ᵣ f 1 0) +ᵣ f 2 0) +ᵣ f 3 0) +ᵣ
      (((f 0 1 +ᵣ f 1 1) +ᵣ f 2 1) +ᵣ f 3 1)) +ᵣ
      (((f 0 2 +ᵣ f 1 2) +ᵣ f 2 2) +ᵣ f 3 2)) +ᵣ
      (((f 0 3 +ᵣ f 1 3) +ᵣ f 2 3) +ᵣ f 3 3) := by
  rw [cr_sum4_add (f 0 0) (f 0 1) (f 0 2) (f 0 3) (f 1 0) (f 1 1) (f 1 2) (f 1 3)]
  rw [cr_sum4_add (f 0 0 +ᵣ f 1 0) (f 0 1 +ᵣ f 1 1) (f 0 2 +ᵣ f 1 2) (f 0 3 +ᵣ f 1 3)
                  (f 2 0) (f 2 1) (f 2 2) (f 2 3)]
  rw [cr_sum4_add ((f 0 0 +ᵣ f 1 0) +ᵣ f 2 0) ((f 0 1 +ᵣ f 1 1) +ᵣ f 2 1)
                  ((f 0 2 +ᵣ f 1 2) +ᵣ f 2 2) ((f 0 3 +ᵣ f 1 3) +ᵣ f 2 3)
                  (f 3 0) (f 3 1) (f 3 2) (f 3 3)]

theorem mm4_assoc (A B C : Mat4 R) : mm4 (mm4 A B) C = mm4 A (mm4 B C) := by
  funext i j
  unfold mm4
  simp only [cr_add_mul, CRing.mul_add, CRing.mul_assoc]
  exact (sum4_swap_left (fun k l => A i k *ᵣ (B k l *ᵣ C l j))).symm

theorem mm4_id_left (A : Mat4 R) : mm4 id4 A = A := by
  funext i j
  rcases i with ⟨i, hi⟩
  match i, hi with
  | 0, _ => simp [mm4, id4, CRing.one_mul, cr_zero_mul, cr_add_zero]
  | 1, _ => simp [mm4, id4, CRing.one_mul, cr_zero_mul, CRing.zero_add, cr_add_zero]
  | 2, _ => simp [mm4, id4, CRing.one_mul, cr_zero_mul, CRing.zero_add, cr_add_zero]
  | 3, _ => simp [mm4, id4, CRing.one_mul, cr_zero_mul, CRing.zero_add, cr_add_zero]

theorem mm4_id_right (A : Mat4 R) : mm4 A id4 = A := by
  funext i j
  rcases j with ⟨j, hj⟩
  match j, hj with
  | 0, _ => simp [mm4, id4, cr_mul_one, cr_mul_zero, cr_add_zero]
  | 1, _ => simp [mm4, id4, cr_mul_one, cr_mul_zero, CRing.zero_add, cr_add_zero]
  | 2, _ => simp [mm4, id4, cr_mul_one, cr_mul_zero, CRing.zero_add, cr_add_zero]
  | 3, _ => simp [mm4, id4, cr_mul_one, cr_mul_zero, CRing.zero_add, cr_add_zero]

theorem mm4_smul_left (c : R) (A B : Mat4 R) : mm4 (smul4 c A) B = smul4 c (mm4 A B) := by
  funext i j
  simp only [mm4, smul4, CRing.mul_add, CRing.mul_assoc]

theorem mm4_smul_right (c : R) (A B : Mat4 R) : mm4 A (smul4 c B) = smul4 c (mm4 A B) := by
  funext i j
  simp only [mm4, smul4, CRing.mul_add]
  have h : ∀ x y : R, x *ᵣ (c *ᵣ y) = c *ᵣ (x *ᵣ y) := by
    intro x y; rw [← CRing.mul_assoc, CRing.mul_comm x c, CRing.mul_assoc]
  simp only [h]

theorem tr4_smul (c : R) (A : Mat4 R) : tr4 (smul4 c A) = c *ᵣ tr4 A := by
  simp only [tr4, smul4, CRing.mul_add]

theorem tr4_mul_comm (A B : Mat4 R) : tr4 (mm4 A B) = tr4 (mm4 B A) := by
  unfold tr4 mm4
  rw [sum4_swap_left (fun i k => A i k *ᵣ B k i)]
  have hcomm : ∀ (i k : Fin 4), A i k *ᵣ B k i = B k i *ᵣ A i k := fun i k => CRing.mul_comm _ _
  simp only [hcomm]

/-- **SYMBOLIC DE GROOTE TRACE-PRODUCT INVARIANCE THEOREM (over ANY Commutative Ring `R`):**
    Under arbitrary invertible conjugation `(U', V', W') = (α A U B^-1, β B V C^-1, γ C W A^-1)`
    with `α_1 β_1 γ_1 = 1` and `α_2 β_2 γ_2 = 1`, the pairwise trace product
    `Tr(U_1 V_2 W_2) * Tr(U_2 V_1 W_1)` is strictly invariant! -/
theorem trace_prod_deGroote_invariant
    (A Ainv B Binv C Cinv : Mat4 R)
    (_hAA : mm4 A Ainv = id4) (hAA' : mm4 Ainv A = id4)
    (_hBB : mm4 B Binv = id4) (hBB' : mm4 Binv B = id4)
    (_hCC : mm4 C Cinv = id4) (hCC' : mm4 Cinv C = id4)
    (U1 V1 W1 U2 V2 W2 : Mat4 R)
    (α1 β1 γ1 α2 β2 γ2 : R)
    (h1 : (α1 *ᵣ β1) *ᵣ γ1 = CRing.one) (h2 : (α2 *ᵣ β2) *ᵣ γ2 = CRing.one) :
    let U1' := smul4 α1 (mm4 (mm4 A U1) Binv)
    let V1' := smul4 β1 (mm4 (mm4 B V1) Cinv)
    let W1' := smul4 γ1 (mm4 (mm4 C W1) Ainv)
    let U2' := smul4 α2 (mm4 (mm4 A U2) Binv)
    let V2' := smul4 β2 (mm4 (mm4 B V2) Cinv)
    let W2' := smul4 γ2 (mm4 (mm4 C W2) Ainv)
    tr4 (mm4 (mm4 U1' V2') W2') *ᵣ tr4 (mm4 (mm4 U2' V1') W1') =
      tr4 (mm4 (mm4 U1 V2) W2) *ᵣ tr4 (mm4 (mm4 U2 V1) W1) := by
  have htr : ∀ (U V W : Mat4 R) (α β γ : R),
      tr4 (mm4 (mm4 (smul4 α (mm4 (mm4 A U) Binv)) (smul4 β (mm4 (mm4 B V) Cinv)))
               (smul4 γ (mm4 (mm4 C W) Ainv))) =
      ((α *ᵣ β) *ᵣ γ) *ᵣ tr4 (mm4 (mm4 U V) W) := by
    intro U V W α β γ
    simp only [mm4_smul_left, mm4_smul_right, tr4_smul]
    have hmat : tr4 (mm4 (mm4 (mm4 (mm4 A U) Binv) (mm4 (mm4 B V) Cinv)) (mm4 (mm4 C W) Ainv)) =
                tr4 (mm4 (mm4 U V) W) := by
      calc tr4 (mm4 (mm4 (mm4 (mm4 A U) Binv) (mm4 (mm4 B V) Cinv)) (mm4 (mm4 C W) Ainv))
          = tr4 (mm4 (mm4 (mm4 A U) (mm4 (mm4 Binv B) (mm4 V Cinv))) (mm4 (mm4 C W) Ainv)) := by
            simp only [mm4_assoc]
        _ = tr4 (mm4 (mm4 (mm4 A U) (mm4 V Cinv)) (mm4 (mm4 C W) Ainv)) := by
            rw [hBB', mm4_id_left]
        _ = tr4 (mm4 (mm4 (mm4 A U) V) (mm4 (mm4 Cinv C) (mm4 W Ainv))) := by
            simp only [mm4_assoc]
        _ = tr4 (mm4 (mm4 (mm4 A U) V) (mm4 W Ainv)) := by
            rw [hCC', mm4_id_left]
        _ = tr4 (mm4 (mm4 (mm4 (mm4 A U) V) W) Ainv) := by
            simp only [mm4_assoc]
        _ = tr4 (mm4 Ainv (mm4 (mm4 (mm4 A U) V) W)) := tr4_mul_comm _ _
        _ = tr4 (mm4 (mm4 Ainv A) (mm4 (mm4 U V) W)) := by
            simp only [mm4_assoc]
        _ = tr4 (mm4 (mm4 U V) W) := by
            rw [hAA', mm4_id_left]
    rw [hmat, ← CRing.mul_assoc, ← CRing.mul_assoc]
    congr 1
    rw [CRing.mul_comm γ β, CRing.mul_assoc, CRing.mul_comm γ α, ← CRing.mul_assoc, CRing.mul_comm β α]
  dsimp only
  rw [htr U1 V2 W2 α1 β2 γ2, htr U2 V1 W1 α2 β1 γ1]
  let T1 := tr4 (mm4 (mm4 U1 V2) W2)
  let T2 := tr4 (mm4 (mm4 U2 V1) W1)
  have hmul2 : ∀ a b c d : R, (a *ᵣ b) *ᵣ (c *ᵣ d) = (a *ᵣ c) *ᵣ (b *ᵣ d) := by
    intro a b c d
    rw [CRing.mul_assoc, ← CRing.mul_assoc b c d, CRing.mul_comm b c,
        CRing.mul_assoc c b d, ← CRing.mul_assoc]
  have hsc : (((α1 *ᵣ β2) *ᵣ γ2) *ᵣ T1) *ᵣ (((α2 *ᵣ β1) *ᵣ γ1) *ᵣ T2) =
             (((α1 *ᵣ β1) *ᵣ γ1) *ᵣ ((α2 *ᵣ β2) *ᵣ γ2)) *ᵣ (T1 *ᵣ T2) := by
    have hperm : ((α1 *ᵣ β2) *ᵣ γ2) *ᵣ ((α2 *ᵣ β1) *ᵣ γ1) =
                 ((α1 *ᵣ β1) *ᵣ γ1) *ᵣ ((α2 *ᵣ β2) *ᵣ γ2) := by
      calc ((α1 *ᵣ β2) *ᵣ γ2) *ᵣ ((α2 *ᵣ β1) *ᵣ γ1)
          = (α1 *ᵣ (β2 *ᵣ γ2)) *ᵣ (α2 *ᵣ (β1 *ᵣ γ1)) := by simp only [CRing.mul_assoc]
        _ = (α1 *ᵣ α2) *ᵣ ((β2 *ᵣ γ2) *ᵣ (β1 *ᵣ γ1)) := hmul2 _ _ _ _
        _ = (α1 *ᵣ α2) *ᵣ ((β1 *ᵣ γ1) *ᵣ (β2 *ᵣ γ2)) := by rw [CRing.mul_comm (β2 *ᵣ γ2) (β1 *ᵣ γ1)]
        _ = (α1 *ᵣ (β1 *ᵣ γ1)) *ᵣ (α2 *ᵣ (β2 *ᵣ γ2)) := (hmul2 _ _ _ _).symm
        _ = ((α1 *ᵣ β1) *ᵣ γ1) *ᵣ ((α2 *ᵣ β2) *ᵣ γ2) := by simp only [CRing.mul_assoc]
    rw [hmul2, hperm]
  rw [hsc, h1, h2, CRing.one_mul, CRing.one_mul]

end CRingTheory

/-! ### Exact Standalone Rational Field `Q` and 2-Adic Integrality (`isZ2`) -/

structure QRaw where
  num     : Int
  den     : Nat
  den_pos : 0 < den

def QRaw.equiv (a b : QRaw) : Prop :=
  a.num * Int.ofNat b.den = b.num * Int.ofNat a.den

theorem QRaw.equiv_refl (a : QRaw) : QRaw.equiv a a := rfl
theorem QRaw.equiv_symm {a b : QRaw} (h : QRaw.equiv a b) : QRaw.equiv b a := h.symm

theorem QRaw.equiv_trans {a b c : QRaw} (hab : QRaw.equiv a b) (hbc : QRaw.equiv b c) :
    QRaw.equiv a c := by
  unfold QRaw.equiv at *
  have hbpos : Int.ofNat b.den ≠ 0 := by
    intro h
    have h0 : b.den = 0 := Int.ofNat.inj h
    have := b.den_pos; omega
  have h1 : (a.num * Int.ofNat c.den) * Int.ofNat b.den =
            (c.num * Int.ofNat a.den) * Int.ofNat b.den := by
    calc (a.num * Int.ofNat c.den) * Int.ofNat b.den
        = (a.num * Int.ofNat b.den) * Int.ofNat c.den := by grind
      _ = (b.num * Int.ofNat a.den) * Int.ofNat c.den := by rw [hab]
      _ = (b.num * Int.ofNat c.den) * Int.ofNat a.den := by grind
      _ = (c.num * Int.ofNat b.den) * Int.ofNat a.den := by rw [hbc]
      _ = (c.num * Int.ofNat a.den) * Int.ofNat b.den := by grind
  exact Int.eq_of_mul_eq_mul_right hbpos h1

instance QRaw.setoid : Setoid QRaw where
  r := QRaw.equiv
  iseqv := ⟨QRaw.equiv_refl, QRaw.equiv_symm, QRaw.equiv_trans⟩

/-- Exact rational numbers constructed directly via quotient (ZERO Mathlib). -/
abbrev Q := Quotient QRaw.setoid

def Q.mkRat (num : Int) (den : Nat) (h : 0 < den) : Q :=
  Quotient.mk QRaw.setoid ⟨num, den, h⟩

def Q.ofInt (z : Int) : Q := Q.mkRat z 1 (by omega)
def Q.zero : Q := Q.ofInt 0
def Q.one  : Q := Q.ofInt 1
def Q.quarter : Q := Q.mkRat 1 4 (by omega)

def Q.add : Q → Q → Q :=
  Quotient.lift₂
    (fun a b => Q.mkRat (a.num * Int.ofNat b.den + b.num * Int.ofNat a.den) (a.den * b.den)
      (Nat.mul_pos a.den_pos b.den_pos))
    (by
      intro a1 b1 a2 b2 ha hb
      apply Quotient.sound
      change (a1.num * Int.ofNat b1.den + b1.num * Int.ofNat a1.den) * Int.ofNat (a2.den * b2.den) =
             (a2.num * Int.ofNat b2.den + b2.num * Int.ofNat a2.den) * Int.ofNat (a1.den * b1.den)
      change a1.num * Int.ofNat a2.den = a2.num * Int.ofNat a1.den at ha
      change b1.num * Int.ofNat b2.den = b2.num * Int.ofNat b1.den at hb
      simp only [ofNat_mul_eq]
      grind)

def Q.neg : Q → Q :=
  Quotient.lift
    (fun a => Q.mkRat (-a.num) a.den a.den_pos)
    (by
      intro a b h
      apply Quotient.sound
      change (-a.num) * Int.ofNat b.den = (-b.num) * Int.ofNat a.den
      change a.num * Int.ofNat b.den = b.num * Int.ofNat a.den at h
      grind)

def Q.mul : Q → Q → Q :=
  Quotient.lift₂
    (fun a b => Q.mkRat (a.num * b.num) (a.den * b.den) (Nat.mul_pos a.den_pos b.den_pos))
    (by
      intro a1 b1 a2 b2 ha hb
      apply Quotient.sound
      change (a1.num * b1.num) * Int.ofNat (a2.den * b2.den) =
             (a2.num * b2.num) * Int.ofNat (a1.den * b1.den)
      change a1.num * Int.ofNat a2.den = a2.num * Int.ofNat a1.den at ha
      change b1.num * Int.ofNat b2.den = b2.num * Int.ofNat b1.den at hb
      simp only [ofNat_mul_eq]
      grind)

instance : CRing Q where
  zero := Q.zero
  one  := Q.one
  add  := Q.add
  neg  := Q.neg
  mul  := Q.mul
  add_comm a b := by
    refine Quotient.inductionOn₂ a b (fun x y => Quotient.sound ?_)
    change (x.num * Int.ofNat y.den + y.num * Int.ofNat x.den) * Int.ofNat (y.den * x.den) =
           (y.num * Int.ofNat x.den + x.num * Int.ofNat y.den) * Int.ofNat (x.den * y.den)
    simp only [ofNat_mul_eq]; grind
  add_assoc a b c := by
    refine Quotient.inductionOn₃ a b c (fun x y z => Quotient.sound ?_)
    change ((x.num * Int.ofNat y.den + y.num * Int.ofNat x.den) * Int.ofNat z.den +
            z.num * Int.ofNat (x.den * y.den)) * Int.ofNat (x.den * (y.den * z.den)) =
           (x.num * Int.ofNat (y.den * z.den) +
            (y.num * Int.ofNat z.den + z.num * Int.ofNat y.den) * Int.ofNat x.den) *
           Int.ofNat (x.den * y.den * z.den)
    simp only [ofNat_mul_eq]; grind
  zero_add a := by
    refine Quotient.inductionOn a (fun x => Quotient.sound ?_)
    change (0 * Int.ofNat x.den + x.num * Int.ofNat 1) * Int.ofNat x.den =
           x.num * Int.ofNat (1 * x.den)
    simp only [ofNat_mul_eq]; grind
  add_neg a := by
    refine Quotient.inductionOn a (fun x => Quotient.sound ?_)
    change (x.num * Int.ofNat x.den + (-x.num) * Int.ofNat x.den) * Int.ofNat 1 =
           0 * Int.ofNat (x.den * x.den)
    grind
  mul_comm a b := by
    refine Quotient.inductionOn₂ a b (fun x y => Quotient.sound ?_)
    change (x.num * y.num) * Int.ofNat (y.den * x.den) =
           (y.num * x.num) * Int.ofNat (x.den * y.den)
    simp only [ofNat_mul_eq]; grind
  mul_assoc a b c := by
    refine Quotient.inductionOn₃ a b c (fun x y z => Quotient.sound ?_)
    change (x.num * y.num * z.num) * Int.ofNat (x.den * (y.den * z.den)) =
           (x.num * (y.num * z.num)) * Int.ofNat (x.den * y.den * z.den)
    simp only [ofNat_mul_eq]; grind
  one_mul a := by
    refine Quotient.inductionOn a (fun x => Quotient.sound ?_)
    change (1 * x.num) * Int.ofNat x.den = x.num * Int.ofNat (1 * x.den)
    simp only [ofNat_mul_eq]; grind
  mul_add a b c := by
    refine Quotient.inductionOn₃ a b c (fun x y z => Quotient.sound ?_)
    change (x.num * (y.num * Int.ofNat z.den + z.num * Int.ofNat y.den)) *
           Int.ofNat (x.den * y.den * (x.den * z.den)) =
           (x.num * y.num * Int.ofNat (x.den * z.den) +
            x.num * z.num * Int.ofNat (x.den * y.den)) *
           Int.ofNat (x.den * (y.den * z.den))
    simp only [ofNat_mul_eq]; grind

/-- **2-adic localization `Z_(2)`**: rational numbers representable with odd positive denominator. -/
def isZ2 (q : Q) : Prop :=
  ∃ (a : Int) (b : Nat) (hb : 0 < b), b % 2 = 1 ∧ q = Q.mkRat a b hb

theorem isZ2_zero : isZ2 (CRing.zero : Q) :=
  ⟨0, 1, by omega, by omega, rfl⟩

theorem isZ2_one : isZ2 (CRing.one : Q) :=
  ⟨1, 1, by omega, by omega, rfl⟩

theorem isZ2_ofInt (z : Int) : isZ2 (Q.ofInt z) :=
  ⟨z, 1, by omega, by omega, rfl⟩

theorem isZ2_neg {x : Q} (hx : isZ2 x) : isZ2 (CRing.neg x) := by
  rcases hx with ⟨a, b, hb, hodd, rfl⟩
  exact ⟨-a, b, hb, hodd, rfl⟩

theorem isZ2_add {x y : Q} (hx : isZ2 x) (hy : isZ2 y) : isZ2 (CRing.add x y) := by
  rcases hx with ⟨a1, b1, hb1, hodd1, rfl⟩
  rcases hy with ⟨a2, b2, hb2, hodd2, rfl⟩
  refine ⟨a1 * Int.ofNat b2 + a2 * Int.ofNat b1, b1 * b2, Nat.mul_pos hb1 hb2, ?_, rfl⟩
  rw [Nat.mul_mod, hodd1, hodd2]

theorem isZ2_mul {x y : Q} (hx : isZ2 x) (hy : isZ2 y) : isZ2 (CRing.mul x y) := by
  rcases hx with ⟨a1, b1, hb1, hodd1, rfl⟩
  rcases hy with ⟨a2, b2, hb2, hodd2, rfl⟩
  refine ⟨a1 * a2, b1 * b2, Nat.mul_pos hb1 hb2, ?_, rfl⟩
  rw [Nat.mul_mod, hodd1, hodd2]

/-- **2-adic non-integrality**: `1/4 ∉ Z_(2)`. -/
theorem not_isZ2_quarter : ¬ isZ2 Q.quarter := by
  rintro ⟨a, b, hb, hodd, heq⟩
  have hrel : QRaw.equiv ⟨1, 4, by omega⟩ ⟨a, b, hb⟩ := Quotient.exact heq
  change (1 : Int) * (b : Int) = a * (4 : Int) at hrel
  omega

def mat4IsZ2 (M : Mat4 Q) : Prop :=
  ∀ i j : Fin 4, isZ2 (M i j)

theorem mat4_isZ2_mm4 {A B : Mat4 Q} (hA : mat4IsZ2 A) (hB : mat4IsZ2 B) :
    mat4IsZ2 (mm4 A B) := by
  intro i j
  unfold mm4
  exact isZ2_add (isZ2_add (isZ2_add (isZ2_mul (hA i 0) (hB 0 j)) (isZ2_mul (hA i 1) (hB 1 j)))
    (isZ2_mul (hA i 2) (hB 2 j))) (isZ2_mul (hA i 3) (hB 3 j))

theorem mat4_isZ2_tr4 {A : Mat4 Q} (hA : mat4IsZ2 A) : isZ2 (tr4 A) := by
  unfold tr4
  exact isZ2_add (isZ2_add (isZ2_add (hA 0 0) (hA 1 1)) (hA 2 2)) (hA 3 3)

/-- **MASTER 2-ADIC OBSTRUCTION THEOREM:**
    If two 4x4 layers `(U1,V1,W1), (U2,V2,W2)` over `Q` have pairwise trace product `1/4`,
    then NO de Groote conjugate + layer scaling of them can lie in `Mat4 Z_(2)`! -/
theorem no_Z2_deGroote_of_quarter_invariant
    (U1 V1 W1 U2 V2 W2 : Mat4 Q)
    (hinv : CRing.mul (tr4 (mm4 (mm4 U1 V2) W2)) (tr4 (mm4 (mm4 U2 V1) W1)) = Q.quarter)
    (A Ainv B Binv C Cinv : Mat4 Q)
    (hAA : mm4 A Ainv = id4) (hAA' : mm4 Ainv A = id4)
    (hBB : mm4 B Binv = id4) (hBB' : mm4 Binv B = id4)
    (hCC : mm4 C Cinv = id4) (hCC' : mm4 Cinv C = id4)
    (α1 β1 γ1 α2 β2 γ2 : Q)
    (h1 : CRing.mul (CRing.mul α1 β1) γ1 = CRing.one)
    (h2 : CRing.mul (CRing.mul α2 β2) γ2 = CRing.one)
    (hU1' : mat4IsZ2 (smul4 α1 (mm4 (mm4 A U1) Binv)))
    (hV1' : mat4IsZ2 (smul4 β1 (mm4 (mm4 B V1) Cinv)))
    (hW1' : mat4IsZ2 (smul4 γ1 (mm4 (mm4 C W1) Ainv)))
    (hU2' : mat4IsZ2 (smul4 α2 (mm4 (mm4 A U2) Binv)))
    (hV2' : mat4IsZ2 (smul4 β2 (mm4 (mm4 B V2) Cinv)))
    (hW2' : mat4IsZ2 (smul4 γ2 (mm4 (mm4 C W2) Ainv))) : False := by
  have heq := trace_prod_deGroote_invariant A Ainv B Binv C Cinv hAA hAA' hBB hBB' hCC hCC'
      U1 V1 W1 U2 V2 W2 α1 β1 γ1 α2 β2 γ2 h1 h2
  have hz2 : isZ2 (CRing.mul
      (tr4 (mm4 (mm4 (smul4 α1 (mm4 (mm4 A U1) Binv)) (smul4 β2 (mm4 (mm4 B V2) Cinv)))
                (smul4 γ2 (mm4 (mm4 C W2) Ainv))))
      (tr4 (mm4 (mm4 (smul4 α2 (mm4 (mm4 A U2) Binv)) (smul4 β1 (mm4 (mm4 B V1) Cinv)))
                (smul4 γ1 (mm4 (mm4 C W1) Ainv))))) :=
    isZ2_mul (mat4_isZ2_tr4 (mat4_isZ2_mm4 (mat4_isZ2_mm4 hU1' hV2') hW2'))
             (mat4_isZ2_tr4 (mat4_isZ2_mm4 (mat4_isZ2_mm4 hU2' hV1') hW1'))
  rw [heq, hinv] at hz2
  exact not_isZ2_quarter hz2

/-- The 6 elements of the factor-symmetry group `S_3` acting on matrix-multiplication triples `(U, V, W)`:
    cyclic shifts preserve trace order; transpositions reverse order and transpose every matrix. -/
inductive S3Action
  | id | cyc1 | cyc2 | tr01 | tr02 | tr12
deriving DecidableEq

/-- Exact 4x4 matrix transpose. -/
def mat4T {R : Type} (M : Mat4 R) : Mat4 R := fun i j => M j i

/-- Action of `σ ∈ S_3` on a triple of 4x4 matrices `(U, V, W)`. -/
def applyS3 {R : Type} (σ : S3Action) (U V W : Mat4 R) : Mat4 R × Mat4 R × Mat4 R :=
  match σ with
  | .id   => (U, V, W)
  | .cyc1 => (V, W, U)
  | .cyc2 => (W, U, V)
  | .tr01 => (mat4T V, mat4T U, mat4T W)
  | .tr02 => (mat4T W, mat4T V, mat4T U)
  | .tr12 => (mat4T U, mat4T W, mat4T V)

theorem mat4_isZ2_of_transpose {M : Mat4 Q} (h : mat4IsZ2 (mat4T M)) : mat4IsZ2 M :=
  fun i j => h j i

/-- Any `S_3` factor/transpose symmetry preserves entrywise `Z_(2)`-integrality of a triple `(U, V, W)`. -/
theorem mat4_isZ2_of_applyS3 (σ : S3Action) {U V W : Mat4 Q}
    (h : let t := applyS3 σ U V W; mat4IsZ2 t.1 ∧ mat4IsZ2 t.2.1 ∧ mat4IsZ2 t.2.2) :
    mat4IsZ2 U ∧ mat4IsZ2 V ∧ mat4IsZ2 W := by
  cases σ with
  | id   => exact h
  | cyc1 => exact ⟨h.2.2, h.1, h.2.1⟩
  | cyc2 => exact ⟨h.2.1, h.2.2, h.1⟩
  | tr01 => exact ⟨mat4_isZ2_of_transpose h.2.1, mat4_isZ2_of_transpose h.1, mat4_isZ2_of_transpose h.2.2⟩
  | tr02 => exact ⟨mat4_isZ2_of_transpose h.2.2, mat4_isZ2_of_transpose h.2.1, mat4_isZ2_of_transpose h.1⟩
  | tr12 => exact ⟨mat4_isZ2_of_transpose h.1, mat4_isZ2_of_transpose h.2.2, mat4_isZ2_of_transpose h.2.1⟩

/-! ### Exact Laurent Evaluation Bridge into `Q` via Universal `polyEvalQ` (Fast & General!) -/

theorem Q.ofInt_add (a b : Int) : CRing.add (Q.ofInt a) (Q.ofInt b) = Q.ofInt (a + b) := by
  apply Quotient.sound
  change (a * Int.ofNat 1 + b * Int.ofNat 1) * Int.ofNat 1 = (a + b) * Int.ofNat (1 * 1)
  grind

theorem Q.ofInt_mul (a b : Int) : CRing.mul (Q.ofInt a) (Q.ofInt b) = Q.ofInt (a * b) := by
  apply Quotient.sound
  change (a * b) * Int.ofNat 1 = (a * b) * Int.ofNat (1 * 1)
  grind

def qPow (x : Q) : Nat → Q
  | 0 => CRing.one
  | n + 1 => CRing.mul x (qPow x n)

theorem qPow_add (x : Q) (m n : Nat) : qPow x (m + n) = CRing.mul (qPow x m) (qPow x n) := by
  induction m with
  | zero => simp only [Nat.zero_add, qPow, CRing.one_mul]
  | succ k ih =>
    rw [Nat.succ_add]
    change CRing.mul x (qPow x (k + n)) = CRing.mul (CRing.mul x (qPow x k)) (qPow x n)
    rw [ih, CRing.mul_assoc]

theorem qPow_mul_inv {t tinv : Q} (ht : CRing.mul t tinv = CRing.one) (n : Nat) :
    CRing.mul (qPow t n) (qPow tinv n) = CRing.one := by
  induction n with
  | zero => exact CRing.one_mul CRing.one
  | succ k ih =>
    change CRing.mul (CRing.mul t (qPow t k)) (CRing.mul tinv (qPow tinv k)) = CRing.one
    calc CRing.mul (CRing.mul t (qPow t k)) (CRing.mul tinv (qPow tinv k))
        = CRing.mul (CRing.mul t tinv) (CRing.mul (qPow t k) (qPow tinv k)) := by
          rw [CRing.mul_assoc, ← CRing.mul_assoc (qPow t k) tinv _,
              CRing.mul_comm (qPow t k) tinv, CRing.mul_assoc tinv (qPow t k) _,
              ← CRing.mul_assoc]
      _ = CRing.one := by rw [ht, ih, CRing.one_mul]

/-- Universal polynomial evaluation over `Q`: `polyEvalQ t [c0, c1, ...] = c0 + t*(c1 + ...)`. -/
def polyEvalQ (t : Q) : List Int → Q
  | [] => CRing.zero
  | x :: xs => CRing.add (Q.ofInt x) (CRing.mul t (polyEvalQ t xs))

theorem polyEvalQ_polyAdd (t : Q) (xs ys : List Int) :
    polyEvalQ t (polyAdd xs ys) = CRing.add (polyEvalQ t xs) (polyEvalQ t ys) := by
  induction xs generalizing ys with
  | nil => simp [polyAdd, polyEvalQ, CRing.zero_add]
  | cons x xs' ih =>
    cases ys with
    | nil => simp [polyAdd, polyEvalQ, cr_add_zero]
    | cons y ys' =>
      simp only [polyAdd, polyEvalQ, ih, ← Q.ofInt_add, CRing.mul_add]
      exact cr_swap2 _ _ _ _

theorem polyEvalQ_map_mul (t : Q) (c : Int) (xs : List Int) :
    polyEvalQ t (xs.map (fun x => c * x)) = CRing.mul (Q.ofInt c) (polyEvalQ t xs) := by
  induction xs with
  | nil => simp [polyEvalQ, cr_mul_zero]
  | cons x xs' ih =>
    simp only [List.map_cons, polyEvalQ, ih, ← Q.ofInt_mul, CRing.mul_add]
    congr 1
    rw [← CRing.mul_assoc, CRing.mul_comm t (Q.ofInt c), CRing.mul_assoc]

theorem polyEvalQ_polyMul (t : Q) (xs ys : List Int) :
    polyEvalQ t (polyMul xs ys) = CRing.mul (polyEvalQ t xs) (polyEvalQ t ys) := by
  induction xs with
  | nil => simp [polyMul, polyEvalQ, cr_zero_mul]
  | cons x xs' ih =>
    simp only [polyMul, polyEvalQ_polyAdd, polyEvalQ_map_mul, polyEvalQ, ih]
    change CRing.add (CRing.mul (Q.ofInt x) (polyEvalQ t ys))
                     (CRing.add CRing.zero (CRing.mul t (CRing.mul (polyEvalQ t xs') (polyEvalQ t ys)))) =
           CRing.mul (CRing.add (Q.ofInt x) (CRing.mul t (polyEvalQ t xs'))) (polyEvalQ t ys)
    rw [CRing.zero_add, cr_add_mul, CRing.mul_assoc]

private theorem q_mul_interchange (a b c d : Q) :
    CRing.mul a (CRing.mul b (CRing.mul c d)) = CRing.mul (CRing.mul a c) (CRing.mul b d) := by
  rw [← CRing.mul_assoc b c d, CRing.mul_comm b c, CRing.mul_assoc c b d, ← CRing.mul_assoc a c _]

/-- Exact Laurent evaluation in `Q` via shifted polynomial:
    - `L3.evalQ x t tinv = tinv * (cm1 + c0*t + c1*t^2)`
    - `L5.evalQ x t tinv = tinv^2 * polyEvalQ t x.toList`
    - `L7.evalQ x t tinv = tinv^3 * polyEvalQ t x.toList`
    - `L13.evalQ x t tinv = tinv^6 * polyEvalQ t x.toList` -/
def L3.evalQ (x : L3) (t tinv : Q) : Q := CRing.mul tinv (polyEvalQ t x.toList)
def L5.evalQ (x : L5) (t tinv : Q) : Q := CRing.mul (qPow tinv 2) (polyEvalQ t x.toList)
def L7.evalQ (x : L7) (t tinv : Q) : Q := CRing.mul (qPow tinv 3) (polyEvalQ t x.toList)
def L13.evalQ (x : L13) (t tinv : Q) : Q := CRing.mul (qPow tinv 6) (polyEvalQ t x.toList)

theorem L5.evalQ_add (a b : L5) (t tinv : Q) :
    (a.add b).evalQ t tinv = CRing.add (a.evalQ t tinv) (b.evalQ t tinv) := by
  have h : (a.add b).toList = polyAdd a.toList b.toList := by cases a; cases b; rfl
  simp only [L5.evalQ, h, polyEvalQ_polyAdd, CRing.mul_add]

theorem L7.evalQ_add (a b : L7) (t tinv : Q) :
    (a.add b).evalQ t tinv = CRing.add (a.evalQ t tinv) (b.evalQ t tinv) := by
  have h : (a.add b).toList = polyAdd a.toList b.toList := by cases a; cases b; rfl
  simp only [L7.evalQ, h, polyEvalQ_polyAdd, CRing.mul_add]

theorem L3.evalQ_mulL3 (a b : L3) (t tinv : Q) :
    (L3.mulL3 a b).evalQ t tinv = CRing.mul (a.evalQ t tinv) (b.evalQ t tinv) := by
  simp only [L5.evalQ, L3.evalQ, L3.mulL3_toList, polyEvalQ_polyMul, qPow, cr_mul_one]
  rw [CRing.mul_assoc]
  exact q_mul_interchange _ _ _ _

theorem L5.evalQ_mulL3 (a : L5) (b : L3) (t tinv : Q) :
    (L5.mulL3 a b).evalQ t tinv = CRing.mul (a.evalQ t tinv) (b.evalQ t tinv) := by
  simp only [L7.evalQ, L5.evalQ, L3.evalQ, L5.mulL3_toList, polyEvalQ_polyMul]
  have hp : qPow tinv 3 = CRing.mul (qPow tinv 2) tinv := by
    simp only [qPow, CRing.mul_assoc, cr_mul_one]
  rw [hp, CRing.mul_assoc]
  exact q_mul_interchange _ _ _ _

theorem L7.evalQ_mulL7 (a b : L7) (t tinv : Q) :
    (L7.mulL7 a b).evalQ t tinv = CRing.mul (a.evalQ t tinv) (b.evalQ t tinv) := by
  simp only [L13.evalQ, L7.evalQ, L7.mulL7_toList, polyEvalQ_polyMul]
  have hp : qPow tinv 6 = CRing.mul (qPow tinv 3) (qPow tinv 3) := qPow_add tinv 3 3
  rw [hp, CRing.mul_assoc]
  exact q_mul_interchange _ _ _ _

theorem L13.evalQ_const (c : Int) (t tinv : Q) (ht : CRing.mul t tinv = CRing.one) :
    L13.evalQ (L13.const c) t tinv = Q.ofInt c := by
  simp only [L13.evalQ, L13.const, L13.toList, polyEvalQ]
  have hz : Q.ofInt 0 = CRing.zero := rfl
  simp only [hz, CRing.zero_add, cr_mul_zero, cr_add_zero]
  have ht6 : CRing.mul t (CRing.mul t (CRing.mul t (CRing.mul t (CRing.mul t (CRing.mul t (Q.ofInt c)))))) =
             CRing.mul (qPow t 6) (Q.ofInt c) := by
    simp only [qPow, CRing.mul_assoc, CRing.one_mul]
  rw [ht6, ← CRing.mul_assoc, CRing.mul_comm (qPow tinv 6) (qPow t 6), qPow_mul_inv ht 6, CRing.one_mul]

/-- Evaluates a Laurent `L3` 4x4 layer scaled by `1 / den` at `(t, tinv)` in `Q`. -/
def evalMat4L3Q (layer : List L3) (den : Nat) (hden : 0 < den) (t tinv : Q) : Mat4 Q :=
  let invD := Q.mkRat 1 den hden
  fun i j => CRing.mul invD ((layer.getD (i.val * 4 + j.val) L3.zero).evalQ t tinv)

theorem tr4L3L3L3_evalQ (U V W : List L3) (t tinv : Q) :
    tr4 (mm4 (mm4 (evalMat4L3Q U 1 (by omega) t tinv)
                  (evalMat4L3Q V 4 (by omega) t tinv))
             (evalMat4L3Q W 8 (by omega) t tinv)) =
    CRing.mul (Q.mkRat 1 32 (by omega)) ((tr4L3L3L3 U V W).evalQ t tinv) := by
  let U0 : Mat4 Q := fun i j => (U.getD (i.val * 4 + j.val) L3.zero).evalQ t tinv
  let V0 : Mat4 Q := fun i j => (V.getD (i.val * 4 + j.val) L3.zero).evalQ t tinv
  let W0 : Mat4 Q := fun i j => (W.getD (i.val * 4 + j.val) L3.zero).evalQ t tinv
  have hUeq : evalMat4L3Q U 1 (by omega) t tinv = smul4 (Q.mkRat 1 1 (by omega)) U0 := rfl
  have hVeq : evalMat4L3Q V 4 (by omega) t tinv = smul4 (Q.mkRat 1 4 (by omega)) V0 := rfl
  have hWeq : evalMat4L3Q W 8 (by omega) t tinv = smul4 (Q.mkRat 1 8 (by omega)) W0 := rfl
  simp only [hUeq, hVeq, hWeq, mm4_smul_left, mm4_smul_right, tr4_smul]
  have hsc : CRing.mul (Q.mkRat 1 8 (by omega))
               (CRing.mul (Q.mkRat 1 4 (by omega))
                 (CRing.mul (Q.mkRat 1 1 (by omega)) (tr4 (mm4 (mm4 U0 V0) W0)))) =
             CRing.mul (Q.mkRat 1 32 (by omega)) (tr4 (mm4 (mm4 U0 V0) W0)) := by
    rw [← CRing.mul_assoc, ← CRing.mul_assoc]
    rfl
  rw [hsc]
  congr 1
  have hmm : ∀ (i j : Fin 4), (mm4 U0 V0) i j = (mm4L3L3Entry U V i.val j.val).evalQ t tinv := by
    intro i j
    simp only [mm4, mm4L3L3Entry, L5.evalQ_add, L3.evalQ_mulL3, U0, V0]
    rfl
  have hdiag : ∀ (i : Fin 4), (mm4 (mm4 U0 V0) W0) i i =
      ((((L5.mulL3 (mm4L3L3Entry U V i.val 0) (W.getD (0 * 4 + i.val) L3.zero)).add
         (L5.mulL3 (mm4L3L3Entry U V i.val 1) (W.getD (1 * 4 + i.val) L3.zero))).add
         (L5.mulL3 (mm4L3L3Entry U V i.val 2) (W.getD (2 * 4 + i.val) L3.zero))).add
         (L5.mulL3 (mm4L3L3Entry U V i.val 3) (W.getD (3 * 4 + i.val) L3.zero))).evalQ t tinv := by
    intro i
    have hstep : (mm4 (mm4 U0 V0) W0) i i =
        CRing.add (CRing.add (CRing.add
          (CRing.mul (mm4 U0 V0 i 0) (W0 0 i))
          (CRing.mul (mm4 U0 V0 i 1) (W0 1 i)))
          (CRing.mul (mm4 U0 V0 i 2) (W0 2 i)))
          (CRing.mul (mm4 U0 V0 i 3) (W0 3 i)) := rfl
    rw [hstep, hmm i 0, hmm i 1, hmm i 2, hmm i 3]
    simp only [L7.evalQ_add, L5.evalQ_mulL3, W0]
    rfl
  unfold tr4 tr4L3L3L3
  rw [hdiag 0, hdiag 1, hdiag 2, hdiag 3]
  simp only [L7.evalQ_add]
  rfl

/-- **BRIDGE THEOREM FOR LWH `K_{8,8}` INVARIANT:**
    If `lwhInvariantL13 U V W i j = L13.const 256`, then for EVERY `t ∈ Qˣ` (`t * tinv = 1`),
    the exact rational trace product `Tr(U_i(t) V_j(t) W_j(t)) * Tr(U_j(t) V_i(t) W_i(t)) = 1/4`! -/
theorem lwhInvariantL13_eq_quarter (Ulayers Vlayers Wlayers : List (List L3)) (i j : Nat)
    (h : lwhInvariantL13 Ulayers Vlayers Wlayers i j = L13.const 256)
    (t tinv : Q) (ht : CRing.mul t tinv = CRing.one) :
    CRing.mul
      (tr4 (mm4 (mm4 (evalMat4L3Q (Ulayers.getD i []) 1 (by omega) t tinv)
                     (evalMat4L3Q (Vlayers.getD j []) 4 (by omega) t tinv))
                (evalMat4L3Q (Wlayers.getD j []) 8 (by omega) t tinv)))
      (tr4 (mm4 (mm4 (evalMat4L3Q (Ulayers.getD j []) 1 (by omega) t tinv)
                     (evalMat4L3Q (Vlayers.getD i []) 4 (by omega) t tinv))
                (evalMat4L3Q (Wlayers.getD i []) 8 (by omega) t tinv))) = Q.quarter := by
  rw [tr4L3L3L3_evalQ, tr4L3L3L3_evalQ]
  let x1 := (tr4L3L3L3 (Ulayers.getD i []) (Vlayers.getD j []) (Wlayers.getD j [])).evalQ t tinv
  let x2 := (tr4L3L3L3 (Ulayers.getD j []) (Vlayers.getD i []) (Wlayers.getD i [])).evalQ t tinv
  have hprod : CRing.mul x1 x2 = Q.ofInt 256 := by
    have hmul := L7.evalQ_mulL7
      (tr4L3L3L3 (Ulayers.getD i []) (Vlayers.getD j []) (Wlayers.getD j []))
      (tr4L3L3L3 (Ulayers.getD j []) (Vlayers.getD i []) (Wlayers.getD i [])) t tinv
    change (lwhInvariantL13 Ulayers Vlayers Wlayers i j).evalQ t tinv = CRing.mul x1 x2 at hmul
    rw [← hmul, h, L13.evalQ_const 256 t tinv ht]
  calc CRing.mul (CRing.mul (Q.mkRat 1 32 (by omega)) x1)
                 (CRing.mul (Q.mkRat 1 32 (by omega)) x2)
      = CRing.mul (CRing.mul (Q.mkRat 1 32 (by omega)) (Q.mkRat 1 32 (by omega))) (CRing.mul x1 x2) := by
        rw [CRing.mul_assoc, ← CRing.mul_assoc x1 (Q.mkRat 1 32 _) x2,
            CRing.mul_comm x1 (Q.mkRat 1 32 _), CRing.mul_assoc (Q.mkRat 1 32 _) x1 x2,
            ← CRing.mul_assoc]
    _ = CRing.mul (CRing.mul (Q.mkRat 1 32 (by omega)) (Q.mkRat 1 32 (by omega))) (Q.ofInt 256) := by
        rw [hprod]
    _ = Q.quarter := by
        apply Quotient.sound
        rfl

end FmmCore
