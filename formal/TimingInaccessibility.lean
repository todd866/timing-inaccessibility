/-
  Timing Inaccessibility and the Projection Bound — Formal Layer
  Version of record: Ian Todd, BioSystems 258, 105632 (2025), demon.tex.

  Pure core Lean 4.36 (no Mathlib, no lake, every statement proved, no axioms of our own).
  Every theorem is audited with `#print axioms`.

  Scope:
  * Section 1: Factorial, permutations, multinomial partial orders, and the counting /
    coding shadow of Lemma 2.1 (Temporal Registration Bound, Eqs. 1.1, 2.2, 2.3) plus
    the concrete M = 10 calculation.
  * Section 2: Sub-Landauer single-channel bound (Eq. 2.1), order-blindness of symmetric /
    population-sum readouts (counting shadow of Sec. 2.2 stochastic resonance), and
    multi-mode sub-Landauer integration (Sec. 2.3, Eq. 2.4).
  * Section 3: Algebraic & information-theoretic structure of Theorem 3.1 (Projection
    Bound, Eqs. 0.1, 1.2, 3.2–3.4), Gibbs' inequality KL(p || U) >= 0 from a LogModel
    structure (passed as a hypothesis, not a Lean declaration), classical Landauer limit,
    power-law covering reduction, KL monotonicity, and refutation of Sec. 6.7's claim that
    the typical-set reduction is always conservative.
  * Section 4: Path degeneracy discrete refinement scaling (Eqs. 1.3, 4.2, 4.3), path
    indeterminacy (Sec. 6.5), and state-space exponential vs. indexing linear scaling
    (Sec. 1.2, Abstract, Sec. 7).
  * Section 5: Participation ratio D_eff bounds 1 <= D_eff <= M via Cauchy-Schwarz in
    Rat, scale invariance, and formal proofs of three mathematical faults in Appendix C:
    (i) constant phase-offset surrogates leave ISPC W_ij identically invariant,
    (ii) Appendix C's kappa = D_data / D_sur is < 1 when correlated (inverted vs.
         Appendix A.2 and its own kappa >= 1 requirement), and
    (iii) the entrywise ISPC matrix W_ij = |C_ij| need not be positive semidefinite
          (explicit 4-channel, 2-sample rational unit-circle counterexample).
-/

namespace TimingInaccessibility

/-! ## Helpers on Lists and Rationals -/

theorem rat_sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases h : (0 : Rat) ≤ x
  · exact Rat.mul_nonneg h h
  · have h' : 0 ≤ -x := by grind
    have := Rat.mul_nonneg h' h'
    grind

theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact Rat.mul_pos ha (Rat.inv_pos.mpr hb)

theorem rat_div_self {a : Rat} (ha : a ≠ 0) : a / a = 1 := by
  rw [Rat.div_def]
  exact Rat.mul_inv_cancel a ha

theorem rat_natCast_pos : ∀ {n : Nat}, 0 < n → (0 : Rat) < (n : Rat)
  | 0, h => by omega
  | 1, _ => by grind
  | n + 2, _ => by
    have ih := rat_natCast_pos (n := n + 1) (by omega)
    have hsucc : ((n + 2 : Nat) : Rat) = ((n + 1 : Nat) : Rat) + 1 := by grind
    grind

theorem rat_natCast_ne_zero {n : Nat} (hn : 0 < n) : (n : Rat) ≠ 0 := by
  have h := rat_natCast_pos hn
  grind

theorem rat_natCast_nonneg : ∀ (n : Nat), (0 : Rat) ≤ (n : Rat)
  | 0 => by grind
  | n + 1 => by
    have ih := rat_natCast_nonneg n
    grind

theorem rat_exists_nat_ge (q : Rat) : ∃ n : Nat, q ≤ (n : Rat) := by
  have hceil : q ≤ (q.ceil : Rat) := Rat.le_ceil
  cases hc : q.ceil with
  | ofNat m =>
    refine ⟨m, ?_⟩
    rw [hc] at hceil
    have heq : ((Int.ofNat m : Int) : Rat) = (m : Rat) := rfl
    rw [heq] at hceil
    exact hceil
  | negSucc m =>
    refine ⟨0, ?_⟩
    rw [hc] at hceil
    have hneg : ((Int.negSucc m : Int) : Rat) = -(((m : Rat) + 1)) := by
      rw [Int.negSucc_eq, Rat.intCast_neg, Rat.intCast_add]
      rfl
    have hm : (0 : Rat) ≤ (m : Rat) := rat_natCast_nonneg m
    rw [hneg] at hceil
    grind

def listSum : List Rat → Rat
  | [] => 0
  | x :: xs => x + listSum xs

def listSumSq : List Rat → Rat
  | [] => 0
  | x :: xs => x * x + listSumSq xs

def listSumNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSumNat xs

theorem listSum_append (a b : List Rat) : listSum (a ++ b) = listSum a + listSum b := by
  induction a with
  | nil => simp [listSum]; grind
  | cons x xs ih => simp [listSum, ih]; grind

theorem listSum_map_const (n : Nat) (c : Rat) :
    listSum (List.replicate n c) = (n : Rat) * c := by
  induction n with
  | zero => simp [listSum]
  | succ k ih =>
    simp only [List.replicate_succ, listSum, ih]
    grind

theorem listSum_map_mul (c : Rat) (xs : List Rat) :
    listSum (xs.map (fun x => c * x)) = c * listSum xs := by
  induction xs with
  | nil => simp [listSum]
  | cons x xs ih =>
    simp only [List.map_cons, listSum, ih]
    grind

theorem listSumSq_map_mul (c : Rat) (xs : List Rat) :
    listSumSq (xs.map (fun x => c * x)) = (c * c) * listSumSq xs := by
  induction xs with
  | nil => simp [listSumSq]
  | cons x xs ih =>
    simp only [List.map_cons, listSumSq, ih]
    grind

theorem listSum_nonneg (xs : List Rat) (h : ∀ x ∈ xs, (0 : Rat) ≤ x) :
    0 ≤ listSum xs := by
  induction xs with
  | nil => simp [listSum]
  | cons x xs ih =>
    simp only [listSum]
    have hx : 0 ≤ x := h x (by simp)
    have hxs : 0 ≤ listSum xs := ih (fun y hy => h y (by simp [hy]))
    grind

theorem listSumSq_nonneg (xs : List Rat) : 0 ≤ listSumSq xs := by
  induction xs with
  | nil => simp [listSumSq]
  | cons x xs ih =>
    simp only [listSumSq]
    have hsq := rat_sq_nonneg x
    grind

theorem listSum_le_of_pointwise {α : Type} (f g : α → Rat) (xs : List α)
    (h : ∀ x ∈ xs, f x ≤ g x) :
    listSum (xs.map f) ≤ listSum (xs.map g) := by
  induction xs with
  | nil => simp [listSum]
  | cons x xs ih =>
    simp only [List.map_cons, listSum]
    have h1 : f x ≤ g x := h x (by simp)
    have h2 : listSum (xs.map f) ≤ listSum (xs.map g) :=
      ih (fun y hy => h y (by simp [hy]))
    grind

theorem listSum_sub_map {α : Type} (f g : α → Rat) (xs : List α) :
    listSum (xs.map (fun x => f x - g x)) = listSum (xs.map f) - listSum (xs.map g) := by
  induction xs with
  | nil => simp [listSum]; grind
  | cons x xs ih =>
    simp only [List.map_cons, listSum, ih]
    grind

theorem list_sum_nat_replicate (n c : Nat) : (List.replicate n c).sum = n * c := by
  induction n with
  | zero => simp
  | succ k ih =>
    simp only [List.replicate_succ, List.sum_cons, ih, Nat.succ_mul]
    omega

theorem nodup_flatMap_aux {α β : Type} (f : α → List β) (l : List α)
    (hnd : l.Nodup)
    (heach : ∀ a ∈ l, (f a).Nodup)
    (hdisj : ∀ a ∈ l, ∀ b ∈ l, a ≠ b → ∀ y, y ∈ f a → y ∉ f b) :
    (l.flatMap f).Nodup := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    simp only [List.nodup_cons] at hnd
    obtain ⟨hx_not_in, hxs_nd⟩ := hnd
    simp only [List.flatMap_cons]
    rw [List.nodup_append]
    refine ⟨heach x (by simp), ?_, ?_⟩
    · exact ih hxs_nd
        (fun a ha => heach a (by simp [ha]))
        (fun a ha b hb hne => hdisj a (by simp [ha]) b (by simp [hb]) hne)
    · intro y hyx z hzs hyz
      subst hyz
      rw [List.mem_flatMap] at hzs
      obtain ⟨b, hb, hyb⟩ := hzs
      have hxb : x ≠ b := fun h => hx_not_in (h ▸ hb)
      exact hdisj x (by simp) b (by simp [hb]) hxb y hyx hyb


/-! ## Section 1: Factorial, Permutations, and Temporal Registration Bound (Lemma 2.1, Eqs. 1.1, 2.2, 2.3) -/

def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

theorem fact_pos : ∀ n, 0 < fact n
  | 0 => by decide
  | n + 1 => Nat.mul_pos (Nat.succ_pos n) (fact_pos n)

/-- Exact value of 10! used in the M = 10 worked example (Significance, Sec. 2.1, Sec. 2.2). -/
theorem ten_factorial_exact : fact 10 = 3628800 := by decide

/-- Exact binary bit bracket for 10!: 2^21 < 10! < 2^22, so 21 < log_2(10!) < 22
    and fixed-length capacity is 22 bits (matching published ~21.8 bits). -/
theorem ten_factorial_bit_bracket : 2 ^ 21 < fact 10 ∧ fact 10 < 2 ^ 22 := by decide

/-- Upper bound: M! <= M^M for all M. -/
theorem fact_le_pow (M : Nat) : fact M ≤ M ^ M := by
  have aux : ∀ k n, k ≤ n → fact k ≤ n ^ k := by
    intro k
    induction k with
    | zero => intro n _; simp [fact]
    | succ k ih =>
      intro n hkn
      simp only [fact, Nat.pow_succ]
      have h1 : k + 1 ≤ n := hkn
      have h2 : fact k ≤ n ^ k := ih n (Nat.le_of_succ_le hkn)
      calc (k + 1) * fact k ≤ n * fact k := Nat.mul_le_mul_right _ h1
        _ ≤ n * n ^ k := Nat.mul_le_mul_left _ h2
        _ = n ^ k * n := Nat.mul_comm _ _
  exact aux M M (Nat.le_refl M)

/-- Lower bound: 2^(M - 1) <= M! for all M >= 1. -/
theorem pow_two_le_fact : ∀ M, 1 ≤ M → 2 ^ (M - 1) ≤ fact M
  | 0, h => by omega
  | 1, _ => by decide
  | n + 2, _ => by
    have ih := pow_two_le_fact (n + 1) (by omega)
    have hsub1 : n + 2 - 1 = n + 1 := by omega
    have hsub2 : n + 1 - 1 = n := by omega
    rw [hsub1]
    rw [hsub2] at ih
    rw [Nat.pow_succ, Nat.mul_comm, fact]
    calc 2 * 2 ^ n ≤ (n + 2) * 2 ^ n := Nat.mul_le_mul_right _ (by omega)
      _ ≤ (n + 2) * fact (n + 1) := Nat.mul_le_mul_left _ ih

/-- Super-exponential growth relative to 2^M: for M >= 4, 2^M < M!.
    Thus registering total order requires strictly more than 1 bit per bin for M >= 4. -/
theorem fact_gt_pow_two : ∀ M, 4 ≤ M → 2 ^ M < fact M
  | 0, h | 1, h | 2, h | 3, h => by omega
  | 4, _ => by decide
  | n + 5, _ => by
    have ih := fact_gt_pow_two (n + 4) (by omega)
    simp only [fact, Nat.pow_succ]
    calc 2 ^ (n + 4) * 2 = 2 * 2 ^ (n + 4) := Nat.mul_comm _ _
      _ < 2 * fact (n + 4) := Nat.mul_lt_mul_of_pos_left ih (by decide)
      _ ≤ (n + 5) * fact (n + 4) := Nat.mul_le_mul_right _ (by omega)

/-- Combinatorial shadow of Stirling's M log M growth: (M / 2)^(M / 2) <= M! for all M.
    Every factor in the top half of M! is at least M / 2. -/
theorem half_pow_le_fact (M : Nat) : (M / 2) ^ (M / 2) ≤ fact M := by
  have prod_lower : ∀ j k, k ^ j * fact k ≤ fact (k + j) := by
    intro j
    induction j with
    | zero => intro k; simp
    | succ j ih =>
      intro k
      have h1 : k + (j + 1) = (k + j) + 1 := by omega
      rw [h1, fact, Nat.pow_succ]
      have hreassoc : k ^ j * k * fact k = k * (k ^ j * fact k) := by
        calc k ^ j * k * fact k = (k * k ^ j) * fact k := by rw [Nat.mul_comm (k ^ j) k]
          _ = k * (k ^ j * fact k) := Nat.mul_assoc _ _ _
      rw [hreassoc]
      calc k * (k ^ j * fact k)
          ≤ (k + j + 1) * (k ^ j * fact k) := Nat.mul_le_mul_right _ (by omega)
        _ ≤ (k + j + 1) * fact (k + j) := Nat.mul_le_mul_left _ (ih k)
  have fact_mono : ∀ a b, a ≤ b → fact a ≤ fact b := by
    intro a b hab
    induction hab with
    | refl => exact Nat.le_refl _
    | @step m _ ih =>
      rw [fact]
      calc fact a ≤ fact m := ih
        _ = 1 * fact m := (Nat.one_mul _).symm
        _ ≤ (m + 1) * fact m := Nat.mul_le_mul_right _ (Nat.succ_pos m)
  have h1 := prod_lower (M / 2) (M / 2)
  have h2 : (M / 2) ^ (M / 2) ≤ (M / 2) ^ (M / 2) * fact (M / 2) :=
    Nat.le_mul_of_pos_right _ (fact_pos _)
  have h3 : fact (M / 2 + M / 2) ≤ fact M := fact_mono _ _ (by omega)
  exact Nat.le_trans h2 (Nat.le_trans h1 h3)

/-- All binary strings of length B as `List (List Bool)`, of length 2^B. -/
def bitstrings : Nat → List (List Bool)
  | 0 => [[]]
  | b + 1 => (bitstrings b).map (false :: ·) ++ (bitstrings b).map (true :: ·)

theorem bitstrings_length : ∀ b, (bitstrings b).length = 2 ^ b
  | 0 => by simp [bitstrings]
  | b + 1 => by
    simp only [bitstrings, List.length_append, List.length_map, bitstrings_length b, Nat.pow_succ]
    omega

theorem mem_bitstrings : ∀ (b : Nat) (s : List Bool), s.length = b → s ∈ bitstrings b
  | 0, [], _ => by simp [bitstrings]
  | 0, _ :: _, h => by simp at h
  | b + 1, [], h => by simp at h
  | b + 1, false :: s, h => by
    simp only [bitstrings, List.mem_append, List.mem_map]
    left
    exact ⟨s, mem_bitstrings b s (by simp at h; omega), rfl⟩
  | b + 1, true :: s, h => by
    simp only [bitstrings, List.mem_append, List.mem_map]
    right
    exact ⟨s, mem_bitstrings b s (by simp at h; omega), rfl⟩

/-- Pigeonhole / fixed-length binary coding lower bound:
    Any injective encoding of `xs.length` distinct items into B-bit strings requires
    `xs.length <= 2^B` (i.e., `B >= ceil(log_2(xs.length))`). -/
theorem binary_code_pigeonhole {α : Type} (xs : List α) (B : Nat)
    (enc : α → List Bool)
    (hnd : xs.Nodup)
    (hlen : ∀ x, (enc x).length = B)
    (hinj : ∀ x y, enc x = enc y → x = y) :
    xs.length ≤ 2 ^ B := by
  have hmap_nd : (xs.map enc).Nodup := by
    unfold List.Nodup at *
    rw [List.pairwise_map]
    exact List.Pairwise.imp (fun {a b} hab h => hab (hinj a b h)) hnd
  have hsub : xs.map enc ⊆ bitstrings B := by
    intro s hs
    rw [List.mem_map] at hs
    obtain ⟨x, _, rfl⟩ := hs
    exact mem_bitstrings B (enc x) (hlen x)
  have hle := List.Nodup.length_le_of_subset hmap_nd hsub
  rw [List.length_map, bitstrings_length] at hle
  exact hle

/-- Insert `x` at every position in a list `l` (building all permutations recursively). -/
def inserts {α : Type} (x : α) : List α → List (List α)
  | [] => [[x]]
  | y :: ys => (x :: y :: ys) :: (inserts x ys).map (y :: ·)

theorem inserts_length {α : Type} (x : α) (l : List α) :
    (inserts x l).length = l.length + 1 := by
  induction l with
  | nil => simp [inserts]
  | cons y ys ih => simp [inserts, ih]

theorem mem_inserts_perm {α : Type} (x : α) (l p : List α) (hp : p ∈ inserts x l) :
    p.Perm (x :: l) := by
  induction l generalizing p with
  | nil =>
    simp [inserts] at hp
    subst hp
    exact List.Perm.refl _
  | cons y ys ih =>
    simp only [inserts, List.mem_cons, List.mem_map] at hp
    rcases hp with rfl | ⟨q, hq, rfl⟩
    · exact List.Perm.refl _
    · exact (List.Perm.cons y (ih q hq)).trans (List.Perm.swap x y ys)

theorem inserts_nodup {α : Type} (x : α) (l : List α) (hx : x ∉ l) :
    (inserts x l).Nodup := by
  induction l with
  | nil => simp [inserts]
  | cons y ys ih =>
    simp only [List.mem_cons, not_or] at hx
    obtain ⟨hxy, hxys⟩ := hx
    simp only [inserts, List.nodup_cons, List.mem_map]
    constructor
    · rintro ⟨q, _, heq⟩
      injection heq with h1 _
      exact hxy h1.symm
    · have hnd := ih hxys
      unfold List.Nodup at *
      rw [List.pairwise_map]
      exact List.Pairwise.imp (fun {a b} hab h => hab (List.cons.inj h).2) hnd

/-- Explicit enumeration of all permutations of a list. -/
def perms {α : Type} : List α → List (List α)
  | [] => [[]]
  | x :: xs => (perms xs).flatMap (inserts x)

theorem mem_perms_perm {α : Type} (l p : List α) (hp : p ∈ perms l) : p.Perm l := by
  induction l generalizing p with
  | nil =>
    simp [perms] at hp
    subst hp
    exact List.Perm.refl _
  | cons x xs ih =>
    simp only [perms, List.mem_flatMap] at hp
    obtain ⟨q, hq, hpq⟩ := hp
    exact (mem_inserts_perm x q p hpq).trans (List.Perm.cons x (ih q hq))

theorem perms_length {α : Type} (l : List α) : (perms l).length = fact l.length := by
  induction l with
  | nil => simp [perms, fact]
  | cons x xs ih =>
    simp only [perms, List.length_flatMap, List.length_cons, fact]
    have hmap : ((perms xs).map (fun p => (inserts x p).length)) =
        List.replicate (perms xs).length (xs.length + 1) := by
      apply List.ext_getElem
      · simp
      · intro i hi1 hi2
        have hi : i < (perms xs).length := by simpa using hi1
        simp only [List.getElem_map, List.getElem_replicate]
        rw [inserts_length]
        have hperm := mem_perms_perm xs ((perms xs)[i]'hi) (List.getElem_mem hi)
        rw [hperm.length_eq]
    rw [hmap, list_sum_nat_replicate, ih]
    exact Nat.mul_comm _ _

/-- Removing `x` from `inserts x l` recovers `l` uniquely, so distinct lists produce disjoint sets. -/
theorem inserts_disjoint {α : Type} (x : α) (q1 q2 p : List α)
    (hx1 : x ∉ q1) (hx2 : x ∉ q2)
    (h1 : p ∈ inserts x q1) (h2 : p ∈ inserts x q2) : q1 = q2 := by
  induction q1 generalizing q2 p with
  | nil =>
    simp [inserts] at h1
    subst h1
    cases q2 with
    | nil => rfl
    | cons y ys =>
      have hp := mem_inserts_perm x (y :: ys) [x] h2
      have hlen := hp.length_eq
      simp at hlen
  | cons y1 ys1 ih =>
    simp only [List.mem_cons, not_or] at hx1
    simp only [inserts, List.mem_cons, List.mem_map] at h1
    cases q2 with
    | nil =>
      simp [inserts] at h2
      subst h2
      rcases h1 with h | ⟨q, hq, h⟩
      · simp at h
      · injection h with _ hqnil
        subst hqnil
        have hperm := mem_inserts_perm x ys1 [] hq
        have hpl := hperm.length_eq
        simp at hpl
    | cons y2 ys2 =>
      simp only [List.mem_cons, not_or] at hx2
      simp only [inserts, List.mem_cons, List.mem_map] at h2
      rcases h1 with rfl | ⟨r1, hr1, rfl⟩
      · rcases h2 with heq | ⟨r2, _, heq⟩
        · injection heq with _ htail
        · injection heq with hhead _
          exact absurd hhead.symm hx2.1
      · rcases h2 with heq | ⟨r2, hr2, heq⟩
        · injection heq with hhead _
          exact absurd hhead.symm hx1.1
        · injection heq with hy hr
          have htail : ys1 = ys2 := ih ys2 r1 hx1.2 hx2.2 hr1 (hr ▸ hr2)
          rw [hy, htail]

theorem perms_nodup {α : Type} (l : List α) (hnd : l.Nodup) : (perms l).Nodup := by
  induction l with
  | nil => simp [perms]
  | cons x xs ih =>
    simp only [List.nodup_cons] at hnd
    obtain ⟨hx, hxs⟩ := hnd
    simp only [perms]
    exact nodup_flatMap_aux (inserts x) (perms xs) (ih hxs)
      (fun q hq => inserts_nodup x q (fun h => hx ((mem_perms_perm xs q hq).subset h)))
      (fun q1 hq1 q2 hq2 hne p hp1 hp2 => by
        have hx1 : x ∉ q1 := fun h => hx ((mem_perms_perm xs q1 hq1).subset h)
        have hx2 : x ∉ q2 := fun h => hx ((mem_perms_perm xs q2 hq2).subset h)
        exact hne (inserts_disjoint x q1 q2 p hx1 hx2 hp1 hp2))

/-- Counting / coding shadow of Lemma 2.1 (Temporal Registration Bound, Eqs. 1.1 & 2.2):
    There are M! distinct total orders of M temporal bins, and any injective B-bit
    encoding of those orders requires M! <= 2^B (equivalently B >= ceil(log_2(M!))). -/
theorem trb_total_order_bits (M B : Nat) (enc : List (Fin M) → List Bool)
    (hlen : ∀ p, (enc p).length = B)
    (hinj : ∀ p q, enc p = enc q → p = q) :
    fact M ≤ 2 ^ B := by
  have hnd : (perms (List.finRange M)).Nodup := perms_nodup _ (List.nodup_finRange M)
  have hcard : (perms (List.finRange M)).length = fact M := by
    rw [perms_length, List.length_finRange]
  rw [← hcard]
  exact binary_code_pigeonhole (perms (List.finRange M)) B enc hnd hlen hinj

/-- Binomial coefficient via Pascal's recurrence for multinomial partial-order counts. -/
def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

theorem binom_zero_of_lt : ∀ n k, n < k → binom n k = 0
  | 0, 0, h => by omega
  | 0, _ + 1, _ => rfl
  | n + 1, 0, h => by omega
  | n + 1, k + 1, h => by
    simp only [binom]
    rw [binom_zero_of_lt n k (by omega), binom_zero_of_lt n (k + 1) (by omega)]

theorem binom_diag : ∀ n, binom n n = 1
  | 0 => rfl
  | n + 1 => by
    simp only [binom, binom_diag n, binom_zero_of_lt n (n + 1) (by omega)]

theorem binom_mul_fact : ∀ n k, k ≤ n → binom n k * (fact k * fact (n - k)) = fact n := by
  intro n
  induction n with
  | zero =>
    intro k hk
    have : k = 0 := by omega
    subst this; decide
  | succ n ih =>
    intro k hk
    cases k with
    | zero => simp [binom, fact]
    | succ k =>
      by_cases hkn : k = n
      · subst hkn
        simp [binom, binom_diag, binom_zero_of_lt k (k + 1) (by omega), fact]
      · have hk_le : k ≤ n := by omega
        have hk1_le : k + 1 ≤ n := by omega
        have h1 := ih k hk_le
        have h2 := ih (k + 1) hk1_le
        have hsub : n - k = (n - (k + 1)) + 1 := by omega
        have hstep1 : binom n k * (fact (k + 1) * fact (n - k)) = (k + 1) * fact n := by
          calc binom n k * (fact (k + 1) * fact (n - k))
              = binom n k * (((k + 1) * fact k) * fact (n - k)) := by rw [fact]
            _ = (k + 1) * (binom n k * (fact k * fact (n - k))) := by
                rw [Nat.mul_assoc (k + 1), Nat.mul_left_comm (binom n k)]
            _ = (k + 1) * fact n := by rw [h1]
        have hfsub : fact (n - k) = (n - k) * fact (n - (k + 1)) := by
          have h := congrArg fact hsub
          rw [fact] at h
          rw [← hsub] at h
          exact h
        have hstep2 : binom n (k + 1) * (fact (k + 1) * fact (n - k)) = (n - k) * fact n := by
          calc binom n (k + 1) * (fact (k + 1) * fact (n - k))
              = binom n (k + 1) * (fact (k + 1) * ((n - k) * fact (n - (k + 1)))) := by rw [hfsub]
            _ = (n - k) * (binom n (k + 1) * (fact (k + 1) * fact (n - (k + 1)))) := by
                rw [Nat.mul_left_comm (fact (k + 1)), Nat.mul_left_comm (binom n (k + 1))]
            _ = (n - k) * fact n := by rw [h2]
        have hsum_coeff : (k + 1) + (n - k) = n + 1 := by omega
        have hsub_succ : n + 1 - (k + 1) = n - k := Nat.succ_sub_succ n k
        rw [hsub_succ, binom, Nat.add_mul, hstep1, hstep2, ← Nat.add_mul, hsum_coeff, fact]

theorem fact_mul_lt_fact_add {a b : Nat} (ha : 1 ≤ a) (hb : 1 ≤ b) :
    fact a * fact b < fact (a + b) := by
  induction b with
  | zero => omega
  | succ b' ih =>
    by_cases hb0 : b' = 0
    · subst hb0
      have h1 : fact 1 = 1 := by decide
      rw [h1, Nat.mul_one, fact]
      calc fact a = 1 * fact a := (Nat.one_mul _).symm
        _ < (a + 1) * fact a := Nat.mul_lt_mul_of_pos_right (by omega) (fact_pos a)
    · have ih' := ih (by omega)
      have hadd : a + (b' + 1) = (a + b') + 1 := by omega
      rw [hadd, fact, fact]
      calc fact a * ((b' + 1) * fact b')
          = (b' + 1) * (fact a * fact b') := by rw [Nat.mul_left_comm]
        _ < (b' + 1) * fact (a + b') := Nat.mul_lt_mul_of_pos_left ih' (by omega)
        _ ≤ (a + b' + 1) * fact (a + b') := Nat.mul_le_mul_right _ (by omega)

theorem binom_ge_two {a b : Nat} (ha : 1 ≤ a) (hb : 1 ≤ b) : 2 ≤ binom (a + b) a := by
  have hmul := binom_mul_fact (a + b) a (by omega)
  have hsub : a + b - a = b := by omega
  rw [hsub] at hmul
  have hlt := fact_mul_lt_fact_add ha hb
  apply Nat.le_of_not_lt
  intro hlt2
  have hle1 : binom (a + b) a ≤ 1 := by omega
  have : binom (a + b) a * (fact a * fact b) ≤ 1 * (fact a * fact b) :=
    Nat.mul_le_mul_right _ hle1
  rw [hmul, Nat.one_mul] at this
  omega

/-- Product of factorials of equivalence-class sizes: `prod_j m_j!`. -/
def multinomProd : List Nat → Nat
  | [] => 1
  | m :: ms => fact m * multinomProd ms

theorem multinomProd_pos : ∀ ms, 0 < multinomProd ms
  | [] => by decide
  | m :: ms => Nat.mul_pos (fact_pos m) (multinomProd_pos ms)

/-- Exact multinomial divisibility: `(prod_j m_j!) | (sum_j m_j)!`. -/
theorem multinom_dvd : ∀ ms, multinomProd ms ∣ fact (listSumNat ms)
  | [] => ⟨1, by decide⟩
  | m :: ms => by
    obtain ⟨q, hq⟩ := multinom_dvd ms
    have hb := binom_mul_fact (m + listSumNat ms) m (by omega)
    have hsub : m + listSumNat ms - m = listSumNat ms := by omega
    rw [hsub] at hb
    refine ⟨binom (m + listSumNat ms) m * q, ?_⟩
    simp only [listSumNat, multinomProd]
    rw [← hb, hq]
    calc binom (m + listSumNat ms) m * (fact m * (multinomProd ms * q))
        = (fact m * multinomProd ms) * (binom (m + listSumNat ms) m * q) := by
          have h1 : fact m * (multinomProd ms * q) = (fact m * multinomProd ms) * q :=
            (Nat.mul_assoc _ _ _).symm
          rw [h1, Nat.mul_left_comm, Nat.mul_assoc]

/-- Number of distinguishable partial orders for equivalence classes of sizes `ms` (Eq. 2.3):
    `M! / prod_j m_j!`. -/
def partialOrderCount (ms : List Nat) : Nat :=
  fact (listSumNat ms) / multinomProd ms

theorem partial_order_mul_eq (ms : List Nat) :
    partialOrderCount ms * multinomProd ms = fact (listSumNat ms) :=
  Nat.div_mul_cancel (multinom_dvd ms)

theorem partial_order_pos (ms : List Nat) : 1 ≤ partialOrderCount ms := by
  have hmul := partial_order_mul_eq ms
  have hpos := fact_pos (listSumNat ms)
  cases Nat.eq_zero_or_pos (partialOrderCount ms) with
  | inl h0 =>
    rw [h0, Nat.zero_mul] at hmul
    omega
  | inr hp => omega

/-- Partial order never requires more distinctions than total order: `M! / prod m_j! <= M!`. -/
theorem partial_order_le_total (ms : List Nat) :
    partialOrderCount ms ≤ fact (listSumNat ms) :=
  Nat.div_le_self _ _

/-- Merging two non-empty equivalence classes of sizes `a, b >= 1` strictly divides the
    number of distinguishable partial orders by `binom (a + b) a >= 2`. -/
theorem partial_order_coarsen (a b : Nat) (rest : List Nat) (ha : 1 ≤ a) (hb : 1 ≤ b) :
    partialOrderCount (a :: b :: rest) =
      binom (a + b) a * partialOrderCount ((a + b) :: rest) ∧
    2 * partialOrderCount ((a + b) :: rest) ≤ partialOrderCount (a :: b :: rest) := by
  have hsum : listSumNat (a :: b :: rest) = listSumNat ((a + b) :: rest) := by
    simp [listSumNat, Nat.add_assoc]
  have h1 := partial_order_mul_eq (a :: b :: rest)
  have h2 := partial_order_mul_eq ((a + b) :: rest)
  have hb_eq := binom_mul_fact (a + b) a (by omega)
  have hsub : a + b - a = b := by omega
  rw [hsub] at hb_eq
  have hprod : multinomProd ((a + b) :: rest) =
      binom (a + b) a * multinomProd (a :: b :: rest) := by
    simp only [multinomProd]
    rw [← hb_eq, Nat.mul_assoc (binom (a + b) a), Nat.mul_assoc (fact a)]
  have heq_mul : partialOrderCount (a :: b :: rest) * multinomProd (a :: b :: rest) =
      (binom (a + b) a * partialOrderCount ((a + b) :: rest)) * multinomProd (a :: b :: rest) := by
    rw [h1, hsum, ← h2, hprod]
    rw [Nat.mul_left_comm (partialOrderCount ((a + b) :: rest)), Nat.mul_assoc]
  have heq : partialOrderCount (a :: b :: rest) =
      binom (a + b) a * partialOrderCount ((a + b) :: rest) :=
    Nat.eq_of_mul_eq_mul_right (multinomProd_pos _) heq_mul
  refine ⟨heq, ?_⟩
  rw [heq]
  exact Nat.mul_le_mul_right _ (binom_ge_two ha hb)


/-! ## Section 2: Sub-Landauer Regime, Order-Blindness, and Multi-Mode Integration (Sec. 2.1–2.4) -/

/-- Eq. 2.1: When measurement energy is strictly below the Landauer threshold E_L = k_B T ln 2,
    the information bound I_max = E_meas / E_L is strictly less than 1 bit. -/
theorem sub_landauer_lt_one_bit (E_meas E_L : Rat) (hL : 0 < E_L) (hsub : E_meas < E_L) :
    E_meas / E_L < 1 := by
  have hinv : 0 < E_L⁻¹ := Rat.inv_pos.mpr hL
  have hlt : E_meas * E_L⁻¹ < E_L * E_L⁻¹ := Rat.mul_lt_mul_of_pos_right hsub hinv
  have h1 : E_L * E_L⁻¹ = 1 := Rat.mul_inv_cancel E_L (by grind)
  rw [Rat.div_def]
  grind

/-- A readout is order-blind if permuting the input event sequence never changes its output
    (counting shadow of Sec. 2.2: amplitude/population-sum detection cannot resolve order). -/
def OrderBlind {α β : Type} (readout : List α → β) : Prop :=
  ∀ l₁ l₂, l₁.Perm l₂ → readout l₁ = readout l₂

/-- Summing amplitudes across events is order-blind. -/
theorem sum_readout_order_blind : OrderBlind listSum := by
  intro l₁ l₂ hp
  induction hp with
  | nil => rfl
  | cons x _ ih => simp [listSum, ih]
  | swap x y l => simp [listSum]; grind
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- Any order-blind readout collapses all M! permutations of M distinct events to one output. -/
theorem order_blind_collapses_all_orders {α β : Type} (readout : List α → β)
    (hblind : OrderBlind readout) (events : List α) :
    ∀ p ∈ perms events, readout p = readout events := by
  intro p hp
  exact hblind p events (mem_perms_perm events p hp)

/-- No decoder from an order-blind readout can recover temporal order whenever M >= 2. -/
theorem order_blind_no_order_decoder {α β : Type} (readout : List α → β)
    (hblind : OrderBlind readout) (a b : α) (hab : a ≠ b) :
    ¬ ∃ dec : β → List α, ∀ l, dec (readout l) = l := by
  rintro ⟨dec, hdec⟩
  have hperm : [a, b].Perm [b, a] := List.Perm.swap b a []
  have hEq : readout [a, b] = readout [b, a] := hblind [a, b] [b, a] hperm
  have h1 := hdec [a, b]
  have h2 := hdec [b, a]
  rw [hEq] at h1
  rw [h1] at h2
  injection h2 with hba _
  exact hab hba

/-- Sec. 2.3 (Eq. 2.4): Even when per-channel signal energy E_signal is sub-Landauer
    (0 < E_signal < E_L), integrating over sufficiently many effective modes N_eff
    reaches or exceeds the Landauer threshold E_L. -/
theorem sub_landauer_integration_reaches_threshold (E_signal E_L : Rat)
    (hsig : 0 < E_signal) (_hL : 0 < E_L) :
    ∃ N_eff : Nat, E_L ≤ (N_eff : Rat) * E_signal := by
  obtain ⟨N, hN⟩ := rat_exists_nat_ge (E_L / E_signal)
  refine ⟨N, ?_⟩
  have hmul := Rat.mul_le_mul_of_nonneg_right hN (Rat.le_of_lt hsig)
  have hcancel : (E_L / E_signal) * E_signal = E_L := Rat.div_mul_cancel (by grind)
  grind

/-- Concrete neural integration example (Sec. 2.3): D_eff = 1000 modes with
    E_signal = (1/1000) * E_L yields E_total = E_L. -/
theorem neural_example_threshold (E_L : Rat) :
    (1000 : Rat) * (E_L / 1000) = E_L := by
  grind


/-! ## Section 3: The Projection Bound (Theorem 3.1, Eqs. 0.1, 1.2, 3.2–3.4, Sec. 3.1 & 6.7) -/

/-- Abstract logarithm specification on positive rationals (passed as a hypothesis,
    NOT a Lean declaration). Captures the three algebraic/analytic laws of `ln` needed
    for Theorem 3.1 and Gibbs' inequality. Existence of real `ln` requires real analysis. -/
structure LogModel where
  ln : Rat → Rat
  ln_one : ln 1 = 0
  ln_mul : ∀ x y, 0 < x → 0 < y → ln (x * y) = ln x + ln y
  ln_le_sub_one : ∀ x, 0 < x → ln x ≤ x - 1

theorem LogModel.ln_inv (L : LogModel) (x : Rat) (hx : 0 < x) :
    L.ln (1 / x) = - L.ln x := by
  have hinv : 0 < 1 / x := rat_div_pos (by grind) hx
  have h1 : x * (1 / x) = 1 := by
    rw [Rat.div_def, Rat.one_mul, Rat.mul_inv_cancel x (by grind)]
  have hmul := L.ln_mul x (1 / x) hx hinv
  rw [h1, L.ln_one] at hmul
  grind

theorem LogModel.ln_div (L : LogModel) (x y : Rat) (hx : 0 < x) (hy : 0 < y) :
    L.ln (x / y) = L.ln x - L.ln y := by
  have hinv : 0 < 1 / y := rat_div_pos (by grind) hy
  have hdiv : x / y = x * (1 / y) := by grind
  rw [hdiv, L.ln_mul x (1 / y) hx hinv, L.ln_inv y hy]
  grind

theorem LogModel.ln_pow (L : LogModel) (x : Rat) (hx : 0 < x) :
    ∀ n : Nat, L.ln (x ^ n) = (n : Rat) * L.ln x
  | 0 => by simp [L.ln_one]
  | n + 1 => by
    have hpow_pos : ∀ k : Nat, 0 < x ^ k := by
      intro k
      induction k with
      | zero => grind
      | succ k ih =>
        rw [Rat.pow_succ]
        exact Rat.mul_pos ih hx
    rw [Rat.pow_succ, L.ln_mul (x ^ n) x (hpow_pos n) hx, L.ln_pow x hx n]
    grind

theorem LogModel.ln_nonneg_of_ge_one (L : LogModel) (x : Rat) (hx : 1 ≤ x) :
    0 ≤ L.ln x := by
  have hx_pos : 0 < x := by grind
  have hinv_pos : 0 < 1 / x := rat_div_pos (by grind) hx_pos
  have hle := L.ln_le_sub_one (1 / x) hinv_pos
  rw [L.ln_inv x hx_pos] at hle
  have hinv_le1 : 1 / x ≤ 1 := by
    have h1 : (1 / x) * x = 1 := Rat.div_mul_cancel (by grind)
    by_cases hc : 1 / x ≤ 1
    · exact hc
    · have hgt : 0 < (1 / x - 1) * x := Rat.mul_pos (by grind) hx_pos
      grind
  grind

/-- A valid discrete probability distribution on its support of N = p.length cells. -/
def ValidDist (p : List Rat) : Prop :=
  0 < p.length ∧ (∀ x ∈ p, 0 < x) ∧ listSum p = 1

/-- Uniform distribution over N cells (for N >= 1). -/
def uniformDist (N : Nat) : List Rat :=
  List.replicate N ((1 : Rat) / (N : Rat))

theorem valid_uniformDist (N : Nat) (hN : 0 < N) : ValidDist (uniformDist N) := by
  refine ⟨by simp [uniformDist, hN], ?_, ?_⟩
  · intro x hx
    simp only [uniformDist, List.mem_replicate] at hx
    rcases hx with ⟨_, rfl⟩
    exact rat_div_pos (by grind) (rat_natCast_pos hN)
  · simp only [uniformDist, listSum_map_const]
    have hNr : (N : Rat) ≠ 0 := rat_natCast_ne_zero hN
    rw [Rat.div_def, Rat.one_mul, Rat.mul_inv_cancel _ hNr]

/-- Shannon entropy (in nats) of a discrete distribution under `LogModel`: `H(p) = -sum_i p_i ln p_i`. -/
def shannonEntropy (L : LogModel) (p : List Rat) : Rat :=
  - listSum (p.map (fun x => x * L.ln x))

/-- KL divergence `KL(p || U)` against uniform `U` on `N = p.length` cells:
    `sum_i p_i ln(p_i / (1/N)) = sum_i p_i ln(N * p_i)`. -/
def klUniform (L : LogModel) (p : List Rat) : Rat :=
  listSum (p.map (fun x => x * L.ln ((p.length : Rat) * x)))

/-- Step 1 of Theorem 3.1: `H(p) = ln N - KL(p || U)`. -/
theorem entropy_eq_log_sub_kl (L : LogModel) (p : List Rat) (hp : ValidDist p) :
    shannonEntropy L p = L.ln (p.length : Rat) - klUniform L p := by
  obtain ⟨hlen, hpos, hsum⟩ := hp
  have hN : (0 : Rat) < (p.length : Rat) := rat_natCast_pos hlen
  have hsplit : ∀ xs : List Rat, (∀ x ∈ xs, 0 < x) →
      listSum (xs.map (fun x => x * L.ln ((p.length : Rat) * x))) =
      listSum xs * L.ln (p.length : Rat) + listSum (xs.map (fun x => x * L.ln x)) := by
    intro xs hxs
    induction xs with
    | nil => simp [listSum]; grind
    | cons x xs ih =>
      simp only [List.map_cons, listSum]
      have hx : 0 < x := hxs x (by simp)
      have hrest := ih (fun y hy => hxs y (by simp [hy]))
      rw [L.ln_mul (p.length : Rat) x hN hx, hrest]
      grind
  unfold shannonEntropy klUniform
  rw [hsplit p hpos, hsum]
  grind

/-- Gibbs' inequality for uniform reference: `KL(p || U) >= 0` for every valid distribution `p`.
    Proved directly from `ln(u) <= u - 1` applied to `u = 1 / (N * p_i)`. -/
theorem kl_uniform_nonneg (L : LogModel) (p : List Rat) (hp : ValidDist p) :
    0 ≤ klUniform L p := by
  obtain ⟨hlen, hpos, hsum⟩ := hp
  have hN : (0 : Rat) < (p.length : Rat) := rat_natCast_pos hlen
  have hN_ne : (p.length : Rat) ≠ 0 := rat_natCast_ne_zero hlen
  have hterm : ∀ x ∈ p, x * L.ln (1 / ((p.length : Rat) * x)) ≤ (1 : Rat) / (p.length : Rat) - x := by
    intro x hx
    have hx_pos : 0 < x := hpos x hx
    have hNx : 0 < (p.length : Rat) * x := Rat.mul_pos hN hx_pos
    have hinv_pos : 0 < 1 / ((p.length : Rat) * x) := rat_div_pos (by grind) hNx
    have hln := L.ln_le_sub_one (1 / ((p.length : Rat) * x)) hinv_pos
    have hmul := Rat.mul_le_mul_of_nonneg_left hln (Rat.le_of_lt hx_pos)
    have hsimp : x * (1 / ((p.length : Rat) * x) - 1) = (1 : Rat) / (p.length : Rat) - x := by
      have hNx_ne : (p.length : Rat) * x ≠ 0 := by grind
      have h1 : (1 / ((p.length : Rat) * x)) * ((p.length : Rat) * x) = 1 :=
        Rat.div_mul_cancel hNx_ne
      have h3 : (1 / (p.length : Rat)) * (p.length : Rat) = 1 := Rat.div_mul_cancel hN_ne
      have h4 : (x * (1 / ((p.length : Rat) * x)) - 1 / (p.length : Rat)) * (p.length : Rat) = 0 := by
        grind
      cases Rat.mul_eq_zero.mp h4 with
      | inl h => grind
      | inr h => exact absurd h hN_ne
    grind
  have hneg_kl : listSum (p.map (fun x => x * L.ln (1 / ((p.length : Rat) * x)))) = - klUniform L p := by
    have aux : ∀ xs : List Rat, (∀ x ∈ xs, 0 < x) →
        listSum (xs.map (fun x => x * L.ln (1 / ((p.length : Rat) * x)))) =
        - listSum (xs.map (fun x => x * L.ln ((p.length : Rat) * x))) := by
      intro xs hxs
      induction xs with
      | nil => simp [listSum]
      | cons x xs ih =>
        simp only [List.map_cons, listSum]
        have hx : 0 < x := hxs x (by simp)
        have hNx : 0 < (p.length : Rat) * x := Rat.mul_pos hN hx
        rw [L.ln_inv _ hNx, ih (fun y hy => hxs y (by simp [hy]))]
        grind
    exact aux p hpos
  have hbound := listSum_le_of_pointwise
    (fun x => x * L.ln (1 / ((p.length : Rat) * x)))
    (fun x => (1 : Rat) / (p.length : Rat) - x) p hterm
  have hrhs : listSum (p.map (fun x => (1 : Rat) / (p.length : Rat) - x)) = 0 := by
    rw [listSum_sub_map]
    have hconst : p.map (fun _ => (1 : Rat) / (p.length : Rat)) =
        List.replicate p.length ((1 : Rat) / (p.length : Rat)) := by
      apply List.ext_getElem <;> simp
    have hid : p.map (fun x => x) = p := List.map_id p
    rw [hconst, listSum_map_const, hid, hsum]
    rw [Rat.div_def, Rat.one_mul, Rat.mul_inv_cancel _ hN_ne]
    grind
  rw [hneg_kl, hrhs] at hbound
  grind

/-- Uniform distribution has zero KL divergence from uniform. -/
theorem kl_uniform_zero_of_uniform (L : LogModel) (N : Nat) (hN : 0 < N) :
    klUniform L (uniformDist N) = 0 := by
  unfold klUniform uniformDist
  have hlen : (List.replicate N ((1 : Rat) / (N : Rat))).length = N := List.length_replicate
  rw [hlen]
  have hN_ne : (N : Rat) ≠ 0 := rat_natCast_ne_zero hN
  have hmap : (List.replicate N ((1 : Rat) / (N : Rat))).map
      (fun x => x * L.ln ((N : Rat) * x)) = List.replicate N 0 := by
    apply List.ext_getElem
    · simp
    · intro i hi1 hi2
      simp only [List.getElem_map, List.getElem_replicate]
      rw [Rat.div_def, Rat.one_mul, Rat.mul_inv_cancel _ hN_ne, L.ln_one]
      grind
  rw [hmap, listSum_map_const]
  grind

/-- Maximum entropy bound: `H(p) <= ln N` for any distribution on `N` cells. -/
theorem shannon_le_log_support (L : LogModel) (p : List Rat) (hp : ValidDist p) :
    shannonEntropy L p ≤ L.ln (p.length : Rat) := by
  rw [entropy_eq_log_sub_kl L p hp]
  have hkl := kl_uniform_nonneg L p hp
  grind

/-- Theorem 3.1 (Master Projection Bound, Eq. 3.2 / Eq. 0.1):
    Given coarse-grained entropy `S = k_B H(p)`, second-law inequality
    `dS_env >= -(S_post - S_pre)`, and `E_collapse = T_eff * dS_env`,
    `E_collapse >= k_B T_eff (ln(N_pre / N_post) - KL(p_pre || U_pre) + KL(p_post || U_post))`. -/
theorem projection_bound_master (L : LogModel)
    (kB Teff dS_env E_collapse : Rat)
    (_hkB : 0 < kB) (hT : 0 < Teff)
    (p_pre p_post : List Rat)
    (hpre : ValidDist p_pre) (hpost : ValidDist p_post)
    (h2nd : -(kB * shannonEntropy L p_post - kB * shannonEntropy L p_pre) ≤ dS_env)
    (hheat : E_collapse = Teff * dS_env) :
    kB * Teff * (L.ln ((p_pre.length : Rat) / (p_post.length : Rat))
      - klUniform L p_pre + klUniform L p_post) ≤ E_collapse := by
  have hNpre : (0 : Rat) < (p_pre.length : Rat) := rat_natCast_pos hpre.1
  have hNpost : (0 : Rat) < (p_post.length : Rat) := rat_natCast_pos hpost.1
  rw [L.ln_div _ _ hNpre hNpost]
  have hSpre := entropy_eq_log_sub_kl L p_pre hpre
  have hSpost := entropy_eq_log_sub_kl L p_post hpost
  rw [hSpre, hSpost] at h2nd
  have hmul := Rat.mul_le_mul_of_nonneg_left h2nd (Rat.le_of_lt hT)
  rw [← hheat] at hmul
  grind

/-- Theorem 3.1 typical-set reduction (Eq. 1.2 / Eq. 3.3):
    When both pre- and post-collapse distributions are uniform, KL terms vanish and
    `E_collapse >= k_B T_eff ln(N_pre / N_post)`. -/
theorem projection_bound_typical_set (L : LogModel)
    (kB Teff dS_env E_collapse : Rat) (N_pre N_post : Nat)
    (hkB : 0 < kB) (hT : 0 < Teff) (hpre : 0 < N_pre) (hpost : 0 < N_post)
    (h2nd : -(kB * shannonEntropy L (uniformDist N_post) -
              kB * shannonEntropy L (uniformDist N_pre)) ≤ dS_env)
    (hheat : E_collapse = Teff * dS_env) :
    kB * Teff * L.ln ((N_pre : Rat) / (N_post : Rat)) ≤ E_collapse := by
  have hm := projection_bound_master L kB Teff dS_env E_collapse hkB hT
    (uniformDist N_pre) (uniformDist N_post)
    (valid_uniformDist N_pre hpre) (valid_uniformDist N_post hpost) h2nd hheat
  have hk1 := kl_uniform_zero_of_uniform L N_pre hpre
  have hk2 := kl_uniform_zero_of_uniform L N_post hpost
  rw [hk1, hk2] at hm
  simp only [uniformDist, List.length_replicate] at hm
  grind

/-- Classical Landauer limit (Sec. 3.3): binary collapse N_pre = 2 -> N_post = 1
    under uniform occupancy recovers `E_collapse >= k_B T_eff ln 2`. -/
theorem projection_bound_classical_landauer (L : LogModel)
    (kB Teff dS_env E_collapse : Rat)
    (hkB : 0 < kB) (hT : 0 < Teff)
    (h2nd : -(kB * shannonEntropy L (uniformDist 1) -
              kB * shannonEntropy L (uniformDist 2)) ≤ dS_env)
    (hheat : E_collapse = Teff * dS_env) :
    kB * Teff * L.ln 2 ≤ E_collapse := by
  have h := projection_bound_typical_set L kB Teff dS_env E_collapse 2 1 hkB hT
    (by decide) (by decide) h2nd hheat
  have h21 : ((2 : Nat) : Rat) / ((1 : Nat) : Rat) = 2 := by grind
  rw [h21] at h
  exact h

/-- Power-law covering reduction (Eq. 3.4):
    For `N_pre = (L/eps)^D_eff` and `N_post = (L/eps)^D'`,
    `ln(N_pre / N_post) = (D_eff - D') * ln(L/eps)`. -/
theorem projection_bound_power_law (L : LogModel) (ratio : Rat) (D_eff D_prime : Nat)
    (hr : 0 < ratio) :
    L.ln (ratio ^ D_eff / ratio ^ D_prime) =
      ((D_eff : Rat) - (D_prime : Rat)) * L.ln ratio := by
  have hpow_pos : ∀ k : Nat, 0 < ratio ^ k := by
    intro k; induction k with
    | zero => grind
    | succ k ih => rw [Rat.pow_succ]; exact Rat.mul_pos ih hr
  rw [L.ln_div _ _ (hpow_pos D_eff) (hpow_pos D_prime),
      L.ln_pow ratio hr D_eff, L.ln_pow ratio hr D_prime]
  grind

/-- Monotonicity of KL terms in the Projection Bound (Sec. 3.1):
    Larger pre-collapse non-uniformity lowers the bound; larger post-collapse specificity
    raises the bound. -/
theorem projection_bound_kl_monotonicity (kB Teff geom kl_pre₁ kl_pre₂ kl_post₁ kl_post₂ : Rat)
    (hkB : 0 < kB) (hT : 0 < Teff)
    (hpre : kl_pre₁ ≤ kl_pre₂) (hpost : kl_post₁ ≤ kl_post₂) :
    kB * Teff * (geom - kl_pre₂ + kl_post₁) ≤ kB * Teff * (geom - kl_pre₁ + kl_post₂) := by
  have hkT : 0 < kB * Teff := Rat.mul_pos hkB hT
  have hdiff : 0 ≤ (geom - kl_pre₁ + kl_post₂) - (geom - kl_pre₂ + kl_post₁) := by grind
  have := Rat.mul_nonneg (Rat.le_of_lt hkT) hdiff
  grind

/-- Refutation of Sec. 6.7 ("Typical-set reduction is conservative; KL terms tighten
    bounds for non-uniform distributions"):
    Whenever `KL_pre > KL_post`, the full Projection Bound is STRICTLY LOWER than the
    typical-set bound `k_B T_eff ln(N_pre / N_post)`. Thus typical-set reduction is NOT
    conservative in general. -/
theorem typical_set_not_always_conservative (kB Teff geom kl_pre kl_post : Rat)
    (hkB : 0 < kB) (hT : 0 < Teff) (hkl : kl_post < kl_pre) :
    kB * Teff * (geom - kl_pre + kl_post) < kB * Teff * geom := by
  have hkT : 0 < kB * Teff := Rat.mul_pos hkB hT
  have hdiff : 0 < geom - (geom - kl_pre + kl_post) := by grind
  have := Rat.mul_pos hkT hdiff
  grind

/-- Concrete strictly-concave witness for `typical_set_not_always_conservative`:
    For `p_pre = [3/4, 1/4]` collapsing to `p_post = [1]`, under any strictly concave
    `LogModel` (`ln x < x - 1` for `x ≠ 1`), `KL(p_pre || U_pre) > 0 = KL(p_post || U_post)`. -/
theorem binary_biased_kl_pos (L : LogModel)
    (hstrict : ∀ x, 0 < x → x ≠ 1 → L.ln x < x - 1) :
    0 < klUniform L [3 / 4, 1 / 4] := by
  have h1 : L.ln (2 / 3) < (2 / 3 : Rat) - 1 := hstrict (2 / 3) (by grind) (by grind)
  have h2 : L.ln 2 < (2 : Rat) - 1 := hstrict 2 (by grind) (by grind)
  have hinv1 : L.ln (2 / 3) = - L.ln (3 / 2) := by
    have : (2 / 3 : Rat) = 1 / (3 / 2) := by grind
    rw [this, L.ln_inv (3 / 2) (by grind)]
  have hinv2 : L.ln 2 = - L.ln (1 / 2) := by
    have h := L.ln_inv (1 / 2) (by grind)
    have h2eq : (1 : Rat) / (1 / 2) = 2 := by grind
    rw [h2eq] at h
    exact h
  have hkl : klUniform L [3 / 4, 1 / 4] =
      (3 / 4 : Rat) * L.ln (3 / 2) + (1 / 4 : Rat) * L.ln (1 / 2) := by
    simp only [klUniform, List.length_cons, List.length_nil, List.map_cons, List.map_nil, listSum]
    have ha : ((2 : Nat) : Rat) * (3 / 4 : Rat) = 3 / 2 := by grind
    have hb : ((2 : Nat) : Rat) * (1 / 4 : Rat) = 1 / 2 := by grind
    rw [ha, hb]
    grind
  rw [hkl]
  grind

/-- End-to-end witness refuting Sec. 6.7: for `p_pre = [3/4, 1/4]` collapsing to
    `p_post = [1]`, the full Projection Bound is strictly smaller than the typical-set
    bound `k_B T_eff ln 2`. -/
theorem typical_set_overestimates_biased_binary (L : LogModel)
    (hstrict : ∀ x, 0 < x → x ≠ 1 → L.ln x < x - 1)
    (kB Teff : Rat) (hkB : 0 < kB) (hT : 0 < Teff) :
    kB * Teff * (L.ln ((2 : Nat) / (1 : Nat))
      - klUniform L [3 / 4, 1 / 4] + klUniform L (uniformDist 1)) <
    kB * Teff * L.ln ((2 : Nat) / (1 : Nat)) := by
  have hkl_pos := binary_biased_kl_pos L hstrict
  have hkl_post : klUniform L (uniformDist 1) = 0 := kl_uniform_zero_of_uniform L 1 (by decide)
  rw [hkl_post]
  exact typical_set_not_always_conservative kB Teff (L.ln ((2 : Nat) / (1 : Nat)))
    (klUniform L [3 / 4, 1 / 4]) 0 hkB hT hkl_pos


/-! ## Section 4: Path Degeneracy Scaling, Indeterminacy, and Exponential vs. Linear Gap -/

/-- Discrete combinatorial shadow of path degeneracy (Eqs. 1.3, 4.2, 4.3):
    `n` independent timing coordinates with `q` bins each yield `q^n` trajectories. -/
def timingAssignments (q n : Nat) : Nat := q ^ n

/-- When each coarse bin subdivides into `r = dt_coarse / dt_fine` fine bins
    (`q_fine = r * q_coarse`), the fine-to-coarse trajectory ratio is exactly `r^n`
    (independent of `q_coarse`, matching cancellation of `tau_c` in Eq. 4.3). -/
theorem refinement_ratio_exact (r q_coarse n : Nat) :
    timingAssignments (r * q_coarse) n = r ^ n * timingAssignments q_coarse n := by
  unfold timingAssignments
  exact Nat.mul_pow r q_coarse n

/-- Logarithmic degeneracy scaling: `ln(r^n) = n * ln r`, linear in effective
    independent dimensions `n` and logarithmic in refinement ratio `r`. -/
theorem degeneracy_log_scaling (L : LogModel) (r : Rat) (n : Nat) (hr : 0 < r) :
    L.ln (r ^ n) = (n : Rat) * L.ln r :=
  L.ln_pow r hr n

/-- Monotonicity of log-degeneracy `(D / kappa) * ln r` in `D` (Appendix A.3). -/
theorem degeneracy_monotone_in_dim (D₁ D₂ kappa ln_r : Rat)
    (hk : 0 < kappa) (hlr : 0 ≤ ln_r) (hD : D₁ ≤ D₂) :
    (D₁ / kappa) * ln_r ≤ (D₂ / kappa) * ln_r := by
  have hinv : 0 < kappa⁻¹ := Rat.inv_pos.mpr hk
  have h1 : D₁ / kappa ≤ D₂ / kappa := by
    rw [Rat.div_def, Rat.div_def]
    exact Rat.mul_le_mul_of_nonneg_right hD (Rat.le_of_lt hinv)
  exact Rat.mul_le_mul_of_nonneg_right h1 hlr

/-- Antitonicity of log-degeneracy `(D / kappa) * ln r` in `kappa` (Appendix A.3). -/
theorem degeneracy_antitone_in_kappa (D kappa₁ kappa₂ ln_r : Rat)
    (hD : 0 ≤ D) (hk1 : 0 < kappa₁) (hk12 : kappa₁ ≤ kappa₂) (hlr : 0 ≤ ln_r) :
    (D / kappa₂) * ln_r ≤ (D / kappa₁) * ln_r := by
  have hk2 : 0 < kappa₂ := by grind
  have hinv_le : kappa₂⁻¹ ≤ kappa₁⁻¹ := by
    have h1 : kappa₁ * kappa₁⁻¹ = 1 := Rat.mul_inv_cancel kappa₁ (by grind)
    have h2 : kappa₂ * kappa₂⁻¹ = 1 := Rat.mul_inv_cancel kappa₂ (by grind)
    have hprod_pos : 0 < kappa₁ * kappa₂ := Rat.mul_pos hk1 hk2
    by_cases hc : kappa₂⁻¹ ≤ kappa₁⁻¹
    · exact hc
    · have hgt : 0 < (kappa₂⁻¹ - kappa₁⁻¹) * (kappa₁ * kappa₂) :=
        Rat.mul_pos (by grind) hprod_pos
      have hexp : (kappa₂⁻¹ - kappa₁⁻¹) * (kappa₁ * kappa₂) = kappa₁ - kappa₂ := by
        calc (kappa₂⁻¹ - kappa₁⁻¹) * (kappa₁ * kappa₂)
            = kappa₁ * (kappa₂ * kappa₂⁻¹) - kappa₂ * (kappa₁ * kappa₁⁻¹) := by grind
          _ = kappa₁ * 1 - kappa₂ * 1 := by rw [h1, h2]
          _ = kappa₁ - kappa₂ := by grind
      grind
  have hdiv : D / kappa₂ ≤ D / kappa₁ := by
    rw [Rat.div_def, Rat.div_def]
    exact Rat.mul_le_mul_of_nonneg_left hinv_le hD
  exact Rat.mul_le_mul_of_nonneg_right hdiv hlr

/-- Path indeterminacy (Sec. 6.5): if a projection `pi : Gamma -> Y` is many-to-one
    (at least two distinct micro-trajectories map to the same macro-outcome), no decoder
    from the macro-outcome can recover the micro-trajectory. -/
theorem many_to_one_not_invertible {Γ Y : Type} (π : Γ → Y)
    (γ₁ γ₂ : Γ) (hne : γ₁ ≠ γ₂) (hcol : π γ₁ = π γ₂) :
    ¬ ∃ dec : Y → Γ, ∀ γ, dec (π γ) = γ := by
  rintro ⟨dec, hdec⟩
  have h1 := hdec γ₁
  have h2 := hdec γ₂
  rw [hcol] at h1
  exact hne (h1.symm.trans h2)

/-- State-space enumeration vs. indexing scaling (Sec. 1.2, Abstract, Sec. 7):
    With `b >= 2` states per coordinate, state-space size `b^D` strictly exceeds `D`
    (exponential in D), whereas indexing one of `2^D` states takes exactly `D` bits. -/
theorem state_space_gt_dim (b D : Nat) (hb : 2 ≤ b) : D < b ^ D := by
  induction D with
  | zero => simp
  | succ k ih =>
    rw [Nat.pow_succ]
    have h1 : k + 1 ≤ b ^ k := ih
    calc k + 1 < (k + 1) * 2 := by omega
      _ ≤ b ^ k * 2 := Nat.mul_le_mul_right 2 h1
      _ ≤ b ^ k * b := Nat.mul_le_mul_left (b ^ k) hb

theorem indexing_bits_linear (D B : Nat) : 2 ^ D ≤ 2 ^ B ↔ D ≤ B := by
  constructor
  · intro h
    apply Nat.le_of_not_lt
    intro hgt
    have hpow : 2 ^ B < 2 ^ D := Nat.pow_lt_pow_right (by decide) hgt
    omega
  · intro h
    exact Nat.pow_le_pow_right (by decide) h

/-- Deferred-projection bookkeeping advantage (Sec. 1.2, Appendix B.2):
    Recording `D` bits at each of `T_steps >= 1` timesteps costs `T_steps * D` bits,
    which exceeds single-collapse cost `D - D'` (strictly when `T_steps >= 2` or `D' >= 1`). -/
theorem deferred_projection_savings (T_steps D D' : Nat)
    (hT : 1 ≤ T_steps) (hD' : D' ≤ D) :
    D - D' ≤ T_steps * D ∧
    ((2 ≤ T_steps ∧ 1 ≤ D) ∨ 1 ≤ D' → D - D' < T_steps * D) := by
  constructor
  · have h1 : D ≤ T_steps * D := Nat.le_mul_of_pos_left D hT
    omega
  · intro hcase
    rcases hcase with ⟨hT2, hD1⟩ | hD'1
    · have : 2 * D ≤ T_steps * D := Nat.mul_le_mul_right D hT2
      omega
    · have : D ≤ T_steps * D := Nat.le_mul_of_pos_left D hT
      omega


/-! ## Section 5: Participation Ratio D_eff and Appendix C Audit -/

/-- Participation ratio `D_eff = (sum lambda_k)^2 / (sum lambda_k^2)` (Table 1, Appendix C). -/
def participationRatio (lam : List Rat) : Rat :=
  (listSum lam * listSum lam) / listSumSq lam

/-- Cauchy-Schwarz inequality in Rat: `(sum x_i)^2 <= n * sum (x_i^2)` for any list `xs`. -/
theorem cauchy_schwarz_sq (xs : List Rat) :
    listSum xs * listSum xs ≤ (xs.length : Rat) * listSumSq xs := by
  induction xs with
  | nil => simp [listSum, listSumSq]
  | cons x xs ih =>
    simp only [listSum, listSumSq, List.length_cons]
    have hdiff : ∀ (ys : List Rat),
        0 ≤ (ys.length : Rat) * (x * x) - 2 * x * listSum ys + listSumSq ys := by
      intro ys
      induction ys with
      | nil => simp [listSum, listSumSq]; grind
      | cons y ys ihy =>
        simp only [List.length_cons, listSum, listSumSq]
        have hsq := rat_sq_nonneg (x - y)
        grind
    have hd := hdiff xs
    grind

/-- For non-negative entries, `sum (x_i^2) <= (sum x_i)^2`. -/
theorem sum_sq_le_sq_sum (xs : List Rat) (h : ∀ x ∈ xs, (0 : Rat) ≤ x) :
    listSumSq xs ≤ listSum xs * listSum xs := by
  induction xs with
  | nil => simp [listSum, listSumSq]
  | cons x xs ih =>
    simp only [listSum, listSumSq]
    have hx : 0 ≤ x := h x (by simp)
    have hxs_nn : 0 ≤ listSum xs := listSum_nonneg xs (fun y hy => h y (by simp [hy]))
    have hcross : 0 ≤ x * listSum xs := Rat.mul_nonneg hx hxs_nn
    have hih := ih (fun y hy => h y (by simp [hy]))
    grind

/-- Bounds on the participation ratio: for any non-negative spectrum with positive
    squared-norm, `1 <= D_eff <= M` (where M = number of eigenvalues). -/
theorem pr_bounds (lam : List Rat)
    (hnn : ∀ x ∈ lam, (0 : Rat) ≤ x) (hpos : 0 < listSumSq lam) :
    1 ≤ participationRatio lam ∧ participationRatio lam ≤ (lam.length : Rat) := by
  unfold participationRatio
  have hinv : 0 < (listSumSq lam)⁻¹ := Rat.inv_pos.mpr hpos
  have hne : listSumSq lam ≠ 0 := by grind
  constructor
  · have h1 := sum_sq_le_sq_sum lam hnn
    have hmul := Rat.mul_le_mul_of_nonneg_right h1 (Rat.le_of_lt hinv)
    rw [Rat.div_def]
    have hcancel : listSumSq lam * (listSumSq lam)⁻¹ = 1 := Rat.mul_inv_cancel _ hne
    grind
  · have h2 := cauchy_schwarz_sq lam
    have hmul := Rat.mul_le_mul_of_nonneg_right h2 (Rat.le_of_lt hinv)
    rw [Rat.div_def]
    have hcancel : ((lam.length : Rat) * listSumSq lam) * (listSumSq lam)⁻¹ = (lam.length : Rat) := by
      rw [Rat.mul_assoc, Rat.mul_inv_cancel _ hne, Rat.mul_one]
    grind

/-- Rank-1 (synchronized) spectrum `[c, 0, ..., 0]` with `c > 0` has `D_eff = 1`. -/
theorem pr_rank_one (c : Rat) (zeros : Nat) (hc : 0 < c) :
    participationRatio (c :: List.replicate zeros 0) = 1 := by
  unfold participationRatio
  have hs : listSum (List.replicate zeros (0 : Rat)) = 0 := by
    rw [listSum_map_const]; grind
  have hsq : listSumSq (List.replicate zeros (0 : Rat)) = 0 := by
    clear hs
    induction zeros with
    | zero => simp [listSumSq]
    | succ k ih => simp [List.replicate_succ, listSumSq, ih]; grind
  simp only [listSum, listSumSq, hs, hsq]
  have hc2 : c * c ≠ 0 := by
    intro h; cases Rat.mul_eq_zero.mp h <;> grind
  have : (c + 0) * (c + 0) / (c * c + 0) = (c * c) / (c * c) := by grind
  rw [this, rat_div_self hc2]

/-- Isotropic (incoherent) spectrum `[c, ..., c]` of length `N >= 1` with `c > 0` has `D_eff = N`. -/
theorem pr_isotropic (c : Rat) (N : Nat) (hc : 0 < c) (hN : 0 < N) :
    participationRatio (List.replicate N c) = (N : Rat) := by
  unfold participationRatio
  have hs : listSum (List.replicate N c) = (N : Rat) * c := listSum_map_const N c
  have hsq : listSumSq (List.replicate N c) = (N : Rat) * (c * c) := by
    clear hs hN
    induction N with
    | zero => simp [listSumSq]
    | succ k ih =>
      simp only [List.replicate_succ, listSumSq, ih]
      grind
  rw [hs, hsq]
  have hN_ne : (N : Rat) ≠ 0 := rat_natCast_ne_zero hN
  have hden : (N : Rat) * (c * c) ≠ 0 := by
    intro h
    cases Rat.mul_eq_zero.mp h with
    | inl h1 => exact hN_ne h1
    | inr h2 => cases Rat.mul_eq_zero.mp h2 <;> grind
  have hnum : ((N : Rat) * c) * ((N : Rat) * c) = (N : Rat) * ((N : Rat) * (c * c)) := by grind
  rw [hnum, Rat.mul_div_cancel hden]

/-- Scale invariance of participation ratio (justifying trace normalization in Appendix C):
    multiplying all eigenvalues by `c != 0` leaves `D_eff` unchanged. -/
theorem pr_scale_invariant (c : Rat) (lam : List Rat) (hc : c ≠ 0) :
    participationRatio (lam.map (fun x => c * x)) = participationRatio lam := by
  unfold participationRatio
  rw [listSum_map_mul, listSumSq_map_mul]
  have hc2 : c * c ≠ 0 := by
    intro h; cases Rat.mul_eq_zero.mp h <;> exact hc ‹_›
  by_cases hs2 : listSumSq lam = 0
  · rw [hs2]
    have h0 : (c * c) * (0 : Rat) = 0 := by grind
    rw [h0]
    simp [Rat.div_def]
  · have hden : (c * c) * listSumSq lam ≠ 0 := by
      intro h; cases Rat.mul_eq_zero.mp h with
      | inl h1 => exact hc2 h1
      | inr h2 => exact hs2 h2
    have h1 := Rat.div_mul_cancel (a := (c * listSum lam) * (c * listSum lam)) hden
    have h2 := Rat.div_mul_cancel (a := listSum lam * listSum lam) hs2
    have hdiff : ((c * listSum lam) * (c * listSum lam) / ((c * c) * listSumSq lam) -
                  (listSum lam * listSum lam) / listSumSq lam) * ((c * c) * listSumSq lam) = 0 := by
      grind
    cases Rat.mul_eq_zero.mp hdiff with
    | inl h => grind
    | inr h => exact absurd h hden

/-! ### Appendix C Audit (1): Constant Phase-Offset Surrogate Leaves ISPC Identically Unchanged -/

/-- Complex numbers over `Rat` for exact phase-coherence algebra. -/
abbrev Cpx := Rat × Rat

def cAdd (z w : Cpx) : Cpx := (z.1 + w.1, z.2 + w.2)
def cMul (z w : Cpx) : Cpx := (z.1 * w.1 - z.2 * w.2, z.1 * w.2 + z.2 * w.1)
def cConj (z : Cpx) : Cpx := (z.1, -z.2)
def cNormSq (z : Cpx) : Rat := z.1 * z.1 + z.2 * z.2
def cScale (s : Rat) (z : Cpx) : Cpx := (s * z.1, s * z.2)

def cSum : List Cpx → Cpx
  | [] => (0, 0)
  | z :: zs => cAdd z (cSum zs)

theorem cNormSq_mul (z w : Cpx) : cNormSq (cMul z w) = cNormSq z * cNormSq w := by
  unfold cNormSq cMul
  grind

theorem cNormSq_conj (z : Cpx) : cNormSq (cConj z) = cNormSq z := by
  unfold cNormSq cConj
  grind

theorem cMul_cAdd_left (a z w : Cpx) : cMul a (cAdd z w) = cAdd (cMul a z) (cMul a w) := by
  unfold cMul cAdd
  apply Prod.ext <;> grind

theorem cSum_map_mul_left (a : Cpx) (zs : List Cpx) :
    cSum (zs.map (cMul a)) = cMul a (cSum zs) := by
  induction zs with
  | nil =>
    unfold cSum cMul
    apply Prod.ext <;> grind
  | cons z zs ih =>
    simp only [List.map_cons, cSum, ih]
    rw [← cMul_cAdd_left]

/-- Pairwise complex phase-coherence sum `sum_t z_i(t) * conj(z_j(t))`. -/
def coherenceSum (zi zj : List Cpx) : Cpx :=
  cSum (List.zipWith (fun a b => cMul a (cConj b)) zi zj)

/-- Appendix C bug #1 (`demon.tex` line 800):
    Applying a constant per-channel phase offset `z_i(t) ↦ u_i * z_i(t)` with `|u_i|^2 = 1`
    multiplies `C_{ij}` by `u_i * conj(u_j)`, leaving `|C_{ij}|^2` (and hence the ISPC matrix
    `W_{ij} = |C_{ij}|` and its spectrum) IDENTICALLY UNCHANGED. -/
theorem ispc_invariant_under_constant_phase_offset (ui uj : Cpx) (zi zj : List Cpx)
    (hui : cNormSq ui = 1) (huj : cNormSq uj = 1) :
    cNormSq (coherenceSum (zi.map (cMul ui)) (zj.map (cMul uj))) =
    cNormSq (coherenceSum zi zj) := by
  have hzip : List.zipWith (fun a b => cMul a (cConj b)) (zi.map (cMul ui)) (zj.map (cMul uj)) =
      (List.zipWith (fun a b => cMul a (cConj b)) zi zj).map (cMul (cMul ui (cConj uj))) := by
    induction zi generalizing zj with
    | nil => simp
    | cons a as ih =>
      cases zj with
      | nil => simp
      | cons b bs =>
        simp only [List.map_cons, List.zipWith_cons_cons, ih bs]
        congr 1
        unfold cMul cConj
        apply Prod.ext <;> grind
  unfold coherenceSum
  rw [hzip, cSum_map_mul_left, cNormSq_mul, cNormSq_mul, cNormSq_conj, hui, huj]
  grind

/-! ### Appendix C Audit (2): Inverted `kappa` Ratio (`demon.tex` line 802 vs. line 701) -/

/-- Appendix C bug #2 (`demon.tex` line 802 vs. Appendix A.2 line 701):
    When cross-channel correlations reduce dimensionality (`0 < D_data < D_sur`),
    Appendix C's formula `kappa_C = D_data / D_sur` is strictly `< 1` (contradicting its
    own stated constraint `kappa >= 1`), whereas Appendix A.2's reciprocal
    `kappa_A = D_sur / D_data` is strictly `> 1`. -/
theorem kappa_appendix_c_inverted (D_data D_sur : Rat)
    (hdata : 0 < D_data) (hcorr : D_data < D_sur) :
    D_data / D_sur < 1 ∧ 1 < D_sur / D_data := by
  have hsur : 0 < D_sur := by grind
  constructor
  · exact sub_landauer_lt_one_bit D_data D_sur hsur hcorr
  · have hinv : 0 < D_data⁻¹ := Rat.inv_pos.mpr hdata
    have hmul := Rat.mul_lt_mul_of_pos_right hcorr hinv
    have h1 : D_data * D_data⁻¹ = 1 := Rat.mul_inv_cancel D_data (by grind)
    rw [Rat.div_def]
    grind

/-! ### Appendix C Audit (3): Entrywise ISPC Matrix `W_ij = |C_ij|` Need Not Be PSD -/

/-- Explicit 4-channel, 2-sample unit-modulus phase signals on the rational unit circle.
    At t=0, all channels have phase (1, 0). At t=1, channel k has phase w_k = z_k^2 where
    z_0 = (1, 0), z_1 = (4/5, 3/5), z_2 = (0, 1), z_3 = (-3/5, 4/5). -/
def ispcWitnessChannel : Fin 4 → List Cpx
  | ⟨0, _⟩ => [(1, 0), (1, 0)]
  | ⟨1, _⟩ => [(1, 0), (7 / 25, 24 / 25)]
  | ⟨2, _⟩ => [(1, 0), (-1, 0)]
  | ⟨3, _⟩ => [(1, 0), (-7 / 25, -24 / 25)]

/-- Exact entrywise ISPC matrix `W_{ij} = |C_{ij}| = |coherenceSum / 2|` for the 4 channels. -/
def ispcWitnessW : Fin 4 → Fin 4 → Rat
  | ⟨0, _⟩, ⟨0, _⟩ => 1     | ⟨0, _⟩, ⟨1, _⟩ => 4 / 5 | ⟨0, _⟩, ⟨2, _⟩ => 0     | ⟨0, _⟩, ⟨3, _⟩ => 3 / 5
  | ⟨1, _⟩, ⟨0, _⟩ => 4 / 5 | ⟨1, _⟩, ⟨1, _⟩ => 1     | ⟨1, _⟩, ⟨2, _⟩ => 3 / 5 | ⟨1, _⟩, ⟨3, _⟩ => 0
  | ⟨2, _⟩, ⟨0, _⟩ => 0     | ⟨2, _⟩, ⟨1, _⟩ => 3 / 5 | ⟨2, _⟩, ⟨2, _⟩ => 1     | ⟨2, _⟩, ⟨3, _⟩ => 4 / 5
  | ⟨3, _⟩, ⟨0, _⟩ => 3 / 5 | ⟨3, _⟩, ⟨1, _⟩ => 0     | ⟨3, _⟩, ⟨2, _⟩ => 4 / 5 | ⟨3, _⟩, ⟨3, _⟩ => 1

/-- Every sample of every channel lies on the unit circle (`|z_k(t)|^2 = 1`). -/
theorem ispc_witness_unit_modulus :
    ∀ k : Fin 4, ∀ z ∈ ispcWitnessChannel k, cNormSq z = 1 := by
  rintro ⟨k, hk⟩ z hz
  match k, hk with
  | 0, _ => simp [ispcWitnessChannel, cNormSq] at hz ⊢; rcases hz with rfl | rfl <;> grind
  | 1, _ => simp [ispcWitnessChannel, cNormSq] at hz ⊢; rcases hz with rfl | rfl <;> grind
  | 2, _ => simp [ispcWitnessChannel, cNormSq] at hz ⊢; rcases hz with rfl | rfl <;> grind
  | 3, _ => simp [ispcWitnessChannel, cNormSq] at hz ⊢; rcases hz with rfl | rfl <;> grind

/-- Every entry `W_{ij}` is non-negative and equals `|C_{ij}|` (verified via `W_{ij}^2 = |C_{ij}|^2`). -/
theorem ispc_witness_matches_magnitudes :
    ∀ i j : Fin 4,
      0 ≤ ispcWitnessW i j ∧
      ispcWitnessW i j * ispcWitnessW i j =
        cNormSq (cScale (1 / 2) (coherenceSum (ispcWitnessChannel i) (ispcWitnessChannel j))) := by
  rintro ⟨i, hi⟩ ⟨j, hj⟩
  match i, hi, j, hj with
  | 0, _, 0, _ | 0, _, 1, _ | 0, _, 2, _ | 0, _, 3, _
  | 1, _, 0, _ | 1, _, 1, _ | 1, _, 2, _ | 1, _, 3, _
  | 2, _, 0, _ | 2, _, 1, _ | 2, _, 2, _ | 2, _, 3, _
  | 3, _, 0, _ | 3, _, 1, _ | 3, _, 2, _ | 3, _, 3, _ =>
    simp [ispcWitnessW, ispcWitnessChannel, coherenceSum, cSum, cAdd, cMul, cConj, cNormSq, cScale]
    grind

/-- Quadratic form `x^T W x` for `x = (1, -1, 1, -1)` is strictly negative (`-8/5 < 0`),
    proving that the entrywise ISPC matrix `W_ij = |C_ij|` is NOT positive semidefinite
    even though the complex coherence matrix `C_ij` is a Gram matrix (PSD). -/
def ispcWitnessVec : Fin 4 → Rat
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => -1
  | ⟨2, _⟩ => 1
  | ⟨3, _⟩ => -1

def quadForm4 (M : Fin 4 → Fin 4 → Rat) (x : Fin 4 → Rat) : Rat :=
  listSum ((List.finRange 4).flatMap (fun i =>
    (List.finRange 4).map (fun j => x i * M i j * x j)))

theorem ispc_matrix_not_psd :
    quadForm4 ispcWitnessW ispcWitnessVec = -8 / 5 ∧
    quadForm4 ispcWitnessW ispcWitnessVec < 0 := by
  simp [quadForm4, List.finRange, ispcWitnessW, ispcWitnessVec, listSum]
  grind

end TimingInaccessibility

/-! ## Axiom Audits -/

#print axioms TimingInaccessibility.fact_pos
#print axioms TimingInaccessibility.ten_factorial_exact
#print axioms TimingInaccessibility.ten_factorial_bit_bracket
#print axioms TimingInaccessibility.fact_le_pow
#print axioms TimingInaccessibility.pow_two_le_fact
#print axioms TimingInaccessibility.fact_gt_pow_two
#print axioms TimingInaccessibility.half_pow_le_fact
#print axioms TimingInaccessibility.binary_code_pigeonhole
#print axioms TimingInaccessibility.perms_length
#print axioms TimingInaccessibility.perms_nodup
#print axioms TimingInaccessibility.trb_total_order_bits
#print axioms TimingInaccessibility.binom_mul_fact
#print axioms TimingInaccessibility.binom_ge_two
#print axioms TimingInaccessibility.multinom_dvd
#print axioms TimingInaccessibility.partial_order_pos
#print axioms TimingInaccessibility.partial_order_le_total
#print axioms TimingInaccessibility.partial_order_coarsen
#print axioms TimingInaccessibility.sub_landauer_lt_one_bit
#print axioms TimingInaccessibility.sum_readout_order_blind
#print axioms TimingInaccessibility.order_blind_collapses_all_orders
#print axioms TimingInaccessibility.order_blind_no_order_decoder
#print axioms TimingInaccessibility.sub_landauer_integration_reaches_threshold
#print axioms TimingInaccessibility.neural_example_threshold
#print axioms TimingInaccessibility.LogModel.ln_inv
#print axioms TimingInaccessibility.LogModel.ln_div
#print axioms TimingInaccessibility.LogModel.ln_pow
#print axioms TimingInaccessibility.LogModel.ln_nonneg_of_ge_one
#print axioms TimingInaccessibility.valid_uniformDist
#print axioms TimingInaccessibility.entropy_eq_log_sub_kl
#print axioms TimingInaccessibility.kl_uniform_nonneg
#print axioms TimingInaccessibility.kl_uniform_zero_of_uniform
#print axioms TimingInaccessibility.shannon_le_log_support
#print axioms TimingInaccessibility.projection_bound_master
#print axioms TimingInaccessibility.projection_bound_typical_set
#print axioms TimingInaccessibility.projection_bound_classical_landauer
#print axioms TimingInaccessibility.projection_bound_power_law
#print axioms TimingInaccessibility.projection_bound_kl_monotonicity
#print axioms TimingInaccessibility.typical_set_not_always_conservative
#print axioms TimingInaccessibility.binary_biased_kl_pos
#print axioms TimingInaccessibility.typical_set_overestimates_biased_binary
#print axioms TimingInaccessibility.refinement_ratio_exact
#print axioms TimingInaccessibility.degeneracy_log_scaling
#print axioms TimingInaccessibility.degeneracy_monotone_in_dim
#print axioms TimingInaccessibility.degeneracy_antitone_in_kappa
#print axioms TimingInaccessibility.many_to_one_not_invertible
#print axioms TimingInaccessibility.state_space_gt_dim
#print axioms TimingInaccessibility.indexing_bits_linear
#print axioms TimingInaccessibility.deferred_projection_savings
#print axioms TimingInaccessibility.cauchy_schwarz_sq
#print axioms TimingInaccessibility.sum_sq_le_sq_sum
#print axioms TimingInaccessibility.pr_bounds
#print axioms TimingInaccessibility.pr_rank_one
#print axioms TimingInaccessibility.pr_isotropic
#print axioms TimingInaccessibility.pr_scale_invariant
#print axioms TimingInaccessibility.ispc_invariant_under_constant_phase_offset
#print axioms TimingInaccessibility.kappa_appendix_c_inverted
#print axioms TimingInaccessibility.ispc_witness_unit_modulus
#print axioms TimingInaccessibility.ispc_witness_matches_magnitudes
#print axioms TimingInaccessibility.ispc_matrix_not_psd
-- Supporting helper lemma audits
#print axioms TimingInaccessibility.rat_sq_nonneg
#print axioms TimingInaccessibility.rat_div_pos
#print axioms TimingInaccessibility.rat_div_self
#print axioms TimingInaccessibility.rat_natCast_pos
#print axioms TimingInaccessibility.rat_natCast_ne_zero
#print axioms TimingInaccessibility.rat_natCast_nonneg
#print axioms TimingInaccessibility.rat_exists_nat_ge
#print axioms TimingInaccessibility.listSum_append
#print axioms TimingInaccessibility.listSum_map_const
#print axioms TimingInaccessibility.listSum_map_mul
#print axioms TimingInaccessibility.listSumSq_map_mul
#print axioms TimingInaccessibility.listSum_nonneg
#print axioms TimingInaccessibility.listSumSq_nonneg
#print axioms TimingInaccessibility.listSum_le_of_pointwise
#print axioms TimingInaccessibility.listSum_sub_map
#print axioms TimingInaccessibility.list_sum_nat_replicate
#print axioms TimingInaccessibility.nodup_flatMap_aux
#print axioms TimingInaccessibility.bitstrings_length
#print axioms TimingInaccessibility.mem_bitstrings
#print axioms TimingInaccessibility.inserts_length
#print axioms TimingInaccessibility.mem_inserts_perm
#print axioms TimingInaccessibility.inserts_nodup
#print axioms TimingInaccessibility.mem_perms_perm
#print axioms TimingInaccessibility.inserts_disjoint
#print axioms TimingInaccessibility.binom_zero_of_lt
#print axioms TimingInaccessibility.binom_diag
#print axioms TimingInaccessibility.fact_mul_lt_fact_add
#print axioms TimingInaccessibility.multinomProd_pos
#print axioms TimingInaccessibility.partial_order_mul_eq
#print axioms TimingInaccessibility.cNormSq_mul
#print axioms TimingInaccessibility.cNormSq_conj
#print axioms TimingInaccessibility.cMul_cAdd_left
#print axioms TimingInaccessibility.cSum_map_mul_left
