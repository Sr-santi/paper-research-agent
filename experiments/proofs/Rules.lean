/-!
# The rules of the agent that must hold for every input

A test checks some cases. These proofs cover all of them. They are about the RULES, written again here in Lean:
nobody proves that the Python code follows them, so `test_pipeline.py` and `test_all.py` test the code itself.
Lean says nothing about what a model decides, such as if a plan is fair.

Run: `lean experiments/proofs/Rules.lean`. No output from an error means that every proof is right.
Money is in whole units (for example millionths of a dollar), so the numbers are exact.
-/

/-! ## 1. The fairness check by code (`unfair_data` in pipeline.py) -/

/-- What the experiment writes: its examples, and how many settings each side tried. -/
structure Record where
  train : List String
  validation : List String
  test : List String
  triedMethod : Nat
  triedBaseline : Nat

def disjoint (a b : List String) : Bool := a.all fun x => !b.contains x

def passes (r : Record) : Bool :=
  !r.test.isEmpty && !r.validation.isEmpty && disjoint r.test r.train && disjoint r.test r.validation
    && disjoint r.validation r.train && decide (1 < r.triedMethod) && decide (r.triedMethod = r.triedBaseline)

theorem disjoint_sound {a b : List String} (h : disjoint a b = true) {x : String} (hx : x ∈ a) : x ∉ b := by
  intro hb
  have := List.all_eq_true.mp h x hx
  simp [hb] at this

/-- If the check passes, no test example was in the training or in the choice of settings. -/
theorem test_is_new {r : Record} (h : passes r = true) {x : String} (hx : x ∈ r.test) :
    x ∉ r.train ∧ x ∉ r.validation := by
  simp only [passes, Bool.and_eq_true] at h
  exact ⟨disjoint_sound h.1.1.1.1.2 hx, disjoint_sound h.1.1.1.2 hx⟩

/-- If the check passes, both sides had the same number of tries, and at least 2. -/
theorem same_tries {r : Record} (h : passes r = true) :
    r.triedMethod = r.triedBaseline ∧ 2 ≤ r.triedBaseline := by
  simp only [passes, Bool.and_eq_true, decide_eq_true_eq] at h
  omega

/-! ## 2. The version that is delivered (`best_version` in pipeline.py) -/

structure Version where
  ran : Bool
  failed : Nat
  problems : Nat
  score : Int  -- the result of the method

/-- `a` is at least as good as `b`: it ran, then fewer failed tests, then fewer problems. -/
def better (a b : Version) : Bool :=
  if a.ran != b.ran then a.ran
  else if a.failed != b.failed then decide (a.failed < b.failed)
  else decide (a.problems ≤ b.problems)

/-- Goes through the versions in order. A later one wins a tie. -/
def best (first : Version) (rest : List Version) : Version :=
  rest.foldl (fun old new => if better new old then new else old) first

/-- The same version with another score. -/
def withScore (f : Version → Int) (v : Version) : Version := { v with score := f v }

/-- Changing the scores never changes which version is chosen: the agent cannot pick the result that it likes. -/
theorem score_does_not_choose (f : Version → Int) (first : Version) (rest : List Version) :
    best (withScore f first) (rest.map (withScore f)) = withScore f (best first rest) := by
  unfold best
  induction rest generalizing first with
  | nil => rfl
  | cons v vs ih =>
    simp only [List.map_cons, List.foldl_cons]
    have hb : better (withScore f v) (withScore f first) = better v first := rfl
    rw [hb]
    cases better v first
    · exact ih first
    · exact ih v

/-! ## 3. The judge of the tests (`judge_tests` in pipeline.py) -/

/-- It can dismiss a quarter of the tests at most, whatever it says. -/
def dismissed (total wanted : Nat) : Nat := min wanted (total / 4)

theorem three_quarters_stay (total wanted : Nat) : 3 * total ≤ 4 * (total - dismissed total wanted) := by
  unfold dismissed; omega

/-! ## 4. The limit of money (`_pay` in llm.py) -/

/-- `reserved` is the worst case of the calls that have not finished. -/
structure Money where
  spent : Nat
  reserved : Nat

inductive Event where
  | start (worst : Nat)
  | finish (worst cost : Nat)

/-- A call starts only if its worst case fits. When it ends, its real cost replaces the worst case. -/
def next (cap : Nat) (m : Money) : Event → Money
  | .start w => if m.spent + m.reserved + w ≤ cap then { m with reserved := m.reserved + w } else m
  | .finish w c => if c ≤ w ∧ w ≤ m.reserved then { spent := m.spent + c, reserved := m.reserved - w } else m

theorem step_is_safe {cap : Nat} {m : Money} (h : m.spent + m.reserved ≤ cap) (e : Event) :
    (next cap m e).spent + (next cap m e).reserved ≤ cap := by
  cases e <;> simp only [next] <;> split <;> simp_all <;> omega

/-- In any order of calls, one program never spends more than the limit.
It assumes that no call costs more than its worst case: `finish` only accepts those. -/
theorem never_over_the_limit {cap : Nat} (events : List Event) {m : Money} (h : m.spent + m.reserved ≤ cap) :
    (events.foldl (next cap) m).spent ≤ cap := by
  induction events generalizing m with
  | nil => simp only [List.foldl_nil]; omega
  | cons e es ih => exact ih (step_is_safe h e)

/-- What the proof does NOT cover: two programs at the same time. Each one reads the spending only when it starts,
so with 7 of 8 spent, both can add 1 and the total is 9. -/
example : let one := next 8 (next 8 ⟨7, 0⟩ (.start 1)) (.finish 1 1)
    one.spent = 8 ∧ 7 + (one.spent - 7) + (one.spent - 7) = 9 := by decide

/-! ## 5. Our own numbers of Experiment 26 -/

example : 18 + 21 + 29 + 20 = 88 ∧ 18 + 21 + 30 + 20 = 89 := by decide  -- first round
example : 16 + 29 + 21 + 18 = 84 ∧ 16 + 30 + 21 + 18 = 85 := by decide  -- the reports in the repo

#print axioms test_is_new
#print axioms score_does_not_choose
#print axioms three_quarters_stay
#print axioms never_over_the_limit
