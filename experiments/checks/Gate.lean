/-! Rewards in thousandths. m = searches, e = efficiency bonus. -/
def gated (correct : Bool) (e : Nat) : Nat := if correct then 1000 + e else 0
def fixed (correct : Bool) (a m : Int) : Int := (if correct then 1000 else 0) - a * m

/-- With the bonus inside the correct branch, no wrong answer beats a right one. -/
theorem gate_safe (e e' : Nat) : gated false e < gated true e' := by simp [gated]; omega

/-- With a fixed price per search, quitting without searching beats a right answer that needs m searches, once a*m > 1000. -/
theorem fixed_breaks {a m : Int} (h : 1000 < a * m) : fixed true a m < fixed false a 0 := by
  simp [fixed]; omega

/-- Counting origins, a copy of a source already held adds nothing. -/
def origins (xs : List Nat) : Nat := xs.eraseDups.length
example : origins [7, 7, 7, 7] = 1 := by decide
example : origins [7, 7, 3] = 2 := by decide
#print axioms gate_safe
#print axioms fixed_breaks
