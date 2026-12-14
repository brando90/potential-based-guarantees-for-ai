
/-! Arithmetic certificates that phi_m(y) = min(#ones, n - #ones)/n + m/n has E phi >= 1/2 under fair coins:
    sum_k C(n,k) (min k (n-k) + m)  >=  n * 2^(n-1).   (phi is stable: single flip moves it by <= 1/n.) -/
namespace CoverCert
def pascal : Nat → List Nat
  | 0 => [1]
  | n+1 => let p := pascal n; List.zipWith (· + ·) (0 :: p) (p ++ [0])
def lhs (n m : Nat) : Nat :=
  ((pascal n).zipIdx.foldl (fun acc (c, k) => acc + c * (min k (n-k) + m)) 0)
theorem n107_m5   : 107 * 2^106 ≤ lhs 107 5 := by decide +kernel
end CoverCert

namespace CoverCert
theorem n214_m6 : 214 * 2^213 ≤ lhs 214 6 := by decide +kernel
theorem n896_m12 : 896 * 2^895 ≤ lhs 896 12 := by decide +kernel
-- sanity: m one too small fails
theorem n107_m4_fails : lhs 107 4 < 107 * 2^106 := by decide +kernel
theorem n214_m5_fails : lhs 214 5 < 214 * 2^213 := by decide +kernel
theorem n896_m11_fails : lhs 896 11 < 896 * 2^895 := by decide +kernel
end CoverCert
#print axioms CoverCert.n896_m12

