"""Block bounds: B_t(m) bounds the product; log2 B_t(m) bounds the summed gains.

The distance recurrence in Section 2 of the manuscript gives the identity

  prod_{i=m-t+1}^{m} (1 + 3^i/delta_i) = 1 + (1/delta_m) sum_{i=m-t+1}^m 3^i 2^{e_m - e_i},

and the only constraint used is that delta_{m-t+1} is a positive odd integer.  So
parametrise by z = delta_{m-t+1} >= 1 odd and the t-1 gaps g_{m-t+2},...,g_m: every
delta in the block is then determined, the maximum over z is at the least admissible z,
and B_t(m) is a maximum over a (t-1)-dimensional grid of gaps.
"""
import math, sys
from itertools import product

def lg(n):
    b = n.bit_length()
    return math.log2(n) if b <= 53 else b - 53 + math.log2(n >> (b - 53))

def block_exact(m, t, gmax=None):
    """(numerator, denominator, gaps) of the exact maximum inside the gap cap.

    To see why the default cap suffices, fix the initial distance and all
    gaps except g_j. After dividing out subsequent powers of two the final
    distance is 2^g_j * delta_(j-1) - A_j, where A_m = 3^m and
    A_i = 3^i + A_(i+1)/2^g_(i+1) <= 3^m by backwards induction.
    If 2^g_j > 2*3^m, halving that power keeps the final distance positive
    (and hence every preceding distance positive). The product increases:
    up to a fixed positive factor it is 1/(delta_(j-1) - A_j/2^g_j).
    A smaller explicitly supplied cap gives only a lower bound on B_t(m).
    """
    if not 1 <= t <= m:
        raise ValueError("require 1 <= t <= m")
    if t == 1: return 1 + 3**m, 1, ()
    if gmax is None: gmax = (3**m).bit_length() + 2
    P = [3**(m-j) for j in range(t)]                  # P[0]=3^m, P[1]=3^{m-1}, ...
    best = (0, 1, None)
    for gs in product(range(1, gmax+1), repeat=t-1):  # gs = (g_{m-t+2},...,g_m)
        # numerator sum_{i} 3^i 2^{e_m-e_i}: exponents are suffix sums of gs
        S = P[0]; acc = 0
        for j in range(1, t):
            acc += gs[t-1-j]                          # g_m, then g_{m-1}, ...
            S += P[j] << acc
        # denominator: delta_m = 2^{sum gs} z - (the same sum without the z term)
        G = acc
        C = 0; a = 0
        for j in range(t-1):                          # C = sum_{i=m-t+2}^m 3^i 2^{e_m-e_i}
            C += P[j] << a
            a += gs[t-2-j]
        z = (C >> G) + 1                              # least integer with 2^G z > C
        if z % 2 == 0: z += 1
        d = (z << G) - C
        if d <= 0: continue
        if (S + d) * best[1] > best[0] * d:
            best = (S + d, d, gs)
    return best


def block(m, t, gmax=None):
    """(approximate log2 B_t(m), exact argmax gaps); logarithms are for display."""
    numerator, denominator, gs = block_exact(m, t, gmax)
    return lg(numerator) - lg(denominator), gs

def ubound(t, kmax, tab):
    """Upper bound on log2 R*(k) from blocks of size t, for k = 1..kmax."""
    out = [0.0]*(kmax+1)
    for k in range(1, kmax+1):
        s = 0.0; m = k
        while m >= t: s += tab[m]; m -= t
        while m >= 1: s += math.log2(1 + 3**m); m -= 1
        out[k] = s + 1.0                              # + log2(2^o/(2^o-1)) <= 1
    return out

if __name__ == "__main__":
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    M = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    L3 = math.log2(3)
    print(f"# B_{T}(m): block bound, and the excess over (m-{T}+1) log2 3")
    print(f"# {'m':>4} {'log2 B_t(m)':>12} {'excess':>9} {'argmax gaps':>20}")
    for m in range(T, M+1):
        v, gs = block(m, T)
        print(f"B{T} {m:>4} {v:>12.4f} {v-(m-T+1)*L3:>9.4f}   {gs}", flush=True)
