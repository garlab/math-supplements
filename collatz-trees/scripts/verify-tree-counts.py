#!/usr/bin/env python3
"""Finite checks for paper/collatz-trees.tex (Applegate-Lagarias Conjectures B and C).

Everything is exact (fractions and integers); nothing here proves an all-depth
statement. This standalone script checks:

  T1  the laws nu_k of rho = sum 3^(j-1) 2^(-l_j) modulo 3^k, computed from the
      self-similarity rho = 2^(-g)(1 + 3 rho'), have Haar mean one and project
      correctly; f_1 = (2z/(1+z), 2/(1+z));
  T2  the transfer identity K_z f_k = kappa(z) f_(k+1), kappa = z/(3(1-z)),
      by summing the periodic admissible-gap kernel exactly;
  T3  the child-ratio minima at z = 3/4 used in the paper: a_1 = 6/7, the exact
      a_2 and a_3 = 2988788544/3673330021 > 4/5, and a_4 >= a_3
      (monotonicity), and the depth-3 maxima; also a rational interval
      certificate of a_3 > 87/100 > 3(1-z) at z = (sqrt(21)-3)/2;
  T4  the branch-word decomposition N(k,a) = sum_t C_(k-t)(a) against breadth-first
      inverse trees of integers, for positive, negative and cyclic roots;
  T5  N^-(5) = 2 at a = 7 and N^+(5) = 8 at a = 20 (Applegate-Lagarias, Fig. 2),
      and the exact mean (4/3)^k over residues a mod 3^(k+1);
  T6  N*_k(a) <= n_k(a) <= sum_(j<=k) N*_j(a) for small integer roots.

    python3 scripts/verify-tree-counts.py
"""
from fractions import Fraction as F
import sys

FAILED = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAILED.append(msg)


def laws(K, z):
    """nu[k][x] = P(rho = x mod 3^k), k = 0..K, exact, from rho = 2^(-g)(1+3 rho')."""
    nu = {0: {0: F(1)}}
    for k in range(0, K):
        mod = 3 ** (k + 1)
        period = 2 * 3 ** k              # order of 2 modulo 3^(k+1)
        new = {}
        for a in range(mod):
            if a % 3 == 0:
                continue
            total = F(0)
            for g in range(1, period + 1):
                r = pow(2, g, mod) * a % mod
                if r % 3 == 1:
                    total += (1 - z) * z ** (g - 1) * nu[k].get(((r - 1) // 3) % 3 ** k, F(0))
            new[a] = total / (1 - z ** period)
        nu[k + 1] = new
    return nu


def densities(nu, k):
    return {x: 2 * 3 ** (k - 1) * p for x, p in nu[k].items()}


def law_enclosures(K, z_lo, z_hi):
    """Rational lower/upper bounds for every mass, uniformly for z_lo <= z <= z_hi.

    In the finite recurrence all factors are nonnegative. Bound 1-z, each
    power of z and the positive denominator separately, propagating bounds
    from the preceding depth. No monotonicity of the masses in z is assumed.
    """
    assert 0 < z_lo <= z_hi < 1
    lower, upper = {0: {0: F(1)}}, {0: {0: F(1)}}
    for k in range(K):
        mod, period = 3 ** (k + 1), 2 * 3 ** k
        lower[k + 1], upper[k + 1] = {}, {}
        for a in range(mod):
            if a % 3 == 0:
                continue
            low_total, high_total = F(0), F(0)
            for g in range(1, period + 1):
                r = pow(2, g, mod) * a % mod
                if r % 3 == 1:
                    x = (r - 1) // 3
                    low_total += (1 - z_hi) * z_lo ** (g - 1) * lower[k].get(x, F(0))
                    high_total += (1 - z_lo) * z_hi ** (g - 1) * upper[k].get(x, F(0))
            lower[k + 1][a] = low_total / (1 - z_lo ** period)
            upper[k + 1][a] = high_total / (1 - z_hi ** period)
    return lower, upper


def child_ratios(f, k):
    """r_k(x;t) = f_k(x + t 3^(k-1)) / f_(k-1)(x), x a unit mod 3^(k-1)."""
    coarse = 3 ** (k - 1)
    parent = f[k - 1] if k > 1 else {0: F(1)}
    out = []
    for x in (range(coarse) if k > 1 else [0]):
        if k > 1 and x % 3 == 0:
            continue
        for t in range(3):
            y = x + t * coarse
            if y % 3:
                out.append(f[k][y] / parent[x % coarse if k > 1 else 0])
    return out


def words_by_cost(a, max_cost):
    """C[c] = number of admissible branch words of total cost c from the 3-adic root a.

    A branch of cost g sends m to (2^g m - 1)/3 and is admissible iff 2^g m mod 9 in {4,7}.
    Roots are integers (exact arithmetic, no reduction needed)."""
    C = [0] * (max_cost + 1)
    frontier = {(a, 0): 1}
    C[0] = 1
    while frontier:
        nxt = {}
        for (m, cost), mult in frontier.items():
            for g in range(1, max_cost - cost + 1):
                r = m * 2 ** g
                if r % 9 in (4, 7):
                    child = (r - 1) // 3
                    key = (child, cost + g)
                    nxt[key] = nxt.get(key, 0) + mult
                    C[cost + g] += mult
        frontier = nxt
    return C


def inverse_tree_live(a, k):
    """#{n not = 0 mod 3 : T^k(n) = a} for the shortcut map T, by breadth-first search."""
    level = [a]
    for _ in range(k):
        nxt = []
        for m in level:
            nxt.append(2 * m)
            if (2 * m - 1) % 3 == 0:
                c = (2 * m - 1) // 3
                if c % 2 != 0 and c % 3 != 0:
                    nxt.append(c)
        level = [n for n in nxt if n % 3 != 0]
    return len(level), level


def inverse_tree_all(a, k):
    level = [a]
    for _ in range(k):
        nxt = []
        for m in level:
            nxt.append(2 * m)
            if (2 * m - 1) % 3 == 0 and ((2 * m - 1) // 3) % 2 != 0:
                nxt.append((2 * m - 1) // 3)
        level = nxt
    return len(level)


def T(n):
    return n // 2 if n % 2 == 0 else (3 * n + 1) // 2


def main():
    # T1
    for z in (F(3, 4), F(2, 3) + F(1, 10), F(4, 5)):
        nu = laws(6, z)
        f1 = densities(nu, 1)
        ok = f1 == {1: 2 * z / (1 + z), 2: 2 / (1 + z)}
        for k in range(1, 7):
            ok &= sum(nu[k].values()) == 1
            for x in range(3 ** (k - 1)):
                if x % 3 or k == 1:
                    proj = sum(nu[k].get(x + t * 3 ** (k - 1), F(0)) for t in range(3))
                    ok &= proj == nu[k - 1].get(x, F(0))
        check(ok, f"T1 laws at z={z}: total mass one, projective, f_1 = (2z/(1+z), 2/(1+z))")

    # T2: K_z f_k = kappa f_(k+1) via explicit infinite gap sums (periodic in g)
    for z in (F(3, 4), F(7, 10)):
        nu = laws(5, z)
        f = {k: densities(nu, k) for k in range(1, 6)}
        kappa = z / (3 * (1 - z))
        ok = True
        for k in range(1, 5):
            mod = 3 ** (k + 1)
            period = 2 * 3 ** k
            for a in range(mod):
                if a % 3 == 0:
                    continue
                s = F(0)
                for g in range(1, period + 1):
                    r = pow(2, g, mod) * a % mod
                    if r % 9 in (4, 7):
                        s += z ** g * f[k][((r - 1) // 3) % 3 ** k]
                s /= 1 - z ** period
                ok &= s == kappa * f[k + 1][a]
        check(ok, f"T2 K_z f_k = kappa f_(k+1) exactly at z={z}, k=1..4")

    # T3: child-ratio minima at z = 3/4
    z = F(3, 4)
    nu = laws(5, z)
    f = {k: densities(nu, k) for k in range(1, 6)}
    lower_ratios = {k: min(child_ratios(f, k)) for k in range(1, 6)}
    upper_ratios = {k: max(child_ratios(f, k)) for k in range(1, 6)}
    print("     z=3/4 exact child-ratio minima through depth three:",
          {k: str(lower_ratios[k]) for k in range(1, 4)})
    print("     as decimals:", {k: f"{float(v):.6f}" for k, v in lower_ratios.items()},
          " maxima:", {k: f"{float(v):.6f}" for k, v in upper_ratios.items()})
    check(lower_ratios[1] == F(6, 7), "T3 a_1 = 6/7 at z=3/4")
    check(lower_ratios[3] == F(2988788544, 3673330021) and lower_ratios[3] > F(4, 5) > 3 * (1 - z),
          "T3 a_3 = 2988788544/3673330021 > 4/5 > 3(1-z) = 3/4")
    check(lower_ratios[2] == F(324, 481) > F(2, 3), f"T3 a_2 = {lower_ratios[2]} > 2/3")
    vector2 = [3456, 4608, 3258, 2592, 1944, 4344]
    row_a = sorted(F(n, 20294641) for n in (18573327, 20171952, 22138644))
    row_b = sorted(F(n, 3673330021) for n in (2988788544, 3883327131, 4147874388))
    ok = [f[2][x] for x in sorted(f[2])] == [F(n, 3367) for n in vector2]
    for x in f[2]:
        row = sorted(f[3][x + 9 * t] / f[2][x] for t in range(3))
        ok &= row == (row_b if x in (4, 8) else row_a)
    check(ok, "T3 complete depth-two vector and both depth-three ratio rows printed in the appendix")
    check(lower_ratios[2] <= lower_ratios[3] <= lower_ratios[4] <= lower_ratios[5]
          and upper_ratios[5] <= upper_ratios[4] <= upper_ratios[3] <= upper_ratios[2],
          "T3 monotone child-ratio extremes from depth 2 (Lemma in Section 6)")
    floor = lower_ratios[1] * lower_ratios[2] / lower_ratios[3] ** 2
    ok = all(min(f[k].values()) >= floor * lower_ratios[3] ** k for k in range(1, 6))
    check(ok, f"T3 min f_k >= C a_3^k with C = a_1 a_2 / a_3^2 = {float(floor):.6f}, k <= 5")

    # The unaccelerated-map remark: enclose z = (sqrt(21)-3)/2 without floats.
    z_lo, z_hi = F(79128, 100000), F(79130, 100000)
    lower, upper = law_enclosures(3, z_lo, z_hi)
    # f_3 / f_2 = 3 nu_3 / nu_2; divide a lower numerator by an upper denominator.
    a3_lower = min(3 * lower[3][x] / upper[2][x % 9] for x in lower[3])
    check((2 * z_lo + 3) ** 2 < 21 < (2 * z_hi + 3) ** 2
          and a3_lower > F(87, 100) > F(63, 100) > 3 * (1 - z_lo),
          "T3 floor at z=(sqrt(21)-3)/2: a_3 > 87/100 > 63/100 > 3(1-z), by rational intervals")

    # T4: branch-word decomposition against integer inverse trees
    roots = [1, 2, 4, 5, 7, 10, 11, 20, -1, -5, -17, 13, 26]
    roots = [a for a in roots if a % 3]
    ok = True
    K = 16
    for a in roots:
        C = words_by_cost(a, K)
        for k in range(K + 1):
            n_bfs, level = inverse_tree_live(a, k)
            ok &= n_bfs == sum(C[k - t] for t in range(k + 1))
            ok &= len(set(level)) == n_bfs
            for n in level:
                for _ in range(k):
                    n = T(n)
                ok &= n == a
    check(ok, f"T4 N(k,a) = sum_t C_(k-t)(a) for k <= {K} and roots {roots}")

    # T5: Applegate-Lagarias Figure 2 values and the mean
    ok = inverse_tree_live(7, 5)[0] == 2 and inverse_tree_live(20, 5)[0] == 8
    check(ok, "T5 N(5,7) = 2 and N(5,20) = 8 (Applegate-Lagarias, Figure 2)")
    for k in range(1, 7):
        mod = 3 ** (k + 1)
        counts = []
        for a in range(1, mod):
            if a % 3:
                C = words_by_cost(a, k)
                counts.append(sum(C[k - t] for t in range(k + 1)))
        mean = F(sum(counts), len(counts))
        extremes_ok = True
        if k == 5:
            extremes_ok = min(counts) == 2 and max(counts) == 8
        check(mean == F(4, 3) ** k and extremes_ok,
              f"T5 k={k}: mean over a mod 3^{k+1} is (4/3)^k; N^-={min(counts)}, N^+={max(counts)}")

    # T6: n_k(a) against pruned counts
    ok = True
    for a in (1, 2, 5, 7, 10, 11, -1, -5):
        for k in range(0, 14):
            nk = inverse_tree_all(a, k)
            star = [inverse_tree_live(a, j)[0] for j in range(k + 1)]
            ok &= star[k] <= nk <= sum(star)
    check(ok, "T6 N*_k(a) <= n_k(a) <= sum_(j<=k) N*_j(a) for small roots, k <= 13")

    if FAILED:
        print(f"SOME CHECKS FAILED ({len(FAILED)})")
        sys.exit(1)
    print("ALL CHECKS PASS")


if __name__ == "__main__":
    main()
