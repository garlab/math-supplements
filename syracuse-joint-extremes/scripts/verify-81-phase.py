#!/usr/bin/env python3
"""Exact finite checks of prefix sums and stationary Syracuse laws.

Full-word enumeration and the prefix formula are independent constructions.
The limiting prefix sum has an exact discarded-mass bound; geometric alphabets
in the stationary laws are folded exactly, not cut off. None of these finite
checks certifies the asymptotic theorems or a limiting collision slope.
Uses only the Python standard library. Run: python3 scripts/verify-81-phase.py
"""

from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import comb, log, pi
import cmath


CHECKS = []


def check(label, result):
    CHECKS.append(bool(result))
    print(f"{'PASS' if result else 'FAIL'}  {label}")


def choose(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def floor_log3(h):
    # floor(h log_2 3) exactly, including at all finite test boundaries.
    return (3**h).bit_length() - 1


def offset(positions):
    h = len(positions)
    return sum(3**(h-1-i)*2**a for i, a in enumerate(positions))


def period(k):
    return 2*3**(k-1)


@lru_cache(None)
def logs(k):
    return {pow(2, j, 3**k): j for j in range(period(k))}


@lru_cache(None)
def prefixes(k, t):
    """Counts each prefix ending at its kth one by phase of its offset."""
    out = [0]*period(k)
    if k == 1:
        out[0] = 1  # only prefix '1'
        return tuple(out)
    for length in range(k, k+t+1):
        for inner in combinations(range(1, length-1), k-2):
            d = offset((0, *inner, length-1))
            out[logs(k)[d % 3**k]] += 1
    assert sum(out) == comb(k+t-1, k-1)
    return tuple(out)


def prefix_model(N, k, hmax):
    out = [F(0)]*period(k)
    for h in range(k, hmax+1):
        top = N+floor_log3(h)-2-k
        for t in range(max(0, top+1)):
            weight = F(choose(top-t, h-k), 2**N*3**(h-k))
            for dlog, count in enumerate(prefixes(k, t)):
                out[(dlog-k-3-t) % period(k)] += weight*count
    return out


def word_model(N, k, hmax, completed):
    out = [F(0)]*period(k)
    for h in range(1 if completed else k, hmax+1):
        E = N+floor_log3(h)+1
        weight = F(3*period(k), 2**(N+1)*3**h)
        for bits in combinations(range(max(0, E-3)), h):
            residue = offset(bits)*pow(pow(2, E, 3**k), -1, 3**k) % 3**k
            out[logs(k)[residue]] += weight
    return out


def mean(values):
    return sum(values, F(0))/len(values)


def project(values):
    size = len(values)//3
    return [sum(values[i::size], F(0))/3 for i in range(size)]


@lru_cache(None)
def law_x(k):
    if k == 0:
        return {0: F(1)}
    modulus, P = 3**k, period(k)
    out = defaultdict(F)
    for b in range(1, P+1):
        # Sum_{j>=0} 2^{-(b+jP)}.
        weight = F(2**(P-b), 2**P-1)
        inv = pow(pow(2, b, modulus), -1, modulus)
        for y, mass in law_x(k-1).items():
            out[inv*(1+3*y) % modulus] += weight*mass
    return dict(out)


@lru_cache(None)
def law_d(k):
    if k == 1:
        return {1: F(1)}
    modulus, P = 3**k, period(k-1)
    out = defaultdict(F)
    for b in range(1, P+1):
        weight = F(2**(P-b), 2**P-1)
        inv = pow(pow(2, b, modulus), -1, modulus)
        for y, mass in law_d(k-1).items():
            out[(1+3*inv*y) % modulus] += weight*mass
    return dict(out)


def collision(k):
    return 3**(k-1)*sum(p*p for p in law_d(k).values())


def phase(k):
    """The proposed C_k / mu, independently from stationary recursion."""
    p = law_x(k)
    return [period(k)*p.get(pow(2, phi+3, 3**k), F(0))
            for phi in range(period(k))]


def prefix_limit(k, T):
    out = [F(0)]*period(k)
    for t in range(T+1):
        weight = F(3**(k-1), 2**(k-1+t))
        for dlog, count in enumerate(prefixes(k, t)):
            out[(dlog-k-3-t) % period(k)] += weight*count
    missing = 1-sum(F(comb(k+t-1, k-1), 2**(k+t)) for t in range(T+1))
    return out, missing


def check_shifted_block_weights():
    # Compare the shifted fair-binomial sum, including its floor phase, with
    # the unshifted word count. Truncate both at the same final weight h.
    for N, k, hmax in ((2, 3, 12), (8, 1, 16), (32, 4, 23), (40, 5, 24)):
        rotation = F(3**k, 2**floor_log3(k))  # 2^{ {k alpha} }
        total = F(0)
        for t in range(N + floor_log3(hmax) - k):
            M = N + floor_log3(k) - k - t - 2
            kernel = F(0)
            for j in range(hmax - k + 1):
                power = rotation * 3**j
                shift = (power.numerator // power.denominator).bit_length() - 1
                length = M + shift
                if length >= j:
                    kernel += F(2**shift, 2**length) * choose(length, j) / power
            weight = F(3**k, 2**(k+t+2)) * kernel
            direct = sum(F(choose(N+floor_log3(h)-k-t-2, h-k), 2**N * 3**(h-k))
                         for h in range(k, hmax+1))
            if weight != direct:
                return False
            total += choose(k+t-1, k-1) * weight / period(k)
        raw_mean = sum(F(3*choose(N+floor_log3(h)-2, h), 2**(N+1)*3**h)
                       for h in range(k, hmax+1))
        if total != raw_mean:
            return False
    return True


def main():
    check("shifted block weights and negative-binomial phase average", check_shifted_block_weights())
    for N in range(2, 7):
        hmax = 4
        completed = [word_model(N, k, hmax, True) for k in range(1, 6)]
        raw = [prefix_model(N, k, hmax) for k in range(1, 6)]
        check(f"N={N}: prefix split = full-word residues, k=1..5, h<=4",
              all(raw[k-1] == word_model(N, k, hmax, False) for k in range(1, 6)))
        check(f"N={N}: completed projections and common mass",
              all(project(completed[k]) == completed[k-1] for k in range(1, 5))
              and len({mean(v) for v in completed}) == 1)
        errors_ok = True
        for k in range(1, 6):
            error = [a-b for a, b in zip(completed[k-1], raw[k-1])]
            expected = sum(F(3*choose(N+floor_log3(h)-2, h), 2**(N+1)*3**h)
                           for h in range(1, min(k, hmax+1)))
            errors_ok &= (min(error) >= 0 and mean(error) == expected
                          and max(error) <= period(k)*expected)
        check(f"N={N}: exact nonnegative low-weight error and sup bound", errors_ok)
        atom_weight = F(1, 2**(N+1))
        check(f"N={N}: single-atom second-moment lower bound",
              all(mean([x*x for x in completed[k-1]]) >= period(k)*atom_weight**2
                  for k in range(1, 6)))
    check("finite-N raw depth-independence fails: N=4 mean gap = 3/32",
          mean(prefix_model(4, 1, 4))-mean(prefix_model(4, 2, 4)) == F(3, 32))
    check("exact low collision rungs", [collision(k) for k in (1, 2, 3)] ==
          [F(1), F(5, 3), F(15, 7)])

    for k in range(1, 5):
        q = phase(k)
        check(f"k={k}: independent D and X recursions obey D=1+3X",
              law_d(k+1) == {1+3*x: p for x, p in law_x(k).items()})
        check(f"k={k}: phase mean and exact collision variance",
              mean(q) == 1 and mean([(x-1)**2 for x in q]) == F(2, 3)*collision(k+1)-1)
        p = law_x(k)
        check(f"k={k}: exact factor-two unit and phase pairing",
              all(p[2*y % 3**k] == 2*mass for y, mass in p.items() if y % 3 == 1)
              and all(q[2*j] == 2*q[2*j-1] for j in range(len(q)//2)))
        modulus = 3**k
        check(f"k={k}: gap-one density amplification for the tail bound",
              all(3**k*p.get((1+3*z)*pow(2, -1, modulus) % modulus, F(0))
                  >= F(3, 2)*3**(k-1)*mass for z, mass in law_x(k-1).items()))
        prev = law_x(k-1)
        Q = 3**(k-1)
        lag_sum = F(0)
        for j in range(1, Q+1):
            multiplier = pow(4, j, 3*Q)
            shift = (multiplier-1)//3
            corr = Q*sum(mass*prev.get((multiplier*z+shift) % Q, F(0))
                         for z, mass in prev.items())
            lag_sum += 2*F(4**(Q-j), 4**Q-1)*corr
        check(f"k={k}: exact folded odometer renewal including level shift",
              lag_sum == collision(k+1)-collision(k))
        approx, missing = prefix_limit(k, 24)
        delta = [a-b for a, b in zip(q, approx)]
        check(f"k={k}: independent prefix limit, exact discarded mass",
              min(delta) >= 0 and mean(delta) == missing and max(delta) <= period(k)*missing)
        if k > 1:
            prev = phase(k-1)
            energy = mean([(x-prev[i % len(prev)])**2 for i, x in enumerate(q)])
            check(f"k={k}: martingale projection and conductor increment",
                  project(q) == prev and energy == F(2, 3)*(collision(k+1)-collision(k)))

        # An actual multiplicative-character DFT, independent of projections.
        P = period(k)
        fourier = [sum(float(q[j])*cmath.exp(-2j*pi*r*j/P) for j in range(P))/P
                   for r in range(P)]
        energies = []
        for depth in range(1, k+1):
            indices = [r for r in range(1, P)
                       if r % (P//period(depth)) == 0
                       and (depth == 1 or r % (P//period(depth-1)) != 0)]
            energies.append(sum(abs(fourier[r])**2 for r in indices))
        expected = [F(1, 9)] + [F(2, 3)*(collision(j+1)-collision(j))
                               for j in range(2, k+1)]
        check(f"k={k}: DFT conductor bands agree with rational collision formula",
              all(abs(actual-float(exact)) < 1e-11 for actual, exact in zip(energies, expected)))

    check("first phase vector, including factor-eight orientation", phase(1) == [F(4, 3), F(2, 3)])
    mu = 3/(8*log(4/3))
    target_increment = 4*log(4/3)**2/log(2)
    check("candidate band conversion", abs(F(2, 3)*mu**2*target_increment-3/(8*log(2))) < 1e-14)
    print(f"\n{sum(CHECKS)}/{len(CHECKS)} checks passed; {CHECKS.count(False)} failures.")
    raise SystemExit(0 if all(CHECKS) else 1)


if __name__ == "__main__":
    main()
