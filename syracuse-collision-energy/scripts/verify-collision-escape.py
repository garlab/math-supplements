#!/usr/bin/env python3
"""Exact finite tests for the analytic proof of the Syracuse collision expansion, v2 §§4 and 7.

The all-state and infinite-depth arguments are in the manuscript.
Copyright (c) 2026 Anthony Garcia-Labiad. SPDX-License-Identifier: MIT
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations


def step(d, z, e):
    # The denominator of z is odd. The parity of the numerator is its 2-adic parity.
    f = e ^ (z.numerator % 2)
    D = d + f - e
    Z = (3**f * z + Q(3)**D * e - f) / 2
    assert (Z * 3**max(0, -D)).denominator == 1
    return D, Z, f


def potential(d, z):
    if d == z == 0:
        return Q(0)
    a = Q(3)**d
    return min(1, a, 26*a / (abs(z) + 5*(1+a)))


def test_constants():
    # Proposition 4.4, then Lemmas 7.2 and 7.3.
    for u in [Q(3, 5), Q(9, 10)]:
        assert u * (1 - 2*u/3) == Q(9, 25)
    assert 6 * Q(3, 4)**8 < 1
    assert Q(3**19, 4**20) > Q(1, 1024)
    assert Q(3, 2)**20 * (1 - Q(1, 2048))**32768 < 1
    assert Q(2, 3) - Q(3, 2)**9/18 < -1
    assert Q(3, 2)**10 > 52 and Q(3, 2)**20/9 + 1 > 52
    # Equality of polynomials of degree at most four.
    for w in range(8, 13):
        lhs = ((w+3)*(w+9))**2 - Q(1, 2)*(w+5)**2*((w+3)**2 + (w+9)**2)
        assert lhs == 2*(162 + (w-8)*(w*w+12*w+45))
    print("PASS excess, spacing, escape and exterior constants")


def test_escapes():
    counts = Counter()
    for d in range(9):
        a = 3**d
        offsets = set(range(-70*a, 70*a+1, max(1, a//89)))
        offsets.update(range(-10*a//9-19, -10*a//9+19))
        for j in offsets | {0, -1, 1}:
            z = Q(j)
            v = potential(d, z)
            assert v == a * potential(-d, -z/a)
            if v == 0:
                assert d == z == 0
                continue
            transfer = Q(0)
            for e in (0, 1):
                D, Z, f = step(d, z, e)
                assert step(-d, -z/a, f) == (-D, -Z/Q(3)**D, e)
                transfer += Q(3**e, 4) * potential(D, Z)
            assert transfer <= v
            x = -z/a
            start = int(x >= Q(10, 9) or (d == 0 and x == 1))
            D, Z, _ = step(d, z, start)
            for _ in range(19):
                D, Z, _ = step(D, Z, 1)
            assert potential(D, Z) <= Q(1, 2), (d, z, D, Z)
            counts[start] += 1
    assert (counts[0], counts[1]) == (36666, 35526)
    print(f"PASS {sum(counts.values()):,} sampled nonidentity states, d=0,...,8, and swap symmetry")


def words(m):
    for length in range(1, m+1):
        for heights in combinations(range(1, m+1), length):
            numerator = sum(3**i * 2**(m-h) for i, h in enumerate(heights))
            bits = sum(1 << (m-h) for h in heights)
            yield length, heights[-1], numerator, bits


def test_pairs():
    counts = Counter()
    for m in range(1, 13):
        # Group by cylinder residue scaled by 2^m, independently of the carry.
        groups = defaultdict(list)
        for n, h, x, bits in words(m):
            groups[n, x % 3**n].append((h, x, bits))
        seen = set()
        for n, h, x, u in words(m):
            for H, y, v in groups.get((n, (2**m + 3*x) % 3**n), ()):
                if max(h, H) != m:
                    continue
                b = abs(h-H)
                t = b+1
                counts["equal" if h == H else "base" if h < H else "partner"] += 1
                offset = (2**m + 3*x - y) // 3**n
                assert (offset, u) not in seen
                seen.add((offset, u))
                d, z = 1, Q(-offset)
                k = l = 0
                for i in range(m):
                    e = (u >> i) & 1
                    d, z, f = step(d, z, e)
                    assert f == (v >> i) & 1
                    k += e
                    l += f
                    if i+1 == t:
                        assert min(k, l) == 1 and 3**k * potential(d, z) <= 9
                        if abs(offset) >= 8 * 2**t:
                            assert abs(z) >= Q(3**l * abs(offset), 2**(t+1))
                assert (d, z) == (1, -1) and k == l == n
                assert 2*m - b == h+H
    assert counts == {"base": 3220, "partner": 2793, "equal": 1915}
    print(f"PASS all {sum(counts.values()):,} nonempty admissible pairs through height 12")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    test_constants()
    test_escapes()
    test_pairs()
