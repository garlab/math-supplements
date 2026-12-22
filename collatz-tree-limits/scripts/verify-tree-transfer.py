#!/usr/bin/env python3
"""Finite tree transfers, terminal laws and odd-image densities through depth eight.

The tests compare stationary projections with pruned trees and terminal
residue formulas with unfolded integer paths. With --scalar, python-flint
also checks the quarter-law integral bound. No limiting estimate is tested.
"""
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import comb


def levels(root, depth, ordinary, base=3):
    """Unfold cycles, retaining dead ends and their doublings."""
    layer = [root]
    yield layer
    for _ in range(depth):
        new = [2*x for x in layer]
        if ordinary:
            new.extend((x-1)//base for x in layer if x % (2*base) == base+1)
        else:
            new.extend((2*x-1)//base for x in layer if (2*x-1) % base == 0)
        layer = new
        yield layer


def check_comparison():
    # Compute f_j by summing each periodic geometric law, independently
    # of the matrix. Every entry at a given depth uses one denominator.
    law = {0: 1}
    denominator = 1
    for j in range(1, 7):
        mod = 3**j
        period = 2 * 3**(j-1)
        weights = [3**i * 4**(period-i-1) for i in range(period)]
        denominator *= 4**period - 3**period
        new = Counter()
        for y, mass in law.items():
            x = 1 + 3*y
            for weight in weights:
                x = (x + (x % 2)*mod) // 2
                new[x] += mass * weight
        law = new
        assert sum(law.values()) == denominator and len(law) == period
        if j == 1:
            continue

        def matrix_times_three(v, x):
            value = 3 * v[2*x % mod]
            if x % 9 in (2, 8):
                base = ((2*x-1)//3) % (mod//3)
                value += sum(v[base + i*(mod//3)] for i in range(3))
            return value

        assert all(matrix_times_three(law, x) == 4*law[x] for x in law)
        lower, upper = min(law.values()), max(law.values())
        power = {x: 1 for x in law}
        trees = {x: levels(x, j-1, False) for x in law}
        for n in range(j):
            for x in law:
                live = sum(y % 3 != 0 for y in next(trees[x]))
                assert power[x] == live * 3**n
                assert lower*power[x] <= 4**n*law[x] <= upper*power[x]
            power = {x: matrix_times_three(power, x) for x in law}
    print("PASS  quarter-law eigenvectors through six digits and comparison through five steps")


@lru_cache(None)
def words(h, t, base=3):
    """Numerators 2^t Y_h enumerated by all choices of the interior cuts."""
    if h == 0:
        return (0,) if t == 0 else ()
    if t < h:
        return ()
    return tuple(sum(base**i << (t-u) for i, u in enumerate(cuts + (t,)))
                 for cuts in combinations(range(1, t), h-1))


@lru_cache(None)
def histogram(a, h, t, j, base=3):
    mod = base**(h+j)
    scale = pow(2, a-t, mod)
    return Counter(num * scale % mod for num in words(h, t, base))


def shell(a, h, t, j, x):
    """Three times d^j_(h,t) divided by z^(t+ah), an integer."""
    mod = 3**(h+j)
    hi = histogram(a, h, t, j)[x % mod]
    lo = histogram(a, h, t, j-1)[x % (mod//3)]
    return 3**j * (3*hi - lo)


def check_moments(base):
    for h in range(1, 7):
        for t in range(h, 15):
            cells = histogram(0, h, t, 0, base)
            assert sum(cells.values()) == comb(t-1, h-1)
            assert all(x % base for x in cells)
            assert len(cells) <= min((base-1)*base**(h-1), comb(t-1, h-1))
            for q in (2, 3):
                total = sum(v**q for v in cells.values())
                for i in range(1, h):
                    for u in range(i, t-(h-i)+1):
                        tail = histogram(0, h-i, t-u, 0, base)
                        assert total >= comb(u-1, i-1) * sum(v**q for v in tail.values())
    z = Fraction(base-1, base+1)
    assert (1-z)**2 / (1-z**2) == Fraction(1, base)
    assert 1/(1-z**2) == Fraction((base+1)**2, 4*base)
    assert 1/(1-z) == (base+1)//2
    print(f"PASS  base {base} exact-total mass, support and moment bounds for every split")


def check_removal():
    for a in (0, 1):
        for h in range(5):
            for t in range(h, h+6):
                for j in (1, 2, 3):
                    mod = 3**(h+j)
                    shift = 3**h * pow(2, a-t-1, mod)
                    for x in range(mod):
                        plus = shell(a, h+1, t+1, j-1, x+shift)
                        same = shell(a, h+1, t, j-1, x+2*shift)
                        # 3(1-z) = z^(1+a) cancels all irrational factors.
                        assert shell(a, h, t, j, x) == 3*(plus-same)
    print("PASS  geometric removal in both coordinates through three extra digits")


def legal_totals(a, n):
    for h in range(n+1):
        for t in range(h, n+2-a*h):
            if t+a*h <= n or (a and h):
                if h or t == 0:
                    yield h, t


def check_ordinary_filter(x, n, totals, current, previous):
    """Check the ordinary time filter of Proposition 6.1 exactly in Z[z]."""
    # At level n the possible completed costs, including the omitted
    # doubling at an odd endpoint, run through n+1. Form 3 B_(n+1).
    coefficients = [0] * (n+2)
    coefficients[0] = 3
    for h, t in totals:
        if h:
            coefficients[t+h] += shell(1, h, t, 0, x)
    # B_(n+1) = z^(n+1) T_n + (1-z) z^n T_(n-1), with B_1 = 1.
    coefficients[n+1] -= 3 * (current - previous)
    coefficients[n] -= 3 * previous
    for k in range(n+1, 1, -1):
        # z^2 = 3 - 3z.
        coefficients[k-1] -= 3 * coefficients[k]
        coefficients[k-2] += 3 * coefficients[k]
    assert coefficients[:2] == [0, 0], (x, n, coefficients[:2])


def check_clocks():
    tested = 0
    for a in (0, 1):
        for root in range(-24, 49):
            x = (2**a) * root
            previous = 1  # initial constant in the ordinary filter
            for n, layer in enumerate(levels(x, 10, a)):
                totals = list(legal_totals(a, n))
                assert len(layer) == sum(histogram(a, h, t, 0)[x % 3**h]
                                         for h, t in totals)
                if not a:
                    normalized = 4**n + sum(
                        3**(t-1) * 4**(n-t) * shell(a, h, t, 0, x)
                        for h, t in totals if h)
                    assert normalized == len(layer) * 3**n
                else:
                    check_ordinary_filter(x, n, totals, len(layer), previous)
                    previous = len(layer)
                for b in (1, 2):
                    mod = 3**b
                    actual = Counter(y % mod for y in layer)
                    for r in range(mod):
                        discrepancy = 0
                        for h, t in totals:
                            offset = r * 3**h * pow(2, a*h-n, mod)
                            discrepancy += sum(shell(a, h, t, j, x-offset)
                                               for j in range(1, b+1))
                        assert discrepancy == 3*(mod*actual[r] - len(layer))
                        tested += 1
    print(f"PASS  {tested} terminal residue comparisons and time ordering for both clocks")


def check_parities():
    """Compare forward parities with a ternary class at the earlier level."""
    tested = 0
    for a in (0, 1):
        for root in range(-24, 49):
            tree = list(levels((2**a)*root, 10, a))
            cells = {(m, b): Counter(y % 3**b for y in layer)
                     for m, layer in enumerate(tree) for b in range(6)}
            for q in (1, 2, 3):
                for n in range((1+a)*q, len(tree)):
                    for b in (0, 1, 2):
                        actual = Counter()
                        for y in tree[n]:
                            u, bits = y, []
                            for _ in range(q):
                                bits.append(u % 2)
                                u = (3*u+1)//2 if u % 2 else u//2
                            actual[tuple(bits), y % 3**b] += 1
                        for word in product((0, 1), repeat=q):
                            j, offset = sum(word), 0
                            for i, bit in enumerate(word):
                                offset = 3**bit * offset + (bit << i)
                            earlier = cells[n-q-a*j, b+j]
                            mod = 3**(b+j)
                            for r in range(3**b):
                                s = (3**j*r + offset) * pow(2, -q, mod) % mod
                                assert actual[word, r] == earlier[s]
                                tested += 1
    print(f"PASS  {tested} joint forward parity and terminal residue comparisons")


def check_five():
    inverse = {pow(2, e, 125): e for e in range(1, 101)}
    assert len(inverse) == 100
    for v in inverse:
        for s in range(101, 201):
            e = inverse[(2**s*v - 30) % 125]
            mid, rem = divmod(2**(s-e)*v - 1, 5)
            assert rem == 0 and mid % 5
            end, rem = divmod(2**e*mid - 1, 5)
            assert rem == 0 and end % 5 == 1
    for x in range(-30, 31):
        for n, layer in enumerate(levels(2*x, 12, True, 5)):
            count = sum(histogram(1, h, t, 0, 5)[2*x % 5**h]
                        for h, t in legal_totals(1, n))
            assert count == len(layer)
    for n, layer in enumerate(levels(51, 12, True, 5)):
        for y in layer:
            for _ in range(n+9):
                assert y != 1
                y = 5*y+1 if y % 2 else y//2
            assert y == 1
    print("PASS  10000 five-adic completions, ordinary 5x+1 counts and first hits via 51")


def check_phase_totals():
    """Compare IIb phase counts to the tree directly, then replay first hits."""
    from pathlib import Path
    from runpy import run_path

    prefixes = run_path(str(Path(__file__).with_name("verify-81-phase.py")))["prefixes"]
    cells = hits = 0
    for k in range(1, 8):
        mod = 3**k
        period = 2 * 3**(k-1)
        for t in range(11):
            s = k+t
            counts = histogram(0, k, s, 0)
            row = prefixes(k, t)
            for phi in range(period):
                assert row[(s+3+phi) % period] == counts[pow(2, phi+3, mod)]
                cells += 1
            for num in words(k, s):
                x, remainder = divmod(8 * 2**s - num, mod)
                if remainder:
                    continue
                assert x > 0 and x % 2 == 1
                odd = 0
                for _ in range(s):
                    assert x != 8
                    odd += x % 2
                    x = (3*x+1)//2 if x % 2 else x//2
                assert x == 8 and odd == k
                hits += 1
    print(f"IIb: {cells} phase cells and {hits} first visits to 8 checked")


def check_odd_images():
    """Odd-image density in Corollary 7.5, with the extra unit digit.

    Recompute rows 1..8 of Alhawarat and Schimmelpfennig, Table 1.
    This finite check says nothing about the rate as depth tends to infinity.
    """
    expected = [(9, 32), (61, 256), (419, 2048), (1463, 8192),
                (5181, 32768), (37065, 262144), (133481, 1048576), (60401, 524288)]
    costs = {1: 0, 2: 0}
    for depth, row in enumerate(expected, 1):
        modulus = 3**depth
        current = {}
        for root in range(1, 3*modulus):
            if root % 3 == 0:
                continue
            # One of the first two gaps of the required parity preserves
            # the unit condition, hence every minimum is at most 4*depth.
            # A larger first gap cannot improve on this feasible cost.
            best = 4*depth + 1
            for gap in range(1, 4*depth+1):
                if gap + depth - 1 >= best:
                    break
                vertex, rem = divmod((root << gap)-1, 3)
                if rem == 0 and vertex % 3:
                    best = min(best, gap + costs[vertex % modulus])
            assert best <= 4*depth
            current[root] = best
        assert len(current) == 2*modulus
        density = sum(Fraction(1, 1 << c) for c in current.values()) / 6
        assert density == Fraction(*row), (depth, density)
        costs = current
    print("PASS  odd-image densities for depths 1..8 from the minimum unit costs")


def check_scalar():
    """Independent interval check of Leen v1, quarter-law corollary."""
    from flint import arb, ctx

    ctx.prec = 128
    c, power = arb(2019)/800, arb(27)/25
    log2, log3 = arb(2).log(), arb(3).log()
    assert c*log3 > 4*log2
    # The entropy envelope decreases with the argument. Use left endpoints.
    steps = 8192
    width = (c-1)/steps
    total = log3
    for i in range(1, steps):
        t = 1 + i*width
        k = (1 - 1/t)**power
        if k <= arb(1)/4:
            total += log3 - 4*k*log2/3
        else:
            assert k > arb(1)/4
            u = k.sqrt()
            x, y = (1+2*u)/3, (1-u)/3
            total -= x*x.log() + 2*y*y.log()
    margin = 4*(arb(4)/3).log() - width*total
    assert margin > arb("0.0006")
    print("PASS  quarter-law scalar margin at least", margin.lower())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", choices=("shortcut", "totals", "limits"),
                        help="select one paper's checks (default: full repository suite)")
    parser.add_argument("--scalar", action="store_true", help="also check the integral with Arb")
    options = parser.parse_args()
    if options.paper in (None, "shortcut"):
        check_comparison()
    if options.paper in (None, "totals"):
        check_moments(3)
        check_odd_images()
    if options.paper in (None, "limits"):
        check_removal()
        check_clocks()
        check_parities()
    if options.paper is None:
        check_moments(5)
        check_five()
        check_phase_totals()
    if options.scalar:
        check_scalar()
