#!/usr/bin/env python3
"""Independently check the short scalar certificate for Leen's quarter law.

The logarithm enclosure uses -log(1-u), unlike Leen's atanh
series. All assertions use exact fractions. Also check the carry inequality
and the ceiling endpoints in the averaging lemma on finite examples.
Source: David Leen, Tilted 3-adic Syracuse laws, v1 (9 October 2026),
https://doi.org/10.5281/zenodo.23268832.
These finite checks do not replace the analytic proof of absolute continuity.
No third-party code is imported.
"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import product


@lru_cache(maxsize=None)
def log_bounds(x):
    """Enclose log(x), x >= 1, by 128 terms and a geometric tail bound."""
    assert x >= 1
    u = 1 - 1 / x
    lower = sum((u**j / j for j in range(1, 129)), F(0))
    upper = lower + u**129 / (129 * (1 - u))
    return lower, upper


def scalar_certificate():
    c, a, delta, kappa = F(101, 40), F(4001, 1000), F(1, 2000), F(41, 40)
    lo2, hi2 = log_bounds(F(2))
    lo3, hi3 = log_bounds(F(3))
    _, hic = log_bounds(c)
    lo43, _ = log_bounds(F(4, 3))
    assert a > 4 and delta > 0 and kappa > 1
    for x in (F(2), F(3), c, F(4, 3)):
        lower, upper = log_bounds(x)
        assert 0 <= upper - lower < F(1, 10**23)

    # c log(3) - a log(2) - delta > 0 supplies the prefix margin.
    prefix_lower = c * lo3 - a * hi2 - delta
    # A_L(c) = (c-1)log(3) - (4/3)log(2)((c-1)-log(c)).
    # Expand the product before enclosing each signed term.
    tangent_upper = (c - 1) * hi3 - F(4, 3) * (c - 1) * lo2
    tangent_upper += F(4, 3) * hi2 * hic
    surplus_lower = 4 * lo43
    rate_margin_lower = surplus_lower - kappa * tangent_upper
    assert prefix_lower > F(1, 5000)
    assert rate_margin_lower > F(1, 1600)
    print("PASS: prefix margin > 1/5000; entropy margin > 1/1600")
    print("PASS: kappa = 41/40 > 1 (summable information bound)")
    print("Display only: margins", float(prefix_lower), float(rate_margin_lower))


def normalize(weights):
    total = sum(weights)
    return tuple(F(w, total) for w in weights)


def information(law):
    """J_h for a law on Z/(3^h): condition on the h-1 low ternary digits."""
    size = len(law)
    assert size % 3 == 0 and sum(law) == 1
    parents = size // 3
    answer = F(0)
    for x in range(parents):
        children = [law[x + j * parents] for j in range(3)]
        mass = sum(children)
        if mass:
            answer += 3 * sum(p * p for p in children) / mass - mass
    assert 0 <= answer <= 2
    return answer


def carry_checks():
    count = 0
    for h in (1, 2, 3):
        size = 3**h
        laws = [normalize(w) for w in (
            [1] * size,
            [int(x == 0) for x in range(size)],
            [int(x == size - 1) for x in range(size)],
            [1 + x % 5 for x in range(size)],
            [int(x % 3 == 0) for x in range(size)],
        )]
        for left, right in product(laws, repeat=2):
            convolution = tuple(sum(left[x] * right[(y - x) % size]
                                    for x in range(size)) for y in range(size))
            assert information(convolution) <= information(left) * information(right) / 2
            count += 1
    print(f"PASS: {count} exact carry-inequality examples (finite checks only)")


def ceil_fraction(x):
    return -(-x.numerator // x.denominator)


def averaging_endpoints():
    count = 0
    for t, start, factor in product(
        (F(6, 5), F(4, 3), F(3, 2), F(2), F(5, 2)), (2, 3, 5), (1, 2, 3)
    ):
        stop = factor * start
        for digit in range(2, ceil_fraction(t * stop) + 1):
            selected = []
            for r in range(start, stop + 1):
                by_ceilings = ceil_fraction((t - 1) * r) < digit <= ceil_fraction(t * r)
                by_interval = F(digit - 1) / t < r <= F(digit - 1) / (t - 1)
                assert by_ceilings == by_interval
                if by_ceilings:
                    selected.append(r)
                count += 1
            weight = sum((F(1, r) for r in selected), F(0))
            # Using the lower enclosure makes this finite check stronger.
            assert weight <= F(1, start) + log_bounds(t / (t - 1))[0]
    print(f"PASS: {count} exact averaging endpoints and their harmonic bounds")


if __name__ == "__main__":
    scalar_certificate()
    carry_checks()
    averaging_endpoints()
