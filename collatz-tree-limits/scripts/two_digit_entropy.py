#!/usr/bin/env python3
"""Certify the three finite inequalities in the two-digit growth proof."""

from fractions import Fraction
from math import isqrt

from flint import acb, arb, ctx

from dyadic_resolvent import enclosed_depth


def child_probabilities():
    """Enclose the actual even-root law at the irrational tree bias."""
    scale = 2**48
    bias_lo = (isqrt(21 * scale**2) - 3 * scale) // 2
    bias_hi = bias_lo + 1
    assert (2 * bias_lo + 3 * scale)**2 < 21 * scale**2 < (2 * bias_hi + 3 * scale)**2
    low = [0, 2 * scale**2 // (scale + bias_hi),
           2 * bias_lo * scale // (scale + bias_lo)]
    high = [0, (2 * scale**2 + scale + bias_lo - 1) // (scale + bias_lo),
            (2 * bias_hi * scale + scale + bias_hi - 1) // (scale + bias_hi)]
    for k in range(2, 11):
        child_lo, child_hi = enclosed_depth(low, high, k, bias_lo, bias_hi, scale)
        if k == 10:
            modulus = 3**(k - 1)
            for x in range(3**k):
                if x % 3:
                    parent = x % modulus
                    assert 199 * high[parent] < 200 * child_lo[x]
                    assert 200 * child_hi[x] < 201 * low[parent]
        low, high = child_lo, child_hi
    print('PASS depth 10: all 39366 normalized child probabilities in (199/200, 201/200)')


def nine_point_entropy():
    """Bound the variational formula on the entire unit square."""
    grid = 40
    angles = [2 * arb.pi() * j / 9 for j in range(9)]
    coarse_cos = [(3 * angle).cos() for angle in angles]
    fine_cos = [angle.cos() for angle in angles]
    correction = arb(1) / (2 * grid**2)
    cap = arb(2241) / 1000
    maximum = arb(0)
    for i in range(grid + 1):
        x = arb(i) / grid
        for j in range(grid + 1):
            y = arb(j) / grid
            mass = sum((2 * x * a + 2 * y * b).exp()
                       for a, b in zip(coarse_cos, fine_cos))
            maximum = maximum.max(mass.log() - x*x - y*y + correction)
    slack = cap - maximum
    assert arb('0.00028975') < slack < arb('0.00028976')
    print('PASS nine-point entropy bound 2.241, including the grid interpolation error')
    print('Slack above the corrected grid maximum:', slack)


def two_digit_convolution_examples():
    """Check the Fourier normalization and weighted fibre denominators directly."""
    def info(p):
        coarse = [sum(p[i::3]) for i in range(3)]
        return 3 * sum((v - coarse[i % 3] / 3)**2 / coarse[i % 3]
                       for i, v in enumerate(p) if coarse[i % 3])

    def probability(weights):
        return [Fraction(v, sum(weights)) for v in weights]

    def ball(q):
        return arb(q.numerator) / q.denominator

    frequencies = [j for j in range(1, 9) if j % 3]
    angles = [2 * arb.pi() * j / 9 for j in range(9)]
    for weights in ([7, 1, 3, 9, 0, 4, 1, 0, 2], [1, 5, 0, 2, 5, 3, 0, 1, 2]):
        a = probability(weights)
        for values in ([1, 9, 2, 4, 1, 4, 1, 3, 2], [8, 0, 1, 1, 5, 1, 0, 1, 4]):
            b = probability(values)
            coarse = [sum(b[i::3]) for i in range(3)]
            output = [sum(a[j] * b[(i-j) % 9] for j in range(9)) for i in range(9)]
            moments = []
            for t in frequencies:
                real = sum(ball(v) * angles[(t*j) % 9].cos() for j, v in enumerate(a))
                imag = sum(ball(v) * angles[(t*j) % 9].sin() for j, v in enumerate(a))
                moments.append(real**2 + imag**2)
            lhs = ball(info(output) * min(coarse))
            assert any(lhs < moment * ball(info(b) * max(coarse)) for moment in moments)
    print('PASS two-digit convolution examples with nonuniform lower digits')


def linear_integral(end):
    return (end - 1) * arb(3).log() - 4 * arb(2).log() / 3 * (end - 1 - end.log())


def sharp_one_digit_integral(end):
    """Leen's concave envelope at exponent one switches branches at t = 4/3."""
    def entropy(t, analytic):
        u = (1 - 1/t).sqrt(analytic=analytic)
        p, q = (1 + 2*u) / 3, (1 - u) / 3
        return -p*p.log(analytic=analytic) - 2*q*q.log(analytic=analytic)

    split = arb(4) / 3
    integral = acb.integral(entropy, split, end)
    assert integral.is_finite() and integral.imag.contains(0)
    return linear_integral(split) + integral.real


def entropy_budget():
    z = (arb(21).sqrt() - 3) / 2
    c, d = arb(3023) / 1000, arb(8) / 5
    log2, log3 = arb(2).log(), arb(3).log()
    c_star = log2 / ((1-z) * log3)
    assert arb('0.00003393') < c - c_star < arb('0.00003394')
    surplus = -(1-z).log() - z * z.log() / (1-z) - log3
    price = (linear_integral(d)
             + arb(2241) / 2000 * (c-d)
             - arb(199) / 200 * (c-d-(c/d).log()))
    # For 0 <= v <= 1, v - v**(1+eps) <= eps/e < eps/2.
    upper = price + (c-1) / 2000
    assert upper < arb(1351689) / 1000000
    assert surplus > arb(1355702) / 1000000
    assert arb('0.00401461') < surplus - upper < arb('0.00401463')
    sharp = sharp_one_digit_integral(c)
    limiting_excess = sharp_one_digit_integral(c_star) - surplus
    assert arb('0.0003389736') < sharp - surplus < arb('0.0003389737')
    assert arb('0.0003235791') < limiting_excess < arb('0.0003235792')
    print('PASS information exponent 1.001')
    print('Admissibility margin c - c_*:', c - c_star)
    print('Entropy surplus:', surplus)
    print('Linear one-digit integral at exponent one:', linear_integral(c))
    print('Sharp one-digit integral at exponent one:', sharp)
    print('Sharp one-digit excess at c_*:', limiting_excess)
    print('Two-digit integral at exponent one:', price)
    print('Upper bound on the two-digit integral at exponent 1.001:', upper)
    print('Enclosure of the certified margin:', surplus - upper)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O or -OO so the certificate assertions execute.')
    ctx.prec = 128
    child_probabilities()
    nine_point_entropy()
    two_digit_convolution_examples()
    entropy_budget()
