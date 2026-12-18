#!/usr/bin/env python3
"""Enclose the joint tail ratio, the inverse-return drift and the absolute amplitudes.

NumPy accelerates signed 64-bit integer operations. Python integers check the
range before each sweep, and fractions evaluate both return formulas exactly.
"""

from fractions import Fraction as Q
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np


spec = spec_from_file_location("threshold", Path(__file__).with_name("verify-collision-threshold-bracket.py"))
threshold = module_from_spec(spec)
spec.loader.exec_module(threshold)
G = (1, -1)
MARKS = (*threshold.NUCLEUS, G)
BOX = (14, 30000)
SCALE, DEN = threshold.SCALE, threshold.DEN
STEPS = 250


def first_hit_caps():
    source = json.loads(threshold.DEFAULT.read_text())
    assert threshold.verify(source) == source["verification"]
    original = threshold.potential_value(source["potential"])
    boundary = {MARKS[0]: 0, MARKS[1]: 0, G: SCALE}
    target = threshold.construct_potential(boundary)
    threshold.verify_potential(target, boundary)
    marked = threshold.potential_value(target)

    def caps(state):
        base = threshold.G.ceil_scaled(2*original(state))
        return base, base, threshold.G.ceil_scaled(marked(state))

    return caps


def graph_arrays(caps):
    states, rows = threshold.graph(BOX, MARKS)
    count = len(states)
    terminal = np.zeros((2, count, 3), dtype=np.int64)
    exits = np.zeros_like(terminal)
    children = np.full((2, count), count, dtype=np.intp)  # sentinel has value zero
    weight_bits = np.zeros_like(children)
    loops = np.zeros((2, count), dtype=bool)
    exit_count = 0
    for i, row in enumerate(rows):
        for e, (kind, child, weight_bit) in enumerate(row):
            weight_bits[e, i] = weight_bit
            if kind == "hit":
                terminal[e, i, child] = SCALE
            elif kind == "exit":
                exits[e, i] = caps(child)
                exit_count += 1
            elif kind == "inside":
                if i == child:
                    loops[e, i] = True
                else:
                    children[e, i] = child
            else:
                assert kind == "zero"
    assert rows[0] == [('hit', 2, 0), ('hit', 0, 1)]
    assert count == 199262
    initial = np.array([caps(state) for state in states], dtype=np.int64)
    print(f"{count} states, {exit_count} exit edges; {STEPS} outward-rounded sweeps")
    return children, weight_bits, loops, terminal, exits, initial


def matrix(arrays, weight_bounds, upper, *, count_bits=False):
    children, weight_bits, loops, terminal, exits, initial = arrays
    weights = np.array(weight_bounds, dtype=np.int64)[weight_bits]
    denom = (DEN - (weights*loops).sum(axis=0))[:, None]
    assert int(denom.min()) > 0
    boundary = terminal + exits if upper else terminal
    values = np.zeros((len(initial)+1, 3), dtype=np.int64)
    if upper:
        values[:-1] = initial
    # Each edge has one payoff: a child value, a fixed boundary, or zero.
    weight_sum = int(weights[0].max()) + int(weights[1].max())
    limit = (2**63-1-DEN)//weight_sum
    assert int(boundary.max()) <= limit
    fixed = (weights[:, :, None]*boundary).sum(axis=0)
    if upper:
        fixed += denom-1
    for _ in range(STEPS):
        assert int(values.max()) <= limit
        numerator = (fixed + weights[0, :, None]*values[children[0]]
                     + weights[1, :, None]*values[children[1]])
        values[:-1] = numerator//denom
    numerators = values[:len(MARKS)].tolist()
    print("upper" if upper else "lower", weight_bounds, numerators)
    masses = [[Q(entry, SCALE) for entry in row] for row in numerators]
    if not count_bits:
        return masses

    # At the unknown critical exponent each weight is <= (999/1000)
    # times its potential weight. Thus a first hit of length h, counted
    # h times, costs at most 370 times its potential-weight mass.
    # Indeed h*(999/1000)^h <= h*exp(-h/1000) <= 1000/e < 370.
    count_scale = SCALE//512
    assert sum(Q(1, d) for d in (1, 1, 2, 6, 24)) > Q(1000, 370)

    def rescale(x):
        return (x + (511 if upper else 0))//512

    # The forcing for a counted edge uses the ordinary mass *after*
    # that edge, including when the edge is a geometrically summed loop.
    future = []
    for edge in range(2):
        child_mass = np.where(loops[edge, :, None], values[:-1], values[children[edge]])
        future.append(rescale(boundary[edge] + child_mass))
    count_exit = rescale(370*exits) if upper else np.zeros_like(exits)
    assert weight_sum*(int(count_exit.max()) + max(int(x.max()) for x in future)) + DEN < 2**63
    count_fixed = (weights[:, :, None]*count_exit).sum(axis=0)
    counts = []
    for bit in range(2):
        fixed = count_fixed.copy()
        for edge in range(2):
            bit_weight = weights[edge]*(weight_bits[edge] == bit)
            fixed += bit_weight[:, None]*future[edge]
        if upper:
            fixed += denom-1
        values_count = np.zeros_like(values)
        if upper:
            values_count[:-1] = rescale(370*initial)
        # All three terms are nonnegative. This bound also covers rounding.
        count_limit = (2**63-1-int(fixed.max()))//weight_sum
        for _ in range(STEPS):
            assert int(values_count.max()) <= count_limit
            numerator = (fixed + weights[0, :, None]*values_count[children[0]]
                         + weights[1, :, None]*values_count[children[1]])
            values_count[:-1] = numerator//denom
        counts.append([[Q(int(x), count_scale) for x in row]
                       for row in values_count[:len(MARKS)]])
    return masses, counts


def returns(m):
    b, zero, a = m[0]
    assert zero == 0 and m[1][1] < 1
    t = m[2][1]/(1-m[1][1])
    denominator = 1-m[2][2]-t*m[1][2]
    assert denominator > 0
    ratio = a/denominator
    return ratio, b + ratio*(m[2][0]+t*m[1][0])


def root_counts(m, counts):
    g, _ = returns(m)
    t = m[2][1]/(1-m[1][1])
    v3 = (m[2][0]+t*m[1][0])/(1-m[2][2]-t*m[1][2])
    v2 = (m[1][0]+m[1][2]*v3)/(1-m[1][1])
    assert v2 < 8
    left, right = (1, g*t, g), (1, v2, v3)
    return [sum(left[i]*col[i][j]*right[j] for i in range(3) for j in range(3))
            for col in counts]


def log_bounds(x):
    """Bound log(x) by the atanh series with a geometric remainder, x >= 1."""
    z = (x-1)/(x+1)
    assert 0 <= z < 1
    terms = 16
    lo = 2*sum(z**(2*k+1)/(2*k+1) for k in range(terms))
    return lo, lo + 2*z**(2*terms+1)/((2*terms+1)*(1-z*z))


def verify_drift(lo, hi, low_b, high_b):
    """Propagate bounds for the two edge counts and the one-bit weight."""
    log_r_lo, log_r_hi = log_bounds(Q(3, 2))
    log_2_lo, log_2_hi = log_bounds(Q(2))
    lower_drift = 2*(log_r_lo*lo[1]-log_2_hi*hi[0])/high_b
    upper_drift = 2*(log_r_hi*hi[1]-log_2_lo*lo[0])/low_b
    assert Q("2.67256") < lower_drift <= upper_drift < Q("2.85506")
    assert 2*lo[1]/high_b > Q("7.1619")
    assert 2*hi[1]/low_b < Q("7.4972")
    assert log_r_lo-log_2_hi*hi[0]/lo[1] > Q("0.37315")
    assert log_r_hi-log_2_lo*lo[0]/hi[1] < Q("0.38083")


def gap_first_return(u, v):
    """Section 8.4. Update A to gamma_j^{-1} A gamma_i in address order."""
    assert len(u) == len(v) > 0 and sum(u) == sum(v)
    slope, offset = Q(3), Q(2)
    for k, (i, j) in enumerate(zip(u, v), 1):
        assert i > 0 and j > 0
        slope *= Q(2)**(j-i)
        offset = (slope + 2**j*offset - 1)/3
        assert offset.denominator % 3  # admissible on Z_3
        assert ((slope, offset) == (3, 2)) == (k == len(u))
    return len(u), sum(u)


def affine(word):
    slope, offset = Q(1), Q(0)
    for bit in map(int, word):
        slope, offset = 3**bit*slope/2, (3**bit*offset+bit)/2
    return slope, offset


def binary_first_return(word):
    """Section 8.7. Follow the unfolded carry in chronological order."""
    assert word and set(word) <= {'0', '1'}
    d, z = 1, Q(-2)
    partner_bits = []
    for i, bit in enumerate(map(int, word), start=1):
        other = (z.numerator + bit) % 2
        partner_bits.append(other)
        d += other-bit
        z = (3**other*z + Q(3)**d*bit-other)/2
        assert z.denominator % 2
        assert ((d, z) == (1, -2)) == (i == len(word))
    base, partner = affine(word), affine(partner_bits)
    assert base[0] == partner[0] and 3*base[1]+2 == 2*partner[0]+partner[1]
    return word.count("1"), len(word)


def verify_renewal_support():
    gaps = (
        gap_first_return((1,), (1,)),
        gap_first_return((5, 2, 1, 1, 4), (1, 1, 1, 8, 2)),
        gap_first_return((5, 1, 2, 1, 1, 4), (1, 1, 2, 1, 7, 2)),
    )
    binary = tuple(binary_first_return(w) for w in ("1", "000111010000", "0001110110000"))
    assert gaps == ((1, 1), (5, 13), (6, 14))
    assert binary == ((1, 1), (4, 12), (5, 13))
    # (n, H) represents log(3^n / 2^H). The third increment is the sum
    # of the first two, so both occur as differences of support points.
    for (n, h), (m, k), last in (gaps, binary):
        assert last == (n+m, h+k)
        assert h*m - n*k == -8  # independent exponent vectors (n, -h), (m, -k)
    print("PASS three first returns per law, product identities and determinants -8 (Sections 8.4 and 8.7)")


def verify_amplitudes(low_b, drift_hi, ratio_lo):
    r, q_upper = Q(3, 2), Q("2.694")
    assert low_b**24*(1-640*r**(-23)) > Q("0.80")
    assert 3**17 < 7**10  # 3^(q-1) < 7
    # Chronological connector from sigma to the reflected root.
    se, te = affine("00111")
    sf, tf = affine("10000")
    assert (se, te) == (9*sf, 3*(sf+tf)+2) and sf == Q(3, 32)
    # H(1/31) < log(4/3)/2, with H the binary entropy in nats.
    assert 31**62 * 3**31 < 30**60 * 4**31
    # Verify the printed coefficient in (8) before using it for the Haar bound.
    log_floor = Q("0.4054")
    assert log_bounds(r)[0] > log_floor
    win = Q("0.80")*log_floor/drift_hi
    num, den = q_upper.numerator-q_upper.denominator, q_upper.denominator
    coefficient = Q("0.0359")
    assert ((1-1/Q("2.693"))*win/coefficient)**den > r**num
    assert coefficient > Q(1, 28)
    a, jac = Q(1, 8), Q(1, 9)
    factor = coefficient*sf*jac*(Q(6, 31)-a)
    haar = Q("1.37e-8")
    assert (factor/haar)**den * (sf*a)**num > 1

    # Product residual. Separate the one-bit atom before applying Holder.
    alpha = Q("0.694")
    tail_mass, reciprocal_mass = 1-low_b, Q(24, 25)-2*low_b/3
    assert tail_mass < Q("0.0065") and reciprocal_mass < Q("0.30")
    residual_power = Q("0.0065")**(alpha.denominator-alpha.numerator)*Q("0.30")**alpha.numerator
    assert residual_power < Q("0.094")**alpha.denominator
    delta_lo = Q("0.174")
    assert log_bounds(Q(3))[0] - Q(4, 3)*log_bounds(Q(2))[1] > delta_lo
    assert ratio_lo*haar > Q("2.11e-9")

    def verify_weighted(energy_lo, c2, c1):
        mass = Q("0.156")*Q(27, 512)*energy_lo
        assert 0 < mass < 3  # At this lower mass, increasing alpha weakens the bound.
        assert (mass/(alpha*drift_hi*c2))**alpha.denominator * (mass/3)**alpha.numerator > 1
        assert ratio_lo*c2 > c1  # C_1/C_2 = K_1/K_2.

    # Theorem 8.6 uses Collision energy v2, Theorem 1.1.
    verify_weighted(Q(18, 25)*delta_lo, Q("2.05e-6"), Q("3.16e-7"))
    # Remark after Theorem 8.6. Check only the implication from Chuhadar's
    # external bound kappa > 0.54759 via E = 2 Delta kappa.
    verify_weighted(2*delta_lo*Q("0.54759"), Q("4.175e-6"), Q("6.45e-7"))


def verify_weights(q, floors):
    for bit, value in enumerate(floors):
        threshold.compare_weight(Q(value, DEN), q, bit, False)
        threshold.compare_weight(Q(value+1, DEN), q, bit, True)
    return tuple(value+1 for value in floors)


def main():
    verify_renewal_support()
    low_q, high_q = Q("2.693495"), Q("2.693549")
    low_weights, high_weights = (15458851, 99352699), (15458272, 99354874)
    low_ceil = verify_weights(low_q, low_weights)
    high_ceil = verify_weights(high_q, high_weights)
    assert threshold.LEFT < low_q < high_q < threshold.RIGHT

    arrays = graph_arrays(first_hit_caps())
    _, low_q_upper = returns(matrix(arrays, low_ceil, upper=True))
    _, high_q_lower = returns(matrix(arrays, high_weights, upper=False))
    assert low_q_upper < Q("0.99999744") < 1 < Q("1.00000026") < high_q_lower
    # w_0 decreases and w_1 increases. These mixed endpoints enclose every
    # first-return entry at the same unknown critical exponent.
    low_m, low_c = matrix(arrays, (high_weights[0], low_weights[1]), upper=False, count_bits=True)
    high_m, high_c = matrix(arrays, (low_ceil[0], high_ceil[1]), upper=True, count_bits=True)
    lower, _ = returns(low_m)
    upper, _ = returns(high_m)
    ratio_lo = Q("0.15459429")
    assert ratio_lo < lower < upper < Q("0.15460462")
    print(f"Exact ratio bounds: {lower} < K_1/K_2 < {upper} (endpoint weights strictly rounded)")
    print("PASS 2.693495 < q_* < 2.693549; 0.15459429 < K_1/K_2 < 0.15460462")
    # Section 8.8 starts from the same certified intervals. The series
    # for the first marginal has first term 3/4 and common ratio -1/4.
    d1 = Q(3, 4) / (1 + Q(1, 4))
    d2 = 4*d1
    assert (d1, d2) == (Q(3, 5), Q(12, 5)) and d1 + d2 == 3
    assert Q("6.468") < 1/upper < 1/lower < Q("6.469")
    assert Q("1.6170") < d1/(d2*upper) < d1/(d2*lower) < Q("1.6172")
    assert Q("0.74251") < 2/high_q < 2/low_q < Q("0.74253")
    print("PASS 1.6170 < K_2/(4 K_1) < 1.6172 and 0.74251 < 2/q_* < 0.74253")
    lo, hi = root_counts(low_m, low_c), root_counts(high_m, high_c)
    verify_drift(lo, hi, low_m[0][0], high_m[0][0])
    # Repeat using only the printed counts and the bit-weight grid of §8.5.
    printed_lo = (Q("0.132421"), Q("3.557893"))
    printed_hi = (Q("0.165822"), Q("3.724301"))
    assert all(printed_lo[e] < lo[e] <= hi[e] < printed_hi[e] for e in (0, 1))
    low_b, high_b = Q(low_weights[1], DEN), Q(high_ceil[1], DEN)
    assert (low_b, high_b) == (Q("0.99352699"), Q("0.99354875"))
    verify_drift(printed_lo, printed_hi, low_b, high_b)
    print("PASS printed six-decimal counts imply all three intervals in Proposition 8.5")
    verify_amplitudes(low_b, Q("2.85506"), ratio_lo)
    print("PASS 2.67256 < mu < 2.85506; K_2 > 1.37e-8; C_2 > 2.05e-6")
    print("PASS K_1 > 2.11e-9; C_1 > 3.16e-7")
    print("PASS assuming Chuhadar's kappa > 0.54759: C_2 > 4.175e-6; C_1 > 6.45e-7")
    print("PASS 7.1619 < mean gap depth < 7.4972; 0.37315 < mu/m < 0.38083")


if __name__ == "__main__":
    main()
