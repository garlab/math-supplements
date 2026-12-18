#!/usr/bin/env python3
"""Exact checks for the weighted carry entrance bound in weighted-occupation.tex.

The exterior drift has an all-scale proof for 2 <= q <= 3. Finite path
checks here use the rational endpoint weights q=2,3. Integer comparisons
verify the Section 7.3 constants for 8/3 <= q = 2p <= 27/10.
Occupation after entrance requires a separate supersolution.
"""

import argparse
from collections import defaultdict
from fractions import Fraction as Q
import hashlib
from itertools import combinations
import json
from pathlib import Path


TARGET = (1, Q(-1))
RADIUS = 41


def power3(d):
    return Q(3**max(d, 0), 3**max(-d, 0))


def step(state, bit):
    d, z = state
    partner = bit ^ (z.numerator & 1)
    following_d = d+partner-bit
    following_z = (3**partner*z+power3(following_d)*bit-partner)/2
    assert (following_z*3**max(0, -following_d)).denominator == 1
    return (following_d, following_z), partner


def cleared_step(state, bit):
    """Independent calculation on integer numerators."""
    d, z = state
    ell = max(0, -d)
    j = z*3**ell
    assert j.denominator == 1
    j = j.numerator
    partner = bit ^ (j & 1)
    following_d = d+partner-bit
    following_ell = max(0, -following_d)
    numerator = (3**(partner+following_ell-ell)*j
                 + 3**(following_d+following_ell)*bit
                 - 3**following_ell*partner)
    assert numerator % 2 == 0
    return (following_d, Q(numerator//2, 3**following_ell)), partner


def height(state):
    d, z = state
    return abs(z)/(1+power3(d))


def gauge(state, sigma):
    return min(Q(1), power3(state[0]))**sigma


def potential(state, sigma):
    d, z = state
    return (power3(d)/abs(z))**sigma*(1-Q(10)/height(state))


def check_exterior():
    # The first rational function decreases for W>1; the second increases.
    first = Q(41*(2*41-1), 40**2)
    second = 10*(Q(4*41**3, 3*42**3)-1)
    assert first-second == -Q(14572657, 44452800) < 0
    states = []
    for d in range(-6, 7):
        for scale in (41, 42, 80, 200):
            for sign in (-1, 1):
                for offset in (-1, 0, 1):
                    j = sign*scale*(1+3**abs(d))+offset
                    state = (d, Q(j, 3**max(0, -d)))
                    if height(state) >= RADIUS:
                        states.append(state)
    comparisons = transitions = 0
    for sigma in (1, 2):
        weights = (Q(1, 2**(sigma+1)), Q(3**sigma, 2**(sigma+1)))
        for state in states:
            a = power3(state[0])
            total = Q(0)
            homogeneous_correction = Q(0)
            for bit, weight in enumerate(weights):
                following, partner = step(state, bit)
                assert (following, partner) == cleared_step(state, bit)
                following_a = power3(following[0])
                assert height(following) >= height(state)/2-Q(1, 2) >= 20
                # Weighted homogeneous h1 ratio is exactly 1/2, at both parities.
                h1_ratio = Q(2**sigma, 3**(sigma*bit))
                assert weight*h1_ratio == Q(1, 2)
                homogeneous_correction += Q(1+following_a, 3**partner*(1+a))
                total += weight*potential(following, sigma)
                transitions += 1
            assert homogeneous_correction == Q(4, 3)
            assert total <= potential(state, sigma)
            comparisons += 1
    return dict(states=len(states), drift_comparisons=comparisons,
                independent_transition_comparisons=transitions,
                rational_drift_margin=[14572657, 44452800])


def check_entrance_paths():
    cases = arrivals = 0
    for sigma in (1, 2):
        weights = (Q(1, 2**(sigma+1)), Q(3**sigma, 2**(sigma+1)))
        for d in (-2, 0, 2):
            for scale in (41, 80):
                for sign in (-1, 1):
                    start = (d, Q(sign*scale*(1+3**abs(d)), 3**max(0, -d)))
                    active = {start: Q(1)}
                    entrance = entrance_potential = Q(0)
                    for _ in range(9):
                        following_mass = defaultdict(Q)
                        for state, mass in active.items():
                            for bit, weight in enumerate(weights):
                                following, _ = step(state, bit)
                                flow = mass*weight
                                if height(following) < RADIUS:
                                    assert height(following) >= 20
                                    entrance += flow*gauge(following, sigma)
                                    entrance_potential += flow*potential(following, sigma)
                                    arrivals += 1
                                else:
                                    following_mass[following] += flow
                        active = following_mass
                        retained = sum((mass*potential(state, sigma)
                                        for state, mass in active.items()), Q(0))
                        assert entrance_potential+retained <= potential(start, sigma)
                    bound = min(8*gauge(start, sigma),
                                2*82**sigma*(power3(d)/abs(start[1]))**sigma)
                    assert entrance <= bound
                    cases += 1
    # Exterior control alone cannot certify interior occupation.
    assert step((1, Q(-2)), 1)[0] == (1, Q(-2))
    assert step((1, Q(-2)), 0)[0] == TARGET
    assert Q(9, 8) > 1  # q=3 has a divergent interior loop.
    return dict(cases=cases, maximum_time=9, first_entrance_edges=arrivals,
                rational_exponents=[2, 3])


def word_data(word):
    height_sum = numerator = 0
    for i, gap in enumerate(word):
        numerator = 2**gap*numerator+3**i
        height_sum += gap
    return height_sum, numerator


def word_from_bits(bits):
    points = [0]+[len(bits)-j for j in reversed(range(len(bits))) if bits[j]]
    return tuple(b-a for a, b in zip(points, points[1:]))


def check_word_pairs(cap=9, carry_cap=15):
    words = defaultdict(list)
    for h in range(1, cap+1):
        for n in range(1, h+1):
            for cuts in combinations(range(1, h), n-1):
                points = (0, *cuts, h)
                word = tuple(b-a for a, b in zip(points, points[1:]))
                words[n].append((word, *word_data(word)))
    direct = set()
    pairs = 0
    for n, row in words.items():
        for u, hu, au in row:
            for v, hv, av in row:
                h = max(hu, hv)
                carry, remainder = divmod(2**h+3*2**(h-hu)*au-2**(h-hv)*av, 3**n)
                if remainder:
                    continue
                eu, fv = [0]*h, [0]*h
                for word, bits in ((u, eu), (v, fv)):
                    used = 0
                    for gap in word:
                        used += gap
                        bits[h-used] = 1
                state = (1, Q(-carry))
                for e, f in zip(eu, fv):
                    state, partner = step(state, e)
                    assert partner == f
                assert state == TARGET and (eu[0] or fv[0])
                b = abs(hu-hv)
                assert hu+hv == 2*h-b
                assert (b == 0) == (carry % 2 == 0)
                assert word_from_bits(eu) == u and word_from_bits(fv) == v
                # Square the q=3 coefficient to remove the half-integer exponent.
                assert Q(3**(4*n), 2**(3*(hu+hv))) == 2**(3*b)*Q(3**(2*n), 2**(3*h))**2
                pairs += 1
                if abs(carry) <= carry_cap:
                    direct.add((carry, u, v))
    reverse = set()
    for carry in range(-carry_cap, carry_cap+1):
        active = [((1, Q(-carry)), (), ())]
        for time in range(1, cap+1):
            following_paths = []
            for state, eword, fword in active:
                for bit in (0, 1):
                    following, partner = step(state, bit)
                    if time == 1 and not (bit or partner):
                        continue
                    ew, fw = (*eword, bit), (*fword, partner)
                    following_paths.append((following, ew, fw))
                    if following == TARGET:
                        reverse.add((carry, word_from_bits(ew), word_from_bits(fw)))
            active = following_paths
    assert direct == reverse
    digest = hashlib.sha256(repr(sorted(direct)).encode()).hexdigest()
    return dict(maximum_word_height=cap, carry_cap_for_reverse_enumeration=carry_cap,
                admissible_word_pairs=pairs, independently_recovered_pairs=len(direct),
                recovered_pairs_sha256=digest)


def parity_numerator(bits):
    numerator = count = 0
    for time, bit in enumerate(bits):
        if bit:
            numerator = 3*numerator+2**time
            count += 1
    return numerator, count


def check_prefixes():
    cases = 0
    for b in range(1, 15):
        carries = set(range(-9, 10, 2))
        for scale in (1, 2, 4, 100):
            for sign in (-1, 1):
                carries.update((sign*scale*2**b-1, sign*scale*2**b+1))
        for carry in sorted(carries):
            for delayed in ('base', 'partner'):
                state = (1, Q(-carry))
                eword, fword = [], []
                for time in range(b+1):
                    prescribed = int(time == b)
                    bit = prescribed if delayed == 'base' else prescribed ^ (state[1].numerator & 1)
                    state, partner = step(state, bit)
                    eword.append(bit)
                    fword.append(partner)
                assert eword[0] or fword[0]
                numerator_e, k_e = parity_numerator(eword)
                numerator_f, k_f = parity_numerator(fword)
                re, rf = Q(numerator_e, 3**k_e), Q(numerator_f, 3**k_f)
                assert 0 <= re <= Q(2**(b+1), 6)
                assert 0 <= rf <= Q(2**(b+1), 6)
                a, z = power3(state[0]), state[1]
                if delayed == 'base':
                    assert k_e == 1 and k_f >= 1 and state[0] == k_f
                    assert z/a == Q(1, 2)-Q(carry, 2**(b+1))-rf/2**(b+1)
                    if abs(carry) > 2**(b+2):
                        assert abs(z/a) >= Q(abs(carry), 2**(b+2))
                else:
                    assert k_f == 1 and k_e >= 1 and state[0] == 2-k_e
                    assert z == -Q(3*carry, 2**(b+1))+9*re/2**(b+1)-Q(1, 2)
                    assert k_e+min(0, 2-k_e) <= 2
                    if abs(carry) > 2**(b+2):
                        assert abs(z) >= Q(abs(carry), 2**b)
                cases += 1
    for carry in range(-40, 41, 2):
        state, partner = step((1, Q(-carry)), 1)
        assert partner == 1 and state == (1, Q(2-3*carry, 2))
        if abs(carry) > 4:
            assert Q(3, abs(state[1])) <= Q(4, abs(carry))
        cases += 1
    return dict(prefix_cases=cases, maximum_height_difference=14)


def check_constants():
    lo, hi = Q(8, 3), Q(27, 10)
    assert Q(3, 2) < lo-1 < hi-1 < 2
    # The prefix multiplier 3^(2(q-1)) 2^(-q) increases with q.
    n, d = hi.numerator, hi.denominator
    assert 3**(2*(n-d)) < 7**d * 2**n
    # The height ratio 2^(1-p) decreases with p and starts at 2^(-1/3).
    ratio = Q(4, 5)
    assert 1-lo/2 == -Q(1, 3) and ratio**3 > Q(1, 2)
    exterior = 2*(2*RADIUS)**2
    source = exterior*7
    total = 56*source/(1-ratio)
    assert exterior == 13448 and source == 94136 and total == 26358080
    return dict(q_interval=[str(lo), str(hi)], exterior_constant=exterior,
                source_constant=source, height_tail_constant=int(total),
                height_tail_ratio=[ratio.numerator, ratio.denominator])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-json', type=Path)
    args = parser.parse_args()
    results = {}
    for name, check in [('exterior', check_exterior), ('entrance', check_entrance_paths),
                        ('word_pairs', check_word_pairs), ('prefixes', check_prefixes),
                        ('constants', check_constants)]:
        results[name] = check()
        print(f'PASS {name}: {json.dumps(results[name], sort_keys=True)}', flush=True)
    result = dict(source=Path(__file__).name,
        scope='Finite examples at q=2,3 and exact comparisons for the uniform entrance bound on [8/3,27/10]. No occupation after entrance is certified.',
        checks=results,
        proof_reference='Collision energy, Section 7.3 (weighted-occupation.tex), prefix and entrance mass bounds.')
    if args.write_json:
        args.write_json.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
