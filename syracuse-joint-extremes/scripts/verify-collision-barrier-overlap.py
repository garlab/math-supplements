#!/usr/bin/env python3
"""Exact finite crossing-cover checks for paper/syracuse-collision-energy/weighted-occupation.tex.

Crossing covers include every gap that can cross by the stated depth.
Geometric laws fold the entire infinite alphabet. All retained numerical
intervals are rounded from exact fractions; no floating arithmetic is used.
"""

import argparse
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
import hashlib
from itertools import combinations, product
import json
from pathlib import Path


def mod(value, modulus):
    value = Q(value)
    return value.numerator*pow(value.denominator, -1, modulus) % modulus


def word_data(word):
    height = numerator = 0
    for i, gap in enumerate(word):
        numerator = (numerator << gap)+3**i
        height += gap
    return height, numerator


def crossing_words(depth, threshold):
    """Enumerate all first crossings; future feasibility bounds every gap."""
    threshold = Q(threshold)
    if threshold < 1:
        return [((), 0, 0)]
    last_height = ((3**depth*threshold.denominator-1)
                   // threshold.numerator).bit_length()-1
    found = []

    def visit(word, height, numerator):
        n = len(word)
        if Q(3**n, 2**height) > threshold:
            found.append((word, height, numerator))
            return
        if n == depth:
            return
        cap = last_height-(depth-n-1)-height
        for gap in range(1, cap+1):
            visit((*word, gap), height+gap, (numerator << gap)+3**n)

    visit((), 0, 0)
    return found


def crossings_by_compositions(depth, threshold):
    """Independent complete composition enumeration, used at small depths."""
    out = set()
    for n in range(1, depth+1):
        height = n
        while Q(3**n, 2**height) > threshold:
            for cuts in combinations(range(1, height), n-1):
                points = (0, *cuts, height)
                word = tuple(b-a for a, b in zip(points, points[1:]))
                prefix_height = 0
                for k, gap in enumerate(word[:-1], 1):
                    prefix_height += gap
                    if Q(3**k, 2**prefix_height) > threshold:
                        break
                else:
                    out.add(word)
            height += 1
    return out


def crossing_mass_by_height(depth, threshold):
    """Count first crossings using only (length,height), not words/residues."""
    cap = ((3**depth*threshold.denominator-1)
           // threshold.numerator).bit_length()-1
    active = {0: 1}
    mass = Q(0)
    for n in range(1, depth+1):
        following = defaultdict(int)
        for height, count in active.items():
            for new_height in range(height+1, cap-(depth-n)+1):
                if Q(3**n, 2**new_height) > threshold:
                    mass += count*Q(3**n, 4**new_height)
                else:
                    following[new_height] += count
        active = following
    return mass


def canonical_balls(words, depth):
    balls = [set() for _ in range(depth+1)]
    for word, height, numerator in sorted(words, key=lambda row: len(row[0])):
        n = len(word)
        residue = mod(Q(numerator, 2**height), 3**n)
        if not any(residue % 3**j in balls[j] for j in range(n)):
            balls[n].add(residue)
    return balls


def mark_words(words, depth):
    out = bytearray(3**depth)
    for word, height, numerator in words:
        modulus = 3**len(word)
        residue = mod(Q(numerator, 2**height), modulus)
        for y in range(residue, len(out), modulus):
            out[y] = 1
    return out


def ball_intersection(left, right):
    result = Q(0)
    for n, row in enumerate(left):
        result += Q(sum(any(y % 3**j in right[j]
                            for j in range(min(n+1, len(right))))
                        for y in row), 3**n)
    for n, row in enumerate(right):
        result += Q(sum(any(y % 3**j in left[j]
                            for j in range(min(n, len(left))))
                        for y in row), 3**n)
    return result


def fraction_data(value):
    return [value.numerator, value.denominator]


def check_covers():
    records = []
    total_words = oracle_words = 0
    for depth in (4, 6, 8, 10, 12):
        previous = None
        for threshold in map(Q, (1, Q(5, 4), 2, 4, 8)):
            words = crossing_words(depth, threshold)
            total_words += len(words)
            if depth <= 6:
                direct = crossings_by_compositions(depth, threshold)
                assert {row[0] for row in words} == direct
                oracle_words += len(direct)
            critical_mass = Q(0)
            ball_sum = Q(0)
            for word, height, numerator in words:
                n = len(word)
                assert word_data(word) == (height, numerator)
                coefficient = Q(3**n, 2**height)
                weight = Q(3**n, 4**height)
                assert threshold < coefficient <= Q(3, 2)*threshold
                assert word[-1] == 1
                assert weight/coefficient**2 == Q(1, 3**n)
                critical_mass += weight
                ball_sum += Q(1, 3**n)
            assert critical_mass == crossing_mass_by_height(depth, threshold)
            assert critical_mass <= 1
            marked = mark_words(words, depth)
            if previous is not None:
                assert all(not x or y for x, y in zip(marked, previous))
            previous = marked
            balls = canonical_balls(words, depth)
            mass = sum((Q(len(row), 3**n) for n, row in enumerate(balls)), Q(0))
            assert mass == Q(sum(marked), len(marked)) <= ball_sum <= threshold**-2
            preimage = [set() for _ in balls]
            for n in range(1, len(balls)):
                preimage[n-1].update((y-1)//3 for y in balls[n] if y % 3 == 1)
            joint = ball_intersection(balls, preimage)
            direct_joint = Q(sum(marked[y] and marked[(1+3*y) % len(marked)]
                                 for y in range(len(marked))), len(marked))
            assert joint == direct_joint
            records.append(dict(depth=depth, threshold=fraction_data(threshold),
                first_crossings=len(words), retained_balls=sum(map(len, balls)),
                cover_mass=fraction_data(mass), joint_cover=fraction_data(joint),
                critical_survival=fraction_data(1-critical_mass),
                later_joint_error_upper=fraction_data(4*(1-critical_mass)/threshold**2)))
    # Squaring twice proves sqrt(3)/(2sqrt(2)-1) < 19/20.
    assert 2*1444**2 < 2049**2
    return records, total_words, oracle_words


def two_power(k):
    return Q(2**max(k, 0), 2**max(-k, 0))


def affine(state, value):
    k, c = state
    return 3*two_power(k)*value+c


def descendant(state, a, b):
    k, c = state
    if mod(2**b*c-1, 3):
        return None
    new = (k+b-a, two_power(k+b-a)+(2**b*c-1)/3)
    assert new[1].denominator & (new[1].denominator-1) == 0
    old_l, new_l = max(0, -k), max(0, -new[0])
    j = c*2**old_l
    assert j.denominator == 1 and b+new_l-old_l >= 1
    cleared, remainder = divmod(2**(b+new_l-old_l)*j.numerator-2**new_l, 3)
    assert remainder == 0
    assert new[1]*2**new_l == 2**(new[0]+new_l)+cleared
    for z in (Q(-2), Q(0), Q(5, 7)):
        assert (2**b*affine(state, (1+3*z)/2**a)-1)/3 == affine(new, z)
    return new


def check_kernel():
    weight = Q(5, 12)
    states = ((0, Q(1)), (0, Q(2)), (0, Q(0)),
              (-1, Q(1, 2)), (-1, Q(43, 2)), (2, Q(-4)))
    transitions = 0

    @lru_cache(None)
    def kernel(depth, state):
        nonlocal transitions
        if depth == 0:
            return Q(1)
        total = Q(0)
        for a, b in product(range(1, 4), repeat=2):
            new = descendant(state, a, b)
            transitions += 1
            if new is not None:
                total += weight**(a+b)*kernel(depth-1, new)/3
        return total

    checked = 0
    for depth in range(4):
        modulus = 3**depth
        values = [Q(0)]*modulus
        for word in product(range(1, 4), repeat=depth):
            height, numerator = word_data(word)
            residue = mod(Q(numerator, 2**height), modulus)
            values[residue] += weight**height
        for state in states:
            direct = sum((values[y]*values[mod(affine(state, y), modulus)]
                          for y in range(modulus)), Q(0))/modulus
            assert direct == kernel(depth, state)
            checked += 1
    return checked, transitions


def cyclic_law_step(previous, denominator, a):
    """Full alphabet via one exact cyclic recurrence on the units."""
    u, v = a.numerator, a.denominator
    modulus = 3*len(previous)
    period = 2*len(previous)
    units, forcing = [], []
    y = 1
    for _ in range(period):
        units.append(y)
        forcing.append(previous[((2*y-1)//3) % len(previous)] if y % 3 == 2 else 0)
        y = 2*y % modulus
    assert y == 1 and len(set(units)) == period
    multiplier = v**period-u**period
    numerator = 0
    u_power = 1
    for value in forcing:
        numerator = v*numerator+u_power*value
        u_power *= u
    initial = 3*(v-u)*numerator
    out = [0]*modulus
    after = initial
    for y, value in reversed(list(zip(units, forcing))):
        numerator = u*after+3*(v-u)*multiplier*value
        after, remainder = divmod(numerator, v)
        assert remainder == 0
        out[y] = after
    assert after == initial
    new_denominator = denominator*multiplier
    assert sum(out) == modulus*new_denominator
    for y in range(len(previous)):
        assert sum(out[y+j*len(previous)] for j in range(3)) == 3*multiplier*previous[y]
    return out, new_denominator


def folded_law_step(previous, a):
    """Independent full-gap folding over the order of two modulo 3**n."""
    modulus = 3*len(previous)
    period = 2*len(previous)
    out = [Q(0)]*modulus
    for gap in range(1, period+1):
        coefficient = 3*(1-a)*a**(gap-1)/(1-a**period)
        power = pow(2, gap, modulus)
        for y in range(modulus):
            residue = (power*y-1) % modulus
            if residue % 3 == 0:
                out[y] += coefficient*previous[residue//3]
    return out


def decimal_interval(value, digits=12):
    scale = 10**digits
    lower = value.numerator*scale//value.denominator
    return dict(lower_numerator=lower, upper_numerator=lower+1, denominator=scale)


def check_full_laws():
    records = []
    folded_entries = 0
    for a, last in ((Q(5, 12), 8), (Q(1, 2), 5), (Q(2, 5), 5)):
        previous, denominator = [1], 1
        previous_energy = Q(1)
        for depth in range(1, last+1):
            current, new_denominator = cyclic_law_step(previous, denominator, a)
            modulus = len(current)
            energy = Q(sum(x*x for x in current), modulus*new_denominator**2)
            overlap = Q(sum(current[y]*current[(1+3*y) % modulus]
                            for y in range(modulus)), modulus*new_denominator**2)
            assert (1+a)*energy == 3*(1-a)*previous_energy+2*a*overlap
            if depth <= 4:
                folded = folded_law_step([Q(x, denominator) for x in previous], a)
                assert folded == [Q(x, new_denominator) for x in current]
                folded_entries += len(folded)
            digest = hashlib.sha256()
            for integer in (new_denominator, *current):
                data = integer.to_bytes(max(1, (integer.bit_length()+7)//8), 'big')
                digest.update(len(data).to_bytes(4, 'big'))
                digest.update(data)
            records.append(dict(parameter=fraction_data(a), depth=depth,
                energy=decimal_interval(energy), overlap=decimal_interval(overlap),
                common_denominator_bits=new_denominator.bit_length(),
                law_sha256=digest.hexdigest()))
            previous, denominator, previous_energy = current, new_denominator, energy
    return records, folded_entries


def check_cover_exponents():
    # Section 7.5, proof of Theorem 7.1, for the moment of order 5/2.
    alpha, m, epsilon = Q(199, 200), 128, Q(1, 10)
    assert alpha * Q(8, 3) == Q(199, 75) > Q(5, 2)
    assert m - alpha * (m - 2 + epsilon) == Q(5061, 2000) > Q(5, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-json', type=Path)
    args = parser.parse_args()
    covers, words, oracle_words = check_covers()
    print(f'PASS {len(covers)} complete crossing covers, {words:,} stopped words and {oracle_words} independent composition matches', flush=True)
    kernels, transitions = check_kernel()
    print(f'PASS {kernels} direct word/kernel comparisons and {transitions:,} affine transition checks', flush=True)
    check_cover_exponents()
    laws, folded_entries = check_full_laws()
    print(f'PASS {len(laws)} full-alphabet law identities and {folded_entries} independently folded entries', flush=True)
    result = dict(source=Path(__file__).name,
        scope='Exact finite checks of crossing-cover identities. This script alone does not prove Green-series summability, uniform crossing-overlap powers, joint integrability or finite collision slope.',
        cover_checks=dict(cases=len(covers), stopped_words=words,
                          independent_composition_matches=oracle_words, records=covers),
        kernel_checks=dict(direct_comparisons=kernels, transition_checks=transitions,
                           finite_alphabet=[1, 2, 3], maximum_depth=3),
        full_alphabet_checks=dict(identities=len(laws), independent_folded_entries=folded_entries,
                                  records=laws),
        proof_reference='paper/syracuse-collision-energy/weighted-occupation.tex proves Green-series summability using the separate occupation certificate and its analytic extension.')
    if args.write_json:
        args.write_json.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
