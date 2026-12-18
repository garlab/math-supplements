#!/usr/bin/env python3
"""Certify a joint-minimum moment obstruction by weighted affine returns.

The finite graph truncation and time cutoff discard paths, giving a
lower bound on the return weight. Section 2.1 of Joint extremes gives
the concatenation argument. All certificate arithmetic is exact.
"""

import argparse
from collections import defaultdict, deque
from fractions import Fraction as Q
import hashlib
from itertools import combinations, product
import json
from pathlib import Path


ROOT_STATE = (1, -2)
RETURN, DISCARD = -2, -1
EXPONENT = Q(27, 10)
BITS = 96
SCALE = 1 << BITS
DEPTH_CAP, NUMERATOR_CAP, LAST_TIME = 8, 500, 600


def step(state, bit):
    """State (d,j) represents Z=j/3**max(0,-d), with its denominator fixed."""
    d, j = state
    k = max(0, -d)
    partner = bit ^ (j & 1)
    new_d = d+partner-bit
    new_k = max(0, -new_d)
    numerator = (3**(partner+new_k-k)*j
                 + 3**(new_d+new_k)*bit-3**new_k*partner)
    assert numerator % 2 == 0
    return (new_d, numerator//2), partner


def fractional_step(state, bit):
    """Independent direct evaluation of the affine coupling formula."""
    d, j = state
    z = Q(j, 3**max(0, -d))
    partner = bit ^ (z.numerator & 1)
    new_d = d+partner-bit
    a = Q(3**max(new_d, 0), 3**max(-new_d, 0))
    new_z = (3**partner*z+a*bit-partner)/2
    numerator = new_z*3**max(0, -new_d)
    assert numerator.denominator == 1
    return (new_d, numerator.numerator), partner


def graph():
    states = [ROOT_STATE]
    ids = {ROOT_STATE: 0}
    pending = deque([ROOT_STATE])
    edges = []
    while pending:
        state = pending.popleft()
        row = []
        for bit in (0, 1):
            new, partner = step(state, bit)
            assert (new, partner) == fractional_step(state, bit)
            if new == ROOT_STATE:
                row.append(RETURN)
            elif (new == (0, 0) or abs(new[0]) > DEPTH_CAP
                  or abs(new[1]) > NUMERATOR_CAP):
                row.append(DISCARD)
            else:
                if new not in ids:
                    ids[new] = len(states)
                    states.append(new)
                    pending.append(new)
                row.append(ids[new])
        edges.append(tuple(row))
    assert len(states) == len(edges)
    assert step(ROOT_STATE, 1)[0] == ROOT_STATE
    assert all(step((0, 0), bit)[0] == (0, 0) for bit in (0, 1))
    return states, edges


def nth_root_floor(value, power):
    lo, hi = 0, 1 << ((value.bit_length()+power-1)//power)
    while lo+1 < hi:
        mid = (lo+hi)//2
        if mid**power <= value:
            lo = mid
        else:
            hi = mid
    if hi**power <= value:
        lo = hi
    assert lo**power <= value < (lo+1)**power
    return lo


def lower_weights():
    # w0 = 2**(-27/10), w1 = (3**17 / 2**27)**(1/10).
    out = []
    for numerator in (1, 3**17):
        scaled_numerator = numerator*SCALE**10
        weight = nth_root_floor(scaled_numerator//2**27, 10)
        assert weight**10*2**27 <= scaled_numerator
        assert (weight+1)**10*2**27 > scaled_numerator
        out.append(weight)
    return tuple(out)


def return_lower_bound(edges, weights):
    mass = [0]*len(edges)
    mass[0] = SCALE
    returned = 0
    snapshots = []
    for time in range(1, LAST_TIME+1):
        following = [0]*len(edges)
        for i, amount in enumerate(mass):
            if not amount:
                continue
            for bit, target in enumerate(edges[i]):
                if target == DISCARD:
                    continue
                flow = amount*weights[bit]//SCALE
                if target == RETURN:
                    returned += flow
                else:
                    following[target] += flow
        mass = following
        if time in (1, 12, 20, 100, 500, LAST_TIME):
            snapshots.append([time, returned])
    assert returned > SCALE
    return returned, snapshots


def first_returns_direct(last):
    counts = defaultdict(int)
    samples = []
    active = [(ROOT_STATE, (), 0)]
    for time in range(1, last+1):
        following = []
        for state, path, ones in active:
            for bit in (0, 1):
                new, _ = fractional_step(state, bit)
                word, n = path+(bit,), ones+bit
                if new == ROOT_STATE:
                    counts[n, time] += 1
                    if len(samples) < 20:
                        samples.append(word)
                elif (new != (0, 0) and abs(new[0]) <= DEPTH_CAP
                      and abs(new[1]) <= NUMERATOR_CAP):
                    following.append((new, word, n))
        active = following
    return counts, samples


def first_returns_counted(edges, last):
    active = {(0, 0): 1}
    counts = defaultdict(int)
    for time in range(1, last+1):
        following = defaultdict(int)
        for (i, ones), count in active.items():
            for bit, target in enumerate(edges[i]):
                if target == RETURN:
                    counts[ones+bit, time] += count
                elif target >= 0:
                    following[target, ones+bit] += count
        active = following
    return counts


def word_from_bits(bits):
    assert bits and bits[0] == 1
    height = len(bits)
    cumulative = [height-i for i in range(height-1, -1, -1) if bits[i]]
    return tuple(b-a for a, b in zip((0, *cumulative), cumulative))


def word_data(word):
    numerator = height = 0
    for i, gap in enumerate(word):
        assert gap >= 1
        numerator = (numerator << gap)+3**i
        height += gap
    return height, numerator


def loop_pair(bits):
    state, partner = ROOT_STATE, []
    for bit in bits:
        state, other = fractional_step(state, bit)
        partner.append(other)
    assert state == ROOT_STATE and bits[0] == partner[0] == 1
    left, right = word_from_bits(bits), word_from_bits(partner)
    H, A = word_data(left)
    other_H, B = word_data(right)
    n = len(left)
    assert len(right) == n and other_H == H
    assert B == 3*A+2*(2**H-3**n)
    C, Y, Z = Q(3**n, 2**H), Q(A, 2**H), Q(B, 2**H)
    assert 3*Y+2 == Z+2*C
    return left, right


def check_word_pairs(last=13):
    """Compare independent offset enumeration with all binary return paths."""
    checked = pairs = 0
    for height in range(1, last+1):
        for n in range(1, height+1):
            words = {}
            for cuts in combinations(range(1, height), n-1):
                points = (0, *cuts, height)
                word = tuple(b-a for a, b in zip(points, points[1:]))
                H, A = word_data(word)
                assert H == height and A not in words
                words[A] = word
            direct = {(u, words[B]) for A, u in words.items()
                      if (B := 3*A+2*(2**height-3**n)) in words}
            coupled = set()
            for positions in combinations(range(1, height), n-1):
                bits = tuple(int(i == 0 or i in positions) for i in range(height))
                checked += 1
                state = ROOT_STATE
                for bit in bits:
                    state, _ = fractional_step(state, bit)
                if state == ROOT_STATE:
                    coupled.add(loop_pair(bits))
            assert coupled == direct
            pairs += len(direct)
    return checked, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-json', type=Path)
    args = parser.parse_args()
    states, edges = graph()
    weights = lower_weights()
    print(f'PASS {len(states):,} graph states and {2*len(states):,} independent rational transitions', flush=True)
    counts, samples = first_returns_direct(16)
    assert counts == first_returns_counted(edges, 16)
    concatenations = 0
    left_seen, right_seen = set(), set()
    for first, second in product(samples, repeat=2):
        bits = (1,)+first+second
        left, right = loop_pair(bits)
        assert left not in left_seen and right not in right_seen
        left_seen.add(left)
        right_seen.add(right)
        concatenations += 1
    checked, pairs = check_word_pairs()
    example = loop_pair(tuple(map(int, '1000111010000')))
    assert example == ((5, 2, 1, 1, 4), (1, 1, 1, 8, 2))
    print(f'PASS {checked:,} independent binary/word comparisons, {pairs} loop pairs and {concatenations} concatenations', flush=True)
    returned, snapshots = return_lower_bound(edges, weights)
    # An explicit finite concatenation already beats the number of possible
    # odd counts; asymptotic growth is not needed for the contradiction.
    blocks = 10000
    assert 100*weights[1] > 99*SCALE
    assert 10000*returned > 10017*SCALE
    assert 99*10017**blocks > 100*(1+LAST_TIME*blocks)*10000**blocks
    # This displayed number is itself rounded down, not a binary64 diagnostic.
    floor = returned*10**12//SCALE
    displayed = f'{floor//10**12}.{floor%10**12:012d}'
    assert Q(floor, 10**12) > 1
    print(f'PASS first-return weight at q=27/10 is at least {displayed} > 1 through time {LAST_TIME}')
    encoded = json.dumps([[*state, *row] for state, row in zip(states, edges)],
                         separators=(',', ':')).encode()
    result = dict(source=Path(__file__).name, exponent=[27, 10],
                  root_state=list(ROOT_STATE),
                  state_representation='(d,j) means Z=j/3**max(0,-d)',
                  depth_cap=DEPTH_CAP, numerator_cap=NUMERATOR_CAP,
                  graph_states=len(states), graph_sha256=hashlib.sha256(encoded).hexdigest(),
                  rounding_bits=BITS, lower_bit_weights=list(weights),
                  last_time=LAST_TIME, returned_lower_numerator=returned,
                  denominator=SCALE, displayed_lower_bound=displayed,
                  snapshots=snapshots,
                  amplification=dict(blocks=blocks,
                      initial_weight_lower=[99, 100],
                      return_weight_lower=[10017, 10000],
                      maximum_word_length=1+LAST_TIME*blocks),
                  independent_checks=dict(rational_transitions=2*len(states),
                      first_return_enumeration_through=16,
                      binary_words=checked, loop_pairs=pairs, concatenations=concatenations),
                  example_loop_pair=[list(w) for w in example],
                  conclusion='min(r(z),r(1+3z)) is not in L^q for q >= 27/10',
                  scope=('Lower bound for the first-return weight at q=27/10 through binary '
                         'time 600. Section 2.1 of Joint extremes proves the moment '
                         'obstruction by concatenation.'))
    if args.write_json:
        args.write_json.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
