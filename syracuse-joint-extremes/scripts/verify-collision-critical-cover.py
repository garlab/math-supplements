#!/usr/bin/env python3
"""Check the critical two-barrier cover bound's path identities and inputs.

Section 5.2 of Joint extremes proves the killed Green bound, the
renewal occupation estimate and the resulting two-barrier bound.
--rebuild writes the verification record using the supplied witnesses.
"""

import argparse
from collections import defaultdict
from fractions import Fraction as Q
import hashlib
import importlib.util
from itertools import combinations
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parent/'paper/syracuse-joint-extremes/certificates/collision-critical-cover.json'


def module(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


R = module('verify-collision-critical-rigidity.py', 'cover_rigidity_input')
E = module('verify-collision-carry-entrance.py', 'cover_source_input')
C, B = R.C, R.B
INVERSE_ROOT, BINARY_ROOT = (0, Q(2)), (1, Q(-2))
HEIGHT = 9


def pair(value):
    return [value.numerator, value.denominator]


def numerical_inputs():
    # Monotonicity across the interval [2.6933, 2.6936] gives these strict upper bounds.
    w0 = Q(B.UPPER_WEIGHTS[0], B.DEN)
    w1 = Q(B.LOWER_WEIGHTS[1]+1, B.DEN)
    a, b = 2*w0, Q(2, 3)*w1
    assert a+b == Q(145739753, 150000000) < 1
    reciprocal = b/(1-a)
    assert reciprocal == Q(99356930, 103617177) < Q(24, 25)
    assert 2/(1-Q(24, 25)) == 50
    assert Q(3, 2) < 2  # Each first-crossing interval meets at most two dyadic bins.
    # Uniform entrance summation from Section 3.1, for both terminal targets.
    assert 3**34 < 7**10*2**27
    assert 5**3 < 2*4**3
    assert 56*(13448*7)/(1-Q(4, 5)) == 26358080
    return dict(reciprocal_return_upper=pair(reciprocal),
                simple_reciprocal_upper=[24, 25],
                renewal_interval_bound=50, excursion_bin_multiplier=100,
                weighted_entrance_bound=26358080)


def inverse_trace(c0, u, v):
    at = (0, Q(c0))
    states, amplifications = [at], [(Q(1), Q(1))]
    for a, b in zip(u, v):
        at = C.descendant(at, a, b)
        assert at is not None
        states.append(at)
        left, right = amplifications[-1]
        amplifications.append((left*Q(3, 2**a), right*Q(3, 2**b)))
    return states, amplifications


def loop_bridge():
    words = defaultdict(list)
    for h in range(1, HEIGHT+1):
        for n in range(1, h+1):
            for cuts in combinations(range(1, h), n-1):
                points = (0, *cuts, h)
                word = tuple(b-a for a, b in zip(points, points[1:]))
                words[n].append((word, *C.word_data(word)))
    records, observed = [], defaultdict(set)
    counts = []
    digest = hashlib.sha256()
    for c0 in (1, 2):
        paths = transitions = loops = unequal = killed = 0
        for n, row in words.items():
            for u, hu, au in row:
                for v, hv, av in row:
                    h = max(hu, hv)
                    carry, remainder = divmod(
                        c0*2**h+3*2**(h-hu)*au-2**(h-hv)*av, 3**n)
                    if remainder:
                        continue
                    states, amps = inverse_trace(c0, u, v)
                    inverse_cuts, used = [], 0
                    for j, a in enumerate(u, 1):
                        used += a
                        if states[j] == INVERSE_ROOT:
                            assert sum(u[:j]) == sum(v[:j])
                            inverse_cuts.append(h-used)
                    ebits, fbits = [0]*h, [0]*h
                    for word, bits in ((u, ebits), (v, fbits)):
                        used = 0
                        for a in word:
                            used += a
                            bits[h-used] = 1
                    at, binary_loops = (1, Q(-carry)), []
                    for time, (e, f) in enumerate(zip(ebits, fbits)):
                        if at == BINARY_ROOT and e == 1:
                            binary_loops.append(time)
                        at, partner = E.step(at, e)
                        assert partner == f
                    assert at == (1, Q(-c0))
                    assert sorted(inverse_cuts) == binary_loops
                    # Check the full unequal-height weight, at two rational p.
                    for p in (1, 2):
                        direct = Q(3**((2*p-1)*n), 2**(p*(hu+hv)))
                        forward = 2**(p*abs(hu-hv))*Q(3**((2*p-1)*n), 2**(2*p*h))
                        assert direct == forward
                    if abs(carry) <= 16 and not inverse_cuts:
                        observed[c0].add((carry, u, v))
                    records.append((c0, u, v, states, amps))
                    digest.update(f'{c0},{carry},{u},{v},{binary_loops}\n'.encode())
                    paths += 1
                    transitions += n
                    loops += len(binary_loops)
                    unequal += hu != hv
                    killed += not inverse_cuts
        counts.append(dict(initial_translation=c0, paths=paths,
                           inverse_transitions=transitions, root_cuts=loops,
                           unequal_height_paths=unequal, avoiding_paths=killed))

    # Independently enumerate the deleted-loop binary chain, not gap pairs.
    reverse = defaultdict(set)
    for carry in range(-16, 17):
        active = [((1, Q(-carry)), (), ())]
        for time in range(1, HEIGHT+1):
            following = []
            for at, ebits, fbits in active:
                for e in (0, 1):
                    if at == BINARY_ROOT and e == 1:
                        continue
                    child, f = E.step(at, e)
                    if time == 1 and not (e or f):
                        continue
                    ee, ff = (*ebits, e), (*fbits, f)
                    following.append((child, ee, ff))
                    for c0 in (1, 2):
                        if child == (1, Q(-c0)):
                            reverse[c0].add((carry, E.word_from_bits(ee), E.word_from_bits(ff)))
            active = following
    assert observed == reverse
    return records, dict(maximum_word_height=HEIGHT, sources=counts,
                         reverse_carry_cap=16,
                         independently_recovered_pairs=sum(map(len, reverse.values())),
                         bridge_sha256=digest.hexdigest())


def crossing_checks(records):
    boundaries = cuts = comparisons = relaxed_extra = 0
    direct, relaxed = defaultdict(Q), defaultdict(Q)
    levels = (Q(1), Q(5, 4), Q(3, 2), Q(2), Q(3))
    ratios = (Q(1, 4), Q(1, 2), Q(1), Q(2), Q(4))
    for c0, u, v, states, amps in records:
        n = len(u)
        last = max((j for j in range(n) if states[j] == INVERSE_ROOT), default=0)
        # For psi, last=0 denotes no earlier visit, rather than a root visit.
        scale = amps[last][0]
        assert amps[last][1] == scale
        suffix_u, suffix_v = u[last:], v[last:]
        suffix_states, suffix_amps = inverse_trace(c0 if last == 0 else 2,
                                                  suffix_u, suffix_v)
        assert suffix_states[-1] == states[-1]
        assert all(state != INVERSE_ROOT for state in suffix_states[1:-1])
        assert all((a/scale, b/scale) == local
                   for (a, b), local in zip(amps[last:], suffix_amps))
        cuts += 1
        for ratio in ratios:
            heights = [max(a, b/ratio) for a, b in amps]
            lower, upper = max(heights[:-1]), heights[-1]
            if upper > lower:
                assert upper/lower <= Q(3, 2) < 2
                boundaries += 1
            for s in levels:
                t = s*ratio
                if t < 1:
                    continue
                crossing = lower <= s < upper
                suffix = [max(a, b/ratio) for a, b in suffix_amps]
                last_crossing = max(suffix[:-1]) <= s/scale < suffix[-1]
                assert not crossing or last_crossing
                relaxed_extra += last_crossing and not crossing
                if n > 6:
                    continue
                for p in (1, 2):
                    key = c0, s, t, p
                    weight = Q(1, 3**n)*(amps[-1][0]*amps[-1][1])**p
                    prefix_weight = Q(1, 3**last)*scale**(2*p)
                    suffix_weight = Q(1, 3**(n-last))*(suffix_amps[-1][0]*suffix_amps[-1][1])**p
                    assert weight == prefix_weight*suffix_weight
                    direct[key] += weight*crossing
                    relaxed[key] += weight*last_crossing

    # Actual unions at depth six are marked independently. Every word that
    # crosses a barrier >=1 there has height <=9, so all needed paired cuts
    # occur above. Extra cut prefixes only strengthen the upper bound.
    depth, modulus = 6, 3**6
    covers = {}
    for c0, s, t, p in sorted(direct):
        for threshold in (s, t):
            if threshold not in covers:
                covers[threshold] = C.mark_words(C.crossing_words(depth, threshold), depth)
        joint = Q(sum(covers[s][y] and covers[t][(3*y+c0) % modulus]
                      for y in range(modulus)), modulus)
        key = c0, s, t, p
        assert joint*(s*t)**p <= 3*direct[key]
        assert direct[key] <= relaxed[key]
        comparisons += 1
    return dict(barrier_ratios=[pair(r) for r in ratios],
                record_interval_checks=boundaries, last_root_factorizations=cuts,
                strict_history_relaxations=relaxed_extra,
                finite_cover_depth=depth, exact_cover_comparisons=comparisons,
                rational_weight_exponents=[2, 4])


def contracting_return_check():
    # A genuine inverse first return with negative log amplification. The
    # binary representation is the initial loop followed by a zero-starting
    # primitive return. This case is beyond the complete height-nine census.
    ebits = tuple(map(int, '1000111010000'))
    at, fbits, loops = BINARY_ROOT, [], []
    for i, e in enumerate(ebits):
        if at == BINARY_ROOT and e == 1:
            loops.append(i)
        at, f = E.step(at, e)
        fbits.append(f)
    assert at == BINARY_ROOT and loops == [0]
    u, v = E.word_from_bits(ebits), E.word_from_bits(fbits)
    states, amps = inverse_trace(2, u, v)
    assert states[-1] == INVERSE_ROOT
    assert INVERSE_ROOT not in states[1:-1]
    contraction = amps[-1][0]
    assert amps[-1][1] == contraction == Q(243, 8192) < 1
    # Cross once, contract below the barrier, then cross again. Removing
    # the earlier history really does add this last-root decomposition.
    threshold, repeats = Q(5, 4), 0
    scale = Q(3, 2)*contraction
    while scale <= threshold:
        scale *= Q(3, 2)
        repeats += 1
    uu, vv = (1, *u, *(1,)*repeats), (1, *v, *(1,)*repeats)
    states, amps = inverse_trace(2, uu, vv)
    assert amps[1][0] > threshold
    assert max(amps[-2]) <= threshold < max(amps[-1])
    assert states[-2] == INVERSE_ROOT
    assert max(max(a, b) for a, b in amps[:-1]) > threshold
    return dict(binary_word=''.join(map(str, ebits)),
                base_gaps=list(u), partner_gaps=list(v),
                amplification=pair(contraction), later_loop_count=repeats,
                history_relaxation_gap_depth=len(uu))


def verify():
    previous = R.verify()
    assert previous == json.loads(R.DEFAULT.read_text())['verification']
    records, bridge = loop_bridge()
    return dict(inputs=previous['inputs'], constants=numerical_inputs(),
                loop_bridge=bridge, crossings=crossing_checks(records),
                contracting_return=contracting_return_check())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--certificate', type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = verify()
    if args.rebuild:
        record = dict(source=Path(__file__).name,
                      scope=('Finite path and interval checks for the two-barrier bound in '
                             'Section 5.2 of Joint extremes. The proof there supplies the '
                             'killed Green estimate and the renewal argument.'),
                      verification=result)
        args.certificate.write_text(json.dumps(record, indent=2)+'\n')
    else:
        assert json.loads(args.certificate.read_text())['verification'] == result
    print('PASS critical-cover inputs: '+json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
