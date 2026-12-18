#!/usr/bin/env python3
"""Check sharp stopped-moment identities and the critical cover obstruction.

Check binary and gap moment defects through depth five and compare
binary and inverse-gap returns through binary time fourteen. Section 4.3
of Joint extremes proves the stopped moment bound and the return law.
--rebuild writes the verification record using the supplied witness.
"""

import argparse
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
import hashlib
import importlib.util
from itertools import combinations
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parent/'paper/syracuse-joint-extremes/certificates/collision-stopped-endpoint.json'


def module(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


B = module('verify-collision-threshold-bracket.py', 'stopped_bracket_input')
P = module('verify-81-phase.py', 'stopped_full_laws')
C = module('verify-collision-barrier-overlap.py', 'stopped_cover_geometry')
R = module('verify-collision-joint-return.py', 'stopped_binary_returns')
GAP_DEPTH, BINARY_TIME = 5, 14
START, AFFINE_ROOT = (1, -2), (0, Q(2))


def pair(value):
    return [value.numerator, value.denominator]


def numerical_inputs():
    witness = json.loads(B.DEFAULT.read_text())
    checked = B.verify(witness)
    assert checked == witness['verification']
    delta, r, epsilon = Q(1, 10), Q(5, 2), Q(1, 6)
    for m in range(3, 65):
        p = (m-1)*r/(r-1)
        assert p > 2 and (p-2+epsilon)*(m-1)/p == m-2-delta
    # log(27/16)/3 >= (1-16/27)/3 = 11/81.
    drift_lower = (1-Q(16, 27))/3
    assert drift_lower == Q(11, 81)
    assert delta*drift_lower > Q(1, 100)
    # The killed-walk terminal estimate uses gamma < 19/20.
    assert 2049**2 > 2*1444**2
    # Survival at barrier one, using only first gaps at least two.
    assert Q(1, 2)-3*Q(1, 16)/(1-Q(1, 4)) == Q(1, 4)
    assert Q(1, 4)**3*Q(2, 3) == Q(1, 96)
    return dict(input_witness_sha256=checked['witness_sha256'],
                source_gain=pair(delta), holder_exponent=pair(r),
                near_endpoint_loss=pair(epsilon), drift_lower=pair(drift_lower),
                supersolution_gap_lower=[1, 100], cubic_lower=[1, 96])


@lru_cache(None)
def density(n):
    law = P.law_x(n)
    return tuple(3**n*law.get(y, Q(0)) for y in range(3**n))


@lru_cache(None)
def stopped(n, t):
    if t < 1:
        return (Q(0),)*3**n
    result = list(density(n))
    modulus = 3**n
    for word, height, numerator in C.crossing_words(n, t):
        length = len(word)
        inverse = pow(2, -height, modulus)
        c = Q(3**length, 2**height)
        for z, value in enumerate(density(n-length)):
            y = inverse*(numerator+3**length*z) % modulus
            result[y] -= c*value
    assert min(result) >= 0
    return tuple(result)


@lru_cache(None)
def moment(n, t, m):
    return sum(value**m for value in stopped(n, t))/3**n


@lru_cache(None)
def gap_defect(n, t, m):
    cutoff = 1
    while t*Q(2**cutoff, 3) < Q(3, 2)**(n-1):
        cutoff += 1
    # Beyond cutoff the barrier is inactive; close the infinite sum exactly.
    diagonal = Q(3**(m-1), 2**(m*cutoff))/(1-Q(1, 2**m))*moment(n-1, Q(3, 2)**(n-1), m)
    diagonal += sum(Q(3**(m-1), 2**(m*b))*moment(n-1, t*Q(2**b, 3), m)
                    for b in range(1, cutoff))
    return moment(n, t, m)-diagonal


def stopped_checks():
    pointwise = defects = lower_branches = 0
    digest = hashlib.sha256()
    for n in range(1, GAP_DEPTH+1):
        thresholds = sorted({Q(1), Q(3, 2)**n} |
                            {Q(3**k, 2**h) for k in range(1, n+1)
                             for h in range(k, (3**k).bit_length())
                             if 3**k >= 2**h})
        for t in thresholds:
            g, bigger, smaller = stopped(n, t), stopped(n, 2*t), stopped(n-1, 2*t/3)
            a = [bigger[2*y % len(g)]/2 for y in range(len(g))]
            b = [Q(3, 2)*smaller[((2*y-1)//3) % len(smaller)]
                 if y % 3 == 2 else Q(0) for y in range(len(g))]
            assert all(x == y+z for x, y, z in zip(g, a, b))
            pointwise += len(g)
            for m in (3, 4, 5):
                mixed = [x**m-y**m-z**m for x, y, z in zip(g, a, b)]
                assert all(0 <= v <= m*min(y, z)*x**(m-1)
                           for v, x, y, z in zip(mixed, g, a, b))
                k = sum(mixed)/len(g)
                j = gap_defect(n, t, m)
                assert j >= 0 and j == Q(1, 2**m)*gap_defect(n, 2*t, m)+k
                digest.update(f'{n},{t},{m},{j},{k}\n'.encode())
                defects += 1

        # A finite prefix-free crossing family applied to barrier-one tails
        # lies below the larger-barrier density, at one common final depth.
        t = Q(3)
        branches = [Q(0)]*3**n
        for word, height, numerator in C.crossing_words(n, 2*t/3):
            length = len(word)
            c, inverse = Q(3**length, 2**height), pow(2, -height, 3**n)
            assert 2*t/3 < c <= t
            for z, value in enumerate(stopped(n-length, Q(1))):
                branches[inverse*(numerator+3**length*z) % 3**n] += c*value
            lower_branches += 1
        assert all(v <= u for v, u in zip(branches, stopped(n, t)))

    # Pointwise inequality used for the stopped quadratic asymptotic.
    quadratic = 0
    for t in map(Q, (1, 2, 4)):
        for u in (Q(k, 3) for k in range(25)):
            for v in (u*Q(j, 5) for j in range(6)):
                assert min(u, t)**2-v*v <= 2*t*(u-v)
                quadratic += 1
    return dict(max_gap_depth=GAP_DEPTH, binary_recursion_cells=pointwise,
                exact_defect_identities=defects, lower_stopped_branches=lower_branches,
                quadratic_comparisons=quadratic, defect_sha256=digest.hexdigest())


def gaps(bits):
    positions = [i for i, bit in enumerate(bits) if bit]
    assert positions and positions[0] == 0
    endpoints = list(reversed(positions))
    return tuple(a-b for a, b in zip((len(bits), *endpoints[:-1]), endpoints))


def coefficient(product, h, n):
    return product.get((h, n), 0)


@lru_cache(None)
def unit_cover(depth, threshold):
    modulus = 3**(depth+1)
    if threshold < 1:
        return tuple(y % 3 != 0 for y in range(modulus))
    marked = [False]*modulus
    for word, height, numerator in C.crossing_words(depth, threshold):
        length = len(word)
        small = 3**(length+1)
        inverse = pow(2, -height, small)
        for unit in (1, 2):
            residue = inverse*(numerator+3**length*unit) % small
            for y in range(residue, modulus, small):
                marked[y] = True
    return tuple(marked)


def support_boundary_checks():
    recursions = cells = boundaries = 0
    for depth in range(1, 6):
        modulus = 3**(depth+1)
        for t in (Q(1), Q(3, 2), Q(2), Q(4)):
            marked = unit_cover(depth, t)
            recursive = [False]*modulus
            # A later crossing is impossible once c_a*(3/2)^(depth-1) <= t.
            a = 1
            while Q(3, 2**a)*Q(3, 2)**(depth-1) > t:
                child = unit_cover(depth-1, t*Q(2**a, 3))
                inverse = pow(2, -a, modulus)
                for z, present in enumerate(child):
                    if present:
                        recursive[inverse*(1+3*z) % modulus] = True
                a += 1
            assert tuple(recursive) == marked
            assert all(not present or y % 3 for y, present in enumerate(marked))
            ordinary = C.mark_words(C.crossing_words(depth, t), depth+1)
            assert all(not present or ordinary[y] for y, present in enumerate(marked))
            # The direct terminal child contributes zero even when a threshold is below one.
            for s in (Q(2, 3), Q(1), Q(2)):
                other = unit_cover(depth, s)
                assert not any(other[y] and marked[C.mod(Q(3, 2)*(y+1), modulus)]
                               for y in range(modulus))
            recursions += 1
            cells += modulus
    for k in range(-5, 6):
        for scale in (Q(1), Q(5, 4), Q(2)):
            s, t = scale*2**max(-k, 0), scale*2**max(k, 0)
            for a in range(1, 6):
                for b in range(1, 6):
                    ss, tt, kk = s*Q(2**a, 3), t*Q(2**b, 3), k+b-a
                    assert ss/tt == C.two_power(-kk)
                    if min(ss, tt) >= 1:
                        continue
                    assert min(ss, tt) >= Q(2, 3)
                    if kk > 0:
                        assert ss < 1 <= tt
                        marginal = 3/tt**2
                    elif kk < 0:
                        assert tt < 1 <= ss
                        marginal = 1/ss**2
                    else:
                        assert ss == tt < 1
                        marginal = Q(1)
                    for p in (Q(5, 4), Q(4, 3), Q(3, 2)):
                        # Raise the boundary estimate to p's denominator.
                        left = (ss*tt)**p.numerator*(marginal/3)**p.denominator
                        right = C.two_power(-(2*p.denominator-p.numerator)*abs(kk))
                        assert left <= right
                        boundaries += 1
    return dict(unit_cover_recursions=recursions, unit_cover_cells=cells,
                exact_boundary_comparisons=boundaries, exponent_tests=[[5, 4], [4, 3], [3, 2]])


def return_checks():
    active = [(START, (), (), False)]
    all_binary, primitive_other = {(0, 0): 1}, {}
    all_gaps, primitive_gaps = {(0, 0): 1}, {}
    paired_by_height = defaultdict(set)
    paths = transitions = 0
    digest = hashlib.sha256()
    for h in range(1, BINARY_TIME+1):
        following = []
        for state, bits, partner, hit in active:
            for bit in (0, 1):
                child, f = R.step(state, bit)
                eword, fword = (*bits, bit), (*partner, f)
                n = sum(eword)
                returned = child == START
                following.append((child, eword, fword, hit or returned))
                if not returned:
                    continue
                assert n > 0 and n == sum(fword)
                all_binary[h, n] = all_binary.get((h, n), 0)+1
                if not hit and not eword[0]:
                    primitive_other[h, n] = primitive_other.get((h, n), 0)+1
                if not eword[0]:
                    continue
                u, v = gaps(eword), gaps(fword)
                assert len(u) == len(v) == n and sum(u) == sum(v) == h
                inverse_state, earlier = AFFINE_ROOT, False
                for i, (a, b) in enumerate(zip(u, v), 1):
                    inverse_state = C.descendant(inverse_state, a, b)
                    assert inverse_state is not None
                    earlier |= i < n and inverse_state == AFFINE_ROOT
                    transitions += 1
                assert inverse_state == AFFINE_ROOT
                all_gaps[h, n] = all_gaps.get((h, n), 0)+1
                if not earlier:
                    primitive_gaps[h, n] = primitive_gaps.get((h, n), 0)+1
                digest.update(f'{h},{u},{v},{int(not earlier)}\n'.encode())
                paired_by_height[h].add((u, v))
                paths += 1
        active = following

    direct_words = 0
    for h in range(1, BINARY_TIME+1):
        by_numerator = {}
        for n in range(1, h+1):
            for cuts in combinations(range(1, h), n-1):
                points = (0, *cuts, h)
                word = tuple(b-a for a, b in zip(points, points[1:]))
                height, numerator = C.word_data(word)
                assert height == h and (n, numerator) not in by_numerator
                by_numerator[n, numerator] = word
                direct_words += 1
        direct_pairs = set()
        for (n, numerator), u in by_numerator.items():
            partner_numerator = 3*numerator+2*(2**h-3**n)
            v = by_numerator.get((n, partner_numerator))
            if v is not None:
                direct_pairs.add((u, v))
        assert direct_pairs == paired_by_height[h]

    comparisons = 0
    for h in range(1, BINARY_TIME+1):
        for n in range(1, h+1):
            # G_gap = 1 + (one-bit weight) G_binary.
            assert coefficient(all_gaps, h, n) == coefficient(all_binary, h-1, n-1)
            # F_gap = (one-bit weight)/(1 - R_other), as a bivariate series.
            predicted = int(h == n == 1)+sum(
                amount*coefficient(primitive_gaps, h-k, n-j)
                for (k, j), amount in primitive_other.items() if k < h and j < n)
            assert coefficient(primitive_gaps, h, n) == predicted
            # Independent first-return decomposition in the inverse-gap tree.
            convolution = sum(amount*coefficient(all_gaps, h-k, n-j)
                              for (k, j), amount in primitive_gaps.items()
                              if k <= h and j <= n)
            assert coefficient(all_gaps, h, n) == convolution
            comparisons += 3
    dead = C.descendant(AFFINE_ROOT, 2, 1)
    assert dead == (-1, Q(3, 2))
    assert C.mod(dead[1], 3) == 0
    assert C.descendant((0, Q(1)), 2, 2) == AFFINE_ROOT
    assert Q(3, 4)*Q(3, 2) == Q(9, 8)
    return dict(binary_horizon=BINARY_TIME, paired_gap_returns=paths,
                independently_enumerated_gap_words=direct_words,
                inverse_gap_transitions=transitions, exact_series_coefficients=comparisons,
                primitive_gap_counts=[[h, n, count] for (h, n), count in sorted(primitive_gaps.items())],
                dead_child=[dead[0], pair(dead[1])], path_sha256=digest.hexdigest())


def verify():
    return dict(inputs=numerical_inputs(), stopped=stopped_checks(),
                returns=return_checks(), support_boundary=support_boundary_checks())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--certificate', type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = verify()
    if args.rebuild:
        record = dict(source=Path(__file__).name,
                      scope=('Finite checks of the stopped moment identities, the '
                             'correspondence between binary and inverse-gap returns and the '
                             'cover boundaries. See Section 4.3 of Joint extremes for the '
                             'moment and return arguments.'),
                      verification=result)
        args.certificate.write_text(json.dumps(record, indent=2)+'\n')
    else:
        assert json.loads(args.certificate.read_text())['verification'] == result
    print('PASS stopped-endpoint inputs: '+json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
