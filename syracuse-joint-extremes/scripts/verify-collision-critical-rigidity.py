#!/usr/bin/env python3
"""Check critical first-hit rigidity inputs and its forward occupation bridge.

Section 5.1 of Joint extremes gives the all-state proof. The finite
examples also illustrate the limits of conclusions from normalization
and return times alone. --rebuild writes the verification record.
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
DEFAULT = ROOT.parent/'paper/syracuse-joint-extremes/certificates/collision-critical-rigidity.json'


def module(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


S = module('verify-collision-stopped-endpoint.py', 'rigidity_gap_input')
T = module('verify-collision-return-threshold.py', 'rigidity_occupation_input')
C, R, B = S.C, S.R, S.B
START, AFFINE_ROOT = (1, -2), (0, Q(2))
HORIZON = 14
TARGETS = (-8, -4, -2, -1, 0, 1, 2, 4, 8, 16)


def pair(value):
    return [value.numerator, value.denominator]


def inverse_path(c, eword, fword):
    """Check every inverse edge, not just the final affine identity."""
    u, v = S.gaps(eword), S.gaps(fword)
    assert len(u) == len(v) and sum(u) == sum(v)
    at, earlier = (0, Q(c)), False
    for i, (a, b) in enumerate(zip(u, v), 1):
        at = C.descendant(at, a, b)
        assert at is not None
        earlier |= i < len(u) and at == AFFINE_ROOT
    assert at == AFFINE_ROOT
    return u, v, earlier


def bridge_checks():
    # Retain all words starting with one, including those subsequently using
    # the deleted edge, to check the equivalence of the two avoidance rules.
    active = [(START, (1,), (1,), False)]
    observed = defaultdict(set)
    endpoints, transitions, avoidance = 0, 0, 0
    digest = hashlib.sha256()
    for height in range(1, HORIZON+1):
        following = []
        for state, eword, fword, deleted in active:
            if state[0] == 1:
                c = -state[1]
                u, v, earlier = inverse_path(c, eword, fword)
                assert earlier == deleted
                assert sum(eword) == sum(fword) == len(u)
                endpoints += 1
                transitions += len(u)
                avoidance += 1
                digest.update(f'{height},{c},{u},{v},{int(deleted)}\n'.encode())
                if not deleted and c in TARGETS:
                    observed[height, c].add((u, v))
            if height == HORIZON:
                continue
            for e in (0, 1):
                child, f = R.step(state, e)
                following.append((child, (*eword, e), (*fword, f),
                                  deleted or (state == START and e == 1)))
        active = following

    # Independent positive-gap enumeration, with every word of height <=14.
    # A_v = 3 A_u + c 2^H - 2 3^n is an integer lookup, not a binary replay.
    words = comparisons = first_hits = 0
    for height in range(1, HORIZON+1):
        indexed = {}
        for n in range(1, height+1):
            for cuts in combinations(range(1, height), n-1):
                points = (0, *cuts, height)
                word = tuple(b-a for a, b in zip(points, points[1:]))
                h, numerator = C.word_data(word)
                assert h == height and (n, numerator) not in indexed
                indexed[n, numerator] = word
                words += 1
        for c in TARGETS:
            direct = set()
            for (n, numerator), u in indexed.items():
                v = indexed.get((n, 3*numerator+c*2**height-2*3**n))
                if v is None:
                    continue
                at, earlier = (0, Q(c)), False
                for i, (a, b) in enumerate(zip(u, v), 1):
                    at = C.descendant(at, a, b)
                    assert at is not None
                    earlier |= i < n and at == AFFINE_ROOT
                assert at == AFFINE_ROOT
                if not earlier:
                    direct.add((u, v))
            assert direct == observed[height, c]
            first_hits += len(direct)
            comparisons += 1

    # A nontrivial first hit from 3x+4, beyond the exhaustive horizon.
    eword = tuple(map(int, '10001110110110110001'))
    at, fword = START, []
    for i, e in enumerate(eword):
        assert i == 0 or not (at == START and e == 1)
        at, f = R.step(at, e)
        fword.append(f)
    assert at == (1, -4)
    u, v, earlier = inverse_path(4, eword, tuple(fword))
    assert not earlier
    return dict(binary_horizon=HORIZON, equal_height_endpoints=endpoints,
                inverse_gap_transitions=transitions, avoidance_equivalences=avoidance,
                independently_enumerated_gap_words=words,
                independent_target_comparisons=comparisons,
                selected_first_hit_pairs=first_hits, targets=list(TARGETS),
                longer_first_hit=dict(binary_word=''.join(map(str, eword)),
                                      base_gaps=list(u), partner_gaps=list(v)),
                path_sha256=digest.hexdigest())


def boundary_check():
    # 3x+4 is genuinely reachable from the critical inverse root.
    at = C.descendant(AFFINE_ROOT, 3, 1)
    assert at == (-2, Q(5, 4))
    assert C.descendant(at, 1, 3) == (0, Q(4))
    assert R.step((1, -4), 0)[0] == START
    assert R.step(START, 1)[0] == START
    assert C.descendant((0, Q(1)), 2, 2) == AFFINE_ROOT
    # Across the certified bracket, w0 decreases and w1 increases.
    w0_lower = Q(B.LOWER_WEIGHTS[0], B.DEN)
    b_lower = Q(B.UPPER_WEIGHTS[1]-1, B.DEN)
    ratio = w0_lower/(1-b_lower)
    assert ratio > 23
    # Hence g(3x+4) <= (1-b)/w0 < 1/23, and h(root)>23.
    return dict(reachable_state=[0, 4], root_path=[[3, 1], [1, 3]],
                forward_closing_bit=0, w0_lower=pair(w0_lower),
                loop_weight_lower=pair(b_lower),
                required_root_value_strict_lower=23,
                rational_root_value_lower=pair(ratio))


def reachable_space_checks():
    # A fixed binary connector from the source carry G to the critical root.
    connector = tuple(map(int, '00111010000'))
    at, partner = (1, -1), []
    for e in connector:
        at, f = R.step(at, e)
        partner.append(f)
    partner = tuple(partner)
    assert at == START and sum(connector) == sum(partner) == 4

    def bits(word):
        height = sum(word)
        result, used = [0]*height, 0
        for gap in word:
            used += gap
            result[height-used] = 1
        assert S.gaps(result) == word
        return tuple(result)

    # Each nonempty inverse path from psi is embedded after that connector.
    # The prefix contains a common one, so both composed gap words are positive.
    active = [((0, Q(1)), (), ())]
    paths = transitions = 0
    for _ in range(2):
        following = []
        for state, u, v in active:
            for a in range(1, 6):
                for b in range(1, 6):
                    child = C.descendant(state, a, b)
                    if child is None:
                        continue
                    uu, vv = (*u, a), (*v, b)
                    outer_u = S.gaps((*bits(uu), *connector))
                    outer_v = S.gaps((*bits(vv), *partner))
                    assert len(outer_u) == len(outer_v) == len(uu)+4
                    embedded = AFFINE_ROOT
                    for x, y in zip(outer_u, outer_v):
                        embedded = C.descendant(embedded, x, y)
                        assert embedded is not None
                        transitions += 1
                    assert embedded == child
                    if child[0] == 0:
                        assert child[1].denominator == 1 and child[1].numerator % 2 == 0
                    paths += 1
                    following.append((child, uu, vv))
        active = following
    return dict(connector_bits=''.join(map(str, connector)),
                partner_bits=''.join(map(str, partner)), connector_length=len(connector),
                maximum_source_gap_depth=2, gap_cap=5,
                embedded_paths=paths, embedded_inverse_transitions=transitions)


def comparison_models():
    # Same critical first-return law in two infinite star kernels. Only one
    # has a harmonic function uniformly above the constant leaf boundary.
    b = Q(3, 4)
    assert 3*(1-b)*Q(1, 4)/(1-Q(1, 4)) == 1-b
    assert (1-b)*Q(1, 2)/(1-Q(1, 2)) == 1-b
    for m in range(1, 25):
        g = Q(1, 2**m)
        assert 3*(1-b)*g*g == 3*(1-b)*Q(1, 4**m)
        assert 1/g == 2**m
    return dict(loop_weight=pair(b), first_return_length_two_mass=pair(1-b),
                common_return_mean=pair(b+2*(1-b)), checked_leaves=24,
                scope='Critical normalization and exponential return times alone do not decide boundary domination.')


def verify():
    bracket = json.loads(B.DEFAULT.read_text())
    checked_bracket = B.verify(bracket)
    assert checked_bracket == bracket['verification']
    occupation = json.loads(T.DEFAULT.read_text())
    checked_occupation = T.check_witness(occupation)
    assert all(occupation['verification'][key] == value
               for key, value in checked_occupation.items())
    return dict(inputs=dict(bracket_witness_sha256=checked_bracket['witness_sha256'],
                            occupation_witness_sha256=checked_occupation['witness_sha256']),
                bridge=bridge_checks(), boundary=boundary_check(),
                reachable_space=reachable_space_checks(),
                comparison_models=comparison_models())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--certificate', type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = verify()
    if args.rebuild:
        record = dict(source=Path(__file__).name,
                      scope=('Exact first-hit identities and checks of forward occupation. '
                             'Section 5.1 of Joint extremes proves finiteness and rigidity on '
                             'the full state space.'),
                      verification=result)
        args.certificate.write_text(json.dumps(record, indent=2)+'\n')
    else:
        assert json.loads(args.certificate.read_text())['verification'] == result
    print('PASS critical-rigidity inputs: '+json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
