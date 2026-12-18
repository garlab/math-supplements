#!/usr/bin/env python3
"""Certify supercritical occupation of the two principal binary triple states.

Check a finite correction to the pair potential, its contraction off
the marked states and the upper bound at the marks. See Section 7.3
and Lemma 8.1 of Joint extremes for the extension and the three-address
estimate. Default verification uses exact rational arithmetic. --rebuild
uses NumPy for monotone iteration and checks the result before writing.
"""

import argparse
from fractions import Fraction as Q
import hashlib
import importlib.util
from itertools import permutations, product
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parent/'paper/syracuse-joint-extremes/certificates/collision-triple-occupation.json'


def module(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


B = module('verify-collision-threshold-bracket.py', 'triple_pair_bracket')
E = module('verify-collision-carry-entrance.py', 'triple_carry_geometry')
ENVELOPE, SWEEPS = 74, 700
ETA, INFLATION, THETA = Q(999, 1000), Q(2501, 2500), Q(19999, 20000)
BOUNDARY = (5, 37)
TARGETS = (((1, Q(-2)), (1, Q(-1))), ((1, Q(-2)), (2, Q(-7))))


def pair(value):
    return [value.numerator, value.denominator]


def inputs():
    original = json.loads(B.DEFAULT.read_text())
    checked = B.verify(original)
    assert checked == original['verification']
    value = B.potential_value(original['potential'])
    states, rows = B.graph(B.UPPER_BOX)
    return checked, states, rows, lambda state: ENVELOPE*value(state)


def edge_state(states, kind, child):
    return states[child] if kind in ('inside', 'hit') else (0, 0) if kind == 'zero' else child


def construct(states, rows, envelope):
    import numpy as np
    coefficients, indices, slack = [], [], []
    for i, row in enumerate(rows):
        total = Q(0)
        aa, ii = [], []
        for kind, child, bit in row:
            coefficient = B.G.COEFFICIENTS[bit]
            total += Q(coefficient, 10**6)*envelope(edge_state(states, kind, child))
            aa.append(coefficient)
            ii.append(child if kind in ('inside', 'hit') else len(states))
        margin = B.SCALE*(envelope(states[i])-total)
        assert i < 2 or margin >= 0
        slack.append(0 if i < 2 else margin.numerator//margin.denominator)
        coefficients.append(aa)
        indices.append(ii)
    coefficients, indices, slack = (np.array(x, dtype=np.int64)
                                     for x in (coefficients, indices, slack))
    deficit = np.zeros(len(states), dtype=np.int64)
    boundary_deficit = [int(B.SCALE*(envelope(states[i])-BOUNDARY[i])) for i in range(2)]
    deficit[:2] = boundary_deficit
    for _ in range(SWEEPS):
        assert sum(B.G.COEFFICIENTS)*max(int(deficit.max()), 1) < 2**63
        extended = np.r_[deficit, 0]
        following = slack+(coefficients*extended[indices]).sum(axis=1)//10**6
        following[:2] = boundary_deficit
        assert np.all(following >= deficit)
        deficit = following
    return deficit.tolist()


def verify_potential(deficit, states, rows, envelope):
    assert len(deficit) == len(states)
    assert all(type(x) is int and x >= 0 for x in deficit)
    ids = {state: i for i, state in enumerate(states)}

    def raw(state):
        correction = Q(deficit[ids[state]], B.SCALE) if state in ids else Q(0)
        return envelope(state)-correction

    def value(state):
        d, z = state
        return min(raw(state), raw((0, -z))) if d == 0 else raw(state)

    minimum_margin = None
    for i, (state, row) in enumerate(zip(states, rows)):
        v = raw(state)
        assert 0 <= v <= envelope(state)
        if i < 2:
            assert v == BOUNDARY[i]
            continue
        total = sum(Q(B.G.COEFFICIENTS[bit], 10**6)*raw(edge_state(states, kind, child))
                    for kind, child, bit in row)
        margin = v-total
        assert margin >= 0, (state, margin)
        minimum_margin = margin if minimum_margin is None else min(minimum_margin, margin)
    # Upper weights valid throughout the certified q interval, not only at its right endpoint.
    weights = (Q(B.UPPER_WEIGHTS[0], B.DEN), Q(B.LOWER_WEIGHTS[1]+1, B.DEN))
    ratios = []
    for i in range(2):
        total = sum(weights[bit]*raw(edge_state(states, kind, child))
                    for kind, child, bit in rows[i])
        ratios.append(total/BOUNDARY[i])
        assert total <= INFLATION*BOUNDARY[i]
    assert ETA*INFLATION**2 < THETA**3 < 1
    assert 1/(1-THETA) == 20000
    # Symmetrization is a minimum on the zero-exponent axis. At odd z,
    # both folded edges have weight bit zero and the children interchange.
    zero_states = {z for d, z in states if d == 0}
    zero_states |= {-z for z in zero_states}
    for z in zero_states:
        assert value((0, z)) == value((0, -z))
        lhs = sum(Q(B.G.COEFFICIENTS[bit], 10**6)*value(child)
                  for child, bit in (B.folded_step((0, z), e) for e in (0, 1)))
        assert lhs <= value((0, z))
    target_values = []
    for triple in TARGETS:
        projections = project(triple)
        values = [value((d, int(z))) for d, z in projections]
        # Both targets have d_1=1; 3^(q-1) > 3 on the entire interval.
        cube_lower = 3*values[0]*values[1]*values[2]
        assert cube_lower > 1
        target_values.append(dict(pair_values=list(map(pair, values)), cube_lower=pair(cube_lower)))
    return dict(finite_states=len(states), off_nucleus_inequalities=len(states)-2,
                zero_axis_symmetry_checks=len(zero_states), minimum_margin=pair(minimum_margin),
                boundary_ratios=list(map(pair, ratios)), target_values=target_values)


def project(triple):
    (d, z), (e, w) = triple
    return ((d, z), (e, w), (e-d, w-E.power3(e-d)*z))


def lattice(state):
    d, z = state
    return (z*3**max(0, -d)).denominator == 1


def degenerate(triple):
    return any(state == (0, 0) for state in project(triple))


def advance(triple, bit):
    left, a = E.step(triple[0], bit)
    right, b = E.step(triple[1], bit)
    return (left, right), (bit, a, b)


def geometry_checks():
    core = set()
    for ordering in permutations((0, 1, 2)):
        d, e = ordering[1]-ordering[0], ordering[2]-ordering[0]
        core.add(((d, 1-E.power3(d)), (e, 1-E.power3(e))))
    assert len(core) == 6
    exits = set()
    for triple in core:
        assert advance(triple, 1)[0] == triple
        child = advance(triple, 0)[0]
        exits.add(child)
        assert all(degenerate(advance(child, bit)[0]) for bit in (0, 1))
    assert len(exits) == 6 and not core & exits
    assert all(t not in core | exits and not degenerate(t) for t in TARGETS)
    samples = [((d, Q(z)), (e, Q(w))) for d, e, z, w in
               product(range(4), range(4), range(-8, 9), range(-8, 9))]
    samples += list(core | exits)+list(TARGETS)
    pair_steps = covariance = degeneracy = 0
    for triple in samples:
        projections = project(triple)
        assert all(map(lattice, projections))
        exponents = (0, triple[0][0], triple[1][0])
        for bit in (0, 1):
            child, bits = advance(triple, bit)
            after = project(child)
            assert all(map(lattice, after))
            child_exponents = (0, child[0][0], child[1][0])
            for i, j, state, target in zip((0, 0, 1), (1, 2, 2), projections, after):
                assert E.step(state, bits[i]) == (target, bits[j])
                assert E.cleared_step(state, bits[i]) == (target, bits[j])
                pair_steps += 1
                for sigma in (1, 2):
                    weight = lambda e: Q(3**(sigma*e), 2**(sigma+1))
                    assert weight(bit)*E.power3(child_exponents[i])**sigma == (
                        E.power3(exponents[i])**sigma*weight(bits[i]))
                    covariance += 1
            if degenerate(triple):
                assert degenerate(child)
                degeneracy += 1
    return dict(triple_samples=len(samples), relative_pair_step_checks=pair_steps,
                lift_covariance_checks=covariance, absorbing_degeneracy_checks=degeneracy,
                all_pair_nucleus_states=len(core), closed_exit_states=len(exits))


def verify(record, dependency, states, rows, envelope):
    expected = dict(interval=[pair(B.LEFT), pair(B.RIGHT)], box=list(B.UPPER_BOX),
                    scale=B.SCALE, envelope_multiplier=ENVELOPE, boundary=list(BOUNDARY),
                    off_nucleus_contraction=pair(ETA), nucleus_inflation=pair(INFLATION),
                    triple_contraction=pair(THETA), occupation_bound=20000)
    assert record['parameters'] == expected
    assert record['input_witness_sha256'] == dependency['witness_sha256']
    potential = verify_potential(record['deficit_numerators'], states, rows, envelope)
    digest = hashlib.sha256(json.dumps(record['deficit_numerators'], separators=(',', ':')).encode()).hexdigest()
    return dict(input_witness_sha256=dependency['witness_sha256'], deficit_sha256=digest,
                potential=potential, geometry=geometry_checks(),
                all_state_extension_has_separate_proof=True,
                principal_density_moment_bound=False, inverse_triple_green_bound=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--certificate', type=Path, default=DEFAULT)
    args = parser.parse_args()
    dependency, states, rows, envelope = inputs()
    if args.rebuild:
        record = dict(source=Path(__file__).name,
                      scope=('Finite correction to the pair potential for (TC1) in Section 7.3 '
                             'of Joint extremes. Lemma 8.1 uses the potential to bound '
                             'three-address overlaps. The numerical checks alone give no '
                             'density-moment bound.'),
                      parameters=dict(interval=[pair(B.LEFT), pair(B.RIGHT)], box=list(B.UPPER_BOX),
                                      scale=B.SCALE, envelope_multiplier=ENVELOPE, boundary=list(BOUNDARY),
                                      off_nucleus_contraction=pair(ETA), nucleus_inflation=pair(INFLATION),
                                      triple_contraction=pair(THETA), occupation_bound=20000),
                      input_witness_sha256=dependency['witness_sha256'], construction_sweeps=SWEEPS,
                      deficit_numerators=construct(states, rows, envelope))
        record['verification'] = verify(record, dependency, states, rows, envelope)
        args.certificate.write_text(json.dumps(record, indent=2)+'\n')
    else:
        record = json.loads(args.certificate.read_text())
        assert record['verification'] == verify(record, dependency, states, rows, envelope)
    print('PASS triple occupation: '+json.dumps(record['verification'], sort_keys=True))


if __name__ == '__main__':
    main()
