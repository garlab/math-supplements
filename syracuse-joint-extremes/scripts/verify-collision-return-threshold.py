#!/usr/bin/env python3
"""Certify the stopped return kernel behind the common collision threshold.

The q=27/10 witness bounds occupation before hitting (1,-2) or (2,-8)
in the folded chain. Section 3.1 of Joint extremes gives the all-state
extension and the spectral argument. The default check uses the standard
library. --rebuild uses NumPy when available, with a scalar fallback
(--scalar). --audit checks actual lattice values and rational transitions.
"""

import argparse
from collections import defaultdict
from fractions import Fraction as Q
import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parent/'paper/syracuse-joint-extremes/certificates/collision-return-threshold.json'


def module(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


OLD = module('verify-collision-joint-eight-thirds.py', 'old_occupation')
GEO = module('verify-collision-joint-eight-thirds.py', 'stopped_geometry')
RET = module('verify-collision-joint-return.py', 'return_lower')
GEO.RADIUS, GEO.DEPTH, GEO.GRID = 81, 5, 800
GEO.OFFSET, GEO.COUNT = 64800, 129600
GEO.SCALE, GEO.DENOMINATOR = 1 << 32, 1000000
GEO.COEFFICIENTS = (153894, 996151)
NUCLEUS = ((1, -2), (2, -8))
TARGET = (1, -1)
SOURCE_DENOMINATOR = 100000
SCALE, DEN = GEO.SCALE, GEO.DENOMINATOR
BOUNDARY = GEO.ceil_div(SCALE, SOURCE_DENOMINATOR)


def parameters():
    return dict(exponent=[27, 10], radius=81, profile_depth=5, grid=800,
                scale=SCALE, coefficient_numerators=list(GEO.COEFFICIENTS),
                coefficient_denominator=DEN, source_denominator=SOURCE_DENOMINATOR,
                nucleus=[list(s) for s in NUCLEUS], maximum_value=[7, 1])


def scalar_sweep(profile, core, rows, finite_rows, forcing, states, interfaces):
    next_profile = [
        GEO.ceil_div(sum(c*GEO.supremum(profile, interval)
                         for c, interval in zip(GEO.COEFFICIENTS, row)), DEN)+forcing[i]
        for i, row in enumerate(rows)]
    next_core = [
        BOUNDARY if state in NUCLEUS else
        GEO.ceil_div(GEO.core_numerator(row, core, profile), DEN)
        +(BOUNDARY if state == TARGET else 1)
        for state, row in zip(states, finite_rows)]
    for i, j in interfaces:
        next_profile[j] = max(next_profile[j], core[i])
    return next_profile, next_core


def construct(scalar=False):
    states, rows, finite_rows = GEO.finite_states(), GEO.profile_rows_fast(), GEO.core_rows()
    interfaces = [(i, (-800*z)//3**d+64800)
                  for i, (d, z) in enumerate(states) if d == 4]
    forcing = [GEO.ceil_div(2*SCALE, 5*(800+max(abs(k), abs(k+1)))**2)
               for k in range(-64800, 64800)]
    np = None
    if not scalar:
        try:
            import numpy as np
        except ImportError:
            pass
    profile, core = [0]*129600, [0]*len(states)
    if np is not None:
        profile, core = np.array(profile, dtype=np.int64), np.array(core, dtype=np.int64)
        profile_rows = []
        for bit in (0, 1):
            entries = [row[bit] for row in rows]
            width = max(last-first for first, last, _ in entries)
            indices = np.full((width, 129600), 129600, dtype=np.int64)
            for j, (first, last, _) in enumerate(entries):
                for offset, index in enumerate(range(first, last)):
                    indices[offset, j] = index
            profile_rows.append((indices, np.array([b for _, _, b in entries], dtype=np.int64)))
        core_rows = []
        for bit in (0, 1):
            indices, boundaries, coefficients = [], [], []
            for row in finite_rows:
                c, kind, j = row[bit]
                indices.append(j if kind == 'core' else len(states)+j
                               if kind == 'profile' else len(states)+129600)
                boundaries.append(j if kind == 'boundary' else 0)
                coefficients.append(c)
            core_rows.append(tuple(np.array(a, dtype=np.int64)
                                   for a in (indices, boundaries, coefficients)))
        iidx, jidx = np.array(interfaces, dtype=np.int64).T
        source = np.ones(len(states), dtype=np.int64)
        source[states.index(TARGET)] = BOUNDARY
        killed = [states.index(s) for s in NUCLEUS]
        force_array = np.array(forcing, dtype=np.int64)
        # The guard below gives a strict int64 bound before every multiplication.
        assert 2*DEN*101*SCALE+DEN < 2**63
    for sweep in range(1, 16001):
        if np is None:
            next_profile, next_core = scalar_sweep(
                profile, core, rows, finite_rows, forcing, states, interfaces)
            equal = next_profile == profile and next_core == core
            assert all(x <= y for x, y in zip(profile, next_profile))
            assert all(x <= y for x, y in zip(core, next_core))
        else:
            assert max(int(profile.max()), int(core.max())) <= 100*SCALE
            px, cp = np.r_[profile, 0], np.r_[core, profile, 0]
            numerator = np.zeros(129600, dtype=np.int64)
            for coefficient, (indices, boundary) in zip(GEO.COEFFICIENTS, profile_rows):
                numerator += coefficient*np.maximum(boundary, np.max(px[indices], axis=0))
            next_profile = (numerator+DEN-1)//DEN+force_array
            numerator = np.zeros(len(states), dtype=np.int64)
            for indices, boundary, coefficient in core_rows:
                numerator += coefficient*np.maximum(cp[indices], boundary)
            next_core = (numerator+DEN-1)//DEN+source
            next_core[killed] = BOUNDARY
            np.maximum.at(next_profile, jidx, core[iidx])
            if sweep <= 3:
                sp, sc = scalar_sweep(profile.tolist(), core.tolist(), rows, finite_rows,
                                      forcing, states, interfaces)
                assert np.array_equal(next_profile, sp) and np.array_equal(next_core, sc)
            assert np.all(next_profile >= profile) and np.all(next_core >= core)
            equal = np.array_equal(next_profile, profile) and np.array_equal(next_core, core)
        if equal:
            break
        profile, core = next_profile, next_core
        if sweep % 1000 == 0:
            print(f'construction sweep {sweep}', flush=True)
    else:
        raise RuntimeError('Stopped construction did not reach an integer fixed point')
    return dict(parameters=parameters(), construction=dict(joint_sweeps=sweep),
                profile_values=[int(x) for x in profile], core_values=[int(x) for x in core])


def check_witness(witness):
    assert witness['parameters'] == parameters()
    profile, core = witness['profile_values'], witness['core_values']
    states = GEO.finite_states()
    assert len(profile) == 129600 and len(core) == len(states) == 19596
    assert all(type(v) is int and 0 < v <= 7*SCALE for v in profile+core)
    assert 2**27*153894**10 > DEN**10
    assert 2**27*996151**10 > 3**17*DEN**10
    alpha, beta = (Q(c, DEN) for c in GEO.COEFFICIENTS)
    ratio = 2*alpha+Q(41, 61)*beta
    assert ratio < 1 and 4*alpha < 1
    assert 3**34 < 7**10*2**27  # Uniform source multiplier <7 on [8/3,27/10].
    rows = GEO.profile_rows_rational()
    assert rows == GEO.profile_rows_fast()
    margins = [DEN*v-sum(c*GEO.supremum(profile, inter)
                        for c, inter in zip(GEO.COEFFICIENTS, row))
               for v, row in zip(profile, rows)]
    assert min(margins) >= 0
    exterior_profile = exterior_core = 0
    for k, v in zip(range(-64800, 64800), profile):
        far = max(abs(k), abs(k+1))
        if 6*far >= 242*800:
            assert v*(800+far) <= SCALE*800
            exterior_profile += 1
    ids = {s: i for i, s in enumerate(states)}
    core_margins = []
    transition_count = 0
    for i, (state, row) in enumerate(zip(states, GEO.core_rows())):
        d, z = state
        if state in NUCLEUS:
            assert core[i] >= BOUNDARY
        else:
            margin = DEN*core[i]-GEO.core_numerator(row, core, profile)
            assert margin >= 0
            if state == TARGET:
                assert SOURCE_DENOMINATOR*margin >= DEN*SCALE
            core_margins.append(margin)
        if d == 0:
            assert core[i] == core[ids[(0, -z)]]
        if d == 4:
            assert core[i] <= profile[(-800*z)//3**d+64800]
        if 6*abs(z) >= 242*3**d:
            assert core[i]*(3**d+abs(z)) <= SCALE*3**d
            exterior_core += 1
        for e in (0, 1):
            following, _ = GEO.rational_step((d, Q(z)), e)
            coefficient = GEO.COEFFICIENTS[e]
            if following[0] < 0:
                following, coefficient = GEO.swap(following), GEO.COEFFICIENTS[0]
            assert (following, coefficient) == GEO.folded_step(state, e)
            transition_count += 1
    old = json.loads(OLD.DEFAULT_CERTIFICATE.read_text())
    old_result = OLD.verify(old)
    old_core = dict(zip(OLD.finite_states(), old['core_values']))
    assert all(Q(old_core[s], OLD.SCALE) >= Q(1, SOURCE_DENOMINATOR) for s in NUCLEUS)
    # Uniform killed-operator contraction, later interpolated between endpoints.
    tail_denominator = 1 << 55
    old_margin = min(old_result['minimum_profile_margin_numerator'],
                     old_result['minimum_core_margin_numerator'])
    assert 5*old_margin*tail_denominator >= 7*OLD.DENOMINATOR*OLD.SCALE
    assert min(min(margins), min(core_margins))*tail_denominator >= 7*DEN*SCALE
    eta = 1-Q(1, tail_denominator)
    assert max(ratio, 4*alpha) <= eta
    assert max(Q(*old_result['real_tail_ratio']), Q(*old_result['folded_tail_ratio'])) <= eta
    maps = 0
    for d in (5, 6, 10, 30, 100):
        a = 3**d
        points = set(range(-40, 41))
        for multiple in (-81, -40, -1, 0, 1, 40, 81):
            points.update(multiple*a+offset for offset in (-1, 0, 1))
        for z in points:
            for e in (0, 1):
                following, _ = GEO.rational_step((d, Q(z)), e)
                x = -Q(z, a)
                xp = -following[1]/GEO.power3(following[0])
                lower = (3**e*x-e)/2
                assert lower <= xp <= lower+Q(1, 2*3**(6-e))
                maps += 1
    digest = hashlib.sha256(json.dumps([profile, core], separators=(',', ':')).encode()).hexdigest()
    return dict(profile_cells=129600, finite_states=19596, stopped_rows=2,
                interface_states=sum(d == 4 for d, _ in states),
                exterior_profile_cells=exterior_profile, exterior_core_states=exterior_core,
                minimum_profile_margin_numerator=min(margins),
                minimum_core_margin_numerator=min(core_margins),
                margin_denominator=DEN*SCALE, maximum_value_numerator=max(profile+core),
                value_denominator=SCALE, stopped_bound=700000,
                return_tail_constant=1400000,
                return_tail_ratio=[tail_denominator-1, tail_denominator],
                independent_finite_transitions=transition_count, rescaled_map_checks=maps,
                real_tail_ratio=[ratio.numerator, ratio.denominator],
                witness_sha256=digest, earlier_witness_sha256=old_result['witness_sha256'])


def folded_rational_step(state, bit, q):
    d, z = state
    following, _ = GEO.rational_step((d, Q(z)), bit)
    weight = Q(3**((q-1)*bit), 2**q)
    if following[0] < 0:
        following, weight = GEO.swap(following), Q(1, 2**q)
    assert following[1].denominator == 1
    return (following[0], following[1].numerator), weight


def finite_renewal_checks():
    checks = covariance = rewards = 0
    for q in (2, 3):
        last = 14
        kernel = [[[Q(0) for _ in NUCLEUS] for _ in NUCLEUS] for _ in range(last+1)]
        reward = [[Q(0) for _ in NUCLEUS] for _ in range(last+1)]
        direct = [[Q(0) for _ in NUCLEUS] for _ in range(last+1)]
        for i, start in enumerate(NUCLEUS):
            killed = full = {start: Q(1)}
            for t in range(1, last+1):
                nxt = defaultdict(Q)
                for s, mass in killed.items():
                    for e in (0, 1):
                        child, w = folded_rational_step(s, e, q)
                        flow = mass*w
                        if child in NUCLEUS:
                            kernel[t][i][NUCLEUS.index(child)] += flow
                        else:
                            nxt[child] += flow
                            if child == TARGET:
                                reward[t][i] += flow
                killed = nxt
                nxt = defaultdict(Q)
                for s, mass in full.items():
                    for e in (0, 1):
                        child, w = folded_rational_step(s, e, q)
                        nxt[child] += mass*w
                full = nxt
                direct[t][i] = full.get(TARGET, Q(0))
        reconstructed = [[Q(0) for _ in NUCLEUS] for _ in range(last+1)]
        for t in range(last+1):
            for i in range(2):
                reconstructed[t][i] = reward[t][i]+sum(
                    kernel[h][i][j]*reconstructed[t-h][j]
                    for h in range(1, t+1) for j in range(2))
                assert reconstructed[t][i] == direct[t][i]
                checks += 1
        full_nucleus = NUCLEUS+((-1, 2), (-2, 8))
        full_kernel = [[[Q(0) for _ in full_nucleus] for _ in full_nucleus]
                       for _ in range(last+1)]
        full_reward = [[Q(0) for _ in full_nucleus] for _ in range(last+1)]
        for i, start in enumerate(full_nucleus):
            active = {start: Q(1)}
            for t in range(1, last+1):
                following = defaultdict(Q)
                for state, amount in active.items():
                    for e in (0, 1):
                        child, _ = RET.fractional_step(state, e)
                        flow = amount*Q(3**((q-1)*e), 2**q)
                        if child in full_nucleus:
                            full_kernel[t][i][full_nucleus.index(child)] += flow
                        else:
                            following[child] += flow
                            if child == (1, -1):
                                full_reward[t][i] += flow
                            elif child == (-1, 1):
                                full_reward[t][i] += flow*Q(1, 3**(q-1))
                active = following
        for t in range(1, last+1):
            for i, (di, _) in enumerate(NUCLEUS):
                assert full_reward[t][i] == reward[t][i]
                rewards += 1
                for j, (dj, _) in enumerate(NUCLEUS):
                    a, b = full_kernel[t][i][j], full_kernel[t][i][j+2]
                    assert kernel[t][i][j] == a+b/Q(3)**((q-1)*dj)
                    assert full_kernel[t][i+2][j+2] == a*Q(3)**((q-1)*(dj-di))
                    assert full_kernel[t][i+2][j] == b/Q(3)**((q-1)*(di+dj))
                    covariance += 3
    paths = [
        ((1, -2), (2, -8), '00001011110', True),
        ((2, -8), (1, -2), '000111', True),
        ((1, -2), (-1, 2), '000111', False),
        ((1, -2), (2, -8), '00011101011000000', False),
        ((2, -8), (1, -2), '000111010000', False),
        ((1, -1), (1, -2), '00111010000', False),
        ((-1, 1), (1, -1), '100000', False),
    ]
    for start, target, word, folded in paths:
        state = start
        for position, bit in enumerate(map(int, word)):
            state = (folded_rational_step(state, bit, 2)[0] if folded
                     else RET.fractional_step(state, bit)[0])
            if folded and position+1 < len(word):
                assert state not in NUCLEUS
        assert state == target, (start, target, word, state)
    return dict(renewal_convolution_checks=checks, reflected_kernel_checks=covariance,
                reflected_reward_checks=rewards, path_checks=len(paths), horizon=14)


def single_pair_obstruction():
    """A finite lower certificate: killing only the first reflected pair fails."""
    start = (2, -8)
    states, ids, edges = [start], {start: 0}, []
    for state in states:
        row = []
        for e in (0, 1):
            child, partner = RET.step(state, e)
            assert (child, partner) == RET.fractional_step(state, e)
            if child == start:
                row.append(-1)
            elif child in ((0, 0), (1, -2), (-1, 2)) or abs(child[0]) > 8 or abs(child[1]) > 1000:
                row.append(-2)
            else:
                if child not in ids:
                    ids[child] = len(states)
                    states.append(child)
                row.append(ids[child])
        edges.append(row)
    weights, scale = RET.lower_weights(), RET.SCALE
    mass, returned = [scale]+[0]*(len(states)-1), 0
    for _ in range(600):
        following = [0]*len(states)
        for i, amount in enumerate(mass):
            if not amount:
                continue
            for bit, child in enumerate(edges[i]):
                flow = amount*weights[bit]//scale
                if child == -1:
                    returned += flow
                elif child >= 0:
                    following[child] += flow
        mass = following
    # First passage after the last return, as in (RT12) of Section 3.1.
    # In integer coordinates (-1, 2) represents the swapped state (-1, 2/3).
    assert RET.EXPONENT == Q(27, 10) and len(states) == 10164
    assert Q(returned, scale) > Q("1.00074")
    state = start
    for i, bit in enumerate(map(int, "000111"), 1):
        state, _ = RET.fractional_step(state, bit)
        if i < 6:
            assert state not in (start, (1, -2), (-1, 2))
    assert state == (-1, 2)
    return dict(states=len(states), horizon=600, return_lower_numerator=returned,
                denominator=scale, avoided_states=[[1, -2], [-1, 2]])


def audit_lattice(witness):
    states = [(d, z) for d in range(5) for z in range(-81*3**d+1, 81*3**d)
              if (d, z) != (0, 0)]
    core = dict(zip(states, (Q(x, 2**32) for x in witness['core_values'])))
    profile = [Q(x, 2**32) for x in witness['profile_values']]

    def value(d, z):
        if (d, z) == (0, 0):
            return Q(0)
        a = 3**d
        if abs(z) >= 81*a:
            return Q(a, a+abs(z))
        if d < 5:
            return core[d, z]
        return profile[(-800*z)//a+64800]

    count = 0
    for d in list(range(31))+[100]:
        a = 3**d
        points = set(range(-81*a-3, 81*a+4)) if d < 5 else set()
        for k in range(-72000, 72001, 317):
            z = (k*a)//800
            points.update((z-1, z, z+1))
        for z in (-100*a, -81*a, -121*a//3, 0, 121*a//3, 81*a, 100*a):
            points.update((z-1, z, z+1))
        for z in points:
            if (d, z) in NUCLEUS:
                assert value(d, z) >= Q(1, 100000)
            else:
                rhs = Q(int((d, z) == (1, -1)), 100000)
                for e in (0, 1):
                    f = (e+z) % 2
                    nd = d+f-e
                    nz = (3**f*Q(z)+Q(3)**nd*e-f)/2
                    weight = Q(153894 if e == 0 else 996151, 1000000)
                    if nd < 0:
                        nz, nd, weight = -nz/Q(3)**nd, -nd, Q(153894, 1000000)
                    assert nz.denominator == 1
                    rhs += weight*value(nd, nz.numerator)
                assert value(d, z) >= rhs, (d, z, value(d, z)-rhs)
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--scalar', action='store_true')
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--certificate', type=Path, default=DEFAULT)
    args = parser.parse_args()
    witness = construct(args.scalar) if args.rebuild else json.loads(args.certificate.read_text())
    result = check_witness(witness)
    result['renewal_checks'] = finite_renewal_checks()
    result['single_pair_obstruction'] = single_pair_obstruction()
    if args.rebuild:
        witness['source'] = Path(__file__).name
        witness['scope'] = (
            'Stopped supersolution at q=27/10 outside the two folded return states. Section '
            '3.1 of Joint extremes proves the all-state extension, interpolation and spectral '
            'criterion.')
        witness['verification'] = result
        args.certificate.write_text(json.dumps(witness, indent=2)+'\n')
    else:
        assert witness['verification'] == result
    print('PASS stopped return certificate: '+json.dumps(result, sort_keys=True), flush=True)
    if args.audit:
        count = audit_lattice(witness)
        print(f'PASS independent stopped lattice audit: {count:,} states, including exponent 100')


if __name__ == '__main__':
    main()
