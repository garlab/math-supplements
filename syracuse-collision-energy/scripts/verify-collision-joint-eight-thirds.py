#!/usr/bin/env python3
"""Check the all-state occupation certificate at joint exponent 8/3.

The witness has 32,400 real profile cells and 6,475 finite states.
Proposition 7.4 of Collision energy extends the finite inequalities
to all lattice states and both real tails. Certificate decisions use only
integers and exact fractions.
--rebuild jointly constructs the profile and finite table, then verifies
every final inequality before writing. --audit independently evaluates the
inequality on actual lattice states; that finite audit is not the tail proof.
"""

import argparse
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path


DEFAULT_CERTIFICATE = Path(__file__).resolve().parent.parent / (
    'paper/syracuse-collision-energy/certificates/collision-joint-eight-thirds.json')
RADIUS, DEPTH, GRID = 81, 4, 200
OFFSET, COUNT = RADIUS*GRID, 2*RADIUS*GRID
SCALE = 1 << 40
DENOMINATOR = 1000000
COEFFICIENTS = (157491, 982779)
SOURCE_DENOMINATOR = 100000
TARGET = (1, -1)
MAXIMUM = Q(7, 5)


def ceil_div(numerator, denominator):
    return -(-numerator//denominator)


def ceil_scaled(value):
    return ceil_div(SCALE*value.numerator, value.denominator)


def parameters():
    return dict(exponent=[8, 3], radius=RADIUS, profile_depth=DEPTH,
                grid=GRID, scale=SCALE, source_denominator=SOURCE_DENOMINATOR,
                coefficient_numerators=list(COEFFICIENTS),
                coefficient_denominator=DENOMINATOR,
                maximum_value=[MAXIMUM.numerator, MAXIMUM.denominator])


def profile_rows_fast():
    rows = []
    for k in range(-OFFSET, OFFSET):
        pair = []
        for bit in (0, 1):
            power = 3**(DEPTH+1-bit)
            left = 3**bit*k-bit*GRID
            right = power*(3**bit*(k+1)-bit*GRID)+GRID
            lower, upper = Q(left, 2*GRID), Q(right, 2*GRID*power)
            first, last = left//2+OFFSET, right//(2*power)+OFFSET
            outside = Q(0)
            if lower <= -RADIUS:
                outside = max(outside, 1/(1+max(-upper, Q(RADIUS))))
            if upper >= RADIUS:
                outside = max(outside, 1/(1+max(lower, Q(RADIUS))))
            pair.append((max(first, 0), min(last+1, COUNT), ceil_scaled(outside)))
        rows.append(tuple(pair))
    return rows


def profile_rows_rational():
    """Separate endpoint calculation directly from the affine maps."""
    rows = []
    for k in range(-OFFSET, OFFSET):
        left, right = Q(k, GRID), Q(k+1, GRID)
        pair = []
        for bit in (0, 1):
            lower = (3**bit*left-bit)/2
            upper = (3**bit*right-bit)/2+Q(1, 2*3**(DEPTH+1-bit))
            first = (GRID*lower).__floor__()+OFFSET
            last = (GRID*upper).__floor__()+OFFSET
            outside = Q(0)
            if lower <= -RADIUS:
                outside = max(outside, 1/(1+abs(min(upper, Q(-RADIUS)))))
            if upper >= RADIUS:
                outside = max(outside, 1/(1+abs(max(lower, Q(RADIUS)))))
            pair.append((max(first, 0), min(last+1, COUNT), ceil_scaled(outside)))
        rows.append(tuple(pair))
    return rows


def supremum(values, interval):
    first, last, outside = interval
    return max(outside, max(values[first:last], default=0)) if first < last else outside


def finite_states():
    return [(d, z) for d in range(DEPTH)
            for z in range(-RADIUS*3**d+1, RADIUS*3**d)
            if (d, z) != (0, 0)]


def folded_step(state, bit):
    d, z = state
    partner = bit ^ (z & 1)
    following_d = d+partner-bit
    if following_d < 0:
        assert d == 0 and bit == 1 and partner == 0
        return (1, -(3*z+1)//2), COEFFICIENTS[0]
    numerator = 3**partner*z+3**following_d*bit-partner
    assert numerator % 2 == 0
    return (following_d, numerator//2), COEFFICIENTS[bit]


def core_rows():
    states = finite_states()
    ids = {state: i for i, state in enumerate(states)}
    rows = []
    for state in states:
        row = []
        for bit in (0, 1):
            following, coefficient = folded_step(state, bit)
            d, z = following
            a = 3**d
            if following in ids:
                entry = ('core', ids[following])
            elif following == (0, 0):
                entry = ('boundary', 0)
            elif abs(z) >= RADIUS*a:
                entry = ('boundary', ceil_div(SCALE*a, a+abs(z)))
            else:
                assert d >= DEPTH
                entry = ('profile', (-GRID*z)//a+OFFSET)
            row.append((coefficient, *entry))
        rows.append(tuple(row))
    return rows


def core_numerator(row, core, profile):
    return sum(c*(core[j] if kind == 'core' else
                  profile[j] if kind == 'profile' else j)
               for c, kind, j in row)


def construct():
    rows, finite_rows = profile_rows_fast(), core_rows()
    states = finite_states()
    interfaces = [(i, (-GRID*z)//(3**d)+OFFSET)
                  for i, (d, z) in enumerate(states) if d == DEPTH-1]
    forcing = [ceil_div(2*SCALE, 5*(GRID+max(abs(k), abs(k+1)))**2)
               for k in range(-OFFSET, OFFSET)]
    profile, core = [0]*COUNT, [0]*len(states)
    for sweep in range(1, 6001):
        next_profile = [
            ceil_div(sum(c*supremum(profile, interval)
                         for c, interval in zip(COEFFICIENTS, row)), DENOMINATOR)
            +forcing[i] for i, row in enumerate(rows)]
        next_core = [
            ceil_div(core_numerator(row, core, profile), DENOMINATOR)
            +(ceil_div(SCALE, SOURCE_DENOMINATOR) if states[i] == TARGET else 0)
            for i, row in enumerate(finite_rows)]
        for i, j in interfaces:
            next_profile[j] = max(next_profile[j], core[i])
        assert all(x <= y for x, y in zip(profile, next_profile))
        assert all(x <= y for x, y in zip(core, next_core))
        if next_profile == profile and next_core == core:
            break
        profile, core = next_profile, next_core
        if sweep % 500 == 0:
            print(f'construction sweep {sweep}', flush=True)
        if max(profile+core) > 100000*SCALE:
            raise RuntimeError('Reject divergent construction')
    else:
        raise RuntimeError('Construction did not reach an integer fixed point')
    # Keep the exact integer fixed point: rounding an inflated table can break
    # core rows with almost no slack. Interface constraints were solved jointly.
    return dict(parameters=parameters(),
                construction=dict(joint_sweeps=sweep),
                profile_values=profile, core_values=core)


def power3(d):
    return Q(3**max(d, 0), 3**max(-d, 0))


def rational_step(state, bit):
    d, z = state
    partner = (bit+z.numerator) % 2
    following_d = d+partner-bit
    return (following_d, (3**partner*z+power3(following_d)*bit-partner)/2), partner


def swap(state):
    d, z = state
    return -d, -z/power3(d)


def check_symmetry_and_maps():
    swaps = maps = transitions = 0
    for d in range(-6, 7):
        for j in range(-30, 31):
            state = d, Q(j, 3**max(0, -d))
            for bit in (0, 1):
                following, partner = rational_step(state, bit)
                other, other_partner = rational_step(swap(state), partner)
                assert other == swap(following) and other_partner == bit
                # Equality of exponents of 3 proves the weight identity for all q.
                assert bit+following[0] == d+partner
                swaps += 1
    for state in finite_states():
        for bit in (0, 1):
            following, _ = rational_step((state[0], Q(state[1])), bit)
            coefficient = COEFFICIENTS[bit]
            if following[0] < 0:
                following, coefficient = swap(following), COEFFICIENTS[0]
            assert (following, coefficient) == folded_step(state, bit)
            transitions += 1
    for d in (4, 5, 6, 10, 30, 100):
        a = 3**d
        samples = set(range(-40, 41))
        for multiple in (-81, -40, -1, 0, 1, 40, 81):
            samples.update(multiple*a+offset for offset in (-1, 0, 1))
        for z in samples:
            x = -Q(z, a)
            for bit in (0, 1):
                following, _ = rational_step((d, Q(z)), bit)
                xp = -following[1]/power3(following[0])
                lower = (3**bit*x-bit)/2
                assert lower <= xp <= lower+Q(1, 2*3**(DEPTH+1-bit))
                maps += 1
    return dict(swap_checks=swaps, independent_finite_transitions=transitions,
                large_exponent_map_checks=maps, largest_sampled_exponent=100)


def consequence_constants():
    alpha, beta = (Q(c, DENOMINATOR) for c in COEFFICIENTS)
    # The cubes of the actual weights are 1/256 and 243/256.
    assert 256*COEFFICIENTS[0]**3 > DENOMINATOR**3
    assert 256*COEFFICIENTS[1]**3 > 243*DENOMINATOR**3
    tail_ratio = 2*alpha+Q(2*(RADIUS+1), 3*RADIUS+1)*beta
    assert tail_ratio < 1 and 4*alpha < 1
    assert Q(3, 2) < Q(5, 3) < 2
    assert 3**10 < 7**3*2**8  # 3^(2 sigma) 2^(-q) < 7.
    # The prefix multiplier increases with q on [8/3, 27/10] (Section 7.3).
    assert 3**34 < 7**10*2**27
    assert Q(5, 4)**3 < 2  # 2^(1-p) < 4/5.
    prefix_constant = 13448*7
    entrance = 56*prefix_constant*5
    source_tail = 128*prefix_constant*5
    occupation = MAXIMUM*SOURCE_DENOMINATOR
    assert occupation.denominator == 1
    assert Q(8, 3)*Q(199, 200) == Q(199, 75) > Q(53, 20)
    assert 128-Q(199, 200)*(126+Q(1, 10)) == Q(5061, 2000) > Q(5, 2)
    assert 256-Q(199, 200)*(254+Q(1, 8)) == Q(5033, 1600) > Q(53, 20)
    return dict(occupation_constant=int(occupation), prefix_constant=prefix_constant,
                entrance_mass_upper=entrance, carry_tail_constant=source_tail,
                green_upper=1+int(occupation)*entrance,
                real_tail_ratio=[tail_ratio.numerator, tail_ratio.denominator],
                folded_tail_ratio=[(4*alpha).numerator, (4*alpha).denominator])


def verify(witness):
    assert witness['parameters'] == parameters()
    profile, core = witness['profile_values'], witness['core_values']
    states = finite_states()
    assert len(profile) == COUNT == 32400 and len(core) == len(states) == 6475
    assert all(type(x) is int and 0 < x and 5*x <= 7*SCALE for x in profile+core)
    rows = profile_rows_rational()
    assert rows == profile_rows_fast()
    margins = []
    for value, row in zip(profile, rows):
        margin = DENOMINATOR*value-sum(
            c*supremum(profile, interval) for c, interval in zip(COEFFICIENTS, row))
        assert margin >= 0
        margins.append(margin)
    outer_profile = 0
    for k, value in zip(range(-OFFSET, OFFSET), profile):
        farthest = max(abs(k), abs(k+1))
        if 6*farthest >= (3*RADIUS-1)*GRID:
            assert value*(GRID+farthest) <= SCALE*GRID
            outer_profile += 1
    ids = {state: i for i, state in enumerate(states)}
    # Boundary values for interpolation of the two stopped potentials.
    for state in ((1, -2), (2, -8)):
        assert core[ids[state]]*SOURCE_DENOMINATOR >= SCALE
    core_margins = []
    outer_core = 0
    for i, (state, row) in enumerate(zip(states, core_rows())):
        margin = DENOMINATOR*core[i]-core_numerator(row, core, profile)
        assert margin >= 0
        if state == TARGET:
            assert SOURCE_DENOMINATOR*margin >= DENOMINATOR*SCALE
        d, z = state
        if d == 0:
            assert core[i] == core[ids[(0, -z)]]
        if d == DEPTH-1:
            assert core[i] <= profile[(-GRID*z)//(3**d)+OFFSET]
        if 6*abs(z) >= (3*RADIUS-1)*3**d:
            assert core[i]*(3**d+abs(z)) <= SCALE*3**d
            outer_core += 1
        core_margins.append(margin)
    constants, algebra = consequence_constants(), check_symmetry_and_maps()
    digest = hashlib.sha256(json.dumps([profile, core], separators=(',', ':')).encode()).hexdigest()
    return dict(profile_cells=len(profile), finite_states=len(core),
                interface_states=sum(d == DEPTH-1 for d, _ in states),
                outer_profile_cells=outer_profile, outer_core_states=outer_core,
                minimum_profile_margin_numerator=min(margins),
                minimum_core_margin_numerator=min(core_margins),
                margin_denominator=DENOMINATOR*SCALE,
                maximum_value_numerator=max(profile+core), value_denominator=SCALE,
                witness_sha256=digest, algebra_checks=algebra, **constants)


def audit_lattice(witness):
    """Independent direct values and transitions, separate from row helpers."""
    states = [(d, z) for d in range(4) for z in range(-81*3**d+1, 81*3**d)
              if (d, z) != (0, 0)]
    core = dict(zip(states, (Q(x, 2**40) for x in witness['core_values'])))
    profile = [Q(x, 2**40) for x in witness['profile_values']]

    def value(d, z):
        if (d, z) == (0, 0):
            return Q(0)
        a = 3**d
        if abs(z) >= 81*a:
            return Q(a, a+abs(z))
        if d < 4:
            return core[d, z]
        return profile[(-200*z)//a+16200]

    count = 0
    for d in list(range(31))+[100]:
        a = 3**d
        points = set(range(-81*a-3, 81*a+4)) if d < 4 else set()
        for k in range(-18000, 18001, 79):
            z = (k*a)//200
            points.update((z-1, z, z+1))
        for z in (-100*a, -81*a, -121*a//3, 0, 121*a//3, 81*a, 100*a):
            points.update((z-1, z, z+1))
        for z in sorted(points):
            rhs = Q(int((d, z) == (1, -1)), 100000)
            for e in (0, 1):
                f = (e+z) % 2
                nd = d+f-e
                nz = (3**f*Q(z)+Q(3)**nd*e-f)/2
                weight = Q(157491 if e == 0 else 982779, 1000000)
                if nd < 0:
                    nz, nd, weight = -nz/Q(3)**nd, -nd, Q(157491, 1000000)
                assert nz.denominator == 1
                rhs += weight*value(nd, nz.numerator)
            assert value(d, z) >= rhs, (d, z, value(d, z)-rhs)
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--certificate', type=Path, default=DEFAULT_CERTIFICATE)
    args = parser.parse_args()
    witness = construct() if args.rebuild else json.loads(args.certificate.read_text())
    result = verify(witness)
    if args.rebuild:
        witness['source'] = Path(__file__).name
        witness['scope'] = (
            'Rational witness at q=8/3 for Proposition 7.4 of Collision energy. '
            'Section 7.4 proves the extension to the whole lattice. Section 7.5 '
            'deduces the uniform moment bounds for orders strictly below 8/3.')
        witness['verification'] = result
        args.certificate.write_text(json.dumps(witness, indent=2)+'\n')
    else:
        assert witness['verification'] == result
    print('PASS exact 8/3 occupation supersolution: '+json.dumps(result, sort_keys=True),
          flush=True)
    if args.audit:
        count = audit_lattice(witness)
        print(f'PASS independent direct supersolution audit: {count:,} lattice states, '
              'including every finite-table state, interfaces, tails and exponent 100')


if __name__ == '__main__':
    main()
