#!/usr/bin/env python3
"""Check finite inputs to the critical joint-density tail lower bound.

Check the threshold witness, negative exponential moment, binary
numerators, normalized offsets, first-return convolution and interval
packing. See Section 4.2 of Joint extremes for the binary return law.
--rebuild writes the verification record using the supplied witness.
"""

import argparse
from collections import defaultdict
from fractions import Fraction as Q
import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parent/'paper/syracuse-joint-extremes/certificates/collision-joint-tail.json'


def module(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


B = module('verify-collision-threshold-bracket.py', 'tail_bracket_input')
R = module('verify-collision-joint-return.py', 'tail_binary_coupling')
START, LAST = (1, -2), 14


def pair(value):
    return [value.numerator, value.denominator]


def input_bound():
    witness = json.loads(B.DEFAULT.read_text())
    checked = B.verify(witness)
    assert checked == witness['verification']
    # w_(q-1)(0) = 2 w_q(0), w_(q-1)(1) = (2/3) w_q(1).
    # Use the left endpoint for bit zero and right endpoint for bit one.
    upper = 2*Q(B.UPPER_WEIGHTS[0], B.DEN)+Q(2, 3)*Q(B.LOWER_WEIGHTS[1]+1, B.DEN)
    assert upper < Q(243, 250)
    return dict(input_witness_sha256=checked['witness_sha256'],
                bit_weight_sum_upper=pair(upper), negative_moment_upper=[243, 250])


def recover(numerator, height, ones):
    # Remove the innermost bit using A = 2 A_rest + e*3^(n-e).
    code = 0
    for i in range(height):
        bit = numerator % 2
        ones -= bit
        assert ones >= 0
        numerator = (numerator-bit*3**ones)//2
        code += bit << i
    assert numerator == ones == 0
    return code


def word_record(bits):
    state, partner, visits = START, [], []
    c, y, zsum = Q(1), Q(0), Q(0)
    fc, fy = Q(1), Q(0)
    for h, bit in enumerate(bits, 1):
        if bit:
            zsum += 1/(3*c)
        c, y = Q(3**bit, 2)*c, (3**bit*y+bit)/2
        state, f = R.fractional_step(state, bit)
        partner.append(f)
        fc, fy = Q(3**f, 2)*fc, (3**f*fy+f)/2
        if state == START:
            visits.append(h)
    assert zsum == y/c
    assert state == START
    assert c == fc and 3*y+2 == 2*fc+fy
    assert (y*2**len(bits)).denominator == 1
    return dict(h=len(bits), n=sum(bits), a=int(y*2**len(bits)),
                bits=''.join(map(str, bits)), partner=''.join(map(str, partner)),
                visits=visits)


def binary_checks():
    # state, code, ones, numerator, independently accumulated Y/c, first return.
    active = [(START, 0, 0, 0, Q(0), 0)]
    all_counts, first_counts = [{0: 1}], [{}]
    records, checks, separations, digest = [], 0, 0, hashlib.sha256()
    for h in range(1, LAST+1):
        following, seen, ball_groups = [], set(), defaultdict(list)
        full, first = defaultdict(int), defaultdict(int)
        for state, code, n, a, zsum, hit in active:
            for bit in (0, 1):
                child, _ = R.step(state, bit)
                nc, nn = code+(bit << (h-1)), n+bit
                na = 3**bit*a+bit*2**(h-1)
                nz = zsum+(Q(2**(h-1), 3**(n+1)) if bit else 0)
                assert nz == Q(na, 3**nn)
                assert recover(na, h, nn) == nc
                assert (nn, na) not in seen
                seen.add((nn, na))
                ball_groups[nn, na % 3**nn].append(na)
                nhit = hit or (h if child == START else 0)
                following.append((child, nc, nn, na, nz, nhit))
                checks += 1
                if child == START:
                    full[nn] += 1
                    if not hit:
                        first[nn] += 1
                    bits = [(nc >> i) & 1 for i in range(h)]
                    rec = word_record(bits)
                    assert rec['n'] == nn and rec['a'] == na
                    assert rec['visits'][0] == nhit
                    records.append(rec)
                    digest.update(f'{h},{nc},{nn},{na},{nhit}\n'.encode())
        for (n, _), numerators in ball_groups.items():
            ordered = sorted(numerators)
            for a, b in zip(ordered, ordered[1:]):
                assert b-a >= 3**n
                separations += 1
        active = following
        all_counts.append(dict(full))
        first_counts.append(dict(first))
    convolution_checks = 0
    for q in (2, 3):
        # All time-h denominators are 2^(q*h), so convolutions are integral.
        full = [sum(count*3**((q-1)*n) for n, count in row.items())
                for row in all_counts]
        first = [sum(count*3**((q-1)*n) for n, count in row.items())
                 for row in first_counts]
        for h in range(1, LAST+1):
            assert full[h] == sum(first[k]*full[h-k] for k in range(1, h+1))
            convolution_checks += 1
    assert separations > 0
    return records, dict(horizon=LAST, numerator_and_offset_checks=checks,
                         same_ball_interval_separations=separations,
                         scalar_renewal_coefficients=convolution_checks,
                         return_words=len(records),
                         primitive_counts=[sorted(row.items()) for row in first_counts],
                         word_sha256=digest.hexdigest())


def ball(record, seed=False):
    h, n, a = (record[key] for key in ('h', 'n', 'a'))
    level = n+int(seed)
    modulus = 3**level
    residue = (a+(3**n if seed else 0))*pow(2**h, -1, modulus) % modulus
    return level, residue


def intersection(left, right):
    n, r = left
    m, s = right
    return Q(1, 3**max(n, m)) if (r-s) % 3**min(n, m) == 0 else Q(0)


def packing_checks(records):
    extra = [word_record(list(map(int, bits))) for bits in
             ('00011101101101100010', '000111010111101110001000001')]
    assert all(row['visits'] == [row['h']] for row in extra)
    # The one-bit return 1 overlaps a reversed primitive base address,
    # and a reversed primitive partner address. No marginal prefix code.
    left = extra[-1]
    right = next(row for row in records if row['bits'] == '000111010000')
    assert left['bits'].endswith('1') and right['partner'].endswith('1')
    family = records+extra
    groups = defaultdict(list)
    for row in family:
        groups[row['h'], row['n'], ball(row)].append(row['a'])
    separations = 0
    for (_, n, _), numerators in groups.items():
        ordered = sorted(numerators)
        for a, b in zip(ordered, ordered[1:]):
            assert b-a >= 3**n
            separations += 1
    categories = len({(row['h'], row['n']) for row in family})
    slopes = [Q(3**row['n'], 2**row['h']) for row in family]
    balls = [ball(row) for row in family]
    moment = sum(c*Q(1, 3**row['n'])*(Q(row['a'], 2**row['h'])+c/2)
                 for row, c in zip(family, slopes))
    energy = sum(c*d*intersection(b, a) for c, b in zip(slopes, balls)
                 for d, a in zip(slopes, balls))
    assert energy <= 2*categories*moment
    # E = 1+3 Z_3: exact seeded mass, support, and Cauchy--Schwarz.
    seeded = sorted(set(ball(row, True) for row in family))
    maximal = []
    for n, r in seeded:
        if not any(n >= m and (r-s) % 3**m == 0 for m, s in maximal):
            maximal.append((n, r))
    support = sum(Q(1, 3**n) for n, _ in maximal)
    mass = sum(Q(1, 3*2**row['h']) for row in family)
    assert mass**2 <= support*energy
    # Concatenated normalized offsets: Z_(uv) = Z_u + Z_v/c_u.
    compositions = 0
    primitives = [row for row in family if row['visits'] == [row['h']]]
    for u in primitives:
        for v in primitives:
            uv = word_record(list(map(int, u['bits']+v['bits'])))
            assert Q(uv['a'], 3**uv['n']) == Q(u['a'], 3**u['n'])+Q(v['a'], 3**v['n'])*Q(2**u['h'], 3**u['n'])
            compositions += 1
    return dict(family_words=len(family), height_ones_classes=categories,
                interval_separations=separations, real_first_moment=pair(moment),
                full_energy=pair(energy), seed_mass=pair(mass), seed_support=pair(support),
                block_compositions=compositions,
                non_prefix_code_examples=dict(base=left, partner=right))


def verify():
    inputs = input_bound()
    records, binary = binary_checks()
    return dict(inputs=inputs, binary=binary, packing=packing_checks(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--certificate', type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = json.loads(json.dumps(verify()))
    if args.rebuild:
        record = dict(source=Path(__file__).name,
                      scope=('Finite checks of the reciprocal multiplier, binary numerators, '
                             'offsets, convolution and interval packing. Section 4.2 of Joint '
                             'extremes proves the binary return law. Section 8 gives the tail '
                             'limits.'),
                      verification=result)
        args.certificate.write_text(json.dumps(record, indent=2)+'\n')
    else:
        assert json.loads(args.certificate.read_text())['verification'] == result
    print('PASS joint-tail inputs: '+json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
