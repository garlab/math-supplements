#!/usr/bin/env python3
"""Check the finite inputs to critical joint-moment divergence.

Recheck the bracket witness, the time-weighted return bound and the
amplification comparison. Independently check binary address pairing
at fixed time and the four-state resolvent through time 14. Section 4.1
of Joint extremes gives the all-depth argument. --rebuild writes the
verification record using the supplied bracket witness.
"""

import argparse
from collections import defaultdict
from fractions import Fraction as Q
import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parent/'paper/syracuse-joint-extremes/certificates/collision-critical-moment.json'


def module(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


B = module('verify-collision-threshold-bracket.py', 'critical_bracket_input')
R = module('verify-collision-joint-return.py', 'critical_binary_coupling')
START = (1, -2)
NUCLEUS = ((1, -2), (2, -8), (-1, 2), (-2, 8))
LAST = 14
TIME_FACTOR = 1+Q(1, 10**10)
AMPLIFICATION = 1+Q(1, 10**7)
THETA = Q(99999, 100000)


def pair(value):
    return [value.numerator, value.denominator]


def time_bound():
    witness = json.loads(B.DEFAULT.read_text())
    checked = B.verify(witness)
    assert checked == witness['verification']
    eta = Q(999, 1000)
    a, b = TIME_FACTOR, AMPLIFICATION
    assert a*eta < 1
    # Abel summation of the complete first-return tail, including time zero.
    error = 20*(a-1)*(1+a/(1-a*eta))
    matrix = [[Q(x, B.SCALE) for x in row]
              for row in checked['upper']['matrix_numerators']]
    v = B.PERRON_VECTOR
    gaps = [THETA*v[i]-sum(matrix[i][j]*v[j] for j in range(2))-max(v)*error
            for i in range(2)]
    assert min(gaps) > 0
    assert 1/(1-THETA) == 100000
    width = B.RIGHT-B.LEFT
    assert width == Q(3, 10000)
    # b^(2*width) < a, checked without logarithms or floating-point powers.
    assert b.numerator**6*a.denominator**10000 < b.denominator**6*a.numerator**10000
    return dict(input_witness_sha256=checked['witness_sha256'],
                time_factor=pair(a), amplification=pair(b), contraction=pair(THETA),
                row_increment=pair(error), vector_gaps=[pair(x) for x in gaps],
                time_weighted_return_sum_upper=100000, exponent_width=pair(width))


def affine_bits(code, length):
    slope, offset = Q(1), Q(0)
    for i in range(length):
        bit = (code >> i) & 1
        slope, offset = Q(3**bit, 2)*slope, (3**bit*offset+bit)/2
    return slope, offset


def binary_pairing():
    # state, base code, partner code, base/partner one counts, two numerators.
    active = [(START, 0, 0, 0, 0, 0, 0)]
    returns = [{0: 1}]
    transitions = paired = direct = 0
    first_zero = None
    digest = hashlib.sha256()
    for h in range(1, LAST+1):
        following, partners, counts = [], set(), defaultdict(int)
        for state, base, partner, n, m, ae, af in active:
            for e in (0, 1):
                child, f = R.step(state, e)
                assert (child, f) == R.fractional_step(state, e)
                ec, fc = base+(e << (h-1)), partner+(f << (h-1))
                ne, nf = n+e, m+f
                pe, pf = 3**e*ae+e*2**(h-1), 3**f*af+f*2**(h-1)
                d, j = child
                slope = Q(3**max(d, 0), 3**max(-d, 0))
                z = Q(j, 3**max(0, -d))
                assert d+ne == 1+nf
                assert slope*pe-2**h*z == 2*3**nf+pf
                transitions += 1
                assert fc not in partners
                partners.add(fc)
                following.append((child, ec, fc, ne, nf, pe, pf))
                if child == START:
                    assert ne == nf
                    assert pf == 3*pe+2*(2**h-3**ne)
                    se, te = affine_bits(ec, h)
                    sf, tf = affine_bits(fc, h)
                    assert se == sf == Q(3**ne, 2**h)
                    assert te == Q(pe, 2**h) and tf == Q(pf, 2**h)
                    assert 3*te+2 == 2*sf+tf  # R g_e = g_f R.
                    direct += 1
                    counts[ne] += 1
                    digest.update(f'{h},{ec},{fc},{ne},{pe},{pf}\n'.encode())
                    if first_zero is None and ec % 2 == 0:
                        first_zero = dict(time=h, ones=ne,
                                          base=''.join(str((ec >> i) & 1) for i in range(h)),
                                          partner=''.join(str((fc >> i) & 1) for i in range(h)),
                                          base_numerator=pe, partner_numerator=pf)
        assert len(partners) == len(following) == 2**h
        assert partners == set(range(2**h))
        paired += len(partners)
        active = following
        returns.append(dict(counts))
    assert first_zero is not None
    assert any(len(counts) > 1 for counts in returns)
    return returns, dict(binary_transitions=transitions, paired_addresses=paired,
                         direct_return_compositions=direct, first_zero_return=first_zero,
                         return_counts=[sorted(c.items()) for c in returns],
                         return_word_sha256=digest.hexdigest(), horizon=LAST)


def renewal_convolution(returns):
    checks = transitions = 0
    for q in (2, 3):
        # Common denominator at time h is 2^(q*h), so convolutions are integral.
        kernel = [[[0]*4 for _ in range(4)] for _ in range(LAST+1)]
        for i, start in enumerate(NUCLEUS):
            active = {start: 1}
            for h in range(1, LAST+1):
                following = defaultdict(int)
                for state, amount in active.items():
                    for e in (0, 1):
                        child, _ = R.fractional_step(state, e)
                        flow = amount*3**((q-1)*e)
                        if child in NUCLEUS:
                            kernel[h][i][NUCLEUS.index(child)] += flow
                        else:
                            following[child] += flow
                        transitions += 1
                active = following
        full = [[[int(h == 0 and i == j) for j in range(4)]
                 for i in range(4)] for h in range(LAST+1)]
        for h in range(LAST+1):
            if h:
                for i in range(4):
                    for j in range(4):
                        full[h][i][j] = sum(kernel[t][i][k]*full[h-t][k][j]
                                           for t in range(1, h+1) for k in range(4))
            direct = sum(number*3**((q-1)*ones) for ones, number in returns[h].items())
            assert full[h][0][0] == direct
            checks += 1
    return dict(exact_resolvent_coefficients=checks,
                first_nucleus_return_transitions=transitions, exponents=[2, 3], horizon=LAST)


def verify():
    times = time_bound()
    returns, binary = binary_pairing()
    return dict(time_bound=times, binary_pairing=binary,
                return_resolvent=renewal_convolution(returns))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--certificate', type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = verify()
    # JSON normalizes the count pairs to lists on both paths.
    result = json.loads(json.dumps(result))
    if args.rebuild:
        record = dict(source=Path(__file__).name,
                      scope=('Finite time-weighted return estimates and checks of binary '
                             'address pairing and the return resolvent. Section 4.1 of Joint '
                             'extremes proves divergence at the critical moment.'),
                      verification=result)
        args.certificate.write_text(json.dumps(record, indent=2)+'\n')
    else:
        assert json.loads(args.certificate.read_text())['verification'] == result
    print('PASS critical-moment inputs: '+json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
