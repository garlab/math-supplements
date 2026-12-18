#!/usr/bin/env python3
"""Certify 2.6933 < q_* < 2.6936 for the common collision threshold.

The upper solution charges each exit its full future hit bound. The
lower solution discards exits. Section 3.2 of Joint extremes gives the
analytic extension and matrix comparison. Default verification uses
integer and rational arithmetic. --rebuild requires NumPy for monotone
iteration. --audit also checks direct lattice values.
"""

import argparse
from fractions import Fraction as Q
import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parent/'paper/syracuse-joint-extremes/certificates/collision-threshold-bracket.json'
spec = importlib.util.spec_from_file_location('bracket_geometry',
                                             ROOT/'verify-collision-joint-eight-thirds.py')
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)
G.RADIUS, G.DEPTH, G.GRID = 81, 5, 800
G.OFFSET, G.COUNT = 64800, 129600
G.SCALE, G.DENOMINATOR = 1 << 32, 1000000
G.COEFFICIENTS = (154765, 994564)
SCALE, DEN = G.SCALE, 100000000
NUCLEUS = ((1, -2), (2, -8))
LEFT, RIGHT = Q(26933, 10000), Q(3367, 1250)
ETA = Q(999, 1000)
UPPER_WEIGHTS, LOWER_WEIGHTS = (15460941, 99344845), (15457725, 99356929)
UPPER_BOX, LOWER_BOX = (12, 10000), (10, 3000)
PERRON_VECTOR = (5, 37)


def parameters():
    return dict(interval=[[LEFT.numerator, LEFT.denominator],
                          [RIGHT.numerator, RIGHT.denominator]],
                radius=81, profile_depth=5, grid=800, scale=SCALE,
                potential_weights=list(G.COEFFICIENTS), potential_denominator=1000000,
                boundary_value=[1, 2], maximum_value=5, contraction=[999, 1000],
                upper_weights=list(UPPER_WEIGHTS), lower_weights=list(LOWER_WEIGHTS),
                return_weight_denominator=DEN, upper_box=list(UPPER_BOX),
                lower_box=list(LOWER_BOX), perron_vector=list(PERRON_VECTOR))


def weight_power(q, bit):
    # w_q(bit)^b = 3^(bit*(a-b))/2^a for q=a/b.
    return 3**(bit*(q.numerator-q.denominator)), 1 << q.numerator


def compare_weight(bound, q, bit, upper):
    a, b = weight_power(q, bit)
    lhs = bound.numerator**q.denominator*b
    rhs = bound.denominator**q.denominator*a
    assert lhs > rhs if upper else lhs < rhs


def check_weights():
    compare_weight(ETA*Q(G.COEFFICIENTS[0], 1000000), LEFT, 0, True)
    compare_weight(ETA*Q(G.COEFFICIENTS[1], 1000000), RIGHT, 1, True)
    for bit in (0, 1):
        compare_weight(Q(UPPER_WEIGHTS[bit], DEN), LEFT, bit, True)
        compare_weight(Q(UPPER_WEIGHTS[bit]-1, DEN), LEFT, bit, False)
        compare_weight(Q(LOWER_WEIGHTS[bit], DEN), RIGHT, bit, False)
        compare_weight(Q(LOWER_WEIGHTS[bit]+1, DEN), RIGHT, bit, True)


def construct_potential(boundaries=None):
    import numpy as np
    if boundaries is None:
        boundaries = dict.fromkeys(NUCLEUS, SCALE//2)
    states, rows, cr = G.finite_states(), G.profile_rows_fast(), G.core_rows()
    profiles = []
    for bit in (0, 1):
        entries = [row[bit] for row in rows]
        width = max(last-first for first, last, _ in entries)
        indices = np.full((width, G.COUNT), G.COUNT, dtype=np.int64)
        for j, (first, last, _) in enumerate(entries):
            for k, i in enumerate(range(first, last)):
                indices[k, j] = i
        profiles.append((indices, np.array([v for _, _, v in entries], dtype=np.int64)))
    cores = []
    for bit in (0, 1):
        indices, bounds, coefficients = [], [], []
        for row in cr:
            c, kind, j = row[bit]
            indices.append(j if kind == 'core' else len(states)+j
                           if kind == 'profile' else len(states)+G.COUNT)
            bounds.append(j if kind == 'boundary' else 0)
            coefficients.append(c)
        cores.append(tuple(np.array(v, dtype=np.int64)
                           for v in (indices, bounds, coefficients)))
    faces = [(i, (-800*z)//3**d+64800)
             for i, (d, z) in enumerate(states) if d == 4]
    ii, jj = np.array(faces, dtype=np.int64).T
    boundary = [states.index(s) for s in boundaries]
    p, c = np.zeros(G.COUNT, dtype=np.int64), np.zeros(len(states), dtype=np.int64)
    for sweep in range(1, 12001):
        assert max(int(p.max()), int(c.max())) <= 6*SCALE
        assert sum(G.COEFFICIENTS)*7*SCALE+1000000 < 2**63
        px, cx = np.r_[p, 0], np.r_[c, p, 0]
        pn = sum(a*np.maximum(b, np.max(px[i], axis=0))
                 for a, (i, b) in zip(G.COEFFICIENTS, profiles))
        cn = sum(a*np.maximum(b, cx[i]) for i, b, a in cores)
        pn, cn = (pn+999999)//1000000+1, (cn+999999)//1000000+1
        cn[boundary] = list(boundaries.values())
        np.maximum.at(pn, jj, c[ii])
        if sweep <= 3:
            ps, cs = p.tolist(), c.tolist()
            expected_p = [G.ceil_div(sum(a*G.supremum(ps, row[bit])
                                        for bit, a in enumerate(G.COEFFICIENTS)), 1000000)+1
                          for row in rows]
            expected_c = [boundaries[state] if state in boundaries else
                          G.ceil_div(G.core_numerator(row, cs, ps), 1000000)+1
                          for state, row in zip(states, cr)]
            for i, j in faces:
                expected_p[j] = max(expected_p[j], cs[i])
            assert np.array_equal(pn, expected_p) and np.array_equal(cn, expected_c)
        assert np.all(pn >= p) and np.all(cn >= c)
        equal = np.array_equal(pn, p) and np.array_equal(cn, c)
        p, c = pn, cn
        if equal:
            return dict(profile_values=p.tolist(), core_values=c.tolist(), sweeps=sweep)
        if sweep % 1000 == 0:
            print(f'hitting-potential sweep {sweep}', flush=True)
    raise RuntimeError('Potential construction did not reach an integer fixed point')


def verify_potential(w, boundaries=None):
    if boundaries is None:
        boundaries = dict.fromkeys(NUCLEUS, SCALE//2)
    p, c = w['profile_values'], w['core_values']
    states = G.finite_states()
    assert len(p) == 129600 and len(c) == len(states) == 19596
    assert all(type(v) is int and 0 < v <= 5*SCALE for v in p)
    rows = G.profile_rows_rational()
    assert rows == G.profile_rows_fast()
    pm = [1000000*v-sum(a*G.supremum(p, row[bit])
                       for bit, a in enumerate(G.COEFFICIENTS))
          for v, row in zip(p, rows)]
    assert min(pm) >= 0
    cm, outside, faces = [], 0, 0
    ids = {s: i for i, s in enumerate(states)}
    for i, (s, row) in enumerate(zip(states, G.core_rows())):
        d, z = s
        assert type(c[i]) is int and 0 <= c[i] <= 5*SCALE
        if s in boundaries:
            assert c[i] == boundaries[s]
        else:
            assert c[i] > 0
            cm.append(1000000*c[i]-G.core_numerator(row, c, p))
        if d == 0:
            assert c[i] == c[ids[(0, -z)]]
        if d == 4:
            assert c[i] <= p[(-800*z)//3**d+64800]
            faces += 1
        if 6*abs(z) >= 242*3**d:
            assert c[i]*(3**d+abs(z)) <= SCALE*3**d
            outside += 1
    assert min(cm) >= 0
    exterior_profile = 0
    for k, v in zip(range(-64800, 64800), p):
        far = max(abs(k), abs(k+1))
        if 6*far >= 242*800:
            assert v*(800+far) <= SCALE*800
            exterior_profile += 1
    a, b = (Q(v, 1000000) for v in G.COEFFICIENTS)
    tail = 2*a+Q(41, 61)*b
    assert tail < 1 and 4*a < 1
    return dict(profile_cells=len(p), finite_states=len(c), interface_states=faces,
                exterior_profile_cells=exterior_profile, exterior_core_states=outside,
                minimum_profile_margin=min(pm), minimum_core_margin=min(cm),
                maximum_numerator=max(p+c), value_denominator=SCALE,
                exterior_ratio=[tail.numerator, tail.denominator])


def folded_step(state, bit):
    """Integer coupling, separate from the interval geometry implementation."""
    d, z = state
    f = (z+bit) % 2
    nd = d+f-bit
    if nd == -1:
        return (1, -(3*z+1)//2), 0
    numerator = 3**f*z+3**nd*bit-f
    assert numerator % 2 == 0
    return (nd, numerator//2), bit


def graph(box, stopping=NUCLEUS):
    depth, translation = box
    states, ids, rows = list(stopping), {s: i for i, s in enumerate(stopping)}, []
    for state in states:
        row = []
        for bit in (0, 1):
            child, weight_bit = folded_step(state, bit)
            if child in stopping:
                row.append(('hit', stopping.index(child), weight_bit))
            elif child == (0, 0):
                row.append(('zero', 0, weight_bit))
            elif child[0] > depth or abs(child[1]) > translation:
                row.append(('exit', child, weight_bit))
            else:
                if child not in ids:
                    ids[child] = len(states)
                    states.append(child)
                row.append(('inside', ids[child], weight_bit))
        rows.append(row)
    return states, rows


def potential_value(w):
    core = dict(zip(G.finite_states(), w['core_values']))
    profile = w['profile_values']

    def value(state):
        d, z = state
        if state == (0, 0):
            return Q(0)
        a = 3**d
        if abs(z) >= 81*a:
            return Q(a, a+abs(z))
        v = core[state] if d < 5 else profile[(-800*z)//a+64800]
        return Q(v, SCALE)
    return value


def packed_rows(rows, value, upper):
    weights = UPPER_WEIGHTS if upper else LOWER_WEIGHTS
    packed = []
    for row in rows:
        pair = []
        for kind, child, bit in row:
            if kind == 'inside':
                pair.append((weights[bit], child, (0, 0)))
            else:
                boundary = [0, 0]
                if kind == 'hit':
                    boundary[child] = SCALE
                elif kind == 'exit' and upper:
                    # h <= B/(1/2); each terminal column is bounded by h.
                    boundary = [G.ceil_scaled(2*value(child))]*2
                pair.append((weights[bit], len(rows), tuple(boundary)))
        packed.append(pair)
    return packed


def construct_returns(potential, upper):
    import numpy as np
    states, rows = graph(UPPER_BOX if upper else LOWER_BOX)
    packed = packed_rows(rows, potential_value(potential), upper)
    edges = []
    for bit in (0, 1):
        a, i, b = zip(*(row[bit] for row in packed))
        edges.append((np.array(a, dtype=np.int64)[:, None],
                      np.array(i, dtype=np.int64), np.array(b, dtype=np.int64)))
    values = np.zeros((len(states), 2), dtype=np.int64)
    offset = DEN-1 if upper else 0
    for sweep in range(1, 16001):
        largest = max(int(values.max()), *(int(b.max()) for _, _, b in edges))
        assert max(sum(UPPER_WEIGHTS), sum(LOWER_WEIGHTS))*largest+DEN < 2**63
        extended = np.vstack([values, np.zeros((1, 2), dtype=np.int64)])
        numerator = sum(a*(extended[i]+b) for a, i, b in edges)
        following = (numerator+offset)//DEN
        if sweep <= 3:
            scalar = values.tolist()+[[0, 0]]
            expected = [[(sum(a*(scalar[i][j]+b[j]) for a, i, b in row)+offset)//DEN
                         for j in range(2)] for row in packed]
            assert np.array_equal(following, expected)
        assert np.all(following >= values)
        equal = np.array_equal(following, values)
        values = following
        if equal:
            return dict(values=values.T.tolist(), sweeps=sweep)
        if sweep % 1000 == 0:
            print(f'{"upper" if upper else "lower"} return sweep {sweep}', flush=True)
    raise RuntimeError('Return construction did not reach an integer fixed point')


def verify_returns(w, potential, upper):
    states, rows = graph(UPPER_BOX if upper else LOWER_BOX)
    packed = packed_rows(rows, potential_value(potential), upper)
    columns = w['values']
    assert len(columns) == 2 and all(len(c) == len(states) for c in columns)
    assert all(type(v) is int and v >= 0 for c in columns for v in c)
    extended = [c+[0] for c in columns]
    margins = []
    for i, row in enumerate(packed):
        for j, column in enumerate(extended):
            rhs = sum(a*(column[child]+boundary[j]) for a, child, boundary in row)
            margin = DEN*column[i]-rhs if upper else rhs-DEN*column[i]
            assert margin >= 0
            margins.append(margin)
    matrix = [[columns[j][i] for j in range(2)] for i in range(2)]
    gaps = [(SCALE*PERRON_VECTOR[i]-sum(matrix[i][j]*PERRON_VECTOR[j] for j in range(2)))
            *(1 if upper else -1) for i in range(2)]
    assert min(gaps) > 0
    ratios = [Q(sum(matrix[i][j]*PERRON_VECTOR[j] for j in range(2)),
                SCALE*PERRON_VECTOR[i]) for i in range(2)]
    bound = max(ratios) if upper else min(ratios)
    return dict(states=len(states), transitions=2*len(states),
                exit_edges=sum(kind == 'exit' for row in rows for kind, _, _ in row),
                minimum_margin=min(margins), matrix_numerators=matrix,
                matrix_denominator=SCALE, perron_gap_numerators=gaps,
                spectral_bound=[bound.numerator, bound.denominator])


def audit(potential):
    value = potential_value(potential)
    count = maps = 0
    for d in list(range(31))+[100]:
        a = 3**d
        points = set(range(-81*a-3, 81*a+4)) if d < 5 else set()
        for k in range(-72000, 72001, 317):
            z = (k*a)//800
            points.update((z-1, z, z+1))
        for z in (-100*a, -81*a, -121*a//3, 0, 121*a//3, 81*a, 100*a):
            points.update((z-1, z, z+1))
        for z in points:
            s = d, z
            if s in NUCLEUS:
                assert value(s) >= Q(1, 2)
                continue
            rhs = Q(0)
            for bit in (0, 1):
                child, _ = G.rational_step((d, Q(z)), bit)
                b = bit
                if child[0] < 0:
                    child, b = G.swap(child), 0
                assert child[1].denominator == 1
                rhs += Q(G.COEFFICIENTS[b], 1000000)*value((child[0], int(child[1])))
            assert value(s) >= rhs, (s, value(s)-rhs)
            count += 1
    for box in (UPPER_BOX, LOWER_BOX):
        states, _ = graph(box)
        for s in states:
            for bit in (0, 1):
                child, _ = G.rational_step((s[0], Q(s[1])), bit)
                b = bit
                if child[0] < 0:
                    child, b = G.swap(child), 0
                assert child[1].denominator == 1
                assert ((child[0], int(child[1])), b) == folded_step(s, bit)
                maps += 1
    return dict(lattice_states=count+2, graph_transitions=maps, largest_sampled_exponent=100)


def verify(w):
    assert w['parameters'] == parameters()
    check_weights()
    result = dict(potential=verify_potential(w['potential']),
                  upper=verify_returns(w['upper'], w['potential'], True),
                  lower=verify_returns(w['lower'], w['potential'], False))
    upper_radius = Q(*result['upper']['spectral_bound'])
    derivative_bound = (1-upper_radius)/(RIGHT-LEFT)
    assert derivative_bound > Q(9, 100)
    assert 20*20000000*999**19999 < 1000**19999
    result['consequences'] = dict(return_tail_constant=20, return_tail_ratio=[999, 1000],
                                  tail_time=20000, tail_upper=[1, 20000000],
                                  derivative_lower=[9, 100])
    arrays = [w['potential']['profile_values'], w['potential']['core_values'],
              w['upper']['values'], w['lower']['values']]
    result['witness_sha256'] = hashlib.sha256(
        json.dumps(arrays, separators=(',', ':')).encode()).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--certificate', type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.rebuild:
        check_weights()
        potential = construct_potential()
        witness = dict(parameters=parameters(), potential=potential,
                       upper=construct_returns(potential, True),
                       lower=construct_returns(potential, False))
    else:
        witness = json.loads(args.certificate.read_text())
    result = verify(witness)
    if args.rebuild:
        witness['source'] = Path(__file__).name
        witness['scope'] = ('Finite hitting-potential inequalities and bounds on the return '
                            'matrix for 2.6933 < q_* < 2.6936. Section 3.2 of Joint extremes '
                            'proves the extension to all states and the crossing bounds.')
        witness['verification'] = result
        args.certificate.write_text(json.dumps(witness, indent=2)+'\n')
    else:
        assert witness['verification'] == result
    print('PASS threshold bracket: '+json.dumps(result, sort_keys=True), flush=True)
    if args.audit:
        print('PASS independent audit: '+json.dumps(audit(witness['potential']), sort_keys=True))


if __name__ == '__main__':
    main()
