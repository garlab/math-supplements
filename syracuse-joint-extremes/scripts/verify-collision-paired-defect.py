#!/usr/bin/env python3
"""Check paired defects, local branch sources and scalar moment inputs.

Exact full-alphabet residue laws check stopped product expansions,
positive tail defects, layer cake and rectangular event inclusions.
Sections 6–8 of Joint extremes supply the analytic estimates. The
scalar and triple examples are additional finite comparisons.
--rebuild writes the verification record. The default check is read-only.
"""

import argparse
from array import array
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations
import hashlib
import importlib.util
import json
from math import ceil, isqrt, lcm
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parent/'paper/syracuse-joint-extremes/certificates/collision-paired-defect.json'
HEIGHT, DEPTH = 14, 5


def module(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


K = module('verify-collision-critical-cover.py', 'paired_cover_input')
S = module('verify-collision-stopped-endpoint.py', 'paired_full_laws')
E, C = K.E, K.C
BINARY_ROOT, INVERSE_ROOT = (1, Q(-2)), (0, Q(2))


def pair(value):
    return [value.numerator, value.denominator]


def checked_pair(c0, ebits, fbits):
    u, v = E.word_from_bits(ebits), E.word_from_bits(fbits)
    assert len(u) == len(v) and sum(u) == sum(v) == len(ebits)
    states, amps = K.inverse_trace(c0, u, v)
    assert states[-1] == INVERSE_ROOT
    assert all(at != INVERSE_ROOT for at in states[1:-1])
    h, au = C.word_data(u)
    hh, av = C.word_data(v)
    assert h == hh and 3*au+c0*2**h-av == 2*3**len(u)
    assert amps[-1][0] == amps[-1][1] == Q(3**len(u), 2**h)
    return u, v


def first_hit_families():
    # The first bit uses the designated loop; all subsequent uses are deleted.
    # Ending at G_c0 gives a first inverse hit from 3z+c0 to the root.
    families = {1: [], 2: []}
    active = [(BINARY_ROOT, (1,), (1,))]
    transitions = 1
    for h in range(1, HEIGHT+1):
        following = []
        for at, ebits, fbits in active:
            for c0 in families:
                if at == (1, Q(-c0)):
                    families[c0].append(checked_pair(c0, ebits, fbits))
            if h == HEIGHT:
                continue
            for e in (0, 1):
                if at == BINARY_ROOT and e == 1:
                    continue
                child, f = E.step(at, e)
                following.append((child, (*ebits, e), (*fbits, f)))
                transitions += 1
        active = following
    for row in families.values():
        assert len(row) == len(set(row))
        for i, (u, v) in enumerate(row):
            for uu, vv in row[i+1:]:
                a, b = sorted(((u, v), (uu, vv)), key=lambda words: len(words[0]))
                n = len(a[0])
                assert not (a[0] == b[0][:n] and a[1] == b[1][:n])
    return families, dict(max_binary_height=HEIGHT, binary_transitions=transitions,
                          first_hits={str(c): len(row) for c, row in families.items()})


def reuse_checks():
    records = []
    # First the partner marginal, then the base marginal, reuses (1).
    for word, side in (('1000111010000', 1),
                       ('1000111010111101110001000001', 0)):
        ebits = tuple(map(int, word))
        at, fbits = BINARY_ROOT, []
        for i, e in enumerate(ebits):
            assert i == 0 or not (at == BINARY_ROOT and e == 1)
            at, f = E.step(at, e)
            fbits.append(f)
        assert at == BINARY_ROOT
        u, v = checked_pair(2, ebits, tuple(fbits))
        assert (u, v)[side][0] == 1
        assert (u[0], v[0]) != (1, 1)
        records.append(dict(binary_word=word, base_gaps=list(u), partner_gaps=list(v),
                            reused_marginal=('base' if side == 0 else 'partner')))
    return records


def tail_defect_checks(families):
    cells = copies = thresholds = integrals = positive_residuals = 0
    restricted_sources = 0
    digest = hashlib.sha256()
    for n in range(1, DEPTH+1):
        density, modulus = S.density(n), 3**n
        for c0, family in families.items():
            product = [density[y]*density[(3*y+c0) % modulus] for y in range(modulus)]
            minimum = [min(density[y], density[(3*y+c0) % modulus])
                       for y in range(modulus)]
            retained = [Q(0)]*modulus
            # (image cell, copy product, copy minimum) -- no marginal summation.
            local = []
            # Independently push each tail law forward using its Haar Jacobian.
            child_atoms = defaultdict(Q)
            for u, v in family:
                length = len(u)
                if length > n:
                    continue
                h, numerator = C.word_data(u)
                scale, inverse = Q(3**length, 2**h), pow(2, -h, modulus)
                tail = S.density(n-length)
                weight = scale**2/3**length
                for z, left in enumerate(tail):
                    right = tail[(3*z+2) % len(tail)]
                    y = inverse*(numerator+3**length*z) % modulus
                    copy_product, copy_min = scale**2*left*right, scale*min(left, right)
                    assert minimum[y] >= copy_min
                    retained[y] += copy_product
                    local.append((y, copy_product, copy_min))
                    child_atoms[copy_min] += weight*left*right/len(tail)
                copies += 1
            residual = [a-b for a, b in zip(product, retained)]
            assert min(residual) >= 0
            outside = [d >= 1 and max(density[y], density[(3*y+c0) % modulus])**10 > d**11
                       for y, d in enumerate(minimum)]
            for threshold in map(Q, (1, 2, 3)):
                outside_tail = sum(p for y, p in enumerate(product)
                                   if outside[y] and minimum[y] > threshold)
                outside_source = sum(z for y, z in enumerate(residual)
                                     if outside[y] and minimum[y] > threshold)
                outside_source += sum(p for y, p, d in local
                                      if outside[y] and d <= threshold < minimum[y])
                assert 0 <= outside_source <= outside_tail
                restricted_sources += 1
            positive_residuals += sum(value > 0 for value in residual)
            cells += modulus
            parent_atoms, source_events = defaultdict(Q), defaultdict(Q)
            for p, d, z in zip(product, minimum, residual):
                parent_atoms[d] += p/modulus
                if z and d:
                    source_events[Q(0)] += z/modulus
                    source_events[d] -= z/modulus
            for y, p, d in local:
                if p and d < minimum[y]:
                    source_events[d] += p/modulus
                    source_events[minimum[y]] -= p/modulus
            boundaries = sorted({Q(0), *parent_atoms, *child_atoms, *source_events})
            a, b, direct = sum(parent_atoms.values()), sum(child_atoms.values()), Q(0)
            layer = {power: Q(0) for power in (1, 2)}
            for i, threshold in enumerate(boundaries):
                a -= parent_atoms[threshold]
                b -= child_atoms[threshold]
                direct += source_events[threshold]
                assert direct == a-b >= 0
                thresholds += 1
                digest.update(f'{n},{c0},{threshold},{direct}\n'.encode())
                if i+1 < len(boundaries):
                    following = boundaries[i+1]
                    for power in layer:
                        layer[power] += direct*(following**power-threshold**power)
            assert a == b == direct == 0
            for power in layer:
                positive = sum(z*d**power for z, d in zip(residual, minimum))/modulus
                positive += sum(p*(minimum[y]**power-d**power)
                                for y, p, d in local)/modulus
                difference = sum(p*d**power for p, d in zip(product, minimum))/modulus
                difference -= sum(mass*value**power for value, mass in child_atoms.items())
                assert positive == difference == layer[power] >= 0
                integrals += 1
    return dict(max_gap_depth=DEPTH, full_alphabet_cells=cells,
                retained_first_hit_copies=copies, strict_residual_cells=positive_residuals,
                exact_tail_defects=thresholds, exact_layer_cake_identities=integrals,
                localized_source_inequalities=restricted_sources,
                tested_layer_cake_powers=[1, 2], defect_sha256=digest.hexdigest())


def exponent_checks():
    beta, joint, marginal = Q(1, 5), Q(5, 2), Q(25, 13)
    assert (1+beta)/joint+1/marginal == 1
    assert marginal < 2
    alo, ahi = Q(26933, 10000)-2, Q(26936, 10000)-2
    assert 0 < alo-beta < ahi-beta < 1
    # A rational test of the abstract cover/stopped-moment obstruction at q=8/3.
    # At t=2^j, the event has size 2^(-q*j) and density j*2^j.
    # Raising the critical tail score to the third power eliminates radicals.
    countermodel = []
    for j in (3, 6, 12, 24, 48):
        mass, x = Q(1, 2**(8*j//3)), j*Q(2**j, 2)
        assert mass**3*x**8 == Q(j, 2)**8
        assert 2**j <= x < j*2**j
        countermodel.append(dict(level=j, cubed_critical_tail_score=pair(mass**3*x**8)))
    return dict(subcritical_bias_power=pair(beta), joint_input=pair(joint),
                marginal_input=pair(marginal), reciprocal_power_interval=[pair(alo-beta), pair(ahi-beta)],
                countermodel_power=[8, 3], countermodel_scores=countermodel)


def rectangular_checks():
    thresholds = tuple(map(Q, (1, Q(5, 4), Q(3, 2), 2, 3)))
    barriers = tuple(map(Q, (1, Q(5, 4), Q(3, 2), 2)))
    inclusions = markov = support = conditioning = 0
    digest = hashlib.sha256()
    for n in range(1, DEPTH+1):
        law, modulus = S.density(n), 3**n
        for lower in range(n):
            small = S.density(lower)
            factor = 3**(n-lower)
            assert all(sum(law[y::len(small)])/factor == value
                       for y, value in enumerate(small))
            conditioning += 1
        stopped = {s: S.stopped(n, s) for s in barriers}
        covers = {s: {y for y, hit in enumerate(C.mark_words(C.crossing_words(n, s), n)) if hit}
                  for s in barriers}
        moments = {(s, m): sum(value**m for value in stopped[s])/modulus
                   for s in barriers for m in (3, 4)}
        failures = {(s, x): {y for y, value in enumerate(stopped[s]) if value > x}
                    for s in barriers for x in thresholds}
        for s in barriers:
            for y, value in enumerate(law):
                assert y in covers[s] or value == stopped[s][y]
                support += 1
        for c0 in (1, 2):
            images = tuple((3*y+c0) % modulus for y in range(modulus))
            for x in thresholds:
                for y in thresholds:
                    event = {z for z, value in enumerate(law)
                             if value > x and law[images[z]] > y}
                    for s in barriers:
                        for t in barriers:
                            joint_cover = covers[s] & {z for z, image in enumerate(images)
                                                       if image in covers[t]}
                            right_failure = {z for z, image in enumerate(images)
                                             if image in failures[t, y]}
                            assert event <= joint_cover | failures[s, x] | right_failure
                            assert len(right_failure) <= 3*len(failures[t, y])
                            inclusions += 1
                            for m in (3, 4):
                                bound = Q(len(joint_cover), modulus)
                                bound += moments[s, m]/x**m+3*moments[t, m]/y**m
                                assert Q(len(event), modulus) <= bound
                                markov += 1
                            digest.update(f'{n},{c0},{x},{y},{s},{t},{len(event)},{len(joint_cover)}\n'.encode())
    return dict(max_gap_depth=DEPTH, conditional_density_identities=conditioning,
                off_cover_cells=support, rectangular_event_inclusions=inclusions,
                markov_inequalities=markov, tested_moment_orders=[3, 4],
                rectangle_sha256=digest.hexdigest())


def rectangular_parameters():
    # A certified lower cover power, not a numerical approximation to q*/2.
    cover = Q(26933, 20000)
    example = (cover+Q(4, 3))/2
    powers = (Q(21, 20), Q(11, 10), Q(6, 5), Q(5, 4), Q(4, 3), Q(269, 200), example)
    rows, comparisons = [], 0
    for rho in powers:
        theta, ratio = rho/cover, rho/(2-rho)
        m = ceil(2+(2*ratio-2)/(1-theta))
        stopped_power = 2+(1-theta)*(m-2)
        assert 1 < rho < cover < 2 and 0 < theta < 1
        assert stopped_power >= rho*(ratio+1) == 2*ratio
        assert 2+(1-theta)*(m-3) < 2*ratio
        for j in range(25):
            for k in range(25):
                high, low = max(j, k), min(j, k)
                if high > ratio*low:
                    assert 2*high > rho*(high+low)
                else:
                    assert stopped_power*low >= rho*(high+low)
                comparisons += 1
        rows.append(dict(rectangle_power=pair(rho), barrier_power=pair(theta),
                         ratio_boundary=pair(ratio), stopped_order=m,
                         stopped_tail_power=pair(stopped_power)))
    assert rows[-1]['stopped_order'] == 419
    # The ordered dyadic sums converge for both new concrete moments, with room
    # for a higher moment to give uniform integrability at finite depth.
    s, beta, extra = Q(4, 3), Q(2, 3), Q(1, 1000)
    assert s+extra < example
    assert 1+extra < example and (2+beta)*(1+extra) < 2*example
    return dict(certified_cover_power=pair(cover), logarithmic_ratio_checks=comparisons,
                rows=rows, product_moment=pair(s), product_bias_moment=pair(beta),
                uniform_integrability_margin=pair(extra))


def return_derivative_checks(families):
    # Independently enumerate chronological primitive zero-starting returns.
    zero_returns, active = [], [(BINARY_ROOT, 0, 0)]
    transitions = 0
    for h in range(1, HEIGHT+1):
        following = []
        for at, ones, partner_ones in active:
            for e in ((0,) if h == 1 else (0, 1)):
                child, f = E.step(at, e)
                transitions += 1
                if child == BINARY_ROOT:
                    assert ones+e == partner_ones+f
                    zero_returns.append((h, ones+e))
                else:
                    following.append((child, ones+e, partner_ones+f))
        active = following
    coefficients = derivatives = 0
    for q in (2, 3):
        zero = [[Q(0)]*3 for _ in range(HEIGHT+1)]
        direct = [[Q(0)]*3 for _ in range(HEIGHT+1)]
        for row, words in ((zero, zero_returns),
                           (direct, [(sum(u), len(u)) for u, _ in families[2]])):
            for h, n in words:
                weight = Q(3**((q-1)*n), 2**(q*h))
                row[h][0] += weight
                row[h][1] += n*weight    # coefficient of log 3 in d/dq
                row[h][2] -= h*weight    # coefficient of log 2 in d/dq
        renewal = [[Q(0)]*3 for _ in range(HEIGHT+1)]
        b = Q(3**(q-1), 2**q)
        for h in range(1, HEIGHT+1):
            renewal[h] = [b, b, -b] if h == 1 else [Q(0)]*3
            for j in range(1, h):
                renewal[h][0] += zero[j][0]*renewal[h-j][0]
                for axis in (1, 2):
                    renewal[h][axis] += (zero[j][axis]*renewal[h-j][0]
                                         +zero[j][0]*renewal[h-j][axis])
            assert renewal[h] == direct[h]
            coefficients += 1
            derivatives += 2
    return dict(max_binary_height=HEIGHT, primitive_transitions=transitions,
                zero_starting_primitive_returns=len(zero_returns),
                geometric_return_coefficients=coefficients,
                symbolic_amplification_derivatives=derivatives, tested_powers=[2, 3])


def balanced_peak_checks():
    rho, ratio = Q(4, 3), Q(11, 10)
    weighted = (rho-1)*(ratio+1)
    haar = rho*(ratio+1)
    assert weighted == Q(7, 10) and haar == Q(14, 5)
    assert weighted-(Q(26936, 10000)-2) == Q(4, 625)
    cells = outside_cells = inclusions = nonempty = concavity = 0
    thresholds = tuple(map(Q, (1, Q(5, 4), Q(3, 2), 2, 3, 4)))
    for n in range(1, DEPTH+1):
        law, modulus = S.density(n), 3**n
        for c0 in (1, 2):
            pairs = [(value, law[(3*z+c0) % modulus]) for z, value in enumerate(law)]
            outside = {z for z, (x, y) in enumerate(pairs)
                       if min(x, y) >= 1 and max(x, y)**10 > min(x, y)**11}
            balanced = {z for z, (x, y) in enumerate(pairs)
                        if min(x, y) >= 1 and max(x, y)**10 <= min(x, y)**11}
            assert not outside & balanced
            assert outside | balanced == {z for z, pair_ in enumerate(pairs) if min(pair_) >= 1}
            cells += modulus
            outside_cells += len(outside)
            for t in thresholds:
                event = {z for z in outside if min(pairs[z]) > t}
                rectangles = {z for z, (x, y) in enumerate(pairs)
                              if (x > t and y**10 > t**11) or (y > t and x**10 > t**11)}
                assert event <= rectangles
                inclusions += 1
                nonempty += bool(event)
    # Sixth powers make both test exponents and the tangent estimate rational.
    for alpha in (Q(1, 2), Q(2, 3)):
        power = int(6*alpha)
        for u in range(1, 33):
            for v in range(u+1):
                d, child = Q(u**6), Q(v**6)
                if child < d/2:
                    continue
                gain = Q(u**power-v**power)
                assert 0 <= gain <= 2*Q(u)**(power-6)*(d-child)
                concavity += 1
    assert outside_cells and nonempty
    return dict(rectangle_power=pair(rho), density_ratio_power=pair(ratio),
                haar_tail_power=pair(haar), product_weighted_tail_power=pair(weighted),
                strict_critical_gain_lower_bound=[4, 625],
                full_alphabet_cells=cells, unequal_peak_cells=outside_cells,
                rectangle_inclusions=inclusions, nonempty_tail_events=nonempty,
                rational_concavity_comparisons=concavity,
                tested_concavity_powers=[[1, 2], [2, 3]])


def scalar_source_checks():
    eta, s, rho = Q(1, 4), Q(21, 20), Q(4, 3)
    a, b = (1+eta)*s, s
    assert a == Q(21, 16) < rho and a+b == Q(189, 80) < 2*rho
    cells = identities = jensen = equal_quadratic = 0
    digest = hashlib.sha256()

    def delta(p, u, v):
        return (u+v)**p-u**p-v**p

    for n in range(1, DEPTH+1):
        law, lower = S.density(n), S.density(n-1)
        modulus, lower_modulus = len(law), len(lower)
        left = [value/2 for value in (law[(2*y) % modulus] for y in range(modulus))]
        right = [Q(3, 2)*lower[((2*y-1)//3) % lower_modulus] if y % 3 == 2 else Q(0)
                 for y in range(modulus)]
        assert all(x+y == value for x, y, value in zip(left, right, law))
        cells += modulus
        for p in (2, 3, 4):
            pressure = Q(3**(p-1), 2**p-1)
            moment = sum(value**p for value in law)/modulus
            previous = sum(value**p for value in lower)/lower_modulus
            source = sum(delta(p, x, y) for x, y in zip(left, right))/modulus
            defect = moment-pressure*previous
            assert defect == source/(1-Q(1, 2**p)) >= 0
            mixed_source = Q(0)
            for z, small in enumerate(lower):
                descendants = [law[z+i*lower_modulus] for i in range(3)]
                partner = law[(3*z+1) % modulus]
                assert all(law[(3*(z+i*lower_modulus)+1) % modulus] == partner
                           for i in range(3))
                assert sum(descendants)/3 == small
                mixed = delta(p, partner/2, Q(3, 2)*small)
                full = sum(delta(p, partner/2, Q(3, 2)*value)
                           for value in descendants)/3
                assert mixed <= full
                if p == 2:
                    assert mixed == full
                    equal_quadratic += 1
                mixed_source += mixed/lower_modulus
                jensen += 1
            assert mixed_source == 3*source
            identities += 1
            digest.update(f'{n},{p},{defect},{source},{mixed_source}\n'.encode())
    return dict(max_gap_depth=DEPTH, binary_recursion_cells=cells,
                exact_scalar_source_identities=identities,
                conditional_jensen_inequalities=jensen,
                quadratic_jensen_equalities=equal_quadratic,
                tested_moment_orders=[2, 3, 4], derivative_majorant_power=pair(eta),
                uniform_integrability_power=pair(s), ordered_powers=[pair(a), pair(b)],
                rectangle_power=pair(rho), source_sha256=digest.hexdigest())


@lru_cache(None)
def quadratic_defect(n):
    """Fold every gap directly, independently of the binary defect identity."""
    law, lower = S.density(n), S.density(n-1)
    modulus, period = 3**n, 2*3**(n-1)
    result = []
    for y, value in enumerate(law):
        linear = square = Q(0)
        residue, coefficient = 2*y % modulus, Q(3, 2)
        for _ in range(period):
            if residue % 3 == 1:
                branch = coefficient*lower[(residue-1)//3]
                linear += branch
                square += branch**2
            residue = 2*residue % modulus
            coefficient /= 2
        assert linear/(1-Q(1, 2**period)) == value
        result.append(value**2-square/(1-Q(1, 4**period)))
    assert min(result) >= 0
    return tuple(result)


def quadratic_defect_checks():
    cells = moments = 0
    digest = hashlib.sha256()
    for n in range(1, DEPTH+1):
        law, lower, xi = S.density(n), S.density(n-1), quadratic_defect(n)
        modulus = len(law)
        gamma = [Q(3, 2)*law[(2*y) % modulus]*lower[((2*y-1)//3) % len(lower)]
                 if y % 3 == 2 else Q(0) for y in range(modulus)]
        for y, value in enumerate(xi):
            assert value == gamma[y]+xi[(2*y) % modulus]/4
            assert value >= gamma[y]
            digest.update(f'{n},{y},{value}\n'.encode())
        assert sum(xi)/modulus == (sum(value**2 for value in law)/modulus
                                  -sum(value**2 for value in lower)/len(lower))
        cells += modulus
        product = [value*law[(3*y+1) % modulus] for y, value in enumerate(law)]
        for power in (2, 3):
            xi_moment = sum(value**power for value in xi)/modulus
            gamma_moment = sum(value**power for value in gamma)/modulus
            product_moment = sum(value**power for value in product)/modulus
            assert gamma_moment <= xi_moment <= Q(4, 3)**power*gamma_moment
            assert xi_moment <= Q(2**power, 3)*product_moment
            moments += 1
    return dict(max_gap_depth=DEPTH, full_alphabet_cells=cells,
                binary_folding_identities=cells, scalar_moment_inequalities=moments,
                tested_moment_orders=[2, 3], defect_sha256=digest.hexdigest())


def local_loss_checks():
    comparisons = one_sided = strict = 0

    def partitions(n, degree):
        total = n**degree
        result = [[(total, 1)], [(1, total)]]
        if n > 1:
            head = (n-1)**degree
            result.append([(head, 1), (1, total-head)])
        return result

    # Perfect squares/cubes make the actual fractional minimum powers exact.
    for alpha, degree, numerator in ((Q(1, 2), 2, 1), (Q(2, 3), 3, 2)):
        powers = {n**degree: n**numerator for n in range(1, 7)}
        for left in range(1, 7):
            for right in range(1, 7):
                for base in partitions(left, degree):
                    for partner in partitions(right, degree):
                        x, y = Q(left**degree), Q(right**degree)
                        parent = x*y*powers[min(x, y)]
                        children = sum(m*n*a*b*powers[min(a, b)]
                                       for a, m in base for b, n in partner)
                        source = parent-children
                        if x > y:
                            x, y, base_small, partner_large = y, x, partner, base
                        else:
                            base_small, partner_large = base, partner
                        quadratic = x**2-sum(m*a*a for a, m in base_small)
                        impurity = quadratic/x**2
                        clipped = sum(n*b/y*max(Q(0), 1-b/x) for b, n in partner_large)
                        payoff = parent*(impurity+clipped)
                        assert alpha*payoff/2 <= source <= payoff
                        assert source >= alpha*y*powers[x]*quadratic/x
                        if y >= 2*x:
                            assert source >= 2*alpha*powers[x]*quadratic
                            one_sided += 1
                        comparisons += 1
                        strict += source > 0
    return dict(fractional_loss_comparisons=comparisons, positive_sources=strict,
                large_partner_lower_bounds=one_sided, tested_powers=[[1, 2], [2, 3]])


def local_source_exponents():
    alpha_upper = Q(26936, 10000)-2
    s, theta = Q(4, 3), Q(1, 3)
    left, right = s*(1+theta*alpha_upper), s*(1+(1-theta)*alpha_upper)
    assert 0 < alpha_upper < Q(3, 4)
    assert 1 < left < right < 2
    assert (2*theta-1)/2 == -Q(1, 6)
    # sqrt(3) < 7/4 and sqrt(2) > 7/5 give a rational pressure bound.
    numerator_upper, root_lower = Q(7, 4), Q(7, 5)
    assert 3 < numerator_upper**2 and root_lower**2 < 2
    pressure_upper = numerator_upper/(2*root_lower-1)
    assert pressure_upper == Q(35, 36) < 1
    return dict(critical_bias_upper=pair(alpha_upper), translation_moment=pair(s),
                scalar_moment_upper_orders=[pair(left), pair(right)],
                exponent_decay_per_bias=[1, 6], branch_maximum_moment=[3, 2],
                branch_maximum_pressure_upper=pair(pressure_upper))


def local_prefix_checks():
    # A finite gap cutoff is used only for this algebra regression. Every
    # omitted child stays in the nonnegative local remainder. Terminal
    # branches are retained explicitly rather than set to zero.
    cap, last = 3, 3
    covariance = telescopes = returned = internal = 0
    digest = hashlib.sha256()

    def phi(x, y):
        return x*y*min(x, y)**2  # alpha=2 makes every gauge power rational.

    def word_value(word, y, n):
        length = len(word)
        h, numerator = C.word_data(word)
        preimage = 2**h*y-numerator
        if preimage % 3**length:
            return Q(0)
        law = S.density(n-length)
        return Q(3**length, 2**h)*law[(preimage//3**length) % len(law)]

    for n in range(1, last+1):
        modulus = 3**n
        for c0 in (1, 2):
            sources, hits, terminal = [Q(0)]*modulus, [Q(0)]*modulus, [Q(0)]*modulus
            pending = [((0, Q(c0)), (), ())]
            while pending:
                state, u, v = pending.pop()
                length = len(u)
                values = [phi(word_value(u, y, n), word_value(v, 3*y+c0, n))
                          for y in range(modulus)]
                hu, _ = C.word_data(u)
                hv, _ = C.word_data(v)
                cu, cv = Q(3**length, 2**hu), Q(3**length, 2**hv)
                k, c = state
                tail = S.density(n-length)
                gauge = Q(2)**k
                normalized = [left*tail[C.mod(3*gauge*z+c, len(tail))]
                              *min(gauge*left**2,
                                   tail[C.mod(3*gauge*z+c, len(tail))]**2/gauge)
                              for z, left in enumerate(tail)]
                assert sum(values)/modulus == ((cu*cv)**2/3**length
                                                *sum(normalized)/len(tail))
                covariance += 1
                if length and state == INVERSE_ROOT:
                    hits = [x+y for x, y in zip(hits, values)]
                    returned += 1
                    continue
                if length == n:
                    terminal = [x+y for x, y in zip(terminal, values)]
                    continue
                children = [Q(0)]*modulus
                for a in range(1, cap+1):
                    for b in range(1, cap+1):
                        child = C.descendant(state, a, b)
                        if child is None:
                            continue
                        uu, vv = (*u, a), (*v, b)
                        row = [phi(word_value(uu, y, n), word_value(vv, 3*y+c0, n))
                               for y in range(modulus)]
                        children = [x+y for x, y in zip(children, row)]
                        pending.append((child, uu, vv))
                local = [x-y for x, y in zip(values, children)]
                assert min(local) >= 0
                sources = [x+y for x, y in zip(sources, local)]
                internal += 1
            law = S.density(n)
            for y, value in enumerate(law):
                parent = phi(value, law[(3*y+c0) % modulus])
                assert parent-hits[y] == sources[y]+terminal[y]
                digest.update(f'{n},{c0},{y},{parent},{hits[y]},{sources[y]},{terminal[y]}\n'.encode())
                telescopes += 1
    return dict(max_gap_depth=last, retained_gap_cap=cap, tested_bias_power=2,
                normalized_prefix_identities=covariance, expanded_prefixes=internal,
                first_hit_prefixes=returned, pointwise_telescopes=telescopes,
                omitted_gaps_in_source=True, terminal_remainder_retained=True,
                telescope_sha256=digest.hexdigest())


def local_near_copy_checks():
    states = congruences = inequalities = 0
    for b in range(1, 5):
        branch_scale = Q(3, 2**b)
        for j in range(1, 7):
            m = 3**j
            correction = (4**m-1)//3
            state = C.descendant((0, Q(1)), 2*m+b, 2*m)
            assert state == (-b, Q(1, 2**b)+correction)
            assert C.mod(state[1], 3) != 0 and state != INVERSE_ROOT
            residual, valuation = correction, 0
            while residual % 3 == 0:
                residual //= 3
                valuation += 1
            assert valuation == j
            states += 1
            for n in range(1, min(j, DEPTH)+1):
                law, lower = S.density(n), S.density(n-1)
                for y in range(3**n):
                    branch = C.mod(Q(1+3*y, 2**b), 3**n)
                    image = C.mod(3*Q(2)**state[0]*y+state[1], 3**n)
                    assert image == branch
                    assert law[image] >= branch_scale*lower[y % len(lower)]
                    congruences += 1
                    inequalities += 1
    return dict(reachable_states=states, max_ternary_precision=6,
                branch_indices=[1, 2, 3, 4], finite_residue_congruences=congruences,
                mixed_depth_branch_lower_bounds=inequalities)


def residual_barrier_checks():
    """Check subfamilies only; omitted no-hit pairs are not bounded here."""
    depth, cap = 5, 5
    barriers = ((Q(1), Q(1)), (Q(1), Q(3, 2)), (Q(5, 4), Q(1)),
                (Q(3, 2), Q(9, 4)), (Q(9, 8), Q(5, 4)), (Q(2), Q(1)))
    paths = cells = classifications = crossings = boundaries = geometry = 0
    both_crossing_pairs = returned = 0
    digest = hashlib.sha256()

    @lru_cache(None)
    def cover(n, threshold):
        return C.mark_words(C.crossing_words(n, threshold), n)

    for c0 in (1, 2):
        active = [((), (), (0, Q(c0)), ((Q(1), Q(1)),))]
        for n in range(1, depth+1):
            following = []
            for u, v, state, amps in active:
                for a in range(1, cap+1):
                    for b in range(1, cap+1):
                        child = C.descendant(state, a, b)
                        if child is None:
                            continue
                        if child == INVERSE_ROOT:
                            returned += 1
                            continue
                        following.append(((*u, a), (*v, b), child,
                                          (*amps, (amps[-1][0]*Q(3, 2**a),
                                                   amps[-1][1]*Q(3, 2**b)))))
            active = following
            modulus, law = 3**n, S.density(n)
            product = [law[y]*law[(3*y+c0) % modulus] for y in range(modulus)]
            residual = [Q(0)]*modulus
            records = []
            for u, v, state, amps in active:
                hu, au = C.word_data(u)
                hv, av = C.word_data(v)
                y = C.mod(Q(au, 2**hu), modulus)
                assert (3*y+c0) % modulus == C.mod(Q(av, 2**hv), modulus)
                mass = amps[-1][0]*amps[-1][1]
                residual[y] += mass
                records.append((u, v, amps, y, mass))
            assert all(value <= bound for value, bound in zip(residual, product))
            paths += len(records)
            cells += modulus

            for s, t in barriers:
                high, left, right = ([Q(0)]*modulus for _ in range(3))
                prefixes = {}
                for u, v, amps, y, mass in records:
                    cross_u = any(aa > s for aa, bb in amps)
                    cross_v = any(bb > t for aa, bb in amps)
                    if cross_u and cross_v:
                        high[y] += mass
                        both_crossing_pairs += 1
                        cut = next(j for j, (aa, bb) in enumerate(amps)
                                   if aa > s or bb > t)
                        assert cut > 0
                        uu, vv = u[:cut], v[:cut]
                        trace, prefix_amps = K.inverse_trace(c0, uu, vv)
                        assert all(state != INVERSE_ROOT for state in trace[1:])
                        assert all(aa <= s and bb <= t for aa, bb in prefix_amps[:-1])
                        prefixes[uu, vv] = (trace[-1], prefix_amps[-1])
                    elif not cross_u:
                        left[y] += mass
                    else:
                        right[y] += mass
                    classifications += 1

                union = bytearray(modulus)
                union_bound = Q(0)
                weight_sums = {1: Q(0), 2: Q(0)}
                for (u, v), (state, (aa, bb)) in prefixes.items():
                    cut, remaining = len(u), n-len(u)
                    sp, tp = s/aa, t/bb
                    assert min(sp, tp) < 1
                    lm, rm = cover(remaining, sp), cover(remaining, tp)
                    small_modulus = 3**remaining
                    endpoint = [z for z in range(small_modulus)
                                if lm[z] and rm[C.mod(3*Q(2)**state[0]*z+state[1],
                                                       small_modulus)]]
                    jacobian_mass = Q(len(endpoint), modulus)
                    union_bound += jacobian_mass
                    hu, au = C.word_data(u)
                    hv, av = C.word_data(v)
                    for z in endpoint:
                        y = C.mod(Q(au+3**cut*z, 2**hu), modulus)
                        child_image = 3*Q(2)**state[0]*z+state[1]
                        partner = Q(av+3**cut*child_image, 2**hv)
                        assert C.mod(partner, modulus) == (3*y+c0) % modulus
                        union[y] = 1
                        geometry += 1
                    for p in weight_sums:
                        weight = (aa*bb)**p/3**cut
                        assert Q(len(endpoint), small_modulus) <= 3*(sp*tp)**(-p)
                        assert jacobian_mass <= 3*(s*t)**(-p)*weight
                        weight_sums[p] += weight
                        boundaries += 1
                    crossings += 1
                assert Q(sum(union), modulus) <= union_bound
                for p, weight_sum in weight_sums.items():
                    assert Q(sum(union), modulus) <= 3*(s*t)**(-p)*weight_sum
                stopped_s, stopped_t = S.stopped(n, s), S.stopped(n, t)
                for y in range(modulus):
                    ry = (3*y+c0) % modulus
                    assert residual[y] == high[y]+left[y]+right[y]
                    assert high[y] <= product[y]*union[y]
                    assert left[y] <= law[ry]*stopped_s[y]
                    assert right[y] <= law[y]*stopped_t[ry]
                    assert residual[y] <= (product[y]*union[y]+law[ry]*stopped_s[y]
                                           +law[y]*stopped_t[ry])
                    digest.update(f'{c0}:{n}:{s}:{t}:{y}:{residual[y]}:{union[y]};'.encode())
    assert both_crossing_pairs > 0 and returned > 0
    return dict(gap_depth=depth, gap_cap=cap, no_hit_pairs=paths,
                omitted_first_hit_prefixes=returned, residue_cells=cells,
                barrier_pairs=len(barriers), pair_classifications=classifications,
                both_crossing_pairs=both_crossing_pairs, distinct_crossing_prefix_tests=crossings,
                endpoint_boundary_tests=boundaries, pullback_geometry_tests=geometry,
                integer_boundary_powers=[1, 2], sha256=digest.hexdigest())


def residual_exponent_checks():
    # Interval comparisons hold for every admissible q_* < q_h in the bracket.
    lo, hi = Q(26933, 10000), Q(3367, 1250)
    delta_max = (hi-lo)/(2*lo)
    cover_coefficient = (hi-2)/32+Q(1, 4)-lo
    stopped_coefficient = (hi-2)/32-Q(1, 4)
    assert 0 < delta_max < Q(1, 10000)
    assert 0 < hi-2 < 1
    assert cover_coefficient < 0 and stopped_coefficient < 0
    samples, max_holder = 0, 0
    # Rational examples check the identities, not a numerical killed exponent.
    for i in range(1, 5):
        q = lo+(hi-lo)*Q(i, 5)
        for j in range(1, 5):
            qh = q+(hi-q)*Q(j, 5)
            alpha = q-2
            theta, delta = (1+q/qh)/2, (qh-q)/(2*qh)
            eta, ql, epsilon = delta/4, q-delta/4, alpha*delta/32
            rho = 1+alpha*(1+eta/4)/(2+eta)
            m = max(3, ceil(4*(ql-2*theta)/delta)+1)
            assert theta == 1-delta and theta*qh-q == qh*delta
            assert 1 < rho < q/2 and q/2-rho == alpha*eta/(4*(2+eta))
            assert (rho-1)*(2+eta) == alpha+2*epsilon
            assert q+epsilon+eta-theta*qh == delta*(alpha/32+Q(1, 4)-qh)
            assert q+epsilon+eta-theta*qh < delta*cover_coefficient < 0
            stopped = alpha+epsilon+1+eta+theta*(1-Q(2, m))-ql*(1-Q(1, m))
            assert stopped == q-ql+epsilon+eta+theta-1+(ql-2*theta)/m
            assert stopped < epsilon-delta/4 < delta*stopped_coefficient < 0
            max_holder = max(max_holder, m)
            samples += 1
    return dict(delta_upper=pair(delta_max),
                cover_exponent_coefficient_upper=pair(cover_coefficient),
                stopped_exponent_coefficient_upper=pair(stopped_coefficient),
                rational_parameter_examples=samples, maximum_example_holder_exponent=max_holder,
                numerical_supercritical_killed_exponent_certified=False)


def marked_first_hit_checks(families):
    # A state/count dynamic program is compared with the explicit word tree.
    expected = {c: defaultdict(int) for c in families}
    for c0, row in families.items():
        for u, v in row:
            expected[c0][sum(u), len(u)] += 1
    actual = {c: defaultdict(int) for c in families}
    active = {(BINARY_ROOT, 1): 1}  # The compulsory initial common one.
    transitions = 0
    for h in range(1, HEIGHT+1):
        following = defaultdict(int)
        for (state, ones), count in active.items():
            for c0 in actual:
                if state == (1, Q(-c0)):
                    actual[c0][h, ones] += count
            if h == HEIGHT:
                continue
            for bit in (0, 1):
                if state == BINARY_ROOT and bit == 1:
                    continue
                child, partner = E.step(state, bit)
                following[child, ones+bit] += count
                transitions += 1
        active = following
    assert actual == expected
    marked = 0
    for c0, row in families.items():
        for q in (2, 3):
            for z in (Q(1), Q(3, 2)):
                direct = sum(Q(1, 3**len(u))*Q(3**len(u), 2**sum(u))**q*z**sum(u)
                             for u, v in row)
                counted = sum(count*Q(3**((q-1)*n), 2**(q*h))*z**h
                              for (h, n), count in actual[c0].items())
                assert direct == counted
                marked += 1
    assert 3**2 < Q(25, 12)**3 and 2**5 > Q(19, 6)**3
    assert (1+Q(25, 12))/Q(19, 6) == Q(37, 38)
    assert Q(75, 74)*Q(37, 38) == Q(75, 76)
    assert 1/(1-Q(75, 76)) == 76
    return dict(max_binary_height=HEIGHT, dynamic_program_transitions=transitions,
                marked_coefficient_comparisons=marked, tested_powers=[2, 3],
                tested_length_marks=[[1, 1], [3, 2]], low_power=[5, 3],
                bit_weight_sum_upper=[37, 38], low_power_length_mark=[75, 74],
                marked_word_mass_upper=76,
                numerical_critical_length_mark_certified=False)


def return_window_checks(families):
    cells = high = low = long = inside = comparisons = 0
    # These rational examples test the return-window inequalities at fixed parameters.
    theta, mark = Q(3, 4), Q(3, 2)
    for n in range(1, DEPTH+1):
        law, modulus = S.density(n), 3**n
        for c0, row in families.items():
            for u, v in row:
                depth = len(u)
                if depth > n:
                    continue
                h, au = C.word_data(u)
                scale = Q(3**depth, 2**h)
                child = S.density(n-depth)
                for z in range(len(child)):
                    y = C.mod(Q(au+3**depth*z, 2**h), modulus)
                    d = min(law[y], law[(3*y+c0) % modulus])
                    copy_d = scale*min(child[z], child[(3*z+2) % len(child)])
                    assert d >= copy_d
                    if d < 1:
                        continue
                    cells += 1
                    for beta in (Q(1, 2), Q(2, 3)):
                        upper_q = 2+beta/theta
                        flags = (scale**theta.denominator >= d**theta.numerator,
                                 scale*d**3 <= 1,
                                 d**beta.numerator <= mark**(h*beta.denominator))
                        if flags[0]:
                            power = lcm(beta.denominator, upper_q.denominator)
                            assert scale**(2*power)*d**int(beta*power) <= scale**int(upper_q*power)
                            high += 1
                        if flags[1]:
                            # Cube after raising to beta's denominator.
                            assert scale**(6*beta.denominator)*d**(3*beta.numerator) <= scale**(5*beta.denominator)
                            low += 1
                        if flags[2]:
                            assert scale**(2*beta.denominator)*d**beta.numerator <= scale**(2*beta.denominator)*mark**(h*beta.denominator)
                            long += 1
                        inside += not any(flags)
                        comparisons += 1
    assert min(high, low, long, inside) > 0
    parameters = 0
    qlo, qhi = Q(26933, 10000), Q(3367, 1250)
    for j in range(1, 5):
        critical = qlo+(qhi-qlo)*Q(j, 5)
        qh = (critical+qhi)/2
        alpha = critical-2
        beta = (alpha+qh-2)/2
        theta = beta/(qh-2)
        assert 0 < alpha < beta < Q(7, 10) < 1
        assert 0 < theta < 1 and 2+beta/theta == qh
        assert beta-alpha == (qh-critical)/2
        assert 2-beta/3 > Q(5, 3)
        parameters += 1
    return dict(max_gap_depth=DEPTH, copy_cells_above_one=cells,
                window_classifications=comparisons, large_amplification_tests=high,
                small_amplification_tests=low, long_return_tests=long,
                retained_window_cases=inside, tested_weight_powers=[[1, 2], [2, 3]],
                rational_parameter_examples=parameters)


def copy_loss_and_split_checks(families):
    losses = 0
    for alpha, degree, numerator in ((Q(1, 2), 2, 1), (Q(2, 3), 3, 2)):
        for x in range(1, 7):
            for y in range(1, 7):
                a, b = Q(x**degree), Q(y**degree)
                d, dpower = min(a, b), min(x, y)**numerator
                for i in range(x+1):
                    for j in range(y+1):
                        aa, bb = Q(i**degree), Q(j**degree)
                        loss = aa*bb*(dpower-min(i, j)**numerator)
                        deficit = d-min(aa, bb)
                        assert deficit == max(max(Q(0), d-aa), max(Q(0), d-bb))
                        linear = aa*bb*dpower/d*deficit
                        assert alpha*linear <= loss <= linear
                        oriented = ((a-aa)+max(Q(0), a-bb) if a <= b
                                    else (b-bb)+max(Q(0), b-aa))
                        majorant = aa*bb*dpower/d*oriented
                        assert alpha*majorant/2 <= loss <= majorant
                        losses += 1
    words = defaultdict(list)
    decoded = split_tests = 0
    digest = hashlib.sha256()
    for h in range(1, HEIGHT+1):
        for n in range(1, h+1):
            residues = set()
            for cuts in combinations(range(1, h), n-1):
                points = (0, *cuts, h)
                word = tuple(b-a for a, b in zip(points, points[1:]))
                hh, au = C.word_data(word)
                residue = au % 2**h
                assert hh == h and residue not in residues
                residues.add(residue)
                remaining_h, recovered = h, []
                for length in range(n, 1, -1):
                    difference = (residue-3**(length-1)) % 2**remaining_h
                    assert difference > 0
                    gap = (difference & -difference).bit_length()-1
                    assert 1 <= gap <= remaining_h-length+1
                    remaining_h -= gap
                    residue = (difference//2**gap) % 2**remaining_h
                    recovered.append(gap)
                assert (remaining_h, *reversed(recovered)) == word
                words[h, n].append((word, au))
                digest.update(f'{word}:{au % 2**h};'.encode())
                decoded += 1
    for c0, row in families.items():
        for u, v in row:
            h, au = C.word_data(u)
            _, av = C.word_data(v)
            for alternate, numerator in words[h, len(u)]:
                if alternate != u:
                    assert 3*numerator+c0*2**h-av != 2*3**len(u)
                    split_tests += 1
                if alternate != v:
                    assert 3*au+c0*2**h-numerator != 2*3**len(u)
                    split_tests += 1
    return dict(fractional_copy_loss_comparisons=losses,
                tested_loss_powers=[[1, 2], [2, 3]], max_binary_height=HEIGHT,
                words_uniquely_decoded_modulo_height=decoded,
                alternative_prefix_root_exclusions=split_tests,
                word_residue_sha256=digest.hexdigest())


def density_connector_checks():
    def binary_map(bits):
        a, b = Q(1), Q(0)
        for bit in map(int, bits):
            a, b = 3**bit*a/2, (3**bit*b+bit)/2
        return a, b

    left = binary_map('00111010000')
    right = binary_map('10000000111')
    assert left == (Q(81, 2048), Q(73, 512))
    assert right == (Q(81, 2048), Q(4891, 2048))
    assert (3*left[0], 3*left[1]+2) == (3*right[0], right[0]+right[1])
    cells = moments = weighted = haar = 0
    # parent c0, child c0, ternary shift, maps, maximum child depth.
    copies = ((2, 1, 4, left, right, 2),
              (1, 2, 1, (Q(3, 4), Q(1, 4)), (Q(3, 4), Q(1, 4)), 4))
    for parent_c, child_c, shift, (scale, offset), partner, max_n in copies:
        assert (3*scale, 3*offset+parent_c) == (3*partner[0], child_c*partner[0]+partner[1])
        jacobian = Q(1, 3**shift)
        for n in range(max_n+1):
            parent, child = S.density(n+shift), S.density(n)
            pp = [parent[y]*parent[(3*y+parent_c) % len(parent)] for y in range(len(parent))]
            pd = [min(parent[y], parent[(3*y+parent_c) % len(parent)]) for y in range(len(parent))]
            cp = [child[z]*child[(3*z+child_c) % len(child)] for z in range(len(child))]
            cd = [min(child[z], child[(3*z+child_c) % len(child)]) for z in range(len(child))]
            images = set()
            for z in range(len(child)):
                y = C.mod(scale*z+offset, len(parent))
                ry = (3*y+parent_c) % len(parent)
                assert ry == C.mod(partner[0]*(3*z+child_c)+partner[1], len(parent))
                assert parent[y] >= scale*child[z]
                assert parent[ry] >= scale*child[(3*z+child_c) % len(child)]
                assert pp[y] >= scale**2*cp[z] and pd[y] >= scale*cd[z]
                images.add(y)
                cells += 1
            assert Q(len(images), len(parent)) == jacobian
            for q in (2, 3):
                parent_moment = sum(p*d**(q-2) for p, d in zip(pp, pd))/len(parent)
                child_moment = sum(p*d**(q-2) for p, d in zip(cp, cd))/len(child)
                assert parent_moment >= jacobian*scale**q*child_moment
                moments += 1
            for t in (Q(1, 2), Q(1), Q(3, 2), Q(2)):
                parent_tail = sum(p for p, d in zip(pp, pd) if d > scale*t)/len(parent)
                child_tail = sum(p for p, d in zip(cp, cd) if d > t)/len(child)
                assert parent_tail >= jacobian*scale**2*child_tail
                assert Q(sum(d > scale*t for d in pd), len(parent)) >= jacobian*Q(sum(d > t for d in cd), len(child))
                weighted += 1
                haar += 1
    return dict(connector_bits='00111010000', partner_bits='10000000111',
                connector_scale=[81, 2048], connector_base_offset=[73, 512],
                connector_partner_offset=[4891, 2048], connector_ternary_shift=4,
                connector_max_child_depth=2, reverse_max_child_depth=4,
                maximum_parent_depth=6, density_copy_cells=cells,
                biased_moment_comparisons=moments, weighted_tail_comparisons=weighted,
                haar_tail_comparisons=haar, tested_moment_orders=[2, 3])


def gap_time_renewal_checks(families):
    # These laws retain the stated height cutoff, not the complete critical law.
    sources = convolutions = first_hits = 0
    for q in (3, 4):
        moments, costs, kernels = {}, {}, {}
        for c0 in (1, 2):
            kernels[c0] = [Q(0)]*(DEPTH+1)
            for u, v in families[c0]:
                if len(u) <= DEPTH:
                    kernels[c0][len(u)] += Q(1, 3**len(u))*Q(3**len(u), 2**sum(u))**q
            moments[c0], costs[c0] = [], []
            for n in range(DEPTH+1):
                law, modulus = S.density(n), 3**n
                product = [law[y]*law[(3*y+c0) % modulus] for y in range(modulus)]
                minimum = [min(law[y], law[(3*y+c0) % modulus]) for y in range(modulus)]
                residual, gains = list(product), Q(0)
                for u, v in families[c0]:
                    length = len(u)
                    if length > n:
                        continue
                    h, numerator = C.word_data(u)
                    scale = Q(3**length, 2**h)
                    child = S.density(n-length)
                    for z in range(len(child)):
                        y = C.mod(Q(numerator+3**length*z, 2**h), modulus)
                        a, b = child[z], child[(3*z+2) % len(child)]
                        p, d = scale**2*a*b, scale*min(a, b)
                        assert d <= minimum[y]
                        residual[y] -= p
                        gains += p*(minimum[y]**(q-2)-d**(q-2))/modulus
                assert min(residual) >= 0
                costs[c0].append(gains+sum(z*d**(q-2) for z, d in zip(residual, minimum))/modulus)
                moments[c0].append(sum(p*d**(q-2) for p, d in zip(product, minimum))/modulus)
                sources += 1
        renewal = [Q(1)]
        for n in range(1, DEPTH+1):
            renewal.append(sum(kernels[2][k]*renewal[n-k] for k in range(1, n+1)))
        for n in range(DEPTH+1):
            assert moments[2][n] == sum(renewal[k]*costs[2][n-k] for k in range(n+1))
            assert moments[1][n] == costs[1][n]+sum(kernels[1][k]*moments[2][n-k] for k in range(1, n+1))
            convolutions += 1
            first_hits += 1
    # Independent first-passage enumeration for the elementary renewal bound.
    # This rational example is not a numerical enclosure of the actual gap law.
    law = ((1, Q(3, 4)), (5, Q(1, 4)))
    mean = sum(k*p for k, p in law)
    overshoot_bound = sum(Q(k*(k+1), 2)*p for k, p in law)
    renewal = [Q(1)]
    passages = 0
    for n in range(21):
        if n:
            renewal.append(sum(p*renewal[n-k] for k, p in law if k <= n))
        active = {(0, 0): Q(1)}
        mass = expected_time = expected_steps = Q(0)
        while active:
            following = defaultdict(Q)
            for (time, steps), weight in active.items():
                for gap, probability in law:
                    flow = weight*probability
                    if time+gap > n:
                        mass += flow
                        expected_time += flow*(time+gap)
                        expected_steps += flow*(steps+1)
                    else:
                        following[time+gap, steps+1] += flow
            active = following
        total = sum(renewal)
        assert mass == 1 and total == expected_steps
        assert expected_time == mean*expected_steps
        assert Q(n+1, 1)/mean <= total <= (n+overshoot_bound)/mean
        passages += 1
    costs = [Q(n*n+1) for n in range(21)]
    moments = [sum(renewal[j]*costs[n-j] for j in range(n+1)) for n in range(21)]
    for n in range(11):
        assert moments[n] <= sum(costs[:n+1])
        assert sum(costs[:n+1]) <= mean*sum(moments[:2*n+1])/(n+1)
    return dict(max_gap_depth=DEPTH, retained_max_binary_height=HEIGHT,
                tested_moment_orders=[3, 4], positive_source_integrals=sources,
                root_renewal_convolutions=convolutions, source_first_hit_identities=first_hits,
                rational_renewal_first_passage_checks=passages,
                rational_renewal_cesaro_checks=11,
                rational_example_gap_law=[[1, [3, 4]], [5, [1, 4]]],
                actual_critical_gap_mean_enclosed=False)


def polynomial_depth_checks():
    """Check the stopped cap, its cover inclusion and numerator packing."""
    barriers = tuple(map(Q, (1, Q(3, 2), 2, 3)))
    cells = strict = rectangles = nonempty = packing = 0
    for n in range(1, DEPTH+1):
        modulus, density = 3**n, S.density(n)
        assert max(density) <= modulus
        rows = []
        for barrier in barriers:
            stopped = S.stopped(n, barrier)
            cap = max(stopped)
            cover = C.mark_words(C.crossing_words(n, barrier), n)
            assert cap <= 9*n*n*barrier
            for y, value in enumerate(density):
                assert cover[y] or value == stopped[y]
                assert value <= cap or cover[y]
                strict += value > cap
            rows.append((cap, cover))
            cells += modulus
        for c0 in (1, 2):
            for x, left_cover in rows:
                for y, right_cover in rows:
                    for z, value in enumerate(density):
                        partner = (3*z+c0) % modulus
                        if value > x and density[partner] > y:
                            assert left_cover[z] and right_cover[partner]
                            nonempty += 1
                        rectangles += 1
    # For each total height this enumerates the entire composition family.
    # Numerators are packed in a real interval at spacing 3^n.
    for height in range(1, HEIGHT+1):
        for n in range(1, min(DEPTH, height)+1):
            words = []
            for cuts in combinations(range(1, height), n-1):
                points = (0, *cuts, height)
                word = tuple(b-a for a, b in zip(points, points[1:]))
                h, numerator = C.word_data(word)
                assert h == height
                amps = [Q(3**k, 2**sum(word[:k])) for k in range(1, n+1)]
                assert Q(numerator, 2**height) == sum(amps)/3
                words.append((numerator, max(amps)))
            for barrier in barriers:
                buckets = defaultdict(set)
                for numerator, peak in words:
                    if peak <= barrier:
                        bucket = buckets[numerator % 3**n]
                        assert numerator not in bucket
                        bucket.add(numerator)
                c = Q(3**n, 2**height)
                for values in buckets.values():
                    assert len(values) <= 1+n*barrier/(3*c)
                    assert len(values)*c <= (Q(n, 3)+1)*barrier
                    packing += 1
    # Chernoff closes every height beyond 6n, not just the enumerated ones.
    z = Q(5, 3)
    assert z/(2-z) == 5
    assert 3*(z/(2-z))/z**6 == Q(2187, 3125) < 1
    # (5n+1)(n/3+1)+1 <= 9n^2 for all n>=1:
    # the difference is (n-1)(22n+6)/3.
    for n in range(1, 65):
        assert 9*n*n-(5*n+1)*(Q(n, 3)+1)-1 == Q((n-1)*(22*n+6), 3)
    qlo, qhi = Q(26933, 10000), Q(26936, 10000)
    assert qlo > 2 and qlo/2 > 1
    assert 2*qhi+1 < Q(6388, 1000)
    return dict(max_gap_depth=DEPTH, max_packing_height=HEIGHT,
                stopped_cells=cells, nonempty_one_sided_events=strict,
                rectangular_cell_checks=rectangles, nonempty_rectangular_events=nonempty,
                complete_height_packing_checks=packing,
                stopped_cap_coefficient=9, stopped_cap_depth_power=2,
                chernoff_density_base=pair(Q(2187, 3125)),
                critical_moment_depth_power_interval=[pair(2*qlo+1), pair(2*qhi+1)],
                all_depth_polynomial_bound_has_separate_proof=True)


def dyadic_power_grid(value, numerator, bits, scale, upper):
    """Outward integer-grid bound for (value/scale)^(numerator/2^bits)."""
    result, root = scale, value
    for bit in range(bits-1, -1, -1):
        radicand = root*scale
        root = isqrt(radicand)
        if upper and root*root < radicand:
            root += 1
        if numerator & (1 << bit):
            product = result*root
            result = (product+scale-1)//scale if upper else product//scale
    return result


def clipped_triple_grid(a, b, h, scale, upper):
    """Enclose ab min(d,h/3)/d^(1/4), d=min(a,b), on an integer grid.

    The underlying function is increasing in each of its three inputs.
    For a lower output use an upper fourth root, and conversely.
    """
    d = min(a, b)
    if not d:
        return 0
    root = dyadic_power_grid(d, 1, 2, scale, not upper)
    assert root > 0
    numerator, denominator = a*b*min(3*d, h), 3*scale*root
    return ((numerator+denominator-1)//denominator if upper
            else numerator//denominator)


def critical_depth_profile(triple_record=None):
    """Certified finite critical moments, with no floating arithmetic."""
    scale, bits, mantissa_bits, max_depth = 2**40, 16, 12, 13
    alpha_lo = (6933*2**bits)//10000
    alpha_hi = (6936*2**bits+9999)//10000
    assert 0 < Q(alpha_lo, 2**bits) <= Q(6933, 10000)
    assert Q(6936, 10000) <= Q(alpha_hi, 2**bits) < 1
    power_tests = 0
    for exponent_bits in range(1, 5):
        for exponent in range(1, 2**exponent_bits):
            for value in (0, 1, 11, 32, 47, 128):
                grid = 32
                lo = dyadic_power_grid(value, exponent, exponent_bits, grid, False)
                hi = dyadic_power_grid(value, exponent, exponent_bits, grid, True)
                exact_power = Q(value, grid)**exponent
                assert Q(lo, grid)**(2**exponent_bits) <= exact_power
                assert exact_power <= Q(hi, grid)**(2**exponent_bits)
                power_tests += 1

    def binned_power(value, upper):
        # Relative bin width <= 2^(1-mantissa_bits); floor for a lower bound,
        # ceiling for an upper bound. Keep the comparisons with one exact.
        unit = 1 << max(0, value.bit_length()-mantissa_bits)
        value = ((value+unit-1)//unit)*unit if upper else (value//unit)*unit
        exponent = (alpha_hi if upper else alpha_lo) if value >= scale else (
            alpha_lo if upper else alpha_hi)
        return power_at_bin(value, exponent, upper)

    @lru_cache(None)
    def power_at_bin(value, exponent, upper):
        return dyadic_power_grid(value, exponent, bits, scale, upper)

    def outward_decimal(numerator, denominator, upper):
        numerator *= 10**6
        return (numerator+denominator-1)//denominator if upper else numerator//denominator

    lower = upper = array('Q', [scale])
    rows = []
    full_cells = exact_cells = 0
    triple_rows, triple_cells, exact_triple_cells = [], 0, 0
    for n in range(1, max_depth+1):
        child_low, child_high = lower, upper
        size, period = 3*len(lower), 2*len(lower)
        low, high = array('Q', [0])*size, array('Q', [0])*size
        # The geometric transfer gives r_n <= 3 max r_(n-1). Iterate
        # backwards around the doubling cycle to enclose its boundary value.
        # All 2*3^(n-1) unit residues are visited; no gap tail is cut off.
        vl, vh = 0, 3*max(upper)
        warm_cycles = max(1, (64+period-1)//period)
        for cycle in range(warm_cycles+1):
            y = (size+1)//2
            fill = cycle == warm_cycles
            for _ in range(period):
                if y % 3 == 2:
                    z = ((2*y-1)//3) % len(lower)
                    vl, vh = (vl+3*lower[z])//2, (vh+3*upper[z]+1)//2
                else:
                    vl, vh = vl//2, (vh+1)//2
                if fill:
                    low[y], high[y] = vl, vh
                y = y//2 if y % 2 == 0 else (y+size)//2
            assert y == (size+1)//2
        lower, upper = low, high
        assert sum(value > 0 for value in upper) == period
        assert sum(lower) <= scale*size <= sum(upper)
        if n <= DEPTH+1:
            for lo, hi, exact in zip(lower, upper, S.density(n)):
                assert lo <= scale*exact <= hi
                exact_cells += 1
        values = {}
        for c0, name in ((2, 'root'), (1, 'psi')):
            total_lo = total_hi = 0
            for y, (lo, hi) in enumerate(zip(lower, upper)):
                if not hi:
                    continue
                z = (3*y+c0) % size
                total_lo += lo*lower[z]*binned_power(min(lo, lower[z]), False)
                total_hi += hi*upper[z]*binned_power(min(hi, upper[z]), True)
            denominator = scale**3*size*n
            values[name] = [outward_decimal(total_lo, denominator, False),
                            outward_decimal(total_hi, denominator, True)]
        rows.append(dict(depth=n, critical_moment_per_depth=values,
                         maximum_density_grid_width=max(b-a for a, b in zip(lower, upper))))
        if triple_record is not None:
            triple_values = {}
            for slope, offset, name in ((3, 1, 'psi'), (9, 7, 'psi_o')):
                total_lo = total_hi = 0
                for x in range(len(child_low)):
                    z, t = (3*x+2) % len(child_low), (slope*x+offset) % size
                    lo = clipped_triple_grid(child_low[x], child_low[z], lower[t], scale, False)
                    hi = clipped_triple_grid(child_high[x], child_high[z], upper[t], scale, True)
                    if n <= DEPTH+1:
                        exact_child, exact_parent = S.density(n-1), S.density(n)
                        a, b, h = exact_child[x], exact_child[z], exact_parent[t]/3
                        d = min(a, b)
                        fourth_power = (a*b*min(d, h))**4/d if d else Q(0)
                        assert Q(lo, scale)**4 <= fourth_power <= Q(hi, scale)**4
                        exact_triple_cells += 1
                    total_lo += lo
                    total_hi += hi
                    triple_cells += 1
                denominator = scale*len(child_low)
                triple_values[name] = [outward_decimal(total_lo, denominator, False),
                                       outward_decimal(total_hi, denominator, True)]
            triple_rows.append(dict(parent_depth=n, child_depth=n-1, moments=triple_values))
        full_cells += size
    for previous, following in zip(rows, rows[1:]):
        for name in ('root', 'psi'):
            assert following['critical_moment_per_depth'][name][1] < previous['critical_moment_per_depth'][name][0]
    if triple_record is not None:
        triple_record.update(max_parent_depth=max_depth, bias_power=[3, 4],
                             competitor_scale=[1, 3], density_grid_denominator=scale,
                             moment_interval_denominator=10**6, full_alphabet_cells=triple_cells,
                             exact_quartic_crosscheck_cells=exact_triple_cells, rows=triple_rows,
                             floating_arithmetic=False, uniform_moment_bound=False)
    return dict(max_gap_depth=max_depth, full_alphabet_cells=full_cells,
                exact_fraction_crosscheck_cells=exact_cells, power_rounding_checks=power_tests,
                density_grid_denominator=scale, exponent_denominator=2**bits,
                enclosing_bias_exponents=[alpha_lo, alpha_hi], mantissa_bits=mantissa_bits,
                moment_interval_denominator=10**6, rows=rows,
                certified_decreasing_ratios_through_depth=max_depth,
                floating_arithmetic=False, all_depth_linear_upper_bound=False)


def copy_matching_checks(families):
    """Check fixed-depth matchings without assuming global prefix freedom."""
    copies = {1: [], 2: []}
    words = matching_levels = 0
    for height in range(1, HEIGHT+1):
        indexed = {}
        for n in range(1, min(height, DEPTH+1)+1):
            for cuts in combinations(range(1, height), n-1):
                points = (0, *cuts, height)
                word = tuple(b-a for a, b in zip(points, points[1:]))
                h, numerator = C.word_data(word)
                assert h == height and (n, numerator) not in indexed
                indexed[n, numerator] = word
                words += 1
        for c0 in copies:
            for (n, numerator), u in indexed.items():
                v = indexed.get((n, 3*numerator+c0*2**height-2*3**n))
                if v is not None:
                    copies[c0].append((u, v))
    # These are all copies in the stated height/depth range, not only first
    # returns. The matching lemma applies to this larger family as well.
    for c0, row in copies.items():
        assert set(families[c0]) <= set(row)
        for n in range(1, DEPTH+2):
            level = [(u, v) for u, v in row if len(u) == n]
            assert len(level) == len({u for u, _ in level}) == len({v for _, v in level})
            matching_levels += 1
    marginal_cells = threshold_checks = low_events = high_events = 0
    fractional_checks = fractional_low_events = fractional_high_events = 0
    for depth in range(1, DEPTH+2):
        modulus, density = 3**depth, S.density(depth)
        for c0, row in copies.items():
            local = [[] for _ in range(modulus)]
            totals = {n: ([Q(0)]*modulus, [Q(0)]*modulus) for n in range(1, depth+1)}
            for u, v in row:
                n = len(u)
                if n > depth:
                    continue
                height, numerator = C.word_data(u)
                scale, tail = Q(3**n, 2**height), S.density(depth-n)
                for z, a in enumerate(tail):
                    y = C.mod(Q(numerator+3**n*z, 2**height), modulus)
                    a, b = scale*a, scale*tail[(3*z+2) % len(tail)]
                    totals[n][0][y] += a
                    totals[n][1][y] += b
                    local[y].append((n, a*b, min(a, b)))
            for n, (left, right) in totals.items():
                for y, (a, b) in enumerate(zip(left, right)):
                    assert a <= density[y] and b <= density[(3*y+c0) % modulus]
                    marginal_cells += 1
            for y, entries in enumerate(local):
                a, b = density[y], density[(3*y+c0) % modulus]
                d, product = min(a, b), a*b
                for threshold in (Q(1, 2), Q(1), Q(2)):
                    small = sum(p for _, p, copy_min in entries if copy_min <= threshold)
                    large = sum(copy_min > threshold for _, _, copy_min in entries)
                    assert small <= depth*threshold*(a+b)
                    assert small*d <= 2*depth*threshold*product
                    assert large*threshold <= depth*d
                    threshold_checks += 1
                    low_events += small > 0
                    high_events += large > 0
                if d > 1:
                    # delta=1/2: square comparisons avoid fractional arithmetic.
                    small = sum(p for _, p, copy_min in entries if copy_min**2 <= d)
                    large = sum(copy_min**2 > d for _, _, copy_min in entries)
                    assert small**2*d <= 4*depth**2*product**2
                    assert large**2 <= depth**2*d
                    fractional_checks += 1
                    fractional_low_events += small > 0
                    fractional_high_events += large > 0
    alo, ahi = Q(6933, 10000), Q(6936, 10000)
    for delta in (Q(1, 100), Q(1, 4), Q(1, 2), Q(3, 4)):
        for alpha in (alo, ahi):
            beta = alpha+delta/2
            assert beta-delta+delta/4 == alpha-delta/4
            assert 0 < alpha-delta/4 < alpha < beta
    assert fractional_low_events and fractional_high_events
    return dict(max_gap_depth=DEPTH+1, max_binary_height=HEIGHT,
                independently_indexed_words=words,
                all_copy_counts={str(c): len(row) for c, row in copies.items()},
                first_hit_families_contained=True, matching_levels=matching_levels,
                marginal_budget_cells=marginal_cells,
                small_mass_and_large_count_checks=threshold_checks,
                nonempty_small_mass_events=low_events, nonempty_large_count_events=high_events,
                exact_fractional_threshold_checks=fractional_checks,
                nonempty_fractional_small_events=fractional_low_events,
                nonempty_fractional_large_events=fractional_high_events,
                tested_relative_loss_power=[1, 2], uniform_large_copy_gain_bound=False)


def binary_split_checks(families):
    """Check exact sibling expansion, clipped losses and the triple majorant."""
    @lru_cache(None)
    def branch(depth, bits):
        coefficient, offset = Q(1), Q(0)
        for bit in bits:
            offset += coefficient*Q(bit, 2)
            coefficient *= Q(3**bit, 2)
        ones, height = sum(bits), len(bits)
        assert ones <= depth and coefficient == Q(3**ones, 2**height)
        numerator = offset*2**height
        assert numerator.denominator == 1
        result = [Q(0)]*3**depth
        for z, value in enumerate(S.density(depth-ones)):
            y = C.mod(Q(numerator.numerator+3**ones*z, 2**height), len(result))
            result[y] = coefficient*value
        return tuple(result)

    @lru_cache(None)
    def path(depth, word):
        bits = tuple(bit for gap in word for bit in (*([0]*(gap-1)), 1))
        prefixes = [branch(depth, bits[:j]) for j in range(len(bits)+1)]
        siblings = [branch(depth, (*bits[:j], 1-bit)) for j, bit in enumerate(bits)]
        # Positive-gap words end in one: every split still has a positive
        # remaining depth, including when the alternative adds a one.
        assert bits[-1] == 1 and all(sum(bits[:j]) < depth for j in range(len(bits)))
        for j, sibling in enumerate(siblings):
            for parent, selected, alternative in zip(prefixes[j], prefixes[j+1], sibling):
                assert parent == selected+alternative
        height, numerator = C.word_data(word)
        assert height == len(bits)
        coefficient, offset = Q(1), Q(0)
        for bit in bits:
            offset += coefficient*Q(bit, 2)
            coefficient *= Q(3**bit, 2)
        assert offset == Q(numerator, 2**height)
        return prefixes, siblings

    copy_cells = pieces = clipped_zero = small_budget_cells = small_nonzero = 0
    witness_events = fractional_witnesses = triple_majorants = 0
    for depth in range(1, DEPTH+2):
        density, modulus = S.density(depth), 3**depth
        for c0, family in families.items():
            small = [Q(0)]*modulus
            retained = [Q(0)]*modulus
            for u, v in family:
                if len(u) > depth:
                    continue
                left, left_siblings = path(depth, u)
                right, right_siblings = path(depth, v)
                for y in range(modulus):
                    ry = (3*y+c0) % modulus
                    a, b = left[-1][y], right[-1][ry]
                    product, copy_min = a*b, min(a, b)
                    if not product:
                        continue
                    d = min(density[y], density[ry])
                    losses = []
                    for prefixes, siblings, z in ((left, left_siblings, y),
                                                   (right, right_siblings, ry)):
                        for j, sibling in enumerate(siblings):
                            loss = max(d-prefixes[j+1][z], 0)-max(d-prefixes[j][z], 0)
                            competitor = sibling[z]
                            assert 0 <= loss <= min(d, competitor)
                            clipped_zero += loss == 0 and competitor > 0
                            if d > 1 and loss**2 <= d:
                                small[y] += product*loss
                            if copy_min > Q(1, 4) and loss > Q(1, 4):
                                assert min(a, b, competitor) > Q(1, 4)
                                witness_events += 1
                            if d > 1 and copy_min**2 > d:
                                # alpha=1/2, beta=1, delta=1/2 checks the
                                # three-branch majorant with exact squares.
                                assert loss**2 <= d*min(copy_min, competitor)**2
                                triple_majorants += 1
                                if loss**2 > d:
                                    assert min(a, b, competitor)**2 > d
                                    fractional_witnesses += 1
                            losses.append(loss)
                            pieces += 1
                    total, gap = sum(losses), d-copy_min
                    assert total == max(d-a, 0)+max(d-b, 0)
                    assert gap <= total <= 2*gap
                    # (alpha/2) D^(alpha-1) total <= D^alpha-d^alpha
                    # <= D^(alpha-1) total, at alpha=1/2.
                    assert d*copy_min <= (d-total/4)**2
                    assert total >= d or d*copy_min >= (d-total)**2
                    retained[y] += product
                    copy_cells += 1
            for y, value in enumerate(small):
                d = min(density[y], density[(3*y+c0) % modulus])
                product = density[y]*density[(3*y+c0) % modulus]
                assert retained[y] <= product
                if d > 1:
                    assert value**2 <= 4*HEIGHT**2*product**2*d
                    small_budget_cells += 1
                    small_nonzero += value > 0
    return dict(max_gap_depth=DEPTH+1, retained_max_binary_height=HEIGHT,
                distinct_binary_paths=path.cache_info().currsize,
                exact_binary_branches=branch.cache_info().currsize,
                positive_copy_cells=copy_cells, clipped_loss_pieces=pieces,
                positive_competitors_with_zero_clipped_loss=clipped_zero,
                small_piece_budget_cells=small_budget_cells,
                nonempty_small_piece_budgets=small_nonzero,
                fixed_threshold_triple_witnesses=witness_events,
                fractional_threshold_triple_witnesses=fractional_witnesses,
                exact_three_branch_majorants=triple_majorants,
                tested_majorant_powers=[[1, 2], [1, 1]], complete_triple_sum_bounded=False)


def principal_triple_obstruction_checks():
    """Exact affine witnesses for the all-depth expanding-copy obstruction."""
    def affine(bits):
        slope, offset = Q(1), Q(0)
        for bit in bits:
            slope, offset = 3**bit*slope/2, (3**bit*offset+bit)/2
        # Independent closed numerator, with bits in chronological order.
        numerator = sum(bit*2**i*3**sum(bits[i+1:]) for i, bit in enumerate(bits))
        assert (slope, offset) == (Q(3**sum(bits), 2**len(bits)), Q(numerator, 2**len(bits)))
        return slope, offset

    def compose(left, right):
        return left[0]*right[0], left[0]*right[1]+left[1]

    def root_power(j):
        slope = E.power3(j)
        return slope, slope-1

    def valuation(value):
        assert value and value.denominator % 3
        numerator, answer = abs(value.numerator), 0
        while numerator % 3 == 0:
            numerator //= 3
            answer += 1
        return answer

    examples = (
        ('psi', (-2, -4), (3, 1),
         ('00010000011000100', '00000100111100011', '00011011111101000'),
         (4, 7, 9), 4, 8, 9),
        ('psi_o', (-6, -8), (9, 7),
         ('0010100010001101000100000100', '0011001011011011010101011001',
          '0010111111111111110101100000'), (8, 15, 18), 8, 16, 18))
    rows = []
    transitions = cells = shell_checks = commutations = 0
    for name, seed, target, strings, ones, shift, ternary_depth, delay in examples:
        words = [tuple(map(int, word)) for word in strings]
        assert len({len(word) for word in words}) == 1
        assert tuple(map(sum, words)) == ones
        states = [(d, 1-E.power3(d)) for d in seed]
        for i, bit in enumerate(words[0]):
            for side in range(2):
                following, partner = E.step(states[side], bit)
                assert (following, partner) == E.cleared_step(states[side], bit)
                assert partner == words[side+1][i]
                states[side] = following
                transitions += 1
        assert states == [(1, Q(-2)), (1 if name == 'psi' else 2, Q(-target[1]))]
        base, partner, competitor = map(affine, words)
        embedding = compose(base, root_power(shift))
        assert compose(root_power(1), base) == compose(partner, root_power(seed[0]))
        assert compose(target, base) == compose(competitor, root_power(seed[1]))
        assert compose(root_power(1), embedding) == compose(partner, root_power(2))
        assert compose(target, embedding) == competitor
        assert embedding[0] == Q(3**ternary_depth, 2**len(words[0]))
        assert base[0] <= min(partner[0], competitor[0]/3)
        assert delay == max(1+ones[0], 1+ones[1], ones[2])
        # The general binary copy inequality needs N > number of ones:
        # these chronological words can begin in zero (outer trailing zeros).
        for word in words:
            for length in range(1, len(word)+1):
                prefix = word[:length]
                m, (a, b) = sum(prefix), affine(prefix)
                for depth in range(m+1, DEPTH+1):
                    parent, child = S.density(depth), S.density(depth-m)
                    for z, value in enumerate(child):
                        y = C.mod(a*z+b, len(parent))
                        assert parent[y] >= a*value
                        cells += 1
        for k in range(13):
            scale = Q(3, 2)**k
            loop = (scale, scale-1)
            for j in (0, 2, shift):
                assert compose(root_power(j), loop) == compose(loop, root_power(j))
                commutations += 1
            center = embedding[1]-embedding[0]
            for z in range(1, 31, 3):
                x = scale*(z+1)-1
                y = embedding[0]*x+embedding[1]
                assert valuation(x+1) == k
                assert valuation(y-center) == ternary_depth+k
                shell_checks += 1
        rows.append(dict(name=name, chronological_bits=list(strings), ones=list(ones),
                         height=len(words[0]), cyclic_seed_exponents=list(seed),
                         source_root_powers=[shift, 2, 0], ternary_depth=ternary_depth,
                         mixed_depth_delay=delay,
                         maps={key: [pair(a), pair(b)] for key, (a, b) in
                               zip(('base', 'partner', 'competitor', 'embedding'),
                                   (base, partner, competitor, embedding))}))
    assert 3**17095 < 2**27095 and 3**17096 > 2**27096
    assert Q(26936, 10000) < Q(27095, 10000) < Q(27096, 10000) < Q(11, 4)
    growth_fourth_power = Q(3**7, 2**11)
    assert growth_fourth_power == Q(2187, 2048) > 1
    return dict(certificates=rows, independent_bit_transitions=transitions,
                binary_copy_cells=cells, maximum_copy_check_depth=DEPTH,
                loop_commutations=commutations, disjoint_shell_checks=shell_checks,
                maximum_checked_loop_depth=12,
                loop_critical_order_interval=[[27095, 10000], [27096, 10000]],
                diagnostic_bias=[3, 4], diagnostic_growth_factor_fourth_power=pair(growth_fourth_power),
                all_depth_divergence_and_growth_have_separate_proof=True,
                admissible_bias_uniform_bound=False)


def triple_address_obstruction_checks():
    """Check the original-law endpoint filter used in the address-sum lower bound."""
    theta = Q(19, 20)
    # sqrt(3)/(2 sqrt(2)-1) < 19/20, by positive exact squares.
    assert 2049**2 > 2*1444**2
    assert Q(2, 3)-Q(1+3+9, 8**2) == Q(89, 192) > 0
    cells = discarded = products = positive = mass_checks = 0
    digest = hashlib.sha256()
    for n in range(1, DEPTH+1):
        for barrier in (Q(2), Q(8)):
            original = S.stopped(n, barrier)
            retained = list(original)
            removed_mass = Q(0)
            height = n
            while Q(3**n, 2**height) > theta**n:
                for cuts in combinations(range(1, height), n-1):
                    points = (0, *cuts, height)
                    word = tuple(b-a for a, b in zip(points, points[1:]))
                    if any(Q(3**j, 2**sum(word[:j])) > barrier for j in range(1, n+1)):
                        continue
                    h, numerator = C.word_data(word)
                    assert h == height
                    coefficient = Q(3**n, 2**height)
                    y = C.mod(Q(numerator, 2**height), len(retained))
                    retained[y] -= coefficient
                    removed_mass += Q(1, 2**height)
                    discarded += 1
                height += 1
            assert all(0 <= x <= y for x, y in zip(retained, original))
            assert (sum(original)-sum(retained))/len(retained) == removed_mass
            assert removed_mass**2 <= theta**n
            mass_checks += 1
            for slope, offset in ((3, 1), (9, 7)):
                total = sum(retained[y]*retained[(3*y+2) % len(retained)]*
                            retained[(slope*y+offset) % len(retained)] for y in range(len(retained)))
                assert total >= 0
                positive += total > 0
                products += 1
                digest.update(f'{n},{barrier},{slope},{offset},{total/len(retained)}\n'.encode())
            cells += len(retained)
    return dict(max_gap_depth=DEPTH, barriers=[[2, 1], [8, 1]], endpoint_cutoff_base=pair(theta),
                full_alphabet_filter_cells=cells, discarded_endpoint_words=discarded,
                exact_mass_checks=mass_checks, filtered_product_checks=products,
                positive_filtered_products=positive, filtered_product_sha256=digest.hexdigest(),
                limiting_positive_set_measure_lower=[89, 192],
                full_address_sum_growth_has_separate_proof=True, principal_payoff_bound=False)


def verify():
    previous = K.verify()
    assert previous == json.loads(K.DEFAULT.read_text())['verification']
    families, paths = first_hit_families()
    triple_record = {}
    profile = critical_depth_profile(triple_record)
    return dict(inputs=previous['inputs'], renewal_constants=previous['constants'],
                paths=paths, marginal_reuse=reuse_checks(),
                density_defects=tail_defect_checks(families), exponents=exponent_checks(),
                rectangular_events=rectangular_checks(), rectangular_parameters=rectangular_parameters(),
                return_derivatives=return_derivative_checks(families),
                balanced_peaks=balanced_peak_checks(), scalar_source=scalar_source_checks(),
                quadratic_defect=quadratic_defect_checks(), local_loss=local_loss_checks(),
                local_source_exponents=local_source_exponents(),
                local_prefix=local_prefix_checks(), local_near_copy=local_near_copy_checks(),
                residual_barriers=residual_barrier_checks(),
                residual_exponents=residual_exponent_checks(),
                marked_first_hits=marked_first_hit_checks(families),
                return_window=return_window_checks(families),
                copy_loss_and_split=copy_loss_and_split_checks(families),
                density_connectors=density_connector_checks(),
                gap_time_renewal=gap_time_renewal_checks(families),
                polynomial_depth=polynomial_depth_checks(),
                critical_depth_profile=profile,
                copy_matching=copy_matching_checks(families),
                binary_splits=binary_split_checks(families), principal_triples=triple_record,
                principal_triple_obstructions=principal_triple_obstruction_checks(),
                triple_address_obstruction=triple_address_obstruction_checks())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--certificate', type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = verify()
    if args.rebuild:
        record = dict(source=Path(__file__).name,
                      scope=('Finite checks of paired product expansions, tail defects, '
                             'rectangular events and return words for Sections 6–8 of Joint '
                             'extremes. The additional scalar, depth and triple examples test '
                             'identities at the indicated parameters. The limiting laws and '
                             'uniform moment bounds require the analytic proofs.'),
                      verification=result)
        args.certificate.write_text(json.dumps(record, indent=2)+'\n')
    else:
        assert json.loads(args.certificate.read_text())['verification'] == result
    print('PASS paired-defect inputs: '+json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
