#!/usr/bin/env python3
"""Exact regressions for the collision, tail, renewal and moment arguments.

The script computes finite stationary laws locally. The all-depth arguments
are in paper/syracuse-collision-energy/syracuse-collision-energy.tex.
No external packages, numerical cutoff extrapolation, or floating assertions.
Run: python3 scripts/verify-collision-growth.py
"""

from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import comb


CHECKS = []


def check(label, condition):
    CHECKS.append(bool(condition))
    print(f"{'PASS' if condition else 'FAIL'}  {label}")


@lru_cache(None)
def law_x(k):
    """Exact mean-two stationary law, with the whole alphabet folded."""
    if k == 0:
        return {0: F(1)}
    modulus, period = 3**k, 2*3**(k-1)
    out = defaultdict(F)
    for b in range(1, period+1):
        weight = F(2**(period-b), 2**period-1)
        inv = pow(pow(2, b, modulus), -1, modulus)
        for y, mass in law_x(k-1).items():
            out[inv*(1+3*y) % modulus] += weight*mass
    return dict(out)


def word_tile(word):
    """Build J by the integer recurrence; return height, residue and interval."""
    s, j = 0, 0
    for i, a in enumerate(word):
        s += a
        j = (j << a) + 3**i
    modulus = 3**len(word)
    return s, j*pow(2, -s, modulus) % modulus, F(j, 2**s), F(j+modulus, 2**s)


def truncated_law(n, alphabet):
    """Independent residue recursion, with its actual subprobability mass."""
    p = {0: F(1)}
    for depth in range(1, n+1):
        modulus = 3**depth
        nxt = defaultdict(F)
        for b in range(1, alphabet+1):
            inv = pow(2, -b, modulus)
            for y, mass in p.items():
                nxt[(1+3*y)*inv % modulus] += F(1, 2**b)*mass
        p = dict(nxt)
    return p


def convolution(p, q):
    out = defaultdict(F)
    for s, a in p.items():
        for t, b in q.items():
            out[s+t] += a*b
    return dict(out)


def power(p, n):
    out = {0: F(1)}
    for _ in range(n):
        out = convolution(out, p)
    return out


def first_moment_by_height(n, alphabet):
    """Coefficient form of the size-bias identity, for a finite alphabet."""
    original = {b: F(1, 2**b) for b in range(1, alphabet+1)}
    tilted = {b: F(3, 4**b) for b in range(1, alphabet+1)}
    out = defaultdict(F)
    for i in range(1, n+1):
        changed = convolution(power(tilted, i), power(original, n-i))
        for s, probability in changed.items():
            out[s] += probability/3
    for s, probability in power(tilted, n).items():
        out[s] += probability/2
    return dict(out)


def compositions(s, n):
    for cuts in combinations(range(1, s), n-1):
        points = (0, *cuts, s)
        yield tuple(b-a for a, b in zip(points, points[1:]))


def stopping_words(threshold, depth):
    """Every first hit through this depth: the threshold itself bounds heights."""
    out = []
    for n in range(1, depth+1):
        for s in range(n, 2*n+1):
            if F(3**n, 2**s) < threshold:
                continue
            for word in compositions(s, n):
                c, hit_early = F(1), False
                for b in word[:-1]:
                    c *= F(3, 2**b)
                    hit_early |= c >= threshold
                if not hit_early:
                    out.append(word)
    return out


def check_stopping_argument():
    depth, final_depth = 4, 5
    final_N = 3**final_depth
    final = {z: final_N*p for z, p in law_x(final_depth).items()}
    for threshold in (F(3, 2), F(2), F(3)):
        words = stopping_words(threshold, depth)
        heights = defaultdict(set)
        stopped, expanded, seed_stopped = defaultdict(F), defaultdict(F), defaultdict(F)
        p_mass, q_mass, real_moment = F(0), F(0), F(0)
        seed_mass, minimum_eta = F(0), F(1)
        seed_threshold = F(3, 2)
        for word in words:
            n = len(word)
            s, y, Y, endpoint = word_tile(word)
            c = endpoint-Y
            probability = F(1, 2**s)
            p_mass += probability
            q_mass += c*probability
            real_moment += probability*(Y+c/2)
            heights[s].add(n)
            for lift in range(y, final_N, 3**n):
                stopped[lift] += c

            tail_depth = final_depth-n
            tail_N = 3**tail_depth
            tail = {z: tail_N*p for z, p in law_x(tail_depth).items()}
            eta = F(sum(r > seed_threshold for r in tail.values()), tail_N)
            minimum_eta = min(minimum_eta, eta)
            seed_mass += probability*eta
            J = int(Y*2**s)
            for z, r in tail.items():
                image = (J+3**n*z)*pow(2, -s, final_N) % final_N
                expanded[image] += c*r
                if r > seed_threshold:
                    seed_stopped[image] += c

        prefix_free = all(not (len(v) < len(w) and w[:len(v)] == v)
                          for v in words for w in words)
        overshoots = [F(3**len(w), 2**sum(w)) for w in words]
        label = f"stopping threshold {threshold} through depth {depth}"
        check(label+": complete finite hitting family, prefix-free and bounded overshoot",
              len(words) > 0 and prefix_free and all(threshold <= c < F(3, 2)*threshold
                                                   for c in overshoots)
              and all(len(ns) == 1 for ns in heights.values())
              and F(2, 3)*q_mass/threshold <= p_mass <= q_mass/threshold)
        check(label+": stopped stationary expansion is dominated by the full law",
              all(r <= final.get(y, F(0)) for y, r in expanded.items())
              and F(sum(expanded.values()), final_N) == p_mass)
        energy = sum((r*r for r in stopped.values()), F(0))/final_N
        check(label+": interval marginal, bounded real moment and packing",
              F(sum(stopped.values()), final_N) == p_mass
              and real_moment <= F(11, 4)
              and energy <= 2*len(heights)*real_moment)
        union = F(len(seed_stopped), final_N)
        check(label+": seed support, mass and overlap-controlled lower bound",
              minimum_eta > 0 and F(sum(seed_stopped.values()), final_N) == seed_mass
              and all(seed_stopped[y] <= stopped[y] for y in seed_stopped)
              and all(final[y] > seed_threshold*threshold for y in seed_stopped)
              and union >= seed_mass**2/energy >= (minimum_eta*p_mass)**2/energy)


def check_tail_argument():
    central = []
    for n in range(1, 129):
        s = 4*n//3
        q = F(comb(s-1, n-1)*3**n, 4**s)
        central.append(64*n*q*q >= 1)
    check("central tilted atom >= 1/(8 sqrt(n)), exact squares n<=128", all(central))

    cases = [(n, 4*n//3, m) for n in range(1, 4) for m in (1, 2)]
    cases += [(2, 8, 2), (3, 10, 2)]  # Actual same-height residue overlaps.
    for n, s, m in cases:
        N, seed_N, final_N = 3**n, 3**m, 3**(n+m)
        a = F(3, 2)
        seed = {z: seed_N*p for z, p in law_x(m).items() if seed_N*p > a}
        eta = F(len(seed), seed_N)
        final = {z: final_N*p for z, p in law_x(n+m).items()}
        c = F(N, 2**s)
        occupancy = defaultdict(int)
        branch_ok = True
        words = list(compositions(s, n))
        for word in words:
            _, _, Y, _ = word_tile(word)
            J = int(Y*2**s)
            for z, seed_density in seed.items():
                image = (J+N*z)*pow(2, -s, final_N) % final_N
                occupancy[image] += 1
                branch_ok &= final.get(image, F(0)) >= c*seed_density

        q = F(len(words)*N, 4**s)
        cdf_difference = sum((F(comb(t-1, n-1)*N, 4**t)
                              - F(comb(t-1, n-1), 2**t) for t in range(n, s+1)), F(0))
        ms = q-F(len(words), 2**s)/2+cdf_difference/2
        first = F(sum(occupancy.values()), final_N)
        second = F(sum(v*v for v in occupancy.values()), final_N)
        union = F(len(occupancy), final_N)
        tail = F(sum(v > a*c for v in final.values()), final_N)
        label = f"seed depth {m}, word depth {n}, total {s}"
        check(label+": exact image mass and branch-density domination",
              eta > 0 and first == eta*q/c**2 and branch_ok and union <= tail)
        check(label+": overlap-controlled tail lower bound",
              0 < second <= 2*ms/c**2 and 0 < ms <= F(5, 4)
              and union >= first**2/second >= eta**2*q*q/(2*ms*c*c))

    check_stopping_argument()
    check_renewal_argument()
    check_tilt_argument()
    check_operator_argument()
    check_quotient_argument()
    check_endpoint_argument()
    check_truncation_argument()
    check_profile_argument()


def check_renewal_argument():
    """Fold branch probabilities and squared coefficients separately.

    For b modulo P=2*3**n the image repeats, but c_b does not: its
    geometric square sum is different from the square of its sum.
    """
    for n in range(4):
        N, final_N, P = 3**n, 3**(n+1), 2*3**n
        law, next_law = law_x(n), law_x(n+1)
        density = {x: N*p for x, p in law.items()}
        nxt = {y: final_N*p for y, p in next_law.items()}
        marginal, branch_sum, diagonal = defaultdict(F), defaultdict(F), defaultdict(F)
        remainder, domination = F(0), True
        for b in range(1, P+1):
            probability = F(2**(P-b), 2**P-1)
            coefficient = F(3, 2**b)
            # Sum_{k>=0} Pr(B=b+kP)*c_{b+kP}.
            weighted_coefficient = F(3*4**(P-b), 4**P-1)
            for x, p in law.items():
                y = (1+3*x)*pow(2, -b, final_N) % final_N
                marginal[y] += probability*p
                branch_sum[y] += 3*probability*density[x]
                diagonal[y] += 3*weighted_coefficient*density[x]**2
                remainder += p*(probability*nxt[y]-weighted_coefficient*density[x])
                # Later members of this folded class have smaller c_b.
                domination &= nxt[y] >= coefficient*density[x]

        old_energy = sum((N*p*p for p in law.values()), F(0))
        new_energy = sum((final_N*p*p for p in next_law.values()), F(0))
        defect = {y: nxt[y]**2-diagonal[y] for y in nxt}
        label = f"renewal n={n}"
        check(label+": size-biased coupling has the exact next law and dominates C R'",
              dict(marginal) == next_law and dict(branch_sum) == nxt and domination)
        check(label+": full-alphabet quadratic remainder equals the collision increment",
              all(v >= 0 for v in defect.values())
              and sum(diagonal.values(), F(0))/final_N == old_energy
              and remainder == sum(defect.values(), F(0))/final_N == new_energy-old_energy)

        correlation_sum = F(0)
        for j in range(1, N+1):
            multiplier, shift = 4**j, (4**j-1)//3
            correlation = sum((density.get(z, F(0))*density.get((multiplier*z+shift) % N, F(0))
                               for z in range(N)), F(0))/N
            correlation_sum += 2*F(4**(N-j), 4**N-1)*correlation
        check(label+": odometer identity agrees with the coupling remainder",
              correlation_sum == remainder)
        # The increment equals (2/3) times the overlap of h_{n+1}
        # with its composition with sigma(z) = 1+3z.
        sigma_overlap = sum((nxt.get(z, F(0))*nxt.get((1+3*z) % final_N, F(0))
                           for z in range(final_N)), F(0))/final_N
        check(label+": increment is (2/3) of the sigma(z)=1+3z overlap",
              F(2, 3)*sigma_overlap == new_energy-old_energy)

        # At positive thresholds only finitely many b can have c_b*r_n>t.
        tails_nonnegative = True
        for threshold in (F(1, 4), F(1), F(3, 2), F(3), F(10)):
            next_tail = sum((p for y, p in next_law.items() if nxt[y] > threshold), F(0))
            product_tail, b = F(0), 1
            while F(3, 2**b)*max(density.values()) > threshold:
                product_tail += F(1, 2**b)*sum(
                    (p for x, p in law.items() if F(3, 2**b)*density[x] > threshold), F(0))
                b += 1
            tails_nonnegative &= next_tail >= product_tail
        check(label+": size-biased tail difference is nonnegative, including strict thresholds",
              tails_nonnegative)


def check_tilt_argument():
    """Independent exact folded law for q_b=3*4^-b and its energy role."""
    tilted = [{0: F(1)}]
    energies = [F(1)]
    for n in range(1, 6):
        N, P = 3**n, 2*3**(n-1)
        nxt = defaultdict(F)
        for b in range(1, P+1):
            weight = F(3*4**(P-b), 4**P-1)
            for x, mass in tilted[-1].items():
                nxt[(1+3*x)*pow(2, -b, N) % N] += weight*mass
        tilted.append(dict(nxt))
        original = law_x(n)
        energy = {y: N*p*p for y, p in original.items()}
        L = sum(energy.values(), F(0))
        energies.append(L)
        ratio_mean = sum((p*(N*original[y])**2/(N*p) for y, p in nxt.items()), F(0))
        check(f"tilt n={n}: full folded law, diagonal domination and ratio expectation",
              sum(nxt.values(), F(0)) == 1 and set(nxt) == set(original)
              and all(N*original[y]**2 >= p for y, p in nxt.items()) and ratio_mean == L)

        check(f"tilt n={n}: doubling and exact first-digit probabilities",
              all(original[2*y % N] == 2*p for y, p in original.items() if y % 3 == 1)
              and tilted[1] == {1: F(1, 5), 2: F(4, 5)}
              and all(sum(mass for y, mass in energy.items() if y % 3 == r) == L*p
                      for r, p in tilted[1].items()))
        projection_ok = True
        for m in range(1, n+1):
            projected = defaultdict(F)
            for y, mass in energy.items():
                projected[y % 3**m] += mass
            retained = energies[n-m+1]
            residual = {y: projected[y]-retained*tilted[m].get(y, F(0))
                        for y in range(3**m)}
            tv = sum((abs(projected[y]/L-tilted[m].get(y, F(0)))
                      for y in range(3**m)), F(0))/2
            projection_ok &= (all(value >= 0 for value in residual.values())
                              and sum(residual.values(), F(0)) == L-retained
                              and tv <= 1-retained/L)
        check(f"tilt n={n}: nonnegative remainder and TV at most 1-L_(n-m+1)/L_n",
              projection_ok)

        codes, decoded, reversed_ok = set(), True, True
        words = list(product(range(1, 7), repeat=n))
        for word in words:
            s, y, lo, _ = word_tile(word)
            J = int(lo*2**s)
            K = J//N
            codes.add((y, s, K))
            recovered_J = N*K+(pow(2, s, N)*y % N)
            tail, remaining = [], recovered_J
            for depth in range(n, 1, -1):
                even = remaining-3**(depth-1)
                a = (even & -even).bit_length()-1
                tail.append(a)
                remaining = even//2**a
            recovered = (s-sum(tail), *reversed(tail))
            decoded &= remaining == 1 and recovered == word
            reverse_sum, factor = F(1, 3), F(1)
            for a in reversed(word[1:]):
                factor *= F(2**a, 3)
                reverse_sum += factor/3
            reversed_ok &= reverse_sum == F(J, N)
        check(f"tilt n={n}: residue, height and quotient recover every tested word",
              len(codes) == len(words) and decoded)
        check(f"tilt n={n}: reversed numerator perpetuity is exact", reversed_ok)

    check("tilt: rational envelopes prove the uniform square-root quotient moment bound 30",
          F(17, 10)**2 < 3 and F(7, 5)**2 < 2
          and 3/(F(17, 10)*(2*F(7, 5)-1)) == F(50, 51)
          and F(10, 17)/(1-F(50, 51)) == 30)

    def v2(value):
        value = F(value)
        a, b = abs(value.numerator), value.denominator
        return (a & -a).bit_length()-(b & -b).bit_length()

    transition_ok, symmetry_ok, nonempty = True, True, 0
    for delta in range(-4, 5):
        for k in range(-7, 8):
            if k == 0:
                continue
            c = F(k)*F(2)**min(0, delta)
            symmetry_ok &= v2(-F(2)**(-delta)*c) >= min(0, -delta)
            for b, bp in product(range(1, 7), repeat=2):
                dp = delta-b+bp
                numerator = c*2**bp+F(2)**dp-1
                if numerator.numerator % 3:
                    continue
                cp = numerator/3
                nonempty += 1
                transition_ok &= (cp != 0 and cp.denominator & (cp.denominator-1) == 0
                                  and v2(cp) >= min(0, dp))
                if cp:
                    transition_ok &= v2(cp) == min(0, dp) if dp else v2(cp) >= 1
    check("transfer: every tested valid dyadic transition avoids zero translation",
          nonempty > 0 and transition_ok)
    check("transfer: affine correlation symmetry preserves the invariant state set", symmetry_ok)
    check("transfer: odometer start states lie in the nonzero invariant set",
          all(v2(F(4**j-1, 3)) == 0 for j in range(1, 33)))

    for theta in (3, 4):
        laws, masses = [{0: F(1)}], [F(1)]
        eigenvalue = F(3**(theta-1), 2**theta-1)
        for n in range(1, 4):
            N, P, base = 3**n, 2*3**(n-1), 2**theta
            nxt = defaultdict(F)
            for b in range(1, P+1):
                weight = F((base-1)*base**(P-b), base**P-1)
                for x, mass in laws[-1].items():
                    nxt[(1+3*x)*pow(2, -b, N) % N] += weight*mass
            laws.append(dict(nxt))
            original = law_x(n)
            energy = {y: N**(theta-1)*p**theta/eigenvalue**n for y, p in original.items()}
            total = sum(energy.values(), F(0))
            masses.append(total)
            ratio_mean = sum((p*(N*original[y])**theta/(eigenvalue**n*N*p)
                              for y, p in nxt.items()), F(0))
            projected_ok = True
            for m in range(1, n+1):
                projected = defaultdict(F)
                for y, mass in energy.items():
                    projected[y % 3**m] += mass
                residual = {y: projected[y]-masses[n-m]*laws[m].get(y, F(0))
                            for y in range(3**m)}
                tv = sum((abs(projected[y]/total-laws[m].get(y, F(0)))
                          for y in range(3**m)), F(0))
                projected_ok &= (all(value >= 0 for value in residual.values())
                                 and sum(residual.values(), F(0)) == total-masses[n-m]
                                 and tv <= 2*(1-masses[n-m]/total))
            check(f"tilt theta={theta}, n={n}: folded law, power diagonal and coarse energy",
                  sum(nxt.values(), F(0)) == 1
                  and all(energy[y] >= p for y, p in nxt.items())
                  and ratio_mean == total and total >= masses[-2] and projected_ok)


def check_operator_argument():
    """Transfer arbitrary signed step functions, folding the entire alphabet."""
    def transfer(values):
        N, P = 3*len(values), 2*len(values)
        out = [F(0) for _ in range(N)]
        for b in range(1, P+1):
            coefficient = 3*F(2**(P-b), 2**P-1)
            inverse = pow(2, -b, N)
            for x, value in enumerate(values):
                out[(1+3*x)*inverse % N] += coefficient*value
        return out

    def norm_power(values, p):
        return sum((abs(value)**p for value in values), F(0))/len(values)

    def lift(values, size):
        assert size % len(values) == 0
        return [values[y % len(values)] for y in range(size)]

    densities = [[F(1)]]
    energies = [F(1)]
    differences = [None]
    increments = [F(0)]
    for n in range(1, 6):
        values = transfer(densities[-1])
        N, law = 3**n, law_x(n)
        difference = [value-old for value, old in zip(values, lift(densities[-1], N))]
        energy = norm_power(values, 2)
        densities.append(values)
        energies.append(energy)
        differences.append(difference)
        increments.append(energy-energies[-2])
        check(f"operator n={n}: full transfer equals the independently folded law",
              values == [N*law.get(y, F(0)) for y in range(N)]
              and sum(values, F(0))/N == 1)
        check(f"operator n={n}: orthogonal martingale difference and increment transport",
              all(sum((difference[y] for y in range(x, N, N//3)), F(0)) == 0
                  for x in range(N//3))
              and norm_power(difference, 2) == increments[-1]
              and (n == 1 or transfer(differences[-2]) == difference))

    for depth in (1, 2):
        N = 3**depth
        samples = [
            [F(1) for _ in range(N)],
            [F((5*x+1) % 7-3, 2) for x in range(N)],
            [F(x == 0) for x in range(N)],
        ]
        outputs = [list(values) for values in samples]
        for n in range(1, 4):
            outputs = [transfer(values) for values in outputs]
            powers_ok, mass_ok = True, True
            for values, out in zip(samples, outputs):
                mass_ok &= sum(out, F(0))/len(out) == sum(values, F(0))/len(values)
                for p in (1, 2, 3, 4):
                    powers_ok &= norm_power(out, p) <= norm_power(densities[n], p)*norm_power(values, p)
                powers_ok &= max(map(abs, out)) <= max(densities[n])*max(map(abs, values))
            check(f"operator depth={depth}, n={n}: signed Lp bounds, mass and norm attainment",
                  powers_ok and mass_ok and outputs[0] == lift(densities[n], len(outputs[0])))

    for n in range(1, len(energies)):
        reciprocal_sum = sum((1/energy for energy in energies[:n]), F(0))
        check(f"operator n={n}: transported increment bound and reciprocal sum",
              all(increments[n] <= energies[n-k]*increments[k] for k in range(1, n+1))
              and increments[n]*reciprocal_sum <= energies[n]-1)
        check(f"operator n={n}: moment submultiplicativity and coarse energy ratio bound",
              all(norm_power(densities[n], p)
                  <= norm_power(densities[k], p)*norm_power(densities[n-k], p)
                  for p in (1, 2, 3, 4) for k in range(n+1))
              and all(1-energies[n-m]/energies[n]
                      <= F(m)/sum((1/energy for energy in energies[:n-m+1]), F(0))
                      for m in range(1, n+1)))


def check_quotient_argument():
    """Quotient grouping and entropy envelopes, independent finite word sums."""
    for n in range(1, 5):
        N = 3**n
        groups = defaultdict(list)
        for word in product(range(1, 7), repeat=n):
            height, residue, real_value, _ = word_tile(word)
            J = int(real_value*2**height)
            groups[residue, J//N].append(height)

        entropy_ok = True
        for heights in groups.values():
            least = min(heights)
            Z = sum((F(1, 4**(h-least)) for h in heights), F(0))
            tilted_mass = sum((F(3**n, 4**h) for h in heights), F(0))
            excess_mean = sum((F(3**n*(h-least), 4**h) for h in heights), F(0))/tilted_mass
            entropy_ok &= (len(heights) == len(set(heights)) and 1 <= Z <= F(4, 3)
                           and tilted_mass == F(3**n, 4**least)*Z and excess_mean <= F(4, 9))
        check(f"quotient n={n}: unique heights and exact conditional-entropy envelopes",
              entropy_ok and any(len(heights) > 1 for heights in groups.values()))

        moment_ok = True
        for p in (2, 3, 4):
            eigenvalue = F(3**(p-1), 2**p-1)
            pieces = defaultdict(dict)
            tilted = defaultdict(dict)
            for (y, K), heights in groups.items():
                original_mass = sum((F(1, 2**h) for h in heights), F(0))
                diagonal_mass = sum((F(1, 2**(p*h)) for h in heights), F(0))
                pieces[y][K] = N*original_mass
                tilted[y][K] = N*(2**p-1)**n*diagonal_mass
                moment_ok &= (original_mass <= F(2, 2**min(heights))
                              and pieces[y][K]**p <= (2**p-1)*eigenvalue**n*tilted[y][K])
            for y, components in pieces.items():
                # Finite-support Holder at beta=p-1, so every quantity is rational.
                S = sum((F(1, 1+K) for K in components), F(0))
                weighted = sum(((1+K)**(p-1)*tilted[y][K] for K in components), F(0))
                moment_ok &= sum(components.values(), F(0))**p <= (2**p-1)*eigenvalue**n*S**(p-1)*weighted
            moment_ok &= sum((sum(v.values(), F(0)) for v in tilted.values()), F(0))/N == (1-F(1, 2**(6*p)))**n
            if p == 2:
                same_quotient_energy = sum((value**2 for values in pieces.values()
                                           for value in values.values()), F(0))/N
                moment_ok &= same_quotient_energy <= 3*(1-F(1, 4**6))**n <= 3
        check(f"quotient n={n}: geometric power bound, known truncated mass and weighted Holder",
              moment_ok)

    for p in (3, 4):
        # beta=p-3/4. These rational fourth-power comparisons certify m_p(beta)<1.
        beta = F(p)-F(3, 4)
        denominator_lower = 3**(p-1)*F(13, 10)*(F(5, 3)-1)
        moment_upper = F(2**p-1)/denominator_lower
        root_upper = F(39, 40)
        check(f"quotient p={p}: supercritical moment window and uniform Minkowski envelope",
              p-1 < beta < p and F(13, 10)**4 < 3 and F(5, 3)**4 < 8
              and moment_upper < 1 and moment_upper**4 < root_upper**(4*p-3)
              and 1/(3*(1-root_upper)) == F(40, 3))


def check_endpoint_argument():
    """Full-alphabet power remainders and the finite Abel comparison."""
    accumulated = {p: F(0) for p in (3, 4)}
    energies = [F(1)]
    for n in range(4):
        N, final_N, P = 3**n, 3**(n+1), 2*3**n
        density = {x: N*mass for x, mass in law_x(n).items()}
        nxt = {y: final_N*mass for y, mass in law_x(n+1).items()}
        new_energy = sum((value**2 for value in nxt.values()), F(0))/final_N
        energies.append(new_energy)
        remainders, endpoint_ok = {}, True
        for p in (2, 3, 4):
            diagonal, base = defaultdict(F), 2**p
            for b in range(1, P+1):
                coefficient_power = 3**p*F(base**(P-b), base**P-1)
                for x, value in density.items():
                    y = (1+3*x)*pow(2, -b, final_N) % final_N
                    diagonal[y] += coefficient_power*value**p
            remainder = {y: nxt.get(y, F(0))**p-diagonal[y] for y in range(final_N)}
            remainders[p] = remainder
            integral = sum(remainder.values(), F(0))/final_N
            eigenvalue = F(3**(p-1), 2**p-1)
            old_moment = sum((value**p for value in density.values()), F(0))/N
            new_moment = sum((value**p for value in nxt.values()), F(0))/final_N
            endpoint_ok &= all(value >= 0 for value in remainder.values())
            endpoint_ok &= integral == new_moment-eigenvalue*old_moment
            if p == 2:
                endpoint_ok &= integral == energies[-1]-energies[-2]
                continue
            delta, t = p-2, 1/eigenvalue
            endpoint_ok &= all(remainder[y]+F(delta, 2) >= remainders[2][y]
                               for y in range(final_N))
            accumulated[p] += t**(n+1)*integral
            critical_abel = ((1-t)*sum((L*t**k for k, L in enumerate(energies[:-1])), F(0))
                             +energies[-1]*t**(n+1))
            error = F(delta, 2)*sum((t**k for k in range(1, n+2)), F(0))
            endpoint_ok &= (1+accumulated[p] == t**(n+1)*new_moment
                            and 1+accumulated[p] >= critical_abel-error)
        check(f"endpoint n={n}: exact power remainders, telescoping and Abel lower bound",
              endpoint_ok)


def check_truncation_argument():
    """Convex truncation and cutoff bounds, with exact infinite-alphabet tails."""
    def psi(value, threshold):
        return value**2-max(value-threshold, F(0))**2

    def geometric_psi(value, ratio, threshold):
        # Sum Psi_T(value*ratio**k), with a quadratic geometric tail.
        total = F(0)
        while value > threshold:
            total += psi(value, threshold)
            value *= ratio
        return total+value**2/(1-ratio**2)

    thresholds = tuple(F(t, 4) for t in (1, 2, 4, 8, 16, 32))
    for n in range(4):
        N, final_N, P = 3**n, 3**(n+1), 2*3**n
        density = {x: N*mass for x, mass in law_x(n).items()}
        nxt = {y: final_N*mass for y, mass in law_x(n+1).items()}
        energy = sum((value**2 for value in density.values()), F(0))/N
        new_energy = sum((value**2 for value in nxt.values()), F(0))/final_N
        quadratic = defaultdict(F)
        for b in range(1, P+1):
            coefficient = 9*F(4**(P-b), 4**P-1)
            for x, value in density.items():
                y = (1+3*x)*pow(2, -b, final_N) % final_N
                quadratic[y] += coefficient*value**2

        previous = [F(0)]*final_N
        renewal_ok, jensen_ok, cutoff_ok = True, True, True
        for T in thresholds:
            diagonal = defaultdict(F)
            for b in range(1, P+1):
                for x, value in density.items():
                    y = (1+3*x)*pow(2, -b, final_N) % final_N
                    diagonal[y] += geometric_psi(F(3, 2**b)*value, F(1, 2**P), T)

            # Independently sum just the finitely many nonquadratic branches.
            correction, b = defaultdict(F), 1
            while F(3, 2**b)*max(density.values()) > T:
                for x, value in density.items():
                    y = (1+3*x)*pow(2, -b, final_N) % final_N
                    correction[y] += max(F(3, 2**b)*value-T, F(0))**2
                b += 1
            remainder = []
            for y in range(final_N):
                value = nxt.get(y, F(0))
                D2 = value**2-quadratic[y]
                DT = psi(value, T)-diagonal[y]
                renewal_ok &= (previous[y] <= DT <= D2
                               and DT == D2-max(value-T, F(0))**2+correction[y])
                remainder.append(DT)
            Vn = sum((psi(v, T) for v in density.values()), F(0))/N
            Vnext = sum((psi(v, T) for v in nxt.values()), F(0))/final_N
            G = sum(remainder, F(0))/final_N
            renewal_ok &= (0 <= G <= new_energy-energy
                           and Vnext == G+sum(diagonal.values(), F(0))/final_N)
            previous = remainder

            for x in range(N):
                children = [nxt.get(x+j*N, F(0)) for j in range(3)]
                value = density.get(x, F(0))
                jensen_ok &= (sum(children, F(0))/3 == value
                              and psi(value, T) <= sum((psi(v, T) for v in children), F(0))/3)
            jensen_ok &= Vn <= Vnext
            for p in (3, 4):
                Mp = sum((value**p for value in density.values()), F(0))/N
                cutoff_ok &= all(max(value-T, F(0))**2 <= T**(2-p)*value**p
                                 for value in density.values())
                cutoff_ok &= energy <= Vnext+T**(2-p)*Mp
                tail = sum((value**2 for value in density.values() if value > T), F(0))/N
                cutoff_ok &= tail <= T**(2-p)*Mp
        check(f"truncation n={n}: full-alphabet remainder, monotonicity and quadratic limit",
              renewal_ok and sum(previous, F(0))/final_N == new_energy-energy)
        check(f"truncation n={n}: conditional projection and convex Jensen inequality", jensen_ok)
        check(f"truncation n={n}: supercritical cutoff bounds on lost collision energy", cutoff_ok)


def check_profile_argument():
    """Exact transport averages and density-ratio bounds for the profile proof."""
    def lift(values, size):
        return [values[y % len(values)] for y in range(size)]

    def project(values, size):
        out = [F(0)]*size
        for y, value in enumerate(values):
            out[y % size] += value*F(size, len(values))
        return out

    def tv(values):
        return sum(map(abs, values), F(0))/len(values)

    def transport(values):
        N, final_N, P = len(values), 3*len(values), 2*len(values)
        out = [F(0)]*final_N
        for b in range(1, P+1):
            coefficient = 9*F(4**(P-b), 4**P-1)
            inverse = pow(2, -b, final_N)
            for x, value in enumerate(values):
                out[(1+3*x)*inverse % final_N] += coefficient*value
        return out

    densities, tilted, injections = [], [[F(1)]], []
    for n in range(5):
        law = law_x(n)
        densities.append([3**n*law.get(y, F(0)) for y in range(3**n)])
        if n:
            tilted.append(transport(tilted[-1]))
            diagonal = transport([value**2 for value in densities[n-1]])
            injections.append([value**2-diag for value, diag in zip(densities[n], diagonal)])

    source = injections[0]
    source_mass = sum(source, F(0))/len(source)
    beta = [value/source_mass for value in source]
    source_iterates, beta_iterates = [source], [beta]
    for _ in range(3):
        source_iterates.append(transport(source_iterates[-1]))
        beta_iterates.append(transport(beta_iterates[-1]))
    averages = {n: [sum((lift(values, 3**n)[y] for values in beta_iterates[:n]), F(0))/n
                    for y in range(3**n)] for n in range(1, 5)}

    for n in range(1, 5):
        N = 3**n
        energy = [value**2 for value in densities[n]]
        reconstructed = tilted[n].copy()
        error_bound = F(1)
        for k in range(n):
            error_bound += tv([value-ref for value, ref in
                               zip(injections[k], lift(source, len(injections[k])))])
            contribution = injections[k]
            for _ in range(n-1-k):
                contribution = transport(contribution)
            reconstructed = [a+b for a, b in zip(reconstructed, contribution)]
        stationary_sum = [sum((lift(values, N)[y] for values in source_iterates[:n]), F(0))
                          for y in range(N)]
        check(f"profile n={n}: positive injection decomposition and total-variation telescoping",
              all(value >= 0 for values in injections[:n] for value in values)
              and reconstructed == energy
              and tv([a-b for a, b in zip(energy, stationary_sum)]) <= error_bound)

        projection_ok = True
        for m in range(1, n+1):
            actual = project(averages[n], 3**m)
            expected = [(1-F(m, n))*s+F(m, n)*v for s, v in zip(tilted[m], averages[m])]
            projection_ok &= (actual == expected
                              and tv([v-s for v, s in zip(actual, tilted[m])]) <= F(2*m, n))
        check(f"profile n={n}: exact uniform-age mixture at every residue depth", projection_ok)

        ratio_ok = True
        for j in range(n+1):
            rj, sj = lift(densities[j], N), lift(tilted[j], N)
            ratio_ok &= sum((s*value/old for value, old, s in zip(densities[n], rj, sj)
                             if old), F(0))/N == 1
            if j == n:
                continue
            transported_beta = lift(beta_iterates[j], N)
            for threshold in (F(2), F(3), F(5)):
                tail_mass = sum((mass for value, old, mass in
                                 zip(densities[n], rj, transported_beta)
                                 if value > threshold*old), F(0))/N
                ratio_ok &= tail_mass <= max(beta)/threshold
        check(f"profile n={n}: density-ratio mean one and bounded-source tail bound", ratio_ok)


def main():
    alphabet = 6
    for n in range(1, 5):
        modulus = 3**n
        marginal, first, per_height, intervals = (
            defaultdict(F), defaultdict(F), defaultdict(F), defaultdict(list)
        )
        for word in product(range(1, alphabet+1), repeat=n):
            s, y, lo, hi = word_tile(word)
            marginal[y] += hi-lo
            first[s] += (hi*hi-lo*lo)/(2*modulus)
            per_height[s, y] += hi-lo
            intervals[s, y].append((lo, hi))

        p = truncated_law(n, alphabet)
        check(f"n={n}: tile marginal equals independent residue recursion",
              dict(marginal) == {y: modulus*mass for y, mass in p.items()})
        check(f"n={n}: heightwise intervals disjoint, including endpoints",
              all(all(a[1] <= b[0] for a, b in zip(v, v[1:]))
                  for v in (sorted(v) for v in intervals.values())))
        check(f"n={n}: size-biased first moment at every total height",
              dict(first) == first_moment_by_height(n, alphabet))

        z, q = 1-F(1, 2**alphabet), 1-F(1, 4**alphabet)
        expected = sum((q**i*z**(n-i)/3 for i in range(1, n+1)), F(0))+q**n/2
        check(f"n={n}: full first-moment sum and truncated normalization",
              sum(first.values()) == expected
              and sum(p.values()) == z**n
              and expected <= F(n, 3)+F(1, 2))

        # For s <= n+alphabet-1, every possible word is inside this alphabet.
        cdf_difference, closed = F(0), {}
        for s in range(n, n+alphabet):
            ps = F(comb(s-1, n-1), 2**s)
            qs = F(comb(s-1, n-1)*3**n, 4**s)
            cdf_difference += qs-ps
            closed[s] = qs-ps/2+cdf_difference/2
        check(f"n={n}: full-alphabet height moment has the stated closed form",
              all(first[s] == value <= F(5, 4) for s, value in closed.items()))

        # Check the interval packing inequality at each residue and fixed height.
        check(f"n={n}: interval packing first-moment inequality in each fibre",
              all(per_height[s, y]**2 <= sum((hi*hi-lo*lo for lo, hi in v), F(0))
                  for (s, y), v in intervals.items()))

        # Integrate first, then use the number of possible heights as B.
        collision = modulus*sum((mass*mass for mass in p.values()), F(0))
        check(f"n={n}: coarse packing bound for the full truncated law",
              collision <= 2*(n*(alphabet-1)+1)*sum(first.values()))

    a, b = word_tile((7, 1)), word_tile((5, 8))
    check("different-height overlap witness is exact",
          a[1] == b[1] == 8 and a[0] != b[0]
          and a[2:] == (F(5, 256), F(14, 256))
          and b[2:] == (F(259, 8192), F(268, 8192))
          and max(a[2], b[2]) < min(a[3], b[3]))

    # Rational bounds for the logarithms in the packing estimate.
    # ln(27/16) > 2*(27/16-1)/(27/16+1) = 22/43 > 1/2;
    # exp(7/10) > 1 + 7/10 + (7/10)^2/2 + (7/10)^3/6 > 2.
    c_upper = 3*(2+8*4**2*F(7, 10)**2+2*4**2)
    check("rational constant envelopes imply C_* < 300 and final factor < 3100",
          F(22, 43) > F(1, 2)
          and 1+F(7, 10)+F(7, 10)**2/2+F(7, 10)**3/6 > 2
          and c_upper < 300 < 18**2
          and 2 < F(17, 12)**2
          and 5*18*34 < 3100)

    check_tail_argument()

    print(f"\n{sum(CHECKS)}/{len(CHECKS)} checks passed.")
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    raise SystemExit(main())
