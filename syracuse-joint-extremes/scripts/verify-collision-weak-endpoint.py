#!/usr/bin/env python3
"""Check joint crossing geometry and the signed Haar forcing on finite laws."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
from pathlib import Path


def load_checker(filename):
    path = Path(__file__).with_name(filename)
    spec = spec_from_file_location(path.stem, path)
    geom = module_from_spec(spec)
    spec.loader.exec_module(geom)
    return geom


geom = load_checker("verify-collision-carry-entrance.py")


@dataclass(frozen=True)
class Word:
    bits: str
    n: int
    c: Q
    offset: Q
    residue: int


def crossings(barrier, height):
    words = []

    def visit(bits, n, c, offset):
        if c > barrier:
            modulus = 3**n
            residue = offset.numerator * pow(offset.denominator, -1, modulus) % modulus
            assert bits.endswith("1") and c <= 3 * barrier / 2
            assert offset <= len(bits) * barrier / 2
            words.append(Word(bits, n, c, offset, residue))
        elif len(bits) < height:
            visit(bits + "0", n, c / 2, offset)
            visit(bits + "1", n + 1, 3 * c / 2, offset + c / 2)

    visit("", 0, Q(1), Q(0))
    return words


def preimage(word, argument, shift):
    """Depth and residue in the original Haar variable."""
    if argument == 0:
        return word.n, word.residue
    if word.residue % 3 == shift:
        return word.n - 1, (word.residue - shift) // 3
    return None


def compatible(balls):
    if None in balls:
        return False
    n, x = max(balls)
    return all((x - y) % 3**m == 0 for m, y in balls)


def relative(left, right):
    d, z = left
    e, w = right
    return e - d, w - geom.power3(e - d) * z


def check_triple(words, side, shift, barrier, stats):
    args = (0, 1, side)
    height = max(len(w.bits) for w in words)
    span = max(w.n for w in words) - min(w.n for w in words)
    pair_span = max(abs(words[i].n - words[j].n)
                    for i, j in combinations(range(3), 2) if args[i] != args[j])
    assert 2 * pair_span >= span
    padded = [w.bits.ljust(height, "0") for w in words]
    split = next(i for i, (e, f) in enumerate(zip(words[side].bits, words[2].bits), 1)
                 if e != f)
    start = []
    for w, arg in zip(words, args):
        pad = height - len(w.bits)
        d = arg + words[0].n - w.n
        z = 2**height * (w.offset - 3**arg * words[0].offset - shift*arg) / 3**w.n
        assert pad <= 2 * (span + 1) and abs(d) <= span + 1
        assert abs(z) <= 5 * (height + 1) * 2**pad
        start.append((d, z))
    for left, right in combinations(start, 2):
        d, z = relative(left, right)
        assert (z * 3**max(0, -d)).denominator == 1
        stats["negative relative exponents"] += d < 0
    # At q=2,3 the padded-weight identity is rational.
    for q in (2, 3):
        geom_weight = Q(3**((q-1)*words[0].n), 2**(q*height))
        pad = height - len(words[0].bits)
        assert geom_weight * 2**(q*pad) == words[0].c**q / 3**words[0].n
        assert Q(1, 3**words[0].n) <= geom_weight * 2**(q*pad) / barrier**q
    states = start
    for time, bits in enumerate(zip(*(reversed(word) for word in padded))):
        e = int(bits[0])
        if time == height - split:
            assert relative(states[side], states[2]) in ((1, -1), (-1, Q(1, 3)))
            assert min(d for d, z in states) >= -split
        if time <= height - split:
            assert len(set(states)) == 3
        else:
            assert states[side] == states[2]
        steps = [geom.cleared_step(state, e) for state in states]
        assert tuple(partner for _, partner in steps) == tuple(map(int, bits))
        states = [child for child, partner in steps]
        stats["binary steps"] += 1
    assert states == [(arg, Q(-shift*arg)) for arg in args]
    stats["triples on side " + str(side)] += 1
    stats["inner padding"] += any(len(word.bits) < height for word in words)
    stats["splits after the first bit"] += split > 1
    return tuple(start), tuple((w.n, len(w.bits)) for w in words), padded[0]


def delayed_crossings(words, shift, barrier, stats):
    for left in words:
        for right in words:
            if left.n == right.n or not compatible((preimage(left, 0, shift), preimage(right, 1, shift))):
                continue
            early, late = sorted((left, right), key=lambda w: w.n)
            position = [i + 1 for i, e in enumerate(late.bits) if e == "1"][early.n - 1]
            h = barrier / Q(3**early.n, 2**position)
            tail = late.bits[position:]
            assert h >= 1 and tail.count("1") == late.n - early.n
            c = Q(1)
            for bit in tail:
                assert c <= h
                c *= Q(3 if bit == "1" else 1, 2)
            tilted = Q(3**tail.count("1"), 4**len(tail))
            assert c > h and Q(1, 3**tail.count("1")) == tilted / c**2 < tilted / h**2
            stats["delayed pairs"] += 1


def geometry_checks(shift):
    theta, inflation = Q(19999, 20000), Q(2501, 2500)
    assert Q(99356930, 10**8) + inflation / 1000 < theta
    assert Q(117675631, 536870912) > Q(1, 5)
    # gamma < 19/20 iff 20 sqrt(3) + 19 < 38 sqrt(2).
    assert 760**2 * 3 < (2 * 38**2 - 3 * 20**2 - 19**2)**2
    assert 32 / theta < Q(5, 2)**4  # e > 5/2
    assert Q(24, 10**6) < (1 - theta) / 2
    stats = Counter()
    for barrier in (Q(1), Q(5, 4), Q(3, 2), Q(2), Q(3)):
        words = crossings(barrier, 14 if shift == 1 else 13)
        delayed_crossings(words, shift, barrier, stats)
        for side in (0, 1):
            encodings = set()
            for a, b in combinations(words, 2):
                duplicate_balls = (preimage(a, side, shift), preimage(b, side, shift))
                if not compatible(duplicate_balls):
                    continue
                for other in words:
                    if not compatible((*duplicate_balls, preimage(other, 1-side, shift))):
                        continue
                    for first, third in ((a, b), (b, a)):
                        triple = (other, first, third) if side else (first, other, third)
                        key = check_triple(triple, side, shift, barrier, stats)
                        assert key not in encodings
                        encodings.add(key)
    assert all(stats[name] for name in ("triples on side 0", "triples on side 1",
               "delayed pairs", "inner padding", "splits after the first bit",
               "negative relative exponents"))
    return stats


def check_forcing_cell(a, b, local, x, y, stats):
    """Integrate all constant-multiplicity layers at model exponent q=3."""
    D, P = min(a, b), a*b
    W, low = min(a/x, b/y), min(x, y)
    assert D/max(x, y) <= W <= D/low
    copies = []
    for A, B in local:
        assert 0 < A <= a and 0 < B <= b
        d, weight, w = min(A, B), A*B/P, min(A/x, B/y)
        assert weight*W <= w <= W and w <= d/low
        copies.append((d, weight, w))
    residual = 1 - sum(weight for d, weight, w in copies)
    assert residual >= 0
    gain = P*(residual*D + sum(weight*(D-d) for d, weight, w in copies))
    excess = sum((1-weight)*d**3 for d, weight, w in copies)
    phi = residual + sum(weight*(1-weight) for d, weight, w in copies)
    assert phi == 1 - sum(weight*weight for d, weight, w in copies)
    assert D**3*phi <= 3*gain + excess

    cuts = sorted({Q(0), W, *(w for d, weight, w in copies)})
    signed = absolute = split = Q(0)
    prefix = "" if x == y else "unequal "
    for lo, hi in zip(cuts, cuts[1:]):
        hits = sum(w > lo for d, weight, w in copies)
        layer = 1 - hits
        plus = residual + sum(weight for d, weight, w in copies if w <= lo)
        minus = sum(1-weight for d, weight, w in copies if w > lo)
        assert plus - minus == layer and plus + minus >= abs(layer)
        mass = hi**3 - lo**3
        signed += layer*mass
        absolute += abs(layer)*mass
        split += (plus+minus)*mass
        stats[prefix+"overlap intervals"] += hits > 1
        stats[prefix+"positive intervals"] += hits == 0
        stats[prefix+"threshold intervals"] += 1
    assert signed == W**3 - sum(w**3 for d, weight, w in copies)
    assert split == residual*W**3 + sum(
        weight*(W**3-w**3) + (1-weight)*w**3 for d, weight, w in copies)
    bound = 3*W**3*phi + excess/low**3
    assert absolute <= split <= bound <= (9*gain + 4*excess)/low**3
    if x == y == 1:
        assert absolute <= 3*gain + excess
    return absolute, W**3*phi


def signed_forcing_checks():
    # Synthetic pointwise regression. A small product share can attain W.
    absolute, weighted = check_forcing_cell(
        Q(100), Q(1), [(Q(99), Q(99, 100)), (Q(1), Q(1))], 1, 2, Counter())
    assert absolute == Q(99, 200)**3 and absolute > 4*weighted
    paired = load_checker("verify-collision-paired-defect.py")
    families, _ = paired.first_hit_families()
    stats = Counter()
    for n in range(1, paired.DEPTH + 1):
        density = paired.S.density(n)
        modulus = len(density)
        for shift, family in families.items():
            copies = [[] for _ in density]
            for word, partner in family:
                k = len(word)
                if k > n:
                    continue
                height, numerator = paired.C.word_data(word)
                other_height, other_num = paired.C.word_data(partner)
                assert height == other_height and k == len(partner)
                inverse = pow(2, -height, modulus)
                scale = Q(3**k, 2**height)
                child = paired.S.density(n-k)
                for x, a in enumerate(child):
                    b = child[(3*x+2) % len(child)]
                    if a*b:
                        y = (numerator+3**k*x) * inverse % modulus
                        assert (3*y+shift) % modulus == (
                            other_num + 3**k*(3*x+2)) * inverse % modulus
                        copies[y].append((scale*a, scale*b))
            for y, local in enumerate(copies):
                a, b = density[y], density[(3*y+shift) % modulus]
                if not a*b:
                    assert not local
                    continue
                for x0, y0 in ((1, 1), (1, 2), (2, 1), (3, 5), (5, 3), (11, 1), (1, 11)):
                    check_forcing_cell(a, b, local, x0, y0, stats)
    assert stats["overlap intervals"] and stats["positive intervals"]
    assert stats["unequal overlap intervals"] and stats["unequal positive intervals"]
    return stats


def main():
    for shift in (1, 2):
        counts = geometry_checks(shift)
        print(f"R(y) = 3y+{shift}", dict(sorted(counts.items())))
    print("Signed Haar forcing", dict(sorted(signed_forcing_checks().items())))
    print("PASS exact crossing geometry and signed level-set checks")


if __name__ == "__main__":
    main()
