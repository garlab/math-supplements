"""Conservative three-state lower certificate with controls 0, 1, 2.

States encode u=delta_(m-1)/3^(m-1): normal 0<u<=3, large 3<u<=6,
and larger 6<u<=12. Allowed controls are respectively (0,1,2), (1,2),
and (2,). These imply a positive integer next exponent gap. Controls 0,1
return to the normal state; control 2 selects a large state using x versus
log2(8/7). Section 6 of the manuscript proves the bound at every level.

Only build_ops uses transcendental functions, enclosed by Arb at 200 bits.
Subsequent operations use exact minima/maxima and downward-rounded additions.
Saved potentials are integer arrays divided by 4096, hence exact data.
"""

if not __debug__:
    raise SystemExit("Verification requires assertions; do not use Python -O or -OO.")

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from flint import arb, ctx

from certificate_grid import build_ops as two_control_ops
from certificate_grid import decimal_bound, hi, lo, rmin, sparse


def arc_op(gain, lower, upper, N):
    """Same outward cyclic-arc construction as the existing verifier."""
    A, B = lower[:-1], upper[1:]
    bad = ~np.isfinite(A) | ~np.isfinite(B)
    A = np.where(bad, 0.0, A)
    B = np.where(bad, 0.0, B)
    fa = A - np.floor(A)
    fb = fa + (B-A)
    i0 = np.floor((fa-1e-11)*N).astype(np.int64)
    i1 = np.floor((fb+1e-11)*N).astype(np.int64)
    length = i1-i0+1
    full = bad | (length >= N)
    a0 = i0 % N
    a1 = a0 + np.minimum(length, N)-1
    return gain[:-1], full, a0, a1


def build_ops(N, log=lambda message: None):
    if N < 1 or N > 2**30 or N & (N-1):
        raise ValueError('N must be a power of two in [1, 2^30]')
    ctx.prec = 200
    log('Building Arb enclosures for controls 0 and 1.')
    ops = two_control_ops(N)
    log('Building Arb enclosures for control 2 and the state threshold.')
    L2 = arb(2).log()
    L3 = arb(3).log()/L2
    gain = np.empty(N+1)
    lower = np.empty(N+1)
    upper = np.empty(N+1)
    for j in range(N+1):
        x = arb(j)/N
        phi = -(1-arb(2)**(x-3)).log()/L2
        h = L3+x+phi
        gain[j], lower[j], upper[j] = lo(phi), lo(h), hi(h)
    ops.append(arc_op(gain, lower, upper, N))
    threshold = (arb(8)/7).log()/L2
    left = np.arange(N, dtype=np.float64)/N
    right = (np.arange(N, dtype=np.float64)+1)/N
    # 0 means use both destination states, giving an outer enclosure.
    destination = np.where(right < lo(threshold), 2,
                           np.where(left >= hi(threshold), 1, 0)).astype(np.int8)
    # Controls 1 and 2 have h' <= 2 and 4/3. The documented guards add
    # less than 0.03 cell at N<=2^30, so their non-full arcs meet <=4 cells.
    for _, full, a0, a1 in ops[1:]:
        assert np.all((a1-a0+1)[~full] <= 4)
    return ops, destination


def interval_min(values, op, N, table=None):
    """Conservative minimum over the closed outer arc in op."""
    _, full, a0, a1 = op
    length = a1-a0+1
    if np.all(length[~full] <= 4):
        answer = values[a0].copy()
        for offset in range(1, 4):
            candidate = values[(a0+offset) % N]
            answer = np.where(length > offset, np.minimum(answer, candidate), answer)
    else:
        if table is None:
            table = sparse(values)
        answer = rmin(table, a0, np.minimum(a1, N-1))
        second = rmin(table, np.zeros(N, dtype=np.int64), np.clip(a1-N, 0, N-1))
        answer = np.where(a1 >= N, np.minimum(answer, second), answer)
    return np.where(full, values.min(), answer)


def apply_once(s, ops, destination):
    N = s.shape[1]
    first = interval_min(s[0], ops[0], N)
    second = interval_min(s[0], ops[1], N)
    large = interval_min(s[1], ops[2], N)
    larger = interval_min(s[2], ops[2], N)
    third = np.where(destination == 1, large,
                     np.where(destination == 2, larger, np.minimum(large, larger)))
    rewards = [np.nextafter(op[0]+value, -np.inf)
               for op, value in zip(ops, (first, second, third))]
    return np.stack((np.maximum.reduce(rewards),
                     np.maximum(rewards[1], rewards[2]), rewards[2]))


def train(ops, destination, iterations, log=lambda message: None):
    N = len(destination)
    s = np.zeros((3, N))
    for i in range(iterations):
        s = apply_once(s, ops, destination)
        s -= s.mean()
        if (i+1) % 50 == 0:
            log(f'Potential iteration {i+1}/{iterations}.')
    scaled = np.floor(s*4096)
    if np.max(np.abs(scaled)) >= 2**31:
        raise ValueError('potential exceeds int32 storage range')
    return scaled.astype(np.int32)


def combined_bound(potential, results):
    """Combine verified dyadic horizons using their common potential."""
    rates = [(r, c) for r, c, _ in results if (r & (r-1)) == 0]
    slope = rates[-1][1]
    # Each smaller block occurs at most once in the binary remainder.
    loss = sum(r * max(slope-c, 0) for r, c in rates[:-1])
    cells = potential.shape[1]
    initial = ((arb(3).log()/arb(2).log()-1)*cells).floor().unique_fmpz()
    if initial is None:
        raise ArithmeticError("could not isolate the initial potential cell")
    drop = Fraction(int(potential.max())-int(potential[0, int(initial)]), 4096)
    return slope, decimal_bound(drop + loss - 1, 2, upper=True)


def certify(potential, ops, destination, rmax, log=print):
    if potential.dtype != np.int32 or potential.shape != (3, len(destination)):
        raise ValueError('expected a (3,N) int32 potential with denominator 4096')
    S = potential.astype(np.float64)/4096
    oscillation = Fraction(int(potential.max())-int(potential.min()), 4096)
    u = S.copy()
    results = []
    for r in range(1, rmax+1):
        u = apply_once(u, ops, destination)
        if r & (r-1) == 0 or r == rmax:
            difference = np.nextafter(u-S, -np.inf)
            c = float(np.nextafter(difference.min()/r, -np.inf))
            slope = decimal_bound(c, 6)
            # All allowed gains are positive; use zero for leftover steps.
            intercept = decimal_bound(max(slope, 0)*(r-1)+oscillation-1, 2, upper=True)
            results.append((r, slope, intercept))
            log(f'r={r:4d}  c_r >= {float(slope):.6f}  '
                f'log2 R*(k) >= {float(slope):.6f} k - {float(intercept):.2f}')
    log(f'Exact oscillation: {oscillation.numerator}/{oscillation.denominator}.')
    slope, intercept = combined_bound(potential, results)
    log(f'Combined dyadic horizons: log2 R*(k) >= {float(slope):.6f} k '
        f'- ({float(intercept):.2f}) for all k >= 1.')
    return results, oscillation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--N', type=int, default=16384)
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--rmax', type=int, default=256)
    parser.add_argument('--save', type=Path, help='save the exact int32 potential as compressed npz')
    parser.add_argument('--verify', type=Path, help='verify a saved potential without training')
    args = parser.parse_args()
    log = lambda message: print(message, flush=True)
    if args.iterations < 0 or args.rmax < 1:
        parser.error('iterations must be nonnegative and rmax positive')
    if args.verify:
        with np.load(args.verify, allow_pickle=False) as data:
            potential = data['potential']
            assert data['denominator'].item() == 4096
        args.N = potential.shape[1]
    log(f'Richer-control certificate: N={args.N}, rmax={args.rmax}; '
        'all state/cell inequalities, outward arithmetic.')
    ops, destination = build_ops(args.N, log)
    if not args.verify:
        potential = train(ops, destination, args.iterations, log)
        if args.save:
            np.savez_compressed(args.save, potential=potential, denominator=np.int32(4096))
            log(f'Saved exact potential: {args.save}')
    certify(potential, ops, destination, args.rmax, log)


if __name__ == '__main__':
    main()
