"""Independent exact-chain and Arb checks for the three-state certificate.

These small checks validate the model and rounding implementation. The saved
large potential is certified separately by richer_controls.py --verify.
"""

if not __debug__:
    raise SystemExit("Verification requires assertions; do not use Python -O or -OO.")

from fractions import Fraction as Q

import numpy as np
from flint import arb, ctx

from richer_controls import apply_once, build_ops, combined_bound

ALLOWED = ((0, 1, 2), (1, 2), (2,))


def state_of(u):
    assert 0 < u <= 12
    return 0 if u <= 3 else 1 if u <= 6 else 2


def floor_log2(value):
    value = Q(value)
    k = value.numerator.bit_length()-value.denominator.bit_length()
    power = Q(2)**k
    return k if value >= power else k-1


def ball(value):
    value = Q(value)
    return arb(value.numerator)/value.denominator


def cell_of_fractional_log(value, N):
    k = floor_log2(value)
    normalized = value/Q(2)**k
    if normalized == 1:
        return 0
    x = ball(normalized).log()/arb(2).log()
    lower = int(float((x*N).lower().floor()))
    upper = int(float((x*N).upper().floor()))
    assert lower == upper and 0 <= lower < N
    return lower


def check_chains():
    # Retain every control word; no floating logarithms enter reconstruction.
    current = [(1, 0, Q(1))]  # delta_0, e_0, product of gains
    total = 0
    for level in range(1, 11):
        following = []
        for delta, height, product in current:
            u = Q(delta, 3**(level-1))
            state = state_of(u)
            ell = floor_log2(3/u)
            assert (ell >= 0) if state == 0 else ell == -state
            for t in ALLOWED[state]:
                gap = ell+1+t
                assert gap >= 1
                target = 2**gap*delta-3**level
                assert target > 0 and target % 2
                u_new = Q(target, 3**level)
                assert u_new <= 7
                if t <= 1:
                    assert state_of(u_new) == 0
                else:
                    assert state_of(u_new) in (1, 2)
                    # x compared to log2(8/7), without transcendental arithmetic.
                    two_to_x = (3/u)/Q(2)**ell
                    assert (u_new <= 6) == (two_to_x >= Q(8, 7))
                gain_ratio = Q(2**gap*delta, target)
                assert gain_ratio > 1
                following.append((target, height+gap, product*gain_ratio))
                assert product*gain_ratio == Q(2**(height+gap), target)
                # o=1 gives a genuine next-power representation at every step.
                assert target < 2**(height+gap)
        current = following
        total += len(current)
    print(f'PASS: {total} exact chain prefixes through depth 10; all positive gaps,')
    print('      state transitions, gain products and next-power inequalities.')


def check_operator():
    ctx.prec = 200
    assert ball(Q(2192962, 1000000))+arb(3).log()/arb(2).log() > ball(Q(37779, 10000))
    N = 64
    ops, destination = build_ops(N)
    rng = np.random.default_rng(20260915)
    potential = rng.integers(-8192, 8193, size=(3, N), dtype=np.int32)
    S = potential.astype(np.float64)/4096
    fast = apply_once(S, ops, destination)
    naive = np.empty_like(fast)
    for source in range(3):
        for cell in range(N):
            values = []
            for t in ALLOWED[source]:
                gain, full, a0, a1 = ops[t]
                indices = range(N) if full[cell] else [i % N for i in range(a0[cell], a1[cell]+1)]
                states = (0,) if t < 2 else ((1, 2) if destination[cell] == 0
                                             else (int(destination[cell]),))
                smallest = min(Q(S[d, j]) for d in states for j in indices)
                values.append(Q(gain[cell])+smallest)
            exact = max(values)
            assert Q(fast[source, cell]) <= exact
            assert exact-Q(fast[source, cell]) < Q(1, 10**12)
            naive[source, cell] = float(exact)
    assert np.max(np.abs(fast-naive)) < 1e-12
    print('PASS: fast cyclic-range operator versus exact Fraction arithmetic on all states/cells.')

    # Check the control-2 interval endpoints and split against independent Arb formulas.
    threshold = ball(Q(8, 7)).log()/arb(2).log()
    for j in range(N):
        if destination[j] == 1:
            assert ball(Q(j, N)) >= threshold
        if destination[j] == 2:
            assert ball(Q(j+1, N)) < threshold
        phi = -(1-arb(2)**(ball(Q(j, N))-3)).log()/arb(2).log()
        assert arb(ops[2][0][j]) < phi
    print('PASS: outward control-2 rewards and conservative threshold classification.')

    # Independent continuous-state evaluations use rational u and integer powers,
    # avoiding the x-space update used to construct the operator.
    checks = 0
    for source, (low, high) in enumerate(((0, 3), (3, 6), (6, 12))):
        for j in range(1, 258):
            u = Q(low) + Q((high-low)*j, 257)
            assert state_of(u) == source
            ell = floor_log2(3/u)
            cell = cell_of_fractional_log(3/u, N)
            actual = []
            for t in ALLOWED[source]:
                gap = ell+1+t
                assert gap >= 1
                u_new = Q(2)**gap*u/3-1
                target_state = state_of(u_new)
                target_cell = cell_of_fractional_log(3/u_new, N)
                phi = ball(1+1/u_new).log()/arb(2).log()
                actual.append(phi+arb(S[target_state, target_cell]))
            assert any(arb(fast[source, cell]) < value for value in actual)
            checks += 1
    print(f'PASS: conservative inequality at {checks} independently evaluated rational u states.')

    # Monotonicity and constant shifts are algebraic properties of the exact
    # operator; compare finite outward implementations with rounding margins.
    shifted = apply_once(S+8, ops, destination)
    assert np.max(np.abs(shifted-(fast+8))) < 1e-12
    raised = S+np.abs(rng.normal(size=S.shape))
    assert np.all(apply_once(raised, ops, destination) >= fast)
    print('PASS: operator monotonicity and translation regression checks.')

    # Enumerate every remainder independently, including a smaller block
    # whose rate beats the leading slope and an unused non-dyadic horizon.
    rates = {1: Q(13, 10), 2: Q(21, 10), 4: Q(7, 4), 8: Q(2), 9: Q(5)}
    slope, intercept = combined_bound(potential, [(r, c, 0) for r, c in rates.items()])
    assert slope == rates[8]
    initial_cell = (3**N).bit_length()-1-N
    drop = Q(int(potential.max())-int(potential[0, initial_cell]), 4096)
    losses = [slope*t-sum(r*rates[r] for r in (1, 2, 4) if r & t) for t in range(8)]
    required = max(losses) + drop - 1
    assert intercept-Q(1, 100) < required <= intercept
    print('PASS: dyadic remainder bound, exact initial cell and upward rounding.')


if __name__ == '__main__':
    check_chains()
    check_operator()
    print('All richer-control model checks passed; large certificates require their saved potential.')
