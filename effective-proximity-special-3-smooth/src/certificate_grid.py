"""Outward grid enclosures and interval minima for the certificate in Section 6."""

from fractions import Fraction

import numpy as np
from flint import arb, ctx

ctx.prec = 200
GUARD = 1e-12

def lo(v):  return float(v.mid()) - float(v.rad()) - GUARD
def hi(v):  return float(v.mid()) + float(v.rad()) + GUARD


def decimal_bound(value, places, upper=False):
    """Exact decimal rounding of a float or Fraction, for printed certificates."""
    value = Fraction(value)
    scale = 10**places
    n = value.numerator * scale
    units = -((-n)//value.denominator) if upper else n//value.denominator
    return Fraction(units, scale)

def bounds(N, controls=(0, 1)):
    """rigorous philo[t][j] and hlo[t][j], hhi[t][j] at the grid points x_j = j/N, j = 0..N."""
    if not 1 <= N <= 2**30 or tuple(controls) != (0, 1):
        raise ValueError("the documented endpoint guards cover 1 <= N <= 2**30 and controls (0, 1)")
    L2 = arb(2).log(); L3 = arb(3).log()/L2
    philo = np.full((len(controls), N+1), -np.inf)
    hlo   = np.full((len(controls), N+1), -np.inf)
    hhi   = np.full((len(controls), N+1),  np.inf)
    for ti, t in enumerate(controls):
        for j in range(N+1):
            x = arb(j)/N
            z = arb(1) - arb(2)**(x - 1 - t)          # 1 - 2^{x-1-t}
            if not (float(z.mid()) - float(z.rad()) > 0):
                philo[ti][j] = np.inf; hlo[ti][j] = np.inf; hhi[ti][j] = np.inf
                continue
            p = -(z.log()/L2)
            h = L3 + x + p
            philo[ti][j] = lo(p); hlo[ti][j] = lo(h); hhi[ti][j] = hi(h)
    return philo, hlo, hhi

def sparse(a):
    st = [a]
    while len(st[-1]) > 1:
        p = 1 << (len(st) - 1)
        if len(st[-1]) <= p: break
        st.append(np.minimum(st[-1][:len(st[-1])-p], st[-1][p:]))
    return st

def rmin(st, i0, i1):
    """min over [i0,i1] inclusive, arrays of indices."""
    L = np.maximum(i1 - i0 + 1, 1)
    k = np.minimum(np.frexp(L)[1] - 1, len(st) - 1)
    out = np.empty(len(i0))
    for kk in range(len(st)):
        m = k == kk
        if not m.any(): continue
        arr = st[kk]; n2 = len(arr)
        out[m] = np.minimum(arr[np.clip(i0[m], 0, n2-1)], arr[np.clip(i1[m] - (1 << kk) + 1, 0, n2-1)])
    return out

def build_ops(N, controls=(0, 1)):
    """The conservative operator as plain arrays: per control, a rigorous LOWER bound G on phi
    at the cell's left endpoint, and the cyclic cell range [a0, a1] covering the image arc.
    The range wraps modulo N when its upper index reaches N."""
    philo, hlo, hhi = bounds(N, controls)
    EPS = 1e-11
    ops = []
    for ti in range(len(controls)):
        A = hlo[ti][:N]; B = hhi[ti][1:N+1]
        bad = ~np.isfinite(A) | ~np.isfinite(B)
        Aq = np.where(bad, 0.0, A); Bq = np.where(bad, 0.0, B)
        fa = Aq - np.floor(Aq); fb = fa + (Bq - Aq)
        i0 = np.floor((fa - EPS)*N).astype(np.int64)
        i1 = np.floor((fb + EPS)*N).astype(np.int64)
        ln = i1 - i0 + 1
        full = bad | (ln >= N)
        a0 = np.mod(i0, N); a1 = a0 + np.minimum(ln, N) - 1
        ops.append((philo[ti][:N], full, a0, a1))
    return ops
