"""Chain arithmetic for special 3-smooth representations of level k.

Coordinates from Section 2 of the manuscript: d = 2^{e_k} E, E = sum_{j<=k} 3^j 2^{-e_j},
0 = e_0 < e_1 < ... < e_k,  o = ceil(log2 E),  beta = e_k + o,  delta = 2^beta - d.
Truncations:  delta_m = 2^{e_m + o} - sum_{j<=m} 3^j 2^{e_m - e_j},
              delta_m = 2^{g_m} delta_{m-1} - 3^m,   g_m = e_m - e_{m-1},
              delta_0 = 2^o - 1,  delta_k = delta.
"""
import math

def d_of(e):
    """d, o, beta, delta from the gap partial sums e = (e_1<...<e_k) (e_0 = 0)."""
    if not e or e[0] < 1 or any(a >= b for a, b in zip(e, e[1:])):
        raise ValueError("positive level and strictly increasing positive exponents required")
    k = len(e); E = (0,) + tuple(e)
    D = sum(3**j << (E[k] - E[j]) for j in range(k + 1))
    o = (D - 1).bit_length() - E[k]
    while (1 << (E[k] + o)) < D: o += 1
    while (1 << (E[k] + o - 1)) >= D: o -= 1
    return D, o, E[k] + o, (1 << (E[k] + o)) - D

def chain(o, gs):
    """delta_0..delta_k from o and the gaps. None if some delta_m <= 0."""
    z = (1 << o) - 1; out = [z]
    for m, g in enumerate(gs, 1):
        z = (z << g) - 3**m
        if z <= 0: return None
        out.append(z)
    return out

def backward_data(delta, k):
    """(o, gaps, beta) when delta is the distance to the NEXT power, else None."""
    if k < 1 or delta < 1 or delta % 2 == 0:
        raise ValueError("positive level and positive odd delta required")
    z = delta
    gaps = []
    for m in range(k, 0, -1):
        t = z + 3**m
        g = (t & -t).bit_length() - 1
        gaps.append(g)
        z = t >> g
    if z & (z + 1):
        return None
    o = (z + 1).bit_length() - 1
    beta = sum(gaps) + o
    if delta >= 1 << (beta - 1):
        return None
    return o, tuple(reversed(gaps)), beta


def backward(delta, k):
    """o for a level-k next-power distance delta, else None (see backward_data)."""
    result = backward_data(delta, k)
    return None if result is None else result[0]

def log2int(n):
    """log2 of a positive int, ~1e-16 relative, no float overflow."""
    b = n.bit_length()
    if b <= 53: return math.log2(n)
    return b - 53 + math.log2(n >> (b - 53))

def logR(o, gs):
    c = chain(o, gs)
    return sum(gs) + o - log2int(c[-1])
