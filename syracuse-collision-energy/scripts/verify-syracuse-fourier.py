#!/usr/bin/env python3
"""Finite regressions for paper/syracuse-collision-energy/syracuse-collision-energy.tex.

Exact rational computations fold the full geometric alphabet at small moduli.
Independent word enumeration checks the stationary recursion. Floating-point
DFTs and full compressed matrices check normalisations and the block formula;
they are not proof certificates for the all-level theorems.

    python3 scripts/verify-syracuse-fourier.py          # exact laws through M=5, matrices m=4..6
    python3 scripts/verify-syracuse-fourier.py --full   # exact critical law at M=6, shells to n=14

Only NumPy and the standard library are needed.
"""

import argparse
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import re

import numpy as np

RESULTS = []

def check(label, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))

def close(a, b, tol=2e-9):
    return np.allclose(a, b, rtol=tol, atol=tol)

def section(title):
    print(f"\n{title}")

@lru_cache(None)
def fold(beta, period):
    return tuple((1-beta)*beta**(a-1)/(1-beta**period)
                 for a in range(1, period+1))

@lru_cache(None)
def law_d(level, beta):
    """Stationarity for X^sharp, folding b modulo ord(2,3^(M-1))."""
    if level == 1:
        return {1: F(1)}
    modulus = 3**level
    period = 2*3**(level-2)
    out = defaultdict(F)
    for b, weight in enumerate(fold(beta, period), 1):
        inv = pow(pow(2, b, modulus), -1, modulus)
        for y, mass in law_d(level-1, beta).items():
            out[(1+3*inv*y) % modulus] += weight*mass
    return dict(out)

@lru_cache(None)
def law_x(level, beta):
    """Independent recursion X=2^-b(1+3X'), with the longer period ord(2,3^n)."""
    if level == 0:
        return {0: F(1)}
    modulus = 3**level
    out = defaultdict(F)
    for b, weight in enumerate(fold(beta, 2*3**(level-1)), 1):
        inv = pow(pow(2, b, modulus), -1, modulus)
        for x, mass in law_x(level-1, beta).items():
            out[inv*(1+3*x) % modulus] += weight*mass
    return dict(out)

def word_law(level, beta):
    """Direct truncated infinite series, without calling either stationary recursion."""
    modulus = 3**level
    periods = [2*3**(level-i-1) for i in range(1, level)]
    out = defaultdict(F)
    for word in product(*(range(1, n+1) for n in periods)):
        mass, total, gap = F(1), 1, 0
        for i, (b, n) in enumerate(zip(word, periods), 1):
            mass *= fold(beta, n)[b-1]
            gap += b
            total += 3**i*pow(pow(2, gap, modulus), -1, modulus)
        out[total % modulus] += mass
    return dict(out)

def collision(level, beta):
    return 3**(level-1)*sum(p*p for p in law_d(level, beta).values())

def twisted(level, beta, delta):
    p = law_d(level, beta)
    mod = 3**level
    scale = pow(2, delta, mod)
    return sum(mass*p.get(y*scale % mod, F(0)) for y, mass in p.items())

def envelope(beta):
    rho = 1/(1-beta)
    return (1+1/(2*rho-1)**2
            +(1/(rho*rho-rho+1)+1/(3*rho*rho-3*rho+1))/2)

def twosided_residue(t, period, residue):
    """Sum of t^|j| over one residue class modulo period, with no prefactor."""
    r = residue % period
    return ((1+t**period) if r == 0 else (t**r+t**(period-r)))/(1-t**period)

def exact_laws(full):
    section("Exact probabilities, collisions, and digit identities")
    for beta in (F(1, 3), F(1, 2), F(2, 3), F(4, 5)):
        last = 6 if full and beta == F(1, 2) else 5
        tag = f"beta={beta}"
        check(f"{tag}: direct word series = stationary recursion",
              all(word_law(m, beta) == law_d(m, beta) for m in range(2, 5)))
        check(f"{tag}: affine shift X^sharp=1+3X",
              all(law_d(m, beta) == {1+3*x: p for x, p in law_x(m-1, beta).items()}
                  for m in range(1, last+1)))
        valid, marginal, digits, renewal, support = [], [], [], [], []
        for m in range(1, last+1):
            p = law_d(m, beta)
            valid.append(sum(p.values()) == 1 and all(y % 3 == 1 and v > 0 for y, v in p.items()))
            if m == 1:
                continue
            parent = law_d(m-1, beta)
            reduced = defaultdict(F)
            for y, mass in p.items():
                reduced[y % 3**(m-1)] += mass
            marginal.append(dict(reduced) == parent)
            digit_energy = F(0)
            for z in parent:
                q = [p.get(z+k*3**(m-1), F(0)) for k in range(3)]
                digit_energy += 3**(m-2)*sum((q[i]-q[j])**2 for i in range(3) for j in range(i+1, 3))
            lam, prev = collision(m, beta), collision(m-1, beta)
            digits.append(lam-prev == digit_energy and lam >= prev)
            period = 2*3**(m-2)
            p0 = twisted(m-1, beta, 0)
            kappas = [twisted(m-1, beta, d)/p0 for d in range(period)]
            rhs = 3*(1-beta)/(1+beta)*sum(twosided_residue(beta, period, d)*k
                                                         for d, k in enumerate(kappas))
            renewal.append(lam/prev == rhs and lam/prev >= 3*(1-beta)/(1+beta))
            support.append(all(0 <= k <= 1 and (d % 2 == 0 or k == 0)
                               and (m < 3 or d % 6 not in (2, 4) or k <= F(1, 2))
                               for d, k in enumerate(kappas)))
            if m >= 3:
                support.append(lam/prev <= envelope(beta))
        check(f"{tag}: probability mass and support through M={last}", all(valid))
        check(f"{tag}: consistent marginals", all(marginal))
        check(f"{tag}: top-digit energy and monotonicity", all(digits))
        check(f"{tag}: exact renewal at preceding level", all(renewal))
        check(f"{tag}: twisted support and collision envelope", all(support))
        check(f"{tag}: first step and two envelope formulae",
              collision(2, beta) == 3*(1+beta**2)/(1+beta)**2
              and envelope(beta) == 3*(1-beta)/(1+beta)*(1+beta**2+beta**4+beta**6)/(1-beta**6))
    check("critical values Lambda_1, Lambda_2, Lambda_3",
          [collision(m, F(1, 2)) for m in (1, 2, 3)] == [1, F(5, 3), F(15, 7)])
    check("critical envelope 85/63", envelope(F(1, 2)) == F(85, 63))
    # Doubling carries the entire first residue class onto the second.
    # Check the finite laws behind the doubling identity in Proposition 8.3.
    for n in range(1, 7 if full else 6):
        law = law_x(n, F(1, 2))
        modulus = 3**n
        check(f"n={n}: exact doubling of critical residue masses",
              set(law) == {a for a in range(modulus) if a % 3}
              and all(law[2*a % modulus] == 2*law[a] for a in range(1, modulus, 3)))

    section("Exact critical autocorrelations and truncated correlation bound")
    for m in range(1, 5 + int(full)):
        beta, period = F(1, 2), 3**(m-1)
        gamma = [period*twisted(m, beta, 2*j) for j in range(period)]
        check(f"M={m}: multiplication by four cycles C",
              len({pow(4, j, 3**m) for j in range(period)}) == period)
        check(f"M={m}: Gamma symmetry, mean, bounds",
              sum(gamma) == period and all(0 <= g <= gamma[0] and g == gamma[-j % period]
                                                         for j, g in enumerate(gamma)))
        lam_next = sum(twosided_residue(F(1, 4), period, j)*g for j, g in enumerate(gamma))
        check(f"M={m}: folded odometer identity", lam_next == collision(m+1, beta))
        r = {y: period*p for y, p in law_d(m, beta).items()}
        k = F(1)
        while sum(min(v, k) for v in r.values())/period < F(1, 2):
            k += 1
        s = {y: min(v, k) for y, v in r.items()}
        n = int(8*k)
        truncated = [sum(v*s.get(y*pow(4, j, 3**m) % 3**m, F(0)) for y, v in s.items())/period
                     for j in range(n)]
        fejer = 2*sum((1-F(j, n))*truncated[j] for j in range(1, n))
        mean = sum(s.values())/period
        check(f"M={m}: Fejer bound and positive increment",
              fejer >= n*mean**2-truncated[0] >= k
              and collision(m+1, beta)-collision(m, beta) >= k*F(4)**(1-n))

def phase(m):
    mod = 3**m
    units = np.array([pow(2, t, mod) for t in range(2*3**(m-1))])
    return units, np.exp(2j*np.pi*units/mod)

def multiplier(n, beta):
    angle = np.exp(-2j*np.pi*np.arange(n)/n)
    return (1-beta)*angle/(1-beta*angle)

def direct_fourier(m, beta):
    units, _ = phase(m)
    p = law_d(m, beta)
    residues = np.array(list(p))
    probabilities = np.array([float(p[y]) for y in residues])
    return np.exp(2j*np.pi*((units[:, None]*residues) % 3**m)/3**m) @ probabilities

def fourier_checks():
    section("DFT normalisations, primitive Gauss sums, and actual stationary data")
    check("m=1: principal Gauss sum is -1", close(np.fft.fft(phase(1)[1])[0], -1))
    for beta in (F(1, 3), F(1, 2), F(4, 5)):
        previous = direct_fourier(1, beta)
        for m in range(2, 6):
            units, psi = phase(m)
            n, b = len(units), float(beta)
            g = direct_fourier(m, beta)
            ghat = np.fft.fft(g)
            phat = multiplier(n//3, b)
            folded = np.roll(np.array([float(p) for p in fold(beta, n//3)]), 1)
            recursion = psi*np.tile(np.fft.ifft(phat*np.fft.fft(previous)), 3)
            tau = np.fft.fft(psi)
            live = np.arange(n) % 3 != 0
            discrete_log = {int(u): t for t, u in enumerate(units)}
            p = law_d(m, beta)
            expectation = sum(float(v)*np.exp(2j*np.pi*np.arange(n)*discrete_log[y]/n)
                              for y, v in p.items())
            shell = float(collision(m, beta)-collision(m-1, beta))
            tag = f"beta={beta}, m={m}"
            check(f"{tag}: exact folding and physical recursion",
                  close(np.fft.fft(folded), phat) and close(g, recursion))
            check(f"{tag}: Gauss dictionary and support",
                  close(ghat, tau*expectation) and close(abs(tau)**2, 3**m*live))
            check(f"{tag}: additive and multiplicative shell energies",
                  close(np.vdot(g, g).real/3, shell)
                  and close(sum(abs(expectation[live])**2), 2*shell))
            if m >= 3:
                old_shell = float(collision(m-1, beta)-collision(m-2, beta))
                old_hat = np.fft.fft(previous)
                ratio = 3*np.dot(abs(phat)**2, abs(old_hat)**2)/sum(abs(old_hat)**2)
                check(f"{tag}: next-step ratio with correct indices", close(shell/old_shell, ratio))
            previous = g

def block_sums(n, beta):
    """Evaluate the six frequencies directly, retaining the phase of B(c)."""
    h = n//6
    c = np.arange(h)
    c = c[c % 3 != 0]
    fs = abs(multiplier(n, beta))**2
    blocks = fs[c[:, None]+h*np.arange(6)]
    return c, blocks.sum(axis=1), blocks @ np.exp(2j*np.pi*np.arange(6)/3)

def sharp_formula(n, beta):
    _, s, b = block_sums(n, beta)
    return np.sort(np.concatenate(((s-abs(b))/2, (s+abs(b))/2)))

def maximizing_blocks():
    section("Geometric sums, maximizing blocks and convergence in Theorem 9.3")
    for beta in (1/3, 1/2, 4/5, .99):
        r, w = beta**2, (1-beta)/(1+beta)
        a, b = r*(1-r**4), r**2*(1-r**2)
        maxima = []
        for m in range(4, 11):
            h = 3**(m-2)
            c, s, twisted = block_sums(6*h, beta)
            phi = 2*np.pi*c/h
            factor = 6*w/(1-2*r**3*np.cos(phi)+r**6)
            expected = factor*np.exp(-1j*phi/3)*(a+b*np.exp(1j*phi))
            check(f"beta={beta:g}, m={m}: both geometric sums on every block",
                  close(s, factor*(1-r**6)) and close(twisted, expected))
            top = (s+abs(twisted))/2
            ends = (c == 1) | (c == h-1)
            check(f"beta={beta:g}, m={m}: precisely the two endpoint blocks maximize",
                  close(top[0], top[-1]) and min(top[ends]) > max(top[~ends]))
            maxima.append(max(top))
        limit = envelope(beta)
        check(f"beta={beta:g}: strict increase below the limit",
              all(x < y < limit for x, y in zip(maxima, maxima[1:])))
        # Compare the direct six-frequency maximum with the Taylor coefficient.
        derivative = (3*w*a*b/(a+b)+2*r**3*limit)/(1-r**3)**2
        check(f"beta={beta:g}: H^2 times the gap at m=10",
              np.isclose(h*h*(limit-maxima[-1]), 2*np.pi**2*derivative,
                         rtol=1e-3, atol=0))

def band_constant(z):
    n = len(z)
    mass = abs(z)**2
    radial = np.minimum(np.arange(n), n-np.arange(n))
    totals = np.bincount(radial, weights=mass, minlength=n//2+1)
    return np.max(n*np.cumsum(totals)[:n//2]/(2*np.arange(1, n//2+1)*mass.sum()))

def matrix_checks():
    section("Full compressed matrices and independently calculated two-dimensional blocks")
    for m in (4, 5, 6):
        _, psi = phase(m)
        tau = np.fft.fft(psi)
        n, ell, h = len(psi), len(psi)//3, len(psi)//6
        u = tau[(np.arange(n)[:, None]-3*np.arange(ell)) % n]/n
        v = u[:, np.arange(ell) % 3 != 0]
        gram = v @ v.conj().T
        permitted = np.arange(n)[np.arange(n) % 3 != 0]
        check(f"m={m}: U*U=I and image support",
              close(u.conj().T @ u, np.eye(ell)) and close(v[np.arange(n) % 3 == 0], 0))
        delta = (permitted[:, None]-permitted) % n
        expected = np.where(delta % h == 0, np.where(delta % (3*h) == 0, 1/3, 1/6), 0)
        check(f"m={m}: full row Gram moduli", close(abs(gram[np.ix_(permitted, permitted)]), expected))
        ranks = [np.count_nonzero(np.linalg.eigvalsh(gram[np.ix_(c+h*np.arange(6), c+h*np.arange(6))]) > 1e-8)
                 for c in range(h) if c % 3]
        check(f"m={m}: every coset has rank exactly two", all(r == 2 for r in ranks))
        # Independently evaluate the two Gauss sums appearing in the proof.
        unit_v = ((pow(2, n//9, 3**m)-1)//3**(m-2)) % 9
        mod9 = []
        for r in permitted[:12]:
            for kappa in (1, 2, 4, 5):
                entry = -sum(np.exp(2j*np.pi*r*t/9)*sum(
                    np.exp(-2j*np.pi*(t*unit_v*pow(2, k, 9)/9+kappa*k/6))
                    for k in range(6)) for t in range(9) if t % 3)/54
                mod9.append(close(entry, gram[(r+kappa*h) % n, r]))
        check(f"m={m}: explicit modulo-nine Gram calculation", all(mod9))
        for beta in (F(1, 3), F(1, 2), F(4, 5), F(99, 100)):
            f = abs(multiplier(n, float(beta)))**2
            compressed = 3*v.conj().T @ (f[:, None]*v)
            eigenvalues = np.linalg.eigvalsh(compressed)
            formula = sharp_formula(n, float(beta))
            check(f"m={m}, beta={beta}: entire compressed spectrum", close(eigenvalues, formula))
            check(f"m={m}, beta={beta}: image bound below envelope and full-support norm",
                  eigenvalues[-1] < float(envelope(beta)) and eigenvalues[-1] < 3*f[1])
            if beta == F(1, 2):
                print(f"    R_{m}(2) = {eigenvalues[-1]:.9f}")
        if m == 4:
            check("rho=100, m=4: finite-level maximum need not exceed one",
                  sharp_formula(n, .99)[-1] < 1)
    for beta in (F(1, 3), F(1, 2), F(4, 5)):
        near = sharp_formula(2*3**9, float(beta))[-1]
        check(f"beta={beta}: numerical limiting envelope", abs(near-float(envelope(beta))) < 3e-6)

def witness_and_band_checks():
    section("Six-frequency witness, band non-preservation, and finite band correction")
    rng = np.random.default_rng(20260919)
    for m in range(4, 9):
        _, psi = phase(m)
        tau, n = np.fft.fft(psi), len(psi)
        ell, h = n//3, n//6
        q = np.arange(ell)
        row = tau[(1-3*q) % n]/n
        row[q % 3 == 0] = 0
        v = row.conj()
        # Apply U by physical FFT recursion, not a stored Gram matrix.
        z = np.fft.fft(psi*np.tile(np.fft.ifft(v), 3))/3
        mass = abs(z)**2/sum(abs(z)**2)
        atoms = 1+h*np.arange(6)
        expected = np.zeros(n)
        expected[atoms] = np.array([4, 1, 1, 4, 1, 1])/12
        check(f"m={m}: witness norm and all six masses", close(np.vdot(v, v), 1/3) and close(mass, expected))
        for beta in (F(1, 3), F(1, 2), F(4, 5)):
            phat = multiplier(ell, float(beta))
            x = v/phat
            actual = np.fft.fft(psi*np.tile(np.fft.ifft(phat*x), 3))
            check(f"m={m}, beta={beta}: inverse multiplier and exact band constants",
                  close(actual, 3*z) and close(band_constant(x), 1) and close(band_constant(z), n/12))
    for n in (6, 18, 54, 162):
        for beta in (F(1, 2), F(4, 5), F(99, 100)):
            f = abs(multiplier(n, float(beta)))**2
            mean = (1-beta)/(1+beta)*(1+beta**n)/(1-beta**n)
            check(f"N={n}, beta={beta}: corrected finite uniform mean", close(f.mean(), float(mean)))
            vectors = [np.eye(n, dtype=complex)[j] for j in range(n) if j % 3]
            for _ in range(12):
                z = rng.normal(size=n)+1j*rng.normal(size=n)
                z[np.arange(n) % 3 == 0] = 0
                vectors.append(z)
            bound = float(mean)+(f[0]-f[n//2])/n
            check(f"N={n}, beta={beta}: band inequality for basis and random vectors",
                  all(np.dot(f, abs(z)**2)/sum(abs(z)**2) <= band_constant(z)*bound+2e-9 for z in vectors))
    check("finite uniform mean is not the infinite squared-weight sum",
          F(1, 3)*(1+F(1, 2)**6)/(1-F(1, 2)**6) != F(1, 3))

def endpoint_constant_checks():
    section("Endpoint constants (Corollary cor:quadratic)")
    import math
    D, b = math.log(3)-4/3*math.log(2), math.log(4/3)
    g = D/(2*b)
    vals = []
    for d in (1e-3, 1e-4, 1e-5):
        p, be = 2+d, 1+(1+g)*d
        m = (2**p-1)/(3**be*(2**(p-be)-1))
        S, A = 1+(p-1)/(be-p+1), 1/(3*(1-m**(1/be)))
        vals.append((m < 1 and p-1 < be < p, d*d*(2**p-1)*S**(p-1)*(1+A)**be))
    check("delta^2 times the explicit bound (15) decreases towards 4 ln(4/3)/Delta^2 = 37.827",
          all(ok for ok, _ in vals) and vals[0][1] > vals[1][1] > vals[2][1] > 4*b/D**2
          and vals[2][1] < 4*b/D**2+0.02)

def primitive_shell(n, density, increment):
    """Transform the physical law independently of the frequency recursion."""
    modulus = len(density)
    # The negative transform sign conjugates the coefficients.
    spectrum = np.abs(np.fft.fft(density)) / modulus
    if n == 1:
        check("level one has no maximum gap", close(spectrum[1:], 1 / np.sqrt(3))
              and close(spectrum[1:] @ spectrum[1:], increment),
              f"M_1={spectrum[1]:.16g}")
        return

    step = modulus // 3
    residues = np.arange(step, dtype=np.int32)
    residues = residues[residues % 3 != 0]
    triples = spectrum.reshape(3, step)[:, residues]
    maximum = triples.max()
    squares = triples**2
    rms = np.sqrt(squares.mean())
    check(f"level {n} primitive shell and RMS",
          abs(squares.sum() - increment) < 2e-12
          and abs(modulus * rms**2 - 1.5 * increment) < 2e-12,
          f"M_{n}={maximum:.16g}, RMS={rms:.12g}")

    # |F| has period 3^(n-1). The offset of the first residue adds only a phase.
    partial = np.abs(np.fft.fft(density[1::3])) / modulus
    x, y = partial[residues], partial[(2 * residues) % step]
    mean = x*x + 4*y*y
    large = y > maximum / np.sqrt(7)
    check(f"level {n} three phases and disjoint predecessor pairs",
          close(squares.mean(axis=0), mean, 2e-13)
          and np.all(squares.max(axis=0) + 2e-13 >= mean + 2*x*y)
          and np.all(x[large] < maximum / np.sqrt(7))
          and np.all(7 * (x[large]**2 + y[large]**2) <= 2 * maximum**2 + 2e-13)
          and 5 * maximum**2 >= 7 * rms**2)

def finite_increments(full):
    """Solve h_n(y) = v_1(y) + h_n(2y)/2 around the full unit cycle."""
    section("Finite collision increments (floating point)")
    density = np.ones(1)
    energy = 1.0
    increments = []
    for n in range(1, 15 if full else 11):
        modulus = 3**n
        units = np.empty(2 * modulus // 3, dtype=np.int32)
        y = 1
        for i in range(len(units)):
            units[i] = y
            y = (2 * y) % modulus
        branch = np.zeros(len(units))
        active = units % 3 == 2
        branch[active] = 1.5 * density[((2 * units[active] - 1) // 3) % len(density)]
        # The source repeats after a complete period. Sum one period
        # backwards, close the cycle at 1, then back-substitute.
        value = 0.0
        for term in branch[::-1]:
            value = term + value / 2
        value /= 1 - 0.5**len(units)
        density = np.zeros(modulus)
        for y, term in zip(units[::-1], branch[::-1]):
            value = term + value / 2
            density[y] = value
        previous, energy = energy, np.sum(density**2) / modulus
        increments.append(energy - previous)
        sigma = (3 * units + 1) % modulus
        correlation = 2 * np.sum(density[units] * density[sigma]) / (3 * modulus)
        check(f"level {n} unit cycle, mass and single correlation",
              np.count_nonzero(density) == len(units) and close(density.mean(), 1)
              and abs(increments[-1] - correlation) < 2e-12,
              f"increment {increments[-1]:.9f}")
        primitive_shell(n, density, increments[-1])
    check("finite illustration and unit-Haar conversion",
          [round(x, 5) for x in increments[1:4]] == [0.47619, 0.46157, 0.46421]
          and round(increments[7] * 2 / 3, 4) == 0.3106
          and round(increments[9], 5) == 0.46739
          and increments[0] > increments[1] > min(increments) == increments[2]
          and increments[2] < increments[3] < increments[4] < increments[5] > increments[6]
          and all(x < y for x, y in zip(increments[6:], increments[7:]))
          and (not full or round(increments[13], 6) == 0.470254))

def source_checks():
    section("Manuscript references")
    paper = Path(__file__).resolve().parent.parent / 'paper/syracuse-collision-energy'
    source = (paper / 'syracuse-collision-energy.tex').read_text()
    source = re.sub(r'\\input\{([^}]+\.tex)\}', lambda m: (paper / m[1]).read_text(), source)
    labels = re.findall(r'\\label\{([^}]+)\}', source)
    refs = re.findall(r'\\(?:eqref|ref)\{([^}]+)\}', source)
    bib = re.findall(r'\\bibitem\{([^}]+)\}', source)
    citations = [key for group in re.findall(r'\\cite(?:\[[^\]]*\])*\{([^}]+)\}', source)
                 for key in group.split(',')]
    check("unique local labels and all references resolved", len(labels) == len(set(labels)) and set(refs) <= set(labels))
    proofs = ''.join(re.findall(r'\\begin\{proof\}(.*?)\\end\{proof\}', source, re.S))
    context_only = {'Valbuena', 'EJatoms', 'Leen', 'WeaverLocal', 'WeaverEndpoint', 'WeaverBarrier',
                    'MahlerParseval', 'MahlerLifting', 'Pratiher', 'Torres', 'Toguchi', 'WrenDecay',
                    'Kesten'}
    proof_citations = {key for group in re.findall(r'\\cite(?:\[[^\]]*\])*\{([^}]+)\}', proofs)
                       for key in group.split(',')}
    check("all bibliography entries cited; background citations outside proofs",
          len(bib) == len(set(bib)) and set(citations) == set(bib)
          == context_only | {'Tao', 'Siegel', 'HareVavra', 'Goldie', 'JOC'}
          and not context_only.intersection(proof_citations))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true',
                        help='also check the critical law at M=6 exactly and primitive shells through n=14')
    args = parser.parse_args()
    exact_laws(args.full)
    fourier_checks()
    matrix_checks()
    maximizing_blocks()
    witness_and_band_checks()
    endpoint_constant_checks()
    finite_increments(args.full)
    source_checks()
    failures = len(RESULTS)-sum(RESULTS)
    print(f"\n{len(RESULTS)} checks, {failures} failures. Floating-point checks are regressions, not certificates.")
    return int(failures != 0)

if __name__ == '__main__':
    raise SystemExit(main())
