# Joint extremes of the 3-adic Syracuse density

Anthony Garcia-Labiad · Version 1 · 17 December 2026 · [DOI 10.5281/zenodo.25309602](https://doi.org/10.5281/zenodo.25309602)

Start with `paper/syracuse-joint-extremes/syracuse-joint-extremes.pdf`. The TeX sources are in the same directory.
All five figures are drawn from `syracuse-figures.tex` during compilation.
This archive rebuilds the paper and runs its checks in isolation. It requires
Python 3 and NumPy. The reference run used Python 3.15.2 and NumPy 2.5.5.
From a fresh extraction with Python assertions enabled, run

~~~sh
python3 -m pip install -r requirements.txt
python3 reproduce.py --build --receipt reproduction.json
~~~

The installation step is optional if NumPy is already available. Omit
`--build` for verification without TeX. The build uses three pdfLaTeX passes
with a fixed clock in a temporary directory. A standard TeX Live installation
with AMS classes, Latin Modern, hyperref, booktabs, geometry, mathtools,
microtype and TikZ (including arrows.meta) suffices. Different installations
can produce different PDF bytes.
The runner reports byte equality separately from the finite checks.

The runner verifies the checksums before and after the programs in
`manifest.json`. For commands ending in `--write-json`, it appends a
temporary filename and compares the reconstructed data with the supplied
witness. All scripts are under `scripts/`.
All 13 witnesses are in `paper/syracuse-joint-extremes/certificates/`.

## Proof and verification guide

Table 1 in §8.1 links the principal checks to the arguments that use
them. Theorem 6.1 gives the exact range $2a+b<q_*$ for the mixed moments
of $P_R^a D_R^b$ with $a,b\ge0$. Theorem 8.3 gives the linear growth rates
at the two boundary points $(0,q_*)$ and $(1,q_*-2)$.

We use two documents from [*Collision energy and Fourier analysis of the
3-adic Syracuse law*, v2](https://doi.org/10.5281/zenodo.25309161).

- The main paper supplies the scalar law and collision slope (Theorems
  1.1–1.2), the tilted gap law (Lemma 4.2) and the increment identity (24).
  Theorem 8.6 here uses the lower bound $\mathcal E\ge18\Delta/25$.
- The supplement *Weighted occupation at exponent 8/3* supplies the
  minimum moments (Theorem S.1), stopped moments (Lemma S.2), crossing
  covers (§S.2), entrance bounds (§S.3, (S12)–(S13)) and occupation
  witness (Proposition S.4). The shared checkers retain their original
  references to §§7.1–7.5 of v1, now §§S.1–S.5 of the supplement.

Three witnesses come unchanged from the [Collision energy v2 archive](https://doi.org/10.5281/zenodo.25309161).
The runner compares the reconstructed crossing and entrance checks with
`collision-barrier-overlap.json` and `collision-carry-entrance.json`.
Both the occupation and return-threshold checks read
`collision-joint-eight-thirds.json` directly. The bundled occupation
checker uses the local path. No separate download is needed.

The entrance checker verifies the uniform bounds in §S.3 for
$8/3\le q\le27/10$. The prefix bound is 94,136, the height
ratio bound is $4/5$ and the entrance mass bound is 26,358,080.

| Use in Section 8 | Proof in this paper | Equation tags |
|---|---|---|
| Carry, stationary branches and product error | Sections 2, 4, 6 | JR4, CM3, PD4 |
| Input 1, crossing and divergence | Sections 3, 4, 7 | RT1–3, RT4, TB1, CM1, DC2 |
| Input 1, return law and moments | Sections 4–7 | SE8, CR1, KC5, PM7, RW1 |
| Input 2, multiplicities at the earlier crossing | Section 5 | KC10 |
| Input 3, rectangular moments and residual gain | Sections 4, 6 | SE1, PM1–3, RP1–8 |
| Input 4, folded potential | Section 7 | TC1 |
| Two marked states | Section 3 | RT12 |
| Ratio and drift | Sections 3–5 | CR2, RT5, TB3, TB2, SE8 |
| Absolute amplitudes | Sections 3–4 | CT3, CT5, TB3, CM4 |

In SE8, $B(s,z)$ counts chronological binary first returns and $W(s,z)$
counts inverse-gap first returns. The variable $z$ marks the number of
ones, or gap depth. In PM7, $\mu=W'(q_*)$ with $W(s)=W(s,1)$.
Proposition 8.5 converts the derivative of the folded binary mass $F(s)$
to this drift.

The upper endpoint obstruction uses the binary first-return witness.
The stopped and bracket potentials certify finite inequalities for the
two-state matrix. The independent lattice audits and finite path tests
are checks of the implementation. The all-state extension, critical
divergence and positivity arguments are in the paper. The triple
occupation witness supplies the pair potential in TC1. In
`collision-triple-occupation.json`, the first two entries of
`verification.potential.target_values[0].pair_values` give
$p(1,-2)=5$ and $p(1,-1)=117675631/536870912$ at $o$ and $\sigma$.
The three-address estimate also requires Lemma 8.1.

The weak-endpoint program tests signed Haar errors on equal and unequal
thresholds at a model exponent. The tail-ratio program checks three
first returns in each of two orders, their multipliers and the exponent
determinant used in the nonarithmetic proof. It checks the intervals of
Proposition 8.5 from both the original rational bounds and the printed
data. In Theorem 8.6 it verifies the coefficient $0.0359$ in the lower
bound from (8), then uses that value for the Haar amplitude. It checks
the product-weighted amplitude and transfers both bounds to the first
shift using the certified ratio. The limiting laws in
Section 8.8 are analytic.

To rebuild the upper endpoint witness separately, use a new output file.

~~~sh
python3 scripts/verify-collision-return-threshold.py --rebuild --audit --certificate rebuilt.json
~~~

The final bounds include

- $2.693495<q_*<2.693549$ and $0.15459429<K_1/K_2<0.15460462$,
- $1.6170<K_2/(4K_1)<1.6172$ and $0.74251<2/q_*<0.74253$,
- $2.67256<\mu<2.85506$ and $0.37315<\mu/m<0.38083$,
- $K_2>1.37\cdot10^{-8}$ and $C_2>2.05\cdot10^{-6}$,
- $K_1>2.11\cdot10^{-9}$ and $C_1>3.16\cdot10^{-7}$.

The remark after Theorem 8.6 uses [Chuhadar, Theorem 1](https://doi.org/10.5281/zenodo.25314877)
to improve the product-weighted bounds to $C_2>4.175\cdot10^{-6}$ and
$C_1>6.45\cdot10^{-7}$. The tail-ratio program checks the implication
from $\kappa>0.54759$ by rational arithmetic. It does not rerun Chuhadar's
certificate. Theorem 8.6 itself is independent of this estimate.

## Citation and reuse

Use the title and version in `CITATION.bib`. See `LICENSE.md` for the scope of CC BY 4.0 and MIT. The paper describes the AI assistance used in this work.
