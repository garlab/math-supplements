# Collision energy and Fourier analysis of the 3-adic Syracuse law

Anthony Garcia-Labiad · Version 1 · 14 December 2026 · [DOI 10.5281/zenodo.25213363](https://doi.org/10.5281/zenodo.25213363)

Start with `paper/syracuse-collision-energy/syracuse-collision-energy.pdf`. The TeX sources are in the same directory.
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
with AMS classes, Latin Modern, hyperref, booktabs, geometry, mathtools and
microtype suffices. Different installations can produce different PDF bytes.
The runner reports byte equality separately from the finite checks.

The runner verifies the checksums before and after the programs in
`manifest.json`. For commands ending in `--write-json`, it appends a
temporary filename and compares the reconstructed data with the supplied
witness. All scripts are under `scripts/`.
The three witnesses are in `paper/syracuse-collision-energy/certificates/`.

## Proof and verification guide

- Sections 2–6 derive the finite laws, scalar moments and endpoint criteria.
  `verify-collision-growth.py` checks the projected moment measures and
  total variation bounds for the full gap alphabet at $p=2$ through
  depth five and $p=3,4$ through depth three. Theorem 5.1 proves the
  supercritical limits. At $p=2$ the checker verifies the first-digit
  probabilities $(0,1/5,4/5)$ and the bound $1-L_{n-m+1}/L_n$ for all
  $1\le m\le n\le5$. Corollary 7.5 proves the bound at every depth.
- `verify-collision-barrier-overlap.py` checks the finite cover
  identities of Section 7.2 and the two exponents in the $s=5/2$
  example of Section 7.5.
- `verify-collision-carry-entrance.py` checks finite paths at $q=2,3$.
  It separately verifies the constants in Section 7.3 for
  $8/3\le q\le27/10$, including the prefix bound 94,136, height
  ratio bound $4/5$ and entrance mass bound 26,358,080.
- Proposition 7.4 uses `collision-joint-eight-thirds.json`. The checker
  verifies all 32,400 profile rows, 6,475 finite states and 4,373 interface
  comparisons. It also checks the prefix multiplier through 27/10, the
  two marked values and the moment exponents for Theorem 7.1. Its direct
  audit covers 45,749 lattice states. Section 7 proves the extension to the
  entire lattice and the convergence rate.
- Sections 8–10 treat Fourier shells, the image of the preceding transfer
  and the band criterion. `verify-syracuse-fourier.py --full` checks the finite
  laws through critical level six, the shift from $X$ to $X^\sharp$,
  the doubling identity and matrix examples. For Theorem 9.3 it compares
  both geometric sums with the six frequencies in every permitted block
  at levels 4–10 for four gap parameters. It checks the maximizing blocks,
  strict increase and the scaled gap at level 10 numerically. The proof
  for all levels and parameters is analytic. Floating-point regressions
  through depth 14 compare the shell sum with each increment and check
  the dips at three and seven. The comparison with Toguchi's Table 1
  concerns the maximum modulus only. The checker uses no external data.

To reconstruct the large witness separately, use a new output file.

~~~sh
python3 scripts/verify-collision-joint-eight-thirds.py --rebuild --audit --certificate rebuilt.json
~~~

The numerical examples give no certified decimal value of the collision slope.

## Citation and reuse

Use the version DOI in `CITATION.bib`. See `LICENSE.md` for the scope of CC BY 4.0 and MIT. The paper describes the AI assistance used in this work.
