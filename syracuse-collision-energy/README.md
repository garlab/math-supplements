# Collision energy and Fourier analysis of the 3-adic Syracuse law

Anthony Garcia-Labiad · Version 2 · 16 December 2026 · [DOI 10.5281/zenodo.25309161](https://doi.org/10.5281/zenodo.25309161)

Start with the main paper in `paper/syracuse-collision-energy/syracuse-collision-energy.pdf`.
The accompanying supplement in the same directory is `weighted-occupation.pdf`.
Each document builds independently with pdfLaTeX.

## What changed

The main paper now proves the affine asymptotic analytically. Proposition 4.4
gives the finite bound $L_n\ge(18/25)(n-1)\Delta$ and Theorem 1.1
improves the lower bound on the slope from $\Delta/4$ to $18\Delta/25$.
The proof in §7 uses two explicit binary paths and Tao's fine-scale mixing.
It needs no witness, numerical experiment or result from the supplement.

The stronger estimates of [version 1](https://doi.org/10.5281/zenodo.25213363)
are retained in the supplement. The certificate files and their original
checkers keep their v1 labels. The following table translates their references.

| Result | Version 1 | Version 2 |
|---|---|---|
| Affine expansion and convergence of increments | Theorem 7.1 | Main paper, Theorem 7.1 |
| Uniform moments of the minimum below $8/3$ | Theorem 7.1 | Supplement, Theorem S.1 |
| Stopped moments and covers | §§7.1–7.2 | §§S.1–S.2, Lemma S.2 |
| Carry entrance and unequal heights | §7.3 | §S.3, Lemma S.3 |
| Certified occupation at $8/3$ | §7.4 | §S.4, Proposition S.4 |
| Moment example of order $5/2$ | §7.5 | §S.5 |
| Critical tilt and its projection bound | Corollary 7.5 | Main paper, Corollary 7.5 |

## Checking the computer-assisted step

The main paper requires no computation. Proposition S.4 in the supplement
uses a single rational witness. To verify it from the extracted archive
root, run the following command with Python 3 and the standard library.

~~~sh
python3 scripts/verify-collision-joint-eight-thirds.py --audit
~~~

The checker reads `paper/syracuse-collision-energy/certificates/collision-joint-eight-thirds.json`.
The other five programs check finite examples. The full run below also
verifies the archive checksums and rebuilds both PDFs.

## Full reproduction

Run the following from the extracted archive root with Python assertions
enabled. The reference environment used Python 3.15.2 and NumPy 2.5.5.
Skip the installation command if NumPy is already available.

~~~sh
python3 -m pip install -r requirements.txt
python3 reproduce.py --build --receipt reproduction.json
~~~

Omit `--build` for verification without TeX. Use a fresh receipt path on
each run. The runner checks every SHA-256 digest before and after the
tests and compares reconstructed cover and entrance data with the JSON
witnesses. Each PDF is rebuilt in its own temporary directory using
three passes, UTC and a fixed clock. A standard TeX Live installation
with AMS classes, Latin Modern, booktabs and hyperref suffices.
The receipt reports byte equality separately because TeX versions vary.

## Scope of the six programs

All programs are under `scripts/`. The first three test examples from
the main paper. The last three concern the supplement.

- **verify-syracuse-fourier.py --full** checks the finite laws, frequency
  blocks and matrix examples. It compares shell sums and increments through
  depth 14 numerically. These calculations give no certified decimal slope.
- **verify-collision-growth.py** checks the projected tilted measures and
  total variation bounds through depth five at order two and through
  depth three at orders three and four.
- **verify-collision-escape.py** checks the constants in §§4 and 7 by
  rational arithmetic, samples 72,192 nonidentity states with $0\le d\le8$
  and checks all 7,928 nonempty admissible pairs through height 12.
  Lemmas 7.3 and 7.4 give the proofs for arbitrary states and heights.
- **verify-collision-barrier-overlap.py** checks finite cover identities
  and the two exponents in the example of §S.5.
- **verify-collision-carry-entrance.py** checks finite paths and the
  entrance constants throughout $8/3\le q\le27/10$ in §S.3.
- **verify-collision-joint-eight-thirds.py --audit** verifies the rational
  inequalities in Proposition S.4, including 32,400 profile entries,
  6,475 finite states and 4,373 interface comparisons. The extra audit
  tests 45,749 states. The proof extends the bounds to the entire lattice.

The three witnesses are under `paper/syracuse-collision-energy/certificates/`.
To reconstruct the occupation witness independently, use a fresh output file.

~~~sh
python3 scripts/verify-collision-joint-eight-thirds.py --rebuild --audit --certificate rebuilt.json
~~~

For citation and licensing see CITATION.bib and LICENSE.md. The two
documents describe the AI assistance used in developing the arguments.
