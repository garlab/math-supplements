# The growth of 3x+1 trees: extremal leaf counts and tilted 3-adic Syracuse laws

Anthony Garcia-Labiad · version 1 · manuscript dated 17 November 2026

This preprint establishes uniform fixed-depth growth of pruned and unpruned
inverse trees for the shortcut Collatz map, using estimates for tilted
3-adic Syracuse laws and a cited absolute-continuity theorem of David Leen.
It does not prove convergence of Collatz orbits or the stronger bounded-factor
tree-counting conjectures. Read `paper/collatz-trees.pdf` for the proofs.

At the quarter bias, the cylinder densities coincide with the normalized
average leaf counts of Applegate and Lagarias in
*The distribution of 3x+1 trees* (1995, §6). The paper's contribution is the
density estimates and their use to obtain uniform fixed-depth tree growth.

## Contents

- `paper/collatz-trees.pdf`: the 20-page manuscript.
- `paper/collatz-trees.tex`: complete LaTeX source, with its bibliography inline.
- `scripts/verify-tree-counts.py`: exact checks of finite inputs and counting conventions.
- `scripts/verify-leen-quarter.py`: rational scalar certificate and supporting finite checks.
- `reproduce.py`: integrity checks and numerical verifier runner.
- `manifest.json` and `SHA256SUMS`: source provenance and file checksums.
- `expected-results/`: reference output from the two numerical verifiers.
- `CITATION.bib`: bibliography entry for this preprint.
- `LICENSE.md` and `LICENSES/`: the licenses and their scope.

## Reproduce

Use Python 3.10 or later; the verifiers require only the standard library.
To run the finite checks from this directory:

```sh
python3 reproduce.py
```

This checks archive integrity and runs both mathematical verifiers. The
tree checks take about five seconds; timings vary by machine. No network
connection, downloaded papers or datasets are required.

The numerical output is printed and saved under `results/`, alongside a
local run record. Compare the two `.txt` files with those in
`expected-results/`, recorded with Python 3.13.7. The scripts recompute the
values and check their assertions without reading those reference files.
Use `python3 reproduce.py checksums` for an integrity check alone.

## Optional PDF rebuild

Compiling the manuscript requires a TeX distribution providing pdfLaTeX,
`amsart`, `fontenc`, `lmodern`, `amsmath`, `amssymb`, `amsthm`, `booktabs`
and `hyperref`. From the archive root:

```sh
mkdir -p build
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode \
  -output-directory=build paper/collatz-trees.tex
```

Run the `pdflatex` command three times to settle references. The result is
`build/collatz-trees.pdf`. No BibTeX run or external figures are required.

## What the checks establish

The tree verifier uses integer and rational arithmetic. It checks law
normalization and projectivity through depth six at three biases; the
transfer identity through depth four at two biases; the complete printed
depth-two and depth-three certificate; a rational interval certificate for
the unaccelerated-map floor; branch counts through depth sixteen
at thirteen roots, including negative and cyclic roots; small-depth extrema
and averages; and the pruned/unpruned comparison. Decimal output is for
display only.

The second verifier encloses logarithms by rational series bounds. It
certifies a sufficient summable exponent `41/40` for the quarter-law scalar
criterion, with prefix margin greater than `1/5000` and entropy margin
greater than `1/1600`. It also checks 75 carry-inequality examples and 2,948
averaging endpoints. Those examples do not prove the general inequalities.

These finite checks do not formally verify the all-depth analytic proofs.
The package contains no Lean formalization. The manuscript's AI Declaration
describes its extensive iterative AI assistance.

## External theorem

The only nonstandard external theorem used is David Leen, *Tilted 3-adic
Syracuse laws: absolute continuity, dimension and the limits of L²*, v1,
9 October 2026, Theorem A(a): absolute continuity at his `theta = 1/4`,
which is this paper's `z = 3/4`.
[Source record: DOI 10.5281/zenodo.23268832](https://doi.org/10.5281/zenodo.23268832).

The scalar checker supports this input but does not prove absolute continuity.
The argument uses Leen's written theorem; his reported Lean development
was not public in the cited version and was not replayed. The source
version and inspected TeX hash are in `manifest.json`.

## Citation, license and feedback

Use `CITATION.bib` to cite this preprint.

The manuscript and original documentation are licensed under CC BY 4.0;
the Python code is licensed under MIT. See `LICENSE.md` for the exact scope.

Comments on the proof are welcome at **anthony@garlab.co.uk**. Particularly
useful checks concern the entropy flattening arguments, retention of mass
at every parent in the negative-moment transfer, and the passage from
absolute continuity to a bounded negative moment.
