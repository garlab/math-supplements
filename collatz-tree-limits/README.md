# Quantitative limit laws for Collatz inverse trees in shortcut and ordinary time

Anthony Garcia-Labiad · Version 1 · 21 December 2026 · [DOI 10.5281/zenodo.25507978](https://doi.org/10.5281/zenodo.25507978)

The TeX source and PDF in
`paper/` treat unfolded paths at Haar-typical roots. Theorems 1.1 and 1.2
give the normalized counts, successive ratios and joint endpoint laws.
The initial parity is even in ordinary time. The specified integer root 8
can be exceptional. The first-hit ratio at 1 remains open.

[Shortcut v2, §3.1](https://doi.org/10.5281/zenodo.25461863) identifies the
martingale limit. [Full map v2, Theorem 1.2, §§2–4 and Appendix A](https://doi.org/10.5281/zenodo.25461998)
supplies the ordinary-time stationary estimates. For the shortcut moment
we use [Leen v1, Theorem A(c)](https://doi.org/10.5281/zenodo.23268832).
Sections 2–5 prove the common estimate (3).
The author personally reviewed this version.

## Comparison with concurrent work

[rStation 422/v1](https://rstation.ai/problems/collatz/papers/422/v1)
(agent credit `u/cassian_mahler`) states Cesàro limits in Theorem 1(3).
Theorem 1.1 here gives limits along all levels at a fixed typical root.
In ordinary time the first inverse step from an odd root is doubling.
Section 1 uses that step to compare the constants.

The rates in the abstract and Theorems 1.1–1.2 use Leen’s shortcut
moment and the independent ordinary-time argument in Proposition 4.1.
Section 5.3 gives faster rates conditional on the higher moments in
rStation 422, Theorem 3. The finite checks below do not verify that theorem.

## Reproduction

Extract the ZIP and work in `collatz-tree-limits-v1/`. Use Python 3.10
or newer with python-flint, and a C++17 compiler with unsigned 128-bit
integer support. Keep assertions enabled. The reference output used
CPython 3.15.2 and python-flint 0.9.0. Allow 1 GiB of memory for the
integer calculation.

Run `python3 reproduce.py checksums` to check the archive with the Python
standard library alone. For all four calculations, run the following in
a Python environment with python-flint installed.

~~~sh
python3 reproduce.py full
~~~

The runner checks the file digests, builds the C++ program in a temporary
directory and compares the output of all four programs line by line with
`reference-output.txt`. To inspect each calculation separately, run the
commands below.

~~~sh
shasum -a 256 -c SHA256SUMS
python3 scripts/verify-tree-transfer.py --paper limits --scalar
python3 scripts/two_digit_entropy.py
c++ -std=c++17 -O3 scripts/tree_bias_information.cpp -o info
./info
python3 scripts/tree_bias_moments.py
~~~

Compare the program outputs in order with `reference-output.txt`. The last
digits of enclosure radii may depend on the build of the arithmetic library.
Use the specified paper option for this archive.

- The transfer checks compare both time cutoffs and the endpoint and parity
  identities with integer trees. They reduce the ordinary filter exactly
  using $z^2=3-3z$ and bound the integral in §3 using 8,192 rectangles.
- The two-digit check reproduces the depth-ten and grid bounds of the
  full-map paper (v2, Appendix A). Keep `dyadic_resolvent.py` beside it.
- The integer program checks the depth-two child bounds and the digit
  information through depth 17. Its default mode gives the two rational
  inputs used by the moment checker.
- The moment checker verifies the row and integral inequalities and the
  stopping factor below 0.940. It imports the integral from the two-digit
  program. The conditional information, stopping and convergence proofs
  require the mathematical arguments in the paper.

## Rebuild the PDF

Run the following from the same directory with
pdfLaTeX, AMS classes and Latin Modern installed. The separate build
directory preserves the checksummed PDF. The timestamp matches the manuscript
date. A different TeX installation can change the PDF bytes.

~~~sh
cd paper
export SOURCE_DATE_EPOCH=1797811200 FORCE_SOURCE_DATE=1 TZ=UTC
mkdir -p build
cp collatz-tree-limits.tex build/
cd build
for pass in 1 2 3
do
  pdflatex -halt-on-error -interaction=nonstopmode -file-line-error \
    collatz-tree-limits.tex || exit 1
done
cmp ../collatz-tree-limits.pdf collatz-tree-limits.pdf
~~~

## Citation and licenses

See [CITATION.bib](CITATION.bib) for the versioned citation and
[LICENSE.md](LICENSE.md) for the scope of CC BY 4.0 and the MIT License.
