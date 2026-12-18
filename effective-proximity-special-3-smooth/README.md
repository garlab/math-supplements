# Effective proximity bounds for special 3-smooth representations

Anthony Garcia-Labiad. Preprint, version 1 · 9 December 2026.
The manuscript is in `manuscript/`.
Table 1 gives the last-window cutoffs through level 26. Table 2 gives the
nine inequalities used in the computer-assisted lower bound of Theorem 1.2.
[Zenodo DOI](https://doi.org/10.5281/zenodo.24989049) · [BibTeX citation](CITATION.bib)

Run the commands below from the extracted archive root, using Python with
assertions enabled (the default). The table checker and integer search
programs use the Python standard library. The certificate additionally
requires NumPy and python-flint. Its recorded environment was Python
3.13.18, NumPy 2.5.1 and python-flint 0.9.0 on macOS arm64.

## Table 1. Window cutoffs

```sh
python3 -B src/check_window_cutoffs.py --manuscript manuscript/effective-proximity-special-3-smooth.tex
```

The checker reconstructs all 26 witnesses from their integer distances,
checks the last occupied window and its excluded successor, and compares
the CSV and two-column sequence with the printed table. It independently
enumerates every odd terminal distance allowed by Proposition 2.2 through
level 12. For the larger levels it checks the recorded search results.
The CSV names the search log for each row. [Integer data](data/window-cutoffs-2026-10-19.csv)

### Repeat the integer searches

Use a C++17 compiler supporting 128-bit unsigned integers, such as GCC or
Clang. The first scanner classifies all odd terminal distances up to
$3^k$. Run it once per level from 1 to 21 to reproduce the first log.
For example, the following commands reproduce level 12.

```sh
c++ -O3 -std=c++17 src/full_block_scan.cpp -o full-block-scan
./full-block-scan 12
```

The tree scanner uses integer upper bounds to finish the larger levels.
The included bounds cover every level through 26 with blocks of size five.
The following commands reproduce level 22 with its recorded seed.

```sh
c++ -O3 -std=c++17 src/full_block_tree.cpp -o full-block-tree
./full-block-tree 22 2949122023 < data/full-block-tree-bounds-2026-09-25.txt
```

To use the original settings for a particular run, read the block size,
level and seed from the [tree log](data/full-block-tree-2026-09-25.txt).
For example, to regenerate the bounds and repeat its level-26 run, use

```sh
python3 -B src/tree_bounds.py 26 --block-size 5 --output bounds.txt
./full-block-tree 26 21015738731 < bounds.txt
```

In both scanners a chain starting at $s$ with total gap $E$ and terminal
distance $d$ has block product $s2^E/d$. A unit start ($s=1$) realizes
twice that product as a proximity ratio. For any closing start, the
multiplier is $(s+1)/s\le 2$ by Lemma 2.1. Thus a unit start attaining
the largest block product gives the maximum in Table 1, with $\beta=E+1$.

The classification log gives the maximum in each of four start classes.
The tree log records the unit-start winner and the completed comparison
with other starts. The seed supplies a lower bound. In the tree search
a start divisible by three gives a first product factor at most two:
write the first distance as $3z$ to get $(z+1)/z$. Dividing all subsequent
distances by three produces a chain one level shorter, with terminal
distance at most $3^{k-1}$. Its product is bounded by the preceding
level's maximum. At each tree level the recorded unit-start product
exceeds twice that preceding maximum. This comparison can be checked
successively starting from the level-21 classification. A completed run
prints `EQUALITY`. At level 26 the final line begins
`EQUALITY 26 1 21015738731 123`, giving $\beta=124$ and $L_{26}=132$.
The larger runs can visit billions of nodes.

## Table 2. Lower-bound certificate

In a Python environment with the [pinned packages](requirements.txt),
run the small independent checks and then verify the saved potential.

```sh
python3 -m pip install -r requirements.txt
python3 -B src/check_richer_controls.py
python3 -B src/richer_controls.py --verify data/richer-controls-2026-09-15.npz --rmax 256
```

The full verifier checks all 6,291,456 state-cells through 256 steps and
prints each dyadic slope. Combining the nine inequalities at the initial
cell gives $\log_2 R^*(k)\ge 2.192962k-15.14$ for every $k\ge 1$.
The SHA-256 digest of `data/richer-controls-2026-09-15.npz` is
`b4026c311dc995d26edcdbae45f86996abee66965890f29fe9d8514317fedae4`.

## Manuscript and file integrity

Run `pdflatex effective-proximity-special-3-smooth.tex` twice inside
`manuscript/` to rebuild the PDF. The bibliography is in the TeX source.
To verify the distributed files, run `shasum -a 256 -c SHA256SUMS` on
macOS or `sha256sum -c SHA256SUMS` on Linux from the archive root.
The manuscript, data and documentation use CC BY 4.0. The code uses
the MIT licence. [Licence details](LICENSES.md)
