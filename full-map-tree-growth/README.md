# Finite checks for *The exponential growth rate of the full Collatz inverse tree*

The archive includes the [manuscript](full-map-tree-growth.pdf), its
[LaTeX source](full-map-tree-growth.tex), and the
[finite-depth computational note](finite-depth-certificates.pdf).
They share the Zenodo version DOI [10.5281/zenodo.24352663](https://doi.org/10.5281/zenodo.24352663).
Extract every file into one directory. From that directory,
run the following commands in a Python environment with pip. The reference
output was obtained with CPython 3.13.7 and python-flint 0.9.0.

~~~sh
python3 -m pip install python-flint==0.9.0
python3 two_digit_entropy.py
~~~

The checker verifies all 39,366 depth-ten inequalities using the integer
recurrence in the included dyadic_resolvent.py. It then encloses all 1,681
grid values in Lemma 3.3, includes the interpolation allowance, and checks
the entropy budget at exponent 1.001. It also evaluates Leen's sharp
one-digit integral at both endpoints used in the comparison and exercises the
convolution formula on four examples. The general convolution inequality
and the passage from finite bounds to all depths are proved in the paper.

A successful run exits with status zero and prints the enclosures in
reference-output.txt. The assertion checks use interval endpoints. The last
printed digits of a ball radius may depend on the arithmetic library build.

## Finite-depth certificates for A005186

The [computational note](finite-depth-certificates.pdf) gives the comparison
between integer weights and counts of actual first hits. Section 2 explains
the depth-18 bracket quoted in the paper. Section 3 proves the bound
$a_{n+d}\ge (1.2637)^d a_n/10$ for every $n,d\ge0$. The archive also includes
the [LaTeX source](finite-depth-certificates.tex).

**Depth 12.** Check the supplied vector and the constants of Section 3 using
the Python standard library.

~~~sh
python3 verify_level_bound.py bracket-lower-k12.txt
~~~

The expected result is 708,588 passing rows, minimum weight 10,000,000,
maximum 30,824,237 and odd weight 14,558,344 at residue 5.

**Depth 18.** The included C source is the version identified by SHA-256 in
[the September reconstruction log](bracket-k18-log.txt). From this directory
compile with GCC or Clang (64-bit build with signed 128-bit integer support)
and run each side in turn.

~~~sh
cc -O3 -march=native -o bx verify-bracket-exact.c -lm
./bx 18 lower 12637600 10000000
./bx 18 upper 12637652 10000000
~~~

The recorded runs used about 6.5 GB peak resident memory each and took
23 and 14 minutes, respectively. Expect 258,280,326 tested lower rows and
387,420,489 tested upper rows, zero violations and exit status zero on both.
The log gives vector checksums for the recorded build. Different floating-point
proposals are acceptable when their integer inequalities pass.

For a quick check of the same executable, run
`./bx 12 lower 1263700 1000000` and `./bx 12 upper 1263826 1000000`.
These smaller runs check 354,294 lower rows and 531,441 upper rows.

## Licenses

The paper, certificate note, documentation and data are licensed under CC BY 4.0.
The Python and C code is licensed under MIT. [File-by-file scope and license texts](LICENSE.md)
