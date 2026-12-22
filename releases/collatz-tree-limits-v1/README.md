# Quantitative limit laws for Collatz inverse trees in shortcut and ordinary time, v1

[Zenodo](https://doi.org/10.5281/zenodo.25507978) hosts the paper, dated 21 December 2026. The [supplement at the v1 tag](https://github.com/garlab/math-supplements/tree/collatz-tree-limits-v1/collatz-tree-limits) contains all 16 files from the original release ZIP. The PDF matches the Zenodo download byte for byte.

## Reproduce the calculations

From a clone of this repository, select the tag and enter the paper directory.

```sh
git switch --detach collatz-tree-limits-v1
cd collatz-tree-limits
python3 reproduce.py checksums
python3 reproduce.py full
```

The [reader guide](../../collatz-tree-limits/README.md) lists the prerequisites, the scope of each finite check and the PDF build instructions. A checkout already contains the extracted files.

[Verification record](verification.json) · [Original ZIP checksum](collatz-tree-limits-v1.zip.sha256)

The ZIP checksum identifies the author's original package. For a GitHub download, verify the extracted files using the included `SHA256SUMS`.
