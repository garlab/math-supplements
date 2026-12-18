#!/usr/bin/env python3
"""Check the depth-12 integer witness for the all-level bound on A005186."""

import argparse
from pathlib import Path


def check_weights(path):
    if not __debug__:
        raise SystemExit("Run without -O or -OO to execute the certificate checks.")
    with path.open() as source:
        values = [int(line) for line in source if line.strip() and not line.startswith("#")]
    modulus, coarse = 3**12, 3**11
    live = 2 * coarse
    assert len(values) == 2 * live and min(values) > 0
    even, odd = [0] * modulus, [0] * modulus
    residues = range(modulus)
    for index, r in enumerate(r for r in residues if r % 3):
        even[r], odd[r] = values[index], values[live + index]

    numerator, denominator = 12637, 10000
    rows = 0
    for r in residues:
        if r % 3 == 0:
            continue
        doubled = even[2 * r % modulus]
        assert denominator * doubled >= numerator * odd[r], ("odd", r)
        branch = 0
        if r % 9 in (4, 7):
            s = (r - 1) // 3
            branch = min(odd[s], odd[s + coarse], odd[s + 2 * coarse])
        assert denominator * (doubled + branch) >= numerator * even[r], ("even", r)
        rows += 2
    minimum, maximum = min(values), max(values)
    assert (minimum, maximum, odd[5]) == (10000000, 30824237, 14558344)
    assert rows == 708588
    assert 2 * maximum * numerator**2 < 10 * minimum * denominator**2
    assert 7 * odd[5] * denominator**5 > maximum * numerator**5
    assert numerator**4 < 7 * denominator**4
    print(f"PASS {rows} depth-12 rows at g = {numerator}/{denominator}")
    print(f"PASS finite-level constants: min = {minimum}, max = {maximum}, w(odd,5) = {odd[5]}")
    return numerator, denominator


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    check_weights(parser.parse_args().weights)
