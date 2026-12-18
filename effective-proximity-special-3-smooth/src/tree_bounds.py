"""Generate integer block-product bounds for the cutoff tree search."""

import argparse
from pathlib import Path

from blocks import block_exact

SCALE = 1024
MAX_LEVEL = 35


def make_bounds(max_level, block_size=5):
    if not 1 <= max_level <= MAX_LEVEL or not 1 <= block_size <= 5:
        raise ValueError("require 1 <= level <= 35 and 1 <= block size <= 5")
    logs = [(n**SCALE).bit_length() - 1 for n in range(1, 1025)]
    rows = []
    for m in range(1, max_level + 1):
        row = []
        for t in range(1, min(m, block_size) + 1):
            a, b, _ = block_exact(m, t)
            aq, bq = a**SCALE, b**SCALE
            bound = aq.bit_length() - bq.bit_length() + 1
            assert aq <= bq << bound
            row.append(bound)
        row.extend([0] * (block_size - len(row)))
        rows.append(row)
    header = f"{max_level} {SCALE} {block_size}\n"
    return header + " ".join(map(str, logs)) + "\n" + "\n".join(
        " ".join(map(str, row)) for row in rows
    ) + "\n"


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O/-OO: verification uses assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("max_level", type=int)
    parser.add_argument("--block-size", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(make_bounds(args.max_level, args.block_size))
