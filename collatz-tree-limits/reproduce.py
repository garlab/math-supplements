"""Check the Limit laws archive and reproduce its four finite calculations.

Copyright (c) 2026 Anthony Garcia-Labiad. SPDX-License-Identifier: MIT
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def checksums():
    digests = {}
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = row.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or name in digests:
            raise SystemExit(f"Invalid checksum entry: {name}")
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if digests[name] != expected:
            raise SystemExit(f"File digest mismatch: {name}")
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    if not digests.pop("manifest.json", None) or manifest["sha256"] != digests:
        raise SystemExit("Manifest and SHA256SUMS disagree")
    print(f"PASS {len(digests) + 1} file digests", flush=True)
    return digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("checksums", "full"), default="full")
    args = parser.parse_args()
    inventory = checksums()
    if args.mode == "checksums":
        return

    reference = "reference-output.txt"
    source = "scripts/tree_bias_information.cpp"
    transfer = "scripts/verify-tree-transfer.py"
    entropy = "scripts/two_digit_entropy.py"
    moments = "scripts/tree_bias_moments.py"
    for item in (reference, source, transfer, entropy, moments, "scripts/dyadic_resolvent.py"):
        if item not in inventory:
            raise SystemExit(f"Missing archive entry: {item}")
    expected = (ROOT / reference).read_bytes().splitlines()
    python = [sys.executable, "-B"]
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "tree_bias_information"
        subprocess.run(["c++", "-O3", "-std=c++17", source, "-o", exe], cwd=ROOT, check=True)
        programs = [
            (transfer, [*python, transfer, "--paper", "limits", "--scalar"]),
            (entropy, [*python, entropy]),
            (source, [exe]),
            (moments, [*python, moments]),
        ]
        for name, command in programs:
            lines = subprocess.check_output(command, cwd=ROOT).splitlines()
            if not lines or lines != expected[:len(lines)]:
                raise SystemExit(f"Unexpected output from {name}. Compare with {reference}.")
            del expected[:len(lines)]
            print(f"PASS {name} matches reference output", flush=True)
    if expected:
        raise SystemExit(f"Unmatched lines in {reference}")


if __name__ == "__main__":
    main()
