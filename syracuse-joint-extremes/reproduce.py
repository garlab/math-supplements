#!/usr/bin/env python3
"""Verify the preprint archive and optionally rebuild the paper in isolation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
STEM = json.loads((ROOT / "manifest.json").read_text())["stem"]
PAPER = ROOT / "paper" / STEM

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_files():
    sums = ROOT / "SHA256SUMS"
    manifest = ROOT / "manifest.json"
    expected = {item["path"]: item["sha256"] for item in json.loads(manifest.read_text())["files"]}
    expected[manifest.name] = digest(manifest)
    lines = [line.split("  ", 1) for line in sums.read_text().splitlines()]
    if len(lines) != len(expected) or {name: h for h, name in lines} != expected:
        raise SystemExit("Checksum inventory disagrees with manifest.json")
    for name, h in expected.items():
        if digest(ROOT / name) != h:
            raise SystemExit(f"Checksum mismatch for {name}")
    print(f"Verified {len(expected)} payload checksums", flush=True)
    return digest(sums)

def rebuild(directory, stem):
    env = dict(os.environ, TZ="UTC", SOURCE_DATE_EPOCH="1797465600", FORCE_SOURCE_DATE="1")
    for _ in range(3):
        subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode",
                        "-file-line-error", f"{stem}.tex"],
                       cwd=directory, env=env, check=True, stdout=subprocess.PIPE)
    subprocess.run([sys.executable, ROOT / "paper/check-logs.py", stem],
                   cwd=directory, check=True)
    rebuilt = digest(directory / f"{stem}.pdf")
    identical = rebuilt == digest(PAPER / f"{stem}.pdf")
    print(f"Rebuilt {stem}.pdf matches the supplied PDF byte for byte." if identical else
          f"Rebuilt {stem}.pdf differs. Check the TeX distribution and compare the pages.")
    return {"sha256": rebuilt, "identical": identical}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="run three pdfLaTeX passes per document")
    parser.add_argument("--receipt", type=Path, help="write a fresh JSON receipt on success")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("run Python with assertions enabled and PYTHONOPTIMIZE unset")
    if args.receipt and args.receipt.exists():
        parser.error("choose a new receipt path")
    checksum = verify_files()
    import numpy
    receipt = {"checksums_sha256": checksum, "python": platform.python_version(),
               "numpy": numpy.__version__, "checks": []}
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if args.build:
            for src in PAPER.glob("*.tex"):
                shutil.copyfile(src, directory / src.name)
            receipt["pdf_rebuild"] = rebuild(directory, STEM)
        for command in json.loads((ROOT / "manifest.json").read_text())["checks"]:
            script, *flags = command
            print(f"\nRunning {script} {' '.join(flags)}", flush=True)
            if "--write-json" in flags:
                name = Path(script).stem.removeprefix("verify-") + ".json"
                matches = list((ROOT / "paper").glob(f"*/certificates/{name}"))
                if len(matches) != 1:
                    raise SystemExit(f"Expected one certificate named {name}, found {len(matches)}")
                reference = matches[0]
                generated = directory / reference.name
                flags.append(str(generated))
            start = time.monotonic()
            subprocess.run([sys.executable, "-B", script, *flags], cwd=ROOT, check=True)
            if "--write-json" in flags and json.loads(generated.read_text()) != json.loads(reference.read_text()):
                raise SystemExit(f"Reconstructed values differ for {reference.name}")
            print(f"Elapsed {time.monotonic() - start:.1f} s for {script}", flush=True)
            receipt["checks"].append(command)
    if verify_files() != checksum:
        raise SystemExit("Payload changed during the run")
    receipt["status"] = "passed"
    if args.receipt:
        with args.receipt.open("x") as out:
            json.dump(receipt, out, indent=2)
            out.write("\n")
    print(f"All {len(receipt['checks'])} finite checks passed.")

if __name__ == "__main__":
    main()
