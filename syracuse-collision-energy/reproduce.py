#!/usr/bin/env python3
"""Verify collision energy v2, optionally rebuilding the analytic paper and supplement.

Copyright (c) 2026 Anthony Garcia-Labiad. SPDX-License-Identifier: MIT
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
PAPER = ROOT / "paper" / MANIFEST["stem"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files():
    expected = {f["path"]: f["sha256"] for f in MANIFEST["files"]}
    expected["manifest.json"] = digest(ROOT / "manifest.json")
    sums = ROOT / "SHA256SUMS"
    lines = sums.read_text().splitlines()
    if lines != [f"{h}  {path}" for path, h in sorted(expected.items())]:
        raise SystemExit("Checksum inventory disagrees with the manifest.")
    for name, h in expected.items():
        if digest(ROOT / name) != h:
            raise SystemExit(f"Checksum mismatch for {name}")
    print(f"Verified {len(expected)} payload checksums.", flush=True)
    return digest(sums)


def rebuild(work, stem):
    # Each document builds without the other document's sources or auxiliary files.
    folder = work / stem
    folder.mkdir()
    sources = [stem + ".tex"]
    if stem == MANIFEST["stem"]:
        sources.append("analytic-occupation.tex")
    for name in sources:
        shutil.copyfile(PAPER / name, folder / name)
    date = datetime.fromisoformat(MANIFEST["manuscript_date"]).replace(tzinfo=timezone.utc)
    env = dict(os.environ, TZ="UTC", SOURCE_DATE_EPOCH=str(int(date.timestamp())), FORCE_SOURCE_DATE="1")
    for _ in range(3):
        run = subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode",
                              "-file-line-error", stem + ".tex"], cwd=folder, env=env,
                             stdout=subprocess.PIPE, text=True, errors="replace")
        if run.returncode:
            raise SystemExit(run.stdout[-2500:])
    subprocess.run([sys.executable, ROOT / "paper/check-logs.py", stem], check=True, cwd=folder)
    rebuilt = digest(folder / (stem + ".pdf"))
    same = rebuilt == digest(PAPER / (stem + ".pdf"))
    print(f"{stem}.pdf matches supplied file: {same}", flush=True)
    return {"sha256": rebuilt, "identical": same}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="rebuild both PDFs independently")
    parser.add_argument("--receipt", type=Path, help="new JSON file to write on success")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("run with assertions enabled and PYTHONOPTIMIZE unset")
    if args.receipt and args.receipt.exists():
        parser.error("choose a new receipt path")
    hashes = verify_files()
    import numpy
    receipt = {"checksums_sha256": hashes, "python": platform.python_version(),
               "numpy": numpy.__version__, "checks": []}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if args.build:
            receipt["pdf_rebuild"] = {stem: rebuild(work, stem) for stem in MANIFEST["documents"]}
        for command in MANIFEST["checks"]:
            script, *flags = command
            print("Running", *command, flush=True)
            if "--write-json" in flags:
                name = Path(script).stem.removeprefix("verify-") + ".json"
                flags.append(str(work / name))
            subprocess.run([sys.executable, "-B", script, *flags], cwd=ROOT, check=True)
            if "--write-json" in flags:
                if json.loads((work / name).read_text()) != json.loads((PAPER / "certificates" / name).read_text()):
                    raise SystemExit(f"Reconstructed witness differs for {name}")
            receipt["checks"].append(command)
    if verify_files() != hashes:
        raise SystemExit("Payload changed during the checks.")
    receipt["status"] = "passed"
    if args.receipt:
        with args.receipt.open("x") as out:
            json.dump(receipt, out, indent=2)
            out.write("\n")
    print(f"All {len(receipt['checks'])} finite checks passed.")


if __name__ == "__main__":
    main()
