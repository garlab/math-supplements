#!/usr/bin/env python3
"""Reproduce this archive's exact numerical checks using Python only.

Copyright (c) 2026 Anthony Garcia-Labiad. SPDX-License-Identifier: MIT
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_path(name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid archive path: {name}")
    return ROOT.joinpath(*relative.parts)


def check_integrity():
    count = 0
    listed = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = archive_path(name)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Checksum mismatch or missing file: {name}")
        if name in listed:
            raise ValueError(f"Duplicate checksum entry: {name}")
        listed[name] = expected
        count += 1
    manifest = json.loads((ROOT / "manifest.json").read_text())
    expected_names = {entry["path"] for entry in manifest["files"]} | {"manifest.json"}
    if set(listed) != expected_names:
        raise ValueError("Manifest and checksum inventory differ")
    for entry in manifest["files"]:
        if listed[entry["path"]] != entry["sha256"]:
            raise ValueError(f"Manifest hash mismatch: {entry['path']}")
    print(f"PASS: SHA-256 integrity of {count} files", flush=True)
    return manifest


def reproduce(manifest):
    work = ROOT / "results"
    work.mkdir(exist_ok=True)
    report = {
        "status": "running",
        "action": "verify",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "source_revision": manifest["source_revision"],
        "source_sha256": {
            entry["path"]: entry["sha256"] for entry in manifest["files"]
        },
        "commands": [],
        "output_sha256": {},
        "scope": "Finite exact checks; no formal verification of the analytic proofs.",
    }

    def run(command, display, output_name):
        print(f"RUN: {display}", flush=True)
        output_path = work / output_name
        started = time.monotonic()
        with output_path.open("w", encoding="utf-8") as output:
            result = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        report["commands"].append({
            "command": display,
            "exit_code": result.returncode,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "output": output_name,
        })
        report["output_sha256"][output_name] = digest(output_path)
        print(output_path.read_text(encoding="utf-8", errors="replace"), end="", flush=True)
        if result.returncode:
            raise RuntimeError(f"Command failed; see results/{output_name}")

    try:
        for name in ("verify-tree-counts", "verify-leen-quarter"):
            # -I ignores PYTHONOPTIMIZE; no -O flag is passed to the child.
            run([sys.executable, "-I", str(ROOT / "scripts" / f"{name}.py")],
                f"python3 -I scripts/{name}.py", f"{name}.txt")
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        (work / "reproduction.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS: numerical checks complete; outputs and run record: results/", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("checksums", "verify"),
                        nargs="?", default="verify")
    action = parser.parse_args().action
    manifest = check_integrity()
    if action != "checksums":
        reproduce(manifest)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
