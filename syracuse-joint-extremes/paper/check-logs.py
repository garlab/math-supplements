#!/usr/bin/env python3
"""Check LaTeX references, bibliography entries and display structure.

Usage: python3 check-logs.py <stem> [<stem> ...]
Pass a source stem or a manuscript directory after running LaTeX.

Log lines are joined before matching because LaTeX can wrap warnings in the
middle of a word. Source checks detect uncited or duplicate bibliography
entries and bare line breaks or alignment tokens in single-line displays,
where LaTeX can silently drop content. Multi-row environments are handled
separately.

Exits nonzero if a check fails or a required log is missing.
"""

import re
import sys
from pathlib import Path


def strip_comments(tex: str) -> str:
    """Remove TeX line comments, keeping escaped \\%."""
    out = []
    for line in tex.split("\n"):
        i, n = 0, len(line)
        while i < n:
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                line = line[:i]
                break
            i += 1
        out.append(line)
    return "\n".join(out)



# Environments in which `\\` and `&` are legitimate separators.  A display
# containing one of these is checked only outside it.
_MULTIROW = ("split", "aligned", "gathered", "array", "matrix", "pmatrix",
             "bmatrix", "vmatrix", "Vmatrix", "Bmatrix", "smallmatrix",
             "cases", "dcases", "subarray", "multlined", "alignedat")


def _strip_substack(s: str) -> str:
    r"""Remove `\substack{...}` bodies.  It is a command, not an environment, so
    the peel below never reaches it -- but its `\\` is a legal row separator and
    nothing is dropped."""
    out, i = [], 0
    while True:
        j = s.find(r"\substack", i)
        if j < 0:
            return "".join(out) + s[i:]
        out.append(s[i:j])
        k = s.find("{", j)
        if k < 0:
            return "".join(out) + s[j:]
        depth, m = 1, k + 1
        while m < len(s) and depth:
            depth += (s[m] == "{") - (s[m] == "}")
            m += 1
        i = m


def dropped_display_content(tex: str):
    """Find single-line displays holding a bare `\\` or `&` (silently dropped).

    Returns a list of (line number, environment, offending token).
    """
    spans = []
    for m in re.finditer(r"\\begin\{(equation\*?)\}(.*?)\\end\{\1\}", tex, re.S):
        spans.append((m.group(1), m.start(), m.group(2)))
    for m in re.finditer(r"(?<!\\)\\\[(.*?)(?<!\\)\\\]", tex, re.S):
        spans.append(("\\[..\\]", m.start(), m.group(1)))

    hits = []
    for env, start, body in spans:
        core, prev = _strip_substack(body), None
        while prev != core:                      # peel nested multi-row envs
            prev = core
            for e in _MULTIROW:
                core = re.sub(r"\\begin\{" + e + r"\*?\}.*?\\end\{" + e + r"\*?\}",
                              " ", core, flags=re.S)
        line = tex[:start].count("\n") + 1
        if re.search(r"(?<!\\)\\\\", core):
            hits.append((line, env, r"bare \\"))
        elif re.search(r"(?<!\\)&", core):
            hits.append((line, env, "bare &"))
    return hits


def read_source(path, ancestors=()):
    """Expand local braced inputs so shared proofs are audited too."""
    path = path.resolve()
    if path in ancestors:
        raise ValueError(f"recursive TeX input: {path}")
    src = strip_comments(path.read_text(errors="ignore"))
    def include(match):
        child = path.parent / match.group(1)
        if not child.suffix:
            child = child.with_suffix(".tex")
        return read_source(child, ancestors + (path,))
    return re.sub(r"\\input\{([^}]+)\}", include, src)


def check(stem: str):
    """Return (counts dict, details dict) for one paper."""
    counts, details = {}, {}

    directory = Path(stem)
    if directory.is_dir() and (directory / (directory.name + ".tex")).is_file():
        stem = str(directory / directory.name)
    log = Path(stem + ".log")
    if not log.exists():
        return None, {"error": f"{log} missing -- build first"}
    flat = log.read_text(errors="ignore").replace("\n", "")

    details["undef-ref"] = sorted(set(
        re.findall(r"Warning: Reference `([^']+)' on page", flat)))
    details["undef-cite"] = sorted(set(
        re.findall(r"Warning: Citation `([^']+)' on page", flat)))
    details["multi-label"] = sorted(set(
        re.findall(r"Label `([^']+)' multiply defined", flat)))
    counts["rerun"] = len(re.findall(r"Rerun to get", flat))

    tex = Path(stem + ".tex")
    if tex.exists():
        src = read_source(tex)
        items = re.findall(r"\\bibitem\{([^}]+)\}", src)
        cited = set()
        for m in re.finditer(r"\\cite[a-zA-Z]*\s*(?:\[[^\]]*\]\s*)*\{([^}]+)\}", src):
            cited |= {k.strip() for k in m.group(1).split(",") if k.strip()}
        details["orphan-bib"] = [k for k in dict.fromkeys(items) if k not in cited]
        details["dup-bib"] = sorted({k for k in items if items.count(k) > 1})
        counts["bibitems"] = len(items)
        details["dropped"] = [f"line {ln}: {env}, {tok}"
                              for ln, env, tok in dropped_display_content(src)]

    for k in ("undef-ref", "undef-cite", "multi-label", "orphan-bib", "dup-bib",
              "dropped"):
        counts[k] = len(details.get(k, []))
    return counts, details


def main(stems):
    if not stems:
        print("usage: check-logs.py <stem> [<stem> ...]", file=sys.stderr)
        return 2
    bad = False
    rows = []
    for stem in stems:
        counts, details = check(stem)
        if counts is None:
            print(f"    {stem:22} {details['error']}")
            bad = True
            continue
        rows.append((stem, counts, details))

    for stem, c, d in rows:
        flag = "" if not any(c[k] for k in
                             ("undef-ref", "undef-cite", "multi-label",
                              "orphan-bib", "dup-bib", "rerun",
                              "dropped")) else "   <-- see below"
        print(f"    {stem:22} undef-ref {c['undef-ref']}  undef-cite {c['undef-cite']}"
              f"  multi-label {c['multi-label']}  rerun {c['rerun']}"
              f"  orphan-bib {c['orphan-bib']}  dup-bib {c['dup-bib']}"
              f"  dropped {c['dropped']}"
              f"  ({c.get('bibitems', '?')} refs){flag}")

    for stem, c, d in rows:
        for k in ("undef-ref", "undef-cite", "multi-label", "orphan-bib", "dup-bib",
                  "dropped"):
            if d.get(k):
                bad = True
                print(f"    {stem}: {k} -> {', '.join(d[k])}")
        if c["rerun"]:
            bad = True
            print(f"    {stem}: LaTeX asked to be rerun ({c['rerun']}x) "
                  f"-- labels or page numbers have not settled")

    print("    " + ("PROBLEMS FOUND" if bad else "all clean"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
