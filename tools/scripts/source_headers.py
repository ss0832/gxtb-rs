#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Inventory project-owned source and check its ordinary file comments."""

import argparse
import codecs
import json
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MARKER = b"This file is part of " + b"gxtb-rs."
COOKIE = re.compile(rb"^[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+")
COMMENTS = {".rs": b"//", ".py": b"#", ".pyi": b"#", ".sh": b"#",
            ".bash": b"#", ".ps1": b"#", ".js": b"//"}
TEMPLATES = {"src/nn/cli_template.toml": b"#"}
EXCLUDED = {"third_party/vendor": "pinned upstream original", "third_party/licenses": "upstream license or notice"}
BUILD = {"target", "dist", "build", "__pycache__", ".git", ".venv", ".mypy_cache",
         ".ruff_cache", ".pytest_cache", ".hypothesis", ".scratch"}


def asset_reason(path):
    if path.name == "LICENSE" or path.name.endswith("NOTICES.md"):
        return "license or attribution text"
    if path.suffix == ".md":
        return "documentation"
    if path.suffix in {".json", ".csv", ".tsv", ".toml", ".lock"}:
        return "declarative configuration, manifest or tabular data"
    if path.suffix in {".xyz", ".engrad", ".cosmo", ".sdf", ".cid", ".molden", ".pdb"}:
        return "chemical structure or numerical reference"
    if path.suffix in {".dat", ".hex", ".gxnn", ".txt"}:
        return "model, data or reference output"
    if path.name in {"py.typed", ".gitignore", ".gitattributes"}:
        return "package or repository metadata"
    return "non-script asset"


def inventory(root, interpreters):
    """Yield each owned file, asset or pruned directory and its classification."""
    for base, dirs, files in os.walk(root, followlinks=False):
        base = Path(base)
        for name in sorted(dirs.copy()):
            path = base / name
            relative = path.relative_to(root).as_posix()
            reason = EXCLUDED.get(relative)
            if path.is_symlink():
                reason = "symbolic link"
            elif name in BUILD or (path / "pyvenv.cfg").is_file():
                reason = "build output, environment or cache"
            if reason:
                dirs.remove(name)
                yield relative + "/", None, reason
        dirs.sort()
        for name in sorted(files):
            path = base / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                yield relative, None, "symbolic link"
                continue
            suffix = path.suffix
            if suffix in {".in", ".tmpl", ".template", ".j2"}:
                suffix = Path(path.stem).suffix
            comment = TEMPLATES.get(relative) or COMMENTS.get(suffix)
            if comment:
                yield relative, comment, "owned source or template"
                continue
            with path.open("rb") as stream:
                first = stream.readline(256)
            if relative in interpreters or first.startswith(b"#!"):
                line = interpreters.get(relative, "").encode() or first
                if re.search(rb"(?:^|[/ ])(?:python[\d.]*|(?:ba|da|z)?sh|perl|ruby)(?:\s|$)", line):
                    yield relative, b"#", "script identified by interpreter"
                elif re.search(rb"(?:[/ ])node(?:\s|$)", line):
                    yield relative, b"//", "script identified by interpreter"
                else:
                    raise ValueError(f"unclassified interpreter in {relative}")
            else:
                yield relative, None, asset_reason(path)


def inspect(raw, comment, interpreter=None, python=False):
    bom = codecs.BOM_UTF8 if raw.startswith(codecs.BOM_UTF8) else b""
    lines = raw[len(bom):].splitlines(keepends=True)
    first = lines[0].rstrip(b"\r\n") if lines else b""
    errors = []
    if interpreter and (first != interpreter.encode() or bom):
        errors.append("missing, displaced or damaged shebang")
    is_script = first.startswith(b"#!") and not first.startswith(b"#![")
    start = int(is_script)
    if any(line.startswith(b"#!/") for line in lines[1:4]):
        errors.append("shebang must be the first line")
    if python:
        for i, line in enumerate(lines[:2]):
            if COOKIE.match(line):
                start = i + 1
    marker = comment + b" " + MARKER
    while start < len(lines):
        stripped = lines[start].strip()
        if not stripped.startswith((comment + b" SPDX-", comment + b" Copyright")):
            break
        start += 1
    matches = [i for i, line in enumerate(lines) if line.strip() == marker]
    if len(matches) > 1:
        errors.append("duplicate ownership header")
    elif matches and matches[0] != start:
        # Existing ownership markers may precede SPDX/copyright comments.
        if matches[0] > start or any(
            not line.strip().startswith((comment + b" SPDX-", comment + b" Copyright"))
            for line in lines[matches[0] + 1:start]
        ):
            errors.append("misplaced ownership header")
    if errors:
        return raw, errors
    if matches:
        return raw, []
    newline = b"\r\n" if lines and lines[0].endswith(b"\r\n") else b"\n"
    if start and not lines[start - 1].endswith(b"\n"):
        lines[start - 1] += newline
    lines.insert(start, marker + newline)
    return bom + b"".join(lines), ["missing ownership header"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check without editing (default)")
    mode.add_argument("--write", action="store_true", help="insert missing headers")
    parser.add_argument("--list", action="store_true", help="print owned paths and exclusions")
    args = parser.parse_args()
    interpreters = json.loads((ROOT / "tools/scripts/source_interpreters.json").read_text(encoding="utf-8"))
    counts = Counter()
    failures = 0
    seen = set()
    for name, comment, reason in inventory(ROOT, interpreters):
        if args.list:
            print(f"{'owned' if comment else 'excluded'}\t{name}\t{reason}")
        if not comment:
            counts["excluded entries"] += 1
            continue
        seen.add(name)
        path = ROOT / name
        counts["owned"] += 1
        original = path.read_bytes()
        edited, errors = inspect(original, comment, interpreters.get(name),
                                 path.suffix in {".py", ".pyi"} or b"python" in original[:64].split(b"\n")[0])
        if errors == ["missing ownership header"] and args.write:
            path.write_bytes(edited)
            counts["added"] += 1
        elif errors:
            failures += 1
            print(f"{name}: {', '.join(errors)}")
    for missing in sorted(interpreters.keys() - seen):
        print(f"{missing}: expected executable source is missing")
        failures += 1
    print(f"owned={counts['owned']} added={counts['added']} excluded entries={counts['excluded entries']} failures={failures}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
