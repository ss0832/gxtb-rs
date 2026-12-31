#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run every Kani harness of this directory and, when all are verified,
record the hash of the proved source in proved-source.txt (checked by
tests/kani_sources.rs). Run from this directory: python3 record.py"""
import pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
RULES = HERE.parents[2] / "src/response/orientation_rules.rs"


def code_hash(text: str) -> str:
    # FNV-1a over the code with line comments and blank space removed, the
    # same as tests/kani_sources.rs.
    kept = []
    for line in text.splitlines():
        stripped = line.split("//", 1)[0].strip() if not line.strip().startswith("//") else ""
        if stripped:
            kept.append(" ".join(stripped.split()))
    h = 0xCBF29CE484222325
    for byte in "\n".join(kept).encode():
        h ^= byte
        h = (h * 0x100000001B3) % (1 << 64)
    return f"{h:016x}"


out = subprocess.run(["cargo", "kani"], cwd=HERE, capture_output=True, text=True)
text = out.stdout + out.stderr
if out.returncode != 0 or "0 failures" not in text:
    print(text[-3000:])
    sys.exit(1)
summary = [line for line in text.splitlines() if line.startswith("Complete -")][0]
(HERE / "proved-source.txt").write_text(
    "# Written by record.py after every harness was verified.\n"
    f"{code_hash(RULES.read_text())} src/response/orientation_rules.rs\n"
    f"# {summary}\n"
)
print(summary)
