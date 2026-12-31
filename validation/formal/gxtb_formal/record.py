# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""What a complete run writes down: the results and the source text they hold for."""

from .harness import CASES, EXACT, FLOATS, LOGIC, REALS, WORD
from .rustsrc import squeeze

ORDER = (EXACT, WORD, FLOATS, CASES, LOGIC, REALS)
TITLES = {
    EXACT: "Integers", WORD: "Machine words", FLOATS: "Binary64 facts", CASES: "Finite cases",
    LOGIC: "Logic", REALS: "Real-number formulas",
}


def digest(text):
    """The 64-bit FNV-1a hash of the source text without comments and white space.

    `tests/formal_sources.rs` computes the same number.
    """
    value = 0xCBF29CE484222325
    for byte in squeeze(text).encode("utf-8"):
        value = (value ^ byte) * 0x100000001B3 % 2**64
    return f"{value:016x}"


def fragments(outcomes):
    found = {}
    for (key, fault), outcome in outcomes.items():
        if fault is None:
            for place, text in outcome.sources.items():
                found.setdefault(place, (text, set()))[1].add(key)
    return found


def write(folder, registry, outcomes):
    lines = [
        "# Source text that the formal proofs read. Written by `verify.py --write`.",
        "# hash | file | item | implementation block | claims",
    ]
    for (path, name, within), (text, keys) in sorted(fragments(outcomes).items()):
        lines.append(" | ".join([digest(text), path, name, within, ", ".join(sorted(keys))]))
    (folder / "proved-sources.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = ["# Results of the formal verification", "",
           "Written by `verify.py --write`. What the domains mean and what is not covered is in README.md.", ""]
    for domain in ORDER:
        chosen = [item for item in registry if item.domain == domain]
        if not chosen:
            continue
        out += [f"## {TITLES[domain]}", ""]
        for item in chosen:
            outcome = outcomes[(item.key, None)]
            files = sorted({path for path, _, _ in outcome.sources})
            out += [f"### {item.key}", "", item.statement, ""]
            if item.limits:
                out += [f"Limits: {item.limits}", ""]
            out += [f"- Proved: {len(outcome.steps)} statements",
                    "- Read from: " + ", ".join(f"`{path}`" for path in files)]
            for index, fault in enumerate(item.faults):
                detail = " ".join(outcomes[(item.key, index)].detail.split())
                out.append(f"- Deliberate fault, {fault.note}: counterexample {detail[:200]}")
            out.append("")
    (folder / "results.md").write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
