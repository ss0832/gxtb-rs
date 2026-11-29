#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Summarize whatever per-case artifacts exist under a grad-parity runs dir."""

from __future__ import annotations

import sys
from pathlib import Path

from run_grad_parity import parse_rust_gradient, parse_turbomole_gradient

def main() -> int:
    repo = Path(__file__).resolve().parents[3]
    runs = repo / "energy_checks" / "grad_parity_runs"
    for case_dir in sorted(runs.iterdir(), key=lambda p: p.stat().st_mtime):
        rust_file = case_dir / "rust.out"
        grad_file = case_dir / "gradient"
        if not rust_file.exists() or not grad_file.exists():
            continue
        rust = parse_rust_gradient(rust_file.read_text(encoding="utf-8", errors="replace"))
        official = parse_turbomole_gradient(grad_file)
        if not rust or not official or len(rust) != len(official):
            print(f"{case_dir.name:<26} INCOMPLETE")
            continue
        deltas = [r[k] - o[k] for r, o in zip(rust, official) for k in range(3)]
        max_abs = max(abs(d) for d in deltas)
        norm = sum(v * v for row in official for v in row) ** 0.5
        print(f"{case_dir.name:<26} max|dG|={max_abs:.3e}  |G|={norm:.3e}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
