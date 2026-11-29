#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Per-component gradient diff for one grad-parity case.

Reads the artifacts left by run_grad_parity.py under
energy_checks/grad_parity_runs/<case>/ (rust.out + gradient) and prints the
rust vs official gradient side by side, sorted by |delta|.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from run_grad_parity import parse_rust_gradient, parse_turbomole_gradient

AXES = "xyz"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--runs", type=Path, default=Path("energy_checks/grad_parity_runs"))
    parser.add_argument("--top", type=int, default=12)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[3]
    case_dir = (repo / args.runs / args.case).resolve()
    rust = parse_rust_gradient((case_dir / "rust.out").read_text(encoding="utf-8", errors="replace"))
    official = parse_turbomole_gradient(case_dir / "gradient")
    if rust is None or official is None:
        raise SystemExit(f"missing gradient data in {case_dir}")
    if len(rust) != len(official):
        raise SystemExit(f"atom count mismatch: rust {len(rust)} vs official {len(official)}")

    rows = []
    for atom, (r, o) in enumerate(zip(rust, official), start=1):
        for k in range(3):
            rows.append((abs(r[k] - o[k]), atom, AXES[k], r[k], o[k], r[k] - o[k]))
    rows.sort(reverse=True)

    print(f"{args.case}: {len(rust)} atoms; top {args.top} |delta| components (Eh/bohr)")
    print(f"{'atom':>4} {'ax':>2} {'rust':>18} {'official':>18} {'delta':>14}")
    for _, atom, ax, r, o, d in rows[: args.top]:
        print(f"{atom:>4} {ax:>2} {r:>18.10e} {o:>18.10e} {d:>+14.6e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
