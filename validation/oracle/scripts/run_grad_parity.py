#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Compare gxtb-rs total energies AND analytic gradients against xtb --gxtb --grad.

Reuses the case list from run_energy_parity.py. For every case it runs the
gxtb-rs binary with the gradient pipeline enabled and the reference binary with
--grad, then compares the total energy and every Cartesian gradient component
(Eh/bohr, TURBOMOLE `gradient` file vs the gxtb-rs stdout `gradient` block).
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

from run_energy_parity import CASES, EnergyCase, TOTAL_RE, default_xtb_binary, exe_name

RUST_GRAD_ROW_RE = re.compile(
    r"^\s*(\d+)\s+(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"\s+(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"\s+(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$"
)

FIELDNAMES = [
    "case",
    "group",
    "atoms",
    "charge",
    "uhf",
    "rust_total_hartree",
    "official_total_hartree",
    "delta_energy_hartree",
    "grad_max_abs_delta",
    "grad_rms_delta",
    "official_grad_norm",
    "grad_rel_delta",
    "rust_returncode",
    "official_returncode",
    "status",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=[case.name for case in CASES], help="case name; repeatable")
    parser.add_argument("--set", choices=["base", "metallocenes", "charged", "complexes", "extended", "qa", "large", "noneq", "noneq2", "noneq3", "all"], default="all")
    parser.add_argument("--rust-bin", type=Path)
    parser.add_argument("--xtb-bin", type=Path)
    parser.add_argument("--out", type=Path, default=Path("energy_checks/grad_parity_latest.csv"))
    parser.add_argument("--workdir", type=Path, default=Path("energy_checks/grad_parity_runs"))
    parser.add_argument("--grad-threshold", type=float, default=1.0e-5, help="max |dG| component threshold for PASS")
    parser.add_argument("--skip", action="append", default=[], help="case name to skip; repeatable")
    # The gxtb default SCF convergence (energy 1e-6 / density 2e-5) leaves
    # ~1e-5 density-error noise in the reference binary's non-variational
    # analytic gradient, which swamps the true surface differences. Tighten
    # BOTH sides by default so the comparison measures the model, not the
    # stopping criterion.
    parser.add_argument("--acc", type=float, default=0.01, help="xtb --acc for the reference run")
    parser.add_argument("--loose", action="store_true", help="compare at production-default SCF convergence instead")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[3]
    rust_bin = (args.rust_bin or repo / "target" / "release" / exe_name("gxtb-rs")).resolve()
    xtb_bin = (args.xtb_bin or default_xtb_binary(repo)).resolve()
    selected = select_cases(args.case, args.set)
    selected = [case for case in selected if case.name not in set(args.skip)]
    if not selected:
        raise SystemExit("no cases selected")
    if not rust_bin.exists():
        raise SystemExit(f"Rust executable not found: {rust_bin}")
    if not xtb_bin.exists():
        raise SystemExit(f"reference xtb executable not found: {xtb_bin}")

    run_root = (repo / args.workdir).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in selected:
        xyz = (repo / case.xyz).resolve()
        if not xyz.exists():
            raise SystemExit(f"missing XYZ for {case.name}: {xyz}")
        case_dir = run_root / case.name
        case_dir.mkdir(parents=True, exist_ok=True)
        rust = run_rust(rust_bin, repo, xyz, case, case_dir, args.loose)
        official = run_official(xtb_bin, xyz, case, case_dir, args.acc if not args.loose else None)
        row = build_row(case, xyz, rust, official, args.grad_threshold)
        rows.append(row)
        print_row(row)

    out = (repo / args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"csv = {out}")
    return 0


def select_cases(names: list[str] | None, group: str) -> list[EnergyCase]:
    if names is not None:
        wanted = set(names)
        return [case for case in CASES if case.name in wanted]
    if group == "all":
        return CASES.copy()
    return [case for case in CASES if case.group == group]


def run_rust(rust_bin: Path, repo: Path, xyz: Path, case: EnergyCase, cwd: Path, loose: bool) -> dict[str, object]:
    env = os.environ.copy()
    env.pop("DIAG_NO_GRADIENT", None)
    if not loose:
        # Match xtb --acc 0.01 (energy 1e-6*acc, density 2e-5*acc). Tighter
        # rust settings (1e-10/1e-8) stall large TM systems at a DIIS floor
        # below 500 cycles.
        env["DIAG_SCF_ENERGY_TOL"] = "1e-8"
        env["DIAG_SCF_DENSITY_TOL"] = "2e-7"
    command = [str(rust_bin), "--params", str(repo / "data" / "parameters")]
    if case.charge != 0:
        command.extend(["--charge", str(case.charge)])
    if case.uhf is not None:
        command.extend(["--uhf", str(case.uhf)])
    command.append(str(xyz))
    completed = subprocess.run(
        command, cwd=repo, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
    )
    (cwd / "rust.out").write_text(completed.stdout, encoding="utf-8", errors="replace")
    return {
        "returncode": completed.returncode,
        "total": parse_last(TOTAL_RE, completed.stdout),
        "gradient": parse_rust_gradient(completed.stdout),
    }


def run_official(xtb_bin: Path, xyz: Path, case: EnergyCase, cwd: Path, acc: float | None) -> dict[str, object]:
    grad_file = cwd / "gradient"
    if grad_file.exists():
        grad_file.unlink()
    command = [str(xtb_bin), str(xyz), "--gxtb", "--grad", "-P", "1", "--norestart"]
    if acc is not None:
        command.extend(["--acc", str(acc)])
    if case.charge != 0:
        command.extend(["--chrg", str(case.charge)])
    if case.uhf is not None:
        command.extend(["--uhf", str(case.uhf)])
    completed = subprocess.run(
        command, cwd=cwd, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
    )
    (cwd / "xtb.out").write_text(completed.stdout, encoding="utf-8", errors="replace")
    return {
        "returncode": completed.returncode,
        "total": parse_last(TOTAL_RE, completed.stdout),
        "gradient": parse_turbomole_gradient(grad_file),
    }


def parse_last(pattern: re.Pattern[str], text: str) -> float | None:
    matches = pattern.findall(text)
    return float(matches[-1]) if matches else None


def parse_rust_gradient(text: str) -> list[list[float]] | None:
    lines = text.splitlines()
    try:
        start = lines.index("gradient")
    except ValueError:
        return None
    rows = []
    for line in lines[start + 1 :]:
        match = RUST_GRAD_ROW_RE.match(line)
        if not match:
            break
        rows.append([float(match.group(2)), float(match.group(3)), float(match.group(4))])
    return rows or None


def parse_turbomole_gradient(path: Path) -> list[list[float]] | None:
    if not path.exists():
        return None
    lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    coords = 0
    grads: list[list[float]] = []
    for line in lines:
        if line.startswith("$") or line.startswith("cycle") or not line:
            continue
        fields = line.split()
        if len(fields) == 4 and not is_float(fields[3]):
            coords += 1
            continue
        if len(fields) == 3 and all(is_float(f) for f in fields):
            grads.append([float(f) for f in fields])
    if not grads or coords != len(grads):
        return None
    return grads


def is_float(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def build_row(
    case: EnergyCase,
    xyz: Path,
    rust: dict[str, object],
    official: dict[str, object],
    grad_threshold: float,
) -> dict[str, str]:
    rust_total = rust["total"]
    official_total = official["total"]
    d_energy = None
    if isinstance(rust_total, float) and isinstance(official_total, float):
        d_energy = rust_total - official_total

    rust_grad = rust["gradient"]
    official_grad = official["gradient"]
    max_abs = rms = norm = rel = None
    if (
        isinstance(rust_grad, list)
        and isinstance(official_grad, list)
        and len(rust_grad) == len(official_grad)
        and rust_grad
    ):
        deltas = [
            r[k] - o[k]
            for r, o in zip(rust_grad, official_grad)
            for k in range(3)
        ]
        max_abs = max(abs(d) for d in deltas)
        rms = (sum(d * d for d in deltas) / len(deltas)) ** 0.5
        norm = (sum(v * v for row in official_grad for v in row)) ** 0.5
        rel = max_abs / norm if norm > 1.0e-14 else None

    if rust_total is None or rust["returncode"] != 0:
        status = "RUST_FAILED"
    elif official_total is None or official["returncode"] != 0:
        status = "OFFICIAL_FAILED"
    elif max_abs is None:
        status = "NO_GRADIENT"
    elif max_abs <= grad_threshold:
        status = "PASS"
    else:
        status = "GRAD_DIFF"

    with xyz.open(encoding="utf-8") as handle:
        atoms = int(handle.readline().strip())

    return {
        "case": case.name,
        "group": case.group,
        "atoms": str(atoms),
        "charge": str(case.charge),
        "uhf": "" if case.uhf is None else str(case.uhf),
        "rust_total_hartree": fmt(rust_total, "{:.12f}"),
        "official_total_hartree": fmt(official_total, "{:.12f}"),
        "delta_energy_hartree": fmt(d_energy, "{:+.6e}"),
        "grad_max_abs_delta": fmt(max_abs, "{:.6e}"),
        "grad_rms_delta": fmt(rms, "{:.6e}"),
        "official_grad_norm": fmt(norm, "{:.6e}"),
        "grad_rel_delta": fmt(rel, "{:.6e}"),
        "rust_returncode": str(rust["returncode"]),
        "official_returncode": str(official["returncode"]),
        "status": status,
    }


def fmt(value: object, spec: str) -> str:
    return spec.format(value) if isinstance(value, float) else ""


def print_row(row: dict[str, str]) -> None:
    print(
        f"{row['case']:<26} {row['atoms']:>4}  dE={row['delta_energy_hartree'] or '-':>13}"
        f"  max|dG|={row['grad_max_abs_delta'] or '-':>12}"
        f"  |G|={row['official_grad_norm'] or '-':>12}  {row['status']}"
    )


if __name__ == "__main__":
    sys.exit(main())
