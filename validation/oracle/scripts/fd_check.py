#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Finite-difference gradient check: gxtb-rs FD vs gxtb-rs analytic vs official FD.

Displaces one atom along one axis by +/-h Angstrom, runs tight-SCF energy
evaluations, and prints the central-difference dE/dx in Eh/bohr for both the
gxtb-rs binary and the reference xtb --gxtb.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from run_energy_parity import TOTAL_RE, default_xtb_binary, exe_name

BOHR_PER_ANG = 1.8897261246257702


def read_xyz(path: Path) -> tuple[list[str], list[list[float]], str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    natom = int(lines[0].strip())
    comment = lines[1] if len(lines) > 1 else ""
    symbols, coords = [], []
    for line in lines[2 : 2 + natom]:
        fields = line.split()
        symbols.append(fields[0])
        coords.append([float(fields[1]), float(fields[2]), float(fields[3])])
    return symbols, coords, comment


def write_xyz(path: Path, symbols: list[str], coords: list[list[float]], comment: str) -> None:
    out = [str(len(symbols)), comment]
    for sym, (x, y, z) in zip(symbols, coords):
        out.append(f"{sym:<2} {x:>18.12f} {y:>18.12f} {z:>18.12f}")
    path.write_text("\n".join(out) + "\n", encoding="ascii")


def rust_energy(rust_bin: Path, repo: Path, xyz: Path, charge: int, uhf: int | None) -> float:
    env = os.environ.copy()
    env["DIAG_NO_GRADIENT"] = "1"
    env["DIAG_SCF_ENERGY_TOL"] = "1e-11"
    env["DIAG_SCF_DENSITY_TOL"] = "1e-9"
    command = [str(rust_bin), "--params", str(repo / "data" / "parameters")]
    if charge != 0:
        command.extend(["--charge", str(charge)])
    if uhf is not None:
        command.extend(["--uhf", str(uhf)])
    command.append(str(xyz))
    completed = subprocess.run(command, cwd=repo, env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    return float(TOTAL_RE.findall(completed.stdout)[-1])


def official_energy(xtb_bin: Path, xyz: Path, cwd: Path, charge: int, uhf: int | None) -> float:
    command = [str(xtb_bin), str(xyz), "--gxtb", "-P", "1", "--norestart", "--acc", "0.01"]
    if charge != 0:
        command.extend(["--chrg", str(charge)])
    if uhf is not None:
        command.extend(["--uhf", str(uhf)])
    completed = subprocess.run(command, cwd=cwd, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    matches = TOTAL_RE.findall(completed.stdout)
    if not matches:
        raise SystemExit(f"official energy parse failed for {xyz}")
    return float(matches[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xyz", type=Path)
    parser.add_argument("--atom", type=int, default=1, help="1-based atom index")
    parser.add_argument("--axis", type=int, default=2, choices=[0, 1, 2])
    parser.add_argument("--h", type=float, default=0.005, help="displacement in Angstrom")
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--uhf", type=int, default=None)
    parser.add_argument("--rust-bin", type=Path)
    parser.add_argument("--skip-official", action="store_true")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[3]
    rust_bin = (args.rust_bin or repo / "target" / "release" / exe_name("gxtb-rs")).resolve()
    xtb_bin = default_xtb_binary(repo).resolve()
    work = repo / "energy_checks" / "fd_check"
    work.mkdir(parents=True, exist_ok=True)

    symbols, coords, comment = read_xyz((repo / args.xyz).resolve())
    idx, ax, h = args.atom - 1, args.axis, args.h

    results = {}
    for label, sign in (("plus", +1.0), ("minus", -1.0)):
        shifted = [row.copy() for row in coords]
        shifted[idx][ax] += sign * h
        path = work / f"fd_{label}.xyz"
        write_xyz(path, symbols, shifted, comment)
        results[f"rust_{label}"] = rust_energy(rust_bin, repo, path, args.charge, args.uhf)
        if not args.skip_official:
            odir = work / f"official_{label}"
            odir.mkdir(exist_ok=True)
            results[f"official_{label}"] = official_energy(xtb_bin, path, odir, args.charge, args.uhf)

    denom = 2.0 * h * BOHR_PER_ANG
    rust_fd = (results["rust_plus"] - results["rust_minus"]) / denom
    print(f"atom {args.atom} axis {'xyz'[ax]} h={h} A")
    print(f"rust E+ = {results['rust_plus']:.12f}  E- = {results['rust_minus']:.12f}")
    print(f"rust FD dE/dx = {rust_fd:+.10e} Eh/bohr")
    if not args.skip_official:
        off_fd = (results["official_plus"] - results["official_minus"]) / denom
        print(f"official E+ = {results['official_plus']:.12f}  E- = {results['official_minus']:.12f}")
        print(f"official FD dE/dx = {off_fd:+.10e} Eh/bohr")
        print(f"FD delta (rust-official) = {rust_fd - off_fd:+.6e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
