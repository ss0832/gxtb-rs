#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Compare gxtb-rs energies against the reference xtb --gxtb binary."""

from __future__ import annotations

import argparse
import ast
import csv
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


TOTAL_RE = re.compile(
    r"(?:TOTAL ENERGY|total energy|^total\s*=)\s+(-?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)",
    re.MULTILINE,
)
DISP_RE = re.compile(r"dispersion energy\s+(-?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)")
RUST_DISP_RE = re.compile(r"^dispersion\s*=\s*(-?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)", re.MULTILINE)
RUST_CHARGES_RE = re.compile(r"converged_charges\s*=\s*(\[[^\n]+\])")


@dataclass(frozen=True)
class EnergyCase:
    name: str
    xyz: str
    group: str = "base"
    charge: int = 0
    uhf: int | None = None


CASES = [
    EnergyCase("water", "validation/oracle/parity_cases/water.xyz"),
    EnergyCase("phosphine", "validation/oracle/parity_cases/phosphine.xyz"),
    EnergyCase("uranium_hexafluoride", "validation/oracle/parity_cases/uranium_hexafluoride.xyz"),
    EnergyCase("benzene", "validation/oracle/parity_cases/benzene.xyz"),
    EnergyCase("ethane", "validation/oracle/parity_cases/ethane.xyz"),
    EnergyCase("ferrocene", "validation/oracle/parity_cases/ferrocene.xyz"),
    EnergyCase("vanadocene", "validation/oracle/parity_cases/metallocenes/vanadocene.xyz", "metallocenes", uhf=3),
    EnergyCase("chromocene", "validation/oracle/parity_cases/metallocenes/chromocene.xyz", "metallocenes", uhf=2),
    EnergyCase("manganocene", "validation/oracle/parity_cases/metallocenes/manganocene.xyz", "metallocenes", uhf=5),
    EnergyCase("cobaltocene", "validation/oracle/parity_cases/metallocenes/cobaltocene.xyz", "metallocenes", uhf=1),
    EnergyCase("nickelocene", "validation/oracle/parity_cases/metallocenes/nickelocene.xyz", "metallocenes", uhf=2),
    EnergyCase("ammonium_cation", "validation/oracle/parity_cases/charged/ammonium.xyz", "charged", charge=1),
    EnergyCase("hydronium_cation", "validation/oracle/parity_cases/charged/hydronium.xyz", "charged", charge=1),
    EnergyCase("hydroxide_anion", "validation/oracle/parity_cases/charged/hydroxide.xyz", "charged", charge=-1),
    EnergyCase("formate_anion", "validation/oracle/parity_cases/charged/formate.xyz", "charged", charge=-1),
    EnergyCase("nitrate_anion", "validation/oracle/parity_cases/charged/nitrate.xyz", "charged", charge=-1),
    # Heavy-element coordination complexes: 5d (Pt), 4f (Ln), 5f (An); mixed
    # charge and open/closed shell to exercise the q-vSZP basis + SCC across the
    # bottom of the periodic table.
    EnergyCase("cisplatin", "validation/oracle/parity_cases/cisplatin.xyz", "complexes"),
    EnergyCase("tetrachloroplatinate", "validation/oracle/parity_cases/tetrachloroplatinate.xyz", "complexes", charge=-2),
    EnergyCase("hexachloroplatinate", "validation/oracle/parity_cases/hexachloroplatinate.xyz", "complexes", charge=-2),
    EnergyCase("lanthanum_trichloride", "validation/oracle/parity_cases/lanthanum_trichloride.xyz", "complexes"),
    EnergyCase("gadolinium_trichloride", "validation/oracle/parity_cases/gadolinium_trichloride.xyz", "complexes", uhf=7),
    EnergyCase("lutetium_trifluoride", "validation/oracle/parity_cases/lutetium_trifluoride.xyz", "complexes"),
    EnergyCase("thorium_tetrachloride", "validation/oracle/parity_cases/thorium_tetrachloride.xyz", "complexes"),
    EnergyCase("uranium_tetrachloride", "validation/oracle/parity_cases/uranium_tetrachloride.xyz", "complexes", uhf=2),
    EnergyCase("uranyl", "validation/oracle/parity_cases/uranyl.xyz", "complexes", charge=2),
    # Extended coverage: main-group hydrides, hypervalent S/P, group 13/14,
    # ionic alkali/alkaline-earth, 3d metals + carbonyls, heavy p-block,
    # open-shell p-block radicals, and a hydrogen-bonded dimer.
    EnergyCase("hydrogen_chloride", "validation/oracle/parity_cases/extended/hydrogen_chloride.xyz", "extended"),
    EnergyCase("hydrogen_iodide", "validation/oracle/parity_cases/extended/hydrogen_iodide.xyz", "extended"),
    EnergyCase("lithium_hydride", "validation/oracle/parity_cases/extended/lithium_hydride.xyz", "extended"),
    EnergyCase("hydrogen_sulfide", "validation/oracle/parity_cases/extended/hydrogen_sulfide.xyz", "extended"),
    EnergyCase("hydrogen_peroxide", "validation/oracle/parity_cases/extended/hydrogen_peroxide.xyz", "extended"),
    EnergyCase("carbon_dioxide", "validation/oracle/parity_cases/extended/carbon_dioxide.xyz", "extended"),
    EnergyCase("hydrogen_cyanide", "validation/oracle/parity_cases/extended/hydrogen_cyanide.xyz", "extended"),
    EnergyCase("sulfur_dioxide", "validation/oracle/parity_cases/extended/sulfur_dioxide.xyz", "extended"),
    EnergyCase("sulfur_hexafluoride", "validation/oracle/parity_cases/extended/sulfur_hexafluoride.xyz", "extended"),
    EnergyCase("phosphorus_pentafluoride", "validation/oracle/parity_cases/extended/phosphorus_pentafluoride.xyz", "extended"),
    EnergyCase("boron_trifluoride", "validation/oracle/parity_cases/extended/boron_trifluoride.xyz", "extended"),
    EnergyCase("diborane", "validation/oracle/parity_cases/extended/diborane.xyz", "extended"),
    EnergyCase("aluminium_trichloride", "validation/oracle/parity_cases/extended/aluminium_trichloride.xyz", "extended"),
    EnergyCase("silane", "validation/oracle/parity_cases/extended/silane.xyz", "extended"),
    EnergyCase("tin_tetrachloride", "validation/oracle/parity_cases/extended/tin_tetrachloride.xyz", "extended"),
    EnergyCase("sodium_chloride", "validation/oracle/parity_cases/extended/sodium_chloride.xyz", "extended"),
    EnergyCase("magnesium_dichloride", "validation/oracle/parity_cases/extended/magnesium_dichloride.xyz", "extended"),
    EnergyCase("titanium_tetrachloride", "validation/oracle/parity_cases/extended/titanium_tetrachloride.xyz", "extended"),
    EnergyCase("zinc_dichloride", "validation/oracle/parity_cases/extended/zinc_dichloride.xyz", "extended"),
    EnergyCase("chromium_hexacarbonyl", "validation/oracle/parity_cases/extended/chromium_hexacarbonyl.xyz", "extended"),
    EnergyCase("nickel_tetracarbonyl", "validation/oracle/parity_cases/extended/nickel_tetracarbonyl.xyz", "extended"),
    EnergyCase("dioxygen_triplet", "validation/oracle/parity_cases/extended/dioxygen_triplet.xyz", "extended", uhf=2),
    EnergyCase("nitrogen_dioxide_radical", "validation/oracle/parity_cases/extended/nitrogen_dioxide_radical.xyz", "extended", uhf=1),
    EnergyCase("water_dimer", "validation/oracle/parity_cases/extended/water_dimer.xyz", "extended"),
    EnergyCase("hydrogen_selenide", "validation/oracle/parity_cases/qa/hydrogen_selenide.xyz", "qa"),
    EnergyCase("arsine", "validation/oracle/parity_cases/qa/arsine.xyz", "qa"),
    EnergyCase("bromine_trifluoride", "validation/oracle/parity_cases/qa/bromine_trifluoride.xyz", "qa"),
    EnergyCase("hydrogen_telluride", "validation/oracle/parity_cases/qa/hydrogen_telluride.xyz", "qa"),
    EnergyCase("calcium_dichloride", "validation/oracle/parity_cases/qa/calcium_dichloride.xyz", "qa"),
    EnergyCase("barium_dichloride", "validation/oracle/parity_cases/qa/barium_dichloride.xyz", "qa"),
    EnergyCase("molybdenum_hexacarbonyl", "validation/oracle/parity_cases/qa/molybdenum_hexacarbonyl.xyz", "qa"),
    EnergyCase("ruthenium_tetroxide", "validation/oracle/parity_cases/qa/ruthenium_tetroxide.xyz", "qa"),
    EnergyCase("palladium_dichloride", "validation/oracle/parity_cases/qa/palladium_dichloride.xyz", "qa"),
    EnergyCase("silver_chloride", "validation/oracle/parity_cases/qa/silver_chloride.xyz", "qa"),
    EnergyCase("cadmium_dichloride", "validation/oracle/parity_cases/qa/cadmium_dichloride.xyz", "qa"),
    EnergyCase("tungsten_hexafluoride", "validation/oracle/parity_cases/qa/tungsten_hexafluoride.xyz", "qa"),
    EnergyCase("gold_chloride", "validation/oracle/parity_cases/qa/gold_chloride.xyz", "qa"),
    EnergyCase("mercury_dichloride", "validation/oracle/parity_cases/qa/mercury_dichloride.xyz", "qa"),
    EnergyCase("water_distorted", "validation/oracle/parity_cases/qa/water_distorted.xyz", "qa"),
    EnergyCase("ammonia_distorted", "validation/oracle/parity_cases/qa/ammonia_distorted.xyz", "qa"),
    EnergyCase("water_cluster_17", "validation/oracle/parity_cases/large/water_cluster_17.xyz", "large"),
    EnergyCase("octadecane", "validation/oracle/parity_cases/large/octadecane.xyz", "large"),
    EnergyCase("fullerene_c60", "validation/oracle/parity_cases/large/fullerene_c60.xyz", "large"),
    # Non-equilibrium (distorted) 20+ atom structures: torsion + stretch,
    # compressed cluster, MD-like jitter, stretched/slipped TM sandwich.
    EnergyCase("biphenyl_twisted", "validation/oracle/parity_cases/noneq/biphenyl_twisted.xyz", "noneq"),
    EnergyCase("water8_compressed", "validation/oracle/parity_cases/noneq/water8_compressed.xyz", "noneq"),
    EnergyCase("octane_jittered", "validation/oracle/parity_cases/noneq/octane_jittered.xyz", "noneq"),
    EnergyCase("ferrocene_stretched", "validation/oracle/parity_cases/noneq/ferrocene_stretched.xyz", "noneq"),
    # Second non-equilibrium set (different distortion vectors): mid-bond
    # dissociation, pi-stack compression, charged distorted H-bond cluster,
    # stretched disulfide with jitter.
    EnergyCase("hexane_midbond_stretched", "validation/oracle/parity_cases/noneq2/hexane_midbond_stretched.xyz", "noneq2"),
    EnergyCase("pyridine_stack_compressed", "validation/oracle/parity_cases/noneq2/pyridine_stack_compressed.xyz", "noneq2"),
    EnergyCase("ammonium_water_cluster", "validation/oracle/parity_cases/noneq2/ammonium_water_cluster.xyz", "noneq2", charge=1),
    EnergyCase("disulfide_stretched", "validation/oracle/parity_cases/noneq2/disulfide_stretched.xyz", "noneq2"),
    # Third non-equilibrium set (25+ atoms): backbone curvature, compressed
    # H-bond wire, close CH-pi T-dimer, twisted/stretched TM sandwich.
    EnergyCase("decane_coiled", "validation/oracle/parity_cases/noneq3/decane_coiled.xyz", "noneq3"),
    EnergyCase("water10_wire_compressed", "validation/oracle/parity_cases/noneq3/water10_wire_compressed.xyz", "noneq3"),
    EnergyCase("toluene_dimer_tshape_close", "validation/oracle/parity_cases/noneq3/toluene_dimer_tshape_close.xyz", "noneq3"),
    EnergyCase("dibenzenechromium_distorted", "validation/oracle/parity_cases/noneq3/dibenzenechromium_distorted.xyz", "noneq3"),
]

FIELDNAMES = [
    "case",
    "group",
    "atoms",
    "charge",
    "uhf",
    "rust_total_hartree",
    "official_total_hartree",
    "delta_hartree",
    "abs_delta_hartree",
    "rust_dispersion_hartree",
    "official_dispersion_hartree",
    "charge_max_abs_delta",
    "charge_rms_delta",
    "rust_returncode",
    "official_returncode",
    "status",
    "xyz",
    "rust_output",
    "official_output",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=[case.name for case in CASES], help="case name to run; repeatable")
    parser.add_argument("--set", choices=["base", "metallocenes", "charged", "complexes", "extended", "qa", "large", "noneq", "noneq2", "noneq3", "all"], default="base", help="case group to run when --case is not specified")
    parser.add_argument("--rust-bin", type=Path, help="path to the gxtb-rs executable")
    parser.add_argument("--xtb-bin", type=Path, help="path to reference xtb.exe")
    parser.add_argument("--out", type=Path, default=Path("energy_checks/energy_parity_latest.csv"))
    parser.add_argument("--workdir", type=Path, default=Path("energy_checks/energy_parity_runs"))
    parser.add_argument("--threshold", type=float, default=1.0e-6)
    parser.add_argument("--fail-on-threshold", action="store_true")
    parser.add_argument("--keep-gradient", action="store_true", help="do not set DIAG_NO_GRADIENT for Rust energy-only runs")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[3]
    rust_bin = (args.rust_bin or repo / "target" / "release" / exe_name("gxtb-rs")).resolve()
    xtb_bin = (args.xtb_bin or default_xtb_binary(repo)).resolve()
    selected = select_cases(args.case, args.set)
    if not selected:
        raise SystemExit("no cases selected")

    if not rust_bin.exists():
        raise SystemExit(f"Rust executable not found: {rust_bin}")
    if not xtb_bin.exists():
        raise SystemExit(f"reference xtb executable not found: {xtb_bin}")

    rows = []
    run_root = (repo / args.workdir).resolve()
    run_root.mkdir(parents=True, exist_ok=True)

    for case in selected:
        xyz = (repo / case.xyz).resolve()
        if not xyz.exists():
            raise SystemExit(f"missing XYZ for {case.name}: {xyz}")
        case_dir = run_root / case.name
        case_dir.mkdir(parents=True, exist_ok=True)

        rust = run_rust(rust_bin, repo, xyz, case, case_dir, args.keep_gradient)
        official = run_official(xtb_bin, xyz, case, case_dir)
        diff = None
        if rust["total"] is not None and official["total"] is not None:
            diff = rust["total"] - official["total"]
        charge_delta = compare_charges(rust.get("charges"), official.get("charges"))
        rows.append(
            {
                "case": case.name,
                "group": case.group,
                "atoms": first_line_int(xyz),
                "charge": case.charge,
                "uhf": "" if case.uhf is None else case.uhf,
                "rust_total_hartree": fmt_optional_fixed(rust["total"]),
                "official_total_hartree": fmt_optional_fixed(official["total"]),
                "delta_hartree": fmt_optional_sci(diff),
                "abs_delta_hartree": fmt_optional_sci(None if diff is None else abs(diff)),
                "rust_dispersion_hartree": fmt_optional(rust.get("dispersion")),
                "official_dispersion_hartree": fmt_optional(official.get("dispersion")),
                "charge_max_abs_delta": fmt_optional_sci(charge_delta["max_abs"]),
                "charge_rms_delta": fmt_optional_sci(charge_delta["rms"]),
                "rust_returncode": rust["returncode"],
                "official_returncode": official["returncode"],
                "status": classify_status(rust, official, diff, args.threshold),
                "xyz": str(xyz),
                "rust_output": rust["output"],
                "official_output": official["output"],
            }
        )

    out = (repo / args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print_table(rows, args.threshold)
    print(f"csv = {out}")
    if args.fail_on_threshold and any(row["status"] != "PASS" for row in rows):
        return 1
    return 0


def select_cases(names: list[str] | None, group: str) -> list[EnergyCase]:
    if names is not None:
        wanted = set(names)
        return [case for case in CASES if case.name in wanted]
    if group == "all":
        return CASES.copy()
    return [case for case in CASES if case.group == group]


def exe_name(stem: str) -> str:
    return stem + ".exe" if os.name == "nt" else stem


def default_xtb_binary(repo: Path) -> Path:
    candidates = [
        repo / "_reference_binary" / "xtb-bleed-windows" / "bin" / "xtb.exe",
        repo.parents[2] / "_reference_binary" / "xtb-bleed-windows" / "bin" / "xtb.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def run_rust(
    rust_bin: Path,
    repo: Path,
    xyz: Path,
    case: EnergyCase,
    cwd: Path,
    keep_gradient: bool,
) -> dict[str, object]:
    env = os.environ.copy()
    if not keep_gradient:
        env["DIAG_NO_GRADIENT"] = "1"
    env["DIAG_PRINT_CHARGES"] = "1"
    command = [str(rust_bin), "--params", str(repo / "data" / "parameters")]
    if case.charge != 0:
        command.extend(["--charge", str(case.charge)])
    if case.uhf is not None:
        command.extend(["--uhf", str(case.uhf)])
    command.append(str(xyz))
    completed = subprocess.run(
        command,
        cwd=repo,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    output = cwd / "rust.out"
    output.write_text(completed.stdout, encoding="utf-8", errors="replace")
    return {
        "returncode": completed.returncode,
        "total": parse_optional(TOTAL_RE, completed.stdout),
        "dispersion": parse_optional(RUST_DISP_RE, completed.stdout),
        "charges": parse_rust_charges(completed.stdout),
        "output": str(output),
    }


def run_official(xtb_bin: Path, xyz: Path, case: EnergyCase, cwd: Path) -> dict[str, object]:
    command = [str(xtb_bin), str(xyz), "--gxtb", "-P", "1", "--norestart"]
    if case.charge != 0:
        command.extend(["--chrg", str(case.charge)])
    if case.uhf is not None:
        command.extend(["--uhf", str(case.uhf)])
    completed = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    output = cwd / "xtb.out"
    output.write_text(completed.stdout, encoding="utf-8", errors="replace")
    return {
        "returncode": completed.returncode,
        "total": parse_optional(TOTAL_RE, completed.stdout),
        "dispersion": parse_optional(DISP_RE, completed.stdout),
        "charges": parse_official_charges(output.parent / "charges"),
        "output": str(output),
    }


def parse_optional(pattern: re.Pattern[str], text: str) -> float | None:
    matches = pattern.findall(text)
    if not matches:
        return None
    return float(matches[-1])


def parse_rust_charges(text: str) -> list[float] | None:
    matches = RUST_CHARGES_RE.findall(text)
    if not matches:
        return None
    try:
        parsed = ast.literal_eval(matches[-1])
    except (SyntaxError, ValueError):
        return None
    if not isinstance(parsed, list):
        return None
    charges = []
    for value in parsed:
        if not isinstance(value, (int, float)):
            return None
        charges.append(float(value))
    return charges


def parse_official_charges(path: Path) -> list[float] | None:
    if not path.exists():
        return None
    charges = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            charges.append(float(stripped.split()[0]))
        except (ValueError, IndexError):
            return None
    return charges or None


def compare_charges(
    rust_charges: object,
    official_charges: object,
) -> dict[str, float | None]:
    if not isinstance(rust_charges, list) or not isinstance(official_charges, list):
        return {"max_abs": None, "rms": None}
    if len(rust_charges) != len(official_charges) or not rust_charges:
        return {"max_abs": None, "rms": None}
    deltas = [float(r) - float(o) for r, o in zip(rust_charges, official_charges)]
    max_abs = max(abs(delta) for delta in deltas)
    rms = (sum(delta * delta for delta in deltas) / len(deltas)) ** 0.5
    return {"max_abs": max_abs, "rms": rms}


def first_line_int(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return int(handle.readline().strip())


def fmt_optional(value: float | None) -> str:
    return "" if value is None else f"{value:.15e}"


def fmt_optional_fixed(value: float | None) -> str:
    return "" if value is None else f"{value:.15f}"


def fmt_optional_sci(value: float | None) -> str:
    return "" if value is None else f"{value:.15e}"


def classify_status(
    rust: dict[str, object],
    official: dict[str, object],
    diff: float | None,
    threshold: float,
) -> str:
    if rust["total"] is None:
        return "RUST_FAILED"
    if official["total"] is None:
        return "OFFICIAL_FAILED"
    if rust["returncode"] != 0:
        return "RUST_NONZERO"
    if official["returncode"] != 0:
        return "OFFICIAL_NONZERO"
    assert diff is not None
    return "PASS" if abs(diff) <= threshold else "FAIL"


def print_table(rows: list[dict[str, str]], threshold: float) -> None:
    print(f"threshold = {threshold:.1e} Eh")
    print("case                     atoms   delta/Eh          max|dq|       status")
    for row in rows:
        delta = row["delta_hartree"]
        delta_text = f"{float(delta):+.9e}" if delta else " " * 13
        charge_text = (
            f"{float(row['charge_max_abs_delta']):.3e}"
            if row["charge_max_abs_delta"]
            else " " * 9
        )
        print(
            f"{row['case']:<24} {row['atoms']:>5}   "
            f"{delta_text}   {charge_text}   {row['status']}"
        )


if __name__ == "__main__":
    sys.exit(main())
