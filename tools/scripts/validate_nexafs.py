#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Evaluate localized-core spectra against external data, without fitting or energy shifts.

Pass an unpacked XABOOM supplement and the original EELSDB spectra as described
in docs/nexafs.md. Input reference files are read only. The JSON includes site
and peak selection, resolved lines and finite-cell convergence information.
"""

import argparse
import itertools
import json
import math
import re
import subprocess
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# Small molecules in the published ordering. Each selected element is unique
# or has symmetry-equivalent sites. No choice depends on a computed spectrum.
MOLECULES = {
    1: "CN",
    2: "CN",
    3: "CO",
    4: "C",
    5: "CO",
    6: "NO",
}
ELEMENT = {"C": 6, "N": 7, "O": 8}


def xaboom_rows(path):
    with zipfile.ZipFile(path) as z:
        strings = [
            "".join(item.itertext())
            for item in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
    result = {}
    for row in sheet.findall(".//{*}row"):
        cells = {}
        for cell in row:
            val = cell.find("{*}v")
            if val is None:
                continue
            col = cell.get("r").rstrip("0123456789")
            cells[col] = strings[int(val.text)] if cell.get("t") == "s" else val.text
        label = re.match(r"^(\d+)_", cells.get("A", ""))
        if label and cells.get("B") in ELEMENT:
            result[int(label[1]), cells["B"]] = [
                float(cells[col]) for col in ("M", "N")
            ]
    return result


def spectrum(args, xyz, site, polarization=None, mesh=None, energy_range=None):
    cmd = [
        str(args.binary),
        str(xyz),
        "--params",
        str(args.params),
        "--nexafs",
        "--nexafs-absorber",
        str(site),
        "--nexafs-width",
        str(args.width),
    ]
    if polarization is not None:
        cmd += ["--nexafs-polarization", ",".join(map(str, polarization))]
    if mesh is not None:
        cmd += ["--nexafs-cell", *map(str, mesh)]
    if energy_range is not None:
        cmd += [
            "--nexafs-range",
            ",".join(map(str, energy_range)),
            "--nexafs-step",
            str(args.periodic_step),
        ]
    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=False)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or proc.stdout[-350:])
    rows = []
    grid = []
    reading_grid = False
    converged = None
    residual = None
    for row in proc.stdout.splitlines():
        if row.startswith("# replication"):
            converged = "; converged true;" in row
            residual = float(row.rsplit(" ", 1)[-1])
        elif row.startswith("# line "):
            rows.append([float(v) for v in row.split()[5:]])
        elif row.startswith("# energy/eV "):
            reading_grid = True
        elif reading_grid:
            fields = row.split()
            if len(fields) != 2:
                reading_grid = False
            else:
                try:
                    grid.append([float(v) for v in fields])
                except ValueError:
                    reading_grid = False
    if converged is None or not rows or not grid:
        raise RuntimeError("CLI omitted NEXAFS lines, grid or convergence diagnostics")
    return np.array(rows), np.array(grid), converged, residual


def pi_group(rows, linear):
    # Group symmetry-degenerate sticks before resolving their direction.
    threshold = 1e-6 * max(sum(line[2:5]) for line in rows)
    for _, entries in itertools.groupby(rows, key=lambda line: round(line[0], 4)):
        group = np.array(list(entries))
        total = group[:, 2:5].sum()
        transverse = group[:, 5].sum()
        if total > threshold and transverse / total > (0.40 if linear else 0.85):
            return {
                "energy_ev": float(group[:, 0].mean()),
                "members": len(group),
                "isotropic_strength_sum": float(total / 3),
                "isotropic_strength_per_member": float(total / (3 * len(group))),
                "polarized_fraction": float(transverse / total),
            }
    raise ValueError("no dipole-allowed pi manifold found")


def molecular_cases(args, work):
    results = []
    refs = xaboom_rows(args.xaboom / "compilation.xlsx")
    files = {i: next((args.xaboom / "xyz").glob(f"{i:02d}_*.xyz")) for i in MOLECULES}
    n2 = work / "n2.xyz"
    n2.write_text("2\nGas-phase nitrogen; bond length 1.098 A\nN 0 0 0\nN 0 0 1.098\n")
    for idx, species in {**MOLECULES, 0: "N"}.items():
        path = files[idx] if idx else n2
        atoms = [
            line.split() for line in path.read_text().splitlines()[2:] if line.strip()
        ]
        xyz = np.array([list(map(float, row[1:4])) for row in atoms])
        _, singular, directions = np.linalg.svd(
            xyz - xyz.mean(axis=0), full_matrices=True
        )
        linear = singular[1] < 1e-6
        for z in species:
            site = next(i for i, row in enumerate(atoms, 1) if row[0] == z)
            case = {"name": path.stem, "element": z, "site": site}
            try:
                rows, _, ok, residual = spectrum(args, path, site, directions[-1])
                case.update(pi_group(rows, linear), converged=ok, scf_residual=residual)
                if idx:
                    case["eom_ccsd_energy_ev"], case["eom_ccsd_oscillator_strength"] = (
                        refs[idx, z]
                    )
                if idx == 3 or idx == 0:
                    case["gas_experiment_ev"] = {"C": 287.40, "N": 401.10, "O": 534.20}[
                        z
                    ]
            except (RuntimeError, ValueError) as exc:
                case["error"] = str(exc)
            results.append(case)
    return results


def crystal(work, name):
    if name in ("diamond", "cBN", "MgO"):
        a = {"diamond": 3.567, "cBN": 3.615, "MgO": 4.212}[name]
        cell = a / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        f = 0.5 if name == "MgO" else 0.25
        positions = [[0.0, 0.0, 0.0], [f, f, f]]
        symbols = {"diamond": ["C", "C"], "cBN": ["B", "N"], "MgO": ["Mg", "O"]}[name]
    else:
        a, c = 2.504, 6.661
        cell = np.array([[a, 0, 0], [-a / 2, 3**0.5 * a / 2, 0], [0, 0, c]])
        symbols = ["B", "N", "N", "B"]
        positions = [[0, 0, 0], [1 / 3, 2 / 3, 0], [0, 0, 0.5], [1 / 3, 2 / 3, 0.5]]
    lattice = " ".join(str(v) for v in cell.flatten())
    output = work / (name + ".xyz")
    with output.open("w") as stream:
        print(len(symbols), file=stream)
        print(f'Lattice="{lattice}" pbc="T T T"', file=stream)
        for symbol, pos in zip(symbols, np.array(positions) @ cell):
            print(symbol, *pos, file=stream)
    return output


def peaks(x, y, lo, hi):
    # Sample local maxima in energy order; reject shoulders below 5% of the
    # largest peak and features separated by less than one resolution element.
    mask = (x >= lo) & (x <= hi)
    x, y = x[mask], y[mask]
    if len(y) < 3:
        return []
    maxima = [
        i
        for i in range(1, len(y) - 1)
        if y[i] >= y[i - 1] and y[i] > y[i + 1] and y[i] >= 0.05 * y.max()
    ]
    kept = []
    for i in sorted(maxima, key=lambda i: -y[i]):
        if all(abs(x[i] - x[j]) >= 1.5 for j in kept):
            kept.append(i)
    return [[float(x[i]), float(y[i] / y.max())] for i in sorted(kept)[:3]]


def measured_peaks(path, pre, window, background):
    lines = path.read_text(errors="replace").splitlines()
    points = [
        line.split(",")
        for line in lines
        if line.strip() and not line.startswith("#") and "," in line
    ]
    x, y = np.array(points, dtype=float).T
    baseline = (x >= pre[0]) & (x <= pre[1])
    if background == "constant":
        # The cBN pre-edge signal fluctuates about zero. Removing its mean
        # preserves the measured relative peak heights and positions.
        corrected = y - y[baseline].mean()
    else:
        if np.any(y[baseline] <= 0):
            raise ValueError(f"nonpositive pre-edge counts for power-law fit: {path}")
        slope, offset = np.polyfit(np.log(x[baseline]), np.log(y[baseline]), 1)
        corrected = y - np.exp(offset) * x**slope
    # Smooth the measured samples to suppress individual-channel shot noise.
    sigma = 0.5 / np.median(np.diff(x))
    t = np.arange(-int(np.ceil(4 * sigma)), int(np.ceil(4 * sigma)) + 1)
    kernel = np.exp(-0.5 * (t / sigma) ** 2)
    return peaks(x, np.convolve(corrected, kernel / kernel.sum(), mode="same"), *window)


def periodic_cases(args, work):
    results = []
    for name, z, site, pre, window, background in [
        ("diamond", "C", 1, (268, 280), (288, 312), "power law"),
        ("cBN", "N", 2, (382, 395), (398, 425), "constant"),
        ("hBN", "N", 2, (377, 393), (396, 422), "power law"),
        ("MgO", "O", 2, (505, 525), (530, 557), "power law"),
    ]:
        if name not in args.materials:
            continue
        path = crystal(work, name)
        measurement = measured_peaks(
            args.eels / (name + ".msa"), pre, window, background
        )
        for mesh in args.mesh:
            atom_count = int(path.read_text().partition("\n")[0]) * math.prod(mesh)
            case = {
                "name": name,
                "element": z,
                "site": site,
                "mesh": mesh,
                "measured_peaks_ev_relative": measurement,
                "background": background,
                "pre_edge_ev": pre,
                "measured_window_ev": window,
                "predicted_window_ev": window,
                "step_ev": args.periodic_step,
                "fwhm_ev": args.width,
                "supercell_atoms": atom_count,
                "folded_primitive_weight": 1 / math.prod(mesh),
            }
            start = time.monotonic()
            try:
                rows, grid, ok, residual = spectrum(
                    args,
                    path,
                    site,
                    mesh=mesh,
                    energy_range=(window[0] - 2, window[1] + 2),
                )
                bright = rows[rows[:, 5] > rows[:, 5].max() * 1e-5]
                onset = float(bright[0, 0])
                first_group = rows[np.abs(rows[:, 0] - onset) < 1e-4, 2:5].sum(axis=0)
                group_sum = float(first_group.sum())
                in_window = rows[(rows[:, 0] >= window[0]) & (rows[:, 0] <= window[1])]
                case.update(
                    converged=ok,
                    scf_residual=residual,
                    lowest_bright_ev=onset,
                    predicted_peaks_ev_relative=peaks(*grid.T, *window),
                    first_manifold_strength_xyz=first_group.tolist(),
                    first_manifold_polarization_fraction=(
                        first_group / group_sum
                    ).tolist(),
                    discrete_strength_per_absorber=float(rows[:, 5].sum()),
                    discrete_strength_in_window_per_absorber=float(
                        in_window[:, 5].sum()
                    ),
                    low_bright_poles=bright[:12, [0, 2, 3, 4, 5]].tolist(),
                )
                if args.include_periodic_grid and ok:
                    case["calculated_spectrum"] = {
                        "grid_energy_ev": grid[:, 0].tolist(),
                        "grid_strength_per_ev": grid[:, 1].tolist(),
                        "transition_energy_ev": rows[:, 0].tolist(),
                        "transition_strength_xyz": rows[:, 2:5].tolist(),
                        "transition_strength": rows[:, 5].tolist(),
                    }
            except (RuntimeError, ValueError, IndexError) as exc:
                case["error"] = str(exc)
            case["elapsed_seconds"] = time.monotonic() - start
            results.append(case)
    return results


def mean_absolute(values):
    return float(np.mean(np.abs(values))) if values else None


def diagnostics(out):
    result = {}
    for phase, rows in out.items():
        by_element = defaultdict(list)
        for row in rows:
            by_element[row["element"]].append(row)
        for element, entries in by_element.items():
            ok = [r for r in entries if r.get("converged")]
            if phase == "molecular":
                benchmarks = [r for r in ok if "eom_ccsd_energy_ev" in r]
                gas = [r for r in ok if "gas_experiment_ev" in r]
                e = [r["energy_ev"] - r["eom_ccsd_energy_ev"] for r in benchmarks]
                f = [
                    r["isotropic_strength_per_member"]
                    - r["eom_ccsd_oscillator_strength"]
                    for r in benchmarks
                ]
                shifts = [a - b for a, b in itertools.combinations(e, 2)]
                ranks = [
                    np.sign(
                        a["eom_ccsd_oscillator_strength"]
                        - b["eom_ccsd_oscillator_strength"]
                    )
                    == np.sign(
                        a["isotropic_strength_per_member"]
                        - b["isotropic_strength_per_member"]
                    )
                    for a, b in itertools.combinations(benchmarks, 2)
                ]
                result[f"{phase} {element}"] = {
                    "converged": len(ok),
                    "attempted": len(entries),
                    "eom_ccsd_cases": len(benchmarks),
                    "eom_ccsd_mae_ev": mean_absolute(e),
                    "pairwise_chemical_shift_mae_ev": mean_absolute(shifts),
                    "oscillator_strength_mae_per_member": mean_absolute(f),
                    "relative_strength_order_fraction": float(np.mean(ranks))
                    if ranks
                    else None,
                    "gas_cases": len(gas),
                    "gas_mae_ev": mean_absolute(
                        [r["energy_ev"] - r["gas_experiment_ev"] for r in gas]
                    ),
                }
            else:
                for mesh, group in itertools.groupby(
                    sorted(entries, key=lambda r: r["mesh"]), lambda r: r["mesh"]
                ):
                    group = list(group)
                    ok = [
                        r
                        for r in group
                        if r.get("converged")
                        and r["predicted_peaks_ev_relative"]
                        and r["measured_peaks_ev_relative"]
                    ]
                    errors = [
                        r["predicted_peaks_ev_relative"][0][0]
                        - r["measured_peaks_ev_relative"][0][0]
                        for r in ok
                    ]
                    result[f"{phase} {element} {mesh}"] = {
                        "comparable": len(ok),
                        "attempted": len(group),
                        "first_peak_mae_ev": mean_absolute(errors),
                        "pairwise_phase_shift_mae_ev": mean_absolute(
                            [a - b for a, b in itertools.combinations(errors, 2)]
                        ),
                    }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", required=True, type=Path)
    p.add_argument("--params", type=Path, default=ROOT / "data/parameters")
    p.add_argument("--xaboom", type=Path)
    p.add_argument("--eels", type=Path)
    materials = ["diamond", "cBN", "hBN", "MgO"]
    p.add_argument("--materials", nargs="+", default=materials, choices=materials)
    p.add_argument("--width", type=float, default=1.5)
    p.add_argument(
        "--periodic-step",
        type=float,
        default=0.05,
        help="bulk display grid spacing in eV",
    )
    p.add_argument(
        "--include-periodic-grid",
        action="store_true",
        help="include the complete calculated periodic spectrum and pole strengths",
    )
    p.add_argument(
        "--mesh",
        nargs="+",
        default=[[1, 1, 1], [2, 2, 2]],
        type=lambda v: [int(n) for n in v.split(",")],
    )
    args = p.parse_args()
    args.binary = args.binary.resolve()
    if not math.isfinite(args.periodic_step) or args.periodic_step <= 0:
        p.error("--periodic-step must be finite and positive")
    if any(len(mesh) != 3 or min(mesh) < 1 for mesh in args.mesh):
        p.error("each --mesh entry must have three positive factors")
    if not (args.xaboom or args.eels):
        p.error("supply --xaboom or --eels")
    with tempfile.TemporaryDirectory() as work:
        out = {}
        if args.xaboom:
            out["molecular"] = molecular_cases(args, Path(work))
        if args.eels:
            out["periodic"] = periodic_cases(args, Path(work))
        out["summary"] = diagnostics(out)
        print(json.dumps(out, indent=2, allow_nan=False))
