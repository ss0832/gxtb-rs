# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Isothermal molecular polarizability against independent finite-field SCFs."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from gxtb_rs import gxtb_native, gxtb_rs
from gxtb_rs.gxtb_ase import Bohr, GxTB


def canonical_occupations(energies, electrons: int, capacity: int) -> np.ndarray:
    """Independent bisection at the fixed particle count and 20,000 K."""
    kt = 20000.0 * 3.166808578545117e-6
    energy = np.asarray(energies)
    lo, hi = min(energy) - 40 * kt, max(energy) + 40 * kt
    for _ in range(100):
        mu = 0.5 * (lo + hi)
        f = capacity / (1.0 + np.exp((energy - mu) / kt))
        if f.sum() < electrons:
            lo = mu
        else:
            hi = mu
    return capacity / (1.0 + np.exp((energy - 0.5 * (lo + hi)) / kt))


@pytest.mark.parametrize(("center", "spin"), [(8, 0), (7, 1)])
def test_thermal_alpha_matches_refilled_dipoles(
    center: int, spin: int, tmp_path: Path, capfd
) -> None:
    numbers = [center, 1, 1]
    positions = np.array([[0.03, 0.05, 0.1], [1.45, 1.1, -0.2], [-1.52, 1.04, 0.17]])
    controls: dict[str, Any] = {
        "uhf": spin,
        "etemp": 20000.0,
        "scf_max_cycles": 400,
        "scf_energy_tol": 1e-13,
        "scf_density_tol": 1e-11,
        "scf_residual_tol": 1e-11,
    }
    result = gxtb_native.polarizability(numbers, positions, **controls)
    alpha = np.asarray(result["tensor"])
    assert result["converged"] and result["max_residual"] < 1e-6
    np.testing.assert_allclose(alpha.T, alpha, atol=1e-8, rtol=0)
    cold = gxtb_native.polarizability(numbers, positions, **(controls | {"etemp": 0.0}))
    cold_difference = np.max(np.abs(alpha - cold["tensor"]))
    assert cold_difference > 1e-3
    reference = gxtb_native.single_point(numbers, positions, orbitals=True, **controls)
    capacity = 1 if spin else 2
    channels = ["alpha", "beta"] if spin else ["restricted"]
    electron_counts = [4, 3] if spin else [8]
    occupations = [
        np.asarray(reference["orbitals"][channel]["occupations"])
        for channel in channels
    ]
    for f in occupations:
        assert np.max(np.minimum(f, capacity - f)) > 1e-3
    errors = []
    responses = []
    df_max = 0.0
    dn_max = 0.0
    canonical_dn_max = 0.0
    particle_defect = 0.0
    orbital_derivative_error = 0.0
    particle_resolutions = []
    for h in [1e-3, 5e-4, 2.5e-4]:
        columns = []
        worst_count_derivative = 0.0
        worst_count_resolution = 0.0
        for axis in range(3):
            field = h * np.eye(3)[axis]
            plus, minus = [
                gxtb_native.single_point(
                    numbers, positions, efield=sign * field, orbitals=True, **controls
                )
                for sign in (1, -1)
            ]
            columns.append((np.asarray(plus["dipole"]) - minus["dipole"]) / (2 * h))
            for channel, count in zip(channels, electron_counts, strict=True):
                p = plus["orbitals"][channel]
                m = minus["orbitals"][channel]
                fp = np.asarray(p["occupations"])
                fm = np.asarray(m["occupations"])
                independent_p = canonical_occupations(p["energies"], count, capacity)
                independent_m = canonical_occupations(m["energies"], count, capacity)
                # The SCF filler stops at sqrt(machine epsilon) electrons per spin.
                # Check that contract on each actual SCF output before differencing.
                tolerance = capacity * np.sqrt(np.finfo(float).eps)
                for raw, independent in [(fp, independent_p), (fm, independent_m)]:
                    particle_defect = max(particle_defect, abs(raw.sum() - count))
                    assert abs(raw.sum() - count) < tolerance
                    np.testing.assert_allclose(raw, independent, atol=tolerance, rtol=0)
                df = (fp - fm) / (2 * h)
                count_error = abs(fp.sum() - count) + abs(fm.sum() - count)
                sum_roundoff = 4 * len(fp) * capacity * np.finfo(float).eps
                resolution = (count_error + sum_roundoff) / (2 * h)
                assert abs(df.sum()) <= resolution
                worst_count_derivative = max(worst_count_derivative, abs(df.sum()))
                worst_count_resolution = max(worst_count_resolution, resolution)
                canonical_df = (independent_p - independent_m) / (2 * h)
                orbital_derivative_error = max(
                    orbital_derivative_error, np.max(np.abs(df - canonical_df))
                )
                np.testing.assert_allclose(df, canonical_df, atol=1e-7, rtol=0)
                canonical_dn_max = max(canonical_dn_max, abs(canonical_df.sum()))
                df_max = max(df_max, np.max(np.abs(df)))
                dn_max = max(dn_max, abs(df.sum()))
        derivative = np.asarray(columns).T
        particle_resolutions.append((h, worst_count_derivative, worst_count_resolution))
        responses.append(derivative)
        errors.append(float(np.max(np.abs(derivative - alpha))))
    extrapolated = (4 * responses[-1] - responses[-2]) / 3
    extrapolated_error = np.max(np.abs(extrapolated - alpha))
    measurement = (
        f"Z={center}, alpha={alpha.tolist()}, occupation={occupations}, "
        f"max |df/dF|={df_max:.7e}, raw |dN/dF|={dn_max:.7e}, "
        f"canonical |dN/dF|={canonical_dn_max:.7e}, raw |N-Ntarget|={particle_defect:.7e}, "
        f"max individual occupation-derivative difference={orbital_derivative_error:.7e}, "
        f"(field step, raw |dN/dF|, particle resolution)={particle_resolutions}, "
        f"cold difference={cold_difference:.7e}, errors={errors}, "
        f"Richardson={extrapolated_error:.7e}, residual={result['max_residual']:.7e}"
    )
    with capfd.disabled():
        print(measurement)
    assert df_max > 1e-3 and canonical_dn_max < 1e-10
    assert errors[0] > 3.5 * errors[1] and errors[1] > 3.5 * errors[2]
    np.testing.assert_allclose(extrapolated, alpha, atol=1e-7, rtol=0)
    atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    calculator = GxTB(**controls)
    np.testing.assert_allclose(calculator.get_polarizability(atoms), np.asarray(alpha) * Bohr**3, atol=1e-8)
    atoms.calc = calculator
    np.testing.assert_allclose(
        calculator.get_property("polarizability", atoms), alpha * Bohr**3, atol=1e-8
    )
    path = tmp_path / "molecule.xyz"
    path.write_text(
        "3\ngeometry in bohr\n"
        + "".join(
            f"{symbol} {x} {y} {z}\n"
            for symbol, (x, y, z) in zip(atoms.symbols, positions)
        ),
        encoding="utf-8",
    )
    capfd.readouterr()
    code = gxtb_rs.cli_main(
        [
            str(path),
            "--bohr",
            "--uhf",
            str(spin),
            "--etemp",
            "20000",
            "--scf-max-cycles",
            "400",
            "--scf-energy-tol",
            "1e-13",
            "--scf-density-tol",
            "1e-11",
            "--scf-residual-tol",
            "1e-11",
            "--polarizability",
        ]
    )
    stdout, stderr = capfd.readouterr()
    assert code == 0, stderr
    lines = stdout.split("static dipole polarizability / a.u. (rows = x, y, z):")[1]
    rows = [np.fromstring(line, sep=" ") for line in lines.strip().splitlines()[:3]]
    np.testing.assert_allclose(rows, alpha, atol=5.1e-7, rtol=0)


def test_thermal_response_convergence_controls_reach_the_metallic_solver() -> None:
    numbers = [8, 1, 1]
    positions = [[0.03, 0.05, 0.1], [1.45, 1.1, -0.2], [-1.52, 1.04, 0.17]]
    with pytest.warns(UserWarning, match="cpscf"):
        limited = gxtb_native.polarizability(
            numbers, positions, etemp=20000.0, response_max_iterations=1
        )
    assert not limited["converged"]
    assert limited["warnings"] and limited["max_residual"] > 1e-6
