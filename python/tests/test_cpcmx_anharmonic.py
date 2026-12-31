# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Public analytic cubic and quartic constants for a solvated doublet."""

import re
import warnings
from typing import Any

import numpy as np
import pytest
from _ase_native import in_atomic_units
from ase import Atoms
from gxtb_rs import gxtb_native, gxtb_rs
from gxtb_rs.gxtb_ase import Bohr, GxTB


def test_open_shell_cpcmx_analytic_force_constants_are_public(tmp_path, capfd):
    numbers = np.array([7, 1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [1.46, 1.08, 0.0], [-1.43, 1.12, 0.03]])
    patterns = [
        [[0.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.78, 0.62, 0.02]],
    ]
    triples = [[0, 0, 0], [0, 0, 1]]
    quadruples = [[0, 0, 0, 0], [0, 0, 1, 1]]
    scf: dict[str, Any] = {
        "uhf": 1, "cpcmx": "water", "cpcmx_mode": "scf", "scf_energy_tol": 1e-13,
        "scf_density_tol": 1e-11, "scf_residual_tol": 1e-11,
    }
    atoms = Atoms(numbers=numbers, positions=Bohr * positions)
    ase = GxTB(**scf)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        cubic = (
            gxtb_rs.analytic_cubic_force_constants_along(numbers, positions, patterns, triples, **scf),
            gxtb_native.analytic_cubic_force_constants_along(numbers, positions, patterns, triples, **scf),
            ase.get_analytic_cubic_force_constants_along(patterns, triples, atoms),
        )
        quartic = (
            gxtb_rs.analytic_quartic_force_constants(numbers, positions, quadruples, patterns=patterns, **scf),
            gxtb_native.analytic_quartic_force_constants(
                numbers, positions, quadruples, patterns=patterns, **scf,
            ),
            ase.get_analytic_quartic_force_constants(quadruples, atoms, patterns=patterns),
        )
    assert caught and all(
        warning.category is UserWarning
        and str(warning.message).startswith("cpcmx: PROVISIONAL PARAMETERS")
        for warning in caught
    )
    cubic = (*cubic[:2], in_atomic_units(cubic[2], cubic[1]))
    quartic = (*quartic[:2], in_atomic_units(quartic[2], quartic[1]))
    for family in (cubic, quartic):
        values = family[0]["values"]
        assert np.shape(values) == (2,) and np.all(np.abs(values) > 1e-6)
        for result in family:
            residual = result["max_residual"]
            assert result["converged"] and residual is not None and residual < 1e-8
            assert result["provenance"] == "Analytic"
            np.testing.assert_allclose(result["values"], values, atol=1e-8, rtol=0)
    assert ase.converged

    def xyz_frame(label, coordinates):
        lines = (
            f"{symbol} {x:.17g} {y:.17g} {z:.17g}\n"
            for symbol, (x, y, z) in zip(atoms.symbols, coordinates, strict=True)
        )
        return f"3\n{label}\n" + "".join(lines)

    xyz = tmp_path / "nh2.xyz"
    xyz.write_text(xyz_frame("Solute in bohr", positions), encoding="ascii")
    directions = tmp_path / "patterns.xyz"
    directions.write_text(
        "".join(xyz_frame("Displacement pattern in bohr", pattern) for pattern in patterns),
        encoding="ascii",
    )
    code = gxtb_rs.cli_main([
        str(xyz), "--bohr", "--uhf", "1", "--cpcmx", "water", "--cpcmx-mode", "scf",
        "--scf-energy-tol", "1e-13", "--scf-density-tol", "1e-11", "--scf-residual-tol", "1e-11",
        "--patterns", str(directions), "--cubic-along", "1,1,1:1,1,2",
        "--quartic-along", "1,1,1,1:1,1,2,2",
    ])
    out = capfd.readouterr().out
    assert code == 0, out
    assert out.count("route: CPCM-X nuclear Taylor polarization") == 2, out
    assert out.count("provenance: Analytic") == 2, out
    cli_residuals = re.findall(r"^ +max relative solver residual: (\S+)$", out, re.MULTILINE)
    assert len(cli_residuals) == 2 and max(map(float, cli_residuals)) < 1e-8, out
    cli_values = re.findall(r"^ +\(\d(?:, \d){2,3}\) = ([+-]\d+\.\d+e[+-]?\d+)$", out, re.MULTILINE)
    assert "Eh per unit pattern-variable^3" in out and "Eh per unit pattern-variable^4" in out
    np.testing.assert_allclose(
        np.array(cli_values, dtype=float),
        np.concatenate((cubic[0]["values"], quartic[0]["values"])),
        atol=5.0e-9,
        rtol=5.1e-7,
    )


def test_solvated_carbon_monoxide_cation_uses_analytic_vpt2():
    numbers = np.array([6, 8], dtype=np.int64)
    # Stationary geometry along a Lebedev symmetry axis, in bohr.
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0779881188652474]])
    scf: dict[str, Any] = {
        "charge": 1, "uhf": 1, "cpcmx": "water", "cpcmx_mode": "scf",
        "scf_energy_tol": 1e-13, "scf_density_tol": 1e-11, "scf_residual_tol": 1e-11,
    }
    atoms = Atoms(numbers=numbers, positions=Bohr * positions)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        reference = gxtb_native.single_point(numbers, positions, gradient=True, **scf)
        native = gxtb_native.anharmonic(numbers, positions, route="analytic", **scf)
        ase = GxTB(**scf).get_anharmonic(atoms, route="analytic")
    assert caught and all(
        warning.category is UserWarning
        and str(warning.message).startswith("cpcmx: PROVISIONAL PARAMETERS")
        for warning in caught
    )
    np.testing.assert_allclose(reference["gradient"], np.zeros((2, 3)), rtol=0, atol=1e-9)
    for result in (native, ase):
        assert result["converged"] and result["provenance"] == "Analytic"
        assert result["route"] == "analytic" and result["mode_step"] == 0.0
        assert "CPCM-X nuclear Taylor polarization" in result["route_label"]
        assert result["modes"] == 1 and np.shape(result["quartic"]) == (1, 1)
        # Four steps of the independently reconverged radial Hessian, then
        # the one-dimensional harmonic oscillator matrix elements.
        np.testing.assert_allclose(result["harmonic_cm"], [2218.2282282728], rtol=0, atol=1e-3)
        np.testing.assert_allclose(result["fundamental_cm"], [2145.9428350535], rtol=0, atol=1e-3)
    np.testing.assert_allclose(native["cubic"], ase["cubic"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(native["quartic"], ase["quartic"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(native["fundamental_cm"], ase["fundamental_cm"], rtol=0, atol=1e-8)


def test_smd_switching_edge_is_a_typed_public_refusal():
    numbers = np.array([7, 1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [1.46, 1.08, 0.0], [-1.43, 1.12, 0.03]])
    pattern = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.78, 0.62, 0.02]]
    # Independent intersection of the displaced probe and the inner SMD
    # switching sphere (see the algebraic construction in the Rust test).
    positions[2] -= 3.348455123606e-4 * np.array(pattern[2])
    atoms = Atoms(numbers=numbers, positions=Bohr * positions)
    options: dict[str, Any] = {"uhf": 1, "cpcmx": "water", "cpcmx_mode": "scf"}
    reason = "SMD surface switching edge"
    with pytest.raises(ValueError, match=reason):
        gxtb_rs.analytic_quartic_force_constants(
            numbers, positions, [[0, 0, 0, 0]], patterns=[pattern], **options,
        )
    with (
        pytest.warns(UserWarning, match=r"^cpcmx: PROVISIONAL PARAMETERS"),
        pytest.raises(ValueError, match=reason),
    ):
        GxTB(**options).get_analytic_cubic_force_constants_along([pattern], [[0, 0, 0]], atoms)
