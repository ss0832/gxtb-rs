# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Molecular static gamma with a bias, solvent and geometry-dependent shifts."""

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from gxtb_rs import gxtb_native, gxtb_rs
from gxtb_rs.gxtb_ase import Bohr, GxTB


@pytest.mark.parametrize("environment", ["gas", "ALPB", "CPCM", "NN"])
def test_bias_and_environment_on_public_gamma(
    environment: str, tmp_path: Path, capfd
) -> None:
    model = str(
        Path(__file__).resolve().parents[2] / "tests/fixtures/nn/mace-v003.gxnn"
    )
    native_options, arguments = {
        "gas": ({}, []),
        "ALPB": ({"solvent": "water"}, ["--alpb", "water"]),
        "CPCM": (
            {"cpcmx": "water", "cpcmx_mode": "electrostatic"},
            ["--cpcmx", "water", "--cpcmx-mode", "electrostatic"],
        ),
        "NN": ({"nn_model": model}, ["--nn", model]),
    }[environment]
    numbers = [8, 1, 1]
    positions = np.array([[0.03, 0.05, 0.1], [1.45, 1.1, -0.2], [-1.52, 1.04, 0.17]])
    field = [0.012, -0.009, 0.007]
    controls: dict[str, Any] = {
        "scf_energy_tol": 1e-12,
        "scf_density_tol": 1e-10,
        "scf_residual_tol": 1e-10,
    }
    native = gxtb_native.second_hyperpolarizability(
        numbers, positions, efield=field, **controls, **native_options
    )
    tensor = np.asarray(native["tensor"])
    assert native["converged"] and tensor.shape == (3, 3, 3, 3)
    assert np.max(np.abs(tensor)) > 1.0
    atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    calculator = GxTB(efield=field, **controls, **native_options)
    ase = calculator.get_second_hyperpolarizability(atoms)
    assert ase["converged"] and ase["route"] == native["route"]
    # The ASE surface reports gamma in e^4 angstrom^4 / eV^3 (0.5.1 unit
    # boundary); compare in that unit with the tolerance scaled alike.
    from gxtb_rs import _ase_units as _au

    gamma_to_ase = _au._factor(*_au._GAMMA[:2])
    np.testing.assert_allclose(
        ase["tensor"], tensor * gamma_to_ase, atol=2e-8 * gamma_to_ase, rtol=0
    )
    baseline = gxtb_native.second_hyperpolarizability(
        numbers, positions, efield=field if environment != "gas" else None, **controls
    )
    difference = float(np.max(np.abs(tensor - baseline["tensor"])))
    assert difference > 1e-5
    path = tmp_path / "water.xyz"
    path.write_text(
        "3\nbohr\nO 0.03 0.05 0.1\nH 1.45 1.1 -0.2\nH -1.52 1.04 0.17\n",
        encoding="utf-8",
    )
    status = gxtb_rs.cli_main(
        [
            str(path),
            "--bohr",
            "--efield",
            ",".join(map(str, field)),
            "--gamma",
            "--scf-energy-tol",
            "1e-12",
            "--scf-density-tol",
            "1e-10",
            "--scf-residual-tol",
            "1e-10",
            *arguments,
        ]
    )
    stdout, stderr = capfd.readouterr()
    assert status == 0, stderr
    blocks = {
        (a, b): np.array([np.fromstring(row, sep=" ") for row in data.splitlines()])
        for a, b, data in re.findall(
            r"\(([xyz]), ([xyz])\):\n((?:[ \t]+[-+\d.]+[ \t]+[-+\d.]+[ \t]+[-+\d.]+\n){3})",
            stdout,
        )
    }
    assert len(blocks) == 9
    cli = np.asarray([[blocks[a, b] for b in "xyz"] for a in "xyz"])
    np.testing.assert_allclose(cli, tensor, atol=5.1e-7, rtol=0)
    print(
        f"{environment} max |gamma|={np.max(np.abs(tensor)):.9g}, change={difference:.9g}"
    )


@pytest.mark.parametrize("mode", ["scf", "post-scf"])
def test_restoring_free_energy_gamma_matches_field_differences(mode: str) -> None:
    """gamma with the restoring free energy is d(beta)/dF of the same model."""
    numbers = [8, 1, 1]
    positions = [[0.03, 0.05, 0.1], [1.45, 1.1, -0.2], [-1.52, 1.04, 0.17]]
    options = {
        "cpcmx": "water",
        "cpcmx_mode": mode,
        "scf_energy_tol": 1e-13,
        "scf_density_tol": 1e-11,
        "scf_residual_tol": 1e-11,
    }

    def beta(field: np.ndarray) -> np.ndarray:
        report = gxtb_native.hyperpolarizability(
            numbers, positions, efield=field.tolist(), **options
        )
        assert report["converged"]
        return np.asarray(report["tensor"])

    # The restoring term varies on a field scale of about 1e-3 atomic units, so
    # the steps are small and the h^2 error is removed by extrapolation.
    axis = np.eye(3)[0]
    coarse, fine = (
        (beta(h * axis) - beta(-h * axis)) / (2 * h) for h in (2e-4, 1e-4)
    )
    difference = (4 * fine - coarse) / 3
    report = gxtb_native.second_hyperpolarizability(numbers, positions, **options)
    assert report["converged"]
    gamma = np.asarray(report["tensor"])[..., 0]
    scale = np.max(np.abs(gamma))
    assert np.max(np.abs(gamma - fine)) < np.max(np.abs(gamma - coarse)) / 3
    np.testing.assert_allclose(difference, gamma, atol=1e-3 * scale, rtol=0)
