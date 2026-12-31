# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Collinear Fermi-surface normalization through the native public interfaces."""

import os
import subprocess
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
from gxtb_rs import gxtb_native
from gxtb_rs import gxtb_rs as raw

PARAMS = str(Path(__file__).resolve().parents[2] / "data" / "parameters")
NUMBERS = np.array([1, 1, 1], dtype=np.int64)
GEOMETRY = np.array([[0.0, 0.0, 0.0], [1.6, 0.17, 0.32], [0.31, 2.14, -0.26]])
CELL = np.array([[7.2, 0.0, 0.0], [0.52, 15.5, 0.0], [-0.36, 0.81, 17.2]])
TEMPERATURE = 11000.0  # Kelvin


class _MeshSettings(TypedDict):
    replication: list[int]
    q_mesh: list[int]
    smearing_ladder: list[float]
    points: int


def test_collinear_electron_phonon_spectral_channels(tmp_path):
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    cell = [1, 1, 1]
    fermi_smearing, phonon_smearing, mu_star = 0.08, 0.0001, 0.12
    settings: _MeshSettings = {
        "replication": cell,
        "q_mesh": cell,
        "smearing_ladder": [0.06, 0.10],
        "points": 129,
    }
    expected = raw.electron_phonon(
        NUMBERS,
        GEOMETRY,
        CELL,
        fermi_smearing,
        phonon_smearing,
        mu_star,
        uhf=1,
        params=PARAMS,
        etemp=TEMPERATURE,
        **settings,
    )
    assert expected["converged"], expected["messages"]
    assert expected["blocked"] is None, expected["messages"]
    assert expected["dos_normalization"] == "both spins per primitive cell"
    assert expected["tc_kelvin"] is None
    alpha, beta = expected["spin_channels"]
    assert [alpha["spin"], beta["spin"]] == ["alpha", "beta"]
    mu_a = alpha["fermi_level"]
    mu_b = beta["fermi_level"]
    assert mu_a is not None and mu_b is not None
    assert abs(mu_a - mu_b) > 1e-4
    na, nb = alpha["fermi_dos"], beta["fermi_dos"]
    assert min(na, nb) > 0
    a, b = np.asarray(alpha["alpha2f"]), np.asarray(beta["alpha2f"])
    assert np.max(np.abs(a - b)) > 1e-8
    np.testing.assert_allclose(expected["fermi_dos"], na + nb, rtol=2e-14)
    # The two evaluation orders differ by a few binary64 ulps in subnormal
    # Gaussian tails. Keep the same relative bound in the normal range.
    np.testing.assert_allclose(
        expected["alpha2f"],
        (na * a + nb * b) / (na + nb),
        rtol=2e-14,
        atol=8 * np.finfo(np.float64).smallest_subnormal,
    )
    native = gxtb_native.electron_phonon(
        NUMBERS,
        GEOMETRY,
        CELL,
        fermi_smearing,
        phonon_smearing,
        mu_star,
        uhf=1,
        params=PARAMS,
        etemp=TEMPERATURE,
        **settings,
    )
    atoms = ase.Atoms(
        numbers=NUMBERS, positions=GEOMETRY * Bohr, cell=CELL * Bohr, pbc=True
    )
    wrapped = GxTB(params=PARAMS, uhf=1, etemp=TEMPERATURE).get_electron_phonon(
        atoms,
        fermi_smearing=fermi_smearing,
        phonon_smearing=phonon_smearing,
        mu_star=mu_star,
        **settings,
    )
    np.testing.assert_equal(native["spin_channels"], expected["spin_channels"])
    for actual, target in zip(
        wrapped["spin_channels"], expected["spin_channels"], strict=True
    ):
        assert actual["spin"] == target["spin"]
        # The Fermi level is an energy in eV, the density of states is per eV.
        from gxtb_rs import _ase_units as _au

        scale = {
            "alpha2f": 1.0,
            "fermi_level": _au._factor(*_au._ENERGY[:2]),
            "fermi_dos": 1.0 / _au._factor(*_au._ENERGY[:2]),
            "coupling_lambda": 1.0,
        }
        for key in ("alpha2f", "fermi_level", "fermi_dos", "coupling_lambda"):
            actual_value, expected_value = actual[key], target[key]
            assert actual_value is not None and expected_value is not None
            np.testing.assert_allclose(
                np.asarray(actual_value),
                np.asarray(expected_value) * scale[key],
                atol=4e-11 * scale[key],
            )
    np.testing.assert_allclose(wrapped["alpha2f"], expected["alpha2f"], atol=4e-11)

    if (binary := os.environ.get("GXTB_RS_BIN")) is not None:
        xyz = tmp_path / "h3.xyz"
        lattice = " ".join(map(str, CELL.ravel()))
        positions = ["H " + " ".join(map(str, row)) for row in GEOMETRY]
        xyz.write_text(
            "\n".join(["3", f'Lattice="{lattice}" pbc="T T T"', *positions]) + "\n",
            encoding="ascii",
        )
        spectrum = tmp_path / "spin-spectrum.txt"
        cli = subprocess.run(
            [
                binary,
                str(xyz),
                "--bohr",
                "--params",
                PARAMS,
                "--uhf",
                "1",
                "--etemp",
                str(TEMPERATURE),
                "--elph",
                "1",
                "1",
                "1",
                "--elph-smearing",
                str(fermi_smearing),
                "--elph-phonon-smearing",
                str(phonon_smearing),
                "--elph-mu-star",
                str(mu_star),
                "--elph-points",
                "129",
                "--elph-smearing-ladder",
                "0.06,0.10",
                "--elph-save",
                str(spectrum),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "both spins per primitive cell" in cli.stdout
        assert "mu_alpha" in cli.stdout and "mu_beta" in cli.stdout
        columns = np.loadtxt(spectrum)
        assert columns.shape == (129, 5)
        np.testing.assert_allclose(columns[:, 0], expected["frequencies"], rtol=2e-10)
        np.testing.assert_allclose(columns[:, 2], expected["alpha2f"], atol=2e-10)
        np.testing.assert_allclose(columns[:, 3], a, atol=2e-10)
        np.testing.assert_allclose(columns[:, 4], b, atol=2e-10)
