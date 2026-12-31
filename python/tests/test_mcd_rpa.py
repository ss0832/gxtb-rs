# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Public molecular magnetic circular dichroism routes and applicability."""

import os
import subprocess
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
from _ase_native import in_atomic_units
from gxtb_rs import gxtb_native
from gxtb_rs import gxtb_rs as raw


class _Settings(TypedDict):
    n_states: int
    method: str
    scf_energy_tol: float
    scf_density_tol: float
    scf_residual_tol: float


PARAMS = str(Path(__file__).resolve().parents[2] / "data" / "parameters")
NUMBERS = np.array([6, 8], dtype=np.int64)
POSITIONS = np.array([[0.0, 0.0, -1.066], [0.0, 0.0, 1.066]])
SETTINGS: _Settings = {
    "n_states": 4,
    "method": "rpa",
    "scf_energy_tol": 1e-14,
    "scf_density_tol": 1e-12,
    "scf_residual_tol": 1e-12,
}
MODEL = r"MODEL \[mcd\] restricted singlet RPA"
RADICAL_NUMBERS = np.array([7, 1, 1], dtype=np.int64)
RADICAL_POSITIONS = np.array([[0.0, 0.0, -0.8], [1.6, 0.0, 0.4], [-1.6, 0.0, 0.4]])
COLLINEAR = r"MODEL \[mcd\] collinear spin-conserving"


def _lines(spectrum):
    assert spectrum["converged"] and spectrum["max_residual"] < 1e-9
    assert any("both frequency signs" in w for w in spectrum["warnings"])
    assert any(
        band["degeneracy"] > 1 and abs(band["faraday_a"] or 0) > 1e-5
        for band in spectrum["states"]
    )
    assert max(abs(band["faraday_b"]) for band in spectrum["states"]) > 1e-5
    assert all(band["faraday_c"] == 0 for band in spectrum["states"])
    return np.array(
        [
            [
                band["omega"],
                band["degeneracy"],
                band["faraday_a"] or 0.0,
                band["faraday_b"],
                band["faraday_c"],
            ]
            for band in spectrum["states"]
        ]
    )


def test_mcd_rpa_native_and_ase_match_pyo3():
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    calculator = GxTB(
        params=PARAMS,
        scf_energy_tol=SETTINGS["scf_energy_tol"],
        scf_density_tol=SETTINGS["scf_density_tol"],
        scf_residual_tol=SETTINGS["scf_residual_tol"],
    )
    with pytest.warns(UserWarning, match=MODEL):
        reference = raw.mcd(NUMBERS, POSITIONS, params=PARAMS, **SETTINGS)
    expected = _lines(reference)
    with pytest.warns(UserWarning, match=MODEL):
        native = _lines(gxtb_native.mcd(NUMBERS, POSITIONS, params=PARAMS, **SETTINGS))
    atoms = ase.Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr)
    with pytest.warns(UserWarning, match=MODEL):
        from_ase = calculator.get_mcd(atoms, n_states=4, method="rpa")
    np.testing.assert_equal(native, expected)
    np.testing.assert_allclose(
        _lines(in_atomic_units(from_ase, reference)), expected, rtol=1e-9, atol=1e-11
    )


@pytest.mark.skipif(
    not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity"
)
def test_mcd_rpa_cli_matches_pyo3(tmp_path):
    xyz = tmp_path / "co.xyz"
    xyz.write_text("2\nCO in bohr\nC 0 0 -1.066\nO 0 0 1.066\n", encoding="ascii")
    output = subprocess.run(
        [
            os.environ["GXTB_RS_BIN"],
            str(xyz),
            "--bohr",
            "--params",
            PARAMS,
            "--mcd",
            "--td",
            "4",
            "--td-full",
            "--scf-energy-tol",
            "1e-14",
            "--scf-density-tol",
            "1e-12",
            "--scf-residual-tol",
            "1e-12",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    with pytest.warns(UserWarning, match=MODEL):
        expected = _lines(raw.mcd(NUMBERS, POSITIONS, params=PARAMS, **SETTINGS))
    idx = next(
        i
        for i, line in enumerate(output)
        if line.startswith("Magnetic circular dichroism")
    )
    actual = np.array(
        [
            line.replace("absent", "0").split()
            for line in output[idx + 2 : idx + 2 + len(expected)]
        ],
        dtype=float,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11)


def _collinear_lines(spectrum):
    assert spectrum["converged"] and spectrum["max_residual"] < 1e-9
    states = spectrum["states"]
    assert max(abs(band["faraday_b"]) for band in states) > 1e-5
    assert all(band["faraday_c"] == 0 for band in states)
    return np.array(
        [
            [
                s["omega"],
                s["degeneracy"],
                s["faraday_a"] or 0.0,
                s["faraday_b"],
                s["faraday_c"],
            ]
            for s in states
        ]
    )


@pytest.mark.parametrize("method", ["tda", "rpa"])
def test_collinear_mcd_public_surfaces(method, tmp_path):
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    settings: _Settings = {**SETTINGS, "method": method}
    with pytest.warns(UserWarning, match=COLLINEAR):
        raw_result = raw.mcd(
            RADICAL_NUMBERS, RADICAL_POSITIONS, uhf=1, params=PARAMS, **settings
        )
    with pytest.warns(UserWarning, match=COLLINEAR):
        native = gxtb_native.mcd(
            RADICAL_NUMBERS, RADICAL_POSITIONS, uhf=1, params=PARAMS, **settings
        )
    atoms = ase.Atoms(numbers=RADICAL_NUMBERS, positions=RADICAL_POSITIONS * Bohr)
    calculator = GxTB(
        uhf=1,
        params=PARAMS,
        scf_energy_tol=settings["scf_energy_tol"],
        scf_density_tol=settings["scf_density_tol"],
        scf_residual_tol=settings["scf_residual_tol"],
    )
    with pytest.warns(UserWarning, match=COLLINEAR):
        from_ase = calculator.get_mcd(
            atoms, n_states=settings["n_states"], method=method
        )
    expected = _collinear_lines(raw_result)
    np.testing.assert_equal(_collinear_lines(native), expected)
    np.testing.assert_allclose(
        _collinear_lines(in_atomic_units(from_ase, raw_result)),
        expected,
        rtol=1e-9, atol=1e-11
    )
    if (binary := os.environ.get("GXTB_RS_BIN")) is not None:
        xyz = tmp_path / "nh2.xyz"
        xyz.write_text(
            "3\nAmidogen in bohr\nN 0 0 -0.8\nH 1.6 0 0.4\nH -1.6 0 0.4\n",
            encoding="ascii",
        )
        output = subprocess.run(
            [
                binary,
                str(xyz),
                "--bohr",
                "--params",
                PARAMS,
                "--mcd",
                "--uhf",
                "1",
                "--td",
                str(settings["n_states"]),
                "--scf-energy-tol",
                "1e-14",
                "--scf-density-tol",
                "1e-12",
                "--scf-residual-tol",
                "1e-12",
                *(["--td-full"] if method == "rpa" else []),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        start = next(
            i
            for i, line in enumerate(output)
            if line.startswith("Magnetic circular dichroism")
        )
        rows = [
            line.replace("absent", "0").split()
            for line in output[start + 2 : start + 2 + len(expected)]
        ]
        np.testing.assert_allclose(
            np.array(rows, dtype=float), expected, rtol=1e-9, atol=1e-11
        )


def test_mcd_rejects_unknown_td_method():
    with pytest.raises(ValueError, match="TDA|RPA|tda|rpa"):
        gxtb_native.mcd(
            RADICAL_NUMBERS,
            RADICAL_POSITIONS,
            uhf=1,
            params=PARAMS,
            method="unsupported",
        )
