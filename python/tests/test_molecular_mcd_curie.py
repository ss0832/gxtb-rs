# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Public molecular Faraday C of a five-active-electron hydroxyl doublet."""

import os
import subprocess
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
from _ase_native import in_atomic_units
from gxtb_rs import gxtb_native
from gxtb_rs import gxtb_rs as raw


class _ModelOptions(TypedDict):
    guide_charge: int
    active_orbitals: int
    frozen_orbitals: int
    bands: int
    temperature_kelvin: float
    zeta: dict[tuple[int, int], float]
    provenance: str


PARAMS = str(Path(__file__).resolve().parents[2] / "data" / "parameters")
NUMBERS = np.array([8, 1], dtype=np.int64)
GEOMETRY = np.array([[0.0, 0.0, 0.0], [0.11, 0.27, 1.82]])
MODEL: _ModelOptions = {
    "guide_charge": -1,
    "active_orbitals": 4,
    "frozen_orbitals": 1,
    "bands": 6,
    "temperature_kelvin": 500,
    "zeta": {(8, 1): 0.020},
    "provenance": "controlled oxygen p-shell SOC for the finite-field CI validation",
}


def _spectral_rows(report):
    assert report["converged"]
    assert report["active_electrons"] == 5 and report["determinants"] == 56
    assert report["ground_degeneracy"] == 2
    assert report["ground_gap_hartree"] > 1e-4
    assert 0.0 < report["ground_population"] <= 1.0
    assert report["max_ci_residual_hartree"] < 1e-11
    assert report["time_reversal_residual"] < 1e-12
    assert max(abs(s["faraday_c"]) for s in report["states"]) > 1e-6
    return np.array(
        [
            [
                s["omega"],
                s["degeneracy"],
                s["faraday_c"],
                *s["axis_faraday_c"],
                s["population_slope"],
                s["equilibrium_ground_slope"],
            ]
            for s in report["states"]
        ]
    )


def test_molecular_curie_native_ase_and_cli_match_pyo3(tmp_path):
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    raw_result = raw.molecular_mcd_curie(NUMBERS, GEOMETRY, params=PARAMS, **MODEL)
    native = gxtb_native.molecular_mcd_curie(NUMBERS, GEOMETRY, params=PARAMS, **MODEL)
    atoms = ase.Atoms(numbers=NUMBERS, positions=GEOMETRY * Bohr)
    wrapped = GxTB(uhf=1, params=PARAMS).get_molecular_mcd_curie(atoms, **MODEL)
    wrapped = in_atomic_units(wrapped, raw_result)
    expected = _spectral_rows(raw_result)
    assert native == raw_result
    np.testing.assert_allclose(
        _spectral_rows(wrapped), expected, rtol=1e-10, atol=1e-12
    )
    assert wrapped["model"] == raw_result["model"]
    assert wrapped["zeta_provenance"] == raw_result["zeta_provenance"]
    assert abs(wrapped["ground_population"] - raw_result["ground_population"]) < 1e-12
    if (binary := os.environ.get("GXTB_RS_BIN")) is not None:
        xyz = tmp_path / "oh.xyz"
        xyz.write_text(
            "2\nHydroxyl, coordinates in bohr\nO 0 0 0\nH .11 .27 1.82\n",
            encoding="ascii",
        )
        zeta = tmp_path / "zeta.tsv"
        zeta.write_text(
            f"# provenance: {MODEL['provenance']}\n8 1 0.020\n", encoding="ascii"
        )
        output = subprocess.run(
            [
                binary,
                str(xyz),
                "--bohr",
                "--params",
                PARAMS,
                "--uhf",
                "1",
                "--molecular-mcd-curie",
                "6",
                "--mcd-guide-charge",
                "-1",
                "--mcd-active-orbitals",
                str(MODEL["active_orbitals"]),
                "--mcd-frozen-orbitals",
                str(MODEL["frozen_orbitals"]),
                "--mcd-temperature",
                "500",
                "--soc-zeta",
                str(zeta),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        header = next(
            i
            for i, line in enumerate(output)
            if "# omega_Eh degeneracy C C_x C_y C_z" in line
        )
        rows = [
            line.split() for line in output[header + 2 : header + 2 + len(expected)]
        ]
        np.testing.assert_allclose(
            np.array(rows, dtype=float), expected, rtol=1e-10, atol=1e-12
        )


def test_molecular_curie_requires_positive_population_temperature():
    model: _ModelOptions = {**MODEL, "temperature_kelvin": 0.0}
    with pytest.raises(ValueError, match="temperature must be positive and finite"):
        gxtb_native.molecular_mcd_curie(NUMBERS, GEOMETRY, params=PARAMS, **model)
