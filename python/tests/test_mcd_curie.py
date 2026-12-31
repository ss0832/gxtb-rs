# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Atomic Faraday C line and convergence parity across public entry points."""

import os
import subprocess
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
from _ase_native import assert_reports_agree, in_atomic_units
from gxtb_rs import gxtb_native
from gxtb_rs import gxtb_rs as raw


class _Settings(TypedDict):
    n_multiplets: int
    shells: int
    largest_exponent: float
    ratio: float
    temperature_kelvin: float


PARAMS = str(Path(__file__).resolve().parents[2] / "data" / "parameters")
NUMBERS = np.array([87], dtype=np.int64)
GEOMETRY = np.zeros((1, 3))
SETTINGS: _Settings = {
    "n_multiplets": 2,
    "shells": 3,
    "largest_exponent": 0.75,
    "ratio": 2.5,
    "temperature_kelvin": 200.0,
}


def _check_nonzero(spectrum):
    assert spectrum["converged"] is True
    assert spectrum["max_residual"] < 1e-7
    assert spectrum["temperature_kelvin"] == 200.0
    assert spectrum["initial_angular_momentum"] == 0
    assert spectrum["initial_twice_total_angular_momentum"] == 1
    assert "ground-multiplet populations" in spectrum["model"]
    first, second = spectrum["states"]
    assert (first["degeneracy"], second["degeneracy"]) == (2, 4)
    assert first["faraday_c"] > 0.01 > second["faraday_c"]
    assert second["faraday_c"] < -0.01


def test_degenerate_curie_spectrum_native_and_ase_match_pyo3():
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import GxTB

    expected = raw.ionic_mcd_curie(NUMBERS, GEOMETRY, params=PARAMS, **SETTINGS)
    _check_nonzero(expected)
    native = gxtb_native.ionic_mcd_curie(NUMBERS, GEOMETRY, params=PARAMS, **SETTINGS)
    wrapped = GxTB(uhf=1, params=PARAMS).get_ionic_mcd_curie(
        ase.Atoms("Fr"), **SETTINGS
    )
    assert native == expected
    wrapped = in_atomic_units(wrapped, expected)
    assert_reports_agree(wrapped, expected)


@pytest.mark.skipif(
    not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity"
)
def test_degenerate_curie_spectrum_cli_matches_pyo3(tmp_path):
    xyz = tmp_path / "fr.xyz"
    xyz.write_text("1\nFr in bohr\nFr 0 0 0\n", encoding="ascii")
    output = subprocess.run(
        [
            os.environ["GXTB_RS_BIN"],
            "excited",
            str(xyz),
            "--params",
            PARAMS,
            "--bohr",
            "--multiplicity",
            "2",
            "--ionic-mcd-curie",
            "2",
            "--ionic-mcd-temperature",
            "200",
            "--ionic-shells",
            "3",
            "--ionic-exponent",
            "0.75",
            "--ionic-ratio",
            "2.5",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    reference = raw.ionic_mcd_curie(NUMBERS, GEOMETRY, params=PARAMS, **SETTINGS)
    _check_nonzero(reference)
    start = output.index(f"# {reference['model']}")
    temperature, initial, convergence = [
        line.split() for line in output[start + 1 : start + 4]
    ]
    assert float(temperature[2]) == reference["temperature_kelvin"]
    assert float(temperature[4]) == pytest.approx(reference["kbt_hartree"], abs=1e-16)
    assert float(initial[2]) == pytest.approx(
        reference["initial_orbital_energy_hartree"], abs=1e-14
    )
    assert int(initial[4]) == reference["initial_angular_momentum"]
    assert int(initial[6]) == reference["initial_twice_total_angular_momentum"]
    assert convergence[2] == "true"
    assert float(convergence[4]) == pytest.approx(reference["max_residual"], abs=1e-14)
    rows = [line.split() for line in output[start + 5 : start + 7]]
    for row, band in zip(rows, reference["states"], strict=True):
        assert tuple(map(int, row[:3])) == (
            band["angular_momentum"],
            band["twice_total_angular_momentum"],
            band["degeneracy"],
        )
        assert tuple(map(float, row[3:])) == pytest.approx(
            (band["omega"], band["faraday_c"], band["population_slope"]),
            abs=1e-13,
            rel=1e-13,
        )


@pytest.mark.parametrize("temperature", [0.0, float("nan"), float("inf")])
def test_invalid_curie_temperature_fails_at_the_native_boundary(temperature):
    with pytest.raises(
        ValueError, match="positive finite ground-multiplet temperature"
    ):
        gxtb_native.ionic_mcd_curie(
            NUMBERS, GEOMETRY, params=PARAMS, temperature_kelvin=temperature
        )
