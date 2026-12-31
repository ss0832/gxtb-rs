# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# See docs/floquet-validation.md for the literature and the independent comparison protocols.
"""Public-API checks for the stationary molecular Floquet spectrum."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _ase_native import in_atomic_units
from ase import Atoms
from gxtb_rs import floquet_spectrum, gxtb_rs
from gxtb_rs.gxtb_ase import Bohr, GxTB
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
WATER = json.loads((ROOT / "validation/floquet/water.json").read_text())
NUMBERS = np.asarray(WATER["atomic_numbers"], dtype=np.int64)
POSITIONS = np.asarray(WATER["positions_bohr"], dtype=np.float64)
SCF: dict[str, Any] = {
    "scf_energy_tol": 1e-12,
    "scf_density_tol": 1e-10,
    "scf_residual_tol": 1e-10,
}
DIRECTION = [1.0, 2.0, 3.0]


def driven(phase: float = 0.0, **kwargs: Any) -> dict[str, Any]:
    return floquet_spectrum(
        NUMBERS, POSITIONS, 0.12, 0.005, DIRECTION, phase=phase, **SCF, **kwargs
    )


def test_public_water_observables_and_ase_units() -> None:
    result = driven(0.37)
    raw: dict[str, Any] = dict(
        gxtb_rs.floquet_spectrum(
            NUMBERS, POSITIONS, 0.12, 0.005, DIRECTION, phase=0.37, **SCF
        )
    )
    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr)
    calc = GxTB(**SCF)
    ase_result = calc.get_floquet_spectrum(0.12, 0.005, atoms, DIRECTION, phase=0.37)
    ase_result = in_atomic_units(ase_result, raw)
    for key, value in raw.items():
        if key in {"model", "spin", "warnings", "converged"}:
            assert result[key] == value == ase_result[key]
        else:
            np.testing.assert_allclose(ase_result[key], value, rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(result[key], value, rtol=1e-9, atol=1e-12)
    assert result["converged"] and result["warnings"] == []
    assert result["electron_count"] == 8 and result["quasienergies"].shape == (4,)
    assert result["orbital_weights"].shape == (4, 6) and result[
        "sideband_weights"
    ].shape == (4, 9)
    np.testing.assert_array_equal(result["photon_indices"], np.arange(-4, 5))
    np.testing.assert_allclose(result["sideband_weights"].sum(axis=1), 1.0, atol=1e-13)
    np.testing.assert_allclose(result["orbital_weights"].sum(axis=1), 1.0, atol=1e-13)
    np.testing.assert_allclose(
        result["virtual_population"],
        2 * result["orbital_weights"][:, 4:].sum(),
        atol=1e-15,
    )
    # Independent exponential-midpoint water calculation extrapolated in the time step.
    reference = np.genfromtxt(
        ROOT / "validation/floquet/realtime.csv",
        delimiter=",",
        names=True,
        encoding=None,
        dtype=None,
    )
    energy = reference["richardson"][:4]
    moments = (
        reference["richardson"][4:].reshape(4, 3)
        * np.exp(0.37j * np.arange(4))[:, None]
    )
    np.testing.assert_allclose(result["quasienergies"], energy, rtol=0, atol=1e-10)
    np.testing.assert_allclose(result["harmonics"], moments, rtol=0, atol=1e-10)


@settings(max_examples=8, deadline=None, derandomize=True)
@given(
    st.floats(min_value=-np.pi, max_value=np.pi, allow_nan=False),
    st.floats(min_value=0.01, max_value=8.0),
)
def test_time_origin_and_polarization_scale(phase: float, scale: float) -> None:
    reference = driven()
    result = floquet_spectrum(
        NUMBERS,
        POSITIONS,
        0.12,
        0.005,
        scale * np.asarray(DIRECTION),
        phase=phase,
        **SCF,
    )
    np.testing.assert_allclose(
        result["harmonics"],
        reference["harmonics"] * np.exp(1j * phase * np.arange(4))[:, None],
        atol=5e-13,
        rtol=0,
    )
    np.testing.assert_allclose(
        result["quasienergies"], reference["quasienergies"], rtol=0, atol=5e-14
    )


def test_unsupported_filling_periodicity_and_incomplete_cutoff() -> None:
    with pytest.raises(ValueError, match="zero electronic temperature"):
        driven(etemp=8000.0)
    calc = GxTB(etemp=8000.0)
    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr)
    with pytest.raises(ValueError, match="zero electronic temperature"):
        calc.get_floquet_spectrum(0.12, 0.005, atoms)
    assert calc.get_floquet_spectrum(0.12, 0.005, atoms, etemp=0.0)["converged"]
    atoms.pbc = True
    with pytest.raises(NotImplementedError, match="molecular-only"):
        calc.get_floquet_spectrum(0.12, 0.005, atoms)
    with pytest.raises(ValueError, match="nonzero vector"):
        floquet_spectrum(NUMBERS, POSITIONS, 0.12, 0.005, [0.0, 0.0, 0.0])
    with pytest.warns(UserWarning, match="photon cutoff requires refinement"):
        truncated = driven(cutoff=1, harmonic_order=2)
    assert truncated["converged"] is False and truncated["warnings"]


def test_same_build_cli_harmonics() -> None:
    cli = os.environ.get("GXTB_RS_BIN")
    if not cli:
        pytest.skip("GXTB_RS_BIN must name the matching CLI build")
    process = subprocess.run(
        [
            cli,
            str(ROOT / "data/water.xyz"),
            "--floquet",
            "0.12,0.005",
            "--floquet-polarization",
            "1,2,3",
            "--floquet-phase",
            "0.37",
            "--floquet-cutoff",
            "4",
            "--floquet-harmonics",
            "3",
            "--floquet-ramp-steps",
            "6",
            "--scf-energy-tol",
            "1e-12",
            "--scf-density-tol",
            "1e-10",
            "--scf-residual-tol",
            "1e-10",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    lines = [
        line.split()
        for line in process.stdout.splitlines()
        if line.strip().startswith("harmonic ")
    ]
    header, *lines = lines
    assert header[:3] == ["harmonic", "Re(x,y,z)", "Im(x,y,z)"], process.stdout
    assert [int(line[1]) for line in lines] == list(range(4)), process.stdout
    moments = np.array([[float(v) for v in line[2:]] for line in lines])
    assert moments.shape == (4, 6)
    np.testing.assert_allclose(
        moments[:, :3] + 1j * moments[:, 3:],
        driven(0.37)["harmonics"],
        atol=1e-10,
        rtol=1e-10,
    )
