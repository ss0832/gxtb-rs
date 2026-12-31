# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Match the electric-response API to the symmetric-density Floquet benchmark."""

import csv
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _ase_native import in_atomic_units
from ase import Atoms
from gxtb_rs import gxtb_native
from gxtb_rs.gxtb_ase import Bohr, GxTB


@pytest.mark.filterwarnings(r"ignore:MODEL \[(beta|gamma)\(w\)\]:UserWarning")
def test_complete_electric_tensors_used_by_the_floquet_comparison() -> None:
    fixture = Path(__file__).resolve().parents[2] / "validation/floquet/water.json"
    reference = json.loads(fixture.read_text(encoding="utf-8"))
    with fixture.with_name("scc-components.csv").open(encoding="utf-8", newline="") as source:
        components = [row for row in csv.DictReader(source) if row["kernel"] == "real_symmetric"]
    numbers = np.asarray(reference["atomic_numbers"])
    positions = np.asarray(reference["positions_bohr"])
    atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    scf: dict[str, Any] = {
        "etemp": 0.0,
        "scf_energy_tol": 1e-12,
        "scf_density_tol": 1e-10,
        "scf_residual_tol": 1e-10,
    }
    calculator = GxTB(**scf)
    omega = reference["screened_omega"]
    for key, native, ase in [
        (
            "screened_alpha",
            gxtb_native.dynamic_polarizability(numbers, positions, [omega], **scf)[0],
            calculator.get_dynamic_polarizability(atoms, [omega])[0],
        ),
        (
            "screened_beta_shg",
            gxtb_native.hyperpolarizability(numbers, positions, process="shg", omega=omega, **scf),
            calculator.get_hyperpolarizability(atoms, process="shg", omega=omega),
        ),
        (
            "screened_gamma_thg",
            gxtb_native.second_hyperpolarizability(
                numbers, positions, process="thg", omega=omega, **scf
            ),
            calculator.get_second_hyperpolarizability(atoms, process="thg", omega=omega),
        ),
    ]:
        assert native["converged"] and ase["converged"]
        ase = in_atomic_units(ase, native)
        expected = np.asarray(reference[key])
        order = expected.ndim - 1
        # The driven-density calculation extrapolates four finite amplitudes.
        # Each extra field division amplifies its absolute Fock convergence error.
        tolerance = {1: 1e-8, 2: 1e-7, 3: 5e-5}[order]
        driven = np.full(expected.shape, np.nan)
        for row in components:
            if int(row["order"]) == order:
                output = "xyz".index(row["output"])
                inputs = ["xyz".index(axis) for axis in row["inputs"]]
                for permutation in itertools.permutations(inputs):
                    driven[(output, *permutation)] = float(row["richardson"])
        assert np.isfinite(driven).all()
        for observed in (native, ase):
            assert np.shape(observed["tensor"]) == expected.shape
            np.testing.assert_allclose(observed["tensor"], expected, rtol=1e-9, atol=1e-10)
            np.testing.assert_allclose(observed["tensor"], driven, rtol=0.0, atol=tolerance)
