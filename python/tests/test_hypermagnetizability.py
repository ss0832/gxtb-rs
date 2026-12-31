# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Pure B^4 response: raw/native/ASE/CLI parity and refusal propagation."""
from pathlib import Path
import os
import re
import subprocess

import numpy as np
import pytest

from gxtb_rs import gxtb_native, gxtb_rs as raw
from gxtb_rs.gxtb_ase import Bohr, GxTB

ROOT = Path(__file__).resolve().parents[2]
PARAMS = str(ROOT / "data/parameters")
CONTROLS = dict(scf_max_cycles=500, scf_energy_tol=1e-12,
                scf_density_tol=1e-11, scf_residual_tol=1e-11)


@pytest.mark.parametrize("radical", [False, True])
@pytest.mark.parametrize("tmag", [False, True])
def test_pure_magnetic_fourth_raw_native_and_ase_parity(water, methyl, radical, tmag):
    ase = pytest.importorskip("ase")
    numbers, positions = methyl if radical else water
    # Native and ASE receive precisely the same geometry after conversion.
    atoms = ase.Atoms(numbers=numbers, positions=positions * Bohr)
    positions = atoms.get_positions() / Bohr
    uhf = int(radical)
    kwargs = dict(params=PARAMS, uhf=uhf, tmag=tmag, **CONTROLS)
    model_warning = r"^(London phase inheritance|MODEL \[hypermagnetizability\])"
    with pytest.warns(UserWarning, match=model_warning):
        expected = raw.hypermagnetizability(numbers, positions, **kwargs)
    with pytest.warns(UserWarning, match=model_warning):
        native = gxtb_native.hypermagnetizability(numbers, positions, **kwargs)
    atoms.calc = GxTB(params=PARAMS, uhf=uhf, **CONTROLS)
    with pytest.warns(UserWarning, match=model_warning):
        result = atoms.calc.get_hypermagnetizability(atoms=atoms, tmag=tmag)
    tensor = np.asarray(expected["tensor"])
    assert tensor.shape == (3, 3, 3, 3)
    assert np.isfinite(tensor).all()
    assert np.max(np.abs(tensor)) > 1e-12
    for candidate in (native, result):
        np.testing.assert_array_equal(candidate["tensor"], tensor)
        assert candidate["converged"] is True
        assert candidate["solve_count"] == 21
        assert any(line.startswith("MODEL [hypermagnetizability]") for line in candidate["warnings"])
        assert any(line.startswith("London phase inheritance") for line in candidate["warnings"])
        assert candidate["reconstruction_residual"] < 1e-7
        assert "Eh / B_au^4" in candidate["units"]
        assert "analytic" in candidate["route"]
        np.testing.assert_array_equal(candidate["magnetizability"], expected["magnetizability"])
    assert np.isclose(expected["isotropic_average"],
                      np.einsum("aabb->", tensor) / 5, rtol=1e-14, atol=0)
    from ase.calculators.calculator import all_properties
    assert set(atoms.calc.results).issubset(all_properties)


def test_pure_magnetic_fourth_refuses_fractions_and_accepts_crystals(water):
    ase = pytest.importorskip("ase")
    numbers, positions = water
    with pytest.raises(NotImplementedError, match="metallic DFPT"):
        gxtb_native.hypermagnetizability(numbers, positions, params=PARAMS, etemp=300)
    atoms = ase.Atoms(numbers=numbers, positions=positions * Bohr,
                      cell=[10, 10, 10], pbc=True)
    atoms.calc = GxTB(params=PARAMS)
    ase_result = atoms.calc.get_hypermagnetizability(atoms=atoms)
    cell = np.eye(3) * 10.0 / Bohr
    native = gxtb_native.hypermagnetizability(numbers, positions, cell=cell, params=PARAMS)
    assert native["converged"] and native["reconstruction_residual"] < 1e-6
    np.testing.assert_allclose(ase_result["tensor"], native["tensor"], rtol=1e-6)
    assert any("per primitive cell" in line for line in native["warnings"])


@pytest.mark.skipif(not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity")
def test_pure_magnetic_fourth_cli_parity_and_zero_field_guard(water, tmp_path):
    numbers, positions = water
    path = tmp_path / "water.xyz"
    path.write_text("3\nBohr\n" + "\n".join(
        f"{symbol} {x:.17g} {y:.17g} {z:.17g}"
        for symbol, (x, y, z) in zip(("O", "H", "H"), positions)) + "\n")
    command = [os.environ["GXTB_RS_BIN"], "--params", PARAMS, "--bohr",
               "--scf-max-cycles", "500", "--scf-energy-tol", "1e-12",
               "--scf-density-tol", "1e-11", "--scf-residual-tol", "1e-11",
               "--hypermagnetizability", str(path)]
    run = subprocess.run(command, capture_output=True, text=True, check=True)
    entries = re.findall(r"X\[(\d),(\d),(\d),(\d)\] = ([+\-\deE.]+)", run.stdout)
    assert len(entries) == 81
    observed = np.zeros((3, 3, 3, 3))
    for a, b, c, d, value in entries:
        observed[int(a), int(b), int(c), int(d)] = float(value)
    expected = np.asarray(gxtb_native.hypermagnetizability(
        numbers, positions, params=PARAMS, **CONTROLS)["tensor"])
    assert np.max(np.abs(observed - expected)) / np.max(np.abs(expected)) < 1e-10
    refused = subprocess.run(command[:-1] + ["--bfield", "0,0,0.1", str(path)],
                             capture_output=True, text=True)
    assert refused.returncode != 0
    assert "zero-magnetic-field reference" in refused.stdout + refused.stderr
