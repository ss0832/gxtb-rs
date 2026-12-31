# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Public Faraday coefficients for the bright CO singlet TDA bands."""

import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from _ase_native import in_atomic_units
from gxtb_rs import gxtb_native, gxtb_rs as raw


PARAMS = str(Path(__file__).resolve().parents[2] / "data" / "parameters")
NUMBERS = np.array([6, 8], dtype=np.int64)
GEOMETRY = np.array([[0.0, 0.0, -1.066], [0.0, 0.0, 1.066]])
SCF = dict(params=PARAMS, scf_energy_tol=1e-13, scf_density_tol=1e-11)
WARNING = r"^MODEL \[mcd\]"


def _check_co(spectrum):
    assert spectrum["converged"] is True
    assert spectrum["max_residual"] < 1e-8
    assert any("pair-midpoint London phase" in line for line in spectrum["warnings"])
    bands = spectrum["states"]
    assert [band["degeneracy"] for band in bands] == [2, 1, 2, 2]
    assert [band["faraday_c"] for band in bands] == [0.] * 4
    assert bands[0]["faraday_a"] == pytest.approx(-7.67211038e-4, abs=1e-10)
    assert bands[1]["faraday_a"] is None
    assert bands[3]["faraday_b"] == pytest.approx(-0.029625534454, abs=1e-8)


def test_mcd_native_and_ase_match_pyo3():
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    atoms = ase.Atoms(numbers=NUMBERS, positions=GEOMETRY * Bohr)
    positions = atoms.get_positions() / Bohr
    with pytest.warns(UserWarning, match=WARNING):
        expected = raw.mcd(NUMBERS, positions, n_states=6, **SCF)
        native = gxtb_native.mcd(NUMBERS, positions, n_states=6, **SCF)
        wrapped = in_atomic_units(GxTB(**SCF).get_mcd(atoms, n_states=6), expected)
    _check_co(expected)
    for label, result in (("native", native), ("ASE", wrapped)):
        _check_co(result)
        worst = 0.0
        for got, want in zip(result["states"], expected["states"], strict=True):
            for key in ("omega", "faraday_a", "faraday_b", "faraday_c"):
                if want[key] is None:
                    assert got[key] is None
                else:
                    assert got[key] == pytest.approx(want[key], abs=1e-12, rel=1e-10)
                    worst = max(worst, abs(got[key] - want[key]))
        print(f"{label} vs PyO3 MCD maximum absolute difference {worst:.3e}")


@pytest.mark.skipif(not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity")
def test_mcd_cli(tmp_path):
    xyz = tmp_path / "co.xyz"
    xyz.write_text("2\nCO in bohr\nC 0 0 -1.066\nO 0 0 1.066\n", encoding="ascii")
    launch = [
        os.environ["GXTB_RS_BIN"], "--params", PARAMS, "--bohr", "--scf-energy-tol", "1e-13",
        "--scf-density-tol", "1e-11", "--td", "6", "--mcd", str(xyz),
    ]
    output = subprocess.run(launch, check=True, capture_output=True, text=True).stdout
    report = output.split("Magnetic circular dichroism [experimental]", 1)[1]
    before_warnings = report.split("MODEL [mcd]", 1)[0]
    assert "Converged true" in before_warnings
    with pytest.warns(UserWarning, match=WARNING):
        expected = raw.mcd(NUMBERS, GEOMETRY, n_states=6, **SCF)
    _check_co(expected)
    rows = [line.split() for line in before_warnings.splitlines()[2:] if line.strip()]
    assert len(rows) == len(expected["states"]) == 4
    worst = 0.0
    for (omega, degeneracy, a, b, c), band in zip(rows, expected["states"], strict=True):
        assert int(degeneracy) == band["degeneracy"]
        actual = [float(omega), None if a == "absent" else float(a), float(b), float(c)]
        for value, key in zip(actual, ("omega", "faraday_a", "faraday_b", "faraday_c"), strict=True):
            if band[key] is None:
                assert value is None
            else:
                assert value == pytest.approx(band[key], abs=1e-12, rel=1e-10)
                worst = max(worst, abs(value - band[key]))
    print(f"CLI vs PyO3 MCD maximum absolute difference {worst:.3e}")
