# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Exercise the orbital shielding of a doublet through each public surface."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gxtb_rs import gxtb_native, gxtb_rs as raw

PARAMS = str(Path(__file__).resolve().parents[2] / "data" / "parameters")
NUMBERS = np.array([6, 1, 1, 1])
POSITIONS = np.array([
    [0.02, -0.01, 0.06],
    [2.05, 0.11, -0.04],
    [-1.00, 1.76, 0.02],
    [-1.06, -1.73, -0.01],
])
CONTROLS = {
    "scf_energy_tol": 1.0e-13,
    "scf_density_tol": 1.0e-11,
    "scf_residual_tol": 1.0e-11,
}


def test_open_shell_shielding_raw_native_and_ase():
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    atoms = ase.Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr)
    positions = atoms.get_positions() / Bohr
    options = dict(params=PARAMS, uhf=1, **CONTROLS)
    with pytest.warns(UserWarning, match=r"MODEL \[sigma\]"):
        expected = raw.nmr_shieldings(NUMBERS, positions, **options)
        results = [
            gxtb_native.nmr_shieldings(NUMBERS, positions, **options),
            GxTB(**options).get_nmr_shieldings(atoms),
        ]
    for label, result in zip(("native", "ASE"), results, strict=True):
        assert result["model"] == expected["model"] == "LondonPhasePlusTmag"
        assert result["provenance"] == expected["provenance"] == "Analytic"
        assert result["converged"] is expected["converged"] is True
        assert any("fixed spin populations" in line for line in result["warnings"])
        np.testing.assert_array_equal(result["gauge_origin"], expected["gauge_origin"])
        worst = 0.0
        for atom_index, (atom, reference) in enumerate(
            zip(result["atoms"], expected["atoms"], strict=True)
        ):
            assert atom["atom_index"] == reference["atom_index"] == atom_index
            assert atom["atomic_number"] == reference["atomic_number"] == NUMBERS[atom_index]
            for key in (
                "sigma_ppm", "sigma_iso_ppm", "anisotropy_ppm",
                "diamagnetic_ppm", "giao_cross_ppm", "paramagnetic_ppm",
            ):
                np.testing.assert_allclose(atom[key], reference[key], rtol=1e-10, atol=1e-10)
            sigma = np.asarray(atom["sigma_ppm"])
            worst = max(worst, float(np.max(np.abs(sigma - reference["sigma_ppm"]))))
            assert sigma.shape == (3, 3)
            assert np.max(np.abs(sigma)) > 1.0
            pieces = np.asarray([
                atom["diamagnetic_ppm"], atom["giao_cross_ppm"], atom["paramagnetic_ppm"],
            ])
            np.testing.assert_allclose(sigma, pieces.sum(axis=0), rtol=1e-12, atol=1e-12)
        print(f"{label} compared with PyO3: max shielding difference {worst:.3e} ppm")

    with pytest.raises(ValueError, match=r"T\^mag"):
        gxtb_native.nmr_shieldings(NUMBERS, positions, tmag=False, **options)
    with pytest.raises(NotImplementedError, match="metallic DFPT"):
        gxtb_native.nmr_shieldings(NUMBERS, positions, etemp=300, **options)


@pytest.mark.skipif(not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity")
def test_open_shell_shielding_cli(tmp_path):
    xyz = tmp_path / "methyl.xyz"
    rows = [
        f"{symbol} {x:.17g} {y:.17g} {z:.17g}"
        for symbol, (x, y, z) in zip(("C", "H", "H", "H"), POSITIONS, strict=True)
    ]
    xyz.write_text("\n".join(["4", "Methyl radical in bohr", *rows, ""]), encoding="ascii")
    command = [
        os.environ["GXTB_RS_BIN"], "--params", PARAMS, "--bohr", "--multiplicity", "2",
        "--scf-energy-tol", "1e-13", "--scf-density-tol", "1e-11",
        "--scf-residual-tol", "1e-11", "--nmr-shielding", str(xyz),
    ]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    shielding = output.split("NMR shielding sigma (ppm;", 1)[1]
    shielding = shielding.split("gxtb-rs explicit energy report", 1)[0]
    assert "provenance Analytic" in shielding
    assert "fixed spin populations" in shielding
    assert "did not converge" not in shielding
    rows = re.findall(r"^\s+\[([+\-\d.\s]+)\]\s*$", shielding, re.MULTILINE)
    assert len(rows) == 3 * len(NUMBERS)
    observed = np.asarray([[float(x) for x in row.split()] for row in rows]).reshape(4, 3, 3)
    with pytest.warns(UserWarning, match=r"MODEL \[sigma\]"):
        result = gxtb_native.nmr_shieldings(NUMBERS, POSITIONS, params=PARAMS, uhf=1, **CONTROLS)
    expected = np.asarray([atom["sigma_ppm"] for atom in result["atoms"]])
    # The CLI prints every component to four decimal places in ppm.
    np.testing.assert_allclose(observed, expected, rtol=0, atol=5.01e-5)
    print(f"CLI compared with PyO3: max shielding difference {np.max(np.abs(observed - expected)):.3e} ppm")
