# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Public fixed-spin-direction J tensors for a molecular doublet."""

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
OPTIONS = dict(
    params=PARAMS,
    uhf=1,
    scf_energy_tol=1.0e-13,
    scf_density_tol=1.0e-11,
    scf_residual_tol=1.0e-11,
)
BLOCKS = ("fc", "sd", "pso", "dso", "fc_sd_cross", "total")
WARNING = r"^(MODEL \[(?:J|j fc)\]|QUADRATURE \[J dso\])"


def test_open_shell_j_raw_native_and_ase():
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    atoms = ase.Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr)
    positions = atoms.get_positions() / Bohr
    with pytest.warns(UserWarning, match=WARNING):
        raw_result = raw.spin_spin_couplings(NUMBERS, positions, **OPTIONS)
        native = gxtb_native.spin_spin_couplings(NUMBERS, positions, **OPTIONS)
        ase_result = GxTB(**OPTIONS).get_spin_spin_couplings(atoms)
    for label, result in (("native", native), ("ASE", ase_result)):
        worst = 0.0
        assert result["reference"] == raw_result["reference"]
        assert result["converged"] is raw_result["converged"] is True
        assert result["provenance"] == raw_result["provenance"] == "Analytic"
        assert any("spin direction along Cartesian z" in line for line in result["warnings"])
        assert len(result["pairs"]) == 12
        for pair, reference in zip(result["pairs"], raw_result["pairs"], strict=True):
            assert pair["atoms"] == reference["atoms"]
            for block in BLOCKS:
                tensor = np.asarray(pair["k_tensors_au"][block])
                ref = np.asarray(reference["k_tensors_au"][block])
                assert tensor.shape == (3, 3)
                np.testing.assert_allclose(tensor, ref, rtol=1e-10, atol=1e-20)
                worst = max(worst, float(np.max(np.abs(tensor - ref))))
            np.testing.assert_allclose(pair["j_tensor_hz"], reference["j_tensor_hz"], rtol=1e-10)
            assert pair["j_hz"] == pytest.approx(np.trace(pair["j_tensor_hz"]) / 3, rel=1e-12)
            assert pair["k_total"] == pytest.approx(
                np.trace(pair["k_tensors_au"]["total"]) / 3, rel=1e-12, abs=1e-20,
            )
        print(f"{label} vs PyO3: max reduced tensor difference {worst:.3e} a.u.")


@pytest.mark.skipif(not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity")
def test_open_shell_j_cli(tmp_path):
    xyz = tmp_path / "methyl.xyz"
    rows = [
        f"{symbol} {x:.17g} {y:.17g} {z:.17g}"
        for symbol, (x, y, z) in zip(("C", "H", "H", "H"), POSITIONS, strict=True)
    ]
    xyz.write_text("\n".join(["4", "Methyl radical in bohr", *rows, ""]), encoding="ascii")
    command = [
        os.environ["GXTB_RS_BIN"], "--params", PARAMS, "--bohr", "--multiplicity", "2",
        "--scf-energy-tol", "1e-13", "--scf-density-tol", "1e-11",
        "--scf-residual-tol", "1e-11", "--j-couplings", str(xyz),
    ]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    assert "Cartesian tensors in row-major order (K in a.u., J in Hz)" in output
    assert "spin direction along Cartesian z" in output
    assert "provenance Analytic" in output
    reduced = {
        (int(atom_a), int(atom_b), block): np.fromstring(values, sep=" ").reshape(3, 3)
        for atom_a, atom_b, block, values in re.findall(
            r"^  K\[(\d+),(\d+)\] (\w+) ([+\-\d.e ]+)$", output, re.MULTILINE
        )
    }
    hertz = {
        (int(atom_a), int(atom_b)): np.fromstring(values, sep=" ").reshape(3, 3)
        for atom_a, atom_b, values in re.findall(
            r"^  J\[(\d+),(\d+)\] ([+\-\d.e ]+)$", output, re.MULTILINE
        )
    }
    assert len(reduced) == 12 * len(BLOCKS)
    assert len(hertz) == 12
    with pytest.warns(UserWarning, match=WARNING):
        reference = raw.spin_spin_couplings(NUMBERS, POSITIONS, **OPTIONS)
    worst = 0.0
    for pair in reference["pairs"]:
        atoms = tuple(pair["atoms"])
        for block in BLOCKS:
            ref = np.asarray(pair["k_tensors_au"][block])
            candidate = reduced[(*atoms, block)]
            np.testing.assert_allclose(candidate, ref, rtol=6e-13, atol=1e-22)
            worst = max(worst, float(np.max(np.abs(candidate - ref))))
        np.testing.assert_allclose(hertz[atoms], pair["j_tensor_hz"], rtol=6e-13, atol=1e-14)
    print(f"CLI vs PyO3: max reduced tensor difference {worst:.3e} a.u.")
