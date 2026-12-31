# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Public optical response of a stable chiral doublet."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from _ase_native import in_atomic_units

from gxtb_rs import gxtb_native, gxtb_rs as raw

PARAMS = str(Path(__file__).resolve().parents[2] / "data" / "parameters")
NUMBERS = np.array([8, 8, 1, 1])
ANGLE = np.deg2rad(110.0)
POSITIONS = np.array([
    [0.0, 0.0, 1.393673],
    [0.0, 0.0, -1.393673],
    [1.767968, 0.0, 1.705407],
    [1.767968 * np.cos(ANGLE), 1.767968 * np.sin(ANGLE), -1.705407],
])
OMEGAS = [0.0, 0.005, 0.012]
ORIGIN = [0.13, -0.07, 0.05]
OPTIONS = dict(
    params=PARAMS, charge=1, uhf=1, scf_energy_tol=1e-13, scf_density_tol=1e-11,
)
TENSORS = {"g_prime": (3, 3), "alpha_length": (3, 3), "dipole_quadrupole": (3, 3, 3)}
WARNING = r"^MODEL \[optical-activity\]"


def test_open_shell_optical_activity_raw_native_and_ase():
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    atoms = ase.Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr)
    positions = atoms.get_positions() / Bohr
    with pytest.warns(UserWarning, match=WARNING):
        expected = raw.optical_activity(NUMBERS, positions, OMEGAS, origin=ORIGIN, **OPTIONS)
        native = gxtb_native.optical_activity(
            NUMBERS, positions, OMEGAS, origin=ORIGIN, **OPTIONS,
        )
        ase_result = GxTB(**OPTIONS).get_optical_activity(atoms, omegas=OMEGAS, origin=ORIGIN)
    ase_result = in_atomic_units(ase_result, expected)
    for label, result in (("native", native), ("ASE", ase_result)):
        worst = 0.0
        for entry, reference, omega in zip(result, expected, OMEGAS, strict=True):
            assert reference["omega"] == omega
            assert entry["omega"] == pytest.approx(omega, rel=1e-14)
            assert entry["converged"] is reference["converged"] is True
            assert entry["lowest_excitation"] == pytest.approx(reference["lowest_excitation"])
            assert any("collinear UHF" in line for line in entry["warnings"])
            np.testing.assert_allclose(entry["origin"], ORIGIN, rtol=1e-14)
            for key, shape in TENSORS.items():
                actual = np.asarray(entry[key])
                assert actual.shape == shape
                np.testing.assert_allclose(actual, reference[key], rtol=1e-10, atol=1e-12)
                worst = max(worst, float(np.max(np.abs(actual - reference[key]))))
            if omega == 0:
                np.testing.assert_array_equal(entry["g_prime"], np.zeros((3, 3)))
            else:
                assert abs(entry["isotropic"]) > 1e-7
        print(f"{label} vs PyO3: max optical response difference {worst:.3e} a.u.")


@pytest.mark.skipif(not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity")
def test_open_shell_optical_activity_cli(tmp_path):
    xyz = tmp_path / "peroxide-cation.xyz"
    rows = [
        f"{symbol} {x:.17g} {y:.17g} {z:.17g}"
        for symbol, (x, y, z) in zip(("O", "O", "H", "H"), POSITIONS, strict=True)
    ]
    xyz.write_text("\n".join(["4", "H2O2+ in bohr", *rows, ""]), encoding="ascii")
    command = [
        os.environ["GXTB_RS_BIN"], "--params", PARAMS, "--bohr", "--charge", "1",
        "--multiplicity", "2", "--scf-energy-tol", "1e-13", "--scf-density-tol", "1e-11",
        "--optical-activity", ",".join(map(str, OMEGAS)), "--optical-activity-origin",
        ",".join(map(str, ORIGIN)), str(xyz),
    ]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    assert "collinear UHF" in output
    with pytest.warns(UserWarning, match=WARNING):
        reference = raw.optical_activity(NUMBERS, POSITIONS, OMEGAS, origin=ORIGIN, **OPTIONS)
    patterns = {
        "g_prime": r"^    [xyz] ([+\-\d.e ]+)$",
        "alpha_length": r"^    alpha_length\[[xyz]\] ([+\-\d.e ]+)$",
        "dipole_quadrupole": r"^    dipole_quadrupole\[[xyz],[xyz]\] ([+\-\d.e ]+)$",
    }
    worst = 0.0
    blocks = output.split("  omega = ")[1:]
    for block, entry in zip(blocks, reference, strict=True):
        assert float(block.split()[0]) == entry["omega"]
        assert "converged true" in block
        for key, shape in TENSORS.items():
            rows = re.findall(patterns[key], block, re.MULTILINE)
            actual = np.asarray([np.fromstring(row, sep=" ") for row in rows]).reshape(shape)
            np.testing.assert_allclose(actual, entry[key], rtol=6e-11, atol=3e-13)
            worst = max(worst, float(np.max(np.abs(actual - entry[key]))))
    print(f"CLI vs PyO3: max optical response difference {worst:.3e} a.u.")


def test_open_shell_roa_native_and_ase():
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    atoms = ase.Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr)
    positions = atoms.get_positions() / Bohr
    with pytest.warns(UserWarning, match=r"^MODEL \[roa\]"):
        expected = raw.roa(NUMBERS, positions, 0.012, origin=ORIGIN, **OPTIONS)
        native = gxtb_native.roa(NUMBERS, positions, 0.012, origin=ORIGIN, **OPTIONS)
        wrapped = GxTB(**OPTIONS).get_roa(atoms, omega=0.012, origin=ORIGIN)
    wrapped = in_atomic_units(wrapped, expected)
    tensors = {
        "alpha": (3, 3),
        "g_prime": (3, 3),
        "dipole_quadrupole": (3, 3, 3),
        "dalpha_dr": (12, 3, 3),
        "dg_prime_dr": (12, 3, 3),
        "ddipole_quadrupole_dr": (12, 3, 3, 3),
    }
    for label, result in (("native", native), ("ASE", wrapped)):
        worst = 0.0
        assert expected["omega"] == 0.012
        assert result["omega"] == pytest.approx(0.012, rel=1e-14)
        assert result["converged"] is expected["converged"] is True
        assert result["hessian_converged"] is expected["hessian_converged"] is True
        assert result["lowest_excitation"] == pytest.approx(expected["lowest_excitation"])
        assert any("collinear UHF" in line for line in result["warnings"])
        np.testing.assert_allclose(result["origin"], ORIGIN, rtol=1e-14)
        for key, shape in tensors.items():
            observed = np.asarray(result[key])
            assert observed.shape == shape
            np.testing.assert_allclose(observed, expected[key], rtol=1e-10, atol=1e-12)
            worst = max(worst, float(np.max(np.abs(observed - expected[key]))))
        assert len(result["modes"]) == len(expected["modes"]) == 12
        for observed, reference in zip(result["modes"], expected["modes"], strict=True):
            assert observed.keys() == reference.keys()
            for key, value in observed.items():
                if key == "rigid_body":
                    assert value == reference[key]
                else:
                    np.testing.assert_allclose(value, reference[key], rtol=1e-10, atol=1e-12)
                    worst = max(worst, float(np.max(np.abs(np.asarray(value) - reference[key]))))
        vibrations = [mode for mode in result["modes"] if not mode["rigid_body"]]
        assert len(vibrations) == 6
        assert max(abs(mode["cid_backward"]) for mode in vibrations) > 1e-7
        print(f"{label} vs PyO3: max ROA absolute difference {worst:.3e} across tensors and modes")

    reflection = np.array([1.0, -1.0, 1.0])
    with pytest.warns(UserWarning, match=r"^MODEL \[roa\]"):
        mirror = raw.roa(
            NUMBERS, positions * reflection, 0.012,
            origin=(np.asarray(ORIGIN) * reflection).tolist(), **OPTIONS,
        )
    for a, b in zip(native["modes"], mirror["modes"], strict=True):
        assert a["rigid_body"] == b["rigid_body"]
        if a["rigid_body"]:
            continue
        for key in ("frequency_cm", "raman_activity", "alpha_squared", "beta_alpha_squared"):
            assert a[key] == pytest.approx(b[key], rel=1e-8, abs=1e-10)
        for key in ("cid_forward", "cid_backward", "cid_polarized_90", "cid_depolarized_90"):
            assert a[key] == pytest.approx(-b[key], rel=1e-8, abs=1e-10)


@pytest.mark.skipif(not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity")
def test_open_shell_roa_cli(tmp_path):
    xyz = tmp_path / "peroxide-cation.xyz"
    rows = [
        f"{symbol} {x:.17g} {y:.17g} {z:.17g}"
        for symbol, (x, y, z) in zip(("O", "O", "H", "H"), POSITIONS, strict=True)
    ]
    xyz.write_text("\n".join(["4", "H2O2+ in bohr", *rows, ""]), encoding="ascii")
    command = [
        os.environ["GXTB_RS_BIN"], "--params", PARAMS, "--bohr", "--charge", "1",
        "--multiplicity", "2", "--scf-energy-tol", "1e-13", "--scf-density-tol", "1e-11",
        "--roa", "0.012", "--optical-activity-origin", ",".join(map(str, ORIGIN)), str(xyz),
    ]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    report = output.split("Raman optical activity [experimental]", 1)[1]
    assert "collinear UHF" in report
    assert "Converged true" in report and "Hessian converged true" in report
    with pytest.warns(UserWarning, match=r"^MODEL \[roa\]"):
        expected = raw.roa(NUMBERS, POSITIONS, 0.012, origin=ORIGIN, **OPTIONS)
    columns = (
        "frequency_cm", "raman_activity", "beta_g_squared", "beta_a_squared", "cid_backward",
        "cid_forward", "cid_polarized_90", "cid_depolarized_90",
    )
    numeric = r"[+\-]?\d+\.\d+(?:e[+\-]?\d+)?"
    rows = re.findall(rf"^\s+({numeric}(?: +{numeric}){{7}}) *$", report, re.MULTILINE)
    vibrations = [mode for mode in expected["modes"] if not mode["rigid_body"]]
    values = np.array([np.fromstring(row, sep=" ") for row in rows])
    reference = np.array([[mode[key] for key in columns] for mode in vibrations])
    assert values.shape == reference.shape == (6, 8)
    np.testing.assert_allclose(values[:, 0], reference[:, 0], rtol=0.0, atol=0.005)
    np.testing.assert_allclose(values[:, 1:], reference[:, 1:], rtol=5e-5, atol=1e-12)
    print(f"CLI vs PyO3: max ROA absolute differences per column {np.max(abs(values - reference), axis=0)}")
