# This file is part of gxtb-rs.
"""Signed CD profiles, analytic VCD surface parity and resolved NMR widths."""
import os
import subprocess
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
from gxtb_rs import gxtb_native
from gxtb_rs import gxtb_rs as raw
from gxtb_rs.gxtb_ase import Bohr, GxTB


class _ScfControls(TypedDict):
    scf_max_cycles: int
    scf_energy_tol: float
    scf_density_tol: float
    scf_residual_tol: float


class _VcdControls(_ScfControls):
    params: str
    uhf: int


ROOT = Path(__file__).resolve().parents[2]
PARAMS = str(ROOT / "data/parameters")
CONTROLS: _ScfControls = {
    "scf_max_cycles": 500,
    "scf_energy_tol": 1e-12,
    "scf_density_tol": 1e-11,
    "scf_residual_tol": 1e-11,
}
NUMBERS = np.array([8, 8, 1, 1], dtype=np.int64)
PEROXIDE = np.array([[0., 0., 1.393673], [0., 0., -1.393673],
                    [1.767968, 0., 1.705407], [0., 1.767968, -1.705407]])


@pytest.mark.parametrize("profile", ["gaussian", "lorentzian"])
def test_signed_profiles_and_validation(profile):
    curve = raw.ecd_spectrum(np.array([3., 7.]), np.array([2., -1.]),
                             fwhm=0.2, start=0., stop=10., points=40001, profile=profile)
    assert curve["converged"] is None
    assert curve["axis_unit"] == "eV"
    assert curve["delta_epsilon_unit"] == "L mol^-1 cm^-1"
    assert np.any(curve["delta_epsilon"] < 0)
    assert np.isinf(curve["wavelength_nm"][0])
    expected = 1. if profile == "gaussian" else (
        2 * (np.arctan(70) - np.arctan(-30)) -
        (np.arctan(30) - np.arctan(-70))) / np.pi
    assert abs(np.trapezoid(curve["rotatory_density"], curve["grid"]) - expected) < 1e-8
    for width in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError, match="FWHM"):
            raw.ecd_spectrum(np.array([3.]), np.array([1.]), fwhm=width)
    with pytest.raises(ValueError, match="equal length"):
        raw.ecd_spectrum(np.array([3., 4.]), np.array([1.]))


@pytest.mark.parametrize("radical", [False, True])
def test_vcd_raw_native_ase_parity(methyl, radical):
    ase = pytest.importorskip("ase")
    numbers, positions = methyl if radical else (NUMBERS, PEROXIDE)
    atoms = ase.Atoms(numbers=numbers, positions=positions * Bohr)
    positions = atoms.get_positions() / Bohr
    kwargs: _VcdControls = {"params": PARAMS, "uhf": int(radical), **CONTROLS}
    with pytest.warns(UserWarning, match=r"^MODEL \[vcd\]"):
        raw_result = raw.vcd(numbers, positions, **kwargs)
    with pytest.warns(UserWarning, match=r"^MODEL \[vcd\]"):
        native = gxtb_native.vcd(numbers, positions, **kwargs)
    atoms.calc = GxTB(**kwargs)
    with pytest.warns(UserWarning, match=r"^MODEL \[vcd\]"):
        result = atoms.calc.get_vcd(atoms=atoms)
    for candidate in (native, result):
        assert candidate["converged"]
        assert candidate["unrestricted"] == radical
        assert candidate["magnetic_solve_count"] == 3
        for field in ("aat", "apt", "aat_electronic", "aat_nuclear", "frequencies_cm"):
            np.testing.assert_array_equal(candidate[field], raw_result[field])
        spectrum = candidate["spectrum"]
        reference = raw_result["spectrum"]
        np.testing.assert_array_equal(spectrum["grid"], reference["grid"])
        np.testing.assert_array_equal(spectrum["rotatory_density"], reference["rotatory_density"])
        np.testing.assert_array_equal(spectrum["delta_epsilon"], reference["delta_epsilon"])
    assert len(raw_result["aat"]) == 3 * len(numbers)
    for rigid, strength in zip(raw_result["rigid_body"], raw_result["rotatory_strength"]):
        if rigid:
            assert strength is None


@pytest.mark.parametrize("gauge", ["length", "velocity"])
def test_ecd_from_existing_sticks_and_ase_parity(gauge):
    ase = pytest.importorskip("ase")
    atoms = ase.Atoms(numbers=NUMBERS, positions=PEROXIDE * Bohr)
    positions = atoms.get_positions() / Bohr
    sticks = gxtb_native.td_ecd(NUMBERS, positions, params=PARAMS, n_states=3, **CONTROLS)
    expected = raw.ecd_spectrum(sticks["omega_ev"], sticks[f"rotatory_{gauge}_cgs"],
                                fwhm=0.3, start=0., stop=20., points=401)
    curve = gxtb_native.ecd_spectrum(sticks, fwhm=0.3, start=0., stop=20., points=401,
                                     gauge=gauge)
    atoms.calc = GxTB(params=PARAMS, **CONTROLS)
    observed = atoms.calc.get_ecd_spectrum(atoms=atoms, n_states=3,
                fwhm=0.3, start=0., stop=20., points=401, gauge=gauge)
    assert sticks["converged"]
    assert np.max(np.abs(expected["delta_epsilon"])) > 1e-5
    assert expected["axis_unit"] == "eV"
    assert expected["delta_epsilon_unit"] == "L mol^-1 cm^-1"
    for candidate in (curve, observed):
        assert candidate["converged"] == sticks["converged"]
        assert candidate["max_residual"] == sticks["max_residual"]
        assert candidate["warnings"] == sticks["warnings"]
        assert candidate["gauge"] == gauge
        for field in ("grid", "wavelength_nm", "rotatory_density", "delta_epsilon"):
            np.testing.assert_array_equal(candidate[field], expected[field])
    with pytest.raises(ValueError, match="gauge"):
        gxtb_native.ecd_spectrum(sticks, gauge="bad")


def test_nmr_from_water_shieldings_and_ase_parity(water):
    ase = pytest.importorskip("ase")
    numbers, positions = water
    atoms = ase.Atoms(numbers=numbers, positions=positions * Bohr)
    positions = atoms.get_positions() / Bohr
    with pytest.warns(UserWarning, match=r"^MODEL \[sigma\]"):
        shieldings = gxtb_native.nmr_shieldings(numbers, positions, params=PARAMS, **CONTROLS)
    assert shieldings["converged"]
    reference = 31.7
    width = 0.1
    sticks = np.asarray([
        reference - atom["sigma_iso_ppm"]
        for atom in shieldings["atoms"] if atom["atomic_number"] == 1
    ])
    assert sticks.shape == (2,)
    expected = raw.nmr_spectrum(sticks, np.array([1, 1], dtype=np.int64), fwhm_ppm=width)
    native = gxtb_native.nmr_spectrum(shieldings, references={1: reference}, element=1,
                                     fwhm_ppm=width)
    atoms.calc = GxTB(params=PARAMS, **CONTROLS)
    with pytest.warns(UserWarning, match=r"^MODEL \[sigma\]"):
        wrapped = atoms.calc.get_nmr_spectrum(atoms=atoms, references={1: reference}, element=1,
                                             fwhm_ppm=width)
    semiwidth = width / 2
    spectrum = np.asarray(expected["grid_ppm"])
    analytic = np.sum(semiwidth / (np.pi * ((spectrum[:, None] - sticks)**2 + semiwidth**2)), axis=1)
    assert np.max(analytic) > 1.0
    np.testing.assert_allclose(expected["intensity"][:, 0], analytic, rtol=2e-15)
    for result in (native, wrapped):
        assert result["axis"] == "chemical shift"
        assert result["converged"] is True
        assert result["warnings"] == shieldings["warnings"]
        assert result["elements"] == [1]
        assert result["fwhm_ppm"] == width
        np.testing.assert_array_equal(result["sticks_ppm"], sticks)
        for field in ("grid_ppm", "intensity"):
            np.testing.assert_array_equal(result[field], expected[field])


def test_nmr_width_sampling_and_native_reference_policy():
    curve = raw.nmr_spectrum(np.array([0.0137, 100.]), np.array([1, 8], dtype=np.int64), fwhm_ppm=.01)
    assert curve["elements"] == [1, 8]
    assert len(curve["grid_ppm"]) > 2001
    assert curve["spacing_ppm"] <= .01 / 32
    assert curve["fwhm_ppm"] == .01
    with pytest.raises(ValueError, match="cannot resolve"):
        raw.nmr_spectrum(np.array([0., 100.]), np.array([1, 8], dtype=np.int64), points=2001)
    synthetic = {
        "atoms": [{"atomic_number": 1, "sigma_iso_ppm": 31.},
                  {"atomic_number": 8, "sigma_iso_ppm": 150.}],
        "converged": False,
        "warnings": ["test"],
    }
    with pytest.raises(ValueError, match="every selected"):
        gxtb_native.nmr_spectrum(synthetic, references={1: 31.7})
    selected = gxtb_native.nmr_spectrum(synthetic, references={1: 31.7}, element=1)
    assert selected["axis"] == "chemical shift"
    assert selected["converged"] is False
    assert selected["warnings"] == ["test"]
    np.testing.assert_allclose(selected["sticks_ppm"], [.7], atol=1e-14)


def _cli_geometry(tmp_path, numbers, positions):
    symbols = {1: "H", 6: "C", 8: "O"}
    path = tmp_path / "molecule.xyz"
    path.write_text(f"{len(numbers)}\nBohr\n" + "\n".join(
        f"{symbols[int(z)]} {x:.17g} {y:.17g} {w:.17g}"
        for z, (x, y, w) in zip(numbers, positions)) + "\n")
    return [os.environ["GXTB_RS_BIN"], "--params", PARAMS, "--bohr",
            "--scf-max-cycles", "500", "--scf-energy-tol", "1e-12",
            "--scf-density-tol", "1e-11", "--scf-residual-tol", "1e-11", str(path)]


@pytest.mark.skipif(not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity")
def test_vcd_cli_spectrum_parity(tmp_path):
    command = _cli_geometry(tmp_path, NUMBERS, PEROXIDE)
    vcd_file = tmp_path / "vcd.csv"
    proc = subprocess.run(command + ["--vcd-spectrum", str(vcd_file), "--cd-range", "0,4000",
                          "--cd-points", "101", "--cd-fwhm", "12"],
                          check=False, text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    with pytest.warns(UserWarning, match=r"^MODEL \[vcd\]"):
        expected = raw.vcd(NUMBERS, PEROXIDE, params=PARAMS, points=101, fwhm=12., **CONTROLS)
    grid = np.loadtxt(vcd_file, delimiter=",")
    np.testing.assert_allclose(grid[:, 0], expected["spectrum"]["grid"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(grid[:, 2], expected["spectrum"]["delta_epsilon"], rtol=1e-9, atol=1e-12)


@pytest.mark.skipif(not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity")
def test_ecd_cli_spectrum_parity(tmp_path):
    command = _cli_geometry(tmp_path, NUMBERS, PEROXIDE)
    ecd_file = tmp_path / "ecd.csv"
    # CLI's streamed reference and the materialized Python reference obey the
    # same SCF contract but have different rounding paths. Converge that
    # reference before judging the broadened response; keep the parity gate.
    ecd_command = command + ["--scf-energy-tol", "1e-15", "--scf-density-tol", "1e-14",
                              "--scf-residual-tol", "1e-14", "--td-tol", "1e-10"]
    proc = subprocess.run(ecd_command + ["--td", "3", "--ecd-spectrum", str(ecd_file),
                          "--cd-range", "0,20", "--cd-points", "101", "--cd-fwhm", "0.3"],
                          check=False, text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    sticks = gxtb_native.td_ecd(NUMBERS, PEROXIDE, params=PARAMS, n_states=3,
                tolerance=1e-10, scf_max_cycles=500, scf_energy_tol=1e-15,
                scf_density_tol=1e-14, scf_residual_tol=1e-14)
    grid = np.loadtxt(ecd_file, delimiter=",")
    for gauge, column in (("length", 2), ("velocity", 4)):
        curve = gxtb_native.ecd_spectrum(sticks, gauge=gauge, start=0., stop=20., points=101, fwhm=.3)
        np.testing.assert_allclose(grid[:, column], curve["delta_epsilon"], rtol=1e-9, atol=1e-12)


@pytest.mark.skipif(not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity")
def test_nmr_cli_width_alias_and_ase_parity(water, tmp_path):
    ase = pytest.importorskip("ase")
    numbers, positions = water
    atoms = ase.Atoms(numbers=numbers, positions=positions * Bohr)
    positions = atoms.get_positions() / Bohr
    atoms.calc = GxTB(params=PARAMS, **CONTROLS)
    with pytest.warns(UserWarning, match=r"^MODEL \[sigma\]"):
        expected = atoms.calc.get_nmr_spectrum(atoms=atoms, element=1, fwhm_ppm=.1)
    command = _cli_geometry(tmp_path, numbers, positions)
    for flag in ("--nmr-fwhm", "--nmr-broadening"):
        path = tmp_path / (flag[2:] + ".txt")
        proc = subprocess.run(command + ["--nmr-spectrum", str(path), "--nmr-element", "H", flag, "0.1"],
                              check=False, text=True, capture_output=True)
        assert proc.returncode == 0, proc.stderr + proc.stdout
        grid = np.loadtxt(path)
        np.testing.assert_allclose(grid[:, 0], expected["grid_ppm"], rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(grid[:, 1], expected["intensity"][:, 0], rtol=1e-8, atol=1e-10)
