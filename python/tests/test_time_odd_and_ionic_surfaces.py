# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Native, ASE and CLI surfaces of the time-odd exchange option, the open-shell
frozen Floquet model and the two-component ionic-core spectrum.

The native entry points call the Rust library functions directly, so they are
the Rust values; the ASE methods and the CLI must reproduce them. The Floquet
reference values below are the Richardson-extrapolated `full_complex`
self-consistent Floquet results of `tests/time_odd_exchange.rs`, which the
Rust response route meets to 1.3e-8 (beta) and 2.0e-4 (gamma).
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from ase import Atoms
from gxtb_rs import cli_main, gxtb_native
from gxtb_rs.gxtb_ase import Bohr, GxTB, Hartree

# The calculator's own CODATA 2018 conversions, not ASE's older ones, so the
# native arrays and the ASE atoms describe the same geometry.
BOHR = Bohr
NH3_ANGSTROM = [[0.01, -0.02, 0.11], [0.95, 0.02, -0.26], [-0.46, 0.82, -0.28], [-0.48, -0.80, -0.27]]
NH3 = np.array(NH3_ANGSTROM) / BOHR
NH3_Z = [7, 1, 1, 1]
NH2_ANGSTROM = [[0.02, -0.01, 0.12], [0.93, 0.03, -0.31], [-0.44, 0.85, -0.29]]
NH2 = np.array(NH2_ANGSTROM) / BOHR
NH2_Z = [7, 1, 1]
OMEGA = 0.05
P = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
TIGHT = dict(etemp=0.0, scf_energy_tol=1e-12, scf_residual_tol=1e-10)
# Second and third harmonics of the full_complex Floquet density at fields of
# 0.004 and 0.008 a.u., extrapolated to zero field.
FLOQUET_BETA = np.array([2.48006101015376, 3.7994579780197695, 1.0720857791885499])
FLOQUET_GAMMA = np.array([6.581844894902869, 10.36427369179916, 3.3100720858117865])


def _xyz(tmp_path, name, symbols, positions):
    path = tmp_path / f"{name}.xyz"
    rows = "\n".join(f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in zip(symbols, positions))
    path.write_text(f"{len(symbols)}\n{name}\n{rows}\n")
    return path


def _rows_after(text, header, count):
    tail = text.split(header, 1)[1].splitlines()[1:]
    return np.array([[float(v) for v in line.split()] for line in tail[:count]])


def test_time_odd_alpha_beta_gamma_native_ase_and_cli(tmp_path, capfd):
    alpha0 = gxtb_native.dynamic_polarizability(NH3_Z, NH3, [OMEGA], **TIGHT)[0]
    alpha = gxtb_native.dynamic_polarizability(NH3_Z, NH3, [OMEGA], time_odd_exchange=True, **TIGHT)[0]
    assert alpha["time_odd_exchange"] is True and alpha0["time_odd_exchange"] is False
    # Non-vacuity: the kernel moves alpha.p by ~1.5e-3 and the lowest paired
    # root from 0.630 to 0.553 Eh.
    assert np.abs((alpha["tensor"] - alpha0["tensor"]) @ P).max() > 5e-4
    assert alpha["lowest_excitation"] == pytest.approx(0.5529368, abs=1e-6)
    beta = gxtb_native.hyperpolarizability(
        NH3_Z, NH3, process="shg", omega=OMEGA, time_odd_exchange=True, **TIGHT
    )
    np.testing.assert_allclose(np.einsum("ijk,j,k->i", beta["tensor"], P, P), FLOQUET_BETA, rtol=0, atol=1e-7)
    gamma = gxtb_native.second_hyperpolarizability(
        NH3_Z, NH3, process="thg", omega=OMEGA, time_odd_exchange=True, **TIGHT
    )
    np.testing.assert_allclose(
        np.einsum("ijkl,j,k,l->i", gamma["tensor"], P, P, P), FLOQUET_GAMMA, rtol=0, atol=5e-4
    )

    atoms = Atoms("NH3", positions=NH3_ANGSTROM)
    calc = GxTB(etemp=0.0)
    ase_alpha = calc.get_dynamic_polarizability(atoms, omegas=[OMEGA], time_odd_exchange=True)[0]
    ase_beta = calc.get_hyperpolarizability(atoms, process="shg", omega=OMEGA, time_odd_exchange=True)
    ase_gamma = calc.get_second_hyperpolarizability(
        atoms, process="thg", omega=OMEGA, time_odd_exchange=True
    )
    default_alpha = gxtb_native.dynamic_polarizability(
        NH3_Z, NH3, [OMEGA], time_odd_exchange=True, etemp=0.0
    )[0]
    default_beta = gxtb_native.hyperpolarizability(
        NH3_Z, NH3, process="shg", omega=OMEGA, time_odd_exchange=True, etemp=0.0
    )
    default_gamma = gxtb_native.second_hyperpolarizability(
        NH3_Z, NH3, process="thg", omega=OMEGA, time_odd_exchange=True, etemp=0.0
    )
    # ASE reports angstrom and eV: (energy, length) powers (0, 3), (-2, 3), (-3, 4).
    np.testing.assert_allclose(ase_alpha["tensor"] / Bohr**3, default_alpha["tensor"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        ase_beta["tensor"] * Hartree**2 / Bohr**3, default_beta["tensor"], rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        ase_gamma["tensor"] * Hartree**3 / Bohr**4, default_gamma["tensor"], rtol=1e-9, atol=1e-8
    )

    path = _xyz(tmp_path, "nh3", ["N", "H", "H", "H"], NH3_ANGSTROM)
    assert cli_main([
        "response", str(path), "--etemp", "0", "--time-odd-exchange",
        "--alpha-omega", str(OMEGA),
        "--beta", "--beta-process", "shg", "--beta-omega", str(OMEGA),
        "--gamma", "--gamma-process", "thg", "--gamma-omega", str(OMEGA),
    ]) == 0
    out = capfd.readouterr().out
    assert out.count("time-odd exchange included") == 3
    cli_alpha = _rows_after(out, "dynamic dipole polarizability at omega", 3)
    np.testing.assert_allclose(cli_alpha, default_alpha["tensor"], rtol=0, atol=2e-6)
    blocks = re.findall(r"\(([xyz]), ([xyz])\):\n((?:\s+[-\d.eE+]+\s+[-\d.eE+]+\s+[-\d.eE+]+\n){3})", out)
    axes = "xyz"
    cli_gamma = np.zeros((3, 3, 3, 3))
    for a, b, rows in blocks[:9]:
        cli_gamma[axes.index(a), axes.index(b)] = [[float(v) for v in r.split()] for r in rows.strip().splitlines()]
    np.testing.assert_allclose(cli_gamma, default_gamma["tensor"], rtol=0, atol=2e-6)
    max_abs = float(re.search(r"max \|beta\| = ([-\d.eE+]+)", out).group(1))
    assert max_abs == pytest.approx(default_beta["max_abs"], rel=1e-6)


def test_time_odd_open_shell_and_refusals(tmp_path, capfd):
    # The open-shell route on the amino radical: native equals ASE.
    alpha = gxtb_native.dynamic_polarizability(
        NH2_Z, NH2, [0.02], uhf=1, time_odd_exchange=True, **TIGHT
    )[0]
    alpha0 = gxtb_native.dynamic_polarizability(NH2_Z, NH2, [0.02], uhf=1, **TIGHT)[0]
    assert alpha["lowest_excitation"] < alpha0["lowest_excitation"]
    ase_alpha = GxTB(etemp=0.0, uhf=1, scf_energy_tol=1e-12, scf_residual_tol=1e-10).get_dynamic_polarizability(
        Atoms("NH2", positions=NH2_ANGSTROM), omegas=[0.02], time_odd_exchange=True
    )[0]
    # The ASE calculator converges with its own default SCF tolerances.
    np.testing.assert_allclose(ase_alpha["tensor"] / Bohr**3, alpha["tensor"], rtol=1e-7, atol=1e-8)
    # Damping is refused with the reason, on both surfaces.
    with pytest.raises(NotImplementedError, match="time-odd exchange"):
        gxtb_native.dynamic_polarizability(NH3_Z, NH3, [OMEGA], damping=0.01, time_odd_exchange=True, **TIGHT)
    path = _xyz(tmp_path, "nh3", ["N", "H", "H", "H"], NH3_ANGSTROM)
    capfd.readouterr()
    assert cli_main(["response", str(path), "--etemp", "0", "--time-odd-exchange"]) != 0
    assert "--time-odd-exchange configures the excitations and the frequency-dependent response" in "".join(capfd.readouterr())


def test_open_shell_floquet_native_ase_and_cli(tmp_path, capfd):
    options = dict(cutoff=4, harmonic_order=2, ramp_steps=6)
    native = gxtb_native.floquet_spectrum(NH2_Z, NH2, 0.08, 0.004, [0.0, 0.0, 1.0], uhf=1, **options, **TIGHT)
    assert native["spin"] == "unrestricted" and native["converged"]
    alpha, beta = native["alpha"], native["beta"]
    # Seven valence electrons: four alpha, three beta.
    assert (alpha["electron_count"], beta["electron_count"], native["electron_count"]) == (4, 3, 7)
    np.testing.assert_allclose(native["harmonics"], alpha["harmonics"] + beta["harmonics"], rtol=0, atol=1e-14)
    restricted = gxtb_native.floquet_spectrum(NH3_Z, NH3, 0.08, 0.004, **options, **TIGHT)
    assert restricted["spin"] == "restricted" and "quasienergies" in restricted

    path = _xyz(tmp_path, "nh2", ["N", "H", "H"], NH2_ANGSTROM)
    capfd.readouterr()
    assert cli_main([
        "--uhf", "1", "--etemp", "0", "--scf-energy-tol", "1e-12", "--scf-residual-tol", "1e-10",
        str(path), "--floquet", "0.08,0.004",
        "--floquet-cutoff", "4", "--floquet-harmonics", "2", "--floquet-ramp-steps", "6",
    ]) == 0
    out = capfd.readouterr().out
    summed = out.split("spin-summed observables")[1]
    rows = [line.split()[2:] for line in summed.splitlines() if line.strip().startswith("harmonic ") and "Re(" not in line]
    cli = np.array([[float(v) for v in row] for row in rows])
    expected = np.hstack([np.real(native["harmonics"]), np.imag(native["harmonics"])])
    np.testing.assert_allclose(cli, expected, rtol=1e-8, atol=1e-11)


def test_two_component_interfaces(tmp_path, capfd):
    options = {"n_levels": 4, "shells": 3, "largest_exponent": 0.75, "ratio": 2.5}
    native = gxtb_native.ionic_two_component_excitations([87], [[0.0, 0.0, 0.0]], **options)
    ase_result = GxTB(uhf=1).get_ionic_two_component_excitations(
        Atoms("Fr", positions=[[0.0, 0.0, 0.0]]), **options,
    )
    assert native["converged"] and ase_result["converged"]
    assert native["spin_orbit_atoms"] == [0]
    assert all(level["degeneracy"] % 2 == 0 for level in native["levels"])
    for first, second in zip(native["lines"], ase_result["lines"], strict=True):
        assert first["excitation_energy_hartree"] * Hartree == pytest.approx(second["excitation_energy_ev"], abs=1e-9, rel=0)
        assert first["oscillator_strength"] == pytest.approx(second["oscillator_strength"], abs=1e-10, rel=0)
    path = _xyz(tmp_path, "fr", ["Fr"], [[0.0, 0.0, 0.0]])
    capfd.readouterr()
    assert cli_main([
        "excited", str(path), "--uhf", "1", "--ionic-two-component-excitations", "4",
        "--ionic-shells", "3", "--ionic-exponent", "0.75", "--ionic-ratio", "2.5",
    ]) == 0
    stdout = capfd.readouterr().out.split("# final_level excitation_Eh f Sxx Syy Szz (e2 a0^2)\n")[1]
    rows = np.array([[float(v) for v in line.split()] for line in stdout.splitlines()[: len(native["lines"])]])
    np.testing.assert_allclose(rows[:, 1], [line["excitation_energy_hartree"] for line in native["lines"]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(rows[:, 2], [line["oscillator_strength"] for line in native["lines"]], rtol=0, atol=1e-12)


def test_ionic_gradient_reports_the_discarded_metric_directions():
    result = gxtb_native.ionic_energy_gradient(
        [1], [[0.0, 0.0, 0.0]], uhf=1, shells=2, max_l=0, coordinates=[0]
    )
    assert result["discarded_metric_directions"] >= 0
    assert result["metric_cutoff_margin"] > 0
