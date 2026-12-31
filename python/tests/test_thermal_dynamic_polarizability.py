# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Equilibrium and retarded dipole response on real fractional occupations."""

import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from gxtb_rs import gxtb_native, gxtb_rs
from gxtb_rs.gxtb_ase import Bohr, GxTB


# The ASE surface converts at its unit boundary (0.5.1): energies and
# frequencies to eV, alpha to angstrom^3, beta and gamma to their e/angstrom/eV
# forms. Inputs (omega, damping) stay in Hartree.
from gxtb_rs import _ase_units as _au  # noqa: E402

ENERGY = _au._factor(*_au._ENERGY[:2])
RESPONSE = {1: _au._factor(*_au._VOLUME[:2]), 2: _au._factor(*_au._BETA[:2]), 3: _au._factor(*_au._GAMMA[:2])}



@pytest.mark.parametrize(("center", "spin"), [(8, 0), (7, 1)])
def test_ensemble_alpha_public_surfaces(center, spin, tmp_path: Path, capfd):
    numbers = np.array([center, 1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [1.46, 1.08, 0.0], [-1.43, 1.12, 0.03]])
    controls: dict[str, Any] = {
        "uhf": spin,
        "etemp": 20_000.0,
        "efield": (0.002, -0.001, 0.004),
        "scf_energy_tol": 1e-12,
        "scf_density_tol": 1e-10,
        "scf_residual_tol": 1e-10,
    }
    atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    ase = GxTB(**controls)
    width = 0.0082
    driven = gxtb_native.dynamic_polarizability(
        numbers, positions, [0.0, 0.031], damping=width, **controls
    )
    raw = gxtb_rs.dynamic_polarizability(
        numbers, positions, [0.0, 0.031], damping=width, **controls
    )
    wrapped = ase.get_dynamic_polarizability(atoms, omegas=[0.0, 0.031], damping=width)
    for native, extension, surface in zip(driven, raw, wrapped, strict=True):
        for entry, energy in ((native, 1.0), (extension, 1.0), (surface, ENERGY)):
            assert entry["converged"] and entry["provenance"] == "Analytic"
            assert entry["regime"] == "Collisionless"
            assert entry["damping"] == pytest.approx(width * energy, rel=1e-15)
            residual = entry["max_residual"]
            assert residual is not None and residual < 1e-7
        for key in ("tensor", "tensor_imaginary"):
            assert native[key].shape == (3, 3)
            np.testing.assert_allclose(native[key], extension[key], atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                native[key] * RESPONSE[1], surface[key], atol=1e-10 * RESPONSE[1], rtol=0
            )
    assert np.max(np.abs(driven[1]["tensor_imaginary"])) > 1e-5
    np.testing.assert_allclose(driven[0]["tensor_imaginary"], 0.0, atol=1e-12, rtol=0)

    frequency = driven[0]["lowest_excitation"] / 4
    equilibrium, real = gxtb_native.dynamic_polarizability(
        numbers, positions, [0.0, frequency], near_resonance_window=1e-6, **controls
    )
    static = gxtb_native.polarizability(numbers, positions, **controls)
    np.testing.assert_array_equal(static["tensor"], equilibrium["tensor"])
    assert equilibrium["regime"] == "Isothermal" and real["regime"] == "Collisionless"
    assert "tensor_imaginary" not in real and real["converged"]
    assert np.max(np.abs(equilibrium["tensor"] - driven[0]["tensor"])) > 1e-4
    np.testing.assert_allclose(
        ase.get_dynamic_polarizability(atoms, omegas=[frequency], near_resonance_window=1e-6)[0][
            "tensor"
        ],
        np.asarray(real["tensor"]) * RESPONSE[1],
        atol=1e-10 * RESPONSE[1],
        rtol=0,
    )
    with pytest.raises(ValueError, match="finite and positive"):
        gxtb_native.dynamic_polarizability(numbers, positions, [0.031], damping=0, **controls)

    geometry = tmp_path / "ensemble.xyz"
    geometry.write_text(
        "3\nGeometry in bohr\n"
        + "".join(f"{sym} {x:.17g} {y:.17g} {z:.17g}\n"
                  for sym, (x, y, z) in zip(atoms.symbols, positions, strict=True)),
        encoding="ascii",
    )
    base_args = [
        str(geometry), "--bohr", "--etemp", "20000", "--uhf", str(spin),
        "--efield", "0.002,-0.001,0.004", "--scf-energy-tol", "1e-12",
        "--scf-density-tol", "1e-10", "--scf-residual-tol", "1e-10",
    ]
    real_rows = r"^dynamic dipole polarizability .+\n((?: +[-.0-9 ]+\n){3})"
    capfd.readouterr()
    code = gxtb_rs.cli_main(base_args + ["--alpha-omega", "0.031", "--alpha-damping", str(width)])
    out = capfd.readouterr().out
    assert code == 0 and "response regime = Collisionless" in out
    real_part = re.search(real_rows, out, re.MULTILINE)
    imaginary_part = re.search(
        r"^ +imaginary dipole polarizability .+\n((?: +[-.0-9 ]+\n){3})", out, re.MULTILINE
    )
    assert real_part and imaginary_part, out
    for match, key in ((real_part, "tensor"), (imaginary_part, "tensor_imaginary")):
        np.testing.assert_allclose(
            np.fromstring(match[1], sep=" ").reshape(3, 3), driven[1][key], atol=5.1e-7, rtol=0
        )
    code = gxtb_rs.cli_main(base_args + ["--alpha-omega", "0"])
    out = capfd.readouterr().out
    assert code == 0 and "response regime = Isothermal" in out
    assert "imaginary dipole polarizability" not in out
    static_rows = re.search(real_rows, out, re.MULTILINE)
    assert static_rows, out
    np.testing.assert_allclose(
        np.fromstring(static_rows[1], sep=" ").reshape(3, 3),
        equilibrium["tensor"],
        atol=5.1e-7,
        rtol=0,
    )


@pytest.mark.parametrize(("center", "spin"), [(8, 0), (7, 1)])
@pytest.mark.parametrize(
    ("property_call", "flag", "process", "frequency", "width", "inputs"),
    [
        ("hyperpolarizability", "beta", "or", 0.031, 0.0082, (0.031, -0.031)),
        ("second_hyperpolarizability", "gamma", "kerr", 0.031, 0.0082, (0.031, 0.031, -0.031)),
        ("hyperpolarizability", "beta", "shg", 0.006, None, (0.006, 0.006)),
        ("second_hyperpolarizability", "gamma", "thg", 0.006, None, (0.006, 0.006, 0.006)),
        ("hyperpolarizability", "beta", "or", 0.006, None, (0.006, -0.006)),
        ("second_hyperpolarizability", "gamma", "kerr", 0.006, None, (0.006, 0.006, -0.006)),
    ],
)
def test_ensemble_nonlinear_public_surfaces(
    center, spin, property_call, flag, process, frequency, width, inputs, tmp_path: Path, capfd,
):
    numbers = np.array([center, 1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [1.46, 1.08, 0.0], [-1.43, 1.12, 0.03]])
    controls: dict[str, Any] = {
        "uhf": spin, "etemp": 20_000.0, "efield": (0.002, -0.001, 0.004),
        "scf_energy_tol": 1e-12, "scf_density_tol": 1e-10, "scf_residual_tol": 1e-10,
    }
    request = {"process": process, "omega": frequency, "damping": width}
    atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    ase = GxTB(**controls)
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always", UserWarning)
        native = getattr(gxtb_native, property_call)(numbers, positions, **request, **controls)
        pyext = getattr(gxtb_rs, property_call)(numbers, positions, **request, **controls)
        wrapped = getattr(ase, f"get_{property_call}")(atoms, **request)
    keys: tuple[str, ...]
    if width is None:
        prefixes = {"Lossless collisionless nonlinear response on the converged fractional occupations"}
        route = "UndampedEnsembleDensityResponse"
        keys = ("tensor",)
    else:
        prefixes = {
            "Causal density response with adiabatic width",
            "Collisionless nonlinear response on the converged fractional occupations",
        }
        route = "DampedDensityResponse"
        keys = ("tensor", "tensor_imaginary")
    assert messages
    for message in messages:
        assert message.category is UserWarning
        assert any(str(message.message).startswith(prefix) for prefix in prefixes), message
    for result, energy in ((native, 1.0), (pyext, 1.0), (wrapped, ENERGY)):
        assert result["converged"] and result["max_residual"] < 1e-7
        assert result["provenance"] == "Analytic" and result["route"] == route
        if width is None:
            assert result.get("damping") is None
        else:
            assert result["damping"] == pytest.approx(width * energy, rel=1e-15)
        assert result["lowest_excitation"] > 0.0
        assert ("tensor_imaginary" in result) == (width is not None)
        np.testing.assert_allclose(result["input_frequencies"], np.asarray(inputs) * energy, rtol=1e-15)
        assert result["omega_sigma"] == pytest.approx(sum(inputs) * energy)
        for prefix in prefixes:
            assert any(message.startswith(prefix) for message in result["warnings"])
    shape = (3,) * (len(inputs) + 1)
    for key in keys:
        assert native[key].shape == shape
        np.testing.assert_allclose(native[key], pyext[key], atol=1e-9, rtol=0)
        scale = RESPONSE[len(inputs)]
        np.testing.assert_allclose(native[key] * scale, wrapped[key], atol=1e-9 * scale, rtol=0)
    assert np.max(np.abs(native["tensor"])) > 1e-5
    if width is not None:
        assert np.max(np.abs(native["tensor_imaginary"])) > 1e-5

    geometry = tmp_path / "ensemble.xyz"
    geometry.write_text(
        "3\nGeometry in bohr\n"
        + "".join(f"{sym} {x:.17g} {y:.17g} {z:.17g}\n"
                  for sym, (x, y, z) in zip(atoms.symbols, positions, strict=True)),
        encoding="ascii",
    )
    cli = [
        str(geometry), "--bohr", "--etemp", "20000", "--uhf", str(spin),
        "--efield", "0.002,-0.001,0.004", "--scf-energy-tol", "1e-12",
        "--scf-density-tol", "1e-10", "--scf-residual-tol", "1e-10",
        f"--{flag}", f"--{flag}-process", process, f"--{flag}-omega", str(frequency),
    ]
    capfd.readouterr()
    code = gxtb_rs.cli_main(cli if width is None else [*cli, f"--{flag}-damping", str(width)])
    out = capfd.readouterr().out
    assert code == 0 and "/ a.u." in out and "lowest ensemble excitation" in out and route in out, out
    parts = out.split(f"  tensor {flag}", 1)[1].split(f"  imaginary {flag} tensor", 1)
    for part, key in zip(parts, keys, strict=True):
        rows = re.findall(r"^ +(-?\d+\.\d+ +-?\d+\.\d+ +-?\d+\.\d+)$", part, re.MULTILINE)
        np.testing.assert_allclose(
            np.fromstring(" ".join(rows), sep=" ").reshape(shape),
            native[key],
            atol=5.1e-7,
            rtol=0,
        )
@pytest.mark.parametrize(("center", "spin"), [(8, 0), (7, 1)])
def test_isothermal_analytic_beta_gamma_match_reconverged_alpha(center, spin, tmp_path: Path, capfd):
    numbers = np.array([center, 1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [1.46, 1.08, 0.0], [-1.43, 1.12, 0.03]])
    bias = np.array([0.002, -0.001, 0.004])
    controls: dict[str, Any] = {
        "uhf": spin, "etemp": 20_000.0, "scf_max_cycles": 400,
        "scf_energy_tol": 1e-13, "scf_density_tol": 1e-11, "scf_residual_tol": 1e-11,
    }
    fixed = {**controls, "efield": bias.tolist()}
    atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    wrapped = GxTB(**fixed)
    beta = gxtb_native.hyperpolarizability(numbers, positions, **fixed)
    gamma = gxtb_native.second_hyperpolarizability(numbers, positions, **fixed)
    for name, rank, points, response in [
        ("hyperpolarizability", 3, 9, beta),
        ("second_hyperpolarizability", 4, 19, gamma),
    ]:
        native_explicit = getattr(gxtb_native, name)(numbers, positions, process="static", **fixed)
        pyo3 = getattr(gxtb_rs, name)(numbers, positions, **fixed)
        ase = getattr(wrapped, f"get_{name}")(atoms)
        for result, scale in ((response, 1.0), (native_explicit, 1.0), (pyo3, 1.0), (ase, RESPONSE[rank - 1])):
            assert result["converged"] and result["max_residual"] < 1e-8
            assert result["solve_count"] == points and result["provenance"] == "Analytic"
            assert result["route"] == "AnalyticThermalEquilibrium"
            assert "tensor_imaginary" not in result
            assert np.shape(result["tensor"]) == (3,) * rank
            np.testing.assert_allclose(
                np.asarray(response["tensor"]) * scale, result["tensor"], rtol=0, atol=1e-8 * scale
            )

    directions = np.eye(3)

    def stencil(step: float):
        field_samples = {}

        def alpha(offset):
            key = tuple(offset)
            if key not in field_samples:
                solved = gxtb_native.polarizability(
                    numbers, positions, efield=bias + step * offset, **controls,
                )
                assert solved["converged"] and solved["max_residual"] < 1e-8
                field_samples[key] = solved["tensor"]
            return field_samples[key]

        center_alpha = alpha(np.zeros(3))
        beta_reference = np.empty((3, 3, 3))
        gamma_reference = np.empty((3, 3, 3, 3))
        for a, v in enumerate(directions):
            plus, minus = alpha(v), alpha(-v)
            beta_reference[:, :, a] = (plus - minus) / (2.0 * step)
            gamma_reference[:, :, a, a] = (plus + minus - 2.0 * center_alpha) / step**2
            for b, w in enumerate(directions[:a]):
                value = (alpha(v + w) - alpha(v - w) - alpha(-v + w) + alpha(-v - w)) / (4.0 * step**2)
                gamma_reference[:, :, a, b] = value
                gamma_reference[:, :, b, a] = value
        return beta_reference, gamma_reference

    beta_refs, gamma_refs = zip(*(stencil(h) for h in (0.002, 0.001, 0.0005, 0.00025)), strict=True)
    for response, samples, tolerance in [(beta, beta_refs, 3e-7), (gamma, gamma_refs, 1e-4)]:
        actual = response["tensor"]
        reference = (4.0 * samples[-1] - samples[-2]) / 3.0
        diffs = [np.max(np.abs(actual - sample)) for sample in samples]
        assert np.max(np.abs(actual)) > 1.0 and diffs[-1] < diffs[0]
        np.testing.assert_allclose(actual, reference, rtol=0, atol=tolerance)
        np.testing.assert_allclose(actual, actual.swapaxes(0, -1), rtol=0, atol=1e-7)

    # Equilibrating the populations is a different physical limit.
    with pytest.warns(UserWarning, match="Lossless collisionless nonlinear response"):
        thg = gxtb_native.second_hyperpolarizability(
            numbers, positions, process="thg", omega=0.006, **fixed,
        )
    assert np.max(np.abs(gamma["tensor"] - thg["tensor"])) > 10.0

    xyz = tmp_path / "isothermal-input.xyz"
    xyz.write_text(
        "3\nBohr\n" + "".join(
            f"{symbol} {x:.17g} {y:.17g} {z:.17g}\n"
            for symbol, (x, y, z) in zip(atoms.symbols, positions, strict=True)
        ),
        encoding="ascii",
    )
    for flag, result in [("beta", beta), ("gamma", gamma)]:
        code = gxtb_rs.cli_main([
            str(xyz), "--bohr", "--etemp", "20000", "--uhf", str(spin), "--efield", "0.002,-0.001,0.004",
            "--scf-max-cycles", "400", "--scf-energy-tol", "1e-13", "--scf-density-tol", "1e-11",
            "--scf-residual-tol", "1e-11", f"--{flag}", f"--{flag}-process", "static",
        ])
        output = capfd.readouterr().out
        assert code == 0 and "AnalyticThermalEquilibrium" in output and "/ a.u." in output, output
        parts = output.split(f"  tensor {flag}", 1)[1].split(f"  max |{flag}|", 1)[0]
        rows = re.findall(r"^ +(-?\d+\.\d+ +-?\d+\.\d+ +-?\d+\.\d+)$", parts, re.MULTILINE)
        np.testing.assert_allclose(
            np.fromstring(" ".join(rows), sep=" ").reshape(np.shape(result["tensor"])),
            result["tensor"], atol=5.1e-7, rtol=0,
        )
