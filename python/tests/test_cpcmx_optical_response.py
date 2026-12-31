# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Public fixed-geometry electric response with both CPCM-X modes."""

import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from gxtb_rs import gxtb_native, gxtb_rs
from gxtb_rs.gxtb_ase import Bohr, GxTB, Hartree


def test_post_scf_energy_only_keeps_the_thermal_free_energy():
    numbers = np.array([8, 1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [1.46, 1.08, 0.0], [-1.43, 1.12, 0.03]])
    controls = {
        "cpcmx": "water", "cpcmx_mode": "post-scf", "etemp": 20_000.0,
        "scf_energy_tol": 1e-13, "scf_density_tol": 1e-11, "scf_residual_tol": 1e-11,
    }
    atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    calculator = GxTB(**controls)
    atoms.calc = calculator
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        native = gxtb_native.single_point(numbers, positions, gradient=False, **controls)
        raw = gxtb_rs.calculate(numbers, positions, gradient=False, **controls)
        ase_free_energy = atoms.get_potential_energy(force_consistent=True)
        conductor = gxtb_native.single_point(
            numbers, positions, gradient=False,
            **{**controls, "cpcmx": "eps:1e30", "cpcmx_mode": "electrostatic"},
        )
    for item in caught:
        assert item.category is UserWarning and str(item.message).startswith("cpcmx: PROVISIONAL PARAMETERS")
    assert native["gradient"] is None and raw["gradient"] is None
    assert "forces" not in calculator.results
    assert native["electronic_entropy"] < -1e-5
    assert native["free_energy"] == pytest.approx(
        native["energy"] + native["electronic_entropy"], abs=1e-11, rel=0,
    )
    assert native["free_energy"] == pytest.approx(raw["free_energy"], abs=1e-11, rel=0)
    assert native["free_energy"] == pytest.approx(ase_free_energy / Hartree, abs=1e-11, rel=0)
    assert abs(native["free_energy"] - conductor["free_energy"]) > 1e-4


@pytest.mark.parametrize(("central", "spin"), [(8, 0), (7, 1)])
def test_post_scf_thermal_gradient_uses_the_same_free_energy(central, spin):
    numbers = np.array([central, 1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [1.46, 1.08, 0.0], [-1.43, 1.12, 0.03]])
    controls: dict[str, Any] = {
        "uhf": spin, "cpcmx": "water", "cpcmx_mode": "post-scf", "etemp": 20_000.0,
        "efield": (0.002, -0.001, 0.004), "scf_energy_tol": 1e-14,
        "scf_density_tol": 1e-13, "scf_residual_tol": 1e-13,
    }
    native = gxtb_native.single_point(numbers, positions, gradient=True, **controls)
    raw = gxtb_rs.calculate(numbers, positions, gradient=True, **controls)
    value_only = gxtb_native.single_point(numbers, positions, gradient=False, **controls)
    atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    atoms.calc = GxTB(**controls)
    forces = atoms.get_forces()
    gradient = native["gradient"]
    assert gradient.shape == (3, 3) and np.max(np.abs(gradient)) > 1e-3
    np.testing.assert_allclose(gradient, raw["gradient"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(gradient, -forces * Bohr / Hartree, atol=1e-10, rtol=0)
    np.testing.assert_allclose(gradient.sum(axis=0), 0, atol=1e-8, rtol=0)
    assert native["free_energy"] == pytest.approx(value_only["free_energy"], abs=1e-10, rel=0)
    energy_derivatives = []
    direction = np.array([[0.1, 0.0, 0.2], [0.0, -0.3, 0.2], [0.2, 0.0, -0.2]])
    for step in (0.0008, 0.0004, 0.0002, 0.0001):
        plus, minus = [gxtb_native.single_point(
            numbers, positions + sign * step * direction, gradient=False, **controls
        )["free_energy"] for sign in (1, -1)]
        energy_derivatives.append((plus - minus) / (2.0 * step))
    reference = (4.0 * energy_derivatives[-1] - energy_derivatives[-2]) / 3.0
    assert np.sum(gradient * direction) == pytest.approx(reference, abs=2e-7, rel=0)


@pytest.mark.parametrize(("central", "spin"), [(8, 0), (7, 1)])
def test_post_scf_thermal_hessian_public_surfaces(central, spin, tmp_path, capfd):
    numbers = np.array([central, 1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [1.46, 1.08, 0.0], [-1.43, 1.12, 0.03]])
    controls: dict[str, Any] = {
        "uhf": spin, "etemp": 20_000.0, "efield": (0.002, -0.001, 0.004),
        "scf_energy_tol": 1e-14, "scf_density_tol": 1e-13, "scf_residual_tol": 1e-13,
        "cpcmx": "water", "cpcmx_mode": "post-scf",
    }
    atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    calculator = GxTB(**controls)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        native = gxtb_native.hessian_report(numbers, positions, **controls)
        raw = gxtb_rs.hessian_report(numbers, positions, **controls)
        ase = calculator.get_hessian_report(atoms)
    assert caught
    assert all(
        item.category is UserWarning and str(item.message).startswith("cpcmx: PROVISIONAL PARAMETERS")
        for item in caught
    )
    for report in (native, raw, ase):
        assert report["converged"] and report["max_residual"] < 1e-8
        assert report["provenance"] == "Analytic"
    hessian = native["hessian"]
    assert hessian.shape == (9, 9) and np.max(np.abs(hessian)) > 1e-2
    np.testing.assert_allclose(hessian, raw["hessian"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(hessian, ase["hessian"] * Bohr**2 / Hartree, atol=1e-10, rtol=0)
    np.testing.assert_allclose(hessian, hessian.T, atol=1e-12, rtol=0)
    np.testing.assert_allclose(hessian.reshape((9, 3, 3)).sum(axis=1), 0, atol=1e-8, rtol=0)
    geometry = tmp_path / "thermal-solute.xyz"
    coordinates = "".join(
        f"{element} {x:.17g} {y:.17g} {z:.17g}\n"
        for element, (x, y, z) in zip(atoms.symbols, positions, strict=True)
    )
    geometry.write_text(f"3\nThermal solute in bohr\n{coordinates}", encoding="ascii")
    saved = tmp_path / "hessian.txt"
    capfd.readouterr()
    flags = [
        str(geometry), "--bohr", "--cpcmx", "water", "--cpcmx-mode", "post-scf",
        "--etemp", "20000", "--uhf", str(spin), "--efield", "0.002,-0.001,0.004",
        "--scf-energy-tol", "1e-14", "--scf-density-tol", "1e-13", "--scf-residual-tol", "1e-13",
        "--hessian-analytic", "--hessian-save", str(saved),
    ]
    assert gxtb_rs.cli_main(flags) == 0
    output = capfd.readouterr().out
    assert "harmonic frequencies / cm^-1 (analytic Hessian)" in output
    header = saved.read_text(encoding="ascii").splitlines()[:2]
    assert "Eh/bohr^2, 9x9" in header[0] and header[1] == "# provenance: Analytic"
    np.testing.assert_allclose(hessian, np.loadtxt(saved), atol=1e-10, rtol=0)


@pytest.mark.parametrize(("central", "spin"), [(8, 0), (7, 1)])
def test_post_scf_thermal_equilibrium_optics_public_surfaces(central, spin):
    numbers = np.array([central, 1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [1.46, 1.08, 0.0], [-1.43, 1.12, 0.03]])
    controls: dict[str, Any] = {
        "uhf": spin, "cpcmx": "water", "cpcmx_mode": "post-scf", "etemp": 20_000.0,
        "efield": (0.002, -0.001, 0.004), "scf_energy_tol": 1e-14,
        "scf_density_tol": 1e-13, "scf_residual_tol": 1e-13,
    }
    atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    calculator = GxTB(**controls)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        alpha = gxtb_native.polarizability(numbers, positions, **controls)
        beta = gxtb_native.hyperpolarizability(numbers, positions, **controls)
        alpha0 = gxtb_rs.dynamic_polarizability(numbers, positions, [0.0], **controls)[0]
        beta0 = gxtb_rs.hyperpolarizability(numbers, positions, process="static", **controls)
        alpha_ase = calculator.get_polarizability(atoms)
        beta_ase = calculator.get_hyperpolarizability(atoms)
    assert caught
    permitted = ("cpcmx: PROVISIONAL PARAMETERS", "MODEL [CPCM-X post-SCF]")
    for issue in caught:
        assert issue.category is UserWarning and str(issue.message).startswith(permitted)
    for response in (alpha, beta, alpha0, beta0, beta_ase):
        assert response["converged"] and response["max_residual"] < 1e-8
    assert alpha0["regime"] == "Isothermal" and alpha0["provenance"] == "Analytic"
    assert beta["route"] == "AnalyticPostScfTaylor" and beta["provenance"] == "Analytic"
    assert beta["solve_count"] == 28
    assert np.shape(alpha["tensor"]) == (3, 3) and np.max(np.abs(alpha["tensor"])) > 1e-3
    assert np.shape(beta["tensor"]) == (3, 3, 3) and np.max(np.abs(beta["tensor"])) > 1e-3
    np.testing.assert_array_equal(alpha["tensor"], alpha0["tensor"])
    np.testing.assert_allclose(np.asarray(alpha["tensor"]) * Bohr**3, alpha_ase, atol=1e-10, rtol=0)
    np.testing.assert_allclose(beta["tensor"], beta0["tensor"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.asarray(beta["tensor"]) * Bohr**3 / Hartree**2, beta_ase["tensor"], atol=1e-10, rtol=0)


@pytest.mark.parametrize(("central", "spin"), [(8, 0), (7, 1)])
def test_post_scf_thermal_gamma_public_surfaces(central, spin, tmp_path, capfd):
    numbers = np.array([central, 1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [1.46, 1.08, 0.0], [-1.43, 1.12, 0.03]])
    controls: dict[str, Any] = {
        "uhf": spin, "etemp": 20_000.0, "efield": (0.002, -0.001, 0.004),
        "scf_energy_tol": 1e-14, "scf_density_tol": 1e-13, "scf_residual_tol": 1e-13,
    }
    solvent = {"cpcmx": "water", "cpcmx_mode": "post-scf"}
    atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    calculator = GxTB(**controls, **solvent)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        native = gxtb_native.second_hyperpolarizability(numbers, positions, **controls, **solvent)
        raw = gxtb_rs.second_hyperpolarizability(
            numbers, positions, process="static", **controls, **solvent,
        )
        ase = calculator.get_second_hyperpolarizability(atoms)
        conductor = gxtb_native.second_hyperpolarizability(
            numbers, positions, **controls, cpcmx="eps:1e30", cpcmx_mode="electrostatic",
        )
    permitted = ("cpcmx: PROVISIONAL PARAMETERS", "MODEL [CPCM-X post-SCF]")
    assert caught
    for item in caught:
        assert item.category is UserWarning and str(item.message).startswith(permitted), item
    for result in (native, raw, ase):
        assert result["converged"] and result["max_residual"] < 1e-8
        assert result["provenance"] == "Analytic" and result["route"] == "AnalyticPostScfTaylor"
        assert result["solve_count"] == 53
        assert np.shape(result["tensor"]) == (3, 3, 3, 3)
        factor = Bohr**4 / Hartree**3 if result is ase else 1.0
        np.testing.assert_allclose(result["tensor"], np.asarray(native["tensor"]) * factor, atol=1e-10, rtol=0)
    assert np.max(np.abs(native["tensor"] - conductor["tensor"])) > 1e-3
    geometry = tmp_path / "thermal-solute.xyz"
    coordinates = "".join(
        f"{element} {x:.17g} {y:.17g} {z:.17g}\n"
        for element, (x, y, z) in zip(atoms.symbols, positions, strict=True)
    )
    geometry.write_text(f"3\nThermal solute in bohr\n{coordinates}", encoding="ascii")
    capfd.readouterr()
    flags = [
        str(geometry), "--bohr", "--cpcmx", "water", "--cpcmx-mode", "post-scf",
        "--etemp", "20000", "--uhf", str(spin), "--efield", "0.002,-0.001,0.004",
        "--scf-energy-tol", "1e-14", "--scf-density-tol", "1e-13", "--scf-residual-tol", "1e-13",
        "--gamma", "--gamma-process", "static",
    ]
    assert gxtb_rs.cli_main(flags) == 0
    output = capfd.readouterr().out
    assert "provenance: Analytic" in output and "route = AnalyticPostScfTaylor" in output
    assert "second hyperpolarizability" in output and "/ a.u." in output
    rows = re.findall(
        r"^ +(-?\d+\.\d+ +-?\d+\.\d+ +-?\d+\.\d+)$",
        output.split("  tensor gamma", 1)[1],
        re.MULTILINE,
    )
    cli = np.fromstring(" ".join(rows[:27]), sep=" ").reshape((3, 3, 3, 3))
    np.testing.assert_allclose(cli, native["tensor"], atol=5.1e-7, rtol=0)


@pytest.mark.parametrize(("central", "spin"), [(8, 0), (7, 1)])
@pytest.mark.parametrize(
    ("property_call", "flag", "process", "shape"),
    [
        ("hyperpolarizability", "beta", "eope", (3, 3, 3)),
        ("second_hyperpolarizability", "gamma", "dc-kerr", (3, 3, 3, 3)),
    ],
)
def test_full_cpcmx_electro_optics_public_surfaces(
    central, spin, property_call, flag, process, shape, tmp_path: Path, capfd,
):
    numbers = np.array([central, 1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [1.46, 1.08, 0.0], [-1.43, 1.12, 0.03]])
    atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    scf: dict[str, Any] = {
        "uhf": spin, "efield": (0.012, -0.009, 0.007), "scf_energy_tol": 1e-12,
        "scf_density_tol": 1e-10, "scf_residual_tol": 1e-10,
    }
    solvent = {"cpcmx": "water", "cpcmx_mode": "scf"}
    dynamic = {"process": process, "omega": 0.035}
    ase = GxTB(**scf, **solvent)
    native_call = getattr(gxtb_native, property_call)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        native = native_call(numbers, positions, **scf, **solvent, **dynamic)
        extension = getattr(gxtb_rs, property_call)(numbers, positions, **scf, **solvent, **dynamic)
        wrapped = getattr(ase, f"get_{property_call}")(atoms, **dynamic)
        conductor = native_call(
            numbers,
            positions,
            **scf,
            cpcmx="eps:1e30",
            cpcmx_mode="electrostatic",
            **dynamic,
        )
    allowed = (
        "cpcmx: PROVISIONAL PARAMETERS",
        "MODEL [beta(w)]", "MODEL [gamma(w)]",
        "MODEL [beta(w), open shell]", "MODEL [gamma(w), open shell]",
    )
    for item in caught:
        assert item.category is UserWarning and str(item.message).startswith(allowed), item
    assert any(str(item.message).startswith(allowed[0]) for item in caught)
    for result in (native, extension, wrapped, conductor):
        assert result["converged"] and result["max_residual"] < 1e-8
        assert result["provenance"] == "Analytic"
        assert np.shape(result["tensor"]) == shape
    assert np.max(np.abs(native["tensor"] - conductor["tensor"])) > 1e-3
    rank = len(shape)
    np.testing.assert_allclose(extension["tensor"], native["tensor"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(wrapped["tensor"], np.asarray(native["tensor"]) * Bohr**rank / Hartree**(rank-1),
                               atol=1e-9, rtol=0)
    geometry = tmp_path / "solute.xyz"
    geometry.write_text(
        "3\nCPCM-X solute in bohr\n"
        + "".join(f"{sym} {x:.17g} {y:.17g} {z:.17g}\n"
                  for sym, (x, y, z) in zip(atoms.symbols, positions, strict=True)),
        encoding="ascii",
    )
    options = [
        str(geometry), "--bohr", "--uhf", str(spin), "--efield", "0.012,-0.009,0.007",
        "--scf-energy-tol", "1e-12", "--scf-density-tol", "1e-10", "--scf-residual-tol", "1e-10",
        "--cpcmx", "water", "--cpcmx-mode", "scf",
        f"--{flag}", f"--{flag}-process", process, f"--{flag}-omega", "0.035",
    ]
    capfd.readouterr()
    code = gxtb_rs.cli_main(options)
    out = capfd.readouterr().out
    assert code == 0 and "/ a.u." in out and "provenance: Analytic" in out, out
    part = out.split(f"  tensor {flag}", 1)[1]
    rows = re.findall(r"^ +(-?\d+\.\d+ +-?\d+\.\d+ +-?\d+\.\d+)$", part, re.MULTILINE)
    np.testing.assert_allclose(
        np.fromstring(" ".join(rows), sep=" ").reshape(shape),
        native["tensor"],
        atol=5.1e-7,
        rtol=0,
    )
    # The restoring part of the post-SCF tensor changes little between zero
    # frequency, where it is a field derivative of the energy, and 0.035 Eh.
    def restoring_part(omega):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            post, base = (
                native_call(numbers, positions, **scf, process=process, omega=omega, **model)
                for model in (
                    {"cpcmx": "water", "cpcmx_mode": "post-scf"},
                    {"cpcmx": "eps:1e30", "cpcmx_mode": "electrostatic"},
                )
            )
        assert post["converged"]
        return np.asarray(post["tensor"]) - base["tensor"]

    driven, static = restoring_part(0.035), restoring_part(0.0)
    assert np.max(np.abs(static)) > 1e-3
    assert np.max(np.abs(driven - static)) < 0.2 * np.max(np.abs(static))


@pytest.mark.parametrize(("central", "spin"), [(8, 0), (7, 1)])
@pytest.mark.parametrize(
    ("name", "shape", "cli_flags", "cli_header"),
    [
        ("polarizability", (3, 3), ["--polarizability"], "static dipole polarizability / a.u."),
        (
            "hyperpolarizability", (3, 3, 3),
            ["--beta", "--beta-process", "eope", "--beta-omega", "0"], "  tensor beta",
        ),
        (
            "second_hyperpolarizability", (3, 3, 3, 3),
            ["--gamma", "--gamma-process", "static"], "  tensor gamma",
        ),
    ],
)
def test_post_scf_static_optics_public_surfaces(
    name, shape, cli_flags, cli_header, central, spin, tmp_path, capfd,
):
    numbers = np.array([central, 1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [1.46, 1.08, 0.0], [-1.43, 1.12, 0.03]])
    atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    scf: dict[str, Any] = {
        "uhf": spin, "efield": (0.012, -0.009, 0.007), "scf_energy_tol": 1e-14,
        "scf_density_tol": 1e-12, "scf_residual_tol": 1e-12,
    }
    solvent = {"cpcmx": "water", "cpcmx_mode": "post-scf"}
    ase = GxTB(**scf, **solvent)
    native_call = getattr(gxtb_native, name)
    model = "MODEL [CPCM-X post-SCF]"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        native = native_call(numbers, positions, **scf, **solvent)
        extension = getattr(gxtb_rs, name)(numbers, positions, **scf, **solvent)
        wrapped = getattr(ase, f"get_{name}")(atoms)
        conductor = native_call(
            numbers, positions, **scf, cpcmx="eps:1e30", cpcmx_mode="electrostatic",
        )
        if name == "polarizability":
            dynamic = gxtb_native.dynamic_polarizability(numbers, positions, [0.0], **scf, **solvent)
            ase_dynamic = ase.get_dynamic_polarizability(atoms, omegas=[0.0])
            ase_property = ase.get_property("polarizability", atoms)
            np.testing.assert_allclose(ase_property, native["tensor"] * Bohr**3, atol=1e-10, rtol=0)
            for entry in (dynamic[0], ase_dynamic[0]):
                assert entry["converged"] and entry["regime"] == "Isothermal"
                assert entry["provenance"] == "Analytic"
                factor = Bohr**3 if entry is ase_dynamic[0] else 1.0
                np.testing.assert_array_equal(entry["tensor"], np.asarray(native["tensor"]) * factor)
    allowed = ("cpcmx: PROVISIONAL PARAMETERS", model, "MODEL [gamma(w)]")
    assert any(str(item.message).startswith(allowed[0]) for item in caught)
    if spin and name == "second_hyperpolarizability":
        open_shell_model = "MODEL [gamma(w), open shell] collinear unrestricted reference"
        assert any(str(item.message).startswith(open_shell_model) for item in caught)
        allowed += (open_shell_model,)
    for item in caught:
        assert item.category is UserWarning and str(item.message).startswith(allowed), item
    for result in (native, extension):
        assert result["converged"] and result["max_residual"] < 1e-8
        assert np.shape(result["tensor"]) == shape
        assert any(line.startswith(model) for line in result["warnings"])
        if name != "polarizability":
            assert result["route"] == "AnalyticPostScfTaylor" and result["provenance"] == "Analytic"
            assert result["solve_count"] == (19 + 3 * spin if name == "hyperpolarizability" else 43)
    assert ase.converged and any(line.startswith(model) for line in ase.warnings)
    assert np.max(np.abs(native["tensor"] - conductor["tensor"])) > 1e-3
    np.testing.assert_allclose(extension["tensor"], native["tensor"], atol=1e-9, rtol=0)
    ase_tensor = wrapped if name == "polarizability" else wrapped["tensor"]
    rank = len(shape)
    factor = Bohr**3 if name == "polarizability" else Bohr**rank / Hartree**(rank-1)
    np.testing.assert_allclose(ase_tensor, np.asarray(native["tensor"]) * factor, atol=1e-9, rtol=0)
    geometry = tmp_path / "solute.xyz"
    geometry.write_text(
        "3\nCPCM-X solute in bohr\n"
        + "".join(f"{sym} {x:.17g} {y:.17g} {z:.17g}\n"
                  for sym, (x, y, z) in zip(atoms.symbols, positions, strict=True)),
        encoding="ascii",
    )
    flags = [
        str(geometry), "--bohr", "--uhf", str(spin), "--efield", "0.012,-0.009,0.007", "--cpcmx", "water",
        "--cpcmx-mode", "post-scf", "--scf-energy-tol", "1e-14", "--scf-density-tol", "1e-12",
        "--scf-residual-tol", "1e-12",
        *cli_flags,
    ]
    capfd.readouterr()
    assert gxtb_rs.cli_main(flags) == 0
    out = capfd.readouterr().out
    assert "/ a.u." in out and model in out, out
    if name != "polarizability":
        assert "provenance: Analytic" in out and "route = AnalyticPostScfTaylor" in out, out
    rows = re.findall(
        r"^ +(-?\d+\.\d+ +-?\d+\.\d+ +-?\d+\.\d+)$",
        out.split(cli_header, 1)[1],
        re.MULTILINE,
    )
    count = int(np.prod(shape[:-1]))
    cli_tensor = np.fromstring(" ".join(rows[:count]), sep=" ").reshape(shape)
    np.testing.assert_allclose(cli_tensor, native["tensor"], atol=5.1e-7, rtol=0)
