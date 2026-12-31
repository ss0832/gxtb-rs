# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Molecular cross sections and their CLI, native and ASE representations."""

import math
from pathlib import Path

import numpy as np
import pytest
from _ase_native import in_atomic_units
from ase import Atoms
from gxtb_rs import gxtb_native, gxtb_rs
from gxtb_rs.gxtb_ase import Bohr, GxTB


def test_franck_condon_explicit_wavenumber_is_the_origin() -> None:
    ground = Atoms("H2", positions=[[0, 0, -0.37], [0, 0, 0.37]])
    excited = Atoms("H2", positions=[[0, 0, -0.42], [0, 0, 0.42]])
    origin = 12345.0
    settings = {"origin_cm": origin, "n_states": 1, "max_total_quanta": 2}
    arguments = (ground.numbers, ground.positions / Bohr, excited.positions / Bohr)
    reports = [
        gxtb_rs.franck_condon(*arguments, origin_cm=origin, n_states=1, max_total_quanta=2, etemp=0.0),
        gxtb_native.franck_condon(*arguments, **settings, etemp=0.0),
        GxTB(etemp=0.0).get_franck_condon(excited, ground, **settings),
    ]
    for report in reports:
        frequencies = report["excited_frequencies_cm"]
        assert len(frequencies) == 1
        assert abs(report["ground_frequencies_cm"][0] - frequencies[0]) > 10.0
        lines = {tuple(line["quanta"]): line["wavenumber_cm"] for line in report["lines"]}
        assert len(lines) > 1
        assert lines[(0,)] == origin
        for (quanta,), wavenumber in lines.items():
            assert wavenumber == pytest.approx(
                origin + quanta * frequencies[0], abs=1e-10, rel=0.0
            )


def test_franck_condon_keeps_the_ground_hessian_solver_verdict() -> None:
    atoms = Atoms("FH", positions=np.array([[0, 0, 0], [1.48, 0.46, 0.63]]) * Bohr)
    args = (atoms.numbers, atoms.positions / Bohr, atoms.positions / Bohr)
    settings = {"n_states": 2, "max_total_quanta": 1}
    result = gxtb_native.franck_condon(*args, **settings, etemp=0.0)
    assert result["converged"] is True
    assert result["ground_hessian"]["provenance"] == "Analytic"
    assert result["excited_hessian_converged"] is True
    assert result["ground_frequencies_cm"][0] > 0.0

    with pytest.warns(UserWarning, match=r"WARNING \[cpscf\]"):
        ground = gxtb_native.hessian_report(
            *args[:2], etemp=0.0, response_max_iterations=1
        )
    calc = GxTB(etemp=0.0, response_max_iterations=1)
    with pytest.warns(UserWarning, match=r"WARNING \[cpscf\]"):
        native = gxtb_native.franck_condon(
            *args, **settings, etemp=0.0, ground_response_max_iterations=1
        )
    with pytest.warns(UserWarning, match=r"WARNING \[cpscf\]"):
        ase = calc.get_franck_condon(atoms, atoms, **settings)
    assert calc.converged is False
    for capped in [native, ase]:
        assert capped["converged"] is False
        assert capped["ground_hessian"]["converged"] is False
        assert capped["excited_hessian_converged"] is True
        assert capped["ground_hessian"]["provenance"] == ground["provenance"]
        assert capped["ground_hessian"]["max_cg_residual"] == ground["max_residual"]
        assert capped["max_residual"] >= ground["max_residual"] > 1.0e-6
        assert set(ground["warnings"]).issubset(capped["warnings"])
        assert capped["ground_frequencies_cm"][0] > 0.0


def test_fixed_electric_field_reaches_excited_modes_and_franck_condon() -> None:
    ground = Atoms("H2", positions=np.array([[0, 0, 0], [1.43, 0, 0]]) * Bohr)
    args = (ground.numbers, ground.positions / Bohr)
    field = [0.004, 0.0, 0.0]
    settings = {"n_states": 1, "max_total_quanta": 6, "max_quanta_per_mode": 6}

    hessian = gxtb_native.excitations(
        *args, n_states=1, hessian_state=1, etemp=0.0, efield=field
    )["excited_hessian"]
    assert hessian is not None and hessian["converged"]
    assert len(hessian["projected_cm"]) == 3
    assert np.count_nonzero(np.asarray(hessian["projected_cm"]) < -100.0) == 2

    zero = GxTB(etemp=0.0).get_franck_condon(ground, ground, **settings)
    assert zero["converged"] and len(zero["excited_frequencies_cm"]) == 1
    assert zero["sum_rule_fraction"] > 0.99
    with pytest.raises(ValueError, match="not a vibrational minimum") as native:
        gxtb_native.franck_condon(*args, args[1], **settings, etemp=0.0, efield=field)
    with pytest.raises(ValueError, match="not a vibrational minimum") as ase:
        GxTB(etemp=0.0, efield=field).get_franck_condon(ground, ground, **settings)
    assert str(native.value) == str(ase.value)


def test_stationary_fixed_field_band_matches_directional_curvatures() -> None:
    numbers = np.array([1, 1])
    field = [0.01, 0.0, 0.0]
    ground_length, excited_length = 1.386816737242043, 3.340190969035029
    reduced_mass = 0.504  # amu

    def geometry(length: float, angle: float = 0.0) -> np.ndarray:
        axis = np.array([math.cos(angle), math.sin(angle), 0.0])
        return np.array([-axis, axis]) * (length / 2.0)

    def energy(length: float, angle: float, excited: bool) -> float:
        positions = geometry(length, angle)
        reference = gxtb_native.single_point(numbers, positions, etemp=0.0, efield=field)
        if not excited:
            return float(reference["energy"])
        excitation = gxtb_native.excitations(
            numbers, positions, n_states=1, etemp=0.0, efield=field
        )
        return float(reference["energy"] + excitation["energies"][0])

    def gradient(length: float, excited: bool) -> float:
        positions = geometry(length)
        if not excited:
            ground = gxtb_native.single_point(
                numbers, positions, gradient=True, etemp=0.0, efield=field
            )
            return float(ground["gradient"][1, 0])
        result = gxtb_native.excitations(
            numbers, positions, n_states=1, gradient_state=1, etemp=0.0, efield=field
        )
        return float(result["excited_gradient"]["total_gradient"][1, 0])

    def frequencies(length: float, excited: bool) -> list[float]:
        assert abs(gradient(length, excited)) < 1e-8
        center = energy(length, 0.0, excited)
        angular, radial = [], []
        for step in [0.016, 0.008, 0.004, 0.002]:
            angle = 2.0 * step
            directions = energy(length, angle, excited) + energy(length, -angle, excited)
            angular.append((directions - 2.0 * center) / (angle * length) ** 2)
            radial.append(
                (gradient(length + step, excited) - gradient(length - step, excited))
                / (2.0 * step)
            )
        # The shorter radial displacements use first differences of the
        # relaxed force, avoiding cancellation of nearly equal energies.
        libration, stretch = [
            5140.4871 * math.sqrt((4.0 * data[-1] - data[-2]) / (3.0 * reduced_mass))
            for data in (angular, radial)
        ]
        return [libration, libration, stretch]

    ground = Atoms("H2", positions=geometry(ground_length) * Bohr)
    excited = Atoms("H2", positions=geometry(excited_length) * Bohr)
    settings = {"n_states": 1, "max_quanta_per_mode": 32, "max_total_quanta": 64}
    result = GxTB(etemp=0.0, efield=field).get_franck_condon(excited, ground, **settings)
    reported = np.array([result["ground_frequencies_cm"], result["excited_frequencies_cm"]])
    expected = np.array([frequencies(ground_length, False), frequencies(excited_length, True)])
    discrepancy = np.max(np.abs(reported - expected))
    print(f"fixed-field vibrational maximum error: {discrepancy:.6e} cm^-1")
    np.testing.assert_allclose(reported, expected, rtol=0.0, atol=5e-4)

    ground_widths, excited_widths = reported * (1822.888486209 / 219474.6313632)
    widths = ground_widths + excited_widths
    stretching_width = ground_widths[2] * excited_widths[2] / widths[2]
    squared_displacement = reduced_mass * (excited_length - ground_length) ** 2
    expected_origin = np.prod(2.0 * np.sqrt(ground_widths * excited_widths) / widths)
    expected_origin *= math.exp(-stretching_width * squared_displacement)
    assert result["origin_franck_condon"] == pytest.approx(expected_origin, rel=2e-10)
    assert result["sum_rule_fraction"] > 0.999999
    assert result["converged"]


def test_ase_excited_state_optimization_uses_the_configured_electric_field() -> None:
    atoms = Atoms("H2", positions=np.array([[0, 0, 0], [1.43, 0, 0]]) * Bohr)
    args = (atoms.numbers, atoms.positions / Bohr)
    field = [0.02, 0.0, 0.0]
    # Use the first analytic objective evaluation on one geometry. The same
    # structure makes the electric field the only difference.
    settings = {"n_states": 1, "max_iterations": 1, "gradient_tolerance": 1.0}
    warning = "exactly as many roots are solved"
    with pytest.warns(UserWarning, match=warning):
        zero = GxTB(etemp=0.0).get_optimized_excited_state(atoms, **settings)
    with pytest.warns(UserWarning, match=warning):
        native = gxtb_native.optimize_excited_state(*args, etemp=0.0, efield=field, **settings)
    with pytest.warns(UserWarning, match=warning):
        ase = GxTB(etemp=0.0, efield=field).get_optimized_excited_state(atoms, **settings)
    assert native["converged"] and ase["converged"] and zero["converged"]
    zero = in_atomic_units(zero, native)
    ase = in_atomic_units(ase, native)
    assert ase["total_energy"] == pytest.approx(native["total_energy"], rel=1e-14)
    np.testing.assert_allclose(ase["gradient"], native["gradient"], rtol=1e-13, atol=0)
    assert abs(native["total_energy"] - zero["total_energy"]) > 1e-6
    assert np.max(np.abs(native["gradient"] - zero["gradient"])) > 1e-6


def test_ase_anharmonic_intensities_use_the_configured_field_geometry() -> None:
    atoms = Atoms("FH", positions=np.array([[0, 0, 0], [1.48, 0.46, 0.63]]) * Bohr)
    field = [0.004, 0.0, 0.0]
    expected = "require a linear molecule aligned with the field"
    with pytest.raises(ValueError, match=expected) as native:
        gxtb_native.anharmonic_intensities(
            atoms.numbers, atoms.positions / Bohr, etemp=0.0, efield=field
        )
    with pytest.raises(ValueError, match=expected) as ase:
        GxTB(etemp=0.0, efield=field).get_anharmonic_intensities(atoms)
    assert str(native.value) == str(ase.value)


def test_thermal_hydrogen_band_on_native_and_ase() -> None:
    ground = Atoms("H2", positions=[[0, 0, -0.37], [0, 0, 0.37]])
    excited = Atoms("H2", positions=[[0, 0, -0.40], [0, 0, 0.40]])
    calculator = GxTB(etemp=0.0)
    positions = ground.positions / Bohr
    excited_positions = excited.positions / Bohr
    grid = np.arange(74000.0, 91001.0, 50.0)
    condon = gxtb_native.vibronic_absorption(
        ground.numbers,
        positions,
        excited_positions,
        80000.0,
        temperature_kelvin=600.0,
        etemp=0.0,
    )
    ht = gxtb_native.vibronic_absorption(
        ground.numbers,
        positions,
        excited_positions,
        80000.0,
        temperature_kelvin=600.0,
        herzberg_teller=True,
        etemp=0.0,
        grid_cm=grid,
        broadening_cm=100.0,
    )
    ase = calculator.get_vibronic_absorption(
        excited,
        80000.0,
        ground,
        temperature_kelvin=600.0,
        herzberg_teller=True,
        grid_cm=grid,
        broadening_cm=100.0,
    )
    assert ht["converged"] is True and ase["converged"] is True
    assert ht["max_residual"] < 1e-9
    assert 0.99 < ht["retained_population"] <= 1.0 + 1e-15
    assert 0.98 < ht["captured_overlap_probability"] < 1.0
    assert ht["dipole_surface"] == "analytic-linear-herzberg-teller"
    assert condon["dipole_surface"] == "condon"
    assert condon["dipole_derivatives_au_per_q"] is None
    gradient = np.asarray(ht["dipole_derivatives_au_per_q"])
    assert gradient.shape == (1, 3)
    assert np.linalg.norm(gradient[0, :2]) < 1e-12
    assert abs(gradient[0, 2]) > 0.8
    assert len(ase["lines"]) == len(ht["lines"]) == 25
    sigma = np.zeros_like(grid)
    for a, b in zip(ht["lines"], ase["lines"], strict=True):
        assert a["initial_quanta"] == b["initial_quanta"]
        assert a["final_quanta"] == b["final_quanta"]
        for key in (
            "wavenumber_cm",
            "thermal_population",
            "overlap",
            "transition_dipole_au",
            "oscillator_strength",
            "integrated_cross_section_cm",
        ):
            np.testing.assert_allclose(a[key], b[key], rtol=1e-9, atol=1e-28)
        mu = np.asarray(a["transition_dipole_au"])
        oscillator = 2.0 * a["wavenumber_cm"] * (mu @ mu) / (3.0 * 219474.63137)
        area = 8.8528206e-13 * a["thermal_population"] * oscillator
        assert a["oscillator_strength"] == pytest.approx(
            oscillator, rel=1e-8, abs=1e-30
        )
        assert a["integrated_cross_section_cm"] == pytest.approx(
            area, rel=2e-7, abs=1e-40
        )
        z = (grid - a["wavenumber_cm"]) / 100.0
        sigma += area * np.exp(-0.5 * z**2) / (100 * math.sqrt(2 * math.pi))
    np.testing.assert_allclose(ht["cross_section_cm2"], sigma, rtol=2e-7, atol=1e-48)
    np.testing.assert_allclose(ase["cross_section_cm2"], sigma, rtol=2e-7, atol=1e-48)
    areas = [
        sum(line["integrated_cross_section_cm"] for line in r["lines"])
        for r in (condon, ht)
    ]
    assert abs(areas[1] / areas[0] - 1.0) > 1e-4


def test_cli_condon_lines_match_the_same_optimized_geometry(tmp_path: Path) -> None:
    ground = tmp_path / "co.xyz"
    ground.write_text("2\ncarbon monoxide\nC 0 0 0\nO 0 0 1.128\n", encoding="utf-8")
    output = tmp_path / "band.dat"
    status = gxtb_rs.cli_main(
        [
            str(ground),
            "--td",
            "2",
            "--opt-excited",
            "1",
            "--vibronic-absorption",
            str(output),
            "--vibronic-origin",
            "83857.65",
            "--vibronic-temperature",
            "600",
            "--etemp",
            "0",
            "--vibronic-grid",
            "80000",
            "88000",
            "200",
        ]
    )
    assert status == 0

    def coordinates(path: Path) -> np.ndarray:
        return (
            np.array(
                [
                    list(map(float, line.split()[1:4]))
                    for line in path.read_text().splitlines()[2:]
                ]
            )
            / Bohr
        )

    result = gxtb_native.vibronic_absorption(
        [6, 8],
        coordinates(ground),
        coordinates(tmp_path / "co.opt-excited.xyz"),
        83857.65,
        n_states=2,
        etemp=0.0,
        temperature_kelvin=600.0,
        grid_cm=np.arange(80000.0, 88001.0, 200.0),
    )
    rows = [
        r.split()
        for r in output.read_text().splitlines()
        if r and not r.startswith("#")
    ]
    lines = [r for r in rows if len(r) == 10]
    curve = np.asarray([[float(x) for x in row] for row in rows if len(row) == 2])
    assert len(lines) == len(result["lines"]) == 25
    for r, line in zip(lines, result["lines"], strict=True):
        assert [int(r[0])] == line["initial_quanta"] and [int(r[1])] == line[
            "final_quanta"
        ]
        assert float(r[2]) == pytest.approx(line["wavenumber_cm"], abs=1e-5)
        assert float(r[3]) == pytest.approx(line["thermal_population"], rel=1e-8)
        assert float(r[4]) ** 2 == pytest.approx(line["overlap"] ** 2, abs=1e-9)
        # Either member of CO's degenerate pi pair may rotate in the transverse plane.
        np.testing.assert_allclose(
            np.linalg.norm(np.array(r[5:8], dtype=float)),
            np.linalg.norm(line["transition_dipole_au"]),
            rtol=2e-6,
            atol=1e-9,
        )
        np.testing.assert_allclose(
            float(r[8]), line["oscillator_strength"], rtol=3e-6, atol=1e-14
        )
        np.testing.assert_allclose(
            float(r[9]), line["integrated_cross_section_cm"], rtol=3e-6, atol=1e-35
        )
    np.testing.assert_allclose(curve[:, 0], result["grid_cm"])
    np.testing.assert_allclose(
        curve[:, 1], result["cross_section_cm2"], rtol=3e-6, atol=1e-43
    )
