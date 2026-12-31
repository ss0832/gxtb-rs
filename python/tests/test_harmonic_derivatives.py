# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Componentwise Cartesian Hessians against independently displaced gradients."""

import csv
import os
import re
import subprocess

import numpy as np
import pytest
from gxtb_rs import gxtb_native


@pytest.mark.skipif(
    os.getenv("GXTB_API_SLOW") != "1",
    reason="stress differences along rank-one strains",
)
def test_initial_stress_acoustic_tensor_from_piola_tractions(tmp_path):
    import itertools

    numbers, reference_positions, geometry = _geometry("bulk")
    reference_cell = 3.392 * geometry["cell"]
    strain = [0.0007, -0.0004, 0.0003, 0.0004, -0.0002, 0.0005]
    xx, yy, zz, yz, xz, xy = strain
    initial_deformation = np.eye(3) + np.array(
        [[xx, xy / 2, xz / 2], [xy / 2, yy, yz / 2], [xz / 2, yz / 2, zz]]
    )
    positions = reference_positions @ initial_deformation.T
    cell = reference_cell @ initial_deformation.T
    directions = np.array(
        [[1.2, -0.73, 0.57], [-0.11, 0.91, 1.73], [0.38, 0.61, -0.77]]
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    steps = np.array([0.0064, 0.0032, 0.0016, 0.0008, 0.0004, 0.0002, 0.0001])
    # No rank-one perturbation of this size can add or remove an image at
    # the periodic ATM, coordination-number or pair-dispersion cutoffs.
    # Enumerate a box covering the largest cutoff using the minimum singular
    # value of the unstrained lattice and the maximum motif separation.
    span = np.linalg.norm(positions[0] - positions[1])
    repeat = int(
        np.ceil(
            (60 / (1 - steps[0]) + span) / np.linalg.svd(cell, compute_uv=False).min()
        )
    )
    shifts = (
        np.array(list(itertools.product(range(-repeat, repeat + 1), repeat=3))) @ cell
    )
    separations = np.concatenate(
        [np.linalg.norm(shifts + a - b, axis=1) for a in positions for b in positions]
    )
    separations = separations[separations > 0]
    margin = min(
        np.min(abs(separations - cutoff) / separations) for cutoff in (25.0, 40.0, 60.0)
    )
    assert margin > steps[0]
    report = gxtb_native.christoffel_velocities(
        numbers,
        reference_positions,
        reference_cell,
        directions=directions.tolist(),
        polar_samples=8,
        strain=strain,
    )
    assert report["converged"] and report["provenance"] == "Analytic"
    assert report["source"]["applied_strain"] == strain
    current = gxtb_native.periodic_single_point(numbers, positions, cell, stress=True)
    np.testing.assert_allclose(report["source"]["base_stress"], current["stress"], atol=1e-12)
    assert np.max(np.abs(report["source"]["base_stress"])) > 1e-7
    density = 2 * 1.008 * 1_822.888_486_209 / np.linalg.det(cell)
    if binary := os.getenv("GXTB_RS_BIN"):
        path = tmp_path / "strained-acoustic.xyz"
        lattice = " ".join(str(v) for v in reference_cell.flat)
        coordinates = ["H " + " ".join(str(v) for v in row) for row in reference_positions]
        path.write_text(
            f'2\nLattice="{lattice}" pbc="T T T"\n' + "\n".join(coordinates) + "\n",
            encoding="utf-8",
        )
        command = [
            binary, "--bohr", "--christoffel", "--christoffel-grid", "8",
            "--christoffel-strain", ",".join(str(x) for x in strain),
        ]
        for direction in directions:
            command.extend(["--christoffel-direction", ",".join(str(x) for x in direction)])
        cli = subprocess.run([*command, str(path)], capture_output=True, text=True, check=True)
        assert any("Birch initial-stress" in line for line in report["messages"])
        for i, direction in enumerate(directions):
            label = f"[{','.join(str(x) for x in direction)}]"
            branch_lines = [
                line for line in report["messages"]
                if line.lstrip().startswith(f"{label}:") and " | " in line
            ]
            assert len(branch_lines) == 1, (i, label)
            assert branch_lines[0] in cli.stdout
    for index, normal in enumerate(directions):
        row = next(
            r
            for r in report["directions"]
            if np.allclose(r["direction"], normal, atol=1e-12)
        )
        acoustic = sum(
            branch["stiffness"]
            * np.outer(branch["polarization"], branch["polarization"])
            for branch in row["branches"]
        )
        for branch in row["branches"]:
            if branch["stiffness"] > 0:
                speed = 2_187_691.263_8 * np.sqrt(branch["stiffness"] / density)
                assert branch["velocity_m_per_s"] == pytest.approx(speed, rel=1e-12)
            else:
                assert branch["velocity_m_per_s"] is None
        differences = np.empty((len(steps), 3, 3))
        for k, step in enumerate(steps):
            for j in range(3):
                tractions = []
                for sign in [1, -1]:
                    deformation = np.eye(3) + sign * step * np.outer(
                        np.eye(3)[j], normal
                    )
                    result = gxtb_native.periodic_single_point(
                        numbers,
                        positions @ deformation.T,
                        cell @ deformation.T,
                        stress=True,
                    )
                    # P = det(F) sigma F^{-T}, per undeformed volume.
                    piola = (
                        np.linalg.det(deformation)
                        * np.asarray(result["stress"])
                        @ np.linalg.inv(deformation).T
                    )
                    tractions.append(piola @ normal)
                differences[k, :, j] = (tractions[0] - tractions[1]) / (2 * step)
        _check_differences(
            f"acoustic-traction-{index}",
            acoustic,
            differences,
            steps,
            tmp_path,
            atol=5e-11,
            rtol=1e-7,
        )


def _geometry(case):
    if case == "molecule":
        # A distorted, noncoplanar ammonia molecule with no point symmetry.
        numbers = np.array([7, 1, 1, 1])
        positions = np.array(
            [
                [0.2, -0.3, 0.55],
                [1.9, 0.25, -0.24],
                [-0.92, 1.40, -0.18],
                [-0.64, -1.77, -0.51],
            ]
        )
        geometry = {}
    else:
        numbers = np.array([1, 1])
        positions = np.array([[0.12, -0.24, 0.18], [0.53, 0.09, 1.82]])
        mask = {
            "bulk": [True, True, True],
            "slab": [True, True, False],
            "chain": [True, False, False],
        }[case]
        vectors = np.array(
            [[6.23, 0.35, 0.13], [-0.24, 6.54, 0.43], [0.17, -0.36, 6.81]]
        )
        for axis, periodic in enumerate(mask):
            if not periodic:
                # The tilted chain needs more than 32.5 bohr of
                # transverse vacuum to satisfy the long-range image bound.
                vectors[axis] *= 6 if case == "chain" else 4
        geometry = {"cell": vectors, "pbc": mask}
    return numbers, positions, geometry


@pytest.mark.skipif(
    os.getenv("GXTB_API_SLOW") != "1", reason="four gradient differences per component"
)
@pytest.mark.parametrize("case", ["molecule", "bulk", "slab", "chain"])
def test_cartesian_hessian_gradient_convergence(case, tmp_path):
    numbers, positions, geometry = _geometry(case)
    scf = {
        "scf_max_cycles": 400,
        "scf_energy_tol": 1e-12,
        "scf_density_tol": 1e-10,
        "scf_residual_tol": 1e-10,
    }
    report = gxtb_native.hessian_report(numbers, positions, **geometry, **scf)
    assert report["converged"], report["warnings"]
    analytic = np.asarray(report["hessian"])
    n = positions.size
    assert analytic.shape == (n, n)
    asr = np.max(np.abs(analytic.reshape(n, -1, 3).sum(axis=1)))
    # The largest step reaches beyond the quadratic regime for some mixed
    # periodic derivatives. Retain both sides of that transition.
    steps = np.array([0.16, 0.08, 0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125, 0.000625])
    differences = np.empty((len(steps), n, n))
    for index, step in enumerate(steps):
        for j in range(n):
            delta = np.zeros_like(positions)
            delta.flat[j] = step
            gradients = []
            for displaced in [positions + delta, positions - delta]:
                if geometry:
                    result = gxtb_native.periodic_single_point(
                        numbers, displaced, forces=True, **geometry, **scf
                    )
                    gradient = -np.asarray(result["forces"])
                else:
                    result = gxtb_native.single_point(
                        numbers, displaced, gradient=True, **scf
                    )
                    gradient = np.asarray(result["gradient"])
                gradients.append(gradient.ravel())
            differences[index, :, j] = (gradients[0] - gradients[1]) / (2 * step)
    print(f"{case} raw antisymmetry {report['antisymmetry']}, ASR {asr:.3e}")
    _check_differences(f"{case}-hessian", analytic, differences, steps, tmp_path)


def _check_differences(
    label, analytic, differences, steps, tmp_path, atol=2e-6, rtol=1e-5
):
    richardson = (4 * differences[-1] - differences[-2]) / 3
    maximum = np.unravel_index(np.argmax(np.abs(richardson - analytic)), analytic.shape)
    failures = []
    checked = 0
    with (tmp_path / f"{label}.csv").open("w", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(
            [
                "i",
                "j",
                "analytic",
                *[f"h={h}" for h in steps],
                "Richardson",
                "absolute_error",
                "order",
                "R_squared",
                "prefactor",
                "step_max",
                "step_min",
                "passed",
            ]
        )
        for i, j in np.ndindex(analytic.shape):
            accepted = False
            records = []
            for start in range(len(steps) - 3):
                window = slice(start, start + 4)
                values = differences[window, i, j]
                errors = np.abs(values - analytic[i, j])
                extrapolated = (4 * values[-1] - values[-2]) / 3
                absolute = abs(extrapolated - analytic[i, j])
                order, intercept = np.polyfit(np.log(steps[window]), np.log(errors), 1)
                r_squared = (
                    np.corrcoef(np.log(steps[window]), np.log(errors))[0, 1] ** 2
                )
                passed = (
                    abs(order - 2) < 0.2
                    and r_squared > 0.999
                    and absolute < atol + rtol * abs(analytic[i, j])
                )
                rows.writerow(
                    [
                        i,
                        j,
                        analytic[i, j],
                        *differences[:, i, j],
                        extrapolated,
                        absolute,
                        order,
                        r_squared,
                        np.exp(intercept),
                        steps[start],
                        steps[start + 3],
                        passed,
                    ]
                )
                records.append((float(order), float(r_squared), float(absolute)))
                accepted = accepted or passed
            checked += 1
            if not accepted:
                failures.append((i, j, records))
    print(
        f"{label} checked {checked}/{analytic.size}, failed {len(failures)}, max Richardson error "
        f"{abs(richardson[maximum] - analytic[maximum]):.4e} at {maximum}, records {tmp_path}"
    )
    assert checked == analytic.size
    assert not failures, failures


@pytest.mark.skipif(
    os.getenv("GXTB_API_SLOW") != "1", reason="displaced dipoles and response tensors"
)
def test_ir_and_raman_cartesian_derivatives(tmp_path):
    numbers = np.array([1, 9])
    positions = np.array([[0.12, -0.27, 0.41], [0.83, 0.67, 1.67]])
    scf = {
        "scf_max_cycles": 400,
        "scf_energy_tol": 1e-12,
        "scf_density_tol": 1e-10,
        "scf_residual_tol": 1e-10,
    }
    with pytest.warns(UserWarning, match=r"APT U\^\(R\) columns"):
        spectrum = gxtb_native.vibrational_spectra(
            numbers, positions, ir=True, raman=True, masses=[2.016, 18.998403163], **scf
        )
    assert spectrum["converged"], spectrum["warnings"]
    apt = np.asarray(spectrum["apt"]).reshape(6, 3)
    raman = np.asarray(spectrum["dalpha_dr"]).reshape(6, 9)
    steps = np.array([0.08, 0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125])
    dipole_derivatives = np.empty((len(steps), 6, 3))
    polarizability_derivatives = np.empty((len(steps), 6, 9))
    for index, step in enumerate(steps):
        for j in range(6):
            delta = np.zeros_like(positions)
            delta.flat[j] = step
            dipoles = []
            polarizabilities = []
            for displaced in [positions + delta, positions - delta]:
                dipoles.append(
                    np.asarray(
                        gxtb_native.single_point(numbers, displaced, **scf)["dipole"]
                    )
                )
                alpha = gxtb_native.polarizability(numbers, displaced, **scf)
                assert alpha["converged"], alpha["warnings"]
                polarizabilities.append(np.asarray(alpha["tensor"]).ravel())
            dipole_derivatives[index, j] = (dipoles[0] - dipoles[1]) / (2 * step)
            polarizability_derivatives[index, j] = (
                polarizabilities[0] - polarizabilities[1]
            ) / (2 * step)
    _check_differences("atomic-polar-tensor", apt, dipole_derivatives, steps, tmp_path)
    _check_differences(
        "raman-polarizability-derivative",
        raman,
        polarizability_derivatives,
        steps,
        tmp_path,
    )


@pytest.mark.skipif(
    not os.getenv("GXTB_RS_BIN") or os.getenv("GXTB_API_SLOW") != "1",
    reason="set GXTB_RS_BIN to the matching CLI binary and enable slow tests",
)
@pytest.mark.parametrize("case", ["molecule", "bulk", "slab", "chain", "bulk-radical"])
def test_harmonic_cli_and_native_share_the_cartesian_matrix_and_all_modes(
    case, tmp_path
):
    from ase import Atoms
    from ase.units import Bohr, Hartree
    from gxtb_rs.gxtb_ase import GxTB

    radical = case == "bulk-radical"
    numbers, positions, geometry = _geometry("bulk" if radical else case)
    state = {"charge": 1, "uhf": 1} if radical else {}
    cell = geometry.get("cell")
    atoms = Atoms(
        numbers=numbers,
        positions=positions * Bohr,
        cell=None if cell is None else cell * Bohr,
        pbc=geometry.get("pbc", False),
    )
    comment = ""
    if cell is not None:
        lattice = " ".join(f"{v:.16g}" for v in (cell * Bohr).flat)
        mask = " ".join("T" if b else "F" for b in geometry["pbc"])
        comment = f'Lattice="{lattice}" pbc="{mask}"'
    path = tmp_path / "geometry.xyz"
    rows = [f"{a.symbol} " + " ".join(f"{v:.16g}" for v in a.position) for a in atoms]
    path.write_text(
        "\n".join([str(len(atoms)), comment, *rows]) + "\n", encoding="utf-8"
    )
    saved = tmp_path / "hessian.txt"
    command = [
        os.environ["GXTB_RS_BIN"],
        "--hessian",
        "--hessian-save",
        str(saved),
        str(path),
    ]
    if radical:
        command[1:1] = ["--charge", "1", "--uhf", "1"]
    if os.environ.get("GXTB_PARAMS"):
        command[1:1] = ["--params", os.environ["GXTB_PARAMS"]]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    output = completed.stdout
    (tmp_path / "output.log").write_text(output + completed.stderr, encoding="utf-8")
    lines = re.search(
        r"harmonic frequencies / cm\^-1 [^\n]+\n((?:[ \t]*[-.0-9]+(?:[ \t]+[-.0-9]+)*[ \t]*\n)+)",
        output,
    )
    assert lines, output
    cli_frequencies = np.fromstring(lines.group(1), sep=" ")
    cli_matrix = np.loadtxt(saved)
    report = gxtb_native.hessian_report(numbers, positions, **geometry, **state)
    native_frequencies = gxtb_native.frequencies(
        numbers, positions, **geometry, **state
    )
    calculator = GxTB(**state)
    ase_matrix = calculator.get_hessian(atoms) * Bohr**2 / Hartree
    ase_frequencies = calculator.get_frequencies(atoms)
    assert len(cli_frequencies) == len(native_frequencies) == 3 * len(numbers)
    for matrix in (report["hessian"], ase_matrix):
        np.testing.assert_allclose(cli_matrix, matrix, atol=1e-8, rtol=1e-7)
    for modes in (native_frequencies, ase_frequencies):
        np.testing.assert_allclose(cli_frequencies, modes, atol=0.0051, rtol=1e-7)


def test_aligned_hf_field_librations_across_surfaces(tmp_path):
    from ase import Atoms
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    coordinates = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7376615223]])
    numbers = np.array([1, 9])
    field = (0.0, 0.0, -0.01)
    atoms = Atoms("HF", positions=coordinates * Bohr)
    native = gxtb_native.frequencies_report(numbers, coordinates, efield=field)
    ase_calc = GxTB(efield=field)
    ase_report = ase_calc.get_frequencies_report(atoms)
    spectra = ase_calc.get_vibrational_spectra(atoms, ir=False, raman=False)
    direct_spectra = gxtb_native.vibrational_spectra(
        numbers, coordinates, efield=field, ir=False, raman=False
    )
    assert native["converged"] and ase_report["converged"] and spectra["converged"]
    assert native["provenance"] == ase_report["provenance"] == "Analytic"
    frequencies = native["frequencies_cm"]
    np.testing.assert_allclose(frequencies[:5], [0.0] * 3 + [273.0157224] * 2, atol=2e-4)
    assert spectra["rigid_body"] == [True] * 3 + [False] * 3
    assert spectra["rigid_body_rank"] == direct_spectra["rigid_body_rank"] == 3
    assert direct_spectra["rigid_body"] == spectra["rigid_body"]
    # The two Hessian residuals are in eV/angstrom^2 on the ASE surface (0.5.1
    # unit boundary); the two norms are dimensionless.
    from gxtb_rs import _ase_units as _au

    hessian_to_ase = _au._factor(*_au._HESSIAN[:2])
    for key, scale in (
        ("projected_norm", 1.0),
        ("coupling_norm", 1.0),
        ("hessian_asr_residual", hessian_to_ase),
        ("hessian_antisymmetry", hessian_to_ase),
    ):
        assert spectra[key] == pytest.approx(direct_spectra[key] * scale, abs=1e-12 * scale)
    for report in (ase_report, spectra, direct_spectra):
        np.testing.assert_allclose(frequencies, report["frequencies_cm"], rtol=0, atol=1e-7)
    zero_field = GxTB().get_frequencies(atoms)
    assert np.count_nonzero(zero_field == 0.0) == 5
    if binary := os.getenv("GXTB_RS_BIN"):
        path = tmp_path / "hf.xyz"
        path.write_text("2\nHF\nH 0 0 0\nF 0 0 1.7376615223\n", encoding="ascii")
        completed = subprocess.run(
            [binary, "--bohr", "--hessian", "--efield", "0,0,-0.01", str(path)],
            capture_output=True,
            text=True,
            check=True,
        )
        match = re.search(
            r"harmonic frequencies / cm\^-1 \(analytic Hessian\):\n([ \t]+[.0-9 \t]+)",
            completed.stdout,
        )
        assert match, completed.stdout
        np.testing.assert_allclose(
            np.fromstring(match.group(1), sep=" "), frequencies, rtol=0, atol=0.0051
        )


@pytest.mark.skipif(os.getenv("GXTB_API_SLOW") != "1", reason="finite-field VPT2 surface comparison")
def test_aligned_hf_anharmonic_librations_across_surfaces(tmp_path):
    from ase import Atoms
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    coordinates = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7376615223]])
    numbers = np.array([1, 9])
    field = (0.0, 0.0, -0.01)
    atoms = Atoms("HF", positions=coordinates * Bohr)
    ase_calc = GxTB(efield=field)
    with pytest.warns(UserWarning, match=r"^MEASURED \[quartic-engine\]") as native_timing:
        native = gxtb_native.anharmonic(numbers, coordinates, efield=field)
    with pytest.warns(UserWarning, match=r"^MEASURED \[quartic-engine\]") as ase_timing:
        report = ase_calc.get_anharmonic(atoms)
    native_measurement = [line for line in native["warnings"] if line.startswith("MEASURED")]
    ase_measurement = [line for line in report["warnings"] if line.startswith("MEASURED")]
    assert len(native_measurement) == len(ase_measurement) == 1
    assert [str(item.message) for item in native_timing] == native_measurement
    assert [str(item.message) for item in ase_timing] == ase_measurement * 2
    for surface in (native, report):
        assert surface["converged"] and surface["route"] == "analytic"
        assert not surface["coriolis_applied"]
        assert surface["watson_zero_point_cm"] is None
        np.testing.assert_allclose(surface["harmonic_cm"][:2], [273.0157224] * 2, atol=2e-4)
    for key in ("cubic", "quartic", "fundamental_cm", "zero_point_cm"):
        np.testing.assert_allclose(native[key], report[key], rtol=0, atol=1e-7)
    for a, b in zip(native["polyads"], report["polyads"], strict=True):
        assert a["occupations"] == b["occupations"]
        np.testing.assert_allclose(a["energies_cm"], b["energies_cm"], rtol=0, atol=1e-7)
    with pytest.raises(ValueError, match="aligned with the field"):
        tilted = coordinates.copy()
        tilted[1, 0] = 0.03
        gxtb_native.anharmonic(numbers, tilted, efield=field)
    if binary := os.getenv("GXTB_RS_BIN"):
        path = tmp_path / "hf.xyz"
        path.write_text("2\nHF\nH 0 0 0\nF 0 0 1.7376615223\n", encoding="ascii")
        completed = subprocess.run(
            [binary, "--bohr", "--anharm", "--efield", "0,0,-0.01", str(path)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "anharmonic: route = analytic" in completed.stdout
        assert "field-fixed Cartesian motion with librations" in completed.stdout
        table = completed.stdout.split("mode   harmonic/cm^-1", 1)[1].split("anharmonic ZPE", 1)[0]
        rows = re.findall(
            r"^[ \t]+\d+[ \t]+([-.0-9]+)[ \t]+([-.0-9]+)[ \t]+[-.0-9]+$",
            table,
            re.MULTILINE,
        )
        np.testing.assert_allclose([float(row[0]) for row in rows], native["harmonic_cm"], atol=0.0051)
        np.testing.assert_allclose([float(row[1]) for row in rows], native["fundamental_cm"], atol=0.0051)
