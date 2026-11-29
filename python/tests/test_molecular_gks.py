# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Molecular spinor g-xTB energy and derivative surface parity."""

from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
from ase import Atoms
from gxtb_rs import gxtb_native, gxtb_rs
from gxtb_rs.gxtb_ase import Bohr, GxTB, Hartree


class _OnSiteSoc(TypedDict):
    soc_zeta: dict[tuple[int, int], float]
    soc_provenance: str


def test_molecular_gks_surfaces(tmp_path: Path, capfd) -> None:
    coords = np.array([[0.0, 0.0, 0.0], [0.25, -0.1, 1.45]])
    atoms = Atoms("H2", positions=coords * Bohr)
    energy = gxtb_native.gks(atoms.numbers, coords)
    gradient = gxtb_native.gks(atoms.numbers, coords, order=1)
    native = gxtb_native.gks(atoms.numbers, coords, order=2)
    ase = GxTB().get_gks(atoms, order=2)
    for result, units in ((native, ("Eh", "Eh/bohr", "Eh/bohr^2")),
                          (ase, ("eV", "eV/angstrom", "eV/angstrom^2"))):
        assert result["converged"] and result["provenance"] == "analytic"
        assert result["energy_units"] == units[0]
        assert result["gradient_units"] == units[1]
        assert result["hessian_units"] == units[2]
        assert result["gradient"].shape == (2, 3)
        assert result["hessian"].shape == (6, 6)
        assert np.max(np.abs(result["hessian"])) > 1e-3
        assert result["spin_rotation_nullity"] == 0
        assert result["max_residual"] < 1e-7
    assert "gradient" not in energy and "hessian" not in gradient
    assert "spin_weights" not in energy
    singlet = gxtb_native.gks(atoms.numbers, coords, spin_weights=True)
    assert [row["two_s"] for row in singlet["spin_weights"]] == [0, 2]
    np.testing.assert_allclose(
        [row["weight"] for row in singlet["spin_weights"]], [1.0, 0.0], atol=1e-13
    )
    assert energy["energy"] == pytest.approx(native["energy"], abs=1e-10)
    np.testing.assert_allclose(gradient["gradient"], native["gradient"], atol=1e-10)
    np.testing.assert_allclose(ase["hessian"], native["hessian"] * Hartree / Bohr**2,
                               atol=1e-9)
    np.testing.assert_allclose(ase["gradient"], native["gradient"] * Hartree / Bohr,
                               atol=1e-9)
    assert ase["energy"] == pytest.approx(native["energy"] * Hartree, abs=1e-9)
    for flag, order in (("--gks", 0), ("--gks-gradient", 1), ("--gks-hessian", 2)):
        path = tmp_path / "spinor-hydrogen.xyz"
        path.write_text("2\nHydrogen\nH 0 0 0\nH 0.25 -0.1 1.45\n", encoding="utf-8")
        status = gxtb_rs.cli_main([str(path), "--bohr", flag])
        stdout, stderr = capfd.readouterr()
        assert status == 0, stdout + stderr
        cli_energy = stdout.split("GKS total energy (Eh): ", 1)[1].splitlines()[0]
        assert float(cli_energy) == pytest.approx(native["energy"], abs=1e-10)
        if order >= 1:
            cli_rows = stdout.split("# GKS analytic gradient (Eh/bohr)\n", 1)[1].splitlines()[:2]
            np.testing.assert_allclose(
                [[float(value) for value in row.split()] for row in cli_rows],
                native["gradient"],
                atol=1e-9,
            )
        if order >= 2:
            cli_rows = stdout.split("# GKS analytic Hessian (Eh/bohr^2)\n", 1)[1].splitlines()[:6]
            np.testing.assert_allclose(
                [[float(value) for value in row.split()] for row in cli_rows],
                native["hessian"],
                atol=1e-9,
            )


def test_molecular_gks_validates_request() -> None:
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.75]])
    with pytest.raises(ValueError, match="order"):
        GxTB().get_gks(atoms, order=3)
    with pytest.raises(ValueError, match="rotation per atom"):
        GxTB().get_gks(atoms, spin_rotations=[(0.0, 1.0, 0.0, 0.0)])


def test_real_noncollinear_spin_weights(tmp_path: Path, capfd) -> None:
    coords = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 2.0 * np.sqrt(3), 0.0]])
    atoms = Atoms("H3", positions=coords * Bohr)
    rotations = [(0.0, 1.0, 0.0, angle) for angle in (0.0, 120.0, 240.0)]
    native = gxtb_native.gks(
        atoms.numbers, coords, uhf=3, spin_rotations=rotations, spin_weights=True,
        scf_max_cycles=2200, scf_energy_tol=1e-13, scf_density_tol=1e-11, scf_residual_tol=1e-10,
    )
    ase = GxTB(
        uhf=3, scf_max_cycles=2200, scf_energy_tol=1e-13, scf_density_tol=1e-11, scf_residual_tol=1e-10,
    ).get_gks(atoms, spin_rotations=rotations, spin_weights=True)
    for result in (native, ase):
        assert result["converged"]
        assert [row["two_s"] for row in result["spin_weights"]] == [1, 3]
        assert [row["multiplicity"] for row in result["spin_weights"]] == [2, 4]
        assert min(row["weight"] for row in result["spin_weights"]) > 0.1
        assert sum(row["weight"] for row in result["spin_weights"]) == pytest.approx(1.0)
        for key in ("normalization_residual", "imaginary_residual", "spin_squared_residual"):
            assert result["spin_analysis"][key] < 1e-12
        assert np.linalg.norm(np.cross(*result["shell_magnetization"][:2])) > 1e-3
    expected = [row["weight"] for row in native["spin_weights"]]
    np.testing.assert_allclose([row["weight"] for row in ase["spin_weights"]], expected, atol=1e-11)
    path = tmp_path / "frustrated-hydrogen.xyz"
    path.write_text(
        "3\nHydrogen triangle\n" + "".join(f"H {x:.16e} {y:.16e} {z:.16e}\n" for x, y, z in coords),
        encoding="utf-8",
    )
    status = gxtb_rs.cli_main([
        str(path), "--bohr", "--multiplicity", "4", "--gks", "--gks-spin-weights",
        "--gks-spin", "0,1,0,0", "--gks-spin", "0,1,0,120", "--gks-spin", "0,1,0,240",
        "--scf-max-cycles", "2200", "--scf-energy-tol", "1e-13",
        "--scf-density-tol", "1e-11", "--scf-residual-tol", "1e-10",
    ])
    stdout, stderr = capfd.readouterr()
    assert status == 0, stdout + stderr
    lines = stdout.split("# GKS total-spin weights (2S, multiplicity, fraction)\n", 1)[1].splitlines()
    assert [line.split()[:2] for line in lines[:2]] == [["1", "2"], ["3", "4"]]
    np.testing.assert_allclose([float(line.split()[2]) for line in lines[:2]], expected, atol=1e-11)


def test_thermal_soc_molecular_gks_surfaces(tmp_path: Path, capfd) -> None:
    coords = np.array([[0.0, 0.0, 0.0], [0.31, -0.22, 2.35]])
    atoms = Atoms("ClH", positions=coords * Bohr)
    zeta = {(z, l): value for z, value in ((1, 0.0), (17, 0.07)) for l in range(1, 4)}
    provenance = "Explicit HCl test constants"
    temperature = 63000.0
    native = gxtb_native.gks(
        atoms.numbers, coords, order=2, etemp=temperature, soc_zeta=zeta, soc_provenance=provenance
    )
    ase = GxTB(etemp=temperature).get_gks(atoms, order=2, soc_zeta=zeta, soc_provenance=provenance)
    for result in (native, ase):
        assert result["converged"] and result["provenance"] == "analytic"
        assert result["response_residual_units"] == ("Eh^1/2" if result is native else "eV^1/2")
        assert result["free_energy"] < result["energy"]
        assert sum(result["orbital_occupations"]) == pytest.approx(8.0, abs=1e-12)
        assert result["free_energy"] == pytest.approx(
            result["energy"] + result["electronic_entropy"],
            abs=np.spacing(abs(result["energy"])),
        )
        assert result["thermal_stability_floor"] > 0
        assert abs(result["spin_orbit"]["energy"]) > 1e-8
        assert result["spin_orbit"]["provenance"].endswith(provenance)
    for key, factor in (("hessian", Hartree/Bohr**2), ("gradient", Hartree/Bohr),
                        ("orbital_energies", Hartree), ("orbital_occupations", 1)):
        np.testing.assert_allclose(ase[key], np.asarray(native[key])*factor, atol=1e-9)
    path = tmp_path / "hcl.xyz"
    path.write_text("2\nHCl SOC\nCl 0 0 0\nH 0.31 -0.22 2.35\n", encoding="utf-8")
    table = tmp_path / "zeta.tsv"
    table.write_text(f"# provenance: {provenance}\n" + "".join(f"{z} {l} {value}\n" for (z, l), value in zeta.items()), encoding="utf-8")
    status = gxtb_rs.cli_main([
        str(path), "--bohr", "--gks-hessian", "--gks-soc", "--soc-zeta", str(table),
        "--etemp", str(temperature),
    ])
    stdout, stderr = capfd.readouterr()
    assert status == 0, stdout + stderr
    free_energy = float(stdout.split("GKS free energy (Eh): ", 1)[1].splitlines()[0])
    assert free_energy == pytest.approx(native["free_energy"], abs=1e-8)
    lines = stdout.split("# GKS analytic Hessian (Eh/bohr^2)\n", 1)[1].splitlines()[:6]
    np.testing.assert_allclose(
        [[float(value) for value in line.split()] for line in lines], native["hessian"], atol=2e-8
    )


def test_periodic_gks_bloch_surface_parity(tmp_path: Path, capfd) -> None:
    coords = np.array([[0.0, 0.0, 0.0], [0.25, -0.10, 1.45]])
    cell = np.diag([6.0, 52.0, 54.0])
    axes = [True, False, False]
    atoms = Atoms("H2", positions=coords * Bohr, cell=cell * Bohr, pbc=axes)
    native = gxtb_native.gks(
        atoms.numbers, coords, cell=cell, pbc=axes, kpoints=[3, 1, 1], mixer="cdiis"
    )
    ase = GxTB(kpts=(3, 1, 1), mixer="cdiis").get_gks(atoms)
    for result in (native, ase):
        assert result["converged"]
        assert result["periodic_axes"] == axes
        assert result["kpoint_grid"] == [3, 1, 1]
        assert result["energy_normalization"] == "primitive cell"
        assert result["bvk_replicas"] == 3
        assert np.dot(result["kpoint_weights"], np.sum(result["band_occupations"], axis=1)) == pytest.approx(2.0)
        assert np.ptp(np.asarray(result["band_energies"])[:, 0]) > 1e-6
    assert ase["energy"] == pytest.approx(native["energy"] * Hartree, abs=1e-9)
    np.testing.assert_allclose(ase["band_energies"], np.asarray(native["band_energies"]) * Hartree, atol=1e-9)
    path = tmp_path / "hydrogen-chain.xyz"
    path.write_text(
        '2\nLattice="6 0 0 0 52 0 0 0 54"\nH 0 0 0\nH 0.25 -0.10 1.45\n',
        encoding="utf-8",
    )
    status = gxtb_rs.cli_main([
        str(path), "--bohr", "--gks", "--pbc", "T", "F", "F", "--kpoints", "3", "1", "1",
        "--mixer", "cdiis",
    ])
    stdout, stderr = capfd.readouterr()
    assert status == 0, stdout + stderr
    assert "per primitive cell" in stdout
    assert "GKS periodic axes: [true, false, false]" in stdout
    assert float(stdout.split("GKS total energy (Eh): ", 1)[1].splitlines()[0]) == pytest.approx(native["energy"], abs=1e-9)
    with pytest.raises(ValueError, match="not periodic"):
        GxTB(kpts=(1, 2, 1)).get_gks(atoms)


def test_projected_spinor_orbital_magnetization_surfaces(tmp_path: Path, capfd) -> None:
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.85]])
    cell = np.diag([9.0, 9.0, 10.0])
    atoms = Atoms("OH", positions=coords * Bohr, cell=cell * Bohr, pbc=True)
    np.testing.assert_array_equal(atoms.positions / Bohr, coords)
    np.testing.assert_array_equal(atoms.cell.array / Bohr, cell)
    grid = [2, 1, 1]
    zeta = {(z, l): 0.015 if z == 8 else 0.0 for z in (1, 8) for l in (1, 2, 3)}
    source = "Controlled on-site oxygen spin-orbit coefficient in Hartree"
    controls: _OnSiteSoc = {"soc_zeta": zeta, "soc_provenance": source}
    projection_warning = "orbital energy operator is projected"
    with pytest.warns(UserWarning, match=projection_warning):
        midpoint = gxtb_rs.gks_orbital_magnetization(
            atoms.numbers, coords, cell, kpoints=grid, uhf=1, **controls,
        )
    mu = midpoint["chemical_potential_hartree"] + 0.035
    with pytest.warns(UserWarning, match=projection_warning):
        native = gxtb_native.gks_orbital_magnetization(
            atoms.numbers, coords, cell, kpoints=grid, uhf=1, chemical_potential=mu, **controls,
        )
    with pytest.warns(UserWarning, match=projection_warning):
        direct = gxtb_rs.gks_orbital_magnetization(
            atoms.numbers, coords, cell, kpoints=grid, uhf=1, chemical_potential=mu, **controls,
        )
    with pytest.warns(UserWarning, match=projection_warning):
        ase = GxTB(uhf=1, kpts=tuple(grid)).get_gks_orbital_magnetization(
            atoms, chemical_potential=mu, **controls,
        )
    for report in (native, direct):
        assert report["converged"] and report["provenance"] == "analytic"
        assert report["method"] == "projected"
        assert report["units"] == "atomic units of magnetic moment per bohr^3"
        assert report["kpoint_grid"] == grid
        assert report["cell_volume_bohr3"] == pytest.approx(810.0, abs=1e-12)
        assert report["chemical_potential_hartree"] == mu
        assert np.shape(report["magnetization"]) == (3,)
        assert abs(report["magnetization"][2]) > 1e-7
        np.testing.assert_array_equal(report["magnetization"], direct["magnetization"])
    assert ase["converged"] and ase["method"] == "projected"
    assert ase["units"] == "atomic units of magnetic moment per angstrom^3"
    assert ase["cell_volume_angstrom3"] == pytest.approx(810.0 * Bohr**3)
    assert ase["chemical_potential_ev"] == pytest.approx(mu * Hartree)
    np.testing.assert_allclose(ase["magnetization"], np.asarray(native["magnetization"]) / Bohr**3)
    assert np.max(np.abs(np.array(direct["magnetization"]) - midpoint["magnetization"])) > 1e-11
    with pytest.raises(ValueError, match="zero electronic temperature"):
        gxtb_rs.gks_orbital_magnetization(atoms.numbers, coords, cell, uhf=1, etemp=300.0)
    path = tmp_path / "hydroxy-spinor.xyz"
    path.write_text(
        '2\nLattice="9 0 0 0 9 0 0 0 10" pbc="T T T"\nO 0 0 0\nH 0 0 1.85\n',
        encoding="utf-8",
    )
    table = tmp_path / "zeta.tsv"
    table.write_text(
        f"# provenance: {source}\n" + "".join(f"{z} {l} {v}\n" for (z, l), v in zeta.items()),
        encoding="utf-8",
    )
    status = gxtb_rs.cli_main([
        str(path), "--bohr", "--multiplicity", "2", "--kpoints", "2", "1", "1",
        "--gks-orbital-magnetization", "--gks-orbital-mu", repr(mu),
        "--gks-soc", "--soc-zeta", str(table),
    ])
    stdout, stderr = capfd.readouterr()
    assert status == 0, stdout + stderr
    marker = "GKS projected orbital magnetization (atomic units per bohr^3): "
    printed = [float(value) for value in stdout.split(marker, 1)[1].splitlines()[0].split()]
    np.testing.assert_allclose(printed, direct["magnetization"], atol=1e-15, rtol=1e-12)
    assert "GKS orbital magnetization provenance: Analytic" in stdout


def test_thermal_spin_weights_report_the_fixed_electron_sector(tmp_path: Path, capfd) -> None:
    coords = np.array([[0.0, 0.0, 0.0], [0.25, -0.10, 1.45]])
    atoms = Atoms("H2", positions=coords * Bohr)
    temperature = 79000.0
    native = gxtb_native.gks(atoms.numbers, coords, etemp=temperature, spin_weights=True)
    ase = GxTB(etemp=temperature).get_gks(atoms, spin_weights=True)
    for result in (native, ase):
        assert result["spin_projection_scope"] == "fixed electron sector of the molecular Fermi ensemble"
        assert result["spin_analysis"]["conditional_electron_count"] == 2
        assert 0.0 < result["spin_analysis"]["sector_probability"] < 1.0
        assert result["spin_analysis"]["spin_squared_residual"] < 1e-10
        assert [row["two_s"] for row in result["spin_weights"]] == [0, 2]
        assert all(0.0 < row["weight"] < 1.0 for row in result["spin_weights"])
    assert [row["weight"] for row in ase["spin_weights"]] == pytest.approx(
        [row["weight"] for row in native["spin_weights"]], abs=1e-10
    )
    path = tmp_path / "thermal-hydrogen.xyz"
    path.write_text("2\nThermal H2\nH 0 0 0\nH 0.25 -0.10 1.45\n", encoding="utf-8")
    status = gxtb_rs.cli_main([str(path), "--bohr", "--gks", "--gks-spin-weights", "--etemp", str(temperature)])
    stdout, stderr = capfd.readouterr()
    assert status == 0, stdout + stderr
    assert "GKS spin electron sector: 2" in stdout
    probability = float(stdout.split("GKS unconditioned sector probability: ", 1)[1].splitlines()[0])
    assert probability == pytest.approx(native["spin_analysis"]["sector_probability"], abs=1e-10)
    rows = stdout.split("# GKS total-spin weights (2S, multiplicity, fraction)\n", 1)[1].splitlines()[:2]
    assert [float(row.split()[2]) for row in rows] == pytest.approx(
        [row["weight"] for row in native["spin_weights"]], abs=1e-10
    )


def test_periodic_free_energy_hessian_surface_parity(tmp_path: Path, capfd) -> None:
    coords = np.array([[0.0, 0.0, 0.0], [0.25, -0.10, 1.45]])
    cell = np.diag([6.0, 52.0, 54.0])
    axes = [True, False, False]
    atoms = Atoms("H2", positions=coords * Bohr, cell=cell * Bohr, pbc=axes)
    temperature = 63000.0
    native = gxtb_native.gks(
        atoms.numbers, coords, cell=cell, pbc=axes, kpoints=[2, 1, 1], etemp=temperature, order=2,
    )
    ase = GxTB(kpts=(2, 1, 1), etemp=temperature).get_gks(atoms, order=2)
    for report in (native, ase):
        assert report["converged"] and report["provenance"] == "analytic"
        assert report["hessian_units"] == ("Eh/bohr^2" if report is native else "eV/angstrom^2")
        assert report["gradient_units"] == ("Eh/bohr" if report is native else "eV/angstrom")
        assert report["response_residual_units"] == ("Eh^1/2" if report is native else "eV^1/2")
        assert report["thermal_stability_floor"] > 0.0
        assert report["gradient"].shape == (2, 3)
        assert report["hessian"].shape == (6, 6)
        assert report["energy_normalization"] == "primitive cell"
    for key, factor in (("hessian", Hartree/Bohr**2), ("gradient", Hartree/Bohr), ("free_energy", Hartree)):
        np.testing.assert_allclose(ase[key], np.asarray(native[key])*factor, rtol=0, atol=3e-9*factor)
    path = tmp_path / "thermal-chain.xyz"
    path.write_text(
        '2\nLattice="6 0 0 0 52 0 0 0 54" pbc="T F F"\nH 0 0 0\nH 0.25 -0.10 1.45\n',
        encoding="utf-8",
    )
    status = gxtb_rs.cli_main([
        str(path), "--bohr", "--gks-hessian", "--kpoints", "2", "1", "1", "--etemp", str(temperature),
    ])
    stdout, stderr = capfd.readouterr()
    assert status == 0, stdout + stderr
    assert "GKS response residual (Eh^1/2):" in stdout
    assert "GKS normalization: per primitive cell (2 BvK replicas)" in stdout
    energy = float(stdout.split("GKS free energy (Eh): ", 1)[1].splitlines()[0])
    assert energy == pytest.approx(native["free_energy"], abs=1e-9)
    lines = stdout.split("# GKS analytic Hessian (Eh/bohr^2)\n", 1)[1].splitlines()[:6]
    np.testing.assert_allclose(
        [[float(value) for value in line.split()] for line in lines], native["hessian"], rtol=0, atol=3e-9,
    )
