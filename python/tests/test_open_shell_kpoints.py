# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Collinear open shells on a k-point mesh through every public surface.

The reference is the folding identity: a primitive cell on the N1 x N2 x N3
mesh is the N1 x N2 x N3 supercell at Gamma.
"""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from gxtb_rs import gxtb_native

PARAMS = str(Path(__file__).resolve().parents[2] / "data" / "parameters")
NUMBERS = [7, 1, 1]
GEOMETRY = np.array([[0.0, 0.0, 0.0], [0.43, 1.45, 1.23], [-0.1, -1.45, 1.25]])
CELL = np.array([[6.5, 0.0, 0.0], [0.3, 6.9, 0.0], [-0.2, 0.5, 7.3]])
MESH = [2, 1, 2]
TIGHT = dict(scf_energy_tol=1e-11, scf_density_tol=1e-9, scf_residual_tol=1e-9)


def _supercell():
    shifts = [n1 * CELL[0] + n3 * CELL[2] for n1 in range(2) for n3 in range(2)]
    positions = np.concatenate([GEOMETRY + shift for shift in shifts])
    return NUMBERS * 4, positions, CELL * np.array(MESH)[:, None]


@pytest.mark.parametrize("temperature", [None, 6000.0], ids=["integer", "smeared"])
def test_the_mesh_is_the_supercell_at_gamma(temperature):
    common = dict(params=PARAMS, forces=True, stress=True, etemp=temperature, **TIGHT)
    mesh = gxtb_native.periodic_single_point(
        NUMBERS, GEOMETRY, CELL, kpoints=MESH, uhf=1, **common
    )
    numbers, positions, cell = _supercell()
    gamma = gxtb_native.periodic_single_point(numbers, positions, cell, uhf=4, **common)
    assert mesh["energy_per_cell"] == pytest.approx(gamma["energy_per_cell"] / 4, abs=1e-8)
    for key, tolerance in (("forces", 1e-7), ("charges", 1e-7), ("stress", 1e-8)):
        np.testing.assert_allclose(mesh[key], gamma[key], atol=tolerance)
    assert np.max(np.abs(mesh["forces"])) > 1e-3


def test_ase_returns_the_primitive_cell():
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB, Hartree

    def run(numbers, positions, cell, **settings):
        atoms = ase.Atoms(
            numbers=numbers, positions=np.asarray(positions) * Bohr, cell=cell * Bohr, pbc=True
        )
        atoms.calc = GxTB(params=PARAMS, **TIGHT, **settings)
        return atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()

    energy, forces, stress = run(NUMBERS, GEOMETRY, CELL, uhf=1, kpts=tuple(MESH))
    numbers, positions, cell = _supercell()
    reference, all_forces, all_stress = run(numbers, positions, cell, uhf=4)
    assert energy == pytest.approx(reference / 4, abs=1e-7 * Hartree)
    np.testing.assert_allclose(forces, all_forces[:3], atol=1e-6)
    np.testing.assert_allclose(stress, all_stress, atol=1e-6)


def test_bands_and_dos_hold_a_channel_per_spin():
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB, Hartree

    settings = dict(kpoints=MESH, params=PARAMS)
    bands = gxtb_native.bands(
        NUMBERS, GEOMETRY, CELL, "G:0.5,0,0", points_per_segment=5, uhf=1, **settings
    )
    beta = bands["beta"]
    assert "beta" not in beta
    for channel, filled in ((bands, 4), (beta, 3)):
        # One state per band: NH2 has 4 alpha and 3 beta valence electrons.
        levels = np.asarray(channel["scf_band_energies"])
        assert np.max(levels[:, filled - 1]) < channel["fermi_level"] < np.min(levels[:, filled])
        assert channel["band_gap"] > 0.0
    assert abs(bands["fermi_level"] - beta["fermi_level"]) > 1e-3
    closed = gxtb_native.bands(
        [8, 1, 1], GEOMETRY, CELL, "G:0.5,0,0", points_per_segment=5, **settings
    )
    assert closed["beta"] is None

    dos = gxtb_native.dos(NUMBERS, GEOMETRY, CELL, uhf=1, points=4001, **settings)
    for channel in (dos, dos["beta"]):
        grid = channel["dos"]
        total = np.trapezoid(grid["values"], grid["energies"])
        assert total == pytest.approx(6.0, abs=1e-2), "one state per orbital"

    atoms = ase.Atoms(numbers=NUMBERS, positions=GEOMETRY * Bohr, cell=CELL * Bohr, pbc=True)
    wrapped = GxTB(params=PARAMS, uhf=1, kpts=tuple(MESH)).get_bands(
        "G:0.5,0,0", atoms, points_per_segment=5
    )
    for ours, theirs in ((bands, wrapped), (beta, wrapped["beta"])):
        for key in ("fermi_level", "band_gap", "scf_band_energies"):
            np.testing.assert_allclose(
                np.asarray(theirs[key]), np.asarray(ours[key]) * Hartree, atol=1e-7
            )


def test_the_command_line_takes_the_unpaired_electrons_per_cell(tmp_path):
    binary = os.environ.get("GXTB_RS_BIN")
    if binary is None:
        pytest.skip("GXTB_RS_BIN is not set")
    lattice = " ".join(f"{x:.12f}" for x in CELL.ravel())
    lines = [f'{len(NUMBERS)}\nLattice="{lattice}" Properties=species:S:1:pos:R:3']
    lines += ["{} {:.12f} {:.12f} {:.12f}".format("N" if z == 7 else "H", *r) for z, r in zip(NUMBERS, GEOMETRY)]
    source = tmp_path / "nh2.xyz"
    source.write_text("\n".join(lines) + "\n")
    saved = tmp_path / "bands.txt"
    run = subprocess.run(
        [binary, "--params", PARAMS, "--bohr", "--uhf", "1", "--kpoints", *map(str, MESH),
         "--bands", "G:0.5,0,0", "--bands-save", str(saved), str(source)],
        capture_output=True, text=True, check=True,
    )
    total = float(re.search(r"^total = (\S+)", run.stdout, re.M).group(1))
    native = gxtb_native.periodic_single_point(
        NUMBERS, GEOMETRY, CELL, kpoints=MESH, uhf=1, params=PARAMS
    )
    assert total == pytest.approx(4 * native["energy_per_cell"], abs=1e-7)
    assert "spin channel: alpha" in run.stdout and "spin channel: beta" in run.stdout
    table = saved.read_text()
    assert table.index("# spin alpha") < table.index("# spin beta")


def test_a_shifted_mesh_is_refused_by_name():
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import GxTB

    quarter = [[0.25, 0.25, 0.25], [-0.25, 0.25, 0.25], [0.25, -0.25, 0.25]]
    for kpts in (
        {"size": (2, 2, 2), "gamma": False}, quarter, quarter[0], (2, 2), (2, 0, 2),
        (2.5, 2, 2), 3.5,
    ):
        with pytest.raises(ValueError, match="Shifted meshes"):
            GxTB(kpts=kpts)
    calculator = GxTB(kpts=np.array(MESH))
    assert calculator.kpts == MESH and GxTB(kpts=(2.0, 1.0, 2.0)).kpts == MESH
    with pytest.raises(ValueError, match="Shifted meshes"):
        calculator.set(kpts=quarter)
    atoms = ase.Atoms(numbers=NUMBERS, positions=GEOMETRY, cell=CELL, pbc=True)
    for query in (lambda k: calculator.get_dos(atoms, kpts=k),
                  lambda k: calculator.get_bands("G:0.5,0,0", atoms, kpts=k)):
        with pytest.raises(ValueError, match="Shifted meshes"):
            query(quarter[0])
