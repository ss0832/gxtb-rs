# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Real-cell Hall response on the CLI, native and ASE surfaces."""

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from gxtb_rs import gxtb_native, gxtb_rs
from gxtb_rs.gxtb_ase import Bohr, GxTB


def test_crystal_hall_on_three_public_surfaces(tmp_path: Path, capfd) -> None:
    cell = np.diag([6.0, 6.6, 7.1])
    atoms = Atoms("He", positions=[[0.0, 0.0, 0.0]], cell=cell * Bohr, pbc=True)
    grid = [2, 2, 1]
    calculator = GxTB(dfpt_replication=grid)
    data = gxtb_native.hall_conductivity(
        atoms.numbers,
        atoms.positions / Bohr,
        cell,
        replication=grid,
        plane=[1, 0],
        offset=0.125,
        mesh=[5, 4],
        repeat_distance_bohr=7.1,
    )
    ase = calculator.get_hall_conductivity(
        atoms=atoms,
        plane=[1, 0],
        offset=0.125,
        mesh=[5, 4],
        repeat_distance_angstrom=7.1 * Bohr,
    )
    for result in (data, ase):
        assert result["plane"] == [1, 0] and result["mesh"] == [5, 4]
        assert result["replication"] == grid
        assert result["offset"] == 0.125 and result["check_offset"] == 0.625
        assert result["converged"]
        assert (
            result["sheet_conductance_siemens"]
            == result["stack_conductivity_siemens_per_metre"]
            == 0.0
        )
        assert len(result["channels"]) == 1
        c = result["channels"][0]
        assert c["occupied_bands"] == 1 and c["spin_weight"] == 2
        assert c["chern"] == c["check_chern"] == 0
        assert abs(c["chern_raw"]) < 1e-10
        assert np.isfinite(c["link_deficit"]) and np.isfinite(c["max_phase_over_pi"])
    np.testing.assert_allclose(
        data["channels"][0]["link_deficit"],
        ase["channels"][0]["link_deficit"],
        atol=1e-10,
    )
    repeated = gxtb_native.wannier_flow(
        atoms.numbers,
        atoms.positions / Bohr,
        cell,
        replication=grid,
        loop_axis=1,
        flow_axis=0,
        offset=0.125,
        loop_divisions=5,
        flow_points=5,
    )
    assert data["channels"][0]["chern"] == repeated["chern_winding"]
    path = tmp_path / "helium.xyz"
    path.write_text(
        '1\nLattice="6 0 0 0 6.6 0 0 0 7.1" pbc="T T T"\nHe 0 0 0\n', encoding="utf-8"
    )
    status = gxtb_rs.cli_main(
        [
            str(path),
            "--bohr",
            "--hall-conductivity",
            "2",
            "2",
            "1",
            "2,1",
            "0.125",
            "5,4",
            "7.1",
        ]
    )
    stdout, stderr = capfd.readouterr()
    assert status == 0, stderr
    assert "ordered reciprocal axes [2, 1]" in stdout and "Chern 0" in stdout
    assert "sheet conductance 0." in stdout and "stack conductivity 0." in stdout


def test_hall_refuses_fractional_plane_and_subperiodic_geometry() -> None:
    atoms = Atoms(
        "He", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3) * 4, pbc=[True, True, False]
    )
    with pytest.raises(
        (ValueError, NotImplementedError), match="periodic|bulk|3D|three"
    ):
        GxTB().get_hall_conductivity(
            atoms=atoms,
            plane=[0, 1],
            offset=0.0,
            mesh=[4, 4],
            repeat_distance_angstrom=4.0,
        )
    with pytest.raises(ValueError, match="distinct"):
        gxtb_native.hall_conductivity(
            [2],
            [[0.0, 0.0, 0.0]],
            np.eye(3) * 6.0,
            replication=[1, 1, 1],
            plane=[1, 1],
            offset=0.0,
            mesh=[4, 4],
            repeat_distance_bohr=6.0,
        )
