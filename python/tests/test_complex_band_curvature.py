# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Public effective masses of the p triplet in a simple cubic neon crystal."""

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from _ase_native import in_atomic_units
from ase import Atoms
from gxtb_rs import gxtb_native
from gxtb_rs.gxtb_ase import Bohr, GxTB


def test_neon_p_triplet_on_all_three_public_surfaces(tmp_path):
    binary = os.environ.get("GXTB_RS_BIN")
    if binary is None:
        pytest.skip("set GXTB_RS_BIN to the CLI from the extension build")
    atoms = Atoms("Ne", positions=[[0, 0, 0]], cell=np.eye(3) * 7 * Bohr, pbc=True)
    native = gxtb_native.effective_mass(
        atoms.numbers, atoms.positions / Bohr, atoms.cell[:] / Bohr, replication=[3] * 3
    )
    with pytest.warns(UserWarning) as emitted:
        ase = GxTB(dfpt_replication=(3, 3, 3)).get_effective_mass(atoms)
    assert [str(item.message) for item in emitted] == ase["warnings"]
    # The warning quotes the spread in Hartree on every surface.
    ase = in_atomic_units(ase, native)
    for report in (native, ase):
        assert len(report["warnings"]) == 1
        warning = report["warnings"][0]
        assert "3-fold" in warning and "commute" in warning
        spread = re.search(r"spread ([0-9.e+-]+) Eh", warning)
        commutator = re.search(r"commute to ([0-9.e+-]+)", warning)
        assert spread and commutator
        triple = report["multiplets"][1]
        assert float(spread.group(1)) == pytest.approx(
            triple["energy_spread"], rel=8e-4, abs=1e-25
        )
        assert float(commutator.group(1)) == pytest.approx(
            triple["commutator_defect"], rel=8e-4, abs=1e-25
        )

    lattice = " ".join(f"{v:.17g}" for v in atoms.cell[:].flat)
    geometry = tmp_path / "neon.xyz"
    geometry.write_text(
        f'1\nLattice="{lattice}" pbc="T T T"\nNe 0 0 0\n', encoding="utf-8"
    )
    saved = tmp_path / "masses.txt"
    command = [
        binary,
        "--effective-mass",
        "3",
        "3",
        "3",
        "--effective-mass-save",
        str(saved),
        str(geometry),
    ]
    if os.environ.get("GXTB_PARAMS"):
        command[1:1] = ["--params", os.environ["GXTB_PARAMS"]]
    subprocess.run(command, text=True, capture_output=True, check=True)
    rows = [
        line.split()
        for line in saved.read_text().splitlines()
        if line and not line.startswith("#")
    ]
    assert len(rows) == len(native["multiplets"]) == len(ase["multiplets"]) == 2
    for row, n, a in zip(rows, native["multiplets"], ase["multiplets"], strict=True):
        assert int(row[2]) == n["degeneracy"] == a["degeneracy"]
        for key in (
            "axial_curvature",
            "axial_mass",
            "linear_splitting",
            "velocity",
            "commutator_defect",
        ):
            np.testing.assert_allclose(n[key], a[key], atol=1e-10, rtol=2e-9)
        for axis in range(3):
            values = [float(v) for v in row[9 + axis].split(",")]
            np.testing.assert_allclose(
                values, n["axial_mass"][axis], rtol=2e-8, atol=1e-9
            )
        np.testing.assert_allclose(
            np.array(row[6:9], float), np.mean(n["velocity"], axis=0), atol=1e-11
        )
        np.testing.assert_allclose(float(row[12]), n["commutator_defect"], atol=1e-14)
        assert len(row) == 16
        np.testing.assert_allclose(
            np.array(row[13:16], float), n["linear_splitting"], atol=1e-11
        )
        if n["degeneracy"] == 3:
            # The public driver interpolates with an unaliased overlap metric.
            # The h^-2 roundoff floor of the independent energy differences is
            # about 1e-9 inverse electron masses at the finest h=0.004/bohr.
            path = (
                Path(__file__).resolve().parents[2]
                / "validation"
                / "complex-band-curvature.json"
            )
            reference = json.loads(path.read_text(encoding="utf-8"))["public_neon"]
            column = reference["columns"].index("richardson")
            target = np.array([row[column] for row in reference["rows"]]).reshape(3, 3)
            np.testing.assert_allclose(
                n["axial_curvature"],
                target,
                atol=reference["independent_tolerance_inverse_mass"],
                rtol=0.0,
            )
