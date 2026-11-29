# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.

"""The public molecular polarizability follows the finite magnetic state."""

from pathlib import Path

import gxtb_rs
import numpy as np
import pytest
from gxtb_rs import gxtb_native


def test_static_polarizability_uses_the_same_magnetic_reference_on_every_surface(capfd):
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.io import read
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    geometry = Path(__file__).resolve().parents[2] / "data" / "water.xyz"
    atoms = read(geometry)
    assert isinstance(atoms, Atoms)
    xyz = atoms.positions / Bohr
    magnetic_field = [2.0, -1.0, 3.0]
    zero = gxtb_native.polarizability(atoms.numbers, xyz)["tensor"]
    native = gxtb_native.polarizability(
        atoms.numbers, xyz, magnetic_field=magnetic_field
    )
    direct = gxtb_rs.polarizability(atoms.numbers, xyz, magnetic_field=magnetic_field)
    ase = GxTB().get_polarizability(atoms, magnetic_field=magnetic_field)
    assert native["converged"] and direct["converged"]
    np.testing.assert_allclose(native["tensor"], direct["tensor"], atol=2e-12, rtol=0.0)
    np.testing.assert_allclose(np.asarray(native["tensor"]) * Bohr**3, ase, atol=2e-12, rtol=0.0)
    assert abs(native["tensor"][0, 2]) > 1e-4
    assert abs(native["tensor"][0, 0] - zero[0, 0]) > 1e-3

    status = gxtb_rs.cli_main([str(geometry), "--bfield", "2,-1,3", "--polarizability"])
    stdout, stderr = capfd.readouterr()
    assert status == 0, stdout + stderr
    rows = stdout.split("static dipole polarizability / a.u.")[1].splitlines()[1:4]
    cli = np.array([list(map(float, row.split())) for row in rows])
    np.testing.assert_allclose(native["tensor"], cli, atol=5.1e-7, rtol=0.0)
