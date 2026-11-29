# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""The calculator's k grid reaches every periodic helper it can mean something
for (0.4.1; v0.4.0 dropped it silently).

The principle is the folding identity: the primitive cell on the N1 x N2 x N3
grid IS the N1 x N2 x N3 Born-von-Karman supercell at Gamma. Three groups
(``gxtb_ase._KPTS_*``):

* PASSED: the native function takes ``kpoints``, runs that supercell at Gamma
  and folds its extensive results back per primitive cell;
* AS_REPLICATION: the helper's own ``replication`` torus IS its electronic k
  grid, and ``kpts`` is its default after an explicit ``replication`` and a
  non-Gamma calculator setting (``dfpt_`` / ``born_`` / ``phonon_replication``);
* REFUSED: the helper displaces single atoms in its own supercell, whose size
  also fixes the q grid, so a k grid on top is refused by name.

The gates: the PASSED route equals the explicit supercell per cell; nothing is
dropped silently anywhere (an unused or superseded grid is named).
"""

from __future__ import annotations

import warnings as warnings_module

import numpy as np
import pytest

pytest.importorskip("ase")

from ase.build import bulk  # noqa: E402

from gxtb_rs import gxtb_native  # noqa: E402
from gxtb_rs.gxtb_ase import GxTB  # noqa: E402

BOHR_PER_ANGSTROM = 1.8897261246257702


def _salt(a=5.45):
    return bulk("NaCl", "rocksalt", a=a)


def test_the_equation_of_state_takes_the_grid_per_primitive_cell():
    """kpts=(2, 2, 2) on the 2-atom cell IS the 16-atom supercell at Gamma:
    volumes and energies per primitive cell, B0 unchanged, nothing noted.

    Both runs converge TIGHTLY: the ASE supercell (built in Angstrom) and the
    native one (built in bohr) differ in the last bits of the positions, so at
    the default SCF tolerances they stop at different points inside the
    tolerance and the E(V) fit amplifies that (B0 6e-7 relative, measured
   ) — a statement about the SCF tolerance, not the folding."""
    scales = [0.97, 0.98, 0.99, 1.0, 1.01, 1.02, 1.03]
    tight = dict(scf_energy_tol=1e-11, scf_density_tol=1e-9, scf_residual_tol=1e-9)
    primitive = _salt()
    primitive.calc = GxTB(kpts=(2, 2, 2), **tight)
    with warnings_module.catch_warnings(record=True) as raised:
        warnings_module.simplefilter("always")
        folded = primitive.calc.get_equation_of_state(primitive, scales=scales)
    assert folded["kpoints"] == [2, 2, 2] and folded["cells"] == 8
    assert not [w for w in raised if "kpts=" in str(w.message)]
    supercell = primitive.repeat((2, 2, 2))
    supercell.calc = GxTB(**tight)
    explicit = supercell.calc.get_equation_of_state(supercell, scales=scales)
    np.testing.assert_allclose(folded["volumes"], explicit["volumes"] / 8, rtol=1e-12)
    np.testing.assert_allclose(folded["energies"], explicit["energies"] / 8, rtol=1e-10)
    for form in ("birch_murnaghan", "vinet"):
        assert folded[form]["b0"] == pytest.approx(explicit[form]["b0"], rel=1e-8)
        assert folded[form]["v0"] == pytest.approx(explicit[form]["v0"] / 8, rel=1e-8)


def test_a_periodic_relaxation_folds_back_to_the_primitive_cell():
    """optimize_periodic on the kpoints supercell: home-cell positions, the
    cell divided by the grid, energy per cell, and images that stayed
    translates of the home cell."""
    cell = np.diag([7.0, 7.1, 7.2]) * BOHR_PER_ANGSTROM
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.8]]) * BOHR_PER_ANGSTROM
    z = np.array([1, 1])
    folded = gxtb_native.optimize_periodic(z, positions, cell, kpoints=[2, 1, 1], max_iterations=40)
    assert folded["positions"].shape == (2, 3)
    np.testing.assert_allclose(folded["cell"], cell, atol=1e-12)
    assert folded["cells"] == 2 and folded["image_spread"] < 1e-6
    explicit = gxtb_native.optimize_periodic(
        np.tile(z, 2),
        np.vstack([positions, positions + cell[0]]),
        np.array([2 * cell[0], cell[1], cell[2]]),
        max_iterations=40,
    )
    assert folded["energy"] == pytest.approx(explicit["energy"] / 2, rel=1e-10)
    np.testing.assert_allclose(folded["positions"], explicit["positions"][:2], atol=1e-8)


def test_a_replication_helper_takes_the_grid_as_its_default():
    """AS_REPLICATION: explicit replication > a non-Gamma calculator setting >
    kpts > Gamma; a superseded kpts is named, never dropped silently."""
    calc = GxTB(kpts=(3, 3, 3))
    calc._pending_notes = []
    assert calc._grid_for("get_dielectric_tensor", None, calc.dfpt_replication) == [3, 3, 3]
    assert calc._pending_notes == []
    with warnings_module.catch_warnings(record=True):
        warnings_module.simplefilter("always")
        assert calc._grid_for("get_dielectric_tensor", (2, 2, 2), calc.dfpt_replication) == [2, 2, 2]
    assert any("kpts=(3, 3, 3) is not used" in line for line in calc._pending_notes)
    set_up = GxTB(kpts=(3, 3, 3), dfpt_replication=(2, 1, 1))
    set_up._pending_notes = []
    with warnings_module.catch_warnings(record=True):
        warnings_module.simplefilter("always")
        assert set_up._grid_for("get_polarization", None, set_up.dfpt_replication) == [2, 1, 1]
    assert any("replication setting" in line for line in set_up._pending_notes)
    plain = GxTB()
    assert plain._grid_for("get_polarization", None, plain.dfpt_replication) == [1, 1, 1]


def test_a_single_atom_supercell_helper_refuses_the_grid():
    salt = _salt()
    calc = GxTB(kpts=(2, 2, 2))
    with pytest.raises(ValueError, match="cannot be applied here"):
        calc.get_phonons(salt)
    with pytest.raises(ValueError, match="cannot be applied here"):
        calc.get_quartic_force_constants(salt)


def test_a_helper_without_electronic_structure_names_the_grid():
    calc = GxTB(kpts=(2, 2, 2))
    with warnings_module.catch_warnings(record=True) as raised:
        warnings_module.simplefilter("always")
        calc._periodic_arrays(_salt(), "get_exafs")
    assert any("computes no electronic structure" in line for line in calc._pending_notes)
    assert [w for w in raised if "computes no electronic structure" in str(w.message)]


@pytest.mark.parametrize("kpts", [None, (1, 1, 1)])
def test_no_grid_no_note_and_no_refusal(kpts):
    calc = GxTB(kpts=kpts)
    calc._periodic_arrays(_salt(), "get_phonons")
    calc._periodic_arrays(_salt(), "get_exafs")
    assert calc._pending_notes == []
    assert calc._kpoints_argument() is None
