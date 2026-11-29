# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""`stabilize=True`: the single point on the STABILIZED reference.

The descent follows INTERNAL channels only (RHF -> RHF, UHF -> UHF: the
stability of the coupled-perturbed equations of the reference that was
asked for) and never switches the reference class. Stretched H2 (3.0
Angstrom):

- restricted: the RHF is unstable towards UHF, an EXTERNAL channel. It is
  reported in the warnings and not followed, so the energy is the RHF one;
- ``unrestricted=True`` (the class chosen explicitly): the spin-symmetric UHF
  is a saddle of the UHF energy, the internal channel descends, and the
  energy, gradient, charges and dipole returned are those of the lower
  broken-symmetry reference -- on the native surface and the ASE calculator
  alike.

The derived getters build their own reference and refuse the keyword rather
than answer from the unstabilized one. (The CLI's ``--stab-follow`` computes
EVERY property on the stabilized reference; tests/cli_commands.rs gates it.)
"""

from __future__ import annotations

import numpy as np
import pytest

from gxtb_rs import gxtb_native

ase = pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.units import Hartree  # noqa: E402

from gxtb_rs.gxtb_ase import Bohr, GxTB  # noqa: E402

STRETCH_ANGSTROM = 3.0


def _stretched():
    numbers = np.array([1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, STRETCH_ANGSTROM]]) / Bohr
    return numbers, positions


def test_the_external_instability_is_reported_and_never_followed():
    numbers, positions = _stretched()
    plain = gxtb_native.single_point(numbers, positions)
    followed = gxtb_native.single_point(numbers, positions, stabilize=True)
    assert plain["stability_descents"] is None and plain["stabilized"] is None
    assert followed["stability_descents"] == 0
    assert followed["stabilized"] is False
    assert any("NOT followed" in line for line in followed["stability_warnings"])
    # the class was not switched: the RHF energy stands
    assert abs(followed["energy"] - plain["energy"]) <= 1.0e-10


def test_the_chosen_unrestricted_reference_is_stabilized_inside_its_class():
    numbers, positions = _stretched()
    plain = gxtb_native.single_point(numbers, positions, gradient=True, unrestricted=True)
    followed = gxtb_native.single_point(
        numbers, positions, gradient=True, unrestricted=True, stabilize=True
    )
    assert followed["stability_descents"] >= 1
    assert followed["stabilized"] is True
    assert followed["energy"] < plain["energy"] - 1.0e-4, (followed["energy"], plain["energy"])
    # the returned gradient belongs to the stabilized reference: it differs
    # from the spin-symmetric one along the bond
    assert abs(followed["gradient"][1][2] - plain["gradient"][1][2]) > 1.0e-6


def test_the_ase_calculator_carries_stabilize_on_its_single_point():
    numbers, positions = _stretched()
    native = gxtb_native.single_point(numbers, positions, unrestricted=True, stabilize=True, orbitals=True)
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, STRETCH_ANGSTROM]])
    atoms.calc = GxTB(unrestricted=True, stabilize=True)
    with pytest.warns(UserWarning) as emitted:
        energy = atoms.get_potential_energy()
    assert all(str(item.message) in atoms.calc.stability_report[2] for item in emitted)
    assert abs(energy - native["energy"] * Hartree) <= 1.0e-9 * abs(energy)
    orbitals = atoms.calc.get_orbitals()
    plain = gxtb_native.single_point(numbers, positions, unrestricted=True, orbitals=True)
    for channel in ("alpha", "beta"):
        expected = np.asarray(native["orbitals"][channel]["energies"]) * Hartree
        np.testing.assert_allclose(orbitals[channel]["energies"], expected, atol=1e-8, rtol=1e-10)
        assert np.max(np.abs(np.asarray(plain["orbitals"][channel]["energies"]) * Hartree - expected)) > 1e-5
    descents, stabilized, _ = atoms.calc.stability_report
    assert descents >= 1 and stabilized is True
    with pytest.raises(ValueError, match="stabilize= is not carried by"):
        atoms.calc.get_hessian()
