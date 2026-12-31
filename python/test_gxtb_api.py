# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Regression test for the g-xTB Python API unit conventions and laziness.

This exercises the native (atomic-units) and ASE (eV / Angstrom) interfaces and
checks that they agree after the documented unit conversions. It is NOT part of
`cargo test` (it needs the compiled extension); run it manually after::

    maturin develop --release --features python

Usage: `python python/test_gxtb_api.py` (or via pytest). It skips cleanly if the
`gxtb_rs` extension or the parameter directory is not available.
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(_REPO_ROOT, "python") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "python"))

_PARAMS = os.environ.get("GXTB_PARAMS", os.path.join(_REPO_ROOT, "data", "parameters"))


def _unavailable():
    """Why this file cannot run here, or None when it can.

    The reason is RETURNED, and the skip prints it, because a bare boolean is
    how this file went dead: it imported `gxtb_native` / `gxtb_ase` as
    top-level modules, which stopped existing when they moved into the
    `gxtb_rs` package, so the ImportError read as "not built" and every
    function skipped on every machine -- a gate that could not fail.
    """
    try:
        from gxtb_rs import gxtb_native  # noqa: F401
    except Exception as err:  # the extension is not built/installed
        return f"gxtb_rs extension not importable ({type(err).__name__}: {err})"
    if not os.path.isdir(_PARAMS):
        return f"parameter directory {_PARAMS} not found"
    return None


def _skip_if_unavailable():
    """Skip (pytest) or report (script); True when the caller must return."""
    reason = _unavailable()
    if reason is None:
        return False
    # Under pytest the module is already loaded; as a script it is not, and
    # `pytest.skip` outside a test would raise an uncaught `Skipped`.
    pytest = sys.modules.get("pytest")
    if pytest is None:
        print(f"SKIP: {reason}")
        return True
    pytest.skip(reason)


def test_python_api_units_and_laziness():
    """Native atomic units vs ASE eV/Angstrom must agree after conversion, and
    ASE must not compute forces for an energy-only request."""
    if _skip_if_unavailable():
        return

    import numpy as np
    from ase import Atoms
    # The CALCULATOR's conversion pair, not `ase.units` (compliance audit
    #): the ASE side turns Angstrom into bohr with the crate's
    # CODATA 2018 constant, so `ase.units.Bohr` here would hand the native
    # side a geometry 6.41e-10 away from the one ASE computes at.
    from gxtb_rs import gxtb_native
    from gxtb_rs.gxtb_ase import Bohr, Hartree, GxTB

    numbers = np.array([8, 1, 1], dtype=np.int64)
    pos_ang = np.array(
        [[0.0, 0.0, 0.0], [0.7586, 0.0, 0.5043], [-0.7586, 0.0, 0.5043]]
    )
    pos_bohr = pos_ang / Bohr

    # Native (atomic units).
    res = gxtb_native.single_point(numbers, pos_bohr, params=_PARAMS, gradient=True)
    e_h = res["energy"]
    assert -80.0 < e_h < -70.0
    assert res["gradient"].shape == (3, 3)
    assert abs(float(res["charges"].sum())) < 1e-6
    assert res["dipole"].shape == (3,)

    hess = gxtb_native.hessian(numbers, pos_bohr, params=_PARAMS)
    assert hess.shape == (9, 9)
    assert float(np.max(np.abs(hess - hess.T))) < 1e-10

    freqs = gxtb_native.frequencies(numbers, pos_bohr, params=_PARAMS)
    assert freqs.shape == (9,)
    assert bool(np.all(np.isfinite(freqs)))
    assert int(np.sum(np.abs(freqs) < 1.0)) >= 3  # translational modes ~ 0

    # ASE (eV / Angstrom) cross-checks.
    atoms = Atoms(numbers=numbers, positions=pos_ang)
    atoms.calc = GxTB(params=_PARAMS)
    e_ev = atoms.get_potential_energy()
    assert abs(e_ev / Hartree - e_h) < 1e-7

    forces = atoms.get_forces()
    assert float(np.max(np.abs(forces - (-res["gradient"] * (Hartree / Bohr))))) < 1e-6

    hess_ase = atoms.calc.get_hessian()
    assert float(np.max(np.abs(hess_ase - hess * (Hartree / Bohr**2)))) < 1e-6

    freqs_ase = np.asarray(atoms.calc.get_frequencies())
    assert float(np.max(np.abs(freqs_ase - freqs))) < 1e-9  # cm^-1, unit independent

    # Laziness: an energy-only request must not compute forces.
    lazy = Atoms(numbers=numbers, positions=pos_ang)
    lazy.calc = GxTB(params=_PARAMS)
    lazy.get_potential_energy()
    assert "forces" not in lazy.calc.results


def test_python_api_td_and_polarizability():
    """TD excitations / polarizability: native vs ASE agreement, unit
    conventions, and the excited-state PES path (E0 + omega, analytic forces)."""
    if _skip_if_unavailable():
        return

    import numpy as np
    from ase import Atoms
    # The CALCULATOR's conversion pair, not `ase.units` (compliance audit
    #): the ASE side turns Angstrom into bohr with the crate's
    # CODATA 2018 constant, so `ase.units.Bohr` here would hand the native
    # side a geometry 6.41e-10 away from the one ASE computes at.
    from gxtb_rs import gxtb_native
    from gxtb_rs.gxtb_ase import Bohr, Hartree, GxTB

    numbers = np.array([8, 1, 1], dtype=np.int64)
    pos_ang = np.array(
        [[0.0, 0.0, 0.0], [0.7586, 0.0, 0.5043], [-0.7586, 0.0, 0.5043]]
    )
    pos_bohr = pos_ang / Bohr

    # Native TDA; a second call adds the analytic gradient of S1 (the gradient
    # path re-solves internally with tighter Davidson settings, so its
    # energies may differ from the plain solve within solver tolerance).
    td_plain = gxtb_native.excitations(numbers, pos_bohr, params=_PARAMS, n_states=3)
    td = gxtb_native.excitations(
        numbers, pos_bohr, params=_PARAMS, n_states=3, gradient_state=1
    )
    assert float(np.max(np.abs(td["energies"] - td_plain["energies"]))) < 1e-6
    assert td["energies"].shape == (3,)
    assert bool(np.all(td["energies"] > 0.0))
    assert bool(np.all(np.diff(td["energies"]) >= -1e-12))  # sorted ascending
    # energies_ev uses the crate's CODATA 2018 constant (ASE's Hartree is
    # CODATA 2014; they differ at ~2e-7 relative)
    assert float(np.max(np.abs(td["energies_ev"] - td["energies"] * 27.211386245988))) < 1e-9
    assert td["oscillator_strengths"].shape == (3,)
    assert bool(np.all(td["oscillator_strengths"] >= -1e-12))
    assert td["transition_dipoles"].shape == (3, 3)
    assert len(td["dominant"]) == 3 and len(td["dominant"][0]) >= 1
    grad = td["excited_gradient"]
    assert grad["excitation_gradient"].shape == (3, 3)
    assert grad["total_gradient"].shape == (3, 3)
    # translation sum rule on d(omega)/dR
    assert float(np.max(np.abs(grad["excitation_gradient"].sum(axis=0)))) < 1e-6

    # RPA <= TDA state by state; triplet oscillator strengths are
    # spin-forbidden (exact selection rule, unlike the S/T ordering which the
    # g-xTB kernel does not guarantee).
    td_rpa = gxtb_native.excitations(
        numbers, pos_bohr, params=_PARAMS, n_states=3, method="rpa"
    )
    assert bool(np.all(td_rpa["energies"] <= td_plain["energies"] + 1e-10))
    td_trip = gxtb_native.excitations(
        numbers, pos_bohr, params=_PARAMS, n_states=1, triplets=True
    )
    assert float(td_trip["energies"][0]) > 0.0
    assert float(np.max(np.abs(td_trip["oscillator_strengths"]))) < 1e-10  # spin-forbidden

    # Polarizability: symmetric, positive-definite, isotropic = tr/3.
    alpha = gxtb_native.polarizability(numbers, pos_bohr, params=_PARAMS)
    tensor = alpha["tensor"]
    assert tensor.shape == (3, 3)
    assert float(np.max(np.abs(tensor - tensor.T))) < 1e-8
    assert bool(np.all(np.linalg.eigvalsh(tensor) > 0.0))
    assert abs(alpha["isotropic"] - float(np.trace(tensor)) / 3.0) < 1e-12

    # ASE wrappers must agree with the native results (a calculation binds the
    # atoms to the calculator, so compute E0 first).
    atoms = Atoms(numbers=numbers, positions=pos_ang)
    atoms.calc = GxTB(params=_PARAMS)
    e0_ev = atoms.get_potential_energy()
    exc = atoms.calc.get_excitations(n_states=3)
    assert float(np.max(np.abs(np.asarray(exc["energies_ev"]) - td_plain["energies_ev"]))) < 1e-8
    tensor_ase = atoms.calc.get_polarizability()
    # The ASE polarizability is a polarizability VOLUME in angstrom^3 (0.5.1
    # unit boundary): alpha (bohr^3 in atomic units) times Bohr^3.
    assert float(np.max(np.abs(np.asarray(tensor_ase) - tensor * Bohr**3))) < 1e-10 * Bohr**3

    # Excited-state PES: energy = E0 + omega_1 (eV), forces from the analytic
    # total gradient.
    excited = Atoms(numbers=numbers, positions=pos_ang)
    excited.calc = GxTB(params=_PARAMS, excited_state=1)
    e1_ev = excited.get_potential_energy()
    # energy-only request -> plain TD solve (the forces request below re-solves
    # on the gradient path)
    assert abs(e1_ev - (e0_ev + float(td_plain["energies_ev"][0]))) < 1e-6
    forces = excited.get_forces()
    expected = -grad["total_gradient"] * (Hartree / Bohr)
    assert float(np.max(np.abs(forces - expected))) < 1e-6


def test_python_api_periodic():
    """Periodic API: native periodic_single_point (energy + analytic forces +
    k-point folding) and the ASE calculator's pbc dispatch (energy/forces/
    stress with unit conversions)."""
    if _skip_if_unavailable():
        return

    import numpy as np
    from ase import Atoms
    # The CALCULATOR's conversion pair, not `ase.units` (compliance audit
    #): the ASE side turns Angstrom into bohr with the crate's
    # CODATA 2018 constant, so `ase.units.Bohr` here would hand the native
    # side a geometry 6.41e-10 away from the one ASE computes at.
    from gxtb_rs import gxtb_native
    from gxtb_rs.gxtb_ase import Bohr, Hartree, GxTB

    # Water in a 10-bohr cubic cell — the crystal the Rust total-force FD gate
    # runs on (tests/pbc_forces_stress.rs).
    numbers = np.array([8, 1, 1], dtype=np.int64)
    pos_bohr = np.array(
        [
            [0.0, 0.0, -0.143225],
            [0.0, 1.489554, 1.136548],
            [0.0, -1.489554, 1.136548],
        ]
    )
    cell_bohr = np.eye(3) * 10.0

    native = gxtb_native.periodic_single_point(
        numbers, pos_bohr, cell_bohr, params=_PARAMS, forces=True
    )
    assert native["cells"] == 1
    assert abs(native["energy"] - native["energy_per_cell"]) < 1e-12
    assert native["forces"].shape == (3, 3)
    max_force = float(np.abs(native["forces"]).max())
    assert 1e-4 < max_force < 1.0
    # Charge conservation + translation invariance of the forces.
    assert abs(float(native["charges"].sum())) < 1e-8
    assert float(np.abs(native["forces"].sum(axis=0)).max()) < 1e-6

    # k-point folding: the Γ-centered [1,1,1] grid through the BvK supercell
    # engine must reproduce the plain Γ path exactly.
    gamma_grid = gxtb_native.periodic_single_point(
        numbers, pos_bohr, cell_bohr, params=_PARAMS, kpoints=(1, 1, 1)
    )
    assert abs(gamma_grid["energy"] - native["energy"]) < 1e-8

    # ASE dispatch on atoms.pbc: energies/forces in eV(/A) must match the
    # native atomic-units values after conversion; stress is the Voigt
    # 6-vector of the FD tensor.
    atoms = Atoms(
        numbers=numbers,
        positions=pos_bohr * Bohr,
        cell=np.eye(3) * 10.0 * Bohr,
        pbc=True,
    )
    atoms.calc = GxTB(params=_PARAMS)
    energy_ev = atoms.get_potential_energy()
    assert abs(energy_ev / Hartree - native["energy"]) < 1e-10
    forces_ase = atoms.get_forces() / (Hartree / Bohr)
    assert float(np.max(np.abs(forces_ase - native["forces"]))) < 1e-10
    stress = atoms.get_stress()
    assert stress.shape == (6,)
    assert float(np.abs(stress[:3]).max()) > 1e-8

    # Periodic Γ-BvK TD (velocity gauge): finite excitation energies; the
    # length gauge is zeroed under PBC; an efield is rejected.
    td = gxtb_native.excitations(numbers, pos_bohr, cell=cell_bohr, n_states=3, params=_PARAMS)
    assert td["energies"].shape == (3,)
    assert np.all(td["energies"] > 0.0)
    assert np.all(np.isfinite(td["energies"]))
    assert np.all(td["oscillator_strengths"] == 0.0)
    assert np.all(td["oscillator_strengths_velocity"] >= 0.0)
    # The excited-state gradient is the derivative of the excitation energy. The
    # extrapolated differences leave about 1e-8 Eh/bohr.
    import pytest

    def excited(y, **options):
        moved = pos_bohr.copy()
        moved[1, 1] += y
        return gxtb_native.excitations(
            numbers, moved, cell=cell_bohr, n_states=1, params=_PARAMS,
            scf_energy_tol=1e-11, scf_density_tol=1e-9, **options,
        )

    def central(step):
        return (excited(step)["energies"][0] - excited(-step)["energies"][0]) / (2 * step)

    gradient = excited(0.0, gradient_state=1)["excited_gradient"]["excitation_gradient"]
    numeric = (4 * central(1e-3) - central(2e-3)) / 3
    assert abs(numeric - gradient[1, 1]) < 1e-6
    # A finite field on a cell is a statement about the input (the periodic
    # field is a d/dk perturbation).
    with pytest.raises(ValueError, match="not part of the periodic SCF"):
        gxtb_native.excitations(
            numbers, pos_bohr, cell=cell_bohr, n_states=2, params=_PARAMS,
            efield=[0.0, 0.0, 1e-3],
        )


def test_python_api_vibrational_spectra():
    """IR/Raman: native dict shapes/units, frequency consistency with
    frequencies(), APT translation sum rule, exact depolarized limit, and the
    ASE wrapper."""
    if _skip_if_unavailable():
        return

    import numpy as np
    from ase import Atoms
    # The CALCULATOR's conversion pair, not `ase.units` (compliance audit
    #): the ASE side turns Angstrom into bohr with the crate's
    # CODATA 2018 constant, so `ase.units.Bohr` here would hand the native
    # side a geometry 6.41e-10 away from the one ASE computes at.
    from gxtb_rs import gxtb_native
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    numbers = np.array([8, 1, 1], dtype=np.int64)
    pos_ang = np.array(
        [[0.0, 0.0, 0.0], [0.7586, 0.0, 0.5043], [-0.7586, 0.0, 0.5043]]
    )
    pos_bohr = pos_ang / Bohr

    vib = gxtb_native.vibrational_spectra(
        numbers, pos_bohr, params=_PARAMS, ir=True, raman=True
    )
    n = 9
    assert vib["frequencies_cm"].shape == (n,)
    assert vib["modes"].shape == (n, n)
    assert vib["ir_intensities"].shape == (n,)
    assert vib["raman_activities"].shape == (n,)
    assert vib["raman_depolarization"].shape == (n,)
    assert vib["apt"].shape == (n, 3)
    assert vib["dalpha_dr"].shape == (n, 3, 3)
    assert vib["hessian"].shape == (n, n)
    assert bool(np.all(np.diff(vib["frequencies_cm"]) >= -1e-9))  # ascending
    assert bool(np.all(vib["ir_intensities"] >= -1e-9))
    assert bool(np.all(vib["raman_activities"] >= -1e-9))

    # Same Hessian engine => same frequencies as the dedicated call.
    freqs = gxtb_native.frequencies(numbers, pos_bohr, params=_PARAMS)
    assert float(np.max(np.abs(vib["frequencies_cm"] - freqs))) < 1e-6

    # APT translation sum rule (neutral molecule): the per-axis atom sums of
    # dmu/dR vanish.
    apt_atoms = vib["apt"].reshape(-1, 3, 3)  # (natoms, R axis, mu axis)
    assert float(np.max(np.abs(apt_atoms.sum(axis=0)))) < 1e-5

    # The antisymmetric stretch (top mode) sits at the exact depolarized
    # limit rho = 0.75.
    assert abs(float(vib["raman_depolarization"][-1]) - 0.75) < 1e-6

    # ASE wrapper returns the same dict (frequencies are unit independent).
    atoms = Atoms(numbers=numbers, positions=pos_ang)
    atoms.calc = GxTB(params=_PARAMS)
    vib_ase = atoms.calc.get_vibrational_spectra(atoms=atoms, ir=True, raman=False)
    assert float(np.max(np.abs(np.asarray(vib_ase["frequencies_cm"]) - freqs))) < 1e-6
    assert vib_ase["raman_activities"] is None


if __name__ == "__main__":
    test_python_api_units_and_laziness()
    test_python_api_td_and_polarizability()
    test_python_api_periodic()
    test_python_api_vibrational_spectra()
    print("OK")

