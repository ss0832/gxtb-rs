# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""design §11c (the surface-parity gate) (c): the three surfaces return the SAME numbers.

The surface-wiring backlog wired every feature to Python and ASE and checked a handful of them
numerically. This module closes the rest (surface completion): the Rust ``feature_registry`` is iterated, and every ``Wired`` feature
either has a parity assertion here or is listed in :data:`PARITY_EXEMPT` with a
concrete reason. :func:`test_every_wired_feature_is_claimed` fails if a new
feature appears in the registry and neither happens — so the coverage cannot
silently fall behind the registry the way the hand-kept name lists did.

"Parity" is native-vs-ASE at the same geometry, through
``conftest.assert_surface_parity``: components above a cancellation floor agree
to rtol 1e-10, components at the floor stay at the floor on both sides. Bit
equality is deliberately NOT the bar — several of these observables are finite
differences of a rayon-PARALLEL reduction, so symmetry-zero components differ
in their last bits (and in their sign) from run to run.

The ASE surface is in eV/Angstrom and the native one in Hartree/Bohr, so each
comparison also pins the CONVERSION: a factor that is right in the docstring
and wrong in the code shows up here as a clean 27.2x or 6.7x failure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from _ase_native import in_atomic_units  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.units import Hartree  # noqa: E402

# NOT `ase.units.Bohr` (a review). This module used to
# convert every fixture to bohr with ASE's constant and hand the BOHR arrays
# to the native side, so both surfaces saw one geometry and the crate's own
# Angstrom->bohr factor was never on the path. That made the gate blind to a
# real cross-surface disagreement: ASE ships an older CODATA, and the two
# constants differ by 6.41e-10 relative, which propagated to 4.13e-9 on beta.
# Importing the wrapper's constant means this gate now measures the number the
# CALCULATOR uses, and `test_the_two_surfaces_share_one_angstrom_constant`
# below pins it to the crate's.
from gxtb_rs.gxtb_ase import Bohr  # noqa: E402

import gxtb_rs  # noqa: E402
from gxtb_rs import gxtb_native  # noqa: E402
from gxtb_rs.gxtb_ase import GxTB  # noqa: E402

from conftest import assert_surface_parity, slow  # noqa: E402

# --------------------------------------------------------------------------
# The registry, and what "covered" means
# --------------------------------------------------------------------------


def registry():
    """The Rust feature registry, as rows."""
    return gxtb_rs.gxtb_rs.feature_registry()


def wired_ids():
    return {row["id"] for row in registry() if row["status"] == "wired"}


#: Wired features with no DEFAULT-budget parity assertion here, and why.
#: Every entry is a cost statement, not a capability gap: each is exercised by
#: an ``@slow`` test in this file or in the wiring suites, and runs under
#: ``GXTB_API_SLOW=1``.
PARITY_EXEMPT = {
    "anharmonic-intensities": (
        "one full ANALYTIC anharmonic force field (the --anharm cost, measured "
        "3001 s for tests/anharmonic_intensities.rs under load) plus the analytic "
        "APT and the (R,R,F) second dipole derivative. The two surfaces are the "
        "same one-line call into `anharmonic::intensities::anharmonic_intensities`, "
        "which is gated in Rust against closed forms (the double-harmonic limit, "
        "the forbidden bands, the vibrational_analysis cross-check); a parity run "
        "here would be an hour spent on `==`"
    ),
    "excited-optimization": (
        "a whole geometry optimization (one SCF + TD + Z-vector per function "
        "evaluation; measured 214 steps on H2 through the CLI). Both surfaces call "
        "`response::excited_optimize::optimize_excited_state` with no numerical work "
        "of their own, and the optimizer's own convergence is what a parity run "
        "would re-measure"
    ),
    "franck-condon": (
        "two Hessians, one of them the analytic EXCITED-state Hessian. The factors "
        "themselves are gated in Rust against CLOSED FORMS (tests/vibronic.rs: the "
        "Poisson limit to 1.2e-13 over 395 lines, the squeezed-vacuum closed form to "
        "12 digits, a state against itself, and the sum rule's monotone convergence), "
        "which is a stronger statement than native-vs-ASE equality of the same call"
    ),
    "toec": "73 stress SCFs (~3 min); parity asserted by test_toec_parity @slow",
    "foec": "244 stress SCFs (~10 min); parity asserted by test_foec_parity @slow",
    "quartic-fc": (
        "73 displaced supercell Hessians on a two-atom cell (~1 h); the tensor is "
        "gated in Rust (`phonon::quartic`), and the two surfaces are the same "
        "one-line call — a parity run here would be an hour spent on `==`"
    ),
    "cubic-fc": (
        "6N displaced supercell Hessians; parity asserted by "
        "test_cubic_force_constants_parity @slow"
    ),
    "gruneisen": (
        "three volume-scaled phonon calculations (~5 min); parity asserted by "
        "test_gruneisen_parity @slow"
    ),
    "cli": (
        "an argv/exit-code entry point, not a number: it has no ASE surface to "
        "compare against, and its output is pinned by tests/cli_golden.rs"
    ),
    #: the multi-minute periodic rows the merged trunk carried
    # without a claim. Each has a parity test below under @slow.
    "toec-analytic": (
        "six strain CPHF legs plus the 2n+1 third-order strain assembly over the 56 "
        "Voigt triples on a BvK torus (minutes on the helium box); parity asserted "
        "by test_toec_analytic_parity @slow"
    ),
    "christoffel": (
        "one full elastic tensor (six strain CPHF solves) before the Christoffel "
        "eigenproblem on a direction grid; parity asserted by "
        "test_christoffel_parity @slow"
    ),
    "crystal-ir": (
        "one analytic supercell Hessian plus the Born charges and the spectrum on a "
        "frequency grid; parity asserted by test_crystal_ir_parity @slow"
    ),
    "electron-phonon": (
        "a smeared metallic ground state, a supercell Hessian and g_mn(k,q) over "
        "a q mesh with a smearing ladder (minutes); parity asserted by "
        "test_electron_phonon_parity @slow"
    ),
    "electrostriction": (
        "twelve strained dielectric-tensor solves (a labelled finite difference of "
        "eps_inf); parity asserted by test_electrostriction_parity @slow"
    ),
    "piezo-higher": (
        "a nested strain difference of the piezoelectric tensor (dozens of strained "
        "cells, each with its own Berry phase); parity asserted by "
        "test_piezo_higher_parity @slow"
    ),
    "quasi-harmonic": (
        "one analytic supercell Hessian PER SAMPLED VOLUME (five volumes) before the "
        "equation-of-state fits; parity asserted by test_quasi_harmonic_parity @slow"
    ),
    "hyper-raman": (
        "27 field-index orders assembled in their OWN slot order per requested "
        "coordinate (nothing is symmetrized, so the Kleinman asymmetry can be "
        "MEASURED) — 302 s PER SURFACE on the cheapest admissible fixture "
        "(742 s for the whole test), against 3072 s for water's 27 quadruples "
        "in the wave-25 gate; parity asserted by "
        "test_hyper_raman_parity @slow on HeH+. A homonuclear "
        "diatomic would be cheaper and is inadmissible: on a centrosymmetric "
        "molecule inversion symmetry forces dbeta/dR to vanish IDENTICALLY "
        "(beta is odd, so the two atomic derivatives are equal, and "
        "translational invariance makes their sum zero), and a parity test on "
        "two zeros proves nothing"
    ),
}


def test_every_wired_feature_is_claimed():
    """Every Wired feature has a parity assertion or a stated exemption."""
    covered = set(PARITY_COVERED)
    exempt = set(PARITY_EXEMPT)
    wired = wired_ids()
    assert not (covered & exempt), f"claimed both ways: {covered & exempt}"
    missing = wired - covered - exempt
    assert not missing, (
        f"these Wired features have no surface-parity assertion and no stated "
        f"exemption: {sorted(missing)}"
    )
    stale = (covered | exempt) - wired
    assert not stale, f"parity coverage claims features the registry does not have: {sorted(stale)}"
    for feature_id, reason in PARITY_EXEMPT.items():
        assert len(reason) > 30, f"{feature_id}: state the cost, not a placeholder"


def test_registered_bindings_resolve_at_runtime():
    for row in registry():
        if row["status"] != "wired":
            continue
        native, ase_name = row["python_name"], row["ase_name"]
        if native:
            assert callable(getattr(gxtb_rs.gxtb_rs, native, None)), (row["id"], native)
        if ase_name:
            assert (
                callable(getattr(GxTB, ase_name, None)) or ase_name in GxTB.implemented_properties
            ), (row["id"], ase_name)


# --------------------------------------------------------------------------
# Fixtures (ASE side; the native side comes from conftest, same geometries)
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def water_atoms():
    return Atoms(
        "OH2",
        positions=[
            [0.000000, 0.000000, 0.117300],
            [0.000000, 0.757200, -0.469200],
            [0.000000, -0.757200, -0.469200],
        ],
    )


@pytest.fixture(scope="module")
def hooh_atoms():
    """H2O2 at a 90 degree HOOH dihedral -- the smallest CHIRAL closed shell.

    Water is achiral, so every rotatory strength on it is an exact symmetry
    zero and a parity assertion over those zeros would be vacuous. This is the
    same geometry (in BOHR, converted here) that ``tests/td_ecd.rs`` and
    ``magnetic::ecd``'s unit tests gate the physics on.
    """
    return Atoms(
        "O2H2",
        positions=np.array(
            [
                [0.000000, 0.000000, 1.393673],
                [0.000000, 0.000000, -1.393673],
                [1.767968, 0.000000, 1.705407],
                [0.000000, 1.767968, -1.705407],
            ]
        )
        * Bohr,
    )


@pytest.fixture(scope="module")
def methyl_atoms():
    return Atoms(
        "CH3",
        positions=[
            [0.000000, 0.000000, 0.000000],
            [1.079000, 0.000000, 0.000000],
            [-0.539500, 0.934440, 0.000000],
            [-0.539500, -0.934440, 0.000000],
        ],
    )


@pytest.fixture(scope="module")
def helium_atoms():
    return Atoms("He", positions=[[0.10, 0.0, 0.0]], cell=[3.0, 3.1, 3.2], pbc=True)


@pytest.fixture(scope="module")
def hydrogen_atoms():
    return Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.90]],
        cell=[3.2, 3.2, 3.2],
        pbc=True,
    )


@pytest.fixture(scope="module")
def water_slab_atoms():
    """A water monolayer, periodic in x/y with the vacuum along z.

    The molecule lies IN the xy-plane, so the slab normal is a mirror plane
    of it and the cell dipole along the normal vanishes by symmetry. The 10x10 bohr
    in-plane cell and 24 bohr of vacuum put the replica-interaction bound at
    3.2e-7 Eh per cell, under the 1e-6 default tolerance, while the z images
    the mask removes are still worth ~3e-6 Eh -- so the slab both passes the
    gate and demonstrably changes the physics (asserted below).
    """
    return Atoms(
        "OH2",
        positions=np.array(
            [
                [0.000000, -0.143225, 0.0],
                [1.489554, 1.136548, 0.0],
                [-1.489554, 1.136548, 0.0],
            ]
        )
        * Bohr,
        cell=np.diag([10.0, 10.0, 24.0]) * Bohr,
        pbc=[True, True, False],
    )


@pytest.fixture(scope="module")
def dihydrogen_atoms():
    """H2 — the molecular analytic-response fixture (see conftest.dihydrogen)."""
    return Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])


@pytest.fixture(scope="module")
def helium_hydride_atoms():
    """HeH+ — the hyper-Raman fixture. USE `GxTB(charge=1)` with it.

    Heteronuclear (dbeta/dR vanishes identically on a centrosymmetric
    molecule) and the cheapest such closed-shell diatomic: see
    ``conftest.helium_hydride_cation`` for the measured costs of the
    alternatives.
    """
    return Atoms("HeH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.77]])


@pytest.fixture(scope="module")
def water_cell_atoms():
    """The 10-bohr water cube of ``tests/dc_periodic.rs`` — ONE DC subsystem."""
    return Atoms(
        "OH2",
        positions=np.array(
            [
                [0.000000, 0.000000, -0.143225],
                [0.000000, 1.489554, 1.136548],
                [0.000000, -1.489554, 1.136548],
            ]
        )
        * Bohr,
        cell=np.eye(3) * 10.0 * Bohr,
        pbc=True,
    )


def test_the_two_surfaces_share_one_angstrom_constant():
    """ONE Angstrom->bohr factor, and it is the crate's (design §11c (the surface-parity gate) (c)).

    This is the gate the rest of this module cannot be: every parity test here
    pre-converts its fixture to bohr and hands the SAME bohr array to both
    surfaces, so none of them can see a disagreement about what an Angstrom
    is. A gate that pre-converts the quantity under test cannot fail on the
    thing it names.

    Measured before the fix: `1 / ase.units.Bohr` =
    1.8897261258369282 against the crate's 1.8897261246257702, 6.41e-10
    relative. Typing the same Angstrom numbers into `gxtb-rs --angstrom` and
    into `GxTB()` therefore reached the SCF as different geometries -- 1.12e-13
    relative on the energy of water, and **4.13e-9 on beta** (a 6.4x
    amplification; design §739 records ~5000x on another fixture, where a third
    derivative turned a 4e-10 geometry shift into a visible sixth-digit
    mismatch).

    BIT equality, not a tolerance: these are the same `f64` or they are two
    constants again, and two constants is the defect.
    """
    import gxtb_rs
    from gxtb_rs import gxtb_ase

    native = float(gxtb_rs.BOHR_PER_ANGSTROM)
    assert native == 1.889_726_124_625_770_2, (
        f"the crate's BOHR_PER_ANGSTROM moved to {native!r}; every stored "
        "reference geometry in the suite moves with it, so this is a "
        "deliberate change (state the CODATA year at molecule::BOHR_PER_ANGSTROM)"
    )
    assert gxtb_ase.BOHR_PER_ANGSTROM == native, (
        "the ASE wrapper has its own Angstrom->bohr factor again "
        f"({gxtb_ase.BOHR_PER_ANGSTROM!r} vs the crate's {native!r})"
    )
    # `gxtb_ase.Bohr` is DERIVED from `gxtb_ase.BOHR_PER_ANGSTROM`, so the
    # obvious `gxtb_ase.Bohr == 1 / native` is implied by the assertion above
    # and would be a check that cannot fail. The falsifier is the other
    # direction: the wrapper must NOT be back on ASE's constant.
    from ase.units import Bohr as ase_bohr

    assert gxtb_ase.Bohr != ase_bohr, (
        "the ASE wrapper is converting with `ase.units.Bohr` again "
        f"({ase_bohr!r}). That is a different CODATA from the crate's "
        f"{native!r}, and the difference is a different GEOMETRY, not a "
        "rounding preference"
    )
    # And pin the size of the difference that makes this worth a gate, so the
    # day ASE adopts CODATA 2018 this test says so instead of silently
    # passing on `!=` being false.
    drift = abs((1.0 / ase_bohr) - native) / native
    assert drift == pytest.approx(6.409e-10, rel=1e-3), (
        f"the ASE-vs-crate constant drift moved to {drift:.4e} (was 6.409e-10 "
        "on). If ASE has adopted CODATA 2018 the two are now the "
        "same number and the `!=` assertion above is no longer meaningful — "
        "re-derive this gate rather than relaxing it"
    )


def _molecular(atoms):
    return atoms.get_atomic_numbers(), atoms.get_positions() / Bohr


def _periodic(atoms):
    return (
        atoms.get_atomic_numbers(),
        atoms.get_positions() / Bohr,
        atoms.get_cell()[:] / Bohr,
    )


# --------------------------------------------------------------------------
# Single point: energy, free energy, gradient, charges, dipole, orbitals
# --------------------------------------------------------------------------


def test_single_point_parity(water_atoms):
    """energy / free-energy / gradient / charges / dipole, in one SCF each side."""
    atoms = water_atoms.copy()
    atoms.calc = GxTB()
    numbers, positions = _molecular(atoms)
    native = gxtb_native.single_point(numbers, positions, gradient=True)

    assert_surface_parity(
        [atoms.get_potential_energy()], [native["energy"] * Hartree]
    )
    assert_surface_parity(
        [atoms.get_potential_energy(force_consistent=True)],
        [native["free_energy"] * Hartree],
    )
    assert_surface_parity(
        atoms.get_forces(),
        -np.asarray(native["gradient"], dtype=float) * (Hartree / Bohr),
    )
    assert_surface_parity(atoms.get_charges(), np.asarray(native["charges"]))
    assert_surface_parity(
        atoms.get_dipole_moment(), np.asarray(native["dipole"]) * Bohr
    )


def test_orbitals_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    ase_orbitals = calc.get_orbitals(atoms)["restricted"]
    numbers, positions = _molecular(atoms)
    native = gxtb_native.single_point(numbers, positions, orbitals=True)
    native_orbitals = native["orbitals"]["restricted"]
    assert_surface_parity(
        ase_orbitals["energies"],
        np.asarray(native_orbitals["energies"], dtype=float) * Hartree,
    )
    # The coefficients are dimensionless and must NOT pick up a conversion.
    assert_surface_parity(
        ase_orbitals["coefficients"], native_orbitals["coefficients"]
    )


def test_orbital_occupations_are_the_runs_own_filling(water_atoms, tmp_path):
    """At a finite ``etemp`` the occupations are FRACTIONAL, and are the CLI's.

    This is the three-surface break a compliance review was fixing.
    ``ElectronicState::orbital_analysis()`` fills an AUFBAU column whatever the
    electronic temperature: on a Fermi-smeared run that column carries the
    right electron count (to ~1e-14, which is why no count check caught it)
    while describing a DIFFERENT density than the one the SCF converged. The
    CLI had already moved to ``orbital_report_for_run`` — which refills at the
    run's own kt — and ``gxtb_rs.calculate(orbitals=True)`` had not, so Python
    and ASE returned integer occupations for a run the CLI reported as smeared.

    Two assertions, and BOTH are needed. The fractional check is the
    non-vacuity half: without it the parity below would pass on two surfaces
    that agree on the same integer column. The CLI comparison is the parity
    half: 20000 K is hot enough that HOMO/LUMO are visibly partly filled.
    """
    numbers, positions = _molecular(water_atoms.copy())
    etemp = 20000.0

    native = gxtb_native.single_point(
        numbers, positions, orbitals=True, etemp=etemp
    )
    occupations = np.asarray(
        native["orbitals"]["restricted"]["occupations"], dtype=float
    )
    # NON-VACUITY: a run that fell back to aufbau has every entry at exactly
    # 2.0 or 0.0, so this is the assertion that distinguishes the two routes.
    fractional = occupations[(occupations > 1.0e-6) & (occupations < 2.0 - 1.0e-6)]
    assert fractional.size >= 1, (
        f"no fractional occupation at etemp={etemp} K: {occupations!r} — the "
        "orbitals came back on the aufbau route, not the run's own filling"
    )
    assert np.isclose(occupations.sum(), 8.0, atol=1.0e-9), (
        f"the smeared column lost electrons: {occupations.sum()!r}"
    )

    # The CLI, through the SAME console entry point pip installs.
    #
    # BOHR, at `repr` precision, and `--bohr`: the native call takes the f64
    # positions directly, so anything that round-trips them through a rounded
    # Angstrom decimal makes the CLI solve a SLIGHTLY different geometry and
    # the comparison below measures that instead of the wiring. `float.hex()`
    # would be exact too but is not xyz; 17 significant digits round-trip an
    # IEEE double exactly.
    geometry = tmp_path / "water.xyz"
    bohr = np.asarray(positions, dtype=float)
    geometry.write_text(
        "3\nwater\n"
        + "".join(
            # float(), not the numpy scalar: numpy 2's repr is
            # `np.float64(1.5)`, which is not a coordinate.
            f"{symbol} {float(row[0])!r} {float(row[1])!r} {float(row[2])!r}\n"
            for symbol, row in zip(("O", "H", "H"), bohr)
        ),
        encoding="utf-8",
    )
    exported = tmp_path / "orbitals.json"
    from gxtb_rs._paramdir import parameter_directory

    code = gxtb_rs.cli_main(
        [
            str(geometry),
            "--bohr",
            "--params",
            parameter_directory(None),
            "--etemp",
            str(etemp),
            "--orbitals",
            "--orbitals-save",
            str(exported),
        ]
    )
    assert code == 0, f"the CLI exited {code}"

    import json

    cli = json.loads(exported.read_text(encoding="utf-8"))
    cli_occupations = np.asarray(
        _cli_restricted_occupations(cli), dtype=float
    )
    assert cli_occupations.shape == occupations.shape, (
        f"CLI wrote {cli_occupations.shape} occupations, native returned "
        f"{occupations.shape}"
    )
    assert_surface_parity(cli_occupations, occupations)

    # And ASE, which reaches the same route through `single_point`.
    calc = GxTB(etemp=etemp)
    ase_occupations = np.asarray(
        calc.get_orbitals(water_atoms.copy())["restricted"]["occupations"],
        dtype=float,
    )
    assert_surface_parity(ase_occupations, occupations)


def _cli_restricted_occupations(payload):
    """The restricted occupation column of an `--orbitals-save` JSON payload.

    The writer's key layout is not part of this test's subject, so find the
    column rather than hard-coding a path: any nested `occupations` list under
    a `restricted` object (or at the top level, for a single-channel file).
    """
    stack = [payload]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if "restricted" in node and isinstance(node["restricted"], dict):
                restricted = node["restricted"]
                if "occupations" in restricted:
                    return restricted["occupations"]
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    raise AssertionError(
        "the --orbitals-save payload has no restricted/occupations column"
    )


# --------------------------------------------------------------------------
# Periodic single point: energy and stress
# --------------------------------------------------------------------------


def test_periodic_energy_and_stress_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    atoms.calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    native = gxtb_native.periodic_single_point(
        numbers, positions, cell, forces=True, stress=True
    )
    assert_surface_parity(
        [atoms.get_potential_energy()], [native["energy_per_cell"] * Hartree]
    )
    assert_surface_parity(
        atoms.get_forces(),
        np.asarray(native["forces"], dtype=float)[: len(atoms)] * (Hartree / Bohr),
    )
    sigma = np.asarray(native["stress"], dtype=float) * (Hartree / Bohr**3)
    voigt = np.array(
        [sigma[0, 0], sigma[1, 1], sigma[2, 2], sigma[1, 2], sigma[0, 2], sigma[0, 1]]
    )
    assert_surface_parity(atoms.get_stress(), voigt)


def test_reduced_periodicity_parity(water_slab_atoms):
    """Mixed ``atoms.pbc`` reaches the native per-axis mask on both surfaces.

    Three claims, in order:

    1. **Parity.** ASE (which reads ``atoms.pbc``) and the native call (which
       takes ``pbc=`` explicitly) return the same slab energy and forces.
    2. **Non-vacuity.** The SAME cell declared ``T T T`` is a stack of
       monolayers 24 bohr apart, and its energy differs by ~3e-6 Eh -- so the
       mask is not decorative, it removes real interactions.
    3. **The refusals are reachable from Python**, not just from Rust: a
       charged slab (before the SCF) raises instead of returning a plausible
       number, and a DERIVED periodic helper refuses a mixed mask rather than
       silently computing the vacuum-padded bulk.
    """
    atoms = water_slab_atoms.copy()
    atoms.calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    native = gxtb_native.periodic_single_point(
        numbers, positions, cell, forces=True, pbc=[True, True, False]
    )
    assert list(native["pbc"]) == [True, True, False]
    assert_surface_parity(
        [atoms.get_potential_energy()], [native["energy_per_cell"] * Hartree]
    )
    assert_surface_parity(
        atoms.get_forces(),
        np.asarray(native["forces"], dtype=float)[: len(atoms)] * (Hartree / Bohr),
    )

    # (2) the mask changes the physics.
    bulk = gxtb_native.periodic_single_point(numbers, positions, cell)
    assert list(bulk["pbc"]) == [True, True, True]
    delta = abs(bulk["energy_per_cell"] - native["energy_per_cell"])
    print(f"T T T vs T T F at 24 bohr of vacuum: dE = {delta:.3e} Eh per cell")
    assert delta > 1.0e-7, (
        f"the periodicity mask did not change the energy (dE = {delta:.3e} Eh): "
        "the z images it removes must have been interacting"
    )

    # (3a) a charged slab: refused before the SCF.
    with pytest.raises(Exception, match="charged"):
        gxtb_native.periodic_single_point(
            numbers, positions, cell, charge=1, pbc=[True, True, False]
        )
    # (3b) a DERIVED periodic helper refuses the mixed mask.
    with pytest.raises(NotImplementedError, match="all True"):
        GxTB().get_elastic_constants(water_slab_atoms)


# --------------------------------------------------------------------------
# Second derivatives and spectra
# --------------------------------------------------------------------------


def test_polar_slab_parity(water_slab_atoms):
    """A slab with a dipole across it, from both surfaces.

    Neither the energy nor the step of the potential depends on the vacuum;
    the step changes sign with the slab and is zero for the flat layer.
    """
    flat = water_slab_atoms
    numbers, positions, cell = _periodic(flat)
    polar = positions[:, [0, 2, 1]]
    mask = [True, True, False]
    results = []
    for height, side in ((24.0, 1.0), (40.0, 1.0), (40.0, -1.0)):
        rows = np.array(cell, dtype=float)
        rows[2] = [0.0, 0.0, height]
        results.append(
            gxtb_native.periodic_single_point(
                numbers, polar * [1.0, side, side], rows, forces=True, pbc=mask
            )
        )
    thin, thick, turned = results
    assert abs(thin["energy"] - thick["energy"]) < 2.0e-7
    assert abs(turned["energy"] - thick["energy"]) < 1.0e-9
    assert abs(thick["vacuum_potential_step"]) > 1.0e-2
    assert abs(thin["vacuum_potential_step"] - thick["vacuum_potential_step"]) < 1.0e-6
    assert abs(turned["vacuum_potential_step"] + thick["vacuum_potential_step"]) < 1.0e-8

    atoms = Atoms(
        numbers=numbers,
        positions=polar * Bohr,
        cell=np.diag([cell[0][0], cell[1][1], 40.0]) * Bohr,
        pbc=mask,
    )
    atoms.calc = GxTB()
    assert_surface_parity([atoms.get_potential_energy()], [thick["energy"] * Hartree])
    assert_surface_parity(
        atoms.get_forces(), np.asarray(thick["forces"]) * (Hartree / Bohr)
    )
    assert_surface_parity(
        [atoms.calc.vacuum_potential_step], [thick["vacuum_potential_step"] * Hartree]
    )

    level = gxtb_native.periodic_single_point(numbers, positions, cell, pbc=mask)
    assert abs(level["vacuum_potential_step"]) < 1.0e-9
    bulk = gxtb_native.periodic_single_point(numbers, positions, cell)
    assert bulk["vacuum_potential_step"] is None


def test_hessian_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    native = np.asarray(gxtb_native.hessian(numbers, positions), dtype=float)
    assert_surface_parity(calc.get_hessian(atoms), native * (Hartree / Bohr**2))


def test_nn_hessian_surface_parity(water_atoms):
    from pathlib import Path

    model = Path(__file__).resolve().parents[2] / "tests/fixtures/nn/mace-v003.gxnn"
    numbers, positions = _molecular(water_atoms)
    native = gxtb_native.hessian_report(numbers, positions, nn_model=str(model))
    ase_result = GxTB(nn_model=str(model)).get_hessian_report(water_atoms)
    bare = gxtb_native.hessian_report(numbers, positions)
    assert native["converged"] and ase_result["converged"]
    assert native["provenance"] == ase_result["provenance"] == "Analytic"
    analytical = np.asarray(native["hessian"])
    assert np.max(np.abs(analytical - np.asarray(bare["hessian"]))) > 1e-8
    assert_surface_parity(ase_result["hessian"], analytical * (Hartree / Bohr**2))


def test_nn_spectra_surface_parity(water_atoms):
    from pathlib import Path

    model = str(Path(__file__).resolve().parents[2] / "tests/fixtures/nn/mace-v003.gxnn")
    numbers, positions = _molecular(water_atoms)
    native = gxtb_native.vibrational_spectra(numbers, positions, raman=True, nn_model=model)
    ase_result = GxTB(nn_model=model).get_vibrational_spectra(water_atoms, raman=True)
    bare = gxtb_native.vibrational_spectra(numbers, positions, raman=True)
    for key in ("frequencies_cm", "ir_intensities", "raman_activities"):
        values = np.asarray(native[key], dtype=float)
        assert np.all(np.isfinite(values[-3:])), key
        assert np.max(np.abs(values - np.asarray(bare[key], dtype=float))[-3:]) > 1e-6, key
        assert_surface_parity(ase_result[key], values, floor=1.0)


def test_frequencies_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    native = gxtb_native.frequencies(numbers, positions)
    # cm^-1 is unit-system independent, so no conversion may creep in here;
    # the six translation/rotation rows are exact zeros on both surfaces
    # (Eckart projection), so the floor only covers the genuine modes.
    assert_surface_parity(calc.get_frequencies(atoms), native, floor=1.0)


@slow
@pytest.mark.parametrize("mask", [[True, True, True], [True, True, False], [True, False, False]])
def test_periodic_hessian_parity(mask):
    lengths = np.where(mask, [3.5, 3.6, 3.7], [12.0, 12.0, 12.0])
    atoms = Atoms("H2", [[0., 0., 0.], [0.2, 0.1, 0.88]], cell=lengths, pbc=mask)
    numbers, positions, cell = _periodic(atoms)
    masses = np.array([1.008, 2.016])
    atoms.set_masses(masses)
    calc = GxTB()
    matrix = gxtb_native.hessian(numbers, positions, cell=cell, pbc=mask)
    assert_surface_parity(calc.get_hessian(atoms), matrix * (Hartree / Bohr**2))
    # Force differences test the native periodic force constants independently.
    step = 2e-4
    for j in range(3):
        delta = np.zeros_like(positions)
        delta[0, j] = step
        grad = [
            -np.asarray(gxtb_native.periodic_single_point(
                numbers, positions + sign * delta, cell, pbc=mask, forces=True
            )["forces"]).ravel() for sign in [1, -1]
        ]
        np.testing.assert_allclose(matrix[:, j], (grad[0] - grad[1]) / (2 * step), atol=3e-5, rtol=2e-3)
    # The q=0 periodic Eckart subspace contains three translations.
    sqrt_mass = np.repeat(np.sqrt(masses), 3)
    translations = np.tile(np.eye(3), (2, 1)) * sqrt_mass[:, None]
    basis = np.linalg.qr(translations, mode="complete")[0][:, 3:]
    weighted = matrix / sqrt_mass[:, None] / sqrt_mass
    eig = np.linalg.eigvalsh(basis.T @ weighted @ basis)
    expected = np.sort(np.r_[np.zeros(3), np.sign(eig) * np.sqrt(np.abs(eig)) * 5140.4871])
    actual = calc.get_frequencies(atoms)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-8)
    np.testing.assert_allclose(gxtb_native.frequencies(numbers, positions, cell=cell, pbc=mask, masses=masses), expected, atol=1e-6, rtol=1e-8)
    if not all(mask):
        # The charged-slab/chain gate is an independent observer of the mask.
        with pytest.raises((ValueError, NotImplementedError), match="charged|charge"):
            GxTB(charge=1, uhf=1).get_hessian(atoms)


def test_isotope_input_domains_and_partial_mask_without_a_cell():
    atoms = Atoms("H2", [[0., 0., 0.], [0., 0., 0.74]])
    numbers = atoms.get_atomic_numbers()
    positions = atoms.get_positions() / Bohr
    for masses in ([1.0], [1.0, 0.0], [1.0, -1.0], [1.0, np.nan], [1.0, np.inf]):
        with pytest.raises(ValueError, match="mass"):
            gxtb_native.frequencies(numbers, positions, masses=masses)
    with pytest.raises(ValueError, match="require cell vectors"):
        gxtb_native.hessian(numbers, positions, pbc=(True, False, False))
    atoms.set_masses([1.008, 2.016])
    with pytest.raises(NotImplementedError, match="get_vcd.*isotope"):
        GxTB().get_vcd(atoms)


@slow
def test_isotope_frequencies_and_spectroscopic_normalization():
    atoms = Atoms("H2", [[0., 0., 0.], [0., 0., 0.74]])
    calc = GxTB()
    stretch = []
    for masses in [[1.008, 1.008], [2.016, 2.016], [1.008, 2.016]]:
        atoms.set_masses(masses)
        frequencies = np.asarray(calc.get_frequencies(atoms))
        assert len(frequencies) == 6 and np.count_nonzero(frequencies == 0.0) == 5
        stretch.append(frequencies[-1])
    np.testing.assert_allclose(np.array(stretch) / stretch[0], [1, 1 / np.sqrt(2), np.sqrt(0.75)], rtol=1e-9)

    # A heteronuclear bond supplies nonzero IR and Raman observables.
    hf = Atoms("HF", [[0., 0., 0.], [0., 0., 0.92]])
    for m1 in [1.008, 2.016]:
        m2 = 18.998403163
        hf.set_masses([m1, m2])
        with pytest.warns(UserWarning, match=r"APT U\^\(R\) columns"):
            report = calc.get_vibrational_spectra(hf, ir=True, raman=True)
        # Opposite displacements preserve the centre of mass; their mass
        # metric has unit norm. These coefficients do not use the eigensolver.
        q = np.zeros(6)
        q[2] = -np.sqrt(m2 / ((m1 + m2) * m1))
        q[5] = np.sqrt(m1 / ((m1 + m2) * m2))
        mu_q = q @ np.asarray(report["apt"])
        alpha_q = np.tensordot(q, report["dalpha_dr"], axes=1)
        average = np.trace(alpha_q) / 3
        traceless = 0.5 * (alpha_q + alpha_q.T) - average * np.eye(3)
        ir = 974.8802 * (mu_q @ mu_q)
        raman = Bohr**4 * (45 * average**2 + 10.5 * np.sum(traceless**2))
        assert ir > 1e-4 and raman > 1e-4
        assert report["ir_intensities"][-1] == pytest.approx(ir, rel=2e-7)
        assert report["raman_activities"][-1] == pytest.approx(raman, rel=2e-7)
        assert np.count_nonzero(report["frequencies_cm"] == 0) == 5


def test_hessian_report_parity(water_atoms):
    """`hessian-report` / `frequencies-report`: the REPORTED siblings.

    Same matrix and same spectrum as the bare-array entries, plus the design §2.2
    verdict -- so the parity assertion has two halves: the numbers agree across
    surfaces (`hessian` in eV/Angstrom**2 on the ASE side) and the verdict is
    the same object on both.
    """
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)

    native = gxtb_native.hessian_report(numbers, positions)
    ase_report = calc.get_hessian_report(atoms)
    assert_surface_parity(
        ase_report["hessian"],
        np.asarray(native["hessian"], dtype=float) * (Hartree / Bohr**2),
    )
    # The bare-array entry must still agree with its own reported sibling: they
    # are one computation, and a divergence would mean the ASE getter and the
    # published `gxtb_native.hessian` had drifted apart.
    assert_surface_parity(
        np.asarray(gxtb_native.hessian(numbers, positions), dtype=float),
        np.asarray(native["hessian"], dtype=float),
    )
    for key in ("converged", "provenance"):
        assert ase_report[key] == native[key], key
    assert ase_report["converged"] is True
    assert ase_report["antisymmetry"] == native["antisymmetry"] * (Hartree / Bohr**2)

    native_freq = gxtb_native.frequencies_report(numbers, positions)
    ase_freq = calc.get_frequencies_report(atoms)
    assert_surface_parity(
        ase_freq["frequencies_cm"], native_freq["frequencies_cm"], floor=1.0
    )
    assert ase_freq["converged"] is native_freq["converged"] is True


def test_response_solver_control_parity(water_atoms):
    """The six design §2.2 solver controls: constructor option == native keyword.

    One test for all six ids. The ASE side sets them on the CONSTRUCTOR and the
    native side passes them as keywords; the tensors must be bit-identical,
    which is only possible if the constructor value really reached the solver.

    NON-VACUITY: the same call WITHOUT the controls must give a different
    tensor, or both sides would be running the default solve and the equality
    would prove nothing.
    """
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    # `tolerance` 1e-2 (not something tighter): on this fixture the CG residual
    # falls 1.93e-1 -> 5.71e-3 -> 2.23e-16, so only a threshold above 5.71e-3
    # stops it at a DIFFERENT iterate and makes the non-vacuity leg below
    # bite. `accept_residual` has to be raised with it -- an acceptance tighter
    # than the tolerance is refused by `ResponseSolverConfig::validate`.
    controls = dict(
        response_max_iterations=400,
        response_tolerance=1.0e-2,
        response_accept_residual=1.0e-1,
        response_divergence_factor=1.0e5,
        response_min_denominator=1.0e-4,
        response_preconditioner_floor=1.0e-9,
    )
    native = gxtb_native.polarizability(numbers, positions, **controls)
    ase_tensor = GxTB(**controls).get_polarizability(atoms)
    np.testing.assert_array_equal(
        np.asarray(ase_tensor, dtype=float),
        np.asarray(native["tensor"], dtype=float) * Bohr**3,
    )
    default = gxtb_native.polarizability(numbers, positions)
    assert not np.array_equal(
        np.asarray(native["tensor"], dtype=float),
        np.asarray(default["tensor"], dtype=float),
    ), (
        "the loosened solve reproduced the default tensor bit for bit, so the "
        "controls are not reaching the solver and this parity check is vacuous"
    )


def test_vibrational_spectra_parity(water_atoms):
    """ir-raman AND analytic-raman: both tensors, both surfaces."""
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    cached_apt = r"^ir: APT U\^\(R\) columns .* 9 reused .* 0 solved"
    with pytest.warns(UserWarning, match=cached_apt):
        ase_result = calc.get_vibrational_spectra(atoms, ir=True, raman=True)
    with pytest.warns(UserWarning, match=cached_apt):
        native = gxtb_native.vibrational_spectra(numbers, positions, ir=True, raman=True)
    assert_surface_parity(
        ase_result["frequencies_cm"], native["frequencies_cm"], floor=1.0
    )
    assert_surface_parity(ase_result["ir_intensities"], native["ir_intensities"])
    assert_surface_parity(ase_result["raman_activities"], native["raman_activities"])
    # dalpha/dR is what the 2n+1 assembly analytic route produces; it is the tensor a
    # fallback to the displaced route would perturb.
    assert_surface_parity(ase_result["dalpha_dr"], np.asarray(native["dalpha_dr"]) * Bohr**2)
    # The route taken must be VISIBLE: closed shell, zero field, no NN model,
    # no solvent is the analytic path, which states nothing about a fallback.
    assert not any("fall" in line.lower() for line in ase_result["warnings"]), (
        f"unexpected fallback on the analytic Raman path: {ase_result['warnings']}"
    )


def test_polarizability_parity(water_atoms):
    atoms = water_atoms.copy()
    atoms.calc = GxTB()
    numbers, positions = _molecular(atoms)
    native = gxtb_native.polarizability(numbers, positions)
    method_alpha = atoms.calc.get_polarizability(atoms)
    assert_surface_parity(method_alpha, np.asarray(native["tensor"]) * Bohr**3)
    # The ASE PROPERTY is the same tensor in Angstrom**3.
    property_alpha = atoms.calc.get_property("polarizability", atoms)
    assert_surface_parity(property_alpha, np.asarray(native["tensor"]) * Bohr**3)


# --------------------------------------------------------------------------
# Excited states
# --------------------------------------------------------------------------


def test_excitations_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_excitations(atoms, n_states=3)
    native = gxtb_native.excitations(numbers, positions, n_states=3)
    assert_surface_parity(ase_result["energies"], np.asarray(native["energies"]) * Hartree)
    assert_surface_parity(
        ase_result["oscillator_strengths"], native["oscillator_strengths"]
    )


def test_td_state_gradient_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_excitations(atoms, n_states=2, gradient_state=1)
    native = gxtb_native.excitations(numbers, positions, n_states=2, gradient_state=1)
    assert_surface_parity(
        ase_result["excited_gradient"]["total_gradient"],
        np.asarray(native["excited_gradient"]["total_gradient"]) * Hartree / Bohr,
    )


def test_td_ecd_parity(hooh_atoms):
    """ECD rotatory strengths: native vs ASE on a CHIRAL fixture.

    Both surfaces stay in atomic units / 1e-40 cgs, so this pins the wiring
    rather than a conversion. Three things are asserted beyond parity, because
    they are the statements the Rust gates make and a surface could silently
    drop: the spectrum is non-vacuous (max|R| well above zero), the velocity
    gauge is INDEPENDENT of the gauge origin while the length gauge is not,
    and the derived a.u. -> cgs factor is the 471.443*c one.
    """
    atoms = hooh_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_td_ecd(atoms, n_states=4)
    native = gxtb_native.td_ecd(numbers, positions, n_states=4)
    assert_surface_parity(ase_result["omega"], np.asarray(native["omega"]) * Hartree)
    assert_surface_parity(ase_result["rotatory_length"], native["rotatory_length"])
    assert_surface_parity(ase_result["rotatory_velocity"], native["rotatory_velocity"])
    assert_surface_parity(
        ase_result["rotatory_length_cgs"], native["rotatory_length_cgs"]
    )
    assert_surface_parity(ase_result["magnetic_dipole"], native["magnetic_dipole"])
    assert native["converged"] is True
    scale = native["max_abs_rotatory_length"]
    assert scale > 1.0e-6, f"vacuous chiral fixture: max|R| = {scale:e}"
    # 1 a.u. of this module's R (m = -L/2c) = 471.443 * c in 1e-40 cgs.
    assert abs(native["au_to_cgs_1e40"] / 137.035999 - 471.443) < 1.0e-2
    # Gauge-origin behaviour, through the Python surface.
    shifted = gxtb_native.td_ecd(
        numbers, positions, n_states=4, origin=(0.73, -0.41, 0.55)
    )
    np.testing.assert_allclose(
        shifted["rotatory_velocity"], native["rotatory_velocity"], rtol=0.0,
        atol=1.0e-12 * scale,
    )
    length_shift = np.max(
        np.abs(shifted["rotatory_length"] - native["rotatory_length"])
    )
    assert length_shift > 1.0e-6, (
        f"the length gauge must MOVE with the origin (it moved {length_shift:e}); "
        "an origin-independent length gauge would mean L lost its (r - O) weight"
    )


# --------------------------------------------------------------------------
# Higher-order molecular response
# --------------------------------------------------------------------------


def test_beta_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_hyperpolarizability(atoms)
    native = gxtb_native.hyperpolarizability(numbers, positions)
    assert_surface_parity(ase_result["tensor"], (np.asarray(native["tensor"]) * (Bohr**3/Hartree**2)))
    # Which ROUTE ran is part of the answer (analytic production β): the symmetric 2n+1
    # assembly is exact to the solver tolerance, the six-displaced-SCF fallback
    # carries an O(h^2) truncation error. Closed-shell water with no field, no
    # NN model and no solvent is the analytic route on BOTH surfaces, and a
    # silent fall back to the FD route would change the error budget by orders
    # of magnitude without changing any shape.
    assert ase_result["route"] == native["route"] == "Analytic2np1"
    assert ase_result["solve_count"] == native["solve_count"] == 3
    assert native["converged"] is True
    # beta is exactly index-symmetric on the analytic route; the residual
    # asymmetry is round-off, not an FD step error.
    assert native["permutation_asymmetry"] < 1.0e-10


def _check_damped_response(native, ase_getter, shape, contraction):
    width = 1.0e-4
    omega = 0.03
    with pytest.warns(UserWarning, match="Causal density response with adiabatic width"):
        native_result = native(omega, width)
    with pytest.warns(UserWarning, match="Causal density response with adiabatic width"):
        ase_result = ase_getter(omega, width)
    factor = Bohr**len(shape) / Hartree**(len(shape) - 1)
    for key in ("tensor", "tensor_imaginary"):
        assert np.shape(native_result[key]) == np.shape(ase_result[key]) == shape
        assert_surface_parity(ase_result[key], np.asarray(native_result[key]) * factor)
    imaginary = np.asarray(native_result["tensor_imaginary"])
    real = np.asarray(native_result["tensor"])
    assert native_result["damping"] == width
    assert ase_result["damping"] == width * Hartree
    assert native_result["route"] == ase_result["route"] == "DampedDensityResponse"
    assert native_result["converged"] and ase_result["converged"]
    assert np.max(np.abs(imaginary)) > 1.0e-5
    assert native_result["max_abs"] == pytest.approx(np.max(np.hypot(real, imaginary)))
    if len(shape) == 3:
        # Trace the fully symmetrized Cartesian tensor in the same
        # molecular normalization used at zero frequency.
        permutations = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
        symmetric = np.mean([imaginary.transpose(order) for order in permutations], axis=0)
        projection = np.trace(symmetric[2])
    else:
        projection = sum(
            imaginary[a, a, b, b] + imaginary[a, b, a, b] + imaginary[a, b, b, a]
            for a in range(3) for b in range(3)
        ) / 15
    assert native_result[contraction] == pytest.approx(projection, abs=1.0e-12)
    assert ase_result[contraction] == pytest.approx(projection * factor, abs=1.0e-12 * factor)

    # All inputs have the same frequency and the same adiabatic width.
    # Cauchy-Riemann therefore equates Im(T)/eta at small eta and the
    # frequency derivative of the independent undamped response assembly.
    model_message = r"^MODEL \[beta\(w\)\]" if len(shape) == 3 else r"^MODEL \[gamma\(w\)\]"
    derivatives = []
    for step in (8.0e-4, 4.0e-4, 2.0e-4, 1.0e-4):
        with pytest.warns(UserWarning, match=model_message):
            upper = np.asarray(native(omega + step, None)["tensor"])
        with pytest.warns(UserWarning, match=model_message):
            lower = np.asarray(native(omega - step, None)["tensor"])
        derivatives.append((upper - lower) / (2 * step))
    reference = (4 * derivatives[-1] - derivatives[-2]) / 3
    maximum = np.max(np.abs(reference))
    assert maximum > 1.0
    errors = [np.max(np.abs(imaginary / width - d)) for d in derivatives]
    print(f"{shape} absorption derivative errors at four steps: {errors}, max reference {maximum:.8e}")
    np.testing.assert_allclose(imaginary / width, reference, rtol=3.0e-5, atol=1.0e-5 * maximum)


def test_dynamic_beta_parity(water_atoms):
    """beta is ONE object at six sets of arguments, on both surfaces.

    The same four legs ``test_gamma_parity`` walks one order up: the static
    arguments (which must still be the static route, bit for bit), the
    contradiction refusals that transport ``process`` / ``omega`` without
    solving anything, the complex damped response, and one finite-frequency process
    that proves the arguments reach the assembly rather than the parser.
    """
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)

    # 1. The static arguments are the static route: three solves, the keys the
    #    finite-frequency dict also carries, and the error bar under BOTH of
    #    its names.
    native = gxtb_native.hyperpolarizability(numbers, positions)
    ase_result = calc.get_hyperpolarizability(atoms)
    assert_surface_parity(ase_result["tensor"], np.asarray(native["tensor"]) * (Bohr**3/Hartree**2))
    assert native["process"] == ase_result["process"] == "static"
    assert native["solve_count"] == ase_result["solve_count"] == 3
    assert native["omega_sigma"] == 0.0
    assert native["lowest_excitation"] is None
    assert native["label"] == ase_result["label"]
    assert native["kleinman_dispersion"] == native["permutation_asymmetry"]
    assert native["kleinman_dispersion"] < 1.0e-8
    assert "intrinsic_asymmetry" not in native

    with pytest.warns(UserWarning, match=r"^MODEL \[beta\(w\)\]"):
        zero = gxtb_native.hyperpolarizability(numbers, positions, process="shg", omega=0.0)
    with pytest.warns(UserWarning, match=r"^MODEL \[beta\(w\)\]"):
        zero_ase = calc.get_hyperpolarizability(atoms, process="shg", omega=0.0)
    assert_surface_parity(native["tensor"], zero["tensor"])
    assert abs(native["vector_z"]) > 1.0e-3
    assert zero_ase["vector_z"] == pytest.approx(zero["vector_z"] * Bohr**3/Hartree**2)
    assert native["vector_z"] == pytest.approx(np.trace(native["tensor"][2]), abs=1.0e-10)

    # 2. The requests whose halves disagree, refused before any SCF and with
    #    the same words on both surfaces.
    for kwargs in (
        {"process": "shg"},
        {"process": "static", "omega": 0.05},
        {"process": "sfg", "omega": 0.03},
        {"process": "shg", "omega": 0.03, "omega_2": 0.02},
        {"process": "thg", "omega": 0.03},
    ):
        with pytest.raises(ValueError) as native_error:
            gxtb_native.hyperpolarizability(numbers, positions, **kwargs)
        with pytest.raises(ValueError) as ase_error:
            calc.get_hyperpolarizability(atoms, **kwargs)
        assert str(native_error.value) == str(ase_error.value)

    _check_damped_response(
        lambda w, eta: gxtb_native.hyperpolarizability(
            numbers, positions, process="shg", omega=w, damping=eta
        ),
        lambda w, eta: calc.get_hyperpolarizability(
            atoms, process="shg", omega=w, damping=eta
        ),
        (3, 3, 3),
        "vector_z_imaginary",
    )

    # 4. Second-harmonic generation at a third of the two-photon pole, on both
    #    surfaces: six solves (two |w| groups), a label that names the
    #    arguments, a resonance test that ran, and the three permutation
    #    numbers meaning what the docs say they mean.
    with pytest.warns(UserWarning, match=r"^MODEL \[beta\(w\)\]"):
        native_shg = gxtb_native.hyperpolarizability(
            numbers, positions, process="shg", omega=0.03
        )
    with pytest.warns(UserWarning, match=r"^MODEL \[beta\(w\)\]"):
        ase_shg = calc.get_hyperpolarizability(atoms, process="shg", omega=0.03)
    assert_surface_parity(ase_shg["tensor"], np.asarray(native_shg["tensor"]) * (Bohr**3/Hartree**2))
    assert native_shg["process"] == "shg"
    assert native_shg["solve_count"] == ase_shg["solve_count"] == 6
    assert native_shg["omega_sigma"] == pytest.approx(0.06, abs=1.0e-12)
    assert native_shg["leg_frequencies"] == pytest.approx([-0.06, 0.03, 0.03])
    assert native_shg["lowest_excitation"] is not None
    assert native_shg["label"] != native["label"]
    assert native_shg["route"] == "Analytic2np1"
    assert "permutation_asymmetry" not in native_shg
    # The dispersion measure is a physical number now, the input-leg swap is
    # still a gate, and SHG has no input leg at the output's signed frequency
    # (-2w against +w), so the overall count is ZERO and the residual beside it
    # is an exact zero that says nothing was compared.
    assert native_shg["kleinman_dispersion"] > native["kleinman_dispersion"]
    assert native_shg["intrinsic_asymmetry"] < 1.0e-8
    assert native_shg["intrinsic_comparisons"] > 0
    assert native_shg["overall_comparisons"] == 0
    assert native_shg["overall_permutation_residual"] == 0.0
    assert ase_shg["overall_comparisons"] == 0
    assert native_shg["converged"] is True


def test_gamma_parity(water_atoms):
    """gamma is ONE object at several arguments, on both surfaces.

    Three things are asserted, and the first two are free: a keyword that
    silently fails to arrive is exactly the drift this module exists to catch,
    and the two CONTRADICTION refusals transport ``process`` and ``omega``
    without solving anything.
    """
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)

    # 1. The static arguments, on both surfaces. Nine solves is not decoration:
    #    equal tensors from different work would be a coincidence rather than
    #    the same calculation, so the count is part of the assertion.
    with pytest.warns(UserWarning, match=r"^MODEL \[gamma\(w\)\]"):
        ase_result = calc.get_second_hyperpolarizability(atoms)
    with pytest.warns(UserWarning, match=r"^MODEL \[gamma\(w\)\]"):
        native = gxtb_native.second_hyperpolarizability(numbers, positions)
    assert_surface_parity(ase_result["tensor"], np.asarray(native["tensor"]) * (Bohr**4/Hartree**3))
    assert ase_result["solve_count"] == native["solve_count"] == 9
    assert ase_result["label"] == native["label"]
    assert native["converged"] is True
    # At static arguments every permutation IS a symmetry, so the dispersion
    # measure and the gate must BOTH be round-off. At finite frequency only
    # the second one is (theory 24.6).
    assert native["kleinman_dispersion"] < 1.0e-8
    assert native["intrinsic_asymmetry"] < 1.0e-8
    # Nothing to compare at static arguments either way, but the key must be
    # there: a surface that stopped returning it would hide the open question.
    assert native["overall_permutation_residual"] < 1.0e-8
    assert native["omega_sigma"] == 0.0
    assert native["lowest_excitation"] is None

    # 2. The two requests whose halves disagree, on both surfaces. Free: they
    #    are refused before any SCF.
    for kwargs, ase_kwargs in (
        ({"process": "thg"}, {"process": "thg"}),
        (
            {"process": "static", "omega": 0.05},
            {"process": "static", "omega": 0.05},
        ),
    ):
        with pytest.raises(ValueError) as native_error:
            gxtb_native.second_hyperpolarizability(numbers, positions, **kwargs)
        with pytest.raises(ValueError) as ase_error:
            calc.get_second_hyperpolarizability(atoms, **ase_kwargs)
        assert str(native_error.value) == str(ase_error.value)

    _check_damped_response(
        lambda w, eta: gxtb_native.second_hyperpolarizability(
            numbers, positions, process="thg", omega=w, damping=eta
        ),
        lambda w, eta: calc.get_second_hyperpolarizability(
            atoms, process="thg", omega=w, damping=eta
        ),
        (3, 3, 3, 3),
        "isotropic_average_imaginary",
    )

    # 4. A finite frequency, on both surfaces: the only leg that proves
    #    `process` and `omega` reach the assembly rather than merely reaching
    #    the parser. THG at a fifth of the three-photon pole is comfortably
    #    off resonance on water and costs 15 solves per surface.
    with pytest.warns(UserWarning, match=r"^MODEL \[gamma\(w\)\]"):
        ase_thg = calc.get_second_hyperpolarizability(atoms, process="thg", omega=0.03)
    with pytest.warns(UserWarning, match=r"^MODEL \[gamma\(w\)\]"):
        native_thg = gxtb_native.second_hyperpolarizability(
            numbers, positions, process="thg", omega=0.03
        )
    assert_surface_parity(ase_thg["tensor"], np.asarray(native_thg["tensor"]) * (Bohr**4/Hartree**3))
    assert native_thg["route"] == ase_thg["route"] == "Analytic2np2"
    assert native_thg["omega_sigma"] == pytest.approx(0.09, abs=1.0e-12)
    assert native_thg["lowest_excitation"] is not None
    # Same object, different arguments: the label says which one, and the
    # dispersion measure is now a physical number rather than round-off.
    assert native_thg["label"] != native["label"]
    assert native_thg["kleinman_dispersion"] > native["kleinman_dispersion"]
    assert native_thg["intrinsic_asymmetry"] < 1.0e-8
    # THG has no input leg at the output's signed frequency (-3w vs +w), so
    # this is an EXACT zero: nothing was compared. Asserting the exact value
    # is what keeps "untested" from reading as "passed".
    assert native_thg["overall_permutation_residual"] == 0.0
    assert ase_thg["overall_permutation_residual"] == 0.0

    # All external frequencies have magnitude omega. Only the two-input
    # sum coincides with the lowest excitation.
    omega = native_thg["lowest_excitation"] / 2
    with pytest.raises(ValueError, match=r"second-order pair.*lowest RPA excitation"):
        gxtb_native.second_hyperpolarizability(numbers, positions, process="kerr", omega=omega)
    amplitudes = []
    for width in (0.002, 0.001):
        with pytest.warns(UserWarning, match="Causal density response with adiabatic width"):
            kerr = gxtb_native.second_hyperpolarizability(
                numbers, positions, process="kerr", omega=omega, damping=width
            )
        assert kerr["converged"] and kerr["omega_sigma"] == pytest.approx(omega)
        amplitudes.append(np.max(np.abs(kerr["tensor_imaginary"])))
    assert amplitudes[0] > 1.0
    assert amplitudes[1] / amplitudes[0] == pytest.approx(2.0, rel=0.02)


def test_anharm_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_anharmonic(atoms)
    native = gxtb_native.anharmonic(numbers, positions)
    assert_surface_parity(
        ase_result["fundamental_cm"], native["fundamental_cm"], floor=1.0
    )
    assert_surface_parity(ase_result["cubic"], native["cubic"])


def test_response_save_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_response_derivatives(atoms)
    native = gxtb_native.response_derivatives(numbers, positions)
    assert_surface_parity(ase_result["dp_dfield"], native["dp_dfield"])
    assert_surface_parity(ase_result["dp_dr"], native["dp_dr"])


def test_spin_orbit_parity(water_atoms):
    """H_SO in the spinor Fock (spin-orbit coupling in the spinor Fock) on both surfaces: the same
    supplied zeta table, the same numbers, the same refusals.

    Water carries one l >= 1 shell, oxygen's p (the second row has no d in
    this basis and hydrogen only s, so the d and H rows of the table are
    ignored and the shell list below says so); the zeta values are a worked
    example with a provenance that says so. The identities the library gates (a real
    reference has NO first-order spin-orbit energy; the shift is negative)
    are re-asserted at the Python surface.
    """
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    zeta = {(8, 1): 2.0e-3, (8, 2): 4.0e-4, (1, 1): 0.0}
    provenance = "test_spin_orbit_parity: a hand-entered worked example, not a fitted table"

    native = gxtb_native.spin_orbit(numbers, positions, zeta=zeta, provenance=provenance)
    ase_result = calc.get_spin_orbit(atoms, zeta=zeta, provenance=provenance)
    assert native["converged"] is True
    assert_surface_parity(ase_result["energy_shift"], (np.asarray(native["energy_shift"]) * (Hartree)))
    assert_surface_parity(ase_result["energy_with_soc"], (np.asarray(native["energy_with_soc"]) * (Hartree)))
    assert_surface_parity(
        np.asarray(ase_result["orbital_energies"]), np.asarray((np.asarray(native["orbital_energies"]) * (Hartree)))
    )
    assert native["first_order"] == 0.0
    assert (np.asarray(native["energy_shift"]) * (Hartree)) < 0.0
    assert abs((np.asarray(native["energy_shift"]) * (Hartree))) > 1.0e-9, "vacuous: the shift is at the SCF floor"
    assert native["hermiticity_residual"] <= 1.0e-15
    # The library decorates the provenance with its own statement of where
    # the number came from; the caller's words are inside it verbatim.
    assert provenance in native["zeta_provenance"]
    assert "SUPPLIED BY THE CALLER" in native["zeta_provenance"]
    assert {(s["atomic_number"], s["l"]) for s in native["shells"]} == {(8, 1)}
    assert any("zeta provenance" in line for line in native["warnings"])

    # The refusals, identical on both surfaces and before any SCF: no zeta
    # source, two sources, a table without its provenance, and a table that
    # misses a shell that is present (per element, the angular spin-orbit operator).
    for kwargs in (
        {},
        {"zeta": zeta, "provenance": provenance, "model": "unscreened-hydrogenic"},
        {"zeta": zeta},
    ):
        with pytest.raises(ValueError) as native_error:
            gxtb_native.spin_orbit(numbers, positions, **kwargs)
        with pytest.raises(ValueError) as ase_error:
            calc.get_spin_orbit(atoms, **kwargs)
        assert str(native_error.value) == str(ase_error.value)
    with pytest.raises(NotImplementedError) as missing:
        gxtb_native.spin_orbit(
            numbers, positions, zeta={(1, 1): 0.0}, provenance=provenance
        )
    assert "Z = 8" in str(missing.value) and "the angular spin-orbit operator" in str(missing.value)
    # The hydrogenic model, selected by name, computes on oxygen's occupied p
    # shell and carries its own limitation statement with the numbers.
    hydrogenic = calc.get_spin_orbit(atoms, model="unscreened-hydrogenic")
    assert hydrogenic["converged"] is True
    assert hydrogenic["energy_shift"] < 0.0
    assert "MAGNITUDES ARE BADLY TOO LARGE" in hydrogenic["zeta_limitation"]


def test_spin_spiral_and_dmi_parity():
    """E(q_s) of a commensurate spiral and its DMI odd part on both surfaces,
    on the commensurate lab-frame spin spiral hydrogen chain (4 cells, q_s = b1/2, a stable sector).

    Hydrogen carries only an s shell, so H_SO is EMPTY here and the DMI is an
    exact zero on both routes: what this test proves is the plumbing (the
    torus, the fractions, the zeta table) and the structural zeros, not a
    number a table could have supplied."""
    from ase import Atoms

    spacing = 4.8
    atoms = Atoms(
        "H",
        positions=[[0.0, 0.0, 0.0]],
        cell=np.diag([spacing, 12.0, 12.0]) * Bohr,
        pbc=True,
    )
    numbers = atoms.get_atomic_numbers()
    positions = atoms.get_positions() / Bohr
    cell = np.asarray(atoms.get_cell()) / Bohr
    calc = GxTB(uhf=1)
    q = (0.5, 0.0, 0.0)
    factors = (4, 1, 1)
    native = gxtb_native.spin_spiral(numbers, positions, cell, q, factors, uhf=1)
    ase_result = calc.get_spin_spiral(atoms, q=q, factors=factors)
    assert native["converged"] is True
    assert native["cells"] == 4
    assert_surface_parity(ase_result["energy"], (np.asarray(native["energy"]) * (Hartree)))
    assert_surface_parity(ase_result["energy_per_cell"], (np.asarray(native["energy_per_cell"]) * (Hartree)))
    assert native["moment_magnitude"] > 0.5, "the torus lost its moment"
    assert native["spiral_residual"] <= 1.0e-8
    assert native["projected"] is True

    zeta = {(1, 1): 0.0}
    provenance = "test_spin_spiral_and_dmi_parity: hydrogen has no l >= 1 shell"
    native_dmi = gxtb_native.dmi(
        numbers, positions, cell, q, factors, uhf=1, zeta=zeta, provenance=provenance
    )
    ase_dmi = calc.get_dmi(atoms, q=q, factors=factors, zeta=zeta, provenance=provenance)
    assert native_dmi["converged"] is True
    assert_surface_parity(ase_dmi["reference_energy_plus"], native_dmi["reference_energy_plus"] * Hartree)
    assert abs(native_dmi["reference_odd_part"]) <= 1.0e-9
    assert native_dmi["d_first_order"] == 0.0
    assert native_dmi["first_order_plus"] == 0.0
    # The refusals, before any SCF, identical on both surfaces.
    with pytest.raises(ValueError) as native_error:
        gxtb_native.dmi(numbers, positions, cell, q, factors, uhf=1)
    with pytest.raises(ValueError) as ase_error:
        calc.get_dmi(atoms, q=q, factors=factors)
    assert str(native_error.value) == str(ase_error.value)
    with pytest.raises(ValueError):
        gxtb_native.spin_spiral(numbers, positions, cell, (0.3, 0.0, 0.0), factors, uhf=1)


def test_magnetic_anisotropy_parity(methyl_atoms):
    """The force-theorem and self-consistent anisotropy of the methyl radical
    on both surfaces, with the SU(2) structural zero re-asserted at the
    Python surface."""
    atoms = methyl_atoms.copy()
    calc = GxTB(uhf=1)
    numbers, positions = _molecular(atoms)
    zeta = {(6, 1): 4.0e-3, (1, 1): 0.0}
    provenance = "test_magnetic_anisotropy_parity: a hand-entered worked example"
    axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    native = gxtb_native.magnetic_anisotropy(
        numbers, positions, axes, uhf=1, zeta=zeta, provenance=provenance
    )
    ase_result = calc.get_magnetic_anisotropy(
        atoms, axes=axes, zeta=zeta, provenance=provenance
    )
    assert native["converged"] is True
    assert_surface_parity(
        np.asarray(ase_result["force_theorem_shift"]), np.asarray((np.asarray(native["force_theorem_shift"]) * (Hartree)))
    )
    assert_surface_parity(
        np.asarray(ase_result["self_consistent_energy"]),
        np.asarray((np.asarray(native["self_consistent_energy"]) * (Hartree))),
    )
    assert native["reference_band_spread"] <= 1.0e-9
    assert native["force_theorem_anisotropy"][0] == 0.0
    assert len(native["axes"]) == 2
    with pytest.raises(ValueError):
        calc.get_magnetic_anisotropy(atoms, axes=axes)


def test_magnon_parity(methyl_atoms):
    """chi+-(0) on the methyl doublet: native vs ASE, with the three MEASURED
    identities (Goldstone, Hermiticity, the uniform-field sum rule) asserted
    on the surface rather than trusted."""
    atoms = methyl_atoms.copy()
    calc = GxTB(uhf=1)
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_magnon(atoms)
    native = gxtb_native.magnon(numbers, positions, uhf=1)
    assert_surface_parity(ase_result["chi"], native["chi"])
    assert_surface_parity(ase_result["chi_atoms"], native["chi_atoms"])
    # The Goldstone residual is a RESIDUAL: sitting at the cancellation floor
    # (6.7e-13 on this fixture) is the expected result, not a vacuous pass.
    assert_surface_parity(
        ase_result["goldstone_residual"],
        native["goldstone_residual"],
        require_significant=False,
    )
    assert native["converged"] is True
    assert native["max_abs"] > 1e-3, "vacuous fixture: chi+- collapsed"
    assert native["goldstone_residual"] <= 1e-8
    assert native["hermiticity_residual"] <= 1e-8
    assert native["sum_rule_residual"] <= 1e-8 * native["max_abs"]


@pytest.mark.parametrize(
    ("reference_limit", "response_limit", "reference_ok", "response_ok"),
    [
        (None, None, True, True),
        (1, None, False, True),
        (None, 1, True, False),
        (1, 1, False, False),
    ],
)
def test_magnon_convergence_parity(
    methyl_atoms, reference_limit, response_limit, reference_ok, response_ok,
):
    numbers, positions = _molecular(methyl_atoms)
    calc = GxTB(uhf=1)
    controls = {
        "zeeman_gap": 0.1,
        "polish_max_cycles": reference_limit,
        "response_max_iterations": response_limit,
    }
    if reference_ok and response_ok:
        native = gxtb_native.magnon(numbers, positions, uhf=1, **controls)
        ase_result = calc.get_magnon(methyl_atoms, **controls)
    else:
        with pytest.warns(UserWarning, match=r"WARNING \[magnon\]"):
            native = gxtb_native.magnon(numbers, positions, uhf=1, **controls)
        with pytest.warns(UserWarning, match=r"WARNING \[magnon\]"):
            ase_result = calc.get_magnon(methyl_atoms, **controls)
    for result in (native, ase_result):
        assert result["reference_converged"] is reference_ok
        assert result["response_converged"] is response_ok
        assert result["converged"] is (reference_ok and response_ok)
        assert np.isfinite(result["reference_residual"])
        assert np.isfinite(result["max_residual"])
        assert any("reference polish" in line for line in result["warnings"]) is not reference_ok
        assert any("transverse response CG" in line for line in result["warnings"]) is not response_ok
    assert_surface_parity(ase_result["chi"], native["chi"], require_significant=response_ok)
    assert ase_result["provenance"] == native["provenance"]


def test_magnon_refuses_actually_fractional_occupations():
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0 * Bohr]])
    numbers, positions = _molecular(atoms)
    etemp = 0.2 / 3.166811563e-6
    with pytest.raises(NotImplementedError, match="fractional alpha spin occupation"):
        gxtb_native.magnon(numbers, positions, etemp=etemp)
    with pytest.raises(NotImplementedError, match="fractional alpha spin occupation"):
        GxTB(etemp=etemp).get_magnon(atoms)


def test_cotton_mouton_parity(water_atoms):
    """The Cotton-Mouton hypermagnetizability eta(B,B,F,F) on both surfaces
    (design §13, theory 33; the Cotton-Mouton hypermagnetizability, landed).

    Until the Cotton-Mouton hypermagnetizability landed this test asserted a matching typed refusal. It now
    asserts matching NUMBERS and the identities the result carries, on the
    closed shell AND on a doublet (the per-spin assembly of open-shell Cotton-Mouton, landed
    the same day), whose eta must differ from the closed shell's."""
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    ase_result = GxTB().get_cotton_mouton(atoms)
    native = gxtb_native.cotton_mouton(numbers, positions)
    eta = np.asarray(native["eta"], dtype=float)
    assert eta.shape == (3, 3, 3, 3)
    assert_surface_parity(ase_result["eta"], native["eta"])
    for key in (
        "anisotropy",
        "pairing_asymmetry",
        "index_symmetry_magnetic",
        "index_symmetry_field",
        "charge_chain_nonlinearity",
    ):
        assert ase_result[key] == native[key], key
    assert native["converged"] is True
    # Non-vacuity and the identities, AT THE PYTHON SURFACE: the tensor is
    # not at the cancellation floor, its anisotropy is the (1/15)-contraction
    # of the returned components, and every certificate is small. None of
    # these is imposed by the assembly -- the index symmetries in particular
    # hold only for the sum of rows that are asymmetric one by one.
    scale = np.abs(eta).max()
    assert scale > 1e-6, f"eta is at the cancellation floor ({scale:.3e})"
    anisotropy = sum(3.0 * eta[a, b, a, b] - eta[a, a, b, b] for a in range(3) for b in range(3)) / 15.0
    assert abs(native["anisotropy"] - anisotropy) <= 1e-12 * max(1.0, abs(anisotropy))
    assert native["pairing_asymmetry"] < 1e-8
    assert native["index_symmetry_magnetic"] < 1e-8
    assert native["index_symmetry_field"] < 1e-8
    assert native["charge_chain_nonlinearity"] < 1e-9
    # The measured symmetries, re-measured here from the returned components.
    assert np.abs(eta - eta.transpose(1, 0, 2, 3)).max() <= 1e-8 * scale
    assert np.abs(eta - eta.transpose(0, 1, 3, 2)).max() <= 1e-8 * scale

    # The open shell (open-shell Cotton-Mouton): the water CATION, a doublet, on both
    # surfaces, with the same identities and a tensor that is NOT the closed
    # shell's (non-vacuity of the per-spin rows).
    radical = water_atoms.copy()
    ase_open = GxTB(charge=1, uhf=1).get_cotton_mouton(radical)
    native_open = gxtb_native.cotton_mouton(numbers, positions, charge=1, uhf=1)
    assert_surface_parity(ase_open["eta"], native_open["eta"])
    assert native_open["converged"] is True
    eta_open = np.asarray(native_open["eta"], dtype=float)
    open_scale = np.abs(eta_open).max()
    assert open_scale > 1e-6, f"the open-shell eta is at the cancellation floor ({open_scale:.3e})"
    assert native_open["pairing_asymmetry"] < 1e-8
    assert native_open["index_symmetry_magnetic"] < 1e-8
    assert native_open["index_symmetry_field"] < 1e-8
    assert native_open["charge_chain_nonlinearity"] < 1e-9
    assert np.abs(eta_open - eta).max() > 1e-3 * max(scale, open_scale), (
        "the doublet's eta equals the closed shell's; the per-spin rows did nothing"
    )
    assert any("[cm-3]" in line for line in native_open["warnings"]), native_open["warnings"]


def test_td_ecd_giao_parity(water_atoms):
    """Check the achiral control through native and ASE London ECD."""
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    ase = GxTB().get_td_ecd_giao(atoms, n_states=3)
    native = gxtb_native.td_ecd_giao(numbers, positions, n_states=3)
    assert ase["converged"] == native["converged"]
    for converted, original in zip(ase["states"], native["states"], strict=True):
        assert converted["omega"] == pytest.approx(original["omega"] * Hartree)
        np.testing.assert_allclose(converted["electric_dipole"], np.asarray(original["electric_dipole"]) * Bohr)
        assert converted["rotatory_length_giao_cgs"] == original["rotatory_length_giao_cgs"]
    assert native["converged"]
    assert len(native["states"]) == 3
    assert max(abs(state["rotatory_length_giao"]) for state in native["states"]) < 1e-10


def test_mcd_parity(water_atoms):
    """The first three water bands have a resolved Faraday B signal."""
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    with pytest.warns(UserWarning, match=r"^MODEL \[mcd\]"):
        ase_result = GxTB().get_mcd(atoms, n_states=3)
        native = gxtb_native.mcd(numbers, positions, n_states=3)
    assert ase_result["converged"] is native["converged"] is True
    for a, b in zip(ase_result["states"], native["states"], strict=True):
        assert a["degeneracy"] == b["degeneracy"] == 1
        assert a["faraday_a"] is b["faraday_a"] is None
        assert a["faraday_c"] == b["faraday_c"] == 0.0
        assert_surface_parity(a["omega"], b["omega"] * Hartree)
    assert_surface_parity(
        [band["faraday_b"] for band in ase_result["states"]],
        [band["faraday_b"] for band in native["states"]],
    )
    assert max(abs(b["faraday_b"]) for b in native["states"]) > 1e-4


def test_hyperfine_parity(methyl_atoms):
    atoms = methyl_atoms.copy()
    calc = GxTB(uhf=1)
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_hyperfine(atoms)
    native = gxtb_native.hyperfine(numbers, positions, uhf=1)
    assert_surface_parity(
        [atom["a_iso_mhz"] for atom in ase_result["atoms"]],
        [atom["a_iso_mhz"] for atom in native["atoms"]],
    )
    # The DIPOLAR part reaches ASE too (NMR integral families). It used to be
    # `DipolarPart::Deferred`, and a surface that kept forwarding only
    # `a_iso_mhz` would look exactly the same from here -- so the list, its
    # length and its numbers are asserted, not just its presence.
    assert native["dipolar_deferred_reason"] is None
    assert len(native["dipolar"]) == len(atoms)
    assert ase_result["dipolar"] is not None
    for ase_entry, native_entry in zip(ase_result["dipolar"], native["dipolar"]):
        assert ase_entry["atom_index"] == native_entry["atom_index"]
        assert_surface_parity(
            ase_entry["spin_dipole_tensor"], native_entry["spin_dipole_tensor"]
        )
        assert_surface_parity(ase_entry["a_dip_mhz"], native_entry["a_dip_mhz"])
    # TRACELESS by construction, and resolvably non-zero -- so the agreement
    # above is not agreement on an all-zero tensor.
    for entry in native["dipolar"]:
        tensor = np.asarray(entry["a_dip_mhz"], dtype=float)
        assert abs(np.trace(tensor)) <= 1e-8 * np.abs(tensor).max()
        assert np.abs(tensor).max() > 1.0


def test_dc_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_divide_conquer(atoms)
    native = gxtb_native.divide_conquer(numbers, positions)
    assert_surface_parity([ase_result["energy"]], [(np.asarray(native["energy"]) * (Hartree))])
    assert_surface_parity(ase_result["gradient"], (np.asarray(native["gradient"]) * (Hartree/Bohr)))


def test_molden_parity(water_atoms, tmp_path):
    """The two surfaces write the SAME file, byte for byte.

    A Molden file is text, produced by one writer from one converged state, so
    here bit equality IS the right bar — a difference would mean the surfaces
    fed the writer different geometries.
    """
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_path = tmp_path / "ase.molden"
    native_path = tmp_path / "native.molden"
    calc.write_molden(ase_path, atoms)
    gxtb_native.write_molden(numbers, positions, str(native_path))
    assert ase_path.read_text() == native_path.read_text()


# --------------------------------------------------------------------------
# Periodic response
# --------------------------------------------------------------------------


def test_elastic_parity(helium_atoms):
    atoms = helium_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    assert_surface_parity(
        calc.get_elastic_constants(atoms)["voigt"],
        np.asarray(gxtb_native.elastic_constants(numbers, positions, cell)["voigt"]) * Hartree / Bohr**3,
    )


def test_opt_fixed_cell_parity(hydrogen_atoms):
    """design §11c mode (i): the ASE method and the native function relax the
    same structure to the same positions.

    Two iterations only — parity is about the two surfaces agreeing step for
    step, and a fully converged relaxation would spend minutes proving the same
    thing. The cell must come back untouched on both sides, which is the part a
    wrong keyword could silently break.
    """
    atoms = hydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.optimize_periodic(atoms, relax_cell=False, max_iterations=2)
    native = gxtb_native.optimize_periodic(
        numbers, positions, cell, relax_cell=False, max_iterations=2
    )
    assert_surface_parity(ase_result["positions"], (np.asarray(native["positions"]) * (Bohr)))
    assert_surface_parity(ase_result["gradient"], (np.asarray(native["gradient"]) * (Hartree/Bohr)))
    assert ase_result["relax_cell"] is False
    np.testing.assert_allclose(np.asarray(native["cell"]), cell, rtol=0, atol=0)


def test_cell_opt_parity(hydrogen_atoms):
    """design §11c mode (ii): the ASE method and the native function take the
    same unit-cell-filter steps, cell included."""
    atoms = hydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.optimize_periodic(atoms, relax_cell=True, max_iterations=2)
    native = gxtb_native.optimize_periodic(
        numbers, positions, cell, relax_cell=True, max_iterations=2
    )
    assert_surface_parity(ase_result["positions"], (np.asarray(native["positions"]) * (Bohr)))
    assert_surface_parity(ase_result["cell"], (np.asarray(native["cell"]) * (Bohr)))
    assert_surface_parity(ase_result["stress"], (np.asarray(native["stress"]) * (Hartree/Bohr**3)))
    assert ase_result["relax_cell"] is True
    # The cell MOVED: otherwise this test would pass on a mode (i) run.
    assert not np.allclose(np.asarray((np.asarray(native["cell"]) * (Bohr))), cell, rtol=0, atol=1e-12), (
        "the variable-cell mode left the cell unchanged"
    )


def test_phonons_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    calc = GxTB(phonon_replication=(1, 1, 1))
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.get_phonons(atoms)
    native = gxtb_native.phonons(numbers, positions, cell, replication=[1, 1, 1])
    assert_surface_parity(
        ase_result["frequencies_cm"], native["frequencies_cm"], floor=1.0
    )


def test_phonon_band_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    calc = GxTB(phonon_replication=(1, 1, 1))
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.get_phonon_band("0,0,0:0.5,0,0", atoms, points_per_segment=2)
    native = gxtb_native.phonon_band(
        numbers, positions, cell, "0,0,0:0.5,0,0", points_per_segment=2
    )
    assert_surface_parity(
        ase_result["frequencies_cm"], native["frequencies_cm"], floor=1.0
    )


def test_born_charges_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.get_born_charges(atoms)
    native = gxtb_native.born_charges(numbers, positions, cell)
    # Homonuclear H2: Z is zero BY SYMMETRY, which is the expected physics.
    assert np.abs(native["born"]).max() < 1e-12
    assert_surface_parity(
        ase_result["born"], native["born"], require_significant=False
    )
    # The default source is 'model' on BOTH surfaces, and says so.
    assert ase_result["source"] == native["source"] == "model"


def test_dielectric_tensor_parity(hydrogen_atoms):
    """The FIRST-PRINCIPLES eps_infinity: native, ASE method and ASE property.

    Three surfaces, not two: the property goes through `calculate` and the
    method does not, so this is where a divergence between them would show.
    """
    atoms = hydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.get_dielectric_tensor(atoms)
    native = gxtb_native.dielectric_tensor(numbers, positions, cell)
    assert_surface_parity(ase_result["epsilon_infinity"], native["epsilon_infinity"])
    assert_surface_parity(ase_result["polarizability"], (np.asarray(native["polarizability"]) * (Bohr**3)))
    atoms.calc = GxTB()
    assert_surface_parity(
        atoms.calc.get_property("dielectric_tensor", atoms),
        native["epsilon_infinity"],
    )
    # H2 in a 3.2 A box polarizes along the bond only: the transverse
    # components are 1 by symmetry, so `require_significant` would pass on the
    # zz component alone. Assert the physics explicitly instead of leaning on
    # the floor.
    epsilon = np.asarray(native["epsilon_infinity"], dtype=float)
    assert epsilon[2][2] > 1.0, "no longitudinal response at all"
    assert native["converged"] is True
    assert native["provenance"] == "Analytic"


def test_dielectric_at_q_parity(lih_chain_atoms):
    """Check the LiH inverse test-charge head, reality symmetry and shell response."""
    atoms = lih_chain_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    q = [0.5, 0.0, 0.0]
    ase_result = calc.get_dielectric_at_q(atoms, q=q, replication=[2, 1, 1])
    native = gxtb_native.dielectric_at_q(numbers, positions, cell, q, replication=[2, 1, 1])
    for key in ("epsilon", "epsilon_inverse", "test_charge_epsilon_inverse", "chi",
                "kernel_head", "model_induced_potential", "polarizability_total"):
        factor = {"model_induced_potential": Hartree, "polarizability_total": Bohr**3}.get(key, 1)
        assert_surface_parity(ase_result[key], np.asarray(native[key]) * factor, require_significant=False)
    for key in ("induced_charges", "induced_shell_charges", "induced_shell_potentials"):
        factor = Hartree if key == "induced_shell_potentials" else 1
        _assert_nested_parity(ase_result[key], (np.asarray(native[key]) * factor).tolist(), key)
    eps = complex(*native["epsilon"])
    coulomb = 4.0 * np.pi / native["q_norm"]**2
    assert abs(eps * (1.0 + coulomb * complex(*native["chi"])) - 1.0) < 1e-10
    minus = gxtb_native.dielectric_at_q(numbers, positions, cell, [-0.5, 0.0, 0.0], replication=[2, 1, 1])
    eps_minus = complex(*minus["epsilon"])
    assert abs(eps_minus - eps.conjugate()) <= 1e-9 * abs(eps)
    assert native["replication"] == [2, 1, 1]
    assert native["converged"] is True
    assert native["provenance"] == "Analytic"
    with pytest.raises(ValueError, match="q = 0 limit"):
        gxtb_native.dielectric_at_q(numbers, positions, cell, [0.0, 0.0, 0.0], replication=[2, 1, 1])

def test_thermal_collinear_dielectric_at_q_public_parity(tmp_path, capfd):
    positions = np.array([[0.0, 0.0, 0.0], [1.6, 0.17, 0.32], [0.31, 2.14, -0.26]])
    cell = np.array([[7.2, 0.0, 0.0], [0.52, 15.5, 0.0], [-0.36, 0.81, 17.2]])
    atoms = Atoms("H3", positions=positions * Bohr, cell=cell * Bohr, pbc=True)
    np.testing.assert_array_equal(atoms.positions / Bohr, positions)
    np.testing.assert_array_equal(atoms.cell.array / Bohr, cell)
    q = [1.0 / 3.0, 0.0, 0.0]
    grid = [3, 1, 1]
    native = gxtb_native.dielectric_at_q(
        atoms.numbers, positions, cell, q, replication=grid, etemp=11000.0, uhf=1,
    )
    direct = gxtb_rs.gxtb_rs.dielectric_at_q(
        atoms.numbers, positions, cell, q, replication=grid, etemp=11000.0, uhf=1,
    )
    calc = GxTB(etemp=11000.0, uhf=1)
    ase_report = calc.get_dielectric_at_q(atoms, q=q, replication=grid)
    for data in (native, direct, ase_report):
        assert data["converged"] and data["provenance"] == "Analytic"
        assert data["replication"] == grid
        for key in ("epsilon", "epsilon_inverse", "chi", "induced_shell_charges",
                    "induced_shell_potentials", "polarizability_total", "q_cartesian"):
            factors = {"induced_shell_potentials": Hartree, "polarizability_total": Bohr**3, "q_cartesian": 1/Bohr}
            if data is ase_report and key in factors:
                np.testing.assert_allclose(data[key], np.asarray(direct[key]) * factors[key], rtol=1e-12, atol=1e-12)
            else:
                np.testing.assert_array_equal(data[key], direct[key])
    assert np.shape(native["induced_shell_charges"]) == (3, 2)
    assert native["chi"][0] < -1e-6
    assert np.max(np.abs(np.asarray(native["induced_shell_charges"])[:, 1])) > 1e-3
    with pytest.raises(ValueError, match="not commensurate"):
        calc.get_dielectric_at_q(atoms, q=[0.25, 0.0, 0.0], replication=grid)
    path = tmp_path / "thermal-hydrogen-radical.xyz"
    path.write_text(
        '3\nLattice="7.2 0 0 0.52 15.5 0 -0.36 0.81 17.2" pbc="T T T"\n'
        "H 0 0 0\nH 1.6 0.17 0.32\nH 0.31 2.14 -0.26\n",
        encoding="utf-8",
    )
    code = gxtb_rs.gxtb_rs.cli_main([
        str(path), "--bohr", "--multiplicity", "2", "--etemp", "11000",
        "--dielectric-q", "3", "1", "1", "--dielectric-q-point", f"{q[0]},0,0",
    ])
    stdout, stderr = capfd.readouterr()
    assert code == 0, stdout + stderr
    line = stdout.split("  eps_L(q)   = ", 1)[1].splitlines()[0]
    print_eps = [float(x) for x in line.split()[:2]]
    np.testing.assert_allclose(print_eps, native["epsilon"], atol=1e-9, rtol=1e-10)


def test_periodic_hyperpolarizability_parity(lih_chain_atoms):
    """The periodic beta on the POLAR LiH chain (the H2 box is centrosymmetric
    and its beta a symmetry zero): native and ASE method agree; beta_xxx along
    the chain is non-vacuous; the tensor is Kleinman symmetric; the
    interchange residue is reported and is a structural zero on a Gamma-only
    torus (every k derivative sits at Gamma, where the amplitudes are real)."""
    atoms = lih_chain_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.get_periodic_hyperpolarizability(atoms)
    native = gxtb_native.periodic_hyperpolarizability(numbers, positions, cell)
    _assert_nested_parity(ase_result["tensor"].tolist(), (np.asarray(native["tensor"])*Bohr**3/Hartree**2).tolist(), "tensor")
    _assert_nested_parity(
        ase_result["covariant"].tolist(), (np.asarray(native["covariant"])*Bohr**3/Hartree**2).tolist(), "covariant"
    )
    assert_surface_parity(ase_result["polarizability"], np.asarray(native["polarizability"])*Bohr**3)
    tensor = np.asarray(native["tensor"], dtype=float)
    assert tensor.shape == (3, 3, 3)
    scale = np.abs(tensor).max()
    assert abs(tensor[0][0][0]) > 1e-4, f"vacuous along the chain: {tensor[0][0][0]:.3e}"
    assert native["max_abs"] == scale
    assert native["kleinman_asymmetry"] <= 1e-8 * scale
    assert native["interchange_residue"] <= 1e-10 * scale
    assert native["replication"] == [1, 1, 1]
    assert native["converged"] is True
    assert native["provenance"] == "Analytic"
    assert any("interchange residue" in line for line in native["messages"])


def test_periodic_raman_parity(lih_chain_atoms):
    """The periodic Raman tensor on the POLAR LiH chain: native and ASE method
    agree; the tensor is (3N, 3, 3), non-vacuous along the chain, analytic,
    symmetric in (a, b) and obeys the acoustic sum rule (exact on any grid);
    the grid residue is reported. ``modes=True`` adds the Gamma activities
    with the dressed periodic analytic Hessian provenance."""
    atoms = lih_chain_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.get_periodic_raman(atoms)
    native = gxtb_native.periodic_raman(numbers, positions, cell)
    _assert_nested_parity(ase_result["tensor"].tolist(), (np.asarray(native["tensor"])*Bohr**2).tolist(), "tensor")
    assert_surface_parity(ase_result["polarizability"], np.asarray(native["polarizability"])*Bohr**3)
    tensor = np.asarray(native["tensor"], dtype=float)
    assert tensor.shape == (3 * len(atoms), 3, 3)
    scale = np.abs(tensor).max()
    assert scale > 1e-3, f"vacuous periodic Raman tensor: {scale:.3e}"
    assert native["max_abs"] == scale
    assert native["asymmetry"] <= 1e-8 * scale
    assert native["sum_rule_residual"] <= 1e-8 * scale
    assert native["solve_count"] == 9
    assert native["replication"] == [1, 1, 1]
    assert native["converged"] is True
    assert native["provenance"] == "Analytic"
    assert any("grid residue" in line for line in native["messages"])
    with_modes = gxtb_native.periodic_raman(numbers, positions, cell, modes=True)
    assert len(with_modes["frequencies_cm"]) == 3 * len(atoms)
    assert sum(with_modes["rigid_body"]) == 3
    assert with_modes["modes_provenance"] == "Analytic"


def test_born_charges_dfpt_parity(hydrogen_atoms):
    """The d/dk route, selected by `source='dfpt'` on the SAME names."""
    atoms = hydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.get_born_charges(atoms, source="dfpt")
    native = gxtb_native.born_charges(numbers, positions, cell, source="dfpt")
    assert ase_result["source"] == native["source"] == "dfpt"
    # Homonuclear H2: Z* is zero BY SYMMETRY on this route too.
    assert np.abs(np.asarray(native["tensors"])).max() < 1e-6
    assert_surface_parity(
        ase_result["tensors"], native["tensors"], require_significant=False
    )
    assert_surface_parity(
        ase_result["ionic"], native["ionic"]
    )
    assert ase_result["converged"] is native["converged"] is True
    assert ase_result["provenance"] == native["provenance"] == "Analytic"


def test_berry_polarization_parity(hydrogen_atoms):
    """The Wilson-loop polarization, on a torus that can carry a string."""
    atoms = hydrogen_atoms.copy()
    calc = GxTB(dfpt_replication=(3, 1, 1))
    numbers, positions, cell = _periodic(atoms)
    incomplete_sampling = r"^WARNING \[berry\] (?:lattice direction [23]|the Cartesian component P_[yz])"
    with pytest.warns(UserWarning, match=incomplete_sampling):
        ase_result = calc.get_polarization(atoms)
    with pytest.warns(UserWarning, match=incomplete_sampling):
        native = gxtb_native.berry_polarization(
            numbers, positions, cell, replication=[3, 1, 1]
        )
    assert_surface_parity(ase_result["quantum"], (np.asarray(native["quantum"]) * (1/Bohr**2)))
    assert_surface_parity(
        ase_result["total"], (np.asarray(native["total"]) * (1/Bohr**2)), require_significant=False
    )
    assert list(ase_result["sampled"]) == list(native["sampled"]) == [True, False, False]
    assert (
        list(ase_result["determined"]) == list(native["determined"]) == [True, False, False]
    )


def test_bands_and_dos_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    calc = GxTB(kpts=(2, 1, 1))
    numbers, positions, cell = _periodic(atoms)
    ase_bands = calc.get_bands("G:0.5,0,0", atoms, points_per_segment=3)
    native_bands = gxtb_native.bands(
        numbers, positions, cell, "G:0.5,0,0", kpoints=[2, 1, 1], points_per_segment=3
    )
    assert_surface_parity(
        ase_bands["band_path"]["energies"], np.asarray(native_bands["band_path"]["energies"]) * Hartree
    )
    ase_dos = calc.get_dos(atoms, points=51)
    native_dos = gxtb_native.dos(
        numbers, positions, cell, kpoints=[2, 1, 1], points=51
    )
    assert_surface_parity(ase_dos["dos"]["energies"], np.asarray(native_dos["dos"]["energies"]) * Hartree)
    assert_surface_parity(ase_dos["dos"]["values"], np.asarray(native_dos["dos"]["values"]) / Hartree)
    for r in (ase_bands, native_bands, ase_dos, native_dos):
        levels = np.asarray(r["scf_band_energies"])
        # Neutral H2 has one filled spatial band per primitive cell.
        vbm = int(levels[:, 0].argmax())
        cbm = int(levels[:, 1].argmin())
        direct = levels[:, 1] - levels[:, 0]
        k = int(direct.argmin())
        assert r["band_character"] == "insulator"
        assert r["valence_band_index"] == 0
        assert r["conduction_band_index"] == 1
        assert tuple(r["valence_band_maximum"]) == (vbm, levels[vbm, 0])
        assert tuple(r["conduction_band_minimum"]) == (cbm, levels[cbm, 1])
        point, gap = r["direct_band_gap"]
        assert point == k
        # The gap is formed before converting to eV. Subtraction after converting
        # each level differs only by rounding at the magnitude of the levels.
        roundoff = 4 * np.spacing(np.max(np.abs(levels)))
        assert gap == pytest.approx(direct[k], rel=0, abs=roundoff)
        assert r["band_gap"] == pytest.approx(levels[cbm, 1] - levels[vbm, 0],
                                             rel=0, abs=roundoff)


def test_periodic_bands_and_dos_refuse_a_static_electric_field(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    atoms.calc = GxTB(kpts=(2, 1, 1), efield=(0.02, 0.0, 0.0))
    with pytest.raises(NotImplementedError, match="electric field") as energy:
        atoms.get_potential_energy()
    with pytest.raises(NotImplementedError, match="electric field") as bands:
        atoms.calc.get_bands("G:0.5,0,0", points_per_segment=3)
    with pytest.raises(NotImplementedError, match="electric field") as dos:
        atoms.calc.get_dos(points=51)
    assert str(energy.value) == str(bands.value) == str(dos.value)


# --------------------------------------------------------------------------
# Model / SCF options: ASE reaches these through a CONSTRUCTOR keyword, so
# parity is "the keyword arrives", and a wrong-unit or dropped field shows up
# as a different energy.
# --------------------------------------------------------------------------


def test_efield_parity(water_atoms):
    field = (0.0, 0.0, 1.0e-3)
    atoms = water_atoms.copy()
    atoms.calc = GxTB(efield=field)
    numbers, positions = _molecular(atoms)
    native = gxtb_native.single_point(numbers, positions, efield=field)
    assert_surface_parity([atoms.get_potential_energy()], [native["energy"] * Hartree])
    # And the field must actually DO something, or this test would pass on a
    # calculator that dropped it on both surfaces.
    zero_field = gxtb_native.single_point(numbers, positions)
    assert abs(native["energy"] - zero_field["energy"]) > 1e-12


def test_solvent_parity(water_atoms):
    atoms = water_atoms.copy()
    atoms.calc = GxTB(solvent="water")
    numbers, positions = _molecular(atoms)
    native = gxtb_native.single_point(numbers, positions, solvent="water")
    assert_surface_parity([atoms.get_potential_energy()], [native["energy"] * Hartree])
    gas = gxtb_native.single_point(numbers, positions)
    assert abs(native["energy"] - gas["energy"]) > 1e-12


def test_cpcmx_parity(water_atoms):
    atoms = water_atoms.copy()
    atoms.calc = GxTB(cpcmx="water")
    numbers, positions = _molecular(atoms)
    native = gxtb_native.single_point(numbers, positions, cpcmx="water")
    assert_surface_parity([atoms.get_potential_energy()], [native["energy"] * Hartree])


def test_cpcmx_mode_reaches_the_library_on_both_surfaces(water_atoms):
    """`cpcmx_mode=` selects a DIFFERENT calculation, so the two modes must
    differ on both surfaces and agree between them; a mode without a solvent
    is refused on both."""
    numbers, positions = _molecular(water_atoms)
    energies = {}
    for mode in ("scf", "post-scf", "electrostatic"):
        atoms = water_atoms.copy()
        atoms.calc = GxTB(cpcmx="water", cpcmx_mode=mode)
        native = gxtb_native.single_point(
            numbers, positions, cpcmx="water", cpcmx_mode=mode
        )
        assert_surface_parity(
            [atoms.get_potential_energy()], [native["energy"] * Hartree]
        )
        energies[mode] = native["energy"]
    assert abs(energies["scf"] - energies["post-scf"]) > 1e-10
    assert abs(energies["scf"] - energies["electrostatic"]) > 1e-6
    with pytest.raises(ValueError):
        GxTB(cpcmx_mode="scf")
    with pytest.raises(ValueError):
        gxtb_native.single_point(numbers, positions, cpcmx_mode="scf")


def test_nn_model_parity(water_atoms):
    """`nn_model=None` is the wired default path; an unreadable one must RAISE.

    There is no NN model shipped with the repository, so the parity that can
    be asserted here is that the keyword reaches the native layer on both
    surfaces — which a refusal naming the path proves, and a silently ignored
    keyword would not.
    """
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    with pytest.raises(Exception) as native_error:
        gxtb_native.single_point(numbers, positions, nn_model="no/such/model.json")
    atoms.calc = GxTB(nn_model="no/such/model.json")
    with pytest.raises(Exception) as ase_error:
        atoms.get_potential_energy()
    assert "no/such/model.json" in str(native_error.value)
    assert "no/such/model.json" in str(ase_error.value)


# --------------------------------------------------------------------------
# The registry itself
# --------------------------------------------------------------------------


def test_feature_registry_parity():
    """The native and ASE views of the registry are the same rows."""
    native_rows = gxtb_rs.gxtb_rs.feature_registry()
    ase_rows = GxTB.feature_registry()
    assert native_rows == ase_rows
    assert len(native_rows) > 30
    for row in native_rows:
        assert set(row) == {
            "id",
            "rust_entry",
            "python_name",
            "ase_name",
            "status",
            "reason",
        }
        assert row["status"] in ("wired", "not-wired")
        assert (row["reason"] is None) == (row["status"] == "wired")


# --------------------------------------------------------------------------
# The multi-minute stencils, same assertions under GXTB_API_SLOW=1
# --------------------------------------------------------------------------


@slow
def test_toec_parity(helium_atoms):
    atoms = helium_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    assert_surface_parity(
        calc.get_third_order_elastic_constants(atoms)["voigt"],
        gxtb_native.third_order_elastic_constants(numbers, positions, cell)["voigt"],
    )


@slow
def test_foec_parity(helium_atoms):
    atoms = helium_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    assert_surface_parity(
        calc.get_fourth_order_elastic_constants(atoms)["voigt"],
        gxtb_native.fourth_order_elastic_constants(numbers, positions, cell)["voigt"],
    )


@slow
def test_cubic_force_constants_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    assert_surface_parity(
        calc.get_cubic_force_constants(atoms)["constants"],
        gxtb_native.cubic_force_constants(numbers, positions, cell)["constants"],
    )


@slow
def test_gruneisen_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.get_gruneisen(atoms, bulk_modulus_gpa=25.0)
    native = gxtb_native.gruneisen(numbers, positions, cell, bulk_modulus_gpa=25.0)
    assert_surface_parity(
        ase_result["thermal_expansion"]["alpha"],
        native["thermal_expansion"]["alpha"],
    )


def test_conceptual_dft_parity(water_atoms):
    """finite-temperature conceptual-DFT descriptors's CHARGE channel (items 51-59), frozen-orbital route.

    The frozen-orbital route is the cheap one (one SCF); the grand-canonical
    and finite-difference routes go through the same wrapper and the same
    result dict, so parity on this one pins the wiring for all three.
    """
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_conceptual_dft(atoms=atoms, route="frozen-orbital")
    native = gxtb_native.conceptual_dft(numbers, positions, route="frozen-orbital")
    assert ase_result["route"] == native["route"]
    assert ase_result["hardness"] == (np.asarray(native["hardness"]) * (Hartree))
    assert ase_result["chemical_potential"] == (np.asarray(native["chemical_potential"]) * (Hartree))
    # The Koopmans energies are in eV like the descriptors that are built from
    # them, and the softness is the reciprocal of a hardness in eV.
    frontier = gxtb_native.conceptual_dft(numbers, positions, route="finite-difference")
    in_ev = calc.get_conceptual_dft(atoms=atoms, route="finite-difference")
    for energy in ("electronegativity", "electrophilicity", "ionisation_potential", "electron_affinity"):
        assert in_ev[energy] == frontier[energy] * Hartree, energy
    gap = in_ev["ionisation_potential"] - in_ev["electron_affinity"]
    assert abs(gap / in_ev["hardness"] - round(gap / in_ev["hardness"])) < 1e-12
    for inverse in ("softness", "local_softness_plus", "local_softness_minus", "local_softness_zero"):
        np.testing.assert_allclose(
            in_ev[inverse], np.asarray(frontier[inverse]) / Hartree, rtol=1e-14
        )
    assert_surface_parity(ase_result["f_plus"], native["f_plus"])
    assert_surface_parity(ase_result["f_minus"], native["f_minus"])
    # The sum rule is MEASURED, never imposed: read it rather than assume it.
    assert abs(native["sum_rules"]["worst_deviation"]) < 1e-10


def test_spin_conceptual_dft_parity(methyl_atoms):
    """finite-temperature conceptual-DFT descriptors's SPIN channel (items 57 spin, 65, 66, 67), frozen-orbital route.

    The fixture is the CH3 RADICAL and the calculator carries ``uhf=1``,
    because a closed-shell reference makes every number here identically zero
    and the parity assertion would then be vacuous -- which the gate checks by
    asserting ``open_shell`` and a resolvable spin Fukui vector before
    comparing anything.
    """
    atoms = methyl_atoms.copy()
    calc = GxTB(uhf=1)
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_spin_conceptual_dft(atoms=atoms, route="frozen-orbital")
    native = gxtb_native.spin_conceptual_dft(
        numbers, positions, route="frozen-orbital", uhf=1
    )
    assert native["open_shell"], "a closed-shell reference makes this test vacuous"
    assert max(abs(v) for v in native["spin_fukui"]) > 1e-3, (
        "the spin Fukui function is flat; every equality below is satisfied by zero"
    )
    assert ase_result["route"] == native["route"]
    assert ase_result["spin_chemical_potential"] == (np.asarray(native["spin_chemical_potential"]) * (Hartree))
    for energy in (
        "chemical_potential", "chemical_potential_alpha", "chemical_potential_beta", "hardness",
        "spin_hardness", "charge_spin_coupling", "charge_spin_coupling_transpose",
        "independent_particle_hardness", "independent_particle_spin_hardness",
    ):
        if native[energy] is not None:
            assert ase_result[energy] == native[energy] * Hartree, energy
    for inverse in ("spin_softness", "local_spin_softness"):
        if native[inverse] is not None:
            np.testing.assert_allclose(
                ase_result[inverse], np.asarray(native[inverse]) / Hartree, rtol=1e-14
            )
    assert_surface_parity(ase_result["spin_fukui"], native["spin_fukui"])
    assert_surface_parity(
        ase_result["magnetization_fukui"], native["magnetization_fukui"]
    )
    # The four sums are 1, 0, 0, 1 -- MEASURED, never imposed.
    assert abs(native["sum_rules"]["worst_deviation"]) < 1e-10
    # eta_NN is ABSENT on the finite-difference route (N and M share parity),
    # and present here; the key must exist either way.
    assert "hardness" in native


#: A SYNTHETIC scattering table: |F| = 1 A and phi = 0 at every k, so the
#: parity assertion compares the two surfaces and nothing else. The
#: `# provenance:` line is mandatory -- the library refuses a table without
#: one -- and saying "SYNTHETIC" in it is the point: a table whose numbers
#: cannot be attributed must never be mistaken for physical scattering data.
_FLAT_SCATTERING = (
    "# provenance: SYNTHETIC flat table written by"
    " tests/test_surface_parity.py. |F| = 1 A and phi = 0 at every k."
    " NOT physical scattering data.\n"
) + "".join(
    f"{element} {0.5 * step} 1.0 0.0\n"
    for element in (1, 8)
    for step in range(0, 41)
)


def test_nexafs_parity(water_atoms, tmp_path):
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    options = dict(element="O", polarization=[0, 0, 1], energy_range=[520, 550], step=0.2)
    native = gxtb_native.nexafs(numbers, positions, **options)
    ase_result = GxTB().get_nexafs(atoms, **options)
    assert native["converged"] and ase_result["converged"]
    assert native["lines"] == ase_result["lines"]
    np.testing.assert_allclose(native["intensity"], ase_result["intensity"], rtol=1e-11, atol=1e-14)

    geometry = tmp_path / "water.xyz"
    geometry.write_text(
        "3\nwater in bohr\n" + "".join(
            f"{symbol} {x:.16g} {y:.16g} {z:.16g}\n"
            for symbol, (x, y, z) in zip(atoms.get_chemical_symbols(), positions)
        )
    )
    output = tmp_path / "oxygen-spectrum.dat"
    status = gxtb_rs.cli_main([
        str(geometry), "--bohr", "--nexafs",
        "--nexafs-element", "O", "--nexafs-polarization", "0,0,1", "--nexafs-range",
        "520,550", "--nexafs-step", "0.2", "--nexafs-save", str(output),
    ])
    assert status == 0
    spectrum = np.loadtxt(output)
    np.testing.assert_allclose(spectrum[:, 0], native["energy_ev"], atol=5e-9, rtol=0)
    np.testing.assert_allclose(spectrum[:, 1], native["intensity"], atol=2e-13, rtol=2e-9)


def test_nexafs_periodic_mesh_parity():
    atoms = Atoms("CO", positions=[[0, 0, 0], [0, 0, 1.13]], cell=[7, 7, 7], pbc=True)
    numbers, positions, cell = _periodic(atoms)
    options = dict(absorber=1, polarization=[1, 0, 0], energy_range=[260, 325], step=0.5)
    native = gxtb_native.nexafs(numbers, positions, cell=cell, replication=[2, 1, 1], **options)
    ase_result = GxTB(kpts=[2, 1, 1]).get_nexafs(atoms, **options)
    assert native["converged"] and ase_result["converged"]
    assert list(ase_result["replication"]) == [2, 1, 1]
    assert native["k_weight"] == ase_result["k_weight"] == 0.5
    np.testing.assert_allclose(native["intensity"], ase_result["intensity"], rtol=1e-10, atol=1e-12)


def test_excited_state_forces_differentiate_both_ase_energies():
    from ase import Atoms

    direction = np.array([1., 2., 3.]) / np.sqrt(14.)
    atoms = Atoms("H2", positions=[[0., 0., 0.], 0.74 * direction])
    atoms.calc = GxTB(excited_state=np.int64(1), etemp=0.)
    coordinates = atoms.positions.copy()
    forces = atoms.get_forces()
    assert np.min(np.abs(forces)) > 1.
    for h in (0.0008, 0.0004, 0.0002, 0.0001):
        for atom, axis in np.ndindex(forces.shape):
            energies = []
            for step in (-h, h):
                atoms.positions[:] = coordinates
                atoms.positions[atom, axis] += step
                energies.append(np.array([atoms.get_potential_energy(),
                                          atoms.get_potential_energy(force_consistent=True)]))
            np.testing.assert_allclose(-(energies[1] - energies[0]) / (2*h),
                                       forces[atom, axis], atol=0.0002, rtol=0.)


def test_excited_state_index_and_temperature_errors_do_not_cache_a_ground_energy():
    from ase import Atoms

    atoms = Atoms("H2", positions=[[0., 0., 0.], [0.74, 0., 0.]])
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="1-based"):
            GxTB(excited_state=value)
    with pytest.raises(ValueError, match="exceeds"):
        GxTB(excited_state=2, td_states=1)
    atoms.calc = GxTB(excited_state=3, td_states=3)
    for consistent in (False, True):
        with pytest.raises(ValueError, match="returned TD roots"):
            atoms.get_potential_energy(force_consistent=consistent)
        assert "energy" not in atoms.calc.results
    atoms.calc = GxTB(excited_state=1, etemp=300.)
    for consistent in (False, True):
        with pytest.raises(NotImplementedError, match="finite electronic temperature"):
            atoms.get_potential_energy(force_consistent=consistent)
        assert "free_energy" not in atoms.calc.results


@pytest.mark.parametrize("mask", [(True, True, False), (True, False, False)])
def test_bulk_tensor_properties_preserve_the_periodicity_mask(mask):
    from ase import Atoms

    for vacuum in (20., 35.):
        atoms = Atoms("H2", positions=[[0.,0.,0.], [0.74,0.,0.]], cell=[6.,7.,vacuum], pbc=mask)
        atoms.calc = GxTB()
        for name, method in (("dielectric_tensor", atoms.calc.get_dielectric_tensor),
                             ("born_effective_charges", atoms.calc.get_born_charges)):
            with pytest.raises(NotImplementedError, match="3D bulk") as dedicated:
                method(atoms=atoms)
            with pytest.raises(NotImplementedError) as standard:
                atoms.calc.get_property(name, atoms)
            assert str(standard.value) == str(dedicated.value)
            assert name not in atoms.calc.results


def test_exafs_parity(water_atoms):
    """EXAFS chi(k) and its R-space transform, native vs ASE.

    sigma^2 is SUPPLIED, which is what makes this parity test cheap: with it
    no Hessian and no SCF is run at all, so the comparison is of the wiring
    and of nothing else. The Hessian route is gated in Rust (tests/xafs.rs
    checks sigma^2 against the diatomic closed form to 4e-16), which is a
    stronger statement than native-vs-ASE equality of the same call.
    """
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    kwargs = dict(
        scattering=_FLAT_SCATTERING,
        sigma_squared=[0.004],
        k_min=3.0,
        k_max=12.0,
        k_step=0.25,
    )
    ase_result = calc.get_exafs(1, 0.9, 8.0, atoms=atoms, **kwargs)
    native = gxtb_native.exafs(numbers, positions, 1, 0.9, 8.0, **kwargs)
    assert_surface_parity(ase_result["k"], native["k"])
    assert_surface_parity(ase_result["chi"], native["chi"])
    assert_surface_parity(ase_result["r"], native["r"])
    assert_surface_parity(ase_result["chi_r_magnitude"], native["chi_r_magnitude"])
    assert ase_result["spectrum_text"] == native["spectrum_text"]
    assert ase_result["scattering_provenance"] == native["scattering_provenance"]
    # Each O-H path retains its own variance. The supplied shell value
    # applies to both, and their contributions add coherently at every k.
    distances = atoms.get_distances(0, [1, 2])
    paths = native["paths"]
    assert len(paths) == len(distances)
    np.testing.assert_allclose(sorted(p["distance_angstrom"] for p in paths), sorted(distances))
    assert all(p["element"] == 1 and p["degeneracy"] == 1.0 for p in paths)
    assert all(p["sigma_squared_angstrom2"] == 0.004 for p in paths)
    k = np.asarray(native["k"])
    expected = sum(
        0.9 * np.sin(2 * k * r) * np.exp(-2 * r / 8.0 - 2 * 0.004 * k**2) / (k * r**2)
        for r in distances
    )
    np.testing.assert_allclose(native["chi"], expected, rtol=1e-10, atol=1e-12)
    # The provenance obligation travels with the numbers, on both surfaces.
    assert any("SYNTHETIC" in line for line in native["scattering_provenance"])
    assert "provenance" in native["spectrum_text"]


def test_exafs_carries_the_hessian_solver_verdict():
    atoms = Atoms("FH", positions=np.array([[0, 0, 0], [1.48, 0.46, 0.63]]) * Bohr)
    numbers, positions = _molecular(atoms)
    options = {"scattering": _FLAT_SCATTERING, "k_step": 0.25}
    args = (numbers, positions, 1, 0.9, 8.0)
    independent = gxtb_native.hessian_report(numbers, positions, etemp=0.0)
    clean = gxtb_native.exafs(*args, **options, etemp=0.0)
    assert clean["hessian"]["converged"] is True and clean["converged"] is True
    assert clean["hessian"]["provenance"] == "Analytic"

    calc = GxTB(etemp=0.0, response_max_iterations=1)
    with pytest.warns(UserWarning, match=r"WARNING \[cpscf\]"):
        reference = gxtb_native.hessian_report(
            numbers, positions, etemp=0.0, response_max_iterations=1
        )
    with pytest.warns(UserWarning, match=r"WARNING \[cpscf\]"):
        capped = gxtb_native.exafs(*args, **options, etemp=0.0, response_max_iterations=1)
    with pytest.warns(UserWarning, match=r"WARNING \[cpscf\]"):
        converted = calc.get_exafs(1, 0.9, 8.0, atoms=atoms, **options)
    assert calc.converged is False
    for result in [capped, converted]:
        assert result["hessian"]["converged"] is False and result["converged"] is False
        assert result["hessian"]["provenance"] == reference["provenance"]
        assert result["hessian"]["max_cg_residual"] == reference["max_residual"]
        assert result["max_residual"] == reference["max_residual"] > independent["max_residual"]
        assert set(reference["warnings"]).issubset(result["warnings"])
        assert result["paths"][0]["sigma_squared_angstrom2"] > 0.0
    supplied_calc = GxTB(etemp=0.0, response_max_iterations=1)
    supplied = supplied_calc.get_exafs(
        1, 0.9, 8.0, atoms=atoms, sigma_squared=[0.004], **options
    )
    assert supplied["hessian"] is None
    assert supplied["converged"] is True and supplied_calc.converged is True
    assert calc.converged is False


def test_xanes_refusal_parity(water_atoms):
    """XANES refuses IDENTICALLY on both surfaces, naming the absent basis.

    This is the whole feature: g-xTB is valence-only, so the initial state of
    a core-level transition does not exist in it. The gate is that neither
    surface can be talked into returning a curve.
    """
    atoms = water_atoms.copy()
    calc = GxTB()
    with pytest.raises(NotImplementedError) as native_error:
        gxtb_native.xanes()
    with pytest.raises(NotImplementedError) as ase_error:
        calc.get_xanes(atoms=atoms)
    for message in (str(native_error.value), str(ase_error.value)):
        assert "a core basis for XANES" in message
        assert "VALENCE-ONLY" in message
        assert "MODEL LIMITATION" in message
    assert str(native_error.value) == str(ase_error.value)


#: feature id -> the test in this module that asserts its surface parity.
#: Read by :func:`test_every_wired_feature_is_claimed`; a Wired feature that is
#: in neither this map nor :data:`PARITY_EXEMPT` fails that test.
PARITY_COVERED = {
    "occupation-response": "test_response_diagnostics.py::test_occupation",
    "generalized-spectral-propagator": "test_response_diagnostics.py::test_uniform_spectral",
    "generalized-spectral-finite-q": "test_response_diagnostics.py::test_rectangular_spectral_and_screened",
    "generalized-screened-response": "test_response_diagnostics.py::test_rectangular_spectral_and_screened",
    "pbc-magnetism-verification": "test_response_diagnostics.py::test_synthetic_magnetism",
    "converse-nmr-shielding": "test_response_diagnostics.py::test_periodic_converse_nmr_public_entrances",
    "commensurate-magnetic-gamma-scf": "test_periodic_magnetic_gamma.py::test_magnetic_gamma_public_surfaces",
    "projected-direct-nmr-shielding": "test_periodic_projected_nmr.py::test_projected_direct_nmr_public_surfaces",
    "taylor-response": "test_response_diagnostics.py::test_field_taylor",
    "third-derivative-2n1": "test_response_diagnostics.py::test_third_field_assembly",
    "streamed-gradient": "test_response_diagnostics.py::test_streamed_gradient",
    "exafs": "test_exafs_parity",
    "nexafs": "test_nexafs_parity",
    "ionic-attachment-excitations": "test_ionic_virtual_orbitals.py::test_hydrogen_attachment_absorption_against_lyman_alpha",
    "ionic-parent-excitations": "test_ionic_virtual_orbitals.py::test_h2_parent_absorption_against_independent_determinants",
    "ionic-energy-gradient": "test_ionic_virtual_orbitals.py::test_ionic_nuclear_gradient_interfaces",
    "ionic-energy-hessian": "test_ionic_virtual_orbitals.py::test_ionic_nuclear_hessian_interfaces",
    "ionic-virtual-orbitals": "test_ionic_virtual_orbitals.py::test_h2_full_spin_spectrum_api_and_cli",
    "extended-excitations": "test_ionic_virtual_orbitals.py::test_augmented_h2_response_interfaces",
    "extended-energy-gradient": "test_ionic_virtual_orbitals.py::test_augmented_h2_gradient_interfaces",
    "extended-energy-hessian": "test_ionic_virtual_orbitals.py::test_augmented_h2_hessian_interfaces",
    "ionic-spin-orbit-excitations": "test_ionic_virtual_orbitals.py::test_fr_ionic_spin_orbit_interfaces",
    "ionic-two-component-excitations": "test_time_odd_and_ionic_surfaces.py::test_two_component_interfaces",
    "ionic-mcd-curie": "test_mcd_curie.py::test_degenerate_curie_spectrum_native_and_ase_match_pyo3",
    "molecular-mcd-curie": "test_molecular_mcd_curie.py::test_molecular_curie_native_ase_and_cli_match_pyo3",
    "xanes-refusal": "test_xanes_refusal_parity",
    "bfield": "test_magnetic_field_state_parity",
    "bfield-gradient": "test_magnetic_field_gradient_parity",
    "cubic-fc-along": "test_cubic_force_constants_along_parity",
    "quartic-fc-along": "test_quartic_force_constants_along_parity",
    "energy": "test_single_point_parity",
    "free-energy": "test_single_point_parity",
    "gradient": "test_single_point_parity",
    "charges": "test_single_point_parity",
    # design §18 periodic routes and §16 OBS routes.
    "phonon-thermo": "test_phonon_thermo_parity",
    "elastic-moduli": "test_elastic_moduli_parity",
    "equation-of-state": "test_equation_of_state_parity",
    "static-dielectric": "test_static_dielectric_parity",
    "electronic-structure": "test_electronic_structure_parity",
    "molecular-multipole": "test_molecular_multipole_parity",
    "multipole-gradient": "test_multipole_gradient_parity",
    "orbital-energy-gradients": "test_orbital_energy_gradients_parity",
    "frontier-gap-gradient": "test_frontier_gap_gradient_parity",
    "conceptual-dft": "test_conceptual_dft_parity",
    "spin-conceptual-dft": "test_spin_conceptual_dft_parity",
    "dipole": "test_single_point_parity",
    "orbitals": "test_orbitals_parity",
    "periodic-energy": "test_periodic_energy_and_stress_parity",
    "stress": "test_periodic_energy_and_stress_parity",
    "periodicity-mask": "test_reduced_periodicity_parity",
    "hessian": "test_hessian_parity",
    "nn-hessian": "test_nn_hessian_surface_parity",
    "nn-periodic": "test_nn_periodic.py::test_native_and_ase_share_one_nn_surface_in_a_cell",
    "nn-spectra": "test_nn_spectra_surface_parity",
    "vcd": "test_circular_dichroism.py::test_vcd_raw_native_ase_parity",
    "floquet-spectrum": "test_floquet.py::test_public_water_observables_and_ase_units",
    "floquet-dynamics": "test_floquet_drives.py::test_pulse_with_dc_and_incommensurate_tones",
    "floquet-multitone": "test_floquet_drives.py::test_stationary_multicolor_and_sampling_rejections",
    "floquet-geometry": "test_floquet_surface.py::test_cartesian_hessian_and_illuminated_path",
    "floquet-scc": "test_floquet_geometry_scc.py::test_periodic_scc_ase_matches_native",
    "hypermagnetizability": "test_hypermagnetizability.py::test_pure_magnetic_fourth_raw_native_and_ase_parity",
    "frequencies": "test_frequencies_parity",
    "hessian-report": "test_hessian_report_parity",
    "periodic-hessian": "test_periodic_hessian_parity",
    "frequencies-report": "test_hessian_report_parity",
    # The six design §2.2 response-solver controls: one test sets all six on the
    # GxTB constructor and as native keywords and compares the tensors bit for
    # bit, with a non-vacuity leg that the loosened solve differs from the
    # default one.
    "response_max_iterations": "test_response_solver_control_parity",
    "response_tolerance": "test_response_solver_control_parity",
    "response_accept_residual": "test_response_solver_control_parity",
    "response_divergence_factor": "test_response_solver_control_parity",
    "response_min_denominator": "test_response_solver_control_parity",
    "response_preconditioner_floor": "test_response_solver_control_parity",
    "ir-raman": "test_vibrational_spectra_parity",
    "analytic-raman": "test_vibrational_spectra_parity",
    "polarizability": "test_polarizability_parity",
    "excitations": "test_excitations_parity",
    "td-state-gradient": "test_td_state_gradient_parity",
    "td-ecd": "test_td_ecd_parity",
    "ecd-spectrum": "test_circular_dichroism.py::test_ecd_from_existing_sticks_and_ase_parity",
    "nmr-spectrum": "test_circular_dichroism.py::test_nmr_from_water_shieldings_and_ase_parity",
    "beta": "test_beta_parity",
    "gamma": "test_gamma_parity",
    "anharm": "test_anharm_parity",
    "response-save": "test_response_save_parity",
    "hyperfine": "test_hyperfine_parity",
    "elastic": "test_elastic_parity",
    "opt-fixed-cell": "test_opt_fixed_cell_parity",
    "cell-opt": "test_cell_opt_parity",
    "phonons": "test_phonons_parity",
    "phonons-band": "test_phonon_band_parity",
    "born-charges": "test_born_charges_parity",
    "born-charges-dfpt": "test_born_charges_dfpt_parity",
    "dielectric-tensor": "test_dielectric_tensor_parity",
    "quantum-metric": "test_quantum_metric_parity",
    "periodic-beta": "test_periodic_hyperpolarizability_parity",
    "periodic-raman": "test_periodic_raman_parity",
    "dielectric-q": "test_dielectric_at_q_parity",
    "berry-polarization": "test_berry_polarization_parity",
    "bands": "test_bands_and_dos_parity",
    "dos": "test_bands_and_dos_parity",
    "molden": "test_molden_parity",
    "dc": "test_dc_parity",
    "efield": "test_efield_parity",
    "solvent": "test_solvent_parity",
    "cpcmx": "test_cpcmx_parity",
    "nn_model": "test_nn_model_parity",
    "feature-registry": "test_feature_registry_parity",
    # surface wiring.
    "piezoelectric-tensor": "test_piezoelectric_tensor_parity",
    "spin-susceptibility": "test_spin_susceptibility_parity",
    #: recovered from a worktree whose merge dropped its file, then
    # wired across all three surfaces.
    "pauli-spin-susceptibility": "test_pauli_susceptibility_parity",
    "fermi-contact-couplings": "test_fermi_contact_couplings_parity",
    # surface wiring (design §8.3 and §9.2).
    "spin-spin-couplings": "test_spin_spin_couplings_parity",
    "nmr-shielding": "test_nmr_shieldings_parity",
    "dynamic-polarizability": "test_dynamic_polarizability_parity",
    "lanczos-spectrum": "test_lanczos_spectrum_parity",
    "orbitals-save": "test_orbitals_save_parity",
    # surface wiring.
    "periodic-dc": "test_periodic_dc_parity",
    "dc-stress": "test_dc_stress_parity",
    "analytic-cubic-fc": "test_analytic_cubic_force_constants_parity",
    "analytic-cubic-fc-along": "test_analytic_cubic_force_constants_along_parity",
    "analytic-cubic-fc-block": "test_analytic_cubic_force_constants_block_parity",
    "analytic-quartic-fc": "test_analytic_quartic_force_constants_parity",
    "analytic-quartic-fc-block": "test_analytic_quartic_force_constants_block_parity",
    "analytic-quartic-fc-tensor": "test_analytic_quartic_force_constants_tensor_parity",
    # magnetic wave: refusal-only observables whose parity is the
    # identical typed error on both surfaces.
    "cotton-mouton": "test_cotton_mouton_parity",
    "mcd": "test_mcd_parity",
    "td-ecd-giao": "test_td_ecd_giao_parity",
    "magnon": "test_magnon_parity",
    #: the dynamic beta and the SOC chain (spin-orbit coupling in the spinor Fock, the Dzyaloshinskii-Moriya interaction, magnetic anisotropy and
    # the spiral surfaces).
    "dynamic-beta": "test_dynamic_beta_parity",
    "spin-orbit": "test_spin_orbit_parity",
    "lab-frame-spin-spiral": "test_spin_spiral_and_dmi_parity",
    "dmi": "test_spin_spiral_and_dmi_parity",
    "magnetic-anisotropy": "test_magnetic_anisotropy_parity",
    "g-tensor": "test_g_tensor_parity",
    "magnetoelectric": "test_magnetoelectric_parity",
    "magneto-optical": "test_magneto_optical_parity",
    "spinor-polarizability": "test_spinor_dynamic_polarizability_parity",
    "broken-symmetry-exchange": "test_broken_symmetry_exchange_parity",
    "optical-activity": "test_optical_activity_parity",
    "roa": "test_roa_parity",
    #: the Wired rows the merged trunk carried without a claim.
    "magnetizability": "test_magnetizability_parity",
    "magnetizability-gradient": "test_magnetizability_gradient_parity",
    "stability": "test_stability_parity",
    "unrestricted": "test_unrestricted_parity",
    "td-hessian": "test_td_hessian_parity",
    "elastic-fd": "test_elastic_fd_parity",
    "effective-mass": "test_effective_mass_parity",
    "boltzmann-transport": "test_boltzmann_transport_parity",
    "wannier-flow": "test_wannier_flow_parity",
    "quantum-hall": "test_quantum_hall_parity",
    "hall-conductivity": "test_crystal_hall.py::test_crystal_hall_on_three_public_surfaces",
    "vibronic-absorption": "test_vibronic_absorption.py::test_thermal_hydrogen_band_on_native_and_ase",
    #: the Berry curvature dipole (the Berry curvature dipole).
    "berry-dipole": "test_berry_dipole_parity",
    #: MRSF-g-xTB (theory §31) on the CH2 triplet.
    "roks": "test_roks_parity",
    "roks-hessian": "test_roks_hessian_parity",
    "periodic-roks": "test_restricted_open_surfaces.py::test_roks_on_a_kpoint_mesh",
    "gks": "test_molecular_gks.py::test_molecular_gks_surfaces",
    "gks-gradient": "test_molecular_gks.py::test_molecular_gks_surfaces",
    "gks-hessian": "test_molecular_gks.py::test_molecular_gks_surfaces",
    "gks-spin-weights": "test_molecular_gks.py::test_real_noncollinear_spin_weights",
    "gks-soc": "test_molecular_gks.py::test_thermal_soc_molecular_gks_surfaces",
    "periodic-gks": "test_molecular_gks.py::test_periodic_gks_bloch_surface_parity",
    "gks-stress": "test_restricted_open_surfaces.py::test_gks_stress_dipole_and_stability",
    "periodic-gks-orbital-magnetization": (
        "test_molecular_gks.py::test_projected_spinor_orbital_magnetization_surfaces"
    ),
    "mrsf": "test_mrsf_parity",
    "mrsf-state": "test_mrsf_parity",
    "mrsf-hessian": "test_mrsf_hessian_parity",
}


# --------------------------------------------------------------------------
# design §18 periodic routes and §16 OBS routes
# --------------------------------------------------------------------------


def test_phonon_thermo_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    calc = GxTB(phonon_replication=(1, 1, 1))
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.get_phonon_thermodynamics(atoms, imaginary="exclude")
    native = gxtb_native.phonon_thermodynamics(
        numbers, positions, cell, replication=[1, 1, 1], imaginary="exclude"
    )
    assert_surface_parity(ase_result["free_energy"], (np.asarray(native["free_energy"]) * (Hartree)))
    assert_surface_parity(ase_result["heat_capacity"], (np.asarray(native["heat_capacity"]) * (Hartree)))
    assert ase_result["zero_point_energy"] == (np.asarray(native["zero_point_energy"]) * (Hartree))


def test_elastic_moduli_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.get_elastic_moduli(atoms)
    native = gxtb_native.elastic_moduli(numbers, positions, cell)
    assert ase_result["stable"] == native["stable"]
    assert_surface_parity(
        ase_result["stability_eigenvalues"], (np.asarray(native["stability_eigenvalues"]) * (Hartree/Bohr**3)), floor=1.0e-6
    )
    if native["stable"]:
        assert_surface_parity(
            [ase_result["moduli"]["bulk_hill"]], [(native["moduli"]["bulk_hill"] * Hartree/Bohr**3)]
        )


def test_equation_of_state_parity(hydrogen_atoms):
    """Both surfaces fit the same E(V), or refuse for the same reason.

    An H2 box's scan need not bracket a bound minimum, and the route refuses
    rather than reporting an extrapolated `V0`. That refusal is still a
    parity statement: the two surfaces must agree about it, and must name the
    reason rather than failing bare.
    """
    atoms = hydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    try:
        native = gxtb_native.equation_of_state(numbers, positions, cell)
    except (ValueError, RuntimeError) as native_error:
        with pytest.raises((ValueError, RuntimeError)) as ase_error:
            calc.get_equation_of_state(atoms)
        assert str(ase_error.value) == str(native_error)
        assert "minimum" in str(native_error)
        # Rebuild the E(V) curve at fixed fractional coordinates and locate
        # every stationary point in the Eulerian strain coordinate.
        scales = np.linspace(0.97, 1.03, 7)
        eta = scales ** -2
        energies = [
            gxtb_native.periodic_single_point(numbers, positions * s, cell * s)["energy"]
            for s in scales
        ]
        curve = np.polynomial.Polynomial.fit(eta, energies, 3)
        minima = [r.real for r in curve.deriv().roots()
                  if abs(r.imag) < 1e-10 and curve.deriv(2)(r.real) > 0]
        assert not any(min(eta) <= r <= max(eta) for r in minima)
        return
    ase_result = calc.get_equation_of_state(atoms)
    assert_surface_parity(ase_result["energies"], np.asarray(native["energies"]) * Hartree)
    assert_surface_parity(
        [ase_result["birch_murnaghan"]["b0"]], [native["birch_murnaghan"]["b0"]]
    )


def test_static_dielectric_parity(hydrogen_atoms):
    """Both surfaces either produce the same tensor or refuse for the same
    reason (a soft optical mode on this fixture is a legitimate refusal)."""
    atoms = hydrogen_atoms.copy()
    calc = GxTB(phonon_replication=(1, 1, 1))
    numbers, positions, cell = _periodic(atoms)
    try:
        native = gxtb_native.static_dielectric(
            numbers, positions, cell, 1.5, replication=[1, 1, 1]
        )
    except (ValueError, RuntimeError) as native_error:
        with pytest.raises((ValueError, RuntimeError)) as ase_error:
            calc.get_static_dielectric(1.5, atoms=atoms)
        assert "soft-mode floor" in str(native_error)
        assert "soft-mode floor" in str(ase_error.value)
        return
    ase_result = calc.get_static_dielectric(1.5, atoms=atoms)
    assert_surface_parity(ase_result["epsilon_static"], native["epsilon_static"])
    assert_surface_parity(ase_result["lst_ratio"], native["lst_ratio"])


def test_electronic_structure_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_electronic_structure(atoms)
    native = gxtb_native.electronic_structure(numbers, positions)
    assert_surface_parity(ase_result["overlap"], native["overlap"])
    assert_surface_parity(ase_result["density"], native["density"])
    assert_surface_parity(
        ase_result["mulliken"]["atomic_charges"], native["mulliken"]["atomic_charges"]
    )
    assert ase_result["electron_count"] == native["electron_count"]


def test_molecular_multipole_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_molecular_multipole(2, atoms=atoms)
    native = gxtb_native.molecular_multipole(numbers, positions, 2)
    assert_surface_parity(ase_result["tensor"], np.asarray(native["tensor"])*Bohr**2)
    assert ase_result["metric_regularizer_leak"] == native["metric_regularizer_leak"]


def test_multipole_gradient_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_multipole_gradient(1, atoms=atoms, convention="cartesian")
    native = gxtb_native.multipole_gradient(numbers, positions, 1, convention="cartesian")
    assert_surface_parity(ase_result["derivatives"], native["derivatives"])
    assert ase_result["converged"] == native["converged"]


def test_orbital_energy_gradients_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_orbital_energy_gradients(atoms)
    native = gxtb_native.orbital_energy_gradients(numbers, positions)
    assert_surface_parity(ase_result["gradients"], (np.asarray(native["gradients"]) * (Hartree/Bohr)))
    assert ase_result["has_degeneracy"] == native["has_degeneracy"]


def test_frontier_gap_gradient_parity(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_frontier_gap_gradient(atoms)
    native = gxtb_native.frontier_gap_gradient(numbers, positions)
    assert_surface_parity(ase_result["gradient"], (np.asarray(native["gradient"]) * (Hartree/Bohr)))
    assert ase_result["gap"] == (np.asarray(native["gap"]) * (Hartree))


def test_the_cphf_getters_refuse_a_configured_solvent(water_atoms):
    """A configured ALPB solvent is REFUSED by the three CPHF getters rather
    than dropped: the analytic dP/dR behind them has no solvation term, and a
    vacuum gradient under a solvated name is a different number."""
    atoms = water_atoms.copy()
    calc = GxTB(solvent="water")
    for getter in (
        lambda: calc.get_multipole_gradient(1, atoms=atoms),
        lambda: calc.get_orbital_energy_gradients(atoms),
        lambda: calc.get_frontier_gap_gradient(atoms),
    ):
        with pytest.raises(ValueError, match="no solvation"):
            getter()


def test_magnetic_field_state_parity(water_atoms):
    """design §8.1: the finite-B SCF, molecular.

    This test exists because its ABSENCE hid a live break: `bfield` was
    registered Wired on all three surfaces while `get_magnetic_field_state`
    raised ``TypeError: magnetic_field() got an unexpected keyword argument
    'solvent'`` on EVERY call, because the generic SCF conditions were
    splatted into an entry point that takes no solvation. Nothing caught it —
    the registry only checks that the names exist.
    """
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    field = [0.0, 0.0, 0.05]
    ase_result = calc.get_magnetic_field_state(field, atoms=atoms)
    native = gxtb_native.magnetic_field(numbers, positions, field)
    assert_surface_parity([ase_result["total"]], [(np.asarray(native["total"]) * (Hartree))])
    assert_surface_parity([ase_result["magnetic"]], [(np.asarray(native["magnetic"]) * (Hartree))])
    assert ase_result["phase_model"] == native["phase_model"]
    # The Hermiticity defect is MEASURED and asserted, never symmetrised away
    # (design §8.1 N3) -- so read it rather than trusting the energy alone.
    assert abs(native["hermiticity_defect"]) < 1.0e-10

    # A configured solvent must be REFUSED, not dropped: the finite-B SCF is a
    # different Hamiltonian and carries no solvation operator, so a silently
    # ignored solvent would return gas-phase numbers under a solvent label.
    solvated = GxTB()
    solvated.solvent = "water"
    with pytest.raises(ValueError, match="solvation is not supported"):
        solvated.get_magnetic_field_state(field, atoms=atoms)


def test_magnetic_field_gradient_parity(water_atoms, methyl_atoms):
    """design §8.2 (the imaginary response and magnetizability): ``dE(B)/dR``, RESTRICTED and OPEN SHELL.

    Two runs, because the open-shell path is a different assembly and not a
    keyword: water for the restricted one, the CH3 RADICAL with ``uhf=1`` for
    the collinear open-shell one. The second is the reason this test exists at
    all -- ``bfield`` shipped Wired on three surfaces while
    ``get_magnetic_field_state`` raised ``TypeError`` on every call, because
    nothing compared the surfaces; the gradient getter takes the same
    solvation-free entry point and would fail the same way.

    The per-leg vectors are compared too, not just the total. They are the
    whole content of the difference from a field-free gradient, so a surface
    that returned the right total from the wrong legs -- or dropped a leg on
    one side -- would pass a total-only comparison.
    """
    # A PLANAR molecule only sees the component of `B` PERPENDICULAR to its
    # plane. The Peierls phase is `θ_μν = (1/2c) B·(R_μ × R_ν)`, and for a
    # planar molecule every `R_μ × R_ν` lies along the plane NORMAL, so an
    # in-plane `B` gives `θ ≡ 0` and the phase legs are structurally zero.
    #
    # This fixture's water lies in the yz plane (every x is 0) and the CH3
    # radical lies in xy, so their normals are DIFFERENT axes. Using one field
    # direction for both is exactly how this test first failed: with
    # `B = (0, 0, 0.05)` the water half compared nine zeros and the
    # non-vacuity guard in `assert_surface_parity` refused it. Each half now
    # gets the normal of its own molecule, and the zero case is kept below as
    # an identity rather than being avoided.
    restricted_field = [0.05, 0.0, 0.0]  # ⊥ the yz water plane
    field = [0.0, 0.0, 0.05]  # ⊥ the xy methyl plane

    # (1) RESTRICTED.
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_magnetic_field_gradient(restricted_field, atoms=atoms)
    native = gxtb_native.magnetic_field_gradient(numbers, positions, restricted_field)
    assert native["open_shell"] is False
    assert_surface_parity([ase_result["energy"]], [(np.asarray(native["energy"]) * (Hartree))])
    assert_surface_parity(ase_result["gradient"], (np.asarray(native["gradient"]) * (Hartree/Bohr)))
    assert_surface_parity(ase_result["forces"], (np.asarray(native["forces"]) * (Hartree/Bohr)))
    for leg in ("phase_leg", "acp_phase_leg", "tmag_leg"):
        assert_surface_parity(ase_result[leg], np.asarray(native[leg]) * Hartree/Bohr)
    # `forces` is the NEGATION of the gradient, in Hartree/bohr on BOTH
    # surfaces -- this getter deliberately does not convert to eV/Angstrom.
    assert np.allclose((np.asarray(native["forces"]) * (Hartree/Bohr)), -np.asarray((np.asarray(native["gradient"]) * (Hartree/Bohr))), rtol=0, atol=0)
    # NON-VACUITY, stated per LEG: the phase legs are the whole content of the
    # difference from a field-free gradient, and they are what an in-plane `B`
    # would have zeroed. Asserting only `tmag_leg` (below) would have let the
    # original in-plane field through, because `T^mag` survives it.
    assert np.max(np.abs(native["phase_leg"])) > 1e-12, (
        "the pair-local phase leg is flat, so its comparison above was vacuous"
    )

    # THE IDENTITY the first version of this test tripped over, kept as a gate:
    # an IN-PLANE field gives `B·(R_μ × R_ν) = 0` for every pair of a planar
    # molecule, so the pair phase is `exp(0)` and the phase LEGS collapse.
    #
    # Not asserted as an exact zero, and the reason is worth stating: the leg
    # is not a skipped branch but a CANCELLING PRODUCT. `dθ/dR` is itself
    # non-zero here (`∂(R_μ × R_ν)_z/∂x_μ = y_ν ≠ 0`); what vanishes is the
    # `sin θ` that multiplies it. So the result is round-off about zero, not a
    # literal zero, and the honest statement is a RATIO against the same leg
    # with the field turned perpendicular. MEASURED: 1.734e-38 in plane.
    in_plane = gxtb_native.magnetic_field_gradient(
        numbers, positions, [0.0, 0.0, 0.05]
    )
    perpendicular_scale = np.max(np.abs(native["phase_leg"]))
    for leg in ("phase_leg", "acp_phase_leg"):
        worst = np.max(np.abs(in_plane[leg]))
        assert worst <= 1.0e-20 * perpendicular_scale, (
            f"an in-plane B must collapse the Peierls {leg} on a planar "
            f"molecule; got {worst:.3e} against {perpendicular_scale:.3e} "
            "with the field perpendicular"
        )
    assert np.max(np.abs(in_plane["tmag_leg"])) > 1e-12, (
        "T^mag is not a pair phase and must survive an in-plane field -- if it "
        "vanished too, the collapse above would be about the field being "
        "ignored rather than about the geometry"
    )

    # NON-VACUITY: the finite-B legs are not nine zeros, so the comparison is
    # about numbers.
    assert np.max(np.abs(native["tmag_leg"])) > 1e-12
    assert native["converged"]
    # design §2.2: the provenance reaches the surface, and `converged = False`
    # with `Analytic` is unrepresentable here -- an unconverged finite-B SCF is
    # REFUSED rather than differentiated, so this key is 'Analytic' or the call
    # raised.
    assert native["provenance"] == "Analytic"
    assert ase_result["provenance"] == native["provenance"]

    # (2) OPEN SHELL. The three spin-Zeeman vectors exist only here.
    radical = methyl_atoms.copy()
    calc = GxTB(uhf=1)
    numbers, positions = _molecular(radical)
    ase_open = calc.get_magnetic_field_gradient(field, atoms=radical)
    native_open = gxtb_native.magnetic_field_gradient(
        numbers, positions, field, uhf=1
    )
    assert native_open["open_shell"] is True, (
        "a closed-shell reference makes the spin-Zeeman comparison below vacuous"
    )
    assert_surface_parity([ase_open["energy"]], [(np.asarray(native_open["energy"]) * (Hartree))])
    assert_surface_parity(ase_open["gradient"], (np.asarray(native_open["gradient"]) * (Hartree/Bohr)))
    for leg in ("zeeman_integral_leg", "zeeman_pulay_leg"):
        assert_surface_parity(ase_open[leg], np.asarray(native_open[leg]) * Hartree/Bohr)
    assert_surface_parity(
        [ase_open["spin_zeeman_energy"]], [(np.asarray(native_open["spin_zeeman_energy"]) * (Hartree))]
    )
    assert ase_open["spin_energy"] == (np.asarray(native_open["spin_energy"]) * (Hartree))
    # The two spin-Zeeman halves CANCEL -- the block's energy is
    # `shift*(N_alpha - N_beta)`, a constant in the geometry -- and both are
    # resolvably non-zero, so the cancellation is a statement about numbers.
    integral = np.asarray(native_open["zeeman_integral_leg"])
    pulay = np.asarray(native_open["zeeman_pulay_leg"])
    phase = np.asarray(native_open["zeeman_phase_leg"])
    assert np.max(np.abs(integral)) > 1e-8, (
        "the spin-Zeeman leg is flat on this fixture, so the comparison is vacuous"
    )
    assert np.max(np.abs(integral + phase + pulay)) < 1e-12 * np.max(np.abs(integral))
    assert (np.asarray(native_open["spin_zeeman_energy"]) * (Hartree)) < 0.0
    assert native_open["converged"]

    # A configured solvent is REFUSED, not dropped: the finite-B SCF carries no
    # solvation operator, so a silently ignored solvent would return gas-phase
    # forces under a solvent label.
    solvated = GxTB()
    solvated.solvent = "water"
    with pytest.raises(ValueError, match="solvation is not supported"):
        solvated.get_magnetic_field_gradient(restricted_field, atoms=atoms)


@slow
def test_cubic_force_constants_along_parity(hydrogen_atoms):
    """design §13 Φ⁽³⁾ block/direction: two supercell Hessians per probe."""
    atoms = hydrogen_atoms.copy()
    calc = GxTB(phonon_replication=(1, 1, 1))
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.get_cubic_force_constants_along([0], atoms=atoms)
    native = gxtb_native.cubic_force_constants_along(
        numbers, positions, cell, [0], replication=[1, 1, 1]
    )
    assert_surface_parity(ase_result["blocks"], native["blocks"])
    # `None` and `0.0` are DIFFERENT answers here: a lone coordinate probe
    # cross-checks nothing, and an unchecked residual is not a clean one.
    assert ase_result["integrability_residual"] == native["integrability_residual"]
    assert ase_result["integrability_checked"] == native["integrability_checked"]


@slow
def test_quartic_force_constants_along_parity(hydrogen_atoms):
    """design §13 Φ⁽⁴⁾ block/direction: an EQUAL pair costs two plus a shared centre."""
    atoms = hydrogen_atoms.copy()
    calc = GxTB(phonon_replication=(1, 1, 1))
    numbers, positions, cell = _periodic(atoms)
    pairs = [[0, 0]]
    ase_result = calc.get_quartic_force_constants_along(pairs, atoms=atoms)
    native = gxtb_native.quartic_force_constants_along(
        numbers, positions, cell, pairs, replication=[1, 1, 1]
    )
    assert_surface_parity(ase_result["blocks"], native["blocks"])
    assert ase_result["integrability_residual"] == native["integrability_residual"]
    assert ase_result["hessian_evaluations"] == native["hessian_evaluations"]


# --------------------------------------------------------------------------
# surface wiring: The piezoelectric response piezoelectricity, the design §9 spin
# response, α(ω) and the orbital JSON export.
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lih_chain_atoms():
    """The POLAR LiH chain of ``tests/piezoelectric.rs``, ONE geometry.

    A chain along ``x`` with vacuum in ``y`` and ``z``, so ``P_x`` is
    determined by the ``x`` string alone and is resolvably non-zero. The Rust
    gate, the ``cli_golden_piezo`` case and this parity test all run THIS
    fixture, which is what makes :data:`RUST_PIEZO_CLAMPED_XX` below a
    comparable number rather than a similar one.

    Built in Bohr and multiplied by ``ase.units.Bohr`` so the ``/ Bohr`` in
    :func:`_periodic` lands back on the exact Bohr values the Rust side uses;
    the test asserts that round trip rather than assuming it.
    """
    return Atoms(
        "LiH",
        positions=np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]) * Bohr,
        cell=np.diag([8.0, 16.0, 16.0]) * Bohr,
        pbc=True,
    )


#: ``e_clamped[x][xx]`` (e/bohr²) of the LiH chain on the ``[3, 1, 1]`` torus
#: with the NORMAL strains only, produced by the RUST entry point
#: (``elastic::piezo::piezoelectric_tensor``) and read out of the checked-in
#: ``tests/cli_golden/piezo/piezo.txt``.
#:
#: Python and ASE are compared to each other AND to this: two wrappers over one
#: library agreeing proves the wrappers agree, not that either reproduces the
#: library. A third number, produced by a different surface on the same
#: geometry, is what closes that.
def _rust_piezo_clamped_xx() -> float:
    """Read the value from the checked-in golden file itself: a copied
    constant drifted from it by 2.3e-5 relative once the golden was
    regenerated, and the gate then failed on the copy, not on the code."""
    golden = Path(__file__).resolve().parents[2] / "tests/cli_golden/piezo/piezo.txt"
    lines = golden.read_text(encoding="utf-8").splitlines()
    row = lines[lines.index("# block clamped e / e*bohr^-2") + 1]
    return float(row.split()[0])


RUST_PIEZO_CLAMPED_XX = _rust_piezo_clamped_xx()

#: The Voigt columns the Rust fixture probes. A chain with vacuum has its
#: vacuum vectors TILTED by a shear, which makes the determined ``P_x`` row
#: undetermined on those columns — the route reports that rather than filling
#: it in, and the gate wants determined numbers.
PIEZO_NORMAL_COLUMNS = [True, True, True, False, False, False]


def test_piezoelectric_tensor_parity(lih_chain_atoms):
    """the piezoelectric response: Rust, Python and ASE on one LiH chain."""
    atoms = lih_chain_atoms.copy()
    calc = GxTB(dfpt_replication=(3, 1, 1))
    numbers, positions, cell = _periodic(atoms)
    # The geometry the three surfaces share, asserted rather than assumed: the
    # Angstrom round trip must land back on the exact Bohr values, or the
    # comparison against the Rust number below is a comparison of two
    # different chains.
    np.testing.assert_array_equal(
        positions, np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    )
    np.testing.assert_array_equal(cell, np.diag([8.0, 16.0, 16.0]))

    ase_result = calc.get_piezoelectric_tensor(atoms, columns=PIEZO_NORMAL_COLUMNS)
    native = gxtb_native.piezoelectric_tensor(
        numbers,
        positions,
        cell,
        replication=[3, 1, 1],
        columns=PIEZO_NORMAL_COLUMNS,
    )
    for key in ("clamped", "clamped_c_per_m2", "phase_leg", "aes_leg", "improper"):
        assert_surface_parity(ase_result[key], np.asarray(native[key]) * (1 if key.endswith("_c_per_m2") else 1/Bohr**2))
    # The third surface. rtol 1e-10 on a number whose two ends were computed by
    # the Rust entry point and by the PyO3 one over the same library call.
    assert ase_result["clamped"].shape == (3, 6)
    np.testing.assert_allclose(
        ase_result["clamped"][0][0], RUST_PIEZO_CLAMPED_XX / Bohr**2, rtol=1e-10, atol=0.0
    )
    np.testing.assert_allclose(
        native["clamped"][0][0], RUST_PIEZO_CLAMPED_XX, rtol=1e-10, atol=0.0
    )
    # Resolvably non-zero, so the agreement above is not agreement on zero.
    assert abs(RUST_PIEZO_CLAMPED_XX) > 1e-6

    # The determination mask is the load-bearing part of this result: rows y
    # and z carry NO string on a [3, 1, 1] torus and are left at zero, and the
    # shear columns were not probed. Both surfaces must say so identically, or
    # one of them hands a caller zeros it cannot tell from symmetry zeros.
    np.testing.assert_array_equal(ase_result["determined"], native["determined"])
    np.testing.assert_array_equal(
        ase_result["column_determined"], native["column_determined"]
    )
    assert list(native["determined"]) == [True, False, False]
    assert list(native["column_determined"][0]) == PIEZO_NORMAL_COLUMNS
    assert not native["column_determined"][1].any()
    # The AES atomic-dipole leg is a REAL part of the tensor here, not a
    # rounding: a route that dropped it would still pass every symmetry gate,
    # so the parity test says how big it is.
    assert abs(native["aes_leg"][0][0]) > 0.3 * abs(native["clamped"][0][0])
    assert native["converged"] is True
    assert native["provenance"].startswith("FiniteDifference")
    # The warnings are the same on both surfaces, and `calc.warnings` is where
    # ASE puts them -- never `calc.results` (design §11c).
    assert native["warnings"]
    for line in native["warnings"]:
        assert line in calc.warnings
    assert "warnings" not in calc.results
    assert "converged" not in calc.results


@pytest.mark.parametrize("system,uhf", [("water", 0), ("methyl", 1)])
def test_spin_susceptibility_parity(water_atoms, methyl_atoms, system, uhf):
    """design §9.1 χ_spin on an RHF-triplet and a UHF reference."""
    atoms = (water_atoms if system == "water" else methyl_atoms).copy()
    calc = GxTB(uhf=uhf)
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_spin_susceptibility(atoms)
    native = gxtb_native.spin_susceptibility(numbers, positions, uhf=uhf)
    assert_surface_parity(ase_result["chi"], native["chi"])
    assert_surface_parity(ase_result["chi_atoms"], native["chi_atoms"])
    assert list(ase_result["shell_atoms"]) == list(native["shell_atoms"])
    assert ase_result["reference"] == native["reference"]
    assert native["reference"] == ("rhf-triplet" if uhf == 0 else "uhf")
    assert native["chi_atoms"].shape == (len(atoms), len(atoms))

    # design §9.1 gate (b), asserted AT THE PYTHON SURFACE and not only in Rust:
    # summing the local spin fields rebuilds the UNIFORM one, whose
    # occupied-virtual block vanishes, so Σ_A' χ(A,A') is exactly zero in exact
    # arithmetic. Scaled by max|χ|, because a residual bound quoted without the
    # scale of the thing it bounds says nothing.
    scale = native["max_abs"]
    assert scale > 1e-3, "χ is at the cancellation floor; the gate would be vacuous"
    assert native["sum_rule_residual"] <= 1e-10 * scale, (
        f"sum rule {native['sum_rule_residual']:.3e} exceeds 1e-10 * max|χ| "
        f"= {1e-10 * scale:.3e}"
    )
    assert ase_result["sum_rule_residual"] == native["sum_rule_residual"]
    # And the same for the Maxwell relation: χ is built asymmetrically, so this
    # is a measurement, not an identity the code imposed.
    assert native["symmetry_residual"] <= 1e-10 * scale
    # The diagonal is NEGATIVE (the perturbation raises the α levels where
    # h > 0) -- a sign a transposed or negated operator would flip.
    assert (np.diag(native["chi_atoms"]) < 0.0).all()
    assert native["converged"] is True


@pytest.mark.parametrize("etemp", [None, 10000.0])
def test_pauli_susceptibility_parity(water_atoms, etemp):
    """design §9.1's deferred UNIFORM chi = dM/dh, on both sides of kT = 0.

    Scalars, so parity is asserted with `==` rather than through
    `assert_surface_parity`: both surfaces call the same entry point on the
    same state, with no parallel reduction between them to move a last bit.
    """
    atoms = water_atoms.copy()
    calc = GxTB(etemp=etemp)
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_pauli_susceptibility(atoms)
    native = gxtb_native.pauli_susceptibility(numbers, positions, etemp=etemp)

    for key in (
        "chi",
        "independent_particle",
        "delta_mu",
        "delta_n_alpha",
        "delta_n_beta",
        "fermi_dos_alpha",
        "fermi_dos_beta",
        "diagonal_unknowns",
        "kt",
    ):
        assert ase_result[key] == native[key] * (Hartree if key in ("kt", "delta_mu") else 1), key

    if etemp is None:
        # An EXACT statement, not a tolerance: the uniform Zeeman operator has
        # no occupied-virtual block and integer occupations do not respond, so
        # the entry point returns 0.0 having solved nothing.
        assert native["kt"] == 0.0
        assert native["diagonal_unknowns"] == 0
        assert native["chi"] == 0.0
        assert native["independent_particle"] == 0.0
        return

    assert native["kt"] > 0.0
    if native["diagonal_unknowns"] == 0:
        # Water is strongly gapped, so even 10000 K may leave every occupation
        # pinned. That is a legitimate physical outcome and chi is then exactly
        # zero again -- but it must not be reported as if the kT > 0 identities
        # below had been exercised, so it is asserted and named instead.
        assert native["chi"] == 0.0
        pytest.skip("the reference is gapped at this etemp: no diagonal unknowns to respond")

    # delta_mu vanishes by the alpha/beta antisymmetry of the perturbation on a
    # restricted reference. It is MEASURED here -- that is why the surface
    # returns it at all rather than asserting it internally and dropping it.
    assert abs(native["delta_mu"]) <= 1e-10

    # Only the TOTAL N is held, with ONE shared multiplier, so the two channel
    # occupancies must move oppositely and cancel. This is the single
    # assertion that separates the Pauli constraint from the separately-fixed
    # one, where both would simply be zero.
    scale = max(abs(native["delta_n_alpha"]), abs(native["delta_n_beta"]), 1.0)
    assert abs(native["delta_n_alpha"] + native["delta_n_beta"]) <= 1e-8 * scale

    # In this sign convention a stable reference has chi >= 0.
    assert native["chi"] >= 0.0
    assert native["converged"] is True

    # And the coupled kernel must actually change the answer, or this test
    # would pass just as happily against a route that dropped it.
    assert native["independent_particle"] != native["chi"]


def test_fermi_contact_couplings_parity(water_atoms):
    """design §9.2, the FERMI-CONTACT channel only -- and it says so."""
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_fermi_contact_couplings(atoms)
    native = gxtb_native.fermi_contact_couplings(numbers, positions)
    assert len(native["pairs"]) == len(atoms) ** 2
    assert_surface_parity(
        [pair["fc"] for pair in ase_result["pairs"]],
        [pair["fc"] for pair in native["pairs"]],
    )
    assert_surface_parity(
        [pair["fc_j_hz"] for pair in ase_result["pairs"]],
        [pair["fc_j_hz"] for pair in native["pairs"]],
    )
    # THE POINT OF THE TYPED ABSENCE: three channels are deferred, so no pair
    # has a J. A surface that filled `j_hz` from the FC channel alone would be
    # the exact failure `ChannelValue` exists to prevent.
    for pair in native["pairs"]:
        assert pair["j_hz"] is None
        assert pair["is_complete"] is False
        for key in ("sd_deferred", "pso_deferred", "dso_deferred"):
            assert isinstance(pair[key], str) and pair[key]
    assert native["reference"] == "rhf-triplet"
    scale = native["fermi_contact_scale"]
    assert scale > 1e-10, "the FC channel is at the floor; the gate would be vacuous"
    assert native["fermi_contact_symmetry_residual"] <= 1e-8 * scale
    assert (
        ase_result["fermi_contact_symmetry_residual"]
        == native["fermi_contact_symmetry_residual"]
    )
    # The contact-density MODEL caveat rides on the result, on both surfaces:
    # the FC arithmetic is arbitrated against a finite-field oracle, but the
    # minimal valence basis has no nuclear cusp, and a bare number cannot say
    # which of those two a disagreement with experiment is.
    assert any(line.startswith("MODEL [j fc]") for line in native["warnings"])
    assert any(line.startswith("MODEL [j fc]") for line in ase_result["warnings"])
    assert native["converged"] is True


def test_spin_spin_couplings_parity(water_atoms):
    """design §9.2 (nuclear-moment perturbations and J coupling): the FULL four-channel J, every channel present."""
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_spin_spin_couplings(atoms)
    native = gxtb_native.spin_spin_couplings(numbers, positions)
    assert len(native["pairs"]) == len(atoms) * (len(atoms) - 1)
    for key in ("fc", "sd", "pso", "dso", "k_total", "j_hz", "j_anisotropy_hz"):
        assert_surface_parity(
            [pair[key] for pair in ase_result["pairs"]],
            [pair[key] for pair in native["pairs"]],
        )
    # Every channel is COMPUTED (a number, not a deferral) on a closed shell.
    for pair in native["pairs"]:
        for key in ("fc", "sd", "pso", "dso"):
            assert isinstance(pair[key], float)
        assert abs(pair["k_total"] - (pair["fc"] + pair["sd"] + pair["pso"] + pair["dso"])) <= (
            1e-12 * abs(pair["k_total"]) + 1e-30
        )
    # The TENSOR level: five channels (the FC-SD cross term included), the
    # total, and the antisymmetric part the PSO channel carries. The cross
    # term is traceless, so 1/3 tr(total) is the isotropic K the four scalar
    # channels sum to -- asserted here as well, because that identity is what
    # makes reporting both safe.
    for pair in native["pairs"]:
        tensors = pair["k_tensors_au"]
        assert tensors is not None
        for key in ("fc", "fc_sd_cross", "sd", "pso", "dso", "total"):
            block = np.asarray(tensors[key])
            assert block.shape == (3, 3)
        total = np.asarray(tensors["total"])
        pieces = sum(
            np.asarray(tensors[key]) for key in ("fc", "fc_sd_cross", "sd", "pso", "dso")
        )
        assert np.max(np.abs(total - pieces)) <= 1e-12 * np.max(np.abs(total))
        assert abs(np.trace(total) / 3.0 - pair["k_total"]) <= 1e-10 * abs(pair["k_total"])
        assert isinstance(tensors["antisymmetry"], float)
        j_tensor = np.asarray(pair["j_tensor_hz"])
        assert j_tensor.shape == (3, 3)
        assert abs(np.trace(j_tensor) / 3.0 - pair["j_hz"]) <= 1e-10 * abs(pair["j_hz"])
    # The MODEL caveat rides on EVERY result: no surface may report a
    # Fermi-contact number without the contact-density limitation beside it.
    assert any(line.startswith("MODEL [j fc]") for line in native["warnings"])
    assert any(line.startswith("MODEL [j fc]") for line in ase_result["warnings"])
    scale = max(abs(pair["j_hz"]) for pair in native["pairs"] if pair["j_hz"] is not None)
    assert native["symmetry_residual"] <= 1e-8 * scale
    grid = native["dso_grid"]
    assert grid is not None and len(grid["levels"]) == 3
    assert grid["levels"][-1]["electron_count_error"] <= 1e-8
    assert native["reference"] == "rhf-triplet"
    assert native["converged"] is True


def test_nmr_shieldings_parity(water_atoms):
    """design §8.3 (NMR integral families): sigma per nucleus, the split sums to the total."""
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_nmr_shieldings(atoms)
    native = gxtb_native.nmr_shieldings(numbers, positions)
    assert len(native["atoms"]) == len(atoms)
    for key in ("sigma_ppm", "sigma_iso_ppm", "anisotropy_ppm"):
        assert_surface_parity(
            [atom[key] for atom in ase_result["atoms"]],
            [atom[key] for atom in native["atoms"]],
        )
    for atom in native["atoms"]:
        total = np.asarray(atom["sigma_ppm"])
        pieces = (
            np.asarray(atom["diamagnetic_ppm"])
            + np.asarray(atom["giao_cross_ppm"])
            + np.asarray(atom["paramagnetic_ppm"])
        )
        assert np.max(np.abs(total - pieces)) <= 1e-9 * np.max(np.abs(total))
    # The two hydrogens of the symmetric water fixture are equivalent.
    hydrogens = [atom["sigma_iso_ppm"] for atom in native["atoms"] if atom["atomic_number"] == 1]
    assert len(hydrogens) == 2
    assert abs(hydrogens[0] - hydrogens[1]) <= 1e-6 * abs(hydrogens[0])
    assert native["converged"] is True


def test_dynamic_polarizability_parity(water_atoms):
    """design §10 (dynamic polarizability). `α(0)` IS the static tensor -- asserted with `==`."""
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    omegas = [0.0, 0.05]
    ase_results = calc.get_dynamic_polarizability(atoms, omegas=omegas)
    native = gxtb_native.dynamic_polarizability(numbers, positions, omegas)
    assert [entry["omega"] for entry in native] == omegas
    for ase_entry, native_entry in zip(ase_results, native):
        assert_surface_parity(ase_entry["tensor"], np.asarray(native_entry["tensor"]) * Bohr**3)
        assert ase_entry["isotropic"] == native_entry["isotropic"] * Bohr**3
        assert ase_entry["lowest_excitation"] == native_entry["lowest_excitation"] * Hartree

    # At ω = 0 the paired operator IS the static one: the frequency term is
    # SKIPPED rather than added as zero, the RHS and the preconditioner are the
    # static ones, and CG is deterministic. So this is BIT equality, not a
    # tolerance -- and an `==` here is what would catch a "harmless" refactor
    # that made the ω = 0 path merely equivalent.
    static = gxtb_native.polarizability(numbers, positions)
    assert (native[0]["tensor"] == static["tensor"]).all(), (
        "α(0) is not bit-identical to the static CPSCF tensor; the ω = 0 path "
        "must reduce to the static solve operation for operation"
    )
    assert (
        np.asarray(ase_results[0]["tensor"]) == calc.get_polarizability(atoms)
    ).all()
    # Dispersion is RESOLVABLE, so the two frequencies are not the same solve
    # wearing two labels.
    assert native[1]["isotropic"] > native[0]["isotropic"]
    assert native[0]["converged"] is True
    # ω₁ is a property of the REFERENCE, so it is the same at every frequency.
    assert native[0]["lowest_excitation"] == native[1]["lowest_excitation"]
    assert max(omegas) < native[0]["lowest_excitation"]


def test_lanczos_spectrum_parity(water_atoms):
    """One Krylov space on both surfaces, and the solve per frequency."""
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    omegas = [0.0, 0.2, 0.45, 1.1]
    width = 0.03
    native = gxtb_native.lanczos_spectrum(
        numbers, positions, omegas, width=width, tolerance=1.0e-9
    )
    assert native["converged"] is True
    assert native["vectors"] < native["dimension"] or native["max_residual"] < 1.0e-9
    ase_result = calc.get_lanczos_spectrum(
        [omega * Hartree for omega in omegas],
        width=width * Hartree,
        atoms=atoms,
        tolerance=1.0e-9,
    )
    for key, unit in (
        ("tensor", Bohr**3),
        ("tensor_imaginary", Bohr**3),
        ("cross_section", Bohr**2),
        ("poles", Hartree),
    ):
        np.testing.assert_allclose(ase_result[key], native[key] * unit, rtol=1.0e-9, atol=1.0e-9)
    solved = gxtb_native.dynamic_polarizability(numbers, positions, omegas, damping=width)
    for index, entry in enumerate(solved):
        np.testing.assert_allclose(native["tensor"][index], entry["tensor"], atol=1.0e-5)
        np.testing.assert_allclose(
            native["tensor_imaginary"][index], entry["tensor_imaginary"], atol=1.0e-5
        )


def test_quantum_metric_parity():
    """The metric on both surfaces and the sum rule that it fixes."""
    atoms = Atoms(
        "FH",
        positions=[[0.0, 0.03, 0.01], [0.75, 0.25, 0.5]],
        cell=[[3.0, 0, 0], [0.1, 4.2, 0], [0, 0.1, 4.0]],
        pbc=True,
    )
    calc = GxTB()
    grid = [2, 1, 1]
    cell = np.asarray(atoms.cell) / Bohr
    energies = np.linspace(0.005, 6.0, 1200)
    native = gxtb_native.quantum_metric(
        atoms.numbers, atoms.positions / Bohr, cell, grid, omegas=energies, width=0.02
    )
    ase_result = calc.get_quantum_metric(
        replication=grid, energies=energies * Hartree, width=0.02 * Hartree, atoms=atoms
    )
    for key, unit in (("metric", Bohr**2), ("k_metric", Bohr**2), ("conductivity", 1.0)):
        np.testing.assert_allclose(ase_result[key], native[key] * unit, rtol=1.0e-9, atol=1.0e-12)
    assert ase_result["electrons"] == native["electrons"] == 8
    np.testing.assert_allclose(native["k_metric"].mean(axis=0), native["metric"], atol=1.0e-12)
    np.testing.assert_allclose(
        native["conductivity_moment"], np.pi * native["metric"] / native["volume"], rtol=1.0e-12
    )
    # int Re sigma/w dw over the sampled range, the width small beside the gap.
    integrand = native["conductivity"] / energies[:, None, None]
    step = energies[1] - energies[0]
    integral = step * (integrand.sum(axis=0) - 0.5 * (integrand[0] + integrand[-1]))
    np.testing.assert_allclose(
        np.trace(integral), np.trace(native["conductivity_moment"]), rtol=3.0e-2
    )


def test_orbitals_save_parity(water_atoms, tmp_path):
    """The orbital JSON export: ONE writer, three surfaces, one file.

    Byte equality is the RIGHT bar here (as for ``test_molden_parity``): the
    CLI, ``gxtb_rs.save_orbitals`` and ``GxTB.save_orbitals`` all build the
    temperature-aware report with ``orbital_report_for_run`` and hand it to
    ``output::orbitals::write_orbital_report_json``. A difference would mean
    the surfaces fed the writer different states, not that a tolerance is due.
    """
    atoms = water_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_path = tmp_path / "ase.json"
    native_path = tmp_path / "native.json"
    assert calc.save_orbitals(ase_path, atoms) == str(ase_path)
    gxtb_native.save_orbitals(numbers, positions, str(native_path))
    assert ase_path.read_text() == native_path.read_text()

    # And it is the REPORT, not a re-serialisation of the arrays: the fields
    # that only the report route can supply must be in the file, or the export
    # has quietly become "dump what `orbitals` returned".
    import json

    payload = json.loads(ase_path.read_text())
    for key in (
        "electronic_kt_hartree",
        "density_max_deviation",
        "occupation_convention",
        "restricted_frontier",
    ):
        assert key in payload, f"{key!r} missing: this is not the report export"
    # The Fermi level is per channel and lives in the frontier block; its
    # presence is what separates the report export from a dump of the arrays.
    assert "fermi_level" in payload["restricted_frontier"]


# --------------------------------------------------------------------------
# surface wiring: periodic DC at Γ, the DC stress, and the three
# MOLECULAR ANALYTIC response tensors.
#
# Fixtures are deliberately the CHEAPEST that still exercise the route: the
# water cube of ``tests/dc_periodic.rs`` (one DC subsystem, where the
# reduction is exact) for the two DC routes, a diatomic for the analytic
# force constants — `(3N)^3/6` is 56 triples on H2 against 165 on water — and
# HF for hyper-Raman, because β vanishes identically on a centrosymmetric
# molecule and comparing two zeros proves nothing about the wiring.
# --------------------------------------------------------------------------


def test_periodic_dc_parity(water_cell_atoms):
    """Periodic DC at Γ: the free energy, the gradient and the DC bookkeeping."""
    atoms = water_cell_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.get_periodic_dc(atoms)
    native = gxtb_native.periodic_dc(numbers, positions, cell)

    assert_surface_parity([ase_result["free_energy"]], [(np.asarray(native["free_energy"]) * (Hartree))])
    assert_surface_parity([ase_result["energy"]], [(np.asarray(native["energy"]) * (Hartree))])
    assert_surface_parity(ase_result["gradient"], (np.asarray(native["gradient"]) * (Hartree/Bohr)))
    assert_surface_parity([ase_result["fermi_level"]], [(np.asarray(native["fermi_level"]) * (Hartree))])
    # The entropy term of a gapped system at 300 K is far below the
    # cancellation floor, and being at the floor on both sides is the whole
    # assertion there.
    assert_surface_parity(
        [ase_result["entropy_term"]],
        [(np.asarray(native["entropy_term"]) * (Hartree))],
        require_significant=False,
    )
    # The cell REACHED the route: a molecular run would carry no volume, and
    # the `_periodic_arrays` hop is the only place a unit error could hide.
    assert_surface_parity([ase_result["volume"]], [(np.asarray(native["volume"]) * (Bohr**3))])
    assert ase_result["volume"] == pytest.approx(1000.0*Bohr**3, rel=1e-12)
    # This fixture is the single-subsystem limit, which is what makes the
    # `dc_stress` test below an EXACT comparison rather than a tolerance.
    assert native["subsystems"] == 1
    # design §2.2 plumbing, on both surfaces.
    assert native["converged"] is True
    assert ase_result["converged"] is True
    assert calc.converged is True
    assert isinstance(native["warnings"], list)


def test_dc_stress_parity(water_cell_atoms):
    """The DC stress tensor and its pressure, native vs ASE."""
    atoms = water_cell_atoms.copy()
    calc = GxTB()
    numbers, positions, cell = _periodic(atoms)
    ase_result = calc.get_dc_stress(atoms)
    native = gxtb_native.dc_stress(numbers, positions, cell)

    assert_surface_parity(ase_result["stress"], (np.asarray(native["stress"]) * (Hartree/Bohr**3)))
    assert_surface_parity([ase_result["pressure"]], [(np.asarray(native["pressure"]) * (Hartree/Bohr**3))])
    assert ase_result["volume"] == pytest.approx((np.asarray(native["volume"]) * (Bohr**3)), rel=1e-12)
    assert ase_result["strain_step"] == native["strain_step"]

    # It is NOT the ASE `stress` property, and must not have become one: that
    # name is the PRODUCTION periodic tensor, which every cell relaxation
    # calls. The DC tensor lives in this route's OWN dict and nowhere else.
    assert "dc_stress" not in GxTB.implemented_properties
    assert "stress" in ase_result
    assert calc.results == {} or "dc_stress" not in calc.results

    # One subsystem, so the DC reduction is exact and the report says so with
    # a NOTE rather than the Yang–Lee warning.
    assert native["subsystems"] == 1
    assert not any("Yang-Lee residual" in line for line in native["warnings"])
    assert native["converged"] is True


def test_analytic_cubic_force_constants_parity(dihydrogen_atoms):
    """The molecular analytic Φ_abc (2n+1): the full tensor and both residuals."""
    atoms = dihydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_analytic_cubic_force_constants(atoms, permutation_samples=2)
    native = gxtb_native.analytic_cubic_force_constants(
        numbers, positions, permutation_samples=2
    )

    assert_surface_parity(ase_result["cartesian"], (np.asarray(native["cartesian"]) * (Hartree/Bohr**3)))
    assert np.asarray((np.asarray(native["cartesian"]) * (Hartree/Bohr**3))).shape == (6, 6, 6)
    assert ase_result["translation_residual"] == pytest.approx(
        (np.asarray(native["translation_residual"]) * (Hartree/Bohr**3)), rel=1e-10, abs=1e-18
    )
    assert ase_result["permutation_asymmetry"] == pytest.approx(
        (np.asarray(native["permutation_asymmetry"]) * (Hartree/Bohr**3)), rel=1e-10, abs=1e-18
    )
    assert native["permutation_samples"] == 2
    assert native["evaluations"] == 56  # the a <= b <= c triples of 3N = 6
    assert native["solve_count"] == 6
    assert native["open_shell"] is False
    assert native["converged"] is True
    assert ase_result["converged"] is True

    # The two identities are error bars on the ASSEMBLY, so they must be small
    # relative to the tensor — the same bars `tests/analytic_cubic.rs` holds.
    scale = native["max_abs"]
    assert scale > 1.0e-3, f"vacuous fixture: max |Phi| = {scale:.3e}"
    assert (np.asarray(native["permutation_asymmetry"]) * (Hartree/Bohr**3)) <= 1.0e-9 * scale
    assert (np.asarray(native["translation_residual"]) * (Hartree/Bohr**3)) <= 1.0e-8 * scale

    # NOT the periodic tensor of the same name: this one refuses a cell, and
    # `cubic_force_constants` (periodic) refuses a molecule. Two routes, two
    # names, asserted rather than assumed.
    assert (np.asarray(native["cartesian"]) * (Hartree/Bohr**3)) is not None
    assert "constants" not in native


def test_analytic_quartic_force_constants_parity(dihydrogen_atoms):
    """The molecular analytic Φ_abcd (2n+2), on Cartesian slots and on patterns."""
    atoms = dihydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    # ONE quadruple on the bond coordinate (atom 0, z = 3*0 + 2). Each extra
    # quadruple is ~30 more frozen-functional evaluations of orders 3-4 PER
    # SURFACE, and what is under test here is the wiring, not the tensor —
    # `tests/analytic_quartic.rs` gates the numbers on 165 quadruples.
    quadruples = [[2, 2, 2, 2]]
    ase_result = calc.get_analytic_quartic_force_constants(quadruples, atoms)
    native = gxtb_native.analytic_quartic_force_constants(
        numbers, positions, quadruples
    )

    assert_surface_parity(ase_result["values"], (np.asarray(native["values"]) * (Hartree/Bohr**4)))
    assert native["along_patterns"] is False
    assert native["quadruples"] == quadruples
    assert native["converged"] is True
    assert ase_result["converged"] is True
    assert native["max_abs"] > 1.0e-3, "vacuous fixture"

    # The PATTERN route is the same engine on a caller-supplied table, and the
    # unit patterns of those coordinates must reproduce the Cartesian values
    # BIT FOR BIT — the library keeps a unit pattern's Cartesian identity, so
    # anything else would mean the pattern path is a different assembly.
    patterns = [
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],  # the unit pattern of coordinate 2
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],  # the unit pattern of coordinate 5
    ]
    along = gxtb_native.analytic_quartic_force_constants(
        numbers, positions, [[0, 0, 0, 0]], patterns=patterns
    )
    assert along["along_patterns"] is True
    assert (np.asarray(along["values"]) == np.asarray(native["values"])).all(), (
        "the unit-pattern route is not bit-identical to the Cartesian one"
    )
    ase_along = calc.get_analytic_quartic_force_constants(
        [[0, 0, 0, 0]], atoms, patterns=patterns
    )
    assert_surface_parity(ase_along["values"], np.asarray(along["values"]) * Hartree/Bohr**4)


def test_analytic_cubic_force_constants_along_parity(dihydrogen_atoms):
    """The directional cubic Φ_ijk (2n+1) on caller patterns, both surfaces."""
    atoms = dihydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    # TWO patterns (bond-z on each atom), TWO triples. Each extra triple is
    # one more frozen-functional evaluation PER SURFACE, and what is under
    # test here is the wiring, not the tensor — `tests/analytic_cubic.rs`
    # gates the numbers against the contracted full tensor.
    patterns = [
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    ]
    triples = [[0, 0, 0], [0, 0, 1]]
    ase_result = calc.get_analytic_cubic_force_constants_along(
        patterns, triples, atoms
    )
    native = gxtb_native.analytic_cubic_force_constants_along(
        numbers, positions, patterns, triples
    )

    assert_surface_parity(ase_result["values"], (np.asarray(native["values"]) * (Hartree/Bohr**3)))
    assert native["triples"] == triples
    assert ase_result["triples"] == triples
    assert native["converged"] is True
    assert ase_result["converged"] is True
    assert native["max_abs"] > 1.0e-3, "vacuous fixture"


def test_analytic_cubic_force_constants_block_parity(dihydrogen_atoms):
    """The cubic block on coordinates, both surfaces."""
    atoms = dihydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    # The bond axis (coordinates 2 and 5): C(2+3-1,3) = 4 triples.
    coordinates = [2, 5]
    ase_result = calc.get_analytic_cubic_force_constants_block(
        coordinates, atoms
    )
    native = gxtb_native.analytic_cubic_force_constants_block(
        numbers, positions, coordinates
    )

    assert_surface_parity(ase_result["values"], (np.asarray(native["values"]) * (Hartree/Bohr**3)))
    assert native["triples"] == [[2, 2, 2], [2, 2, 5], [2, 5, 5], [5, 5, 5]]
    assert ase_result["triples"] == native["triples"]
    assert native["converged"] is True
    assert ase_result["converged"] is True
    assert native["max_abs"] > 1.0e-3, "vacuous fixture"


def test_analytic_quartic_force_constants_tensor_parity(dihydrogen_atoms):
    """The FULL quartic tensor (0.4.1) on both surfaces, and the statement
    that it IS the block over every coordinate: each block quadruple comes
    back bit-identical at its place in the dense array, in every ordering."""
    atoms = dihydrogen_atoms.copy()
    numbers, positions = _molecular(atoms)
    ase_result = GxTB().get_analytic_quartic_force_constants_tensor(atoms)
    native = gxtb_native.analytic_quartic_force_constants_tensor(numbers, positions)
    assert native["cartesian"].shape == (6, 6, 6, 6)
    assert native["evaluations"] == 126 and native["permutation_samples"] == 2
    assert native["converged"] is True
    assert_surface_parity(ase_result["cartesian"], np.asarray(native["cartesian"])*Hartree/Bohr**4)
    block = gxtb_native.analytic_quartic_force_constants_block(numbers, positions, [2, 5])
    for quadruple, value in zip(block["quadruples"], block["values"]):
        a, b, c, d = quadruple
        for order in ((a, b, c, d), (d, c, b, a), (b, d, a, c)):
            assert native["cartesian"][order] == value, (quadruple, order)
    scale = native["max_abs"]
    assert scale > 1.0e-3, "vacuous fixture"
    assert native["permutation_asymmetry"] <= 1.0e-7 * scale
    assert native["translation_residual"] <= 1.0e-7 * scale


def test_analytic_quartic_force_constants_block_parity(dihydrogen_atoms):
    """The quartic block on coordinates, both surfaces.

    Also the statement that the block IS the full Cartesian request on the
    same coordinates: the same quadruples asked for explicitly must come back
    bit-identical, because both go through the same 2n+2 engine on the same
    unit patterns.
    """
    atoms = dihydrogen_atoms.copy()
    calc = GxTB()
    numbers, positions = _molecular(atoms)
    # The bond axis (coordinates 2 and 5): C(2+4-1,4) = 5 quadruples.
    coordinates = [2, 5]
    expected = [
        [2, 2, 2, 2],
        [2, 2, 2, 5],
        [2, 2, 5, 5],
        [2, 5, 5, 5],
        [5, 5, 5, 5],
    ]
    ase_result = calc.get_analytic_quartic_force_constants_block(coordinates, atoms)
    native = gxtb_native.analytic_quartic_force_constants_block(
        numbers, positions, coordinates
    )

    assert_surface_parity(ase_result["values"], np.asarray(native["values"])*Hartree/Bohr**4)
    assert native["quadruples"] == expected
    assert ase_result["quadruples"] == native["quadruples"]
    assert native["along_patterns"] is False
    assert native["converged"] is True
    assert ase_result["converged"] is True
    assert native["max_abs"] > 1.0e-3, "vacuous fixture"

    # The block is the Cartesian request, not a different engine.
    cartesian = gxtb_native.analytic_quartic_force_constants(
        numbers, positions, expected
    )
    assert_surface_parity(native["values"], cartesian["values"])


def test_the_analytic_tensors_refuse_an_unconverged_leg(water_atoms):
    """design §2.2's DEFAULT policy, on both surfaces, for a few seconds.

    `response_max_iterations=1` cannot converge on water (the fixture the
    existing capped-CPSCF gates use), and the assembly then REFUSES rather
    than returning numbers built from it. The refusal fires immediately after
    the `3N` nuclear legs — before any pair solve or frozen-functional
    evaluation — so this costs one SCF and nine capped CG solves, which is why
    it is the default-budget half of the §2.2 assertion. The other half (the
    opt-in `allow_unconverged` RETURN path, which pays for the full assembly)
    is the `@slow` test below.

    H2 cannot serve here: its occupied-virtual space is small enough that CG
    converges INSIDE one iteration, so a cap of 1 starves nothing.
    """
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    quadruples = [[0, 0, 0, 0]]
    calc = GxTB()

    with pytest.raises(ValueError, match="UNCONVERGED"):
        gxtb_native.analytic_quartic_force_constants(
            numbers, positions, quadruples, response_max_iterations=1
        )
    with pytest.raises(ValueError, match="UNCONVERGED"):
        calc.get_analytic_quartic_force_constants(
            quadruples, atoms, response_max_iterations=1
        )
    with pytest.raises(ValueError, match="UNCONVERGED"):
        gxtb_native.analytic_cubic_force_constants(
            numbers, positions, response_max_iterations=1
        )
    with pytest.raises(ValueError, match="UNCONVERGED"):
        calc.get_analytic_cubic_force_constants(atoms, response_max_iterations=1)


@slow
def test_analytic_response_convergence_report_reaches_python_and_ase(water_atoms):
    """The `allow_unconverged` RETURN path: `converged=False` all the way out.

    ``@slow`` because opting in means the whole assembly runs (~110 s per
    quadruple on water, twice here). What it proves is the half the refusal
    test cannot: when the caller asks for the numbers anyway, `converged` is
    `False` on BOTH surfaces, the `WARNING [cpscf]` line reaches `warnings`
    AND the Python warning channel, `calc.converged` is ANDed down — and
    `calc.results` stays free of all of it (the regression).
    """
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    quadruples = [[0, 0, 0, 0]]

    with pytest.warns(UserWarning, match=r"cpscf"):
        native = gxtb_native.analytic_quartic_force_constants(
            numbers,
            positions,
            quadruples,
            response_max_iterations=1,
            allow_unconverged=True,
        )
    assert native["converged"] is False
    assert any("cpscf" in line for line in native["warnings"])
    assert native["max_residual"] > 0.0

    calc = GxTB()
    with pytest.warns(UserWarning, match=r"cpscf"):
        ase_result = calc.get_analytic_quartic_force_constants(
            quadruples, atoms, response_max_iterations=1, allow_unconverged=True
        )
    assert ase_result["converged"] is False
    assert calc.converged is False
    assert any("cpscf" in line for line in calc.warnings)
    # The report is an ATTRIBUTE, never a `results` key: a foreign key there
    # makes `SinglePointCalculator(atoms, **calc.results)` raise.
    assert "converged" not in calc.results
    assert "warnings" not in calc.results
    assert_surface_parity(
        ase_result["values"], native["values"], require_significant=False
    )


@slow
def test_analytic_cubic_force_constants_open_shell_parity():
    """The open-shell frozen-kernel engine branch reaches Python and ASE under the SAME name.

    ``@slow`` because the open-shell route solves the per-spin legs on the
    COUPLED UCPHF and evaluates the open-shell frozen functional (the wave-26
    gate measured 384 s on NH2). What is asserted here is the routing: the
    surfaces do not select the branch, ``uhf=`` does, and ``open_shell`` says
    which one ran — so a caller cannot get the restricted tensor for a doublet
    without being told.
    """
    atoms = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])
    calc = GxTB(uhf=1)
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_analytic_cubic_force_constants(atoms)
    native = gxtb_native.analytic_cubic_force_constants(numbers, positions, uhf=1)

    assert native["open_shell"] is True
    assert ase_result["open_shell"] is True
    assert_surface_parity(ase_result["cartesian"], native["cartesian"])
    assert np.asarray(native["cartesian"]).shape == (6, 6, 6)
    assert native["converged"] is True
    scale = native["max_abs"]
    assert scale > 1.0e-3
    assert native["translation_residual"] <= 1.0e-8 * scale

    # The CLOSED-shell run on the same geometry is a DIFFERENT tensor: if the
    # two agreed, `uhf=` would be being ignored and `open_shell` would be a
    # label rather than a statement about the branch that ran.
    restricted = gxtb_native.analytic_cubic_force_constants(numbers, positions)
    assert restricted["open_shell"] is False
    assert not np.allclose(
        np.asarray(restricted["cartesian"]), np.asarray(native["cartesian"])
    )


@slow
def test_hyper_raman_parity(helium_hydride_atoms):
    """∂β/∂R on HeH+: 27 field-index orders per coordinate, native vs ASE.

    ``@slow``: the mixed 2n+2 engine assembles every one of the 27
    field-index orders in its OWN slot order, deliberately, so that the
    Kleinman asymmetry can be MEASURED rather than imposed — 27 fourth-order
    frozen-functional evaluations plus the pair solves, per coordinate, per
    surface (742 s for this test), on the CHEAPEST admissible fixture — see
    ``conftest.helium_hydride_cation``: LiH and HF are 3x and 8x it.
    """
    atoms = helium_hydride_atoms.copy()
    calc = GxTB(charge=1)
    numbers, positions = _molecular(atoms)
    ase_result = calc.get_hyper_raman(atoms, coordinates=[2])
    native = gxtb_native.hyper_raman(numbers, positions, coordinates=[2], charge=1)

    assert_surface_parity(ase_result["dbeta_dr"], native["dbeta_dr"])
    assert np.asarray(native["dbeta_dr"]).shape == (1, 3, 3, 3)
    assert native["coordinates"] == [2]
    assert native["converged"] is True
    assert ase_result["converged"] is True
    assert native["max_abs"] > 1.0e-4, "vacuous fixture: beta is flat here"
    # Kleinman symmetry is EXACT for the static tensor, so the spread between
    # the 27 orders is the assembly's own residual and nothing else.
    assert (
        native["field_permutation_asymmetry"] <= 1.0e-8 * native["max_abs"]
    ), (
        "the field-index orders disagree by more than the library's own "
        f"threshold: {native['field_permutation_asymmetry']:.3e}"
    )
    assert ase_result["field_permutation_asymmetry"] == pytest.approx(
        native["field_permutation_asymmetry"], rel=1e-12, abs=1e-18
    )


# --------------------------------------------------------------------------
#: the sixteen Wired rows the merged trunk carried WITHOUT a parity
# claim (``test_every_wired_feature_is_claimed`` was red on the merge, not on
# either branch). Default-budget assertions here; the multi-minute ones are
# ``@slow`` below and named in PARITY_EXEMPT with their cost.
# --------------------------------------------------------------------------


def _assert_nested_parity(ase_value, native_value, path="result"):
    """Walk a native result and assert the ASE surface carries the same leaves.

    Every key the native dict has must be on the ASE side with the same value:
    numbers through ``assert_surface_parity`` (with the cancellation floor,
    since many of these leaves are residuals that are zero by symmetry),
    strings, booleans and ``None`` by equality, lists element by element.
    """
    if isinstance(native_value, dict):
        assert isinstance(ase_value, dict), f"{path}: ASE side is not a dict"
        missing = set(native_value) - set(ase_value)
        assert not missing, f"{path}: ASE side lacks {sorted(missing)}"
        for key in native_value:
            _assert_nested_parity(ase_value[key], native_value[key], f"{path}[{key!r}]")
    elif native_value is None or isinstance(native_value, (bool, str)):
        assert ase_value == native_value, f"{path}: {ase_value!r} != {native_value!r}"
    elif isinstance(native_value, (int, float)):
        assert_surface_parity([ase_value], [native_value], require_significant=False)
    elif isinstance(native_value, np.ndarray):
        assert_surface_parity(ase_value, native_value, require_significant=False)
    elif isinstance(native_value, (list, tuple)):
        numeric = len(native_value) > 0 and all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in native_value
        )
        if numeric:
            assert_surface_parity(ase_value, native_value, require_significant=False)
        else:
            assert len(ase_value) == len(native_value), f"{path}: length differs"
            for index, (left, right) in enumerate(zip(ase_value, native_value)):
                _assert_nested_parity(left, right, f"{path}[{index}]")
    else:
        assert ase_value == native_value, f"{path}: {type(native_value)} differs"


@pytest.mark.filterwarnings(r"ignore:^MODEL \[chi\]:UserWarning")
def test_magnetizability_parity(water_atoms):
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    ase_result = GxTB().get_magnetizability(atoms)
    native = gxtb_native.magnetizability(numbers, positions)
    assert_surface_parity(ase_result["chi"], native["chi"])
    assert_surface_parity([ase_result["chi_isotropic"]], [native["chi_isotropic"]])
    assert_surface_parity([ase_result["chi_isotropic_cgs"]], [native["chi_isotropic_cgs"]])
    assert_surface_parity(
        ase_result["gauge_origin"], native["gauge_origin"], require_significant=False
    )
    assert ase_result["reference"] == native["reference"]
    assert native["converged"] is True
    assert np.abs(np.asarray(native["chi"], dtype=float)).max() > 1e-6


@pytest.mark.filterwarnings("ignore:.*MODEL:UserWarning", "ignore:^London phase:UserWarning")
def test_magnetizability_gradient_parity(water_atoms):
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    ase_result = GxTB().get_magnetizability_gradient(atoms)
    native = gxtb_native.magnetizability_gradient(numbers, positions)
    assert np.asarray(native["derivative"]).shape == (3, 3, 3, 3)
    assert_surface_parity(ase_result["derivative"], native["derivative"])
    assert_surface_parity(ase_result["isotropic"], native["isotropic"])
    assert ase_result["reference"] == native["reference"]
    assert native["converged"] is True
    # The oxygen row against a central difference of the tensor.
    step = 5e-3
    shifted = []
    for sign in (1, -1):
        moved = np.array(positions)
        moved[0, 1] += sign * step
        shifted.append(np.asarray(gxtb_native.magnetizability(numbers, moved)["chi"]))
    difference = (shifted[0] - shifted[1]) / (2 * step)
    np.testing.assert_allclose(np.asarray(native["derivative"])[0, 1], difference, atol=1e-8)


@pytest.mark.filterwarnings(r"ignore:^MODEL \[chi\]:UserWarning")
def test_magnetizability_uses_the_molecular_electric_field():
    positions = np.array([[0.03, 0.05, 0.10], [1.45, 1.10, -0.20], [-1.52, 1.04, 0.17]])
    atoms = Atoms("OH2", positions=positions * Bohr)
    numbers, positions = _molecular(atoms)
    field = (0.02, -0.01, 0.013)
    ase_result = GxTB(efield=field).get_magnetizability(atoms)
    native = gxtb_native.magnetizability(numbers, positions, efield=field)
    zero = gxtb_native.magnetizability(numbers, positions)
    assert ase_result["converged"] is native["converged"] is zero["converged"] is True
    assert_surface_parity(ase_result["chi"], native["chi"])
    assert np.max(np.abs(np.asarray(native["chi"]) - np.asarray(zero["chi"]))) > 1e-7


def test_stability_parity(water_atoms):
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    ase_result = GxTB().get_stability(atoms)
    native = gxtb_native.stability(numbers, positions)
    assert ase_result["stable"] == native["stable"]
    assert len(native["channels"]) >= 1
    # Curvatures are in eV on the ASE surface.
    converted = in_atomic_units(ase_result, native)
    _assert_nested_parity(converted["channels"], native["channels"], "channels")


def test_unrestricted_parity(water_atoms):
    """``unrestricted=True`` forces the UHF loop on the closed-shell singlet;
    both surfaces run that loop and report the same energy."""
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    atoms.calc = GxTB(unrestricted=True)
    native = gxtb_native.single_point(numbers, positions, unrestricted=True)
    assert_surface_parity([atoms.get_potential_energy()], [native["energy"] * Hartree])


def test_td_hessian_parity(water_atoms):
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    ase_result = GxTB().get_excitations(atoms, n_states=2, hessian_state=1)
    native = gxtb_native.excitations(numbers, positions, n_states=2, hessian_state=1)
    assert native["excited_hessian"] is not None
    for key in ("omega_hessian", "total_hessian", "permutation_asymmetry"):
        np.testing.assert_allclose(
            ase_result["excited_hessian"][key],
            np.asarray(native["excited_hessian"][key]) * Hartree / Bohr**2,
            rtol=1e-9, atol=1e-10,
        )
    assert ase_result["excited_hessian"]["converged"] == native["excited_hessian"]["converged"]


def test_co_lowest_tda_doublet_hessian_from_radial_energies():
    axis = np.array([2.0, 2.0, 1.0]) / 3.0
    bond = 2.132
    positions = np.array([np.zeros(3), bond * axis])
    numbers = [6, 8]
    options = {
        "etemp": 0.0,
        "scf_energy_tol": 1.0e-12,
        "scf_density_tol": 1.0e-10,
        "scf_residual_tol": 1.0e-10,
    }
    td = {"n_states": 1, "tolerance": 1.0e-10, "hessian_state": 1}
    native = gxtb_native.excitations(numbers, positions, **options, **td)
    hessian = native["excited_hessian"]
    actual = np.asarray(hessian["omega_hessian"])
    assert actual.shape == (6, 6) and hessian["converged"]
    ase_atoms = Atoms(numbers=numbers, positions=positions * Bohr)
    from_ase = GxTB(**options).get_excitations(ase_atoms, **td)
    np.testing.assert_allclose(from_ase["excited_hessian"]["omega_hessian"],
                               actual * Hartree / Bohr**2, rtol=1e-9, atol=1e-10)

    def lowest(displacement):
        geometry = np.array([np.zeros(3), (bond + displacement) * axis])
        energy = gxtb_native.excitations(
            numbers, geometry, n_states=3, tolerance=1.0e-11, **options
        )["energies"]
        assert abs(energy[0] - energy[1]) < 5.0e-12
        assert energy[2] - energy[1] > 0.05
        return energy[0]

    center = lowest(0.0)
    parallel = np.outer(axis, axis)
    transverse = np.eye(3) - parallel
    errors = []
    for step in (0.02, 0.01, 0.005, 0.0025):
        m2, m1, p1, p2 = [lowest(multiplier * step) for multiplier in (-2, -1, 1, 2)]
        first = (m2 - 8 * m1 + 8 * p1 - p2) / (12 * step)
        second = (-m2 + 16 * m1 - 30 * center + 16 * p1 - p2) / (12 * step**2)
        block = second * parallel + first / bond * transverse
        reference = np.block([[block, -block], [-block, block]])
        errors.append(np.max(np.abs(actual - reference)))
    assert min(errors) < 5.0e-7, errors
    assert np.max(np.abs(actual - actual.T)) < 5.0e-8
    assert np.max(np.abs(actual[:, :3] + actual[:, 3:])) < 5.0e-8


@pytest.fixture(scope="module")
def methylene_atoms():
    """Triplet CH2, one hydrogen moved off the mirror plane (the geometry of
    the Rust the ROKS/MRSF Hessians gates): the smallest ROKS triplet whose MRSF S0 is well
    separated from S1."""
    return Atoms(
        "CH2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.9953, 0.4128], [0.05, -0.9953, 0.4128]],
    )


def test_roks_parity(methylene_atoms):
    """The ROKS reference and its analytic gradient (the ROKS reference and its gradient)."""
    atoms = methylene_atoms.copy()
    numbers, positions = _molecular(atoms)
    ase_result = GxTB(uhf=2).get_roks(atoms)
    native = gxtb_native.roks(numbers, positions, uhf=2)
    assert native["converged"] is True
    assert native["n_open"] == 2
    assert_surface_parity(ase_result["energy"], native["energy"] * Hartree)
    assert_surface_parity(ase_result["gradient"], np.asarray(native["gradient"]) * Hartree/Bohr)


def test_roks_hessian_parity(methylene_atoms):
    """The analytic ROKS Hessian (RO-g-xTB) on both surfaces, and the ASE
    RO-g-xTB surface (``roks=True``): its forces are minus the ROKS gradient
    in eV/Angstrom."""
    atoms = methylene_atoms.copy()
    numbers, positions = _molecular(atoms)
    ase_result = GxTB(uhf=2).get_roks(atoms, hessian=True)
    native = gxtb_native.roks(numbers, positions, uhf=2, hessian=True)
    assert native["hessian"]["hessian"].shape == (9, 9)
    assert_surface_parity(ase_result["hessian"]["hessian"], np.asarray(native["hessian"]["hessian"]) * Hartree/Bohr**2)
    surface = atoms.copy()
    surface.calc = GxTB(uhf=2, roks=True)
    assert_surface_parity(
        surface.get_forces(), -native["gradient"] * (Hartree / Bohr)
    )
    assert_surface_parity(surface.get_potential_energy(), native["energy"] * Hartree)


def test_standard_hessian_uses_the_selected_roks_reference(methylene_atoms):
    atoms = methylene_atoms.copy()
    calc = GxTB(uhf=2, roks=True)
    report = calc.get_hessian_report(atoms)
    direct = calc.get_roks(atoms, hessian=True)
    matrix = direct["hessian"]
    assert report["reference"] == "ROKS"
    assert report["provenance"] == "Analytic"
    assert report["converged"] is True
    assert report["max_residual"] == matrix["max_residual"]
    assert report["antisymmetry"] == matrix["asymmetry"]
    expected = matrix["hessian"]
    assert_surface_parity(report["hessian"], expected)
    ordinary = GxTB(uhf=2).get_hessian(atoms)
    assert np.max(np.abs(expected - ordinary)) > 1e-6


def test_roks_hessian_rejects_incompatible_surface_options(methylene_atoms):
    calc = GxTB(uhf=2, roks=True)
    with pytest.raises(NotImplementedError, match="ROKS Raman activities"):
        calc.get_vibrational_spectra(methylene_atoms, raman=True)
    calc = GxTB(uhf=2, roks=True, hessian_method="numerical")
    with pytest.raises(NotImplementedError, match="requires hessian_method='analytic'"):
        calc.get_hessian(methylene_atoms)
    calc = GxTB(uhf=2, roks=True, response_tolerance=1e-8)
    with pytest.raises(ValueError, match="own orbital-response solver settings"):
        calc.get_hessian(methylene_atoms)


def test_mrsf_parity(methylene_atoms):
    """MRSF-TDA states (MRSF-TDA, MRSF transition dipoles) and the analytic gradient of S0."""
    atoms = methylene_atoms.copy()
    numbers, positions = _molecular(atoms)
    ase_result = GxTB(uhf=2).get_mrsf(atoms, n_states=2, gradient_state="S0")
    native = gxtb_native.mrsf(numbers, positions, uhf=2, n_states=2, gradient_state="S0")
    assert native["converged"] is True
    assert native["input_multiplicity"] == 3
    assert native["channel"].count("singlet") == 2
    assert_surface_parity(ase_result["omega"], np.asarray(native["omega"]) * Hartree)
    assert_surface_parity(ase_result["spin_squared"], native["spin_squared"])
    assert native["gradient"]["state"] == "S0"
    assert_surface_parity(
        ase_result["gradient"]["gradient"], np.asarray(native["gradient"]["gradient"]) * Hartree/Bohr
    )


def test_mrsf_hessian_parity(methylene_atoms):
    """The analytic Hessian of the MRSF S0, as computed on both
    surfaces, and its gradient equal to the MRSF gradient of the same state."""
    atoms = methylene_atoms.copy()
    numbers, positions = _molecular(atoms)
    ase_result = GxTB(uhf=2).get_mrsf(atoms, n_states=2, hessian_state="S0")
    native = gxtb_native.mrsf(
        numbers, positions, uhf=2, n_states=2, gradient_state="S0", hessian_state="S0"
    )
    hessian = native["hessian"]
    assert hessian is not None and hessian["state"] == "S0"
    assert hessian["hessian"].shape == (9, 9)
    assert_surface_parity(ase_result["hessian"]["hessian"], np.asarray(hessian["hessian"]) * Hartree/Bohr**2)
    assert_surface_parity(hessian["gradient"], native["gradient"]["gradient"])


def test_mrsf_singlet_input_parity(water_atoms):
    """A closed-shell SINGLET input (0.4.1): both surfaces run it on the ROKS
    triplet of the same electron count, the states are bit for bit those of
    the triplet input, and the result says which input it was given."""
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    ase_result = GxTB().get_mrsf(atoms, n_states=2)
    native = gxtb_native.mrsf(numbers, positions, n_states=2)
    triplet = gxtb_native.mrsf(numbers, positions, uhf=2, n_states=2)
    assert native["converged"] is True
    assert (native["input_multiplicity"], triplet["input_multiplicity"]) == (1, 3)
    assert native["reference_multiplicity"] == 3
    assert any("the input is a SINGLET" in line for line in native["messages"])
    assert not any("the input is a SINGLET" in line for line in triplet["messages"])
    np.testing.assert_array_equal(native["omega"], triplet["omega"])
    np.testing.assert_array_equal(
        native["energy_electronic"], triplet["energy_electronic"]
    )
    assert_surface_parity(ase_result["omega"], np.asarray(native["omega"]) * Hartree)
    assert_surface_parity(ase_result["spin_squared"], native["spin_squared"])


def test_mrsf_refuses_an_odd_electron_count(water_atoms):
    """A doublet has no triplet reference: refused by name on both surfaces."""
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    with pytest.raises(ValueError, match="MRSF starts from a ROKS TRIPLET"):
        gxtb_native.mrsf(numbers, positions, charge=1, uhf=1, n_states=2)
    cation = GxTB(charge=1, uhf=1)
    with pytest.raises(ValueError, match="outside MRSF"):
        cation.get_mrsf(atoms, n_states=2)


def test_elastic_fd_parity(hydrogen_atoms):
    """The finite-difference stress cross-gate route, selected by name."""
    atoms = hydrogen_atoms.copy()
    numbers, positions, cell = _periodic(atoms)
    ase_result = GxTB().get_elastic_constants(atoms, finite_difference=True)
    native = gxtb_native.elastic_constants(numbers, positions, cell, finite_difference=True)
    assert ase_result["route"] == native["route"]
    assert native["route"] != "analytic"
    assert_surface_parity(ase_result["voigt"], np.asarray(native["voigt"]) * Hartree/Bohr**3)


def test_effective_mass_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    numbers, positions, cell = _periodic(atoms)
    ase_result = GxTB(dfpt_replication=(2, 1, 1)).get_effective_mass(atoms)
    native = gxtb_native.effective_mass(numbers, positions, cell, replication=[2, 1, 1])
    assert len(native["multiplets"]) >= 1
    converted = [
        {key: value * Hartree if key in ('energy', 'energy_spread') and value is not None else value
         for key, value in row.items()}
        for row in native["multiplets"]
    ]
    _assert_nested_parity(ase_result["multiplets"], converted, "multiplets")


def _hydrogen_metal_chain():
    """One hydrogen per cell along x at the Rust transport gate's spacing
    (1.9 bohr, 16 bohr of vacuum): a half-filled band, i.e. a METAL, which is
    what a Fermi-window integral needs to be non-vacuous. At 4.8 bohr with 12
    bohr of vacuum the minimum-image family was not closed (F(k) non-Hermitian
    by 1.2e-2 on [8, 1, 1], MEASURED)."""
    from ase import Atoms

    return Atoms(
        "H",
        positions=[[0.0, 0.0, 0.0]],
        cell=np.diag([1.9, 16.0, 16.0]) * Bohr,
        pbc=True,
    )


def test_boltzmann_transport_parity():
    atoms = _hydrogen_metal_chain()
    numbers, positions, cell = _periodic(atoms)
    # The Rust gate's torus, [6, 1, 1].
    calc = GxTB(dfpt_replication=(6, 1, 1))
    ase_result = calc.get_boltzmann_transport(
        atoms, temperatures=[300.0, 600.0], mesh=(8, 1, 1)
    )
    native = gxtb_native.boltzmann_transport(
        numbers, positions, cell, [300.0, 600.0], replication=[6, 1, 1], mesh=[8, 1, 1]
    )
    assert len(native["rows"]) == 2
    converted = [
        {key: value * Hartree if key in ('kt', 'chemical_potential') and value is not None else value
         for key, value in row.items()}
        for row in native["rows"]
    ]
    _assert_nested_parity(ase_result["rows"], converted, "rows")
    assert native["rows"][0]["sigma_over_tau"][0][0] > 0.0, "vacuous: nothing conducts"


def test_wannier_flow_parity(helium_atoms):
    atoms = helium_atoms.copy()
    numbers, positions, cell = _periodic(atoms)
    ase_result = GxTB(dfpt_replication=(2, 2, 1)).get_wannier_flow(
        atoms, loop_divisions=8, flow_points=6
    )
    native = gxtb_native.wannier_flow(
        numbers, positions, cell, replication=[2, 2, 1], loop_divisions=8, flow_points=6
    )
    assert ase_result["chern_winding"] == native["chern_winding"] == 0
    assert ase_result["plaquette_chern"] == native["plaquette_chern"]
    _assert_nested_parity(ase_result["centres"], native["centres"], "centres")
    assert_surface_parity(
        ase_result["total_phase"], native["total_phase"], require_significant=False
    )


def test_quantum_hall_parity(helium_atoms):
    atoms = helium_atoms.copy()
    numbers, positions, cell = _periodic(atoms)
    ase_result = GxTB(dfpt_replication=(2, 2, 1)).get_quantum_hall(
        atoms, flux=(1, 3), max_q=8, mesh=4
    )
    native = gxtb_native.quantum_hall(
        numbers, positions, cell, flux=(1, 3), replication=[2, 2, 1], max_q=8, mesh=4
    )
    assert ase_result["full_manifold_chern"] == native["full_manifold_chern"] == 0
    assert len(native["plateaus"]) >= 1
    converted = [
        {key: value * Hartree if key in ('indirect_gap', 'zeeman_shift') and value is not None else value
         for key, value in row.items()}
        for row in native["plateaus"]
    ]
    _assert_nested_parity(ase_result["plateaus"], converted, "plateaus")


@slow
def test_toec_analytic_parity(helium_atoms):
    atoms = helium_atoms.copy()
    numbers, positions, cell = _periodic(atoms)
    ase_result = GxTB().get_third_order_elastic_constants(atoms, route="analytic")
    native = gxtb_native.third_order_elastic_constants(
        numbers, positions, cell, route="analytic"
    )
    assert ase_result["route"] == native["route"] == "analytic"
    assert_surface_parity(ase_result["voigt"], np.asarray(native["voigt"]) * Hartree/Bohr**3)


@slow
@pytest.mark.parametrize("strain", [None, [0.006, -0.004, 0.002, 0.004, 0.0, -0.002]])
def test_christoffel_parity(hydrogen_atoms, strain):
    atoms = hydrogen_atoms.copy()
    numbers, positions, cell = _periodic(atoms)
    controls = {"strain": strain, "polar_samples": 4}
    with pytest.warns(UserWarning) as emitted:
        ase_result = GxTB().get_christoffel_velocities(atoms, **controls)
    native = gxtb_native.christoffel_velocities(numbers, positions, cell, **controls)
    assert {str(w.message) for w in emitted} == set(native["warnings"])
    assert any("non-positive eigenvalue" in note for note in native["warnings"])
    assert native["averages"] is None
    assert native["source"]["applied_strain"] == strain
    assert np.shape(native["source"]["base_stress"]) == (3, 3)
    assert ase_result["source"] == native["source"]
    _assert_nested_parity(in_atomic_units(ase_result, native), native, "christoffel")


@slow
def test_crystal_ir_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    numbers, positions, cell = _periodic(atoms)
    ase_result = GxTB().get_crystal_ir(
        atoms, epsilon_infinity=2.5, damping_cm=4.0, replication=(1, 1, 1)
    )
    native = gxtb_native.crystal_ir(
        numbers, positions, cell, 2.5, 4.0, replication=[1, 1, 1]
    )
    _assert_nested_parity(in_atomic_units(ase_result, native), native, "crystal_ir")


@slow
def test_electron_phonon_parity():
    atoms = _hydrogen_metal_chain()
    numbers, positions, cell = _periodic(atoms)
    calc = GxTB(etemp=2000.0, dfpt_replication=(6, 1, 1))
    ase_result = calc.get_electron_phonon(
        atoms, fermi_smearing=0.01, phonon_smearing=5e-5, mu_star=0.1
    )
    native = gxtb_native.electron_phonon(
        numbers, positions, cell, 0.01, 5e-5, 0.1, replication=[6, 1, 1], etemp=2000.0
    )
    _assert_nested_parity(in_atomic_units(ase_result, native), native, "electron_phonon")


@slow
def test_electrostriction_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    numbers, positions, cell = _periodic(atoms)
    ase_result = GxTB().get_electrostriction(atoms, replication=(1, 1, 1))
    native = gxtb_native.electrostriction(numbers, positions, cell, replication=[1, 1, 1])
    _assert_nested_parity(in_atomic_units(ase_result, native), native, "electrostriction")


@slow
def test_piezo_higher_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    numbers, positions, cell = _periodic(atoms)
    ase_result = GxTB().get_piezo_higher(atoms, replication=(1, 1, 1))
    native = gxtb_native.piezo_higher(numbers, positions, cell, replication=[1, 1, 1])
    _assert_nested_parity(in_atomic_units(ase_result, native), native, "piezo_higher")


@slow
def test_quasi_harmonic_parity(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    numbers, positions, cell = _periodic(atoms)
    # At unit scale this cell has an unstable optical mode around -745 cm^-1.
    # The five expanded cells provide dynamically stable data for the fit.
    scales = [1.0, 1.05, 1.06, 1.07, 1.08, 1.09]
    with pytest.warns(UserWarning) as emitted:
        ase_result = GxTB().get_quasi_harmonic(
            atoms, replication=(1, 1, 1), scales=scales, temperatures=[0.0, 300.0]
        )
    assert {str(entry.message) for entry in emitted} == set(ase_result["warnings"])
    native = gxtb_native.quasi_harmonic(
        numbers, positions, cell, replication=[1, 1, 1], scales=scales,
        temperatures=[0.0, 300.0],
    )
    _assert_nested_parity(in_atomic_units(ase_result, native), native, "quasi_harmonic")
    assert len(native["volume_diagnostics"]) == len(scales)
    accepted = [d for d in native["volume_diagnostics"] if d["refusal"] is None]
    assert [d["volume"] for d in accepted] == [p["volume"] for p in native["volumes"]]
    assert all(d["converged"] and d["messages"] for d in accepted)
    assert native["converged"] == (len(accepted) == len(scales))
    assert len(accepted) == 5
    refused = native["refused_volumes"]
    assert len(refused) == 1
    assert refused[0]["imaginary_frequencies_cm"][0] == pytest.approx(-744.71, abs=1.0)
    assert native["volume_diagnostics"][0]["refusal"]


def test_berry_dipole_parity(helium_atoms):
    """The Berry curvature dipole on the helium box: a centrosymmetric cell,
    so D is a STRUCTURAL zero on both surfaces. The parity claim is the
    chemical potential, the carrier count, the state count and the
    certificates; the zero is asserted as a zero (the Rust gates carry the
    non-vacuous physics on the polar rocksalt fixtures)."""
    atoms = helium_atoms.copy()
    numbers, positions, cell = _periodic(atoms)
    ase_result = GxTB(dfpt_replication=(2, 2, 1)).get_berry_curvature_dipole(
        atoms, temperature=2000.0, mesh=(4, 4, 3), doping=-0.5
    )
    native = gxtb_native.berry_curvature_dipole(
        numbers, positions, cell, 2000.0, replication=[2, 2, 1], mesh=[4, 4, 3],
        doping=-0.5,
    )
    assert native["active_states"] > 0, "vacuous: nothing on the Fermi surface"
    assert np.abs(np.asarray(native["dipole"], dtype=float)).max() < 1e-10
    converted = dict(native)
    converted["volume"] *= Bohr**3
    converted["kt"] *= Hartree
    converted["chemical_potential"] *= Hartree
    _assert_nested_parity(ase_result, converted, "berry_dipole")


def test_g_tensor_parity(methyl_atoms):
    """The electronic g-tensor (the g-tensor) on the methyl doublet: the same
    supplied zeta table, the same numbers on both surfaces, and the
    pi-radical structure re-asserted at the Python surface (no shift along
    the p_z axis; a degenerate in-plane pair)."""
    atoms = methyl_atoms.copy()
    numbers, positions = _molecular(atoms)
    zeta = {(6, 1): 2.0e-3, (1, 1): 0.0}
    provenance = "test_g_tensor_parity: a hand-entered worked example, not a fitted table"
    native = gxtb_native.g_tensor(numbers, positions, uhf=1, zeta=zeta, provenance=provenance)
    ase_result = GxTB(uhf=1).get_g_tensor(atoms, zeta=zeta, provenance=provenance)
    assert native["converged"] is True
    assert native["spin"] == 0.5
    assert_surface_parity(ase_result["delta_g"], native["delta_g"])
    assert_surface_parity(ase_result["g"], native["g"])
    assert_surface_parity(ase_result["principal"], native["principal"])
    assert_surface_parity([ase_result["delta_g_isotropic"]], [native["delta_g_isotropic"]])
    delta = np.asarray(native["delta_g"], dtype=float)
    scale = np.abs(delta).max()
    assert scale > 1e-8, "vacuous: no g shift"
    # The planar methyl radical is D3h: the tensor is AXIAL (the in-plane pair
    # degenerate, every off-diagonal a structural zero). The parallel shift is
    # NOT zero here -- the in-plane sigma -> sigma* excitations carry L_z and
    # the two spin channels differ -- and on this fixture it is the largest
    # component (MEASURED: Delta g_zz = -6.1e-6, first asserted as a zero by
    # analogy with the NH Sigma state, which was wrong).
    # The fixture is D3h only to the six decimals of its coordinates
    # (0.934440 against 1.079 sin 60 = 0.934442), so the in-plane pair agrees to
    # 1e-5 relative (MEASURED 6.2e-11 on 6.1e-6), not to machine precision.
    assert abs(delta[0, 0] - delta[1, 1]) <= 1e-4 * scale
    for (l, k) in [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]:
        assert abs(delta[l, k]) <= 1e-4 * scale, (l, k)
    assert provenance in native["zeta_provenance"]
    # The methyl ANION is a closed shell (8 valence electrons, uhf=0): no spin, no g.
    with pytest.raises(ValueError, match="SPIN-POLARIZED"):
        gxtb_native.g_tensor(numbers, positions, uhf=0, charge=-1, zeta=zeta, provenance=provenance)


def test_magnetoelectric_parity(methyl_atoms):
    """The linear magnetoelectric response (the magnetoelectric response) on the methyl doublet:
    the same supplied zeta table, the same numbers on both surfaces, the
    tensor non-vacuous and EXACTLY linear in zeta at the Python surface, and
    the closed-shell refusal by name."""
    atoms = methyl_atoms.copy()
    numbers, positions = _molecular(atoms)
    zeta = {(6, 1): 2.0e-3, (1, 1): 0.0}
    provenance = "test_magnetoelectric_parity: a hand-entered worked example, not a fitted table"
    native = gxtb_native.magnetoelectric(numbers, positions, uhf=1, zeta=zeta, provenance=provenance)
    ase_result = GxTB(uhf=1).get_magnetoelectric(atoms, zeta=zeta, provenance=provenance)
    assert native["converged"] is True
    assert native["spin"] == 0.5
    _assert_nested_parity(ase_result["tensor"], native["tensor"], "tensor")
    assert_surface_parity(ase_result["along_spin_axis"], native["along_spin_axis"])
    assert ase_result["scale"] == native["scale"]
    tensor = np.asarray(native["tensor"], dtype=float)
    assert tensor.shape == (3, 3, 3)
    scale = np.abs(tensor).max()
    assert scale > 1e-10, f"vacuous: the tensor is at the floor ({scale:.3e})"
    assert abs(native["scale"] - scale) <= 1e-15 * max(1.0, scale)
    assert np.allclose(np.asarray(native["along_spin_axis"], dtype=float), tensor[:, :, 2])
    assert native["multiplier_form_gap"] < 1e-7
    assert native["energy_weighted_gap"] < 1e-7
    twice = gxtb_native.magnetoelectric(
        numbers, positions, uhf=1, zeta={(6, 1): 4.0e-3, (1, 1): 0.0}, provenance=provenance
    )
    assert np.abs(np.asarray(twice["tensor"], dtype=float) - 2.0 * tensor).max() <= 1e-12 * scale
    assert provenance in native["zeta_provenance"]
    assert any("[magnetoelectric]" in line for line in native["warnings"]), native["warnings"]
    with pytest.raises(ValueError, match="SPIN-POLARIZED"):
        gxtb_native.magnetoelectric(
            numbers, positions, uhf=0, charge=-1, zeta=zeta, provenance=provenance
        )


def test_optical_activity_parity(hooh_atoms, water_atoms):
    """Native and ASE G'(omega) agree for chiral H2O2 at 0.02 Eh.

    The isotropic signal is nonzero on H2O2. Water at the selected origin
    has zero isotropic response. The cation of this peroxide geometry has
    an unstable RPA reference and raises a numerical input error.
    """
    atoms = hooh_atoms.copy()
    numbers, positions = _molecular(atoms)
    native = gxtb_native.optical_activity(numbers, positions, [0.02])
    ase_result = GxTB().get_optical_activity(atoms, omegas=[0.02])
    assert len(native) == 1 and len(ase_result) == 1
    mine, theirs = native[0], ase_result[0]
    assert mine["converged"] is True
    assert mine["omega"] == 0.02
    assert theirs["omega"] == mine["omega"] * Hartree
    assert_surface_parity(theirs["g_prime"], mine["g_prime"])
    assert_surface_parity(theirs["alpha_length"], np.asarray(mine["alpha_length"]) * Bohr**3)
    assert theirs["isotropic"] == mine["isotropic"]
    assert abs(mine["isotropic"]) > 1e-6, f"vacuous isotropic G': {mine['isotropic']:.3e}"
    assert 0.02 < mine["lowest_excitation"]
    assert any("[optical-activity]" in line for line in mine["warnings"]), mine["warnings"]
    water = water_atoms.copy()
    wn, wp = _molecular(water)
    achiral = gxtb_native.optical_activity(wn, wp, [0.02])[0]
    scale = np.abs(np.asarray(achiral["g_prime"], dtype=float)).max()
    assert abs(achiral["isotropic"]) <= 1e-10 * max(scale, 1e-300)
    with pytest.raises(ValueError, match="RPA instability"):
        gxtb_native.optical_activity(numbers, positions, [0.02], uhf=1, charge=1)
    # The electric-dipole-quadrupole tensor rides with G': traceless and
    # symmetric in its quadrupole pair.
    a_tensor = np.asarray(mine["dipole_quadrupole"], dtype=float)
    assert a_tensor.shape == (3, 3, 3)
    assert np.abs(a_tensor).max() > 1e-3
    assert np.abs(np.trace(a_tensor, axis1=1, axis2=2)).max() <= 1e-10 * np.abs(a_tensor).max()
    assert np.abs(a_tensor - np.transpose(a_tensor, (0, 2, 1))).max() <= 1e-12


def test_roa_parity(hooh_atoms, water_atoms):
    """ROA on the chiral H2O2 at 0.02 Eh: native and ASE agree mode by mode;
    the CIDs are nonzero; water has zero backward circular intensity
    differences with the chosen gauge origin."""
    atoms = hooh_atoms.copy()
    numbers, positions = _molecular(atoms)
    native = gxtb_native.roa(numbers, positions, 0.02)
    ase_result = GxTB().get_roa(atoms, omega=0.02)
    assert native["converged"] is True and native["hessian_converged"] is True
    assert native["omega"] == 0.02
    assert ase_result["omega"] == 0.02 * Hartree
    assert len(native["modes"]) == len(ase_result["modes"]) == 12
    for mine, theirs in zip(native["modes"], ase_result["modes"]):
        assert mine["rigid_body"] == theirs["rigid_body"]
        if mine["rigid_body"]:
            # A rigid-body row carries exact zeros on both surfaces (nothing to
            # compare above the floor); its frequency is 0.0 by construction.
            assert mine["frequency_cm"] == theirs["frequency_cm"] == 0.0
            continue
        assert_surface_parity(theirs["frequency_cm"], mine["frequency_cm"])
        assert_surface_parity(theirs["cid_backward"], mine["cid_backward"], floor=1e-12)
        assert_surface_parity(theirs["raman_activity"], mine["raman_activity"], floor=1e-12)
    vibrations = [m for m in native["modes"] if not m["rigid_body"]]
    assert len(vibrations) == 6
    assert sum(abs(m["cid_backward"]) > 1e-7 for m in vibrations) >= 3
    assert_surface_parity(ase_result["g_prime"], native["g_prime"])
    assert np.asarray(native["dg_prime_dr"], dtype=float).shape == (12, 3, 3)
    assert np.asarray(native["ddipole_quadrupole_dr"], dtype=float).shape == (12, 3, 3, 3)
    assert any("[roa]" in line for line in native["warnings"]), native["warnings"]
    water = water_atoms.copy()
    wn, wp = _molecular(water)
    achiral = gxtb_native.roa(wn, wp, 0.02)
    for mode in achiral["modes"]:
        if mode["rigid_body"]:
            continue
        assert mode["raman_activity"] > 0.0
        assert abs(mode["cid_backward"]) <= 1e-9


def test_magneto_optical_parity(methyl_atoms):
    """The magneto-optical response (the magneto-optical response) on the methyl doublet at one
    frequency: the same supplied zeta table, the same numbers on both
    surfaces, the tensor non-vacuous, antisymmetric in a<->b, EXACTLY linear
    in zeta at the Python surface, zero at omega = 0, and the closed-shell
    refusal by name."""
    atoms = methyl_atoms.copy()
    numbers, positions = _molecular(atoms)
    zeta = {(6, 1): 2.0e-3, (1, 1): 0.0}
    provenance = "test_magneto_optical_parity: a hand-entered worked example, not a fitted table"
    native = gxtb_native.magneto_optical(
        numbers, positions, [0.0, 0.02], uhf=1, zeta=zeta, provenance=provenance
    )
    ase_result = GxTB(uhf=1).get_magneto_optical(
        atoms, omegas=[0.0, 0.02], zeta=zeta, provenance=provenance
    )
    assert len(native) == 2 and len(ase_result) == 2
    for mine, theirs in zip(native, ase_result):
        assert mine["converged"] is True
        assert mine["spin"] == 0.5
        assert mine["omega"] * Hartree == theirs["omega"]
        _assert_nested_parity(theirs["tensor"], mine["tensor"], "tensor")
        # The static entry is zero BY CONSTRUCTION (D = 0 at omega = 0): a
        # vacuous parity there is the expected result, not a missing number.
        assert_surface_parity(
            theirs["vector"], mine["vector"], require_significant=mine["omega"] > 0.0
        )
        assert theirs["scale"] == mine["scale"]
    static, dynamic = native
    assert static["scale"] == 0.0, "at omega = 0 the odd half D vanishes"
    tensor = np.asarray(dynamic["tensor"], dtype=float)
    assert tensor.shape == (3, 3, 3)
    scale = np.abs(tensor).max()
    assert scale > 1e-10, f"vacuous: {scale:.3e}"
    assert dynamic["antisymmetry_defect"] <= 1e-13
    assert np.abs(tensor + tensor.transpose(1, 0, 2)).max() <= 1e-13 * scale
    assert 0.02 < dynamic["lowest_excitation"]
    twice = gxtb_native.magneto_optical(
        numbers, positions, [0.02], uhf=1, zeta={(6, 1): 4.0e-3, (1, 1): 0.0}, provenance=provenance
    )[0]
    assert np.abs(np.asarray(twice["tensor"], dtype=float) - 2.0 * tensor).max() <= 1e-12 * scale
    assert provenance in dynamic["zeta_provenance"]
    assert any("[magneto-optical]" in line for line in dynamic["warnings"]), dynamic["warnings"]
    with pytest.raises(ValueError, match="SPIN-POLARIZED"):
        gxtb_native.magneto_optical(
            numbers, positions, [0.02], uhf=0, charge=-1, zeta=zeta, provenance=provenance
        )


def test_spinor_dynamic_polarizability_parity(methyl_atoms):
    """The spinor dynamic polarizability (the spinor dynamic polarizability) on the methyl doublet
    at +omega and -omega: the same numbers on both surfaces, a Hermitian
    tensor (Re alpha^A = 0), alpha(-omega) = alpha(omega)*, a non-vacuous
    Faraday/Kerr part, exactly one precession root in the inertia
    certificate, and a missing zeta refused by name."""
    atoms = methyl_atoms.copy()
    numbers, positions = _molecular(atoms)
    zeta = {(6, 1): 2.0e-2, (1, 1): 0.0}
    provenance = (
        "test_spinor_dynamic_polarizability_parity: a hand-entered worked example, not a "
        "fitted table"
    )
    model_warning = r"MODEL \[(soc|spinor-alpha)\]"
    with pytest.warns(UserWarning, match=model_warning):
        native = gxtb_native.spinor_dynamic_polarizability(
            numbers, positions, [0.02, -0.02], uhf=1, zeta=zeta, provenance=provenance
        )
    with pytest.warns(UserWarning, match=model_warning):
        ase_result = GxTB(uhf=1).get_spinor_dynamic_polarizability(
            atoms, omegas=[0.02, -0.02], zeta=zeta, provenance=provenance
        )
    assert len(native) == 2 and len(ase_result) == 2
    for mine, theirs in zip(native, ase_result):
        assert mine["converged"] is True
        assert mine["omega"] * Hartree == theirs["omega"]
        for key in ("real", "imaginary", "antisymmetric"):
            _assert_nested_parity(theirs[key], (np.asarray(mine[key])*Bohr**3).tolist(), key)
        assert mine["precession_roots"] == 1
        assert mine["guard_eigenvalues"][0] < 0.0 < mine["guard_eigenvalues"][1]
        assert mine["hermiticity_defect"] <= 1e-9
    plus, minus = native
    real_plus = np.asarray(plus["real"], dtype=float)
    imag_plus = np.asarray(plus["imaginary"], dtype=float)
    scale = max(np.abs(real_plus).max(), np.abs(imag_plus).max())
    assert np.abs(real_plus - np.asarray(minus["real"], dtype=float)).max() <= 1e-8 * scale
    assert np.abs(imag_plus + np.asarray(minus["imaginary"], dtype=float)).max() <= 1e-8 * scale
    antisymmetric = np.asarray(plus["antisymmetric"], dtype=float)
    assert np.abs(antisymmetric).max() > 1e-8, "vacuous Faraday/Kerr tensor"
    assert np.abs(antisymmetric + antisymmetric.T).max() <= 1e-12 * scale
    assert provenance in plus["zeta_provenance"]
    assert any("[spinor-alpha]" in line for line in plus["warnings"]), plus["warnings"]
    with pytest.raises(ValueError, match="zeta"):
        gxtb_native.spinor_dynamic_polarizability(numbers, positions, [0.02], uhf=1)


def test_spinor_frequency_window_checks_both_signs_without_rejecting_exact_zero(methyl_atoms):
    numbers, positions = _molecular(methyl_atoms)
    options = {
        "uhf": 1,
        "zeta": {(6, 1): 0.02, (1, 1): 0.0},
        "provenance": "explicit methyl constants for the spinor frequency-window check",
        "near_resonance_window": 0.01,
    }

    def evaluate(frequencies):
        return gxtb_native.spinor_dynamic_polarizability(numbers, positions, frequencies, **options)

    def accepted(frequencies):
        with pytest.warns(UserWarning, match=r"MODEL \[(soc|spinor-alpha)\]"):
            result = evaluate(frequencies)
        assert all(row["converged"] for row in result)
        np.testing.assert_array_equal([row["omega"] for row in result], frequencies)
        return result

    zero = accepted([0.0, -0.0])
    assert zero[0]["precession_guard_eigenvalues"] == []
    np.testing.assert_array_equal(zero[0]["real"], zero[1]["real"])

    # Two accepted frequencies just inside the measured precession and
    # optical bounds. Exact zero is still permitted in the same sweep.
    lower, upper = 0.01022, 0.29390
    results = accepted([0.0, -lower, upper, -0.0, lower, -upper])
    assert results[0]["precession_guard_frequency"] == pytest.approx(
        lower - options["near_resonance_window"], abs=1e-14,
    )
    assert results[0]["precession_guard_eigenvalues"][0] < -1.e-5
    assert results[0]["guard_eigenvalues"][1] > 5.e-5
    for plus, minus in [(results[4], results[1]), (results[2], results[5])]:
        np.testing.assert_allclose(plus["real"], minus["real"], rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(plus["imaginary"], -np.asarray(minus["imaginary"]), rtol=1e-8, atol=1e-9)
    for sign in [-1, 1]:
        for outside, reason in [
            (0.01, "window .* of zero"),
            (0.01019, "precession certificate"),
            (0.29400, "inertia certificate"),
        ]:
            with pytest.raises(ValueError, match=reason):
                evaluate([0.0, sign * outside])


@pytest.mark.parametrize(
    ("limits", "reference_ok", "responses_ok"),
    [
        ({}, True, [True, True, True]),
        ({"spinor_scf_max_cycles": 1}, False, [True, True, True]),
        ({"response_max_iterations": 8, "response_tolerance": 1.7e-9}, True, [True, True, False]),
    ],
)
def test_spinor_polarizability_distinguishes_reference_frequency_and_sweep(
    methyl_atoms, limits, reference_ok, responses_ok,
):
    numbers, positions = _molecular(methyl_atoms)
    frequencies = [0.014, 0.042, 0.073]
    options = {
        "zeta": {(6, 1): 0.02, (1, 1): 0.0},
        "provenance": "explicit constants for spinor convergence comparison",
    }
    overall_ok = reference_ok and all(responses_ok)
    expected_warning = r"MODEL \[(soc|spinor-alpha)\]|WARNING \[(spinor-alpha|ncl-scf)\]"
    with pytest.warns(UserWarning, match=expected_warning):
        native = gxtb_native.spinor_dynamic_polarizability(
            numbers, positions, frequencies, uhf=1, **options, **limits
        )
    with pytest.warns(UserWarning, match=expected_warning):
        ase_result = GxTB(uhf=1).get_spinor_dynamic_polarizability(
            methyl_atoms, omegas=frequencies, **options, **limits
        )
    for result in (native, ase_result):
        expected_omega = frequencies if result is native else [frequency * Hartree for frequency in frequencies]
        assert [entry["omega"] for entry in result] == expected_omega
        assert [entry["reference_converged"] for entry in result] == [reference_ok] * 3
        assert [entry["response_converged"] for entry in result] == responses_ok
        assert [entry["overall_converged"] for entry in result] == [overall_ok] * 3
        assert [entry["converged"] for entry in result] == [reference_ok and flag for flag in responses_ok]
        for entry in result:
            assert any("MODEL [soc]" in line for line in entry["warnings"])
            assert any("WARNING [spinor-alpha]" in line for line in entry["warnings"]) is not overall_ok
            assert any("WARNING [ncl-scf]" in line for line in entry["warnings"]) is not reference_ok
    for ase_row, native_row in zip(ase_result, native):
        for key in ("real", "imaginary", "antisymmetric"):
            _assert_nested_parity(ase_row[key], (np.asarray(native_row[key])*Bohr**3).tolist(), key)
        assert ase_row["max_residual"] == pytest.approx(native_row["max_residual"], abs=1e-12)



def test_broken_symmetry_exchange_parity():
    """The broken-symmetry exchange coupling (broken-symmetry exchange coupling) on two H atoms
    6 bohr apart (the localized regime: <S^2>_BS = 0.986 there, 0.823 at
    4 bohr, as the Rust localized-limit gate measures): the same numbers on
    both surfaces, a localized BS with <S^2> near 1, antiferromagnetic J, the
    Yamaguchi / Noodleman / Bencini relations, and the refusal of a
    non-high-spin request by name."""
    distance = 6.0 * Bohr
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, distance]])
    numbers, positions = _molecular(atoms)
    native = gxtb_native.broken_symmetry_exchange(numbers, positions, [0], [1], 2)
    ase_result = GxTB(uhf=2).get_broken_symmetry_exchange(atoms, site_a=[0], site_b=[1])
    for key in ("j_yamaguchi", "j_noodleman", "j_bencini"):
        assert ase_result[key] == native[key] * Hartree, key
    assert native["localized"] is True
    assert native["unpaired"] == [1, 1]
    assert native["j_yamaguchi"] < 0.0
    assert abs(native["broken_symmetry"]["spin_squared"] - 1.0) < 0.1
    delta_e = native["broken_symmetry"]["energy"] - native["high_spin"]["energy"]
    delta_s2 = native["high_spin"]["spin_squared"] - native["broken_symmetry"]["spin_squared"]
    assert native["j_yamaguchi"] == pytest.approx(delta_e / delta_s2, rel=1e-12)
    assert native["j_noodleman"] == pytest.approx(delta_e, rel=1e-12)
    assert native["j_bencini"] == pytest.approx(delta_e / 2.0, rel=1e-12)
    assert "H = -2 J" in native["convention"]
    with pytest.raises(ValueError, match="at least 3"):
        gxtb_native.broken_symmetry_exchange(numbers, positions, [0], [1], 0)


def test_cotton_mouton_constant_parity(water_atoms):
    """The Cotton-Mouton CONSTANT (the scalar) on both surfaces: the same
    temperature, the same pieces, the same cm^3 G^-2 mol^-1; and the
    Langevin term exactly 1/T at the Python surface."""
    atoms = water_atoms.copy()
    numbers, positions = _molecular(atoms)
    bare = gxtb_native.cotton_mouton(numbers, positions)
    assert bare["constant"] is None
    native = gxtb_native.cotton_mouton(numbers, positions, temperature=298.15)
    ase_result = GxTB().get_cotton_mouton(atoms, temperature=298.15)
    assert native["converged"] is True
    _assert_nested_parity(ase_result["constant"], native["constant"], "constant")
    constant = native["constant"]
    assert constant["temperature"] == 298.15
    assert abs(constant["bracket"] - constant["delta_eta"] - constant["langevin"]) <= 1e-15 * abs(constant["bracket"])
    assert abs(constant["langevin"]) > 10.0 * abs(constant["delta_eta"]), "the Langevin term should dominate on water"
    warm = gxtb_native.cotton_mouton(numbers, positions, temperature=596.3)["constant"]
    assert abs(warm["langevin"] * 2.0 - constant["langevin"]) <= 1e-10 * abs(constant["langevin"])
    with pytest.raises(ValueError, match="temperature"):
        gxtb_native.cotton_mouton(numbers, positions, temperature=0.0)
