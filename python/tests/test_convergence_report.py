# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""design §2.2 convergence-report policy, END TO END on Python and ASE.

The policy: a linear-response solve that did NOT converge is still returned —
throwing the result away would lose work the caller may still want — but it is
never SILENT. Rust enforces that with `…::converged` plus the
`WARNING [cpscf]` lines carried in the result and pushed to the warning sink,
and gates it with artificially capped solves
(`response::polarizability::…::artificial_non_convergence_reaches_the_polarizability_result_and_the_sink`,
`hessian::relaxed_total`, `response::{geometry_density,solver,second_order,raman}`).

design §2.2's last sentence asks for the same gate at the END of each surface,
and it did not exist: `gxtb_rs.polarizability` returned `{tensor, isotropic}`
and nothing else, so a capped CPHF reached Python indistinguishable from a
converged one. This module mirrors the Rust gate through the native wrapper
and through the ASE calculator.

`response_max_iterations=1` is the artificial cap. It is a real keyword on both
surfaces precisely so this test can exist; nothing else should lower it.
"""

from __future__ import annotations

import warnings as warnings_module

import numpy as np
import pytest

from gxtb_rs import gxtb_native

from conftest import assert_surface_parity

CPSCF_PREFIX = "WARNING [cpscf]"


def test_a_converged_solve_reports_converged(water):
    """The control: without the cap, `converged` is True and nothing warns.

    Without this the capped assertions below would pass on a surface that
    reports `converged = False` unconditionally.
    """
    numbers, positions = water
    with warnings_module.catch_warnings(record=True) as raised:
        warnings_module.simplefilter("always")
        result = gxtb_native.polarizability(numbers, positions)
    assert result["converged"] is True
    assert result["warnings"] == []
    assert result["max_residual"] < 1.0e-6
    assert not [w for w in raised if CPSCF_PREFIX in str(w.message)]


def test_capped_cpscf_reaches_the_native_surface(water):
    """One CG iteration per axis: returned, flagged, and warned about."""
    numbers, positions = water
    with warnings_module.catch_warnings(record=True) as raised:
        warnings_module.simplefilter("always")
        result = gxtb_native.polarizability(
            numbers, positions, response_max_iterations=1
        )
    # RETURNED, not refused -- the policy forbids a silent wrong answer, not a
    # flagged one.
    assert np.isfinite(np.asarray(result["tensor"], dtype=float)).all()
    assert result["converged"] is False, "an unconverged solve reported as converged"
    assert result["warnings"], "no WARNING [cpscf] line reached the native surface"
    for line in result["warnings"]:
        assert line.startswith(CPSCF_PREFIX), line
    # The second channel: a caller that reads only `result["tensor"]` must
    # still be told, so every line is also a real Python warning.
    warned = [str(w.message) for w in raised]
    for line in result["warnings"]:
        assert line in warned, f"{line!r} was not raised as a Python warning"


def test_capped_cpscf_changes_the_numbers(water):
    """The cap really does break the solve, so the flag is not decorative."""
    numbers, positions = water
    converged = gxtb_native.polarizability(numbers, positions)["tensor"]
    with warnings_module.catch_warnings():
        warnings_module.simplefilter("ignore")
        capped = gxtb_native.polarizability(
            numbers, positions, response_max_iterations=1
        )["tensor"]
    assert not np.allclose(converged, capped, rtol=1e-8, atol=0.0), (
        "one CG iteration reproduced the converged tensor; the cap is not "
        "reaching the solver and this gate would be vacuous"
    )


def test_capped_cpscf_reaches_the_ase_surface(water):
    """Same cap, through `GxTB.get_polarizability`."""
    ase = pytest.importorskip("ase")
    from ase import Atoms
    from gxtb_rs.gxtb_ase import Bohr

    from gxtb_rs.gxtb_ase import GxTB

    numbers, positions = water
    atoms = Atoms(numbers=numbers, positions=np.asarray(positions) * Bohr)
    calc = GxTB()
    with pytest.warns(UserWarning, match=r"\[cpscf\]"):
        tensor = calc.get_polarizability(atoms, response_max_iterations=1)
    assert np.isfinite(np.asarray(tensor, dtype=float)).all()
    # The ASE results dict is where an ASE workflow looks, so the verdict has
    # to be there too -- not only in a warning that a script may have muted.
    assert calc.converged is False
    assert calc.warnings, "calc.warnings is empty"
    for line in calc.warnings:
        assert line.startswith(CPSCF_PREFIX), line


def test_ase_reports_converged_without_the_cap(water):
    ase = pytest.importorskip("ase")
    from ase import Atoms
    from gxtb_rs.gxtb_ase import Bohr

    from gxtb_rs.gxtb_ase import GxTB

    numbers, positions = water
    atoms = Atoms(numbers=numbers, positions=np.asarray(positions) * Bohr)
    calc = GxTB()
    calc.get_polarizability(atoms)
    assert calc.converged is True
    # `calc.warnings`, NOT `calc.results["warnings"]`: the report deliberately
    # does not live in `results` (see `test_calc_results_holds_only_ase_
    # properties`), so `results.get("warnings", [])` is `[]` whatever happened
    # and asserting on it proves nothing.
    assert calc.warnings == []


#: The BvK torus the capped periodic gates run on. [1,1,1] will NOT do: the
#: occupied-virtual space of H2 in one 3.2 A cell is small enough that the d/dk
#: field solve reaches residual 0 in ONE CG application, so
#: `response_max_iterations=1` would be a vacuous cap and the gate would pass
#: for the wrong reason. On [2,1,1] the uncapped solve needs 7 applications
#:, and the control below asserts that.
CAPPED_TORUS = [2, 1, 1]


def test_capped_pbc_field_response_reaches_the_native_surface(hydrogen_cell):
    """The periodic electric-field response dielectric tensor, capped: returned, flagged, warned about.

    The PERIODIC half of the same policy. `dielectric_tensor` is a d/dk
    Sternheimer solve per Cartesian axis, and until it was wired there was no
    surface on which a capped one could be observed at all.
    """
    numbers, positions, cell = hydrogen_cell
    control = gxtb_native.dielectric_tensor(
        numbers, positions, cell, replication=CAPPED_TORUS
    )
    assert control["converged"] is True
    assert control["warnings"] == []
    assert control["iterations"] > 3, (
        f"the uncapped {CAPPED_TORUS} solve took only {control['iterations']} "
        "operator applications (one per axis), so a cap of 1 cannot fail and "
        "the assertions below would be vacuous"
    )

    with warnings_module.catch_warnings(record=True) as raised:
        warnings_module.simplefilter("always")
        capped = gxtb_native.dielectric_tensor(
            numbers, positions, cell, replication=CAPPED_TORUS,
            response_max_iterations=1,
        )
    assert np.isfinite(np.asarray(capped["epsilon_infinity"], dtype=float)).all()
    assert capped["converged"] is False
    assert capped["warnings"], "no WARNING [cpscf] line reached the native surface"
    for line in capped["warnings"]:
        assert line.startswith(CPSCF_PREFIX), line
    assert capped["provenance"].startswith("Unconverged"), capped["provenance"]
    warned = [str(w.message) for w in raised]
    for line in capped["warnings"]:
        assert line in warned, f"{line!r} was not raised as a Python warning"
    assert not np.allclose(
        np.asarray(capped["epsilon_infinity"], dtype=float),
        np.asarray(control["epsilon_infinity"], dtype=float),
        rtol=1e-8,
        atol=0.0,
    ), "the cap did not change the tensor, so it is not reaching the solver"


def test_capped_pbc_born_charges_reach_the_native_surface(hydrogen_cell):
    """`source='dfpt'` is a response route too, and carries the same contract."""
    numbers, positions, cell = hydrogen_cell
    with warnings_module.catch_warnings(record=True) as raised:
        warnings_module.simplefilter("always")
        capped = gxtb_native.born_charges(
            numbers, positions, cell, replication=CAPPED_TORUS, source="dfpt",
            response_max_iterations=1,
        )
    assert capped["source"] == "dfpt"
    assert np.isfinite(np.asarray(capped["tensors"], dtype=float)).all()
    assert capped["converged"] is False
    assert capped["warnings"]
    for line in capped["warnings"]:
        assert line.startswith(CPSCF_PREFIX), line
    warned = [str(w.message) for w in raised]
    for line in capped["warnings"]:
        assert line in warned


def test_capped_pbc_field_response_reaches_the_ase_surface(hydrogen_cell):
    """Same cap, through `GxTB.get_dielectric_tensor` -- and NOT via `results`."""
    ase = pytest.importorskip("ase")
    from ase import Atoms
    from gxtb_rs.gxtb_ase import Bohr

    from gxtb_rs.gxtb_ase import GxTB

    numbers, positions, cell = hydrogen_cell
    atoms = Atoms(
        numbers=numbers,
        positions=np.asarray(positions) * Bohr,
        cell=np.asarray(cell) * Bohr,
        pbc=True,
    )
    calc = GxTB(dfpt_replication=CAPPED_TORUS)
    with pytest.warns(UserWarning, match=r"\[cpscf\]"):
        result = calc.get_dielectric_tensor(atoms, response_max_iterations=1)
    assert np.isfinite(np.asarray(result["epsilon_infinity"], dtype=float)).all()
    assert result["converged"] is False
    assert calc.converged is False
    assert calc.warnings
    for line in calc.warnings:
        assert line.startswith(CPSCF_PREFIX), line


def test_the_berry_route_certifies_the_scf_rather_than_a_solve(hydrogen_cell):
    """Berry has NO response solve, so its `converged` is the SCC's -- and it
    is a real flag, not `None`.

    Reporting `None` here would be the honest answer only if nothing could be
    established; the Wilson loop reads the converged ground state directly, so
    the SCF's own verdict IS the verdict, and `response_max_iterations` has
    deliberately no meaning on this entry point.
    """
    numbers, positions, cell = hydrogen_cell
    result = gxtb_native.berry_polarization(
        numbers, positions, cell, replication=[3, 1, 1]
    )
    assert result["converged"] is True
    assert result["warnings"], "the unsampled directions must be warned about"
    assert result["provenance"] == "Analytic"
    # And the knob that would imply one is REFUSED rather than ignored: an
    # accepted-and-dropped `response_max_iterations` would read as "the cap was
    # honoured and the result still converged".
    with pytest.raises(TypeError):
        gxtb_native.berry_polarization(
            numbers, positions, cell, replication=[3, 1, 1],
            response_max_iterations=1,
        )


def test_anharmonic_paths_report_convergence_and_provenance(water):
    """The analytic and displaced force fields both certify their solves."""
    numbers, positions = water
    for route, provenance in (
        ("analytic", "Analytic"),
        ("mode-differenced", "FiniteDifference"),
    ):
        result = gxtb_native.anharmonic(numbers, positions, route=route)
        assert result["route"] == route
        assert result["provenance"].startswith(provenance)
        assert result["converged"] is True
        assert np.isfinite(result["max_residual"])
        assert result["max_residual"] > 0.0
        assert isinstance(result["warnings"], list)


def test_the_report_keys_survive_the_native_wrapper(water):
    """`gxtb_native` rebuilds its result dicts field by field.

    That is exactly how the report went missing: three wrappers
    (`polarizability`, `excitations`, `vibrational_spectra`) listed the arrays
    they wanted and silently dropped everything else. Assert the keys are on
    the wrapper's dict, not merely on the extension's.
    """
    numbers, positions = water
    for result in (
        gxtb_native.polarizability(numbers, positions),
        gxtb_native.excitations(numbers, positions, n_states=2),
        gxtb_native.vibrational_spectra(numbers, positions, ir=False, raman=False),
    ):
        assert "converged" in result
        assert "warnings" in result
        assert isinstance(result["warnings"], list)


QUARTIC_TIMING = "MEASURED [quartic-engine]"


def test_the_quartic_stage_timing_surfaces_exactly_once(dihydrogen):
    """design §12 (the heavy-gate backlog)'s stage-cost line reaches Python ONCE per call.

    The engine used to send it down BOTH channels: the warning sink, which this
    entry point captures bare, and the result's `warnings`, which the report
    printer re-logs indented. The merge compares exact text, so it could not
    tell the two copies apart and every call raised the line twice. The count
    below is by substring, not equality, so an indented copy counts as a second
    raise.
    """
    numbers, positions = dihydrogen
    with warnings_module.catch_warnings(record=True) as raised:
        warnings_module.simplefilter("always")
        result = gxtb_native.analytic_quartic_force_constants(
            numbers, positions, [[2, 2, 2, 2]]
        )
    timing_raised = [w for w in raised if QUARTIC_TIMING in str(w.message)]
    assert len(timing_raised) == 1, [str(w.message) for w in timing_raised]
    assert issubclass(timing_raised[0].category, UserWarning)
    # The structured channel carries the SAME single line the warning module
    # raised, so a caller reading `result["warnings"]` sees it once as well.
    timing_carried = [line for line in result["warnings"] if QUARTIC_TIMING in line]
    assert timing_carried == [str(timing_raised[0].message)], timing_carried
    # A cost measurement is not a verdict: it must not flip the flag.
    assert result["converged"] is True


# ---------------------------------------------------------------------------
# Regression: `get_hessian()` / `get_frequencies()` must UPDATE `calc.converged`
#
# `gxtb_native.hessian` and `gxtb_native.frequencies` return BARE ARRAYS, and
# `GxTB._record` returns a non-dict unchanged -- so a Hessian
# left `calc.converged` at whatever the previous call had set. A user who asked
# for a Hessian and then checked the flag got a STALE answer, which is the
# silent-unconverged-result failure design §2.2 exists to prevent, one level up.
# The getters now go through the reported native entry points.
# ---------------------------------------------------------------------------


def _capped_calc(**kwargs):
    from gxtb_rs.gxtb_ase import GxTB

    return GxTB(response_max_iterations=1, **kwargs)


def _water_atoms(water):
    from ase import Atoms

    # NOT `ase.units.Bohr` (a review, the rule
    # `test_surface_parity.py` and `test_ase_wiring.py` already follow). The
    # calculator turns these Angstrom back into bohr with the CRATE's CODATA
    # 2018 constant; ASE's older one differs by 6.41e-10 relative, so the ASE
    # side would compute at a geometry scaled by that much and every native
    # comparison below would measure the two constants instead of the wiring.
    from gxtb_rs.gxtb_ase import Bohr

    numbers, positions = water
    return Atoms(numbers=numbers, positions=np.asarray(positions) * Bohr)


def test_capped_cpscf_reaches_the_native_hessian_report(water):
    """`hessian_report` returns the matrix AND the verdict.

    The control leg is not decoration: it is what makes the capped leg mean
    something. A surface that reported `converged = False` unconditionally
    would pass the capped assertions alone.
    """
    numbers, positions = water
    control = gxtb_native.hessian_report(numbers, positions)
    assert control["converged"] is True
    assert control["warnings"] == []

    with warnings_module.catch_warnings(record=True) as raised:
        warnings_module.simplefilter("always")
        capped = gxtb_native.hessian_report(
            numbers, positions, response_max_iterations=1
        )
    matrix = np.asarray(capped["hessian"], dtype=float)
    assert matrix.shape == (3 * len(numbers), 3 * len(numbers))
    assert np.isfinite(matrix).all(), "the matrix must be RETURNED, not refused"
    assert capped["converged"] is False
    assert capped["warnings"]
    for line in capped["warnings"]:
        assert line.startswith(CPSCF_PREFIX), line
    assert capped["provenance"].startswith("Unconverged"), capped["provenance"]
    warned = [str(w.message) for w in raised]
    for line in capped["warnings"]:
        assert line in warned, f"{line!r} was not raised as a Python warning"
    # NON-VACUITY: one CG iteration must actually change the matrix, or the cap
    # is not reaching the CPHF and every assertion above is decorative.
    assert not np.allclose(
        matrix, np.asarray(control["hessian"], dtype=float), rtol=1e-8, atol=0.0
    ), "the cap did not change the Hessian, so it is not reaching the solver"


def test_get_hessian_updates_calc_converged(water):
    """THE regression gate. `get_hessian()` still returns eV/Angstrom**2, and
    `calc.converged` is now False with the `WARNING [cpscf]` lines filed."""
    pytest.importorskip("ase")
    atoms = _water_atoms(water)

    calc = _capped_calc()
    with pytest.warns(UserWarning, match=r"\[cpscf\]"):
        matrix = calc.get_hessian(atoms)
    matrix = np.asarray(matrix, dtype=float)
    assert matrix.shape == (3 * len(atoms), 3 * len(atoms))
    assert np.isfinite(matrix).all()
    assert calc.converged is False, (
        "get_hessian() left calc.converged untouched -- the bare-array native "
        "call is back and _record cannot see it"
    )
    assert calc.warnings
    for line in calc.warnings:
        assert line.startswith(CPSCF_PREFIX), line

    # The control, on a fresh calculator: an uncapped Hessian must NOT flip the
    # flag, or the assertion above would hold for any Hessian at all.
    from gxtb_rs.gxtb_ase import GxTB

    clean = GxTB()
    clean.get_hessian(atoms)
    assert clean.converged is True
    assert clean.warnings == []


def test_get_frequencies_updates_calc_converged(water):
    """The mirror of the Hessian gate, on the frequency getter."""
    pytest.importorskip("ase")
    atoms = _water_atoms(water)

    calc = _capped_calc()
    with pytest.warns(UserWarning, match=r"\[cpscf\]"):
        freqs = calc.get_frequencies(atoms)
    freqs = np.asarray(freqs, dtype=float)
    assert freqs.shape == (3 * len(atoms),)
    assert np.isfinite(freqs).all()
    assert calc.converged is False
    assert calc.warnings
    for line in calc.warnings:
        assert line.startswith(CPSCF_PREFIX), line

    from gxtb_rs.gxtb_ase import GxTB

    clean = GxTB()
    clean.get_frequencies(atoms)
    assert clean.converged is True
    assert clean.warnings == []


def test_the_hessian_reports_carry_the_full_verdict(water):
    """`get_hessian_report()` / `get_frequencies_report()` HAND BACK what the
    plain getters only file, and the matrix is the same one in the same unit."""
    pytest.importorskip("ase")
    # The calculator's OWN conversion pair, the one `get_hessian_report`
    # applies. With `ase.units.Bohr` here and in `_water_atoms` this gate
    # failed at 2.05e-6 relative (1.24e-7 eV/Angstrom**2 absolute, 43/43
    # elements) on, while the two reports agree BIT FOR BIT
    # once both sides use one constant: the geometry
    # was 6.41e-10 off, and the unit factor (Bohr**2) 1.28e-9.
    from gxtb_rs.gxtb_ase import Bohr, Hartree

    from gxtb_rs.gxtb_ase import GxTB

    atoms = _water_atoms(water)
    calc = GxTB()
    report = calc.get_hessian_report(atoms)
    for key in ("hessian", "converged", "max_residual", "warnings", "messages",
                "antisymmetry", "provenance"):
        assert key in report, key
    assert report["converged"] is True
    # eV/Angstrom**2 here, Hartree/Bohr**2 natively -- one conversion, stated.
    # `assert_surface_parity` rather than a bare `assert_allclose`: these are
    # two separate runs of a rayon-PARALLEL assembly, so the elements that are
    # pure cancellation land on different last bits from one run to the next
    # and an `atol=0` bound there would test the thread schedule.
    numbers, positions = water
    native = np.asarray(
        gxtb_native.hessian_report(numbers, positions)["hessian"], dtype=float
    )
    assert_surface_parity(
        np.asarray(report["hessian"], dtype=float), native * (Hartree / Bohr**2)
    )

    frequencies = calc.get_frequencies_report(atoms)
    assert frequencies["converged"] is True
    assert_surface_parity(
        np.asarray(frequencies["frequencies_cm"], dtype=float),
        np.asarray(calc.get_frequencies(atoms), dtype=float),
        floor=1.0,
    )


# ---------------------------------------------------------------------------
# Regression: the convergence report must NOT live in `calc.results`
# ---------------------------------------------------------------------------


def _ase():
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.calculators.calculator import all_properties
    from ase.calculators.singlepoint import SinglePointCalculator

    return Atoms, all_properties, SinglePointCalculator


def test_calc_results_holds_only_ase_properties(tmp_path):
    """`results` is ASE's namespace, and its vocabulary is closed.

    A foreign key there is not a cosmetic problem: `SinglePointCalculator(
    atoms, **calc.results)` asserts every key is an ASE property, and that
    call is what a trajectory writer and every "keep the optimised structure"
    idiom performs at the END of a run. Shipping `warnings`/`converged` in
    `results` therefore broke optimisation workflows at their last step while
    every single-point test still passed. The report lives on the calculator
    as `calc.warnings` / `calc.converged` instead.
    """
    Atoms, all_properties, SinglePointCalculator = _ase()
    from gxtb_rs.gxtb_ase import GxTB

    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.79, 0.60], [0.0, -0.79, 0.60]],
    )
    atoms.calc = GxTB()
    atoms.get_potential_energy()

    foreign = sorted(set(atoms.calc.results) - set(all_properties))
    assert not foreign, f"calc.results carries non-ASE keys: {foreign}"

    # The exact call that used to raise.
    SinglePointCalculator(atoms, **atoms.calc.results)

    # And the report is still reachable, on the calculator.
    assert hasattr(atoms.calc, "warnings")
    assert hasattr(atoms.calc, "converged")
    assert atoms.calc.converged is True
    assert atoms.calc.warnings == []


def test_an_optimisation_can_write_and_reread_its_trajectory(tmp_path):
    """End-to-end guard for the same failure, through the path users hit.

    An optimisation that writes a trajectory serialises `calc.results` at
    every step; reading it back reconstructs a `SinglePointCalculator` from
    those entries. This is the whole reported bug ("a key error at the end of
    a CLI structure optimisation") in one test.
    """
    Atoms, _all_properties, _spc = _ase()
    pytest.importorskip("ase.optimize")
    from ase.io import read
    from ase.optimize import BFGS

    from gxtb_rs.gxtb_ase import GxTB

    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.79, 0.60], [0.0, -0.79, 0.60]],
    )
    atoms.calc = GxTB()
    path = tmp_path / "opt.traj"
    BFGS(atoms, trajectory=str(path), logfile=None).run(fmax=0.2, steps=2)

    frames = read(str(path), index=":")
    assert len(frames) >= 1
    # Every frame must carry a usable energy, i.e. the results really made the
    # round trip rather than being dropped or raising on the way out.
    #
    # This used to compare `frame.get_potential_energy()` to ITSELF, which is
    # true of any float and of NaN's absence only by accident (compliance
    # a review finding). Assert both halves that actually say something: the
    # stored value is finite, and it is the energy THIS calculator gives for
    # that geometry -- so a trajectory that round-tripped a stale or
    # zero-filled `results` fails here.
    for frame in frames:
        stored = frame.get_potential_energy()
        assert np.isfinite(stored), f"trajectory frame carries {stored!r}"
        recomputed = frame.copy()
        recomputed.calc = GxTB()
        assert stored == pytest.approx(recomputed.get_potential_energy(), abs=1.0e-8)
