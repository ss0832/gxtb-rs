# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""The six design §2.2 response-solver controls, on the Python and ASE surfaces.

`src/response/solver_config.rs` has carried all six since the response-framework foundation, but only
`response_max_iterations` was reachable from Python -- so a caller could not
loosen the CG tolerance, could not raise the acceptance threshold, and could
not move the degeneracy screen that decides whether a response is solved at
all. This module asserts that each one REACHES THE SOLVER (not merely that the
keyword is accepted) and that an inconsistent pair is refused with the
library's own message.

Every probe asserts its own NON-VACUITY. A keyword that is silently ignored
produces exactly the default answer, so "the call succeeded" proves nothing;
each test names the measured difference it requires. The numbers in the
comments are what this fixture produced and are there so a probe
that stops discriminating is recognisable as such rather than merely green.
"""

from __future__ import annotations

import warnings as warnings_module

import numpy as np
import pytest

from gxtb_rs import gxtb_native

CONTROLS = (
    "response_max_iterations",
    "response_tolerance",
    "response_accept_residual",
    "response_divergence_factor",
    "response_min_denominator",
    "response_preconditioner_floor",
)


def _quiet(**kwargs):
    """`polarizability` on the module fixture with the warnings muted."""

    def call(numbers, positions):
        with warnings_module.catch_warnings():
            warnings_module.simplefilter("ignore")
            return gxtb_native.polarizability(numbers, positions, **kwargs)

    return call


def test_passing_the_defaults_explicitly_changes_nothing(water):
    """The bit-parity half of the contract.

    `response_solver_config` in `src/python.rs` writes only the fields the
    caller passed, so omitting a control and spelling out its default must give
    the identical `f64`s -- which is what keeps the default molecular path
    bit-identical now that the six keywords exist.
    """
    numbers, positions = water
    default = gxtb_native.polarizability(numbers, positions)
    spelled_out = gxtb_native.polarizability(
        numbers,
        positions,
        response_max_iterations=500,
        response_tolerance=1.0e-10,
        response_accept_residual=1.0e-6,
        response_divergence_factor=1.0e6,
        response_min_denominator=1.0e-3,
        response_preconditioner_floor=1.0e-10,
    )
    np.testing.assert_array_equal(
        np.asarray(spelled_out["tensor"], dtype=float),
        np.asarray(default["tensor"], dtype=float),
    )
    assert spelled_out["max_residual"] == default["max_residual"]
    assert spelled_out["converged"] is default["converged"] is True


def test_response_max_iterations_reaches_the_cg_loop(water):
    """The cap: one iteration leaves a residual 15 orders of magnitude worse."""
    numbers, positions = water
    tight = gxtb_native.polarizability(numbers, positions)
    capped = _quiet(response_max_iterations=1)(numbers, positions)
    # Measured: 2.228e-16 converged vs 1.928e-1 after one iteration.
    assert tight["converged"] is True and capped["converged"] is False
    assert capped["max_residual"] > 1.0e-3 > tight["max_residual"]
    assert not np.array_equal(
        np.asarray(capped["tensor"], dtype=float),
        np.asarray(tight["tensor"], dtype=float),
    ), "one CG iteration reproduced the converged tensor; the cap did not reach the solver"


def test_response_tolerance_reaches_the_cg_loop(water):
    """A LOOSE tolerance stops the CG an iteration earlier, so the tensor moves.

    1e-2 and not 1e-3: on this fixture the residual falls 1.93e-1 -> 5.71e-3 ->
    2.23e-16, so a 1e-3 threshold is only met by the SAME final iteration that
    1e-10 is, and the probe would be vacuous. `accept_residual` has to be
    raised alongside, because an acceptance TIGHTER than the tolerance is
    refused by `validate()` -- which is itself part of the contract and is
    asserted below.
    """
    numbers, positions = water
    tight = gxtb_native.polarizability(numbers, positions)
    loose = gxtb_native.polarizability(
        numbers,
        positions,
        response_tolerance=1.0e-2,
        response_accept_residual=1.0e-1,
    )
    assert tight["converged"] is True and loose["converged"] is True
    # Measured: 5.7058e-3 against 2.2280e-16.
    assert loose["max_residual"] > 1.0e-4 > tight["max_residual"], (
        f"a 1e-2 CG tolerance stopped at residual {loose['max_residual']:.3e}, "
        f"no later than the 1e-10 run ({tight['max_residual']:.3e}) -- the "
        "keyword is not reaching the solver and this gate would be vacuous"
    )
    assert not np.array_equal(
        np.asarray(loose["tensor"], dtype=float),
        np.asarray(tight["tensor"], dtype=float),
    ), "the loosened solve reproduced the tight tensor bit for bit"


def test_response_accept_residual_decides_the_verdict_not_the_solve(water):
    """`accept_residual` is a POLICY on the finished solve.

    Same cap, same iterations, same tensor -- and a different VERDICT. With the
    default 1e-6 the one-iteration solve is `converged = False` and warns that
    it "did NOT converge"; raised above the residual it becomes `converged =
    True` with a "loose convergence" warning naming the threshold. That pair is
    the knob's whole meaning, and it is the observable that proves the value
    reached the acceptance check rather than the CG loop.
    """
    numbers, positions = water
    strict = _quiet(response_max_iterations=1)(numbers, positions)
    lenient = _quiet(response_max_iterations=1, response_accept_residual=1.0)(
        numbers, positions
    )
    # NON-VACUITY: the capped solve is far outside the default threshold, so
    # raising it is a decision and not a no-op (measured 1.93e-1).
    assert strict["max_residual"] > 1.0e-6
    assert strict["max_residual"] < 1.0
    assert strict["converged"] is False
    assert lenient["converged"] is True, (
        "raising accept_residual above the residual did not change the verdict; "
        "the keyword is not reaching the acceptance check"
    )
    # The SOLVE is untouched: identical residual and identical tensor.
    assert lenient["max_residual"] == strict["max_residual"]
    np.testing.assert_array_equal(
        np.asarray(lenient["tensor"], dtype=float),
        np.asarray(strict["tensor"], dtype=float),
    )
    assert any("loose convergence" in line for line in lenient["warnings"]), (
        lenient["warnings"]
    )
    assert any("did NOT converge" in line for line in strict["warnings"]), (
        strict["warnings"]
    )


def test_response_divergence_factor_reaches_the_guard(water):
    """The non-SPD guard, driven from the other side.

    Below the very first relative residual (1.0, before any iteration) every
    solve looks divergent, so the guard must fire and REFUSE. The control leg
    is the default run above: the same call at 1e6 returns a converged tensor.
    """
    numbers, positions = water
    assert gxtb_native.polarizability(numbers, positions)["converged"] is True
    with pytest.raises(ValueError) as excinfo:
        gxtb_native.polarizability(
            numbers, positions, response_divergence_factor=1.0e-30
        )
    message = str(excinfo.value)
    assert "diverged" in message, message
    assert "divergence" in message or "1.0e-30" in message or "1e-30" in message, message


def test_response_min_denominator_screens_a_near_degenerate_pair(water):
    """The degeneracy screen (E_h) refuses rather than solving badly.

    Raised far above every occupied-virtual gap in the molecule (measured
    smallest gap 7.38e-1 Eh), EVERY pair is inside the screen and the solve is
    refused with a typed error. The control leg is what makes this
    non-vacuous: the same call at the 1e-3 default succeeds.
    """
    numbers, positions = water
    assert gxtb_native.polarizability(numbers, positions)["converged"] is True
    with pytest.raises(ValueError) as excinfo:
        gxtb_native.polarizability(
            numbers, positions, response_min_denominator=1.0e3
        )
    message = str(excinfo.value)
    assert "degeneracy screen" in message, message
    assert "min_denominator" in message, message


def test_response_preconditioner_floor_reaches_the_jacobi_step(water):
    """The Jacobi floor changes the PRECONDITIONER, so the iterate path moves.

    A floor of 1.0 Eh is far above every orbital-energy difference here, so
    `z = r / max(|d_eps|, floor)` becomes `z = r` and the search directions are
    different ones. The solve still converges (the operator is unchanged), so
    the observable is the residual it lands on: 5.4064e-16 against 2.2280e-16.
    """
    numbers, positions = water
    default = gxtb_native.polarizability(numbers, positions)
    floored = gxtb_native.polarizability(
        numbers, positions, response_preconditioner_floor=1.0
    )
    assert floored["converged"] is True
    assert floored["max_residual"] != default["max_residual"], (
        "the preconditioner floor left the residual bit-identical, so it is not "
        "reaching the Jacobi step and this gate would be vacuous"
    )


def test_an_acceptance_tighter_than_the_tolerance_is_refused(water):
    """The library's OWN message, not a re-worded one.

    `ResponseSolverConfig::validate` rejects `accept_residual < tolerance`
    because it would refuse every converged solve. The Python surface maps that
    through `to_py_err`, so the text a user sees is the text the library wrote.
    """
    numbers, positions = water
    with pytest.raises(ValueError) as excinfo:
        gxtb_native.polarizability(
            numbers,
            positions,
            response_tolerance=1.0e-6,
            response_accept_residual=1.0e-12,
        )
    message = str(excinfo.value)
    assert "response solver config" in message, message
    assert "accept_residual" in message and "tolerance" in message, message
    assert "must not be tighter than" in message, message


@pytest.mark.parametrize(
    "control,value",
    [
        ("response_max_iterations", 0),
        ("response_tolerance", 0.0),
        ("response_tolerance", float("nan")),
        ("response_divergence_factor", float("inf")),
        ("response_min_denominator", -1.0),
        ("response_preconditioner_floor", 0.0),
    ],
)
def test_non_finite_and_non_positive_controls_are_refused(water, control, value):
    """`validate()` is NaN-safe, and the Python surface runs it.

    `response_max_iterations=0` is in this list deliberately: two of the
    pre-2026-09-15 open-coded blocks (`born_charges`'s dfpt branch and
    `dielectric_tensor`) assigned the cap WITHOUT validating, so a zero cap
    reached the solver.
    """
    numbers, positions = water
    with pytest.raises(ValueError, match="response solver config"):
        gxtb_native.polarizability(numbers, positions, **{control: value})


def test_the_controls_reach_the_periodic_dfpt_route(hydrogen_cell):
    """`dielectric_tensor` and `born_charges(source="dfpt")` were the two
    unvalidated open-coded sites; a zero cap used to reach their solvers."""
    numbers, positions, cell = hydrogen_cell
    with pytest.raises(ValueError, match="max_iterations must be at least 1"):
        gxtb_native.dielectric_tensor(
            numbers, positions, cell, replication=[2, 1, 1],
            response_max_iterations=0,
        )
    with pytest.raises(ValueError, match="max_iterations must be at least 1"):
        gxtb_native.born_charges(
            numbers, positions, cell, replication=[2, 1, 1], source="dfpt",
            response_max_iterations=0,
        )


def test_the_controls_reach_the_hessian_cphf(water):
    """The relaxed Hessian used to receive only two of the six.

    `(cg_max_iterations, cg_tolerance)` travelled down and `relaxed_total`
    re-defaulted the rest, so an `accept_residual` a caller had set was
    silently dropped on this route. Drive the one that is observable WITHOUT
    changing the matrix: the same capped solve is `converged = False` at the
    default acceptance and `True` above the residual it stopped at.
    """
    numbers, positions = water
    with warnings_module.catch_warnings():
        warnings_module.simplefilter("ignore")
        strict = gxtb_native.hessian_report(
            numbers, positions, response_max_iterations=1
        )
        lenient = gxtb_native.hessian_report(
            numbers, positions, response_max_iterations=1,
            response_accept_residual=1.0e3,
        )
    assert strict["converged"] is False
    assert strict["max_residual"] > 1.0e-6
    assert lenient["converged"] is True, (
        "accept_residual did not reach the Hessian's CPHF; the two-scalar "
        "plumbing is back"
    )
    np.testing.assert_array_equal(
        np.asarray(lenient["hessian"], dtype=float),
        np.asarray(strict["hessian"], dtype=float),
    )


# ---------------------------------------------------------------------------
# ASE: the controls are CONSTRUCTOR options, inherited by every response getter
# ---------------------------------------------------------------------------


def _atoms(water):
    from ase import Atoms
    from gxtb_rs.gxtb_ase import Bohr

    numbers, positions = water
    return Atoms(numbers=numbers, positions=np.asarray(positions) * Bohr)


def test_every_control_is_a_gxtb_constructor_keyword():
    pytest.importorskip("ase")
    import inspect

    from gxtb_rs.gxtb_ase import GxTB

    keywords = set(inspect.signature(GxTB.__init__).parameters)
    for name in CONTROLS:
        assert name in keywords, f"GxTB has no {name}= constructor option"


def test_a_per_call_keyword_overrides_the_constructor_value(water):
    """The getters that already took `response_max_iterations` keep it, it wins
    for that call only, and the constructor value applies otherwise.

    `test_surface_parity.test_response_solver_control_parity` is where the
    constructor value is checked BIT FOR BIT against the native keyword.
    """
    pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import GxTB

    atoms = _atoms(water)
    calc = GxTB(response_max_iterations=1)
    # Per-call 500 overrides the constructor's 1: converged, no warnings.
    calc.get_polarizability(atoms, response_max_iterations=500)
    assert calc.converged is True
    assert calc.warnings == []
    # And without the override the constructor value applies.
    with pytest.warns(UserWarning, match=r"\[cpscf\]"):
        calc.get_polarizability(atoms)
    assert calc.converged is False


def test_the_constructor_value_reaches_the_ase_hessian(water):
    """The constructor option is inherited by a getter that never had a
    per-call keyword -- which is the point of putting them on `__init__`."""
    pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import GxTB

    atoms = _atoms(water)
    calc = GxTB(response_max_iterations=1)
    with pytest.warns(UserWarning, match=r"\[cpscf\]"):
        calc.get_hessian(atoms)
    assert calc.converged is False
    clean = GxTB()
    clean.get_hessian(atoms)
    assert clean.converged is True


def test_an_invalid_constructor_combination_raises_from_the_library(water):
    pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import GxTB

    atoms = _atoms(water)
    calc = GxTB(response_tolerance=1.0e-6, response_accept_residual=1.0e-12)
    with pytest.raises(ValueError, match="must not be tighter than"):
        calc.get_polarizability(atoms)
