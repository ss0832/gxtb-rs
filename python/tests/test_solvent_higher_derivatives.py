# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Third and fourth nuclear derivatives in ALPB or CPCM-X warn that the
cavity is not smooth that far; the Hessian and the gas phase do not.

The values are not changed (the Rust tests check that); here the warning has
to reach a Python caller as a ``UserWarning`` from the native functions and
from the ASE calculator.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from gxtb_rs import gxtb_native

NUMBERS = np.array([8, 1, 1], dtype=np.int64)
POSITIONS = np.array(
    [[0.0, 0.0, -0.143225], [0.0, 1.489554, 1.136548], [0.0, -1.489554, 1.136548]]
)
SOLVENTS = [("ALPB", {"solvent": "water"}), ("CPCM-X", {"cpcmx": "water"})]


def _unit_patterns():
    patterns = []
    for dof in range(9):
        pattern = np.zeros((3, 3))
        pattern[dof // 3, dof % 3] = 1.0
        patterns.append(pattern.tolist())
    return patterns


def _solvation_lines(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught if "WARNING [solvation]" in str(w.message)]


def _count(lines, needle):
    return sum(needle in line for line in lines)


@pytest.mark.parametrize("model, solvent", SOLVENTS)
def test_native_cubic_and_quartic_warn_once_and_name_the_model(model, solvent):
    lines = _solvation_lines(
        lambda: gxtb_native.analytic_cubic_force_constants_along(
            NUMBERS, POSITIONS, _unit_patterns(), [[2, 2, 2]], **solvent
        )
    )
    assert _count(lines, "third nuclear") == 1, lines
    assert _count(lines, "fourth nuclear") == 0, lines
    assert all(f"with {model}:" in line for line in lines), lines
    lines = _solvation_lines(
        lambda: gxtb_native.analytic_quartic_force_constants(
            NUMBERS, POSITIONS, [[2, 2, 2, 2]], **solvent
        )
    )
    assert _count(lines, "fourth nuclear") == 1, lines
    assert all(f"with {model}:" in line for line in lines), lines


@pytest.mark.parametrize("model, solvent", SOLVENTS)
@pytest.mark.parametrize("route", ["analytic", "mode-differenced"])
def test_native_vpt2_warns_for_both_orders(model, solvent, route):
    lines = _solvation_lines(
        lambda: gxtb_native.anharmonic(NUMBERS, POSITIONS, route=route, **solvent)
    )
    assert _count(lines, "third nuclear") == 1, lines
    assert _count(lines, "fourth nuclear") == 1, lines
    assert all(f"with {model}:" in line for line in lines), lines


@pytest.mark.parametrize("model, solvent", SOLVENTS)
def test_native_hessian_in_a_solvent_does_not_warn(model, solvent):
    assert _solvation_lines(
        lambda: gxtb_native.hessian(NUMBERS, POSITIONS, **solvent)
    ) == []


def test_native_gas_phase_does_not_warn():
    def run():
        gxtb_native.analytic_cubic_force_constants_along(
            NUMBERS, POSITIONS, _unit_patterns(), [[2, 2, 2]]
        )
        gxtb_native.analytic_quartic_force_constants(NUMBERS, POSITIONS, [[2, 2, 2, 2]])
        for route in ["analytic", "mode-differenced"]:
            gxtb_native.anharmonic(NUMBERS, POSITIONS, route=route)

    assert _solvation_lines(run) == []


ase = pytest.importorskip("ase")

from ase import Atoms  # noqa: E402

from gxtb_rs.gxtb_ase import Bohr, GxTB  # noqa: E402


def _atoms():
    return Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr)


def _ase_lines(calc, call):
    """The ``[solvation]`` lines a ``get_*`` method left on ``calc.warnings``,
    after checking that they also reached the caller as ``UserWarning``s.

    The calculator re-emits every native warning on purpose (``_record``), so
    a line is warned twice; the record on ``calc.warnings`` holds it once.
    """
    before = len(calc.warnings)
    warned = _solvation_lines(call)
    recorded = [line for line in calc.warnings[before:] if "WARNING [solvation]" in line]
    assert set(recorded) <= set(warned), (recorded, warned)
    return recorded


@pytest.mark.parametrize("model, solvent", SOLVENTS)
def test_ase_cubic_and_vpt2_warn_and_the_hessian_does_not(model, solvent):
    calc = GxTB(**solvent)
    lines = _ase_lines(
        calc,
        lambda: calc.get_analytic_cubic_force_constants_along(
            _unit_patterns(), [[2, 2, 2]], _atoms()
        ),
    )
    assert _count(lines, "third nuclear") == 1, lines
    calc = GxTB(**solvent)
    lines = _ase_lines(calc, lambda: calc.get_anharmonic(_atoms()))
    assert _count(lines, "third nuclear") == 1, lines
    assert _count(lines, "fourth nuclear") == 1, lines
    assert all(f"with {model}:" in line for line in lines), lines
    calc = GxTB(**solvent)
    assert _solvation_lines(lambda: calc.get_hessian(_atoms())) == []


def test_ase_gas_phase_does_not_warn():
    calc = GxTB()
    assert _solvation_lines(lambda: calc.get_anharmonic(_atoms())) == []
