# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Strain derivatives of an open-shell cell, by value.

The reference values are `tests/fixtures/open_shell_strain_values.tsv`: the
NH2 radical of `tests/open_shell_strain_orders.rs`, written by that file's
test `the_stored_open_shell_values_are_the_computed_ones`, which also checks
them on every run. The same tensors are compared with stress differences there,
so a value that agrees here is the compared one. Each entry is checked against
the largest entry of its own block (normal, mixed, shear), because the shear
entries are smaller than the normal ones.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gxtb_rs import gxtb_native

FIXTURE = Path(__file__).resolve().parents[2] / "tests/fixtures/open_shell_strain_values.tsv"
NUMBERS = np.array([7, 1, 1], dtype=np.int64)
CELL = np.array([[7.5, 0.0, 0.0], [0.3, 7.6, 0.0], [-0.2, 0.25, 7.4]])
SCF = {"scf_energy_tol": 1e-12, "scf_density_tol": 1e-10, "scf_residual_tol": 1e-10}


def _stored(kind: str) -> dict[tuple[str, ...], float]:
    rows = [line.split("\t") for line in FIXTURE.read_text().splitlines()]
    return {tuple(row[1:-1]): float(row[-1]) for row in rows if row[0] == kind}


def _positions(kind: str) -> np.ndarray:
    stored = _stored(kind)
    return np.array([[stored[str(a), str(x)] for x in range(3)] for a in range(3)])


def _assert_blocks(computed: np.ndarray, stored: np.ndarray, tolerance: float, rows_are_voigt=True):
    """`computed == stored` with the scale of each (normal/shear) block."""
    halves = (slice(0, 3), slice(3, 6))
    for rows in halves if rows_are_voigt else (slice(None),):
        for columns in halves:
            scale = np.abs(stored[rows, columns]).max()
            assert scale > 1e-7
            assert np.abs(computed[rows, columns] - stored[rows, columns]).max() <= tolerance * scale


def _tensor(kind: str, rows: int) -> np.ndarray:
    stored = _stored(kind)
    assert len(stored) == 6 * rows
    return np.array([[stored[str(i), str(j)] for j in range(6)] for i in range(rows)])


def test_the_clamped_ion_tensor_is_the_rust_one():
    result = gxtb_native.elastic_constants(NUMBERS, _positions("start"), CELL, uhf=1, **SCF)
    assert result["route"] == "analytic-2n+1"
    assert result["route_reason"] is None
    assert result["provenance"] == "Analytic"
    assert result["converged"] is True
    _assert_blocks(np.asarray(result["voigt"]), _tensor("clamped", 6), 1e-8)


def test_the_relaxed_ion_tensor_and_its_internal_strain_are_the_rust_ones():
    result = gxtb_native.elastic_constants(
        NUMBERS, _positions("relaxed-positions"), CELL, uhf=1, relax_ions=True, **SCF
    )
    assert result["route"] == "analytic-2n+1"
    assert result["route_reason"] is None
    assert result["provenance"] == "Analytic"
    assert result["relaxed_ions"] is True
    assert result["modes_kept"] == 6
    # The stored geometry is at its minimum, so nothing moves before the
    # tensor and the values compare like the clamped ones.
    _assert_blocks(np.asarray(result["voigt"]), _tensor("relaxed", 6), 1e-7)
    _assert_blocks(np.asarray(result["internal_strain"]), _tensor("lambda", 9), 1e-7, False)
    clamped, correction = np.asarray(result["clamped"]), np.asarray(result["internal_strain_correction"])
    assert np.abs(clamped - correction - result["voigt"]).max() <= 1e-15
    assert np.abs(correction).max() > 1e-4


def test_mixed_third_derivatives_with_a_strain_slot_are_the_rust_ones():
    stored = _stored("third")
    tuples = list(stored)
    assert {slots[2] for slots in tuples} == {f"e{v}" for v in range(6)}
    result = gxtb_native.analytic_mixed_derivatives(
        NUMBERS,
        _positions("start"),
        ";".join(",".join(slots) for slots in tuples),
        cell=CELL,
        uhf=1,
        **SCF,
    )
    assert [tuple(slots) for slots in result["tuples"]] == tuples
    assert result["provenance"] == "Analytic"
    for value, slots in zip(result["values"], tuples):
        assert abs(stored[slots]) > 1e-4, slots
        assert value == pytest.approx(stored[slots], rel=1e-7), slots


def test_a_finite_temperature_names_its_reason_and_takes_the_other_route():
    """The configuration clauses hold on an open shell as on a closed one."""
    result = gxtb_native.elastic_constants(
        np.array([1], dtype=np.int64),
        np.array([[0.2, 0.1, 0.0]]),
        np.array([[6.4, 0.2, 0.0], [0.0, 6.6, 0.2], [0.2, 0.0, 6.8]]),
        uhf=1,
        etemp=300.0,
    )
    assert result["route"] == "finite-difference"
    assert "finite electronic temperature" in result["route_reason"]
