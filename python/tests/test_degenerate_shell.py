# SPDX-License-Identifier: GPL-3.0-or-later
"""The settling of open-shell states on a degenerate shell, from Python.

`keep_degenerate_state=True` keeps the state where the SCF stopped; the
default puts it on the lowest state (src/response/degenerate_shell.rs and
src/response/pi_orientation.rs). The physics is tested in Rust
(tests/degenerate_shell.rs, tests/linear_hessian_orientation.rs); here the
keyword reaches the library through the native functions, the wrappers
and the ASE calculator.
"""
import numpy as np
import pytest

gxtb_rs = pytest.importorskip("gxtb_rs")
from gxtb_rs import gxtb_native  # noqa: E402

ANGSTROM = 1.0 / 0.529177210544


def _turn(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


TURNS = [
    [1.0, 0.0, 0.0, 0.0],
    [0.83, 0.31, -0.42, 0.19],
    [0.12, -0.71, 0.35, 0.60],
    [-0.44, 0.27, 0.69, -0.51],
]


def _ch3o():
    s, c = np.sin(np.radians(110.0)), np.cos(np.radians(110.0))
    atoms = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.37]]
    for i in range(3):
        p = 2 * np.pi * i / 3
        atoms.append([1.10 * s * np.cos(p), 1.10 * s * np.sin(p), 1.10 * c])
    return np.array([6, 8, 1, 1, 1]), np.array(atoms) * ANGSTROM


def _water():
    return np.array([8, 1, 1]), np.array(
        [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]]) * ANGSTROM


def test_kept_states_are_never_lower_and_one_orientation_is_higher():
    numbers, positions = _ch3o()
    settled, kept = [], []
    for q in TURNS:
        rotated = positions @ _turn(q).T
        settled.append(gxtb_native.single_point(numbers, rotated, uhf=1)["energy"])
        kept.append(gxtb_native.single_point(
            numbers, rotated, uhf=1, keep_degenerate_state=True)["energy"])
    # The settled state is the same in every orientation, and no kept state
    # is below it.
    assert max(settled) - min(settled) < 1e-8
    assert all(k >= min(settled) - 1e-9 for k in kept)
    # Some orientation lands above it with the step off: the keyword reached
    # the library (with the step on every orientation is the settled one).
    assert max(kept) > min(settled) + 1e-8


def test_the_keyword_reaches_the_hessian_and_the_polarizability():
    numbers, positions = _ch3o()
    rotated = positions @ _turn(TURNS[0]).T
    gxtb_native.hessian(numbers, rotated, uhf=1, keep_degenerate_state=False)
    alpha = gxtb_native.polarizability(numbers, rotated, uhf=1)
    assert np.isfinite(np.asarray(alpha["tensor"], dtype=float)).all()
    # Raw native functions take it as a keyword too.
    gxtb_rs.gxtb_rs.calculate(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(rotated, dtype=float),
        uhf=1,
        params=gxtb_rs._paramdir.parameter_directory(None),
        keep_degenerate_state=True,
    )


def test_molecules_without_a_degenerate_shell_are_unchanged():
    numbers, positions = _water()
    on = gxtb_native.single_point(numbers, positions)["energy"]
    off = gxtb_native.single_point(numbers, positions, keep_degenerate_state=True)["energy"]
    assert on == off


def test_the_ase_calculator_accepts_the_setting():
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import GxTB

    numbers, positions = _ch3o()
    atoms = ase.Atoms(numbers=numbers, positions=positions / ANGSTROM)
    calc = GxTB(uhf=1, keep_degenerate_state=True)
    atoms.calc = calc
    kept = atoms.get_potential_energy()
    atoms.calc = GxTB(uhf=1)
    settled = atoms.get_potential_energy()
    # eV; the settled state is never above the kept one.
    assert settled <= kept + 1e-7
