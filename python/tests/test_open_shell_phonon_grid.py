# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Reconstruct the complex BvK phonon matrix on each public surface."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from gxtb_rs import gxtb_native
from gxtb_rs import gxtb_rs as raw

PARAMS = str(Path(__file__).resolve().parents[2] / "data" / "parameters")
NUMBERS = np.array([1, 1, 1], dtype=np.int64)
GEOMETRY = np.array([[0.0, 0.0, 0.0], [1.6, 0.17, 0.32], [0.31, 2.14, -0.26]])
CELL = np.array([[7.2, 0.0, 0.0], [0.52, 22.9, 0.0], [-0.36, 0.81, 24.9]])
SUPERCELL = [3, 1, 1]


def _matrix(frequencies, vector_components):
    cache = np.asarray(vector_components)
    vectors = cache[..., 0] + 1.0j * cache[..., 1]
    np.testing.assert_allclose(vectors @ vectors.conj().T, np.eye(9), atol=3e-9)
    signed_lambda = frequencies * np.abs(frequencies) / (5140.4871**2)
    return np.einsum("mi,m,mj->ij", vectors, signed_lambda, vectors.conj())


@pytest.mark.parametrize("temperature", [0.0, 11000.0], ids=["integer", "thermal"])
def test_open_shell_q_phonon_grid_is_the_same_complex_matrix_on_all_surfaces(
    tmp_path: Path, temperature: float
) -> None:
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    pyo3 = raw.phonons(
        NUMBERS, GEOMETRY, CELL, replication=SUPERCELL, uhf=1, params=PARAMS, etemp=temperature
    )
    native = gxtb_native.phonons(
        NUMBERS, GEOMETRY, CELL, replication=SUPERCELL, uhf=1, params=PARAMS, etemp=temperature
    )
    atoms = ase.Atoms(
        numbers=NUMBERS, positions=GEOMETRY * Bohr, cell=CELL * Bohr, pbc=True
    )
    wrapped = GxTB(params=PARAMS, uhf=1, etemp=temperature).get_phonons(atoms, replication=SUPERCELL)
    q = np.asarray(pyo3["q_points"])
    np.testing.assert_allclose(q, [[0.0, 0, 0], [1.0 / 3.0, 0, 0], [2.0 / 3.0, 0, 0]])

    def grid_matrix(report, row):
        assert report["converged"]
        frequency = np.asarray(report["frequencies_cm"])[row]
        return _matrix(frequency, report["eigenvectors"][row])

    expected = grid_matrix(pyo3, 1)
    assert np.max(np.abs(expected.imag)) > 1e-6
    np.testing.assert_allclose(expected, expected.conj().T, atol=1e-12)
    np.testing.assert_allclose(grid_matrix(pyo3, 2), expected.conj(), atol=1e-9)
    np.testing.assert_allclose(grid_matrix(native, 1), expected, atol=1e-12)
    np.testing.assert_allclose(grid_matrix(wrapped, 1), expected, atol=1e-9)
    if (binary := os.environ.get("GXTB_RS_BIN")) is not None:
        xyz = tmp_path / "h3.xyz"
        lattice = " ".join(map(str, CELL.ravel()))
        positions = ["H " + " ".join(map(str, row)) for row in GEOMETRY]
        xyz.write_text(
            "\n".join(["3", f'Lattice="{lattice}" pbc="T T T"', *positions]) + "\n",
            encoding="ascii",
        )
        vectors = tmp_path / "vectors.tsv"
        frequencies = tmp_path / "frequencies.tsv"
        subprocess.run(
            [
                binary,
                str(xyz),
                "--bohr",
                "--params",
                PARAMS,
                "--uhf",
                "1",
                "--etemp",
                str(temperature),
                "--phonons",
                "3",
                "1",
                "1",
                "--phonons-save",
                str(frequencies),
                "--phonons-vectors-save",
                str(vectors),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        records = np.loadtxt(vectors)
        records = records[np.isclose(records[:, 0], 1.0 / 3.0)]
        assert records.shape == (27, 12)
        components = records[:, 6:].reshape(9, 9, 2)
        cli = _matrix(np.loadtxt(frequencies)[1, 3:], components)
        np.testing.assert_allclose(cli, expected, atol=1e-8)
        print(
            f"Temperature {temperature:g} K: max imaginary {np.abs(expected.imag).max():.9e}, "
            f"CLI difference {np.abs(cli - expected).max():.9e} Eh/(bohr^2 amu)"
        )
