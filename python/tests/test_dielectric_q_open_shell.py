# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Check the finite-wavevector dielectric route of a three-dimensional radical cell."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from gxtb_rs import gxtb_native
from gxtb_rs import gxtb_rs as raw

PARAMS = str(Path(__file__).resolve().parents[2] / "data" / "parameters")
NUMBERS = np.array([7, 1, 1], dtype=np.int64)
GEOMETRY = np.array([[0.0, 0.0, 0.0], [1.50, 0.05, 1.20], [-1.46, 0.10, 1.25]])
CELL = np.array([[7.5, 0.0, 0.0], [0.3, 7.6, 0.0], [-0.2, 0.25, 7.4]])
Q = [1.0 / 3.0, 0.0, 0.0]
REPLICATION = [3, 1, 1]


def _assert_physical_report(result):
    assert result["converged"] is True
    assert result["provenance"] == "Analytic"
    assert result["max_residual"] < 1e-6
    assert len(result["induced_charges"]) == 3
    assert len(result["induced_shell_charges"]) == len(
        result["induced_shell_potentials"]
    )
    assert max(abs(complex(*value)) for value in result["induced_shell_charges"]) > 1e-3
    assert result["chi"][0] < -1e-6
    assert abs(result["chi"][1]) < 1e-10
    assert any(
        "coupled cosine/sine supercell response" in s for s in result["messages"]
    )


def test_collinear_q_python_and_ase_match_pyo3():
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    pyo3 = raw.dielectric_at_q(
        NUMBERS, GEOMETRY, CELL, Q, replication=REPLICATION, uhf=1, params=PARAMS
    )
    _assert_physical_report(pyo3)
    native = gxtb_native.dielectric_at_q(
        NUMBERS, GEOMETRY, CELL, Q, replication=REPLICATION, uhf=1, params=PARAMS
    )
    assert native == pyo3
    atoms = ase.Atoms(
        numbers=NUMBERS, positions=GEOMETRY * Bohr, cell=CELL * Bohr, pbc=True
    )
    wrapped = GxTB(params=PARAMS, uhf=1).get_dielectric_at_q(
        atoms, q=Q, replication=REPLICATION
    )
    _assert_physical_report(wrapped)
    for key in (
        "q_fractional",
        "q_cartesian",
        "q_norm",
        "volume",
        "epsilon",
        "epsilon_inverse",
        "chi",
        "polarizability_total",
        "model_induced_potential",
        "kernel_head",
        "coulomb_head",
        "induced_shell_potentials",
        "induced_charges",
        "induced_shell_charges",
        "imaginary_fraction",
    ):
        # The ASE surface converts at its unit boundary (0.5.1): volumes to
        # angstrom^3, wave vectors to angstrom^-1, potentials to eV. The kernel
        # heads are reported in their native atomic units on every surface.
        from gxtb_rs import _ase_units as _au

        dimension = {
            "volume": _au._VOLUME,
            "polarizability_total": _au._VOLUME,
            "q_cartesian": _au._RECIPROCAL_LENGTH,
            "q_norm": _au._RECIPROCAL_LENGTH,
            "model_induced_potential": _au._ENERGY,
            "induced_shell_potentials": _au._ENERGY,
        }.get(key)
        scale = 1.0 if dimension is None else _au._factor(*dimension[:2])
        np.testing.assert_allclose(
            wrapped[key], np.asarray(pyo3[key]) * scale, rtol=1e-6, atol=2e-9 * scale
        )


@pytest.mark.skipif(
    not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity"
)
def test_collinear_q_cli_matches_pyo3(tmp_path):
    xyz = tmp_path / "nh2.xyz"
    lattice = " ".join(str(value) for value in CELL.ravel())
    rows = [" ".join((name, *map(str, row))) for name, row in zip("NHH", GEOMETRY)]
    xyz.write_text(
        "\n".join(["3", f'Lattice="{lattice}" pbc="T T T"', *rows]) + "\n",
        encoding="ascii",
    )
    output = subprocess.run(
        [
            os.environ["GXTB_RS_BIN"],
            str(xyz),
            "--params",
            PARAMS,
            "--bohr",
            "--multiplicity",
            "2",
            "--scf-energy-tol",
            "1e-13",
            "--scf-density-tol",
            "1e-11",
            "--scf-residual-tol",
            "1e-11",
            "--dielectric-q",
            "3",
            "1",
            "1",
            "--dielectric-q-point",
            f"{Q[0]},0,0",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert (
        "collinear open-shell reference, coupled cosine/sine supercell response"
        in output
    )
    expected = raw.dielectric_at_q(
        NUMBERS,
        GEOMETRY,
        CELL,
        Q,
        replication=REPLICATION,
        uhf=1,
        params=PARAMS,
        scf_energy_tol=1e-13,
        scf_density_tol=1e-11,
        scf_residual_tol=1e-11,
    )
    epsilon = re.search(r"eps_L\(q\)\s*=\s*([\-+0-9.e]+)\s+([\-+0-9.e]+) i", output)
    assert epsilon is not None
    np.testing.assert_allclose(
        tuple(map(float, epsilon.groups())), expected["epsilon"], rtol=2e-6, atol=2e-9
    )
    computed = re.findall(r"atom [0-2]: ([\-+0-9.e]+) ([\-+0-9.e]+) i", output)
    assert len(computed) == len(expected["induced_charges"])
    for row, reference in zip(computed, expected["induced_charges"], strict=True):
        for word, value in zip(row, reference, strict=True):
            mantissa, exponent = word.split("e")
            printed_quantum = 10.0 ** (int(exponent) - len(mantissa.split(".")[1]))
            # The CLI prints fewer digits for the imaginary component.
            assert abs(float(word) - value) <= 0.5 * printed_quantum + 1e-9


def test_collinear_q_requires_a_commensurate_wave():
    with pytest.raises((ValueError, NotImplementedError), match=r"commensurate|k\+q"):
        gxtb_native.dielectric_at_q(
            NUMBERS,
            GEOMETRY,
            CELL,
            [0.4, 0.0, 0.0],
            replication=REPLICATION,
            uhf=1,
            params=PARAMS,
        )
