# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.

"""Directional limits of a polar phonon path on the public surfaces."""

from io import StringIO
from pathlib import Path

import gxtb_rs
import numpy as np
import pytest
from gxtb_rs import gxtb_native

BORN_FILE = Path(__file__).resolve().parents[2] / "tests/fixtures/anisotropic-born.dat"


def test_turning_gamma_separates_both_directional_lo_to_limits(
    tmp_path: Path, capfd
) -> None:
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    cell = np.diag([6.0, 7.0, 8.0])
    positions = np.array([[0.26, 0.21, 0.14], [0.36, 0.34, 0.86]])
    atoms = ase.Atoms("H2", positions=positions, cell=cell, pbc=True)
    path = "0.25,0,0:0,0,0:0,0.25,0"
    nac = f"replace:{BORN_FILE}"

    zero_norm = "off-site dipole model has zero norm"
    with pytest.warns(UserWarning, match=zero_norm):
        native = gxtb_native.phonon_band(
            atoms.numbers,
            positions / Bohr,
            cell / Bohr,
            path,
            points_per_segment=2,
            nac=nac,
        )
    with pytest.warns(UserWarning, match=zero_norm):
        ase_report = GxTB().get_phonon_band(path, atoms, points_per_segment=2, nac=nac)
    for report in (native, ase_report):
        assert report["converged"]
        assert report["nonanalytic_added"]
        assert list(report["path_breaks"]) == [3]
        np.testing.assert_array_equal(np.flatnonzero(report["gamma_points"]), [2, 3])
        np.testing.assert_array_equal(report["q_points"][2:4], np.zeros((2, 3)))
        assert report["distances"][2] == report["distances"][3]
        assert report["table"].count("\n\n") == 1

    frequencies = np.asarray(native["frequencies_cm"])
    np.testing.assert_array_equal(ase_report["frequencies_cm"], frequencies)
    assert frequencies[2, 4] - frequencies[3, 4] > 100.0

    # The independent trace of the rank-one correction is
    # (4*pi/V) sum_k |Z_k^T qhat|^2 / (M_k qhat^T eps qhat).
    # The fixture supplies diag(2,1,1) and its negative, with eps = I.
    def frequency_trace(values):
        values = np.asarray(values)
        return np.sum(values * np.abs(values), axis=-1)

    transverse = frequency_trace(native["grid"]["frequencies_cm"][0])
    observed = frequency_trace(frequencies[2:4]) - transverse
    factor = 4 * np.pi * 5140.4871**2 / (np.linalg.det(cell / Bohr) * 1.008)
    expected = factor * np.array([8.0, 2.0])
    np.testing.assert_allclose(observed, expected, rtol=2e-10, atol=0)

    geometry = tmp_path / "h2.xyz"
    geometry.write_text(
        '2\nLattice="6 0 0 0 7 0 0 0 8" pbc="T T T"\n'
        "H 0.26 0.21 0.14\nH 0.36 0.34 0.86\n",
        encoding="utf-8",
    )
    saved = tmp_path / "band.dat"
    status = gxtb_rs.cli_main(
        [
            str(geometry),
            "--phonons",
            "1",
            "1",
            "1",
            "--phonons-band",
            path,
            "--phonons-band-points",
            "2",
            "--nac",
            nac,
            "--phonons-band-save",
            str(saved),
        ]
    )
    stdout, stderr = capfd.readouterr()
    assert status == 0, stdout + stderr
    print(
        "H2 directional trace shifts (cm^-2): "
        f"{observed[0]:.9f}, {observed[1]:.9f}; "
        f"independent rank-one traces: {expected[0]:.9f}, {expected[1]:.9f}"
    )
    cli_table = saved.read_text(encoding="utf-8")
    native_table = native["table"]
    assert cli_table.splitlines()[0] == native_table.splitlines()[0]
    assert [i for i, row in enumerate(cli_table.splitlines()) if not row] == [
        i for i, row in enumerate(native_table.splitlines()) if not row
    ]

    numeric_table = np.loadtxt(StringIO(native_table))
    cli_numeric_table = np.loadtxt(StringIO(cli_table))
    np.testing.assert_allclose(numeric_table[:, 4:], frequencies, rtol=0, atol=5.01e-7)
    np.testing.assert_array_equal(cli_numeric_table[:, :4], numeric_table[:, :4])
    # Squaring tiny signed frequencies near the translational zero modes
    # gives the eigenvalues minimized by the acoustic sum rule.
    gamma = np.asarray(native["gamma_points"])
    assert np.max(np.abs(numeric_table[gamma, 4:7])) < 1e-4
    assert np.max(np.abs(cli_numeric_table[gamma, 4:7])) < 1e-4
    np.testing.assert_allclose(
        cli_numeric_table[gamma, 7:], frequencies[gamma, 3:], rtol=0, atol=5.01e-7
    )
    np.testing.assert_allclose(
        cli_numeric_table[~gamma, 4:], frequencies[~gamma], rtol=0, atol=5.01e-7
    )
