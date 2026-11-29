# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Chiral London ECD through the compiled Python extension, ASE and CLI."""

import os
import subprocess
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
from gxtb_rs import gxtb_native
from gxtb_rs import gxtb_rs as raw

PARAMS = str(Path(__file__).resolve().parents[2] / "data" / "parameters")
NUMBERS = np.array([8, 8, 1, 1], dtype=np.int64)
GEOMETRY = np.array(
    [
        [0.0, 0.0, 1.393673],
        [0.0, 0.0, -1.393673],
        [1.767968, 0.0, 1.705407],
        [0.0, 1.767968, -1.705407],
    ]
)
CATION_GEOMETRY = GEOMETRY.copy()
CATION_GEOMETRY[3] += [0.32, 0.16, 0.08]
# CDIIS converges the distorted radical to the same state as GDM and SOSCF.
CATION_MIXER = "cdiis"
KEYS = (
    "omega",
    "omega_ev",
    "oscillator_strength",
    "rotatory_length_giao",
    "rotatory_length_giao_cgs",
)


class _ScfSettings(TypedDict):
    scf_energy_tol: float
    scf_density_tol: float
    scf_residual_tol: float


SCF: _ScfSettings = {
    "scf_energy_tol": 1e-13,
    "scf_density_tol": 1e-11,
    "scf_residual_tol": 1e-11,
}


def _lines(spectrum, reference, space_dim, phase_model):
    assert spectrum["converged"] is True
    assert spectrum["max_residual"] < 1e-10
    assert spectrum["reference"] == reference
    assert spectrum["phase_model"] == phase_model
    assert spectrum["excitation_space_dim"] == space_dim
    assert len(spectrum["states"]) == 4
    return np.array(
        [
            [
                *(line[key] for key in KEYS),
                *line["electric_dipole"],
                *line["magnetic_vertex"],
            ]
            for line in spectrum["states"]
        ]
    )


def _check_handedness(lines, ground_charge, phase_model):
    if ground_charge == 0 and phase_model == "pair-midpoint":
        assert lines[0, 3] > 1e-4
        assert lines[1, 3] < -1e-4
    else:
        assert np.max(np.abs(lines[:, 3])) > 1e-6
    np.testing.assert_allclose(
        np.einsum("ni,ni->n", lines[:, 5:8], lines[:, 8:11]), lines[:, 3], atol=1e-15
    )


def _assert_equivalent_lines(actual, expected):
    # A different eigenvector phase flips both transition moments.
    phase = np.sign(np.einsum("ni,ni->n", actual[:, 5:8], expected[:, 5:8]))
    actual[:, 5:] *= phase[:, None]
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=1e-10)


@pytest.mark.parametrize(
    ("charge", "reference", "space_dim"),
    [(0, "singlet", 21), (1, "collinear spin-conserving", 45)],
)
@pytest.mark.parametrize("phase_model", ["pair-midpoint", "full-operator"])
def test_chiral_giao_native_and_ase_match_pyo3(
    charge, reference, space_dim, phase_model
):
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB, Hartree

    geometry = CATION_GEOMETRY if charge else GEOMETRY
    mixer = CATION_MIXER if charge else None
    pyo3 = _lines(
        raw.td_ecd_giao(
            NUMBERS,
            geometry,
            charge=charge,
            uhf=charge,
            n_states=4,
            params=PARAMS,
            phase_model=phase_model,
            mixer=mixer,
            **SCF,
        ),
        reference,
        space_dim,
        phase_model,
    )
    _check_handedness(pyo3, charge, phase_model)
    native = _lines(
        gxtb_native.td_ecd_giao(
            NUMBERS,
            geometry,
            charge=charge,
            uhf=charge,
            n_states=4,
            params=PARAMS,
            phase_model=phase_model,
            **SCF,
        ),
        reference,
        space_dim,
        phase_model,
    )
    atoms = ase.Atoms(numbers=NUMBERS, positions=geometry * Bohr)
    wrapped = _lines(
        GxTB(params=PARAMS, charge=charge, uhf=charge, **SCF).get_td_ecd_giao(
            atoms, n_states=4, phase_model=phase_model
        ),
        reference,
        space_dim,
        phase_model,
    )
    np.testing.assert_equal(native, pyo3)
    expected = pyo3.copy()
    expected[:, 0] *= Hartree
    expected[:, 5:8] *= Bohr
    _assert_equivalent_lines(wrapped, expected)


@pytest.mark.skipif(
    not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity"
)
@pytest.mark.parametrize(
    ("charge", "reference", "space_dim"),
    [(0, "singlet", 21), (1, "collinear spin-conserving", 45)],
)
@pytest.mark.parametrize("phase_model", ["pair-midpoint", "full-operator"])
def test_chiral_giao_cli_matches_pyo3(
    tmp_path, charge, reference, space_dim, phase_model
):
    xyz = tmp_path / "peroxide.xyz"
    geometry = CATION_GEOMETRY if charge else GEOMETRY
    atoms = [
        " ".join((element, *map(str, coords)))
        for element, coords in zip("OOHH", geometry)
    ]
    xyz.write_text("\n".join(["4", "H2O2 in bohr", *atoms]) + "\n", encoding="ascii")
    output = subprocess.run(
        [
            os.environ["GXTB_RS_BIN"],
            str(xyz),
            "--params",
            PARAMS,
            "--bohr",
            "--charge",
            str(charge),
            "--uhf",
            str(charge),
            "--td",
            "4",
            "--td-ecd-giao"
            if phase_model == "pair-midpoint"
            else "--td-ecd-giao-full-phase",
            "--scf-energy-tol",
            "1e-13",
            "--scf-density-tol",
            "1e-11",
            "--scf-residual-tol",
            "1e-11",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    start = next(
        i for i, line in enumerate(output) if line.startswith("London length-gauge ECD")
    )
    assert f"{phase_model} {reference} RPA" in output[start]
    assert output[start + 1].startswith("# converged true max_residual ")
    assert output[start + 1].endswith(f"space_dim {space_dim}")
    computed = np.array(
        [line.split() for line in output[start + 3 : start + 7]], dtype=float
    )
    expected = _lines(
        raw.td_ecd_giao(
            NUMBERS,
            geometry,
            charge=charge,
            uhf=charge,
            n_states=4,
            params=PARAMS,
            phase_model=phase_model,
            mixer=CATION_MIXER if charge else None,
            **SCF,
        ),
        reference,
        space_dim,
        phase_model,
    )
    _check_handedness(computed, charge, phase_model)
    _assert_equivalent_lines(computed, expected)


@pytest.mark.parametrize(
    "conditions",
    [
        {"method": "tda"},
        {"efield": [0.01, 0.0, 0.0]},
        {"etemp": 300.0},
    ],
)
def test_giao_rejects_states_outside_the_response_model(conditions):
    with pytest.raises(NotImplementedError, match="London-orbital ECD"):
        gxtb_native.td_ecd_giao(NUMBERS, GEOMETRY, params=PARAMS, **conditions)


def test_giao_reports_the_c2_peroxide_cation_rpa_instability():
    with pytest.raises(ValueError, match="RPA instability: smallest omega"):
        gxtb_native.td_ecd_giao(
            NUMBERS, GEOMETRY, charge=1, uhf=1, params=PARAMS, **SCF
        )


def test_giao_validates_the_selected_london_phase():
    with pytest.raises(ValueError, match="phase_model must be"):
        gxtb_native.td_ecd_giao(
            NUMBERS, GEOMETRY, params=PARAMS, phase_model="unrecognized"
        )


@pytest.mark.skipif(
    not os.environ.get("GXTB_RS_BIN"), reason="set GXTB_RS_BIN for CLI parity"
)
@pytest.mark.parametrize("charge", [0, 1])
def test_full_london_field_energy_does_not_require_nuclear_gradient(tmp_path, charge):
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB, Hartree

    geometry = CATION_GEOMETRY if charge else GEOMETRY
    field = [0.3, -0.2, 0.5]
    expected = raw.magnetic_field(
        NUMBERS,
        geometry,
        field,
        full_phase=True,
        charge=charge,
        uhf=charge,
        params=PARAMS,
    )
    assert expected["converged"]
    assert expected["hermiticity_defect"] < 1e-12
    assert abs(expected["magnetic"]) > 1e-7
    native = gxtb_native.magnetic_field(
        NUMBERS,
        geometry,
        field,
        full_phase=True,
        charge=charge,
        uhf=charge,
        params=PARAMS,
    )
    atoms = ase.Atoms(numbers=NUMBERS, positions=geometry * Bohr)
    wrapped = GxTB(params=PARAMS, charge=charge, uhf=charge).get_magnetic_field_state(
        field, atoms=atoms, full_phase=True
    )
    np.testing.assert_allclose(native["total"], expected["total"], rtol=0, atol=2e-12)
    np.testing.assert_allclose(wrapped["total"], expected["total"] * Hartree, rtol=0, atol=1e-10)

    xyz = tmp_path / "peroxide.xyz"
    atoms_xyz = [
        " ".join((element, *map(str, coords)))
        for element, coords in zip("OOHH", geometry)
    ]
    xyz.write_text(
        "\n".join(["4", "H2O2 framework in bohr", *atoms_xyz]) + "\n", encoding="ascii"
    )
    args = [
        os.environ["GXTB_RS_BIN"],
        str(xyz),
        "--bohr",
        "--params",
        PARAMS,
        "--charge",
        str(charge),
        "--uhf",
        str(charge),
        "--bfield",
        ",".join(map(str, field)),
        "--bfield-full-phase",
    ]
    cli = subprocess.run(args, check=True, capture_output=True, text=True).stdout
    line = next(
        line for line in cli.splitlines() if line.strip().startswith("E(B) total:")
    )
    np.testing.assert_allclose(
        float(line.split()[-2]), expected["total"], rtol=0, atol=2e-12
    )
    assert "Cartesian gradient" not in cli
    unsupported = subprocess.run(
        [*args, "--hessian"], check=False, capture_output=True, text=True
    )
    assert unsupported.returncode != 0
    assert "--hessian with the operator-valued London phase" in unsupported.stderr
