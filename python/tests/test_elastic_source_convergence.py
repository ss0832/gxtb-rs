# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Convergence of the elastic source tensor across CLI, Python and ASE."""

import os
import subprocess
import warnings as python_warnings

import numpy as np
import pytest
from _ase_native import assert_reports_agree, in_atomic_units
from ase import Atoms
from gxtb_rs import gxtb_native
from gxtb_rs.gxtb_ase import Bohr, GxTB


@pytest.mark.parametrize("iterations, converged", [(1, False), (500, True)])
def test_strain_source_status_on_the_public_surfaces(tmp_path, iterations, converged):
    binary = os.environ.get("GXTB_RS_BIN")
    if not binary:
        pytest.skip("set GXTB_RS_BIN to the CLI from the extension build")
    positions = np.array([[0, 0, 0], [1.43, 0, 1.11], [-1.43, 0.25, 1.11]])
    cell = np.array([[7, 0, 0], [0.3, 7.1, 0], [-0.2, 0.25, 6.9]])
    atoms = Atoms("OH2", positions=positions * Bohr, cell=cell * Bohr, pbc=True)
    moduli_calculator = GxTB()
    acoustic_calculator = GxTB()
    args = atoms.numbers, atoms.positions / Bohr, atoms.cell[:] / Bohr
    controls = {"response_max_iterations": iterations}
    comparisons = [
        (gxtb_native.elastic_moduli, moduli_calculator.get_elastic_moduli, {}),
        (
            gxtb_native.christoffel_velocities,
            acoustic_calculator.get_christoffel_velocities,
            {"polar_samples": 4},
        ),
    ]
    warnings = []
    for native_call, ase_call, options in comparisons:
        native = native_call(*args, **controls, **options)
        with python_warnings.catch_warnings(record=True) as emitted:
            python_warnings.simplefilter("always", UserWarning)
            report = ase_call(atoms, **controls, **options)
        assert {str(item.message) for item in emitted} == set(report["warnings"])
        assert native["converged"] is report["converged"] is converged
        assert ase_call.__self__.converged is converged
        assert native["provenance"] == report["provenance"]
        assert ("Unconverged" in native["provenance"]) is (not converged)
        assert native["warnings"] == report["warnings"]
        causal = [line for line in report["warnings"] if "cpscf" in line.lower()]
        assert len(causal) == (0 if converged else 6)
        assert all(line in native["messages"] for line in causal)
        assert any("provisional" in line for line in native["warnings"]) is (
            not converged
        )
        warnings.extend(causal)
        if "voigt" in native:
            np.testing.assert_allclose(
                native["voigt"],
                in_atomic_units(report, native)["voigt"],
                rtol=1e-9, atol=1e-12
            )
        else:
            assert_reports_agree(
                in_atomic_units(report, native)["directions"], native["directions"]
            )

    lattice = " ".join(f"{v:.17g}" for v in atoms.cell[:].flat)
    xyz = tmp_path / "water.xyz"
    rows = [
        f"{atom.symbol} " + " ".join(f"{v:.17g}" for v in atom.position)
        for atom in atoms
    ]
    xyz.write_text(
        "\n".join(["3", f'Lattice="{lattice}" pbc="T T T"', *rows]) + "\n",
        encoding="utf-8",
    )
    cmd = [
        binary,
        "--elastic-moduli",
        "--christoffel",
        "--elastic-response-iterations",
        str(iterations),
        str(xyz),
    ]
    if os.environ.get("GXTB_PARAMS"):
        cmd[1:1] = ["--params", os.environ["GXTB_PARAMS"]]
    cli = subprocess.run(cmd, text=True, capture_output=True, check=True).stdout
    verdict = "true" if converged else "false"
    assert cli.count(f"elastic tensor convergence: {verdict}; provenance: ") == 2
    # Text from each of the six independent response legs reaches both reports.
    assert cli.count("WARNING [cpscf]") == len(warnings)
