# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.

"""The hyperfine operator uses the same q-vSZP contraction as the orbitals."""

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_RUN_SURFACES = """
import json
import sys

from ase import Atoms

import gxtb_rs
from gxtb_rs import gxtb_native
from gxtb_rs.gxtb_ase import GxTB

native = gxtb_native.hyperfine([1], [[0., 0., 0.]], uhf=1)
ase = GxTB(uhf=1).get_hyperfine(Atoms("H", positions=[[0., 0., 0.]]))
status = gxtb_rs.cli_main([
    sys.argv[1], "--uhf", "1", "--hyperfine", "--molden", sys.argv[2],
])
assert status == 0
print("HYPERFINE " + json.dumps([native["atoms"][0], ase["atoms"][0]]), flush=True)
"""


def test_hyperfine_follows_the_contracted_hydrogen_orbital(tmp_path: Path) -> None:
    pytest.importorskip("ase")
    geometry = tmp_path / "h.xyz"
    molden = tmp_path / "h.molden"
    geometry.write_text("1\nhydrogen atom\nH 0 0 0\n", encoding="utf-8")

    def calculate(basis_charge: str) -> tuple[float, float]:
        # The engine captures diagnostic environment at the first call.
        result = subprocess.run(
            [sys.executable, "-c", _RUN_SURFACES, str(geometry), str(molden)],
            env={**os.environ, "DIAG_FORCE_BASIS_CHARGES": basis_charge},
            text=True,
            capture_output=True,
            check=True,
        )
        marker = next(
            line[10:]
            for line in result.stdout.splitlines()
            if line.startswith("HYPERFINE ")
        )
        native, ase = json.loads(marker)
        np.testing.assert_equal(native["spin_density"], ase["spin_density"])
        np.testing.assert_equal(native["a_iso_mhz"], ase["a_iso_mhz"])
        text = molden.read_text(encoding="utf-8")
        gto = text.split("[GTO]\n")[1].split("[5D]")[0].splitlines()
        shell_label, count, _ = gto[1].split()
        assert shell_label == "s"
        primitives = [
            tuple(map(float, line.split())) for line in gto[2 : 2 + int(count)]
        ]
        # Independently evaluate the normalized primitive s Gaussians at
        # their common center, then square the single occupied alpha MO.
        ao_value = sum(
            coefficient * (2 * exponent / math.pi) ** 0.75
            for exponent, coefficient in primitives
        )
        _, occupied = text.split("Occup= 1.00000000\n", 1)
        orbital = float(occupied.splitlines()[0].split()[1])
        reference = (ao_value * orbital) ** 2
        assert native["spin_density"] == pytest.approx(reference, abs=3e-14)
        cli = re.search(r"rho_spin\(R_N\) = ([+-][\d.eE+-]+) a.u.", result.stdout)
        assert cli is not None
        assert float(cli[1]) == pytest.approx(reference, abs=5.01e-8)
        return (native["spin_density"], native["a_iso_mhz"])

    normal, normal_mhz = calculate("0.0")
    forced, forced_mhz = calculate("0.8")
    assert abs(forced - normal) > 0.3
    assert forced_mhz / normal_mhz == pytest.approx(forced / normal, abs=3e-14)
