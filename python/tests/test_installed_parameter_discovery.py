# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Exercise installed wrapper and native-extension defaults from unrelated CWDs.

Run against an installed package with NumPy and the compiled extension. The
test does not add the source checkout to Python's import path.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import gxtb_rs
from gxtb_rs import gxtb_rs as native
from gxtb_rs._paramdir import parameter_directory


def test_installed_defaults_in_five_working_directories():
    expected = (Path(gxtb_rs.__file__).resolve().parent / "data" / "parameters")
    assert expected.is_dir(), "The installed package must contain parameter assets"
    numbers = np.array([8, 1, 1], dtype=np.int64)
    positions = np.array([[0., 0., 0.], [1.43, 0., 1.11], [-1.43, 0., 1.11]])
    original_directory = Path.cwd()
    original_environment = os.environ.pop("GXTB_PARAMS", None)
    energies = []
    try:
        temporary = tempfile.TemporaryDirectory()
        try:
            for index in range(5):
                directory = Path(temporary.name) / f"working space-{index}"
                decoy = directory / "data" / "parameters"
                decoy.mkdir(parents=True)
                (decoy / "gxtb_globals.tsv").write_text("invalid CWD-local parameters", encoding="utf-8")
                os.chdir(directory)
                assert Path(parameter_directory()) == expected
                wrapped = gxtb_rs.single_point(numbers, positions)
                direct = native.calculate(numbers, positions)
                assert np.isfinite(wrapped["energy"])
                assert wrapped["energy"] == direct["energy"]
                energies.append(direct["energy"])
                print(f"PASS installed wrapper/native defaults in working directory {index}", flush=True)
            xyz = directory / "water.xyz"
            coordinates = positions / native.BOHR_PER_ANGSTROM
            xyz.write_text("3\nwater\n" + "".join(
                f"{symbol} {row[0]:.16e} {row[1]:.16e} {row[2]:.16e}\n"
                for symbol, row in zip(["O", "H", "H"], coordinates)
            ), encoding="utf-8")
            console = subprocess.run(
                [sys.executable, "-m", "gxtb_rs._cli", "water.xyz"],
                check=True, capture_output=True, text=True,
            )
            assert "total =" in console.stdout
            print("PASS installed console defaults without --params", flush=True)
        finally:
            os.chdir(original_directory)
            temporary.cleanup()
        assert all(energy == energies[0] for energy in energies)
    finally:
        os.chdir(original_directory)
        if original_environment is not None:
            os.environ["GXTB_PARAMS"] = original_environment


if __name__ == "__main__":
    test_installed_defaults_in_five_working_directories()
