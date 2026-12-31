# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Calculations in the processes that ``multiprocessing`` makes."""

import multiprocessing
import subprocess
import sys

import pytest

SCRIPT = """
import multiprocessing
import sys
import numpy as np
import gxtb_rs

NUMBERS = np.array([8, 1, 1])
SHAPES = [
    np.array([[0.0, 0.0, 0.0], [0.0, 1.43 + 0.02 * k, 1.02], [0.1, -1.38, 1.1]])
    for k in range(4)
]


def energy(positions):
    result = gxtb_rs.calculate(NUMBERS, positions, gradient=True)
    return result["energy"].hex(), np.asarray(result["gradient"]).tobytes().hex()


def nested(positions):
    # A child of a child.
    with multiprocessing.get_context("fork").Pool(1) as pool:
        return pool.map(energy, [positions])[0]


if __name__ == "__main__":
    method, calculated_before, depth = sys.argv[1:]
    if calculated_before == "yes":
        energy(SHAPES[0])
    work = {"one": energy, "two": nested}[depth]
    if depth == "one":
        with multiprocessing.get_context(method).Pool(2) as pool:
            children = pool.map(work, SHAPES)
    else:
        import os
        reader, writer = os.pipe()
        if os.fork() == 0:
            children = [nested(shape) for shape in SHAPES]
            os.write(writer, b"done" if children == [energy(s) for s in SHAPES] else b"diff")
            os._exit(0)
        os.wait()
        assert os.read(reader, 4) == b"done"
        children = [energy(shape) for shape in SHAPES]
    assert children == [energy(shape) for shape in SHAPES]
    print("same")
"""


@pytest.mark.parametrize("calculated_before", ["no", "yes"])
@pytest.mark.parametrize("method, depth", [("fork", "one"), ("spawn", "one"), ("fork", "two")])
def test_a_child_process_returns_the_bits_of_its_parent(
    tmp_path, method, depth, calculated_before
):
    if method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"no {method} here")
    script = tmp_path / "children.py"
    script.write_text(SCRIPT)
    # A pool without workers would wait without end.
    done = subprocess.run(
        [sys.executable, str(script), method, calculated_before, depth],
        capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["same"]
