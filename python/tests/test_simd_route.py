# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""The instruction set of the vectorized loops as Python sees it."""

import json
import os
import subprocess
import sys

SCRIPT = """
import json
import numpy as np
import gxtb_rs

positions = np.array([[0.0, 0.0, 0.0], [0.0, 1.43, 1.02], [0.1, -1.38, 1.1]])
result = gxtb_rs.calculate(np.array([8, 1, 1], dtype=np.int64), positions, gradient=True)
print(json.dumps({
    "route": gxtb_rs.simd_instruction_set(),
    "energy": float(result["energy"]).hex(),
    "gradient": [float(x).hex() for x in np.asarray(result["gradient"]).ravel()],
}))
"""


def run(route):
    environment = dict(os.environ, GXTB_RS_SIMD=route)
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        env=environment, capture_output=True, text=True, check=True,
    )
    return json.loads(done.stdout.splitlines()[-1])


def test_the_route_is_named_and_does_not_enter_the_result():
    baseline = run("baseline")
    assert baseline.pop("route") == "baseline"
    for request in ("avx2", "auto"):
        other = run(request)
        # A processor without AVX2 stays on the baseline.
        assert other.pop("route") in ("avx2", "baseline")
        assert other == baseline
