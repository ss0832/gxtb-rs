# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Physical invariants of an individual single-scattering path."""

from math import cos, exp, sin, tau

import numpy as np
from gxtb_rs import gxtb_rs as native
from hypothesis import example, given, settings
from hypothesis import strategies as st


@settings(max_examples=32, deadline=None, derandomize=True)
@given(
    distance=st.floats(min_value=0.8, max_value=3.0),
    rotation=st.floats(min_value=-3.14, max_value=3.14),
    phase=st.floats(min_value=-3.14, max_value=3.14),
    turns=st.integers(min_value=-4, max_value=4),
    variance=st.floats(min_value=0.0, max_value=0.04),
)
@example(distance=2.0, rotation=0.0, phase=3.10, turns=-1, variance=0.0)
def test_single_path_matches_rotated_damped_wave(
    distance: float, rotation: float, phase: float, turns: int, variance: float,
) -> None:
    """Check absolute chi at every k against a rotated, translated diatomic."""
    origin = np.array([0.25, -1.5, 0.75])
    direction = np.array([cos(rotation), sin(rotation), 0.0])
    positions = np.stack((origin, origin + distance * native.BOHR_PER_ANGSTROM * direction))
    result = native.exafs(
        np.array([8, 1], dtype=np.int64), positions, absorber=1, s02=1.0, mean_free_path=10.0,
        scattering=f"# provenance: analytic single-path test\n1 1 1 {phase}\n1 2 1 {phase + turns * tau}\n",
        sigma_squared=[variance], path_cutoff=4.0, k_min=1.0, k_max=2.0, k_step=0.25,
        window_taper=0.0, r_max=1.0, r_step=0.25,
    )
    expected = [
        exp(-2.0 * distance / 10.0 - 2.0 * variance * k * k)
        * sin(2.0 * k * distance + phase) / (k * distance * distance)
        for k in result["k"]
    ]
    np.testing.assert_allclose(result["chi"], expected, atol=3e-14, rtol=3e-13)
