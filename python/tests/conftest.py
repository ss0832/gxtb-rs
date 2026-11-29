# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Shared fixtures for the design §11c (the surface-wiring backlog) three-surface wiring tests.

Everything here is ATOMIC UNITS (Bohr), the native API's convention. The
systems are deliberately the smallest that still exercise the code path:

* ``water`` — 3 atoms, closed shell, for the molecular features;
* ``methyl`` — the CH3 radical (``uhf=1``), the only system that gives a
  hyperfine coupling anything to report;
* ``helium_cell`` — ONE atom in a slightly anisotropic box, for the
  STRESS-path features (elastic, TOEC, FOEC). The anisotropy is deliberate: a
  cubic box makes several Voigt components degenerate, which would hide an
  index transposition in the elastic wiring. Closed-shell He in this minimal
  basis has NO occupied–virtual pair at all, so every CPHF-backed feature on
  it is the EMPTY response problem. That is now the trivial converged solve
  (it used to be refused, and the note here used to say so): the response
  returns zeros with ``converged = True``, which is the right answer and is
  worth asserting — see ``test_api_wiring.test_an_empty_response_space_is_the
  _trivial_converged_solve``. It is still not the fixture to check response
  PHYSICS with, because zero is the answer to every question;
* ``hydrogen_cell`` — 2 atoms, the smallest cell with optical phonon branches
  (a monatomic cell has only acoustic ones, so a phonon-band test on it would
  never touch the dipole–dipole split) AND with virtual orbitals, so it is the
  fixture for every CPHF-backed periodic feature whose value must be nonzero.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

#: Angstrom per bohr, from the compiled extension — THE project's constant
#: (`molecule::BOHR_PER_ANGSTROM`, CODATA 2018).
#:
#: This was a hard-coded `0.52917721067`, a THIRD value
#: beside the crate's `0.529177210903` and `ase.units.Bohr`'s
#: `0.5291772105638411`. The fixtures below are defined in Angstrom and
#: divided by it to reach the native API, so a constant of its own meant the
#: tests probed a slightly different GEOMETRY than either surface uses — and
#: design §739 records what that costs: a 4e-10 geometry shift amplified ~5000x
#: by a third derivative into a visible sixth-digit mismatch. One constant.
from gxtb_rs import BOHR_PER_ANGSTROM as _BOHR_PER_ANGSTROM  # noqa: E402

BOHR = 1.0 / _BOHR_PER_ANGSTROM  # Angstrom per Bohr

#: Set ``GXTB_API_SLOW=1`` to include the multi-minute stencils (TOEC = 73
#: stress SCFs, FOEC = 244). They are wired and exercised the same way as
#: everything else; they are simply too slow for a default run.
SLOW = os.environ.get("GXTB_API_SLOW") == "1"

slow = pytest.mark.skipif(
    not SLOW,
    reason="set GXTB_API_SLOW=1 to run the 73/244-stress-SCF elastic stencils",
)


@pytest.fixture(scope="session")
def water():
    """(numbers, positions in BOHR) for H2O."""
    numbers = np.array([8, 1, 1], dtype=np.int64)
    positions = (
        np.array(
            [
                [0.000000, 0.000000, 0.117300],
                [0.000000, 0.757200, -0.469200],
                [0.000000, -0.757200, -0.469200],
            ]
        )
        / BOHR
    )
    return numbers, positions


@pytest.fixture(scope="session")
def methyl():
    """(numbers, positions in BOHR) for the planar CH3 radical (uhf = 1)."""
    numbers = np.array([6, 1, 1, 1], dtype=np.int64)
    positions = (
        np.array(
            [
                [0.000000, 0.000000, 0.000000],
                [1.079000, 0.000000, 0.000000],
                [-0.539500, 0.934440, 0.000000],
                [-0.539500, -0.934440, 0.000000],
            ]
        )
        / BOHR
    )
    return numbers, positions


@pytest.fixture(scope="session")
def helium_cell():
    """(numbers, positions, cell) in BOHR: one He in an anisotropic box."""
    numbers = np.array([2], dtype=np.int64)
    positions = np.array([[0.10, 0.00, 0.00]]) / BOHR
    cell = np.diag([3.0, 3.1, 3.2]) / BOHR
    return numbers, positions, cell


@pytest.fixture(scope="session")
def dihydrogen():
    """(numbers, positions in BOHR) for H2 — the MOLECULAR analytic-response
    fixture.

    The analytic cubic/quartic force constants cost `(3N)^3/6` and ~30
    frozen-functional evaluations per quadruple respectively, so the standing
    parity tests run on the smallest system that still has a real force
    constant: a diatomic has `3N = 6` against water's 9, i.e. 56 triples
    instead of 165, and one stretch coordinate whose Phi is resolvably
    non-zero. Water is where the Rust gates run (`tests/analytic_cubic.rs`,
    `tests/analytic_quartic.rs`); what is checked HERE is that the two
    surfaces return the same numbers, and that does not need the big fixture.
    """
    numbers = np.array([1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]) / BOHR
    return numbers, positions


@pytest.fixture(scope="session")
def helium_hydride_cation():
    """(numbers, positions in BOHR) for HeH+ — the HYPER-RAMAN fixture. CHARGE +1.

    Two constraints pick this one, and nothing else satisfies both.

    HETERONUCLEAR, because on a centrosymmetric molecule `dbeta/dR` is
    identically zero rather than merely small: `beta` is odd under inversion,
    which forces the two atomic derivatives to be EQUAL, while translational
    invariance forces their sum to vanish — so both are zero, and a parity
    test on H2 would be comparing two zeros.

    And as SMALL as a closed-shell heteronuclear diatomic gets, because
    hyper-Raman assembles all 27 field-index orders PER COORDINATE in their
    own slot order. Measured on this machine, one coordinate on ONE surface:
    HeH+ 302 s, LiH > 900 s, HF > 2400 s. HeH+ still has a large `dbeta/dR`
    (3.88 a.u./bohr), so the comparison is not near any floor.
    """
    numbers = np.array([2, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.77]]) / BOHR
    return numbers, positions


@pytest.fixture(scope="session")
def water_cell():
    """(numbers, positions, cell) in BOHR: the compact water crystal of
    `tests/dc_periodic.rs` (a 10-bohr cube).

    The SAME fixture the Rust periodic-DC gates run on, so the DC surface
    tests and the library gate speak about one system. Under the default
    partition radii it is ONE subsystem, which is the limit where the DC
    reduction — and therefore `dc_stress` — is exact.
    """
    numbers = np.array([8, 1, 1], dtype=np.int64)
    positions = np.array(
        [
            [0.000000, 0.000000, -0.143225],
            [0.000000, 1.489554, 1.136548],
            [0.000000, -1.489554, 1.136548],
        ]
    )
    cell = np.eye(3) * 10.0
    return numbers, positions, cell


@pytest.fixture(scope="session")
def hydrogen_cell():
    """(numbers, positions, cell) in BOHR: H2 in a 3.2 A cubic box."""
    numbers = np.array([1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.90]]) / BOHR
    cell = np.eye(3) * (3.2 / BOHR)
    return numbers, positions, cell


def assert_surface_parity(
    ase_values, native_values, floor=1e-12, rtol=1e-10, require_significant=True
):
    """Assert two surfaces produced the same numbers for the same input.

    design §11c (the surface-parity gate) (c) asks for "the same number" from Rust, Python and ASE.
    The honest bar is NOT bit equality: several of these observables are finite
    differences of a rayon-PARALLEL stress/Fock reduction, so components that
    are pure cancellation (nominally zero by symmetry) land on different last
    bits from one run to the next. Demanding `atol=0` there tests the thread
    schedule, not the wiring -- it flaked on a 3.4e-19 Voigt component whose
    physical neighbours were bit-identical.

    So: components above `floor` must agree to `rtol` (tight enough that a
    perturbed input -- a wrong unit, a transposed cell -- cannot hide), and
    components below it only have to stay below it on both sides.
    """
    import numpy as np

    ase_values = np.asarray(ase_values, dtype=float)
    native_values = np.asarray(native_values, dtype=float)
    assert ase_values.shape == native_values.shape, (
        f"shape mismatch: ASE {ase_values.shape} vs native {native_values.shape}"
    )
    significant = np.abs(native_values) > floor
    if require_significant:
        # Guards against a vacuous pass on an all-zero array. Pass
        # `require_significant=False` where every component is zero BY
        # SYMMETRY and that is itself the expected result (a homonuclear cell
        # has no Born effective charges).
        assert significant.any(), "every component is at the cancellation floor"
    np.testing.assert_allclose(
        ase_values[significant], native_values[significant], rtol=rtol, atol=0.0
    )
    assert np.abs(ase_values[~significant]).max(initial=0.0) <= floor
