# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""design §11c (the surface-wiring backlog): every implemented feature is reachable from ASE.

The ASE surface has two halves and both are checked here:

* the ASE STANDARD property names in ``implemented_properties`` — reached
  through ``calc.get_property(name, atoms)``; and
* the ``get_<feature>()`` methods for everything ASE has no standard name for.

The methods are thin delegations, so the assertions that matter are (a) the
``Atoms`` → (numbers, positions in Bohr, cell in Bohr) conversion is right, (b)
a periodic feature given a molecule (or a molecular feature given a cell) is
REFUSED with a clear message rather than silently computing nonsense, and (c)
the numbers match the native surface exactly — design §11c (the surface-parity gate) (c).
"""

from __future__ import annotations

import os
import re
import subprocess

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
# NOT `ase.units.Bohr` (a review). This module converts its
# fixtures to bohr and hands them to the NATIVE entry point, then compares
# against the ASE calculator on the same `Atoms`. The calculator converts with
# the CRATE's constant, so taking ASE's here makes the two surfaces see
# different GEOMETRIES (6.41e-10 relative) and the `*_matches_native`
# comparisons fail for a reason that has nothing to do with what they test.
# One constant, from the wrapper, which reads it from the compiled extension.
from gxtb_rs.gxtb_ase import Bohr, Hartree  # noqa: E402

from gxtb_rs import gxtb_native  # noqa: E402
from gxtb_rs.gxtb_ase import GxTB  # noqa: E402

from conftest import assert_surface_parity, slow  # noqa: E402


@pytest.fixture(scope="module")
def water_atoms():
    return Atoms(
        "OH2",
        positions=[
            [0.000000, 0.000000, 0.117300],
            [0.000000, 0.757200, -0.469200],
            [0.000000, -0.757200, -0.469200],
        ],
    )


@pytest.fixture(scope="module")
def methyl_atoms():
    return Atoms(
        "CH3",
        positions=[
            [0.000000, 0.000000, 0.000000],
            [1.079000, 0.000000, 0.000000],
            [-0.539500, 0.934440, 0.000000],
            [-0.539500, -0.934440, 0.000000],
        ],
    )


@pytest.fixture(scope="module")
def helium_atoms():
    return Atoms("He", positions=[[0.10, 0.0, 0.0]], cell=[3.0, 3.1, 3.2], pbc=True)


@pytest.fixture(scope="module")
def hydrogen_atoms():
    return Atoms(
        "H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.90]], cell=[3.2, 3.2, 3.2],
        pbc=True,
    )


# --------------------------------------------------------------------------
# The surface itself
# --------------------------------------------------------------------------


def test_implemented_properties_and_methods_exist():
    """Every `ase_name` in the RUST registry is really on the class.

    This list, too, used to be hand-kept here. It is
    now read from `gxtb_rs.feature_registry()`, so the Rust registry is the
    single source of truth for what the ASE surface must expose.
    """
    import gxtb_rs

    rows = gxtb_rs.gxtb_rs.feature_registry()
    assert len(rows) > 30, f"the registry came back with only {len(rows)} rows"
    checked = 0
    for row in rows:
        name = row["ase_name"]
        if name is None:
            continue
        assert row["status"] == "wired", (
            f"{row['id']} declares ase_name {name!r} but is not Wired"
        )
        assert name in GxTB.implemented_properties or callable(
            getattr(GxTB, name, None)
        ), (
            f"feature {row['id']}: GxTB has neither the property {name!r} nor a "
            f"method of that name"
        )
        checked += 1
    assert checked >= 25, f"only {checked} ase_names were checked"


def test_constructor_option_features_are_init_keywords():
    """A Wired row with no `ase_name` reaches ASE as a CONSTRUCTOR keyword.

    `gxtb_rs::features::constructor_option_features` says which, and the Rust
    test checks the `__init__` signature TEXT. This checks the built class, so
    a keyword swallowed by `**kwargs` and never read still fails.
    """
    import inspect

    import gxtb_rs

    signature = inspect.signature(GxTB.__init__)
    #: `cli` is the one Wired row with no ASE surface at all (an argv/exit-code
    #: entry point has no `Atoms` to attach to); Rust records that in
    #: `features::non_ase_features()` with the same reason.
    no_ase_surface = {"cli"}
    for row in gxtb_rs.gxtb_rs.feature_registry():
        if row["status"] != "wired" or row["ase_name"] is not None:
            continue
        if row["id"] in no_ase_surface:
            continue
        assert row["id"] in signature.parameters, (
            f"feature {row['id']} is Wired with no ase_name, so it must be a "
            f"GxTB(...) constructor keyword, and it is not"
        )


def test_the_ase_standard_property_decisions_are_the_ones_we_made():
    """The membership decision for the three the periodic electric-field response names, ASSERTED not assumed.

    ``dielectric_tensor``, ``born_effective_charges`` and ``polarization`` are
    all in this ASE version's ``all_properties``. Which of them this calculator
    CLAIMS is a judgement, and each half of it is pinned here so a future ASE
    release cannot silently invalidate it:

    * ``dielectric_tensor`` — claimed. eps_infinity is single-valued and a
      (3, 3) array carries it completely, so the standard name is the right
      surface. (It used to be deliberately absent, because the LIBRARY had the
      d/dk route and no surface reached it; that gap closed with
      ``dfpt::report::dielectric_tensor_report``.)
    * ``born_effective_charges`` — claimed, and it still returns the MODEL
      Z_model. The first-principles route is ``get_born_charges(source="dfpt")``
      and does not change the property.
    * ``polarization`` — NOT claimed, on purpose. The Berry-phase P is defined
      only MODULO the polarization quantum a/V; a bare 3-vector in
      ``calc.results`` is ONE BRANCH of a multivalued quantity with nowhere to
      put ``quantum`` / ``sampled`` / ``determined``. ``get_polarization()``
      returns the whole dict instead.

    If a future ASE drops one of these names, the first assertion fails and the
    decision has to be retaken rather than quietly becoming a non-standard key
    in ``results`` — which is the bug class that broke structure optimisation
    once already.
    """
    from ase.calculators.calculator import all_properties

    for name in ("dielectric_tensor", "born_effective_charges", "polarization"):
        assert name in all_properties, (
            f"{name!r} is no longer an ASE standard property in ase "
            f"{ase.__version__}; the implemented_properties decision below was "
            f"made on the assumption that it is one"
        )
    assert "dielectric_tensor" in GxTB.implemented_properties
    assert "born_effective_charges" in GxTB.implemented_properties
    assert "polarization" not in GxTB.implemented_properties, (
        "the Berry-phase polarization must NOT be an ASE property: results can "
        "hold only the 3-vector, and P is meaningless without its quantum"
    )
    assert callable(getattr(GxTB, "get_polarization", None))
    # And nothing NEW may creep into the property list: `results` is ASE's
    # namespace, and a non-property key there makes
    # `SinglePointCalculator(atoms, **calc.results)` raise at the END of a
    # relaxation.
    #
    #: `polarizability` is a PRE-EXISTING exception, recorded rather than
    #: waived: it is in `implemented_properties` and `calculate` writes
    #: `results["polarizability"]`, but it is NOT in ASE's `all_properties`
    #: (checked here in ase 3.26 and 3.29). So a workflow that asks for the
    #: polarizability and then serialises the calculator -- a trajectory
    #: writer, `SinglePointCalculator(atoms, **calc.results)` -- hits exactly
    #: the failure this file exists to prevent, only on a path no test walks
    #: yet. Where it should live instead (a `get_polarizability()`-only
    #: surface, like `get_polarization`) is a decision this test does not
    #: take; it pins the SET so a second one cannot be added silently.
    known_non_ase_properties = {"polarizability"}
    for name in GxTB.implemented_properties:
        if name in known_non_ase_properties:
            continue
        assert name in all_properties, (
            f"GxTB claims {name!r}, which is not an ASE property; putting it in "
            f"`results` breaks SinglePointCalculator(atoms, **calc.results)"
        )
    assert known_non_ase_properties.isdisjoint(all_properties), (
        "an ASE release turned a recorded non-property into a real one; drop it "
        "from known_non_ase_properties"
    )


# --------------------------------------------------------------------------
# Standard ASE properties
# --------------------------------------------------------------------------


def test_energy_and_free_energy_survive_the_native_hop(water_atoms):
    """`free_energy` must reach ASE, not just exist in the Rust dict.

    It did not: `gxtb_native.single_point` never forwarded the key that
    `GxTB.calculate` reads, so EVERY `get_potential_energy()` raised
    ``KeyError: 'free_energy'``. The Rust side had it, the ASE side asked for
    it, and the wrapper in between silently dropped it -- exactly the
    three-surface gap the design notes 11c exists to close, and exactly the kind a
    per-surface unit test never sees.
    """
    atoms = water_atoms.copy()
    atoms.calc = GxTB()
    energy = atoms.get_potential_energy()
    free = atoms.get_potential_energy(force_consistent=True)
    assert np.isfinite(energy)
    # kt = 0 by default, so the Mermin free energy A = E - T*S_el equals E.
    assert free == pytest.approx(energy, abs=1e-9)


def test_periodic_energy_and_forces_survive_the_native_hop(hydrogen_atoms):
    """The same hop on the periodic branch, which reads `free_energy_per_cell`."""
    atoms = hydrogen_atoms.copy()
    atoms.calc = GxTB()
    energy = atoms.get_potential_energy()
    assert np.isfinite(energy)
    assert atoms.get_potential_energy(force_consistent=True) == pytest.approx(
        energy, abs=1e-9
    )
    assert atoms.get_forces().shape == (len(atoms), 3)


def test_polarizability_property_is_the_native_tensor_in_angstrom_cubed(water_atoms):
    atoms = water_atoms.copy()
    atoms.calc = GxTB()
    ase_alpha = atoms.calc.get_property("polarizability", atoms)
    method_alpha = atoms.calc.get_polarizability(atoms)
    assert ase_alpha.shape == (3, 3)
    np.testing.assert_array_equal(ase_alpha, method_alpha)
    native = gxtb_native.polarizability(atoms.numbers, atoms.positions / Bohr)
    np.testing.assert_allclose(ase_alpha, np.asarray(native["tensor"]) * Bohr**3,
                               rtol=1e-12, atol=1e-12)


def test_born_effective_charges_property(hydrogen_atoms):
    atoms = hydrogen_atoms.copy()
    atoms.calc = GxTB()
    tensors = atoms.calc.get_property("born_effective_charges", atoms)
    assert tensors.shape == (len(atoms), 3, 3)
    native = atoms.calc.get_born_charges(atoms)
    # H2 is homonuclear, so Z is zero by symmetry and EVERY component sits at
    # the cancellation floor. That is the expected physics here, not a vacuous
    # comparison -- assert it explicitly, then check the two surfaces agree.
    assert np.abs(native["born"]).max() < 1e-12
    assert_surface_parity(tensors, native["born"], require_significant=False)


# --------------------------------------------------------------------------
# get_* methods: parity with the native surface, and the refusals
# --------------------------------------------------------------------------


def test_get_hyperpolarizability_matches_native(water_atoms):
    atoms = water_atoms.copy()
    calc = GxTB()
    ase_result = calc.get_hyperpolarizability(atoms)
    native = gxtb_native.hyperpolarizability(
        atoms.get_atomic_numbers(), atoms.get_positions() / Bohr
    )
    assert_surface_parity(ase_result["tensor"], np.asarray(native["tensor"]) * Bohr**3/Hartree**2)


def test_get_anharmonic(water_atoms):
    calc = GxTB()
    result = calc.get_anharmonic(water_atoms.copy())
    assert result["cubic"].shape[0] == result["modes"]
    assert "warnings" in result


def test_watson_zero_point_across_surfaces(water_atoms, tmp_path):
    result = GxTB().get_anharmonic(water_atoms.copy(), route="mode-differenced")
    positions = water_atoms.get_positions() / Bohr
    numbers = water_atoms.get_atomic_numbers()
    native = gxtb_native.anharmonic(numbers, positions, route="mode-differenced")
    m_h, m_o = 1.008, 15.999
    iy = 2 * m_h * m_o / (m_o + 2 * m_h) * (positions[1, 2] - positions[0, 2]) ** 2
    iz = 2 * m_h * positions[1, 1] ** 2
    reference = -(1 / iy + 1 / iz + 1 / (iy + iz)) * 219474.6313632 / (8 * 1822.888486209)
    assert result["watson_zero_point_cm"] == pytest.approx(reference, rel=0, abs=1e-11)
    assert result["watson_zero_point_cm"] == native["watson_zero_point_cm"]
    assert result["zero_point_cm"] == pytest.approx(native["zero_point_cm"], rel=0, abs=1e-9)
    assert result["converged"]
    if binary := os.getenv("GXTB_RS_BIN"):
        xyz = tmp_path / "water-bohr.xyz"
        atoms = [" ".join([symbol, *(format(value, ".17g") for value in row)])
                 for symbol, row in zip(water_atoms.get_chemical_symbols(), positions, strict=True)]
        xyz.write_text("3\nWatson reference\n" + "\n".join(atoms) + "\n", encoding="ascii")
        report = subprocess.run(
            [binary, "--bohr", "--anharm", "--anharm-route", "mode-differenced", str(xyz)],
            check=True, text=True, capture_output=True,
        )
        watson = re.search(r"Watson ZPE contribution = (\S+) cm\^-1", report.stdout)
        assert watson is not None
        assert float(watson[1]) == pytest.approx(reference, rel=0, abs=1e-10)


@slow
def test_nh3_resonant_quartics_and_polyads_across_surfaces(tmp_path):
    angles = np.arange(3) * 2 * np.pi / 3
    xyz = np.zeros((4, 3))
    xyz[1:] = np.column_stack((1.815 * np.cos(angles), 1.815 * np.sin(angles), np.full(3, 0.72)))
    xyz[2] += [0.00019, -0.00029, 0.00014]
    atoms = Atoms("NH3", positions=xyz * Bohr)
    with pytest.warns(UserWarning, match=r"^MEASURED \[quartic-engine\]") as ase_timing:
        report = GxTB().get_anharmonic(atoms)
    with pytest.warns(UserWarning, match=r"^MEASURED \[quartic-engine\]") as native_timing:
        native = gxtb_native.anharmonic([7, 1, 1, 1], atoms.positions / Bohr)
    native_measurement = [line for line in native["warnings"] if line.startswith("MEASURED")]
    ase_measurement = [line for line in report["warnings"] if line.startswith("MEASURED")]
    assert len(native_measurement) == len(ase_measurement) == 1
    assert [str(item.message) for item in native_timing] == native_measurement
    assert [str(item.message) for item in ase_timing] == ase_measurement * 2
    assert report["converged"] and native["converged"]
    assert report["route"] == native["route"] == "analytic"
    coefficients = {tuple(c["modes"]): c["value"] for c in report["resonant_quartic"]}
    native_coefficients = {tuple(c["modes"]): c["value"] for c in native["resonant_quartic"]}
    assert coefficients == pytest.approx(native_coefficients, abs=1e-10)
    assert max(abs(value) for value in coefficients.values()) > 1e-7
    for a, b in zip(report["polyads"], native["polyads"], strict=True):
        assert a["occupations"] == b["occupations"]
        np.testing.assert_allclose(a["energies_cm"], b["energies_cm"], rtol=0, atol=1e-9)
    if binary := os.getenv("GXTB_RS_BIN"):
        path = tmp_path / "nh3.xyz"
        lines = [
            symbol + " " + " ".join(format(value, ".17g") for value in row)
            for symbol, row in zip(atoms.get_chemical_symbols(), atoms.positions / Bohr, strict=True)
        ]
        path.write_text("4\nNH3\n" + "\n".join(lines) + "\n", encoding="ascii")
        cli = subprocess.run(
            [binary, "--bohr", "--anharm", str(path)],
            check=True, text=True, capture_output=True,
        )
        cli_coefficients = {
            tuple(int(mode) for mode in modes.split(", ")): float(value)
            for modes, value in re.findall(
                r"^    Phi \[([0-9, ]+)\] = (\S+)$", cli.stdout, re.MULTILINE
            )
        }
        assert cli_coefficients == pytest.approx(coefficients, abs=1e-10)


def test_get_hyperfine_needs_an_open_shell(methyl_atoms):
    calc = GxTB(uhf=1)
    result = calc.get_hyperfine(methyl_atoms.copy())
    assert result["two_s_z"] == pytest.approx(1.0, abs=1e-6)
    assert len(result["atoms"]) == len(methyl_atoms)


def test_write_molden(water_atoms, tmp_path):
    calc = GxTB()
    target = tmp_path / "water.molden"
    written = calc.write_molden(target, water_atoms.copy())
    assert str(written) == str(target)
    assert "[Molden Format]" in target.read_text()


def test_get_response_derivatives(water_atoms):
    calc = GxTB()
    result = calc.get_response_derivatives(water_atoms.copy())
    assert result["dp_dfield"].shape[0] == 3
    assert result["dp_dr"] is not None


def test_get_divide_conquer(water_atoms):
    calc = GxTB()
    result = calc.get_divide_conquer(water_atoms.copy())
    assert result["subsystems"] >= 1
    assert result["gradient"].shape == (len(water_atoms), 3)


def test_get_elastic_constants_matches_native(helium_atoms):
    atoms = helium_atoms.copy()
    calc = GxTB()
    ase_result = calc.get_elastic_constants(atoms)
    native = gxtb_native.elastic_constants(
        atoms.get_atomic_numbers(),
        atoms.get_positions() / Bohr,
        atoms.get_cell()[:] / Bohr,
    )
    assert_surface_parity(ase_result["voigt"], np.asarray(native["voigt"]) * Hartree/Bohr**3)


@slow
def test_get_third_and_fourth_order_elastic_constants(helium_atoms):
    calc = GxTB()
    third = calc.get_third_order_elastic_constants(helium_atoms.copy())
    assert third["voigt"].shape == (6, 6, 6)
    fourth = calc.get_fourth_order_elastic_constants(helium_atoms.copy())
    assert fourth["voigt"].shape == (6, 6, 6, 6)


def test_get_phonons_and_band(hydrogen_atoms):
    calc = GxTB(phonon_replication=(1, 1, 1))
    grid = calc.get_phonons(hydrogen_atoms.copy())
    assert grid["frequencies_cm"].shape == (1, 3 * len(hydrogen_atoms))
    band = calc.get_phonon_band(
        "0,0,0:0.5,0,0", hydrogen_atoms.copy(), points_per_segment=2
    )
    assert band["frequencies_cm"].shape == (3, 3 * len(hydrogen_atoms))
    # On-grid exactness: the Gamma point of the interpolated path must
    # reproduce the grid value the split was built from. Stated per branch,
    # because the two kinds of mode have different meaningful floors -- the
    # acoustic frequencies are sign(lambda)*sqrt(|lambda|) of eigenvalues
    # around 1e-24, so comparing THEM at 1e-6 cm^-1 would be testing rounding
    # noise, not the split.
    interpolated = band["frequencies_cm"][0]
    on_grid = band["grid"]["frequencies_cm"][0]
    optical = np.abs(on_grid) > 1.0
    assert optical.any(), "expected at least one optical branch on this cell"
    assert np.allclose(interpolated[optical], on_grid[optical], rtol=1e-10)
    # The acoustic branches must still BE acoustic on both routes.
    assert np.abs(interpolated[~optical]).max() < 1.0
    assert np.abs(on_grid[~optical]).max() < 1.0


def test_get_gruneisen(hydrogen_atoms):
    calc = GxTB()
    gamma = calc.get_gruneisen(hydrogen_atoms.copy(), bulk_modulus_gpa=25.0)
    assert gamma["thermal_expansion"] is not None


# --------------------------------------------------------------------------
# The periodic electric-field response family (design section 6)
# --------------------------------------------------------------------------


def test_dielectric_tensor_property_and_method_agree(hydrogen_atoms):
    """The ASE PROPERTY is the bare tensor of the METHOD's dict.

    Both are dimensionless, so this comparison also says there is no unit
    conversion hiding between them -- eps_infinity is one of the few ASE
    properties with nothing to convert.
    """
    atoms = hydrogen_atoms.copy()
    atoms.calc = GxTB()
    tensor = atoms.calc.get_property("dielectric_tensor", atoms)
    full = atoms.calc.get_dielectric_tensor(atoms)
    assert tensor.shape == (3, 3)
    assert_surface_parity(tensor, full["epsilon_infinity"])
    # The diagnostics live in the dict, not in `results`.
    for key in (
        "asymmetry",
        "minimum_eigenvalue",
        "operator_hermiticity",
        "provenance",
        "converged",
        "volume",
        "replication",
    ):
        assert key in full, f"get_dielectric_tensor lost {key!r}"
    assert full["converged"] is True
    assert full["provenance"] == "Analytic"
    assert full["asymmetry"] < 1e-10
    assert full["minimum_eigenvalue"] > 0.0
    # And NOTHING foreign reached `results` -- the regression that broke
    # structure optimisation.
    from ase.calculators.calculator import all_properties

    assert set(atoms.calc.results).issubset(all_properties)


def test_dielectric_tensor_is_not_the_nac_epsilon_input():
    """The phonon band path still takes eps_infinity as an INPUT.

    The two eps_infinity are unrelated in v0.4.0, and this pins BOTH halves of
    that: `get_phonon_band` still has an `epsilon` parameter (so the caller
    still supplies it), and the first-principles surfaces say out loud that
    they are not it. Wiring the computed tensor into the band path is a
    separate decision; taking it silently would have to break one of these.
    """
    import inspect

    assert "epsilon" in inspect.signature(GxTB.get_phonon_band).parameters, (
        "get_phonon_band lost its epsilon INPUT -- if the band path now consumes "
        "the first-principles tensor, that is a deliberate change of meaning and "
        "this test, the registry rows and the README must be updated with it"
    )
    # Both docstrings must say it in the FIRST paragraph a reader meets, not
    # in a footnote. `eps_inf` is a prefix of `eps_infinity`, so this matches
    # either spelling.
    for text in (
        GxTB.get_dielectric_tensor.__doc__,
        gxtb_native.dielectric_tensor.__doc__,
    ):
        assert "NOT the phonon band path's eps_inf" in text, text
        assert "--nac-epsilon" in text or "get_phonon_band" in text, text


def test_born_charges_default_source_is_the_model_and_dfpt_is_opt_in(hydrogen_atoms):
    """The DEFAULT of every existing name is unchanged; `dfpt` is asked for.

    The model dict and the dfpt dict are DIFFERENT SHAPES, deliberately: they
    are different objects, and giving them the same keys would invite exactly
    the confusion the registry rows warn about.
    """
    atoms = hydrogen_atoms.copy()
    calc = GxTB()
    model = calc.get_born_charges(atoms)
    assert model["source"] == "model"
    assert "born" in model and "tensors" not in model
    # Bit-unchanged against the native default, which is itself the pre-change
    # behaviour.
    native = gxtb_native.born_charges(
        atoms.get_atomic_numbers(), atoms.get_positions() / Bohr, atoms.get_cell()[:] / Bohr
    )
    assert native["source"] == "model"
    assert_surface_parity(model["born"], native["born"], require_significant=False)

    dfpt = calc.get_born_charges(atoms, source="dfpt")
    assert dfpt["source"] == "dfpt"
    assert "tensors" in dfpt and "born" not in dfpt
    assert np.asarray(dfpt["tensors"]).shape == (len(atoms), 3, 3)
    assert np.asarray(dfpt["frozen"]).shape == (len(atoms), 3, 3)
    assert dfpt["converged"] is True
    # Ledger the periodic AES F_R CLOSED: the periodic AES F_R columns are analytic
    # now, so the surface says "Analytic" (it said FiniteDifference, and named
    # the rows, while they were finite differences; the A/B switch
    # DIAG_PERIODIC_AES_FR_FD still brings that label back).
    assert dfpt["provenance"] == "Analytic", dfpt["provenance"]
    assert dfpt["sum_rule_residual"] < 1e-6

    with pytest.raises(ValueError, match="unknown Born-charge source"):
        calc.get_born_charges(atoms, source="berry")


def test_born_effective_charges_property_is_still_the_model(hydrogen_atoms):
    """The ASE property did not change meaning when `dfpt` was wired."""
    atoms = hydrogen_atoms.copy()
    atoms.calc = GxTB()
    tensors = atoms.calc.get_property("born_effective_charges", atoms)
    model = atoms.calc.get_born_charges(atoms)
    assert model["source"] == "model"
    assert_surface_parity(tensors, model["born"], require_significant=False)


def test_get_polarization_never_gives_total_without_its_branch_bookkeeping(
    hydrogen_atoms,
):
    """P is multivalued, so `total` never travels alone.

    A Wilson loop needs three k points along a direction, so the string runs on
    [3, 1, 1] here; the other two directions carry none, and the result SAYS so
    rather than reporting zeros as physics.
    """
    atoms = hydrogen_atoms.copy()
    calc = GxTB(dfpt_replication=(3, 1, 1))
    result = calc.get_polarization(atoms)
    for key in ("total", "quantum", "sampled", "determined"):
        assert key in result, f"get_polarization lost {key!r}"
    assert np.asarray(result["quantum"]).shape == (3, 3)
    assert list(result["sampled"]) == [True, False, False]
    assert list(result["determined"]) == [True, False, False]
    assert list(result["string_length"]) == [3, 0, 0]
    # The quantum is a_alpha / V.
    expected = np.asarray(atoms.get_cell()) / result["volume"]
    assert_surface_parity(result["quantum"], expected)
    # Two "no string" plus two "not determined" lines, on the calculator too.
    assert len([w for w in calc.warnings if "[berry]" in w]) == 4
    assert calc.converged is True
    # No "reduce to the first branch" convenience exists anywhere.
    assert not any(
        "reduce" in name for name in dir(calc) if name.startswith("get_")
    )


def test_get_polarization_refuses_a_torus_with_no_string(hydrogen_atoms):
    """[1,1,1] -- the default replication everywhere -- is refused, not zeroed."""
    calc = GxTB()
    with pytest.raises(ValueError, match="three divisions"):
        calc.get_polarization(hydrogen_atoms.copy())


@slow
def test_get_cubic_force_constants(hydrogen_atoms):
    calc = GxTB()
    cubic = calc.get_cubic_force_constants(hydrogen_atoms.copy())
    assert cubic["constants"].shape[0] == 3 * len(hydrogen_atoms)


def test_get_bands_and_dos(hydrogen_atoms):
    calc = GxTB(kpts=(2, 1, 1))
    bands = calc.get_bands("G:0.5,0,0", hydrogen_atoms.copy(), points_per_segment=2)
    path = bands["band_path"]
    assert path["energies"].shape[0] == path["distances"].shape[0] >= 2
    dos = calc.get_dos(hydrogen_atoms.copy(), points=51)
    assert dos["dos"]["values"].shape == (51,)


def test_get_bands_without_a_grid_is_refused(hydrogen_atoms):
    calc = GxTB()
    with pytest.raises(ValueError, match="k-point grid"):
        calc.get_bands("G:0.5,0,0", hydrogen_atoms.copy())


# --------------------------------------------------------------------------
# The refusals: a wrong-dimensionality input must never be approximated
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method, args",
    [
        ("get_phonons", ()),
        ("get_born_charges", ()),
        ("get_cubic_force_constants", ()),
        ("get_gruneisen", ()),
        ("get_elastic_constants", ()),
        ("get_third_order_elastic_constants", ()),
        ("get_fourth_order_elastic_constants", ()),
        ("get_dos", ()),
        ("get_dielectric_tensor", ()),
        ("get_polarization", ()),
        #: the two DC routes that need a cell. `get_divide_conquer`
        # is their MOLECULAR sibling and is in the opposite list below — the
        # pair is the point: neither answers the other's question.
        ("get_periodic_dc", ()),
        ("get_dc_stress", ()),
    ],
)
def test_periodic_methods_refuse_a_molecule(water_atoms, method, args):
    calc = GxTB()
    with pytest.raises(NotImplementedError, match="periodic"):
        getattr(calc, method)(water_atoms.copy(), *args)


def test_periodic_band_methods_refuse_a_molecule(water_atoms):
    calc = GxTB()
    with pytest.raises(NotImplementedError, match="periodic"):
        calc.get_phonon_band("0,0,0:0.5,0,0", water_atoms.copy())
    with pytest.raises(NotImplementedError, match="periodic"):
        calc.get_bands("G:0.5,0,0", water_atoms.copy(), kpts=(2, 1, 1))


@pytest.mark.parametrize(
    "method",
    [
        "get_hyperpolarizability",
        "get_second_hyperpolarizability",
        "get_anharmonic",
        "get_hyperfine",
        "get_response_derivatives",
        "get_divide_conquer",
        #: the molecular ANALYTIC response tensors. A periodic cell
        # is a typed refusal in the library too (the periodic Jet seed, the Route-A seed's
        # periodic increment); refusing here means the caller is told before
        # an expensive SCF rather than after it.
        "get_hyper_raman",
        "get_analytic_cubic_force_constants",
    ],
)
def test_molecular_methods_refuse_a_cell(hydrogen_atoms, method):
    calc = GxTB()
    with pytest.raises(NotImplementedError, match="molecular-only"):
        getattr(calc, method)(hydrogen_atoms.copy())


def test_analytic_quartic_force_constants_refuses_a_cell(hydrogen_atoms):
    """Its own test: the quadruples are a POSITIONAL argument, so it does not
    fit the zero-argument parametrization above."""
    calc = GxTB()
    with pytest.raises(NotImplementedError, match="molecular-only"):
        calc.get_analytic_quartic_force_constants([[0, 0, 0, 0]], hydrogen_atoms.copy())


@pytest.mark.parametrize(
    "method, args",
    [
        ("get_hyper_raman", ()),
    ],
)
def test_analytic_response_getters_refuse_a_configured_solvent(
    water_atoms, method, args
):
    """A solvated calculator must not silently return a VACUUM tensor.

    The density-Jet frozen functional behind the FIELD-slot assemblies has no
    solvation term, so the number would be right for a different system than
    the one the calculator describes. The refusal is loud, in ASE, before any
    SCF runs.

    The NUCLEAR-slot tensors are no longer here: since the solvated high-order
    connections landed (the `quadratic_jet` joint geometry/density functional,
    and `cpcmx_post` for the two CPCM-X modes) they CARRY the solvent instead
    of refusing it, which the test below asserts in the positive direction.
    Leaving them in this list would have pinned a refusal that no longer
    exists.
    """
    calc = GxTB(solvent="water")
    with pytest.raises(ValueError, match="solvation"):
        getattr(calc, method)(*args, water_atoms.copy())


@pytest.mark.parametrize(
    "method, args",
    [
        # The transverse-only oxygen cubic block vanishes by reflection.
        ("get_analytic_cubic_force_constants_block", ([0, 2],)),
        ("get_analytic_quartic_force_constants_block", ([0, 1],)),
        ("get_analytic_quartic_force_constants", ([[0, 0, 0, 0]],)),
    ],
)
@slow
def test_nuclear_high_order_tensors_carry_a_configured_solvent(
    water_atoms, method, args
):
    """The other half of the rule: `solvent=` REACHES the 3rd/4th-order
    nuclear routes and changes the number.

    ALPB is a joint geometry/density Jet at every order (design §11b), so the
    solvated tensor is a different, correct number — not a vacuum one under a
    solvated name. Asserting it here keeps the ASE surface honest in both
    directions: a refusal that should not fire, and a solvent that must not be
    silently dropped.
    """
    atoms = water_atoms.copy()
    vacuum = getattr(GxTB(), method)(*args, atoms.copy())
    solvated = getattr(GxTB(solvent="water"), method)(*args, atoms.copy())
    assert vacuum["converged"] is True
    assert solvated["converged"] is True
    assert np.max(np.abs(np.asarray(solvated["values"]))) > 1.0e-6
    assert not np.allclose(
        np.asarray(vacuum["values"]), np.asarray(solvated["values"])
    ), f"{method}: solvent= was silently dropped"


@pytest.mark.parametrize(
    "method, args",
    [
        ("get_analytic_cubic_force_constants", ()),
        ("get_analytic_quartic_force_constants", ([[0, 0, 0, 0]],)),
    ],
)
def test_nuclear_slot_tensors_refuse_a_configured_field(water_atoms, method, args):
    """`efield=` is refused on the NUCLEAR-slot assemblies, not dropped.

    `get_hyper_raman` is deliberately NOT here: its engine has field slots and
    the base field is part of the frozen functional's field sector, so it
    PASSES the configured field on. The two cases are different, and the
    difference is asserted rather than assumed.
    """
    calc = GxTB(efield=[0.0, 0.0, 1.0e-3])
    with pytest.raises(ValueError, match="external field"):
        getattr(calc, method)(*args, water_atoms.copy())


def test_write_molden_refuses_a_cell(hydrogen_atoms, tmp_path):
    calc = GxTB()
    with pytest.raises(NotImplementedError, match="molecular-only"):
        calc.write_molden(tmp_path / "x.molden", hydrogen_atoms.copy())


@pytest.mark.parametrize(
    ("method", "cause"),
    [
        ("get_excitations", "molecular-only"),
        ("get_polarizability", "molecular-only"),
        ("get_vibrational_spectra", "molecular-only"),
        ("get_orbitals", "molecular-only"),
    ],
)
def test_pre_api1_getters_refuse_a_cell(hydrogen_atoms, method, cause):
    """an audit: the getters that predate the surface-wiring backlog dropped the cell SILENTLY.

    Each of these reads `atoms.get_positions()` and hands them to a native
    entry point that takes NO cell, so a periodic `Atoms` came back as the
    isolated fragment's Hessian / spectrum / MOs under the periodic system's
    name — a wrong answer with no way for the caller to notice. The surface-wiring backlog
    getters were all written through `_molecular_arrays`, which refuses;
    these six now go through it too, and the message NAMES the feature so the
    caller knows which call to fix.

    The `cause` column exists because "refuses" and "refuses FOR THE RIGHT
    REASON" are different assertions, and a refusal that names a false cause
    sends the caller away from a capability that exists.
    """
    calc = GxTB()
    with pytest.raises(NotImplementedError, match=cause) as error:
        getattr(calc, method)(hydrogen_atoms.copy())
    assert method in str(error.value), (
        f"the refusal does not name the feature: {error.value}"
    )


# --------------------------------------------------------------------------
# design §11c: periodic structure optimization, and the ASE cross-route
# --------------------------------------------------------------------------


def _nacl_atoms(scale=1.0, replication=2):
    """Rocksalt NaCl at `scale` x the reference lattice constant, in Angstrom.

    Replicated `replication^3` by default: at Gamma the 2-atom PRIMITIVE cell
    has no bound minimum (the Rust diagnostic
    `nacl_energy_versus_lattice_constant` measures E(a) falling monotonically
    out to a = 13.86 bohr), while the 2x2x2 replica's dE/da crosses zero
    between a = 10.13 and a = 10.66 bohr. A relaxation gate needs the latter.
    """
    a = 5.64 * scale
    half = 0.5 * a
    cell = Atoms(
        "NaCl",
        cell=[[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
        positions=[[0.0, 0.0, 0.0], [half, half, half]],
        pbc=True,
    )
    return cell if replication == 1 else cell.repeat((replication,) * 3)


def _cubic_constant(atoms, replication=2):
    """The cubic lattice constant of a rocksalt cell: the primitive vectors have
    |a_1| = a/sqrt(2), and an n x n x n replica scales that by n."""
    lengths = np.linalg.norm(atoms.get_cell()[:], axis=1)
    return float(lengths.mean() * np.sqrt(2.0) / replication)


def test_optimize_periodic_fixed_cell_leaves_the_cell_alone(hydrogen_atoms):
    """Mode (i) moves atoms only; the cell comes back bit-identical."""
    atoms = hydrogen_atoms.copy()
    calc = GxTB()
    result = calc.optimize_periodic(atoms, relax_cell=False, max_iterations=3)
    np.testing.assert_array_equal(
        np.asarray(result["cell"]), atoms.get_cell()[:]
    )
    assert result["relax_cell"] is False
    assert result["max_stress"] == 0.0, (
        "the fixed-cell mode must not report a stress it never evaluated"
    )
    assert result["max_force"] >= 0.0
    assert len(result["history"]) >= 1


def test_optimize_periodic_refuses_a_molecule(water_atoms):
    calc = GxTB()
    with pytest.raises(NotImplementedError, match="optimize_periodic"):
        calc.optimize_periodic(water_atoms.copy())


def test_optimize_periodic_refuses_a_smeared_reference(hydrogen_atoms):
    """A finite electronic temperature is a TYPED refusal: the occupation
    response of a smeared reference is in neither the force nor the stress."""
    calc = GxTB(etemp=300.0)
    with pytest.raises(Exception) as error:
        calc.optimize_periodic(hydrogen_atoms.copy(), relax_cell=True)
    assert "occupation response" in str(error.value), (
        f"the refusal must say what is missing: {error.value}"
    )


@slow
def test_nacl_cell_relaxation_agrees_with_the_ase_cell_filter():
    """the design notes 11c gate: the NATIVE variable-cell relaxation and ASE's own
    optimizer under a cell filter reach the SAME lattice constant.

    These are genuinely independent routes -- ASE's FIRE driving
    `FrechetCellFilter`/`ExpCellFilter` sees only `get_forces`/`get_stress`,
    while the native route runs its own L-BFGS over the same DOFs inside Rust.
    Agreement to 1e-4 bohr therefore tests the STRESS and the DOF mapping, not
    a shared implementation.

    Started from a 3 %-COMPRESSED 2x2x2 cell, so both routes have to expand.
    """
    from ase.optimize import FIRE
    from ase.units import Hartree

    try:  # ASE >= 3.23 renamed the exponential cell filter.
        from ase.filters import FrechetCellFilter as CellFilter
    except ImportError:  # pragma: no cover - older ASE
        from ase.constraints import ExpCellFilter as CellFilter

    compressed = _nacl_atoms(0.97)

    native = GxTB().optimize_periodic(
        compressed.copy(), relax_cell=True, max_force=1.0e-4, max_stress=1.0e-5,
        max_iterations=40, initial_step=0.05,
    )
    assert native["converged"], (
        f"the native cell relaxation did not converge: max|F| = "
        f"{native['max_force']:.3e} Eh/bohr, max|sigma| = {native['max_stress']:.3e} "
        f"Eh/bohr**3 after {native['iterations']} iterations"
    )
    native_atoms = compressed.copy()
    native_atoms.set_cell(np.asarray(native["cell"]) * Bohr, scale_atoms=False)
    native_constant = _cubic_constant(native_atoms) / Bohr

    ase_atoms = compressed.copy()
    ase_atoms.calc = GxTB()
    # ASE works in eV/Angstrom: 1e-4 Eh/bohr = 1e-4 * Hartree / Bohr eV/A.
    FIRE(CellFilter(ase_atoms), logfile=None).run(
        fmax=1.0e-4 * Hartree / Bohr, steps=400
    )
    ase_constant = _cubic_constant(ase_atoms) / Bohr

    spread = abs(native_constant - ase_constant)
    print(
        f"the design notes 11c NaCl cell relaxation: native a = {native_constant:.6f} bohr, "
        f"ASE {CellFilter.__name__} a = {ase_constant:.6f} bohr, "
        f"difference {spread:.3e} bohr"
    )
    assert spread <= 1.0e-4, (
        f"native and ASE cell-filter routes disagree by {spread:.3e} bohr "
        f"({native_constant:.6f} vs {ase_constant:.6f})"
    )

def test_franck_condon_geometry_units_at_the_native_boundary(monkeypatch):
    from ase import Atoms
    from gxtb_rs import GxTB, gxtb_native
    from gxtb_rs.gxtb_ase import Bohr

    atoms = Atoms("HH", positions=[[0.05, -0.2, 0], [1, 0.1, 0]])
    excited_atoms = Atoms("HH", positions=[[0.11, 0.3, 0], [1.4, 0.2, 0.16]])
    ground_angstrom = atoms.positions.copy()
    excited_angstrom = excited_atoms.positions.copy()
    excitation_array = excited_angstrom.copy()
    field = [0.001, -0.002, 0.003]
    calc = GxTB(efield=field)
    coordinates = []

    def record(numbers, ground, excited, **kwargs):
        np.testing.assert_array_equal(kwargs["efield"], field)
        coordinates.append((ground.copy(), excited.copy()))
        return {}

    def optimize(numbers, ground, **kwargs):
        np.testing.assert_array_equal(kwargs["efield"], field)
        np.testing.assert_array_equal(ground, ground_angstrom / Bohr)
        return {"positions": excited_angstrom.copy()}

    def anharmonic(numbers, ground, **kwargs):
        np.testing.assert_array_equal(kwargs["efield"], field)
        np.testing.assert_array_equal(ground, ground_angstrom / Bohr)
        return {}

    monkeypatch.setattr(gxtb_native, "anharmonic_intensities", anharmonic)
    monkeypatch.setattr(gxtb_native, "franck_condon", record)
    monkeypatch.setattr(gxtb_native, "optimize_excited_state", optimize)
    calc.get_anharmonic_intensities(atoms=atoms)
    optimized = calc.get_optimized_excited_state(atoms=atoms)["positions"]
    for excited in (excited_atoms, excitation_array, optimized):
        calc.get_franck_condon(excited, atoms=atoms)
    assert len(coordinates) == 3
    for ground, excited in coordinates:
        np.testing.assert_array_equal(ground, ground_angstrom / Bohr)
        np.testing.assert_array_equal(excited, excited_angstrom / Bohr)
    np.testing.assert_array_equal(atoms.positions, ground_angstrom)
    np.testing.assert_array_equal(excited_atoms.positions, excited_angstrom)
    np.testing.assert_array_equal(excitation_array, excited_angstrom)
    np.testing.assert_array_equal(optimized, excited_angstrom)


def test_set_updates_the_electronic_state_and_invalidates_only_changed_results(water_atoms):
    atoms = water_atoms.copy()
    atoms.calc = calc = GxTB()
    neutral = atoms.get_potential_energy()
    neutral_charges = atoms.get_charges()
    assert calc.set(charge=0) == {}
    assert calc.results["energy"] == neutral

    assert calc.set(charge=1, uhf=1) == {"charge": 1, "uhf": 1}
    assert calc.parameters["charge"] == calc.charge == 1
    assert calc.results == {} and calc.energy_breakdown is None
    charged = atoms.get_potential_energy()
    charged_charges = atoms.get_charges()
    reference = atoms.copy()
    reference.calc = GxTB(charge=1, uhf=1)
    assert charged == pytest.approx(reference.get_potential_energy(), abs=1e-9)
    assert abs(charged - neutral) > 1e-3
    np.testing.assert_allclose(charged_charges, reference.get_charges(), atol=1e-10)
    assert np.sum(charged_charges - neutral_charges) == pytest.approx(1.0, abs=1e-8)

    with pytest.raises(ValueError, match="exceeds"):
        calc.set(charge=0, excited_state=2, td_states=1)
    assert calc.charge == 1 and calc.results["energy"] == charged
    calc.charge = 0
    assert calc.parameters["charge"] == 0 and calc.results == {}


def test_vibrational_spectra_propagate_solver_controls_and_report_actual_residuals(water_atoms):
    inputs = (water_atoms.numbers, water_atoms.positions / Bohr)
    for ir, raman in ((False, False), (True, False)):
        calc = GxTB(response_max_iterations=1)
        with pytest.warns(UserWarning) as reported:
            native = gxtb_native.vibrational_spectra(*inputs, ir=ir, raman=raman, response_max_iterations=1)
        assert any("cpscf" in str(w.message) for w in reported)
        with pytest.warns(UserWarning):
            measured = calc.get_vibrational_spectra(water_atoms, ir=ir, raman=raman)
        assert measured["converged"] is False and native["converged"] is False
        assert measured["max_residual"] == pytest.approx(native["max_residual"], rel=1e-10)
        assert measured["max_residual"] > 1e-6
        for key in ("hessian", "apt", "dalpha_dr"):
            if native[key] is not None:
                factors = {"hessian": Hartree / Bohr**2, "apt": 1.0, "dalpha_dr": Bohr**2}
                np.testing.assert_allclose(measured[key], np.asarray(native[key]) * factors[key], atol=1e-9, rtol=1e-9)

    # The cubic Raman assembly requires accepted response columns.
    with pytest.raises(ValueError, match="UNCONVERGED response"):
        gxtb_native.vibrational_spectra(*inputs, ir=False, raman=True, response_max_iterations=1)
    with pytest.raises(ValueError, match="UNCONVERGED response"):
        GxTB(response_max_iterations=1).get_vibrational_spectra(water_atoms, ir=False, raman=True)

    calc = GxTB(response_max_iterations=1)
    with pytest.warns(UserWarning) as notices:
        normal = calc.get_vibrational_spectra(water_atoms, ir=True, raman=True, response_max_iterations=500)
    assert any("reused from the Hessian" in str(w.message) for w in notices)
    assert not any("did NOT converge" in str(w.message) for w in notices)
    assert normal["converged"] and normal["max_residual"] <= 1e-6
    with pytest.raises(ValueError, match="accept_residual"):
        calc.get_vibrational_spectra(water_atoms, response_tolerance=1e-4, response_accept_residual=1e-8)
