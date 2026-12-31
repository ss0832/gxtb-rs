"""Every quantity with a dimension leaves the ASE calculator in the units of ASE.

The getters name the fields that they convert. A field can hold a number, an
array, a list of rows or a group of numbers by name, and each of these forms
has to be converted; a group used to be handed on in atomic units beside
converted numbers.
"""

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from gxtb_rs import _ase_units, gxtb_native  # noqa: E402
from gxtb_rs.gxtb_ase import Bohr, GxTB, Hartree  # noqa: E402


@_ase_units.ase_result(
    (_ase_units._ENERGY, "energy terms"), (_ase_units._GRADIENT, "gradient"), groups=("terms",)
)
def _report():
    return {
        "energy": 2.0,
        "terms": {"a": 3.0, "b": np.array([1.0, 2.0]), "none": None},
        "state": {"gradient": {"gradient": 5.0, "norm": 6.0, "energy": 1.0}},
        "rows": [{"energy": 1.0, "count": 4}, {"energy": None, "count": 5}],
        "gradient": [[1.0, 0.0], [0.0, 2.0]],
        "count": 7,
    }


def test_numbers_groups_rows_and_lists_are_converted_once():
    result = _report()
    slope = Hartree / Bohr
    assert result["energy"] == 2.0 * Hartree
    assert result["terms"]["a"] == 3.0 * Hartree
    np.testing.assert_array_equal(result["terms"]["b"], np.array([1.0, 2.0]) * Hartree)
    # A report inside a report is not a group, whatever its name.
    nested = result["state"]["gradient"]
    assert (nested["gradient"], nested["norm"], nested["energy"]) == (5.0 * slope, 6.0, Hartree)
    assert result["terms"]["none"] is None
    assert [row["energy"] for row in result["rows"]] == [Hartree, None]
    assert [row["count"] for row in result["rows"]] == [4, 5]
    assert result["gradient"] == [[slope, 0.0], [0.0, 2.0 * slope]]
    assert result["count"] == 7
    assert result["ase_units"] == {
        "energy": "eV", "terms": "eV", "gradient": "eV/angstrom",
    }


def _arguments(atoms):
    return atoms.get_atomic_numbers(), atoms.get_positions() / Bohr


def test_groups_of_energies_of_the_getters_are_in_ev():
    water = ase.Atoms("OH2", [[0.0, 0.0, 0.0], [0.0, 0.76, 0.59], [0.0, -0.76, 0.59]])
    field = (0.0, 0.01, 0.02)
    calculator = GxTB()
    cases = [
        (
            calculator.get_magnetic_field_state(field, atoms=water),
            gxtb_native.magnetic_field(*_arguments(water), field),
            "charge_terms", "total",
        ),
        (
            calculator.get_magnetic_field_gradient(field, atoms=water),
            gxtb_native.magnetic_field_gradient(*_arguments(water), field),
            "energy_breakdown", "energy",
        ),
        (
            calculator.get_electronic_structure(atoms=water),
            gxtb_native.electronic_structure(*_arguments(water)),
            "orbital_energies", None,
        ),
        (
            calculator.get_electronic_structure(atoms=water),
            gxtb_native.electronic_structure(*_arguments(water)),
            "fermi_level", None,
        ),
    ]
    for converted, native, group, number in cases:
        numbers = {name: part for name, part in native[group].items() if part is not None}
        assert any(np.any(np.asarray(part, dtype=float)) for part in numbers.values()), group
        for name, part in numbers.items():
            np.testing.assert_allclose(
                converted[group][name], np.asarray(part) * Hartree, rtol=1e-12, err_msg=f"{group} {name}"
            )
        if number is not None:
            assert converted[number] == native[number] * Hartree
        assert converted["ase_units"][group] == "eV"
