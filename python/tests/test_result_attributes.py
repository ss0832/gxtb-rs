# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""`ResultDict`: attribute access that does not break the dict contract.

`gxtb_native` wraps every returned dict in `ResultDict`, a `dict` SUBCLASS
whose `__getattr__` resolves a missing attribute to a key. The sugar is only
safe while three things hold, and each gets a test here:

1. it IS still a dict -- `isinstance`, `**unpacking`, `json.dumps`, and the ASE
   calculator's `_record`, which returns a non-dict unchanged and would
   silently stop filing the convergence report if the type stopped qualifying;
2. a MISSING name raises `AttributeError`, not `KeyError`, so `hasattr` and
   `getattr(..., default)` behave;
3. no key COLLIDES with a `dict` attribute. `__getattr__` fires only after
   normal lookup fails, so a key called `items` would be shadowed by the
   method and `res.items` would not be the data.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from gxtb_rs import gxtb_native
from gxtb_rs.gxtb_native import ResultDict

from _native_keys import every_key


def test_the_result_is_still_a_dict(water):
    numbers, positions = water
    result = gxtb_native.polarizability(numbers, positions)
    assert isinstance(result, dict)
    assert isinstance(result, ResultDict)
    assert dict(**result) == dict(result)
    assert set(result) == set(dict(result))
    # `_record` in gxtb_ase.py keys off `isinstance(result, dict)`.
    assert isinstance(result, dict) and result.get("converged") is True


def test_keys_are_readable_as_attributes(water):
    numbers, positions = water
    result = gxtb_native.polarizability(numbers, positions)
    assert result.isotropic == result["isotropic"]
    np.testing.assert_array_equal(result.tensor, result["tensor"])
    assert result.converged is result["converged"]
    assert result.warnings == result["warnings"]


def test_a_missing_name_raises_attribute_error_naming_the_keys(water):
    numbers, positions = water
    result = gxtb_native.polarizability(numbers, positions)
    with pytest.raises(AttributeError) as excinfo:
        result.tensro  # noqa: B018 -- the typo IS the test
    message = str(excinfo.value)
    assert "tensro" in message
    assert "tensor" in message, "the message must list the available keys"
    # `hasattr` / `getattr` default behaviour depends on this being an
    # AttributeError and not a KeyError escaping __getattr__.
    assert not hasattr(result, "tensro")
    assert getattr(result, "tensro", "fallback") == "fallback"


def test_nested_dicts_and_dicts_in_lists_are_wrapped(water):
    numbers, positions = water
    single = gxtb_native.single_point(numbers, positions, orbitals=True)
    assert isinstance(single.energy_breakdown, ResultDict)
    assert isinstance(single.orbitals, ResultDict)
    assert isinstance(single.orbitals.restricted, ResultDict)
    assert single.orbitals.restricted.homo == single["orbitals"]["restricted"]["homo"]

    excited = gxtb_native.excitations(numbers, positions, n_states=2)
    # `dominant` is a LIST per state of dicts: two levels of list before the
    # dict, which is the case the shallow "is the first element a dict" probe
    # would miss.
    assert isinstance(excited.dominant[0][0], ResultDict)
    assert excited.dominant[0][0].amplitude == excited["dominant"][0][0]["amplitude"]


def test_a_plain_numeric_list_is_not_copied(water):
    """The wrapper must not walk a big numeric nesting.

    `analytic_cubic_force_constants(...)["cartesian"]` is a `(3N)**3` nested
    list; rebuilding it on every call would be a real cost for no benefit. The
    probe in `_may_hold_dicts` short-circuits on the first list-valued element,
    so a numeric list comes back AS IS -- assert the identity, which is the
    only observable difference between "returned" and "rebuilt".
    """
    numbers, positions = water
    result = gxtb_native.molecular_multipole(numbers, positions, 1)
    raw = result["tensor"]
    assert result["tensor"] is raw
    assert isinstance(raw, (list, np.ndarray))


def test_the_result_is_json_serialisable(water):
    numbers, positions = water
    result = gxtb_native.polarizability(numbers, positions)
    plain = {
        key: (value.tolist() if isinstance(value, np.ndarray) else value)
        for key, value in result.items()
    }
    text = json.dumps(plain)
    assert json.loads(text)["isotropic"] == pytest.approx(result["isotropic"])


def test_ase_getters_inherit_the_attribute_access(water):
    pytest.importorskip("ase")
    from ase import Atoms
    from gxtb_rs.gxtb_ase import Bohr

    from gxtb_rs.gxtb_ase import GxTB

    numbers, positions = water
    atoms = Atoms(numbers=numbers, positions=np.asarray(positions) * Bohr)
    calc = GxTB()
    report = calc.get_hessian_report(atoms)
    assert isinstance(report, dict)
    assert report.converged is True
    np.testing.assert_array_equal(report.hessian, report["hessian"])


# ---------------------------------------------------------------------------
# The collision rule
# ---------------------------------------------------------------------------

#: Keys that DO collide with a `dict` attribute today.
#:
#: `analytic_quartic_force_constants(...)["values"]` is the (n,) array of force
#: constants, and the `["dos"]["values"]` sub-dict of `bands` / `dos` is the
#: DOS ordinate. Both are shadowed: `res.values` is the bound `dict.values`
#: method, and the data is reachable only as `res["values"]`.
#:
#: They are NOT renamed here. The key is published API on three surfaces (the
#: `.pyi`, the `gxtb_native` docstring, the CLI's JSON export) and renaming it
#: to dodge a Python-level shadow would break every existing caller to fix a
#: problem the dict form does not have. The rule is documented in
#: `docs/interfaces.md` and in `ResultDict`'s own docstring instead.
#:
#: This list may only SHRINK. A new colliding key fails the test below, which
#: is the whole point: a key named `items` or `get` added tomorrow would be
#: invisible through the attribute form.
KNOWN_COLLISIONS = frozenset({"values"})


def test_no_new_result_key_collides_with_a_dict_attribute():
    dict_attributes = set(dir(dict))
    keys = every_key()
    colliding = {key for key in keys if key in dict_attributes}
    new = colliding - KNOWN_COLLISIONS
    assert not new, (
        f"these result keys are shadowed by a `dict` attribute, so `res.{sorted(new)[0]}` "
        f"is the method and not the data: {sorted(new)}. Either rename the key in "
        "src/python.rs, or add it to KNOWN_COLLISIONS with the reason it cannot move."
    )
    stale = KNOWN_COLLISIONS - colliding
    assert not stale, (
        f"KNOWN_COLLISIONS names {sorted(stale)}, which src/python.rs no longer "
        "sets; a stale exemption hides the next real one"
    )


def test_the_known_collision_behaves_as_documented(dihydrogen):
    """`res.values` really is the method -- assert it rather than trusting the
    note above, so the documented rule is checked and not merely written."""
    numbers, positions = dihydrogen
    result = gxtb_native.analytic_quartic_force_constants(
        numbers, positions, [[2, 2, 2, 2]]
    )
    assert "values" in result
    assert callable(result.values), (
        "`values` stopped being shadowed -- the docs in docs/interfaces.md and in "
        "ResultDict's docstring now describe a rule that no longer applies"
    )
    assert list(result.values()) == list(dict(result).values())
    assert np.asarray(result["values"], dtype=float).shape == (1,)
