# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Read an ASE report back in atomic units, for comparison with the native API.

Since 0.5.1 the ASE surface reports eV and angstrom and names the unit of every
converted field in ``ase_units``. The conversion here is computed from those
labels with ``ase.units`` and does not call the conversion code under test. A
wrong factor, a wrong label or a missing label therefore fails the comparison.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from ase.units import Hartree
from gxtb_rs.gxtb_ase import Bohr

#: Native name endings and the ASE endings that replace them.
_RENAMED = (
    ("_eh_per_bohr2", "_ev_per_angstrom2"),
    ("_eh_per_bohr", "_ev_per_angstrom"),
    ("_e2_bohr2", "_e2_angstrom2"),
    ("_e_bohr", "_e_angstrom"),
    ("_hartree", "_ev"),
    ("_bohr_minus2", "_angstrom_minus2"),
    ("_bohr3", "_angstrom3"),
    ("_bohr2", "_angstrom2"),
    ("_bohr", "_angstrom"),
)
_ATOMIC = {"eV": Hartree, "angstrom": Bohr, "e": 1.0, "states": 1.0, "K": 1.0}


def ase_unit(label: str) -> float:
    """Return the value of one atomic unit of the quantity in the labelled unit."""
    numerator, _, denominator = label.partition("/")
    factor = 1.0
    for part, sign in ((numerator, 1), (denominator, -1)):
        for name, power in re.findall(r"([A-Za-z]+)(?:\^(-?\d+))?", part):
            factor *= _ATOMIC[name] ** (sign * int(power or 1))
    return factor


def _divided(value: Any, scale: float) -> Any:
    if isinstance(value, dict):
        return {name: None if part is None else _divided(part, scale) for name, part in value.items()}
    if isinstance(value, (list, tuple)):
        return (np.asarray(value) / scale).tolist()
    return value / scale


def in_atomic_units(report: Any, native: Any) -> Any:
    """Return the fields of ``native`` as the ASE ``report`` gives them, in atomic units."""
    if isinstance(native, dict):
        labels = report.get("ase_units", {})
        fields = {}
        for key, reference in native.items():
            name = key
            if key not in report:
                name = next(
                    key.removesuffix(old) + new for old, new in _RENAMED if key.endswith(old)
                )
            value = in_atomic_units(report[name], reference)
            if name in labels and value is not None:
                value = _divided(value, ase_unit(labels[name]))
            fields[key] = value
        return fields
    if isinstance(native, (list, tuple)) and any(isinstance(item, dict) for item in native):
        assert len(report) == len(native)
        return [in_atomic_units(a, b) for a, b in zip(report, native, strict=True)]
    return report


def assert_reports_agree(actual: Any, expected: Any, rel: float = 1e-13) -> None:
    """Compare nested reports: numbers to ``rel``, everything else exactly."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert_reports_agree(actual[key], value, rel)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            assert_reports_agree(a, b, rel)
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, rtol=rel, atol=0)
    else:
        assert actual == expected
