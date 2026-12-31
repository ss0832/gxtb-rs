# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Project native result fields into the public ASE unit system."""

from functools import wraps
from numbers import Number

import numpy as np


def _scale(value, factor):
    if isinstance(value, (Number, np.ndarray)):
        return value * factor
    if isinstance(value, (list, tuple)):
        return type(value)(_scale(item, factor) for item in value)
    return value


def _factor(energy_power, length_power):
    from .gxtb_ase import Bohr, Hartree

    return Hartree**energy_power * Bohr**length_power


_ENTROPY = (1, 0, "eV/K")
_RECIPROCAL_LENGTH = (0, -1, "angstrom^-1")
_DOS = (-1, 0, "states/eV")
_SOFTNESS = (-1, 0, "eV^-1")
_ENERGY = (1, 0, "eV")
_LENGTH = (0, 1, "angstrom")
_AREA = (0, 2, "angstrom^2")
_VOLUME = (0, 3, "angstrom^3")
_GRADIENT = (1, -1, "eV/angstrom")
_HESSIAN = (1, -2, "eV/angstrom^2")
_STRESS = (1, -3, "eV/angstrom^3")
_QUARTIC = (1, -4, "eV/angstrom^4")
_DIPOLE = (0, 1, "e angstrom")
_BETA = (-2, 3, "e^3 angstrom^3/eV^2")
_GAMMA = (-3, 4, "e^4 angstrom^4/eV^3")
_BETA_GRADIENT = (-2, 2, "e^3 angstrom^2/eV^2")
_GAMMA_GRADIENT = (-3, 3, "e^4 angstrom^3/eV^3")
_FIELD = (1, -1, "eV/(e angstrom)")
_POLARIZATION = (0, -2, "e/angstrom^2")

# Published names that explicitly carry the native unit are renamed on the
# ASE surface. A field already supplied in the target unit takes precedence.
_SUFFIXES = (
    ("_eh_per_bohr2", "_ev_per_angstrom2", _HESSIAN),
    ("_eh_per_bohr", "_ev_per_angstrom", _GRADIENT),
    ("_e2_bohr2", "_e2_angstrom2", (0, 2, "e^2 angstrom^2")),
    ("_e_bohr", "_e_angstrom", _DIPOLE),
    ("_hartree", "_ev", _ENERGY),
    ("_bohr_minus2", "_angstrom_minus2", (0, -2, "angstrom^-2")),
    ("_bohr3", "_angstrom3", _VOLUME),
    ("_bohr2", "_angstrom2", _AREA),
    ("_bohr", "_angstrom", _LENGTH),
)


def _convert_report(value, fields, explicit_suffixes, indexed_energies=(), groups=()):
    if isinstance(value, (list, tuple)):
        return type(value)(_convert_report(item, fields, explicit_suffixes, indexed_energies, groups) for item in value)
    if not isinstance(value, dict):
        return value

    output = type(value)(value)
    units = {}
    for key, original in value.items():
        item = _convert_report(original, fields, explicit_suffixes, indexed_energies, groups)
        target = key
        dimension = fields.get(key)
        if explicit_suffixes:
            for old, new, suffix_dimension in _SUFFIXES:
                if key.endswith(old):
                    target = key.removesuffix(old) + new
                    dimension = suffix_dimension
                    break
        if target != key:
            del output[key]
            if target in value:
                continue
        if key in groups and isinstance(item, dict):
            # Numbers of one dimension by name, like the terms of an energy.
            energy_power, length_power, label = dimension
            power = _factor(energy_power, length_power)
            item = type(item)((name, _scale(part, power)) for name, part in item.items())
            units[target] = label
        elif dimension is not None and not isinstance(item, dict) and item is not None:
            energy_power, length_power, label = dimension
            item = _scale(item, _factor(energy_power, length_power))
            units[target] = label
        if key in indexed_energies and original is not None:
            index, energy = original
            item = type(original)((index, energy * _factor(1, 0)))
            units[target] = "(index, eV)"
        output[target] = item

    residual_units = value.get("response_residual_units")
    if residual_units in ("Eh", "Eh^1/2") and value.get("max_residual") is not None:
        exponent = 1 if residual_units == "Eh" else 0.5
        output["max_residual"] = _scale(value["max_residual"], _factor(exponent, 0))
        label = residual_units.replace("Eh", "eV")
        output["response_residual_units"] = label
        units["max_residual"] = label

    if value.get("units") == "atomic units of magnetic moment per bohr^3" and "magnetization" in units:
        output["units"] = units["magnetization"]
    if units:
        for key, label in units.items():
            if key + "_units" in output:
                output[key + "_units"] = label
        output["ase_units"] = units
    return output


def ase_result(*dimensions, suffixes=False, indexed_energies=(), groups=()):
    """Convert the specified output fields while retaining native report data types.

    ``groups`` names the converted fields that hold numbers by name instead of
    a number or an array. A nested report is not one: its own fields are
    converted by their names.
    """
    fields = {
        field: dimension
        for dimension, names in dimensions
        for field in names.split()
    }

    def decorate(method):
        @wraps(method)
        def wrapped(*args, **kwargs):
            return _convert_report(method(*args, **kwargs), fields, suffixes, indexed_energies, groups)

        return wrapped

    return decorate



def multipole_result(report, derivative=False):
    """Convert a charge moment or its Cartesian nuclear derivative."""
    power = report["order"] - int(derivative)
    label = "e" if power == 0 else f"e angstrom^{power}"
    moment = (0, power, label)
    fields = {"origin": _LENGTH}
    names = ("derivatives",) if derivative else ("tensor", "nuclear", "electronic", "symmetry_deviation")
    fields.update(dict.fromkeys(names, moment))
    return _convert_report(report, fields, False)
