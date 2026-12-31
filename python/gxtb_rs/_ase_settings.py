# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Shared physical settings for the ASE constructor, attributes, and set().

The parameter and cache contract follows ASE's Calculator.set and reset.
https://gitlab.com/ase/ase/-/blob/3.26.0/ase/calculators/calculator.py
"""

from __future__ import annotations

from . import gxtb_native


def _integers(values):
    return [int(value) for value in values]


def mesh(values):
    """Three positive integers, the divisions of a Gamma-centred k mesh.

    ASE also describes a mesh by a dictionary, a list of k points or a density,
    which can stand for a mesh shifted off Gamma. None of these is taken for
    the Gamma-centred mesh of the same size.
    """
    try:
        divisions = [int(value) for value in values]
        whole = all(value == n for value, n in zip(values, divisions))
    except (TypeError, ValueError):
        divisions, whole = [], False
    if len(divisions) != 3 or not whole or min(divisions) < 1:
        raise ValueError(
            f"kpts={values!r}: three positive integers (n1, n2, n3) are expected, the "
            "divisions of a Gamma-centred mesh. Shifted meshes (Monkhorst-Pack with even "
            "divisions) and lists of k points are not available"
        )
    return divisions


def _field(values):
    return [float(value) for value in values]


class Setting:
    """Expose an ASE parameter as an attribute while preserving change tracking."""

    def __init__(self, convert=None, *, optional=True):
        self.convert = convert
        self.optional = optional

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        return instance.parameters[self.name]

    def __set__(self, instance, value):
        instance.set(**{self.name: value})

    def normalize(self, value):
        if self.convert is None or (self.optional and value is None):
            return value
        return self.convert(value)


class StateIndex(Setting):
    def normalize(self, value):
        return None if value is None else gxtb_native._positive_index(value, self.name)


class CalculatorSettings:
    params = Setting()
    charge = Setting(int, optional=False)
    uhf = Setting(int, optional=False)
    efield = Setting(_field)
    kpts = Setting(mesh)
    phonon_replication = Setting(_integers, optional=False)
    born_replication = Setting(_integers, optional=False)
    dfpt_replication = Setting(_integers, optional=False)
    hessian_step_bohr = Setting(float, optional=False)
    hessian_method = Setting(str, optional=False)
    excited_state = StateIndex()
    td_method = Setting(str, optional=False)
    td_states = StateIndex()
    td_tolerance = Setting(float)
    scf_max_cycles = Setting(int)
    scf_energy_tol = Setting(float)
    scf_density_tol = Setting(float)
    scf_residual_tol = Setting(float)
    mixer = Setting(str)
    etemp = Setting(float)
    unrestricted = Setting(bool, optional=False)
    roks = Setting(bool, optional=False)
    stabilize = Setting(bool, optional=False)
    keep_degenerate_state = Setting(bool, optional=False)
    saddle_check = Setting(str)
    descend_saddle = Setting(bool, optional=False)
    solvent = Setting(str)
    solvent_params = Setting(str)
    cpcmx = Setting(str)
    cpcmx_mode = Setting(str)
    nn_model = Setting(str)
    response_max_iterations = Setting(int)
    response_tolerance = Setting(float)
    response_accept_residual = Setting(float)
    response_divergence_factor = Setting(float)
    response_min_denominator = Setting(float)
    response_preconditioner_floor = Setting(float)


SETTINGS = {name: entry for name, entry in vars(CalculatorSettings).items()
            if isinstance(entry, Setting)}


def normalize_changes(current, changes):
    unknown = sorted(changes.keys() - SETTINGS.keys())
    if unknown:
        raise TypeError(f"Unknown GxTB parameter(s): {unknown}")
    normalized = {name: SETTINGS[name].normalize(value) for name, value in changes.items()}
    merged = {**current, **normalized}
    state, roots = merged.get("excited_state"), merged.get("td_states")
    if state is not None and roots is not None and state > roots:
        raise ValueError(f"excited_state={state} exceeds td_states={roots}")
    if merged.get("cpcmx_mode") is not None and merged.get("cpcmx") is None:
        raise ValueError("cpcmx_mode requires cpcmx")
    solvent, solvent_params = merged.get("solvent"), merged.get("solvent_params")
    if merged.get("cpcmx") is not None and (solvent is not None or solvent_params is not None):
        raise ValueError("cpcmx= and alpb solvent=/solvent_params= select different solvation models")
    if solvent is not None and solvent_params is not None:
        raise ValueError("solvent= and solvent_params= are alternatives")
    return normalized
