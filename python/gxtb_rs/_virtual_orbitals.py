# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Ionic attachment and self-consistent response in augmented Gaussian bases."""

import numpy as np

from . import gxtb_rs
from ._paramdir import parameter_argument


def ionic_virtual_orbitals(numbers, positions, *, params=None, **kwargs):
    """Compute ionic-core states at fixed nuclear positions in bohr.

    The returned AO coefficients reconstruct the attachment spin orbitals in
    the reported basis. Energies use hartree. See docs/ionic-virtual-orbitals.md.
    """
    return _calculate(gxtb_rs.ionic_virtual_orbitals, numbers, positions, params, kwargs)


def _calculate(function, numbers, positions, params, kwargs):
    return function(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
        params=parameter_argument(params),
        **kwargs,
    )


def ionic_parent_excitations(numbers, positions, *, n_states=5, params=None, **kwargs):
    """Compute absorption from the parent determinant into the relaxed ionic channel."""
    return _calculate(
        gxtb_rs.ionic_parent_excitations, numbers, positions, params, dict(n_states=n_states, **kwargs)
    )


def ionic_attachment_excitations(numbers, positions, *, n_states=5, params=None, **kwargs):
    """Compute absorption from the lowest bound frozen attachment manifold."""
    return _calculate(
        gxtb_rs.ionic_attachment_excitations, numbers, positions, params, dict(n_states=n_states, **kwargs)
    )


def ionic_energy_gradient(numbers, positions, *, params=None, **kwargs):
    """Analytic frozen-ion attachment energy gradients in hartree per bohr."""
    return _calculate(gxtb_rs.ionic_energy_gradient, numbers, positions, params, kwargs)


def ionic_energy_hessian(numbers, positions, *, params=None, **kwargs):
    """Analytic frozen-ion Cartesian energy Hessians in hartree per bohr squared."""
    return _calculate(gxtb_rs.ionic_energy_hessian, numbers, positions, params, kwargs)


def extended_excitations(numbers, positions, *, n_states=8, method="rpa", params=None, **kwargs):
    """Solve augmented-space absorption in atomic units using TDA or full RPA."""
    return _calculate(
        gxtb_rs.extended_excitations,
        numbers,
        positions,
        params,
        dict(n_states=n_states, method=method, **kwargs),
    )


def extended_energy_gradient(numbers, positions, *, root=None, method="rpa", params=None, **kwargs):
    """Analytic augmented-space gradients in hartree per bohr."""
    return _calculate(
        gxtb_rs.extended_energy_gradient,
        numbers,
        positions,
        params,
        dict(root=root, method=method, **kwargs),
    )


def extended_energy_hessian(numbers, positions, *, root=None, method="rpa", params=None, **kwargs):
    """Analytic augmented-space Hessians in hartree per bohr squared."""
    return _calculate(
        gxtb_rs.extended_energy_hessian,
        numbers,
        positions,
        params,
        dict(root=root, method=method, **kwargs),
    )


def ionic_spin_orbit_excitations(numbers, positions, *, n_multiplets=8, params=None, **kwargs):
    """Compute frozen-ion spin-orbit absorption for Fr, Ra⁺ or Lr¹⁶⁺."""
    return _calculate(
        gxtb_rs.ionic_spin_orbit_excitations,
        numbers,
        positions,
        params,
        dict(n_multiplets=n_multiplets, **kwargs),
    )


def ionic_two_component_excitations(numbers, positions, *, n_levels=6, params=None, **kwargs):
    """Compute two-component attachment levels of a molecule with Fr, Ra or Lr cores.

    The parent must be a doublet whose ion is a closed-shell singlet. Levels
    come in Kramers pairs; ``lines`` gives absorption from the lowest level
    into ``n_levels`` complete final levels. Energies use hartree.
    """
    return _calculate(
        gxtb_rs.ionic_two_component_excitations,
        numbers,
        positions,
        params,
        dict(n_levels=n_levels, **kwargs),
    )


def ionic_mcd_curie(
    numbers, positions, *, n_multiplets=8, temperature_kelvin=300.0, params=None, **kwargs
):
    """Calculate the Faraday C population contribution for Fr, Ra⁺, or Lr¹⁶⁺."""
    return _calculate(
        gxtb_rs.ionic_mcd_curie,
        numbers,
        positions,
        params,
        dict(n_multiplets=n_multiplets, temperature_kelvin=temperature_kelvin, **kwargs),
    )
