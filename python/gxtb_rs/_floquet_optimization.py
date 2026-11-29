# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# Equations, conventions and primary sources are listed in docs/floquet-validation.md.
"""Analytic molecular Floquet surfaces and overlap-tracked geometry optimization in atomic units."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import gxtb_rs
from ._floquet_surfaces import _scalar_hessian
from ._native_floquet import floquet_scc
from ._paramdir import parameter_argument


def floquet_branch_overlap(
    numbers: ArrayLike,
    previous_positions: ArrayLike,
    positions: ArrayLike,
    omega: float,
    field: float,
    polarization: ArrayLike = (0.0, 0.0, 1.0),
    **kwargs: Any,
) -> dict[str, Any]:
    """Match occupied modes with exact cross-geometry AO overlaps and all photon-replica shifts."""
    result: dict[str, Any] = dict(
        gxtb_rs.floquet_branch_overlap(
            np.ascontiguousarray(numbers, dtype=np.int64),
            np.ascontiguousarray(previous_positions, dtype=float),
            np.ascontiguousarray(positions, dtype=float),
            omega,
            field,
            np.asarray(polarization, dtype=float).tolist(),
            params=parameter_argument(kwargs.pop("params", None)),
            **kwargs,
        )
    )
    for key in ("indices", "photon_shifts", "overlaps", "quasienergies"):
        result[key] = np.asarray(result[key])
    return result


def _select(
    result: dict[str, Any],
    surface: str,
    orbital: int | None,
    order: np.ndarray,
    zones: np.ndarray,
    omega: float,
) -> dict[str, Any]:
    q = result["quasienergies"][order] + zones * omega
    if surface == "scc_total" and orbital is None:
        energy = result["total_quasienergy"] + 2 * omega * zones.sum()
        grad = result["nuclear_gradient"]
        hess = result["nuclear_hessian"]
    elif surface == "frozen_total" and orbital is None:
        energy = result["energy"] + 2 * omega * zones.sum()
        grad = result["gradient"]
        hess = result["hessian"]
    elif surface == "orbital" and orbital is not None and 0 <= orbital < len(q):
        energy = q[orbital]
        grad = result["gradient"]
        hess = result["hessian"]
    else:
        raise ValueError(
            "choose frozen_total or scc_total without an orbital, or orbital with a valid occupied branch index"
        )
    return {
        "surface": surface,
        "orbital": orbital,
        "energy": float(energy),
        "forces": -grad.reshape(-1, 3),
        "gradient": grad.reshape(-1, 3),
        "hessian": hess,
        "quasienergies": q,
        "orbital_indices": order.copy(),
        "photon_shifts": zones.copy(),
        "warnings": result["warnings"],
        "kernel": result.get("kernel"),
        "nuclear_response_residual": result.get("nuclear_response_residual"),
        "nuclear_response_nullity": result.get("nuclear_response_nullity"),
        "converged": result["converged"],
    }


def _evaluate(
    numbers: ArrayLike,
    positions: ArrayLike,
    omega: float,
    field: float,
    polarization: ArrayLike,
    surface: str,
    orbital: int | None,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    if surface not in {"orbital", "frozen_total", "scc_total"} or (
        surface == "orbital"
    ) != (orbital is not None):
        raise ValueError(
            "choose frozen_total or scc_total without an orbital, or supply an occupied orbital index"
        )
    if surface == "scc_total":
        kwargs = {"harmonic_order": 0, **kwargs}
        return floquet_scc(
            numbers,
            positions,
            omega,
            field,
            polarization,
            nuclear_hessian=True,
            **kwargs,
        )
    frozen_options = dict(kwargs)
    phase = frozen_options.pop("phase", 0.0)
    if not np.isfinite(phase):
        raise ValueError("phase must be finite")
    return _scalar_hessian(
        numbers, positions, omega, field, polarization, orbital, **frozen_options
    )


def floquet_surface(
    numbers: ArrayLike,
    positions: ArrayLike,
    omega: float,
    field: float,
    polarization: ArrayLike = (0.0, 0.0, 1.0),
    *,
    surface: str = "frozen_total",
    orbital: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Return energy (Eh), forces (Eh/bohr) and the full analytic Hessian (Eh/bohr²)."""
    result = _evaluate(
        numbers, positions, omega, field, polarization, surface, orbital, kwargs
    )
    n = len(result["quasienergies"])
    return _select(
        result, surface, orbital, np.arange(n), np.zeros(n, dtype=int), omega
    )


def optimize_floquet(
    numbers: ArrayLike,
    positions: ArrayLike,
    omega: float,
    field: float,
    polarization: ArrayLike = (0.0, 0.0, 1.0),
    *,
    surface: str = "frozen_total",
    orbital: int | None = None,
    force_tolerance: float = 1e-4,
    max_displacement: float = 0.2,
    max_steps: int = 100,
    minimum_overlap: float = 0.8,
    free_coordinates: ArrayLike | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Minimize a frozen or self-consistent molecular surface with its analytic Hessian.

    Inputs and results use atomic units. The initial energy is unfolded from its field-free
    occupied determinant. Each accepted step uses the previous wavefunctions as its photon
    gauge reference. An orbital is selected by its initial occupied index. The returned
    history includes every accepted geometry, its energy, force norm, curvature and overlaps.
    """
    coords = np.array(positions, dtype=float, copy=True)
    if not (
        np.isfinite(force_tolerance)
        and force_tolerance > 0
        and np.isfinite(max_displacement)
        and max_displacement > 0
        and 0 < minimum_overlap <= 1
        and max_steps >= 0
    ):
        raise ValueError("invalid force, step, overlap or iteration controls")
    free = (
        np.ones_like(coords, dtype=bool)
        if free_coordinates is None
        else np.asarray(free_coordinates, dtype=bool)
    )
    if free.shape != coords.shape:
        raise ValueError("the Cartesian coordinate mask must match the geometry")
    if surface == "scc_total":
        kwargs.setdefault("kernel", "full_complex")
        kwargs.setdefault("cutoff", 3)
        kwargs.setdefault("ramp_steps", 4)
    else:
        kwargs.setdefault("ramp_steps", 6)
    tracking_options = {
        k: v for k, v in kwargs.items() if k not in {"harmonic_order", "rt_steps"}
    }
    data = floquet_surface(
        numbers,
        coords,
        omega,
        field,
        polarization,
        surface=surface,
        orbital=orbital,
        **kwargs,
    )
    order, zones = data["orbital_indices"], data["photon_shifts"]
    overlap = 1.0
    overlaps = np.ones(len(order))
    history: list[dict[str, Any]] = []
    reason = "iteration limit"
    for step in range(max_steps + 1):
        gradient = np.where(free, data["gradient"], 0.0)
        fmax = float(np.linalg.norm(gradient, axis=1).max())
        hessian = data["hessian"][np.ix_(free.ravel(), free.ravel())]
        eig, vec = np.linalg.eigh(hessian)
        lowest = float(eig[0]) if len(eig) else 0.0
        history.append(
            {
                "step": step,
                "positions": coords.copy(),
                "energy": data["energy"],
                "max_force": fmax,
                "lowest_curvature": lowest,
                "minimum_subspace_overlap": overlap,
                "orbital_overlaps": overlaps.copy(),
                "quasienergies": data["quasienergies"].copy(),
                "photon_shifts": zones.copy(),
                "orbital_indices": order.copy(),
            }
        )
        if fmax <= force_tolerance and lowest >= -1e-7:
            reason = "force and curvature tolerances"
            break
        if step == max_steps:
            break
        delta = np.zeros_like(coords)
        if fmax <= force_tolerance and lowest < -1e-7:
            delta[free] = vec[:, 0] * max_displacement
            if np.sum(delta * gradient) > 0:
                delta = -delta
        else:
            delta[free] = -vec @ (
                (vec.T @ gradient[free]) / np.maximum(np.abs(eig), 1e-4)
            )
        delta *= min(
            1.0,
            max_displacement / max(float(np.linalg.norm(delta, axis=1).max()), 1e-30),
        )
        last_rejection = "no decrease of the selected surface"
        for trial in range(15):
            direction = delta / (2.0**trial)
            candidate = coords + direction
            try:
                match = floquet_branch_overlap(
                    numbers,
                    coords,
                    candidate,
                    omega,
                    field,
                    polarization,
                    **tracking_options,
                )
                next_order = match["indices"][order]
                next_zones = zones + match["photon_shifts"][order]
                next_overlaps = match["overlaps"][order]
                next_overlap = float(match["minimum_subspace_overlap"])
                if next_overlap < minimum_overlap or (
                    orbital is not None and next_overlaps[orbital] < minimum_overlap
                ):
                    last_rejection = "geometry step lost the selected Floquet branch"
                    continue
                evaluated = _evaluate(
                    numbers,
                    candidate,
                    omega,
                    field,
                    polarization,
                    surface,
                    None if orbital is None else int(next_order[orbital]),
                    kwargs,
                )
                candidate_data = _select(
                    evaluated, surface, orbital, next_order, next_zones, omega
                )
            except ValueError as exc:
                # Continuation can fail at a degeneracy or a coarse nuclear step. Do not suppress unrelated errors.
                if not any(
                    word in str(exc)
                    for word in (
                        "occupation",
                        "degener",
                        "branch",
                        "resonant",
                        "cutoff",
                    )
                ):
                    raise
                last_rejection = str(exc)
                continue
            slope = float(np.sum(gradient * direction))
            if candidate_data["energy"] < data["energy"] + min(0.0, 1e-4 * slope):
                coords, data = candidate, candidate_data
                order, zones = next_order, next_zones
                overlap, overlaps = next_overlap, next_overlaps
                break
        else:
            reason = last_rejection
            break
    return {
        **data,
        "positions": coords,
        "history": history,
        "converged": reason == "force and curvature tolerances",
        "reason": reason,
        "steps": len(history) - 1,
    }
