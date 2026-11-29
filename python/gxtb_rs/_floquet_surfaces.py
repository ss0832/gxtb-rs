# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# Equations, conventions and primary sources are listed in docs/floquet-validation.md.
"""Frozen-Fock quasienergy surfaces, nuclear curvature, and Raman response gradients."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import gxtb_rs
from ._native_floquet import floquet_geometry
from ._paramdir import parameter_argument


def _surface_direction(
    numbers: ArrayLike,
    positions: ArrayLike,
    pattern: ArrayLike,
    omega: float,
    field: float,
    polarization: ArrayLike,
    orbital: int | None,
    **kwargs: Any,
) -> dict[str, Any]:
    if orbital is not None and (
        not isinstance(orbital, (int, np.integer)) or orbital < 0
    ):
        raise ValueError("orbital must be a nonnegative occupied branch index")
    return dict(
        gxtb_rs.floquet_surface_direction(
            np.ascontiguousarray(numbers, dtype=np.int64),
            np.ascontiguousarray(positions, dtype=float),
            np.asarray(pattern, dtype=float).tolist(),
            omega,
            field,
            np.asarray(polarization, dtype=float).tolist(),
            orbital=orbital,
            params=parameter_argument(kwargs.pop("params", None)),
            **kwargs,
        )
    )


def _scalar_hessian(
    numbers: ArrayLike,
    positions: ArrayLike,
    omega: float,
    field: float,
    polarization: ArrayLike,
    orbital: int | None,
    **kwargs: Any,
) -> dict[str, Any]:
    coords = np.asarray(positions, dtype=float)
    if (
        coords.ndim != 2
        or coords.shape[1] != 3
        or not len(coords)
        or not np.isfinite(coords).all()
    ):
        raise ValueError("expected finite atomic coordinates of shape (atoms, 3)")

    def evaluate(direction: np.ndarray) -> dict[str, Any]:
        return _surface_direction(
            numbers, coords, direction, omega, field, polarization, orbital, **kwargs
        )

    axes = np.eye(coords.size).reshape(coords.size, *coords.shape)
    direct = [evaluate(axis) for axis in axes]
    diagonal = np.asarray([v["curvature"] for v in direct])
    hessian = np.diag(diagonal)
    warnings = [w for v in direct for w in v["warnings"]]
    for i in range(coords.size):
        for j in range(i):
            mixed = evaluate(axes[i] + axes[j])
            hessian[i, j] = hessian[j, i] = 0.5 * (
                mixed["curvature"] - diagonal[i] - diagonal[j]
            )
            warnings.extend(mixed["warnings"])
    return {
        "quasienergies": np.asarray(direct[0]["quasienergies"]),
        "energy": direct[0]["energy"],
        "gradient": np.asarray([v["gradient"] for v in direct]),
        "hessian": hessian,
        "warnings": list(dict.fromkeys(warnings)),
        "converged": True,
    }


def floquet_hessian(
    numbers: ArrayLike,
    positions: ArrayLike,
    omega: float,
    field: float,
    polarization: ArrayLike = (0.0, 0.0, 1.0),
    **kwargs: Any,
) -> dict[str, Any]:
    """Assemble every Cartesian Hessian element from analytic nuclear-direction curvatures.

    The response includes orbital-resolved quasienergy Hessians and the
    ground-state-anchored frozen-field surface. Coordinates are in bohr.
    Off-diagonal entries follow H_ij=(H[e_i+e_j]-H[e_i]-H[e_j])/2.
    """
    coords = np.asarray(positions, dtype=float)
    if (
        coords.ndim != 2
        or not len(coords)
        or coords.shape[1] != 3
        or not np.isfinite(coords).all()
    ):
        raise ValueError("expected finite atomic coordinates of shape (atoms, 3)")
    axes = np.eye(coords.size).reshape(coords.size, *coords.shape)

    def evaluate(pattern: np.ndarray) -> dict[str, Any]:
        return floquet_geometry(
            numbers, coords, pattern, omega, field, polarization, **kwargs
        )

    direct = [evaluate(axis) for axis in axes]
    warnings = list(dict.fromkeys(w for r in direct for w in r["warnings"]))
    qgrad = np.stack([r["quasienergy_gradient"] for r in direct]).T
    hess = np.zeros((len(qgrad), len(axes), len(axes)))
    surface = np.zeros((len(axes), len(axes)))
    for i, r in enumerate(direct):
        hess[:, i, i] = r["quasienergy_curvature"]
        surface[i, i] = r["frozen_surface_curvature"]
    for i in range(len(axes)):
        for j in range(i):
            mixed = evaluate(axes[i] + axes[j])
            warnings.extend(w for w in mixed["warnings"] if w not in warnings)
            hess[:, i, j] = hess[:, j, i] = (
                mixed["quasienergy_curvature"] - hess[:, i, i] - hess[:, j, j]
            ) / 2
            surface[i, j] = surface[j, i] = (
                mixed["frozen_surface_curvature"] - surface[i, i] - surface[j, j]
            ) / 2
    return {
        "converged": True,
        "warnings": warnings,
        "quasienergies": direct[0]["quasienergies"],
        "quasienergy_gradient": qgrad,
        "quasienergy_hessian": hess,
        "frozen_surface_hessian": surface,
        "frozen_surface_energy": direct[0]["frozen_surface_energy"],
        "frozen_surface_gradient": np.asarray(
            [r["frozen_surface_gradient"] for r in direct]
        ),
        "alpha_gradient": np.stack([r["alpha_gradient"] for r in direct]),
        "beta_shg_gradient": np.stack([r["beta_shg_gradient"] for r in direct]),
        "gamma_thg_gradient": np.stack([r["gamma_thg_gradient"] for r in direct]),
    }


def floquet_path(
    numbers: ArrayLike,
    geometries: ArrayLike,
    tangents: ArrayLike,
    omega: float,
    field: float,
    polarization: ArrayLike = (0.0, 0.0, 1.0),
    *,
    surface: str = "frozen_total",
    orbital: int | None = None,
    minimum_overlap: float = 0.8,
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate an overlap-tracked surface along supplied geometries and local Cartesian directions.

    Tangents are dR/ds. Curvature is t.T@H@t along the local straight path.
    A curved path also has a gradient dot d²R/ds² contribution. Orbital indices
    and unwrapped quasienergies are relative to the first molecular image.
    """
    from ._floquet_optimization import floquet_branch_overlap
    from ._native_floquet import floquet_scc

    coords = np.asarray(geometries, dtype=float)
    dirs = np.asarray(tangents, dtype=float)
    if (
        coords.ndim != 3
        or coords.shape != dirs.shape
        or coords.shape[2] != 3
        or not len(coords)
    ):
        raise ValueError(
            "geometries and tangents must share a nonempty (points, atoms, 3) shape"
        )
    if (
        not 0 < minimum_overlap <= 1
        or surface not in {"frozen_total", "scc_total", "orbital"}
        or (surface == "orbital") != (orbital is not None)
    ):
        raise ValueError("choose a valid surface, orbital and minimum overlap")
    scc = surface == "scc_total"
    kwargs.setdefault("ramp_steps", 4 if scc else 6)
    if scc:
        kwargs.setdefault("kernel", "full_complex")
        kwargs.setdefault("cutoff", 3)
        kwargs.setdefault("harmonic_order", 0)
    tracking = {
        k: v for k, v in kwargs.items() if k not in {"harmonic_order", "rt_steps"}
    }
    geometry_options = {k: v for k, v in kwargs.items() if k != "phase"}
    points = []
    energies = []
    first = []
    second = []
    order = np.empty(0, dtype=int)
    zones = np.empty(0, dtype=int)
    for i, (r, d) in enumerate(zip(coords, dirs)):
        overlap = 1.0
        if i:
            match = floquet_branch_overlap(
                numbers, coords[i - 1], r, omega, field, polarization, **tracking
            )
            overlap = match["minimum_subspace_overlap"]
            if overlap < minimum_overlap or (
                orbital is not None
                and match["overlaps"][order[orbital]] < minimum_overlap
            ):
                raise ValueError(
                    f"Floquet path loses the selected branch between images {i - 1} and {i}"
                )
            zones = zones + match["photon_shifts"][order]
            order = match["indices"][order]
        local_orbital = int(order[orbital]) if i and orbital is not None else orbital
        if scc:
            point = floquet_scc(
                numbers, r, omega, field, polarization, nuclear_hessian=True, **kwargs
            )
        else:
            point = _surface_direction(
                numbers,
                r,
                d,
                omega,
                field,
                polarization,
                local_orbital,
                **geometry_options,
            )
        q = np.asarray(point["quasienergies"])
        if i == 0:
            order = np.arange(len(q))
            zones = np.zeros(len(q), dtype=int)
        q = q[order] + zones * omega
        point.update(
            unwrapped_quasienergies=q,
            orbital_indices=order.copy(),
            photon_shifts=zones.copy(),
            minimum_subspace_overlap=overlap,
        )
        if orbital is not None:
            energies.append(q[orbital])
            first.append(point["gradient"])
            second.append(point["curvature"])
        elif scc:
            energies.append(point["total_quasienergy"] + 2 * omega * zones.sum())
            first.append(np.sum(d * point["nuclear_gradient"]))
            second.append(d.ravel() @ point["nuclear_hessian"] @ d.ravel())
        else:
            energies.append(point["energy"] + 2 * omega * zones.sum())
            first.append(point["gradient"])
            second.append(point["curvature"])
            point["frozen_surface_energy"] = point["energy"]
            point["frozen_surface_gradient"] = point["gradient"]
            point["frozen_surface_curvature"] = point["curvature"]
        points.append(point)
    return {
        "converged": all(p["converged"] for p in points),
        "warnings": list(dict.fromkeys(w for p in points for w in p["warnings"])),
        "surface": surface,
        "energy": np.array(energies),
        "tangent_gradient": np.array(first),
        "tangent_curvature": np.array(second),
        "points": points,
    }
