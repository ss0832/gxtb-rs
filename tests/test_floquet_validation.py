# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# See docs/floquet-validation.md for the literature and the independent comparison protocols.
"""Independent-particle Floquet validation on a nonorthogonal pair and molecular water."""

from __future__ import annotations

import csv
import itertools
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/scripts"))
from validate_floquet import (
    Model,
    direction,
    floquet,
    perturbation,
    realtime,
    sudden_excitation,
)

WATER = ROOT / "validation/floquet/water.json"
POLARIZATION = [1.0, 2.0, 3.0]


def pair() -> Model:
    basis = np.array([[1.0, 0.27], [-0.04, 0.8]])
    h = np.diag([-0.55, 0.35])
    fields = np.array(
        [
            [[0.12, 0.7], [0.7, -0.25]],
            [[-0.2, 0.3], [0.3, 0.4]],
            [[0.0, -0.1], [-0.1, 0.3]],
        ]
    )
    return Model.from_ao(
        basis.T @ basis, basis.T @ h @ basis, basis.T @ fields @ basis, 2
    )


def test_two_level_sign_zero_field_and_basis_covariance() -> None:
    model = pair()
    omega = 0.17
    zero = floquet(model, omega, 0.0, [1, 0, 0])
    np.testing.assert_allclose(zero.quasienergies, [-0.55], atol=1e-14, rtol=0)
    np.testing.assert_allclose(zero.harmonics[1:], 0.0, atol=1e-14)
    response = perturbation(model, omega, [1.0, 0.0, 0.0])
    # Two electrons in the lower state. The observable is minus the field operator.
    gap = 0.9
    alpha = 4 * gap * 0.7**2 / (gap**2 - omega**2)
    np.testing.assert_allclose(2 * response[0, 0], alpha, atol=1e-13)
    field = 0.008
    driven = floquet(model, omega, field, POLARIZATION, cutoff=5)
    transform = np.array([[0.9, -0.3], [0.26, 1.1]])
    equivalent = Model.from_ao(
        transform.T @ model.overlap @ transform,
        transform.T @ model.fock @ transform,
        transform.T @ model.field_ao @ transform,
        2,
    )
    result = floquet(equivalent, omega, field, POLARIZATION, cutoff=5)
    np.testing.assert_allclose(
        result.quasienergies, driven.quasienergies, atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(result.harmonics, driven.harmonics, atol=5e-14, rtol=0)
    assert driven.residual < 1e-11


def test_floquet_zone_and_time_origin() -> None:
    model = pair()
    omega = 0.17
    result = floquet(model, omega, 0.019, POLARIZATION, cutoff=5)
    replica = floquet(model, omega, 0.019, POLARIZATION, cutoff=5, photon_center=-2)
    np.testing.assert_allclose(
        replica.quasienergies, result.quasienergies - 2 * omega, atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(replica.harmonics, result.harmonics, atol=2e-14, rtol=0)
    shift = 3 * omega
    translated = Model.from_ao(
        model.overlap, model.fock + shift * model.overlap, model.field_ao, 2
    )
    zone = floquet(translated, omega, 0.019, POLARIZATION, cutoff=5)
    np.testing.assert_allclose(
        zone.quasienergies, result.quasienergies + shift, atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(zone.harmonics, result.harmonics, atol=2e-14, rtol=0)
    phase = -0.78
    advanced = floquet(model, omega, 0.019, POLARIZATION, cutoff=5, phase=phase)
    phases = np.exp(1j * phase * np.arange(len(result.harmonics)))[:, None]
    np.testing.assert_allclose(
        advanced.harmonics, phases * result.harmonics, atol=5e-14, rtol=0
    )
    np.testing.assert_allclose(
        advanced.quasienergies, result.quasienergies, atol=2e-14, rtol=0
    )
    rt_energy, rt = realtime(model, omega, 0.019, POLARIZATION, phase=phase, steps=1536)
    np.testing.assert_allclose(rt_energy, advanced.quasienergies, atol=1e-9, rtol=0)
    np.testing.assert_allclose(rt, advanced.harmonics, atol=3e-8, rtol=0)


def test_water_cutoff_and_real_time_convergence(tmp_path: Path) -> None:
    model = Model.load(WATER)
    args = (model, 0.12, 0.005, POLARIZATION)
    cutoffs = [2, 3, 4, 5]
    solutions = [floquet(*args, cutoff=m) for m in cutoffs]
    for left, right in zip(solutions, solutions[1:]):
        assert right.residual < left.residual
        assert right.boundary_weight < left.boundary_weight
    target = solutions[-1]
    assert target.residual < 2e-12
    assert target.max_charge_error < 2e-11
    assert target.min_continuation_overlap > 0.99
    np.testing.assert_allclose(
        solutions[-2].harmonics, target.harmonics, atol=5e-11, rtol=0
    )
    np.testing.assert_allclose(
        solutions[-2].quasienergies, target.quasienergies, atol=5e-14, rtol=0
    )
    steps = [128, 256, 512, 1024]
    results = [realtime(*args, steps=n) for n in steps]
    series = np.asarray([np.r_[e, h.real.ravel()] for e, h in results])
    reference = np.r_[target.quasienergies, target.harmonics.real.ravel()]
    names = [f"quasienergy_{i}" for i in range(model.occupied)] + [
        f"dipole_{k}_{axis}" for k in range(4) for axis in "xyz"
    ]
    with (tmp_path / "realtime.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "observable",
                *steps,
                "floquet",
                "richardson",
                "order",
                "r2",
                "error_prefactor",
            ]
        )
        for i, label in enumerate(names):
            values = series[:, i]
            richardson = (4 * values[-1] - values[-2]) / 3
            err = np.abs(values - reference[i])
            fit = np.polyfit(
                np.log(1 / np.asarray(steps)), np.log(np.maximum(err, 1e-30)), 1
            )
            y = np.log(np.maximum(err, 1e-30))
            yfit = np.polyval(fit, np.log(1 / np.asarray(steps)))
            r2 = 1 - np.sum((yfit - y) ** 2) / np.sum((y - y.mean()) ** 2)
            writer.writerow(
                [label, *values, reference[i], richardson, fit[0], r2, np.exp(fit[1])]
            )
            assert abs(richardson - reference[i]) < 1e-10
            if np.min(err) > 3e-12:
                assert 1.8 < fit[0] < 2.2 and r2 > 0.999, (label, fit[0], r2)
    with (tmp_path / "photon-cutoff.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "cutoff",
                "ao_residual_Eh",
                "outer_weight",
                "max_charge_error",
                "min_overlap",
            ]
        )
        writer.writerows(
            (
                m,
                s.residual,
                s.boundary_weight,
                s.max_charge_error,
                s.min_continuation_overlap,
            )
            for m, s in zip(cutoffs, solutions)
        )


def factors(indices: tuple[int, ...]) -> int:
    return math.factorial(len(indices)) // math.prod(
        math.factorial(indices.count(i)) for i in range(3)
    )


def test_water_weak_field_tensors(tmp_path: Path) -> None:
    model = Model.load(WATER)
    omega = 0.12
    # A full-rank angular design recovers every symmetric input combination.
    rays = np.array(
        [
            direction(r)
            for r in [
                (1, 0, 0),
                (0, 1, 0),
                (0, 0, 1),
                (1, 1, 0),
                (1, -1, 0),
                (1, 0, 1),
                (1, 0, -1),
                (0, 1, 1),
                (0, 1, -1),
                (1, 2, 3),
                (-2, 1, 3),
                (3, -2, 1),
                (1, 1, 1),
            ]
        ]
    )
    fields = np.array([0.032, 0.016, 0.008, 0.004])
    signals = np.array(
        [
            [floquet(model, omega, a, ray, cutoff=5).harmonics.real for ray in rays]
            for a in fields
        ]
    )

    @lru_cache(None)
    def ordered_density(indices: tuple[int, ...]) -> np.ndarray:
        if not indices:
            return np.diag(
                np.r_[
                    np.full(model.occupied, 2.0),
                    np.zeros(len(model.energy) - model.occupied),
                ]
            )
        # For distinguishable incident field labels, the last commutator can
        # come from any one of them. Symmetrise before extracting the tensor.
        total = np.zeros_like(model.fock)
        for j, axis in enumerate(indices):
            prev = ordered_density(indices[:j] + indices[j + 1 :])
            operator = model.field[axis]
            total += (operator @ prev - prev @ operator) / (2 * len(indices))
        return total / (
            model.energy[None, :] - model.energy[:, None] - len(indices) * omega
        )

    with (tmp_path / "weak-field.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "order",
                "output",
                "inputs",
                *fields,
                "oracle",
                "richardson",
                "slope",
                "r2",
                "regime",
                "error_prefactor",
            ]
        )
        for k in (1, 2, 3):
            indices = list(itertools.combinations_with_replacement(range(3), k))
            design = np.column_stack(
                [factors(ix) * rays[:, ix].prod(axis=1) for ix in indices]
            )
            assert np.linalg.matrix_rank(design) == len(indices)
            extrapolated = np.array(
                [
                    np.linalg.lstsq(design, signals[j, :, k, :] / a**k, rcond=None)[0]
                    for j, a in enumerate(fields)
                ]
            )
            for pos, ix in enumerate(indices):
                expected = -np.einsum("xij,ji->x", model.field, ordered_density(ix))
                for out in range(3):
                    values = extrapolated[:, pos, out]
                    exact = expected[out]
                    rich = (4 * values[-1] - values[-2]) / 3
                    errors = np.abs(values - exact)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        y = np.log(np.maximum(errors, 1e-30))
                        slope, intercept = np.polyfit(np.log(fields), y, 1)
                        r2 = 1 - np.sum(
                            (y - slope * np.log(fields) - intercept) ** 2
                        ) / np.sum((y - y.mean()) ** 2)
                    # The least-squares inversion amplifies rounding as E^-k.
                    # Give exact/symmetry-zero and noise-limited columns their absolute gate.
                    noise = 2e-13 * np.linalg.cond(design) / fields[-1] ** k
                    regime = (
                        "resolved" if np.min(errors) > noise else "roundoff-limited"
                    )
                    writer.writerow(
                        [
                            k,
                            out,
                            "".join("xyz"[i] for i in ix),
                            *values,
                            exact,
                            rich,
                            slope,
                            r2,
                            regime,
                            np.exp(intercept),
                        ]
                    )
                    assert abs(rich - exact) < 2e-6 + 2e-6 * abs(exact), (
                        k,
                        ix,
                        out,
                        rich,
                        exact,
                    )
                    if regime == "resolved":
                        assert 1.8 < slope < 2.2 and r2 > 0.999, (k, ix, out, slope, r2)


def test_screening_is_visible_in_static_water() -> None:
    model = Model.load(WATER)
    screened = np.asarray(json.loads(WATER.read_text())["screened_static_alpha"])
    gap = model.energy[None, model.occupied :] - model.energy[: model.occupied, None]
    w = model.field[:, : model.occupied, model.occupied :]
    frozen = 4 * np.einsum("xij,yij,ij->xy", w, w, 1 / gap)
    response = np.column_stack(
        [2 * perturbation(model, 1e-5, axis, 1)[0] for axis in np.eye(3)]
    )
    np.testing.assert_allclose(response, frozen, atol=2e-8, rtol=0)
    assert np.max(np.abs(frozen - screened)) > 0.1


def test_ac_stark_shift_and_higher_harmonics() -> None:
    model = pair()
    omega = 0.17
    fields = np.array([0.04, 0.02, 0.01, 0.005])
    shifts = np.array(
        [
            (
                floquet(model, omega, a, [1, 0, 0], cutoff=6).quasienergies[0]
                - model.energy[0]
            )
            / a**2
            for a in fields
        ]
    )
    gap = 0.9
    exact = -(0.7**2) * gap / (2 * (gap**2 - omega**2))
    y = np.log(np.abs(shifts - exact))
    slope, intercept = np.polyfit(np.log(fields), y, 1)
    r2 = 1 - np.sum((y - intercept - slope * np.log(fields)) ** 2) / np.sum(
        (y - y.mean()) ** 2
    )
    assert abs(slope - 2) < 0.01 and r2 > 0.999
    assert abs((4 * shifts[-1] - shifts[-2]) / 3 - exact) < 2e-9

    # A stronger field resolves orders four and five beyond the weak-field checks.
    args = model, omega, 0.18, [1, 0, 0]
    result = floquet(*args, cutoff=12, order=5)
    rt_energy, rt = realtime(*args, steps=2048, order=5)
    np.testing.assert_allclose(result.quasienergies, rt_energy, atol=8e-9, rtol=0)
    np.testing.assert_allclose(result.harmonics, rt, atol=8e-8, rtol=0)
    np.testing.assert_allclose(
        result.harmonics[4:, 0], rt[4:, 0], rtol=5e-6, atol=5e-11
    )
    assert np.all(np.abs(result.harmonics[4:, 0]) > 5e-5)
    linear = perturbation(model, omega, [1, 0, 0], 1)[0, 0]
    assert abs(result.harmonics[1, 0] / (0.18 * linear) - 1) > 0.02


def test_ambiguous_filling_and_invalid_metric() -> None:
    model = pair()
    with pytest.raises(ValueError, match="resonant"):
        floquet(model, 0.9 / 3.0, 0.01, POLARIZATION)
    with pytest.raises(ValueError, match="positive definite"):
        Model.from_ao(np.diag([-1.0, 1.0]), model.fock, model.field_ao, 2)
    with pytest.raises(ValueError, match="closed-shell"):
        Model.from_ao(model.overlap, model.fock, model.field_ao, 1)


def test_prepared_population_at_one_photon_resonance() -> None:
    fields = np.zeros((3, 2, 2))
    fields[0] = [[0, 0.7], [0.7, 0]]
    model = Model.from_ao(np.eye(2), np.diag([-0.55, 0.35]), fields, 2)
    omega, amplitude = 0.9, 0.006
    time, populations = sudden_excitation(
        model, omega, amplitude, [1, 0, 0], periods=225, steps=1024
    )
    # The rotating-wave limit of a suddenly prepared resonant two-level system.
    expected = 2 * np.sin(0.5 * 0.7 * amplitude * time) ** 2
    np.testing.assert_allclose(populations[:, 1], expected, atol=2e-5, rtol=0)
    np.testing.assert_allclose(populations.sum(axis=1), 2.0, atol=4e-10, rtol=0)
    assert populations[0, 1] == 0 and populations[107, 1] > 1.999
