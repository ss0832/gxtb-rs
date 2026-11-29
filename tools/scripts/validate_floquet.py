# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# See docs/floquet-validation.md for the literature and the independent comparison protocols.
"""Compare molecular frozen-Fock Floquet states and real-time evolution in atomic units."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import eigh, schur
from scipy.optimize import linear_sum_assignment

Real = NDArray[np.float64]
Complex = NDArray[np.complex128]


@dataclass
class Model:
    overlap: Real
    fock: Real
    field_ao: Real
    energy: Real
    orbitals: Real
    field: Real
    occupied: int

    @classmethod
    def from_ao(
        cls, overlap: ArrayLike, fock: ArrayLike, field: ArrayLike, electrons: int
    ) -> Model:
        s, f, w = (np.asarray(a, dtype=float) for a in (overlap, fock, field))
        if (
            s.ndim != 2
            or s.shape[0] != s.shape[1]
            or f.shape != s.shape
            or w.shape != (3, *s.shape)
        ):
            raise ValueError(
                "expected equally sized square overlap, Fock and three field operators"
            )
        if any(
            not np.isfinite(a).all()
            or not np.allclose(a, a.swapaxes(-2, -1), atol=1e-12, rtol=1e-12)
            for a in (s, f, w)
        ):
            raise ValueError("all supplied matrices must be finite and symmetric")
        if (
            electrons != int(electrons)
            or electrons % 2
            or not 0 < electrons < 2 * len(s)
        ):
            raise ValueError(
                "an integer closed-shell filling and at least one virtual orbital are required"
            )
        if np.linalg.eigvalsh(s)[0] <= 0:
            raise ValueError("overlap must be positive definite")
        energy, c = eigh(f, s)
        return cls(s, f, w, energy, c, c.T @ w @ c, int(electrons) // 2)

    @classmethod
    def load(cls, path: Path) -> Model:
        data = json.loads(path.read_text(encoding="utf-8"))
        count = float(data["electron_count"])
        if (
            abs(count - round(count)) > 1e-7
            or data["multiplicity"] != 1
            or data["electronic_kt"] != 0
        ):
            raise ValueError("input must describe zero-temperature restricted SCF")
        model = cls.from_ao(
            data["overlap"], data["fock"], data["field_coupling"], round(count)
        )
        c = model.orbitals[:, : model.occupied]
        error = np.max(np.abs(2 * c @ c.T - np.asarray(data["density"])))
        if error > 2e-6:
            raise ValueError(
                f"supplied density differs from the selected occupied projector by {error:.3e}"
            )
        return model


def direction(vector: ArrayLike) -> Real:
    p = np.asarray(vector, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all() or np.linalg.norm(p) == 0:
        raise ValueError("polarization must be a finite nonzero three-vector")
    return p / np.linalg.norm(p)


def check_drive(
    model: Model, omega: float, amplitude: float, phase: float, ramp: int
) -> None:
    if not np.isfinite([omega, amplitude, phase]).all() or omega <= 0 or ramp < 1:
        raise ValueError(
            "frequency must be positive, the drive finite, and continuation steps positive"
        )
    gaps = model.energy[model.occupied :, None] - model.energy[None, : model.occupied]
    distance = np.abs(gaps - omega * np.rint(gaps / omega))
    if np.min(distance) < 1e-9:
        raise ValueError(
            "resonant occupied and virtual replicas leave the zero-field occupation ambiguous"
        )


def track(previous: Complex, candidates: Complex) -> tuple[NDArray[np.intp], float]:
    overlap = previous.conj().T @ candidates
    rows, columns = linear_sum_assignment(-(np.abs(overlap) ** 2))
    columns = columns[np.argsort(rows)]
    minimum = float(np.linalg.svd(overlap[:, columns], compute_uv=False)[-1])
    if minimum < 0.70:
        raise ValueError(
            f"occupied subspace is ambiguous at this continuation step (overlap {minimum:.4g})"
        )
    return columns, minimum


@dataclass
class Spectrum:
    quasienergies: Real
    harmonics: Complex
    residual: float
    boundary_weight: float
    max_charge_error: float
    min_continuation_overlap: float


def floquet(
    model: Model,
    omega: float,
    amplitude: float,
    polarization: ArrayLike,
    *,
    cutoff: int = 4,
    phase: float = 0.0,
    ramp_steps: int = 6,
    order: int = 3,
    photon_center: int = 0,
) -> Spectrum:
    """Follow occupied central replicas and evaluate the electronic dipole Fourier coefficients."""
    check_drive(model, omega, amplitude, phase, ramp_steps)
    if cutoff < 1 or not 0 <= order <= 2 * cutoff:
        raise ValueError(
            "positive photon cutoff and 0 <= order <= twice that cutoff are required"
        )
    n = len(model.energy)
    photons = photon_center + np.arange(-cutoff, cutoff + 1)
    vector = direction(polarization)
    w = np.einsum("i,ijk->jk", vector, model.field)
    coupling = np.exp(1j * phase) * w / 2
    diagonal = (model.energy + photons[:, None] * omega).ravel()
    down = np.diag(np.ones(len(photons) - 1), -1)
    drive = np.kron(down, coupling)
    drive += drive.conj().T.copy()
    previous = np.zeros((len(diagonal), model.occupied), dtype=complex)
    previous[cutoff * n : cutoff * n + model.occupied] = np.eye(model.occupied)
    minimum = 1.0
    for scale in range(1, ramp_steps + 1):
        matrix = amplitude * (scale / ramp_steps) * drive
        matrix[np.diag_indices_from(matrix)] += diagonal
        values, vectors = eigh(matrix)
        columns, weight = track(previous, np.asarray(vectors, dtype=np.complex128))
        minimum = min(minimum, weight)
        previous = vectors[:, columns]
    energies = values[columns]
    blocks = previous.reshape(len(photons), n, model.occupied)
    # Check the original AO generalized equation, including the first excluded
    # photon blocks. The finite-section eigenproblem alone hides truncation error.
    ao = model.orbitals @ blocks
    metric = model.overlap @ ao
    w_ao = np.einsum("i,ijk->jk", vector, model.field_ao)
    h1 = np.exp(1j * phase) * amplitude * w_ao / 2
    residual = np.zeros((len(photons) + 2, n, model.occupied), dtype=complex)
    residual[1:-1] = (
        model.fock @ ao + (photons[:, None, None] * omega - energies) * metric
    )
    residual[2:] += h1 @ ao
    residual[:-2] += h1.conj().T @ ao
    normalizer = np.linalg.norm(metric, axis=(0, 1))
    residual_norm = float(np.max(np.linalg.norm(residual, axis=(0, 1)) / normalizer))
    boundary = float(np.max(np.sum(np.abs(blocks[[0, -1]]) ** 2, axis=(0, 1))))
    harmonics = np.empty((order + 1, 3), dtype=complex)
    for k in range(order + 1):
        harmonics[k] = -2 * np.einsum(
            "mia,xij,mja->x",
            blocks[: len(blocks) - k].conj(),
            model.field,
            blocks[k:],
            optimize=True,
        )
    # Check pointwise charge and orthogonality of the occupied physical modes.
    phases = np.exp(
        2j * np.pi * np.outer(np.arange(8 * cutoff + 1) / (8 * cutoff + 1), photons)
    )
    u = np.einsum("tm,mia->tia", phases, blocks)
    gram = u.conj().swapaxes(1, 2) @ u
    if np.max(np.abs(gram - np.eye(model.occupied))) > 1e-2:
        raise ValueError(
            "truncated replicas do not form a physical occupied subspace; increase cutoff"
        )
    charge_error = float(
        np.max(np.abs(2 * gram.trace(axis1=1, axis2=2) - 2 * model.occupied))
    )
    return Spectrum(energies, harmonics, residual_norm, boundary, charge_error, minimum)


def time_slices(
    model: Model,
    omega: float,
    amplitude: float,
    polarization: ArrayLike,
    steps: int,
    phase: float,
) -> Complex:
    """Unitary exponential-midpoint steps, ordered by increasing time over one period."""
    if steps < 1 or not np.isfinite([omega, amplitude, phase]).all() or omega <= 0:
        raise ValueError(
            "time propagation requires a finite drive, positive frequency and step count"
        )
    dt = 2 * np.pi / (omega * steps)
    angles = 2 * np.pi * (np.arange(steps) + 0.5) / steps + phase
    projected = np.einsum("i,ijk->jk", direction(polarization), model.field)
    hamiltonians = (
        np.diag(model.energy) + (amplitude * np.cos(angles))[:, None, None] * projected
    )
    vals, vecs = np.linalg.eigh(hamiltonians)
    return (vecs * np.exp(-1j * dt * vals[:, None, :])) @ vecs.swapaxes(1, 2)


def sudden_excitation(
    model: Model,
    omega: float,
    amplitude: float,
    polarization: ArrayLike,
    *,
    periods: int,
    steps: int = 512,
    phase: float = 0.0,
) -> tuple[Real, Real]:
    """Turn on the drive at t=0 in the field-free ground state. Return stroboscopic MO electron populations."""
    if periods < 0:
        raise ValueError("period count must be nonnegative")
    n = len(model.energy)
    propagator = np.eye(n, dtype=complex)
    for step in time_slices(model, omega, amplitude, polarization, steps, phase):
        propagator = step @ propagator
    state = np.eye(n, model.occupied, dtype=complex)
    populations = np.empty((periods + 1, n))
    for cycle in range(periods + 1):
        populations[cycle] = 2 * np.sum(np.abs(state) ** 2, axis=1)
        state = propagator @ state
    times = np.asarray((2 * np.pi / omega) * np.arange(periods + 1), dtype=np.float64)
    return times, populations


def realtime(
    model: Model,
    omega: float,
    amplitude: float,
    polarization: ArrayLike,
    *,
    steps: int = 512,
    phase: float = 0.0,
    ramp_steps: int = 6,
    order: int = 3,
) -> tuple[Real, Complex]:
    """Diagonalize the one-period propagator of a unitary exponential-midpoint integration."""
    check_drive(model, omega, amplitude, phase, ramp_steps)
    if order < 0 or steps <= 2 * order:
        raise ValueError("time sampling must resolve the requested harmonic")
    n = len(model.energy)
    period = 2 * np.pi / omega
    previous = np.eye(n, model.occupied, dtype=complex)
    energies = model.energy[: model.occupied].copy()
    for scale in range(1, ramp_steps + 1):
        slices = time_slices(
            model, omega, amplitude * scale / ramp_steps, polarization, steps, phase
        )
        propagator = np.eye(n, dtype=complex)
        for step in slices:
            propagator = step @ propagator
        triangular, vectors = schur(propagator, output="complex")
        columns, _ = track(previous, vectors)
        folded = -np.angle(np.diag(triangular)[columns]) / period
        energies = folded + omega * np.rint((energies - folded) / omega)
        previous = vectors[:, columns]
    signals = np.empty((steps, 3))
    state = previous
    for i, step in enumerate(slices):
        signals[i] = (
            -2 * np.einsum("ia,xij,ja->x", state.conj(), model.field, state).real
        )
        state = step @ state
    return energies, np.fft.fft(signals, axis=0)[: order + 1] / steps


def perturbation(
    model: Model, omega: float, polarization: ArrayLike, order: int = 3
) -> Real:
    """Leading positive-harmonic coefficients from the independent density commutator recursion."""
    w = np.einsum("i,ijk->jk", direction(polarization), model.field) / 2
    density = np.diag(
        np.r_[np.full(model.occupied, 2.0), np.zeros(len(w) - model.occupied)]
    )
    moments = []
    for k in range(1, order + 1):
        denominator = model.energy[None, :] - model.energy[:, None] - k * omega
        if np.min(np.abs(denominator)) < 1e-10:
            raise ValueError(
                "the independent perturbation expansion meets an intermediate resonance"
            )
        density = (w @ density - density @ w) / denominator
        moments.append(-np.einsum("xij,ji->x", model.field, density))
    return np.asarray(moments)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--omega", type=float, default=0.12, help="photon energy (Hartree)"
    )
    parser.add_argument(
        "--field", type=float, default=0.005, help="peak electric field (a.u.)"
    )
    parser.add_argument("--polarization", type=float, nargs=3, default=[0.0, 0.0, 1.0])
    parser.add_argument(
        "--phase", type=float, default=0.0, help="drive phase (radians)"
    )
    parser.add_argument(
        "--cutoff", type=int, default=4, help="maximum absolute photon index"
    )
    parser.add_argument(
        "--steps", type=int, default=512, help="real-time intervals per period"
    )
    args = parser.parse_args()
    model = Model.load(args.model)
    fr = floquet(
        model,
        args.omega,
        args.field,
        args.polarization,
        cutoff=args.cutoff,
        phase=args.phase,
    )
    en, harmonics = realtime(
        model,
        args.omega,
        args.field,
        args.polarization,
        steps=args.steps,
        phase=args.phase,
    )
    print(
        json.dumps(
            {
                "omega_Eh": args.omega,
                "field_au": args.field,
                "cutoff": args.cutoff,
                "steps": args.steps,
                "polarization": direction(args.polarization).tolist(),
                "phase": args.phase,
                "quasienergies_Eh": fr.quasienergies.tolist(),
                "real_time_quasienergy_error_Eh": float(
                    np.max(np.abs(en - fr.quasienergies))
                ),
                "harmonic_real_au": fr.harmonics.real.tolist(),
                "harmonic_imaginary_au": fr.harmonics.imag.tolist(),
                "real_time_error_by_harmonic_au": np.max(
                    np.abs(fr.harmonics - harmonics), axis=1
                ).tolist(),
                "ao_residual_Eh": fr.residual,
                "outer_photon_weight": fr.boundary_weight,
                "max_electron_count_error": fr.max_charge_error,
                "min_continuation_overlap": fr.min_continuation_overlap,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
