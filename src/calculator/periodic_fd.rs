// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Central finite-difference forces and stress for PERIODIC cells — the
//! first (production-usable) stage of the PBC force phase, following the
//! project pattern of the numerical Hessian (shipped first, replaced by the
//! analytic path with these as the reference). Every evaluation is a COLD
//! periodic SCF at the displaced/strained geometry, so the derivatives are
//! total derivatives of the fully self-consistent energy.
//!
//! Stress convention (periodic/THEORY.md §10): `σ_αβ = (1/V) ∂E/∂ε_αβ` for
//! the symmetric strain `r → (1+ε)r`, `A → A(1+ε)ᵀ`, atoms deforming
//! AFFINELY (fixed fractional coordinates). In the row-vector convention
//! both transforms read `x_α += Σ_β ε_αβ x_β`.

use super::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;

/// Maximum FD probes evaluated CONCURRENTLY. The probes are independent cold
/// SCFs, so parallelising them is a big wall-clock win, but each holds a full
/// (energy-only) SCF's matrices — running all of them at once would multiply
/// peak memory by the core count and risk OOM on many-core machines. Capping
/// concurrency bounds peak memory to `cap × one energy-only SCF` regardless
/// of the pool size while keeping most of the speedup.
/// `GXTB_FD_MAX_CONCURRENCY` overrides.
fn fd_max_concurrency() -> usize {
    crate::diagnostics::env_value("GXTB_FD_MAX_CONCURRENCY")
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| rayon::current_num_threads().min(8))
        .max(1)
}

/// A scalar or tensor without a convergence field cannot represent an unfinished probe.
pub(crate) fn unconverged_probe(
    state: &crate::integrals::GeneratedScfState,
    label: &str,
) -> Option<String> {
    let (converged, error, cycles) = crate::conceptual::scf_convergence(state);
    (!converged).then(|| format!(
        "{label}: SCF did not converge after {cycles} cycles (largest final SCF update {error:.6e})"
    ))
}

pub(crate) fn probe_error(error: GxtbError, label: &str) -> GxtbError {
    match error {
        GxtbError::InvalidInput(message) => GxtbError::InvalidInput(format!("{label}: {message}")),
        other => other,
    }
}

pub(crate) fn require_converged_probe(
    state: &crate::integrals::GeneratedScfState,
    label: &str,
) -> Result<()> {
    match unconverged_probe(state, label) {
        Some(reason) => Err(GxtbError::InvalidInput(reason)),
        None => Ok(()),
    }
}

pub(crate) fn periodic_total_energy(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    label: &str,
) -> Result<f64> {
    let (result, state) = calculator.calculate_with_generated_state(molecule, options.clone())?;
    require_converged_probe(&state, label)?;
    // Forces and stress are derivatives of the free energy at an electronic
    // temperature; without one it is the total energy.
    Ok(result.energy.free_energy())
}

pub(crate) fn energy_only_options(options: &GeneratedScfOptions) -> GeneratedScfOptions {
    let mut options = options.clone();
    // FD needs energies only; derivative buffers are both unnecessary and
    // wasteful for the probe SCFs.
    //
    // NOTE: do NOT warm-start the probes with the base geometry's converged
    // basis charges (`initial_charges`): the q-vSZP SCC outer loop stops on
    // `rms(q_Mulliken − q_basis) ≤ tol`, and a warm-started displaced probe
    // satisfies that immediately WITHOUT adapting the basis to the displaced
    // geometry — the FD then misses the whole basis-response force
    // (~1e-3 Eh/bohr observed). Cold EEQ-start probes are the convention the
    // analytic gradient is validated against.
    options.include_derivative_buffers = false;
    options
}

fn displaced_molecule(
    molecule: &Molecule,
    atom: usize,
    axis: usize,
    step: f64,
) -> Result<Molecule> {
    let mut atoms = molecule.atoms().to_vec();
    atoms[atom].position[axis] += step;
    let cell = molecule
        .cell()
        .ok_or_else(|| GxtbError::InvalidInput("periodic FD forces require a cell".to_string()))?
        .clone();
    Ok(Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )?
    .with_cell(cell))
}

/// Central-FD forces `F = −dE/dR` for a periodic cell (6·nat cold SCF
/// runs). `step` in bohr (1e-3 is a good default: SCF converges to 1e-10,
/// so the FD noise floor is ~1e-7 Eh/bohr).
pub fn periodic_numerical_forces(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    step: f64,
) -> Result<Vec<[f64; 3]>> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "periodic_numerical_forces requires a periodic molecule (cell)".to_string(),
        ));
    }
    if !(step.is_finite() && step > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "FD step must be positive and finite, got {step}"
        )));
    }
    use rayon::prelude::*;
    let options = energy_only_options(options);
    let nat = molecule.len();
    // The 3·nat central-FD probes are independent cold SCFs; run them in
    // parallel — but only `fd_max_concurrency()` at a time (chunked) so peak
    // memory stays bounded. Order-preserving collect keeps it deterministic;
    // each SCF is energy-only and nests with its own rayon parallelism.
    let components: Vec<(usize, usize)> = (0..nat)
        .flat_map(|atom| (0..3).map(move |axis| (atom, axis)))
        .collect();
    let mut forces = vec![[0.0; 3]; nat];
    for chunk in components.chunks(fd_max_concurrency()) {
        let values = chunk
            .par_iter()
            .map(|&(atom, axis)| -> Result<(usize, usize, f64)> {
                let plus = periodic_total_energy(
                    calculator,
                    &displaced_molecule(molecule, atom, axis, step)?,
                    &options,
                    &format!("periodic force probe atom {atom} axis {axis} +{step}"),
                )?;
                let minus = periodic_total_energy(
                    calculator,
                    &displaced_molecule(molecule, atom, axis, -step)?,
                    &options,
                    &format!("periodic force probe atom {atom} axis {axis} -{step}"),
                )?;
                Ok((atom, axis, -(plus - minus) / (2.0 * step)))
            })
            .collect::<Result<Vec<_>>>()?;
        for (atom, axis, value) in values {
            forces[atom][axis] = value;
        }
    }
    Ok(forces)
}

pub(crate) fn strained_molecule(molecule: &Molecule, strain: &[[f64; 3]; 3]) -> Result<Molecule> {
    let cell = molecule
        .cell()
        .ok_or_else(|| GxtbError::InvalidInput("periodic FD stress requires a cell".to_string()))?;
    let strained_cell = cell.apply_strain(strain)?;
    let mut atoms = molecule.atoms().to_vec();
    for atom in atoms.iter_mut() {
        let r = atom.position;
        for alpha in 0..3 {
            let mut value = r[alpha];
            for beta in 0..3 {
                value += strain[alpha][beta] * r[beta];
            }
            atom.position[alpha] = value;
        }
    }
    Ok(Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )?
    .with_cell(strained_cell))
}

/// Central-FD stress tensor `σ_αβ = (1/V) ∂E/∂ε_αβ` (12 cold SCF runs over
/// the 6 symmetric strain components; off-diagonal components carry the ½
/// from the symmetric parametrization `ε_αβ = ε_βα = h`). Positive trace =
/// the cell wants to shrink (energy rises under expansion).
pub fn periodic_numerical_stress(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    strain_step: f64,
) -> Result<[[f64; 3]; 3]> {
    numerical_deformation_stress(calculator, molecule, options, strain_step, true)
}

/// Independent deformation-gradient components expose a possible physical torque;
/// a symmetric strain stencil samples only the work of the symmetric stress.
pub(super) fn numerical_deformation_stress(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    strain_step: f64,
    symmetric: bool,
) -> Result<[[f64; 3]; 3]> {
    let options = energy_only_options(options);
    stress_of_energy(molecule, strain_step, symmetric, &|strained, label| {
        periodic_total_energy(calculator, strained, &options, label)
    })
}

/// The stencil of [`numerical_deformation_stress`] on any energy of a cell:
/// `energy(strained cell, label)` is evaluated at the `±strain_step` probes of
/// every strain component.
pub(crate) fn stress_of_energy(
    molecule: &Molecule,
    strain_step: f64,
    symmetric: bool,
    energy: &(dyn Fn(&Molecule, &str) -> Result<f64> + Sync),
) -> Result<[[f64; 3]; 3]> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "periodic_numerical_stress requires a periodic molecule (cell)".to_string(),
        )
    })?;
    if !(strain_step.is_finite() && strain_step > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "FD strain step must be positive and finite, got {strain_step}"
        )));
    }
    use rayon::prelude::*;
    let volume = cell.volume();
    // The 6 independent symmetric-strain probes (12 cold SCFs) run in
    // parallel, capped at `fd_max_concurrency()` at a time to bound peak
    // memory; order-preserving collect keeps the result deterministic.
    let pairs: Vec<(usize, usize)> = (0..3)
        .flat_map(|alpha| ((if symmetric { alpha } else { 0 })..3).map(move |beta| (alpha, beta)))
        .collect();
    let mut stress = [[0.0; 3]; 3];
    for chunk in pairs.chunks(fd_max_concurrency()) {
        let values = chunk
            .par_iter()
            .map(|&(alpha, beta)| -> Result<(usize, usize, f64)> {
                let mut plus_strain = [[0.0; 3]; 3];
                let mut minus_strain = [[0.0; 3]; 3];
                plus_strain[alpha][beta] = strain_step;
                minus_strain[alpha][beta] = -strain_step;
                if symmetric {
                    plus_strain[beta][alpha] = strain_step;
                    minus_strain[beta][alpha] = -strain_step;
                }
                let plus = energy(
                    &strained_molecule(molecule, &plus_strain)?,
                    &format!("periodic stress probe ({alpha},{beta}) +{strain_step}"),
                )?;
                let minus = energy(
                    &strained_molecule(molecule, &minus_strain)?,
                    &format!("periodic stress probe ({alpha},{beta}) -{strain_step}"),
                )?;
                let derivative = (plus - minus) / (2.0 * strain_step);
                // Symmetric parametrization: the diagonal probe moves ONE ε
                // component, an off-diagonal probe moves TWO (αβ and βα).
                let value = if alpha == beta || !symmetric {
                    derivative / volume
                } else {
                    derivative / (2.0 * volume)
                };
                Ok((alpha, beta, value))
            })
            .collect::<Result<Vec<_>>>()?;
        for (alpha, beta, value) in values {
            stress[alpha][beta] = value;
            if symmetric {
                stress[beta][alpha] = value;
            }
        }
    }
    Ok(stress)
}
