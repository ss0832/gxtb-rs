// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! An open-shell k-point reference that the SCF left on a saddle.
//!
//! [`super::saddle_reference`] checks molecules and Γ cells by turning the
//! occupied orbitals a little and minimising again. A k-point mesh needs the
//! same check more than they do: with few electrons per cell and a partly
//! filled shell the mixers stop on the state that fills the shell evenly,
//! which is a metal, where the ground state orders the shell. Measured on
//! ferromagnetic rock-salt NiO, a 2×1×1 mesh: 0.0405 Eh per cell between the
//! two.
//!
//! The variable of the k-split SCF is the Fock, filled in the order of its own
//! levels, and a small turn of the density is lost at the first filling. The
//! number of electrons at each k point is also fixed under the rotations that
//! keep the translations, and the two states of NiO differ in it. So the
//! probe leaves the k points: the direct minimiser runs on the supercell at
//! Γ, whose orbital rotations are those of the mesh and those between k
//! points, from a turn that mixes both. The k-split SCF then starts from the
//! mean of the result over the translations, and its state is kept if it is
//! lower.
//!
//! The supercell can find a state that no mesh of the primitive cell holds: a
//! magnetic or orbital order that differs from cell to cell. The mesh keeps
//! its symmetric state then, and a warning states the difference.

use super::saddle_reference::{
    DESCENT_DROP, InnerGuard, MAX_DESCENTS, PROBE_ANGLE, PROBE_RESIDUAL, SaddleSettling,
    WARNING_PREFIX, inner, seeded,
};
use crate::accel::MixerKind;
use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::periodic::torus::TorusAlgebra;

/// Whether an SCF that did not converge is tried again with the direct
/// minimiser on account of its open-shell mesh (at any electronic
/// temperature: the minimiser goes down in the free energy).
pub(crate) fn retries(molecule: &Molecule, options: &GeneratedScfOptions) -> bool {
    options.kpoint_grid.is_some()
        && (molecule.spin_multiplicity() > 1 || options.force_unrestricted)
}

/// Refuse `what` (a third or fourth nuclear derivative) on an open-shell mesh.
///
/// # Errors
/// [`GxtbError::NotImplemented`] for an open shell on a mesh of more than one
/// point.
pub(crate) fn refuse_higher_derivatives(
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    what: &str,
) -> Result<()> {
    if retries(molecule, options) && options.kpoint_grid.is_some_and(|grid| grid != [1; 3]) {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "{what} of an open shell on a k-point mesh; run the explicit supercell at Gamma \
                 (no k-point grid)"
            ),
            stage: "periodic open-shell response".to_string(),
        });
    }
    Ok(())
}

/// Angles (radians per cell) of the probes of one state, in order.
const PROBE_ANGLES: [f64; 3] = [PROBE_ANGLE, 0.1, 0.4];

/// Whether a spin channel fills a band at some k points only.
fn partly_filled(state: &GeneratedScfState) -> bool {
    [&state.kpoint_bands, &state.kpoint_bands_beta]
        .into_iter()
        .flatten()
        .any(|bands| {
            bands
                .spectral_edges()
                .indirect_gap
                .is_some_and(|gap| gap <= 0.0)
        })
}

/// Whether [`settle`] looks at this state: an open-shell mesh in no field.
pub(super) fn applies(options: &GeneratedScfOptions, generated: &GeneratedScfState) -> bool {
    options
        .kpoint_grid
        .is_some_and(|grid| grid.iter().product::<usize>() > 1)
        && generated.electronic_state.alpha_density.is_some()
        && options.electric_field.is_none()
        && options.magnetic_field.is_none()
        && generated.scf.converged
}

/// Check the state the k-point SCF left and descend from a saddle (module
/// docs). The report is `None` when nothing lower was found.
pub(super) fn settle(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: GeneratedScfState,
) -> Result<(GeneratedScfState, Option<SaddleSettling>)> {
    let Some(factors) = options.kpoint_grid else {
        return Ok((generated, None));
    };
    let _guard = InnerGuard::enter();
    let cells = factors.iter().product::<usize>() as f64;
    let kt = options.scf.resolved_electronic_kt();
    let initial_energy = free_energy(&generated, kt)?;
    let mut supercell = inner(options);
    supercell.kpoint_grid = None;
    supercell.scf.residual_tolerance = supercell.scf.residual_tolerance.max(PROBE_RESIDUAL);
    supercell.scf.density_tolerance = supercell.scf.density_tolerance.max(PROBE_RESIDUAL);
    supercell.scf.energy_tolerance = supercell.scf.energy_tolerance.max(1.0e-8);

    let mut state = generated;
    let mut descents = 0;
    let mut settled = false;
    let mut lowest = f64::INFINITY;
    let mut angles = PROBE_ANGLES.iter();
    for round in 0..MAX_DESCENTS + PROBE_ANGLES.len() {
        let Some(&angle) = angles.next() else {
            settled = true;
            break;
        };
        let mut probe = supercell.clone();
        probe.initial_density = None;
        probe.initial_spin_density = Some(turned(&state, angle * cells.sqrt(), round as u64)?);
        let Some(found) = converged(calculator, molecule, probe) else {
            break;
        };
        lowest = lowest.min(free_energy(&found, kt)?);
        let lower = if free_energy(&found, kt)? < free_energy(&state, kt)? - DESCENT_DROP {
            on_the_mesh(calculator, molecule, options, factors, &found)?
        } else {
            None
        };
        match lower {
            Some(lower) if free_energy(&lower, kt)? < free_energy(&state, kt)? - DESCENT_DROP => {
                state = lower;
                descents += 1;
                angles = PROBE_ANGLES.iter();
            }
            // One small turn tells a saddle from a minimum. A metal at zero
            // temperature is asked again with larger ones.
            _ if kt > 0.0 || !partly_filled(&state) => {
                settled = true;
                break;
            }
            _ => {}
        }
    }
    let mut warnings = Vec::new();
    if lowest < free_energy(&state, kt)? - DESCENT_DROP {
        warnings.push(format!(
            "{WARNING_PREFIX} RESULT MAY NOT BE THE GROUND STATE: the supercell of this k-point \
             mesh has a state {:.6} Eh per cell lower that differs from cell to cell (a magnetic \
             or orbital order that breaks the translations of the primitive cell), and no mesh of \
             the primitive cell can hold it. Use a larger cell to compute that state.",
            (free_energy(&state, kt)? - lowest) / cells
        ));
    } else if !settled {
        warnings.push(format!(
            "{WARNING_PREFIX} RESULT MAY BE WRONG: this open-shell k-point reference could not be \
             checked for being a saddle of the energy in the orbital rotations (the SCF from a \
             turned start did not converge, or {MAX_DESCENTS} descents did not reach a minimum), \
             so every quantity computed on it may be that of a saddle."
        ));
    }
    if kt <= 0.0 && partly_filled(&state) {
        warnings.push(format!(
            "{WARNING_PREFIX} RESULT MAY NOT BE THE GROUND STATE: this open-shell k-point \
             reference fills a band at some k points only, at zero electronic temperature. Such \
             states often have several solutions at nearby energies, and the one reached can \
             depend on the start. Set an electronic temperature for a metal, or compare several \
             starts and meshes."
        ));
    }
    for line in &warnings {
        crate::diagnostics::warning_sink::emit(line);
    }
    if descents == 0 && warnings.is_empty() {
        return Ok((state, None));
    }
    let report = SaddleSettling {
        initial_energy,
        energy: free_energy(&state, kt)?,
        descents,
        settled,
        kept_saddle: None,
        warnings,
    };
    Ok((state, Some(report)))
}

/// The electronic energy, with `−TS` at a finite electronic temperature.
fn free_energy(state: &GeneratedScfState, kt: f64) -> Result<f64> {
    let entropy = if kt > 0.0 {
        state.electronic_entropy_term(kt)?
    } else {
        0.0
    };
    Ok(state.scf.energy_electronic + entropy)
}

fn converged(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: GeneratedScfOptions,
) -> Option<GeneratedScfState> {
    calculator
        .generate_scf_state(molecule, options)
        .ok()
        .filter(|state| state.scf.converged)
}

/// The lowest state that the k-split SCF reaches with the caller's options
/// from the supercell state `found`: from the mean of its densities over the
/// translations, and from the densities of its first cell repeated, which
/// keep the orbital order of a state that alternates between cells. Where the
/// caller named no mixer, the direct minimiser is tried as well.
fn on_the_mesh(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    factors: [usize; 3],
    found: &GeneratedScfState,
) -> Result<Option<GeneratedScfState>> {
    let (alpha, beta) = spin_densities(found)?;
    let torus = TorusAlgebra::new(factors, alpha.nrows())?;
    let starts = [
        (
            torus.mean_over_translations(alpha)?,
            torus.mean_over_translations(beta)?,
        ),
        (
            torus.first_cell_repeated(alpha)?,
            torus.first_cell_repeated(beta)?,
        ),
    ];
    let mixers = if options.scf.mixer.is_some() {
        vec![options.scf.mixer]
    } else {
        vec![None, Some(MixerKind::Gdm)]
    };
    let mut lowest: Option<(f64, GeneratedScfState)> = None;
    for start in starts {
        for mixer in &mixers {
            let mut last = seeded(options.clone(), found);
            last.settle_degenerate_shell = false;
            last.initial_spin_density = Some(start.clone());
            last.scf.mixer = *mixer;
            let Some(state) = converged(calculator, molecule, last) else {
                continue;
            };
            // Ties go to the earlier one: the caller's own mixer.
            let energy = free_energy(&state, options.scf.resolved_electronic_kt())?;
            if lowest
                .as_ref()
                .is_none_or(|(low, _)| energy < low - DESCENT_DROP)
            {
                lowest = Some((energy, state));
            }
        }
    }
    Ok(lowest.map(|(_, state)| state))
}

fn spin_densities(state: &GeneratedScfState) -> Result<(&Matrix, &Matrix)> {
    let es = &state.electronic_state;
    match (&es.alpha_density, &es.beta_density) {
        (Some(alpha), Some(beta)) => Ok((alpha, beta)),
        _ => Err(GxtbError::InvalidInput(
            "open-shell k-point reference: the state has no spin densities".to_string(),
        )),
    }
}

/// Both spin densities turned by `size_of_turn` (radians) in all, along a fixed
/// pseudo-random direction, to first order: `δP = K S P − P S K` with `K`
/// antisymmetric. The direction does not keep the translations (module docs).
fn turned(state: &GeneratedScfState, size_of_turn: f64, round: u64) -> Result<(Matrix, Matrix)> {
    let (alpha, beta) = spin_densities(state)?;
    let overlap = state.electronic_state.overlap.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "open-shell k-point reference: the state has no overlap".to_string(),
        )
    })?;
    let mut seed = 0x9E37_79B9_7F4A_7C15 ^ round;
    let mut turn = |density: &Matrix| -> Result<Matrix> {
        let n = density.nrows();
        let mut generator = Matrix::zeros(n, n);
        for row in 0..n {
            for column in 0..row {
                // xorshift64*: reproducible and independent of the platform.
                seed ^= seed >> 12;
                seed ^= seed << 25;
                seed ^= seed >> 27;
                let bits = seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
                let value = bits as f64 / (1_u64 << 53) as f64 - 0.5;
                generator[(row, column)] = value;
                generator[(column, row)] = -value;
            }
        }
        let mut change = generator.mul(overlap)?.mul(density)?;
        change.add_assign(&change.transpose())?;
        // tr(δP S δP S) = 2 θ² for a turn by θ.
        let metric = change.mul(overlap)?;
        let size = metric.trace_product(&metric.transpose())?.abs().sqrt();
        let mut out = density.clone();
        if size > 0.0 {
            out.add_scaled_assign(&change, size_of_turn * 2.0_f64.sqrt() / size)?;
        }
        Ok(out)
    };
    Ok((turn(alpha)?, turn(beta)?))
}
