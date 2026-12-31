// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Running a calculation with an NN-xTB model.
//!
//! [`with_model`] predicts the per-atom shifts for a geometry and installs them
//! on the SCF options. Everything downstream is unchanged: the shifts reach the
//! parameter lookups through [`crate::parameters::GxtbParameterView`], and the
//! SCF, the assembly and the gradient never learn that a network was involved.
//!
//! # The shifts are GEOMETRY-SPECIFIC
//!
//! They are recomputed for every geometry rather than cached on the calculator,
//! because that is what they are: a function of the atomic environment. An
//! optimizer or a dynamics run therefore re-predicts at each step, which is
//! correct. `with_model` returns the fixed-shift gradient;
//! `consistent_calculate` adds the geometry chain described below.
//!
//! # Forces: fixed-shift versus CONSISTENT
//!
//! The assembly's gradient under a model is `∂E/∂R` at FIXED shifts. The full
//! derivative adds `(∂E/∂Δp)(dΔp/dR)`, because the shifts move with the atoms.
//! [`consistent_calculate`] assembles it: `∂E/∂Δp` from
//! [`super::adjoint_analytic::energy_gradient_hybrid_from_state`] — closed form
//! for the classes design §11 (analytic NN parameter adjoints) has retired, read off the state that was just
//! converged, with the four mechanism-B/C classes supplied by the analytic
//! density-Jet adjoint — and `dΔp/dR` from the network's position VJP.
//! The molecular route covers all seventeen classes from one SCF; it does not
//! run a parameter-slot finite difference. This returns the gradient of the
//! deployed NN energy, including the descriptor geometry dependence. Training
//! its full weight derivative is a separate chain (docs/nn-xtb.md §5.3).
//!
//! # Periodic input (design §11 (periodic NN-xTB)), and where the line now sits
//!
//! The NETWORK is periodic. [`super::model::NnModel::predict`],
//! [`super::model::NnModel::forward`] and
//! [`super::model::NnModel::backward_positions`] all accept a cell: Periodic NN-xTB
//! enumerates every lattice image within `rc` with no minimum-image
//! convention and carries the image translations through the reverse pass, so
//! `Δp` and `dΔp/dR` are both periodic per-atom quantities, gated in
//! `tests/nn_periodic.rs` against the large-box limit, supercell replication
//! and a Richardson-arbitrated difference.
//!
//! Since the periodic NN-xTB FOLLOW-UP the ENERGY path is periodic too.
//! [`super::adjoint_analytic`] now assembles `∂E/∂Δp` from the PERIODIC
//! production siblings — the H0 band fold's shell-level adjoint, the repulsion
//! image-sum matrix, the periodic AES multipole dipole-scale adjoint, and the
//! Ewald / softmin kernels of [`super::kernel_hubbard`] — for all eleven
//! mechanism-A classes, so [`install_shifts`] accepts a cell.
//!
//! [`consistent_calculate`] assembles the FORCE of that surface under a cell,
//! as in a molecule: every slope comes from the converged state. The product
//! is gated against a difference of the NN-consistent energy in
//! `tests/nn_periodic_force.rs`. [`consistent_periodic_calculate`] adds the
//! stress of the same surface at no further SCF. An open-shell cell takes both
//! from [`super::following`].
//!
//! Second and higher derivatives are those of [`super::path`]: the analytic
//! drivers of the crate, given shifts that follow the structure.
//!
//! `--dc` stays refused: the interaction between per-atom shifts and subsystem
//! partitioning is not validated.

use std::sync::Arc;

use crate::calculator::{CalculationResult, GxtbCalculator};
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::Molecule;

use super::model::NnModel;
use super::shifts::NnParameterShifts;

/// Predict shifts for `molecule` and install them on `options`.
///
/// Returns the shifts as well, so a caller that wants to report them (how far
/// the model moved each parameter, which atoms fell back to baseline) does not
/// have to run the network twice.
pub fn install_shifts(
    model: &NnModel,
    molecule: &Molecule,
    options: &mut GeneratedScfOptions,
) -> Result<Arc<NnParameterShifts>> {
    // LIFTED (design §11 (periodic NN-xTB) follow-up): the ENERGY path accepts a cell. The
    // network's graph was already periodic, and the periodic legs of
    // `nn::adjoint_analytic` now exist for every mechanism-A class, so the
    // shifts installed here are consumed by assemblies that match them. The
    // configurations that are still refused are refused AT THE ADJOINT, by
    // name (a k-point stack, an open-shell periodic state), not by a blanket
    // "no cell" at this entry point.
    //
    // A periodic single point never reaches the adjoint at all: it installs
    // `Δp` and runs the SCF, which has been periodic since periodic NN-xTB.
    let shifts = Arc::new(model.predict(molecule)?);
    options.nn_shifts = Some(shifts.clone());
    Ok(shifts)
}

/// Run a single point with a model installed.
pub fn with_model(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: GeneratedScfOptions,
) -> Result<(CalculationResult, GeneratedScfState, Arc<NnParameterShifts>)> {
    let mut options = scf_options;
    let shifts = install_shifts(model, molecule, &mut options)?;
    let (result, state) = calculator.calculate_with_generated_state(molecule, options)?;
    Ok((result, state, shifts))
}

/// The network's part of the gradient at a converged state: `(∂E/∂Δp)(dΔp/dR)`
/// and, for a model with a density head, `∂E_den/∂R` at the converged
/// populations, added to `correction`; `virial` takes the strain derivative of
/// both.
pub(crate) fn network_chain(
    model: &NnModel,
    molecule: &Molecule,
    cache: &super::model::ForwardCache,
    slopes: &NnParameterShifts,
    shifts: &NnParameterShifts,
    state: &GeneratedScfState,
    correction: &mut [[f64; 3]],
    virial: &mut [[f64; 3]; 3],
) -> Result<()> {
    let populations = match shifts.density() {
        Some(functional) => Some((functional, super::train::atomic_populations(state)?)),
        None => None,
    };
    let point = populations
        .as_ref()
        .map(|(functional, (charges, moments))| super::model::DensityPoint {
            functional,
            charges,
            moments,
            factors: None,
        });
    model.backward_geometry_at(molecule, cache, slopes, point, correction, virial)
}

/// The gradient CONSISTENT with the NN energy surface:
/// `dE/dR = ∂E/∂R|_Δp + Σ_slots (∂E/∂Δp)·(dΔp/dR)`.
///
/// Returns the calculation result with its gradient REPLACED by the consistent
/// one, plus the correction's largest component so callers can report how much
/// the chain mattered for this geometry.
///
/// # Route (design §12 (NN-xTB performance) step 2)
///
/// A request the streamed gradient takes by default
/// (`crate::calculator::streams_by_default`) and the contracted slopes serve
/// (`super::adjoint_contracted::contracted_route_refusal`) runs the STREAMED
/// g-xTB gradient, and reads the four mechanism-B/C slopes off the adjoints it
/// traced ([`super::adjoint_contracted`]) instead of one frozen-functional
/// evaluation per slot. Its state then carries no `3N` derivative family —
/// the same state the plain g-xTB gradient returns. Every
/// other request, and a caller that reads those families afterwards
/// ([`consistent_calculate_materialized`]), takes the materialized state and
/// the Jet slopes.
pub fn consistent_calculate(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: GeneratedScfOptions,
) -> Result<(
    CalculationResult,
    GeneratedScfState,
    Arc<NnParameterShifts>,
    f64,
)> {
    consistent_calculate_routed(calculator, model, molecule, scf_options, true, None, false)
        .map(ConsistentPoint::into_parts)
}

/// One network forward pass WITH its reverse-pass cache, kept for
/// [`consistent_calculate_prepared`]: a caller that needs the shifts before
/// the calculation (to report them, to install them for other runs) and the
/// consistent gradient after it pays for ONE forward pass, not two.
pub struct PreparedForward {
    molecule: Molecule,
    // Store the model that produced the tape. Its public parameter vector
    // can be edited in place, so model address equality would miss a change.
    model: NnModel,
    shifts: Arc<NnParameterShifts>,
    cache: super::model::ForwardCache,
}

impl PreparedForward {
    /// The predicted shifts.
    pub fn shifts(&self) -> &Arc<NnParameterShifts> {
        &self.shifts
    }
}

/// Run the network on `molecule`, keeping what the consistent gradient needs.
pub fn prepare_forward(model: &NnModel, molecule: &Molecule) -> Result<PreparedForward> {
    let (shifts, cache) = model.forward(molecule, true)?;
    Ok(PreparedForward {
        molecule: molecule.clone(),
        model: model.clone(),
        shifts: Arc::new(shifts),
        cache,
    })
}

/// [`consistent_calculate`] reusing a [`PreparedForward`] — used only when it
/// was run on the same molecule and model. A change to either makes the
/// driver recompute both the shifts and the reverse-pass tape.
pub fn consistent_calculate_prepared(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: GeneratedScfOptions,
    prepared: Option<PreparedForward>,
) -> Result<(
    CalculationResult,
    GeneratedScfState,
    Arc<NnParameterShifts>,
    f64,
)> {
    let prepared =
        prepared.filter(|prepared| prepared.molecule == *molecule && prepared.model == *model);
    consistent_calculate_routed(
        calculator,
        model,
        molecule,
        scf_options,
        true,
        prepared,
        false,
    )
    .map(ConsistentPoint::into_parts)
}

/// [`consistent_calculate`] on the MATERIALIZED state (every `3N` derivative
/// family parked on it) with the Jet mechanism-B/C slopes, for a caller that
/// reads those families from the returned state.
pub fn consistent_calculate_materialized(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: GeneratedScfOptions,
) -> Result<(
    CalculationResult,
    GeneratedScfState,
    Arc<NnParameterShifts>,
    f64,
)> {
    consistent_calculate_routed(calculator, model, molecule, scf_options, false, None, false)
        .map(ConsistentPoint::into_parts)
}

/// Whether [`consistent_calculate`] takes the streamed route for this request:
/// the streamed gradient's default screens, the contracted slopes' screens,
/// and every implemented class served by the analytic or the contracted half
/// (so no column would be left to a difference).
fn streams_consistently(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> bool {
    crate::calculator::streams_by_default(molecule, options)
        && super::adjoint_contracted::contracted_route_refusal(calculator, molecule, options)
            .is_none()
        && super::registry::implemented_classes().all(|entry| {
            super::adjoint_analytic::ANALYTIC_CLASSES.contains(&entry.id)
                || super::adjoint_contracted::CONTRACTED_CLASSES.contains(&entry.id)
        })
}

/// A point on the NN-xTB energy surface.
pub struct ConsistentPoint {
    /// Energies and the consistent gradient.
    pub result: CalculationResult,
    /// The SCF state converged with the shifts installed.
    pub state: GeneratedScfState,
    /// The shifts predicted for the geometry.
    pub shifts: Arc<NnParameterShifts>,
    /// The largest gradient component the moving shifts contribute, Eh/bohr.
    pub chain_max: f64,
    /// `(1/V) ∂E/∂ε`, Eh/bohr³, when it was asked for.
    pub stress: Option<[[f64; 3]; 3]>,
}

impl ConsistentPoint {
    fn into_parts(
        self,
    ) -> (
        CalculationResult,
        GeneratedScfState,
        Arc<NnParameterShifts>,
        f64,
    ) {
        (self.result, self.state, self.shifts, self.chain_max)
    }
}

/// Energy, gradient and stress of a cell on the NN surface from one
/// calculation: [`consistent_calculate`] plus the analytic stress at fixed
/// shifts and the shifts' own strain response, which the network's reverse
/// sweep yields beside the position one.
///
/// # Errors
/// As [`consistent_calculate`]; no cell; the standalone OFX exchange, whose
/// stress is only differenced ([`consistent_periodic_stress`]).
pub fn consistent_periodic_calculate(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: GeneratedScfOptions,
) -> Result<ConsistentPoint> {
    if standalone_ofx(&scf_options) {
        return Err(GxtbError::InvalidInput(
            "the standalone OFX exchange has no analytic stress; take \
             nn::consistent_periodic_stress"
                .to_string(),
        ));
    }
    consistent_calculate_routed(calculator, model, molecule, scf_options, true, None, true)
}

fn standalone_ofx(options: &GeneratedScfOptions) -> bool {
    options.include_ofx && !(options.include_mfx && options.include_mfx_bocorr)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn consistent_calculate_routed(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: GeneratedScfOptions,
    allow_streaming: bool,
    prepared: Option<PreparedForward>,
    stress: bool,
) -> Result<ConsistentPoint> {
    let mut scf_options = scf_options;
    if molecule.cell().is_some() && molecule.spin_multiplicity() != 1 {
        scf_options.kpoint_grid = None;
        return super::following::open_shell_cell(
            calculator, model, molecule, &scf_options, stress,
        );
    }
    if molecule.cell().is_some() {
        scf_options.kpoint_grid = None;
    } else if crate::solvation::cpcmx_post::requested(&scf_options) {
        return post_scf_solvated_point(
            calculator, model, molecule, &scf_options, allow_streaming, prepared,
        );
    }
    let (shifts, cache) = match prepared {
        Some(prepared) => (prepared.shifts, prepared.cache),
        None => {
            let (shifts, cache) = model.forward(molecule, true)?;
            (Arc::new(shifts), cache)
        }
    };
    scf_options.include_derivative_buffers = true;
    let mut options = scf_options.clone();
    options.nn_shifts = Some(shifts.clone());
    let stress_options = stress.then(|| options.clone());
    let (mut result, state, energy_slopes) =
        if allow_streaming && streams_consistently(calculator, molecule, &options) {
            let (result, state, _, captured) =
                crate::calculator::streamed_gradient_captured(calculator, molecule, options)?;
            let mut slopes = super::adjoint_analytic::analytic_energy_gradient_from_state_traced(
                calculator,
                molecule,
                &state,
                &shifts,
                Some(&captured),
            )?;
            let contracted = super::adjoint_contracted::contracted_energy_gradient_from_state(
                calculator, molecule, &state, &captured, &shifts,
            )?;
            for id in super::adjoint_contracted::CONTRACTED_CLASSES {
                if let Some(values) = contracted.raw(id) {
                    slopes.set(id, values.to_vec())?;
                }
            }
            (result, state, slopes)
        } else {
            let (result, state) = calculator.calculate_with_generated_state(molecule, options)?;
            // Every class uses analytic energy slopes from this converged
            // state. A class whose output does not depend on the geometry has
            // a chain that is an exact zero and is not asked for.
            let slopes = super::adjoint_analytic::energy_gradient_hybrid_of_classes(
                calculator,
                molecule,
                &scf_options,
                &state,
                &shifts,
                super::adjoint::DEFAULT_RAW_STEP,
                &|id| !model.class_is_rigid(id),
            )?;
            (result, state, slopes)
        };
    let mut correction = vec![[0.0f64; 3]; molecule.len()];
    let mut virial = [[0.0; 3]; 3];
    network_chain(
        model,
        molecule,
        &cache,
        &energy_slopes,
        &shifts,
        &state,
        &mut correction,
        &mut virial,
    )?;
    let stress = match stress_options {
        None => None,
        Some(options) => {
            let cell = molecule.cell().ok_or_else(|| {
                GxtbError::InvalidInput("a stress needs a periodic cell".to_string())
            })?;
            let mut stress = crate::calculator::periodic_analytic_stress_from_state(
                calculator, molecule, &options, &state,
            )?;
            for a in 0..3 {
                for b in 0..3 {
                    // The outputs are rotation invariants, so their strain
                    // derivative is symmetric up to round-off.
                    stress[a][b] += 0.5 * (virial[a][b] + virial[b][a]) / cell.volume();
                }
            }
            Some(stress)
        }
    };

    let mut largest = 0.0f64;
    for (target, step) in result.gradient.iter_mut().zip(correction.iter()) {
        for axis in 0..3 {
            target[axis] += step[axis];
            largest = largest.max(step[axis].abs());
        }
    }
    Ok(ConsistentPoint {
        result,
        state,
        shifts,
        chain_max: largest,
        stress,
    })
}

/// [`consistent_calculate_routed`] with post-SCF CPCM-X.
///
/// The slopes of the energy along the shifts assume a stationary energy, and
/// `E_c[P_c] + ΔG(q[P_c])` is not stationary in the density. The gradient of
/// the restoring part, network chain included, is therefore the slope of the
/// self-consistent model's gradient in the strength of `ΔG`
/// ([`crate::solvation::restoring_strength`]). Energy and dipole moment come
/// from the post-SCF model itself; the state is the conductor's.
fn post_scf_solvated_point(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    allow_streaming: bool,
    prepared: Option<PreparedForward>,
) -> Result<ConsistentPoint> {
    use crate::solvation::restoring_strength;
    let point = |options: GeneratedScfOptions, prepared| {
        consistent_calculate_routed(
            calculator, model, molecule, options, allow_streaming, prepared, false,
        )
    };
    let mut total = point(restoring_strength::conductor(options), prepared)?;
    let slope = restoring_strength::slope(options, |options| {
        Ok(point(options.clone(), None)?.result.gradient.concat())
    })?;
    restoring_strength::add_to(total.result.gradient.iter_mut().flatten(), &slope.values);
    let mut energy_options = crate::calculator::energy_only_options(options);
    energy_options.nn_shifts = Some(total.shifts.clone());
    let (fixed, _) = calculator.calculate_with_generated_state(molecule, energy_options)?;
    total.result.energy = fixed.energy;
    total.result.dipole = fixed.dipole;
    crate::diagnostics::warning_sink::emit(&restoring_strength::note("NN-xTB gradient", &slope));
    Ok(total)
}

/// The energy of a structure on the NN surface: the shifts are predicted for
/// THIS geometry, then one energy-only SCF is converged with them.
///
/// # Errors
/// Anything the network or the SCF returns, an unconverged SCF included.
pub fn consistent_energy(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<f64> {
    let mut options = crate::calculator::energy_only_options(scf_options);
    options.nn_shifts = Some(Arc::new(model.predict(molecule)?));
    // The complete energy: the entropy of the occupations and the post-SCF
    // free energy of a solvent are added after the SCF.
    let (result, state) = calculator.calculate_with_generated_state(molecule, options)?;
    crate::calculator::require_converged_probe(&state, "NN-xTB energy")?;
    Ok(result.energy.total())
}

/// The stress `σ_αβ = (1/V) ∂E/∂ε_αβ` of a cell on the NN surface:
/// [`consistent_periodic_calculate`]'s, or for the standalone OFX exchange the
/// central difference of [`consistent_periodic_stress_numerical`] with
/// `strain_step`.
///
/// # Errors
/// As the route taken.
pub fn consistent_periodic_stress(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    strain_step: f64,
) -> Result<[[f64; 3]; 3]> {
    if molecule.cell().is_none() || standalone_ofx(scf_options) {
        return consistent_periodic_stress_numerical(
            calculator,
            model,
            molecule,
            scf_options,
            strain_step,
        );
    }
    let point = consistent_periodic_calculate(calculator, model, molecule, scf_options.clone())?;
    point
        .stress
        .ok_or_else(|| GxtbError::InvalidInput("the NN-xTB point returned no stress".to_string()))
}

/// The stress as the central difference of [`consistent_energy`] over the six
/// symmetric strains: twelve SCFs, the shifts predicted again at every
/// strained cell.
///
/// # Errors
/// No cell, a step that is not positive, or an unconverged probe.
pub fn consistent_periodic_stress_numerical(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    strain_step: f64,
) -> Result<[[f64; 3]; 3]> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "the stress of the NN-xTB energy needs a periodic cell".to_string(),
        ));
    }
    crate::calculator::stress_of_energy(molecule, strain_step, true, &|strained, label| {
        consistent_energy(calculator, model, strained, scf_options)
            .map_err(|error| crate::calculator::probe_error(error, label))
    })
}

/// The ROKS energy and its gradient CONSISTENT with the NN surface, as
/// [`consistent_calculate`] for the unrestricted one: the shifts of this
/// geometry, `∂E/∂R|_Δp` at the ROKS densities, and `(∂E/∂Δp)(dΔp/dR)`. The
/// ROKS energy is stationary in its orbitals (and occupations), so its slope
/// along a parameter is the explicit one at the ROKS densities with the ROKS
/// weighted density `W`, which the converged state carries. The last entry is
/// the largest component of the chain term.
///
/// # Errors
/// A cell; anything the ROKS gradient or the network returns.
pub fn consistent_roks_calculate(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: GeneratedScfOptions,
    gradient_tolerance: f64,
) -> Result<(
    crate::integrals::RoksReference,
    crate::integrals::RoksGradient,
    Arc<NnParameterShifts>,
    f64,
)> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "the NN-consistent ROKS gradient is molecular, like the unrestricted one".to_string(),
        ));
    }
    let (shifts, cache) = model.forward(molecule, true)?;
    let shifts = Arc::new(shifts);
    let mut options = scf_options;
    options.include_derivative_buffers = true;
    options.nn_shifts = Some(shifts.clone());
    let (generated, reference) = crate::integrals::restricted_open_shell_reference(
        calculator,
        molecule,
        &options,
        gradient_tolerance,
        crate::integrals::RoksDriver::Both,
    )?;
    if !reference.converged {
        return Err(GxtbError::InvalidInput(format!(
            "NN-consistent ROKS gradient: the reference did not converge (max |g| {:.3e})",
            reference.gradient_max
        )));
    }
    let (mut gradient, state) =
        crate::integrals::roks::roks_gradient_at_reference(calculator, &generated, &reference)?;
    let slopes = super::adjoint_analytic::energy_gradient_hybrid_from_state(
        calculator,
        molecule,
        &options,
        &state,
        &shifts,
        super::adjoint::DEFAULT_RAW_STEP,
    )?;
    let mut correction = vec![[0.0; 3]; molecule.len()];
    network_chain(
        model,
        molecule,
        &cache,
        &slopes,
        &shifts,
        &state,
        &mut correction,
        &mut [[0.0; 3]; 3],
    )?;
    let mut largest = 0.0_f64;
    for (target, step) in gradient.gradient.iter_mut().zip(&correction) {
        for axis in 0..3 {
            target[axis] += step[axis];
            largest = largest.max(step[axis].abs());
        }
    }
    Ok((reference, gradient, shifts, largest))
}

/// Atoms whose element the model was never trained on. They keep the
/// parameters of g-xTB. [`coverage_warning`] says so to the user.
pub fn uncovered_atoms(model: &NnModel, molecule: &Molecule) -> Vec<usize> {
    (0..molecule.len())
        .filter(|&atom| {
            !model
                .covered_elements
                .contains(&molecule.atoms()[atom].atomic_number)
        })
        .collect()
}

/// What a user has to know when `elements` (one atomic number per atom) holds
/// elements the model was not trained on: which ones, and what becomes of them
/// and of the atoms beside them. Nothing in the energy would say so.
pub fn coverage_warning(model: &NnModel, elements: &[u8]) -> Option<String> {
    let outside: Vec<u8> = elements
        .iter()
        .copied()
        .filter(|element| !model.covered_elements.contains(element))
        .collect();
    if outside.is_empty() {
        return None;
    }
    let mut kinds = outside.clone();
    kinds.sort_unstable();
    kinds.dedup();
    let names: Vec<String> = kinds
        .iter()
        .map(|&z| {
            crate::molecule::element_symbol(z).map_or_else(|| format!("Z={z}"), str::to_string)
        })
        .collect();
    let rest = if outside.len() == elements.len() {
        "the result is that of g-xTB without the model"
    } else {
        "the other atoms are corrected as if these were absent, which can be better or worse than \
         no correction, so compare with g-xTB without the model"
    };
    Some(format!(
        "{} of {} atoms are of elements this model was not trained on ({}): they keep the \
         parameters of g-xTB, and {rest}",
        outside.len(),
        elements.len(),
        names.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};

    use crate::nn::model::Architecture;

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water")
    }

    fn calculator() -> GxtbCalculator {
        let store =
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
        GxtbCalculator::new(store)
    }

    /// An untrained model leaves the energy EXACTLY unchanged.
    ///
    /// This is the safety property: loading a model that has learned nothing
    /// must be indistinguishable from not loading one. It is checked on the
    /// full energy through the real SCF, not on the shift table, because the
    /// question is whether the injection is inert — and the injection touches
    /// eleven parameter arrays across the basis, the SCC kernels and the
    /// classical terms.
    #[test]
    fn an_untrained_model_leaves_the_energy_exactly_unchanged() {
        let calc = calculator();
        let molecule = water();
        let model = NnModel::new(Architecture::lite(), 2024).expect("model");

        // with_model returns the materialized state; compare the same route.
        // calculate_with_generated_scf may select streaming, whose reduction
        // order has its own tolerance-based parity gate.
        let (baseline, _) = calc
            .calculate_with_generated_state(&molecule, GeneratedScfOptions::default())
            .expect("baseline");
        let (with_nn, _, shifts) =
            with_model(&calc, &model, &molecule, GeneratedScfOptions::default()).expect("nn run");

        assert_eq!(
            shifts.max_abs(),
            0.0,
            "an untrained model must predict zero"
        );
        assert_eq!(
            with_nn.energy.total().to_bits(),
            baseline.energy.total().to_bits(),
            "a zero-shift model changed the total energy from {:.17e} to {:.17e}; the \
             injection is not inert",
            baseline.energy.total(),
            with_nn.energy.total()
        );
        for atom in 0..molecule.len() {
            for axis in 0..3 {
                assert_eq!(
                    with_nn.gradient[atom][axis].to_bits(),
                    baseline.gradient[atom][axis].to_bits(),
                    "a zero-shift model changed the gradient at atom {atom} axis {axis}"
                );
            }
        }
    }

    /// A TRAINED model actually moves the energy — and moves it through every
    /// injected class.
    ///
    /// Without this the injection could be entirely decorative: the shifts get
    /// computed, stored, threaded through a view, and never read. Each class is
    /// exercised ALONE so a class whose lookup was never converted shows up as
    /// its own failure rather than being masked by the ten that work.
    #[test]
    fn every_injected_class_moves_the_energy() {
        let calc = calculator();
        let molecule = water();
        let baseline = calc
            .calculate_with_generated_scf(&molecule, GeneratedScfOptions::default())
            .expect("baseline")
            .energy
            .total();

        for entry in crate::nn::implemented_classes() {
            let mut shifts = NnParameterShifts::zeros(molecule.len(), 4);
            // Large raw outputs so the bounded shift saturates near ±s: the
            // question is whether the parameter is READ, not how sensitive the
            // energy is to it. ALTERNATING signs, not uniform: a uniform
            // electronegativity shift is an exact GAUGE mode of the EEQ solve
            // (the charge-conservation constraint absorbs any constant added
            // to every χ), and the first version of this gate reported
            // `eeqbc_chi` as unwired (ΔE = 1.4e-14 Eh) when it was in fact
            // probing an invariance. Any class could in principle carry such a
            // symmetric direction; alternation breaks them all.
            let width = entry.layout.width(molecule.len(), 4);
            let values: Vec<f64> = (0..width)
                .map(|slot| if slot % 2 == 0 { 5.0e4 } else { -5.0e4 })
                .collect();
            shifts.set(entry.id, values).expect("set");

            let mut options = GeneratedScfOptions::default();
            options.nn_shifts = Some(Arc::new(shifts));
            let shifted = calc
                .calculate_with_generated_scf(&molecule, options)
                .unwrap_or_else(|e| panic!("class '{}': {e}", entry.id))
                .energy
                .total();

            let change = (shifted - baseline).abs();
            // `spin_scale` is a closed-shell no-op by construction: the spin
            // potential is proportional to the magnetization, which is zero
            // here. Saying so explicitly is better than a fixture that hides
            // it, and better than an open-shell fixture for every class.
            if entry.id == "spin_scale" {
                assert_eq!(
                    change, 0.0,
                    "spin_scale must be exactly inert on a closed-shell system; a non-zero \
                     change means it is being applied somewhere it should not be"
                );
                continue;
            }
            assert!(
                change > 1.0e-9,
                "class '{}' (array '{}') moved the total energy by only {change:.3e} Eh with \
                 a saturated shift. Its parameter lookup was not converted to the per-atom \
                 form, so the model computes a shift that nothing reads",
                entry.id,
                entry.array
            );
        }
    }

    /// THE force gate: the consistent gradient integrates the NN energy.
    ///
    /// The finite difference on the right-hand side re-runs the NETWORK at
    /// every displaced geometry, so it carries the full `dΔp/dR` dependence;
    /// the left-hand side assembles it analytically (position VJP) on top of
    /// the fixed-shift assembly gradient. Nothing short of both halves being
    /// right — the adjoint's `∂E/∂Δp` AND the network's `dΔp/dR` — makes these
    /// two agree, and the fixed-shift gradient alone fails this gate by
    /// exactly the size of the correction term.
    ///
    /// H₂ with a unit-scale randomized model: small enough that the
    /// the force and finite-difference checks stay test-sized, coupled enough that the
    /// correction is a real number and not round-off.
    #[test]
    fn the_consistent_gradient_matches_the_fd_of_the_nn_energy() {
        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.3, 0.2, 1.4],
                },
            ],
            0,
        )
        .expect("H2");
        let mut model = NnModel::new(
            crate::nn::model::Architecture {
                layers: 1,
                lmax: 1,
                hidden_lmax: 1,
                correlation: 2,
                channels: 4,
                radial_basis: 4,
                cutoff: 8.0,
                radial_hidden: 5,
                radial_depth: 1,
                readout_hidden: 6,
                readout_mode: crate::nn::model::ReadoutMode::FinalIndependent,
                avg_neighbors: 4.0,
                global_heads: true,
                density_head: false,
            },
            5,
        )
        .expect("model");
        let mut rng = crate::nn::layers::SplitMix64::new(77);
        for slot in model.parameters.iter_mut() {
            *slot = rng.next_symmetric();
        }

        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1.0e-12;
        scf.scf.density_tolerance = 1.0e-10;
        let (result, _, shifts, largest_correction) =
            consistent_calculate(&calc, &model, &molecule, scf.clone()).expect("consistent");
        assert!(
            shifts.max_abs() > 1.0e-2,
            "the randomized model barely shifts anything ({:.3e}); the gate would not \
             exercise the chain",
            shifts.max_abs()
        );
        assert!(
            largest_correction > 1.0e-7,
            "the dΔp/dR correction is {largest_correction:.3e} Eh/bohr — too small for \
             this gate to distinguish consistent from fixed-shift forces"
        );

        let energy_at = |positions: [[f64; 3]; 2]| -> f64 {
            let atoms = vec![
                Atom {
                    atomic_number: 1,
                    position: positions[0],
                },
                Atom {
                    atomic_number: 1,
                    position: positions[1],
                },
            ];
            let displaced = Molecule::new(atoms, 0).expect("displaced");
            let (result, _, _) =
                with_model(&calc, &model, &displaced, scf.clone()).expect("displaced energy");
            result.energy.total()
        };

        let base = [molecule.atoms()[0].position, molecule.atoms()[1].position];
        let step = 1.0e-4;
        let mut worst = 0.0f64;
        for atom in 0..2 {
            for axis in 0..3 {
                let mut plus = base;
                plus[atom][axis] += step;
                let mut minus = base;
                minus[atom][axis] -= step;
                let numerical = (energy_at(plus) - energy_at(minus)) / (2.0 * step);
                worst = worst.max((result.gradient[atom][axis] - numerical).abs());
            }
        }
        assert!(
            worst <= 1.0e-7,
            "consistent NN gradient vs FD of the NN energy: worst {worst:.3e} Eh/bohr \
             (the plan's gate is 1e-7)"
        );
    }

    /// A `lite` model whose weights are one random direction scaled so the
    /// largest bounded shift on `molecule` is `target` of its bound
    /// (bisection on the scale): an untrained network's shifts are ~1e-15 of
    /// their bounds, which would make any force gate vacuous.
    fn calibrated_lite(molecule: &Molecule, species: &[u8], target: f64) -> NnModel {
        let base = NnModel::with_species(Architecture::lite(), species, 5).expect("model");
        let mut rng = crate::nn::layers::SplitMix64::new(4242);
        let direction: Vec<f64> = base
            .parameters
            .iter()
            .map(|_| rng.next_symmetric())
            .collect();
        let at = |scale: f64| {
            let mut model = base.clone();
            for (p, d) in model.parameters.iter_mut().zip(&direction) {
                *p = scale * d;
            }
            let shifts = model.predict(molecule).expect("predict");
            let mut largest = 0.0f64;
            for id in shifts.class_ids() {
                let bound = crate::nn::registry::class(id).expect("class").bound;
                for &x in shifts.raw(id).expect("class") {
                    largest = largest.max((crate::nn::bound::INNER_SCALE * x / bound).abs());
                }
            }
            (model, largest)
        };
        let (mut low, mut high) = (1.0e-3f64, 1.0e3f64);
        for _ in 0..60 {
            let middle = (low * high).sqrt();
            if at(middle).1 < target {
                low = middle;
            } else {
                high = middle;
            }
        }
        at((low * high).sqrt()).0
    }

    /// design §12 (NN-xTB performance) step 2: the streamed consistent gradient (contracted
    /// mechanism-B/C slopes) is the materialized one (Jet slopes), on
    /// distorted water and caffeine with a randomized `lite` model — two
    /// analytic routes, differing only through their SCF solves. Bars, set
    /// before the run: energies within 1e-10 Eh, gradients within 1e-8 of the
    /// largest component; the network correction must be a real number
    /// (> 1e-7 Eh/bohr) or the gate would not see the slopes at all. The model
    /// is calibrated on caffeine to a largest shift of 0.3 of its bound (the
    /// first run used raw weights of 0.05 and was vacuous: correction 2e-19).
    #[test]
    fn the_streamed_consistent_gradient_is_the_materialized_one() {
        let calc = calculator();
        let distorted = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.031, -0.017, -0.121],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.214, 1.711, 1.152],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.203, 1.902, -0.935],
                },
            ],
            0,
        )
        .expect("distorted water");
        let caffeine = Molecule::from_xyz_file(
            "validation/oracle/parity_cases/caffeine.xyz",
            crate::molecule::CoordinateUnit::Angstrom,
        )
        .expect("caffeine");
        let model = calibrated_lite(&caffeine, &[1, 6, 7, 8], 0.3);
        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1.0e-12;
        scf.scf.density_tolerance = 1.0e-10;
        for (name, molecule) in [("water", distorted), ("caffeine", caffeine)] {
            assert!(
                super::streams_consistently(&calc, &molecule, &scf),
                "[{name}] the gate must exercise the streamed route"
            );
            let started = std::time::Instant::now();
            let (streamed, _, shifts, correction) =
                consistent_calculate(&calc, &model, &molecule, scf.clone()).expect("streamed");
            let streamed_time = started.elapsed().as_secs_f64();
            let started = std::time::Instant::now();
            let (materialized, _, _, _) =
                consistent_calculate_materialized(&calc, &model, &molecule, scf.clone())
                    .expect("materialized");
            let materialized_time = started.elapsed().as_secs_f64();
            let scale = materialized
                .gradient
                .iter()
                .flat_map(|row| row.iter())
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            let worst = streamed
                .gradient
                .iter()
                .zip(materialized.gradient.iter())
                .flat_map(|(a, b)| (0..3).map(move |axis| (a[axis] - b[axis]).abs()))
                .fold(0.0_f64, f64::max);
            let de = (streamed.energy.total() - materialized.energy.total()).abs();
            eprintln!(
                "[{name}] streamed {streamed_time:.3} s vs materialized {materialized_time:.3} s; \
                 max|Δp| {:.3e}, correction {correction:.3e} Eh/bohr, |ΔE| {de:.3e}, \
                 max|Δg| {worst:.3e} of {scale:.3e}",
                shifts.max_abs()
            );
            assert!(
                correction > 1.0e-7,
                "[{name}] vacuous: correction {correction:.3e}"
            );
            assert!(de <= 1.0e-10, "[{name}] energies differ by {de:.3e} Eh");
            assert!(
                worst <= 1.0e-8 * scale,
                "[{name}] streamed vs materialized consistent gradient: {worst:.3e} of {scale:.3e}"
            );
        }
    }

    /// The ROKS gradient follows the shifts of the geometry: its chain term is
    /// not negligible, and the sum is the difference of the shifted energy.
    #[test]
    fn the_roks_force_follows_the_network_shifts() {
        let calc = calculator();
        let at = |step: [f64; 2]| {
            let atoms = [
                (6, [0.0, 0.0, 0.0]),
                (1, [0.0, 1.881 + step[0], 0.780]),
                (1, [0.0945, -1.881, 0.780 + step[1]]),
            ]
            .map(|(atomic_number, position)| Atom {
                atomic_number,
                position,
            });
            Molecule::with_charge_and_multiplicity(atoms.to_vec(), 0, 3).expect("methylene")
        };
        let model = calibrated_lite(&at([0.0; 2]), &[1, 6], 0.3);
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-13;
        options.scf.density_tolerance = 1.0e-11;
        options.scf.residual_tolerance = 1.0e-10;
        let run = |step: [f64; 2]| {
            super::consistent_roks_calculate(&calc, &model, &at(step), options.clone(), 1.0e-10)
                .expect("ROKS under the network")
        };
        let (_, gradient, _, largest) = run([0.0; 2]);
        assert!(largest > 1.0e-7, "vacuous: chain term {largest:.3e}");
        for (index, analytic) in [gradient.gradient[1][1], gradient.gradient[2][2]]
            .into_iter()
            .enumerate()
        {
            let difference = |h: f64| {
                let mut step = [0.0; 2];
                step[index] = h;
                let plus = run(step).1.energy_total;
                step[index] = -h;
                (plus - run(step).1.energy_total) / (2.0 * h)
            };
            let numeric = (4.0 * difference(2.0e-3) - difference(4.0e-3)) / 3.0;
            eprintln!(
                "ROKS under the network: chain term {largest:.3e}, error {:.3e}",
                (numeric - analytic).abs()
            );
            assert!((numeric - analytic).abs() < 3.0e-8);
        }
    }

    /// An open-shell system is where `spin_scale` must matter.
    ///
    /// The closed-shell gate above proves it is inert there; this proves it is
    /// not inert everywhere, which is the other half of the claim.
    #[test]
    fn the_spin_class_moves_an_open_shell_energy() {
        let calc = calculator();
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 1.834],
                },
            ],
            0,
            2,
        )
        .expect("hydroxyl radical");

        let baseline = calc
            .calculate_with_generated_scf(&molecule, GeneratedScfOptions::default())
            .expect("baseline")
            .energy
            .total();

        let mut shifts = NnParameterShifts::zeros(molecule.len(), 4);
        shifts.set("spin_scale", vec![5.0e4, 5.0e4]).expect("set");
        let mut options = GeneratedScfOptions::default();
        options.nn_shifts = Some(Arc::new(shifts));
        let shifted = calc
            .calculate_with_generated_scf(&molecule, options)
            .expect("shifted")
            .energy
            .total();

        assert!(
            (shifted - baseline).abs() > 1.0e-9,
            "spin_scale moved an OPEN-SHELL energy by only {:.3e} Eh; its lookup is not \
             reaching the spin coupling",
            (shifted - baseline).abs()
        );
    }

    /// The warning names the elements once each, counts atoms, and tells apart a
    /// structure with trained atoms from one without.
    #[test]
    fn the_coverage_warning_names_what_is_outside_the_training() {
        let mut model = NnModel::new(Architecture::lite(), 0).expect("model");
        model.covered_elements = vec![1, 8, 17];
        let warning = |elements: &[u8]| coverage_warning(&model, elements);
        assert_eq!(warning(&[8, 1, 1]), None);
        assert_eq!(warning(&[]), None);
        let mixed = warning(&[22, 17, 17, 9, 17, 22]).expect("warning");
        assert!(mixed.starts_with("3 of 6 atoms"), "{mixed}");
        assert!(mixed.contains("(F, Ti)"), "{mixed}");
        assert!(mixed.contains("as if these were absent"), "{mixed}");
        let alone = warning(&[9, 9]).expect("warning");
        assert!(alone.starts_with("2 of 2 atoms"), "{alone}");
        assert!(alone.contains("g-xTB without the model"), "{alone}");
        assert!(!alone.contains("other atoms"), "{alone}");
    }
}
