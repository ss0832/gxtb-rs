// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! EXCITED-STATE geometry optimization (design §11e): the L-BFGS minimizer of
//! [`crate::optimizer`] driven by the ANALYTIC excited-state gradient of
//! [`super::excited_state_gradient`], with the root FOLLOWED rather than
//! re-indexed at every step.
//!
//! # Why the root has to be tracked, and what tracking means here
//!
//! An excited state is selected by INDEX into an energy-ordered spectrum, and
//! that index is not a label for a state: two roots that cross during the
//! optimization swap indices, and a run that kept minimizing "root 1" would
//! walk off the surface it started on and converge to a stationary point of
//! a different state — silently, with a perfectly converged gradient.
//!
//! Compare physical transition densities to follow the same state. The
//! particle and hole orbitals use the cross-geometry AO overlap, and each
//! transition is normalized in its own AO metric. The absolute overlap is
//! invariant to individual orbital phases when the amplitudes are transformed
//! with the orbitals. The largest overlap selects the root before its
//! gradient is calculated. A change in root index is recorded, and a low
//! overlap triggers the caller's warning or refusal policy.
//!
//! The spin-resolved particle–hole matrix is C_v V C_oᵀ (V = X for TDA,
//! V = X + Y for RPA). The overlap of two such matrices is their
//! Hilbert–Schmidt product in the common real-space one-particle metric,
//! with rectangular AO overlaps on the particle and hole sides. This is
//! a transition-density similarity for state homing. The construction
//! uses the electron–hole representation of [Plasser et al.](https://doi.org/10.1063/1.4885819) and the cross-geometry AO overlap
//! described by [Plasser et al.](https://doi.org/10.1021/acs.jctc.5b01148).
//!
//! Both the step-to-step overlap and the overlap with the INITIAL state are
//! reported, because a slow rotation of the character over many steps shows
//! in the second and not in the first.
//!
//! # What the converged report carries
//!
//! The excited-state total energy `E₀ + ω` and its two parts; the vertical
//! excitation energy at the optimized excited geometry; and — when the caller
//! also optimized the ground state and passed its energy — the ADIABATIC
//! excitation energy `E_ex(R_ex) − E_0(R_0)`, which is the quantity an
//! emission or 0–0 comparison needs and which a vertical number is routinely
//! mistaken for. The step table is the optimizer's own
//! ([`crate::optimizer::LbfgsIteration`]) with the excited-state columns
//! added.
//!
//! # Periodic cells
//!
//! The atoms relax in the FIXED input cell. The transition overlaps are taken
//! per cell: the AO overlap between two geometries is the Γ sum
//! `Σ_T ⟨μ(R)|ν(R' + T)⟩`, the periodic counterpart of the rectangular
//! overlap, under which a normalized Γ transition has unit norm. A k mesh is
//! its Born–von Kármán supercell, whose atoms relax independently: the SCF
//! runs at Γ of that supercell, because the k-split solver needs every
//! replica at its lattice position.
//!
//! # Refusals
//!
//! Whatever [`super::excited_state_gradient`] itself refuses — the
//! antisym-exchange research flag. It is surfaced BEFORE the optimization
//! starts, on the input geometry, so a refusal costs one SCF rather than a
//! trajectory.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::features::ReportLog;
use crate::formula::{overlap_cgto, spherical_overlap_from_cartesian};
use crate::integrals::{
    AES_SCREEN_LN_TOL, GeneratedScfOptions, GeneratedScfState, ShellBasis, aes_moment_image_cutoff,
    shell_pair_overlap_negligible,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::optimizer::{
    GeometryOptimizationResult, LbfgsIteration, LbfgsOptions, optimize_molecule_with_observer,
};

use crate::periodic::neighbors::pair_margin_positions;
use crate::periodic::{Lattice, lattice_translations_within};
use rayon::prelude::*;

use super::TdOptions;
use super::gradient::solve_excited_state_gradient;

/// Options of an excited-state optimization.
#[derive(Clone, Debug)]
pub struct ExcitedStateOptimizationOptions {
    /// The root to optimize, 0-based, AT THE INITIAL GEOMETRY. After the
    /// first step the state is selected by its physical transition overlap.
    pub state_index: usize,
    /// The TD solve at every step. `n_states` must exceed `state_index`;
    /// solving a few extra roots is what makes crossings visible.
    pub td: TdOptions,
    /// The L-BFGS controls.
    pub lbfgs: LbfgsOptions,
    /// The smallest `|⟨X_k, X_ref⟩|` that still counts as "the same state".
    ///
    /// Below it the run reports that the ROOT CHARACTER CHANGED. The default
    /// `0.8` is loose enough to survive the amplitude rotation of an ordinary
    /// step and tight enough that an avoided crossing is not mistaken for
    /// one.
    pub tracking_threshold: f64,
    /// Refuse (rather than report and continue) when the best overlap falls
    /// below [`Self::tracking_threshold`].
    pub refuse_on_lost_tracking: bool,
    /// The optimized GROUND-state energy (Eh), when the caller optimized it
    /// too. Supplying it is what lets the report give an ADIABATIC excitation
    /// energy instead of only a vertical one.
    pub ground_state_minimum: Option<f64>,
}

impl Default for ExcitedStateOptimizationOptions {
    fn default() -> Self {
        Self {
            state_index: 0,
            td: TdOptions::default(),
            lbfgs: LbfgsOptions::default(),
            tracking_threshold: 0.8,
            refuse_on_lost_tracking: false,
            ground_state_minimum: None,
        }
    }
}

/// One accepted optimizer step, with what the root did.
#[derive(Clone, Debug, PartialEq)]
pub struct ExcitedStateStep {
    /// The optimizer's own iteration record (energy = `E₀ + ω`).
    pub iteration: LbfgsIteration,
    /// The root index whose gradient was taken at this geometry.
    pub followed_root: usize,
    /// `|⟨X, X_prev⟩|` of the followed root against the PREVIOUS step.
    pub overlap_previous: f64,
    /// `|⟨X, X_initial⟩|` of the followed root against the starting state.
    pub overlap_initial: f64,
    /// The followed index differs from the previous step's: the roots
    /// crossed.
    pub crossed: bool,
    /// `ω` of the followed root (Eh).
    pub excitation_energy: f64,
}

/// A converged (or exhausted) excited-state optimization.
#[derive(Clone, Debug)]
pub struct ExcitedStateOptimizationResult {
    /// Electronic transition dipole of the selected input-geometry root, in atomic units.
    pub initial_transition_dipole: [f64; 3],
    /// The optimized geometry.
    pub molecule: Molecule,
    /// `E₀ + ω` at the optimum (Eh).
    pub total_energy: f64,
    /// `E₀` at the optimized EXCITED geometry (Eh).
    pub ground_energy: f64,
    /// `ω` at the optimized excited geometry (Eh) — the VERTICAL emission
    /// energy from that geometry, not an adiabatic one.
    pub excitation_energy: f64,
    /// Adiabatic gap (Eh), when the excited optimization converged and
    /// the caller provided the ground-state minimum energy.
    pub adiabatic_excitation_energy: Option<f64>,
    /// The excited-state total gradient at the optimum (Eh/bohr).
    pub gradient: Vec<[f64; 3]>,
    /// The root index the optimization ended on.
    pub final_root: usize,
    /// L-BFGS and the electronic response solves converged.
    pub converged: bool,
    /// Steps taken.
    pub iterations: usize,
    /// The step table.
    pub history: Vec<ExcitedStateStep>,
    /// One line per crossing or character change, in order.
    pub root_changes: Vec<String>,
    /// Every line a report printer emits, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that is a warning.
    pub warnings: Vec<String>,
}

type TransitionDensity = Vec<Matrix>;

#[derive(Clone)]
struct TrackedTransition {
    shells: Vec<ShellBasis>,
    /// The fixed cell of a periodic run.
    cell: Option<Lattice>,
    normalized: TransitionDensity,
}

impl TrackedTransition {
    fn new(generated: &GeneratedScfState, density: TransitionDensity) -> Result<Self> {
        let shells = &generated.scc_potential.shells;
        let cell = generated.scc_potential.molecule.cell();
        let overlap = rectangular_overlap(shells, shells, cell)?;
        Ok(Self {
            shells: shells.clone(),
            cell: cell.cloned(),
            normalized: normalize_transition(density, &overlap)?,
        })
    }
}

/// The AO overlap between two geometries, whose contracted AO bases may
/// differ: `⟨μ|ν⟩` on a molecule and the Γ sum `Σ_T ⟨μ|ν + T⟩` on a cell.
fn rectangular_overlap(
    left: &[ShellBasis],
    right: &[ShellBasis],
    cell: Option<&Lattice>,
) -> Result<Matrix> {
    let count = |shells: &[ShellBasis]| {
        shells
            .last()
            .map_or(0, |shell| shell.ao_offset + shell.ao_count)
    };
    let translations: Vec<[f64; 3]> = match cell {
        None => vec![[0.0; 3]],
        Some(cell) => {
            let cutoff = aes_moment_image_cutoff(left).max(aes_moment_image_cutoff(right));
            let centers: Vec<[f64; 3]> = left.iter().chain(right).map(|s| s.center).collect();
            lattice_translations_within(cell, cutoff, pair_margin_positions(cell, &centers))?
                .iter()
                .map(|image| image.translation)
                .collect()
        }
    };
    let left_functions: Vec<_> = left
        .iter()
        .map(|shell| shell.cartesian_functions(&shell.coefficients))
        .collect();
    let pair_block = |l: usize, r: usize| -> Result<Matrix> {
        let mut cartesian = Matrix::zeros(
            left_functions[l].len(),
            right[r].cartesian_functions(&right[r].coefficients).len(),
        );
        let mut shifted = right[r].clone();
        for translation in &translations {
            for axis in 0..3 {
                shifted.center[axis] = right[r].center[axis] + translation[axis];
            }
            let r2: f64 = (0..3)
                .map(|axis| (left[l].center[axis] - shifted.center[axis]).powi(2))
                .sum();
            if cell.is_some()
                && shell_pair_overlap_negligible(&left[l], &shifted, r2, AES_SCREEN_LN_TOL)
            {
                continue;
            }
            let right_functions = shifted.cartesian_functions(&shifted.coefficients);
            for (i, bra) in left_functions[l].iter().enumerate() {
                for (j, ket) in right_functions.iter().enumerate() {
                    cartesian[(i, j)] += overlap_cgto(bra, ket)?;
                }
            }
        }
        spherical_overlap_from_cartesian(
            &cartesian,
            left[l].angular_momentum,
            right[r].angular_momentum,
        )
    };
    let pairs: Vec<(usize, usize)> = (0..left.len())
        .flat_map(|l| (0..right.len()).map(move |r| (l, r)))
        .collect();
    let blocks: Vec<Matrix> = pairs
        .par_iter()
        .map(|&(l, r)| pair_block(l, r))
        .collect::<Result<_>>()?;
    let mut overlap = Matrix::zeros(count(left), count(right));
    for (&(l, r), block) in pairs.iter().zip(&blocks) {
        for i in 0..block.nrows() {
            for j in 0..block.ncols() {
                overlap[(left[l].ao_offset + i, right[r].ao_offset + j)] = block[(i, j)];
            }
        }
    }
    Ok(overlap)
}

fn normalize_transition(
    mut density: TransitionDensity,
    overlap: &Matrix,
) -> Result<TransitionDensity> {
    let norm_squared = transition_product(&density, &density, overlap, &overlap.transpose())?;
    if !norm_squared.is_finite() || norm_squared <= 0.0 {
        return Err(GxtbError::InvalidInput(
            "excited-state tracking: the transition density has no finite positive AO norm".into(),
        ));
    }
    let inverse_norm = norm_squared.sqrt().recip();
    for matrix in &mut density {
        *matrix = matrix.scaled(inverse_norm);
    }
    Ok(density)
}

fn transition_product(
    left: &[Matrix],
    right: &[Matrix],
    overlap: &Matrix,
    reverse: &Matrix,
) -> Result<f64> {
    if left.len() != right.len() {
        return Err(GxtbError::InvalidInput(
            "excited-state tracking: the spin channel layout changed".into(),
        ));
    }
    let mut product = 0.0;
    for (bra, ket) in left.iter().zip(right) {
        let projected = overlap.mul(ket)?.mul(reverse)?;
        product += bra.trace_product(&projected)?;
    }
    Ok(product)
}

fn overlap_score(
    left: &[Matrix],
    right: &[Matrix],
    overlap: &Matrix,
    reverse: &Matrix,
) -> Result<f64> {
    let score = transition_product(left, right, overlap, reverse)?.abs();
    if !score.is_finite() || score > 1.0 + 1.0e-9 {
        return Err(GxtbError::InvalidInput(format!(
            "excited-state tracking: normalized AO overlap {score} is outside [0,1]"
        )));
    }
    Ok(score.min(1.0))
}

struct RootMatch {
    root: usize,
    transition: TrackedTransition,
    overlap_previous: f64,
    overlap_initial: f64,
}

fn match_transitions(
    generated: &GeneratedScfState,
    candidates: Vec<TransitionDensity>,
    previous: &TrackedTransition,
    initial: &TrackedTransition,
    preferred: usize,
) -> Result<RootMatch> {
    let shells = &generated.scc_potential.shells;
    let cell = previous.cell.as_ref();
    let metric = rectangular_overlap(shells, shells, cell)?;
    let cross = rectangular_overlap(&previous.shells, shells, cell)?;
    let reverse = cross.transpose();
    let mut best = None;
    for (root, density) in candidates.into_iter().enumerate() {
        let normal = normalize_transition(density, &metric)?;
        let score = overlap_score(&previous.normalized, &normal, &cross, &reverse)?;
        if best.as_ref().is_none_or(|(index, old, _)| {
            score > *old || (score == *old && root == preferred && *index != preferred)
        }) {
            best = Some((root, score, normal));
        }
    }
    let (root, overlap_previous, normalized) = best.ok_or_else(|| {
        GxtbError::InvalidInput("excited-state tracking: the TD spectrum is empty".into())
    })?;
    let cross_initial = rectangular_overlap(&initial.shells, shells, cell)?;
    let overlap_initial = overlap_score(
        &initial.normalized,
        &normalized,
        &cross_initial,
        &cross_initial.transpose(),
    )?;
    Ok(RootMatch {
        root,
        transition: TrackedTransition {
            shells: shells.clone(),
            cell: previous.cell.clone(),
            normalized,
        },
        overlap_previous,
        overlap_initial,
    })
}

/// The refusals that can be answered from the input alone, before any SCF.
fn check_supported(options: &ExcitedStateOptimizationOptions) -> Result<()> {
    if options.td.n_states <= options.state_index {
        return Err(GxtbError::InvalidInput(format!(
            "excited-state optimization: root {} was requested but only {} state(s) are \
             solved; raise TdOptions::n_states (solving a few extra roots is also what makes \
             a crossing visible)",
            options.state_index, options.td.n_states
        )));
    }
    if !(0.0..=1.0).contains(&options.tracking_threshold) {
        return Err(GxtbError::InvalidInput(format!(
            "excited-state optimization: the tracking threshold must be in 0..=1, got {}",
            options.tracking_threshold
        )));
    }
    Ok(())
}

/// Optimize the geometry of one excited state (module docs).
///
/// One SCF, TD spectrum and selected-root Z-vector are used for each
/// optimizer evaluation, including when the selected root changes index. A
/// periodic cell is held fixed; with a k mesh `molecule` is its supercell.
///
/// # Errors
/// A root above `td.n_states`, a tracking
/// threshold outside `0..=1`; whatever
/// [`super::excited_state_gradient`] refuses (surfaced on the FIRST geometry,
/// before the trajectory); a lost root when
/// [`ExcitedStateOptimizationOptions::refuse_on_lost_tracking`]; any SCF, TD
/// or response-solver error.
pub fn optimize_excited_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ExcitedStateOptimizationOptions,
) -> Result<ExcitedStateOptimizationResult> {
    optimize_excited_state_with_observer(calculator, molecule, scf_options, options, |_, _, _| {
        Ok(())
    })
}

/// [`optimize_excited_state`] with a per-step observer — the hook the
/// trajectory writer uses, with the SAME signature the ground-state
/// optimizer's observer has, so `--opt-traj` needs no second code path.
pub fn optimize_excited_state_with_observer<O>(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ExcitedStateOptimizationOptions,
    observer: O,
) -> Result<ExcitedStateOptimizationResult>
where
    O: FnMut(&LbfgsIteration, &Molecule, &[[f64; 3]]) -> Result<()>,
{
    optimize_excited_state_with_driver(
        calculator,
        molecule,
        scf_options,
        options,
        observer,
        |molecule, options, evaluate, accept| {
            optimize_molecule_with_observer(molecule, options, evaluate, accept)
        },
    )
}

type GeometryEvaluator<'a> = dyn FnMut(&Molecule) -> Result<(f64, Vec<[f64; 3]>)> + 'a;
type GeometryObserver<'a> = dyn FnMut(&LbfgsIteration, &Molecule, &[[f64; 3]]) -> Result<()> + 'a;

fn optimize_excited_state_with_driver<O, D>(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ExcitedStateOptimizationOptions,
    mut observer: O,
    drive: D,
) -> Result<ExcitedStateOptimizationResult>
where
    O: FnMut(&LbfgsIteration, &Molecule, &[[f64; 3]]) -> Result<()>,
    D: FnOnce(
        &Molecule,
        &LbfgsOptions,
        &mut GeometryEvaluator<'_>,
        &mut GeometryObserver<'_>,
    ) -> Result<GeometryOptimizationResult>,
{
    check_supported(options)?;
    let mut scf_options = scf_options.clone();
    scf_options.kpoint_grid = None;
    let scf_options = &scf_options;
    let mut log = ReportLog::new();

    // The reference state, at the INPUT geometry. This call also surfaces
    // every refusal of the gradient itself (the antisym-exchange flag) for
    // the cost of one SCF rather than a trajectory.
    let mut initial_transition = None;
    let (initial_spectrum, initial_gradient) = solve_excited_state_gradient(
        calculator,
        molecule,
        scf_options,
        &options.td,
        options.state_index,
        Some(&mut |generated, candidates| {
            let density = candidates.into_iter().nth(options.state_index).ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "excited-state optimization: root {} is absent from the initial TD spectrum",
                    options.state_index,
                ))
            })?;
            initial_transition = Some(TrackedTransition::new(generated, density)?);
            Ok(options.state_index)
        }),
    )?;
    let initial_transition = initial_transition.expect("initial root selected");
    let initial_state = initial_spectrum
        .states
        .get(options.state_index)
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "excited-state optimization: root {} is not among the {} converged states",
                options.state_index,
                initial_spectrum.states.len()
            ))
        })?;
    log.say(String::new());
    log.say(format!(
        "excited-state optimization: root {} at the input geometry, omega = {:.6} Eh \
         ({:.4} eV), {} root(s) solved per step",
        options.state_index,
        initial_state.omega,
        initial_state.omega_ev(),
        initial_spectrum.states.len()
    ));
    if let Some(dominant) = initial_state.dominant.first() {
        log.say(format!(
            "  starting character  = {} -> {} (amplitude {:+.3}); the state is followed by \
             its AO transition-density overlap",
            dominant.from, dominant.to, dominant.amplitude
        ));
    }
    if initial_spectrum.states.len() == options.state_index + 1 {
        log.warn(
            "  WARNING: exactly as many roots are solved as are needed to reach the \
             requested one, so a crossing with a HIGHER state cannot be seen; raise \
             TdOptions::n_states to make the tracking meaningful"
                .to_string(),
        );
    }
    // The previous state is the last accepted geometry. A line-search trial
    // can be rejected after evaluation and must never advance this reference.
    let accepted = std::cell::RefCell::new((options.state_index, initial_transition.clone()));
    let mut steps: Vec<ExcitedStateStep> = Vec::new();
    let mut root_changes: Vec<String> = Vec::new();
    struct TrialState {
        root: usize,
        transition: TrackedTransition,
        overlap_previous: f64,
        overlap_initial: f64,
        crossed: bool,
        omega: f64,
        changes: Vec<String>,
        converged: bool,
        warnings: Vec<String>,
    }
    let pending = std::cell::Cell::new(None::<TrialState>);
    let mut converged_solves = initial_gradient.converged;
    let mut solver_warnings = initial_gradient.warnings;

    let mut evaluate = |trial: &Molecule| -> Result<(f64, Vec<[f64; 3]>)> {
        let previous = accepted.borrow();
        let current_root = previous.0;
        let mut tracked = None;
        let (_, gradient) = solve_excited_state_gradient(
            calculator,
            trial,
            scf_options,
            &options.td,
            current_root,
            Some(&mut |generated, candidates| {
                let result = match_transitions(
                    generated,
                    candidates,
                    &previous.1,
                    &initial_transition,
                    current_root,
                )?;
                let index = result.root;
                tracked = Some(result);
                Ok(index)
            }),
        )?;
        let RootMatch {
            root: best,
            transition,
            overlap_previous,
            overlap_initial,
        } = tracked.expect("trial root selected");
        let crossed = best != current_root;
        let mut changes = Vec::new();
        if crossed {
            changes.push(format!(
                "root crossing: the state followed from index {current_root} is now index \
                 {best} (AO transition overlap {overlap_previous:.4})"
            ));
        }
        if overlap_previous < options.tracking_threshold {
            let line = format!(
                "root CHARACTER CHANGED: the best physical transition overlap with the previous step is \
                 {overlap_previous:.4}, below the tracking threshold {:.2}; the state being \
                 optimized is no longer the one the run started on",
                options.tracking_threshold
            );
            if options.refuse_on_lost_tracking {
                return Err(GxtbError::InvalidInput(format!(
                    "excited-state optimization: {line}"
                )));
            }
            changes.push(line);
        }
        pending.set(Some(TrialState {
            root: best,
            transition,
            overlap_previous,
            overlap_initial,
            crossed,
            omega: gradient.excitation_energy,
            changes,
            converged: gradient.converged,
            warnings: gradient.warnings,
        }));
        Ok((gradient.total_energy, gradient.total_gradient))
    };

    let optimization = drive(
        molecule,
        &options.lbfgs,
        &mut evaluate,
        &mut |iteration, trial, gradient| {
            if let Some(state) = pending.take() {
                accepted.replace((state.root, state.transition));
                converged_solves &= state.converged;
                for warning in state.warnings {
                    if !solver_warnings.contains(&warning) {
                        solver_warnings.push(warning);
                    }
                }
                root_changes.extend(state.changes);
                steps.push(ExcitedStateStep {
                    iteration: iteration.clone(),
                    followed_root: state.root,
                    overlap_previous: state.overlap_previous,
                    overlap_initial: state.overlap_initial,
                    crossed: state.crossed,
                    excitation_energy: state.omega,
                });
            }
            observer(iteration, trial, gradient)
        },
    )?;

    // The final numbers come from a solve AT the optimized geometry, not
    // from the last trial the line search happened to reject.
    let (current_root, reference) = accepted.into_inner();
    let mut tracked = None;
    let (_, final_gradient) = solve_excited_state_gradient(
        calculator,
        &optimization.molecule,
        scf_options,
        &options.td,
        current_root,
        Some(&mut |generated, candidates| {
            let result = match_transitions(
                generated,
                candidates,
                &reference,
                &initial_transition,
                current_root,
            )?;
            let index = result.root;
            tracked = Some(result);
            Ok(index)
        }),
    )?;
    let RootMatch {
        root: final_root,
        overlap_initial: final_overlap,
        ..
    } = tracked.expect("final root selected");
    if final_root != current_root {
        root_changes.push(format!(
            "root crossing at the optimized geometry: index {current_root} -> {final_root}"
        ));
    }
    converged_solves &= final_gradient.converged;
    for warning in &final_gradient.warnings {
        if !solver_warnings.contains(warning) {
            solver_warnings.push(warning.clone());
        }
    }

    let final_gradient_rms = (final_gradient
        .total_gradient
        .iter()
        .flatten()
        .map(|value| value * value)
        .sum::<f64>()
        / (3 * optimization.molecule.len()) as f64)
        .sqrt();
    let final_stationary = final_gradient_rms.is_finite()
        && final_gradient_rms <= options.lbfgs.gradient_rms_tolerance;
    if optimization.converged && !final_stationary {
        log.warn(format!(
            "  WARNING: the final followed root has a gradient RMS of {final_gradient_rms:.3e} Eh/bohr, above the stationarity tolerance"
        ));
    }
    let converged = optimization.converged && converged_solves && final_stationary;
    let adiabatic = options
        .ground_state_minimum
        .filter(|_| converged)
        .map(|minimum| final_gradient.total_energy - minimum);

    log.say(format!(
        "  {} step(s), L-BFGS {}",
        optimization.iterations,
        if optimization.converged {
            "converged"
        } else {
            "NOT converged"
        }
    ));
    log.say(format!(
        "  E(excited)          = {:.10} Eh  =  E0 {:.10} + omega {:.10}",
        final_gradient.total_energy, final_gradient.ground_energy, final_gradient.excitation_energy
    ));
    log.say(format!(
        "  vertical omega at the optimized EXCITED geometry = {:.6} Eh ({:.4} eV) — this is \
         an EMISSION-side vertical gap, not an adiabatic one",
        final_gradient.excitation_energy,
        final_gradient.excitation_energy * crate::response::HARTREE_TO_EV
    ));
    match adiabatic {
        Some(value) => log.say(format!(
            "  adiabatic excitation = {value:.6} Eh ({:.4} eV) = E_ex(R_ex) − E_0(R_0), with \
             the optimized ground-state energy the caller supplied",
            value * crate::response::HARTREE_TO_EV
        )),
        None if options.ground_state_minimum.is_some() => log.say(
            "  adiabatic excitation = NOT REPORTED: the excited-state optimization or its \
             electronic response did not converge"
                .to_string(),
        ),
        None => log.say(
            "  adiabatic excitation = NOT REPORTED: the optimized ground-state energy was \
             not supplied, and E_ex(R_ex) − E_0(R_ex) would be the emission gap, not the \
             adiabatic one"
                .to_string(),
        ),
    }
    log.say(format!(
        "  final root          = {final_root} (overlap with the starting state \
         {final_overlap:.4})"
    ));
    if root_changes.is_empty() {
        log.say("  root tracking       = no crossing and no character change".to_string());
    } else {
        for line in &root_changes {
            log.warn(format!("  WARNING: {line}"));
        }
    }
    if final_overlap < options.tracking_threshold {
        log.warn(format!(
            "  WARNING: the optimized state overlaps the STARTING state by only \
             {final_overlap:.4}; the character drifted over the trajectory even if no single \
             step crossed"
        ));
    }
    if !converged_solves {
        log.warn(
            "  WARNING [response] a reference SCF or Z-vector solve behind this trajectory \
             did not converge. The trajectory inherits that verdict"
                .to_string(),
        );
    }
    for warning in &solver_warnings {
        log.warn(format!("  {warning}"));
    }

    let (messages, warnings) = log.into_parts();
    Ok(ExcitedStateOptimizationResult {
        initial_transition_dipole: initial_state.transition_dipole,
        molecule: optimization.molecule,
        total_energy: final_gradient.total_energy,
        ground_energy: final_gradient.ground_energy,
        excitation_energy: final_gradient.excitation_energy,
        adiabatic_excitation_energy: adiabatic,
        gradient: final_gradient.total_gradient.clone(),
        final_root,
        converged,
        iterations: optimization.iterations,
        history: steps,
        root_changes,
        messages,
        warnings,
    })
}

#[cfg(test)]
mod tracking_tests {
    use super::*;

    #[test]
    fn individual_orbital_phases_leave_the_followed_transition_unchanged() {
        let weight = std::f64::consts::FRAC_1_SQRT_2;
        let initial = [weight, weight];
        let same_in_new_phase = [weight, -weight];
        let other_in_new_phase = [weight, weight];
        let mo_dot = |candidate: [f64; 2]| {
            initial
                .iter()
                .zip(candidate)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .abs()
        };
        assert!(mo_dot(same_in_new_phase) < mo_dot(other_in_new_phase));

        let metric = Matrix::identity(3);
        let physical_density = |amplitudes: [f64; 2], orbital_phases: [f64; 2]| {
            let mut matrix = Matrix::zeros(3, 3);
            for i in 0..2 {
                matrix[(i + 1, 0)] = amplitudes[i] * orbital_phases[i];
            }
            normalize_transition(vec![matrix], &metric).unwrap()
        };
        let initial = physical_density(initial, [1.0, 1.0]);
        let same = physical_density(same_in_new_phase, [1.0, -1.0]);
        let other = physical_density(other_in_new_phase, [1.0, -1.0]);
        assert!((overlap_score(&initial, &same, &metric, &metric).unwrap() - 1.0).abs() < 1e-14);
        assert!(overlap_score(&initial, &other, &metric, &metric).unwrap() < 1e-14);
    }

    #[test]
    fn order_of_rejected_trials_does_not_change_the_accepted_root_or_gradient() {
        use crate::molecule::Atom;
        use crate::parameters::ParameterStore;

        let molecule = |distance| {
            Molecule::new(
                vec![
                    Atom {
                        atomic_number: 8,
                        position: [0.02, 0.03, 0.11],
                    },
                    Atom {
                        atomic_number: 1,
                        position: [distance, 1.10, -0.17],
                    },
                    Atom {
                        atomic_number: 1,
                        position: [-1.55, 1.07, 0.16],
                    },
                ],
                0,
            )
            .unwrap()
        };
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let starting = molecule(1.45);
        let accepted_geometry = molecule(1.49);
        let scf = GeneratedScfOptions::default();
        let options = ExcitedStateOptimizationOptions {
            td: TdOptions {
                n_states: 3,
                ..TdOptions::default()
            },
            ..ExcitedStateOptimizationOptions::default()
        };
        let run = |rejected: [f64; 2]| {
            optimize_excited_state_with_driver(
                &calculator,
                &starting,
                &scf,
                &options,
                |_, _, _| Ok(()),
                |initial, _, evaluate, accept| {
                    let row = |iteration, energy, gradient: &[[f64; 3]]| LbfgsIteration {
                        iteration,
                        energy,
                        gradient_rms: (gradient.iter().flatten().map(|x| x * x).sum::<f64>()
                            / (3 * gradient.len()) as f64)
                            .sqrt(),
                        step_norm: 0.0,
                    };
                    let (energy, gradient) = evaluate(initial)?;
                    let start = row(0, energy, &gradient);
                    accept(&start, initial, &gradient)?;
                    for distance in rejected {
                        evaluate(&molecule(distance))?;
                    }
                    let (energy, gradient) = evaluate(&accepted_geometry)?;
                    let last = row(1, energy, &gradient);
                    accept(&last, &accepted_geometry, &gradient)?;
                    Ok(GeometryOptimizationResult {
                        molecule: accepted_geometry.clone(),
                        energy,
                        gradient,
                        iterations: 1,
                        converged: false,
                        history: vec![start, last],
                    })
                },
            )
            .unwrap()
        };
        let left = run([1.24, 1.72]);
        let right = run([1.72, 1.24]);
        assert_eq!(left.history.len(), 2);
        assert_eq!(left.history.len(), right.history.len());
        assert_eq!(left.final_root, right.final_root);
        assert!((left.total_energy - right.total_energy).abs() < 1.0e-12);
        let a = &left.history[1];
        let b = &right.history[1];
        assert!((a.iteration.energy - b.iteration.energy).abs() < 1.0e-12);
        assert!((a.overlap_previous - b.overlap_previous).abs() < 1.0e-12);
        assert!((a.overlap_previous - a.overlap_initial).abs() < 1.0e-12);
        assert!(a.overlap_previous < 1.0 - 1.0e-6);
        for (a, b) in left
            .gradient
            .iter()
            .flatten()
            .zip(right.gradient.iter().flatten())
        {
            assert!((a - b).abs() < 1.0e-11);
        }
    }

    /// The metric of the periodic tracking is the overlap matrix the SCF
    /// solved with, and an atom moved by a lattice vector is the same atom.
    #[test]
    fn the_cell_overlap_is_the_scf_metric_and_does_not_see_a_lattice_translation() {
        use crate::molecule::Atom;
        use crate::parameters::ParameterStore;

        let cell = Lattice::new([[6.4, 0.0, 0.0], [0.5, 6.1, 0.0], [0.2, -0.4, 5.8]]).unwrap();
        let state = |shift: [f64; 3]| {
            let hydrogen = [1.45 + shift[0], 1.10 + shift[1], -0.20 + shift[2]];
            let atoms = [
                (8, [0.03, 0.05, 0.10]),
                (1, hydrogen),
                (1, [-1.52, 1.04, 0.17]),
            ]
            .map(|(atomic_number, position)| Atom {
                atomic_number,
                position,
            });
            let molecule = Molecule::new(atoms.to_vec(), 0)
                .unwrap()
                .with_cell(cell.clone());
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap())
                .generate_scf_state(&molecule, GeneratedScfOptions::default())
                .unwrap()
        };
        let deviation = |a: &Matrix, b: &Matrix| {
            a.data()
                .iter()
                .zip(b.data())
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
        };
        let home = state([0.0; 3]);
        let shells = &home.scc_potential.shells;
        let metric = rectangular_overlap(shells, shells, Some(&cell)).unwrap();
        let mut scf = home.electronic_state.overlap.clone().expect("SCF overlap");
        for i in 0..scf.nrows() {
            scf[(i, i)] -= GeneratedScfOptions::default().overlap_diagonal_shift;
        }
        assert!(deviation(&metric, &scf) < 1.0e-12, "{:e}", deviation(&metric, &scf));

        let moved = state([12.8, 0.0, 0.0]);
        let cross = rectangular_overlap(shells, &moved.scc_potential.shells, Some(&cell)).unwrap();
        assert!(deviation(&metric, &cross) < 1.0e-10, "{:e}", deviation(&metric, &cross));
    }

    #[test]
    fn the_normalized_transition_overlap_is_one_even_when_the_rpa_property_norm_is_not() {
        let metric = Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 1.0]).unwrap();
        let mut transition = Matrix::zeros(2, 2);
        transition[(1, 0)] = 2.5;
        let left = normalize_transition(vec![transition.clone()], &metric).unwrap();
        let right = normalize_transition(vec![transition.scaled(-3.0)], &metric).unwrap();
        assert!((overlap_score(&left, &right, &metric, &metric).unwrap() - 1.0).abs() < 1e-14);
    }
}
