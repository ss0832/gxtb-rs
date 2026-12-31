// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Converging the reference along SOFT orbital rotations before a response
//! solve.
//!
//! Every analytic second derivative assumes that the SCF state is
//! stationary: its orbital gradient `g` is zero. The SCF stops at a small
//! `g` (default residual 1e-7), and for an ordinary state that is enough:
//! the state then sits `κ = A⁻¹g ≈ g/gap` away from the stationary point,
//! a rotation of order 1e-6 that moves no property. But a nearly degenerate
//! state has a SOFT rotation, of curvature `λ` far below the gaps — the
//! orientation of a partly filled π shell of a slightly bent radical, where
//! `λ` falls with the bend angle — and along it the same `g` leaves the
//! state `g/λ` away, a rotation that can be of order one. The SCF then
//! reports convergence at a point that is not the state the response
//! formalism differentiates, and the Hessian comes out wrong with no error
//! (NCO bent by 1e-4 Å, started from another orientation's density: a bend
//! frequency of 668 instead of 568 cm⁻¹, 2026-12-29).
//!
//! [`converge_soft_rotations`] measures that distance with the response
//! operator itself: one solve of `(D + K̃) κ = −g` (with the symmetry zero
//! modes of [`super::axial_null`] projected out, which no `g` can move).
//! If `max |κ|` is below [`SOFT_STEP_TOLERANCE`] the state is used as it is
//! (every ordinary state: nothing changes for it). Otherwise it takes the
//! Newton step (bounded by [`TRUST_RADIUS`]), re-converges the SCF from the
//! rotated density and measures again, up to [`MAX_REFINEMENTS`] times, and
//! refuses by name if the step does not fall below the tolerance — never a
//! silently wrong derivative. A true saddle (negative curvature) is refused
//! by the solve itself, as before.
//!
//! Here `g` is the virtual–occupied block, in the orbitals of the converged
//! Fock `F(P)`, of the Fock of THEIR density: `F(P_out) ≈ F(P) + K[P_out − P]`
//! (the SCF returns the Fock of its final density, `scf::build_fock_for_density`).

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, PreparedCpscfKernel};
use crate::hessian::cpscf_uhf::PreparedUcphfKernel;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState, ReferenceClass};
use crate::matrix::Matrix;
use crate::molecule::Molecule;

use super::solver::{self, Amplitude, Density};
use super::solver_config::ResponseSolverConfig;

/// Largest Newton rotation `max |κ_ai|` (radians) at which the reference
/// counts as converged for a response solve. Ordinary states sit at
/// `g/gap ≈ 1e-6`; the soft states this catches sat at 1e-1 … 1e5.
pub const SOFT_STEP_TOLERANCE: f64 = 1.0e-3;
/// Newton steps before the refusal.
pub const MAX_REFINEMENTS: usize = 8;
/// Smallest curvature (Eh) of the π-shell turn, with every other rotation
/// relaxed (the Schur complement of its block elimination), that is solved
/// for. A reference on a symmetric orientation is converged to a residual
/// of 1e-11 (`pi_orientation::ORIENTED_RESIDUAL`); its complement then
/// follows the square of the bend down to 1e-5 Å (3.5e-13 to 2.3e-12 Eh
/// there for NCO, CO₂⁺, NCS and HCCH⁺), with an error of up to 3e-15 Eh
/// (45% of NCS's complement at 1e-6 Å). That error is 1e-3 of this bound,
/// which is what moved HCCH⁺'s lowest bend by up to 0.5 cm⁻¹ over seven
/// orientations at 3.5e-13 Eh. Below it the turn is solved around and what
/// that drops is measured.
pub const RESOLVED_SOFT_CURVATURE: f64 = 3.0e-12;
/// Largest rotation taken in one step (radians), so a step of order one along
/// a soft mode stays in the region where the first-order density is a good
/// starting guess for the re-converged SCF.
pub const TRUST_RADIUS: f64 = 0.3;

/// Atoms within this distance (bohr) of the line through the two farthest
/// atoms make a molecule NEARLY linear, for which the rotation of a partly
/// filled π shell about that line is soft rather than free.
pub const NEAR_LINEAR_TOLERANCE: f64 = 0.1;
/// A soft rotation below this curvature (Eh) gets the near-degeneracy
/// warning; below [`super::solver::NULL_MODE_CURVATURE`] the orientation of
/// the shell is not determined by the SCF at all.
pub const SOFT_CURVATURE_WARNING: f64 = 1.0e-3;

/// What [`converge_soft_rotations`] did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftRotationCheck {
    /// `max |κ|` of the state finally returned.
    pub newton_step: f64,
    /// Newton steps taken (0 for a state that was already converged).
    pub refinements: usize,
    /// For a nearly (not exactly) linear molecule, the curvature (Eh) of the
    /// rotation of the orbitals about its axis: the energy cost of turning a
    /// partly filled π shell, i.e. how close the other orientation (the
    /// Renner–Teller partner) is.
    pub axial_curvature: Option<f64>,
    /// Set when the SCF did not settle the orientation of the π shell and the
    /// derivatives of this reference are LIKELY WRONG: they are computed and
    /// returned, flagged unconverged, with [`SoftRotationCheck::warning`].
    pub suspect: Option<SuspectOrientation>,
}

/// Why the orientation of a nearly linear molecule's π shell is unsettled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SuspectOrientation {
    /// The turn costs less curvature than the SCF resolves and the state is
    /// not stationary along it (or did not become so in the refinements).
    Undetermined,
    /// The state is the higher orientation: the turn lowers the energy.
    Saddle,
}

/// The words every "likely wrong" warning of a nearly linear reference ends
/// with: what is affected and what to do.
pub const LIKELY_WRONG_ADVICE: &str = "The bending block of the Hessian (the bending \
    frequencies, and everything built on them: IR/Raman intensities of those modes, zero-point \
    energy, thermochemistry, higher derivatives) is LIKELY WRONG: it depends on where the SCF \
    happened to stop. The result is returned flagged as not converged. To fix it, run the SCF \
    fresh (no initial density carried over from another geometry or orientation), or treat the \
    molecule as linear";

impl SoftRotationCheck {
    /// A response solve on this reference that met negative curvature, said
    /// in terms of its cause when the reference is a nearly linear molecule
    /// with a nearly free π shell; any other error unchanged.
    pub fn explain(&self, error: GxtbError) -> GxtbError {
        let Some(curvature) = self.axial_curvature else {
            return error;
        };
        let message = error.to_string();
        if curvature >= SOFT_CURVATURE_WARNING || !message.contains("is negative at iteration") {
            return error;
        }
        GxtbError::InvalidInput(format!(
            "the SCF reference of this nearly linear molecule sits on an almost free turn of its \
             partly filled π shell about the axis (curvature {curvature:.2e} Eh), and a response \
             solve on it met negative curvature and stopped, so there is no value to return \
             (not even one flagged as likely wrong): the state the SCF stopped at is not a \
             minimum along that turn, or lies within the SCF's own resolution of one that is \
             not. Start the SCF from a guess with the molecule's own symmetry (no initial \
             density from another geometry or orientation), or treat the molecule as linear. \
             The solve reported: {message}"
        ))
    }

    /// The warning a derivative of this reference should carry, if any.
    pub fn warning(&self) -> Option<String> {
        let curvature = self.axial_curvature?;
        if let Some(kind) = self.suspect {
            let why = match kind {
                SuspectOrientation::Undetermined => format!(
                    "the SCF did not settle the orientation of the partly filled π shell of this \
                     nearly linear molecule: turning the shell about the axis costs \
                     {curvature:.2e} Eh of curvature, below the SCF's own resolution, and the \
                     state it stopped at is not stationary along that turn (Newton step \
                     {:.2e} rad)",
                    self.newton_step
                ),
                SuspectOrientation::Saddle => format!(
                    "the SCF stopped at an orbital SADDLE of this nearly linear molecule (most \
                     likely the higher of the two orientations of its partly filled π shell; \
                     curvature of the turn about the axis {curvature:.2e} Eh): a rotation of its \
                     orbitals lowers the energy, so the state is not a minimum"
                ),
            };
            return Some(format!(
                "WARNING [reference] RESULT LIKELY WRONG: {why}. {LIKELY_WRONG_ADVICE}"
            ));
        }
        // v0.6.0-alpha.6 errs on the safe side: below this curvature the
        // orientation of the shell is barely determined, the other
        // orientation is a separate state within reach of a warm start, and
        // a refined state can differ from the one the SCF reported. The
        // result is flagged whether or not it is the right state.
        (curvature.abs() < SOFT_CURVATURE_WARNING).then(|| {
            format!(
                "WARNING [reference] RESULT LIKELY WRONG: the molecule is nearly linear and its \
                 partly filled π shell is almost free to turn about the axis (curvature \
                 {curvature:.2e} Eh): the other orientation of the shell is a separate, nearly \
                 degenerate state with different bending curvatures, and the SCF may have \
                 stopped at either, or between them. {LIKELY_WRONG_ADVICE}"
            )
        })
    }
}

/// Whether `molecule`/`options` is a state this check applies to: a
/// molecular, integer-occupation reference of a linear or nearly linear
/// molecule (restricted or unrestricted). Periodic and smeared references
/// are left to their own paths, and every other molecule has no soft axial
/// turn, so it pays no Newton solve.
pub fn applies(molecule: &Molecule, options: &GeneratedScfOptions) -> bool {
    molecule.cell().is_none()
        && options.scf.resolved_electronic_kt() <= 0.0
        && (!super::axial_null::invariant_axes(molecule).is_empty()
            || super::axial_null::near_axis(molecule, NEAR_LINEAR_TOLERANCE).is_some())
}

/// Measure, and if needed take, the Newton steps along soft rotations of
/// `generated` (see the module docs). Returns the state to differentiate.
///
/// # Errors
/// The solve's own refusals (a true saddle); a state that does not converge
/// along a soft rotation within [`MAX_REFINEMENTS`] steps; SCF errors of the
/// re-converged states.
pub(crate) fn converge_soft_rotations(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    mut generated: GeneratedScfState,
    config: &ResponseSolverConfig,
) -> Result<(GeneratedScfState, SoftRotationCheck)> {
    let _inner = super::saddle_reference::InnerGuard::enter();
    // Only linear and nearly linear molecules have the soft axial turn, and
    // an SCF that did not converge is reported as such by the caller (with
    // `permit_unconverged_scf`): refining it here would replace the state
    // the caller asked to differentiate.
    if !applies(molecule, options) || !generated.scf.converged {
        return Ok((
            generated,
            SoftRotationCheck {
                newton_step: 0.0,
                refinements: 0,
                axial_curvature: None,
                suspect: None,
            },
        ));
    }
    let mut history = Vec::new();
    let mut last = (0.0, None);
    for refinement in 0..=MAX_REFINEMENTS {
        let step = newton_step(molecule, options, &mut generated, config)?;
        let step = match step {
            Ok(step) => step,
            Err((_error, curvature)) => {
                // On a nearly linear molecule the Newton solve's negative
                // curvature lies along the soft axial turn: within the SCF's
                // resolution the orientation is undetermined, beyond it the
                // state is the higher (saddle) orientation. Either way the
                // derivatives are still computed, flagged LIKELY WRONG (the
                // user's instruction for v0.6.0-alpha.6); any other solve
                // failure stays an error.
                let suspect = match curvature {
                    Some(c) if c.abs() < super::solver::NULL_MODE_CURVATURE => {
                        SuspectOrientation::Undetermined
                    }
                    // Negative curvature somewhere in the orbital space of
                    // a nearly linear molecule whose axial turn is resolved:
                    // the state is an orbital saddle (typically the higher
                    // orientation, whose unstable direction is the turn of
                    // the π shell, no longer exactly the axial rotation once
                    // the molecule is bent). The Hessian is still attempted;
                    // its own solves refuse if they meet the same direction.
                    Some(_) => SuspectOrientation::Saddle,
                    // An exactly linear molecule: the axial turn is a
                    // projected zero mode, and a Newton solve that meets
                    // negative curvature at the rounding level of a
                    // converged state (measured 1e-26 … 1e-19 on NCCN⁺) is
                    // not evidence of anything. The step is only a
                    // refinement; the Hessian's own solves still refuse a
                    // genuinely unstable state.
                    None => {
                        return Ok((
                            generated,
                            SoftRotationCheck {
                                newton_step: last.0,
                                refinements: refinement,
                                axial_curvature: None,
                                suspect: None,
                            },
                        ));
                    }
                };
                return Ok((
                    generated,
                    SoftRotationCheck {
                        newton_step: last.0,
                        refinements: refinement,
                        axial_curvature: curvature,
                        suspect: Some(suspect),
                    },
                ));
            }
        };
        history.push(step.max_abs);
        last = (step.max_abs, step.axial_curvature);
        if step.max_abs <= SOFT_STEP_TOLERANCE {
            return Ok((
                generated,
                SoftRotationCheck {
                    newton_step: step.max_abs,
                    refinements: refinement,
                    axial_curvature: step.axial_curvature,
                    suspect: None,
                },
            ));
        }
        if let Some(c) = step.axial_curvature
            && c.abs() < super::solver::NULL_MODE_CURVATURE
        {
            return Ok((
                generated,
                SoftRotationCheck {
                    newton_step: step.max_abs,
                    refinements: refinement,
                    axial_curvature: Some(c),
                    suspect: Some(SuspectOrientation::Undetermined),
                },
            ));
        }
        if super::orientation_rules::next_refinement(refinement, MAX_REFINEMENTS).is_none() {
            break;
        }
        let scale = (TRUST_RADIUS / step.max_abs).min(1.0);
        let mut next = options.clone();
        // A refinement moves the state along its own turn; turning it to a
        // symmetric orientation again would undo the step.
        next.settle_degenerate_shell = false;
        match step.densities {
            StepDensities::Restricted(p) => next.initial_density = Some(p.scaled_from(scale)?),
            StepDensities::Unrestricted(a, b) => {
                next.initial_spin_density = Some((a.scaled_from(scale)?, b.scaled_from(scale)?));
            }
        }
        generated = calculator.generate_scf_state(molecule, next)?;
    }
    if last.1.is_some() {
        return Ok((
            generated,
            SoftRotationCheck {
                newton_step: last.0,
                refinements: MAX_REFINEMENTS,
                axial_curvature: last.1,
                suspect: Some(SuspectOrientation::Undetermined),
            },
        ));
    }
    Err(GxtbError::InvalidInput(format!(
        "the SCF reference is not converged along a SOFT orbital rotation: the Newton step to \
         the stationary point stayed at max |κ| = {} rad over {MAX_REFINEMENTS} refinements \
         (tolerance {SOFT_STEP_TOLERANCE:.0e}). The state is nearly degenerate along that \
         rotation, so its second derivatives depend on where the SCF stopped; tighten the SCF \
         (residual and density tolerances) or start it from a symmetric guess — refusing \
         instead of returning a derivative of a non-stationary state",
        history.iter().map(|s| format!("{s:.2e}")).collect::<Vec<_>>().join(" → ")
    )))
}

/// A first-order density `P_out + dP(κ)` held as its two parts, so a step can
/// be shortened.
struct StepDensity {
    base: Matrix,
    step: Matrix,
}

impl StepDensity {
    fn scaled_from(&self, scale: f64) -> Result<Matrix> {
        let mut out = self.base.clone();
        out.add_scaled_assign(&self.step, scale)?;
        Ok(out)
    }
}

enum StepDensities {
    Restricted(StepDensity),
    Unrestricted(StepDensity, StepDensity),
}

struct NewtonStep {
    max_abs: f64,
    densities: StepDensities,
    axial_curvature: Option<f64>,
}

/// The Rayleigh quotient of the orbital Hessian along the rotation about the
/// near axis of `molecule`, if it has one.
pub(crate) fn near_axial_mode(
    molecule: &Molecule,
    generated: &GeneratedScfState,
    propagators: &[&OccVirtResponsePropagator],
    system: &solver::ResponseSystem<f64>,
) -> Result<Option<Amplitude<f64>>> {
    let Some(axis) = super::axial_null::near_axis(molecule, NEAR_LINEAR_TOLERANCE) else {
        return Ok(None);
    };
    super::axial_null::rotation_mode_about(molecule, generated, propagators, system, axis).map(Some)
}

fn axial_curvature(
    mode: Option<Amplitude<f64>>,
    system: &solver::ResponseSystem<f64>,
    kernel: &mut dyn FnMut(&Density<f64>) -> Result<Density<f64>>,
) -> Result<Option<f64>> {
    let Some(mode) = mode else {
        return Ok(None);
    };
    let metric = system.metric();
    let norm = metric.inner(&mode, &mode)?;
    if !(norm > 1e-12) {
        return Ok(None);
    }
    let image = solver::operator_apply(system, kernel, &mode)?;
    Ok(Some(metric.inner(&mode, &image)? / norm))
}

/// `C_o f C_oᵀ` of a propagator.
fn aufbau_density(propagator: &OccVirtResponsePropagator) -> Matrix {
    let c = &propagator.orbital_coefficients;
    let n = c.nrows();
    let mut p = Matrix::zeros(n, n);
    for &i in &propagator.occupied_indices() {
        let f = propagator.occupations[i];
        for mu in 0..n {
            for nu in 0..n {
                p[(mu, nu)] += f * c[(mu, i)] * c[(nu, i)];
            }
        }
    }
    p
}

fn max_abs_vo(propagator: &OccVirtResponsePropagator, u: &Matrix) -> f64 {
    let mut worst = 0.0f64;
    for &i in &propagator.occupied_indices() {
        for &a in &propagator.virtual_indices() {
            worst = worst.max(u[(a, i)].abs());
        }
    }
    worst
}

type StepResult = std::result::Result<NewtonStep, (GxtbError, Option<f64>)>;

fn newton_step(
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    config: &ResponseSolverConfig,
) -> Result<StepResult> {
    let missing =
        |what: &str| GxtbError::InvalidInput(format!("the soft-rotation check needs {what}"));
    match generated.reference_class() {
        ReferenceClass::Restricted => {
            let state = &generated.electronic_state;
            let fock = state.fock.as_ref().ok_or_else(|| missing("the converged Fock"))?;
            let overlap = state.overlap.as_ref().ok_or_else(|| missing("the overlap"))?;
            let density = state.density.clone().ok_or_else(|| missing("the density"))?;
            let electrons = state.electron_count.ok_or_else(|| missing("the electron count"))?;
            let propagator =
                OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electrons)?;
            let system = super::axial_null::molecular_restricted_with_axial_modes(
                molecule,
                generated,
                &propagator,
            )?;
            let mode = near_axial_mode(molecule, generated, &[&propagator], &system)?;
            let p_out = aufbau_density(&propagator);
            let mut delta = p_out.clone();
            delta.add_scaled_assign(&density, -1.0)?;
            let state = &generated.electronic_state;
            let prepared = PreparedCpscfKernel::new(state, &mut generated.scc_potential, options)?;
            let zero = Matrix::zeros(delta.nrows(), delta.ncols());
            let k = prepared.apply(&delta)?;
            let mut kernel = |dp: &Matrix| prepared.apply(dp);
            let rhs = crate::hessian::cpscf::cphf_geometry_rhs(&propagator, &mut kernel, &k, &zero)?
                .scaled(-1.0);
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                Ok(Density::restricted(prepared.apply(dp.single()?)?))
            };
            let curvature = axial_curvature(mode, &system, &mut solver_kernel)?;
            let solution = match solver::solve(
                &system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(&system, &[&rhs])?,
                "the soft-rotation Newton step of the reference",
                config,
            ) {
                Ok(solution) => solution,
                Err(error) => return Ok(Err((error, curvature))),
            };
            let u = solution.amplitudes.to_ov_matrices(&system)?.remove(0);
            let step = propagator.amplitudes_to_ao_density(&u)?;
            Ok(Ok(NewtonStep {
                max_abs: max_abs_vo(&propagator, &u),
                densities: StepDensities::Restricted(StepDensity { base: p_out, step }),
                axial_curvature: curvature,
            }))
        }
        ReferenceClass::Unrestricted { .. } => {
            let ucphf = super::assembly_2np1::unrestricted_system(generated)?;
            let system =
                super::axial_null::molecular_unrestricted_with_axial_modes(molecule, generated, &ucphf)?;
            let mode = near_axial_mode(molecule, generated, &[&ucphf.alpha, &ucphf.beta], &system)?;
            let state = &generated.electronic_state;
            let pa = state.alpha_density.clone().ok_or_else(|| missing("the α density"))?;
            let pb = state.beta_density.clone().ok_or_else(|| missing("the β density"))?;
            let out_a = aufbau_density(&ucphf.alpha);
            let out_b = aufbau_density(&ucphf.beta);
            let mut da = out_a.clone();
            da.add_scaled_assign(&pa, -1.0)?;
            let mut db = out_b.clone();
            db.add_scaled_assign(&pb, -1.0)?;
            let prepared =
                PreparedUcphfKernel::new(state, &mut generated.scc_potential, options, &pa, &pb)?;
            let (ka, kb) = prepared.apply(&da, &db)?;
            let zero = Matrix::zeros(da.nrows(), da.ncols());
            let rhs = ucphf.geometry_rhs_from_fock_known(&ka, &kb, &zero)?.scaled(-1.0);
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                let (a, b) = dp.pair()?;
                let (x, y) = prepared.apply(a, b)?;
                Ok(Density::unrestricted(x, y))
            };
            let curvature = axial_curvature(mode, &system, &mut solver_kernel)?;
            let solution = match solver::solve(
                &system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(&system, &[&rhs.alpha, &rhs.beta])?,
                "the soft-rotation Newton step of the reference (unrestricted)",
                config,
            ) {
                Ok(solution) => solution,
                Err(error) => return Ok(Err((error, curvature))),
            };
            let mut u = solution.amplitudes.to_ov_matrices(&system)?;
            let ub = u.remove(1);
            let ua = u.remove(0);
            let step_a = ucphf.alpha.amplitudes_to_ao_density(&ua)?;
            let step_b = ucphf.beta.amplitudes_to_ao_density(&ub)?;
            Ok(Ok(NewtonStep {
                max_abs: max_abs_vo(&ucphf.alpha, &ua).max(max_abs_vo(&ucphf.beta, &ub)),
                densities: StepDensities::Unrestricted(
                    StepDensity { base: out_a, step: step_a },
                    StepDensity { base: out_b, step: step_b },
                ),
                axial_curvature: curvature,
            }))
        }
    }
}


/// Above this (Eh/bohr²), the part of a Hessian's vibrational block that runs
/// through an UNRESOLVED soft axial rotation decides the result, and the
/// result is flagged LIKELY WRONG.
pub const UNRESOLVED_SOFT_HESSIAN: f64 = 1.0e-4;

/// The near-axial `mode` when the reference does not resolve it: its
/// curvature is below [`super::solver::NULL_MODE_CURVATURE`] (within the
/// SCF's resolution of zero, or negative: the higher, saddle orientation).
/// Such a mode goes into [`solver::ResponseSystem::soft_space`], so the
/// geometric solves stay well posed and return a value;
/// [`check_unresolved_soft_response`] then says whether that value depends on
/// it.
pub(crate) fn unresolved_soft_mode(
    mode: Option<&Amplitude<f64>>,
    system: &solver::ResponseSystem<f64>,
    kernel: &mut dyn FnMut(&Density<f64>) -> Result<Density<f64>>,
) -> Result<Option<(Amplitude<f64>, f64)>> {
    let Some(mode) = mode else {
        return Ok(None);
    };
    let metric = system.metric();
    let norm = metric.inner(mode, mode)?.sqrt();
    if !(norm > 1e-6) {
        return Ok(None);
    }
    let mut unit = Amplitude::zeros(system);
    unit.add_scaled_assign(mode, 1.0 / norm)?;
    let image = solver::operator_apply(system, kernel, &unit)?;
    let curvature = metric.inner(&unit, &image)?;
    Ok((curvature < super::solver::NULL_MODE_CURVATURE).then_some((unit, curvature)))
}

/// The warning for a nearly linear reference whose π-shell turn the SCF does
/// not resolve (`curvature` below [`super::solver::NULL_MODE_CURVATURE`]).
/// It is attached WHENEVER that holds, whatever the orientation the SCF
/// stopped at: within that resolution the two symmetric states and every
/// mixture of them are indistinguishable to the SCF, and v0.6.0-alpha.6
/// does not yet re-orient the shell. A correct state gets the warning too.
pub(crate) fn unresolved_orientation_warning(curvature: f64) -> String {
    format!(
        "WARNING [reference] RESULT LIKELY WRONG: the SCF cannot resolve the orientation of the \
         partly filled π shell of this nearly linear molecule (turning the shell about the axis \
         costs {curvature:.2e} Eh of curvature, below the SCF's own resolution), so it may have \
         stopped between the two orientations (in and out of the bending plane). \
         {LIKELY_WRONG_ADVICE}"
    )
}

/// The "likely wrong" warning for a geometric response whose vibrational
/// block depends on a soft axial rotation the SCF has not resolved.
///
/// A nearly linear molecule with a partly filled π shell has, for each
/// orientation `φ` of the shell about the axis, a state whose energy depends
/// on `φ` only through the bend, so below a bend of about `1e-3 Å` the
/// curvature `c` along that rotation is smaller than the SCF's own
/// resolution (the SCF gradient, `~1e-6`). The two symmetric orientations
/// (the π shell in or out of the molecular plane) are separate states with
/// separate, well-defined bending curvatures; an SCF that stopped in between
/// returns a mixture whose in-plane bending curvature interpolates between
/// them and is decided by where it happened to stop. The response along the
/// rotation is `⟨q, b_R⟩ / c`: its contribution to the Hessian is the rank-one
/// `v vᵀ / c` with `v_R = ⟨q, b_R⟩`. At a symmetric orientation `v` vanishes
/// on every vibrational direction (it lies in the rigid rotations), so the
/// check passes; at a mixture it does not, and the Hessian is returned with
/// the warning and flagged not converged.
pub(crate) fn check_unresolved_soft_response(
    molecule: &Molecule,
    mode: Option<Amplitude<f64>>,
    system: &solver::ResponseSystem<f64>,
    kernel: &mut dyn FnMut(&Density<f64>) -> Result<Density<f64>>,
    right_hand_sides: &[Amplitude<f64>],
) -> Result<Option<String>> {
    let Some(mode) = mode else {
        return Ok(None);
    };
    let metric = system.metric();
    let norm = metric.inner(&mode, &mode)?.sqrt();
    if !(norm > 1e-6) {
        return Ok(None);
    }
    let mut unit = Amplitude::zeros(system);
    unit.add_scaled_assign(&mode, 1.0 / norm)?;
    let image = solver::operator_apply(system, kernel, &unit)?;
    let curvature = metric.inner(&unit, &image)?;
    if curvature.abs() >= SOFT_CURVATURE_WARNING {
        return Ok(None);
    }
    let ndof = 3 * molecule.len();
    if right_hand_sides.len() != ndof {
        return Ok(None);
    }
    let mut v: Vec<f64> = right_hand_sides
        .iter()
        .map(|rhs| metric.inner(&unit, rhs))
        .collect::<Result<_>>()?;
    // Rigid motions do not count: on a symmetric orientation of a planar
    // three-atom molecule everything the turn couples to is a rotation. On
    // four or more atoms the out-of-plane bends couple to it too, and count.
    for direction in rigid_motions(molecule) {
        let along: f64 = v.iter().zip(&direction).map(|(x, y)| x * y).sum();
        for (x, y) in v.iter_mut().zip(&direction) {
            *x -= along * y;
        }
    }
    let vibrational: f64 = v.iter().map(|x| x * x).sum();
    let contribution = vibrational / curvature.abs().max(f64::MIN_POSITIVE);
    Ok((contribution > UNRESOLVED_SOFT_HESSIAN).then(|| {
        format!(
            "WARNING [reference] RESULT LIKELY WRONG: the SCF reference of this nearly linear \
             molecule stopped between the two orientations of its partly filled π shell (in and \
             out of the molecular plane): turning the shell about the axis costs {curvature:.2e} \
             Eh of curvature, below the SCF's own resolution, and the bending block of the \
             Hessian depends on that turn by {contribution:.2e} Eh/bohr². {LIKELY_WRONG_ADVICE}"
        )
    }))
}

/// An orthonormal basis (plain Cartesian metric) of the rigid translations
/// and rotations of `molecule`.
fn rigid_motions(molecule: &Molecule) -> Vec<Vec<f64>> {
    let atoms = molecule.atoms();
    let n = atoms.len();
    let centre: [f64; 3] = std::array::from_fn(|k| {
        atoms.iter().map(|atom| atom.position[k]).sum::<f64>() / n as f64
    });
    let mut raw: Vec<Vec<f64>> = Vec::new();
    for k in 0..3 {
        let mut t = vec![0.0; 3 * n];
        for i in 0..n {
            t[3 * i + k] = 1.0;
        }
        raw.push(t);
    }
    for k in 0..3 {
        let mut r = vec![0.0; 3 * n];
        for (i, atom) in atoms.iter().enumerate() {
            let x: [f64; 3] = std::array::from_fn(|m| atom.position[m] - centre[m]);
            let e: [f64; 3] = std::array::from_fn(|m| if m == k { 1.0 } else { 0.0 });
            r[3 * i] = e[1] * x[2] - e[2] * x[1];
            r[3 * i + 1] = e[2] * x[0] - e[0] * x[2];
            r[3 * i + 2] = e[0] * x[1] - e[1] * x[0];
        }
        raw.push(r);
    }
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for mut w in raw {
        for b in &basis {
            let along: f64 = w.iter().zip(b).map(|(x, y)| x * y).sum();
            for (x, y) in w.iter_mut().zip(b) {
                *x -= along * y;
            }
        }
        let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-8 {
            basis.push(w.into_iter().map(|x| x / norm).collect());
        }
    }
    basis
}

/// Whether the SCF entry (`GeneratedScfState::pi_orientation`) put the π shell
/// of a nearly linear radical on a symmetric orientation.
pub(crate) fn is_oriented(orientation: Option<&super::pi_orientation::PiOrientation>) -> bool {
    orientation.is_some_and(|o| {
        super::orientation_rules::is_oriented(
            o.degenerate,
            o.final_asymmetry,
            super::pi_orientation::SYMMETRIC_ORIENTATION,
        )
    })
}

/// The check of a reference that needs no refinement.
pub(crate) const SETTLED: SoftRotationCheck = SoftRotationCheck {
    newton_step: 0.0,
    refinements: 0,
    axial_curvature: None,
    suspect: None,
};

/// The warning of a π shell whose orientation the SCF entry did not settle.
pub(crate) fn undetermined_orientation_warning(o: &super::pi_orientation::PiOrientation) -> String {
    format!(
        "WARNING [reference] RESULT LIKELY WRONG: the molecule is nearly linear and the orientation of its \
         partly filled π shell was not settled (the two symmetric states differ by less \
         than {:.0e} Eh here and on a geometry bent further: {}; asymmetry of the kept \
         state {:.1e}). The bending frequencies may mix the two states. {}",
        super::pi_orientation::ENERGY_RESOLUTION,
        if o.degenerate { "unresolved" } else { "resolved" },
        o.final_asymmetry,
        LIKELY_WRONG_ADVICE
    )
}

/// The π-shell turn of a nearly linear open-shell molecule for a FIELD
/// response (polarizabilities, dipole derivatives and the like), found
/// before the kernel exists: the system with the exact axial zero modes of
/// a linear molecule attached, and the turn of a nearly linear one, to be
/// settled by [`settle_soft_turn`] once the kernel can be applied.
pub(crate) struct SoftTurn {
    mode: Option<Amplitude<f64>>,
    oriented: bool,
}

/// See [`SoftTurn`].
pub(crate) fn unrestricted_field_system(
    generated: &GeneratedScfState,
    ucphf: &crate::hessian::cpscf_uhf::UcphfSystem,
) -> Result<(solver::ResponseSystem<f64>, SoftTurn)> {
    let molecule = &generated.scc_potential.molecule;
    let system = super::axial_null::molecular_unrestricted_with_axial_modes(molecule, generated, ucphf)?;
    let mode = near_axial_mode(molecule, generated, &[&ucphf.alpha, &ucphf.beta], &system)?;
    Ok((system, SoftTurn { mode, oriented: is_oriented(generated.pi_orientation.as_ref()) }))
}

/// Settle the turn: a curvature the CG resolves needs nothing; on a
/// symmetric reference whose turn is resolved
/// ([`RESOLVED_SOFT_CURVATURE`]) it is solved exactly by block elimination;
/// otherwise it is solved around and every solve measures what it drops
/// (`ResponseSystem::soft_drop_check`).
pub(crate) fn settle_soft_turn(
    system: solver::ResponseSystem<f64>,
    turn: SoftTurn,
    kernel: &mut dyn FnMut(&Density<f64>) -> Result<Density<f64>>,
    config: &ResponseSolverConfig,
) -> Result<solver::ResponseSystem<f64>> {
    let Some((mode, curvature)) = unresolved_soft_mode(turn.mode.as_ref(), &system, kernel)? else {
        return Ok(system);
    };
    if turn.oriented {
        let (deflated, schur) = system.clone().with_deflated_mode(kernel, &mode, config)?;
        if super::orientation_rules::soft_mode_is_resolved(schur, RESOLVED_SOFT_CURVATURE) {
            return Ok(deflated);
        }
    }
    let mut system = system.with_soft_space(vec![mode])?;
    system.soft_drop_check = Some(solver::SoftDropCheck { curvature, oriented: turn.oriented });
    Ok(system)
}
