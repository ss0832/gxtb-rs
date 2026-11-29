// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic static molecular first hyperpolarizability `β`.
//!
//! ```text
//!   β_κλμ = −∂³E/∂F_κ∂F_λ∂F_μ = ∂α_λμ/∂F_κ
//! ```
//!
//! # Integer occupations with a fixed basis
//!
//! [`static_hyperpolarizability`] evaluates the design §13 row [`BETA`] — the
//! symmetric `2n+1` form of theory §4 on three first-order field legs
//! ([`crate::response::assembly_2np1::third_derivative`], or
//! [`crate::response::assembly_2np1::third_derivative_unrestricted`] for an
//! open shell). At finite electronic temperature the static derivative
//! differentiates the Mermin free energy with relaxed occupations and fixed
//! particle counts. Post-SCF CPCM-X also differentiates the additive
//! restoring energy on the conductor charge curve.
//!
//! The cost difference is the point of `2n+1`: the analytic route spends
//! `BETA.solve_count(_) = 3` response solves on ONE SCF, while the field
//! difference spends six displaced SCFs and `6 × 3 = 18` CPHF solves. Every
//! frozen object of the `(F, F, F)` tuple is a PROVEN zero — the field is
//! linear at fixed `P` with a `P`-independent operator and moves no metric,
//! asserted through the perturbation surface in
//! [`ThirdOrderFrozen::field_triple`] — so the assembly is the response part
//! alone.
//!
//! # The field-difference route is a library entry point and a cross gate
//!
//! [`field_difference_hyperpolarizability`] is a CENTRAL DIFFERENCE of the
//! ANALYTIC polarizability with respect to the field: for each direction `κ`,
//! `α` is evaluated at `±h ê_κ` — a full SCF plus a CPHF solve per point —
//! and differenced. It is a first difference of an exact second derivative,
//! not a third difference of an energy, so its error budget is `O(h²)`
//! truncation on a machine-precision quantity. It is
//!
//! - the CROSS GATE the analytic tensor is measured against
//!   (`tests/hyperpolarizability.rs`, and second-order response gate (c) in
//!   `response::second_order`);
//! - a public LIBRARY entry point for a caller that wants that number
//!   deliberately.
//!
//! It is **not** a fallback. It used to be described as one, but the only
//! configuration that would route to it is a periodic cell, and it differences
//! [`crate::response::static_polarizability`], which is molecular-only for
//! exactly the same reason — so under PBC it has no answer either.
//! `static_hyperpolarizability` therefore refuses a cell outright (batch 12
//! H5), which also means `--beta-step` reaches no difference on any production
//! surface.
//!
//! # Sign and index conventions
//!
//! `β[κ][λ][μ]` with all indices in `x, y, z`, atomic units
//! (`e³·a₀³·Eh⁻²`). The full third derivative of a smooth energy is symmetric
//! under every index permutation (Kleinman symmetry in the static limit),
//! which is what [`Hyperpolarizability::permutation_asymmetry`] measures.
//! Neither route enforces it: the difference route differences along `κ`
//! while `λ, μ` come from the polarizability tensor, and the symmetric
//! assembly is written NON-symmetrically (slot 0 is the contraction slot of
//! `⟨P^a, g[P^b, P^c]⟩` and every `Σ` is per slot). So agreement is a real
//! check on both.
//!
//! # Convergence policy (design §2.2)
//!
//! Every solve's `WARNING [cpscf]` line is carried in
//! [`Hyperpolarizability::warnings`] with `converged` and `provenance`. By
//! default the `2n+1` assembly REFUSES to build from an unconverged
//! response; [`BetaOptions::assembly`]`.allow_unconverged` continues and
//! returns the tensor flagged `converged = false`.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::assembly_2np1::{
    AssemblyOptions, SolveStatus, ThirdOrderFrozen, UnrestrictedFieldParts,
    field_first_order_legs_unrestricted, restricted_system, third_derivative,
    third_derivative_unrestricted, unrestricted_system,
};
use crate::response::observables::{BETA, ObservableSpec};
use crate::response::perturbation::Provenance;
use crate::response::polarizability::{
    field_coupling_operators, static_polarizability_and_response_with_config,
};
use crate::response::second_order::field_first_order_legs_from_parts;
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::third_derivative::{
    SpinDensities, restricted_g_bilinear, unrestricted_g_bilinear,
};

use super::polarizability::static_polarizability_from_state;

/// Default field step for the `β` difference (atomic units).
///
/// Small enough to stay linear-response-like, large enough that the `O(h²)`
/// truncation dominates the SCF's own convergence noise. The tests sweep it.
/// Only [`field_difference_hyperpolarizability`] reads it; the analytic route
/// takes no step at all.
pub const DEFAULT_FIELD_STEP: f64 = 2.0e-3;

/// Which route produced a [`Hyperpolarizability`].
///
/// Reported rather than implied: a value that came out of the difference route
/// must say so, and the two have completely different error budgets (machine
/// precision on a converged response versus `O(h²)` truncation).
/// The finite-field reference is available by an explicit call to
/// [`field_difference_hyperpolarizability`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BetaRoute {
    /// The symmetric `2n+1` assembly of design §13 row [`BETA`]: three
    /// first-order field solves, no finite differences anywhere.
    Analytic2np1,
    /// Canonical Fermi occupation and chemical-potential derivatives.
    AnalyticThermalEquilibrium,
    /// Static post-SCF CPCM-X energy on the analytic conductor charge curve.
    AnalyticPostScfTaylor,
    /// Central differences of the analytic polarizability in the field
    /// (six displaced SCF + CPHF points). Reachable only through
    /// [`field_difference_hyperpolarizability`] itself — the cross gate and
    /// the library entry point — never through
    /// [`static_hyperpolarizability`].
    FieldDifference,
}

impl BetaRoute {
    /// The catalogue row the route evaluates, or `None` for the
    /// finite-difference fallback (which is not a `2n+1` assembly and has no
    /// row).
    pub const fn observable(self) -> Option<ObservableSpec> {
        match self {
            Self::Analytic2np1 | Self::AnalyticThermalEquilibrium | Self::AnalyticPostScfTaylor => {
                Some(BETA)
            }
            Self::FieldDifference => None,
        }
    }
}

/// Controls of [`analytic_hyperpolarizability_with_options`].
#[derive(Clone, Debug, Default)]
pub struct BetaOptions {
    /// Response-solver controls of the three first-order field solves.
    pub solver: ResponseSolverConfig,
    /// The assembly's convergence policy.
    pub assembly: AssemblyOptions,
}

/// Numerical resolution of a two-step finite-field derivative.
#[derive(Clone, Debug)]
pub struct BetaDifferenceResolution {
    /// Per-component absolute error estimate in atomic units. It combines
    /// a second-order truncation estimate with the sample precision.
    /// It does not bound electronic-state or response-solver errors.
    pub estimated_errors: [[[f64; 3]; 3]; 3],
    /// Number of components whose magnitude does not exceed the estimate.
    pub unresolved_components: usize,
}

/// Static first hyperpolarizability.
#[derive(Clone, Debug)]
pub struct Hyperpolarizability {
    /// `tensor[κ][λ][μ]` in atomic units.
    pub tensor: [[[f64; 3]; 3]; 3],
    /// Which route produced [`Self::tensor`].
    pub route: BetaRoute,
    /// The field step the fallback route differenced with (a.u.); `0.0` on
    /// [`BetaRoute::Analytic2np1`], where no difference is taken.
    pub field_step: f64,
    /// Resolution estimate on the finite-difference route.
    pub difference_resolution: Option<BetaDifferenceResolution>,
    /// Worst CG residual over every response solve involved.
    pub max_cg_residual: f64,
    /// Every response solve behind the tensor converged (design §2.2).
    pub converged: bool,
    /// Every `WARNING [cpscf]` line, verbatim, plus the routing line when the
    /// fallback was taken (nothing swallowed).
    pub warnings: Vec<String>,
    /// The number of RESPONSE solves spent: `3` on the analytic route,
    /// `12 × 3 = 36` on the two-step difference route, with twelve SCFs.
    pub solve_count: usize,
    /// [`Provenance::Analytic`] on the converged analytic route,
    /// [`Provenance::FiniteDifference`] on the converged fallback, and the
    /// [`Provenance::Unconverged`] of the solves behind it in either case
    /// (design §2.2, §15(h)).
    pub provenance: Provenance,
}

/// Molecular vector component in the static normalization. For a fully
/// symmetric tensor this is the trace `Σ_a β_zaa`. Averaging the three
/// orderings gives the same rotational contraction for dispersive tensors.
pub(crate) fn molecular_beta_vector_z(tensor: &[[[f64; 3]; 3]; 3]) -> f64 {
    let symmetric = |a: usize| (tensor[2][a][a] + tensor[a][2][a] + tensor[a][a][2]) / 3.0;
    tensor[2][2][2] + symmetric(0) + symmetric(1)
}

impl Hyperpolarizability {
    /// The Cartesian molecular vector along `z`, computed by tracing the
    /// permutation-symmetric part of the tensor.
    pub fn vector_z(&self) -> f64 {
        molecular_beta_vector_z(&self.tensor)
    }

    /// `|β|` over all 27 components — the scale any tolerance is read against.
    pub fn max_abs(&self) -> f64 {
        let mut worst = 0.0f64;
        for plane in &self.tensor {
            for row in plane {
                for value in row {
                    worst = worst.max(value.abs());
                }
            }
        }
        worst
    }

    /// Worst violation of full index symmetry, RELATIVE to the largest
    /// component.
    ///
    /// `β` is a third derivative of a smooth function, so it is symmetric
    /// under every permutation of `κλμ` — exactly, and independently of the
    /// method. Neither route imposes it (module docs), so the permutations
    /// come from genuinely different arithmetic.
    pub fn permutation_asymmetry(&self) -> f64 {
        let scale = self.max_abs();
        if scale <= 0.0 {
            return 0.0;
        }
        let mut worst = 0.0f64;
        for k in 0..3 {
            for l in 0..3 {
                for m in 0..3 {
                    let reference = self.tensor[k][l][m];
                    for &other in &[
                        self.tensor[k][m][l],
                        self.tensor[l][k][m],
                        self.tensor[l][m][k],
                        self.tensor[m][k][l],
                        self.tensor[m][l][k],
                    ] {
                        worst = worst.max((reference - other).abs());
                    }
                }
            }
        }
        worst / scale
    }
}

/// Model scope of the analytic first hyperpolarizability. A typed error
/// identifies the missing response for a periodic cell or an iterated
/// q-vSZP basis. Post-SCF CPCM-X checks the conductor reference class.
///
/// Supported contributions include:
///
/// - **open shell** — [`crate::response::assembly_2np1::third_derivative_unrestricted`]
///   on the two spin channels, with the spin-resolved third-order kernel
///   `response::third_derivative::unrestricted_g_bilinear` (crate-internal, so
///   it is named rather than linked). No `U^{(FF)}` and therefore no open-shell second-order response
///   dependency: the symmetric `2n+1` form needs three FIRST-order legs only.
/// - **ALPB and electrostatic CPCM** — `G_solv = ½qᵀKq + const` with
///   `K` GEOMETRY-only, so `∂³E/∂q³` has no solvation channel at all (the
///   registry row `solvation.alpb` carries `density_polynomial_degree = 2`,
///   which is what keeps it out of the `{degree ≥ 3}` kernel set). The only
///   requirement is that the solvation potential sits in the CPHF kernel of
///   the first-order solves, and it does
///   (`cpscf_analytic_kernel_apply` → `alpb_solvation_kernel_analytic`, which
///   dispatches through `SolvationState::charge_potential` and therefore
///   covers CPCM identically). Self-consistent CPCM-X adds its higher restoring
///   charge derivatives, and post-SCF CPCM-X adds the Taylor correction along
///   the conductor density.
/// - **a finite applied field** — the reference state is simply converged in
///   that field. The perturbation operator `h^{F_κ}` is the same one
///   (`field_coupling_fock` is linear in `F` and independent of `P`, so it
///   does not move with the base field), the frozen `(F,F,F)` objects are
///   still the same proven zeros, and the kernel is unchanged (`dF/dP = 0`
///   for the field channel). `β` is then the third derivative AT that field.
/// - **NN shifts (`--nn`)** — `Δp` is a pure function of `(Z, R)`
///   (`NnModel::forward` reads atomic numbers and positions and nothing
///   else), so `∂Δp/∂F ≡ 0` and there is no chain rule to add. The shifted
///   parameters are baked into the converged state and the SCC potential, and
///   both `restricted_g_matrix` and the CPHF kernel read them from there.
pub fn analytic_beta_applies(molecule: &Molecule, scf_options: &GeneratedScfOptions) -> Result<()> {
    if molecule.cell().is_some() || scf_options.kpoint_grid.is_some() {
        return Err(periodic_beta_deferral());
    }
    require_fixed_basis_for_nonlinear_response(
        scf_options.iterate_qvszp_basis_charges,
        "first hyperpolarizability",
        "second",
    )?;
    if crate::solvation::cpcmx_post::requested(scf_options) {
        crate::solvation::cpcmx_post::electric::require_static_reference(molecule, scf_options, 3)?;
    }
    Ok(())
}

pub(super) fn require_fixed_basis_for_nonlinear_response(
    iterated: bool,
    observable: &str,
    density_order: &str,
) -> Result<()> {
    if iterated {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "{observable} with iterated q-vSZP basis charges requires {density_order}-order relaxation of the basis charges and AO metric"
            ),
            stage: "nonlinear response of the basis-charge fixed point".into(),
        });
    }
    Ok(())
}

pub(super) fn require_cpcmx_electric_response(
    scf_options: &GeneratedScfOptions,
    observable: &str,
) -> Result<()> {
    if scf_options
        .solvation
        .as_ref()
        .and_then(|request| request.cpcmx.as_ref())
        .is_some_and(|cpcmx| cpcmx.mode == crate::solvation::cpcmx::CpcmxMode::PostScf)
    {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "the {observable} of the total post-SCF CPCM-X energy, including the \
                 additive restoring free energy on the conductor density"
            ),
            stage: "post-SCF CPCM-X electric response".into(),
        });
    }
    Ok(())
}

/// The ONE typed deferral both `β` entry points refuse a periodic cell with.
///
/// `β` under PBC needs `U^{(FF)}` on the k stack: The periodic electric-field response landed the `d/dk`
/// covariant derivative and the first-order field response
/// ([`crate::dfpt::field`]), and the second-order field response on top of it
/// is what periodic third-order response owns. Neither route in this module can stand in for it —
/// the analytic assembly needs the position operator, and the field-difference
/// route differences a polarizability that is molecular-only for the same
/// reason.
fn periodic_beta_deferral() -> GxtbError {
    GxtbError::NotImplemented {
        feature: "hyperpolarizability (periodic)".to_string(),
        stage: "periodic third-order response (design §6/§14: periodic β/γ on the k-stacked U^F; the periodic electric-field response landed d/dk, \
                U^{(FF)} on the k-stack is next)"
            .to_string(),
    }
}

/// Analytic static `β` on the supported molecular references.
///
/// This is the registry entry point (`features.rs` row `beta`, CLI `--beta`,
/// Python `hyperpolarizability`, ASE): the routing happens INSIDE, so the
/// registry keeps naming one function, exactly as `ir-raman` keeps naming
/// `vibrational::vibrational_analysis`. Read [`Hyperpolarizability::route`]
/// and [`Hyperpolarizability::provenance`] to see which route ran.
///
/// `field_step` is validated here regardless of the route — it is part of this
/// entry point's argument contract, and a caller that passes a nonsensical
/// step has a bug whether or not the difference route is reachable.
///
/// # There is no reachable fallback here any more
///
/// A supported molecular reference uses the analytic tensor. Its CPCM-X
/// self-consistent response includes the restoring derivatives. The
/// post-SCF route differentiates the additive restoring energy
/// evaluated on the conductor Taylor density. The field-difference entry
/// point remains an explicit reference calculation.
///
/// # Errors
/// A periodic cell (a typed [`crate::error::GxtbError::NotImplemented`] naming
/// periodic third-order response), a non-positive or non-finite `field_step`, any SCF / response
/// failure, or an unconverged response under the default assembly policy.
pub fn static_hyperpolarizability(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    field_step: f64,
) -> Result<Hyperpolarizability> {
    // The periodic refusal is the SAME typed value `analytic_beta_applies`
    // uses, so the two cannot disagree about the stage that owns it.
    if molecule.cell().is_some() || scf_options.kpoint_grid.is_some() {
        return Err(periodic_beta_deferral());
    }
    if !(field_step > 0.0) || !field_step.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "hyperpolarizability field step must be positive, got {field_step}"
        )));
    }
    analytic_beta_applies(molecule, scf_options)?;
    analytic_hyperpolarizability(calculator, molecule, scf_options)
}

/// The fully-analytic `β` with the default solver and the default (refusing)
/// convergence policy. The 2n+1 route has three response solves. Post-SCF
/// CPCM-X solves the conductor density through third order.
///
/// # Errors
/// The typed scope refusals of [`analytic_beta_applies`], any SCF / response
/// failure, or an unconverged solve under the default policy.
pub fn analytic_hyperpolarizability(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<Hyperpolarizability> {
    analytic_hyperpolarizability_with_options(
        calculator,
        molecule,
        scf_options,
        &BetaOptions::default(),
    )
}

/// [`analytic_hyperpolarizability`] with explicit solver and assembly
/// controls.
///
/// # Errors
/// See [`analytic_hyperpolarizability`].
pub fn analytic_hyperpolarizability_with_options(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    beta_options: &BetaOptions,
) -> Result<Hyperpolarizability> {
    analytic_beta_applies(molecule, options)?;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    if crate::solvation::cpcmx_post::requested(options) {
        return static_post_scf_beta_from_state(&mut generated, options, beta_options);
    }
    if generated
        .electronic_state
        .electronic_kt
        .is_some_and(|kt| kt > 0.0)
    {
        return static_thermal_beta_from_state(&mut generated, options, beta_options);
    }
    static_integer_beta_from_state(&mut generated, options, beta_options)
}

fn static_integer_beta_from_state(
    generated: &mut crate::GeneratedScfState,
    options: &GeneratedScfOptions,
    beta_options: &BetaOptions,
) -> Result<Hyperpolarizability> {
    let nat = generated.scc_potential.molecule.len();
    // --- the three solves ----------------------------------------------------
    let (polarizability, first_order) = static_polarizability_and_response_with_config(
        generated,
        options,
        &beta_options.solver,
    )?;
    let solve_count = 3;
    debug_assert_eq!(solve_count, BETA.solve_count(nat));
    let status = SolveStatus {
        converged: polarizability.converged,
        max_residual: polarizability.max_cg_residual,
        iterations: polarizability.iterations,
    };
    // The SPIN structure of the CONVERGED state routes, not the requested
    // multiplicity: a state that came back unrestricted takes the UHF
    // assembly whatever the input said.
    let tensor = if generated.electronic_state.alpha_density.is_some() {
        unrestricted_beta_tensor(
            generated,
            options,
            &first_order,
            status,
            &beta_options.assembly,
        )?
    } else {
        restricted_beta_tensor(
            generated,
            options,
            &first_order,
            status,
            &beta_options.assembly,
        )?
    };
    for (a, plane) in tensor.iter().enumerate() {
        for row in plane {
            for value in row {
                if !value.is_finite() {
                    return Err(GxtbError::InvalidInput(format!(
                        "non-finite analytic β component in plane {a}"
                    )));
                }
            }
        }
    }
    Ok(Hyperpolarizability {
        tensor,
        route: BetaRoute::Analytic2np1,
        field_step: 0.0,
        difference_resolution: None,
        max_cg_residual: polarizability.max_cg_residual,
        converged: polarizability.converged,
        warnings: polarizability.warnings.clone(),
        solve_count,
        // The provenance of the tensor is the provenance of the three solves
        // behind it — the SAME `SolveStatus` the assembly refuses on, so a
        // result that only got out under `allow_unconverged` says so in its
        // type (design §2.2, §15(h)).
        provenance: status.provenance(),
    })
}

pub(super) fn static_thermal_beta_from_state(
    generated: &mut crate::GeneratedScfState,
    options: &GeneratedScfOptions,
    beta_options: &BetaOptions,
) -> Result<Hyperpolarizability> {
    let (response, warnings) =
        super::dynamic_beta::damped::equilibrium::tensor(generated, options, 2, &beta_options.solver)?;
    response
        .status
        .check("static thermal beta", &beta_options.assembly)?;
    Ok(Hyperpolarizability {
        tensor: std::array::from_fn(|a| {
            std::array::from_fn(|b| std::array::from_fn(|c| response.values[9 * a + 3 * b + c].re))
        }),
        route: BetaRoute::AnalyticThermalEquilibrium,
        field_step: 0.0,
        difference_resolution: None,
        max_cg_residual: response.status.max_residual,
        converged: response.status.converged,
        warnings,
        solve_count: response.count,
        provenance: response.status.provenance(),
    })
}

pub(super) fn static_post_scf_beta_from_state(
    generated: &mut crate::GeneratedScfState,
    options: &GeneratedScfOptions,
    beta_options: &BetaOptions,
) -> Result<Hyperpolarizability> {
    use crate::response::perturbation::PerturbationId;
    use crate::response::taylor_response::{TaylorResponseOptions, taylor_response_from_state};
    use crate::solvation::cpcmx_post::electric;

    let thermal = super::dynamic_beta::damped::is_thermal(generated);
    if thermal || generated.reference_class().is_unrestricted() {
        let restoration = electric::static_correction(
            generated, options, 3, &beta_options.solver, &beta_options.assembly,
        )?;
        let conductor = electric::conductor_options(options);
        let mut beta = if thermal {
            static_thermal_beta_from_state(generated, &conductor, beta_options)?
        } else {
            static_integer_beta_from_state(generated, &conductor, beta_options)?
        };
        for (i, plane) in beta.tensor.iter_mut().enumerate() {
            for (j, row) in plane.iter_mut().enumerate() {
                for (k, value) in row.iter_mut().enumerate() {
                    *value += restoration.dipole_derivative([i, j, k]);
                }
            }
        }
        beta.route = BetaRoute::AnalyticPostScfTaylor;
        beta.converged &= restoration.report.converged;
        beta.max_cg_residual = beta.max_cg_residual.max(restoration.report.max_residual);
        beta.solve_count += restoration.solve_count;
        if !beta.converged {
            let iterations = match beta.provenance {
                Provenance::Unconverged { iterations, .. } => iterations,
                _ => 0,
            };
            beta.provenance = Provenance::Unconverged {
                residual: beta.max_cg_residual,
                iterations: iterations + restoration.report.iterations,
            };
        }
        beta.warnings.extend(restoration.report.warnings);
        beta.warnings.push(
            "MODEL [CPCM-X post-SCF] The electric energy derivatives include the restoring correction on the conductor Taylor density.".into(),
        );
        return Ok(beta);
    }

    let directions = [0, 1, 2].map(|axis| PerturbationId::ElectricField { axis });
    let controls = TaylorResponseOptions {
        solver: beta_options.solver,
        assembly: beta_options.assembly,
    };
    let result = taylor_response_from_state(generated, options, &directions, 3, &controls)?;
    let mut tensor = [[[0.0; 3]; 3]; 3];
    for (a, plane) in tensor.iter_mut().enumerate() {
        for (b, row) in plane.iter_mut().enumerate() {
            for (c, value) in row.iter_mut().enumerate() {
                let mut alpha = [0; 3];
                for axis in [a, b, c] {
                    alpha[axis] += 1;
                }
                *value = -result.energy_derivative(&alpha, &controls.assembly)?;
            }
        }
    }
    let provenance = result.report.provenance();
    Ok(Hyperpolarizability {
        tensor,
        route: BetaRoute::AnalyticPostScfTaylor,
        field_step: 0.0,
        difference_resolution: None,
        max_cg_residual: result.report.max_residual,
        converged: result.converged,
        warnings: result.warnings,
        solve_count: result.solve_count,
        provenance,
    })
}

/// The 27 components of the CLOSED-SHELL symmetric `2n+1` assembly.
///
/// Extracted from [`analytic_hyperpolarizability_with_options`] verbatim when
/// the open-shell sibling was added: the operation order, the term order and
/// every expression are unchanged, so the closed-shell numbers are
/// bit-identical to analytic production β (the route-agreement gate pins them).
///
/// `g[P^b, P^c]` depends only on the two kernel slots, so the `(b, c)` loop is
/// OUTSIDE and the bilinear is built once per pair — 9 kernel builds instead
/// of 27. The closure asserts (debug) that the assembly really hands it those
/// two densities, so the hoist cannot silently answer the wrong question if
/// the term order ever moves.
fn restricted_beta_tensor(
    generated: &mut crate::integrals::GeneratedScfState,
    options: &GeneratedScfOptions,
    first_order: &crate::response::polarizability::FieldResponse,
    status: SolveStatus,
    assembly: &AssemblyOptions,
) -> Result<[[[f64; 3]; 3]; 3]> {
    let missing = |what: &str| GxtbError::InvalidInput(format!("analytic β requires {what}"));
    let (propagator, _system) = restricted_system(generated)?;
    let density_total = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing("the converged density"))?;
    let field_operators = field_coupling_operators(&mut generated.scc_potential, &density_total)?;
    let amplitudes = first_order
        .u_restricted
        .clone()
        .ok_or_else(|| missing("the restricted first-order field amplitudes"))?;
    let legs = field_first_order_legs_from_parts(
        generated,
        options,
        &propagator,
        &field_operators,
        &first_order.dp_dfield,
        &amplitudes,
    )?;

    let frozen = ThirdOrderFrozen::field_triple()?;
    let mut tensor = [[[0.0f64; 3]; 3]; 3];
    for b in 0..3 {
        for c in 0..3 {
            let g_bc = restricted_g_bilinear(
                &generated.electronic_state,
                &generated.scc_potential,
                options,
                &legs[b].density,
                &legs[c].density,
            )?;
            let mut g = |x: &Matrix, y: &Matrix| -> Result<Matrix> {
                debug_assert!(
                    std::ptr::eq(x, &legs[b].density) && std::ptr::eq(y, &legs[c].density),
                    "the 2n+1 assembly changed which densities it contracts through g[·,·]; \
                     the hoisted bilinear above is no longer the right one"
                );
                Ok(g_bc.clone())
            };
            for a in 0..3 {
                let e3 = third_derivative(
                    &propagator,
                    [&legs[a], &legs[b], &legs[c]],
                    &frozen,
                    &mut g,
                    status,
                    assembly,
                )?;
                // β = −∂³E/∂F³ (module docs; the same sign convention the
                // polarizability carries).
                tensor[a][b][c] = -e3;
            }
        }
    }
    Ok(tensor)
}

/// The 27 components of the OPEN-SHELL symmetric `2n+1` assembly — the same
/// three first-order field legs, resolved per spin.
///
/// The structure mirrors the closed-shell body exactly, with three
/// substitutions and NO new solve:
///
/// - two propagators ([`unrestricted_system`], `f = 1` occupations) instead of
///   one, and two sets of legs
///   ([`field_first_order_legs_unrestricted`]) whose first-order Focks carry
///   the COUPLED analytic UCPHF kernel;
/// - the spin-resolved third-order kernel [`unrestricted_g_bilinear`], whose
///   two blocks are hoisted out of the `a` loop exactly as the restricted
///   bilinear is (9 builds, not 27);
/// - [`third_derivative_unrestricted`], which is theory §4 summed over the two
///   block-diagonal spin channels.
///
/// `U^{(FF)}` never appears: the symmetric `2n+1` form spends three FIRST-order
/// legs and no second-order pair, so the still-refused open-shell second-order response second-order
/// field response is not on this path.
fn unrestricted_beta_tensor(
    generated: &mut crate::integrals::GeneratedScfState,
    options: &GeneratedScfOptions,
    first_order: &crate::response::polarizability::FieldResponse,
    status: SolveStatus,
    assembly: &AssemblyOptions,
) -> Result<[[[f64; 3]; 3]; 3]> {
    let missing =
        |what: &str| GxtbError::InvalidInput(format!("open-shell analytic β requires {what}"));
    let system = unrestricted_system(generated)?;
    let base_alpha = generated
        .electronic_state
        .alpha_density
        .clone()
        .ok_or_else(|| missing("the converged α density"))?;
    let base_beta = generated
        .electronic_state
        .beta_density
        .clone()
        .ok_or_else(|| missing("the converged β density"))?;
    let density_total = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing("the converged total density"))?;
    let field_operators = field_coupling_operators(&mut generated.scc_potential, &density_total)?;
    let dp_alpha = first_order
        .dp_alpha
        .clone()
        .ok_or_else(|| missing("dP^α/dF"))?;
    let dp_beta = first_order
        .dp_beta
        .clone()
        .ok_or_else(|| missing("dP^β/dF"))?;
    let u_alpha = first_order
        .u_alpha
        .clone()
        .ok_or_else(|| missing("the α first-order field amplitudes"))?;
    let u_beta = first_order
        .u_beta
        .clone()
        .ok_or_else(|| missing("the β first-order field amplitudes"))?;
    let legs = field_first_order_legs_unrestricted(
        generated,
        options,
        &system,
        &UnrestrictedFieldParts {
            field_operators: &field_operators,
            dp_alpha: &dp_alpha,
            dp_beta: &dp_beta,
            u_alpha: &u_alpha,
            u_beta: &u_beta,
        },
    )?;

    // Every frozen object of the (F, F, F) tuple is STILL a proven zero for an
    // open shell, and for the same three reasons: the frozen energy is linear
    // in `F` (so `E^(abc)_frozen` and `F^(jk)_frozen` vanish), the field's
    // operator `h^{F_κ}` is `P`-independent — for BOTH spin Focks — (so the
    // density partner `F^(i)_P` vanishes) and the field moves no metric (so
    // every `S^(...)` vanishes). None of the three arguments used the closed
    // shell. `field_triple()` re-verifies them through the perturbation
    // surface here as it does on the restricted path — never asserted away.
    let frozen = ThirdOrderFrozen::field_triple()?;
    let base = SpinDensities {
        alpha: &base_alpha,
        beta: &base_beta,
    };
    let mut tensor = [[[0.0f64; 3]; 3]; 3];
    for b in 0..3 {
        for c in 0..3 {
            let (g_alpha, g_beta) = unrestricted_g_bilinear(
                &generated.electronic_state,
                &generated.scc_potential,
                options,
                base,
                SpinDensities {
                    alpha: &legs[0][b].density,
                    beta: &legs[1][b].density,
                },
                SpinDensities {
                    alpha: &legs[0][c].density,
                    beta: &legs[1][c].density,
                },
            )?;
            for a in 0..3 {
                let e3 = third_derivative_unrestricted(
                    [&system.alpha, &system.beta],
                    [
                        [&legs[0][a], &legs[0][b], &legs[0][c]],
                        [&legs[1][a], &legs[1][b], &legs[1][c]],
                    ],
                    &frozen,
                    [&g_alpha, &g_beta],
                    status,
                    assembly,
                )?;
                tensor[a][b][c] = -e3;
            }
        }
    }
    Ok(tensor)
}

/// Static `β` by central differences of the analytic polarizability — the
/// FALLBACK route and the analytic route's cross gate (module docs).
///
/// Closed and open shell both work: `static_polarizability_from_state` routes
/// on the converged state, so the UHF path uses UCPHF throughout.
///
/// # Errors
/// A periodic cell, a non-positive `field_step`, or any SCF / response
/// failure.
pub fn field_difference_hyperpolarizability(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    field_step: f64,
) -> Result<Hyperpolarizability> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "the hyperpolarizability is molecular-only: it differentiates the polarizability, \
             which needs the position operator, and that is ill-defined under PBC"
                .to_string(),
        ));
    }
    if !(field_step > 0.0) || !field_step.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "hyperpolarizability field step must be positive, got {field_step}"
        )));
    }
    require_cpcmx_electric_response(scf_options, "first hyperpolarizability")?;

    // A tighter SCF than the default: β differences two polarizabilities whose
    // difference is small, so the SCF's convergence noise must sit well below
    // the physical signal. This is a property of THIS route only — the
    // analytic assembly reads one converged density and needs no such margin.
    let mut options = scf_options.clone();
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-11);
    options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-9);
    options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-9);

    let base_field = options.electric_field.unwrap_or([0.0; 3]);
    let mut max_cg_residual = 0.0_f64;
    let mut converged = true;
    let mut iterations = 0usize;
    let mut warnings = Vec::new();
    let (tensor, resolution) = beta_from_field_samples(base_field, field_step, |field| {
        let mut shifted = options.clone();
        shifted.electric_field = Some(field);
        let mut generated = calculator.generate_scf_state(molecule, shifted.clone())?;
        let polarizability = static_polarizability_from_state(&mut generated, &shifted)?;
        max_cg_residual = max_cg_residual.max(polarizability.max_cg_residual);
        let reference_converged = generated.scc_converged && generated.scf.converged;
        converged &= polarizability.converged && reference_converged;
        iterations += polarizability.iterations;
        warnings.extend(polarizability.warnings);
        if !reference_converged {
            warnings.push(format!(
                "WARNING [field difference] the displaced reference at {field:?} did not converge"
            ));
        }
        Ok(AlphaFieldSample {
            tensor: polarizability.tensor,
            absolute_uncertainty: 0.0,
        })
    })?;
    if resolution.unresolved_components > 0 {
        warnings.push(format!(
            "WARNING [field difference] {} of 27 beta components are at or below the \
             estimated numerical resolution from two field steps; electronic convergence \
             is reported separately",
            resolution.unresolved_components
        ));
    }
    // A converged difference route is FINITE-DIFFERENCE provenance, never
    // `Analytic`: design §15(e) admits it in cross gates and as the fallback,
    // and the type is what says so. The "did it converge?" → `Provenance`
    // mapping itself goes through the SINGLE site design §2.2 names
    // ([`Provenance::from_convergence_with`]), which takes the converged
    // provenance as an argument precisely so this route does not have to
    // open-code the unconverged branch a second time.
    let provenance = Provenance::from_convergence_with(
        Provenance::FiniteDifference { step: field_step },
        converged,
        max_cg_residual,
        iterations,
    );
    Ok(Hyperpolarizability {
        tensor,
        route: BetaRoute::FieldDifference,
        field_step,
        difference_resolution: Some(resolution),
        max_cg_residual,
        converged,
        warnings,
        solve_count: 36,
        provenance,
    })
}

type BetaTensor = [[[f64; 3]; 3]; 3];

struct AlphaFieldSample {
    tensor: [[f64; 3]; 3],
    absolute_uncertainty: f64,
}

/// Keep the central difference at the requested step. The half-step only
/// estimates the truncation and the effect of finite sample precision.
fn beta_from_field_samples(
    base: [f64; 3],
    step: f64,
    mut alpha: impl FnMut([f64; 3]) -> Result<AlphaFieldSample>,
) -> Result<(BetaTensor, BetaDifferenceResolution)> {
    let mut tensor = [[[0.0; 3]; 3]; 3];
    let mut estimated_errors = [[[0.0; 3]; 3]; 3];
    let mut unresolved_components = 0;
    for axis in 0..3 {
        let center = base[axis];
        let positions = [
            center - step,
            center - 0.5 * step,
            center,
            center + 0.5 * step,
            center + step,
        ];
        if positions.iter().any(|x| !x.is_finite()) || positions.windows(2).any(|p| p[0] >= p[1]) {
            return Err(GxtbError::InvalidInput(format!(
                "finite-field beta: step {step:.6e} cannot resolve distinct fields \
                 about component {axis} of the reference"
            )));
        }
        let mut evaluate = |index: usize| {
            let mut field = base;
            field[axis] = positions[index];
            alpha(field)
        };
        let minus = evaluate(0)?;
        let fine_minus = evaluate(1)?;
        let fine_plus = evaluate(3)?;
        let plus = evaluate(4)?;
        let h = 0.5 * positions[4] - 0.5 * positions[0];
        let fine_h = 0.5 * positions[3] - 0.5 * positions[1];
        let truncation_factor = 1.0 / (1.0 - (fine_h / h).powi(2));

        for row in 0..3 {
            for column in 0..3 {
                let slope = |positive: &AlphaFieldSample, negative: &AlphaFieldSample, width| {
                    let p = positive.tensor[row][column];
                    let m = negative.tensor[row][column];
                    let p_noise = positive.absolute_uncertainty.max(f64::EPSILON * p.abs());
                    let m_noise = negative.absolute_uncertainty.max(f64::EPSILON * m.abs());
                    (
                        0.5 * (p - m) / width,
                        (0.5 * p_noise + 0.5 * m_noise) / width,
                    )
                };
                // Alpha and beta share the energy derivative's minus sign.
                // Beta is the positive field derivative of alpha.
                let (coarse, coarse_noise) = slope(&plus, &minus, h);
                let (fine, fine_noise) = slope(&fine_plus, &fine_minus, fine_h);
                if !coarse.is_finite() || !fine.is_finite() {
                    return Err(GxtbError::InvalidInput(
                        "finite-field beta: a polarizability difference is nonfinite".into(),
                    ));
                }
                // The coarse h² error is extrapolated from the difference of
                // the two slopes. Both slope uncertainties enter that estimate.
                let error = truncation_factor * ((coarse - fine).abs() + coarse_noise + fine_noise)
                    + coarse_noise;
                tensor[axis][row][column] = coarse;
                estimated_errors[axis][row][column] = error;
                unresolved_components += usize::from(coarse.abs() <= error);
            }
        }
    }
    Ok((
        tensor,
        BetaDifferenceResolution {
            estimated_errors,
            unresolved_components,
        },
    ))
}

#[cfg(test)]
mod difference_resolution_tests {
    use super::*;

    #[test]
    fn a_converged_polarizability_can_leave_the_beta_difference_unresolved() {
        for (baseline, exact_beta, eta) in [(1.0e8, 1.0e-4, 2.0e-8), (1.0, 0.2, 1.0e-13)] {
            for step in [0.01_f64, 0.001, 0.0001, 0.00001] {
                let mut samples = 0;
                let (tensor, resolution) = beta_from_field_samples([0.0; 3], step, |field| {
                    samples += 1;
                    let x = field[0];
                    let mut tensor = [[0.0; 3]; 3];
                    tensor[0][0] = baseline + exact_beta * x + 2.0 * x.powi(3) + x.signum() * eta;
                    Ok(AlphaFieldSample {
                        tensor,
                        absolute_uncertainty: eta,
                    })
                })
                .unwrap();
                assert_eq!(samples, 12);
                let measured_beta = tensor[0][0][0];
                let estimate = resolution.estimated_errors[0][0][0];
                let central_reference = exact_beta + 2.0 * step * step;
                let envelope = (eta + 2.0 * f64::EPSILON * baseline) / step;
                assert!((measured_beta - central_reference).abs() <= envelope);
                assert!((measured_beta - exact_beta).abs() <= estimate);
                if baseline == 1.0e8 && step <= 1.0e-4 {
                    assert_eq!(resolution.unresolved_components, 27);
                } else if baseline == 1.0 {
                    assert_eq!(resolution.unresolved_components, 26);
                    assert!(estimate < 0.002);
                }
                println!(
                    "alpha scale {baseline:.1e}, step {step:.1e}, beta {measured_beta:.6e}, \
                     error estimate {estimate:.6e}, unresolved {}",
                    resolution.unresolved_components
                );
            }
        }
    }

    #[test]
    fn a_field_step_below_reference_coordinate_precision_never_calls_scf() {
        let error = beta_from_field_samples([0.25, 0.0, 0.0], 1.0e-20, |_| {
            panic!("an indistinguishable field displacement must be rejected first")
        })
        .unwrap_err();
        assert!(error.to_string().contains("cannot resolve distinct fields"));
    }

    #[test]
    fn real_electronic_convergence_does_not_certify_an_unresolved_field_difference() {
        use crate::molecule::Atom;
        use crate::parameters::ParameterStore;

        let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let geometry = Molecule::new(
            vec![
                Atom {
                    atomic_number: 2,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 1.7],
                },
            ],
            1,
        )
        .unwrap();
        let mut options = GeneratedScfOptions::default();
        options.scf.electronic_kt = Some(0.0);
        let unresolved =
            field_difference_hyperpolarizability(&calc, &geometry, &options, 1.0e-20).unwrap();
        assert!(unresolved.converged);
        assert!(
            unresolved
                .warnings
                .iter()
                .any(|line| line.contains("estimated numerical resolution"))
        );
        let uncertain = unresolved.difference_resolution.unwrap();
        assert!(uncertain.estimated_errors[2][2][2] > unresolved.tensor[2][2][2].abs());
        let resolved =
            field_difference_hyperpolarizability(&calc, &geometry, &options, 1.0e-3).unwrap();
        let diagnostics = resolved.difference_resolution.unwrap();
        let beta = resolved.tensor[2][2][2];
        let error = diagnostics.estimated_errors[2][2][2];
        assert!(resolved.converged);
        assert!(beta.abs() > 1.0e-4 && error < beta.abs() * 1.0e-3);
        assert_eq!(resolved.solve_count, 36);
        println!(
            "HeH+ resolved beta_zzz {beta:.9e} a.u., estimated error {error:.3e}, \
             tiny-field beta {:.3e} a.u. with error {:.3e}",
            unresolved.tensor[2][2][2], uncertain.estimated_errors[2][2][2]
        );
    }
}
