// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The NN-xTB molecular ANALYTIC Hessian: the full `3N × 3N` second derivative
//! of the deployed NN-xTB energy `E(R) = E_g-xTB(R, Δp(R))`, with the
//! network's parameter shifts following the nuclei.
//!
//! # The object
//!
//! Along the network's PATH `c_a` — the nucleus coordinate `R_a` moves and
//! every parameter shift follows, `Δp(R + t e_a) = Δp + t·Δp_{R,a} +
//! ½t²·Δp_{RR,aa} + …` — the NN-xTB energy is an ordinary function of `t`, and
//! its Hessian is the second derivative of the converged SCF energy along two
//! such paths. The non-stationary 2n+1 form over the frozen Lagrangian
//! `L[P, W; λ] = E[P; λ] − Tr[W (S(λ) − 1)]` (the form
//! [`fn@super::force_adjoint`] uses for `∂²E/∂Δp∂R`) gives it with ONE density
//! response per coordinate:
//!
//! ```text
//! H_ab = ∂²L/∂c_a∂c_b|_{P,W} + Tr(P^{(c_a)} F^{(c_b)}) − Tr(W^{(c_a)} S^{(c_b)})
//! ```
//!
//! * `∂²L/∂c_a∂c_b|_{P,W}` is the frozen functional
//!   ([`crate::response::strain_frozen`]) differentiated along the paths by
//!   LOCAL second-order adjoints
//!   (`crate::response::strain_frozen::path_hessian`): every term of the
//!   functional is one small second-order Jet over its own variables
//!   (positions, parameter slots, descriptor drivers, Mulliken charges, AES
//!   moments, anisotropy fields), and the path Hessian is `WᵀGW` plus the
//!   drivers' and the slots' own curvature, with every slot following the
//!   network's exact nuclear Jacobian and second-order path coefficient
//!   (through the bounded map). The atom-pair Route-A seeds that evaluated the
//!   whole functional per pair are the gate reference of that module.
//! * `F^{(c_b)}`, `S^{(c_b)}` are the first-order frozen Fock and metric along
//!   the path, from the frozen kernel Jet
//!   (`FrozenKernelJet::fock_first_order_along_path`): the geometric
//!   `F^{(R)}` plus every parameter channel, in one evaluation.
//! * `P^{(c_a)}`, `W^{(c_a)}` are the SCF responses to the whole path: one
//!   CPHF solve per coordinate with the right-hand side built from
//!   `(F^{(c_a)}, S^{(c_a)})` — the same `3N` solves the fixed-parameter
//!   Hessian needs, only with the network's channels in the right-hand side.
//!   `W^{(c)} = d(½ P F P)/dc`, certified at the converged point.
//!
//! `increment` is the one class the seed does not place (it is a per-atom
//! additive energy, `E ∋ Σ_A (e_A + Δp_A)`); its whole contribution is
//! `Σ_A Δp_{RR,A}`, added in closed form.
//!
//! # Scope and cost
//!
//! Molecular, closed shell, integer occupations (the `W = ½PFP` identity is
//! measured and a smeared reference refused; the SCF is converged to at least
//! density/residual 1e-10 and energy 1e-12 for it). The frozen part is one
//! local Jet per shell pair, atom pair and (for the D4 three-body term) atom
//! triple plus dense `O(N³)` contractions, instead of the `nat(nat+1)/2`
//! evaluations of the whole functional the atom-pair route took (MEASURED
//! 3.3 s per pair for caffeine,). The response part is `3N` path
//! Fock evaluations and `3N` CPHF solves.

use std::sync::Arc;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, cphf_geometry_rhs};
use crate::integrals::GeneratedScfOptions;
use crate::jet::builder::CartesianOverlapSeed;
use crate::jet::seed::SEEDED_PARAM_CLASSES;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::response::kernel_jet::FrozenKernelJet;
use crate::response::solver::{self, Amplitude, Density, ResponseReport, ResponseSystem};
use crate::response::strain_frozen::FrozenContext;
use crate::response::strain_frozen::path_hessian::{
    ParameterPath, PathParameter, SlotCurvature, frozen_path_hessian,
};

use super::bound::Parameterization;
use super::model::NnModel;
use super::registry::class;

/// Dense `nao × nao` matrices one path CPHF column holds at once (the
/// right-hand side, the solver's Krylov vectors, the density and `W`
/// responses and their products), for the column concurrency budget.
const PATH_COLUMN_WORK_MATRICES: usize = 16;

/// The analytic NN-xTB Hessian and its verdicts.
#[derive(Clone, Debug)]
pub struct NnHessianReport {
    /// `3N × 3N`, Eh/bohr², symmetrized.
    pub cartesian: Matrix,
    /// Every path CPHF solve converged.
    pub converged: bool,
    /// Largest relative CPHF residual.
    pub max_residual: f64,
    /// `max |H_ab − H_ba|` (Eh/bohr²) before symmetrization — the defect the
    /// symmetrization removes, reported as `HessianReport::antisymmetry` is.
    pub antisymmetry: f64,
    /// The solver's warnings.
    pub warnings: Vec<String>,
    /// Parameter slots that ride on the path (seeded classes, covered atoms).
    pub path_slots: usize,
    /// Whole-functional atom-pair evaluations of the frozen part: `0` since the
    /// local-adjoint path route (kept so the report layout stays).
    pub pair_evaluations: usize,
}

impl NnHessianReport {
    /// The ordinary [`crate::hessian::HessianReport`] of this Hessian (analytic
    /// provenance), for the surfaces that report every Hessian the same way.
    pub fn into_hessian_report(self) -> crate::hessian::HessianReport {
        crate::hessian::HessianReport {
            cartesian: self.cartesian,
            converged: self.converged,
            warnings: self.warnings,
            max_cg_residual: self.max_residual,
            antisymmetry: self.antisymmetry,
            provenance: crate::response::perturbation::Provenance::Analytic,
        }
    }
}

/// The Hessian of the deployed NN-xTB energy: [`consistent_analytic_hessian`]
/// for a closed-shell molecule and a model without a density head, the same
/// expression from `super::path_hessian` for a density head (local terms) and
/// for an open shell or a cell (second-order seeds).
///
/// # Errors
/// As the route taken; thermally smeared occupations.
pub fn consistent_hessian(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
) -> Result<crate::hessian::HessianReport> {
    let options = super::following::following_options(model, molecule, scf_options)?;
    super::path_hessian::following_hessian(calculator, molecule, &options, solver_config)
}

/// The classes whose slots ride on a Route-A path variable: every class the
/// seed places, plus `hubbard_derivs` (placed on the third-order `γ3`).
pub(super) fn path_classes() -> Vec<&'static str> {
    let mut classes: Vec<&'static str> = SEEDED_PARAM_CLASSES.to_vec();
    classes.push("hubbard_derivs");
    classes
}

/// One parameter slot on the path: its class, its index, whether the seed
/// carries it in the log direction, and where its derivative rows live.
struct PathSlot {
    class: &'static str,
    slot: usize,
    multiplicative: bool,
}

/// Every slot of a path class that the seed can place on `seed`'s basis and
/// that the network actually moves (a slot whose Jacobian row and Hessian are
/// exactly zero contributes nothing and is not carried).
fn path_slots(
    network: &NetworkPath,
    seed: &CartesianOverlapSeed,
    nat: usize,
) -> Result<Vec<PathSlot>> {
    let ndof = 3 * nat;
    let mut slots: Vec<PathSlot> = Vec::new();
    for id in path_classes() {
        let Some(jacobian) = network.jacobians().get(id) else {
            continue;
        };
        let entry = class(id)?;
        for slot in 0..jacobian.nrows() {
            if !super::adjoint_jet::slot_is_seeded(seed, seed.shells(), entry, slot, nat) {
                continue;
            }
            let moves = (0..ndof).any(|a| jacobian[(slot, a)] != 0.0) || network.curves(id, slot);
            if moves {
                slots.push(PathSlot {
                    class: entry.id,
                    slot,
                    multiplicative: entry.parameterization == Parameterization::Multiplicative,
                });
            }
        }
    }
    Ok(slots)
}

/// `μ = ∂E/∂(raw output)` at the network's shifts for the contracted route.
///
/// Where the streamed gradient serves the molecule (the screens of
/// [`crate::nn::consistent_calculate`]'s streamed route), the slopes are the
/// consistent gradient's: the analytic classes from the traced state and the
/// mechanism-B/C classes contracted from the streamed gradient's captured
/// adjoints (`nn::adjoint_contracted`), on a streamed state converged at the
/// same shifts and the same tolerances as `state`. Otherwise the analytic
/// slopes of `state` itself with the frozen-functional (Jet) columns.
fn network_slopes(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    state: &crate::integrals::GeneratedScfState,
    values: &super::shifts::NnParameterShifts,
) -> Result<super::shifts::NnParameterShifts> {
    let mut options = scf_options.clone();
    options.nn_shifts = Some(Arc::new(values.clone()));
    options.include_derivative_buffers = true;
    let tolerances = &state.scc_options.scf;
    options.scf.density_tolerance = options
        .scf
        .density_tolerance
        .min(tolerances.density_tolerance);
    options.scf.residual_tolerance = options
        .scf
        .residual_tolerance
        .min(tolerances.residual_tolerance);
    options.scf.energy_tolerance = options
        .scf
        .energy_tolerance
        .min(tolerances.energy_tolerance);
    let streamed = crate::calculator::streams_by_default(molecule, &options)
        && super::adjoint_contracted::contracted_route_refusal(calculator, molecule, &options)
            .is_none()
        && super::registry::implemented_classes().all(|entry| {
            super::adjoint_analytic::ANALYTIC_CLASSES.contains(&entry.id)
                || super::adjoint_contracted::CONTRACTED_CLASSES.contains(&entry.id)
        });
    if !streamed {
        return super::adjoint_analytic::energy_gradient_hybrid_from_state(
            calculator,
            molecule,
            scf_options,
            state,
            values,
            super::adjoint::DEFAULT_RAW_STEP,
        );
    }
    let (_, streamed_state, _, captured) =
        crate::calculator::streamed_gradient_captured(calculator, molecule, options)?;
    let mut slopes = super::adjoint_analytic::analytic_energy_gradient_from_state_traced(
        calculator,
        molecule,
        &streamed_state,
        values,
        Some(&captured),
    )?;
    let contracted = super::adjoint_contracted::contracted_energy_gradient_from_state(
        calculator,
        molecule,
        &streamed_state,
        &captured,
        values,
    )?;
    for id in super::adjoint_contracted::CONTRACTED_CLASSES {
        if let Some(column) = contracted.raw(id) {
            slopes.set(id, column.to_vec())?;
        }
    }
    Ok(slopes)
}

/// The network's derivatives along the nuclear paths, bounded.
enum NetworkPath {
    /// Every output's bounded Jacobian and full `3N × 3N` Hessian (the
    /// atom-pair Taylor route; narrow widths).
    Pairs(super::model::NuclearOutputDerivatives),
    /// The bounded Jacobians, the bounded map's own curvature per slot, and
    /// the network's slope-contracted Hessian (wide widths).
    Contracted(Box<ContractedNetwork>),
}

/// The contracted route's data.
struct ContractedNetwork {
    /// Per class: `B'(x) ∂x/∂R`, `[slot][3N]`.
    jacobians: std::collections::BTreeMap<&'static str, Matrix>,
    /// Per class: `∂x/∂R`, `[slot][3N]` (raw).
    raw_jacobians: std::collections::BTreeMap<&'static str, Matrix>,
    /// Per class and slot: `B''(x)`.
    second: std::collections::BTreeMap<&'static str, Vec<f64>>,
    /// `Σ_s μ_s ∇²x_s`, `μ = ∂E/∂x` at the converged state.
    curvature: Matrix,
    /// Per atom, `∂E/∂Δp_A` of the `increment` class (`μ_A / B'(x_A)`).
    increment_slope: Vec<f64>,
}

impl NetworkPath {
    /// The contracted route: `μ` from the converged state, then the tangents
    /// and Hessian-vector products along every Cartesian coordinate.
    fn contracted(
        calculator: &GxtbCalculator,
        model: &NnModel,
        molecule: &Molecule,
        scf_options: &GeneratedScfOptions,
        state: &crate::integrals::GeneratedScfState,
        values: &super::shifts::NnParameterShifts,
    ) -> Result<Self> {
        use crate::nn::bound::{bounded_shift_derivative, bounded_shift_second_derivative};
        let nat = molecule.len();
        let ndof = 3 * nat;
        let slopes = network_slopes(calculator, molecule, scf_options, state, values)?;
        let directions: Vec<Vec<[f64; 3]>> = (0..ndof)
            .map(|c| {
                let mut direction = vec![[0.0f64; 3]; nat];
                direction[c / 3][c % 3] = 1.0;
                direction
            })
            .collect();
        let hvp = model.contracted_hessian_products(molecule, &slopes, &directions)?;
        let mut jacobians = std::collections::BTreeMap::new();
        let mut raw_jacobians = std::collections::BTreeMap::new();
        let mut second = std::collections::BTreeMap::new();
        for id in values.class_ids() {
            let entry = class(id)?;
            let raw = values.raw(id).expect("class");
            let mut raw_jacobian = Matrix::zeros(raw.len(), ndof);
            for (c, tangent) in hvp.tangents.tangents.iter().enumerate() {
                let column = tangent.raw(id).ok_or_else(|| {
                    GxtbError::InvalidInput(format!("NN Hessian: no tangent of class {id}"))
                })?;
                for (slot, &value) in column.iter().enumerate() {
                    raw_jacobian[(slot, c)] = value;
                }
            }
            let mut jacobian = raw_jacobian.clone();
            for (slot, &x) in raw.iter().enumerate() {
                let d = bounded_shift_derivative(x, entry.bound);
                for c in 0..ndof {
                    jacobian[(slot, c)] *= d;
                }
            }
            second.insert(
                entry.id,
                raw.iter()
                    .map(|&x| bounded_shift_second_derivative(x, entry.bound))
                    .collect(),
            );
            jacobians.insert(entry.id, jacobian);
            raw_jacobians.insert(entry.id, raw_jacobian);
        }
        let mut curvature = Matrix::zeros(ndof, ndof);
        for (b, product) in hvp.products.iter().enumerate() {
            for a in 0..ndof {
                curvature[(a, b)] = product[a / 3][a % 3];
            }
        }
        let increment_slope = match (slopes.raw("increment"), values.raw("increment")) {
            (Some(mu), Some(raw)) => {
                let bound = class("increment")?.bound;
                mu.iter()
                    .zip(raw)
                    .map(|(&mu, &x)| {
                        let d = bounded_shift_derivative(x, bound);
                        if d == 0.0 { 0.0 } else { mu / d }
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        Ok(Self::Contracted(Box::new(ContractedNetwork {
            jacobians,
            raw_jacobians,
            second,
            curvature,
            increment_slope,
        })))
    }

    /// The bounded Jacobians, `[slot][3N]` per class.
    fn jacobians(&self) -> &std::collections::BTreeMap<&'static str, Matrix> {
        match self {
            Self::Pairs(bounded) => &bounded.jacobians,
            Self::Contracted(network) => &network.jacobians,
        }
    }

    /// The slots' path in the frozen path Hessian's convention: the first-order
    /// rates, and the second-order coefficient each slot's increment carries —
    /// the whole bounded Hessian (narrow networks), or only the bounded map's
    /// `B''(x) x_a x_b` (the contracted route; the network's own curvature is
    /// added once, contracted, by [`Self::add_unseeded_curvature`]).
    fn parameter_path(&self, slots: &[PathSlot], ndof: usize) -> ParameterPath {
        let parameters: Vec<PathParameter> = slots
            .iter()
            .map(|slot| PathParameter {
                class: slot.class,
                slot: slot.slot,
                multiplicative: slot.multiplicative,
            })
            .collect();
        let mut rates = Matrix::zeros(slots.len(), ndof);
        for (k, slot) in slots.iter().enumerate() {
            let jacobian = &self.jacobians()[slot.class];
            for a in 0..ndof {
                rates[(k, a)] = jacobian[(slot.slot, a)];
            }
        }
        let curvature = match self {
            Self::Pairs(bounded) => SlotCurvature::Dense(
                slots
                    .iter()
                    .map(|slot| bounded.hessians[slot.class][slot.slot].clone())
                    .collect(),
            ),
            Self::Contracted(network) => {
                let mut raw = Matrix::zeros(slots.len(), ndof);
                let mut second = Vec::with_capacity(slots.len());
                for (k, slot) in slots.iter().enumerate() {
                    let jacobian = &network.raw_jacobians[slot.class];
                    for a in 0..ndof {
                        raw[(k, a)] = jacobian[(slot.slot, a)];
                    }
                    second.push(network.second[slot.class][slot.slot]);
                }
                SlotCurvature::RankOne { second, raw }
            }
        };
        ParameterPath {
            parameters,
            rates,
            curvature,
            features: None,
        }
    }

    /// Whether a slot has any second-order path coefficient.
    fn curves(&self, id: &str, slot: usize) -> bool {
        match self {
            Self::Pairs(bounded) => bounded.hessians[id][slot].max_abs() > 0.0,
            Self::Contracted(_) => false,
        }
    }

    /// The curvature no seed carries.
    fn add_unseeded_curvature(&self, hessian: &mut Matrix) -> Result<()> {
        match self {
            Self::Pairs(bounded) => {
                if let Some(curvatures) = bounded.hessians.get("increment") {
                    for matrix in curvatures {
                        hessian.add_assign(matrix)?;
                    }
                }
            }
            Self::Contracted(network) => {
                hessian.add_assign(&network.curvature)?;
                if let (Some(raw), Some(second)) = (
                    network.raw_jacobians.get("increment"),
                    network.second.get("increment"),
                ) {
                    let ndof = raw.ncols();
                    for (atom, &slope) in network.increment_slope.iter().enumerate() {
                        let factor = slope * second[atom];
                        if factor == 0.0 {
                            continue;
                        }
                        for a in 0..ndof {
                            for b in 0..ndof {
                                hessian[(a, b)] += factor * raw[(atom, a)] * raw[(atom, b)];
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// One path column's SCF response: the solve, `P^(c)` and `W^(c)`.
pub(super) type PathColumn = (solver::ResponseSolution<f64>, Matrix, Matrix);

/// The SCF response machinery of a converged RESTRICTED state, handed to
/// `body` as one column solve `(F^(c), S^(c), label) → (solution, P^(c),
/// W^(c))` (shareable across threads): the certified `W = ½ P F P` identity
/// the `W` response differentiates, the occupied–virtual propagator and the
/// CPSCF kernel prepared once. `what` names the caller in the refusals.
///
/// Per column, `P^(c) = C U + (metric response)` from the solve of the
/// geometry-style right-hand side, and
/// `W^(c) = ½ [P^(c) F P + P (F^(c) + K[P^(c)]) P + P F P^(c)]`.
///
/// # Errors
/// A smeared reference, a state violating `W = ½ P F P` by more than 1e-8 of
/// `|W|`, a missing Fock, overlap or `W`; anything the kernel refuses.
pub(super) fn with_path_responses<T>(
    state: &mut crate::integrals::GeneratedScfState,
    density: &Matrix,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
    what: &str,
    body: impl FnOnce(&(dyn Fn(&Matrix, &Matrix, &str) -> Result<PathColumn> + Sync)) -> Result<T>,
) -> Result<T> {
    let fock = state
        .electronic_state
        .fock
        .clone()
        .ok_or_else(|| GxtbError::InvalidInput(format!("{what} needs the converged Fock")))?;
    let overlap = state
        .electronic_state
        .overlap
        .clone()
        .ok_or_else(|| GxtbError::InvalidInput(format!("{what} needs the overlap")))?;
    crate::hessian::cpscf::refuse_smeared_reference(&state.electronic_state, what)?;
    let weighted = crate::hessian::hessian_energy_weighted_density(&state.electronic_state)?
        .ok_or_else(|| GxtbError::InvalidInput(format!("{what} needs W")))?;
    let half_pfp = density.mul(&fock)?.mul(density)?.scaled(0.5);
    let identity_residual = {
        let mut worst = 0.0f64;
        for i in 0..weighted.nrows() {
            for j in 0..weighted.ncols() {
                worst = worst.max((half_pfp[(i, j)] - weighted[(i, j)]).abs());
            }
        }
        worst
    };
    if identity_residual > 1.0e-8 * weighted.max_abs().max(1.0) {
        return Err(GxtbError::InvalidInput(format!(
            "{what}: the W response rests on W = ½ P F P, which this state violates by \
             {identity_residual:.3e} (a smeared or otherwise non-integer reference)"
        )));
    }
    let mut trace = 0.0;
    for i in 0..density.nrows() {
        for j in 0..density.ncols() {
            trace += density[(i, j)] * overlap[(j, i)];
        }
    }
    let electrons = trace.round() as usize;
    let propagator =
        OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)?;
    let system = ResponseSystem::molecular_restricted(&propagator)?;
    let prepared = crate::hessian::cpscf::PreparedCpscfKernel::new(
        &state.electronic_state,
        &mut state.scc_potential,
        options,
    )?;
    let column = |path_fock: &Matrix, path_metric: &Matrix, label: &str| -> Result<PathColumn> {
        let mut kernel = |dp: &Matrix| prepared.apply(dp);
        let rhs = cphf_geometry_rhs(&propagator, &mut kernel, path_fock, path_metric)?.scaled(-1.0);
        let solution = {
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                Ok(Density::restricted(prepared.apply(dp.single()?)?))
            };
            solver::solve(
                &system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(&system, &[&rhs])?,
                label,
                solver_config,
            )?
        };
        let u = solution.amplitudes.to_ov_matrices(&system)?.remove(0);
        let mut response = propagator.amplitudes_to_ao_density(&u)?;
        response.add_assign(&propagator.metric_density_response(path_metric)?)?;
        // W^(c) = ½ [P^(c) F P + P (F^(c) + K[P^(c)]) P + P F P^(c)].
        let mut fock_total = path_fock.clone();
        fock_total.add_assign(&prepared.apply(&response)?)?;
        let mut w = response.mul(&fock)?.mul(density)?;
        w.add_assign(&density.mul(&fock_total)?.mul(density)?)?;
        w.add_assign(&density.mul(&fock)?.mul(&response)?)?;
        Ok((solution, response, w.scaled(0.5)))
    };
    body(&column)
}

/// The NN-xTB molecular analytic Hessian (module docs).
///
/// # Errors
/// A cell, an open-shell or smeared reference, a finite field, solvation or
/// the iterated basis (typed refusals); anything the network, the SCF, the
/// frozen functional or the response solver refuses.
pub fn consistent_analytic_hessian(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
) -> Result<NnHessianReport> {
    let refuse = |what: &str| {
        Err(GxtbError::NotImplemented {
            feature: format!("the NN-xTB analytic Hessian {what}"),
            stage: "NN Hessian (design §11)".to_string(),
        })
    };
    if model.has_density_head() {
        return refuse(
            "of a model that reads charges and spins (consistent_hessian takes another route)",
        );
    }
    if molecule.cell().is_some() {
        return refuse("under a cell (the network's periodic second derivatives are not wired)");
    }
    if scf_options
        .electric_field
        .is_some_and(|field| field.iter().any(|component| *component != 0.0))
    {
        return refuse("in a finite external electric field");
    }
    if scf_options.solvation.is_some() {
        return refuse("with implicit solvation");
    }
    if scf_options.magnetic_field.is_some() {
        return refuse("in a finite magnetic field");
    }
    if scf_options.iterate_qvszp_basis_charges {
        return refuse("with the iterated q-vSZP basis (an option outside g-xTB)");
    }
    let nat = molecule.len();
    let ndof = 3 * nat;

    // --- the network: Δp(R) and, on the atom-pair route, Δp_R, Δp_RR ---------
    // Wide models take the CONTRACTED route (design §12, NN-xTB performance): the
    // Jacobian by forward tangents and `Σ_s μ_s ∇²x_s` by Hessian-vector
    // products after the SCF, `μ = ∂E/∂x` from the converged state. The narrow
    // (legacy) widths keep every output's atom-pair Taylor Hessian.
    let pair_route = if model.contracted_hessian_supported() {
        None
    } else {
        let _scope = crate::profiler::profile_scope("nn.hessian.network");
        let derivatives = model.nuclear_derivatives(molecule)?;
        let bounded = derivatives.bounded()?;
        Some((derivatives.values, bounded))
    };
    let values = match &pair_route {
        Some((values, _)) => values.clone(),
        None => model.predict(molecule)?,
    };
    let mut options = scf_options.clone();
    options.nn_shifts = Some(Arc::new(values.clone()));
    options.include_derivative_buffers = true;
    options.derivative_streaming = false;
    // The `W` response below differentiates the identity `W = ½ P F P`, which is
    // exact at SCF convergence and off by the SCF residual elsewhere: MEASURED
    // 2.8e-6 on caffeine at the single-point defaults, where the certification
    // (1e-8 of |W|, unchanged) refuses. The Hessian route therefore converges
    // the SCF at least this tightly; a caller that asked for tighter keeps it.
    options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-10);
    options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-10);
    options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-12);

    // --- the SCF at the network's shifts ---------------------------------------
    let mut state = {
        let _scope = crate::profiler::profile_scope("nn.hessian.scf");
        calculator.generate_scf_state(molecule, options.clone())?
    };
    if state.electronic_state.alpha_density.is_some() {
        return refuse("on an open-shell reference (closed shell in this increment)");
    }
    let density = state.electronic_state.density.clone().ok_or_else(|| {
        GxtbError::InvalidInput("the NN Hessian needs the converged density".into())
    })?;

    let network = match pair_route {
        Some((_, bounded)) => NetworkPath::Pairs(bounded),
        None => {
            let _scope = crate::profiler::profile_scope("nn.hessian.network");
            NetworkPath::contracted(calculator, model, molecule, scf_options, &state, &values)?
        }
    };

    // --- the slots on the path -------------------------------------------------
    let seed = CartesianOverlapSeed::build(calculator.parameters(), molecule, &options)?;
    let slots = path_slots(&network, &seed, nat)?;
    let rate = |slot: &PathSlot, a: usize| network.jacobians()[slot.class][(slot.slot, a)];
    let unit = |a: usize| {
        let mut pattern = vec![[0.0f64; 3]; nat];
        pattern[a / 3][a % 3] = 1.0;
        pattern
    };

    // --- F^(c), S^(c): the path's first-order frozen Fock and metric -----------
    let paths: Vec<(Matrix, Matrix)> = {
        let _scope = crate::profiler::profile_scope("nn.hessian.path_fock");
        use rayon::prelude::*;
        let kernel_jet = FrozenKernelJet::new(calculator, molecule, &options, &state, &density);
        (0..ndof)
            .into_par_iter()
            .map(|a| {
                let increments: Vec<(&'static str, usize, f64)> = slots
                    .iter()
                    .map(|slot| (slot.class, slot.slot, rate(slot, a)))
                    .collect();
                kernel_jet.fock_first_order_along_path(&unit(a), &increments)
            })
            .collect::<Result<_>>()?
    };

    // --- P^(c), W^(c): the SCF response to each path ---------------------------
    let mut report = ResponseReport::new();
    let mut density_responses: Vec<Matrix> = Vec::with_capacity(ndof);
    let mut weighted_responses: Vec<Matrix> = Vec::with_capacity(ndof);
    {
        let _scope = crate::profiler::profile_scope("nn.hessian.cphf");
        // The kernel prepared once and shared (the AES moment cache and the
        // exchange sector's state-constant operands), so the `3N` path solves
        // run in parallel like the fixed-parameter Hessian's columns; each
        // column is the same computation as a serial one, folded in path
        // order.
        with_path_responses(
            &mut state,
            &density,
            &options,
            solver_config,
            "the NN-xTB analytic Hessian",
            |column| {
                let coordinates: Vec<usize> = (0..ndof).collect();
                let concurrency = crate::hessian::relaxed_total::response_column_concurrency(
                    density.nrows(),
                    PATH_COLUMN_WORK_MATRICES,
                );
                for chunk in coordinates.chunks(concurrency) {
                    use rayon::prelude::*;
                    let solved: Vec<Result<_>> = chunk
                        .par_iter()
                        .map(|&a| {
                            let (path_fock, path_metric) = &paths[a];
                            column(path_fock, path_metric, &format!("NN path c_{a}"))
                        })
                        .collect();
                    for solved in solved {
                        let (solution, response, weighted) = solved?;
                        report.absorb(&solution);
                        weighted_responses.push(weighted);
                        density_responses.push(response);
                    }
                }
                Ok(())
            },
        )?;
    }

    // --- the frozen part: local second-order adjoints along the paths ---------
    let context = FrozenContext::gather(calculator, molecule, &options, &state, &density)?;
    let parameter_path = network.parameter_path(&slots, ndof);
    let mut hessian = frozen_path_hessian(&context, &parameter_path, None)?;
    let pair_evaluations = 0;

    // --- the response part: Tr(P^(c_a) F^(c_b)) − Tr(W^(c_a) S^(c_b)) ----------
    for a in 0..ndof {
        for b in 0..ndof {
            let (path_fock, path_metric) = &paths[b];
            hessian[(a, b)] += density_responses[a].trace_product(path_fock)?
                - weighted_responses[a].trace_product(path_metric)?;
        }
    }

    // --- what the seeds do not carry: the `increment` class (a per-atom
    // additive energy, `E ∋ Σ_A (e_A + Δp_A)`) and, on the contracted route,
    // the network's own curvature `Σ_s μ_s ∇²x_s` ---------------------------------
    network.add_unseeded_curvature(&mut hessian)?;

    let mut antisymmetry = 0.0f64;
    for a in 0..ndof {
        for b in (a + 1)..ndof {
            antisymmetry = antisymmetry.max((hessian[(a, b)] - hessian[(b, a)]).abs());
            let mean = 0.5 * (hessian[(a, b)] + hessian[(b, a)]);
            hessian[(a, b)] = mean;
            hessian[(b, a)] = mean;
        }
    }
    Ok(NnHessianReport {
        cartesian: hessian,
        converged: report.converged,
        max_residual: report.max_residual,
        antisymmetry,
        warnings: report.warnings,
        path_slots: slots.len(),
        pair_evaluations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jet::Jet;
    use crate::jet::builder::JetDirections;
    use crate::jet::seed::Direction;

    type PairJet = Jet<6, 2, 28>;
    use crate::molecule::{Atom, CoordinateUnit};
    use crate::nn::model::{Architecture, ReadoutMode};
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// Water off its minimum (bohr), so every force and curvature is
    /// resolvable.
    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.02, -0.03, -0.14],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.55, 1.08],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.12, -1.41, 1.21],
                },
            ],
            0,
        )
        .expect("water")
    }

    fn tight() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions {
            include_derivative_buffers: true,
            ..Default::default()
        };
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options.scf.residual_tolerance = 1.0e-10;
        options
    }

    fn architecture() -> Architecture {
        Architecture {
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
            readout_mode: ReadoutMode::FinalIndependent,
            avg_neighbors: 2.0,
            // The global heads ride on every path direction (their pooled
            // input moves with every atom), so the gates below cover them.
            global_heads: true,
            density_head: false,
        }
    }

    /// A randomized model whose largest bounded-map argument `|c·x/s|` on the
    /// fixture is `target`: large enough that every chain term is resolvable,
    /// small enough that no class sits on the flat part of the `tanh`.
    fn calibrated(seed: u64, target: f64) -> NnModel {
        calibrated_with(architecture(), seed, target)
    }

    /// [`calibrated`] on a given architecture.
    fn calibrated_with(architecture: Architecture, seed: u64, target: f64) -> NnModel {
        let molecule = water();
        let base = NnModel::with_species(architecture, &[1, 8], seed).expect("model");
        let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        let direction: Vec<f64> = base
            .parameters
            .iter()
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
            })
            .collect();
        let at = |scale: f64| {
            let mut model = base.clone();
            for (p, d) in model.parameters.iter_mut().zip(&direction) {
                *p = scale * d;
            }
            let shifts = model.predict(&molecule).expect("predict");
            let mut largest = 0.0f64;
            for id in shifts.class_ids() {
                let bound = class(id).expect("class").bound;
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
        let (model, largest) = at((low * high).sqrt());
        assert!(
            (0.5 * target..=2.0 * target).contains(&largest),
            "calibration missed: largest |c x / s| = {largest}"
        );
        model
    }

    /// The path Fock of the frozen kernel Jet IS the frozen functional's
    /// derivative: two independent Jet evaluations of one frozen object,
    /// `Tr(X F^(c))` against the `(1_path, 1_density)` coefficient of the
    /// density-Jet functional, for every coordinate of a nontrivially
    /// shifted water and two density directions. The bar (1e-9 relative) is
    /// round-off for two exact routes. Non-vacuity: the parameter channels
    /// move `F^(c)` by more than 1e-6 away from the nuclear-only direction.
    #[test]
    fn the_path_fock_is_the_frozen_functional_derivative() {
        let calculator = calculator();
        let molecule = water();
        let nat = molecule.len();
        let model = calibrated(7, 0.5);
        let derivatives = model
            .nuclear_derivatives(&molecule)
            .expect("network derivatives");
        let bounded = derivatives.bounded().expect("bounded");
        let mut options = tight();
        options.nn_shifts = Some(Arc::new(derivatives.values.clone()));
        let state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        let density = state.electronic_state.density.clone().expect("density");
        let nao = density.nrows();
        let seed = CartesianOverlapSeed::build(calculator.parameters(), &molecule, &options)
            .expect("seed");
        let network = NetworkPath::Pairs(bounded);
        let slots = path_slots(&network, &seed, nat).expect("slots");
        assert!(!slots.is_empty(), "no parameter slot rides on the path");
        let kernel = FrozenKernelJet::new(&calculator, &molecule, &options, &state, &density);
        let context = FrozenContext::gather(&calculator, &molecule, &options, &state, &density)
            .expect("frozen context");
        let mut worst = 0.0f64;
        let mut parameter_part = 0.0f64;
        for a in 0..3 * nat {
            let mut pattern = vec![[0.0f64; 3]; nat];
            pattern[a / 3][a % 3] = 1.0;
            let increments: Vec<(&'static str, usize, f64)> = slots
                .iter()
                .map(|slot| {
                    (
                        slot.class,
                        slot.slot,
                        network.jacobians()[slot.class][(slot.slot, a)],
                    )
                })
                .collect();
            let (fock, _) = kernel
                .fock_first_order_along_path(&pattern, &increments)
                .expect("path Fock");
            let (nuclear_only, _) = kernel
                .fock_first_order_along_path(&pattern, &[])
                .expect("nuclear Fock");
            for i in 0..nao {
                for j in 0..nao {
                    parameter_part =
                        parameter_part.max((fock[(i, j)] - nuclear_only[(i, j)]).abs());
                }
            }
            let extra: Vec<(&'static str, usize, Jet<2, 2, 6>)> = increments
                .iter()
                .map(|&(c, s, r)| (c, s, Jet::<2, 2, 6>::variable(0.0, 0) * r))
                .collect();
            let directions = vec![
                Direction::Cartesian(pattern.clone()),
                Direction::Cartesian(vec![[0.0; 3]; nat]),
            ];
            let geometry = context
                .seed()
                .seed_route_a_with_parameters::<2, 2, 6>(
                    &JetDirections::new(directions, 2).expect("dirs"),
                    &extra,
                )
                .expect("path seed");
            for k in 0..2 {
                let mut x = Matrix::zeros(nao, nao);
                for i in 0..nao {
                    for j in 0..=i {
                        let value = 0.1 * (((i * 5 + j * 3 + k * 7 + a) % 11) as f64 - 5.0);
                        x[(i, j)] = value;
                        x[(j, i)] = value;
                    }
                }
                let density_jet = context
                    .density_jet::<2, 2, 6>(&[(1, &x)])
                    .expect("density jet");
                let mixed = context
                    .on_seed_with_density(&geometry, &density_jet)
                    .expect("functional")
                    .total
                    .derivative(&[1, 1])
                    .expect("(1,1)");
                let expected = fock.trace_product(&x).expect("trace");
                let relative = (mixed - expected).abs() / expected.abs().max(1.0e-6);
                worst = worst.max(relative);
            }
        }
        println!(
            "NN path Fock vs frozen functional: worst relative {worst:.3e}; parameter part of \
             F^(c) up to {parameter_part:.3e}"
        );
        assert!(
            worst <= 1.0e-9,
            "path Fock disagrees with the functional: {worst:.3e}"
        );
        assert!(
            parameter_part > 1.0e-6,
            "the parameter channels are vacuous: {parameter_part:.3e}"
        );
    }

    /// An UNTRAINED network predicts exactly zero with zero derivatives, so
    /// the NN-xTB Hessian must be the g-xTB analytic Hessian: two independent
    /// analytic assemblies (the Jet frozen functional + path responses here,
    /// the production frozen blocks + CPHF there). Bar 1e-7 relative.
    #[test]
    fn an_untrained_network_gives_the_g_xtb_analytic_hessian() {
        let calculator = calculator();
        let molecule = water();
        let model = NnModel::with_species(architecture(), &[1, 8], 3).expect("model");
        let options = tight();
        let report = consistent_analytic_hessian(
            &calculator,
            &model,
            &molecule,
            &options,
            &ResponseSolverConfig::default(),
        )
        .expect("NN Hessian");
        assert!(report.converged, "{:?}", report.warnings);
        let production = crate::hessian::analytic_hessian_report(&calculator, &molecule, &options)
            .expect("production Hessian")
            .cartesian;
        let scale = production.max_abs();
        let mut worst = 0.0f64;
        for a in 0..production.nrows() {
            for b in 0..production.ncols() {
                worst = worst.max((report.cartesian[(a, b)] - production[(a, b)]).abs());
            }
        }
        println!(
            "untrained NN Hessian vs production: max |dH| {worst:.3e} on scale {scale:.3e} \
             (relative {:.3e}); antisymmetry {:.3e}; {} pair evaluations",
            worst / scale,
            report.antisymmetry,
            report.pair_evaluations
        );
        assert!(worst <= 1.0e-7 * scale, "relative {:.3e}", worst / scale);
    }

    /// The NN-xTB Hessian of a trained-like network against a Richardson
    /// central difference of the NN-CONSISTENT analytic gradient
    /// (`consistent_calculate`, which carries the `(∂E/∂Δp)(dΔp/dR)` chain):
    /// test-only reference, steps 2e-3 and 1e-3 bohr. Bar 1e-6 relative.
    /// Non-vacuity: the network's terms move the Hessian by more than 1e-4
    /// relative away from the fixed-shift Hessian at the same shifts (the same
    /// Richardson difference of the fixed-shift production gradient).
    #[test]
    fn a_trained_network_hessian_matches_the_difference_of_its_consistent_gradient() {
        richardson_gate(11, 0.5, "trained-like");
    }

    #[test]
    fn the_nn_hessian_uses_the_exponent_scaled_acp_basis() {
        let output =
            std::process::Command::new(std::env::current_exe().expect("test executable"))
                .args([
                    "--exact",
                    "nn::hessian::tests::a_trained_network_hessian_matches_the_difference_of_its_consistent_gradient",
                    "--nocapture",
                ])
                .env("ACP_H0BASIS", "1")
                .output()
                .expect("H0-basis test process");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}\n{stderr}"
        );
        println!("{stdout}\n{stderr}");
    }

    /// design §11 (the remaining force-adjoint classes)'s third gate: continuity in the `tanh` SATURATION region.
    /// The same comparison with the largest bounded-map argument at 3
    /// (`tanh(3) = 0.995`, `sech²(3) = 0.0099`), where the `B''·x_R x_Rᵀ`
    /// curvature of the bounded map dominates the output Hessian. Same bar.
    ///
    /// The REFERENCE, not the bar, was changed after its first run: with the
    /// one-level Richardson pair `(2e-3, 1e-3)` this gate measured 1.84e-5
    /// relative, and `probe_saturated_step_convergence` showed the residual
    /// was the pair's own `O(h⁴)` truncation — 4.0e-4 → 2.0e-5 → 1.2e-6 as the
    /// pair is halved (×17–20 per halving), the same with and without the
    /// global heads, the central differences themselves converging to the
    /// analytic value with ratio 4. The saturated network's higher coordinate
    /// derivatives are large, so both gates now use the two-level Romberg
    /// value of `(2e-3, 1e-3, 5e-4)`, which is `O(h⁶)`.
    #[test]
    fn a_saturated_network_hessian_matches_the_difference_too() {
        richardson_gate(13, 3.0, "saturated");
    }

    /// The CONTRACTED route (wide models: Jacobian by forward tangents,
    /// `Σ μ ∇²x` by Hessian-vector products) against the same Romberg
    /// difference of the consistent gradient, same bars, a two-layer
    /// 32-channel model with global heads.
    #[test]
    fn a_wide_network_hessian_matches_the_difference_of_its_consistent_gradient() {
        richardson_gate_with(wide_architecture(), 11, 0.5, "wide, contracted route");
    }

    /// The fixed-centre shell-pair blocks (`jet::static_blocks`) ARE the
    /// Taylor route: every Taylor coefficient of the frozen functional on an
    /// atom-pair seed whose increments move every placeable parameter slot
    /// (first and second order, the multiplicative classes through `exp − 1`
    /// as the Hessian seeds them), with and without the stored blocks, on an
    /// off-diagonal pair, a diagonal pair and a far pair. Water, ethane and
    /// cisplatin (d shells, ACP projectors). Bar, set before the run: 1e-12
    /// of the largest coefficient; the blocks must have been built.
    #[test]
    fn the_static_blocks_are_the_taylor_route() {
        use crate::jet::static_blocks::is_constant;
        use crate::response::strain_frozen::FrozenContext;
        let calculator = calculator();
        let from =
            |path: &str| Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect(path);
        let cases = [
            ("water", water()),
            ("ethane", from("validation/oracle/parity_cases/ethane.xyz")),
            (
                "cisplatin",
                from("validation/oracle/parity_cases/cisplatin.xyz"),
            ),
        ];
        for (label, molecule) in cases {
            let nat = molecule.len();
            let options = tight();
            let state = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("scf");
            let density = state.electronic_state.density.clone().expect("density");
            let with_blocks =
                FrozenContext::gather(&calculator, &molecule, &options, &state, &density)
                    .expect("frozen context");
            let mut reference =
                FrozenContext::gather(&calculator, &molecule, &options, &state, &density)
                    .expect("frozen context");
            reference.disable_static_blocks();
            assert!(reference.seed().static_blocks().is_none());
            assert!(
                with_blocks.seed().static_blocks().is_some(),
                "[{label}] the fixed-centre blocks were not built"
            );
            let seed = with_blocks.seed();
            let mut worst = 0.0f64;
            for (atom_a, atom_b) in [(0, 1), (1, 1), (0, nat - 1)] {
                let diagonal = atom_a == atom_b;
                let coordinate = |d: usize| -> Option<usize> {
                    match (d < 3, diagonal) {
                        (true, _) => Some(3 * atom_a + d),
                        (false, false) => Some(3 * atom_b + d - 3),
                        (false, true) => None,
                    }
                };
                let directions: Vec<Direction> = (0..6)
                    .map(|d| {
                        let mut tangent = vec![[0.0f64; 3]; nat];
                        if let Some(c) = coordinate(d) {
                            tangent[c / 3][c % 3] = 1.0;
                        }
                        Direction::Cartesian(tangent)
                    })
                    .collect();
                let variables: Vec<PairJet> = (0..6).map(|d| PairJet::variable(0.0, d)).collect();
                let mut increments: Vec<(&'static str, usize, PairJet)> = Vec::new();
                for (class_index, id) in path_classes().into_iter().enumerate() {
                    let entry = class(id).expect("class");
                    let width = entry.layout.width(nat, crate::nn::model::SHELLS_PER_ATOM);
                    for slot in 0..width {
                        if !super::super::adjoint_jet::slot_is_seeded(
                            seed,
                            seed.shells(),
                            entry,
                            slot,
                            nat,
                        ) {
                            continue;
                        }
                        let phase = 1.3 * slot as f64 + 0.7 * class_index as f64;
                        let mut delta = PairJet::constant(0.0);
                        for d in 0..6 {
                            if coordinate(d).is_none() {
                                continue;
                            }
                            delta += variables[d] * (0.02 * (phase + 0.9 * d as f64).sin());
                            for e in 0..6 {
                                if coordinate(e).is_none() {
                                    continue;
                                }
                                let second = 0.01 * (phase + 0.4 * (d + e) as f64).cos();
                                delta += variables[d] * variables[e] * (0.5 * second);
                            }
                        }
                        let delta = if entry.parameterization == Parameterization::Multiplicative {
                            delta.exp() - 1.0
                        } else {
                            delta
                        };
                        increments.push((entry.id, slot, delta));
                    }
                }
                assert!(!increments.is_empty(), "[{label}] no placeable slot");
                let dirs = JetDirections::new(directions, 2).expect("directions");
                let energy = |context: &FrozenContext<'_>| {
                    let geometry = context
                        .seed()
                        .seed_route_a_with_parameters::<6, 2, 28>(&dirs, &increments)
                        .expect("seed");
                    context.on_seed(&geometry).expect("frozen functional")
                };
                let stored = energy(&with_blocks);
                let taylor = energy(&reference);
                assert!(
                    !is_constant(&taylor.total),
                    "[{label}] a constant frozen functional"
                );
                let scale = taylor
                    .total
                    .taylor_coefficients()
                    .iter()
                    .fold(0.0f64, |m, c| m.max(c.abs()));
                assert_eq!(stored.sectors.len(), taylor.sectors.len());
                for (actual, expected) in stored.sectors.iter().zip(&taylor.sectors) {
                    assert_eq!(actual.name, expected.name);
                    for (index, (&a, &b)) in actual
                        .energy
                        .taylor_coefficients()
                        .iter()
                        .zip(expected.energy.taylor_coefficients())
                        .enumerate()
                    {
                        assert!(a.is_finite() && b.is_finite());
                        assert!(
                            (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
                            "[{label}] {} coefficient {index}: {a:.16e} vs {b:.16e}",
                            actual.name
                        );
                    }
                }
                for (a, b) in stored
                    .total
                    .taylor_coefficients()
                    .iter()
                    .zip(taylor.total.taylor_coefficients())
                {
                    worst = worst.max((a - b).abs() / scale);
                }
            }
            eprintln!("[{label}] fixed-centre blocks vs Taylor route: worst scaled {worst:.2e}");
            assert!(worst <= 1.0e-12, "[{label}] mismatch {worst:.3e}");
        }
    }

    /// The contracted route IS the atom-pair route on one wide model (the
    /// same Hessian from `J` + `Σ μ ∇²x` and from every output's atom-pair
    /// Hessian riding on the seeds). Bar 1e-8 of the Hessian scale, set
    /// before the run; non-vacuity: the network's contracted curvature is
    /// above 1e-5 of the scale.
    #[test]
    fn the_contracted_route_is_the_atom_pair_route() {
        let calculator = calculator();
        let molecule = water();
        let model = calibrated_with(wide_architecture(), 11, 0.5);
        assert!(model.contracted_hessian_supported());
        let options = tight();
        let solver = ResponseSolverConfig::default();
        let contracted =
            consistent_analytic_hessian(&calculator, &model, &molecule, &options, &solver)
                .expect("contracted");
        let pairs = crate::nn::model::with_materialized_edges(|| {
            assert!(!model.contracted_hessian_supported());
            consistent_analytic_hessian(&calculator, &model, &molecule, &options, &solver)
                .expect("pairs")
        });
        let scale = pairs.cartesian.max_abs();
        let mut worst = 0.0f64;
        for a in 0..pairs.cartesian.nrows() {
            for b in 0..pairs.cartesian.ncols() {
                worst = worst.max((contracted.cartesian[(a, b)] - pairs.cartesian[(a, b)]).abs());
            }
        }
        // The network's own contracted curvature, for non-vacuity.
        let mut shifted = options.clone();
        shifted.nn_shifts = Some(Arc::new(model.predict(&molecule).expect("predict")));
        let (_, state) = calculator
            .calculate_with_generated_state(&molecule, shifted)
            .expect("state");
        let network = NetworkPath::contracted(
            &calculator,
            &model,
            &molecule,
            &options,
            &state,
            &model.predict(&molecule).expect("predict"),
        )
        .expect("network");
        let NetworkPath::Contracted(network) = network else {
            unreachable!("contracted");
        };
        let curvature = network.curvature.max_abs();
        println!(
            "contracted vs atom-pair NN Hessian: max |dH| {worst:.3e} on scale {scale:.3e} (relative \
             {:.3e}); network curvature {curvature:.3e}",
            worst / scale
        );
        assert!(worst <= 1.0e-8 * scale, "relative {:.3e}", worst / scale);
        assert!(
            curvature > 1.0e-5 * scale,
            "vacuous network curvature {curvature:.3e}"
        );
    }

    fn wide_architecture() -> Architecture {
        Architecture {
            layers: 2,
            lmax: 2,
            hidden_lmax: 1,
            correlation: 2,
            channels: 32,
            radial_basis: 4,
            cutoff: 8.0,
            radial_hidden: 8,
            radial_depth: 1,
            readout_hidden: 8,
            readout_mode: ReadoutMode::FinalIndependent,
            avg_neighbors: 2.0,
            global_heads: true,
            density_head: false,
        }
    }

    fn richardson_gate(seed: u64, target: f64, label: &str) {
        richardson_gate_with(architecture(), seed, target, label);
    }

    fn richardson_gate_with(architecture: Architecture, seed: u64, target: f64, label: &str) {
        let calculator = calculator();
        let molecule = water();
        let nat = molecule.len();
        let ndof = 3 * nat;
        let model = calibrated_with(architecture, seed, target);
        let options = tight();
        let report = consistent_analytic_hessian(
            &calculator,
            &model,
            &molecule,
            &options,
            &ResponseSolverConfig::default(),
        )
        .expect("NN Hessian");
        assert!(report.converged, "{:?}", report.warnings);
        let gradient = |geometry: &Molecule| -> Vec<f64> {
            crate::nn::consistent_calculate(&calculator, &model, geometry, options.clone())
                .expect("consistent gradient")
                .0
                .gradient
                .iter()
                .flat_map(|row| row.iter().copied())
                .collect()
        };
        // The FIXED-shift gradient: the shift table of the base geometry held
        // while the nuclei move (the ordinary production gradient). Its
        // difference is the Hessian without the network's chain, which is
        // what the non-vacuity check compares against.
        let fixed_shifts = Arc::new(model.predict(&molecule).expect("predict"));
        let fixed_gradient = |geometry: &Molecule| -> Vec<f64> {
            let mut fixed = options.clone();
            fixed.nn_shifts = Some(fixed_shifts.clone());
            calculator
                .calculate_with_generated_state(geometry, fixed)
                .expect("fixed-shift gradient")
                .0
                .gradient
                .iter()
                .flat_map(|row| row.iter().copied())
                .collect()
        };
        let displaced = |a: usize, step: f64| -> Molecule {
            let mut atoms = molecule.atoms().to_vec();
            atoms[a / 3].position[a % 3] += step;
            Molecule::new(atoms, 0).expect("displaced")
        };
        // Two-level Romberg over the central differences at h, h/2, h/4:
        // `R1 = (4 D(h/2) − D(h))/3` removes the h² term, and
        // `(16 R1(h/2) − R1(h))/15` the h⁴ term.
        let richardson = |gradient: &dyn Fn(&Molecule) -> Vec<f64>| -> Matrix {
            let mut out = Matrix::zeros(ndof, ndof);
            for a in 0..ndof {
                let central = |h: f64| -> Vec<f64> {
                    let plus = gradient(&displaced(a, h));
                    let minus = gradient(&displaced(a, -h));
                    plus.iter()
                        .zip(&minus)
                        .map(|(p, m)| (p - m) / (2.0 * h))
                        .collect()
                };
                let coarse = central(2.0e-3);
                let medium = central(1.0e-3);
                let fine = central(5.0e-4);
                for b in 0..ndof {
                    let first = (4.0 * medium[b] - coarse[b]) / 3.0;
                    let second = (4.0 * fine[b] - medium[b]) / 3.0;
                    out[(b, a)] = (16.0 * second - first) / 15.0;
                }
            }
            out
        };
        let reference = richardson(&gradient);
        let fixed = richardson(&fixed_gradient);
        let scale = reference.max_abs();
        let mut worst = 0.0f64;
        let mut network_part = 0.0f64;
        for a in 0..ndof {
            for b in 0..ndof {
                let symmetric = 0.5 * (reference[(a, b)] + reference[(b, a)]);
                worst = worst.max((report.cartesian[(a, b)] - symmetric).abs());
                let fixed_symmetric = 0.5 * (fixed[(a, b)] + fixed[(b, a)]);
                network_part = network_part.max((report.cartesian[(a, b)] - fixed_symmetric).abs());
            }
        }
        println!(
            "NN Hessian vs Romberg difference of the consistent gradient ({label}): max |dH| \
             {worst:.3e} on scale {scale:.3e} (relative {:.3e}); network part {network_part:.3e} \
             (relative {:.3e}); antisymmetry {:.3e}; {} path slots",
            worst / scale,
            network_part / scale,
            report.antisymmetry,
            report.path_slots
        );
        assert!(worst <= 1.0e-6 * scale, "relative {:.3e}", worst / scale);
        assert!(
            network_part > 1.0e-4 * scale,
            "the network's terms are vacuous"
        );
    }

    /// DIAGNOSTIC PROBE (ignored): where the saturated-gate disagreement
    /// lives. The analytic Hessian of the saturated model against central
    /// differences of the consistent gradient at four steps, with and without
    /// the global heads: an FD truncation error falls by ~16x per halving of
    /// the Richardson pair; an analytic error does not fall at all.
    #[test]
    #[ignore]
    fn probe_saturated_step_convergence() {
        let calculator = calculator();
        let molecule = water();
        let ndof = 3 * molecule.len();
        let options = tight();
        for global_heads in [true, false] {
            let model = calibrated_with(
                Architecture {
                    global_heads,
                    ..architecture()
                },
                13,
                3.0,
            );
            let report = consistent_analytic_hessian(
                &calculator,
                &model,
                &molecule,
                &options,
                &ResponseSolverConfig::default(),
            )
            .expect("NN Hessian");
            let gradient = |geometry: &Molecule| -> Vec<f64> {
                crate::nn::consistent_calculate(&calculator, &model, geometry, options.clone())
                    .expect("consistent gradient")
                    .0
                    .gradient
                    .iter()
                    .flat_map(|row| row.iter().copied())
                    .collect()
            };
            let steps = [4.0e-3, 2.0e-3, 1.0e-3, 5.0e-4];
            let mut central: Vec<Matrix> = Vec::new();
            for &h in &steps {
                let mut out = Matrix::zeros(ndof, ndof);
                for a in 0..ndof {
                    let mut plus = molecule.atoms().to_vec();
                    plus[a / 3].position[a % 3] += h;
                    let mut minus = molecule.atoms().to_vec();
                    minus[a / 3].position[a % 3] -= h;
                    let gp = gradient(&Molecule::new(plus, 0).expect("plus"));
                    let gm = gradient(&Molecule::new(minus, 0).expect("minus"));
                    for b in 0..ndof {
                        out[(b, a)] = (gp[b] - gm[b]) / (2.0 * h);
                    }
                }
                central.push(out);
            }
            let scale = report.cartesian.max_abs();
            for pair in 0..steps.len() - 1 {
                let mut worst = 0.0f64;
                let mut at = (0, 0);
                for a in 0..ndof {
                    for b in 0..ndof {
                        let r =
                            |m: usize| (4.0 * central[m + 1][(a, b)] - central[m][(a, b)]) / 3.0;
                        let symmetric = 0.5
                            * (r(pair) + {
                                let (a2, b2) = (b, a);
                                (4.0 * central[pair + 1][(a2, b2)] - central[pair][(a2, b2)]) / 3.0
                            });
                        let error = (report.cartesian[(a, b)] - symmetric).abs();
                        if error > worst {
                            worst = error;
                            at = (a, b);
                        }
                    }
                }
                let (a, b) = at;
                let d: Vec<f64> = (0..steps.len()).map(|m| central[m][(a, b)]).collect();
                println!(
                    "global_heads {global_heads}: Richardson ({:.0e}, {:.0e}) worst |H - R| \
                     {worst:.3e} (relative {:.3e}) at ({a}, {b}); analytic {:.10e}; central \
                     differences {:.10e} {:.10e} {:.10e} {:.10e}",
                    steps[pair],
                    steps[pair + 1],
                    worst / scale,
                    report.cartesian[(a, b)],
                    d[0],
                    d[1],
                    d[2],
                    d[3]
                );
            }
        }
    }

    /// The Richardson central difference `(4 D(h/2) − D(h))/3` of a gradient
    /// function at steps 2e-3 and 1e-3 bohr, symmetrized.
    fn richardson_of(molecule: &Molecule, gradient: &dyn Fn(&Molecule) -> Vec<f64>) -> Matrix {
        let ndof = 3 * molecule.len();
        let mut out = Matrix::zeros(ndof, ndof);
        for a in 0..ndof {
            let central = |h: f64| -> Vec<f64> {
                let mut plus = molecule.atoms().to_vec();
                plus[a / 3].position[a % 3] += h;
                let mut minus = molecule.atoms().to_vec();
                minus[a / 3].position[a % 3] -= h;
                let gp = gradient(&Molecule::new(plus, molecule.total_charge()).expect("plus"));
                let gm = gradient(&Molecule::new(minus, molecule.total_charge()).expect("minus"));
                gp.iter()
                    .zip(&gm)
                    .map(|(p, m)| (p - m) / (2.0 * h))
                    .collect()
            };
            let coarse = central(2.0e-3);
            let fine = central(1.0e-3);
            for b in 0..ndof {
                out[(b, a)] = (4.0 * fine[b] - coarse[b]) / 3.0;
            }
        }
        let mut symmetric = out.clone();
        for a in 0..ndof {
            for b in 0..ndof {
                symmetric[(a, b)] = 0.5 * (out[(a, b)] + out[(b, a)]);
            }
        }
        symmetric
    }

    /// The fixed-shift PRODUCTION analytic Hessian (`hessian::analytic_hessian_report`
    /// with a shift table installed) against the Richardson difference of the
    /// fixed-shift production gradient: `(max |ΔH|, scale)`, or the error.
    fn fixed_shift_comparison(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        shifts: &crate::nn::NnParameterShifts,
    ) -> std::result::Result<(f64, f64), String> {
        let mut options = tight();
        options.nn_shifts = Some(Arc::new(shifts.clone()));
        let report = crate::hessian::analytic_hessian_report(calculator, molecule, &options)
            .map_err(|error| error.to_string())?;
        let gradient = |geometry: &Molecule| -> Vec<f64> {
            calculator
                .calculate_with_generated_state(geometry, options.clone())
                .expect("fixed-shift gradient")
                .0
                .gradient
                .iter()
                .flat_map(|row| row.iter().copied())
                .collect()
        };
        let reference = richardson_of(molecule, &gradient);
        let mut worst = 0.0f64;
        for a in 0..reference.nrows() {
            for b in 0..reference.ncols() {
                worst = worst.max((report.cartesian[(a, b)] - reference[(a, b)]).abs());
            }
        }
        Ok((worst, reference.max_abs()))
    }

    /// The production analytic Hessian at a FIXED NN shift table
    /// (`hessian::analytic_hessian_report` with `nn_shifts` installed) is the
    /// Hessian of the fixed-shift energy: every sector reads the per-atom
    /// shifted parameters the SCF converged with. Bar (set before the run):
    /// 1e-6 relative against the Richardson difference `(2e-3, 1e-3)` of the
    /// fixed-shift production gradient, on water with the shift table of a
    /// randomized model (every class, the global ones included). Non-vacuity:
    /// the shifts move the Hessian by more than 1e-4 of its scale.
    ///
    /// Before the fix the table was refused (`fock_cscale`: BOCORR "rebuilt
    /// kernel != state kernel") and, class by class
    /// (`probe_fixed_shift_production_hessian_per_class`), the repulsion
    /// elements (1.1e-1 / 9.4e-2 relative), the erf-CN radii (3.0e-2), the
    /// hardness of the γ2 / τ3 / MFX kernels (2.6e-3 / 1.0e-3) and the AES
    /// `S_mu` scale (8.5e-5) were read at the element values.
    #[test]
    fn the_fixed_shift_production_hessian_matches_the_difference_of_the_fixed_shift_gradient() {
        let calculator = calculator();
        let molecule = water();
        let model = calibrated(17, 0.5);
        let shifts = model.predict(&molecule).expect("predict");
        assert!(shifts.max_abs() > 0.0, "vacuous shift table");
        let (worst, scale) =
            fixed_shift_comparison(&calculator, &molecule, &shifts).expect("fixed-shift Hessian");
        let mut plain = tight();
        plain.nn_shifts = None;
        let baseline = crate::hessian::analytic_hessian_report(&calculator, &molecule, &plain)
            .expect("baseline Hessian");
        let mut shifted = tight();
        shifted.nn_shifts = Some(Arc::new(shifts.clone()));
        let with_shifts = crate::hessian::analytic_hessian_report(&calculator, &molecule, &shifted)
            .expect("fixed-shift Hessian");
        let mut moved = 0.0f64;
        for a in 0..baseline.cartesian.nrows() {
            for b in 0..baseline.cartesian.ncols() {
                moved =
                    moved.max((with_shifts.cartesian[(a, b)] - baseline.cartesian[(a, b)]).abs());
            }
        }
        println!(
            "fixed-shift production Hessian vs Richardson difference of the fixed-shift gradient: \
             max |dH| {worst:.3e} on scale {scale:.3e} (relative {:.3e}); the shifts move the \
             Hessian by {moved:.3e} (relative {:.3e})",
            worst / scale,
            moved / scale
        );
        assert!(worst <= 1.0e-6 * scale, "relative {:.3e}", worst / scale);
        assert!(
            moved > 1.0e-4 * scale,
            "the shift table does not move the Hessian"
        );
    }

    /// DIAGNOSTIC PROBE (ignored): the fixed-shift production Hessian with ONE
    /// class shifted at a time (`|u| ≈ 0.5`, alternating signs), so a class
    /// whose shift a Hessian sector ignores shows up by name.
    #[test]
    #[ignore]
    fn probe_fixed_shift_production_hessian_per_class() {
        let calculator = calculator();
        let molecule = water();
        for entry in crate::nn::implemented_classes() {
            let mut shifts = crate::nn::NnParameterShifts::zeros(molecule.len(), 4);
            let width = entry.layout.width(molecule.len(), 4);
            let raw: Vec<f64> = (0..width)
                .map(|slot| {
                    let sign = if slot % 2 == 0 { 1.0 } else { -1.0 };
                    sign * 0.5 * entry.bound / crate::nn::bound::INNER_SCALE
                })
                .collect();
            shifts.set(entry.id, raw).expect("set");
            match fixed_shift_comparison(&calculator, &molecule, &shifts) {
                Ok((worst, scale)) => println!(
                    "fixed-shift Hessian [{}]: max |H - FD| {worst:.3e} on scale {scale:.3e} \
                     (relative {:.3e})",
                    entry.id,
                    worst / scale
                ),
                Err(error) => println!("fixed-shift Hessian [{}]: ERROR {error}", entry.id),
            }
        }
    }

    /// COST PROBE (ignored): one evaluation of the whole frozen functional on
    /// an atom-PAIR seed (six Cartesian variables, order 2, a six-direction
    /// density Jet) — the unit an all-pairs `3N × 3N` Jet assembly repeats
    /// `nat(nat+1)/2` times. Prints the per-pair wall time and the
    /// extrapolated all-pairs time.
    #[test]
    #[ignore]
    fn probe_pair_jet_cost() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        for path in [
            "data/water.xyz",
            "validation/oracle/parity_cases/caffeine.xyz",
            "validation/oracle/official-v2.0.1/drug/dr47_imatinib.optimized.xyz",
        ] {
            let molecule =
                Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect("geometry");
            let nat = molecule.len();
            let options = GeneratedScfOptions {
                include_derivative_buffers: true,
                ..Default::default()
            };
            let state = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("scf");
            let density = state.electronic_state.density.clone().expect("density");
            let nao = density.nrows();
            let started = std::time::Instant::now();
            let context = crate::response::strain_frozen::FrozenContext::gather(
                &calculator,
                &molecule,
                &options,
                &state,
                &density,
            )
            .expect("frozen context");
            let gather = started.elapsed();
            let directions: Vec<Direction> = [0usize, 1]
                .into_iter()
                .flat_map(|atom| {
                    (0..3).map(move |axis| {
                        let mut tangent = vec![[0.0; 3]; nat];
                        tangent[atom][axis] = 1.0;
                        Direction::Cartesian(tangent)
                    })
                })
                .collect();
            let mut probes: Vec<Matrix> = Vec::new();
            for k in 0..6 {
                let mut x = Matrix::zeros(nao, nao);
                for i in 0..nao {
                    for j in 0..nao {
                        x[(i, j)] = 1.0e-3 * (((i * 7 + j * 3 + k * 11) % 13) as f64 - 6.0);
                    }
                }
                let xt = x.transpose();
                x.add_assign(&xt).expect("symmetrize");
                probes.push(x);
            }
            let started = std::time::Instant::now();
            let geometry = context
                .seed()
                .seed_route_a::<6, 2, 28>(&JetDirections::new(directions, 2).expect("dirs"))
                .expect("seed");
            let seeded = started.elapsed();
            let pairs: Vec<(usize, &Matrix)> = probes.iter().enumerate().collect();
            let density_jet = context
                .density_jet::<6, 2, 28>(&pairs)
                .expect("density jet");
            let started = std::time::Instant::now();
            let energy = context
                .on_seed_with_density(&geometry, &density_jet)
                .expect("frozen functional");
            let evaluated = started.elapsed();
            // The same pair WITHOUT density directions (constant P): the
            // frozen second derivatives alone.
            let started = std::time::Instant::now();
            let frozen_only = context
                .on_seed(&geometry)
                .expect("frozen functional, constant P");
            let constant_density = started.elapsed();
            let mut sectors: Vec<(String, f64)> = crate::profiler::profile_snapshot()
                .into_iter()
                .filter(|sample| sample.label.starts_with("frozen."))
                .map(|sample| (sample.label, sample.total.as_secs_f64()))
                .collect();
            sectors.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("finite"));
            println!(
                "PAIRJET-CONSTANT-P {path}: functional {:.3} s (vs {:.3} s with six density \
                 directions) | E {:.10}",
                constant_density.as_secs_f64(),
                evaluated.as_secs_f64(),
                frozen_only.total.value()
            );
            for (label, seconds) in sectors.iter().take(12) {
                println!("  SECTOR {path}: {label} {seconds:.3} s (both evaluations)");
            }
            crate::profiler::reset_profile();
            let per_pair = seeded + evaluated;
            let pairs_total = nat * (nat + 1) / 2;
            println!(
                "PAIRJET {path}: nat {nat} nao {nao} | gather {:.3} s | seed {:.3} s | functional \
                 {:.3} s | per pair {:.3} s | all {pairs_total} pairs ~{:.0} s (single thread of \
                 the pair loop) | E {:.10}",
                gather.as_secs_f64(),
                seeded.as_secs_f64(),
                evaluated.as_secs_f64(),
                per_pair.as_secs_f64(),
                per_pair.as_secs_f64() * pairs_total as f64,
                energy.total.value()
            );
        }
    }
}
