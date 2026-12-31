// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The weight gradient of a loss on the DEPLOYED force (design §11, the analytic force-loss adjoint).
//!
//! # The object
//!
//! The deployed model's energy gradient is `g = E_R + E_x x_R`, with `x` the
//! network's raw outputs and `E(R, x)` the relaxed (SCF-stationary) energy at
//! the shifts `x`. For a loss `L(g)` with `r = ∂L/∂g`,
//!
//! ```text
//! dL/dθ = Σ_k μ_k ∂x_k/∂θ + ∇_θ[E_x · (x_R r)],
//! μ_k   = d/dτ E_{x_k}  along  R → R + τ r,  x → x + τ v,  v = x_R r,
//! ```
//!
//! i.e. ONE directional derivative of the parameter slopes, not the
//! `slots × 3N` table `E_{xR}` (whose row count made the fixed-shift route's
//! force term cost `3N` CPHF solves plus a Jet column per class).
//!
//! # The pieces
//!
//! * The network term and `v`: [`NnModel::tangent_weight_gradient`] — one
//!   tangent pass along `r` and its dual reverse sweep with the slopes `E_x`
//!   as the cotangent.
//! * `μ`: with `s = B(x)` the seed variable of every slot (the log direction
//!   of a multiplicative class) and `B` the bounded map,
//!   `μ_k = B'(x_k) μ^seed_k + (E_{x_k} / B'(x_k)) B''(x_k) v_k`, and by the
//!   2n+1 rule along the path `τ` (positions `r`, slots `B'(x) v`)
//!
//!   ```text
//!   μ^seed_k = ∂²L/∂s_k∂τ|_{P,W} + Tr(P^(τ) F^(s_k)) − Tr(W^(τ) S^(s_k))
//!   ```
//!
//!   — ONE path Fock (`FrozenKernelJet::fock_first_order_along_path`), ONE
//!   CPHF solve (`P^(τ)`, `W^(τ)`) and ONE row of the frozen path Hessian with
//!   the density legs (`frozen_path_row`). The `increment` class, which no
//!   seed carries, is linear in the energy: its `μ` is the bounded map's own
//!   term alone.
//!
//! The same objects as [`super::hessian::consistent_analytic_hessian`] (the
//! path Hessian contracted with `r` on one side and a slot on the other), so
//! the same molecular scope: integer occupations, no field, no solvation,
//! the wide (contracted) network widths. Unrestricted references use coupled
//! alpha/beta response and a per-spin Taylor evaluation of the mixed row.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::jet::builder::CartesianOverlapSeed;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::nn::bound::{
    Parameterization, bounded_shift_derivative, bounded_shift_second_derivative,
};
use crate::response::ResponseSolverConfig;
use crate::response::kernel_jet::FrozenKernelJet;
use crate::response::solver::ResponseReport;
use crate::response::strain_frozen::FrozenContext;
use crate::response::strain_frozen::path_hessian::{
    DensityLegs, ParameterPath, PathParameter, SlotCurvature, SpinDensityLegs, frozen_path_row,
    frozen_spin_path_row,
};

use super::model::{NnModel, SHELLS_PER_ATOM};
use super::registry::class;
use super::shifts::NnParameterShifts;

/// What one structure's deployed-force gradient returns beside the weight
/// cotangent it ADDED.
#[derive(Clone, Debug)]
pub struct DeployedForceGradient {
    /// `μ`, the cotangent of the raw outputs (raw layout): the caller's
    /// `NnModel::backward` turns it into `Σ_k μ_k ∂x_k/∂θ`.
    pub cotangent: NnParameterShifts,
    /// `v = x_R r`, the raw outputs' tangent along the force cotangent.
    pub path_tangent: NnParameterShifts,
    /// The CPHF solve's residual and warnings.
    pub max_residual: f64,
    pub warnings: Vec<String>,
}

/// The SCF options the route needs from the state it is handed: derivative
/// buffers, the materialized (non-streamed) state, and a convergence tight
/// enough for the integer-occupation `W` identity the response differentiates
/// (the Hessian route's bounds; a caller that asked for tighter keeps it).
pub fn deployed_force_scf_options(base: &GeneratedScfOptions) -> GeneratedScfOptions {
    let mut options = base.clone();
    options.include_derivative_buffers = true;
    options.derivative_streaming = false;
    options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-10);
    options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-10);
    options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-12);
    options
}

/// Why this structure cannot take the route, if it cannot.
pub fn deployed_force_refusal(
    model: &NnModel,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Option<String> {
    if !model.contracted_hessian_supported() {
        return Some(
            "the narrow (legacy) network widths or the layer-sum readout (the output tangents \
             and their dual sweep serve the wide final-head models only)"
                .to_string(),
        );
    }
    if molecule.cell().is_some() {
        return Some("a periodic cell (the path Hessian row is molecular)".to_string());
    }
    if options
        .electric_field
        .is_some_and(|field| field.iter().any(|component| *component != 0.0))
    {
        return Some("a finite external electric field".to_string());
    }
    if options.solvation.is_some() {
        return Some("implicit solvation".to_string());
    }
    if options.magnetic_field.is_some() {
        return Some("a finite magnetic field".to_string());
    }
    if options.iterate_qvszp_basis_charges {
        return Some("the iterated q-vSZP basis (an option outside g-xTB)".to_string());
    }
    None
}

/// What [`deployed_force_gradient`] reads besides the state it prepares its
/// kernel on.
#[derive(Clone, Copy)]
pub struct DeployedForceInputs<'a> {
    pub calculator: &'a GxtbCalculator,
    pub model: &'a NnModel,
    pub molecule: &'a Molecule,
    /// The options the state was converged with ([`deployed_force_scf_options`]).
    pub options: &'a GeneratedScfOptions,
    /// The raw outputs `x` the state was converged at.
    pub values: &'a NnParameterShifts,
    /// `E_x` at that state (raw layout, every class the model outputs).
    pub slopes: &'a NnParameterShifts,
    /// `r = ∂L/∂g` per atom.
    pub force_cotangent: &'a [[f64; 3]],
}

/// The deployed-force training gradient of one structure (module docs):
/// ADDS `∇_θ[E_x · (x_R r)]` to `grad_parameters` and returns `μ` for the
/// caller's backward pass. `state` is converged at `inputs.values`.
///
/// # Errors
/// A structure [`deployed_force_refusal`] names, a smeared
/// reference, an unconverged CPHF (design §2.2: a 2n+1 assembly refuses rather
/// than returning a number that looks like a derivative), anything the
/// network, the frozen functional or the kernel refuses.
pub fn deployed_force_gradient(
    inputs: DeployedForceInputs<'_>,
    state: &mut GeneratedScfState,
    grad_parameters: &mut [f64],
) -> Result<DeployedForceGradient> {
    admit(inputs, state)?;
    // The network: v = x_R r, and ∇_θ[E_x·(x_R r)] into the gradient.
    let tangents = {
        let _scope = crate::profiler::profile_scope("nn.force.network");
        inputs.model.tangent_weight_gradient(
            inputs.molecule,
            inputs.slopes,
            inputs.force_cotangent,
            grad_parameters,
        )?
    };
    slope_derivative(inputs, state, tangents)
}

/// `μ` alone ([`deployed_force_gradient`] without the network's weight
/// term, whose caller adds `∇_θ[E_x·(x_R r)]` with
/// [`NnModel::tangent_weight_gradient`] where its accumulation order is
/// fixed): `v` from a plain tangent pass.
///
/// # Errors
/// As [`deployed_force_gradient`].
pub fn deployed_force_slope_derivative(
    inputs: DeployedForceInputs<'_>,
    state: &mut GeneratedScfState,
) -> Result<DeployedForceGradient> {
    admit(inputs, state)?;
    let tangents = {
        let _scope = crate::profiler::profile_scope("nn.force.network");
        inputs
            .model
            .output_tangents(inputs.molecule, &[inputs.force_cotangent.to_vec()])?
    };
    slope_derivative(inputs, state, tangents)
}

/// The route's refusals (module docs).
fn admit(inputs: DeployedForceInputs<'_>, state: &GeneratedScfState) -> Result<()> {
    let DeployedForceInputs {
        model,
        molecule,
        options,
        force_cotangent,
        ..
    } = inputs;
    if let Some(why) = deployed_force_refusal(model, molecule, options) {
        return Err(GxtbError::NotImplemented {
            feature: format!("the deployed-force training gradient with {why}"),
            stage: "NN force training (design §11, the analytic force-loss adjoint)".to_string(),
        });
    }
    crate::hessian::cpscf::refuse_smeared_reference(
        &state.electronic_state,
        "the NN-xTB deployed-force gradient",
    )?;
    let nat = molecule.len();
    if force_cotangent.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "the deployed-force cotangent".to_string(),
            expected: format!("{nat} atoms"),
            actual: format!("{} atoms", force_cotangent.len()),
        });
    }
    Ok(())
}

/// `μ` from the outputs' tangent `v = x_R r` (module docs): the path, one
/// path Fock, one CPHF solve, one frozen row, the bounded map's chain.
fn slope_derivative(
    inputs: DeployedForceInputs<'_>,
    state: &mut GeneratedScfState,
    tangents: super::model::OutputTangents,
) -> Result<DeployedForceGradient> {
    let DeployedForceInputs {
        calculator,
        molecule,
        options,
        values,
        slopes,
        force_cotangent,
        ..
    } = inputs;
    let _scope = crate::profiler::profile_scope("nn.force.deployed");
    let nat = molecule.len();
    let density = state.electronic_state.density.clone().ok_or_else(|| {
        GxtbError::InvalidInput("the deployed-force gradient needs the converged density".into())
    })?;
    let v = tangents
        .tangents
        .into_iter()
        .next()
        .ok_or_else(|| GxtbError::InvalidInput("the tangent pass returned no plane".into()))?;

    // --- the path: every seeded slot, moving at B'(x) v ------------------------
    let seed = CartesianOverlapSeed::build(calculator.parameters(), molecule, options)?;
    let mut parameters = Vec::new();
    let mut slot_rates = Vec::new();
    for id in super::hessian::path_classes() {
        let (Some(raw), Some(tangent)) = (values.raw(id), v.raw(id)) else {
            continue;
        };
        let entry = class(id)?;
        for (slot, (&x, &dx)) in raw.iter().zip(tangent).enumerate() {
            if !super::adjoint_jet::slot_is_seeded(&seed, seed.shells(), entry, slot, nat) {
                continue;
            }
            parameters.push(PathParameter {
                class: entry.id,
                slot,
                multiplicative: entry.parameterization == Parameterization::Multiplicative,
            });
            slot_rates.push(bounded_shift_derivative(x, entry.bound) * dx);
        }
    }
    let nslot = parameters.len();
    let path = ParameterPath {
        parameters,
        rates: Matrix::from_vec(nslot, 1, slot_rates.clone())?,
        curvature: SlotCurvature::RankOne {
            second: vec![0.0; nslot],
            raw: Matrix::zeros(nslot, 1),
        },
        features: None,
    };
    let increments: Vec<(&'static str, usize, f64)> = path
        .parameters
        .iter()
        .zip(&slot_rates)
        .map(|(p, &rate)| (p.class, p.slot, rate))
        .collect();

    // --- F^(τ), S^(τ), then P^(τ), W^(τ) ---------------------------------------
    let unrestricted = state.electronic_state.alpha_density.is_some()
        || state.electronic_state.beta_density.is_some()
        || state.unrestricted_scf.is_some();
    let (solution, row) = if unrestricted {
        let (alpha_fock, beta_fock, metric) = {
            let _scope = crate::profiler::profile_scope("nn.force.path_fock");
            FrozenKernelJet::new(calculator, molecule, options, state, &density)
                .spin_focks_first_order_along_path(force_cotangent, &increments)?
        };
        let (solution, response, weighted) =
            unrestricted_path_response(state, options, &alpha_fock, &beta_fock, &metric)?;
        if !solution.converged {
            return Err(GxtbError::InvalidInput(format!(
                "the UCPHF along the deployed-force path did not converge (residual {:.3e})",
                solution.residual,
            )));
        }
        let context = FrozenContext::gather(calculator, molecule, options, state, &density)?;
        let row = frozen_spin_path_row(
            &context,
            &path,
            force_cotangent,
            SpinDensityLegs {
                alpha: &response.alpha,
                beta: &response.beta,
                weighted: &weighted,
            },
        )?;
        (solution, row)
    } else {
        let (path_fock, path_metric) = {
            let _scope = crate::profiler::profile_scope("nn.force.path_fock");
            FrozenKernelJet::new(calculator, molecule, options, state, &density)
                .fock_first_order_along_path(force_cotangent, &increments)?
        };
        let solver_config = ResponseSolverConfig::default();
        let (solution, response, weighted) = {
            let _scope = crate::profiler::profile_scope("nn.force.cphf");
            super::hessian::with_path_responses(
                state,
                &density,
                options,
                &solver_config,
                "the NN-xTB deployed-force gradient",
                |column| column(&path_fock, &path_metric, "NN force path"),
            )?
        };
        if !solution.converged {
            return Err(GxtbError::InvalidInput(format!(
                "the CPHF along the deployed-force path did not converge (residual {:.3e}); design §2.2 \
             refuses a 2n+1 assembly on an unconverged response",
                solution.residual
            )));
        }

        // --- μ^seed: one row of the frozen path Hessian with the legs --------------
        let row = {
            let context = FrozenContext::gather(calculator, molecule, options, state, &density)?;
            frozen_path_row(
                &context,
                &path,
                force_cotangent,
                Some(DensityLegs {
                    density: &response,
                    weighted: &weighted,
                }),
            )?
        };
        (solution, row)
    };
    let mut report = ResponseReport::new();
    report.absorb(&solution);

    // --- μ in the raw layout ----------------------------------------------------
    let mut columns: std::collections::BTreeMap<&'static str, Vec<f64>> = Default::default();
    for id in values.class_ids() {
        let entry = class(id)?;
        let raw = values.raw(id).expect("class");
        let tangent = v.raw(id).ok_or_else(|| {
            GxtbError::InvalidInput(format!("the tangent pass carries no class {id}"))
        })?;
        let slope = slopes.raw(id).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "the deployed-force gradient needs ∂E/∂x of every output class; {id} is missing"
            ))
        })?;
        let column = raw
            .iter()
            .enumerate()
            .map(|(slot, &x)| {
                let d = bounded_shift_derivative(x, entry.bound);
                if d == 0.0 {
                    0.0
                } else {
                    slope[slot] / d
                        * bounded_shift_second_derivative(x, entry.bound)
                        * tangent[slot]
                }
            })
            .collect();
        columns.insert(entry.id, column);
    }
    for (k, parameter) in path.parameters.iter().enumerate() {
        let entry = class(parameter.class)?;
        let x = values.raw(parameter.class).expect("class")[parameter.slot];
        let column = columns.get_mut(parameter.class).expect("class");
        column[parameter.slot] += bounded_shift_derivative(x, entry.bound) * row[k];
    }
    let mut cotangent = NnParameterShifts::zeros(nat, SHELLS_PER_ATOM);
    for (id, column) in columns {
        cotangent.set(id, column)?;
    }
    Ok(DeployedForceGradient {
        cotangent,
        path_tangent: v,
        max_residual: report.max_residual,
        warnings: report.warnings,
    })
}

/// One coupled UCPHF solve along the deployed path. Integer occupations
/// give `W_sigma = P_sigma F_sigma P_sigma`; differentiating both identities
/// supplies the total metric leg without a second-order response solve.
fn unrestricted_path_response(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    path_alpha: &Matrix,
    path_beta: &Matrix,
    metric: &Matrix,
) -> Result<(
    crate::response::solver::ResponseSolution<f64>,
    crate::hessian::cpscf_uhf::SpinPair,
    Matrix,
)> {
    use crate::hessian::cpscf_uhf::{PreparedUcphfKernel, SpinPair, UcphfSystem};
    use crate::response::solver::{self, Amplitude, Density, ResponseSystem};
    let _scope = crate::profiler::profile_scope("nn.force.ucphf");
    let state = &generated.electronic_state;
    let missing = |name: &str| GxtbError::InvalidInput(format!("the force UCPHF needs {name}"));
    let alpha = state
        .alpha_density
        .as_ref()
        .ok_or_else(|| missing("alpha density"))?;
    let beta = state
        .beta_density
        .as_ref()
        .ok_or_else(|| missing("beta density"))?;
    let fa = state
        .alpha_fock
        .as_ref()
        .ok_or_else(|| missing("alpha Fock"))?;
    let fb = state
        .beta_fock
        .as_ref()
        .ok_or_else(|| missing("beta Fock"))?;
    let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let weighted = crate::hessian::hessian_energy_weighted_density(state)?
        .ok_or_else(|| missing("energy-weighted density"))?;
    let mut pfp = alpha.mul(fa)?.mul(alpha)?;
    pfp.add_assign(&beta.mul(fb)?.mul(beta)?)?;
    let mut defect = pfp;
    defect.add_scaled_assign(&weighted, -1.0)?;
    if defect.max_abs() > 1.0e-8 * weighted.max_abs().max(1.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the force UCPHF requires W = sum_sigma P_sigma F_sigma P_sigma; defect {:.3e}",
            defect.max_abs(),
        )));
    }
    let system = UcphfSystem::from_converged(
        fa,
        fb,
        overlap,
        state
            .alpha_electron_count
            .ok_or_else(|| missing("alpha electron count"))?,
        state
            .beta_electron_count
            .ok_or_else(|| missing("beta electron count"))?,
    )?;
    let response_system = ResponseSystem::molecular_unrestricted(&system)?;
    let prepared =
        PreparedUcphfKernel::new(state, &mut generated.scc_potential, options, alpha, beta)?;
    let metric_alpha = system.alpha.metric_density_response(metric)?;
    let metric_beta = system.beta.metric_density_response(metric)?;
    let (ka, kb) = prepared.apply(&metric_alpha, &metric_beta)?;
    let mut known_alpha = path_alpha.clone();
    known_alpha.add_assign(&ka)?;
    let mut known_beta = path_beta.clone();
    known_beta.add_assign(&kb)?;
    let rhs = system
        .geometry_rhs_from_fock_known(&known_alpha, &known_beta, metric)?
        .scaled(-1.0);
    let mut kernel = |density: &Density<f64>| -> Result<Density<f64>> {
        let (alpha, beta) = density.pair()?;
        let (alpha, beta) = prepared.apply(alpha, beta)?;
        Ok(Density::unrestricted(alpha, beta))
    };
    let solution = solver::solve(
        &response_system,
        &mut kernel,
        &Amplitude::from_ov_matrices(&response_system, &[&rhs.alpha, &rhs.beta])?,
        "NN force spin path",
        &ResponseSolverConfig::default(),
    )?;
    let [ua, ub]: [Matrix; 2] = solution
        .amplitudes
        .to_ov_matrices(&response_system)?
        .try_into()
        .map_err(|_| missing("two spin amplitude blocks"))?;
    let mut response = system.amplitudes_to_ao_densities(&SpinPair {
        alpha: ua,
        beta: ub,
    })?;
    response.alpha.add_assign(&metric_alpha)?;
    response.beta.add_assign(&metric_beta)?;
    let (ka, kb) = prepared.apply(&response.alpha, &response.beta)?;
    let weighted_leg =
        |p: &Matrix, f: &Matrix, dp: &Matrix, path: &Matrix, k: &Matrix| -> Result<Matrix> {
            let mut df = path.clone();
            df.add_assign(k)?;
            let mut dw = dp.mul(f)?.mul(p)?;
            dw.add_assign(&p.mul(&df)?.mul(p)?)?;
            dw.add_assign(&p.mul(f)?.mul(dp)?)?;
            Ok(dw)
        };
    let mut dw = weighted_leg(alpha, fa, &response.alpha, path_alpha, &ka)?;
    dw.add_assign(&weighted_leg(beta, fb, &response.beta, path_beta, &kb)?)?;
    Ok((solution, response, dw))
}

/// `E_x` of EVERY class the model outputs, at a materialized state converged
/// at `values`: the mechanism-A closed forms with the density-Jet columns of
/// the basis-affecting / operator classes written over them (design §11 (analytic NN parameter adjoints)).
/// The deployed force reads every class, so a class with neither route is
/// refused rather than read as a zero slope.
///
/// # Errors
/// A class outside both routes; anything the two routes refuse.
pub fn all_energy_slopes(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: &GeneratedScfState,
    values: &NnParameterShifts,
) -> Result<NnParameterShifts> {
    use super::adjoint_analytic::ANALYTIC_CLASSES;
    use super::adjoint_jet::JET_ADJOINT_CLASSES;
    if let Some(id) = values
        .class_ids()
        .find(|id| !ANALYTIC_CLASSES.contains(id) && !JET_ADJOINT_CLASSES.contains(id))
    {
        return Err(GxtbError::NotImplemented {
            feature: format!("∂E/∂x of the class {id} for the deployed force"),
            stage: "NN force training (design §11, the analytic force-loss adjoint)".to_string(),
        });
    }
    let mut slopes = super::adjoint_analytic::analytic_energy_gradient_from_state_traced(
        calculator, molecule, state, values, None,
    )?;
    let jet_classes: Vec<&str> = values
        .class_ids()
        .filter(|id| JET_ADJOINT_CLASSES.contains(id))
        .collect();
    if !jet_classes.is_empty() {
        let jet = super::adjoint_jet::jet_energy_gradient_from_state(
            calculator, molecule, options, state, values,
        )?;
        for id in jet_classes {
            let column = jet.raw(id).ok_or_else(|| {
                GxtbError::InvalidInput(format!("the density-Jet route returned no class {id}"))
            })?;
            slopes.set(class(id)?.id, column.to_vec())?;
        }
    }
    Ok(slopes)
}

/// The deployed model's energy gradient `g = E_R + E_x x_R` at a converged
/// state (`E_R` the SCF's fixed-shift gradient, `cache` the forward pass that
/// produced the shifts), `[atom][3]`.
///
/// # Errors
/// As the network's position VJP.
pub fn deployed_gradient(
    model: &NnModel,
    molecule: &Molecule,
    cache: &super::model::ForwardCache,
    slopes: &NnParameterShifts,
    fixed_shift_gradient: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>> {
    let mut gradient = fixed_shift_gradient.to_vec();
    model.backward_positions(molecule, cache, slopes, &mut gradient)?;
    Ok(gradient)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::nn::layers::SplitMix64;
    use crate::nn::model::{Architecture, ForwardCache};
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// Water off its minimum (bohr).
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

    /// A wide (contracted-route) model whose largest bounded-map argument
    /// `|c·x/s|` on water is about `target`: every chain term resolvable, no
    /// class on the flat part of the `tanh`.
    fn calibrated(seed: u64, target: f64) -> NnModel {
        let architecture = Architecture {
            channels: 32,
            readout_hidden: 32,
            ..Architecture::unified()
        };
        let base = NnModel::with_species(architecture, &[1, 8], seed).expect("model");
        let mut rng = SplitMix64::new(seed ^ 0x5eed);
        let direction: Vec<f64> = base
            .parameters
            .iter()
            .map(|_| rng.next_symmetric())
            .collect();
        let at = |scale: f64| {
            let mut model = base.clone();
            for (p, d) in model.parameters.iter_mut().zip(&direction) {
                *p += scale * d;
            }
            let shifts = model.predict(&water()).expect("predict");
            let mut largest = 0.0f64;
            for id in shifts.class_ids() {
                let bound = class(id).expect("class").bound;
                for &x in shifts.raw(id).expect("class") {
                    largest = largest.max((crate::nn::bound::INNER_SCALE * x / bound).abs());
                }
            }
            (model, largest)
        };
        let (mut low, mut high) = (1.0e-4f64, 1.0e1f64);
        for _ in 0..50 {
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

    fn scf_options() -> GeneratedScfOptions {
        let mut options = deployed_force_scf_options(&GeneratedScfOptions::default());
        options.scf.density_tolerance = 1.0e-11;
        options.scf.residual_tolerance = 1.0e-11;
        options.scf.energy_tolerance = 1.0e-13;
        options
    }

    /// What one point of the deployed model yields: `g`, and the state the
    /// gradient route reads.
    struct Point {
        gradient: Vec<[f64; 3]>,
        options: GeneratedScfOptions,
        state: GeneratedScfState,
        values: NnParameterShifts,
        slopes: NnParameterShifts,
        cache: ForwardCache,
    }

    /// `g(θ)` of the deployed model (the trainer's phase-1 route).
    fn deployed_at(calculator: &GxtbCalculator, model: &NnModel, molecule: &Molecule) -> Point {
        let (values, cache) = model.forward(molecule, true).expect("forward");
        let mut options = scf_options();
        options.nn_shifts = Some(std::sync::Arc::new(values.clone()));
        let (result, state) = calculator
            .calculate_with_generated_state(molecule, options.clone())
            .expect("scf");
        let slopes =
            all_energy_slopes(calculator, molecule, &options, &state, &values).expect("slopes");
        let gradient =
            deployed_gradient(model, molecule, &cache, &slopes, &result.gradient).expect("g");
        Point {
            gradient,
            options,
            state,
            values,
            slopes,
            cache,
        }
    }

    /// `dL/dθ` of `L = Σ_c w_c g_c` (deployed `g`) IS the derivative of `L`
    /// over the weights: the route's network term plus `backward(μ)`, against
    /// a Richardson central difference of `L(θ + h δθ)` (each point a tight
    /// SCF, the analytic slopes and the position VJP), along three weight
    /// directions — the readout and global heads only, the interaction blocks
    /// only, and every weight — so a small channel cannot hide behind a large
    /// one. Bar (set before the run): 1e-6 of `|dL/dh|` per direction (the
    /// SCF's 1e-11 noise over the step); non-vacuity above 1e-8.
    #[test]
    fn the_deployed_force_gradient_is_the_weight_derivative_of_the_force_loss() {
        check_weight_derivative(water(), false);
    }

    #[test]
    fn the_unrestricted_deployed_force_gradient_is_the_weight_derivative_of_the_force_loss() {
        let molecule = Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 2)
            .expect("water cation");
        check_weight_derivative(molecule, true);
    }

    /// Every active slot against the complete Taylor functional, with all
    /// path rates and both density legs nonzero at a shifted NN point.
    #[test]
    fn the_unrestricted_mixed_row_selection_matches_the_full_functional() {
        use crate::response::strain_frozen::path_hessian::frozen_spin_path_row_reference;
        let calculator = calculator();
        let molecule = Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 2)
            .expect("water cation");
        let model = calibrated(11, 0.5);
        let point = deployed_at(&calculator, &model, &molecule);
        let density = point
            .state
            .electronic_state
            .density
            .as_ref()
            .expect("density");
        let context = FrozenContext::gather(
            &calculator,
            &molecule,
            &point.options,
            &point.state,
            density,
        )
        .expect("frozen context");
        let mut rng = SplitMix64::new(131071);
        let direction: Vec<_> = (0..molecule.len())
            .map(|_| {
                [
                    rng.next_symmetric(),
                    rng.next_symmetric(),
                    rng.next_symmetric(),
                ]
            })
            .collect();
        let mut parameters = Vec::new();
        let mut rates = Vec::new();
        for id in super::super::hessian::path_classes() {
            let entry = class(id).expect("class");
            for slot in 0..point.values.raw(id).expect("model class").len() {
                if super::super::adjoint_jet::slot_is_seeded(
                    context.seed(),
                    context.seed().shells(),
                    entry,
                    slot,
                    molecule.len(),
                ) {
                    parameters.push(PathParameter {
                        class: entry.id,
                        slot,
                        multiplicative: entry.parameterization == Parameterization::Multiplicative,
                    });
                    rates.push(0.02 * rng.next_symmetric());
                }
            }
        }
        let nslot = parameters.len();
        let path = ParameterPath {
            parameters,
            rates: Matrix::from_vec(nslot, 1, rates).expect("rates"),
            curvature: SlotCurvature::RankOne {
                second: vec![0.0; nslot],
                raw: Matrix::zeros(nslot, 1),
            },
            features: None,
        };
        let n = density.nrows();
        let mut matrix = || {
            let mut out = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..=i {
                    let value = 0.01 * rng.next_symmetric();
                    out[(i, j)] = value;
                    out[(j, i)] = value;
                }
            }
            out
        };
        let (alpha, beta, weighted) = (matrix(), matrix(), matrix());
        let legs = || SpinDensityLegs {
            alpha: &alpha,
            beta: &beta,
            weighted: &weighted,
        };
        let full =
            frozen_spin_path_row_reference(&context, &path, &direction, legs()).expect("full row");
        let selected =
            frozen_spin_path_row(&context, &path, &direction, legs()).expect("selected row");
        let mut max_error = 0.0f64;
        for ((parameter, &expected), &actual) in path.parameters.iter().zip(&full).zip(&selected) {
            let error = (actual - expected).abs();
            max_error = max_error.max(error);
            assert!(
                error <= 16.0 * f64::EPSILON * expected.abs().max(1.0e-12),
                "{}[{}]: selected {actual:e}, full {expected:e}, error {error:e}",
                parameter.class,
                parameter.slot
            );
        }
        assert!(
            path.parameters
                .iter()
                .zip(&full)
                .any(|(p, v)| p.class == "spin_scale" && v.abs() > 1.0e-8),
            "the spin-scale check must be nonzero"
        );
        eprintln!(
            "spin mixed-row selection: {nslot} active slots, maximum absolute error {max_error:.3e}"
        );
    }

    /// The path Focks are independent derivatives of the frozen energy with
    /// respect to two density directions. Every seeded NN class participates,
    /// so omitting a parameter channel cannot hide behind the weight test.
    #[test]
    fn the_unrestricted_path_focks_match_the_frozen_energy_density_derivative() {
        use crate::jet::Jet;
        use crate::jet::builder::JetDirections;
        use crate::jet::seed::Direction;
        let calculator = calculator();
        let molecule = Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 2)
            .expect("water cation");
        let model = calibrated(11, 0.5);
        let point = deployed_at(&calculator, &model, &molecule);
        let density = point
            .state
            .electronic_state
            .density
            .as_ref()
            .expect("density");
        let context = FrozenContext::gather(
            &calculator,
            &molecule,
            &point.options,
            &point.state,
            density,
        )
        .expect("frozen context");
        let mut rng = SplitMix64::new(65537);
        let pattern: Vec<_> = (0..molecule.len())
            .map(|_| {
                [
                    rng.next_symmetric(),
                    rng.next_symmetric(),
                    rng.next_symmetric(),
                ]
            })
            .collect();
        let mut increments = Vec::new();
        for id in super::super::hessian::path_classes() {
            let entry = class(id).expect("class");
            for slot in 0..point.values.raw(id).expect("model class").len() {
                if super::super::adjoint_jet::slot_is_seeded(
                    context.seed(),
                    context.seed().shells(),
                    entry,
                    slot,
                    molecule.len(),
                ) {
                    increments.push((entry.id, slot, 0.02 * rng.next_symmetric()));
                }
            }
        }
        let (fa, fb, _) = FrozenKernelJet::new(
            &calculator,
            &molecule,
            &point.options,
            &point.state,
            density,
        )
        .spin_focks_first_order_along_path(&pattern, &increments)
        .expect("spin path Focks");
        let n = density.nrows();
        let mut direction = || {
            let mut matrix = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..=i {
                    let value = 0.01 * rng.next_symmetric();
                    matrix[(i, j)] = value;
                    matrix[(j, i)] = value;
                }
            }
            matrix
        };
        let (da, db) = (direction(), direction());
        let dirs = JetDirections::new(
            vec![
                Direction::Cartesian(pattern),
                Direction::Cartesian(vec![[0.0; 3]; molecule.len()]),
            ],
            2,
        )
        .expect("directions");
        let extra: Vec<_> = increments
            .iter()
            .map(|&(id, slot, rate)| (id, slot, Jet::<2, 2, 6>::variable(0.0, 0) * rate))
            .collect();
        let geometry = context
            .seed()
            .seed_route_a_with_parameters::<2, 2, 6>(&dirs, &extra)
            .expect("path seed");
        let (alpha, beta) = context
            .spin_density_jets::<2, 2, 6>(&[(1, &da, &db)])
            .expect("density seeds");
        let reference = context
            .on_seed_with_spin_densities(&geometry, &alpha, &beta)
            .expect("frozen energy")
            .total
            .derivative(&[1, 1])
            .expect("mixed derivative");
        let mut predicted = 0.0;
        for i in 0..n {
            for j in 0..n {
                predicted += da[(i, j)] * fa[(j, i)] + db[(i, j)] * fb[(j, i)];
            }
        }
        let error = (predicted - reference).abs();
        eprintln!(
            "spin path Focks: trace {predicted:.12e}, frozen energy {reference:.12e}, error {error:.3e}"
        );
        assert!(reference.abs() > 1.0e-8, "vacuous spin path");
        assert!(
            error <= 1.0e-9 * reference.abs().max(1.0e-3),
            "spin path Focks: {error:.3e}"
        );
    }

    fn check_weight_derivative(molecule: Molecule, unrestricted: bool) {
        let calculator = calculator();
        let nat = molecule.len();
        let model = calibrated(11, 0.5);
        let mut rng = SplitMix64::new(4242);
        let weights: Vec<[f64; 3]> = (0..nat)
            .map(|_| {
                [
                    rng.next_symmetric(),
                    rng.next_symmetric(),
                    rng.next_symmetric(),
                ]
            })
            .collect();
        let loss = |g: &[[f64; 3]]| -> f64 {
            g.iter()
                .flatten()
                .zip(weights.iter().flatten())
                .map(|(a, b)| a * b)
                .sum()
        };
        let mut point = deployed_at(&calculator, &model, &molecule);
        assert_eq!(
            point.state.electronic_state.alpha_density.is_some(),
            unrestricted
        );
        let mut analytic = vec![0.0f64; model.parameters.len()];
        let started = std::time::Instant::now();
        let force = deployed_force_gradient(
            DeployedForceInputs {
                calculator: &calculator,
                model: &model,
                molecule: &molecule,
                options: &point.options,
                values: &point.values,
                slopes: &point.slopes,
                force_cotangent: &weights,
            },
            &mut point.state,
            &mut analytic,
        )
        .expect("deployed-force gradient");
        model
            .backward(&molecule, &point.cache, &force.cotangent, &mut analytic)
            .expect("backward");
        eprintln!(
            "deployed-force gradient: {:.3} s, CPHF residual {:.2e}",
            started.elapsed().as_secs_f64(),
            force.max_residual
        );
        let heads = |name: &str| name.starts_with("readout.") || name.starts_with("global.");
        let layout = model.tensor_layout();
        let mut probes = vec![("heads", 0), ("interactions", 1), ("every weight", 2)];
        if unrestricted {
            probes.push(("spin scale", 3));
        }
        for (label, pick) in probes {
            let mut direction = vec![0.0f64; model.parameters.len()];
            for tensor in &layout {
                let chosen = match pick {
                    0 => heads(&tensor.name),
                    1 => !heads(&tensor.name),
                    3 => tensor.name.contains(".spin_scale."),
                    _ => true,
                };
                if chosen {
                    for value in &mut direction[tensor.offset..tensor.offset + tensor.len] {
                        *value = rng.next_symmetric();
                    }
                }
            }
            let predicted: f64 = analytic.iter().zip(&direction).map(|(a, d)| a * d).sum();
            let at = |h: f64| -> f64 {
                let mut shifted = model.clone();
                for (p, d) in shifted.parameters.iter_mut().zip(&direction) {
                    *p += h * d;
                }
                loss(&deployed_at(&calculator, &shifted, &molecule).gradient)
            };
            // A ladder of central differences: two Richardson estimates whose
            // agreement says the difference is in its asymptotic regime. At
            // 1e-4 the calibrated trunk was NOT (interactions: Richardson
            // errors 5.6e-4 then 3.6e-5, the O(h⁴) ratio 15.6 toward the
            // analytic value), while the SCF noise stays below 1e-10 of the
            // derivative at these steps (heads: 4e-11 at h/4 = 2.5e-5).
            let step = 1.0e-5;
            let central = |h: f64| (at(h) - at(-h)) / (2.0 * h);
            let ladder = [central(step), central(0.5 * step), central(0.25 * step)];
            let coarse = (4.0 * ladder[1] - ladder[0]) / 3.0;
            let reference = (4.0 * ladder[2] - ladder[1]) / 3.0;
            let error = (predicted - reference).abs();
            eprintln!(
                "[{label}] dL/dh analytic {predicted:.10e}; central h, h/2, h/4: {:.10e} {:.10e} \
                 {:.10e}; Richardson {coarse:.10e} {reference:.10e}; error {error:.3e}, scaled {:.2e}",
                ladder[0],
                ladder[1],
                ladder[2],
                error / reference.abs()
            );
            assert!(
                reference.abs() > 1.0e-8,
                "[{label}] vacuous direction ({reference:.3e})"
            );
            assert!(
                error <= 1.0e-6 * reference.abs(),
                "[{label}] {error:.3e} of {reference:.3e}"
            );
        }
    }

    /// THE COST OF ONE FORCE-TRAINING STRUCTURE (ignored; prints only): the
    /// unified model with nonzero heads on every `FORCE_PROBE_XYZ` structure
    /// (colon-separated, Angstrom), four-thread wall times of the deployed
    /// point (tight SCF, every class's slopes, `g`) and of the gradient route
    /// (network dual sweep, path Fock, CPHF, frozen row, backward of `μ`);
    /// with `FORCE_PROBE_OLD=1` also the fixed-shift route's `E_{xR}` tables
    /// (`3N` CPHF solves) for comparison.
    #[test]
    #[ignore = "cost probe of the deployed-force training gradient; prints only"]
    fn probe_deployed_force_cost() {
        use crate::molecule::CoordinateUnit;
        let calculator = calculator();
        let mut model = NnModel::new(Architecture::unified(), 2026).expect("model");
        let mut rng = SplitMix64::new(708);
        let hidden = model.architecture.readout_hidden as f64;
        for tensor in model.tensor_layout() {
            if (tensor.name.starts_with("readout.") || tensor.name.starts_with("global."))
                && tensor.name.ends_with(".2.weight")
            {
                for w in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
                    *w = 0.02 * rng.next_symmetric() / hidden.sqrt();
                }
            }
        }
        let paths = std::env::var("FORCE_PROBE_XYZ")
            .unwrap_or_else(|_| "validation/oracle/parity_cases/caffeine.xyz".into());
        let old = std::env::var("FORCE_PROBE_OLD").is_ok_and(|v| v == "1");
        for path in paths.split(':') {
            let molecule = Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect("xyz");
            let nat = molecule.len();
            let started = std::time::Instant::now();
            let mut point = deployed_at(&calculator, &model, &molecule);
            let point_seconds = started.elapsed().as_secs_f64();
            let cotangent: Vec<[f64; 3]> = (0..nat)
                .map(|_| {
                    [
                        rng.next_symmetric(),
                        rng.next_symmetric(),
                        rng.next_symmetric(),
                    ]
                })
                .collect();
            let mut grad = vec![0.0f64; model.parameters.len()];
            let started = std::time::Instant::now();
            let force = deployed_force_gradient(
                DeployedForceInputs {
                    calculator: &calculator,
                    model: &model,
                    molecule: &molecule,
                    options: &point.options,
                    values: &point.values,
                    slopes: &point.slopes,
                    force_cotangent: &cotangent,
                },
                &mut point.state,
                &mut grad,
            )
            .expect("gradient");
            model
                .backward(&molecule, &point.cache, &force.cotangent, &mut grad)
                .expect("backward");
            let gradient_seconds = started.elapsed().as_secs_f64();
            let started = std::time::Instant::now();
            let mut network_only = vec![0.0f64; model.parameters.len()];
            model
                .tangent_weight_gradient(&molecule, &point.slopes, &cotangent, &mut network_only)
                .expect("network");
            let network_seconds = started.elapsed().as_secs_f64();
            let old_seconds = old.then(|| {
                let classes: Vec<&'static str> = crate::nn::force_adjoint::FORCE_ADJOINT_CLASSES
                    .iter()
                    .copied()
                    .filter(|id| *id != "increment" && point.values.raw(id).is_some())
                    .collect();
                let started = std::time::Instant::now();
                let _ = crate::nn::force_adjoint::force_adjoint(
                    &calculator,
                    &molecule,
                    &point.options,
                    &point.values,
                    &classes,
                )
                .expect("fixed-shift tables");
                started.elapsed().as_secs_f64()
            });
            println!(
                "FORCE_TRAINING_COST {path} ({nat} atoms): deployed point (tight SCF + slopes + g) \
                 {point_seconds:.3} s; gradient route {gradient_seconds:.3} s (network dual sweep \
                 alone {network_seconds:.3} s); CPHF residual {:.1e}{}",
                force.max_residual,
                old_seconds
                    .map(|s| format!("; fixed-shift E_xR tables {s:.3} s"))
                    .unwrap_or_default()
            );
        }
    }
}
