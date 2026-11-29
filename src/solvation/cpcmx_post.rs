// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The POST-SCF CPCM-X correction — the reference method — with the
//! electronic charge response carried through the gradient and the Hessian.
//!
//! In [`super::cpcmx::CpcmxMode::PostScf`] the SCF converges with the
//! conductor electrostatics alone, so the density is stationary with respect
//! to that core and to nothing else. The non-electrostatic half `ΔG(q, R)` is
//! then a function of the converged charges, and its geometry derivatives
//! must carry the charge response explicitly:
//!
//! ```text
//!   dΔG/dR_a       = ∂ΔG/∂R_a |_q + Σ_A (∂ΔG/∂q_A) dq_A/dR_a
//!   d²ΔG/dR_a dR_b = ∂²ΔG/∂R_a∂R_b |_q
//!                  + Σ_A [ (∂²ΔG/∂R_a∂q_A) dq_A/dR_b + (∂²ΔG/∂R_b∂q_A) dq_A/dR_a ]
//!                  + Σ_AB (∂²ΔG/∂q_A∂q_B) dq_A/dR_a dq_B/dR_b
//!                  + Σ_A (∂ΔG/∂q_A) d²q_A/dR_a dR_b
//! ```
//!
//! Adding the energy while dropping the `dq/dR` leg would leave the force
//! inconsistent with its own energy — the failure mode this module exists to
//! avoid. `dq/dR` comes from the first-order coupled-perturbed equations
//! (`assembly_2np1::nuclear_first_order_legs`), and every partial derivative
//! of `ΔG` from ONE joint coordinate/charge Jet of the full functional
//! ([`super::cpcmx::energy_jet`]): the charges are seeded with their
//! responses, so the chain rule is carried by the Jet rather than assembled by
//! hand.
//!
//! # The last leg of the Hessian: `(R, R, λ)` by 2n+1, ONE extra solve
//!
//! The term `Σ_A v_A d²q_A/dR_a dR_b` with `v_A = ∂ΔG/∂q_A` at the converged
//! charges needs the SECOND-order density response. Solving it pairwise
//! (`3N(3N+1)/2` second-order coupled-perturbed solves) is exact and is kept
//! as the cross gate and as the open-shell route; the production closed-shell
//! route does not solve it at all. With the fixed shell potential
//! `λ Σ_A v_A q_A(P; R)` added to the SCF functional,
//!
//! ```text
//!   E_λ(R) = min_P [ E(P, R) + λ Tr(P h^v(R)) ],   h^v = Σ_A v_A ∂q_A/∂P
//!   ∂E_λ/∂λ |_{λ=0} = Σ_A v_A q_A(R)                  (Hellmann–Feynman)
//!   Σ_A v_A d²q_A/dR_a dR_b = ∂³E_λ/∂R_a ∂R_b ∂λ |_{λ=0}
//! ```
//!
//! — a MIXED THIRD derivative of a variational energy, which the symmetric
//! 2n+1 assembly (`assembly_2np1::third_derivative`, theory §4) evaluates
//! from first-order responses alone: the two nuclear legs the gradient
//! already solved and ONE leg `U^λ` for the operator `h^v`. The frozen
//! objects of the tuple are the density-Jet functional of the cubic force
//! constants on the directions `(R_a, R_b, ∅)` with the densities
//! `(P^a, P^b, P^λ)`, plus the λ-term's own frozen pieces — `h^v` reads the
//! overlap, so `F^{(Rλ)} = h^{v,R}` and `E^{(RRλ)} = Tr(P h^{v,RR})` are not
//! zero — added on top ([`PerturbationKind::ShellPotential`]). Then
//!
//! ```text
//!   d²ΔG/dR_a dR_b = [ the Jet with the charges seeded to FIRST order ]  +  E^{(abλ)}
//! ```
//!
//! # Cost, stated
//!
//! The gradient needs the `3N` first-order legs (one CPSCF solve each); the
//! closed-shell Hessian needs one more solve (`U^λ`) plus one frozen-Jet
//! evaluation per coordinate pair; the open-shell Hessian keeps the pairwise
//! second-order route (`3N(3N+1)/2` pair solves) until the unrestricted
//! 2n+1 assembly accepts mixed tuples (the open-shell frozen-kernel engine).

use std::sync::Arc;

use crate::hessian::cpscf::{cphf_geometry_rhs, cpscf_analytic_kernel_apply};
use crate::integrals::GeneratedScfState;
use crate::jet::Jet;
use crate::jet::seed::Direction;
use crate::matrix::Matrix;
use crate::response::ResponseSolverConfig;
use crate::response::assembly_2np1::{
    AssemblyOptions, SolveStatus, ThirdOrderFrozenRef, nuclear_first_order_legs,
    nuclear_first_order_legs_unrestricted, restricted_system, third_derivative_view,
    unrestricted_system,
};
use crate::response::cubic_force::{TripleDensities, triple_frozen_directions};
use crate::response::kernel_jet::FrozenKernelJet;
use crate::response::dynamic_beta::damped::equilibrium::nuclear::NuclearResponse;
use crate::response::observables::PerturbationKind;
use crate::response::perturbation::{PerturbationId, Provenance};
use crate::response::second_order::{
    FirstOrderLeg, FrozenPair, frozen_pair_objects_unrestricted_nuclear,
    second_order_pair_response, second_order_pair_response_unrestricted,
};
use crate::response::solver::{self, Amplitude, Density, ResponseReport, ResponseSystem};
use crate::response::strain_frozen::FrozenContext;
use crate::response::third_derivative::restricted_g_bilinear;
use crate::{GeneratedScfOptions, GxtbCalculator, GxtbError, Molecule, Result};

#[path = "cpcmx_post_electric.rs"]
pub(crate) mod electric;

/// The post-SCF non-electrostatic correction and its total derivatives.
pub(crate) struct Correction {
    /// `ΔG` (Eh) at the converged charges.
    pub energy: f64,
    /// `dΔG/dR` (Eh/bohr), charge response included.
    pub gradient: Vec<[f64; 3]>,
    /// `d²ΔG/dR²` (Eh/bohr²), charge response included; zero when the caller
    /// did not ask for it.
    pub hessian: Matrix,
    /// Coupled response used by the finite-temperature correction.
    pub thermal_report: Option<ResponseReport>,
}

/// How the second-order charge response of the Hessian is obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PostScfHessianRoute {
    /// The mixed `(R, R, λ)` third derivative by the symmetric 2n+1 assembly:
    /// one extra first-order solve. Production for closed shells.
    TwoNPlusOne,
    /// One second-order pair response per coordinate pair. Production for open
    /// shells, and the cross gate of the 2n+1 route.
    PairResponse,
}

/// Does this request select the post-SCF mode?
pub(crate) fn requested(options: &GeneratedScfOptions) -> bool {
    options
        .solvation
        .as_ref()
        .and_then(|request| request.cpcmx.as_ref())
        .is_some_and(|cpcmx| cpcmx.mode == super::cpcmx::CpcmxMode::PostScf)
}

fn failure(message: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("CPCM-X post-SCF: {message}"))
}

/// A response that did not converge cannot feed an exact derivative; the
/// design §2.2 policy makes that a refusal here rather than a warning, because
/// the correction is added to a total that claims to be analytic.
fn require_converged(converged: bool, what: &str) -> Result<()> {
    if converged {
        Ok(())
    } else {
        Err(failure(&format!("the {what} did not converge")))
    }
}

/// The atom-resolved Mulliken charge response `−Σ_{μ∈A} Σ_ν X_μν Y_μν` for a
/// (density-like, overlap-like) pair — the production Mulliken contraction
/// with a zero reference, summed onto atoms.
fn atomic_charge_response(
    density_like: &Matrix,
    overlap_like: &Matrix,
    potential: &crate::integrals::GeneratedSccPotential,
    nat: usize,
) -> Result<Vec<f64>> {
    let nshell = potential.shell_atoms.len();
    let shells = crate::scf::mulliken_shell_charges(
        &vec![0.0; nshell],
        density_like,
        overlap_like,
        &potential.ao_shell,
    )?;
    let mut atoms = vec![0.0; nat];
    for (shell, charge) in shells.iter().enumerate() {
        atoms[potential.shell_atoms[shell]] += charge;
    }
    Ok(atoms)
}

/// Apply the four-term product rule to the atomic Mulliken charges.
/// Inputs are ordered as value, derivative a, derivative b, derivative ab.
fn atomic_charge_mixed_derivative(
    density: [&Matrix; 4],
    overlap: [&Matrix; 4],
    potential: &crate::integrals::GeneratedSccPotential,
    nat: usize,
) -> Result<Vec<f64>> {
    let mut mixed = vec![0.0; nat];
    let [p, p_a, p_b, p_ab] = density;
    let [s, s_a, s_b, s_ab] = overlap;
    for (density_like, overlap_like) in [(p_ab, s), (p_a, s_b), (p_b, s_a), (p, s_ab)] {
        let term = atomic_charge_response(density_like, overlap_like, potential, nat)?;
        for (value, contribution) in mixed.iter_mut().zip(term) {
            *value += contribution;
        }
    }
    Ok(mixed)
}

/// Compose the complete post-SCF correction with the conductor density
/// response through fourth order. Density and overlap are Taylor-normalized:
/// the charge coefficient is -sum_{a+b=k} P_a S_b, without binomial factors.
pub(crate) fn add_taylor_correction(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    reference_options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    pattern: &[[f64; 3]],
    response: &mut crate::response::taylor_response::TaylorResponse,
) -> Result<()> {
    require_converged(response.converged, "Taylor density response")?;
    let order = response.orders.len() - 1;
    let densities: Vec<_> = response.orders.iter().map(|o| o.density.clone()).collect();
    let engine = FrozenKernelJet::new(
        calculator,
        molecule,
        reference_options,
        generated,
        &densities[0],
    );
    let frozen = engine.fock_taylor_along(pattern, order, &densities)?;
    let correction = nuclear_taylor_correction(
        molecule, options, generated, pattern, &densities, &frozen.overlap,
    )?;
    for (value, delta) in response.orders.iter_mut().zip(correction) {
        value.energy += delta;
    }
    Ok(())
}

/// Additive restoration on a conductor's converged density and AO metric
/// coefficients for one nuclear direction. The density is summed over spin.
pub(crate) fn nuclear_taylor_correction(
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    pattern: &[[f64; 3]],
    densities: &[Matrix],
    overlap: &[Matrix],
) -> Result<[f64; 5]> {
    type Line = Jet<1, 4, 5>;
    if !(2..=5).contains(&densities.len())
        || densities.len() != overlap.len()
        || molecule.len() != pattern.len()
    {
        return Err(failure("inconsistent density, metric or pattern for the restoring Taylor series"));
    }
    let order = densities.len() - 1;
    let charges = generated
        .electronic_state
        .atomic_charges
        .as_ref()
        .ok_or_else(|| failure("no reference charges for Taylor response"))?;
    let mut coefficients: Vec<[f64; 5]> =
        charges.iter().map(|&q| [q, 0.0, 0.0, 0.0, 0.0]).collect();
    for k in 1..=order {
        for a in 0..=k {
            let dq = atomic_charge_response(
                &densities[a],
                &overlap[k - a],
                &generated.scc_potential,
                molecule.len(),
            )?;
            for (row, value) in coefficients.iter_mut().zip(dq) {
                row[k] += value;
            }
        }
    }
    let charges: Vec<_> = coefficients.into_iter().map(Line::from_taylor).collect();
    let positions: Vec<_> = molecule
        .atoms()
        .iter()
        .zip(pattern)
        .map(|(atom, shift)| {
            std::array::from_fn(|axis| Line::seeded(atom.position[axis], &[shift[axis]]))
        })
        .collect();
    let numbers: Vec<_> = molecule.atoms().iter().map(|a| a.atomic_number).collect();
    let request = options
        .solvation
        .as_ref()
        .ok_or_else(|| failure("no solvent request"))?;
    let full = super::cpcmx::energy_jet(request, &positions, &numbers, &charges, true)?;
    let conductor = super::cpcmx::energy_jet(request, &positions, &numbers, &charges, false)?;
    let correction = full - conductor;
    Ok(*correction.taylor_coefficients())
}

/// Polarization of the homogeneous directional derivative. This is an
/// analytic identity, not a geometry difference: all signs seed Taylor
/// variables at the SAME reference geometry. One SCF is reused throughout.
pub(crate) fn mixed_nuclear_derivatives<const ORDER: usize>(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    patterns: &[Vec<[f64; 3]>],
    tuples: &[[usize; ORDER]],
    solver: &ResponseSolverConfig,
) -> Result<(Vec<f64>, usize, f64)> {
    if !(ORDER == 3 || ORDER == 4) || tuples.is_empty() || patterns.is_empty() {
        return Err(failure(
            "mixed nuclear response requires nonempty cubic or quartic tuples",
        ));
    }
    if patterns
        .iter()
        .any(|p| p.len() != molecule.len() || p.iter().flatten().any(|x| !x.is_finite()))
        || tuples.iter().flatten().any(|&i| i >= patterns.len())
    {
        return Err(failure(
            "invalid nuclear response patterns or tuple indices",
        ));
    }
    if let Some(request) = options.solvation.as_ref() {
        let positions: Vec<_> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let numbers: Vec<_> = molecule.atoms().iter().map(|atom| atom.atomic_number).collect();
        super::cpcmx::require_regular_nuclear_geometry(request, &positions, &numbers)?;
    }
    let mut scf = options.clone();
    scf.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, scf.clone())?;
    require_converged(generated.scc_converged, "nuclear Taylor reference SCF")?;
    let unrestricted = generated.reference_class().is_unrestricted()
        && scf.solvation.as_ref().and_then(|request| request.cpcmx.as_ref())
            .is_some();
    let controls = crate::response::taylor_response::TaylorResponseOptions {
        solver: *solver,
        ..Default::default()
    };
    let mut cache = std::collections::BTreeMap::<Vec<u64>, f64>::new();
    let mut solves = 0;
    let mut residual = 0.0_f64;
    let factorial = (1..=ORDER).product::<usize>();
    let mut evaluate = |pattern: Vec<[f64; 3]>| -> Result<f64> {
        if pattern.iter().flatten().all(|&v| v == 0.0) {
            return Ok(0.0);
        }
        let key: Vec<_> = pattern
            .iter()
            .flatten()
            .map(|&v| if v == 0.0 { 0 } else { v.to_bits() })
            .collect();
        if let Some(&value) = cache.get(&key) {
            return Ok(value);
        }
        if unrestricted {
            let (energy, report) = crate::response::taylor_response::spin_nuclear_taylor(
                calculator, molecule, &scf, &mut generated, &pattern, ORDER, solver,
            )?;
            require_converged(report.converged, "open-shell polarized Taylor response")?;
            solves += report.solves.len();
            residual = residual.max(report.max_residual);
            let value = factorial as f64 * energy[ORDER];
            cache.insert(key, value);
            return Ok(value);
        }
        let response = crate::response::taylor_response::taylor_response_along_pattern_from_state(
            calculator,
            molecule,
            &scf,
            &mut generated,
            &pattern,
            ORDER,
            &controls,
        )?;
        require_converged(response.converged, "polarized Taylor response")?;
        solves += response.solve_count;
        residual = residual.max(response.report.max_residual);
        let value = response.energy_derivative(&[ORDER as u8], &controls.assembly)?;
        cache.insert(key, value);
        Ok(value)
    };
    let mut values = Vec::with_capacity(tuples.len());
    for tuple in tuples {
        if tuple.iter().all(|&i| i == tuple[0]) {
            values.push(evaluate(patterns[tuple[0]].clone())?);
            continue;
        }
        let mut sum = 0.0;
        // Fix the first sign positive: flipping all signs gives the same
        // contribution because the directional form has degree ORDER.
        for mask in 0..(1usize << (ORDER - 1)) {
            let mut pattern = patterns[tuple[0]].clone();
            let mut weight = 1.0;
            for leg in 1..ORDER {
                let sign = if mask & (1 << (leg - 1)) == 0 {
                    1.0
                } else {
                    -1.0
                };
                weight *= sign;
                for (row, input) in pattern.iter_mut().zip(&patterns[tuple[leg]]) {
                    for axis in 0..3 {
                        row[axis] += sign * input[axis];
                    }
                }
            }
            sum += weight * evaluate(pattern)?;
        }
        values.push(sum / ((1usize << (ORDER - 1)) * factorial) as f64);
    }
    Ok((values, solves, residual))
}

/// The charges seeded with their first-order responses along two directions
/// (and, when given, the second-order response on the mixed variable).
fn seeded_charges_second_order(
    charges: &[f64],
    dq_a: &[f64],
    dq_b: &[f64],
    qab: Option<&[f64]>,
) -> Vec<Jet<2, 2, 6>> {
    type J = Jet<2, 2, 6>;
    charges
        .iter()
        .enumerate()
        .map(|(index, &charge)| {
            let mut value = J::constant(charge)
                + J::variable(0.0, 0) * dq_a[index]
                + J::variable(0.0, 1) * dq_b[index];
            if let Some(qab) = qab {
                value += J::variable(0.0, 0) * J::variable(0.0, 1) * qab[index];
            }
            value
        })
        .collect()
}

/// The positions seeded along coordinates `a` (variable 0) and `b`
/// (variable 1); `a == b` seeds the same coordinate twice, which is what makes
/// the mixed read-out equal to the pure second derivative.
fn seeded_positions_second_order(
    positions: &[[f64; 3]],
    a: usize,
    b: usize,
) -> Vec<[Jet<2, 2, 6>; 3]> {
    type J = Jet<2, 2, 6>;
    positions
        .iter()
        .enumerate()
        .map(|(index, row)| {
            std::array::from_fn(|axis| {
                let mut value = J::constant(row[axis]);
                if 3 * index + axis == a {
                    value += J::variable(0.0, 0);
                }
                if 3 * index + axis == b {
                    value += J::variable(0.0, 1);
                }
                value
            })
        })
        .collect()
}

/// `∂²ΔG/∂t_a∂t_b` of the non-electrostatic half on the seeded charges.
fn jet_mixed_second_derivative(
    request: &crate::solvation::SolvationRequest,
    positions: &[[f64; 3]],
    numbers: &[u8],
    charges: &[Jet<2, 2, 6>],
    a: usize,
    b: usize,
) -> Result<f64> {
    let seeded = seeded_positions_second_order(positions, a, b);
    let delta = super::cpcmx::energy_jet(request, &seeded, numbers, charges, true)?
        - super::cpcmx::energy_jet(request, &seeded, numbers, charges, false)?;
    Ok(delta.hessian()[0][1])
}

/// Evaluate the non-electrostatic value on the converged conductor charges.
pub(crate) fn energy_correction(
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
) -> Result<f64> {
    if molecule.cell().is_some() {
        return Err(failure("molecular systems only"));
    }
    require_converged(generated.scc_converged && generated.scf.converged, "conductor SCF")?;
    let request = options
        .solvation
        .as_ref()
        .ok_or_else(|| failure("the options carry no solvation request"))?;
    let charges = generated
        .electronic_state
        .atomic_charges
        .as_ref()
        .ok_or_else(|| failure("the state carries no atomic charges"))?;
    let positions: Vec<_> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let numbers = molecule.atomic_numbers();
    let super::SolvationState::Cpcmx { restoring, constant, .. } =
        super::cpcmx::build_state(request, &positions, &numbers)?
    else {
        return Err(failure("the restoring energy model was not built"));
    };
    Ok(restoring.energy(charges) + constant)
}

/// Evaluate the correction on a converged state (the production route).
pub(crate) fn correction(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    second: bool,
    config: &ResponseSolverConfig,
) -> Result<Correction> {
    // Closed shell: the (R, R, λ) 2n+1 route. Open shell: the pairwise
    // second-order route, until the unrestricted 2n+1 assembly accepts mixed
    // tuples (the open-shell frozen-kernel engine) — chosen HERE, by the state, so that asking the 2n+1
    // route for an open shell is a typed refusal rather than a silent switch.
    let route = if generated.electronic_state.alpha_density.is_some()
        || crate::response::dynamic_beta::damped::is_thermal(generated)
    {
        PostScfHessianRoute::PairResponse
    } else {
        PostScfHessianRoute::TwoNPlusOne
    };
    correction_with_route(
        calculator, molecule, options, generated, second, config, route,
    )
}

/// Evaluate the correction on a converged state, choosing how the Hessian's
/// second-order charge response is obtained.
///
/// `second` asks for the Hessian as well; the energy and the gradient are
/// always produced (a single point in this mode always carries a gradient,
/// as everywhere else in the crate). Open-shell and thermal Hessians
/// require the pair route.
pub(crate) fn correction_with_route(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    second: bool,
    config: &ResponseSolverConfig,
    route: PostScfHessianRoute,
) -> Result<Correction> {
    correction_with_solver_configs(calculator, molecule, options, generated, second, [config; 2], route)
}

fn correction_with_solver_configs(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    second: bool,
    [first_order, higher_order]: [&ResponseSolverConfig; 2],
    route: PostScfHessianRoute,
) -> Result<Correction> {
    if molecule.cell().is_some() {
        return Err(failure("molecular systems only"));
    }
    let thermal = generated.electronic_state.electronic_kt.filter(|kt| *kt > 0.0);
    let request = options
        .solvation
        .as_ref()
        .ok_or_else(|| failure("the options carry no solvation request"))?;
    let nat = molecule.len();
    let ndof = 3 * nat;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let numbers: Vec<u8> = molecule
        .atoms()
        .iter()
        .map(|atom| atom.atomic_number)
        .collect();

    let state = &generated.electronic_state;
    let density = state
        .density
        .clone()
        .ok_or_else(|| failure("the state carries no density"))?;
    let overlap = state
        .overlap
        .clone()
        .ok_or_else(|| failure("the state carries no overlap"))?;
    let overlap_derivatives = state.overlap_derivatives.clone().ok_or_else(|| {
        failure("the state carries no overlap derivatives (derivative buffers off)")
    })?;
    let charges = state
        .atomic_charges
        .clone()
        .ok_or_else(|| failure("the state carries no atomic charges"))?;
    let unrestricted = state.alpha_density.is_some();
    let conductor = thermal.map(|_| electric::conductor_options(options));
    let nuclear_response = if second {
        match (thermal, conductor.as_ref()) {
            (Some(kt), Some(conductor)) => {
                if matches!(route, PostScfHessianRoute::TwoNPlusOne) {
                    return Err(GxtbError::NotImplemented {
                        feature: "the 2n+1 post-SCF CPCM-X Hessian at finite electronic temperature".into(),
                        stage: "the thermal pair response is the analytic post-SCF Hessian route".into(),
                    });
                }
                Some(NuclearResponse::new(
                    calculator, molecule, conductor, generated, kt, first_order,
                )?)
            }
            _ => None,
        }
    } else {
        None
    };

    // The first-order legs: the density response to every nuclear coordinate.
    let restricted = if unrestricted || thermal.is_some() {
        None
    } else {
        Some(restricted_system(generated)?)
    };
    let spin = if unrestricted && thermal.is_none() {
        Some(unrestricted_system(generated)?)
    } else {
        None
    };
    let spin_response = spin
        .as_ref()
        .map(ResponseSystem::molecular_unrestricted)
        .transpose()?;
    let mut closed_legs = Vec::new();
    let mut spin_legs = [Vec::new(), Vec::new()];
    let mut thermal_report = None;
    let mut status = SolveStatus {
        converged: true,
        max_residual: 0.0,
        iterations: 0,
    };
    let density_response: Vec<Matrix> = match (thermal, &restricted, &spin, &spin_response) {
        (Some(kt), _, _, _) => {
            let (response, report) = if let Some(response) = &nuclear_response {
                (response.density_derivatives.clone(), response.report.clone())
            } else {
                let conductor = conductor.as_ref().expect("thermal conductor options");
                crate::response::geometry_density::thermal_total_density_geometry_derivatives(
                    calculator, molecule, conductor, generated, kt, first_order,
                )?
            };
            require_converged(report.converged, "thermal nuclear response")?;
            status = SolveStatus {
                converged: report.converged,
                max_residual: report.max_residual,
                iterations: report.iterations,
            };
            thermal_report = Some(report);
            response
        }
        (None, Some((propagator, system)), _, _) => {
            let (legs, legs_status) = nuclear_first_order_legs(
                calculator, molecule, options, generated, propagator, system, first_order,
            )?;
            require_converged(legs_status.converged, "first-order nuclear response")?;
            status = status.and(legs_status);
            let response = legs.iter().map(|leg| leg.density.clone()).collect();
            closed_legs = legs;
            response
        }
        (None, None, Some(spin_system), Some(spin_response)) => {
            let (legs, legs_status) = nuclear_first_order_legs_unrestricted(
                calculator,
                molecule,
                options,
                generated,
                spin_system,
                spin_response,
                first_order,
            )?;
            require_converged(legs_status.converged, "first-order nuclear response")?;
            status = status.and(legs_status);
            let response = legs[0]
                .iter()
                .zip(&legs[1])
                .map(|(alpha, beta)| {
                    let mut total = alpha.density.clone();
                    total.add_assign(&beta.density)?;
                    Ok(total)
                })
                .collect::<Result<_>>()?;
            spin_legs = legs;
            response
        }
        _ => return Err(failure("no response system could be built for this state")),
    };

    // dq/dR: both legs of the Mulliken charge, `(dP, S)` and `(P, dS)`. The
    // SCC potential is re-borrowed at each call rather than held: the
    // responses below take the state mutably.
    let mut dq = vec![vec![0.0; nat]; ndof];
    for coordinate in 0..ndof {
        let from_density = atomic_charge_response(
            &density_response[coordinate],
            &overlap,
            &generated.scc_potential,
            nat,
        )?;
        let from_overlap = atomic_charge_response(
            &density,
            &overlap_derivatives[coordinate],
            &generated.scc_potential,
            nat,
        )?;
        for atom in 0..nat {
            dq[coordinate][atom] = from_density[atom] + from_overlap[atom];
        }
    }

    // Energy and gradient: one three-direction Jet per atom, charges seeded
    // with their first-order response so the Jet carries the chain rule.
    let mut result = Correction {
        energy: 0.0,
        gradient: vec![[0.0; 3]; nat],
        hessian: Matrix::zeros(ndof, ndof),
        thermal_report,
    };
    for atom in 0..nat {
        type J = Jet<3, 1, 4>;
        let seeded: Vec<[J; 3]> = positions
            .iter()
            .enumerate()
            .map(|(index, row)| {
                std::array::from_fn(|axis| {
                    if index == atom {
                        J::variable(row[axis], axis)
                    } else {
                        J::constant(row[axis])
                    }
                })
            })
            .collect();
        let seeded_charges: Vec<J> = charges
            .iter()
            .enumerate()
            .map(|(index, &charge)| {
                let mut value = J::constant(charge);
                for axis in 0..3 {
                    value += J::variable(0.0, axis) * dq[3 * atom + axis][index];
                }
                value
            })
            .collect();
        let delta = super::cpcmx::energy_jet(request, &seeded, &numbers, &seeded_charges, true)?
            - super::cpcmx::energy_jet(request, &seeded, &numbers, &seeded_charges, false)?;
        result.energy = delta.value();
        result.gradient[atom] = delta.gradient();
    }
    if !second {
        return Ok(result);
    }

    result.hessian = match route {
        PostScfHessianRoute::TwoNPlusOne => {
            let (propagator, system) =
                restricted
                    .as_ref()
                    .ok_or_else(|| GxtbError::NotImplemented {
                        feature: "the (R, R, lambda) 2n+1 route of the open-shell post-SCF CPCM-X \
                              Hessian (the unrestricted 2n+1 assembly accepts field tuples \
                              only; the pairwise second-order route serves open shells)"
                            .to_string(),
                        stage: "the open-shell frozen-kernel engine (design section 5, mixed tuples on per-spin legs)".to_string(),
                    })?;
            hessian_two_n_plus_one(
                calculator,
                molecule,
                options,
                generated,
                request,
                propagator,
                system,
                &closed_legs,
                status,
                higher_order,
                &density,
                &overlap_derivatives,
                &charges,
                &dq,
                &positions,
                &numbers,
            )?
        }
        PostScfHessianRoute::PairResponse => hessian_pair_response(
            calculator,
            molecule,
            options,
            generated,
            request,
            &restricted,
            &spin,
            &spin_response,
            &closed_legs,
            &spin_legs,
            conductor.as_ref().zip(nuclear_response.as_ref()),
            result.thermal_report.as_mut(),
            higher_order,
            &density,
            &overlap,
            &overlap_derivatives,
            &density_response,
            &charges,
            &dq,
            &positions,
            &numbers,
        )?,
    };
    Ok(result)
}

/// The closed-shell Hessian by the `(R, R, λ)` 2n+1 route (module docs).
#[allow(clippy::too_many_arguments)]
fn hessian_two_n_plus_one(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    request: &crate::solvation::SolvationRequest,
    propagator: &crate::hessian::cpscf::OccVirtResponsePropagator,
    system: &ResponseSystem<f64>,
    legs: &[FirstOrderLeg],
    legs_status: SolveStatus,
    config: &ResponseSolverConfig,
    density: &Matrix,
    overlap_derivatives: &[Matrix],
    charges: &[f64],
    dq: &[Vec<f64>],
    positions: &[[f64; 3]],
    numbers: &[u8],
) -> Result<Matrix> {
    let nat = positions.len();
    let ndof = 3 * nat;
    let nao = density.nrows();

    // v_A = ∂ΔG/∂q_A at the converged charges: the restoring potential of THIS
    // geometry (the SMD, ring and constant terms carry no charge).
    let cpcmx = request
        .cpcmx
        .as_deref()
        .ok_or_else(|| failure("the request carries no CPCM-X options"))?;
    let response =
        super::cpcm::conductor_response(&request.model, positions, numbers, request.grid_size)?;
    let coupling = super::restoring_charge::RestoringCoupling::new(
        &response,
        Arc::clone(&cpcmx.inputs),
        cpcmx.temperature,
    )?;
    let restoring_potential = coupling.charge_potential(charges);

    // h^v on an overlap-like matrix: the production charge-potential AO map
    // of `v` (the same helper and the same sign flag the SCF used for the
    // solvation potential), applied to `S`, `S^{(a)}` or `S^{(ab)}`.
    let ao_shell = generated.scc_potential.ao_shell.clone();
    let shell_potential: Vec<f64> = generated
        .scc_potential
        .shell_atoms
        .iter()
        .map(|&atom| restoring_potential[atom])
        .collect();
    let population_sign = generated
        .scc_potential
        .use_population_sign_for_charge_potential_ao_mapping;
    let operator = |overlap_like: &Matrix| -> Result<Matrix> {
        let mut mapped = Matrix::zeros(nao, nao);
        if population_sign {
            crate::scf::add_shell_population_potential_to_ao(
                &mut mapped,
                overlap_like,
                &ao_shell,
                &shell_potential,
            )?;
        } else {
            crate::scf::add_shell_potential_to_ao(
                &mut mapped,
                overlap_like,
                &ao_shell,
                &shell_potential,
            )?;
        }
        Ok(mapped)
    };
    let overlap = generated
        .electronic_state
        .overlap
        .clone()
        .ok_or_else(|| failure("the state carries no overlap"))?;
    let h_v = operator(&overlap)?;

    // U^λ: the one extra first-order solve, on the same propagator and
    // kernel as the nuclear legs; no metric response, so no oo block.
    let (leg_lambda, lambda_status) = {
        let state = &generated.electronic_state;
        let mut kernel = |dp: &Matrix| {
            cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, options, dp)
        };
        let zero = Matrix::zeros(nao, nao);
        let rhs = cphf_geometry_rhs(propagator, &mut kernel, &h_v, &zero)?.scaled(-1.0);
        let solution = {
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                Ok(Density::restricted(kernel(dp.single()?)?))
            };
            solver::solve(
                system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(system, &[&rhs])?,
                "U^lambda (CPCM-X restoring potential)",
                config,
            )?
        };
        let mut report = ResponseReport::new();
        report.absorb(&solution);
        let u = solution.amplitudes.to_ov_matrices(system)?.remove(0);
        let density_lambda = propagator.amplitudes_to_ao_density(&u)?;
        let mut fock_ao = h_v.clone();
        fock_ao.add_assign(&kernel(&density_lambda)?)?;
        let fock_mo = propagator.fock_to_mo(&fock_ao)?;
        let norb = propagator.num_orbitals();
        let mut rotation = Matrix::zeros(norb, norb);
        for &v in propagator.virtuals() {
            for &i in propagator.occupied() {
                rotation[(v, i)] = u[(v, i)];
            }
        }
        (
            FirstOrderLeg::new(
                propagator,
                PerturbationId::ShellPotential { index: 0 },
                rotation,
                fock_mo,
                Matrix::zeros(norb, norb),
                density_lambda,
            )?,
            SolveStatus::from_report(&report),
        )
    };
    require_converged(lambda_status.converged, "shell-potential response U^lambda")?;
    let status = legs_status.and(lambda_status);

    // The frozen functional and the second kernel of the converged state.
    let context = FrozenContext::gather(calculator, molecule, options, generated, density)?;
    let mut g = |x: &Matrix, y: &Matrix| -> Result<Matrix> {
        restricted_g_bilinear(
            &generated.electronic_state,
            &generated.scc_potential,
            options,
            x,
            y,
        )
    };
    let unit = |dof: usize| -> Direction {
        let mut pattern = vec![[0.0; 3]; nat];
        pattern[dof / 3][dof % 3] = 1.0;
        Direction::Cartesian(pattern)
    };
    let assembly = AssemblyOptions::default();

    let mut hessian = Matrix::zeros(ndof, ndof);
    for a in 0..ndof {
        let h_a = operator(&overlap_derivatives[a])?;
        for b in a..ndof {
            let h_b = operator(&overlap_derivatives[b])?;
            // The frozen tuple on (R_a, R_b, ∅) with the densities
            // (P^a, P^b, P^λ): every coefficient touching the empty slot is
            // zero, and the λ-term's own pieces are added below.
            // No pair cache here: the third slot is a field-free placeholder
            // with no slot identity in the caller's direction table, and this
            // loop already walks each unordered (a, b) pair exactly once, so
            // there is nothing for a pair-keyed memo to save.
            let parts = triple_frozen_directions(
                &context,
                [unit(a), unit(b), Direction::Field([0.0; 3])],
                TripleDensities::Restricted([
                    &legs[a].density,
                    &legs[b].density,
                    &leg_lambda.density,
                ]),
                None,
            )?;
            let h_ab = operator(&parts.s_ab[2])?;
            let frozen = ThirdOrderFrozenRef {
                kinds: [
                    PerturbationKind::NuclearDisplacement,
                    PerturbationKind::NuclearDisplacement,
                    PerturbationKind::ShellPotential,
                ],
                // E^{(abλ)}_frozen = Tr(P h^{v,ab})
                e_abc: Some(parts.e_abc + density.trace_product(&h_ab)?),
                f_ab: [None, None, None],
                s_ab: [None, None, Some(parts.s_ab[2].as_ref())],
                s_abc: None,
                fp: [Some(parts.fp[0]), Some(parts.fp[1]), None],
                // Tr(F^{(bλ)} P^a) = Tr(h^{v,b} P^a), Tr(F^{(aλ)} P^b) = Tr(h^{v,a} P^b),
                // Tr(F^{(ab)}_frozen P^λ) from the functional.
                f_ab_trace: [
                    Some(parts.f_ab_trace[0] + legs[a].density.trace_product(&h_b)?),
                    Some(parts.f_ab_trace[1] + legs[b].density.trace_product(&h_a)?),
                    Some(parts.f_ab_trace[2]),
                ],
                w_s_abc: Some(parts.w_s_abc),
                provenance: Provenance::Analytic,
            };
            let charge_second_order = third_derivative_view(
                propagator,
                [&legs[a], &legs[b], &leg_lambda],
                frozen,
                &mut g,
                status,
                &assembly,
            )?;
            let seeded_charges = seeded_charges_second_order(charges, &dq[a], &dq[b], None);
            let value =
                jet_mixed_second_derivative(request, positions, numbers, &seeded_charges, a, b)?
                    + charge_second_order;
            hessian[(a, b)] = value;
            hessian[(b, a)] = value;
        }
    }
    Ok(hessian)
}

/// The Hessian by one second-order pair response per coordinate pair — the
/// open-shell route, and the cross gate of the 2n+1 route.
#[allow(clippy::too_many_arguments)]
fn hessian_pair_response(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    request: &crate::solvation::SolvationRequest,
    restricted: &Option<(
        crate::hessian::cpscf::OccVirtResponsePropagator,
        ResponseSystem<f64>,
    )>,
    spin: &Option<crate::hessian::cpscf_uhf::UcphfSystem>,
    spin_response: &Option<ResponseSystem<f64>>,
    closed_legs: &[FirstOrderLeg],
    spin_legs: &[Vec<FirstOrderLeg>; 2],
    thermal: Option<(&GeneratedScfOptions, &NuclearResponse)>,
    mut thermal_report: Option<&mut ResponseReport>,
    config: &ResponseSolverConfig,
    density: &Matrix,
    overlap: &Matrix,
    overlap_derivatives: &[Matrix],
    density_response: &[Matrix],
    charges: &[f64],
    dq: &[Vec<f64>],
    positions: &[[f64; 3]],
    numbers: &[u8],
) -> Result<Matrix> {
    let nat = positions.len();
    let ndof = 3 * nat;
    let unit = |coordinate: usize| {
        let mut pattern = vec![[0.0; 3]; nat];
        pattern[coordinate / 3][coordinate % 3] = 1.0;
        pattern
    };
    let mut hessian = Matrix::zeros(ndof, ndof);
    for a in 0..ndof {
        for b in a..ndof {
            let (pair_density, overlap_ab) = match (thermal, restricted, spin, spin_response) {
                (Some((conductor, response)), _, _, _) => {
                    let (density, overlap, report, warnings) = response.pair(
                        calculator, molecule, conductor, generated, [a, b], config,
                    )?;
                    require_converged(report.converged, &report.perturbation)?;
                    if let Some(combined) = thermal_report.as_deref_mut() {
                        combined.absorb_summary(report, &warnings);
                    }
                    (density, overlap)
                }
                (None, Some((propagator, system)), _, _) => {
                    let frozen = {
                        let engine =
                            FrozenKernelJet::new(calculator, molecule, options, generated, density);
                        let first =
                            engine.fock_p_directions(&unit(a), &unit(b), &density_response[b])?;
                        let other =
                            engine.fock_p_directions(&unit(b), &unit(a), &density_response[a])?;
                        FrozenPair {
                            fock: Some(first.frozen_fock([1, 1])?.clone()),
                            overlap: first.overlap_ab.clone(),
                            fock_p_a: Some(
                                first
                                    .derivative([1, 0])
                                    .ok_or_else(|| failure("missing mixed Fock derivative"))?
                                    .clone(),
                            ),
                            fock_p_b: Some(
                                other
                                    .derivative([1, 0])
                                    .ok_or_else(|| failure("missing mixed Fock derivative"))?
                                    .clone(),
                            ),
                            provenance: Provenance::Analytic,
                        }
                    };
                    let response = second_order_pair_response(
                        generated,
                        options,
                        config,
                        propagator,
                        system,
                        &closed_legs[a],
                        &closed_legs[b],
                        &frozen,
                    )?;
                    require_converged(response.report.converged, "second-order pair response")?;
                    (
                        response.p_ab,
                        frozen
                            .overlap
                            .ok_or_else(|| failure("missing second overlap derivative"))?,
                    )
                }
                (None, None, Some(spin_system), Some(spin_response)) => {
                    let frozen = {
                        let engine =
                            FrozenKernelJet::new(calculator, molecule, options, generated, density);
                        frozen_pair_objects_unrestricted_nuclear(
                            &engine,
                            &unit(a),
                            &unit(b),
                            [&spin_legs[0][a].density, &spin_legs[1][a].density],
                            [&spin_legs[0][b].density, &spin_legs[1][b].density],
                        )?
                    };
                    let response = second_order_pair_response_unrestricted(
                        generated,
                        options,
                        config,
                        spin_system,
                        spin_response,
                        [&spin_legs[0][a], &spin_legs[1][a]],
                        [&spin_legs[0][b], &spin_legs[1][b]],
                        &frozen,
                    )?;
                    require_converged(response.report.converged, "second-order pair response")?;
                    let mut total = response.p_ab[0].clone();
                    total.add_assign(&response.p_ab[1])?;
                    (
                        total,
                        frozen
                            .overlap
                            .ok_or_else(|| failure("missing second overlap derivative"))?,
                    )
                }
                _ => return Err(failure("no response system could be built for this state")),
            };

            // d²q/dR_a dR_b: all four Mulliken legs.
            let qab = atomic_charge_mixed_derivative(
                [density, &density_response[a], &density_response[b], &pair_density],
                [overlap, &overlap_derivatives[a], &overlap_derivatives[b], &overlap_ab],
                &generated.scc_potential,
                nat,
            )?;
            let seeded_charges = seeded_charges_second_order(charges, &dq[a], &dq[b], Some(&qab));
            let value =
                jet_mixed_second_derivative(request, positions, numbers, &seeded_charges, a, b)?;
            hessian[(a, b)] = value;
            hessian[(b, a)] = value;
        }
    }
    Ok(hessian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::solvation::SolvationRequest;
    use crate::solvation::cpcmx::CpcmxMode;

    #[test]
    fn each_required_response_refuses_to_certify_a_post_scf_correction() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let molecule = Molecule::new(
            vec![
                Atom { atomic_number: 8, position: [0.03, 0.07, -0.143] },
                Atom { atomic_number: 1, position: [0.08, 1.489, 1.136] },
                Atom { atomic_number: 1, position: [-0.04, -1.43, 1.10] },
            ],
            0,
        )
        .unwrap();
        let mut request = SolvationRequest::cpcmx_from_solvent_name(
            "data/parameters", "water", CpcmxMode::PostScf,
        ).unwrap();
        request.grid_size = 110;
        let options = GeneratedScfOptions {
            solvation: Some(request),
            include_derivative_buffers: true,
            ..GeneratedScfOptions::default()
        };
        let tight = ResponseSolverConfig::default();
        let capped = ResponseSolverConfig {
            max_iterations: 1,
            tolerance: 1.0e-13,
            accept_residual: 1.0e-13,
            ..tight
        };
        for (configs, route, failed) in [
            ([&capped, &tight], PostScfHessianRoute::TwoNPlusOne, "first-order nuclear response"),
            ([&tight, &capped], PostScfHessianRoute::TwoNPlusOne, "shell-potential response"),
            ([&tight, &capped], PostScfHessianRoute::PairResponse, "second-order pair response"),
        ] {
            let mut state = calculator.generate_scf_state(&molecule, options.clone()).unwrap();
            let failure = correction_with_solver_configs(
                &calculator, &molecule, &options, &mut state, true, configs, route,
            )
            .err()
            .expect("a required response exceeded its acceptance tolerance");
            assert!(matches!(failure, GxtbError::InvalidInput(_)));
            assert!(failure.to_string().contains(failed), "{failure}");
        }
    }

    #[test]
    fn all_four_mulliken_product_terms_contribute_to_the_post_scf_hessian() {
        let calc =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let molecule = Molecule::new(
            vec![
                Atom { atomic_number: 1, position: [0.0; 3] },
                Atom { atomic_number: 1, position: [0.0, 0.0, 1.5] },
            ],
            0,
        )
        .unwrap();
        let state = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .unwrap();
        let matrix = |a, b, c| Matrix::from_vec(2, 2, vec![a, b, b, c]).unwrap();
        let p = [
            matrix(0.5, 0.25, 0.75), matrix(0.125, 0.5, 0.375),
            matrix(0.75, 0.125, 0.25), matrix(0.375, 0.25, 0.5),
        ];
        let s = [
            matrix(0.75, 0.25, 0.5), matrix(0.25, 0.375, 0.125),
            matrix(0.5, 0.125, 0.75), matrix(0.25, 0.25, 0.75),
        ];
        let kernel = |p, s| {
            atomic_charge_mixed_derivative(p, s, &state.scc_potential, 2).unwrap()
        };
        let actual = kernel([&p[0], &p[1], &p[2], &p[3]], [&s[0], &s[1], &s[2], &s[3]]);
        let reverse = kernel([&p[0], &p[2], &p[1], &p[3]], [&s[0], &s[2], &s[1], &s[3]]);
        let diagonal = kernel([&p[0], &p[1], &p[1], &p[3]], [&s[0], &s[1], &s[1], &s[3]]);

        let sym = |m: &[Matrix; 4], i, j, a: f64, b: f64| {
            m[0][(i, j)] + a * m[1][(i, j)] + b * m[2][(i, j)] + (a * b) * m[3][(i, j)]
        };
        let along = |m: &[Matrix; 4], i, j, t: f64| {
            m[0][(i, j)] + t * m[1][(i, j)] + 0.5 * t * t * m[3][(i, j)]
        };
        let q = |atom, a, b| {
            -(0..2).map(|nu| sym(&p, atom, nu, a, b) * sym(&s, atom, nu, a, b)).sum::<f64>()
        };
        let q_t = |atom, t| {
            -(0..2).map(|nu| along(&p, atom, nu, t) * along(&s, atom, nu, t)).sum::<f64>()
        };
        for atom in 0..2 {
            let h = 0.125;
            let reference = (q(atom, h, h) - q(atom, h, -h) - q(atom, -h, h) + q(atom, -h, -h))
                / (4.0 * h * h);
            let curvature = |step: f64| (q_t(atom, step) + q_t(atom, -step) - 2.0 * q_t(atom, 0.0))
                / (step * step);
            let reference_aa = (4.0 * curvature(0.5 * h) - curvature(h)) / 3.0;
            assert!(reference.abs() > 0.1 && reference_aa.abs() > 0.1);
            assert!((actual[atom] - reference).abs() < 1.0e-13);
            assert!((reverse[atom] - reference).abs() < 1.0e-13);
            assert!((diagonal[atom] - reference_aa).abs() < 1.0e-13);
        }
    }

    /// HARD gate: the `(R, R, λ)` 2n+1 route and the pairwise second-order
    /// route give the SAME post-SCF Hessian.
    ///
    /// Two different derivations of `Σ_A v_A d²q_A/dR²` — one from a mixed
    /// third derivative with one extra first-order solve, one from
    /// `3N(3N+1)/2` second-order pair responses — agreeing to the solver
    /// tolerance is what licenses the cheap route as production. The
    /// distorted water leaves no coordinate on a symmetry zero.
    #[test]
    fn the_2n1_route_reproduces_the_pair_response_route() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.03, 0.07, -0.143],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.08, 1.489, 1.136],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.04, -1.43, 1.10],
                },
            ],
            0,
        )
        .expect("water");
        let mut request = SolvationRequest::cpcmx_from_solvent_name(
            "data/parameters",
            "water",
            CpcmxMode::PostScf,
        )
        .expect("request");
        request.grid_size = 110;
        let mut options = GeneratedScfOptions::default();
        options.solvation = Some(request);
        options.include_derivative_buffers = true;
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        let config = ResponseSolverConfig::default();

        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        let cheap = correction_with_route(
            &calculator,
            &molecule,
            &options,
            &mut generated,
            true,
            &config,
            PostScfHessianRoute::TwoNPlusOne,
        )
        .expect("2n+1 route");
        let reference = correction_with_route(
            &calculator,
            &molecule,
            &options,
            &mut generated,
            true,
            &config,
            PostScfHessianRoute::PairResponse,
        )
        .expect("pair-response route");

        let n = 3 * molecule.len();
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for a in 0..n {
            for b in 0..n {
                worst = worst.max((cheap.hessian[(a, b)] - reference.hessian[(a, b)]).abs());
                scale = scale.max(reference.hessian[(a, b)].abs());
            }
        }
        let energy_gap = (cheap.energy - reference.energy).abs();
        let gradient_gap = cheap
            .gradient
            .iter()
            .zip(reference.gradient.iter())
            .flat_map(|(a, b)| (0..3).map(move |axis| (a[axis] - b[axis]).abs()))
            .fold(0.0f64, f64::max);
        println!(
            "post-SCF Hessian, 2n+1 vs pair response: max |Delta| {worst:.3e} on {scale:.3e} \
             Eh/bohr^2 (energy gap {energy_gap:.1e}, gradient gap {gradient_gap:.1e})"
        );
        assert!(scale > 1.0e-3, "the correction Hessian is numerically zero");
        assert_eq!(energy_gap, 0.0, "the two routes share the energy assembly");
        assert_eq!(
            gradient_gap, 0.0,
            "the two routes share the gradient assembly"
        );
        assert!(
            worst <= 1.0e-8 * scale.max(1.0),
            "the two routes disagree by {worst:.3e} Eh/bohr^2 on a scale of {scale:.3e}"
        );
    }
}
