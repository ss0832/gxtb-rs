// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The UNRESTRICTED strain response (v0.6.0 plan A2): the per-spin frozen
//! strain Focks `F^{(ε_I)}_σ` and the six Voigt first-order strain legs of an
//! open-shell cell on the coupled UCPHF.
//!
//! # Where `F^{(ε)}_σ` comes from
//!
//! `strain_response::strain_fock_derivatives_for_state` assembles the
//! closed-shell `F^{(ε)}` sector by sector; its module notes list what an
//! unrestricted assembly would add (the per-spin direct exchange on `P_σ`
//! with the λ chain on the TOTAL shell charges, and the magnetization channel
//! `±W m` with `dm_sh = Tr_sh((P_α − P_β) ∂S/∂ε)`). Rather than a second
//! hand assembly, `F^{(ε)}_σ` is read off the frozen-kernel Jet's PER-SPIN
//! engine (`FrozenKernelJet::spin_focks_first_order_along_direction`) seeded
//! on the engineering Voigt direction of `quartic_force::slot_direction`
//! (`CONV-VOIGT`): that engine evaluates every channel of the production
//! per-spin Fock — the shared spin-free sectors on `P_α + P_β`, the per-spin
//! exchange swap and the magnetization channel — on one Jet, and is gated
//! against the production UCPHF kernel and the nuclear spin `F_R`. The
//! strain seed is the one the closed-shell strain engines already read.
//!
//! The metric `S^{(ε)}` is spin-free; the legs read it from the SAME Jet
//! evaluation (and `tests` assert it equals the production
//! `strain_overlap_derivatives` column).
//!
//! # The legs
//!
//! `U^{ε_I,σ}` solves the coupled UCPHF with the geometry right-hand side
//! built exactly as `assembly_2np1::nuclear_first_order_legs_unrestricted`
//! builds the nuclear one — `F^{(ε)}_σ + K_σ[P^{S,α}, P^{S,β}]` with
//! `P^{S,σ}` the metric density response — and each completed leg carries
//! `P^{ε,σ}`, the full first-order spin Fock and the parallel-transported
//! `oo` block, so the unrestricted `2n+1` / `2n+2` assemblies treat a strain
//! slot exactly like a nuclear one.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use super::parallel_transport::ParallelTransport;
use crate::hessian::cpscf_uhf::{PreparedUcphfKernel, UcphfSystem};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;

use super::assembly_2np1::SolveStatus;
use super::perturbation::PerturbationId;
use super::quartic_force::{Slot, slot_direction};
use super::second_order::FirstOrderLeg;
use super::solver::{self, Amplitude, Density, ResponseSystem};
use super::solver_config::ResponseSolverConfig;

/// The per-spin frozen strain Focks and the metric, in the ENGINEERING Voigt
/// amplitude basis (`CONV-VOIGT`): entry `I` is `∂/∂v_I` along
/// `StrainBasis::Engineering::tensor_from_voigt(e_I)`.
#[derive(Clone, Debug)]
pub(crate) struct UnrestrictedStrainFock {
    pub alpha: Vec<Matrix>,
    pub beta: Vec<Matrix>,
    pub overlap: Vec<Matrix>,
}

/// `F^{(ε_I)}_σ` and `S^{(ε_I)}` for the six Voigt columns of an open-shell
/// cell.
///
/// # Errors
/// A molecule (no cell); a closed-shell state; anything the frozen-kernel
/// Jet's per-spin entry refuses (a field on a cell, solvation, the legacy
/// hardness probe).
pub(crate) fn unrestricted_strain_fock_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
) -> Result<UnrestrictedStrainFock> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "the unrestricted strain Fock derivative requires a periodic input (a cell)".into(),
        ));
    }
    let state = &generated.electronic_state;
    let (p_alpha, p_beta) = match (&state.alpha_density, &state.beta_density) {
        (Some(a), Some(b)) => (a, b),
        _ => {
            return Err(GxtbError::InvalidInput(
                "the unrestricted strain Fock derivative needs an open-shell state with both \
                 spin densities"
                    .into(),
            ));
        }
    };
    let mut total = p_alpha.clone();
    total.add_assign(p_beta)?;
    let engine =
        super::kernel_jet::FrozenKernelJet::new(calculator, molecule, options, generated, &total);
    use rayon::prelude::*;
    let columns = (0..6)
        .into_par_iter()
        .map(|voigt| {
            let direction = slot_direction(&[], Slot::Strain(voigt));
            let (mut fa, mut fb, mut s) =
                engine.spin_focks_first_order_along_direction(&direction)?;
            fa.symmetrize();
            fb.symmetrize();
            s.symmetrize();
            Ok((fa, fb, s))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut alpha = Vec::with_capacity(6);
    let mut beta = Vec::with_capacity(6);
    let mut overlap = Vec::with_capacity(6);
    for (fa, fb, s) in columns {
        alpha.push(fa);
        beta.push(fb);
        overlap.push(s);
    }
    Ok(UnrestrictedStrainFock { alpha, beta, overlap })
}

/// The six Voigt strain legs of an open-shell cell, per spin, on the caller's
/// UCPHF system (the strain counterpart of
/// `assembly_2np1::nuclear_first_order_legs_unrestricted`).
///
/// # Errors
/// As [`unrestricted_strain_fock_derivatives`]; a solver failure; a smeared
/// reference (the occupation response is plan A3).
#[allow(clippy::too_many_arguments)]
pub(crate) fn strain_first_order_legs_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    system: &UcphfSystem,
    response_system: &ResponseSystem<f64>,
    config: &ResponseSolverConfig,
) -> Result<([Vec<FirstOrderLeg>; 2], Vec<Matrix>, SolveStatus)> {
    let fock = unrestricted_strain_fock_derivatives(calculator, molecule, options, generated)?;
    let (legs, status) =
        strain_legs_from_focks(&fock, options, generated, system, response_system, config)?;
    Ok((legs, fock.overlap, status))
}

/// [`strain_first_order_legs_unrestricted`] on strain Focks the caller already
/// holds (a caller that also contracts them would build them twice).
fn strain_legs_from_focks(
    fock: &UnrestrictedStrainFock,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    system: &UcphfSystem,
    response_system: &ResponseSystem<f64>,
    config: &ResponseSolverConfig,
) -> Result<([Vec<FirstOrderLeg>; 2], SolveStatus)> {
    if generated.electronic_state.electronic_kt.is_some_and(|kt| kt > 0.0) {
        return Err(GxtbError::NotImplemented {
            feature: "the unrestricted strain legs of a smeared (kT > 0) reference (the \
                      occupation response of the strain CPHF)"
                .into(),
            stage: "finite-temperature higher-order response".into(),
        });
    }
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!("the unrestricted strain legs need {what}"))
    };
    let state = &generated.electronic_state;
    let p_alpha = state.alpha_density.clone().ok_or_else(|| missing("the α density"))?;
    let p_beta = state.beta_density.clone().ok_or_else(|| missing("the β density"))?;
    let prepared =
        PreparedUcphfKernel::new(state, &mut generated.scc_potential, options, &p_alpha, &p_beta)?;
    let mut status = SolveStatus::clean();
    let mut alpha_legs = Vec::with_capacity(6);
    let mut beta_legs = Vec::with_capacity(6);
    for voigt in 0..6 {
        let kernel = |dpa: &Matrix, dpb: &Matrix| prepared.apply(dpa, dpb);
        let s = &fock.overlap[voigt];
        let p_s_alpha = system.alpha.metric_density_response(s)?;
        let p_s_beta = system.beta.metric_density_response(s)?;
        let (k_alpha, k_beta) = kernel(&p_s_alpha, &p_s_beta)?;
        let mut known_alpha = fock.alpha[voigt].clone();
        known_alpha.add_assign(&k_alpha)?;
        let mut known_beta = fock.beta[voigt].clone();
        known_beta.add_assign(&k_beta)?;
        let rhs = system.geometry_rhs_from_fock_known(&known_alpha, &known_beta, s)?;
        let neg_rhs = rhs.scaled(-1.0);
        let solution = {
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                let (da, db) = dp.pair()?;
                let (ka, kb) = kernel(da, db)?;
                Ok(Density::unrestricted(ka, kb))
            };
            solver::solve(
                response_system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(response_system, &[&neg_rhs.alpha, &neg_rhs.beta])?,
                &format!("U^eps(voigt {voigt}), unrestricted"),
                config,
            )?
        };
        status = status.and(SolveStatus {
            converged: solution.converged,
            max_residual: solution.residual,
            iterations: solution.iterations,
        });
        let [u_alpha, u_beta]: [Matrix; 2] = solution
            .amplitudes
            .to_ov_matrices(response_system)?
            .try_into()
            .map_err(|_| missing("two spin amplitude blocks"))?;
        let mut density_alpha = system.alpha.amplitudes_to_ao_density(&u_alpha)?;
        density_alpha.add_assign(&p_s_alpha)?;
        let mut density_beta = system.beta.amplitudes_to_ao_density(&u_beta)?;
        density_beta.add_assign(&p_s_beta)?;
        let (kf_alpha, kf_beta) = kernel(&density_alpha, &density_beta)?;
        let (i, j) = crate::response::strain_frame::VOIGT_PAIRS[voigt];
        let id = PerturbationId::Strain { a: i, b: j };
        for (propagator, f_e, kf, u, density, out) in [
            (&system.alpha, &fock.alpha[voigt], kf_alpha, &u_alpha, density_alpha, &mut alpha_legs),
            (&system.beta, &fock.beta[voigt], kf_beta, &u_beta, density_beta, &mut beta_legs),
        ] {
            let norb = propagator.num_orbitals();
            let occupied = propagator.occupied_indices();
            let virtuals = propagator.virtual_indices();
            let mut fock_ao = f_e.clone();
            fock_ao.add_assign(&kf)?;
            let fock_mo = propagator.fock_to_mo(&fock_ao)?;
            let overlap_mo = propagator.fock_to_mo(s)?;
            let mut metric_oo = Matrix::zeros(occupied.len(), occupied.len());
            for (r, &a) in occupied.iter().enumerate() {
                for (c, &b) in occupied.iter().enumerate() {
                    metric_oo[(r, c)] = overlap_mo[(a, b)];
                }
            }
            let rotation_oo = ParallelTransport::first_order::<f64>(&metric_oo);
            let mut rotation = Matrix::zeros(norb, norb);
            for (r, &a) in occupied.iter().enumerate() {
                for (c, &b) in occupied.iter().enumerate() {
                    rotation[(a, b)] = rotation_oo[(r, c)];
                }
            }
            for &v in &virtuals {
                for &o in &occupied {
                    rotation[(v, o)] = u[(v, o)];
                }
            }
            out.push(FirstOrderLeg::new(propagator, id, rotation, fock_mo, overlap_mo, density)?);
        }
    }
    Ok(([alpha_legs, beta_legs], status))
}

/// The frozen pair objects of two SEEDED directions of any kind (strain,
/// nuclear pattern) on an open shell — the open-shell sibling of
/// `quartic_force::strain_frozen_pair`, and the generalization of
/// `second_order::frozen_pair_objects_unrestricted_nuclear` (which it equals
/// on two Cartesian patterns).
///
/// # Errors
/// What the frozen-kernel Jet's per-spin entry refuses; a missing slot.
pub(crate) fn frozen_pair_objects_unrestricted_seeded(
    engine: &super::kernel_jet::FrozenKernelJet<'_>,
    dir_a: &crate::jet::seed::Direction,
    dir_b: &crate::jet::seed::Direction,
    density_a: [&Matrix; 2],
    density_b: [&Matrix; 2],
) -> Result<super::second_order::FrozenPairUnrestricted> {
    let (a_alpha, a_beta) =
        engine.fock_p_seeded_directions_unrestricted(dir_a, dir_b, density_b[0], density_b[1])?;
    let (b_alpha, b_beta) =
        engine.fock_p_seeded_directions_unrestricted(dir_b, dir_a, density_a[0], density_a[1])?;
    let slot = |object: &super::kernel_jet::FockPGeometry, alpha: [u8; 2]| {
        object.derivative(alpha).cloned().ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "open-shell seeded pair: the pair object has no {alpha:?} density-derivative slot"
            ))
        })
    };
    for object in [&a_alpha, &a_beta, &b_alpha, &b_beta] {
        object.provenance.require_analytic("open-shell seeded pair objects")?;
    }
    let overlap = a_alpha.overlap_ab.clone().ok_or_else(|| {
        GxtbError::InvalidInput("open-shell seeded pair: no S^(ab)".to_string())
    })?;
    Ok(super::second_order::FrozenPairUnrestricted {
        fock: Some([a_alpha.frozen_fock([1, 1])?.clone(), a_beta.frozen_fock([1, 1])?.clone()]),
        overlap: Some(overlap),
        fock_p_a: Some([slot(&a_alpha, [1, 0])?, slot(&a_beta, [1, 0])?]),
        fock_p_b: Some([slot(&b_alpha, [1, 0])?, slot(&b_beta, [1, 0])?]),
        provenance: super::perturbation::Provenance::Analytic,
    })
}

/// The clamped-ion ELASTIC second derivative of an unrestricted cell in the
/// ENGINEERING Voigt convention (CONV-VOIGT), the open-shell sibling of
/// `strain_frozen::assemble`'s clamped block:
///
/// ```text
///   E^{(IJ)} = E^{(εε)}_frozen[P_α, P_β]
///            + Σ_σ ( Tr[F^{(I)}_σ P^{(J)}_σ] − Tr[S^{(I)} W^{(J)}_σ] )
/// ```
///
/// with the frozen block from the density-Jet functional at the converged
/// SPIN densities on the six strain directions, `F^{(I)}_σ` the frozen-density
/// per-spin strain Fock, `P^{(J)}_σ` the per-spin strain legs and `W^{(J)}_σ`
/// their energy-weighted densities; `C_IJ = (frozen + response)_IJ / V`.
/// Not symmetrized: the
/// response block is symmetric only through the interchange identity, so
/// `C_IJ = C_JI` stays a measurable gate.
///
/// # Errors
/// A molecule; a closed-shell state; a smeared reference (plan A3); every
/// solver and frozen-functional error.
pub(crate) fn clamped_ion_elastic_blocks_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
) -> Result<UnrestrictedElasticBlocks> {
    elastic_blocks_unrestricted(calculator, molecule, options, config, false)
}

/// [`clamped_ion_elastic_blocks_unrestricted`] plus the open-shell INTERNAL
/// STRAIN `Λ_{c,I} = ∂²E/∂R_c∂ε_I` (3N × 6, engineering Voigt, Eh/bohr) in the
/// post-strain Cartesian frame of the closed-shell `lambda_post`, the forces
/// at the reference and the per-spin nuclear solves' status folded into
/// `status`:
///
/// `Λ_{c,I} = E_frozen^{cI} + Σ_σ (Tr[F_σ^{(I)} P_σ^{(c)}] − Tr[S^{(I)} W_σ^{(c)}])`
///
/// with `F_σ^{(I)}` the per-spin strain Fock, `P_σ^{(c)}`/`W_σ^{(c)}` the
/// per-spin nuclear legs and `E_frozen^{cI}` the frozen functional's mixed
/// second derivative on the spin densities
/// (`strain_frozen::FrozenContext::mixed_block`).
pub(crate) fn relaxed_ion_elastic_blocks_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
) -> Result<UnrestrictedElasticBlocks> {
    elastic_blocks_unrestricted(calculator, molecule, options, config, true)
}

/// The open-shell analytic internal strain in the caller's frame (the
/// engineering Voigt basis only: the open-shell legs are seeded in it).
pub(crate) fn internal_strain_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    strain_options: &crate::elastic::internal_strain::InternalStrainOptions,
    config: &ResponseSolverConfig,
) -> Result<crate::elastic::internal_strain::InternalStrain> {
    use crate::response::strain_frame::StrainBasis;
    if strain_options.basis != StrainBasis::Engineering {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "the open-shell analytic internal strain in the {:?} Voigt basis (it is \
                 assembled in the engineering basis; convert the engineering result)",
                strain_options.basis
            ),
            stage: "periodic open-shell strain response (the unrestricted strain legs of the frozen functional)".to_string(),
        });
    }
    let blocks = relaxed_ion_elastic_blocks_unrestricted(calculator, molecule, options, config)?;
    blocks.internal_strain(strain_options.frame)
}

impl UnrestrictedElasticBlocks {
    /// `Λ` (asked for with [`relaxed_ion_elastic_blocks_unrestricted`]) in
    /// `frame`, engineering Voigt basis.
    pub(crate) fn internal_strain(
        &self,
        frame: crate::response::strain_frame::MixedDerivativeFrame,
    ) -> Result<crate::elastic::internal_strain::InternalStrain> {
        if self.lambda.is_empty() {
            return Err(GxtbError::InvalidInput(
                "these open-shell elastic blocks were assembled without Λ".to_string(),
            ));
        }
        let mut warnings = Vec::new();
        if !self.status.converged {
            warnings.push(format!(
                "WARNING [cpscf] open-shell internal strain: a leg solve did not converge (max \
                 relative residual {:.3e})",
                self.status.max_residual
            ));
        }
        super::strain_frozen::post_strain_internal_strain(
            self.lambda.clone(),
            &self.forces,
            crate::response::strain_frame::StrainBasis::Engineering,
            frame,
            self.status.converged,
            warnings,
            self.status.provenance(),
        )
    }
}

fn elastic_blocks_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    with_mixed: bool,
) -> Result<UnrestrictedElasticBlocks> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the unrestricted elastic second derivative requires a periodic input (a cell)".into(),
        )
    })?;
    let volume = cell.volume();
    let mut scf = crate::nn::path::fitted(options, molecule)?;
    scf.include_derivative_buffers = true;
    let (point, mut generated) = if with_mixed {
        let (point, generated) = calculator.calculate_with_generated_state(molecule, scf.clone())?;
        (Some(point), generated)
    } else {
        (None, calculator.generate_scf_state(molecule, scf.clone())?)
    };
    if !matches!(
        generated.reference_class(),
        crate::integrals::ReferenceClass::Unrestricted { .. }
    ) {
        return Err(GxtbError::InvalidInput(
            "the unrestricted elastic second derivative needs an unrestricted state".into(),
        ));
    }
    let forces: Vec<[f64; 3]> = point
        .map(|point| point.gradient.iter().map(|g| [-g[0], -g[1], -g[2]]).collect())
        .unwrap_or_default();
    let system = super::assembly_2np1::unrestricted_system(&generated)?;
    let response_system = ResponseSystem::molecular_unrestricted(&system)?;
    let fock = unrestricted_strain_fock_derivatives(calculator, molecule, &scf, &generated)?;
    let (legs, mut status) =
        strain_legs_from_focks(&fock, &scf, &mut generated, &system, &response_system, config)?;
    let overlaps = &fock.overlap;
    let nuclear = if with_mixed {
        let (legs, nuclear_status) = super::assembly_2np1::nuclear_first_order_legs_unrestricted(
            calculator,
            molecule,
            &scf,
            &mut generated,
            &system,
            &response_system,
            config,
        )?;
        status = status.and(nuclear_status);
        Some(legs)
    } else {
        None
    };
    let missing = |what: &str| GxtbError::InvalidInput(format!("the {what} density is missing"));
    let state = &generated.electronic_state;
    let p_alpha = state.alpha_density.clone().ok_or_else(|| missing("α"))?;
    let p_beta = state.beta_density.clone().ok_or_else(|| missing("β"))?;
    let mut total = p_alpha.clone();
    total.add_assign(&p_beta)?;
    let context =
        super::strain_frozen::FrozenContext::gather(calculator, molecule, &scf, &generated, &total)?;
    let directions = crate::jet::builder::JetDirections::new(
        (0..6).map(|voigt| slot_direction(&[], Slot::Strain(voigt))).collect(),
        2,
    )?;
    let geometry = context.seed().seed::<6, 2, 28>(&directions)?;
    let (alpha, beta) = context.spin_density_jets::<6, 2, 28>(&[])?;
    let frozen_energy = context.on_seed_with_spin_densities(&geometry, &alpha, &beta)?;
    let frozen = frozen_energy.total.hessian();
    let first = frozen_energy.total.gradient();
    let weighted: [Vec<Matrix>; 2] = [
        legs[0]
            .iter()
            .map(|leg| super::assembly_2np1::first_order_energy_weighted_density(&system.alpha, leg))
            .collect::<Result<_>>()?,
        legs[1]
            .iter()
            .map(|leg| super::assembly_2np1::first_order_energy_weighted_density(&system.beta, leg))
            .collect::<Result<_>>()?,
    ];
    let mut response = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut value = 0.0;
            for (spin, f) in [&fock.alpha[i], &fock.beta[i]].into_iter().enumerate() {
                value += f.trace_product(&legs[spin][j].density)?
                    - overlaps[i].trace_product(&weighted[spin][j])?;
            }
            response[i][j] = value;
        }
    }
    let mut lambda = Vec::new();
    if let Some(nuclear) = &nuclear {
        let nuclear_weighted: [Vec<Matrix>; 2] = [
            nuclear[0]
                .iter()
                .map(|leg| super::assembly_2np1::first_order_energy_weighted_density(&system.alpha, leg))
                .collect::<Result<_>>()?,
            nuclear[1]
                .iter()
                .map(|leg| super::assembly_2np1::first_order_energy_weighted_density(&system.beta, leg))
                .collect::<Result<_>>()?,
        ];
        lambda = context.mixed_block(
            crate::response::strain_frame::StrainBasis::Engineering,
            |geometry| {
                let (alpha, beta) = context.spin_density_jets::<3, 2, 10>(&[])?;
                context.on_seed_with_spin_densities(geometry, &alpha, &beta)
            },
        )?;
        for (c, row) in lambda.iter_mut().enumerate() {
            for (i, value) in row.iter_mut().enumerate() {
                for (spin, f) in [&fock.alpha[i], &fock.beta[i]].into_iter().enumerate() {
                    *value += f.trace_product(&nuclear[spin][c].density)?
                        - overlaps[i].trace_product(&nuclear_weighted[spin][c])?;
                }
            }
        }
    }
    Ok(UnrestrictedElasticBlocks { frozen, response, first, volume, status, lambda, forces })
}

/// The two `2n+1` blocks of the open-shell clamped-ion elastic second
/// derivative (engineering Voigt, Eh) with the frozen first derivative
/// (`V σ_I`), the cell volume and the strain solves' status.
#[derive(Clone, Debug)]
pub(crate) struct UnrestrictedElasticBlocks {
    pub(crate) frozen: [[f64; 6]; 6],
    pub(crate) response: [[f64; 6]; 6],
    pub(crate) first: [f64; 6],
    pub(crate) volume: f64,
    pub(crate) status: SolveStatus,
    /// `Λ_{c,I}` (post-strain Cartesian frame), empty unless asked for.
    pub(crate) lambda: Vec<[f64; 6]>,
    /// The forces at the reference (Eh/bohr), empty unless `Λ` was asked for.
    pub(crate) forces: Vec<[f64; 3]>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// The NH2 radical in a compact triclinic cell (the open-shell periodic
    /// fixture of `tests/analytic_open_shell_periodic.rs`).
    fn radical_cell() -> Molecule {
        let atom = |z: u8, position: [f64; 3]| Atom { atomic_number: z, position };
        Molecule::with_charge_and_multiplicity(
            vec![atom(7, [0.0, 0.0, 0.0]), atom(1, [1.50, 0.05, 1.20]), atom(1, [-1.46, 0.10, 1.25])],
            0,
            2,
        )
        .expect("NH2")
        .with_cell(
            crate::periodic::Lattice::new([[7.5, 0.0, 0.0], [0.3, 7.6, 0.0], [-0.2, 0.25, 7.4]])
                .expect("cell"),
        )
    }

    fn options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options.scf.residual_tolerance = 1.0e-10;
        options.include_derivative_buffers = true;
        options
    }

    fn strained(molecule: &Molecule, voigt: usize, h: f64) -> Molecule {
        let mut amplitudes = [0.0; 6];
        amplitudes[voigt] = h;
        let strain = crate::response::strain_frame::StrainBasis::Engineering.tensor_from_voigt(&amplitudes);
        crate::elastic::strained_molecule(molecule, &strain).expect("strained")
    }

    fn max_diff(a: &Matrix, b: &Matrix) -> f64 {
        a.sub(b).expect("shape").max_abs()
    }

    /// The per-spin Focks at FROZEN `(P_α, P_β)` on the geometry of
    /// `generated`, free of the last SCF cycle's residual: `h_core + G_σ` with
    /// `h_core = H0 + H_aniso` (the closed-shell strain gate's reference,
    /// `strain_response::tests::frozen_fock_strain_gate`) and `G_σ` the
    /// production per-spin nonlinear Fock. (`frozen_density_spin_focks_at`
    /// extracts `h_core` as `F_conv − G_conv`, which carries that residual,
    /// ~1e-9, divided by `2h` into the difference.) Pinned at the base
    /// geometry against the stored spin Focks.
    fn residual_free_spin_focks(
        generated: &mut GeneratedScfState,
        pa: &Matrix,
        pb: &Matrix,
    ) -> (Matrix, Matrix) {
        let mut h = generated.electronic_state.h0_hamiltonian.clone().expect("H0");
        if let Some(anisotropy) = generated.electronic_state.h0_anisotropy.as_ref() {
            h.add_assign(anisotropy).unwrap();
        }
        let (ga, gb) =
            crate::hessian::cpscf_uhf::unrestricted_spin_g_focks(&mut generated.scc_potential, pa, pb).unwrap();
        let mut fa = h.clone();
        fa.add_assign(&ga).unwrap();
        let mut fb = h;
        fb.add_assign(&gb).unwrap();
        (fa, fb)
    }

    /// `F^{(ε_I)}_σ` against the Richardson central difference of the
    /// residual-free per-spin Focks at FROZEN `(P_α, P_β)` on strained cells,
    /// for two normal and two shear columns, and `S^{(ε_I)}` against the
    /// production `strain_overlap_derivatives` column (exact, `1e-10`).
    ///
    /// The steps and tolerances are those of the closed-shell gate
    /// (`strain_response::tests::strain_fock_derivatives_match_the_frozen_fock_finite_difference`):
    /// 2.4 %, 1.2 % and 0.6 % strains with two Richardson levels, because the production Fock's AES multipole
    /// map is rebuilt at every strained geometry and carries per-probe jumps
    /// of order `1e-7` that a smaller step divides into the quotient (measured
    /// here: `h = 1e-4` gives a spin-INDEPENDENT `1.8e-5` scaled deviation, the
    /// same in both channels — the reference's floor, not the spin channels).
    ///
    /// Two statements. (1) The SPIN SPLIT `F^α − F^β` — every channel this
    /// module adds, the shared sectors cancelling identically on both sides —
    /// against the split of the reference to `1e-7` of its size. (2) Each
    /// spin matrix to the closed-shell gate's `5e-6` of the scale, in both
    /// configurations: on this cell the normal-strain columns carry a
    /// deviation of `1.1e-6` absolute (`2.5e-6` scaled) that is EQUAL in α and
    /// β, does not shrink under a second Richardson level, and is present with
    /// AES off — a spin-free part of the frozen strain Fock against this
    /// oracle, of the size the closed-shell gate itself records (`8.7e-7` at
    /// AES off on its water cell), not a spin channel.
    #[test]
    fn the_unrestricted_strain_focks_match_frozen_density_differences() {
        let calc = calculator();
        let molecule = radical_cell();
        for (aes, bound) in [(false, 5e-6), (true, 5e-6)] {
            let mut opts = options();
            opts.include_aes = aes;
            let generated = calc.generate_scf_state(&molecule, opts.clone()).expect("scf");
            let state = &generated.electronic_state;
            let pa = state.alpha_density.clone().expect("open shell");
            let pb = state.beta_density.clone().expect("open shell");
            {
                let mut base = generated.clone();
                let (fa, fb) = residual_free_spin_focks(&mut base, &pa, &pb);
                let pin = max_diff(&fa, state.alpha_fock.as_ref().unwrap())
                    .max(max_diff(&fb, state.beta_fock.as_ref().unwrap()));
                eprintln!("[aes {aes}] residual-free spin Fock pin at the base geometry: {pin:.3e}");
                assert!(pin <= 1e-6, "the reference is of a different operator ({pin:e})");
            }
            let analytic = unrestricted_strain_fock_derivatives(&calc, &molecule, &opts, &generated)
                .expect("F^eps");
            let production_s = crate::response::strain_response::strain_overlap_derivatives_for_state(
                &calc, &molecule, &opts, &generated,
            )
            .expect("S^eps");
            let mut worst = 0.0f64;
            for voigt in [0usize, 2, 3, 5] {
                let s_production = production_s
                    .voigt(crate::response::strain_frame::StrainBasis::Engineering, voigt)
                    .expect("voigt");
                let s_error = max_diff(&analytic.overlap[voigt], &s_production);
                assert!(s_error <= 1e-10 * s_production.max_abs().max(1.0), "S^eps {voigt}: {s_error:e}");
                let fd = |h: f64| {
                    let mut plus =
                        calc.generate_scf_state(&strained(&molecule, voigt, h), opts.clone()).unwrap();
                    let mut minus =
                        calc.generate_scf_state(&strained(&molecule, voigt, -h), opts.clone()).unwrap();
                    let (fa_p, fb_p) = residual_free_spin_focks(&mut plus, &pa, &pb);
                    let (fa_m, fb_m) = residual_free_spin_focks(&mut minus, &pa, &pb);
                    (
                        fa_p.sub(&fa_m).unwrap().scaled(1.0 / (2.0 * h)),
                        fb_p.sub(&fb_m).unwrap().scaled(1.0 / (2.0 * h)),
                    )
                };
                // Two Richardson levels over 2.4 %, 1.2 %, 0.6 % (`h²` and
                // `h⁴` eliminated): the one-level quotient at these steps
                // still carries an `O(h⁴)` remainder of ~1e-6 of the scale.
                let (fa1, fb1) = fd(2.4e-2);
                let (fa2, fb2) = fd(1.2e-2);
                let (fa3, fb3) = fd(6.0e-3);
                let rich = |c: &Matrix, f: &Matrix, k: f64| {
                    f.scaled(k / (k - 1.0)).sub(&c.scaled(1.0 / (k - 1.0))).unwrap()
                };
                let ra = rich(&rich(&fa1, &fa2, 4.0), &rich(&fa2, &fa3, 4.0), 16.0);
                let rb = rich(&rich(&fb1, &fb2, 4.0), &rich(&fb2, &fb3, 4.0), 16.0);
                eprintln!(
                    "[aes {aes}] voigt {voigt}: one-level |F^a - FD| {:.3e}",
                    max_diff(&analytic.alpha[voigt], &rich(&fa2, &fa3, 4.0))
                );
                let scale = ra.max_abs().max(rb.max_abs());
                let ea = max_diff(&analytic.alpha[voigt], &ra);
                let eb = max_diff(&analytic.beta[voigt], &rb);
                let spin_split = analytic.alpha[voigt].sub(&analytic.beta[voigt]).unwrap().max_abs();
                eprintln!(
                    "[aes {aes}] voigt {voigt}: |F^a - FD| {ea:.3e}, |F^b - FD| {eb:.3e}, scale \
                     {scale:.3e}, |F^a - F^b| {spin_split:.3e}, S {s_error:.2e}"
                );
                assert!(spin_split > 1e-4, "the magnetization channel is vacuous on this fixture");
                // The spin channels this module adds (the per-spin exchange
                // swap and `±W m`) live ENTIRELY in `F^α − F^β`: the shared
                // spin-free sectors cancel there identically, in the analytic
                // matrices and in the reference alike.
                let split_fd = ra.sub(&rb).unwrap();
                let split_error = max_diff(&analytic.alpha[voigt].sub(&analytic.beta[voigt]).unwrap(), &split_fd);
                eprintln!(
                    "[aes {aes}] voigt {voigt}: |(F^a - F^b) - FD| {split_error:.3e} on {:.3e}",
                    split_fd.max_abs()
                );
                assert!(
                    split_error <= 1e-7 * split_fd.max_abs(),
                    "[aes {aes}] voigt {voigt}: spin split error {split_error:e}"
                );
                worst = worst.max(ea / scale).max(eb / scale);
            }
            eprintln!("[aes {aes}] worst scaled deviation {worst:.3e} (bound {bound:.0e})");
            assert!(worst <= bound, "[aes {aes}] relative F^eps error {worst:e}");
        }
    }

    /// The legs' `P^{ε,σ}` is the total strain derivative of the converged
    /// spin densities (fixed AO labels): against the central difference of
    /// the SCF densities on strained cells. The tolerance carries the SCF
    /// noise of the reference (`density_tolerance 1e-10` over `2h = 2e-3`).
    #[test]
    fn the_unrestricted_strain_legs_are_the_density_derivatives() {
        let calc = calculator();
        let molecule = radical_cell();
        let opts = options();
        let mut generated = calc.generate_scf_state(&molecule, opts.clone()).expect("scf");
        let system = super::super::assembly_2np1::unrestricted_system(&generated).expect("system");
        let response_system = ResponseSystem::molecular_unrestricted(&system).expect("response system");
        let ([alpha, beta], _, status) = strain_first_order_legs_unrestricted(
            &calc,
            &molecule,
            &opts,
            &mut generated,
            &system,
            &response_system,
            &ResponseSolverConfig::default(),
        )
        .expect("legs");
        assert!(status.converged);
        let h = 1e-3;
        for voigt in [1usize, 4] {
            let plus = calc.generate_scf_state(&strained(&molecule, voigt, h), opts.clone()).unwrap();
            let minus = calc.generate_scf_state(&strained(&molecule, voigt, -h), opts.clone()).unwrap();
            let d = |g: &GeneratedScfState, a: bool| {
                let st = &g.electronic_state;
                if a { st.alpha_density.clone().unwrap() } else { st.beta_density.clone().unwrap() }
            };
            let fd_a = d(&plus, true).sub(&d(&minus, true)).unwrap().scaled(1.0 / (2.0 * h));
            let fd_b = d(&plus, false).sub(&d(&minus, false)).unwrap().scaled(1.0 / (2.0 * h));
            let ea = max_diff(&alpha[voigt].density, &fd_a);
            let eb = max_diff(&beta[voigt].density, &fd_b);
            let scale = fd_a.max_abs().max(fd_b.max_abs());
            eprintln!("voigt {voigt}: |P^a - FD| {ea:.3e}, |P^b - FD| {eb:.3e}, scale {scale:.3e}");
            assert!(ea.max(eb) <= 1e-5 * scale.max(1e-2), "P^eps error {} on scale {scale}", ea.max(eb));
        }
    }

    /// The typed refusals: a molecule, a closed-shell cell.
    /// The RATE gate of `strain_response`'s derivation ledger: in the spin
    /// split `F^{(ε)}_α − F^{(ε)}_β` the shared rows cancel and both
    /// survivors (`2 K'_direct[P_α − P_β]` and the product rule on the spin
    /// potential) are exactly first order in the magnetization. Scaling
    /// `(P_α − P_β) → t (P_α − P_β)` at fixed `P_α + P_β` must therefore scale
    /// the split as `t¹`: the measured exponent between `t = 1, ½, ¼` must be
    /// 1, and the split at `t = 1` must be the converged state's (non-vacuity:
    /// a split of zero, a quadratic sector or a missing product-rule leg moves
    /// the exponent by far more than the bound). Bound: the exponent within
    /// 1e-8 of 1 (the split is linear in `t` to rounding: every term is a
    /// linear map of the density at fixed geometry), the split norm above 1e-3.
    #[test]
    fn the_unrestricted_strain_fock_split_is_first_order_in_the_magnetization() {
        let calc = calculator();
        let molecule = radical_cell();
        let opts = options();
        let generated = calc.generate_scf_state(&molecule, opts.clone()).expect("UHF cell");
        let pa = generated.electronic_state.alpha_density.clone().expect("α");
        let pb = generated.electronic_state.beta_density.clone().expect("β");
        let split_at = |t: f64| -> Vec<Matrix> {
            let mut sum = pa.clone();
            sum.add_assign(&pb).unwrap();
            let half = sum.scaled(0.5);
            let delta = pa.sub(&pb).unwrap().scaled(0.5 * t);
            let mut state = generated.clone();
            let mut alpha = half.clone();
            alpha.add_assign(&delta).unwrap();
            let mut beta = half;
            beta.add_scaled_assign(&delta, -1.0).unwrap();
            state.electronic_state.alpha_density = Some(alpha);
            state.electronic_state.beta_density = Some(beta);
            let focks = unrestricted_strain_fock_derivatives(&calc, &molecule, &opts, &state)
                .expect("strain Focks");
            (0..6).map(|v| focks.alpha[v].sub(&focks.beta[v]).unwrap()).collect()
        };
        let splits = [split_at(1.0), split_at(0.5), split_at(0.25)];
        let norm = |m: &Matrix| m.max_abs();
        let reference = unrestricted_strain_fock_derivatives(&calc, &molecule, &opts, &generated)
            .expect("strain Focks");
        let mut largest = 0.0f64;
        for v in 0..6 {
            let direct = reference.alpha[v].sub(&reference.beta[v]).unwrap();
            assert!(max_diff(&direct, &splits[0][v]) <= 1e-12 * (1.0 + norm(&direct)), "t = 1 is the state");
            largest = largest.max(norm(&splits[0][v]));
            if norm(&splits[0][v]) < 1e-6 {
                continue;
            }
            for k in 0..2 {
                let ratio = norm(&splits[k][v]) / norm(&splits[k + 1][v]);
                let exponent = ratio.log2();
                eprintln!("voigt {v}: |split| ratio t/(t/2) = {ratio:.12}, exponent {exponent:.3e}");
                assert!((exponent - 1.0).abs() <= 1e-8, "voigt {v}: exponent {exponent}");
                // Linear, not only of degree one in norm: the halved split is
                // exactly half of the matrix.
                let half = splits[k][v].scaled(0.5);
                assert!(max_diff(&half, &splits[k + 1][v]) <= 1e-11 * norm(&splits[k][v]));
            }
        }
        assert!(largest > 1e-3, "vacuous: the largest split is {largest:.3e}");
    }

    /// The open-shell elastic blocks on a CLOSED-shell state run through the
    /// unrestricted loop (`force_unrestricted`, `P_α = P_β`): every
    /// spin-resolved term must sum to the restricted analytic tensor's
    /// blocks (`strain_frozen::analytic_clamped_ion_elastic_report`, an
    /// independent assembly over the total density). This fixes the spin
    /// factors and the CONV-VOIGT amplitude map; the magnetization sectors
    /// are zero here and are gated by the rate test above and the stress
    /// difference below. Bound: 1e-8 of the largest block entry (two solves to
    /// relative residual 1e-10 and two frozen evaluations of one functional).
    #[test]
    fn the_unrestricted_elastic_blocks_of_a_closed_shell_are_the_restricted_ones() {
        let calc = calculator();
        let anion = Molecule::with_charge_and_multiplicity(radical_cell().atoms().to_vec(), -1, 1)
            .expect("NH2-")
            .with_cell(radical_cell().cell().expect("cell").clone());
        let restricted = crate::response::strain_frozen::analytic_clamped_ion_elastic_report(
            &calc,
            &anion,
            &options(),
            crate::response::strain_frame::StrainBasis::Engineering,
            &ResponseSolverConfig::default(),
        )
        .expect("restricted analytic C");
        let mut forced = options();
        forced.force_unrestricted = true;
        let blocks = clamped_ion_elastic_blocks_unrestricted(
            &calc,
            &anion,
            &forced,
            &ResponseSolverConfig::default(),
        )
        .expect("unrestricted blocks");
        let (frozen, response, status) = (blocks.frozen, blocks.response, blocks.status);
        assert!(status.converged);
        let scale = restricted
            .frozen
            .iter()
            .chain(restricted.response.iter())
            .flatten()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        let mut worst = [0.0f64; 2];
        for i in 0..6 {
            for j in 0..6 {
                worst[0] = worst[0].max((frozen[i][j] - restricted.frozen[i][j]).abs());
                worst[1] = worst[1].max((response[i][j] - restricted.response[i][j]).abs());
            }
        }
        eprintln!(
            "forced-UHF elastic blocks vs restricted: frozen {:.3e}, response {:.3e} on scale {scale:.3e}",
            worst[0], worst[1]
        );
        assert!(scale > 1e-2, "vacuous ({scale:.3e})");
        assert!(worst[0] <= 1e-8 * scale && worst[1] <= 1e-8 * scale);
    }

    /// The open-shell internal strain `Λ` of a CLOSED shell solved
    /// unrestricted is the restricted `lambda_post` (same frame, same basis),
    /// and the forced-UHF run's clamped blocks are unchanged by asking for it.
    #[test]
    fn the_unrestricted_internal_strain_of_a_closed_shell_is_the_restricted_one() {
        let calc = calculator();
        let anion = Molecule::with_charge_and_multiplicity(radical_cell().atoms().to_vec(), -1, 1)
            .expect("NH2-")
            .with_cell(radical_cell().cell().expect("cell").clone());
        let restricted = crate::response::strain_frozen::analytic_lambda_post(
            &calc,
            &anion,
            &options(),
            &ResponseSolverConfig::default(),
        )
        .expect("restricted Λ");
        let mut forced = options();
        forced.force_unrestricted = true;
        let blocks = relaxed_ion_elastic_blocks_unrestricted(
            &calc,
            &anion,
            &forced,
            &ResponseSolverConfig::default(),
        )
        .expect("unrestricted Λ");
        assert!(blocks.status.converged);
        assert_eq!(blocks.lambda.len(), restricted.len());
        assert_eq!(blocks.forces.len(), anion.len());
        let scale = restricted.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
        let worst = blocks
            .lambda
            .iter()
            .zip(&restricted)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0.0f64, f64::max);
        eprintln!("forced-UHF Λ vs restricted: {worst:.3e} on scale {scale:.3e}");
        assert!(scale > 1e-2, "vacuous ({scale:.3e})");
        assert!(worst <= 1e-8 * scale, "{worst:.3e}");
    }

    /// The open-shell clamped-ion `C` against the central difference of the
    /// analytic periodic STRESS of the open-shell cell through the per-probe
    /// frame transform `G(ε) = V(ε)σ(ε)(1+ε)⁻¹` (`tests/internal_strain.rs`'s
    /// `frame_corrected_elastic_reference`, whose `T̃ = (1/V₀)∂E/∂ε` makes the
    /// difference the second energy derivative), Richardson over `h, h/2`.
    /// Bound: 2e-5 of max |C|. Design §7 bounds the closed-shell analytic
    /// tensor against this reference at 2e-5 Eh/bohr³ ABSOLUTE; this cell's
    /// tensor is soft (max |C| 2.6e-3), so the bound is taken relative and is
    /// far tighter than the design's. Measured: 1.5e-8 absolute (5.8e-6
    /// relative), spread evenly over all 36 entries including the 1e-6 ones,
    /// i.e. the per-probe stress noise divided by `2h`, not a missing term.
    #[test]
    #[ignore = "runtime: 24 open-shell periodic stress SCFs; run explicitly"]
    fn the_unrestricted_elastic_tensor_matches_the_frame_corrected_stress_difference() {
        let calc = calculator();
        let molecule = radical_cell();
        let opts = options();
        let blocks = clamped_ion_elastic_blocks_unrestricted(
            &calc,
            &molecule,
            &opts,
            &ResponseSolverConfig::default(),
        )
        .expect("unrestricted blocks");
        let (frozen, response, volume, status) =
            (blocks.frozen, blocks.response, blocks.volume, blocks.status);
        assert!(status.converged);
        let analytic: [[f64; 6]; 6] =
            std::array::from_fn(|i| std::array::from_fn(|j| (frozen[i][j] + response[i][j]) / volume));
        let reference_volume = volume;
        let tilde = |component: usize, h: f64| -> [f64; 6] {
            let mut amplitudes = [0.0; 6];
            amplitudes[component] = h;
            let strain =
                crate::response::strain_frame::StrainBasis::Engineering.tensor_from_voigt(&amplitudes);
            let probe = crate::elastic::strained_molecule(&molecule, &strain).expect("probe");
            let mut stress_opts = opts.clone();
            stress_opts.include_derivative_buffers = false;
            let sigma = crate::calculator::periodic_stress(&calc, &probe, &stress_opts, 1.0e-3)
                .expect("open-shell stress");
            let mut f = strain;
            for axis in 0..3 {
                f[axis][axis] += 1.0;
            }
            let det = f[0][0] * (f[1][1] * f[2][2] - f[1][2] * f[2][1])
                - f[0][1] * (f[1][0] * f[2][2] - f[1][2] * f[2][0])
                + f[0][2] * (f[1][0] * f[2][1] - f[1][1] * f[2][0]);
            let inv = |r: usize, c: usize| {
                let (r1, r2) = ((c + 1) % 3, (c + 2) % 3);
                let (c1, c2) = ((r + 1) % 3, (r + 2) % 3);
                (f[r1][c1] * f[r2][c2] - f[r1][c2] * f[r2][c1]) / det
            };
            let mut g = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        g[i][j] += det * reference_volume * sigma[i][k] * inv(k, j);
                    }
                }
            }
            let s = 1.0 / reference_volume;
            [
                s * g[0][0],
                s * g[1][1],
                s * g[2][2],
                s * 0.5 * (g[1][2] + g[2][1]),
                s * 0.5 * (g[0][2] + g[2][0]),
                s * 0.5 * (g[0][1] + g[1][0]),
            ]
        };
        let h = 2.0e-3;
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for component in 0..6 {
            let (p1, m1) = (tilde(component, h), tilde(component, -h));
            let (p2, m2) = (tilde(component, 0.5 * h), tilde(component, -0.5 * h));
            for row in 0..6 {
                let fd_h = (p1[row] - m1[row]) / (2.0 * h);
                let fd_half = (p2[row] - m2[row]) / h;
                let reference = (4.0 * fd_half - fd_h) / 3.0;
                let value = analytic[row][component];
                eprintln!("C[{row}][{component}]: analytic {value:+.10e}, reference {reference:+.10e}");
                worst = worst.max((value - reference).abs());
                scale = scale.max(value.abs());
            }
        }
        let asymmetry = (0..6)
            .flat_map(|i| (0..6).map(move |j| (i, j)))
            .fold(0.0f64, |m, (i, j)| m.max((analytic[i][j] - analytic[j][i]).abs()));
        eprintln!(
            "open-shell analytic C vs the frame-corrected stress difference: worst {worst:.3e} on \
             scale {scale:.3e}; interchange asymmetry {asymmetry:.3e}"
        );
        assert!(scale > 1e-4, "vacuous ({scale:.3e})");
        assert!(worst <= 2e-5 * scale, "{worst:.3e} > 2e-5 × {scale:.3e}");
        assert!(asymmetry <= 1e-8 * scale, "interchange asymmetry {asymmetry:.3e}");
    }

    #[test]
    fn the_unrestricted_strain_focks_refuse_a_molecule_and_a_closed_shell() {
        let calc = calculator();
        let opts = options();
        let atom = |z: u8, position: [f64; 3]| Atom { atomic_number: z, position };
        let molecule =
            Molecule::with_charge_and_multiplicity(vec![atom(7, [0.0; 3]), atom(1, [1.9, 0.0, 0.1]), atom(1, [-0.4, 1.8, 0.0])], 0, 2)
                .unwrap();
        let generated = calc.generate_scf_state(&molecule, opts.clone()).unwrap();
        assert!(matches!(
            unrestricted_strain_fock_derivatives(&calc, &molecule, &opts, &generated),
            Err(GxtbError::InvalidInput(_))
        ));
        let water = Molecule::new(
            vec![atom(8, [0.0; 3]), atom(1, [1.4, 1.1, 0.0]), atom(1, [-1.5, 1.0, 0.1])],
            0,
        )
        .unwrap()
        .with_cell(crate::periodic::Lattice::new([[7.0, 0.0, 0.0], [0.0, 7.2, 0.0], [0.0, 0.0, 7.1]]).unwrap());
        let closed = calc.generate_scf_state(&water, opts.clone()).unwrap();
        assert!(matches!(
            unrestricted_strain_fock_derivatives(&calc, &water, &opts, &closed),
            Err(GxtbError::InvalidInput(_))
        ));
    }
}

