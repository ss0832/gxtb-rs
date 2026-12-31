// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The OPEN-SHELL mixed fourth-derivative engine (the open-shell frozen-kernel engine, fourth increment):
//! `Φ = ∂⁴E/∂t_a∂t_b∂t_c∂t_d` over displacement patterns and uniform-field
//! axes on an UNRESTRICTED reference — the quartic force constants and the
//! hyper-Raman derivatives of an open shell. Reached through
//! [`super::quartic_force::analytic_fourth_derivatives_along`] when the SCF
//! produced spin densities; the Cartesian, pattern and hyper-Raman entries
//! therefore route open shells here with no code of their own.
//!
//! # Structure: the closed-shell engine spin block by spin block, the scalars once
//!
//! Every object of the closed-shell engine has a per-spin sibling, and the
//! `2n+2` assembly is a sum of traces over spin blocks, so
//! `E^{(abcd)} = Σ_σ [the closed-shell assembly on spin σ's objects]` with
//! the explicit-λ scalars (theory §6.2's `|Λ| ≥ 1` lines, the constraint
//! traces, the frozen pieces of the three pairing functionals) — single
//! numbers of the whole tuple, delivered by the open-shell density-Jet frozen
//! functional already `Σ_σ` — added ONCE ([`fourth_derivative_unrestricted`]
//! puts them on the α copy and zeroes them on the β copy, exactly as
//! `third_derivative_unrestricted` does one order lower).
//!
//! - **Legs per spin**: the `3N` coupled-UCPHF nuclear legs
//!   (`nuclear_first_order_legs_unrestricted`, combined into pattern legs
//!   per spin) and the three UCPHF field legs
//!   (`field_first_order_legs_unrestricted`).
//! - **Pairs per spin** (`second_order_pair_response_unrestricted`, one
//!   coupled solve per distinct unordered slot pair) on the open-shell frozen
//!   pair objects: `(R, R)` from the open-shell frozen-kernel engine
//!   ([`frozen_pair_objects_unrestricted_nuclear`]); `(R, F)` with the
//!   spin-free mixed column `F^{(RF)}_frozen` (production's `F_R` builder at
//!   the unit field, [`MixedFieldGeometry`]) and the per-spin
//!   `F^{(R)}_P[P^F]` read off the engine's `[1,0]` slot
//!   (`F^{(F)}_P[P^R] = 0`: the field operator is `P`-independent);
//!   `(F, F)` the proven zeros. Each pair is completed per spin (the full
//!   `F^{(ab)}_σ = g_σ[P^a,P^b] + K_σ[P^{(ab)}_α, P^{(ab)}_β] + frozen`, the
//!   multiplier `ε^{(ab)}_{o,σ}`), its `P^{(ij)}_{UU,σ}` carries the COUPLED
//!   kernel action `K_σ[P_{UU,α}, P_{UU,β}]`, and its variation `x^{(ij)}_σ`
//!   carries `𝐅^δ_σ = C_σᴴ K_σ[P^δ_α, P^δ_β] C_σ`.
//! - **Frozen scalars**: `quartic_force`'s term list (theory §6.2/§6.3),
//!   term for term, with the per-spin densities on the Jet variables
//!   (`spin_density_jets` / `on_seed_with_spin_densities`) and the
//!   energy-weighted objects SPIN-SUMMED (`W = Σ_σ W_σ`) against the
//!   spin-free metric derivatives.
//! - **Kernels**: `g_σ[X, Y]` from `unrestricted_g_bilinear` (the per-spin
//!   exchange swap, the charge family on the total directions);
//!   `h_σ[X, Y, Z] = h[X_tot, Y_tot, Z_tot]` — the non-zero `h` channels are
//!   the charge family (registry degree ≥ 4 or `None`), spin-free on the
//!   total direction; the unified exchange is CUBIC in `P` and the spin
//!   channel QUADRATIC (`E_spin = ½mᵀWm`), so their fourth density
//!   derivatives vanish for every spin — the same statement
//!   `fourth_kernel` makes for the closed shell, now per spin.
//!
//! # What the gate measures (`tests/analytic_quartic_uhf.rs`)
//!
//! `Φ_abc,d` of a distorted NH₂ doublet against the Richardson difference
//! of the open-shell ANALYTIC cubic force constants along `d`, the
//! permutation asymmetry of the unsymmetrized assembly, the translational
//! sum rule; `∂β/∂R` of the same radical against the Richardson difference
//! of the open-shell analytic `β`. Nothing is symmetrized.
//!
//! # Refusals
//!
//! Everything the closed-shell engine refuses (a field or strain slot on a
//! cell, an unconverged response under the default policy) plus what the
//! open-shell
//! frozen-kernel engine refuses by name (implicit solvation, NN shifts, a
//! non-unified exchange) — typed, never a zero.

use std::collections::HashMap;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::OccVirtResponsePropagator;
use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::jet::builder::{JetDirections, MaterializeMask, MatrixKind, contract};
use crate::jet::seed::Direction;
use crate::matrix::Matrix;
use crate::molecule::Molecule;

use super::assembly_2np1::{
    SecondOrderPairObjects, SolveStatus, UnrestrictedFieldParts, density_uu_core,
    energy_weighted_first_core, energy_weighted_uu_core, field_first_order_legs_unrestricted,
    first_order_energy_weighted_density, nuclear_first_order_legs_unrestricted, scale_columns,
    second_order_multiplier, to_ao, unrestricted_system,
};
use super::assembly_2np2::{
    FourthOrderFrozen, NuclearFrozenScalars, PAIRINGS, SLOT_PAIRS, UuBlock, VariationObjects,
    fourth_derivative_unrestricted,
};
use super::fourth_kernel::unrestricted_h_trilinear;
use super::kernel_jet::{FockPGeometry, FrozenKernelJet};
use super::perturbation::{
    MixedFieldGeometry, PerturbationId, Provenance, unit_pattern_coordinate,
};
use super::polarizability::{
    field_coupling_operators, static_polarizability_and_response_with_config,
};
use super::quartic_force::{
    AnalyticQuarticOptions, FROZEN_PAIR_WORK_BYTES_PER_AO_PAIR, QuarticEvaluation, QuarticRequests,
    QUADRUPLE_WORK_BYTES_PER_AO_PAIR, Slot, SlotTables, combine_columns,
    frozen_parallel_concurrency, ordered_parallel_map, pattern_legs_from_cartesian, slot_direction,
};
use super::second_order::{
    FirstOrderLeg, FrozenPairUnrestricted, frozen_pair_objects_unrestricted_nuclear,
    second_order_pair_response_unrestricted,
};
use super::solver::ResponseSystem;
use super::strain_frozen::FrozenContext;
use super::third_derivative::{SpinDensities, unrestricted_g_bilinear};

const CALLER: &str = "analytic fourth derivatives (unrestricted)";

/// One distinct unordered slot pair on an open shell, completed per spin:
/// the `P^{(ij)}_{UU,σ}` blocks with the coupled kernel action, the
/// variations `x^{(ij)}_σ`, the spin-free frozen overlap `S^{(ij)}` and the
/// spin-summed `W^{(ij)}_UU`.
struct PairDataUnrestricted {
    uu: [UuBlock; 2],
    variation: [VariationObjects; 2],
    overlap: Matrix,
    w_uu: Matrix,
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("{CALLER}: {what} is missing"))
}

/// The engine (module docs). `generated` is the converged UNRESTRICTED state
/// with the derivative buffers on; `patterns` and `quadruples` were validated
/// by the closed-shell entry that dispatched here.
///
/// # Errors
/// The module docs' refusals; any solver, kernel or frozen-functional error.
pub(crate) fn analytic_fourth_derivatives_along_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    mut generated: GeneratedScfState,
    options: &AnalyticQuarticOptions,
    patterns: &[Vec<[f64; 3]>],
    quadruples: QuarticRequests<'_>,
    sink: &mut dyn FnMut([Slot; 4], f64) -> Result<()>,
) -> Result<QuarticEvaluation> {
    let nat = molecule.len();
    let ndof = 3 * nat;
    // The OPEN-SHELL engine has no strain arm, and says so HERE rather than
    // relying on the dispatching entry point's check (the dispatcher refuses a
    // strain slot on an open shell by name since the periodic open-shell response opened the open-shell
    // cell, so this is unreachable through that route — but this function is
    // reachable on its own, and a refusal that depends on a caller is not a
    // refusal).
    // v0.6.0 (plan A2): a STRAIN slot is carried on an open-shell CELL — its
    // per-spin legs are `strain_response_uhf::strain_first_order_legs_unrestricted`
    // and its pairs the seeded per-spin frozen-kernel Jet. A molecule has no
    // strain (refused by the dispatcher), and the (strain, field) pairing
    // cannot arise (a periodic field slot is refused).
    let uses_strain = quadruples.uses(|slot| matches!(slot, Slot::Strain(_)));
    if uses_strain && molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(format!(
            "{CALLER}: a strain slot requires a periodic input (a cell)"
        )));
    }
    let uses_patterns = quadruples.uses(|slot| matches!(slot, Slot::Pattern(_)));
    let uses_fields = quadruples.uses(|slot| matches!(slot, Slot::Field(_)));
    // the periodic open-shell response: an open-shell cell's legs read the periodic AES F_R terms exactly
    // as a closed-shell cell's do (the retired the periodic AES F_R rows only under the
    // diagnostic switch), and the result says so.
    let inherited = super::cubic_force::periodic_aes_fd_rows(molecule, &generated);
    let system = unrestricted_system(&generated)?;
    let response_system = ResponseSystem::molecular_unrestricted(&system)?;
    let propagators: [&OccVirtResponsePropagator; 2] = [&system.alpha, &system.beta];
    let mut status = SolveStatus::clean();
    let mut leg_solves = 0usize;
    let (p_alpha, p_beta, density_total) = {
        let state = &generated.electronic_state;
        (
            state
                .alpha_density
                .clone()
                .ok_or_else(|| missing("the converged α density"))?,
            state
                .beta_density
                .clone()
                .ok_or_else(|| missing("the converged β density"))?,
            state
                .density
                .clone()
                .ok_or_else(|| missing("the converged total density"))?,
        )
    };
    let nao = density_total.nrows();

    // --- the pattern legs per spin: the 3N Cartesian legs, combined --------
    let mut pattern_legs: [Vec<FirstOrderLeg>; 2] = [Vec::new(), Vec::new()];
    let mut s_pattern: Vec<Matrix> = Vec::new();
    if uses_patterns {
        let (legs, leg_status) = nuclear_first_order_legs_unrestricted(
            calculator,
            molecule,
            scf,
            &mut generated,
            &system,
            &response_system,
            &options.solver,
        )?;
        leg_status.check(&format!("{CALLER}: nuclear legs"), &options.assembly)?;
        leg_solves += ndof;
        status = status.and(leg_status);
        let overlap_derivatives = generated
            .electronic_state
            .overlap_derivatives
            .clone()
            .ok_or_else(|| missing("the overlap derivatives (derivative buffers)"))?;
        let ids: Vec<PerturbationId> = patterns
            .iter()
            .enumerate()
            .map(|(index, pattern)| match unit_pattern_coordinate(pattern) {
                Some(coordinate) => PerturbationId::NuclearDisplacement {
                    atom: coordinate / 3,
                    axis: coordinate % 3,
                    q: [0.0; 3],
                },
                None => PerturbationId::NuclearPattern { index },
            })
            .collect();
        let [alpha_legs, beta_legs] = legs;
        pattern_legs = [
            pattern_legs_from_cartesian(alpha_legs, patterns, &ids)?,
            pattern_legs_from_cartesian(beta_legs, patterns, &ids)?,
        ];
        s_pattern = patterns
            .iter()
            .map(|pattern| combine_columns(&overlap_derivatives, pattern))
            .collect::<Result<_>>()?;
    }

    // --- the field legs per spin: the production UCPHF field solves --------
    let mut field_legs: [Vec<FirstOrderLeg>; 2] = [Vec::new(), Vec::new()];
    if uses_fields {
        let (polarizability, response) =
            static_polarizability_and_response_with_config(&mut generated, scf, &options.solver)?;
        let field_status = SolveStatus {
            converged: polarizability.converged,
            max_residual: polarizability.max_cg_residual,
            iterations: polarizability.iterations,
        };
        field_status.check(&format!("{CALLER}: field legs"), &options.assembly)?;
        leg_solves += 3;
        status = status.and(field_status);
        let field_operators =
            field_coupling_operators(&mut generated.scc_potential, &density_total)?;
        let dp_alpha = response.dp_alpha.ok_or_else(|| missing("dP^α/dF"))?;
        let dp_beta = response.dp_beta.ok_or_else(|| missing("dP^β/dF"))?;
        let u_alpha = response
            .u_alpha
            .ok_or_else(|| missing("the α first-order field amplitudes"))?;
        let u_beta = response
            .u_beta
            .ok_or_else(|| missing("the β first-order field amplitudes"))?;
        field_legs = field_first_order_legs_unrestricted(
            &mut generated,
            scf,
            &system,
            &UnrestrictedFieldParts {
                field_operators: &field_operators,
                dp_alpha: &dp_alpha,
                dp_beta: &dp_beta,
                u_alpha: &u_alpha,
                u_beta: &u_beta,
            },
        )?;
    }
    // --- the strain legs per spin (CONV-VOIGT, plan A2) ---------------------
    let mut strain_legs: [Vec<FirstOrderLeg>; 2] = [Vec::new(), Vec::new()];
    let mut s_strain: Vec<Matrix> = Vec::new();
    if uses_strain {
        let (legs, overlaps, strain_status) =
            super::strain_response_uhf::strain_first_order_legs_unrestricted(
                calculator,
                molecule,
                scf,
                &mut generated,
                &system,
                &response_system,
                &options.solver,
            )?;
        strain_status.check(&format!("{CALLER}: strain legs"), &options.assembly)?;
        leg_solves += 6;
        status = status.and(strain_status);
        strain_legs = legs;
        s_strain = overlaps;
    }
    let leg = |slot: Slot, spin: usize| -> Result<&FirstOrderLeg> {
        match slot {
            Slot::Pattern(index) => pattern_legs[spin].get(index),
            Slot::Field(axis) => field_legs[spin].get(axis),
            Slot::Strain(voigt) => strain_legs[spin].get(voigt),
        }
        .ok_or_else(|| GxtbError::InvalidInput(format!("{CALLER}: no leg for {slot:?}")))
    };

    // --- the distinct unordered pairs the request touches -------------------
    let needed = quadruples.unordered_pairs();
    let pair_index = |i: Slot, j: Slot| -> Result<usize> {
        let key = (i.min(j), i.max(j));
        needed.binary_search(&key).map_err(|_| {
            GxtbError::InvalidInput(format!("{CALLER}: pair {key:?} was not prepared"))
        })
    };
    let needs_mixed = needed
        .iter()
        .any(|(a, b)| matches!(a, Slot::Pattern(_)) && matches!(b, Slot::Field(_)));
    // The mixed (R, F) frozen Fock table is spin-free (production's `F_R`
    // builder at the unit field, the operator being `P`-independent) and
    // needs the state mutably: built before the engine borrows it.
    let mixed_table = if needs_mixed {
        Some(MixedFieldGeometry::build(
            calculator,
            molecule,
            scf,
            &mut generated,
        )?)
    } else {
        None
    };

    // --- phase 1: the open-shell frozen pair objects (immutable state) ------
    let frozen_pairs: Vec<FrozenPairUnrestricted> = {
        let engine = FrozenKernelJet::new(calculator, molecule, scf, &generated, &density_total);
        let zero_pattern = vec![[0.0_f64; 3]; nat];
        let slot_of = |object: &FockPGeometry, alpha: [u8; 2]| -> Result<Matrix> {
            object.provenance.require_analytic(CALLER)?;
            object.derivative(alpha).cloned().ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "{CALLER}: the open-shell pair object has no {alpha:?} density-derivative slot"
                ))
            })
        };
        // Independent per pair: in parallel, a memory-bounded number at a
        // time, collected in pair order (`quartic_force::ordered_parallel_map`).
        ordered_parallel_map(
            &needed,
            frozen_parallel_concurrency(nao, FROZEN_PAIR_WORK_BYTES_PER_AO_PAIR),
            |&(i, j)| -> Result<FrozenPairUnrestricted> {
                let densities_i = [&leg(i, 0)?.density, &leg(i, 1)?.density];
                let densities_j = [&leg(j, 0)?.density, &leg(j, 1)?.density];
                match (i, j) {
                    (Slot::Pattern(a), Slot::Pattern(b)) => {
                        frozen_pair_objects_unrestricted_nuclear(
                            &engine,
                            &patterns[a],
                            &patterns[b],
                            densities_i,
                            densities_j,
                        )
                    }
                    (Slot::Pattern(a), Slot::Field(axis)) => {
                        let mixed = mixed_table
                            .as_ref()
                            .ok_or_else(|| missing("the mixed field-geometry table"))?;
                        let fock = combine_columns(mixed.axis_columns(axis)?, &patterns[a])?;
                        let (out_alpha, out_beta) = engine.fock_p_directions_unrestricted(
                            &patterns[a],
                            &zero_pattern,
                            densities_j[0],
                            densities_j[1],
                        )?;
                        Ok(FrozenPairUnrestricted {
                            fock: Some([fock.clone(), fock]),
                            overlap: None,
                            fock_p_a: Some([
                                slot_of(&out_alpha, [1, 0])?,
                                slot_of(&out_beta, [1, 0])?,
                            ]),
                            fock_p_b: None,
                            provenance: Provenance::Analytic,
                        })
                    }
                    (Slot::Field(_), Slot::Field(_)) => Ok(FrozenPairUnrestricted {
                        fock: None,
                        overlap: None,
                        fock_p_a: None,
                        fock_p_b: None,
                        provenance: Provenance::Analytic,
                    }),
                    (Slot::Field(_), Slot::Pattern(_)) => Err(GxtbError::InvalidInput(format!(
                        "{CALLER}: the pair list is sorted pattern-first, got {:?}",
                        (i, j)
                    ))),
                    (Slot::Strain(_), Slot::Strain(_))
                    | (Slot::Pattern(_), Slot::Strain(_))
                    | (Slot::Strain(_), Slot::Pattern(_)) => {
                        super::strain_response_uhf::frozen_pair_objects_unrestricted_seeded(
                            &engine,
                            &slot_direction(patterns, i),
                            &slot_direction(patterns, j),
                            densities_i,
                            densities_j,
                        )
                    }
                    // A (field, strain) pairing cannot be requested: a strain
                    // slot needs a cell and a periodic field slot is refused.
                    (Slot::Strain(_), _) | (_, Slot::Strain(_)) => {
                        Err(crate::response::quartic_force::strain_slot_refusal())
                    }
                }
            },
        )?
    };

    // --- phase 2: the pair solves and their completed per-spin objects ------
    let mut pairs: Vec<PairDataUnrestricted> = Vec::with_capacity(needed.len());
    for (k, &(i, j)) in needed.iter().enumerate() {
        let frozen = &frozen_pairs[k];
        let legs_i = [leg(i, 0)?, leg(i, 1)?];
        let legs_j = [leg(j, 0)?, leg(j, 1)?];
        let response = second_order_pair_response_unrestricted(
            &mut generated,
            scf,
            &options.solver,
            &system,
            &response_system,
            legs_i,
            legs_j,
            frozen,
        )?;
        let pair_status = SolveStatus::from_report(&response.report);
        status = status.and(pair_status);
        let solved = response.u_vo.to_ov_matrices(&response_system)?;
        if solved.len() != 2 {
            return Err(missing("two spin amplitude blocks of the pair solve"));
        }
        let mut kernel = |dpa: &Matrix, dpb: &Matrix| -> Result<(Matrix, Matrix)> {
            ucphf_analytic_kernel_apply(
                &generated.electronic_state,
                &mut generated.scc_potential,
                scf,
                &p_alpha,
                &p_beta,
                dpa,
                dpb,
            )
        };
        // The completed pair per spin: U^{(ab)} (oo closed form + vo solved),
        // the FULL F^{(ab)}_σ = g_σ + K_σ[P^{(ab)}] (coupled) + frozen, and
        // ε^{(ab)}_{o,σ}.
        let (kf_alpha, kf_beta) = kernel(&response.p_ab[0], &response.p_ab[1])?;
        let kernels = [kf_alpha, kf_beta];
        let mut objects: Vec<SecondOrderPairObjects> = Vec::with_capacity(2);
        for spin in 0..2 {
            let propagator = propagators[spin];
            let n = propagator.num_orbitals();
            let occupied = propagator.occupied_indices();
            let virtuals = propagator.virtual_indices();
            let mut rotation = Matrix::zeros(n, n);
            for (r, &ii) in occupied.iter().enumerate() {
                for (c, &jj) in occupied.iter().enumerate() {
                    rotation[(ii, jj)] = response.u_oo[spin][(r, c)];
                }
            }
            for &v in &virtuals {
                for &ii in &occupied {
                    rotation[(v, ii)] = solved[spin][(v, ii)];
                }
            }
            let mut fock_ao = response.fock_ab_bilinear_ao[spin].clone();
            fock_ao.add_assign(&kernels[spin])?;
            for block in [
                frozen.fock.as_ref().map(|pair| &pair[spin]),
                frozen.fock_p_a.as_ref().map(|pair| &pair[spin]),
                frozen.fock_p_b.as_ref().map(|pair| &pair[spin]),
            ]
            .into_iter()
            .flatten()
            {
                fock_ao.add_assign(block)?;
            }
            let fock_mo = propagator.fock_to_mo(&fock_ao)?;
            let multiplier_mo = second_order_multiplier(
                propagator,
                legs_i[spin],
                legs_j[spin],
                &rotation,
                &fock_mo,
            )?;
            objects.push(SecondOrderPairObjects {
                rotation,
                density: response.p_ab[spin].clone(),
                fock_ao,
                overlap_ao: frozen.overlap.clone(),
                multiplier_mo,
                status: pair_status,
            });
        }
        // P^{(ij)}_{UU,σ} with the COUPLED kernel action, the variations with
        // 𝐅^δ_σ = C_σᴴ K_σ[P^δ_α, P^δ_β] C_σ, and the spin-summed W^{(ij)}_UU.
        let uu_density: Vec<Matrix> = (0..2)
            .map(|spin| {
                to_ao(
                    propagators[spin],
                    &density_uu_core(
                        &legs_i[spin].rotation,
                        &legs_j[spin].rotation,
                        &propagators[spin].occupations,
                    )?,
                )
            })
            .collect::<Result<_>>()?;
        let (ku_alpha, ku_beta) = kernel(&uu_density[0], &uu_density[1])?;
        let variation_density: Vec<Matrix> = (0..2)
            .map(|spin| {
                let occupied =
                    scale_columns(&objects[spin].rotation, &propagators[spin].occupations);
                let mut core = occupied.transpose();
                core.add_assign(&occupied)?;
                to_ao(propagators[spin], &core)
            })
            .collect::<Result<_>>()?;
        let (kv_alpha, kv_beta) = kernel(&variation_density[0], &variation_density[1])?;
        let uu_kernels = [ku_alpha, ku_beta];
        let variation_kernels = [kv_alpha, kv_beta];
        let mut uu_blocks: Vec<UuBlock> = Vec::with_capacity(2);
        let mut variations: Vec<VariationObjects> = Vec::with_capacity(2);
        let mut w_uu = Matrix::zeros(nao, nao);
        for (spin, (uu_dens, var_dens)) in uu_density.into_iter().zip(variation_density).enumerate()
        {
            uu_blocks.push(UuBlock {
                density: uu_dens,
                kernel: uu_kernels[spin].clone(),
            });
            variations.push(VariationObjects {
                rotation: objects[spin].rotation.clone(),
                multiplier_mo: objects[spin].multiplier_mo.clone(),
                density: var_dens,
                fock_mo: propagators[spin].fock_to_mo(&variation_kernels[spin])?,
                status: pair_status,
            });
            w_uu.add_assign(&to_ao(
                propagators[spin],
                &energy_weighted_uu_core(
                    propagators[spin],
                    &legs_i[spin].rotation,
                    &legs_i[spin].multiplier_mo,
                    &legs_j[spin].rotation,
                    &legs_j[spin].multiplier_mo,
                )?,
            )?)?;
        }
        // S^{(ij)}: the nuclear pair's frozen overlap (spin-free); a proven
        // zero for any pair with a field slot.
        let overlap = match frozen.overlap.clone() {
            Some(overlap) => overlap,
            None if matches!(i, Slot::Field(_)) || matches!(j, Slot::Field(_)) => {
                Matrix::zeros(nao, nao)
            }
            None => {
                return Err(GxtbError::InvalidInput(format!(
                    "{CALLER}: the nuclear pair {:?} has no S^(ij)",
                    (i, j)
                )));
            }
        };
        let [uu_alpha, uu_beta]: [UuBlock; 2] = uu_blocks
            .try_into()
            .map_err(|_| missing("two spin UU blocks"))?;
        let [var_alpha, var_beta]: [VariationObjects; 2] = variations
            .try_into()
            .map_err(|_| missing("two spin variations"))?;
        pairs.push(PairDataUnrestricted {
            uu: [uu_alpha, uu_beta],
            variation: [var_alpha, var_beta],
            overlap,
            w_uu,
        });
    }
    status.check(&format!("{CALLER}: pairs"), &options.assembly)?;

    // --- the spin-summed energy-weighted tables ------------------------------
    let spin_summed_w = |legs: &[Vec<FirstOrderLeg>; 2]| -> Result<Vec<Matrix>> {
        (0..legs[0].len())
            .map(|k| {
                let mut w = first_order_energy_weighted_density(propagators[0], &legs[0][k])?;
                w.add_assign(&first_order_energy_weighted_density(
                    propagators[1],
                    &legs[1][k],
                )?)?;
                Ok(w)
            })
            .collect()
    };
    let w_pattern = spin_summed_w(&pattern_legs)?;
    let w_field = spin_summed_w(&field_legs)?;
    let w_strain = spin_summed_w(&strain_legs)?;
    let zero = Matrix::zeros(nao, nao);
    let tables = SlotTables {
        w_pattern: &w_pattern,
        w_field: &w_field,
        w_strain: &w_strain,
        s_pattern: &s_pattern,
        s_strain: &s_strain,
        zero: &zero,
    };

    // --- phase 3: the frozen scalars and the assembly (immutable state) ----
    let context = FrozenContext::gather(calculator, molecule, scf, &generated, &density_total)?;
    let state = &generated.electronic_state;
    let potential = &generated.scc_potential;
    let base = SpinDensities {
        alpha: &p_alpha,
        beta: &p_beta,
    };
    // The kernels are asked for by the AO densities of the legs they were
    // handed; the slot of a density is recovered by pointer identity (the
    // same test `third_derivative_unrestricted` applies to its hoisted `g`).
    let slot_of_density = |m: &Matrix| -> Result<Slot> {
        for spin in 0..2 {
            for (index, l) in pattern_legs[spin].iter().enumerate() {
                if std::ptr::eq(m, &l.density) {
                    return Ok(Slot::Pattern(index));
                }
            }
            for (axis, l) in field_legs[spin].iter().enumerate() {
                if std::ptr::eq(m, &l.density) {
                    return Ok(Slot::Field(axis));
                }
            }
            for (voigt, l) in strain_legs[spin].iter().enumerate() {
                if std::ptr::eq(m, &l.density) {
                    return Ok(Slot::Strain(voigt));
                }
            }
        }
        Err(GxtbError::InvalidInput(format!(
            "{CALLER}: the unrestricted 2n+2 assembly asked a kernel for a density that is \
             not one of the legs it was handed"
        )))
    };
    // One quadruple's value — the body of the former serial loop (its `g`/`h`
    // hoists are per quadruple). Independent quadruples over read-only
    // inputs: in parallel, a memory-bounded number at a time, collected in
    // request order, so the list is the serial one bit for bit.
    let quadruple_value = |q: &[Slot; 4]| -> Result<f64> {
        // g_σ for every ordered slot pair the assembly will ask for (the six
        // `g[P^k, P^l]` of the UU line and the three of the pairing terms),
        // each built ONCE, non-symmetrically, in the order asked.
        let mut g_cache: HashMap<(Slot, Slot), (Matrix, Matrix)> = HashMap::new();
        let mut g_keys: Vec<(Slot, Slot)> = Vec::with_capacity(9);
        for ((_, _), (k, l)) in SLOT_PAIRS {
            g_keys.push((q[k], q[l]));
        }
        for [(_, _), (k, l)] in PAIRINGS {
            g_keys.push((q[k], q[l]));
        }
        for key in g_keys {
            if g_cache.contains_key(&key) {
                continue;
            }
            let (x, y) = key;
            let block = unrestricted_g_bilinear(
                state,
                potential,
                scf,
                base,
                SpinDensities {
                    alpha: &leg(x, 0)?.density,
                    beta: &leg(x, 1)?.density,
                },
                SpinDensities {
                    alpha: &leg(y, 0)?.density,
                    beta: &leg(y, 1)?.density,
                },
            )?;
            g_cache.insert(key, block);
        }
        // h_σ[P^1, P^2, P^3].
        let spin_densities = |slot: Slot| -> Result<SpinDensities<'_>> {
            Ok(SpinDensities {
                alpha: &leg(slot, 0)?.density,
                beta: &leg(slot, 1)?.density,
            })
        };
        let h_blocks = unrestricted_h_trilinear(
            state,
            potential,
            scf,
            base,
            [
                spin_densities(q[1])?,
                spin_densities(q[2])?,
                spin_densities(q[3])?,
            ],
        )?;
        let h_key = (q[1], q[2], q[3]);
        let g_of = |spin: usize| {
            let cache = &g_cache;
            let slot_of_density = &slot_of_density;
            move |x: &Matrix, y: &Matrix| -> Result<Matrix> {
                let key = (slot_of_density(x)?, slot_of_density(y)?);
                let (alpha, beta) = cache.get(&key).ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "{CALLER}: g for the slot pair {key:?} was not prepared"
                    ))
                })?;
                Ok(if spin == 0 {
                    alpha.clone()
                } else {
                    beta.clone()
                })
            }
        };
        let h_of = |spin: usize| {
            let h_block = &h_blocks[spin];
            let slot_of_density = &slot_of_density;
            move |x: &Matrix, y: &Matrix, z: &Matrix| -> Result<Matrix> {
                let key = (
                    slot_of_density(x)?,
                    slot_of_density(y)?,
                    slot_of_density(z)?,
                );
                if key != h_key {
                    return Err(GxtbError::InvalidInput(format!(
                        "{CALLER}: h was asked for {key:?} but prepared for {h_key:?}"
                    )));
                }
                Ok(h_block.clone())
            }
        };
        let mut g_alpha = g_of(0);
        let mut g_beta = g_of(1);
        let mut h_alpha = h_of(0);
        let mut h_beta = h_of(1);

        let legs_alpha = [leg(q[0], 0)?, leg(q[1], 0)?, leg(q[2], 0)?, leg(q[3], 0)?];
        let legs_beta = [leg(q[0], 1)?, leg(q[1], 1)?, leg(q[2], 1)?, leg(q[3], 1)?];
        let mut uu_alpha: Vec<&UuBlock> = Vec::with_capacity(6);
        let mut uu_beta: Vec<&UuBlock> = Vec::with_capacity(6);
        for ((i, j), _) in SLOT_PAIRS {
            let pair = &pairs[pair_index(q[i], q[j])?];
            uu_alpha.push(&pair.uu[0]);
            uu_beta.push(&pair.uu[1]);
        }
        let mut var_alpha: Vec<&VariationObjects> = Vec::with_capacity(3);
        let mut var_beta: Vec<&VariationObjects> = Vec::with_capacity(3);
        for [(i, j), _] in PAIRINGS {
            let pair = &pairs[pair_index(q[i], q[j])?];
            var_alpha.push(&pair.variation[0]);
            var_beta.push(&pair.variation[1]);
        }
        let scalars = quadruple_frozen_unrestricted(
            &context,
            propagators,
            patterns,
            *q,
            [legs_alpha, legs_beta],
            &pairs,
            &pair_index,
            &tables,
        )?;
        let frozen = FourthOrderFrozen::with_scalars(q.map(Slot::kind), scalars)?;
        fourth_derivative_unrestricted(
            propagators,
            [legs_alpha, legs_beta],
            [
                [
                    uu_alpha[0],
                    uu_alpha[1],
                    uu_alpha[2],
                    uu_alpha[3],
                    uu_alpha[4],
                    uu_alpha[5],
                ],
                [
                    uu_beta[0], uu_beta[1], uu_beta[2], uu_beta[3], uu_beta[4], uu_beta[5],
                ],
            ],
            [
                [var_alpha[0], var_alpha[1], var_alpha[2]],
                [var_beta[0], var_beta[1], var_beta[2]],
            ],
            &frozen,
            [&mut g_alpha, &mut g_beta],
            [&mut h_alpha, &mut h_beta],
            status,
            &options.assembly,
        )
    };
    quadruples.evaluate(
        frozen_parallel_concurrency(nao, QUADRUPLE_WORK_BYTES_PER_AO_PAIR),
        quadruple_value,
        sink,
    )?;
    Ok(QuarticEvaluation {
        leg_solves,
        pair_solves: pairs.len(),
        converged: status.converged,
        max_residual: status.max_residual,
        provenance: match (status.provenance(), inherited) {
            (Provenance::Analytic, Some(step)) => Provenance::FiniteDifference { step },
            (other, _) => other,
        },
        warnings: inherited
            .map(super::cubic_force::periodic_aes_warning)
            .into_iter()
            .collect(),
    })
}

/// The open-shell frozen functional on `geometry` over per-spin densities,
/// with its geometry-only factors on `stage` when given (see
/// [`super::quartic_force::build_stage`]).
fn spin_energy<
    const GD: usize,
    const GO: usize,
    const GN: usize,
    const D: usize,
    const O: usize,
    const N: usize,
>(
    context: &FrozenContext<'_>,
    stage: Option<&super::quartic_force::Stage<GD, GO, GN>>,
    geometry: &crate::jet::builder::SeededGeometry<crate::jet::Jet<D, O, N>>,
    alpha: &super::strain_frozen::JetMat<crate::jet::Jet<D, O, N>>,
    beta: &super::strain_frozen::JetMat<crate::jet::Jet<D, O, N>>,
) -> Result<super::strain_frozen::FrozenEnergy<crate::jet::Jet<D, O, N>>> {
    match stage {
        None => context.on_seed_with_spin_densities(geometry, alpha, beta),
        Some((factors, blocks)) => {
            let total: super::strain_frozen::JetMat<crate::jet::Jet<D, O, N>> = alpha
                .iter()
                .zip(beta.iter())
                .map(|(a, b)| a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect())
                .collect();
            context.on_seeds(factors, blocks, geometry, &total, Some((alpha, beta)))
        }
    }
}

/// The frozen scalars of one quadruple on an open shell — the closed-shell
/// `quadruple_frozen` term for term (module docs of `quartic_force`), with
/// the per-spin densities on the Jet variables and the energy-weighted
/// objects spin-summed. Every scalar the functional delivers is already
/// `Σ_σ`.
#[allow(clippy::too_many_arguments)]
fn quadruple_frozen_unrestricted(
    context: &FrozenContext<'_>,
    propagators: [&OccVirtResponsePropagator; 2],
    patterns: &[Vec<[f64; 3]>],
    q: [Slot; 4],
    legs: [[&FirstOrderLeg; 4]; 2],
    pairs: &[PairDataUnrestricted],
    pair_index: &dyn Fn(Slot, Slot) -> Result<usize>,
    tables: &SlotTables<'_>,
) -> Result<NuclearFrozenScalars> {
    let direction = |slot: Slot| -> Direction { slot_direction(patterns, slot) };
    let field0 = || Direction::Field([0.0; 3]);
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!("{CALLER}: the frozen functional carries no {what}"))
    };
    let seed = context.seed();
    let pair = |i: usize, j: usize| -> Result<usize> { pair_index(q[i], q[j]) };
    let leg_pair = |d: usize| -> (&Matrix, &Matrix) { (&legs[0][d].density, &legs[1][d].density) };
    // W_σ objects summed over the spins (the metric derivatives are spin-free).
    let spin_sum = |build: &dyn Fn(usize) -> Result<Matrix>| -> Result<Matrix> {
        let mut total = build(0)?;
        total.add_assign(&build(1)?)?;
        Ok(total)
    };

    // (A) E^{(abcd)}_frozen − Tr(W S^{(abcd)}) on the base (P, W).
    let geom4 = seed.seed_route_a::<4, 4, 70>(&JetDirections::new(
        vec![
            direction(q[0]),
            direction(q[1]),
            direction(q[2]),
            direction(q[3]),
        ],
        4,
    )?)?;
    let polarized = !crate::diagnostics::flag("DIAG_QUARTIC_UNPOLARIZED");
    let mut explicit = match super::quartic_force::polarization_patterns(patterns, q) {
        // §12 PERF: four Cartesian slots — the polarization identity
        // (`quartic_force::polarized_fourth`).
        Some(patterns4) if polarized => super::quartic_force::polarized_fourth(context, &patterns4)?,
        _ => context
        .on_seed(&geom4)?
        .total
        .derivative(&[1, 1, 1, 1])
        .ok_or_else(|| missing("(1,1,1,1)"))?,
    };
    let alphas: Vec<[u8; 4]> = vec![[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]];
    let weights: Vec<&Matrix> = q
        .iter()
        .map(|&slot| tables.w(slot))
        .collect::<Result<_>>()?;
    let traces = contract(
        &seed.builder(&geom4, MatrixKind::RawOverlap)?,
        &weights,
        &MaterializeMask::<4>::exactly(alphas.clone())?,
    )?;

    // §12 PERF: the geometry-only factors of every density-carrying
    // evaluation on a Jet of the geometry order it reads (see
    // `quartic_force::build_stage`).
    let staged = !super::quartic_force::quartic_unstaged();
    let mut slot_stage: Vec<(Slot, super::quartic_force::Stage<1, 1, 2>)> = Vec::with_capacity(4);
    let mut pair_stage: Vec<((Slot, Slot), super::quartic_force::Stage<2, 2, 6>)> =
        Vec::with_capacity(12);

    // (B) Σ_4 [Tr(F^{(abc)} P^d) − Tr(S^{(abc)} W^d)].
    for d in 0..4 {
        let others: Vec<usize> = (0..4).filter(|&s| s != d).collect();
        let dirs = JetDirections::new(
            vec![
                direction(q[others[0]]),
                direction(q[others[1]]),
                direction(q[others[2]]),
                field0(),
            ],
            4,
        )?;
        let (pd_alpha, pd_beta) = leg_pair(d);
        if let (Some(three), true) = (
            super::quartic_force::polarization_triple(
                patterns,
                [q[others[0]], q[others[1]], q[others[2]]],
            ),
            polarized,
        ) {
            explicit += super::quartic_force::polarized_third(
                context,
                &three,
                super::quartic_force::PolarizedDensity::Spin(pd_alpha, pd_beta),
            )?;
            explicit -= traces
                .trace(d, &alphas[d])
                .ok_or_else(|| missing("S^(abc) W^d trace"))?;
            continue;
        }
        let geom = seed.seed_route_a::<4, 4, 70>(&dirs)?;
        let (alpha, beta) = context.spin_density_jets::<4, 4, 70>(&[(3, pd_alpha, pd_beta)])?;
        let stage = if staged {
            Some(super::quartic_force::build_stage::<3, 3, 20>(
                context,
                vec![
                    direction(q[others[0]]),
                    direction(q[others[1]]),
                    direction(q[others[2]]),
                ],
            )?)
        } else {
            None
        };
        explicit += spin_energy(context, stage.as_ref(), &geom, &alpha, &beta)?
            .total
            .derivative(&[1, 1, 1, 1])
            .ok_or_else(|| missing("(1,1,1,s)"))?;
        explicit -= traces
            .trace(d, &alphas[d])
            .ok_or_else(|| missing("S^(abc) W^d trace"))?;
    }

    // (C) Σ_6 [⟨P^c, F^{(ab)}_P[P^d]⟩ + Tr(F^{(ab)} P^{(cd)}_UU) − Tr(S^{(ab)} W^{(cd)}_UU)].
    for ((i, j), (k, l)) in SLOT_PAIRS {
        let pair_ij = &pairs[pair(i, j)?];
        let pair_kl = &pairs[pair(k, l)?];
        let dirs = JetDirections::new(
            vec![
                direction(q[i]),
                direction(q[j]),
                field0(),
                field0(),
                field0(),
            ],
            4,
        )?;
        let geom = seed.seed_route_a::<5, 4, 126>(&dirs)?;
        let (pk_alpha, pk_beta) = leg_pair(k);
        let (pl_alpha, pl_beta) = leg_pair(l);
        let (alpha, beta) = context.spin_density_jets::<5, 4, 126>(&[
            (2, pk_alpha, pk_beta),
            (3, pl_alpha, pl_beta),
            (4, &pair_kl.uu[0].density, &pair_kl.uu[1].density),
        ])?;
        let stage = if staged {
            Some(super::quartic_force::stage_for(&mut pair_stage, (q[i], q[j]), || {
                super::quartic_force::build_stage::<2, 2, 6>(
                    context,
                    vec![direction(q[i]), direction(q[j])],
                )
            })?)
        } else {
            None
        };
        let energy = spin_energy(context, stage, &geom, &alpha, &beta)?;
        explicit += energy
            .total
            .derivative(&[1, 1, 1, 1, 0])
            .ok_or_else(|| missing("(1,1,s,u)"))?;
        explicit += energy
            .total
            .derivative(&[1, 1, 0, 0, 1])
            .ok_or_else(|| missing("(1,1,v)"))?;
        explicit -= pair_ij.overlap.trace_product(&pair_kl.w_uu)?;
    }

    // (D) Σ_4 [g^{(a)}[P^b,P^c,P^d] − Tr(S^{(a)} W^{(bcd)}_ΛUU)] + Σ_12 ⟨P^{(bc)}_UU, F^{(a)}_P[P^d]⟩.
    for a in 0..4 {
        let others: Vec<usize> = (0..4).filter(|&s| s != a).collect();
        let dirs = JetDirections::new(vec![direction(q[a]), field0(), field0(), field0()], 4)?;
        let geom = seed.seed_route_a::<4, 4, 70>(&dirs)?;
        let (p0a, p0b) = leg_pair(others[0]);
        let (p1a, p1b) = leg_pair(others[1]);
        let (p2a, p2b) = leg_pair(others[2]);
        let (alpha, beta) = context.spin_density_jets::<4, 4, 70>(&[
            (1, p0a, p0b),
            (2, p1a, p1b),
            (3, p2a, p2b),
        ])?;
        let stage = if staged {
            Some(super::quartic_force::stage_for(&mut slot_stage, q[a], || {
                super::quartic_force::build_stage::<1, 1, 2>(context, vec![direction(q[a])])
            })?)
        } else {
            None
        };
        explicit += spin_energy(context, stage, &geom, &alpha, &beta)?
            .total
            .derivative(&[1, 1, 1, 1])
            .ok_or_else(|| missing("(1,s,u,v)"))?;
        let dirs3 = JetDirections::new(vec![direction(q[a]), field0(), field0()], 3)?;
        let geom3 = seed.seed_route_a::<3, 3, 20>(&dirs3)?;
        for (x, y, z) in [(0usize, 1usize, 2usize), (0, 2, 1), (1, 2, 0)] {
            let (b, c, d) = (others[x], others[y], others[z]);
            let puu = &pairs[pair(b, c)?].uu;
            let (pd_alpha, pd_beta) = leg_pair(d);
            let (alpha3, beta3) = context.spin_density_jets::<3, 3, 20>(&[
                (1, &puu[0].density, &puu[1].density),
                (2, pd_alpha, pd_beta),
            ])?;
            let stage = if staged {
                Some(super::quartic_force::stage_for(&mut slot_stage, q[a], || {
                    super::quartic_force::build_stage::<1, 1, 2>(context, vec![direction(q[a])])
                })?)
            } else {
                None
            };
            explicit += spin_energy(context, stage, &geom3, &alpha3, &beta3)?
                .total
                .derivative(&[1, 1, 1])
                .ok_or_else(|| missing("(1,s,u) with P_UU"))?;
        }
        // W^{(bcd)}_ΛUU = Σ_σ C_σ Σ_{perm (x,y,z)} U^z_σ f ε^y_{o,σ} U^{xᵀ}_σ C_σᵀ.
        let w = spin_sum(&|spin: usize| -> Result<Matrix> {
            let propagator = propagators[spin];
            let f = &propagator.occupations;
            let norb = propagator.num_orbitals();
            let mut core = Matrix::zeros(norb, norb);
            for (x, y, z) in [
                (0usize, 1usize, 2usize),
                (0, 2, 1),
                (1, 0, 2),
                (1, 2, 0),
                (2, 0, 1),
                (2, 1, 0),
            ] {
                let (lx, ly, lz) = (
                    legs[spin][others[x]],
                    legs[spin][others[y]],
                    legs[spin][others[z]],
                );
                core.add_assign(
                    &scale_columns(&lz.rotation, f)
                        .mul(&ly.multiplier_mo)?
                        .mul(&lx.rotation.transpose())?,
                )?;
            }
            to_ao(propagator, &core)
        })?;
        explicit -= tables.s(q[a])?.trace_product(&w)?;
    }

    // (E) the frozen pieces of the three pairing functionals.
    let mut pairing = [0.0_f64; 3];
    for (p, [(i, j), (k, l)]) in PAIRINGS.iter().enumerate() {
        let variation = &pairs[pair(*i, *j)?].variation;
        let pair_kl = &pairs[pair(*k, *l)?];
        let dirs = JetDirections::new(
            vec![
                direction(q[*k]),
                direction(q[*l]),
                field0(),
                field0(),
                field0(),
            ],
            3,
        )?;
        let geom = seed.seed_route_a::<5, 3, 56>(&dirs)?;
        let (pl_alpha, pl_beta) = leg_pair(*l);
        let (pk_alpha, pk_beta) = leg_pair(*k);
        let (alpha, beta) = context.spin_density_jets::<5, 3, 56>(&[
            (2, &variation[0].density, &variation[1].density),
            (3, pl_alpha, pl_beta),
            (4, pk_alpha, pk_beta),
        ])?;
        let stage = if staged {
            Some(super::quartic_force::stage_for(&mut pair_stage, (q[*k], q[*l]), || {
                super::quartic_force::build_stage::<2, 2, 6>(
                    context,
                    vec![direction(q[*k]), direction(q[*l])],
                )
            })?)
        } else {
            None
        };
        let energy = spin_energy(context, stage, &geom, &alpha, &beta)?;
        let mut value = energy
            .total
            .derivative(&[1, 1, 1, 0, 0])
            .ok_or_else(|| missing("(k,l,δ)"))?;
        value += energy
            .total
            .derivative(&[1, 0, 1, 1, 0])
            .ok_or_else(|| missing("(k,δ,l)"))?;
        value += energy
            .total
            .derivative(&[0, 1, 1, 0, 1])
            .ok_or_else(|| missing("(l,δ,k)"))?;
        let w_delta = spin_sum(&|spin: usize| -> Result<Matrix> {
            to_ao(
                propagators[spin],
                &energy_weighted_first_core(
                    propagators[spin],
                    &variation[spin].rotation,
                    &variation[spin].multiplier_mo,
                )?,
            )
        })?;
        value -= pair_kl.overlap.trace_product(&w_delta)?;
        let w_l_delta = spin_sum(&|spin: usize| -> Result<Matrix> {
            to_ao(
                propagators[spin],
                &energy_weighted_uu_core(
                    propagators[spin],
                    &legs[spin][*l].rotation,
                    &legs[spin][*l].multiplier_mo,
                    &variation[spin].rotation,
                    &variation[spin].multiplier_mo,
                )?,
            )
        })?;
        let w_k_delta = spin_sum(&|spin: usize| -> Result<Matrix> {
            to_ao(
                propagators[spin],
                &energy_weighted_uu_core(
                    propagators[spin],
                    &legs[spin][*k].rotation,
                    &legs[spin][*k].multiplier_mo,
                    &variation[spin].rotation,
                    &variation[spin].multiplier_mo,
                )?,
            )
        })?;
        value -= tables.s(q[*k])?.trace_product(&w_l_delta)?;
        value -= tables.s(q[*l])?.trace_product(&w_k_delta)?;
        pairing[p] = value;
    }
    Ok(NuclearFrozenScalars { explicit, pairing })
}
