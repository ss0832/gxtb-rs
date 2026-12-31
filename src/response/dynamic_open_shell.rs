// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The OPEN-SHELL engines of the frequency-dependent hyperpolarizabilities
//! `beta(-omega_sigma; omega_1, omega_2)` and
//! `gamma(-omega_sigma; omega_1, omega_2, omega_3)` — open-shell dynamic response, theory
//! §24.11. Reached through `dynamic_beta::dynamic_beta_from_state` and
//! `dynamic_hyperpolarizability::dynamic_gamma_from_state` whenever the
//! converged state is UNRESTRICTED (a doublet, a triplet, or a
//! `force_unrestricted` singlet); the argument checks, the resonance test and
//! the result are theirs, the tensor is built here.
//!
//! # The structure, and why it is short
//!
//! The open-shell static assemblies exist — `third_derivative_unrestricted`
//! (the open-shell static `beta`) and `fourth_derivative_unrestricted` (the
//! The open-shell frozen-kernel quartic engine, which with four field slots IS the open-shell
//! static `gamma`) — and each is the closed-shell assembly per spin block,
//! summed, with the spin-coupled kernels. Theory §24.11 shows the dynamic
//! versions add nothing that couples the spins:
//!
//! - **Legs**: one coupled two-spin paired solve per `(|w| group, axis)`
//!   (`dynamic_polarizability::UnrestrictedPaired::solve`, the same solve the
//!   open-shell `alpha(w)` runs), completed into per-spin legs by the STATIC
//!   open-shell leg builder (`assembly_2np1::field_first_order_legs_unrestricted`),
//!   so `w = 0` reproduces the static legs operation for operation; the odd
//!   half per SLOT and per spin, `D^s = w_slot (Delta^s)^-1 Z^s`
//!   (`second_order::time_even_unrestricted`).
//! - **Pairs** (`gamma` only): one coupled two-spin solve per distinct pair,
//!   keyed on the two SIGNED leg frequencies exactly as the closed shell
//!   keys them, with the per-spin odd sector of (24.29)–(24.31)
//!   (`second_order::second_order_pair_response_unrestricted_at_frequency`),
//!   completed per spin as the quartic engine completes its pairs; a pair
//!   with a dynamic leg takes the per-spin KET multiplier (24.23), split into
//!   its even and odd halves.
//! - **`UuBlock`s and variations** per spin with the COUPLED kernel images
//!   `K_s[X^a, X^b]` — the one place where the `-DD` of one channel reaches
//!   the other (theory §24.11.3).
//! - **The assembly**: the closed-shell `third_derivative` / `fourth_derivative`
//!   per spin, summed alpha then beta exactly as the static open-shell
//!   assemblies sum them, plus the odd corrections (24.19) / (24.24) per spin.
//!   `h` is evaluated on the TOTAL leg densities in SLOT order, as the quartic
//!   engine evaluates it, so the static arguments can meet that engine bit
//!   for bit.
//!
//! The per-spin contributions are kept ([`OpenShellBeta::spin_even`],
//! [`OpenShellGamma::spin_odd`], ...) because "the spin-coupling terms are
//! individually non-zero" is a gate, and a sum cannot show it.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, refuse_smeared_reference};
use crate::hessian::cpscf_uhf::{SpinPair, ucphf_analytic_kernel_apply};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::response::assembly_2np1::{
    SecondOrderPairObjects, SolveStatus, ThirdOrderFrozen, UnrestrictedFieldParts, density_uu_core,
    field_first_order_legs_unrestricted, scale_columns, second_order_multiplier, third_derivative,
    to_ao,
};
use crate::response::assembly_2np2::{
    FourthOrderFrozen, PAIRINGS, SLOT_PAIRS, UuBlock, VariationObjects, fourth_derivative,
};
use crate::response::dynamic_beta::{BetaFrequencyPlan, DynamicBetaOptions};
use crate::response::dynamic_hyperpolarizability::{
    DynamicGammaOptions, FrequencyPlan, OddVariation, PairKey, UuKey, odd_odd_trace,
    odd_pairing_correction, symmetric_split,
};
use crate::response::dynamic_polarizability::UnrestrictedPaired;
use crate::response::fourth_kernel::unrestricted_h_trilinear;
use crate::response::perturbation::Provenance;
use crate::response::polarizability::field_coupling_operators;
use crate::response::second_order::{
    FirstOrderLeg, FrozenPairUnrestricted, SignedFirstOrder, SignedPairUnrestricted,
    second_order_pair_response_unrestricted_time_odd, signed_second_order_multiplier,
    time_even_unrestricted,
};
use crate::response::solver::ResponseReport;
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::third_derivative::{SpinDensities, unrestricted_g_bilinear};

/// A rank-3 tensor.
pub(crate) type Tensor3 = [[[f64; 3]; 3]; 3];
/// A rank-4 tensor.
pub(crate) type Tensor4 = [[[[f64; 3]; 3]; 3]; 3];

/// The three field legs of one `|w|` group on an open shell,
/// `[alpha_legs, beta_legs]`, each indexed by Cartesian axis.
pub(crate) type SpinLegs = [Vec<FirstOrderLeg>; 2];

/// The open-shell `beta(w)` tensor and what the gates read beside it.
#[derive(Clone, Debug)]
pub(crate) struct OpenShellBeta {
    /// `beta[a][b][c]` (a.u.).
    pub(crate) tensor: Tensor3,
    /// Coupled two-spin solves spent: `3 * (distinct |w| groups)`.
    pub(crate) solve_count: usize,
    /// Every solve converged.
    pub(crate) converged: bool,
    /// Worst relative residual.
    pub(crate) max_residual: f64,
    /// The solver warnings, verbatim.
    pub(crate) warnings: Vec<String>,
    /// `-E^(3)` of each spin block's EVEN assembly (the `Z` legs through
    /// `third_derivative`), `[alpha, beta]`. Its readers are the gates (the
    /// per-spin terms individually resolvable, theory §24.11.6).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) spin_even: [Tensor3; 2],
    /// `-` each spin block's odd correction (24.19), `[alpha, beta]`. Its
    /// readers are the gates.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) spin_odd: [Tensor3; 2],
}

/// The open-shell `gamma(w)` tensor and what the gates read beside it.
#[derive(Clone, Debug)]
pub(crate) struct OpenShellGamma {
    /// `gamma[a][b][c][d]` (a.u.).
    pub(crate) tensor: Tensor4,
    /// Pair-exchange residual of the static Hessian in the six field-pair directions.
    pub(crate) static_pairing_asymmetry: Option<f64>,
    /// Coupled two-spin solves spent (legs + pairs).
    pub(crate) solve_count: usize,
    /// Every solve converged.
    pub(crate) converged: bool,
    /// Worst relative residual.
    pub(crate) max_residual: f64,
    /// The solver warnings, verbatim.
    pub(crate) warnings: Vec<String>,
    /// `-E^(4)` of each spin block's `fourth_derivative` on the even objects
    /// (whose `UuBlock`s already carry the `-DD` and whose kernels couple the
    /// channels), `[alpha, beta]`. Its readers are the gates (the per-spin
    /// terms individually resolvable, the closed-shell limit channel by
    /// channel, theory §24.11.6).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) spin_even: [Tensor4; 2],
    /// `-` each spin block's odd pairing correction (24.24), `[alpha, beta]`.
    /// Its readers are the gates.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) spin_odd: [Tensor4; 2],
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "the open-shell frequency-dependent hyperpolarizability requires the {what} on the \
         converged state"
    ))
}

/// The converged total density (the field operators' signature argument).
fn total_density(generated: &GeneratedScfState) -> Result<Matrix> {
    generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing("converged density"))
}

/// The leg of flat id `group * 3 + axis` in channel `spin`.
fn leg_at(legs: &[SpinLegs], id: usize, spin: usize) -> &FirstOrderLeg {
    &legs[id / 3][spin][id % 3]
}

/// The three per-spin field legs of one `|w|` group: three coupled two-spin
/// paired solves at `omega` ([`UnrestrictedPaired::solve`]), then the STATIC
/// open-shell leg builder on their amplitudes and spin densities — the order
/// the static route takes (all solves, then the legs), so that `omega = 0`
/// reproduces `static_polarizability_and_response` +
/// `field_first_order_legs_unrestricted` operation for operation.
///
/// # Errors
/// Any solver or kernel failure.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn field_legs_open_shell(
    generated: &mut GeneratedScfState,
    options_scf: &GeneratedScfOptions,
    paired: &UnrestrictedPaired,
    field_operators: &[Matrix; 3],
    omega: f64,
    config: &ResponseSolverConfig,
    report: &mut ResponseReport,
) -> Result<SpinLegs> {
    field_legs_open_shell_with(
        generated,
        options_scf,
        paired,
        field_operators,
        omega,
        config,
        report,
        None,
    )
}

/// [`field_legs_open_shell`] with an optional time-odd exchange operator.
#[allow(clippy::too_many_arguments)]
pub(crate) fn field_legs_open_shell_with(
    generated: &mut GeneratedScfState,
    options_scf: &GeneratedScfOptions,
    paired: &UnrestrictedPaired,
    field_operators: &[Matrix; 3],
    omega: f64,
    config: &ResponseSolverConfig,
    report: &mut ResponseReport,
    odd: Option<&crate::response::time_odd_exchange::TimeOddExchange>,
) -> Result<SpinLegs> {
    let mut u_alpha: Vec<Matrix> = Vec::with_capacity(3);
    let mut u_beta: Vec<Matrix> = Vec::with_capacity(3);
    let mut dp_alpha: Vec<Matrix> = Vec::with_capacity(3);
    let mut dp_beta: Vec<Matrix> = Vec::with_capacity(3);
    for (axis, operator) in field_operators.iter().enumerate() {
        let (solution, [z_alpha, z_beta]) = paired.solve_with(
            generated,
            options_scf,
            operator,
            omega,
            &format!("F{axis}(w={omega:.6}) open shell"),
            config,
            odd,
        )?;
        report.absorb(&solution);
        let dp = paired.system.amplitudes_to_ao_densities(&SpinPair {
            alpha: z_alpha.clone(),
            beta: z_beta.clone(),
        })?;
        u_alpha.push(z_alpha);
        u_beta.push(z_beta);
        dp_alpha.push(dp.alpha);
        dp_beta.push(dp.beta);
    }
    field_first_order_legs_unrestricted(
        generated,
        options_scf,
        &paired.system,
        &UnrestrictedFieldParts {
            field_operators,
            dp_alpha: &dp_alpha,
            dp_beta: &dp_beta,
            u_alpha: &u_alpha,
            u_beta: &u_beta,
        },
    )
}

/// The per-slot, per-axis signed legs `signed[slot][axis] = [alpha, beta]`
/// of a frequency plan with `slot_group` / `slot_frequency` (theory (24.28)).
fn signed_open_shell_legs(
    propagators: [&OccVirtResponsePropagator; 2],
    legs: &[SpinLegs],
    slot_group: &[usize],
    slot_frequency: &[f64],
    odd: Option<&crate::response::time_odd_exchange::TimeOddExchange>,
) -> Result<Vec<Vec<[SignedFirstOrder; 2]>>> {
    slot_group
        .iter()
        .zip(slot_frequency.iter())
        .map(|(&group, &omega)| {
            (0..3)
                .map(|axis| {
                    if let Some(odd) = odd {
                        let even = [
                            legs[group][0][axis].rotation.clone(),
                            legs[group][1][axis].rotation.clone(),
                        ];
                        let mut halves = odd.odd_half(omega, &even)?;
                        let beta_half = halves.pop().ok_or_else(|| {
                            GxtbError::InvalidInput(
                                "time-odd exchange: missing beta channel".into(),
                            )
                        })?;
                        let alpha_half = halves.pop().ok_or_else(|| {
                            GxtbError::InvalidInput(
                                "time-odd exchange: missing alpha channel".into(),
                            )
                        })?;
                        let [even_alpha, even_beta] = even;
                        let make = |even: Matrix, odd: Matrix| SignedFirstOrder {
                            parity: crate::response::perturbation::OperatorParity::Hermitian,
                            omega,
                            even,
                            odd,
                        };
                        return Ok([make(even_alpha, alpha_half), make(even_beta, beta_half)]);
                    }
                    time_even_unrestricted(
                        propagators,
                        [
                            &legs[group][0][axis].rotation,
                            &legs[group][1][axis].rotation,
                        ],
                        omega,
                    )
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect()
}

/// The open-shell `beta(-omega_sigma; omega_1, omega_2)` tensor (theory
/// §24.11.3): the static open-shell `2n+1` (`third_derivative` per spin,
/// summed as `third_derivative_unrestricted` sums it, `g_s` hoisted per
/// `(b, c)`) on the per-spin legs of each `|w|` group, plus (24.19) per spin.
///
/// # Errors
/// A restricted or smeared state, an unconverged leg under the default
/// assembly policy, any solver or kernel failure.
pub(crate) fn beta_tensor_open_shell(
    generated: &mut GeneratedScfState,
    options_scf: &GeneratedScfOptions,
    options: &DynamicBetaOptions,
    plan: &BetaFrequencyPlan,
) -> Result<OpenShellBeta> {
    refuse_smeared_reference(
        &generated.electronic_state,
        "the open-shell frequency-dependent first hyperpolarizability",
    )?;
    let density_total = total_density(generated)?;
    let field_operators = field_coupling_operators(&mut generated.scc_potential, &density_total)?;
    let paired = UnrestrictedPaired::from_state(generated)?;
    let propagators = [&paired.system.alpha, &paired.system.beta];
    let odd = if options.time_odd_exchange {
        Some(
            crate::response::time_odd_exchange::TimeOddExchange::unrestricted(
                generated,
                &paired.system,
            )?,
        )
    } else {
        None
    };
    let mut report = ResponseReport::new();
    let mut legs: Vec<SpinLegs> = Vec::with_capacity(plan.groups.len());
    for omega in &plan.groups {
        legs.push(field_legs_open_shell_with(
            generated,
            options_scf,
            &paired,
            &field_operators,
            *omega,
            &options.solver,
            &mut report,
            odd.as_ref(),
        )?);
    }
    let solve_count = 3 * plan.groups.len();
    let status = SolveStatus {
        converged: report.converged,
        max_residual: report.max_residual,
        iterations: 0,
    };
    status.check(
        "dynamic beta, open shell (first-order legs)",
        &options.assembly,
    )?;
    let frozen = ThirdOrderFrozen::field_triple()?;
    // `third_derivative_unrestricted` puts the tuple's SCALARS on the alpha
    // copy only; the field triple has none, so both spins take the same tuple
    // — asserted rather than assumed.
    if frozen.e_abc.is_some()
        || frozen.w_s_abc.is_some()
        || frozen.fp.iter().any(Option::is_some)
        || frozen.f_ab_trace.iter().any(Option::is_some)
    {
        return Err(GxtbError::InvalidInput(
            "dynamic beta, open shell: the field triple grew frozen scalars; they would have to \
             enter once, on the alpha block only"
                .to_string(),
        ));
    }
    let signed = signed_open_shell_legs(
        propagators,
        &legs,
        &plan.slot_group,
        &plan.slot_frequency,
        odd.as_ref(),
    )?;
    let [group_a, group_b, group_c] = plan.slot_group;
    let base = SpinDensities {
        alpha: &paired.base[0],
        beta: &paired.base[1],
    };
    let mut tensor = [[[0.0_f64; 3]; 3]; 3];
    let mut spin_even = [[[[0.0_f64; 3]; 3]; 3]; 2];
    let mut spin_odd = [[[[0.0_f64; 3]; 3]; 3]; 2];
    // The odd-sector objects of every slot leg per spin, and the total
    // first-order shell charges of every slot leg (time-odd exchange only).
    let odd_objects = match &odd {
        None => None,
        Some(odd) => {
            let mut per_slot = Vec::with_capacity(3);
            let mut charges = Vec::with_capacity(3);
            for slot in 0..3 {
                let mut per_axis = Vec::with_capacity(3);
                let mut charge_axis = Vec::with_capacity(3);
                for axis in 0..3 {
                    let spins = &signed[slot][axis];
                    per_axis.push([
                        odd.leg(0, &spins[0].even, &spins[0].odd)?,
                        odd.leg(1, &spins[1].even, &spins[1].odd)?,
                    ]);
                    let group = plan.slot_group[slot];
                    let mut total = legs[group][0][axis].density.clone();
                    total.add_assign(&legs[group][1][axis].density)?;
                    charge_axis.push(odd.shell_charge_response(&generated.scc_potential, &total)?);
                }
                per_slot.push(per_axis);
                charges.push(charge_axis);
            }
            Some((per_slot, charges))
        }
    };
    for b in 0..3 {
        for c in 0..3 {
            let (g_alpha, g_beta) = unrestricted_g_bilinear(
                &generated.electronic_state,
                &generated.scc_potential,
                options_scf,
                base,
                SpinDensities {
                    alpha: &legs[group_b][0][b].density,
                    beta: &legs[group_b][1][b].density,
                },
                SpinDensities {
                    alpha: &legs[group_c][0][c].density,
                    beta: &legs[group_c][1][c].density,
                },
            )?;
            let blocks = [&g_alpha, &g_beta];
            for a in 0..3 {
                let axes = [a, b, c];
                let slot_legs: [[&FirstOrderLeg; 3]; 2] = std::array::from_fn(|spin| {
                    [
                        &legs[group_a][spin][a],
                        &legs[group_b][spin][b],
                        &legs[group_c][spin][c],
                    ]
                });
                // The static open-shell sum, spelled out: 0.0 + alpha + beta.
                let mut e3 = 0.0;
                for spin in 0..2 {
                    let block = blocks[spin];
                    let spin_legs = slot_legs[spin];
                    let mut g = |x: &Matrix, y: &Matrix| -> Result<Matrix> {
                        if !std::ptr::eq(x, &spin_legs[1].density)
                            || !std::ptr::eq(y, &spin_legs[2].density)
                        {
                            return Err(GxtbError::InvalidInput(
                                "dynamic beta, open shell: the 2n+1 assembly asked g_s[.,.] for \
                                 densities other than the legs of slots 1 and 2; the hoisted \
                                 spin block does not answer that question"
                                    .to_string(),
                            ));
                        }
                        Ok(block.clone())
                    };
                    let even = third_derivative(
                        propagators[spin],
                        spin_legs,
                        &frozen,
                        &mut g,
                        status,
                        &options.assembly,
                    )?;
                    spin_even[spin][a][b][c] = -even;
                    e3 += even;
                }
                // (24.19) per spin, SKIPPED when either odd half is an exact
                // zero (static slots), so the static arguments are the static
                // open-shell route bit for bit.
                for spin in 0..2 {
                    let mut odd = 0.0;
                    for i in 0..3 {
                        let (j, k) = ThirdOrderFrozen::complement(i);
                        let (signed_j, signed_k) =
                            (&signed[j][axes[j]][spin], &signed[k][axes[k]][spin]);
                        if signed_j.is_static() || signed_k.is_static() {
                            continue;
                        }
                        let value = odd_odd_trace(
                            propagators[spin],
                            &slot_legs[spin][i].fock_mo,
                            &slot_legs[spin][i].multiplier_mo,
                            &signed_j.odd,
                            &signed_k.odd,
                        )?;
                        odd += value;
                        e3 += value;
                    }
                    spin_odd[spin][a][b][c] = -odd;
                }
                // The time-odd exchange per spin channel.
                if let (Some(kernel), Some((odd_legs, charges))) = (&odd, &odd_objects) {
                    let potential = &generated.scc_potential;
                    let base_charges = &generated.shell_charges;
                    for spin in 0..2 {
                        let slot_odd = [
                            &odd_legs[0][a][spin],
                            &odd_legs[1][b][spin],
                            &odd_legs[2][c][spin],
                        ];
                        let mut derivative = |slot: usize, density: &Matrix| -> Result<Matrix> {
                            kernel.kernel_charge_derivative(
                                potential,
                                base_charges,
                                &charges[slot][axes[slot]],
                                density,
                            )
                        };
                        let value = crate::response::time_odd_exchange::beta_correction(
                            kernel,
                            spin,
                            slot_odd,
                            &mut derivative,
                        )?;
                        spin_odd[spin][a][b][c] -= value;
                        e3 += value;
                    }
                }
                tensor[a][b][c] = -e3;
            }
        }
    }
    Ok(OpenShellBeta {
        tensor,
        solve_count,
        converged: report.converged,
        max_residual: report.max_residual,
        warnings: report.warnings,
        spin_even,
        spin_odd,
    })
}

/// The open-shell `gamma(-omega_sigma; omega_1, omega_2, omega_3)` tensor
/// (theory §24.11.4): legs per `|w|` group, the pairs of the three pairings
/// keyed on their SIGNED leg frequencies with the per-spin odd sector, the
/// per-spin `UuBlock`s and variations with the coupled kernel images, and
/// `fourth_derivative` per spin (summed as `fourth_derivative_unrestricted`
/// sums it) plus (24.24) per spin.
///
/// # Errors
/// A restricted or smeared state, an unconverged solve under the default
/// assembly policy, any solver or kernel failure.
pub(crate) fn gamma_tensor_open_shell(
    generated: &mut GeneratedScfState,
    options_scf: &GeneratedScfOptions,
    options: &DynamicGammaOptions,
    plan: &FrequencyPlan,
) -> Result<OpenShellGamma> {
    refuse_smeared_reference(
        &generated.electronic_state,
        "the open-shell frequency-dependent second hyperpolarizability",
    )?;
    let density_total = total_density(generated)?;
    let field_operators = field_coupling_operators(&mut generated.scc_potential, &density_total)?;
    let paired = UnrestrictedPaired::from_state(generated)?;
    let propagators = [&paired.system.alpha, &paired.system.beta];
    let odd = if options.time_odd_exchange {
        Some(
            crate::response::time_odd_exchange::TimeOddExchange::unrestricted(
                generated,
                &paired.system,
            )?,
        )
    } else {
        None
    };

    // ---- the legs, one coupled two-spin solve per (|w| group, axis) --------
    let mut report = ResponseReport::new();
    let mut legs: Vec<SpinLegs> = Vec::with_capacity(plan.groups.len());
    for omega in &plan.groups {
        legs.push(field_legs_open_shell_with(
            generated,
            options_scf,
            &paired,
            &field_operators,
            *omega,
            &options.solver,
            &mut report,
            odd.as_ref(),
        )?);
    }
    let mut solve_count = 3 * plan.groups.len();
    let mut converged = report.converged;
    let mut max_residual = report.max_residual;
    let mut warnings = report.warnings;
    let signed = signed_open_shell_legs(
        propagators,
        &legs,
        &plan.slot_group,
        &plan.slot_frequency,
        odd.as_ref(),
    )?;

    // The time-odd objects of every slot leg per spin, and the TOTAL
    // first-order charges of every slot leg (time-odd exchange only).
    type OddLegs = Vec<Vec<[crate::response::time_odd_exchange::OddLeg; 2]>>;
    let (odd_legs, leg_charges): (OddLegs, Vec<Vec<Vec<f64>>>) = match &odd {
        None => (Vec::new(), Vec::new()),
        Some(kernel) => {
            let mut per_slot = Vec::with_capacity(4);
            let mut charges = Vec::with_capacity(4);
            for slot in 0..4 {
                let mut per_axis = Vec::with_capacity(3);
                let mut charge_axis = Vec::with_capacity(3);
                for axis in 0..3 {
                    let spins = &signed[slot][axis];
                    per_axis.push([
                        kernel.leg(0, &spins[0].even, &spins[0].odd)?,
                        kernel.leg(1, &spins[1].even, &spins[1].odd)?,
                    ]);
                    let group = plan.slot_group[slot];
                    let mut total = legs[group][0][axis].density.clone();
                    total.add_assign(&legs[group][1][axis].density)?;
                    charge_axis
                        .push(kernel.shell_charge_response(&generated.scc_potential, &total)?);
                }
                per_slot.push(per_axis);
                charges.push(charge_axis);
            }
            (per_slot, charges)
        }
    };

    // ---- the pairs of the three pairings, one coupled solve each ----------
    // Keyed exactly as the closed shell keys them (theory 24.10.5): the two
    // SIGNED leg frequencies, the groups and the axes.
    let field_zeros = FrozenPairUnrestricted {
        fock: None,
        overlap: None,
        fock_p_a: None,
        fock_p_b: None,
        provenance: Provenance::Analytic,
    };
    let mut pair_store: Vec<[SecondOrderPairObjects; 2]> = Vec::new();
    let mut odd_store: Vec<Option<[OddVariation; 2]>> = Vec::new();
    let mut pair_index: HashMap<PairKey, usize> = HashMap::new();
    for pairing in &PAIRINGS {
        let (slot_i, slot_j) = pairing[0];
        let (gi, gj) = (plan.slot_group[slot_i], plan.slot_group[slot_j]);
        for axis_i in 0..3 {
            for axis_j in 0..3 {
                let key = plan.pair_key(slot_i, slot_j, axis_i, axis_j);
                if pair_index.contains_key(&key) {
                    continue;
                }
                let (ai, aj) = (key.4, key.5);
                let legs_a = [&legs[gi][0][ai], &legs[gi][1][ai]];
                let legs_b = [&legs[gj][0][aj], &legs[gj][1][aj]];
                let (signed_a, signed_b) = (&signed[slot_i][ai], &signed[slot_j][aj]);
                let odd_pairs = match &odd {
                    None => None,
                    Some(kernel) => {
                        let potential = &generated.scc_potential;
                        let base = &generated.shell_charges;
                        let mut symmetric: Option<Matrix> = None;
                        let mut derivatives = Vec::with_capacity(2);
                        for spin in 0..2 {
                            let (oa, ob) =
                                (&odd_legs[slot_i][ai][spin], &odd_legs[slot_j][aj][spin]);
                            let cross = kernel.symmetric_cross_fock(
                                spin,
                                potential,
                                base,
                                &oa.density,
                                &ob.density,
                            )?;
                            match &mut symmetric {
                                None => symmetric = Some(cross),
                                Some(total) => total.add_assign(&cross)?,
                            }
                            let mut derivative = kernel.kernel_charge_derivative(
                                potential,
                                base,
                                &leg_charges[slot_i][ai],
                                &ob.density,
                            )?;
                            derivative.add_assign(&kernel.kernel_charge_derivative(
                                potential,
                                base,
                                &leg_charges[slot_j][aj],
                                &oa.density,
                            )?)?;
                            derivatives.push(derivative);
                        }
                        let symmetric = symmetric.ok_or_else(|| missing("odd cross Fock"))?;
                        let [d_alpha, d_beta]: [Matrix; 2] = derivatives
                            .try_into()
                            .map_err(|_| missing("two spin odd derivatives"))?;
                        Some([
                            crate::response::time_odd_exchange::OddPair {
                                odd: kernel,
                                channel: 0,
                                leg_a: &odd_legs[slot_i][ai][0],
                                leg_b: &odd_legs[slot_j][aj][0],
                                symmetric_fock_ao: symmetric.clone(),
                                kernel_derivative_ao: d_alpha,
                            },
                            crate::response::time_odd_exchange::OddPair {
                                odd: kernel,
                                channel: 1,
                                leg_a: &odd_legs[slot_i][ai][1],
                                leg_b: &odd_legs[slot_j][aj][1],
                                symmetric_fock_ao: symmetric,
                                kernel_derivative_ao: d_beta,
                            },
                        ])
                    }
                };
                let response = second_order_pair_response_unrestricted_time_odd(
                    generated,
                    options_scf,
                    &options.solver,
                    &paired.system,
                    &paired.response_system,
                    legs_a,
                    legs_b,
                    &field_zeros,
                    Some(SignedPairUnrestricted {
                        leg_a: [&signed_a[0], &signed_a[1]],
                        leg_b: [&signed_b[0], &signed_b[1]],
                        sc: [&paired.sc[0], &paired.sc[1]],
                        sc_t: [&paired.sc_t[0], &paired.sc_t[1]],
                        scale: [&paired.scale[0], &paired.scale[1]],
                    }),
                    odd_pairs.as_ref().map(|pairs| [&pairs[0], &pairs[1]]),
                )?;
                solve_count += 1;
                converged &= response.even.report.converged;
                max_residual = max_residual.max(response.even.report.max_residual);
                warnings.extend(response.even.report.warnings.iter().cloned());
                let pair_status = SolveStatus::from_report(&response.even.report);
                let solved = response.even.u_vo.to_ov_matrices(&paired.response_system)?;
                if solved.len() != 2 {
                    return Err(missing("two spin amplitude blocks of a pair solve"));
                }
                // The completed pair per spin, as the quartic engine completes
                // it: U^{(ab),s} (closed-form oo + solved vo), the FULL
                // F^{(ab),s} = g_s + K_s[P^{(ab),a}, P^{(ab),b}], and the
                // multiplier — the static Hermitian form for a static pair,
                // the per-spin KET multiplier (24.23) split into its even and
                // odd halves otherwise.
                let (kernel_alpha, kernel_beta) = ucphf_analytic_kernel_apply(
                    &generated.electronic_state,
                    &mut generated.scc_potential,
                    options_scf,
                    &paired.base[0],
                    &paired.base[1],
                    &response.even.p_ab[0],
                    &response.even.p_ab[1],
                )?;
                let kernels = [kernel_alpha, kernel_beta];
                let dynamic = !(signed_a
                    .iter()
                    .chain(signed_b.iter())
                    .all(SignedFirstOrder::is_static));
                let mut objects: Vec<SecondOrderPairObjects> = Vec::with_capacity(2);
                let mut odd_parts: Vec<OddVariation> = Vec::with_capacity(2);
                for spin in 0..2 {
                    let propagator = propagators[spin];
                    let n = propagator.num_orbitals();
                    let mut rotation = Matrix::zeros(n, n);
                    for (r, &i) in propagator.occupied().iter().enumerate() {
                        for (c, &j) in propagator.occupied().iter().enumerate() {
                            rotation[(i, j)] = response.even.u_oo[spin][(r, c)];
                        }
                    }
                    for &v in propagator.virtuals() {
                        for &i in propagator.occupied() {
                            rotation[(v, i)] = solved[spin][(v, i)];
                        }
                    }
                    let mut fock_ao = response.even.fock_ab_bilinear_ao[spin].clone();
                    fock_ao.add_assign(&kernels[spin])?;
                    let mut fock_mo = propagator.fock_to_mo(&fock_ao)?;
                    let multiplier_mo = if dynamic {
                        // With the time-odd exchange the multiplier takes the
                        // FULL Focks (as in the closed shell).
                        let (full_a, full_b);
                        let (leg_a_full, leg_b_full) = match &odd_pairs {
                            None => (legs_a[spin], legs_b[spin]),
                            Some(pairs) => {
                                let pair = &pairs[spin];
                                fock_mo
                                    .add_assign(&propagator.fock_to_mo(&pair.symmetric_fock_ao)?)?;
                                fock_mo.add_assign(
                                    &pair.second_order_fock_mo(&response.odd_rotation[spin])?,
                                )?;
                                let mut a = legs_a[spin].clone();
                                a.fock_mo.add_assign(&pair.leg_a.fock_mo)?;
                                let mut b = legs_b[spin].clone();
                                b.fock_mo.add_assign(&pair.leg_b.fock_mo)?;
                                full_a = a;
                                full_b = b;
                                (&full_a, &full_b)
                            }
                        };
                        let ket = signed_second_order_multiplier(
                            propagator,
                            leg_a_full,
                            &signed_a[spin],
                            leg_b_full,
                            &signed_b[spin],
                            &rotation,
                            &response.odd_rotation[spin],
                            &fock_mo,
                        )?;
                        let (even_part, odd_part) = symmetric_split(&ket);
                        odd_parts.push(OddVariation {
                            rotation: response.odd_rotation[spin].clone(),
                            multiplier_mo: odd_part,
                        });
                        even_part
                    } else {
                        second_order_multiplier(
                            propagator,
                            legs_a[spin],
                            legs_b[spin],
                            &rotation,
                            &fock_mo,
                        )?
                    };
                    objects.push(SecondOrderPairObjects {
                        rotation,
                        density: response.even.p_ab[spin].clone(),
                        fock_ao,
                        overlap_ao: None,
                        multiplier_mo,
                        status: pair_status,
                    });
                }
                let objects: [SecondOrderPairObjects; 2] = objects
                    .try_into()
                    .map_err(|_| missing("two spin pair objects"))?;
                let odd = if dynamic {
                    let parts: [OddVariation; 2] = odd_parts
                        .try_into()
                        .map_err(|_| missing("two spin odd variations"))?;
                    Some(parts)
                } else {
                    None
                };
                pair_index.insert(key, pair_store.len());
                pair_store.push(objects);
                odd_store.push(odd);
            }
        }
    }

    // ---- the hoisted kernel tables, per spin with the COUPLED kernel ------
    let frozen = FourthOrderFrozen::field_quadruple()?;
    let mut coupled = |dp_alpha: &Matrix, dp_beta: &Matrix| -> Result<(Matrix, Matrix)> {
        ucphf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            options_scf,
            &paired.base[0],
            &paired.base[1],
            dp_alpha,
            dp_beta,
        )
    };
    // One pair of blocks per (group, group, w_i w_j, canonical axes): each
    // spin's SYMMETRIC P^{(ij),s}_UU is its Z-leg block minus its own
    // D_i f D_jᵀ + D_j f D_iᵀ (theory (24.18) per spin), and the kernel image
    // of BOTH channels' blocks is what each spin's K_s sees.
    let mut uu_blocks: HashMap<UuKey, [UuBlock; 2]> = HashMap::new();
    for ((i, j), _) in SLOT_PAIRS.iter() {
        let (gi, gj) = (plan.slot_group[*i], plan.slot_group[*j]);
        for axis_i in 0..3 {
            for axis_j in 0..3 {
                let key = plan.uu_key(*i, *j, axis_i, axis_j);
                if uu_blocks.contains_key(&key) {
                    continue;
                }
                let (ai, aj) = (key.3, key.4);
                let dynamic = !(signed[*i][ai][0].is_static() || signed[*j][aj][0].is_static());
                let mut densities: Vec<Matrix> = Vec::with_capacity(2);
                for spin in 0..2 {
                    let f = &propagators[spin].occupations;
                    let mut core = density_uu_core(
                        &legs[gi][spin][ai].rotation,
                        &legs[gj][spin][aj].rotation,
                        f,
                    )?;
                    if dynamic {
                        core.add_scaled_assign(
                            &density_uu_core(
                                &signed[*i][ai][spin].odd,
                                &signed[*j][aj][spin].odd,
                                f,
                            )?,
                            -1.0,
                        )?;
                    }
                    densities.push(to_ao(propagators[spin], &core)?);
                }
                let (kernel_alpha, kernel_beta) = coupled(&densities[0], &densities[1])?;
                let [density_alpha, density_beta]: [Matrix; 2] = densities
                    .try_into()
                    .map_err(|_| missing("two spin UU densities"))?;
                uu_blocks.insert(
                    key,
                    [
                        UuBlock {
                            density: density_alpha,
                            kernel: kernel_alpha,
                        },
                        UuBlock {
                            density: density_beta,
                            kernel: kernel_beta,
                        },
                    ],
                );
            }
        }
    }
    // The variations x^{(ij),s}: P^δ_s = C_s(δU f + f δUᵀ)C_sᵀ and
    // 𝐅^δ_s = C_sᵀ K_s[P^δ_a, P^δ_b] C_s (the quartic engine's construction).
    let mut variation_store: Vec<[VariationObjects; 2]> = Vec::with_capacity(pair_store.len());
    for pair in &pair_store {
        let mut densities: Vec<Matrix> = Vec::with_capacity(2);
        for spin in 0..2 {
            let occupied = scale_columns(&pair[spin].rotation, &propagators[spin].occupations);
            let mut core = occupied.transpose();
            core.add_assign(&occupied)?;
            densities.push(to_ao(propagators[spin], &core)?);
        }
        let (kernel_alpha, kernel_beta) = coupled(&densities[0], &densities[1])?;
        let kernels = [kernel_alpha, kernel_beta];
        let mut variations: Vec<VariationObjects> = Vec::with_capacity(2);
        for (spin, density) in densities.into_iter().enumerate() {
            variations.push(VariationObjects {
                rotation: pair[spin].rotation.clone(),
                multiplier_mo: pair[spin].multiplier_mo.clone(),
                density,
                fock_mo: propagators[spin].fock_to_mo(&kernels[spin])?,
                status: pair[spin].status,
            });
        }
        variation_store.push(
            variations
                .try_into()
                .map_err(|_| missing("two spin variations"))?,
        );
    }

    // ---- the time-odd objects of the variations and UU blocks -------------
    type OddVariations = Vec<([crate::response::time_odd_exchange::OddLeg; 2], Vec<f64>)>;
    let mut odd_variations: OddVariations = Vec::new();
    let mut odd_uu_cache: HashMap<
        (usize, usize, usize, usize),
        [crate::response::time_odd_exchange::OddUuBlock; 2],
    > = HashMap::new();
    let mut uu_charge_cache: HashMap<UuKey, Vec<f64>> = HashMap::new();
    if let Some(kernel) = &odd {
        for (variations, odd_half) in variation_store.iter().zip(&odd_store) {
            let mut per_spin = Vec::with_capacity(2);
            for spin in 0..2 {
                let n = propagators[spin].num_orbitals();
                let zero = Matrix::zeros(n, n);
                let d = odd_half.as_ref().map_or(&zero, |o| &o[spin].rotation);
                per_spin.push(kernel.leg(spin, &variations[spin].rotation, d)?);
            }
            let mut total = variations[0].density.clone();
            total.add_assign(&variations[1].density)?;
            let charges = kernel.shell_charge_response(&generated.scc_potential, &total)?;
            let [a, b]: [crate::response::time_odd_exchange::OddLeg; 2] = per_spin
                .try_into()
                .map_err(|_| missing("two spin odd variations"))?;
            odd_variations.push(([a, b], charges));
        }
        for ((i, j), _) in SLOT_PAIRS.iter() {
            for axis_i in 0..3 {
                for axis_j in 0..3 {
                    let blocks = [
                        kernel.uu_block(0, &odd_legs[*i][axis_i][0], &odd_legs[*j][axis_j][0])?,
                        kernel.uu_block(1, &odd_legs[*i][axis_i][1], &odd_legs[*j][axis_j][1])?,
                    ];
                    odd_uu_cache.insert((*i, *j, axis_i, axis_j), blocks);
                    let key = plan.uu_key(*i, *j, axis_i, axis_j);
                    if let Entry::Vacant(entry) = uu_charge_cache.entry(key) {
                        let mut total = uu_blocks[&key][0].density.clone();
                        total.add_assign(&uu_blocks[&key][1].density)?;
                        entry.insert(
                            kernel.shell_charge_response(&generated.scc_potential, &total)?,
                        );
                    }
                }
            }
        }
    }

    // ---- the component loop -------------------------------------------------
    let time_odd_kernel = odd.as_ref();
    let state = &generated.electronic_state;
    let potential = &generated.scc_potential;
    let base = SpinDensities {
        alpha: &paired.base[0],
        beta: &paired.base[1],
    };
    let status = SolveStatus {
        converged,
        max_residual,
        iterations: 0,
    };
    let mut g_cache: HashMap<(usize, usize), [Matrix; 2]> = HashMap::new();
    let mut h_cache: HashMap<(usize, usize, usize), [Matrix; 2]> = HashMap::new();
    let mut static_pairings = plan
        .slot_frequency
        .iter()
        .all(|w| *w == 0.0)
        .then_some([[[[0.0_f64; 3]; 3]; 3]; 3]);
    let mut tensor = [[[[0.0_f64; 3]; 3]; 3]; 3];
    let mut spin_even = [[[[[0.0_f64; 3]; 3]; 3]; 3]; 2];
    let mut spin_odd = [[[[[0.0_f64; 3]; 3]; 3]; 3]; 2];
    for alpha in 0..3 {
        for beta in 0..3 {
            for gamma in 0..3 {
                for delta in 0..3 {
                    let axes = [alpha, beta, gamma, delta];
                    let leg_id: [usize; 4] =
                        std::array::from_fn(|slot| plan.slot_group[slot] * 3 + axes[slot]);
                    // g_s for every ORDERED leg pair the assembly asks for
                    // (the six of the UU line, the three of the pairings),
                    // built once, in the order asked — the quartic engine's
                    // table.
                    let mut g_keys: Vec<(usize, usize)> = Vec::with_capacity(9);
                    for (_, (k, l)) in SLOT_PAIRS {
                        g_keys.push((leg_id[k], leg_id[l]));
                    }
                    for [_, (k, l)] in PAIRINGS {
                        g_keys.push((leg_id[k], leg_id[l]));
                    }
                    for key in g_keys {
                        if g_cache.contains_key(&key) {
                            continue;
                        }
                        let (x, y) = key;
                        let (g_alpha, g_beta) = unrestricted_g_bilinear(
                            state,
                            potential,
                            options_scf,
                            base,
                            SpinDensities {
                                alpha: &leg_at(&legs, x, 0).density,
                                beta: &leg_at(&legs, x, 1).density,
                            },
                            SpinDensities {
                                alpha: &leg_at(&legs, y, 0).density,
                                beta: &leg_at(&legs, y, 1).density,
                            },
                        )?;
                        g_cache.insert(key, [g_alpha, g_beta]);
                    }
                    // h_σ[P^1, P^2, P^3] in SLOT
                    // order (the quartic engine does not sort it).
                    let h_key = (leg_id[1], leg_id[2], leg_id[3]);
                    let h_blocks: &[Matrix; 2] = match h_cache.entry(h_key) {
                        Entry::Occupied(slot) => slot.into_mut(),
                        Entry::Vacant(slot) => {
                            let spin_densities = |id: usize| SpinDensities {
                                alpha: &leg_at(&legs, id, 0).density,
                                beta: &leg_at(&legs, id, 1).density,
                            };
                            slot.insert(unrestricted_h_trilinear(
                                state,
                                potential,
                                options_scf,
                                base,
                                [h_key.0, h_key.1, h_key.2].map(spin_densities),
                            )?)
                        }
                    };
                    let pair_of: [usize; 3] = std::array::from_fn(|p| {
                        let (i, j) = PAIRINGS[p][0];
                        pair_index[&plan.pair_key(i, j, axes[i], axes[j])]
                    });
                    let mut even = [0.0_f64; 2];
                    let mut odd = [0.0_f64; 2];
                    for spin in 0..2 {
                        let component_legs: [&FirstOrderLeg; 4] =
                            std::array::from_fn(|slot| leg_at(&legs, leg_id[slot], spin));
                        let uu: [&UuBlock; 6] = std::array::from_fn(|p| {
                            let ((i, j), _) = SLOT_PAIRS[p];
                            &uu_blocks[&plan.uu_key(i, j, axes[i], axes[j])][spin]
                        });
                        let variation: [&VariationObjects; 3] =
                            std::array::from_fn(|p| &variation_store[pair_of[p]][spin]);
                        let id_of = |m: &Matrix| -> Result<usize> {
                            component_legs
                                .iter()
                                .position(|leg| std::ptr::eq(m, &leg.density))
                                .map(|slot| leg_id[slot])
                                .ok_or_else(|| {
                                    GxtbError::InvalidInput(
                                        "dynamic gamma, open shell: the 2n+2 assembly asked a \
                                         kernel for a density that is not one of the legs it was \
                                         handed"
                                            .to_string(),
                                    )
                                })
                        };
                        let g_table = &g_cache;
                        let mut g = |x: &Matrix, y: &Matrix| -> Result<Matrix> {
                            let key = (id_of(x)?, id_of(y)?);
                            let blocks = g_table.get(&key).ok_or_else(|| {
                                GxtbError::InvalidInput(format!(
                                    "dynamic gamma, open shell: g for the leg pair {key:?} was \
                                     not prepared"
                                ))
                            })?;
                            Ok(blocks[spin].clone())
                        };
                        let mut h = |x: &Matrix, y: &Matrix, z: &Matrix| -> Result<Matrix> {
                            let key = (id_of(x)?, id_of(y)?, id_of(z)?);
                            if key != h_key {
                                return Err(GxtbError::InvalidInput(format!(
                                    "dynamic gamma, open shell: h was asked for {key:?} but \
                                     prepared for {h_key:?}"
                                )));
                            }
                            Ok(h_blocks[spin].clone())
                        };
                        if let Some(pairings) = &mut static_pairings {
                            pairings[alpha][beta][gamma][delta] +=
                                super::assembly_2np2::pairing_term(
                                    propagators[spin],
                                    variation[0],
                                    component_legs[2],
                                    component_legs[3],
                                    &mut g,
                                )?;
                        }
                        even[spin] = fourth_derivative(
                            propagators[spin],
                            component_legs,
                            uu,
                            variation,
                            &frozen,
                            &mut g,
                            &mut h,
                            status,
                            &options.assembly,
                        )?;
                        // (24.24) per spin, per pairing; SKIPPED when every
                        // odd half involved is an exact zero.
                        for (p, pairing) in PAIRINGS.iter().enumerate() {
                            let (k, l) = pairing[1];
                            let odd_variation =
                                odd_store[pair_of[p]].as_ref().map(|parts| &parts[spin]);
                            let (signed_k, signed_l) =
                                (&signed[k][axes[k]][spin], &signed[l][axes[l]][spin]);
                            if odd_variation.is_none()
                                && (signed_k.is_static() || signed_l.is_static())
                            {
                                continue;
                            }
                            odd[spin] += odd_pairing_correction(
                                propagators[spin],
                                variation[p],
                                odd_variation,
                                component_legs[k],
                                &signed_k.odd,
                                component_legs[l],
                                &signed_l.odd,
                            )?;
                        }
                    }
                    // The time-odd exchange per spin channel.
                    if let Some(kernel) = time_odd_kernel {
                        let charges: [&[f64]; 4] =
                            std::array::from_fn(|slot| leg_charges[slot][axes[slot]].as_slice());
                        let uu_q: [&[f64]; 6] = std::array::from_fn(|p| {
                            let ((i, j), _) = SLOT_PAIRS[p];
                            uu_charge_cache[&plan.uu_key(i, j, axes[i], axes[j])].as_slice()
                        });
                        for spin in 0..2 {
                            let legs_odd: [&crate::response::time_odd_exchange::OddLeg; 4] =
                                std::array::from_fn(|slot| &odd_legs[slot][axes[slot]][spin]);
                            let uu_odd: [&crate::response::time_odd_exchange::OddUuBlock; 6] =
                                std::array::from_fn(|p| {
                                    let ((i, j), _) = SLOT_PAIRS[p];
                                    &odd_uu_cache[&(i, j, axes[i], axes[j])][spin]
                                });
                            let variations: [(&crate::response::time_odd_exchange::OddLeg, &[f64]);
                                3] = std::array::from_fn(|p| {
                                let (legs, q) = &odd_variations[pair_of[p]];
                                (&legs[spin], q.as_slice())
                            });
                            odd[spin] += crate::response::time_odd_exchange::gamma_correction(
                                kernel,
                                spin,
                                potential,
                                &generated.shell_charges,
                                legs_odd,
                                charges,
                                uu_odd,
                                uu_q,
                                variations,
                            )?;
                        }
                    }
                    // The static open-shell sum (`fourth_derivative_unrestricted`:
                    // alpha, then beta), then the odd corrections.
                    let mut e4 = even[0];
                    e4 += even[1];
                    e4 += odd[0];
                    e4 += odd[1];
                    for spin in 0..2 {
                        spin_even[spin][alpha][beta][gamma][delta] = -even[spin];
                        spin_odd[spin][alpha][beta][gamma][delta] = -odd[spin];
                    }
                    tensor[alpha][beta][gamma][delta] = -e4;
                }
            }
        }
    }
    let static_pairing_asymmetry = static_pairings.map(|p| {
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for a in 0..3 {
            for b in a..3 {
                for c in 0..3 {
                    for d in c..3 {
                        worst = worst.max((p[a][b][c][d] - p[c][d][a][b]).abs());
                        scale = scale.max(p[a][b][c][d].abs());
                    }
                }
            }
        }
        if scale > 0.0 { worst / scale } else { 0.0 }
    });
    Ok(OpenShellGamma {
        static_pairing_asymmetry,
        tensor,
        solve_count,
        converged,
        max_residual,
        warnings,
        spin_even,
        spin_odd,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::assembly_2np1::{scale_rows, trace_ab, unrestricted_system};
    use crate::response::assembly_2np2::pairing_term;
    use crate::response::dynamic_beta::{
        BetaFrequencies, DynamicFirstHyperpolarizability, dynamic_beta_from_state,
        dynamic_first_hyperpolarizability,
    };
    use crate::response::dynamic_hyperpolarizability::{
        DynamicHyperpolarizability, GammaFrequencies, dynamic_gamma_from_state,
        dynamic_second_hyperpolarizability,
    };
    use crate::response::dynamic_polarizability::{
        DynamicPolarizabilityOptions, dynamic_polarizability, rpa_field_spectrum,
    };
    use crate::response::hyperpolarizability::analytic_hyperpolarizability;
    use crate::response::perturbation::{OperatorParity, PerturbationId};
    use crate::response::quartic_force::{
        AnalyticQuarticOptions, Slot, analytic_fourth_derivatives_along,
    };
    use crate::response::second_hyperpolarizability::{
        analytic_second_hyperpolarizability_applies, analytic_second_hyperpolarizability_scope,
    };
    use crate::response::second_order::second_order_pair_response_unrestricted_at_frequency;
    use crate::response::second_order::signed_first_order_unrestricted;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number,
            position,
        }
    }

    /// A distorted NH₂ radical (doublet), no symmetry — the fixture of the
    /// open-shell quartic engine's gates (`tests/analytic_quartic_uhf.rs`).
    fn amino_radical() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                atom(7, [0.02, 0.03, 0.05]),
                atom(1, [1.52, 1.21, -0.10]),
                atom(1, [-1.55, 1.15, 0.20]),
            ],
            0,
            2,
        )
        .expect("NH2 radical")
    }

    /// A distorted methylene CH₂ near its bent triplet ground-state geometry,
    /// no symmetry. `multiplicity` 3 is the open shell; 1 is the RESTRICTED
    /// singlet on the SAME geometry, the comparison that makes the per-spin
    /// route's difference visible.
    fn methylene(multiplicity: u8) -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                atom(6, [0.01, -0.02, 0.03]),
                atom(1, [1.90, 1.05, 0.12]),
                atom(1, [-1.85, 1.12, -0.15]),
            ],
            0,
            multiplicity,
        )
        .expect("CH2")
    }

    /// Triplet O₂ (its axis tilted off `z`, so no Cartesian component is a
    /// symmetry zero).
    fn dioxygen() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![atom(8, [0.0, 0.0, 0.0]), atom(8, [0.03, 0.02, 2.28])],
            0,
            3,
        )
        .expect("O2")
    }

    /// Water, the signed dynamic-response legs fixture (three inequivalent axes).
    fn water() -> Molecule {
        Molecule::new(
            vec![
                atom(8, [0.0, 0.0, -0.143225]),
                atom(1, [0.0, 1.638036, 1.136548]),
                atom(1, [0.0, -1.638036, 1.136548]),
            ],
            0,
        )
        .expect("water")
    }

    /// The oracles' SCF (a field difference divides a density wobble by `h`
    /// or `h^2`); the same tolerances the closed-shell oracles use.
    fn tight_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-12);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-10);
        options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-10);
        options
    }

    fn max_abs3(t: &Tensor3) -> f64 {
        t.iter()
            .flatten()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    fn max_abs4(t: &Tensor4) -> f64 {
        t.iter()
            .flatten()
            .flatten()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    fn gap3(a: &Tensor3, b: &Tensor3) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    worst = worst.max((a[i][j][k] - b[i][j][k]).abs());
                }
            }
        }
        worst
    }

    fn gap4(a: &Tensor4, b: &Tensor4) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    for l in 0..3 {
                        worst = worst.max((a[i][j][k][l] - b[i][j][k][l]).abs());
                    }
                }
            }
        }
        worst
    }

    fn matrix_gap(a: &Matrix, b: &Matrix) -> f64 {
        a.data()
            .iter()
            .zip(b.data())
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
    }

    /// The lowest UHF (spin-conserving) RPA excitation of a state.
    fn lowest_excitation(generated: &mut GeneratedScfState, scf: &GeneratedScfOptions) -> f64 {
        rpa_field_spectrum(generated, scf, 1, &DynamicPolarizabilityOptions::default())
            .expect("lowest RPA root")
            .omegas[0]
    }

    // ------------------------------------------------------------------
    // Identities (no physics oracle needed)
    // ------------------------------------------------------------------

    /// Dense `A x = b` by Gaussian elimination with partial pivoting — a test
    /// oracle for the small Casida systems below, nothing more.
    fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
        let n = b.len();
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&r, &s| a[r][col].abs().total_cmp(&a[s][col].abs()))
                .expect("a pivot row");
            a.swap(col, pivot);
            b.swap(col, pivot);
            assert!(a[col][col].abs() > 1.0e-12, "singular test system");
            for row in (col + 1)..n {
                let factor = a[row][col] / a[col][col];
                for k in col..n {
                    a[row][k] -= factor * a[col][k];
                }
                b[row] -= factor * b[col];
            }
        }
        let mut x = vec![0.0; n];
        for row in (0..n).rev() {
            let mut value = b[row];
            for k in (row + 1)..n {
                value -= a[row][k] * x[k];
            }
            x[row] = value / a[row][row];
        }
        x
    }

    /// A symmetric, diagonally dominated (hence SPD) matrix with EVERY
    /// element non-zero — including the cross-spin blocks.
    fn spd(diag: &[f64], scale: f64, phase: f64) -> Vec<Vec<f64>> {
        let n = diag.len();
        let mut out = vec![vec![0.0; n]; n];
        for r in 0..n {
            for c in 0..n {
                let x = ((r * n + c) as f64 + phase).sin();
                let y = ((c * n + r) as f64 + phase).sin();
                out[r][c] = scale * (x + y);
            }
            out[r][r] += diag[r];
        }
        out
    }

    /// The full stacked Casida system `[[A − ω, B], [B, A + ω]] [X; Y] =
    /// −[V; s V]` with `A = (S⁺ + S⁻)/2`, `B = (S⁺ − S⁻)/2` over BOTH spins.
    fn casida(
        plus: &[Vec<f64>],
        minus: &[Vec<f64>],
        v: &[f64],
        omega: f64,
        sign: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let m = v.len();
        let mut big = vec![vec![0.0; 2 * m]; 2 * m];
        for r in 0..m {
            for c in 0..m {
                let a = 0.5 * (plus[r][c] + minus[r][c]);
                let b = 0.5 * (plus[r][c] - minus[r][c]);
                big[r][c] = a;
                big[r][m + c] = b;
                big[m + r][c] = b;
                big[m + r][m + c] = a;
            }
            big[r][r] -= omega;
            big[m + r][m + r] += omega;
        }
        let mut rhs = vec![0.0; 2 * m];
        for r in 0..m {
            rhs[r] = -v[r];
            rhs[m + r] = -sign * v[r];
        }
        let x = solve_dense(big, rhs);
        (x[..m].to_vec(), x[m..].to_vec())
    }

    /// Open-shell dynamic response (theory (24.28)): the per-spin signed leg IS the stacked
    /// two-spin Casida pair, for BOTH parities, with `A − B` AND `A + B`
    /// coupling the spins (so the constructor is tested on the partner it
    /// must take for a time-odd leg, the coupled `(A+B)⁻¹`, and not only on
    /// the crate's spin-diagonal `A − B = Δ`); `Y^σ(ω) = ±X^σ(−ω)` per spin.
    ///
    /// Non-vacuity: the SAME solved halves completed spin by spin (the
    /// block-diagonal partner) must MISS the Casida pair — otherwise the
    /// coupling would not be exercised and the pair constructor would be
    /// indistinguishable from two single-spin ones.
    ///
    /// Measured: 1.1e-16; the spin-by-spin completion misses by 4.0e-3
    /// (time-even) and 4.5e-4 (time-odd).
    #[test]
    fn the_per_spin_signed_leg_is_the_two_spin_casida_pair_for_both_parities() {
        let (m_alpha, m_beta) = (3usize, 2usize);
        let m = m_alpha + m_beta;
        let plus = spd(&[0.9, 1.2, 1.6, 1.1, 2.0], 0.04, 0.3);
        let minus = spd(&[0.7, 1.0, 1.3, 0.8, 1.7], 0.03, 1.1);
        let v = [0.31, -0.12, 0.27, 0.08, -0.19];
        let omega = 0.23_f64;
        let column = |values: &[f64]| -> Matrix {
            Matrix::from_vec(values.len(), 1, values.to_vec()).expect("column")
        };
        let split = |x: &[f64]| -> [Matrix; 2] { [column(&x[..m_alpha]), column(&x[m_alpha..])] };
        let stack = |pair: &[Matrix; 2]| -> Vec<f64> {
            let mut out = pair[0].data().to_vec();
            out.extend_from_slice(pair[1].data());
            out
        };
        let block_diagonal = |op: &[Vec<f64>]| -> Vec<Vec<f64>> {
            let mut out = op.to_vec();
            for (r, row) in out.iter_mut().enumerate() {
                for (c, value) in row.iter_mut().enumerate() {
                    if (r < m_alpha) != (c < m_alpha) {
                        *value = 0.0;
                    }
                }
            }
            out
        };
        assert_eq!(m, v.len());
        let mut worst = 0.0_f64;
        let mut coupling_effect = [0.0_f64; 2];
        for (index, (parity, sign)) in [
            (OperatorParity::Hermitian, 1.0),
            (OperatorParity::AntiHermitian, -1.0),
        ]
        .into_iter()
        .enumerate()
        {
            let (solved_op, partner_op) = match parity {
                OperatorParity::Hermitian => (&plus, &minus),
                OperatorParity::AntiHermitian => (&minus, &plus),
            };
            let mut paired = vec![vec![0.0; m]; m];
            for c in 0..m {
                let mut e = vec![0.0; m];
                e[c] = 1.0;
                let inverse = solve_dense(partner_op.clone(), e);
                for r in 0..m {
                    paired[r][c] = solved_op[r][c] - omega * omega * inverse[r];
                }
            }
            let solved = solve_dense(paired, v.iter().map(|x| -x).collect());
            let mut partner = |x: &[Matrix; 2]| -> Result<[Matrix; 2]> {
                Ok(split(&solve_dense(partner_op.clone(), stack(x))))
            };
            let legs = signed_first_order_unrestricted(parity, omega, split(&solved), &mut partner)
                .expect("signed legs");
            let diagonal = block_diagonal(partner_op);
            let mut spin_by_spin = |x: &[Matrix; 2]| -> Result<[Matrix; 2]> {
                Ok(split(&solve_dense(diagonal.clone(), stack(x))))
            };
            let naive =
                signed_first_order_unrestricted(parity, omega, split(&solved), &mut spin_by_spin)
                    .expect("spin-by-spin legs");
            let (x_ref, y_ref) = casida(&plus, &minus, &v, omega, sign);
            let (x_neg, _) = casida(&plus, &minus, &v, -omega, sign);
            let (x_ref, y_ref, x_neg) = (split(&x_ref), split(&y_ref), split(&x_neg));
            for spin in 0..2 {
                let ket = legs[spin].ket().expect("ket");
                let bra = legs[spin].bra().expect("bra");
                let reversed = legs[spin].at_negated_frequency().ket().expect("ket at -w");
                let naive_ket = naive[spin].ket().expect("naive ket");
                for r in 0..ket.nrows() {
                    worst = worst
                        .max((ket.data()[r] - x_ref[spin].data()[r]).abs())
                        .max((bra.data()[r] - y_ref[spin].data()[r]).abs())
                        .max((reversed.data()[r] - x_neg[spin].data()[r]).abs())
                        .max((bra.data()[r] - sign * x_neg[spin].data()[r]).abs());
                    coupling_effect[index] = coupling_effect[index]
                        .max((naive_ket.data()[r] - x_ref[spin].data()[r]).abs());
                }
                assert!(
                    legs[spin].even.max_abs() > 1.0e-3 && legs[spin].odd.max_abs() > 1.0e-3,
                    "{parity:?}, spin {spin}: a half is numerically zero, the identity would be \
                     vacuous"
                );
            }
        }
        println!(
            "open-shell dynamic response signed leg vs the dense two-spin Casida solve: worst element gap {worst:.3e}; \
             the spin-by-spin partner misses it by {:.3e} (time-even) and {:.3e} (time-odd)",
            coupling_effect[0], coupling_effect[1]
        );
        assert!(
            worst < 1.0e-13,
            "the per-spin signed leg is not the stacked Casida pair (worst {worst:.3e})"
        );
        assert!(
            coupling_effect[0] > 1.0e-4 && coupling_effect[1] > 1.0e-4,
            "the spin coupling of the partner is not exercised ({coupling_effect:?}); the gate \
             would pass for two single-spin constructors"
        );
        // ω = 0: the partner is never called and both odd halves are exact
        // zeros.
        let mut never = |_: &[Matrix; 2]| -> Result<[Matrix; 2]> {
            panic!("the partner inverse must not be called at w = 0")
        };
        let static_legs =
            signed_first_order_unrestricted(OperatorParity::Hermitian, 0.0, split(&v), &mut never)
                .expect("static legs");
        for leg in &static_legs {
            assert!(leg.is_static());
            assert!(leg.odd.data().iter().all(|x| x.to_bits() == 0));
        }
    }

    /// A deterministic filler for the algebraic identities below.
    struct Filler(u64);

    impl Filler {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        }

        fn block(&mut self, n: usize, rows: &[usize], cols: &[usize]) -> Matrix {
            let mut out = Matrix::zeros(n, n);
            for &r in rows {
                for &c in cols {
                    out[(r, c)] = self.next();
                }
            }
            out
        }

        fn symmetric_block(&mut self, n: usize, index: &[usize]) -> Matrix {
            let mut out = Matrix::zeros(n, n);
            for (p, &r) in index.iter().enumerate() {
                for &c in &index[p..] {
                    let value = self.next();
                    out[(r, c)] = value;
                    out[(c, r)] = value;
                }
            }
            out
        }

        fn antisymmetric_block(&mut self, n: usize, index: &[usize]) -> Matrix {
            let mut out = Matrix::zeros(n, n);
            for (p, &r) in index.iter().enumerate() {
                for &c in &index[p + 1..] {
                    let value = self.next();
                    out[(r, c)] = value;
                    out[(c, r)] = -value;
                }
            }
            out
        }
    }

    fn sum(a: &Matrix, b: &Matrix, sign: f64) -> Matrix {
        let mut out = a.clone();
        out.add_scaled_assign(b, sign).expect("shape");
        out
    }

    fn scaled_columns(m: &Matrix, d: &[f64]) -> Matrix {
        let mut out = m.clone();
        for r in 0..out.nrows() {
            for c in 0..out.ncols() {
                out[(r, c)] *= d[c];
            }
        }
        out
    }

    /// (24.23) on ONE channel's propagator: the ket multiplier under
    /// frequency reversal, `ε(−ω_a, −ω_b) = ε(ω_a, ω_b)ᵀ`, and its static
    /// reduction to the Hermitian form bit for bit. Returns
    /// `(reversal gap, antisymmetric half, scale, differing static bits)`.
    fn ket_multiplier_checks(
        propagator: &OccVirtResponsePropagator,
        seed: u64,
    ) -> (f64, f64, f64, usize) {
        let n = propagator.num_orbitals();
        let occupied = propagator.occupied_indices();
        let virtuals = propagator.virtual_indices();
        let mut fill = Filler(seed);
        let leg = |rotation: Matrix, fock_mo: Matrix| FirstOrderLeg {
            id: PerturbationId::ElectricField { axis: 0 },
            rotation,
            fock_mo,
            overlap_mo: Matrix::zeros(n, n),
            multiplier_mo: Matrix::zeros(n, n),
            density: Matrix::zeros(n, n),
        };
        let z_a = fill.block(n, &virtuals, &occupied);
        let z_b = fill.block(n, &virtuals, &occupied);
        let d_a = fill.block(n, &virtuals, &occupied);
        let d_b = fill.block(n, &virtuals, &occupied);
        let all: Vec<usize> = (0..n).collect();
        let leg_a = leg(z_a.clone(), fill.symmetric_block(n, &all));
        let leg_b = leg(z_b.clone(), fill.symmetric_block(n, &all));
        let fock_ab = fill.symmetric_block(n, &all);
        let z_ab_vo = fill.block(n, &virtuals, &occupied);
        let d_ab_vo = fill.block(n, &virtuals, &occupied);
        let (w_a, w_b) = (0.031_f64, -0.017_f64);
        let signed = |z: &Matrix, d: &Matrix, omega: f64| SignedFirstOrder {
            parity: OperatorParity::Hermitian,
            omega,
            even: z.clone(),
            odd: d.clone(),
        };
        let rotations = |sign: f64| -> (Matrix, Matrix) {
            let (x_a, y_a) = (sum(&z_a, &d_a, sign), sum(&z_a, &d_a, -sign));
            let (x_b, y_b) = (sum(&z_b, &d_b, sign), sum(&z_b, &d_b, -sign));
            let mut t = y_a.transpose().mul(&x_b).expect("T");
            t.add_assign(&y_b.transpose().mul(&x_a).expect("T"))
                .expect("T");
            let mut even = z_ab_vo.clone();
            let mut odd = d_ab_vo.scaled(sign);
            for &i in &occupied {
                for &j in &occupied {
                    even[(i, j)] = -0.25 * (t[(i, j)] + t[(j, i)]);
                    odd[(i, j)] = -0.25 * (t[(i, j)] - t[(j, i)]);
                }
            }
            (even, odd)
        };
        let (even_plus, odd_plus) = rotations(1.0);
        let (even_minus, odd_minus) = rotations(-1.0);
        let plus = signed_second_order_multiplier(
            propagator,
            &leg_a,
            &signed(&z_a, &d_a, w_a),
            &leg_b,
            &signed(&z_b, &d_b, w_b),
            &even_plus,
            &odd_plus,
            &fock_ab,
        )
        .expect("ket multiplier at +w");
        let minus = signed_second_order_multiplier(
            propagator,
            &leg_a,
            &signed(&z_a, &d_a.scaled(-1.0), -w_a),
            &leg_b,
            &signed(&z_b, &d_b.scaled(-1.0), -w_b),
            &even_minus,
            &odd_minus,
            &fock_ab,
        )
        .expect("ket multiplier at -w");
        let mut reversal = 0.0_f64;
        let mut antisym = 0.0_f64;
        for &i in &occupied {
            for &j in &occupied {
                reversal = reversal.max((plus[(i, j)] - minus[(j, i)]).abs());
                antisym = antisym.max((plus[(i, j)] - plus[(j, i)]).abs());
            }
        }
        // Static legs: the static Hermitian form, bit for bit.
        let zero = Matrix::zeros(n, n);
        let mut t_static = z_a.transpose().mul(&z_b).expect("T");
        t_static
            .add_assign(&z_b.transpose().mul(&z_a).expect("T"))
            .expect("T");
        let mut even_static = z_ab_vo.clone();
        for &i in &occupied {
            for &j in &occupied {
                even_static[(i, j)] = -0.5 * t_static[(i, j)];
            }
        }
        let mine = signed_second_order_multiplier(
            propagator,
            &leg_a,
            &signed(&z_a, &zero, 0.0),
            &leg_b,
            &signed(&z_b, &zero, 0.0),
            &even_static,
            &zero,
            &fock_ab,
        )
        .expect("static ket multiplier");
        let reference = second_order_multiplier(propagator, &leg_a, &leg_b, &even_static, &fock_ab)
            .expect("static multiplier");
        let differing = mine
            .data()
            .iter()
            .zip(reference.data())
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        (reversal, antisym, plus.max_abs(), differing)
    }

    /// (24.24) and (24.19) on ONE channel's propagator against the literal
    /// ket/bra substitution of §6.3 / §4. Returns `(pairing gap, odd
    /// correction, literal pairing, slot gap, literal slot)`.
    fn pairing_checks(
        propagator: &OccVirtResponsePropagator,
        seed: u64,
    ) -> (f64, f64, f64, f64, f64) {
        let n = propagator.num_orbitals();
        let occupied = propagator.occupied_indices();
        let virtuals = propagator.virtual_indices();
        let all: Vec<usize> = (0..n).collect();
        let f = &propagator.occupations;
        let mut fill = Filler(seed);
        let leg = |fill: &mut Filler| FirstOrderLeg {
            id: PerturbationId::ElectricField { axis: 1 },
            rotation: fill.block(n, &virtuals, &occupied),
            fock_mo: fill.symmetric_block(n, &all),
            overlap_mo: Matrix::zeros(n, n),
            multiplier_mo: fill.symmetric_block(n, &occupied),
            density: fill.symmetric_block(n, &all),
        };
        let leg_k = leg(&mut fill);
        let leg_l = leg(&mut fill);
        let d_k = fill.block(n, &virtuals, &occupied);
        let d_l = fill.block(n, &virtuals, &occupied);
        let mut z_delta = fill.block(n, &virtuals, &occupied);
        z_delta
            .add_assign(&fill.symmetric_block(n, &occupied))
            .expect("Z oo");
        let mut d_delta = fill.block(n, &virtuals, &occupied);
        d_delta
            .add_assign(&fill.antisymmetric_block(n, &occupied))
            .expect("D oo");
        let variation = VariationObjects {
            rotation: z_delta.clone(),
            multiplier_mo: fill.symmetric_block(n, &occupied),
            density: fill.symmetric_block(n, &all),
            fock_mo: fill.symmetric_block(n, &all),
            status: SolveStatus::clean(),
        };
        let odd = OddVariation {
            rotation: d_delta.clone(),
            multiplier_mo: fill.antisymmetric_block(n, &occupied),
        };
        let g_kl = fill.symmetric_block(n, &all);
        let mut g = |_: &Matrix, _: &Matrix| -> Result<Matrix> { Ok(g_kl.clone()) };
        let even = pairing_term(propagator, &variation, &leg_k, &leg_l, &mut g).expect("even");
        let correction = odd_pairing_correction(
            propagator,
            &variation,
            Some(&odd),
            &leg_k,
            &d_k,
            &leg_l,
            &d_l,
        )
        .expect("correction");
        let (x_k, y_k) = (
            sum(&leg_k.rotation, &d_k, 1.0),
            sum(&leg_k.rotation, &d_k, -1.0),
        );
        let (x_l, y_l) = (
            sum(&leg_l.rotation, &d_l, 1.0),
            sum(&leg_l.rotation, &d_l, -1.0),
        );
        let (x_d, y_d) = (sum(&z_delta, &d_delta, 1.0), sum(&z_delta, &d_delta, -1.0));
        let ket_multiplier = sum(&variation.multiplier_mo, &odd.multiplier_mo, 1.0);
        let uu = |xa: &Matrix, ya: &Matrix, xb: &Matrix, yb: &Matrix| -> Matrix {
            let mut out = scaled_columns(xa, f).mul(&yb.transpose()).expect("uu");
            out.add_assign(&scaled_columns(xb, f).mul(&ya.transpose()).expect("uu"))
                .expect("uu");
            out
        };
        let tr = |a: &Matrix, b: &Matrix| trace_ab(a, b, "test").expect("trace");
        let cross = |ya: &Matrix, xb: &Matrix, yb: &Matrix, xa: &Matrix| -> Matrix {
            sum(
                &ya.transpose().mul(xb).expect("cross"),
                &yb.transpose().mul(xa).expect("cross"),
                1.0,
            )
        };
        let literal = tr(&leg_k.fock_mo, &uu(&x_l, &y_l, &x_d, &y_d))
            + tr(&leg_l.fock_mo, &uu(&x_k, &y_k, &x_d, &y_d))
            + tr(&variation.fock_mo, &uu(&x_k, &y_k, &x_l, &y_l))
            + tr(&variation.density, &g_kl)
            - tr(
                &scale_rows(&leg_k.multiplier_mo, f),
                &cross(&y_l, &x_d, &y_d, &x_l),
            )
            - tr(
                &scale_rows(&leg_l.multiplier_mo, f),
                &cross(&y_k, &x_d, &y_d, &x_k),
            )
            - tr(
                &scale_rows(&ket_multiplier, f),
                &cross(&y_k, &x_l, &y_l, &x_k),
            );
        let gap = (even + correction - literal).abs();
        let even_slot = tr(
            &leg_k.fock_mo,
            &uu(&leg_l.rotation, &leg_l.rotation, &z_delta, &z_delta),
        ) - tr(
            &scale_rows(&leg_k.multiplier_mo, f),
            &cross(&leg_l.rotation, &z_delta, &z_delta, &leg_l.rotation),
        );
        let literal_slot = tr(&leg_k.fock_mo, &uu(&x_l, &y_l, &x_d, &y_d))
            - tr(
                &scale_rows(&leg_k.multiplier_mo, f),
                &cross(&y_l, &x_d, &y_d, &x_l),
            );
        let odd_slot = odd_odd_trace(
            propagator,
            &leg_k.fock_mo,
            &leg_k.multiplier_mo,
            &d_l,
            &d_delta,
        )
        .expect("odd slot");
        let slot_gap = (even_slot + odd_slot - literal_slot).abs();
        (gap, correction, literal, slot_gap, literal_slot)
    }

    /// Open-shell dynamic response (theory §24.11.4): the per-spin identities on BOTH channels of
    /// a doublet (`f = 1`, `n_occ^α ≠ n_occ^β`) — the ket multiplier under
    /// frequency reversal and its static reduction, the odd pairing
    /// correction and the `2n+1` slot term against the literal ket/bra
    /// substitution — then a REAL coupled pair solve under frequency
    /// reversal (`Z^{(ab),σ}` even, `D^{(ab),σ}` odd, channel by channel),
    /// and the typed refusal for a time-odd second-order dynamic pair.
    ///
    /// Measured on NH₂: reversal 2.2e-16 on both channels, static reduction
    /// bit for bit, pairing term exactly the literal form (corrections −0.30
    /// and +0.24), slot term ≤ 8.3e-17; the real pair's `Z`, `P` even and `D`
    /// odd BIT for bit in both channels.
    #[test]
    fn the_per_spin_identities_hold_on_both_channels_of_a_doublet() {
        let molecule = amino_radical();
        let scf = tight_options();
        let mut generated = calculator()
            .generate_scf_state(&molecule, scf.clone())
            .expect("UHF SCF");
        assert!(
            generated.electronic_state.alpha_density.is_some(),
            "the doublet must converge unrestricted"
        );
        let system = unrestricted_system(&generated).expect("UHF system");
        assert_ne!(
            system.alpha.occupied().len(),
            system.beta.occupied().len(),
            "the fixture must have unequal channels"
        );
        for (spin, propagator) in [&system.alpha, &system.beta].into_iter().enumerate() {
            let (reversal, antisym, scale, differing) =
                ket_multiplier_checks(propagator, 0x5eed_0024_0110 + spin as u64);
            let (gap, correction, literal, slot_gap, literal_slot) =
                pairing_checks(propagator, 0x7d4_0000_0240 + spin as u64);
            println!(
                "open-shell dynamic response identities, spin {spin}: ket multiplier reversal {reversal:.3e} on \
                 {scale:.3e} (antisymmetric half {antisym:.3e}), static reduction {differing} \
                 differing bits; pairing term + odd correction vs literal {gap:.3e} on \
                 {literal:+.6e} (correction {correction:+.6e}); 2n+1 slot {slot_gap:.3e} on \
                 {literal_slot:+.6e}"
            );
            assert!(
                antisym > 1.0e-3 * scale,
                "spin {spin}: vacuous multiplier identity"
            );
            assert!(
                reversal <= 1.0e-14 * scale.max(1.0),
                "spin {spin}: reversal {reversal:.3e}"
            );
            assert_eq!(
                differing, 0,
                "spin {spin}: static reduction not bit-identical"
            );
            assert!(
                correction.abs() > 1.0e-3 * literal.abs(),
                "spin {spin}: the odd correction is numerically zero, the identity is vacuous"
            );
            assert!(
                gap <= 1.0e-13 * literal.abs().max(1.0),
                "spin {spin}: pairing {gap:.3e}"
            );
            assert!(
                slot_gap <= 1.0e-13 * literal_slot.abs().max(1.0),
                "spin {spin}: 2n+1 slot {slot_gap:.3e}"
            );
        }

        // A REAL coupled pair at (w_a, w_b) and at (−w_a, −w_b).
        let solver = ResponseSolverConfig::default();
        let omega_1 = lowest_excitation(&mut generated, &scf);
        let (w_a, w_b) = (0.1 * omega_1, -0.15 * omega_1);
        let density_total = total_density(&generated).expect("density");
        let field_operators =
            field_coupling_operators(&mut generated.scc_potential, &density_total).expect("h^F");
        let paired = UnrestrictedPaired::from_state(&generated).expect("paired");
        let propagators = [&paired.system.alpha, &paired.system.beta];
        let mut report = ResponseReport::new();
        let legs_a = field_legs_open_shell(
            &mut generated,
            &scf,
            &paired,
            &field_operators,
            w_a.abs(),
            &solver,
            &mut report,
        )
        .expect("legs at |w_a|");
        let legs_b = field_legs_open_shell(
            &mut generated,
            &scf,
            &paired,
            &field_operators,
            w_b.abs(),
            &solver,
            &mut report,
        )
        .expect("legs at |w_b|");
        let (axis_a, axis_b) = (0usize, 2usize);
        let zeros = FrozenPairUnrestricted {
            fock: None,
            overlap: None,
            fock_p_a: None,
            fock_p_b: None,
            provenance: Provenance::Analytic,
        };
        let mut solved = Vec::new();
        for sign in [1.0_f64, -1.0] {
            let signed_a = time_even_unrestricted(
                propagators,
                [&legs_a[0][axis_a].rotation, &legs_a[1][axis_a].rotation],
                sign * w_a,
            )
            .expect("signed a");
            let signed_b = time_even_unrestricted(
                propagators,
                [&legs_b[0][axis_b].rotation, &legs_b[1][axis_b].rotation],
                sign * w_b,
            )
            .expect("signed b");
            let pair = second_order_pair_response_unrestricted_at_frequency(
                &mut generated,
                &scf,
                &solver,
                &paired.system,
                &paired.response_system,
                [&legs_a[0][axis_a], &legs_a[1][axis_a]],
                [&legs_b[0][axis_b], &legs_b[1][axis_b]],
                &zeros,
                Some(SignedPairUnrestricted {
                    leg_a: [&signed_a[0], &signed_a[1]],
                    leg_b: [&signed_b[0], &signed_b[1]],
                    sc: [&paired.sc[0], &paired.sc[1]],
                    sc_t: [&paired.sc_t[0], &paired.sc_t[1]],
                    scale: [&paired.scale[0], &paired.scale[1]],
                }),
            )
            .expect("the open-shell pair at frequency");
            assert!(
                pair.even.report.converged,
                "the pair solve did not converge"
            );
            solved.push(pair);
        }
        let (plus, minus) = (&solved[0], &solved[1]);
        let even_plus = plus
            .even
            .u_vo
            .to_ov_matrices(&paired.response_system)
            .expect("vo");
        let even_minus = minus
            .even
            .u_vo
            .to_ov_matrices(&paired.response_system)
            .expect("vo");
        for spin in 0..2 {
            let even_gap = matrix_gap(&even_plus[spin], &even_minus[spin]);
            let density_gap = matrix_gap(&plus.even.p_ab[spin], &minus.even.p_ab[spin]);
            let odd_gap = matrix_gap(
                &plus.odd_rotation[spin],
                &minus.odd_rotation[spin].scaled(-1.0),
            );
            let (even_scale, odd_scale) =
                (even_plus[spin].max_abs(), plus.odd_rotation[spin].max_abs());
            println!(
                "open-shell dynamic response pair reversal, spin {spin}: |Z(w) - Z(-w)| {even_gap:.3e} on {even_scale:.3e}, \
                 |P(w) - P(-w)| {density_gap:.3e}, |D(w) + D(-w)| {odd_gap:.3e} on {odd_scale:.3e}"
            );
            assert!(
                even_scale > 1.0e-6 && odd_scale > 1.0e-8,
                "spin {spin}: vacuous pair"
            );
            assert!(
                even_gap <= 1.0e-14 * even_scale,
                "spin {spin}: Z^(ab) is not even"
            );
            assert!(
                density_gap <= 1.0e-14 * plus.even.p_ab[spin].max_abs(),
                "spin {spin}: P^(ab) is not even"
            );
            assert!(
                odd_gap <= 1.0e-14 * odd_scale,
                "spin {spin}: D^(ab) is not odd"
            );
        }
        assert!((plus.omega - (w_a + w_b)).abs() < 1.0e-15);

        // A TIME-ODD leg in an open-shell pair: refused by name, before any
        // solve.
        let odd_leg = |legs: &SpinLegs, axis: usize| -> [SignedFirstOrder; 2] {
            std::array::from_fn(|spin| SignedFirstOrder {
                parity: OperatorParity::AntiHermitian,
                omega: w_a,
                even: legs[spin][axis].rotation.clone(),
                odd: legs[spin][axis].rotation.clone(),
            })
        };
        let (odd_a, odd_b) = (odd_leg(&legs_a, axis_a), odd_leg(&legs_b, axis_b));
        let error = second_order_pair_response_unrestricted_at_frequency(
            &mut generated,
            &scf,
            &solver,
            &paired.system,
            &paired.response_system,
            [&legs_a[0][axis_a], &legs_a[1][axis_a]],
            [&legs_b[0][axis_b], &legs_b[1][axis_b]],
            &zeros,
            Some(SignedPairUnrestricted {
                leg_a: [&odd_a[0], &odd_a[1]],
                leg_b: [&odd_b[0], &odd_b[1]],
                sc: [&paired.sc[0], &paired.sc[1]],
                sc_t: [&paired.sc_t[0], &paired.sc_t[1]],
                scale: [&paired.scale[0], &paired.scale[1]],
            }),
        )
        .expect_err("a time-odd open-shell pair must be refused");
        match &error {
            GxtbError::NotImplemented { stage, feature } => {
                assert!(
                    stage.starts_with("time-odd second-order dynamic response"),
                    "stage {stage}"
                );
                assert!(feature.contains("TIME-ODD"), "{feature}");
            }
            other => panic!("expected the time-odd dynamic pair deferral, got {other}"),
        }
    }

    /// Open-shell and biased references enter the frequency-dependent
    /// response. The spectrum still bounds the lossless frequency domain.
    #[test]
    fn the_dynamic_scope_carries_an_open_shell_and_keeps_every_other_refusal() {
        let radical = amino_radical();
        let base = GeneratedScfOptions::default();
        analytic_second_hyperpolarizability_scope(&radical, &base)
            .expect("an open shell is in the frequency-dependent scope");
        analytic_second_hyperpolarizability_applies(&radical, &base)
            .expect("the same radical has a static gamma");
        let mut forced = base.clone();
        forced.force_unrestricted = true;
        analytic_second_hyperpolarizability_scope(&water(), &forced)
            .expect("forced UHF has a dynamic gamma");
        analytic_second_hyperpolarizability_applies(&water(), &forced)
            .expect("forced UHF has a static gamma");
        let mut with_field = base.clone();
        with_field.electric_field = Some([0.0, 0.0, 1.0e-3]);
        for molecule in [&radical, &water()] {
            analytic_second_hyperpolarizability_scope(molecule, &with_field)
                .expect("a static bias is in scope for the collinear response");
        }
        // The resonance guard reads the UHF spectrum: THG whose three-photon
        // object and SHG whose two-photon object sit past the lowest UHF RPA
        // root are refused by name, before any response solve.
        let mut generated = calculator()
            .generate_scf_state(&radical, base.clone())
            .expect("UHF SCF");
        let omega_1 = lowest_excitation(&mut generated, &base);
        let gamma_error = dynamic_gamma_from_state(
            &mut generated,
            &base,
            &GammaFrequencies::third_harmonic(0.34 * omega_1),
            &DynamicGammaOptions::default(),
        )
        .expect_err("THG past the three-photon resonance");
        let beta_error = dynamic_beta_from_state(
            &mut generated,
            &base,
            &BetaFrequencies::second_harmonic(0.51 * omega_1),
            &DynamicBetaOptions::default(),
        )
        .expect_err("SHG past the two-photon resonance");
        for (label, error) in [("THG", gamma_error), ("SHG", beta_error)] {
            match error {
                GxtbError::InvalidInput(message) => {
                    println!(
                        "open-shell dynamic response resonance refusal ({label}, w_1 = {omega_1:.6}): {message}"
                    );
                    assert!(message.contains("AT or ABOVE"), "{label}: {message}");
                }
                other => panic!("{label}: expected the named resonance refusal, got {other}"),
            }
        }
    }

    // ------------------------------------------------------------------
    // Limits
    // ------------------------------------------------------------------

    /// Open-shell dynamic response, the STATIC limit: `β(0; 0, 0)` on the doublet against the
    /// existing open-shell static `β` (`analytic_hyperpolarizability`'s
    /// unrestricted `2n+1`), and `γ(0; 0, 0, 0)` against `−Φ(F, F, F, F)` of
    /// the open-shell quartic engine (the open-shell frozen-kernel engine) — the two open-shell static
    /// routes that exist.
    ///
    /// Measured on NH₂: `β` 0 of 27 components differ in any bit; `γ` 0 of
    /// 8 (diagonal and mixed-index) differ from `−Φ(F, F, F, F)` in any bit,
    /// on the quartic engine's SCF options (derivative buffers on — the
    /// buffers-off SCF moves `γ` by 2.8e-6 relative at default tolerances).
    /// The quartic engine's share of the runtime is ~60–75 s (its density-Jet
    /// frozen scalars, eight quadruples).
    #[test]
    fn the_static_open_shell_arguments_reproduce_the_open_shell_static_routes() {
        let molecule = amino_radical();
        let calculator = calculator();
        let scf = GeneratedScfOptions::default();
        // --- beta ---------------------------------------------------------
        let reference = analytic_hyperpolarizability(&calculator, &molecule, &scf)
            .expect("the open-shell static beta");
        let dynamic = dynamic_first_hyperpolarizability(
            &calculator,
            &molecule,
            &scf,
            &BetaFrequencies::static_limit(),
            &DynamicBetaOptions::default(),
        )
        .expect("the open-shell beta at zero frequency");
        assert_eq!(
            dynamic.solve_count, 3,
            "three coupled solves, as the static route"
        );
        let mut differing = 0usize;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    if dynamic.tensor[a][b][c].to_bits() != reference.tensor[a][b][c].to_bits() {
                        differing += 1;
                    }
                }
            }
        }
        let beta_gap = gap3(&dynamic.tensor, &reference.tensor);
        println!(
            "open-shell dynamic response beta static limit on NH2: max|beta| {:.6e}, {differing}/27 components \
             differ in any bit, worst gap {beta_gap:.3e}",
            max_abs3(&reference.tensor)
        );
        assert!(max_abs3(&reference.tensor) > 1.0, "vacuous: |beta| is tiny");
        assert_eq!(
            differing, 0,
            "the static open-shell arguments must reproduce the open-shell static beta BIT for \
             bit (worst gap {beta_gap:.3e})"
        );
        // --- gamma against -Phi(F, F, F, F) --------------------------------
        let mut with_buffers = scf.clone();
        with_buffers.include_derivative_buffers = true;
        let components: [[usize; 4]; 8] = [
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [2, 2, 2, 2],
            [0, 0, 1, 1],
            [0, 1, 0, 1],
            [1, 0, 2, 2],
            [2, 1, 0, 1],
            [0, 1, 2, 2],
        ];
        let quadruples: Vec<[Slot; 4]> = components
            .iter()
            .map(|axes| (*axes).map(Slot::Field))
            .collect();
        let start = std::time::Instant::now();
        let phi = analytic_fourth_derivatives_along(
            &calculator,
            &molecule,
            &with_buffers,
            &AnalyticQuarticOptions::default(),
            &[],
            &quadruples,
        )
        .expect("the open-shell quartic engine on four field slots");
        let quartic_seconds = start.elapsed().as_secs_f64();
        let mut generated = calculator
            .generate_scf_state(&molecule, with_buffers.clone())
            .expect("the same SCF");
        let gamma = dynamic_gamma_from_state(
            &mut generated,
            &with_buffers,
            &GammaFrequencies::static_limit(),
            &DynamicGammaOptions::default(),
        )
        .expect("the open-shell gamma at zero frequency");
        assert_eq!(
            gamma.solve_count, 9,
            "3 + 6 coupled solves, as the static route"
        );
        let scale = gamma.max_abs();
        let mut gamma_differing = 0usize;
        let mut worst = 0.0_f64;
        for (axes, value) in components.iter().zip(&phi.values) {
            let mine = gamma.tensor[axes[0]][axes[1]][axes[2]][axes[3]];
            let theirs = -value;
            if mine.to_bits() != theirs.to_bits() {
                gamma_differing += 1;
            }
            worst = worst.max((mine - theirs).abs());
            println!("  gamma{axes:?}: dynamic route {mine:+.15e}, quartic engine {theirs:+.15e}");
        }
        // The wrapper must preserve the caller's SCF configuration.
        let wrapper = dynamic_second_hyperpolarizability(
            &calculator,
            &molecule,
            &scf,
            &GammaFrequencies::static_limit(),
            &DynamicGammaOptions::default(),
        )
        .expect("gamma through the wrapper");
        let dedicated =
            crate::response::static_second_hyperpolarizability(&calculator, &molecule, &scf)
                .expect("dedicated static gamma of the doublet");
        assert_eq!(dedicated.tensor, wrapper.tensor);
        assert_eq!(dedicated.solve_count, 9);
        assert!(dedicated.pairing_asymmetry < 1e-8);
        println!(
            "dedicated static gamma: 81/81 dynamic zero-frequency components identical, pairing residual {:.3e}",
            dedicated.pairing_asymmetry
        );
        let wrapper_gap = gap4(&wrapper.tensor, &gamma.tensor);
        println!(
            "open-shell dynamic response gamma static limit on NH2: max|gamma| {scale:.6e}, {gamma_differing}/{} \
             components differ from -Phi(F,F,F,F) in any bit, worst gap {worst:.3e} ({:.3e} \
             relative); the quartic engine took {quartic_seconds:.1} s; the wrapper's state \
             compared with the supplied state gives a gap of {wrapper_gap:.3e}",
            components.len(),
            worst / scale
        );
        assert_eq!(
            wrapper_gap, 0.0,
            "the wrapper must preserve the caller's SCF configuration"
        );
        assert!(scale > 1.0, "vacuous: |gamma| is tiny");
        assert!(
            worst <= 1.0e-12 * scale,
            "the static open-shell gamma disagrees with -Phi(F,F,F,F) by {worst:.3e} on {scale:.3e}"
        );
        assert!(
            gamma.kleinman_dispersion < 1.0e-8,
            "Kleinman at zero frequency"
        );
    }

    fn converged(
        molecule: &Molecule,
        force_unrestricted: bool,
    ) -> (GeneratedScfState, GeneratedScfOptions) {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.force_unrestricted = force_unrestricted;
        options.scf.energy_tolerance = 1.0e-13;
        options.scf.density_tolerance = 1.0e-12;
        options.scf.residual_tolerance = 1.0e-12;
        let generated = calculator()
            .generate_scf_state(molecule, options.clone())
            .expect("tight SCF");
        (generated, options)
    }

    /// Open-shell dynamic response, the CLOSED-SHELL LIMIT: water converged UNRESTRICTED
    /// (`force_unrestricted`, `N_α = N_β`) through the per-spin engines
    /// against the restricted `β(ω)` and `γ(ω)` — two code paths that share
    /// no assembly — component by component, at several processes and
    /// frequencies. The floor is the agreement of the two SCFs, read off the
    /// polarizability of the two states beside it.
    ///
    /// Measured: floor 6.5e-13 (`α(0.03)`); `β` 1.22e-12 at every process;
    /// `γ` 1.45e-11–1.46e-11 at every process; the two channels' Kerr parts
    /// identical to the last bit.
    #[test]
    fn the_closed_shell_limit_reproduces_the_restricted_dynamic_beta_and_gamma() {
        let molecule = water();
        let (mut restricted, restricted_options) = converged(&molecule, false);
        let (mut forced, forced_options) = converged(&molecule, true);
        assert!(restricted.electronic_state.alpha_density.is_none());
        assert!(
            forced.electronic_state.alpha_density.is_some(),
            "force_unrestricted must converge the singlet through the UHF path"
        );
        let solver = ResponseSolverConfig {
            tolerance: 1.0e-12,
            ..ResponseSolverConfig::default()
        };
        // The floor: the two references' alpha(w) through the existing routes.
        let alpha_r =
            dynamic_polarizability(&mut restricted, &restricted_options, &solver, &[0.03])
                .expect("restricted alpha")
                .remove(0);
        let alpha_u = dynamic_polarizability(&mut forced, &forced_options, &solver, &[0.03])
            .expect("unrestricted alpha")
            .remove(0);
        let mut alpha_gap = 0.0_f64;
        let mut alpha_scale = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                alpha_gap = alpha_gap.max((alpha_r.tensor[a][b] - alpha_u.tensor[a][b]).abs());
                alpha_scale = alpha_scale.max(alpha_r.tensor[a][b].abs());
            }
        }
        println!(
            "open-shell dynamic response closed-shell limit: the floor, alpha(0.03) RHF vs forced UHF {:.3e} relative",
            alpha_gap / alpha_scale
        );
        let beta_options = DynamicBetaOptions {
            solver,
            ..DynamicBetaOptions::default()
        };
        let mut worst_beta = 0.0_f64;
        for frequencies in [
            BetaFrequencies::static_limit(),
            BetaFrequencies::second_harmonic(0.02),
            BetaFrequencies::electro_optic(0.03),
            BetaFrequencies::optical_rectification(0.03),
        ] {
            let closed = dynamic_beta_from_state(
                &mut restricted,
                &restricted_options,
                &frequencies,
                &beta_options,
            )
            .expect("restricted beta");
            let open =
                dynamic_beta_from_state(&mut forced, &forced_options, &frequencies, &beta_options)
                    .expect("per-spin beta on the forced singlet");
            assert!(
                open.warnings.iter().any(|w| w.contains("open shell")),
                "the forced singlet must be assembled by the open-shell engine"
            );
            assert_eq!(open.solve_count, closed.solve_count);
            let scale = closed.max_abs();
            let relative = gap3(&open.tensor, &closed.tensor) / scale;
            println!(
                "open-shell dynamic response closed-shell limit, {}: |open - closed| {relative:.3e} relative on \
                 {scale:.6e}",
                frequencies.process_label()
            );
            assert!(scale > 1.0, "vacuous beta");
            worst_beta = worst_beta.max(relative);
        }
        let gamma_options = DynamicGammaOptions {
            solver,
            ..DynamicGammaOptions::default()
        };
        let mut worst_gamma = 0.0_f64;
        for frequencies in [
            GammaFrequencies::static_limit(),
            GammaFrequencies::third_harmonic(0.02),
            GammaFrequencies::dc_kerr(0.03),
            GammaFrequencies::optical_kerr(0.02),
        ] {
            let closed = dynamic_gamma_from_state(
                &mut restricted,
                &restricted_options,
                &frequencies,
                &gamma_options,
            )
            .expect("restricted gamma");
            let open = dynamic_gamma_from_state(
                &mut forced,
                &forced_options,
                &frequencies,
                &gamma_options,
            )
            .expect("per-spin gamma on the forced singlet");
            assert!(
                open.warnings.iter().any(|w| w.contains("open shell")),
                "the forced singlet must be assembled by the open-shell engine"
            );
            assert_eq!(open.solve_count, closed.solve_count);
            let scale = closed.max_abs();
            let relative = gap4(&open.tensor, &closed.tensor) / scale;
            println!(
                "open-shell dynamic response closed-shell limit, {}: |open - closed| {relative:.3e} relative on \
                 {scale:.6e} ({} solves)",
                frequencies.label(),
                open.solve_count
            );
            assert!(scale > 1.0, "vacuous gamma");
            worst_gamma = worst_gamma.max(relative);
        }
        // In the limit the two channels are the same channel, term by term.
        let plan = FrequencyPlan::new(&GammaFrequencies::optical_kerr(0.02));
        let parts = gamma_tensor_open_shell(&mut forced, &forced_options, &gamma_options, &plan)
            .expect("per-spin parts");
        let scale = max_abs4(&parts.tensor);
        let even_split = gap4(&parts.spin_even[0], &parts.spin_even[1]) / scale;
        let odd_split = gap4(&parts.spin_odd[0], &parts.spin_odd[1]) / scale;
        println!(
            "open-shell dynamic response closed-shell limit, Kerr parts: |even_a - even_b| {even_split:.3e}, \
             |odd_a - odd_b| {odd_split:.3e} (odd scale {:.3e}) relative",
            max_abs4(&parts.spin_odd[0]) / scale
        );
        assert!(
            max_abs4(&parts.spin_odd[0]) > 1.0e-8 * scale,
            "vacuous odd part"
        );
        assert!(even_split <= 1.0e-10 && odd_split <= 1.0e-10);
        assert!(
            worst_beta <= 1.0e-10 && worst_gamma <= 1.0e-10,
            "closed-shell limit: beta {worst_beta:.3e}, gamma {worst_gamma:.3e} relative"
        );
    }

    // ------------------------------------------------------------------
    // The physics oracles on genuine open shells
    // ------------------------------------------------------------------

    /// `alpha_{ab}(w)` of an open shell at a FINITE static field — the
    /// oracles' only ingredient (the unrestricted arm of `alpha(w)`).
    fn alpha_at_field(molecule: &Molecule, field: [f64; 3], omega: f64) -> [[f64; 3]; 3] {
        let mut options = tight_options();
        options.electric_field = if field == [0.0; 3] { None } else { Some(field) };
        let mut generated = calculator()
            .generate_scf_state(molecule, options.clone())
            .expect("finite-field SCF");
        assert!(
            generated.electronic_state.alpha_density.is_some(),
            "the finite-field state must stay unrestricted"
        );
        let alpha = dynamic_polarizability(
            &mut generated,
            &options,
            &ResponseSolverConfig::default(),
            &[omega],
        )
        .expect("alpha(omega) at a finite field")
        .remove(0);
        assert!(
            alpha.converged,
            "alpha(w = {omega}) at {field:?} did not converge"
        );
        alpha.tensor
    }

    /// `d alpha_{ab}(w) / dF_c` by central differences (an ORACLE, in a test).
    fn first_field_difference_of_alpha(molecule: &Molecule, omega: f64, step: f64) -> Tensor3 {
        let mut out = [[[0.0_f64; 3]; 3]; 3];
        for c in 0..3 {
            let mut plus = [0.0; 3];
            plus[c] = step;
            let mut minus = [0.0; 3];
            minus[c] = -step;
            let (up, down) = (
                alpha_at_field(molecule, plus, omega),
                alpha_at_field(molecule, minus, omega),
            );
            for a in 0..3 {
                for b in 0..3 {
                    out[a][b][c] = (up[a][b] - down[a][b]) / (2.0 * step);
                }
            }
        }
        out
    }

    /// `d^2 alpha_{ab}(w) / dF_c dF_d`: the 3-point stencil on the diagonal
    /// and the 4-point cross stencil off it (an ORACLE, in a test).
    fn second_field_difference_of_alpha(molecule: &Molecule, omega: f64, step: f64) -> Tensor4 {
        let centre = alpha_at_field(molecule, [0.0; 3], omega);
        let mut out = [[[[0.0_f64; 3]; 3]; 3]; 3];
        let displaced = |signs: [f64; 3]| -> [[f64; 3]; 3] {
            alpha_at_field(
                molecule,
                [signs[0] * step, signs[1] * step, signs[2] * step],
                omega,
            )
        };
        for c in 0..3 {
            let mut plus = [0.0; 3];
            plus[c] = 1.0;
            let mut minus = [0.0; 3];
            minus[c] = -1.0;
            let (up, down) = (displaced(plus), displaced(minus));
            for a in 0..3 {
                for b in 0..3 {
                    out[a][b][c][c] = (up[a][b] - 2.0 * centre[a][b] + down[a][b]) / (step * step);
                }
            }
            for d in (c + 1)..3 {
                let corner = |sc: f64, sd: f64| {
                    let mut s = [0.0; 3];
                    s[c] = sc;
                    s[d] = sd;
                    displaced(s)
                };
                let (pp, pm, mp, mm) = (
                    corner(1.0, 1.0),
                    corner(1.0, -1.0),
                    corner(-1.0, 1.0),
                    corner(-1.0, -1.0),
                );
                for a in 0..3 {
                    for b in 0..3 {
                        let mixed =
                            (pp[a][b] - pm[a][b] - mp[a][b] + mm[a][b]) / (4.0 * step * step);
                        out[a][b][c][d] = mixed;
                        out[a][b][d][c] = mixed;
                    }
                }
            }
        }
        out
    }

    /// The self-convergence of a difference sequence on the component the
    /// FIRST difference picks (held fixed), and the worst gap of the analytic
    /// tensor to the Richardson extrapolant `(4 D(h/4) − D(h/2))/3`, relative
    /// to the analytic scale. Flattened so one helper serves rank 3 and 4.
    fn richardson(
        analytic: &[f64],
        coarse: &[f64],
        middle: &[f64],
        fine: &[f64],
    ) -> (f64, f64, usize) {
        let scale = analytic.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let pivot = (0..coarse.len())
            .max_by(|&i, &j| {
                (coarse[i] - middle[i])
                    .abs()
                    .total_cmp(&(coarse[j] - middle[j]).abs())
            })
            .expect("a component");
        let first = (coarse[pivot] - middle[pivot]).abs();
        let second = (middle[pivot] - fine[pivot]).abs();
        assert!(second > 0.0, "the difference sequence stopped moving");
        let mut gap = 0.0_f64;
        let mut at = 0usize;
        for i in 0..analytic.len() {
            let extrapolated = (4.0 * fine[i] - middle[i]) / 3.0;
            let difference = (analytic[i] - extrapolated).abs();
            if difference > gap {
                gap = difference;
                at = i;
            }
        }
        (first / second, gap / scale, at)
    }

    fn flat3(t: &Tensor3) -> Vec<f64> {
        t.iter().flatten().flatten().copied().collect()
    }

    fn flat4(t: &Tensor4) -> Vec<f64> {
        t.iter().flatten().flatten().flatten().copied().collect()
    }

    /// The frequency ladder of an oracle, below the lowest UHF RPA root: the
    /// static calibration leg and three finite frequencies at fixed fractions
    /// of `w_1` (a radical's first excitation is low, so a ladder fixed in Eh
    /// would be admissible on one fixture and resonant on the next).
    fn ladder(molecule: &Molecule) -> [f64; 4] {
        let scf = tight_options();
        let mut generated = calculator()
            .generate_scf_state(molecule, scf.clone())
            .expect("SCF");
        let omega_1 = lowest_excitation(&mut generated, &scf);
        let round = |x: f64| (x * 1.0e3).floor() / 1.0e3;
        [
            0.0,
            round(0.1 * omega_1),
            round(0.2 * omega_1),
            round(0.4 * omega_1),
        ]
    }

    #[test]
    fn nonlinear_wrappers_preserve_both_scf_buffer_configurations() {
        let calc = calculator();
        let molecule = amino_radical();
        let mut references = Vec::new();
        let beta = BetaFrequencies::second_harmonic(0.02);
        let gamma = GammaFrequencies::third_harmonic(0.02);
        let b = DynamicBetaOptions {
            damping: Some(0.001),
            ..Default::default()
        };
        let g = DynamicGammaOptions {
            damping: Some(0.001),
            ..Default::default()
        };
        for buffers in [false, true] {
            let scf = GeneratedScfOptions {
                include_derivative_buffers: buffers,
                ..Default::default()
            };
            let mut reference = calc.generate_scf_state(&molecule, scf.clone()).unwrap();
            let direct_b = crate::response::dynamic_beta::dynamic_beta_from_state(
                &mut reference,
                &scf,
                &beta,
                &b,
            )
            .unwrap();
            let direct_g = crate::response::dynamic_hyperpolarizability::dynamic_gamma_from_state(
                &mut reference,
                &scf,
                &gamma,
                &g,
            )
            .unwrap();
            let owned_b =
                dynamic_first_hyperpolarizability(&calc, &molecule, &scf, &beta, &b).unwrap();
            let owned_g =
                dynamic_second_hyperpolarizability(&calc, &molecule, &scf, &gamma, &g).unwrap();
            assert_eq!(owned_b.tensor, direct_b.tensor);
            assert_eq!(owned_b.tensor_imaginary, direct_b.tensor_imaginary);
            assert_eq!(owned_g.tensor, direct_g.tensor);
            assert_eq!(owned_g.tensor_imaginary, direct_g.tensor_imaginary);
            references.push(direct_g.tensor);
        }
        println!(
            "NH2 THG maximum difference between the two SCF configurations: {:.8e} au",
            gap4(&references[0], &references[1])
        );
    }

    #[test]
    fn dedicated_static_gamma_matches_four_field_steps_in_all_components() {
        let molecule = amino_radical();
        let scf = tight_options();
        let actual =
            crate::response::static_second_hyperpolarizability(&calculator(), &molecule, &scf)
                .unwrap();
        let exact = flat4(&actual.tensor);
        let scale = actual.max_abs();
        let steps = [0.008, 0.004, 0.002, 0.001];
        let fd: Vec<_> = steps
            .iter()
            .map(|&h| flat4(&second_field_difference_of_alpha(&molecule, 0.0, h)))
            .collect();
        for k in 0..4 {
            let (at, error) = exact
                .iter()
                .zip(&fd[k])
                .enumerate()
                .map(|(i, (a, b))| (i, (a - b).abs()))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            println!(
                "NH2 static gamma vs field-differenced polarizability (81 components): h={:.3e} max error {error:.7e} au at flat index {at}",
                steps[k]
            );
        }
        let (ratio, relative, at) = richardson(&exact, &fd[0], &fd[1], &fd[2]);
        let (ratio_fine, relative_fine, at_fine) = richardson(&exact, &fd[1], &fd[2], &fd[3]);
        println!(
            "NH2 static gamma scale {scale:.6e} au; Richardson ratios {ratio:.5} and {ratio_fine:.5}; relative errors {relative:.4e} at {at} and {relative_fine:.4e} at {at_fine}"
        );
        assert!((3.8..4.2).contains(&ratio) && (3.8..4.2).contains(&ratio_fine));
        assert!(relative < 8e-6 && relative_fine < 8e-6);
    }

    #[test]
    fn damped_molecular_tensors_approach_the_lossless_solution() {
        let calculator = calculator();
        let scf = tight_options();
        for (name, molecule) in [("water", water()), ("NH2", amino_radical())] {
            let mut state = calculator
                .generate_scf_state(&molecule, scf.clone())
                .unwrap();
            let lowest = lowest_excitation(&mut state, &scf);
            for omega in [0.0, 0.12 * lowest] {
                let b = BetaFrequencies::second_harmonic(omega);
                let g = GammaFrequencies::third_harmonic(omega);
                let beta = crate::response::dynamic_beta::dynamic_beta_from_state(
                    &mut state,
                    &scf,
                    &b,
                    &DynamicBetaOptions::default(),
                )
                .unwrap();
                let gamma = crate::response::dynamic_hyperpolarizability::dynamic_gamma_from_state(
                    &mut state,
                    &scf,
                    &g,
                    &DynamicGammaOptions::default(),
                )
                .unwrap();
                let mut previous = None;
                for width in [1e-3, 1e-4, 1e-5, 1e-6] {
                    let complex_beta = crate::response::dynamic_beta::dynamic_beta_from_state(
                        &mut state,
                        &scf,
                        &b,
                        &DynamicBetaOptions {
                            damping: Some(width),
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    let complex_gamma =
                        crate::response::dynamic_hyperpolarizability::dynamic_gamma_from_state(
                            &mut state,
                            &scf,
                            &g,
                            &DynamicGammaOptions {
                                damping: Some(width),
                                ..Default::default()
                            },
                        )
                        .unwrap();
                    let be = gap3(&beta.tensor, &complex_beta.tensor) / beta.max_abs();
                    let ge = gap4(&gamma.tensor, &complex_gamma.tensor) / gamma.max_abs();
                    let bi = max_abs3(complex_beta.tensor_imaginary.as_ref().unwrap());
                    let gi = max_abs4(complex_gamma.tensor_imaginary.as_ref().unwrap());
                    println!(
                        "{name} omega={omega:.7e}, eta={width:.2e}: all 27/81 lossless relative real errors beta={be:.4e}, gamma={ge:.4e}; max imaginary beta={bi:.5e} gamma={gi:.5e}; max paired residual {:.3e}",
                        complex_beta
                            .max_cg_residual
                            .max(complex_gamma.max_cg_residual)
                    );
                    assert!(complex_beta.converged && complex_gamma.converged);
                    if width == 1e-6 {
                        assert!(
                            be < 2e-9 && ge < 2e-9,
                            "{name} w={omega}: beta {be}, gamma {ge}"
                        );
                    }
                    if let Some((prev_be, prev_ge, prev_bi, prev_gi)) = previous {
                        // Away from the poles the leading dispersive term is
                        // quadratic in width and the absorptive term linear.
                        for ratio in [be / prev_be, ge / prev_ge] {
                            assert!((0.009..0.011).contains(&ratio));
                        }
                        if omega > 0.0 {
                            for ratio in [bi / prev_bi, gi / prev_gi] {
                                assert!((0.099..0.101).contains(&ratio));
                            }
                        }
                    }
                    previous = Some((be, ge, bi, gi));
                    if omega > 0.0 {
                        assert!(bi > 1e-8 && gi > 1e-8);
                    } else {
                        assert!(bi < 1e-13 * beta.max_abs() && gi < 1e-13 * gamma.max_abs());
                    }
                }
            }
        }
    }

    /// Open-shell dynamic response, GATE 8 on open shells: the dc-Kerr arguments
    /// `γ(−w; w, 0, 0)` of the per-spin engine against the SECOND static-field
    /// difference of the open-shell `α(w)` — an object outside the `2n+2`
    /// assembly — on the NH₂ doublet and on two triplets (CH₂, O₂), at a
    /// ladder below the lowest UHF RPA root. Before open-shell dynamic response every row was the
    /// typed open-shell second-order response refusal.
    ///
    /// Measured (floor, then `0.1 / 0.2 / 0.4 w_1`): NH₂ 2.745e-6, 0.99 /
    /// 0.97 / 0.86 × the floor; CH₂ 2.287e-6, 1.00 / 0.98 / 0.93 ×; O₂
    /// 4.165e-7, 0.99 / 0.97 / 0.86 ×; self-convergence 3.994–4.004.
    #[test]
    fn the_open_shell_dc_kerr_oracle_closes_at_every_frequency() {
        let calculator = calculator();
        let scf = tight_options();
        let options = DynamicGammaOptions::default();
        let step = 8.0e-3_f64;
        for (name, molecule) in [
            ("NH2 doublet", amino_radical()),
            ("CH2 triplet", methylene(3)),
            ("O2 triplet", dioxygen()),
        ] {
            let mut floor = 0.0_f64;
            for omega in ladder(&molecule) {
                let analytic = dynamic_second_hyperpolarizability(
                    &calculator,
                    &molecule,
                    &scf,
                    &GammaFrequencies::dc_kerr(omega),
                    &options,
                )
                .expect("open-shell dc-Kerr below resonance");
                let scale = analytic.max_abs();
                let coarse = second_field_difference_of_alpha(&molecule, omega, step);
                let middle = second_field_difference_of_alpha(&molecule, omega, step / 2.0);
                let fine = second_field_difference_of_alpha(&molecule, omega, step / 4.0);
                let (ratio, gap, at) = richardson(
                    &flat4(&analytic.tensor),
                    &flat4(&coarse),
                    &flat4(&middle),
                    &flat4(&fine),
                );
                let mut mixed = 0.0_f64;
                for a in 0..3 {
                    for b in 0..3 {
                        for c in 0..3 {
                            for d in 0..3 {
                                if c != d {
                                    mixed = mixed.max(analytic.tensor[a][b][c][d].abs());
                                }
                            }
                        }
                    }
                }
                println!(
                    "open-shell dynamic response dc-Kerr {name} w = {omega:.4}: self-convergence {ratio:.4}; gap to \
                     the Richardson extrapolant {gap:.3e} relative (worst at flat index {at}); \
                     |gamma|max {scale:.6e}, cross-stencil scale {mixed:.3e}, {} solves",
                    analytic.solve_count
                );
                assert!(scale > 1.0, "{name}: vacuous |gamma| {scale:.3e}");
                assert!(
                    mixed > 1.0e-3 * scale,
                    "{name}: the cross stencil compares nothing"
                );
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "{name} w = {omega}: the difference sequence converges at ratio {ratio:.4}, \
                     outside [3.5, 4.5]; the gap is not evidence"
                );
                assert!(
                    gap <= 1.0e-5,
                    "{name} w = {omega}: gap {gap:.3e} above the floor"
                );
                if omega == 0.0 {
                    floor = gap;
                } else {
                    println!("  = {:.2} x the static floor {floor:.3e}", gap / floor);
                    assert!(
                        gap <= 1.5 * floor.max(1.0e-9),
                        "{name} w = {omega}: the gap {gap:.3e} is not at the static floor {floor:.3e}"
                    );
                }
            }
        }
    }

    /// Open-shell dynamic response, GATE B3 on open shells: the electro-optic arguments
    /// `β(−w; w, 0)` against the FIRST static-field difference of the
    /// open-shell `α(w)`, on the NH₂ doublet and the CH₂ triplet. Before
    /// Open-shell dynamic response every row was the typed open-shell dynamic response refusal. (O₂, the dc-Kerr
    /// gate's second triplet, is centrosymmetric: its `β` is a symmetry zero,
    /// measured at 2.7e-13, so the comparison would have nothing to compare.)
    ///
    /// Measured (floor, then `0.1 / 0.2 / 0.4 w_1`): NH₂ 5.513e-7, 0.99 /
    /// 0.96 / 0.82 × the floor; CH₂ 6.749e-8, 1.00 / 1.02 / 1.07 ×;
    /// self-convergence 3.992–4.004.
    #[test]
    fn the_open_shell_electro_optic_oracle_closes_at_every_frequency() {
        let calculator = calculator();
        let scf = tight_options();
        let options = DynamicBetaOptions::default();
        let step = 8.0e-3_f64;
        for (name, molecule) in [
            ("NH2 doublet", amino_radical()),
            ("CH2 triplet", methylene(3)),
        ] {
            let mut floor = 0.0_f64;
            for omega in ladder(&molecule) {
                let analytic: DynamicFirstHyperpolarizability = dynamic_first_hyperpolarizability(
                    &calculator,
                    &molecule,
                    &scf,
                    &BetaFrequencies::electro_optic(omega),
                    &options,
                )
                .expect("open-shell EOPE below resonance");
                let coarse = first_field_difference_of_alpha(&molecule, omega, step);
                let middle = first_field_difference_of_alpha(&molecule, omega, step / 2.0);
                let fine = first_field_difference_of_alpha(&molecule, omega, step / 4.0);
                let (ratio, gap, at) = richardson(
                    &flat3(&analytic.tensor),
                    &flat3(&coarse),
                    &flat3(&middle),
                    &flat3(&fine),
                );
                println!(
                    "open-shell dynamic response EOPE {name} w = {omega:.4}: self-convergence {ratio:.4}; gap \
                     {gap:.3e} relative (flat index {at}); |beta|max {:.6e}, {} solves",
                    analytic.max_abs(),
                    analytic.solve_count
                );
                assert!(analytic.max_abs() > 1.0, "{name}: vacuous |beta|");
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "{name} w = {omega}: ratio {ratio:.4} outside [3.5, 4.5]"
                );
                assert!(gap <= 1.0e-5, "{name} w = {omega}: gap {gap:.3e}");
                if omega == 0.0 {
                    floor = gap;
                } else {
                    println!("  = {:.2} x the static floor {floor:.3e}", gap / floor);
                    assert!(
                        gap <= 1.5 * floor.max(1.0e-12),
                        "{name} w = {omega}: the gap {gap:.3e} is not at the static floor {floor:.3e}"
                    );
                }
            }
        }
    }

    /// Open-shell dynamic response, GATE 7 and GATE 9 on the doublet AND the triplet: the Kerr
    /// output-leg (lossless overall) permutation residual at the solver floor
    /// at every `w` of the ladder, an exact zero for THG and dc-Kerr (nothing
    /// to compare), and the lossless permutation ACROSS processes — `γ` (THG,
    /// dc-Kerr twice, Kerr) and `β` (SHG, EOPE, OR) with a slot swapped, calls
    /// that solve different pair sets.
    ///
    /// Measured: Kerr 7.8e-13 / 8.4e-13 / 1.2e-12 (NH₂) and 4.3e-13 /
    /// 1.1e-12 / 1.9e-12 (CH₂) at `0.1 / 0.2 / 0.4 w_1`, worst CG residuals
    /// 2e-11 to 7e-11 — the UCPHF solves' floor: with the CG tolerance at
    /// 1e-13 the largest-`w` residual falls to 1.3e-15 / 3.1e-15. Across
    /// processes at `0.1 w_1`: `γ` ≤ 1.8e-12 (THG on CH₂), `β` ≤ 3.3e-16.
    #[test]
    fn the_open_shell_processes_are_one_object_under_the_lossless_permutation() {
        for (name, molecule) in [
            ("NH2 doublet", amino_radical()),
            ("CH2 triplet", methylene(3)),
        ] {
            lossless_permutations(name, &molecule);
        }
    }

    /// The body of the permutation gate on one fixture.
    fn lossless_permutations(name: &str, molecule: &Molecule) {
        let molecule = molecule.clone();
        let calculator = calculator();
        let scf = GeneratedScfOptions::default();
        let gamma_options = DynamicGammaOptions::default();
        let beta_options = DynamicBetaOptions::default();
        let [_, w_small, w_mid, w_large] = ladder(&molecule);
        // A frequency safe for THG (its objects reach 3w).
        let w = w_small;
        for frequencies in [
            GammaFrequencies::third_harmonic(w),
            GammaFrequencies::dc_kerr(w),
        ] {
            let result = dynamic_second_hyperpolarizability(
                &calculator,
                &molecule,
                &scf,
                &frequencies,
                &gamma_options,
            )
            .expect("off resonance");
            assert_eq!(
                result.overall_permutation_residual,
                0.0,
                "{} has no input leg at the output frequency",
                frequencies.label()
            );
        }
        let mut worst_kerr = 0.0_f64;
        for omega in [w_small, w_mid, w_large] {
            let result = dynamic_second_hyperpolarizability(
                &calculator,
                &molecule,
                &scf,
                &GammaFrequencies::optical_kerr(omega),
                &gamma_options,
            )
            .expect("Kerr off resonance");
            println!(
                "open-shell dynamic response {name} Kerr w = {omega:.4}: output-leg residual {:.3e}, input-leg {:.3e}, \
                 max|gamma| {:.6e}, worst CG {:.3e}, {} solves",
                result.overall_permutation_residual,
                result.intrinsic_asymmetry,
                result.max_abs(),
                result.max_cg_residual,
                result.solve_count
            );
            assert_eq!(result.solve_count, 18, "3 legs + 15 pairs");
            assert!(result.intrinsic_asymmetry < 1.0e-8);
            worst_kerr = worst_kerr.max(result.overall_permutation_residual);
        }
        assert!(
            worst_kerr <= 1.0e-11,
            "{name}: the open-shell Kerr output-leg residual {worst_kerr:.3e} is above the solver floor"
        );
        // It IS the solver floor: tightening the CG tolerance by three decades
        // at the largest frequency must pull it down with it (an O(w^2)
        // assembly defect would not move).
        let tight_solver = DynamicGammaOptions {
            solver: ResponseSolverConfig {
                tolerance: 1.0e-13,
                ..ResponseSolverConfig::default()
            },
            ..DynamicGammaOptions::default()
        };
        let tight = dynamic_second_hyperpolarizability(
            &calculator,
            &molecule,
            &scf,
            &GammaFrequencies::optical_kerr(w_large),
            &tight_solver,
        )
        .expect("Kerr with a tight solver");
        println!(
            "open-shell dynamic response {name} Kerr w = {w_large:.4} with the CG tolerance at 1e-13: output-leg residual \
             {:.3e} (worst CG {:.3e})",
            tight.overall_permutation_residual, tight.max_cg_residual
        );
        assert!(
            tight.overall_permutation_residual <= 0.1 * worst_kerr,
            "the Kerr output-leg residual does not follow the solver tolerance ({:.3e} against \
             {worst_kerr:.3e}); it is not the solver floor",
            tight.overall_permutation_residual
        );
        let run_gamma = |input: [f64; 3]| -> DynamicHyperpolarizability {
            dynamic_second_hyperpolarizability(
                &calculator,
                &molecule,
                &scf,
                &GammaFrequencies { input },
                &gamma_options,
            )
            .expect("off resonance")
        };
        let gamma_cases: [(&str, [f64; 3], [f64; 3], (usize, usize)); 4] = [
            ("THG", [w, w, w], [-3.0 * w, w, w], (0, 1)),
            ("dc-Kerr", [w, 0.0, 0.0], [-w, 0.0, 0.0], (0, 1)),
            ("dc-Kerr", [w, 0.0, 0.0], [w, -w, 0.0], (0, 2)),
            ("Kerr", [w, w, -w], [-w, w, -w], (0, 1)),
        ];
        let mut worst = 0.0_f64;
        for (process, input, permuted_input, (s, t)) in gamma_cases {
            let reference = run_gamma(input);
            let permuted = run_gamma(permuted_input);
            let mut swapped = reference.frequencies.leg_frequencies();
            swapped.swap(s, t);
            let legs = permuted.frequencies.leg_frequencies();
            for slot in 0..4 {
                assert!(
                    (swapped[slot] - legs[slot]).abs() < 1.0e-15,
                    "{process}: not a slot swap"
                );
            }
            let scale = reference.max_abs();
            let mut gap = 0.0_f64;
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        for d in 0..3 {
                            let mut p = [a, b, c, d];
                            p.swap(s, t);
                            gap = gap.max(
                                (reference.tensor[a][b][c][d]
                                    - permuted.tensor[p[0]][p[1]][p[2]][p[3]])
                                    .abs(),
                            );
                        }
                    }
                }
            }
            println!(
                "open-shell dynamic response {name} GATE 9 {process} {} vs {}: slot {s} <-> {t}, {:.3e} relative (solves {} + {})",
                reference.frequencies.label(),
                permuted.frequencies.label(),
                gap / scale,
                reference.solve_count,
                permuted.solve_count
            );
            assert!(scale > 1.0, "vacuous");
            worst = worst.max(gap / scale);
        }
        let run_beta = |input: [f64; 2]| -> DynamicFirstHyperpolarizability {
            dynamic_first_hyperpolarizability(
                &calculator,
                &molecule,
                &scf,
                &BetaFrequencies { input },
                &beta_options,
            )
            .expect("off resonance")
        };
        let beta_cases: [(&str, [f64; 2], [f64; 2]); 3] = [
            ("SHG", [w, w], [-2.0 * w, w]),
            ("EOPE", [w, 0.0], [-w, 0.0]),
            ("OR", [w, -w], [0.0, -w]),
        ];
        for (process, input, permuted_input) in beta_cases {
            let reference = run_beta(input);
            let permuted = run_beta(permuted_input);
            let mut swapped = reference.frequencies.leg_frequencies();
            swapped.swap(0, 1);
            let legs = permuted.frequencies.leg_frequencies();
            for slot in 0..3 {
                assert!(
                    (swapped[slot] - legs[slot]).abs() < 1.0e-15,
                    "{process}: not a slot swap"
                );
            }
            let scale = reference.max_abs();
            let mut gap = 0.0_f64;
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        gap = gap.max((reference.tensor[a][b][c] - permuted.tensor[b][a][c]).abs());
                    }
                }
            }
            println!(
                "open-shell dynamic response {name} GATE 9 beta {process} {} vs {}: slot 0 <-> 1, {:.3e} relative",
                reference.frequencies.label(),
                permuted.frequencies.label(),
                gap / scale
            );
            assert!(scale > 1.0, "vacuous");
            worst = worst.max(gap / scale);
        }
        assert!(
            worst <= 1.0e-11,
            "{name}: the lossless permutation across open-shell processes fails at {worst:.3e} relative"
        );
    }

    // ------------------------------------------------------------------
    // Non-vacuity
    // ------------------------------------------------------------------

    /// Open-shell dynamic response non-vacuity: the triplet's `β(w)` and `γ(w)` differ from the
    /// RESTRICTED singlet's on the same geometry; each channel's even and
    /// odd contributions are individually resolvable and the two channels
    /// differ; and the cross-spin kernel image of a leg — the channel
    /// coupling itself — is a resolvable part of the first-order Fock.
    ///
    /// Measured at `w = 0.023`: the triplet differs from the singlet by 0.99
    /// (`γ`) and 1.09 (`β`) relative; `γ`'s channels contribute 49 and 413
    /// (even) and 0.093 and 1.46 (odd) on a scale of 459; the cross-spin
    /// kernel image is 0.82 of the full one.
    #[test]
    fn the_open_shell_tensors_are_not_the_restricted_ones_and_every_spin_term_is_resolvable() {
        let calculator = calculator();
        let scf = tight_options();
        let triplet = methylene(3);
        let singlet = methylene(1);
        let [_, w, _, _] = ladder(&triplet);
        let gamma_options = DynamicGammaOptions::default();
        let beta_options = DynamicBetaOptions::default();
        let frequencies = GammaFrequencies::optical_kerr(w);
        let open = dynamic_second_hyperpolarizability(
            &calculator,
            &triplet,
            &scf,
            &frequencies,
            &gamma_options,
        )
        .expect("triplet gamma");
        let closed = dynamic_second_hyperpolarizability(
            &calculator,
            &singlet,
            &scf,
            &frequencies,
            &gamma_options,
        )
        .expect("restricted singlet gamma on the same geometry");
        let gamma_difference = gap4(&open.tensor, &closed.tensor) / closed.max_abs();
        let beta_frequencies = BetaFrequencies::electro_optic(w);
        let open_beta = dynamic_first_hyperpolarizability(
            &calculator,
            &triplet,
            &scf,
            &beta_frequencies,
            &beta_options,
        )
        .expect("triplet beta");
        let closed_beta = dynamic_first_hyperpolarizability(
            &calculator,
            &singlet,
            &scf,
            &beta_frequencies,
            &beta_options,
        )
        .expect("restricted singlet beta");
        let beta_difference = gap3(&open_beta.tensor, &closed_beta.tensor) / closed_beta.max_abs();
        println!(
            "open-shell dynamic response non-vacuity: triplet vs restricted singlet CH2 at w = {w}: gamma differs by \
             {gamma_difference:.3e}, beta by {beta_difference:.3e} (relative)"
        );
        assert!(gamma_difference > 1.0e-2 && beta_difference > 1.0e-2);

        // The per-channel parts on the triplet.
        let mut generated = calculator
            .generate_scf_state(&triplet, scf.clone())
            .expect("triplet SCF");
        let gamma_parts = gamma_tensor_open_shell(
            &mut generated,
            &scf,
            &gamma_options,
            &FrequencyPlan::new(&frequencies),
        )
        .expect("per-spin gamma parts");
        let beta_parts = beta_tensor_open_shell(
            &mut generated,
            &scf,
            &beta_options,
            &BetaFrequencyPlan::new(&beta_frequencies),
        )
        .expect("per-spin beta parts");
        let gamma_scale = max_abs4(&gamma_parts.tensor);
        let beta_scale = max_abs3(&beta_parts.tensor);
        let mut reassembled4 = gamma_parts.spin_even[0];
        let mut reassembled3 = beta_parts.spin_even[0];
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    reassembled3[a][b][c] += beta_parts.spin_even[1][a][b][c]
                        + beta_parts.spin_odd[0][a][b][c]
                        + beta_parts.spin_odd[1][a][b][c];
                    for d in 0..3 {
                        reassembled4[a][b][c][d] += gamma_parts.spin_even[1][a][b][c][d]
                            + gamma_parts.spin_odd[0][a][b][c][d]
                            + gamma_parts.spin_odd[1][a][b][c][d];
                    }
                }
            }
        }
        println!(
            "open-shell dynamic response parts, gamma (scale {gamma_scale:.4e}): even a {:.3e} b {:.3e} (a - b \
             {:.3e}), odd a {:.3e} b {:.3e} (a - b {:.3e}); beta (scale {beta_scale:.4e}): even a \
             {:.3e} b {:.3e}, odd a {:.3e} b {:.3e}; reassembly {:.1e} / {:.1e}",
            max_abs4(&gamma_parts.spin_even[0]),
            max_abs4(&gamma_parts.spin_even[1]),
            gap4(&gamma_parts.spin_even[0], &gamma_parts.spin_even[1]),
            max_abs4(&gamma_parts.spin_odd[0]),
            max_abs4(&gamma_parts.spin_odd[1]),
            gap4(&gamma_parts.spin_odd[0], &gamma_parts.spin_odd[1]),
            max_abs3(&beta_parts.spin_even[0]),
            max_abs3(&beta_parts.spin_even[1]),
            max_abs3(&beta_parts.spin_odd[0]),
            max_abs3(&beta_parts.spin_odd[1]),
            gap4(&reassembled4, &gamma_parts.tensor) / gamma_scale,
            gap3(&reassembled3, &beta_parts.tensor) / beta_scale
        );
        assert!(gap4(&reassembled4, &gamma_parts.tensor) <= 1.0e-12 * gamma_scale);
        assert!(gap3(&reassembled3, &beta_parts.tensor) <= 1.0e-12 * beta_scale);
        for spin in 0..2 {
            assert!(
                max_abs4(&gamma_parts.spin_even[spin]) > 1.0e-2 * gamma_scale,
                "gamma even {spin}"
            );
            assert!(
                max_abs4(&gamma_parts.spin_odd[spin]) > 1.0e-9 * gamma_scale,
                "gamma odd {spin}"
            );
            assert!(
                max_abs3(&beta_parts.spin_even[spin]) > 1.0e-2 * beta_scale,
                "beta even {spin}"
            );
            assert!(
                max_abs3(&beta_parts.spin_odd[spin]) > 1.0e-9 * beta_scale,
                "beta odd {spin}"
            );
        }
        assert!(gap4(&gamma_parts.spin_even[0], &gamma_parts.spin_even[1]) > 1.0e-2 * gamma_scale);

        // The channel coupling itself: the cross-spin kernel image of a leg.
        let density_total = total_density(&generated).expect("density");
        let field_operators =
            field_coupling_operators(&mut generated.scc_potential, &density_total).expect("h^F");
        let paired = UnrestrictedPaired::from_state(&generated).expect("paired");
        let mut report = ResponseReport::new();
        let legs = field_legs_open_shell(
            &mut generated,
            &scf,
            &paired,
            &field_operators,
            w,
            &ResponseSolverConfig::default(),
            &mut report,
        )
        .expect("legs");
        let zero = Matrix::zeros(legs[0][2].density.nrows(), legs[0][2].density.ncols());
        let (full_alpha, _) = ucphf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            &scf,
            &paired.base[0],
            &paired.base[1],
            &legs[0][2].density,
            &legs[1][2].density,
        )
        .expect("coupled kernel");
        let (cross_alpha, _) = ucphf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            &scf,
            &paired.base[0],
            &paired.base[1],
            &zero,
            &legs[1][2].density,
        )
        .expect("cross-spin kernel");
        let ratio = cross_alpha.max_abs() / full_alpha.max_abs();
        println!(
            "open-shell dynamic response channel coupling: |K_a[0, P^b]| / |K_a[P^a, P^b]| = {ratio:.3e} on the z leg \
             of the triplet"
        );
        assert!(
            ratio > 1.0e-2,
            "the cross-spin kernel image is not resolvable"
        );
    }
}
