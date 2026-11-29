// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `∂E/∂Δp` for the three mechanism-A classes that reach the energy through a
//! KERNEL rather than through a matrix element: `hubbard`, `shell_hubbard` and
//! `fock_cscale` (design §11 (analytic NN parameter adjoints)).
//!
//! # Why these three needed their own module
//!
//! The eight classes [`super::adjoint_analytic`] already covers each ride a
//! production adjoint the converged state publishes directly — a shell-level
//! adjoint, a repulsion `∂E/∂α`, an AES dipole-scale adjoint. The Hubbard
//! family does not: `pa_hubbard_parameter` and `ps_tb2_shell_hubbard` enter the
//! energy only through the per-shell effective hardness `η`, which is inside
//! the second-order `γ₂` kernel and the third-order `τ₃` kernel, and
//! `pa_hubbard_parameter` additionally sits inside the MFX exchange `γ`.
//! `pa_fock_cscale` sits inside the bond-order-correction kernel `κ`. The
//! adjoints `∂E/∂γ₂`, `∂E/∂τ₃`, `∂E/∂γ_MFX` and `∂E/∂κ` all exist in
//! production — they are exactly what the GEOMETRY gradient contracts against
//! `∂(kernel)/∂R` — so what was missing was never an adjoint. It was the other
//! half of the chain, `∂(kernel)/∂(parameter)`.
//!
//! # The chain, leg by leg
//!
//! ```text
//! η_s   = U_A · S_{A,l} · (1 + k_cn(√(CN_A+ε) − δ))      (charge kernels)
//! U^x_s = U_A · ps_fock_shell_hubbard(Z_A, l)            (MFX exchange)
//! coeff_IJ = ½(c_I + c_J)                                (BOCORR)
//! ```
//!
//! Every one of those is EXACTLY PROPORTIONAL to the table entry the class
//! shifts, so `∂η_s/∂U_A = η_s/U_A` and `∂U^x_s/∂U_A = U^x_s/U_A` are algebraic
//! identities of the production definition rather than second derivations of
//! it — the same argument [`super::adjoint_analytic`] uses for `α = α⁰·f(CN)`
//! and `Z = Z⁰(1−k_q q)`. The `U_A = 0` degeneracy of the quotient is handled
//! explicitly.
//!
//! From there the two halves meet:
//!
//! | leg | adjoint used | how the parameter derivative is delivered |
//! |---|---|---|
//! | first-order offsite charge | `first_order_offsite_energy_potential_gradient_with_atoms` | `∂γ₂/∂p` handed to the production `dgamma_derivatives` slot |
//! | second-order charge | `second_order_charge_energy_potential_gradient` | the same |
//! | second-order reference offsite | `reference_offsite_energy_potential_gradient_with_atoms` | the same |
//! | third-order two-body | `third_order_twobody_energy_potential_gradient` | `∂τ₃/∂p` handed to `dtau_derivatives` |
//! | MFX exchange | `kfock_unified_with_adjoint`'s `gamma_adjoint` | contracted with `∂γ_MFX/∂p` |
//! | BOCORR | the same call's `bocorr_adjoint` | contracted with `∂κ/∂p` |
//!
//! The first four rows are the LINEAR-FORM identity in its strongest form: the
//! production routine that contracts `∂kernel/∂R` into a geometry-gradient
//! component is handed `∂kernel/∂parameter` instead and returns the parameter
//! derivative, because the energy is exactly linear in each kernel and the
//! contraction does not know or care which variable the derivative was taken
//! with respect to. Nothing here re-derives a charge energy.
//!
//! The two exchange rows use the SAME adjoint matrices the assembly's
//! `mfx_gamma_derivatives` / `mfx_bocorr_derivatives` loop contracts. The
//! reassembled exchange energy is returned in [`KernelCertification`] so the
//! gate can check it against the assembly's own `energy.fock_mfx`: a wrong
//! representative-AO map would put the adjoint in the wrong shell space, every
//! shape would still match, and nothing else would notice.
//!
//! # What IS derived here, and why it is small
//!
//! Three `∂kernel/∂(hardness)` factors have no production counterpart and are
//! written out below:
//!
//!  * `∂τ₃/∂η` — the five lines of `build_charge_tau3_into`'s own `dt_dh`,
//!    `dh_dei`, `dh_dej`, mirrored (the builder computes them inline for its
//!    CN chain and does not export them). Gated against a central difference
//!    of the production builder.
//!  * `∂γ_MFX/∂w` — the quotient-rule `w` derivative of
//!    [`crate::formula::mfx_offsite_gamma`], which only ever had its `r`
//!    derivatives.
//!  * `∂(avg_mfx_hardness)/∂U` — the `U` derivative of the universal
//!    interpolation `2^{ξ−1}(U_aU_b)^{ξ/2}/(U_a+U_b)^{ξ−1}`.
//!
//! `∂γ₂/∂η` is NOT derived: the production
//! [`crate::formula::gxtb_effective_coulomb_gamma_deriv_eta_i`] is what the
//! CN chain of `build_charge_gamma2_into` already uses, and the diagonal
//! coefficient of `1` mirrors that builder's own `sink.set_element(…, i, i,
//! d_eta)`.
//!
//! # Placement
//!
//! design §11 (analytic NN parameter adjoints) offers `src/formula/fock/hubbard_derivative.rs` or
//! `src/nn/`. This is `src/nn/`: the whole module is NN-adjoint plumbing
//! around three small closed forms, another contributor holds uncommitted work in
//! `src/formula/fock/mod.rs`, and putting it here keeps analytic NN parameter adjoints to files this
//! track owns outright.
//!
//! # Cost
//!
//! One `nshell × nshell` direction matrix per shifted slot for the charge
//! legs, so `O(n_slots · nshell²)` — the same shape (and the same `O(N³)`
//! order) as [`super::adjoint_analytic`]'s existing `hubbard_derivs` leg. The
//! exchange legs are a single `O(nshell²)` pass for every atom at once. The
//! alternative it replaces is `2 · n_slots` fully re-converged SCF solves.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::formula::thirdorder::{TAU3_OFFSITE_DECAY, TAU3_OFFSITE_PREF, TAU3_ONSITE_COEFF};
use crate::formula::{
    first_order_offsite_energy_potential_gradient_with_atoms,
    gxtb_effective_coulomb_gamma_deriv_eta_i, kfock_unified_with_adjoint, mfx_shell_weight,
    reference_offsite_energy_potential_gradient_with_atoms,
    second_order_charge_energy_potential_gradient, third_order_twobody_energy_potential_gradient,
};
use crate::integrals::{GeneratedScfState, ShellBasis, charge_shell_active};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::GxtbParameterView;

use super::shifts::NnParameterShifts;

/// `∂γ_MFX/∂w`, the shell-weight derivative of
/// [`crate::formula::mfx_offsite_gamma`].
///
/// `γ = N/D` with `N = α + (1−α)erf(ωr)` and `D = r + e^{−ar}/w`
/// (`a = k0 + k1·r0`). Only `D` carries `w`, and `∂D/∂w = −e^{−ar}/w²`, so
///
/// ```text
/// ∂γ/∂w = −N D⁻² ∂D/∂w = N e^{−ar} / (w² D²)
/// ```
///
/// The `r = 0` short circuit mirrors the value kernel's, which returns `0`
/// there and therefore has a zero `w` derivative too.
pub fn mfx_offsite_gamma_deriv_w(
    r: f64,
    w: f64,
    r0: f64,
    alpha: f64,
    omega: f64,
    k0: f64,
    k1: f64,
) -> f64 {
    if r == 0.0 || w == 0.0 {
        return 0.0;
    }
    let a = k0 + k1 * r0;
    let num = alpha + (1.0 - alpha) * crate::formula::erf(omega * r);
    let exp = (-a * r).exp();
    let den = r + exp / w;
    num * exp / (w * w * den * den)
}

/// `∂/∂U_a` of [`crate::formula::avg_mfx_hardness`].
///
/// `avg = 2^{ξ−1}(U_aU_b)^{ξ/2}(U_a+U_b)^{1−ξ}` is a product of powers, so its
/// logarithmic derivative is exact for every `ξ` at once:
///
/// ```text
/// ∂avg/∂U_a = avg · ( ξ/(2U_a) − (ξ−1)/(U_a+U_b) )
/// ```
///
/// which reproduces `2U_b²/(U_a+U_b)²` at `ξ = 2` (harmonic) and
/// `½√(U_b/U_a)` at `ξ = 1` (geometric) — the two special cases the value
/// function short-circuits. Returns `0` on the non-positive inputs where the
/// value function itself returns `NaN`, so a dead shell contributes nothing
/// instead of poisoning the whole gradient.
pub fn avg_mfx_hardness_deriv_first(u_a: f64, u_b: f64, xi: f64) -> f64 {
    if !u_a.is_finite() || !u_b.is_finite() || !xi.is_finite() || u_a <= 0.0 || u_b <= 0.0 {
        return 0.0;
    }
    let average = crate::formula::avg_mfx_hardness(u_a, u_b, xi);
    average * (0.5 * xi / u_a - (xi - 1.0) / (u_a + u_b))
}

/// The per-leg decomposition of the three kernel classes' `∂E/∂(raw output)`.
///
/// Kept as separate legs rather than summed because the analytic NN parameter adjoints gate has to show
/// each leg is NON-VACUOUS: an exchange leg that is silently zero would leave
/// `hubbard`'s gradient looking plausible (the charge legs dominate it) while
/// the training signal for the exchange channel was simply absent. Every entry
/// is already chained through the bounded parameterization's `dp/dx` and
/// scaled by the term's `term_scales` factor, so the class column is the sum
/// of its legs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KernelParameterLegs {
    /// `hubbard`, the γ₂ family (first-order offsite + second order +
    /// second-order reference offsite), per atom.
    pub hubbard_gamma2: Vec<f64>,
    /// `hubbard`, the third-order two-body τ₃ leg, per atom.
    pub hubbard_tau3: Vec<f64>,
    /// `hubbard`, the MFX exchange γ leg, per atom.
    pub hubbard_exchange: Vec<f64>,
    /// `shell_hubbard`, the γ₂ family, per (atom, shell).
    pub shell_hubbard_gamma2: Vec<f64>,
    /// `shell_hubbard`, the τ₃ leg, per (atom, shell).
    pub shell_hubbard_tau3: Vec<f64>,
    /// `fock_cscale`, the BOCORR κ leg, per atom.
    pub fock_cscale_bocorr: Vec<f64>,
    /// Reassembled energies, for the gate.
    pub certification: KernelCertification,
}

impl KernelParameterLegs {
    /// `∂E/∂x` for the `hubbard` class.
    pub fn hubbard(&self) -> Vec<f64> {
        sum_legs(&[
            &self.hubbard_gamma2,
            &self.hubbard_tau3,
            &self.hubbard_exchange,
        ])
    }

    /// `∂E/∂x` for the `shell_hubbard` class.
    pub fn shell_hubbard(&self) -> Vec<f64> {
        sum_legs(&[&self.shell_hubbard_gamma2, &self.shell_hubbard_tau3])
    }

    /// `∂E/∂x` for the `fock_cscale` class.
    pub fn fock_cscale(&self) -> Vec<f64> {
        self.fock_cscale_bocorr.clone()
    }
}

fn sum_legs(legs: &[&Vec<f64>]) -> Vec<f64> {
    let width = legs.iter().map(|leg| leg.len()).max().unwrap_or(0);
    let mut out = vec![0.0; width];
    for leg in legs {
        for (slot, value) in leg.iter().enumerate() {
            out[slot] += value;
        }
    }
    out
}

/// Energies REASSEMBLED from the same inputs the legs contract, in the term's
/// own units and BEFORE `term_scales`.
///
/// These are not diagnostics. Each one is the "did I pick up the right
/// objects?" question for a leg whose adjoint is contracted by index: the
/// exchange adjoint lives in shell/atom space reduced by a representative-AO
/// map, and a wrong map produces a perfectly shaped wrong answer. The gate
/// compares these against the assembly's own `EnergyBreakdown`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KernelCertification {
    /// `½qᵀγ₂q` from the state's own `q` and `γ₂`, or `0` when the second-order
    /// charge term is off.
    pub second_order_charge: f64,
    /// `⅓Σ γ₃ q²(τq)` from the state's own inputs, or `0` when the third-order
    /// two-body term is off.
    pub third_order_twobody: f64,
    /// The unified exchange energy recomputed from the state, or `0` when
    /// exchange is off.
    pub exchange: f64,
    /// Whether the exchange adjoints were available at all (exchange enabled
    /// AND on the unified route).
    pub exchange_available: bool,
}

/// A per-term correction factor from [`crate::calculator::CalculationOptions`].
fn term_scale(calculator: &GxtbCalculator, key: &str) -> f64 {
    calculator
        .options()
        .term_scales
        .get(key)
        .copied()
        .unwrap_or(1.0)
}

fn shell_distance(a: &ShellBasis, b: &ShellBasis) -> f64 {
    let dx = a.center[0] - b.center[0];
    let dy = a.center[1] - b.center[1];
    let dz = a.center[2] - b.center[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Everything both leg assemblies read, gathered once.
///
/// A struct rather than a ten-parameter signature: the two assemblies share
/// every input but one, and a positional list that long is exactly where two
/// `&[f64]` of the same shape (`hubbard_values` and `shell_hubbard_values`)
/// get swapped at a call site with no type error and no visible symptom.
struct KernelContext<'a, 'v> {
    view: &'a GxtbParameterView<'v>,
    molecule: &'a Molecule,
    state: &'a GeneratedScfState,
    /// The rebuilt shell basis of the converged state.
    basis: &'a [ShellBasis],
    atoms: usize,
    shells_per_atom: usize,
    charge_scale: f64,
    exchange_scale: f64,
    /// The SHIFTED `pa_hubbard_parameter` per atom (the chains divide by it).
    hubbard_values: &'a [f64],
    /// The SHIFTED `ps_tb2_shell_hubbard` per (atom, shell).
    shell_hubbard_values: &'a [f64],
}

/// `∂E/∂x` for `hubbard`, `shell_hubbard` and `fock_cscale`, leg by leg.
///
/// `basis` must be the rebuilt shell basis of the converged state (see
/// [`super::adjoint_analytic`]'s `rebuilt_shell_basis`, which bit-compares it
/// against the state before handing it over).
pub(super) fn kernel_parameter_legs(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    state: &GeneratedScfState,
    basis: &[ShellBasis],
    shifts: &NnParameterShifts,
) -> Result<KernelParameterLegs> {
    kernel_parameter_legs_with(calculator, molecule, state, basis, shifts, None)
}

/// The `γ₂`/`τ₃` adjoints a streamed gradient traced (`∂E/∂γ₂`, `∂E/∂τ₃`).
pub(super) type TracedChargeKernels<'a> = (Option<&'a Matrix>, Option<&'a Matrix>);

/// [`kernel_parameter_legs`], with the charge legs from TRACED kernel
/// adjoints when `traced` is given: one [`charge_hardness_adjoint`] pass per
/// kernel (`O(nshell²)`) and the proportionality `η ∝ U_A`, `η ∝ S_s`,
/// instead of one direction matrix per slot. The exchange legs are unchanged.
pub(super) fn kernel_parameter_legs_with(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    state: &GeneratedScfState,
    basis: &[ShellBasis],
    shifts: &NnParameterShifts,
    traced: Option<TracedChargeKernels<'_>>,
) -> Result<KernelParameterLegs> {
    let _scope = crate::profiler::profile_scope("nn.adjoint.kernel_legs");
    let nat = molecule.len();
    let width = shifts.shells_per_atom();
    let view = calculator
        .parameters()
        .gxtb_with_shifts(super::ShiftView::new(shifts));
    let numbers = molecule.atomic_numbers();
    let charge_scale = term_scale(calculator, "charge");
    let exchange_scale = term_scale(calculator, "exchange");

    let mut legs = KernelParameterLegs {
        hubbard_gamma2: vec![0.0; nat],
        hubbard_tau3: vec![0.0; nat],
        hubbard_exchange: vec![0.0; nat],
        shell_hubbard_gamma2: vec![0.0; nat * width],
        shell_hubbard_tau3: vec![0.0; nat * width],
        fock_cscale_bocorr: vec![0.0; nat],
        certification: KernelCertification::default(),
    };

    // The shifted table entries the chains divide by. A zero entry makes the
    // parameter's whole contribution structurally zero (η and U^x are
    // PROPORTIONAL to it), so the quotient is replaced by an explicit zero
    // rather than evaluated as 0/0.
    let hubbard_values: Result<Vec<f64>> = (0..nat)
        .map(|atom| view.hubbard_parameter_for_atom(numbers[atom], atom))
        .collect();
    let hubbard_values = hubbard_values?;
    let mut shell_hubbard_values = vec![0.0; nat * width];
    for atom in 0..nat {
        for shell0 in 0..width {
            shell_hubbard_values[atom * width + shell0] =
                view.shell_hubbard_for_atom(numbers[atom], shell0, atom)?;
        }
    }

    let context = KernelContext {
        view: &view,
        molecule,
        state,
        basis,
        atoms: nat,
        shells_per_atom: width,
        charge_scale,
        exchange_scale,
        hubbard_values: &hubbard_values,
        shell_hubbard_values: &shell_hubbard_values,
    };
    {
        let _scope = crate::profiler::profile_scope("nn.adjoint.kernel_legs.charge");
        match traced {
            Some((gamma2, tau3)) => charge_kernel_legs_traced(&context, gamma2, tau3, &mut legs)?,
            None => charge_kernel_legs(&context, &mut legs)?,
        }
    }
    {
        let _scope = crate::profiler::profile_scope("nn.adjoint.kernel_legs.exchange");
        exchange_kernel_legs(&context, &mut legs)?;
    }
    Ok(legs)
}

/// The γ₂ family and the τ₃ leg from the traced kernel adjoints: `∂E/∂η_s` for
/// every shell in one pass per kernel ([`charge_hardness_adjoint`]), then the
/// same proportionality the per-slot route uses (`∂η_s/∂U_A = η_s/U_A`,
/// `∂η_s/∂S_s = η_s/S_s`). The certification energies are the per-slot
/// route's.
fn charge_kernel_legs_traced(
    context: &KernelContext<'_, '_>,
    gamma2_adjoint: Option<&Matrix>,
    tau3_adjoint: Option<&Matrix>,
    legs: &mut KernelParameterLegs,
) -> Result<()> {
    let &KernelContext {
        view,
        state,
        basis,
        atoms: nat,
        shells_per_atom: width,
        charge_scale,
        hubbard_values,
        shell_hubbard_values,
        ..
    } = context;
    let electronic = &state.electronic_state;
    let (Some(q_shell), Some(shell_atoms)) = (
        electronic.charge_shell_charges.as_deref(),
        electronic.charge_shell_atoms.as_deref(),
    ) else {
        return Ok(());
    };
    let nshell = basis.len();
    if q_shell.len() != nshell || shell_atoms.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "NN kernel adjoint (traced): shell charges vs rebuilt basis".to_string(),
            expected: format!("{nshell} shells"),
            actual: format!("{} shell charges", q_shell.len()),
        });
    }
    let (eta, _d_eta_dcn, gexp) = crate::integrals::charge_second_order_hardness_inputs(
        view,
        basis,
        &state.coordination.values,
        state.scc_options.include_second_order_hubbard_cn_scaling,
    )?;
    let active: Vec<bool> = basis.iter().map(charge_shell_active).collect();
    let q_atom = electronic
        .atomic_charges
        .clone()
        .unwrap_or_else(|| vec![0.0; nat]);
    if let Some(gamma2) = electronic.charge_gamma2.as_ref() {
        legs.certification.second_order_charge =
            crate::formula::second_order_charge_energy_potential(q_shell, gamma2)?.energy;
    }
    if let (Some(tau3), Some(gamma3)) = (
        electronic.charge_tau3.as_ref(),
        electronic.charge_gamma3_shell.as_deref(),
    ) {
        legs.certification.third_order_twobody =
            crate::formula::third_order_twobody_energy_potential(
                q_shell,
                &q_atom,
                shell_atoms,
                gamma3,
                tau3,
            )?
            .energy;
    }
    let gamma2_part = charge_hardness_adjoint(basis, &eta, &active, gexp, gamma2_adjoint, None)?;
    let tau3_part = charge_hardness_adjoint(basis, &eta, &active, gexp, None, tau3_adjoint)?;
    for (index, shell) in basis.iter().enumerate() {
        if !active[index] {
            continue;
        }
        let atom = shell.atom_index;
        let u = hubbard_values[atom];
        if u != 0.0 {
            legs.hubbard_gamma2[atom] += charge_scale * gamma2_part[index] * eta[index] / u;
            legs.hubbard_tau3[atom] += charge_scale * tau3_part[index] * eta[index] / u;
        }
        if shell.shell0 < width {
            let slot = atom * width + shell.shell0;
            let s = shell_hubbard_values[slot];
            if s != 0.0 {
                legs.shell_hubbard_gamma2[slot] +=
                    charge_scale * gamma2_part[index] * eta[index] / s;
                legs.shell_hubbard_tau3[slot] += charge_scale * tau3_part[index] * eta[index] / s;
            }
        }
    }
    Ok(())
}

/// The γ₂ family and the third-order two-body τ₃ leg.
fn charge_kernel_legs(
    context: &KernelContext<'_, '_>,
    legs: &mut KernelParameterLegs,
) -> Result<()> {
    let &KernelContext {
        view,
        state,
        basis,
        atoms: nat,
        shells_per_atom: width,
        charge_scale,
        hubbard_values,
        shell_hubbard_values,
        ..
    } = context;
    let electronic = &state.electronic_state;
    let (Some(q_shell), Some(shell_atoms)) = (
        electronic.charge_shell_charges.as_deref(),
        electronic.charge_shell_atoms.as_deref(),
    ) else {
        return Ok(());
    };
    let nshell = basis.len();
    if q_shell.len() != nshell || shell_atoms.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "NN kernel adjoint: shell charges vs rebuilt basis".to_string(),
            expected: format!("{nshell} shells"),
            actual: format!("{} shell charges", q_shell.len()),
        });
    }

    // η and the kernel exponent, from the ONE shared resolver the SCF's own
    // γ₂ and τ₃ builders call (`charge_second_order_hardness_inputs`), so the
    // derivative cannot be taken at a different η than the density saw.
    let (eta, _d_eta_dcn, gexp) = crate::integrals::charge_second_order_hardness_inputs(
        view,
        basis,
        &state.coordination.values,
        state.scc_options.include_second_order_hubbard_cn_scaling,
    )?;
    let active: Vec<bool> = basis.iter().map(charge_shell_active).collect();

    let q_atom = electronic
        .atomic_charges
        .clone()
        .unwrap_or_else(|| vec![0.0; nat]);
    let gamma2 = electronic.charge_gamma2.as_ref();
    let tau3 = electronic.charge_tau3.as_ref();
    let gamma3 = electronic.charge_gamma3_shell.as_deref();
    let delta_reference = electronic.charge_first_order_delta_reference.as_deref();
    let first_offsite_on = electronic
        .charge_first_order_offsite_enabled
        .unwrap_or(false);
    let reference_on = electronic
        .charge_second_order_reference_enabled
        .unwrap_or(false);

    if let Some(gamma2) = gamma2 {
        legs.certification.second_order_charge =
            crate::formula::second_order_charge_energy_potential(q_shell, gamma2)?.energy;
    }
    if let (Some(tau3), Some(gamma3)) = (tau3, gamma3) {
        legs.certification.third_order_twobody =
            crate::formula::third_order_twobody_energy_potential(
                q_shell,
                &q_atom,
                shell_atoms,
                gamma3,
                tau3,
            )?
            .energy;
    }

    // One pass per shifted slot. `d_eta` is the slot's `∂η/∂x_table`, sparse by
    // construction: `hubbard` touches every shell of its atom, `shell_hubbard`
    // exactly the shells of one (atom, shell0) pair.
    let mut d_eta = vec![0.0; nshell];
    // Built ONCE: the image walk is the same for every slot, and rebuilding it
    // per slot would make a `hubbard` sweep quadratic in the image count.
    let periodic = match context.molecule.cell() {
        Some(cell) => Some(PeriodicKernelImages::new(context.molecule, cell)?),
        None => None,
    };
    let run_slot = |d_eta: &[f64]| -> Result<(f64, f64)> {
        let dgamma = gamma2_direction(basis, &eta, &active, d_eta, gexp, periodic.as_ref())?;
        let mut charge = 0.0;
        if let Some(gamma2) = gamma2 {
            let table = [dgamma.clone()];
            charge += second_order_charge_energy_potential_gradient(q_shell, gamma2, &table)?
                .gradient_components[0];
            if let Some(delta_reference) = delta_reference {
                if first_offsite_on {
                    charge += first_order_offsite_energy_potential_gradient_with_atoms(
                        q_shell,
                        shell_atoms,
                        delta_reference,
                        gamma2,
                        &table,
                    )?
                    .gradient_components[0];
                }
                if reference_on {
                    charge += reference_offsite_energy_potential_gradient_with_atoms(
                        q_shell,
                        shell_atoms,
                        delta_reference,
                        gamma2,
                        &table,
                    )?
                    .gradient_components[0];
                }
            }
        }
        let mut third = 0.0;
        if let (Some(tau3), Some(gamma3)) = (tau3, gamma3) {
            let dtau = tau3_direction(basis, &eta, &active, d_eta, periodic.as_ref());
            third += third_order_twobody_energy_potential_gradient(
                q_shell,
                &q_atom,
                shell_atoms,
                gamma3,
                tau3,
                &[dtau],
            )?
            .gradient_components[0];
        }
        Ok((charge * charge_scale, third * charge_scale))
    };

    for atom in 0..nat {
        let u = hubbard_values[atom];
        if u == 0.0 {
            continue;
        }
        d_eta.iter_mut().for_each(|slot| *slot = 0.0);
        let mut touched = false;
        for (index, shell) in basis.iter().enumerate() {
            if shell.atom_index == atom && active[index] {
                d_eta[index] = eta[index] / u;
                touched = true;
            }
        }
        if !touched {
            continue;
        }
        let (charge, third) = run_slot(&d_eta)?;
        legs.hubbard_gamma2[atom] = charge;
        legs.hubbard_tau3[atom] = third;
    }

    for atom in 0..nat {
        for shell0 in 0..width {
            let slot = atom * width + shell0;
            let s = shell_hubbard_values[slot];
            if s == 0.0 {
                continue;
            }
            d_eta.iter_mut().for_each(|value| *value = 0.0);
            let mut touched = false;
            for (index, shell) in basis.iter().enumerate() {
                if shell.atom_index == atom && shell.shell0 == shell0 && active[index] {
                    d_eta[index] = eta[index] / s;
                    touched = true;
                }
            }
            if !touched {
                continue;
            }
            let (charge, third) = run_slot(&d_eta)?;
            legs.shell_hubbard_gamma2[slot] = charge;
            legs.shell_hubbard_tau3[slot] = third;
        }
    }
    Ok(())
}

/// `∂γ₂/∂x` for one slot's `∂η/∂x`.
///
/// Mirrors `build_charge_gamma2_into` exactly: the diagonal is `γ₂[i,i] = η_i`
/// (the builder's own CN chain writes `d_eta` there with coefficient one), and
/// the off-diagonal uses the production
/// [`crate::formula::gxtb_effective_coulomb_gamma_deriv_eta_i`] in BOTH
/// arguments, which is the same pair of factors that builder contracts against
/// `∂η/∂R`.
fn gamma2_direction(
    basis: &[ShellBasis],
    eta: &[f64],
    active: &[bool],
    d_eta: &[f64],
    gexp: f64,
    periodic: Option<&PeriodicKernelImages>,
) -> Result<Matrix> {
    if let Some(periodic) = periodic {
        return Ok(periodic_gamma2_direction(
            basis, eta, active, d_eta, gexp, periodic,
        ));
    }
    Ok(molecular_gamma2_direction(basis, eta, active, d_eta, gexp))
}

fn molecular_gamma2_direction(
    basis: &[ShellBasis],
    eta: &[f64],
    active: &[bool],
    d_eta: &[f64],
    gexp: f64,
) -> Matrix {
    let nshell = basis.len();
    let mut dgamma = Matrix::zeros(nshell, nshell);
    for i in 0..nshell {
        if !active[i] {
            continue;
        }
        if d_eta[i] != 0.0 {
            dgamma[(i, i)] = d_eta[i];
        }
        for j in (i + 1)..nshell {
            if !active[j] || (d_eta[i] == 0.0 && d_eta[j] == 0.0) {
                continue;
            }
            let r = shell_distance(&basis[i], &basis[j]);
            let mut value = 0.0;
            if d_eta[i] != 0.0 {
                value +=
                    gxtb_effective_coulomb_gamma_deriv_eta_i(r, eta[i], eta[j], gexp) * d_eta[i];
            }
            if d_eta[j] != 0.0 {
                value +=
                    gxtb_effective_coulomb_gamma_deriv_eta_i(r, eta[j], eta[i], gexp) * d_eta[j];
            }
            dgamma[(i, j)] = value;
            dgamma[(j, i)] = value;
        }
    }
    dgamma
}

/// The image list and cell every PERIODIC kernel direction walks, gathered
/// once per call rather than per slot.
///
/// The cutoff and the margin are the production builders' own
/// ([`crate::integrals::gxtb_periodic_gamma_sr_cutoff`],
/// [`crate::periodic::pair_margin`]): a direction summed over a different
/// image set than the value it differentiates is the one defect that would
/// look like a small disagreement rather than a wrong object.
struct PeriodicKernelImages {
    images: Vec<crate::periodic::LatticeImage>,
    cutoff: f64,
    /// Atom positions — the γ₂ image walk is over ATOM separations (the
    /// production periodic γ₂ builder's own convention), while τ₃'s is over
    /// SHELL centres. They coincide today, and mirroring each builder
    /// separately is what keeps them from silently diverging.
    positions: Vec<[f64; 3]>,
}

impl PeriodicKernelImages {
    fn new(molecule: &Molecule, cell: &crate::periodic::Lattice) -> Result<Self> {
        let cutoff = crate::integrals::gxtb_periodic_gamma_sr_cutoff();
        let images = crate::periodic::lattice_translations_within(
            cell,
            cutoff,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?;
        Ok(Self {
            images,
            cutoff,
            positions: molecule.atoms().iter().map(|atom| atom.position).collect(),
        })
    }
}

/// `∂γ₂^per/∂x` — the periodic sibling of [`molecular_gamma2_direction`],
/// mirroring [`crate::integrals::build_charge_gamma2_periodic_into`] term by
/// term.
///
/// The Ewald LONG-RANGE leg (`coulomb[a][b]`) and the `−1/r` subtraction carry
/// no `η` at all, so they drop out of the derivative exactly — which is why
/// this is not the molecular kernel with an image sum bolted on: the periodic
/// value has a `1/r` piece the derivative must NOT see. What survives is the
/// same-atom onsite kernel at `r = 0` plus the short-range image sum, in both
/// `η` slots, and the DIAGONAL follows the same rule (the periodic builder's
/// diagonal is `γ(0,η,η) + Σ_{T≠0}[γ − 1/r] + coulomb`, not the bare `η` of
/// the molecular builder).
fn periodic_gamma2_direction(
    basis: &[ShellBasis],
    eta: &[f64],
    active: &[bool],
    d_eta: &[f64],
    gexp: f64,
    periodic: &PeriodicKernelImages,
) -> Matrix {
    let nshell = basis.len();
    let mut dgamma = Matrix::zeros(nshell, nshell);
    for i in 0..nshell {
        if !active[i] {
            continue;
        }
        for j in i..nshell {
            if !active[j] || (d_eta[i] == 0.0 && d_eta[j] == 0.0) {
                continue;
            }
            let atom_i = basis[i].atom_index;
            let atom_j = basis[j].atom_index;
            let mut leg_i = 0.0;
            let mut leg_j = 0.0;
            if atom_i == atom_j {
                leg_i += gxtb_effective_coulomb_gamma_deriv_eta_i(0.0, eta[i], eta[j], gexp);
                leg_j += gxtb_effective_coulomb_gamma_deriv_eta_i(0.0, eta[j], eta[i], gexp);
            }
            let base = [
                periodic.positions[atom_i][0] - periodic.positions[atom_j][0],
                periodic.positions[atom_i][1] - periodic.positions[atom_j][1],
                periodic.positions[atom_i][2] - periodic.positions[atom_j][2],
            ];
            for image in &periodic.images {
                if atom_i == atom_j && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let shifted = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r =
                    (shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2])
                        .sqrt();
                if r <= 1.0e-12 || r > periodic.cutoff {
                    continue;
                }
                leg_i += gxtb_effective_coulomb_gamma_deriv_eta_i(r, eta[i], eta[j], gexp);
                leg_j += gxtb_effective_coulomb_gamma_deriv_eta_i(r, eta[j], eta[i], gexp);
            }
            let value = leg_i * d_eta[i] + leg_j * d_eta[j];
            dgamma[(i, j)] = value;
            dgamma[(j, i)] = value;
        }
    }
    dgamma
}

/// `∂τ₃/∂x` for one slot's `∂η/∂x`.
///
/// `build_charge_tau3_into` computes `dt_dh`, `dh_dei` and `dh_dej` INLINE for
/// its own `η(CN)` chain and exports none of them, so the three lines are
/// mirrored here against the same constants (`crate::formula::thirdorder`) the
/// builder imports. `tests::the_tau3_hardness_derivative_matches_the_builder`
/// is what keeps the mirror honest: it central-differences the production
/// builder in `η` and compares.
///
/// The PERIODIC branch mirrors the builder's periodic dispatch instead: the
/// onsite `−c·h²` rule at `T = 0` for a same-atom pair plus the offsite
/// kernel over every image inside the short-range cutoff, with `dτ/dh`
/// ACCUMULATED across all of them before the `dh/dη` chain — which is what
/// makes it different from evaluating the molecular direction at the
/// minimum image.
fn tau3_direction(
    basis: &[ShellBasis],
    eta: &[f64],
    active: &[bool],
    d_eta: &[f64],
    periodic: Option<&PeriodicKernelImages>,
) -> Matrix {
    if let Some(periodic) = periodic {
        return periodic_tau3_direction(basis, eta, active, d_eta, periodic);
    }
    molecular_tau3_direction(basis, eta, active, d_eta)
}

fn periodic_tau3_direction(
    basis: &[ShellBasis],
    eta: &[f64],
    active: &[bool],
    d_eta: &[f64],
    periodic: &PeriodicKernelImages,
) -> Matrix {
    let nshell = basis.len();
    let mut dtau = Matrix::zeros(nshell, nshell);
    for i in 0..nshell {
        if !active[i] {
            continue;
        }
        for j in i..nshell {
            if !active[j] || (d_eta[i] == 0.0 && d_eta[j] == 0.0) {
                continue;
            }
            let (ei, ej) = (eta[i], eta[j]);
            let sum = ei + ej;
            if sum <= 1.0e-12 {
                continue;
            }
            let h = 2.0 * ei * ej / sum;
            let same_atom = basis[i].atom_index == basis[j].atom_index;
            let mut dt_dh_total = 0.0;
            if same_atom {
                dt_dh_total += -2.0 * TAU3_ONSITE_COEFF * h;
            }
            let base = [
                basis[i].center[0] - basis[j].center[0],
                basis[i].center[1] - basis[j].center[1],
                basis[i].center[2] - basis[j].center[2],
            ];
            for image in &periodic.images {
                if same_atom && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let shifted = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r =
                    (shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2])
                        .sqrt();
                if !(1.0e-12..=periodic.cutoff).contains(&r) {
                    continue;
                }
                let u = r / h;
                let x = TAU3_OFFSITE_DECAY * u;
                let exp_term = (-x).exp();
                let dt_du = TAU3_OFFSITE_PREF * exp_term * (1.0 - 2.0 * x + 0.5 * x * x);
                dt_dh_total += dt_du * (-u / h);
            }
            let dh =
                2.0 * ej * ej / (sum * sum) * d_eta[i] + 2.0 * ei * ei / (sum * sum) * d_eta[j];
            let value = dt_dh_total * dh;
            dtau[(i, j)] = value;
            if i != j {
                dtau[(j, i)] = value;
            }
        }
    }
    dtau
}

fn molecular_tau3_direction(
    basis: &[ShellBasis],
    eta: &[f64],
    active: &[bool],
    d_eta: &[f64],
) -> Matrix {
    let nshell = basis.len();
    let mut dtau = Matrix::zeros(nshell, nshell);
    for i in 0..nshell {
        if !active[i] {
            continue;
        }
        for j in i..nshell {
            if !active[j] || (d_eta[i] == 0.0 && d_eta[j] == 0.0) {
                continue;
            }
            let (ei, ej) = (eta[i], eta[j]);
            let sum = ei + ej;
            if sum <= 1.0e-12 {
                continue;
            }
            let h = 2.0 * ei * ej / sum;
            let dh =
                2.0 * ej * ej / (sum * sum) * d_eta[i] + 2.0 * ei * ei / (sum * sum) * d_eta[j];
            let dt_dh = if basis[i].atom_index == basis[j].atom_index {
                -2.0 * TAU3_ONSITE_COEFF * h
            } else {
                let r = shell_distance(&basis[i], &basis[j]);
                if r <= 1.0e-12 {
                    continue;
                }
                let u = r / h;
                let x = TAU3_OFFSITE_DECAY * u;
                let exp_term = (-x).exp();
                let dt_du = TAU3_OFFSITE_PREF * exp_term * (1.0 - 2.0 * x + 0.5 * x * x);
                dt_du * (-u / h)
            };
            let value = dt_dh * dh;
            dtau[(i, j)] = value;
            if i != j {
                dtau[(j, i)] = value;
            }
        }
    }
    dtau
}

/// `∂E/∂η_s` for EVERY shell at once, from the adjoints `A_γ = ∂E/∂γ₂` and
/// `A_τ = ∂E/∂τ₃` a streamed gradient traced (design §12 (NN-xTB performance)).
///
/// The per-slot legs above build one `nshell × nshell` direction matrix per
/// shifted slot and hand it to the production energy routine — `O(n_slots ·
/// nshell²)`. With the adjoints in hand the same derivative is one pass:
/// `∂E/∂η_s = Σ_ij A_ij ∂K_ij/∂η_s` for both kernels, where the entries of
/// `∂K/∂η_s` are exactly the ones [`molecular_gamma2_direction`] and
/// [`molecular_tau3_direction`] write for a unit `d_eta` on shell `s` (same
/// activity screen, same distance and hardness guards, the diagonal of γ₂
/// with coefficient one). A mirrored kernel entry `(i, j)`, `i ≠ j`, is read
/// through both adjoint entries `A_ij + A_ji`, because the adjoints are not
/// symmetric (the first-order offsite leg's is not).
///
/// Molecular only: the periodic image walk has its own direction builders,
/// and the contracted route refuses a cell before it gets here.
pub(crate) fn charge_hardness_adjoint(
    basis: &[ShellBasis],
    eta: &[f64],
    active: &[bool],
    gexp: f64,
    gamma2_adjoint: Option<&Matrix>,
    tau3_adjoint: Option<&Matrix>,
) -> Result<Vec<f64>> {
    let nshell = basis.len();
    if eta.len() != nshell || active.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "NN hardness adjoint".to_string(),
            expected: format!("{nshell} shells"),
            actual: format!(
                "{} hardnesses and {} activity flags",
                eta.len(),
                active.len()
            ),
        });
    }
    for (name, adjoint) in [("γ₂", gamma2_adjoint), ("τ₃", tau3_adjoint)] {
        if let Some(adjoint) = adjoint
            && (adjoint.nrows() != nshell || adjoint.ncols() != nshell)
        {
            return Err(GxtbError::DimensionMismatch {
                context: format!("NN hardness adjoint: the {name} adjoint"),
                expected: format!("{nshell}x{nshell}"),
                actual: format!("{}x{}", adjoint.nrows(), adjoint.ncols()),
            });
        }
    }
    let mut gradient = vec![0.0; nshell];
    if let Some(adjoint) = gamma2_adjoint {
        for i in 0..nshell {
            if !active[i] {
                continue;
            }
            gradient[i] += adjoint[(i, i)];
            for j in (i + 1)..nshell {
                if !active[j] {
                    continue;
                }
                let r = shell_distance(&basis[i], &basis[j]);
                let weight = adjoint[(i, j)] + adjoint[(j, i)];
                gradient[i] +=
                    weight * gxtb_effective_coulomb_gamma_deriv_eta_i(r, eta[i], eta[j], gexp);
                gradient[j] +=
                    weight * gxtb_effective_coulomb_gamma_deriv_eta_i(r, eta[j], eta[i], gexp);
            }
        }
    }
    if let Some(adjoint) = tau3_adjoint {
        for i in 0..nshell {
            if !active[i] {
                continue;
            }
            for j in i..nshell {
                if !active[j] {
                    continue;
                }
                let (ei, ej) = (eta[i], eta[j]);
                let sum = ei + ej;
                if sum <= 1.0e-12 {
                    continue;
                }
                let h = 2.0 * ei * ej / sum;
                let dh_dei = 2.0 * ej * ej / (sum * sum);
                let dh_dej = 2.0 * ei * ei / (sum * sum);
                let dt_dh = if basis[i].atom_index == basis[j].atom_index {
                    -2.0 * TAU3_ONSITE_COEFF * h
                } else {
                    let r = shell_distance(&basis[i], &basis[j]);
                    if r <= 1.0e-12 {
                        continue;
                    }
                    let u = r / h;
                    let x = TAU3_OFFSITE_DECAY * u;
                    let exp_term = (-x).exp();
                    let dt_du = TAU3_OFFSITE_PREF * exp_term * (1.0 - 2.0 * x + 0.5 * x * x);
                    dt_du * (-u / h)
                };
                if i == j {
                    // One shell, both hardness slots of the pair: `d_eta[i]`
                    // enters `dh` through both coefficients.
                    gradient[i] += adjoint[(i, i)] * dt_dh * (dh_dei + dh_dej);
                } else {
                    let weight = adjoint[(i, j)] + adjoint[(j, i)];
                    gradient[i] += weight * dt_dh * dh_dei;
                    gradient[j] += weight * dt_dh * dh_dej;
                }
            }
        }
    }
    Ok(gradient)
}

/// The MFX exchange γ leg of `hubbard` and the BOCORR κ leg of `fock_cscale`.
fn exchange_kernel_legs(
    context: &KernelContext<'_, '_>,
    legs: &mut KernelParameterLegs,
) -> Result<()> {
    let &KernelContext {
        view,
        molecule,
        state,
        basis,
        atoms: nat,
        exchange_scale,
        hubbard_values,
        ..
    } = context;
    let Some(adjoints) = exchange_kernel_adjoints(state, basis)? else {
        return Ok(());
    };
    legs.certification.exchange = adjoints.energy;
    legs.certification.exchange_available = true;

    // --- ∂E_x/∂U^x_s, one O(nshell²) pass over the shell pairs --------------
    let nshell = basis.len();
    let exchange = view.exchange_globals()?;
    let (alpha, omega, c_diag, k0, k1) = (
        exchange.alpha,
        exchange.omega,
        exchange.mfx_scalar_1,
        exchange.mfx_scalar_2,
        exchange.literal_4,
    );
    let hardness = mfx_shell_hardness(view, basis)?;
    let offdiag: Result<Vec<f64>> = basis
        .iter()
        .map(|shell| view.offdiagonal_exchange_scaling(shell.angular_momentum))
        .collect();
    let offdiag = offdiag?;
    let avg_exp: Result<Vec<f64>> = basis
        .iter()
        .map(|shell| view.exchange_averaging_exponent(shell.atomic_number, shell.shell0))
        .collect();
    let avg_exp = avg_exp?;
    let zero_onsite = crate::diagnostics::flag("DIAG_MFX_ZERO_ONSITE");

    let mut d_energy_d_hardness = vec![0.0; nshell];
    for i in 0..nshell {
        // γ[i,i] = α·c_diag·U^x_i.
        d_energy_d_hardness[i] += adjoints.gamma[(i, i)] * alpha * c_diag;
        for j in (i + 1)..nshell {
            let xi = avg_exp[i].max(avg_exp[j]);
            let w = mfx_shell_weight(hardness[i], hardness[j], offdiag[i], offdiag[j], xi);
            let root = (offdiag[i] * offdiag[j]).sqrt();
            let dw_di = avg_mfx_hardness_deriv_first(hardness[i], hardness[j], xi) * root;
            let dw_dj = avg_mfx_hardness_deriv_first(hardness[j], hardness[i], xi) * root;
            let dgamma_dw = if basis[i].atom_index == basis[j].atom_index {
                if zero_onsite { 0.0 } else { alpha }
            } else {
                let r0 = view.mfx_hubbard_exp_reference_distance(
                    basis[i].atomic_number,
                    basis[j].atomic_number,
                )?;
                // PERIODIC: the production pair kernel is the SOFTMIN image
                // blend `γ̄ = Σ_T w_T γ(d_T)` (periodic/THEORY.md §7). The
                // softmin weights depend on the DISTANCES only, never on the
                // exchange hardness, so `∂γ̄/∂w = Σ_T w_T ∂γ(d_T)/∂w` — the
                // same blend applied to the production `∂γ/∂w`. Evaluated
                // through the production blender itself, so the weights here
                // and in the value cannot differ; a molecule takes its
                // `None` branch and reduces bit-exactly to the plain kernel.
                let home = [
                    basis[i].center[0] - basis[j].center[0],
                    basis[i].center[1] - basis[j].center[1],
                    basis[i].center[2] - basis[j].center[2],
                ];
                crate::integrals::softmin_pair_kernel_value(
                    molecule
                        .cell()
                        .map(|cell| (cell.vectors(), cell.reciprocal())),
                    home,
                    crate::integrals::exchange_softmin_tau_sq(),
                    |r| mfx_offsite_gamma_deriv_w(r, w, r0, alpha, omega, k0, k1),
                )?
            };
            // γ is symmetric and the production derivative family writes BOTH
            // (i,j) and (j,i), so the adjoint contraction picks up both.
            let pair_adjoint = adjoints.gamma[(i, j)] + adjoints.gamma[(j, i)];
            d_energy_d_hardness[i] += pair_adjoint * dgamma_dw * dw_di;
            d_energy_d_hardness[j] += pair_adjoint * dgamma_dw * dw_dj;
        }
    }
    // `U^x_s = U_A · ps_fock_shell_hubbard(Z_A, l)` — exactly proportional, so
    // `∂U^x_s/∂U_A = U^x_s/U_A`. `DIAG_MFX_U_DIRECT` drops the `U_A` factor
    // outright (the exchange hardness becomes the bare shell table), which
    // makes the derivative a STRUCTURAL zero, not a small one.
    let u_direct = crate::diagnostics::flag("DIAG_MFX_U_DIRECT");
    if !u_direct {
        for (index, shell) in basis.iter().enumerate() {
            let atom = shell.atom_index;
            let u = hubbard_values[atom];
            if u == 0.0 {
                continue;
            }
            legs.hubbard_exchange[atom] +=
                exchange_scale * d_energy_d_hardness[index] * (hardness[index] / u);
        }
    }

    // --- ∂E_x/∂c_A through the BOCORR pair prefactor ------------------------
    if adjoints.bocorr.nrows() == nat {
        let damping = view.exchange_globals()?.literal_5;
        for i in 0..nat {
            let zi = molecule.atoms()[i].atomic_number;
            let radius_i = view.fock_crad(zi)?;
            for j in (i + 1)..nat {
                let zj = molecule.atoms()[j].atomic_number;
                let radius_j = view.fock_crad(zj)?;
                let r0 = crate::formula::gbocorr_pair_radius(radius_i, radius_j);
                let reference = view.fock_vdw_pair_reference_distance(zi, zj)?;
                let displacement = molecule.displacement(i, j);
                // κ = ½·coeff·erfc(x) is LINEAR in `coeff = ½(c_i + c_j)`, so
                // `∂κ/∂coeff` is the kernel evaluated at `coeff = 1` — exact,
                // and finite even where `c_i + c_j = 0` makes the value zero
                // and a proportional form 0/0. Under a cell the production κ
                // is the SAME softmin image blend the MFX γ takes, and its
                // weights are hardness- and coefficient-independent, so the
                // blend commutes with `∂/∂coeff` exactly.
                let dkappa_dcoeff = crate::integrals::softmin_pair_kernel_value(
                    molecule
                        .cell()
                        .map(|cell| (cell.vectors(), cell.reciprocal())),
                    displacement,
                    crate::integrals::exchange_softmin_tau_sq(),
                    |r| crate::formula::gbocorr_kernel(r, r0, reference, 1.0, damping),
                )?;
                let pair_adjoint = adjoints.bocorr[(i, j)] + adjoints.bocorr[(j, i)];
                let contribution = exchange_scale * pair_adjoint * dkappa_dcoeff * 0.5;
                legs.fock_cscale_bocorr[i] += contribution;
                legs.fock_cscale_bocorr[j] += contribution;
            }
        }
    }
    Ok(())
}

/// The per-shell MFX exchange hardness, mirroring `build_mfx_gamma`'s own
/// `hardness` vector INCLUDING its zero fallback and its diagnostic scales, so
/// the derivative is taken at the hardness the SCF actually used.
fn mfx_shell_hardness(view: &GxtbParameterView<'_>, basis: &[ShellBasis]) -> Result<Vec<f64>> {
    let u_scale: f64 = crate::diagnostics::env_parse_or("DIAG_MFX_U_SCALE", 1.0);
    basis
        .iter()
        .map(|shell| {
            let mut value = view.shell_hardness_exchange_for_atom(
                shell.atomic_number,
                shell.shell0,
                shell.atom_index,
            )?;
            if value <= 1.0e-10 {
                value = view.hubbard_parameter_for_atom(shell.atomic_number, shell.atom_index)?;
            }
            let mut scale = u_scale;
            if shell.atomic_number == 92
                && shell.angular_momentum == 3
                && let Some(factor) = crate::diagnostics::env_value("DIAG_MFX_UF_HARDNESS")
                    .and_then(|v| v.parse::<f64>().ok())
            {
                scale *= factor;
            }
            Ok(value * scale)
        })
        .collect()
}

/// The exchange kernel adjoints `∂E_x/∂γ_MFX` (shell space) and `∂E_x/∂κ`
/// (atom space), plus the reassembled exchange energy.
struct ExchangeKernelAdjoints {
    gamma: Matrix,
    bocorr: Matrix,
    energy: f64,
}

/// Re-run the production unified-exchange adjoint on the converged state.
///
/// This is the SAME `kfock_unified_with_adjoint` call the assembly makes, on
/// the same seven state objects (`ElectronicState::unified_exchange_inputs`),
/// reduced to shell/atom space by the same representative-AO map. The
/// reassembled energy is returned so the gate can check it against the
/// assembly's `energy.fock_mfx`.
///
/// The SPLIT (non-unified) exchange route is REFUSED by name rather than
/// answered: its adjoint lives in AO space with a different `mfx_overlap`, and
/// a frozen-density parameter derivative assembled from the wrong one would be
/// a plausible wrong number.
fn exchange_kernel_adjoints(
    state: &GeneratedScfState,
    basis: &[ShellBasis],
) -> Result<Option<ExchangeKernelAdjoints>> {
    let electronic = &state.electronic_state;
    let Some(inputs) = electronic.unified_exchange_inputs() else {
        if electronic.mfx_gamma.is_some() {
            return Err(GxtbError::InvalidInput(
                "the NN exchange-kernel adjoint needs the UNIFIED exchange route: this state \
                 carries an MFX gamma but not the full (density, overlap, gamma, bocorr, \
                 lambda, ao_shell, h0_shells) set, so it took the split MFX/BOCORR/OFX \
                 assembly whose adjoints live in a different (AO) space. design §11 (analytic NN parameter adjoints) covers \
                 the unified route; the split route's ∂E/∂Δp stays on nn::adjoint's exact \
                 full-SCF difference"
                    .to_string(),
            ));
        }
        return Ok(None);
    };
    let nshell = inputs.h0_shells.len();
    if nshell != basis.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "NN exchange adjoint: state shells vs rebuilt basis".to_string(),
            expected: format!("{} shells", basis.len()),
            actual: format!("{nshell} shells"),
        });
    }
    let shell_atoms: Vec<usize> = inputs.h0_shells.iter().map(|shell| shell.atom).collect();
    let ao_atom: Vec<usize> = inputs
        .ao_shell
        .iter()
        .map(|&shell| {
            shell_atoms.get(shell).copied().ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "AO references shell {shell}, but only {} shells are available",
                    shell_atoms.len()
                ))
            })
        })
        .collect::<Result<_>>()?;
    let shell_rep = representative_per_shell(inputs.ao_shell, nshell)?;
    let atom_rep = representative_per_shell(
        &ao_atom,
        shell_atoms.iter().copied().max().map_or(0, |a| a + 1),
    )?;
    let g_shell = reduce_by_representatives(inputs.gamma, &shell_rep)?;
    let k_atom = reduce_by_representatives(inputs.bocorr, &atom_rep)?;
    let shell_lambda = reduce_by_representatives(inputs.lambda, &shell_rep)?;
    let mut shell_ao_count = vec![0usize; nshell];
    for &shell in inputs.ao_shell {
        shell_ao_count[shell] += 1;
    }
    let mut ri = vec![0.0; nshell];
    for (shell, slot) in ri.iter_mut().enumerate() {
        let lang = (shell_ao_count[shell].saturating_sub(1) / 2) as f64;
        *slot = shell_lambda[(shell, shell)] / (2.0 * (2.0 * lang + 1.0));
    }

    let run = |density: &Matrix| {
        kfock_unified_with_adjoint(
            density,
            inputs.overlap,
            &g_shell,
            &k_atom,
            &shell_lambda,
            &ri,
            inputs.ao_shell,
            &ao_atom,
        )
    };

    // The assembly's own open-shell branch: `E = 2(E_α + E_β)` and the
    // adjoints scale with it.
    if let (Some(alpha_density), Some(beta_density)) = (
        electronic.alpha_density.as_ref(),
        electronic.beta_density.as_ref(),
    ) {
        let alpha = run(alpha_density)?;
        let beta = run(beta_density)?;
        let mut gamma = alpha.gamma_adjoint.scaled(2.0);
        gamma.add_scaled_assign(&beta.gamma_adjoint, 2.0)?;
        let mut bocorr = alpha.bocorr_adjoint.scaled(2.0);
        bocorr.add_scaled_assign(&beta.bocorr_adjoint, 2.0)?;
        return Ok(Some(ExchangeKernelAdjoints {
            gamma,
            bocorr,
            energy: 2.0 * (alpha.energy + beta.energy),
        }));
    }
    let unified = run(inputs.density)?;
    Ok(Some(ExchangeKernelAdjoints {
        gamma: unified.gamma_adjoint,
        bocorr: unified.bocorr_adjoint,
        energy: unified.energy,
    }))
}

/// The first AO of every shell (or atom).
///
/// A local copy of `calculator::gradient_response::representative_ao_per_shell`
/// — that module is private to `calculator`, and the map is "the first AO whose
/// owner is this index", which has exactly one correct answer.
fn representative_per_shell(owner: &[usize], count: usize) -> Result<Vec<usize>> {
    let mut rep = vec![usize::MAX; count];
    for (ao, &shell) in owner.iter().enumerate() {
        if shell >= count {
            return Err(GxtbError::InvalidInput(format!(
                "AO {ao} references owner {shell}, but only {count} are available"
            )));
        }
        if rep[shell] == usize::MAX {
            rep[shell] = ao;
        }
    }
    for (shell, &ao) in rep.iter().enumerate() {
        if ao == usize::MAX {
            return Err(GxtbError::InvalidInput(format!(
                "owner {shell} has no representative AO"
            )));
        }
    }
    Ok(rep)
}

fn reduce_by_representatives(matrix: &Matrix, rep: &[usize]) -> Result<Matrix> {
    let mut out = Matrix::zeros(rep.len(), rep.len());
    for i in 0..rep.len() {
        for j in 0..rep.len() {
            let (row, col) = (rep[i], rep[j]);
            if row >= matrix.nrows() || col >= matrix.ncols() {
                return Err(GxtbError::DimensionMismatch {
                    context: "NN exchange adjoint: representative reduction".to_string(),
                    expected: format!("matrix covering AO indices {row}, {col}"),
                    actual: format!("{}x{} matrix", matrix.nrows(), matrix.ncols()),
                });
            }
            out[(i, j)] = matrix[(row, col)];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
