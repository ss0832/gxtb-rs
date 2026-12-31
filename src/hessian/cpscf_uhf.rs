// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! **UCPHF** (unrestricted coupled-perturbed SCF) foundation -- Phase B of the
//! relaxed analytic Hessian.
//!
//! The open-shell density response is ONE COUPLED linear system in the per-spin
//! occ-virt amplitudes `(U^alpha, U^beta)`:
//!
//! ```text
//!   (D^s + K^s[dP(U^alpha), dP(U^beta)]) = -R^s,   s in {alpha, beta}
//! ```
//!
//! The kernel couples the spins: the CHARGE-family potentials respond to the
//! TOTAL density `d(P_alpha + P_beta)`, the SPIN potential (`W_spin`) to the
//! magnetization `d(P_alpha - P_beta)`, and the unified exchange acts PER SPIN
//! (production: `2 K[dP_sigma]` per the assembly.rs per-spin unified build).
//! Rather than assembling those channels by hand, [`SpinFockKernelAction`]
//! central-differences the PRODUCTION per-spin Fock builder
//! ([`unrestricted_spin_g_focks`], the exact mirror of
//! `build_generated_unrestricted_focks_impl` minus the density-independent
//! `h_core`) at `(P_alpha + h dP_alpha, P_beta + h dP_beta)` -- the coupling is
//! then exact by construction, the same FD-kernel strategy the closed-shell
//! pipeline uses.
//!
//! [`frozen_density_spin_focks_at`] is the per-spin frozen-density Fock oracle
//! (the UHF sibling of [`super::cpscf::frozen_density_fock_at`]): the FULL SCF
//! spin Focks at the geometry of a generated state with the densities FROZEN at
//! external `(p_alpha, p_beta)`, via the exact `h_core = F^s_conv - G^s[conv]`
//! extraction (h_core is spin-free; the alpha/beta extractions agreeing is a
//! tested consistency gate). On a RESTRICTED state it falls back to
//! `(P/2, P/2)` + the restricted Fock -- exact, because the unified exchange is
//! quadratic-homogeneous in the density, so `F^s(P/2, P/2) = F_restricted(P)`.
//!
//! [`UcphfSystem`] carries the two per-spin propagators (`f = 1` occupations,
//! [`OccVirtResponsePropagator::from_converged_spin`]) and solves the coupled
//! system by conjugate gradients in the combined f-weighted inner product
//! `<X,Y> = sum_s <X^s, Y^s>_f` (the coupled operator is self-adjoint there for
//! the same Maxwell reason as the closed shell; gated by a test).
//!
//! Strictly additive: no production path is touched.

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedSccPotential, GeneratedScfState};
use crate::matrix::Matrix;

use super::cpscf::{CPSCF_KERNEL_FD_STEP, OccVirtResponsePropagator};

/// A pair of same-shape AO/MO matrices, one per spin channel.
#[derive(Clone, Debug)]
pub(crate) struct SpinPair {
    pub alpha: Matrix,
    pub beta: Matrix,
}

impl SpinPair {
    #[cfg(test)]
    fn zeros_like(reference: &SpinPair) -> SpinPair {
        SpinPair {
            alpha: Matrix::zeros(reference.alpha.nrows(), reference.alpha.ncols()),
            beta: Matrix::zeros(reference.beta.nrows(), reference.beta.ncols()),
        }
    }

    #[cfg(test)]
    fn add_scaled_assign(&mut self, other: &SpinPair, scale: f64) -> Result<()> {
        self.alpha.add_scaled_assign(&other.alpha, scale)?;
        self.beta.add_scaled_assign(&other.beta, scale)
    }

    pub fn scaled(&self, scale: f64) -> SpinPair {
        SpinPair {
            alpha: self.alpha.scaled(scale),
            beta: self.beta.scaled(scale),
        }
    }
}

/// The density-dependent part `G^s[P_alpha, P_beta]` of the PRODUCTION
/// unrestricted SCF spin Focks (`F^s = h_core + G^s`), mirroring
/// `build_generated_unrestricted_focks_impl` exactly (default path: no DIAG
/// scale levers), minus the spin-free `h_core`:
///
/// - the nonlinear SCC breakdown at the TOTAL density with the SCC variables
///   re-derived from that density (charges/dipoles/quadrupoles -- the charge,
///   AES, ACP, repulsion/D4-charge channels, including the total-density
///   unified exchange the breakdown carries),
/// - the per-spin unified exchange swap `-K[P_tot] + 2 K[P_sigma]` and the
///   lambda-response swap `-resp[P_tot] + 2 (resp[P_alpha] + resp[P_beta])`,
/// - the spin polarization Fock from the raw `(P_alpha, P_beta)` magnetization.
pub(crate) fn unrestricted_spin_g_focks(
    potential: &mut GeneratedSccPotential,
    alpha_density: &Matrix,
    beta_density: &Matrix,
) -> Result<(Matrix, Matrix)> {
    let mut total_density = alpha_density.clone();
    total_density.add_assign(beta_density)?;
    let variables = potential.scc_variables_from_density(&total_density)?;
    let breakdown = potential.nonlinear_energy_and_fock_inner_with_variables(
        &total_density,
        &variables,
        false,
    )?;
    let mut alpha_fock = breakdown.fock.clone();
    let mut beta_fock = breakdown.fock;
    if let (Some(total_exchange), Some(alpha_exchange), Some(beta_exchange)) = (
        potential.unified_exchange_components(&total_density, &variables.shell_charges)?,
        potential.unified_exchange_components(alpha_density, &variables.shell_charges)?,
        potential.unified_exchange_components(beta_density, &variables.shell_charges)?,
    ) {
        alpha_fock.add_scaled_assign(&total_exchange.direct_fock, -1.0)?;
        beta_fock.add_scaled_assign(&total_exchange.direct_fock, -1.0)?;
        alpha_fock.add_scaled_assign(&alpha_exchange.direct_fock, 2.0)?;
        beta_fock.add_scaled_assign(&beta_exchange.direct_fock, 2.0)?;
        let mut common_lambda_response = alpha_exchange.lambda_response_fock.clone();
        common_lambda_response.add_assign(&beta_exchange.lambda_response_fock)?;
        alpha_fock.add_scaled_assign(&total_exchange.lambda_response_fock, -1.0)?;
        beta_fock.add_scaled_assign(&total_exchange.lambda_response_fock, -1.0)?;
        alpha_fock.add_scaled_assign(&common_lambda_response, 2.0)?;
        beta_fock.add_scaled_assign(&common_lambda_response, 2.0)?;
    }
    if let Some((_spin_energy, spin_alpha_fock, spin_beta_fock, _magnetization)) =
        potential.spin_energy_and_fock(alpha_density, beta_density)?
    {
        alpha_fock.add_assign(&spin_alpha_fock)?;
        beta_fock.add_assign(&spin_beta_fock)?;
    }
    if potential.density_head.is_some() {
        let magnetization = potential.shell_magnetization(alpha_density, beta_density)?;
        if let Some((_, alpha, beta)) =
            potential.density_head_spin_fock(&variables.shell_charges, &magnetization)?
        {
            alpha_fock.add_assign(&alpha)?;
            beta_fock.add_assign(&beta)?;
        }
    }
    alpha_fock.symmetrize();
    beta_fock.symmetrize();
    Ok((alpha_fock, beta_fock))
}

/// The converged per-spin densities and Focks of a generated state. For an
/// UNRESTRICTED state these are the stored alpha/beta fields; for a RESTRICTED
/// state the exact spin split `(P/2, P/2)` with `F^s = F_restricted` (exact by
/// the quadratic homogeneity of the unified exchange -- see the module docs).
#[cfg_attr(not(test), allow(dead_code))] // FD gate reference (production spin F_R is analytic)
fn converged_spin_state(generated: &GeneratedScfState) -> Result<(Matrix, Matrix, Matrix, Matrix)> {
    let state = &generated.electronic_state;
    let missing = |what: &str| GxtbError::InvalidInput(format!("spin Fock oracle: missing {what}"));
    match (
        state.alpha_density.as_ref(),
        state.beta_density.as_ref(),
        state.alpha_fock.as_ref(),
        state.beta_fock.as_ref(),
    ) {
        (Some(pa), Some(pb), Some(fa), Some(fb)) => {
            Ok((pa.clone(), pb.clone(), fa.clone(), fb.clone()))
        }
        _ => {
            let density = state
                .density
                .as_ref()
                .ok_or_else(|| missing("converged density"))?;
            let fock = state
                .fock
                .as_ref()
                .ok_or_else(|| missing("converged Fock"))?;
            let half = density.scaled(0.5);
            Ok((half.clone(), half, fock.clone(), fock.clone()))
        }
    }
}

/// **Frozen-density per-spin Fock oracle** (Phase B sibling of
/// [`super::cpscf::frozen_density_fock_at`]): the FULL SCF spin Focks at the
/// geometry of `generated` with the densities FROZEN at external
/// `(p_alpha, p_beta)`:
///
/// ```text
///   F^s(p0, R') = h_core(R') + G^s_{R'}[p0_alpha, p0_beta],
///   h_core(R')  = F^s_conv(R') - G^s_{R'}[conv]      (per spin, spin-free)
/// ```
///
/// A central difference of this over displaced geometries gives the per-spin
/// explicit Fock geometry derivatives `F_R,a^s = dF^s/dR_a|_P` -- the UCPHF RHS
/// ingredient. Takes `&mut` for the potential's lazy caches only.
#[cfg_attr(not(test), allow(dead_code))] // FD gate reference (production spin F_R is analytic)
pub(crate) fn frozen_density_spin_focks_at(
    generated: &mut GeneratedScfState,
    p_alpha: &Matrix,
    p_beta: &Matrix,
) -> Result<(Matrix, Matrix)> {
    let (pa_conv, pb_conv, fa_conv, fb_conv) = converged_spin_state(generated)?;
    let (ga_conv, gb_conv) =
        unrestricted_spin_g_focks(&mut generated.scc_potential, &pa_conv, &pb_conv)?;
    let (ga, gb) = unrestricted_spin_g_focks(&mut generated.scc_potential, p_alpha, p_beta)?;
    let mut alpha = fa_conv;
    alpha.add_scaled_assign(&ga_conv, -1.0)?;
    alpha.add_assign(&ga)?;
    let mut beta = fb_conv;
    beta.add_scaled_assign(&gb_conv, -1.0)?;
    beta.add_assign(&gb)?;
    Ok((alpha, beta))
}

/// FULLY-ANALYTIC coupled UCPHF kernel action `(K^alpha, K^beta) .
/// (dP_alpha, dP_beta)` -- the closed-form replacement for the density-space
/// FD [`SpinFockKernelAction`] (which stays as the test reference). Mirrors
/// the production per-spin Fock assembly ([`unrestricted_spin_g_focks`]):
///
/// 1. every spin-free channel at the TOTAL density perturbation
///    `dP_tot = dP_alpha + dP_beta` via the closed-shell analytic kernel with
///    the exchange sector EXCLUDED (the breakdown's total-density exchange
///    cancels exactly against the production `-K_uni[P_tot]` swap);
/// 2. the per-spin unified exchange swap by EXACT algebraic identities on
///    `unified_exchange_components` (no FD): the direct Fock is LINEAR in its
///    density slot and AFFINE in the shell charges (`q` from `P_tot`), so
///    `d(2 direct[P_s, q]) = 2 direct(dP_s, q) + 2 [direct(P_s, q + dq_tot) -
///    direct(P_s, q)]`; the lambda-response Fock is a QUADRATIC form in its
///    density slot, so its response is the polarization identity
///    `resp(P_s + dP_s) - resp(P_s) - resp(dP_s)` (+ the same affine charge
///    slot), and the SUM over spins is added to BOTH spin Focks (times 2),
///    exactly like production;
/// 3. the spin polarization channel `W_spin` on `d(P_alpha - P_beta)`
///    ([`super::cpscf_kernel_misc::spin_polarization_kernel`], `+` alpha /
///    `-` beta).
///
/// Periodic (Γ point) states need nothing extra: (1) is the periodic
/// closed-shell kernel, and (2) calls the production per-spin exchange builder
/// on the potential's own (softmin-blended) kernels.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ucphf_analytic_kernel_apply(
    state: &crate::calculator::ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &crate::integrals::GeneratedScfOptions,
    base_alpha: &Matrix,
    base_beta: &Matrix,
    delta_alpha: &Matrix,
    delta_beta: &Matrix,
) -> Result<(Matrix, Matrix)> {
    let mut delta_total = delta_alpha.clone();
    delta_total.add_assign(delta_beta)?;

    // (1) spin-free channels at dP_tot, exchange excluded.
    let mut options_no_exchange = options.clone();
    options_no_exchange.include_ofx = false;
    let common = super::cpscf::cpscf_analytic_kernel_apply(
        state,
        potential,
        &options_no_exchange,
        &delta_total,
    )?;

    // Re-borrow immutably for the exchange + spin channels.
    let potential = &*potential;
    ucphf_exchange_and_spin_channels(
        potential,
        options,
        base_alpha,
        base_beta,
        delta_alpha,
        delta_beta,
        &delta_total,
        common,
        None,
    )
}

/// The state-constant inputs of the per-spin exchange swap: the Mulliken
/// shell charges of the converged total density and, per spin, the
/// components at the converged spin density `components(P_σ, q_base)` — the
/// `c_base` of every application, built once.
struct SpinExchangeBase {
    q_base: Vec<f64>,
    c_base: [crate::integrals::GeneratedUnifiedExchangeComponents; 2],
}

impl SpinExchangeBase {
    /// Built by exactly the calls [`ucphf_exchange_and_spin_channels`] makes
    /// on every application (`base_total = P_α + P_β`, its Mulliken shell
    /// charges, one components call per spin).
    fn build(
        potential: &GeneratedSccPotential,
        base_alpha: &Matrix,
        base_beta: &Matrix,
    ) -> Result<Self> {
        let mut base_total = base_alpha.clone();
        base_total.add_assign(base_beta)?;
        let q_base = crate::scf::mulliken_shell_charges(
            &potential.reference_shell_populations,
            &base_total,
            &potential.overlap,
            &potential.ao_shell,
        )?;
        let component = |p: &Matrix| -> Result<_> {
            potential
                .unified_exchange_components(p, &q_base)?
                .ok_or_else(missing_unified_components)
        };
        let c_base = [component(base_alpha)?, component(base_beta)?];
        Ok(Self { q_base, c_base })
    }
}

fn missing_unified_components() -> GxtbError {
    GxtbError::InvalidInput("unified exchange components missing on the OFX-on path".to_string())
}

/// Channels (2) and (3) of [`ucphf_analytic_kernel_apply`] on top of the
/// spin-free part `common` — the one body the plain entry and
/// [`PreparedUcphfKernel`] share. `prepared` supplies the state-constant
/// exchange inputs ([`SpinExchangeBase`]); `None` builds them here, by the
/// same calls, so the two routes add the same operands in the same order.
#[allow(clippy::too_many_arguments)]
fn ucphf_exchange_and_spin_channels(
    potential: &GeneratedSccPotential,
    options: &crate::integrals::GeneratedScfOptions,
    base_alpha: &Matrix,
    base_beta: &Matrix,
    delta_alpha: &Matrix,
    delta_beta: &Matrix,
    delta_total: &Matrix,
    common: Matrix,
    prepared: Option<&SpinExchangeBase>,
) -> Result<(Matrix, Matrix)> {
    let mut alpha = common.clone();
    let mut beta = common;

    // (2) per-spin unified exchange swap.
    if options.include_ofx {
        use super::cpscf_kernel_exchange::{polarization_scale, unit_direction};
        let scale = polarization_scale(delta_alpha.max_abs().max(delta_beta.max_abs()));
        let alpha_unit = unit_direction(delta_alpha, scale);
        let beta_unit = unit_direction(delta_beta, scale);
        let total_unit = unit_direction(delta_total, scale);
        let overlap = &potential.overlap;
        let ao_shell = &potential.ao_shell;
        let reference_shell_populations = &potential.reference_shell_populations;
        let nshell = reference_shell_populations.len();
        let computed_q;
        let q_base: &[f64] = match prepared {
            Some(prepared) => &prepared.q_base,
            None => {
                let mut base_total = base_alpha.clone();
                base_total.add_assign(base_beta)?;
                computed_q = crate::scf::mulliken_shell_charges(
                    reference_shell_populations,
                    &base_total,
                    overlap,
                    ao_shell,
                )?;
                &computed_q
            }
        };
        let dq_total = super::cpscf_kernel_exchange::shell_charge_response(
            overlap,
            ao_shell,
            nshell,
            &total_unit,
        )?;
        let q_plus: Vec<f64> = q_base.iter().zip(&dq_total).map(|(q, d)| q + d).collect();
        let components = |p: &Matrix, q: &[f64]| -> Result<_> {
            potential
                .unified_exchange_components(p, q)?
                .ok_or_else(missing_unified_components)
        };
        let n = alpha.nrows();
        let mut shared_response = Matrix::zeros(n, n);
        for (spin, (base_p, delta_p, fock)) in [
            (base_alpha, alpha_unit.as_ref(), &mut alpha),
            (base_beta, beta_unit.as_ref(), &mut beta),
        ]
        .into_iter()
        .enumerate()
        {
            let c_delta = components(delta_p, q_base)?;
            let computed_base;
            let c_base = match prepared {
                Some(prepared) => &prepared.c_base[spin],
                None => {
                    computed_base = components(base_p, q_base)?;
                    &computed_base
                }
            };
            let c_qplus = components(base_p, &q_plus)?;
            let mut p_pol = base_p.clone();
            p_pol.add_assign(delta_p)?;
            let c_pol = components(&p_pol, q_base)?;
            // direct: linear density slot + affine charge slot.
            let mut direct = c_qplus.direct_fock;
            direct.add_scaled_assign(&c_base.direct_fock, -1.0)?;
            direct.add_assign(&c_delta.direct_fock)?;
            fock.add_scaled_assign(&direct.scaled(2.0), scale)?;
            // lambda response: quadratic polarization + affine charge slot,
            // accumulated into the SHARED (both-spins) block.
            shared_response.add_assign(&c_pol.lambda_response_fock)?;
            shared_response.add_scaled_assign(&c_base.lambda_response_fock, -2.0)?;
            shared_response.add_scaled_assign(&c_delta.lambda_response_fock, -1.0)?;
            shared_response.add_assign(&c_qplus.lambda_response_fock)?;
        }
        let shared_response = shared_response.scaled(2.0);
        alpha.add_scaled_assign(&shared_response, scale)?;
        beta.add_scaled_assign(&shared_response, scale)?;
    }

    // (3) spin polarization channel.
    if let Some(coupling) = potential.spin_coupling.as_ref() {
        let nshell = potential.reference_shell_populations.len();
        let mut delta_spin = delta_alpha.clone();
        delta_spin.add_scaled_assign(delta_beta, -1.0)?;
        let spin = super::cpscf_kernel_misc::spin_polarization_kernel(
            coupling,
            &potential.overlap,
            &potential.ao_shell,
            nshell,
            &delta_spin,
        )?;
        alpha.add_assign(&spin)?;
        beta.add_scaled_assign(&spin, -1.0)?;
    }

    // (4) the NN density correction: `common` carries `∂v/∂q · δq`; the
    // charge-spin and spin-spin blocks are added here.
    if potential.density_head.is_some() {
        let total = |a: &Matrix, b: &Matrix, sign: f64| -> Result<Matrix> {
            let mut sum = a.clone();
            sum.add_scaled_assign(b, sign)?;
            Ok(sum)
        };
        let base_total = total(base_alpha, base_beta, 1.0)?;
        let base_spin = total(base_alpha, base_beta, -1.0)?;
        let delta_spin = total(delta_alpha, delta_beta, -1.0)?;
        let action = |charge: Option<&Matrix>, spin: Option<&Matrix>| {
            super::cpscf_kernel_misc::density_head_kernel(
                potential,
                &base_total,
                Some(&base_spin),
                charge,
                spin,
            )
        };
        if let (Some((from_spin, spin)), Some((_, from_charge))) =
            (action(None, Some(&delta_spin))?, action(Some(delta_total), None)?)
        {
            for (fock, sign) in [(&mut alpha, 1.0), (&mut beta, -1.0)] {
                fock.add_assign(&from_spin)?;
                fock.add_scaled_assign(&spin, sign)?;
                fock.add_scaled_assign(&from_charge, sign)?;
            }
        }
    }

    alpha.symmetrize();
    beta.symmetrize();
    Ok((alpha, beta))
}

/// The coupled UCPHF kernel ([`ucphf_analytic_kernel_apply`]) prepared ONCE
/// per converged open-shell state for many applications: the AES moment
/// cache is built, the spin-free options are fixed, and the exchange swap's
/// state-constant inputs are computed ([`SpinExchangeBase`]); [`Self::apply`]
/// reads everything through shared references, so several threads can apply
/// it at once.
///
/// Every application is the same pair of matrices, bit for bit, as
/// [`ucphf_analytic_kernel_apply`] at the same base densities: the spin-free
/// part is [`super::cpscf::cpscf_analytic_kernel_apply_prepared`] (the
/// plain entry's AES sector is the prepared one after its cache check), and
/// channels (2) and (3) are the shared [`ucphf_exchange_and_spin_channels`]
/// with two of the eight components builds per application read from the
/// preparation.
pub(crate) struct PreparedUcphfKernel<'a> {
    state: &'a crate::calculator::ElectronicState,
    potential: &'a GeneratedSccPotential,
    options: &'a crate::integrals::GeneratedScfOptions,
    options_no_exchange: crate::integrals::GeneratedScfOptions,
    base_alpha: &'a Matrix,
    base_beta: &'a Matrix,
    exchange: Option<SpinExchangeBase>,
}

impl<'a> PreparedUcphfKernel<'a> {
    /// Prepare the coupled kernel at the base densities `(P_α, P_β)`.
    ///
    /// # Errors
    /// The AES cache build; on the unified exchange path, a missing
    /// components set (the error the first application would raise).
    pub(crate) fn new(
        state: &'a crate::calculator::ElectronicState,
        potential: &'a mut GeneratedSccPotential,
        options: &'a crate::integrals::GeneratedScfOptions,
        base_alpha: &'a Matrix,
        base_beta: &'a Matrix,
    ) -> Result<Self> {
        super::cpscf::prepare_cpscf_analytic_kernel(potential, options)?;
        Self::from_prepared(state, potential, options, base_alpha, base_beta)
    }

    /// Construct the coupled kernel after preparing the shared AES cache.
    pub(crate) fn from_prepared(
        state: &'a crate::calculator::ElectronicState,
        potential: &'a GeneratedSccPotential,
        options: &'a crate::integrals::GeneratedScfOptions,
        base_alpha: &'a Matrix,
        base_beta: &'a Matrix,
    ) -> Result<Self> {
        let mut options_no_exchange = options.clone();
        options_no_exchange.include_ofx = false;
        let exchange = if options.include_ofx {
            Some(SpinExchangeBase::build(potential, base_alpha, base_beta)?)
        } else {
            None
        };
        Ok(Self {
            state,
            potential,
            options,
            options_no_exchange,
            base_alpha,
            base_beta,
            exchange,
        })
    }

    /// `(K^α, K^β)[dP_α, dP_β]`: [`ucphf_analytic_kernel_apply`] on the
    /// prepared state.
    ///
    /// # Errors
    /// As [`ucphf_analytic_kernel_apply`].
    pub(crate) fn apply(
        &self,
        delta_alpha: &Matrix,
        delta_beta: &Matrix,
    ) -> Result<(Matrix, Matrix)> {
        let mut delta_total = delta_alpha.clone();
        delta_total.add_assign(delta_beta)?;
        let common = super::cpscf::cpscf_analytic_kernel_apply_prepared(
            self.state,
            self.potential,
            &self.options_no_exchange,
            &delta_total,
        )?;
        ucphf_exchange_and_spin_channels(
            self.potential,
            self.options,
            self.base_alpha,
            self.base_beta,
            delta_alpha,
            delta_beta,
            &delta_total,
            common,
            self.exchange.as_ref(),
        )
    }
}

/// [`ucphf_analytic_kernel_apply`] with the family selector of
/// [`super::cpscf::KernelSectors`]: `PairLocalOnly` is the coupled kernel
/// WITHOUT the per-spin unified-exchange swap — the charge, AES, ALPB and D4
/// channels on the total direction plus the spin-polarization channel on the
/// difference, i.e. every family whose whole `B` dependence is the Mulliken
/// phase (theory §33.5.2 item 2, `K^{pl,σ}`). `All` is the production kernel,
/// bit-identical to the plain entry.
///
/// # Errors
/// As [`ucphf_analytic_kernel_apply`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn ucphf_analytic_kernel_apply_sectors(
    state: &crate::calculator::ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &crate::integrals::GeneratedScfOptions,
    base_alpha: &Matrix,
    base_beta: &Matrix,
    delta_alpha: &Matrix,
    delta_beta: &Matrix,
    sectors: super::cpscf::KernelSectors,
) -> Result<(Matrix, Matrix)> {
    if sectors.includes_exchange() {
        return ucphf_analytic_kernel_apply(
            state,
            potential,
            options,
            base_alpha,
            base_beta,
            delta_alpha,
            delta_beta,
        );
    }
    let mut pair_local = options.clone();
    pair_local.include_ofx = false;
    ucphf_analytic_kernel_apply(
        state,
        potential,
        &pair_local,
        base_alpha,
        base_beta,
        delta_alpha,
        delta_beta,
    )
}

/// Matrix-free COUPLED UCPHF kernel action: for symmetric per-spin density
/// perturbations `(dP_alpha, dP_beta)`,
///
/// ```text
///   (K^alpha, K^beta) = d(F^alpha, F^beta)/d(P_alpha, P_beta) . (dP_alpha, dP_beta)
/// ```
///
/// realized as a central finite difference of the production per-spin Fock
/// functional [`unrestricted_spin_g_focks`] (`h_core` cancels in the
/// difference). This automatically carries the exact spin coupling: total-
/// density charge channels, per-spin exchange, and the `W_spin` magnetization
/// channel.
#[cfg_attr(not(test), allow(dead_code))] // density-space FD test reference (production uses the analytic kernel)
pub(crate) struct SpinFockKernelAction<'a> {
    potential: &'a mut GeneratedSccPotential,
    /// Finite-difference step in density units.
    pub epsilon: f64,
}

#[cfg_attr(not(test), allow(dead_code))] // density-space FD test reference (production uses the analytic kernel)
impl<'a> SpinFockKernelAction<'a> {
    pub fn new(potential: &'a mut GeneratedSccPotential) -> Self {
        Self {
            potential,
            epsilon: CPSCF_KERNEL_FD_STEP,
        }
    }

    /// Apply the coupled kernel at base densities `(base_alpha, base_beta)`.
    pub fn apply(
        &mut self,
        base_alpha: &Matrix,
        base_beta: &Matrix,
        delta_alpha: &Matrix,
        delta_beta: &Matrix,
    ) -> Result<(Matrix, Matrix)> {
        let epsilon = self.epsilon;
        let displaced = |sign: f64| -> Result<(Matrix, Matrix)> {
            let mut pa = base_alpha.clone();
            pa.add_scaled_assign(delta_alpha, sign * epsilon)?;
            pa.symmetrize();
            let mut pb = base_beta.clone();
            pb.add_scaled_assign(delta_beta, sign * epsilon)?;
            pb.symmetrize();
            Ok((pa, pb))
        };
        let (pa_plus, pb_plus) = displaced(1.0)?;
        let (pa_minus, pb_minus) = displaced(-1.0)?;
        let (ga_plus, gb_plus) = unrestricted_spin_g_focks(self.potential, &pa_plus, &pb_plus)?;
        let (ga_minus, gb_minus) = unrestricted_spin_g_focks(self.potential, &pa_minus, &pb_minus)?;
        let scale = 1.0 / (2.0 * epsilon);
        let mut alpha = ga_plus.sub(&ga_minus)?.scaled(scale);
        alpha.symmetrize();
        let mut beta = gb_plus.sub(&gb_minus)?.scaled(scale);
        beta.symmetrize();
        Ok((alpha, beta))
    }
}

/// The coupled UCPHF system: one per-spin occ-virt propagator each (built with
/// `f = 1` occupations from the converged spin Focks + the shared overlap).
pub(crate) struct UcphfSystem {
    pub alpha: OccVirtResponsePropagator,
    pub beta: OccVirtResponsePropagator,
}

impl UcphfSystem {
    /// Build from the converged spin Focks, the shared overlap, and the per-spin
    /// electron counts (`f = 1` occupation per occupied spin orbital).
    pub fn from_converged(
        alpha_fock: &Matrix,
        beta_fock: &Matrix,
        overlap: &Matrix,
        alpha_electrons: usize,
        beta_electrons: usize,
    ) -> Result<Self> {
        Ok(Self {
            alpha: OccVirtResponsePropagator::from_converged_spin(
                alpha_fock,
                overlap,
                alpha_electrons,
            )?,
            beta: OccVirtResponsePropagator::from_converged_spin(
                beta_fock,
                overlap,
                beta_electrons,
            )?,
        })
    }

    /// Combined f-weighted inner product `sum_s <X^s, Y^s>_f` (f = 1), the
    /// metric in which the coupled operator is self-adjoint. Test-only since
    /// The unified response solver (the signed-occupation metric of `crate::response::solver` is the
    /// production metric; this one is its bit-identity reference).
    #[cfg(test)]
    pub fn inner_product(&self, x: &SpinPair, y: &SpinPair) -> f64 {
        self.alpha.inner_product_f(&x.alpha, &y.alpha) + self.beta.inner_product_f(&x.beta, &y.beta)
    }

    /// The coupled AO density perturbation `(dP_alpha(U), dP_beta(U))` of an
    /// amplitude pair.
    pub fn amplitudes_to_ao_densities(&self, amplitudes: &SpinPair) -> Result<SpinPair> {
        Ok(SpinPair {
            alpha: self.alpha.amplitudes_to_ao_density(&amplitudes.alpha)?,
            beta: self.beta.amplitudes_to_ao_density(&amplitudes.beta)?,
        })
    }

    /// Apply the coupled UCPHF operator `A = D + K_U`:
    /// `(A U)^s_ai = (eps^s_a - eps^s_i) U^s_ai + [C^sT K^s[dP(U)] C^s]_ai`.
    /// Test-only since the unified response solver (see [`Self::solve`]).
    #[cfg(test)]
    pub fn operator_apply<F>(&self, kernel: &mut F, amplitudes: &SpinPair) -> Result<SpinPair>
    where
        F: FnMut(&Matrix, &Matrix) -> Result<(Matrix, Matrix)>,
    {
        let densities = self.amplitudes_to_ao_densities(amplitudes)?;
        let (kernel_alpha, kernel_beta) = kernel(&densities.alpha, &densities.beta)?;
        let per_spin = |propagator: &OccVirtResponsePropagator,
                        u: &Matrix,
                        kernel_ao: &Matrix|
         -> Result<Matrix> {
            let kernel_mo = propagator.fock_to_mo(kernel_ao)?;
            let norb = propagator.num_orbitals();
            let mut out = Matrix::zeros(norb, norb);
            for &i in propagator.occupied() {
                for &a in propagator.virtuals() {
                    let gap = propagator.orbital_energies[a] - propagator.orbital_energies[i];
                    out[(a, i)] = gap * u[(a, i)] + kernel_mo[(a, i)];
                }
            }
            Ok(out)
        };
        Ok(SpinPair {
            alpha: per_spin(&self.alpha, &amplitudes.alpha, &kernel_alpha)?,
            beta: per_spin(&self.beta, &amplitudes.beta, &kernel_beta)?,
        })
    }

    /// Per-spin geometry RHS from a PRE-ASSEMBLED "known Fock"
    /// `F^s_known = F_R,a^s + K^s[P_a^{S,alpha}, P_a^{S,beta}]` (the caller
    /// applies the coupled kernel to the metric densities once and reuses it
    /// for the metric `W` piece):
    ///
    /// ```text
    ///   R^{a,s}_ai = [C^sT F^s_known C^s]_ai - eps_i^s [C^sT S_a C^s]_ai
    /// ```
    pub fn geometry_rhs_from_fock_known(
        &self,
        fock_known_alpha: &Matrix,
        fock_known_beta: &Matrix,
        overlap_derivative: &Matrix,
    ) -> Result<SpinPair> {
        let per_spin =
            |propagator: &OccVirtResponsePropagator, fock_known: &Matrix| -> Result<Matrix> {
                let f_mo = propagator.fock_to_mo(fock_known)?;
                let s_mo = propagator.fock_to_mo(overlap_derivative)?;
                let norb = propagator.num_orbitals();
                let mut rhs = Matrix::zeros(norb, norb);
                for &i in propagator.occupied() {
                    let eps_i = propagator.orbital_energies[i];
                    for &a in propagator.virtuals() {
                        rhs[(a, i)] = f_mo[(a, i)] - eps_i * s_mo[(a, i)];
                    }
                }
                Ok(rhs)
            };
        Ok(SpinPair {
            alpha: per_spin(&self.alpha, fock_known_alpha)?,
            beta: per_spin(&self.beta, fock_known_beta)?,
        })
    }

    /// Solve the coupled system `(D + K_U) U = b` by conjugate gradients in the
    /// combined f-weighted inner product. Returns `(U, relative_residual)`.
    ///
    /// **Retired to `#[cfg(test)]` in the unified response solver (design §2.2).** The production
    /// solve is `crate::response::solver::solve` on
    /// `ResponseSystem::molecular_unrestricted` (identity preconditioner, so
    /// the loop is this one operation for operation); the solver's tests
    /// assert `U_generic == U_legacy` bitwise on the CH3 radical. This body
    /// stays VERBATIM as that reference and must not be edited.
    #[cfg(test)]
    pub fn solve<F>(
        &self,
        kernel: &mut F,
        rhs: &SpinPair,
        max_iterations: usize,
        tolerance: f64,
    ) -> Result<(SpinPair, f64)>
    where
        F: FnMut(&Matrix, &Matrix) -> Result<(Matrix, Matrix)>,
    {
        let mut u = SpinPair::zeros_like(rhs);
        let mut r = rhs.clone();
        let mut p = r.clone();
        let mut rs_old = self.inner_product(&r, &r);
        let b_norm = self.inner_product(rhs, rhs).sqrt().max(1.0e-300);
        let mut relative = rs_old.sqrt() / b_norm;
        // Same divergence guard as `solve_cphf` (see the comment there): a
        // non-SPD configuration makes CG diverge, not stall, and a NaN
        // residual would pass every downstream `> tol` check silently. The
        // factor is the shared `cpscf::DIVERGENCE_FACTOR` (design §2.2 config).
        use super::cpscf::DIVERGENCE_FACTOR;
        for _ in 0..max_iterations {
            if !relative.is_finite() {
                return Err(GxtbError::InvalidInput(
                    "UCPHF CG produced a non-finite residual; the coupled response \
                     operator is broken in this configuration — refusing to return \
                     amplitudes"
                        .to_string(),
                ));
            }
            if relative > DIVERGENCE_FACTOR {
                return Err(GxtbError::InvalidInput(format!(
                    "UCPHF CG diverged (relative residual {relative:.3e}); the coupled \
                     response operator is not SPD here — refusing to return amplitudes"
                )));
            }
            if relative < tolerance {
                break;
            }
            let ap = self.operator_apply(kernel, &p)?;
            let denom = self.inner_product(&p, &ap);
            if denom.abs() < 1.0e-300 {
                break;
            }
            let alpha = rs_old / denom;
            u.add_scaled_assign(&p, alpha)?;
            r.add_scaled_assign(&ap, -alpha)?;
            let rs_new = self.inner_product(&r, &r);
            relative = rs_new.sqrt() / b_norm;
            let beta = rs_new / rs_old;
            let mut p_new = r.clone();
            p_new.add_scaled_assign(&p, beta)?;
            p = p_new;
            rs_old = rs_new;
        }
        if !relative.is_finite() {
            return Err(GxtbError::InvalidInput(
                "UCPHF CG ended with a non-finite residual; refusing to return amplitudes"
                    .to_string(),
            ));
        }
        Ok((u, relative))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    /// Slightly distorted planar CH3 radical (bohr), doublet -- off any symmetry
    /// stationary point so every response block is exercised.
    fn ch3() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                atom(6, [0.02, -0.01, 0.06]),
                atom(1, [2.05, 0.11, -0.04]),
                atom(1, [-1.00, 1.76, 0.02]),
                atom(1, [-1.06, -1.73, -0.01]),
            ],
            0,
            2,
        )
        .expect("CH3 radical")
    }

    fn ch3_displaced(coordinate: usize, delta: f64) -> Molecule {
        let mut atoms = ch3().atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += delta;
        Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("displaced CH3")
    }

    fn calculator() -> GxtbCalculator {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        GxtbCalculator::new(parameters)
    }

    fn tight_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        options
    }

    fn max_abs_diff(a: &Matrix, b: &Matrix) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                worst = worst.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        worst
    }

    /// Deterministic symmetric trial perturbation.
    fn trial_perturbation(n: usize, seed: usize) -> Matrix {
        let mut delta = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let v = (((i * 7 + j * 13 + seed) % 17) as f64 - 8.0) * 1.0e-2;
                delta[(i, j)] = v;
                delta[(j, i)] = v;
            }
        }
        delta
    }

    /// Deterministic per-spin occ-virt amplitudes.
    fn synthetic_amplitudes(prop: &OccVirtResponsePropagator, seed: usize) -> Matrix {
        let norb = prop.num_orbitals();
        let mut u = Matrix::zeros(norb, norb);
        for (k, &i) in prop.occupied().iter().enumerate() {
            for (l, &a) in prop.virtuals().iter().enumerate() {
                u[(a, i)] = 1.0e-3 * (((k * 3 + l * 5 + seed) % 7) as f64 - 3.0);
            }
        }
        u
    }

    /// ANALYTIC coupled UCPHF kernel vs the density-space FD
    /// [`SpinFockKernelAction`] reference on CH3 (different alpha/beta trial
    /// perturbations so every coupling channel -- total-density charge, per-
    /// spin exchange swap, shared lambda response, W_spin -- is exercised).
    #[test]
    fn ucphf_analytic_kernel_matches_fd_action() {
        let calc = calculator();
        let options = tight_options();
        let mut generated = calc
            .generate_scf_state(&ch3(), options.clone())
            .expect("CH3 scf state");
        let pa = generated
            .electronic_state
            .alpha_density
            .as_ref()
            .unwrap()
            .clone();
        let pb = generated
            .electronic_state
            .beta_density
            .as_ref()
            .unwrap()
            .clone();
        let n = pa.nrows();
        let da = trial_perturbation(n, 3);
        let db = trial_perturbation(n, 11);

        let state_snapshot = generated.electronic_state.clone();
        let (analytic_alpha, analytic_beta) = ucphf_analytic_kernel_apply(
            &state_snapshot,
            &mut generated.scc_potential,
            &options,
            &pa,
            &pb,
            &da,
            &db,
        )
        .expect("analytic coupled kernel");

        for scale in [1e-10, 1e-12, 1e-25] {
            let (small_alpha, small_beta) = ucphf_analytic_kernel_apply(
                &state_snapshot,
                &mut generated.scc_potential,
                &options,
                &pa,
                &pb,
                &da.scaled(scale),
                &db.scaled(scale),
            )
            .unwrap();
            for (small, expected) in [(small_alpha, &analytic_alpha), (small_beta, &analytic_beta)]
            {
                let relative =
                    max_abs_diff(&small.scaled(1.0 / scale), expected) / expected.max_abs();
                println!("UHF analytic kernel at {scale:.1e}, relative error {relative:.3e}");
                assert!(relative < 1e-11);
            }
        }

        let mut action = SpinFockKernelAction::new(&mut generated.scc_potential);
        let (fd_alpha, fd_beta) = action.apply(&pa, &pb, &da, &db).expect("FD kernel");

        let diff_alpha = max_abs_diff(&analytic_alpha, &fd_alpha);
        let diff_beta = max_abs_diff(&analytic_beta, &fd_beta);
        eprintln!("UCPHF ANALYTIC KERNEL vs FD: alpha {diff_alpha:.3e}, beta {diff_beta:.3e}");
        assert!(
            fd_alpha.rms() > 1.0e-8 && fd_beta.rms() > 1.0e-8,
            "FD kernel vacuously zero"
        );
        assert!(
            diff_alpha < 5.0e-6 && diff_beta < 5.0e-6,
            "coupled kernel mismatch: {diff_alpha:.3e} / {diff_beta:.3e}"
        );
    }

    /// BIT-IDENTITY gate of [`PreparedUcphfKernel`]: every application is the
    /// pair [`ucphf_analytic_kernel_apply`] returns, `to_bits` entry for entry,
    /// on CH3 (the exchange swap, the shared λ response and `W_spin` all
    /// active) for several perturbation pairs, including the zero direction
    /// and a spin-symmetric one. The plain entry runs on a FRESH potential so
    /// the prepared one cannot be reading a cache the plain one filled.
    #[test]
    fn prepared_ucphf_kernel_is_the_plain_kernel_bit_for_bit() {
        let calc = calculator();
        let options = tight_options();
        let generated = calc
            .generate_scf_state(&ch3(), options.clone())
            .expect("CH3 scf state");
        let state = generated.electronic_state.clone();
        let pa = state.alpha_density.clone().expect("alpha density");
        let pb = state.beta_density.clone().expect("beta density");
        let n = pa.nrows();
        let pairs = [
            (trial_perturbation(n, 3), trial_perturbation(n, 11)),
            (trial_perturbation(n, 5), trial_perturbation(n, 5)),
            (Matrix::zeros(n, n), trial_perturbation(n, 2)),
        ];
        let mut plain_potential = generated.scc_potential.clone();
        let mut prepared_potential = generated.scc_potential.clone();
        let prepared =
            PreparedUcphfKernel::new(&state, &mut prepared_potential, &options, &pa, &pb)
                .expect("prepared kernel");
        let mut compared = 0usize;
        for (da, db) in &pairs {
            let (plain_alpha, plain_beta) = ucphf_analytic_kernel_apply(
                &state,
                &mut plain_potential,
                &options,
                &pa,
                &pb,
                da,
                db,
            )
            .expect("plain kernel");
            let (alpha, beta) = prepared.apply(da, db).expect("prepared application");
            for (label, plain, fast) in [
                ("alpha", &plain_alpha, &alpha),
                ("beta", &plain_beta, &beta),
            ] {
                for (x, y) in plain.data().iter().zip(fast.data().iter()) {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{label}: the prepared UCPHF kernel differs from the plain one ({x:e} vs {y:e})"
                    );
                    compared += 1;
                }
            }
            assert!(
                plain_alpha.rms() > 0.0 || plain_beta.rms() > 0.0,
                "vacuous kernel"
            );
        }
        assert_eq!(compared, 6 * n * n);
    }

    /// ANALYTIC per-spin `F_R,a^s` vs the frozen-density spin Fock oracle FD
    /// -- the UHF extension of the fully-analytic closed-shell `F_R`. The
    /// analytic assembly swaps the total-density unified exchange for
    /// `2 K_direct[P_s]` + the shared `2 (resp_alpha + resp_beta)` and adds
    /// the linear-in-m spin polarization channel; everything else is the
    /// closed-shell term list at the total density.
    #[test]
    fn analytic_spin_fock_geometry_matches_oracle_fd() {
        let calc = calculator();
        let molecule = ch3();
        let options = tight_options();
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("CH3 scf state");
        let state = &generated.electronic_state;
        let pa = state.alpha_density.as_ref().unwrap().clone();
        let pb = state.beta_density.as_ref().unwrap().clone();
        let h = 1.0e-3;
        let mut worst = 0.0_f64;
        // C_z (strong response), H1_x (off-axis), H2_y (third block).
        for &coordinate in &[2usize, 3, 7] {
            let (analytic_alpha, analytic_beta) =
                crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives(
                    &calc, &molecule, &options, &generated, &pa, &pb, coordinate,
                )
                .expect("analytic spin F_R");
            let mut gen_plus = calc
                .generate_scf_state(&ch3_displaced(coordinate, h), options.clone())
                .expect("displaced + state");
            let mut gen_minus = calc
                .generate_scf_state(&ch3_displaced(coordinate, -h), options.clone())
                .expect("displaced - state");
            let (fa_plus, fb_plus) =
                frozen_density_spin_focks_at(&mut gen_plus, &pa, &pb).expect("F+ oracle");
            let (fa_minus, fb_minus) =
                frozen_density_spin_focks_at(&mut gen_minus, &pa, &pb).expect("F- oracle");
            let mut fd_alpha = fa_plus.sub(&fa_minus).unwrap().scaled(1.0 / (2.0 * h));
            fd_alpha.symmetrize();
            let mut fd_beta = fb_plus.sub(&fb_minus).unwrap().scaled(1.0 / (2.0 * h));
            fd_beta.symmetrize();
            let diff_alpha = max_abs_diff(&analytic_alpha, &fd_alpha);
            let diff_beta = max_abs_diff(&analytic_beta, &fd_beta);
            eprintln!(
                "UHF ANALYTIC F_R coord {coordinate}: alpha {diff_alpha:.3e}, beta {diff_beta:.3e}"
            );
            worst = worst.max(diff_alpha).max(diff_beta);
        }
        eprintln!("UHF analytic spin F_R vs oracle FD: {worst:.3e}");
        assert!(worst < 5.0e-7, "per-spin F_R mismatch {worst:.3e}");
    }

    /// Validation gate 1 -- the per-spin frozen Fock oracle:
    /// (a) the spin-free `h_core` extracted from the ALPHA Fock must equal the
    ///     one extracted from the BETA Fock (the real consistency content of the
    ///     `F^s = h_core + G^s` split);
    /// (b) the oracle at the CONVERGED densities must reproduce the stored spin
    ///     Focks (wiring identity).
    #[test]
    fn uhf_frozen_spin_fock_oracle_consistent_at_reference() {
        let calc = calculator();
        let molecule = ch3();
        let mut generated = calc
            .generate_scf_state(&molecule, tight_options())
            .expect("CH3 scf state");
        let state = &generated.electronic_state;
        let pa = state.alpha_density.as_ref().expect("alpha density").clone();
        let pb = state.beta_density.as_ref().expect("beta density").clone();
        let fa = state.alpha_fock.as_ref().expect("alpha fock").clone();
        let fb = state.beta_fock.as_ref().expect("beta fock").clone();

        let (ga, gb) =
            unrestricted_spin_g_focks(&mut generated.scc_potential, &pa, &pb).expect("G focks");
        let mut h_core_alpha = fa.clone();
        h_core_alpha.add_scaled_assign(&ga, -1.0).unwrap();
        let mut h_core_beta = fb.clone();
        h_core_beta.add_scaled_assign(&gb, -1.0).unwrap();
        let h_core_diff = max_abs_diff(&h_core_alpha, &h_core_beta);
        eprintln!(
            "UHF ORACLE: max|h_core(alpha-extract) - h_core(beta-extract)| = {h_core_diff:.3e}"
        );
        assert!(
            h_core_diff < 1.0e-9,
            "spin-free h_core extraction inconsistent between spins: {h_core_diff:.3e}"
        );

        let (fa_oracle, fb_oracle) =
            frozen_density_spin_focks_at(&mut generated, &pa, &pb).expect("oracle Focks");
        let da = max_abs_diff(&fa_oracle, &fa);
        let db = max_abs_diff(&fb_oracle, &fb);
        eprintln!("UHF ORACLE: |F_oracle - F_state| alpha = {da:.3e}, beta = {db:.3e}");
        assert!(
            da < 1.0e-11 && db < 1.0e-11,
            "oracle wiring identity broken"
        );
    }

    /// Validation gate 2 -- the coupled FD kernel: `K(0) = 0`, linearity
    /// `K(2 dP) = 2 K(dP)`, and self-adjointness of the coupled operator
    /// `A = D + K_U` in the combined f-metric (the CG prerequisite).
    #[test]
    fn uhf_kernel_linearity_and_self_adjointness() {
        let calc = calculator();
        let molecule = ch3();
        let mut generated = calc
            .generate_scf_state(&molecule, tight_options())
            .expect("CH3 scf state");
        let state = &generated.electronic_state;
        let pa = state.alpha_density.as_ref().unwrap().clone();
        let pb = state.beta_density.as_ref().unwrap().clone();
        let fa = state.alpha_fock.as_ref().unwrap().clone();
        let fb = state.beta_fock.as_ref().unwrap().clone();
        let overlap = state.overlap.as_ref().unwrap().clone();
        let na = state.alpha_electron_count.expect("alpha electrons");
        let nb = state.beta_electron_count.expect("beta electrons");
        let n = pa.nrows();

        let mut action = SpinFockKernelAction::new(&mut generated.scc_potential);

        // K(0, 0) == 0.
        let zero = Matrix::zeros(n, n);
        let (ka0, kb0) = action.apply(&pa, &pb, &zero, &zero).expect("K.0");
        assert!(
            ka0.rms() < 1.0e-12 && kb0.rms() < 1.0e-12,
            "K.0 should vanish: alpha rms {:.3e}, beta rms {:.3e}",
            ka0.rms(),
            kb0.rms()
        );

        // Linearity (to FD truncation): K(2 dP) == 2 K(dP), with DIFFERENT
        // alpha/beta perturbations so the spin coupling is exercised.
        let da = trial_perturbation(n, 3);
        let db = trial_perturbation(n, 11);
        let (ka, kb) = action.apply(&pa, &pb, &da, &db).expect("K.dP");
        let (ka2, kb2) = action
            .apply(&pa, &pb, &da.scaled(2.0), &db.scaled(2.0))
            .expect("K.2dP");
        let lin_a = max_abs_diff(&ka2, &ka.scaled(2.0));
        let lin_b = max_abs_diff(&kb2, &kb.scaled(2.0));
        eprintln!("UHF KERNEL: linearity residual alpha = {lin_a:.3e}, beta = {lin_b:.3e}");
        assert!(
            lin_a < 1.0e-6 && lin_b < 1.0e-6,
            "coupled kernel not linear: {lin_a:.3e} / {lin_b:.3e}"
        );
        assert!(
            ka.rms() > 1.0e-8 && kb.rms() > 1.0e-8,
            "kernel action vacuously zero"
        );

        // Self-adjointness of A = D + K_U in the combined f-metric.
        let system = UcphfSystem::from_converged(&fa, &fb, &overlap, na, nb).expect("system");
        let x = SpinPair {
            alpha: synthetic_amplitudes(&system.alpha, 1),
            beta: synthetic_amplitudes(&system.beta, 4),
        };
        let y = SpinPair {
            alpha: synthetic_amplitudes(&system.alpha, 5),
            beta: synthetic_amplitudes(&system.beta, 2),
        };
        let mut kernel = |dpa: &Matrix, dpb: &Matrix| action.apply(&pa, &pb, dpa, dpb);
        let ax = system.operator_apply(&mut kernel, &x).expect("A x");
        let ay = system.operator_apply(&mut kernel, &y).expect("A y");
        let lhs = system.inner_product(&x, &ay);
        let rhs = system.inner_product(&ax, &y);
        eprintln!("UHF KERNEL: <x,Ay> = {lhs:.9e}, <Ax,y> = {rhs:.9e}");
        assert!(
            (lhs - rhs).abs() < 1.0e-6 * (1.0 + lhs.abs()),
            "coupled UCPHF operator not self-adjoint: {lhs:.6e} vs {rhs:.6e}"
        );
    }

    /// Validation gate 3 (DECISIVE): the coupled UCPHF per-spin density response
    /// `P_a^s = dP(U^{a,s}) + P_a^{S,s}` must match the central FD of the
    /// CONVERGED per-spin densities from full re-SCF at displaced geometries.
    #[test]
    fn ucphf_density_response_matches_converged_spin_density_fd() {
        let calc = calculator();
        let options = tight_options();
        let mut generated = calc
            .generate_scf_state(&ch3(), options.clone())
            .expect("CH3 scf state");
        let state = &generated.electronic_state;
        let pa = state.alpha_density.as_ref().unwrap().clone();
        let pb = state.beta_density.as_ref().unwrap().clone();
        let fa = state.alpha_fock.as_ref().unwrap().clone();
        let fb = state.beta_fock.as_ref().unwrap().clone();
        let overlap = state.overlap.as_ref().unwrap().clone();
        let overlap_derivatives = state.overlap_derivatives.as_ref().unwrap().clone();
        let na = state.alpha_electron_count.expect("alpha electrons");
        let nb = state.beta_electron_count.expect("beta electrons");
        let system = UcphfSystem::from_converged(&fa, &fb, &overlap, na, nb).expect("system");
        let h = 1.0e-3;

        // C_z (strong response) and H1_x (off-axis).
        for &coordinate in &[2usize, 3] {
            let mut gen_plus = calc
                .generate_scf_state(&ch3_displaced(coordinate, h), options.clone())
                .expect("displaced + state");
            let mut gen_minus = calc
                .generate_scf_state(&ch3_displaced(coordinate, -h), options.clone())
                .expect("displaced - state");

            // Per-spin F_R,a by the frozen-density spin Fock oracle.
            let (fa_plus, fb_plus) =
                frozen_density_spin_focks_at(&mut gen_plus, &pa, &pb).expect("F+ oracle");
            let (fa_minus, fb_minus) =
                frozen_density_spin_focks_at(&mut gen_minus, &pa, &pb).expect("F- oracle");
            let mut f_r_alpha = fa_plus.sub(&fa_minus).unwrap().scaled(1.0 / (2.0 * h));
            f_r_alpha.symmetrize();
            let mut f_r_beta = fb_plus.sub(&fb_minus).unwrap().scaled(1.0 / (2.0 * h));
            f_r_beta.symmetrize();

            // Ground truth: FD of the converged per-spin densities.
            let dpa_fd = gen_plus
                .electronic_state
                .alpha_density
                .as_ref()
                .unwrap()
                .sub(gen_minus.electronic_state.alpha_density.as_ref().unwrap())
                .unwrap()
                .scaled(1.0 / (2.0 * h));
            let dpb_fd = gen_plus
                .electronic_state
                .beta_density
                .as_ref()
                .unwrap()
                .sub(gen_minus.electronic_state.beta_density.as_ref().unwrap())
                .unwrap()
                .scaled(1.0 / (2.0 * h));

            // UCPHF response.
            let mut action = SpinFockKernelAction::new(&mut generated.scc_potential);
            let mut kernel = |dpa: &Matrix, dpb: &Matrix| action.apply(&pa, &pb, dpa, dpb);
            let s_a = &overlap_derivatives[coordinate];
            let p_s_alpha = system.alpha.metric_density_response(s_a).unwrap();
            let p_s_beta = system.beta.metric_density_response(s_a).unwrap();
            let (k_alpha, k_beta) = kernel(&p_s_alpha, &p_s_beta).expect("K[P^S]");
            let mut fock_known_alpha = f_r_alpha.clone();
            fock_known_alpha.add_assign(&k_alpha).unwrap();
            let mut fock_known_beta = f_r_beta.clone();
            fock_known_beta.add_assign(&k_beta).unwrap();
            let rhs = system
                .geometry_rhs_from_fock_known(&fock_known_alpha, &fock_known_beta, s_a)
                .expect("rhs");
            let neg_rhs = rhs.scaled(-1.0);
            let (u, residual) = system
                .solve(&mut kernel, &neg_rhs, 500, 1.0e-10)
                .expect("UCPHF solve");
            assert!(
                residual < 1.0e-7,
                "UCPHF CG residual {residual:.3e} (coord {coordinate})"
            );
            let du = system.amplitudes_to_ao_densities(&u).expect("dP(U)");
            let mut dpa_cphf = du.alpha;
            dpa_cphf.add_assign(&p_s_alpha).unwrap();
            let mut dpb_cphf = du.beta;
            dpb_cphf.add_assign(&p_s_beta).unwrap();

            let diff_a = max_abs_diff(&dpa_cphf, &dpa_fd);
            let diff_b = max_abs_diff(&dpb_cphf, &dpb_fd);
            let mut max_fd = 0.0_f64;
            for i in 0..dpa_fd.nrows() {
                for j in 0..dpa_fd.ncols() {
                    max_fd = max_fd.max(dpa_fd[(i, j)].abs().max(dpb_fd[(i, j)].abs()));
                }
            }
            eprintln!(
                "UCPHF dP/dR coord {coordinate}: max|dP_cphf - dP_fd| alpha = {diff_a:.3e}, \
                 beta = {diff_b:.3e} (max|dP_fd| = {max_fd:.3e}, cg residual {residual:.3e})"
            );
            assert!(max_fd > 1.0e-3, "dP/dR reference ~zero (vacuous)");
            assert!(
                diff_a < 5.0e-5 && diff_b < 5.0e-5,
                "coord {coordinate}: UCPHF response off: alpha {diff_a:.3e}, beta {diff_b:.3e}"
            );
        }
    }
}
