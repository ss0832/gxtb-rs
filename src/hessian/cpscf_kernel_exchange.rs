// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Exchange pieces of the fully-analytic CPHF kernel `K = dF/dP`.
//!
//! This module extends the second-order Coulomb (`gamma2`) analytic kernel in
//! [`super::cpscf::analytic_second_order_charge_kernel`] to the EXCHANGE Fock:
//! the matrix-Fock exchange (MFX), the onsite-Fock exchange (OFX), the bond-order
//! correction (BOCORR), the diagonal RI self-exchange, and the OFX level-shift
//! (VSH) -- exactly the union of terms folded into the production unified
//! exchange builder
//! [`crate::integrals::GeneratedSccPotential::unified_exchange_components`].
//!
//! ## Why the exact analytic kernel is reachable
//!
//! The production exchange Fock (
//! [`GeneratedSccPotential::unified_exchange_components`]) splits into two Fock
//! pieces that depend on the density `P` through DIFFERENT polynomial orders:
//!
//! 1. the DIRECT Fock `direct(P_dens; q)` -- the `S P S` overlap sandwiches
//!    contracted with the shell/atom exchange kernels (MFX `g_shell`, BOCORR
//!    `k_atom`, OFX `lambda(q)`, RI). It is LINEAR in the density slot `P_dens`
//!    and AFFINE in the shell charges `q` (only the OFX `lambda`/`ri` depend on
//!    `q`, affinely, via `lambda_ij = base_ij (1 - 1/2 (q_i kq_i + q_j kq_j))`).
//! 2. the LEVEL-SHIFT Fock `vsh(P_dens)` (the OFX lambda-response potential) --
//!    the exchange-energy adjoint `dE_exch/dlambda` mapped back to a shell
//!    potential. Because `E_exch` is quadratic in `P`, this adjoint is a PURE
//!    QUADRATIC form in the density slot (no linear or constant part), and it is
//!    INDEPENDENT of `q` (it depends only on the geometry-fixed `base_lambda`
//!    and `kq`).
//!
//! The shell charges are themselves affine in `P`: `q(P) = q_ref - Tr_mask(P S)`,
//! so `dq = q(P + dP) - q(P) = -Tr_mask(dP S)` is exact and linear. The
//! production exchange Fock is the composition
//!
//! ```text
//!   G_exch[P] = direct(P; q(P)) + vsh(P)
//! ```
//!
//! which is a QUADRATIC functional of `P` (a bilinear `direct` plus a pure
//! quadratic `vsh`). By the chain rule the exact kernel action is
//!
//! ```text
//!   K_exch . dP = direct(dP; q(P))                       (direct density channel; linear slot)
//!               + [ direct(P; q(P)+dq) - direct(P; q(P)) ] (OFX charge-response channel; affine slot)
//!               + [ vsh(P+dP) - vsh(P) - vsh(dP) ]        (level-shift channel; 2 B(P,dP) for pure quadratic vsh)
//! ```
//!
//! Every channel is EXACT (no finite difference, no truncation): the first by
//! linearity of `direct` in the density slot, the second by affinity of `direct`
//! in the charge slot (the finite secant IS the derivative), the third by the
//! pure-quadratic identity `d[B(P,P)] . dP = 2 B(P,dP) = B(P+dP)-B(P)-B(dP)`
//! (using `vsh(0) = 0`). No re-run of the SCF.
//!
//! For MFX/BOCORR alone (OFX off) there is no `q`-response and no `vsh`, so the
//! kernel is just the direct density channel `direct(dP)` -- the FIXED-lambda
//! kernel used to validate the MFX pieces in isolation.
//!
//! ## Validation
//!
//! Each `#[cfg(test)]` case builds a STANDALONE closure of only the exchange
//! Fock `G_exch[P]` (from the production exchange builders), feeds it to the
//! shared finite-difference reference
//! [`crate::hessian::cpscf::cpscf_kernel_action_fd`], and compares to the analytic
//! action here. Because `G_exch[P]` is a QUADRATIC functional of `P`, the CENTRAL
//! finite difference is itself exact (the `O(dP^2)` term is even in the step and
//! cancels), so the analytic action matches to round-off across a step sweep.
//!
//! Nothing here mutates or replaces the production energy/gradient path; it is
//! strictly additive and performs no SCF solve.

use crate::error::Result;
use crate::matrix::Matrix;

/// A binary scale for a homogeneous polarization identity. Adding a very
/// small direction to the unperturbed density can otherwise erase it before
/// the affine or quadratic difference is evaluated.
pub(crate) fn polarization_scale(magnitude: f64) -> f64 {
    if magnitude == 0.0 || !magnitude.is_finite() {
        return 1.0;
    }
    let exponent = magnitude.to_bits() & f64::INFINITY.to_bits();
    f64::from_bits(exponent.max(f64::MIN_POSITIVE.to_bits()))
}

/// Borrow a naturally scaled direction and normalize any other by an exact
/// power of two. Subnormal directions use the smallest normal scale.
pub(crate) fn unit_direction(matrix: &Matrix, scale: f64) -> std::borrow::Cow<'_, Matrix> {
    if scale == 1.0 {
        std::borrow::Cow::Borrowed(matrix)
    } else {
        std::borrow::Cow::Owned(matrix.scaled(scale.recip()))
    }
}

/// Restore one or two direction scales without allocating a second matrix.
pub(crate) fn restore_response_scale(mut matrix: Matrix, first: f64, second: f64) -> Matrix {
    let product = first * second;
    if product != 1.0 {
        for value in matrix.data_mut() {
            *value = if product.is_normal() {
                *value * product
            } else {
                (*value * first) * second
            };
        }
    }
    matrix
}

/// The linear Mulliken shell-charge response `dq_sh = -Tr_mask(dP S)` to a
/// density perturbation `delta_density`.
///
/// This is the exact linear part of `q_sh(P) = q_ref - Tr_mask(P S)`: because the
/// reference populations `q_ref` are constant, a zero-reference Mulliken shell
/// charge evaluated on `delta_density` equals `dq_sh` exactly. Reuses the
/// production Mulliken routine so the AO->shell masking matches the SCF verbatim.
pub(crate) fn shell_charge_response(
    overlap: &Matrix,
    ao_shell: &[usize],
    nshell: usize,
    delta_density: &Matrix,
) -> Result<Vec<f64>> {
    let zero_reference = vec![0.0; nshell];
    crate::scf::mulliken_shell_charges(&zero_reference, delta_density, overlap, ao_shell)
}

/// Analytic exchange kernel action `K_exch . delta_P`.
///
/// The exchange Fock is supplied as two separated Fock channels (both realized
/// by [`GeneratedSccPotential::unified_exchange_components`], whose result
/// carries `direct_fock` and `lambda_response_fock` separately):
///
/// - `direct(P_dens, q)`: the MFX/BOCORR/OFX/RI overlap-sandwich Fock. LINEAR in
///   the density slot `P_dens`, AFFINE in the shell charges `q`.
/// - `vsh(P_dens)`: the OFX level-shift (lambda-response) Fock. A PURE QUADRATIC
///   form in the density slot, INDEPENDENT of `q`.
///
/// Given the converged shell charges `q_base = q_sh(P)` at the base density `P`,
/// the exact action (see the module docs) is
///
/// ```text
///   K_exch . dP = direct(dP, q_base)                          (linear density slot)
///               + [ direct(P, q_base + dq) - direct(P, q_base) ]  (affine charge slot)
///               + [ vsh(P + dP) - vsh(P) - vsh(dP) ]           (pure-quadratic slot)
/// ```
///
/// with `dq = shell_charge_response(dP)`. All three channels are exact -- no
/// finite difference and no truncation.
///
/// `include_charge_response = false` drops the OFX charge-response channel (the
/// FIXED-lambda kernel); `vsh` may be `None` for the MFX/BOCORR-only exchange
/// Fock (no OFX level shift), in which case that channel is skipped.
#[allow(clippy::too_many_arguments)]
pub(crate) fn analytic_exchange_kernel_action<D, V>(
    direct: &mut D,
    vsh: Option<&mut V>,
    overlap: &Matrix,
    ao_shell: &[usize],
    nshell: usize,
    base_density: &Matrix,
    base_shell_charges: &[f64],
    delta_density: &Matrix,
    include_charge_response: bool,
) -> Result<Matrix>
where
    D: FnMut(&Matrix, &[f64]) -> Result<Matrix>,
    V: FnMut(&Matrix) -> Result<Matrix>,
{
    analytic_exchange_kernel_action_with_base(
        direct,
        vsh,
        overlap,
        ao_shell,
        nshell,
        base_density,
        base_shell_charges,
        delta_density,
        include_charge_response,
        None,
    )
}

/// The two terms of [`analytic_exchange_kernel_action`] that depend only on
/// the converged state, `direct(P, q_base)` and `vsh(P)`: the SAME matrices
/// the action would compute on every application, computed once by the
/// caller (a prepared kernel applies the action hundreds of times on one
/// state; these two are a third of its exchange-component builds).
pub(crate) struct ExchangeKernelBase {
    /// `direct(P, q_base)`.
    pub(crate) direct: Matrix,
    /// `vsh(P)`.
    pub(crate) vsh: Matrix,
}

/// [`analytic_exchange_kernel_action`] with its two state-constant terms
/// optionally supplied ([`ExchangeKernelBase`]). `None` computes them here,
/// through `direct` and `vsh`, exactly as the plain entry does; `Some` must
/// hold what those two calls return (the caller builds them from the same
/// production components on the same `P` and `q_base`), so the action is the
/// same matrix bit for bit either way — the operations and their order are
/// unchanged, only where the two operands come from.
#[allow(clippy::too_many_arguments)]
pub(crate) fn analytic_exchange_kernel_action_with_base<D, V>(
    direct: &mut D,
    vsh: Option<&mut V>,
    overlap: &Matrix,
    ao_shell: &[usize],
    nshell: usize,
    base_density: &Matrix,
    base_shell_charges: &[f64],
    delta_density: &Matrix,
    include_charge_response: bool,
    base: Option<&ExchangeKernelBase>,
) -> Result<Matrix>
where
    D: FnMut(&Matrix, &[f64]) -> Result<Matrix>,
    V: FnMut(&Matrix) -> Result<Matrix>,
{
    let scale = polarization_scale(delta_density.max_abs());
    let normalized = unit_direction(delta_density, scale);
    let delta_density = normalized.as_ref();
    // (1) Direct density channel: `direct` is linear in the density slot, so
    // direct(dP, q_base) is exactly d/dP[direct(., q)] . dP at fixed q.
    let mut action = direct(delta_density, base_shell_charges)?;

    // (2) OFX charge-response channel: `direct` is affine in q, so the finite
    // secant in the charge slot IS the exact derivative contracted with dq.
    if include_charge_response {
        let dq = shell_charge_response(overlap, ao_shell, nshell, delta_density)?;
        let mut q_plus = base_shell_charges.to_vec();
        for (target, delta) in q_plus.iter_mut().zip(dq.iter()) {
            *target += *delta;
        }
        let fock_plus = direct(base_density, &q_plus)?;
        let computed;
        let fock_base = match base {
            Some(base) => &base.direct,
            None => {
                computed = direct(base_density, base_shell_charges)?;
                &computed
            }
        };
        action.add_assign(&fock_plus)?;
        action.add_scaled_assign(fock_base, -1.0)?;
    }

    // (3) Level-shift channel: `vsh` is a pure quadratic form B(P,P) in the
    // density slot, so d[B(P,P)] . dP = 2 B(P,dP) = vsh(P+dP) - vsh(P) - vsh(dP)
    // (using vsh(0) = 0). Exact, no truncation.
    if let Some(vsh) = vsh {
        let mut p_plus = base_density.clone();
        p_plus.add_assign(delta_density)?;
        let vsh_plus = vsh(&p_plus)?;
        let computed;
        let vsh_base = match base {
            Some(base) => &base.vsh,
            None => {
                computed = vsh(base_density)?;
                &computed
            }
        };
        let vsh_delta = vsh(delta_density)?;
        action.add_assign(&vsh_plus)?;
        action.add_scaled_assign(vsh_base, -1.0)?;
        action.add_scaled_assign(&vsh_delta, -1.0)?;
    }

    action.symmetrize();
    Ok(restore_response_scale(action, scale, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::hessian::cpscf::{CPSCF_KERNEL_FD_STEP, cpscf_kernel_action_fd};
    use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions};
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::scf::mulliken_shell_charges;

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    /// Slightly distorted water (bohr) so no exchange block sits at a symmetry
    /// stationary point (matches the `cpscf` module's reference geometry).
    fn water() -> Molecule {
        Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.13, 1.43, 1.06]),
                atom(1, [-0.17, -1.40, 1.05]),
            ],
            0,
        )
        .expect("water molecule")
    }

    fn calculator() -> GxtbCalculator {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        GxtbCalculator::new(parameters)
    }

    /// Base SCF options with EVERY Fock-contributing term OFF except exchange, so
    /// the converged density is driven only by `h_core` + exchange (the exchange
    /// kernels are still built and the state is physical). The exchange Fock is
    /// then isolated by calling `unified_exchange_components` directly, which only
    /// evaluates the exchange path regardless of the other flags.
    fn exchange_base_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_first_order_charge = false;
        options.include_first_order_onsite_charge = false;
        options.include_first_order_offsite_charge = false;
        options.include_second_order_charge = false;
        options.include_second_order_reference = false;
        options.include_third_order_charge = false;
        options.include_third_order_onsite_charge = false;
        options.include_fourth_order_charge = false;
        options.include_acp = false;
        options.include_aes = false;
        options.include_d4 = false;
        options.include_h0_anisotropy = false;
        options
    }

    /// MFX + BOCORR + OFX + RI + VSH all active (the production unified exchange
    /// Fock). Drives the full `K_exch` including the OFX lambda charge-response.
    fn full_exchange_options() -> GeneratedScfOptions {
        let mut options = exchange_base_options();
        options.include_mfx = true;
        options.include_mfx_bocorr = true;
        options.include_ofx = true;
        options
    }

    /// MFX + BOCORR only (OFX off): the exchange Fock is then LINEAR in `P` with
    /// no charge-response channel, isolating the direct MFX/BOCORR kernel.
    fn mfx_only_options() -> GeneratedScfOptions {
        let mut options = exchange_base_options();
        options.include_mfx = true;
        options.include_mfx_bocorr = true;
        options.include_ofx = false;
        options
    }

    /// Deterministic symmetric trial density perturbation (no external crate),
    /// mirroring the `cpscf` module's pattern.
    fn trial_perturbation(n: usize) -> Matrix {
        let mut delta = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let v = (((i * 7 + j * 13 + 3) % 17) as f64 - 8.0) * 1.0e-2;
                delta[(i, j)] = v;
                delta[(j, i)] = v;
            }
        }
        delta
    }

    fn shell_charges_of(potential: &GeneratedSccPotential, p: &Matrix) -> Vec<f64> {
        mulliken_shell_charges(
            &potential.reference_shell_populations,
            p,
            &potential.overlap,
            &potential.ao_shell,
        )
        .expect("shell charges")
    }

    /// The production DIRECT exchange Fock `direct(P_dens; q)` (the
    /// MFX/BOCORR/OFX/RI overlap-sandwich Fock) with the density and the shell
    /// charges as INDEPENDENT arguments. Linear in `P_dens`, affine in `q`.
    fn unified_direct_fock(
        potential: &GeneratedSccPotential,
        p_dens: &Matrix,
        q: &[f64],
    ) -> Result<Matrix> {
        let components = potential
            .unified_exchange_components(p_dens, q)?
            .expect("unified exchange components present under exchange options");
        Ok(components.direct_fock)
    }

    /// The production LEVEL-SHIFT (VSH) exchange Fock `vsh(P_dens)` -- the OFX
    /// lambda-response potential. Pure quadratic in `P_dens`, `q`-independent (the
    /// `q` argument only reaches the geometry-fixed `base_lambda`/`kq` path, which
    /// the level-shift term does not use).
    fn unified_vsh_fock(potential: &GeneratedSccPotential, p_dens: &Matrix) -> Result<Matrix> {
        let q = shell_charges_of(potential, p_dens);
        let components = potential
            .unified_exchange_components(p_dens, &q)?
            .expect("unified exchange components present under exchange options");
        Ok(components.lambda_response_fock)
    }

    /// The FULL production unified exchange Fock `G_exch[P] = direct + vsh` at the
    /// self-consistent charges `q_sh(P)`. This IS the exchange part of the
    /// production SCF Fock (in `nonlinear_energy_and_fock` the same components are
    /// added with `shell_charges = mulliken(P)`).
    fn unified_exchange_fock(potential: &GeneratedSccPotential, p: &Matrix) -> Result<Matrix> {
        let q = shell_charges_of(potential, p);
        let components = potential
            .unified_exchange_components(p, &q)?
            .expect("unified exchange components present under exchange options");
        let mut fock = components.direct_fock;
        fock.add_assign(&components.lambda_response_fock)?;
        Ok(fock)
    }

    /// The MFX + BOCORR exchange Fock via the production SPLIT path (used when OFX
    /// is off, where `unified_exchange_components` is not built). Mirrors the
    /// `mfx_energy_fock` + dual-mapped BOCORR assembly in `potential.rs`. Linear
    /// in `P`, no charge response, no level shift.
    fn mfx_bocorr_fock(potential: &GeneratedSccPotential, p: &Matrix) -> Result<Matrix> {
        use crate::formula::fock::{
            bocorr_energy_fock_dual, mfx_energy_fock, ofx_symmetric_dual_fock_to_ao,
            symmetric_dual_density,
        };
        let overlap = &potential.overlap;
        let gamma = potential
            .mfx_gamma
            .as_ref()
            .expect("mfx gamma present under mfx options");
        let (_e, mut fock) = mfx_energy_fock(p, overlap, gamma)?;
        if let Some(bocorr) = &potential.mfx_bocorr {
            let pdual = symmetric_dual_density(p, overlap)?;
            let bres = bocorr_energy_fock_dual(&pdual, bocorr)?;
            let ao = ofx_symmetric_dual_fock_to_ao(&bres.dual_fock, overlap)?;
            fock.add_assign(&ao)?;
        }
        Ok(fock)
    }

    fn base_density_and_charges(
        potential: &GeneratedSccPotential,
        p: &Matrix,
    ) -> (Matrix, Vec<f64>) {
        let q = mulliken_shell_charges(
            &potential.reference_shell_populations,
            p,
            &potential.overlap,
            &potential.ao_shell,
        )
        .expect("base shell charges");
        (p.clone(), q)
    }

    /// Max elementwise difference between two equally-sized matrices.
    fn max_abs_diff(a: &Matrix, b: &Matrix) -> f64 {
        let mut m = 0.0_f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                m = m.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        m
    }

    /// MFX + BOCORR (OFX off): the exchange Fock is LINEAR in `P`. The analytic
    /// direct-density channel (no charge response) must reproduce the
    /// finite-difference kernel action of the standalone exchange closure to
    /// round-off, across a step sweep.
    #[test]
    fn analytic_mfx_kernel_matches_fd_reference() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, mfx_only_options())
            .expect("mfx-only scf state");
        let potential = generated.scc_potential;
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let n = density.nrows();
        let nshell = potential.reference_shell_populations.len();
        let delta = trial_perturbation(n);
        let (base_density, base_charges) = base_density_and_charges(&potential, &density);

        // Analytic: direct density channel only (OFX off => no charge response,
        // no level shift). The MFX/BOCORR exchange Fock is exactly linear in P;
        // `direct` ignores its q argument here.
        let mut direct = |p: &Matrix, _q: &[f64]| mfx_bocorr_fock(&potential, p);
        let analytic = analytic_exchange_kernel_action(
            &mut direct,
            None::<&mut fn(&Matrix) -> Result<Matrix>>,
            &potential.overlap,
            &potential.ao_shell,
            nshell,
            &base_density,
            &base_charges,
            &delta,
            false,
        )
        .expect("analytic mfx kernel");

        // FD reference: standalone MFX/BOCORR exchange closure G_exch[P].
        let mut g_exch = |p: &Matrix| mfx_bocorr_fock(&potential, p);
        let mut nonzero = false;
        for &h in &[1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5] {
            let fd = cpscf_kernel_action_fd(&mut g_exch, &density, &delta, h)
                .expect("fd exchange kernel");
            let residual = max_abs_diff(&analytic, &fd);
            assert!(
                residual < 1.0e-9,
                "MFX analytic vs FD kernel mismatch at h={h:.1e}: max|dK| = {residual:.3e}"
            );
            nonzero |= analytic.rms() > 1.0e-6;
        }
        assert!(nonzero, "MFX kernel action ~zero; test would be vacuous");
    }

    /// Full unified exchange (MFX + BOCORR + OFX + RI + VSH): the exchange Fock is
    /// QUADRATIC in `P` (the OFX lambda responds to `q_sh(P)` -- affine `direct`
    /// slot -- and the VSH level shift is a pure quadratic in `P`). The analytic
    /// action WITH the charge-response and level-shift channels must match the
    /// central-difference reference to round-off (central FD of a quadratic is
    /// exact).
    #[test]
    fn analytic_full_exchange_kernel_matches_fd_reference() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, full_exchange_options())
            .expect("full-exchange scf state");
        let potential = generated.scc_potential;
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let n = density.nrows();
        let nshell = potential.reference_shell_populations.len();
        let delta = trial_perturbation(n);
        let (base_density, base_charges) = base_density_and_charges(&potential, &density);

        // Analytic: direct density channel + OFX charge-response channel + VSH
        // level-shift channel.
        let mut direct = |p: &Matrix, q: &[f64]| unified_direct_fock(&potential, p, q);
        let mut vsh = |p: &Matrix| unified_vsh_fock(&potential, p);
        let analytic = analytic_exchange_kernel_action(
            &mut direct,
            Some(&mut vsh),
            &potential.overlap,
            &potential.ao_shell,
            nshell,
            &base_density,
            &base_charges,
            &delta,
            true,
        )
        .expect("analytic full-exchange kernel");

        // FD reference: standalone full exchange closure G_exch[P].
        let mut g_exch = |p: &Matrix| unified_exchange_fock(&potential, p);
        let mut nonzero = false;
        for &h in &[1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5] {
            let fd = cpscf_kernel_action_fd(&mut g_exch, &density, &delta, h)
                .expect("fd exchange kernel");
            let residual = max_abs_diff(&analytic, &fd);
            assert!(
                residual < 1.0e-9,
                "full-exchange analytic vs FD kernel mismatch at h={h:.1e}: \
                 max|dK| = {residual:.3e}"
            );
            nonzero |= analytic.rms() > 1.0e-6;
        }
        assert!(
            nonzero,
            "full-exchange kernel action ~zero; test would be vacuous"
        );
    }

    /// The OFX charge-response and VSH level-shift channels must be NON-TRIVIAL:
    /// dropping them (direct-only, fixed lambda) leaves a residual against the full
    /// analytic action, proving both channels are required. Also confirms the
    /// analytic action is symmetric and vanishes on a zero perturbation.
    #[test]
    fn charge_response_channel_is_required_and_action_well_formed() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, full_exchange_options())
            .expect("full-exchange scf state");
        let potential = generated.scc_potential;
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let n = density.nrows();
        let nshell = potential.reference_shell_populations.len();
        let delta = trial_perturbation(n);
        let (base_density, base_charges) = base_density_and_charges(&potential, &density);

        let mut direct = |p: &Matrix, q: &[f64]| unified_direct_fock(&potential, p, q);
        let mut vsh = |p: &Matrix| unified_vsh_fock(&potential, p);

        // Full analytic (all channels) vs direct-only (fixed lambda, no VSH).
        let with_channels = analytic_exchange_kernel_action(
            &mut direct,
            Some(&mut vsh),
            &potential.overlap,
            &potential.ao_shell,
            nshell,
            &base_density,
            &base_charges,
            &delta,
            true,
        )
        .expect("with channels");
        let direct_only = analytic_exchange_kernel_action(
            &mut direct,
            None::<&mut fn(&Matrix) -> Result<Matrix>>,
            &potential.overlap,
            &potential.ao_shell,
            nshell,
            &base_density,
            &base_charges,
            &delta,
            false,
        )
        .expect("direct only");

        // Symmetry of the assembled action.
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (with_channels[(i, j)] - with_channels[(j, i)]).abs() < 1.0e-12,
                    "exchange kernel action not symmetric at [{i},{j}]"
                );
            }
        }

        // K . 0 == 0.
        let zero = Matrix::zeros(n, n);
        let action_zero = analytic_exchange_kernel_action(
            &mut direct,
            Some(&mut vsh),
            &potential.overlap,
            &potential.ao_shell,
            nshell,
            &base_density,
            &base_charges,
            &zero,
            true,
        )
        .expect("K.0");
        assert!(
            action_zero.rms() < 1.0e-12,
            "K.0 should vanish, got rms {:.3e}",
            action_zero.rms()
        );

        // The OFX charge-response + VSH channels must be non-trivial for water.
        let channel = with_channels.sub(&direct_only).expect("channel diff");
        assert!(
            channel.rms() > 1.0e-7,
            "OFX charge-response + VSH channels ~zero (rms {:.3e}); the fixed-lambda \
             direct kernel would already suffice and this test would be weak",
            channel.rms()
        );
    }

    /// Linearity of the analytic exchange kernel action:
    /// `K . (2 dP) == 2 (K . dP)`. The kernel is exactly linear (the analytic
    /// action is the derivative of a quadratic functional), so the residual is
    /// round-off, not truncation.
    #[test]
    fn affine_and_quadratic_exchange_preserve_weak_density_derivatives() {
        let base = Matrix::from_vec(1, 1, vec![0.7]).unwrap();
        let overlap = Matrix::identity(1);
        let mut direct = |p: &Matrix, q: &[f64]| Ok(p.scaled(2.0 + 3.0 * q[0]));
        let mut quadratic = |p: &Matrix| Ok(p.scaled(5.0 * p[(0, 0)]));
        for d in [1.0, 1e-10, 1e-12, 1e-50, 1e-150, 1e90] {
            let dp = Matrix::from_vec(1, 1, vec![d]).unwrap();
            let result = analytic_exchange_kernel_action(
                &mut direct,
                Some(&mut quadratic),
                &overlap,
                &[0],
                1,
                &base,
                &[0.4],
                &dp,
                true,
            )
            .unwrap();
            // d[(2+3q)P+5P²]/dP with dq/dP=-1.
            let error = (result[(0, 0)] / d - 8.1).abs();
            println!("exchange forcing {d:.1e}, analytic scalar slope error {error:.3e}");
            assert!(error < 1e-13);
        }
    }

    #[test]
    fn analytic_exchange_kernel_is_linear() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, full_exchange_options())
            .expect("full-exchange scf state");
        let potential = generated.scc_potential;
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let n = density.nrows();
        let nshell = potential.reference_shell_populations.len();
        let delta = trial_perturbation(n);
        let (base_density, base_charges) = base_density_and_charges(&potential, &density);

        let mut direct = |p: &Matrix, q: &[f64]| unified_direct_fock(&potential, p, q);
        let mut vsh = |p: &Matrix| unified_vsh_fock(&potential, p);
        let action = analytic_exchange_kernel_action(
            &mut direct,
            Some(&mut vsh),
            &potential.overlap,
            &potential.ao_shell,
            nshell,
            &base_density,
            &base_charges,
            &delta,
            true,
        )
        .expect("K.dP");

        for scale in [2.0, 1e-10, 1e-12, 1e-25] {
            let measured = analytic_exchange_kernel_action(
                &mut direct,
                Some(&mut vsh),
                &potential.overlap,
                &potential.ao_shell,
                nshell,
                &base_density,
                &base_charges,
                &delta.scaled(scale),
                true,
            )
            .expect("scaled exchange action");
            let relative = max_abs_diff(&measured.scaled(1.0 / scale), &action) / action.max_abs();
            println!("restricted exchange forcing {scale:.1e}, relative error {relative:.3e}");
            assert!(relative < 1e-11);
        }
        let _ = CPSCF_KERNEL_FD_STEP; // reference the shared FD step constant.
    }
}
