// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

//! Third-order (`γ₃`/`τ₃`) charge kernels.
//!
//! # Generic value path (the generic charge value paths, design §1.3)
//! Every VALUE kernel in this file — the onsite `γ₃ q³/3` forms, the offsite
//! `γ₃`/`τ₃` shell kernels and the V140 two-body `τ₃(r, h)` shape function —
//! is generic over [`Scalar`], so a [`Jet`](crate::jet::Jet) seeded in the
//! shell-pair distance `r` and the hardness average `h` (itself a function of
//! `CN`) carries every mixed derivative up to order 4. The hand-written
//! derivative routines (`*_deriv_r`, `*_deriv2_r`, `tau3_offsite_deriv_*`)
//! are untouched: they stay the production first/second-order path and the
//! gate references (design §1.6(c), `crate::jet::charge_slice`). `mod legacy`
//! holds the pre-the generic charge value paths bodies verbatim for the `to_bits` gate.

use crate::error::{GxtbError, Result};
use crate::jet::{LhsOps, Scalar};
use crate::matrix::Matrix;

/// `0.5 * c` hoisted out of the generic bodies below (design §1.2 `LhsOps`
/// pitfall): inside a body carrying `where f64: LhsOps<T>` rustc resolves an
/// `f64 * f64` product against the where-clause candidate `f64: Mul<T>`, so
/// parameter-only arithmetic must live in a non-generic helper. At `T = f64`
/// the association `((0.5 * c) * x) * …` is the original one bit for bit.
#[inline(always)]
fn half(c: f64) -> f64 {
    0.5 * c
}

/// `0.5 * (U_i + U_j)`, the arithmetic hardness average shared by the offsite
/// `γ₃` kernels. Written as `0.5 * (ui + uj)` — an `f64` literal on the LEFT of
/// a `T`-valued expression, which needs the `where f64: LhsOps<T>` bound and is
/// the original expression bit for bit at `T = f64`.
#[inline(always)]
fn arithmetic_hardness_average<T: Scalar>(ui: T, uj: T) -> T
where
    f64: LhsOps<T>,
{
    0.5 * (ui + uj)
}

/// Third-order onsite shell energy `γ₃ q³/3`. Value path genericized over
/// [`Scalar`] (the generic charge value paths); bit-identical at `T = f64` (see the `legacy` test
/// module). No guards, no kinks.
pub fn third_order_onsite_energy<T: Scalar>(q: T, gamma3: f64) -> T
where
    f64: LhsOps<T>,
{
    // The third-order onsite term accumulates onsite shell energy as
    // gamma * q^3 / 3.  Its potential kernel then adds gamma * q^2.
    gamma3 * q.powi(3) / 3.0
}

/// Third-order onsite shell potential `γ₃ q²` (the generic charge value paths, see
/// [`third_order_onsite_energy`]).
pub fn third_order_onsite_potential<T: Scalar>(q: T, gamma3: f64) -> T
where
    f64: LhsOps<T>,
{
    gamma3 * q * q
}

pub fn third_order_onsite_potential_deriv(q: f64, gamma3: f64) -> f64 {
    2.0 * gamma3 * q
}

/// Offsite third-order kernel `γ₃ = k₃ h² r e^{−k_x h r}`, `h = ½(U_i+U_j)`.
/// Value path genericized over [`Scalar`] in `(r, U_i, U_j)` (the generic charge value paths);
/// bit-identical at `T = f64` (see the `legacy` test module). No guards, no
/// kinks.
pub fn gamma3_offsite<T: Scalar>(r: T, ui: T, uj: T, k3: f64, kx: f64) -> T
where
    f64: LhsOps<T>,
{
    let h = arithmetic_hardness_average(ui, uj);
    k3 * h * h * r * (-kx * h * r).exp()
}

pub fn gamma3_offsite_deriv_r(r: f64, ui: f64, uj: f64, k3: f64, kx: f64) -> f64 {
    let h = 0.5 * (ui + uj);
    k3 * h * h * (-kx * h * r).exp() * (1.0 - kx * h * r)
}

/// Second radial derivative `∂²γ₃/∂r²` of the offsite third-order kernel
/// `γ₃ = k3 h² r e^{−β r}` (`h = ½(U_i+U_j)`, `β = kx·h`) — the geometry-kernel
/// `K_ab` piece of the third-order two-body charge energy Hessian:
/// `γ₃'' = k3 kx h³ e^{−β r} (β r − 2)`.
pub fn gamma3_offsite_deriv2_r(r: f64, ui: f64, uj: f64, k3: f64, kx: f64) -> f64 {
    let h = 0.5 * (ui + uj);
    let beta = kx * h;
    k3 * kx * h * h * h * (-beta * r).exp() * (beta * r - 2.0)
}

/// Offsite third-order `τ₃` shell kernel. Value path genericized over
/// [`Scalar`] in `(r, U_i, U_j)` (the generic charge value paths); bit-identical at `T = f64`.
pub fn tau3_i_offsite<T: Scalar>(r: T, ui: T, uj: T, k3: f64, kx: f64) -> T
where
    f64: LhsOps<T>,
{
    let h = arithmetic_hardness_average(ui, uj);
    half(k3) * r * (-kx * h * r).exp() * (2.0 * h - kx * r * h * h)
}

/// See [`tau3_i_offsite`] (the offsite `τ₃` kernel is `i↔j` symmetric).
pub fn tau3_j_offsite<T: Scalar>(r: T, ui: T, uj: T, k3: f64, kx: f64) -> T
where
    f64: LhsOps<T>,
{
    tau3_i_offsite(r, ui, uj, k3, kx)
}

/// Onsite third-order `γ₃ = 2/(1/U_i + 1/U_j)` (the generic charge value paths).
pub fn gamma3_onsite<T: Scalar>(ui: T, uj: T) -> T
where
    f64: LhsOps<T>,
{
    2.0 / (1.0 / ui + 1.0 / uj)
}

/// Onsite third-order `τ₃` leg `2 U_j²/(U_i+U_j)²` (the generic charge value paths).
pub fn tau3_i_onsite<T: Scalar>(ui: T, uj: T) -> T
where
    f64: LhsOps<T>,
{
    2.0 * uj * uj / (ui + uj).powi(2)
}

/// Onsite third-order `τ₃` leg `2 U_i²/(U_i+U_j)²` (the generic charge value paths).
pub fn tau3_j_onsite<T: Scalar>(ui: T, uj: T) -> T
where
    f64: LhsOps<T>,
{
    2.0 * ui * ui / (ui + uj).powi(2)
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThirdOrderOnsiteShellResult {
    pub energy: f64,
    pub shell_potential: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThirdOrderTwobodyResult {
    pub energy: f64,
    pub shell_potential: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThirdOrderTwobodyGradientResult {
    pub energy: f64,
    pub shell_potential: Vec<f64>,
    pub gradient_components: Vec<f64>,
}

pub fn third_order_onsite_shell_energy_potential(
    q_shell: &[f64],
    q_atom: &[f64],
    shell_atom: &[usize],
    gamma_deriv: &[f64],
) -> Result<ThirdOrderOnsiteShellResult> {
    let nshell = q_shell.len();
    if shell_atom.len() != nshell || gamma_deriv.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "third-order onsite shell arrays".to_string(),
            expected: format!("{nshell} shell values"),
            actual: format!(
                "{} shell atoms and {} gamma-derivative values",
                shell_atom.len(),
                gamma_deriv.len()
            ),
        });
    }

    let mut energy = 0.0;
    let mut shell_potential = vec![0.0; nshell];
    for shell in 0..nshell {
        let atom = shell_atom[shell];
        if atom >= q_atom.len() {
            return Err(GxtbError::InvalidInput(format!(
                "shell {shell} references atom {atom}, but only {} atoms were provided",
                q_atom.len()
            )));
        }

        // Reference thirdorder_onsite treats onsite response as a per-shell term:
        //     E += gamma_shell * q_shell^3 / 3
        //     V_shell += gamma_shell * q_shell^2
        // It does not multiply by the atom-summed charge, and it does not add
        // a cross-shell atom-charge response term.
        let q = q_shell[shell];
        let gamma = gamma_deriv[shell];
        energy += gamma * q * q * q / 3.0;
        shell_potential[shell] += gamma * q * q;
    }

    Ok(ThirdOrderOnsiteShellResult {
        energy,
        shell_potential,
    })
}

pub fn third_order_onsite_shell_gradient(
    q_shell: &[f64],
    q_atom: &[f64],
    shell_atom: &[usize],
    dgamma_deriv: &[Vec<f64>],
) -> Result<Vec<f64>> {
    let nshell = q_shell.len();
    if shell_atom.len() != nshell || dgamma_deriv.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "third-order onsite gamma derivative arrays".to_string(),
            expected: format!("{nshell} shell derivative rows"),
            actual: format!(
                "{} shell atoms and {} gamma derivative rows",
                shell_atom.len(),
                dgamma_deriv.len()
            ),
        });
    }
    let ncomp = dgamma_deriv.first().map(Vec::len).unwrap_or(0);
    let mut gradient = vec![0.0; ncomp];
    for shell in 0..nshell {
        if dgamma_deriv[shell].len() != ncomp {
            return Err(GxtbError::DimensionMismatch {
                context: "third-order onsite gamma derivative row".to_string(),
                expected: format!("{ncomp} derivative components"),
                actual: format!("{} derivative components", dgamma_deriv[shell].len()),
            });
        }
        let atom = shell_atom[shell];
        if atom >= q_atom.len() {
            return Err(GxtbError::InvalidInput(format!(
                "shell {shell} references atom {atom}, but only {} atoms were provided",
                q_atom.len()
            )));
        }
        let q = q_shell[shell];
        let prefactor = q * q * q / 3.0;
        for (component, derivative) in dgamma_deriv[shell].iter().enumerate() {
            gradient[component] += prefactor * derivative;
        }
    }
    Ok(gradient)
}

pub fn third_order_twobody_energy(
    q_shell: &[f64],
    q_atom: &[f64],
    shell_atom: &[usize],
    gamma_deriv: &[f64],
    tau: &[f64],
) -> f64 {
    let nshell = q_shell.len();
    assert_eq!(shell_atom.len(), nshell);
    assert_eq!(gamma_deriv.len(), nshell);
    assert_eq!(tau.len(), nshell * nshell);

    let _ = (q_atom, shell_atom);
    // V138 shell-local cubic: E_3 = (1/3) sum_i gamma3_i q_i^2 (tau q)_i.
    let mut energy = 0.0;
    for i in 0..nshell {
        let mut u_i = 0.0;
        for j in 0..nshell {
            u_i += tau[i * nshell + j] * q_shell[j];
        }
        energy += gamma_deriv[i] * q_shell[i] * q_shell[i] * u_i / 3.0;
    }
    energy
}

pub fn third_order_twobody_energy_potential(
    q_shell: &[f64],
    q_atom: &[f64],
    shell_atom: &[usize],
    gamma_deriv: &[f64],
    tau: &Matrix,
) -> Result<ThirdOrderTwobodyResult> {
    let nshell = q_shell.len();
    validate_twobody_inputs(
        q_shell,
        q_atom,
        shell_atom,
        gamma_deriv,
        tau,
        "third-order twobody",
    )?;

    // V138 reference spec (xtb 6.7.1 g-xTB, two-body third-order, get_taumat/get_energy/
    // get_potential): the reference implementation uses a SHELL-LOCAL CUBIC form, NOT the atom-charge-weighted
    // pair form. With gamma3 = gamma_deriv (per-shell third-order parameter) and tau the full
    // shell x shell matrix (which DOES carry diagonal and same-atom shell-pair entries):
    //     u_i = (tau q)_i
    //     E_3 = (1/3) sum_i gamma3_i q_i^2 u_i
    //     V_i = (2/3) gamma3_i q_i u_i   [explicit]   +   (1/3) [tau (gamma3 q^2)]_i   [symv]
    // V_i = dE_3/dq_i exactly (tau symmetric). q_atom/shell_atom are validated but unused here.
    let mut u = vec![0.0; nshell]; // u = tau q
    let mut w = vec![0.0; nshell]; // w_i = gamma3_i q_i^2
    for i in 0..nshell {
        w[i] = gamma_deriv[i] * q_shell[i] * q_shell[i];
        let mut acc = 0.0;
        for j in 0..nshell {
            acc += tau[(i, j)] * q_shell[j];
        }
        u[i] = acc;
    }

    let mut energy = 0.0;
    let mut shell_potential = vec![0.0; nshell];
    for i in 0..nshell {
        energy += gamma_deriv[i] * q_shell[i] * q_shell[i] * u[i] / 3.0;
        let mut symv = 0.0;
        for j in 0..nshell {
            symv += tau[(i, j)] * w[j];
        }
        shell_potential[i] = (2.0 / 3.0) * gamma_deriv[i] * q_shell[i] * u[i] + symv / 3.0;
    }

    Ok(ThirdOrderTwobodyResult {
        energy,
        shell_potential,
    })
}

pub fn third_order_twobody_energy_potential_gradient(
    q_shell: &[f64],
    q_atom: &[f64],
    shell_atom: &[usize],
    gamma_deriv: &[f64],
    tau: &Matrix,
    dtau_derivatives: &[Matrix],
) -> Result<ThirdOrderTwobodyGradientResult> {
    let base = third_order_twobody_energy_potential(q_shell, q_atom, shell_atom, gamma_deriv, tau)?;
    let nshell = q_shell.len();
    let mut gradient_components = Vec::with_capacity(dtau_derivatives.len());
    for dtau in dtau_derivatives {
        if dtau.nrows() != nshell || dtau.ncols() != nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "third-order dtau derivative".to_string(),
                expected: format!("{nshell}x{nshell} derivative"),
                actual: format!("{}x{} derivative", dtau.nrows(), dtau.ncols()),
            });
        }
        // V138 shell-local: dE_3 via dtau = (1/3) sum_ab (gamma3_a q_a^2) dtau[a,b] q_b.
        let mut component = 0.0;
        for a in 0..nshell {
            let w_a = gamma_deriv[a] * q_shell[a] * q_shell[a];
            for b in 0..nshell {
                component += w_a * dtau[(a, b)] * q_shell[b] / 3.0;
            }
        }
        gradient_components.push(component);
    }
    Ok(ThirdOrderTwobodyGradientResult {
        energy: base.energy,
        shell_potential: base.shell_potential,
        gradient_components,
    })
}

pub fn third_order_twobody_potential_gradient(
    q_shell: &[f64],
    q_atom: &[f64],
    shell_atom: &[usize],
    gamma_deriv: &[f64],
    tau: &Matrix,
    potential_adjoint: &[f64],
    dtau_derivatives: &[Matrix],
) -> Result<Vec<f64>> {
    validate_twobody_inputs(
        q_shell,
        q_atom,
        shell_atom,
        gamma_deriv,
        tau,
        "third-order twobody potential-gradient",
    )?;
    let nshell = q_shell.len();
    if potential_adjoint.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "third-order twobody potential-gradient adjoint".to_string(),
            expected: format!("{nshell} shell-potential adjoints"),
            actual: format!("{} shell-potential adjoints", potential_adjoint.len()),
        });
    }

    let mut gradient_components = Vec::with_capacity(dtau_derivatives.len());
    for dtau in dtau_derivatives {
        if dtau.nrows() != nshell || dtau.ncols() != nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "third-order potential-gradient dtau derivative".to_string(),
                expected: format!("{nshell}x{nshell} derivative"),
                actual: format!("{}x{} derivative", dtau.nrows(), dtau.ncols()),
            });
        }
        // V138 shell-local: dV_i = (2/3) gamma3_i q_i (dtau q)_i + (1/3) (dtau w)_i, w_b = gamma3_b q_b^2.
        // adjoint . dV contracted with dtau = sum_ab dtau[a,b] adjoint_a [(2/3) gamma3_a q_a q_b + (1/3) w_b].
        let mut component = 0.0;
        for a in 0..nshell {
            for b in 0..nshell {
                let w_b = gamma_deriv[b] * q_shell[b] * q_shell[b];
                let dv_coeff = (2.0 / 3.0) * gamma_deriv[a] * q_shell[a] * q_shell[b] + w_b / 3.0;
                component += dtau[(a, b)] * potential_adjoint[a] * dv_coeff;
            }
        }
        gradient_components.push(component);
    }
    Ok(gradient_components)
}

// ---------------------------------------------------------------------------
// Live V140 two-body tau3 kernel: geometry/hardness derivatives for the Hessian.
//
// These describe the SAME tau matrix that the production builder
// `integrals::build_charge_tau3` assembles (V140 spec, reference get_taumat_0d ->
// harmonic_average), NOT the dead legacy `gamma3_offsite` kernel above. The two
// variables are the harmonic-average shell hardness `h = 2 eta_i eta_j /
// (eta_i + eta_j)` and the shell-pair distance `r`:
//
//   offsite (different atoms): u = r/h,  x = TAU3_OFFSITE_DECAY * u,
//       tau = TAU3_OFFSITE_PREF * u * exp(-x) * (1 - 0.5 * x)
//   onsite  (same atom, incl. the diagonal where h = eta_i):
//       tau = -TAU3_ONSITE_COEFF * h * h   (no r dependence)
//
// These definitions are the single source of truth: since the single-convention ownership work the production
// builder `build_charge_tau3` imports them directly (no local literal copies),
// so the value kernel and its derivative kernels cannot drift.
// ---------------------------------------------------------------------------

/// V140 onsite (same-atom / diagonal) two-body tau coefficient
/// (`tau_onsite = -TAU3_ONSITE_COEFF * h^2`).
pub const TAU3_ONSITE_COEFF: f64 = 0.2093327496;
/// V140 offsite two-body tau prefactor (`tau = TAU3_OFFSITE_PREF * u * ...`).
pub const TAU3_OFFSITE_PREF: f64 = 2.3;
/// V140 offsite two-body tau exponential decay (`x = TAU3_OFFSITE_DECAY * u`).
pub const TAU3_OFFSITE_DECAY: f64 = 1.3;

/// `g(u) = u * exp(-D u) * (1 - 0.5 D u)` with `D = TAU3_OFFSITE_DECAY`; the shape
/// function of the offsite tau (`tau = TAU3_OFFSITE_PREF * g(u)`, `u = r/h`).
/// Value path genericized over [`Scalar`] (the generic charge value paths); bit-identical at
/// `T = f64` (see the `legacy` test module). No guards, no kinks.
#[inline]
fn tau3_offsite_g<T: Scalar>(u: T) -> T
where
    f64: LhsOps<T>,
{
    let d = TAU3_OFFSITE_DECAY;
    let x = d * u;
    u * (-x).exp() * (1.0 - 0.5 * x)
}

/// `g'(u) = exp(-D u) * (1 - 2 D u + 0.5 (D u)^2)` (matches build_charge_tau3's
/// inline `dt_du`).
#[inline]
fn tau3_offsite_g_deriv(u: f64) -> f64 {
    let d = TAU3_OFFSITE_DECAY;
    let x = d * u;
    (-x).exp() * (1.0 - 2.0 * x + 0.5 * x * x)
}

/// `g''(u) = exp(-D u) * (-3 D + 3 D^2 u - 0.5 D^3 u^2)`.
#[inline]
fn tau3_offsite_g_deriv2(u: f64) -> f64 {
    let d = TAU3_OFFSITE_DECAY;
    let x = d * u;
    (-x).exp() * (-3.0 * d + 3.0 * d * d * u - 0.5 * d * d * d * u * u)
}

/// Offsite two-body tau value `tau(r,h) = TAU3_OFFSITE_PREF * g(r/h)`.
/// Returns `0.0` for non-positive `r`/`h` (matches the builder guard).
///
/// Value path genericized over [`Scalar`] in `(r, h)` (the generic charge value paths);
/// bit-identical at `T = f64` (see the `legacy` test module).
///
/// # Kink audit (design §1.2 items 3 and 5)
/// The `r <= 0 || h <= 0` refusal is a NUMERICAL guard, not a model kink: it
/// compares `T::value()` against the same `f64` constants the hand-written
/// `tau3_offsite_deriv_*` guards use and returns a CONSTANT (derivative zero in
/// every order), i.e. exactly the piecewise definition the existing
/// finite-difference gates see. Gate fixtures keep a margin from `r = 0`.
pub fn tau3_offsite_value<T: Scalar>(r: T, h: T) -> T
where
    f64: LhsOps<T>,
{
    if r.value() <= 0.0 || h.value() <= 0.0 {
        return T::from_f64(0.0);
    }
    TAU3_OFFSITE_PREF * tau3_offsite_g(r / h)
}

/// First derivative `d tau / dr` of the offsite two-body tau at fixed `h`.
/// `= TAU3_OFFSITE_PREF * g'(u) / h`, `u = r/h` (matches build_charge_tau3 `dt_dr`).
pub fn tau3_offsite_deriv_r_h(r: f64, h: f64) -> f64 {
    if r <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let u = r / h;
    TAU3_OFFSITE_PREF * tau3_offsite_g_deriv(u) / h
}

/// Second derivative `d2 tau / dr2` of the offsite two-body tau at fixed `h`.
/// `= TAU3_OFFSITE_PREF * g''(u) / h^2`, `u = r/h`.
pub fn tau3_offsite_deriv2_r_h(r: f64, h: f64) -> f64 {
    if r <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let u = r / h;
    TAU3_OFFSITE_PREF * tau3_offsite_g_deriv2(u) / (h * h)
}

/// First derivative `d tau / dh` of the offsite two-body tau at fixed `r`.
/// With `u = r/h`, `du/dh = -u/h`, so `= TAU3_OFFSITE_PREF * g'(u) * (-u/h)`
/// (matches build_charge_tau3 `dt_dh`).
pub fn tau3_offsite_deriv_h(r: f64, h: f64) -> f64 {
    if r <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let u = r / h;
    TAU3_OFFSITE_PREF * tau3_offsite_g_deriv(u) * (-u / h)
}

/// Second derivative `d2 tau / dh2` of the offsite two-body tau at fixed `r`.
/// With `u = r/h`, `du/dh = -u/h`, `d2u/dh2 = 2u/h^2`:
/// `= TAU3_OFFSITE_PREF * [ g''(u) * (u/h)^2 + g'(u) * 2u/h^2 ]`.
pub fn tau3_offsite_deriv2_h(r: f64, h: f64) -> f64 {
    if r <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let u = r / h;
    let du_dh = -u / h;
    let d2u_dh2 = 2.0 * u / (h * h);
    TAU3_OFFSITE_PREF
        * (tau3_offsite_g_deriv2(u) * du_dh * du_dh + tau3_offsite_g_deriv(u) * d2u_dh2)
}

/// Mixed second derivative `d2 tau / dr dh` of the offsite two-body tau.
/// With `u = r/h`, `du/dr = 1/h`, `du/dh = -u/h`, `d2u/dr dh = -1/h^2`:
/// `= TAU3_OFFSITE_PREF * [ g''(u) * (1/h)(-u/h) + g'(u) * (-1/h^2) ]`.
pub fn tau3_offsite_deriv_r_deriv_h(r: f64, h: f64) -> f64 {
    if r <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let u = r / h;
    let g1 = tau3_offsite_g_deriv(u);
    let g2 = tau3_offsite_g_deriv2(u);
    TAU3_OFFSITE_PREF * (g2 * (1.0 / h) * (-u / h) + g1 * (-1.0 / (h * h)))
}

/// Onsite (same-atom / diagonal) two-body tau value `tau_onsite(h) = -COEFF h^2`.
/// Value path genericized over [`Scalar`] (the generic charge value paths); bit-identical at
/// `T = f64` (see the `legacy` test module). No guards, no kinks.
pub fn tau3_onsite_value<T: Scalar>(h: T) -> T
where
    f64: LhsOps<T>,
{
    -TAU3_ONSITE_COEFF * h * h
}

/// First derivative `d tau_onsite / dh = -2 COEFF h` (no r dependence).
pub fn tau3_onsite_deriv_h(h: f64) -> f64 {
    -2.0 * TAU3_ONSITE_COEFF * h
}

/// Second derivative `d2 tau_onsite / dh2 = -2 COEFF` (no r dependence).
pub fn tau3_onsite_deriv2_h(_h: f64) -> f64 {
    -2.0 * TAU3_ONSITE_COEFF
}

fn validate_twobody_inputs(
    q_shell: &[f64],
    q_atom: &[f64],
    shell_atom: &[usize],
    gamma_deriv: &[f64],
    tau: &Matrix,
    context: &str,
) -> Result<()> {
    let nshell = q_shell.len();
    if shell_atom.len() != nshell
        || gamma_deriv.len() != nshell
        || tau.nrows() != nshell
        || tau.ncols() != nshell
    {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!("{nshell} shell values and {nshell}x{nshell} tau"),
            actual: format!(
                "{} shell atoms, {} gamma derivatives, tau {}x{}",
                shell_atom.len(),
                gamma_deriv.len(),
                tau.nrows(),
                tau.ncols()
            ),
        });
    }
    for (shell, &atom) in shell_atom.iter().enumerate() {
        if atom >= q_atom.len() {
            return Err(GxtbError::InvalidInput(format!(
                "shell {shell} references atom {atom}, but only {} atoms were provided",
                q_atom.len()
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onsite_potential_matches_finite_difference() {
        let q = 0.21;
        let gamma = 1.4;
        let h = 1.0e-6;
        let fd = (third_order_onsite_energy(q + h, gamma)
            - third_order_onsite_energy(q - h, gamma))
            / (2.0 * h);
        assert!((fd - third_order_onsite_potential(q, gamma)).abs() < 1.0e-11);
    }

    #[test]
    fn onsite_curvature_matches_second_derivative() {
        // third_order_onsite_potential_deriv = ∂²E/∂q² (the SCC 3rd-order onsite
        // Hessian kernel) = ∂(potential)/∂q.
        let (q, gamma, h) = (0.21f64, 1.4f64, 1.0e-6f64);
        let fd = (third_order_onsite_potential(q + h, gamma)
            - third_order_onsite_potential(q - h, gamma))
            / (2.0 * h);
        assert!((fd - third_order_onsite_potential_deriv(q, gamma)).abs() < 1.0e-9);
    }

    #[test]
    fn gamma3_offsite_second_radial_derivative_matches_finite_difference() {
        // γ₃'' (3rd-order two-body geometry kernel) vs a central difference of γ₃'.
        let h = 1.0e-6;
        for &(r, ui, uj, k3, kx) in &[
            (2.4f64, 0.6f64, 0.8f64, 0.011f64, 1.0f64),
            (3.1, 0.5, 0.5, 0.02, 0.7),
        ] {
            let fd = (gamma3_offsite_deriv_r(r + h, ui, uj, k3, kx)
                - gamma3_offsite_deriv_r(r - h, ui, uj, k3, kx))
                / (2.0 * h);
            let analytic = gamma3_offsite_deriv2_r(r, ui, uj, k3, kx);
            assert!(
                (fd - analytic).abs() < 1.0e-6,
                "γ₃''({r}) = {analytic} vs fd {fd}"
            );
        }
    }

    #[test]
    fn offsite_gamma_ui_derivative_matches_tau() {
        let r = 2.1;
        let ui = 0.7;
        let uj = 0.9;
        let k3 = 1.2;
        let kx = 0.4;
        let h = 1.0e-6;
        let fd = (gamma3_offsite(r, ui + h, uj, k3, kx) - gamma3_offsite(r, ui - h, uj, k3, kx))
            / (2.0 * h);
        assert!((fd - tau3_i_offsite(r, ui, uj, k3, kx)).abs() < 1.0e-10);
    }

    #[test]
    fn onsite_shell_potential_matches_finite_difference_with_atom_charge_response() {
        let q = [0.2, -0.1];
        let shell_atom = [0, 0];
        let gamma = [1.1, 0.7];
        let q_atom = [q.iter().sum::<f64>()];
        let result =
            third_order_onsite_shell_energy_potential(&q, &q_atom, &shell_atom, &gamma).unwrap();
        let h = 1.0e-6;
        let mut plus = q;
        let mut minus = q;
        plus[0] += h;
        minus[0] -= h;
        let plus_atom = [plus.iter().sum::<f64>()];
        let minus_atom = [minus.iter().sum::<f64>()];
        let e_plus =
            third_order_onsite_shell_energy_potential(&plus, &plus_atom, &shell_atom, &gamma)
                .unwrap()
                .energy;
        let e_minus =
            third_order_onsite_shell_energy_potential(&minus, &minus_atom, &shell_atom, &gamma)
                .unwrap()
                .energy;
        assert!(((e_plus - e_minus) / (2.0 * h) - result.shell_potential[0]).abs() < 1.0e-10);
    }

    #[test]
    fn onsite_shell_gradient_matches_finite_difference() {
        let q = [0.2, -0.1];
        let shell_atom = [0, 0];
        let gamma = [1.1, 0.7];
        let dgamma = vec![vec![0.3], vec![-0.2]];
        let q_atom = [q.iter().sum::<f64>()];
        let gradient =
            third_order_onsite_shell_gradient(&q, &q_atom, &shell_atom, &dgamma).unwrap();
        let h = 1.0e-6;
        let plus_gamma = [gamma[0] + h * dgamma[0][0], gamma[1] + h * dgamma[1][0]];
        let minus_gamma = [gamma[0] - h * dgamma[0][0], gamma[1] - h * dgamma[1][0]];
        let e_plus =
            third_order_onsite_shell_energy_potential(&q, &q_atom, &shell_atom, &plus_gamma)
                .unwrap()
                .energy;
        let e_minus =
            third_order_onsite_shell_energy_potential(&q, &q_atom, &shell_atom, &minus_gamma)
                .unwrap()
                .energy;
        assert!(((e_plus - e_minus) / (2.0 * h) - gradient[0]).abs() < 1.0e-10);
    }

    #[test]
    fn twobody_shell_local_cubic_matches_reference_water_fixture() {
        // V138 reference fixture (xtb 6.7.1 g-xTB water, two-body third-order, shell order
        // [O_s, O_p, H1_s, H2_s]). The taumat GENERATION formula is still undecoded, so we
        // inject the reference-derived tau and verify the shell-local cubic energy/potential FORM.
        let q = [-0.1161472630, -0.5391582201, 0.3276527415, 0.3276527415];
        let gamma3 = [-0.58, -0.667, -0.4, -0.4];
        let shell_atom = [0usize, 0, 1, 2];
        let q_atom = [q[0] + q[1], q[2], q[3]];
        let tau = Matrix::from_vec(
            4,
            4,
            vec![
                -0.101838375151,
                -0.068659089750,
                -0.140277672219,
                -0.140277672219,
                -0.068659089750,
                -0.049401513951,
                -0.128449970468,
                -0.128449970468,
                -0.140277672219,
                -0.128449970468,
                -0.087344196511,
                -0.060027987987,
                -0.140277672219,
                -0.128449970468,
                -0.060027987987,
                -0.087344196511,
            ],
        )
        .unwrap();
        let result =
            third_order_twobody_energy_potential(&q, &q_atom, &shell_atom, &gamma3, &tau).unwrap();
        assert!(
            (result.energy - 0.002248990540).abs() < 1.0e-9,
            "E_3 = {} (expected 0.002248990540)",
            result.energy
        );
        let expected_vsh = [
            0.006784328647,
            -0.004833574649,
            0.007521516982,
            0.007521516982,
        ];
        for (i, expected) in expected_vsh.iter().enumerate() {
            assert!(
                (result.shell_potential[i] - expected).abs() < 1.0e-9,
                "VSH[{}] = {} (expected {})",
                i,
                result.shell_potential[i],
                expected
            );
        }
    }

    #[test]
    fn twobody_potential_matches_finite_difference_with_atom_charge_response() {
        let q = [0.2, -0.1];
        let shell_atom = [0, 1];
        let gamma = [1.1, 0.7];
        let tau = Matrix::from_vec(2, 2, vec![0.0, 0.4, 0.4, 0.0]).unwrap();
        let q_atom = [q[0], q[1]];
        let result =
            third_order_twobody_energy_potential(&q, &q_atom, &shell_atom, &gamma, &tau).unwrap();
        let h = 1.0e-6;
        let mut plus = q;
        let mut minus = q;
        plus[0] += h;
        minus[0] -= h;
        let plus_atom = [plus[0], plus[1]];
        let minus_atom = [minus[0], minus[1]];
        let e_plus =
            third_order_twobody_energy_potential(&plus, &plus_atom, &shell_atom, &gamma, &tau)
                .unwrap()
                .energy;
        let e_minus =
            third_order_twobody_energy_potential(&minus, &minus_atom, &shell_atom, &gamma, &tau)
                .unwrap()
                .energy;
        assert!(((e_plus - e_minus) / (2.0 * h) - result.shell_potential[0]).abs() < 1.0e-10);
    }

    #[test]
    fn twobody_tau_gradient_matches_finite_difference() {
        let q = [0.2, -0.1];
        let shell_atom = [0, 1];
        let gamma = [1.1, 0.7];
        let tau = Matrix::from_vec(2, 2, vec![0.0, 0.4, 0.4, 0.0]).unwrap();
        let dtau = Matrix::from_vec(2, 2, vec![0.0, 0.2, 0.2, 0.0]).unwrap();
        let q_atom = [q[0], q[1]];
        let result = third_order_twbody_energy_potential_gradient_test_helper(
            &q,
            &q_atom,
            &shell_atom,
            &gamma,
            &tau,
            &dtau,
        );
        assert!(result < 1.0e-10);
    }

    #[test]
    fn twobody_potential_gradient_matches_finite_difference() {
        let q = [0.2, -0.1];
        let shell_atom = [0, 1];
        let gamma = [1.1, 0.7];
        let tau = Matrix::from_vec(2, 2, vec![0.0, 0.4, 0.4, 0.0]).unwrap();
        let dtau = Matrix::from_vec(2, 2, vec![0.0, 0.2, 0.2, 0.0]).unwrap();
        let q_atom = [q[0], q[1]];
        let adjoint = [0.3, -0.2];
        let gradient = third_order_twobody_potential_gradient(
            &q,
            &q_atom,
            &shell_atom,
            &gamma,
            &tau,
            &adjoint,
            std::slice::from_ref(&dtau),
        )
        .unwrap();
        let h = 1.0e-6;
        let plus = Matrix::from_vec(
            2,
            2,
            tau.data()
                .iter()
                .zip(dtau.data().iter())
                .map(|(t, dt)| t + h * dt)
                .collect(),
        )
        .unwrap();
        let minus = Matrix::from_vec(
            2,
            2,
            tau.data()
                .iter()
                .zip(dtau.data().iter())
                .map(|(t, dt)| t - h * dt)
                .collect(),
        )
        .unwrap();
        let v_plus = third_order_twobody_energy_potential(&q, &q_atom, &shell_atom, &gamma, &plus)
            .unwrap()
            .shell_potential;
        let v_minus =
            third_order_twobody_energy_potential(&q, &q_atom, &shell_atom, &gamma, &minus)
                .unwrap()
                .shell_potential;
        let l_plus = adjoint
            .iter()
            .zip(v_plus.iter())
            .map(|(a, v)| a * v)
            .sum::<f64>();
        let l_minus = adjoint
            .iter()
            .zip(v_minus.iter())
            .map(|(a, v)| a * v)
            .sum::<f64>();
        assert!(((l_plus - l_minus) / (2.0 * h) - gradient[0]).abs() < 1.0e-10);
    }

    fn third_order_twbody_energy_potential_gradient_test_helper(
        q: &[f64],
        q_atom: &[f64],
        shell_atom: &[usize],
        gamma: &[f64],
        tau: &Matrix,
        dtau: &Matrix,
    ) -> f64 {
        let result = third_order_twobody_energy_potential_gradient(
            q,
            q_atom,
            shell_atom,
            gamma,
            tau,
            std::slice::from_ref(dtau),
        )
        .unwrap();
        let h = 1.0e-6;
        let plus = Matrix::from_vec(
            2,
            2,
            tau.data()
                .iter()
                .zip(dtau.data().iter())
                .map(|(t, dt)| t + h * dt)
                .collect(),
        )
        .unwrap();
        let minus = Matrix::from_vec(
            2,
            2,
            tau.data()
                .iter()
                .zip(dtau.data().iter())
                .map(|(t, dt)| t - h * dt)
                .collect(),
        )
        .unwrap();
        let e_plus = third_order_twobody_energy_potential(q, q_atom, shell_atom, gamma, &plus)
            .unwrap()
            .energy;
        let e_minus = third_order_twobody_energy_potential(q, q_atom, shell_atom, gamma, &minus)
            .unwrap()
            .energy;
        ((e_plus - e_minus) / (2.0 * h) - result.gradient_components[0]).abs()
    }

    // --- Live V140 tau3 (r,h) derivatives: FD unit tests. ------------------

    #[test]
    fn tau3_offsite_value_matches_build_charge_tau3_formula() {
        // The formula helper must reproduce the builder's inline value:
        //   u = r/h; x = DECAY*u; tau = PREF*u*exp(-x)*(1 - 0.5*x).
        for &(r, h) in &[(2.4f64, 0.9f64), (3.7, 1.3), (1.6, 0.55)] {
            let u = r / h;
            let x = TAU3_OFFSITE_DECAY * u;
            let expected = TAU3_OFFSITE_PREF * u * (-x).exp() * (1.0 - 0.5 * x);
            assert!((tau3_offsite_value(r, h) - expected).abs() < 1.0e-14);
        }
    }

    #[test]
    fn tau3_offsite_first_derivatives_match_finite_difference() {
        let step = 1.0e-6;
        for &(r, h) in &[(2.4f64, 0.9f64), (3.7, 1.3), (1.6, 0.55)] {
            // d tau / dr at fixed h.
            let fd_r =
                (tau3_offsite_value(r + step, h) - tau3_offsite_value(r - step, h)) / (2.0 * step);
            assert!(
                (fd_r - tau3_offsite_deriv_r_h(r, h)).abs() < 1.0e-6 * (1.0 + fd_r.abs()),
                "d_tau/dr({r},{h}): analytic {} vs fd {fd_r}",
                tau3_offsite_deriv_r_h(r, h)
            );
            // d tau / dh at fixed r.
            let fd_h =
                (tau3_offsite_value(r, h + step) - tau3_offsite_value(r, h - step)) / (2.0 * step);
            assert!(
                (fd_h - tau3_offsite_deriv_h(r, h)).abs() < 1.0e-6 * (1.0 + fd_h.abs()),
                "d_tau/dh({r},{h}): analytic {} vs fd {fd_h}",
                tau3_offsite_deriv_h(r, h)
            );
        }
    }

    #[test]
    fn tau3_offsite_second_derivatives_match_finite_difference() {
        let step = 1.0e-5;
        for &(r, h) in &[(2.4f64, 0.9f64), (3.7, 1.3), (1.6, 0.55)] {
            // d2 tau / dr2 via central diff of d tau / dr.
            let fd_rr = (tau3_offsite_deriv_r_h(r + step, h) - tau3_offsite_deriv_r_h(r - step, h))
                / (2.0 * step);
            assert!(
                (fd_rr - tau3_offsite_deriv2_r_h(r, h)).abs() < 1.0e-5 * (1.0 + fd_rr.abs()),
                "d2_tau/dr2({r},{h}): analytic {} vs fd {fd_rr}",
                tau3_offsite_deriv2_r_h(r, h)
            );
            // d2 tau / dh2 via central diff of d tau / dh.
            let fd_hh = (tau3_offsite_deriv_h(r, h + step) - tau3_offsite_deriv_h(r, h - step))
                / (2.0 * step);
            assert!(
                (fd_hh - tau3_offsite_deriv2_h(r, h)).abs() < 1.0e-5 * (1.0 + fd_hh.abs()),
                "d2_tau/dh2({r},{h}): analytic {} vs fd {fd_hh}",
                tau3_offsite_deriv2_h(r, h)
            );
            // d2 tau / dr dh via central diff of d tau / dr in the h direction.
            let fd_rh = (tau3_offsite_deriv_r_h(r, h + step) - tau3_offsite_deriv_r_h(r, h - step))
                / (2.0 * step);
            assert!(
                (fd_rh - tau3_offsite_deriv_r_deriv_h(r, h)).abs() < 1.0e-5 * (1.0 + fd_rh.abs()),
                "d2_tau/dr_dh({r},{h}): analytic {} vs fd {fd_rh}",
                tau3_offsite_deriv_r_deriv_h(r, h)
            );
        }
    }

    #[test]
    fn tau3_onsite_derivatives_match_finite_difference() {
        let step = 1.0e-6;
        for &h in &[0.6f64, 1.1, 0.42] {
            let fd_h = (tau3_onsite_value(h + step) - tau3_onsite_value(h - step)) / (2.0 * step);
            assert!((fd_h - tau3_onsite_deriv_h(h)).abs() < 1.0e-9);
            let fd_hh =
                (tau3_onsite_deriv_h(h + step) - tau3_onsite_deriv_h(h - step)) / (2.0 * step);
            assert!((fd_hh - tau3_onsite_deriv2_h(h)).abs() < 1.0e-9);
        }
    }
}

/// the generic charge value paths bit-identity references (design §1.6(b)): the pre-genericization
/// `f64` bodies of every value function genericized in this file, moved here
/// VERBATIM, plus the 1000-point `to_bits` comparisons against the generic
/// bodies instantiated at `T = f64`. Delete in retiring the legacy dual numbers.
#[cfg(test)]
mod legacy {
    use super::{TAU3_OFFSITE_DECAY, TAU3_OFFSITE_PREF, TAU3_ONSITE_COEFF};

    pub(super) fn third_order_onsite_energy(q: f64, gamma3: f64) -> f64 {
        gamma3 * q.powi(3) / 3.0
    }

    pub(super) fn third_order_onsite_potential(q: f64, gamma3: f64) -> f64 {
        gamma3 * q * q
    }

    pub(super) fn gamma3_offsite(r: f64, ui: f64, uj: f64, k3: f64, kx: f64) -> f64 {
        let h = 0.5 * (ui + uj);
        k3 * h * h * r * (-kx * h * r).exp()
    }

    pub(super) fn tau3_i_offsite(r: f64, ui: f64, uj: f64, k3: f64, kx: f64) -> f64 {
        let h = 0.5 * (ui + uj);
        0.5 * k3 * r * (-kx * h * r).exp() * (2.0 * h - kx * r * h * h)
    }

    pub(super) fn gamma3_onsite(ui: f64, uj: f64) -> f64 {
        2.0 / (1.0 / ui + 1.0 / uj)
    }

    pub(super) fn tau3_i_onsite(ui: f64, uj: f64) -> f64 {
        2.0 * uj * uj / (ui + uj).powi(2)
    }

    pub(super) fn tau3_j_onsite(ui: f64, uj: f64) -> f64 {
        2.0 * ui * ui / (ui + uj).powi(2)
    }

    fn tau3_offsite_g(u: f64) -> f64 {
        let d = TAU3_OFFSITE_DECAY;
        let x = d * u;
        u * (-x).exp() * (1.0 - 0.5 * x)
    }

    pub(super) fn tau3_offsite_value(r: f64, h: f64) -> f64 {
        if r <= 0.0 || h <= 0.0 {
            return 0.0;
        }
        TAU3_OFFSITE_PREF * tau3_offsite_g(r / h)
    }

    pub(super) fn tau3_onsite_value(h: f64) -> f64 {
        -TAU3_ONSITE_COEFF * h * h
    }

    const GRID: usize = 1000;

    /// `i/999` on the fixed grid, and two decorrelated companions.
    fn unit(i: usize) -> (f64, f64, f64) {
        let u = i as f64 / (GRID - 1) as f64;
        let v = (u * 0.618_033_988_749_895 * 37.0).fract();
        let w = (u * 0.414_213_562_373_095 * 53.0).fract();
        (u, v, w)
    }

    fn assert_bits(what: &str, i: usize, new: f64, old: f64) {
        assert_eq!(
            new.to_bits(),
            old.to_bits(),
            "{what}: bit drift at grid point {i}: generic {new:e} vs legacy {old:e}"
        );
    }

    /// 1000 points spanning the physical domain of every argument: shell
    /// charges `q ∈ [−2, 2]`, shell-pair distances `r ∈ [0.2, 14]` bohr and
    /// shell hardnesses `U, h ∈ [0.05, 1.25]` a.u. Every 250th point drives
    /// `tau3_offsite_value` onto its `r ≤ 0` constant branch.
    #[test]
    fn thirdorder_value_kernels_are_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v, w) = unit(i);
            let q = -2.0 + 4.0 * u;
            let r = if i % 250 == 0 { -0.5 } else { 0.2 + 13.8 * v };
            let ui = 0.05 + 1.2 * v;
            let uj = 0.05 + 1.2 * w;
            let gamma3 = 0.02 + 0.9 * w;
            let k3 = 0.1 + 2.0 * u;
            let kx = 0.2 + 1.5 * w;

            assert_bits(
                "third_order_onsite_energy",
                i,
                super::third_order_onsite_energy(q, gamma3),
                third_order_onsite_energy(q, gamma3),
            );
            assert_bits(
                "third_order_onsite_potential",
                i,
                super::third_order_onsite_potential(q, gamma3),
                third_order_onsite_potential(q, gamma3),
            );
            assert_bits(
                "gamma3_offsite",
                i,
                super::gamma3_offsite(r, ui, uj, k3, kx),
                gamma3_offsite(r, ui, uj, k3, kx),
            );
            assert_bits(
                "tau3_i_offsite",
                i,
                super::tau3_i_offsite(r, ui, uj, k3, kx),
                tau3_i_offsite(r, ui, uj, k3, kx),
            );
            assert_bits(
                "tau3_j_offsite",
                i,
                super::tau3_j_offsite(r, ui, uj, k3, kx),
                tau3_i_offsite(r, ui, uj, k3, kx),
            );
            assert_bits(
                "gamma3_onsite",
                i,
                super::gamma3_onsite(ui, uj),
                gamma3_onsite(ui, uj),
            );
            assert_bits(
                "tau3_i_onsite",
                i,
                super::tau3_i_onsite(ui, uj),
                tau3_i_onsite(ui, uj),
            );
            assert_bits(
                "tau3_j_onsite",
                i,
                super::tau3_j_onsite(ui, uj),
                tau3_j_onsite(ui, uj),
            );

            // Every 125th point that is NOT one of the `r <= 0` points drives
            // the OTHER disjunct of `tau3_offsite_value`'s guard, `h <= 0`.
            // The original grid never reached it: `h = 2/(1/ui + 1/uj) > 0`
            // for every `(ui, uj)` on it, so half the guard was untested
            //.
            let h = if i % 125 == 0 && i % 250 != 0 {
                -super::gamma3_onsite(ui, uj)
            } else {
                super::gamma3_onsite(ui, uj)
            };
            assert_bits(
                "tau3_offsite_value",
                i,
                super::tau3_offsite_value(r, h),
                tau3_offsite_value(r, h),
            );
            assert_bits(
                "tau3_onsite_value",
                i,
                super::tau3_onsite_value(h),
                tau3_onsite_value(h),
            );
        }
    }
}
