// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular wrapper for the OFX (onsite two-electron exchange) frozen-density
//! Cartesian Hessian.
//!
//! The g-xTB onsite Fock exchange energy is `E = E_OFX(P_tilde, lambda)` with the
//! symmetric dual density `P_tilde = 1/2 (P S + S P)` (SI Eq. 156) and the onsite
//! coupling `lambda` (SI Eq. 43/155). The per-term math -- the dual-density
//! adjoint reuse that maps `d2E/dS2` onto the production OFX evaluator
//! `onsite_ofx_energy_fock_adjoint` -- already lives, FD-validated, in
//! [`crate::hessian::frozen::ofx_frozen_density_hessian`] (and the open-shell
//! sibling `ofx_frozen_density_hessian_unrestricted`). What was missing was the
//! MOLECULAR glue that drives those kernels from a real converged
//! [`crate::calculator::ElectronicState`] plus a shared
//! [`RawOverlapHessianContext`], WITHOUT materializing the
//! `[3N][3N]` tensor of `nao x nao` overlap second derivatives `d2S`.
//!
//! This module is the OFX sibling of
//! [`crate::hessian::frozen::mfx_molecular_frozen_density_hessian`]: it uses the
//! same efficient CONTRACT path for the only `d2S` piece (one call to
//! [`RawOverlapHessianContext::contract`]) and reuses the production OFX evaluator
//! for the overlap kernel cross, so the assembled Hessian is bit-for-bit the same
//! kernel as the SCF exchange. It never re-derives the OFX signs/coefficients.
//!
//! ## Math (fixed density `P`, geometry-frozen `lambda`)
//!
//! `E` is QUADRATIC in `S` at fixed `P` (through `P_tilde`, which is linear in `S`)
//! and LINEAR in `lambda`. With the dual-density chain
//! `D(X) = 1/2 (P X + X P) =` [`crate::formula::symmetric_dual_density`]`(P, X)`,
//! the array kernel's structure is
//! `H_ab = D(V) : S_ab + lambda_adjoint : lambda_ab + S_a^T (M_SS S_b)
//!         + D(V_{lambda,b}) : S_a + D(V_{lambda,a}) : S_b`
//! with `V = dE/dP_tilde` the dual Fock, `M_SS Z = D(Lambda . D(Z))` the overlap
//! kernel, and `lambda_a`/`lambda_ab` the coupling geometry derivatives.
//!
//! Here `lambda` is carried FROZEN (`lambda_a = lambda_ab = 0`, see the
//! lambda-geometry note below), so every `lambda`-channel term drops out and the
//! molecular assembly reduces to the two overlap pieces:
//! - `v_S : d2S` with `v_S = D(V)` (symmetric) -- folded into ONE
//!   `context.contract(v_S)` (the raw-overlap `d2S` provider; identical trick to
//!   the MFX `v_S:d2S` and the H0 `f*S_tilde_ab` terms), and
//! - the S-S kernel cross `sum_ab frobenius(S_a, M_SS S_b)`, `M_SS` reused from the
//!   production OFX evaluator per coordinate.
//!
//! ## The lambda geometry dependence finding
//!
//! `lambda_ij = base_ij * (1 - 1/2 (q_i kq_i + q_j kq_j))`
//! ([`crate::integrals::build_dynamic_ofx_lambda`]). The `base`
//! (`alpha * one_center_exchange_integral(Z, l_i, l_j)`,
//! [`crate::integrals::build_ofx_lambda`]) is a pure ELEMENT/angular-momentum
//! parameter -- geometry-INDEPENDENT. The dynamic factor depends on the SCF shell
//! CHARGES `q`, which are a DENSITY-response quantity. Production stores
//! `state.ofx_lambda_derivatives = Vec::new()` (empty) and its gradient
//! (`calculator/assembly.rs`) adds a lambda-derivative term ONLY when that buffer
//! is non-empty -- i.e. production's own energy/gradient treats OFX `lambda` as
//! geometry-frozen. So the FROZEN-density OFX Hessian, consistently, freezes
//! `lambda`: the geometry response of `lambda` enters only through `dP/dR` (the SCF
//! charges) and therefore belongs to the CPSCF density-relaxation layer, not to
//! this frozen-density term. We pass zero `lambda` derivatives and report it.
//!
//! ## CPSCF extensibility
//!
//! The overlap kernel action `M_SS Z = D(onsite_ofx_energy_fock_adjoint(l_of,
//! D(Z), lambda).dual_fock)` implemented here (via the `overlap_kernel_action`
//! closure) IS the OFX exchange kernel `K = dF/dP` contracted through the dual
//! chain -- exactly the action a future OFX CPSCF right-hand side / on-the-fly
//! Fock build reuses. The wrapper takes explicit molecular inputs (a
//! `&RawOverlapHessianContext`, the frozen density, the state overlap / coupling /
//! angular-momentum map, and the overlap first derivatives) so the top-level
//! assembler (`frozen_total.rs`) can call it with one line, and so the same inputs
//! feed the density-relaxation path unchanged.

use crate::error::{GxtbError, Result};
use crate::formula::{onsite_ofx_energy_fock_adjoint, symmetric_dual_density};
use crate::hessian::overlap::RawOverlapHessianContext;
use crate::matrix::Matrix;

/// Frobenius inner product `sum_munu A_munu B_munu` of two equally shaped
/// matrices. Local copy (the `frozen.rs` one is module-private) so this file stays
/// self-contained and additive.
fn frobenius_contract(a: &Matrix, b: &Matrix) -> f64 {
    // Flat slice dot (row-major, equal shape) — SIMD auto-vectorizable, no
    // per-element bounds checks; this sits in the O(ndof²) OFX cross-term loop.
    let (a, b) = (a.data(), b.data());
    debug_assert_eq!(a.len(), b.len());
    let n = a.len().min(b.len());
    let mut sum = 0.0;
    for i in 0..n {
        sum += a[i] * b[i];
    }
    sum
}

/// The OFX **lambda charge channel** at frozen density: the dynamic coupling
/// `lambda_ij = base_ij (1 - 1/2 (q_sh(i) kq_i + q_sh(j) kq_j))`
/// ([`crate::integrals::build_dynamic_ofx_lambda`]) still MOVES at fixed `P`,
/// because the shell Mulliken charges respond to the moving overlap
/// (`dq_sh = -Tr_mask(P S_a)`). This bundles the inputs for that channel.
///
/// Completeness conditions (verified, not assumed):
/// - `base` is GEOMETRY-INDEPENDENT (`alpha * onecx` one-center element/l
///   constants), so there are NO `dbase/dR x dq` cross terms and the only
///   geometry dependence of `lambda` at fixed `P` is through `q(S(R))`;
/// - `lambda` is LINEAR in `q` (`d2lambda/dq2 = 0`), so
///   `d2lambda_ab = sum_t (dlambda/dq_t) d2q_t[a,b]` exactly;
/// - `E_OFX` is LINEAR in `lambda` (`E_lambdalambda = 0`), so no
///   `dlambda (x) dlambda` outer-curvature term exists; the S-lambda mixed
///   crosses are handled by the kernel-mirror `adj_slam` terms below and the
///   `lambda_ab` term by the LOW-RANK contraction
///   `sum_t (v_lambda : dlambda/dq_t) * d2q_t[a,b]` -- added exactly ONCE here
///   (the array kernel's `d2lambda` argument stays conceptually zero).
pub(crate) struct OfxLambdaChargeChannel<'a> {
    /// Charge-independent base coupling `alpha*onecx` (`state.ofx_lambda_base`),
    /// `nao x nao`, block-constant within shell pairs.
    pub base: &'a Matrix,
    /// Per-AO exchange charge-coupling scale `kq = pg_fock_kq(l)`
    /// (`state.ofx_kq`), length `nao`. PER-AO: `kq_i` and `kq_j` differ in general.
    pub kq: &'a [f64],
    /// AO -> shell map in the SAME shell order as `dq_shell`/`d2q_shell`
    /// (the charge-basis `context.ao_shell()`; production built `lambda` with the
    /// same `build_shell_basis` ordering).
    pub ao_shell: &'a [usize],
    /// Frozen-P shell Mulliken charge first derivatives `dq_sh/dR_a`,
    /// `[nshell][3N]` (charge convention `q = ref - pop`, `dq = -Tr_mask(P S_a)`).
    pub dq_shell: &'a [Vec<f64>],
    /// Frozen-P shell Mulliken charge second derivatives, one `3N x 3N` per shell.
    pub d2q_shell: &'a [Matrix],
}

impl OfxLambdaChargeChannel<'_> {
    /// `dlambda/dR_dof` at frozen `P` (per-AO, mirroring
    /// `build_dynamic_ofx_lambda` differentiated in `q`):
    /// `dlambda_ij = -1/2 base_ij (kq_i dq_sh(i),dof + kq_j dq_sh(j),dof)`.
    fn lambda_first_derivative(&self, dof: usize) -> Matrix {
        let nao = self.base.nrows();
        let mut dlambda = Matrix::zeros(nao, nao);
        for i in 0..nao {
            let dq_i = self.dq_shell[self.ao_shell[i]][dof];
            for j in 0..nao {
                let base = self.base[(i, j)];
                if base == 0.0 {
                    continue;
                }
                let dq_j = self.dq_shell[self.ao_shell[j]][dof];
                dlambda[(i, j)] = -0.5 * base * (self.kq[i] * dq_i + self.kq[j] * dq_j);
            }
        }
        dlambda
    }

    /// The shell charge potential of the lambda channel:
    /// `v_t = v_lambda : dlambda/dq_t
    ///      = sum_ij v_lambda_ij (-1/2 base_ij)(kq_i d_sh(i),t + kq_j d_sh(j),t)`,
    /// the per-AO analogue of the production
    /// [`crate::integrals::dynamic_ofx_lambda_response_potential`] (same
    /// elementwise `dE = sum_ij adj_ij dlambda_ij` inner-product convention as the
    /// kernel's `lambda_adjoint`; pinned by the lambda-only FD unit test below).
    fn lambda_charge_potential(&self, lambda_adjoint: &Matrix, nshell: usize) -> Vec<f64> {
        let nao = self.base.nrows();
        let mut potential = vec![0.0; nshell];
        for i in 0..nao {
            for j in 0..nao {
                let adj = lambda_adjoint[(i, j)];
                if adj == 0.0 {
                    continue;
                }
                let base = self.base[(i, j)];
                if base == 0.0 {
                    continue;
                }
                let pref = -0.5 * adj * base;
                potential[self.ao_shell[i]] += pref * self.kq[i];
                potential[self.ao_shell[j]] += pref * self.kq[j];
            }
        }
        potential
    }
}

/// Assemble the closed-shell OFX overlap Hessian for ONE density matrix `p` (the
/// per-spin building block), returning the `3N x 3N` contribution
/// `H_ab = v_S : d2S_ab + sum frobenius(S_a, M_SS S_b)` with `lambda` FROZEN.
///
/// This is the efficient CONTRACT-path core shared by the closed-shell entry and
/// the three per-density solves of the open-shell combination. Its two pieces are
/// exactly the two overlap terms of [`crate::hessian::frozen::ofx_frozen_density_hessian`]
/// with the (frozen) `lambda` channel removed; every OFX coefficient/sign comes
/// from the production [`onsite_ofx_energy_fock_adjoint`], so no kernel is
/// re-derived.
///
/// - `v_S = D(V)`, `V = onsite_ofx_energy_fock_adjoint(l_of, D(P S+S P side), lambda).dual_fock`,
///   `D(X) = symmetric_dual_density(p, X)`. `v_S` is symmetric; `context.contract`
///   symmetrizes its weight, so `context.contract(v_S)` equals
///   `frobenius(v_S, d2S[a][b])` summed over the raw `d2S` -- the ONLY `d2S` piece,
///   with no materialized `[3N][3N]` tensor.
/// - `adj_ss[b] = M_SS S_b = D(Lambda . D(S_b))` (the OFX overlap kernel applied to
///   the overlap derivative `S_b`); `H_ab += frobenius(S_a, adj_ss[b])`. `M_SS` is
///   symmetric, so this is symmetric in `(a,b)`.
fn ofx_overlap_hessian_single(
    context: &RawOverlapHessianContext,
    p: &Matrix,
    overlap: &Matrix,
    lambda: &Matrix,
    l_of: &[usize],
    ds_dr: &[Matrix],
    lambda_channel: Option<&OfxLambdaChargeChannel<'_>>,
) -> Result<Matrix> {
    let ndof = ds_dr.len();

    // The overlap kernel action M_SS Z = D( Lambda . D(Z) ), reusing the production
    // OFX evaluator for the inner Lambda action. This IS the CPSCF OFX K action.
    let overlap_kernel_action = |z: &Matrix| -> Result<Matrix> {
        let dual_z = symmetric_dual_density(p, z)?;
        let inner = onsite_ofx_energy_fock_adjoint(l_of, &dual_z, lambda)?.dual_fock;
        symmetric_dual_density(p, &inner)
    };

    // Reference adjoints at (P, S): v_S = dE/dS = D(dE/dP_tilde); v_lambda = dE/dlambda.
    let dual = symmetric_dual_density(p, overlap)?;
    let reference = onsite_ofx_energy_fock_adjoint(l_of, &dual, lambda)?;
    let v_s = symmetric_dual_density(p, &reference.dual_fock)?;

    // Per-coordinate S-S kernel action adj_ss[b] = M_SS S_b, and (when the lambda
    // charge channel is active) the S-lambda mixed action
    // adj_slam[b] = D( dE/dP_tilde |_{lambda = dlambda_b} ) -- E is LINEAR in
    // lambda, so evaluating the adjoint AT dlambda_b IS the lambda-directional
    // derivative (mirrors the array kernel's `adj_slam`).
    let mut adj_ss = Vec::with_capacity(ndof);
    let mut adj_slam: Vec<Matrix> = Vec::new();
    for (b, derivative) in ds_dr.iter().enumerate() {
        adj_ss.push(overlap_kernel_action(derivative)?);
        if let Some(channel) = lambda_channel {
            let dlambda_b = channel.lambda_first_derivative(b);
            let mixed = onsite_ofx_energy_fock_adjoint(l_of, &dual, &dlambda_b)?.dual_fock;
            adj_slam.push(symmetric_dual_density(p, &mixed)?);
        }
    }

    // v_S : d2S -- the ONLY d2S piece, via the raw-overlap contract (no
    // materialized [3N][3N] nao x nao d2S). v_S is symmetric; contract symmetrizes.
    let mut hessian = context.contract(&v_s)?;

    // S-S kernel cross frobenius(S_a, M_SS S_b), matching the array kernel's term.
    for a in 0..ndof {
        for (b, adj) in adj_ss.iter().enumerate() {
            hessian[(a, b)] += frobenius_contract(&ds_dr[a], adj);
        }
    }

    if let Some(channel) = lambda_channel {
        // S-lambda mixed crosses (both orderings), mirroring the array kernel:
        // H_ab += S_a : adj_slam[b] + S_b : adj_slam[a].
        for a in 0..ndof {
            for b in 0..ndof {
                hessian[(a, b)] += frobenius_contract(&ds_dr[a], &adj_slam[b])
                    + frobenius_contract(&ds_dr[b], &adj_slam[a]);
            }
        }
        // lambda_ab term, LOW-RANK (lambda linear in q; base geometry-independent):
        // H_ab += v_lambda : d2lambda_ab = sum_t (v_lambda : dlambda/dq_t) d2q_t[a,b].
        // Added exactly ONCE here (the kernel's d2lambda stays zero -- no double count).
        let nshell = channel.d2q_shell.len();
        let potential = channel.lambda_charge_potential(&reference.lambda_adjoint, nshell);
        for (t, v_t) in potential.iter().enumerate() {
            if *v_t == 0.0 {
                continue;
            }
            let d2q = &channel.d2q_shell[t];
            for a in 0..ndof {
                for b in 0..ndof {
                    hessian[(a, b)] += v_t * d2q[(a, b)];
                }
            }
        }
    }
    Ok(hessian)
}

/// Molecular **OFX** (onsite two-electron Fock exchange) frozen-density Cartesian
/// Hessian (`3N x 3N`) -- a single-call, EFFICIENT-contract-path wrapper over the
/// per-term OFX math of [`crate::hessian::frozen::ofx_frozen_density_hessian`], so
/// the top-level assembler (`frozen_total.rs`) can wire OFX with one call while
/// never materializing the `[3N][3N]` tensor of `nao x nao` overlap second
/// derivatives `d2S`. Sibling of
/// [`crate::hessian::frozen::mfx_molecular_frozen_density_hessian`].
///
/// The OFX energy `E = E_OFX(P_tilde, lambda)`, `P_tilde = 1/2(P S + S P)`, is
/// QUADRATIC in `S` and LINEAR in `lambda`; with `lambda` frozen (see the
/// lambda-geometry note in the module docs and below), the frozen-density second
/// derivative is the two overlap pieces assembled by [`ofx_overlap_hessian_single`]:
/// the `v_S : d2S` contract and the S-S kernel cross. No new four-index exchange
/// integral is built.
///
/// Inputs (all straight from the converged state and the shared context):
/// - `context`: the raw-overlap Hessian context built with the SAME `scf_options`
///   that produced the state, giving `context.contract` (the `d2S` provider); the
///   OFX overlap kernel lives entirely in AO space, so unlike MFX no shell mapping
///   is needed here;
/// - `density` = frozen `P` (`state.density`), `overlap` = `S` (`state.overlap`),
///   each `nao x nao`. `overlap` MUST be the RAW overlap the state's
///   `ofx_dual_density` was built from (`symmetric_dual_density(P, S)`), which is
///   exactly `state.overlap` (see `integrals/cycle_build.rs`);
/// - `lambda` = the onsite OFX coupling (`state.ofx_lambda`, the post-SCF dynamic
///   charge-scaled coupling matching the production energy path), `nao x nao`;
/// - `l_of` = the per-AO angular momentum map (`state.ofx_angular_momenta`), length
///   `nao`;
/// - `ds_dr` = `S_a` (`state.overlap_derivatives`), a `Vec` of `nao x nao`, length
///   `3N`.
///
/// **lambda is carried FROZEN** (`lambda_a = lambda_ab = 0`). `lambda`'s only
/// geometry dependence is through the SCF shell charges (`base` is a pure element
/// parameter), a density-response quantity; production stores no OFX `lambda`
/// derivatives and treats `lambda` as geometry-frozen in its energy/gradient, so
/// this frozen-density term does the same and defers the `lambda` charge-response
/// to CPSCF. See the module docs.
///
/// **Restriction.** Closed shell: `density` is the TOTAL `P`, matching the
/// production `onsite_ofx_energy_fock(l_of, symmetric_dual_density(P_total, S),
/// lambda)`. For open shell use
/// [`ofx_molecular_frozen_density_hessian_unrestricted`], which combines the three
/// per-density Hessians `2(H[Pa]+H[Pb]) - H[P_total]`.
///
/// Cost: `O(3N * nao^3)` for the `3N` kernel-action solves plus one
/// `context.contract`; the `3N` stack of `nao x nao` `adj_ss` matrices is the
/// memory peak -- far below the `(3N)^2 * nao^2` a materialized `d2S` would cost.
pub(crate) fn ofx_molecular_frozen_density_hessian(
    context: &RawOverlapHessianContext,
    density: &Matrix,
    overlap: &Matrix,
    lambda: &Matrix,
    l_of: &[usize],
    ds_dr: &[Matrix],
) -> Result<Matrix> {
    validate_inputs(context, density, overlap, lambda, l_of, ds_dr)?;
    ofx_overlap_hessian_single(context, density, overlap, lambda, l_of, ds_dr, None)
}

/// Closed-shell molecular OFX frozen-density Hessian WITH the lambda charge
/// channel: everything [`ofx_molecular_frozen_density_hessian`] assembles PLUS the
/// frozen-P response of the dynamic coupling `lambda(q(P, S(R)))` -- the S-lambda
/// mixed crosses and the low-rank `v_lambda : d2lambda` term (see
/// [`OfxLambdaChargeChannel`] for the completeness conditions). This is the
/// production-complete frozen `L` block for OFX: the production GRADIENT carries
/// the same channel through `dynamic_ofx_lambda_response_potential` +
/// `add_mulliken_shell_overlap_response_gradient`, so the frozen Jacobian of that
/// gradient needs it too.
pub(crate) fn ofx_molecular_frozen_density_hessian_with_lambda(
    context: &RawOverlapHessianContext,
    density: &Matrix,
    overlap: &Matrix,
    lambda: &Matrix,
    l_of: &[usize],
    ds_dr: &[Matrix],
    lambda_channel: &OfxLambdaChargeChannel<'_>,
) -> Result<Matrix> {
    validate_inputs(context, density, overlap, lambda, l_of, ds_dr)?;
    ofx_overlap_hessian_single(
        context,
        density,
        overlap,
        lambda,
        l_of,
        ds_dr,
        Some(lambda_channel),
    )
}

/// Unrestricted (open-shell) molecular **OFX** frozen-density Hessian:
/// `2(H_OFX[Pa] + H_OFX[Pb]) - H_OFX[Pa+Pb]`. The g-xTB exchange energy is
/// evaluated as `2(E[Pa]+E[Pb]) - E[P_total]` for open shell (the same-spin
/// exchange convention, `scf_drivers.rs`); each `E[.]` is quadratic in its density
/// and the frozen-density Hessian is linear in the energy contribution, so the
/// open-shell Hessian is the identical linear combination of the three per-density
/// frozen-density Hessians. Mirrors
/// [`crate::hessian::frozen::ofx_frozen_density_hessian_unrestricted`] but through
/// the efficient contract path (one `context.contract` per density). `lambda` is a
/// shared exchange coupling, carried frozen for every spin (see the module docs).
///
/// Arguments match [`ofx_molecular_frozen_density_hessian`] except the frozen
/// density is split into `alpha_density` / `beta_density`
/// (`state.alpha_density` / `state.beta_density`); the total `P = Pa + Pb` is
/// formed internally.
pub(crate) fn ofx_molecular_frozen_density_hessian_unrestricted(
    context: &RawOverlapHessianContext,
    alpha_density: &Matrix,
    beta_density: &Matrix,
    overlap: &Matrix,
    lambda: &Matrix,
    l_of: &[usize],
    ds_dr: &[Matrix],
) -> Result<Matrix> {
    validate_inputs(context, alpha_density, overlap, lambda, l_of, ds_dr)?;
    let nao = alpha_density.nrows();
    if beta_density.nrows() != nao || beta_density.ncols() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "OFX molecular frozen-density Hessian beta density".to_string(),
            expected: format!("{nao}x{nao}"),
            actual: format!("{}x{}", beta_density.nrows(), beta_density.ncols()),
        });
    }
    let mut total = alpha_density.clone();
    total.add_assign(beta_density)?;

    // The lambda charge channel is deferred on the open-shell path (Phase B: the
    // dq_sh drivers come from the TOTAL density and the channel applies linearly
    // to the 2(H[Pa]+H[Pb]) - H[P_total] combination).
    let alpha =
        ofx_overlap_hessian_single(context, alpha_density, overlap, lambda, l_of, ds_dr, None)?;
    let beta =
        ofx_overlap_hessian_single(context, beta_density, overlap, lambda, l_of, ds_dr, None)?;
    let total = ofx_overlap_hessian_single(context, &total, overlap, lambda, l_of, ds_dr, None)?;

    // 2(H[Pa]+H[Pb]) - H[P_total].
    let mut result = alpha;
    result.add_assign(&beta)?;
    let mut result = result.scaled(2.0);
    result.add_scaled_assign(&total, -1.0)?;
    Ok(result)
}

/// Shared shape validation for the OFX molecular wrappers: `density`, `overlap`,
/// `lambda` all `nao x nao` and mutually consistent with `context.nao()`, `l_of`
/// of length `nao`, and `ds_dr` of length `3N`. Keeps the two public entry points
/// terse and their error messages uniform.
fn validate_inputs(
    context: &RawOverlapHessianContext,
    density: &Matrix,
    overlap: &Matrix,
    lambda: &Matrix,
    l_of: &[usize],
    ds_dr: &[Matrix],
) -> Result<()> {
    let nao = context.nao();
    let ndof = 3 * context.nat();
    for (name, matrix) in [
        ("density", density),
        ("overlap", overlap),
        ("lambda", lambda),
    ] {
        if matrix.nrows() != nao || matrix.ncols() != nao {
            return Err(GxtbError::DimensionMismatch {
                context: format!("OFX molecular frozen-density Hessian {name}"),
                expected: format!("{nao}x{nao}"),
                actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
            });
        }
    }
    if l_of.len() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "OFX molecular frozen-density Hessian angular-momentum map".to_string(),
            expected: format!("{nao} AO angular momenta"),
            actual: format!("{} entries", l_of.len()),
        });
    }
    if ds_dr.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "OFX molecular frozen-density Hessian overlap derivatives".to_string(),
            expected: format!("{ndof} coordinate rows"),
            actual: format!("{} rows", ds_dr.len()),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::formula::{onsite_ofx_energy_fock, symmetric_dual_density};
    use crate::hessian::overlap::RawOverlapHessianContext;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    /// End-to-end validation of the MOLECULAR OFX frozen-density Hessian
    /// [`ofx_molecular_frozen_density_hessian`] against a 4-corner finite
    /// difference of the REAL production OFX energy
    /// `onsite_ofx_energy_fock(l_of, symmetric_dual_density(P, S(R')), lambda)` at a
    /// frozen density `P` and a frozen coupling `lambda` (both held at the
    /// reference; only the RAW overlap `S(R')` is rebuilt through the production
    /// `generate_scf_state` at each displaced geometry). This is exactly the
    /// energy whose Hessian the wrapper assembles: the production OFX energy uses
    /// the stored `ofx_dual_density = symmetric_dual_density(scf.density, overlap)`,
    /// and freezes `lambda` (its `ofx_lambda_derivatives` are empty), so the
    /// frozen-density + frozen-lambda reference is the faithful production term.
    ///
    /// Exercises the two helper pieces with REAL derivatives: the `v_S : d2S`
    /// piece through the raw-overlap `context.contract`, and the S-S kernel cross.
    /// Because the helper reuses the exact production
    /// `onsite_ofx_energy_fock_adjoint`, this is the decisive check that the
    /// molecular / contract-path wiring (the raw-overlap `d2S` provider, the
    /// derivative stacks, the AO-space dual chain) is threaded correctly.
    #[test]
    fn ofx_molecular_frozen_density_hessian_matches_energy_finite_difference() {
        let parameters = ParameterStore::from_path("data/parameters")
            .expect("parameters: a test that returns early when they are missing asserts nothing");
        let calc = GxtbCalculator::new(parameters);
        // Slightly distorted water (bohr): no symmetry stationary point, so every
        // mixed block is exercised (mirrors the MFX molecular FD test geometry).
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.40, 1.05],
                },
            ],
            0,
        )
        .expect("water molecule");
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;

        // Everything the helper consumes comes straight off the converged state.
        let density = state.density.as_ref().expect("density").clone();
        let overlap = state.overlap.as_ref().expect("overlap").clone();
        let lambda = state.ofx_lambda.as_ref().expect("ofx lambda").clone();
        let l_of = state
            .ofx_angular_momenta
            .as_ref()
            .expect("ofx angular momenta")
            .clone();
        let ds_dr = state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives")
            .clone();

        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("raw-overlap context");

        let analytic = ofx_molecular_frozen_density_hessian(
            &context, &density, &overlap, &lambda, &l_of, &ds_dr,
        )
        .expect("ofx molecular hessian");

        // Frozen-density, frozen-lambda OFX energy at a displaced geometry: rebuild
        // the RAW overlap S through production; P and lambda stay frozen at the
        // reference, and the dual density is rebuilt from the frozen P and the
        // displaced S -- exactly the production OFX energy path.
        let frozen_energy = |displacements: &[(usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            for &(component, delta) in displacements {
                atoms[component / 3].position[component % 3] += delta;
            }
            let displaced = Molecule::with_charge_and_multiplicity(
                atoms,
                molecule.total_charge(),
                molecule.spin_multiplicity(),
            )
            .expect("displaced molecule");
            let gen2 = calc
                .generate_scf_state(&displaced, scf_options.clone())
                .expect("displaced scf");
            let overlap2 = gen2.electronic_state.overlap.as_ref().expect("overlap2");
            let dual = symmetric_dual_density(&density, overlap2).expect("dual");
            onsite_ofx_energy_fock(&l_of, &dual, &lambda)
                .expect("ofx energy")
                .0
        };

        // Diagonal (3-point via 4-corner), same-atom cross, and inter-atom cross
        // (like the MFX molecular FD test).
        let h = 2.0e-3;
        let mut max_residual = 0.0_f64;
        for &(a, b) in &[(0usize, 0usize), (2usize, 8usize), (3usize, 7usize)] {
            let epp = frozen_energy(&[(a, h), (b, h)]);
            let epm = frozen_energy(&[(a, h), (b, -h)]);
            let emp = frozen_energy(&[(a, -h), (b, h)]);
            let emm = frozen_energy(&[(a, -h), (b, -h)]);
            let fd = (epp - epm - emp + emm) / (4.0 * h * h);
            let got = analytic[(a, b)];
            let residual = (got - fd).abs();
            max_residual = max_residual.max(residual);
            assert!(
                residual < 5.0e-4 * (1.0 + got.abs()),
                "OFX molecular frozen-density Hessian [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e} \
                 (residual {residual:.3e})"
            );
            // Symmetry of the assembled Hessian.
            assert!(
                (analytic[(a, b)] - analytic[(b, a)]).abs() < 1.0e-9,
                "OFX molecular Hessian not symmetric at [{a},{b}]"
            );
        }
        // Surface the achieved residual for the test log.
        eprintln!("OFX molecular FD max |analytic - FD| = {max_residual:.3e}");
        assert!(
            max_residual < 5.0e-4,
            "OFX molecular FD max residual {max_residual:.3e} exceeded 5e-4"
        );
    }

    /// DECISIVE lambda-channel test (v5 the foundation work): the wrapper WITH the lambda
    /// charge channel must match a 4-corner FD of the OFX energy where lambda is
    /// REBUILT at each displaced geometry from the frozen-P Mulliken charges,
    /// `E(R') = E_OFX(dual(P, S'), lambda(q(P, S')))` -- the full frozen-P energy
    /// including the lambda(q(S)) response. Also pins the `dE/dq` inner-product
    /// convention of `lambda_charge_potential` against a direct charge FD.
    #[test]
    fn ofx_lambda_charge_channel_matches_finite_difference() {
        use crate::scf::mulliken_shell_charges;
        let parameters = ParameterStore::from_path("data/parameters")
            .expect("parameters: a test that returns early when they are missing asserts nothing");
        let calc = GxtbCalculator::new(parameters);
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.40, 1.05],
                },
            ],
            0,
        )
        .expect("water molecule");
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;
        let density = state.density.as_ref().expect("density").clone();
        let overlap = state.overlap.as_ref().expect("overlap").clone();
        let lambda = state.ofx_lambda.as_ref().expect("ofx lambda").clone();
        let base = state.ofx_lambda_base.as_ref().expect("lambda base").clone();
        let kq = state.ofx_kq.as_ref().expect("ofx kq").clone();
        let l_of = state
            .ofx_angular_momenta
            .as_ref()
            .expect("ofx angular momenta")
            .clone();
        let ds_dr = state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives")
            .clone();
        let scc_ao_shell = generated.scc_potential.ao_shell.clone();
        let reference_populations = generated.scc_potential.reference_shell_populations.clone();
        let nshell = reference_populations.len();

        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("raw-overlap context");
        // The channel uses the context's AO->shell map; it must equal the scc one
        // production built lambda with (same build_shell_basis ordering).
        assert_eq!(
            context.ao_shell(),
            scc_ao_shell,
            "context vs scc AO->shell ordering mismatch"
        );
        let (dq_shell, d2q_shell) = crate::hessian::frozen_total::shell_charge_derivatives(
            &context, &density, &ds_dr, nshell,
        )
        .expect("shell charge derivatives");

        // --- (1) dE/dq convention pin -------------------------------------------
        let q0 = mulliken_shell_charges(&reference_populations, &density, &overlap, &scc_ao_shell)
            .expect("q0");
        let dual0 = symmetric_dual_density(&density, &overlap).expect("dual0");
        let adjoint = onsite_ofx_energy_fock_adjoint(&l_of, &dual0, &lambda)
            .expect("adjoint")
            .lambda_adjoint;
        let channel = OfxLambdaChargeChannel {
            base: &base,
            kq: &kq,
            ao_shell: &scc_ao_shell,
            dq_shell: &dq_shell,
            d2q_shell: &d2q_shell,
        };
        let potential = channel.lambda_charge_potential(&adjoint, nshell);
        let energy_at_q = |q: &[f64]| -> f64 {
            let lam = crate::integrals::build_dynamic_ofx_lambda(&base, &kq, &scc_ao_shell, q);
            onsite_ofx_energy_fock(&l_of, &dual0, &lam)
                .expect("ofx energy")
                .0
        };
        let eps = 1.0e-5;
        let mut max_pot_residual = 0.0_f64;
        for t in 0..nshell {
            let mut qp = q0.clone();
            qp[t] += eps;
            let mut qm = q0.clone();
            qm[t] -= eps;
            let fd = (energy_at_q(&qp) - energy_at_q(&qm)) / (2.0 * eps);
            max_pot_residual = max_pot_residual.max((potential[t] - fd).abs());
        }
        eprintln!("OFX lambda dE/dq convention: max |v_t - FD| = {max_pot_residual:.3e}");
        assert!(
            max_pot_residual < 1.0e-8,
            "lambda_charge_potential convention mismatch: {max_pot_residual:.3e}"
        );

        // --- (2) full lambda-channel Hessian vs 4-corner frozen-P energy FD ------
        let analytic = ofx_molecular_frozen_density_hessian_with_lambda(
            &context, &density, &overlap, &lambda, &l_of, &ds_dr, &channel,
        )
        .expect("ofx molecular hessian with lambda");
        let frozen_energy = |displacements: &[(usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            for &(component, delta) in displacements {
                atoms[component / 3].position[component % 3] += delta;
            }
            let displaced = Molecule::with_charge_and_multiplicity(
                atoms,
                molecule.total_charge(),
                molecule.spin_multiplicity(),
            )
            .expect("displaced molecule");
            let gen2 = calc
                .generate_scf_state(&displaced, scf_options.clone())
                .expect("displaced scf");
            let overlap2 = gen2.electronic_state.overlap.as_ref().expect("overlap2");
            // Frozen P; lambda REBUILT from the frozen-P Mulliken charges at S'.
            let q2 =
                mulliken_shell_charges(&reference_populations, &density, overlap2, &scc_ao_shell)
                    .expect("q2");
            let lam2 = crate::integrals::build_dynamic_ofx_lambda(&base, &kq, &scc_ao_shell, &q2);
            let dual = symmetric_dual_density(&density, overlap2).expect("dual");
            onsite_ofx_energy_fock(&l_of, &dual, &lam2)
                .expect("ofx energy")
                .0
        };
        let h = 2.0e-3;
        let mut max_residual = 0.0_f64;
        for &(a, b) in &[
            (0usize, 0usize),
            (2usize, 8usize),
            (3usize, 7usize),
            (1usize, 4usize),
        ] {
            let epp = frozen_energy(&[(a, h), (b, h)]);
            let epm = frozen_energy(&[(a, h), (b, -h)]);
            let emp = frozen_energy(&[(a, -h), (b, h)]);
            let emm = frozen_energy(&[(a, -h), (b, -h)]);
            let fd = (epp - epm - emp + emm) / (4.0 * h * h);
            let got = analytic[(a, b)];
            let residual = (got - fd).abs();
            max_residual = max_residual.max(residual);
            assert!(
                residual < 5.0e-4 * (1.0 + got.abs()),
                "OFX lambda-channel Hessian [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e} \
                 (residual {residual:.3e})"
            );
        }
        eprintln!("OFX lambda-channel FD max |analytic - FD| = {max_residual:.3e}");
    }

    /// Cross-check that the molecular contract-path wrapper reproduces the already
    /// FD-validated array kernel
    /// [`crate::hessian::frozen::ofx_frozen_density_hessian`] when both are fed the
    /// SAME real converged inputs and a FROZEN lambda (zero lambda derivatives) --
    /// i.e. the molecular `v_S:d2S` contract plus S-S cross equals the array
    /// kernel's overlap terms. This isolates the molecular glue (the raw-overlap
    /// `d2S` provider and derivative stacks) from the OFX math, which the array
    /// kernel already guards. Uses a materialized `d2S` from the same context so
    /// the two paths see identical second derivatives (small-system only; water is
    /// tiny).
    #[test]
    fn ofx_molecular_matches_array_kernel_on_real_inputs() {
        let parameters = ParameterStore::from_path("data/parameters")
            .expect("parameters: a test that returns early when they are missing asserts nothing");
        let calc = GxtbCalculator::new(parameters);
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.40, 1.05],
                },
            ],
            0,
        )
        .expect("water molecule");
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;
        let density = state.density.as_ref().expect("density").clone();
        let overlap = state.overlap.as_ref().expect("overlap").clone();
        let lambda = state.ofx_lambda.as_ref().expect("ofx lambda").clone();
        let l_of = state
            .ofx_angular_momenta
            .as_ref()
            .expect("ofx angular momenta")
            .clone();
        let ds_dr = state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives")
            .clone();
        let ndof = ds_dr.len();
        let nao = overlap.nrows();

        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("raw-overlap context");

        let molecular = ofx_molecular_frozen_density_hessian(
            &context, &density, &overlap, &lambda, &l_of, &ds_dr,
        )
        .expect("ofx molecular hessian");

        // Materialize the full raw d2S tensor (per (a,b), one nao x nao matrix)
        // from the context by contracting canonical unit adjoints. contract(W)
        // applies the symmetric weight 0.5(W+W^T), so for a symmetric unit with 1
        // at BOTH (mu,nu) and (nu,mu):
        //   contract(E)[a][b] = d2S_{mu,nu}[a][b] + d2S_{nu,mu}[a][b]
        //                     = 2 d2S_{mu,nu}[a][b]   (d2S symmetric),
        // and for the diagonal unit (mu==nu, one entry) contract(E)[a][b] =
        // d2S_{mu,mu}[a][b]. So off-diagonals divide by 2. This recovers the raw,
        // NON-symmetrized d2S the array kernel's frobenius(v_S, d2S) consumes.
        // Water is tiny so the O(nao^2) contracts are cheap (small-system only).
        let mut d2s: Vec<Vec<Matrix>> = (0..ndof)
            .map(|_| (0..ndof).map(|_| Matrix::zeros(nao, nao)).collect())
            .collect();
        for mu in 0..nao {
            for nu in mu..nao {
                let mut unit = Matrix::zeros(nao, nao);
                unit[(mu, nu)] = 1.0;
                let scale = if mu == nu {
                    1.0
                } else {
                    unit[(nu, mu)] = 1.0;
                    0.5
                };
                let contracted = context.contract(&unit).expect("contract unit");
                for a in 0..ndof {
                    for b in 0..ndof {
                        let value = scale * contracted[(a, b)];
                        d2s[a][b][(mu, nu)] = value;
                        d2s[a][b][(nu, mu)] = value;
                    }
                }
            }
        }
        let zero_first: Vec<Matrix> = (0..ndof).map(|_| Matrix::zeros(nao, nao)).collect();
        let zero_second: Vec<Vec<Matrix>> = (0..ndof)
            .map(|_| (0..ndof).map(|_| Matrix::zeros(nao, nao)).collect())
            .collect();
        let array = crate::hessian::frozen::ofx_frozen_density_hessian(
            &density,
            &overlap,
            &lambda,
            &l_of,
            &ds_dr,
            &d2s,
            &zero_first,
            &zero_second,
        )
        .expect("ofx array hessian");

        let mut max_diff = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                max_diff = max_diff.max((molecular[(a, b)] - array[(a, b)]).abs());
            }
        }
        assert!(
            max_diff < 1.0e-9,
            "OFX molecular vs array kernel (frozen lambda) max diff {max_diff:.3e}"
        );
    }
}
