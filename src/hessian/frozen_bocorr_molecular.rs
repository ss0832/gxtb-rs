// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Frozen-density Hessian block for the MFX bond-order correction (BOCORR) --
//! step 5, the gateway to the UNIFIED-exchange identity gate.
//!
//! In the production unified exchange build (`kfock_unified_with_adjoint`) the
//! BOCORR kernel `kat` enters ONLY pass A (`P2 += -4 * kat o T1`, `T1 = S*P`,
//! off-atom AO pairs); pushed through `Kstage = Kbase + (P2 + 0.5*S*P3)*S`,
//! `K = finalize_ktrue(Kstage)`, `E = 0.5*Tr(P*K)`, its energy channel closes
//! to
//!
//! ```text
//!   E_boc = 1/2 * sum_{u,v} kat_uv(R) * B_uv * B_vu,     B = S*P
//! ```
//!
//! (the `-4` Hadamard and the finalize `-1/8`/`-1/4` fold to `+1/2`; the
//! AO-expanded `kat` carries the off-atom mask implicitly -- its same-atom
//! blocks are zero. The same closed form equals the split-path
//! `bocorr_energy_fock_overlap` 2-term build, asserted in the tests below.)
//!
//! At FIXED density P the geometry moves `S(R)` (through `B`) and the r-only
//! radial kernel `kat(R)`; the frozen Hessian therefore carries ALL FOUR
//! product-rule families, enumerated explicitly:
//!
//! 1. `g * d2S`-adjoint: `Tr(A_S d2S_ab)` with `A_S = M*P`,
//!    `M_uv = kat_uv * B_vu` (via [`RawOverlapHessianContext::contract`]);
//! 2. `g * (dS_a x dS_b)` kernel cross:
//!    `sum_uv kat_uv * dB_a,uv * dB_b,vu`, `dB = dS*P` (both orderings folded
//!    by the u<->v relabel, kat symmetric);
//! 3. `dg_a x dS_b + dS_a x dg_b` (BOTH orderings):
//!    `sum_uv dkat_a,uv * B_vu * dB_b,uv + (a<->b)`, accumulated per atom
//!    pair from the radial chain `dkat = g'(r) r_a`;
//! 4. `d2g * S*S`: `1/2 sum_uv d2kat_ab,uv * B_uv * B_vu` with the analytic
//!    `d2kat = g''(r) r_a x r_b + g'(r) r_ab`
//!    ([`gbocorr_kernel_deriv2_r`]).
//!
//! The analytic block above is closed-shell (total density). The OPEN-SHELL
//! unified exchange (Phase B) is covered by the all-channel semi-analytic row
//! [`unified_exchange_uhf_frozen_gradient_row`] at the bottom of this module
//! (production UHF: `E_x = 2 (E_uni[Pa] + E_uni[Pb])`, per-spin adjoints x2).

use rayon::prelude::*;

use crate::error::{GxtbError, Result};
use crate::formula::fock::{
    gbocorr_kernel, gbocorr_kernel_deriv_r, gbocorr_kernel_deriv2_r, gbocorr_pair_prefactor,
    gbocorr_pair_radius,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;

use super::overlap::RawOverlapHessianContext;

/// Per-pair radial kernel data rebuilt from the production parameters
/// (`build_bocorr_kernel` wiring: geometric `pa_fock_crad` center, arithmetic
/// `pa_fock_cscale` prefactor, `exchange_literal_5` damping scale, vdW pair
/// reference distance).
pub(crate) struct BocorrPairKernel {
    pub(crate) value: f64,
    /// Radial first/second derivatives — MOLECULAR ONLY. `NaN` under PBC,
    /// where the softmin kernel is not a function of a single distance (see
    /// [`bocorr_pair_kernel`]); the `NaN` is deliberate, so a consumer that
    /// forgets to branch fails loudly instead of quietly.
    pub(crate) d_r: f64,
    pub(crate) d2_r: f64,
    /// PERIODIC ONLY: `(∇_x γ̄, ∇_x∇_x γ̄)` with `x = R_i − R_j`.
    pub(crate) cartesian: Option<([f64; 3], [[f64; 3]; 3])>,
}

pub(crate) fn bocorr_pair_kernel(
    parameters: &ParameterStore,
    shifts: crate::nn::ShiftView<'_>,
    molecule: &Molecule,
    i: usize,
    j: usize,
) -> Result<BocorrPairKernel> {
    // The per-ATOM coefficient scale with the NN `fock_cscale` shift, as the
    // SCF's `build_bocorr_kernel` reads it (no model: the element value).
    let view = parameters.gxtb_with_shifts(shifts);
    let exchange = view.exchange_globals()?;
    let damping_scale = exchange.literal_5;
    let zi = molecule.atoms()[i].atomic_number;
    let zj = molecule.atoms()[j].atomic_number;
    let radius_i = view.fock_crad(zi)?;
    let radius_j = view.fock_crad(zj)?;
    let scale_i = view.fock_cscale_for_atom(zi, i)?;
    let scale_j = view.fock_cscale_for_atom(zj, j)?;
    let reference_distance = view.fock_vdw_pair_reference_distance(zi, zj)?;
    if damping_scale <= 0.0 || radius_i <= 0.0 || radius_j <= 0.0 || reference_distance <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "BOCORR pair ({i},{j}): non-positive kernel parameter \
             (damping {damping_scale}, radii {radius_i}/{radius_j}, ref {reference_distance})"
        )));
    }
    let r = molecule.distance(i, j);
    let r0 = gbocorr_pair_radius(radius_i, radius_j);
    let coeff = gbocorr_pair_prefactor(scale_i, scale_j, 1.0);
    // PERIODIC: the production kernel (`build_bocorr_kernel`) is the SOFTMIN
    // image average, not `γ(|R_i − R_j|)`. Rebuilding the bare home distance
    // here gives a different number whenever the minimum image is not the home
    // vector — which is the generic case, not an edge case: in rocksalt NaCl the
    // Na–Cl home vector is `h√3` while six images sit at `h`. The
    // production-parity assert in the caller turns that into a typed error
    // rather than a wrong Hessian, and the NaCl acoustic-sum-rule gate is what
    // exposed it (the water fixture passes only because its home vector HAPPENS
    // to be the minimum image).
    //
    // Under softmin the kernel is no longer a function of one scalar distance,
    // so the radial `d_r`/`d2_r` pair cannot represent its derivatives at all;
    // `cartesian` carries the true gradient and 3×3 Hessian with respect to
    // `x = R_i − R_j`, and the radial fields stay `NaN` under PBC so that any
    // consumer that forgets to branch produces `NaN` rather than a plausible
    // wrong number.
    if let Some(cell) = molecule.cell() {
        let home = molecule.displacement(i, j);
        let tau_sq = crate::integrals::exchange_softmin_tau_sq();
        let pair = crate::integrals::softmin_pair_kernel(
            Some(cell),
            home,
            tau_sq,
            |r| gbocorr_kernel(r, r0, reference_distance, coeff, damping_scale),
            |r| gbocorr_kernel_deriv_r(r, r0, reference_distance, coeff, damping_scale),
            true,
        )?;
        let mut gradient = [0.0f64; 3];
        for &(effective, displacement, distance) in &pair.images {
            for (axis, slot) in gradient.iter_mut().enumerate() {
                *slot += effective * displacement[axis] / distance;
            }
        }
        let hessian = crate::integrals::softmin_pair_kernel_second_derivative(
            Some(cell),
            home,
            tau_sq,
            |r| gbocorr_kernel(r, r0, reference_distance, coeff, damping_scale),
            |r| gbocorr_kernel_deriv_r(r, r0, reference_distance, coeff, damping_scale),
            |r| gbocorr_kernel_deriv2_r(r, r0, reference_distance, coeff, damping_scale),
        )?;
        return Ok(BocorrPairKernel {
            value: pair.value,
            d_r: f64::NAN,
            d2_r: f64::NAN,
            cartesian: Some((gradient, hessian)),
        });
    }
    Ok(BocorrPairKernel {
        value: gbocorr_kernel(r, r0, reference_distance, coeff, damping_scale),
        d_r: gbocorr_kernel_deriv_r(r, r0, reference_distance, coeff, damping_scale),
        d2_r: gbocorr_kernel_deriv2_r(r, r0, reference_distance, coeff, damping_scale),
        cartesian: None,
    })
}

/// The BOCORR energy at an arbitrary (fixed) density with an arbitrary
/// AO-expanded kernel: `E = 1/2 sum_uv kat_uv B_uv B_vu`, `B = S*P`. This is
/// the production unified-channel energy (see the module doc); exposed for the
/// finite-difference tests.
#[cfg(test)]
pub(crate) fn bocorr_frozen_energy(density: &Matrix, overlap: &Matrix, kat_ao: &Matrix) -> f64 {
    let b = overlap.mul(density).expect("S*P");
    let n = b.nrows();
    let mut energy = 0.0;
    for u in 0..n {
        for v in 0..n {
            energy += 0.5 * kat_ao[(u, v)] * b[(u, v)] * b[(v, u)];
        }
    }
    energy
}

/// Molecular frozen-density BOCORR Hessian (closed shell, total density). See
/// the module doc for the four product families.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bocorr_molecular_frozen_density_hessian(
    parameters: &ParameterStore,
    shifts: crate::nn::ShiftView<'_>,
    molecule: &Molecule,
    context: &RawOverlapHessianContext,
    density: &Matrix,
    overlap: &Matrix,
    kat_ao: &Matrix,
    ds_dr: &[Matrix],
) -> Result<Matrix> {
    // Attribution section for the Hessian profile (the BOCORR term had no
    // scope); the explicit drop closes the section.
    let bocorr_scope = crate::profiler::profile_scope("hessian.frozen.bocorr");
    let nao = overlap.nrows();
    let nat = molecule.len();
    let ndof = 3 * nat;
    if density.nrows() != nao
        || kat_ao.nrows() != nao
        || kat_ao.ncols() != nao
        || ds_dr.len() != ndof
    {
        return Err(GxtbError::DimensionMismatch {
            context: "BOCORR molecular frozen-density Hessian".to_string(),
            expected: format!("{nao}x{nao} matrices and {ndof} overlap derivatives"),
            actual: format!(
                "P {}x{}, kat {}x{}, {} dS",
                density.nrows(),
                density.ncols(),
                kat_ao.nrows(),
                kat_ao.ncols(),
                ds_dr.len()
            ),
        });
    }
    let shells = context.shells();
    let ao_shell = context.ao_shell();
    let ao_atom: Vec<usize> = ao_shell
        .iter()
        .map(|&shell| shells[shell].atom_index)
        .collect();
    let mut atom_aos: Vec<Vec<usize>> = vec![Vec::new(); nat];
    for (ao, &atom) in ao_atom.iter().enumerate() {
        atom_aos[atom].push(ao);
    }

    let b = overlap.mul(density)?; // B = S*P
    let mut hessian = Matrix::zeros(ndof, ndof);

    // (1) g * d2S-adjoint: dE/dS_uw = (M*P)_uw, M_uv = kat_uv * B_vu.
    let mut m = Matrix::zeros(nao, nao);
    for u in 0..nao {
        for v in 0..nao {
            m[(u, v)] = kat_ao[(u, v)] * b[(v, u)];
        }
    }
    let s_adjoint = m.mul(density)?;
    let d2s_term = context.contract(&s_adjoint)?;
    hessian.add_assign(&d2s_term)?;

    // dB_a = dS_a * P for every DOF (shared by channels 2 and 3);
    // rayon-parallel (independent matmuls).
    let db: Vec<Matrix> = ds_dr
        .par_iter()
        .map(|ds| ds.mul(density))
        .collect::<Result<_>>()?;

    // (2) g * (dS_a x dS_b): sum_uv kat_uv dB_a,uv dB_b,vu. The block's hot
    // loop (O(ndof^2 nao^2)); rayon over the row index with the inner
    // arithmetic order unchanged (bit-identical to the serial loop).
    let kernel_cross: Vec<Vec<f64>> = (0..ndof)
        .into_par_iter()
        .map(|a| {
            let dba = &db[a];
            (0..ndof)
                .map(|bdof| {
                    let dbb = &db[bdof];
                    let mut acc = 0.0;
                    for u in 0..nao {
                        for v in 0..nao {
                            let k = kat_ao[(u, v)];
                            if k == 0.0 {
                                continue;
                            }
                            acc += k * dba[(u, v)] * dbb[(v, u)];
                        }
                    }
                    acc
                })
                .collect()
        })
        .collect();
    for (a, row) in kernel_cross.iter().enumerate() {
        for (bdof, value) in row.iter().enumerate() {
            hessian[(a, bdof)] += value;
        }
    }

    // (3) + (4): per-atom-pair radial kernel chain. For pair (i<j) with
    // u_hat = (R_i - R_j)/r and moved-atom sign s_p (+1 for i, -1 for j):
    //   dkat_a  = g'(r) * s_p * u_hat[alpha]                    (a = 3p+alpha)
    //   d2kat_ab = g'' r_a r_b + g' * s_p s_q (delta - u u^T)/r
    // channel 3 pairs dkat with W_b(i,j) = sum_{u in i, v in j} B_vu dB_b,uv
    //                                    + sum_{u in j, v in i} B_vu dB_b,uv,
    // channel 4 contracts d2kat with F(i,j) = sum_{u in i, v in j} B_uv B_vu.
    for i in 0..nat {
        for j in (i + 1)..nat {
            let kernel = bocorr_pair_kernel(parameters, shifts, molecule, i, j)?;
            // Defensive production-parity check: the rebuilt radial value must
            // match the state's AO-expanded kernel on this atom block.
            if let (Some(&u0), Some(&v0)) = (atom_aos[i].first(), atom_aos[j].first()) {
                let stored = kat_ao[(u0, v0)];
                if (stored - kernel.value).abs() > 1.0e-10 {
                    return Err(GxtbError::InvalidInput(format!(
                        "BOCORR pair ({i},{j}): rebuilt kernel {:.12e} != state kernel {:.12e}",
                        kernel.value, stored
                    )));
                }
            }
            let r = molecule.distance(i, j);
            // The coincident guard is MOLECULAR: with a cell, a zero home distance
            // still has images at |T| carrying the whole kernel, and the softmin
            // evaluator applies its own per-image guard. Skipping on the home
            // distance here would drop those.
            if r < 1.0e-12 && kernel.cartesian.is_none() {
                continue;
            }
            let mut u_hat = [0.0_f64; 3];
            for (axis, u) in u_hat.iter_mut().enumerate() {
                *u = (molecule.atoms()[i].position[axis] - molecule.atoms()[j].position[axis]) / r;
            }

            // Pair contractions with B / dB.
            let mut f_pair = 0.0;
            for &u in &atom_aos[i] {
                for &v in &atom_aos[j] {
                    f_pair += b[(u, v)] * b[(v, u)];
                }
            }
            let mut w: Vec<f64> = Vec::with_capacity(ndof);
            for dbb in db.iter() {
                let mut acc = 0.0;
                for &u in &atom_aos[i] {
                    for &v in &atom_aos[j] {
                        acc += b[(v, u)] * dbb[(u, v)];
                        acc += b[(u, v)] * dbb[(v, u)];
                    }
                }
                w.push(acc);
            }

            // The 6 pair DOFs: (atom, sign).
            let pair_dofs = [(i, 1.0_f64), (j, -1.0_f64)];
            // (3) dkat_a * W_b + dkat_b * W_a.
            //
            // Both branches are `∂γ̄/∂R_p,α = s_p · (∇_x γ̄)_α`; they differ only
            // in how `∇_x γ̄` is obtained. The MOLECULAR arithmetic is written
            // out verbatim rather than routed through the periodic evaluator's
            // one-image limit, so the default path stays bit-identical.
            for &(p, sp) in &pair_dofs {
                for axis in 0..3 {
                    let a = 3 * p + axis;
                    let dk = match kernel.cartesian.as_ref() {
                        Some((gradient, _)) => sp * gradient[axis],
                        None => kernel.d_r * sp * u_hat[axis],
                    };
                    if dk == 0.0 {
                        continue;
                    }
                    for (bdof, &wb) in w.iter().enumerate() {
                        hessian[(a, bdof)] += dk * wb;
                        hessian[(bdof, a)] += dk * wb;
                    }
                }
            }
            // (4) 1/2 d2kat_ab * (B B products) = d2kat_ab * f_pair (the 1/2 and
            // the two block orientations fold; see the module doc).
            for &(p, sp) in &pair_dofs {
                for alpha in 0..3 {
                    let a = 3 * p + alpha;
                    for &(q, sq) in &pair_dofs {
                        for beta in 0..3 {
                            let bdof = 3 * q + beta;
                            let d2k = match kernel.cartesian.as_ref() {
                                Some((_, second)) => sp * sq * second[alpha][beta],
                                None => {
                                    let delta = if alpha == beta { 1.0 } else { 0.0 };
                                    let r_ab = sp * sq * (delta - u_hat[alpha] * u_hat[beta]) / r;
                                    kernel.d2_r * (sp * u_hat[alpha]) * (sq * u_hat[beta])
                                        + kernel.d_r * r_ab
                                }
                            };
                            hessian[(a, bdof)] += d2k * f_pair;
                        }
                    }
                }
            }
        }
    }

    drop(bocorr_scope);
    Ok(hessian)
}

/// Per-AO-basis reductions mirroring `assembly.rs` (representative AO per shell
/// / per atom + the AO-count-derived shell angular momentum for the RI kernel).
struct UnifiedReductions {
    shell_rep: Vec<usize>,
    ao_atom: Vec<usize>,
    shell_ao_count: Vec<usize>,
    nsh: usize,
    nat_blocks: usize,
}

fn unified_reductions(ao_shell: &[usize], shell_atoms: &[usize]) -> UnifiedReductions {
    let nsh = shell_atoms.len();
    let ao_atom: Vec<usize> = ao_shell.iter().map(|&shell| shell_atoms[shell]).collect();
    let nat_blocks = ao_atom.iter().copied().max().map_or(0, |m| m + 1);
    let mut shell_rep = vec![usize::MAX; nsh];
    for (ao, &shell) in ao_shell.iter().enumerate() {
        if shell_rep[shell] == usize::MAX {
            shell_rep[shell] = ao;
        }
    }
    let mut shell_ao_count = vec![0usize; nsh];
    for &shell in ao_shell {
        shell_ao_count[shell] += 1;
    }
    UnifiedReductions {
        shell_rep,
        ao_atom,
        shell_ao_count,
        nsh,
        nat_blocks,
    }
}

fn reduce_by_rep(m: &Matrix, rep: &[usize]) -> Matrix {
    let n = rep.len();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = m[(rep[i], rep[j])];
        }
    }
    out
}

/// The analytic FROZEN-P gradient row of the unified exchange lambda+ri channel
/// at one geometry: `g_a = A_S : dS_a + (lambda(q) Mulliken response row)_a`,
/// with `lambda' = build_dynamic_ofx_lambda(base, kq, q'(P0, S'))` rebuilt at
/// the frozen density's shell charges `q'_sh = q_ref - (pop'_sh - pop_ref)` and
/// the adjoints from `kfock_unified_with_adjoint` run with ONLY the lambda/ri
/// kernels (the staged energy is jointly linear in the kernels, so this is the
/// exact channel row; gamma/kat rows live in their own analytic blocks).
#[allow(clippy::too_many_arguments)]
pub(crate) fn lambda_ri_frozen_gradient_row(
    generated: &crate::integrals::GeneratedScfState,
    density: &Matrix,
    q_ref: &[f64],
    pop_ref: &[f64],
) -> Result<Vec<f64>> {
    let st = &generated.electronic_state;
    let missing = |what: &str| GxtbError::InvalidInput(format!("lambda-ri row: missing {what}"));
    let overlap = st.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let ds_dr = st
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives"))?;
    let ao_shell = st.h0_ao_shell.as_ref().ok_or_else(|| missing("ao_shell"))?;
    let h0_shells = st.h0_shells.as_ref().ok_or_else(|| missing("h0 shells"))?;
    let base_lambda = st
        .ofx_lambda_base
        .as_ref()
        .ok_or_else(|| missing("ofx lambda base"))?;
    let kq = st.ofx_kq.as_ref().ok_or_else(|| missing("ofx kq"))?;
    let shell_atoms: Vec<usize> = h0_shells.iter().map(|shell| shell.atom).collect();
    let adjoint = lambda_ri_row_adjoint(
        overlap,
        density,
        q_ref,
        pop_ref,
        ao_shell,
        &shell_atoms,
        base_lambda,
        kq,
    )?;
    ds_dr
        .iter()
        .map(|ds| adjoint.trace_product(ds))
        .collect::<Result<Vec<f64>>>()
}

/// The COMBINED row adjoint of the lambda+ri channel at an ARBITRARY overlap
/// matrix `S` (the frozen-P row is exactly `row_a = A(S) : dS_a`): the
/// `kfock_unified_with_adjoint` overlap adjoint at `lambda(q'(S))` PLUS the
/// lambda(q) Mulliken response folded into the AO mask
/// (`A_mu,nu -= shell_response[sh(mu)] * P_mu,nu`). Taking `S` as a plain
/// matrix argument makes `A(S)` a POLYNOMIAL matrix function of `S` (the
/// staged energy is polynomial in `S`, `q'` is affine in `S`, `lambda` is
/// affine in `q'`), which the analytic Hessian differentiates EXACTLY with a
/// polynomial-exact stencil (no truncation -- see
/// [`unified_lambda_ri_frozen_density_hessian_analytic`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn lambda_ri_row_adjoint(
    overlap: &Matrix,
    density: &Matrix,
    q_ref: &[f64],
    pop_ref: &[f64],
    ao_shell: &[usize],
    shell_atoms: &[usize],
    base_lambda: &Matrix,
    kq: &[f64],
) -> Result<Matrix> {
    let (mut adjoint, shell_response) = lambda_ri_row_adjoint_parts(
        overlap,
        density,
        q_ref,
        pop_ref,
        ao_shell,
        shell_atoms,
        base_lambda,
        kq,
    )?;
    // Fold the frozen-P Mulliken shell response into the AO mask
    // (`dq_sh = -sum_masked P dS`), giving the combined `A = A_S - Σ_sh v_sh·P`.
    let nao = overlap.nrows();
    for mu in 0..nao {
        let response = shell_response[ao_shell[mu]];
        if response == 0.0 {
            continue;
        }
        for nu in 0..nao {
            adjoint[(mu, nu)] -= response * density[(mu, nu)];
        }
    }
    Ok(adjoint)
}

/// The SEPARATED lambda+ri channel adjoints at an arbitrary overlap `S`: the explicit
/// unified overlap adjoint `unified.overlap_adjoint` (`= dE_{ofx+vsh}/dS` at frozen λ)
/// and the per-shell λ(q)+ri Mulliken response potential `shell_response = dE/dq_sh`.
/// The combined row adjoint ([`lambda_ri_row_adjoint`]) is
/// `A = overlap_adjoint − Σ_sh shell_response[sh]·P`, so `dE_{ofx+vsh}/dε = A ⊙ dS/dε`.
/// Splitting the two lets the PERIODIC stress route the Mulliken charge response
/// through the (self-image-correct) periodic charge-response path — a raw `P ⊙ dS`
/// contraction of the folded mask mishandles the diagonal image folds — while keeping
/// the explicit overlap channel as a plain symmetric-adjoint contraction.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lambda_ri_row_adjoint_parts(
    overlap: &Matrix,
    density: &Matrix,
    q_ref: &[f64],
    pop_ref: &[f64],
    ao_shell: &[usize],
    shell_atoms: &[usize],
    base_lambda: &Matrix,
    kq: &[f64],
) -> Result<(Matrix, Vec<f64>)> {
    use crate::formula::fock::kfock_unified_with_adjoint;
    let red = unified_reductions(ao_shell, shell_atoms);
    let nao = overlap.nrows();
    if q_ref.len() != red.nsh || pop_ref.len() != red.nsh {
        return Err(GxtbError::DimensionMismatch {
            context: "lambda-ri row adjoint shell charges".to_string(),
            expected: format!("{} shells", red.nsh),
            actual: format!("{} q_ref / {} pop_ref", q_ref.len(), pop_ref.len()),
        });
    }

    // Frozen-P shell populations / charges at THIS overlap.
    let sp = overlap.mul(density)?;
    let mut pop = vec![0.0; red.nsh];
    for mu in 0..nao {
        pop[ao_shell[mu]] += sp[(mu, mu)];
    }
    let q_prime: Vec<f64> = (0..red.nsh)
        .map(|s| q_ref[s] - (pop[s] - pop_ref[s]))
        .collect();

    // Dynamic lambda at the frozen-P charges + the derived RI kernel.
    let lambda_ao = crate::integrals::build_dynamic_ofx_lambda(base_lambda, kq, ao_shell, &q_prime);
    let shell_lambda = reduce_by_rep(&lambda_ao, &red.shell_rep);
    let lang = |shell: usize| (red.shell_ao_count[shell].saturating_sub(1) / 2) as f64;
    let mut ri = vec![0.0; red.nsh];
    for shell in 0..red.nsh {
        ri[shell] = shell_lambda[(shell, shell)] / (2.0 * (2.0 * lang(shell) + 1.0));
    }
    let zero_shell = Matrix::zeros(red.nsh, red.nsh);
    let zero_atom = Matrix::zeros(red.nat_blocks, red.nat_blocks);
    let unified = kfock_unified_with_adjoint(
        density,
        overlap,
        &zero_shell,
        &zero_atom,
        &shell_lambda,
        &ri,
        ao_shell,
        &red.ao_atom,
    )?;

    // The lambda(q)+ri Mulliken response potential dE/dq_sh: fold the ri adjoint into
    // the lambda adjoint, then map through the dynamic-λ chain rule.
    let mut lambda_total_adjoint = unified.lambda_adjoint.clone();
    for shell in 0..red.nsh {
        lambda_total_adjoint[(shell, shell)] +=
            unified.ri_adjoint[shell] / (2.0 * (2.0 * lang(shell) + 1.0));
    }
    let base_shell = reduce_by_rep(base_lambda, &red.shell_rep);
    let kq_shell: Vec<f64> = red.shell_rep.iter().map(|&ao| kq[ao]).collect();
    let shell_response = crate::integrals::dynamic_ofx_lambda_response_potential(
        &lambda_total_adjoint,
        &base_shell,
        &kq_shell,
    );
    Ok((unified.overlap_adjoint, shell_response))
}

/// Central 7-point first-derivative stencil (nodes `t = -3h .. 3h`), EXACT for
/// polynomials up to degree 6 -- used to differentiate the POLYNOMIAL row
/// adjoint `A(S + t S_b)` with a LARGE step (`h = 0.5`): for a polynomial the
/// stencil derivative has NO truncation error, so this is exact closed-form
/// differentiation (the degree-2 case of the same idea is the polarization
/// identity), not a finite-difference approximation.
const POLY_STENCIL_NODES: [f64; 6] = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0];
const POLY_STENCIL_WEIGHTS: [f64; 6] = [
    -1.0 / 60.0,
    9.0 / 60.0,
    -45.0 / 60.0,
    45.0 / 60.0,
    -9.0 / 60.0,
    1.0 / 60.0,
];
const POLY_STENCIL_STEP: f64 = 0.5;

/// FULLY-ANALYTIC frozen-density Hessian of the unified exchange lambda+ri
/// channel (the closed-form replacement for the row-FD block):
///
/// ```text
///   H_ab = [dA/dS : S_b] : S_a  +  A(S) : S_ab
/// ```
///
/// The second term is one exact `d2S` adjoint contract
/// ([`RawOverlapHessianContext::contract`]). The first term differentiates the
/// row adjoint `A(S)` -- a POLYNOMIAL matrix function of `S` (staged kfock +
/// affine `lambda(q'(S))`) -- along each `S_b` with the polynomial-exact
/// stencil above (no truncation; an `h`-independence assert in the test pins
/// the polynomial-degree assumption).
#[allow(clippy::too_many_arguments)]
pub(crate) fn unified_lambda_ri_frozen_density_hessian_analytic(
    context: &RawOverlapHessianContext,
    density: &Matrix,
    overlap: &Matrix,
    ds_dr: &[Matrix],
    q_ref: &[f64],
    pop_ref: &[f64],
    ao_shell: &[usize],
    shell_atoms: &[usize],
    base_lambda: &Matrix,
    kq: &[f64],
) -> Result<Matrix> {
    // Attribution section for the Hessian profile (the lambda-ri term had
    // no scope); the explicit drop closes the section.
    let lambda_ri_scope = crate::profiler::profile_scope("hessian.frozen.lambda_ri");
    let ndof = ds_dr.len();
    let adjoint0 = lambda_ri_row_adjoint(
        overlap,
        density,
        q_ref,
        pop_ref,
        ao_shell,
        shell_atoms,
        base_lambda,
        kq,
    )?;
    // A(S) : S_ab -- the d2S term.
    let mut hessian = context.contract(&adjoint0)?;

    // [dA/dS : S_b] : S_a -- exact polynomial stencil per column b.
    //
    // The columns are independent (each reads only `S`, `P` and its own
    // `S_b`), so they run in parallel, a bounded number at a time
    // (`lambda_ri_parallel_columns`), and are added into the matrix strictly
    // in column order. Every column is computed by the same code on the same
    // inputs as the former serial loop, and each entry `(a, b)` receives
    // exactly one addition (its own column's), so the matrix is the serial
    // one bit for bit.
    let h = POLY_STENCIL_STEP;
    let stencil_column = |b: usize| -> Result<Vec<f64>> {
        let mut column = vec![0.0f64; ndof];
        for (node, weight) in POLY_STENCIL_NODES.iter().zip(POLY_STENCIL_WEIGHTS) {
            let mut displaced = overlap.clone();
            displaced.add_scaled_assign(&ds_dr[b], node * h)?;
            let adjoint = lambda_ri_row_adjoint(
                &displaced,
                density,
                q_ref,
                pop_ref,
                ao_shell,
                shell_atoms,
                base_lambda,
                kq,
            )?;
            let scale = weight / h;
            for (a, ds) in ds_dr.iter().enumerate() {
                column[a] += scale * adjoint.trace_product(ds)?;
            }
        }
        Ok(column)
    };
    let columns: Vec<usize> = (0..ndof).collect();
    for chunk in columns.chunks(lambda_ri_parallel_columns(overlap.nrows())) {
        let solved: Vec<Result<Vec<f64>>> = chunk.par_iter().map(|&b| stencil_column(b)).collect();
        for (&b, column) in chunk.iter().zip(solved) {
            let column = column?;
            for a in 0..ndof {
                hessian[(a, b)] += column[a];
            }
        }
    }
    drop(lambda_ri_scope);
    Ok(hessian)
}

/// The default budget (MiB) for the transient work matrices of the lambda+ri
/// stencil columns that run at once; `GXTB_LAMBDA_RI_PARALLEL_BUDGET_MIB`
/// overrides it.
const LAMBDA_RI_PARALLEL_BUDGET_MIB: usize = 2048;

/// An upper estimate of the dense `nao × nao` matrices one stencil column
/// holds at once: the displaced overlap, the row adjoint, and the staged
/// unified-exchange build behind it (`S·P`, the λ matrices, the stage and
/// adjoint products).
const LAMBDA_RI_COLUMN_WORK_MATRICES: usize = 24;

/// How many lambda+ri stencil columns run at once: the budget over one
/// column's work matrices, at least one, at most the pool's thread count.
fn lambda_ri_parallel_columns(nao: usize) -> usize {
    let budget = crate::diagnostics::env_parse_or(
        "GXTB_LAMBDA_RI_PARALLEL_BUDGET_MIB",
        LAMBDA_RI_PARALLEL_BUDGET_MIB,
    )
    .saturating_mul(1024 * 1024);
    let per_column = nao
        .saturating_mul(nao)
        .saturating_mul(std::mem::size_of::<f64>() * LAMBDA_RI_COLUMN_WORK_MATRICES);
    (budget / per_column.max(1)).clamp(1, rayon::current_num_threads().max(1))
}

/// The lambda+ri channel ENERGY at frozen P (for the FD tests): the staged
/// unified energy with only the lambda/ri kernels, lambda rebuilt at the
/// frozen-P shell charges.
#[cfg(test)]
pub(crate) fn lambda_ri_frozen_energy(
    generated: &crate::integrals::GeneratedScfState,
    density: &Matrix,
    q_ref: &[f64],
    pop_ref: &[f64],
) -> Result<f64> {
    use crate::formula::fock::kfock_unified_with_adjoint;
    let st = &generated.electronic_state;
    let missing = |what: &str| GxtbError::InvalidInput(format!("lambda-ri energy: missing {what}"));
    let overlap = st.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let ao_shell = st.h0_ao_shell.as_ref().ok_or_else(|| missing("ao_shell"))?;
    let h0_shells = st.h0_shells.as_ref().ok_or_else(|| missing("h0 shells"))?;
    let base_lambda = st
        .ofx_lambda_base
        .as_ref()
        .ok_or_else(|| missing("ofx lambda base"))?;
    let kq = st.ofx_kq.as_ref().ok_or_else(|| missing("ofx kq"))?;
    let shell_atoms: Vec<usize> = h0_shells.iter().map(|shell| shell.atom).collect();
    let red = unified_reductions(ao_shell, &shell_atoms);
    let nao = overlap.nrows();
    let sp = overlap.mul(density)?;
    let mut pop = vec![0.0; red.nsh];
    for mu in 0..nao {
        pop[ao_shell[mu]] += sp[(mu, mu)];
    }
    let q_prime: Vec<f64> = (0..red.nsh)
        .map(|s| q_ref[s] - (pop[s] - pop_ref[s]))
        .collect();
    let lambda_ao = crate::integrals::build_dynamic_ofx_lambda(base_lambda, kq, ao_shell, &q_prime);
    let shell_lambda = reduce_by_rep(&lambda_ao, &red.shell_rep);
    let lang = |shell: usize| (red.shell_ao_count[shell].saturating_sub(1) / 2) as f64;
    let mut ri = vec![0.0; red.nsh];
    for shell in 0..red.nsh {
        ri[shell] = shell_lambda[(shell, shell)] / (2.0 * (2.0 * lang(shell) + 1.0));
    }
    let zero_shell = Matrix::zeros(red.nsh, red.nsh);
    let zero_atom = Matrix::zeros(red.nat_blocks, red.nat_blocks);
    Ok(kfock_unified_with_adjoint(
        density,
        overlap,
        &zero_shell,
        &zero_atom,
        &shell_lambda,
        &ri,
        ao_shell,
        &red.ao_atom,
    )?
    .energy)
}

/// SEMI-ANALYTIC frozen-density Hessian of the unified exchange lambda+ri
/// channel: the central difference (over the OUTER geometry) of the ANALYTIC
/// frozen-P channel gradient row [`lambda_ri_frozen_gradient_row`]. The inner
/// row is exact (production adjoints + the full lambda(q(P,S)) Mulliken
/// response), so the only FD error is the O(h^2) outer truncation -- step-swept
/// and antisymmetry-reported in the tests per the v5 semi-analytic discipline.
/// Returns the RAW (unsymmetrized) Jacobian `dg_a/dR_b`.
#[cfg_attr(not(test), allow(dead_code))] // row-FD GATE REFERENCE (production is fully analytic)
pub(crate) fn unified_lambda_ri_frozen_density_hessian(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    density: &Matrix,
    q_ref: &[f64],
    reference_overlap: &Matrix,
    reference_ao_shell: &[usize],
    fd_step: f64,
) -> Result<Matrix> {
    let ndof = 3 * molecule.len();
    let nao = reference_overlap.nrows();
    let nsh = q_ref.len();
    let sp0 = reference_overlap.mul(density)?;
    let mut pop_ref = vec![0.0; nsh];
    for mu in 0..nao {
        pop_ref[reference_ao_shell[mu]] += sp0[(mu, mu)];
    }
    let displaced = |component: usize, delta: f64| -> Result<Molecule> {
        let mut atoms = molecule.atoms().to_vec();
        atoms[component / 3].position[component % 3] += delta;
        Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
    };
    let mut hessian = Matrix::zeros(ndof, ndof);
    for b in 0..ndof {
        let gen_plus = calculator.generate_scf_state(&displaced(b, fd_step)?, options.clone())?;
        let gen_minus = calculator.generate_scf_state(&displaced(b, -fd_step)?, options.clone())?;
        let row_plus = lambda_ri_frozen_gradient_row(&gen_plus, density, q_ref, &pop_ref)?;
        let row_minus = lambda_ri_frozen_gradient_row(&gen_minus, density, q_ref, &pop_ref)?;
        for a in 0..ndof {
            hessian[(a, b)] = (row_plus[a] - row_minus[a]) / (2.0 * fd_step);
        }
    }
    Ok(hessian)
}

/// The shared kernel inputs of the frozen-(P_alpha,P_beta) UNRESTRICTED unified
/// exchange at one geometry: the AO->shell/atom reductions, the shell kernels
/// (gamma / kat / dynamic lambda at the FROZEN total-density charges), and the
/// derived RI kernel -- exactly the inputs `assembly.rs` hands to
/// `kfock_unified_with_adjoint` on the production UHF gradient path, with the
/// dynamic lambda rebuilt at `q'_sh = q_ref - (pop'_sh - pop_ref)` (frozen P).
struct UhfUnifiedKernels {
    red: UnifiedReductions,
    atom_rep: Vec<usize>,
    g_shell: Matrix,
    k_atom: Matrix,
    shell_lambda: Matrix,
    ri: Vec<f64>,
    base_shell: Matrix,
    kq_shell: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn uhf_unified_kernels(
    overlap: &Matrix,
    gamma: &Matrix,
    bocorr: &Matrix,
    base_lambda: &Matrix,
    kq: &[f64],
    ao_shell: &[usize],
    shell_atoms: &[usize],
    total_density: &Matrix,
    q_ref: &[f64],
    pop_ref: &[f64],
) -> Result<UhfUnifiedKernels> {
    let red = unified_reductions(ao_shell, shell_atoms);
    let nao = overlap.nrows();
    if q_ref.len() != red.nsh || pop_ref.len() != red.nsh {
        return Err(GxtbError::DimensionMismatch {
            context: "UHF unified exchange row shell charges".to_string(),
            expected: format!("{} shells", red.nsh),
            actual: format!("{} q_ref / {} pop_ref", q_ref.len(), pop_ref.len()),
        });
    }

    // Frozen-P shell populations / charges at THIS geometry (TOTAL density).
    let sp = overlap.mul(total_density)?;
    let mut pop = vec![0.0; red.nsh];
    for mu in 0..nao {
        pop[ao_shell[mu]] += sp[(mu, mu)];
    }
    let q_prime: Vec<f64> = (0..red.nsh)
        .map(|s| q_ref[s] - (pop[s] - pop_ref[s]))
        .collect();

    // Dynamic lambda at the frozen-P charges + the derived RI kernel.
    let lambda_ao = crate::integrals::build_dynamic_ofx_lambda(base_lambda, kq, ao_shell, &q_prime);
    let shell_lambda = reduce_by_rep(&lambda_ao, &red.shell_rep);
    let lang = |shell: usize| (red.shell_ao_count[shell].saturating_sub(1) / 2) as f64;
    let mut ri = vec![0.0; red.nsh];
    for shell in 0..red.nsh {
        ri[shell] = shell_lambda[(shell, shell)] / (2.0 * (2.0 * lang(shell) + 1.0));
    }

    // gamma / kat reduced to shell / atom representatives (assembly.rs).
    let g_shell = reduce_by_rep(gamma, &red.shell_rep);
    let mut atom_rep = vec![usize::MAX; red.nat_blocks];
    for (ao, &at) in red.ao_atom.iter().enumerate() {
        if atom_rep[at] == usize::MAX {
            atom_rep[at] = ao;
        }
    }
    let mut k_atom = Matrix::zeros(red.nat_blocks, red.nat_blocks);
    for a in 0..red.nat_blocks {
        for b in 0..red.nat_blocks {
            k_atom[(a, b)] = bocorr[(atom_rep[a], atom_rep[b])];
        }
    }

    let base_shell = reduce_by_rep(base_lambda, &red.shell_rep);
    let kq_shell: Vec<f64> = red.shell_rep.iter().map(|&ao| kq[ao]).collect();
    Ok(UhfUnifiedKernels {
        red,
        atom_rep,
        g_shell,
        k_atom,
        shell_lambda,
        ri,
        base_shell,
        kq_shell,
    })
}

/// The UHF unified-exchange state inputs (carrier matrices + constant maps)
/// pulled off the converged [`crate::calculator::ElectronicState`].
struct UhfStateInputs<'a> {
    overlap: &'a Matrix,
    gamma: &'a Matrix,
    bocorr: &'a Matrix,
    base_lambda: &'a Matrix,
    kq: &'a [f64],
    ao_shell: &'a [usize],
    shell_atoms: Vec<usize>,
}

fn uhf_state_inputs(st: &crate::calculator::ElectronicState) -> Result<UhfStateInputs<'_>> {
    let missing =
        |what: &str| GxtbError::InvalidInput(format!("UHF unified exchange row: missing {what}"));
    let overlap = st.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let ao_shell = st.h0_ao_shell.as_ref().ok_or_else(|| missing("ao_shell"))?;
    let h0_shells = st.h0_shells.as_ref().ok_or_else(|| missing("h0 shells"))?;
    let gamma = st.mfx_gamma.as_ref().ok_or_else(|| missing("mfx gamma"))?;
    let bocorr = st
        .mfx_bocorr
        .as_ref()
        .ok_or_else(|| missing("mfx bocorr"))?;
    let base_lambda = st
        .ofx_lambda_base
        .as_ref()
        .ok_or_else(|| missing("ofx lambda base"))?;
    let kq = st.ofx_kq.as_ref().ok_or_else(|| missing("ofx kq"))?;
    Ok(UhfStateInputs {
        overlap,
        gamma,
        bocorr,
        base_lambda,
        kq: kq.as_slice(),
        ao_shell: ao_shell.as_slice(),
        shell_atoms: h0_shells.iter().map(|shell| shell.atom).collect(),
    })
}

/// The combined UHF row adjoints at ARBITRARY carrier matrices `(S, gamma,
/// kat)`: the frozen-(P_alpha,P_beta) row is exactly
/// `row_a = A_S : dS_a + A_gamma : dgamma_a + A_kat : dkat_a`, with the
/// lambda(q'(S)) Mulliken response mask FOLDED into `A_S` (like the
/// closed-shell [`lambda_ri_row_adjoint`]). Taking the carriers as plain
/// matrix arguments makes the adjoints POLYNOMIAL in `S` (staged kfock +
/// affine `lambda(q'(S))`) and AFFINE in `gamma` / `kat` (the staged energy is
/// jointly linear in the kernels), which the analytic Hessian differentiates
/// EXACTLY (stencil / one-shot differences -- no truncation).
struct UhfRowAdjoints {
    /// AO-level overlap adjoint with the lambda(q) response mask folded in.
    s_adjoint_fold: Matrix,
    /// Shell-level gamma adjoint (per-spin `kfock` adjoints, production x2).
    gamma_adjoint: Matrix,
    /// Atom-block-level bocorr adjoint (per-spin adjoints, production x2).
    bocorr_adjoint: Matrix,
    red: UnifiedReductions,
    atom_rep: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn uhf_row_adjoints(
    overlap: &Matrix,
    gamma: &Matrix,
    kat: &Matrix,
    base_lambda: &Matrix,
    kq: &[f64],
    ao_shell: &[usize],
    shell_atoms: &[usize],
    alpha_density: &Matrix,
    beta_density: &Matrix,
    total_density: &Matrix,
    q_ref: &[f64],
    pop_ref: &[f64],
) -> Result<UhfRowAdjoints> {
    use crate::formula::fock::kfock_unified_with_adjoint;
    let kernels = uhf_unified_kernels(
        overlap,
        gamma,
        kat,
        base_lambda,
        kq,
        ao_shell,
        shell_atoms,
        total_density,
        q_ref,
        pop_ref,
    )?;
    let nao = overlap.nrows();
    let nsh = kernels.red.nsh;
    let lang = |shell: usize| (kernels.red.shell_ao_count[shell].saturating_sub(1) / 2) as f64;

    // Per-spin unified adjoints, production scale 2 each.
    let mut s_adjoint_fold = Matrix::zeros(nao, nao);
    let mut gamma_adjoint = Matrix::zeros(nsh, nsh);
    let mut bocorr_adjoint = Matrix::zeros(kernels.red.nat_blocks, kernels.red.nat_blocks);
    let mut lambda_total_adjoint = Matrix::zeros(nsh, nsh);
    for spin_density in [alpha_density, beta_density] {
        let unified = kfock_unified_with_adjoint(
            spin_density,
            overlap,
            &kernels.g_shell,
            &kernels.k_atom,
            &kernels.shell_lambda,
            &kernels.ri,
            ao_shell,
            &kernels.red.ao_atom,
        )?;
        s_adjoint_fold.add_scaled_assign(&unified.overlap_adjoint, 2.0)?;
        gamma_adjoint.add_scaled_assign(&unified.gamma_adjoint, 2.0)?;
        bocorr_adjoint.add_scaled_assign(&unified.bocorr_adjoint, 2.0)?;
        let mut spin_lambda_adjoint = unified.lambda_adjoint.clone();
        for shell in 0..nsh {
            spin_lambda_adjoint[(shell, shell)] +=
                unified.ri_adjoint[shell] / (2.0 * (2.0 * lang(shell) + 1.0));
        }
        lambda_total_adjoint.add_scaled_assign(&spin_lambda_adjoint, 2.0)?;
    }

    // Fold the lambda(q) Mulliken response into the overlap adjoint (the
    // production assembly.rs block: dq_sh = -Tr_mask(P_tot dS_a)).
    let shell_response = crate::integrals::dynamic_ofx_lambda_response_potential(
        &lambda_total_adjoint,
        &kernels.base_shell,
        &kernels.kq_shell,
    );
    for mu in 0..nao {
        let response = shell_response[ao_shell[mu]];
        if response == 0.0 {
            continue;
        }
        for nu in 0..nao {
            s_adjoint_fold[(mu, nu)] -= response * total_density[(mu, nu)];
        }
    }
    Ok(UhfRowAdjoints {
        s_adjoint_fold,
        gamma_adjoint,
        bocorr_adjoint,
        red: kernels.red,
        atom_rep: kernels.atom_rep,
    })
}

/// Contract the UHF row adjoints with FIXED derivative sets: the frozen row
/// `row_a = A_S : dS_a + A_gamma : dgamma_a + A_kat : dkat_a` (representative-AO
/// reductions for the shell/atom channels, exactly assembly.rs's
/// trace_representative_derivative).
fn uhf_row_contract(
    adjoints: &UhfRowAdjoints,
    ds_dr: &[Matrix],
    dgamma_dr: &[Matrix],
    dkat_dr: &[Matrix],
) -> Result<Vec<f64>> {
    let trace_rep = |adjoint: &Matrix, derivative: &Matrix, rep: &[usize]| -> f64 {
        let mut value = 0.0;
        for i in 0..rep.len() {
            for j in 0..rep.len() {
                value += adjoint[(i, j)] * derivative[(rep[i], rep[j])];
            }
        }
        value
    };
    let mut row = vec![0.0; ds_dr.len()];
    for (a, entry) in row.iter_mut().enumerate() {
        let mut value = adjoints.s_adjoint_fold.trace_product(&ds_dr[a])?;
        if let Some(derivative) = dgamma_dr.get(a) {
            value += trace_rep(&adjoints.gamma_adjoint, derivative, &adjoints.red.shell_rep);
        }
        if let Some(derivative) = dkat_dr.get(a) {
            value += trace_rep(&adjoints.bocorr_adjoint, derivative, &adjoints.atom_rep);
        }
        *entry = value;
    }
    Ok(row)
}

/// The analytic FROZEN-(P_alpha,P_beta) gradient row of the FULL unrestricted
/// unified exchange `E_x = 2 (E_uni[P_alpha] + E_uni[P_beta])` at one geometry,
/// mirroring the production `assembly.rs` UHF branch exactly (per-spin
/// `kfock_unified_with_adjoint` adjoints scaled 2, dynamic lambda from the
/// TOTAL-density shell charges):
///
/// - overlap channel `2 (A_S[Pa] + A_S[Pb]) : dS_a`,
/// - gamma channel   `2 (A_g[Pa] + A_g[Pb]) : dgamma_a` (representative AOs),
/// - bocorr channel  `2 (A_k[Pa] + A_k[Pb]) : dkat_a`   (representative AOs),
/// - lambda(q) Mulliken response: the ri-folded TOTAL lambda adjoint mapped to
///   `dE/dq_sh` and contracted with the frozen-P shell response
///   `dq_sh = -Tr_mask(P_tot dS_a)` (the production
///   `add_mulliken_shell_overlap_response_gradient` block; the base-lambda
///   geometry-derivative channel is EMPTY in production).
///
/// The lambda is rebuilt at the frozen-P charges `q' = q_ref - (pop' - pop_ref)`
/// so the row is the true fixed-density gradient (all channels of one row; the
/// UHF frozen block is its outer FD -- the closed-shell path instead splits
/// gamma/kat into analytic blocks, which is why this row covers MORE channels
/// than [`lambda_ri_frozen_gradient_row`]).
pub(crate) fn unified_exchange_uhf_frozen_gradient_row(
    generated: &crate::integrals::GeneratedScfState,
    alpha_density: &Matrix,
    beta_density: &Matrix,
    q_ref: &[f64],
    pop_ref: &[f64],
) -> Result<Vec<f64>> {
    let st = &generated.electronic_state;
    let missing =
        |what: &str| GxtbError::InvalidInput(format!("UHF unified exchange row: missing {what}"));
    let inputs = uhf_state_inputs(st)?;
    let ds_dr = st
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives"))?;
    let dgamma_dr = st
        .mfx_gamma_derivatives
        .as_ref()
        .ok_or_else(|| missing("mfx gamma derivatives"))?;
    let dkat_dr = st
        .mfx_bocorr_derivatives
        .as_ref()
        .ok_or_else(|| missing("mfx bocorr derivatives"))?;
    let mut total_density = alpha_density.clone();
    total_density.add_assign(beta_density)?;
    let adjoints = uhf_row_adjoints(
        inputs.overlap,
        inputs.gamma,
        inputs.bocorr,
        inputs.base_lambda,
        inputs.kq,
        inputs.ao_shell,
        &inputs.shell_atoms,
        alpha_density,
        beta_density,
        &total_density,
        q_ref,
        pop_ref,
    )?;
    uhf_row_contract(&adjoints, ds_dr, dgamma_dr, dkat_dr)
}

/// The frozen-(P_alpha,P_beta) UHF unified exchange ENERGY at one geometry
/// (for the FD gate of the row): `2 (E_uni[Pa] + E_uni[Pb])` with the dynamic
/// lambda at the frozen-P total-density charges.
#[cfg(test)]
pub(crate) fn unified_exchange_uhf_frozen_energy(
    generated: &crate::integrals::GeneratedScfState,
    alpha_density: &Matrix,
    beta_density: &Matrix,
    q_ref: &[f64],
    pop_ref: &[f64],
) -> Result<f64> {
    use crate::formula::fock::kfock_unified_with_adjoint;
    let st = &generated.electronic_state;
    let inputs = uhf_state_inputs(st)?;
    let mut total_density = alpha_density.clone();
    total_density.add_assign(beta_density)?;
    let kernels = uhf_unified_kernels(
        inputs.overlap,
        inputs.gamma,
        inputs.bocorr,
        inputs.base_lambda,
        inputs.kq,
        inputs.ao_shell,
        &inputs.shell_atoms,
        &total_density,
        q_ref,
        pop_ref,
    )?;
    let mut energy = 0.0;
    for spin_density in [alpha_density, beta_density] {
        energy += 2.0
            * kfock_unified_with_adjoint(
                spin_density,
                inputs.overlap,
                &kernels.g_shell,
                &kernels.k_atom,
                &kernels.shell_lambda,
                &kernels.ri,
                inputs.ao_shell,
                &kernels.red.ao_atom,
            )?
            .energy;
    }
    Ok(energy)
}

/// SEMI-ANALYTIC frozen-density Hessian of the UNRESTRICTED unified exchange
/// (ALL channels: overlap + gamma + bocorr + lambda + ri + the lambda(q)
/// Mulliken response): the central difference over the OUTER geometry of the
/// analytic frozen-(P_alpha,P_beta) row
/// [`unified_exchange_uhf_frozen_gradient_row`]. Returns the RAW
/// (unsymmetrized) Jacobian `dg_a/dR_b`.
#[cfg_attr(not(test), allow(dead_code))] // row-FD GATE REFERENCE (production is fully analytic)
#[allow(clippy::too_many_arguments)]
pub(crate) fn unified_exchange_uhf_frozen_density_hessian(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    alpha_density: &Matrix,
    beta_density: &Matrix,
    q_ref: &[f64],
    reference_overlap: &Matrix,
    reference_ao_shell: &[usize],
    fd_step: f64,
) -> Result<Matrix> {
    let ndof = 3 * molecule.len();
    let nao = reference_overlap.nrows();
    let nsh = q_ref.len();
    let mut total_density = alpha_density.clone();
    total_density.add_assign(beta_density)?;
    let sp0 = reference_overlap.mul(&total_density)?;
    let mut pop_ref = vec![0.0; nsh];
    for mu in 0..nao {
        pop_ref[reference_ao_shell[mu]] += sp0[(mu, mu)];
    }
    let displaced = |component: usize, delta: f64| -> Result<Molecule> {
        let mut atoms = molecule.atoms().to_vec();
        atoms[component / 3].position[component % 3] += delta;
        Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
    };
    let mut hessian = Matrix::zeros(ndof, ndof);
    for b in 0..ndof {
        let gen_plus = calculator.generate_scf_state(&displaced(b, fd_step)?, options.clone())?;
        let gen_minus = calculator.generate_scf_state(&displaced(b, -fd_step)?, options.clone())?;
        let row_plus = unified_exchange_uhf_frozen_gradient_row(
            &gen_plus,
            alpha_density,
            beta_density,
            q_ref,
            &pop_ref,
        )?;
        let row_minus = unified_exchange_uhf_frozen_gradient_row(
            &gen_minus,
            alpha_density,
            beta_density,
            q_ref,
            &pop_ref,
        )?;
        for a in 0..ndof {
            hessian[(a, b)] = (row_plus[a] - row_minus[a]) / (2.0 * fd_step);
        }
    }
    Ok(hessian)
}

/// FULLY-ANALYTIC frozen-(P_alpha,P_beta) Hessian of the UNRESTRICTED unified
/// exchange (the closed-form replacement for the UHF row-FD block):
///
/// ```text
///   H_ab = [dA/d(S,gamma,kat) . (S_b, gamma_b, kat_b)] : (S_a, gamma_a, kat_a)
///        + A_S : S_ab + A_gamma : gamma_ab + A_kat : kat_ab
/// ```
///
/// Every piece is exact -- no finite differences:
/// - **S-direction**: the polynomial-exact 7-point stencil on the row adjoints
///   `A(S + t h S_b)` at fixed `(gamma, kat)` (the staged kfock energy is
///   polynomial in `S` and the `lambda(q'(S))` chain is affine, exactly like
///   the closed-shell [`unified_lambda_ri_frozen_density_hessian_analytic`]);
/// - **gamma / kat directions**: the staged energy is jointly LINEAR in the
///   gamma / kat kernels, so the one-shot differences
///   `A(gamma + gamma_b) - A(gamma)` / `A(kat + kat_b) - A(kat)` ARE the exact
///   directional derivatives;
/// - **`A_S : S_ab`** via [`RawOverlapHessianContext::contract`] (the
///   lambda(q) Mulliken response mask is folded into `A_S`);
/// - **`A_gamma : gamma_ab`** via the shell-level analytic
///   [`crate::integrals::mfx_gamma_second_derivatives`] (same kernel the
///   closed-shell MFX block uses);
/// - **`A_kat : kat_ab`** via the analytic gbocorr radial chain
///   `d2kat = g''(r) r_a r_b + g'(r) r_ab` (same as the closed-shell BOCORR
///   block's family 4).
#[allow(clippy::too_many_arguments)]
pub(crate) fn unified_exchange_uhf_frozen_density_hessian_analytic(
    parameters: &ParameterStore,
    molecule: &Molecule,
    context: &RawOverlapHessianContext,
    st: &crate::calculator::ElectronicState,
    alpha_density: &Matrix,
    beta_density: &Matrix,
    q_ref: &[f64],
    pop_ref: &[f64],
) -> Result<Matrix> {
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "UHF unified exchange analytic block: missing {what}"
        ))
    };
    let inputs = uhf_state_inputs(st)?;
    let ds_dr = st
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives"))?;
    let dgamma_dr = st
        .mfx_gamma_derivatives
        .as_ref()
        .ok_or_else(|| missing("mfx gamma derivatives"))?;
    let dkat_dr = st
        .mfx_bocorr_derivatives
        .as_ref()
        .ok_or_else(|| missing("mfx bocorr derivatives"))?;
    let mut total_density = alpha_density.clone();
    total_density.add_assign(beta_density)?;
    let ndof = ds_dr.len();
    let nat = molecule.len();

    // Base adjoints + base row at (S0, gamma0, kat0).
    let adjoints_at = |overlap: &Matrix, gamma: &Matrix, kat: &Matrix| -> Result<UhfRowAdjoints> {
        uhf_row_adjoints(
            overlap,
            gamma,
            kat,
            inputs.base_lambda,
            inputs.kq,
            inputs.ao_shell,
            &inputs.shell_atoms,
            alpha_density,
            beta_density,
            &total_density,
            q_ref,
            pop_ref,
        )
    };
    let base = adjoints_at(inputs.overlap, inputs.gamma, inputs.bocorr)?;
    let base_row = uhf_row_contract(&base, ds_dr, dgamma_dr, dkat_dr)?;

    // A_S : S_ab (lambda mask folded into the adjoint).
    let mut hessian = context.contract(&base.s_adjoint_fold)?;

    // A_gamma : gamma_ab (shell-level analytic d2gamma, the MFX-block kernel).
    let nshell = context.shells().len();
    if base.red.nsh != nshell || base.red.nat_blocks != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "UHF unified exchange analytic block reductions".to_string(),
            expected: format!("{nshell} shells / {nat} atom blocks"),
            actual: format!(
                "{} shells / {} atom blocks",
                base.red.nsh, base.red.nat_blocks
            ),
        });
    }
    // The MFX hardness is per ATOM (`hubbard` shift); read it at the state's
    // shift table, as the SCF's `build_mfx_gamma` did.
    let view = parameters.gxtb_with_shifts(st.nn_shift_view());
    let d2gamma_shell = crate::integrals::mfx_gamma_second_derivatives(
        &view,
        context.shells(),
        nat,
        molecule.cell(),
    )?;
    for a in 0..ndof {
        for b in 0..ndof {
            hessian[(a, b)] += base.gamma_adjoint.trace_product(&d2gamma_shell[a][b])?;
        }
    }

    // A_kat : kat_ab (analytic gbocorr radial chain; same-atom blocks are zero).
    for i in 0..nat {
        for j in (i + 1)..nat {
            let weight = base.bocorr_adjoint[(i, j)] + base.bocorr_adjoint[(j, i)];
            if weight == 0.0 {
                continue;
            }
            let kernel = bocorr_pair_kernel(parameters, st.nn_shift_view(), molecule, i, j)?;
            // Defensive production-parity check against the state's AO kernel.
            let stored = inputs.bocorr[(base.atom_rep[i], base.atom_rep[j])];
            if (stored - kernel.value).abs() > 1.0e-10 {
                return Err(GxtbError::InvalidInput(format!(
                    "UHF BOCORR pair ({i},{j}): rebuilt kernel {:.12e} != state kernel {stored:.12e}",
                    kernel.value
                )));
            }
            let r = molecule.distance(i, j);
            // The coincident guard is MOLECULAR: with a cell, a zero home distance
            // still has images at |T| carrying the whole kernel, and the softmin
            // evaluator applies its own per-image guard. Skipping on the home
            // distance here would drop those.
            if r < 1.0e-12 && kernel.cartesian.is_none() {
                continue;
            }
            let mut u_hat = [0.0_f64; 3];
            for (axis, u) in u_hat.iter_mut().enumerate() {
                *u = (molecule.atoms()[i].position[axis] - molecule.atoms()[j].position[axis]) / r;
            }
            let pair_dofs = [(i, 1.0_f64), (j, -1.0_f64)];
            for &(p, sp) in &pair_dofs {
                for alpha in 0..3 {
                    let a = 3 * p + alpha;
                    for &(q, sq) in &pair_dofs {
                        for beta in 0..3 {
                            let bdof = 3 * q + beta;
                            // Same molecular/periodic split as the closed-shell
                            // channel above: an open-shell periodic Hessian takes
                            // the softmin-blended Cartesian kernel, measured
                            // against the cell-preserving FD of this block's own
                            // frozen row in `hessian::periodic::open_shell`.
                            let d2k = match kernel.cartesian.as_ref() {
                                Some((_, second)) => sp * sq * second[alpha][beta],
                                None => {
                                    let delta = if alpha == beta { 1.0 } else { 0.0 };
                                    let r_ab = sp * sq * (delta - u_hat[alpha] * u_hat[beta]) / r;
                                    kernel.d2_r * (sp * u_hat[alpha]) * (sq * u_hat[beta])
                                        + kernel.d_r * r_ab
                                }
                            };
                            hessian[(a, bdof)] += weight * d2k;
                        }
                    }
                }
            }
        }
    }

    // Carrier-direction derivatives of the adjoints, per column b, contracted
    // against the FIXED base derivative sets.
    let h = POLY_STENCIL_STEP;
    for b in 0..ndof {
        let mut column = vec![0.0_f64; ndof];
        // S-direction: polynomial-exact stencil (gamma/kat fixed).
        for (node, weight) in POLY_STENCIL_NODES.iter().zip(POLY_STENCIL_WEIGHTS) {
            let mut displaced = inputs.overlap.clone();
            displaced.add_scaled_assign(&ds_dr[b], node * h)?;
            let adj = adjoints_at(&displaced, inputs.gamma, inputs.bocorr)?;
            let row = uhf_row_contract(&adj, ds_dr, dgamma_dr, dkat_dr)?;
            let scale = weight / h;
            for (target, value) in column.iter_mut().zip(&row) {
                *target += scale * value;
            }
        }
        // gamma-direction: exact one-shot difference (E jointly linear in gamma).
        if let Some(dgamma) = dgamma_dr.get(b) {
            let mut displaced = inputs.gamma.clone();
            displaced.add_assign(dgamma)?;
            let adj = adjoints_at(inputs.overlap, &displaced, inputs.bocorr)?;
            let row = uhf_row_contract(&adj, ds_dr, dgamma_dr, dkat_dr)?;
            for ((target, value), base_value) in column.iter_mut().zip(&row).zip(&base_row) {
                *target += value - base_value;
            }
        }
        // kat-direction: exact one-shot difference (E jointly linear in kat).
        if let Some(dkat) = dkat_dr.get(b) {
            let mut displaced = inputs.bocorr.clone();
            displaced.add_assign(dkat)?;
            let adj = adjoints_at(inputs.overlap, inputs.gamma, &displaced)?;
            let row = uhf_row_contract(&adj, ds_dr, dgamma_dr, dkat_dr)?;
            for ((target, value), base_value) in column.iter_mut().zip(&row).zip(&base_row) {
                *target += value - base_value;
            }
        }
        for a in 0..ndof {
            hessian[(a, b)] += column[a];
        }
    }
    Ok(hessian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::formula::fock::bocorr_energy_fock_overlap;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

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

    /// The closed-form unified-channel energy must equal the production
    /// split-path 2-term build (`bocorr_energy_fock_overlap`) -- both reduce to
    /// `1/2 sum kat B_uv B_vu`.
    #[test]
    fn bocorr_energy_formula_matches_production_overlap_build() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf state");
        let state = &generated.electronic_state;
        let density = state.density.as_ref().expect("density");
        let overlap = state.overlap.as_ref().expect("overlap");
        let kat_ao = state.mfx_bocorr.as_ref().expect("bocorr kernel");
        let formula = bocorr_frozen_energy(density, overlap, kat_ao);
        let (production, _fock) =
            bocorr_energy_fock_overlap(density, overlap, kat_ao).expect("production build");
        assert!(
            (formula - production).abs() < 1.0e-12,
            "BOCORR energy closed form {formula:.14e} vs production 2-term build {production:.14e}"
        );
        assert!(
            formula.abs() > 1.0e-8,
            "BOCORR energy vacuously zero ({formula:.3e}) -- water no longer exercises the term"
        );
    }

    /// step 5 gateway probe: the unified staged exchange energy is LINEAR
    /// in (g_shell, kat, lambda, ri) jointly, so it decomposes EXACTLY into
    /// per-kernel channel energies. Compare each channel to the SPLIT-path
    /// evaluator that the corresponding frozen Hessian block differentiates --
    /// any nonzero delta means that block targets the WRONG functional for the
    /// unified (production default) configuration.
    #[test]
    fn unified_exchange_channel_decomposition_probe() {
        use crate::formula::fock::{
            kfock_unified_with_adjoint, mfx_energy_fock_overlap, onsite_ofx_energy_fock,
            symmetric_dual_density,
        };
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf state");
        let st = &generated.electronic_state;
        let p = st.density.as_ref().unwrap();
        let s = st.overlap.as_ref().unwrap();
        let gamma = st.mfx_gamma.as_ref().unwrap();
        let bocorr = st.mfx_bocorr.as_ref().unwrap();
        let lambda = st.ofx_lambda.as_ref().unwrap();
        let ao_shell = st.h0_ao_shell.as_ref().unwrap();
        let h0_shells = st.h0_shells.as_ref().unwrap();
        let nsh = h0_shells.len();
        let nat = molecule.len();
        let shell_atoms: Vec<usize> = h0_shells.iter().map(|shell| shell.atom).collect();
        let ao_atom: Vec<usize> = ao_shell.iter().map(|&shell| shell_atoms[shell]).collect();
        let mut shell_rep = vec![usize::MAX; nsh];
        for (ao, &shell) in ao_shell.iter().enumerate() {
            if shell_rep[shell] == usize::MAX {
                shell_rep[shell] = ao;
            }
        }
        let mut atom_rep = vec![usize::MAX; nat];
        for (ao, &atom) in ao_atom.iter().enumerate() {
            if atom_rep[atom] == usize::MAX {
                atom_rep[atom] = ao;
            }
        }
        let reduce = |m: &Matrix, rep: &[usize]| -> Matrix {
            let n = rep.len();
            let mut out = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    out[(i, j)] = m[(rep[i], rep[j])];
                }
            }
            out
        };
        let g_shell = reduce(gamma, &shell_rep);
        let k_atom = reduce(bocorr, &atom_rep);
        let shell_lambda = reduce(lambda, &shell_rep);
        let mut shell_ao_count = vec![0usize; nsh];
        for &shell in ao_shell.iter() {
            shell_ao_count[shell] += 1;
        }
        let mut ri = vec![0.0; nsh];
        for shell in 0..nsh {
            let lang = (shell_ao_count[shell].saturating_sub(1) / 2) as f64;
            ri[shell] = shell_lambda[(shell, shell)] / (2.0 * (2.0 * lang + 1.0));
        }
        let zero_shell = Matrix::zeros(nsh, nsh);
        let zero_atom = Matrix::zeros(nat, nat);
        let zero_ri = vec![0.0; nsh];
        let run = |g: &Matrix, k: &Matrix, l: &Matrix, r: &[f64]| -> f64 {
            kfock_unified_with_adjoint(p, s, g, k, l, r, ao_shell, &ao_atom)
                .expect("unified")
                .energy
        };
        let e_total = run(&g_shell, &k_atom, &shell_lambda, &ri);
        let e_g = run(&g_shell, &zero_atom, &zero_shell, &zero_ri);
        let e_k = run(&zero_shell, &k_atom, &zero_shell, &zero_ri);
        let e_l = run(&zero_shell, &zero_atom, &shell_lambda, &zero_ri);
        let e_r = run(&zero_shell, &zero_atom, &zero_shell, &ri);
        eprintln!(
            "UNIFIED total {e_total:+.10e} | linearity residual {:+.3e}",
            e_total - (e_g + e_k + e_l + e_r)
        );
        let e_mfx_split = mfx_energy_fock_overlap(p, s, gamma)
            .expect("mfx split")
            .energy;
        let e_boc_form = bocorr_frozen_energy(p, s, bocorr);
        let l_of = st.ofx_angular_momenta.as_ref().unwrap();
        let pdual = symmetric_dual_density(p, s).expect("dual");
        let (e_ofx_split, _fock) = onsite_ofx_energy_fock(l_of, &pdual, lambda).expect("ofx split");
        eprintln!(
            "channel g   (MFX)   : unified {e_g:+.10e} vs split {e_mfx_split:+.10e} -> d {:+.3e}",
            e_g - e_mfx_split
        );
        eprintln!(
            "channel kat (BOCORR): unified {e_k:+.10e} vs closed form {e_boc_form:+.10e} -> d {:+.3e}",
            e_k - e_boc_form
        );
        eprintln!(
            "channel lam+ri (OFX): unified {:+.10e} (lam {e_l:+.10e} + ri {e_r:+.10e}) vs split \
             OFX {e_ofx_split:+.10e} -> d {:+.3e}",
            e_l + e_r,
            e_l + e_r - e_ofx_split
        );
    }

    /// DECISIVE gate: the FULLY-ANALYTIC lambda+ri block (polynomial-exact
    /// stencil on the row adjoint A(S) + the exact d2S contract) vs the
    /// symmetrized row-FD reference on water. Agreement is limited only by the
    /// reference's central-difference truncation.
    #[test]
    fn unified_lambda_ri_analytic_matches_row_fd() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let st = &generated.electronic_state;
        let density = st.density.as_ref().expect("density").clone();
        let overlap = st.overlap.as_ref().expect("overlap");
        let ds_dr = st.overlap_derivatives.as_ref().expect("dS");
        let ao_shell = st.h0_ao_shell.as_ref().expect("ao shell");
        let h0_shells = st.h0_shells.as_ref().expect("h0 shells");
        let base_lambda = st.ofx_lambda_base.as_ref().expect("lambda base");
        let kq = st.ofx_kq.as_ref().expect("kq");
        let q_ref = st
            .charge_shell_charges
            .as_ref()
            .expect("shell charges")
            .clone();
        let shell_atoms: Vec<usize> = h0_shells.iter().map(|shell| shell.atom).collect();
        let nao = overlap.nrows();
        let sp0 = overlap.mul(&density).expect("S*P");
        let mut pop_ref = vec![0.0; q_ref.len()];
        for mu in 0..nao {
            pop_ref[ao_shell[mu]] += sp0[(mu, mu)];
        }
        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, 1.0e-3)
                .expect("overlap context");
        let analytic = unified_lambda_ri_frozen_density_hessian_analytic(
            &context,
            &density,
            overlap,
            ds_dr,
            &q_ref,
            &pop_ref,
            ao_shell,
            &shell_atoms,
            base_lambda,
            kq,
        )
        .expect("analytic lambda-ri block");
        let reference = unified_lambda_ri_frozen_density_hessian(
            &calc,
            &molecule,
            &scf_options,
            &density,
            &q_ref,
            overlap,
            ao_shell,
            1.0e-3,
        )
        .expect("row-FD reference");
        let ndof = analytic.nrows();
        let mut worst = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                let sym_ref = 0.5 * (reference[(a, b)] + reference[(b, a)]);
                worst = worst.max((analytic[(a, b)] - sym_ref).abs());
            }
        }
        eprintln!("lambda-ri analytic vs row-FD reference: {worst:.3e}");
        assert!(worst < 5.0e-6, "lambda-ri analytic mismatch {worst:.3e}");
    }

    /// step 5: the semi-analytic unified lambda+ri channel block. The inner
    /// gradient row is validated against a central FD of the channel energy
    /// (first-derivative gate), then the full block against a 4-corner frozen-P
    /// energy FD for every (a,b), with the pre-symmetrization antisymmetry
    /// reported (semi-analytic discipline).
    #[test]
    fn unified_lambda_ri_frozen_hessian_matches_finite_difference() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let st = &generated.electronic_state;
        let density = st.density.as_ref().expect("density").clone();
        let overlap = st.overlap.as_ref().expect("overlap");
        let ao_shell = st.h0_ao_shell.as_ref().expect("ao shell");
        let q_ref = st
            .charge_shell_charges
            .as_ref()
            .expect("shell charges")
            .clone();
        let ndof = 3 * molecule.len();
        let nao = overlap.nrows();
        let nsh = q_ref.len();
        let sp0 = overlap.mul(&density).expect("S*P");
        let mut pop_ref = vec![0.0; nsh];
        for mu in 0..nao {
            pop_ref[ao_shell[mu]] += sp0[(mu, mu)];
        }

        let displaced_gen =
            |displacements: &[(usize, f64)]| -> crate::integrals::GeneratedScfState {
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
                calc.generate_scf_state(&displaced, scf_options.clone())
                    .expect("displaced scf")
            };

        // First-derivative gate: the analytic row at R0 must match the central
        // FD of the channel energy.
        let row0 =
            lambda_ri_frozen_gradient_row(&generated, &density, &q_ref, &pop_ref).expect("row");
        let hg = 1.0e-3;
        let mut worst_row = 0.0_f64;
        for a in 0..ndof {
            let ep =
                lambda_ri_frozen_energy(&displaced_gen(&[(a, hg)]), &density, &q_ref, &pop_ref)
                    .expect("energy+");
            let em =
                lambda_ri_frozen_energy(&displaced_gen(&[(a, -hg)]), &density, &q_ref, &pop_ref)
                    .expect("energy-");
            let fd = (ep - em) / (2.0 * hg);
            worst_row = worst_row.max((row0[a] - fd).abs());
            assert!(
                (row0[a] - fd).abs() < 1.0e-7 + 1.0e-5 * fd.abs(),
                "lambda-ri gradient row [{a}]: analytic {:.8e} vs FD {fd:.8e}",
                row0[a]
            );
        }
        eprintln!("lambda-ri row gate: worst |analytic - FD| = {worst_row:.3e}");

        let analytic = unified_lambda_ri_frozen_density_hessian(
            &calc,
            &molecule,
            &scf_options,
            &density,
            &q_ref,
            overlap,
            ao_shell,
            1.0e-3,
        )
        .expect("lambda-ri hessian");
        // Semi-analytic discipline: report the raw antisymmetry.
        let mut max_asym = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                max_asym = max_asym.max((analytic[(a, b)] - analytic[(b, a)]).abs());
            }
        }
        eprintln!("lambda-ri block antisymmetry (pre-symmetrization): {max_asym:.3e}");
        assert!(max_asym < 5.0e-7, "lambda-ri antisymmetry {max_asym:.3e}");

        let energy = |displacements: &[(usize, f64)]| -> f64 {
            lambda_ri_frozen_energy(&displaced_gen(displacements), &density, &q_ref, &pop_ref)
                .expect("energy")
        };
        let h = 1.5e-3;
        let mut worst = 0.0_f64;
        for a in 0..ndof {
            for b in a..ndof {
                let epp = energy(&[(a, h), (b, h)]);
                let epm = energy(&[(a, h), (b, -h)]);
                let emp = energy(&[(a, -h), (b, h)]);
                let emm = energy(&[(a, -h), (b, -h)]);
                let fd = (epp - epm - emp + emm) / (4.0 * h * h);
                let got = 0.5 * (analytic[(a, b)] + analytic[(b, a)]);
                worst = worst.max((fd - got).abs());
                assert!(
                    (fd - got).abs() < 5.0e-5 + 5.0e-3 * got.abs(),
                    "lambda-ri frozen Hessian [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e}"
                );
            }
        }
        eprintln!("lambda-ri frozen block: worst |analytic - FD| = {worst:.3e}");
    }

    /// THE decisive test: 4-corner frozen-P FD of the BOCORR energy (both the
    /// overlap through `B = S(R')*P0` AND the radial kernel `kat(R')` move; P0
    /// frozen in the reference AO ordering) vs the analytic four-family
    /// assembler, for every DOF pair. Also asserts symmetry + the acoustic sum.
    #[test]
    fn bocorr_molecular_frozen_density_hessian_matches_finite_difference() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;
        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;
        let density = state.density.as_ref().expect("density").clone();
        let overlap = state.overlap.as_ref().expect("overlap");
        let kat_ao = state.mfx_bocorr.as_ref().expect("bocorr kernel");
        let ds_dr = state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives");
        let ndof = 3 * molecule.len();

        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("context");
        let analytic = bocorr_molecular_frozen_density_hessian(
            calc.parameters(),
            crate::nn::ShiftView::none(),
            &molecule,
            &context,
            &density,
            overlap,
            kat_ao,
            ds_dr,
        )
        .expect("bocorr hessian");

        // Invariants: symmetry and the acoustic (translation) sum.
        let mut max_asym = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                max_asym = max_asym.max((analytic[(a, b)] - analytic[(b, a)]).abs());
            }
        }
        assert!(
            max_asym < 1.0e-10,
            "BOCORR Hessian asymmetry {max_asym:.3e}"
        );
        for axis in 0..3 {
            for b in 0..ndof {
                let mut acoustic = 0.0;
                for atom in 0..molecule.len() {
                    acoustic += analytic[(3 * atom + axis, b)];
                }
                assert!(
                    acoustic.abs() < 1.0e-7,
                    "BOCORR acoustic sum axis {axis} col {b}: {acoustic:.3e}"
                );
            }
        }

        let energy = |displacements: &[(usize, f64)]| -> f64 {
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
            let s2 = gen2.electronic_state.overlap.as_ref().expect("overlap2");
            let kat2 = gen2
                .electronic_state
                .mfx_bocorr
                .as_ref()
                .expect("bocorr kernel at R'");
            bocorr_frozen_energy(&density, s2, kat2)
        };

        let h = 1.0e-3;
        let mut worst = 0.0_f64;
        for a in 0..ndof {
            for b in a..ndof {
                let epp = energy(&[(a, h), (b, h)]);
                let epm = energy(&[(a, h), (b, -h)]);
                let emp = energy(&[(a, -h), (b, h)]);
                let emm = energy(&[(a, -h), (b, -h)]);
                let fd = (epp - epm - emp + emm) / (4.0 * h * h);
                let got = analytic[(a, b)];
                worst = worst.max((fd - got).abs());
                assert!(
                    (fd - got).abs() < 5.0e-5 + 5.0e-3 * got.abs(),
                    "BOCORR frozen Hessian [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e}"
                );
            }
        }
        eprintln!("BOCORR frozen block: worst |analytic - FD| = {worst:.3e}");
    }

    /// Phase B first-derivative gate: the analytic frozen-(Pa,Pb) UHF unified
    /// exchange row must match the central FD of the frozen channel ENERGY
    /// `2 (E_uni[Pa] + E_uni[Pb])` (lambda at the frozen total-density charges)
    /// on the CH3 radical (doublet, spin-broken densities).
    #[test]
    fn unified_exchange_uhf_frozen_row_matches_energy_finite_difference() {
        let calc = calculator();
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                atom(6, [0.02, -0.01, 0.06]),
                atom(1, [2.05, 0.11, -0.04]),
                atom(1, [-1.00, 1.76, 0.02]),
                atom(1, [-1.06, -1.73, -0.01]),
            ],
            0,
            2,
        )
        .expect("CH3 radical");
        let scf_options = GeneratedScfOptions::default();
        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let st = &generated.electronic_state;
        let alpha = st.alpha_density.as_ref().expect("alpha density").clone();
        let beta = st.beta_density.as_ref().expect("beta density").clone();
        let overlap = st.overlap.as_ref().expect("overlap");
        let ao_shell = st.h0_ao_shell.as_ref().expect("ao shell");
        let q_ref = st
            .charge_shell_charges
            .as_ref()
            .expect("shell charges")
            .clone();
        let ndof = 3 * molecule.len();
        let nao = overlap.nrows();
        let nsh = q_ref.len();
        let mut total = alpha.clone();
        total.add_assign(&beta).unwrap();
        let sp0 = overlap.mul(&total).expect("S*P");
        let mut pop_ref = vec![0.0; nsh];
        for mu in 0..nao {
            pop_ref[ao_shell[mu]] += sp0[(mu, mu)];
        }

        let displaced_gen = |component: usize, delta: f64| -> crate::integrals::GeneratedScfState {
            let mut atoms = molecule.atoms().to_vec();
            atoms[component / 3].position[component % 3] += delta;
            let displaced = Molecule::with_charge_and_multiplicity(
                atoms,
                molecule.total_charge(),
                molecule.spin_multiplicity(),
            )
            .expect("displaced molecule");
            calc.generate_scf_state(&displaced, scf_options.clone())
                .expect("displaced scf")
        };

        let row0 =
            unified_exchange_uhf_frozen_gradient_row(&generated, &alpha, &beta, &q_ref, &pop_ref)
                .expect("UHF exchange row");
        let hg = 1.0e-3;
        let mut worst_row = 0.0_f64;
        for a in 0..ndof {
            let ep = unified_exchange_uhf_frozen_energy(
                &displaced_gen(a, hg),
                &alpha,
                &beta,
                &q_ref,
                &pop_ref,
            )
            .expect("energy+");
            let em = unified_exchange_uhf_frozen_energy(
                &displaced_gen(a, -hg),
                &alpha,
                &beta,
                &q_ref,
                &pop_ref,
            )
            .expect("energy-");
            let fd = (ep - em) / (2.0 * hg);
            worst_row = worst_row.max((row0[a] - fd).abs());
            assert!(
                (row0[a] - fd).abs() < 1.0e-7 + 1.0e-5 * fd.abs(),
                "UHF unified exchange row [{a}]: analytic {:.8e} vs FD {fd:.8e}",
                row0[a]
            );
        }
        eprintln!("UHF unified exchange row gate: worst |analytic - FD| = {worst_row:.3e}");
    }

    /// DECISIVE Phase-B gate: the FULLY-ANALYTIC UHF unified exchange block
    /// (polynomial-exact stencil S-direction + one-shot gamma/kat linearity
    /// differences + the three exact d2-carrier contracts) vs the symmetrized
    /// row-FD reference on the CH3 radical. Agreement is limited only by the
    /// reference's O(h^2) central-difference truncation.
    #[test]
    fn unified_exchange_uhf_analytic_matches_row_fd() {
        let calc = calculator();
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                atom(6, [0.02, -0.01, 0.06]),
                atom(1, [2.05, 0.11, -0.04]),
                atom(1, [-1.00, 1.76, 0.02]),
                atom(1, [-1.06, -1.73, -0.01]),
            ],
            0,
            2,
        )
        .expect("CH3 radical");
        let scf_options = GeneratedScfOptions::default();
        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let st = &generated.electronic_state;
        let alpha = st.alpha_density.as_ref().expect("alpha density").clone();
        let beta = st.beta_density.as_ref().expect("beta density").clone();
        let overlap = st.overlap.as_ref().expect("overlap");
        let ao_shell = st.h0_ao_shell.as_ref().expect("ao shell");
        let q_ref = st
            .charge_shell_charges
            .as_ref()
            .expect("shell charges")
            .clone();
        let nao = overlap.nrows();
        let mut total = alpha.clone();
        total.add_assign(&beta).unwrap();
        let sp0 = overlap.mul(&total).expect("S*P");
        let mut pop_ref = vec![0.0; q_ref.len()];
        for mu in 0..nao {
            pop_ref[ao_shell[mu]] += sp0[(mu, mu)];
        }
        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, 1.0e-3)
                .expect("overlap context");
        let analytic = unified_exchange_uhf_frozen_density_hessian_analytic(
            calc.parameters(),
            &molecule,
            &context,
            st,
            &alpha,
            &beta,
            &q_ref,
            &pop_ref,
        )
        .expect("analytic UHF exchange block");
        let reference = unified_exchange_uhf_frozen_density_hessian(
            &calc,
            &molecule,
            &scf_options,
            &alpha,
            &beta,
            &q_ref,
            overlap,
            ao_shell,
            1.0e-3,
        )
        .expect("row-FD reference");
        let ndof = analytic.nrows();
        let mut worst = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                let sym_ref = 0.5 * (reference[(a, b)] + reference[(b, a)]);
                worst = worst.max((analytic[(a, b)] - sym_ref).abs());
            }
        }
        eprintln!("UHF unified exchange analytic vs row-FD reference: {worst:.3e}");
        assert!(
            worst < 5.0e-6,
            "UHF unified exchange analytic mismatch {worst:.3e}"
        );
    }
}
