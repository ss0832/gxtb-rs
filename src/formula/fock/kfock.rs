// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Unified exchange Fock (get_kfock): hadamard stages, same-shell rules, finalize, adjoints.

use super::*;
use crate::periodic::torus::{TorusAlgebra, product};

pub(crate) fn derivative_component_count(
    count_a: usize,
    count_b: usize,
    context: &str,
) -> Result<usize> {
    let count = count_a.max(count_b);
    for actual in [count_a, count_b] {
        if actual != 0 && actual != count {
            return Err(GxtbError::DimensionMismatch {
                context: context.to_string(),
                expected: format!("{count} derivative components"),
                actual: format!("{actual} derivative components"),
            });
        }
    }
    Ok(count)
}

pub(crate) fn validate_matrix_derivatives(
    derivatives: &[Matrix],
    ncomp: usize,
    nrows: usize,
    ncols: usize,
    context: &str,
) -> Result<()> {
    if !derivatives.is_empty() && derivatives.len() != ncomp {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!("{ncomp} derivative components"),
            actual: format!("{} derivative components", derivatives.len()),
        });
    }
    for derivative in derivatives {
        if derivative.nrows() != nrows || derivative.ncols() != ncols {
            return Err(GxtbError::DimensionMismatch {
                context: context.to_string(),
                expected: format!("{nrows}x{ncols} derivative"),
                actual: format!("{}x{} derivative", derivative.nrows(), derivative.ncols()),
            });
        }
    }
    Ok(())
}

// ===========================================================================================
// V143/V149 reference `get_kfock_.V` helper pipeline -- STATELESS helpers.
//
// These reproduce the reference implementation's exchange staging exactly (validated against
// exchange_helper_full_v143.json to <1e-16 per helper). The 13-call order is:
//   3x onsite_fx_symv, shell_hadamard_add, atom_hadamard_add, then fx/ri/shell interleaved.
// Every `*_hadamard_add` accumulates into one persistent 2D stage buffer; the final exchange
// matrix is finalize_ktrue(stage). They take the AO->shell / AO->atom maps + the existing
// kernels (G_shell from build_mfx_gamma, K_atom from build_bocorr_kernel, lambda from
// build_dynamic_ofx_lambda, per-shell RI). NOT yet wired into the SCF -- the staged pipeline
// assembly (which work matrix X each helper reads + the inter-helper transform) is still being
// reconstructed; these are the validated building blocks for it.
// ===========================================================================================

/// shell_hadamard_add (MFX): `Y_uv += G_shell[shell(u)][shell(v)] * X_uv`.
pub fn shell_hadamard_add(y: &mut Matrix, x: &Matrix, g_shell: &Matrix, ao_shell: &[usize]) {
    let n = ao_shell.len();
    for_each_row(y, |u, y| {
        let kernel = &g_shell.data()[ao_shell[u] * g_shell.ncols()..];
        let x = &x.data()[u * n..(u + 1) * n];
        for ((y, x), &shell) in y.iter_mut().zip(x).zip(ao_shell) {
            *y += kernel[shell] * x;
        }
    });
}

/// `f(row, words of the row)` for every row, in parallel on a large matrix:
/// the rows do not depend on one another.
fn for_each_row(matrix: &mut Matrix, f: impl Fn(usize, &mut [f64]) + Sync) {
    use rayon::prelude::*;
    const PARALLEL_FROM: usize = 256;
    let (rows, width) = (matrix.nrows(), matrix.ncols().max(1));
    let words = matrix.data_mut();
    if rows < PARALLEL_FROM {
        words.chunks_mut(width).enumerate().for_each(|(row, words)| f(row, words));
    } else {
        words
            .par_chunks_mut(width)
            .with_min_len(16)
            .enumerate()
            .for_each(|(row, words)| f(row, words));
    }
}

/// The functions of each atom, in ascending order.
fn atom_members(ao_atom: &[usize]) -> Vec<Vec<usize>> {
    let mut members = vec![Vec::new(); ao_atom.iter().max().map_or(0, |last| last + 1)];
    for (ao, &atom) in ao_atom.iter().enumerate() {
        members[atom].push(ao);
    }
    members
}

/// atom_hadamard_add (BOCORR): off-atom only, `Y_uv += -4 * K_atom[atom(u)][atom(v)] * X_uv`.
pub fn atom_hadamard_add(y: &mut Matrix, x: &Matrix, k_atom: &Matrix, ao_atom: &[usize]) {
    // DIAG_KFOCK_ATOM_SCALE: probe scale on the whole bocorr atom channel.
    static ATOM_SCALE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let atom_scale =
        *ATOM_SCALE.get_or_init(|| crate::diagnostics::env_parse_or("DIAG_KFOCK_ATOM_SCALE", 1.0));
    let n = ao_atom.len();
    for_each_row(y, |u, y| {
        let atom_u = ao_atom[u];
        let kernel = &k_atom.data()[atom_u * k_atom.ncols()..];
        let x = &x.data()[u * n..(u + 1) * n];
        for ((y, x), &atom_v) in y.iter_mut().zip(x).zip(ao_atom) {
            if atom_u != atom_v {
                *y += -4.0 * atom_scale * kernel[atom_v] * x;
            }
        }
    });
}

/// onsite_fx_hadamard_add: same-center (INCLUDES s-p cross-l), uses the TRANSPOSE input:
/// `Y_uv += 0.5 * lambda[shell(u)][shell(v)] * X_vu`. `lambda` is the block-local onsite
/// shell coupling (zero off-atom); the explicit atom check matches the reference implementation helper boundary.
pub fn onsite_fx_hadamard_add(
    y: &mut Matrix,
    x: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) {
    // Same-shell m != m' pairs carry the rotational-invariance coefficient
    // RI[shell] * (2l-1) = lambda * (2l-1)/(2(2l+1)) instead of the plain
    // 0.5*lambda: the diagonal holds 0.5*lambda - 2 RI = (2l-1) RI, and the
    // sum of squares over a shell is invariant only with one coefficient.
    // High-symmetry references (water) cannot constrain this channel
    // (their p x p off-diagonals vanish); it is fitted on low-symmetry
    // references: water dimer and nitrate both require exactly 1/3 of 0.5*lambda
    // for p (factor 1 on RI), sulfur dioxide requires 3.01x RI for d (factor 3
    // = 2l-1 at l=2).
    let n = ao_shell.len();
    let momenta = shell_momenta(ao_shell);
    let (fxcross, fxdiag) = fx_d_probe_scales();
    let members = atom_members(ao_atom);
    for u in 0..n {
        for &v in &members[ao_atom[u]] {
            if u != v && ao_shell[u] == ao_shell[v] {
                // Same-shell m != m' pairs: RI * [(2l-1 + 2) X_vu - 2 X_uv]
                // = the symmetric 2l-1 coefficient plus an l-independent
                // antisymmetric piece 2 RI (X_vu - X_uv). Reference pass-buffer
                // solve: p pairs give (a,b) = (-2,+3) RI, d pairs (-2,+5) RI.
                let r = ri[ao_shell[u]];
                let fac = ri_factor(momenta[ao_shell[u]]);
                y[(u, v)] += r * ((fac + 2.0) * x[(v, u)] - 2.0 * x[(u, v)]);
            } else {
                let mut c = 0.5 * lambda[(ao_shell[u], ao_shell[v])];
                if momenta[ao_shell[u]].max(momenta[ao_shell[v]]) >= 2 {
                    c *= if u == v { fxdiag } else { fxcross };
                }
                y[(u, v)] += c * x[(v, u)];
            }
        }
    }
}

/// DIAG_KFOCK_FX_CROSSD_SCALE / DIAG_KFOCK_FX_DIAGD_SCALE: probe scales on the
/// onsite fx coefficients of pairs involving a d/f shell (cross-shell
/// off-diagonal and shell-diagonal respectively). 1.0 = production.
pub(crate) fn fx_d_probe_scales() -> (f64, f64) {
    static SCALES: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
    *SCALES.get_or_init(|| {
        let parse = |name: &str| crate::diagnostics::env_parse_or(name, 1.0);
        (
            parse("DIAG_KFOCK_FX_CROSSD_SCALE"),
            parse("DIAG_KFOCK_FX_DIAGD_SCALE"),
        )
    })
}

/// Angular momentum of a shell, recovered from its AO count (2l+1).
pub(crate) fn shell_l(ao_shell: &[usize], shell: usize) -> usize {
    let n_ao = ao_shell.iter().filter(|&&s| s == shell).count();
    n_ao.saturating_sub(1) / 2
}

/// [`shell_l`] of every shell.
fn shell_momenta(ao_shell: &[usize]) -> Vec<usize> {
    let mut counts = vec![0_usize; ao_shell.iter().max().map_or(0, |last| last + 1)];
    for &shell in ao_shell {
        counts[shell] += 1;
    }
    counts.into_iter().map(|count| count.saturating_sub(1) / 2).collect()
}

/// Multiplier 2l-1 on the RI kernel for same-shell off-diagonal (m != m')
/// exchange pairs. An s shell has no such pair.
pub(crate) fn sameshell_ri_factor(ao_shell: &[usize], shell: usize) -> f64 {
    ri_factor(shell_l(ao_shell, shell))
}

fn ri_factor(angular_momentum: usize) -> f64 {
    2.0 * angular_momentum as f64 - 1.0
}

pub(crate) fn onsite_fx_hadamard_lambda_adjoint_add(
    lambda_adjoint: &mut Matrix,
    ri_adjoint: &mut [f64],
    x: &Matrix,
    y_adjoint: &Matrix,
    ao_shell: &[usize],
    ao_atom: &[usize],
) {
    let n = ao_shell.len();
    let momenta = shell_momenta(ao_shell);
    let members = atom_members(ao_atom);
    for u in 0..n {
        for &v in &members[ao_atom[u]] {
            if u != v && ao_shell[u] == ao_shell[v] {
                let fac = ri_factor(momenta[ao_shell[u]]);
                ri_adjoint[ao_shell[u]] +=
                    y_adjoint[(u, v)] * ((fac + 2.0) * x[(v, u)] - 2.0 * x[(u, v)]);
            } else {
                lambda_adjoint[(ao_shell[u], ao_shell[v])] +=
                    0.5 * y_adjoint[(u, v)] * x[(v, u)];
            }
        }
    }
}

pub(crate) fn onsite_fx_hadamard_x_adjoint_add(
    x_adjoint: &mut Matrix,
    lambda: &Matrix,
    ri: &[f64],
    y_adjoint: &Matrix,
    ao_shell: &[usize],
    ao_atom: &[usize],
) {
    let n = ao_shell.len();
    let momenta = shell_momenta(ao_shell);
    let members = atom_members(ao_atom);
    for u in 0..n {
        for &v in &members[ao_atom[u]] {
            if u != v && ao_shell[u] == ao_shell[v] {
                let r = ri[ao_shell[u]];
                let fac = ri_factor(momenta[ao_shell[u]]);
                let adj = y_adjoint[(u, v)];
                x_adjoint[(v, u)] += r * (fac + 2.0) * adj;
                x_adjoint[(u, v)] += -2.0 * r * adj;
            } else {
                x_adjoint[(v, u)] +=
                    0.5 * lambda[(ao_shell[u], ao_shell[v])] * y_adjoint[(u, v)];
            }
        }
    }
}

/// onsite_ri_hadamard_add: diagonal only, `Y_uu += -2 * RI[shell(u)] * X_uu`.
pub fn onsite_ri_hadamard_add(y: &mut Matrix, x: &Matrix, ri: &[f64], ao_shell: &[usize]) {
    let n = ao_shell.len();
    for u in 0..n {
        y[(u, u)] += -2.0 * ri[ao_shell[u]] * x[(u, u)];
    }
}

pub(crate) fn onsite_ri_hadamard_adjoint_add(
    x_adjoint: &mut Matrix,
    ri_adjoint: &mut [f64],
    x: &Matrix,
    y_adjoint: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
) {
    onsite_ri_hadamard_adjoint_add_into(Some(x_adjoint), ri_adjoint, x, y_adjoint, ri, ao_shell);
}

/// [`onsite_ri_hadamard_adjoint_add`] with the `X` adjoint optional: `None`
/// accumulates the `ri` adjoint alone, in the same order (the two
/// accumulators never read each other).
pub(crate) fn onsite_ri_hadamard_adjoint_add_into(
    mut x_adjoint: Option<&mut Matrix>,
    ri_adjoint: &mut [f64],
    x: &Matrix,
    y_adjoint: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
) {
    let n = ao_shell.len();
    for u in 0..n {
        let shell = ao_shell[u];
        let adj = y_adjoint[(u, u)];
        if let Some(x_adjoint) = x_adjoint.as_deref_mut() {
            x_adjoint[(u, u)] += -2.0 * ri[shell] * adj;
        }
        ri_adjoint[shell] += -2.0 * x[(u, u)] * adj;
    }
}

/// onsite_fx_symv: `y_u = sum_{v on the same atom as u} lambda[shell(u)][shell(v)] * x_v`.
/// (Equivalent to the reference implementation's `sum_b lambda_ab * sum_{v in shell b} x_v`.)
pub fn onsite_fx_symv(
    x: &[f64],
    lambda: &Matrix,
    ao_shell: &[usize],
    ao_atom: &[usize],
) -> Vec<f64> {
    // DIAG_KFOCK_SYMV_D_SCALE: probe scale on the symv contributions involving a
    // d/f shell. 1.0 = production.
    static SYMVD: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let symvd =
        *SYMVD.get_or_init(|| crate::diagnostics::env_parse_or("DIAG_KFOCK_SYMV_D_SCALE", 1.0));
    let n = ao_shell.len();
    let momenta = shell_momenta(ao_shell);
    let members = atom_members(ao_atom);
    let mut y = vec![0.0; n];
    for u in 0..n {
        for &v in &members[ao_atom[u]] {
            let mut c = lambda[(ao_shell[u], ao_shell[v])];
            if momenta[ao_shell[u]].max(momenta[ao_shell[v]]) >= 2 {
                c *= symvd;
            }
            y[u] += c * x[v];
        }
    }
    y
}

pub(crate) fn onsite_fx_symv_x_adjoint_add(
    x_adjoint: &mut [f64],
    lambda: &Matrix,
    y_adjoint: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) {
    let n = ao_shell.len();
    let members = atom_members(ao_atom);
    for u in 0..n {
        let adj = y_adjoint[u];
        if adj == 0.0 {
            continue;
        }
        for &v in &members[ao_atom[u]] {
            x_adjoint[v] += lambda[(ao_shell[u], ao_shell[v])] * adj;
        }
    }
}

pub(crate) fn onsite_fx_symv_lambda_adjoint_add(
    lambda_adjoint: &mut Matrix,
    x: &[f64],
    y_adjoint: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) {
    let n = ao_shell.len();
    let members = atom_members(ao_atom);
    for u in 0..n {
        let adj = y_adjoint[u];
        if adj == 0.0 {
            continue;
        }
        for &v in &members[ao_atom[u]] {
            lambda_adjoint[(ao_shell[u], ao_shell[v])] += adj * x[v];
        }
    }
}

/// finalize_ktrue: the official post-stage symmetrizer
/// `K_ii = -1/4 * stage_ii`, `K_ij = -1/8 * (stage_ij + stage_ji)` (i != j) = `-1/8 (stage + stage^T)`.
pub fn finalize_ktrue(stage: &Matrix) -> Matrix {
    let mirrored = stage.transpose();
    let n = stage.nrows();
    let mut k = Matrix::zeros(n, n);
    for_each_row(&mut k, |i, row| {
        let words = i * n..(i + 1) * n;
        let (stage, mirrored) = (&stage.data()[words.clone()], &mirrored.data()[words]);
        for ((k, x), y) in row.iter_mut().zip(stage).zip(mirrored) {
            *k = -0.125 * (x + y);
        }
        row[i] = -0.25 * stage[i];
    });
    k
}

// V156 reference get_kfock S-transform blocks (BLAS-equivalent; validated to 4.4e-16 vs
// debug_dumps/exchange_dgemm_fixture_water_gxtb.json). get_kfock is DSYMM->DGEMM->DSYMM->DGEMM,
// composing K1 = 0.5*S*P1*S, then (after a non-BLAS scalar/helper block that mutates BOTH the temp
// and K) Kstage = Kbase + (P2 + 0.5*S*P3)*S, then K = finalize_ktrue(Kstage). CRITICAL: Kbase is the
// accumulator AFTER the scalar/helper block (reference-derived |Kbase - K1| ~ 0.78, NOT equal to K1), and
// P2 is the second dsymm's C_before (the scratch already holding the middle-pass), not a BLAS B operand.

/// First S-sandwich: `K1 = 0.5 * S * P1 * S` (dsymm T=S*P1 alpha=1; dgemm K1=0.5*T*S alpha=0.5).
pub fn exchange_first_s_sandwich(s: &Matrix, p1: &Matrix) -> Result<Matrix> {
    Ok(s.mul(p1)?.mul(s)?.scaled(0.5))
}

/// Final S-transform: `Kstage = Kbase + (P2 + 0.5*S*P3) * S`
/// (dsymm T = P2 + 0.5*S*P3 alpha=0.5 beta=1 C_before=P2; dgemm Kstage = Kbase + T*S alpha=1 beta=1).
pub fn exchange_final_s_transform(
    s: &Matrix,
    kbase: &Matrix,
    p2: &Matrix,
    p3: &Matrix,
) -> Result<Matrix> {
    let n = s.nrows();
    let half_s_p3 = s.mul(p3)?.scaled(0.5);
    let mut t = p2.clone();
    for i in 0..n {
        for j in 0..n {
            t[(i, j)] += half_s_p3[(i, j)];
        }
    }
    let ts = t.mul(s)?;
    let mut kstage = kbase.clone();
    for i in 0..n {
        for j in 0..n {
            kstage[(i, j)] += ts[(i, j)];
        }
    }
    Ok(kstage)
}

/// V161 UNIFIED get_kfock — the reference implementation's single-stage exchange Fock build.
///
/// Reconstructed and validated to 1e-16 against the reference implementation's converged
/// helper trace (`debug_dumps/exchange_helper_full_v143.json`) + the cycle-1 BLAS
/// fixture (`exchange_dgemm_fixture_water_gxtb.json`). The reference implementation accumulates MFX
/// (`g_shell`), BOCORR (`k_atom`), OFX (`lambda`) and RI into ONE staged buffer over
/// SHARED S-transform passes and a SINGLE `finalize_ktrue`, so the MFX×OFX cross
/// terms on the same off-diagonal block survive — unlike the production split into
/// three independently S-transformed + finalized adds (the under-polarization bug).
///
/// Pipeline (W1 = the total AO density `P`, confirmed Tr(P·S) = N_elec):
/// ```text
///   T1 = S·P ;  K1 = 0.5·S·P·S
///   P2    = shell(T1) + atom(T1) + fx(T1) + ri(T1)     # all 4 kernels, reads S·P
///   Kbase = shell(K1) + fx(K1) + ri(K1)                # no atom, reads K1
///   P3    = shell(P)  + fx(P)  + ri(P)                 # no atom, reads P
///   Kstage = Kbase + (P2 + 0.5·S·P3)·S
///   K      = finalize_ktrue(Kstage)
/// ```
/// Kernels (reference indexing): `g_shell[nsh,nsh]` MFX gamma, `k_atom[nat,nat]` BOCORR
/// (applied -4·, off-atom), `lambda[nsh,nsh]` onsite OFX (applied 0.5·, transpose,
/// same-atom), `ri[nsh]` (applied -2·, diagonal).
#[allow(clippy::too_many_arguments)]
pub fn kfock_unified(
    density: &Matrix,
    s: &Matrix,
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) -> Result<Matrix> {
    Ok(
        kfock_unified_with_adjoint(density, s, g_shell, k_atom, lambda, ri, ao_shell, ao_atom)?
            .fock,
    )
}

/// The PRE-finalize staged exchange buffer: `kstage[P]` such that the unified
/// exchange Fock is `finalize_ktrue(kstage[P]) = −⅛(kstage[P] + kstage[P]ᵀ)`.
/// Identical staging to [`kfock_unified`] (same helpers, same order), exposed
/// for the TD response module: the stage map is LINEAR in `density` and — with
/// its Frobenius density-adjoint [`kfock_stage_density_adjoint`] — defines the
/// pair-symmetric kernel extension to non-symmetric (transition) densities
/// (see `src/response/THEORY.md`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn kfock_stage(
    density: &Matrix,
    s: &Matrix,
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) -> Result<Matrix> {
    kfock_stage_with_metrics(
        density,
        [s, s],
        g_shell,
        k_atom,
        lambda,
        ri,
        ao_shell,
        ao_atom,
    )
}

/// The staged exchange with its two overlap factors independently supplied.
/// Each term is bilinear in the metrics and linear in the kernel bundle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kfock_stage_with_metrics(
    density: &Matrix,
    [left, right]: [&Matrix; 2],
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) -> Result<Matrix> {
    let n = density.nrows();
    let p1 = density;
    let t1 = left.mul(p1)?;
    let k1 = t1.mul(right)?.scaled(0.5);
    let mut diag_p = vec![0.0; n];
    let mut diag_sp = vec![0.0; n];
    let mut diag_sps = vec![0.0; n];
    for i in 0..n {
        diag_p[i] = p1[(i, i)];
        diag_sp[i] = t1[(i, i)];
        diag_sps[i] = 2.0 * k1[(i, i)];
    }
    let symv_p = onsite_fx_symv(&diag_p, lambda, ao_shell, ao_atom);
    let symv_sp = onsite_fx_symv(&diag_sp, lambda, ao_shell, ao_atom);
    let symv_sps = onsite_fx_symv(&diag_sps, lambda, ao_shell, ao_atom);

    let mut p2 = Matrix::zeros(n, n);
    shell_hadamard_add(&mut p2, &t1, g_shell, ao_shell);
    atom_hadamard_add(&mut p2, &t1, k_atom, ao_atom);
    onsite_fx_hadamard_add(&mut p2, &t1, lambda, ri, ao_shell, ao_atom);
    onsite_ri_hadamard_add(&mut p2, &t1, ri, ao_shell);
    for i in 0..n {
        p2[(i, i)] += 0.5 * symv_sp[i];
    }

    let mut kbase = Matrix::zeros(n, n);
    onsite_fx_hadamard_add(&mut kbase, &k1, lambda, ri, ao_shell, ao_atom);
    onsite_ri_hadamard_add(&mut kbase, &k1, ri, ao_shell);
    shell_hadamard_add(&mut kbase, &k1, g_shell, ao_shell);
    for i in 0..n {
        kbase[(i, i)] += 0.25 * symv_sps[i];
    }

    let mut p3 = Matrix::zeros(n, n);
    shell_hadamard_add(&mut p3, p1, g_shell, ao_shell);
    onsite_fx_hadamard_add(&mut p3, p1, lambda, ri, ao_shell, ao_atom);
    onsite_ri_hadamard_add(&mut p3, p1, ri, ao_shell);
    for i in 0..n {
        p3[(i, i)] += 0.5 * symv_p[i];
    }

    let half_s_p3 = left.mul(&p3)?.scaled(0.5);
    let mut t = p2.clone();
    t.add_assign(&half_s_p3)?;
    let mut kstage = kbase;
    kstage.add_assign(&t.mul(right)?)?;
    Ok(kstage)
}

/// Frobenius density-adjoint of the stage map: `M[D] = ∇_P tr(D · kstage[P])`
/// (the sensitivity seed on the stage output is `Dᵀ`). Backward sweep through
/// the same passes as [`kfock_stage`], reusing the per-pass adjoint helpers.
/// On symmetric input the stage map is self-adjoint (`M[D_s] = kstage[D_s]` up
/// to an antisymmetric remainder that the finalize symmetrization discards) —
/// asserted by the response-kernel tests. Assumes production (unit) DIAG probe
/// scales, like every other adjoint in this file.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kfock_stage_density_adjoint(
    d: &Matrix,
    s: &Matrix,
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) -> Result<Matrix> {
    kfock_stage_density_adjoint_with_metrics(
        d,
        [s, s],
        g_shell,
        k_atom,
        lambda,
        ri,
        ao_shell,
        ao_atom,
    )
}

/// Density adjoint with the independently supplied left and right metrics.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kfock_stage_density_adjoint_with_metrics(
    d: &Matrix,
    [left, right]: [&Matrix; 2],
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) -> Result<Matrix> {
    let n = d.nrows();
    // Seed: tr(D · kstage) = Σ_uv D_vu kstage_uv ⇒ ∂/∂kstage_uv = Dᵀ_uv.
    let stage_adjoint = d.transpose();

    // kstage = kbase + (p2 + 0.5·S·p3)·S.
    let kbase_adjoint = stage_adjoint.clone();
    let t_adjoint = stage_adjoint.mul(&right.transpose())?;
    let p2_adjoint = t_adjoint.clone();
    let p3_adjoint = left.transpose().mul(&t_adjoint)?.scaled(0.5);

    let mut t1_adjoint = Matrix::zeros(n, n);
    let mut k1_adjoint = Matrix::zeros(n, n);
    let mut p_adjoint = Matrix::zeros(n, n);
    let mut ri_scratch = vec![0.0; ri.len()];

    // Pass A (p2, input T1 = S·P): shell + atom + fx + ri + 0.5·diag(symv(diag)).
    for u in 0..n {
        for v in 0..n {
            let adj = p2_adjoint[(u, v)];
            t1_adjoint[(u, v)] += g_shell[(ao_shell[u], ao_shell[v])] * adj;
            if ao_atom[u] != ao_atom[v] {
                t1_adjoint[(u, v)] += -4.0 * k_atom[(ao_atom[u], ao_atom[v])] * adj;
            }
        }
    }
    onsite_fx_hadamard_x_adjoint_add(&mut t1_adjoint, lambda, ri, &p2_adjoint, ao_shell, ao_atom);
    onsite_ri_hadamard_adjoint_add(
        &mut t1_adjoint,
        &mut ri_scratch,
        &Matrix::zeros(n, n),
        &p2_adjoint,
        ri,
        ao_shell,
    );
    let mut symv_sp_adjoint = vec![0.0; n];
    for i in 0..n {
        symv_sp_adjoint[i] = 0.5 * p2_adjoint[(i, i)];
    }
    let mut diag_sp_adjoint = vec![0.0; n];
    onsite_fx_symv_x_adjoint_add(
        &mut diag_sp_adjoint,
        lambda,
        &symv_sp_adjoint,
        ao_shell,
        ao_atom,
    );
    for i in 0..n {
        t1_adjoint[(i, i)] += diag_sp_adjoint[i];
    }

    // Pass B (kbase, input K1 = 0.5·S·P·S): shell + fx + ri + 0.25·diag(symv(2·diag)).
    for u in 0..n {
        for v in 0..n {
            let adj = kbase_adjoint[(u, v)];
            k1_adjoint[(u, v)] += g_shell[(ao_shell[u], ao_shell[v])] * adj;
        }
    }
    onsite_fx_hadamard_x_adjoint_add(
        &mut k1_adjoint,
        lambda,
        ri,
        &kbase_adjoint,
        ao_shell,
        ao_atom,
    );
    onsite_ri_hadamard_adjoint_add(
        &mut k1_adjoint,
        &mut ri_scratch,
        &Matrix::zeros(n, n),
        &kbase_adjoint,
        ri,
        ao_shell,
    );
    let mut symv_sps_adjoint = vec![0.0; n];
    for i in 0..n {
        symv_sps_adjoint[i] = 0.25 * kbase_adjoint[(i, i)];
    }
    let mut diag_sps_adjoint = vec![0.0; n];
    onsite_fx_symv_x_adjoint_add(
        &mut diag_sps_adjoint,
        lambda,
        &symv_sps_adjoint,
        ao_shell,
        ao_atom,
    );
    for i in 0..n {
        k1_adjoint[(i, i)] += 2.0 * diag_sps_adjoint[i];
    }

    // Pass C (p3, input P): shell + fx + ri + 0.5·diag(symv(diag)).
    for u in 0..n {
        for v in 0..n {
            let adj = p3_adjoint[(u, v)];
            p_adjoint[(u, v)] += g_shell[(ao_shell[u], ao_shell[v])] * adj;
        }
    }
    onsite_fx_hadamard_x_adjoint_add(&mut p_adjoint, lambda, ri, &p3_adjoint, ao_shell, ao_atom);
    onsite_ri_hadamard_adjoint_add(
        &mut p_adjoint,
        &mut ri_scratch,
        &Matrix::zeros(n, n),
        &p3_adjoint,
        ri,
        ao_shell,
    );
    let mut symv_p_adjoint = vec![0.0; n];
    for i in 0..n {
        symv_p_adjoint[i] = 0.5 * p3_adjoint[(i, i)];
    }
    let mut diag_p_adjoint = vec![0.0; n];
    onsite_fx_symv_x_adjoint_add(
        &mut diag_p_adjoint,
        lambda,
        &symv_p_adjoint,
        ao_shell,
        ao_atom,
    );
    for i in 0..n {
        p_adjoint[(i, i)] += diag_p_adjoint[i];
    }

    // Chain to the density: T1 = S·P, K1 = 0.5·S·P·S.
    p_adjoint.add_assign(&left.transpose().mul(&t1_adjoint)?)?;
    p_adjoint.add_assign(
        &left
            .transpose()
            .mul(&k1_adjoint)?
            .mul(&right.transpose())?
            .scaled(0.5),
    )?;
    Ok(p_adjoint)
}

/// The adjoints of the stage map's REAL, SPIN-FREE kernel parameters
/// (`G`, `κ`, `λ`, `ri`) — the output of [`kfock_stage_kernel_adjoints`].
#[derive(Clone, Debug)]
pub(crate) struct KfockStageKernelAdjoints {
    /// `∂/∂G_ab` (MFX gamma, shell×shell).
    pub(crate) gamma: Matrix,
    /// `∂/∂κ_AB` (BOCORR, atom×atom).
    pub(crate) bocorr: Matrix,
    /// `∂/∂λ_ab` (onsite OFX, shell×shell).
    pub(crate) lambda: Matrix,
    /// `∂/∂ri_a` (per shell).
    pub(crate) ri: Vec<f64>,
}

/// The seed the ENERGY functional `E = ½⟨P, finalize_ktrue(kstage[P])⟩_F` puts
/// on the stage output, `Σ̄ = finalize_ktrue(½P) = −(1/16)(P + Pᵀ)`.
///
/// Written as the loop [`kfock_unified_with_adjoint`] runs rather than as the
/// closed form, because the two differ in the f64 ORDER of the two `+=` into
/// each off-diagonal element and this value feeds a bit-identity gate.
pub(crate) fn kfock_energy_stage_seed(density: &Matrix) -> Matrix {
    let n = density.nrows();
    if bitwise_symmetric(density) {
        // The loop below with both `+=` of an element read from one word.
        let mut stage_adjoint = density.clone();
        for value in stage_adjoint.data_mut() {
            let half = -0.125 * (0.5 * *value);
            *value = 0.0 + half + half;
        }
        for i in 0..n {
            stage_adjoint[(i, i)] = 0.0 + -0.25 * (0.5 * density[(i, i)]);
        }
        return stage_adjoint;
    }
    let fock_adjoint = density.scaled(0.5);
    let mut stage_adjoint = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if i == j {
                stage_adjoint[(i, i)] += -0.25 * fock_adjoint[(i, i)];
            } else {
                let value = -0.125 * fock_adjoint[(i, j)];
                stage_adjoint[(i, j)] += value;
                stage_adjoint[(j, i)] += value;
            }
        }
    }
    stage_adjoint
}

/// The kernel-parameter adjoints of the staged exchange as an explicit
/// **BILINEAR form** `B(D, X)` in the (output-sensitivity, density) pair:
///
/// ```text
///   B_ab(D, X) := ∂/∂λ_ab ⟨D, kstage_λ[X]⟩_F        (and likewise for G, κ, ri)
/// ```
///
/// # Why the bilinear form, and not another loop over spins (theory §15.3(f))
///
/// `kstage` is linear in the density slot and linear in each kernel parameter,
/// so `⟨D, kstage_λ[X]⟩_F` is bilinear in `(D, X)` and the parameter adjoint
/// `B(D, X)` is bilinear too. The production energy closes the two slots on the
/// SAME matrix, `D = Σ̄[P] = finalize_ktrue(½P)` and `X = P`, which makes
/// `lambda_adjoint` a QUADRATIC form in `P` — and a quadratic form does not
/// commute with a spin sum. Writing the non-collinear energy (theory 15.13) as
/// a Frobenius pairing,
///
/// ```text
///   tr( P^{στ} stage[P^{τσ}] )      = ⟨ (P^{στ})ᵀ , stage[P^{τσ}] ⟩_F
///   tr( P^{στ} (stage[P^{στ}])† )   = ⟨ P^{στ} , stage[conj(P^{στ})] ⟩_F
/// ```
///
/// (the second line uses `stage[Y]* = stage[Y*]`, i.e. that the stage contains
/// no conjugation — the same C-linearity that carries the covariance lemma
/// 15.4), so
///
/// ```text
///   ∂E_x^{NC}/∂λ_ab = −⅛ Σ_{στ} Re[ B_ab( (P^{στ})ᵀ , P^{τσ} )
///                                  + B_ab( P^{στ} , conj(P^{στ}) ) ] .
/// ```
///
/// Each `B` is evaluated on REAL matrices through the C-bilinear split
/// `Re B(D_r + iD_i, X_r + iX_i) = B(D_r, X_r) − B(D_i, X_i)`. The two slots
/// are DIFFERENT matrices in every off-diagonal term, which is exactly what
/// [`kfock_unified_with_adjoint`] cannot express: it exposes `B(Σ̄[P], P)` for
/// one real `P` at a time, and the ring `B(P^{αβ}, P^{βα})` is not of that
/// shape for any single argument.
///
/// # Collinear reduction (the bit-identity gate)
///
/// With `D = kfock_energy_stage_seed(P)` and `X = P` this reproduces
/// [`kfock_unified_with_adjoint`]'s `lambda_adjoint`, `ri_adjoint`,
/// `gamma_adjoint` and `bocorr_adjoint` BIT FOR BIT: the forward quantities
/// (`T1`, `K1`, the three `diag` vectors) are the same expressions, the
/// backward seeds (`kbase_adjoint`, `p2_adjoint`, `p3_adjoint`) are the same
/// products, and every `+=` into each of the four accumulators happens in the
/// same order. The interleaved writes production makes into `t1_adjoint` /
/// `k1_adjoint` / `overlap_adjoint` are omitted here — they are DIFFERENT
/// accumulators, so dropping them cannot move an f64 word of these four.
/// Gated in `spin::noncollinear`
/// (`the_bilinear_stage_kernel_adjoint_reproduces_production_bit_for_bit`).
///
/// Assumes production (unit) DIAG probe scales, like every other adjoint here.
///
/// # Errors
///
/// [`GxtbError::DimensionMismatch`] when `seed` and `density` are not the same
/// square shape.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kfock_stage_kernel_adjoints(
    seed: &Matrix,
    density: &Matrix,
    s: &Matrix,
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) -> Result<KfockStageKernelAdjoints> {
    kfock_stage_kernel_adjoints_with_metrics(
        seed,
        density,
        [s, s],
        g_shell,
        k_atom,
        lambda,
        ri,
        ao_shell,
        ao_atom,
    )
}

/// Kernel adjoints with the independently supplied left and right metrics.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kfock_stage_kernel_adjoints_with_metrics(
    seed: &Matrix,
    density: &Matrix,
    [left, right]: [&Matrix; 2],
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) -> Result<KfockStageKernelAdjoints> {
    let n = density.nrows();
    if density.ncols() != n || seed.nrows() != n || seed.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "bilinear stage kernel adjoint".to_string(),
            expected: format!("{n}x{n} seed and density"),
            actual: format!(
                "{}x{} seed, {}x{} density",
                seed.nrows(),
                seed.ncols(),
                density.nrows(),
                density.ncols()
            ),
        });
    }
    let p1 = density;
    let t1 = left.mul(p1)?;
    let k1 = t1.mul(right)?.scaled(0.5);
    let mut diag_p = vec![0.0; n];
    let mut diag_sp = vec![0.0; n];
    let mut diag_sps = vec![0.0; n];
    for i in 0..n {
        diag_p[i] = p1[(i, i)];
        diag_sp[i] = t1[(i, i)];
        diag_sps[i] = 2.0 * k1[(i, i)];
    }

    // The backward seeds, in production's order and with production's products.
    let kbase_adjoint = seed.clone();
    let t_adjoint = seed.mul(&right.transpose())?;
    let p2_adjoint = t_adjoint.clone();
    let p3_adjoint = left.transpose().mul(&t_adjoint)?.scaled(0.5);

    let mut gamma_adjoint = Matrix::zeros(g_shell.nrows(), g_shell.ncols());
    let mut bocorr_adjoint = Matrix::zeros(k_atom.nrows(), k_atom.ncols());
    let mut lambda_adjoint = Matrix::zeros(lambda.nrows(), lambda.ncols());
    let mut ri_adjoint = vec![0.0; ri.len()];
    // The `onsite_ri_*` helper writes the density adjoint and the `ri` adjoint
    // in ONE pass; only the second is wanted here, so the first goes into a
    // discarded buffer rather than being re-derived (which would risk drifting
    // from the shared helper).
    let mut discarded_x_adjoint = Matrix::zeros(n, n);

    // Pass A (p2, input T1 = S·P): shell + atom + fx + ri.
    for u in 0..n {
        for v in 0..n {
            let adj = p2_adjoint[(u, v)];
            let shell_u = ao_shell[u];
            let shell_v = ao_shell[v];
            gamma_adjoint[(shell_u, shell_v)] += t1[(u, v)] * adj;
            if ao_atom[u] != ao_atom[v] {
                bocorr_adjoint[(ao_atom[u], ao_atom[v])] += -4.0 * t1[(u, v)] * adj;
            }
        }
    }
    onsite_fx_hadamard_lambda_adjoint_add(
        &mut lambda_adjoint,
        &mut ri_adjoint,
        &t1,
        &p2_adjoint,
        ao_shell,
        ao_atom,
    );
    onsite_ri_hadamard_adjoint_add(
        &mut discarded_x_adjoint,
        &mut ri_adjoint,
        &t1,
        &p2_adjoint,
        ri,
        ao_shell,
    );

    // Pass B (kbase, input K1 = ½·S·P·S): shell + fx + ri, NO atom.
    for u in 0..n {
        for v in 0..n {
            let adj = kbase_adjoint[(u, v)];
            gamma_adjoint[(ao_shell[u], ao_shell[v])] += k1[(u, v)] * adj;
        }
    }
    onsite_fx_hadamard_lambda_adjoint_add(
        &mut lambda_adjoint,
        &mut ri_adjoint,
        &k1,
        &kbase_adjoint,
        ao_shell,
        ao_atom,
    );
    onsite_ri_hadamard_adjoint_add(
        &mut discarded_x_adjoint,
        &mut ri_adjoint,
        &k1,
        &kbase_adjoint,
        ri,
        ao_shell,
    );

    // Pass C (p3, input P): shell + fx + ri, NO atom.
    for u in 0..n {
        for v in 0..n {
            let adj = p3_adjoint[(u, v)];
            gamma_adjoint[(ao_shell[u], ao_shell[v])] += p1[(u, v)] * adj;
        }
    }
    onsite_fx_hadamard_lambda_adjoint_add(
        &mut lambda_adjoint,
        &mut ri_adjoint,
        p1,
        &p3_adjoint,
        ao_shell,
        ao_atom,
    );
    onsite_ri_hadamard_adjoint_add(
        &mut discarded_x_adjoint,
        &mut ri_adjoint,
        p1,
        &p3_adjoint,
        ri,
        ao_shell,
    );

    // The three `symv` diagonal placements.
    let mut symv_sp_adjoint = vec![0.0; n];
    let mut symv_sps_adjoint = vec![0.0; n];
    let mut symv_p_adjoint = vec![0.0; n];
    for i in 0..n {
        symv_sp_adjoint[i] += 0.5 * p2_adjoint[(i, i)];
        symv_sps_adjoint[i] += 0.25 * kbase_adjoint[(i, i)];
        symv_p_adjoint[i] += 0.5 * p3_adjoint[(i, i)];
    }
    onsite_fx_symv_lambda_adjoint_add(
        &mut lambda_adjoint,
        &diag_sp,
        &symv_sp_adjoint,
        ao_shell,
        ao_atom,
    );
    onsite_fx_symv_lambda_adjoint_add(
        &mut lambda_adjoint,
        &diag_sps,
        &symv_sps_adjoint,
        ao_shell,
        ao_atom,
    );
    onsite_fx_symv_lambda_adjoint_add(
        &mut lambda_adjoint,
        &diag_p,
        &symv_p_adjoint,
        ao_shell,
        ao_atom,
    );

    Ok(KfockStageKernelAdjoints {
        gamma: gamma_adjoint,
        bocorr: bocorr_adjoint,
        lambda: lambda_adjoint,
        ri: ri_adjoint,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn kfock_unified_with_adjoint(
    density: &Matrix,
    s: &Matrix,
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) -> Result<KfockUnifiedResult> {
    kfock_with_adjoint_seed(
        density, s, g_shell, k_atom, lambda, ri, ao_shell, ao_atom, None,
    )
}

/// Apply the production reverse sweep to the real contraction
/// `⟨seed, kstage[density]⟩` when a stage sensitivity is supplied.
/// The energy and Fock fields describe the ordinary unified exchange stage.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kfock_with_adjoint_seed(
    density: &Matrix,
    s: &Matrix,
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
    seed: Option<&Matrix>,
) -> Result<KfockUnifiedResult> {
    let parts = kfock_unified_parts(
        density,
        s,
        g_shell,
        k_atom,
        lambda,
        ri,
        ao_shell,
        ao_atom,
        KfockOutputs::Full,
        seed,
        None,
        false,
    )?;
    let missing = || {
        GxtbError::InvalidInput(
            "the full unified exchange lost one of its geometry adjoints".to_string(),
        )
    };
    Ok(KfockUnifiedResult {
        energy: parts.energy,
        fock: parts.fock,
        overlap_adjoint: parts.overlap_adjoint.ok_or_else(missing)?,
        gamma_adjoint: parts.gamma_adjoint.ok_or_else(missing)?,
        bocorr_adjoint: parts.bocorr_adjoint.ok_or_else(missing)?,
        lambda_adjoint: parts.lambda_adjoint,
        ri_adjoint: parts.ri_adjoint,
    })
}

/// What an SCF cycle reads of the unified exchange (see [`kfock_unified_scf`]).
#[derive(Clone, Debug)]
pub(crate) struct KfockScfResult {
    pub(crate) energy: f64,
    pub(crate) fock: Matrix,
    /// `∂E/∂λ_ab` — the OFX level-shift (VSH) leg reads it every cycle.
    pub(crate) lambda_adjoint: Matrix,
    /// `∂E/∂ri_a`, read by the same leg.
    pub(crate) ri_adjoint: Vec<f64>,
}

/// [`kfock_unified_with_adjoint`] for an SCF CYCLE: the energy, the Fock and
/// the `λ`/`ri` adjoints the OFX level-shift leg reads, WITHOUT the overlap,
/// `G` and `κ` adjoints (and the `T1`/`K1` adjoints that only feed the
/// overlap one), which only the gradient reads (design §12 (the scaling survey): they were
/// ~13 of the ~24 `nao²` matrices the exchange stage held at the SCF peak).
///
/// Every value it returns is, bit for bit, the corresponding field of
/// [`kfock_unified_with_adjoint`]: both run [`kfock_unified_parts`], whose
/// forward stage is shared verbatim and whose `λ`/`ri` accumulators receive
/// the same `+=` sequence in either mode — the skipped work writes only to
/// accumulators this variant does not return.
///
/// `torus` takes the products per k point, for matrices that are all
/// translation-invariant on it. `reuse_products` reads two products of the
/// adjoint stage from the forward one; the results then differ in the last
/// digits from the full variant.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kfock_unified_scf(
    density: &Matrix,
    s: &Matrix,
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
    torus: Option<&TorusAlgebra>,
    reuse_products: bool,
) -> Result<KfockScfResult> {
    let parts = kfock_unified_parts(
        density,
        s,
        g_shell,
        k_atom,
        lambda,
        ri,
        ao_shell,
        ao_atom,
        KfockOutputs::Scf,
        None,
        torus,
        reuse_products,
    )?;
    Ok(KfockScfResult {
        energy: parts.energy,
        fock: parts.fock,
        lambda_adjoint: parts.lambda_adjoint,
        ri_adjoint: parts.ri_adjoint,
    })
}

/// `matrix *= scale` word by word: [`Matrix::scaled`] without its copy (the
/// same `*value *= scale` on the same words).
fn scale_in_place(matrix: &mut Matrix, scale: f64) {
    for value in matrix.data_mut() {
        *value *= scale;
    }
}

/// Every mirrored pair of words of a square matrix equal bit for bit.
fn bitwise_symmetric(matrix: &Matrix) -> bool {
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return false;
    }
    let mut symmetric = true;
    crate::matrix::for_each_tile(n, n, |i, j| {
        symmetric &= matrix[(i, j)].to_bits() == matrix[(j, i)].to_bits();
    });
    symmetric
}

/// Which outputs of [`kfock_unified_parts`] the caller reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KfockOutputs {
    /// Everything [`KfockUnifiedResult`] carries.
    Full,
    /// Energy, Fock and the `λ`/`ri` adjoints ([`KfockScfResult`]).
    Scf,
}

/// The outputs of [`kfock_unified_parts`]; the three geometry adjoints are
/// `Some` exactly in [`KfockOutputs::Full`].
struct KfockParts {
    energy: f64,
    fock: Matrix,
    lambda_adjoint: Matrix,
    ri_adjoint: Vec<f64>,
    overlap_adjoint: Option<Matrix>,
    gamma_adjoint: Option<Matrix>,
    bocorr_adjoint: Option<Matrix>,
}

/// The unified exchange stage and its adjoints — the one body behind
/// [`kfock_unified_with_adjoint`] and [`kfock_unified_scf`].
///
/// design §12 (the scaling survey) (memory): every `nao²` buffer is released after its last
/// read instead of at the end of the function; `P2` and `Kbase` are MOVED
/// into `T` and `Kstage` (they were cloned and kept for a diagnostic dump,
/// which now keeps its own copies); `kbase_adjoint` and `p2_adjoint`, clones
/// of `stage_adjoint` and `t_adjoint` that nothing writes, are borrows of the
/// same words; `P1ᵀ` is formed just before its one product. That changes WHEN
/// a buffer exists, never what is computed or in which order: every
/// expression, and every `+=` into every accumulator, is the former body's,
/// in the former order (`the_scf_exchange_is_the_full_exchange_bit_for_bit`
/// gates the two modes against each other, the bit-parity snapshots the
/// whole).
#[allow(clippy::too_many_arguments)]
fn kfock_unified_parts(
    density: &Matrix,
    s: &Matrix,
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
    outputs: KfockOutputs,
    seed: Option<&Matrix>,
    torus: Option<&TorusAlgebra>,
    reuse_products: bool,
) -> Result<KfockParts> {
    let full = outputs == KfockOutputs::Full;
    let n = density.nrows();
    let p1 = density;
    // design §12 (the scaling survey) (memory, D3): the passes below run in the order that keeps
    // the fewest `nao²` buffers alive — Pass C and `½S·P3` first, then Pass A
    // folded into `T` at once, then Pass B — and every `.scaled(0.5)` of a
    // temporary scales that temporary in place. The passes read disjoint
    // inputs and fill their own buffers, so the order touches no word;
    // `Matrix::scaled` is `clone` + `*value *= scale`, the in-place form the
    // same multiplication without the copy.
    let t1 = product(torus, s, p1)?; // S·P  (1st DSYMM)
    let mut k1 = product(torus, &t1, s)?; // 0.5·S·P·S  (1st DGEMM)
    scale_in_place(&mut k1, 0.5);
    let mut diag_p = vec![0.0; n];
    let mut diag_sp = vec![0.0; n];
    let mut diag_sps = vec![0.0; n];
    for i in 0..n {
        diag_p[i] = p1[(i, i)];
        diag_sp[i] = t1[(i, i)];
        diag_sps[i] = 2.0 * k1[(i, i)];
    }
    let symv_p = onsite_fx_symv(&diag_p, lambda, ao_shell, ao_atom);
    let symv_sp = onsite_fx_symv(&diag_sp, lambda, ao_shell, ao_atom);
    let symv_sps = onsite_fx_symv(&diag_sps, lambda, ao_shell, ao_atom);
    let dump_stages = crate::diagnostics::flag("DIAG_DUMP_KSTAGES");

    // Pass C -> P3  (reads W1 = P; kernels shell + fx + ri, NO atom).
    let mut p3 = Matrix::zeros(n, n);
    shell_hadamard_add(&mut p3, p1, g_shell, ao_shell);
    onsite_fx_hadamard_add(&mut p3, p1, lambda, ri, ao_shell, ao_atom);
    onsite_ri_hadamard_add(&mut p3, p1, ri, ao_shell);
    for i in 0..n {
        p3[(i, i)] += 0.5 * symv_p[i];
    }
    let mut half_s_p3 = product(torus, s, &p3)?;
    scale_in_place(&mut half_s_p3, 0.5);
    // `P3ᵀ` is read by the overlap adjoint alone; DIAG_DUMP_KSTAGES keeps P3
    // itself. Otherwise P3 goes here.
    let p3_t = full.then(|| p3.transpose());
    let dump_p3 = dump_stages.then_some(p3);

    // Pass A -> P2  (reads T1 = S·P; kernels shell + atom + fx + ri), which
    // becomes T = P2 + ½S·P3 at once.
    let mut p2 = Matrix::zeros(n, n);
    shell_hadamard_add(&mut p2, &t1, g_shell, ao_shell);
    atom_hadamard_add(&mut p2, &t1, k_atom, ao_atom);
    onsite_fx_hadamard_add(&mut p2, &t1, lambda, ri, ao_shell, ao_atom);
    onsite_ri_hadamard_add(&mut p2, &t1, ri, ao_shell);
    for i in 0..n {
        p2[(i, i)] += 0.5 * symv_sp[i];
    }
    // DIAG_DUMP_KSTAGES reads P2 and Kbase after they have become T and
    // Kstage: copies for it, and only for it.
    let dump_p2 = dump_stages.then(|| p2.clone());
    let mut t = p2;
    t.add_assign(&half_s_p3)?;
    drop(half_s_p3);

    // Pass B -> Kbase  (reads K1 = 0.5·S·P·S; kernels fx + ri + shell, NO atom).
    let mut kbase = Matrix::zeros(n, n);
    onsite_fx_hadamard_add(&mut kbase, &k1, lambda, ri, ao_shell, ao_atom);
    onsite_ri_hadamard_add(&mut kbase, &k1, ri, ao_shell);
    shell_hadamard_add(&mut kbase, &k1, g_shell, ao_shell);
    for i in 0..n {
        kbase[(i, i)] += 0.25 * symv_sps[i];
    }
    let dump_copies = match (dump_p2, dump_p3) {
        (Some(p2), Some(p3)) => Some((p2, kbase.clone(), p3)),
        _ => None,
    };

    let mut kstage = kbase;
    kstage.add_assign(&product(torus, &t, s)?)?;
    let fock = finalize_ktrue(&kstage);
    let energy = 0.5 * density.trace_product(&fock)?;

    // DIAG_DUMP_KSTAGES: write the stage buffers for elementwise comparison
    // against a reference pass-buffer fixture (overwrites each call; the last
    // call of a STEP_FROM run is the rho_bin evaluation).
    if let Some((p2, kbase, p3)) = &dump_copies {
        let mut out = String::new();
        for (name, m) in [
            ("t1", &t1),
            ("k1", &k1),
            ("p2", p2),
            ("kbase", kbase),
            ("p3", p3),
            ("kstage", &kstage),
            ("fock", &fock),
        ] {
            out.push_str(&format!("DIMS {} {} {}\n", name, m.nrows(), m.ncols()));
            for j in 0..m.ncols() {
                for i in 0..m.nrows() {
                    out.push_str(&format!(
                        "KS {} {} {:.12e}\n",
                        name,
                        i + m.nrows() * j,
                        m[(i, j)]
                    ));
                }
            }
        }
        let _ = std::fs::write("debug_dumps/rust_kstages.txt", out);
    }
    drop(dump_copies);
    drop(kstage);

    // The seed `Σ̄ = finalize_ktrue(½P)` — moved verbatim into
    // [`kfock_energy_stage_seed`] so the bilinear generalization
    // [`kfock_stage_kernel_adjoints`] can be driven from the SAME f64 words
    // (theory §15.5 item 5).
    let stage_adjoint = seed
        .cloned()
        .unwrap_or_else(|| kfock_energy_stage_seed(density));

    let kbase_adjoint = &stage_adjoint;
    // `Sᵀ`: the overlap itself when it is symmetric word for word (the
    // products below then read the very words a transpose would hold, in the
    // same layout); an explicit transpose otherwise.
    let s_transposed = (!bitwise_symmetric(s)).then(|| s.transpose());
    let s_t = s_transposed.as_ref().unwrap_or(s);
    // For the energy seed `−P/8` of symmetric `P` and `S`, the two adjoints are
    // the products the stage began with: `−(S P)ᵀ/8` and `−(½ S P S)/8`.
    let reuses_products = reuse_products
        && !full
        && seed.is_none()
        && bitwise_symmetric(density)
        && bitwise_symmetric(s);
    let t_adjoint = if reuses_products {
        let mut t_adjoint = t1.transpose();
        scale_in_place(&mut t_adjoint, -0.125);
        t_adjoint
    } else {
        stage_adjoint.mul(s_t)?
    };
    let mut overlap_adjoint = match &p3_t {
        Some(p3_t) => {
            let mut overlap_adjoint = t.transpose().mul(&stage_adjoint)?;
            let mut half_term = t_adjoint.mul(p3_t)?;
            scale_in_place(&mut half_term, 0.5);
            overlap_adjoint.add_assign(&half_term)?;
            Some(overlap_adjoint)
        }
        None => None,
    };
    drop(p3_t);
    drop(t);
    let p2_adjoint = &t_adjoint;
    let p3_adjoint = if reuses_products {
        k1.scaled(-0.125)
    } else {
        let mut p3_adjoint = s_t.mul(&t_adjoint)?;
        scale_in_place(&mut p3_adjoint, 0.5);
        p3_adjoint
    };

    let mut t1_adjoint = full.then(|| Matrix::zeros(n, n));
    let mut k1_adjoint = full.then(|| Matrix::zeros(n, n));
    let mut gamma_adjoint = full.then(|| Matrix::zeros(g_shell.nrows(), g_shell.ncols()));
    let mut bocorr_adjoint = full.then(|| Matrix::zeros(k_atom.nrows(), k_atom.ncols()));
    let mut lambda_adjoint = Matrix::zeros(lambda.nrows(), lambda.ncols());
    let mut ri_adjoint = vec![0.0; ri.len()];

    if let (Some(t1_adjoint), Some(gamma_adjoint), Some(bocorr_adjoint)) = (
        t1_adjoint.as_mut(),
        gamma_adjoint.as_mut(),
        bocorr_adjoint.as_mut(),
    ) {
        for u in 0..n {
            for v in 0..n {
                let adj = p2_adjoint[(u, v)];
                let shell_u = ao_shell[u];
                let shell_v = ao_shell[v];
                t1_adjoint[(u, v)] += g_shell[(shell_u, shell_v)] * adj;
                gamma_adjoint[(shell_u, shell_v)] += t1[(u, v)] * adj;
                if ao_atom[u] != ao_atom[v] {
                    let atom_u = ao_atom[u];
                    let atom_v = ao_atom[v];
                    t1_adjoint[(u, v)] += -4.0 * k_atom[(atom_u, atom_v)] * adj;
                    bocorr_adjoint[(atom_u, atom_v)] += -4.0 * t1[(u, v)] * adj;
                }
            }
        }
    }
    onsite_fx_hadamard_lambda_adjoint_add(
        &mut lambda_adjoint,
        &mut ri_adjoint,
        &t1,
        p2_adjoint,
        ao_shell,
        ao_atom,
    );
    if let Some(t1_adjoint) = t1_adjoint.as_mut() {
        onsite_fx_hadamard_x_adjoint_add(t1_adjoint, lambda, ri, p2_adjoint, ao_shell, ao_atom);
    }
    onsite_ri_hadamard_adjoint_add_into(
        t1_adjoint.as_mut(),
        &mut ri_adjoint,
        &t1,
        p2_adjoint,
        ri,
        ao_shell,
    );

    if let (Some(k1_adjoint), Some(gamma_adjoint)) = (k1_adjoint.as_mut(), gamma_adjoint.as_mut()) {
        for u in 0..n {
            for v in 0..n {
                let adj = kbase_adjoint[(u, v)];
                let shell_u = ao_shell[u];
                let shell_v = ao_shell[v];
                k1_adjoint[(u, v)] += g_shell[(shell_u, shell_v)] * adj;
                gamma_adjoint[(shell_u, shell_v)] += k1[(u, v)] * adj;
            }
        }
    }
    onsite_fx_hadamard_lambda_adjoint_add(
        &mut lambda_adjoint,
        &mut ri_adjoint,
        &k1,
        kbase_adjoint,
        ao_shell,
        ao_atom,
    );
    if let Some(k1_adjoint) = k1_adjoint.as_mut() {
        onsite_fx_hadamard_x_adjoint_add(k1_adjoint, lambda, ri, kbase_adjoint, ao_shell, ao_atom);
    }
    onsite_ri_hadamard_adjoint_add_into(
        k1_adjoint.as_mut(),
        &mut ri_adjoint,
        &k1,
        kbase_adjoint,
        ri,
        ao_shell,
    );
    drop(k1);

    if let Some(gamma_adjoint) = gamma_adjoint.as_mut() {
        for u in 0..n {
            for v in 0..n {
                let adj = p3_adjoint[(u, v)];
                let shell_u = ao_shell[u];
                let shell_v = ao_shell[v];
                gamma_adjoint[(shell_u, shell_v)] += p1[(u, v)] * adj;
            }
        }
    }
    onsite_fx_hadamard_lambda_adjoint_add(
        &mut lambda_adjoint,
        &mut ri_adjoint,
        p1,
        &p3_adjoint,
        ao_shell,
        ao_atom,
    );
    // The `P1` adjoint of this helper was a write-only `nao²` buffer: only
    // its `ri` accumulation is read.
    onsite_ri_hadamard_adjoint_add_into(None, &mut ri_adjoint, p1, &p3_adjoint, ri, ao_shell);

    let mut symv_sp_adjoint = vec![0.0; n];
    let mut symv_sps_adjoint = vec![0.0; n];
    let mut symv_p_adjoint = vec![0.0; n];
    for i in 0..n {
        symv_sp_adjoint[i] += 0.5 * p2_adjoint[(i, i)];
        symv_sps_adjoint[i] += 0.25 * kbase_adjoint[(i, i)];
        symv_p_adjoint[i] += 0.5 * p3_adjoint[(i, i)];
    }
    drop(p3_adjoint);
    drop(t_adjoint);
    drop(stage_adjoint);
    onsite_fx_symv_lambda_adjoint_add(
        &mut lambda_adjoint,
        &diag_sp,
        &symv_sp_adjoint,
        ao_shell,
        ao_atom,
    );
    let mut diag_sp_adjoint = vec![0.0; n];
    if full {
        onsite_fx_symv_x_adjoint_add(
            &mut diag_sp_adjoint,
            lambda,
            &symv_sp_adjoint,
            ao_shell,
            ao_atom,
        );
    }
    onsite_fx_symv_lambda_adjoint_add(
        &mut lambda_adjoint,
        &diag_sps,
        &symv_sps_adjoint,
        ao_shell,
        ao_atom,
    );
    let mut diag_sps_adjoint = vec![0.0; n];
    if full {
        onsite_fx_symv_x_adjoint_add(
            &mut diag_sps_adjoint,
            lambda,
            &symv_sps_adjoint,
            ao_shell,
            ao_atom,
        );
    }
    onsite_fx_symv_lambda_adjoint_add(
        &mut lambda_adjoint,
        &diag_p,
        &symv_p_adjoint,
        ao_shell,
        ao_atom,
    );

    if let (Some(overlap_adjoint), Some(mut t1_adjoint), Some(mut k1_adjoint)) =
        (overlap_adjoint.as_mut(), t1_adjoint, k1_adjoint)
    {
        for i in 0..n {
            t1_adjoint[(i, i)] += diag_sp_adjoint[i];
            k1_adjoint[(i, i)] += 2.0 * diag_sps_adjoint[i];
        }
        let mut half_term = k1_adjoint.mul(s_t)?;
        scale_in_place(&mut half_term, 0.5);
        t1_adjoint.add_assign(&half_term)?;
        drop(half_term);
        let mut half_term = t1.transpose().mul(&k1_adjoint)?;
        scale_in_place(&mut half_term, 0.5);
        overlap_adjoint.add_assign(&half_term)?;
        drop(half_term);
        drop(k1_adjoint);
        let p1_t = p1.transpose();
        overlap_adjoint.add_assign(&t1_adjoint.mul(&p1_t)?)?;
    }

    Ok(KfockParts {
        energy,
        fock,
        lambda_adjoint,
        ri_adjoint,
        overlap_adjoint,
        gamma_adjoint,
        bocorr_adjoint,
    })
}

/// design §12 (the scaling survey) memory gates: the restructured unified exchange against the
/// body it replaced, and its SCF mode against its full mode, `to_bits`.
#[cfg(test)]
mod memory_gates {
    use super::*;

    /// The former `kfock_unified_with_adjoint`, VERBATIM (every buffer alive
    /// to the end, the clones, `P1ᵀ` up front) — the reference arm.
    #[allow(clippy::too_many_arguments)]
    fn legacy_kfock_unified_with_adjoint(
        density: &Matrix,
        s: &Matrix,
        g_shell: &Matrix,
        k_atom: &Matrix,
        lambda: &Matrix,
        ri: &[f64],
        ao_shell: &[usize],
        ao_atom: &[usize],
    ) -> Result<KfockUnifiedResult> {
        let n = density.nrows();
        let p1 = density;
        let t1 = s.mul(p1)?; // S·P  (1st DSYMM)
        let k1 = t1.mul(s)?.scaled(0.5); // 0.5·S·P·S  (1st DGEMM)
        let mut diag_p = vec![0.0; n];
        let mut diag_sp = vec![0.0; n];
        let mut diag_sps = vec![0.0; n];
        for i in 0..n {
            diag_p[i] = p1[(i, i)];
            diag_sp[i] = t1[(i, i)];
            diag_sps[i] = 2.0 * k1[(i, i)];
        }
        let symv_p = onsite_fx_symv(&diag_p, lambda, ao_shell, ao_atom);
        let symv_sp = onsite_fx_symv(&diag_sp, lambda, ao_shell, ao_atom);
        let symv_sps = onsite_fx_symv(&diag_sps, lambda, ao_shell, ao_atom);

        // Pass A -> P2  (reads T1 = S·P; kernels shell + atom + fx + ri).
        let mut p2 = Matrix::zeros(n, n);
        shell_hadamard_add(&mut p2, &t1, g_shell, ao_shell);
        atom_hadamard_add(&mut p2, &t1, k_atom, ao_atom);
        onsite_fx_hadamard_add(&mut p2, &t1, lambda, ri, ao_shell, ao_atom);
        onsite_ri_hadamard_add(&mut p2, &t1, ri, ao_shell);
        for i in 0..n {
            p2[(i, i)] += 0.5 * symv_sp[i];
        }

        // Pass B -> Kbase  (reads K1 = 0.5·S·P·S; kernels fx + ri + shell, NO atom).
        let mut kbase = Matrix::zeros(n, n);
        onsite_fx_hadamard_add(&mut kbase, &k1, lambda, ri, ao_shell, ao_atom);
        onsite_ri_hadamard_add(&mut kbase, &k1, ri, ao_shell);
        shell_hadamard_add(&mut kbase, &k1, g_shell, ao_shell);
        for i in 0..n {
            kbase[(i, i)] += 0.25 * symv_sps[i];
        }

        // Pass C -> P3  (reads W1 = P; kernels shell + fx + ri, NO atom).
        let mut p3 = Matrix::zeros(n, n);
        shell_hadamard_add(&mut p3, p1, g_shell, ao_shell);
        onsite_fx_hadamard_add(&mut p3, p1, lambda, ri, ao_shell, ao_atom);
        onsite_ri_hadamard_add(&mut p3, p1, ri, ao_shell);
        for i in 0..n {
            p3[(i, i)] += 0.5 * symv_p[i];
        }

        let half_s_p3 = s.mul(&p3)?.scaled(0.5);
        let mut t = p2.clone();
        t.add_assign(&half_s_p3)?;
        let mut kstage = kbase.clone();
        kstage.add_assign(&t.mul(s)?)?;
        let fock = finalize_ktrue(&kstage);
        let energy = 0.5 * density.trace_product(&fock)?;

        // DIAG_DUMP_KSTAGES: write the stage buffers for elementwise comparison
        // against a reference pass-buffer fixture (overwrites each call; the last
        // call of a STEP_FROM run is the rho_bin evaluation).
        if crate::diagnostics::flag("DIAG_DUMP_KSTAGES") {
            let mut out = String::new();
            for (name, m) in [
                ("t1", &t1),
                ("k1", &k1),
                ("p2", &p2),
                ("kbase", &kbase),
                ("p3", &p3),
                ("kstage", &kstage),
                ("fock", &fock),
            ] {
                out.push_str(&format!("DIMS {} {} {}\n", name, m.nrows(), m.ncols()));
                for j in 0..m.ncols() {
                    for i in 0..m.nrows() {
                        out.push_str(&format!(
                            "KS {} {} {:.12e}\n",
                            name,
                            i + m.nrows() * j,
                            m[(i, j)]
                        ));
                    }
                }
            }
            let _ = std::fs::write("debug_dumps/rust_kstages.txt", out);
        }

        // The seed `Σ̄ = finalize_ktrue(½P)` — moved verbatim into
        // [`kfock_energy_stage_seed`] so the bilinear generalization
        // [`kfock_stage_kernel_adjoints`] can be driven from the SAME f64 words
        // (theory §15.5 item 5).
        let stage_adjoint = kfock_energy_stage_seed(density);

        let kbase_adjoint = stage_adjoint.clone();
        let s_t = s.transpose();
        let p3_t = p3.transpose();
        let p1_t = p1.transpose();
        let t_adjoint = stage_adjoint.mul(&s_t)?;
        let mut overlap_adjoint = t.transpose().mul(&stage_adjoint)?;
        overlap_adjoint.add_assign(&t_adjoint.mul(&p3_t)?.scaled(0.5))?;
        let p2_adjoint = t_adjoint.clone();
        let p3_adjoint = s_t.mul(&t_adjoint)?.scaled(0.5);

        let mut t1_adjoint = Matrix::zeros(n, n);
        let mut k1_adjoint = Matrix::zeros(n, n);
        let mut gamma_adjoint = Matrix::zeros(g_shell.nrows(), g_shell.ncols());
        let mut bocorr_adjoint = Matrix::zeros(k_atom.nrows(), k_atom.ncols());
        let mut lambda_adjoint = Matrix::zeros(lambda.nrows(), lambda.ncols());
        let mut ri_adjoint = vec![0.0; ri.len()];

        for u in 0..n {
            for v in 0..n {
                let adj = p2_adjoint[(u, v)];
                let shell_u = ao_shell[u];
                let shell_v = ao_shell[v];
                t1_adjoint[(u, v)] += g_shell[(shell_u, shell_v)] * adj;
                gamma_adjoint[(shell_u, shell_v)] += t1[(u, v)] * adj;
                if ao_atom[u] != ao_atom[v] {
                    let atom_u = ao_atom[u];
                    let atom_v = ao_atom[v];
                    t1_adjoint[(u, v)] += -4.0 * k_atom[(atom_u, atom_v)] * adj;
                    bocorr_adjoint[(atom_u, atom_v)] += -4.0 * t1[(u, v)] * adj;
                }
            }
        }
        onsite_fx_hadamard_lambda_adjoint_add(
            &mut lambda_adjoint,
            &mut ri_adjoint,
            &t1,
            &p2_adjoint,
            ao_shell,
            ao_atom,
        );
        onsite_fx_hadamard_x_adjoint_add(
            &mut t1_adjoint,
            lambda,
            ri,
            &p2_adjoint,
            ao_shell,
            ao_atom,
        );
        onsite_ri_hadamard_adjoint_add(
            &mut t1_adjoint,
            &mut ri_adjoint,
            &t1,
            &p2_adjoint,
            ri,
            ao_shell,
        );

        for u in 0..n {
            for v in 0..n {
                let adj = kbase_adjoint[(u, v)];
                let shell_u = ao_shell[u];
                let shell_v = ao_shell[v];
                k1_adjoint[(u, v)] += g_shell[(shell_u, shell_v)] * adj;
                gamma_adjoint[(shell_u, shell_v)] += k1[(u, v)] * adj;
            }
        }
        onsite_fx_hadamard_lambda_adjoint_add(
            &mut lambda_adjoint,
            &mut ri_adjoint,
            &k1,
            &kbase_adjoint,
            ao_shell,
            ao_atom,
        );
        onsite_fx_hadamard_x_adjoint_add(
            &mut k1_adjoint,
            lambda,
            ri,
            &kbase_adjoint,
            ao_shell,
            ao_atom,
        );
        onsite_ri_hadamard_adjoint_add(
            &mut k1_adjoint,
            &mut ri_adjoint,
            &k1,
            &kbase_adjoint,
            ri,
            ao_shell,
        );

        for u in 0..n {
            for v in 0..n {
                let adj = p3_adjoint[(u, v)];
                let shell_u = ao_shell[u];
                let shell_v = ao_shell[v];
                gamma_adjoint[(shell_u, shell_v)] += p1[(u, v)] * adj;
            }
        }
        onsite_fx_hadamard_lambda_adjoint_add(
            &mut lambda_adjoint,
            &mut ri_adjoint,
            p1,
            &p3_adjoint,
            ao_shell,
            ao_atom,
        );
        let mut _p1_adjoint = Matrix::zeros(n, n);
        onsite_ri_hadamard_adjoint_add(
            &mut _p1_adjoint,
            &mut ri_adjoint,
            p1,
            &p3_adjoint,
            ri,
            ao_shell,
        );

        let mut symv_sp_adjoint = vec![0.0; n];
        let mut symv_sps_adjoint = vec![0.0; n];
        let mut symv_p_adjoint = vec![0.0; n];
        for i in 0..n {
            symv_sp_adjoint[i] += 0.5 * p2_adjoint[(i, i)];
            symv_sps_adjoint[i] += 0.25 * kbase_adjoint[(i, i)];
            symv_p_adjoint[i] += 0.5 * p3_adjoint[(i, i)];
        }
        onsite_fx_symv_lambda_adjoint_add(
            &mut lambda_adjoint,
            &diag_sp,
            &symv_sp_adjoint,
            ao_shell,
            ao_atom,
        );
        let mut diag_sp_adjoint = vec![0.0; n];
        onsite_fx_symv_x_adjoint_add(
            &mut diag_sp_adjoint,
            lambda,
            &symv_sp_adjoint,
            ao_shell,
            ao_atom,
        );
        onsite_fx_symv_lambda_adjoint_add(
            &mut lambda_adjoint,
            &diag_sps,
            &symv_sps_adjoint,
            ao_shell,
            ao_atom,
        );
        let mut diag_sps_adjoint = vec![0.0; n];
        onsite_fx_symv_x_adjoint_add(
            &mut diag_sps_adjoint,
            lambda,
            &symv_sps_adjoint,
            ao_shell,
            ao_atom,
        );
        onsite_fx_symv_lambda_adjoint_add(
            &mut lambda_adjoint,
            &diag_p,
            &symv_p_adjoint,
            ao_shell,
            ao_atom,
        );
        for i in 0..n {
            t1_adjoint[(i, i)] += diag_sp_adjoint[i];
            k1_adjoint[(i, i)] += 2.0 * diag_sps_adjoint[i];
        }

        t1_adjoint.add_assign(&k1_adjoint.mul(&s_t)?.scaled(0.5))?;
        overlap_adjoint.add_assign(&t1.transpose().mul(&k1_adjoint)?.scaled(0.5))?;
        overlap_adjoint.add_assign(&t1_adjoint.mul(&p1_t)?)?;

        Ok(KfockUnifiedResult {
            energy,
            fock,
            overlap_adjoint,
            gamma_adjoint,
            bocorr_adjoint,
            lambda_adjoint,
            ri_adjoint,
        })
    }

    /// A deterministic, non-trivial fixture: 5 atoms carrying s / p / d shells
    /// (so every same-shell, same-atom and off-atom branch of the stage and
    /// its adjoints runs), a symmetric density, a symmetric positive overlap
    /// and dense kernels. The stage arithmetic is data-independent, so a
    /// generic fixture exercises the same operation sequence as production.
    #[allow(clippy::type_complexity)]
    fn fixture() -> (
        Matrix,
        Matrix,
        Matrix,
        Matrix,
        Matrix,
        Vec<f64>,
        Vec<usize>,
        Vec<usize>,
    ) {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        // Shells per atom: (angular momenta); AO counts 1 / 3 / 5.
        let atoms: [&[usize]; 5] = [&[0, 1, 2], &[0, 1], &[0], &[0, 1, 2], &[0, 1]];
        let mut ao_shell = Vec::new();
        let mut ao_atom = Vec::new();
        let mut shell_atom = Vec::new();
        for (atom, shells) in atoms.iter().enumerate() {
            for &l in shells.iter() {
                let shell = shell_atom.len();
                shell_atom.push(atom);
                for _ in 0..(2 * l + 1) {
                    ao_shell.push(shell);
                    ao_atom.push(atom);
                }
            }
        }
        let n = ao_shell.len();
        let nsh = shell_atom.len();
        let nat = atoms.len();
        let symmetric = |next: &mut dyn FnMut() -> f64, size: usize, diagonal: f64| {
            let mut m = Matrix::zeros(size, size);
            for i in 0..size {
                for j in i..size {
                    let value = next() + if i == j { diagonal } else { 0.0 };
                    m[(i, j)] = value;
                    m[(j, i)] = value;
                }
            }
            m
        };
        let density = symmetric(&mut next, n, 0.8);
        let overlap = symmetric(&mut next, n, 3.0);
        let g_shell = symmetric(&mut next, nsh, 0.2);
        let k_atom = symmetric(&mut next, nat, 0.1);
        let lambda = symmetric(&mut next, nsh, 0.3);
        let ri: Vec<f64> = (0..nsh).map(|_| next()).collect();
        (
            density, overlap, g_shell, k_atom, lambda, ri, ao_shell, ao_atom,
        )
    }

    fn assert_same_bits(label: &str, left: &Matrix, right: &Matrix) {
        assert_eq!(
            (left.nrows(), left.ncols()),
            (right.nrows(), right.ncols()),
            "{label}"
        );
        for (k, (a, b)) in left.data().iter().zip(right.data().iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{label}[{k}]: {a:e} vs {b:e}");
        }
    }

    /// ZERO-MOVED-BITS gate: the restructured full exchange is the former
    /// body in every output word, and the SCF mode returns exactly the full
    /// mode's energy, Fock and `λ`/`ri` adjoints.
    /// The adjoint products read from the forward stage, against the ones
    /// formed on their own.
    #[test]
    fn shared_products_change_rounding_only() {
        let (density, overlap, g_shell, k_atom, lambda, ri, ao_shell, ao_atom) = fixture();
        let run = |density: &Matrix, reuse| {
            kfock_unified_scf(
                density, &overlap, &g_shell, &k_atom, &lambda, &ri, &ao_shell, &ao_atom, None,
                reuse,
            )
            .unwrap()
        };
        let mut symmetric = density.clone();
        symmetric.symmetrize();
        let (plain, shared) = (run(&symmetric, false), run(&symmetric, true));
        assert_eq!(plain.energy.to_bits(), shared.energy.to_bits());
        assert_eq!(plain.fock.data(), shared.fock.data());
        let scale = plain.lambda_adjoint.max_abs();
        assert!(scale > 1.0e-6);
        assert!(
            plain
                .lambda_adjoint
                .sub(&shared.lambda_adjoint)
                .unwrap()
                .max_abs()
                <= 1.0e-14 * scale
        );
        for (a, b) in plain.ri_adjoint.iter().zip(&shared.ri_adjoint) {
            assert!((a - b).abs() <= 1.0e-14 * scale.max(1.0));
        }
        // Without the symmetry the identity does not hold, and is not used.
        let mut skew = symmetric.clone();
        skew[(0, 1)] += 0.1;
        let (plain, shared) = (run(&skew, false), run(&skew, true));
        assert_eq!(plain.lambda_adjoint.data(), shared.lambda_adjoint.data());
    }

    #[test]
    fn the_scf_exchange_is_the_full_exchange_bit_for_bit() {
        let (density, symmetric_overlap, g_shell, k_atom, lambda, ri, ao_shell, ao_atom) =
            fixture();
        // The stage borrows `S` as `Sᵀ` when it is symmetric word for word and
        // transposes it otherwise (D3): both branches, the second through one
        // mirrored word one ulp apart.
        let mut perturbed_overlap = symmetric_overlap.clone();
        perturbed_overlap[(0, 1)] = f64::from_bits(perturbed_overlap[(0, 1)].to_bits() + 1);
        for (case, overlap) in [
            ("symmetric S", symmetric_overlap),
            ("asymmetric S", perturbed_overlap),
        ] {
            let legacy = legacy_kfock_unified_with_adjoint(
                &density, &overlap, &g_shell, &k_atom, &lambda, &ri, &ao_shell, &ao_atom,
            )
            .expect("legacy exchange");
            let full = kfock_unified_with_adjoint(
                &density, &overlap, &g_shell, &k_atom, &lambda, &ri, &ao_shell, &ao_atom,
            )
            .expect("full exchange");
            let scf = kfock_unified_scf(
                &density, &overlap, &g_shell, &k_atom, &lambda, &ri, &ao_shell, &ao_atom, None,
                false,
            )
            .expect("scf exchange");
            assert_eq!(
                full.energy.to_bits(),
                legacy.energy.to_bits(),
                "{case}: full energy"
            );
            for (label, left, right) in [
                ("full fock", &full.fock, &legacy.fock),
                (
                    "full overlap_adjoint",
                    &full.overlap_adjoint,
                    &legacy.overlap_adjoint,
                ),
                (
                    "full gamma_adjoint",
                    &full.gamma_adjoint,
                    &legacy.gamma_adjoint,
                ),
                (
                    "full bocorr_adjoint",
                    &full.bocorr_adjoint,
                    &legacy.bocorr_adjoint,
                ),
                (
                    "full lambda_adjoint",
                    &full.lambda_adjoint,
                    &legacy.lambda_adjoint,
                ),
                ("scf fock", &scf.fock, &legacy.fock),
                (
                    "scf lambda_adjoint",
                    &scf.lambda_adjoint,
                    &legacy.lambda_adjoint,
                ),
            ] {
                assert_same_bits(&format!("{case}: {label}"), left, right);
            }
            assert_eq!(
                scf.energy.to_bits(),
                legacy.energy.to_bits(),
                "{case}: scf energy"
            );
            for (label, left, right) in [
                ("full ri", &full.ri_adjoint, &legacy.ri_adjoint),
                ("scf ri", &scf.ri_adjoint, &legacy.ri_adjoint),
            ] {
                assert_eq!(left.len(), right.len(), "{case}: {label}");
                for (k, (a, b)) in left.iter().zip(right.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{case}: {label}[{k}]: {a:e} vs {b:e}"
                    );
                }
            }
            // Non-vacuity: every compared output carries non-zero words.
            assert!(legacy.overlap_adjoint.data().iter().any(|v| *v != 0.0));
            assert!(legacy.gamma_adjoint.data().iter().any(|v| *v != 0.0));
            assert!(legacy.bocorr_adjoint.data().iter().any(|v| *v != 0.0));
            assert!(legacy.lambda_adjoint.data().iter().any(|v| *v != 0.0));
            assert!(legacy.ri_adjoint.iter().any(|v| *v != 0.0));
        }
    }
}
