// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Overlap Hessian assembler (Phase 5).
//!
//! `d²S/dR²` splits into three channels: **PP** (both derivatives on the shell
//! centers, frozen coefficients), **PC** (one position, one q-vSZP coefficient),
//! and **CC** (both coefficient). All three are implemented and contracted with an
//! adjoint `W`; `overlap_second_derivative_contract_raw` sums them into the full
//! **raw** overlap Hessian. Validation (per channel and combined):
//! PP vs FD of the frozen-coefficient overlap; CC vs FD of the frozen-position
//! dynamic-coefficient overlap; and the combined PP+PC+CC vs FD of the FULL
//! production raw overlap `S(R)`. `RawOverlapHessianContext` builds the shells
//! and production-consistent drivers once and contracts against many adjoints;
//! `raw_overlap_hessian_contract` is the single-adjoint wrapper (validated
//! against FD of the production overlap). With `W` = the energy-weighted density
//! the contraction is the overlap-metric (Pulay) energy-Hessian term; with an
//! atom/shell-masked density it gives the frozen-density Mulliken charge second
//! derivatives (`mulliken_atomic_charge_second_derivatives`) or, folded with an
//! atomic-charge adjoint, the `v·q_ab` energy contribution in one contraction
//! (`atomic_charge_adjoint_overlap_hessian`).
//! The scaled/H0 (diatomic-frame) variant is the remaining follow-on.

use crate::error::{GxtbError, Result};
use crate::formula::DiatomicChannelScales;
use crate::formula::diatomic::spherical_overlap_from_cartesian;
use crate::formula::diatomic_grad::diatomic_frame_scaled_overlap_derivs;
use crate::hessian::analytic::{
    coordination_number_atom_hessian_with_shifts, qvszp_basis_coordination_atom_hessian,
    qvszp_mctc_erf_coordination_atom_hessian,
};
use crate::integrals::{
    GeneratedScfOptions, ShellBasis, build_shell_basis, cartesian_overlap_block,
    cartesian_overlap_block_derivs_wrt_a, eeqbc2025_basis_charge_derivatives_analytic_with_shifts,
    eeqbc2025_basis_charge_second_derivatives_analytic_with_shifts,
    eeqbc2025_basis_charges_with_shifts, pair_diatomic_scales, qvszp_basis_coordination_numbers,
    qvszp_mctc_erf_coordination_numbers, raw_spherical_block_deriv2_wrt_centers,
    scaled_spherical_block_from_functions,
};
use crate::integrals::pair_curvature::{CoefficientDrivers, overlap_second_derivatives};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;

/// Exact structural sparsity of an adjoint, not a numerical cutoff. Atomic
/// and shell Mulliken masks have entire zero blocks. Do not construct image
/// integrals (including all 14 CC blocks) that will only be multiplied by zero.
/// Check BOTH orientations: row masks are not symmetric.
fn zero_adjoint_pair(weight: &Matrix, left: &ShellBasis, right: &ShellBasis) -> bool {
    (0..left.ao_count).all(|p| {
        (0..right.ao_count).all(|q| {
            let i = left.ao_offset + p;
            let j = right.ao_offset + q;
            weight[(i, j)] == 0.0 && weight[(j, i)] == 0.0
        })
    })
}

/// The adjoints that are not structurally zero on the pair (`None` marks one
/// that is: the pair contributes nothing to it).
fn live_adjoints<'w>(
    weights: &[&'w Matrix],
    left: &ShellBasis,
    right: &ShellBasis,
) -> Vec<Option<&'w Matrix>> {
    weights
        .iter()
        .map(|weight| (!zero_adjoint_pair(weight, left, right)).then_some(*weight))
        .collect()
}

/// `Σ_pq W̄_{μ(p)ν(q)} block_pq` over one shell pair's AO block,
/// `W̄ = ½(W + Wᵀ)` (the channels apply their own pair factors).
fn pair_block_contraction(
    weight: &Matrix,
    left: &ShellBasis,
    right: &ShellBasis,
    block: &Matrix,
) -> f64 {
    let (ol, or) = (left.ao_offset, right.ao_offset);
    let mut sum = 0.0;
    for p in 0..left.ao_count {
        for q in 0..right.ao_count {
            let w = 0.5 * (weight[(ol + p, or + q)] + weight[(or + q, ol + p)]);
            sum += w * block[(p, q)];
        }
    }
    sum
}

/// The shell pairs a channel walks, in its serial order: `left < right`
/// (`left ≤ right` with `diagonal`), and only pairs on different atoms with
/// `distinct_atoms`. The channels map these pairs on rayon (one task per
/// pair) and scatter the per-pair scalars serially in this order, so every
/// result is bit for bit the serial loop's.
fn shell_pairs(shells: &[ShellBasis], diagonal: bool, distinct_atoms: bool) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for left in 0..shells.len() {
        let first = if diagonal { left } else { left + 1 };
        for right in first..shells.len() {
            if distinct_atoms && shells[left].atom_index == shells[right].atom_index {
                continue;
            }
            pairs.push((left, right));
        }
    }
    pairs
}

// Process-wide benchmark switch: `true` walks the shell pairs serially (the
// former loops), for the ISOLATED G2 cost probe only — no gate sets it.
#[cfg(test)]
pub(crate) static SERIAL_PAIR_MAPS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Map the shell pairs through `f` in pair order, one rayon task per pair
/// (the results come back in pair order either way).
fn map_pairs<T: Send>(
    pairs: &[(usize, usize)],
    f: impl Fn(usize, usize) -> Result<T> + Sync + Send,
) -> Result<Vec<T>> {
    use rayon::prelude::*;
    #[cfg(test)]
    if SERIAL_PAIR_MAPS.load(std::sync::atomic::Ordering::Relaxed) {
        return pairs.iter().map(|&(left, right)| f(left, right)).collect();
    }
    pairs
        .par_iter()
        .map(|&(left, right)| f(left, right))
        .collect()
}

/// The single result of a one-adjoint batch.
fn first_contraction(batch: Result<Vec<Matrix>>) -> Result<Matrix> {
    batch.map(|mut hessians| hessians.swap_remove(0))
}

/// Contracts the PP (frozen-coefficient position) channel of the overlap second
/// derivative with an adjoint `W`, returning the `3N x 3N` matrix
/// `H_ab = Σ_μν W̄_μν (∂²S_μν/∂R_a∂R_b)_PP` with `W̄ = ½(W+Wᵀ)` (only the symmetric
/// part of `W` acts since `S` is symmetric). PP is **pair-local**; a same-atom
/// pair (`I==J`) contributes nothing (its centers move as a common translation).
///
/// This is the geometrically-local backbone of the overlap Hessian's Pulay term
/// `Σ W_μν d²S_μν`; the PC/CC channels (the q-vSZP dynamic-coefficient response)
/// are added on top and are non-local through the EEQ-charge driver.
// NOT consumed by any production path: the overlap-Hessian entry point and the
// PC/CC channels call the image-aware cores directly (see `contract_scaled`,
// which goes through `overlap_pp_second_derivative_contract_images`). This
// home-only wrapper survives as the REFERENCE side of two `#[cfg(test)]` gates
// -- this module's own FD gate and the Jet matrix builder gate-4c streamed third/fourth
// order (`jet::builder::tests`) -- which is what the `not(test)` exemption
// records and what makes it fail the moment those two stop calling it.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn overlap_pp_second_derivative_contract(
    shells: &[ShellBasis],
    nat: usize,
    weight: &Matrix,
) -> Result<Matrix> {
    overlap_pp_second_derivative_contract_images(shells, nat, None, weight)
}

/// The band-fold image set + cutoff handed to the image-aware channel cores:
/// `None` = the molecular home-only walk (bit-identical to the historical
/// loops), `Some` = fold every image included by the band screen
/// ([`crate::integrals::band_pair_image_included`] — the SAME rule the folded
/// `S_Γ` value/derivative builders use, so `d²(S_Γ as computed)` is exact).
pub(crate) type PairImageFold<'a> = Option<(&'a [crate::periodic::LatticeImage], f64)>;

/// Walk the images of ONE shell pair under the band screen — the single owner
/// of the fold convention for every `d²S`/`d²S̃` channel (the periodic Γ Hessian band_second; the
/// same single-convention discipline the single-convention ownership work applied to the value/force/stress
/// builders). `None` yields the home pair once (the molecular walk, exactly
/// bit-identical to the historical loops); `Some((images, cutoff))` yields
/// every image [`crate::integrals::band_pair_image_included`] admits, handing
/// the callback a `right` shell translated onto that image together with the
/// pair distance (which the EHT-prefactor consumers need).
#[inline]
pub(crate) fn for_each_band_pair_image<F>(
    left: &ShellBasis,
    right: &ShellBasis,
    images: PairImageFold<'_>,
    mut f: F,
) -> Result<()>
where
    F: FnMut(&ShellBasis, f64) -> Result<()>,
{
    let home_delta = [
        left.center[0] - right.center[0],
        left.center[1] - right.center[1],
        left.center[2] - right.center[2],
    ];
    let home_distance = (home_delta[0] * home_delta[0]
        + home_delta[1] * home_delta[1]
        + home_delta[2] * home_delta[2])
        .sqrt();
    let Some((images, cutoff)) = images else {
        return f(right, home_distance);
    };
    let mut shifted = right.clone();
    for image in images {
        let t = image.translation;
        let delta = [
            home_delta[0] - t[0],
            home_delta[1] - t[1],
            home_delta[2] - t[2],
        ];
        let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
        let distance = distance2.sqrt();
        if !crate::integrals::band_pair_image_included(
            left,
            right,
            image.is_home(),
            distance,
            distance2,
            cutoff,
        ) {
            continue;
        }
        shifted.center = [
            right.center[0] + t[0],
            right.center[1] + t[1],
            right.center[2] + t[2],
        ];
        f(&shifted, distance)?;
    }
    Ok(())
}

/// Image-aware PP core (the periodic Γ Hessian band_second). Same-atom pairs vanish for EVERY
/// translation — the image distance `|R_i − R_i + T| = |T|` is position-
/// independent — which is also why the molecular loop skips them.
pub(crate) fn overlap_pp_second_derivative_contract_images(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    weight: &Matrix,
) -> Result<Matrix> {
    first_contraction(overlap_pp_second_derivative_contract_images_batch(
        shells,
        nat,
        images,
        &[weight],
    ))
}

/// [`overlap_pp_second_derivative_contract_images`] for several adjoints at
/// once. Each shell pair's integral blocks are built ONCE (pairs in parallel)
/// and contracted with every adjoint not structurally zero on it; the scatter
/// runs serially in pair order, so each adjoint's result is bit for bit its
/// single-adjoint contraction.
pub(crate) fn overlap_pp_second_derivative_contract_images_batch(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    weights: &[&Matrix],
) -> Result<Vec<Matrix>> {
    use rayon::prelude::*;
    type PairScalars = ([[f64; 3]; 3], [[f64; 3]; 3]);
    let ndof = 3 * nat;
    // PP vanishes for a same-atom pair (common translation).
    let pairs = shell_pairs(shells, false, true);
    let per_pair = map_pairs(
        &pairs,
        |left_index, right_index| -> Result<Vec<Option<PairScalars>>> {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let live = live_adjoints(weights, left, right);
            if live.iter().all(Option::is_none) {
                return Ok(vec![None; weights.len()]);
            }
            // Ordered parallel integral precompute: enumerate this pair's
            // included images through the shared enumeration (same screen as
            // the direct call), build the deriv2 blocks in parallel in item
            // order, then fold them serially in item order.
            let mut shifted_images = Vec::new();
            for_each_band_pair_image(left, right, images, |effective_right, _| {
                shifted_images.push(effective_right.clone());
                Ok(())
            })?;
            let image_blocks = shifted_images
                .par_iter()
                .map(|effective_right| {
                    raw_spherical_block_deriv2_wrt_centers(left, effective_right)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(live
                .iter()
                .map(|&weight| {
                    weight.map(|weight| {
                        // ×2 for the (L,R) and (R,L) halves of the symmetric d²S.
                        let contract = |block: &Matrix| {
                            2.0 * pair_block_contraction(weight, left, right, block)
                        };
                        let mut c_aa = [[0.0; 3]; 3];
                        let mut c_ab = [[0.0; 3]; 3];
                        for (h_aa, h_ab) in &image_blocks {
                            for alpha in 0..3 {
                                for beta in 0..3 {
                                    c_aa[alpha][beta] += contract(&h_aa[3 * alpha + beta]);
                                    c_ab[alpha][beta] += contract(&h_ab[3 * alpha + beta]);
                                }
                            }
                        }
                        (c_aa, c_ab)
                    })
                })
                .collect())
        },
    )?;
    let mut hessians = vec![Matrix::zeros(ndof, ndof); weights.len()];
    for (&(left_index, right_index), results) in pairs.iter().zip(&per_pair) {
        let (atom_i, atom_j) = (
            shells[left_index].atom_index,
            shells[right_index].atom_index,
        );
        for (hessian, result) in hessians.iter_mut().zip(results) {
            let Some((c_aa, c_ab)) = result else {
                continue;
            };
            // Scatter: (I,I) and (J,J) get H_AA (=H_BB); (I,J) gets H_AB; (J,I)
            // gets H_BA = H_ABᵀ.
            for alpha in 0..3 {
                for beta in 0..3 {
                    hessian[(3 * atom_i + alpha, 3 * atom_i + beta)] += c_aa[alpha][beta];
                    hessian[(3 * atom_j + alpha, 3 * atom_j + beta)] += c_aa[alpha][beta];
                    hessian[(3 * atom_i + alpha, 3 * atom_j + beta)] += c_ab[alpha][beta];
                    hessian[(3 * atom_j + alpha, 3 * atom_i + beta)] += c_ab[beta][alpha];
                }
            }
        }
    }
    Ok(hessians)
}

// Test-only A/B switch of the CC driver scatter: `true` restores the dense
// per-pair `3N×3N` scatter. Read on the caller thread (the CC channels run
// there; only their integral blocks go to rayon).
#[cfg(test)]
std::thread_local! {
    static FORCE_PER_PAIR_CC_SCATTER: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

// How many CC contractions took the per-pair scatter (a gate's proof that the
// switch reached the scatter).
#[cfg(test)]
static PER_PAIR_CC_SCATTERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

// Process-wide form of the switch, for the ISOLATED benchmark only (its old
// route contracts on rayon workers, which the thread-local does not reach).
// No gate sets it: it would flip the route under concurrently running tests.
#[cfg(test)]
pub(crate) static PER_PAIR_CC_SCATTER_EVERYWHERE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The `(a, b)` driver scatter of the CC channels (raw and scaled). The
/// q-vSZP coefficients move only through the per-atom drivers, so every shell
/// pair's 14 contracted scalars enter the Hessian as
/// `H_ab += Σ_rs D_ra M_rs D_sb + Σ_I (u_I ∂²q_I + t_I ∂²CN_I)_ab` with the
/// driver rows `D = [∂q_basis/∂R; ∂CN/∂R]` (`2N_at × 3N`). A pair only adds its
/// scalars to the `2N_at × 2N_at` coefficient matrix `M` and the per-atom
/// `u, t`; [`Self::finish`] forms `H` once — one GEMM plus `N_at`
/// second-derivative sums — instead of one dense `3N × 3N` scatter per shell
/// pair. (A summation-order change: gated against the per-pair scatter, which
/// the test-only switch keeps.)
struct CcDriverScatter {
    nat: usize,
    coefficients: Matrix,
    d2q: Vec<f64>,
    d2cn: Vec<f64>,
    per_pair: Option<Matrix>,
}

impl CcDriverScatter {
    fn new(nat: usize) -> Self {
        #[cfg(test)]
        let per_pair = FORCE_PER_PAIR_CC_SCATTER.with(std::cell::Cell::get)
            || PER_PAIR_CC_SCATTER_EVERYWHERE.load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(test)]
        if per_pair {
            PER_PAIR_CC_SCATTERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(not(test))]
        let per_pair = false;
        Self {
            nat,
            coefficients: Matrix::zeros(2 * nat, 2 * nat),
            d2q: vec![0.0; nat],
            d2cn: vec![0.0; nat],
            per_pair: per_pair.then(|| Matrix::zeros(3 * nat, 3 * nat)),
        }
    }

    /// One pair, `i` = atom of the left shell, `j` = atom of the right, with
    /// its scalars `[lqq, lqcn, lcncn, rqq, rqcn, rcncn, dql, dcnl, dqr, dcnr,
    /// ll, lc, cl, cc]` (the `_q`/`_cn` weights of the left/right drivers,
    /// their products and the driver second derivatives).
    #[allow(clippy::too_many_arguments)]
    fn add_pair(
        &mut self,
        i: usize,
        j: usize,
        w14: [f64; 14],
        dq_dr: &[Vec<f64>],
        dcn_dr: &[Vec<f64>],
        d2q_dr: &[Vec<Vec<f64>>],
        d2cn_dr: &[Vec<Vec<f64>>],
    ) {
        let [
            w_lqq,
            w_lqcn,
            w_lcncn,
            w_rqq,
            w_rqcn,
            w_rcncn,
            w_dql,
            w_dcnl,
            w_dqr,
            w_dcnr,
            w_ll,
            w_lc,
            w_cl,
            w_cc,
        ] = w14;
        if let Some(hessian) = self.per_pair.as_mut() {
            let ndof = 3 * self.nat;
            for a in 0..ndof {
                let (qia, cia, qja, cja) = (dq_dr[i][a], dcn_dr[i][a], dq_dr[j][a], dcn_dr[j][a]);
                for b in 0..ndof {
                    let (qib, cib, qjb, cjb) =
                        (dq_dr[i][b], dcn_dr[i][b], dq_dr[j][b], dcn_dr[j][b]);
                    let value = w_lqq * qia * qib
                        + w_lqcn * (qia * cib + cia * qib)
                        + w_lcncn * cia * cib
                        + w_rqq * qja * qjb
                        + w_rqcn * (qja * cjb + cja * qjb)
                        + w_rcncn * cja * cjb
                        + w_dql * d2q_dr[i][a][b]
                        + w_dcnl * d2cn_dr[i][a][b]
                        + w_dqr * d2q_dr[j][a][b]
                        + w_dcnr * d2cn_dr[j][a][b]
                        + w_ll * (qia * qjb + qib * qja)
                        + w_lc * (qia * cjb + qib * cja)
                        + w_cl * (cia * qjb + cib * qja)
                        + w_cc * (cia * cjb + cib * cja);
                    hessian[(a, b)] += value;
                }
            }
            return;
        }
        // Driver rows: q_I at I, CN_I at N_at + I.
        let (qi, ci, qj, cj) = (i, self.nat + i, j, self.nat + j);
        let m = &mut self.coefficients;
        m[(qi, qi)] += w_lqq;
        m[(qi, ci)] += w_lqcn;
        m[(ci, qi)] += w_lqcn;
        m[(ci, ci)] += w_lcncn;
        m[(qj, qj)] += w_rqq;
        m[(qj, cj)] += w_rqcn;
        m[(cj, qj)] += w_rqcn;
        m[(cj, cj)] += w_rcncn;
        m[(qi, qj)] += w_ll;
        m[(qj, qi)] += w_ll;
        m[(qi, cj)] += w_lc;
        m[(cj, qi)] += w_lc;
        m[(ci, qj)] += w_cl;
        m[(qj, ci)] += w_cl;
        m[(ci, cj)] += w_cc;
        m[(cj, ci)] += w_cc;
        self.d2q[i] += w_dql;
        self.d2cn[i] += w_dcnl;
        self.d2q[j] += w_dqr;
        self.d2cn[j] += w_dcnr;
    }

    /// `Dᵀ M D + Σ_I (u_I ∂²q_I + t_I ∂²CN_I)` (`3N × 3N`).
    fn finish(
        self,
        dq_dr: &[Vec<f64>],
        dcn_dr: &[Vec<f64>],
        d2q_dr: &[Vec<Vec<f64>>],
        d2cn_dr: &[Vec<Vec<f64>>],
    ) -> Result<Matrix> {
        if let Some(hessian) = self.per_pair {
            return Ok(hessian);
        }
        let nat = self.nat;
        let ndof = 3 * nat;
        let mut drivers = Matrix::zeros(2 * nat, ndof);
        for atom in 0..nat {
            for a in 0..ndof {
                drivers[(atom, a)] = dq_dr[atom][a];
                drivers[(nat + atom, a)] = dcn_dr[atom][a];
            }
        }
        let mut hessian = drivers.transpose().mul(&self.coefficients.mul(&drivers)?)?;
        for atom in 0..nat {
            for (weight, second) in [
                (self.d2q[atom], &d2q_dr[atom]),
                (self.d2cn[atom], &d2cn_dr[atom]),
            ] {
                if weight == 0.0 {
                    continue;
                }
                for (a, row) in second.iter().enumerate().take(ndof) {
                    for (b, value) in row.iter().enumerate().take(ndof) {
                        hessian[(a, b)] += weight * value;
                    }
                }
            }
        }
        Ok(hessian)
    }
}

/// Contracts the CC (both-coefficient, frozen-position) channel of the overlap
/// second derivative with an adjoint `W`, returning the `3N x 3N`
/// `H_ab = Σ_μν W̄_μν (∂²S_μν/∂R_a∂R_b)_CC`. CC = the part where both derivatives
/// hit the q-vSZP dynamic coefficients (positions frozen) — the base overlap
/// blocks contracted with the coefficient 1st/2nd derivatives. Requires shells
/// built with `need_hessian` (so `second_response` is present).
///
/// Uses the response-linearity factoring: per pair, 14 fixed contracted scalars
/// (`W̄`-weighted overlap blocks with substituted coefficient vectors); each
/// coordinate pair `(a,b)` is then a scalar combination of the drivers `σq/σcn`
/// (`dq_basis/dR`, `dCN/dR`) and their second derivatives `σq_ab/σcn_ab`. The
/// driver support is dense (EEQ charge), so the `(a,b)` scatter is non-local;
/// [`CcDriverScatter`] forms it once for all pairs.
///
/// Drivers are per atom: `dq_dr[I][a]=dq_basis_I/dR_a`, `d2q_dr[I][a][b]`, and the
/// CN analogues; all length/shape `[nat][3N]` / `[nat][3N][3N]`.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn overlap_cc_second_derivative_contract(
    shells: &[ShellBasis],
    nat: usize,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    weight: &Matrix,
) -> Result<Matrix> {
    overlap_cc_second_derivative_contract_images(
        shells, nat, None, dq_dr, dcn_dr, d2q_dr, d2cn_dr, weight,
    )
}

/// Image-aware CC core (the periodic Γ Hessian band_second): the 14 contracted scalars accumulate
/// over EVERY band-screen-included image of each pair — same-atom pairs and
/// self-images INCLUDED (the coefficient response has no position locality:
/// the base block `S(L, R+T)` at fixed `|T|` still varies through the q-vSZP
/// coefficients). The `(a,b)` driver scatter runs once per pair on the folded
/// scalars.
#[allow(clippy::too_many_arguments)]
pub(crate) fn overlap_cc_second_derivative_contract_images(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    weight: &Matrix,
) -> Result<Matrix> {
    first_contraction(overlap_cc_second_derivative_contract_images_batch(
        shells,
        nat,
        images,
        dq_dr,
        dcn_dr,
        d2q_dr,
        d2cn_dr,
        &[weight],
    ))
}

/// [`overlap_cc_second_derivative_contract_images`] for several adjoints at
/// once, batched like [`overlap_pp_second_derivative_contract_images_batch`]:
/// the 14 blocks of a pair are built once and folded with every live adjoint.
#[allow(clippy::too_many_arguments)]
pub(crate) fn overlap_cc_second_derivative_contract_images_batch(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    weights: &[&Matrix],
) -> Result<Vec<Matrix>> {
    use rayon::prelude::*;
    let spherical =
        |left: &ShellBasis, cl: &[f64], right: &ShellBasis, cr: &[f64]| -> Result<Matrix> {
            let cart = cartesian_overlap_block(
                &left.cartesian_functions(cl),
                &right.cartesian_functions(cr),
            )?;
            spherical_overlap_from_cartesian(&cart, left.angular_momentum, right.angular_momentum)
        };
    let pairs = shell_pairs(shells, true, false);
    let per_pair = map_pairs(
        &pairs,
        |left_index, right_index| -> Result<Vec<Option<[f64; 14]>>> {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let live = live_adjoints(weights, left, right);
            if live.iter().all(Option::is_none) {
                return Ok(vec![None; weights.len()]);
            }
            let need = || {
                GxtbError::InvalidInput(
                    "overlap CC Hessian requires shells built with need_hessian".to_string(),
                )
            };
            let sl = left.second_response.as_ref().ok_or_else(need)?;
            let sr = right.second_response.as_ref().ok_or_else(need)?;
            let (rl, rr) = (&left.response, &right.response);
            let factor = if left_index == right_index { 1.0 } else { 2.0 };
            // 14 fixed contracted scalars, folded over the included images:
            // the 14 spherical blocks per image in parallel in item order,
            // contracted and accumulated serially in item order.
            let mut shifted_images = Vec::new();
            for_each_band_pair_image(left, right, images, |effective_right, _| {
                shifted_images.push(effective_right.clone());
                Ok(())
            })?;
            let image_blocks = shifted_images
                .par_iter()
                .map(|effective_right| -> Result<[Matrix; 14]> {
                    Ok([
                        spherical(left, &sl.d2coeff_dq2, effective_right, &rr.coeff)?,
                        spherical(left, &sl.d2coeff_dqdcn, effective_right, &rr.coeff)?,
                        spherical(left, &sl.d2coeff_dcn2, effective_right, &rr.coeff)?,
                        spherical(left, &rl.coeff, effective_right, &sr.d2coeff_dq2)?,
                        spherical(left, &rl.coeff, effective_right, &sr.d2coeff_dqdcn)?,
                        spherical(left, &rl.coeff, effective_right, &sr.d2coeff_dcn2)?,
                        spherical(left, &rl.dcoeff_dq, effective_right, &rr.coeff)?,
                        spherical(left, &rl.dcoeff_dcn, effective_right, &rr.coeff)?,
                        spherical(left, &rl.coeff, effective_right, &rr.dcoeff_dq)?,
                        spherical(left, &rl.coeff, effective_right, &rr.dcoeff_dcn)?,
                        spherical(left, &rl.dcoeff_dq, effective_right, &rr.dcoeff_dq)?,
                        spherical(left, &rl.dcoeff_dq, effective_right, &rr.dcoeff_dcn)?,
                        spherical(left, &rl.dcoeff_dcn, effective_right, &rr.dcoeff_dq)?,
                        spherical(left, &rl.dcoeff_dcn, effective_right, &rr.dcoeff_dcn)?,
                    ])
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(live
                .iter()
                .map(|&weight| {
                    weight.map(|weight| {
                        let mut w14 = [0.0f64; 14];
                        for blocks in &image_blocks {
                            for (slot, value) in w14.iter_mut().enumerate() {
                                *value += factor
                                    * pair_block_contraction(weight, left, right, &blocks[slot]);
                            }
                        }
                        w14
                    })
                })
                .collect())
        },
    )?;
    let mut hessians = Vec::with_capacity(weights.len());
    for k in 0..weights.len() {
        let mut scatter = CcDriverScatter::new(nat);
        for (&(left_index, right_index), results) in pairs.iter().zip(&per_pair) {
            if let Some(w14) = results[k] {
                scatter.add_pair(
                    shells[left_index].atom_index,
                    shells[right_index].atom_index,
                    w14,
                    dq_dr,
                    dcn_dr,
                    d2q_dr,
                    d2cn_dr,
                );
            }
        }
        hessians.push(scatter.finish(dq_dr, dcn_dr, d2q_dr, d2cn_dr)?);
    }
    Ok(hessians)
}

/// Image-aware PC core for several adjoints: the four position-response
/// scalars accumulate over the included images of each different-atom pair.
/// Integrals are shared as in [`overlap_pp_second_derivative_contract_images_batch`].
pub(crate) fn overlap_pc_second_derivative_contract_images_batch(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    weights: &[&Matrix],
) -> Result<Vec<Matrix>> {
    use rayon::prelude::*;
    let ndof = 3 * nat;
    // ∂/∂A (left center) of the spherical block build(cL, cR), per axis.
    let deriv_a =
        |left: &ShellBasis, cl: &[f64], right: &ShellBasis, cr: &[f64]| -> Result<[Matrix; 3]> {
            let (_, d_cart) = cartesian_overlap_block_derivs_wrt_a(
                &left.cartesian_functions(cl),
                &right.cartesian_functions(cr),
            )?;
            Ok([
                spherical_overlap_from_cartesian(
                    &d_cart[0],
                    left.angular_momentum,
                    right.angular_momentum,
                )?,
                spherical_overlap_from_cartesian(
                    &d_cart[1],
                    left.angular_momentum,
                    right.angular_momentum,
                )?,
                spherical_overlap_from_cartesian(
                    &d_cart[2],
                    left.angular_momentum,
                    right.angular_momentum,
                )?,
            ])
        };
    // PC vanishes for a same-atom pair.
    let pairs = shell_pairs(shells, false, true);
    let per_pair = map_pairs(
        &pairs,
        |left_index, right_index| -> Result<Vec<Option<[[f64; 3]; 4]>>> {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let live = live_adjoints(weights, left, right);
            if live.iter().all(Option::is_none) {
                return Ok(vec![None; weights.len()]);
            }
            let (rl, rr) = (&left.response, &right.response);
            // ∂/∂A of the four coefficient-response blocks per image, in
            // parallel in item order, folded serially in item order.
            let mut shifted_images = Vec::new();
            for_each_band_pair_image(left, right, images, |effective_right, _| {
                shifted_images.push(effective_right.clone());
                Ok(())
            })?;
            let image_derivs = shifted_images
                .par_iter()
                .map(|effective_right| -> Result<[[Matrix; 3]; 4]> {
                    Ok([
                        deriv_a(left, &rl.dcoeff_dq, effective_right, &rr.coeff)?,
                        deriv_a(left, &rl.dcoeff_dcn, effective_right, &rr.coeff)?,
                        deriv_a(left, &rl.coeff, effective_right, &rr.dcoeff_dq)?,
                        deriv_a(left, &rl.coeff, effective_right, &rr.dcoeff_dcn)?,
                    ])
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(live
                .iter()
                .map(|&weight| {
                    weight.map(|weight| {
                        // (L,R)+(R,L) halves; off-diagonal always (i != j).
                        let contract =
                            |blk: &Matrix| 2.0 * pair_block_contraction(weight, left, right, blk);
                        // [lq, lc, rq, rc] per axis.
                        let mut wd = [[0.0f64; 3]; 4];
                        for sets in &image_derivs {
                            for (acc, d) in wd.iter_mut().zip(sets.iter()) {
                                acc[0] += contract(&d[0]);
                                acc[1] += contract(&d[1]);
                                acc[2] += contract(&d[2]);
                            }
                        }
                        wd
                    })
                })
                .collect())
        },
    )?;
    let mut hessians = vec![Matrix::zeros(ndof, ndof); weights.len()];
    for (&(left_index, right_index), results) in pairs.iter().zip(&per_pair) {
        let (i, j) = (
            shells[left_index].atom_index,
            shells[right_index].atom_index,
        );
        for (hessian, result) in hessians.iter_mut().zip(results) {
            let Some([wd_lq, wd_lc, wd_rq, wd_rc]) = result else {
                continue;
            };
            // G[a][b] with a on atom I (s=+1) or J (s=-1); b dense (coefficient).
            for (atom_a, sign) in [(i, 1.0f64), (j, -1.0f64)] {
                for axis in 0..3 {
                    let a = 3 * atom_a + axis;
                    for b in 0..ndof {
                        let g = sign
                            * (dq_dr[i][b] * wd_lq[axis]
                                + dcn_dr[i][b] * wd_lc[axis]
                                + dq_dr[j][b] * wd_rq[axis]
                                + dcn_dr[j][b] * wd_rc[axis]);
                        if g != 0.0 {
                            hessian[(a, b)] += g;
                            hessian[(b, a)] += g;
                        }
                    }
                }
            }
        }
    }
    Ok(hessians)
}

/// Full RAW `d²S/dR²` contract `Σ_μν W̄_μν ∂²S_μν/∂R_a∂R_b` = PP + PC + CC (the
/// scaled/H0 variant is separate). This is the raw overlap Hessian for a given
/// adjoint `W`, over shells built with `need_hessian` and the geometry drivers.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn overlap_second_derivative_contract_raw(
    shells: &[ShellBasis],
    nat: usize,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    weight: &Matrix,
) -> Result<Matrix> {
    overlap_second_derivative_contract_raw_images(
        shells, nat, None, dq_dr, dcn_dr, d2q_dr, d2cn_dr, weight,
    )
}

/// Image-aware full RAW `d²S` contract (the periodic Γ Hessian band_second): PP + PC + CC over the
/// band-fold image set, or the molecular home-only walk with `images = None`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn overlap_second_derivative_contract_raw_images(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    weight: &Matrix,
) -> Result<Matrix> {
    first_contraction(overlap_second_derivative_contract_raw_images_batch(
        shells,
        nat,
        images,
        dq_dr,
        dcn_dr,
        d2q_dr,
        d2cn_dr,
        &[weight],
    ))
}

/// [`overlap_second_derivative_contract_raw_images`] for several adjoints at
/// once: every channel builds a pair's integral blocks once for all of them
/// (each result bit for bit its single-adjoint contraction).
#[allow(clippy::too_many_arguments)]
pub(crate) fn overlap_second_derivative_contract_raw_images_batch(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    weights: &[&Matrix],
) -> Result<Vec<Matrix>> {
    if !crate::integrals::image_folds::general_route_requested() {
        let _scope = crate::profiler::profile_scope("overlap.contract.kernels");
        let drivers = CoefficientDrivers {
            charge: dq_dr,
            coordination: dcn_dr,
            charge_second: d2q_dr,
            coordination_second: d2cn_dr,
        };
        let displacements = |left: &ShellBasis, right: &ShellBasis| {
            band_displacements(left, right, images)
        };
        if let Some(hessians) =
            overlap_second_derivatives(shells, nat, weights, drivers, displacements)?
        {
            return Ok(hessians);
        }
    }
    // Per-channel scopes: PP/PC/CC share this entry but scale differently
    // (PP is weight-and-driver free, CC carries the driver scatter), so the
    // F_R/Hessian audit needs them separately. Each guard is explicitly
    // dropped to close its section.
    let pp_scope = crate::profiler::profile_scope("overlap.contract.pp");
    let mut hessians =
        overlap_pp_second_derivative_contract_images_batch(shells, nat, images, weights)?;
    drop(pp_scope);
    let pc_scope = crate::profiler::profile_scope("overlap.contract.pc");
    let pc = overlap_pc_second_derivative_contract_images_batch(
        shells, nat, images, dq_dr, dcn_dr, weights,
    )?;
    drop(pc_scope);
    let cc_scope = crate::profiler::profile_scope("overlap.contract.cc");
    let cc = overlap_cc_second_derivative_contract_images_batch(
        shells, nat, images, dq_dr, dcn_dr, d2q_dr, d2cn_dr, weights,
    )?;
    drop(cc_scope);
    for ((hessian, pc), cc) in hessians.iter_mut().zip(&pc).zip(&cc) {
        hessian.add_assign(pc)?;
        hessian.add_assign(cc)?;
    }
    Ok(hessians)
}

/// The displacements `A − B − T` of the images that [`for_each_band_pair_image`]
/// visits.
pub(crate) fn band_displacements(
    left: &ShellBasis,
    right: &ShellBasis,
    images: PairImageFold<'_>,
) -> Vec<[f64; 3]> {
    let Some((images, cutoff)) = images else {
        return vec![std::array::from_fn(|axis| left.center[axis] - right.center[axis])];
    };
    crate::integrals::image_folds::image_displacements(left.center, right.center, images)
        .filter(|(image, _, r2)| {
            crate::integrals::band_pair_image_included(
                left,
                right,
                image.is_home(),
                r2.sqrt(),
                *r2,
                cutoff,
            )
        })
        .map(|(_, displacement, _)| displacement)
        .collect()
}

/// Reusable context for contracting the RAW overlap Hessian with many adjoints.
/// It builds the `need_hessian` q-vSZP shells and the production-consistent
/// geometry drivers (EEQ-BC charge 1st/2nd derivatives + the q-vSZP basis
/// coordination-number 1st/2nd derivatives) **once**; [`Self::contract`] then
/// returns `Σ_μν W̄_μν ∂²S_μν/∂R_a∂R_b` (`3N x 3N`) for any adjoint `W` without
/// rebuilding. Energy-Hessian terms need several different adjoints against the
/// same geometry (the Pulay energy-weighted density; a per-atom charge-adjoint-
/// weighted density; a magnetization mask), so building the drivers once is the
/// natural shape. This is the RAW overlap; the scaled/H0 (diatomic) variant is
/// separate.
// Consumed by the energy-Hessian term assembly (Pulay / charge / spin response).
pub(crate) struct RawOverlapHessianContext {
    shells: Vec<ShellBasis>,
    nat: usize,
    nao: usize,
    /// `atom_of_ao[μ]` = the atom index owning AO `μ` (for shell/atom masks).
    atom_of_ao: Vec<usize>,
    dq_dr: Vec<Vec<f64>>,
    dcn_dr: Vec<Vec<f64>>,
    d2q_dr: Vec<Vec<Vec<f64>>>,
    d2cn_dr: Vec<Vec<Vec<f64>>>,
    /// the periodic Γ Hessian band_second: the band-fold image set + cutoff when the molecule has
    /// a cell (`None` = molecular). Every geometry DRIVER above is already
    /// periodic (the CN/EEQ builders dispatch on the cell internally); this
    /// field periodizes the pair-integral channels.
    periodic_images: Option<(Vec<crate::periodic::LatticeImage>, f64)>,
}

impl RawOverlapHessianContext {
    pub(crate) fn build(
        parameters: &ParameterStore,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        step: f64,
    ) -> Result<Self> {
        if options.iterate_qvszp_basis_charges {
            return Err(GxtbError::NotImplemented {
                feature: "analytic Hessian with iterated q-vSZP basis charges: requires the \
                    coupled basis-charge/SCF first and second response; cold EEQ derivatives \
                    do not differentiate the converged basis"
                    .into(),
                stage: "the q-vSZP basis-charge response (v0.4.2 derivative audit)".into(),
            });
        }
        crate::nn::path::require_fitted(options, molecule)?;
        let nat = molecule.len();
        let ndof = 3 * nat;
        let mut opts = options.clone();
        opts.need_hessian = true;

        // The q-vSZP basis is driven by the q-vSZP basis coordination number.
        // This MUST match the production driver (`state_generation`): the default
        // is the MCTC-erf CN, with two option flags switching to the global
        // g-xTB erf CN or the logistic q-vSZP basis CN. Selecting the wrong form
        // here silently builds a different basis than production (a ~1e-3 overlap
        // error) and corrupts every `d²q_sh`/`d²S` contraction.
        // Shift-aware (the parameter-direction Jet seed step 3): the general g-xTB erf CN and the EEQ-BC
        // basis charges, with their derivative tables, are the SHIFTED ones
        // an installed NN model gives the production state
        // (`state_generation`), so a Jet seed built over this context
        // differentiates at the shifted point. Without shifts every call
        // below is the pre-the parameter-direction Jet seed one.
        let shift_view = opts.nn_shift_view();
        let h0_cn_result = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
            parameters, molecule, shift_view,
        )?;
        let basis_cn = if opts.use_mctc_erf_coordination_for_qvszp_basis_cn {
            qvszp_mctc_erf_coordination_numbers(parameters, molecule)?
        } else if opts.use_global_coordination_for_qvszp_basis_cn {
            // Production (`state_generation`) uses the same shifted count
            // for the basis CN under this option.
            h0_cn_result.clone()
        } else {
            qvszp_basis_coordination_numbers(
                parameters,
                molecule,
                opts.coordination_steepness,
                opts.qvszp_basis_cn_pair_cutoff,
            )?
        };
        let h0_cn = h0_cn_result.values;
        let fixed_charges = opts.initial_charges.is_some()
            && opts.initial_charge_derivatives.is_none()
            && !opts.iterate_qvszp_basis_charges;
        let charges = if fixed_charges {
            let values = opts.initial_charges.as_ref().unwrap();
            if values.len() != nat || values.iter().any(|x| !x.is_finite()) {
                return Err(GxtbError::InvalidInput(
                    "invalid fixed basis charges".into(),
                ));
            }
            values.clone()
        } else {
            eeqbc2025_basis_charges_with_shifts(parameters, molecule, shift_view)?
        };
        let shells = build_shell_basis(
            parameters,
            molecule,
            &basis_cn.values,
            &h0_cn,
            &charges,
            &opts,
        )?;
        let nao = shells.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);
        let mut atom_of_ao = vec![0usize; nao];
        for shell in &shells {
            for p in 0..shell.ao_count {
                atom_of_ao[shell.ao_offset + p] = shell.atom_index;
            }
        }

        // Drivers (production-consistent with the basis; the EEQ first
        // derivative is the exact implicit-differentiation response, matching
        // the production state generation).
        let _ = step;
        let dq_full = if fixed_charges {
            vec![vec![[0.0; 3]; nat]; nat]
        } else {
            let scope = crate::profiler::profile_scope("overlap.context.eeq_first");
            let out = eeqbc2025_basis_charge_derivatives_analytic_with_shifts(
                parameters, molecule, shift_view,
            )?;
            drop(scope);
            out
        };
        let dq_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| (0..ndof).map(|a| dq_full[i][a / 3][a % 3]).collect())
            .collect();
        let dcn_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| {
                (0..ndof)
                    .map(|a| basis_cn.derivatives[i][a / 3][a % 3])
                    .collect()
            })
            .collect();
        // Analytic EEQ-BC charge 2nd derivative (exact implicit
        // differentiation); the first derivative (`dq_dr` above) is analytic
        // too (`eeqbc2025_basis_charge_derivatives_analytic`) -- no FD
        // remains in either order here.
        let d2q_dr = if fixed_charges {
            vec![vec![vec![0.0; ndof]; ndof]; nat]
        } else {
            let scope = crate::profiler::profile_scope("overlap.context.eeq_second");
            let out = eeqbc2025_basis_charge_second_derivatives_analytic_with_shifts(
                parameters, molecule, shift_view,
            )?;
            drop(scope);
            out
        };
        // The basis-CN 2nd derivative must be the atom Hessian of the SAME CN
        // form selected for `basis_cn` above (else the CC channel's `d²coeff`
        // uses an inconsistent CN curvature).
        let mut d2cn_dr: Vec<Vec<Vec<f64>>> = Vec::with_capacity(nat);
        let cn_loop_scope = crate::profiler::profile_scope("overlap.context.cn_loop");
        for i in 0..nat {
            let mut m = Matrix::zeros(ndof, ndof);
            if opts.use_mctc_erf_coordination_for_qvszp_basis_cn {
                qvszp_mctc_erf_coordination_atom_hessian(molecule, parameters, i, &mut m)?;
            } else if opts.use_global_coordination_for_qvszp_basis_cn {
                // The shifted count, as the basis CN above (`h0_cn_result`).
                coordination_number_atom_hessian_with_shifts(
                    molecule, parameters, shift_view, i, &mut m,
                )?;
            } else {
                qvszp_basis_coordination_atom_hessian(
                    molecule,
                    parameters,
                    opts.coordination_steepness,
                    opts.qvszp_basis_cn_pair_cutoff,
                    i,
                    &mut m,
                )?;
            }
            d2cn_dr.push(
                (0..ndof)
                    .map(|a| (0..ndof).map(|b| m[(a, b)]).collect())
                    .collect(),
            );
        }
        drop(cn_loop_scope);

        // the periodic Γ Hessian band_second: the band-fold image set (same cutoff + margin +
        // screen as `build_periodic_band_matrices`, so `d²(S_Γ as computed)`
        // is exact). The geometry drivers above are already periodic — the
        // CN/EEQ builders dispatch on the cell internally.
        let periodic_images = match molecule.cell() {
            Some(cell) => {
                let cutoff = crate::integrals::periodic_band_cutoff(&shells);
                Some((
                    crate::periodic::lattice_translations_within(
                        cell,
                        cutoff,
                        crate::periodic::pair_margin(cell, molecule.atoms()),
                    )?,
                    cutoff,
                ))
            }
            None => None,
        };

        Ok(Self {
            shells,
            nat,
            nao,
            atom_of_ao,
            dq_dr,
            dcn_dr,
            d2q_dr,
            d2cn_dr,
            periodic_images,
        })
    }

    pub(crate) fn pair_images(&self) -> PairImageFold<'_> {
        self.periodic_images
            .as_ref()
            .map(|(images, cutoff)| (images.as_slice(), *cutoff))
    }

    /// The derivatives of the numbers that move the contraction coefficients.
    pub(crate) fn drivers(&self) -> CoefficientDrivers<'_> {
        CoefficientDrivers {
            charge: &self.dq_dr,
            coordination: &self.dcn_dr,
            charge_second: &self.d2q_dr,
            coordination_second: &self.d2cn_dr,
        }
    }

    /// The q-vSZP basis-charge driver row `dq_atom/dR_a` (`3N`).
    pub(crate) fn dq_dr_row(&self, atom: usize) -> &[f64] {
        &self.dq_dr[atom]
    }

    /// The basis coordination-number driver row `dCN_atom/dR_a` (`3N`).
    pub(crate) fn dcn_dr_row(&self, atom: usize) -> &[f64] {
        &self.dcn_dr[atom]
    }

    /// `Σ_μν W̄_μν ∂²S_μν/∂R_a∂R_b` (`3N x 3N`) for the given adjoint `W`
    /// (`nao x nao`), `W̄ = ½(W+Wᵀ)`. Periodic molecules contract the folded
    /// `d²S_Γ` (image-summed channels over the band screen).
    pub(crate) fn contract(&self, weight: &Matrix) -> Result<Matrix> {
        first_contraction(self.contract_batch(&[weight]))
    }

    /// [`Self::contract`] for several adjoints at once: every shell pair's
    /// integral blocks are built once and contracted with each adjoint, and
    /// each result is bit for bit its own [`Self::contract`].
    pub(crate) fn contract_batch(&self, weights: &[&Matrix]) -> Result<Vec<Matrix>> {
        overlap_second_derivative_contract_raw_images_batch(
            &self.shells,
            self.nat,
            self.pair_images(),
            &self.dq_dr,
            &self.dcn_dr,
            &self.d2q_dr,
            &self.d2cn_dr,
            weights,
        )
    }

    /// Same as [`Self::contract`] but for the SCALED/H0 (diatomic-frame) overlap
    /// S̃ — the metric the EHT Hamiltonian is built on. `pp_step` is the central-
    /// difference step (bohr) for the PP channel's position second derivative
    /// (retained for signature compatibility; the PP channel is closed-form).
    /// Periodic molecules contract the folded `d²S̃_Γ`.
    pub(crate) fn contract_scaled(&self, weight: &Matrix, pp_step: f64) -> Result<Matrix> {
        overlap_scaled_second_derivative_contract_images(
            &self.shells,
            self.nat,
            self.pair_images(),
            &self.dq_dr,
            &self.dcn_dr,
            &self.d2q_dr,
            &self.d2cn_dr,
            weight,
            pp_step,
        )
    }

    pub(crate) fn nao(&self) -> usize {
        self.nao
    }
    pub(crate) fn nat(&self) -> usize {
        self.nat
    }
    pub(crate) fn shells(&self) -> &[ShellBasis] {
        &self.shells
    }
    /// The AO->atom map. Production terms index `context.atom_of_ao` directly
    /// (this module's atomic-charge adjoint does); this accessor exists for the
    /// `#[cfg(test)]` gates in `frozen_total`, `moment` and this file that
    /// rebuild Mulliken populations outside the context.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn atom_of_ao(&self) -> &[usize] {
        &self.atom_of_ao
    }
    /// The q-vSZP BASIS charge geometry first derivatives `dq_basis[i][a]`
    /// (`[nat][3N]`) this context drives the dynamic-coefficient response with
    /// (from `eeqbc2025_basis_charge_derivatives`). These -- NOT the Mulliken
    /// atomic charge derivatives -- are what the AES moment / overlap coefficient
    /// responses consume, so a term that reuses this context (e.g. AES) must pull
    /// its charge/CN drivers from here.
    pub(crate) fn basis_charge_derivatives(&self) -> &[Vec<f64>] {
        &self.dq_dr
    }
    /// The q-vSZP basis coordination-number first derivatives `dCN_basis[i][a]`
    /// (`[nat][3N]`); the CN form matches the production basis driver (MCTC-erf by
    /// default). Companion to [`Self::basis_charge_derivatives`].
    pub(crate) fn basis_cn_derivatives(&self) -> &[Vec<f64>] {
        &self.dcn_dr
    }
    /// The q-vSZP basis charge geometry second derivatives `d2q_basis[i][a][b]`
    /// (`[nat][3N][3N]`, exact analytic EEQ-BC implicit derivative).
    pub(crate) fn basis_charge_second_derivatives(&self) -> &[Vec<Vec<f64>>] {
        &self.d2q_dr
    }
    /// The q-vSZP basis coordination-number second derivatives
    /// `d2CN_basis[i][a][b]` (`[nat][3N][3N]`).
    pub(crate) fn basis_cn_second_derivatives(&self) -> &[Vec<Vec<f64>>] {
        &self.d2cn_dr
    }
    /// `ao_shell[μ]` = the shell index (in this context's / the charge basis'
    /// shell ordering) owning AO `μ`. This is the ordering the second-order
    /// Coulomb `γ₂`, the shell charges, `γ₄`, and the spin coupling all use, so
    /// shell-resolved charge/magnetization derivatives MUST be indexed with this
    /// map (NOT the H0 shell map, whose within-atom shell order can differ).
    pub(crate) fn ao_shell(&self) -> Vec<usize> {
        let mut map = vec![0usize; self.nao];
        for (shell_index, shell) in self.shells.iter().enumerate() {
            for p in 0..shell.ao_count {
                map[shell.ao_offset + p] = shell_index;
            }
        }
        map
    }
}

/// Production entry: the raw overlap Hessian contracted with an adjoint `W`,
/// `Σ_μν W̄_μν ∂²S_μν/∂R_a∂R_b` (`3N x 3N`), built for a molecule end to end
/// (a thin wrapper over [`RawOverlapHessianContext`] for single-adjoint use).
///
/// With `W` = the energy-weighted density this is the overlap-metric (Pulay)
/// contribution to the frozen-density energy Hessian; with a shell-masked density
/// adjoint it gives the Mulliken charge-response second derivatives.
// The energy-Hessian term assembly has landed and does NOT call this: it drives
// the same channels through a shared `RawOverlapHessianContext` instead of
// rebuilding one per call. This standalone front's readers are the gates in this
// file and in `response::perturbation`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn raw_overlap_hessian_contract(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    weight: &Matrix,
    step: f64,
) -> Result<Matrix> {
    RawOverlapHessianContext::build(parameters, molecule, options, step)?.contract(weight)
}

/// Frozen-density Mulliken **atomic charge** second derivatives
/// `d²q_A/dR_a dR_b = −Σ_{μ∈A,ν} P_μν ∂²S_μν/∂R_a∂R_b`, one `3N x 3N` matrix per
/// atom, using the raw overlap Hessian context. The adjoint for atom `A` is the
/// density with rows restricted to `A`'s AOs; the context's `½(W+Wᵀ)` (with `S`
/// symmetric) reproduces the row-masked contraction exactly. `q = Z − pop`, hence
/// the sign. Cost is `nat` contractions — use [`atomic_charge_adjoint_overlap_hessian`]
/// when only an adjoint-weighted sum `Σ_A v_A d²q_A` is needed (one contraction).
pub(crate) fn mulliken_atomic_charge_second_derivatives(
    context: &RawOverlapHessianContext,
    density: &Matrix,
) -> Result<Vec<Matrix>> {
    let (nat, nao) = (context.nat, context.nao);
    if density.nrows() != nao || density.ncols() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "Mulliken charge Hessian density".to_string(),
            expected: format!("{nao}x{nao}"),
            actual: format!("{}x{}", density.nrows(), density.ncols()),
        });
    }
    // Independent per-atom masked `context.contract` (pure context) -> rayon.
    use rayon::prelude::*;
    (0..nat)
        .into_par_iter()
        .map(|atom| {
            let mut masked = Matrix::zeros(nao, nao);
            for mu in 0..nao {
                if context.atom_of_ao[mu] == atom {
                    for nu in 0..nao {
                        masked[(mu, nu)] = density[(mu, nu)];
                    }
                }
            }
            // contract = d²pop_A; q = Z − pop ⇒ d²q_A = −contract.
            Ok(context.contract(&masked)?.scaled(-1.0))
        })
        .collect::<Result<Vec<_>>>()
}

/// The `v·q_ab` contribution to a frozen-density energy-term Hessian from an
/// atomic-charge adjoint `v_A = ∂E/∂q_A`: `Σ_A v_A d²q_A/dR_a dR_b`. Since
/// `Σ_A v_A d²q_A = −Σ_μν v_{atom(μ)} P_μν ∂²S_μν`, this is a **single**
/// contraction with the row-adjoint-weighted density `W_μν = −v_{atom(μ)} P_μν`
/// (the "convert the atomic-charge adjoint to a shell-population mask once"
/// discipline) — no per-atom `d²q` tensor. Returns the `3N x 3N` block.
pub(crate) fn atomic_charge_adjoint_overlap_hessian(
    context: &RawOverlapHessianContext,
    density: &Matrix,
    atom_adjoint: &[f64],
) -> Result<Matrix> {
    let nao = context.nao;
    if atom_adjoint.len() != context.nat {
        return Err(GxtbError::DimensionMismatch {
            context: "atomic charge adjoint".to_string(),
            expected: format!("{} atoms", context.nat),
            actual: format!("{} adjoint entries", atom_adjoint.len()),
        });
    }
    let mut weight = Matrix::zeros(nao, nao);
    for mu in 0..nao {
        let v = atom_adjoint[context.atom_of_ao[mu]];
        if v == 0.0 {
            continue;
        }
        for nu in 0..nao {
            weight[(mu, nu)] = -v * density[(mu, nu)];
        }
    }
    context.contract(&weight)
}

/// The frozen-density charge curvature, DEFERRED. A frozen term's chain rule
/// multiplies the Mulliken charge (and shell magnetization) second
/// derivatives by coefficients that do not depend on the Cartesian pair
/// `(a, b)`, so each term only records them here — `shell[s]` on `∂²q_s`
/// (the context's charge-basis shell order, [`RawOverlapHessianContext::ao_shell`]),
/// `atom[A]` on `∂²q_A`, `spin[s]` on `∂²m_s` — and [`Self::resolve`] forms
/// `Σ_s shell_s ∂²q_s + Σ_A atom_A ∂²q_A + Σ_s spin_s ∂²m_s` with ONE
/// overlap-Hessian contraction, where materializing the `∂²q` first costs one
/// contraction per shell and per atom.
pub(crate) struct ChargeCurvature {
    pub(crate) shell: Vec<f64>,
    pub(crate) atom: Vec<f64>,
    pub(crate) spin: Vec<f64>,
}

impl ChargeCurvature {
    /// Zero coefficients for every shell and atom of `context`.
    pub(crate) fn new(context: &RawOverlapHessianContext) -> Self {
        let nshell = context.shells.len();
        Self {
            shell: vec![0.0; nshell],
            atom: vec![0.0; context.nat],
            spin: vec![0.0; nshell],
        }
    }

    /// `Σ_s shell_s ∂²q_s + Σ_A atom_A ∂²q_A + Σ_s spin_s ∂²m_s` (`3N x 3N`), or
    /// `None` when every coefficient is zero. With `q = ref − Σ_{μ∈site,ν} P_μν S_νμ`
    /// and `m_s = Σ_{μ∈s,ν} M_μν S_νμ` (`M = Pα − Pβ`, `spin_density`), the
    /// sum is the contraction with the row-weighted adjoint
    /// `W_μν = −(shell_{s(μ)} + atom_{A(μ)}) P_μν + spin_{s(μ)} M_μν`.
    #[cfg(test)]
    pub(crate) fn resolve(
        &self,
        context: &RawOverlapHessianContext,
        density: &Matrix,
        spin_density: Option<&Matrix>,
    ) -> Result<Option<Matrix>> {
        match self.weight(context, density, spin_density)? {
            Some(weight) => {
                let _scope = crate::profiler::profile_scope("hessian.frozen.charge_curvature");
                context.contract(&weight).map(Some)
            }
            None => Ok(None),
        }
    }

    /// The row-weighted charge-curvature adjoint `W` (for a batched
    /// contraction), or `None` when every coefficient is zero.
    pub(crate) fn weight(
        &self,
        context: &RawOverlapHessianContext,
        density: &Matrix,
        spin_density: Option<&Matrix>,
    ) -> Result<Option<Matrix>> {
        let nao = context.nao;
        let nshell = context.shells.len();
        if self.shell.len() != nshell || self.spin.len() != nshell || self.atom.len() != context.nat
        {
            return Err(GxtbError::DimensionMismatch {
                context: "deferred charge curvature coefficients".to_string(),
                expected: format!("{nshell} shells and {} atoms", context.nat),
                actual: format!(
                    "{} shell / {} spin / {} atom coefficients",
                    self.shell.len(),
                    self.spin.len(),
                    self.atom.len()
                ),
            });
        }
        let spin_live = self.spin.iter().any(|v| *v != 0.0);
        if !spin_live && self.shell.iter().chain(&self.atom).all(|v| *v == 0.0) {
            return Ok(None);
        }
        let spin_density = if spin_live {
            Some(spin_density.ok_or_else(|| {
                GxtbError::InvalidInput(
                    "deferred magnetization curvature without a spin density".to_string(),
                )
            })?)
        } else {
            None
        };
        for matrix in std::iter::once(density).chain(spin_density) {
            if matrix.nrows() != nao || matrix.ncols() != nao {
                return Err(GxtbError::DimensionMismatch {
                    context: "deferred charge curvature density".to_string(),
                    expected: format!("{nao}x{nao}"),
                    actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
                });
            }
        }
        let ao_shell = context.ao_shell();
        let mut weight = Matrix::zeros(nao, nao);
        for mu in 0..nao {
            let charge = self.shell[ao_shell[mu]] + self.atom[context.atom_of_ao[mu]];
            if charge != 0.0 {
                for nu in 0..nao {
                    weight[(mu, nu)] = -charge * density[(mu, nu)];
                }
            }
            if let Some(spin_density) = spin_density {
                let spin = self.spin[ao_shell[mu]];
                if spin != 0.0 {
                    for nu in 0..nao {
                        weight[(mu, nu)] += spin * spin_density[(mu, nu)];
                    }
                }
            }
        }
        Ok(Some(weight))
    }
}

// ---------------------------------------------------------------------------
// Scaled/H0 (diatomic-frame) overlap Hessian.
//
// The EHT Hamiltonian is built on the SCALED overlap
// `S̃ = T(bond)ᵀ (K ∘ (T S T)) T` (the diatomic-frame σ/π/δ projection of the
// H0-basis overlap). Like the raw overlap, S̃ is BILINEAR in the two H0
// coefficient vectors (the frame/scale wrapper is linear in S, and S is bilinear
// in `c^L,c^R`), so the same PP/PC/CC split applies — with the H0 basis
// (`h0_response`) and the SCALED block builders. The coefficient drivers
// (`dq_basis/dR`, `dCN/dR`, and the second derivatives) are IDENTICAL to the raw
// path: `build_shell_basis` drives BOTH `response` and `h0_response` off the
// q-vSZP basis CN. `S̃(A,B)` is translationally invariant (a function of the bond
// `A−B` only), so the PP channel obeys `H_BB=H_AA`, `H_AB=−H_AA` exactly like the
// raw case; its per-pair `H_AA` is obtained by central-differencing the analytic
// scaled first derivative on the left center (robust across the diatomic-frame
// gauge singularity, where the analytic first derivative itself falls back to a
// bond finite difference).

/// Base scaled/H0 spherical block for substituted H0 coefficient vectors.
fn scaled_block(left: &ShellBasis, right: &ShellBasis, cl: &[f64], cr: &[f64]) -> Result<Matrix> {
    scaled_spherical_block_from_functions(
        left,
        right,
        &left.h0_cartesian_functions(cl),
        &right.h0_cartesian_functions(cr),
        DiatomicChannelScales::default(),
    )
}

/// `∂S̃/∂A` (left center), each axis, for substituted H0 coefficient vectors —
/// the scaled analog of `cartesian_overlap_block_derivs_wrt_a` composed through
/// the diatomic frame. For a same-atom pair the frame is absent (on-site block).
fn scaled_block_deriv_a(
    left: &ShellBasis,
    right: &ShellBasis,
    cl: &[f64],
    cr: &[f64],
) -> Result<[Matrix; 3]> {
    let lf = left.h0_cartesian_functions(cl);
    let rf = right.h0_cartesian_functions(cr);
    let (cart, dcart) = cartesian_overlap_block_derivs_wrt_a(&lf, &rf)?;
    let (la, lb) = (left.angular_momentum, right.angular_momentum);
    if left.atom_index == right.atom_index {
        Ok([
            spherical_overlap_from_cartesian(&dcart[0], la, lb)?,
            spherical_overlap_from_cartesian(&dcart[1], la, lb)?,
            spherical_overlap_from_cartesian(&dcart[2], la, lb)?,
        ])
    } else {
        let pair_scales = pair_diatomic_scales(left, right, DiatomicChannelScales::default());
        let bond = [
            left.center[0] - right.center[0],
            left.center[1] - right.center[1],
            left.center[2] - right.center[2],
        ];
        let (_, d) =
            diatomic_frame_scaled_overlap_derivs(&cart, &dcart, la, lb, bond, pair_scales)?;
        Ok(d)
    }
}

/// PP channel of the SCALED overlap second derivative (frozen H0 coefficients,
/// both derivatives on the positions). FULLY ANALYTIC: per off-atom pair the
/// position second derivative `H_AA = ∂²S̃/∂A²` is the closed-form gauge-free
/// projector assembly ([`scaled_block_center_hessian`] — polynomial channel
/// projectors in `Trio2` + the exact spherical `d²S`); `H_BB=H_AA`,
/// `H_AB=−H_AA` follow from translational invariance. Same-atom pairs
/// contribute nothing. The `step` parameter is retained for signature
/// compatibility and IGNORED (the row-FD variant below is the gate reference).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn overlap_scaled_pp_second_derivative_contract(
    shells: &[ShellBasis],
    nat: usize,
    weight: &Matrix,
    step: f64,
) -> Result<Matrix> {
    overlap_scaled_pp_second_derivative_contract_images(shells, nat, None, weight, step)
}

/// A per-(shell pair, image) scale applied INSIDE the scaled-overlap Hessian
/// fold: `(left, image-shifted right, pair distance) -> scale`. The Γ H0
/// Hessian passes the EHT prefactor `f(r_T)` here, because `H0_Γ = Σ_T f(r_T)
/// S̃(T)` is a per-image product that cannot be factored out of the fold
/// (the periodic Γ Hessian band_second). `None` = unit scale (the plain `d²S̃` contraction).
pub(crate) type PairImageScale<'a> = &'a (dyn Fn(&ShellBasis, &ShellBasis, f64) -> f64 + Sync);

/// Image-aware SCALED PP core (the periodic Γ Hessian band_second): the closed-form center Hessian
/// folded over the band-screen-included images (same conventions as the raw
/// PP core — same-atom pairs vanish for every translation).
pub(crate) fn overlap_scaled_pp_second_derivative_contract_images(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    weight: &Matrix,
    step: f64,
) -> Result<Matrix> {
    overlap_scaled_pp_second_derivative_contract_images_scaled(
        shells, nat, images, weight, step, None,
    )
}

pub(crate) fn overlap_scaled_pp_second_derivative_contract_images_scaled(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    weight: &Matrix,
    step: f64,
    scale: Option<PairImageScale<'_>>,
) -> Result<Matrix> {
    let _ = step;
    let ndof = 3 * nat;
    // Common translation ⇒ PP vanishes for a same-atom pair. Pairs in
    // parallel, scattered serially in pair order (the serial loop's result).
    let pairs = shell_pairs(shells, false, true);
    let per_pair = map_pairs(&pairs, |left_index, right_index| -> Result<[[f64; 3]; 3]> {
        let left = &shells[left_index];
        let right = &shells[right_index];
        let cl = left.h0_response.coeff.clone();
        let cr = right.h0_response.coeff.clone();
        // Contract with W̄, ×2 for the (L,R)+(R,L) halves; H_AB = −H_AA.
        let mut c_aa = [[0.0f64; 3]; 3];
        for_each_band_pair_image(left, right, images, |effective_right, distance| {
            let s = scale.map_or(1.0, |f| f(left, effective_right, distance));
            if s == 0.0 {
                return Ok(());
            }
            let h_aa = super::scaled_overlap_analytic::scaled_block_center_hessian(
                left,
                effective_right,
                &cl,
                &cr,
            )?;
            for alpha in 0..3 {
                for beta in 0..3 {
                    let acc = pair_block_contraction(weight, left, right, &h_aa[alpha][beta]);
                    c_aa[alpha][beta] += 2.0 * s * acc;
                }
            }
            Ok(())
        })?;
        Ok(c_aa)
    })?;
    let mut hessian = Matrix::zeros(ndof, ndof);
    for (&(left_index, right_index), c_aa) in pairs.iter().zip(&per_pair) {
        let (i, j) = (
            shells[left_index].atom_index,
            shells[right_index].atom_index,
        );
        for alpha in 0..3 {
            for beta in 0..3 {
                let v = c_aa[alpha][beta];
                hessian[(3 * i + alpha, 3 * i + beta)] += v;
                hessian[(3 * j + alpha, 3 * j + beta)] += v;
                hessian[(3 * i + alpha, 3 * j + beta)] -= v;
                hessian[(3 * j + alpha, 3 * i + beta)] -= c_aa[beta][alpha];
            }
        }
    }
    Ok(hessian)
}

/// Row-FD GATE REFERENCE for the scaled PP channel: the pre-conversion
/// central difference (`step`) of the analytic scaled first derivative on the
/// left center. Kept ONLY to gate [`overlap_scaled_pp_second_derivative_contract`].
#[cfg(test)]
pub(crate) fn overlap_scaled_pp_second_derivative_contract_fd(
    shells: &[ShellBasis],
    nat: usize,
    weight: &Matrix,
    step: f64,
) -> Result<Matrix> {
    let ndof = 3 * nat;
    let mut hessian = Matrix::zeros(ndof, ndof);
    for left_index in 0..shells.len() {
        for right_index in (left_index + 1)..shells.len() {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let (i, j) = (left.atom_index, right.atom_index);
            if i == j {
                continue; // common translation ⇒ PP vanishes
            }
            let (ol, or, nl, nr) = (
                left.ao_offset,
                right.ao_offset,
                left.ao_count,
                right.ao_count,
            );
            let cl = left.h0_response.coeff.clone();
            let cr = right.h0_response.coeff.clone();
            // H_AA[α][β] = d/dA_α ( ∂S̃/∂A_β ), central difference on A_α, ×2 for
            // the (L,R)+(R,L) halves; contract with W̄.
            let mut c_aa = [[0.0f64; 3]; 3];
            for alpha in 0..3 {
                let mut lp = left.clone();
                lp.center[alpha] += step;
                let mut lm = left.clone();
                lm.center[alpha] -= step;
                let dp = scaled_block_deriv_a(&lp, right, &cl, &cr)?;
                let dm = scaled_block_deriv_a(&lm, right, &cl, &cr)?;
                for beta in 0..3 {
                    let mut acc = 0.0;
                    for p in 0..nl {
                        for q in 0..nr {
                            let w = 0.5 * (weight[(ol + p, or + q)] + weight[(or + q, ol + p)]);
                            acc += w * (dp[beta][(p, q)] - dm[beta][(p, q)]) / (2.0 * step);
                        }
                    }
                    c_aa[alpha][beta] = 2.0 * acc;
                }
            }
            // Symmetrize (mixed partials commute); H_AB = −H_AA.
            for alpha in 0..3 {
                for beta in (alpha + 1)..3 {
                    let avg = 0.5 * (c_aa[alpha][beta] + c_aa[beta][alpha]);
                    c_aa[alpha][beta] = avg;
                    c_aa[beta][alpha] = avg;
                }
            }
            for alpha in 0..3 {
                for beta in 0..3 {
                    let v = c_aa[alpha][beta];
                    hessian[(3 * i + alpha, 3 * i + beta)] += v;
                    hessian[(3 * j + alpha, 3 * j + beta)] += v;
                    hessian[(3 * i + alpha, 3 * j + beta)] -= v;
                    hessian[(3 * j + alpha, 3 * i + beta)] -= c_aa[beta][alpha];
                }
            }
        }
    }
    Ok(hessian)
}

/// Image-aware SCALED CC core (the periodic Γ Hessian band_second): the 14 contracted scalars
/// accumulate over every band-screen-included image of each pair (same-atom
/// pairs and self-images INCLUDED — the H0 coefficient response has no
/// position locality).
#[allow(clippy::too_many_arguments)]
pub(crate) fn overlap_scaled_cc_second_derivative_contract_images(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    weight: &Matrix,
) -> Result<Matrix> {
    overlap_scaled_cc_second_derivative_contract_images_scaled(
        shells, nat, images, dq_dr, dcn_dr, d2q_dr, d2cn_dr, weight, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn overlap_scaled_cc_second_derivative_contract_images_scaled(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    weight: &Matrix,
    scale: Option<PairImageScale<'_>>,
) -> Result<Matrix> {
    // Pairs in parallel, scattered serially in pair order.
    let pairs = shell_pairs(shells, true, false);
    let per_pair = map_pairs(&pairs, |left_index, right_index| -> Result<[f64; 14]> {
        let left = &shells[left_index];
        let right = &shells[right_index];
        let need = || {
            GxtbError::InvalidInput(
                "scaled overlap CC Hessian requires shells built with need_hessian".to_string(),
            )
        };
        let sl = left.h0_second_response.as_ref().ok_or_else(need)?;
        let sr = right.h0_second_response.as_ref().ok_or_else(need)?;
        let (rl, rr) = (&left.h0_response, &right.h0_response);
        let factor = if left_index == right_index { 1.0 } else { 2.0 };
        let mut w14 = [0.0f64; 14];
        let mut fold = |effective_right: &ShellBasis, distance: f64| -> Result<()> {
            let s = scale.map_or(1.0, |f| f(left, effective_right, distance));
            if s == 0.0 {
                return Ok(());
            }
            let sc = |cl: &[f64], cr: &[f64]| -> Result<f64> {
                Ok(s * factor
                    * pair_block_contraction(
                        weight,
                        left,
                        right,
                        &scaled_block(left, effective_right, cl, cr)?,
                    ))
            };
            w14[0] += sc(&sl.d2coeff_dq2, &rr.coeff)?;
            w14[1] += sc(&sl.d2coeff_dqdcn, &rr.coeff)?;
            w14[2] += sc(&sl.d2coeff_dcn2, &rr.coeff)?;
            w14[3] += sc(&rl.coeff, &sr.d2coeff_dq2)?;
            w14[4] += sc(&rl.coeff, &sr.d2coeff_dqdcn)?;
            w14[5] += sc(&rl.coeff, &sr.d2coeff_dcn2)?;
            w14[6] += sc(&rl.dcoeff_dq, &rr.coeff)?;
            w14[7] += sc(&rl.dcoeff_dcn, &rr.coeff)?;
            w14[8] += sc(&rl.coeff, &rr.dcoeff_dq)?;
            w14[9] += sc(&rl.coeff, &rr.dcoeff_dcn)?;
            w14[10] += sc(&rl.dcoeff_dq, &rr.dcoeff_dq)?;
            w14[11] += sc(&rl.dcoeff_dq, &rr.dcoeff_dcn)?;
            w14[12] += sc(&rl.dcoeff_dcn, &rr.dcoeff_dq)?;
            w14[13] += sc(&rl.dcoeff_dcn, &rr.dcoeff_dcn)?;
            Ok(())
        };
        for_each_band_pair_image(left, right, images, |effective_right, distance| {
            fold(effective_right, distance)
        })?;
        Ok(w14)
    })?;
    let mut scatter = CcDriverScatter::new(nat);
    for (&(left_index, right_index), w14) in pairs.iter().zip(&per_pair) {
        scatter.add_pair(
            shells[left_index].atom_index,
            shells[right_index].atom_index,
            *w14,
            dq_dr,
            dcn_dr,
            d2q_dr,
            d2cn_dr,
        );
    }
    scatter.finish(dq_dr, dcn_dr, d2q_dr, d2cn_dr)
}

/// Image-aware SCALED PC core (the periodic Γ Hessian band_second): the four `∂/∂A`-contracted H0
/// response scalars accumulate over every band-screen-included image of each
/// different-atom pair.
pub(crate) fn overlap_scaled_pc_second_derivative_contract_images(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    weight: &Matrix,
) -> Result<Matrix> {
    overlap_scaled_pc_second_derivative_contract_images_scaled(
        shells, nat, images, dq_dr, dcn_dr, weight, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn overlap_scaled_pc_second_derivative_contract_images_scaled(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    weight: &Matrix,
    scale: Option<PairImageScale<'_>>,
) -> Result<Matrix> {
    let ndof = 3 * nat;
    // Pairs in parallel, scattered serially in pair order.
    let pairs = shell_pairs(shells, false, true);
    let per_pair = map_pairs(&pairs, |left_index, right_index| -> Result<[[f64; 3]; 4]> {
        let left = &shells[left_index];
        let right = &shells[right_index];
        let (rl, rr) = (&left.h0_response, &right.h0_response);
        let contract =
            |blk: &Matrix| -> f64 { 2.0 * pair_block_contraction(weight, left, right, blk) };
        // [lq, lc, rq, rc] per axis.
        let mut wd = [[0.0f64; 3]; 4];
        let mut fold = |effective_right: &ShellBasis, distance: f64| -> Result<()> {
            let s = scale.map_or(1.0, |f| f(left, effective_right, distance));
            if s == 0.0 {
                return Ok(());
            }
            let mut add = |slot: usize, cl: &[f64], cr: &[f64]| -> Result<()> {
                let d = scaled_block_deriv_a(left, effective_right, cl, cr)?;
                wd[slot][0] += s * contract(&d[0]);
                wd[slot][1] += s * contract(&d[1]);
                wd[slot][2] += s * contract(&d[2]);
                Ok(())
            };
            add(0, &rl.dcoeff_dq, &rr.coeff)?;
            add(1, &rl.dcoeff_dcn, &rr.coeff)?;
            add(2, &rl.coeff, &rr.dcoeff_dq)?;
            add(3, &rl.coeff, &rr.dcoeff_dcn)?;
            Ok(())
        };
        for_each_band_pair_image(left, right, images, |effective_right, distance| {
            fold(effective_right, distance)
        })?;
        Ok(wd)
    })?;
    let mut hessian = Matrix::zeros(ndof, ndof);
    for (&(left_index, right_index), [wd_lq, wd_lc, wd_rq, wd_rc]) in pairs.iter().zip(&per_pair) {
        let (i, j) = (
            shells[left_index].atom_index,
            shells[right_index].atom_index,
        );
        for (atom_a, sign) in [(i, 1.0f64), (j, -1.0f64)] {
            for axis in 0..3 {
                let a = 3 * atom_a + axis;
                for b in 0..ndof {
                    let g = sign
                        * (dq_dr[i][b] * wd_lq[axis]
                            + dcn_dr[i][b] * wd_lc[axis]
                            + dq_dr[j][b] * wd_rq[axis]
                            + dcn_dr[j][b] * wd_rc[axis]);
                    if g != 0.0 {
                        hessian[(a, b)] += g;
                        hessian[(b, a)] += g;
                    }
                }
            }
        }
    }
    Ok(hessian)
}

/// Image-aware full SCALED `d²S̃` contract (the periodic Γ Hessian band_second): PP + PC + CC over
/// the band-fold image set, or the molecular home-only walk with `None`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn overlap_scaled_second_derivative_contract_images(
    shells: &[ShellBasis],
    nat: usize,
    images: PairImageFold<'_>,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    weight: &Matrix,
    pp_step: f64,
) -> Result<Matrix> {
    let mut hessian =
        overlap_scaled_pp_second_derivative_contract_images(shells, nat, images, weight, pp_step)?;
    let pc = overlap_scaled_pc_second_derivative_contract_images(
        shells, nat, images, dq_dr, dcn_dr, weight,
    )?;
    let cc = overlap_scaled_cc_second_derivative_contract_images(
        shells, nat, images, dq_dr, dcn_dr, d2q_dr, d2cn_dr, weight,
    )?;
    hessian.add_assign(&pc)?;
    hessian.add_assign(&cc)?;
    Ok(hessian)
}

/// `Σ_T scale(T)·Σ_μν W̄_μν ∂²S̃_μν(T)/∂R_a∂R_b` — the PP+PC+CC folded scaled
/// overlap Hessian with a per-(pair, image) scale applied INSIDE the fold.
/// The Γ H0 frozen Hessian's `f_T · d²S̃(T)` term (the periodic Γ Hessian band_second) is exactly
/// this with `scale` = the EHT prefactor at that image's distance; a molecular
/// context (no cell) reduces it to the single home term.
pub(crate) fn overlap_scaled_second_derivative_contract_scaled_images(
    context: &RawOverlapHessianContext,
    weight: &Matrix,
    pp_step: f64,
    scale: PairImageScale<'_>,
) -> Result<Matrix> {
    let shells = context.shells();
    let nat = context.nat();
    let images = context.pair_images();
    let mut hessian = overlap_scaled_pp_second_derivative_contract_images_scaled(
        shells,
        nat,
        images,
        weight,
        pp_step,
        Some(scale),
    )?;
    let pc = overlap_scaled_pc_second_derivative_contract_images_scaled(
        shells,
        nat,
        images,
        &context.dq_dr,
        &context.dcn_dr,
        weight,
        Some(scale),
    )?;
    let cc = overlap_scaled_cc_second_derivative_contract_images_scaled(
        shells,
        nat,
        images,
        &context.dq_dr,
        &context.dcn_dr,
        &context.d2q_dr,
        &context.d2cn_dr,
        weight,
        Some(scale),
    )?;
    hessian.add_assign(&pc)?;
    hessian.add_assign(&cc)?;
    Ok(hessian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hessian::analytic::coordination_number_atom_hessian;
    use crate::integrals::{
        GeneratedScfOptions, build_shell_basis, eeqbc2025_basis_charge_derivatives,
        eeqbc2025_basis_charge_second_derivatives, eeqbc2025_basis_charges, raw_spherical_block,
    };
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    /// The batched, pair-parallel raw contraction against the single-adjoint
    /// one and across thread counts, BIT FOR BIT: a dense non-symmetric
    /// adjoint, an atom-row mask and a shell-row mask (both with structurally
    /// zero pairs the walk skips) in one batch equal their own contractions,
    /// and the raw and scaled contractions in a 1-thread pool (the pairs in
    /// order on one thread) equal those in a 4-thread pool. Off-axis water,
    /// cisplatin and a periodic water cell.
    #[test]
    fn the_batched_parallel_contraction_is_the_serial_one_bit_for_bit() {
        fn assert_bits(a: &Matrix, b: &Matrix, what: &str) {
            for (k, (x, y)) in a.data().iter().zip(b.data().iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "{what}, word {k}: {x:e} vs {y:e}");
            }
            assert!(a.data().iter().any(|v| *v != 0.0), "{what} is all zero");
        }
        let pool = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
        };
        let (serial, parallel) = (pool(1), pool(4));
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let water_atoms = vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.12, 1.43, 1.02]),
            atom(1, [-0.2, -1.38, 1.1]),
        ];
        let water = Molecule::new(water_atoms.clone(), 0).expect("water");
        let cisplatin = Molecule::from_xyz_file(
            "validation/oracle/parity_cases/cisplatin.xyz",
            crate::molecule::CoordinateUnit::Angstrom,
        )
        .expect("cisplatin");
        let cell =
            crate::periodic::Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]])
                .expect("cell");
        let water_cell = Molecule::new(water_atoms, 0)
            .expect("water")
            .with_cell(cell);
        let options = GeneratedScfOptions::default();
        for (label, molecule) in [
            ("water", water),
            ("cisplatin", cisplatin),
            ("water cell", water_cell),
        ] {
            let context =
                RawOverlapHessianContext::build(&parameters, &molecule, &options, 1.0e-3).unwrap();
            let nao = context.nao();
            let ao_shell = context.ao_shell();
            let mut dense = Matrix::zeros(nao, nao);
            let mut atom_rows = Matrix::zeros(nao, nao);
            let mut shell_rows = Matrix::zeros(nao, nao);
            for i in 0..nao {
                for j in 0..nao {
                    let w = (0.25 + 0.07 * i as f64) * (0.3 - 0.02 * j as f64)
                        + if i == j { 0.4 } else { 0.0 };
                    dense[(i, j)] = w;
                    if context.atom_of_ao()[i] == 0 {
                        atom_rows[(i, j)] = w;
                    }
                    if ao_shell[i] == 1 {
                        shell_rows[(i, j)] = w;
                    }
                }
            }
            let weights = [&dense, &atom_rows, &shell_rows];
            let batch = parallel
                .install(|| context.contract_batch(&weights))
                .unwrap();
            for (name, weight, batched) in [
                ("dense", &dense, &batch[0]),
                ("atom rows", &atom_rows, &batch[1]),
                ("shell rows", &shell_rows, &batch[2]),
            ] {
                let single = parallel.install(|| context.contract(weight)).unwrap();
                assert_bits(
                    &single,
                    batched,
                    &format!("{label} {name}: batch vs single"),
                );
                let one_thread = serial.install(|| context.contract(weight)).unwrap();
                assert_bits(
                    &one_thread,
                    &single,
                    &format!("{label} {name}: 1 vs 4 threads"),
                );
            }
            let scaled_one = serial
                .install(|| context.contract_scaled(&dense, 1.0e-3))
                .unwrap();
            let scaled_four = parallel
                .install(|| context.contract_scaled(&dense, 1.0e-3))
                .unwrap();
            assert_bits(
                &scaled_one,
                &scaled_four,
                &format!("{label} scaled: 1 vs 4 threads"),
            );
        }
    }

    /// The factored CC driver scatter (`Dᵀ M D + Σ_I (u_I ∂²q_I + t_I ∂²CN_I)`)
    /// against the dense per-pair scatter it replaces, through the full raw
    /// and scaled contractions with a NON-symmetric adjoint: off-axis water,
    /// cisplatin (d shells, many shell pairs per atom pair) and a periodic
    /// water cell (image folds). A summation-order change, so the bar is
    /// 1e-12 of the contraction's scale (pre-registered).
    #[test]
    fn the_factored_cc_scatter_matches_the_per_pair_scatter() {
        fn per_pair<T>(f: impl FnOnce() -> T) -> T {
            struct Restore(bool);
            impl Drop for Restore {
                fn drop(&mut self) {
                    FORCE_PER_PAIR_CC_SCATTER.with(|flag| flag.set(self.0));
                }
            }
            let _restore = Restore(FORCE_PER_PAIR_CC_SCATTER.with(|flag| flag.replace(true)));
            f()
        }
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let water_atoms = vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.12, 1.43, 1.02]),
            atom(1, [-0.2, -1.38, 1.1]),
        ];
        let water = Molecule::new(water_atoms.clone(), 0).expect("water");
        let cisplatin = Molecule::from_xyz_file(
            "validation/oracle/parity_cases/cisplatin.xyz",
            crate::molecule::CoordinateUnit::Angstrom,
        )
        .expect("cisplatin");
        let cell =
            crate::periodic::Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]])
                .expect("cell");
        let water_cell = Molecule::new(water_atoms, 0)
            .expect("water")
            .with_cell(cell);
        let options = GeneratedScfOptions::default();
        for (label, molecule) in [
            ("water", water),
            ("cisplatin", cisplatin),
            ("water cell", water_cell),
        ] {
            let context =
                RawOverlapHessianContext::build(&parameters, &molecule, &options, 1.0e-3).unwrap();
            let nao = context.nao();
            let mut weight = Matrix::zeros(nao, nao);
            for i in 0..nao {
                for j in 0..nao {
                    weight[(i, j)] = (0.25 + 0.07 * i as f64) * (0.3 - 0.02 * j as f64)
                        + if i == j { 0.4 } else { 0.0 };
                }
            }
            // Both scatters belong to the general route, the only one of the
            // scaled contraction.
            let raw = || crate::integrals::with_general_route(|| context.contract(&weight).unwrap());
            let scaled = || context.contract_scaled(&weight, 1.0e-3).unwrap();
            for (channel, reference, factored) in [
                ("raw", per_pair(raw), raw()),
                ("scaled", per_pair(scaled), scaled()),
            ] {
                let (mut worst, mut scale) = (0.0_f64, 0.0_f64);
                for a in 0..reference.nrows() {
                    for b in 0..reference.ncols() {
                        scale = scale.max(reference[(a, b)].abs());
                        let delta = (reference[(a, b)] - factored[(a, b)]).abs();
                        worst = if delta.is_nan() {
                            f64::NAN
                        } else {
                            worst.max(delta)
                        };
                    }
                }
                let relative = worst / scale;
                eprintln!(
                    "{label} {channel}: worst |Δ|/max|H| = {relative:.3e} (max|H| {scale:.3e})"
                );
                assert!(
                    relative <= 1.0e-12,
                    "{label} {channel}: the CC scatter moved by {relative:.3e}"
                );
            }
        }
        assert!(
            PER_PAIR_CC_SCATTERS.load(std::sync::atomic::Ordering::Relaxed) >= 6,
            "the per-pair switch never reached the CC scatter"
        );
    }

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    fn assemble_raw_overlap(shells: &[ShellBasis], nao: usize) -> Matrix {
        let mut s = Matrix::zeros(nao, nao);
        for left_index in 0..shells.len() {
            for right_index in left_index..shells.len() {
                let block = raw_spherical_block(&shells[left_index], &shells[right_index]).unwrap();
                let left = &shells[left_index];
                let right = &shells[right_index];
                for p in 0..left.ao_count {
                    for q in 0..right.ao_count {
                        let (mu, nu) = (left.ao_offset + p, right.ao_offset + q);
                        s[(mu, nu)] = block[(p, q)];
                        s[(nu, mu)] = block[(p, q)];
                    }
                }
            }
        }
        s
    }

    #[test]
    fn overlap_pp_contract_matches_frozen_coefficient_finite_difference() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        // Non-linear, non-axis-aligned water so PP is non-trivial.
        let molecule = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.12, 1.43, 1.02]),
                atom(1, [-0.2, -1.38, 1.1]),
            ],
            0,
        )
        .expect("molecule");
        let nat = molecule.len();
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule)
            .expect("cn")
            .values;
        let charges = eeqbc2025_basis_charges(&parameters, &molecule).expect("charges");
        let options = GeneratedScfOptions::default();
        let shells = build_shell_basis(&parameters, &molecule, &cn, &cn, &charges, &options)
            .expect("shells");
        let nao = shells.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);

        // A fixed symmetric adjoint W (rank-1 outer product + diagonal).
        let f = |i: usize| 0.3 + 0.1 * i as f64;
        let mut weight = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                weight[(i, j)] = f(i) * f(j) + if i == j { 0.5 } else { 0.0 };
            }
        }

        let analytic = overlap_pp_second_derivative_contract(&shells, nat, &weight).unwrap();

        // FD of the FROZEN-COEFFICIENT overlap contracted with W: displace shell
        // centers only (coefficients held fixed), rebuild S, contract.
        let contract_at = |shifts: &[(usize, usize, f64)]| -> f64 {
            let mut displaced = shells.clone();
            for shell in displaced.iter_mut() {
                for &(atom_index, axis, delta) in shifts {
                    if shell.atom_index == atom_index {
                        shell.center[axis] += delta;
                    }
                }
            }
            let s = assemble_raw_overlap(&displaced, nao);
            weight.trace_product(&s).unwrap()
        };

        let h = 1.0e-4;
        for a in 0..3 * nat {
            for b in a..3 * nat {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let corner = |sa: f64, sb: f64| contract_at(&[(aa, ax, sa * h), (ba, bx, sb * h)]);
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 1.0e-5,
                    "PP H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
                // symmetry
                assert!((analytic[(a, b)] - analytic[(b, a)]).abs() < 1.0e-10);
            }
        }
    }

    #[test]
    fn overlap_cc_contract_matches_frozen_position_finite_difference() {
        // CC = d²S with atomic positions FROZEN but the q-vSZP coefficients
        // recomputed at each geometry (via EEQ charge + CN). Validate the analytic
        // CC contract against a 4-corner FD of the frozen-position, dynamic-
        // coefficient overlap contracted with a fixed W.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.12, 1.43, 1.02]),
                atom(1, [-0.2, -1.38, 1.1]),
            ],
            0,
        )
        .expect("molecule");
        let nat = molecule.len();
        let ndof = 3 * nat;
        let options = GeneratedScfOptions {
            need_hessian: true,
            ..Default::default()
        };
        let step = 1.0e-3;

        let cn_res =
            crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule).expect("cn");
        let cn = cn_res.values.clone();
        let charges = eeqbc2025_basis_charges(&parameters, &molecule).expect("charges");
        let base_shells = build_shell_basis(&parameters, &molecule, &cn, &cn, &charges, &options)
            .expect("shells");
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);

        // Drivers (consistent with the CN/charge that `build_shell_basis` uses).
        let dq_full = eeqbc2025_basis_charge_derivatives(&parameters, &molecule, step).unwrap();
        let dq_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| (0..ndof).map(|a| dq_full[i][a / 3][a % 3]).collect())
            .collect();
        let dcn_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| {
                (0..ndof)
                    .map(|a| cn_res.derivatives[i][a / 3][a % 3])
                    .collect()
            })
            .collect();
        let d2q_dr =
            eeqbc2025_basis_charge_second_derivatives(&parameters, &molecule, step).unwrap();
        let d2cn_dr: Vec<Vec<Vec<f64>>> = (0..nat)
            .map(|i| {
                let mut m = Matrix::zeros(ndof, ndof);
                coordination_number_atom_hessian(&molecule, &parameters, i, &mut m).unwrap();
                (0..ndof)
                    .map(|a| (0..ndof).map(|b| m[(a, b)]).collect())
                    .collect()
            })
            .collect();

        let f = |i: usize| 0.3 + 0.1 * i as f64;
        let mut weight = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                weight[(i, j)] = f(i) * f(j) + if i == j { 0.5 } else { 0.0 };
            }
        }

        let analytic = overlap_cc_second_derivative_contract(
            &base_shells,
            nat,
            &dq_dr,
            &dcn_dr,
            &d2q_dr,
            &d2cn_dr,
            &weight,
        )
        .unwrap();

        // FD: rebuild coefficients at the displaced geometry, RESET centers to base
        // (frozen position), assemble raw S, contract with W.
        let contract_at = |shifts: &[(usize, usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            for &(atom_index, axis, delta) in shifts {
                atoms[atom_index].position[axis] += delta;
            }
            let displaced = Molecule::new(atoms, 0).unwrap();
            let dcn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &displaced)
                .unwrap()
                .values;
            let dch = eeqbc2025_basis_charges(&parameters, &displaced).unwrap();
            let mut shells =
                build_shell_basis(&parameters, &displaced, &dcn, &dcn, &dch, &options).unwrap();
            for (k, shell) in shells.iter_mut().enumerate() {
                shell.center = base_shells[k].center;
            }
            let s = assemble_raw_overlap(&shells, nao);
            weight.trace_product(&s).unwrap()
        };

        let h = 1.0e-3;
        for a in 0..ndof {
            for b in a..ndof {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let corner = |sa: f64, sb: f64| contract_at(&[(aa, ax, sa * h), (ba, bx, sb * h)]);
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 5.0e-4,
                    "CC H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
                assert!((analytic[(a, b)] - analytic[(b, a)]).abs() < 1.0e-9);
            }
        }
    }

    #[test]
    fn overlap_full_raw_second_derivative_matches_production_finite_difference() {
        // The decisive test: the full raw d²S contract (PP+PC+CC) vs a 4-corner FD
        // of the FULL production raw overlap S(R) — centers displaced AND dynamic
        // coefficients rebuilt (EEQ charge + CN) at each geometry. Validates the PC
        // channel (PP and CC are validated separately above).
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.12, 1.43, 1.02]),
                atom(1, [-0.2, -1.38, 1.1]),
            ],
            0,
        )
        .expect("molecule");
        let nat = molecule.len();
        let ndof = 3 * nat;
        let options = GeneratedScfOptions {
            need_hessian: true,
            ..Default::default()
        };
        let step = 1.0e-3;

        let cn_res =
            crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule).expect("cn");
        let cn = cn_res.values.clone();
        let charges = eeqbc2025_basis_charges(&parameters, &molecule).expect("charges");
        let base_shells = build_shell_basis(&parameters, &molecule, &cn, &cn, &charges, &options)
            .expect("shells");
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);

        let dq_full = eeqbc2025_basis_charge_derivatives(&parameters, &molecule, step).unwrap();
        let dq_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| (0..ndof).map(|a| dq_full[i][a / 3][a % 3]).collect())
            .collect();
        let dcn_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| {
                (0..ndof)
                    .map(|a| cn_res.derivatives[i][a / 3][a % 3])
                    .collect()
            })
            .collect();
        let d2q_dr =
            eeqbc2025_basis_charge_second_derivatives(&parameters, &molecule, step).unwrap();
        let d2cn_dr: Vec<Vec<Vec<f64>>> = (0..nat)
            .map(|i| {
                let mut m = Matrix::zeros(ndof, ndof);
                coordination_number_atom_hessian(&molecule, &parameters, i, &mut m).unwrap();
                (0..ndof)
                    .map(|a| (0..ndof).map(|b| m[(a, b)]).collect())
                    .collect()
            })
            .collect();

        let f = |i: usize| 0.25 + 0.08 * i as f64;
        let mut weight = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                weight[(i, j)] = f(i) * f(j) + if i == j { 0.4 } else { 0.0 };
            }
        }

        let analytic = overlap_second_derivative_contract_raw(
            &base_shells,
            nat,
            &dq_dr,
            &dcn_dr,
            &d2q_dr,
            &d2cn_dr,
            &weight,
        )
        .unwrap();

        // FD of the FULL production raw overlap (centers move + coefficients dynamic).
        let contract_at = |shifts: &[(usize, usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            for &(atom_index, axis, delta) in shifts {
                atoms[atom_index].position[axis] += delta;
            }
            let displaced = Molecule::new(atoms, 0).unwrap();
            let dcn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &displaced)
                .unwrap()
                .values;
            let dch = eeqbc2025_basis_charges(&parameters, &displaced).unwrap();
            let shells =
                build_shell_basis(&parameters, &displaced, &dcn, &dcn, &dch, &options).unwrap();
            let s = assemble_raw_overlap(&shells, nao);
            weight.trace_product(&s).unwrap()
        };

        let h = 1.0e-3;
        for a in 0..ndof {
            for b in a..ndof {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let corner = |sa: f64, sb: f64| contract_at(&[(aa, ax, sa * h), (ba, bx, sb * h)]);
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 2.0e-3,
                    "full raw H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
                assert!((analytic[(a, b)] - analytic[(b, a)]).abs() < 1.0e-9);
            }
        }
    }

    #[test]
    fn raw_overlap_hessian_entry_matches_production_finite_difference() {
        // The production entry (builds shells + gathers production-consistent
        // drivers with the q-vSZP basis CN) vs FD of the production raw overlap.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.1, 1.4, 1.05]),
                atom(1, [-0.15, -1.42, 1.08]),
            ],
            0,
        )
        .expect("molecule");
        let options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let mut opts = options.clone();
        opts.need_hessian = true;
        let build = |mol: &Molecule| {
            // MCTC-erf CN to match the production/context basis (see above).
            let bcn = qvszp_mctc_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let h0 = crate::coordination::gxtb_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let ch = eeqbc2025_basis_charges(&parameters, mol).unwrap();
            build_shell_basis(&parameters, mol, &bcn, &h0, &ch, &opts).unwrap()
        };
        let base = build(&molecule);
        let nao = base.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);
        let nat = molecule.len();

        let f = |i: usize| 0.25 + 0.07 * i as f64;
        let mut weight = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                weight[(i, j)] = f(i) * f(j) + if i == j { 0.4 } else { 0.0 };
            }
        }

        let analytic =
            raw_overlap_hessian_contract(&parameters, &molecule, &options, &weight, step).unwrap();

        let contract_at = |shifts: &[(usize, usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            for &(atom_index, axis, delta) in shifts {
                atoms[atom_index].position[axis] += delta;
            }
            let s = assemble_raw_overlap(&build(&Molecule::new(atoms, 0).unwrap()), nao);
            weight.trace_product(&s).unwrap()
        };

        let h = 1.0e-3;
        for a in 0..3 * nat {
            for b in a..3 * nat {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let corner = |sa: f64, sb: f64| contract_at(&[(aa, ax, sa * h), (ba, bx, sb * h)]);
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 2.0e-3,
                    "entry H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    /// the periodic Γ Hessian band_second gate (RAW channels): the image-aware PP+PC+CC contract
    /// through [`RawOverlapHessianContext`] on a compact sheared periodic
    /// water cell vs a 4-corner FD of `Σ W̄ S_Γ(R)`, with `S_Γ` from the
    /// production band fold (`build_periodic_band_matrices`) at each displaced
    /// geometry — the full chain (image sums + periodic CN/EEQ coefficient
    /// response) through the SAME screen the analytic channels use.
    #[test]
    fn periodic_raw_overlap_hessian_contract_matches_production_finite_difference() {
        use crate::periodic::Lattice;
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let cell =
            Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell");
        let molecule = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [1.43, 0.0, 1.11]),
                atom(1, [-1.43, 0.0, 1.11]),
            ],
            0,
        )
        .expect("molecule")
        .with_cell(cell.clone());
        let nat = molecule.len();
        let options = GeneratedScfOptions::default();

        let context =
            RawOverlapHessianContext::build(&parameters, &molecule, &options, 1.0e-3).unwrap();
        let nao = context.nao();

        let f = |i: usize| 0.25 + 0.07 * i as f64;
        let mut weight = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                weight[(i, j)] = f(i) * f(j) + if i == j { 0.4 } else { 0.0 };
            }
        }

        let analytic = context.contract(&weight).unwrap();

        // FD of the production folded raw overlap, cell preserved, basis
        // re-derived (periodic CN/EEQ dispatch) per displaced geometry.
        let mut value_opts = options.clone();
        value_opts.include_derivative_buffers = false;
        let cutoff = crate::integrals::periodic_band_cutoff(context.shells());
        let contract_at = |shifts: &[(usize, usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            for &(atom_index, axis, delta) in shifts {
                atoms[atom_index].position[axis] += delta;
            }
            let displaced = Molecule::new(atoms, 0)
                .expect("molecule")
                .with_cell(cell.clone());
            let bcn = qvszp_mctc_erf_coordination_numbers(&parameters, &displaced)
                .unwrap()
                .values;
            let h0 = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &displaced)
                .unwrap()
                .values;
            let ch = eeqbc2025_basis_charges(&parameters, &displaced).unwrap();
            let shells =
                build_shell_basis(&parameters, &displaced, &bcn, &h0, &ch, &value_opts).unwrap();
            let band = crate::integrals::build_periodic_band_matrices(
                &displaced,
                &cell,
                &shells,
                &[],
                &[],
                &value_opts,
                cutoff,
            )
            .unwrap();
            weight.trace_product(&band.raw_overlap).unwrap()
        };

        let h = 1.0e-3;
        let mut max_dev = 0.0_f64;
        for a in 0..3 * nat {
            for b in a..3 * nat {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let corner = |sa: f64, sb: f64| contract_at(&[(aa, ax, sa * h), (ba, bx, sb * h)]);
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                max_dev = max_dev.max((analytic[(a, b)] - fd).abs());
                assert!(
                    (analytic[(a, b)] - fd).abs() < 2.0e-3,
                    "periodic raw H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
        eprintln!("PERIODIC_RAW_D2S max dev = {max_dev:.3e}");
    }

    /// the periodic Γ Hessian band_second gate (SCALED channels): the image-aware scaled PP+PC+CC
    /// contract vs a 4-corner FD of `Σ W̄ S̃_Γ(R)` from the production band
    /// fold — the H0-metric sibling of the raw gate above.
    #[test]
    fn periodic_scaled_overlap_hessian_contract_matches_production_finite_difference() {
        use crate::periodic::Lattice;
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let cell =
            Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell");
        let molecule = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [1.43, 0.0, 1.11]),
                atom(1, [-1.43, 0.0, 1.11]),
            ],
            0,
        )
        .expect("molecule")
        .with_cell(cell.clone());
        let nat = molecule.len();
        let options = GeneratedScfOptions::default();

        let context =
            RawOverlapHessianContext::build(&parameters, &molecule, &options, 1.0e-3).unwrap();
        let nao = context.nao();

        let f = |i: usize| 0.3 + 0.05 * i as f64;
        let mut weight = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                weight[(i, j)] = f(i) * f(j) + if i == j { 0.3 } else { 0.0 };
            }
        }

        let analytic = context.contract_scaled(&weight, 1.0e-3).unwrap();

        let mut value_opts = options.clone();
        value_opts.include_derivative_buffers = false;
        let cutoff = crate::integrals::periodic_band_cutoff(context.shells());
        let contract_at = |shifts: &[(usize, usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            for &(atom_index, axis, delta) in shifts {
                atoms[atom_index].position[axis] += delta;
            }
            let displaced = Molecule::new(atoms, 0)
                .expect("molecule")
                .with_cell(cell.clone());
            let bcn = qvszp_mctc_erf_coordination_numbers(&parameters, &displaced)
                .unwrap()
                .values;
            let h0 = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &displaced)
                .unwrap()
                .values;
            let ch = eeqbc2025_basis_charges(&parameters, &displaced).unwrap();
            let shells =
                build_shell_basis(&parameters, &displaced, &bcn, &h0, &ch, &value_opts).unwrap();
            let band = crate::integrals::build_periodic_band_matrices(
                &displaced,
                &cell,
                &shells,
                &[],
                &[],
                &value_opts,
                cutoff,
            )
            .unwrap();
            weight.trace_product(&band.scaled_overlap).unwrap()
        };

        let h = 1.0e-3;
        let mut max_dev = 0.0_f64;
        for a in 0..3 * nat {
            for b in a..3 * nat {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let corner = |sa: f64, sb: f64| contract_at(&[(aa, ax, sa * h), (ba, bx, sb * h)]);
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                max_dev = max_dev.max((analytic[(a, b)] - fd).abs());
                assert!(
                    (analytic[(a, b)] - fd).abs() < 2.0e-3,
                    "periodic scaled H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
        eprintln!("PERIODIC_SCALED_D2S max dev = {max_dev:.3e}");
    }

    /// periodic Γ Hessian foundation gate: the PERIODIC Mulliken SHELL-population second
    /// derivatives — the driver every charge-order frozen Hessian term
    /// (γ2/γ3/γ4/τ3/first-order) and the spin term consume. They come out of
    /// the same `RawOverlapHessianContext::contract` as `d²S_Γ`, masked to a
    /// shell's AO rows, so this gate is what certifies those terms periodize
    /// for free: shell populations `Σ_{μ∈sh,ν} P_μν S_Γ,νμ` rebuilt through
    /// the PRODUCTION band fold at each displaced geometry vs the analytic
    /// masked contraction.
    #[test]
    fn periodic_mulliken_shell_population_second_derivatives_match_finite_differences() {
        use crate::periodic::Lattice;
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let cell =
            Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell");
        let molecule = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [1.43, 0.0, 1.11]),
                atom(1, [-1.43, 0.0, 1.11]),
            ],
            0,
        )
        .expect("molecule")
        .with_cell(cell.clone());
        let nat = molecule.len();
        let options = GeneratedScfOptions::default();

        let mut value_opts = options.clone();
        value_opts.include_derivative_buffers = false;
        let build_shells = |mol: &Molecule| {
            let bcn = qvszp_mctc_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let h0 = crate::coordination::gxtb_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let ch = eeqbc2025_basis_charges(&parameters, mol).unwrap();
            build_shell_basis(&parameters, mol, &bcn, &h0, &ch, &value_opts).unwrap()
        };
        let cutoff = crate::integrals::periodic_band_cutoff(&build_shells(&molecule));

        let context =
            RawOverlapHessianContext::build(&parameters, &molecule, &options, 1.0e-3).unwrap();
        let nao = context.nao();
        let ao_shell = context.ao_shell().to_vec();
        let nshell = ao_shell.iter().copied().max().map(|m| m + 1).unwrap_or(0);

        // Fixed synthetic frozen density.
        let f = |i: usize| 0.25 + 0.05 * i as f64;
        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                density[(i, j)] = f(i) * f(j) + if i == j { 0.6 } else { 0.0 };
            }
        }

        // Analytic: mask the density to each shell's AO rows and contract d²S_Γ.
        let analytic: Vec<Matrix> = (0..nshell)
            .map(|sh| {
                let mut mask = Matrix::zeros(nao, nao);
                for mu in 0..nao {
                    if ao_shell[mu] == sh {
                        for nu in 0..nao {
                            mask[(mu, nu)] = density[(mu, nu)];
                        }
                    }
                }
                context.contract(&mask).unwrap()
            })
            .collect();

        let populations_at = |shifts: &[(usize, usize, f64)]| -> Vec<f64> {
            let mut atoms = molecule.atoms().to_vec();
            for &(atom_index, axis, delta) in shifts {
                atoms[atom_index].position[axis] += delta;
            }
            let displaced = Molecule::new(atoms, 0)
                .expect("molecule")
                .with_cell(cell.clone());
            let shells = build_shells(&displaced);
            let band = crate::integrals::build_periodic_band_matrices(
                &displaced,
                &cell,
                &shells,
                &[],
                &[],
                &value_opts,
                cutoff,
            )
            .unwrap();
            crate::scf::mulliken_shell_populations(&density, &band.raw_overlap, &ao_shell, nshell)
                .unwrap()
        };

        let h = 1.0e-3;
        let mut max_dev = 0.0_f64;
        let mut max_ref = 0.0_f64;
        for a in 0..3 * nat {
            for b in a..3 * nat {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let corner =
                    |sa: f64, sb: f64| populations_at(&[(aa, ax, sa * h), (ba, bx, sb * h)]);
                let (pp, pm, mp, mm) = (
                    corner(1.0, 1.0),
                    corner(1.0, -1.0),
                    corner(-1.0, 1.0),
                    corner(-1.0, -1.0),
                );
                for sh in 0..nshell {
                    let fd = (pp[sh] - pm[sh] - mp[sh] + mm[sh]) / (4.0 * h * h);
                    max_dev = max_dev.max((analytic[sh][(a, b)] - fd).abs());
                    max_ref = max_ref.max(fd.abs());
                }
            }
        }
        eprintln!("PERIODIC_SHELL_POP_D2 max dev = {max_dev:.3e}, max |ref| = {max_ref:.3e}");
        assert!(
            max_ref > 1.0e-2,
            "periodic shell-population Hessian gate vacuous: {max_ref:.3e}"
        );
        assert!(
            max_dev < 2.0e-4,
            "periodic shell-population second derivatives vs FD: max dev = {max_dev:.3e}"
        );
    }

    #[test]
    fn mulliken_charge_second_derivative_matches_production_finite_difference() {
        // d²q_A/dR_a dR_b = −Σ_{μ∈A,ν} P_μν d²S_μν with S = the production raw
        // overlap (dynamic coefficients). Validate the masked-adjoint helpers
        // against a 4-corner FD of S(R) contracted with a fixed symmetric density
        // P; then check the folded single-contract primitive equals Σ_A v_A d²q_A.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.13, 1.41, 1.06]),
                atom(1, [-0.17, -1.4, 1.05]),
            ],
            0,
        )
        .expect("molecule");
        let nat = molecule.len();
        let options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let context =
            RawOverlapHessianContext::build(&parameters, &molecule, &options, step).unwrap();
        let nao = context.nao();
        let atom_of_ao = context.atom_of_ao().to_vec();

        // Fixed symmetric density stand-in (the identity holds for any P).
        let f = |i: usize| 0.2 + 0.05 * i as f64;
        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                density[(i, j)] = f(i) * f(j) + if i == j { 0.3 } else { 0.0 };
            }
        }

        let analytic = mulliken_atomic_charge_second_derivatives(&context, &density).unwrap();

        // Production raw overlap S(R) with dynamic coefficients at displaced R.
        let mut opts = options.clone();
        opts.need_hessian = true;
        let build = |mol: &Molecule| {
            // Production drives the q-vSZP basis with the MCTC-erf CN (the
            // default the raw-overlap Hessian context also uses), so the FD
            // reference must match it — NOT the logistic q-vSZP basis CN.
            let bcn = qvszp_mctc_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let h0 = crate::coordination::gxtb_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let ch = eeqbc2025_basis_charges(&parameters, mol).unwrap();
            build_shell_basis(&parameters, mol, &bcn, &h0, &ch, &opts).unwrap()
        };
        let s_at = |shifts: &[(usize, usize, f64)]| -> Matrix {
            let mut atoms = molecule.atoms().to_vec();
            for &(a, ax, d) in shifts {
                atoms[a].position[ax] += d;
            }
            assemble_raw_overlap(&build(&Molecule::new(atoms, 0).unwrap()), nao)
        };

        let h = 1.0e-3;
        for a in 0..3 * nat {
            for b in a..3 * nat {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let s_pp = s_at(&[(aa, ax, h), (ba, bx, h)]);
                let s_pm = s_at(&[(aa, ax, h), (ba, bx, -h)]);
                let s_mp = s_at(&[(aa, ax, -h), (ba, bx, h)]);
                let s_mm = s_at(&[(aa, ax, -h), (ba, bx, -h)]);
                for target in 0..nat {
                    let mut pop = 0.0;
                    for mu in 0..nao {
                        if atom_of_ao[mu] == target {
                            for nu in 0..nao {
                                let d2s = (s_pp[(mu, nu)] - s_pm[(mu, nu)] - s_mp[(mu, nu)]
                                    + s_mm[(mu, nu)])
                                    / (4.0 * h * h);
                                pop += density[(mu, nu)] * d2s;
                            }
                        }
                    }
                    let fd = -pop;
                    assert!(
                        (analytic[target][(a, b)] - fd).abs() < 2.0e-3,
                        "d2q[{target}] H[{a}][{b}] = {} vs fd {fd}",
                        analytic[target][(a, b)]
                    );
                }
            }
        }

        // Folded single-contract primitive == Σ_A v_A d²q_A.
        let v: Vec<f64> = (0..nat).map(|a| 0.5 + 0.3 * a as f64).collect();
        let folded = atomic_charge_adjoint_overlap_hessian(&context, &density, &v).unwrap();
        for a in 0..3 * nat {
            for b in 0..3 * nat {
                let sum: f64 = (0..nat).map(|t| v[t] * analytic[t][(a, b)]).sum();
                assert!(
                    (folded[(a, b)] - sum).abs() < 1.0e-9,
                    "folded[{a}][{b}] = {} vs Σ v·d²q {sum}",
                    folded[(a, b)]
                );
            }
        }
    }

    fn assemble_scaled_overlap(shells: &[ShellBasis], nao: usize) -> Matrix {
        let mut s = Matrix::zeros(nao, nao);
        for left_index in 0..shells.len() {
            for right_index in left_index..shells.len() {
                let block = crate::integrals::scaled_spherical_block(
                    &shells[left_index],
                    &shells[right_index],
                    DiatomicChannelScales::default(),
                )
                .unwrap();
                let left = &shells[left_index];
                let right = &shells[right_index];
                for p in 0..left.ao_count {
                    for q in 0..right.ao_count {
                        let (mu, nu) = (left.ao_offset + p, right.ao_offset + q);
                        s[(mu, nu)] = block[(p, q)];
                        s[(nu, mu)] = block[(p, q)];
                    }
                }
            }
        }
        s
    }

    /// DECISIVE gate for the FULLY-ANALYTIC scaled-PP channel (the last FD
    /// conversion): the gauge-free projector assembly vs the pre-conversion
    /// row-FD reference, on (a) a bent generic-frame molecule and (b) a
    /// d-element case with one bond EXACTLY axis-parallel (the production
    /// transform's gauge singularity — the projector form is smooth there).
    #[test]
    fn overlap_scaled_pp_analytic_matches_fd_reference() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let cases = [
            (
                "water (bent, generic frames)",
                Molecule::new(
                    vec![
                        atom(8, [0.0, 0.0, 0.0]),
                        atom(1, [0.12, 1.43, 1.02]),
                        atom(1, [-0.2, -1.38, 1.1]),
                    ],
                    0,
                )
                .expect("water"),
            ),
            (
                "TiH2 (axis-parallel bond + d shells)",
                Molecule::new(
                    vec![
                        atom(22, [0.0, 0.0, 0.0]),
                        atom(1, [0.0, 0.0, 3.2]),
                        atom(1, [2.9, 1.1, -0.7]),
                    ],
                    0,
                )
                .expect("TiH2"),
            ),
        ];
        for (label, molecule) in cases {
            let options = GeneratedScfOptions::default();
            let context = RawOverlapHessianContext::build(&parameters, &molecule, &options, 1.0e-3)
                .expect("context");
            let shells = context.shells();
            let nao = context.nao();
            let nat = molecule.len();
            let f = |i: usize| 0.3 + 0.07 * i as f64;
            let mut weight = Matrix::zeros(nao, nao);
            for i in 0..nao {
                for j in 0..nao {
                    weight[(i, j)] = f(i) * f(j) + if i == j { 0.35 } else { 0.0 };
                }
            }
            let analytic =
                overlap_scaled_pp_second_derivative_contract(shells, nat, &weight, 1.0e-4)
                    .expect("analytic scaled PP");
            let reference =
                overlap_scaled_pp_second_derivative_contract_fd(shells, nat, &weight, 1.0e-4)
                    .expect("FD scaled PP");
            let mut worst = 0.0_f64;
            for a in 0..3 * nat {
                for b in 0..3 * nat {
                    worst = worst.max((analytic[(a, b)] - reference[(a, b)]).abs());
                }
            }
            eprintln!("scaled-PP analytic vs row-FD reference ({label}): {worst:.3e}");
            assert!(worst < 5.0e-6, "scaled-PP mismatch ({label}): {worst:.3e}");
        }
    }

    #[test]
    fn overlap_scaled_second_derivative_matches_production_finite_difference() {
        // The decisive scaled/H0 test: the analytic PP+PC+CC scaled contract vs a
        // 4-corner FD of the FULL production SCALED overlap S̃(R) — centers move
        // AND the dynamic H0 coefficients rebuilt at each geometry. Water is bent
        // and non-axis-aligned so the diatomic frame is generic.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.12, 1.43, 1.02]),
                atom(1, [-0.2, -1.38, 1.1]),
            ],
            0,
        )
        .expect("molecule");
        let nat = molecule.len();
        let options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let context =
            RawOverlapHessianContext::build(&parameters, &molecule, &options, step).unwrap();
        let nao = context.nao();

        let f = |i: usize| 0.25 + 0.08 * i as f64;
        let mut weight = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                weight[(i, j)] = f(i) * f(j) + if i == j { 0.4 } else { 0.0 };
            }
        }

        let pp_step = 1.0e-4;
        let analytic = context.contract_scaled(&weight, pp_step).unwrap();

        let mut opts = options.clone();
        opts.need_hessian = true;
        let build = |mol: &Molecule| {
            // Production drives the q-vSZP basis with the MCTC-erf CN (the
            // default the raw-overlap Hessian context also uses), so the FD
            // reference must match it — NOT the logistic q-vSZP basis CN.
            let bcn = qvszp_mctc_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let h0 = crate::coordination::gxtb_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let ch = eeqbc2025_basis_charges(&parameters, mol).unwrap();
            build_shell_basis(&parameters, mol, &bcn, &h0, &ch, &opts).unwrap()
        };
        let contract_at = |shifts: &[(usize, usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            for &(a, ax, d) in shifts {
                atoms[a].position[ax] += d;
            }
            let s = assemble_scaled_overlap(&build(&Molecule::new(atoms, 0).unwrap()), nao);
            weight.trace_product(&s).unwrap()
        };

        let h = 1.0e-3;
        for a in 0..3 * nat {
            for b in a..3 * nat {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let corner = |sa: f64, sb: f64| contract_at(&[(aa, ax, sa * h), (ba, bx, sb * h)]);
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 3.0e-3,
                    "scaled H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
                assert!((analytic[(a, b)] - analytic[(b, a)]).abs() < 1.0e-8);
            }
        }
    }
}
