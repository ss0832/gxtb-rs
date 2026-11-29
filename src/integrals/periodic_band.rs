// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Γ-point periodic band matrices (periodic/THEORY.md §6): the image-folded
//! raw overlap `S_Γ = Σ_T S(T)`, diatomic-scaled overlap `S̃_Γ`, and EHT
//! Hamiltonian `H0_Γ = Σ_T H0(T)`.
//!
//! The molecular per-pair kernels are reused verbatim: an image block
//! `⟨μ,0|ν,T⟩` is the molecular shell-pair block with the RIGHT shell's
//! center shifted by the lattice translation `T`
//! ([`raw_spherical_block`]/[`scaled_spherical_block`] read geometry only
//! through `ShellBasis::center`). The EHT rule extends per image:
//!
//! ```text
//!   H0_μν(T) = prefactor(shell pair, |r_lr − T|) · S̃_μν(T)   ((μ,ν,T) ≠ (μ,μ,0))
//!   H0_μμ(0) = level_μ  (CN-shifted shell level)
//! ```
//!
//! so H0 folds in the SAME image loop as the overlap — including the
//! same-shell image blocks (`l==r`, `T≠0`), whose diagonal entries add the
//! Born–von-Kármán self-image band coupling. Folding preserves symmetry
//! exactly: `Σ_T M_rl(T) = (Σ_T M_lr(T))ᵀ` because `M_rl(T) = M_lr(−T)ᵀ`
//! block-wise and the image set is ±T symmetric.
//!
//! With derivative buffers on, the builder also folds the 3·nat TOTAL
//! geometry derivatives (direct center motion + q-vSZP basis response) of
//! all three matrices, including the full dH0_Γ product rule (PBC Phase 7).

use super::derivative_sink::{DerivativeFamily, DerivativeSink, MaterializeSink};
use super::*;
use crate::formula::h0::{
    eht_prefactor, hamiltonian_pair_scale, shell_polynomial, shell_polynomial_deriv_r,
    wolfsberg_pair,
};

/// The FLOOR (bohr) of the overlap/H0 image cutoff. Same-atom self-images are
/// not overlap-screened (see [`band_pair_image_included`]), so this floor is
/// what keeps their set — and the values of every cell whose basis is compact
/// enough — exactly what it was before the cutoff became adaptive.
pub(crate) const PERIODIC_OVERLAP_CUTOFF: f64 = 40.0;

/// The radius (bohr) beyond which NO shell pair of `shells` passes the
/// overlap screen [`crate::integrals::aes_build::shell_pair_overlap_negligible`]
/// at [`crate::integrals::aes_build::AES_SCREEN_LN_TOL`], plus a 1-bohr
/// margin. The screen bounds a pair by `exp(−μ r²)`, `μ = ab/(a+b)` from the
/// smallest exponent of each shell; `μ` is smallest for the two most diffuse
/// shells, `μ_min = a_min/2`, so every pair is screened beyond
/// `sqrt(−ln_tol/μ_min)`.
///
/// An image cutoff at or beyond this radius never cuts a pair the screen
/// would keep: the inclusion of every screened pair is then decided by the
/// screen alone, whose threshold moves the value by at most the tolerance
/// (1e-16) when a pair crosses it — where a fixed cutoff inside the screen
/// radius made the PES jump (the q-vSZP Na 3s/3p exponent 0.026 puts this
/// radius at ~53 bohr; H at 33.6, O at 28.9). 0 for a basis without a valid
/// exponent, which leaves the caller's floor in charge.
pub(crate) fn overlap_screen_radius(shells: &[ShellBasis]) -> f64 {
    let smallest = shells
        .iter()
        .flat_map(|shell| shell.exponents.iter().copied())
        .filter(|exponent| exponent.is_finite() && *exponent > 0.0)
        .fold(f64::INFINITY, f64::min);
    if !smallest.is_finite() {
        return 0.0;
    }
    (-crate::integrals::aes_build::AES_SCREEN_LN_TOL / (0.5 * smallest)).sqrt() + 1.0
}

/// Production band-matrix image cutoff (bohr) for the basis `shells`: the
/// overlap-screen radius of the basis ([`overlap_screen_radius`]) with
/// [`PERIODIC_OVERLAP_CUTOFF`] as its floor. `GXTB_BAND_CUTOFF` overrides for
/// convergence sweeps. Every band builder — value, force, stress, Hessian,
/// the Jet kind and the NN adjoint — calls THIS with the SCF's shells, so the
/// image set is one set across derivative orders.
pub(crate) fn periodic_band_cutoff(shells: &[ShellBasis]) -> f64 {
    crate::diagnostics::env_parse_or(
        "GXTB_BAND_CUTOFF",
        PERIODIC_OVERLAP_CUTOFF.max(overlap_screen_radius(shells)),
    )
}

/// The ONE pair-image inclusion rule of the folded band matrices (the single-convention ownership work
/// single-convention owner): the home block is ALWAYS included (exact
/// molecular limit); a non-home image is skipped when it lies beyond the
/// Gaussian-decay `cutoff`, or when its contracted shell-pair overlap is
/// already negligible — the overlap screen applies to DIFFERENT-atom pairs
/// only, because the same-atom self-image BvK diagonal coupling is not
/// overlap-screenable. (The 1e-16 screen tolerance keeps the EHT-prefactor
/// amplification of the H0 tail below ~1e-12.) Every folded-band value,
/// force, strain, and Hessian builder must route through this rule so the
/// fold stays convention-identical across derivative orders.
#[inline]
pub(crate) fn band_pair_image_included(
    left: &ShellBasis,
    right: &ShellBasis,
    is_home: bool,
    distance: f64,
    distance2: f64,
    cutoff: f64,
) -> bool {
    if is_home {
        return true;
    }
    if distance > cutoff {
        return false;
    }
    !(left.atom_index != right.atom_index
        && crate::integrals::aes_build::shell_pair_overlap_negligible(
            left,
            right,
            distance2,
            crate::integrals::aes_build::AES_SCREEN_LN_TOL,
        ))
}

pub(crate) struct PeriodicBandMatrices {
    /// `S_Γ` (raw basis; WITHOUT the diagonal shift — the caller applies it
    /// exactly like the molecular path).
    pub raw_overlap: Matrix,
    /// `S̃_Γ` (diatomic-frame-scaled basis).
    pub scaled_overlap: Matrix,
    /// `H0_Γ` (EHT Hamiltonian folded over images).
    pub h0: Matrix,
    /// 3·nat TOTAL geometry derivatives of the folded matrices (direct
    /// center motion + the q-vSZP basis response), empty unless
    /// `include_derivative_buffers` (PBC Phase 7). The Γ-BvK energy is an
    /// algebraic function of the folded matrices, so folding the derivative
    /// buffers periodizes every downstream consumer unchanged. `dH0_Γ`
    /// carries the full product rule (prefactor distance channel, the
    /// CN-level chain of BOTH the prefactor and the home diagonal, and
    /// `prefactor·dS̃(T)`), so the assembly can use the generic
    /// `tr(P·dM)` route instead of the molecular EHT distance machinery.
    pub raw_overlap_derivatives: Vec<Matrix>,
    pub scaled_overlap_derivatives: Vec<Matrix>,
    pub h0_derivatives: Vec<Matrix>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_periodic_band_matrices(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shells: &[ShellBasis],
    // General g-xTB erf CN derivatives — the H0 shell-level chain.
    coordination_derivatives: &[Vec<[f64; 3]>],
    // q-vSZP basis CN derivatives — the coefficient-response chain.
    qvszp_basis_coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
    cutoff: f64,
) -> Result<PeriodicBandMatrices> {
    // The materialized form (design §12 (response caching and streaming (iv))): the builder writes through a
    // `MaterializeSink`, which reproduces the former in-builder scatter `+=`
    // for `+=`, so this entry is bit-identical to what it was before the
    // sink existed. Callers that only need the contractions use
    // `build_periodic_band_matrices_into` with a `ContractSink` instead.
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    let ncomp = if options.include_derivative_buffers {
        3 * molecule.len()
    } else {
        0
    };
    let mut sink = MaterializeSink::new();
    if ncomp > 0 {
        sink.reserve(DerivativeFamily::RawOverlap, nao, nao, ncomp)?;
        sink.reserve(DerivativeFamily::ScaledOverlap, nao, nao, ncomp)?;
        sink.reserve(DerivativeFamily::H0, nao, nao, ncomp)?;
    }
    let (raw_overlap, scaled_overlap, h0) = build_periodic_band_matrices_into(
        molecule,
        cell,
        shells,
        coordination_derivatives,
        qvszp_basis_coordination_derivatives,
        options,
        cutoff,
        &mut sink,
    )?;
    Ok(PeriodicBandMatrices {
        raw_overlap,
        scaled_overlap,
        h0,
        raw_overlap_derivatives: sink.take(DerivativeFamily::RawOverlap),
        scaled_overlap_derivatives: sink.take(DerivativeFamily::ScaledOverlap),
        h0_derivatives: sink.take(DerivativeFamily::H0),
    })
}

/// [`build_periodic_band_matrices`] with the derivative families delivered to
/// `sink` block by block instead of being materialized (design §12 (response caching and streaming (iv))).
///
/// Returns `(S_Γ, S̃_Γ, H0_Γ)`. The derivative blocks are emitted only when
/// `options.include_derivative_buffers` is set, in pair order, as the sparse
/// `(component, block)` lists each shell pair produces; a
/// `MaterializeSink` turns them back into the former `3N` matrices and a
/// `ContractSink` into `Σ A·∂M` scalars. See `derivative_sink` for what the
/// two destinations share (every element bit-for-bit) and where they differ
/// (the summation order of the trace).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_periodic_band_matrices_into(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shells: &[ShellBasis],
    coordination_derivatives: &[Vec<[f64; 3]>],
    qvszp_basis_coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
    cutoff: f64,
    sink: &mut dyn DerivativeSink,
) -> Result<(Matrix, Matrix, Matrix)> {
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    let nat = molecule.len();
    let include_derivatives = options.include_derivative_buffers;
    let ncomp = if include_derivatives { 3 * nat } else { 0 };
    let images = crate::periodic::lattice_translations_iter(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;
    // dlevel_s/dR_c (CN chain of the shell levels), [shell][3·nat].
    let shell_level_derivatives = if include_derivatives {
        build_shell_level_derivatives(nat, shells, coordination_derivatives)
    } else {
        Vec::new()
    };

    let mut raw_overlap = Matrix::zeros(nao, nao);
    let mut scaled_overlap = Matrix::zeros(nao, nao);
    let mut h0 = Matrix::zeros(nao, nao);

    // Folded per-pair blocks, merged IN PAIR ORDER (deterministic; mirrors
    // the molecular overlap driver's convention).
    struct FoldedPair {
        left_index: usize,
        right_index: usize,
        raw: Matrix,
        scaled: Matrix,
        h0: Matrix,
        raw_derivative_blocks: Vec<(usize, Matrix)>,
        scaled_derivative_blocks: Vec<(usize, Matrix)>,
        h0_derivative_blocks: Vec<(usize, Matrix)>,
    }
    // DIAG_BAND_DERIV_ENTRY="row,col,comp": dump every image/channel
    // contribution the H0 derivative buffer accumulates into that global
    // entry (diagnostic for the P2-remainder-3 image-assignment hunt).
    let diag_entry: Option<(usize, usize, usize)> =
        crate::diagnostics::env_value("DIAG_BAND_DERIV_ENTRY").and_then(|spec| {
            let parts: Vec<usize> = spec
                .split(',')
                .filter_map(|p| p.trim().parse().ok())
                .collect();
            (parts.len() == 3).then(|| (parts[0], parts[1], parts[2]))
        });
    // Test-only A/B switch, read once on the caller thread (the `compute`
    // closure runs on rayon workers).
    #[cfg(test)]
    let separate = FORCE_SEPARATE_OVERLAP_PASSES.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let separate = false;
    let compute = |left_index: usize, right_index: usize| -> Result<FoldedPair> {
        let left = &shells[left_index];
        let right = &shells[right_index];
        let a = left.h0_shell;
        let b = right.h0_shell;
        let rcov = a.covalent_radius + b.covalent_radius;
        let pair_scale = hamiltonian_pair_scale(a, b);
        let wolfsberg = wolfsberg_pair(a, b);
        let same_shell = left_index == right_index;
        let different_atoms = left.atom_index != right.atom_index;

        let mut raw = Matrix::zeros(left.ao_count, right.ao_count);
        let mut scaled = Matrix::zeros(left.ao_count, right.ao_count);
        let mut h0_block = Matrix::zeros(left.ao_count, right.ao_count);
        let mut raw_deriv = vec![Matrix::zeros(left.ao_count, right.ao_count); ncomp];
        let mut scaled_deriv = vec![Matrix::zeros(left.ao_count, right.ao_count); ncomp];
        let mut h0_deriv = vec![Matrix::zeros(left.ao_count, right.ao_count); ncomp];
        let mut shifted = right.clone();
        // Attribution only (RUST_GXTB_PROFILE): the image loop's three phases,
        // folded into one profiler update per pair.
        let timing = crate::profiler::profile_enabled();
        let mut phase = [std::time::Duration::ZERO; 3];
        let mut timed_images = 0u64;
        let clock = || timing.then(std::time::Instant::now);
        for image in images.clone() {
            let t = image.translation;
            let delta = [
                left.center[0] - right.center[0] - t[0],
                left.center[1] - right.center[1] - t[1],
                left.center[2] - right.center[2] - t[2],
            ];
            let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
            let distance = distance2.sqrt();
            // The home block is ALWAYS included (the molecular limit must be
            // exact); non-home images beyond the Gaussian-decay cutoff, or
            // whose overlap is already negligible (contracted d/f shells at
            // range), are skipped. The overlap screen uses a 1e-16 tolerance
            // so the EHT-prefactor amplification of the H0 tail stays below
            // ~1e-12 (poly ≈ 1e4 · 1e-16). Same-atom self-image blocks are
            // kept (their BvK diagonal coupling is not overlap-screenable).
            if !band_pair_image_included(left, right, image.is_home(), distance, distance2, cutoff)
            {
                continue;
            }
            shifted.center = [
                right.center[0] + t[0],
                right.center[1] + t[1],
                right.center[2] + t[2],
            ];
            timed_images += 1;
            let started = clock();
            // One tabulated pass per family serves the value, the derivatives
            // and the response blocks (the test-only `separate` switch restores
            // the legacy passes). Responses ride the derivative buffers like
            // the legacy path (values always run).
            let raw_family = raw_overlap_family(
                left,
                &shifted,
                options,
                include_derivatives && different_atoms,
                include_derivatives,
                separate,
            )?;
            let scaled_family = scaled_overlap_family(
                left,
                &shifted,
                options.diatomic_scales,
                options,
                include_derivatives && different_atoms,
                include_derivatives,
                separate,
            )?;
            let raw_block = raw_family.value;
            let scaled_block = scaled_family.value;
            if let Some(started) = started {
                phase[0] += started.elapsed();
            }

            let polynomial_a = shell_polynomial(a.shpoly_element, a.shpoly_shell, distance, rcov);
            let polynomial_b = shell_polynomial(b.shpoly_element, b.shpoly_shell, distance, rcov);
            let prefactor =
                eht_prefactor(a.level, b.level, wolfsberg, polynomial_a, polynomial_b) * pair_scale;

            let home_same_shell = same_shell && image.is_home();
            for row in 0..left.ao_count {
                for col in 0..right.ao_count {
                    raw[(row, col)] += raw_block[(row, col)];
                    scaled[(row, col)] += scaled_block[(row, col)];
                    if home_same_shell && row == col {
                        // Molecular diagonal rule: the CN-shifted shell level.
                        h0_block[(row, col)] += a.level;
                    } else {
                        h0_block[(row, col)] += prefactor * scaled_block[(row, col)];
                    }
                }
            }

            if !include_derivatives {
                continue;
            }
            // Direct center-motion part: only when the pair spans two atoms
            // (same-atom image pairs move rigidly with their atom — the
            // derivative is EXACTLY zero even at T ≠ 0).
            let started = clock();
            let d_raw_block = raw_family.derivs;
            let d_scaled_block = scaled_family.derivs;
            // q-vSZP coefficient-response part (dense over components).
            let raw_responses = raw_family.responses;
            let scaled_responses = scaled_family.responses;
            let started = match started {
                Some(started) => {
                    phase[1] += started.elapsed();
                    clock()
                }
                None => None,
            };
            // Prefactor channels: distance (geometric) + shell levels (CN).
            let dpoly_a_dr =
                shell_polynomial_deriv_r(a.shpoly_element, a.shpoly_shell, distance, rcov);
            let dpoly_b_dr =
                shell_polynomial_deriv_r(b.shpoly_element, b.shpoly_shell, distance, rcov);
            let level_average = 0.5 * (a.level + b.level);
            let dprefactor_dr = wolfsberg
                * level_average
                * (dpoly_a_dr * polynomial_b + polynomial_a * dpoly_b_dr)
                * pair_scale;
            let dprefactor_dlevel = 0.5 * wolfsberg * polynomial_a * polynomial_b * pair_scale;

            for component in 0..ncomp {
                let moved_atom = component / 3;
                let axis = component % 3;
                // dS̃(T) for this image and component: direct ± + response.
                let mut scaled_image = Matrix::zeros(left.ao_count, right.ao_count);
                let mut raw_image = Matrix::zeros(left.ao_count, right.ao_count);
                if different_atoms
                    && (moved_atom == left.atom_index || moved_atom == right.atom_index)
                {
                    let sign = if moved_atom == left.atom_index {
                        1.0
                    } else {
                        -1.0
                    };
                    if let Some(d_block) = &d_raw_block {
                        raw_image.add_scaled_assign(&d_block[axis], sign)?;
                    }
                    if let Some(d_block) = &d_scaled_block {
                        scaled_image.add_scaled_assign(&d_block[axis], sign)?;
                    }
                }
                accumulate_pair_response(
                    &mut raw_image,
                    &raw_responses,
                    left,
                    &shifted,
                    moved_atom,
                    axis,
                    qvszp_basis_coordination_derivatives,
                    options,
                )?;
                accumulate_pair_response(
                    &mut scaled_image,
                    &scaled_responses,
                    left,
                    &shifted,
                    moved_atom,
                    axis,
                    qvszp_basis_coordination_derivatives,
                    options,
                )?;

                // Prefactor derivative for this component: geometric channel
                // (pair atoms only; d distance/dR_left = delta/distance) +
                // the CN-level chain (all components).
                // Layout: shell_level_derivatives[component][shell].
                let mut dprefactor = dprefactor_dlevel
                    * (shell_level_derivatives[component][left_index]
                        + shell_level_derivatives[component][right_index]);
                if different_atoms
                    && distance > 1.0e-12
                    && (moved_atom == left.atom_index || moved_atom == right.atom_index)
                {
                    let sign = if moved_atom == left.atom_index {
                        1.0
                    } else {
                        -1.0
                    };
                    dprefactor += dprefactor_dr * sign * delta[axis] / distance;
                }

                for row in 0..left.ao_count {
                    for col in 0..right.ao_count {
                        raw_deriv[component][(row, col)] += raw_image[(row, col)];
                        scaled_deriv[component][(row, col)] += scaled_image[(row, col)];
                        if home_same_shell && row == col {
                            // Diagonal rule: d level/dR (CN chain).
                            h0_deriv[component][(row, col)] +=
                                shell_level_derivatives[component][left_index];
                        } else {
                            h0_deriv[component][(row, col)] += dprefactor
                                * scaled_block[(row, col)]
                                + prefactor * scaled_image[(row, col)];
                        }
                        if let Some((diag_row, diag_col, diag_comp)) = diag_entry
                            && component == diag_comp
                            && left.ao_offset + row == diag_row
                            && right.ao_offset + col == diag_col
                        {
                            eprintln!(
                                "BANDDIAG pair ({left_index},{right_index}) image \
                                 {:?} d {distance:.4}: diagrule={} dpref*S={:.6e} \
                                 pref*dS={:.6e} (dpref={dprefactor:.6e} \
                                 S={:.6e} dS_img={:.6e})",
                                image.n,
                                home_same_shell && row == col,
                                dprefactor * scaled_block[(row, col)],
                                prefactor * scaled_image[(row, col)],
                                scaled_block[(row, col)],
                                scaled_image[(row, col)],
                            );
                        }
                    }
                }
            }
            if let Some(started) = started {
                phase[2] += started.elapsed();
            }
        }
        if timing {
            crate::profiler::record_batch("band.values", timed_images, phase[0]);
            crate::profiler::record_batch("band.deriv_integrals", timed_images, phase[1]);
            crate::profiler::record_batch("band.deriv_scatter", timed_images, phase[2]);
        }
        let sparse = |blocks: Vec<Matrix>| -> Vec<(usize, Matrix)> {
            blocks
                .into_iter()
                .enumerate()
                .filter(|(_, block)| block.max_abs() > 0.0)
                .collect()
        };
        Ok(FoldedPair {
            left_index,
            right_index,
            raw,
            scaled,
            h0: h0_block,
            raw_derivative_blocks: sparse(raw_deriv),
            scaled_derivative_blocks: sparse(scaled_deriv),
            h0_derivative_blocks: sparse(h0_deriv),
        })
    };

    {
        use rayon::prelude::*;
        let pairs: Vec<(usize, usize)> = (0..shells.len())
            .flat_map(|left| (left..shells.len()).map(move |right| (left, right)))
            .collect();
        for chunk in pairs.chunks(64) {
            let contributions = chunk
                .par_iter()
                .map(|&(left_index, right_index)| compute(left_index, right_index))
                .collect::<Result<Vec<_>>>()?;
            for contribution in contributions {
                let left = &shells[contribution.left_index];
                let right = &shells[contribution.right_index];
                for row in 0..left.ao_count {
                    for col in 0..right.ao_count {
                        let i = left.ao_offset + row;
                        let j = right.ao_offset + col;
                        raw_overlap[(i, j)] = contribution.raw[(row, col)];
                        raw_overlap[(j, i)] = contribution.raw[(row, col)];
                        scaled_overlap[(i, j)] = contribution.scaled[(row, col)];
                        scaled_overlap[(j, i)] = contribution.scaled[(row, col)];
                        h0[(i, j)] = contribution.h0[(row, col)];
                        h0[(j, i)] = contribution.h0[(row, col)];
                    }
                }
                let mirror = left.ao_offset != right.ao_offset;
                for (component, block) in &contribution.raw_derivative_blocks {
                    sink.add_block(
                        DerivativeFamily::RawOverlap,
                        *component,
                        left.ao_offset,
                        right.ao_offset,
                        block,
                        mirror,
                    );
                }
                for (component, block) in &contribution.scaled_derivative_blocks {
                    sink.add_block(
                        DerivativeFamily::ScaledOverlap,
                        *component,
                        left.ao_offset,
                        right.ao_offset,
                        block,
                        mirror,
                    );
                }
                for (component, block) in &contribution.h0_derivative_blocks {
                    sink.add_block(
                        DerivativeFamily::H0,
                        *component,
                        left.ao_offset,
                        right.ao_offset,
                        block,
                        mirror,
                    );
                }
            }
        }
    }

    Ok((raw_overlap, scaled_overlap, h0))
}

/// DIRECT (frozen-CN, frozen q-vSZP-basis) virial of the Γ-BvK BAND sector: the
/// Hellmann–Feynman band energy `tr(P·H0_Γ)` and the overlap-orthogonality
/// Pulay term `−tr(W·S_Γ)` (`W` = energy-weighted density), strained through the
/// AO-pair displacement only. Every two-center block `M(δ)` (`δ = r_left −
/// r_right − T`) strains as `∂M/∂ε_αβ = (∂M/∂δ_α) δ_β`, and
/// `raw/scaled_spherical_block_derivs_wrt_a` ARE `∂M/∂δ` — the same block
/// derivatives the Cartesian forces use, so this is force-consistent by
/// construction. Per image block:
///
/// ```text
///   dH0/dε_αβ = (dprefactor/dr)(δ_α δ_β/|δ|) S̃ + prefactor (∂S̃/∂δ_α) δ_β
///   dS/dε_αβ  = (∂S/∂δ_α) δ_β
///   W_αβ = Σ_{pairs l≤r, T} f · Σ_{μν∈block}[ P_μν dH0/dε_αβ − W_μν dS/dε_αβ ]
/// ```
///
/// with `f = 1` for a diagonal shell pair and `2` for an off-diagonal one (the
/// fold mirrors each `(l,r)` block into `(r,l)`; `P`,`W` symmetric). Same-atom
/// NON-home image pairs are INCLUDED: unlike the force (a same-atom pair moves
/// rigidly ⇒ zero direct derivative), the strain sees `δ = −T ≠ 0`, so the BvK
/// self-image band coupling contributes (the `s⊗s`-even-in-`T` effect of every
/// virial). The home diagonal (`δ = 0`) is skipped; the CN-level and q-vSZP
/// coefficient chains are EXCLUDED (this is the direct virial — those reuse
/// `dCN/dε` in a later increment). Caller forms `σ = W/V`.
// Wired into the calculator-level stress assembly in a later increment; for now
// only the FD gate exercises it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_band_stress_direct(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shells: &[ShellBasis],
    options: &GeneratedScfOptions,
    cutoff: f64,
    density: &Matrix,
    weighted_density: &Matrix,
) -> Result<[[f64; 3]; 3]> {
    let images = crate::periodic::lattice_translations_iter(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;
    use rayon::prelude::*;
    let partials = (0..shells.len())
        .into_par_iter()
        .map(|left_index| -> Result<[[f64; 3]; 3]> {
            let mut local = [[0.0f64; 3]; 3];
            let left = &shells[left_index];
            for right_index in left_index..shells.len() {
                let right = &shells[right_index];
                let a = left.h0_shell;
                let b = right.h0_shell;
                let rcov = a.covalent_radius + b.covalent_radius;
                let pair_scale = hamiltonian_pair_scale(a, b);
                let wolfsberg = wolfsberg_pair(a, b);
                let pair_factor = if left_index == right_index { 1.0 } else { 2.0 };
                let mut shifted = right.clone();
                for image in images.clone() {
                    let t = image.translation;
                    let delta = [
                        left.center[0] - right.center[0] - t[0],
                        left.center[1] - right.center[1] - t[1],
                        left.center[2] - right.center[2] - t[2],
                    ];
                    let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
                    let distance = distance2.sqrt();
                    // Home block (δ = 0) is strain-inert; skip it and anything past
                    // the SAME screen the band fold uses.
                    if distance <= 1.0e-12 {
                        continue;
                    }
                    if !band_pair_image_included(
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
                    let scaled_block =
                        scaled_spherical_block(left, &shifted, options.diatomic_scales)?;
                    let (_, d_raw_block) = raw_spherical_block_derivs_wrt_a(left, &shifted)?;
                    let (_, d_scaled_block) = scaled_spherical_block_derivs_wrt_a(
                        left,
                        &shifted,
                        options.diatomic_scales,
                    )?;

                    let polynomial_a =
                        shell_polynomial(a.shpoly_element, a.shpoly_shell, distance, rcov);
                    let polynomial_b =
                        shell_polynomial(b.shpoly_element, b.shpoly_shell, distance, rcov);
                    let prefactor =
                        eht_prefactor(a.level, b.level, wolfsberg, polynomial_a, polynomial_b)
                            * pair_scale;
                    let dpoly_a_dr =
                        shell_polynomial_deriv_r(a.shpoly_element, a.shpoly_shell, distance, rcov);
                    let dpoly_b_dr =
                        shell_polynomial_deriv_r(b.shpoly_element, b.shpoly_shell, distance, rcov);
                    let level_average = 0.5 * (a.level + b.level);
                    let dprefactor_dr = wolfsberg
                        * level_average
                        * (dpoly_a_dr * polynomial_b + polynomial_a * dpoly_b_dr)
                        * pair_scale;

                    for alpha in 0..3 {
                        for beta in 0..3 {
                            let pref_strain = dprefactor_dr * delta[alpha] * delta[beta] / distance;
                            let mut acc = 0.0;
                            for row in 0..left.ao_count {
                                let i = left.ao_offset + row;
                                for col in 0..right.ao_count {
                                    let j = right.ao_offset + col;
                                    let dscaled = d_scaled_block[alpha][(row, col)] * delta[beta];
                                    let dh0 = pref_strain * scaled_block[(row, col)]
                                        + prefactor * dscaled;
                                    let dsraw = d_raw_block[alpha][(row, col)] * delta[beta];
                                    acc += density[(i, j)] * dh0 - weighted_density[(i, j)] * dsraw;
                                }
                            }
                            local[alpha][beta] += pair_factor * acc;
                        }
                    }
                }
            }
            Ok(local)
        })
        .collect::<Result<Vec<[[f64; 3]; 3]>>>()?;
    // ORDERED, not `try_reduce`: `f64` addition is not associative, so the
    // grouping of this sum is part of its value, and a work-stealing
    // reduction groups by thread count and load. Collecting in item order
    // and summing serially makes the result depend only on the item
    // enumeration. The serial tail is one add per item; the cost of this
    // function is the integral work inside the map.
    let virial = {
        let mut total = [[0.0f64; 3]; 3];
        for partial in &partials {
            for i in 0..3 {
                for j in 0..3 {
                    total[i][j] += partial[i][j];
                }
            }
        }
        total
    };
    Ok(virial)
}

/// `CN`-LEVEL chain of the Γ-BvK band stress — the CN sibling of the direct band
/// virial [`periodic_band_stress_direct`]. The EHT shell level `level_s` shifts
/// with its atom's coordination (`dlevel_s/dCN = shell_level_derivative_factor`),
/// and `H0_Γ` depends on it through the home diagonal (`H0_μμ = level_s`) and the
/// pair prefactor (`∝ ½(level_l+level_r)`), so `tr(P·H0_Γ)` carries
/// `dE/dε = Σ_s (∂E/∂level_s)(dlevel_s/dCN) dCN_{A(s)}/dε`. The overlap Pulay term
/// `−tr(W·S_Γ)` is level-independent (`S_Γ` has no levels), so this touches H0
/// only. Per-shell level adjoint (mirroring the builder's H0 assembly):
///
/// ```text
///   ∂prefactor/∂level_l = ∂prefactor/∂level_r = ½ wolfsberg poly_l poly_r pair_scale
///   A_s = Σ_{home diag μ∈s} P_μμ
///       + Σ_{pairs∋s, images} pair_factor · dprefactor_dlevel · Σ_{μν} P_μν S̃_μν   (both l,r legs)
///   W_αβ = Σ_s A_s (dlevel_s/dCN) dCN_{A(s)}/dε_αβ
/// ```
///
/// Same image screen as the band fold — home ALWAYS kept (the level diagonal
/// lives there; the home same-shell off-diagonal `S̃` is zero, so its prefactor
/// leg vanishes and the `poly(0)` factor is harmless). A diagonal shell pair
/// counts once, an off-diagonal one twice (the fold mirrors `(l,r)→(r,l)`; `P`
/// symmetric). Caller supplies `cn_strain_derivatives = dCN_c/dε` and forms
/// `σ = W/V`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_band_level_cn_stress(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shells: &[ShellBasis],
    options: &GeneratedScfOptions,
    cutoff: f64,
    density: &Matrix,
    cn_strain_derivatives: &[[[f64; 3]; 3]],
) -> Result<[[f64; 3]; 3]> {
    let level_adjoint =
        periodic_band_shell_level_adjoint(molecule, cell, shells, options, cutoff, density)?;
    let mut virial = [[0.0; 3]; 3];
    for (s, shell) in shells.iter().enumerate() {
        let factor = level_adjoint[s] * shell.shell_level_derivative_factor;
        if factor == 0.0 {
            continue;
        }
        let atom = shell.atom_index;
        for alpha in 0..3 {
            for beta in 0..3 {
                virial[alpha][beta] += factor * cn_strain_derivatives[atom][alpha][beta];
            }
        }
    }
    Ok(virial)
}

/// `A_s = ∂ tr(P·H0_Γ) / ∂ level_s` for every H0 shell of a Γ-BvK band state:
/// the PERIODIC sibling of
/// [`crate::formula::eht_energy_gradient_components`]'s `shell_level_adjoint`.
///
/// This is the vector [`periodic_band_level_cn_stress`] contracts with
/// `dlevel_s/dCN · dCN/dε`; it is split out because design §11 (analytic NN parameter adjoints)'s periodic
/// parameter adjoint needs the SAME vector contracted with `dlevel_s/dp`
/// instead (`∂level/∂selfenergy = 1`, `∂level/∂cn_shift = −CN`). Two callers,
/// ONE image walk — a second private copy is exactly where a periodic
/// parameter derivative would silently disagree with the periodic stress.
///
/// The image screen, the home-cell rule and the `pair_factor` of a diagonal
/// versus off-diagonal shell pair are the band fold's own
/// ([`build_periodic_band_matrices_into`]); the existing FD gate
/// `tests::periodic_band_level_cn_stress_matches_finite_differences` covers
/// this body through its only previous caller.
pub(crate) fn periodic_band_shell_level_adjoint(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shells: &[ShellBasis],
    options: &GeneratedScfOptions,
    cutoff: f64,
    density: &Matrix,
) -> Result<Vec<f64>> {
    let images = crate::periodic::lattice_translations_iter(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;
    let nshell = shells.len();
    use rayon::prelude::*;
    // Each `left_index` row accumulates a private per-shell level adjoint (writing both
    // its own and the partner shell), reduced by summing the vectors.
    let partials = (0..nshell)
        .into_par_iter()
        .map(|left_index| -> Result<Vec<f64>> {
            let mut local = vec![0.0f64; nshell];
            let left = &shells[left_index];
            for right_index in left_index..nshell {
                let right = &shells[right_index];
                let a = left.h0_shell;
                let b = right.h0_shell;
                let rcov = a.covalent_radius + b.covalent_radius;
                let pair_scale = hamiltonian_pair_scale(a, b);
                let wolfsberg = wolfsberg_pair(a, b);
                let same_shell = left_index == right_index;
                let pair_factor = if same_shell { 1.0 } else { 2.0 };
                let mut shifted = right.clone();
                for image in images.clone() {
                    let t = image.translation;
                    let delta = [
                        left.center[0] - right.center[0] - t[0],
                        left.center[1] - right.center[1] - t[1],
                        left.center[2] - right.center[2] - t[2],
                    ];
                    let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
                    let distance = distance2.sqrt();
                    if !band_pair_image_included(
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
                    let scaled_block =
                        scaled_spherical_block(left, &shifted, options.diatomic_scales)?;
                    let polynomial_a =
                        shell_polynomial(a.shpoly_element, a.shpoly_shell, distance, rcov);
                    let polynomial_b =
                        shell_polynomial(b.shpoly_element, b.shpoly_shell, distance, rcov);
                    let dprefactor_dlevel =
                        0.5 * wolfsberg * polynomial_a * polynomial_b * pair_scale;
                    let home_same_shell = same_shell && image.is_home();
                    // Prefactor leg: Σ_{μν, excl. the home-same-shell diagonal} P_μν S̃_μν.
                    let mut pref_sum = 0.0;
                    for row in 0..left.ao_count {
                        let i = left.ao_offset + row;
                        for col in 0..right.ao_count {
                            if home_same_shell && row == col {
                                continue;
                            }
                            let j = right.ao_offset + col;
                            pref_sum += density[(i, j)] * scaled_block[(row, col)];
                        }
                    }
                    let contrib = pair_factor * dprefactor_dlevel * pref_sum;
                    local[left_index] += contrib;
                    local[right_index] += contrib;
                    // Home diagonal level leg: H0_μμ = level_left (pair_factor = 1).
                    if home_same_shell {
                        for row in 0..left.ao_count {
                            let i = left.ao_offset + row;
                            local[left_index] += density[(i, i)];
                        }
                    }
                }
            }
            Ok(local)
        })
        .collect::<Result<Vec<Vec<f64>>>>()?;
    // ORDERED, not `try_reduce`: `f64` addition is not associative, so the
    // grouping of this sum is part of its value, and a work-stealing
    // reduction groups by thread count and load. Collecting in item order
    // and summing serially makes the result depend only on the item
    // enumeration. The serial tail is one add per item; the cost of this
    // function is the integral work inside the map.
    let level_adjoint = {
        let mut total = vec![0.0f64; nshell];
        for partial in &partials {
            for (x, y) in total.iter_mut().zip(partial.iter()) {
                *x += *y;
            }
        }
        total
    };
    Ok(level_adjoint)
}

/// q-vSZP BASIS-COEFFICIENT strain chain of the Γ-BvK band stress — BOTH the
/// `dcn` leg AND (when `q_strain_derivatives` is `Some`) the `dq_EEQ` leg. The
/// q-vSZP overlap coefficients depend on the basis CN AND the EEQ-BC basis
/// charge, so the raw/scaled overlap blocks respond through `dcoeff/dCN`
/// (`left_dcn`/`right_dcn`) and `dcoeff/dq` (`left_dq`/`right_dq` — the block
/// rebuilt with one shell's `dcoeff_dq`). `H0_Γ = prefactor·S̃_Γ` (+ level
/// diagonal) and `S_Γ` carry a basis-coeff chain; contracting the response
/// blocks against `P` and `W` (overlap Pulay) gives a per-atom adjoint:
///
/// ```text
///   A_c^X = Σ_{pairs(l,r),T} pair_factor · [
///             (atom(l)=c: Σ P_μν prefactor S̃^{X,l}_μν − Σ W_μν S^{X,l}_μν)
///           + (atom(r)=c: … with the right response block) ],   X ∈ {dcn, dq}
///   W_αβ = Σ_c A_c^dcn dCN^{qvszp}_c/dε_αβ + Σ_c A_c^dq dq_EEQ_c/dε_αβ
/// ```
///
/// The home same-shell H0 diagonal is the (coeff-free) level, so it is EXCLUDED
/// from the `P·prefactor·S̃^{X}` contraction (the raw-overlap Pulay leg keeps
/// every entry). Caller supplies the q-vSZP-BASIS `dCN/dε` (a DIFFERENT CN from
/// the H0 shell-level chain's g-xTB CN) and, for the charge leg, `dq_EEQ/dε`
/// (`eeqbc2025_charge_strain_derivatives_periodic`). σ = W/V.
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_band_basis_strain_stress(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shells: &[ShellBasis],
    options: &GeneratedScfOptions,
    cutoff: f64,
    density: &Matrix,
    weighted_density: &Matrix,
    cn_strain_derivatives: &[[[f64; 3]; 3]],
    q_strain_derivatives: Option<&[[[f64; 3]; 3]]>,
) -> Result<[[f64; 3]; 3]> {
    let images = crate::periodic::lattice_translations_iter(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;
    let nshell = shells.len();
    let nat = molecule.len();
    // Enable the `dq` response blocks when the charge leg is requested (the
    // builder gates them on `initial_charge_derivatives.is_some()`; the VALUES
    // are unused here — we drive with `q_strain_derivatives`).
    let resp_options: GeneratedScfOptions = {
        let mut o = options.clone();
        if q_strain_derivatives.is_some() && o.initial_charge_derivatives.is_none() {
            o.initial_charge_derivatives = Some(vec![vec![[0.0; 3]; nat]; nat]);
        }
        o
    };
    let mut cn_adjoint = vec![0.0; nat];
    let mut q_adjoint = vec![0.0; nat];
    for left_index in 0..nshell {
        for right_index in left_index..nshell {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let a = left.h0_shell;
            let b = right.h0_shell;
            let rcov = a.covalent_radius + b.covalent_radius;
            let pair_scale = hamiltonian_pair_scale(a, b);
            let wolfsberg = wolfsberg_pair(a, b);
            let same_shell = left_index == right_index;
            let pair_factor = if same_shell { 1.0 } else { 2.0 };
            let mut shifted = right.clone();
            for image in images.clone() {
                let t = image.translation;
                let delta = [
                    left.center[0] - right.center[0] - t[0],
                    left.center[1] - right.center[1] - t[1],
                    left.center[2] - right.center[2] - t[2],
                ];
                let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
                let distance = distance2.sqrt();
                if !band_pair_image_included(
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
                let polynomial_a =
                    shell_polynomial(a.shpoly_element, a.shpoly_shell, distance, rcov);
                let polynomial_b =
                    shell_polynomial(b.shpoly_element, b.shpoly_shell, distance, rcov);
                let prefactor =
                    eht_prefactor(a.level, b.level, wolfsberg, polynomial_a, polynomial_b)
                        * pair_scale;
                let home_same_shell = same_shell && image.is_home();
                let scaled_resp = scaled_basis_pair_response_blocks(left, &shifted, &resp_options)?;
                let raw_resp = raw_basis_pair_response_blocks(left, &shifted, &resp_options)?;

                // H0 (scaled) leg: Σ P_μν prefactor S̃^{dcn}_μν, home-diag excluded.
                let contract_scaled = |block: &Matrix| -> f64 {
                    let mut acc = 0.0;
                    for row in 0..left.ao_count {
                        let i = left.ao_offset + row;
                        for col in 0..right.ao_count {
                            if home_same_shell && row == col {
                                continue;
                            }
                            let j = right.ao_offset + col;
                            acc += density[(i, j)] * prefactor * block[(row, col)];
                        }
                    }
                    acc
                };
                // Overlap Pulay leg: Σ W_μν S^{dcn}_μν (all entries).
                let contract_raw = |block: &Matrix| -> f64 {
                    let mut acc = 0.0;
                    for row in 0..left.ao_count {
                        let i = left.ao_offset + row;
                        for col in 0..right.ao_count {
                            let j = right.ao_offset + col;
                            acc += weighted_density[(i, j)] * block[(row, col)];
                        }
                    }
                    acc
                };
                if let Some(block) = &scaled_resp.left_dcn {
                    cn_adjoint[left.atom_index] += pair_factor * contract_scaled(block);
                }
                if let Some(block) = &scaled_resp.right_dcn {
                    cn_adjoint[right.atom_index] += pair_factor * contract_scaled(block);
                }
                if let Some(block) = &raw_resp.left_dcn {
                    cn_adjoint[left.atom_index] -= pair_factor * contract_raw(block);
                }
                if let Some(block) = &raw_resp.right_dcn {
                    cn_adjoint[right.atom_index] -= pair_factor * contract_raw(block);
                }
                if q_strain_derivatives.is_some() {
                    if let Some(block) = &scaled_resp.left_dq {
                        q_adjoint[left.atom_index] += pair_factor * contract_scaled(block);
                    }
                    if let Some(block) = &scaled_resp.right_dq {
                        q_adjoint[right.atom_index] += pair_factor * contract_scaled(block);
                    }
                    if let Some(block) = &raw_resp.left_dq {
                        q_adjoint[left.atom_index] -= pair_factor * contract_raw(block);
                    }
                    if let Some(block) = &raw_resp.right_dq {
                        q_adjoint[right.atom_index] -= pair_factor * contract_raw(block);
                    }
                }
            }
        }
    }
    let mut virial = [[0.0; 3]; 3];
    for c in 0..nat {
        for alpha in 0..3 {
            for beta in 0..3 {
                virial[alpha][beta] += cn_adjoint[c] * cn_strain_derivatives[c][alpha][beta];
            }
        }
    }
    if let Some(q_strain) = q_strain_derivatives {
        for c in 0..nat {
            for alpha in 0..3 {
                for beta in 0..3 {
                    virial[alpha][beta] += q_adjoint[c] * q_strain[c][alpha][beta];
                }
            }
        }
    }
    Ok(virial)
}

/// DIRECT part of the SCC charge-response (Mulliken) overlap stress — the strain
/// sibling of `add_mulliken_shell_overlap_response_gradient`. The SCF shell
/// charge `q_s = ref_s − Σ_{μ∈s,ν} P_μν S_μν` responds to geometry through the
/// raw overlap, so the total charge potential `V^total_s` (`shell_potential`,
/// which INCLUDES every charge order — `v_fourth = γ4·q³/6` and the rest) drives
/// a `Σ_s V^total_s dq_s/dε` contribution. Mirroring the gradient's
/// `−Σ_μν V^total_{shell(μ)} P_μν dS_μν`, the strain form contracts the raw block
/// derivative (`∂S/∂δ`, `= raw_spherical_block_derivs_wrt_a`, the SAME primitive
/// the Pulay leg of [`periodic_band_stress_direct`] uses) against `δ`:
///
/// ```text
///   W_αβ = − Σ_{pairs l≤r, T} coeff · Σ_{μ∈l,ν∈r} P_μν (∂S/∂δ_α)_μν δ_β,
///          coeff = V_l + V_r (l<r)   or   V_l (l=r)
/// ```
///
/// (the off-diagonal `coeff = V_l+V_r` is the asymmetric-weight analog of the
/// symmetric Pulay's `pair_factor = 2`: the `(l,r)` block carries `V_l`, the
/// mirrored `(r,l)` block carries `V_r`.) The home diagonal (`δ = 0`) is
/// strain-inert. This is the DIRECT (frozen-basis) leg; the q-vSZP
/// basis-coefficient response of `q_s` rides the same `dcn`/`dq_EEQ` machinery as
/// the band overlap. Caller forms `σ = W/V`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_charge_response_overlap_stress(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shells: &[ShellBasis],
    cutoff: f64,
    density: &Matrix,
    shell_potential: &[f64],
) -> Result<[[f64; 3]; 3]> {
    let images = crate::periodic::lattice_translations_iter(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;
    let nshell = shells.len();
    use rayon::prelude::*;
    // Each `left_index` row of shell pairs is independent — accumulate a private virial
    // per row and reduce (the per-pair overlap-gradient is the pair×image hot loop).
    let partials = (0..nshell)
        .into_par_iter()
        .map(|left_index| -> Result<[[f64; 3]; 3]> {
            let mut local = [[0.0f64; 3]; 3];
            let left = &shells[left_index];
            for right_index in left_index..nshell {
                let right = &shells[right_index];
                let coeff = if left_index == right_index {
                    shell_potential[left_index]
                } else {
                    shell_potential[left_index] + shell_potential[right_index]
                };
                if coeff == 0.0 {
                    continue;
                }
                let mut shifted = right.clone();
                for image in images.clone() {
                    let t = image.translation;
                    let delta = [
                        left.center[0] - right.center[0] - t[0],
                        left.center[1] - right.center[1] - t[1],
                        left.center[2] - right.center[2] - t[2],
                    ];
                    let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
                    let distance = distance2.sqrt();
                    if distance <= 1.0e-12 {
                        continue;
                    }
                    if !band_pair_image_included(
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
                    let (_, d_raw_block) = raw_spherical_block_derivs_wrt_a(left, &shifted)?;
                    for alpha in 0..3 {
                        let mut acc = 0.0;
                        for row in 0..left.ao_count {
                            let i = left.ao_offset + row;
                            for col in 0..right.ao_count {
                                let j = right.ao_offset + col;
                                acc += density[(i, j)] * d_raw_block[alpha][(row, col)];
                            }
                        }
                        let scaled = -coeff * acc;
                        for beta in 0..3 {
                            local[alpha][beta] += scaled * delta[beta];
                        }
                    }
                }
            }
            Ok(local)
        })
        .collect::<Result<Vec<[[f64; 3]; 3]>>>()?;
    // ORDERED, not `try_reduce`: `f64` addition is not associative, so the
    // grouping of this sum is part of its value, and a work-stealing
    // reduction groups by thread count and load. Collecting in item order
    // and summing serially makes the result depend only on the item
    // enumeration. The serial tail is one add per item; the cost of this
    // function is the integral work inside the map.
    let virial = {
        let mut total = [[0.0f64; 3]; 3];
        for partial in &partials {
            for i in 0..3 {
                for j in 0..3 {
                    total[i][j] += partial[i][j];
                }
            }
        }
        total
    };
    Ok(virial)
}

/// q-vSZP BASIS-COEFFICIENT CN leg of the SCC charge-response (Mulliken) overlap
/// stress — the CN sibling of [`periodic_charge_response_overlap_stress`] (its
/// DIRECT leg). The Mulliken charge `q_s`'s dependence on the raw overlap picks
/// up the basis-coefficient CN response `∂S/∂CN` (`raw_basis_pair_response_blocks`'
/// `left_dcn`/`right_dcn`), so `Σ_s V^total_s dq_s/dε` carries a leg
/// `−Σ_μν V^total_{shell(μ)} P_μν (∂S/∂CN)_μν · dCN/dε`. As in the direct leg the
/// asymmetric potential weight symmetrizes to `coeff = V_l+V_r` (l<r) / `V_l`
/// (l=r); the per-atom adjoint contracts the response block against `coeff·P`:
///
/// ```text
///   A_c = − Σ_{pairs(l,r),T} coeff · Σ_{μ∈l,ν∈r} P_μν · (left_dcn if atom(l)=c
///                                                        | right_dcn if atom(r)=c)_μν
///   W_αβ = Σ_c A_c dCN^{qvszp}_c/dε_αβ
/// ```
///
/// The home block is KEPT (`δ = 0` self-overlap still responds to the
/// coefficients — unlike the direct geometric leg which skips it). Caller
/// supplies the q-vSZP-BASIS `dCN/dε` and forms σ = W/V.
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_charge_response_basis_strain_stress(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shells: &[ShellBasis],
    options: &GeneratedScfOptions,
    cutoff: f64,
    density: &Matrix,
    shell_potential: &[f64],
    cn_strain_derivatives: &[[[f64; 3]; 3]],
    q_strain_derivatives: Option<&[[[f64; 3]; 3]]>,
) -> Result<[[f64; 3]; 3]> {
    let images = crate::periodic::lattice_translations_iter(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;
    let nshell = shells.len();
    let nat = molecule.len();
    // Enable the `dq` response blocks when the charge leg is requested.
    let resp_options: GeneratedScfOptions = {
        let mut o = options.clone();
        if q_strain_derivatives.is_some() && o.initial_charge_derivatives.is_none() {
            o.initial_charge_derivatives = Some(vec![vec![[0.0; 3]; nat]; nat]);
        }
        o
    };
    let mut cn_adjoint = vec![0.0; nat];
    let mut q_adjoint = vec![0.0; nat];
    for left_index in 0..nshell {
        for right_index in left_index..nshell {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let coeff = if left_index == right_index {
                shell_potential[left_index]
            } else {
                shell_potential[left_index] + shell_potential[right_index]
            };
            if coeff == 0.0 {
                continue;
            }
            let mut shifted = right.clone();
            for image in images.clone() {
                let t = image.translation;
                let delta = [
                    left.center[0] - right.center[0] - t[0],
                    left.center[1] - right.center[1] - t[1],
                    left.center[2] - right.center[2] - t[2],
                ];
                let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
                let distance = distance2.sqrt();
                if !band_pair_image_included(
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
                let raw_resp = raw_basis_pair_response_blocks(left, &shifted, &resp_options)?;
                let contract = |block: &Matrix| -> f64 {
                    let mut acc = 0.0;
                    for row in 0..left.ao_count {
                        let i = left.ao_offset + row;
                        for col in 0..right.ao_count {
                            let j = right.ao_offset + col;
                            acc += density[(i, j)] * block[(row, col)];
                        }
                    }
                    acc
                };
                if let Some(block) = &raw_resp.left_dcn {
                    cn_adjoint[left.atom_index] -= coeff * contract(block);
                }
                if let Some(block) = &raw_resp.right_dcn {
                    cn_adjoint[right.atom_index] -= coeff * contract(block);
                }
                if q_strain_derivatives.is_some() {
                    if let Some(block) = &raw_resp.left_dq {
                        q_adjoint[left.atom_index] -= coeff * contract(block);
                    }
                    if let Some(block) = &raw_resp.right_dq {
                        q_adjoint[right.atom_index] -= coeff * contract(block);
                    }
                }
            }
        }
    }
    let mut virial = [[0.0; 3]; 3];
    for c in 0..nat {
        for alpha in 0..3 {
            for beta in 0..3 {
                virial[alpha][beta] += cn_adjoint[c] * cn_strain_derivatives[c][alpha][beta];
            }
        }
    }
    if let Some(q_strain) = q_strain_derivatives {
        for c in 0..nat {
            for alpha in 0..3 {
                for beta in 0..3 {
                    virial[alpha][beta] += q_adjoint[c] * q_strain[c][alpha][beta];
                }
            }
        }
    }
    Ok(virial)
}

/// FOLDED raw-overlap strain-derivative matrices `∂S_Γ/∂ε_αβ` (DIRECT leg,
/// frozen basis) — the 9 `nao×nao` sibling of the band builder's Cartesian
/// `raw_overlap_derivatives`. Each two-center block strains as
/// `∂S_block/∂ε_αβ = (∂S_block/∂δ_α) δ_β` (`raw_spherical_block_derivs_wrt_a`),
/// folded symmetrically over the same image screen as the band fold (home
/// `δ = 0` strain-inert ⇒ skipped). Returned index is `3α+β`. This is the shared
/// primitive the MFX overlap stress (`scale_mfx_overlap_derivatives` → feed to
/// `mfx_energy_fock_gradient`) and the AES overlap-moment strain build on; the
/// q-vSZP basis-coefficient legs (dcn/dq_EEQ) fold on top exactly like the band
/// derivative buffers. Caller contracts with the term's adjoint (e.g.
/// `A_S ⊙ ∂S_Γ/∂ε`).
pub(crate) fn periodic_raw_overlap_strain_derivatives(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shells: &[ShellBasis],
    cutoff: f64,
) -> Result<Vec<Matrix>> {
    let images = crate::periodic::lattice_translations_iter(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;
    let nao = shells.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);
    let nshell = shells.len();
    let mut derivatives = vec![Matrix::zeros(nao, nao); 9];
    for left_index in 0..nshell {
        for right_index in left_index..nshell {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let mut shifted = right.clone();
            for image in images.clone() {
                let t = image.translation;
                let delta = [
                    left.center[0] - right.center[0] - t[0],
                    left.center[1] - right.center[1] - t[1],
                    left.center[2] - right.center[2] - t[2],
                ];
                let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
                let distance = distance2.sqrt();
                if distance <= 1.0e-12 {
                    continue;
                }
                if !band_pair_image_included(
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
                let (_, d_raw_block) = raw_spherical_block_derivs_wrt_a(left, &shifted)?;
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let mut block = Matrix::zeros(left.ao_count, right.ao_count);
                        for row in 0..left.ao_count {
                            for col in 0..right.ao_count {
                                block[(row, col)] = d_raw_block[alpha][(row, col)] * delta[beta];
                            }
                        }
                        add_symmetric_block(
                            &mut derivatives[3 * alpha + beta],
                            left,
                            right,
                            &block,
                        );
                    }
                }
            }
        }
    }
    Ok(derivatives)
}

/// FOLDED raw-overlap BASIS-COEFFICIENT strain-derivative matrices (9 `nao×nao`,
/// index `3α+β`) — the `dcn` (+ optional `dq_EEQ`) legs that the DIRECT primitive
/// [`periodic_raw_overlap_strain_derivatives`] omits. The q-vSZP overlap
/// coefficients respond to CN and the EEQ-BC charge, so each pair block folds
/// `left_dcn·dCN_{A(l)} + right_dcn·dCN_{A(r)} + left_dq·dq_EEQ_{A(l)} +
/// right_dq·dq_EEQ_{A(r)}` (`raw_basis_pair_response_blocks`) via
/// `add_symmetric_block`. Home blocks are KEPT (the coeff response is not a
/// geometric displacement). Together with the direct primitive this is the FULL
/// `∂S_Γ/∂ε` the MFX overlap channel and the BOCORR dual density consume.
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_raw_overlap_basis_strain_derivatives(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shells: &[ShellBasis],
    options: &GeneratedScfOptions,
    cutoff: f64,
    cn_strain_derivatives: &[[[f64; 3]; 3]],
    q_strain_derivatives: Option<&[[[f64; 3]; 3]]>,
) -> Result<Vec<Matrix>> {
    let images = crate::periodic::lattice_translations_iter(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;
    let nao = shells.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);
    let nshell = shells.len();
    let nat = molecule.len();
    let resp_options: GeneratedScfOptions = {
        let mut o = options.clone();
        if q_strain_derivatives.is_some() && o.initial_charge_derivatives.is_none() {
            o.initial_charge_derivatives = Some(vec![vec![[0.0; 3]; nat]; nat]);
        }
        o
    };
    let mut derivatives = vec![Matrix::zeros(nao, nao); 9];
    for left_index in 0..nshell {
        for right_index in left_index..nshell {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let la = left.atom_index;
            let ra = right.atom_index;
            let mut shifted = right.clone();
            for image in images.clone() {
                let t = image.translation;
                let delta = [
                    left.center[0] - right.center[0] - t[0],
                    left.center[1] - right.center[1] - t[1],
                    left.center[2] - right.center[2] - t[2],
                ];
                let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
                let distance = distance2.sqrt();
                if !band_pair_image_included(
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
                let raw_resp = raw_basis_pair_response_blocks(left, &shifted, &resp_options)?;
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let mut block = Matrix::zeros(left.ao_count, right.ao_count);
                        let mut any = false;
                        if let Some(b) = &raw_resp.left_dcn {
                            block.add_scaled_assign(b, cn_strain_derivatives[la][alpha][beta])?;
                            any = true;
                        }
                        if let Some(b) = &raw_resp.right_dcn {
                            block.add_scaled_assign(b, cn_strain_derivatives[ra][alpha][beta])?;
                            any = true;
                        }
                        if let Some(q_strain) = q_strain_derivatives {
                            if let Some(b) = &raw_resp.left_dq {
                                block.add_scaled_assign(b, q_strain[la][alpha][beta])?;
                                any = true;
                            }
                            if let Some(b) = &raw_resp.right_dq {
                                block.add_scaled_assign(b, q_strain[ra][alpha][beta])?;
                                any = true;
                            }
                        }
                        if any {
                            add_symmetric_block(
                                &mut derivatives[3 * alpha + beta],
                                left,
                                right,
                                &block,
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(derivatives)
}

/// Per-image (UNFOLDED) band blocks for the k-point layer: `S(T)`, `S̃(T)`,
/// `H0(T)` as full AO matrices, parallel to `images`. The Bloch fold
/// `M(k) = Σ_T M(T) e^{ik·T}` consumes these; the Γ builder above is their
/// `k = 0` fold (asserted by `folded_blocks_match_gamma_builder`).
///
/// Block symmetry `M(−T) = M(T)ᵀ` holds by construction: each unordered
/// shell pair writes its `(l,r)` block into `M(T)` and the transpose into
/// `M(−T)`'s `(r,l)` block (the ± image set is closed).
// Consumed by the k-SCF driver and the k-folding identity checks.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct PeriodicBandBlocks {
    pub images: Vec<crate::periodic::LatticeImage>,
    pub raw_overlap: Vec<Matrix>,
    pub scaled_overlap: Vec<Matrix>,
    pub h0: Vec<Matrix>,
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_periodic_band_blocks(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shells: &[ShellBasis],
    options: &GeneratedScfOptions,
    cutoff: f64,
) -> Result<PeriodicBandBlocks> {
    build_periodic_image_blocks(molecule, cell, shells, options, cutoff, false)
}

/// Raw overlap images without allocating the unused scaled-overlap/H0
/// families. Off-grid metrics require this geometry-only family.
pub(crate) fn build_periodic_overlap_blocks(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shells: &[ShellBasis],
    cutoff: f64,
) -> Result<PeriodicBandBlocks> {
    build_periodic_image_blocks(
        molecule,
        cell,
        shells,
        &GeneratedScfOptions::default(),
        cutoff,
        true,
    )
}

fn build_periodic_image_blocks(
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    shells: &[ShellBasis],
    options: &GeneratedScfOptions,
    cutoff: f64,
    raw_only: bool,
) -> Result<PeriodicBandBlocks> {
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    let images = crate::periodic::lattice_translations_iter(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;
    // The unfolded matrices cost 3 * images * nao^2 doubles. Remove only
    // images proven outside the cutoff for every shell pair, before matrix
    // allocation. Cartesian pair differences lie in [-span, span]; distance
    // to that box is a lower bound even for skew cells and unwrapped atoms.
    // The symmetric bound preserves the +/- image set and reduction order.
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for shell in shells {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(shell.center[axis]);
            maximum[axis] = maximum[axis].max(shell.center[axis]);
        }
    }
    let span = std::array::from_fn::<_, 3, _>(|axis| (maximum[axis] - minimum[axis]).max(0.0));
    let images: Vec<_> = images
        .filter(|image| {
            if image.is_home() {
                return true;
            }
            let lower = (0..3)
                .map(|axis| {
                    (image.translation[axis].abs() - span[axis])
                        .max(0.0)
                        .powi(2)
                })
                .sum::<f64>()
                .sqrt();
            let scale = cutoff
                + span.iter().sum::<f64>()
                + image.translation.iter().map(|x| x.abs()).sum::<f64>();
            lower <= cutoff + 64.0 * f64::EPSILON * scale.max(1.0)
        })
        .collect();
    let image_index: std::collections::HashMap<[i32; 3], usize> = images
        .iter()
        .enumerate()
        .map(|(index, image)| (image.n, index))
        .collect();

    let mut raw_overlap = vec![Matrix::zeros(nao, nao); images.len()];
    let mut scaled_overlap = if raw_only {
        Vec::new()
    } else {
        vec![Matrix::zeros(nao, nao); images.len()]
    };
    let mut h0 = if raw_only {
        Vec::new()
    } else {
        vec![Matrix::zeros(nao, nao); images.len()]
    };

    for left_index in 0..shells.len() {
        for right_index in left_index..shells.len() {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let a = left.h0_shell;
            let b = right.h0_shell;
            let rcov = a.covalent_radius + b.covalent_radius;
            let pair_scale = hamiltonian_pair_scale(a, b);
            let wolfsberg = wolfsberg_pair(a, b);
            let same_shell = left_index == right_index;
            let mut shifted = right.clone();

            for (image_position, image) in images.iter().enumerate() {
                let t = image.translation;
                let dx = left.center[0] - right.center[0] - t[0];
                let dy = left.center[1] - right.center[1] - t[1];
                let dz = left.center[2] - right.center[2] - t[2];
                let distance2 = dx * dx + dy * dy + dz * dz;
                let distance = distance2.sqrt();
                // Route through the single-convention owner rather than the
                // bare distance test this used to inline. The two disagree only
                // on blocks the overlap screen would drop (~1e-16 today, so the
                // fold identity held either way), but "agrees numerically for
                // now" is not the invariant — the fold must be
                // convention-IDENTICAL across derivative orders, and a screen
                // that differs between the value builder and the Hessian
                // builder is exactly how that breaks silently later.
                if !band_pair_image_included(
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
                let raw_block = raw_spherical_block(left, &shifted)?;
                let scaled_block = if raw_only {
                    None
                } else {
                    Some(scaled_spherical_block(
                        left,
                        &shifted,
                        options.diatomic_scales,
                    )?)
                };
                let polynomial_a =
                    shell_polynomial(a.shpoly_element, a.shpoly_shell, distance, rcov);
                let polynomial_b =
                    shell_polynomial(b.shpoly_element, b.shpoly_shell, distance, rcov);
                let prefactor =
                    eht_prefactor(a.level, b.level, wolfsberg, polynomial_a, polynomial_b)
                        * pair_scale;
                let home_same_shell = same_shell && image.is_home();

                let mirror_position = if same_shell {
                    None
                } else {
                    let negated = [-image.n[0], -image.n[1], -image.n[2]];
                    Some(*image_index.get(&negated).ok_or_else(|| {
                        GxtbError::InvalidInput(
                            "periodic band image set is not ± symmetric".to_string(),
                        )
                    })?)
                };
                for row in 0..left.ao_count {
                    for col in 0..right.ao_count {
                        let i = left.ao_offset + row;
                        let j = right.ao_offset + col;
                        let raw_value = raw_block[(row, col)];
                        let scaled_value =
                            scaled_block.as_ref().map_or(0.0, |block| block[(row, col)]);
                        let h0_value = if home_same_shell && row == col {
                            a.level
                        } else {
                            prefactor * scaled_value
                        };
                        raw_overlap[image_position][(i, j)] = raw_value;
                        if !raw_only {
                            scaled_overlap[image_position][(i, j)] = scaled_value;
                            h0[image_position][(i, j)] = h0_value;
                        }
                        if let Some(mirror) = mirror_position {
                            raw_overlap[mirror][(j, i)] = raw_value;
                            if !raw_only {
                                scaled_overlap[mirror][(j, i)] = scaled_value;
                                h0[mirror][(j, i)] = h0_value;
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(PeriodicBandBlocks {
        images,
        raw_overlap,
        scaled_overlap,
        h0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    /// PBC Phase 7 gate: the folded band-matrix derivative buffers
    /// (dS_Γ, dS̃_Γ, dH0_Γ — direct center motion + q-vSZP basis response +
    /// prefactor distance/level channels) match central FD through the FULL
    /// production chain: EEQ basis charges, basis CN, general CN, and the
    /// shells themselves are rebuilt at every displaced geometry.
    #[test]
    fn periodic_band_derivatives_match_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let cell =
            Lattice::new([[8.5, 0.0, 0.0], [0.3, 8.5, 0.0], [-0.2, 0.1, 8.5]]).expect("cell");
        let base = water();
        let nat = base.len();
        // Reduced image cutoff keeps the test fast; FD and analytic share
        // the same image set, so the gate's validity is unaffected.
        let cutoff = 20.0;

        let rebuild = |displacements: &[(usize, f64)],
                       include_derivatives: bool|
         -> (
            PeriodicBandMatrices,
            Matrix,
            Vec<Matrix>,
            Matrix,
            Vec<Matrix>,
        ) {
            let mut atoms = base.atoms().to_vec();
            for &(component, delta) in displacements {
                atoms[component / 3].position[component % 3] += delta;
            }
            let displaced = Molecule::new(atoms, base.total_charge())
                .expect("displaced")
                .with_cell(cell.clone());
            let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &displaced)
                .expect("cn");
            let basis_cn =
                qvszp_mctc_erf_coordination_numbers(&parameters, &displaced).expect("basis cn");
            let charges = eeqbc2025_basis_charges(&parameters, &displaced).expect("charges");
            let mut options = GeneratedScfOptions::default();
            options.include_derivative_buffers = include_derivatives;
            if include_derivatives {
                options.initial_charge_derivatives = Some(
                    eeqbc2025_basis_charge_derivatives_analytic(&parameters, &displaced)
                        .expect("EEQ derivatives"),
                );
            }
            let shells = build_shell_basis(
                &parameters,
                &displaced,
                &basis_cn.values,
                &cn.values,
                &charges,
                &options,
            )
            .expect("shells");
            let band = build_periodic_band_matrices(
                &displaced,
                displaced.cell().expect("cell"),
                &shells,
                &cn.derivatives,
                &basis_cn.derivatives,
                &options,
                cutoff,
            )
            .expect("band matrices");
            // The folded ACP projector–AO overlap and the folded H0
            // anisotropy (+ their derivative buffers) ride the same gate
            // (PBC Phase 7).
            let view = parameters.gxtb();
            let (acp, _, acp_derivatives) = build_acp_projector_overlap(
                &view,
                &displaced,
                &shells,
                &basis_cn.derivatives,
                &options,
                include_derivatives,
            )
            .expect("ACP projector overlap");
            let nao = band.h0.nrows();
            let (anisotropy, anisotropy_derivatives) = build_generated_h0_anisotropy(
                &view,
                &displaced,
                &shells,
                &basis_cn.derivatives,
                &options,
                nao,
            )
            .expect("H0 anisotropy");
            (
                band,
                acp.expect("ACP projectors present"),
                acp_derivatives.unwrap_or_default(),
                anisotropy,
                anisotropy_derivatives,
            )
        };

        let (analytic, _, acp_derivatives, _, anisotropy_derivatives) = rebuild(&[], true);
        assert_eq!(analytic.raw_overlap_derivatives.len(), 3 * nat);
        assert_eq!(acp_derivatives.len(), 3 * nat);
        assert_eq!(anisotropy_derivatives.len(), 3 * nat);

        let step = 1.0e-5;
        for component in 0..3 * nat {
            let (plus, acp_plus, _, anisotropy_plus, _) = rebuild(&[(component, step)], false);
            let (minus, acp_minus, _, anisotropy_minus, _) = rebuild(&[(component, -step)], false);
            for i in 0..acp_plus.nrows() {
                for j in 0..acp_plus.ncols() {
                    let fd = (acp_plus[(i, j)] - acp_minus[(i, j)]) / (2.0 * step);
                    assert!(
                        (acp_derivatives[component][(i, j)] - fd).abs() < 5.0e-7,
                        "periodic ACP derivative mismatch at component {component}, \
                         ({i},{j}): analytic {} vs FD {fd}",
                        acp_derivatives[component][(i, j)]
                    );
                }
            }
            for i in 0..anisotropy_plus.nrows() {
                for j in 0..anisotropy_plus.ncols() {
                    let fd = (anisotropy_plus[(i, j)] - anisotropy_minus[(i, j)]) / (2.0 * step);
                    assert!(
                        (anisotropy_derivatives[component][(i, j)] - fd).abs() < 5.0e-7,
                        "periodic H0-anisotropy derivative mismatch at component \
                         {component}, ({i},{j}): analytic {} vs FD {fd}",
                        anisotropy_derivatives[component][(i, j)]
                    );
                }
            }
            let pairs: [(&str, &Matrix, &Matrix, &Matrix); 3] = [
                (
                    "raw overlap",
                    &analytic.raw_overlap_derivatives[component],
                    &plus.raw_overlap,
                    &minus.raw_overlap,
                ),
                (
                    "scaled overlap",
                    &analytic.scaled_overlap_derivatives[component],
                    &plus.scaled_overlap,
                    &minus.scaled_overlap,
                ),
                (
                    "H0",
                    &analytic.h0_derivatives[component],
                    &plus.h0,
                    &minus.h0,
                ),
            ];
            for (label, derivative, matrix_plus, matrix_minus) in pairs {
                for i in 0..derivative.nrows() {
                    for j in 0..derivative.ncols() {
                        let fd = (matrix_plus[(i, j)] - matrix_minus[(i, j)]) / (2.0 * step);
                        assert!(
                            (derivative[(i, j)] - fd).abs() < 5.0e-7,
                            "periodic {label} derivative mismatch at component \
                             {component}, ({i},{j}): analytic {} vs FD {fd}",
                            derivative[(i, j)]
                        );
                    }
                }
            }
        }
    }

    /// PBC Phase 7 gate: the FOLDED AES moment derivatives (dipoles +
    /// traceless quadrupoles) match central FD of the folded moments at a
    /// FIXED synthetic density and fixed charges — validates the image work
    /// items (gauge convention, ½ averages, ±T closure) end to end.
    #[test]
    fn periodic_aes_moment_derivatives_match_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let cell =
            Lattice::new([[8.5, 0.0, 0.0], [0.3, 8.5, 0.0], [-0.2, 0.1, 8.5]]).expect("cell");
        let base = water();
        let nat = base.len();
        let charges = vec![-0.6, 0.3, 0.3];

        let build = |displacements: &[(usize, f64)],
                     include_derivatives: bool,
                     periodic: bool|
         -> (
            crate::formula::AesAtomicMultipoles,
            Option<Vec<crate::formula::AesMultipoleDerivative>>,
        ) {
            let mut atoms = base.atoms().to_vec();
            for &(component, delta) in displacements {
                atoms[component / 3].position[component % 3] += delta;
            }
            let mut displaced = Molecule::new(atoms, base.total_charge()).expect("displaced");
            if periodic {
                displaced = displaced.with_cell(cell.clone());
            }
            let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &displaced)
                .expect("cn");
            let basis_cn =
                qvszp_mctc_erf_coordination_numbers(&parameters, &displaced).expect("basis cn");
            let eeq = eeqbc2025_basis_charges(&parameters, &displaced).expect("charges");
            let mut options = GeneratedScfOptions::default();
            options.include_derivative_buffers = include_derivatives;
            if include_derivatives {
                options.initial_charge_derivatives = Some(
                    eeqbc2025_basis_charge_derivatives_analytic(&parameters, &displaced)
                        .expect("EEQ derivatives"),
                );
            }
            let shells = build_shell_basis(
                &parameters,
                &displaced,
                &basis_cn.values,
                &cn.values,
                &eeq,
                &options,
            )
            .expect("shells");
            let nao = shells
                .last()
                .map(|shell| shell.ao_offset + shell.ao_count)
                .unwrap_or(0);
            // FIXED synthetic density (constant across displacements).
            let mut density = Matrix::zeros(nao, nao);
            for i in 0..nao {
                density[(i, i)] = 0.7;
                if i + 1 < nao {
                    density[(i, i + 1)] = 0.08;
                    density[(i + 1, i)] = 0.08;
                }
            }
            let view = parameters.gxtb();
            let aes_parameters =
                build_aes_multipole_parameters(&displaced, &view).expect("aes parameters");
            let (multipoles, derivatives) = build_aes_atomic_multipoles_with_derivatives(
                &aes_parameters,
                &displaced,
                &shells,
                None,
                &density,
                &charges,
                None,
                &cn.values,
                &cn.derivatives,
                &basis_cn.derivatives,
                &options,
                include_derivatives,
            )
            .expect("aes moments");
            (multipoles, derivatives)
        };

        // Molecular control: the same harness without the cell must be
        // clean (discriminates harness misuse from periodic-fold bugs).
        {
            let (_, derivatives) = build(&[], true, false);
            let derivatives = derivatives.expect("molecular derivative blocks");
            let step = 1.0e-5;
            let component = 1;
            let (plus, _) = build(&[(component, step)], false, false);
            let (minus, _) = build(&[(component, -step)], false, false);
            let mut max_dev = 0.0_f64;
            for atom in 0..nat {
                for row in 0..3 {
                    for col in 0..3 {
                        let fd = (plus.quadrupoles[atom][row][col]
                            - minus.quadrupoles[atom][row][col])
                            / (2.0 * step);
                        max_dev = max_dev
                            .max((derivatives[component].quadrupoles[atom][row][col] - fd).abs());
                    }
                }
            }
            assert!(
                max_dev < 5.0e-7,
                "molecular control quadrupole derivative max dev {max_dev:.3e}"
            );
        }

        let (_, derivatives) = build(&[], true, true);
        let derivatives = derivatives.expect("derivative blocks");
        assert_eq!(derivatives.len(), 3 * nat);

        let step = 1.0e-5;
        let mut dipole_max = 0.0_f64;
        let mut quad_failures = 0usize;
        let mut quad_max = 0.0_f64;
        for component in 0..3 * nat {
            let (plus, _) = build(&[(component, step)], false, true);
            let (minus, _) = build(&[(component, -step)], false, true);
            for atom in 0..nat {
                for axis in 0..3 {
                    let fd = (plus.dipoles[atom][axis] - minus.dipoles[atom][axis]) / (2.0 * step);
                    dipole_max =
                        dipole_max.max((derivatives[component].dipoles[atom][axis] - fd).abs());
                }
                for row in 0..3 {
                    for col in 0..3 {
                        let fd = (plus.quadrupoles[atom][row][col]
                            - minus.quadrupoles[atom][row][col])
                            / (2.0 * step);
                        let dev = (derivatives[component].quadrupoles[atom][row][col] - fd).abs();
                        if dev > 5.0e-7 {
                            quad_failures += 1;
                            eprintln!(
                                "QUADDEV comp={component} atom={atom} ({row},{col}) \
                                 analytic={:+.8e} fd={fd:+.8e} dev={dev:.3e}",
                                derivatives[component].quadrupoles[atom][row][col]
                            );
                        }
                        quad_max = quad_max.max(dev);
                    }
                }
            }
        }
        eprintln!(
            "SUMMARY dipole_max={dipole_max:.3e} quad_failures={quad_failures} quad_max={quad_max:.3e}"
        );
        assert!(
            dipole_max < 5.0e-7,
            "dipole derivative max dev {dipole_max:.3e}"
        );
        assert!(quad_failures == 0, "quadrupole failures: {quad_failures}");
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water")
    }

    /// Gate 4 (molecular limit): in a huge box the image sums reduce to the
    /// home cell and must reproduce the molecular overlap/H0 builders to
    /// machine precision (the identical pair kernels run once).
    #[test]
    fn periodic_band_matrices_molecular_limit() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = water();
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        // Shells from the production molecular SCF state (same basis inputs).
        let generated = crate::generate_qvszp_scf_state(&parameters, &molecule, &options)
            .expect("molecular state");
        let shells = generated.scc_potential.shells.clone();

        // Molecular references from the production builders.
        let no_derivs: Vec<Vec<[f64; 3]>> = Vec::new();
        let (molecular_raw, _, molecular_scaled, _) =
            build_overlap_matrices(&molecule, &shells, &no_derivs, &options)
                .expect("molecular overlap");
        let ao_shell = build_ao_shell_map(&shells);
        let eht_shells: Vec<crate::formula::EhtShell> =
            shells.iter().map(|shell| shell.h0_shell).collect();
        let distances = build_interatomic_distances(&molecule);
        let molecular_h0 = crate::formula::build_eht_hamiltonian(
            &molecular_scaled,
            &ao_shell,
            &eht_shells,
            &distances,
        )
        .expect("molecular h0");

        let boxed = molecule.clone().with_cell(
            Lattice::new([[300.0, 0.0, 0.0], [0.0, 300.0, 0.0], [0.0, 0.0, 300.0]])
                .expect("big box"),
        );
        let band = build_periodic_band_matrices(
            &boxed,
            boxed.cell().expect("cell"),
            &shells,
            &[],
            &[],
            &options,
            PERIODIC_OVERLAP_CUTOFF,
        )
        .expect("periodic band");

        let nao = molecular_raw.nrows();
        for i in 0..nao {
            for j in 0..nao {
                assert!(
                    (band.raw_overlap[(i, j)] - molecular_raw[(i, j)]).abs() < 1.0e-14,
                    "raw overlap molecular limit at ({i},{j})"
                );
                assert!(
                    (band.scaled_overlap[(i, j)] - molecular_scaled[(i, j)]).abs() < 1.0e-14,
                    "scaled overlap molecular limit at ({i},{j})"
                );
                assert!(
                    (band.h0[(i, j)] - molecular_h0[(i, j)]).abs() < 1.0e-13,
                    "H0 molecular limit at ({i},{j}): {} vs {}",
                    band.h0[(i, j)],
                    molecular_h0[(i, j)]
                );
            }
        }
    }

    /// The k = 0 fold of the per-image blocks must reproduce the Γ builder.
    #[test]
    fn folded_blocks_match_gamma_builder() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = water();
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let generated = crate::generate_qvszp_scf_state(&parameters, &molecule, &options)
            .expect("molecular state");
        let shells = generated.scc_potential.shells.clone();
        let crystal = molecule.clone().with_cell(
            Lattice::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).expect("cell"),
        );
        let cell = crystal.cell().expect("cell");
        let gamma = build_periodic_band_matrices(
            &crystal,
            cell,
            &shells,
            &[],
            &[],
            &options,
            PERIODIC_OVERLAP_CUTOFF,
        )
        .expect("gamma");
        let blocks =
            build_periodic_band_blocks(&crystal, cell, &shells, &options, PERIODIC_OVERLAP_CUTOFF)
                .expect("blocks");
        let metric =
            build_periodic_overlap_blocks(&crystal, cell, &shells, PERIODIC_OVERLAP_CUTOFF)
                .unwrap();
        assert!(metric.scaled_overlap.is_empty() && metric.h0.is_empty());
        assert_eq!(metric.images.len(), blocks.images.len());
        for (raw, reference) in metric.raw_overlap.iter().zip(&blocks.raw_overlap) {
            assert_eq!(raw.data(), reference.data());
        }
        let nao = gamma.raw_overlap.nrows();
        let unfiltered_count = crate::periodic::lattice_translations_iter(
            cell,
            PERIODIC_OVERLAP_CUTOFF,
            crate::periodic::pair_margin(cell, crystal.atoms()),
        )
        .unwrap()
        .len();
        assert!(blocks.images.len() < unfiltered_count);
        println!(
            "[band memory] images {unfiltered_count} -> {}; dense matrix bytes {} -> {}",
            blocks.images.len(),
            3 * unfiltered_count * nao * nao * 8,
            3 * blocks.images.len() * nao * nao * 8
        );
        for (folded, reference) in [
            (&blocks.raw_overlap, &gamma.raw_overlap),
            (&blocks.scaled_overlap, &gamma.scaled_overlap),
            (&blocks.h0, &gamma.h0),
        ] {
            let mut sum = Matrix::zeros(nao, nao);
            for block in folded.iter() {
                sum.add_assign(block).expect("fold");
            }
            for i in 0..nao {
                for j in 0..nao {
                    assert!(
                        (sum[(i, j)] - reference[(i, j)]).abs() < 1.0e-13,
                        "block fold deviates from the Γ builder at ({i},{j})"
                    );
                }
            }
        }
    }

    /// Gate 5 (k-folding identity): the primitive cell sampled on the
    /// Γ-centered 2×1×1 grid must reproduce the 2×1×1 supercell's Γ-point
    /// band energies EXACTLY (block-circulant diagonalization) — this pins
    /// blocks, Bloch fold, and the complex Hermitian eigensolver at once.
    #[test]
    fn k_fold_identity_two_supercell() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.include_aes = false;
        options.include_h0_anisotropy = false;

        let crystal = water().with_cell(
            Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).expect("cell"),
        );
        let primitive_state = crate::generate_qvszp_scf_state(&parameters, &crystal, &options)
            .expect("primitive state");
        let primitive_shells = primitive_state.scc_potential.shells.clone();
        let cell = crystal.cell().expect("cell");
        let blocks = build_periodic_band_blocks(
            &crystal,
            cell,
            &primitive_shells,
            &options,
            PERIODIC_OVERLAP_CUTOFF,
        )
        .expect("primitive blocks");
        let translations: Vec<[f64; 3]> = blocks
            .images
            .iter()
            .map(|image| image.translation)
            .collect();

        let grid = crate::periodic::kpoints::kpoint_grid(
            cell,
            [2, 1, 1],
            crate::periodic::kpoints::KGridKind::GammaCentered,
        )
        .expect("grid");
        let mut primitive_bands = Vec::new();
        for k in &grid {
            let s_k = crate::periodic::complex::bloch_matrix(
                &blocks.raw_overlap,
                &translations,
                k.cartesian,
            )
            .expect("S(k)");
            let h_k =
                crate::periodic::complex::bloch_matrix(&blocks.h0, &translations, k.cartesian)
                    .expect("H(k)");
            let eigen =
                crate::periodic::complex::generalized_hermitian_eigen(&h_k, &s_k).expect("bands");
            primitive_bands.extend(eigen.values);
        }
        primitive_bands.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let super_crystal = crate::periodic::supercell(&crystal, [2, 1, 1]).expect("supercell");
        let super_state = crate::generate_qvszp_scf_state(&parameters, &super_crystal, &options)
            .expect("supercell state");
        let super_shells = super_state.scc_potential.shells.clone();
        // Precondition: replica shells must carry EXACTLY the primitive basis
        // and EHT parameters — else the identity cannot hold.
        let nsh = primitive_shells.len();
        assert_eq!(super_shells.len(), 2 * nsh);
        for (index, shell) in super_shells.iter().enumerate() {
            let reference = &primitive_shells[index % nsh];
            let a = shell.h0_shell;
            let b = reference.h0_shell;
            for (label, x, y) in [
                ("level", a.level, b.level),
                ("wolfsberg", a.wolfsberg, b.wolfsberg),
                ("shpoly_element", a.shpoly_element, b.shpoly_element),
                ("shpoly_shell", a.shpoly_shell, b.shpoly_shell),
                ("covalent_radius", a.covalent_radius, b.covalent_radius),
                (
                    "hamiltonian_scale",
                    a.hamiltonian_scale,
                    b.hamiltonian_scale,
                ),
            ] {
                assert!(
                    (x - y).abs() < 1.0e-10,
                    "replica shell {label} differs at {index}: {x} vs {y}"
                );
            }
            for (x, y) in shell.coefficients.iter().zip(reference.coefficients.iter()) {
                assert!(
                    (x - y).abs() < 1.0e-10,
                    "replica shell coefficient differs at {index}: {x} vs {y}"
                );
            }
        }
        let super_gamma = build_periodic_band_matrices(
            &super_crystal,
            super_crystal.cell().expect("cell"),
            &super_shells,
            &[],
            &[],
            &options,
            PERIODIC_OVERLAP_CUTOFF,
        )
        .expect("supercell gamma");
        let super_eigen =
            crate::scf::generalized_symmetric_eigen(&super_gamma.h0, &super_gamma.raw_overlap)
                .expect("supercell bands");
        let mut super_bands = super_eigen.values.clone();
        super_bands.sort_by(|a, b| a.partial_cmp(b).unwrap());

        // DIAGNOSTIC: check the overlap spectrum identity separately (pins
        // whether the fold error is in S or in the EHT prefactor handling).
        {
            let identity = Matrix::identity(super_gamma.raw_overlap.nrows());
            let super_s =
                crate::scf::generalized_symmetric_eigen(&super_gamma.raw_overlap, &identity)
                    .expect("supercell S spectrum");
            let mut prim_s = Vec::new();
            for k in &grid {
                let s_k = crate::periodic::complex::bloch_matrix(
                    &blocks.raw_overlap,
                    &translations,
                    k.cartesian,
                )
                .expect("S(k)");
                let id_c = faer::Mat::<faer::c64>::from_fn(s_k.nrows(), s_k.ncols(), |i, j| {
                    if i == j {
                        faer::c64::new(1.0, 0.0)
                    } else {
                        faer::c64::new(0.0, 0.0)
                    }
                });
                let eig = crate::periodic::complex::generalized_hermitian_eigen(&s_k, &id_c)
                    .expect("S(k) spectrum");
                prim_s.extend(eig.values);
            }
            prim_s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mut sorted_super = super_s.values.clone();
            sorted_super.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mut worst_s = 0.0_f64;
            for (a, b) in prim_s.iter().zip(sorted_super.iter()) {
                worst_s = worst_s.max((a - b).abs());
            }
            eprintln!("k-fold S-spectrum worst deviation: {worst_s:.3e}");
        }

        // Block-circulant decomposition gate: the supercell (0,0) block must
        // equal the even-n1 primitive fold, the (0,1) block the odd-n1 fold,
        // for S, S̃, and H0. This is the assertion that caught the
        // image-pair diatomic-scaling bug (same-atom images wrongly took the
        // onsite unscaled branch — basis.rs onsite check).
        {
            let nao = blocks.raw_overlap[0].nrows();
            for (label, prim, sup) in [
                ("S", &blocks.raw_overlap, &super_gamma.raw_overlap),
                ("S~", &blocks.scaled_overlap, &super_gamma.scaled_overlap),
                ("H0", &blocks.h0, &super_gamma.h0),
            ] {
                let mut even = Matrix::zeros(nao, nao);
                let mut odd = Matrix::zeros(nao, nao);
                for (index, image) in blocks.images.iter().enumerate() {
                    if image.n[0].rem_euclid(2) == 0 {
                        even.add_assign(&prim[index]).unwrap();
                    } else {
                        odd.add_assign(&prim[index]).unwrap();
                    }
                }
                for i in 0..nao {
                    for j in 0..nao {
                        assert!(
                            (sup[(i, j)] - even[(i, j)]).abs() < 1.0e-12,
                            "{label} block-circulant even fold violated at ({i},{j})"
                        );
                        assert!(
                            (sup[(i, j + nao)] - odd[(i, j)]).abs() < 1.0e-12,
                            "{label} block-circulant odd fold violated at ({i},{j})"
                        );
                    }
                }
            }
        }

        assert_eq!(primitive_bands.len(), super_bands.len());
        for (index, (a, b)) in primitive_bands.iter().zip(super_bands.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1.0e-10,
                "k-fold identity violated at band {index}: primitive {a} vs supercell {b}"
            );
        }
    }

    /// A compact crystal's folded matrices must (a) differ from the bare
    /// molecular ones (images really contribute), (b) stay symmetric, and
    /// (c) be converged with respect to the image cutoff.
    #[test]
    fn periodic_band_matrices_image_contributions_and_cutoff_convergence() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = water();
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let generated = crate::generate_qvszp_scf_state(&parameters, &molecule, &options)
            .expect("molecular state");
        let shells = generated.scc_potential.shells.clone();

        let crystal = molecule.clone().with_cell(
            Lattice::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).expect("cell"),
        );
        let cell = crystal.cell().expect("cell");
        let band_30 =
            build_periodic_band_matrices(&crystal, cell, &shells, &[], &[], &options, 30.0)
                .expect("30");
        let band_45 =
            build_periodic_band_matrices(&crystal, cell, &shells, &[], &[], &options, 45.0)
                .expect("45");

        let no_derivs: Vec<Vec<[f64; 3]>> = Vec::new();
        let (molecular_raw, _, _, _) =
            build_overlap_matrices(&molecule, &shells, &no_derivs, &options).expect("molecular");

        let nao = molecular_raw.nrows();
        let mut max_image = 0.0_f64;
        let mut max_cutoff_delta = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                max_image =
                    max_image.max((band_30.raw_overlap[(i, j)] - molecular_raw[(i, j)]).abs());
                max_cutoff_delta = max_cutoff_delta
                    .max((band_45.raw_overlap[(i, j)] - band_30.raw_overlap[(i, j)]).abs())
                    .max((band_45.h0[(i, j)] - band_30.h0[(i, j)]).abs());
                assert!(
                    (band_30.raw_overlap[(i, j)] - band_30.raw_overlap[(j, i)]).abs() < 1.0e-14,
                    "folded overlap not symmetric"
                );
                assert!(
                    (band_30.h0[(i, j)] - band_30.h0[(j, i)]).abs() < 1.0e-14,
                    "folded H0 not symmetric"
                );
            }
        }
        assert!(
            max_image > 1.0e-6,
            "9-bohr crystal shows no image overlap ({max_image:.3e}) — test is vacuous"
        );
        assert!(
            max_cutoff_delta < 1.0e-12,
            "overlap image sum not converged between 30 and 45 bohr: {max_cutoff_delta:.3e}"
        );
    }

    /// Analytic-stress gate: the DIRECT band virial
    /// (`periodic_band_stress_direct`) matches central FD of the frozen-shell
    /// band energy `tr(P·H0_Γ) − tr(W·S_Γ)` under a single-component strain.
    /// The shells are built ONCE and only their centers (+ the lattice) are
    /// strained — CN / q-vSZP coefficients / shell levels stay frozen, so the
    /// FD isolates exactly the direct (center-motion + prefactor-radial) virial
    /// this function computes. Water's O carries s+p shells ⇒ same-atom
    /// self-image blocks are exercised; a compact triclinic cell makes the
    /// image contributions non-vacuous. Gaussian decay ⇒ regenerated-image FD
    /// is kink-free at the 20-bohr cutoff.
    #[test]
    fn periodic_band_stress_direct_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let base = water();
        let base_rows = [[6.5, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 6.7]];
        let cutoff = 20.0;
        // Frozen-shell reference: no derivative fold (default has it ON).
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;

        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };

        // Build the shells ONCE at ε = 0 (frozen CN / q-vSZP coefficients).
        let base_cell = Lattice::new(base_rows).expect("cell");
        let base_molecule = base.clone().with_cell(base_cell.clone());
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &base_molecule)
            .expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(&parameters, &base_molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(&parameters, &base_molecule).expect("charges");
        let base_shells = build_shell_basis(
            &parameters,
            &base_molecule,
            &basis_cn.values,
            &cn.values,
            &charges,
            &options,
        )
        .expect("shells");
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);

        // Fixed symmetric P and W (the virial is linear in both; the FD uses
        // the same ones, so any symmetric choice validates the derivative).
        let mut density = Matrix::zeros(nao, nao);
        let mut weighted = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in i..nao {
                let p = 0.1 * (((i * 7 + j * 5) % 11) as f64 - 5.0);
                let w = 0.05 * (((i * 3 + j * 13) % 7) as f64 - 3.0);
                density[(i, j)] = p;
                density[(j, i)] = p;
                weighted[(i, j)] = w;
                weighted[(j, i)] = w;
            }
        }

        let analytic = periodic_band_stress_direct(
            &base_molecule,
            &base_cell,
            &base_shells,
            &options,
            cutoff,
            &density,
            &weighted,
        )
        .expect("analytic band stress");

        // FD reference: strain the FROZEN shells' centers + lattice + molecule,
        // rebuild S_Γ / H0_Γ (no derivative fold), contract with fixed P, W.
        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let cell = Lattice::new([
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ])
            .expect("strained cell");
            let atoms: Vec<Atom> = base
                .atoms()
                .iter()
                .map(|a| Atom {
                    atomic_number: a.atomic_number,
                    position: strain_apply(eps, a.position),
                })
                .collect();
            let molecule = Molecule::new(atoms, base.total_charge())
                .expect("strained molecule")
                .with_cell(cell.clone());
            let shells: Vec<ShellBasis> = base_shells
                .iter()
                .map(|s| {
                    let mut shifted = s.clone();
                    shifted.center = strain_apply(eps, s.center);
                    shifted
                })
                .collect();
            let band =
                build_periodic_band_matrices(&molecule, &cell, &shells, &[], &[], &options, cutoff)
                    .expect("band matrices");
            let mut f = 0.0;
            for i in 0..nao {
                for j in 0..nao {
                    f += density[(i, j)] * band.h0[(i, j)]
                        - weighted[(i, j)] * band.raw_overlap[(i, j)];
                }
            }
            f
        };

        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let a = analytic[a_ax][b_ax];
                assert!(
                    (a - fd).abs() < 1.0e-6,
                    "band direct stress mismatch at ({a_ax},{b_ax}): analytic {a} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the band CN-LEVEL chain
    /// (`periodic_band_level_cn_stress`) matches central FD of `tr(P·H0_Γ)` under
    /// a SYNTHETIC linear shell-level response `level_s(ε) = level_s +
    /// (dlevel_s/dCN) Σ_αβ dCN_{A(s)}/dε_αβ ε_αβ`, the shells otherwise FROZEN —
    /// so the FD isolates exactly the level leg (`S_Γ` is level-independent). H0
    /// is rebuilt through the PRODUCTION builder at each perturbed level,
    /// validating the adjoint against the real assembly. Water's O (s+p)
    /// exercises same-atom pairs; the real `dlevel/dCN =
    /// shell_level_derivative_factor` is used (only `dCN/dε` is synthetic, gated
    /// elsewhere).
    #[test]
    fn periodic_band_level_cn_stress_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let base = water();
        let base_rows = [[6.5, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 6.7]];
        let cutoff = 20.0;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;

        let base_cell = Lattice::new(base_rows).expect("cell");
        let base_molecule = base.clone().with_cell(base_cell.clone());
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &base_molecule)
            .expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(&parameters, &base_molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(&parameters, &base_molecule).expect("charges");
        let base_shells = build_shell_basis(
            &parameters,
            &base_molecule,
            &basis_cn.values,
            &cn.values,
            &charges,
            &options,
        )
        .expect("shells");
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);

        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in i..nao {
                let p = 0.1 * (((i * 5 + j * 9) % 11) as f64 - 5.0);
                density[(i, j)] = p;
                density[(j, i)] = p;
            }
        }
        let cn_strain: Vec<[[f64; 3]; 3]> = (0..base.len())
            .map(|c| {
                let s = (c + 1) as f64;
                [
                    [0.11 * s, -0.04, 0.02],
                    [0.03, -0.07 * s, 0.05],
                    [-0.06, 0.08, 0.01 * s],
                ]
            })
            .collect();

        let analytic = periodic_band_level_cn_stress(
            &base_molecule,
            &base_cell,
            &base_shells,
            &options,
            cutoff,
            &density,
            &cn_strain,
        )
        .expect("analytic level stress");

        let base_levels: Vec<f64> = base_shells.iter().map(|s| s.h0_shell.level).collect();
        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let shells: Vec<ShellBasis> = base_shells
                .iter()
                .enumerate()
                .map(|(s, shell)| {
                    let mut pert = shell.clone();
                    let atom = shell.atom_index;
                    let mut d = 0.0;
                    for a in 0..3 {
                        for b in 0..3 {
                            d += shell.shell_level_derivative_factor
                                * cn_strain[atom][a][b]
                                * eps[a][b];
                        }
                    }
                    pert.h0_shell.level = base_levels[s] + d;
                    pert
                })
                .collect();
            let band = build_periodic_band_matrices(
                &base_molecule,
                &base_cell,
                &shells,
                &[],
                &[],
                &options,
                cutoff,
            )
            .expect("band matrices");
            let mut f = 0.0;
            for i in 0..nao {
                for j in 0..nao {
                    f += density[(i, j)] * band.h0[(i, j)];
                }
            }
            f
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let a = analytic[a_ax][b_ax];
                assert!(
                    (a - fd).abs() < 1.0e-7,
                    "band level-CN stress mismatch at ({a_ax},{b_ax}): analytic {a} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the band q-vSZP BASIS-COEFFICIENT CN chain (dcn leg,
    /// `periodic_band_basis_cn_stress`) matches central FD of `tr(P·H0_Γ) −
    /// tr(W·S_Γ)` under a SYNTHETIC linear coefficient response
    /// `coeff_s(ε) = coeff_s + dcoeff_dcn_s · (dCN_{A(s)}/dε · ε)` on BOTH the raw
    /// and H0 coefficient sets, positions FROZEN — so the FD isolates the
    /// basis-coeff CN leg. The overlap is bilinear in the coefficients, so the
    /// linear perturbation's central difference reproduces the `left_dcn +
    /// right_dcn` response exactly; H0 is rebuilt through the production builder.
    #[test]
    fn periodic_band_basis_cn_stress_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let base = water();
        let base_rows = [[6.5, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 6.7]];
        let cutoff = 20.0;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;

        let base_cell = Lattice::new(base_rows).expect("cell");
        let base_molecule = base.clone().with_cell(base_cell.clone());
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &base_molecule)
            .expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(&parameters, &base_molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(&parameters, &base_molecule).expect("charges");
        let base_shells = build_shell_basis(
            &parameters,
            &base_molecule,
            &basis_cn.values,
            &cn.values,
            &charges,
            &options,
        )
        .expect("shells");
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);

        let mut density = Matrix::zeros(nao, nao);
        let mut weighted = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in i..nao {
                let p = 0.1 * (((i * 5 + j * 9) % 11) as f64 - 5.0);
                let w = 0.05 * (((i * 3 + j * 7) % 7) as f64 - 3.0);
                density[(i, j)] = p;
                density[(j, i)] = p;
                weighted[(i, j)] = w;
                weighted[(j, i)] = w;
            }
        }
        let cn_strain: Vec<[[f64; 3]; 3]> = (0..base.len())
            .map(|c| {
                let s = (c + 1) as f64;
                [
                    [0.09 * s, -0.03, 0.02],
                    [0.04, -0.06 * s, 0.03],
                    [-0.05, 0.07, 0.015 * s],
                ]
            })
            .collect();

        let analytic = periodic_band_basis_strain_stress(
            &base_molecule,
            &base_cell,
            &base_shells,
            &options,
            cutoff,
            &density,
            &weighted,
            &cn_strain,
            None,
        )
        .expect("analytic basis stress");

        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let dcn: Vec<f64> = (0..base.len())
                .map(|c| {
                    let mut d = 0.0;
                    for a in 0..3 {
                        for b in 0..3 {
                            d += cn_strain[c][a][b] * eps[a][b];
                        }
                    }
                    d
                })
                .collect();
            let shells: Vec<ShellBasis> = base_shells
                .iter()
                .map(|shell| {
                    let mut pert = shell.clone();
                    let dc = dcn[shell.atom_index];
                    for k in 0..pert.coefficients.len() {
                        pert.coefficients[k] += pert.response.dcoeff_dcn[k] * dc;
                    }
                    for k in 0..pert.h0_response.coeff.len() {
                        pert.h0_response.coeff[k] += pert.h0_response.dcoeff_dcn[k] * dc;
                    }
                    pert
                })
                .collect();
            let band = build_periodic_band_matrices(
                &base_molecule,
                &base_cell,
                &shells,
                &[],
                &[],
                &options,
                cutoff,
            )
            .expect("band matrices");
            let mut f = 0.0;
            for i in 0..nao {
                for j in 0..nao {
                    f += density[(i, j)] * band.h0[(i, j)]
                        - weighted[(i, j)] * band.raw_overlap[(i, j)];
                }
            }
            f
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let a = analytic[a_ax][b_ax];
                assert!(
                    (a - fd).abs() < 1.0e-6,
                    "band basis-CN stress mismatch at ({a_ax},{b_ax}): analytic {a} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the DIRECT SCC charge-response (Mulliken) overlap
    /// stress (`periodic_charge_response_overlap_stress`) matches central FD of
    /// `−Σ_μν V^total_{shell(μ)} P_μν S_Γ(ε)_μν` with the shells FROZEN (centers +
    /// lattice strained, coefficients held) — so the FD isolates the direct
    /// (raw-overlap) leg of the charge response. An arbitrary per-shell potential
    /// stands in for `V^total` (which the assembly supplies, including γ4's
    /// `v_fourth`); the virial is linear in it. Water's O (s+p) exercises the
    /// asymmetric `V_l+V_r` off-diagonal weight and same-atom self-images.
    #[test]
    fn periodic_charge_response_overlap_stress_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let base = water();
        let base_rows = [[6.5, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 6.7]];
        let cutoff = 20.0;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;

        let base_cell = Lattice::new(base_rows).expect("cell");
        let base_molecule = base.clone().with_cell(base_cell.clone());
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &base_molecule)
            .expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(&parameters, &base_molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(&parameters, &base_molecule).expect("charges");
        let base_shells = build_shell_basis(
            &parameters,
            &base_molecule,
            &basis_cn.values,
            &cn.values,
            &charges,
            &options,
        )
        .expect("shells");
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);
        let nshell = base_shells.len();

        let shell_potential: Vec<f64> = (0..nshell)
            .map(|s| 0.2 * ((s % 5) as f64 - 2.0) + 0.1)
            .collect();
        let mut ao_potential = vec![0.0; nao];
        for (s, shell) in base_shells.iter().enumerate() {
            for k in 0..shell.ao_count {
                ao_potential[shell.ao_offset + k] = shell_potential[s];
            }
        }
        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in i..nao {
                let p = 0.1 * (((i * 7 + j * 3) % 11) as f64 - 5.0);
                density[(i, j)] = p;
                density[(j, i)] = p;
            }
        }

        let analytic = periodic_charge_response_overlap_stress(
            &base_molecule,
            &base_cell,
            &base_shells,
            cutoff,
            &density,
            &shell_potential,
        )
        .expect("analytic charge-response stress");

        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let cell = Lattice::new([
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ])
            .unwrap();
            let molecule = base.clone().with_cell(cell.clone());
            let shells: Vec<ShellBasis> = base_shells
                .iter()
                .map(|s| {
                    let mut shifted = s.clone();
                    shifted.center = strain_apply(eps, s.center);
                    shifted
                })
                .collect();
            let band =
                build_periodic_band_matrices(&molecule, &cell, &shells, &[], &[], &options, cutoff)
                    .expect("band matrices");
            let mut g = 0.0;
            for i in 0..nao {
                for j in 0..nao {
                    g -= ao_potential[i] * density[(i, j)] * band.raw_overlap[(i, j)];
                }
            }
            g
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let a = analytic[a_ax][b_ax];
                assert!(
                    (a - fd).abs() < 1.0e-6,
                    "charge-response overlap stress mismatch at ({a_ax},{b_ax}): \
                     analytic {a} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the BASIS-COEFFICIENT CN leg of the charge-response
    /// overlap stress (`periodic_charge_response_basis_cn_stress`) matches central
    /// FD of `−Σ_μν V^total_{shell(μ)} P_μν S_Γ(ε)_μν` under a SYNTHETIC linear raw
    /// coefficient response (`shell.coefficients += response.dcoeff_dcn·Δcn`,
    /// positions FROZEN) — isolating the basis-coeff CN leg of the Mulliken
    /// charge response. Only the RAW coefficients are perturbed (the Mulliken
    /// charge uses the raw overlap).
    #[test]
    fn periodic_charge_response_basis_cn_stress_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let base = water();
        let base_rows = [[6.5, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 6.7]];
        let cutoff = 20.0;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;

        let base_cell = Lattice::new(base_rows).expect("cell");
        let base_molecule = base.clone().with_cell(base_cell.clone());
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &base_molecule)
            .expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(&parameters, &base_molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(&parameters, &base_molecule).expect("charges");
        let base_shells = build_shell_basis(
            &parameters,
            &base_molecule,
            &basis_cn.values,
            &cn.values,
            &charges,
            &options,
        )
        .expect("shells");
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);
        let nshell = base_shells.len();

        let shell_potential: Vec<f64> = (0..nshell)
            .map(|s| 0.2 * ((s % 5) as f64 - 2.0) + 0.1)
            .collect();
        let mut ao_potential = vec![0.0; nao];
        for (s, shell) in base_shells.iter().enumerate() {
            for k in 0..shell.ao_count {
                ao_potential[shell.ao_offset + k] = shell_potential[s];
            }
        }
        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in i..nao {
                let p = 0.1 * (((i * 7 + j * 3) % 11) as f64 - 5.0);
                density[(i, j)] = p;
                density[(j, i)] = p;
            }
        }
        let cn_strain: Vec<[[f64; 3]; 3]> = (0..base.len())
            .map(|c| {
                let s = (c + 1) as f64;
                [
                    [0.09 * s, -0.03, 0.02],
                    [0.04, -0.06 * s, 0.03],
                    [-0.05, 0.07, 0.015 * s],
                ]
            })
            .collect();

        let analytic = periodic_charge_response_basis_strain_stress(
            &base_molecule,
            &base_cell,
            &base_shells,
            &options,
            cutoff,
            &density,
            &shell_potential,
            &cn_strain,
            None,
        )
        .expect("analytic charge-response basis stress");

        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let dcn: Vec<f64> = (0..base.len())
                .map(|c| {
                    let mut d = 0.0;
                    for a in 0..3 {
                        for b in 0..3 {
                            d += cn_strain[c][a][b] * eps[a][b];
                        }
                    }
                    d
                })
                .collect();
            let shells: Vec<ShellBasis> = base_shells
                .iter()
                .map(|shell| {
                    let mut pert = shell.clone();
                    let dc = dcn[shell.atom_index];
                    for k in 0..pert.coefficients.len() {
                        pert.coefficients[k] += pert.response.dcoeff_dcn[k] * dc;
                    }
                    pert
                })
                .collect();
            let band = build_periodic_band_matrices(
                &base_molecule,
                &base_cell,
                &shells,
                &[],
                &[],
                &options,
                cutoff,
            )
            .expect("band matrices");
            let mut g = 0.0;
            for i in 0..nao {
                for j in 0..nao {
                    g -= ao_potential[i] * density[(i, j)] * band.raw_overlap[(i, j)];
                }
            }
            g
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let a = analytic[a_ax][b_ax];
                assert!(
                    (a - fd).abs() < 1.0e-6,
                    "charge-response basis-CN stress mismatch at ({a_ax},{b_ax}): \
                     analytic {a} vs FD {fd}"
                );
            }
        }
    }

    /// UNRESTRICTED support gate: the SPIN-energy stress reuses the SAME
    /// charge-response overlap machinery. The g-xTB spin energy is
    /// `E_spin = ½ Σ_ll' m_l W_ll' m_l'` with the shell magnetization
    /// `m_l = Σ_{μ∈l,ν} (Pα−Pβ)_μν S_μν` (onsite `W`, no distance dependence), so
    /// its whole geometric derivative is `Σ_l V_spin_l dm_l/dε`
    /// (`V_spin = spin_potential`) — exactly the Mulliken response with the SPIN
    /// density `(Pα−Pβ)` and the spin potential in place of `P`,`V^total`. Thus
    /// `dE_spin/dε = −periodic_charge_response_overlap_stress((Pα−Pβ), V_spin)`
    /// (DIRECT leg). This gate feeds a spin density + block-local coupling and
    /// matches central FD of `E_spin(m(ε))`, confirming that the restricted path
    /// (total `P`,`W`) and the unrestricted spin channel go through one machinery.
    #[test]
    fn periodic_spin_energy_overlap_stress_matches_finite_differences() {
        use crate::formula::charge::{e_spin, spin_potential};
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let base = water();
        let base_rows = [[6.5, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 6.7]];
        let cutoff = 20.0;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;

        let base_cell = Lattice::new(base_rows).expect("cell");
        let base_molecule = base.clone().with_cell(base_cell.clone());
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &base_molecule)
            .expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(&parameters, &base_molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(&parameters, &base_molecule).expect("charges");
        let base_shells = build_shell_basis(
            &parameters,
            &base_molecule,
            &basis_cn.values,
            &cn.values,
            &charges,
            &options,
        )
        .expect("shells");
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);
        let nshell = base_shells.len();

        // Spin density (Pα−Pβ) — an arbitrary SYMMETRIC matrix.
        let mut spin_density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in i..nao {
                let v = 0.08 * (((i * 3 + j * 7) % 9) as f64 - 4.0);
                spin_density[(i, j)] = v;
                spin_density[(j, i)] = v;
            }
        }
        // Block-local (same-atom) symmetric spin coupling W (nshell²).
        let shell_atom: Vec<usize> = base_shells.iter().map(|s| s.atom_index).collect();
        let mut coupling = vec![0.0; nshell * nshell];
        for l in 0..nshell {
            for lp in 0..nshell {
                if shell_atom[l] == shell_atom[lp] {
                    coupling[l * nshell + lp] = 0.15 - 0.03 * ((l + lp) % 4) as f64;
                }
            }
        }
        // ao → shell map (for the shell magnetization Mulliken sum).
        let mut ao_shell = vec![0usize; nao];
        for (s, shell) in base_shells.iter().enumerate() {
            for k in 0..shell.ao_count {
                ao_shell[shell.ao_offset + k] = s;
            }
        }
        // Shell magnetization from a raw-overlap matrix S: m_l = Σ_{μ∈l,ν} spin_μν S_μν.
        let magnetization = |raw: &Matrix| -> Vec<f64> {
            let mut m = vec![0.0; nshell];
            for i in 0..nao {
                let l = ao_shell[i];
                for j in 0..nao {
                    m[l] += spin_density[(i, j)] * raw[(i, j)];
                }
            }
            m
        };

        // Base overlap → base magnetization → spin potential.
        let base_band = build_periodic_band_matrices(
            &base_molecule,
            &base_cell,
            &base_shells,
            &[],
            &[],
            &options,
            cutoff,
        )
        .expect("band");
        let m0 = magnetization(&base_band.raw_overlap);
        let v_spin = spin_potential(&m0, &coupling, nshell);

        // dE_spin/dε = −F, F = charge-response overlap stress with (spin, V_spin).
        let f = periodic_charge_response_overlap_stress(
            &base_molecule,
            &base_cell,
            &base_shells,
            cutoff,
            &spin_density,
            &v_spin,
        )
        .expect("spin overlap stress");

        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let e_spin_at = |eps: [[f64; 3]; 3]| -> f64 {
            let cell = Lattice::new([
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ])
            .unwrap();
            let molecule = base.clone().with_cell(cell.clone());
            let shells: Vec<ShellBasis> = base_shells
                .iter()
                .map(|s| {
                    let mut shifted = s.clone();
                    shifted.center = strain_apply(eps, s.center);
                    shifted
                })
                .collect();
            let band =
                build_periodic_band_matrices(&molecule, &cell, &shells, &[], &[], &options, cutoff)
                    .expect("band matrices");
            let m = magnetization(&band.raw_overlap);
            e_spin(&m, &coupling, nshell)
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (e_spin_at(ep) - e_spin_at(em)) / (2.0 * step);
                let analytic = -f[a_ax][b_ax];
                assert!(
                    (analytic - fd).abs() < 1.0e-6,
                    "spin-energy stress mismatch at ({a_ax},{b_ax}): analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the band basis-coefficient `dq_EEQ` leg
    /// (`periodic_band_basis_strain_stress` with `cn_strain = 0`,
    /// `q_strain = Some`) matches central FD of `tr(P·H0_Γ) − tr(W·S_Γ)` under a
    /// SYNTHETIC linear coefficient response driven by `dcoeff_dq` on BOTH coeff
    /// sets (positions frozen) — the `dq_EEQ` sibling of the item-11 `dcn` gate,
    /// now unblocked by the `dq_EEQ/dε` foundation (fed here as a synthetic
    /// `q_strain`).
    #[test]
    fn periodic_band_basis_q_stress_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let base = water();
        let base_rows = [[6.5, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 6.7]];
        let cutoff = 20.0;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let base_cell = Lattice::new(base_rows).expect("cell");
        let base_molecule = base.clone().with_cell(base_cell.clone());
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &base_molecule)
            .expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(&parameters, &base_molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(&parameters, &base_molecule).expect("charges");
        let base_shells = build_shell_basis(
            &parameters,
            &base_molecule,
            &basis_cn.values,
            &cn.values,
            &charges,
            &options,
        )
        .expect("shells");
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);

        let mut density = Matrix::zeros(nao, nao);
        let mut weighted = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in i..nao {
                let p = 0.1 * (((i * 5 + j * 9) % 11) as f64 - 5.0);
                let w = 0.05 * (((i * 3 + j * 7) % 7) as f64 - 3.0);
                density[(i, j)] = p;
                density[(j, i)] = p;
                weighted[(i, j)] = w;
                weighted[(j, i)] = w;
            }
        }
        let zero_cn = vec![[[0.0; 3]; 3]; base.len()];
        let q_strain: Vec<[[f64; 3]; 3]> = (0..base.len())
            .map(|c| {
                let s = (c + 1) as f64;
                [
                    [0.07 * s, -0.02, 0.03],
                    [0.05, -0.04 * s, 0.02],
                    [-0.03, 0.06, 0.02 * s],
                ]
            })
            .collect();

        let analytic = periodic_band_basis_strain_stress(
            &base_molecule,
            &base_cell,
            &base_shells,
            &options,
            cutoff,
            &density,
            &weighted,
            &zero_cn,
            Some(&q_strain),
        )
        .expect("analytic band dq stress");

        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let dq: Vec<f64> = (0..base.len())
                .map(|c| {
                    let mut d = 0.0;
                    for a in 0..3 {
                        for b in 0..3 {
                            d += q_strain[c][a][b] * eps[a][b];
                        }
                    }
                    d
                })
                .collect();
            let shells: Vec<ShellBasis> = base_shells
                .iter()
                .map(|shell| {
                    let mut pert = shell.clone();
                    let dc = dq[shell.atom_index];
                    for k in 0..pert.coefficients.len() {
                        pert.coefficients[k] += pert.response.dcoeff_dq[k] * dc;
                    }
                    for k in 0..pert.h0_response.coeff.len() {
                        pert.h0_response.coeff[k] += pert.h0_response.dcoeff_dq[k] * dc;
                    }
                    pert
                })
                .collect();
            let band = build_periodic_band_matrices(
                &base_molecule,
                &base_cell,
                &shells,
                &[],
                &[],
                &options,
                cutoff,
            )
            .expect("band matrices");
            let mut f = 0.0;
            for i in 0..nao {
                for j in 0..nao {
                    f += density[(i, j)] * band.h0[(i, j)]
                        - weighted[(i, j)] * band.raw_overlap[(i, j)];
                }
            }
            f
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let a = analytic[a_ax][b_ax];
                assert!(
                    (a - fd).abs() < 1.0e-6,
                    "band basis-dq stress mismatch at ({a_ax},{b_ax}): analytic {a} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the charge-response overlap basis-coefficient
    /// `dq_EEQ` leg (`periodic_charge_response_basis_strain_stress` with
    /// `cn_strain = 0`, `q_strain = Some`) matches central FD of `−Σ_μν
    /// V^total_{shell(μ)} P_μν S_Γ(ε)_μν` under a SYNTHETIC linear RAW-coefficient
    /// `dcoeff_dq` perturbation (positions frozen).
    #[test]
    fn periodic_charge_response_basis_q_stress_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let base = water();
        let base_rows = [[6.5, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 6.7]];
        let cutoff = 20.0;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let base_cell = Lattice::new(base_rows).expect("cell");
        let base_molecule = base.clone().with_cell(base_cell.clone());
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &base_molecule)
            .expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(&parameters, &base_molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(&parameters, &base_molecule).expect("charges");
        let base_shells = build_shell_basis(
            &parameters,
            &base_molecule,
            &basis_cn.values,
            &cn.values,
            &charges,
            &options,
        )
        .expect("shells");
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);
        let nshell = base_shells.len();

        let shell_potential: Vec<f64> = (0..nshell)
            .map(|s| 0.2 * ((s % 5) as f64 - 2.0) + 0.1)
            .collect();
        let mut ao_potential = vec![0.0; nao];
        for (s, shell) in base_shells.iter().enumerate() {
            for k in 0..shell.ao_count {
                ao_potential[shell.ao_offset + k] = shell_potential[s];
            }
        }
        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in i..nao {
                let p = 0.1 * (((i * 7 + j * 3) % 11) as f64 - 5.0);
                density[(i, j)] = p;
                density[(j, i)] = p;
            }
        }
        let zero_cn = vec![[[0.0; 3]; 3]; base.len()];
        let q_strain: Vec<[[f64; 3]; 3]> = (0..base.len())
            .map(|c| {
                let s = (c + 1) as f64;
                [
                    [0.07 * s, -0.02, 0.03],
                    [0.05, -0.04 * s, 0.02],
                    [-0.03, 0.06, 0.02 * s],
                ]
            })
            .collect();

        let analytic = periodic_charge_response_basis_strain_stress(
            &base_molecule,
            &base_cell,
            &base_shells,
            &options,
            cutoff,
            &density,
            &shell_potential,
            &zero_cn,
            Some(&q_strain),
        )
        .expect("analytic charge-response dq stress");

        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let dq: Vec<f64> = (0..base.len())
                .map(|c| {
                    let mut d = 0.0;
                    for a in 0..3 {
                        for b in 0..3 {
                            d += q_strain[c][a][b] * eps[a][b];
                        }
                    }
                    d
                })
                .collect();
            let shells: Vec<ShellBasis> = base_shells
                .iter()
                .map(|shell| {
                    let mut pert = shell.clone();
                    let dc = dq[shell.atom_index];
                    for k in 0..pert.coefficients.len() {
                        pert.coefficients[k] += pert.response.dcoeff_dq[k] * dc;
                    }
                    pert
                })
                .collect();
            let band = build_periodic_band_matrices(
                &base_molecule,
                &base_cell,
                &shells,
                &[],
                &[],
                &options,
                cutoff,
            )
            .expect("band matrices");
            let mut g = 0.0;
            for i in 0..nao {
                for j in 0..nao {
                    g -= ao_potential[i] * density[(i, j)] * band.raw_overlap[(i, j)];
                }
            }
            g
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let a = analytic[a_ax][b_ax];
                assert!(
                    (a - fd).abs() < 1.0e-6,
                    "charge-response basis-dq stress mismatch at ({a_ax},{b_ax}): \
                     analytic {a} vs FD {fd}"
                );
            }
        }
    }

    /// Gate for the folded raw-overlap strain-derivative primitive
    /// (`periodic_raw_overlap_strain_derivatives`): contracting `∂S_Γ/∂ε_αβ`
    /// with an arbitrary fixed weight `X` matches central FD of `Σ_ij X_ij
    /// S_Γ(ε)_ij` on FROZEN shells (centers + lattice strained, coefficients
    /// held). Validates the 9 folded matrices the MFX/AES overlap strains build
    /// on.
    #[test]
    fn periodic_raw_overlap_strain_derivatives_match_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let base = water();
        let base_rows = [[6.5, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 6.7]];
        let cutoff = 20.0;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let base_cell = Lattice::new(base_rows).expect("cell");
        let base_molecule = base.clone().with_cell(base_cell.clone());
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &base_molecule)
            .expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(&parameters, &base_molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(&parameters, &base_molecule).expect("charges");
        let base_shells = build_shell_basis(
            &parameters,
            &base_molecule,
            &basis_cn.values,
            &cn.values,
            &charges,
            &options,
        )
        .expect("shells");
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);

        // Arbitrary fixed weight X.
        let mut weight = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                weight[(i, j)] = 0.1 * (((i * 7 + j * 5) % 13) as f64 - 6.0);
            }
        }

        let deriv = periodic_raw_overlap_strain_derivatives(
            &base_molecule,
            &base_cell,
            &base_shells,
            cutoff,
        )
        .expect("overlap strain derivatives");

        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let contract_at = |eps: [[f64; 3]; 3]| -> f64 {
            let cell = Lattice::new([
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ])
            .unwrap();
            let molecule = base.clone().with_cell(cell.clone());
            let shells: Vec<ShellBasis> = base_shells
                .iter()
                .map(|s| {
                    let mut shifted = s.clone();
                    shifted.center = strain_apply(eps, s.center);
                    shifted
                })
                .collect();
            let band =
                build_periodic_band_matrices(&molecule, &cell, &shells, &[], &[], &options, cutoff)
                    .expect("band matrices");
            let mut acc = 0.0;
            for i in 0..nao {
                for j in 0..nao {
                    acc += weight[(i, j)] * band.raw_overlap[(i, j)];
                }
            }
            acc
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (contract_at(ep) - contract_at(em)) / (2.0 * step);
                let mut analytic = 0.0;
                for i in 0..nao {
                    for j in 0..nao {
                        analytic += weight[(i, j)] * deriv[3 * a_ax + b_ax][(i, j)];
                    }
                }
                assert!(
                    (analytic - fd).abs() < 1.0e-6,
                    "overlap strain-derivative mismatch at ({a_ax},{b_ax}): \
                     analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// Gate for the folded raw-overlap BASIS-COEFFICIENT strain derivatives
    /// (`periodic_raw_overlap_basis_strain_derivatives`, `dcn`+`dq_EEQ` legs):
    /// contracting `∂S_Γ/∂ε_αβ` with an arbitrary `X` matches central FD of
    /// `Σ X·S_Γ` under a SYNTHETIC linear coefficient response (perturb the raw
    /// coefficients by `dcoeff_dcn·Δcn + dcoeff_dq·Δq`, positions frozen). This is
    /// the `∂S/∂ε` leg the MFX overlap channel and BOCORR dual density fold on top
    /// of the direct primitive.
    #[test]
    fn periodic_raw_overlap_basis_strain_derivatives_match_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let base = water();
        let base_rows = [[6.5, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 6.7]];
        let cutoff = 20.0;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let base_cell = Lattice::new(base_rows).expect("cell");
        let base_molecule = base.clone().with_cell(base_cell.clone());
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &base_molecule)
            .expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(&parameters, &base_molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(&parameters, &base_molecule).expect("charges");
        let base_shells = build_shell_basis(
            &parameters,
            &base_molecule,
            &basis_cn.values,
            &cn.values,
            &charges,
            &options,
        )
        .expect("shells");
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);

        let mut weight = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                weight[(i, j)] = 0.1 * (((i * 7 + j * 5) % 13) as f64 - 6.0);
            }
        }
        let cn_strain: Vec<[[f64; 3]; 3]> = (0..base.len())
            .map(|c| {
                let s = (c + 1) as f64;
                [
                    [0.09 * s, -0.03, 0.02],
                    [0.04, -0.06 * s, 0.03],
                    [-0.05, 0.07, 0.015 * s],
                ]
            })
            .collect();
        let q_strain: Vec<[[f64; 3]; 3]> = (0..base.len())
            .map(|c| {
                let s = (c + 1) as f64;
                [
                    [0.07 * s, -0.02, 0.03],
                    [0.05, -0.04 * s, 0.02],
                    [-0.03, 0.06, 0.02 * s],
                ]
            })
            .collect();

        let deriv = periodic_raw_overlap_basis_strain_derivatives(
            &base_molecule,
            &base_cell,
            &base_shells,
            &options,
            cutoff,
            &cn_strain,
            Some(&q_strain),
        )
        .expect("basis overlap strain derivatives");

        let contract_at = |eps: [[f64; 3]; 3]| -> f64 {
            let dcn: Vec<f64> = (0..base.len())
                .map(|c| {
                    let mut d = 0.0;
                    for a in 0..3 {
                        for b in 0..3 {
                            d += cn_strain[c][a][b] * eps[a][b];
                        }
                    }
                    d
                })
                .collect();
            let dq: Vec<f64> = (0..base.len())
                .map(|c| {
                    let mut d = 0.0;
                    for a in 0..3 {
                        for b in 0..3 {
                            d += q_strain[c][a][b] * eps[a][b];
                        }
                    }
                    d
                })
                .collect();
            let shells: Vec<ShellBasis> = base_shells
                .iter()
                .map(|shell| {
                    let mut pert = shell.clone();
                    let c = shell.atom_index;
                    for k in 0..pert.coefficients.len() {
                        pert.coefficients[k] += pert.response.dcoeff_dcn[k] * dcn[c]
                            + pert.response.dcoeff_dq[k] * dq[c];
                    }
                    pert
                })
                .collect();
            let band = build_periodic_band_matrices(
                &base_molecule,
                &base_cell,
                &shells,
                &[],
                &[],
                &options,
                cutoff,
            )
            .expect("band matrices");
            let mut acc = 0.0;
            for i in 0..nao {
                for j in 0..nao {
                    acc += weight[(i, j)] * band.raw_overlap[(i, j)];
                }
            }
            acc
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (contract_at(ep) - contract_at(em)) / (2.0 * step);
                let mut analytic = 0.0;
                for i in 0..nao {
                    for j in 0..nao {
                        analytic += weight[(i, j)] * deriv[3 * a_ax + b_ax][(i, j)];
                    }
                }
                assert!(
                    (analytic - fd).abs() < 1.0e-6,
                    "basis overlap strain-derivative mismatch at ({a_ax},{b_ax}): \
                     analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the periodic MFX exchange stress. `mfx_energy_fock_gradient`
    /// contracts the (overlap, gamma) STRAIN derivatives into the 9 virial
    /// components (`γ_adjoint ⊙ ∂γ/∂ε + S_adjoint ⊙ ∂S/∂ε`); the overlap strain
    /// is the folded primitive (production MFX overlap = raw `S_Γ`, the scaling
    /// is identity), the gamma strain is the min-image
    /// `periodic_mfx_gamma_strain_derivatives`. FD-gated on FROZEN shells against
    /// `mfx_energy_fock_overlap(P, S_Γ(ε), γ_MFX(ε))` (both overlap and gamma
    /// rebuilt under strain). This is the DIRECT leg (frozen basis); the q-vSZP
    /// basis-coefficient overlap response folds on top.
    #[test]
    fn periodic_mfx_stress_matches_finite_differences() {
        use crate::formula::{mfx_energy_fock_gradient, mfx_energy_fock_overlap};
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let base = water();
        let base_rows = [[6.5, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 6.7]];
        let cutoff = 20.0;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let base_cell = Lattice::new(base_rows).expect("cell");
        let base_molecule = base.clone().with_cell(base_cell.clone());
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &base_molecule)
            .expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(&parameters, &base_molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(&parameters, &base_molecule).expect("charges");
        let base_shells = build_shell_basis(
            &parameters,
            &base_molecule,
            &basis_cn.values,
            &cn.values,
            &charges,
            &options,
        )
        .expect("shells");
        let ao_shell = build_ao_shell_map(&base_shells);
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);
        let view = parameters.gxtb();

        let base_band = build_periodic_band_matrices(
            &base_molecule,
            &base_cell,
            &base_shells,
            &[],
            &[],
            &options,
            cutoff,
        )
        .expect("band");
        let s_mfx = base_band.raw_overlap.clone();
        let (gamma_mfx, _) = crate::integrals::build_mfx_gamma(
            &view,
            &base_molecule,
            &base_shells,
            &ao_shell,
            &cn.values,
            false,
        )
        .expect("mfx gamma");

        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in i..nao {
                let p = 0.1 * (((i * 5 + j * 11) % 9) as f64 - 4.0);
                density[(i, j)] = p;
                density[(j, i)] = p;
            }
        }

        let ds = periodic_raw_overlap_strain_derivatives(
            &base_molecule,
            &base_cell,
            &base_shells,
            cutoff,
        )
        .expect("ds");
        let dgamma = crate::integrals::periodic_mfx_gamma_strain_derivatives(
            &view,
            &base_molecule,
            &base_shells,
            &ao_shell,
        )
        .expect("dgamma");
        let grad =
            mfx_energy_fock_gradient(&density, &s_mfx, &gamma_mfx, &ds, &dgamma).expect("mfx grad");

        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let cell = Lattice::new([
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ])
            .unwrap();
            let molecule = base.clone().with_cell(cell.clone());
            let shells: Vec<ShellBasis> = base_shells
                .iter()
                .map(|s| {
                    let mut sh = s.clone();
                    sh.center = strain_apply(eps, s.center);
                    sh
                })
                .collect();
            let band =
                build_periodic_band_matrices(&molecule, &cell, &shells, &[], &[], &options, cutoff)
                    .expect("band");
            let (gamma, _) = crate::integrals::build_mfx_gamma(
                &view, &molecule, &shells, &ao_shell, &cn.values, false,
            )
            .expect("gamma");
            mfx_energy_fock_overlap(&density, &band.raw_overlap, &gamma)
                .expect("mfx e")
                .energy
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let analytic = grad.gradient_components[3 * a_ax + b_ax];
                assert!(
                    (analytic - fd).abs() < 1.0e-6,
                    "MFX stress mismatch at ({a_ax},{b_ax}): analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the periodic BOCORR exchange stress (MFX
    /// sibling), on the PRODUCTION convention (the symmetric BOCORR dual): the symmetric Mulliken
    /// dual `P̃ = ½(P·S_Γ + S_Γ·P)` the SCF converges with, so
    /// `dP̃/dε = ½(P·dS + dS·P)` (`ofx_dual_density_overlap_derivatives`);
    /// the softmin kernel strain is
    /// `periodic_bocorr_kernel_strain_derivatives`. FD-gated on FROZEN
    /// shells against `bocorr_energy_fock_dual(½(P·S_Γ(ε) + S_Γ(ε)·P), κ(ε))`.
    /// (The former version tested the S·P·S sandwich, which no production
    /// path uses — the "latent inconsistency" of THEORY.md §10.2.)
    #[test]
    fn periodic_bocorr_stress_matches_finite_differences() {
        use crate::formula::{
            bocorr_energy_fock_dual, bocorr_energy_gradient, ofx_dual_density_overlap_derivatives,
            symmetric_dual_density,
        };
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let base = water();
        let base_rows = [[6.5, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 6.7]];
        let cutoff = 20.0;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let base_cell = Lattice::new(base_rows).expect("cell");
        let base_molecule = base.clone().with_cell(base_cell.clone());
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &base_molecule)
            .expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(&parameters, &base_molecule).expect("basis cn");
        let charges = eeqbc2025_basis_charges(&parameters, &base_molecule).expect("charges");
        let base_shells = build_shell_basis(
            &parameters,
            &base_molecule,
            &basis_cn.values,
            &cn.values,
            &charges,
            &options,
        )
        .expect("shells");
        let ao_shell = build_ao_shell_map(&base_shells);
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);
        let view = parameters.gxtb();

        let base_band = build_periodic_band_matrices(
            &base_molecule,
            &base_cell,
            &base_shells,
            &[],
            &[],
            &options,
            cutoff,
        )
        .expect("band");
        let s_gamma = base_band.raw_overlap.clone();
        let (kernel, _) = crate::integrals::build_bocorr_kernel(
            &view,
            &base_molecule,
            &base_shells,
            &ao_shell,
            false,
        )
        .expect("bocorr kernel");

        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in i..nao {
                let p = 0.1 * (((i * 5 + j * 11) % 9) as f64 - 4.0);
                density[(i, j)] = p;
                density[(j, i)] = p;
            }
        }

        let pdual = symmetric_dual_density(&density, &s_gamma).expect("pdual");
        let ds = periodic_raw_overlap_strain_derivatives(
            &base_molecule,
            &base_cell,
            &base_shells,
            cutoff,
        )
        .expect("ds");
        let dpdual = ofx_dual_density_overlap_derivatives(&density, &s_gamma, &ds).expect("dpdual");
        let dkernel = crate::integrals::periodic_bocorr_kernel_strain_derivatives(
            &view,
            &base_molecule,
            &base_shells,
            &ao_shell,
        )
        .expect("dkernel");
        let grad = bocorr_energy_gradient(&pdual, &kernel, &dpdual, &dkernel).expect("bocorr grad");

        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let cell = Lattice::new([
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ])
            .unwrap();
            // build_bocorr_kernel reads the ATOM positions (molecule.displacement),
            // so strain them too (unlike MFX gamma, which reads shell centers).
            let atoms: Vec<crate::molecule::Atom> = base
                .atoms()
                .iter()
                .map(|a| crate::molecule::Atom {
                    atomic_number: a.atomic_number,
                    position: strain_apply(eps, a.position),
                })
                .collect();
            let molecule = Molecule::new(atoms, base.total_charge())
                .unwrap()
                .with_cell(cell.clone());
            let shells: Vec<ShellBasis> = base_shells
                .iter()
                .map(|s| {
                    let mut sh = s.clone();
                    sh.center = strain_apply(eps, s.center);
                    sh
                })
                .collect();
            let band =
                build_periodic_band_matrices(&molecule, &cell, &shells, &[], &[], &options, cutoff)
                    .expect("band");
            let (kernel, _) =
                crate::integrals::build_bocorr_kernel(&view, &molecule, &shells, &ao_shell, false)
                    .expect("kernel");
            let pdual = symmetric_dual_density(&density, &band.raw_overlap).expect("pdual");
            bocorr_energy_fock_dual(&pdual, &kernel)
                .expect("bocorr e")
                .energy
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let analytic = grad.gradient_components[3 * a_ax + b_ax];
                assert!(
                    (analytic - fd).abs() < 1.0e-6,
                    "BOCORR stress mismatch at ({a_ax},{b_ax}): analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the periodic AES MOMENT-VALUE strain leg
    /// (`aes_moment_value_stress_periodic`). At a FIXED synthetic density and a
    /// FIXED arbitrary multipole potential `V = ∂E/∂μ`, the moment-value energy
    /// `S(ε) = Σ_atom (V_dip·μ_dip + V_quad·μ_quad)` with the folded moments
    /// `μ(ε)` from `build_aes_atomic_multipoles` responds to strain purely
    /// through the moment integrals, so the analytic virial must equal `∂S/∂ε`.
    /// Frozen shells (centers strained, coefficients held) isolate the geometric
    /// leg — the coeff/charge/CN response channels ride their own foundations.
    /// The compact cell exercises the same-atom IMAGE contribution (KEPT by the
    /// self-image rule, unlike the force which skips every same-atom pair).
    #[test]
    fn periodic_aes_moment_value_stress_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let base = water();
        let base_rows = [[6.2, 0.0, 0.0], [0.3, 6.3, 0.0], [-0.2, 0.25, 6.1]];
        let base_cell = Lattice::new(base_rows).expect("cell");
        let base_molecule = base.clone().with_cell(base_cell.clone());
        let nat = base.len();
        let view = parameters.gxtb();
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &base_molecule)
            .expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(&parameters, &base_molecule).expect("basis cn");
        let eeq = eeqbc2025_basis_charges(&parameters, &base_molecule).expect("charges");
        let base_shells = build_shell_basis(
            &parameters,
            &base_molecule,
            &basis_cn.values,
            &cn.values,
            &eeq,
            &options,
        )
        .expect("shells");
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);
        let aes_parameters =
            build_aes_multipole_parameters(&base_molecule, &view).expect("aes parameters");

        // Fixed synthetic density and charges (frozen: isolate the geometric leg).
        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            density[(i, i)] = 0.6;
            if i + 1 < nao {
                density[(i, i + 1)] = 0.05;
                density[(i + 1, i)] = 0.05;
            }
        }
        let charges = vec![-0.6, 0.3, 0.3];
        // Fixed arbitrary AES potential V = ∂E/∂μ (symmetric quadrupole part).
        let mut dipole_potential = vec![[0.0; 3]; nat];
        let mut quadrupole_potential = vec![[[0.0; 3]; 3]; nat];
        for a in 0..nat {
            for x in 0..3 {
                dipole_potential[a][x] = 0.1 * ((a * 3 + x) as f64 - 3.0);
            }
            for r in 0..3 {
                for c in r..3 {
                    let v = 0.05 * ((a + r * 2 + c) as f64 - 2.0);
                    quadrupole_potential[a][r][c] = v;
                    quadrupole_potential[a][c][r] = v;
                }
            }
        }

        let analytic = aes_moment_value_stress_periodic(
            &base_molecule,
            &base_shells,
            &density,
            &dipole_potential,
            &quadrupole_potential,
        )
        .expect("analytic moment-value stress");

        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let cell = Lattice::new([
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ])
            .unwrap();
            let atoms: Vec<crate::molecule::Atom> = base
                .atoms()
                .iter()
                .map(|a| crate::molecule::Atom {
                    atomic_number: a.atomic_number,
                    position: strain_apply(eps, a.position),
                })
                .collect();
            let molecule = Molecule::new(atoms, base.total_charge())
                .unwrap()
                .with_cell(cell.clone());
            let shells: Vec<ShellBasis> = base_shells
                .iter()
                .map(|s| {
                    let mut sh = s.clone();
                    sh.center = strain_apply(eps, s.center);
                    sh
                })
                .collect();
            let cache = build_aes_moment_block_cache(&shells, Some(&cell)).expect("cache");
            let multipoles = build_aes_atomic_multipoles(
                &aes_parameters,
                &molecule,
                &shells,
                &cache,
                &density,
                &charges,
            )
            .expect("multipoles");
            let mut total = 0.0;
            for a in 0..nat {
                for x in 0..3 {
                    total += dipole_potential[a][x] * multipoles.dipoles[a][x];
                }
                for r in 0..3 {
                    for c in 0..3 {
                        total += quadrupole_potential[a][r][c] * multipoles.quadrupoles[a][r][c];
                    }
                }
            }
            total
        };
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let value = analytic[a_ax][b_ax];
                assert!(
                    (value - fd).abs() < 1.0e-6,
                    "AES moment-value stress mismatch at ({a_ax},{b_ax}): \
                     analytic {value} vs FD {fd}"
                );
            }
        }
    }
}
