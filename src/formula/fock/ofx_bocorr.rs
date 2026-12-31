// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Onsite OFX and bond-order correction (BOCORR): dual densities, kernels, gradients.

use super::*;
use crate::jet::{LhsOps, Scalar};
use rayon::prelude::*;

/// `0.5 * c` hoisted out of the generic body below (design §1.2 `LhsOps`
/// pitfall): inside a body carrying `where f64: LhsOps<T>` rustc resolves an
/// `f64 * f64` product against the where-clause candidate `f64: Mul<T>`, so
/// parameter-only arithmetic must live in a non-generic helper. At `T = f64`
/// the association `(0.5 * coeff) * erfc(x)` is the original one bit for bit.
#[inline(always)]
fn half(c: f64) -> f64 {
    0.5 * c
}

/// Scalar helper for the exchange bond-order correction damping.
///
/// The Reference exposes BOCORR through `get_bocorr_kmatrix` and
/// `get_bocorr_derivs`; this helper is intentionally isolated and is not
/// folded into `gamma_mfx`.  It represents the erfc/exp radial form observed
/// in the `gbocorr` routines and is retained for future standalone BOCORR
/// reconstruction and derivative tests.
///
/// Value path genericized over [`Scalar`] (the generic charge value paths, the design notes
/// §1.3); bit-identical at `T = f64` (see the `legacy` test module). The
/// hand-written [`gbocorr_kernel_deriv_r`] / [`gbocorr_kernel_deriv2_r`] stay
/// `f64` and are the gate references. No guards, no kinks.
pub fn gbocorr_kernel<T: Scalar>(
    r: T,
    r0: f64,
    reference_distance: f64,
    coeff: f64,
    damping_scale: f64,
) -> T
where
    f64: LhsOps<T>,
{
    let x = damping_scale * (r - r0) / reference_distance;
    half(coeff) * x.erfc()
}

pub fn gbocorr_kernel_deriv_r(
    r: f64,
    r0: f64,
    reference_distance: f64,
    coeff: f64,
    damping_scale: f64,
) -> f64 {
    let x = damping_scale * (r - r0) / reference_distance;
    -coeff * damping_scale / (SQRT_PI * reference_distance) * (-x * x).exp()
}

/// Second radial derivative `∂²/∂r²` of the bond-order-correction damping kernel
/// `½ coeff·erfc(x)`, `x = s(r−r0)/d` (`s` = damping scale, `d` = reference
/// distance): with `f' = −coeff·s/(√π d)·e^{−x²}`,
/// `f'' = 2 coeff s² x/(√π d²)·e^{−x²}`. The radial geometry-kernel factor of the
/// bond-order-correction energy Hessian.
pub fn gbocorr_kernel_deriv2_r(
    r: f64,
    r0: f64,
    reference_distance: f64,
    coeff: f64,
    damping_scale: f64,
) -> f64 {
    let x = damping_scale * (r - r0) / reference_distance;
    2.0 * coeff * damping_scale * damping_scale * x
        / (SQRT_PI * reference_distance * reference_distance)
        * (-x * x).exp()
}

pub fn onsite_ofx_energy_fock(
    l_of: &[usize],
    pdual: &Matrix,
    lambda: &Matrix,
) -> Result<(f64, Matrix)> {
    Ok(onsite_ofx_energy_fock_adjoint(l_of, pdual, lambda)?.into_energy_fock())
}

pub fn dual_density_from_overlap(p: &Matrix, s: &Matrix) -> Result<Matrix> {
    s.mul(p)?.mul(s)
}

pub fn dual_density_from_overlap_derivative(p: &Matrix, s: &Matrix, ds: &Matrix) -> Result<Matrix> {
    let mut derivative = ds.mul(p)?.mul(s)?;
    derivative.add_assign(&s.mul(p)?.mul(ds)?)?;
    Ok(derivative)
}

pub fn dual_density_from_overlap_derivatives(
    p: &Matrix,
    s: &Matrix,
    overlap_derivatives: &[Matrix],
) -> Result<Vec<Matrix>> {
    let mut out = Vec::with_capacity(overlap_derivatives.len());
    for derivative in overlap_derivatives {
        out.push(dual_density_from_overlap_derivative(p, s, derivative)?);
    }
    Ok(out)
}

/// SI Eq. 156 dual valence density matrix for the onsite Fock exchange (OFX):
///   P̃_μν = ½ (P·S + S·P)_μν.
/// This is the symmetrized Mulliken-population dual, NOT the S·P·S sandwich used
/// by `dual_density_from_overlap` (that form is for the molecular MFX overlap
/// contraction, not the OFX). For symmetric P and S the diagonal coincides with
/// (S·P)_μμ, so the rotational (term-2) OFX contribution is unaffected by the
/// choice; only the κ≠λ (term-1) off-diagonal differs.
pub fn symmetric_dual_density(p: &Matrix, s: &Matrix) -> Result<Matrix> {
    let ps = p.mul(s)?;
    let sp = s.mul(p)?;
    let n = p.nrows();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = 0.5 * (ps[(i, j)] + sp[(i, j)]);
        }
    }
    Ok(out)
}

/// SI Eq. 157 AO Fock contribution for an OFX energy expressed through the
/// symmetric dual P̃ = ½(P·S + S·P). Given the dual-space Fock `v = ∂E/∂P̃`, the
/// chain rule ∂P̃_κλ/∂P_μν = ½(δ_κμ S_νλ + S_κμ δ_λν) yields the AO Fock
///   K_μν = ½ (S·V + V·S)_μν.
pub fn ofx_symmetric_dual_fock_to_ao(v: &Matrix, s: &Matrix) -> Result<Matrix> {
    let sv = s.mul(v)?;
    let vs = v.mul(s)?;
    let n = v.nrows();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = 0.5 * (sv[(i, j)] + vs[(i, j)]);
        }
    }
    Ok(out)
}

pub fn ofx_dual_density_overlap_derivative(p: &Matrix, s: &Matrix, ds: &Matrix) -> Result<Matrix> {
    if p.nrows() != p.ncols()
        || s.nrows() != s.ncols()
        || ds.nrows() != ds.ncols()
        || p.nrows() != s.nrows()
        || p.nrows() != ds.nrows()
    {
        return Err(GxtbError::DimensionMismatch {
            context: "OFX symmetric dual-density overlap derivative".to_string(),
            expected: "matching square P, S, and dS matrices".to_string(),
            actual: format!(
                "P {}x{}, S {}x{}, dS {}x{}",
                p.nrows(),
                p.ncols(),
                s.nrows(),
                s.ncols(),
                ds.nrows(),
                ds.ncols()
            ),
        });
    }
    let mut derivative = p.mul(ds)?;
    derivative.add_assign(&ds.mul(p)?)?;
    Ok(derivative.scaled(0.5))
}

pub fn ofx_dual_density_overlap_derivatives(
    p: &Matrix,
    s: &Matrix,
    overlap_derivatives: &[Matrix],
) -> Result<Vec<Matrix>> {
    let mut out = Vec::with_capacity(overlap_derivatives.len());
    for derivative in overlap_derivatives {
        out.push(ofx_dual_density_overlap_derivative(p, s, derivative)?);
    }
    Ok(out)
}

pub fn ofx_symv_work_vectors(pdual: &Matrix, s: &Matrix) -> Result<OfxSymvWorkVectors> {
    let n = pdual.nrows();
    if pdual.ncols() != n || s.nrows() != n || s.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "OFX symv work vectors".to_string(),
            expected: format!("{n}x{n} Pdual and overlap matrices"),
            actual: format!(
                "Pdual {}x{}, S {}x{}",
                pdual.nrows(),
                pdual.ncols(),
                s.nrows(),
                s.ncols()
            ),
        });
    }

    // One row of S per task: the rows are independent, each summed in index
    // order.
    let rows: Vec<(f64, f64)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let column: Vec<f64> = (0..n).map(|k| s[(k, i)]).collect();
            let mut sp_diag = 0.0;
            let mut sps_diag = 0.0;
            for j in 0..n {
                let s_ij = s[(i, j)];
                if s_ij == 0.0 {
                    continue;
                }
                sp_diag += s_ij * pdual[(j, i)];
                for (&p_jk, &s_ki) in pdual.data()[j * n..(j + 1) * n].iter().zip(&column) {
                    if p_jk == 0.0 {
                        continue;
                    }
                    sps_diag += s_ij * p_jk * s_ki;
                }
            }
            (sp_diag, sps_diag)
        })
        .collect();
    let pdual_diag = (0..n).map(|i| pdual[(i, i)]).collect();
    let (overlap_pdual_diag, overlap_pdual_overlap_diag) = rows.into_iter().unzip();

    Ok(OfxSymvWorkVectors {
        pdual_diag,
        overlap_pdual_diag,
        overlap_pdual_overlap_diag,
    })
}

pub fn gbocorr_pair_prefactor(scale_a: f64, scale_b: f64, global_prefactor: f64) -> f64 {
    global_prefactor * 0.5 * (scale_a + scale_b)
}

pub fn gbocorr_pair_radius(radius_a: f64, radius_b: f64) -> f64 {
    (radius_a * radius_b).sqrt()
}

pub fn bocorr_energy_fock_dual(pdual: &Matrix, kernel: &Matrix) -> Result<BocorrResult> {
    let n = pdual.nrows();
    if pdual.ncols() != n || kernel.nrows() != n || kernel.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "bocorr_energy_fock_dual".to_string(),
            expected: format!("{n}x{n} matrices"),
            actual: format!(
                "Pdual {}x{}, kernel {}x{}",
                pdual.nrows(),
                pdual.ncols(),
                kernel.nrows(),
                kernel.ncols()
            ),
        });
    }

    let mut energy = 0.0;
    let mut kdual = Matrix::zeros(n, n);
    let mut kernel_adjoint = Matrix::zeros(n, n);
    for row in 0..n {
        for col in 0..n {
            let bond_density = pdual[(row, col)];
            let pair_kernel = kernel[(row, col)];
            energy += 0.5 * pair_kernel * bond_density * bond_density;
            kdual[(row, col)] += pair_kernel * bond_density;
            kernel_adjoint[(row, col)] += 0.5 * bond_density * bond_density;
        }
    }
    kdual.symmetrize();
    kernel_adjoint.symmetrize();

    Ok(BocorrResult {
        energy,
        dual_fock: kdual,
        kernel_adjoint,
    })
}

pub fn bocorr_energy_fock_overlap(
    p: &Matrix,
    s: &Matrix,
    kernel: &Matrix,
) -> Result<(f64, Matrix)> {
    // BOCORR is a SANDWICHED enhancement of the Mulliken Fock-exchange gamma, not
    // a direct kat o (S P S) Hadamard. The reference folds -4*kat into the gamma
    // of the [gamma o (S P)] . S term of the symmetric MFX Fock build (SI Eq 153,
    // terms A and D). Carrying that through the -1/8 (staged + staged^T)
    // symmetrization yields the AO exchange contribution
    //   K = 1/2 ( [kat o (S P)] . S  +  S . [(P S) o kat] ),
    // with kat the atom-pair BOCORR kernel. The exchange energy is 1/2 Tr(P K).
    let n = p.nrows();
    let sp = s.mul(p)?;
    let ps = p.mul(s)?;
    let mut kat_sp = Matrix::zeros(n, n);
    let mut ps_kat = Matrix::zeros(n, n);
    for row in 0..n {
        for col in 0..n {
            kat_sp[(row, col)] = kernel[(row, col)] * sp[(row, col)];
            ps_kat[(row, col)] = ps[(row, col)] * kernel[(row, col)];
        }
    }
    // BOCORR uses only the two "bond" pairings (terms A,D of SI Eq 153). A V128
    // test of the full 4-term build (folding kat into all of Eq 153, adding
    // B: kat o (S P S) and C: S.(kat o P).S) OVERSHOOTS: cross_eval trace went
    // -1.2330 (2-term) -> -1.2551 (4-term) vs the reference -1.2376, and the O s-O p
    // off-diagonal worsened. The reference implementation's bocorr sits between the two (~21% toward
    // 4-term) -> the exact term subset needs a reference-behavior analysis of the reference implementation bocorr
    // Fock, not guess-and-check. 2-term is the closer, retained build.
    let left = kat_sp.mul(s)?; // term A: [kat o (S P)] . S
    let right = s.mul(&ps_kat)?; // term D: S . [(P S) o kat]
    let mut ao_fock = Matrix::zeros(n, n);
    for row in 0..n {
        for col in 0..n {
            ao_fock[(row, col)] = 0.5 * (left[(row, col)] + right[(row, col)]);
        }
    }
    let energy = 0.5 * p.trace_product(&ao_fock)?;
    Ok((energy, ao_fock))
}

pub fn bocorr_energy_gradient(
    pdual: &Matrix,
    kernel: &Matrix,
    pdual_derivatives: &[Matrix],
    kernel_derivatives: &[Matrix],
) -> Result<BocorrGradientResult> {
    let result = bocorr_energy_fock_dual(pdual, kernel)?;
    let ncomp = derivative_component_count(
        pdual_derivatives.len(),
        kernel_derivatives.len(),
        "BOCORR derivative components",
    )?;
    validate_matrix_derivatives(
        pdual_derivatives,
        ncomp,
        pdual.nrows(),
        pdual.ncols(),
        "BOCORR dual-density",
    )?;
    validate_matrix_derivatives(
        kernel_derivatives,
        ncomp,
        kernel.nrows(),
        kernel.ncols(),
        "BOCORR kernel",
    )?;

    let mut gradient_components = vec![0.0; ncomp];
    for component in 0..ncomp {
        if let Some(derivative) = pdual_derivatives.get(component) {
            gradient_components[component] += result.dual_fock.trace_product(derivative)?;
        }
        if let Some(derivative) = kernel_derivatives.get(component) {
            gradient_components[component] += result.kernel_adjoint.trace_product(derivative)?;
        }
    }

    Ok(BocorrGradientResult {
        energy: result.energy,
        dual_fock: result.dual_fock,
        kernel_adjoint: result.kernel_adjoint,
        gradient_components,
    })
}

pub fn bocorr_energy_cartesian_gradient(
    pdual: &Matrix,
    kernel: &Matrix,
    natoms: usize,
    pdual_derivatives: &[Matrix],
    kernel_derivatives: &[Matrix],
) -> Result<BocorrCartesianGradientResult> {
    let expected = natoms * 3;
    let actual = pdual_derivatives.len().max(kernel_derivatives.len());
    if actual != expected {
        return Err(GxtbError::DimensionMismatch {
            context: "BOCORR Cartesian derivative components".to_string(),
            expected: format!("{expected} derivative components"),
            actual: format!("{actual} derivative components"),
        });
    }

    let result = bocorr_energy_gradient(pdual, kernel, pdual_derivatives, kernel_derivatives)?;
    let mut gradient = vec![[0.0; 3]; natoms];
    for atom in 0..natoms {
        for axis in 0..3 {
            gradient[atom][axis] = result.gradient_components[3 * atom + axis];
        }
    }

    Ok(BocorrCartesianGradientResult {
        energy: result.energy,
        dual_fock: result.dual_fock,
        kernel_adjoint: result.kernel_adjoint,
        gradient,
    })
}

pub fn onsite_ofx_energy_fock_adjoint(
    l_of: &[usize],
    pdual: &Matrix,
    lambda: &Matrix,
) -> Result<OfxResult> {
    let n = l_of.len();
    if pdual.nrows() != n || pdual.ncols() != n || lambda.nrows() != n || lambda.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "onsite_ofx_energy_fock".to_string(),
            expected: format!("{n}x{n} matrices"),
            actual: format!(
                "Pdual {}x{}, Lambda {}x{}",
                pdual.nrows(),
                pdual.ncols(),
                lambda.nrows(),
                lambda.ncols()
            ),
        });
    }

    let mut energy = 0.0;
    let mut kdual = Matrix::zeros(n, n);
    let mut lambda_adjoint = Matrix::zeros(n, n);

    // g-xTB Eq. 43: off-diagonal dual-density Hadamard term.
    // A trace(Pdual * Lambda * Pdual) contribution is not part of g-xTB OFX;
    // it would double-count onsite exchange.
    //
    // V121: the off-diagonal Hadamard is block-diagonal in angular momentum l.
    // The reference implementation's onsite Fock exchange does NOT couple different-l shells (e.g.
    // s-p) through this term: with the cross-l term enabled rust's exchange
    // K(O s,O p) = -0.0236 vs the reference implementation K_true = -0.0016 (15x too large) and the
    // exchange energy is +0.0112 Eh off; restricting to l(k)==l(l) gives
    // K(O s,O p) = -0.0040 and halves the exchange-energy gap (+0.0046 Eh). This
    // matches "reference smaller than SI Eq.155 Term 1 gives". Set DIAG_OFX_CROSS_L=1
    // to restore the old (cross-l) behavior for A/B checks.
    let include_cross_l = crate::diagnostics::flag("DIAG_OFX_CROSS_L");
    for k in 0..n {
        for l in 0..n {
            if k == l {
                continue;
            }
            if !include_cross_l && l_of[k] != l_of[l] {
                continue;
            }
            energy += pdual[(k, l)] * lambda[(k, l)] * pdual[(k, l)];
            kdual[(k, l)] += 2.0 * lambda[(k, l)] * pdual[(k, l)];
            lambda_adjoint[(k, l)] += pdual[(k, l)] * pdual[(k, l)];
        }
    }

    // Rotational-invariance correction for p/d/f shells.
    // V158: DIAG_OFX_TERM2_SCALE multiplies this (term-2) correction to isolate its
    // onsite p-shell diagonal contribution from VSH/MFX when fitting against the
    // converged reference K_true (cross_eval_reference_density). 1.0 = production.
    let term2_scale: f64 = crate::diagnostics::env_parse_or("DIAG_OFX_TERM2_SCALE", 1.0);
    for k in 0..n {
        for l in 0..n {
            if l_of[k] == l_of[l] && (1..=3).contains(&l_of[k]) {
                let angular = l_of[k] as f64;
                let denom = 2.0 * angular + 1.0;
                let c = term2_scale
                    * if k == l {
                        (denom - 1.0) / denom
                    } else {
                        -1.0 / denom
                    };
                energy += c * pdual[(k, k)] * lambda[(k, l)] * pdual[(l, l)];
                kdual[(k, k)] += c * lambda[(k, l)] * pdual[(l, l)];
                kdual[(l, l)] += c * lambda[(k, l)] * pdual[(k, k)];
                lambda_adjoint[(k, l)] += c * pdual[(k, k)] * pdual[(l, l)];
            }
        }
    }

    Ok(OfxResult {
        energy,
        dual_fock: kdual,
        lambda_adjoint,
    })
}

pub fn onsite_ofx_energy_gradient(
    l_of: &[usize],
    pdual: &Matrix,
    lambda: &Matrix,
    pdual_derivatives: &[Matrix],
    lambda_derivatives: &[Matrix],
) -> Result<OfxGradientResult> {
    let result = onsite_ofx_energy_fock_adjoint(l_of, pdual, lambda)?;
    let ncomp = derivative_component_count(
        pdual_derivatives.len(),
        lambda_derivatives.len(),
        "OFX derivative components",
    )?;
    validate_matrix_derivatives(
        pdual_derivatives,
        ncomp,
        pdual.nrows(),
        pdual.ncols(),
        "OFX dual-density",
    )?;
    validate_matrix_derivatives(
        lambda_derivatives,
        ncomp,
        lambda.nrows(),
        lambda.ncols(),
        "OFX lambda",
    )?;

    let mut gradient_components = vec![0.0; ncomp];
    for component in 0..ncomp {
        if let Some(derivative) = pdual_derivatives.get(component) {
            gradient_components[component] += result.dual_fock.trace_product(derivative)?;
        }
        if let Some(derivative) = lambda_derivatives.get(component) {
            gradient_components[component] += result.lambda_adjoint.trace_product(derivative)?;
        }
    }

    Ok(OfxGradientResult {
        energy: result.energy,
        dual_fock: result.dual_fock,
        lambda_adjoint: result.lambda_adjoint,
        gradient_components,
    })
}

pub fn onsite_ofx_energy_cartesian_gradient(
    l_of: &[usize],
    pdual: &Matrix,
    lambda: &Matrix,
    natoms: usize,
    pdual_derivatives: &[Matrix],
    lambda_derivatives: &[Matrix],
) -> Result<OfxCartesianGradientResult> {
    let expected = natoms * 3;
    let actual = pdual_derivatives.len().max(lambda_derivatives.len());
    if actual != expected {
        return Err(GxtbError::DimensionMismatch {
            context: "OFX Cartesian derivative components".to_string(),
            expected: format!("{expected} derivative components"),
            actual: format!("{actual} derivative components"),
        });
    }

    let result =
        onsite_ofx_energy_gradient(l_of, pdual, lambda, pdual_derivatives, lambda_derivatives)?;
    let mut gradient = vec![[0.0; 3]; natoms];
    for atom in 0..natoms {
        for axis in 0..3 {
            gradient[atom][axis] = result.gradient_components[3 * atom + axis];
        }
    }

    Ok(OfxCartesianGradientResult {
        energy: result.energy,
        dual_fock: result.dual_fock,
        lambda_adjoint: result.lambda_adjoint,
        gradient,
    })
}

impl OfxResult {
    fn into_energy_fock(self) -> (f64, Matrix) {
        (self.energy, self.dual_fock)
    }
}

/// the generic charge value paths bit-identity reference (design §1.6(b)): the pre-genericization
/// `f64` body of [`gbocorr_kernel`], moved here VERBATIM, plus the 1000-point
/// `to_bits` comparison against the generic body instantiated at `T = f64`.
/// Delete in retiring the legacy dual numbers.
#[cfg(test)]
mod legacy {
    use crate::formula::special::erfc;

    pub(super) fn gbocorr_kernel(
        r: f64,
        r0: f64,
        reference_distance: f64,
        coeff: f64,
        damping_scale: f64,
    ) -> f64 {
        let x = damping_scale * (r - r0) / reference_distance;
        0.5 * coeff * erfc(x)
    }

    const GRID: usize = 1000;

    fn unit(i: usize) -> (f64, f64, f64) {
        let u = i as f64 / (GRID - 1) as f64;
        let v = (u * 0.618_033_988_749_895 * 37.0).fract();
        let w = (u * 0.414_213_562_373_095 * 53.0).fract();
        (u, v, w)
    }

    /// `r ∈ [0.2, 14]` bohr, bond reference distances `r0 ∈ [1, 5]` bohr,
    /// reference distances `d ∈ [1, 6]` bohr, damping scales `s ∈ [0.5, 6]`.
    #[test]
    fn gbocorr_kernel_is_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v, w) = unit(i);
            let r = 0.2 + 13.8 * u;
            let r0 = 1.0 + 4.0 * v;
            let reference_distance = 1.0 + 5.0 * w;
            let coeff = -1.5 + 3.0 * v;
            let damping_scale = 0.5 + 5.5 * w;
            let new = super::gbocorr_kernel(r, r0, reference_distance, coeff, damping_scale);
            let old = gbocorr_kernel(r, r0, reference_distance, coeff, damping_scale);
            assert_eq!(
                new.to_bits(),
                old.to_bits(),
                "gbocorr_kernel: bit drift at grid point {i}: generic {new:e} vs legacy {old:e}"
            );
        }
    }
}
