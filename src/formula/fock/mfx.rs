// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! MFX (Mulliken-approximated Fock exchange): energy, Fock, and gradient kernels.

use super::*;

pub fn mfx_energy_fock_overlap(p: &Matrix, s: &Matrix, gamma: &Matrix) -> Result<MfxResult> {
    let n = p.nrows();
    if p.ncols() != n
        || s.nrows() != n
        || s.ncols() != n
        || gamma.nrows() != n
        || gamma.ncols() != n
    {
        return Err(GxtbError::DimensionMismatch {
            context: "mfx_energy_fock_overlap".to_string(),
            expected: "all matrices square with the same order".to_string(),
            actual: format!(
                "P {}x{}, S {}x{}, gamma {}x{}",
                p.nrows(),
                p.ncols(),
                s.nrows(),
                s.ncols(),
                gamma.nrows(),
                gamma.ncols()
            ),
        });
    }

    // Mulliken-approximated MFX exchange:
    //
    //   E = -1/16 sum_{ablk} P_ab S_al P_lk S_kb (g_ak + g_ab + g_lk + g_lb)
    //   K_ab = dE/dP_ab = -1/8 sum_{lk} S_al P_lk S_kb (g_ak + g_ab + g_lk + g_lb)
    //
    // The single-term K is already symmetric. Summing both the "left" and
    // "right" overlap contractions would double count the exchange operator
    // and energy by 2x; the reference K and energy pin the -1/16 energy /
    // single-term K normalization.
    // Large systems: the exact GEMM + Hadamard factorization of the quadruple
    // loops (O(n^3) instead of O(n^4)). `SP = S P`, `PS = (SP)ᵀ = P S`,
    // `SPS = S P S` (P, S symmetric). Verified against the loops term-by-term:
    //   K  = dE/dP    = -1/8 [ (SP∘G)·S + G∘SPS + S·(P∘G)·S + S·(PS∘G) ]
    //   bs = dE/dS    = -1/8 [ (P∘G)·SP + P·(G∘SP) + (G∘PS)·P + PS·(P∘G) ]
    //   bγ = dE/dγ    = -1/8 [ SP∘PS + P∘SPS ]
    //   E             =  1/2 Tr(P K)
    // (`∘` = Hadamard). The quadruple loop is O(n^4) and was the per-coordinate
    // hot spot in the MFX Hessian adjoint build (O(3N·n^4)); this makes it O(n^3).
    if n >= FAER_MFX_MIN_DIM {
        let sp = s.mul(p)?;
        let ps = sp.transpose();
        let sps = sp.mul(s)?;
        let pg = hadamard(p, gamma);

        let mut k = hadamard(&sp, gamma).mul(s)?;
        k.add_assign(&hadamard(gamma, &sps))?;
        k.add_assign(&s.mul(&pg)?.mul(s)?)?;
        k.add_assign(&s.mul(&hadamard(&ps, gamma))?)?;
        let k = k.scaled(-0.125);
        let energy = 0.5 * p.trace_product(&k)?;

        let mut bs = pg.mul(&sp)?;
        bs.add_assign(&p.mul(&hadamard(gamma, &sp))?)?;
        bs.add_assign(&hadamard(gamma, &ps).mul(p)?)?;
        bs.add_assign(&ps.mul(&pg)?)?;
        let bs = bs.scaled(-0.125);

        let mut bgamma = hadamard(&sp, &ps);
        bgamma.add_assign(&hadamard(p, &sps))?;
        let bgamma = bgamma.scaled(-0.125);

        return Ok(MfxResult {
            energy,
            fock: k,
            overlap_adjoint: bs,
            gamma_adjoint: bgamma,
        });
    }

    let mut energy = 0.0;
    let mut k = Matrix::zeros(n, n);
    let mut bs = Matrix::zeros(n, n);
    let mut bgamma = Matrix::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            for kk in 0..n {
                for l in 0..n {
                    let g = gamma[(i, kk)] + gamma[(i, j)] + gamma[(l, kk)] + gamma[(l, j)];
                    let pref = -0.0625 * p[(i, j)] * s[(i, l)] * p[(l, kk)] * s[(kk, j)];
                    energy += pref * g;
                    bgamma[(i, kk)] += pref;
                    bgamma[(i, j)] += pref;
                    bgamma[(l, kk)] += pref;
                    bgamma[(l, j)] += pref;
                }
            }
        }
    }

    for a in 0..n {
        for b in 0..n {
            for kk in 0..n {
                for l in 0..n {
                    let g = gamma[(a, kk)] + gamma[(a, b)] + gamma[(l, kk)] + gamma[(l, b)];
                    k[(a, b)] -= 0.125 * s[(a, l)] * p[(l, kk)] * s[(kk, b)] * g;
                }
            }
        }
    }

    for a in 0..n {
        for b in 0..n {
            for j in 0..n {
                for kk in 0..n {
                    let g = gamma[(a, kk)] + gamma[(a, j)] + gamma[(b, kk)] + gamma[(b, j)];
                    bs[(a, b)] -= 0.125 * p[(a, j)] * p[(b, kk)] * s[(kk, j)] * g;
                }
            }
        }
    }

    Ok(MfxResult {
        energy,
        fock: k,
        overlap_adjoint: bs,
        gamma_adjoint: bgamma,
    })
}

/// Smallest AO dimension at which the MFX energy/Fock build switches from the
/// exact quadruple loop to the GEMM + Hadamard factorization. Below this the
/// direct loops run, so small-system results stay bit-identical.
pub(crate) const FAER_MFX_MIN_DIM: usize = 64;

/// Elementwise (Hadamard) product of two equally sized matrices.
pub(crate) fn hadamard(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = a.clone();
    for i in 0..out.nrows() {
        for j in 0..out.ncols() {
            out[(i, j)] *= b[(i, j)];
        }
    }
    out
}

/// Lean MFX energy + Fock for the SCF cycle (no overlap/gamma adjoints).
///
/// Small systems delegate to [`mfx_energy_fock_overlap`] (bit-identical energy
/// and Fock); large systems evaluate the same contraction through dense GEMM:
///
/// ```text
/// K = -1/8 [ ((S P) o G) S  +  G o (S P S)  +  S (P o G) S  +  S ((P S) o G) ]
/// E = 1/2 Tr(P K)
/// ```
///
/// which is the exact factorization of the quadruple-loop kernel
/// `K_ab = -1/8 sum_lk S_al P_lk S_kb (g_ak + g_ab + g_lk + g_lb)` into
/// O(n^3) matrix products (`o` is the elementwise product).
pub fn mfx_energy_fock(p: &Matrix, s: &Matrix, gamma: &Matrix) -> Result<(f64, Matrix)> {
    let n = p.nrows();
    if n < FAER_MFX_MIN_DIM {
        let full = mfx_energy_fock_overlap(p, s, gamma)?;
        return Ok((full.energy, full.fock));
    }
    if p.ncols() != n
        || s.nrows() != n
        || s.ncols() != n
        || gamma.nrows() != n
        || gamma.ncols() != n
    {
        return Err(GxtbError::DimensionMismatch {
            context: "mfx_energy_fock".to_string(),
            expected: "all matrices square with the same order".to_string(),
            actual: format!(
                "P {}x{}, S {}x{}, gamma {}x{}",
                p.nrows(),
                p.ncols(),
                s.nrows(),
                s.ncols(),
                gamma.nrows(),
                gamma.ncols()
            ),
        });
    }

    let sp = s.mul(p)?;
    let sps = sp.mul(s)?;
    let ps = sp.transpose();

    let mut k = hadamard(&sp, gamma).mul(s)?;
    k.add_assign(&hadamard(gamma, &sps))?;
    k.add_assign(&s.mul(&hadamard(p, gamma))?.mul(s)?)?;
    k.add_assign(&s.mul(&hadamard(&ps, gamma))?)?;
    let k = k.scaled(-0.125);
    let energy = 0.5 * p.trace_product(&k)?;
    Ok((energy, k))
}

pub(crate) fn validate_mfx_post_scale(post_scale: &Matrix, n: usize, context: &str) -> Result<()> {
    if post_scale.nrows() != n || post_scale.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!("{n}x{n} MFX post-Hadamard scale matrix"),
            actual: format!("{}x{}", post_scale.nrows(), post_scale.ncols()),
        });
    }
    Ok(())
}

pub fn mfx_energy_fock_overlap_post_scaled(
    p: &Matrix,
    s: &Matrix,
    gamma: &Matrix,
    post_scale: &Matrix,
) -> Result<MfxResult> {
    let n = p.nrows();
    validate_mfx_post_scale(post_scale, n, "MFX post-Hadamard energy/Fock")?;

    let raw = mfx_energy_fock_overlap(p, s, gamma)?;
    let mut fock = raw.fock.clone();
    for i in 0..n {
        for j in 0..n {
            fock[(i, j)] *= post_scale[(i, j)];
        }
    }
    fock.symmetrize();

    let mut fock_adjoint = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            fock_adjoint[(i, j)] = 0.5 * p[(i, j)] * post_scale[(i, j)];
        }
    }
    let adjoint = mfx_fock_potential_adjoint(p, s, gamma, &fock_adjoint)?;
    let energy = 0.5 * p.trace_product(&fock)?;

    Ok(MfxResult {
        energy,
        fock,
        overlap_adjoint: adjoint.overlap_adjoint,
        gamma_adjoint: adjoint.gamma_adjoint,
    })
}
pub fn mfx_energy_fock_gradient(
    p: &Matrix,
    s: &Matrix,
    gamma: &Matrix,
    overlap_derivatives: &[Matrix],
    gamma_derivatives: &[Matrix],
) -> Result<MfxGradientResult> {
    let result = mfx_energy_fock_overlap(p, s, gamma)?;
    let ncomp = derivative_component_count(
        overlap_derivatives.len(),
        gamma_derivatives.len(),
        "MFX derivative components",
    )?;
    validate_matrix_derivatives(
        overlap_derivatives,
        ncomp,
        s.nrows(),
        s.ncols(),
        "MFX overlap",
    )?;
    validate_matrix_derivatives(
        gamma_derivatives,
        ncomp,
        gamma.nrows(),
        gamma.ncols(),
        "MFX gamma",
    )?;

    let mut gradient_components = vec![0.0; ncomp];
    for component in 0..ncomp {
        if let Some(derivative) = overlap_derivatives.get(component) {
            gradient_components[component] += result.overlap_adjoint.trace_product(derivative)?;
        }
        if let Some(derivative) = gamma_derivatives.get(component) {
            gradient_components[component] += result.gamma_adjoint.trace_product(derivative)?;
        }
    }

    Ok(MfxGradientResult {
        energy: result.energy,
        fock: result.fock,
        overlap_adjoint: result.overlap_adjoint,
        gamma_adjoint: result.gamma_adjoint,
        gradient_components,
    })
}

pub fn mfx_energy_fock_cartesian_gradient(
    p: &Matrix,
    s: &Matrix,
    gamma: &Matrix,
    natoms: usize,
    overlap_derivatives: &[Matrix],
    gamma_derivatives: &[Matrix],
) -> Result<MfxCartesianGradientResult> {
    let expected = natoms * 3;
    let actual = overlap_derivatives.len().max(gamma_derivatives.len());
    if actual != expected {
        return Err(GxtbError::DimensionMismatch {
            context: "MFX Cartesian derivative components".to_string(),
            expected: format!("{expected} derivative components"),
            actual: format!("{actual} derivative components"),
        });
    }

    let result = mfx_energy_fock_gradient(p, s, gamma, overlap_derivatives, gamma_derivatives)?;
    let mut gradient = vec![[0.0; 3]; natoms];
    for atom in 0..natoms {
        for axis in 0..3 {
            gradient[atom][axis] = result.gradient_components[3 * atom + axis];
        }
    }

    Ok(MfxCartesianGradientResult {
        energy: result.energy,
        fock: result.fock,
        overlap_adjoint: result.overlap_adjoint,
        gamma_adjoint: result.gamma_adjoint,
        gradient,
    })
}

pub fn mfx_energy_fock_gradient_post_scaled(
    p: &Matrix,
    s: &Matrix,
    gamma: &Matrix,
    post_scale: &Matrix,
    overlap_derivatives: &[Matrix],
    gamma_derivatives: &[Matrix],
) -> Result<MfxGradientResult> {
    let result = mfx_energy_fock_overlap_post_scaled(p, s, gamma, post_scale)?;
    let ncomp = derivative_component_count(
        overlap_derivatives.len(),
        gamma_derivatives.len(),
        "post-scaled MFX derivative components",
    )?;
    validate_matrix_derivatives(
        overlap_derivatives,
        ncomp,
        s.nrows(),
        s.ncols(),
        "post-scaled MFX overlap",
    )?;
    validate_matrix_derivatives(
        gamma_derivatives,
        ncomp,
        gamma.nrows(),
        gamma.ncols(),
        "post-scaled MFX gamma",
    )?;

    let mut gradient_components = vec![0.0; ncomp];
    for component in 0..ncomp {
        if let Some(derivative) = overlap_derivatives.get(component) {
            gradient_components[component] += result.overlap_adjoint.trace_product(derivative)?;
        }
        if let Some(derivative) = gamma_derivatives.get(component) {
            gradient_components[component] += result.gamma_adjoint.trace_product(derivative)?;
        }
    }

    Ok(MfxGradientResult {
        energy: result.energy,
        fock: result.fock,
        overlap_adjoint: result.overlap_adjoint,
        gamma_adjoint: result.gamma_adjoint,
        gradient_components,
    })
}

pub fn mfx_energy_fock_cartesian_gradient_post_scaled(
    p: &Matrix,
    s: &Matrix,
    gamma: &Matrix,
    post_scale: &Matrix,
    natoms: usize,
    overlap_derivatives: &[Matrix],
    gamma_derivatives: &[Matrix],
) -> Result<MfxCartesianGradientResult> {
    let expected = natoms * 3;
    let actual = overlap_derivatives.len().max(gamma_derivatives.len());
    if actual != expected {
        return Err(GxtbError::DimensionMismatch {
            context: "post-scaled MFX Cartesian derivative components".to_string(),
            expected: format!("{expected} derivative components"),
            actual: format!("{actual}"),
        });
    }

    let result = mfx_energy_fock_gradient_post_scaled(
        p,
        s,
        gamma,
        post_scale,
        overlap_derivatives,
        gamma_derivatives,
    )?;
    let mut gradient = vec![[0.0; 3]; natoms];
    for atom in 0..natoms {
        for axis in 0..3 {
            gradient[atom][axis] = result.gradient_components[3 * atom + axis];
        }
    }

    Ok(MfxCartesianGradientResult {
        energy: result.energy,
        fock: result.fock,
        overlap_adjoint: result.overlap_adjoint,
        gamma_adjoint: result.gamma_adjoint,
        gradient,
    })
}
pub fn mfx_fock_potential_adjoint(
    p: &Matrix,
    s: &Matrix,
    gamma: &Matrix,
    fock_adjoint: &Matrix,
) -> Result<MfxFockPotentialAdjointResult> {
    let n = p.nrows();
    if p.ncols() != n
        || s.nrows() != n
        || s.ncols() != n
        || gamma.nrows() != n
        || gamma.ncols() != n
        || fock_adjoint.nrows() != n
        || fock_adjoint.ncols() != n
    {
        return Err(GxtbError::DimensionMismatch {
            context: "MFX Fock-potential adjoint".to_string(),
            expected: "square P, S, gamma, and Fock-adjoint matrices with the same order"
                .to_string(),
            actual: format!(
                "P {}x{}, S {}x{}, gamma {}x{}, Kbar {}x{}",
                p.nrows(),
                p.ncols(),
                s.nrows(),
                s.ncols(),
                gamma.nrows(),
                gamma.ncols(),
                fock_adjoint.nrows(),
                fock_adjoint.ncols()
            ),
        });
    }

    // Differentiate the scalar adjoint contraction Kbar:K(P,S,gamma) at fixed
    // density.  The Fock operator is the single-term Mulliken kernel
    //   K_ab = -1/8 sum_lk S_al P_lk S_kb (g_ak + g_ab + g_lk + g_lb)
    // (already symmetric), so the adjoint differentiates exactly that kernel.
    let mut overlap_adjoint = Matrix::zeros(n, n);
    let mut gamma_adjoint = Matrix::zeros(n, n);

    for a in 0..n {
        for b in 0..n {
            let pref = -0.125 * fock_adjoint[(a, b)];
            if pref == 0.0 {
                continue;
            }

            for kk in 0..n {
                for l in 0..n {
                    let g = gamma[(a, kk)] + gamma[(a, b)] + gamma[(l, kk)] + gamma[(l, b)];
                    let contracted = pref * s[(a, l)] * p[(l, kk)] * s[(kk, b)];

                    overlap_adjoint[(a, l)] += pref * p[(l, kk)] * s[(kk, b)] * g;
                    overlap_adjoint[(kk, b)] += pref * s[(a, l)] * p[(l, kk)] * g;

                    gamma_adjoint[(a, kk)] += contracted;
                    gamma_adjoint[(a, b)] += contracted;
                    gamma_adjoint[(l, kk)] += contracted;
                    gamma_adjoint[(l, b)] += contracted;
                }
            }
        }
    }

    Ok(MfxFockPotentialAdjointResult {
        overlap_adjoint,
        gamma_adjoint,
    })
}

pub fn mfx_fock_potential_gradient(
    p: &Matrix,
    s: &Matrix,
    gamma: &Matrix,
    fock_adjoint: &Matrix,
    overlap_derivatives: &[Matrix],
    gamma_derivatives: &[Matrix],
) -> Result<MfxFockPotentialGradientResult> {
    let n = p.nrows();
    if p.ncols() != n
        || s.nrows() != n
        || s.ncols() != n
        || gamma.nrows() != n
        || gamma.ncols() != n
        || fock_adjoint.nrows() != n
        || fock_adjoint.ncols() != n
    {
        return Err(GxtbError::DimensionMismatch {
            context: "MFX Fock-potential gradient".to_string(),
            expected: "square P, S, gamma, and Fock-adjoint matrices with the same order"
                .to_string(),
            actual: format!(
                "P {}x{}, S {}x{}, gamma {}x{}, Kbar {}x{}",
                p.nrows(),
                p.ncols(),
                s.nrows(),
                s.ncols(),
                gamma.nrows(),
                gamma.ncols(),
                fock_adjoint.nrows(),
                fock_adjoint.ncols()
            ),
        });
    }

    let ncomp = derivative_component_count(
        overlap_derivatives.len(),
        gamma_derivatives.len(),
        "MFX Fock-potential derivative components",
    )?;
    validate_matrix_derivatives(
        overlap_derivatives,
        ncomp,
        s.nrows(),
        s.ncols(),
        "MFX Fock-potential overlap",
    )?;
    validate_matrix_derivatives(
        gamma_derivatives,
        ncomp,
        gamma.nrows(),
        gamma.ncols(),
        "MFX Fock-potential gamma",
    )?;

    let adjoint = mfx_fock_potential_adjoint(p, s, gamma, fock_adjoint)?;
    let mut gradient_components = vec![0.0; ncomp];
    for component in 0..ncomp {
        if let Some(derivative) = overlap_derivatives.get(component) {
            gradient_components[component] += adjoint.overlap_adjoint.trace_product(derivative)?;
        }
        if let Some(derivative) = gamma_derivatives.get(component) {
            gradient_components[component] += adjoint.gamma_adjoint.trace_product(derivative)?;
        }
    }

    Ok(MfxFockPotentialGradientResult {
        overlap_adjoint: adjoint.overlap_adjoint,
        gamma_adjoint: adjoint.gamma_adjoint,
        gradient_components,
    })
}

pub fn mfx_fock_potential_cartesian_gradient(
    p: &Matrix,
    s: &Matrix,
    gamma: &Matrix,
    fock_adjoint: &Matrix,
    natoms: usize,
    overlap_derivatives: &[Matrix],
    gamma_derivatives: &[Matrix],
) -> Result<MfxFockPotentialCartesianGradientResult> {
    let expected = natoms * 3;
    let actual = overlap_derivatives.len().max(gamma_derivatives.len());
    if actual != expected {
        return Err(GxtbError::DimensionMismatch {
            context: "MFX Fock-potential Cartesian derivative components".to_string(),
            expected: format!("{expected} derivative components"),
            actual: format!("{actual} derivative components"),
        });
    }

    let result = mfx_fock_potential_gradient(
        p,
        s,
        gamma,
        fock_adjoint,
        overlap_derivatives,
        gamma_derivatives,
    )?;
    let mut gradient = vec![[0.0; 3]; natoms];
    for atom in 0..natoms {
        for axis in 0..3 {
            gradient[atom][axis] = result.gradient_components[3 * atom + axis];
        }
    }
    Ok(MfxFockPotentialCartesianGradientResult { gradient })
}

pub fn mfx_gamma_distance_gradient(
    gamma_adjoint: &Matrix,
    dgamma_dr: &Matrix,
    atom_of_ao: &[usize],
    positions: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>> {
    let n = gamma_adjoint.nrows();
    if gamma_adjoint.ncols() != n || dgamma_dr.nrows() != n || dgamma_dr.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "MFX gamma gradient matrices".to_string(),
            expected: format!("{n}x{n} matrices"),
            actual: format!(
                "gamma adjoint {}x{}, dgamma/dr {}x{}",
                gamma_adjoint.nrows(),
                gamma_adjoint.ncols(),
                dgamma_dr.nrows(),
                dgamma_dr.ncols()
            ),
        });
    }
    if atom_of_ao.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "MFX AO-to-atom map".to_string(),
            expected: format!("{n} AO atom indices"),
            actual: format!("{} AO atom indices", atom_of_ao.len()),
        });
    }

    let mut gradient = vec![[0.0; 3]; positions.len()];
    for mu in 0..n {
        let atom_mu = atom_of_ao[mu];
        if atom_mu >= positions.len() {
            return Err(GxtbError::InvalidInput(format!(
                "AO {mu} references atom {atom_mu}, but only {} atoms were provided",
                positions.len()
            )));
        }
        for nu in 0..n {
            let atom_nu = atom_of_ao[nu];
            if atom_nu >= positions.len() {
                return Err(GxtbError::InvalidInput(format!(
                    "AO {nu} references atom {atom_nu}, but only {} atoms were provided",
                    positions.len()
                )));
            }
            if atom_mu == atom_nu {
                continue;
            }
            let rij = [
                positions[atom_mu][0] - positions[atom_nu][0],
                positions[atom_mu][1] - positions[atom_nu][1],
                positions[atom_mu][2] - positions[atom_nu][2],
            ];
            let r = (rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2]).sqrt();
            if r <= 1.0e-14 {
                continue;
            }
            let scale = gamma_adjoint[(mu, nu)] * dgamma_dr[(mu, nu)] / r;
            for (axis, value) in rij.iter().enumerate() {
                gradient[atom_mu][axis] += scale * value;
                gradient[atom_nu][axis] -= scale * value;
            }
        }
    }
    Ok(gradient)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symmetric(n: usize, seed: usize) -> Matrix {
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let v = (((i * 31 + j * 17 + seed * 7 + 3) % 23) as f64 - 11.0) * 0.02;
                m[(i, j)] = v;
                m[(j, i)] = v;
            }
        }
        m
    }

    /// Exact quadruple-loop reference (the `n < FAER_MFX_MIN_DIM` path), evaluated
    /// at a LARGE `n` to validate the O(n³) GEMM factorization of energy / Fock /
    /// overlap-adjoint / gamma-adjoint.
    fn loop_reference(p: &Matrix, s: &Matrix, gamma: &Matrix) -> (f64, Matrix, Matrix, Matrix) {
        let n = p.nrows();
        let mut energy = 0.0;
        let mut k = Matrix::zeros(n, n);
        let mut bs = Matrix::zeros(n, n);
        let mut bgamma = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                for kk in 0..n {
                    for l in 0..n {
                        let g = gamma[(i, kk)] + gamma[(i, j)] + gamma[(l, kk)] + gamma[(l, j)];
                        let pref = -0.0625 * p[(i, j)] * s[(i, l)] * p[(l, kk)] * s[(kk, j)];
                        energy += pref * g;
                        bgamma[(i, kk)] += pref;
                        bgamma[(i, j)] += pref;
                        bgamma[(l, kk)] += pref;
                        bgamma[(l, j)] += pref;
                    }
                }
            }
        }
        for a in 0..n {
            for b in 0..n {
                for kk in 0..n {
                    for l in 0..n {
                        let g = gamma[(a, kk)] + gamma[(a, b)] + gamma[(l, kk)] + gamma[(l, b)];
                        k[(a, b)] -= 0.125 * s[(a, l)] * p[(l, kk)] * s[(kk, b)] * g;
                    }
                }
            }
        }
        for a in 0..n {
            for b in 0..n {
                for j in 0..n {
                    for kk in 0..n {
                        let g = gamma[(a, kk)] + gamma[(a, j)] + gamma[(b, kk)] + gamma[(b, j)];
                        bs[(a, b)] -= 0.125 * p[(a, j)] * p[(b, kk)] * s[(kk, j)] * g;
                    }
                }
            }
        }
        (energy, k, bs, bgamma)
    }

    #[test]
    fn mfx_overlap_gemm_matches_quadruple_loop_at_large_dim() {
        let n = 70; // >= FAER_MFX_MIN_DIM => mfx_energy_fock_overlap takes the GEMM path
        assert!(n >= FAER_MFX_MIN_DIM);
        let p = symmetric(n, 1);
        let s = symmetric(n, 2);
        let gamma = symmetric(n, 3);
        let (e_ref, k_ref, bs_ref, bg_ref) = loop_reference(&p, &s, &gamma);
        let got = mfx_energy_fock_overlap(&p, &s, &gamma).unwrap();
        assert!(
            (got.energy - e_ref).abs() < 1.0e-9,
            "energy {} vs {}",
            got.energy,
            e_ref
        );
        let (mut max_k, mut max_bs, mut max_bg) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            for j in 0..n {
                max_k = max_k.max((got.fock[(i, j)] - k_ref[(i, j)]).abs());
                max_bs = max_bs.max((got.overlap_adjoint[(i, j)] - bs_ref[(i, j)]).abs());
                max_bg = max_bg.max((got.gamma_adjoint[(i, j)] - bg_ref[(i, j)]).abs());
            }
        }
        assert!(max_k < 1.0e-9, "fock max diff {max_k}");
        assert!(max_bs < 1.0e-9, "overlap_adjoint max diff {max_bs}");
        assert!(max_bg < 1.0e-9, "gamma_adjoint max diff {max_bg}");
    }
}
