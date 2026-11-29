// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Cross-geometry overlap of actual, photon-resolved molecular Floquet wavefunctions.
//! Assignment follows Kuhn (1955), DOI 10.1002/nav.3800020109. Occupied principal angles follow Bjoerck and Golub (1973), DOI 10.1090/S0025-5718-1973-0348991-3. Photon-shifted cross-AO matching is derived here.

use super::{FloquetOptions, FrozenFloquetModel, invalid, matched_columns};
use crate::formula::{diatomic::spherical_overlap_from_cartesian, moment_cgto_multi};
use crate::integrals::GeneratedSccPotential;
use crate::matrix::Matrix;
use crate::{
    GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Molecule, Result,
    generalized_symmetric_eigen,
};

pub struct BranchMatch {
    pub indices: Vec<usize>,
    pub photon_shifts: Vec<isize>,
    pub overlaps: Vec<f64>,
    pub minimum_subspace_overlap: f64,
    pub quasienergies: Vec<f64>,
}

fn cross_metric(left: &GeneratedSccPotential, right: &GeneratedSccPotential) -> Result<Matrix> {
    let mut cross = Matrix::zeros(left.overlap.nrows(), right.overlap.nrows());
    for l in &left.shells {
        let a = l.cartesian_functions(&l.coefficients);
        for r in &right.shells {
            let b = r.cartesian_functions(&r.coefficients);
            let mut cart = Matrix::zeros(a.len(), b.len());
            for (i, li) in a.iter().enumerate() {
                for (j, rj) in b.iter().enumerate() {
                    let mut integral = [0.];
                    moment_cgto_multi(li, rj, [0.; 3], &[[0, 0, 0]], &mut integral)?;
                    cart[(i, j)] = integral[0];
                }
            }
            let block =
                spherical_overlap_from_cartesian(&cart, l.angular_momentum, r.angular_momentum)?;
            for i in 0..block.nrows() {
                for j in 0..block.ncols() {
                    cross[(l.ao_offset + i, r.ao_offset + j)] = block[(i, j)];
                }
            }
        }
    }
    Ok(cross)
}

/// Match occupied branches between two molecular geometries with identical atom ordering.
/// The reported integer k applies to the right-hand candidate: q_unfolded = q_right + k*omega.
pub fn branch_overlap(
    calc: &GxtbCalculator,
    scf: &GeneratedScfOptions,
    left: (&Molecule, &GeneratedScfState),
    right: (&Molecule, &GeneratedScfState),
    options: &FloquetOptions,
) -> Result<BranchMatch> {
    between(calc, scf, left, right, options, None)
}

/// Compare the self-consistent periodic occupied states of two geometries in the same kernel.
pub fn scc_branch_overlap(
    calc: &GxtbCalculator,
    scf: &GeneratedScfOptions,
    left: (&Molecule, &GeneratedScfState),
    right: (&Molecule, &GeneratedScfState),
    opts: &super::scc::SccOptions,
) -> Result<BranchMatch> {
    between(calc, scf, left, right, &opts.drive, Some(opts))
}

fn between(
    calc: &GxtbCalculator,
    scf: &GeneratedScfOptions,
    left: (&Molecule, &GeneratedScfState),
    right: (&Molecule, &GeneratedScfState),
    options: &FloquetOptions,
    scc: Option<&super::scc::SccOptions>,
) -> Result<BranchMatch> {
    if left.0.len() != right.0.len()
        || !left
            .0
            .atoms()
            .iter()
            .zip(right.0.atoms())
            .all(|(a, b)| a.atomic_number == b.atomic_number)
    {
        return Err(invalid(
            "branch continuation requires the same atom ordering and atomic numbers",
        ));
    }
    let solve =
        |(mol, state): (&Molecule, &GeneratedScfState)| -> Result<(Vec<f64>, Matrix, bool)> {
            if let Some(opts) = scc {
                let result = super::scc::periodic_scc(calc, mol, scf, state, opts)?;
                let real =
                    super::scc_hessian::real_modes(&result.modes, state.overlap.nrows(), options)?;
                return Ok((result.quasienergies, real, result.converged));
            }
            let model = FrozenFloquetModel::from_state(calc, mol, scf, state)?;
            let (s, modes) = model.tracked_solution(options)?;
            let converged = s.converged();
            Ok((s.quasienergies, modes, converged))
        };
    let (_, cl, lc) = solve(left)?;
    let (energies, cr, rc) = solve(right)?;
    if !lc || !rc {
        return Err(invalid(
            "branch tracking requires converged Fourier cutoffs at both geometries",
        ));
    }
    let cross = cross_metric(&left.1.scc_potential, &right.1.scc_potential)?;
    let lmo = generalized_symmetric_eigen(&left.1.scf.fock, &left.1.overlap)?.vectors;
    let rmo = generalized_symmetric_eigen(&right.1.scf.fock, &right.1.overlap)?.vectors;
    let sm = lmo.transpose().mul(&cross)?.mul(&rmo)?;
    // States are normalized with the SCF diagonal regularizer. Their physical cross-geometry
    // overlap instead uses integrals of the actual basis functions, including both self norms.
    let physical_metric = |mo: &Matrix, state: &GeneratedScfState| -> Result<Matrix> {
        let mut raw = state.overlap.clone();
        for i in 0..raw.nrows() {
            raw[(i, i)] -= scf.overlap_diagonal_shift;
        }
        mo.transpose().mul(&raw)?.mul(mo)
    };
    match_blocks(
        &sm,
        &physical_metric(&lmo, left.1)?,
        &physical_metric(&rmo, right.1)?,
        &cl,
        &cr,
        &energies,
        options.omega,
    )
}

fn gram(modes: &Matrix, metric: &Matrix, indices: &[usize], shifts: &[isize]) -> Matrix {
    let n = metric.nrows();
    let sectors = modes.nrows() / n;
    let mut projected = Matrix::zeros(modes.nrows(), indices.len());
    for k in 0..sectors {
        for i in 0..n {
            for j in 0..n {
                for (b, &id) in indices.iter().enumerate() {
                    projected[(k * n + i, b)] += metric[(i, j)] * modes[(k * n + j, id)];
                }
            }
        }
    }
    let mut g = Matrix::zeros(indices.len(), indices.len());
    for a in 0..indices.len() {
        for b in 0..indices.len() {
            for k in 0..sectors {
                let other = k as isize + shifts[a] - shifts[b];
                if !(0..sectors as isize).contains(&other) {
                    continue;
                }
                for i in 0..n {
                    g[(a, b)] +=
                        modes[(k * n + i, indices[a])] * projected[(other as usize * n + i, b)];
                }
            }
        }
    }
    g
}

fn inverse_sqrt(g: &Matrix) -> Result<Matrix> {
    let eig = generalized_symmetric_eigen(g, &Matrix::identity(g.nrows()))?;
    if eig.values.iter().any(|v| *v < 1e-9) {
        return Err(invalid(
            "the physical Floquet wavefunction overlap is singular",
        ));
    }
    let mut scaled = eig.vectors.clone();
    for i in 0..g.nrows() {
        for j in 0..g.ncols() {
            scaled[(i, j)] /= eig.values[j].sqrt();
        }
    }
    scaled.mul(&eig.vectors.transpose())
}

fn match_blocks(
    sm: &Matrix,
    left_metric: &Matrix,
    right_metric: &Matrix,
    cl: &Matrix,
    cr: &Matrix,
    energies: &[f64],
    omega: f64,
) -> Result<BranchMatch> {
    let n = sm.nrows();
    let o = energies.len();
    let candidates_count = cr.ncols();
    let lg = gram(cl, left_metric, &(0..o).collect::<Vec<_>>(), &vec![0; o]);
    let rg = gram(
        cr,
        right_metric,
        &(0..candidates_count).collect::<Vec<_>>(),
        &vec![0; candidates_count],
    );
    let blocks = cl.nrows() / n;
    let mut projected = Matrix::zeros(blocks * n, candidates_count);
    for b in 0..blocks {
        for j in 0..n {
            for k in 0..n {
                for a in 0..candidates_count {
                    projected[(b * n + j, a)] += sm[(j, k)] * cr[(b * n + k, a)];
                }
            }
        }
    }
    let mut best = Matrix::zeros(o, candidates_count);
    let mut shifts = vec![vec![0isize; candidates_count]; o];
    let mut candidates = Vec::new();
    for shift in -(blocks as isize - 1)..blocks as isize {
        let mut overlap = Matrix::zeros(o, candidates_count);
        for b in 0..blocks {
            let translated = b as isize - shift;
            if !(0..blocks as isize).contains(&translated) {
                continue;
            }
            for j in 0..n {
                for a in 0..o {
                    for c in 0..candidates_count {
                        overlap[(a, c)] +=
                            cl[(b * n + j, a)] * projected[(translated as usize * n + j, c)];
                    }
                }
            }
        }
        for a in 0..o {
            for c in 0..candidates_count {
                let normalized = overlap[(a, c)].abs() / (lg[(a, a)] * rg[(c, c)]).sqrt();
                if normalized > best[(a, c)] {
                    best[(a, c)] = normalized;
                    shifts[a][c] = shift;
                }
            }
        }
        candidates.push(overlap);
    }
    let indices = matched_columns(&best);
    if indices.iter().any(|&j| j >= o) {
        return Err(invalid(
            "the continued occupied space changed its field-connected occupation; shorten the geometry step",
        ));
    }
    let photon_shifts: Vec<_> = (0..o).map(|a| shifts[a][indices[a]]).collect();
    let mut block = Matrix::zeros(o, o);
    for a in 0..o {
        for j in 0..o {
            block[(a, j)] =
                candidates[(photon_shifts[j] + blocks as isize - 1) as usize][(a, indices[j])];
        }
    }
    let right_gram = gram(cr, right_metric, &indices, &photon_shifts);
    let block = inverse_sqrt(&lg)?
        .mul(&block)?
        .mul(&inverse_sqrt(&right_gram)?)?;
    let minimum_subspace_overlap =
        generalized_symmetric_eigen(&block.transpose().mul(&block)?, &Matrix::identity(o))?.values
            [0]
        .max(0.)
        .sqrt();
    let overlaps = (0..o).map(|a| best[(a, indices[a])]).collect();
    let quasienergies = (0..o)
        .map(|a| energies[indices[a]] + photon_shifts[a] as f64 * omega)
        .collect();
    Ok(BranchMatch {
        indices,
        photon_shifts,
        overlaps,
        minimum_subspace_overlap,
        quasienergies,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbital_permutation_and_independent_photon_gauges() {
        let n = 3;
        let mut left = Matrix::zeros(5 * n, n);
        let mut right = Matrix::zeros(5 * n, n);
        for j in 0..n {
            left[(2 * n + j, j)] = 1.;
        }
        right[(n + 1, 0)] = -1.;
        right[(3 * n, 1)] = 1.;
        right[(2 * n + 2, 2)] = 1.;
        let matched = match_blocks(
            &Matrix::identity(n),
            &Matrix::identity(n),
            &Matrix::identity(n),
            &left,
            &right,
            &[-0.5 - 0.1, -0.8 + 0.1],
            0.1,
        )
        .unwrap();
        assert_eq!(matched.indices, [1, 0]);
        assert_eq!(matched.photon_shifts, [-1, 1]);
        assert_eq!(matched.overlaps, [1., 1.]);
        assert!((matched.quasienergies[0] + 0.8).abs() < 1e-14);
        assert!((matched.quasienergies[1] + 0.5).abs() < 1e-14);
        assert!((matched.minimum_subspace_overlap - 1.).abs() < 1e-14);
    }
}
