// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;

#[derive(Clone, Debug, PartialEq)]
pub struct AcpResult {
    pub energy: f64,
    pub hamiltonian: Matrix,
    pub projector_overlap_adjoint: Matrix,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AcpGradientResult {
    pub energy: f64,
    pub hamiltonian: Matrix,
    pub projector_overlap_adjoint: Matrix,
    pub gradient_components: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AcpCartesianGradientResult {
    pub energy: f64,
    pub hamiltonian: Matrix,
    pub projector_overlap_adjoint: Matrix,
    pub gradient: Vec<[f64; 3]>,
}

pub fn acp_hamiltonian(projector_overlap: &Matrix) -> Result<Matrix> {
    let transpose = projector_overlap.transpose();
    transpose.mul(projector_overlap)
}

pub fn acp_hamiltonian_weighted(
    projector_overlap: &Matrix,
    projector_weights: &[f64],
) -> Result<Matrix> {
    validate_projector_weights(
        projector_overlap,
        projector_weights,
        "ACP weighted Hamiltonian",
    )?;
    use rayon::prelude::*;

    let nao = projector_overlap.ncols();
    let nproj = projector_overlap.nrows();
    let columns = projector_overlap.data();
    // ROW-PARALLEL, and the loop order is the reason it is bit-identical.
    //
    // The original nest was `projector` outer, then `mu`, then `nu`. For a
    // fixed element `(mu, nu)` its contributions were therefore accumulated in
    // increasing PROJECTOR order. Here `mu` becomes the outer (parallel) index
    // and `projector` the inner one, so each element still sums over
    // projectors in exactly that order — only independent rows are computed
    // concurrently, and a row is written by one thread. Nothing is reduced
    // across threads, so there is no ordering left to depend on the thread
    // count (`tests/thread_determinism.rs` is the arbiter).
    //
    // BOTH early exits are kept, and not as an optimization: skipping a zero
    // term is not the same as adding it, because `-0.0 + 0.0` is `+0.0`.
    // Dropping either `continue` would change the sign of a zero element.
    //
    // MEASURED (survey): this loop is `N^2.94` and was 137.07 s of
    // a 648-atom energy-only single point; with the memo above it runs once
    // per potential, and row-parallel it was projected 25.0 s -> 5.58 s.
    let mut data = vec![0.0_f64; nao * nao];
    data.par_chunks_mut(nao.max(1))
        .enumerate()
        .for_each(|(mu, row)| {
            for projector in 0..nproj {
                let weight = projector_weights[projector];
                if weight == 0.0 {
                    continue;
                }
                let left = columns[projector * nao + mu];
                if left == 0.0 {
                    continue;
                }
                let scale = weight * left;
                let right = &columns[projector * nao..projector * nao + nao];
                for (target, value) in row.iter_mut().zip(right.iter()) {
                    *target += scale * value;
                }
            }
        });
    Matrix::from_vec(nao, nao, data)
}

pub fn acp_hamiltonian_derivative(
    projector_overlap: &Matrix,
    projector_overlap_derivative: &Matrix,
) -> Result<Matrix> {
    validate_same_shape(
        projector_overlap,
        projector_overlap_derivative,
        "ACP projector-overlap derivative",
    )?;
    let left = projector_overlap_derivative
        .transpose()
        .mul(projector_overlap)?;
    let right = projector_overlap
        .transpose()
        .mul(projector_overlap_derivative)?;
    let mut out = left;
    out.add_assign(&right)?;
    Ok(out)
}

/// The ACP energy `Tr(P H^ACP)` for an ALREADY-BUILT Hamiltonian.
///
/// The SCC Fock path needs exactly two things from the ACP block: this
/// number, and `H^ACP` itself to add into the Fock. It does NOT need
/// `projector_overlap_adjoint` — only the gradient assembly does — yet
/// [`acp_energy_fock`] and [`acp_energy_fock_weighted`] build it on every
/// call, which on the SCC path meant two `nproj×nao × nao×nao` products and a
/// full `nao²` density transpose per cycle, all discarded.
///
/// `H^ACP` depends only on the projector overlap (and the weights), neither of
/// which moves during an SCF, so the SCC potential builds it once and calls
/// this. MEASURED: `acp_hamiltonian_weighted` is a single-threaded triple loop
/// scaling as `N^2.94` and was 137.07 s over 10 calls — 35 % — of a 648-atom
/// energy-only single point (survey).
///
/// **Bit-identity is structural, not luck.** The energy enters only through
/// `density.trace_product(hamiltonian)`, the same f64 words summed in the
/// same order; and the Hamiltonian the caller adds into the Fock is the same
/// matrix the per-cycle build produced, because that build is a deterministic
/// sequential loop over fixed inputs.
///
/// # Errors
/// A density whose shape does not match the Hamiltonian.
pub fn acp_energy_with_hamiltonian(hamiltonian: &Matrix, density: &Matrix) -> Result<f64> {
    if density.nrows() != hamiltonian.nrows() || density.ncols() != hamiltonian.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "ACP density/Hamiltonian contraction".to_string(),
            expected: format!("{}x{} density", hamiltonian.nrows(), hamiltonian.ncols()),
            actual: format!("{}x{} density", density.nrows(), density.ncols()),
        });
    }
    density.trace_product(hamiltonian)
}

pub fn acp_energy_fock(projector_overlap: &Matrix, density: &Matrix) -> Result<AcpResult> {
    let hamiltonian = acp_hamiltonian(projector_overlap)?;
    if density.nrows() != hamiltonian.nrows() || density.ncols() != hamiltonian.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "ACP density/Hamiltonian contraction".to_string(),
            expected: format!("{}x{} density", hamiltonian.nrows(), hamiltonian.ncols()),
            actual: format!("{}x{} density", density.nrows(), density.ncols()),
        });
    }
    let energy = density.trace_product(&hamiltonian)?;
    let mut projector_overlap_adjoint = projector_overlap.mul(density)?;
    projector_overlap_adjoint.add_assign(&projector_overlap.mul(&density.transpose())?)?;
    Ok(AcpResult {
        energy,
        hamiltonian,
        projector_overlap_adjoint,
    })
}

pub fn acp_energy_fock_weighted(
    projector_overlap: &Matrix,
    projector_weights: &[f64],
    density: &Matrix,
) -> Result<AcpResult> {
    let hamiltonian = acp_hamiltonian_weighted(projector_overlap, projector_weights)?;
    if density.nrows() != hamiltonian.nrows() || density.ncols() != hamiltonian.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "ACP weighted density/Hamiltonian contraction".to_string(),
            expected: format!("{}x{} density", hamiltonian.nrows(), hamiltonian.ncols()),
            actual: format!("{}x{} density", density.nrows(), density.ncols()),
        });
    }
    let energy = density.trace_product(&hamiltonian)?;
    let mut projector_overlap_adjoint = projector_overlap.mul(density)?;
    projector_overlap_adjoint.add_assign(&projector_overlap.mul(&density.transpose())?)?;
    for row in 0..projector_overlap_adjoint.nrows() {
        let weight = projector_weights[row];
        for col in 0..projector_overlap_adjoint.ncols() {
            projector_overlap_adjoint[(row, col)] *= weight;
        }
    }
    Ok(AcpResult {
        energy,
        hamiltonian,
        projector_overlap_adjoint,
    })
}

pub fn acp_energy_gradient(
    projector_overlap: &Matrix,
    density: &Matrix,
    projector_overlap_derivatives: &[Matrix],
) -> Result<AcpGradientResult> {
    let result = acp_energy_fock(projector_overlap, density)?;
    let gradient_components = acp_gradient_from_derivatives(
        &result.projector_overlap_adjoint,
        projector_overlap_derivatives,
    )?;
    Ok(AcpGradientResult {
        energy: result.energy,
        hamiltonian: result.hamiltonian,
        projector_overlap_adjoint: result.projector_overlap_adjoint,
        gradient_components,
    })
}

pub fn acp_energy_gradient_weighted(
    projector_overlap: &Matrix,
    projector_weights: &[f64],
    density: &Matrix,
    projector_overlap_derivatives: &[Matrix],
) -> Result<AcpGradientResult> {
    let result = acp_energy_fock_weighted(projector_overlap, projector_weights, density)?;
    let gradient_components = acp_gradient_from_derivatives(
        &result.projector_overlap_adjoint,
        projector_overlap_derivatives,
    )?;
    Ok(AcpGradientResult {
        energy: result.energy,
        hamiltonian: result.hamiltonian,
        projector_overlap_adjoint: result.projector_overlap_adjoint,
        gradient_components,
    })
}

pub fn acp_gradient_from_derivatives(
    projector_overlap_adjoint: &Matrix,
    projector_overlap_derivatives: &[Matrix],
) -> Result<Vec<f64>> {
    let mut gradients = Vec::with_capacity(projector_overlap_derivatives.len());
    for derivative in projector_overlap_derivatives {
        validate_same_shape(
            projector_overlap_adjoint,
            derivative,
            "ACP derivative contraction",
        )?;
        gradients.push(projector_overlap_adjoint.trace_product(derivative)?);
    }
    Ok(gradients)
}

pub fn acp_cartesian_gradient_from_derivatives(
    projector_overlap_adjoint: &Matrix,
    natoms: usize,
    projector_overlap_derivatives: &[Matrix],
) -> Result<Vec<[f64; 3]>> {
    let expected = natoms * 3;
    if projector_overlap_derivatives.len() != expected {
        return Err(GxtbError::DimensionMismatch {
            context: "ACP Cartesian derivative blocks".to_string(),
            expected: format!("{expected} derivative matrices"),
            actual: format!(
                "{} derivative matrices",
                projector_overlap_derivatives.len()
            ),
        });
    }

    let components =
        acp_gradient_from_derivatives(projector_overlap_adjoint, projector_overlap_derivatives)?;
    let mut gradient = vec![[0.0; 3]; natoms];
    for atom in 0..natoms {
        for axis in 0..3 {
            gradient[atom][axis] = components[3 * atom + axis];
        }
    }
    Ok(gradient)
}

pub fn acp_energy_cartesian_gradient(
    projector_overlap: &Matrix,
    density: &Matrix,
    natoms: usize,
    projector_overlap_derivatives: &[Matrix],
) -> Result<AcpCartesianGradientResult> {
    let result = acp_energy_fock(projector_overlap, density)?;
    let gradient = acp_cartesian_gradient_from_derivatives(
        &result.projector_overlap_adjoint,
        natoms,
        projector_overlap_derivatives,
    )?;
    Ok(AcpCartesianGradientResult {
        energy: result.energy,
        hamiltonian: result.hamiltonian,
        projector_overlap_adjoint: result.projector_overlap_adjoint,
        gradient,
    })
}

pub fn acp_energy_cartesian_gradient_weighted(
    projector_overlap: &Matrix,
    projector_weights: &[f64],
    density: &Matrix,
    natoms: usize,
    projector_overlap_derivatives: &[Matrix],
) -> Result<AcpCartesianGradientResult> {
    let result = acp_energy_fock_weighted(projector_overlap, projector_weights, density)?;
    let gradient = acp_cartesian_gradient_from_derivatives(
        &result.projector_overlap_adjoint,
        natoms,
        projector_overlap_derivatives,
    )?;
    Ok(AcpCartesianGradientResult {
        energy: result.energy,
        hamiltonian: result.hamiltonian,
        projector_overlap_adjoint: result.projector_overlap_adjoint,
        gradient,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct AcpHamiltonianGradientResult {
    pub hamiltonian: Matrix,
    pub projector_overlap_adjoint: Matrix,
    pub gradient_components: Vec<f64>,
}

/// Adjoint of `H = S_pv^T S_pv` with respect to the projector-overlap matrix.
/// This is the ACP gradient contraction for an arbitrary upstream
/// Hamiltonian/Fock adjoint.
pub fn acp_hamiltonian_adjoint(
    projector_overlap: &Matrix,
    hamiltonian_adjoint: &Matrix,
) -> Result<Matrix> {
    if hamiltonian_adjoint.nrows() != projector_overlap.ncols()
        || hamiltonian_adjoint.ncols() != projector_overlap.ncols()
    {
        return Err(GxtbError::DimensionMismatch {
            context: "ACP Hamiltonian adjoint".to_string(),
            expected: format!(
                "{}x{} adjoint",
                projector_overlap.ncols(),
                projector_overlap.ncols()
            ),
            actual: format!(
                "{}x{} adjoint",
                hamiltonian_adjoint.nrows(),
                hamiltonian_adjoint.ncols()
            ),
        });
    }
    let sym_adjoint = symmetrized_adjoint(hamiltonian_adjoint)?;
    projector_overlap.mul(&sym_adjoint)
}

/// Weighted variant for `H = S_pv^T W S_pv`, where `W` is diagonal in
/// projector space.
pub fn acp_hamiltonian_adjoint_weighted(
    projector_overlap: &Matrix,
    projector_weights: &[f64],
    hamiltonian_adjoint: &Matrix,
) -> Result<Matrix> {
    validate_projector_weights(
        projector_overlap,
        projector_weights,
        "ACP weighted Hamiltonian adjoint",
    )?;
    let mut adjoint = acp_hamiltonian_adjoint(projector_overlap, hamiltonian_adjoint)?;
    for row in 0..adjoint.nrows() {
        for col in 0..adjoint.ncols() {
            adjoint[(row, col)] *= projector_weights[row];
        }
    }
    Ok(adjoint)
}

pub fn acp_hamiltonian_potential_gradient(
    projector_overlap: &Matrix,
    hamiltonian_adjoint: &Matrix,
    projector_overlap_derivatives: &[Matrix],
) -> Result<AcpHamiltonianGradientResult> {
    let hamiltonian = acp_hamiltonian(projector_overlap)?;
    let projector_overlap_adjoint =
        acp_hamiltonian_adjoint(projector_overlap, hamiltonian_adjoint)?;
    let gradient_components =
        acp_gradient_from_derivatives(&projector_overlap_adjoint, projector_overlap_derivatives)?;
    Ok(AcpHamiltonianGradientResult {
        hamiltonian,
        projector_overlap_adjoint,
        gradient_components,
    })
}

pub fn acp_hamiltonian_potential_gradient_weighted(
    projector_overlap: &Matrix,
    projector_weights: &[f64],
    hamiltonian_adjoint: &Matrix,
    projector_overlap_derivatives: &[Matrix],
) -> Result<AcpHamiltonianGradientResult> {
    let hamiltonian = acp_hamiltonian_weighted(projector_overlap, projector_weights)?;
    let projector_overlap_adjoint = acp_hamiltonian_adjoint_weighted(
        projector_overlap,
        projector_weights,
        hamiltonian_adjoint,
    )?;
    let gradient_components =
        acp_gradient_from_derivatives(&projector_overlap_adjoint, projector_overlap_derivatives)?;
    Ok(AcpHamiltonianGradientResult {
        hamiltonian,
        projector_overlap_adjoint,
        gradient_components,
    })
}

fn symmetrized_adjoint(adjoint: &Matrix) -> Result<Matrix> {
    if !adjoint.is_square() {
        return Err(GxtbError::InvalidInput(
            "ACP Hamiltonian adjoint must be square".to_string(),
        ));
    }
    let transpose = adjoint.transpose();
    let mut out = adjoint.clone();
    out.add_assign(&transpose)?;
    Ok(out)
}

fn validate_projector_weights(
    projector_overlap: &Matrix,
    projector_weights: &[f64],
    context: &str,
) -> Result<()> {
    if projector_weights.len() != projector_overlap.nrows() {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!("{} projector weights", projector_overlap.nrows()),
            actual: format!("{} projector weights", projector_weights.len()),
        });
    }
    if let Some((index, value)) = projector_weights
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(GxtbError::InvalidInput(format!(
            "ACP projector weight {index} must be finite, got {value}"
        )));
    }
    Ok(())
}

fn validate_same_shape(left: &Matrix, right: &Matrix, context: &str) -> Result<()> {
    if left.nrows() != right.nrows() || left.ncols() != right.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!("{}x{}", left.nrows(), left.ncols()),
            actual: format!("{}x{}", right.nrows(), right.ncols()),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(lhs: f64, rhs: f64) -> bool {
        (lhs - rhs).abs() < 1.0e-10
    }

    /// The row-parallel weighted Hamiltonian is BITWISE the original
    /// single-threaded nest.
    ///
    /// The reference here is that nest, written out: `projector` outer, then
    /// `mu`, then `nu`, with both zero skips. Parallelizing over `mu` moves
    /// only which thread computes a row — for a fixed element the sum over
    /// projectors keeps its order — so the two must agree on every BIT, and
    /// `==` is the right assertion. A tolerance here would pass on a
    /// reduction that silently reordered the sum.
    ///
    /// The fixture is deliberately dense and asymmetric, with one zero weight
    /// and one zero column, so both `continue` arms are exercised: skipping a
    /// zero term is NOT the same as adding it, because `-0.0 + 0.0` is `+0.0`.
    #[test]
    fn the_row_parallel_weighted_hamiltonian_is_bitwise_the_sequential_nest() {
        let nproj = 7;
        let nao = 23;
        let mut projector_overlap = Matrix::zeros(nproj, nao);
        for projector in 0..nproj {
            for mu in 0..nao {
                // Deterministic, irrational-ish, and signed, so cancellation
                // is real and the summation order would show.
                let value = ((projector * 31 + mu * 17 + 3) as f64).sin()
                    * (1.0 + (projector as f64) * 0.25)
                    - 0.5;
                projector_overlap[(projector, mu)] = if projector == 2 { 0.0 } else { value };
            }
        }
        let mut weights = vec![0.0_f64; nproj];
        for (index, weight) in weights.iter_mut().enumerate() {
            *weight = if index == 4 {
                0.0
            } else {
                -0.75 + 0.3 * index as f64
            };
        }

        let mut reference = Matrix::zeros(nao, nao);
        for projector in 0..nproj {
            let weight = weights[projector];
            if weight == 0.0 {
                continue;
            }
            for mu in 0..nao {
                let left = projector_overlap[(projector, mu)];
                if left == 0.0 {
                    continue;
                }
                for nu in 0..nao {
                    reference[(mu, nu)] += weight * left * projector_overlap[(projector, nu)];
                }
            }
        }

        let produced = acp_hamiltonian_weighted(&projector_overlap, &weights).unwrap();
        let mut magnitude = 0.0_f64;
        for mu in 0..nao {
            for nu in 0..nao {
                magnitude = magnitude.max(reference[(mu, nu)].abs());
                assert_eq!(
                    produced[(mu, nu)].to_bits(),
                    reference[(mu, nu)].to_bits(),
                    "element ({mu}, {nu}) is {:.17e} but the sequential nest gives {:.17e}",
                    produced[(mu, nu)],
                    reference[(mu, nu)]
                );
            }
        }
        // Non-vacuity: an all-zero Hamiltonian would pass the equality above.
        assert!(
            magnitude > 1.0,
            "the fixture produced a Hamiltonian of magnitude {magnitude:.3e}; the bitwise \
             equality above would hold for a route that computed nothing"
        );
    }

    #[test]
    fn acp_hamiltonian_is_projector_overlap_normal_product() {
        let spv = Matrix::from_vec(2, 3, vec![1.0, 0.2, 0.0, 0.1, 0.0, 0.3]).unwrap();
        let h = acp_hamiltonian(&spv).unwrap();
        assert!(close(h[(0, 0)], 1.01));
        assert!(close(h[(0, 1)], 0.2));
        assert!(close(h[(2, 2)], 0.09));
        assert!(close(h[(0, 2)], 0.03));
    }

    #[test]
    fn acp_projector_adjoint_matches_finite_difference() {
        let spv = Matrix::from_vec(2, 2, vec![1.0, 0.2, 0.1, 0.3]).unwrap();
        let density = Matrix::from_vec(2, 2, vec![2.0, 0.4, 0.4, 1.0]).unwrap();
        let result = acp_energy_fock(&spv, &density).unwrap();
        let h = 1.0e-6;
        let mut plus = spv.clone();
        let mut minus = spv.clone();
        plus[(0, 1)] += h;
        minus[(0, 1)] -= h;
        let e_plus = acp_energy_fock(&plus, &density).unwrap().energy;
        let e_minus = acp_energy_fock(&minus, &density).unwrap().energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        assert!((finite_difference - result.projector_overlap_adjoint[(0, 1)]).abs() < 1.0e-7);
    }

    #[test]
    fn acp_energy_gradient_matches_finite_difference() {
        let spv = Matrix::from_vec(2, 2, vec![1.0, 0.2, 0.1, 0.3]).unwrap();
        let density = Matrix::from_vec(2, 2, vec![2.0, 0.4, 0.4, 1.0]).unwrap();
        let derivative = Matrix::from_vec(2, 2, vec![0.0, 0.2, -0.1, 0.0]).unwrap();
        let result =
            acp_energy_gradient(&spv, &density, std::slice::from_ref(&derivative)).unwrap();
        let h = 1.0e-6;
        let plus = Matrix::from_vec(
            2,
            2,
            spv.data()
                .iter()
                .zip(derivative.data().iter())
                .map(|(s, ds)| s + h * ds)
                .collect(),
        )
        .unwrap();
        let minus = Matrix::from_vec(
            2,
            2,
            spv.data()
                .iter()
                .zip(derivative.data().iter())
                .map(|(s, ds)| s - h * ds)
                .collect(),
        )
        .unwrap();
        let e_plus = acp_energy_fock(&plus, &density).unwrap().energy;
        let e_minus = acp_energy_fock(&minus, &density).unwrap().energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        assert!((finite_difference - result.gradient_components[0]).abs() < 1.0e-7);
    }

    #[test]
    fn acp_cartesian_gradient_matches_finite_difference_and_reports_values() {
        let spv = Matrix::from_vec(2, 2, vec![1.0, 0.2, 0.1, 0.3]).unwrap();
        let density = Matrix::from_vec(2, 2, vec![2.0, 0.4, 0.4, 1.0]).unwrap();
        let dx0 = Matrix::from_vec(2, 2, vec![0.0, 0.2, -0.1, 0.0]).unwrap();
        let zero = Matrix::zeros(2, 2);
        let derivatives = vec![
            dx0.clone(),
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero,
        ];
        let result = acp_energy_cartesian_gradient(&spv, &density, 2, &derivatives).unwrap();
        let h = 1.0e-6;
        let plus = Matrix::from_vec(
            2,
            2,
            spv.data()
                .iter()
                .zip(dx0.data().iter())
                .map(|(s, ds)| s + h * ds)
                .collect(),
        )
        .unwrap();
        let minus = Matrix::from_vec(
            2,
            2,
            spv.data()
                .iter()
                .zip(dx0.data().iter())
                .map(|(s, ds)| s - h * ds)
                .collect(),
        )
        .unwrap();
        let e_plus = acp_energy_fock(&plus, &density).unwrap().energy;
        let e_minus = acp_energy_fock(&minus, &density).unwrap().energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        println!(
            "acp_test energy={:.12} grad_atom0_x={:.12} fd_atom0_x={:.12}",
            result.energy, result.gradient[0][0], finite_difference
        );
        assert!((finite_difference - result.gradient[0][0]).abs() < 1.0e-7);
    }

    #[test]
    fn acp_weighted_hamiltonian_preserves_negative_levels() {
        let spv = Matrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 2.0]).unwrap();
        let h = acp_hamiltonian_weighted(&spv, &[-0.5, 0.25]).unwrap();
        assert!(close(h[(0, 0)], -0.5));
        assert!(close(h[(1, 1)], 1.0));
    }

    #[test]
    fn acp_weighted_gradient_matches_finite_difference() {
        let spv = Matrix::from_vec(2, 2, vec![1.0, 0.2, 0.1, 0.3]).unwrap();
        let weights = vec![-0.4, 0.7];
        let density = Matrix::from_vec(2, 2, vec![2.0, 0.4, 0.4, 1.0]).unwrap();
        let derivative = Matrix::from_vec(2, 2, vec![0.0, 0.2, -0.1, 0.0]).unwrap();
        let result = acp_energy_gradient_weighted(
            &spv,
            &weights,
            &density,
            std::slice::from_ref(&derivative),
        )
        .unwrap();
        let h = 1.0e-6;
        let plus = Matrix::from_vec(
            2,
            2,
            spv.data()
                .iter()
                .zip(derivative.data().iter())
                .map(|(s, ds)| s + h * ds)
                .collect(),
        )
        .unwrap();
        let minus = Matrix::from_vec(
            2,
            2,
            spv.data()
                .iter()
                .zip(derivative.data().iter())
                .map(|(s, ds)| s - h * ds)
                .collect(),
        )
        .unwrap();
        let e_plus = acp_energy_fock_weighted(&plus, &weights, &density)
            .unwrap()
            .energy;
        let e_minus = acp_energy_fock_weighted(&minus, &weights, &density)
            .unwrap()
            .energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        assert!((finite_difference - result.gradient_components[0]).abs() < 1.0e-7);
    }

    #[test]
    fn acp_hamiltonian_adjoint_matches_finite_difference() {
        let spv = Matrix::from_vec(2, 3, vec![0.4, -0.2, 0.1, 0.0, 0.3, -0.5]).unwrap();
        let upstream =
            Matrix::from_vec(3, 3, vec![0.2, -0.4, 0.1, 0.7, -0.3, 0.5, -0.2, 0.6, 0.9]).unwrap();
        let derivative =
            Matrix::from_vec(2, 3, vec![0.05, -0.01, 0.02, -0.03, 0.04, 0.01]).unwrap();
        let result =
            acp_hamiltonian_potential_gradient(&spv, &upstream, std::slice::from_ref(&derivative))
                .unwrap();
        let step = 1.0e-6;
        let plus = Matrix::from_vec(
            2,
            3,
            spv.data()
                .iter()
                .zip(derivative.data().iter())
                .map(|(s, ds)| s + step * ds)
                .collect(),
        )
        .unwrap();
        let minus = Matrix::from_vec(
            2,
            3,
            spv.data()
                .iter()
                .zip(derivative.data().iter())
                .map(|(s, ds)| s - step * ds)
                .collect(),
        )
        .unwrap();
        let h_plus = acp_hamiltonian(&plus).unwrap();
        let h_minus = acp_hamiltonian(&minus).unwrap();
        let fd = (upstream.trace_product(&h_plus).unwrap()
            - upstream.trace_product(&h_minus).unwrap())
            / (2.0 * step);
        assert!((fd - result.gradient_components[0]).abs() < 1.0e-9);
    }

    #[test]
    fn weighted_acp_hamiltonian_adjoint_matches_finite_difference() {
        let spv = Matrix::from_vec(2, 2, vec![0.3, -0.4, 0.2, 0.5]).unwrap();
        let weights = vec![-0.6, 0.8];
        let upstream = Matrix::from_vec(2, 2, vec![0.1, -0.7, 0.4, 0.2]).unwrap();
        let derivative = Matrix::from_vec(2, 2, vec![0.02, 0.03, -0.04, 0.01]).unwrap();
        let result = acp_hamiltonian_potential_gradient_weighted(
            &spv,
            &weights,
            &upstream,
            std::slice::from_ref(&derivative),
        )
        .unwrap();
        let step = 1.0e-6;
        let plus = Matrix::from_vec(
            2,
            2,
            spv.data()
                .iter()
                .zip(derivative.data().iter())
                .map(|(s, ds)| s + step * ds)
                .collect(),
        )
        .unwrap();
        let minus = Matrix::from_vec(
            2,
            2,
            spv.data()
                .iter()
                .zip(derivative.data().iter())
                .map(|(s, ds)| s - step * ds)
                .collect(),
        )
        .unwrap();
        let h_plus = acp_hamiltonian_weighted(&plus, &weights).unwrap();
        let h_minus = acp_hamiltonian_weighted(&minus, &weights).unwrap();
        let fd = (upstream.trace_product(&h_plus).unwrap()
            - upstream.trace_product(&h_minus).unwrap())
            / (2.0 * step);
        assert!((fd - result.gradient_components[0]).abs() < 1.0e-9);
    }
}
