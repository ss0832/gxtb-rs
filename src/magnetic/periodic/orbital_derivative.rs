// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The projected orbital moment and its derivative with respect to a
//! lattice-periodic perturbation at fixed basis and metric.
//!
//! The occupied-block trace follows Ceresoli et al.
//! <https://doi.org/10.1103/PhysRevB.74.024408>. Its nuclear-moment
//! derivative is the converse response of Thonhauser et al.
//! <https://doi.org/10.1063/1.3216028>. The input must already include the
//! appropriate self-consistent Fock response if the Hamiltonian depends on
//! the density.

use crate::error::{GxtbError, Result};
use crate::magnetic::giao::SPEED_OF_LIGHT_AU;
use crate::periodic::complex::generalized_hermitian_eigen;
use faer::{Mat, c64};

/// A Bloch pencil and its Cartesian momentum derivatives at one point.
pub struct PeriodicMagneticBlochPoint<'a> {
    /// Fock matrix in Hartree.
    pub fock: &'a Mat<c64>,
    /// Dimensionless AO metric.
    pub overlap: &'a Mat<c64>,
    /// Cartesian derivatives with respect to momentum in inverse bohr.
    pub fock_momentum: &'a [Mat<c64>; 3],
    /// Cartesian derivatives of the metric with respect to momentum.
    pub overlap_momentum: &'a [Mat<c64>; 3],
    /// Cartesian connection `X` in bohr, with `dS/dk = i(X† - X)`.
    pub position: &'a [Mat<c64>; 3],
    /// Hermitian pair-midpoint angular momentum matrices in atomic units.
    pub angular_momentum: &'a [Mat<c64>; 3],
    /// Outside-basis contribution to the Berry metric,
    /// `Im_H <∂a w | (1-P_AO) | ∂b w>`, in cyclic Cartesian order.
    /// A complete finite model such as point-orbital tight binding can
    /// pass `None` because it has no corresponding complement.
    pub basis_curvature: Option<&'a [Mat<c64>; 3]>,
}

/// The fixed-metric directional perturbation of the Bloch pencil.
pub struct PeriodicMagneticBlochVariation<'a> {
    /// Total Fock derivative at the Bloch point.
    pub fock: &'a Mat<c64>,
    /// Cartesian momentum derivative of the total Fock derivative.
    pub fock_momentum: &'a [Mat<c64>; 3],
    /// Explicit derivative of the angular momentum input. For a nuclear
    /// dipole this includes the diamagnetic cross operator times `2c`.
    pub angular_momentum: &'a [Mat<c64>; 3],
    /// Directional derivative of the chemical potential in the insulating gap.
    pub chemical_potential: f64,
}

/// Projected orbital moment contribution at one Bloch point, before its
/// Brillouin-zone weight, spin multiplicity and inverse-volume factors.
#[derive(Debug)]
pub struct PeriodicMagneticBlochMoment {
    /// Orbital moment in atomic units.
    pub moment: [f64; 3],
    /// Directional derivative in atomic units per unit of the perturbation.
    pub derivative: Option<[f64; 3]>,
}

fn finite_matrix(matrix: &Mat<c64>, n: usize) -> bool {
    matrix.nrows() == n
        && matrix.ncols() == n
        && (0..n).all(|row| {
            (0..n).all(|col| {
                let value = matrix[(row, col)];
                value.re.is_finite() && value.im.is_finite()
            })
        })
}

fn require_hermitian(matrix: &Mat<c64>, n: usize) -> Result<()> {
    if !finite_matrix(matrix, n)
        || (0..n).any(|row| {
            (0..row + 1).any(|col| {
                let a = matrix[(row, col)];
                let b = matrix[(col, row)].conj();
                (a - b).norm() > 1e-10 * a.norm().max(b.norm()).max(1.0)
            })
        })
    {
        return Err(GxtbError::InvalidInput(
            "the periodic orbital moment requires finite Hermitian Bloch pencil and operator matrices of one dimension"
                .into(),
        ));
    }
    Ok(())
}

fn trace(matrix: &Mat<c64>) -> c64 {
    (0..matrix.nrows()).map(|i| matrix[(i, i)]).sum()
}

/// Evaluate a projected orbital moment and, optionally, its analytic
/// derivative at one Bloch point of an insulator. The metric and the basis
/// connection are independent of the directional perturbation. Only
/// occupied-to-virtual energy differences enter the response, including when
/// several occupied or several virtual levels coincide.
///
/// The angular momentum input supplies the local kinetic contribution
/// `-Tr(P L)/(2c)`. The `H - ε` self-circulation term is projected to the
/// provided AO space. The optional basis curvature completes the Berry
/// metric in the term weighted by `2(ε - μ)`.
pub fn projected_orbital_moment_at_k(
    point: &PeriodicMagneticBlochPoint<'_>,
    occupied: usize,
    chemical_potential: f64,
    variation: Option<&PeriodicMagneticBlochVariation<'_>>,
) -> Result<PeriodicMagneticBlochMoment> {
    let n = point.fock.nrows();
    if occupied == 0 || occupied >= n || !chemical_potential.is_finite() {
        return Err(GxtbError::InvalidInput(
            "the periodic orbital moment needs a finite chemical potential and occupied and empty bands"
                .into(),
        ));
    }
    for matrix in [point.fock, point.overlap]
        .into_iter()
        .chain(point.fock_momentum)
        .chain(point.overlap_momentum)
        .chain(point.angular_momentum)
    {
        require_hermitian(matrix, n)?;
    }
    if let Some(curvature) = point.basis_curvature {
        for matrix in curvature {
            require_hermitian(matrix, n)?;
        }
    }
    let i = c64::new(0.0, 1.0);
    for (x, ds) in point.position.iter().zip(point.overlap_momentum) {
        if !finite_matrix(x, n)
            || (0..n).any(|row| {
                (0..n).any(|col| {
                    let metric = ds[(row, col)];
                    let from_connection = i * (x[(col, row)].conj() - x[(row, col)]);
                    (metric - from_connection).norm()
                        > 1e-10 * metric.norm().max(from_connection.norm()).max(1.0)
                })
            })
        {
            return Err(GxtbError::InvalidInput(
                "the periodic orbital position connection must satisfy dS/dk = i(X† - X)".into(),
            ));
        }
    }
    if let Some(source) = variation {
        if !source.chemical_potential.is_finite() {
            return Err(GxtbError::InvalidInput(
                "the chemical potential variation must be finite".into(),
            ));
        }
        for matrix in [source.fock]
            .into_iter()
            .chain(source.fock_momentum)
            .chain(source.angular_momentum)
        {
            require_hermitian(matrix, n)?;
        }
    }
    let eigen = generalized_hermitian_eigen(point.fock, point.overlap)?;
    let energies = eigen.values;
    let coefficients = eigen.vectors;
    if !energies.iter().all(|x| x.is_finite())
        || chemical_potential - energies[occupied - 1] <= 1e-10
        || energies[occupied] - chemical_potential <= 1e-10
    {
        return Err(GxtbError::InvalidInput(
            "the periodic orbital moment requires a chemical potential strictly inside an insulating gap"
                .into(),
        ));
    }
    let empty = n - occupied;
    let project = |operator: &Mat<c64>| coefficients.adjoint() * operator * &coefficients;
    let oo = |matrix: &Mat<c64>| {
        matrix
            .as_ref()
            .submatrix(0, 0, occupied, occupied)
            .to_owned()
    };
    let vo = |matrix: &Mat<c64>| {
        matrix
            .as_ref()
            .submatrix(occupied, 0, empty, occupied)
            .to_owned()
    };
    let vv = |matrix: &Mat<c64>| {
        matrix
            .as_ref()
            .submatrix(occupied, occupied, empty, empty)
            .to_owned()
    };
    let denominator = |a: usize, o: usize| energies[o] - energies[occupied + a];
    let solve =
        |rhs: &Mat<c64>| Mat::from_fn(empty, occupied, |a, o| rhs[(a, o)] / denominator(a, o));
    let h_momentum = point.fock_momentum.each_ref().map(project);
    let s_momentum = point.overlap_momentum.each_ref().map(project);
    let x = point.position.each_ref().map(project);
    let angular = point.angular_momentum.each_ref().map(project);
    let basis_curvature = point
        .basis_curvature
        .map(|basis| basis.each_ref().map(project));
    // G H_o - H_v G = (dF/dk)_vo - (dS/dk)_vo H_o.
    let gradient: [Mat<c64>; 3] = std::array::from_fn(|axis| {
        Mat::from_fn(empty, occupied, |a, o| {
            (h_momentum[axis][(occupied + a, o)]
                - s_momentum[axis][(occupied + a, o)] * energies[o])
                / denominator(a, o)
        })
    });
    let covariant: [Mat<c64>; 3] = std::array::from_fn(|axis| {
        Mat::from_fn(empty, occupied, |a, o| {
            gradient[axis][(a, o)] - i * x[axis][(occupied + a, o)]
        })
    });
    let weighted: [Mat<c64>; 3] = std::array::from_fn(|axis| {
        Mat::from_fn(empty, occupied, |a, o| {
            covariant[axis][(a, o)]
                * (energies[occupied + a] + energies[o] - 2.0 * chemical_potential)
        })
    });
    let inverse_c = 1.0 / SPEED_OF_LIGHT_AU;
    let moment = std::array::from_fn(|axis| {
        let a = (axis + 1) % 3;
        let b = (axis + 2) % 3;
        let mut value = trace(&(covariant[a].adjoint() * &weighted[b])).im
            - 0.5 * trace(&oo(&angular[axis])).re;
        if let Some(basis) = &basis_curvature {
            for o in 0..occupied {
                value += 2.0 * (energies[o] - chemical_potential) * basis[axis][(o, o)].re;
            }
        }
        value * inverse_c
    });
    let derivative = variation.map(|source| {
        let delta_h = project(source.fock);
        let delta_h_o = oo(&delta_h);
        let delta_h_v = vv(&delta_h);
        let rotation_vo = solve(&vo(&delta_h));
        // Fixed metric. Keep a parallel frame within each group, leaving
        // the degenerate first-order Fock blocks as full matrices.
        let rotation = Mat::from_fn(n, n, |row, col| match (row < occupied, col < occupied) {
            (false, true) => rotation_vo[(row - occupied, col)],
            (true, false) => -rotation_vo[(col - occupied, row)].conj(),
            _ => c64::new(0.0, 0.0),
        });
        let frame = |a: &Mat<c64>| a * &rotation - &rotation * a;
        let delta_covariant: [Mat<c64>; 3] = std::array::from_fn(|axis| {
            let delta_hk = vo(&(project(&source.fock_momentum[axis]) + frame(&h_momentum[axis])));
            let delta_sk = vo(&frame(&s_momentum[axis]));
            // Differentiate both sides of the Sylvester equation, then
            // solve it with the same insulating denominator.
            let rhs = Mat::from_fn(empty, occupied, |a, o| {
                delta_hk[(a, o)] - delta_sk[(a, o)] * energies[o]
            }) - (vo(&s_momentum[axis]) + &gradient[axis]) * &delta_h_o
                + &delta_h_v * &gradient[axis];
            let delta_g = solve(&rhs);
            let delta_x = vo(&frame(&x[axis]));
            Mat::from_fn(empty, occupied, |a, o| {
                delta_g[(a, o)] - i * delta_x[(a, o)]
            })
        });
        std::array::from_fn(|axis| {
            let a = (axis + 1) % 3;
            let b = (axis + 2) % 3;
            let delta_weighted = Mat::from_fn(empty, occupied, |v, o| {
                delta_covariant[b][(v, o)]
                    * (energies[occupied + v] + energies[o] - 2.0 * chemical_potential)
                    - covariant[b][(v, o)] * (2.0 * source.chemical_potential)
            }) + &delta_h_v * &covariant[b]
                + &covariant[b] * &delta_h_o;
            let delta_angular = project(&source.angular_momentum[axis]) + frame(&angular[axis]);
            let mut value = trace(
                &(delta_covariant[a].adjoint() * &weighted[b]
                    + covariant[a].adjoint() * delta_weighted),
            )
            .im - 0.5 * trace(&oo(&delta_angular)).re;
            if let Some(basis) = &basis_curvature {
                let basis = &basis[axis];
                let delta_basis = frame(basis);
                value += 2.0 * trace(&(oo(basis) * &delta_h_o)).re;
                for o in 0..occupied {
                    value += 2.0
                        * ((energies[o] - chemical_potential) * delta_basis[(o, o)].re
                            - source.chemical_potential * basis[(o, o)].re);
                }
            }
            value * inverse_c
        })
    });
    Ok(PeriodicMagneticBlochMoment { moment, derivative })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hermitian(dimension: usize, seed: usize) -> Mat<c64> {
        Mat::from_fn(dimension, dimension, |row, col| {
            let r = 1 + row.min(col);
            let c = 1 + row.max(col);
            let x = (seed * r + c * c) as f64;
            c64::new(
                0.05 * x.sin(),
                0.07 * x.cos()
                    * match row.cmp(&col) {
                        std::cmp::Ordering::Less => 1.0,
                        std::cmp::Ordering::Equal => 0.0,
                        std::cmp::Ordering::Greater => -1.0,
                    },
            )
        })
    }

    #[test]
    fn degenerate_bloch_manifolds_match_the_finite_momentum_and_source_derivatives() -> Result<()> {
        let metric = [0.8, 1.2, 1.3, 1.5, 1.8];
        let energies = [-0.7, -0.7, 0.25, 0.25, 0.9];
        let n = metric.len();
        let occupied = 2;
        let s = Mat::from_fn(n, n, |row, col| {
            c64::new(if row == col { metric[row] } else { 0.0 }, 0.0)
        });
        let h = Mat::from_fn(n, n, |row, col| s[(row, col)] * energies[col]);
        let hk = [1, 2, 3].map(|seed| hermitian(n, seed));
        let sk = [4, 5, 6].map(|seed| hermitian(n, seed));
        let connection: [Mat<c64>; 3] = std::array::from_fn(|axis| {
            let symmetric = hermitian(n, axis + 7);
            Mat::from_fn(n, n, |r, c| {
                symmetric[(r, c)] + c64::new(0.0, 0.5) * sk[axis][(r, c)]
            })
        });
        let angular = [10, 11, 12].map(|seed| hermitian(n, seed));
        let basis_curvature = [20, 21, 22].map(|seed| hermitian(n, seed));
        let delta_h = hermitian(n, 13);
        let delta_hk = [14, 15, 16].map(|seed| hermitian(n, seed));
        let delta_angular = [17, 18, 19].map(|seed| hermitian(n, seed));
        let delta_mu = 0.018;
        let eigen_at = |m: f64, k_axis: usize, k: f64| {
            let fock = Mat::from_fn(n, n, |row, col| {
                h[(row, col)]
                    + delta_h[(row, col)] * m
                    + (hk[k_axis][(row, col)] + delta_hk[k_axis][(row, col)] * m) * k.sin()
            });
            let overlap = Mat::from_fn(n, n, |row, col| {
                s[(row, col)] + sk[k_axis][(row, col)] * k.sin()
            });
            generalized_hermitian_eigen(&fock, &overlap)
        };
        let projector = |c: &Mat<c64>| {
            Mat::from_fn(n, n, |r, c_index| {
                (0..occupied).fold(c64::new(0.0, 0.0), |sum, band| {
                    sum + c[(r, band)] * c[(c_index, band)].conj()
                })
            })
        };
        let finite_momentum_moment = |field: f64, momentum_step: f64| -> Result<[f64; 3]> {
            let eigen = eigen_at(field, 0, 0.0)?;
            let coeff = eigen.vectors;
            let mut projected = Vec::with_capacity(3);
            let mut local_moment = [0.0; 3];
            for axis in 0..3 {
                let positive = projector(&eigen_at(field, axis, momentum_step)?.vectors);
                let negative = projector(&eigen_at(field, axis, -momentum_step)?.vectors);
                let delta_p = Mat::from_fn(n, n, |r, c| {
                    (positive[(r, c)] - negative[(r, c)]) / (2.0 * momentum_step)
                });
                let covariant_operator = &s * delta_p * &s
                    - Mat::from_fn(n, n, |r, c| c64::new(0.0, 1.0) * connection[axis][(r, c)]);
                projected.push(coeff.adjoint() * covariant_operator * &coeff);
                let angular_field = Mat::from_fn(n, n, |row, col| {
                    angular[axis][(row, col)] + delta_angular[axis][(row, col)] * field
                });
                let density = projector(&coeff);
                for row in 0..n {
                    for col in 0..n {
                        local_moment[axis] -= 0.5
                            * (density[(row, col)] * angular_field[(col, row)]).re
                            / SPEED_OF_LIGHT_AU;
                    }
                }
            }
            Ok(std::array::from_fn(|axis| {
                let a = &projected[(axis + 1) % 3];
                let b = &projected[(axis + 2) % 3];
                let mut value = local_moment[axis];
                let basis = coeff.adjoint() * &basis_curvature[axis] * &coeff;
                for o in 0..occupied {
                    value += 2.0 * (eigen.values[o] - delta_mu * field) * basis[(o, o)].re
                        / SPEED_OF_LIGHT_AU;
                }
                for v in occupied..n {
                    for o in 0..occupied {
                        let weight = eigen.values[v] + eigen.values[o] - 2.0 * delta_mu * field;
                        value += (a[(v, o)].conj() * b[(v, o)]).im * weight / SPEED_OF_LIGHT_AU;
                    }
                }
                value
            }))
        };
        let result = projected_orbital_moment_at_k(
            &PeriodicMagneticBlochPoint {
                fock: &h,
                overlap: &s,
                fock_momentum: &hk,
                overlap_momentum: &sk,
                position: &connection,
                angular_momentum: &angular,
                basis_curvature: Some(&basis_curvature),
            },
            occupied,
            0.0,
            Some(&PeriodicMagneticBlochVariation {
                fock: &delta_h,
                fock_momentum: &delta_hk,
                angular_momentum: &delta_angular,
                chemical_potential: delta_mu,
            }),
        )?;
        let independent = finite_momentum_moment(0.0, 1.0e-4)?;
        for axis in 0..3 {
            assert!((result.moment[axis] - independent[axis]).abs() < 1.0e-12);
        }
        let analytic = result.derivative.unwrap();
        assert!(analytic.iter().all(|component| component.abs() > 1e-5));
        let mut previous = [0.0; 3];
        for (index, step) in [0.08, 0.04, 0.02, 0.01].into_iter().enumerate() {
            let positive = finite_momentum_moment(step, 1.0e-4)?;
            let negative = finite_momentum_moment(-step, 1.0e-4)?;
            let derivative = std::array::from_fn::<_, 3, _>(|axis| {
                (positive[axis] - negative[axis]) / (2.0 * step)
            });
            eprintln!(
                "source step={step:.2e}, finite derivative={derivative:?}, analytic={analytic:?}"
            );
            for axis in 0..3 {
                if index > 0 {
                    assert!(
                        (derivative[axis] - analytic[axis]).abs()
                            < 0.35 * (previous[axis] - analytic[axis]).abs()
                    );
                    let richardson = (4.0 * derivative[axis] - previous[axis]) / 3.0;
                    assert!((richardson - analytic[axis]).abs() < 3.0e-11);
                }
            }
            previous = derivative;
        }
        Ok(())
    }
}
