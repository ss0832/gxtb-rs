// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Higher derivatives of a frozen generalized Peierls pencil.
//!
//! A jet coefficient is divided by the two covariant momentum factorials.
//! In the Peierls phase convention of the magnetic supercell the right
//! star inverse uses `exp[+i b (D_x^L D_y^R - D_y^L D_x^R)]`.
//! See [Gonze and Zwanziger (2011)](https://doi.org/10.1103/PhysRevB.84.064445).

use faer::{Mat, c64};

use super::{FrozenPeierlsOptions, MagneticCell, SPEED_OF_LIGHT_AU, contour_errors};
use crate::error::Result;
use crate::periodic::complex::ComplexEigenDecomposition;

const ORDER: usize = 4;
const FACTORIAL: [f64; ORDER + 1] = [1.0, 1.0, 2.0, 6.0, 24.0];

/// Magnetic Taylor response along the flux-plane normal in a frozen
/// nonorthogonal Peierls model, for one filled spin channel.
#[derive(Clone, Debug, PartialEq)]
pub struct FrozenPeierlsFourthResponse {
    /// Cartesian unit normal of the field plane.
    pub field_axis: [f64; 3],
    /// `-d⁴Ω/dB⁴` in Hartree per fourth power of the Gaussian atomic
    /// unit of magnetic field, per primitive cell.
    pub hypermagnetizability: f64,
    /// Coefficients of `b^n`, n = 1 through 4, for the occupied count per
    /// primitive cell. Here `b = B/(2c)`.
    pub particle_coefficients: [f64; ORDER],
    /// Coefficients of `b^n`, n = 1 through 4, for the grand potential
    /// per primitive cell.
    pub grand_potential_coefficients: [f64; ORDER],
    /// Chemical potential in Hartree.
    pub chemical_potential: f64,
    /// Indirect gap in Hartree over the specified sampling.
    pub sampled_gap: f64,
    /// Largest change in the coefficients when doubling the contour nodes.
    pub contour_difference: f64,
    /// Largest imaginary part of the coefficients.
    pub imaginary_residual: f64,
    /// Contour convergence at the requested k grid.
    pub contour_converged: bool,
}

struct PlaneJet {
    terms: Vec<Mat<c64>>,
}

impl PlaneJet {
    fn new(order: usize, n: usize) -> Self {
        Self {
            terms: (0..(order + 1) * (order + 2) / 2)
                .map(|_| Mat::zeros(n, n))
                .collect(),
        }
    }

    fn index(x: usize, y: usize) -> usize {
        let degree = x + y;
        degree * (degree + 1) / 2 + y
    }

    fn at(&self, x: usize, y: usize) -> &Mat<c64> {
        &self.terms[Self::index(x, y)]
    }

    fn at_mut(&mut self, x: usize, y: usize) -> &mut Mat<c64> {
        &mut self.terms[Self::index(x, y)]
    }

    fn to_bands(self, eigen: &ComplexEigenDecomposition) -> Self {
        Self {
            terms: self
                .terms
                .into_iter()
                .map(|block| eigen.vectors.adjoint() * block * &eigen.vectors)
                .collect(),
        }
    }
}

impl MagneticCell {
    /// Fourth derivative of the frozen Peierls grand potential along the
    /// flux-plane normal. The energy derivatives use a covariant Taylor
    /// expansion of both the Hamiltonian and overlap. The field-free
    /// image amplitudes and the occupation gap are held fixed.
    /// Pair-midpoint Gaussian kinetic images, when present, enter the
    /// Hamiltonian at their explicit linear and quadratic field orders.
    ///
    /// # Errors
    /// As [Self::frozen_peierls_response].
    pub fn frozen_peierls_fourth_response(
        &self,
        options: FrozenPeierlsOptions,
    ) -> Result<FrozenPeierlsFourthResponse> {
        self.frozen_covariant_series(options, ORDER)
    }

    pub(super) fn frozen_covariant_series(
        &self,
        options: FrozenPeierlsOptions,
        maximum_order: usize,
    ) -> Result<FrozenPeierlsFourthResponse> {
        let reference = self.frozen_reference(options)?;
        let zero = c64::new(0.0, 0.0);
        let mut coarse = [zero; 2 * ORDER];
        let mut fine = [zero; 2 * ORDER];
        for point in &reference.kpoints {
            let eigen = reference.field_free.solve_at(point.fractional)?;
            let energies = eigen
                .values
                .iter()
                .map(|&e| e - reference.mu)
                .collect::<Vec<_>>();
            let ([fock, metric], kinetic) =
                self.covariant_image_jets(point.cartesian, reference.axes, maximum_order);
            let fock = fock.to_bands(&eigen);
            let metric = metric.to_bands(&eigen);
            let kinetic = kinetic.map(|jets| jets.map(|jet| jet.to_bands(&eigen)));
            for (contour, sum) in reference.contours.iter().zip([&mut coarse, &mut fine]) {
                for &(z, weight) in contour {
                    let traces = star_traces(
                        &fock,
                        &metric,
                        kinetic.as_ref(),
                        &energies,
                        z,
                        reference.mu,
                        maximum_order,
                    );
                    for (order, trace) in traces.into_iter().enumerate() {
                        let integrated = trace * weight * point.weight;
                        sum[order] += integrated;
                        sum[ORDER + order] += z * integrated;
                    }
                }
            }
        }
        let [contour_difference, imaginary_residual] = contour_errors(&coarse, &fine)?;
        let particle_coefficients = std::array::from_fn(|n| fine[n].re);
        let grand_potential_coefficients = std::array::from_fn(|n| fine[ORDER + n].re);
        let hypermagnetizability =
            -24.0 * grand_potential_coefficients[3] / (2.0 * SPEED_OF_LIGHT_AU).powi(4);
        Ok(FrozenPeierlsFourthResponse {
            field_axis: reference.field_axis,
            hypermagnetizability,
            particle_coefficients,
            grand_potential_coefficients,
            chemical_potential: reference.mu,
            sampled_gap: reference.sampled_gap,
            contour_difference,
            imaginary_residual,
            contour_converged: contour_difference.max(imaginary_residual)
                <= options.contour_tolerance,
        })
    }

    fn covariant_image_jets(
        &self,
        k: [f64; 3],
        axes: [[f64; 3]; 2],
        order: usize,
    ) -> ([PlaneJet; 2], Option<[PlaneJet; 2]>) {
        let n = self.orbitals();
        let mut jets = [PlaneJet::new(order, n), PlaneJet::new(order, n)];
        let mut kinetic = self
            .gaussian_kinetic
            .as_ref()
            .map(|_| [PlaneJet::new(order - 1, n), PlaneJet::new(order - 2, n)]);
        self.for_each_folded_pair(
            k,
            axes,
            |image, ao, [leverage_x, leverage_y], phase, elements| {
                let powers = |value: f64| {
                    std::array::from_fn::<_, { ORDER + 1 }, _>(|n| {
                        value.powi(n as i32) / FACTORIAL[n]
                    })
                };
                let (x, y) = (powers(leverage_x), powers(leverage_y));
                for (jet, element) in jets.iter_mut().zip(elements) {
                    for degree in 1..=order {
                        for j in 0..=degree {
                            let i = degree - j;
                            jet.at_mut(i, j)[ao] += element * (x[i] * y[j]);
                        }
                    }
                }
                if let (Some(kinetic), Some(operators)) = (&mut kinetic, &self.gaussian_kinetic) {
                    for (index, (jet, coefficient)) in kinetic
                        .iter_mut()
                        .zip(operators.coefficients(image, ao))
                        .enumerate()
                    {
                        let element = phase * coefficient;
                        for degree in 0..order - index {
                            for j in 0..=degree {
                                let i = degree - j;
                                jet.at_mut(i, j)[ao] += element * (x[i] * y[j]);
                            }
                        }
                    }
                }
            },
        );
        (jets, kinetic)
    }
}

fn accumulate_product(output: &mut Mat<c64>, left: &Mat<c64>, right: &Mat<c64>, scale: c64) {
    let n = output.nrows();
    for j in 0..n {
        for k in 0..n {
            let factor = right[(k, j)] * scale;
            for i in 0..n {
                output[(i, j)] += left[(i, k)] * factor;
            }
        }
    }
}

fn accumulate_star_product(
    output: &mut Mat<c64>,
    left: &PlaneJet,
    right: &PlaneJet,
    [x, y]: [usize; 2],
    magnetic_order: usize,
    prefactor: f64,
) {
    let phases = [
        c64::new(1.0, 0.0),
        c64::new(0.0, 1.0),
        c64::new(-1.0, 0.0),
        c64::new(0.0, -1.0),
    ];
    let phase = phases[magnetic_order % 4] * prefactor;
    for j in 0..=magnetic_order {
        let i = magnetic_order - j;
        let antisymmetric = if j % 2 == 0 { 1.0 } else { -1.0 };
        let scale = phase * (antisymmetric / (FACTORIAL[i] * FACTORIAL[j]));
        for px in 0..=x {
            for py in 0..=y {
                let (gx, gy) = (x - px, y - py);
                let derivative = (FACTORIAL[gx + i] / FACTORIAL[gx])
                    * (FACTORIAL[gy + j] / FACTORIAL[gy])
                    * (FACTORIAL[px + j] / FACTORIAL[px])
                    * (FACTORIAL[py + i] / FACTORIAL[py]);
                accumulate_product(
                    output,
                    left.at(gx + i, gy + j),
                    right.at(px + j, py + i),
                    scale * derivative,
                );
            }
        }
    }
}

fn star_traces(
    fock: &PlaneJet,
    metric: &PlaneJet,
    kinetic: Option<&[PlaneJet; 2]>,
    energies: &[f64],
    z: c64,
    mu: f64,
    maximum_order: usize,
) -> [c64; ORDER] {
    let n = energies.len();
    let zero = c64::new(0.0, 0.0);
    let one = c64::new(1.0, 0.0);
    let diagonal = energies.iter().map(|&e| one / (z - e)).collect::<Vec<_>>();
    let mut pencil = PlaneJet::new(maximum_order, n);
    for degree in 1..=maximum_order {
        for y in 0..=degree {
            let x = degree - y;
            *pencil.at_mut(x, y) = Mat::from_fn(n, n, |i, j| {
                let s = metric.at(x, y)[(i, j)];
                (s * mu - fock.at(x, y)[(i, j)]) + z * s
            });
        }
    }

    let mut inverse: Vec<PlaneJet> = Vec::with_capacity(maximum_order + 1);
    for order in 0..=maximum_order {
        let mut layer = PlaneJet::new(maximum_order - order, n);
        for degree in 0..=maximum_order - order {
            for y in 0..=degree {
                let x = degree - y;
                if order == 0 && degree == 0 {
                    for (i, &value) in diagonal.iter().enumerate() {
                        layer.at_mut(0, 0)[(i, i)] = value;
                    }
                    continue;
                }

                // Remove the one term G[order, x, y] A[0, 0],
                // which is solved by right multiplication with -G[0, 0, 0].
                let mut rhs = Mat::zeros(n, n);
                for px in 0..=x {
                    for py in 0..=y {
                        if px + py != 0 {
                            accumulate_product(
                                &mut rhs,
                                layer.at(x - px, y - py),
                                pencil.at(px, py),
                                one,
                            );
                        }
                    }
                }
                for multiple in 1..=order {
                    accumulate_star_product(
                        &mut rhs,
                        &inverse[order - multiple],
                        &pencil,
                        [x, y],
                        multiple,
                        1.0,
                    );
                }
                if let Some(kinetic) = kinetic {
                    for (n, operator) in kinetic.iter().take(order).enumerate() {
                        let available = order - n - 1;
                        // The explicit field-dependent Fock contributes
                        // with a minus sign to the pencil z S - F.
                        for multiple in 0..=available {
                            accumulate_star_product(
                                &mut rhs,
                                &inverse[available - multiple],
                                operator,
                                [x, y],
                                multiple,
                                -1.0,
                            );
                        }
                    }
                }
                let coefficient = layer.at_mut(x, y);
                for (j, &value) in diagonal.iter().enumerate() {
                    for i in 0..n {
                        coefficient[(i, j)] = -rhs[(i, j)] * value;
                    }
                }
            }
        }
        inverse.push(layer);
    }
    std::array::from_fn(|order| {
        if order >= maximum_order {
            return zero;
        }
        let coefficient = inverse[order + 1].at(0, 0);
        (0..n).fold(zero, |trace, i| trace + coefficient[(i, i)])
    })
}
