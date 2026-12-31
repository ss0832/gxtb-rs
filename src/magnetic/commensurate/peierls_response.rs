// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Magnetic response of a frozen, nonorthogonal Peierls Hamiltonian.
//!
//! The covariant star inverse of `z S - F` uses the same magnetic product
//! as the orthogonal resolvent, with `D F - z D S` in its derivative slots.
//! Counting states in a generalized pencil uses `Tr(S ⋆ G)`. The trace
//! integrated over the Brillouin zone is identical with `Tr(S G)`, which is
//! the ordinary trace in the zero-field metric-normalized band basis.
//! See [Gonze and Zwanziger (2011)](https://doi.org/10.1103/PhysRevB.84.064445).

use faer::{Mat, c64};

use super::super::giao::SPEED_OF_LIGHT_AU;
use super::super::synthetic_tb::star_resolvent_traces;
use super::{CommensurateFlux, MagneticCell, MagneticSupercell};
use crate::error::{GxtbError, Result};
use crate::molecule::dot;
use crate::periodic::complex::ComplexEigenDecomposition;
use crate::periodic::{KGridKind, kpoint_grid};

mod fourth;
mod linear_density;
pub use fourth::FrozenPeierlsFourthResponse;
pub use linear_density::FrozenPeierlsDensityDerivative;

/// Electronic mesh and contour quadrature of the frozen model.
#[derive(Clone, Copy, Debug)]
pub struct FrozenPeierlsOptions {
    /// Γ-centered Brillouin-zone mesh.
    pub mesh: [usize; 3],
    /// Filled bands for one spin channel. The reference must be insulating.
    pub occupied_bands: usize,
    /// Chemical potential in Hartree. The default is the sampled gap midpoint.
    pub chemical_potential: Option<f64>,
    /// Number of quadrature nodes before contour doubling.
    pub contour_nodes: usize,
    /// Tolerance for contour doubling on the magnetic expansion coefficients.
    pub contour_tolerance: f64,
}

/// Field derivatives of the frozen Peierls grand potential for one spin channel.
#[derive(Clone, Debug, PartialEq)]
pub struct FrozenPeierlsResponse {
    /// Cartesian unit normal of the field plane.
    pub field_axis: [f64; 3],
    /// Orbital magnetizability along the field normal, per primitive cell,
    /// in Hartree per squared Gaussian atomic unit of magnetic field.
    pub magnetizability: f64,
    /// Orbital magnetization (atomic units of magnetic moment per bohr³).
    pub magnetization: f64,
    /// Expansion of the occupied particle count per primitive cell in
    /// `b = B/(2c)`, at first and second order.
    pub particle_coefficients: [f64; 2],
    /// Expansion of the grand potential per primitive cell in `b`,
    /// at first and second order.
    pub grand_potential_coefficients: [f64; 2],
    /// Chemical potential in Hartree.
    pub chemical_potential: f64,
    /// Indirect gap in Hartree over the specified sampling.
    pub sampled_gap: f64,
    /// Largest change in the four expansion coefficients on contour doubling.
    pub contour_difference: f64,
    /// Largest imaginary component of the four final integrals.
    pub imaginary_residual: f64,
    /// Convergence of the contour quadrature at the specified electronic mesh.
    pub contour_converged: bool,
}

struct PlaneDerivatives {
    first: [Mat<c64>; 2],
    second: [[Mat<c64>; 2]; 2],
}

struct FrozenReference<'a> {
    field_free: MagneticSupercell<'a>,
    kpoints: Vec<crate::periodic::KPoint>,
    field_axis: [f64; 3],
    axes: [[f64; 3]; 2],
    mu: f64,
    sampled_gap: f64,
    contours: [Vec<(c64, c64)>; 2],
}

impl PlaneDerivatives {
    fn zeros(n: usize) -> Self {
        let zero = || Mat::zeros(n, n);
        Self {
            first: [zero(), zero()],
            second: [[zero(), zero()], [zero(), zero()]],
        }
    }

    fn to_bands(self, eigen: &ComplexEigenDecomposition) -> Self {
        let transform = |block: Mat<c64>| eigen.vectors.adjoint() * block * &eigen.vectors;
        Self {
            first: self.first.map(transform),
            second: self.second.map(|row| row.map(transform)),
        }
    }
}

impl MagneticCell {
    /// Evaluate the magnetic response along the normal of this cell's flux
    /// plane. The image amplitudes are held at their field-free values. The
    /// field couples through the Peierls phases defined by the AO centers.
    /// The AO overlap has the same phases and enters the generalized pencil.
    /// Cells with pair-midpoint Gaussian kinetic images also include their
    /// explicit orbital kinetic response.
    ///
    /// # Errors
    /// The mesh and contour must be resolved and both occupied and vacant
    /// bands must exist. A non-positive overlap or a chemical potential
    /// outside the sampled indirect gap is an invalid input.
    pub fn frozen_peierls_response(
        &self,
        options: FrozenPeierlsOptions,
    ) -> Result<FrozenPeierlsResponse> {
        if self.gaussian_kinetic.is_some() {
            let series = self.frozen_covariant_series(options, 2)?;
            let coefficients = series.grand_potential_coefficients;
            return Ok(FrozenPeierlsResponse {
                field_axis: series.field_axis,
                magnetizability: -coefficients[1] / (2.0 * SPEED_OF_LIGHT_AU.powi(2)),
                magnetization: -coefficients[0] / (2.0 * SPEED_OF_LIGHT_AU * self.lattice.volume()),
                particle_coefficients: [
                    series.particle_coefficients[0],
                    series.particle_coefficients[1],
                ],
                grand_potential_coefficients: [coefficients[0], coefficients[1]],
                chemical_potential: series.chemical_potential,
                sampled_gap: series.sampled_gap,
                contour_difference: series.contour_difference,
                imaginary_residual: series.imaginary_residual,
                contour_converged: series.contour_converged,
            });
        }
        let reference = self.frozen_reference(options)?;
        let mut coarse = [c64::new(0.0, 0.0); 4];
        let mut fine = [c64::new(0.0, 0.0); 4];
        for point in &reference.kpoints {
            let eigen = reference.field_free.solve_at(point.fractional)?;
            let eigenvalues = eigen
                .values
                .iter()
                .map(|&e| e - reference.mu)
                .collect::<Vec<_>>();
            let [fock, overlap] = self.covariant_image_derivatives(point.cartesian, reference.axes);
            let fock = fock.to_bands(&eigen);
            let overlap = overlap.to_bands(&eigen);
            for (samples, sum) in reference.contours.iter().zip([&mut coarse, &mut fine]) {
                let coefficients =
                    contour_response(&eigenvalues, &fock, &overlap, reference.mu, samples);
                for (value, coefficient) in sum.iter_mut().zip(coefficients) {
                    *value += coefficient * point.weight;
                }
            }
        }
        let [contour_difference, imaginary_residual] = contour_errors(&coarse, &fine)?;
        Ok(FrozenPeierlsResponse {
            field_axis: reference.field_axis,
            magnetizability: -fine[3].re / (2.0 * SPEED_OF_LIGHT_AU.powi(2)),
            magnetization: -fine[2].re / (2.0 * SPEED_OF_LIGHT_AU * self.lattice.volume()),
            particle_coefficients: [fine[0].re, fine[1].re],
            grand_potential_coefficients: [fine[2].re, fine[3].re],
            chemical_potential: reference.mu,
            sampled_gap: reference.sampled_gap,
            contour_difference,
            imaginary_residual,
            contour_converged: contour_difference.max(imaginary_residual)
                <= options.contour_tolerance,
        })
    }

    fn frozen_reference(&self, options: FrozenPeierlsOptions) -> Result<FrozenReference<'_>> {
        let n = self.orbitals();
        let occupied = options.occupied_bands;
        if occupied == 0 || occupied >= n {
            return Err(GxtbError::InvalidInput(format!(
                "the frozen Peierls response needs occupied and vacant bands, got {occupied}/{n}"
            )));
        }
        let fine_nodes = options
            .contour_nodes
            .checked_mul(2)
            .filter(|_| options.contour_nodes >= 16)
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the Peierls contour needs at least 16 nodes and room for doubling".into(),
                )
            })?;
        if !options.contour_tolerance.is_finite() || options.contour_tolerance <= 0.0 {
            return Err(GxtbError::InvalidInput(
                "the Peierls contour tolerance must be finite and positive".into(),
            ));
        }
        let kpoints = kpoint_grid(&self.lattice, options.mesh, KGridKind::GammaCentered)?;
        let field_free = MagneticSupercell::new(self, CommensurateFlux::zero(self.cell_area()));
        let mut lower = f64::INFINITY;
        let mut valence = f64::NEG_INFINITY;
        let mut conduction = f64::INFINITY;
        for point in &kpoints {
            let spectrum = field_free.solve_at(point.fractional)?.values;
            lower = lower.min(spectrum[0]);
            valence = valence.max(spectrum[occupied - 1]);
            conduction = conduction.min(spectrum[occupied]);
        }
        let mu = options
            .chemical_potential
            .unwrap_or_else(|| valence + 0.5 * (conduction - valence));
        if !(valence < mu && mu < conduction) {
            return Err(GxtbError::InvalidInput(format!(
                "the frozen Peierls chemical potential {mu:.8e} Eh must lie within ({valence:.8e}, {conduction:.8e}) Eh"
            )));
        }
        let normal = self.field_direction;
        let vector = self.lattice.vectors()[self.plane.0];
        let along = dot(vector, normal);
        let tangent: [f64; 3] = std::array::from_fn(|a| vector[a] - along * normal[a]);
        let length = tangent[0].hypot(tangent[1]).hypot(tangent[2]);
        let axis = tangent.map(|v| v / length);
        let axes = [axis, super::cross_product(normal, axis)];
        let radius = mu - lower;
        Ok(FrozenReference {
            field_free,
            kpoints,
            field_axis: normal,
            axes,
            mu,
            sampled_gap: conduction - valence,
            contours: [
                contour(radius, options.contour_nodes),
                contour(radius, fine_nodes),
            ],
        })
    }

    fn covariant_image_derivatives(
        &self,
        k: [f64; 3],
        axes: [[f64; 3]; 2],
    ) -> [PlaneDerivatives; 2] {
        let n = self.orbitals();
        let mut derivatives = [PlaneDerivatives::zeros(n), PlaneDerivatives::zeros(n)];
        self.for_each_folded_pair(k, axes, |_, ao, lever, _, elements| {
            for (operator, element) in derivatives.iter_mut().zip(elements) {
                for a in 0..2 {
                    operator.first[a][ao] += element * lever[a];
                    for b in 0..2 {
                        operator.second[a][b][ao] += element * (lever[a] * lever[b]);
                    }
                }
            }
        });
        derivatives
    }

    fn for_each_folded_pair(
        &self,
        k: [f64; 3],
        axes: [[f64; 3]; 2],
        mut operation: impl FnMut(usize, (usize, usize), [f64; 2], c64, [c64; 2]),
    ) {
        let n = self.orbitals();
        for (image, &translation) in self.translations.iter().enumerate() {
            let translation = self.cell_vector(translation);
            let angle = dot(k, translation);
            let phase = c64::new(angle.cos(), angle.sin());
            for row in 0..n {
                for col in 0..n {
                    let displacement = std::array::from_fn(|axis| {
                        self.positions[row][axis] - self.positions[col][axis] - translation[axis]
                    });
                    let lever = axes.map(|axis| dot(axis, displacement));
                    let elements = self
                        .images
                        .values(image, (row, col))
                        .map(|element| phase * element);
                    operation(image, (row, col), lever, phase, elements);
                }
            }
        }
    }
}

fn contour_errors(coarse: &[c64], fine: &[c64]) -> Result<[f64; 2]> {
    if fine
        .iter()
        .chain(coarse)
        .any(|x| !(x.re.is_finite() && x.im.is_finite()))
    {
        return Err(GxtbError::InvalidInput(
            "the frozen Peierls contour is non-finite".into(),
        ));
    }
    let difference = coarse
        .iter()
        .zip(fine)
        .map(|(&a, &b)| (a - b).norm())
        .fold(0.0, f64::max);
    let imaginary = fine.iter().map(|v| v.im.abs()).fold(0.0, f64::max);
    Ok([difference, imaginary])
}

/// Counterclockwise contour in the energy origin centered at the chemical
/// potential. The factor `dz/(2πi)` is the radial displacement divided by
/// the node count. A finite contour also handles the energy-dependent metric
/// derivative slots of the generalized spectral problem.
fn contour(radius: f64, nodes: usize) -> Vec<(c64, c64)> {
    (0..nodes)
        .map(|j| {
            let angle = std::f64::consts::TAU * j as f64 / nodes as f64;
            let radial = c64::new(angle.cos(), angle.sin()) * radius;
            (radial - c64::new(radius, 0.0), radial / nodes as f64)
        })
        .collect()
}

fn contour_response(
    energies: &[f64],
    fock: &PlaneDerivatives,
    overlap: &PlaneDerivatives,
    mu: f64,
    contour: &[(c64, c64)],
) -> [c64; 4] {
    let n = energies.len();
    let mut values = [c64::new(0.0, 0.0); 4];
    for &(z, weight) in contour {
        let pencil = |f: &Mat<c64>, s: &Mat<c64>| {
            Mat::from_fn(n, n, |i, j| (f[(i, j)] - s[(i, j)] * mu) - z * s[(i, j)])
        };
        let first = std::array::from_fn(|a| pencil(&fock.first[a], &overlap.first[a]));
        let second = std::array::from_fn(|a| {
            std::array::from_fn(|b| pencil(&fock.second[a][b], &overlap.second[a][b]))
        });
        let (first, second) = star_resolvent_traces(energies, z, &first, &second);
        for (total, term) in values
            .iter_mut()
            .zip([first, second, z * first, z * second])
        {
            *total += weight * term;
        }
    }
    values
}
