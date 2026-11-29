// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Orbital magnetization of a stationary periodic g-xTB spinor pencil.

use faer::{Mat, c64};

use crate::dfpt::dk_sternheimer::{hermitian_bloch_derivative, hermitian_mo_derivative};
use crate::dfpt::field::primitive_ao_positions;
use crate::dfpt::metric_transport::roots;
use crate::dfpt::orthogonal_interpolation::OrthogonalFock;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfState, kpoint_unaliased_overlap};
use crate::magnetic::giao::SecondMoment;
use crate::matrix::Matrix;
use crate::periodic::Lattice;
use crate::response::perturbation::Provenance;
use crate::spin::noncollinear::{BlochPencil, NoncollinearScfResult, SpinorBands};

use super::{
    OrbitalMagnetization, OrbitalMagnetizationRoute, PeriodicMagneticBlochPoint,
    gaussian_moment::GaussianMomentImages, projected_orbital_moment_at_k,
};

/// Orbital magnetization and reference conditions of a periodic spinor SCF.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinorOrbitalMagnetization {
    /// Projected orbital magnetization, normalized by primitive volume.
    pub orbital: OrbitalMagnetization,
    /// Chemical potential inside the global gap, in Hartree.
    pub chemical_potential_hartree: f64,
    /// Primitive cell volume in bohr³.
    pub cell_volume_bohr3: f64,
    /// Full Γ-centered grid used for SCF and the magnetization integral.
    pub kpoint_grid: [usize; 3],
}

fn spin_free_metric(block: &Matrix) -> Matrix {
    let n = block.nrows();
    let mut lifted = Matrix::zeros(2 * n, 2 * n);
    for i in 0..n {
        for j in 0..n {
            let value = block[(i, j)];
            lifted[(i, j)] = value;
            lifted[(i + n, j + n)] = value;
        }
    }
    lifted
}

fn spin_free_operator(block: &Mat<c64>) -> Mat<c64> {
    let n = block.nrows();
    Mat::from_fn(2 * n, 2 * n, |i, j| {
        if i / n == j / n {
            block[(i % n, j % n)]
        } else {
            c64::new(0.0, 0.0)
        }
    })
}

fn insulating_occupation(bands: &SpinorBands, mu: Option<f64>) -> Result<(usize, f64)> {
    let first = bands.occupations.first().ok_or_else(|| {
        GxtbError::InvalidInput("orbital magnetization needs spinor Bloch occupations".into())
    })?;
    let occupied = first.iter().take_while(|&&f| f == 1.0).count();
    if occupied == 0
        || occupied == first.len()
        || bands.kpoints.len() != bands.occupations.len()
        || bands.kpoints.len() != bands.energies.len()
        || bands.energies.iter().any(|e| e.len() != first.len())
        || bands.occupations.iter().any(|f| {
            f.len() != first.len()
                || f[..occupied].iter().any(|&x| x != 1.0)
                || f[occupied..].iter().any(|&x| x != 0.0)
        })
    {
        return Err(GxtbError::InvalidInput(
            "projected spinor orbital magnetization needs the same integer occupied rank at every k, with occupied and empty bands".into(),
        ));
    }
    let highest = bands
        .energies
        .iter()
        .map(|energy| energy[occupied - 1])
        .fold(f64::NEG_INFINITY, f64::max);
    let lowest = bands
        .energies
        .iter()
        .map(|energy| energy[occupied])
        .fold(f64::INFINITY, f64::min);
    if !(lowest - highest > 2.0e-10) {
        return Err(GxtbError::InvalidInput(
            "projected spinor orbital magnetization needs a global insulating gap".into(),
        ));
    }
    let mu = mu.unwrap_or(0.5 * highest + 0.5 * lowest);
    if !(mu.is_finite() && highest < mu && mu < lowest) {
        return Err(GxtbError::InvalidInput(format!(
            "the spinor magnetization chemical potential must lie inside ({highest:.9e}, {lowest:.9e}) Hartree"
        )));
    }
    Ok((occupied, mu))
}

struct SpinorOrbitalPencil {
    nao: usize,
    overlap: Vec<Matrix>,
    spin_overlap: Vec<Matrix>,
    translations: Vec<[f64; 3]>,
    moments: GaussianMomentImages,
    real_fock: OrthogonalFock,
    imaginary_fock: OrthogonalFock,
}

impl SpinorOrbitalPencil {
    fn prepare(
        state: &GeneratedScfState,
        reference: &NoncollinearScfResult,
        bands: &SpinorBands,
        pencil: &BlochPencil,
        primitive: &Lattice,
        replication: [usize; 3],
    ) -> Result<Self> {
        let molecule = &state.scc_potential.molecule;
        let (overlap, translations) = kpoint_unaliased_overlap(state, molecule, replication)?;
        let nao = overlap[0].nrows();
        let spin_overlap: Vec<_> = overlap.iter().map(spin_free_metric).collect();
        let mut centres = primitive_ao_positions(state, molecule, nao)?;
        centres.extend_from_within(..);
        let shells = &state.scc_potential.shells;
        let home_end = shells.partition_point(|shell| shell.ao_offset < nao);
        let moments = GaussianMomentImages::from_unfolded_metric(
            &shells[..home_end],
            &translations,
            &overlap,
        )?;
        let fock_grid = pencil.fock_stack(&reference.fock)?;
        if fock_grid.len() != bands.kpoints.len() {
            return Err(GxtbError::InvalidInput(
                "the spinor Fock and occupied subspaces have different k grids".into(),
            ));
        }
        let fractional: Vec<_> = bands.kpoints.iter().map(|k| k.fractional).collect();
        let mut orthogonal = Vec::with_capacity(fock_grid.len());
        for (fock, point) in fock_grid.iter().zip(&bands.kpoints) {
            let metric = hermitian_bloch_derivative(&overlap, &translations, point.cartesian, &[])?;
            let (_, inverse) = roots(&metric)?;
            orthogonal.push(hermitian_mo_derivative(
                &spin_free_operator(&inverse),
                fock,
            )?);
        }
        let mut real_space_real = Vec::with_capacity(orthogonal.len());
        let mut real_space_imaginary = Vec::with_capacity(orthogonal.len());
        for (index, k) in fractional.iter().enumerate() {
            let opposite = fractional
                .iter()
                .position(|other| {
                    k.iter().zip(other).all(|(&a, &b)| {
                        let sum = a + b;
                        (sum - sum.round()).abs() <= 8.0 * f64::EPSILON
                    })
                })
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "the spinor orbital grid is missing an opposite sector".into(),
                    )
                })?;
            let combine = |sign: f64| {
                Mat::from_fn(2 * nao, 2 * nao, |i, j| {
                    0.5 * orthogonal[index][(i, j)]
                        + 0.5 * sign * orthogonal[opposite][(i, j)].conj()
                })
            };
            real_space_real.push(combine(1.0));
            real_space_imaginary.push(combine(-1.0));
        }
        let interpolate = |grid, imaginary| {
            OrthogonalFock::from_orthogonal_samples(
                grid,
                &centres,
                replication,
                *primitive.vectors(),
                *primitive.reciprocal(),
                &fractional,
                imaginary,
            )
        };
        let real_fock = interpolate(&real_space_real, false)?;
        let imaginary_fock = interpolate(&real_space_imaginary, true)?;

        Ok(Self {
            nao,
            overlap,
            spin_overlap,
            translations,
            moments,
            real_fock,
            imaginary_fock,
        })
    }

    fn spatial_metric(&self, k: [f64; 3], axes: &[usize]) -> Result<Mat<c64>> {
        hermitian_bloch_derivative(&self.overlap, &self.translations, k, axes)
    }

    fn fock_at(&self, k: [f64; 3], axes: &[usize]) -> Result<Mat<c64>> {
        let real = self
            .real_fock
            .ao_fock(&self.spin_overlap, &self.translations, k, axes)?;
        let imaginary =
            self.imaginary_fock
                .ao_fock(&self.spin_overlap, &self.translations, k, axes)?;
        Ok(Mat::from_fn(2 * self.nao, 2 * self.nao, |i, j| {
            real[(i, j)] + imaginary[(i, j)]
        }))
    }
}

/// Use the fully converged complex spinor Fock, with spin-independent
/// unaliased Gaussian geometry. The two component interpolants reconstruct
/// the real and imaginary real-space Fock and do not impose time reversal on
/// its sum. The occupied-space trace follows Ceresoli et al.
/// <https://doi.org/10.1103/PhysRevB.74.024408>.
pub(crate) fn orbital_magnetization_of_spinor(
    state: &GeneratedScfState,
    reference: &NoncollinearScfResult,
    pencil: &BlochPencil,
    primitive: &Lattice,
    replication: [usize; 3],
    chemical_potential: Option<f64>,
) -> Result<SpinorOrbitalMagnetization> {
    crate::periodic::reduced::require_bulk(primitive, "spinor orbital magnetization")?;
    if !reference.converged || reference.thermal.is_some() {
        return Err(GxtbError::InvalidInput(
            "spinor orbital magnetization needs a converged zero-temperature reference".into(),
        ));
    }
    let bands = reference.bands.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("spinor orbital magnetization needs a periodic Bloch state".into())
    })?;
    let (occupied, mu) = insulating_occupation(bands, chemical_potential)?;
    let model =
        SpinorOrbitalPencil::prepare(state, reference, bands, pencil, primitive, replication)?;
    let mut total = [0.0; 3];
    for point in &bands.kpoints {
        let k = point.cartesian;
        let metric = |axes| model.spatial_metric(k, axes);
        let fock_at = |axes| model.fock_at(k, axes);
        let spatial = metric(&[])?;
        let fock = fock_at(&[])?;
        let overlap = spin_free_operator(&spatial);
        let overlap_momentum = [metric(&[0])?, metric(&[1])?, metric(&[2])?]
            .each_ref()
            .map(spin_free_operator);
        let fock_momentum = [fock_at(&[0])?, fock_at(&[1])?, fock_at(&[2])?];
        let (position, angular, curvature) =
            model.moments.fold(&model.translations, k, &spatial)?;
        let position = position.each_ref().map(spin_free_operator);
        let angular_momentum = angular.each_ref().map(spin_free_operator);
        let basis_curvature = curvature.each_ref().map(spin_free_operator);
        let moment = projected_orbital_moment_at_k(
            &PeriodicMagneticBlochPoint {
                fock: &fock,
                overlap: &overlap,
                fock_momentum: &fock_momentum,
                overlap_momentum: &overlap_momentum,
                position: &position,
                angular_momentum: &angular_momentum,
                basis_curvature: Some(&basis_curvature),
            },
            occupied,
            mu,
            None,
        )?;
        for (target, value) in total.iter_mut().zip(moment.moment) {
            *target += point.weight * value / primitive.volume();
        }
    }
    Ok(SpinorOrbitalMagnetization {
        orbital: OrbitalMagnetization {
            m: total,
            route: OrbitalMagnetizationRoute::ModernTheory,
            second_moment: SecondMoment::Projected,
            converged: true,
            warnings: vec![
                "The orbital energy operator is projected to the represented spinor basis and evaluated on the specified SCF mesh.".to_owned(),
            ],
            provenance: Provenance::Analytic,
        },
        chemical_potential_hartree: mu,
        cell_volume_bohr3: primitive.volume(),
        kpoint_grid: replication,
    })
}

#[cfg(test)]
pub(crate) fn orbital_moment_from_projector_differences(
    state: &GeneratedScfState,
    reference: &NoncollinearScfResult,
    pencil: &BlochPencil,
    primitive: &Lattice,
    replication: [usize; 3],
    steps: [f64; 4],
    chemical_potential: Option<f64>,
) -> Result<[[f64; 3]; 4]> {
    use crate::magnetic::giao::SPEED_OF_LIGHT_AU;
    use crate::periodic::complex::generalized_hermitian_eigen;

    let bands = reference.bands.as_ref().unwrap();
    let (occupied, mu) = insulating_occupation(bands, chemical_potential)?;
    let model =
        SpinorOrbitalPencil::prepare(state, reference, bands, pencil, primitive, replication)?;
    let mut total = [[0.0; 3]; 4];
    let n = 2 * model.nao;
    let resolve = |k| {
        let s = spin_free_operator(&model.spatial_metric(k, &[])?);
        generalized_hermitian_eigen(&model.fock_at(k, &[])?, &s)
    };
    let projector = |coefficients: &Mat<c64>| {
        Mat::from_fn(n, n, |i, j| {
            (0..occupied)
                .map(|o| coefficients[(i, o)] * coefficients[(j, o)].conj())
                .sum::<c64>()
        })
    };
    for point in &bands.kpoints {
        let k = point.cartesian;
        let spatial = model.spatial_metric(k, &[])?;
        let metric = spin_free_operator(&spatial);
        let (position, angular, curvature) =
            model.moments.fold(&model.translations, k, &spatial)?;
        let eigen = resolve(k)?;
        let coefficients = &eigen.vectors;
        let density = projector(coefficients);
        let local: [f64; 3] = std::array::from_fn(|axis| {
            let l = spin_free_operator(&angular[axis]);
            let basis =
                coefficients.adjoint() * spin_free_operator(&curvature[axis]) * coefficients;
            let trace = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| (density[(i, j)] * l[(j, i)]).re)
                        .sum::<f64>()
                })
                .sum::<f64>();
            let complement = (0..occupied)
                .map(|o| 2.0 * (eigen.values[o] - mu) * basis[(o, o)].re)
                .sum::<f64>();
            -0.5 * trace + complement
        });
        for (h, result) in steps.into_iter().zip(&mut total) {
            let mut gradients = Vec::with_capacity(3);
            for axis in 0..3 {
                let mut plus = k;
                let mut minus = k;
                plus[axis] += h;
                minus[axis] -= h;
                let above = projector(&resolve(plus)?.vectors);
                let below = projector(&resolve(minus)?.vectors);
                let derivative =
                    Mat::from_fn(n, n, |i, j| (above[(i, j)] - below[(i, j)]) / (2.0 * h));
                let x = spin_free_operator(&position[axis]);
                let i_x = Mat::from_fn(n, n, |i, j| c64::new(0.0, 1.0) * x[(i, j)]);
                gradients.push(
                    coefficients.adjoint() * (&metric * derivative * &metric - i_x) * coefficients,
                );
            }
            for axis in 0..3 {
                let first = &gradients[(axis + 1) % 3];
                let second = &gradients[(axis + 2) % 3];
                let mut value = local[axis];
                for v in occupied..n {
                    for o in 0..occupied {
                        let energy = eigen.values[v] + eigen.values[o] - 2.0 * mu;
                        value += energy * (first[(v, o)].conj() * second[(v, o)]).im;
                    }
                }
                result[axis] += point.weight * value / (SPEED_OF_LIGHT_AU * primitive.volume());
            }
        }
    }
    Ok(total)
}
