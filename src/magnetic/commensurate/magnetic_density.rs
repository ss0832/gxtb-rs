// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Covariant density images of an integer-filled magnetic Bloch pencil.
//!
//! Magnetic translations attach a phase to an AO pair. The field-dependent
//! coefficient can be transported back to an ordinary primitive-cell image
//! by removing both this phase and the magnetic-cell Bloch phase.
//! See [Brown (1964)](https://doi.org/10.1103/PhysRev.133.A1038).

use faer::{Mat, c64};

use super::MagneticSupercell;
use crate::error::{GxtbError, Result};
use crate::molecule::dot;
use crate::periodic::complex::generalized_hermitian_eigen;
use crate::periodic::{KGridKind, Lattice, kpoint_grid};

/// Field-dependent density in the primitive-cell AO image representation.
/// Each contribution describes one spin channel.
#[derive(Clone, Debug)]
pub struct MagneticPrimitiveDensity {
    /// Primitive translation in integer lattice coordinates per image.
    pub translations: Vec<[i64; 3]>,
    /// AO pair density with the magnetic parallel-transport phase removed.
    pub images: Vec<Mat<c64>>,
    /// Number of electrons per primitive cell from the magnetic Bloch trace.
    pub electron_count: f64,
    /// The electron count from the density and overlap image contraction.
    pub image_electron_count: f64,
    /// Largest absolute density difference between the transported columns
    /// and their mean. A mesh closed under the magnetic translations can
    /// reproduce primitive covariance.
    pub column_covariance_residual: f64,
    /// Sampled indirect gap in Hartree when both band sets are present.
    pub sampled_gap: Option<f64>,
}

impl MagneticSupercell<'_> {
    /// Occupied covariant density of the magnetic pencil on a uniform
    /// magnetic reciprocal mesh. The density is averaged over the magnetic
    /// columns, with an explicit residual for this projection.
    ///
    /// # Errors
    /// Requires a valid integer filling, a positive sampled indirect gap
    /// for a partially filled band set, a positive overlap, and
    /// commensuration of the magnetic cell.
    pub fn primitive_density(
        &self,
        mesh: [usize; 3],
        occupied_bands: usize,
    ) -> Result<MagneticPrimitiveDensity> {
        let q = self.flux.denominator;
        let nao = self.cell.orbitals();
        if q == 0 || occupied_bands > nao {
            return Err(GxtbError::InvalidInput(format!(
                "magnetic primitive density needs a positive period and a valid filling, got period {q} and {occupied_bands}/{nao} filled"
            )));
        }
        let dimension = q.checked_mul(nao).ok_or_else(|| {
            GxtbError::InvalidInput("magnetic primitive density dimension overflows".into())
        })?;
        let n_occupied = q * occupied_bands;
        let has_band_gap = n_occupied > 0 && n_occupied < dimension;
        let geometry = self.transverse_magnetic_geometry()?;
        let lattice = Lattice::new(self.supercell_vectors())?;
        let points = kpoint_grid(&lattice, mesh, KGridKind::GammaCentered)?;
        let placements = self
            .cell
            .translations
            .iter()
            .flat_map(|&translation| {
                (0..q).map(move |column| self.place_image(column, translation, geometry))
            })
            .collect::<Vec<_>>();
        let unphasing = placements
            .iter()
            .map(|placement| {
                Mat::from_fn(nao, nao, |i, j| self.image_phase(placement, i, j).conj())
            })
            .collect::<Vec<_>>();
        let mut covariant = vec![Mat::<c64>::zeros(nao, nao); placements.len()];
        let mut electron_count = 0.0;
        let mut bottom_empty = f64::INFINITY;
        let mut top_filled = f64::NEG_INFINITY;
        for point in points {
            let (fock, metric) = self.bloch_cartesian(point.cartesian)?;
            let eigen = generalized_hermitian_eigen(&fock, &metric)?;
            if has_band_gap {
                top_filled = top_filled.max(eigen.values[n_occupied - 1]);
                bottom_empty = bottom_empty.min(eigen.values[n_occupied]);
            }
            let occupied = eigen.vectors.subcols(0, n_occupied);
            let density = occupied * occupied.adjoint();
            let mut trace = 0.0;
            for i in 0..dimension {
                for j in 0..dimension {
                    trace += (density[(i, j)] * metric[(j, i)]).re;
                }
            }
            electron_count += point.weight * trace / q as f64;
            for ((placement, unphase), block) in
                placements.iter().zip(&unphasing).zip(&mut covariant)
            {
                let angle = -dot(point.cartesian, placement.bloch_translation);
                let factor = point.weight * c64::new(angle.cos(), angle.sin());
                let row = placement.column * nao;
                let col = placement.wrapped_column * nao;
                for i in 0..nao {
                    for j in 0..nao {
                        block[(i, j)] += factor * unphase[(i, j)] * density[(row + i, col + j)];
                    }
                }
            }
        }
        let sampled_gap = has_band_gap.then_some(bottom_empty - top_filled);
        if let Some(gap) = sampled_gap
            && !(gap.is_finite() && gap > 0.0)
        {
            return Err(GxtbError::InvalidInput(format!(
                "magnetic primitive density needs a sampled indirect gap, got {gap:.8e} Eh"
            )));
        }

        let mut image_electron_count = 0.0;
        let mut column_covariance_residual = 0.0_f64;
        let mut images = Vec::with_capacity(self.cell.translations.len());
        for (image, columns) in covariant.chunks_exact(q).enumerate() {
            let mean = Mat::from_fn(nao, nao, |i, j| {
                columns.iter().map(|p| p[(i, j)]).sum::<c64>() / q as f64
            });
            for i in 0..nao {
                for j in 0..nao {
                    let s = self.cell.images.values(image, (i, j))[1];
                    image_electron_count += (mean[(i, j)] * s.conj()).re;
                    for column in columns {
                        column_covariance_residual =
                            column_covariance_residual.max((column[(i, j)] - mean[(i, j)]).norm());
                    }
                }
            }
            images.push(mean);
        }
        Ok(MagneticPrimitiveDensity {
            translations: self.cell.translations.clone(),
            images,
            electron_count,
            image_electron_count,
            column_covariance_residual,
            sampled_gap,
        })
    }
}
