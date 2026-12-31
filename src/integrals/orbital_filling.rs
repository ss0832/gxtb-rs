// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The orbital eigenproblem of the Fock-mixing SCF drivers.
//!
//! The drivers ask three things of the overlap: the density that
//! a Fock fills, its spectrum, and the orthonormal image of a
//! commutator. A molecule and a Γ cell answer them with one real eigenproblem
//! of the whole AO space. A k-point mesh answers them on the Born–von Kármán
//! supercell with one complex pencil per k point (periodic/THEORY.md §6): the
//! Fock of each channel is folded from its first block row, every k is
//! diagonalized on its own, and ONE level per channel fills the whole mesh, so
//! that `N_α` and `N_β` of the supercell are conserved separately.
//!
//! Every other step of the drivers is shared, so an unrestricted mesh follows
//! the trajectory of the unrestricted Γ supercell with the primitive
//! translations imposed on both spin densities. A lower state that breaks
//! them (an antiferromagnetic order that does not fit in the primitive cell,
//! say) is outside the search by construction.

use super::kscf::PreparedKpointMetric;
use super::*;
use crate::periodic::torus::TorusAlgebra;
use crate::scf::GeneralizedEigenContext;

/// The orbital eigenproblem of one SCF (module docs).
pub(crate) enum OrbitalFilling<'a> {
    /// One real pencil of the whole AO space.
    Global(GeneralizedEigenContext),
    /// One complex pencil per k point of the mesh.
    Bloch(BlochFilling<'a>),
}

/// The k-split eigenproblem of a mesh.
pub(crate) struct BlochFilling<'a> {
    metric: PreparedKpointMetric<'a>,
    torus: TorusAlgebra,
    /// `S^{−1/2}`: the inner products of orthonormal residuals, all an
    /// accelerator reads, do not depend on the orthonormal basis.
    orthonormal: Matrix,
}

impl<'a> OrbitalFilling<'a> {
    /// The filling of `overlap`, split over the mesh of `kpoints` when given.
    pub(crate) fn new(overlap: &'a Matrix, kpoints: Option<&'a KpointSpec>) -> Result<Self> {
        let Some(spec) = kpoints else {
            return Ok(Self::Global(GeneralizedEigenContext::new(overlap)?));
        };
        let torus = TorusAlgebra::new(spec.factors, overlap.nrows())?;
        let orthonormal = torus.inverse_square_root(overlap)?;
        Ok(Self::Bloch(BlochFilling {
            metric: PreparedKpointMetric::new(overlap, spec)?,
            torus,
            orthonormal,
        }))
    }

    /// The density that `electrons` fill in `fock` at `degeneracy` electrons
    /// per orbital, and the ascending spectrum.
    pub(crate) fn iteration_density(
        &self,
        fock: &Matrix,
        electrons: usize,
        degeneracy: usize,
        kt: f64,
    ) -> Result<(Matrix, Vec<f64>)> {
        match self {
            Self::Global(eigen) => eigen.iteration_density(fock, electrons, degeneracy, kt),
            Self::Bloch(bloch) => {
                let (density, bands) =
                    bloch.metric.density_step(fock, electrons, degeneracy, kt)?;
                Ok((density, bands.ascending_energies()))
            }
        }
    }

    /// The ascending spectrum of `fock`.
    pub(crate) fn spectrum(&self, fock: &Matrix) -> Result<Vec<f64>> {
        match self {
            Self::Global(eigen) => Ok(eigen.eigen(fock)?.values),
            Self::Bloch(bloch) => Ok(bloch
                .metric
                .density_step(fock, 0, 1, 0.0)?
                .1
                .ascending_energies()),
        }
    }

    /// The orthonormal image of an antisymmetric commutator.
    pub(crate) fn orthonormalize(&self, matrix: &Matrix) -> Result<Matrix> {
        match self {
            Self::Global(eigen) => eigen.orthonormalize(matrix),
            Self::Bloch(bloch) => bloch.torus.mul(
                &bloch.torus.mul(&bloch.orthonormal, matrix)?,
                &bloch.orthonormal,
            ),
        }
    }
}

/// `W = Σ_σ S⁻¹ F_σ P_σ = Σ_σp f_p ε_p c_p c_pᵀ` of a mesh, for any
/// occupation. Rebuilding it from the supercell orbitals would fill a level
/// that is degenerate at the Fermi energy (a `±k` pair, say) by one orbital of
/// the solver's choice, where `P_σ` holds the mean of the pair.
pub(crate) fn mesh_energy_weighted_density(
    overlap: &Matrix,
    spec: &KpointSpec,
    channels: [(&Matrix, &Matrix); 2],
) -> Result<Matrix> {
    let torus = TorusAlgebra::new(spec.factors, overlap.nrows())?;
    let root = torus.inverse_square_root(overlap)?;
    let inverse = torus.mul(&root, &root)?;
    let mut weighted = Matrix::zeros(overlap.nrows(), overlap.ncols());
    for (fock, density) in channels {
        weighted.add_assign(&torus.mul(&torus.mul(&inverse, fock)?, density)?)?;
    }
    weighted.symmetrize();
    Ok(weighted)
}
