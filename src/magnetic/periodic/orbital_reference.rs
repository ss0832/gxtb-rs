// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Projected orbital magnetization of a static g-xTB Bloch reference.

use crate::dfpt::dk_sternheimer::{BlochImages, hermitian_bloch_derivative};
use crate::dfpt::field::primitive_ao_positions;
use crate::dfpt::ground_state::{BlochGroundState, ReferenceChannel};
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfState;
use crate::periodic::Lattice;
use faer::{Mat, c64};

use super::gaussian_moment::GaussianMomentImages;
use super::{PeriodicMagneticBlochPoint, projected_orbital_moment_at_k};

pub(super) struct OrbitalReference {
    pub lattice: Lattice,
    pub replication: [usize; 3],
    pub channels: Vec<OrbitalChannel>,
}

pub(super) struct OrbitalChannel {
    pub occupied: usize,
    pub chemical_potential: f64,
    pub ground: BlochGroundState,
    pub centres: Vec<[f64; 3]>,
    pub images: BlochImages,
    moments: GaussianMomentImages,
}

pub(super) struct OrbitalPoint {
    pub k: [f64; 3],
    fock: Mat<c64>,
    overlap: Mat<c64>,
    fock_momentum: [Mat<c64>; 3],
    overlap_momentum: [Mat<c64>; 3],
    position: [Mat<c64>; 3],
    angular_momentum: [Mat<c64>; 3],
    basis_curvature: [Mat<c64>; 3],
}

impl OrbitalPoint {
    pub fn pencil(&self) -> PeriodicMagneticBlochPoint<'_> {
        PeriodicMagneticBlochPoint {
            fock: &self.fock,
            overlap: &self.overlap,
            fock_momentum: &self.fock_momentum,
            overlap_momentum: &self.overlap_momentum,
            position: &self.position,
            angular_momentum: &self.angular_momentum,
            basis_curvature: Some(&self.basis_curvature),
        }
    }
}

impl OrbitalChannel {
    pub fn point(&self, fractional: [f64; 3]) -> Result<OrbitalPoint> {
        let k = self.images.cartesian_k(fractional);
        let fock = self.images.fock_derivative(k, &[])?;
        let fock_momentum = [
            self.images.fock_derivative(k, &[0])?,
            self.images.fock_derivative(k, &[1])?,
            self.images.fock_derivative(k, &[2])?,
        ];
        let metric = |axes| {
            hermitian_bloch_derivative(&self.images.overlap, &self.images.translations, k, axes)
        };
        let overlap = metric(&[])?;
        let overlap_momentum = [metric(&[0])?, metric(&[1])?, metric(&[2])?];
        let (position, angular_momentum, basis_curvature) =
            self.moments.fold(&self.images.translations, k, &overlap)?;
        Ok(OrbitalPoint {
            k,
            fock,
            overlap,
            fock_momentum,
            overlap_momentum,
            position,
            angular_momentum,
            basis_curvature,
        })
    }
}

impl OrbitalReference {
    pub fn new(state: &GeneratedScfState) -> Result<Self> {
        let molecule = &state.scc_potential.molecule;
        let lattice = molecule.cell().ok_or_else(|| {
            GxtbError::InvalidInput("orbital magnetization requires a periodic cell".into())
        })?;
        if state.magnetic_field.is_some() {
            return Err(GxtbError::InvalidInput(
                "the real Bloch reference cannot represent a finite magnetic field".into(),
            ));
        }
        crate::calculator::require_converged_probe(state, "projected orbital magnetization")?;
        crate::hessian::cpscf::refuse_smeared_reference(
            &state.electronic_state,
            "projected orbital magnetization",
        )?;
        let replication = state.scc_options.kpoint_grid.unwrap_or([1; 3]);
        let ground_states = if state.unrestricted_scf.is_some() {
            [ReferenceChannel::Alpha, ReferenceChannel::Beta]
                .into_iter()
                .map(|channel| {
                    BlochGroundState::from_supercell_state_for_spin(
                        state,
                        molecule,
                        replication,
                        channel,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![BlochGroundState::from_supercell_state(
                state,
                molecule,
                replication,
            )?]
        };
        let mut channels = Vec::with_capacity(ground_states.len());
        for ground in ground_states {
            let occupied = ground.occupied_bands()?;
            if occupied >= ground.nao_primitive {
                return Err(GxtbError::InvalidInput(format!(
                    "the {} orbital space has no empty bands for projected orbital magnetization",
                    ground.channel.label()
                )));
            }
            let (mut highest_occupied, mut lowest_empty) = (f64::NEG_INFINITY, f64::INFINITY);
            let chemical_potential = if occupied == 0 {
                0.0
            } else {
                for index in 0..ground.kpoints().len() {
                    let eigen = ground.eigen_at(index)?;
                    highest_occupied = highest_occupied.max(eigen.values[occupied - 1]);
                    lowest_empty = lowest_empty.min(eigen.values[occupied]);
                }
                if lowest_empty - highest_occupied <= 2.0e-10 {
                    return Err(GxtbError::InvalidInput(format!(
                        "the {} reference has no insulating gap over the complete Bloch grid",
                        ground.channel.label()
                    )));
                }
                0.5 * (highest_occupied + lowest_empty)
            };
            let centres = primitive_ao_positions(state, molecule, ground.nao_primitive)?;
            let shells = &state.scc_potential.shells;
            let home_end = shells.partition_point(|shell| shell.ao_offset < ground.nao_primitive);
            let images = BlochImages::of_unaliased_metric(&ground, &centres, state, molecule)?;
            let moments = GaussianMomentImages::from_unfolded_metric(
                &shells[..home_end],
                &images.translations,
                &images.overlap,
            )?;
            channels.push(OrbitalChannel {
                occupied,
                chemical_potential,
                ground,
                centres,
                images,
                moments,
            });
        }
        let primitive_vectors =
            std::array::from_fn(|a| lattice.vectors()[a].map(|x| x / replication[a] as f64));
        let lattice = Lattice::with_periodicity(primitive_vectors, lattice.periodicity())?;
        Ok(Self {
            lattice,
            replication,
            channels,
        })
    }
}

pub(super) fn orbital_magnetization_of_reference(state: &GeneratedScfState) -> Result<[f64; 3]> {
    let reference = OrbitalReference::new(state)?;
    let mut magnetization = [0.0; 3];
    for channel in &reference.channels {
        if channel.occupied == 0 {
            continue;
        }
        let weight =
            channel.ground.kpoint_weight() * channel.ground.f_max() / reference.lattice.volume();
        for &fractional in channel.ground.kpoints() {
            let point = channel.point(fractional)?;
            let result = projected_orbital_moment_at_k(
                &point.pencil(),
                channel.occupied,
                channel.chemical_potential,
                None,
            )?;
            for (sum, value) in magnetization.iter_mut().zip(result.moment) {
                *sum += weight * value;
            }
        }
    }
    Ok(magnetization)
}
