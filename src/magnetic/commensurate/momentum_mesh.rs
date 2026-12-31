// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Self-consistent finite field on a mesh of magnetic crystal momenta.
//!
//! The magnetic translations of the `q × 1` cell commute, so a Γ-centred mesh
//! `N₀ × N₁ × N₂` of its Bloch momenta is the Γ point of the `N`-fold
//! magnetic supercell with `q N₀` columns. The shared density, the charges
//! and the exchange kernel are assembled there from all momenta at once, in
//! the metric of the magnetic translations. This is the Born–von Kármán route
//! that the field-free mesh of this crate uses as well.
//!
//! The mesh is centred at the zero of the Landau gauge. Moving the crystal
//! rigidly through the gauge twists the boundary phases and so shifts the
//! mesh; lattice translations map it onto itself, and the shift disappears
//! with a dense mesh as it does for any choice of field-free mesh origin.
//! See [Zak (1964)](https://doi.org/10.1103/PhysRev.134.A1602).

use super::self_consistent::{restricted_gamma, unrestricted_gamma};
use super::{
    CommensurateField, CommensurateFlux, DEFAULT_FLUX_TOLERANCE, DEFAULT_MAX_DENOMINATOR,
    FluxOrientation, FluxRequest, MagneticGammaScf, MagneticGammaUnrestrictedScf, cross_product,
};
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::magnetic::scf_complex::ComplexScfOptions;
use crate::molecule::{Molecule, norm};
use crate::{GxtbCalculator, phonon::supercell::build_supercell};

/// The magnetic field of a periodic magnetic SCF.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MagneticFluxRequest {
    /// A field normal to the plane of two lattice vectors. The first axis
    /// carries the columns of the magnetic cell.
    Plane {
        /// The two lattice axes of the flux plane.
        plane: (usize, usize),
        /// The flux per primitive plane, or the field that produces it.
        flux: FluxRequest,
    },
    /// The fluxes `numerators[k]/denominator` through the three faces of a
    /// bulk cell, face `k` opposite to the lattice vector `k`.
    Faces {
        /// The three numerators.
        numerators: [i64; 3],
        /// The common denominator.
        denominator: usize,
    },
    /// A Cartesian field in atomic units, in any commensurate direction.
    Field([f64; 3]),
}

/// Controls of [`periodic_magnetic_scf`].
#[derive(Clone, Debug)]
pub struct MagneticMeshOptions {
    /// Γ-centred mesh along the vectors of the magnetic cell. For
    /// [`MagneticFluxRequest::Plane`] these are the lattice vectors with the
    /// column vector lengthened `q` times; otherwise the vectors of the
    /// transformed basis, the first one lengthened `q` times.
    pub mesh: [usize; 3],
    /// Largest accepted flux denominator.
    pub max_denominator: usize,
    /// Largest distance, in flux quanta, between a requested field and the
    /// commensurate one.
    pub flux_tolerance: f64,
    /// Convergence controls. The electronic temperature is taken from the
    /// reference options, which both calculations share.
    pub scf: ComplexScfOptions,
}

impl Default for MagneticMeshOptions {
    fn default() -> Self {
        Self {
            mesh: [1; 3],
            max_denominator: DEFAULT_MAX_DENOMINATOR,
            flux_tolerance: DEFAULT_FLUX_TOLERANCE,
            scf: ComplexScfOptions::default(),
        }
    }
}

/// The converged Γ solution of the Born–von Kármán magnetic supercell.
#[derive(Clone, Debug)]
pub enum MagneticMeshSolution {
    /// Closed shell.
    Restricted(Box<MagneticGammaScf>),
    /// Collinear open shell at fixed spin populations.
    Unrestricted(Box<MagneticGammaUnrestrictedScf>),
}

/// Result of [`periodic_magnetic_scf`]. Energies are per primitive cell.
#[derive(Clone, Debug)]
pub struct MagneticMeshScf {
    /// The flux per primitive flux plane, in lowest terms.
    pub flux: CommensurateFlux,
    /// The Cartesian field in atomic units.
    pub field_au: [f64; 3],
    /// The primitive basis used, in terms of the supplied one.
    pub lattice_transform: [[i64; 3]; 3],
    /// The two axes of that basis that carry the flux.
    pub plane: (usize, usize),
    /// Primitive cells along each axis of the Born–von Kármán supercell.
    pub replication: [usize; 3],
    /// Electronic (free) energy in the field.
    pub energy: f64,
    /// Electronic (free) energy of the zero-field reference on the same
    /// supercell. It samples the momenta of the supercell, that is the mesh
    /// `replication`.
    pub reference_energy: f64,
    /// Cycles of the zero-field reference.
    pub reference_cycles: usize,
    /// The supercell solution.
    pub solution: MagneticMeshSolution,
}

impl MagneticMeshScf {
    /// Whether the field calculation converged.
    pub fn converged(&self) -> bool {
        match &self.solution {
            MagneticMeshSolution::Restricted(result) => result.scf.converged,
            MagneticMeshSolution::Unrestricted(result) => result.scf.converged,
        }
    }
}

/// Re-converge a crystal in a commensurate magnetic field on a mesh of
/// magnetic momenta.
///
/// `scf` sets the model and the zero-field reference. Its momentum mesh must
/// be left at Γ, since [`MagneticMeshOptions::mesh`] replaces it. The field
/// couples to the orbital motion with the pair-midpoint London phases and
/// kinetic terms of [`super::periodic_magnetic_gamma_scf`]; the collinear
/// spin-Zeeman energy of fixed populations is the constant of
/// [`super::MagneticSupercell::for_spin`] and is not included.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for an incommensurate field, a zero mesh
/// division, a mesh or an electric field in `scf`, a supplied anisotropy
/// matrix, or a zero-field reference that does not converge.
pub fn periodic_magnetic_scf(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    mut scf: GeneratedScfOptions,
    request: MagneticFluxRequest,
    options: &MagneticMeshOptions,
) -> Result<MagneticMeshScf> {
    let lattice = primitive.cell().ok_or_else(|| {
        GxtbError::InvalidInput("the periodic magnetic SCF needs a periodic cell".into())
    })?;
    if options.mesh.contains(&0) {
        return Err(GxtbError::InvalidInput(
            "every division of the magnetic momentum mesh must be positive".into(),
        ));
    }
    if scf.kpoint_grid.is_some_and(|mesh| mesh != [1; 3]) {
        return Err(GxtbError::InvalidInput(
            "set the momentum mesh of the periodic magnetic SCF in its own options; the \
             reference mesh must stay at Γ"
                .into(),
        ));
    }
    let identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let (cell, transform, flux, field_au, orientation) = match request {
        MagneticFluxRequest::Plane { plane, flux } => {
            if plane.0 >= 3 || plane.1 >= 3 || plane.0 == plane.1 {
                return Err(GxtbError::InvalidInput(
                    "the flux plane needs two distinct lattice axes".into(),
                ));
            }
            let vectors = lattice.vectors();
            let normal = cross_product(vectors[plane.0], vectors[plane.1]);
            let area = norm(normal);
            let flux = flux.resolve(area, options.max_denominator, options.flux_tolerance)?;
            (
                primitive.clone(),
                identity,
                flux,
                normal.map(|x| x * flux.field_au / area),
                FluxOrientation::PlaneNormal(plane),
            )
        }
        MagneticFluxRequest::Faces { .. } | MagneticFluxRequest::Field(_) => {
            let field = match request {
                MagneticFluxRequest::Field(field) => CommensurateField::from_field(
                    lattice,
                    field,
                    options.max_denominator,
                    options.flux_tolerance,
                )?,
                MagneticFluxRequest::Faces {
                    numerators,
                    denominator,
                } => CommensurateField::from_face_fluxes(lattice, numerators, denominator)?,
                MagneticFluxRequest::Plane { .. } => unreachable!("matched above"),
            };
            if field.flux.denominator > options.max_denominator {
                return Err(GxtbError::InvalidInput(format!(
                    "the magnetic cell of these face fluxes holds {} primitive cells, above the \
                     budget of {}",
                    field.flux.denominator, options.max_denominator
                )));
            }
            (
                field.primitive(primitive)?,
                field.transform,
                field.flux,
                field.field_au,
                CommensurateField::ORIENTATION,
            )
        }
    };

    let overflow =
        || GxtbError::InvalidInput("the magnetic momentum mesh is too large".to_string());
    let plane = orientation.plane();
    let columns = flux
        .denominator
        .checked_mul(options.mesh[plane.0])
        .ok_or_else(overflow)?;
    let mut replication = options.mesh;
    replication[plane.0] = columns;
    let cells = replication
        .iter()
        .try_fold(1usize, |total, &n| total.checked_mul(n))
        .ok_or_else(overflow)?;
    // The flux through one column of the supercell: `N₁` primitive planes.
    let numerator = [options.mesh[plane.0], options.mesh[plane.1]]
        .into_iter()
        .try_fold(flux.numerator, |total, n| {
            total.checked_mul(i64::try_from(n).ok()?)
        })
        .ok_or_else(overflow)?;
    let supercell_flux = CommensurateFlux {
        numerator,
        denominator: columns,
        flux_quanta: numerator as f64 / columns as f64,
        cell_area_bohr2: flux.cell_area_bohr2 * options.mesh[plane.1] as f64,
        ..flux
    };
    // The columns are the outer index of the supercell.
    let mut inner = options.mesh;
    inner[plane.0] = 1;
    let mut outer = [1; 3];
    outer[plane.0] = columns;
    let supercell = build_supercell(&build_supercell(&cell, inner)?.molecule, outer)?.molecule;

    scf.include_derivative_buffers = false;
    let mut controls = options.scf.clone();
    controls.electronic_kt = scf.resolved_electronic_kt();
    let state = calculator.generate_scf_state(&supercell, scf)?;
    let (energy, solution) = if state.unrestricted_scf.is_some() {
        let result = unrestricted_gamma(&state, supercell_flux, orientation, &controls)?;
        (
            result.scf.energy,
            MagneticMeshSolution::Unrestricted(Box::new(result)),
        )
    } else {
        let result = restricted_gamma(&state, supercell_flux, orientation, &controls)?;
        (
            result.scf.energy,
            MagneticMeshSolution::Restricted(Box::new(result)),
        )
    };
    Ok(MagneticMeshScf {
        flux,
        field_au,
        lattice_transform: transform,
        plane,
        replication,
        energy: energy / cells as f64,
        reference_energy: state.scf.energy_electronic / cells as f64,
        reference_cycles: state.scf.cycles,
        solution,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::{build_periodic_band_blocks, periodic_band_cutoff};
    use crate::magnetic::commensurate::{MagneticCell, MagneticSupercell};
    use crate::periodic::Lattice;
    use crate::periodic::complex::generalized_hermitian_eigen;
    use crate::{Atom, ParameterStore};

    /// The one-electron pencil of the supercell holds exactly the magnetic
    /// Bloch momenta of the Γ-centred mesh: its spectrum is the union of the
    /// spectra of the `q × 1` pencils built from the primitive images alone.
    #[test]
    fn the_supercell_unfolds_onto_the_mesh_of_magnetic_momenta() -> Result<()> {
        let atoms = [[0.12, -0.04, 0.01], [1.35, 0.31, 0.45]].map(|position| Atom {
            atomic_number: 1,
            position,
        });
        let lattice = Lattice::new([[5.6, 0.0, 0.0], [0.4, 5.9, 0.0], [-0.3, 0.5, 6.3]])?;
        let primitive = Molecule::new(atoms.to_vec(), 0)?.with_cell(lattice.clone());
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
        let scf = GeneratedScfOptions {
            include_derivative_buffers: false,
            include_aes: false,
            include_acp: false,
            include_h0_anisotropy: false,
            include_d4: false,
            ..GeneratedScfOptions::default()
        };
        for (numerators, denominator, mesh) in [
            ([0, 0, 1], 2, [2, 3, 2]),
            ([1, 0, -1], 3, [2, 2, 1]),
            ([1, 1, 1], 2, [1, 3, 2]),
        ] {
            let request = MagneticFluxRequest::Faces {
                numerators,
                denominator,
            };
            let options = MagneticMeshOptions {
                mesh,
                ..MagneticMeshOptions::default()
            };
            let result =
                periodic_magnetic_scf(&calculator, &primitive, scf.clone(), request, &options)?;
            let MagneticMeshSolution::Restricted(solution) = &result.solution else {
                panic!("closed shell expected");
            };
            let folded =
                generalized_hermitian_eigen(&solution.core.to_faer(), &solution.overlap.to_faer())?
                    .values;

            let field = CommensurateField::from_face_fluxes(&lattice, numerators, denominator)?;
            let cell = field.primitive(&primitive)?;
            let state = calculator.generate_scf_state(&cell, scf.clone())?;
            let shells = &state.scc_potential.shells;
            let mut blocks = build_periodic_band_blocks(
                &cell,
                &field.lattice,
                shells,
                &state.scc_options,
                periodic_band_cutoff(shells),
            )?;
            let translations: Vec<[f64; 3]> = blocks
                .images
                .iter()
                .map(|image| image.translation)
                .collect();
            // The Γ reference carries exactly normalized orbitals.
            let home = blocks
                .images
                .iter()
                .position(|image| image.is_home())
                .expect("home image");
            for i in 0..state.ao_count {
                let folded: f64 = blocks.raw_overlap.iter().map(|block| block[(i, i)]).sum();
                blocks.raw_overlap[home][(i, i)] += state.overlap[(i, i)] - folded;
            }
            let centres = shells
                .iter()
                .flat_map(|shell| std::iter::repeat_n(shell.center, shell.ao_count))
                .collect();
            let images = MagneticCell::from_bloch_blocks(
                field.lattice.clone(),
                centres,
                &translations,
                &blocks.h0,
                &blocks.raw_overlap,
                result.plane,
            )?
            .with_field_along_lattice_vector()?
            .with_pair_midpoint_kinetic(&state)?;
            let magnetic = MagneticSupercell::new(&images, field.flux);
            let mut union = Vec::new();
            for index in 0..mesh.iter().product::<usize>() {
                let k = [
                    (index % mesh[0]) as f64 / mesh[0] as f64,
                    (index / mesh[0] % mesh[1]) as f64 / mesh[1] as f64,
                    (index / (mesh[0] * mesh[1])) as f64 / mesh[2] as f64,
                ];
                union.extend(magnetic.solve_at(k)?.values);
            }
            union.sort_by(f64::total_cmp);
            assert_eq!(union.len(), folded.len());
            let error = union
                .iter()
                .zip(&folded)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            println!("faces {numerators:?}/{denominator}, mesh {mesh:?}: {error:e} Eh");
            assert!(error < 1e-9);
        }
        Ok(())
    }
}
