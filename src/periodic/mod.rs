// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic boundary conditions for g-xTB: 3D bulk, and — with a per-axis
//! [`Periodicity`] mask — 2D slabs and 1D chains.
//!
//! The frozen theory conventions live in `src/periodic/THEORY.md` — read it
//! before touching periodic code. The official g-xTB is molecular-only, so
//! this extension has NO oracle; correctness rests on the internal
//! machine-precision gates listed there (§9, and §13 for the reduced
//! periodicities).
//!
//! Module map (built up over the PBC phases):
//! - [`lattice`] — the cell (row lattice vectors, reciprocal, volume,
//!   fractional transforms, strain) and its periodicity mask.
//! - [`neighbors`] — finite lattice-translation sets for real-space lattice
//!   sums with cutoffs (mask-aware).
//! - [`neighborlist`] — the cell (Verlet) list of design §12 (neighbour lists): the same pair
//!   set and the same ENUMERATION ORDER as the `O(N²)` loops, so routing a
//!   production pair term through it is bit-identical.
//! - [`reduced`] — what a slab or chain computed with the 3D Ewald sum over
//!   its vacuum-padded cell actually is, measured and gated.
//! - [`ewald`] — the Ewald sum of the periodic electrostatics, with the
//!   neutralizing background that removes the `G = 0` member.
//! - [`ewald_q`] — the `q`-PHASED kernel `Γ̃_q`, which KEEPS `G = 0` (at
//!   `q ≠ 0` it is finite and there is no background term); a different
//!   object from [`ewald`], not a special case of it.
//! - [`ewald_matfree`] — the matrix-free application of design §12 (the Ewald structure-factor route), so the
//!   dense `γ₂` is never formed at large `N`.
//! - [`kpoints`] — the Γ-centred Monkhorst-Pack grid and its weights.
//! - [`complex`] — Bloch folding of real-space image blocks into `M(k)`.
//! - [`bandstructure`] — k paths, band interpolation and the DOS.
//! - [`band_report`] — the reported bands/DOS object the three surfaces share.
//!
//! (This map listed only the first four entries, i.e. it
//! omitted the Ewald sum, the k-point grid and the band structure — the core
//! of the periodic SCF.)

pub mod band_report;
pub mod bandstructure;
pub mod complex;
pub mod ewald;
pub mod ewald_matfree;
pub mod ewald_q;
pub mod kpoints;
pub mod lattice;
pub mod neighborlist;
pub mod neighbors;
pub mod reduced;
pub(crate) mod torus;

pub use bandstructure::{
    BandStructure, DensityOfStates, KPath, KPathVertex, MinimumImageBlocks, density_of_states,
    interpolate_bands, interpolate_bands_minimum_image, parse_k_path, sample_k_path,
};
pub use complex::{ComplexEigenDecomposition, bloch_matrix, generalized_hermitian_eigen};
pub use ewald::EwaldSummation;
pub use ewald_matfree::{EwaldKernelOperator, StructureFactors};
pub use kpoints::{KGridKind, KPoint, kpoint_grid, time_reversal_reduce};
pub use lattice::{Lattice, Periodicity, SoftminImage};
pub use neighborlist::{
    HOME_IMAGE, NeighborImage, NeighborPair, PairNeighborList, PairOrder, SelfPairs, pair_images,
};
pub use neighbors::{
    LatticeImage, LatticeTranslations, lattice_translations_iter, lattice_translations_iter_bulk,
    lattice_translations_within, lattice_translations_within_bulk, pair_margin,
};
pub use reduced::{
    StackElectrostatics, stack_electrostatics, stack_electrostatics_for_state,
};

use crate::error::{GxtbError, Result};
use crate::molecule::{Atom, Molecule};

/// Replicate a periodic cell `n1×n2×n3` (validation workhorse: every
/// size-extensive quantity must be exactly `n1·n2·n3`-fold on the supercell —
/// THEORY.md §9 gate 3). Atom order: home cell first, then images in the
/// deterministic order of the replica loop; charge/multiplicity scale with
/// the replica count. The periodicity mask is carried over; a factor above 1
/// along a non-periodic axis is refused (there is nothing to replicate along a
/// vacuum direction — the "supercell" would stack copies of the slab).
pub fn supercell(molecule: &Molecule, factors: [usize; 3]) -> Result<Molecule> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput("supercell requires a periodic molecule".to_string())
    })?;
    if factors.contains(&0) {
        return Err(GxtbError::InvalidInput(format!(
            "supercell factors must be positive, got {factors:?}"
        )));
    }
    for axis in cell.periodicity().vacuum_axes() {
        if factors[axis] != 1 {
            return Err(GxtbError::InvalidInput(format!(
                "supercell factor {} along lattice vector a{} is meaningless: that axis is not \
                 periodic (pbc {}), so there are no repeats to replicate — use 1 there",
                factors[axis],
                axis + 1,
                cell.periodicity()
            )));
        }
    }
    let replicas = kpoints::grid_points(factors)?;
    let too_large = || {
        GxtbError::InvalidInput(format!(
            "a supercell of {factors:?} replicas exceeds the representable size"
        ))
    };
    let atom_count = replicas.checked_mul(molecule.len()).ok_or_else(too_large)?;
    let unpaired = usize::from(molecule.spin_multiplicity() - 1)
        .checked_mul(replicas)
        .ok_or_else(too_large)?;
    let multiplicity = u8::try_from(unpaired.saturating_add(1))
        .map_err(|_| GxtbError::InvalidInput(format!(
            "a supercell of {replicas} cells with {} unpaired electrons each exceeds the largest \
             spin multiplicity this crate represents (255); use a smaller supercell or k mesh",
            molecule.spin_multiplicity() - 1
        )))?;
    let charge = i32::try_from(i128::from(molecule.total_charge()) * replicas as i128)
        .map_err(|_| too_large())?;
    let mut atoms = kpoints::reserve_points(atom_count)?;
    for n1 in 0..factors[0] {
        for n2 in 0..factors[1] {
            for n3 in 0..factors[2] {
                let shift = cell.translation([n1 as i32, n2 as i32, n3 as i32]);
                for atom in molecule.atoms() {
                    atoms.push(Atom {
                        atomic_number: atom.atomic_number,
                        position: [
                            atom.position[0] + shift[0],
                            atom.position[1] + shift[1],
                            atom.position[2] + shift[2],
                        ],
                    });
                }
            }
        }
    }
    let vectors = cell.vectors();
    let mut scaled = [[0.0; 3]; 3];
    for axis in 0..3 {
        for component in 0..3 {
            scaled[axis][component] = vectors[axis][component] * factors[axis] as f64;
        }
    }
    Ok(Molecule::with_charge_and_multiplicity(
        atoms,
        charge,
        multiplicity,
    )?
    .with_cell(Lattice::with_periodicity(scaled, cell.periodicity())?))
}
