// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! BvK supercell construction with the atom-index convention every phonon
//! routine relies on.
//!
//! CONVENTION (load-bearing): cells are enumerated lexicographically with the
//! THIRD index fastest — `linear = (c1·N₂ + c2)·N₃ + c3` — and the supercell
//! atom list is cell-major, primitive-atom-minor:
//! `supercell_atom(cell, κ) = linear(cell)·nat_prim + κ`. The force-constant
//! extraction and the Fourier phases both index by this rule; changing it in
//! one place and not the other would scramble Φ silently, which is why it
//! lives here once.

use crate::error::{GxtbError, Result};
use crate::molecule::{Atom, Molecule};
use crate::periodic::Lattice;

/// A replicated primitive cell plus the bookkeeping the phonon code needs.
pub struct Supercell {
    /// The supercell molecule (lattice = `N_i · a_i`).
    pub molecule: Molecule,
    /// Replication counts `[N₁, N₂, N₃]`.
    pub replication: [usize; 3],
    /// Atoms in the primitive cell.
    pub primitive_atoms: usize,
    /// Integer cell coordinates, indexed by linear cell index.
    pub cells: Vec<[usize; 3]>,
    /// Cartesian translation of each cell copy (bohr).
    pub translations: Vec<[f64; 3]>,
}

impl Supercell {
    /// Number of primitive-cell copies.
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// The linear index of the cell at integer coordinates (wrapped onto the
    /// torus).
    pub fn linear(&self, coordinates: [i64; 3]) -> usize {
        let n = self.replication;
        let wrap =
            |value: i64, count: usize| -> usize { (value.rem_euclid(count as i64)) as usize };
        (wrap(coordinates[0], n[0]) * n[1] + wrap(coordinates[1], n[1])) * n[2]
            + wrap(coordinates[2], n[2])
    }
}

/// Replicate `primitive` (which must carry a cell) into an `N₁×N₂×N₃` BvK
/// supercell.
pub fn build_supercell(primitive: &Molecule, replication: [usize; 3]) -> Result<Supercell> {
    let lattice = primitive.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "phonons need a periodic cell on the primitive molecule".to_string(),
        )
    })?;
    if replication.contains(&0) {
        return Err(GxtbError::InvalidInput(format!(
            "supercell replication must be positive in every direction, got {replication:?}"
        )));
    }
    let periodic = lattice.periodicity().axes();
    if (0..3).any(|i| !periodic[i] && replication[i] != 1) {
        return Err(GxtbError::InvalidInput(format!(
            "supercell replication {replication:?} repeats a nonperiodic axis of {periodic:?}"
        )));
    }
    let vectors = *lattice.vectors();
    let nat = primitive.len();
    let [n1, n2, n3] = replication;
    let cell_count = replication
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(|| {
            GxtbError::InvalidInput("supercell count exceeds addressable memory".into())
        })?;
    let atom_count = cell_count.checked_mul(nat).ok_or_else(|| {
        GxtbError::InvalidInput("supercell atom count exceeds addressable memory".into())
    })?;
    let charge =
        i32::try_from(i128::from(primitive.total_charge()) * cell_count as i128).map_err(|_| {
            GxtbError::InvalidInput("supercell charge exceeds the representable range".into())
        })?;
    let unpaired = usize::from(primitive.spin_multiplicity() - 1);
    let multiplicity = unpaired
        .checked_mul(cell_count)
        .and_then(|v| v.checked_add(1))
        .and_then(|n| u8::try_from(n).ok())
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "supercell spin multiplicity exceeds the representable range".into(),
            )
        })?;
    let mut cells = Vec::new();
    let mut translations = Vec::new();
    let mut atoms = Vec::new();
    let capacity_error =
        |_| GxtbError::InvalidInput("supercell storage exceeds available memory".into());
    cells
        .try_reserve_exact(cell_count)
        .map_err(capacity_error)?;
    translations
        .try_reserve_exact(cell_count)
        .map_err(capacity_error)?;
    atoms
        .try_reserve_exact(atom_count)
        .map_err(capacity_error)?;
    for c1 in 0..n1 {
        for c2 in 0..n2 {
            for c3 in 0..n3 {
                let translation = [
                    c1 as f64 * vectors[0][0]
                        + c2 as f64 * vectors[1][0]
                        + c3 as f64 * vectors[2][0],
                    c1 as f64 * vectors[0][1]
                        + c2 as f64 * vectors[1][1]
                        + c3 as f64 * vectors[2][1],
                    c1 as f64 * vectors[0][2]
                        + c2 as f64 * vectors[1][2]
                        + c3 as f64 * vectors[2][2],
                ];
                cells.push([c1, c2, c3]);
                translations.push(translation);
                for atom in primitive.atoms() {
                    atoms.push(Atom {
                        atomic_number: atom.atomic_number,
                        position: [
                            atom.position[0] + translation[0],
                            atom.position[1] + translation[1],
                            atom.position[2] + translation[2],
                        ],
                    });
                }
            }
        }
    }

    let super_vectors = [
        [
            vectors[0][0] * n1 as f64,
            vectors[0][1] * n1 as f64,
            vectors[0][2] * n1 as f64,
        ],
        [
            vectors[1][0] * n2 as f64,
            vectors[1][1] * n2 as f64,
            vectors[1][2] * n2 as f64,
        ],
        [
            vectors[2][0] * n3 as f64,
            vectors[2][1] * n3 as f64,
            vectors[2][2] * n3 as f64,
        ],
    ];
    // The spin state replicates FERROMAGNETICALLY: each of the N cells carries
    // the primitive's (m − 1) unpaired electrons, all aligned, so the supercell
    // multiplicity is N·(m − 1) + 1. `Molecule::new` alone would reset it to a
    // singlet, which silently turned an open-shell cell into a closed-shell
    // supercell and walked it past every open-shell refusal downstream.
    let molecule = Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity)?.with_cell(
        Lattice::with_periodicity(super_vectors, lattice.periodicity())?,
    );
    Ok(Supercell {
        molecule,
        replication,
        primitive_atoms: nat,
        cells,
        translations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slabs_and_chains_only_repeat_their_periodic_directions() {
        for axes in [[true, true, false], [false, true, false]] {
            for vacuum in [25., 50.] {
                let mask = crate::periodic::Periodicity::new(axes).unwrap();
                let lattice =
                    Lattice::with_periodicity([[4., 0., 0.], [0., 5., 0.], [0., 0., vacuum]], mask)
                        .unwrap();
                let primitive = Molecule::with_charge_and_multiplicity(
                    vec![Atom {
                        atomic_number: 1,
                        position: [0.1, 0.2, 0.3],
                    }],
                    0,
                    2,
                )
                .unwrap()
                .with_cell(lattice);
                for repetitions in [[1, 1, 1], [1, 2, 1], [2, 1, 1], [1, 1, 2]] {
                    let result = build_supercell(&primitive, repetitions);
                    if (0..3).any(|i| !axes[i] && repetitions[i] > 1) {
                        assert!(result.is_err());
                    } else {
                        let sc = result.unwrap();
                        assert_eq!(sc.molecule.cell().unwrap().periodicity(), mask);
                        assert_eq!(sc.molecule.len(), repetitions.iter().product::<usize>());
                        assert_eq!(
                            sc.molecule.spin_multiplicity() as usize,
                            sc.molecule.len() + 1
                        );
                    }
                }
            }
        }
    }

    /// An open-shell cell stays open shell: a doublet replicated over a
    /// `[2,1,1]` torus is the ferromagnetic triplet, and a singlet stays a
    /// singlet (the pre-fix builder reset every supercell to a singlet).
    #[test]
    fn the_supercell_replicates_the_spin_state_ferromagnetically() {
        let cell = Lattice::new([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).expect("cell");
        let atoms = vec![Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 0.0],
        }];
        let doublet = Molecule::with_charge_and_multiplicity(atoms.clone(), 0, 2)
            .expect("H doublet")
            .with_cell(cell.clone());
        let doubled = build_supercell(&doublet, [2, 1, 1]).expect("supercell");
        assert_eq!(doubled.molecule.spin_multiplicity(), 3);
        let tripled = build_supercell(&doublet, [3, 1, 1]).expect("supercell");
        assert_eq!(tripled.molecule.spin_multiplicity(), 4);
        let cation = Molecule::with_charge_and_multiplicity(atoms, 1, 1)
            .expect("H+")
            .with_cell(cell);
        let replicated = build_supercell(&cation, [2, 1, 1]).expect("supercell");
        assert_eq!(replicated.molecule.spin_multiplicity(), 1);
        assert_eq!(replicated.molecule.total_charge(), 2);
    }

    #[test]
    fn the_supercell_index_convention_holds() {
        let primitive = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [2.0, 2.0, 2.0],
                },
            ],
            0,
        )
        .expect("atoms")
        .with_cell(
            Lattice::new([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]).expect("cell"),
        );
        let supercell = build_supercell(&primitive, [2, 1, 3]).expect("supercell");
        assert_eq!(supercell.cell_count(), 6);
        assert_eq!(supercell.molecule.len(), 12);
        // linear = (c1*N2 + c2)*N3 + c3, third index fastest.
        assert_eq!(supercell.linear([0, 0, 1]), 1);
        assert_eq!(supercell.linear([1, 0, 0]), 3);
        // Torus wrap, including negatives.
        assert_eq!(supercell.linear([-1, 0, 0]), 3);
        assert_eq!(supercell.linear([0, 0, -1]), 2);
        // Atom placement: cell (1,0,2) has linear 5; its κ=1 atom sits at
        // index 5*2+1 and at position primitive + a1 + 2·a3.
        let atom = &supercell.molecule.atoms()[5 * 2 + 1];
        assert_eq!(atom.atomic_number, 17);
        assert!((atom.position[0] - (2.0 + 8.0)).abs() < 1e-14);
        assert!((atom.position[2] - (2.0 + 16.0)).abs() < 1e-14);
        // The supercell lattice is N_i · a_i.
        let vectors = supercell.molecule.cell().expect("cell").vectors();
        assert!((vectors[0][0] - 16.0).abs() < 1e-14);
        assert!((vectors[2][2] - 24.0).abs() < 1e-14);
    }
}
