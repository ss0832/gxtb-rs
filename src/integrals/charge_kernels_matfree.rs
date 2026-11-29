// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §12 (the Ewald structure-factor route) (b): the shell-resolved PERIODIC second-order charge kernel as
//! an OPERATOR — `q_shell ↦ γ_per·q_shell` — with no `nshell × nshell` matrix.
//!
//! `integrals::charge_kernels::build_charge_gamma2_periodic_into` materialises
//!
//! ```text
//!   γ_per[s,s'] = Γ_per(r_AB)                                  (Ewald 1/r)
//!               + Σ_T' [γ_model(|r_AB+T|; η_s, η_s') − 1/|r_AB+T|]  (short range)
//!               + δ_AB γ_model(0; η_s, η_s')                   (onsite)
//! ```
//!
//! into a dense matrix, which costs `O(nat²·N_G)` in the Ewald half alone.
//! Every SCC consumer of that matrix only ever contracts it with a shell
//! vector, so the matrix is an intermediate, not a result.
//!
//! # The factorisation
//!
//! The Ewald half is **atom-resolved**: `Γ_per(r_AB)` is the same number for
//! every shell pair on the atom pair `(A, B)`. So its contribution to the shell
//! potential is one ATOM-level matrix-free application
//! ([`crate::periodic::EwaldKernelOperator`]) of the atom-summed charges,
//! scattered back to the shells:
//!
//! ```text
//!   q_at[A] = Σ_{s ∈ A, active} q_shell[s]
//!   v_shell[s] += (Γ_per·q_at)[A(s)]                            (O(N·N_G))
//! ```
//!
//! The short-range half genuinely depends on the shell hardnesses, so it stays
//! a sparse shell-pair list, enumerated once through the same cell-linked grid.
//!
//! # What is and is not gained, measured
//!
//! * The `O(nat²·N_G)` Ewald build disappears at every size — that is the
//!   unconditional win, and it is what dominates the dense build.
//! * The short-range list is sparse only beyond its cutoff. That cutoff is
//!   `GXTB_PERIODIC_GAMMA_SR_CUTOFF` = 60 bohr (the `γ_model − 1/r` tail is a
//!   power law, so it cannot be shortened without changing values), which at
//!   rocksalt density is ≈ 6·10³ atoms of neighbours: **below ≈ 6000 atoms
//!   every shell pair is inside the cutoff** and the sparse rows are a full
//!   triangle. [`PeriodicGamma2Operator::short_range_entries`] reports the
//!   actual count so a caller can compare it against `nshell²` instead of
//!   taking the word "sparse" on trust. Shrinking that enumeration is design §12
//!   Neighbour lists's neighbour-list item, not this one.
//! * The summation ORDER differs from the dense route, so this is not
//!   bit-identical; it is opt-in behind
//!   [`crate::GeneratedScfOptions::periodic_matrix_free_ewald`] and gated at a
//!   measured relative tolerance.

use std::collections::HashMap;

use rayon::prelude::*;

use super::charge_kernels::{GXTB_PERIODIC_EWALD_TOLERANCE, GXTB_PERIODIC_GAMMA_SR_CUTOFF};
use crate::error::{GxtbError, Result};
use crate::formula::charge::gxtb_effective_coulomb_gamma;
use crate::molecule::Molecule;
use crate::periodic::ewald_matfree::NeighborGrid;
use crate::periodic::{EwaldKernelOperator, EwaldSummation};

/// A matrix-free periodic second-order charge kernel at a FIXED geometry.
///
/// Built once per q-vSZP cycle (the neighbour enumeration and the reciprocal
/// set are geometry-fixed) and applied once per SCF iteration. See the
/// `integrals::charge_kernels_matfree` module documentation for the
/// factorisation and its limits (the module is private; the type is
/// re-exported from [`crate::integrals`]).
#[derive(Clone, Debug)]
pub struct PeriodicGamma2Operator {
    ewald: EwaldKernelOperator,
    /// `Γ_per[A][A]`, the atom-diagonal Ewald entry.
    ewald_diagonal: Vec<f64>,
    shell_atoms: Vec<usize>,
    shell_active: Vec<bool>,
    natoms: usize,
    /// CSR short-range + onsite rows over the shells (both triangles).
    offsets: Vec<usize>,
    indices: Vec<u32>,
    values: Vec<f64>,
    /// The SCF-INVARIANT reference contraction, computed at most once.
    ///
    /// `charge.first_offsite` and `charge.second_reference` both contract the
    /// kernel with the SAME vector — the geometry-fixed reference shell
    /// populations — on EVERY SCF iteration. Against a dense matrix that is an
    /// `O(nshell²)` matvec and not worth caching; against this operator it is a
    /// full `O(N·N_G)` structure-factor pass each, and recomputing them was
    /// measured as the reason a matrix-free SCF ran slower end to end than the
    /// dense one it saves an `O(N²·N_G)` build over.
    ///
    /// Stored with its input so a different vector falls through to the full
    /// computation instead of silently receiving another vector's answer.
    reference_cache: std::sync::OnceLock<(Vec<f64>, Vec<f64>)>,
}

impl PeriodicGamma2Operator {
    /// Enumerate the kernel for this cell and shell set.
    ///
    /// The arguments mirror
    /// `integrals::charge_kernels::build_charge_gamma2_periodic_into` exactly, so the
    /// operator and the matrix describe the same object.
    pub fn new(
        cell: &crate::periodic::Lattice,
        molecule: &Molecule,
        shell_atoms: &[usize],
        shell_active: &[bool],
        hardness: &[f64],
        gexp: f64,
    ) -> Result<Self> {
        let nshell = shell_atoms.len();
        let natoms = molecule.len();
        if shell_active.len() != nshell || hardness.len() != nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "matrix-free periodic gamma2 shell arrays".to_string(),
                expected: format!("{nshell} shell entries"),
                actual: format!(
                    "{} active flags, {} hardness values",
                    shell_active.len(),
                    hardness.len()
                ),
            });
        }
        if let Some(bad) = shell_atoms.iter().find(|&&atom| atom >= natoms) {
            return Err(GxtbError::InvalidInput(format!(
                "matrix-free periodic gamma2: shell atom index {bad} outside {natoms} atoms"
            )));
        }
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let ewald = EwaldSummation::new(cell, natoms, GXTB_PERIODIC_EWALD_TOLERANCE)?;
        let operator = EwaldKernelOperator::new(&ewald, &positions)?;
        let ewald_diagonal = operator.diagonal();

        // Shells grouped by atom, in shell order.
        let mut atom_shells: Vec<Vec<u32>> = vec![Vec::new(); natoms];
        for (shell, &atom) in shell_atoms.iter().enumerate() {
            if shell_active[shell] {
                atom_shells[atom].push(shell as u32);
            }
        }

        let images: Vec<([f64; 3], bool)> = crate::periodic::lattice_translations_within(
            cell,
            GXTB_PERIODIC_GAMMA_SR_CUTOFF,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?
        .iter()
        .map(|image| (image.translation, image.is_home()))
        .collect();
        let grid = NeighborGrid::new(&images, &positions, GXTB_PERIODIC_GAMMA_SR_CUTOFF);

        // Per-atom accumulation: every row this atom's shells own.
        let per_atom: Vec<Vec<(u32, HashMap<u32, f64>)>> = (0..natoms)
            .into_par_iter()
            .map(|atom| {
                let mut rows: Vec<(u32, HashMap<u32, f64>)> = atom_shells[atom]
                    .iter()
                    .map(|&shell| (shell, HashMap::new()))
                    .collect();
                if rows.is_empty() {
                    return rows;
                }
                grid.for_each_neighbor(positions[atom], atom, |partner, _shifted, radius| {
                    if radius <= 1.0e-12 || radius > GXTB_PERIODIC_GAMMA_SR_CUTOFF {
                        return;
                    }
                    let inverse = 1.0 / radius;
                    for (shell, row) in rows.iter_mut() {
                        let eta_i = hardness[*shell as usize];
                        for &partner_shell in &atom_shells[partner as usize] {
                            let value = gxtb_effective_coulomb_gamma(
                                radius,
                                eta_i,
                                hardness[partner_shell as usize],
                                gexp,
                            ) - inverse;
                            *row.entry(partner_shell).or_insert(0.0) += value;
                        }
                    }
                });
                // Onsite: the T = 0 same-atom term the image sum skips.
                let own: Vec<u32> = atom_shells[atom].clone();
                for (shell, row) in rows.iter_mut() {
                    let eta_i = hardness[*shell as usize];
                    for &partner_shell in &own {
                        let value = gxtb_effective_coulomb_gamma(
                            0.0,
                            eta_i,
                            hardness[partner_shell as usize],
                            gexp,
                        );
                        *row.entry(partner_shell).or_insert(0.0) += value;
                    }
                }
                rows
            })
            .collect();

        let mut dense_rows: Vec<Option<HashMap<u32, f64>>> = (0..nshell).map(|_| None).collect();
        for atom_rows in per_atom {
            for (shell, row) in atom_rows {
                dense_rows[shell as usize] = Some(row);
            }
        }
        let mut offsets = Vec::with_capacity(nshell + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        offsets.push(0);
        for row in dense_rows {
            if let Some(row) = row {
                let mut entries: Vec<(u32, f64)> = row.into_iter().collect();
                entries.sort_unstable_by_key(|entry| entry.0);
                for (index, value) in entries {
                    indices.push(index);
                    values.push(value);
                }
            }
            offsets.push(indices.len());
        }

        Ok(Self {
            ewald: operator,
            ewald_diagonal,
            shell_atoms: shell_atoms.to_vec(),
            shell_active: shell_active.to_vec(),
            natoms,
            offsets,
            indices,
            values,
            reference_cache: std::sync::OnceLock::new(),
        })
    }

    /// The number of shells.
    pub fn len(&self) -> usize {
        self.shell_atoms.len()
    }

    /// `true` when there are no shells.
    pub fn is_empty(&self) -> bool {
        self.shell_atoms.is_empty()
    }

    /// The stored short-range entry count — compare against `nshell²` to see
    /// how far the system is from the 60-bohr sparsity crossover.
    pub fn short_range_entries(&self) -> usize {
        self.indices.len()
    }

    /// The number of reciprocal vectors the Ewald half carries.
    pub fn reciprocal_len(&self) -> usize {
        self.ewald.reciprocal_len()
    }

    /// `v = γ_per·q_shell`, matrix-free.
    pub fn apply(&self, shell_charges: &[f64]) -> Result<Vec<f64>> {
        self.check_len(shell_charges)?;
        let mut atom_charges = vec![0.0; self.natoms];
        for (shell, &charge) in shell_charges.iter().enumerate() {
            if self.shell_active[shell] {
                atom_charges[self.shell_atoms[shell]] += charge;
            }
        }
        let atom_potential = self.ewald.apply(&atom_charges)?;
        let potential = (0..self.len())
            .into_par_iter()
            .map(|shell| {
                if !self.shell_active[shell] {
                    return 0.0;
                }
                let mut value = atom_potential[self.shell_atoms[shell]];
                for slot in self.offsets[shell]..self.offsets[shell + 1] {
                    value += self.values[slot] * shell_charges[self.indices[slot] as usize];
                }
                value
            })
            .collect();
        Ok(potential)
    }

    /// The SAME-ATOM block applied to a shell vector:
    /// `Σ_{s′ : A(s′) = A(s)} γ_per[s,s′]·x[s′]`.
    ///
    /// The two offsite SCC terms (`charge.first_offsite`,
    /// `charge.second_reference`) and the masked second-order variants are
    /// exactly "the full application minus this block", so this is what makes
    /// the operator a drop-in for every consumer of the dense matrix.
    pub fn same_atom_apply(&self, values: &[f64]) -> Result<Vec<f64>> {
        self.check_len(values)?;
        let out = (0..self.len())
            .into_par_iter()
            .map(|shell| {
                if !self.shell_active[shell] {
                    return 0.0;
                }
                let atom = self.shell_atoms[shell];
                let mut value = 0.0;
                for slot in self.offsets[shell]..self.offsets[shell + 1] {
                    let partner = self.indices[slot] as usize;
                    if self.shell_atoms[partner] == atom {
                        value += (self.values[slot] + self.ewald_diagonal[atom]) * values[partner];
                    }
                }
                value
            })
            .collect();
        Ok(out)
    }

    /// The kernel diagonal `γ_per[s,s]`.
    pub fn diagonal(&self) -> Vec<f64> {
        (0..self.len())
            .map(|shell| {
                if !self.shell_active[shell] {
                    return 0.0;
                }
                let atom = self.shell_atoms[shell];
                let mut value = self.ewald_diagonal[atom];
                for slot in self.offsets[shell]..self.offsets[shell + 1] {
                    if self.indices[slot] as usize == shell {
                        value += self.values[slot];
                    }
                }
                value
            })
            .collect()
    }

    /// `Σ_{s′ : A(s′) ≠ A(s)} γ_per[s,s′]·x[s′]` — the offsite application.
    pub fn offsite_apply(&self, values: &[f64]) -> Result<Vec<f64>> {
        let full = self.apply(values)?;
        let same = self.same_atom_apply(values)?;
        Ok(full.iter().zip(same.iter()).map(|(a, b)| a - b).collect())
    }

    /// [`Self::offsite_apply`] for the SCF-INVARIANT reference vector, computed
    /// at most once per operator.
    ///
    /// A vector other than the first one cached falls through to the full
    /// computation, so this can never hand back another vector's answer. See
    /// [`Self::reference_cache`](#structfield.reference_cache) for why the
    /// caching is worth it here and is not against a dense matrix.
    pub fn offsite_apply_reference(&self, values: &[f64]) -> Result<Vec<f64>> {
        if let Some((input, output)) = self.reference_cache.get()
            && input.as_slice() == values
        {
            return Ok(output.clone());
        }
        let output = self.offsite_apply(values)?;
        let _ = self.reference_cache.set((values.to_vec(), output.clone()));
        Ok(output)
    }

    /// The masked application the SCC second-order term asks for — the
    /// operator twin of
    /// `integrals::potential::masked_second_order_charge_energy_potential`.
    ///
    /// `i = j` implies `A(i) = A(j)`, so excluding same-atom pairs already
    /// excludes the diagonal; the two flags are not independent and this
    /// mirrors the dense loop's `continue` order exactly.
    pub fn masked_apply(
        &self,
        values: &[f64],
        exclude_same_atom: bool,
        exclude_diagonal: bool,
    ) -> Result<Vec<f64>> {
        if exclude_same_atom {
            return self.offsite_apply(values);
        }
        let full = self.apply(values)?;
        if !exclude_diagonal {
            return Ok(full);
        }
        let diagonal = self.diagonal();
        Ok(full
            .iter()
            .zip(diagonal.iter().zip(values.iter()))
            .map(|(total, (d, x))| total - d * x)
            .collect())
    }

    fn check_len(&self, values: &[f64]) -> Result<()> {
        if values.len() != self.shell_atoms.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "matrix-free periodic gamma2 application".to_string(),
                expected: format!("{} shell values", self.shell_atoms.len()),
                actual: format!("{} shell values", values.len()),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::charge_kernels::build_charge_gamma2_periodic;
    use crate::matrix::Matrix;
    use crate::molecule::Atom;
    use crate::periodic::Lattice;

    const SHELL_ATOMS: [usize; 6] = [0, 0, 1, 2, 2, 3];
    /// Shell 3 is INACTIVE (a zero-reference-occupation shell): the dense
    /// builder leaves its row and column exactly zero, and so must the
    /// operator.
    const SHELL_ACTIVE: [bool; 6] = [true, true, true, false, true, true];
    const HARDNESS: [f64; 6] = [0.41, 0.62, 0.37, 0.55, 0.48, 0.71];
    const GEXP: f64 = 1.0;

    /// Three cells (cubic, orthorhombic, triclinic) with four atoms each,
    /// carrying six shells between them.
    fn fixtures() -> Vec<(&'static str, Molecule)> {
        let rows: [(&'static str, [[f64; 3]; 3]); 3] = [
            ("cubic", [[6.2, 0.0, 0.0], [0.0, 6.2, 0.0], [0.0, 0.0, 6.2]]),
            (
                "orthorhombic",
                [[7.3, 0.0, 0.0], [0.0, 5.9, 0.0], [0.0, 0.0, 8.4]],
            ),
            (
                "triclinic",
                [[6.9, 0.31, -0.47], [0.83, 6.1, 0.22], [-0.41, 0.57, 7.7]],
            ),
        ];
        let fractional: [[f64; 3]; 4] = [
            [0.04, 0.09, 0.13],
            [0.51, 0.22, 0.78],
            [0.33, 0.71, 0.42],
            [0.86, 0.58, 0.17],
        ];
        let numbers = [11u8, 17, 11, 17];
        rows.into_iter()
            .map(|(name, vectors)| {
                let atoms: Vec<Atom> = fractional
                    .iter()
                    .zip(numbers.iter())
                    .map(|(f, &atomic_number)| {
                        let mut position = [0.0; 3];
                        for (axis, value) in position.iter_mut().enumerate() {
                            *value = f[0] * vectors[0][axis]
                                + f[1] * vectors[1][axis]
                                + f[2] * vectors[2][axis];
                        }
                        Atom {
                            atomic_number,
                            position,
                        }
                    })
                    .collect();
                let molecule = Molecule::new(atoms, 0)
                    .expect("atoms")
                    .with_cell(Lattice::new(vectors).expect("lattice"));
                (name, molecule)
            })
            .collect()
    }

    fn dense(molecule: &Molecule) -> Matrix {
        let (gamma, _) = build_charge_gamma2_periodic(
            molecule.cell().expect("cell"),
            molecule,
            &SHELL_ATOMS,
            &SHELL_ACTIVE,
            &HARDNESS,
            GEXP,
            None,
        )
        .expect("dense periodic gamma2");
        gamma
    }

    fn operator(molecule: &Molecule) -> PeriodicGamma2Operator {
        PeriodicGamma2Operator::new(
            molecule.cell().expect("cell"),
            molecule,
            &SHELL_ATOMS,
            &SHELL_ACTIVE,
            &HARDNESS,
            GEXP,
        )
        .expect("matrix-free periodic gamma2")
    }

    fn charge_sets() -> Vec<(&'static str, Vec<f64>)> {
        vec![
            ("mulliken-like", vec![0.31, -0.22, 0.47, 0.13, -0.35, -0.34]),
            (
                "reference-like",
                vec![-0.18, 0.44, -0.27, -0.51, 0.19, 0.33],
            ),
        ]
    }

    fn relative(a: f64, b: f64) -> f64 {
        let scale = a.abs().max(b.abs()).max(1.0e-30);
        (a - b).abs() / scale
    }

    #[test]
    fn dense_and_matrix_free_gamma2_agree_for_shifted_atomic_representatives() {
        let (_, reference) = fixtures().pop().unwrap();
        let cell = reference.cell().unwrap();
        let mut atoms = reference.atoms().to_vec();
        for (atom, shift) in atoms.iter_mut().zip([[0, 0, 0], [10, 0, 0], [-3, 4, 0], [2, -1, 3]]) {
            for (position, offset) in atom.position.iter_mut().zip(cell.translation(shift)) {
                *position += offset;
            }
        }
        let shifted = Molecule::new(atoms, reference.total_charge()).unwrap().with_cell(cell.clone());
        let dense_reference = dense(&reference);
        let dense_shifted = dense(&shifted);
        let op = operator(&shifted);
        let mut dense_error = 0.0_f64;
        let mut apply_error = 0.0_f64;
        for row in 0..SHELL_ATOMS.len() {
            for column in 0..SHELL_ATOMS.len() {
                dense_error = dense_error.max((dense_shifted[(row, column)] - dense_reference[(row, column)]).abs());
            }
        }
        for (_, charges) in charge_sets() {
            let expected = dense_reference.mul_vec(&charges).unwrap();
            let actual = op.apply(&charges).unwrap();
            for (&value, want) in actual.iter().zip(expected) {
                apply_error = apply_error.max((value - want).abs());
            }
        }
        assert!(dense_reference.max_abs() > 0.1);
        assert!(dense_error < 2.0e-12 && apply_error < 2.0e-12);
        eprintln!("shifted Gamma2 representative errors: dense {dense_error:.3e}, operator {apply_error:.3e} Eh");
    }

    /// The Ewald structure-factor route gate 6: the matrix-free shell kernel reproduces the DENSE periodic
    /// γ2 matrix-vector product and its energy, on three cells and two charge
    /// vectors, with an inactive shell present.
    #[test]
    fn the_operator_matches_the_dense_periodic_gamma2_matvec() {
        let mut worst = 0.0_f64;
        let mut worst_energy = 0.0_f64;
        let mut compared = 0usize;
        let mut largest = 0.0_f64;
        for (name, molecule) in fixtures() {
            let matrix = dense(&molecule);
            let op = operator(&molecule);
            for (label, charges) in charge_sets() {
                let reference = matrix.mul_vec(&charges).expect("dense matvec");
                let potential = op.apply(&charges).expect("matrix-free apply");
                for (shell, (value, expected)) in potential.iter().zip(reference.iter()).enumerate()
                {
                    let delta = relative(*value, *expected);
                    assert!(
                        delta <= 1.0e-12,
                        "{name}/{label}: shell potential[{shell}] {value:.17e} vs dense \
                         {expected:.17e} (relative {delta:.3e})"
                    );
                    worst = worst.max(delta);
                    largest = largest.max(expected.abs());
                    compared += 1;
                }
                let energy: f64 = 0.5
                    * charges
                        .iter()
                        .zip(potential.iter())
                        .map(|(q, v)| q * v)
                        .sum::<f64>();
                let expected: f64 = 0.5
                    * charges
                        .iter()
                        .zip(reference.iter())
                        .map(|(q, v)| q * v)
                        .sum::<f64>();
                worst_energy = worst_energy.max(relative(energy, expected));
            }
        }
        assert!(
            largest > 1.0e-3,
            "gate is vacuous: largest |v| {largest:.3e}"
        );
        println!(
            "the Ewald structure-factor route gate6 matrix-free gamma2 vs dense matvec: {compared} shell potentials, \
             worst relative {worst:.3e}, worst energy relative {worst_energy:.3e}, \
             largest |v| {largest:.3e}"
        );
    }

    /// The Ewald structure-factor route gate 7: the same-atom block, the offsite complement and the
    /// diagonal each reproduce the dense masked contraction — the three forms
    /// the SCC charge stage actually asks for.
    #[test]
    fn the_masked_applications_match_the_dense_masked_contractions() {
        let mut worst_same = 0.0_f64;
        let mut worst_offsite = 0.0_f64;
        let mut worst_diagonal = 0.0_f64;
        let mut offsite_scale = 0.0_f64;
        for (name, molecule) in fixtures() {
            let matrix = dense(&molecule);
            let op = operator(&molecule);
            let diagonal = op.diagonal();
            for shell in 0..SHELL_ATOMS.len() {
                worst_diagonal =
                    worst_diagonal.max(relative(diagonal[shell], matrix[(shell, shell)]));
            }
            for (label, charges) in charge_sets() {
                let same = op.same_atom_apply(&charges).expect("same-atom apply");
                let offsite = op.offsite_apply(&charges).expect("offsite apply");
                for shell in 0..SHELL_ATOMS.len() {
                    let mut same_reference = 0.0;
                    let mut offsite_reference = 0.0;
                    for partner in 0..SHELL_ATOMS.len() {
                        if SHELL_ATOMS[shell] == SHELL_ATOMS[partner] {
                            same_reference += matrix[(shell, partner)] * charges[partner];
                        } else {
                            offsite_reference += matrix[(shell, partner)] * charges[partner];
                        }
                    }
                    let delta_same = relative(same[shell], same_reference);
                    assert!(
                        delta_same <= 1.0e-12,
                        "{name}/{label}: same-atom[{shell}] {:.17e} vs dense {:.17e} \
                         (relative {delta_same:.3e})",
                        same[shell],
                        same_reference
                    );
                    let delta_offsite = relative(offsite[shell], offsite_reference);
                    assert!(
                        delta_offsite <= 1.0e-12,
                        "{name}/{label}: offsite[{shell}] {:.17e} vs dense {:.17e} \
                         (relative {delta_offsite:.3e})",
                        offsite[shell],
                        offsite_reference
                    );
                    worst_same = worst_same.max(delta_same);
                    worst_offsite = worst_offsite.max(delta_offsite);
                    offsite_scale = offsite_scale.max(offsite_reference.abs());
                }
            }
        }
        assert!(
            offsite_scale > 1.0e-3,
            "offsite gate is vacuous: largest {offsite_scale:.3e}"
        );
        assert!(
            worst_diagonal <= 1.0e-12,
            "diagonal defect {worst_diagonal:.3e}"
        );
        println!(
            "the Ewald structure-factor route gate7 masked applications: same-atom {worst_same:.3e}, offsite \
             {worst_offsite:.3e}, diagonal {worst_diagonal:.3e} (offsite scale \
             {offsite_scale:.3e})"
        );
    }

    /// The Ewald structure-factor route gate 8: an inactive shell contributes nothing and receives nothing —
    /// exactly the dense builder's zero row and column, EXACTLY zero, not
    /// small.
    #[test]
    fn an_inactive_shell_has_an_exactly_zero_row_and_column() {
        for (name, molecule) in fixtures() {
            let op = operator(&molecule);
            let charges = vec![0.31, -0.22, 0.47, 0.13, -0.35, -0.34];
            let potential = op.apply(&charges).expect("apply");
            assert_eq!(
                potential[3], 0.0,
                "{name}: inactive shell 3 received potential {}",
                potential[3]
            );
            // Its charge must not reach any other shell either: zeroing it
            // changes nothing.
            let mut zeroed = charges.clone();
            zeroed[3] = 0.0;
            let other = op.apply(&zeroed).expect("apply zeroed");
            for (shell, (a, b)) in potential.iter().zip(other.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name}: shell {shell} moved when the inactive shell's charge changed"
                );
            }
        }
    }

    /// The Ewald structure-factor route gate 9: the short-range storage is REPORTED, not assumed — at these
    /// sizes every shell pair is inside the 60-bohr cutoff, so the row count
    /// equals the active-shell square. The number is the honest measurement of
    /// where the sparsity crossover is not yet.
    #[test]
    fn the_short_range_storage_is_reported_against_the_dense_size() {
        let (name, molecule) = fixtures().remove(0);
        let op = operator(&molecule);
        let nshell = SHELL_ATOMS.len();
        let active = SHELL_ACTIVE.iter().filter(|flag| **flag).count();
        println!(
            "the Ewald structure-factor route gate9 {name}: nshell={nshell} active={active} short-range entries={} \
             (dense would be {}), N_G={}",
            op.short_range_entries(),
            nshell * nshell,
            op.reciprocal_len()
        );
        assert!(
            op.short_range_entries() <= active * active,
            "short-range storage {} exceeds the active dense block {}",
            op.short_range_entries(),
            active * active
        );
    }

    /// design §12 (the Ewald structure-factor route) measurement (not a gate): the dense periodic γ2 build
    /// against the matrix-free build plus a realistic number of SCF
    /// applications, on the NaCl supercells the scaling probe uses.
    ///
    /// `#[ignore]`d because it is a timing, and a timing asserted as a
    /// threshold is a flaky test. Run it with
    /// `cargo test --release --lib -- --ignored --nocapture
    /// p3_measure_the_gamma2_build` and read the numbers.
    #[test]
    #[ignore = "timing measurement, not a gate"]
    fn p3_measure_the_gamma2_build_against_the_matrix_free_route() {
        use std::time::Instant;

        /// The SCF iteration count the applications are amortised over — the
        /// number the periodic fixtures converge in, not an optimistic one.
        const APPLICATIONS: usize = 20;
        let half = 0.5 * 10.66;
        let primitive_rows = [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]];
        let primitive = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [half, half, half],
                },
            ],
            0,
        )
        .expect("primitive atoms")
        .with_cell(Lattice::new(primitive_rows).expect("primitive lattice"));

        println!(
            "{:>6} {:>7} {:>6} {:>12} {:>12} {:>12} {:>10} {:>12}",
            "atoms", "nshell", "N_G", "dense_ms", "operator_ms", "apply_ms", "sr_nnz", "dense_nnz"
        );
        for replication in [2usize, 3, 4] {
            let molecule =
                crate::periodic::supercell(&primitive, [replication; 3]).expect("nacl supercell");
            let natoms = molecule.len();
            // Two shells per atom, the rocksalt s/p split; hardnesses
            // alternate with the sublattice.
            let shell_atoms: Vec<usize> = (0..natoms).flat_map(|atom| [atom, atom]).collect();
            let shell_active = vec![true; shell_atoms.len()];
            let hardness: Vec<f64> = shell_atoms
                .iter()
                .enumerate()
                .map(|(shell, &atom)| {
                    let base = if molecule.atoms()[atom].atomic_number == 11 {
                        0.41
                    } else {
                        0.62
                    };
                    if shell % 2 == 0 { base } else { base + 0.07 }
                })
                .collect();
            let nshell = shell_atoms.len();
            let charges: Vec<f64> = (0..nshell)
                .map(|i| if i % 4 < 2 { 0.21 } else { -0.21 })
                .collect();
            let cell = molecule.cell().expect("cell");

            /// Timed repetitions; the reported number is the MEDIAN, and one
            /// untimed warm-up runs first so the rayon pool and the allocator
            /// are not charged to the first size.
            const REPEATS: usize = 3;
            let median = |mut values: Vec<f64>| -> f64 {
                values.sort_by(|a, b| a.partial_cmp(b).expect("finite timing"));
                values[values.len() / 2]
            };

            let build_dense = || {
                build_charge_gamma2_periodic(
                    cell,
                    &molecule,
                    &shell_atoms,
                    &shell_active,
                    &hardness,
                    GEXP,
                    None,
                )
                .expect("dense gamma2")
                .0
            };
            let build_operator = || {
                PeriodicGamma2Operator::new(
                    cell,
                    &molecule,
                    &shell_atoms,
                    &shell_active,
                    &hardness,
                    GEXP,
                )
                .expect("operator")
            };
            let _warm_dense = build_dense();
            let warm_operator = build_operator();
            let _ = warm_operator.apply(&charges).expect("warm apply");

            let mut dense_times = Vec::with_capacity(REPEATS);
            let mut matrix = build_dense();
            for _ in 0..REPEATS {
                let start = Instant::now();
                matrix = build_dense();
                dense_times.push(start.elapsed().as_secs_f64() * 1.0e3);
            }
            let dense_ms = median(dense_times);

            let mut operator_times = Vec::with_capacity(REPEATS);
            let mut op = build_operator();
            for _ in 0..REPEATS {
                let start = Instant::now();
                op = build_operator();
                operator_times.push(start.elapsed().as_secs_f64() * 1.0e3);
            }
            let operator_ms = median(operator_times);

            let mut apply_times = Vec::with_capacity(REPEATS);
            let mut sink = 0.0;
            for _ in 0..REPEATS {
                let start = Instant::now();
                sink = 0.0;
                for _ in 0..APPLICATIONS {
                    sink += op.apply(&charges).expect("apply")[0];
                }
                apply_times.push(start.elapsed().as_secs_f64() * 1.0e3);
            }
            let apply_ms = median(apply_times);

            let mut dense_apply_times = Vec::with_capacity(REPEATS);
            let mut dense_sink = 0.0;
            for _ in 0..REPEATS {
                let start = Instant::now();
                dense_sink = 0.0;
                for _ in 0..APPLICATIONS {
                    dense_sink += matrix.mul_vec(&charges).expect("dense matvec")[0];
                }
                dense_apply_times.push(start.elapsed().as_secs_f64() * 1.0e3);
            }
            let dense_apply_ms = median(dense_apply_times);
            assert!(
                (sink - dense_sink).abs() <= 1.0e-9 * sink.abs().max(1.0),
                "measurement drifted: {sink} vs {dense_sink}"
            );

            println!(
                "{natoms:>6} {nshell:>7} {:>6} {dense_ms:>12.2} {operator_ms:>12.2} \
                 {apply_ms:>12.2} {:>10} {:>12}  (dense matvec x{APPLICATIONS}: \
                 {dense_apply_ms:.2} ms; dense total {:.2} ms vs matrix-free total \
                 {:.2} ms)",
                op.reciprocal_len(),
                op.short_range_entries(),
                nshell * nshell,
                dense_ms + dense_apply_ms,
                operator_ms + apply_ms
            );
        }
    }

    /// The Ewald structure-factor route gate 10: a wrong-length vector is a typed error.
    #[test]
    fn a_wrong_length_shell_vector_is_a_typed_error() {
        let (_, molecule) = fixtures().remove(0);
        let op = operator(&molecule);
        let error = op.apply(&[1.0, 2.0]).expect_err("must refuse");
        assert!(
            matches!(error, GxtbError::DimensionMismatch { .. }),
            "expected a typed dimension mismatch, got {error:?}"
        );
    }
}
