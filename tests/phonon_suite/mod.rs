// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Shared fixtures and identity measurements for the phonon validation suite
//! (`tests/phonon_structures*.rs`).
//!
//! # What this module is for
//!
//! The suite walks a list of crystal structures chosen so that an
//! implementation defect shows up as a BROKEN IDENTITY on a small, highly
//! symmetric system before the atom count grows. g-xTB is semi-empirical, so
//! absolute frequencies are NOT the criterion; the criterion is the set of
//! identities every correct implementation must satisfy regardless of how good
//! the parameters are:
//!
//! - the acoustic sum rule at `Γ` (`Σ_B Φ(0A, TB) = 0`),
//! - Hermiticity of `D(q)`,
//! - time reversal `D(−q) = D(q)*`,
//! - two-route agreement (analytic supercell Hessian vs frozen-phonon FD, and
//!   where affordable the per-q DFPT solve),
//! - the supercell-folding identity at commensurate `q`,
//! - the mode degeneracies the space group requires.
//!
//! **Everything here MEASURES the raw assembly.** No helper in this module
//! symmetrizes, Hermitizes or ASR-projects before it measures — a gate that
//! imposes the property it is about proves nothing, and this project has been
//! affected by exactly that. The projected objects are built as SEPARATE values
//! where a projected quantity is genuinely wanted (post-ASR acoustics), and
//! the removal is always reported.
//!
//! # Fixture integrity
//!
//! A phonon gate on a mistyped crystal shows nothing, and a Wyckoff
//! transcription error produces a structure that still runs. Every fixture
//! therefore goes through [`CrystalSpec::primitive_molecule`], which
//! (a) reduces a conventional-cell basis onto the primitive lattice and
//! asserts the resulting atom count, and (b) is paired in the test files with
//! [`coordination_report`], which asserts the nearest-neighbour coordination
//! each site is supposed to have. Those two together fail loudly on the error
//! class that would otherwise silently redefine what is being tested.

#![allow(dead_code)]

pub mod fixtures;

use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::Atom;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::dynmat::{
    DynamicalMatrix, ForceConstants, PhononMode, acoustic_sum_rule_residual, dynamical_matrix,
    modes,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

/// Bohr per Ångström.
pub const ANGSTROM: f64 = 1.889_726_124_626_1;

pub fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

// ---------------------------------------------------------------------------
// Fixture construction
// ---------------------------------------------------------------------------

/// Cartesian position of a fractional coordinate in a lattice whose ROWS are
/// the lattice vectors (the `Lattice::new` convention).
pub fn cartesian(lattice: &[[f64; 3]; 3], fractional: [f64; 3]) -> [f64; 3] {
    let mut r = [0.0f64; 3];
    for (index, weight) in fractional.iter().enumerate() {
        for axis in 0..3 {
            r[axis] += weight * lattice[index][axis];
        }
    }
    r
}

/// Fractional coordinate of a Cartesian position: solves `Aᵀ f = r` where the
/// rows of `A` are the lattice vectors.
pub fn fractional(lattice: &[[f64; 3]; 3], r: [f64; 3]) -> [f64; 3] {
    // Aᵀ has entries m[axis][index] = lattice[index][axis].
    let m = [
        [lattice[0][0], lattice[1][0], lattice[2][0]],
        [lattice[0][1], lattice[1][1], lattice[2][1]],
        [lattice[0][2], lattice[1][2], lattice[2][2]],
    ];
    let determinant = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    assert!(
        determinant.abs() > 1.0e-10,
        "singular lattice in fractional(): determinant {determinant:.3e}"
    );
    let mut out = [0.0f64; 3];
    for column in 0..3 {
        // Cramer: replace column `column` of `m` by `r`.
        let mut c = m;
        for row in 0..3 {
            c[row][column] = r[row];
        }
        let sub = c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1])
            - c[0][1] * (c[1][0] * c[2][2] - c[1][2] * c[2][0])
            + c[0][2] * (c[1][0] * c[2][1] - c[1][1] * c[2][0]);
        out[column] = sub / determinant;
    }
    out
}

fn wrap_unit(value: f64) -> f64 {
    let mut wrapped = value - value.floor();
    // `floor` of a value a hair below an integer leaves 0.999999…; snap it.
    if wrapped > 1.0 - 1.0e-8 {
        wrapped -= 1.0;
    }
    if wrapped < 0.0 {
        wrapped = 0.0;
    }
    wrapped
}

/// A crystal given as a CONVENTIONAL cell basis plus the primitive vectors.
///
/// The conventional description is the one crystallographic tables give, and
/// the reduction below is what turns it into the primitive cell the phonon
/// machinery wants — with the atom count asserted, so a mistyped Wyckoff
/// position cannot quietly become a different crystal.
pub struct CrystalSpec {
    pub name: &'static str,
    /// Conventional lattice vectors (rows, bohr).
    pub conventional: [[f64; 3]; 3],
    /// Primitive lattice vectors (rows, bohr).
    pub primitive: [[f64; 3]; 3],
    /// `(Z, conventional fractional position)` for EVERY atom of the
    /// conventional cell.
    pub basis: Vec<(u8, [f64; 3])>,
    /// Expected primitive-cell atom count — asserted, never inferred.
    pub expected_primitive_atoms: usize,
}

impl CrystalSpec {
    /// Reduce the conventional basis onto the primitive lattice and build the
    /// primitive `Molecule`.
    pub fn primitive_molecule(&self) -> Molecule {
        let mut kept: Vec<(u8, [f64; 3])> = Vec::new();
        for (number, conventional_fractional) in &self.basis {
            let r = cartesian(&self.conventional, *conventional_fractional);
            let g = fractional(&self.primitive, r);
            let wrapped = [wrap_unit(g[0]), wrap_unit(g[1]), wrap_unit(g[2])];
            let duplicate = kept.iter().any(|(other_number, other)| {
                other_number == number
                    && (0..3).all(|axis| {
                        let mut delta = (wrapped[axis] - other[axis]).abs();
                        if delta > 0.5 {
                            delta = 1.0 - delta;
                        }
                        delta < 1.0e-6
                    })
            });
            if !duplicate {
                kept.push((*number, wrapped));
            }
        }
        assert_eq!(
            kept.len(),
            self.expected_primitive_atoms,
            "{}: the conventional basis reduced to {} primitive atoms, expected {} — the \
             fixture is not the crystal it claims to be",
            self.name,
            kept.len(),
            self.expected_primitive_atoms
        );
        let atoms: Vec<Atom> = kept
            .iter()
            .map(|(number, g)| Atom {
                atomic_number: *number,
                position: cartesian(&self.primitive, *g),
            })
            .collect();
        Molecule::new(atoms, 0)
            .unwrap_or_else(|error| panic!("{}: molecule: {error}", self.name))
            .with_cell(
                Lattice::new(self.primitive)
                    .unwrap_or_else(|error| panic!("{}: lattice: {error}", self.name)),
            )
    }
}

/// Expand a motif over a set of fractional translations (fcc centring, the
/// two-position screw pair of wurtzite, …). Keeps transcription short enough
/// to read.
pub fn expand(motif: &[(u8, [f64; 3])], translations: &[[f64; 3]]) -> Vec<(u8, [f64; 3])> {
    let mut out = Vec::with_capacity(motif.len() * translations.len());
    for (number, position) in motif {
        for translation in translations {
            out.push((
                *number,
                [
                    position[0] + translation[0],
                    position[1] + translation[1],
                    position[2] + translation[2],
                ],
            ));
        }
    }
    out
}

/// The four face-centred translations.
pub const FCC_CENTRING: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [0.0, 0.5, 0.5],
    [0.5, 0.0, 0.5],
    [0.5, 0.5, 0.0],
];

// ---------------------------------------------------------------------------
// Fixture integrity: coordination
// ---------------------------------------------------------------------------

/// Per-atom neighbour count inside `[lo, hi]` bohr, counting periodic images.
///
/// The fixture's own gate: a mistyped internal coordinate changes the
/// coordination number, and this catches it with no SCF at all.
pub fn coordination_report(molecule: &Molecule, lo: f64, hi: f64) -> Vec<usize> {
    let cell = molecule.cell().expect("coordination_report needs a cell");
    let vectors = *cell.vectors();
    let mut counts = vec![0usize; molecule.len()];
    // ±2 cells covers any hi below twice the shortest lattice vector, which is
    // all these fixtures need; asserted rather than assumed.
    let shortest = (0..3)
        .map(|index| {
            (vectors[index][0].powi(2) + vectors[index][1].powi(2) + vectors[index][2].powi(2))
                .sqrt()
        })
        .fold(f64::INFINITY, f64::min);
    assert!(
        hi < 2.0 * shortest,
        "coordination window {hi:.3} bohr exceeds the ±2-cell image window \
         (shortest lattice vector {shortest:.3} bohr)"
    );
    for (index, atom) in molecule.atoms().iter().enumerate() {
        for (other_index, other) in molecule.atoms().iter().enumerate() {
            for n1 in -2i64..=2 {
                for n2 in -2i64..=2 {
                    for n3 in -2i64..=2 {
                        if index == other_index && n1 == 0 && n2 == 0 && n3 == 0 {
                            continue;
                        }
                        let mut distance2 = 0.0f64;
                        for axis in 0..3 {
                            let delta = other.position[axis] - atom.position[axis]
                                + n1 as f64 * vectors[0][axis]
                                + n2 as f64 * vectors[1][axis]
                                + n3 as f64 * vectors[2][axis];
                            distance2 += delta * delta;
                        }
                        let distance = distance2.sqrt();
                        if distance >= lo && distance <= hi {
                            counts[index] += 1;
                        }
                    }
                }
            }
        }
    }
    counts
}

/// For every atom of species `from`, the number of `to`-species neighbours in
/// `[lo, hi]` bohr (periodic images included when the molecule has a cell).
///
/// Species-resolved because the coordination that identifies a structure is
/// species resolved: "Mg has four oxygen neighbours" is a statement about
/// spinel, "Mg has four neighbours" is not.
pub fn species_coordination(molecule: &Molecule, from: u8, to: u8, lo: f64, hi: f64) -> Vec<usize> {
    let vectors = molecule.cell().map(|cell| *cell.vectors());
    let window: i64 = if vectors.is_some() { 2 } else { 0 };
    let mut counts = Vec::new();
    for (index, atom) in molecule.atoms().iter().enumerate() {
        if atom.atomic_number != from {
            continue;
        }
        let mut count = 0usize;
        for (other_index, other) in molecule.atoms().iter().enumerate() {
            if other.atomic_number != to {
                continue;
            }
            for n1 in -window..=window {
                for n2 in -window..=window {
                    for n3 in -window..=window {
                        if index == other_index && n1 == 0 && n2 == 0 && n3 == 0 {
                            continue;
                        }
                        let mut distance2 = 0.0f64;
                        for axis in 0..3 {
                            let mut delta = other.position[axis] - atom.position[axis];
                            if let Some(cell) = vectors.as_ref() {
                                delta += n1 as f64 * cell[0][axis]
                                    + n2 as f64 * cell[1][axis]
                                    + n3 as f64 * cell[2][axis];
                            }
                            distance2 += delta * delta;
                        }
                        let distance = distance2.sqrt();
                        if distance >= lo && distance <= hi {
                            count += 1;
                        }
                    }
                }
            }
        }
        counts.push(count);
    }
    counts
}

/// The sorted list of distinct neighbour distances (bohr) of atom `index`, out
/// to `hi`, rounded to `1e-4` bohr and de-duplicated — the shell table a
/// fixture's coordination gate is set from.
pub fn neighbour_shells(molecule: &Molecule, index: usize, hi: f64) -> Vec<(f64, u8, usize)> {
    let vectors = molecule.cell().map(|cell| *cell.vectors());
    let window: i64 = if vectors.is_some() { 2 } else { 0 };
    let atom = molecule.atoms()[index].clone();
    let mut found: Vec<(f64, u8)> = Vec::new();
    for (other_index, other) in molecule.atoms().iter().enumerate() {
        for n1 in -window..=window {
            for n2 in -window..=window {
                for n3 in -window..=window {
                    if index == other_index && n1 == 0 && n2 == 0 && n3 == 0 {
                        continue;
                    }
                    let mut distance2 = 0.0f64;
                    for axis in 0..3 {
                        let mut delta = other.position[axis] - atom.position[axis];
                        if let Some(cell) = vectors.as_ref() {
                            delta += n1 as f64 * cell[0][axis]
                                + n2 as f64 * cell[1][axis]
                                + n3 as f64 * cell[2][axis];
                        }
                        distance2 += delta * delta;
                    }
                    let distance = distance2.sqrt();
                    if distance <= hi {
                        found.push((distance, other.atomic_number));
                    }
                }
            }
        }
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut shells: Vec<(f64, u8, usize)> = Vec::new();
    for (distance, number) in found {
        match shells.last_mut() {
            Some(last) if last.1 == number && (distance - last.0).abs() < 1.0e-3 => {
                last.2 += 1;
            }
            _ => shells.push((distance, number, 1)),
        }
    }
    shells
}

/// Shortest NON-BONDED contact (bohr) of a molecular-crystal fixture whose
/// first `split` atoms are one molecule and the rest the other: every
/// intermolecular pair, plus every pair related by a non-zero lattice
/// translation (a molecule can collide with its OWN image).
///
/// This is the number that says whether a packing is a van der Waals crystal
/// or a collision. A plain shortest-contact measure cannot say it: it returns
/// the C–H bond length and looks healthy however badly the molecules overlap —
/// which is exactly how the first version of this suite's ferrocene fixture
/// passed with a 1.70 Å intermolecular contact.
pub fn shortest_nonbonded_contact(molecule: &Molecule, split: usize) -> f64 {
    let vectors = molecule.cell().map(|cell| *cell.vectors());
    let window: i64 = if vectors.is_some() { 1 } else { 0 };
    let atoms = molecule.atoms();
    let mut shortest = f64::INFINITY;
    for (i, first) in atoms.iter().enumerate() {
        for (j, second) in atoms.iter().enumerate() {
            let same_molecule = (i < split) == (j < split);
            for n1 in -window..=window {
                for n2 in -window..=window {
                    for n3 in -window..=window {
                        let home = n1 == 0 && n2 == 0 && n3 == 0;
                        // Skip only the pairs INSIDE one molecule in the home
                        // cell: those are its bonds, not contacts.
                        if home && same_molecule {
                            continue;
                        }
                        let mut distance2 = 0.0f64;
                        for axis in 0..3 {
                            let mut delta = second.position[axis] - first.position[axis];
                            if let Some(cell) = vectors.as_ref() {
                                delta += n1 as f64 * cell[0][axis]
                                    + n2 as f64 * cell[1][axis]
                                    + n3 as f64 * cell[2][axis];
                            }
                            distance2 += delta * delta;
                        }
                        shortest = shortest.min(distance2.sqrt());
                    }
                }
            }
        }
    }
    shortest
}

/// Shortest interatomic distance including images (bohr) — a fixture is
/// out of range long before an SCF says so if two atoms overlap.
pub fn shortest_contact(molecule: &Molecule) -> f64 {
    let cell = molecule.cell().expect("shortest_contact needs a cell");
    let vectors = *cell.vectors();
    let mut shortest = f64::INFINITY;
    for (index, atom) in molecule.atoms().iter().enumerate() {
        for (other_index, other) in molecule.atoms().iter().enumerate() {
            for n1 in -1i64..=1 {
                for n2 in -1i64..=1 {
                    for n3 in -1i64..=1 {
                        if index == other_index && n1 == 0 && n2 == 0 && n3 == 0 {
                            continue;
                        }
                        let mut distance2 = 0.0f64;
                        for axis in 0..3 {
                            let delta = other.position[axis] - atom.position[axis]
                                + n1 as f64 * vectors[0][axis]
                                + n2 as f64 * vectors[1][axis]
                                + n3 as f64 * vectors[2][axis];
                            distance2 += delta * delta;
                        }
                        shortest = shortest.min(distance2.sqrt());
                    }
                }
            }
        }
    }
    shortest
}

// ---------------------------------------------------------------------------
// Raw identity measurements
// ---------------------------------------------------------------------------

/// Worst Hermiticity defect of a RAW `D(q)`: `Re` must be symmetric and `Im`
/// antisymmetric. Measured directly on the stored parts, never through
/// [`modes`] (which symmetrizes its real embedding after checking).
pub fn hermiticity_defect(dynamical: &DynamicalMatrix) -> f64 {
    let n = dynamical.real.nrows();
    let mut worst = 0.0f64;
    for row in 0..n {
        for column in 0..n {
            worst =
                worst.max((dynamical.real[(row, column)] - dynamical.real[(column, row)]).abs());
            worst =
                worst.max((dynamical.imag[(row, column)] + dynamical.imag[(column, row)]).abs());
        }
    }
    worst
}

/// Worst absolute entry of `D(q)` — the scale every relative claim about it
/// has to be read against (and the non-vacuity guard: a gate on an all-zero
/// matrix proves nothing).
pub fn magnitude(dynamical: &DynamicalMatrix) -> f64 {
    let mut worst = 0.0f64;
    for value in dynamical
        .real
        .data()
        .iter()
        .chain(dynamical.imag.data().iter())
    {
        worst = worst.max(value.abs());
    }
    worst
}

/// Worst `|Im D(q)|` — used both to assert reality at real-phase `q` and, at
/// complex-phase `q`, to prove a gate is not structurally blind.
pub fn imaginary_magnitude(dynamical: &DynamicalMatrix) -> f64 {
    dynamical
        .imag
        .data()
        .iter()
        .fold(0.0f64, |acc, value| acc.max(value.abs()))
}

/// Worst `|D(−q) − D(q)*|` between two INDEPENDENTLY assembled matrices.
pub fn time_reversal_defect(at_q: &DynamicalMatrix, at_minus_q: &DynamicalMatrix) -> f64 {
    let n = at_q.real.nrows();
    let mut worst = 0.0f64;
    for row in 0..n {
        for column in 0..n {
            worst = worst.max((at_minus_q.real[(row, column)] - at_q.real[(row, column)]).abs());
            worst = worst.max((at_minus_q.imag[(row, column)] + at_q.imag[(row, column)]).abs());
        }
    }
    worst
}

/// The mass-weighted rigid translations `t_α` (component `κβ = √m_κ δ_{αβ}`,
/// normalized). `D(Γ) t_α = 0` IS the acoustic sum rule; the acoustic
/// eigenvectors at `Γ` must span exactly this three-dimensional space.
pub fn mass_weighted_translations(primitive: &Molecule) -> Vec<Vec<f64>> {
    let nat = primitive.len();
    let masses: Vec<f64> = primitive
        .atoms()
        .iter()
        .map(|atom| gxtb_rs::hessian::atomic_mass(atom.atomic_number).expect("mass"))
        .collect();
    let norm = masses.iter().sum::<f64>().sqrt();
    (0..3)
        .map(|alpha| {
            let mut vector = vec![0.0f64; 3 * nat];
            for atom in 0..nat {
                vector[3 * atom + alpha] = masses[atom].sqrt() / norm;
            }
            vector
        })
        .collect()
}

/// Worst `‖D(Γ) t_α‖_∞` over the three mass-weighted translations — the
/// acoustic sum rule stated on the RAW mass-weighted `D(Γ)` rather than on the
/// force constants, so it also catches a mass-weighting or layout error.
pub fn acoustic_annihilation(dynamical: &DynamicalMatrix, primitive: &Molecule) -> f64 {
    let n = dynamical.real.nrows();
    let mut worst = 0.0f64;
    for translation in mass_weighted_translations(primitive) {
        for row in 0..n {
            let mut real = 0.0f64;
            let mut imag = 0.0f64;
            for column in 0..n {
                real += dynamical.real[(row, column)] * translation[column];
                imag += dynamical.imag[(row, column)] * translation[column];
            }
            worst = worst.max(real.hypot(imag));
        }
    }
    worst
}

/// Residual of projecting each mass-weighted translation onto the span of the
/// three modes with the smallest `|ω|`, together with the indices used.
///
/// Degenerate multiplets have no canonical basis (only their SPAN is defined),
/// so this is the only legitimate way to check an acoustic assignment: never
/// compare polarization vectors one to one.
pub fn acoustic_span_residual(modes: &[PhononMode], primitive: &Molecule) -> (f64, [usize; 3]) {
    let mut order: Vec<usize> = (0..modes.len()).collect();
    order.sort_by(|&a, &b| {
        modes[a]
            .frequency_cm
            .abs()
            .total_cmp(&modes[b].frequency_cm.abs())
    });
    let chosen = [order[0], order[1], order[2]];
    let mut worst = 0.0f64;
    for translation in mass_weighted_translations(primitive) {
        // Residual of t after removing its projection on each mode. The modes
        // are orthonormal in the complex mass-weighted metric, so subtracting
        // the individual projections is the projection onto their span.
        let mut residual_real: Vec<f64> = translation.clone();
        let mut residual_imag: Vec<f64> = vec![0.0; translation.len()];
        for &index in &chosen {
            let vector = &modes[index].eigenvector;
            // ⟨e, t⟩ = Σ conj(e) t (t is real).
            let mut overlap_real = 0.0f64;
            let mut overlap_imag = 0.0f64;
            for (component, value) in vector.iter().zip(translation.iter()) {
                overlap_real += component[0] * value;
                overlap_imag += -component[1] * value;
            }
            for (component_index, component) in vector.iter().enumerate() {
                // e * ⟨e, t⟩
                residual_real[component_index] -=
                    component[0] * overlap_real - component[1] * overlap_imag;
                residual_imag[component_index] -=
                    component[0] * overlap_imag + component[1] * overlap_real;
            }
        }
        for (real, imag) in residual_real.iter().zip(residual_imag.iter()) {
            worst = worst.max(real.hypot(*imag));
        }
    }
    (worst, chosen)
}

/// Split a `Γ` mode list into ACOUSTIC and OPTIC by projecting each
/// polarization vector onto the mass-weighted translation subspace.
///
/// Returns `(acoustic frequencies, optic frequencies, total translational
/// weight)`, both frequency lists ascending.
///
/// Why not "the three lowest": because they need not be. The suite's very
/// first NaCl run returned `Γ = {−265.6, −265.6, −265.6, 0, 0, 0}` cm⁻¹ — the
/// optic triple lies BELOW the acoustic branches, and every index-based
/// "frequencies[3..6] is the optic multiplet" would silently have been testing
/// the acoustic zeros instead. A structure with a soft or imaginary optic mode
/// is exactly the interesting case, so the classification has to come from the
/// eigenvectors, which say what a mode IS rather than where it sorted.
///
/// The returned weight `Σ_i∈acoustic Σ_α |⟨e_i, t_α⟩|²` must be 3 for a clean
/// split; anything less means the translations are spread over more than three
/// modes, which is itself a defect (the acoustic sum rule guarantees they are
/// not).
pub fn split_acoustic_optic(
    modes: &[PhononMode],
    primitive: &Molecule,
) -> (Vec<f64>, Vec<f64>, f64) {
    let translations = mass_weighted_translations(primitive);
    let mut weights: Vec<(usize, f64)> = modes
        .iter()
        .enumerate()
        .map(|(index, mode)| {
            let mut total = 0.0f64;
            for translation in &translations {
                let mut real = 0.0f64;
                let mut imag = 0.0f64;
                for (component, value) in mode.eigenvector.iter().zip(translation.iter()) {
                    real += component[0] * value;
                    imag += -component[1] * value;
                }
                total += real * real + imag * imag;
            }
            (index, total)
        })
        .collect();
    weights.sort_by(|a, b| b.1.total_cmp(&a.1));
    let acoustic_indices: Vec<usize> = weights.iter().take(3).map(|(index, _)| *index).collect();
    let captured: f64 = weights.iter().take(3).map(|(_, weight)| *weight).sum();
    let mut acoustic: Vec<f64> = acoustic_indices
        .iter()
        .map(|index| modes[*index].frequency_cm)
        .collect();
    let mut optic: Vec<f64> = modes
        .iter()
        .enumerate()
        .filter(|(index, _)| !acoustic_indices.contains(index))
        .map(|(_, mode)| mode.frequency_cm)
        .collect();
    acoustic.sort_by(f64::total_cmp);
    optic.sort_by(f64::total_cmp);
    (acoustic, optic, captured)
}

/// [`split_acoustic_optic`] with the two identities it licenses ASSERTED: the
/// translations are carried by exactly three modes (weight 3), and those three
/// sit at zero frequency.
///
/// Both follow from `D(Γ)·t = 0`, which the battery has already measured on
/// the raw matrix — so this is the same statement expressed where the
/// degeneracy gates need it, in the mode basis.
pub fn assert_acoustic_split(
    label: &str,
    modes: &[PhononMode],
    primitive: &Molecule,
    acoustic_max_cm: f64,
) -> (Vec<f64>, Vec<f64>) {
    let (acoustic, optic, captured) = split_acoustic_optic(modes, primitive);
    let worst_acoustic = acoustic
        .iter()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    eprintln!(
        "{label}: acoustic [{}] cm⁻¹ (translational weight {captured:.6} of 3), optic \
         [{}] cm⁻¹",
        format_frequencies(&acoustic),
        format_frequencies(&optic)
    );
    assert!(
        (captured - 3.0).abs() < 1.0e-6,
        "{label}: the three most translational modes carry only {captured:.6} of the \
         translation subspace's weight of 3 — the rigid translations are spread over more \
         than three branches. Two readings, and they are told apart by the numbers the \
         battery already printed: if the raw ‖D(Γ)·t‖ is at rounding level, then the \
         translations ARE in the kernel and the spreading means an OPTIC branch is \
         degenerate with them (a mode at exactly zero — worth reporting loudly, and the \
         eigensolver is entitled to return a mixed basis for it); if ‖D(Γ)·t‖ is not at \
         rounding level, the acoustic sum rule itself is broken and that is the defect"
    );
    assert!(
        worst_acoustic <= acoustic_max_cm,
        "{label}: an acoustic branch sits at {worst_acoustic:.4} cm⁻¹ (> \
         {acoustic_max_cm}). D(Γ) annihilates the mass-weighted translations exactly, so \
         their eigenvalues are zero"
    );
    (acoustic, optic)
}

// ---------------------------------------------------------------------------
// Degeneracy
// ---------------------------------------------------------------------------

/// One observed multiplet of a sorted frequency list.
#[derive(Debug, Clone)]
pub struct Multiplet {
    pub size: usize,
    pub mean_cm: f64,
    pub spread_cm: f64,
}

/// Cluster a frequency list into multiplets: consecutive branches within
/// `tolerance_cm` of the cluster's first member are one multiplet.
///
/// Returns the multiplet sizes in ASCENDING frequency order together with the
/// smallest gap between adjacent clusters — the number that says whether the
/// clustering was a real decision or an artefact of the tolerance.
pub fn degeneracy_signature(frequencies: &[f64], tolerance_cm: f64) -> (Vec<Multiplet>, f64) {
    let mut sorted = frequencies.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut clusters: Vec<Vec<f64>> = Vec::new();
    for value in sorted {
        match clusters.last_mut() {
            Some(current) if (value - current[0]).abs() <= tolerance_cm => current.push(value),
            _ => clusters.push(vec![value]),
        }
    }
    let mut smallest_gap = f64::INFINITY;
    for pair in clusters.windows(2) {
        let previous = *pair[0].last().expect("nonempty cluster");
        let next = pair[1][0];
        smallest_gap = smallest_gap.min(next - previous);
    }
    let multiplets = clusters
        .iter()
        .map(|cluster| Multiplet {
            size: cluster.len(),
            mean_cm: cluster.iter().sum::<f64>() / cluster.len() as f64,
            spread_cm: cluster.last().expect("nonempty") - cluster[0],
        })
        .collect();
    (multiplets, smallest_gap)
}

/// Assert the degeneracy pattern the space group requires, WITH a non-vacuity
/// guard.
///
/// `expected` lists multiplet sizes in ascending-frequency order and must sum
/// to `frequencies.len()`. Three things are checked and all three are needed:
///
/// - the observed clustering at `tolerance_cm` IS `expected` — both the sizes
///   and their order, so a swapped multiplet is a failure, not a shrug;
/// - every multiplet's internal spread is `≤ tolerance_cm` (implied by the
///   clustering, restated in the message so a failure names a number); and
/// - adjacent multiplets are more than `separation_cm` apart. Without this an
///   implementation that collapsed every branch onto one frequency, or a
///   tolerance chosen larger than the physics, would pass the first two.
///
/// Returns the measured multiplets and the smallest adjacent gap.
pub fn assert_degeneracies(
    label: &str,
    frequencies: &[f64],
    expected: &[usize],
    tolerance_cm: f64,
    separation_cm: f64,
) -> (Vec<Multiplet>, f64) {
    assert_eq!(
        expected.iter().sum::<usize>(),
        frequencies.len(),
        "{label}: the expected degeneracy pattern {expected:?} does not cover {} branches",
        frequencies.len()
    );
    let (measured, smallest_gap) = degeneracy_signature(frequencies, tolerance_cm);
    let sizes: Vec<usize> = measured.iter().map(|multiplet| multiplet.size).collect();
    eprintln!(
        "{label}: degeneracy signature {sizes:?} at {tolerance_cm} cm⁻¹ (expected \
         {expected:?}), smallest adjacent gap {smallest_gap:.4} cm⁻¹"
    );
    for multiplet in &measured {
        eprintln!(
            "{label}:   x{} at {:.4} cm⁻¹, split by {:.4} cm⁻¹",
            multiplet.size, multiplet.mean_cm, multiplet.spread_cm
        );
    }
    assert_eq!(
        sizes, expected,
        "{label}: the branches cluster as {sizes:?} but the space group requires \
         {expected:?} — a multiplet the symmetry forbids to split has split (or two \
         distinct ones have merged). This is an implementation defect, not a \
         parameterization limit: no choice of parameters can change the DIMENSION of an \
         irreducible representation."
    );
    if expected.len() > 1 {
        assert!(
            smallest_gap > separation_cm,
            "{label}: two multiplets the pattern calls DISTINCT are only {smallest_gap:.4} \
             cm⁻¹ apart (≤ {separation_cm} cm⁻¹) — the degeneracy assertion above is then \
             an artefact of the {tolerance_cm} cm⁻¹ clustering tolerance rather than a \
             test of the pattern"
        );
    }
    (measured, smallest_gap)
}

/// Assert that two adjacent branches of a SORTED list really are separated —
/// the non-vacuity partner of a degeneracy assertion made on a sub-slice.
pub fn assert_gap(label: &str, sorted: &[f64], boundary: usize, minimum_cm: f64) -> f64 {
    let gap = sorted[boundary] - sorted[boundary - 1];
    eprintln!("{label}: gap across branch {boundary} = {gap:.4} cm⁻¹");
    assert!(
        gap > minimum_cm,
        "{label}: the branches on either side of index {boundary} differ by only \
         {gap:.4} cm⁻¹ (≤ {minimum_cm}), so treating them as separate multiplets is \
         not a test of anything"
    );
    gap
}

// ---------------------------------------------------------------------------
// The per-structure battery
// ---------------------------------------------------------------------------

/// One analytic BvK supercell Hessian and the identity battery that rides on
/// it.
///
/// The stored [`ForceConstants`] are RAW: nothing in this type projects,
/// symmetrizes or Hermitizes them, and the projected object is produced by
/// [`SupercellBattery::projected`] as a separate value whenever a genuinely
/// projected quantity is wanted. That separation is the whole point — a gate
/// that asserts a property after imposing it measures the projector, not the
/// implementation.
pub struct SupercellBattery {
    pub label: String,
    pub primitive: Molecule,
    pub replication: [usize; 3],
    pub fc: ForceConstants,
    /// Wall time of the analytic supercell Hessian, seconds — the number the
    /// `#[ignore]` reasons and the calibration script quote.
    pub seconds: f64,
}

impl SupercellBattery {
    /// One SCF plus one analytic Hessian of the BvK supercell.
    pub fn build(
        label: &str,
        primitive: Molecule,
        replication: [usize; 3],
        options: &GeneratedScfOptions,
    ) -> Self {
        Self::try_build(label, primitive, replication, options)
            .unwrap_or_else(|error| panic!("{label} {replication:?}: supercell Hessian: {error}"))
    }

    /// [`Self::build`] without the panic: the Hessian route's own error is
    /// handed back so a caller can tell a TYPED refusal (the response solver
    /// declining an unstable closed-shell reference — see
    /// [`is_reference_instability`]) from a defect.
    pub fn try_build(
        label: &str,
        primitive: Molecule,
        replication: [usize; 3],
        options: &GeneratedScfOptions,
    ) -> std::result::Result<Self, gxtb_rs::GxtbError> {
        let calc = calculator();
        let started = std::time::Instant::now();
        let (fc, supercell) = gxtb_rs::phonon::dynmat::force_constants_from_supercell(
            &calc,
            &primitive,
            replication,
            options,
        )?;
        let seconds = started.elapsed().as_secs_f64();
        eprintln!(
            "PHONON {label} {replication:?}: {} primitive atoms, {} supercell atoms, \
             analytic Hessian in {seconds:.1} s",
            primitive.len(),
            supercell.molecule.len()
        );
        Ok(Self {
            label: label.to_string(),
            primitive,
            replication,
            fc,
            seconds,
        })
    }

    /// The two force-constant identities that need no reference at all:
    /// translation symmetry of the supercell Hessian and the acoustic
    /// sum rule `Σ_B Φ(0A, TB) = 0`. Both measured on the RAW blocks.
    ///
    /// The ASR here is the strongest cheap check the route has: an analytic
    /// Hessian and its finite-difference reference SHARE any error that comes
    /// from a wrong image set, so a two-route comparison cancels it — the sum
    /// rule does not.
    pub fn assert_raw_force_constant_identities(
        &self,
        invariance_max: f64,
        asr_max: f64,
    ) -> (f64, f64) {
        let invariance = self
            .fc
            .translation_invariance
            .expect("the analytic route measures translation invariance");
        let asr = raw_asr(&self.fc);
        eprintln!(
            "PHONON {} {:?}: RAW translation invariance {invariance:.3e} Eh/bohr², RAW \
             acoustic sum rule {asr:.3e} Eh/bohr²",
            self.label, self.replication
        );
        assert!(
            invariance < invariance_max,
            "{} {:?}: translation symmetry of the supercell Hessian is broken at \
             {invariance:.3e} Eh/bohr² (> {invariance_max:.1e}) — structural, not noise",
            self.label,
            self.replication
        );
        assert!(
            asr < asr_max,
            "{} {:?}: the RAW acoustic sum rule is violated by {asr:.3e} Eh/bohr² \
             (> {asr_max:.1e}). Rigid translation of the whole crystal cannot change the \
             energy, so this is an implementation defect regardless of parameterization",
            self.label,
            self.replication
        );
        (invariance, asr)
    }

    /// Hermiticity of the RAW `D(q)`, time reversal against an INDEPENDENTLY
    /// transformed `D(−q)`, and the magnitude both are read against.
    ///
    /// On this route `Φ` is real, so `D(−q) = D(q)*` is close to structural —
    /// it is asserted anyway (it costs nothing and would catch a sign error in
    /// the transform), and the non-structural version of the same statement is
    /// the DFPT one, where the two wavevectors are solved independently.
    pub fn assert_q_identities(
        &self,
        q: [f64; 3],
        hermiticity_max: f64,
        time_reversal_max: f64,
    ) -> (DynamicalMatrix, Vec<PhononMode>) {
        let (dynamical, phonons, hermiticity) = raw_modes(&self.fc, &self.primitive, q);
        let minus_q = [-q[0], -q[1], -q[2]];
        let at_minus = dynamical_matrix(&self.fc, &self.primitive, minus_q).expect("D(−q)");
        let reversal = time_reversal_defect(&dynamical, &at_minus);
        let scale = magnitude(&dynamical);
        eprintln!(
            "PHONON {} q={q:?}: RAW Hermiticity {hermiticity:.3e}, time reversal \
             {reversal:.3e}, |Im D| {:.3e}, scale {scale:.3e} Eh/bohr²",
            self.label,
            imaginary_magnitude(&dynamical)
        );
        assert!(
            scale > 1.0e-6,
            "{} q={q:?}: |D(q)| is {scale:.3e} — every gate on it would be vacuous",
            self.label
        );
        assert!(
            hermiticity <= hermiticity_max,
            "{} q={q:?}: the RAW D(q) is not Hermitian ({hermiticity:.3e} > \
             {hermiticity_max:.1e})",
            self.label
        );
        assert!(
            reversal <= time_reversal_max,
            "{} q={q:?}: time reversal D(−q) = D(q)* is broken by {reversal:.3e} \
             (> {time_reversal_max:.1e})",
            self.label
        );
        (dynamical, phonons)
    }

    /// The acoustic sum rule stated on the RAW mass-weighted `D(Γ)`:
    /// `D(Γ) t_α = 0` for the three mass-weighted rigid translations.
    ///
    /// Not a restatement of [`Self::assert_raw_force_constant_identities`]: it
    /// runs through the mass weighting and the degree-of-freedom layout, so a
    /// transposed block or a mis-indexed mass fails here and nowhere else.
    pub fn assert_gamma_annihilates_translations(&self, maximum: f64) -> f64 {
        let gamma = dynamical_matrix(&self.fc, &self.primitive, [0.0; 3]).expect("D(Γ)");
        let defect = acoustic_annihilation(&gamma, &self.primitive);
        eprintln!(
            "PHONON {}: RAW ‖D(Γ)·t‖ = {defect:.3e} (mass-weighted acoustic sum rule)",
            self.label
        );
        assert!(
            defect <= maximum,
            "{}: the RAW mass-weighted D(Γ) does not annihilate rigid translation \
             ({defect:.3e} > {maximum:.1e})",
            self.label
        );
        defect
    }

    /// **The SPECTRUM-UNION folding identity** (design §14 gate (d), the form
    /// the matrix-level `D(q)` gates do not state): the sorted union of the
    /// primitive spectra over EVERY commensurate `q` of this torus equals the
    /// supercell `Γ` spectrum, sorted.
    ///
    /// # Why this is a real gate and not a restatement
    ///
    /// Both sides come from the SAME `Φ(Δ)` blocks, so no SCF is spent — but
    /// they are two different objects. The right-hand side
    /// ([`supercell_gamma_modes`]) is the `3·N_super` block-CIRCULANT matrix
    /// assembled in real space, `C[(c,A),(c',B)] = Φ((c′−c) mod N)[A,B]`,
    /// diagonalized whole. The left-hand side is `N` separate
    /// `3·N_prim` diagonalizations of `D(q) = Σ_Δ e^{2πi q·Δ} Φ(Δ)`. The
    /// identity between them is the block-circulant theorem, and what it tests
    /// is the layer neither `D(q)` identity reaches: the PHASE CONVENTION and
    /// the `Δ → (c₁,c₂,c₃)` linearization of
    /// [`gxtb_rs::phonon::dynmat::dynamical_matrix`]. A transposed sign in the
    /// exponent, or a `c₃`-fastest block order read as `c₁`-fastest, leaves
    /// every `D(q)` Hermitian, every time reversal exact, and every Γ
    /// degeneracy intact — and moves the off-Γ branches to the wrong `q`,
    /// which only the union can see.
    ///
    /// Returns the worst `|Δω|` in cm⁻¹.
    pub fn assert_spectrum_union_folding(&self, tolerance_cm: f64) -> f64 {
        let mut union: Vec<f64> = Vec::new();
        let qs = commensurate_q(self.replication);
        for q in &qs {
            let (_, phonons, _) = raw_modes(&self.fc, &self.primitive, *q);
            union.extend(phonons.iter().map(|mode| mode.frequency_cm));
        }
        union.sort_by(f64::total_cmp);
        let supercell = supercell_gamma_modes(&self.fc, &self.primitive);
        let mut whole: Vec<f64> = supercell.iter().map(|mode| mode.frequency_cm).collect();
        whole.sort_by(f64::total_cmp);
        assert_eq!(
            union.len(),
            whole.len(),
            "{} {:?}: the union over {} commensurate q carries {} branches but the supercell \
             Γ spectrum carries {} — the two sides do not even describe the same crystal",
            self.label,
            self.replication,
            qs.len(),
            union.len(),
            whole.len()
        );
        let worst = union
            .iter()
            .zip(whole.iter())
            .fold(0.0f64, |acc, (a, b)| acc.max((a - b).abs()));
        let scale = whole.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
        eprintln!(
            "PHONON {} {:?}: SPECTRUM-UNION folding — {} commensurate q x {} branches = {} \
             frequencies; worst |Δω| {worst:.3e} cm⁻¹ on a spectrum whose largest |ω| is \
             {scale:.2} cm⁻¹ (tolerance {tolerance_cm:.1e})",
            self.label,
            self.replication,
            qs.len(),
            3 * self.fc.primitive_atoms,
            union.len()
        );
        assert!(
            scale > 1.0,
            "{} {:?}: the supercell Γ spectrum is {scale:.3e} cm⁻¹ — the folding gate would \
             be vacuous",
            self.label,
            self.replication
        );
        assert!(
            worst <= tolerance_cm,
            "{} {:?}: the spectrum-union folding identity is broken by {worst:.6e} cm⁻¹ \
             (> {tolerance_cm:.1e}). Both sides are the SAME Φ(Δ) blocks, so this is the \
             phase convention or the Δ linearization of dynamical_matrix, not physics.\n  \
             union      = [{}]\n  supercell Γ = [{}]",
            self.label,
            self.replication,
            format_frequencies(&union),
            format_frequencies(&whole)
        );
        worst
    }

    /// A PROJECTED copy plus the magnitude the projection removed. Never used
    /// as the input to an identity gate — only where a projected quantity is
    /// what is physically wanted (post-ASR acoustic branches).
    pub fn projected(&self) -> (ForceConstants, f64) {
        let mut copy = ForceConstants {
            replication: self.fc.replication,
            primitive_atoms: self.fc.primitive_atoms,
            blocks: self.fc.blocks.clone(),
            translation_invariance: self.fc.translation_invariance,
            symmetrization_residual: self.fc.symmetrization_residual,
            converged: true,
            warnings: Vec::new(),
        };
        let removed = gxtb_rs::phonon::dynmat::apply_acoustic_sum_rule(&mut copy);
        eprintln!(
            "PHONON {}: ASR projection removed {removed:.3e} Eh/bohr²",
            self.label
        );
        (copy, removed)
    }
}

/// Whether an error is the response solver's TYPED refusal of an unstable
/// closed-shell reference: negative curvature of `D + K̃` in the
/// signed-occupation metric (`IndefiniteStrategy::Refuse`). The suite treats
/// that refusal as a FINDING about the model on the torus in question — the
/// electronic reference is not a minimum, so no analytic response exists to
/// gate — and any other error as a defect.
pub fn is_reference_instability(error: &gxtb_rs::GxtbError) -> bool {
    let text = error.to_string();
    text.contains("not positive definite") || text.contains("unstable reference state")
}

/// Print the instability finding in the form every attribution paragraph
/// expects, and panic on anything that is NOT the typed refusal.
pub fn report_reference_instability(
    label: &str,
    replication: [usize; 3],
    error: &gxtb_rs::GxtbError,
) {
    assert!(
        is_reference_instability(error),
        "{label} {replication:?}: the analytic response failed for a reason that is NOT the \
         solver's typed instability refusal — {error}"
    );
    eprintln!(
        "FINDING {label} {replication:?}: the closed-shell SCF reference is UNSTABLE on this \
         torus — the response solver refused with `{error}`. No analytic response exists at \
         a saddle of the orbital energy, so no Hessian, Z* or ε∞ can be gated here; this is \
         the model's electronic structure on this torus (Γ-only sampling for [1,1,1]), \
         reported as a finding rather than hidden by relaxing the solver"
    );
}

// ---------------------------------------------------------------------------
// Convenience
// ---------------------------------------------------------------------------

/// Raw `D(q)` and its modes, with the Hermiticity of the RAW matrix measured
/// before [`modes`] is allowed to touch it.
pub fn raw_modes(
    fc: &ForceConstants,
    primitive: &Molecule,
    q: [f64; 3],
) -> (DynamicalMatrix, Vec<PhononMode>, f64) {
    let dynamical = dynamical_matrix(fc, primitive, q).expect("D(q)");
    let hermiticity = hermiticity_defect(&dynamical);
    let phonons = modes(&dynamical).expect("modes");
    (dynamical, phonons, hermiticity)
}

/// Frequencies of a mode list, ascending.
pub fn frequencies_of(phonons: &[PhononMode]) -> Vec<f64> {
    let mut out: Vec<f64> = phonons.iter().map(|mode| mode.frequency_cm).collect();
    out.sort_by(f64::total_cmp);
    out
}

/// One-line print of a frequency list rounded to 0.01 cm⁻¹.
pub fn format_frequencies(frequencies: &[f64]) -> String {
    frequencies
        .iter()
        .map(|value| format!("{value:.2}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The supercell `Γ` modes, assembled in REAL SPACE from the block-circulant
/// force constants and diagonalized whole.
///
/// `C[(c,A,α),(c′,B,β)] = Φ((c′−c) mod N)[3A+α, 3B+β] / √(m_A m_B)` with the
/// cell index linearized EXACTLY as
/// [`gxtb_rs::phonon::dynmat::dynamical_matrix`] linearizes it (`c₁` outer,
/// `c₃` inner) — the one convention both sides of
/// [`SupercellBattery::assert_spectrum_union_folding`] must share for the
/// comparison to mean anything, and the one a private second copy would get
/// wrong.
///
/// The imaginary part is exactly zero: a `Γ` matrix of real force constants
/// is real. It still goes through the production [`modes`], so the frequency
/// convention (negative cm⁻¹ for an imaginary mode) and the Hermiticity
/// refusal are the SAME ones every other spectrum in the suite went through.
pub fn supercell_gamma_modes(fc: &ForceConstants, primitive: &Molecule) -> Vec<PhononMode> {
    let nat = fc.primitive_atoms;
    assert_eq!(
        primitive.len(),
        nat,
        "supercell Γ modes: the primitive molecule and the force constants disagree on the \
         atom count"
    );
    let [n1, n2, n3] = fc.replication;
    let cells = n1 * n2 * n3;
    assert_eq!(
        fc.blocks.len(),
        cells,
        "supercell Γ modes: {} blocks for a {:?} torus",
        fc.blocks.len(),
        fc.replication
    );
    let dof = 3 * nat;
    let mut inverse_sqrt_mass = Vec::with_capacity(dof);
    for atom in primitive.atoms() {
        let mass = gxtb_rs::hessian::atomic_mass(atom.atomic_number).expect("atomic mass");
        for _ in 0..3 {
            inverse_sqrt_mass.push(1.0 / mass.sqrt());
        }
    }
    let total = cells * dof;
    let mut real = Matrix::zeros(total, total);
    let linear = |c1: usize, c2: usize, c3: usize| (c1 * n2 + c2) * n3 + c3;
    for c1 in 0..n1 {
        for c2 in 0..n2 {
            for c3 in 0..n3 {
                let row_cell = linear(c1, c2, c3);
                for d1 in 0..n1 {
                    for d2 in 0..n2 {
                        for d3 in 0..n3 {
                            let column_cell = linear(d1, d2, d3);
                            // Δ = (c′ − c) mod N, componentwise.
                            let delta = linear(
                                (d1 + n1 - c1) % n1,
                                (d2 + n2 - c2) % n2,
                                (d3 + n3 - c3) % n3,
                            );
                            let block = &fc.blocks[delta];
                            for row in 0..dof {
                                for column in 0..dof {
                                    real[(row_cell * dof + row, column_cell * dof + column)] = block
                                        [(row, column)]
                                        * inverse_sqrt_mass[row]
                                        * inverse_sqrt_mass[column];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let dynamical = DynamicalMatrix {
        real,
        imag: Matrix::zeros(total, total),
    };
    modes(&dynamical).expect("supercell Γ modes")
}

/// Symmetry AND positive definiteness of a computed `ε∞`, with every
/// eigenvalue printed (design §6 gate (iv)).
///
/// `ε∞` is `1 + 4πα/V` with `α = −∂²E/∂F∂F` a second energy derivative, so
/// the tensor is symmetric by construction and positive definite for an
/// insulator — and `dfpt::field` returns it UNSYMMETRIZED, which is what makes
/// the first half a measurement rather than a tautology. The second half is
/// the sharper one: a response that is not positive definite is a `ε∞` the
/// crystal cannot have, and it is the failure mode a torus too small to
/// screen produces (NaCl measures `ε∞ = 95` on `[1,1,1]` against `12` on
/// `[3,1,1]` — large, but still positive definite).
///
/// The insulator floor is `1`: `ε∞ ≥ 1` componentwise in the eigenbasis,
/// because `α` is a positive-semidefinite response. Returns
/// `(asymmetry, eigenvalues ascending)`.
pub fn assert_dielectric_symmetric_positive_definite(
    label: &str,
    response: &gxtb_rs::dfpt::field::DielectricResponse,
    asymmetry_max: f64,
) -> (f64, [f64; 3]) {
    let asymmetry = response.epsilon_asymmetry();
    let mut m = Matrix::zeros(3, 3);
    let mut identity = Matrix::zeros(3, 3);
    for a in 0..3 {
        identity[(a, a)] = 1.0;
        for b in 0..3 {
            m[(a, b)] = 0.5 * (response.epsilon_infinity[a][b] + response.epsilon_infinity[b][a]);
        }
    }
    let eigen = gxtb_rs::scf::generalized_symmetric_eigen(&m, &identity)
        .expect("symmetric 3x3 eigenproblem");
    let mut values = [eigen.values[0], eigen.values[1], eigen.values[2]];
    values.sort_by(f64::total_cmp);
    let scale = response
        .epsilon_infinity
        .iter()
        .flatten()
        .fold(0.0f64, |acc, v| acc.max(v.abs()));
    eprintln!(
        "PHONON {label}: ε∞ eigenvalues [{:.6}, {:.6}, {:.6}], |ε − εᵀ| {asymmetry:.3e} on a \
         scale of {scale:.6}, volume {:.4} bohr³, boundary {:?}",
        values[0], values[1], values[2], response.volume, response.boundary
    );
    assert!(
        response.converged,
        "{label}: the dielectric response did not converge — {:?}",
        response.warnings
    );
    assert!(
        asymmetry <= asymmetry_max * scale.max(1.0),
        "{label}: ε∞ is asymmetric by {asymmetry:.6e} against {asymmetry_max:.1e} x \
         {scale:.6}. ε∞ is a second energy derivative, so this is an assembly or solver \
         fault, not anisotropy"
    );
    assert!(
        values[0] > 1.0,
        "{label}: ε∞ is not positive definite above the insulator floor — smallest \
         eigenvalue {:.6} is not > 1. ε∞ = 1 + 4πα/V with α a positive-semidefinite \
         response, so an eigenvalue at or below 1 is a response the crystal cannot have",
        values[0]
    );
    (asymmetry, values)
}

/// The QUALITATIVE acoustic-dispersion sign report (design §14's printed list),
/// in the eigenvector-selected form the NaCl gate established.
///
/// The `Γ` end comes from [`split_acoustic_optic`], never from "the three
/// lowest": on an anisotropic torus two of the three lowest `Γ` branches can
/// be OPTIC (measured on NaCl `[2,1,1]`: `{−254.34, −254.34, −0.00}` cm⁻¹), and
/// an index-based comparison then reports the optic pair's magnitude as the
/// acoustic scale. Away from `Γ` no such classification exists — rigid
/// translation is not an eigenvector at `q ≠ 0` — so the zone-boundary end is
/// stated as what it is, the three lowest branches. PRINTED, never asserted.
pub fn report_acoustic_dispersion_sign(
    label: &str,
    gamma_modes: &[PhononMode],
    primitive: &Molecule,
    boundary_frequencies: &[f64],
    boundary_label: &str,
) {
    let (acoustic_gamma_branches, _, translational_weight) =
        split_acoustic_optic(gamma_modes, primitive);
    let acoustic_gamma = acoustic_gamma_branches
        .iter()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    let lowest_three: Vec<f64> = boundary_frequencies.iter().take(3).copied().collect();
    let rises = lowest_three.iter().all(|value| *value > acoustic_gamma);
    eprintln!(
        "QUALITATIVE {label}: acoustic dispersion sign — the three TRANSLATIONAL Γ branches \
         (selected by eigenvector, weight {translational_weight:.6} of 3) are [{}] cm⁻¹, i.e. \
         |ω| ≤ {acoustic_gamma:.2}; the three lowest branches at {boundary_label} are [{}] \
         cm⁻¹. The acoustic branches leave Γ at zero and must RISE, so all three must be \
         positive: expectation {} (REPORTED, not gated)",
        format_frequencies(&acoustic_gamma_branches),
        format_frequencies(&lowest_three),
        if rises { "MET" } else { "NOT MET" }
    );
}

/// The commensurate `q` of an `[n, 1, 1]` torus, in fractional units.
pub fn commensurate_q(replication: [usize; 3]) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for i1 in 0..replication[0] {
        for i2 in 0..replication[1] {
            for i3 in 0..replication[2] {
                out.push([
                    i1 as f64 / replication[0] as f64,
                    i2 as f64 / replication[1] as f64,
                    i3 as f64 / replication[2] as f64,
                ]);
            }
        }
    }
    out
}

/// The raw ASR residual of a force-constant set, kept as a named helper so no
/// call site can accidentally measure it AFTER a projection.
pub fn raw_asr(fc: &ForceConstants) -> f64 {
    acoustic_sum_rule_residual(fc)
}

/// Tight-but-default SCF options for the suite. The phonon routes tighten
/// internally (`phonon::dynmat::tightened_scf`); this only adds the derivative
/// buffers the response routes need.
pub fn phonon_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options
}

/// Worst entry-wise deviation between two complex matrices given as parts, and
/// the worst absolute entry of the reference.
pub fn compare_complex(
    have_real: &Matrix,
    have_imag: &Matrix,
    want_real: &Matrix,
    want_imag: &Matrix,
) -> (f64, f64) {
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for row in 0..want_real.nrows() {
        for column in 0..want_real.ncols() {
            worst = worst.max((have_real[(row, column)] - want_real[(row, column)]).abs());
            worst = worst.max((have_imag[(row, column)] - want_imag[(row, column)]).abs());
            scale = scale.max(want_real[(row, column)].abs());
            scale = scale.max(want_imag[(row, column)].abs());
        }
    }
    (worst, scale)
}

/// Worst pairwise frequency gap between two ascending lists.
pub fn worst_frequency_gap(have: &[f64], want: &[f64]) -> f64 {
    assert_eq!(
        have.len(),
        want.len(),
        "frequency lists of different length"
    );
    have.iter()
        .zip(want.iter())
        .fold(0.0f64, |acc, (a, b)| acc.max((a - b).abs()))
}

// ---------------------------------------------------------------------------
// Tensor symmetry measurements (Z*, ε∞)
// ---------------------------------------------------------------------------

/// Decompose a rank-2 tensor against the only form a CUBIC site symmetry
/// (`m-3m`, `-43m`, …) admits — `t·I` — and return `(t, worst deviation)`.
pub fn isotropic_decomposition(tensor: &[[f64; 3]; 3]) -> (f64, f64) {
    let trace = (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0;
    let mut defect = 0.0f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            let isotropic = if alpha == beta { trace } else { 0.0 };
            defect = defect.max((tensor[alpha][beta] - isotropic).abs());
        }
    }
    (trace, defect)
}

/// Decompose a rank-2 tensor against the UNIAXIAL form a `3m`, `4/mmm` or
/// `6mm` site admits about `axis` — `diag(a, a, c)` with `c` on `axis` and
/// every off-diagonal entry zero — and return `(a, c, worst deviation)`.
///
/// The antisymmetric in-plane part an axial vector along `axis` would carry
/// is removed by the mirror in all three of those groups, so the tensor is
/// DIAGONAL, not merely uniaxial in its symmetric part; the deviation
/// reported here includes the off-diagonal entries for that reason.
pub fn uniaxial_decomposition(tensor: &[[f64; 3]; 3], axis: usize) -> (f64, f64, f64) {
    let perpendicular: Vec<usize> = (0..3).filter(|index| *index != axis).collect();
    let a = (tensor[perpendicular[0]][perpendicular[0]]
        + tensor[perpendicular[1]][perpendicular[1]])
        / 2.0;
    let c = tensor[axis][axis];
    let mut defect = 0.0f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            let allowed = if alpha != beta {
                0.0
            } else if alpha == axis {
                c
            } else {
                a
            };
            defect = defect.max((tensor[alpha][beta] - allowed).abs());
        }
    }
    (a, c, defect)
}

/// Worst entry-wise difference between two tensors.
pub fn tensor_difference(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
    let mut worst = 0.0f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            worst = worst.max((a[alpha][beta] - b[alpha][beta]).abs());
        }
    }
    worst
}

/// Worst absolute entry of a tensor — the scale a relative claim is read against.
pub fn tensor_scale(tensor: &[[f64; 3]; 3]) -> f64 {
    tensor
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0f64, |acc, value| acc.max(value.abs()))
}

/// One-line rendering of a 3×3 tensor rounded to 1e-4.
pub fn format_tensor(tensor: &[[f64; 3]; 3]) -> String {
    tensor
        .iter()
        .map(|row| format!("[{:.4}, {:.4}, {:.4}]", row[0], row[1], row[2]))
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------------------
// The non-analytic (LO–TO) term
// ---------------------------------------------------------------------------

/// Frequencies (ascending, cm⁻¹) of the projected analytic `D(Γ)` plus the
/// mass-weighted non-analytic term along `direction` — the `q → 0` limit of
/// the polar crystal approached from that direction.
pub fn nonanalytic_shifted_frequencies(
    analytic_gamma: &DynamicalMatrix,
    split: &gxtb_rs::phonon::dd_split::DipoleDipoleSplit,
    direction: [f64; 3],
    masses: &[f64],
) -> Vec<f64> {
    let nonanalytic = split
        .nonanalytic_gamma_matrix(direction)
        .expect("non-analytic term");
    let mut shifted = DynamicalMatrix {
        real: analytic_gamma.real.clone(),
        imag: analytic_gamma.imag.clone(),
    };
    for row in 0..nonanalytic.nrows() {
        for column in 0..nonanalytic.ncols() {
            shifted.real[(row, column)] +=
                nonanalytic[(row, column)] / (masses[row / 3] * masses[column / 3]).sqrt();
        }
    }
    let mut frequencies =
        gxtb_rs::phonon::dynmat::frequencies_cm(&shifted).expect("LO frequencies");
    frequencies.sort_by(f64::total_cmp);
    frequencies
}

/// Which branches the non-analytic term MOVED: greedy nearest-neighbour
/// matching of `after` against `before` within `tolerance_cm`, returning the
/// unmatched members of each list — `(the frequencies that vanished, the
/// frequencies that appeared)`.
///
/// This is how a rank-one statement is checked without leaning on sorting
/// order: an index-wise comparison of two sorted lists smears one shifted
/// branch over every index it crosses on its way up (ZnO's `E₁(TO)` crosses
/// `E₂(high)` on its way to `E₁(LO)`), whereas a multiset comparison sees
/// exactly one frequency leave and one arrive.
pub fn rank_one_shift(before: &[f64], after: &[f64], tolerance_cm: f64) -> (Vec<f64>, Vec<f64>) {
    let mut taken = vec![false; after.len()];
    let mut vanished = Vec::new();
    for value in before {
        let mut best: Option<(usize, f64)> = None;
        for (index, candidate) in after.iter().enumerate() {
            if taken[index] {
                continue;
            }
            let distance = (candidate - value).abs();
            if distance <= tolerance_cm && best.is_none_or(|(_, d)| distance < d) {
                best = Some((index, distance));
            }
        }
        match best {
            Some((index, _)) => taken[index] = true,
            None => vanished.push(*value),
        }
    }
    let appeared: Vec<f64> = after
        .iter()
        .zip(taken.iter())
        .filter(|(_, was_taken)| !**was_taken)
        .map(|(value, _)| *value)
        .collect();
    (vanished, appeared)
}

/// Atomic masses (amu) of a primitive cell, in atom order.
pub fn atomic_masses(primitive: &Molecule) -> Vec<f64> {
    primitive
        .atoms()
        .iter()
        .map(|atom| gxtb_rs::hessian::atomic_mass(atom.atomic_number).expect("mass"))
        .collect()
}
