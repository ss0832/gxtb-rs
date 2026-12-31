// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The nine crystal fixtures of the phonon validation suite, in the order the
//! suite runs them: high symmetry and few atoms first, so that a phase or
//! assignment error surfaces as a BROKEN DEGENERACY on a two-atom cell before
//! the atom count grows. Reversing the order would leave a discrepancy in a
//! large system unattributable to any mechanism.
//!
//! Every fixture is stated the way a crystallographic table states it — a
//! conventional cell plus Wyckoff-style fractional positions — and reduced to
//! the primitive cell by [`super::CrystalSpec::primitive_molecule`], which
//! asserts the primitive atom count. The companion coordination gate in
//! `tests/phonon_structures.rs` asserts the nearest-neighbour environment of
//! every site, which is what actually catches a mistyped internal coordinate:
//! a wrong `u` still produces a crystal, just not this one.

use super::{ANGSTROM, CrystalSpec, FCC_CENTRING, expand};
use gxtb_rs::Molecule;
use gxtb_rs::molecule::Atom;
use gxtb_rs::periodic::Lattice;

fn fcc_primitive(a: f64) -> [[f64; 3]; 3] {
    let h = a / 2.0;
    [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]
}

fn cubic(a: f64) -> [[f64; 3]; 3] {
    [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
}

// ---------------------------------------------------------------------------
// 1. Rocksalt — NaCl, Fm-3m, 2 atoms
// ---------------------------------------------------------------------------

/// NaCl in the rocksalt structure, `a = 5.60 Å` (the lattice constant the
/// project's existing NaCl phonon gates use, so the numbers here are directly
/// comparable to `tests/phonon.rs`).
///
/// EVERY atom sits on an inversion centre, which is the point of running it:
/// the charge-flow part of `Z*` vanishes by symmetry, so this fixture cannot
/// see a defect in that term at all — [`rocksalt_nacl_distorted`] is the
/// partner that can.
pub fn rocksalt_nacl() -> Molecule {
    let a = 5.60 * ANGSTROM;
    CrystalSpec {
        name: "rocksalt NaCl",
        conventional: cubic(a),
        primitive: fcc_primitive(a),
        basis: expand(
            &[(11, [0.0, 0.0, 0.0]), (17, [0.5, 0.5, 0.5])],
            &FCC_CENTRING,
        ),
        expected_primitive_atoms: 2,
    }
    .primitive_molecule()
}

/// Rocksalt NaCl with the Cl sublattice pushed off its inversion centre by
/// `displacement` bohr along `x`.
///
/// This breaks the inversion symmetry that removes the charge-flow term, so a
/// defect in that term becomes visible in `Z*` — and, because the distortion
/// is a pure sublattice shift, the CUBIC degeneracies of the ideal cell are
/// deliberately destroyed too: this fixture is for the Born charges and the
/// sum rules, not for a degeneracy gate.
pub fn rocksalt_nacl_distorted(displacement: f64) -> Molecule {
    let ideal = rocksalt_nacl();
    let cell = ideal.cell().expect("cell").clone();
    let atoms: Vec<Atom> = ideal
        .atoms()
        .iter()
        .map(|atom| {
            let mut moved = atom.clone();
            if atom.atomic_number == 17 {
                moved.position[0] += displacement;
            }
            moved
        })
        .collect();
    Molecule::new(atoms, 0)
        .expect("distorted NaCl")
        .with_cell(cell)
}

// ---------------------------------------------------------------------------
// 2. Zincblende — ZnS, F-43m, 2 atoms
// ---------------------------------------------------------------------------

/// ZnS in the zincblende structure, `a = 5.41 Å`.
///
/// Cubic like rocksalt but with NO inversion centre: the charge flow that dies
/// in [`rocksalt_nacl`] is alive here, and the pair is the point. The Γ optic
/// branch is still threefold (`T₂`), so the degeneracy gate keeps its teeth.
pub fn zincblende_zns() -> Molecule {
    let a = 5.41 * ANGSTROM;
    CrystalSpec {
        name: "zincblende ZnS",
        conventional: cubic(a),
        primitive: fcc_primitive(a),
        basis: expand(
            &[(30, [0.0, 0.0, 0.0]), (16, [0.25, 0.25, 0.25])],
            &FCC_CENTRING,
        ),
        expected_primitive_atoms: 2,
    }
    .primitive_molecule()
}

// ---------------------------------------------------------------------------
// 3. Fluorite — CaF₂, Fm-3m, 3 atoms
// ---------------------------------------------------------------------------

/// CaF₂ in the fluorite structure, `a = 5.463 Å`.
///
/// 1:2 stoichiometry, and the reason it is here: `Σ_κ Z*_κ = 0` holds for this
/// structure even in an implementation with NO electronic response at all (the
/// nominal ionic charges `+2, −1, −1` already sum to zero), so the sum rule is
/// vacuous as evidence. The falsifier the suite uses instead is
/// `BornCharges::frozen` — the same tensors with the solved orbital response
/// switched off — which must differ measurably from the full ones.
pub fn fluorite_caf2() -> Molecule {
    let a = 5.463 * ANGSTROM;
    CrystalSpec {
        name: "fluorite CaF2",
        conventional: cubic(a),
        primitive: fcc_primitive(a),
        basis: expand(
            &[
                (20, [0.0, 0.0, 0.0]),
                (9, [0.25, 0.25, 0.25]),
                (9, [0.75, 0.75, 0.75]),
            ],
            &FCC_CENTRING,
        ),
        expected_primitive_atoms: 3,
    }
    .primitive_molecule()
}

// ---------------------------------------------------------------------------
// 4. Wurtzite — ZnO, P6_3mc, 4 atoms
// ---------------------------------------------------------------------------

/// ZnO in the wurtzite structure, `a = 3.2495 Å`, `c = 5.2069 Å`, `u = 0.3819`.
///
/// Hexagonal and polar along `c`, so `Z*` and `ε∞` become ANISOTROPIC and the
/// LO–TO splitting becomes direction dependent — none of which a cubic cell
/// can expose. `P6_3mc` is also non-symmorphic (`6_3` screw), so it is a first
/// probe of the `e^{iq·T}` phase convention before rutile makes that the point.
/// The primitive cell IS the conventional hexagonal cell here.
pub fn wurtzite_zno() -> Molecule {
    let a = 3.2495 * ANGSTROM;
    let c = 5.2069 * ANGSTROM;
    let u = 0.3819;
    let hexagonal = [
        [a, 0.0, 0.0],
        [-0.5 * a, 0.5 * f64::sqrt(3.0) * a, 0.0],
        [0.0, 0.0, c],
    ];
    CrystalSpec {
        name: "wurtzite ZnO",
        conventional: hexagonal,
        primitive: hexagonal,
        basis: vec![
            (30, [1.0 / 3.0, 2.0 / 3.0, 0.0]),
            (30, [2.0 / 3.0, 1.0 / 3.0, 0.5]),
            (8, [1.0 / 3.0, 2.0 / 3.0, u]),
            (8, [2.0 / 3.0, 1.0 / 3.0, 0.5 + u]),
        ],
        expected_primitive_atoms: 4,
    }
    .primitive_molecule()
}

// ---------------------------------------------------------------------------
// 5. Rutile — TiO₂, P4_2/mnm, 6 atoms
// ---------------------------------------------------------------------------

/// TiO₂ in the rutile structure, `a = 4.5937 Å`, `c = 2.9587 Å`, `u = 0.30479`.
///
/// Tetragonal and NON-SYMMORPHIC: the `4_2` screw axis maps the two Ti
/// sublattices onto each other with a half-cell translation, so an error in
/// the `e^{iq·T}` phase convention surfaces as a broken symmetry rather than
/// as a small numerical drift. The primitive cell IS the conventional cell.
pub fn rutile_tio2() -> Molecule {
    let a = 4.5937 * ANGSTROM;
    let c = 2.9587 * ANGSTROM;
    let u = 0.30479;
    let tetragonal = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, c]];
    CrystalSpec {
        name: "rutile TiO2",
        conventional: tetragonal,
        primitive: tetragonal,
        basis: vec![
            (22, [0.0, 0.0, 0.0]),
            (22, [0.5, 0.5, 0.5]),
            (8, [u, u, 0.0]),
            (8, [1.0 - u, 1.0 - u, 0.0]),
            (8, [0.5 + u, 0.5 - u, 0.5]),
            (8, [0.5 - u, 0.5 + u, 0.5]),
        ],
        expected_primitive_atoms: 6,
    }
    .primitive_molecule()
}

// ---------------------------------------------------------------------------
// 6. Perovskite — SrTiO₃, Pm-3m, 5 atoms
// ---------------------------------------------------------------------------

/// Cubic SrTiO₃, `a = 3.905 Å`.
///
/// The soft-mode fixture: cubic perovskite is the archetype of a structure
/// whose Γ optic branch can come out imaginary, and it is therefore the one
/// place to test whether an imaginary mode is REAL or an artefact of the Γ
/// cutoff margin or the BvK torus. `Z*` on Ti and O is anomalously large in
/// this structure, so it is also the strongest Born-charge test in the list.
pub fn perovskite_srtio3() -> Molecule {
    let a = 3.905 * ANGSTROM;
    let cell = cubic(a);
    CrystalSpec {
        name: "perovskite SrTiO3",
        conventional: cell,
        primitive: cell,
        basis: vec![
            (38, [0.0, 0.0, 0.0]),
            (22, [0.5, 0.5, 0.5]),
            (8, [0.5, 0.5, 0.0]),
            (8, [0.5, 0.0, 0.5]),
            (8, [0.0, 0.5, 0.5]),
        ],
        expected_primitive_atoms: 5,
    }
    .primitive_molecule()
}

// ---------------------------------------------------------------------------
// 7. Layered rocksalt — LiCoO₂, R-3m, 4 atoms
// ---------------------------------------------------------------------------

/// LiCoO₂ in the `R-3m` layered rocksalt structure, hexagonal
/// `a = 2.8161 Å`, `c = 14.0536 Å`, `z(O) = 0.2395`, given in its RHOMBOHEDRAL
/// primitive cell (4 atoms).
///
/// Quasi-two-dimensional bonding: CoO₂ slabs held apart by Li layers, so the
/// interlayer force constants are dominated by long-range electrostatics and
/// dispersion rather than by covalency. This is the fixture that tests whether
/// the Ewald image sum and the dispersion correction behave along the stacking
/// direction, where the anisotropy of the screening is largest.
///
/// Low-spin Co(III) (`t₂g⁶`) is closed shell, which the analytic periodic
/// Hessian requires.
pub fn layered_rocksalt_licoo2() -> Molecule {
    let a = 2.8161 * ANGSTROM;
    let c = 14.0536 * ANGSTROM;
    let z = 0.2395;
    let root3 = f64::sqrt(3.0);
    // Obverse rhombohedral setting: a₁ + a₂ + a₃ = (0, 0, c), a₁ − a₂ has
    // length a. A hexagonal site (0, 0, w) is (w, w, w) here.
    let rhombohedral = [
        [0.5 * a, -a / (2.0 * root3), c / 3.0],
        [0.0, a / root3, c / 3.0],
        [-0.5 * a, -a / (2.0 * root3), c / 3.0],
    ];
    CrystalSpec {
        name: "layered rocksalt LiCoO2",
        conventional: rhombohedral,
        primitive: rhombohedral,
        basis: vec![
            (3, [0.0, 0.0, 0.0]),
            (27, [0.5, 0.5, 0.5]),
            (8, [z, z, z]),
            (8, [-z, -z, -z]),
        ],
        expected_primitive_atoms: 4,
    }
    .primitive_molecule()
}

// ---------------------------------------------------------------------------
// 8. Spinel — MgAl₂O₄, Fd-3m, 14 primitive atoms
// ---------------------------------------------------------------------------

/// MgAl₂O₄ in the normal spinel structure, `a = 8.0832 Å`, `u = 0.2624`
/// (origin choice 2, the standard setting: the `8a` tetrahedral site sits at
/// `(1/8, 1/8, 1/8)` and the A–O distance is `a√3(u − 1/8)`).
///
/// Fourteen atoms in the primitive cell with MIXED tetrahedral (Mg) and
/// octahedral (Al) coordination: image enumeration, neighbour lists and block
/// bookkeeping break here if anywhere. The oxygen positions are written as the
/// two A-centred tetrahedra rather than as a Wyckoff orbit, because that form
/// is checkable by eye against the coordination gate.
pub fn spinel_mgal2o4() -> Molecule {
    let a = 8.0832 * ANGSTROM;
    let u = 0.2624;
    let d = u - 0.125;
    let a1 = 0.125;
    let a2 = 0.875;
    let oxygen = [
        // The tetrahedron around the 8a site at (1/8, 1/8, 1/8).
        [a1 + d, a1 + d, a1 + d],
        [a1 + d, a1 - d, a1 - d],
        [a1 - d, a1 + d, a1 - d],
        [a1 - d, a1 - d, a1 + d],
        // The tetrahedron around the 8a site at (7/8, 7/8, 7/8).
        [a2 - d, a2 - d, a2 - d],
        [a2 - d, a2 + d, a2 + d],
        [a2 + d, a2 - d, a2 + d],
        [a2 + d, a2 + d, a2 - d],
    ];
    let mut motif: Vec<(u8, [f64; 3])> = vec![
        (12, [a1, a1, a1]),
        (12, [a2, a2, a2]),
        (13, [0.5, 0.5, 0.5]),
        (13, [0.5, 0.25, 0.25]),
        (13, [0.25, 0.5, 0.25]),
        (13, [0.25, 0.25, 0.5]),
    ];
    for position in oxygen {
        motif.push((8, position));
    }
    CrystalSpec {
        name: "spinel MgAl2O4",
        conventional: cubic(a),
        primitive: fcc_primitive(a),
        basis: expand(&motif, &FCC_CENTRING),
        expected_primitive_atoms: 14,
    }
    .primitive_molecule()
}

// ---------------------------------------------------------------------------
// 9. Organometallic — ferrocene
// ---------------------------------------------------------------------------

/// Eclipsed (`D5h`) ferrocene, `Fe(C₅H₅)₂`, as an ISOLATED molecule — 21 atoms.
///
/// The suite starts the organometallic structure here, not in the crystal: if
/// the molecular frequencies are wrong, nothing measured in the crystal can be
/// attributed. Two things this fixture is chosen to stress before any lattice
/// exists: the Eckart/rigid-body projection (five of the six rigid-body
/// directions are nearly degenerate with the ring-torsion mode, and a
/// threshold rule would misclassify them), and the transition-metal d shell,
/// where the model is least parameterized.
///
/// Geometry: `Fe`–ring-plane 1.66 Å, `C–C` 1.43 Å (ring radius
/// `1.43 / (2 sin 36°)`), `C–H` 1.08 Å radially outward in the ring plane.
pub fn ferrocene_molecule() -> Molecule {
    let ring_height = 1.66 * ANGSTROM;
    let carbon_radius = 1.43 * ANGSTROM / (2.0 * (36.0f64).to_radians().sin());
    let hydrogen_radius = carbon_radius + 1.08 * ANGSTROM;
    let mut atoms = vec![Atom {
        atomic_number: 26,
        position: [0.0, 0.0, 0.0],
    }];
    for sign in [1.0f64, -1.0] {
        for index in 0..5 {
            let theta = std::f64::consts::TAU * index as f64 / 5.0;
            atoms.push(Atom {
                atomic_number: 6,
                position: [
                    carbon_radius * theta.cos(),
                    carbon_radius * theta.sin(),
                    sign * ring_height,
                ],
            });
            atoms.push(Atom {
                atomic_number: 1,
                position: [
                    hydrogen_radius * theta.cos(),
                    hydrogen_radius * theta.sin(),
                    sign * ring_height,
                ],
            });
        }
    }
    Molecule::new(atoms, 0).expect("ferrocene")
}

/// [`ferrocene_molecule`] in a large cubic box — the periodic fixture whose Γ
/// phonons must reproduce the molecular frequencies before any real crystal is
/// attempted.
///
/// The box edge is deliberately far above the project's recorded Γ cutoff
/// cliff (crossing ~14 bohr once moved an energy by 35 eV): this is the
/// molecular limit, so the images must not interact at all.
pub fn ferrocene_in_a_box(edge_bohr: f64) -> Molecule {
    assert!(
        edge_bohr >= 28.0,
        "the ferrocene box edge {edge_bohr:.1} bohr is inside the recorded Γ cutoff cliff; \
         the molecular limit needs a box the images cannot see across"
    );
    ferrocene_molecule().with_cell(
        Lattice::new([
            [edge_bohr, 0.0, 0.0],
            [0.0, edge_bohr, 0.0],
            [0.0, 0.0, edge_bohr],
        ])
        .expect("box"),
    )
}

/// A molecular ferrocene CRYSTAL: two molecules per monoclinic cell, `P2₁/n`
/// shaped — molecule 1 at the origin, molecule 2 at `(½, ½, ½)` carrying the
/// screw's twofold rotation.
///
/// 42 atoms. Strong intramolecular bonds and weak intermolecular dispersion
/// differ by two orders of magnitude, so the low-frequency region fills with
/// rigid-molecule librations — which is exactly what makes the ASR projection
/// and the soft-mode-versus-artefact distinction hardest here.
///
/// # The cell is EXPANDED, and that is deliberate
///
/// Real ferrocene packs into `a = 5.93`, `b = 7.60`, `c = 9.04 Å` (`β = 93.2°`,
/// `Z = 2`), but it does so with the molecular `C₅` axes TILTED so the discs
/// interdigitate, and this fixture keeps every molecule in the same idealized
/// orientation. Putting untilted discs into the experimental cell produces a
/// 1.70 Å intermolecular contact — a collision, which the fixture's own gate
/// in `tests/phonon_fixtures.rs` caught. Rather than guess the experimental
/// tilt angles, the cell is expanded to
/// `a = 9.0`, `b = 9.5`, `c = 10.5 Å` so that the closest approach between
/// molecular circumscribed spheres (radius 2.83 Å) is a genuine van der Waals
/// distance.
///
/// What this costs and what it does not: the packing is about half the
/// experimental density, so the librational band comes out softer than the
/// real crystal's — a REPORTED quantity that this suite never gates. What it
/// preserves is everything the fixture is for: a molecular crystal with two
/// orders of magnitude between its intramolecular and intermolecular force
/// constants, two transition-metal centres, low symmetry, and 42 atoms of
/// block bookkeeping.
pub fn ferrocene_crystal() -> Molecule {
    let a = 9.0 * ANGSTROM;
    let b = 9.5 * ANGSTROM;
    let c = 10.5 * ANGSTROM;
    let beta = 93.2f64.to_radians();
    let lattice = [
        [a, 0.0, 0.0],
        [0.0, b, 0.0],
        [c * beta.cos(), 0.0, c * beta.sin()],
    ];
    let molecule = ferrocene_molecule();
    let mut atoms: Vec<Atom> = Vec::with_capacity(2 * molecule.len());
    for atom in molecule.atoms() {
        atoms.push(atom.clone());
    }
    // The screw partner at (½, ½, ½), carrying the twofold rotation about b
    // that `P2₁/n` pairs with the half-cell translation.
    let shift = super::cartesian(&lattice, [0.5, 0.5, 0.5]);
    for atom in molecule.atoms() {
        let mut rotated = atom.clone();
        rotated.position = [
            -atom.position[0] + shift[0],
            atom.position[1] + shift[1],
            -atom.position[2] + shift[2],
        ];
        atoms.push(rotated);
    }
    Molecule::new(atoms, 0)
        .expect("ferrocene crystal")
        .with_cell(Lattice::new(lattice).expect("monoclinic"))
}
