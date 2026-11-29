// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::f64::consts::PI;

use crate::molecule::{Atom, Molecule};

#[derive(Clone, Debug, PartialEq)]
pub struct ValidationGeometryCase {
    pub id: &'static str,
    pub label: &'static str,
    pub molecule: Molecule,
}

pub fn structure_optimization_cases() -> Vec<ValidationGeometryCase> {
    vec![
        ValidationGeometryCase {
            id: "water",
            label: "water",
            molecule: water(),
        },
        ValidationGeometryCase {
            id: "benzene",
            label: "benzene",
            molecule: benzene(),
        },
        ValidationGeometryCase {
            id: "ammonia",
            label: "ammonia",
            molecule: ammonia(),
        },
        ValidationGeometryCase {
            id: "ferrocene",
            label: "ferrocene",
            molecule: ferrocene(),
        },
        ValidationGeometryCase {
            id: "arsenic_benzene_cluster",
            label: "arsenic-benzene cluster",
            molecule: arsenic_benzene_cluster(),
        },
        ValidationGeometryCase {
            id: "phosphorus_trifluoride",
            label: "phosphorus trifluoride",
            molecule: phosphorus_trifluoride(),
        },
        ValidationGeometryCase {
            id: "cobalt_tetracarbonyl",
            label: "cobalt tetracarbonyl",
            molecule: cobalt_tetracarbonyl(),
        },
        ValidationGeometryCase {
            id: "zeise_salt",
            label: "Zeise salt model",
            molecule: zeise_salt_model(),
        },
        ValidationGeometryCase {
            id: "glycine",
            label: "glycine",
            molecule: glycine(),
        },
        ValidationGeometryCase {
            id: "fullerene",
            label: "fullerene",
            molecule: fullerene(),
        },
        ValidationGeometryCase {
            id: "naphthalene_dimer",
            label: "naphthalene dimer",
            molecule: naphthalene_dimer(),
        },
    ]
}

pub fn water() -> Molecule {
    Molecule::new(
        vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [1.8, 0.0, 1.2]),
            atom(1, [-1.8, 0.0, 1.2]),
        ],
        0,
    )
    .unwrap()
}

pub fn ammonia() -> Molecule {
    Molecule::new(
        vec![
            atom(7, [0.0, 0.0, 0.2]),
            atom(1, [1.7, 0.0, -0.5]),
            atom(1, [-0.85, 1.47, -0.5]),
            atom(1, [-0.85, -1.47, -0.5]),
        ],
        0,
    )
    .unwrap()
}

pub fn benzene() -> Molecule {
    aromatic_ring(6, 2.64, 4.08, [0.0, 0.0, 0.0], 0.0)
}

pub fn ferrocene() -> Molecule {
    let mut atoms = vec![atom(26, [0.0, 0.0, 0.0])];
    atoms.extend(cyclopentadienyl_ring(1.0, 2.0, 3.0));
    atoms.extend(cyclopentadienyl_ring(-1.0, 2.0, 3.0));
    Molecule::new(atoms, 0).unwrap()
}

/// A 37-atom heavy-element stress case: an arsenic atom surrounded by three
/// benzene rings (C6H6) placed ~3.8 A away. This is a non-bonded As-arene van
/// der Waals cluster, NOT covalently-bonded triphenylarsine (As(C6H5)3); it is
/// used only as a large-system geometry/optimizer exercise, not as a chemically
/// accurate AsPh3 reference.
pub fn arsenic_benzene_cluster() -> Molecule {
    let mut atoms = vec![atom(33, [0.0, 0.0, 0.0])];
    for group in 0..3 {
        let angle = 2.0 * PI * group as f64 / 3.0;
        let center = [3.8 * angle.cos(), 3.8 * angle.sin(), 0.6];
        let ring = aromatic_ring_atoms(6, 2.55, 3.95, center, angle + 0.2);
        atoms.extend(ring);
    }
    Molecule::new(atoms, 0).unwrap()
}

pub fn phosphorus_trifluoride() -> Molecule {
    Molecule::new(
        vec![
            atom(15, [0.0, 0.0, 0.0]),
            atom(9, [2.8, 0.0, -0.7]),
            atom(9, [-1.4, 2.42, -0.7]),
            atom(9, [-1.4, -2.42, -0.7]),
        ],
        0,
    )
    .unwrap()
}

pub fn cobalt_tetracarbonyl() -> Molecule {
    let axes = tetrahedral_axes();
    let mut atoms = vec![atom(27, [0.0, 0.0, 0.0])];
    for axis in axes {
        atoms.push(atom(6, scale3(axis, 3.4)));
        atoms.push(atom(8, scale3(axis, 5.5)));
    }
    Molecule::new(atoms, -1).unwrap()
}

pub fn zeise_salt_model() -> Molecule {
    Molecule::new(
        vec![
            atom(78, [0.0, 0.0, 0.0]),
            atom(17, [3.9, 0.0, 0.0]),
            atom(17, [-1.9, 3.3, 0.0]),
            atom(17, [-1.9, -3.3, 0.0]),
            atom(6, [0.0, 0.9, 2.2]),
            atom(6, [0.0, -0.9, 2.2]),
            atom(1, [0.0, 1.8, 3.8]),
            atom(1, [0.0, 1.8, 0.8]),
            atom(1, [0.0, -1.8, 3.8]),
            atom(1, [0.0, -1.8, 0.8]),
            atom(19, [7.0, 5.5, 4.5]),
        ],
        0,
    )
    .unwrap()
}

pub fn glycine() -> Molecule {
    Molecule::new(
        vec![
            atom(7, [-2.25, 0.10, 0.25]),
            atom(6, [0.0, 0.0, 0.0]),
            atom(6, [2.65, -0.10, 0.15]),
            atom(8, [3.45, 1.65, 0.35]),
            atom(8, [3.65, -1.75, -0.25]),
            atom(1, [-2.95, 1.25, 0.95]),
            atom(1, [-3.05, -1.05, -0.45]),
            atom(1, [-0.15, 1.75, -0.75]),
            atom(1, [-0.25, -1.45, 0.95]),
            atom(1, [4.80, -1.65, 0.35]),
        ],
        0,
    )
    .unwrap()
}

pub fn fullerene() -> Molecule {
    let mut atoms = Vec::new();
    let n = 60usize;
    let radius = 6.7;
    for i in 0..n {
        let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
        let r = (1.0 - z * z).sqrt();
        let theta = PI * (3.0 - 5.0_f64.sqrt()) * i as f64;
        atoms.push(atom(
            6,
            [
                radius * r * theta.cos(),
                radius * r * theta.sin(),
                radius * z,
            ],
        ));
    }
    Molecule::new(atoms, 0).unwrap()
}

pub fn naphthalene_dimer() -> Molecule {
    let mut atoms = naphthalene_atoms([0.0, 0.0, -3.2]);
    atoms.extend(naphthalene_atoms([1.2, 0.4, 3.2]));
    Molecule::new(atoms, 0).unwrap()
}

fn aromatic_ring(
    n: usize,
    carbon_radius: f64,
    hydrogen_radius: f64,
    center: [f64; 3],
    phase: f64,
) -> Molecule {
    Molecule::new(
        aromatic_ring_atoms(n, carbon_radius, hydrogen_radius, center, phase),
        0,
    )
    .unwrap()
}

fn aromatic_ring_atoms(
    n: usize,
    carbon_radius: f64,
    hydrogen_radius: f64,
    center: [f64; 3],
    phase: f64,
) -> Vec<Atom> {
    let mut atoms = Vec::new();
    for i in 0..n {
        let angle = phase + 2.0 * PI * i as f64 / n as f64;
        atoms.push(atom(
            6,
            [
                center[0] + carbon_radius * angle.cos(),
                center[1] + carbon_radius * angle.sin(),
                center[2],
            ],
        ));
    }
    for i in 0..n {
        let angle = phase + 2.0 * PI * i as f64 / n as f64;
        atoms.push(atom(
            1,
            [
                center[0] + hydrogen_radius * angle.cos(),
                center[1] + hydrogen_radius * angle.sin(),
                center[2],
            ],
        ));
    }
    atoms
}

fn cyclopentadienyl_ring(z: f64, carbon_radius: f64, hydrogen_radius: f64) -> Vec<Atom> {
    let mut atoms = Vec::new();
    for i in 0..5 {
        let angle = 2.0 * PI * i as f64 / 5.0 + if z > 0.0 { 0.0 } else { PI / 5.0 };
        atoms.push(atom(
            6,
            [carbon_radius * angle.cos(), carbon_radius * angle.sin(), z],
        ));
    }
    for i in 0..5 {
        let angle = 2.0 * PI * i as f64 / 5.0 + if z > 0.0 { 0.0 } else { PI / 5.0 };
        atoms.push(atom(
            1,
            [
                hydrogen_radius * angle.cos(),
                hydrogen_radius * angle.sin(),
                z,
            ],
        ));
    }
    atoms
}

fn naphthalene_atoms(center: [f64; 3]) -> Vec<Atom> {
    let carbons = [
        [-2.6, 0.0, 0.0],
        [-1.3, 2.25, 0.0],
        [1.3, 2.25, 0.0],
        [2.6, 0.0, 0.0],
        [1.3, -2.25, 0.0],
        [-1.3, -2.25, 0.0],
        [-3.9, 2.25, 0.0],
        [-5.2, 0.0, 0.0],
        [-3.9, -2.25, 0.0],
        [3.9, 0.0, 0.0],
    ];
    let hydrogens = [
        [-3.9, 4.05, 0.0],
        [-6.2, 0.0, 0.0],
        [-3.9, -4.05, 0.0],
        [3.9, 2.0, 0.0],
        [5.8, 0.0, 0.0],
        [3.9, -2.0, 0.0],
        [1.3, 4.1, 0.0],
        [1.3, -4.1, 0.0],
    ];
    carbons
        .into_iter()
        .map(|p| atom(6, add3(p, center)))
        .chain(hydrogens.into_iter().map(|p| atom(1, add3(p, center))))
        .collect()
}

fn tetrahedral_axes() -> [[f64; 3]; 4] {
    let inv = 1.0 / 3.0_f64.sqrt();
    [
        [inv, inv, inv],
        [inv, -inv, -inv],
        [-inv, inv, -inv],
        [-inv, -inv, inv],
    ]
}

fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
    Atom {
        atomic_number,
        position,
    }
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(a: [f64; 3], scale: f64) -> [f64; 3] {
    [a[0] * scale, a[1] * scale, a[2] * scale]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glycine_case_is_not_planar() {
        let molecule = glycine();
        let z_min = molecule
            .atoms()
            .iter()
            .map(|atom| atom.position[2])
            .fold(f64::INFINITY, f64::min);
        let z_max = molecule
            .atoms()
            .iter()
            .map(|atom| atom.position[2])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(z_max - z_min > 1.0);
    }

    #[test]
    fn zeise_salt_model_has_neutral_counterion_complex() {
        let molecule = zeise_salt_model();
        assert_eq!(molecule.total_charge(), 0);
        let potassium = molecule.len() - 1;
        assert!(molecule.distance(0, potassium) > 8.0);
        assert!(molecule.distance(4, potassium) > 7.0);
        assert!(molecule.distance(5, potassium) > 7.0);
    }
}
