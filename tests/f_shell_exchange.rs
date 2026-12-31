// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Exchange within an f shell: the orientation of a molecule must not matter,
//! and the values are those of the reference program
//! (`validation/oracle/official-v2.0.1/distorted`).

use gxtb_rs::{CoordinateUnit, GxtbCalculator, Molecule, ParameterStore};

fn structure(file: &str, multiplicity: u8, turn: bool) -> Molecule {
    let path = format!("validation/oracle/structures/{file}.xyz");
    let molecule = Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect("structure");
    let mut atoms = molecule.atoms().to_vec();
    if turn {
        for (axis, angle) in [(0_usize, 0.61_f64), (1, 1.13), (2, 2.27)] {
            let (sine, cosine) = angle.sin_cos();
            let (p, q) = ((axis + 1) % 3, (axis + 2) % 3);
            for atom in &mut atoms {
                let (a, b) = (atom.position[p], atom.position[q]);
                atom.position[p] = cosine * a - sine * b;
                atom.position[q] = sine * a + cosine * b;
            }
        }
    }
    Molecule::with_charge_and_multiplicity(atoms, 0, multiplicity).expect("molecule")
}

struct Case {
    file: &'static str,
    multiplicity: u8,
    /// Total energy of the reference program (Eh).
    reference: f64,
}

const CASES: [Case; 5] = [
    Case {
        file: "A058_CeCl3",
        multiplicity: 2,
        reference: -1855.6999108245,
    },
    Case {
        file: "A059_PrCl3",
        multiplicity: 3,
        reference: -1897.7168316774,
    },
    Case {
        file: "A090_ThCl4",
        multiplicity: 1,
        reference: -2248.3056415109,
    },
    Case {
        file: "A092_UF6",
        multiplicity: 1,
        reference: -1076.2238925677,
    },
    Case {
        file: "A093_NpF6",
        multiplicity: 2,
        reference: -1113.5228602699,
    },
];

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

#[test]
fn energies_with_f_shells_match_the_reference_in_any_orientation() {
    let calculator = calculator();
    for case in &CASES {
        let [plain, turned] = [false, true].map(|turn| {
            let molecule = structure(case.file, case.multiplicity, turn);
            let (result, state) = calculator
                .calculate_with_generated_state(&molecule, Default::default())
                .expect("energy");
            assert!(state.scc_converged, "{}", case.file);
            result.energy.total()
        });
        assert!(
            (plain - turned).abs() < 1.0e-8,
            "{}: {plain} against {turned} after a rotation",
            case.file
        );
        assert!(
            (plain - case.reference).abs() < 6.0e-7,
            "{}: {plain} against {}",
            case.file,
            case.reference
        );
    }
}

/// The bonds along x, y and z of an octahedral hexafluoride carry one force.
#[test]
fn the_forces_of_the_hexafluorides_are_octahedral_and_match_the_reference() {
    let calculator = calculator();
    for (file, multiplicity, reference) in [
        ("A092_UF6", 1, 0.115354609622),
        ("A093_NpF6", 2, 0.072852771361),
    ] {
        let molecule = structure(file, multiplicity, false);
        let (result, _) = calculator
            .calculate_with_generated_state(&molecule, Default::default())
            .expect("gradient");
        let gradient = &result.gradient;
        for atom in 1..7 {
            let force = gradient[atom].iter().map(|g| g * g).sum::<f64>().sqrt();
            assert!(
                (force - reference).abs() < 2.0e-7,
                "{file} atom {atom}: {force} against {reference}"
            );
        }
        let force = |atom: usize| gradient[atom].iter().map(|g| g * g).sum::<f64>().sqrt();
        for atom in 2..7 {
            assert!(
                (force(atom) - force(1)).abs() < 1.0e-9,
                "{file}: {} against {}",
                force(atom),
                force(1)
            );
        }
    }
}
