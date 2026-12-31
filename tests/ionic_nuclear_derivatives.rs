// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Frozen-core attachment forces compared with independently reconverged
//! whole-determinant states at positive and negative Cartesian displacements.

use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::virtual_orbitals::{
    IonicVirtualOptions,
    derivatives::{IonicRoot, ionic_energy_gradient, ionic_energy_hessian},
    ionic_parent_excitation_states, ionic_virtual_orbitals,
};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

#[test]
fn rotated_hydrogen_ionic_gradients_match_all_reconverged_components() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let direction: [f64; 3] = [0.31, -0.46, 0.83];
    let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
    let molecule = Molecule::new(
        [-0.7, 0.7]
            .into_iter()
            .map(|z| Atom {
                atomic_number: 1,
                position: direction.map(|v| v * z / norm),
            })
            .collect(),
        0,
    )
    .unwrap();
    let mut scf = GeneratedScfOptions::default();
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.density_tolerance = 1e-10;
    scf.scf.residual_tolerance = 1e-10;
    let basis = IonicVirtualOptions {
        shells: 2,
        max_l: 0,
        ..Default::default()
    };
    let derivatives = [IonicRoot::Attachment(0), IonicRoot::ParentOrthogonal(0)].map(|root| {
        ionic_energy_gradient(
            &calc,
            &molecule,
            &scf,
            &basis,
            root,
            None,
            &ResponseSolverConfig::default(),
        )
        .unwrap()
    });
    let reference = ionic_parent_excitation_states(&calc, &molecule, &scf, &basis, 4).unwrap();
    let displaced_energies = |a: usize, delta: f64| {
        let mut atoms = molecule.atoms().to_vec();
        atoms[a / 3].position[a % 3] += delta;
        let displaced = Molecule::new(atoms, 0).unwrap();
        let ion = ionic_virtual_orbitals(&calc, &displaced, &scf, &basis).unwrap();
        let states = ionic_parent_excitation_states(&calc, &displaced, &scf, &basis, 4).unwrap();
        let overlaps = reference.cross_final_state_overlaps(&states).unwrap();
        let selected = (0..overlaps.ncols())
            .max_by(|&i, &j| overlaps[(0, i)].abs().total_cmp(&overlaps[(0, j)].abs()))
            .unwrap();
        assert!(overlaps[(0, selected)].abs() > 0.99);
        [
            ion.orbital_energies_hartree[0],
            states.spectrum.orbital_energies_hartree[selected],
        ]
        .map(|epsilon| {
            [
                ion.parent_energy_hartree,
                ion.ion_energy_hartree,
                epsilon,
                ion.ion_energy_hartree + epsilon,
                ion.ionization_hartree + epsilon,
            ]
        })
    };

    let steps = [8e-3, 4e-3, 2e-3, 1e-3, 5e-4];
    let mut errors = [[[0.0_f64; 5]; 2]; 4];
    for a in 0..6 {
        let odd = steps.map(|step| {
            let plus = displaced_energies(a, step);
            let minus = displaced_energies(a, -step);
            std::array::from_fn::<_, 2, _>(|root| {
                std::array::from_fn::<_, 5, _>(|term| plus[root][term] - minus[root][term])
            })
        });
        for (root, r) in derivatives.iter().enumerate() {
            let analytic = [
                &r.parent_gradient,
                &r.ion_gradient,
                &r.attachment_gradient,
                &r.final_gradient,
                &r.excitation_gradient,
            ];
            for (i, h) in steps.iter().enumerate().skip(1) {
                for (term, column) in analytic.iter().enumerate() {
                    let numeric = (8.0 * odd[i][root][term] - odd[i - 1][root][term]) / (12.0 * h);
                    errors[i - 1][root][term] =
                        errors[i - 1][root][term].max((numeric - column[a]).abs());
                }
            }
        }
    }
    for (h, errors) in steps[1..].iter().zip(&errors) {
        println!(
            "H2 analytic frozen-ion nuclear gradient h={h:.3e} bohr, max errors [parent, ion, attachment, final, excitation] {errors:?} Eh/bohr"
        );
    }
    assert!(errors.iter().flatten().flatten().all(|&error| error < 5e-8));
    for r in &derivatives {
        assert!(r.max_response_residual < 1e-8);
        for g in [
            &r.parent_gradient,
            &r.ion_gradient,
            &r.attachment_gradient,
            &r.final_gradient,
            &r.excitation_gradient,
        ] {
            for a in 0..3 {
                assert!((g[a] + g[a + 3]).abs() < 1e-8);
            }
        }
    }
}

#[test]
fn mixed_parent_orthogonal_curvature_matches_reconverged_energies() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let axis = [0.31_f64, -0.46, 0.83];
    let norm = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
    let molecule = Molecule::new(
        [-0.7, 0.7]
            .into_iter()
            .map(|z| Atom {
                atomic_number: 1,
                position: axis.map(|v| z * v / norm),
            })
            .collect(),
        0,
    )
    .unwrap();
    let mut scf = GeneratedScfOptions::default();
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.density_tolerance = 1e-10;
    scf.scf.residual_tolerance = 1e-10;
    let basis = IonicVirtualOptions {
        shells: 2,
        max_l: 0,
        ..Default::default()
    };
    let hessian = ionic_energy_hessian(
        &calc,
        &molecule,
        &scf,
        &basis,
        IonicRoot::ParentOrthogonal(0),
        Some(&[1, 2]),
        &ResponseSolverConfig::default(),
    )
    .unwrap();
    let state = ionic_parent_excitation_states(&calc, &molecule, &scf, &basis, 4).unwrap();
    let energies = |dy: f64, dz: f64| {
        let mut atoms = molecule.atoms().to_vec();
        atoms[0].position[1] += dy;
        atoms[0].position[2] += dz;
        let displaced = Molecule::new(atoms, 0).unwrap();
        let trial = ionic_parent_excitation_states(&calc, &displaced, &scf, &basis, 4).unwrap();
        let overlap = state.cross_final_state_overlaps(&trial).unwrap();
        let root = (0..overlap.ncols())
            .max_by(|&i, &j| overlap[(0, i)].abs().total_cmp(&overlap[(0, j)].abs()))
            .unwrap();
        assert!(overlap[(0, root)].abs() > 0.99);
        trial.spectrum.energies_hartree[root]
    };
    let finite_difference = |h: f64| {
        (energies(h, h) - energies(h, -h) - energies(-h, h) + energies(-h, -h)) / (4.0 * h * h)
    };
    let independent = (4.0 * finite_difference(0.002) - finite_difference(0.004)) / 3.0;
    assert!((hessian.excitation_hessian[(0, 1)] - independent).abs() < 5e-8);
    assert!(hessian.antisymmetry < 1e-9);
}

/// The attachment gradient on the fixed-rank surface when the projected
/// overlap holds directions below the metric cutoff. Every reconverged
/// displacement must retain the same number of directions.
#[test]
fn attachment_gradient_with_discarded_overlap_directions_matches_reconverged_levels() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let atoms = vec![
        Atom {
            atomic_number: 3,
            position: [0.11, -0.07, 0.05],
        },
        Atom {
            atomic_number: 1,
            position: [0.35, 0.42, 3.02],
        },
    ];
    let molecule = Molecule::new(atoms.clone(), 0).unwrap();
    let mut scf = GeneratedScfOptions::default();
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.density_tolerance = 1e-10;
    scf.scf.residual_tolerance = 1e-10;
    let basis = IonicVirtualOptions {
        shells: 5,
        max_l: 1,
        largest_exponent: 1.2,
        ratio: 1.4,
        metric_cutoff: 1e-5,
        ..Default::default()
    };
    let reference = ionic_virtual_orbitals(&calc, &molecule, &scf, &basis).unwrap();
    assert!(reference.discarded_metric_directions > 0);
    // The two lowest isolated roots (σ levels of the linear molecule).
    let e = &reference.orbital_energies_hartree;
    let isolated: Vec<usize> = (0..e.len())
        .filter(|&i| (0..e.len()).all(|j| j == i || (e[j] - e[i]).abs() > 1e-6))
        .take(2)
        .collect();
    assert_eq!(isolated.len(), 2);
    for root in isolated {
        let analytic = ionic_energy_gradient(
            &calc,
            &molecule,
            &scf,
            &basis,
            IonicRoot::Attachment(root),
            None,
            &ResponseSolverConfig::default(),
        )
        .unwrap();
        assert_eq!(
            analytic.discarded_metric_directions,
            reference.discarded_metric_directions
        );
        println!(
            "root {root}: {} discarded directions, cutoff margin {:.3e}",
            analytic.discarded_metric_directions, analytic.metric_cutoff_margin
        );
        assert!(analytic.metric_cutoff_margin > 1.5);
        let energy = |a: usize, delta: f64| {
            let mut moved = atoms.clone();
            moved[a / 3].position[a % 3] += delta;
            let displaced = Molecule::new(moved, 0).unwrap();
            let levels = ionic_virtual_orbitals(&calc, &displaced, &scf, &basis).unwrap();
            assert_eq!(
                levels.discarded_metric_directions,
                reference.discarded_metric_directions
            );
            levels.orbital_energies_hartree[root]
        };
        let steps = [4e-3, 2e-3, 1e-3];
        let mut errors = [0f64; 2];
        for a in 0..6 {
            let odd = steps.map(|h| energy(a, h) - energy(a, -h));
            for i in 1..steps.len() {
                let numeric = (8.0 * odd[i] - odd[i - 1]) / (12.0 * steps[i]);
                errors[i - 1] = errors[i - 1].max((numeric - analytic.attachment_gradient[a]).abs());
            }
        }
        println!("root {root}: max attachment gradient errors {errors:?} Eh/bohr");
        assert!(errors[1] < 5e-7, "root {root}: {errors:?}");
    }
}
