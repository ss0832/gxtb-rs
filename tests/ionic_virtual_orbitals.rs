// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Public molecular attachment calculation on water with a restored oxygen core.

use gxtb_rs::virtual_orbitals::{
    IonicVirtualOptions, ionic_parent_excitation_states, ionic_virtual_orbitals,
};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

#[test]
fn hydrogen_attachment_determinants_track_after_reconverging_the_geometry() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut scf = GeneratedScfOptions::default();
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.density_tolerance = 1e-10;
    scf.scf.residual_tolerance = 1e-10;
    let options = IonicVirtualOptions {
        shells: 2,
        max_l: 0,
        largest_exponent: 0.25,
        ..Default::default()
    };
    let solve = |r: f64| {
        let mol = Molecule::new(
            [-r / 2.0, r / 2.0]
                .into_iter()
                .map(|z| Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, z],
                })
                .collect(),
            0,
        )
        .unwrap();
        ionic_parent_excitation_states(&calc, &mol, &scf, &options, 4).unwrap()
    };
    let central = solve(1.4);
    let distant = solve(1.41);
    let identity = central.cross_final_state_overlaps(&central).unwrap();
    let forward = central.cross_final_state_overlaps(&distant).unwrap();
    let backward = distant.cross_final_state_overlaps(&central).unwrap();
    assert!(identity.nrows() >= 3);
    for i in 0..identity.nrows() {
        for j in 0..identity.ncols() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((identity[(i, j)] - expected).abs() < 1e-8);
            assert!((forward[(i, j)] - backward[(j, i)]).abs() < 1e-8);
        }
    }
    assert!(forward[(0, 0)].abs() > 0.999);
    assert!(
        (central.spectrum.energies_hartree[0] - distant.spectrum.energies_hartree[0]).abs() > 1e-5
    );
}

#[test]
fn water_cation_uses_the_same_vertical_threshold_as_separate_scf_calls() {
    let atoms = vec![
        Atom {
            atomic_number: 8,
            position: [0., 0., 0.],
        },
        Atom {
            atomic_number: 1,
            position: [1.43, 1.1, 0.],
        },
        Atom {
            atomic_number: 1,
            position: [-1.43, 1.1, 0.],
        },
    ];
    let water = Molecule::new(atoms.clone(), 0).unwrap();
    let ion = Molecule::with_charge_and_multiplicity(atoms, 1, 2).unwrap();
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let scf = GeneratedScfOptions::default();
    let energy = |m: &Molecule| {
        calc.calculate_with_generated_state(m, scf.clone())
            .unwrap()
            .0
            .energy
            .total()
    };
    let reference = energy(&ion) - energy(&water);
    // Separate public single-point calls on the same geometry in bohr, singlet
    // H2O and doublet H2O+, integer occupation, standard parameters, hartree.
    assert!((reference - 0.476836073386494).abs() < 1e-9);
    let r = ionic_virtual_orbitals(
        &calc,
        &water,
        &scf,
        &IonicVirtualOptions {
            shells: 1,
            max_l: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r.frozen_core_orbitals, 1);
    assert_eq!(r.core_electrons, [5, 4]);
    assert_eq!(r.attachment_spin, "beta");
    assert!((r.ionization_hartree - reference).abs() < 1e-10);
    assert!(r.core_overlap_error < 1e-8 && r.orthonormality_error < 1e-8);
    assert!(r.projected_residual_hartree < 1e-9);
    assert_eq!(
        r.coefficients.ncols() + 4 + r.discarded_metric_directions,
        r.coefficients.nrows()
    );
    assert!(r.orbital_energies_hartree[0] < 0.);
    eprintln!(
        "H2O threshold {:.12} Eh, lowest {:.12} Eh, core overlap {:.3e}, projected residual {:.3e} Eh",
        r.ionization_hartree,
        r.orbital_energies_hartree[0],
        r.core_overlap_error,
        r.projected_residual_hartree
    );
}

#[test]
fn a_memory_limit_bounds_the_ionic_basis() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let atoms = [-0.7, 0.7].map(|z| Atom {
        atomic_number: 1,
        position: [0.0, 0.0, z],
    });
    let mol = Molecule::new(atoms.to_vec(), 0).unwrap();
    let scf = GeneratedScfOptions::default();
    let solve = |memory_limit_bytes| {
        ionic_virtual_orbitals(
            &calc,
            &mol,
            &scf,
            &IonicVirtualOptions {
                memory_limit_bytes,
                ..Default::default()
            },
        )
    };
    let error = solve(Some(1023)).err().unwrap().to_string();
    assert!(error.contains("the memory limit is 1023 B"), "{error}");
    let (bounded, free) = (solve(Some(1 << 30)).unwrap(), solve(None).unwrap());
    assert_eq!(
        bounded.orbital_energies_hartree,
        free.orbital_energies_hartree
    );
}
