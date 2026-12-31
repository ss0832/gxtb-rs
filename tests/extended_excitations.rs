// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Public-entry checks of the overlapping g-xTB limit and an interacting
//! paired-electron augmented-space calculation.

use gxtb_rs::response::excited_hessian::excited_state_hessian;
use gxtb_rs::response::{ResponseSolverConfig, TdMethod, TdOptions, excitations};
use gxtb_rs::virtual_orbitals::extended::{
    ExtendedTdOptions, extended_excitation_states, extended_excitations, extended_excited_hessian,
};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap())
}

fn hydrogen() -> Molecule {
    Molecule::new(
        [-0.7, 0.7]
            .into_iter()
            .map(|z| Atom {
                atomic_number: 1,
                position: [0.0, 0.0, z],
            })
            .collect(),
        0,
    )
    .unwrap()
}

#[test]
fn no_extension_reproduces_standard_gxtb_root_and_strength() {
    let calc = calculator();
    let mol = hydrogen();
    let scf = GeneratedScfOptions::default();
    for method in [TdMethod::Tda, TdMethod::Rpa] {
        let baseline = excitations(
            &calc,
            &mol,
            &scf,
            &TdOptions {
                method,
                n_states: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let ext = extended_excitations(
            &calc,
            &mol,
            &scf,
            &ExtendedTdOptions {
                method,
                states: 1,
                shells: 0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ext.augmented_ao_count, ext.original_ao_count);
        assert!((ext.ground_energy_hartree - ext.parent_energy_hartree).abs() < 1e-9);
        let root = &baseline.states[0];
        assert!((ext.energies_hartree[0] - root.omega).abs() < 5e-8);
        assert!((ext.oscillator_strengths[0] - root.oscillator_strength).abs() < 5e-8);
        for i in 0..3 {
            assert!((ext.dipoles[(0, i)].abs() - root.transition_dipole[i].abs()).abs() < 5e-8);
        }
    }
}

#[test]
fn hydrogen_uses_augmented_ground_and_backwards_response() {
    let calc = calculator();
    let mol = hydrogen();
    let mut scf = GeneratedScfOptions::default();
    scf.scf.density_tolerance = 1e-10;
    scf.scf.residual_tolerance = 1e-10;
    scf.scf.energy_tolerance = 1e-12;
    let mut options = ExtendedTdOptions {
        states: 8,
        shells: 1,
        largest_exponent: 0.12,
        ..Default::default()
    };
    let rpa = extended_excitations(&calc, &mol, &scf, &options).unwrap();
    let first_rpa = extended_excitations(
        &calc,
        &mol,
        &scf,
        &ExtendedTdOptions {
            states: 1,
            ..options.clone()
        },
    )
    .unwrap();
    assert!(first_rpa.energies_hartree.len() < rpa.energies_hartree.len());
    for frequency in [0.0, 0.1] {
        let a = first_rpa.polarizability(frequency).unwrap();
        let b = rpa.polarizability(frequency).unwrap();
        for (x, y) in a.into_iter().flatten().zip(b.into_iter().flatten()) {
            assert!((x - y).abs() < 1e-12);
        }
    }
    options.method = TdMethod::Tda;
    let tda = extended_excitations(&calc, &mol, &scf, &options).unwrap();
    for spectrum in [&rpa, &tda] {
        assert!(spectrum.retained_active_orbitals > spectrum.original_ao_count);
        assert!(spectrum.ground_scf_residual_hartree < 1e-8);
        assert!(spectrum.max_response_residual_hartree < 1e-9);
        assert!(spectrum.max_response_norm_error < 1e-9);
        assert!(spectrum.ground_energy_hartree < spectrum.parent_energy_hartree - 1e-6);
        assert!(spectrum.oscillator_strengths.iter().any(|&f| f > 1e-3));
        for (i, &energy) in spectrum.energies_hartree.iter().enumerate() {
            let dip2: f64 = (0..3).map(|d| spectrum.dipoles[(i, d)].powi(2)).sum();
            assert!((spectrum.oscillator_strengths[i] - (2.0 / 3.0) * energy * dip2).abs() < 1e-12);
        }
    }
    assert_eq!(rpa.ground_energy_hartree, tda.ground_energy_hartree);
    assert!((rpa.energies_hartree[0] - tda.energies_hartree[0]).abs() > 1e-5);
}

#[test]
fn normalized_transition_shapes_track_distinct_hydrogen_roots() {
    let calc = calculator();
    let molecule = hydrogen();
    let mut atoms = molecule.atoms().to_vec();
    atoms[1].position[2] += 0.004;
    let displaced = Molecule::new(atoms, 0).unwrap();
    let scf = GeneratedScfOptions::default();
    for method in [TdMethod::Tda, TdMethod::Rpa] {
        let options = ExtendedTdOptions {
            shells: 1,
            largest_exponent: 0.13,
            max_l: 0,
            method,
            ..Default::default()
        };
        let a = extended_excitation_states(&calc, &molecule, &scf, &options).unwrap();
        let b = extended_excitation_states(&calc, &displaced, &scf, &options).unwrap();
        let own = a.cross_transition_overlaps(&a).unwrap();
        for i in 0..own.nrows() {
            assert!((own[(i, i)] - 1.0).abs() < 1e-10);
        }
        let ab = a.cross_transition_overlaps(&b).unwrap();
        let ba = b.cross_transition_overlaps(&a).unwrap();
        assert!(ab.sub(&ba.transpose()).unwrap().max_abs() < 1e-11);
        assert!(ab[(0, 0)].abs() > 0.999);
        assert!((1..ab.ncols()).all(|j| ab[(0, j)].abs() < ab[(0, 0)].abs()));
    }
}

#[test]
fn one_pair_rpa_hessian_reduces_to_the_ordinary_cartesian_result() {
    let calc = calculator();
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
    let solver = ResponseSolverConfig::default();
    for method in [TdMethod::Tda, TdMethod::Rpa] {
        let td = TdOptions {
            method,
            tolerance: 1e-10,
            ..Default::default()
        };
        let ext = ExtendedTdOptions {
            method,
            shells: 0,
            ..Default::default()
        };
        let reference = excited_state_hessian(&calc, &molecule, &scf, &td, 0, &solver).unwrap();
        let augmented =
            extended_excited_hessian(&calc, &molecule, &scf, &ext, 0, None, &solver).unwrap();
        assert!(reference.converged);
        assert!(
            reference
                .omega_hessian
                .sub(&augmented.excitation_hessian)
                .unwrap()
                .max_abs()
                < 1e-8
        );
        assert!(
            reference
                .total_hessian
                .sub(&augmented.total_hessian)
                .unwrap()
                .max_abs()
                < 1e-8
        );
    }
}

/// Eight layers of s and p functions give H2 more than 64 AOs. The basis
/// contains the smaller one, so the variational energy cannot rise.
#[test]
fn a_nested_basis_beyond_sixty_four_orbitals_lowers_the_variational_energy() {
    let (calc, mol) = (calculator(), hydrogen());
    let scf = GeneratedScfOptions::default();
    let solve = |shells| {
        extended_excitations(
            &calc,
            &mol,
            &scf,
            &ExtendedTdOptions {
                shells,
                ratio: 2.0,
                largest_exponent: 0.6,
                metric_cutoff: 1e-6,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let (small, large) = (solve(4), solve(8));
    assert!(small.augmented_ao_count < 64);
    assert!(large.augmented_ao_count > 64);
    assert!(large.augmented_ao_count > small.augmented_ao_count);
    assert!(large.ground_energy_hartree < small.ground_energy_hartree - 1e-7);
    assert!(large.max_response_residual_hartree < 1e-7);
    assert!(large.max_response_norm_error < 1e-9);
}

#[test]
fn a_memory_limit_refuses_every_extended_entry_before_the_integrals() {
    use gxtb_rs::virtual_orbitals::extended::{
        extended_excited_gradient, extended_ground_gradient, extended_ground_hessian,
    };
    let (calc, mol) = (calculator(), hydrogen());
    let scf = GeneratedScfOptions::default();
    let with = |memory_limit_bytes| ExtendedTdOptions {
        shells: 1,
        memory_limit_bytes,
        ..Default::default()
    };
    let none = with(Some(0));
    let messages = [
        extended_excitations(&calc, &mol, &scf, &none).unwrap_err(),
        extended_excitation_states(&calc, &mol, &scf, &none)
            .err()
            .unwrap(),
        extended_ground_gradient(&calc, &mol, &scf, &none, None).unwrap_err(),
        extended_excited_gradient(&calc, &mol, &scf, &none, 0, None).unwrap_err(),
        extended_ground_hessian(&calc, &mol, &scf, &none, None, &Default::default())
            .err()
            .unwrap(),
        extended_excited_hessian(&calc, &mol, &scf, &none, 0, None, &Default::default())
            .err()
            .unwrap(),
    ]
    .map(|e| e.to_string());
    for message in &messages {
        assert!(message.contains("the memory limit is 0 B"), "{message}");
        assert!(message.contains("augmented AOs"), "{message}");
    }
    // A sufficient limit and no limit give the same bits.
    let bounded = extended_excitations(&calc, &mol, &scf, &with(Some(1 << 30))).unwrap();
    let free = extended_excitations(&calc, &mol, &scf, &with(None)).unwrap();
    assert_eq!(bounded.energies_hartree, free.energies_hartree);
    assert_eq!(bounded.ground_energy_hartree, free.ground_energy_hartree);
}

#[test]
fn layer_counts_beyond_the_integer_range_are_refused() {
    let (calc, mol) = (calculator(), hydrogen());
    let scf = GeneratedScfOptions::default();
    for shells in [usize::MAX, usize::MAX / 8, 1 << 40] {
        let error = extended_excitations(
            &calc,
            &mol,
            &scf,
            &ExtendedTdOptions {
                shells,
                ratio: 1.0 + 1e-12,
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("range"), "{error}");
    }
}
