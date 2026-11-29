// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
use super::*;
use crate::{Atom, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap())
}
fn molecule(atoms: &[(u8, [f64; 3])], mult: u8) -> Molecule {
    Molecule::with_charge_and_multiplicity(
        atoms
            .iter()
            .map(|&(atomic_number, position)| Atom {
                atomic_number,
                position,
            })
            .collect(),
        0,
        mult,
    )
    .unwrap()
}
fn shell(l: usize, a: f64, center: [f64; 3], ao_offset: usize) -> CoulombShell {
    CoulombShell {
        angular_momentum: l,
        center,
        exponents: vec![a],
        coefficients: vec![1.0],
        ao_offset,
    }
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a:e} vs {b:e}, tolerance {tol:e}");
}

#[test]
fn normalized_gaussian_coulomb_exchange_and_far_field() {
    let a: f64 = 0.63;
    let zero = [0.; 3];
    let mol = molecule(&[(2, zero)], 1);
    let shells = [
        shell(0, a, zero, 0),
        shell(1, a, zero, 1),
        shell(0, 1.0, [100.0, 0., 0.], 4),
    ];
    let ints = gaussians::Integrals::build(&mol, &shells, true).unwrap();
    let mut d = Matrix::zeros(1, 1);
    d[(0, 0)] = 1.0;
    let opposite = ints.fock(&d, &Matrix::zeros(1, 1)).unwrap();
    let same = ints.fock(&d, &d).unwrap();
    let ss = 2.0 * (a / std::f64::consts::PI).sqrt();
    close(opposite[(0, 0)] - ints.core[(0, 0)], ss, 1e-12);
    close(same[(0, 0)], ints.core[(0, 0)], 1e-12);
    // For the isotropic Gaussian pair, angular averages give
    // (p_i p_j | ss) = 5 delta_ij (ss|ss)/6 and (p_i s|s p_j) = delta_ij (ss|ss)/6.
    for i in 1..=3 {
        for j in 1..=3 {
            let expected = if i == j { ss / 6.0 } else { 0.0 };
            close(opposite[(i, j)] - ints.core[(i, j)], 5.0 * expected, 1e-12);
            close(opposite[(i, j)] - same[(i, j)], expected, 1e-12);
        }
    }
    close(same[(4, 4)] - 1.5, -0.01, 2e-13);
    close(opposite[(4, 4)] - 1.5, -0.01, 2e-13);
}

#[test]
fn hydrogen_variational_roots_and_baseline_threshold() {
    let mol = molecule(&[(1, [0.; 3])], 2);
    let calc = calculator();
    let scf = GeneratedScfOptions::default();
    let parent_energy = calc
        .calculate_with_generated_state(&mol, scf.clone())
        .unwrap()
        .0
        .energy
        .total();
    let solve = |shells| {
        ionic_virtual_orbitals(
            &calc,
            &mol,
            &scf,
            &IonicVirtualOptions {
                shells,
                largest_exponent: 4.0,
                ratio: 3.0,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let base = solve(0);
    let short = solve(4);
    let full = solve(9);
    assert_eq!(base.original_ao_count, base.coefficients.nrows());
    assert_eq!(full.parent_energy_hartree, parent_energy);
    assert_eq!(full.ionization_hartree, base.ionization_hartree);
    assert_eq!(full.attachment_spin, "alpha");
    assert_eq!(full.core_electrons, [0, 0]);
    for (&large, &small) in full
        .orbital_energies_hartree
        .iter()
        .zip(&short.orbital_energies_hartree)
    {
        assert!(large <= small + 2e-10);
    }
    for (j, &e) in full.orbital_energies_hartree[..5].iter().enumerate() {
        let exact = if j == 0 { -0.5 } else { -0.125 };
        assert!(e >= exact - 1e-10);
        close(e, exact, 0.003);
    }
    assert!(full.orthonormality_error < 1e-8);
    assert!(full.projected_residual_hartree < 1e-10);
    for (&e, &exc) in full
        .orbital_energies_hartree
        .iter()
        .zip(&full.excitation_energies_hartree)
    {
        close(exc, e + full.ionization_hartree, 1e-13);
    }
    eprintln!(
        "hydrogen roots {:?}, threshold {:.12} Eh; rank {}, metric error {:.3e}",
        &full.orbital_energies_hartree[..5],
        full.ionization_hartree,
        full.coefficients.ncols(),
        full.orthonormality_error
    );
}

#[test]
fn molecular_spin_attachment_translation_and_permutation() {
    let calc = calculator();
    let scf = GeneratedScfOptions::default();
    let opts = IonicVirtualOptions {
        shells: 1,
        ..Default::default()
    };
    let solve = |atoms: &[(u8, [f64; 3])], spin| {
        ionic_virtual_orbitals(&calc, &molecule(atoms, spin), &scf, &opts).unwrap()
    };
    let atoms = [(1, [0., 0., 0.]), (1, [0., 0., 1.4])];
    let a = solve(&atoms, 1);
    let b = solve(&[(1, [3., 0.3, -2.]), (1, [3., -1.1, -2.])], 1);
    let triplet = solve(&atoms, 3);
    assert_eq!(a.attachment_spin, "beta");
    assert_eq!(triplet.attachment_spin, "alpha");
    assert_eq!(a.core_electrons, [1, 0]);
    assert_eq!(triplet.coefficients.ncols() + 1, a.coefficients.ncols());
    assert!(triplet.core_overlap_error < 1e-9);
    assert!(triplet.orthonormality_error < 1e-9);
    close(a.ionization_hartree, b.ionization_hartree, 1e-8);
    for (&e, &f) in a
        .orbital_energies_hartree
        .iter()
        .zip(&b.orbital_energies_hartree)
    {
        close(e, f, 1e-8);
    }
    eprintln!(
        "H2 ionization {:.12} Eh, beta root {:.12} Eh; H2 triplet alpha root {:.12} Eh, occupied overlap {:.3e}",
        a.ionization_hartree,
        a.orbital_energies_hartree[0],
        triplet.orbital_energies_hartree[0],
        triplet.core_overlap_error
    );
}

#[test]
fn atomic_frozen_core_and_lithium_attachment() {
    for (z, limit) in [(2, -2.861680), (3, -7.236415)] {
        let (_, coarse) = core::atomic_core(z, -3, 4).unwrap();
        let (_, energy) = core::atomic_core(z, -4, 6).unwrap();
        assert!(
            energy < coarse && energy > limit - 1e-6,
            "{z} {energy} {coarse}"
        );
        close(energy, limit, 3e-4);
        eprintln!("Z={z} frozen-core energy {energy:.12} Eh (coarse {coarse:.12})");
    }
    let atom = molecule(&[(3, [0.; 3])], 2);
    let result = ionic_virtual_orbitals(
        &calculator(),
        &atom,
        &GeneratedScfOptions::default(),
        &IonicVirtualOptions {
            shells: 4,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(result.frozen_core_orbitals, 1);
    assert_eq!(result.core_electrons, [1, 1]);
    assert_eq!(result.attachment_spin, "alpha");
    assert!(result.core_overlap_error < 1e-9);
    assert!(
        result
            .orbital_energies_hartree
            .iter()
            .filter(|e| **e < 0.0)
            .count()
            >= 4
    );
    eprintln!(
        "Li ionization {:.12} Eh; lowest attachment {:.12} Eh; core overlap {:.3e}",
        result.ionization_hartree, result.orbital_energies_hartree[0], result.core_overlap_error
    );
}

#[test]
fn lithium_hydride_valence_core_and_atom_permutation() {
    let calculator = calculator();
    let scf = GeneratedScfOptions::default();
    let options = IonicVirtualOptions {
        shells: 1,
        max_l: 0,
        ..Default::default()
    };
    let solve = |atoms: &[(u8, [f64; 3])]| {
        ionic_virtual_orbitals(&calculator, &molecule(atoms, 1), &scf, &options).unwrap()
    };
    let a = solve(&[(3, [0., 0., 0.]), (1, [0., 0., 3.])]);
    let b = solve(&[(1, [5., 0.2, 1.3]), (3, [2., 0.2, 1.3])]);
    assert_eq!(a.frozen_core_orbitals, 1);
    assert_eq!(a.core_electrons, [2, 1]);
    assert_eq!(a.attachment_spin, "beta");
    assert!(a.core_overlap_error < 1e-9);
    assert!(a.orthonormality_error < 1e-9);
    close(a.ionization_hartree, b.ionization_hartree, 2e-8);
    for (&e, &f) in a
        .orbital_energies_hartree
        .iter()
        .zip(&b.orbital_energies_hartree)
    {
        close(e, f, 2e-8);
    }
    eprintln!(
        "LiH threshold {:.12} Eh; lowest {:.12} Eh; occupied overlap {:.3e}",
        a.ionization_hartree, a.orbital_energies_hartree[0], a.core_overlap_error
    );
}

#[test]
fn implicit_cores_and_unphysical_states_are_diagnosed() {
    let calc = calculator();
    let scf = GeneratedScfOptions::default();
    let o = IonicVirtualOptions::default();
    let sodium = ionic_virtual_orbitals(&calc, &molecule(&[(11, [0.; 3])], 2), &scf, &o).unwrap();
    assert_eq!(sodium.core_electrons, [5, 5]);
    assert_eq!(sodium.frozen_core_orbitals, 0);
    assert!(sodium.orbital_energies_hartree[0] < 0.);
    assert!(
        ionic_virtual_orbitals(&calc, &molecule(&[(1, [0.; 3])], 1), &scf, &o)
            .unwrap_err()
            .to_string()
            .contains("incompatible")
    );
    let mut smeared = scf;
    smeared.scf.electronic_kt = Some(1e-5);
    assert!(
        ionic_virtual_orbitals(&calc, &molecule(&[(1, [0.; 3])], 2), &smeared, &o)
            .unwrap_err()
            .to_string()
            .contains("temperature")
    );
}
