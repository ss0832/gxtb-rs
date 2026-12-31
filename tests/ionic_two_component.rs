// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular two-component frozen ionic-core attachment levels.
//!
//! The single-atom gate compares the full spinor matrix, built from displaced
//! semilocal spin–orbit integrals in the molecular AO space, with the separate
//! atomic route that diagonalizes each (l, j) radial channel with the analytic
//! one-centre integral and the L·S eigenvalue. The two routes share only the
//! scalar attachment space. The molecular gate checks rotational covariance
//! of every level and every Cartesian line-strength tensor of RaF.

use gxtb_rs::{
    Atom, GxtbCalculator, Molecule, ParameterStore,
    integrals::GeneratedScfOptions,
    virtual_orbitals::{
        IonicVirtualOptions, TwoComponentExcitations, ionic_spin_orbit_excitations,
        ionic_two_component_excitations,
    },
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap())
}

fn scf() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.mixer = Some(gxtb_rs::accel::MixerKind::AdiisCdiis);
    options
}

fn options(layers: usize) -> IonicVirtualOptions {
    IonicVirtualOptions {
        shells: layers,
        largest_exponent: 0.75,
        ratio: 2.5,
        ..Default::default()
    }
}

#[test]
fn single_atom_spinor_levels_match_the_atomic_j_channel_route() {
    let calc = calculator();
    for (z, charge) in [(87u8, 0), (88, 1), (103, 16)] {
        let position = [0.7, -1.3, 2.1];
        let mol = Molecule::with_charge_and_multiplicity(
            vec![Atom {
                atomic_number: z,
                position,
            }],
            charge,
            2,
        )
        .unwrap();
        let opts = options(3);
        let atomic = ionic_spin_orbit_excitations(&calc, &mol, &scf(), &opts, 6).unwrap();
        let spinor = ionic_two_component_excitations(&calc, &mol, &scf(), &opts, 6).unwrap();
        assert_eq!(spinor.spin_orbit_atoms, vec![0]);
        assert_eq!(
            spinor.levels[0].degeneracy,
            atomic.initial_twice_total_angular_momentum + 1
        );
        let mut errors = [0f64; 4];
        errors[0] =
            (spinor.levels[0].energy_hartree - atomic.initial_orbital_energy_hartree).abs();
        assert_eq!(spinor.lines.len(), atomic.lines.len());
        for (line, reference) in spinor.lines.iter().zip(&atomic.lines) {
            let level = &spinor.levels[line.final_level];
            assert_eq!(level.degeneracy, reference.multiplicity, "Z={z}");
            errors[1] =
                errors[1].max((level.energy_hartree - reference.final_orbital_energy_hartree).abs());
            errors[2] = errors[2]
                .max((line.oscillator_strength - reference.oscillator_strength).abs());
            for (a, b) in line
                .line_strength_e2_bohr2
                .iter()
                .flatten()
                .zip(reference.line_strength_e2_bohr2.iter().flatten())
            {
                errors[3] = errors[3].max((a - b).abs());
            }
        }
        eprintln!(
            "Z={z}: max |Δ| initial {:.2e} Eh, final {:.2e} Eh, f {:.2e}, S {:.2e} (e a0)^2; spread {:.2e}, residual {:.2e}",
            errors[0],
            errors[1],
            errors[2],
            errors[3],
            spinor.max_level_spread_hartree,
            spinor.max_eigen_residual_hartree
        );
        assert!(errors[0] < 1e-9 && errors[1] < 1e-9, "Z={z} {errors:?}");
        assert!(errors[2] < 1e-8 && errors[3] < 1e-8, "Z={z} {errors:?}");
    }
}

fn radium_fluoride(rotation: [[f64; 3]; 3]) -> Molecule {
    let apply = |p: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| (0..3).map(|j| rotation[i][j] * p[j]).sum())
    };
    let origin = [0.4, -0.3, 0.2];
    let at = |p: [f64; 3]| -> [f64; 3] {
        let q = apply(p);
        std::array::from_fn(|i| q[i] + origin[i])
    };
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 88,
                position: at([0.0, 0.0, 0.0]),
            },
            Atom {
                atomic_number: 9,
                position: at([0.0, 0.0, 4.23]),
            },
        ],
        0,
        2,
    )
    .unwrap()
}

fn rotation() -> [[f64; 3]; 3] {
    // Rodrigues rotation about (1, 2, 2)/3 by 0.83 rad.
    let axis = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
    let (s, c) = 0.83f64.sin_cos();
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let cross = match (i, j) {
                (0, 1) => -axis[2],
                (0, 2) => axis[1],
                (1, 0) => axis[2],
                (1, 2) => -axis[0],
                (2, 0) => -axis[1],
                (2, 1) => axis[0],
                _ => 0.0,
            };
            c * f64::from(i == j) + s * cross + (1.0 - c) * axis[i] * axis[j]
        })
    })
}

fn summary(label: &str, s: &TwoComponentExcitations) {
    eprintln!("{label}: initial {:.10} Eh", s.levels[0].energy_hartree);
    for line in &s.lines {
        let level = &s.levels[line.final_level];
        eprintln!(
            "  level {} g={} E={:.10} Eh gap={:.10} Eh ({:.1} cm-1) f={:.6} scalar root {} ({:.3})",
            line.final_level,
            level.degeneracy,
            level.energy_hartree,
            line.excitation_energy_hartree,
            line.excitation_energy_hartree * 219_474.631_363_2,
            line.oscillator_strength,
            level.dominant_scalar_root,
            level.dominant_scalar_weight
        );
    }
}

#[test]
fn radium_fluoride_levels_are_invariant_and_line_tensors_rotate() {
    let calc = calculator();
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let r = rotation();
    let reference =
        ionic_two_component_excitations(&calc, &radium_fluoride(identity), &scf(), &options(3), 6)
            .unwrap();
    let rotated =
        ionic_two_component_excitations(&calc, &radium_fluoride(r), &scf(), &options(3), 6)
            .unwrap();
    summary("RaF along z", &reference);
    assert_eq!(reference.levels.len(), rotated.levels.len());
    let mut energy_error = 0f64;
    for (a, b) in reference.levels.iter().zip(&rotated.levels) {
        assert_eq!(a.degeneracy, b.degeneracy);
        energy_error = energy_error.max((a.energy_hartree - b.energy_hartree).abs());
    }
    let mut tensor_error = 0f64;
    for (a, b) in reference.lines.iter().zip(&rotated.lines) {
        // S' = R S Rᵀ.
        for i in 0..3 {
            for j in 0..3 {
                let expected: f64 = (0..3)
                    .flat_map(|k| (0..3).map(move |l| (k, l)))
                    .map(|(k, l)| r[i][k] * a.line_strength_e2_bohr2[k][l] * r[j][l])
                    .sum();
                tensor_error = tensor_error.max((b.line_strength_e2_bohr2[i][j] - expected).abs());
            }
        }
    }
    eprintln!("rotation: level error {energy_error:e}, tensor error {tensor_error:e}");
    assert!(energy_error < 1e-8);
    assert!(tensor_error < 1e-8);
    // Axial symmetry: every level is a Kramers pair (Ω and −Ω), and the
    // first excited Π parentage splits into Ω = 1/2 and 3/2 pairs.
    assert!(reference.levels.iter().all(|l| l.degeneracy == 2));
    assert!(reference.max_eigen_residual_hartree < 1e-10);
}
