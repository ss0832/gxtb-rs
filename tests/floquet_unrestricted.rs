// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Frozen Floquet response of unrestricted (open-shell) references.
//!
//! Gates: a closed-shell unrestricted water determinant reproduces the
//! restricted model; the weak-field fundamental of the OH radical tends to
//! an independently assembled spin-resolved sum-over-states polarizability
//! of the same frozen spin Fock operators; the single-tone multicolor solver
//! equals the monochromatic one; time translation rotates every harmonic.

use gxtb_rs::floquet::{
    FloquetOptions, FrozenFloquetModel, UnrestrictedFloquetModel,
    dynamics::FieldTone,
    multitone::PeriodicDriveOptions,
};
use gxtb_rs::response::perturbation::{AoBlocks, ElectricField, Perturbation, ResponseContext};
use gxtb_rs::{
    Atom, CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore,
    generalized_symmetric_eigen,
};

fn calculator() -> GxtbCalculator {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    GxtbCalculator::new(ParameterStore::from_path(root.join("data/parameters")).unwrap())
}

fn tight() -> GeneratedScfOptions {
    let mut scf = GeneratedScfOptions::default();
    scf.scf.electronic_kt = Some(0.);
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.density_tolerance = 1e-10;
    scf.scf.residual_tolerance = 1e-10;
    scf
}

fn drive(omega: f64, field: f64) -> FloquetOptions {
    FloquetOptions {
        omega,
        field,
        polarization: [1., 2., 3.],
        cutoff: 5,
        harmonic_order: 3,
        phase: 0.37,
        ramp_steps: 8,
    }
}

#[test]
fn closed_shell_unrestricted_water_reproduces_the_restricted_model() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mol =
        Molecule::from_xyz_file(root.join("data/water.xyz"), CoordinateUnit::Angstrom).unwrap();
    let calc = calculator();
    let restricted_scf = tight();
    let state = calc.generate_scf_state(&mol, restricted_scf.clone()).unwrap();
    let restricted = FrozenFloquetModel::from_state(&calc, &mol, &restricted_scf, &state)
        .unwrap()
        .solve(&drive(0.12, 0.005))
        .unwrap();
    let mut unrestricted_scf = tight();
    unrestricted_scf.force_unrestricted = true;
    let ustate = calc
        .generate_scf_state(&mol, unrestricted_scf.clone())
        .unwrap();
    assert!(ustate.unrestricted_scf.is_some());
    let spectrum = UnrestrictedFloquetModel::from_state(&calc, &mol, &unrestricted_scf, &ustate)
        .unwrap()
        .solve(&drive(0.12, 0.005))
        .unwrap();
    assert!(spectrum.converged());
    assert_eq!(spectrum.electron_count, restricted.electron_count);
    let mut error = 0f64;
    for k in 0..=3 {
        for axis in 0..3 {
            error = error
                .max((spectrum.harmonics_real[k][axis] - restricted.harmonics_real[k][axis]).abs())
                .max((spectrum.harmonics_imag[k][axis] - restricted.harmonics_imag[k][axis]).abs());
        }
    }
    let mut quasienergy = 0f64;
    for channel in [&spectrum.alpha, &spectrum.beta] {
        let channel = channel.as_ref().unwrap();
        assert_eq!(channel.electron_count, 4);
        for (a, b) in channel.quasienergies.iter().zip(&restricted.quasienergies) {
            quasienergy = quasienergy.max((a - b).abs());
        }
    }
    let population = (spectrum.virtual_population - restricted.virtual_population).abs();
    eprintln!(
        "closed-shell UHF vs RHF Floquet: harmonics {error:e}, quasienergies {quasienergy:e}, virtual population {population:e}"
    );
    assert!(error < 1e-9 && quasienergy < 1e-9 && population < 1e-10);
}

fn hydroxyl() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.31, -0.22, 1.79],
            },
        ],
        0,
        2,
    )
    .unwrap()
}

#[test]
fn hydroxyl_weak_field_fundamental_tends_to_the_spin_resolved_sum_over_states() {
    let calc = calculator();
    let mol = hydroxyl();
    let scf = tight();
    let state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
    let model = UnrestrictedFloquetModel::from_state(&calc, &mol, &scf, &state).unwrap();
    let omega = 0.07;
    let p = [1.0, 2.0, 3.0].map(|x: f64| x / 14f64.sqrt());
    // Independent spin-resolved SOS from the AO matrices of the state.
    let u = state.unrestricted_scf.as_ref().unwrap();
    let context = ResponseContext {
        calculator: &calc,
        molecule: &mol,
        options: &scf,
        state: &state,
        density: &state.scf.density,
    };
    let operators: Vec<_> = (0..3)
        .map(|axis| match ElectricField::new(axis).first_order(&context).unwrap().fock {
            AoBlocks::Molecular(m) => m,
            _ => unreachable!("molecular field operator"),
        })
        .collect();
    let mut alpha = [0.0; 3];
    for (fock, density) in [
        (&u.alpha_fock, &u.alpha_density),
        (&u.beta_fock, &u.beta_density),
    ] {
        let eig = generalized_symmetric_eigen(fock, &state.overlap).unwrap();
        let occ = density.trace_product(&state.overlap).unwrap().round() as usize;
        let c = &eig.vectors;
        let w: Vec<_> = operators
            .iter()
            .map(|op| c.transpose().mul(op).unwrap().mul(c).unwrap())
            .collect();
        for i in 0..occ {
            for a in occ..eig.values.len() {
                let gap = eig.values[a] - eig.values[i];
                let wp: f64 = (0..3).map(|k| p[k] * w[k][(i, a)]).sum();
                for (j, value) in alpha.iter_mut().enumerate() {
                    *value += 2.0 * w[j][(i, a)] * wp * gap / (gap * gap - omega * omega);
                }
            }
        }
    }
    let fundamental = |field: f64| {
        let mut opts = drive(omega, field);
        opts.phase = 0.0;
        let s = model.solve(&opts).unwrap();
        assert!(s.converged());
        s.harmonics_real[1].map(|x| 2.0 * x / field)
    };
    let coarse = fundamental(0.002);
    let fine = fundamental(0.001);
    let mut error = 0f64;
    for j in 0..3 {
        let extrapolated = (4.0 * fine[j] - coarse[j]) / 3.0;
        eprintln!(
            "OH alpha·p component {j}: Floquet {extrapolated:.10}, SOS {:.10}",
            alpha[j]
        );
        error = error.max((extrapolated - alpha[j]).abs());
    }
    assert!(error < 1e-7, "weak-field error {error:e}");
}

#[test]
fn hydroxyl_single_tone_multicolor_equals_monochrome_and_translates_in_time() {
    let calc = calculator();
    let mol = hydroxyl();
    let scf = tight();
    let state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
    let model = UnrestrictedFloquetModel::from_state(&calc, &mol, &scf, &state).unwrap();
    let mono = model.solve(&drive(0.11, 0.008)).unwrap();
    let periodic = model
        .solve_periodic(&PeriodicDriveOptions {
            fundamental: 0.11,
            tones: vec![FieldTone {
                omega: 0.11,
                amplitude: 0.008,
                polarization: [1., 2., 3.],
                phase: 0.37,
                envelope: gxtb_rs::floquet::dynamics::Envelope::Continuous,
            }],
            dc_field: [0.; 3],
            cutoff: 5,
            harmonic_order: 3,
            ramp_steps: 8,
        })
        .unwrap();
    let base = model
        .solve(&FloquetOptions {
            phase: 0.0,
            ..drive(0.11, 0.008)
        })
        .unwrap();
    let mut error = 0f64;
    let mut translation = 0f64;
    for k in 0..=3 {
        let (s, c) = (0.37 * k as f64).sin_cos();
        for axis in 0..3 {
            error = error
                .max((mono.harmonics_real[k][axis] - periodic.harmonics_real[k][axis]).abs())
                .max((mono.harmonics_imag[k][axis] - periodic.harmonics_imag[k][axis]).abs());
            let (x, y) = (base.harmonics_real[k][axis], base.harmonics_imag[k][axis]);
            translation = translation
                .max((mono.harmonics_real[k][axis] - (c * x - s * y)).abs())
                .max((mono.harmonics_imag[k][axis] - (s * x + c * y)).abs());
        }
    }
    eprintln!("OH multicolor vs monochrome {error:e}, time translation {translation:e}");
    assert!(error < 1e-12 && translation < 1e-12);
    assert_eq!(mono.electron_count, 7);
    assert!(mono.alpha.is_some() && mono.beta.is_some());
    assert_eq!(
        mono.alpha.as_ref().unwrap().electron_count - mono.beta.as_ref().unwrap().electron_count,
        1
    );
}
