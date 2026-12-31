// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Public London ECD against the ordinary excitation solver, parity and
//! translations.

use gxtb_rs::magnetic::{GiaoEcdSpectrum, td_ecd_giao_with_options};
use gxtb_rs::response::{TdSpin, excitations};
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::{
    Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore, TdMethod, TdOptions,
};

fn peroxide(translation: [f64; 3], reflect_y: bool) -> Molecule {
    let atoms = [
        (8, [0.0, 0.0, 1.393_673]),
        (8, [0.0, 0.0, -1.393_673]),
        (1, [1.767_968, 0.0, 1.705_407]),
        (1, [0.0, 1.767_968, -1.705_407]),
    ]
    .map(|(atomic_number, mut position)| {
        if reflect_y {
            position[1] = -position[1];
        }
        for (coord, shift) in position.iter_mut().zip(translation) {
            *coord += shift;
        }
        Atom {
            atomic_number,
            position,
        }
    });
    Molecule::new(atoms.into(), 0).unwrap()
}

#[test]
fn london_ecd_matches_the_excitation_solver_and_parity() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut scf = GeneratedScfOptions::default();
    scf.scf.energy_tolerance = 1e-13;
    scf.scf.density_tolerance = 1e-11;
    scf.scf.residual_tolerance = 1e-11;
    let td = TdOptions {
        n_states: 4,
        method: TdMethod::Rpa,
        tolerance: 1e-11,
        ..Default::default()
    };
    let calculate = |shift, mirror| {
        let result =
            td_ecd_giao_with_options(&calculator, &peroxide(shift, mirror), &scf, &td).unwrap();
        assert!(result.converged && result.max_residual < td.tolerance);
        assert_eq!(result.excitation_space_dim, 21);
        assert_eq!(result.states.len(), 4);
        result
    };
    let base = calculate([0.0; 3], false);
    // Poles and dipole strengths of the excitation solver, which builds the
    // whole exchange from its real stage and knows no magnetic field.
    let whole = TdOptions {
        include_antisym_exchange: true,
        ..td.clone()
    };
    let ordinary = excitations(&calculator, &peroxide([0.0; 3], false), &scf, &whole).unwrap();
    // Rotatory strengths of this solver, in atomic units. The unit tests of
    // `magnetic::ecd::london_rpa` compare its magnetic vertex and kernel with
    // differences of the complex Fock matrix.
    let rotatory = [
        1.724_597_121_034_652_2e-4,
        -1.246_544_310_159_726_7e-4,
        -5.762_413_604_856_719e-5,
        -1.560_079_685_732_666_5e-4,
    ];
    let mut oracle_errors = [0.0_f64; 3];
    assert_eq!(ordinary.states.len(), base.states.len());
    for ((state, reference), rotatory) in base.states.iter().zip(&ordinary.states).zip(rotatory) {
        for (index, (computed, target)) in [
            (state.omega, reference.omega),
            (state.oscillator_strength, reference.oscillator_strength),
            (state.rotatory_length_giao, rotatory),
        ]
        .into_iter()
        .enumerate()
        {
            oracle_errors[index] = oracle_errors[index].max((computed - target).abs());
        }
        let product: f64 = state
            .electric_dipole
            .into_iter()
            .zip(state.magnetic_vertex)
            .map(|(electric, magnetic)| electric * magnetic)
            .sum();
        assert!((product - state.rotatory_length_giao).abs() < 1e-15);
    }
    println!("H2O2 absolute pole/f/R errors {oracle_errors:?}");
    assert!(oracle_errors[0] < 1e-9 && oracle_errors[1] < 1e-9 && oracle_errors[2] < 1e-10);
    let parity = |other: GiaoEcdSpectrum, expected_sign| {
        let mut error = 0.0_f64;
        for (original, transformed) in base.states.iter().zip(&other.states) {
            assert!((original.omega - transformed.omega).abs() < 1e-10);
            assert!((original.oscillator_strength - transformed.oscillator_strength).abs() < 1e-9);
            let expected: f64 = expected_sign * original.rotatory_length_giao;
            error = error.max((expected - transformed.rotatory_length_giao).abs() / expected.abs());
        }
        println!("London ECD relative scalar parity defect {error:.6e}");
        assert!(error < 1e-8);
    };
    parity(calculate([0.37, -1.21, 0.83], false), 1.0);
    parity(calculate([1.30, 0.27, -0.42], false), 1.0);
    parity(calculate([0.0; 3], true), -1.0);
}

fn tight() -> GeneratedScfOptions {
    let mut scf = GeneratedScfOptions::default();
    scf.scf.energy_tolerance = 1e-13;
    scf.scf.density_tolerance = 1e-11;
    scf.scf.residual_tolerance = 1e-11;
    scf
}

fn environments() -> Vec<(&'static str, GeneratedScfOptions)> {
    let mut field = tight();
    field.electric_field = Some([0.006, 0.0, 0.005]);
    let mut solvent = tight();
    solvent.solvation =
        Some(SolvationRequest::from_solvent_name("data/parameters", "water").unwrap());
    vec![("gas", tight()), ("field", field), ("solvent", solvent)]
}

/// The Tamm-Dancoff roots are those of the ordinary excited-state solver, and
/// their rotatory strengths do not depend on where the molecule stands.
#[test]
fn tamm_dancoff_roots_and_gauge_covariance_in_every_environment() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    for (name, scf) in environments() {
        for spin in [TdSpin::Singlet, TdSpin::Triplet] {
            let td = TdOptions {
                n_states: 5,
                method: TdMethod::Tda,
                spin,
                tolerance: 1e-10,
                ..Default::default()
            };
            let at = |shift, mirror| {
                td_ecd_giao_with_options(&calculator, &peroxide(shift, mirror), &scf, &td).unwrap()
            };
            let base = at([0.0; 3], false);
            assert!(base.converged);
            assert_eq!(base.method, TdMethod::Tda);
            let direct = excitations(&calculator, &peroxide([0.0; 3], false), &scf, &td).unwrap();
            for (state, root) in base.states.iter().zip(&direct.states) {
                assert!(
                    (state.omega - root.omega).abs() < 1e-8,
                    "{name}: {} {}",
                    state.omega,
                    root.omega
                );
                assert!((state.oscillator_strength - root.oscillator_strength).abs() < 1e-7);
            }
            let scale = base
                .states
                .iter()
                .fold(0.0_f64, |m, s| m.max(s.rotatory_length_giao.abs()));
            if spin == TdSpin::Triplet {
                assert_eq!(scale, 0.0);
                assert!(base.warnings.iter().any(|w| w.contains("spin-selection")));
                continue;
            }
            assert!(scale > 1e-6);
            let defect = |other: GiaoEcdSpectrum, sign: f64| {
                base.states
                    .iter()
                    .zip(&other.states)
                    .fold(0.0_f64, |m, (a, b)| {
                        m.max((sign * a.rotatory_length_giao - b.rotatory_length_giao).abs())
                    })
                    / scale
            };
            let moved = defect(at([1.30, 0.27, -0.42], false), 1.0);
            // The field above lies in the mirror plane.
            let mirrored = defect(at([0.0; 3], true), -1.0);
            println!(
                "{name} TDA: max |R| {scale:.6e}, translation {moved:.2e}, mirror {mirrored:.2e}"
            );
            assert!(moved < 1e-8 && mirrored < 1e-8);
        }
    }
}

/// At a temperature with no thermal population the ensemble equations are the
/// cold ones; at a high one they stay covariant and odd under reflection.
#[test]
fn finite_temperature_ensemble() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    for method in [TdMethod::Rpa, TdMethod::Tda] {
        let td = TdOptions {
            n_states: 4,
            method,
            tolerance: 1e-10,
            ..Default::default()
        };
        let at = |kt: f64, shift, mirror| {
            let mut scf = tight();
            scf.scf.electronic_kt = Some(kt);
            td_ecd_giao_with_options(&calculator, &peroxide(shift, mirror), &scf, &td).unwrap()
        };
        let cold = td_ecd_giao_with_options(&calculator, &peroxide([0.0; 3], false), &tight(), &td)
            .unwrap();
        let cool = at(0.002, [0.0; 3], false);
        for (a, b) in cold.states.iter().zip(&cool.states) {
            assert!((a.omega - b.omega).abs() < 1e-8);
            assert!((a.rotatory_length_giao - b.rotatory_length_giao).abs() < 1e-11);
        }
        let hot = at(0.04, [0.0; 3], false);
        assert!(hot.excitation_space_dim > cold.excitation_space_dim);
        let scale = hot
            .states
            .iter()
            .fold(0.0_f64, |m, s| m.max(s.rotatory_length_giao.abs()));
        assert!(scale > 1e-7);
        for (other, sign) in [
            (at(0.04, [1.30, 0.27, -0.42], false), 1.0),
            (at(0.04, [0.0; 3], true), -1.0),
        ] {
            for (a, b) in hot.states.iter().zip(&other.states) {
                let defect = (sign * a.rotatory_length_giao - b.rotatory_length_giao).abs();
                assert!(defect < 1e-7 * scale, "{defect:e} of {scale:e}");
            }
        }
        println!(
            "{method:?}: hot dimension {}, max |R| {scale:.6e}",
            hot.excitation_space_dim
        );
    }
}
