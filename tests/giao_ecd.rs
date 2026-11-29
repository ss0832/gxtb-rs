// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Public London ECD against an independently differentiated complex Fock.

use gxtb_rs::magnetic::{GiaoEcdSpectrum, td_ecd_giao_with_options};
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
fn london_ecd_matches_complex_fock_oracle_and_parity() {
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
    // Richardson complex magnetic Fock differences at B=0.02,0.04 Gaussian
    // au and density perturbations 0.0001,0.0002, then direct NumPy 2n block
    // diagonalization. The three columns are omega (Eh), f, and R (au).
    let expected = [
        [0.238_798_321_696_416_54, 0.003_231_744_868_788_325, 1.741_545_419_273_806e-4],
        [0.240_391_395_497_532_7, 0.000_325_642_395_361_674, -1.239_771_239_639_876e-4],
        [0.381_329_888_659_352_9, 0.074_892_744_969_125_75, -5.787_685_166_153_029e-5],
        [0.386_811_333_386_438_7, 0.000_317_924_437_525_179, -1.642_070_192_155_763e-4],
    ];
    let mut oracle_errors = [0.0_f64; 3];
    for (state, reference) in base.states.iter().zip(expected) {
        for (index, (computed, target)) in [
            state.omega,
            state.oscillator_strength,
            state.rotatory_length_giao,
        ]
        .into_iter()
        .zip(reference)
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
    println!("H2O2 complex-Fock oracle absolute pole/f/R errors {oracle_errors:?}");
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
