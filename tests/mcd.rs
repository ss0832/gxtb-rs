// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::magnetic::faraday_terms_with_options;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, GxtbError, TdOptions, TdSpin};

fn carbon_monoxide(charge: i32, multiplicity: u8) -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, -1.066],
            },
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 1.066],
            },
        ],
        charge,
        multiplicity,
    )
    .expect("CO in bohr")
}

#[test]
fn public_mcd_reports_complete_bands_and_signed_coefficients() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    let td = TdOptions {
        n_states: 6,
        ..Default::default()
    };
    let result = faraday_terms_with_options(&calculator, &carbon_monoxide(0, 1), &options, &td)
        .expect("singlet TDA Faraday coefficients");
    assert!(result.converged, "{:?}", result.warnings);
    let degeneracy: Vec<_> = result.states.iter().map(|band| band.degeneracy).collect();
    assert_eq!(degeneracy, [2, 1, 2, 2]);
    let lowest = &result.states[0];
    assert!((lowest.omega - 0.4007684686792).abs() < 1e-8);
    assert!((lowest.faraday_a.unwrap() + 7.67211038e-4).abs() < 1e-10);
    assert!(result.states[1].faraday_a.is_none());
    assert!(result.states.iter().all(|band| band.faraday_c == 0.0));
    // B of the upper bright Π band from the four-step complex finite-field oracle.
    assert!((result.states[3].faraday_b + 0.029962644854).abs() < 1e-8);
}

#[test]
fn public_mcd_distinguishes_an_invalid_request_and_missing_reference_models() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let options = GeneratedScfOptions::default();
    let valid = TdOptions::default();
    let call = |molecule, td| faraday_terms_with_options(&calculator, &molecule, &options, &td);
    let triplet = TdOptions {
        spin: TdSpin::Triplet,
        ..valid.clone()
    };
    assert!(matches!(
        call(carbon_monoxide(0, 1), triplet),
        Err(GxtbError::NotImplemented { .. })
    ));
    let empty = TdOptions {
        n_states: 0,
        ..valid
    };
    assert!(matches!(
        call(carbon_monoxide(0, 1), empty),
        Err(GxtbError::InvalidInput(_))
    ));
}
