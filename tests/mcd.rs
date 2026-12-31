// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::magnetic::faraday_terms_with_options;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::excitations;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, GxtbError, TdMethod, TdOptions, TdSpin};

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
    assert!((result.states[3].faraday_b + 0.029625534454).abs() < 1e-8);
}

#[test]
fn public_mcd_reports_triplet_zeros_and_invalid_requests() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let options = GeneratedScfOptions::default();
    let valid = TdOptions::default();
    let call = |molecule, td| faraday_terms_with_options(&calculator, &molecule, &options, &td);
    for method in [TdMethod::Tda, TdMethod::Rpa] {
        let triplet = TdOptions {
            spin: TdSpin::Triplet,
            method,
            ..valid.clone()
        };
        let result = call(carbon_monoxide(0, 1), triplet.clone()).unwrap();
        assert!(result.converged);
        assert!(result.warnings[0].contains("spin-selection"));
        for band in &result.states {
            assert_eq!([band.faraday_b, band.faraday_c], [0.0; 2]);
            assert_eq!(band.faraday_a, (band.degeneracy > 1).then_some(0.0));
        }
        if method == TdMethod::Tda {
            let roots = excitations(&calculator, &carbon_monoxide(0, 1), &options, &triplet)
                .unwrap()
                .states;
            let mut root = roots.iter();
            for band in &result.states {
                for _ in 0..band.degeneracy {
                    if let Some(state) = root.next() {
                        assert!((state.omega - band.omega).abs() < 1e-7);
                    }
                }
            }
        }
        // Spin selection belongs to closed-shell references.
        assert!(matches!(
            call(carbon_monoxide(1, 2), triplet),
            Err(GxtbError::InvalidInput(_))
        ));
    }
    let empty = TdOptions {
        n_states: 0,
        ..valid
    };
    assert!(matches!(
        call(carbon_monoxide(0, 1), empty),
        Err(GxtbError::InvalidInput(_))
    ));
}
