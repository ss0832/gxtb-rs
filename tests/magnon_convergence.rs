// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::molecule::CoordinateUnit;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::spin::magnon::{MagnonOptions, magnon_susceptibility_with_limits};
use gxtb_rs::spin::noncollinear::MagnonPerturbation;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

#[test]
fn methyl_magnon_distinguishes_reference_and_response_convergence() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let geometry = Molecule::from_xyz_str(
        "4\nmethyl doublet, angstrom\nC 0 0 0\nH 1.079 0 0\nH -0.5395 0.93444 0\nH -0.5395 -0.93444 0\n",
        CoordinateUnit::Angstrom,
    ).unwrap();
    let methyl = Molecule::with_charge_and_multiplicity(geometry.atoms().to_vec(), 0, 2).unwrap();
    let original = calculator
        .generate_scf_state(&methyl, GeneratedScfOptions::default())
        .unwrap();
    let options = MagnonOptions {
        zeeman_gap: 0.1,
        ..MagnonOptions::default()
    };
    for (reference_limit, response_limit, reference_ok, response_ok) in [
        (None, None, true, true),
        (Some(1), None, false, true),
        (None, Some(1), true, false),
        (Some(1), Some(1), false, false),
    ] {
        let mut state = original.clone();
        let result = magnon_susceptibility_with_limits(
            &mut state,
            MagnonPerturbation { q: [0.0; 3] },
            &options,
            reference_limit,
            response_limit,
        )
        .unwrap();
        println!(
            "methyl reference {:?}, response {:?}: reference residual {:.9e}, response residual {:.9e}",
            reference_limit, response_limit, result.reference_residual, result.solver_residual
        );
        assert_eq!(
            (result.reference_converged, result.response_converged),
            (reference_ok, response_ok)
        );
        assert_eq!(result.converged, reference_ok && response_ok);
        assert_eq!(
            result
                .warnings
                .iter()
                .any(|line| line.contains("reference polish")),
            !reference_ok
        );
        assert_eq!(
            result
                .warnings
                .iter()
                .any(|line| line.contains("transverse response CG")),
            !response_ok
        );
        if !reference_ok {
            assert_eq!(result.reference_cycles, 1);
        }
        if response_ok {
            assert!(result.max_abs() > 1.0e-3);
        }
        match (reference_ok, response_ok, result.provenance) {
            (true, true, Provenance::Analytic) => {}
            (
                false,
                true,
                Provenance::Unconverged {
                    residual,
                    iterations,
                },
            ) => {
                assert_eq!(
                    (residual, iterations),
                    (result.reference_residual, result.reference_cycles)
                );
            }
            (
                _,
                false,
                Provenance::Unconverged {
                    residual,
                    iterations,
                },
            ) => {
                assert_eq!(
                    (residual, iterations),
                    (result.solver_residual, result.iterations)
                );
            }
            (_, _, other) => panic!("unexpected provenance {other:?}"),
        }
    }
}

#[test]
fn magnon_checks_individual_occupations_in_the_ao_metric() {
    use gxtb_rs::GxtbError;
    use gxtb_rs::spin::magnon::MagnonOperator;

    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule =
        Molecule::from_xyz_str("2\nH2 (bohr)\nH 0 0 0\nH 0 0 2\n", CoordinateUnit::Bohr).unwrap();
    for (kt, fractional) in [(0.0, false), (1.0e-5, false), (0.2, true)] {
        let mut options = GeneratedScfOptions::default();
        options.scf.electronic_kt = Some(kt);
        let mut state = calculator.generate_scf_state(&molecule, options).unwrap();
        assert!(state.scf.converged);
        let density = state.electronic_state.density.as_ref().unwrap().scaled(0.5);
        let overlap = state.electronic_state.overlap.as_ref().unwrap();
        let ps = density.mul(overlap).unwrap();
        let mut defect = ps.mul(&ps).unwrap();
        defect.add_scaled_assign(&ps, -1.0).unwrap();
        assert!((density.trace_product(overlap).unwrap() - 1.0).abs() < 1.0e-12);
        assert_eq!(defect.max_abs() > 0.1, fractional);
        let result = MagnonOperator::from_state(&mut state);
        if fractional {
            let Err(GxtbError::NotImplemented { feature, .. }) = result else {
                panic!("fractional occupations reached a spin-flip response");
            };
            assert!(feature.contains("fractional alpha spin occupation"));
        } else {
            assert!(result.unwrap().reference_converged);
        }
        println!(
            "H2 kT {kt:.4e} Eh: occupation-projector defect {:.12e}",
            defect.max_abs()
        );
    }

    let cold = calculator
        .generate_scf_state(&molecule, GeneratedScfOptions::default())
        .unwrap();
    let overlap = cold.electronic_state.overlap.as_ref().unwrap();
    let fock = cold.electronic_state.fock.as_ref().unwrap();
    let orbitals = gxtb_rs::scf::generalized_symmetric_eigen(fock, overlap)
        .unwrap()
        .vectors;
    for (fraction, accepted) in [(5.0e-10, true), (2.0e-9, false)] {
        let mut state = cold.clone();
        let nao = overlap.nrows();
        let mut density = gxtb_rs::matrix::Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                density[(i, j)] = 2.0
                    * ((1.0 - fraction) * orbitals[(i, 0)] * orbitals[(j, 0)]
                        + fraction * orbitals[(i, 1)] * orbitals[(j, 1)]);
            }
        }
        state.electronic_state.density = Some(density);
        assert_eq!(
            MagnonOperator::from_state(&mut state).is_ok(),
            accepted,
            "f={fraction}"
        );
    }
}
