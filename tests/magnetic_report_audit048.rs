// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Check the shipped magnetic kernel against its finite-field Hamiltonian.
//! Fixed coordinates come from MOLECULES in tools/scripts/validate_properties.py.
use gxtb_rs::magnetic::giao::{MagneticModel, SPEED_OF_LIGHT_AU, pair_midpoint_second_moments};
use gxtb_rs::magnetic::susceptibility::{
    ExchangeAntisym, MagnetizabilityReference, finite_field_susceptibility_oracle, magnetizability,
    magnetizability_with_config,
};
use gxtb_rs::magnetic::{
    LondonPhase, MagneticFieldRequest, magnetic_field_gradient, magnetic_field_scf,
    magnetic_field_unrestricted_gradient,
};
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

#[test]
fn five_molecular_magnetizabilities_match_their_finite_field_hamiltonian() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    for name in ["h2o", "ch4", "n2", "co", "hf"] {
        let molecule = Molecule::from_xyz_file(
            format!("tests/fixtures/magnetic048/{name}.xyz"),
            gxtb_rs::molecule::CoordinateUnit::Angstrom,
        )
        .unwrap();
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-13;
        options.scf.density_tolerance = 1.0e-11;
        let state = calculator
            .generate_scf_state(&molecule, options.clone())
            .unwrap();
        assert!(state.scf.converged && state.scc_converged);
        let model = MagneticModel::LondonPhasePlusTmag;
        let analytic =
            magnetizability(&state, &options, model, ExchangeAntisym::production()).unwrap();
        let finite = finite_field_susceptibility_oracle(&state, &options, model, 0.02).unwrap();
        assert!(analytic.converged);
        let mut scale = 0.0_f64;
        let mut error = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                scale = scale.max(analytic.chi[i][j].abs());
                error = error.max((analytic.chi[i][j] - finite.chi[i][j]).abs());
            }
        }
        eprintln!(
            "{name}: magnetic scale={scale:e}, finite-field relative error={:e}, raw symmetry={:e}",
            error / scale,
            analytic.symmetry_residual()
        );
        assert!(
            error <= 1.0e-4 * scale,
            "{name} magnetic finite-field mismatch"
        );
    }
}

#[test]
fn restricted_magnetizability_honors_the_requested_iteration_cap() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule = Molecule::from_xyz_file(
        "tests/fixtures/magnetic048/h2o.xyz",
        gxtb_rs::molecule::CoordinateUnit::Angstrom,
    )
    .unwrap();
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1e-13;
    options.scf.density_tolerance = 1e-11;
    options.scf.residual_tolerance = 1e-11;
    let state = calculator
        .generate_scf_state(&molecule, options.clone())
        .unwrap();
    assert!(state.scf.converged && state.scc_converged);
    let converged_config = ResponseSolverConfig {
        tolerance: 1e-12,
        accept_residual: 1e-12,
        ..Default::default()
    };
    let capped_config = ResponseSolverConfig {
        max_iterations: 1,
        ..converged_config
    };
    let solve = |config| {
        magnetizability_with_config(
            &state,
            &options,
            MagneticModel::LondonPhasePlusTmag,
            ExchangeAntisym::production(),
            config,
        )
        .unwrap()
    };
    let (capped, converged) = (solve(&capped_config), solve(&converged_config));
    println!(
        "RHF water magnetizability: capped residual {:.9e}, ordinary residual {:.9e}",
        capped.max_residual, converged.max_residual,
    );
    assert_eq!(capped.reference, MagnetizabilityReference::Restricted);
    assert!(!capped.converged && capped.max_residual > capped_config.accept_residual);
    assert!(
        capped
            .warnings
            .iter()
            .any(|warning| warning.starts_with("WARNING [cpscf]"))
    );
    assert!(matches!(
        capped.provenance,
        Provenance::Unconverged { iterations: 1, .. }
    ));
    assert!(converged.converged && converged.max_residual <= converged_config.tolerance);
    converged
        .provenance
        .require_analytic("water magnetizability")
        .unwrap();
    let difference = capped
        .chi
        .into_iter()
        .flatten()
        .zip(converged.chi.into_iter().flatten())
        .map(|(partial, full)| (partial - full).abs())
        .fold(0.0, f64::max);
    println!("RHF water magnetizability: maximum tensor difference {difference:.9e}");
    assert!(difference > 1e-9);
}

#[test]
fn magnetic_gradient_checks_the_temperature_used_by_the_complex_scf() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let field = [0.24, -0.08, 0.3];
    for (charge, multiplicity) in [(0, 1), (1, 2)] {
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.13, -0.22, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.47, 0.03, 0.2],
                },
            ],
            charge,
            multiplicity,
        )
        .unwrap();
        let mut options = GeneratedScfOptions::default();
        let reference = calculator
            .generate_scf_state(&molecule, options.clone())
            .unwrap();
        let mut request = MagneticFieldRequest::new(field);
        request.options.scf.electronic_kt = 0.4;
        request.options.include_zero_field_reference = false;
        let raw = magnetic_field_scf(&reference, &options, field, &request.options).unwrap();
        assert!(raw.converged && raw.energy().is_finite());
        let metric = LondonPhase::new(&reference.scc_potential, field, request.options.phase_model)
            .unwrap()
            .apply(&reference.overlap);
        let fractional_defect = |density: &_, full_occupation: f64| {
            let product = metric.mul(density).unwrap();
            let electrons = (0..reference.ao_count)
                .map(|i| product.re[(i, i)])
                .sum::<f64>();
            electrons - product.trace_product_real(&product.adjoint()).unwrap() / full_occupation
        };
        let (defect, gradient) = if let Some(spin) = &raw.spin {
            (
                fractional_defect(&spin.alpha_density, 1.0),
                magnetic_field_unrestricted_gradient(
                    &calculator,
                    &reference,
                    field,
                    &request.options,
                    &spin.alpha_density,
                    &spin.beta_density,
                    &spin.alpha_energy_weighted_density,
                    &spin.beta_energy_weighted_density,
                ),
            )
        } else {
            (
                fractional_defect(&raw.density, 2.0),
                magnetic_field_gradient(
                    &calculator,
                    &reference,
                    field,
                    &request.options,
                    &raw.density,
                    raw.energy_weighted_density.as_ref().unwrap(),
                ),
            )
        };
        println!(
            "complex SCF charge {charge}: E(B)={:.9e} Eh, fractional occupation defect {defect:.9e}",
            raw.energy()
        );
        assert!(defect > 1e-3);
        options.magnetic_field = Some(request.clone());
        let Err(error) = calculator.calculate_with_generated_state(&molecule, options.clone())
        else {
            panic!("an energy gradient accepted fractional magnetic SCF occupations");
        };
        assert!(error.to_string().contains("Mermin free energy"));
        let Err(error) = gradient else {
            panic!("the direct magnetic gradient accepted fractional occupations");
        };
        assert!(error.to_string().contains("Mermin free energy"));
        request.options.scf.electronic_kt = 0.0;
        options.magnetic_field = Some(request);
        let (result, generated) = calculator
            .calculate_with_generated_state(&molecule, options)
            .unwrap();
        assert!(generated.magnetic_field.unwrap().converged);
        assert!(result.gradient.iter().flatten().all(|g| g.is_finite()));
        assert_eq!(result.energy.electronic_entropy, 0.0);
    }
}

#[test]
fn odd_electron_magnetic_response_uses_an_explicit_open_shell() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let atoms = vec![Atom {
        atomic_number: 1,
        position: [0.0; 3],
    }];
    let source = GeneratedScfOptions::default();
    let restricted = Molecule::new(atoms.clone(), 0).unwrap();
    let doublet = Molecule::with_charge_and_multiplicity(atoms, 0, 2).unwrap();
    let restricted = calculator
        .generate_scf_state(&restricted, source.clone())
        .unwrap();
    let doublet = calculator
        .generate_scf_state(&doublet, source.clone())
        .unwrap();
    assert_eq!(restricted.electronic_state.electron_count, Some(1));
    assert_eq!(doublet.electronic_state.alpha_electron_count, Some(1));
    assert_eq!(doublet.electronic_state.beta_electron_count, Some(0));
    let solve = |state| {
        magnetizability(
            state,
            &source,
            MagneticModel::LondonPhasePlusTmag,
            ExchangeAntisym::production(),
        )
    };
    let analytic = solve(&doublet).unwrap();
    assert!(analytic.converged);
    assert_eq!(
        analytic.reference,
        MagnetizabilityReference::Unrestricted {
            alpha_electrons: 1,
            beta_electrons: 0,
        },
    );
    let q = pair_midpoint_second_moments(&doublet.scc_potential).unwrap();
    let pa = doublet.electronic_state.alpha_density.as_ref().unwrap();
    let r2 = (0..3)
        .map(|axis| pa.trace_product(&q[axis][axis]).unwrap())
        .sum::<f64>();
    let langevin = -r2 / (6.0 * SPEED_OF_LIGHT_AU.powi(2));
    assert!(langevin < -1e-6);
    let finite = finite_field_susceptibility_oracle(
        &doublet,
        &source,
        MagneticModel::LondonPhasePlusTmag,
        0.2,
    )
    .unwrap();
    let mut worst = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { langevin } else { 0.0 };
            assert!((analytic.chi[i][j] - expected).abs() < 1e-12);
            worst = worst.max((analytic.chi[i][j] - finite.chi[i][j]).abs());
        }
    }
    println!(
        "Hydrogen doublet: orbital susceptibility {langevin:.9e}, full finite-B difference {worst:.9e}"
    );
    assert!(worst < 1e-11);
    let error = match solve(&restricted) {
        Err(error) => error,
        Ok(report) => panic!(
            "the restricted magnetic response accepted a singly occupied orbital: isotropic susceptibility {:.9e}",
            report.isotropic()
        ),
    };
    assert!(error.to_string().contains("electron count is 1"));
}

#[test]
fn single_electron_molecular_orbital_response_survives_in_the_open_shell() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let atoms = vec![
        Atom {
            atomic_number: 3,
            position: [0.0; 3],
        },
        Atom {
            atomic_number: 1,
            position: [2.8, 0.57, 0.36],
        },
    ];
    let restricted = Molecule::new(atoms.clone(), 1).unwrap();
    let doublet = Molecule::with_charge_and_multiplicity(atoms, 1, 2).unwrap();
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = 1e-13;
    options.scf.density_tolerance = 1e-11;
    options.scf.residual_tolerance = 1e-11;
    let model = MagneticModel::LondonPhasePlusTmag;
    let state = calculator
        .generate_scf_state(&doublet, options.clone())
        .unwrap();
    let analytic = magnetizability(&state, &options, model, ExchangeAntisym::production()).unwrap();
    assert!(state.scc_converged && analytic.converged);
    assert_eq!(state.electronic_state.alpha_electron_count, Some(1));
    assert_eq!(state.electronic_state.beta_electron_count, Some(0));
    let estimates = [0.64, 0.32, 0.16, 0.08]
        .map(|h| finite_field_susceptibility_oracle(&state, &options, model, h).unwrap());
    let mut error = [0.0_f64; 4];
    let mut extrapolated_error = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            for (worst, finite) in error.iter_mut().zip(&estimates) {
                *worst = worst.max((analytic.chi[a][b] - finite.chi[a][b]).abs());
            }
            let extrapolated = (4.0 * estimates[3].chi[a][b] - estimates[2].chi[a][b]) / 3.0;
            extrapolated_error = extrapolated_error.max((extrapolated - analytic.chi[a][b]).abs());
        }
    }
    println!(
        "LiH+ doublet: chi_iso={:.9e}, finite B errors {error:?}, Richardson {extrapolated_error:.9e}",
        analytic.isotropic(),
    );
    assert!(analytic.chi[0][1].abs() > 1e-7);
    assert!(extrapolated_error < 1e-10);
    let restricted = calculator
        .generate_scf_state(&restricted, options.clone())
        .unwrap();
    match magnetizability(&restricted, &options, model, ExchangeAntisym::production()) {
        Err(error) => assert!(error.to_string().contains("electron count is 1")),
        Ok(report) => {
            let gap = report
                .chi
                .into_iter()
                .flatten()
                .zip(analytic.chi.into_iter().flatten())
                .map(|(odd_restricted, doublet)| (odd_restricted - doublet).abs())
                .fold(0.0_f64, f64::max);
            panic!(
                "the restricted path accepted singly occupied LiH+, maximum difference {gap:.9e}"
            );
        }
    }
}
