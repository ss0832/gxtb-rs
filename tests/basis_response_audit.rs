// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Energy/gradient consistency audit of the basis-charge modes.
//!
//! `eeq` is g-xTB (the geometry-only EEQ-BC basis charges), `fixed` holds
//! supplied basis charges, and `iterated` is the EXPERIMENTAL outer loop that
//! iterates the basis charges to the SCF Mulliken charges — outside g-xTB,
//! which has no basis-charge iteration. Before v0.4.2 the iterated gradient
//! differentiated the cold EEQ-BC basis and failed this audit by 1.9e-4 on
//! the periodic water; the molecular iterated gradient now takes the coupled
//! basis-charge response (`response::basis_charge_response`), and the periodic
//! one is refused by name until the periodic AES `F_R` seed takes supplied
//! basis charges.
use gxtb_rs::error::GxtbError;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

#[test]
fn nonlinear_electric_response_requires_the_relaxed_basis_orders()
-> Result<(), Box<dyn std::error::Error>> {
    use gxtb_rs::molecule::CoordinateUnit;
    use gxtb_rs::response::dynamic_beta::{
        BetaFrequencies, DynamicBetaOptions, dynamic_beta_from_state,
    };
    use gxtb_rs::response::dynamic_hyperpolarizability::{
        DynamicGammaOptions, GammaFrequencies, dynamic_gamma_from_state,
    };
    use gxtb_rs::response::{analytic_hyperpolarizability, static_second_hyperpolarizability};

    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let water = Molecule::from_xyz_str(
        "3\nDistorted water\nO 0 0 0\nH 1.46 1.08 0\nH -1.43 1.12 0.03\n",
        CoordinateUnit::Bohr,
    )?;
    let fixed = GeneratedScfOptions {
        electric_field: Some([0.002, -0.001, 0.004]),
        include_derivative_buffers: false,
        ..Default::default()
    };
    let mut iterated = fixed.clone();
    iterated.iterate_qvszp_basis_charges = true;
    iterated.scc_charge_tolerance = 1e-10;
    iterated.scc_max_cycles = 300;
    let mut state = calculator.generate_scf_state(&water, iterated.clone())?;
    assert!(state.scc_converged && state.scf.converged);
    let beta_frequency = BetaFrequencies::second_harmonic(0.006);
    let gamma_frequency = GammaFrequencies::third_harmonic(0.006);
    for (error, order) in [
        (
            analytic_hyperpolarizability(&calculator, &water, &iterated).unwrap_err(),
            "second-order",
        ),
        (
            static_second_hyperpolarizability(&calculator, &water, &iterated).unwrap_err(),
            "third-order",
        ),
        (
            dynamic_beta_from_state(&mut state, &fixed, &beta_frequency, &Default::default())
                .unwrap_err(),
            "second-order",
        ),
        (
            dynamic_gamma_from_state(&mut state, &fixed, &gamma_frequency, &Default::default())
                .unwrap_err(),
            "third-order",
        ),
    ] {
        assert!(matches!(
            error, GxtbError::NotImplemented { feature, stage }
                if feature.contains(order) && stage.contains("basis-charge fixed point")
        ));
    }

    let beta = analytic_hyperpolarizability(&calculator, &water, &fixed)?;
    let gamma = static_second_hyperpolarizability(&calculator, &water, &fixed)?;
    assert!(beta.converged && beta.max_abs() > 1e-3);
    assert!(gamma.converged && gamma.max_abs() > 1e-3);
    let mut fixed_state = calculator.generate_scf_state(&water, fixed.clone())?;
    let beta = dynamic_beta_from_state(
        &mut fixed_state, &fixed, &beta_frequency, &DynamicBetaOptions::default(),
    )?;
    let gamma = dynamic_gamma_from_state(
        &mut fixed_state, &fixed, &gamma_frequency, &DynamicGammaOptions::default(),
    )?;
    assert!(beta.converged && beta.max_abs() > 1e-3);
    assert!(gamma.converged && gamma.max_abs() > 1e-3);
    Ok(())
}

#[test]
#[ignore = "slow audit (displaced SCFs per mode); run explicitly with --ignored"]
fn basis_response_energy_gradient_consistency() -> Result<(), Box<dyn std::error::Error>> {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let water = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.13, 1.43, 1.06],
            },
            Atom {
                atomic_number: 1,
                position: [-0.17, -1.4, 1.05],
            },
        ],
        0,
    )?;
    let crystal = water.clone().with_cell(Lattice::new([
        [9., 0., 0.],
        [0.2, 9.1, 0.],
        [-0.1, 0.3, 8.9],
    ])?);
    let mut failed = false;
    println!("system,mode,gradient,fd_h2e-3,fd_h1e-3,richardson,error,limit,status");
    for (system, molecule) in [("molecule", &water), ("cell", &crystal)] {
        for mode in ["eeq", "fixed", "iterated"] {
            let mut options = GeneratedScfOptions::default();
            options.scf.energy_tolerance = 1e-12;
            options.scf.density_tolerance = 1e-10;
            options.scf.residual_tolerance = 1e-10;
            options.scc_charge_tolerance = 1e-10;
            options.scc_max_cycles = 300;
            if mode == "fixed" {
                options.initial_charges = Some(vec![-0.4, 0.2, 0.2]);
            }
            if mode == "iterated" {
                options.iterate_qvszp_basis_charges = true;
            }
            options.include_derivative_buffers = true;
            let (base, state) =
                match calculator.calculate_with_generated_state(molecule, options.clone()) {
                    Err(GxtbError::NotImplemented { stage, .. })
                        if system == "cell" && mode == "iterated" =>
                    {
                        // The expected refusal, by name.
                        if !stage.contains("the periodic basis-charge response") {
                            return Err(format!("unexpected refusal stage: {stage}").into());
                        }
                        println!("{system},{mode},refused,,,,,,{stage}");
                        continue;
                    }
                    other => other?,
                };
            if system == "cell" && mode == "iterated" {
                return Err("the periodic iterated gradient must be refused by name".into());
            }
            if !state.scf.converged {
                return Err("unconverged SCF in basis audit".into());
            }
            let gradient = base.gradient[1][1];
            options.include_derivative_buffers = false;
            let derivative = |h: f64| -> Result<f64, Box<dyn std::error::Error>> {
                let energy = |delta: f64| -> Result<f64, Box<dyn std::error::Error>> {
                    let mut atoms = molecule.atoms().to_vec();
                    atoms[1].position[1] += delta;
                    let mut displaced = Molecule::new(atoms, 0)?;
                    if let Some(cell) = molecule.cell() {
                        displaced = displaced.with_cell(cell.clone());
                    }
                    let (point, state) =
                        calculator.calculate_with_generated_state(&displaced, options.clone())?;
                    if !state.scf.converged {
                        return Err("unconverged displaced SCF".into());
                    }
                    Ok(point.energy.total())
                };
                Ok((energy(h)? - energy(-h)?) / (2.0 * h))
            };
            let coarse = derivative(2e-3)?;
            let fine = derivative(1e-3)?;
            let richardson = (4.0 * fine - coarse) / 3.0;
            let error = (gradient - richardson).abs();
            let limit = 1e-6;
            let status = if error <= limit {
                "pass"
            } else {
                failed = true;
                "FAIL"
            };
            println!(
                "{system},{mode},{gradient:.12e},{coarse:.12e},{fine:.12e},{richardson:.12e},\
                 {error:.6e},{limit:.1e},{status}"
            );
        }
    }
    if failed {
        return Err("basis response audit found inconsistent gradients".into());
    }
    Ok(())
}

#[test]
fn iterated_basis_static_response_matches_reconverged_dipoles_and_spin_densities()
-> Result<(), Box<dyn std::error::Error>> {
    use gxtb_rs::response::ResponseSolverConfig;
    use gxtb_rs::response::dynamic_polarizability::dynamic_polarizability;
    use gxtb_rs::response::polarizability::{
        static_polarizability, static_polarizability_and_response, static_polarizability_from_state,
    };

    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    for (symbol, multiplicity, bias) in [(8, 1, [0.0; 3]), (7, 2, [0.003, -0.002, 0.004])] {
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: symbol,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.4, 1.05],
                },
            ],
            0,
            multiplicity,
        )?;
        let mut options = GeneratedScfOptions {
            iterate_qvszp_basis_charges: true,
            scc_charge_tolerance: 1e-11,
            scc_max_cycles: 300,
            include_derivative_buffers: false,
            electric_field: Some(bias),
            ..Default::default()
        };
        options.scf.energy_tolerance = 1e-13;
        options.scf.density_tolerance = 1e-11;
        options.scf.residual_tolerance = 1e-11;
        let mut state = calculator.generate_scf_state(&molecule, options.clone())?;
        assert!(state.scf.converged && state.scc_converged);
        let (analytic, response) = static_polarizability_and_response(&mut state, &options)?;
        assert!(analytic.converged);
        let direct = static_polarizability(&calculator, &molecule, &options)?;
        assert_eq!(direct.tensor, analytic.tensor);

        let mut fixed = options.clone();
        fixed.iterate_qvszp_basis_charges = false;
        let declared_by_state = static_polarizability_from_state(&mut state, &fixed)?;
        assert_eq!(declared_by_state.tensor, analytic.tensor);
        let solver = ResponseSolverConfig::default();
        if multiplicity == 1 {
            let limit = dynamic_polarizability(&mut state, &fixed, &solver, &[0.0])?;
            assert_eq!(limit[0].tensor, analytic.tensor);
        }
        assert!(matches!(
            dynamic_polarizability(&mut state, &fixed, &solver, &[0.01]),
            Err(GxtbError::NotImplemented { stage, .. }) if stage.contains("basis-charge fixed point")
        ));
        fixed.initial_charges = Some(state.basis_q_input.clone());
        let frozen = static_polarizability(&calculator, &molecule, &fixed)?;
        let mut alpha_error = 0.0_f64;
        let mut density_error = 0.0_f64;
        let mut frozen_error = 0.0_f64;
        for axis in 0..3 {
            let direction = |delta: f64| -> Result<Vec<f64>, Box<dyn std::error::Error>> {
                let mut displaced = options.clone();
                let mut field = bias;
                field[axis] += delta;
                displaced.electric_field = Some(field);
                let (result, displaced_state) =
                    calculator.calculate_with_generated_state(&molecule, displaced)?;
                assert!(displaced_state.scf.converged && displaced_state.scc_converged);
                let electronic = displaced_state.electronic_state;
                let mut values = result.dipole.expect("molecular dipole").to_vec();
                values.extend(electronic.density.as_ref().unwrap().data());
                if let (Some(a), Some(b)) = (&electronic.alpha_density, &electronic.beta_density) {
                    values.extend(a.data());
                    values.extend(b.data());
                }
                Ok(values)
            };
            let mut differences = Vec::new();
            for step in [8e-4, 4e-4, 2e-4, 1e-4] {
                let positive = direction(step)?;
                let negative = direction(-step)?;
                differences.push(
                    positive
                        .iter()
                        .zip(negative)
                        .map(|(plus, minus)| (plus - minus) / (2.0 * step))
                        .collect::<Vec<_>>(),
                );
            }
            let richardson = |coarse: usize| {
                differences[coarse + 1]
                    .iter()
                    .zip(&differences[coarse])
                    .map(|(fine, coarse)| (4.0 * fine - coarse) / 3.0)
                    .collect::<Vec<_>>()
            };
            let reference = richardson(2);
            let drift = richardson(1)
                .iter()
                .zip(&reference)
                .map(|(coarse, fine)| (coarse - fine).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                drift < 2e-6,
                "field derivative did not stabilize: {drift:.3e}"
            );
            for (component, &target) in reference[..3].iter().enumerate() {
                alpha_error = alpha_error.max((analytic.tensor[component][axis] - target).abs());
                frozen_error = frozen_error.max((frozen.tensor[component][axis] - target).abs());
            }
            let mut analytic_density = response.dp_dfield[axis].data().to_vec();
            if let (Some(a), Some(b)) = (&response.dp_alpha, &response.dp_beta) {
                analytic_density.extend(a[axis].data());
                analytic_density.extend(b[axis].data());
            }
            assert_eq!(analytic_density.len(), reference.len() - 3);
            for (&value, &target) in analytic_density.iter().zip(&reference[3..]) {
                density_error = density_error.max((value - target).abs());
            }
        }
        println!(
            "multiplicity={multiplicity}: alpha {alpha_error:.3e}, density {density_error:.3e}, frozen alpha {frozen_error:.3e}"
        );
        assert!(
            frozen_error > 1e-4,
            "the frozen-basis control must differ from the reference"
        );
        assert!(alpha_error < 2e-6 && density_error < 2e-6);
    }
    Ok(())
}
