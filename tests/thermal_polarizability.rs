// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Canonical isothermal polarizability against directional free-energy curvatures.

use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

#[test]
fn diagonal_two_level_field_requires_the_fixed_number_occupation_response() {
    use gxtb_rs::hessian::metallic::MolecularSmearedState;
    use gxtb_rs::matrix::Matrix;

    let kt = 0.1;
    let overlap = Matrix::identity(2);
    let fock = Matrix::from_vec(2, 2, vec![-kt, 0., 0., kt]).unwrap();
    let state = MolecularSmearedState::from_converged_restricted(&fock, &overlap, 2, kt).unwrap();
    let f = 1. / (1. + 1.0_f64.exp());
    let dos = 2. * f * (1. - f) / kt;
    let exact = 4.5 * dos;
    for shift in [0., 10.] {
        let op = Matrix::from_vec(2, 2, vec![-2. + shift, 0., 0., 1. + shift]).unwrap();
        let solve = |system: &MolecularSmearedState| {
            system
                .solve(
                    &op,
                    &Matrix::zeros(2, 2),
                    &mut |_| Ok(Matrix::zeros(2, 2)),
                    "field",
                    &Default::default(),
                )
                .unwrap()
        };
        let response = solve(&state);
        let alpha = -op
            .data()
            .iter()
            .zip(response.density.data())
            .map(|(x, y)| x * y)
            .sum::<f64>();
        assert!(response.converged);
        assert!((alpha - exact).abs() < 1e-12);
        assert!((response.occupation.delta_mu - (shift - 0.5)).abs() < 1e-12);
        assert!((response.delta_f[0] - 1.5 * dos).abs() < 1e-12);
        assert!((response.delta_f[1] + 1.5 * dos).abs() < 1e-12);
        assert!(response.occupation.electron_defect.abs() < 1e-13);
        let frozen = solve(&state.clone().without_occupation_response());
        assert!(frozen.density.data().iter().all(|v| v.abs() < 1e-13));
        println!(
            "two-level field, uniform offset {shift}, analytic alpha={alpha:.14}, chemical-potential derivative={:.14}, residual={:.3e}",
            response.occupation.delta_mu, response.residual
        );
    }
}

#[test]
fn closed_and_open_shell_thermal_alpha_matches_the_mermin_free_energy_curvature() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut opts = GeneratedScfOptions::default();
    opts.scf.electronic_kt = Some(20000.0 * gxtb_rs::scf::KT_PER_KELVIN);
    opts.scf.energy_tolerance = 1e-13;
    opts.scf.density_tolerance = 1e-11;
    opts.scf.residual_tolerance = 1e-11;
    opts.scf.max_cycles = 400;
    opts.include_derivative_buffers = false;
    for (element, multiplicity) in [(8, 1), (7, 2)] {
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: element,
                    position: [0.03, 0.05, 0.10],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.45, 1.10, -0.20],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.52, 1.04, 0.17],
                },
            ],
            0,
            multiplicity,
        )
        .unwrap();
        let alpha = gxtb_rs::static_polarizability(&calc, &molecule, &opts).unwrap();
        assert!(alpha.converged, "{:?}", alpha.warnings);
        let zero = calc
            .calculate_with_generated_scf(&molecule, opts.clone())
            .unwrap();
        assert!(zero.energy.electronic_entropy < -1e-6);
        let zero = zero.energy.free_energy();
        let directions = [
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [1., 1., 0.],
            [1., 0., 1.],
            [0., 1., 1.],
        ];
        let mut errors = [0.0_f64; 5];
        let mut extrap_error = 0.0_f64;
        let mut fine_extrap_error = 0.0_f64;
        let mut max_scf_residual = 0.0_f64;
        for direction in directions {
            let mut exact = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    assert!((alpha.tensor[i][j] - alpha.tensor[j][i]).abs() < 1e-8);
                    exact += direction[i] * alpha.tensor[i][j] * direction[j];
                }
            }
            let curvatures = [8e-3, 4e-3, 2e-3, 1e-3, 5e-4].map(|h| {
                let energies = [1., -1.].map(|sign| {
                    let mut shifted = opts.clone();
                    shifted.electric_field = Some(direction.map(|x| sign * h * x));
                    let (result, state) = calc
                        .calculate_with_generated_state(&molecule, shifted)
                        .unwrap();
                    let (converged, history) = match &state.unrestricted_scf {
                        Some(spin) => (spin.converged, &spin.history),
                        None => (state.scf.converged, &state.scf.history),
                    };
                    assert!(converged);
                    max_scf_residual = max_scf_residual.max(history.last().unwrap().residual_rms);
                    result.energy.free_energy()
                });
                -(energies[0] - zero + (energies[1] - zero)) / (h * h)
            });
            for (error, curvature) in errors.iter_mut().zip(curvatures) {
                *error = error.max((curvature - exact).abs());
            }
            let richardson = (4. * curvatures[2] - curvatures[1]) / 3.;
            extrap_error = extrap_error.max((richardson - exact).abs());
            let fine = (4. * curvatures[4] - curvatures[3]) / 3.;
            fine_extrap_error = fine_extrap_error.max((fine - exact).abs());
            assert!(
                (richardson - exact).abs() < 2e-6,
                "Z={element}, direction={direction:?}, analytic={exact}, curvatures={curvatures:?}"
            );
        }
        assert!(errors[0] > 3.5 * errors[1] && errors[1] > 3.5 * errors[2]);
        println!(
            "Z={element}, six thermal free-energy curvatures, errors={errors:?}, central Richardson={extrap_error:.6e}, finest Richardson={fine_extrap_error:.6e}, SCF residual={max_scf_residual:.6e}, response residual={:.6e}",
            alpha.max_cg_residual
        );
    }
}

#[test]
fn fixed_empty_spin_channels_preserve_the_populated_ion_response() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(20000.0 * gxtb_rs::scf::KT_PER_KELVIN);
    options.scf.energy_tolerance = 1e-13;
    options.scf.density_tolerance = 1e-11;
    options.scf.residual_tolerance = 1e-11;
    let h = |z| Atom {
        atomic_number: 1,
        position: [0.0, 0.0, z],
    };
    for (atoms, charge, spin) in [(vec![h(0.0)], 0, 2), (vec![h(0.0)], 1, 1)] {
        let atom = Molecule::with_charge_and_multiplicity(atoms, charge, spin).unwrap();
        let alpha = gxtb_rs::static_polarizability(&calculator, &atom, &options).unwrap();
        assert!(alpha.converged);
        assert!(alpha.tensor.iter().flatten().all(|v| v.abs() < 1e-14));
    }
    let ion = Molecule::with_charge_and_multiplicity(vec![h(-1.0), h(1.0)], 1, 2).unwrap();
    let alpha = gxtb_rs::static_polarizability(&calculator, &ion, &options).unwrap();
    assert!(alpha.converged);
    assert!(alpha.tensor[2][2] > 0.01);
    let energy = |field: f64| {
        let mut shifted = options.clone();
        shifted.electric_field = Some([0.0, 0.0, field]);
        let value = calculator
            .calculate_with_generated_scf(&ion, shifted)
            .unwrap();
        value.energy.free_energy()
    };
    let zero = energy(0.0);
    let curvature = |h: f64| -((energy(h) - zero) + (energy(-h) - zero)) / (h * h);
    let coarse = curvature(0.002);
    let fine = curvature(0.001);
    let extrapolated = (4.0 * fine - coarse) / 3.0;
    assert!(
        (alpha.tensor[2][2] - extrapolated).abs() < 3e-6,
        "H2+ analytic {}, independent curvatures {coarse}, {fine}, extrapolated {extrapolated}",
        alpha.tensor[2][2]
    );
}
