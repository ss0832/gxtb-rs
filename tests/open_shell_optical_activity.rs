// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::magnetic::ecd::{EcdOptions, rotatory_strengths};
use gxtb_rs::magnetic::giao::SPEED_OF_LIGHT_AU;
use gxtb_rs::magnetic::optical_activity::optical_activity;
use gxtb_rs::magnetic::roa::roa_tensor_derivatives;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::dynamic_polarizability::{DynamicPolarizabilityOptions, rpa_field_spectrum};
use gxtb_rs::response::{ResponseSolverConfig, TdMethod, TdOptions, excitations_from_state};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator};
use rayon::prelude::*;

fn peroxide_cation(dihedral_degrees: f64, reflect: bool) -> Molecule {
    let x_sign = if reflect { -1.0 } else { 1.0 };
    let dihedral = dihedral_degrees.to_radians();
    let atoms = [
        (8, [0.0, 0.0, 1.393673]),
        (8, [0.0, 0.0, -1.393673]),
        (1, [x_sign * 1.767968, 0.0, 1.705407]),
        (
            1,
            [
                x_sign * 1.767968 * dihedral.cos(),
                1.767968 * dihedral.sin(),
                -1.705407,
            ],
        ),
    ]
    .into_iter()
    .map(|(atomic_number, position)| Atom {
        atomic_number,
        position,
    })
    .collect();
    Molecule::with_charge_and_multiplicity(atoms, 1, 2).expect("H2O2 radical cation")
}

#[test]
fn peroxide_cation_optical_activity_matches_the_complete_unrestricted_rpa_manifold() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    let solver = ResponseSolverConfig {
        tolerance: 1.0e-12,
        ..Default::default()
    };
    let dynamic = DynamicPolarizabilityOptions::default();
    let origin = [0.0; 3];
    let mut state = calculator
        .generate_scf_state(&peroxide_cation(110.0, false), options.clone())
        .expect("SCF");
    let n_alpha = state.electronic_state.alpha_electron_count.unwrap();
    let n_beta = state.electronic_state.beta_electron_count.unwrap();
    assert_eq!((n_alpha, n_beta), (7, 6));
    let n = state.electronic_state.overlap.as_ref().unwrap().nrows();
    let lowest = rpa_field_spectrum(&mut state, &options, 1, &dynamic)
        .expect("RPA pole")
        .omegas[0];
    let omegas = [0.0, 0.05 * lowest, 0.1 * lowest, 0.2 * lowest];
    let analytic = optical_activity(&mut state, &options, &omegas, origin, &dynamic, &solver)
        .expect("open-shell optical activity");
    assert!(analytic.converged, "{:?}", analytic.warnings);

    let n_states = n_alpha * (n - n_alpha) + n_beta * (n - n_beta);
    let td_options = TdOptions {
        n_states,
        method: TdMethod::Rpa,
        tolerance: 1.0e-10,
        ..Default::default()
    };
    let td = excitations_from_state(&mut state, &options, &td_options).expect("complete UHF RPA");
    let moments = rotatory_strengths(&state, &td, td_options.tolerance, &EcdOptions { origin })
        .expect("independent RPA transition moments");
    assert!(moments.manifold_complete);
    assert_eq!(moments.states.len(), n_states);

    let mut reflected = calculator
        .generate_scf_state(&peroxide_cation(110.0, true), options.clone())
        .expect("reflected SCF");
    let mirror = optical_activity(&mut reflected, &options, &omegas, origin, &dynamic, &solver)
        .expect("reflected optical activity");
    assert!(mirror.converged, "{:?}", mirror.warnings);
    let parity = [-1.0, 1.0, 1.0];
    let mut worst_g = 0.0_f64;
    let mut worst_alpha = 0.0_f64;
    let mut worst_mirror = 0.0_f64;
    for (at, reflected) in analytic.at.iter().zip(&mirror.at) {
        let mut g = [[0.0_f64; 3]; 3];
        let mut alpha = [[0.0_f64; 3]; 3];
        for root in &moments.states {
            let denominator = root.omega.powi(2) - at.omega.powi(2);
            for a in 0..3 {
                for b in 0..3 {
                    g[a][b] += 2.0 * at.omega * root.electric_dipole[a] * root.magnetic_dipole[b]
                        / denominator;
                    alpha[a][b] +=
                        2.0 * root.omega * root.electric_dipole[a] * root.electric_dipole[b]
                            / denominator;
                }
            }
        }
        let g_scale = g
            .iter()
            .flatten()
            .copied()
            .map(f64::abs)
            .fold(0.0, f64::max);
        let alpha_scale = alpha
            .iter()
            .flatten()
            .copied()
            .map(f64::abs)
            .fold(0.0, f64::max);
        for a in 0..3 {
            let trace_q = (0..3).map(|b| at.dipole_quadrupole[a][b][b]).sum::<f64>();
            assert!(trace_q.abs() < 1.0e-10);
            for b in 0..3 {
                if at.omega > 0.0 {
                    assert!(g_scale > 1.0e-7);
                    worst_g = worst_g.max((at.g_prime[a][b] - g[a][b]).abs() / g_scale);
                    let g_reflected = -parity[a] * parity[b] * at.g_prime[a][b];
                    worst_mirror =
                        worst_mirror.max((reflected.g_prime[a][b] - g_reflected).abs() / g_scale);
                } else {
                    assert_eq!(at.g_prime[a][b], 0.0);
                }
                worst_alpha =
                    worst_alpha.max((at.alpha_length[a][b] - alpha[a][b]).abs() / alpha_scale);
            }
        }
        assert!(at.isotropic_over_omega.abs() > 1.0e-7);
        assert!(
            (at.isotropic_over_omega + reflected.isotropic_over_omega).abs()
                < 1.0e-7 * at.isotropic_over_omega.abs()
        );
    }
    let slopes: Vec<f64> = analytic
        .at
        .iter()
        .map(|at| at.isotropic_over_omega)
        .collect();
    let ratio = (slopes[3] - slopes[2]) / (slopes[2] - slopes[1]);
    println!(
        "H2O2+ RPA {n_states} states, first pole {lowest:.9e} Eh, \
         isotropic G'/omega {slopes:?}, step ratio {ratio:.5}, \
         G' SOS {worst_g:.3e}, alpha SOS {worst_alpha:.3e}, mirror G' {worst_mirror:.3e}"
    );
    assert!((3.5..=4.5).contains(&ratio));
    assert!(worst_g < 1.0e-7);
    assert!(worst_alpha < 1.0e-7);
    assert!(worst_mirror < 1.0e-7);
}

#[test]
fn optical_activity_rejects_an_unstable_open_shell_rpa_reference() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let options = GeneratedScfOptions::default();
    let mut state = calculator
        .generate_scf_state(&peroxide_cation(90.0, false), options.clone())
        .expect("SCF");
    let error = optical_activity(
        &mut state,
        &options,
        &[0.0],
        [0.0; 3],
        &DynamicPolarizabilityOptions::default(),
        &ResponseSolverConfig::default(),
    )
    .expect_err("unstable paired response");
    assert!(
        matches!(error, gxtb_rs::GxtbError::InvalidInput(ref message)
            if message.contains("RPA instability")),
        "{error:?}"
    );
}

#[test]
fn open_shell_roa_derivatives_match_displaced_optical_activity() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let molecule = peroxide_cation(110.0, false);
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-11;
    let derivative_options = options.clone();
    options.include_derivative_buffers = false;
    let mut state = calculator
        .generate_scf_state(&molecule, derivative_options.clone())
        .expect("unrestricted H2O2+ SCF");
    let dynamic = DynamicPolarizabilityOptions::default();
    let config = ResponseSolverConfig {
        tolerance: 1.0e-12,
        ..Default::default()
    };
    let origin = [0.13, -0.07, 0.05];
    let omega = 0.012;
    let analytic = roa_tensor_derivatives(
        &calculator,
        &molecule,
        &derivative_options,
        &mut state,
        omega,
        origin,
        &dynamic,
        &config,
    )
    .expect("open-shell ROA");
    assert!(analytic.converged, "{:?}", analytic.warnings);
    let contract = |r: [[f64; 3]; 3], g: [[f64; 3]; 3], q: [[[f64; 3]; 3]; 3]| {
        r.into_iter()
            .flatten()
            .chain(g.into_iter().flatten())
            .chain(q.into_iter().flatten().flatten())
            .collect::<Vec<_>>()
    };
    let response = |m: &Molecule| {
        let mut displaced_state = calculator
            .generate_scf_state(m, options.clone())
            .expect("SCF");
        let result = optical_activity(
            &mut displaced_state,
            &options,
            &[omega],
            origin,
            &dynamic,
            &config,
        )
        .expect("displaced optical response");
        assert!(result.converged, "{:?}", result.warnings);
        let at = &result.at[0];
        contract(
            at.alpha_length,
            at.g_prime
                .map(|row| row.map(|value| SPEED_OF_LIGHT_AU * value)),
            at.dipole_quadrupole,
        )
    };
    let at_geometry = optical_activity(
        &mut state,
        &derivative_options,
        &[omega],
        origin,
        &dynamic,
        &config,
    )
    .expect("optical response on the same SCF state");
    let at = &at_geometry.at[0];
    let at_zero = contract(
        at.alpha_length,
        at.g_prime
            .map(|row| row.map(|value| SPEED_OF_LIGHT_AU * value)),
        at.dipole_quadrupole,
    );
    let at_reference = contract(analytic.alpha, analytic.g_prime, analytic.dipole_quadrupole);
    for (component, (a, b)) in at_zero.iter().zip(at_reference).enumerate() {
        assert!(
            (a - b).abs() < 1.0e-10 * a.abs().max(1.0),
            "ROA reference component {component}: the MO contraction {a:.12e} differs from the AO contraction {b:.12e}"
        );
    }

    let references: Vec<Vec<f64>> = (0..3 * molecule.len())
        .map(|coordinate| {
            contract(
                analytic.dalpha_dr[coordinate],
                analytic.dg_prime_dr[coordinate],
                analytic.ddipole_quadrupole_dr[coordinate],
            )
        })
        .collect();
    let mut scales = [0.0_f64; 3];
    let group = |index: usize| {
        if index < 9 {
            0
        } else if index < 18 {
            1
        } else {
            2
        }
    };
    for reference in &references {
        for (index, value) in reference.iter().enumerate() {
            scales[group(index)] = scales[group(index)].max(value.abs());
        }
    }
    let steps = [4.0e-3, 2.0e-3, 1.0e-3, 5.0e-4];
    let mut raw_errors = [[0.0_f64; 3]; 4];
    let mut worst = [0.0_f64; 3];
    let mut worst_indices = [(0, 0); 3];
    let log_steps = steps.map(f64::ln);
    let mean_step = log_steps.iter().sum::<f64>() / 4.0;
    let step_variance = log_steps
        .iter()
        .map(|x| (x - mean_step).powi(2))
        .sum::<f64>();
    println!(
        "ROA coordinate, component, analytic, four absolute errors, prefactor, order, r_squared"
    );
    let scan: Vec<_> = (0..references.len())
        .into_par_iter()
        .map(|coordinate| {
            let signed = |step| {
                let mut atoms = molecule.atoms().to_vec();
                atoms[coordinate / 3].position[coordinate % 3] += step;
                let m =
                    Molecule::with_charge_and_multiplicity(atoms, 1, 2).expect("displaced H2O2+");
                response(&m)
            };
            let differences = steps.map(|step| {
                signed(step)
                    .into_iter()
                    .zip(signed(-step))
                    .map(|(up, down)| (up - down) / (2.0 * step))
                    .collect::<Vec<_>>()
            });
            println!("ROA displacement {coordinate}: four centered references converged");
            differences
        })
        .collect();
    for (coordinate, (reference, differences)) in references.iter().zip(scan).enumerate() {
        for (index, v) in reference.iter().enumerate() {
            let g = group(index);
            let component_errors =
                std::array::from_fn::<_, 4, _>(|slot| (v - differences[slot][index]).abs());
            for (slot, values) in differences.iter().enumerate() {
                raw_errors[slot][g] =
                    raw_errors[slot][g].max((v - values[index]).abs() / scales[g]);
            }
            let extrapolated = (4.0 * differences[3][index] - differences[2][index]) / 3.0;
            let relative = (v - extrapolated).abs() / scales[g];
            if relative > worst[g] {
                worst[g] = relative;
                worst_indices[g] = (coordinate, index);
            }
            if component_errors.iter().all(|&error| error > 0.0) {
                let log_errors = component_errors.map(f64::ln);
                let mean_error = log_errors.iter().sum::<f64>() / 4.0;
                let error_variance = log_errors
                    .iter()
                    .map(|y| (y - mean_error).powi(2))
                    .sum::<f64>();
                let covariance = log_steps
                    .iter()
                    .zip(log_errors)
                    .map(|(x, y)| (x - mean_step) * (y - mean_error))
                    .sum::<f64>();
                let order = covariance / step_variance;
                let prefactor = (mean_error - order * mean_step).exp();
                let r_squared = if error_variance > 0.0 {
                    covariance * covariance / (step_variance * error_variance)
                } else {
                    1.0
                };
                println!(
                    "{coordinate}, {index}, {v:.12e}, {component_errors:?}, {prefactor:.8e}, {order:.8}, {r_squared:.8}"
                );
            } else {
                println!(
                    "{coordinate}, {index}, {v:.12e}, {component_errors:?}, unavailable at numerical floor"
                );
            }
        }
        println!("ROA coordinate {coordinate}: cumulative Richardson errors {worst:?}");
    }
    println!(
        "H2O2+ open-shell ROA all Cartesian coordinates, reference scales {scales:?}, \
         nuclear steps {steps:?} bohr, raw errors {raw_errors:?}, Richardson errors {worst:?}, \
         worst Cartesian/component indices {worst_indices:?}, largest analytic solver residual {:.3e}",
        analytic.max_residual
    );
    for g in 0..3 {
        assert!(scales[g] > 1.0e-4);
        assert!((3.5..=4.5).contains(&(raw_errors[0][g] / raw_errors[1][g])));
        assert!(worst[g] < 1.0e-6);
    }
}
