// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::collections::HashMap;
use std::sync::Arc;

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::{GeneratedScfOptions, GeneratedScfState};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::assembly_2np1::AssemblyOptions;
use gxtb_rs::response::dynamic_beta::{
    BetaFrequencies, DynamicBetaOptions, dynamic_beta_from_state, dynamic_first_hyperpolarizability,
};
use gxtb_rs::response::dynamic_hyperpolarizability::{
    DynamicGammaOptions, GammaFrequencies, dynamic_gamma_from_state,
    dynamic_second_hyperpolarizability,
};
use gxtb_rs::response::dynamic_polarizability::{
    DynamicPolarizabilityOptions, PolarizabilityRegime, dynamic_polarizability,
    dynamic_polarizability_with_damping,
};
use gxtb_rs::response::hyperpolarizability::field_difference_hyperpolarizability;
use gxtb_rs::response::perturbation::{PerturbationId, Provenance};
use gxtb_rs::response::polarizability::{
    static_polarizability, static_polarizability_and_response_with_config,
    static_polarizability_from_state,
};
use gxtb_rs::response::second_order::second_order_field_responses_from_state;
use gxtb_rs::response::solver_config::ResponseSolverConfig;
use gxtb_rs::response::taylor_response::{TaylorResponseOptions, taylor_response};
use gxtb_rs::response::{analytic_hyperpolarizability, static_second_hyperpolarizability};
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::solvation::cosmors::{RestoringInputs, data_directory};
use gxtb_rs::solvation::cpcmx::CpcmxMode;
use gxtb_rs::solvation::restoring_charge::RestoringCoupling;

const PARAMETERS: &str = "data/parameters";
const BIAS: [f64; 3] = [0.012, -0.009, 0.007];
const FREQUENCY: f64 = 0.035;

#[derive(Clone, Copy)]
struct OpticalResponse {
    alpha: [[f64; 3]; 3],
    beta: [[[f64; 3]; 3]; 3],
}

fn lower_orders(
    state: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
) -> [OpticalResponse; 2] {
    assert!(state.scc_converged);
    [
        (0.0, BetaFrequencies::static_limit()),
        (FREQUENCY, BetaFrequencies::electro_optic(FREQUENCY)),
    ]
    .map(|(omega, frequencies)| {
        let alpha = if omega == 0.0 {
            let result = static_polarizability_from_state(state, options).unwrap();
            assert!(result.converged);
            result.tensor
        } else {
            let result =
                dynamic_polarizability(state, options, &ResponseSolverConfig::default(), &[omega])
                    .unwrap();
            assert!(result[0].converged);
            result[0].tensor
        };
        let beta =
            dynamic_beta_from_state(state, options, &frequencies, &DynamicBetaOptions::default())
                .unwrap();
        assert!(beta.converged && matches!(beta.provenance, Provenance::Analytic));
        OpticalResponse {
            alpha,
            beta: beta.tensor,
        }
    })
}

fn maximum(values: impl Iterator<Item = f64>) -> f64 {
    values.map(f64::abs).fold(0.0, f64::max)
}

fn check_refinement(label: &str, analytic: &[f64], references: [&[f64]; 4]) {
    let size = maximum(analytic.iter().copied());
    let raw =
        references.map(|reference| maximum(analytic.iter().zip(reference).map(|(a, b)| a - b)));
    let error = maximum(
        analytic
            .iter()
            .zip(references[3].iter().zip(references[2]))
            .map(|(&actual, (&fine, &coarse))| actual - (4.0 * fine - coarse) / 3.0),
    );
    println!(
        "{label}: max |value| {size:.8e} a.u., FD errors {raw:?}, Richardson {error:.8e} a.u."
    );
    assert!(size > 1e-3 && error < 3e-6 * (1.0 + size));
}

/// Independent lower-order derivatives of the composite energy. The conductor
/// CPHF and pair solves use the ordinary field response. Only the first and
/// second thermodynamic charge derivatives of the restoration enter.
fn post_scf_lower_field_response(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    mut conductor: GeneratedScfOptions,
    restoring: &RestoringCoupling,
    field: [f64; 3],
) -> [f64; 12] {
    conductor.electric_field = Some(field);
    let (result, mut state) = calculator
        .calculate_with_generated_state(molecule, conductor.clone())
        .unwrap();
    assert!(state.scc_converged);
    let charges = state.electronic_state.atomic_charges.as_ref().unwrap();
    let potential = restoring.charge_potential(charges);
    let kernel = restoring.charge_kernel(charges);
    let solver = ResponseSolverConfig {
        tolerance: 1e-13,
        ..Default::default()
    };
    let response =
        second_order_field_responses_from_state(&mut state, &conductor, &solver).unwrap();
    assert!(response.converged);
    let dipole = result.dipole.unwrap();
    let charge_derivative = |density: &Matrix| {
        let mut values = vec![0.0; molecule.len()];
        for mu in 0..state.overlap.nrows() {
            let atom = state.shell_atoms[state.scc_potential.ao_shell_indices()[mu]];
            for nu in 0..state.overlap.ncols() {
                values[atom] -= density[(mu, nu)] * state.overlap[(nu, mu)];
            }
        }
        values
    };
    let first = std::array::from_fn::<_, 3, _>(|axis| {
        charge_derivative(&response.first_order.dp_dfield[axis])
    });
    let linear = |dq: &[f64]| potential.iter().zip(dq).map(|(v, q)| v * q).sum::<f64>();
    std::array::from_fn(|slot| {
        if slot < 3 {
            return dipole[slot] - linear(&first[slot]);
        }
        let (i, j) = ((slot - 3) / 3, (slot - 3) % 3);
        let second = charge_derivative(response.density(i, j).unwrap());
        let quadratic: f64 = kernel
            .iter()
            .zip(&first[i])
            .map(|(row, &qi)| {
                row.iter()
                    .zip(&first[j])
                    .map(|(k, qj)| qi * k * qj)
                    .sum::<f64>()
            })
            .sum();
        response.polarizability.tensor[i][j] - linear(&second) - quadratic
    })
}

fn mixed_field_difference<const N: usize>(
    axes: &[usize],
    step: f64,
    samples: &mut HashMap<[i8; 3], [f64; N]>,
    evaluate: &mut impl FnMut([f64; 3]) -> [f64; N],
) -> [f64; N] {
    let mut derivative = [0.0; N];
    for mask in 0..1 << axes.len() {
        let mut offsets = [0; 3];
        let mut sign = 1.0;
        for (slot, &axis) in axes.iter().enumerate() {
            let delta = if mask & (1 << slot) == 0 { -1 } else { 1 };
            offsets[axis] += delta;
            sign *= f64::from(delta);
        }
        let sample = samples.entry(offsets).or_insert_with(|| {
            evaluate(std::array::from_fn(|axis| {
                BIAS[axis] + step * f64::from(offsets[axis])
            }))
        });
        for (value, &sample) in derivative.iter_mut().zip(sample.iter()) {
            *value += sign * sample;
        }
    }
    let denominator = (2.0 * step).powi(axes.len() as i32);
    derivative.map(|value| value / denominator)
}

#[test]
fn post_scf_cpcmx_static_optical_follows_the_additive_free_energy() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).unwrap());
    let molecule = Molecule::new(
        [
            (8, [0.0, 0.0, 0.0]),
            (1, [1.46, 1.08, 0.0]),
            (1, [-1.43, 1.12, 0.03]),
        ]
        .into_iter()
        .map(|(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .collect(),
        0,
    )
    .unwrap();
    let solvent =
        SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", CpcmxMode::PostScf).unwrap();
    let positions: Vec<_> = molecule.atoms().iter().map(|a| a.position).collect();
    let numbers: Vec<_> = molecule.atoms().iter().map(|a| a.atomic_number).collect();
    let surface = gxtb_rs::solvation::cpcm::conductor_response(
        &solvent.model,
        &positions,
        &numbers,
        solvent.grid_size,
    )
    .unwrap();
    let restoring_options = solvent.cpcmx.as_ref().unwrap();
    let inputs = RestoringInputs::load(
        data_directory(PARAMETERS),
        &restoring_options.solvent,
        restoring_options.provenance,
        restoring_options.temperature,
    )
    .unwrap();
    let restoring =
        RestoringCoupling::new(&surface, Arc::new(inputs), restoring_options.temperature).unwrap();
    let mut options = GeneratedScfOptions {
        include_derivative_buffers: false,
        solvation: Some(solvent),
        electric_field: Some(BIAS),
        ..Default::default()
    };
    options.scf.energy_tolerance = 1e-14;
    options.scf.density_tolerance = 1e-12;
    options.scf.residual_tolerance = 1e-12;
    let mut conductor = options.clone();
    conductor.solvation.as_mut().unwrap().cpcmx = None;
    let mut reference_at = |field| {
        post_scf_lower_field_response(&calculator, &molecule, conductor.clone(), &restoring, field)
    };
    let dipole = reference_at(BIAS);
    let energy_at = |shift: f64| {
        let mut sample = options.clone();
        sample.electric_field = Some([BIAS[0], BIAS[1] + shift, BIAS[2]]);
        let (result, state) = calculator
            .calculate_with_generated_state(&molecule, sample)
            .unwrap();
        assert!(state.scc_converged);
        result.energy.total()
    };
    let h = 2.0e-6;
    let energy_dipole = -(energy_at(h) - energy_at(-h)) / (2.0 * h);
    assert!(
        (energy_dipole - dipole[1]).abs() < 1e-7,
        "{energy_dipole} versus {}",
        dipole[1]
    );

    let alpha = static_polarizability(&calculator, &molecule, &options).unwrap();
    let beta = analytic_hyperpolarizability(&calculator, &molecule, &options).unwrap();
    let gamma = static_second_hyperpolarizability(&calculator, &molecule, &options).unwrap();
    assert!(alpha.converged && beta.converged && gamma.converged);
    assert!(matches!(beta.provenance, Provenance::Analytic));
    assert!(matches!(gamma.provenance, Provenance::Analytic));
    let taylor = taylor_response(
        &calculator,
        &molecule,
        &options,
        &[
            PerturbationId::ElectricField { axis: 2 },
            PerturbationId::ElectricField { axis: 0 },
        ],
        4,
        &TaylorResponseOptions::default(),
    )
    .unwrap();
    let controls = AssemblyOptions::default();
    let alpha_from_taylor = -taylor.energy_derivative(&[1, 1], &controls).unwrap();
    let beta_from_taylor = -taylor.energy_derivative(&[2, 1], &controls).unwrap();
    let gamma_from_taylor = -taylor.energy_derivative(&[1, 3], &controls).unwrap();
    assert!((alpha.tensor[0][2] - alpha_from_taylor).abs() < 1e-7);
    assert!((beta.tensor[0][2][2] - beta_from_taylor).abs() < 1e-7);
    assert!((gamma.tensor[2][0][0][0] - gamma_from_taylor).abs() < 1e-7);
    let beta_dynamic = dynamic_first_hyperpolarizability(
        &calculator,
        &molecule,
        &options,
        &BetaFrequencies::static_limit(),
        &DynamicBetaOptions::default(),
    )
    .unwrap();
    let gamma_dynamic = dynamic_second_hyperpolarizability(
        &calculator,
        &molecule,
        &options,
        &GammaFrequencies::static_limit(),
        &DynamicGammaOptions::default(),
    )
    .unwrap();
    assert_eq!(beta_dynamic.tensor, beta.tensor);
    assert_eq!(gamma_dynamic.tensor, gamma.tensor);
    let mut post_state = calculator
        .generate_scf_state(&molecule, options.clone())
        .unwrap();
    let solver = ResponseSolverConfig::default();
    let alpha_dynamic = dynamic_polarizability(&mut post_state, &options, &solver, &[0.0]).unwrap();
    assert_eq!(alpha_dynamic[0].tensor, alpha.tensor);
    assert_eq!(alpha_dynamic[0].regime, PolarizabilityRegime::Isothermal);
    for error in [
        dynamic_polarizability(&mut post_state, &options, &solver, &[FREQUENCY]).unwrap_err(),
        dynamic_polarizability_with_damping(
            &mut post_state,
            &options,
            &solver,
            &[0.0],
            &DynamicPolarizabilityOptions::default(),
            0.01,
        )
        .unwrap_err(),
    ] {
        assert!(matches!(error, gxtb_rs::GxtbError::NotImplemented { .. }));
        assert!(error.to_string().contains("additive restoring free energy"));
    }

    let oracle = [0.0001, 0.00005, 0.000025, 0.0000125].map(|h| {
        let mut samples = HashMap::new();
        let mut alpha = [[0.0; 3]; 3];
        let mut beta = [[[0.0; 3]; 3]; 3];
        let mut gamma = [[[[0.0; 3]; 3]; 3]; 3];
        for i in 0..3 {
            let single = mixed_field_difference(&[i], h, &mut samples, &mut reference_at);
            for j in 0..3 {
                let pair = mixed_field_difference(&[i, j], h, &mut samples, &mut reference_at);
                alpha[j][i] = single[j];
                for a in 0..3 {
                    for b in 0..3 {
                        beta[a][b][i] = single[3 + 3 * a + b];
                        gamma[a][b][i][j] = pair[3 + 3 * a + b];
                    }
                }
            }
        }
        (alpha, beta, gamma)
    });
    check_refinement(
        "post-SCF CPCM-X H2O alpha",
        alpha.tensor.as_flattened(),
        oracle.each_ref().map(|(alpha, _, _)| alpha.as_flattened()),
    );
    check_refinement(
        "post-SCF CPCM-X H2O beta",
        beta.tensor.as_flattened().as_flattened(),
        oracle
            .each_ref()
            .map(|(_, beta, _)| beta.as_flattened().as_flattened()),
    );
    check_refinement(
        "post-SCF CPCM-X H2O gamma",
        gamma.tensor.as_flattened().as_flattened().as_flattened(),
        oracle
            .each_ref()
            .map(|(_, _, gamma)| gamma.as_flattened().as_flattened().as_flattened()),
    );
}

#[test]
fn post_scf_cpcmx_open_shell_optics_follow_the_additive_free_energy() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).unwrap());
    let positions = [[0.0; 3], [1.46, 1.08, 0.0], [-1.43, 1.12, 0.03]];
    let numbers = [7, 1, 1];
    let molecule = Molecule::with_charge_and_multiplicity(
        numbers
            .into_iter()
            .zip(positions)
            .map(|(atomic_number, position)| Atom {
                atomic_number,
                position,
            })
            .collect(),
        0,
        2,
    )
    .unwrap();
    let solvent =
        SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", CpcmxMode::PostScf).unwrap();
    let surface = gxtb_rs::solvation::cpcm::conductor_response(
        &solvent.model,
        &positions,
        &numbers,
        solvent.grid_size,
    )
    .unwrap();
    let model = solvent.cpcmx.as_ref().unwrap();
    let inputs = RestoringInputs::load(
        data_directory(PARAMETERS),
        &model.solvent,
        model.provenance,
        model.temperature,
    )
    .unwrap();
    let restoring = RestoringCoupling::new(&surface, Arc::new(inputs), model.temperature).unwrap();
    let mut options = GeneratedScfOptions {
        include_derivative_buffers: false,
        solvation: Some(solvent),
        electric_field: Some(BIAS),
        ..Default::default()
    };
    options.scf.energy_tolerance = 1e-14;
    options.scf.density_tolerance = 1e-13;
    options.scf.residual_tolerance = 1e-13;
    let mut conductor = options.clone();
    conductor.solvation.as_mut().unwrap().cpcmx = None;
    let solver = ResponseSolverConfig {
        tolerance: 1e-13,
        ..Default::default()
    };

    // Build the dipole independently with only the ordinary first-order
    // conductor density and the restoring chemical potential.
    let mut dipole = |field| -> [f64; 3] {
        conductor.electric_field = Some(field);
        let (result, mut state) = calculator
            .calculate_with_generated_state(&molecule, conductor.clone())
            .unwrap();
        assert!(state.scc_converged && state.scf.converged);
        let bare = result.dipole.unwrap();
        let charge = state.electronic_state.atomic_charges.as_ref().unwrap();
        let potential = restoring.charge_potential(charge);
        let (alpha, response) =
            static_polarizability_and_response_with_config(&mut state, &conductor, &solver)
                .unwrap();
        assert!(alpha.converged);
        std::array::from_fn(|axis| {
            let dp = &response.dp_dfield[axis];
            let mut value = bare[axis];
            for mu in 0..state.overlap.nrows() {
                let atom = state.shell_atoms[state.scc_potential.ao_shell_indices()[mu]];
                for nu in 0..state.overlap.ncols() {
                    value += potential[atom] * dp[(mu, nu)] * state.overlap[(nu, mu)];
                }
            }
            value
        })
    };
    let energy_at = |offset: f64| {
        let mut shifted = options.clone();
        shifted.electric_field = Some([BIAS[0], BIAS[1] + offset, BIAS[2]]);
        let (result, state) = calculator
            .calculate_with_generated_state(&molecule, shifted)
            .unwrap();
        assert!(state.scc_converged);
        result.energy.total()
    };
    let h = 2e-6;
    assert!((dipole(BIAS)[1] + (energy_at(h) - energy_at(-h)) / (2.0 * h)).abs() < 1e-7);

    let alpha = static_polarizability(&calculator, &molecule, &options).unwrap();
    let beta = analytic_hyperpolarizability(&calculator, &molecule, &options).unwrap();
    let gamma = static_second_hyperpolarizability(&calculator, &molecule, &options).unwrap();
    assert!(alpha.converged && beta.converged && gamma.converged);
    assert!(matches!(beta.provenance, Provenance::Analytic));
    assert!(matches!(gamma.provenance, Provenance::Analytic));
    let analytic = [
        alpha.tensor.as_flattened().to_vec(),
        beta.tensor.as_flattened().as_flattened().to_vec(),
        gamma
            .tensor
            .as_flattened()
            .as_flattened()
            .as_flattened()
            .to_vec(),
    ];
    let oracle = [0.001, 0.0005, 0.00025, 0.000125].map(|step| {
        let mut samples = HashMap::new();
        let calculate = |inputs: usize, cache: &mut _, dipole: &mut _| {
            let count = 3usize.pow(inputs as u32);
            let mut data = vec![0.0; 3 * count];
            for i in 0..count {
                let slots: Vec<_> = (0..inputs)
                    .rev()
                    .map(|x| i / 3usize.pow(x as u32) % 3)
                    .collect();
                let response = mixed_field_difference(&slots, step, cache, dipole);
                for (output, value) in response.into_iter().enumerate() {
                    data[output * count + i] = value;
                }
            }
            data
        };
        [1, 2, 3].map(|order| calculate(order, &mut samples, &mut dipole))
    });
    for (rank, (tensor, tolerance)) in analytic.iter().zip([8e-9, 2e-6, 3e-3]).enumerate() {
        let reference = oracle.each_ref().map(|point| &point[rank]);
        let raw = reference.map(|point| maximum(point.iter().zip(tensor).map(|(a, b)| a - b)));
        let extrapolated = |i: usize| {
            let (coarse, middle, fine) = (reference[1][i], reference[2][i], reference[3][i]);
            (64.0 * fine - 20.0 * middle + coarse) / 45.0
        };
        let fine = maximum(tensor.iter().enumerate().map(|(i, x)| x - extrapolated(i)));
        println!(
            "open post-SCF rank {}: raw errors {raw:?}, Richardson {fine:.9e}",
            rank + 2
        );
        assert!(raw[3] < raw[0] && fine < tolerance);
    }
}

#[test]
fn full_self_consistent_cpcmx_static_and_dynamic_optics_match_reconverged_fields() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).unwrap());
    let mut solvent =
        SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", CpcmxMode::SelfConsistent)
            .unwrap();
    solvent.grid_size = 110;
    let mut options = GeneratedScfOptions {
        solvation: Some(solvent),
        electric_field: Some(BIAS),
        ..Default::default()
    };
    options.scf.energy_tolerance = 1e-12;
    options.scf.density_tolerance = 1e-10;
    options.scf.residual_tolerance = 1e-10;
    for (label, central, multiplicity) in [("H2O", 8, 1), ("NH2", 7, 2)] {
        let molecule = Molecule::with_charge_and_multiplicity(
            [
                (central, [0.0, 0.0, 0.0]),
                (1, [1.46, 1.08, 0.0]),
                (1, [-1.43, 1.12, 0.03]),
            ]
            .into_iter()
            .map(|(atomic_number, position)| Atom {
                atomic_number,
                position,
            })
            .collect(),
            0,
            multiplicity,
        )
        .unwrap();
        let mut state = calculator
            .generate_scf_state(&molecule, options.clone())
            .unwrap();
        let reference = lower_orders(&mut state, &options);
        let static_beta = analytic_hyperpolarizability(&calculator, &molecule, &options).unwrap();
        assert_eq!(static_beta.tensor, reference[0].beta);
        let gamma = [
            static_second_hyperpolarizability(&calculator, &molecule, &options)
                .unwrap()
                .tensor,
            dynamic_gamma_from_state(
                &mut state,
                &options,
                &GammaFrequencies::dc_kerr(FREQUENCY),
                &DynamicGammaOptions::default(),
            )
            .unwrap()
            .tensor,
        ];
        // The smoothed hydrogen-bond term has a narrow charge scale. Use
        // a field ladder that lies inside its local Taylor regime.
        let oracle = [0.0002, 0.0001, 0.00005, 0.000025].map(|h| {
            let mut beta = [[[[0.0; 3]; 3]; 3]; 2];
            let mut gamma = [[[[[0.0; 3]; 3]; 3]; 3]; 2];
            for axis in 0..3 {
                let [plus, minus] = [h, -h].map(|step| {
                    let mut displaced = options.clone();
                    let mut field = BIAS;
                    field[axis] += step;
                    displaced.electric_field = Some(field);
                    let mut moved = calculator
                        .generate_scf_state(&molecule, displaced.clone())
                        .unwrap();
                    lower_orders(&mut moved, &displaced)
                });
                for mode in 0..=1 {
                    for a in 0..3 {
                        for b in 0..3 {
                            beta[mode][a][b][axis] =
                                (plus[mode].alpha[a][b] - minus[mode].alpha[a][b]) / (2.0 * h);
                            for c in 0..3 {
                                gamma[mode][a][b][c][axis] = (plus[mode].beta[a][b][c]
                                    - minus[mode].beta[a][b][c])
                                    / (2.0 * h);
                            }
                        }
                    }
                }
            }
            (beta, gamma)
        });
        for (mode, name) in ["static", "electro-optic/dc-Kerr"].into_iter().enumerate() {
            let actual_beta = reference[mode].beta.as_flattened().as_flattened();
            let actual_gamma = gamma[mode].as_flattened().as_flattened().as_flattened();
            check_refinement(
                &format!("{label} {name} beta"),
                actual_beta,
                oracle
                    .each_ref()
                    .map(|(beta, _)| beta[mode].as_flattened().as_flattened()),
            );
            check_refinement(
                &format!("{label} {name} gamma"),
                actual_gamma,
                oracle
                    .each_ref()
                    .map(|(_, gamma)| gamma[mode].as_flattened().as_flattened().as_flattened()),
            );
        }
        let mut conductor = options.clone();
        conductor.solvation.as_mut().unwrap().cpcmx = None;
        let electrostatic =
            static_second_hyperpolarizability(&calculator, &molecule, &conductor).unwrap();
        let restoring_change = maximum(
            gamma[0]
                .as_flattened()
                .as_flattened()
                .as_flattened()
                .iter()
                .zip(
                    electrostatic
                        .tensor
                        .as_flattened()
                        .as_flattened()
                        .as_flattened(),
                )
                .map(|(full, core)| full - core),
        );
        println!(
            "{label}: largest self-consistent restoration change in gamma {restoring_change:.8e} a.u."
        );
        assert!(restoring_change > 1e-3);

        let mut post_scf = options.clone();
        let restoring_options = post_scf.solvation.as_mut().unwrap().cpcmx.as_mut().unwrap();
        std::sync::Arc::make_mut(restoring_options).mode = CpcmxMode::PostScf;
        for error in [
            dynamic_first_hyperpolarizability(
                &calculator,
                &molecule,
                &post_scf,
                &BetaFrequencies::electro_optic(FREQUENCY),
                &DynamicBetaOptions::default(),
            )
            .unwrap_err(),
            dynamic_second_hyperpolarizability(
                &calculator,
                &molecule,
                &post_scf,
                &GammaFrequencies::dc_kerr(FREQUENCY),
                &DynamicGammaOptions::default(),
            )
            .unwrap_err(),
            field_difference_hyperpolarizability(&calculator, &molecule, &post_scf, 0.0001)
                .unwrap_err(),
        ] {
            assert!(matches!(error, gxtb_rs::GxtbError::NotImplemented { .. }));
            assert!(
                error
                    .to_string()
                    .contains("additive restoring free energy on the conductor density")
            );
        }
    }
}
