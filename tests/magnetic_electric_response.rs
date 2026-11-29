// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::magnetic::{
    ComplexMatrix, FullOperatorBlocks, LondonPhase, LondonPhaseModel, MagneticFieldRequest,
};
use gxtb_rs::periodic::complex::generalized_hermitian_eigen;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::polarizability::{
    static_polarizability_and_response, static_polarizability_from_state,
    static_polarizability_with_config,
};
use gxtb_rs::{
    CoordinateUnit, GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Molecule,
    ParameterStore,
};

fn electronic_energy(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    electric: [f64; 3],
) -> f64 {
    let mut displaced = options.clone();
    displaced.electric_field = Some(electric);
    let evaluated = calculator.generate_scf_state(molecule, displaced).unwrap();
    field_free_energy(&evaluated, options)
}

fn field_free_energy(state: &GeneratedScfState, options: &GeneratedScfOptions) -> f64 {
    let field = state.magnetic_field.as_ref().unwrap();
    assert!(field.converged, "{:?}", field.warnings);
    let request = options.magnetic_field.as_ref().unwrap();
    let kt = request.options.scf.electronic_kt;
    if kt == 0. {
        return field.energy();
    }

    // The entropy belongs to the density at which the finite-field energy
    // was evaluated. Read its natural occupations independently by solving
    // S P S c = f S c in the London metric.
    let phase = LondonPhase::new(
        &state.scc_potential,
        request.field,
        request.options.phase_model,
    )
    .unwrap();
    let overlap = match request.options.phase_model {
        LondonPhaseModel::PairMidpoint => phase.apply(&state.overlap),
        LondonPhaseModel::FullOperator => {
            let blocks = FullOperatorBlocks::build(state, options, request.field).unwrap();
            phase.apply_complex(&blocks.overlap)
        }
    };
    let entropy = |density: &ComplexMatrix, weight: f64, electrons: usize| {
        let weighted = overlap.mul(density).unwrap().mul(&overlap).unwrap();
        let levels = generalized_hermitian_eigen(&weighted.to_faer(), &overlap.to_faer()).unwrap();
        let count: f64 = levels.values.iter().sum();
        assert!(
            (count - electrons as f64).abs() < 2e-12,
            "fixed count {count} != {electrons}"
        );
        weight
            * levels
                .values
                .into_iter()
                .map(|value| {
                    let f = value / weight;
                    assert!((-1e-10..=1. + 1e-10).contains(&f));
                    if f > 0. && f < 1. {
                        f * f.ln() + (1. - f) * (-f).ln_1p()
                    } else {
                        0.
                    }
                })
                .sum::<f64>()
    };
    let minus_entropy = match &field.spin {
        Some(spin) => {
            entropy(&spin.alpha_density, 1., spin.alpha_electrons)
                + entropy(&spin.beta_density, 1., spin.beta_electrons)
        }
        None => entropy(
            &field.density,
            2.,
            state.electronic_state.electron_count.unwrap(),
        ),
    };
    field.energy() + kt * minus_entropy
}

fn energy_curvatures(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    base: f64,
    h: f64,
) -> Vec<f64> {
    let mut results = Vec::new();
    for i in 0..3 {
        let mut electronic = [0.; 3];
        electronic[i] = h;
        let positive = electronic_energy(calculator, molecule, options, electronic);
        electronic[i] = -h;
        let negative = electronic_energy(calculator, molecule, options, electronic);
        results.push(-((positive - base) + (negative - base)) / h.powi(2));
        for j in i + 1..3 {
            let mut mixed = 0.;
            for si in [-1., 1.] {
                for sj in [-1., 1.] {
                    electronic[i] = si * h;
                    electronic[j] = sj * h;
                    mixed += si
                        * sj
                        * (electronic_energy(calculator, molecule, options, electronic) - base);
                }
            }
            results.push(-mixed / (4. * h.powi(2)));
            electronic[j] = 0.;
        }
    }
    results
}

fn controls(phase: LondonPhaseModel) -> GeneratedScfOptions {
    let mut request = MagneticFieldRequest::new([2., -1., 3.]);
    request.options.phase_model = phase;
    request.options.include_zero_field_reference = false;
    request.options.scf.residual_tolerance = 1e-10;
    request.options.scf.energy_tolerance = 1e-12;
    GeneratedScfOptions {
        include_derivative_buffers: false,
        include_aes: phase != LondonPhaseModel::FullOperator,
        include_h0_anisotropy: phase != LondonPhaseModel::FullOperator,
        magnetic_field: Some(request),
        ..GeneratedScfOptions::default()
    }
}

#[test]
fn pair_phase_magnetic_polarizability_matches_energy_curvatures() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let water = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
    let cation = Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).unwrap();
    for (name, molecule) in [("restricted", &water), ("unrestricted", &cation)] {
        check_energy_curvatures(&calculator, molecule, LondonPhaseModel::PairMidpoint, name);
    }
}

#[test]
fn full_london_magnetic_polarizability_matches_energy_curvatures() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let water = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
    check_energy_curvatures(
        &calculator,
        &water,
        LondonPhaseModel::FullOperator,
        "full London",
    );
}

#[test]
fn full_london_with_aes_matches_energy_curvatures() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let water = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
    let mut options = controls(LondonPhaseModel::FullOperator);
    options.include_aes = true;
    options.include_h0_anisotropy = true;
    check_energy_curvatures_with_options(&calculator, &water, &options, "full London with AES");
}

#[test]
fn full_london_open_shell_with_aes_matches_energy_curvatures() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let water = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
    let cation = Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).unwrap();
    let mut options = controls(LondonPhaseModel::FullOperator);
    options.include_aes = true;
    options.include_h0_anisotropy = true;
    check_energy_curvatures_with_options(&calculator, &cation, &options, "full London open shell");
}

fn check_energy_curvatures(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    phase: LondonPhaseModel,
    name: &str,
) {
    let options = controls(phase);
    check_energy_curvatures_with_options(calculator, molecule, &options, name);
}

fn check_energy_curvatures_with_options(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    name: &str,
) {
    let mut state = calculator
        .generate_scf_state(molecule, options.clone())
        .unwrap();
    let actual = static_polarizability_from_state(&mut state, options).unwrap();
    assert!(actual.converged, "{name}: {:?}", actual.warnings);
    let request_error = static_polarizability_and_response(&mut state, options).unwrap_err();
    assert!(
        request_error
            .to_string()
            .contains("orbital-amplitude export")
    );

    let alpha = actual.tensor;
    let base = state.magnetic_field.as_ref().unwrap().energy();
    let mut coarse = None;
    let mut last_error = f64::INFINITY;
    let observed = [
        alpha[0][0],
        alpha[0][1],
        alpha[0][2],
        alpha[1][1],
        alpha[1][2],
        alpha[2][2],
    ];
    for h in [0.012, 0.006, 0.003, 0.0015] {
        let fine = energy_curvatures(calculator, molecule, options, base, h);
        if let Some(previous) = coarse {
            let extrapolation: Vec<_> = fine
                .iter()
                .zip(previous)
                .map(|(f, c): (&f64, f64)| (4. * f - c) / 3.)
                .collect();
            last_error = extrapolation
                .iter()
                .zip(observed)
                .map(|(reference, actual)| (reference - actual).abs())
                .fold(0., f64::max);
            println!("{name} at h={h:.4}: {extrapolation:?}; max error {last_error:.3e}");
        }
        coarse = Some(fine);
    }
    assert!(
        last_error < 2.5e-6,
        "{name}: {observed:?}, max error {last_error:.3e}"
    );
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (alpha[i][j] - alpha[j][i]).abs() < 5e-9,
                "{name}: {alpha:?}"
            );
        }
    }
    assert!(alpha[0][2].abs() > 1e-5, "{name}: {alpha:?}");
    let capped = static_polarizability_with_config(
        &mut state,
        options,
        &ResponseSolverConfig {
            max_iterations: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!capped.converged, "{name}: capped response accepted");
    assert!(capped.max_cg_residual > actual.max_cg_residual);
}

#[test]
fn fractionally_occupied_magnetic_state_matches_the_free_energy_curvature() {
    check_free_energy_curvatures(LondonPhaseModel::PairMidpoint);
}

#[test]
fn fractionally_occupied_full_london_matches_the_free_energy_curvature() {
    check_free_energy_curvatures(LondonPhaseModel::FullOperator);
}

fn check_free_energy_curvatures(phase: LondonPhaseModel) {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let water = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
    let cation = Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).unwrap();
    let mut options = controls(phase);
    options.include_aes = true;
    options.include_h0_anisotropy = true;
    let kt = 0.18;
    options
        .magnetic_field
        .as_mut()
        .unwrap()
        .options
        .scf
        .electronic_kt = kt;
    for molecule in [&water, &cation] {
        let mut state = calculator
            .generate_scf_state(molecule, options.clone())
            .unwrap();
        let response = static_polarizability_from_state(&mut state, &options).unwrap();
        assert!(response.converged, "{:?}", response.warnings);
        let field = state.magnetic_field.as_ref().unwrap();
        let count = state.electronic_state.electron_count.unwrap();
        let (levels, occupied) = match &field.spin {
            Some(spin) => (&spin.alpha_orbital_energies, spin.alpha_electrons as f64),
            None => (&field.orbital_energies, count as f64 * 0.5),
        };
        let filling = gxtb_rs::scf::fermi_occupations(levels, occupied, kt);
        assert!(filling.iter().any(|&f| (1e-3..=1. - 1e-3).contains(&f)));
        let base = field_free_energy(&state, &options);
        let a = response.tensor;
        let actual = [a[0][0], a[0][1], a[0][2], a[1][1], a[1][2], a[2][2]];
        let mut previous = None;
        let mut max_error = f64::INFINITY;
        for h in [0.006, 0.003, 0.0015, 0.00075] {
            let fine = energy_curvatures(&calculator, molecule, &options, base, h);
            if let Some(coarse) = previous {
                max_error = fine
                    .iter()
                    .zip(coarse)
                    .zip(actual)
                    .map(|((f, c), alpha): ((&f64, f64), f64)| ((4. * f - c) / 3. - alpha).abs())
                    .fold(0., f64::max);
                println!(
                    "{phase:?}, electrons={count}, kT={kt}, h={h}: max alpha error {max_error:.3e}"
                );
            }
            previous = Some(fine);
        }
        assert!(max_error < 3e-6, "{actual:?}: {max_error:.3e}");
    }
}
