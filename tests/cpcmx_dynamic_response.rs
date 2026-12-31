// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Frequency-dependent response of post-SCF CPCM-X.
//!
//! The restoring free energy is additive on the driven conductor density. The
//! static limit is compared with the separate free-energy Taylor route, the
//! static-field legs with field differences of the next lower dynamic order,
//! and the lossless tensors with their overall permutation symmetry.

use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::dynamic_beta::{
    BetaFrequencies, DynamicBetaOptions, dynamic_beta_from_state,
};
use gxtb_rs::response::dynamic_hyperpolarizability::{
    DynamicGammaOptions, GammaFrequencies, dynamic_gamma_from_state,
};
use gxtb_rs::response::dynamic_polarizability::{
    DynamicPolarizabilityOptions, dynamic_polarizability, dynamic_polarizability_with_damping,
};
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::solvation::cpcmx::CpcmxMode;
use gxtb_rs::{Atom, GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Molecule, ParameterStore};

const PARAMETERS: &str = "data/parameters";

struct Case {
    calculator: GxtbCalculator,
    molecule: Molecule,
    options: GeneratedScfOptions,
}

/// Water or amidogen in a small bias that removes every symmetry zero.
fn case(central: u8, multiplicity: usize, kelvin: f64) -> Case {
    let atoms = [
        (central, [0.0, 0.0, 0.0]),
        (1, [1.46, 1.08, 0.0]),
        (1, [-1.43, 1.12, 0.03]),
    ]
    .map(|(atomic_number, position)| Atom {
        atomic_number,
        position,
    });
    let mut solvent =
        SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", CpcmxMode::PostScf).unwrap();
    solvent.grid_size = 110;
    let mut options = GeneratedScfOptions {
        include_derivative_buffers: false,
        solvation: Some(solvent),
        electric_field: Some([0.002, -0.001, 0.004]),
        ..Default::default()
    };
    if kelvin > 0.0 {
        options.scf.electronic_kt = Some(kelvin * gxtb_rs::scf::KT_PER_KELVIN);
    }
    options.scf.energy_tolerance = 1e-13;
    options.scf.density_tolerance = 1e-12;
    options.scf.residual_tolerance = 1e-12;
    Case {
        calculator: GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).unwrap()),
        molecule: Molecule::with_charge_and_multiplicity(atoms.to_vec(), 0, multiplicity as _)
            .unwrap(),
        options,
    }
}

impl Case {
    fn state(&self, shift: f64) -> (GeneratedScfState, GeneratedScfOptions) {
        let mut options = self.options.clone();
        options.electric_field.as_mut().unwrap()[1] += shift;
        let state = self
            .calculator
            .generate_scf_state(&self.molecule, options.clone())
            .unwrap();
        assert!(state.scc_converged);
        (state, options)
    }

    fn alpha(&self, shift: f64, omega: f64) -> Vec<f64> {
        let (mut state, options) = self.state(shift);
        dynamic_polarizability(&mut state, &options, &ResponseSolverConfig::default(), &[omega])
            .unwrap()[0]
            .tensor
            .as_flattened()
            .to_vec()
    }

    fn beta(&self, shift: f64, frequencies: &BetaFrequencies) -> Vec<f64> {
        let (mut state, options) = self.state(shift);
        let result =
            dynamic_beta_from_state(&mut state, &options, frequencies, &Default::default())
                .unwrap();
        assert!(result.converged);
        assert!(result.overall_permutation_residual <= 1e-7);
        result.tensor.as_flattened().as_flattened().to_vec()
    }

    fn gamma(&self, frequencies: &GammaFrequencies) -> (Vec<f64>, f64) {
        let (mut state, options) = self.state(0.0);
        let result =
            dynamic_gamma_from_state(&mut state, &options, frequencies, &Default::default())
                .unwrap();
        assert!(result.converged);
        (
            result
                .tensor
                .as_flattened()
                .as_flattened()
                .as_flattened()
                .to_vec(),
            result.overall_permutation_residual,
        )
    }
}

fn compare(label: &str, value: &[f64], reference: &[f64], tolerance: f64) {
    assert_eq!(value.len(), reference.len());
    let scale = reference.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let error = value
        .iter()
        .zip(reference)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    println!("{label}: max |delta| {error:.3e} on {scale:.3e}");
    assert!(scale > 1e-3, "{label}: vacuous");
    assert!(error <= tolerance * scale, "{label}: {error:e} on {scale:e}");
}

/// The dispersion is quadratic in the frequency, so a tiny frequency must
/// return the static tensor of the separate free-energy route.
fn static_limit(central: u8, multiplicity: usize) {
    let case = case(central, multiplicity, 0.0);
    let omega = 2e-5;
    compare("alpha limit", &case.alpha(0.0, omega), &case.alpha(0.0, 0.0), 1e-7);
    compare(
        "beta limit",
        &case.beta(0.0, &BetaFrequencies::electro_optic(omega)),
        &case.beta(0.0, &BetaFrequencies::static_limit()),
        1e-6,
    );
    compare(
        "gamma limit",
        &case.gamma(&GammaFrequencies::dc_kerr(omega)).0,
        &case.gamma(&GammaFrequencies::static_limit()).0,
        1e-6,
    );
}

#[test]
fn the_closed_shell_tends_to_the_static_free_energy_derivative() {
    static_limit(8, 1);
}

#[test]
fn the_open_shell_tends_to_the_static_free_energy_derivative() {
    static_limit(7, 2);
}

/// A static input leg is a field derivative of the lower dynamic tensor.
fn static_legs(central: u8, multiplicity: usize) {
    let case = case(central, multiplicity, 0.0);
    let omega = 0.04;
    // The restoring free energy varies on a short scale in the charges, so
    // the field steps are small and the h^4 error is removed as well.
    let richardson = |sample: &dyn Fn(f64) -> Vec<f64>| {
        let [coarse, middle, fine] = [5e-4, 2.5e-4, 1.25e-4].map(|h| -> Vec<f64> {
            sample(h)
                .iter()
                .zip(sample(-h))
                .map(|(plus, minus)| (plus - minus) / (2.0 * h))
                .collect()
        });
        (0..fine.len())
            .map(|i| (64.0 * fine[i] - 20.0 * middle[i] + coarse[i]) / 45.0)
            .collect::<Vec<f64>>()
    };
    // beta(-w; w, 0): the last axis is the static one.
    let electro_optic = BetaFrequencies::electro_optic(omega);
    let beta = case.beta(0.0, &electro_optic);
    let selected: Vec<f64> = (0..9).map(|pair| beta[3 * pair + 1]).collect();
    compare(
        "beta(-w;w,0) against d alpha(w)/dF",
        &selected,
        &richardson(&|h| case.alpha(h, omega)),
        1e-6,
    );
    let (gamma, residual) = case.gamma(&GammaFrequencies::dc_kerr(omega));
    assert!(residual <= 1e-7, "{residual:e}");
    let selected: Vec<f64> = (0..27).map(|triple| gamma[3 * triple + 1]).collect();
    compare(
        "gamma(-w;w,0,0) against d beta(-w;w,0)/dF",
        &selected,
        &richardson(&|h| case.beta(h, &electro_optic)),
        1e-6,
    );
}

#[test]
fn closed_shell_static_legs_are_field_derivatives() {
    static_legs(8, 1);
}

#[test]
fn open_shell_static_legs_are_field_derivatives() {
    static_legs(7, 2);
}

/// Exchanging the output with an input of the same signed frequency leaves
/// a lossless tensor unchanged. The output leg contracts the final density
/// and the inputs enter the solves, so the symmetry is not built in.
#[test]
fn lossless_tensors_keep_the_overall_permutation_symmetry() {
    for (central, multiplicity, kelvin) in [(8, 1, 0.0), (7, 2, 0.0), (8, 1, 15_000.0)] {
        let case = case(central, multiplicity, kelvin);
        // The doublet and the hot ensemble have excitations near 0.03 Eh, and
        // the Kerr process combines two input frequencies.
        let omega = if multiplicity == 1 && kelvin == 0.0 { 0.03 } else { 0.008 };
        for frequencies in [
            GammaFrequencies::optical_kerr(omega),
            GammaFrequencies::dc_kerr(omega),
        ] {
            let (tensor, residual) = case.gamma(&frequencies);
            let scale = tensor.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            println!("Z={central} T={kelvin} gamma residual {residual:.3e} on {scale:.3e}");
            assert!(residual <= 1e-6, "{residual:e}");
        }
        case.beta(0.0, &BetaFrequencies::electro_optic(omega));
    }
}

/// `alpha(z)` is even and analytic, so `[alpha(h) + alpha(i h)] / 2` leaves
/// `alpha(0)` with an `h^4` error, removed by a second step. The first sample
/// is lossless and the second purely damped.
#[test]
fn the_damped_response_continues_the_lossless_one() {
    for (central, multiplicity) in [(8, 1), (7, 2)] {
        let case = case(central, multiplicity, 0.0);
        let (mut state, options) = case.state(0.0);
        let solver = ResponseSolverConfig::default();
        let h = 4e-3;
        // One list with static, driven and repeated entries keeps its order.
        let omegas = [h, 0.0, h, 0.5 * h];
        let lossless = dynamic_polarizability(&mut state, &options, &solver, &omegas).unwrap();
        assert_eq!(lossless.iter().map(|entry| entry.omega).collect::<Vec<_>>(), omegas);
        assert_eq!(lossless[0].tensor, lossless[2].tensor);
        let mut mean = |width: f64, partner: usize| -> Vec<f64> {
            let damped = dynamic_polarizability_with_damping(
                &mut state,
                &options,
                &solver,
                &[0.0],
                &DynamicPolarizabilityOptions::default(),
                width,
            )
            .unwrap();
            let absorption = damped[0].tensor_imaginary.unwrap();
            assert!(absorption.as_flattened().iter().all(|x| x.abs() < 1e-7));
            lossless[partner]
                .tensor
                .as_flattened()
                .iter()
                .zip(damped[0].tensor.as_flattened())
                .map(|(a, b)| 0.5 * (a + b))
                .collect()
        };
        let (coarse, fine) = (mean(h, 0), mean(0.5 * h, 3));
        let limit: Vec<f64> =
            fine.iter().zip(&coarse).map(|(f, c)| (16.0 * f - c) / 15.0).collect();
        compare("damped continuation", &limit, lossless[1].tensor.as_flattened(), 1e-8);
    }
}

/// The additive term reaches the damped nonlinear tensors: a vanishing width
/// returns the lossless values.
#[test]
fn a_vanishing_width_returns_the_lossless_nonlinear_response() {
    let case = case(8, 1, 0.0);
    let (mut state, options) = case.state(0.0);
    let width = Some(1e-7);
    let beta = dynamic_beta_from_state(
        &mut state,
        &options,
        &BetaFrequencies::electro_optic(0.03),
        &DynamicBetaOptions {
            damping: width,
            ..Default::default()
        },
    )
    .unwrap();
    compare(
        "beta width limit",
        beta.tensor.as_flattened().as_flattened(),
        &case.beta(0.0, &BetaFrequencies::electro_optic(0.03)),
        1e-6,
    );
    let gamma = dynamic_gamma_from_state(
        &mut state,
        &options,
        &GammaFrequencies::dc_kerr(0.03),
        &DynamicGammaOptions {
            damping: width,
            ..Default::default()
        },
    )
    .unwrap();
    compare(
        "gamma width limit",
        gamma.tensor.as_flattened().as_flattened().as_flattened(),
        &case.gamma(&GammaFrequencies::dc_kerr(0.03)).0,
        1e-6,
    );
}
