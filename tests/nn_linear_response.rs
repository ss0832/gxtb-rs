// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Linear response with an NN-xTB model at a fixed structure: frequency
//! dependence, damping, excitations with and without the Tamm–Dancoff
//! approximation, stability and the magnetizability. The network's shifts do
//! not depend on a field, but they enter every operator and kernel, and a
//! density head adds its own charge and spin response.
//!
//! The two blocks behind all of these are checked against differences: `A + B`
//! as the static polarizability (dipole in a finite field) and `A − B` as the
//! magnetizability (energy in a finite magnetic field). The other quantities
//! are then compared with their exact relations to these blocks.

mod nn_support;

use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::magnetic::{
    ExchangeAntisym, LondonPhaseModel, MagneticFieldRequest, MagneticModel,
    magnetizability_with_config,
};
use gxtb_rs::molecule::Molecule;
use gxtb_rs::nn::NnModel;
use gxtb_rs::response::dynamic_polarizability::{
    DynamicPolarizabilityOptions, dynamic_polarizability_with_damping,
    dynamic_polarizability_with_options, rpa_field_spectrum,
};
use gxtb_rs::response::{
    ResponseSolverConfig, StabilityChannel, StabilityOptions, TdMethod, TdOptions, TdSpin,
    excitations_from_state, stability_channel, static_polarizability_from_state,
};
use nn_support::*;
use std::sync::Arc;

fn models(molecule: &Molecule) -> [(&'static str, Arc<NnModel>); 2] {
    [
        ("shifts", model(molecule, 8, 0.7, &[])),
        (
            "shifts and density head",
            density_model(molecule, 8, 0.7, &[]),
        ),
    ]
}

fn molecules() -> [(&'static str, Molecule); 2] {
    [("closed shell", water()), ("doublet", amidogen())]
}

fn solver() -> ResponseSolverConfig {
    ResponseSolverConfig {
        tolerance: 1.0e-10,
        ..Default::default()
    }
}

fn largest(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

const FIELD: [f64; 3] = [0.48, -0.6, 0.64];

fn along(tensor: &[[f64; 3]; 3]) -> f64 {
    (0..3)
        .flat_map(|a| (0..3).map(move |b| (a, b)))
        .map(|(a, b)| FIELD[a] * tensor[a][b] * FIELD[b])
        .sum()
}

/// `α(ω)`, real and damped, against the static polarizability from the dipole
/// moment in a finite field and against the sum over the complete spectrum.
#[test]
fn the_polarizability_follows_the_spectrum_at_every_frequency() {
    for (name, molecule) in molecules() {
        let mut plain = calculator()
            .generate_scf_state(&molecule, options())
            .expect("state");
        let plain_static = along(
            &static_polarizability_from_state(&mut plain, &options())
                .expect("static")
                .tensor,
        );
        for (kind, model) in models(&molecule) {
            let options = fixed(&model, &molecule);
            let mut state = calculator()
                .generate_scf_state(&molecule, options.clone())
                .expect("state");
            let dipole = |t: f64| {
                let mut options = options.clone();
                options.electric_field = Some(FIELD.map(|x| t * x));
                let dipole = calculator()
                    .calculate_with_generated_scf(&molecule, options)
                    .expect("field")
                    .dipole
                    .expect("dipole");
                vec![(0..3).map(|a| FIELD[a] * dipole[a]).sum()]
            };
            let in_field = five_point(1.0e-3, dipole)[0];
            let dynamic = DynamicPolarizabilityOptions::default();
            let spectrum =
                rpa_field_spectrum(&mut state, &options, usize::MAX, &dynamic).expect("spectrum");
            assert!(spectrum.complete);
            let strengths: Vec<f64> = spectrum
                .moments
                .iter()
                .map(|m| (0..3).map(|a| FIELD[a] * m[a]).sum::<f64>().powi(2))
                .collect();
            // Real and imaginary part of Σ 2 ω_n |μ_n|² / (ω_n² − (ω + iγ)²).
            let sum = |omega: f64, gamma: f64| -> [f64; 2] {
                let mut total = [0.0; 2];
                for (&root, strength) in spectrum.omegas.iter().zip(&strengths) {
                    let (re, im) = (
                        root * root - omega * omega + gamma * gamma,
                        -2.0 * omega * gamma,
                    );
                    let scale = 2.0 * root * strength / (re * re + im * im);
                    total[0] += scale * re;
                    total[1] -= scale * im;
                }
                total
            };
            let lowest = spectrum.omegas[0];
            let omegas = [0.0, 0.3 * lowest, 0.8 * lowest, 1.3 * lowest];
            let values = dynamic_polarizability_with_options(
                &mut state,
                &options,
                &solver(),
                &omegas[..3],
                &dynamic,
            )
            .expect("dynamic");
            println!(
                "{name}, {kind}: static {:+.8} against {in_field:+.8}, plain g-xTB \
                 {plain_static:+.8}",
                along(&values[0].tensor)
            );
            assert!((along(&values[0].tensor) - in_field).abs() < 1.0e-6);
            assert!((plain_static - in_field).abs() > 1.0e-2);
            for value in &values {
                assert!(value.converged);
                let expected = sum(value.omega, 0.0)[0];
                assert!(
                    (along(&value.tensor) - expected).abs() < 1.0e-6 * expected.abs(),
                    "{name}, {kind}, {}: {} {expected}",
                    value.omega,
                    along(&value.tensor)
                );
            }
            for gamma in [0.004, 0.05] {
                let values = dynamic_polarizability_with_damping(
                    &mut state,
                    &options,
                    &solver(),
                    &omegas,
                    &dynamic,
                    gamma,
                )
                .expect("damped");
                for value in values {
                    let found = [
                        along(&value.tensor),
                        along(&value.tensor_imaginary.expect("imaginary part")),
                    ];
                    let expected = sum(value.omega, gamma);
                    assert!(
                        largest(&found, &expected) < 1.0e-6 * expected[0].abs().max(1.0),
                        "{name}, {kind}, {} + {gamma} i: {found:?} {expected:?}",
                        value.omega
                    );
                }
            }
        }
    }
}

/// `A − B` acts in an imaginary field only: the magnetizability against the
/// curvature of the energy in a finite magnetic field, closed and open shell.
#[test]
fn the_magnetizability_is_the_curvature_of_the_energy_in_a_field() {
    for (name, molecule) in molecules() {
        for (kind, model) in models(&molecule) {
            let options = fixed(&model, &molecule);
            let chi = |options: &GeneratedScfOptions| {
                let state = calculator()
                    .generate_scf_state(&molecule, options.clone())
                    .expect("state");
                let result = magnetizability_with_config(
                    &state,
                    options,
                    MagneticModel::LondonPhasePlusTmag,
                    ExchangeAntisym::production(),
                    &solver(),
                )
                .expect("magnetizability");
                assert!(result.converged);
                along(&result.chi)
            };
            let energy = |strength: f64| {
                let mut request = MagneticFieldRequest::new(FIELD.map(|v| strength * v));
                request.options.scf.energy_tolerance = 1.0e-13;
                request.options.scf.residual_tolerance = 1.0e-10;
                // The spin term is linear in |B| and no part of χ.
                request.options.include_spin_zeeman = false;
                let mut options = options.clone();
                options.magnetic_field = Some(request);
                calculator()
                    .calculate_with_generated_state(&molecule, options)
                    .expect("field")
                    .0
                    .energy
                    .total()
            };
            let middle = energy(0.0);
            let curvature = |h: f64| -(energy(h) + energy(-h) - 2.0 * middle) / (h * h);
            let (coarse, fine) = (curvature(0.2), curvature(0.1));
            let expected = fine + (fine - coarse) / 3.0;
            let (value, plain) = (chi(&options), chi(&nn_support::options()));
            println!(
                "{name}, {kind}: chi {value:+.8e} against {expected:+.8e}, plain {plain:+.8e}"
            );
            assert!((value - expected).abs() < 3.0e-5 * expected.abs());
            assert!((plain - expected).abs() > 3.0e-3 * expected.abs());
        }
    }
}

/// The electric polarizability in a finite magnetic field, for both London
/// phase models: the curvature of the energy in the electric field.
#[test]
fn the_polarizability_in_a_magnetic_field_is_the_curvature_of_the_energy() {
    for (name, molecule) in molecules() {
        for (kind, model) in models(&molecule) {
            for phase in [
                LondonPhaseModel::PairMidpoint,
                LondonPhaseModel::FullOperator,
            ] {
                let mut request = MagneticFieldRequest::new([0.4, -0.2, 0.6]);
                request.options.phase_model = phase;
                request.options.scf.energy_tolerance = 1.0e-13;
                request.options.scf.residual_tolerance = 1.0e-11;
                let mut options = fixed(&model, &molecule);
                options.include_derivative_buffers = false;
                options.magnetic_field = Some(request);
                let energy = |t: f64| {
                    let mut options = options.clone();
                    options.electric_field = Some(FIELD.map(|x| t * x));
                    let state = calculator()
                        .generate_scf_state(&molecule, options)
                        .expect("fields");
                    let field = state.magnetic_field.as_ref().expect("magnetic state");
                    assert!(field.converged, "{:?}", field.warnings);
                    field.energy()
                };
                let middle = energy(0.0);
                let curvature = |h: f64| -(energy(h) + energy(-h) - 2.0 * middle) / (h * h);
                let (coarse, fine) = (curvature(8.0e-3), curvature(4.0e-3));
                let expected = fine + (fine - coarse) / 3.0;
                let mut state = calculator()
                    .generate_scf_state(&molecule, options.clone())
                    .expect("state");
                let value = along(
                    &static_polarizability_from_state(&mut state, &options)
                        .expect("polarizability")
                        .tensor,
                );
                println!("{name}, {kind}, {phase:?}: {value:+.7} against {expected:+.7}");
                assert!((value - expected).abs() < 1.0e-5 * expected.abs());
            }
        }
    }
}

/// HeH⁺ has one occupied and one empty orbital, so every block is a number:
/// `ω² = (A + B)(A − B)` for Casida's equation, `ω = A` for Tamm–Dancoff, and
/// the eigenvalues of the stability problems are the blocks themselves. The
/// excitations take the orbital gap as `A − B`; the exchange of an imaginary
/// density enters the stability problem and, on request, `α(ω)`.
#[test]
fn two_orbitals_tie_excitations_and_stability_together() {
    let molecule = molecule(&[(2, [0.0, 0.0, 0.0]), (1, [0.3, 0.5, 1.4])], 1, 1);
    for (kind, model) in models(&molecule) {
        let options = fixed(&model, &molecule);
        let mut state = calculator()
            .generate_scf_state(&molecule, options.clone())
            .expect("state");
        let mut omega = |method, spin| {
            let td = TdOptions {
                n_states: 1,
                method,
                spin,
                tolerance: 1.0e-10,
                ..TdOptions::default()
            };
            excitations_from_state(&mut state, &options, &td)
                .expect("excitation")
                .states[0]
                .omega
        };
        let [singlet, triplet] = [TdSpin::Singlet, TdSpin::Triplet]
            .map(|spin| [omega(TdMethod::Rpa, spin), omega(TdMethod::Tda, spin)]);
        let mut lowest = |channel| {
            let stability = StabilityOptions {
                n_roots: 1,
                tolerance: 1.0e-10,
                ..StabilityOptions::default()
            };
            let report =
                stability_channel(&mut state, &options, channel, &stability).expect("stability");
            assert_eq!((report.n_occupied, report.n_virtual), (1, 1));
            report.lowest
        };
        let [charge, spin, complex] = [
            StabilityChannel::InternalReal,
            StabilityChannel::ExternalSpin,
            StabilityChannel::ExternalComplex,
        ]
        .map(&mut lowest);
        let energies = &state.scf.orbital_energies;
        let gap = energies[1] - energies[0];
        println!("{kind}: {singlet:?} {triplet:?} A+B {charge} {spin}, A-B {complex}, gap {gap}");
        for ([rpa, tda], sum) in [(singlet, charge), (triplet, spin)] {
            assert!((rpa * rpa - sum * gap).abs() < 1.0e-9, "{kind}");
            assert!((tda - 0.5 * (sum + gap)).abs() < 1.0e-9, "{kind}");
        }
        assert!((charge - spin).abs() > 1.0e-3 && (complex - gap).abs() > 1.0e-3);
        // And `A + B` is the one behind the static polarizability.
        let spectrum = rpa_field_spectrum(
            &mut state,
            &options,
            usize::MAX,
            &DynamicPolarizabilityOptions::default(),
        )
        .expect("spectrum");
        assert!((spectrum.omegas[0] - singlet[0]).abs() < 1.0e-9, "{kind}");
        let odd = dynamic_polarizability_with_options(
            &mut state,
            &options,
            &solver(),
            &[0.1],
            &DynamicPolarizabilityOptions {
                time_odd_exchange: true,
                ..Default::default()
            },
        )
        .expect("time-odd exchange");
        assert!((odd[0].lowest_excitation.powi(2) - charge * complex).abs() < 1.0e-8);
    }
}
