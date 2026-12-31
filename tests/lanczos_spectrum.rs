// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The Lanczos spectrum against the routes that do not use it: the complete
//! set of excitations, the solve per frequency, and the relations that
//! causality and passivity put on any polarizability (dispersion relations,
//! the first moment, monotonic approach to the static value). For plain
//! g-xTB and for NN-xTB models with and without a density head, closed and
//! open shells.

mod nn_support;

use gxtb_rs::integrals::{GeneratedScfOptions, GeneratedScfState};
use gxtb_rs::molecule::Molecule;
use gxtb_rs::response::dynamic_polarizability::{
    DynamicPolarizabilityOptions, dynamic_polarizability_with_damping, rpa_field_spectrum,
};
use gxtb_rs::response::{
    LanczosSpectrum, LanczosSpectrumOptions, ResponseSolverConfig, lanczos_spectrum,
    static_polarizability_from_state,
};
use nn_support::*;
use std::f64::consts::PI;

type Tensor = [[f64; 3]; 3];

fn systems() -> Vec<(String, Molecule, GeneratedScfOptions)> {
    let mut out = Vec::new();
    for (name, molecule) in [("closed shell", water()), ("doublet", amidogen())] {
        let shifts = model(&molecule, 8, 0.7, &[]);
        let head = density_model(&molecule, 8, 0.7, &[]);
        for (kind, options) in [
            ("g-xTB", options()),
            ("shifts", fixed(&shifts, &molecule)),
            ("shifts and density head", fixed(&head, &molecule)),
        ] {
            out.push((format!("{name}, {kind}"), molecule.clone(), options));
        }
    }
    out
}

fn state(molecule: &Molecule, options: &GeneratedScfOptions) -> GeneratedScfState {
    calculator()
        .generate_scf_state(molecule, options.clone())
        .expect("state")
}

fn largest(a: &Tensor, b: &Tensor) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn run(
    state: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    frequencies: &[(f64, f64)],
    vectors: usize,
    tolerance: f64,
) -> LanczosSpectrum {
    lanczos_spectrum(
        state,
        options,
        frequencies,
        &LanczosSpectrumOptions {
            vectors,
            tolerance,
            ..Default::default()
        },
    )
    .expect("spectrum")
}

/// `Σ_n 2 ω_n μ_n μ_n / (ω_n² − z²)` over the complete spectrum.
fn over_states(omegas: &[f64], moments: &[[f64; 3]], omega: f64, gamma: f64) -> [Tensor; 2] {
    let mut out = [[[0.0; 3]; 3]; 2];
    for (&root, moment) in omegas.iter().zip(moments) {
        let (re, im) = (
            root * root - omega * omega + gamma * gamma,
            -2.0 * omega * gamma,
        );
        let scale = 2.0 * root / (re * re + im * im);
        for a in 0..3 {
            for b in 0..3 {
                out[0][a][b] += scale * re * moment[a] * moment[b];
                out[1][a][b] -= scale * im * moment[a] * moment[b];
            }
        }
    }
    out
}

const PROBES: [(f64, f64); 7] = [
    (0.0, 0.0),
    (0.1, 0.0),
    (0.0, 0.05),
    (0.35, 0.01),
    (0.62, 0.02),
    (1.1, 0.02),
    (2.5, 0.1),
];

/// With the whole space the spectrum is exact at every frequency and width;
/// stopped by its residual it is as good as the residual says.
#[test]
fn the_spectrum_is_that_of_the_complete_set_of_excitations() {
    for (name, molecule, options) in systems() {
        let mut state = state(&molecule, &options);
        let reference = rpa_field_spectrum(
            &mut state,
            &options,
            usize::MAX,
            &DynamicPolarizabilityOptions::default(),
        )
        .expect("excitations");
        assert!(reference.complete);
        let whole = run(&mut state, &options, &PROBES, usize::MAX, 1.0e-30);
        assert!(whole.converged && whole.vectors <= whole.dimension);
        assert_eq!(whole.dimension, reference.dimension);
        let mut worst = 0.0f64;
        for (omega, gamma) in PROBES {
            let value = whole.polarizability(omega, gamma).expect("value");
            let expected = over_states(&reference.omegas, &reference.moments, omega, gamma);
            for (value, expected) in value.iter().zip(&expected) {
                worst = worst.max(largest(value, expected));
            }
        }
        println!(
            "{name}: {} vectors of {}, error {worst:.2e}",
            whole.vectors, whole.dimension
        );
        assert!(worst < 1.0e-8, "{name}");
        for tolerance in [1.0e-2, 1.0e-4, 1.0e-6] {
            let short = run(&mut state, &options, &PROBES, usize::MAX, tolerance);
            assert!(short.converged && short.residual <= tolerance);
            for (omega, gamma) in PROBES {
                let value = short.polarizability(omega, gamma).expect("value");
                let expected = over_states(&reference.omegas, &reference.moments, omega, gamma);
                // |δα| ≤ ‖V‖² ‖(KD − z²)⁻¹‖ residual, the norms of order one.
                for (value, expected) in value.iter().zip(&expected) {
                    let error = largest(value, expected);
                    assert!(error < 1.0e3 * tolerance, "{name} {omega} {gamma}: {error:e}");
                }
            }
        }
    }
}

/// The time-odd exchange kernel enters `A − B`; the undamped solve per
/// frequency is the reference.
#[test]
fn the_time_odd_exchange_enters_as_in_the_solve_per_frequency() {
    for (name, molecule, options) in systems() {
        let mut state = state(&molecule, &options);
        let dynamic = DynamicPolarizabilityOptions {
            time_odd_exchange: true,
            ..Default::default()
        };
        let solved = gxtb_rs::response::dynamic_polarizability::dynamic_polarizability_with_options(
            &mut state,
            &options,
            &ResponseSolverConfig {
                tolerance: 1.0e-10,
                ..Default::default()
            },
            &[0.03, 0.06],
            &dynamic,
        )
        .expect("solved");
        let [with, without] = [true, false].map(|time_odd_exchange| {
            lanczos_spectrum(
                &mut state,
                &options,
                &[(0.03, 0.0), (0.06, 0.0)],
                &LanczosSpectrumOptions {
                    tolerance: 1.0e-10,
                    time_odd_exchange,
                    ..Default::default()
                },
            )
            .expect("spectrum")
        });
        let mut effect = 0.0f64;
        for entry in &solved {
            let [value, _] = with.polarizability(entry.omega, 0.0).expect("value");
            let [plain, _] = without.polarizability(entry.omega, 0.0).expect("value");
            let error = largest(&value, &entry.tensor);
            assert!(error < 1.0e-7, "{name} {}: {error:e}", entry.omega);
            effect = effect.max(largest(&plain, &entry.tensor));
        }
        println!("{name}: time-odd exchange changes the polarizability by {effect:.2e}");
        assert!(effect > 1.0e-5, "{name}");
    }
}

/// The first moment is exact from the first vectors on, the static
/// polarizability rises monotonically towards its value, and every pole
/// carries a nonnegative weight, whatever the number of vectors.
#[test]
fn every_truncation_keeps_the_first_moment_and_bounds_the_static_value() {
    for (name, molecule, options) in systems() {
        let mut state = state(&molecule, &options);
        let reference = rpa_field_spectrum(
            &mut state,
            &options,
            usize::MAX,
            &DynamicPolarizabilityOptions::default(),
        )
        .expect("excitations");
        let mut first = [[0.0; 3]; 3];
        for (omega, moment) in reference.omegas.iter().zip(&reference.moments) {
            for a in 0..3 {
                for b in 0..3 {
                    first[a][b] += 2.0 * omega * moment[a] * moment[b];
                }
            }
        }
        let exact = static_polarizability_from_state(&mut state, &options)
            .expect("static")
            .tensor;
        let mut before = [0.0; 3];
        let mut gaps = Vec::new();
        for vectors in 3..=reference.dimension {
            let spectrum = run(&mut state, &options, &[(0.0, 0.0)], vectors, 1.0e-30);
            let moment = spectrum.moment(0);
            assert!(
                largest(&moment, &first) < 1.0e-8,
                "{name}, {vectors} vectors: {moment:?} is not {first:?}"
            );
            let value = spectrum.moment(-1);
            for axis in 0..3 {
                assert!(value[axis][axis] >= before[axis] - 1.0e-9, "{name} {vectors}");
                assert!(value[axis][axis] <= exact[axis][axis] + 1.0e-6, "{name} {vectors}");
                before[axis] = value[axis][axis];
            }
            gaps.push((0..3).map(|k| exact[k][k] - value[k][k]).sum::<f64>());
            if spectrum.vectors < vectors {
                break;
            }
        }
        println!("{name}: distance from the static value {gaps:?}");
        assert!(gaps[0] > 1.0e-2 && *gaps.last().expect("runs") < 1.0e-6, "{name}");
    }
}

/// The damped response of the solve per frequency, which knows nothing of
/// poles, is analytic in the upper half plane: its real part follows from its
/// imaginary part, its first moment is the Lanczos space's, and it is
/// passive.
///
/// `ω = s tan(φ/2)` maps the real axis to the unit circle and the upper half
/// plane into it, so `α(ω + iγ) = Σ_n c_n e^{inφ}` with `n ≥ 0`: the sine
/// series of the imaginary part gives the cosine series of the real part.
#[test]
fn the_damped_response_obeys_the_dispersion_relations_and_the_first_moment() {
    const N: usize = 160;
    const GAMMA: f64 = 0.15;
    const SCALE: f64 = 1.0;
    for (name, molecule, options) in systems() {
        let mut state = state(&molecule, &options);
        let first = run(&mut state, &options, &[(0.0, 0.0)], 3, 1.0e-30).moment(0);
        // φ_j = π j / N; φ = π is ω = ∞, where the response vanishes.
        let omegas: Vec<f64> = (0..N)
            .map(|j| SCALE * (0.5 * PI * j as f64 / N as f64).tan())
            .collect();
        let solved = dynamic_polarizability_with_damping(
            &mut state,
            &options,
            &ResponseSolverConfig {
                tolerance: 1.0e-11,
                ..Default::default()
            },
            &omegas,
            &DynamicPolarizabilityOptions::default(),
            GAMMA,
        )
        .expect("damped");
        let mean = |tensor: &Tensor| (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0;
        let real: Vec<f64> = solved.iter().map(|entry| mean(&entry.tensor)).collect();
        let imaginary: Vec<f64> = solved
            .iter()
            .map(|entry| mean(entry.tensor_imaginary.as_ref().expect("imaginary part")))
            .collect();
        let angle = |j: usize, n: usize| PI * (j * n % (2 * N)) as f64 / N as f64;
        let series: Vec<f64> = (1..N)
            .map(|n| {
                2.0 / N as f64
                    * (1..N)
                        .map(|j| imaginary[j] * angle(j, n).sin())
                        .sum::<f64>()
            })
            .collect();
        // α(∞) = 0 fixes the constant.
        let constant: f64 = -series
            .iter()
            .enumerate()
            .map(|(n, c)| if n % 2 == 0 { -c } else { *c })
            .sum::<f64>();
        let mut worst = 0.0f64;
        for j in 0..N {
            let value = constant
                + series
                    .iter()
                    .enumerate()
                    .map(|(n, c)| c * angle(j, n + 1).cos())
                    .sum::<f64>();
            worst = worst.max((value - real[j]).abs());
        }
        // ∫₀^∞ ω Im α(ω + iγ) dω = π/2 Σ f_n for every width, the trapezoidal
        // rule in φ; at φ = π the integrand has the limit γ Σ f_n.
        let integrand = |j: usize| {
            let half = 0.5 * PI * j as f64 / N as f64;
            omegas[j] * imaginary[j] * 0.5 * SCALE / half.cos().powi(2)
        };
        let limit = GAMMA * mean(&first) / SCALE;
        let integral =
            PI / N as f64 * ((1..N).map(integrand).sum::<f64>() + 0.5 * limit);
        let expected = 0.5 * PI * mean(&first);
        println!(
            "{name}: dispersion relation {worst:.2e} of {:.2e}, first moment {integral:.8} \
             against {expected:.8}",
            real[0]
        );
        assert!(worst < 1.0e-6 * real[0], "{name}");
        assert!((integral - expected).abs() < 1.0e-6 * expected, "{name}");
        // Im z α(z) of a passive response is nonnegative; along the axes.
        for (omega, entry) in omegas.iter().zip(&solved) {
            let im = entry.tensor_imaginary.as_ref().expect("imaginary part");
            for axis in 0..3 {
                let value = omega * im[axis][axis] + GAMMA * entry.tensor[axis][axis];
                assert!(value > 0.0, "{name} {omega} {axis}: {value}");
            }
        }
    }
}

/// The cross section is nowhere negative and integrates to `2π² Σ f̄ / c`,
/// `f̄` the mean over the axes.
#[test]
fn the_cross_section_is_the_absorptive_part() {
    let molecule = water();
    let options = options();
    let mut state = state(&molecule, &options);
    let gamma = 0.02;
    let frequencies: Vec<(f64, f64)> = (0..4000).map(|k| (0.0025 * k as f64, gamma)).collect();
    let spectrum = run(&mut state, &options, &frequencies, usize::MAX, 1.0e-8);
    let total: f64 = frequencies
        .iter()
        .map(|&(omega, gamma)| {
            let value = spectrum.cross_section(omega, gamma).expect("section");
            assert!(value >= 0.0);
            0.0025 * value
        })
        .sum();
    let first = spectrum.moment(0);
    let mean = (first[0][0] + first[1][1] + first[2][2]) / 3.0;
    let expected = 2.0 * PI * PI * mean / 137.035999;
    println!("cross section {total:.6} against {expected:.6}");
    // Beyond ω = 10, ω Im α(ω + iγ) = 2γ Σf/ω²: 4γ/(π·10) of the whole.
    let tail = 4.0 * gamma / (PI * 10.0);
    assert!((total / expected - 1.0 + tail).abs() < 1.0e-4);
}
