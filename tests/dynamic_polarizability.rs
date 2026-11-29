// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §10 (dynamic polarizability) gates for the off-resonant `α(ω)`.
//!
//! The decisive one is (b): the paired `(A+B)/(A−B)` reduction and two
//! independent shifted solves agree at `ω = 0` and differ everywhere else, so
//! only a frequency-resolved identity can tell them apart. The sum over ALL
//! RPA states
//!
//! ```text
//!   α_λκ(ω) = 2 Σ_I ω_I μ^λ_I μ^κ_I / (ω_I² − ω²)
//! ```
//!
//! is exact once the spectrum is complete (asserted, not assumed), and it is
//! produced by a completely different machine — a Davidson diagonalization of
//! Casida's `Ω` — than the PCG paired solve it checks.
//!
//! Nothing here symmetrizes: `α_λκ = α_κλ` is an identity of the
//! formulation, so it is ASSERTED on the tensor as returned (design §15).

use gxtb_rs::error::GxtbError;
use gxtb_rs::integrals::GeneratedScfState;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::dynamic_polarizability::{
    DynamicPolarizability, DynamicPolarizabilityOptions, dynamic_polarizability,
    dynamic_polarizability_with_options, rpa_field_spectrum,
};
use gxtb_rs::response::polarizability::static_polarizability_and_response_with_config;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn converged(molecule: &Molecule) -> (GeneratedScfState, GeneratedScfOptions) {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    let generated = calculator()
        .generate_scf_state(molecule, options.clone())
        .expect("SCF");
    (generated, options)
}

fn zero_temperature_diatomic(element: u8, length: f64) -> (GeneratedScfState, GeneratedScfOptions) {
    let geometry = Molecule::new(
        vec![
            Atom { atomic_number: element, position: [0.0, 0.0, -0.5 * length] },
            Atom { atomic_number: element, position: [0.0, 0.0, 0.5 * length] },
        ],
        0,
    ).unwrap();
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(0.0);
    let generated = calculator().generate_scf_state(&geometry, options.clone()).unwrap();
    (generated, options)
}

#[test]
fn subresonant_response_preserves_positive_matrix_order_and_dark_directions() {
    use gxtb_rs::matrix::Matrix;

    let config = ResponseSolverConfig {
        tolerance: 1.0e-11,
        accept_residual: 1.0e-9,
        ..Default::default()
    };
    let mut largest_error = 0.0_f64;
    let mut minimum_curvature = f64::INFINITY;
    for (element, length, expected_rank) in [(1, 1.5, 1), (7, 2.1, 3)] {
        let (mut state, options) = zero_temperature_diatomic(element, length);
        let dynamic = DynamicPolarizabilityOptions::default();
        let spectrum = rpa_field_spectrum(&mut state, &options, usize::MAX, &dynamic).unwrap();
        assert!(spectrum.complete);
        let pole = spectrum.omegas[0];
        let frequencies = [0.0, 0.2 * pole, 0.4 * pole, 0.6 * pole];
        let responses = dynamic_polarizability(&mut state, &options, &config, &frequencies).unwrap();
        let rotate = [[0.6, 0.0, 0.8], [-0.8, 0.0, 0.6], [0.0, -1.0, 0.0]];
        let transform = Matrix::from_vec(3, 3, rotate.into_iter().flatten().collect()).unwrap();
        let mut prior = Matrix::zeros(3, 3);
        for (&frequency, response) in frequencies.iter().zip(&responses) {
            assert!(response.converged, "{}", response.max_cg_residual);
            let independent = |i: usize, j: usize| {
                spectrum.omegas.iter().zip(&spectrum.moments).map(|(&w, mu)| {
                    2.0 * w * mu[i] * mu[j] / ((w - frequency) * (w + frequency))
                }).sum::<f64>()
            };
            for i in 0..3 {
                for j in 0..3 {
                    let reference = independent(i, j);
                    let error = (response.tensor[i][j] - reference).abs();
                    assert!(error <= 1.0e-10 + 1.0e-10 * reference.abs());
                    largest_error = largest_error.max(error);
                }
            }
            let tensor = Matrix::from_vec(
                3, 3, response.tensor.into_iter().flatten().collect(),
            ).unwrap();
            let rotated = transform.mul(&tensor).unwrap().mul(&transform.transpose()).unwrap();
            let mut difference = rotated.clone();
            difference.add_scaled_assign(&prior, -1.0).unwrap();
            let eigenvalues = |m: &Matrix| {
                gxtb_rs::scf::generalized_symmetric_eigen(m, &Matrix::identity(3)).unwrap().values
            };
            for matrix in [&rotated, &difference] {
                let values = eigenvalues(matrix);
                let tolerance = 1.0e-10 * matrix.max_abs().max(1.0);
                minimum_curvature = minimum_curvature.min(values[0]);
                assert!(values.iter().all(|value| *value > -tolerance), "{values:?}");
                assert_eq!(values.iter().filter(|&&value| value > tolerance).count(), expected_rank);
                for i in 0..3 {
                    for j in 0..3 {
                        assert!(
                            matrix[(i, j)].powi(2) <= matrix[(i, i)] * matrix[(j, j)] + tolerance
                        );
                    }
                }
            }
            prior = rotated;
        }
    }
    println!(
        "subresonant positive matrix order: sum-over-states max error {largest_error:.3e}, minimum tested eigenvalue {minimum_curvature:.3e} bohr³"
    );
}

#[test]
fn optically_dark_lowest_roots_still_define_the_paired_response_domain() {
    let (mut state, options) = zero_temperature_diatomic(7, 2.1);
    let dynamic = DynamicPolarizabilityOptions {
        near_resonance_window: 0.02,
        ..Default::default()
    };
    let spectrum = rpa_field_spectrum(&mut state, &options, usize::MAX, &dynamic).unwrap();
    let pole = spectrum.omegas[0];
    let dipole_norm = |dipole: [f64; 3]| dipole.into_iter().fold(0.0_f64, f64::hypot);
    assert!(spectrum.complete);
    assert!(dipole_norm(spectrum.moments[0]) < 1.0e-12);
    let first_bright = spectrum.omegas[
        spectrum.moments.iter().position(|&mu| dipole_norm(mu) > 0.1).unwrap()
    ];
    assert!(first_bright - pole > 0.08);
    let config = ResponseSolverConfig::default();
    let safe_frequency = pole - 0.04;
    let safe = dynamic_polarizability_with_options(
        &mut state, &options, &config, &[safe_frequency], &dynamic,
    ).unwrap();
    assert!(safe[0].converged);
    assert!((safe[0].lowest_excitation - pole).abs() < 1.0e-10);
    assert!(safe[0].tensor[2][2] > 1.0);
    for (probe, reason) in [(pole - 0.015, "near-resonant"), (pole + 0.02, "AT or ABOVE")] {
        // The bright measured response remains finite at both rejected probes.
        let optical_strength = spectrum.omegas.iter().zip(&spectrum.moments)
            .filter(|&(_, &mu)| dipole_norm(mu) > 1.0e-12)
            .map(|(&w, &mu)| 2.0 * w * dipole_norm(mu).powi(2) / ((w - probe) * (w + probe)))
            .sum::<f64>();
        assert!(optical_strength.is_finite() && optical_strength > 0.0);
        let error = dynamic_polarizability_with_options(
            &mut state, &options, &config, &[safe_frequency, probe], &dynamic,
        ).unwrap_err();
        assert!(matches!(error, GxtbError::InvalidInput(_)));
        assert!(error.to_string().contains(reason), "{error}");
    }
    println!(
        "N₂ lowest pole {pole:.12} Eh, dipole magnitude {:.3e} e bohr, first bright pole {first_bright:.12} Eh",
        dipole_norm(spectrum.moments[0])
    );
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -0.143225],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.489554, 1.136548],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.489554, 1.136548],
            },
        ],
        0,
    )
    .expect("water molecule")
}

/// LiH at 3.0 bohr — small enough that the COMPLETE RPA spectrum is
/// affordable (so the sum over states is an exact identity, not a truncation)
/// and large enough that the occupied–virtual space is genuinely
/// multi-dimensional. H2 is NOT used here: in this basis its ov space is
/// one-dimensional, and a single-pole fixture cannot tell `(A−B)(A+B)` from
/// `(A+B)(A−B)` — both are scalars there.
fn lih() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, -1.5],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.5],
            },
        ],
        0,
    )
    .expect("LiH molecule")
}

/// Slightly distorted planar CH3 radical (bohr), doublet — the UCPHF /
/// unrestricted-RPA branch, the same fixture the static gate uses.
fn ch3() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.02, -0.01, 0.06],
            },
            Atom {
                atomic_number: 1,
                position: [2.05, 0.11, -0.04],
            },
            Atom {
                atomic_number: 1,
                position: [-1.00, 1.76, 0.02],
            },
            Atom {
                atomic_number: 1,
                position: [-1.06, -1.73, -0.01],
            },
        ],
        0,
        2,
    )
    .expect("CH3 radical")
}

/// Largest magnitude in a tensor, floored so that a relative comparison of a
/// numerically zero component cannot divide by zero.
fn scale_of(tensor: &[[f64; 3]; 3]) -> f64 {
    let mut worst = 0.0_f64;
    for row in tensor {
        for value in row {
            worst = worst.max(value.abs());
        }
    }
    worst.max(1.0e-300)
}

/// The lowest RPA excitation and the largest frequency this gate will probe:
/// two resonance windows below `ω₁`, so every requested `ω` is admissible by
/// construction rather than by luck.
fn probe_band(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    dynamic: &DynamicPolarizabilityOptions,
) -> (f64, f64) {
    let spectrum =
        rpa_field_spectrum(generated, options, 1, dynamic).expect("lowest RPA excitation");
    let omega_1 = spectrum.omegas[0];
    let top = omega_1 - 2.0 * dynamic.near_resonance_window;
    assert!(
        top > 0.0,
        "ω₁ = {omega_1:e} Eh leaves no admissible band above the {:e} Eh window",
        dynamic.near_resonance_window
    );
    (omega_1, top)
}

/// (a) `α(ω → 0)` IS the static CPSCF polarizability.
///
/// At `ω = 0` the paired operator `(A+B) − ω²Δ⁻¹` is `(A+B) = D + K̃`, the
/// frequency term is SKIPPED (not added as zero), the right-hand side and the
/// preconditioner are the static ones, and CG is deterministic — so the two
/// tensors are expected BIT-identical, which is what this asserts. The
/// relative bound is reported as the weaker, measured fallback.
#[test]
fn static_limit_is_the_cpscf_polarizability() {
    let (mut generated, options) = converged(&water());
    let config = ResponseSolverConfig::default();
    let dynamic = dynamic_polarizability(&mut generated, &options, &config, &[0.0])
        .expect("α(0) through the paired route");
    assert_eq!(dynamic.len(), 1);
    let (statik, _) =
        static_polarizability_and_response_with_config(&mut generated, &options, &config)
            .expect("static CPSCF α");
    assert!(dynamic[0].converged && statik.converged);
    let scale = scale_of(&statik.tensor);
    let mut worst = 0.0_f64;
    let mut bit_identical = true;
    for k in 0..3 {
        for l in 0..3 {
            let delta = (dynamic[0].tensor[k][l] - statik.tensor[k][l]).abs();
            worst = worst.max(delta / scale);
            bit_identical &= dynamic[0].tensor[k][l].to_bits() == statik.tensor[k][l].to_bits();
        }
    }
    eprintln!(
        "dynamic polarizability (a): max |α(0) − α_CPSCF| / max|α| = {worst:e}, bit-identical = {bit_identical}, \
         ᾱ = {:.6} bohr³, residual {:e}",
        dynamic[0].isotropic(),
        dynamic[0].max_cg_residual
    );
    assert!(
        worst <= 1.0e-10,
        "α(0) differs from the static CPSCF tensor by {worst:e} (relative to max|α| = {scale:e}), \
         above 1e-10"
    );
    assert!(
        bit_identical,
        "α(0) agrees to {worst:e} but is NOT bit-identical to the static tensor; the ω = 0 path \
         must reduce to the static solve operation for operation"
    );
}

/// The open-shell branch: the same paired reduction over the coupled `α ⊕ β`
/// amplitude, gated on the two ends of its range — `α(0)` must be the static
/// UCPHF tensor bit for bit (`(A−B) = Δ` and `(A+B) = D + K̃` hold per spin
/// exactly as for a closed shell), and the tensor at the top of the
/// admissible band must be symmetric and genuinely dispersed.
#[test]
fn open_shell_paired_route_matches_ucphf_and_disperses() {
    let (mut generated, options) = converged(&ch3());
    let config = ResponseSolverConfig::default();
    let dynamic_options = DynamicPolarizabilityOptions::default();
    let (omega_1, top) = probe_band(&mut generated, &options, &dynamic_options);
    let results = dynamic_polarizability(&mut generated, &options, &config, &[0.0, top])
        .expect("open-shell α(ω)");
    let (statik, _) =
        static_polarizability_and_response_with_config(&mut generated, &options, &config)
            .expect("static UCPHF α");
    let scale = scale_of(&statik.tensor);
    let mut worst = 0.0_f64;
    let mut bit_identical = true;
    let mut asymmetry = 0.0_f64;
    for k in 0..3 {
        for l in 0..3 {
            worst = worst.max((results[0].tensor[k][l] - statik.tensor[k][l]).abs() / scale);
            bit_identical &= results[0].tensor[k][l].to_bits() == statik.tensor[k][l].to_bits();
            if l > k {
                asymmetry =
                    asymmetry.max((results[1].tensor[k][l] - results[1].tensor[l][k]).abs());
            }
        }
    }
    let dispersion =
        (results[1].isotropic() - results[0].isotropic()).abs() / results[0].isotropic().abs();
    eprintln!(
        "dynamic polarizability open shell: ω₁ = {omega_1:.6} Eh, ω_max = {top:.6} Eh, \
         max |α(0) − α_UCPHF|/max|α| = {worst:e}, bit-identical = {bit_identical}, \
         asymmetry at ω_max = {asymmetry:e}, ᾱ(0) = {:.6}, ᾱ(ω_max) = {:.6}, \
         dispersion = {dispersion:e}",
        results[0].isotropic(),
        results[1].isotropic()
    );
    assert!(
        worst <= 1.0e-10,
        "open-shell α(0) misses UCPHF by {worst:e}"
    );
    assert!(
        bit_identical,
        "open-shell α(0) is not bit-identical to UCPHF"
    );
    assert!(
        asymmetry <= 1.0e-10 * scale_of(&results[1].tensor),
        "open-shell asymmetry {asymmetry:e} at ω = {top}"
    );
    assert!(
        dispersion > 1.0e-4,
        "the open-shell dispersion is only {dispersion:e}; the gate would be vacuous"
    );
}

/// (b) THE decisive gate: the frequency dependence against the COMPLETE RPA
/// sum over states, with the same field operator on both sides.
///
/// A wrong pairing (two independent shifted solves, or `(A−B)(A+B)` used
/// where `(A+B)(A−B)` belongs) leaves `α(0)` right and gets the `ω` slope
/// wrong, so this is the gate that separates them.
#[test]
fn sum_over_states_identity_at_three_frequencies() {
    let (mut generated, options) = converged(&lih());
    let config = ResponseSolverConfig::default();
    let dynamic_options = DynamicPolarizabilityOptions::default();
    let spectrum = rpa_field_spectrum(&mut generated, &options, usize::MAX, &dynamic_options)
        .expect("complete RPA spectrum");
    assert!(
        spectrum.complete,
        "the sum over states is TRUNCATED ({} of {} roots); the identity would not be exact",
        spectrum.omegas.len(),
        spectrum.dimension
    );
    assert!(
        spectrum.dimension >= 4,
        "the ov space has only {} dimension(s); a (near-)single-pole fixture cannot separate the \
         paired reduction from a wrong one",
        spectrum.dimension
    );
    eprintln!(
        "dynamic polarizability (b): LiH spectrum complete with {} of {} roots, ω₁ = {:.6} Eh, ω_max = {:.6} Eh, \
         Davidson residual {:e}",
        spectrum.omegas.len(),
        spectrum.dimension,
        spectrum.omegas[0],
        spectrum.omegas[spectrum.omegas.len() - 1],
        spectrum.max_residual
    );
    let top = spectrum.omegas[0] - 2.0 * dynamic_options.near_resonance_window;
    assert!(top > 0.0, "ω₁ = {:e} leaves no band", spectrum.omegas[0]);
    let omegas = [0.25 * top, 0.5 * top, top];
    let results = dynamic_polarizability(&mut generated, &options, &config, &omegas)
        .expect("α(ω) at three off-resonant frequencies");

    let mut worst = 0.0_f64;
    for (result, &omega) in results.iter().zip(omegas.iter()) {
        assert!(result.converged, "ω = {omega}: {:?}", result.warnings);
        let mut sos = [[0.0_f64; 3]; 3];
        for (omega_i, moment) in spectrum.omegas.iter().zip(spectrum.moments.iter()) {
            let weight = 2.0 * omega_i / (omega_i * omega_i - omega * omega);
            for k in 0..3 {
                for l in 0..3 {
                    sos[k][l] += weight * moment[k] * moment[l];
                }
            }
        }
        let scale = scale_of(&sos);
        let mut here = 0.0_f64;
        for k in 0..3 {
            for l in 0..3 {
                here = here.max((result.tensor[k][l] - sos[k][l]).abs() / scale);
            }
        }
        eprintln!(
            "dynamic polarizability (b): ω = {omega:.6} Eh  α_zz = {:.9}  SOS_zz = {:.9}  max rel = {here:e}",
            result.tensor[2][2], sos[2][2]
        );
        worst = worst.max(here);
    }
    assert!(
        worst <= 1.0e-8,
        "α(ω) vs the complete RPA sum over states: worst relative deviation {worst:e} > 1e-8 — \
         the ω dependence of the paired solve is wrong"
    );
}

/// (c) `α_λκ(ω) = α_κλ(ω)` on the UNSYMMETRIZED tensor, and a positive
/// definite diagonal below the first resonance.
#[test]
fn tensor_symmetry_and_positive_diagonal_below_resonance() {
    let (mut generated, options) = converged(&water());
    let config = ResponseSolverConfig::default();
    let dynamic_options = DynamicPolarizabilityOptions::default();
    let (omega_1, top) = probe_band(&mut generated, &options, &dynamic_options);
    let omegas = [0.0, 0.5 * top, top];
    let results = dynamic_polarizability(&mut generated, &options, &config, &omegas)
        .expect("α(ω) across the admissible band");
    for result in &results {
        assert!(
            (result.lowest_excitation - omega_1).abs() <= 1.0e-12 * omega_1,
            "the recorded ω₁ {} disagrees with the probe {omega_1}",
            result.lowest_excitation
        );
        let scale = scale_of(&result.tensor);
        let mut worst = 0.0_f64;
        for k in 0..3 {
            for l in (k + 1)..3 {
                worst = worst.max((result.tensor[k][l] - result.tensor[l][k]).abs());
            }
        }
        eprintln!(
            "dynamic polarizability (c): ω = {:.6} Eh  max |α_λκ − α_κλ| = {worst:e}  (max|α| = {scale:.6})  \
             diagonal = [{:.6}, {:.6}, {:.6}]",
            result.omega, result.tensor[0][0], result.tensor[1][1], result.tensor[2][2]
        );
        assert!(
            worst <= 1.0e-10 * scale,
            "ω = {}: asymmetry {worst:e} exceeds 1e-10 · max|α| = {:e}",
            result.omega,
            1.0e-10 * scale
        );
        for k in 0..3 {
            assert!(
                result.tensor[k][k] > 0.0,
                "ω = {}: α[{k}][{k}] = {} is not positive below ω₁ = {omega_1}",
                result.omega,
                result.tensor[k][k]
            );
        }
    }
}

/// (d) The Cauchy moment `S(−4)`: `α(ω) = S(−2) + S(−4) ω² + S(−6) ω⁴ + …`,
/// with `S(−4) = 2 Σ_I |μ_I|² / ω_I³` from the complete spectrum.
///
/// The estimator is SECOND order in `t = ω²`,
///
/// ```text
///   E(t) = [ 4 α(√(t/2)) − α(√t) − 3 α(0) ] / t = S(−4) − ½ S(−8) t² + …
/// ```
///
/// so successive halvings of `t` must converge with ratio 4 — the design notes
/// §15(b) Richardson window `[3.5, 4.5]` — unless the differences have
/// already reached the solver floor, which the assertion reports either way.
#[test]
fn cauchy_moment_s_minus_four_by_richardson() {
    let (mut generated, options) = converged(&lih());
    let config = ResponseSolverConfig::default();
    let dynamic_options = DynamicPolarizabilityOptions::default();
    let spectrum = rpa_field_spectrum(&mut generated, &options, usize::MAX, &dynamic_options)
        .expect("complete RPA spectrum");
    assert!(spectrum.complete, "the S(−4) reference needs every root");
    let mut reference = 0.0_f64;
    for (omega_i, moment) in spectrum.omegas.iter().zip(spectrum.moments.iter()) {
        let squared = moment[0] * moment[0] + moment[1] * moment[1] + moment[2] * moment[2];
        reference += 2.0 * squared / (omega_i * omega_i * omega_i);
    }
    reference /= 3.0; // isotropic average, matching Tr(α)/3

    // `t = ω²` must be small against `ω₁²`, or the neglected `t³` term of the
    // estimator pollutes the ratio: at `ω = ½ω₁` the single-pole model already
    // predicts ≈4.7 and the measured ratio is 5.09. `ω_max = ω₁/5` puts
    // `t/ω₁² = 0.04`, where the same model predicts ≈4.13.
    let top = 0.2 * spectrum.omegas[0];
    assert!(
        top > 0.0 && top < spectrum.omegas[0] - dynamic_options.near_resonance_window,
        "the Richardson ladder must stay inside the admissible band"
    );
    let t0 = top * top;
    // α at 0 and at √(t0/2^j), j = 0..4 — the four values E(t0), E(t0/2),
    // E(t0/4) need.
    let mut omegas = vec![0.0];
    for j in 0..4 {
        omegas.push((t0 / 2.0_f64.powi(j)).sqrt());
    }
    let results = dynamic_polarizability(&mut generated, &options, &config, &omegas)
        .expect("α(ω) on the Richardson ladder");
    let iso: Vec<f64> = results
        .iter()
        .map(DynamicPolarizability::isotropic)
        .collect();
    // iso[0] = α(0); iso[1 + j] = α(√(t0/2^j)).
    let estimator = |j: usize| -> f64 {
        let t = t0 / 2.0_f64.powi(j as i32);
        (4.0 * iso[2 + j] - iso[1 + j] - 3.0 * iso[0]) / t
    };
    let (e0, e1, e2) = (estimator(0), estimator(1), estimator(2));
    let numerator = e0 - e1;
    let denominator = e1 - e2;
    let ratio = numerator / denominator;
    // Floor: the CG stops at a relative residual of `tolerance`, so α carries
    // ~tolerance·|α| of noise, and dividing by t amplifies it.
    let floor = 10.0 * config.tolerance * iso[0].abs() / (t0 / 4.0);
    eprintln!(
        "dynamic polarizability (d): S(−4) reference {reference:.9}, E(t) = [{e0:.9}, {e1:.9}, {e2:.9}], \
         differences [{numerator:e}, {denominator:e}], ratio {ratio:.4}, floor {floor:e}"
    );
    let converged_below_floor = denominator.abs() <= floor;
    assert!(
        converged_below_floor || (3.5..=4.5).contains(&ratio),
        "Richardson arbitration failed: ratio {ratio:.4} is outside [3.5, 4.5] and the last \
         difference {:e} is above the floor {floor:e}",
        denominator.abs()
    );
    // The estimator is O(t²); its Richardson extrapolate is O(t³) and is what
    // the moment is read off.
    let extrapolated = (4.0 * e2 - e1) / 3.0;
    let raw_error = (e2 - reference).abs() / reference.abs();
    let error = (extrapolated - reference).abs() / reference.abs();
    eprintln!(
        "dynamic polarizability (d): |E(t0/4) − S(−4)|/S(−4) = {raw_error:e}, \
         |R − S(−4)|/S(−4) = {error:e} (R = {extrapolated:.9})"
    );
    assert!(
        error <= 1.0e-4,
        "the Richardson-extrapolated small-ω coefficient R = {extrapolated:.9} misses the \
         sum-over-states S(−4) = {reference:.9} by {error:e} (> 1e-4)"
    );
}

/// (e) The refusals: at/above `ω₁`, and inside the near-resonance window.
#[test]
fn resonant_frequencies_are_refused_by_type() {
    let (mut generated, options) = converged(&water());
    let config = ResponseSolverConfig::default();
    let dynamic_options = DynamicPolarizabilityOptions::default();
    let (omega_1, _) = probe_band(&mut generated, &options, &dynamic_options);

    let above = omega_1 + 0.01;
    let error = dynamic_polarizability(&mut generated, &options, &config, &[above])
        .expect_err("above the first resonance must be refused");
    let GxtbError::InvalidInput(message) = &error else {
        panic!("expected InvalidInput, got {error:?}");
    };
    assert!(
        message.contains(&format!("{omega_1:.6}")),
        "the refusal does not name ω₁ = {omega_1:.6}: {message}"
    );
    assert!(message.contains("ABOVE"), "{message}");
    eprintln!("dynamic polarizability (e) above ω₁: {message}");

    let near = omega_1 - 0.5 * dynamic_options.near_resonance_window;
    let error = dynamic_polarizability(&mut generated, &options, &config, &[near])
        .expect_err("the near-resonant window must be refused");
    let GxtbError::InvalidInput(message) = &error else {
        panic!("expected InvalidInput, got {error:?}");
    };
    assert!(message.contains("near-resonant window"), "{message}");
    eprintln!("dynamic polarizability (e) near-resonant: {message}");

    // A single inadmissible frequency refuses the whole request, BEFORE any
    // response solve: the admissible companions are not silently returned.
    let error = dynamic_polarizability(&mut generated, &options, &config, &[0.0, above])
        .expect_err("one bad frequency refuses the batch");
    assert!(matches!(error, GxtbError::InvalidInput(_)), "{error:?}");

    // NaN must fail (design §15): it is neither below nor above ω₁, so an
    // unguarded comparison would let it through into the solver.
    for bad in [f64::NAN, f64::INFINITY, -0.1] {
        let error = dynamic_polarizability(&mut generated, &options, &config, &[bad])
            .expect_err("a non-finite or negative frequency must be refused");
        assert!(
            matches!(error, GxtbError::InvalidInput(_)),
            "{bad}: {error:?}"
        );
    }

    // A widened window refuses a frequency the default admits — the threshold
    // is a control, not a constant.
    let wide = DynamicPolarizabilityOptions {
        near_resonance_window: 0.5 * omega_1,
        ..DynamicPolarizabilityOptions::default()
    };
    let probe = 0.75 * omega_1;
    assert!(
        omega_1 - probe > dynamic_options.near_resonance_window,
        "ω₁ = {omega_1:e} is too small for this sub-gate to mean anything"
    );
    dynamic_polarizability(&mut generated, &options, &config, &[probe])
        .expect("admissible under the default window");
    let error =
        dynamic_polarizability_with_options(&mut generated, &options, &config, &[probe], &wide)
            .expect_err("refused under the widened window");
    assert!(matches!(error, GxtbError::InvalidInput(_)), "{error:?}");
}

/// (f) Non-vacuity: the dispersion is real. `α(ω_max)` must differ from
/// `α(0)` by more than 1e-4 relative, or every gate above would be passing on
/// a frequency-independent number.
#[test]
fn the_dispersion_is_not_vacuous() {
    let (mut generated, options) = converged(&water());
    let config = ResponseSolverConfig::default();
    let dynamic_options = DynamicPolarizabilityOptions::default();
    let (omega_1, top) = probe_band(&mut generated, &options, &dynamic_options);
    let results = dynamic_polarizability(&mut generated, &options, &config, &[0.0, top])
        .expect("α(0) and α(ω_max)");
    let zero = results[0].isotropic();
    let high = results[1].isotropic();
    let dispersion = (high - zero).abs() / zero.abs();
    eprintln!(
        "dynamic polarizability (f): ω₁ = {omega_1:.6} Eh, ω_max = {top:.6} Eh, ᾱ(0) = {zero:.6}, \
         ᾱ(ω_max) = {high:.6}, relative dispersion = {dispersion:e}"
    );
    assert!(
        dispersion > 1.0e-4,
        "α(ω_max) differs from α(0) by only {dispersion:e}; the gates would be vacuous"
    );
    // Off-resonant dispersion is POSITIVE: every pole sits above ω, so every
    // term 2ω_I|μ_I|²/(ω_I² − ω²) grows with ω.
    assert!(
        high > zero,
        "ᾱ({top:.6}) = {high:.6} is not above ᾱ(0) = {zero:.6}"
    );
}

/// The design §2.2 convergence report survives the frequency route: an
/// artificially capped solve is RETURNED with `converged = false`, a
/// `WARNING [cpscf]` line naming the axis AND the frequency, and
/// `Provenance::Unconverged`.
#[test]
fn artificial_non_convergence_reaches_the_dynamic_result() {
    let (mut generated, options) = converged(&water());
    let dynamic_options = DynamicPolarizabilityOptions::default();
    let (_, top) = probe_band(&mut generated, &options, &dynamic_options);
    let mut capped = ResponseSolverConfig::default();
    capped.max_iterations = 1;
    let results = dynamic_polarizability(&mut generated, &options, &capped, &[top])
        .expect("returned, not an error");
    let result = &results[0];
    assert!(!result.converged, "the capped solve reported convergence");
    assert!(!result.warnings.is_empty());
    for line in &result.warnings {
        assert!(line.starts_with("WARNING [cpscf]"), "{line}");
        assert!(line.contains(&format!("{top:.6}")), "{line}");
    }
    match result.provenance {
        gxtb_rs::response::perturbation::Provenance::Unconverged {
            residual,
            iterations,
        } => {
            eprintln!(
                "dynamic polarizability §2.2: unconverged provenance, residual {residual:e} after {iterations} \
                 iteration(s); first line: {}",
                result.warnings[0]
            );
            assert!(residual > capped.accept_residual);
        }
        other => panic!("expected Provenance::Unconverged, got {other:?}"),
    }
}
