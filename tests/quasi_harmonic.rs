// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the quasi-harmonic route (`phonon::qha`, design §18.2 (quasi-harmonic expansion and thermal transport)).
//!
//! The expensive half of this route — one analytic supercell Hessian per
//! sampled volume — is gated end to end in the measurement recorded in the
//! the development record. What is gated HERE is everything that decides whether the numbers
//! that come out are the ones the caller asked for, and every one of these
//! runs without an SCF:
//!
//! 1. **The input contract.** A molecule, too few volumes, a non-positive
//!    scale, no temperatures, a negative temperature — each refused by name
//!    before any Hessian is paid for.
//! 2. **`α_V` is the identity, not a difference.** On a CONSTRUCTED
//!    `F(V, T)` whose analytic minimum and curvature are known, the reported
//!    `α_V` must equal `(∂S/∂V)_T / B_T` to machine precision, and
//!    `C_p − C_v` must equal `T V α_V² B_T`. These are closed-form checks on
//!    the assembly, which is where an index or a unit slips.
//! 3. **No extrapolation.** A temperature whose minimum falls outside the
//!    sampled volume range is refused with its reason, not reported.
//!
//! Gate 2 and 3 need `F(V, T)` at chosen volumes without a crystal, so they
//! drive the pure-algebra helpers rather than the driver.

use gxtb_rs::error::GxtbError;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::qha::{MINIMUM_VOLUMES, QhaOptions, quasi_harmonic_report};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn check_thermodynamic_derivative(
    name: &str,
    value: f64,
    step: f64,
    difference: impl Fn(f64) -> f64,
) {
    let steps = [step, step / 2.0, step / 4.0, step / 8.0];
    let measured = steps.map(difference);
    let x = steps.map(f64::ln);
    let y = measured.map(|estimate| (estimate - value).abs().ln());
    let xbar = x.iter().sum::<f64>() / 4.0;
    let ybar = y.iter().sum::<f64>() / 4.0;
    let covariance: f64 = x.iter().zip(y).map(|(x, y)| (x - xbar) * (y - ybar)).sum();
    let xx: f64 = x.iter().map(|v| (v - xbar).powi(2)).sum();
    let yy: f64 = y.iter().map(|v| (v - ybar).powi(2)).sum();
    let p = covariance / xx;
    let r2 = covariance.powi(2) / (xx * yy);
    let extrapolated = (4.0 * measured[3] - measured[2]) / 3.0;
    eprintln!(
        "{name} analytic={value:.10e} steps={steps:?} central={measured:?} order={p:.6} R2={r2:.8} prefactor={:.4e} richardson={extrapolated:.10e}",
        (ybar - p * xbar).exp()
    );
    assert!((p - 2.0).abs() < 0.2 && r2 > 0.999, "{name} p={p} R²={r2}");
    assert!((extrapolated / value - 1.0).abs() < 2e-7, "{name}");
}

#[test]
fn all_thermodynamic_columns_follow_the_same_free_energy_surface() {
    use gxtb_rs::elastic::eos::EosForm;
    use gxtb_rs::phonon::qha::{QhaOutcome, quasi_harmonic_point};
    let (vref, tref, a, b, s0, s1, c) = (100.0_f64, 300.0_f64, 1.0, 0.2, 2e-5, -2e-5, 3e-6);
    let volumes: Vec<f64> = (0..7).map(|i| 94.0 + 2.0 * i as f64).collect();
    for temperature in [100.0_f64, 300.0, 700.0] {
        let log_t = (temperature / tref).ln();
        let strain = |v: f64| (vref / v).powf(2.0 / 3.0) - 1.0;
        let energies: Vec<_> = volumes
            .iter()
            .map(|&v| {
                let y = strain(v);
                a * y * y + b * y.powi(3) - temperature * (s0 + s1 * y + c * log_t)
            })
            .collect();
        let entropies: Vec<_> = volumes
            .iter()
            .map(|&v| s0 + s1 * strain(v) + c * (1.0 + log_t))
            .collect();
        let capacity = vec![c; volumes.len()];
        let QhaOutcome::Point(point) = quasi_harmonic_point(
            &volumes,
            &energies,
            &entropies,
            &capacity,
            temperature,
            EosForm::BirchMurnaghan3,
        )
        .unwrap() else {
            panic!("the analytic surface has an interior stable equilibrium")
        };
        // Implicit differentiation of F_y(y_eq,T) = 0 gives dV_eq/dT.
        let y =
            2.0 * temperature * s1 / (2.0 * a + (4.0 * a * a + 12.0 * b * temperature * s1).sqrt());
        let z = 1.0 + y;
        let v = vref * z.powf(-1.5);
        let curvature = 2.0 * a + 6.0 * b * y;
        let bulk = 4.0 * z.powi(2) * curvature / (9.0 * v);
        let alpha = -3.0 * s1 / (2.0 * z * curvature);
        let gap = temperature * v * bulk * alpha * alpha;
        let pressure = |vol: f64| {
            let z = (vref / vol).powf(2.0 / 3.0);
            let y = z - 1.0;
            (2.0 * a * y + 3.0 * b * y * y - temperature * s1) * 2.0 * z / (3.0 * vol)
        };
        let equilibrium = |t: f64| {
            let strain = 2.0 * t * s1 / (2.0 * a + (4.0 * a * a + 12.0 * b * t * s1).sqrt());
            vref * (1.0 + strain).powf(-1.5)
        };
        let entropy_at_t = |t: f64| s0 + s1 * (z - 1.0) + c * (1.0 + (t / tref).ln());
        check_thermodynamic_derivative("bulk", point.bulk_modulus, 0.04 * v, |h| {
            -v * (pressure(v + h) - pressure(v - h)) / (2.0 * h)
        });
        check_thermodynamic_derivative("thermal expansion", point.thermal_expansion, 64.0, |h| {
            (equilibrium(temperature + h) - equilibrium(temperature - h)) / (2.0 * h * v)
        });
        check_thermodynamic_derivative(
            "heat capacity",
            point.heat_capacity_v,
            0.08 * temperature,
            |h| {
                temperature * (entropy_at_t(temperature + h) - entropy_at_t(temperature - h))
                    / (2.0 * h)
            },
        );
        // Subtract the fixed-volume entropy from the equilibrium entropy
        // before differencing. The logarithmic heat-capacity term cancels.
        let entropy_relaxation = |t| s1 * ((vref / equilibrium(t)).powf(2.0 / 3.0) - z);
        check_thermodynamic_derivative("Cp minus Cv", point.cp_minus_cv, 64.0, |h| {
            temperature
                * (entropy_relaxation(temperature + h) - entropy_relaxation(temperature - h))
                / (2.0 * h)
        });
        eprintln!(
            "T={temperature} V={:.10} B={:.10e} alpha={:.10e} Cv={:.10e} Cp-Cv={:.10e}, relative alpha error {:.3e}",
            point.volume,
            point.bulk_modulus,
            point.thermal_expansion,
            point.heat_capacity_v,
            point.cp_minus_cv,
            (point.thermal_expansion / alpha - 1.0).abs()
        );
        assert!((point.volume / v - 1.0).abs() < 2e-6);
        assert!((point.bulk_modulus / bulk - 1.0).abs() < 2e-6);
        assert!((point.thermal_expansion / alpha - 1.0).abs() < 5e-7);
        assert!((point.heat_capacity_v - c).abs() < 1e-11);
        assert!((point.cp_minus_cv / gap - 1.0).abs() < 2e-6);
        assert!((point.heat_capacity_p - c - gap).abs() < 2e-6 * gap);
    }
}

#[test]
fn temperature_domains_and_fitted_heat_capacities_are_physical() {
    use gxtb_rs::elastic::eos::EosForm;
    use gxtb_rs::phonon::qha::{QhaOutcome, quasi_harmonic_point};
    let volumes = [110.0_f64, 90.0, 105.0, 95.0, 100.0];
    let eq = 102.0_f64;
    let energies = volumes.map(|v| ((eq / v).powf(2.0 / 3.0) - 1.0).powi(2));
    let entropies = volumes.map(|v| 1e-5 * (eq / v).powf(2.0 / 3.0));
    let point = |t, cv: &[f64]| {
        quasi_harmonic_point(
            &volumes,
            &energies,
            &entropies,
            cv,
            t,
            EosForm::BirchMurnaghan3,
        )
    };
    for t in [-10.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(point(t, &[1.0; 5]).is_err());
    }
    for bad in [-0.1, f64::NAN, f64::INFINITY] {
        assert!(point(300.0, &[0.0, 1.0, bad, 0.0, 0.0]).is_err());
    }
    for t in [0.0, 300.0] {
        let valley = point(t, &[1.0, 1.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(matches!(valley, QhaOutcome::Refused(message)
            if message.contains("invalid constant-volume heat capacity")));
        for (cv, expected) in [
            ([0.0; 5], 0.0),
            ([3.0; 5], 3.0),
            (volumes.map(|v| 2.0 + (eq / v).powf(2.0/3.0)), 3.0),
        ] {
            let QhaOutcome::Point(p) = point(t, &cv).unwrap() else {
                panic!("interior minimum")
            };
            assert!((p.heat_capacity_v - expected).abs() < 1e-12);
            if t == 0.0 {
                assert_eq!(p.cp_minus_cv, 0.0);
            } else {
                assert!(p.cp_minus_cv > 0.0);
            }
        }
    }
}

#[test]
fn volume_response_requires_bulk_periodicity_for_every_vacuum_thickness() {
    use gxtb_rs::elastic::eos::{EosOptions, equation_of_state};
    use gxtb_rs::molecule::Periodicity;
    let calculator = calculator();
    let scf = GeneratedScfOptions::default();
    for mask in [
        [true, true, false],
        [true, false, false],
        [false, true, false],
    ] {
        for vacuum in [12.0, 24.0] {
            let mut vectors = [[0.0; 3]; 3];
            for i in 0..3 {
                vectors[i][i] = if mask[i] { 5.0 } else { vacuum };
            }
            let cell = Lattice::with_periodicity(vectors, Periodicity::new(mask).unwrap()).unwrap();
            let slab = crystal().with_cell(cell);
            let qha = quasi_harmonic_report(&calculator, &slab, &scf, &QhaOptions::default())
                .unwrap_err();
            let eos =
                equation_of_state(&calculator, &slab, &scf, &EosOptions::default()).unwrap_err();
            for error in [qha, eos] {
                assert!(error.to_string().contains("three-dimensional"), "{error}");
            }
        }
    }
}

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn crystal() -> Molecule {
    let h = 5.6 * 1.889_726_124_626_1 / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.81, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [-0.45, 1.75, 0.0],
            },
        ],
        0,
    )
    .expect("water")
}

/// Gate 1: every input refusal fires before any Hessian is paid for.
#[test]
fn the_input_contract_is_refused_by_name_before_any_hessian() {
    let calculator = calculator();
    let scf = GeneratedScfOptions::default();

    // A molecule has no volume, so it has no dV/dT.
    let error = quasi_harmonic_report(&calculator, &water(), &scf, &QhaOptions::default())
        .expect_err("a molecule has no volume");
    assert!(
        matches!(&error, GxtbError::InvalidInput(m) if m.contains("periodic input")),
        "expected the no-cell refusal, got {error:?}"
    );

    let crystal = crystal();
    // Too few volumes for a four-parameter fit to leave a residual.
    let error = quasi_harmonic_report(
        &calculator,
        &crystal,
        &scf,
        &QhaOptions {
            scales: vec![0.98, 1.0, 1.02],
            ..QhaOptions::default()
        },
    )
    .expect_err("three volumes cannot carry a four-parameter fit");
    assert!(
        matches!(&error, GxtbError::InvalidInput(m)
            if m.contains(&format!("at least {MINIMUM_VOLUMES} volumes"))),
        "expected the volume-count refusal, got {error:?}"
    );

    // A non-positive scale is not a cell.
    let error = quasi_harmonic_report(
        &calculator,
        &crystal,
        &scf,
        &QhaOptions {
            scales: vec![0.97, 0.985, 1.0, 1.015, -1.0],
            ..QhaOptions::default()
        },
    )
    .expect_err("a negative scale is not a cell");
    assert!(
        matches!(&error, GxtbError::InvalidInput(m) if m.contains("positive and finite")),
        "expected the scale refusal, got {error:?}"
    );

    // No temperatures, and a negative one.
    let error = quasi_harmonic_report(
        &calculator,
        &crystal,
        &scf,
        &QhaOptions {
            temperatures: Vec::new(),
            ..QhaOptions::default()
        },
    )
    .expect_err("nothing to report at");
    assert!(
        matches!(&error, GxtbError::InvalidInput(m) if m.contains("at least one temperature")),
        "expected the empty-temperature refusal, got {error:?}"
    );
    let error = quasi_harmonic_report(
        &calculator,
        &crystal,
        &scf,
        &QhaOptions {
            temperatures: vec![300.0, -1.0],
            ..QhaOptions::default()
        },
    )
    .expect_err("there is no negative temperature");
    assert!(
        matches!(&error, GxtbError::InvalidInput(m) if m.contains("non-negative")),
        "expected the negative-temperature refusal, got {error:?}"
    );
}

/// Gate 2: `α_V` IS the identity `(∂S/∂V)_T / B_T`, and `C_p − C_v` IS
/// `T V α_V² B_T`, on constructed data whose answer is known in closed form.
///
/// `F(V)` is generated FROM the Vinet form with a known `(v0, e0, b0, b0')`,
/// so the fit recovers them; `S(V)` is linear, so the quadratic fit is exact
/// and its slope is the coefficient that went in. Every number below is then
/// checked against arithmetic, not against another run.
#[test]
fn the_expansion_coefficient_is_the_thermodynamic_identity() {
    use gxtb_rs::elastic::eos::{EosForm, vinet_energy};
    use gxtb_rs::phonon::qha::{QhaOutcome, quasi_harmonic_point};

    let (v0, e0, b0, b0p) = (296.0_f64, -1.25_f64, 3.0e-3_f64, 4.2_f64);
    let volumes: Vec<f64> = (-2..=2).map(|i| v0 * (1.0 + 0.015 * i as f64)).collect();
    let free_energies: Vec<f64> = volumes
        .iter()
        .map(|v| vinet_energy(*v, v0, e0, b0, b0p))
        .collect();
    // A LINEAR S(V): the quadratic fit is exact, so the slope it reports must
    // be the coefficient that went in, to machine precision.
    let (s_intercept, s_slope) = (1.0e-5_f64, 7.0e-8_f64);
    let entropies: Vec<f64> = volumes.iter().map(|v| s_intercept + s_slope * v).collect();
    let heat_capacity = 5.0e-5_f64;
    let capacities = vec![heat_capacity; volumes.len()];
    let temperature = 300.0_f64;

    let outcome = quasi_harmonic_point(
        &volumes,
        &free_energies,
        &entropies,
        &capacities,
        temperature,
        EosForm::Vinet,
    )
    .expect("the algebra");
    let point = match outcome {
        QhaOutcome::Point(point) => point,
        QhaOutcome::Refused(reason) => {
            panic!("the constructed minimum is inside the grid: {reason}")
        }
    };
    eprintln!(
        "qha identity: V {:.6} (in {v0:.6}), B_T {:.6e} (in {b0:.6e}), dS/dV {:.6e} (in \
         {s_slope:.6e}), alpha_V {:.6e}, C_v {:.6e}, C_p-C_v {:.6e}; fit residual {:.3e}, \
         entropy residual {:.3e}",
        point.volume,
        point.bulk_modulus,
        point.entropy_volume_slope,
        point.thermal_expansion,
        point.heat_capacity_v,
        point.cp_minus_cv,
        point.fit_residual_rms,
        point.entropy_fit_residual_rms
    );
    // The fit recovers the form it was generated from.
    assert!(
        (point.volume - v0).abs() <= 1.0e-6 * v0,
        "V(T) {:.9} vs the constructed {v0:.9}",
        point.volume
    );
    assert!(
        (point.bulk_modulus - b0).abs() <= 1.0e-6 * b0,
        "B_T {:.9e} vs the constructed {b0:.9e}",
        point.bulk_modulus
    );
    assert!(
        point.fit_residual_rms <= 1.0e-12,
        "data generated from the fitted form cannot have a residual: {:.3e}",
        point.fit_residual_rms
    );
    // A linear entropy is fitted exactly by a quadratic.
    assert!(
        (point.entropy_volume_slope - s_slope).abs() <= 1.0e-9 * s_slope,
        "dS/dV {:.9e} vs the constructed {s_slope:.9e}",
        point.entropy_volume_slope
    );
    // RELATIVE to the entropies themselves: `S ~ 3e-5` here, so the absolute
    // residual of an exactly-fitted line is machine precision on that scale
    // (measured 2.770e-18, i.e. 9e-14 relative), not an absolute 1e-18.
    let entropy_scale = entropies.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(
        point.entropy_fit_residual_rms <= 1.0e-12 * entropy_scale,
        "a linear S(V) has no quadratic residual beyond round-off: {:.3e} against a scale of \
         {entropy_scale:.3e}",
        point.entropy_fit_residual_rms
    );
    // THE IDENTITY, on the numbers the result actually carries.
    let expected_alpha = point.entropy_volume_slope / point.bulk_modulus;
    assert_eq!(
        point.thermal_expansion, expected_alpha,
        "alpha_V must BE (dS/dV)/B_T, not something near it"
    );
    let expected_gap = temperature
        * point.volume
        * point.thermal_expansion
        * point.thermal_expansion
        * point.bulk_modulus;
    assert_eq!(
        point.cp_minus_cv, expected_gap,
        "C_p - C_v must BE T V alpha^2 B_T"
    );
    assert_eq!(
        point.heat_capacity_p,
        point.heat_capacity_v + point.cp_minus_cv
    );
    assert!(
        (point.heat_capacity_v - heat_capacity).abs() <= 1.0e-12 * heat_capacity,
        "a constant C_v(V) must interpolate to itself: {:.9e}",
        point.heat_capacity_v
    );
    // Non-vacuity: the correction has to be resolvable, or the gate is about
    // two zeros agreeing.
    assert!(
        point.cp_minus_cv > 1.0e-12 * point.heat_capacity_v,
        "vacuous gate: C_p - C_v = {:.3e} against C_v = {:.3e}",
        point.cp_minus_cv,
        point.heat_capacity_v
    );
}

/// Gate 3: a minimum outside the sampled volumes is REFUSED with its reason,
/// never extrapolated.
#[test]
fn a_minimum_outside_the_sampled_range_is_refused_not_extrapolated() {
    use gxtb_rs::elastic::eos::{EosForm, vinet_energy};
    use gxtb_rs::phonon::qha::{QhaOutcome, quasi_harmonic_point};

    let (v0, e0, b0, b0p) = (296.0_f64, -1.25_f64, 3.0e-3_f64, 4.2_f64);
    // Sample well ABOVE the minimum, so the fitted v0 lies below the grid.
    let volumes: Vec<f64> = (0..5).map(|i| v0 * (1.20 + 0.015 * i as f64)).collect();
    let free_energies: Vec<f64> = volumes
        .iter()
        .map(|v| vinet_energy(*v, v0, e0, b0, b0p))
        .collect();
    let entropies: Vec<f64> = volumes.iter().map(|v| 1.0e-5 + 7.0e-8 * v).collect();
    let capacities = vec![5.0e-5_f64; volumes.len()];

    let outcome = quasi_harmonic_point(
        &volumes,
        &free_energies,
        &entropies,
        &capacities,
        300.0,
        EosForm::Vinet,
    )
    .expect("the algebra");
    match outcome {
        QhaOutcome::Refused(reason) => {
            eprintln!("qha refusal: {reason}");
            assert!(
                reason.contains("OUTSIDE the sampled range")
                    || reason.contains("did not converge")
                    || reason.contains("could not be formed"),
                "the refusal must say which problem it is: {reason}"
            );
        }
        QhaOutcome::Point(point) => panic!(
            "a minimum at {:.4} was reported from a grid starting at {:.4} — that is \
             extrapolation",
            point.volume, volumes[0]
        ),
    }
}

/// A grid that does not BRACKET a minimum refuses that temperature with the
/// reason, and does NOT throw away the volumes the caller paid for.
///
/// This is the refusal the first real-crystal run hit: the fixtures' large
/// positive reference pressure puts the minimum far outside any sensible QHA
/// window, and the equation-of-state fitter said so. It has to arrive as a
/// per-temperature refusal, because the fix ("widen the scan") is information
/// and an aborted run that discards five Hessians is not.
#[test]
fn a_grid_that_brackets_no_minimum_refuses_the_temperature_not_the_run() {
    use gxtb_rs::elastic::eos::EosForm;
    use gxtb_rs::phonon::qha::{QhaOutcome, quasi_harmonic_point};

    // Monotonically decreasing F(V) over the window: no stationary point.
    let volumes: Vec<f64> = (0..5).map(|i| 290.0 + 4.0 * i as f64).collect();
    let free_energies: Vec<f64> = volumes.iter().map(|v| -1.0e-3 * v).collect();
    let entropies: Vec<f64> = volumes.iter().map(|v| 1.0e-5 + 7.0e-8 * v).collect();
    let capacities = vec![5.0e-5_f64; volumes.len()];

    let outcome = quasi_harmonic_point(
        &volumes,
        &free_energies,
        &entropies,
        &capacities,
        300.0,
        EosForm::Vinet,
    )
    .expect("a non-bracketing grid is a refusal, not an error");
    match outcome {
        QhaOutcome::Refused(reason) => {
            eprintln!("qha non-bracketing refusal: {reason}");
            assert!(
                reason.contains("could not be formed") && reason.contains("290"),
                "the refusal must name the problem and the window it was on: {reason}"
            );
        }
        QhaOutcome::Point(point) => panic!(
            "a monotonic F(V) has no minimum, but one was reported at {:.4}",
            point.volume
        ),
    }
}

/// The default options are the ones the docs describe: at least the minimum
/// number of volumes, a temperature ladder starting at 0 K, and the Vinet
/// form. A default that drifts from its documentation is a silent change of
/// every unqualified number.
#[test]
fn the_defaults_are_the_documented_ones() {
    let options = QhaOptions::default();
    assert!(
        options.scales.len() >= MINIMUM_VOLUMES,
        "the default grid must be fittable: {} scales",
        options.scales.len()
    );
    assert!(
        options.scales.iter().all(|scale| *scale > 0.0),
        "every default scale must be positive"
    );
    assert_eq!(
        options.temperatures.first().copied(),
        Some(0.0),
        "the ladder starts at 0 K so the zero-point end is visible"
    );
    assert!(
        options
            .temperatures
            .windows(2)
            .all(|pair| pair[1] > pair[0]),
        "the default temperature ladder must be increasing"
    );
    assert_eq!(options.replication, [1, 1, 1]);
    assert_eq!(options.form, gxtb_rs::elastic::eos::EosForm::Vinet);
}


#[test]
fn quasi_harmonic_columns_follow_one_birch_murnaghan_thermodynamic_potential() {
    use gxtb_rs::elastic::eos::EosForm;
    use gxtb_rs::phonon::qha::{QhaOutcome, quasi_harmonic_point};

    let vref = 100.0_f64;
    let tref = 300.0;
    let (a, b, s0, s1, c0) = (1.0, 0.2, 2e-5, -2e-5, 3e-6);
    let volumes = [0.94, 0.96, 0.98, 1.0, 1.02, 1.04, 1.06].map(|x| x*vref);
    let mut errors = [0.0_f64; 5];
    for c1 in [0.0, 1.7e-5] {
        for temperature in [100.0_f64, 300.0, 700.0] {
            let logarithm = (temperature/tref).ln();
            let y_sample = volumes.map(|v| (vref/v).powf(2.0/3.0)-1.0);
            let heat = y_sample.map(|y| c0+c1*y);
            let entropy = y_sample.map(|y| s0+s1*y+(c0+c1*y)*(logarithm+1.0));
            let free = y_sample.map(|y| a*y*y+b*y*y*y-temperature*(s0+s1*y)
                -temperature*(c0+c1*y)*logarithm);
            let result = quasi_harmonic_point(
                &volumes, &free, &entropy, &heat, temperature, EosForm::BirchMurnaghan3,
            ).unwrap();
            let QhaOutcome::Point(result) = result else { panic!("{result:?}") };
            let drive = temperature*(s1+c1*logarithm);
            let y = 2.0*drive/(2.0*a + (4.0*a*a+12.0*b*drive).sqrt());
            let z = 1.0+y;
            let volume = vref*z.powf(-1.5);
            let curvature = 2.0*a+6.0*b*y;
            let bulk = 4.0*z*z*curvature/(9.0*volume);
            let alpha = -1.5*(s1+c1*(logarithm+1.0))/(z*curvature);
            let cv = c0+c1*y;
            let difference = temperature*volume*bulk*alpha*alpha;
            let local = [(result.volume/volume-1.0).abs(), (result.bulk_modulus/bulk-1.0).abs(),
                         (result.thermal_expansion/alpha-1.0).abs(), (result.heat_capacity_v-cv).abs(),
                         (result.cp_minus_cv/difference-1.0).abs()];
            assert!(local[0] < 2.0e-6 && local[1] < 2.0e-6 && local[2] < 5.0e-7,
                    "{temperature}, c1={c1}, {local:?}");
            assert!(local[3] < 1.0e-11 && local[4] < 2.0e-6, "{temperature}, c1={c1}, {local:?}");
            assert!((result.heat_capacity_p - cv - difference).abs() < 1.0e-11);
            for (worst, error) in errors.iter_mut().zip(local) { *worst = worst.max(error); }
        }
    }
    println!("QHA maximum V, B, alpha, Cv and Cp-Cv errors {errors:?}");
}
