// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::collections::BTreeMap;

use gxtb_rs::anharmonic::{AnharmonicOptions, AnharmonicRoute, anharmonic_report};
use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::hessian::{FREQUENCY_AU_TO_CM, HessianOptions, atomic_mass, harmonic_analysis_report};
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::jet::builder::{
    CartesianOverlapSeed, Direction, JetDirections, MaterializeMask, MatrixKind, MomentGauge,
    materialize,
};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants_along};
use gxtb_rs::response::kernel_jet::FrozenKernelJet;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, analytic_quartic_force_constants_along,
};

#[test]
fn finite_field_frozen_fock_matches_the_fixed_origin_ao_dipole() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule = Molecule::new(
        [(1, [0.02, -0.04, 0.08]), (9, [0.2, -0.14, 1.82])]
            .into_iter()
            .map(|(atomic_number, position)| Atom {
                atomic_number,
                position,
            })
            .collect(),
        0,
    )
    .unwrap();
    let field = [0.004, -0.002, 0.007];
    let options = GeneratedScfOptions {
        electric_field: Some(field),
        // A raw AO integral has no SCF metric regularizer. Use its
        // unregularized metric here to test the exact operator identity.
        overlap_diagonal_shift: 0.0,
        ..Default::default()
    };
    let (_, state) = calculator
        .calculate_with_generated_state(&molecule, options.clone())
        .unwrap();
    assert!(state.scc_converged);
    let density = &state.scf.density;
    let pattern = [[-0.05, 0.02, -0.17], [0.11, -0.03, 0.35]];
    let jet = FrozenKernelJet::new(&calculator, &molecule, &options, &state, density);
    let taylor = jet
        .fock_taylor_along(&pattern, 4, std::slice::from_ref(density))
        .unwrap();
    assert_eq!(taylor.provenance, Provenance::Analytic);
    let channel = taylor
        .channels
        .iter()
        .find(|(id, _, _)| *id == "external_field")
        .unwrap();
    let taylor_field = channel.2.as_ref().unwrap();
    let pair = jet.fock_p_directions(&pattern, &pattern, density).unwrap();
    let pair_field = pair.channel("external_field").unwrap();
    assert!(
        pair_field
            .derivatives
            .iter()
            .all(|matrix| matrix.max_abs() == 0.0)
    );
    assert!(
        pair_field
            .second_density
            .iter()
            .all(|matrix| matrix.max_abs() == 0.0)
    );

    // The default population sign and equal atomic dipole partition give
    // V_field = F·r. Compare through fourth order to AO moments built about
    // a single laboratory origin, without the shell map or atomic partition.
    let seed = CartesianOverlapSeed::build(calculator.parameters(), &molecule, &options).unwrap();
    let directions = JetDirections::new(vec![Direction::Cartesian(pattern.to_vec())], 4).unwrap();
    let geometry = seed.seed_route_a::<1, 4, 5>(&directions).unwrap();
    let mut exact: Vec<_> = (0..=4)
        .map(|_| Matrix::zeros(density.nrows(), density.ncols()))
        .collect();
    for (axis, strength) in field.into_iter().enumerate() {
        let mut power = [0; 3];
        power[axis] = 1;
        let builder = seed
            .builder::<1, 4, 5>(
                &geometry,
                MatrixKind::Moment {
                    power,
                    gauge: MomentGauge::Origin,
                },
            )
            .unwrap();
        let moment = materialize(
            &builder,
            &MaterializeMask::up_to_degree(4).unwrap().allow_full(),
        )
        .unwrap();
        for (degree, reference) in exact.iter_mut().enumerate() {
            let part = moment.derivative(&[degree as u8]).unwrap();
            reference.add_assign(&part.scaled(strength)).unwrap();
        }
    }
    for (degree, (&factorial, reference)) in
        [1.0, 1.0, 2.0, 6.0, 24.0].iter().zip(&exact).enumerate()
    {
        let mut difference = taylor_field[degree].scaled(factorial);
        difference.add_assign(&reference.scaled(-1.0)).unwrap();
        println!(
            "Frozen external field order {degree}: AO maximum {:.7e}, deviation {:.7e}",
            reference.max_abs(),
            difference.max_abs()
        );
        assert!(reference.max_abs() > 1e-6);
        assert!(difference.max_abs() < 1e-10);
    }
    let mixed = pair
        .multi_index
        .iter()
        .position(|&alpha| alpha == [1, 1])
        .unwrap();
    let mut difference = pair_field.frozen[mixed].clone();
    difference.add_assign(&exact[2].scaled(-1.0)).unwrap();
    assert!(difference.max_abs() < 1e-10);
}

#[test]
fn field_aligned_hf_librations_match_reconverged_angular_curvatures() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let hf = |position| {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: 9,
                    position,
                },
            ],
            0,
        )
        .unwrap()
    };
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    let zero_field = options.clone();
    let point = |position, options: &GeneratedScfOptions| {
        let (result, state) = calculator
            .calculate_with_generated_state(&hf(position), options.clone())
            .unwrap();
        assert!(state.scc_converged);
        result
    };
    let orientation = point([0.0, 0.0, 1.75], &zero_field).dipole.unwrap()[2].signum();
    options.electric_field = Some([0.0, 0.0, orientation * 0.01]);
    options.include_derivative_buffers = true;
    let slope = |r: f64| point([0.0, 0.0, r], &options).gradient[1][2];
    let (mut low, mut high) = (1.4, 2.2);
    assert!(slope(low) < 0.0 && slope(high) > 0.0);
    for _ in 0..30 {
        let midpoint = 0.5 * (low + high);
        if slope(midpoint) < 0.0 {
            low = midpoint;
        } else {
            high = midpoint;
        }
    }
    let bond = 0.5 * (low + high);
    let geometry = hf([0.0, 0.0, bond]);
    let reference = point([0.0, 0.0, bond], &options);
    let gradient = reference.gradient[1][2];
    assert!(gradient.abs() < 2.0e-8);

    let analyze = |options| {
        harmonic_analysis_report(
            &calculator,
            &geometry,
            options,
            &HessianOptions::default(),
            &ResponseSolverConfig::default(),
        )
        .unwrap()
    };
    let report = analyze(&options);
    assert_eq!(report.hessian.provenance, Provenance::Analytic);
    assert!(report.hessian.converged);
    assert_eq!(
        report.frequencies_cm.iter().filter(|&&f| f == 0.0).count(),
        3
    );
    assert!(report.frequencies_cm[3] > 0.0);
    assert!(report.frequencies_cm[4] < report.frequencies_cm[5]);
    assert_eq!(
        analyze(&zero_field)
            .frequencies_cm
            .iter()
            .filter(|&&f| f == 0.0)
            .count(),
        5
    );

    options.include_derivative_buffers = false;
    let energy = reference.energy.free_energy();
    let reduced_mass = (atomic_mass(1).unwrap().recip() + atomic_mass(9).unwrap().recip()).recip();
    let inertia = reduced_mass * bond * bond;
    for tilt in 0..2 {
        let mut previous_error = f64::INFINITY;
        let mut previous: Option<f64> = None;
        for angle in [0.08_f64, 0.04, 0.02, 0.01] {
            let rotate = |angle: f64| {
                let mut position = [0.0, 0.0, bond * angle.cos()];
                position[tilt] = bond * angle.sin();
                point(position, &options).energy.free_energy()
            };
            let angular = (rotate(angle) + rotate(-angle) - 2.0 * energy) / angle.powi(2);
            // Remove the small gradient-acceleration term at the relaxed bond.
            let cartesian = angular + gradient * bond;
            let exact = report.hessian.cartesian[(3 + tilt, 3 + tilt)] * bond * bond;
            let error = (cartesian - exact).abs();
            assert!(
                error < previous_error,
                "tilt {tilt}, angle {angle}: {error}"
            );
            previous_error = error;
            if angle == 0.01 {
                let extrapolated = (4.0 * cartesian - previous.unwrap()) / 3.0;
                let frequency = FREQUENCY_AU_TO_CM * (extrapolated / inertia).sqrt();
                println!(
                    "HF bond {bond:.10} bohr, axis {tilt}, curvature {exact:.10} Eh/rad^2, \
                     Richardson {extrapolated:.10}, analytic {:.8} / FD {frequency:.8} cm^-1",
                    report.frequencies_cm[3 + tilt],
                );
                assert!((exact - extrapolated).abs() < 2.0e-8);
                assert!((frequency - report.frequencies_cm[3 + tilt]).abs() < 2.0e-3);
            }
            previous = Some(cartesian);
        }
    }
}

#[test]
fn field_aligned_hf_cubic_and_quartic_constants_match_all_reconverged_hessian_stencils() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut options = GeneratedScfOptions {
        electric_field: Some([0.0, 0.0, -0.01]),
        ..Default::default()
    };
    options.scf.energy_tolerance = 1e-12;
    options.scf.density_tolerance = 1e-10;
    options.scf.residual_tolerance = 1e-10;
    let mh = atomic_mass(1).unwrap();
    let mf = atomic_mass(9).unwrap();
    let mt = mh + mf;
    let inverse_sqrt_reduced_mass = (mh.recip() + mf.recip()).sqrt();
    let equilibrium = [[0.0; 3], [0.0, 0.0, 1.7376615223]];
    let patterns: Vec<Vec<[f64; 3]>> = (0..3)
        .map(|axis| {
            let mut pattern = vec![[0.0; 3]; 2];
            pattern[0][axis] = -mf / mt * inverse_sqrt_reduced_mass;
            pattern[1][axis] = mh / mt * inverse_sqrt_reduced_mass;
            pattern
        })
        .collect();
    let structure = |delta: [f64; 3]| {
        let mut positions = equilibrium;
        for (direction, displacement) in patterns.iter().zip(delta) {
            for (position, pattern) in positions.iter_mut().zip(direction) {
                for a in 0..3 {
                    position[a] += displacement * pattern[a];
                }
            }
        }
        Molecule::new(
            [1, 9]
                .into_iter()
                .zip(positions)
                .map(|(atomic_number, position)| Atom {
                    atomic_number,
                    position,
                })
                .collect(),
            0,
        )
        .unwrap()
    };
    let triples: Vec<_> = (0..3)
        .flat_map(|a| (a..3).flat_map(move |b| (b..3).map(move |c| [a, b, c])))
        .collect();
    let quartets: Vec<_> = triples
        .iter()
        .flat_map(|&[a, b, c]| (c..3).map(move |d| [a, b, c, d]))
        .collect();
    let geometry = structure([0.0; 3]);
    let cubic = analytic_cubic_force_constants_along(
        &calculator,
        &geometry,
        &options,
        &AnalyticCubicOptions::default(),
        &patterns,
        &triples,
    )
    .unwrap();
    let quartic = analytic_quartic_force_constants_along(
        &calculator,
        &geometry,
        &options,
        &AnalyticQuarticOptions::default(),
        &patterns,
        &quartets,
    )
    .unwrap();
    assert!(cubic.converged && quartic.converged);
    assert_eq!(cubic.provenance, Provenance::Analytic);
    assert_eq!(quartic.provenance, Provenance::Analytic);
    assert!(cubic.max_residual.is_finite() && quartic.max_residual.is_finite());
    let component = |indices: [usize; 4]| {
        quartic.values[quartets.iter().position(|&key| key == indices).unwrap()]
    };
    let transverse = component([0, 0, 1, 1]);
    assert!(transverse.abs() > 1e-4);
    for axis in [0, 1] {
        assert!((component([axis; 4]) - 3.0 * transverse).abs() < 2e-8);
    }
    assert!((component([0, 0, 2, 2]) - component([1, 1, 2, 2])).abs() < 2e-8);
    assert!(cubic.values.iter().any(|value| value.abs() > 0.1));

    let hessian = |delta: [f64; 3]| {
        let report =
            gxtb_rs::hessian::analytic_hessian_report(&calculator, &structure(delta), &options)
                .unwrap();
        assert!(report.converged && report.provenance == Provenance::Analytic);
        let mut reduced = [[0.0_f64; 3]; 3];
        for (a, left) in patterns.iter().enumerate() {
            for (b, right) in patterns.iter().enumerate() {
                for (i, x) in left.iter().flatten().enumerate() {
                    for (j, y) in right.iter().flatten().enumerate() {
                        reduced[a][b] += x * report.cartesian[(i, j)] * y;
                    }
                }
            }
        }
        reduced
    };
    let origin = hessian([0.0; 3]);
    let exact: Vec<_> = cubic
        .values
        .iter()
        .chain(&quartic.values)
        .copied()
        .collect();
    let mut coarse: Option<Vec<f64>> = None;
    let mut final_error = [0.0_f64; 2];
    for h in [0.04_f64, 0.02, 0.01, 0.005] {
        let mut evaluated = BTreeMap::new();
        let mut get = |axes: &[(usize, i32)]| {
            let mut index = [0; 3];
            for &(axis, sign) in axes {
                index[axis] += sign;
            }
            *evaluated
                .entry(index)
                .or_insert_with(|| hessian(index.map(|v| v as f64 * h)))
        };
        let third = triples
            .iter()
            .map(|&[a, b, c]| (get(&[(a, 1)])[b][c] - get(&[(a, -1)])[b][c]) / (2.0 * h))
            .collect::<Vec<_>>();
        let fourth = quartets.iter().map(|&[a, b, c, d]| {
            if a == b {
                return (get(&[(a, 1)])[c][d] + get(&[(a, -1)])[c][d] - 2.0 * origin[c][d])
                    / h.powi(2);
            }
            (get(&[(a, 1), (b, 1)])[c][d]
                - get(&[(a, 1), (b, -1)])[c][d]
                - get(&[(a, -1), (b, 1)])[c][d]
                + get(&[(a, -1), (b, -1)])[c][d])
                / (4.0 * h.powi(2))
        });
        let values: Vec<_> = third.into_iter().chain(fourth).collect();
        let mut raw = [0.0_f64; 2];
        final_error = [0.0; 2];
        for (i, (a, b)) in exact.iter().zip(&values).enumerate() {
            let order = usize::from(i >= triples.len());
            raw[order] = raw[order].max((a - b).abs());
            if let Some(previous) = &coarse {
                final_error[order] =
                    final_error[order].max((a - (4.0 * b - previous[i]) / 3.0).abs());
            }
        }
        println!(
            "HF at -0.01 a.u.: h={h:.3}, maximum FC3/FC4 error: {raw:?}, Richardson {final_error:?}"
        );
        coarse = Some(values);
    }
    assert!(
        final_error[0] < 1e-7 && final_error[1] < 5e-7,
        "{final_error:?}"
    );

    let report = anharmonic_report(
        &calculator,
        &geometry,
        &options,
        &AnharmonicOptions::default(),
    )
    .unwrap();
    assert_eq!(report.force_field.provenance, Provenance::Analytic);
    assert_eq!(report.force_field.modes(), 3);
    assert!(!report.coriolis_applied);
    assert!(report.coriolis.watson_zero_point_cm.is_none());
    assert!(report.vpt2.fundamental_cm.iter().all(|v| v.is_finite()));
    assert!(
        report
            .vpt2
            .polyads
            .iter()
            .any(|block| block.occupations.contains(&vec![1, 0, 0]))
    );
    let numerical = anharmonic_report(
        &calculator,
        &geometry,
        &options,
        &AnharmonicOptions {
            route: AnharmonicRoute::ModeDifferenced,
            mode_step: 0.01,
            richardson: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        numerical.force_field.provenance,
        Provenance::FiniteDifference { .. }
    ));
    for (analytic, numerical) in report
        .vpt2
        .fundamental_cm
        .iter()
        .zip(numerical.vpt2.fundamental_cm)
    {
        assert!(
            (analytic - numerical).abs() < 1e-3,
            "{analytic} vs {numerical}"
        );
    }
    for (delta, reason) in [
        ([0.0, 0.0, 0.03], "stationary point"),
        ([0.03, 0.0, 0.0], "aligned with the field"),
    ] {
        let error = anharmonic_report(
            &calculator,
            &structure(delta),
            &options,
            &AnharmonicOptions::default(),
        )
        .unwrap_err();
        assert!(error.to_string().contains(reason));
    }
}

#[test]
fn field_aligned_open_shell_h2_plus_retains_degenerate_librations() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let bond = 1.8506879985332487;
    let molecule = Molecule::with_charge_and_multiplicity(
        [-0.5 * bond, 0.5 * bond]
            .map(|z| Atom {
                atomic_number: 1,
                position: [0.0, 0.0, z],
            })
            .to_vec(),
        1,
        2,
    )
    .unwrap();
    let mut scf = GeneratedScfOptions {
        electric_field: Some([0.0, 0.0, 0.02]),
        ..Default::default()
    };
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.density_tolerance = 1e-10;
    scf.scf.residual_tolerance = 1e-10;
    let reference =
        anharmonic_report(&calculator, &molecule, &scf, &AnharmonicOptions::default()).unwrap();
    assert_eq!(reference.force_field.provenance, Provenance::Analytic);
    assert_eq!(reference.force_field.modes(), 3);
    assert!(!reference.coriolis_applied);
    let [x, y, stretch] = reference.vpt2.fundamental_cm[..] else {
        panic!("three internal modes");
    };
    assert!((x - y).abs() < 1e-8 && x > 150.0 && stretch > 2000.0);
    let mut previous: Option<[f64; 3]> = None;
    let mut previous_error = f64::INFINITY;
    for step in [0.04, 0.02, 0.01, 0.005] {
        let numerical = anharmonic_report(
            &calculator,
            &molecule,
            &scf,
            &AnharmonicOptions {
                route: AnharmonicRoute::ModeDifferenced,
                mode_step: step,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(matches!(
            numerical.force_field.provenance,
            Provenance::FiniteDifference { .. }
        ));
        let current: [f64; 3] = numerical.vpt2.fundamental_cm.try_into().unwrap();
        let error = (current[0] - x).abs();
        assert!(error < previous_error);
        if step == 0.005 {
            let coarse = previous.unwrap();
            for (i, expected) in [x, y, stretch].into_iter().enumerate() {
                let extrapolated = (4.0 * current[i] - coarse[i]) / 3.0;
                println!(
                    "H2+ finite-field fundamental {i}: {expected:.10} vs {extrapolated:.10} cm^-1"
                );
                assert!((expected - extrapolated).abs() < 5e-4);
            }
        }
        previous_error = error;
        previous = Some(current);
    }
}
