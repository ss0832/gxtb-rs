// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §12 (the scaling measurement gate) smoke gate for `tools/scaling_probe.rs`.
//!
//! This suite deliberately asserts NO performance number. Absolute timings on a
//! shared box are noise, and a threshold on them would either be so loose it
//! passes anything or so tight it fails on a busy afternoon. What it does pin is
//! that the harness itself still measures what it claims to:
//!
//!  * the report carries exactly the requested stages and sizes;
//!  * every measured stage produced `--repeats` finite, strictly positive wall
//!    times, with `min <= median`;
//!  * no stage FAILED (a stage that cannot run must be `Skipped` with a reason,
//!    which is how an unsupported combination is meant to surface);
//!  * every fit with two or more points has a finite exponent, residual and R^2;
//!  * the least-squares fitter recovers a known exponent exactly;
//!  * and — the non-vacuous physics check — the SCF energy PER WATER MOLECULE
//!    converges with cluster size. The probe's monomers are rigid, so the
//!    intramolecular energy per monomer is size-independent by construction and
//!    only the intermolecular part may drift; a fixture generator that produced
//!    overlapping atoms, a wrong element, or a silently unconverged SCF would
//!    break this without needing a reference number.
//!
//! The example is pulled in as a module rather than executed as a binary, so the
//! assertions run against `run_probe`'s typed report instead of parsed stdout.

#[allow(dead_code)]
#[path = "../tools/scaling_probe.rs"]
mod scaling_probe;

use scaling_probe::{ProbeConfig, ProbeReport, Stage, StageStatus, fit_power_law, water_cluster};

/// Molecular water-cluster probe configuration with the noise knobs turned
/// down: one repeat (the smoke gate tests structure, not timing) and no
/// progress chatter.
fn config(sizes: &[usize], stages: &[Stage]) -> ProbeConfig {
    ProbeConfig {
        sizes: sizes.to_vec(),
        stages: stages.to_vec(),
        repeats: 1,
        verbose: false,
        ..ProbeConfig::default()
    }
}

/// Every structural invariant the report is supposed to guarantee.
fn assert_report_is_sound(report: &ProbeReport, config: &ProbeConfig) {
    let mut expected_sizes = config.sizes.clone();
    expected_sizes.sort_unstable();
    expected_sizes.dedup();
    let actual_sizes: Vec<usize> = report.points.iter().map(|point| point.requested).collect();
    assert_eq!(
        actual_sizes, expected_sizes,
        "the report must carry exactly the requested sizes, ascending"
    );

    let expected_stages: Vec<Stage> = Stage::ALL
        .into_iter()
        .filter(|stage| config.stages.contains(stage))
        .collect();
    assert_eq!(
        report.stages, expected_stages,
        "the report must carry exactly the requested stages, in execution order"
    );

    let failures = report.failures();
    assert!(
        failures.is_empty(),
        "no stage may FAIL (an unrunnable stage must be Skipped with a reason): {failures:?}"
    );

    for point in &report.points {
        assert!(
            point.atoms > 0,
            "size {} produced no atoms",
            point.requested
        );
        assert!(
            point.ao_count.is_some(),
            "size {} never recorded an AO count; the SCF stage should have filled it",
            point.requested
        );
        let nao = point.ao_count.expect("ao count");
        assert!(
            nao >= point.atoms,
            "nao ({nao}) below the atom count ({}) is not a basis this model can have",
            point.atoms
        );

        let stage_order: Vec<Stage> = point.stages.iter().map(|entry| entry.stage).collect();
        assert_eq!(
            stage_order, expected_stages,
            "size {} lists its stages out of order",
            point.requested
        );

        for measurement in &point.stages {
            if measurement.status != StageStatus::Measured {
                assert!(
                    measurement.status.reason().is_some(),
                    "a non-measured stage must say why"
                );
                continue;
            }
            assert_eq!(
                measurement.wall_seconds.len(),
                config.repeats,
                "{} at {} atoms recorded {} timings for {} repeats",
                measurement.stage.name(),
                point.atoms,
                measurement.wall_seconds.len(),
                config.repeats
            );
            for wall in &measurement.wall_seconds {
                assert!(
                    wall.is_finite() && *wall > 0.0,
                    "{} at {} atoms recorded a non-positive or non-finite wall time {wall}",
                    measurement.stage.name(),
                    point.atoms
                );
            }
            let median = measurement.wall_median_seconds.expect("median wall time");
            let minimum = measurement.wall_min_seconds.expect("minimum wall time");
            assert!(
                median.is_finite() && median > 0.0,
                "{} at {} atoms has a non-positive median {median}",
                measurement.stage.name(),
                point.atoms
            );
            assert!(
                minimum <= median * (1.0 + 1.0e-12),
                "{} at {} atoms reports a minimum {minimum} above its median {median}",
                measurement.stage.name(),
                point.atoms
            );
            assert!(
                measurement.scalar.is_some_and(f64::is_finite),
                "{} at {} atoms produced no finite {}",
                measurement.stage.name(),
                point.atoms,
                measurement.stage.scalar_name()
            );
        }
    }

    for stage_fit in &report.fits {
        if stage_fit.atoms.len() < 2 {
            continue;
        }
        let fit = stage_fit
            .time_fit
            .unwrap_or_else(|| panic!("{} has points but no fit", stage_fit.stage.name()));
        assert!(
            fit.exponent.is_finite()
                && fit.rms_log_residual.is_finite()
                && fit.r_squared.is_finite(),
            "{} produced a non-finite fit: {fit:?}",
            stage_fit.stage.name()
        );
        assert_eq!(
            fit.points,
            stage_fit.atoms.len(),
            "{} fitted a different number of points than it recorded",
            stage_fit.stage.name()
        );
    }
}

/// `E_scf / N_waters` must converge with cluster size.
///
/// Returns the largest relative step between consecutive sizes so the caller can
/// print it — the measured value on the pinned environment is ~1.5e-4, three
/// orders below the assertion band, which is what makes this a real check rather
/// than a formality.
fn assert_energy_per_monomer_converges(report: &ProbeReport, tolerance: f64) -> f64 {
    let per_monomer: Vec<(usize, f64)> = report
        .points
        .iter()
        .filter_map(|point| {
            let measurement = point.stage(Stage::Scf)?;
            if measurement.status != StageStatus::Measured {
                return None;
            }
            let energy = measurement.scalar?;
            assert!(
                energy.is_finite() && energy < 0.0,
                "a water cluster with a positive or non-finite SCF energy ({energy}) is not \
                 a converged calculation"
            );
            Some((point.units, energy / point.units as f64))
        })
        .collect();
    assert!(
        per_monomer.len() >= 2,
        "the convergence check needs at least two measured SCF sizes"
    );

    let mut worst = 0.0_f64;
    for window in per_monomer.windows(2) {
        let (small_units, small) = window[0];
        let (large_units, large) = window[1];
        let relative = ((large - small) / small).abs();
        assert!(
            relative <= tolerance,
            "E_scf per water moved from {small:.9} Eh ({small_units} waters) to \
             {large:.9} Eh ({large_units} waters), a relative step of {relative:.3e} \
             above the {tolerance:.1e} band -- the generated cluster is not physically sane"
        );
        worst = worst.max(relative);
    }
    worst
}

/// Always on: two tiny clusters, SCF + analytic gradient, one repeat. A few
/// seconds in release.
#[test]
fn scaling_probe_report_is_structurally_sound_and_physically_sane() {
    let config = config(&[12, 24], &[Stage::Scf, Stage::Gradient]);
    let report = scaling_probe::run_probe(&config).expect("probe run");
    assert_report_is_sound(&report, &config);
    let worst = assert_energy_per_monomer_converges(&report, 5.0e-3);
    println!(
        "scaling_smoke: worst relative step in E_scf per water = {worst:.3e}; \
         scf exponent = {:?}",
        report.fit(Stage::Scf).and_then(|entry| entry.time_fit)
    );
}

/// A stage that cannot run for this fixture must be SKIPPED with a reason, not
/// silently dropped and not failed: that distinction is the whole reason the
/// probe reports a status rather than a bare number.
#[test]
fn unsupported_stage_is_skipped_with_a_reason_not_failed() {
    let config = config(&[12, 24], &[Stage::Scf, Stage::Stress]);
    let report = scaling_probe::run_probe(&config).expect("probe run");
    assert_report_is_sound(&report, &config);
    for point in &report.points {
        let stress = point.stage(Stage::Stress).expect("stress entry present");
        match &stress.status {
            StageStatus::Skipped(reason) => assert!(
                reason.contains("periodic"),
                "the molecular stress skip must name the periodic cell: {reason}"
            ),
            other => panic!("molecular stress must be Skipped, got {other:?}"),
        }
        assert!(
            stress.wall_median_seconds.is_none(),
            "a skipped stage must not carry a timing"
        );
    }
    assert!(
        report
            .fit(Stage::Stress)
            .is_some_and(|entry| entry.time_fit.is_none()),
        "a stage with no measured point must not report an exponent"
    );
}

/// The fitter is the part of the harness that turns timings into the CLAIM, so
/// it gets an exact test: an exactly quadratic synthetic series must return
/// p = 2 with zero residual and R^2 = 1.
#[test]
fn power_law_fit_recovers_a_known_exponent() {
    let atoms: Vec<f64> = vec![8.0, 16.0, 32.0, 64.0, 128.0];
    let times: Vec<f64> = atoms.iter().map(|n| 3.5e-4 * n.powf(2.0)).collect();
    let fit = fit_power_law(&atoms, &times).expect("fit");
    assert!(
        (fit.exponent - 2.0).abs() < 1.0e-12,
        "exponent {} is not 2",
        fit.exponent
    );
    assert!(
        (fit.log_prefactor - 3.5e-4_f64.ln()).abs() < 1.0e-12,
        "prefactor {} is not ln(3.5e-4)",
        fit.log_prefactor
    );
    assert!(fit.rms_log_residual < 1.0e-12, "residual is not zero");
    assert!((fit.r_squared - 1.0).abs() < 1.0e-12, "R^2 is not 1");
    assert_eq!(fit.points, 5);

    // Degenerate inputs must return None rather than a NaN dressed as a
    // measurement.
    assert!(fit_power_law(&[8.0], &[1.0]).is_none(), "one point");
    assert!(
        fit_power_law(&[8.0, 8.0], &[1.0, 2.0]).is_none(),
        "a single distinct abscissa has no exponent"
    );
    assert!(
        fit_power_law(&[8.0, 16.0], &[1.0, 0.0]).is_none(),
        "a zero time cannot enter a log fit"
    );
}

/// The fixtures must be a deterministic function of the seed, or a rerun is not
/// a rerun and the baseline numbers mean nothing.
#[test]
fn water_cluster_is_deterministic_in_its_seed() {
    let a = water_cluster(7, 20_260_902).expect("cluster");
    let b = water_cluster(7, 20_260_902).expect("cluster");
    let c = water_cluster(7, 20_260_903).expect("cluster");
    assert_eq!(a.len(), 21, "7 rigid water monomers are 21 atoms");
    for (left, right) in a.atoms().iter().zip(b.atoms()) {
        assert_eq!(left.atomic_number, right.atomic_number);
        for axis in 0..3 {
            assert_eq!(
                left.position[axis].to_bits(),
                right.position[axis].to_bits(),
                "the same seed must reproduce bit-identical coordinates"
            );
        }
    }
    assert!(
        a.atoms()
            .iter()
            .zip(c.atoms())
            .any(|(left, right)| left.position != right.position),
        "a different seed must move the cluster"
    );

    // The rigid monomer is what makes E/N converge; assert the O-H distances
    // survived the random orientation.
    let reference = (a.atoms()[1].position[0] - a.atoms()[0].position[0]).powi(2)
        + (a.atoms()[1].position[1] - a.atoms()[0].position[1]).powi(2)
        + (a.atoms()[1].position[2] - a.atoms()[0].position[2]).powi(2);
    for molecule in 0..7 {
        for hydrogen in 1..3 {
            let o = a.atoms()[3 * molecule].position;
            let h = a.atoms()[3 * molecule + hydrogen].position;
            let d2 = (h[0] - o[0]).powi(2) + (h[1] - o[1]).powi(2) + (h[2] - o[2]).powi(2);
            // Relative, not absolute: the rotation is an orthogonal map applied
            // in floating point, so the invariant is preserved to rounding, not
            // to the bit.
            assert!(
                (d2 - reference).abs() <= 1.0e-12 * reference,
                "monomer {molecule} H{hydrogen} is at r^2 = {d2}, not the rigid \
                 O-H distance r^2 = {reference}"
            );
        }
    }
}

/// The 16/32-water pair the brief names. Ignored by default: on a loaded box the
/// 96-atom analytic gradient alone runs tens of seconds, so it is kept as an
/// on-demand gate (`cargo test --release --test scaling_smoke -- --ignored`)
/// rather than a suite tax.
#[test]
#[ignore = "minutes on a loaded box; run explicitly with --ignored"]
fn scaling_probe_sixteen_and_thirtytwo_water_clusters() {
    let config = config(&[48, 96], &[Stage::Scf, Stage::Gradient]);
    let report = scaling_probe::run_probe(&config).expect("probe run");
    assert_report_is_sound(&report, &config);
    let worst = assert_energy_per_monomer_converges(&report, 5.0e-3);
    println!("scaling_smoke (16/32 waters): worst relative E/N step = {worst:.3e}");
    println!("{}", scaling_probe::format_report(&report));
}
