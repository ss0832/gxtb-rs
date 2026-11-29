// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Opt-in wall-time probe. Run alone, release, fixed RAYON_NUM_THREADS.
//! Network time excludes SCF parameter-response work, reported separately.
use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{CoordinateUnit, Molecule};
use gxtb_rs::nn::{Architecture, NnModel};
use gxtb_rs::parameters::ParameterStore;
use std::hint::black_box;
use std::time::Instant;

fn median(mut run: impl FnMut(), repeats: usize) -> f64 {
    run(); // warm caches; exclude initialization
    let mut elapsed = Vec::new();
    for _ in 0..repeats {
        let start = Instant::now();
        run();
        elapsed.push(start.elapsed().as_secs_f64());
    }
    elapsed.sort_by(f64::total_cmp);
    elapsed[elapsed.len() / 2]
}

#[test]
#[ignore = "performance measurement, run alone with --release --ignored --nocapture"]
fn nn_overhead() {
    let preset = std::env::var("NN_PERF_PRESET").unwrap_or_else(|_| "unified".into());
    let path = std::env::var("NN_PERF_XYZ").unwrap_or_else(|_| "data/water.xyz".into());
    let stages =
        std::env::var("NN_PERF_STAGES").unwrap_or_else(|_| "energy,gradient,hessian".into());
    let repeats = std::env::var("NN_PERF_REPEATS")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(3);
    assert!(repeats > 0);
    let molecule = Molecule::from_xyz_file(&path, CoordinateUnit::Angstrom).unwrap();
    let species: Vec<_> = molecule.atoms().iter().map(|a| a.atomic_number).collect();
    let architecture = Architecture::named(&preset).unwrap();
    let species_mode = std::env::var("NN_PERF_SPECIES").unwrap_or_else(|_| "all".into());
    let mut model = match species_mode.as_str() {
        "all" => NnModel::new(architecture, 2026).unwrap(),
        "fixture" => NnModel::with_species(architecture, &species, 2026).unwrap(),
        _ => panic!("NN_PERF_SPECIES must be all or fixture"),
    };
    let mut rng = gxtb_rs::nn::layers::SplitMix64::new(708);
    // Nonzero heads with the production fan-in initialized encoder. Never
    // benchmark a zero-output shortcut as representative trained inference.
    for spec in model.tensor_layout() {
        if (spec.name.starts_with("readout.") || spec.name.starts_with("global."))
            && spec.name.ends_with(".2.weight")
        {
            for w in &mut model.parameters[spec.offset..spec.offset + spec.len] {
                *w =
                    0.02 * rng.next_symmetric() / (model.architecture.readout_hidden as f64).sqrt();
            }
        }
    }
    assert!(model.predict(&molecule).unwrap().max_abs() > 1e-9);
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1e-12;
    options.scf.density_tolerance = 1e-10;
    options.scf.residual_tolerance = 1e-10;
    println!(
        "NN_PERF_CONFIG preset={preset} species={species_mode} atoms={} weights={} threads={} repeats={repeats} xyz={path}",
        molecule.len(),
        model.parameter_count(),
        rayon::current_num_threads()
    );
    println!("NN_PERF_CSV stage,gxtb_s,network_s,network_percent");
    if stages.contains("energy") {
        let mut energy_options = options.clone();
        energy_options.include_derivative_buffers = false;
        let base = median(
            || {
                black_box(
                    calculator
                        .calculate_with_generated_state(&molecule, energy_options.clone())
                        .unwrap(),
                );
            },
            repeats,
        );
        let network = median(
            || {
                black_box(model.predict(&molecule).unwrap());
            },
            repeats,
        );
        println!(
            "NN_PERF_CSV energy,{base:.9},{network:.9},{:.6}",
            100.0 * network / base
        );
    }
    if stages.contains("gradient") {
        let base = median(
            || {
                black_box(
                    calculator
                        .calculate_with_generated_scf(&molecule, options.clone())
                        .unwrap(),
                );
            },
            repeats,
        );
        let (_, state, shifts) =
            gxtb_rs::nn::with_model(&calculator, &model, &molecule, options.clone()).unwrap();
        let start = Instant::now();
        let slopes = gxtb_rs::nn::energy_gradient_hybrid_from_state(
            &calculator,
            &molecule,
            &options,
            &state,
            &shifts,
            gxtb_rs::nn::DEFAULT_RAW_STEP,
        )
        .unwrap();
        println!(
            "NN_PERF_REFERENCE_JET_ADJOINT_S {:.9}",
            start.elapsed().as_secs_f64()
        );
        let network = median(
            || {
                let (_, cache) = model.forward(&molecule, true).unwrap();
                let mut gradient = vec![[0.0; 3]; molecule.len()];
                model
                    .backward_positions(&molecule, &cache, &slopes, &mut gradient)
                    .unwrap();
                black_box(gradient);
            },
            repeats,
        );
        println!(
            "NN_PERF_CSV gradient,{base:.9},{network:.9},{:.6}",
            100.0 * network / base
        );
    }
    if stages.contains("hessian") {
        let base = median(
            || {
                let report =
                    gxtb_rs::hessian::analytic_hessian_report(&calculator, &molecule, &options)
                        .unwrap();
                assert!(report.converged, "baseline Hessian did not converge");
                black_box(report);
            },
            repeats,
        );
        let network = median(
            || {
                black_box(
                    model
                        .nuclear_derivatives(&molecule)
                        .unwrap()
                        .bounded()
                        .unwrap(),
                );
            },
            repeats,
        );
        println!(
            "NN_PERF_CSV hessian,{base:.9},{network:.9},{:.6}",
            100.0 * network / base
        );
    }
    if stages.contains("contracted") {
        // The contracted route of the NN-xTB Hessian (design §12, NN-xTB performance):
        // every output's Jacobian and the slope-contracted Hessian
        // `Σ_s μ_s ∇²x_s` along all 3N Cartesian directions. The slopes `μ`
        // (the physics adjoint) are formed outside the timed network call.
        let base = median(
            || {
                let report =
                    gxtb_rs::hessian::analytic_hessian_report(&calculator, &molecule, &options)
                        .unwrap();
                assert!(report.converged, "baseline Hessian did not converge");
                black_box(report);
            },
            repeats,
        );
        let (_, state, shifts) =
            gxtb_rs::nn::with_model(&calculator, &model, &molecule, options.clone()).unwrap();
        let slopes = gxtb_rs::nn::energy_gradient_hybrid_from_state(
            &calculator,
            &molecule,
            &options,
            &state,
            &shifts,
            gxtb_rs::nn::DEFAULT_RAW_STEP,
        )
        .unwrap();
        let n = molecule.len();
        let directions: Vec<Vec<[f64; 3]>> = (0..3 * n)
            .map(|c| {
                let mut d = vec![[0.0; 3]; n];
                d[c / 3][c % 3] = 1.0;
                d
            })
            .collect();
        let network = median(
            || {
                black_box(
                    model
                        .contracted_hessian_products(&molecule, &slopes, &directions)
                        .unwrap(),
                );
            },
            repeats,
        );
        println!(
            "NN_PERF_CSV hessian_contracted,{base:.9},{network:.9},{:.6}",
            100.0 * network / base
        );
    }
    if stages.split(',').any(|stage| stage.trim() == "total") {
        let base = median(
            || {
                let report =
                    gxtb_rs::hessian::analytic_hessian_report(&calculator, &molecule, &options)
                        .unwrap();
                assert!(report.converged, "baseline Hessian did not converge");
                black_box(report);
            },
            repeats,
        );
        let mut verdict = None;
        let total = median(
            || {
                let report = gxtb_rs::nn::hessian::consistent_analytic_hessian(
                    &calculator,
                    &model,
                    &molecule,
                    &options,
                    &gxtb_rs::response::ResponseSolverConfig::default(),
                )
                .unwrap();
                assert!(report.converged, "NN-xTB Hessian did not converge");
                verdict = Some((
                    report.max_residual,
                    report.antisymmetry,
                    report.path_slots,
                    report.pair_evaluations,
                ));
                black_box(report);
            },
            repeats,
        );
        println!(
            "NN_PERF_CSV hessian_total,{base:.9},{total:.9},{:.6}",
            100.0 * total / base
        );
        println!(
            "NN_PERF_CSV hessian_additional,{base:.9},{:.9},{:.6}",
            total - base,
            100.0 * (total - base) / base
        );
        println!("NN_PERF_HESSIAN_VERDICT residual_antisymmetry_slots_pairs={verdict:?}");
    }
    // `NN_PERF_ALL_SCOPES` prints every profiled scope (the physics ones of the
    // NN-xTB Hessian included), not only the network's.
    let all_scopes = std::env::var_os("NN_PERF_ALL_SCOPES").is_some();
    for sample in gxtb_rs::profiler::profile_snapshot() {
        if all_scopes || sample.label.starts_with("nn.") {
            println!(
                "NN_PERF_SCOPE {} {} {:.6}",
                sample.label,
                sample.calls,
                sample.total.as_secs_f64()
            );
        }
    }
}

#[test]
#[ignore = "checkpoint startup timing; set NN_PERF_CHECKPOINT to an existing .gxnn"]
fn checkpoint_startup() {
    let path = std::env::var("NN_PERF_CHECKPOINT").expect("NN_PERF_CHECKPOINT");
    let elapsed = median(
        || {
            let model = gxtb_rs::nn::checkpoint::load(&path).unwrap();
            assert_eq!(
                (
                    model.architecture.layers,
                    model.architecture.channels,
                    model.architecture.lmax
                ),
                (4, 256, 3)
            );
            black_box(model);
        },
        3,
    );
    println!("NN_PERF_CHECKPOINT_S {elapsed:.9}");
    for sample in gxtb_rs::profiler::profile_snapshot() {
        if sample.label.starts_with("nn.checkpoint.") {
            println!(
                "NN_PERF_SCOPE {} {} {:.6}",
                sample.label,
                sample.calls,
                sample.total.as_secs_f64()
            );
        }
    }
}
