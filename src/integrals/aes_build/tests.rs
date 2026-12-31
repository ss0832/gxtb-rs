// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
use super::*;
use crate::hessian::overlap::RawOverlapHessianContext;
use crate::molecule::CoordinateUnit;

fn compare(actual: &AesPairDerivativeData, expected: &AesPairDerivativeData) -> usize {
    let check = |a: f64, b: f64| {
        assert!(a.is_finite() && b.is_finite());
        assert!(
            (a - b).abs() <= 2e-12 * (1.0 + b.abs()),
            "{a:.16e} vs {b:.16e}"
        );
    };
    for (a, b) in actual
        .dipole_gradients
        .iter()
        .chain(&actual.second_moment_gradients)
        .zip(
            expected
                .dipole_gradients
                .iter()
                .chain(&expected.second_moment_gradients),
        )
    {
        for axis in 0..3 {
            check(a.d_center_a[axis], b.d_center_a[axis]);
            check(a.d_center_b[axis], b.d_center_b[axis]);
            check(a.d_origin[axis], b.d_origin[axis]);
            let scale =
                a.d_center_a[axis].abs() + a.d_center_b[axis].abs() + a.d_origin[axis].abs();
            assert!(
                (a.d_center_a[axis] + a.d_center_b[axis] + a.d_origin[axis]).abs()
                    <= 2e-12 * (1.0 + scale)
            );
        }
    }
    let mut active = 0;
    for (a, b) in actual.response.iter().zip(&expected.response) {
        match (a, b) {
            (Some(a), Some(b)) => {
                for (&a, &b) in a.iter().zip(b) {
                    check(a, b);
                    if b.abs() > 1e-8 {
                        active += 1;
                    }
                }
            }
            (None, None) => (),
            _ => panic!("coefficient-response mask differs"),
        }
    }
    active
}

#[test]
fn paired_gauges_match_independent_integrals_and_translation_rule() {
    let parameters = ParameterStore::from_path("data/parameters").unwrap();
    let mut checked = 0;
    let mut responses = 0;
    let mut highest_l = 0;
    for path in [
        "data/water.xyz",
        "validation/oracle/parity_cases/cisplatin.xyz",
    ] {
        let molecule = Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).unwrap();
        let mut options = GeneratedScfOptions::default();
        let context =
            RawOverlapHessianContext::build(&parameters, &molecule, &options, 1e-4).unwrap();
        let shells = context.shells();
        highest_l = highest_l.max(shells.iter().map(|s| s.angular_momentum).max().unwrap());
        let nao = shells.last().map(|s| s.ao_offset + s.ao_count).unwrap();
        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                density[(i, j)] = (0.37 * (i + j + 1) as f64).cos() / nao as f64;
            }
        }
        // Preserve the actual production enumeration, including onsite singleton items.
        let items = aes_moment_derivative_work_items(&molecule, shells).unwrap();
        for have_dq in [false, true] {
            options.initial_charge_derivatives =
                have_dq.then(|| vec![vec![[0.0; 3]; molecule.len()]; molecule.len()]);
            let mut index = 0;
            while index < items.len() {
                if items[index].weight == 1.0 {
                    index += 1;
                    continue;
                }
                let a = &items[index];
                let b = &items[index + 1];
                let (actual_a, actual_b) =
                    compute_aes_pair_derivative_data_gauges(shells, &density, &options, a, b)
                        .unwrap();
                responses += compare(
                    &actual_a,
                    &compute_aes_pair_derivative_data(shells, &density, &options, a).unwrap(),
                );
                responses += compare(
                    &actual_b,
                    &compute_aes_pair_derivative_data(shells, &density, &options, b).unwrap(),
                );
                checked += 1;
                index += 2;
            }
            // Non-home images: test both different-atom and same-shell/same-atom pairs.
            // The latter must retain response while its Cartesian geometry leg is zero.
            for (li, ri) in [(0, 0), (0, shells.len() - 1)] {
                let translation = [1.2, -0.7, 0.4];
                let right_origin = std::array::from_fn(|k| shells[ri].center[k] + translation[k]);
                let a = AesDerivativeWorkItem {
                    left_index: li,
                    right_index: ri,
                    same_shell: li == ri,
                    target_atom: shells[li].atom_index,
                    origin: shells[li].center,
                    weight: 0.5,
                    translation,
                };
                let b = AesDerivativeWorkItem {
                    origin: right_origin,
                    target_atom: shells[ri].atom_index,
                    ..a
                };
                let (actual_a, actual_b) =
                    compute_aes_pair_derivative_data_gauges(shells, &density, &options, &a, &b)
                        .unwrap();
                responses += compare(
                    &actual_a,
                    &compute_aes_pair_derivative_data(shells, &density, &options, &a).unwrap(),
                );
                responses += compare(
                    &actual_b,
                    &compute_aes_pair_derivative_data(shells, &density, &options, &b).unwrap(),
                );
                checked += 1;
            }
        }
    }
    assert!(
        highest_l >= 2 && checked > 20 && responses > 20,
        "vacuous fixture: l={highest_l} pairs={checked} responses={responses}"
    );
}

fn independent<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCE_INDEPENDENT_GAUGES.with(|flag| flag.set(self.0));
        }
    }
    let _restore = Restore(FORCE_INDEPENDENT_GAUGES.with(|flag| flag.replace(true)));
    f()
}

#[test]
fn paired_gauge_energy_and_forces_match_reference_and_thread_counts() {
    let calculator =
        crate::GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule = Molecule::from_xyz_file(
        "validation/oracle/parity_cases/cisplatin.xyz",
        CoordinateUnit::Angstrom,
    )
    .unwrap();
    let run = || {
        calculator
            .calculate_with_generated_scf(&molecule, GeneratedScfOptions::default())
            .unwrap()
    };
    let reference = independent(run);
    let serial = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(run);
    let parallel = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(run);
    // The value integrals are unchanged. Only the AES derivative contractions reorder.
    assert_eq!(
        serial.energy.total().to_bits(),
        reference.energy.total().to_bits()
    );
    assert_eq!(
        serial.energy.total().to_bits(),
        parallel.energy.total().to_bits()
    );
    for ((a, b), c) in serial
        .gradient
        .iter()
        .zip(&reference.gradient)
        .zip(&parallel.gradient)
    {
        for axis in 0..3 {
            assert!((a[axis] - b[axis]).abs() <= 2e-12 * (1.0 + b[axis].abs()));
            assert_eq!(a[axis].to_bits(), c[axis].to_bits());
        }
    }
}

#[test]
#[ignore = "isolated release benchmark; full unified model, fixed Rayon threads"]
fn paired_gauge_production_cost() {
    use std::hint::black_box;
    use std::time::Instant;
    let path = std::env::var("GE_XYZ")
        .unwrap_or_else(|_| "validation/oracle/parity_cases/caffeine.xyz".into());
    let molecule = Molecule::from_xyz_file(&path, CoordinateUnit::Angstrom).unwrap();
    let calculator =
        crate::GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let options = GeneratedScfOptions::default();
    let median = |run: &mut dyn FnMut()| {
        run();
        let mut times: Vec<_> = (0..3)
            .map(|_| {
                let t = Instant::now();
                run();
                t.elapsed().as_secs_f64()
            })
            .collect();
        times.sort_by(f64::total_cmp);
        times[1]
    };
    let calculate = || {
        black_box(
            calculator
                .calculate_with_generated_scf(&molecule, options.clone())
                .unwrap(),
        );
    };
    let before = median(&mut || independent(calculate));
    // The paired pass belongs to the general route.
    let after = median(&mut || crate::integrals::with_general_route(calculate));
    let mut model = crate::nn::NnModel::new(crate::nn::Architecture::unified(), 2026).unwrap();
    let mut rng = crate::nn::layers::SplitMix64::new(708);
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
    let nn = median(&mut || {
        black_box(
            crate::nn::consistent_calculate(&calculator, &model, &molecule, options.clone())
                .unwrap(),
        );
    });
    println!(
        "GE_CONFIG xyz={path} atoms={} threads={} weights={} repeats=3",
        molecule.len(),
        rayon::current_num_threads(),
        model.parameter_count()
    );
    println!("GE_CSV gxtb_independent_s,gxtb_paired_s,nn_total_s,additional_percent");
    println!(
        "GE_CSV {before:.9},{after:.9},{nn:.9},{:.6}",
        100.0 * (nn - after) / after
    );
}
