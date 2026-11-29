// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::matrix::Matrix;
use gxtb_rs::vibronic::{
    DuschinskyTransform, VibronicAbsorptionOptions, dimensionless_scale,
    vibronic_absorption_spectrum,
};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore, TdOptions};

#[test]
fn normal_mode_dipole_slopes_match_phase_followed_distorted_water() {
    let coordinates = [[0.03, 0.05, 0.10], [1.45, 1.10, -0.20], [-1.52, 1.04, 0.17]];
    let numbers = [8, 1, 1];
    let molecule_at = |xyz: [[f64; 3]; 3]| {
        Molecule::new(
            numbers
                .into_iter()
                .zip(xyz)
                .map(|(atomic_number, position)| Atom {
                    atomic_number,
                    position,
                })
                .collect(),
            0,
        )
        .unwrap()
    };
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule = molecule_at(coordinates);
    let mut scf = GeneratedScfOptions::default();
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.density_tolerance = 1e-10;
    scf.scf.residual_tolerance = 1e-10;
    let td = TdOptions {
        n_states: 2,
        tolerance: 1e-12,
        ..Default::default()
    };
    let hessian = gxtb_rs::hessian::analytic_hessian(&calculator, &molecule, &scf).unwrap();
    let reference =
        gxtb_rs::anharmonic::harmonic_reference_from_hessian(&hessian, &molecule, 0.).unwrap();
    let optical = gxtb_rs::vibronic::molecular_transition_dipole_surface(
        &calculator,
        &molecule,
        &scf,
        &td,
        0,
        &reference,
        None,
        true,
    )
    .unwrap();
    assert!(optical.converged, "{:?}", optical.warnings);
    let slopes = optical.derivatives_au_per_q.unwrap();
    assert_eq!(slopes.len(), 3);
    let norm = optical.dipole_au.iter().map(|x| x * x).sum::<f64>();
    assert!(norm > 1e-3);
    let mut worst = [0f64; 3];
    let mut extrapolated_error = 0f64;
    let steps = [0.001, 0.0005, 0.00025];
    for (mode, values) in slopes.iter().enumerate() {
        let displaced = |q: f64| {
            let xyz = std::array::from_fn(|atom| {
                std::array::from_fn(|axis| {
                    let i = 3 * atom + axis;
                    coordinates[atom][axis]
                        + q * reference.modes[mode][i] * reference.inverse_sqrt_mass[i]
                })
            });
            let moved =
                gxtb_rs::response::excitations(&calculator, &molecule_at(xyz), &scf, &td).unwrap();
            assert!(moved.states[1].omega - moved.states[0].omega > 1e-3);
            let dipole = moved.states[0].transition_dipole;
            let projection = dipole
                .iter()
                .zip(optical.dipole_au)
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let displaced_norm = dipole.iter().map(|x| x * x).sum::<f64>();
            assert!(projection.abs() > 0.99 * (norm * displaced_norm).sqrt());
            dipole.map(|x| x * projection.signum())
        };
        let derivatives = steps.map(|h| {
            let plus = displaced(h);
            let minus = displaced(-h);
            std::array::from_fn::<_, 3, _>(|axis| (plus[axis] - minus[axis]) / (2. * h))
        });
        for (step, fd) in derivatives.iter().enumerate() {
            for (a, b) in values.iter().zip(fd) {
                worst[step] = worst[step].max((a - b).abs());
            }
            println!(
                "water mode {mode} signed analytic {values:?} central {fd:?} step {}",
                steps[step]
            );
        }
        for axis in 0..3 {
            let richardson = (4.0 * derivatives[2][axis] - derivatives[1][axis]) / 3.0;
            extrapolated_error = extrapolated_error.max((values[axis] - richardson).abs());
        }
    }
    println!(
        "water signed mode dipole, maximum errors {worst:?}, Richardson {extrapolated_error:.5e}"
    );
    assert!(worst[2] < 2e-6, "{worst:?}");
    assert!(
        worst[1] < worst[0] / 3.5 && worst[2] < worst[1] / 3.5,
        "{worst:?}"
    );
    assert!(extrapolated_error < 1e-8);
}

fn transform(
    ground: &[f64],
    excited: &[f64],
    rotation: Matrix,
    delta: &[f64],
) -> DuschinskyTransform {
    DuschinskyTransform {
        rotation,
        displacement: delta
            .iter()
            .zip(ground)
            .map(|(d, w)| d / dimensionless_scale(*w))
            .collect(),
        ground_frequencies_cm: ground.to_vec(),
        excited_frequencies_cm: excited.to_vec(),
        orthogonality_residual: 0.,
        alignment_rmsd: 0.,
    }
}

#[test]
fn hot_bands_and_herzberg_teller_match_the_oscillator_ladder() {
    let w = 500.;
    let t = transform(&[w], &[w], Matrix::identity(1), &[0.]);
    let mut opt = VibronicAbsorptionOptions::new(14_000.);
    opt.temperature_kelvin = 600.;
    opt.initial_total_quanta = 4;
    opt.final_total_quanta = 5;
    opt.final_quanta_per_mode = 5;
    let slope = [0.5, -0.2, 0.1];
    let gradient = [slope.map(|x| x * dimensionless_scale(w))];
    let mu = [0.3, -0.1, 0.7];
    let report = vibronic_absorption_spectrum(&t, mu, Some(&gradient), &opt).unwrap();
    let ratio = (-w / (0.695_034_800 * opt.temperature_kelvin)).exp();
    // The independent spectroscopic value k_B/(h c) is rounded above.
    assert!((report.retained_population - (1. - ratio.powi(5))).abs() < 2e-8);
    assert!((report.retained_population - report.captured_overlap_probability).abs() < 2e-14);
    let mut worst = 0_f64;
    for line in &report.lines {
        let i = i32::from(line.initial_quanta[0]);
        let j = i32::from(line.final_quanta[0]);
        let overlap = f64::from(i == j);
        let x = if j == i + 1 {
            (f64::from(j) / 2.).sqrt()
        } else if j == i - 1 {
            (f64::from(i) / 2.).sqrt()
        } else {
            0.
        };
        assert!((line.overlap - overlap).abs() < 1e-13);
        assert!((line.thermal_population - (1. - ratio) * ratio.powi(i)).abs() < 2e-7);
        assert!((line.wavenumber_cm - (14_000. + f64::from(j - i) * w)).abs() < 1e-12);
        for axis in 0..3 {
            worst = worst.max(
                (line.transition_dipole_au[axis] - (overlap * mu[axis] + x * slope[axis])).abs(),
            );
        }
    }
    println!(
        "thermal ladder: captured population {:.12}, maximum signed dipole error {worst:.3e}",
        report.retained_population
    );
    assert!(worst < 1e-13);
    let cold = vibronic_absorption_spectrum(&t, mu, None, &VibronicAbsorptionOptions::new(14_000.))
        .unwrap();
    assert_eq!(cold.retained_population, 1.);
    let line = cold.lines.iter().find(|r| r.final_quanta == [0]).unwrap();
    let expected_f = 2. / 3. * 14_000. / 219_474.631_37 * 0.59;
    assert!((line.oscillator_strength / expected_f - 1.).abs() < 1e-8);
    let grid: Vec<_> = (0..=2000).map(|i| 13_900. + f64::from(i) * 0.1).collect();
    let cross = cold.cross_section_cm2(&grid, 10.).unwrap();
    let integrated = cross.windows(2).map(|v| 0.05 * (v[0] + v[1])).sum::<f64>();
    assert!((integrated / (8.852_820_6e-13 * expected_f) - 1.).abs() < 2e-7);
}

fn oscillator(n: u8, x: f64) -> f64 {
    let ground = std::f64::consts::PI.powf(-0.25) * (-0.5 * x * x).exp();
    match n {
        0 => ground,
        1 => 2f64.sqrt() * x * ground,
        2 => (2. * x * x - 1.) * ground / 2f64.sqrt(),
        _ => unreachable!(),
    }
}

#[test]
fn rotated_hot_band_amplitudes_match_real_space_integration() {
    let g = [500., 870.];
    let e = [620., 1100.];
    let angle = 0.37f64;
    let (s, c) = angle.sin_cos();
    let rotation = Matrix::from_vec(2, 2, vec![c, -s, s, c]).unwrap();
    let delta = [0.31, -0.26];
    let t = transform(&g, &e, rotation, &delta);
    let mu = [0.4, -0.2, 0.1];
    let derivative = [[0.21, -0.05, 0.11], [-0.12, 0.19, 0.03]];
    let gradient =
        std::array::from_fn::<_, 2, _>(|i| derivative[i].map(|d| d * dimensionless_scale(g[i])));
    let mut opt = VibronicAbsorptionOptions::new(17_000.);
    opt.temperature_kelvin = 400.;
    opt.initial_total_quanta = 2;
    opt.final_total_quanta = 2;
    let r = vibronic_absorption_spectrum(&t, mu, Some(&gradient), &opt).unwrap();
    assert_eq!(r.lines.len(), 36);
    for intervals in [60, 90, 120] {
        let step = 18. / f64::from(intervals);
        let jac = (g[0] * g[1] / (e[0] * e[1])).powf(0.25);
        let mut worst = 0f64;
        for line in &r.lines {
            let mut q = [0.; 4];
            for a in 0..intervals {
                for b in 0..intervals {
                    let y = [
                        -9. + (f64::from(a) + 0.5) * step,
                        -9. + (f64::from(b) + 0.5) * step,
                    ];
                    let x = [
                        delta[0] + (g[0] / e[0]).sqrt() * c * y[0]
                            - (g[0] / e[1]).sqrt() * s * y[1],
                        delta[1]
                            + (g[1] / e[0]).sqrt() * s * y[0]
                            + (g[1] / e[1]).sqrt() * c * y[1],
                    ];
                    let product = jac
                        * step
                        * step
                        * oscillator(line.initial_quanta[0], x[0])
                        * oscillator(line.initial_quanta[1], x[1])
                        * oscillator(line.final_quanta[0], y[0])
                        * oscillator(line.final_quanta[1], y[1]);
                    q[0] += product;
                    for k in 0..3 {
                        q[k + 1] +=
                            product * (mu[k] + derivative[0][k] * x[0] + derivative[1][k] * x[1]);
                    }
                }
            }
            worst = worst.max((q[0] - line.overlap).abs());
            for k in 0..3 {
                worst = worst.max((q[k + 1] - line.transition_dipole_au[k]).abs());
            }
        }
        println!(
            "rotated two-mode quadrature: mesh {step:.3}, 36 signed overlaps and 108 dipole components, max error {worst:.3e}"
        );
        assert!(worst < 1e-12);
    }
}
