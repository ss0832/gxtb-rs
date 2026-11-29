// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
// See docs/floquet-validation.md for the equations, primary sources and independently measured errors.
//! Public molecular Floquet checks against independent real-time and analytic references.

use gxtb_rs::floquet::dynamics::{DynamicsOptions, Envelope, FieldTone};
use gxtb_rs::floquet::multitone::PeriodicDriveOptions;
use gxtb_rs::floquet::{FloquetOptions, FrozenFloquetModel};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn options(omega: f64, field: f64) -> FloquetOptions {
    FloquetOptions {
        omega,
        field,
        polarization: [1., 0., 0.],
        cutoff: 5,
        harmonic_order: 3,
        phase: 0.,
        ramp_steps: 8,
    }
}

fn pair() -> FrozenFloquetModel {
    pair_with_diagonal_dipoles(0., 0.)
}

fn tone(omega: f64, amplitude: f64, phase: f64) -> FieldTone {
    FieldTone {
        omega,
        amplitude,
        phase,
        polarization: [1., 0., 0.],
        envelope: Envelope::Continuous,
    }
}

#[test]
fn prepared_multicolor_pulse_conserves_charge_and_matches_a_separate_ode() {
    let model = pair_with_diagonal_dipoles(0.12, -0.25);
    let mut pulse = tone(0.9, 0.05, 0.3);
    pulse.envelope = Envelope::SinSquared;
    let mut opts = DynamicsOptions {
        tones: vec![pulse, tone(0.9 / 2_f64.sqrt(), 0.012, -0.42)],
        dc_field: [0.003, 0., 0.],
        duration: 48.,
        steps: 128,
        initial_orbitals: None,
        analysis_frequencies: vec![0., 0.9, 1.8],
    };
    // Integrate the two complex Schrodinger amplitudes independently by fourth-order Runge-Kutta.
    // Store real and imaginary parts explicitly in field-free lower/upper order.
    let rhs = |t: f64, y: [f64; 4]| {
        let e = 0.003
            + 0.05 * (std::f64::consts::PI * t / 48.).sin().powi(2) * (0.9 * t + 0.3).cos()
            + 0.012 * (0.9 * t / 2_f64.sqrt() - 0.42).cos();
        let h00 = -0.55 + e * 0.12;
        let h11 = 0.35 - e * 0.25;
        let h01 = e * 0.7;
        [
            h00 * y[2] + h01 * y[3],
            h01 * y[2] + h11 * y[3],
            -h00 * y[0] - h01 * y[1],
            -h01 * y[0] - h11 * y[1],
        ]
    };
    let mut y = [1., 0., 0., 0.];
    let dt = 48. / 8192.;
    for j in 0..8192 {
        let t = j as f64 * dt;
        let k1 = rhs(t, y);
        let k2 = rhs(t + dt / 2., std::array::from_fn(|i| y[i] + dt * k1[i] / 2.));
        let k3 = rhs(t + dt / 2., std::array::from_fn(|i| y[i] + dt * k2[i] / 2.));
        let k4 = rhs(t + dt, std::array::from_fn(|i| y[i] + dt * k3[i]));
        for i in 0..4 {
            y[i] += dt * (k1[i] + 2. * k2[i] + 2. * k3[i] + k4[i]) / 6.;
        }
    }
    let reference = 2. * (y[1] * y[1] + y[3] * y[3]);
    let mut previous: Option<f64> = None;
    for steps in [128, 256, 512, 1024] {
        opts.steps = steps;
        let result = model.propagate(&opts).unwrap();
        let error = (result.virtual_population[steps] - reference).abs();
        if let Some(prior) = previous {
            assert!((prior / error - 4.).abs() < 0.05);
        }
        assert!(result.max_charge_error < 1e-11);
        previous = Some(error);
    }
    assert!(reference > 0.1);
    let zero = DynamicsOptions {
        tones: Vec::new(),
        dc_field: [0.; 3],
        initial_orbitals: Some(vec![1]),
        ..opts
    };
    let r = model.propagate(&zero).unwrap();
    let relaxed = model
        .propagate_with_bath(&zero, Some(20.), Some(9.))
        .unwrap();
    for (t, &pop) in relaxed.times.iter().zip(&relaxed.virtual_population) {
        assert!((pop - 2. * (-t / 20.).exp()).abs() < 1e-11);
    }
    assert!((r.virtual_population.last().unwrap() - 2.).abs() < 1e-11);
}

#[test]
fn complex_multitone_reduces_to_monochrome_and_obeys_time_translation() {
    let model = pair_with_diagonal_dipoles(0.12, -0.25);
    let mut mono = options(0.11, 0.016);
    mono.phase = 0.47;
    let base = model.solve(&mono).unwrap();
    let mut opts = PeriodicDriveOptions {
        fundamental: 0.11,
        tones: vec![tone(0.11, 0.016, 0.47)],
        dc_field: [0.; 3],
        cutoff: 5,
        harmonic_order: 3,
        ramp_steps: 8,
    };
    let complex = model.solve_periodic(&opts).unwrap();
    for k in 0..=3 {
        assert!((complex.harmonics_real[k][0] - base.harmonics_real[k][0]).abs() < 1e-13);
        assert!((complex.harmonics_imag[k][0] - base.harmonics_imag[k][0]).abs() < 1e-13);
    }
    opts.tones.push(tone(0.22, 0.013, -0.31));
    opts.dc_field[0] = 0.006;
    opts.cutoff = 9;
    let both = model.solve_periodic(&opts).unwrap();
    opts.tones[0].phase += 0.84;
    opts.tones[1].phase += 1.68;
    let shifted = model.solve_periodic(&opts).unwrap();
    for k in 0..=3 {
        let (s, c) = (k as f64 * 0.84).sin_cos();
        let (x, y) = (both.harmonics_real[k][0], both.harmonics_imag[k][0]);
        assert!((shifted.harmonics_real[k][0] - (c * x - s * y)).abs() < 2e-13);
        assert!((shifted.harmonics_imag[k][0] - (s * x + c * y)).abs() < 2e-13);
    }
    assert!(both.converged() && both.virtual_population > 0.);
    opts.tones[1].omega = 0.11 * 2_f64.sqrt();
    assert!(model.solve_periodic(&opts).is_err());
}

#[test]
fn mixed_sfg_dfg_and_dc_pockels_match_the_density_commutators() {
    let model = pair_with_diagonal_dipoles(0.12, -0.25);
    let field = Matrix::from_vec(2, 2, vec![0.12, 0.7, 0.7, -0.25]).unwrap();
    let rho = Matrix::from_vec(2, 2, vec![2., 0., 0., 0.]).unwrap();
    let energy = [-0.55, 0.35];
    let response = |op: &Matrix, p: &Matrix, w: f64| {
        let mut m = op.mul(p).unwrap().sub(&p.mul(op).unwrap()).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                m[(i, j)] = if i == j && w == 0. {
                    0.
                } else {
                    m[(i, j)] / (energy[j] - energy[i] - w)
                };
            }
        }
        m
    };
    for (first, second, output) in [(0.11, 0.22, 3_usize), (-0.11, 0.22, 1), (0., 0.22, 2)] {
        let op1 = field.scaled(if first == 0. { 1. } else { 0.5 });
        let op2 = field.scaled(0.5);
        let rho1 = response(&op1, &rho, first);
        let rho2 = response(&op2, &rho, second);
        let mut mixed = response(&op1, &rho2, first + second);
        mixed
            .add_assign(&response(&op2, &rho1, first + second))
            .unwrap();
        let exact = -field.trace_product(&mixed).unwrap();
        let mut values = Vec::new();
        for f in [0.016, 0.008, 0.004, 0.002] {
            let mut coeff = 0.;
            for a in [-1., 1.] {
                for b in [-1., 1.] {
                    let mut opts = PeriodicDriveOptions {
                        fundamental: 0.11,
                        tones: vec![tone(0.22, b * f, 0.)],
                        dc_field: [0.; 3],
                        cutoff: 7,
                        harmonic_order: 3,
                        ramp_steps: 4,
                    };
                    if first == 0. {
                        opts.dc_field[0] = f * a;
                    } else {
                        opts.tones.push(tone(0.11, a * f, 0.));
                    }
                    coeff += a * b * model.solve_periodic(&opts).unwrap().harmonics_real[output][0]
                        / (4. * f * f);
                }
            }
            values.push(coeff);
        }
        let extrapolated = (4. * values[3] - values[2]) / 3.;
        assert!(
            (extrapolated - exact).abs() < 5e-8,
            "frequencies {first}, {second}: {extrapolated} vs {exact}"
        );
        for step in 1..4 {
            assert!(((values[step - 1] - exact) / (values[step] - exact) - 4.).abs() < 0.1);
        }
    }
}

fn pair_with_diagonal_dipoles(lower: f64, upper: f64) -> FrozenFloquetModel {
    let b = Matrix::from_vec(2, 2, vec![1., 0.27, -0.04, 0.8]).unwrap();
    let transform = |a: &Matrix| b.transpose().mul(a).unwrap().mul(&b).unwrap();
    let h = transform(&Matrix::from_vec(2, 2, vec![-0.55, 0., 0., 0.35]).unwrap());
    let w = transform(&Matrix::from_vec(2, 2, vec![lower, 0.7, 0.7, upper]).unwrap());
    FrozenFloquetModel::from_ao(
        &transform(&Matrix::identity(2)),
        &h,
        &[w, Matrix::zeros(2, 2), Matrix::zeros(2, 2)],
        2,
    )
    .unwrap()
}

#[test]
fn two_level_one_photon_avoided_crossing_and_virtual_weight() {
    let model = pair();
    let field = 0.0004;
    for detuning in [-0.0006, -0.0001, 0.0001, 0.0006] {
        let w = 0.9 - detuning;
        let spectrum = model.solve(&options(w, field)).unwrap();
        // Rotating-wave reference. The counter-rotating shift is O((E*d)^2/(4*omega)).
        let gap = detuning.hypot(field * 0.7);
        let actual = (spectrum.all_quasienergies[1] - w - spectrum.all_quasienergies[0]).abs();
        assert!(
            (gap - actual).abs() < 4e-8,
            "detuning={detuning}: gap {actual} vs {gap}"
        );
        let mixing = 0.5 * (1. - detuning.abs() / gap);
        assert!((spectrum.orbital_weights[0][1] - mixing).abs() < 5e-5);
        assert!((spectrum.virtual_population - 2. * mixing).abs() < 1e-4);
        let lower_sideband = spectrum
            .photon_indices
            .iter()
            .position(|&p| p == -1)
            .unwrap();
        assert!((spectrum.sideband_weights[0][lower_sideband] - mixing).abs() < 5e-5);
        assert!((spectrum.sideband_weights[0].iter().sum::<f64>() - 1.).abs() < 1e-12);
        assert!(spectrum.converged());
    }
    assert!(model.solve(&options(0.9, field)).is_err());
}

#[test]
fn two_photon_resonance_has_a_quadratic_coupling_and_differential_stark_shift() {
    let model = pair_with_diagonal_dipoles(0.12, -0.25);
    for field in [0.016_f64, 0.008, 0.004, 0.002] {
        let f2 = field.powi(2);
        let omega = (0.9 + 0.52 * f2) / 2.;
        let differential_stark = f2 * 0.7_f64.powi(2) * 0.9 / (0.9_f64.powi(2) - omega.powi(2));
        let coupling = f2 * 0.7 * (0.12 + 0.25) / (4. * omega);
        let expected = (0.9 - 2. * omega + differential_stark).hypot(2. * coupling);
        let spectrum = model.solve(&options(omega, field)).unwrap();
        let actual =
            (spectrum.all_quasienergies[1] - 2. * omega - spectrum.all_quasienergies[0]).abs();
        assert!(
            (actual - expected).abs() < 0.8 * f2 * f2,
            "field {field}, gap {actual} vs {expected}"
        );
        assert!(spectrum.sideband_weights[0][3] > 0.05);
    }
}

#[test]
fn zero_field_and_stark_shift() {
    let model = pair();
    let w = 0.17;
    let zero = model.solve(&options(w, 0.)).unwrap();
    assert!(
        zero.harmonics_real
            .iter()
            .flatten()
            .all(|x| x.abs() < 1e-12)
    );
    assert_eq!(zero.virtual_population, 0.);
    assert_eq!(zero.max_charge_error, 0.);
    assert_eq!(zero.electron_count, 2);
    let alpha = 4. * 0.9 * 0.7_f64.powi(2) / (0.9_f64.powi(2) - w * w);
    let mut seq = Vec::new();
    for f in [0.04, 0.02, 0.01, 0.005] {
        let s = model.solve(&options(w, f)).unwrap();
        seq.push((
            2. * s.harmonics_real[1][0] / f,
            s.quasienergy_shifts[0] / f.powi(2),
        ));
    }
    let extrapolate = |x: f64, y: f64| (4. * x - y) / 3.;
    assert!((extrapolate(seq[3].0, seq[2].0) - alpha).abs() < 1e-7);
    assert!((extrapolate(seq[3].1, seq[2].1) + alpha / 8.).abs() < 1e-8);
    let mut invalid = options(w, 0.02);
    invalid.cutoff = usize::MAX;
    assert!(model.solve(&invalid).is_err());
}

#[test]
fn molecular_water_against_real_time_propagation() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mol =
        Molecule::from_xyz_file(root.join("data/water.xyz"), CoordinateUnit::Angstrom).unwrap();
    let calc =
        GxtbCalculator::new(ParameterStore::from_path(root.join("data/parameters")).unwrap());
    let mut scf = GeneratedScfOptions::default();
    scf.scf.electronic_kt = Some(0.);
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.density_tolerance = 1e-10;
    scf.scf.residual_tolerance = 1e-10;
    let state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
    let model = FrozenFloquetModel::from_state(&calc, &mol, &scf, &state).unwrap();
    let mut opts = options(0.12, 0.005);
    opts.phase = 0.37;
    opts.polarization = [1., 2., 3.];
    let spectrum = model.solve(&opts).unwrap();
    // Python's independent one-period propagator in tests/test_floquet_validation.py,
    // time-step extrapolated at 512/1024 intervals (atomic units).
    let reference = [
        [-0.0000192982656, -0.0000000760567, -1.09670272738],
        [0.003510116773, 0.000036581948, 0.004364045700],
        [-0.000010263183, -0.000000047175, -0.000007036702],
        [0.000000008664, -0.000000001050, 0.000000007267],
    ];
    for (k, expected) in reference.iter().enumerate() {
        let (s, c) = (k as f64 * opts.phase).sin_cos();
        for (j, &value) in expected.iter().enumerate() {
            assert!((spectrum.harmonics_real[k][j] - value * c).abs() < 1e-10);
            assert!((spectrum.harmonics_imag[k][j] - value * s).abs() < 1e-10);
        }
    }
    let zero = model.solve(&FloquetOptions { field: 0., ..opts }).unwrap();
    for j in 0..3 {
        assert!(
            (spectrum.rectified_dipole[j]
                - (spectrum.harmonics_real[0][j] - zero.harmonics_real[0][j]))
                .abs()
                < 1e-14
        );
    }
    assert!(spectrum.converged());
    assert!(spectrum.residual < 2e-12 && spectrum.max_charge_error < 2e-11);
    assert_eq!(spectrum.electron_count, 8);
}
