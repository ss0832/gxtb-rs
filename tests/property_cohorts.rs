// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Independent derivative checks on five molecular substances.
//!
//! These checks establish numerical consistency of the implemented model.
//! They do not enforce agreement with experiment or fit a scaling factor.

use gxtb_rs::hessian::{HessianOptions, analytic_hessian_report, numerical_hessian_report};
use gxtb_rs::vibrational::{VibrationalOptions, vibrational_analysis};
use gxtb_rs::{
    CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore,
    static_polarizability,
};

fn cohort() -> Vec<(&'static str, Molecule)> {
    [
        ("H2O", "3\nwater\nO 0 0 0\nH 0.7586 0 0.5043\nH -0.7586 0 0.5043\n"),
        ("CH4", "5\nmethane\nC 0 0 0\nH 0.6291 0.6291 0.6291\nH -0.6291 -0.6291 0.6291\nH -0.6291 0.6291 -0.6291\nH 0.6291 -0.6291 -0.6291\n"),
        ("N2", "2\nnitrogen\nN 0 0 0\nN 0 0 1.0977\n"),
        ("CO", "2\ncarbon monoxide\nC 0 0 0\nO 0 0 1.128\n"),
        ("HF", "2\nhydrogen fluoride\nH 0 0 0\nF 0 0 0.917\n"),
    ].into_iter().map(|(name, xyz)| (name, Molecule::from_xyz_str(xyz, CoordinateUnit::Angstrom).expect("geometry"))).collect()
}

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options
}

#[test]
fn hf_lowest_excited_hessian_handles_symmetry_zero_transverse_legs() {
    let calc = calculator();
    let molecule = cohort()
        .into_iter()
        .find(|(name, _)| *name == "HF")
        .unwrap()
        .1;
    let result = gxtb_rs::response::excited_hessian::excited_state_hessian(
        &calc,
        &molecule,
        &options(),
        &gxtb_rs::TdOptions {
            n_states: 1,
            ..Default::default()
        },
        0,
        &gxtb_rs::response::ResponseSolverConfig::default(),
    )
    .expect("HF Hessian");
    assert!(result.converged, "{:?}", result.warnings);
    assert!(result.total_hessian.data().iter().all(|x| x.is_finite()));
    assert!(result.permutation_asymmetry < 1.0e-7);
    println!(
        "[HF excited Hessian] omega={} Eh, asymmetry={:e}, residual={:e}",
        result.omega, result.permutation_asymmetry, result.max_residual
    );
}

#[test]
fn five_ionic_crystal_stresses_match_independent_strain_energy_derivatives() {
    let calc = calculator();
    for (name, z1, z2, angstrom) in [
        ("LiF", 3, 9, 4.027),
        ("NaF", 11, 9, 4.635),
        ("NaCl", 11, 17, 5.640),
        ("KF", 19, 9, 5.347),
        ("KCl", 19, 17, 6.291),
    ] {
        let h = angstrom / 0.529177210903 / 2.0;
        let cell =
            gxtb_rs::periodic::Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).unwrap();
        let molecule = Molecule::new(
            vec![
                gxtb_rs::Atom {
                    atomic_number: z1,
                    position: [0.0; 3],
                },
                gxtb_rs::Atom {
                    atomic_number: z2,
                    position: [h; 3],
                },
            ],
            0,
        )
        .unwrap()
        .with_cell(cell);
        let mut opts = options();
        opts.include_derivative_buffers = false;
        let analytic = gxtb_rs::periodic_stress(&calc, &molecule, &opts, 1.0e-4).unwrap();
        let numerical =
            gxtb_rs::periodic_numerical_stress(&calc, &molecule, &opts, 1.0e-4).unwrap();
        let error = analytic
            .iter()
            .flatten()
            .zip(numerical.iter().flatten())
            .fold(0.0_f64, |err, (a, b)| err.max((a - b).abs()));
        println!(
            "[five-substance periodic stress] {name}: analytic={analytic:?}, max FD error={error:e} Eh/bohr^3"
        );
        assert!(error < 5.0e-6, "{name}: {error}");
    }
}

#[test]
fn five_substance_polarizabilities_match_dipole_and_energy_field_derivatives() {
    let calc = calculator();
    let step = 1.0e-3;
    for (name, molecule) in cohort() {
        let options = options();
        let zero = calc
            .calculate_with_generated_scf(&molecule, options.clone())
            .expect("SCF");
        let alpha = static_polarizability(&calc, &molecule, &options).expect("polarizability");
        assert!(alpha.converged);
        let mut dipole_error = 0.0_f64;
        let mut energy_error = 0.0_f64;
        for axis in 0..3 {
            let run = |sign| {
                let mut displaced = options.clone();
                let mut field = [0.0; 3];
                field[axis] = sign * step;
                displaced.electric_field = Some(field);
                calc.calculate_with_generated_scf(&molecule, displaced)
                    .expect("field SCF")
            };
            let plus = run(1.0);
            let minus = run(-1.0);
            for row in 0..3 {
                let derivative = (plus.dipole.expect("dipole")[row]
                    - minus.dipole.expect("dipole")[row])
                    / (2.0 * step);
                dipole_error = dipole_error.max((derivative - alpha.tensor[row][axis]).abs());
            }
            let curvature = -(plus.energy.total() + minus.energy.total()
                - 2.0 * zero.energy.total())
                / (step * step);
            energy_error = energy_error.max((curvature - alpha.tensor[axis][axis]).abs());
        }
        println!(
            "[five-substance alpha] {name}: iso={} au, dmu error={dipole_error:e}, energy error={energy_error:e}",
            alpha.isotropic()
        );
        assert!(dipole_error < 2.0e-4, "{name}: {dipole_error}");
        assert!(energy_error < 5.0e-4, "{name}: {energy_error}");
    }
}

#[test]
fn five_substance_hessians_match_geometry_derivatives_and_rigid_modes_have_no_spectral_intensity() {
    let calc = calculator();
    for (name, molecule) in cohort() {
        let options = options();
        let analytic =
            analytic_hessian_report(&calc, &molecule, &options).expect("analytic Hessian");
        let numerical = numerical_hessian_report(
            &calc,
            &molecule,
            &options,
            &HessianOptions {
                step_bohr: 1.0e-3,
                ..Default::default()
            },
        )
        .expect("numerical Hessian");
        let error = analytic
            .cartesian
            .data()
            .iter()
            .zip(numerical.cartesian.data())
            .fold(0.0_f64, |e, (a, b)| e.max((a - b).abs()));
        println!(
            "[five-substance Hessian] {name}: max derivative error={error:e}, raw analytic antisymmetry={:e}, raw numerical antisymmetry={:e} Eh/bohr^2",
            analytic.antisymmetry, numerical.antisymmetry
        );
        assert!(analytic.converged && numerical.converged);
        let hessian_scale = analytic
            .cartesian
            .data()
            .iter()
            .fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(
            analytic.antisymmetry <= f64::EPSILON * hessian_scale,
            "{name}: raw analytic Hessian exceeds scaled machine epsilon: {}",
            analytic.antisymmetry
        );
        assert!(error < 8.0e-5, "{name}: Hessian discrepancy {error}");
        let spectra = vibrational_analysis(
            &calc,
            &molecule,
            &options,
            &VibrationalOptions {
                raman: true,
                ..Default::default()
            },
        )
        .expect("spectra");
        for mode in spectra.modes.iter().filter(|m| m.rigid_body) {
            assert_eq!(mode.ir_intensity_km_mol, Some(0.0), "{name}");
            assert_eq!(mode.raman_activity_a4_amu, Some(0.0), "{name}");
        }
        assert!(
            spectra
                .modes
                .iter()
                .any(|m| !m.rigid_body && m.raman_activity_a4_amu.unwrap_or(0.0) > 1.0e-6)
        );
    }
}

#[test]
fn five_substance_conceptual_electronic_and_orbital_response_reports() {
    let calc = calculator();
    for (name, molecule) in cohort() {
        let options = options();
        let state = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let electronic =
            gxtb_rs::calculator::properties::electronic_structure_report(&state, &options)
                .expect("electronic report");
        let conceptual = gxtb_rs::conceptual::frozen_orbital_descriptors(&state, &options)
            .expect("conceptual report");
        let orbital = gxtb_rs::response::orbital_response::orbital_energy_gradients(
            &calc, &molecule, &options,
        )
        .expect("orbital gradients");
        println!(
            "[five-substance reports] {name}\nelectronic={electronic:?}\nconceptual={conceptual:?}\norbital={orbital:?}"
        );
        assert!(electronic.converged && orbital.converged);
        assert_eq!(orbital.coordinate_count(), 3 * molecule.len());
    }
}

#[test]
fn molecular_static_tensors_obey_rotation_and_permutation_symmetry() {
    use gxtb_rs::response::second_hyperpolarizability::static_second_hyperpolarizability;
    let axis = [1.0, 2.0, -1.0].map(|x| x / 6.0_f64.sqrt());
    let (sin, cos) = 0.63_f64.sin_cos();
    let cross = [
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ];
    let rotation: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            cos * f64::from(i == j) + sin * cross[i][j] + (1.0 - cos) * axis[i] * axis[j]
        })
    });
    fn tensor_error(raw: &[f64], transformed: &[f64], rank: usize, r: &[[f64; 3]; 3]) -> f64 {
        let size = 3usize.pow(rank as u32);
        let digits = |mut index: usize| {
            let mut axes = vec![0; rank];
            for a in axes.iter_mut().rev() {
                *a = index % 3;
                index /= 3;
            }
            axes
        };
        let mut error = 0.0f64;
        for output in 0..size {
            let out = digits(output);
            let mut expected = 0.0;
            for input in 0..size {
                let indices = digits(input);
                expected += raw[input] * (0..rank).map(|a| r[out[a]][indices[a]]).product::<f64>();
            }
            error = error.max((transformed[output] - expected).abs());
        }
        let norm = |tensor: &[f64]| tensor.iter().fold(0.0_f64, |n, &v| n.hypot(v));
        error = error.max((norm(raw) - norm(transformed)).abs());
        let scale = norm(raw).max(1.0);
        for seed in [[1.0, 2.0, 3.0], [2.0, -1.0, 1.0], [-1.0, 1.0, 2.0]] {
            let direction = seed.map(|v| v / norm(&seed));
            let rotated = r.map(|row| row.iter().zip(direction).map(|(&a, b)| a * b).sum());
            let contract = |tensor: &[f64], u: [f64; 3]| {
                tensor.iter().enumerate().map(|(i, &value)| {
                    value * digits(i).into_iter().map(|axis| u[axis]).product::<f64>()
                }).sum::<f64>()
            };
            error = error.max((contract(raw, direction) - contract(transformed, rotated)).abs());
        }
        error / scale
    }
    let calc = calculator();
    let asymmetric_water = Molecule::from_xyz_str(
        "3\ndistorted water in bohr\nO 0.05 -0.08 0.12\nH 1.55 0.20 -0.13\nH -0.32 1.71 0.19\n",
        CoordinateUnit::Bohr,
    ).unwrap();
    for (name, molecule) in cohort().into_iter().chain([("asymmetric H2O", asymmetric_water)]) {
        let rotated = Molecule::new(
            molecule
                .atoms()
                .iter()
                .map(|a| gxtb_rs::Atom {
                    atomic_number: a.atomic_number,
                    position: std::array::from_fn(|i| {
                        (0..3).map(|j| rotation[i][j] * a.position[j]).sum::<f64>() + [0.4, -0.3, 0.2][i]
                    }),
                })
                .collect(),
            0,
        )
        .unwrap();
        let opts = options();
        let alpha = static_polarizability(&calc, &molecule, &opts).unwrap();
        let alpha_r = static_polarizability(&calc, &rotated, &opts).unwrap();
        let beta = gxtb_rs::static_hyperpolarizability(&calc, &molecule, &opts, 0.002).unwrap();
        let beta_r = gxtb_rs::static_hyperpolarizability(&calc, &rotated, &opts, 0.002).unwrap();
        let gamma = static_second_hyperpolarizability(&calc, &molecule, &opts).unwrap();
        let gamma_r = static_second_hyperpolarizability(&calc, &rotated, &opts).unwrap();
        assert!(
            alpha.converged
                && alpha_r.converged
                && beta.converged
                && beta_r.converged
                && gamma.converged
                && gamma_r.converged
        );
        let errors = [
            tensor_error(
                &alpha.tensor.iter().flatten().copied().collect::<Vec<_>>(),
                &alpha_r.tensor.iter().flatten().copied().collect::<Vec<_>>(),
                2,
                &rotation,
            ),
            tensor_error(
                &beta
                    .tensor
                    .iter()
                    .flatten()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
                &beta_r
                    .tensor
                    .iter()
                    .flatten()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
                3,
                &rotation,
            ),
            tensor_error(
                &gamma
                    .tensor
                    .iter()
                    .flatten()
                    .flatten()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
                &gamma_r
                    .tensor
                    .iter()
                    .flatten()
                    .flatten()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
                4,
                &rotation,
            ),
        ];
        eprintln!(
            "{name}: rotation relative errors alpha/beta/gamma={errors:?}; gamma permutation={:e}",
            gamma.permutation_asymmetry()
        );
        assert!(errors.iter().all(|e| *e < 1.0e-6), "{name}: {errors:?}");
        if name == "asymmetric H2O" {
            for (scale, raw, rotated) in [
                (beta.max_abs(), beta.tensor.into_iter().flatten().flatten().collect::<Vec<_>>(),
                    beta_r.tensor.into_iter().flatten().flatten().collect::<Vec<_>>()),
                (gamma.max_abs(), gamma.tensor.into_iter().flatten().flatten().flatten().collect::<Vec<_>>(),
                    gamma_r.tensor.into_iter().flatten().flatten().flatten().collect::<Vec<_>>()),
            ] {
                assert!(scale > 0.01);
                assert!(raw.iter().zip(rotated).any(|(&base, rotated)| {
                    base.abs() < 0.05 * scale && rotated.abs() > (2.0 * base.abs()).max(0.005 * scale)
                }));
            }
        }
        assert!(gamma.permutation_asymmetry() < 1.0e-8);
    }
}

#[test]
fn a_bare_hessian_preserves_its_measured_asymmetry() {
    let calc = calculator();
    let molecule = cohort().remove(0).1;
    let mut h = gxtb_rs::matrix::Matrix::identity(9);
    h[(0, 1)] = 0.002;
    let result = gxtb_rs::vibrational::vibrational_analysis_with_hessian(
        &calc,
        &molecule,
        &options(),
        &VibrationalOptions {
            ir: false,
            raman: false,
            ..Default::default()
        },
        h,
    )
    .unwrap();
    assert_eq!(result.hessian_antisymmetry, Some(0.002));
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("input Hessian antisymmetry"))
    );
}
