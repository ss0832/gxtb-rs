// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
// See docs/floquet-validation.md for the equations, primary sources and independently measured errors.
//! Relaxed nuclear derivatives and nonlinear periodic self-consistency on an actual molecular state.
#[path = "../tools/examples/floquet_model/linear_response.rs"]
mod linear_response;

use gxtb_rs::floquet::{
    FloquetOptions, FrozenFloquetModel,
    geometry::along_pattern,
    scc::{
        DensityKernel, SccOptions, periodic_scc, periodic_scc_with_gradient,
        periodic_scc_with_hessian,
    },
};
use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn water() -> (GxtbCalculator, Molecule, GeneratedScfOptions) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let molecule =
        Molecule::from_xyz_file(root.join("data/water.xyz"), CoordinateUnit::Angstrom).unwrap();
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path(root.join("data/parameters")).unwrap());
    let mut scf = GeneratedScfOptions::default();
    scf.scf.electronic_kt = Some(0.);
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.residual_tolerance = 1e-10;
    scf.scf.density_tolerance = 1e-10;
    scf.include_derivative_buffers = true;
    (calculator, molecule, scf)
}
fn drive(field: f64) -> FloquetOptions {
    FloquetOptions {
        omega: 0.12,
        field,
        polarization: [1., 2., 3.],
        cutoff: 4,
        harmonic_order: 3,
        phase: 0.,
        ramp_steps: 4,
    }
}

#[test]
fn stationary_many_electron_action_has_the_dipole_field_derivative() {
    let (calc, mol, scf) = water();
    let state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
    for kernel in [DensityKernel::FullComplex, DensityKernel::RealSymmetric] {
        let run = |field| {
            let opts = SccOptions {
                kernel,
                drive: drive(field),
                samples: 25,
                max_iterations: 120,
                mixing: 0.5,
                tolerance: 2e-12,
                rt_steps: 0,
            };
            periodic_scc(&calc, &mol, &scf, &state, &opts).unwrap()
        };
        let zero = run(0.);
        assert!((zero.reference_total_energy - zero.total_quasienergy).abs() < 1e-10);
        let a = 0.003;
        let center = run(a);
        let expected = -center.harmonics_real[1]
            .iter()
            .zip([1., 2., 3.])
            .map(|(v, d)| v * d / 14f64.sqrt())
            .sum::<f64>();
        let slopes: Vec<_> = [0.004, 0.002, 0.001, 0.0005]
            .into_iter()
            .map(|h| (run(a + h).total_quasienergy - run(a - h).total_quasienergy) / (2. * h))
            .collect();
        let rich = (4. * slopes[3] - slopes[2]) / 3.;
        eprintln!("{:?} dQ/dA={rich:e} dipole={expected:e}", kernel);
        assert!((rich - expected).abs() < 2e-8);
    }
}

#[test]
fn every_driven_scc_nuclear_force_matches_reconverged_molecular_actions() {
    let (calc, _, scf) = water();
    let atoms = vec![
        gxtb_rs::molecule::Atom {
            atomic_number: 1,
            position: [0., 0., 0.],
        },
        gxtb_rs::molecule::Atom {
            atomic_number: 1,
            position: [0.23, 0.34, 1.4],
        },
    ];
    let mol = Molecule::new(atoms.clone(), 0).unwrap();
    let state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
    for kernel in [DensityKernel::FullComplex, DensityKernel::RealSymmetric] {
        let opts = SccOptions {
            kernel,
            drive: drive(0.01),
            samples: 25,
            max_iterations: 120,
            tolerance: 2e-12,
            mixing: 0.5,
            rt_steps: 0,
        };
        let result = periodic_scc_with_hessian(&calc, &mol, &scf, &state, &opts).unwrap();
        let grad = result.nuclear_gradient.unwrap();
        let hess = result.nuclear_hessian.unwrap();
        assert!(hess.response_residual < 1e-7);
        let displaced = |axis: usize, shift: f64| {
            let mut displaced = atoms.clone();
            displaced[axis / 3].position[axis % 3] += shift;
            let mol = Molecule::new(displaced, 0).unwrap();
            let state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
            periodic_scc_with_gradient(&calc, &mol, &scf, &state, &opts).unwrap()
        };
        let mut error = 0f64;
        let mut herror = 0f64;
        for i in 0..6 {
            let fd: Vec<_> = [0.016, 0.008, 0.004, 0.002]
                .into_iter()
                .map(|h| {
                    let plus = displaced(i, h);
                    let minus = displaced(i, -h);
                    let gp = plus.nuclear_gradient.unwrap();
                    let gm = minus.nuclear_gradient.unwrap();
                    let dg: Vec<_> = gp
                        .iter()
                        .flatten()
                        .zip(gm.iter().flatten())
                        .map(|(a, b)| (a - b) / (2. * h))
                        .collect();
                    (
                        (plus.total_quasienergy - minus.total_quasienergy) / (2. * h),
                        dg,
                    )
                })
                .collect();
            error = error.max(((4. * fd[3].0 - fd[2].0) / 3. - grad[i / 3][i % 3]).abs());
            for j in 0..6 {
                herror =
                    herror.max(((4. * fd[3].1[j] - fd[2].1[j]) / 3. - hess.matrix[(i, j)]).abs());
            }
        }
        eprintln!(
            "{kernel:?} maximum SCC nuclear gradient error {error:e}, 6x6 Hessian error {herror:e}"
        );
        assert!(error < 1e-7);
        assert!(herror < 2e-6);
    }
}

#[test]
fn self_consistent_periodic_water_and_independent_propagation() {
    let (calc, mol, scf) = water();
    let state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
    let mut opts = SccOptions {
        kernel: DensityKernel::FullComplex,
        drive: drive(0.),
        samples: 25,
        max_iterations: 100,
        tolerance: 2e-11,
        mixing: 0.4,
        rt_steps: 0,
    };
    let zero = periodic_scc(&calc, &mol, &scf, &state, &opts).unwrap();
    assert!(zero.equation_residual < 1e-8);
    assert!(
        zero.harmonics_real[1..]
            .iter()
            .flatten()
            .all(|v| v.abs() < 1e-10)
    );
    opts.drive.field = 0.0005;
    opts.rt_steps = 128;
    let result = periodic_scc(&calc, &mol, &scf, &state, &opts).unwrap();
    eprintln!(
        "periodic SCC residual {}, RT cycle {:?}, harmonic {:?}, fundamental {:?}",
        result.equation_residual,
        result.rt_periodicity_error,
        result.rt_harmonic_error,
        result.harmonics_real[1]
    );
    assert!(result.converged && result.max_fock_change <= opts.tolerance);
    assert!(result.rt_periodicity_error.unwrap() < 2e-6);
    assert!(result.rt_harmonic_error.unwrap() < 2e-6);
    // Independently build the FULL complex tangent-space Jacobian. The standard
    // zero-antisymmetric-exchange Casida tensor is separately stored in the fixture.
    let mut last: Option<Vec<f64>> = None;
    for h in [8e-4, 4e-4, 2e-4, 1e-4] {
        let tensor =
            linear_response::complex_alpha(&calc, &mol, &scf, &state, opts.drive.omega, h).unwrap();
        if let Some(prev) = last {
            for (a, b) in tensor.iter().flatten().zip(prev) {
                assert!((a - b).abs() < 1e-7);
            }
        }
        last = Some(tensor.into_iter().flatten().collect::<Vec<f64>>());
    }
    let alpha = last.unwrap();
    for j in 0..3 {
        let expected = (0..3)
            .map(|i| alpha[3 * j + i] * (i + 1) as f64 / 14_f64.sqrt())
            .sum::<f64>();
        let actual = 2. * result.harmonics_real[1][j] / opts.drive.field;
        eprintln!("component {j}: screened {expected}, Floquet {actual}");
        assert!((actual - expected).abs() < 2e-4);
    }
    opts.rt_steps = 0;
    opts.max_iterations = 1;
    assert!(periodic_scc(&calc, &mol, &scf, &state, &opts).is_err());
}

#[test]
fn analytic_directional_quasienergies_reconverge_at_each_displacement() {
    let (calc, mol, scf) = water();
    let mut state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
    let p = [
        [0.05, 0.03, -0.04],
        [0.14, -0.06, 0.17],
        [-0.11, 0.13, 0.025],
    ];
    let opts = drive(0.002);
    let result = along_pattern(&calc, &mol, &scf, &mut state, &p, &opts).unwrap();
    let value = |t: f64| {
        let mut atoms = mol.atoms().to_vec();
        for (atom, d) in atoms.iter_mut().zip(p) {
            for (v, s) in atom.position.iter_mut().zip(d) {
                *v += s * t;
            }
        }
        let mol = Molecule::new(atoms, 0).unwrap();
        let state = calc.generate_scf_state(&mol, scf.clone()).unwrap();
        FrozenFloquetModel::from_state(&calc, &mol, &scf, &state)
            .unwrap()
            .solve(&opts)
            .unwrap()
            .quasienergies
    };
    let center = value(0.);
    let mut curves = Vec::new();
    for h in [0.04, 0.02, 0.01, 0.005] {
        let left = value(-h);
        let right = value(h);
        let g: Vec<_> = (0..center.len())
            .map(|i| (right[i] - left[i]) / (2. * h))
            .collect();
        let hess: Vec<_> = (0..center.len())
            .map(|i| (right[i] + left[i] - 2. * center[i]) / (h * h))
            .collect();
        curves.push((g, hess));
    }
    for i in 0..center.len() {
        let gradient = (4. * curves[3].0[i] - curves[2].0[i]) / 3.;
        let curvature = (4. * curves[3].1[i] - curves[2].1[i]) / 3.;
        eprintln!(
            "branch {i} gradient {} vs {gradient}, curvature {} vs {curvature}",
            result.quasienergy_gradient[i], result.quasienergy_curvature[i]
        );
        assert!((gradient - result.quasienergy_gradient[i]).abs() < 2e-7);
        assert!((curvature - result.quasienergy_curvature[i]).abs() < 2e-6);
    }
}
