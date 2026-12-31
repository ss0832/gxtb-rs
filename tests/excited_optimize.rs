// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Excited-state geometry optimization (design §11e).
//!
//! The gates are about the CONTRACT, not about reaching a minimum: converging
//! an excited state is the optimizer's job and it is already gated, while what
//! this wiring adds is (a) descending the EXCITED surface rather than the
//! ground one, (b) identifying the state by its physical transition density, and (c) refusing to call an emission-side vertical gap an
//! adiabatic one. Each of those is asserted here on a deliberately SHORT run,
//! so the gate costs a handful of steps rather than a trajectory.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::response::excited_optimize::{
    ExcitedStateOptimizationOptions, optimize_excited_state, optimize_excited_state_with_observer,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, LbfgsOptions, ParameterStore, TdOptions};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// H2, stretched a little off its ground-state minimum so the excited surface
/// has somewhere to go within a few steps.
fn dihydrogen() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.50],
            },
        ],
        0,
    )
    .expect("H2")
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options.include_derivative_buffers = true;
    options
}

fn short_run(state_index: usize, ground_minimum: Option<f64>) -> ExcitedStateOptimizationOptions {
    ExcitedStateOptimizationOptions {
        state_index,
        td: TdOptions {
            n_states: 2,
            ..TdOptions::default()
        },
        lbfgs: LbfgsOptions {
            // A SHORT run on purpose: the contract is what is under test.
            max_iterations: 6,
            initial_step: 0.05,
            max_line_search: 12,
            ..LbfgsOptions::default()
        },
        ground_state_minimum: ground_minimum,
        ..ExcitedStateOptimizationOptions::default()
    }
}

/// GATE: the run descends the EXCITED surface, follows the root it started
/// on, and reports the adiabatic energy only when it can.
#[test]
fn the_excited_optimization_descends_its_own_surface_and_follows_its_root() {
    let calculator = calculator();
    let molecule = dihydrogen();
    let scf = options();

    let run = short_run(0, None);
    let mut accepted = Vec::new();
    let result = optimize_excited_state_with_observer(
        &calculator,
        &molecule,
        &scf,
        &run,
        |_, geometry, _| {
            accepted.push(geometry.clone());
            Ok(())
        },
    )
    .expect("excited-state optimization");
    // Independent s-Gaussian product formula and separate electron/hole
    // orbital overlaps on the two-AO H2 fixture.
    let frames: Vec<_> = accepted
        .iter()
        .map(|geometry| {
            let state = calculator
                .generate_scf_state(geometry, scf.clone())
                .unwrap();
            let basis = gxtb_rs::formula::coulomb::production_coulomb_basis(
                calculator.parameters(),
                geometry,
                &scf,
            )
            .unwrap();
            assert!(basis.len() == 2 && basis.iter().all(|shell| shell.angular_momentum == 0));
            let s = state.electronic_state.overlap.as_ref().unwrap();
            let f = state.electronic_state.fock.as_ref().unwrap();
            let orbitals = gxtb_rs::scf::generalized_symmetric_eigen(f, s)
                .unwrap()
                .vectors;
            (basis, orbitals)
        })
        .collect();
    let orbitals_overlap = |left: usize, right: usize| {
        let (bra, ca) = &frames[left];
        let (ket, cb) = &frames[right];
        let mut occupied = 0.0;
        let mut virtuals = 0.0;
        for (i, a) in bra.iter().enumerate() {
            for (j, b) in ket.iter().enumerate() {
                let r2 = a
                    .center
                    .iter()
                    .zip(&b.center)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>();
                let mut metric = 0.0;
                for (&ai, &ci) in a.exponents.iter().zip(&a.coefficients) {
                    for (&bj, &cj) in b.exponents.iter().zip(&b.coefficients) {
                        metric += ci
                            * cj
                            * (2.0 * (ai * bj).sqrt() / (ai + bj)).powf(1.5)
                            * (-ai * bj / (ai + bj) * r2).exp();
                    }
                }
                occupied += ca[(i, 0)] * metric * cb[(j, 0)];
                virtuals += ca[(i, 1)] * metric * cb[(j, 1)];
            }
        }
        occupied * virtuals
    };
    assert_eq!(frames.len(), result.history.len());
    let mut max_error = 0.0_f64;
    for (index, row) in result.history.iter().enumerate() {
        assert_eq!(row.followed_root, 0);
        for (reference, measured) in [
            (0, row.overlap_initial),
            (index.saturating_sub(1), row.overlap_previous),
        ] {
            let expected = orbitals_overlap(reference, index).abs()
                / (orbitals_overlap(reference, reference) * orbitals_overlap(index, index)).sqrt();
            max_error = max_error.max((expected - measured).abs());
        }
    }
    println!(
        "Reconstructed {} accepted root overlaps; maximum deviation {max_error:.3e}",
        frames.len()
    );
    assert!(max_error < 1e-9);
    assert!(
        !result.history.is_empty(),
        "the step table is empty; nothing was recorded"
    );
    let first = &result.history[0];
    eprintln!(
        "EXCITED-OPT: {} step(s), E_first {:.10} -> E_final {:.10} Eh, omega {:.6} -> {:.6}, \
         root {} (overlap prev {:.4} / initial {:.4})",
        result.iterations,
        first.iteration.energy,
        result.total_energy,
        first.excitation_energy,
        result.excitation_energy,
        result.final_root,
        result.history.last().expect("a step").overlap_previous,
        result.history.last().expect("a step").overlap_initial
    );

    // (a) it descended the EXCITED surface.
    assert!(
        result.total_energy <= first.iteration.energy + 1.0e-12,
        "the excited total energy rose from {:.12} to {:.12}",
        first.iteration.energy,
        result.total_energy
    );
    let (final_roots, final_direct) = gxtb_rs::response::excited_state_gradient(
        &calculator,
        &result.molecule,
        &scf,
        &run.td,
        result.final_root,
    )
    .unwrap();
    assert!((result.excitation_energy - final_roots.states[result.final_root].omega).abs() < 1e-12);
    assert!((result.total_energy - final_direct.total_energy).abs() < 1e-12);
    for (actual, expected) in result
        .gradient
        .iter()
        .flatten()
        .zip(final_direct.total_gradient.iter().flatten())
    {
        assert!((actual - expected).abs() < 1e-11);
    }
    // The two halves add up to the reported total — a cheap check that the
    // value and its gradient belong to the same surface.
    assert!(
        (result.total_energy - (result.ground_energy + result.excitation_energy)).abs() < 1.0e-10,
        "E_total {:.12} != E0 {:.12} + omega {:.12}",
        result.total_energy,
        result.ground_energy,
        result.excitation_energy
    );
    assert!(
        result.excitation_energy > 0.0,
        "a bound excitation energy must be positive, got {:.6}",
        result.excitation_energy
    );

    // (b) the root was FOLLOWED, and the overlaps say so on every step.
    for step in &result.history {
        assert!(
            (0.0..=1.0 + 1.0e-9).contains(&step.overlap_previous),
            "a physical transition overlap outside [0, 1]: {:.6}",
            step.overlap_previous
        );
        assert!(
            step.overlap_previous > 0.5,
            "step {} lost the root it was following (overlap {:.4}) without saying so",
            step.iteration.iteration,
            step.overlap_previous
        );
    }
    assert_eq!(
        result.final_root, 0,
        "H2's lowest root should not cross over a six-step walk; root_changes = {:?}",
        result.root_changes
    );

    // (c) the adiabatic energy is WITHHELD when it cannot be formed.
    assert!(
        result.adiabatic_excitation_energy.is_none(),
        "no ground-state minimum was supplied, so an adiabatic energy must not be invented"
    );
    assert!(
        result
            .messages
            .iter()
            .any(|line| line.contains("adiabatic excitation = NOT REPORTED")),
        "the withholding must be stated, not silent: {:?}",
        result.messages
    );

    // A supplied ground minimum does not make the six-step excited geometry a minimum.
    let ground_minimum = -1.234_f64;
    let with_ground = optimize_excited_state(
        &calculator,
        &molecule,
        &scf,
        &short_run(0, Some(ground_minimum)),
    )
    .expect("excited-state optimization with a ground minimum");
    assert!(!with_ground.converged);
    assert!(with_ground.adiabatic_excitation_energy.is_none());
    assert!(with_ground.messages.iter().any(|line| {
        line.contains("adiabatic excitation = NOT REPORTED") && line.contains("did not converge")
    }));
}

/// GATE: the refusals name their stage, and the input errors are input
/// errors — both BEFORE any trajectory is paid for.
#[test]
fn excited_optimization_refusals_name_their_stage() {
    let calculator = calculator();
    let scf = options();

    // A root above the solved spectrum is an INPUT error, and it says how to
    // fix it.
    let error = optimize_excited_state(&calculator, &dihydrogen(), &scf, &short_run(5, None))
        .expect_err("a root above n_states");
    match &error {
        gxtb_rs::GxtbError::InvalidInput(message) => assert!(
            message.contains("n_states"),
            "the refusal must name the knob that fixes it: {message}"
        ),
        other => panic!("expected an InvalidInput, got {other:?}"),
    }

    // A tracking threshold outside [0, 1] is an input error, not a clamp.
    let mut bad = short_run(0, None);
    bad.tracking_threshold = 1.5;
    let error = optimize_excited_state(&calculator, &dihydrogen(), &scf, &bad)
        .expect_err("an impossible tracking threshold");
    assert!(
        matches!(error, gxtb_rs::GxtbError::InvalidInput(_)),
        "{error}"
    );
}

fn nonstationary_water() -> [Atom; 3] {
    [
        Atom { atomic_number: 8, position: [0.05, -0.08, 0.12] },
        Atom { atomic_number: 1, position: [1.55, 0.20, -0.13] },
        Atom { atomic_number: 1, position: [-0.32, 1.71, 0.19] },
    ]
}

#[test]
fn the_raw_excited_hessian_obeys_rotation_covariance_away_from_stationarity() {
    use gxtb_rs::response::ResponseSolverConfig;
    use gxtb_rs::response::excited_hessian::excited_state_hessian;
    use gxtb_rs::response::gradient::excited_state_gradient;

    let atoms = nonstationary_water();
    let geometry = Molecule::new(atoms.to_vec(), 0).unwrap();
    let calc = calculator();
    let mut scf = options();
    scf.scf.energy_tolerance = 1.0e-13;
    scf.scf.density_tolerance = 1.0e-11;
    scf.scf.residual_tolerance = 1.0e-11;
    let td = TdOptions { n_states: 2, tolerance: 1.0e-12, ..Default::default() };
    let cfg = ResponseSolverConfig {
        tolerance: 1.0e-11,
        accept_residual: 1.0e-10,
        ..Default::default()
    };
    let (spectrum, gradient) = excited_state_gradient(&calc, &geometry, &scf, &td, 0).unwrap();
    let hessian = excited_state_hessian(&calc, &geometry, &scf, &td, 0, &cfg).unwrap();
    assert!(gradient.converged && hessian.converged);
    assert!((hessian.omega - spectrum.states[0].omega).abs() < 1.0e-10);
    assert!(spectrum.states[1].omega - spectrum.states[0].omega > 1.0e-4);

    let generator = |axis: usize, vector: [f64; 3]| {
        let mut image = [0.0; 3];
        image[(axis + 1) % 3] = -vector[(axis + 2) % 3];
        image[(axis + 2) % 3] = vector[(axis + 1) % 3];
        image
    };
    let sets = [
        (&hessian.total_hessian, &gradient.total_gradient),
        (&hessian.omega_hessian, &gradient.excitation_gradient),
    ];
    let mut ward_error = [0.0_f64; 2];
    for (pair, (h, g)) in sets.into_iter().enumerate() {
        let mut signal = 0.0_f64;
        for axis in 0..3 {
            let tangent: Vec<f64> = atoms.iter().flat_map(|a| generator(axis, a.position)).collect();
            let reference: Vec<_> = g.iter().flat_map(|&v| generator(axis, v)).collect();
            for (a, &component) in reference.iter().enumerate() {
                let actual = tangent.iter().enumerate().map(|(b, v)| h[(a, b)] * v).sum::<f64>();
                ward_error[pair] = ward_error[pair].max((actual - component).abs());
                signal = signal.max(component.abs());
            }
        }
        assert!(signal > 1.0e-5);
        assert!(ward_error[pair] <= 1.0e-7 + 1.0e-6 * signal);
    }

    let axis = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
    let (sin, cos) = 0.57_f64.sin_cos();
    let rod: [[f64; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            let basis = std::array::from_fn(|i| f64::from(i == b));
            let cross = (0..3).map(|i| axis[i] * generator(i, basis)[a]).sum::<f64>();
            cos * f64::from(a == b) + sin * cross + (1.0 - cos) * axis[a] * axis[b]
        })
    });
    let rotate = |v: [f64; 3]| rod.map(|r| r.iter().zip(v).map(|(&a, b)| a * b).sum());
    let rotated = Molecule::new(
        atoms.iter().map(|a| Atom { position: rotate(a.position), ..*a }).collect(), 0,
    ).unwrap();
    let (other_spectrum, other_gradient) = excited_state_gradient(&calc, &rotated, &scf, &td, 0).unwrap();
    let other_hessian = excited_state_hessian(&calc, &rotated, &scf, &td, 0, &cfg).unwrap();
    assert!(other_gradient.converged && other_hessian.converged);
    for (original, transformed) in spectrum.states.iter().zip(&other_spectrum.states) {
        assert!((original.omega - transformed.omega).abs() < 1.0e-9);
    }
    let mut max_rotation_error = 0.0_f64;
    let mut max_gradient_error = 0.0_f64;
    for (h, rotated_h, g, rotated_g) in [
        (&hessian.total_hessian, &other_hessian.total_hessian, &gradient.total_gradient, &other_gradient.total_gradient),
        (&hessian.omega_hessian, &other_hessian.omega_hessian, &gradient.excitation_gradient, &other_gradient.excitation_gradient),
    ] {
        for (a, (original, transformed)) in g.iter().zip(rotated_g).enumerate() {
            for (actual, reference) in transformed.iter().zip(rotate(*original)) {
                max_gradient_error = max_gradient_error.max((actual - reference).abs());
            }
            for b in 0..atoms.len() {
                for i in 0..3 {
                    for j in 0..3 {
                        let expected = (0..3).flat_map(|k| (0..3).map(move |l| (k, l)))
                            .map(|(k, l)| rod[i][k] * h[(3*a+k, 3*b+l)] * rod[j][l]).sum::<f64>();
                        max_rotation_error = max_rotation_error.max(
                            (rotated_h[(3*a+i, 3*b+j)] - expected).abs(),
                        );
                    }
                }
            }
        }
    }
    assert!(max_rotation_error < 1.0e-7);
    assert!(max_gradient_error < 1.0e-8);
    println!(
        "water Ward identity max errors {ward_error:?} Eh/bohr; rotation Hessian {max_rotation_error:.3e} Eh/bohr^2, \
         gradient {max_gradient_error:.3e} Eh/bohr, response residuals {:.3e}/{:.3e}",
        hessian.max_residual, other_hessian.max_residual
    );
}

#[test]
fn phase_free_transition_dipole_derivatives_survive_large_translations() {
    use gxtb_rs::matrix::Matrix;
    use gxtb_rs::response::ResponseSolverConfig;
    use gxtb_rs::response::excited_hessian::transition_dipole_derivatives;
    use gxtb_rs::response::gradient::excited_state_gradient;

    let atoms = nonstationary_water();
    let geometry = Molecule::new(atoms.to_vec(), 0).unwrap();
    let calc = calculator();
    let mut scf = options();
    scf.overlap_diagonal_shift = 0.0;
    scf.scf.energy_tolerance = 1.0e-13;
    scf.scf.density_tolerance = 1.0e-11;
    scf.scf.residual_tolerance = 1.0e-11;
    let td = TdOptions { n_states: 2, tolerance: 1.0e-12, ..Default::default() };
    let cfg = ResponseSolverConfig {
        tolerance: 1.0e-11,
        accept_residual: 1.0e-10,
        ..Default::default()
    };
    let generated = calc.generate_scf_state(&geometry, scf.clone()).unwrap();
    let state = &generated.electronic_state;
    let s = state.overlap.as_ref().unwrap();
    let minimum_overlap = gxtb_rs::scf::generalized_symmetric_eigen(s, &Matrix::identity(s.nrows()))
        .unwrap().values[0];
    assert!(minimum_overlap > 1.0e-3);
    let orbitals = gxtb_rs::scf::generalized_symmetric_eigen(state.fock.as_ref().unwrap(), s)
        .unwrap().vectors;
    let mo_overlap = orbitals.transpose().mul(s).unwrap().mul(&orbitals).unwrap();
    let (spectrum, independent_gradient) = excited_state_gradient(&calc, &geometry, &scf, &td, 0).unwrap();
    let gaps = spectrum.states[1].omega - spectrum.states[0].omega;
    assert!(gaps > 1.0e-3);
    let mut transition_charge = 0.0_f64;
    let (occupied, virtuals) = (spectrum.n_occupied, spectrum.n_virtual);
    for i in 0..occupied {
        for a in 0..virtuals {
            transition_charge += std::f64::consts::SQRT_2 * spectrum.states[0].amplitudes[i * virtuals + a]
                * mo_overlap[(occupied + a, i)];
        }
    }
    assert!(transition_charge.abs() < 1.0e-12);

    let translated_geometry = Molecule::new(
        atoms.iter().map(|a| Atom {
            position: std::array::from_fn(|axis| a.position[axis] + [30.0, -20.0, 10.0][axis]), ..*a
        }).collect(), 0,
    ).unwrap();
    let base = transition_dipole_derivatives(&calc, &geometry, &scf, &td, 0, &cfg).unwrap();
    let translated = transition_dipole_derivatives(&calc, &translated_geometry, &scf, &td, 0, &cfg).unwrap();
    assert!(base.converged && translated.converged && independent_gradient.converged);
    let square = base.transition_dipole.iter().map(|u| u * u).sum::<f64>();
    assert!(square > 1.0e-6);
    assert!(base.oscillator_strength_gradient.iter().any(|value| value.abs() > 1.0e-5));
    let outer = |u: [f64; 3], v: [f64; 3]| -> [f64; 9] {
        std::array::from_fn(|i| u[i / 3] * v[i % 3])
    };
    let derivative = |mu: [f64; 3], d_mu: [f64; 3]| -> [f64; 9] {
        let a = outer(mu, d_mu);
        let b = outer(d_mu, mu);
        std::array::from_fn(|i| a[i] + b[i])
    };
    let mut tensor_error = 0.0_f64;
    let mut derivative_error = 0.0_f64;
    let mut sum_error = 0.0_f64;
    let mut oscillator_error = 0.0_f64;
    let reference = outer(base.transition_dipole, base.transition_dipole);
    let other = outer(translated.transition_dipole, translated.transition_dipole);
    for (a, b) in reference.into_iter().zip(other) {
        tensor_error = tensor_error.max((a - b).abs());
    }
    for axis in 0..3 {
        let mut translation_sum = [0.0_f64; 9];
        let mut oscillator_sum = 0.0;
        for atom in 0..3 {
            let coord = atom * 3 + axis;
            let jacobian = derivative(base.transition_dipole, base.dipole_gradient[coord]);
            let other = derivative(translated.transition_dipole, translated.dipole_gradient[coord]);
            for (i, (a, b)) in jacobian.into_iter().zip(other).enumerate() {
                derivative_error = derivative_error.max((a - b).abs());
                translation_sum[i] += a;
            }
            let trace = jacobian[0] + jacobian[4] + jacobian[8];
            let omega_gradient = independent_gradient.excitation_gradient[atom][axis];
            let expected = (2.0 / 3.0) * (omega_gradient * square + base.omega * trace);
            assert!((trace - base.square_gradient[coord]).abs() < 1.0e-12);
            oscillator_error = oscillator_error.max((expected - base.oscillator_strength_gradient[coord]).abs());
            assert!((base.oscillator_strength_gradient[coord] - translated.oscillator_strength_gradient[coord]).abs() < 1.0e-8);
            oscillator_sum += base.oscillator_strength_gradient[coord];
        }
        sum_error = sum_error.max(oscillator_sum.abs());
        for component in translation_sum {
            sum_error = sum_error.max(component.abs());
        }
    }
    assert!(tensor_error < 1.0e-8 && derivative_error < 1.0e-8);
    assert!(sum_error < 1.0e-7 && oscillator_error < 1.0e-9);
    println!(
        "water raw overlap min {minimum_overlap:.6e}, transition charge {transition_charge:.3e}, dipole square {square:.6e}, \
         tensor difference {tensor_error:.3e}, derivative difference {derivative_error:.3e}, translation sum {sum_error:.3e}, \
         oscillator derivative error {oscillator_error:.3e}, response residuals {:.3e}/{:.3e}",
        base.max_residual, translated.max_residual
    );
}

#[test]
fn franck_condon_cli_uses_only_converged_minima_for_its_absolute_origin() {
    use gxtb_rs::hessian::{FREQUENCY_AU_TO_CM, atomic_mass};
    use gxtb_rs::molecule::CoordinateUnit;
    use std::fs;
    use std::process::Command;

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let work = std::env::temp_dir().join(format!("gxtb-fc-origin-{}-{stamp}", std::process::id()));
    fs::create_dir(&work).unwrap();
    fs::write(
        work.join("h2.xyz"),
        "2\nStretched H2 (angstrom)\nH 0 0 0\nH 0 0 0.97\n",
    )
    .unwrap();
    let binary = std::env::var_os("GXTB_CLI_MATRIX_BIN")
        .unwrap_or_else(|| env!("CARGO_BIN_EXE_gxtb-rs").into());
    let run = |extra: &[&str]| {
        Command::new(&binary)
            .current_dir(&work)
            .env_remove("GXTB_PARAMS")
            .args([
                "h2.xyz",
                "--td",
                "1",
                "--opt-excited",
                "1",
                "--fc-max-quanta",
                "2",
                "--fc-max-total",
                "2",
            ])
            .args(extra)
            .output()
            .unwrap()
    };

    let capped = run(&[
        "--opt",
        "--opt-max-iterations",
        "1",
        "--fc-spectrum",
        "relative.dat",
    ]);
    assert!(
        capped.status.success(),
        "{}",
        String::from_utf8_lossy(&capped.stderr)
    );
    assert!(String::from_utf8_lossy(&capped.stdout).contains("optimization: converged=false"));
    let relative = fs::read_to_string(work.join("relative.dat")).unwrap();
    assert!(relative.starts_with("# relative wavenumbers"), "{relative}");
    assert!(relative.contains("# converged false"), "{relative}");
    assert!(relative.contains("ground-state optimization or its final SCF did not converge"));

    let refused = run(&[
        "--opt",
        "--opt-max-iterations",
        "1",
        "--vibronic-absorption",
        "refused.dat",
    ]);
    assert!(!refused.status.success());
    assert!(
        String::from_utf8_lossy(&refused.stderr)
            .contains("needs converged ground-state optimization")
    );
    assert!(!work.join("refused.dat").exists());

    // With only the excited minimum, the ground energy at that geometry
    // defines a vertical gap. The relative FC band has no absolute origin.
    let explicit = run(&[
        "--fc-spectrum",
        "vertical-only.dat",
        "--vibronic-absorption",
        "explicit-origin.dat",
        "--vibronic-origin",
        "12345",
    ]);
    assert!(
        explicit.status.success(),
        "{}",
        String::from_utf8_lossy(&explicit.stderr)
    );
    let vertical_only = fs::read_to_string(work.join("vertical-only.dat")).unwrap();
    assert!(vertical_only.starts_with("# relative wavenumbers"), "{vertical_only}");
    let explicit_origin = fs::read_to_string(work.join("explicit-origin.dat")).unwrap();
    assert!(explicit_origin.contains("# absolute_origin_cm^-1 1.234500000000e4;"));

    let clean = run(&[
        "--opt",
        "--fc-spectrum",
        "absolute.dat",
        "--vibronic-absorption",
        "band.dat",
    ]);
    assert!(
        clean.status.success(),
        "{}",
        String::from_utf8_lossy(&clean.stderr)
    );
    let absolute = fs::read_to_string(work.join("absolute.dat")).unwrap();
    assert!(
        absolute.starts_with("# absolute 0-0 origin = "),
        "{absolute}"
    );
    assert!(absolute.contains("# converged true"), "{absolute}");
    let band = fs::read_to_string(work.join("band.dat")).unwrap();
    let printed_origin: f64 = band
        .lines()
        .find_map(|line| line.strip_prefix("# absolute_origin_cm^-1 "))
        .unwrap()
        .split_once(';')
        .unwrap()
        .0
        .parse()
        .unwrap();

    let ground =
        Molecule::from_xyz_file(work.join("h2.opt.xyz"), CoordinateUnit::Angstrom).unwrap();
    let excited =
        Molecule::from_xyz_file(work.join("h2.opt-excited.xyz"), CoordinateUnit::Angstrom).unwrap();
    let calculator = calculator();
    let energy = |geometry: &Molecule, displacement: f64, is_excited: bool| {
        let mut atoms = geometry.atoms().to_vec();
        atoms[0].position[2] -= displacement / 2.0;
        atoms[1].position[2] += displacement / 2.0;
        let trial = Molecule::new(atoms, 0).unwrap();
        let scf = options();
        let ground = calculator
            .calculate_with_generated_scf(&trial, scf.clone())
            .unwrap();
        let omega = if is_excited {
            gxtb_rs::response::excitations(
                &calculator,
                &trial,
                &scf,
                &TdOptions {
                    n_states: 1,
                    ..TdOptions::default()
                },
            )
            .unwrap()
            .states[0]
                .omega
        } else {
            0.0
        };
        ground.energy.free_energy() + omega
    };
    let finite_difference = |geometry: &Molecule, is_excited| {
        let center = energy(geometry, 0.0, is_excited);
        let estimates: Vec<_> = [0.032_f64, 0.016, 0.008, 0.004]
            .into_iter()
            .map(|step| {
                (energy(geometry, step, is_excited) - 2.0 * center
                    + energy(geometry, -step, is_excited))
                    / step.powi(2)
            })
            .collect();
        // The electronic energy precision is amplified by the second difference.
        // Use the middle pair for the extrapolation and check both adjacent pairs.
        let extrapolated = (estimates[2] * 4.0 - estimates[1]) / 3.0;
        for [coarse, fine] in [[0, 1], [2, 3]] {
            let other = (estimates[fine] * 4.0 - estimates[coarse]) / 3.0;
            assert!((other - extrapolated).abs() < 2.0e-6);
        }
        extrapolated
    };
    let ground_curvature = finite_difference(&ground, false);
    let excited_curvature = finite_difference(&excited, true);
    let reduced_mass = atomic_mass(1).unwrap() / 2.0;
    let zpe_difference = 0.5
        * FREQUENCY_AU_TO_CM
        * ((excited_curvature / reduced_mass).sqrt() - (ground_curvature / reduced_mass).sqrt());
    let separate_origin = (energy(&excited, 0.0, true) - energy(&ground, 0.0, false))
        * gxtb_rs::anharmonic::vpt2::HARTREE_TO_CM
        + zpe_difference;
    println!(
        "H2 origin {printed_origin:.9} cm^-1, independent origin {separate_origin:.9} cm^-1, zero-point difference {zpe_difference:.9} cm^-1"
    );
    assert!((separate_origin - printed_origin).abs() < 0.03);
    let vertical_origin = (energy(&excited, 0.0, true) - energy(&excited, 0.0, false))
        * gxtb_rs::anharmonic::vpt2::HARTREE_TO_CM
        + zpe_difference;
    let ground_energy = energy(&ground, 0.0, false);
    let excited_energy = energy(&excited, 0.0, true);
    let shifted_origin = ((excited_energy - 10000.0) - (ground_energy - 10000.0))
        * gxtb_rs::anharmonic::vpt2::HARTREE_TO_CM
        + zpe_difference;
    assert!((vertical_origin - printed_origin).abs() > 100.0);
    assert!((shifted_origin - separate_origin).abs() < 1.0e-6);
    println!("emission-side vertical plus ZPE {vertical_origin:.9} cm^-1, explicit 12345 cm^-1");
    fs::remove_dir_all(work).unwrap();
}

#[test]
fn a_real_rpa_root_has_unit_tracking_overlap_when_recomputed() {
    let calculator = calculator();
    let scf = options();
    let molecule = dihydrogen();
    let mut run = short_run(0, None);
    run.td.method = gxtb_rs::TdMethod::Rpa;
    // Accept the input geometry immediately to measure the same physical root twice.
    run.lbfgs.gradient_rms_tolerance = 1.0e3;
    let spectrum = gxtb_rs::response::excitations(&calculator, &molecule, &scf, &run.td).unwrap();
    let unnormalized = spectrum.states[0]
        .amplitudes
        .iter()
        .map(|v| v * v)
        .sum::<f64>();
    assert!((unnormalized - 1.0).abs() > 1.0e-5);
    let report = optimize_excited_state(&calculator, &molecule, &scf, &run).unwrap();
    assert_eq!(report.history.len(), 1);
    let initial = &report.history[0];
    assert_eq!(initial.followed_root, 0);
    assert!((initial.overlap_previous - 1.0).abs() < 3.0e-14);
    assert!((initial.overlap_initial - 1.0).abs() < 3.0e-14);
    assert!((report.excitation_energy - spectrum.states[0].omega).abs() < 1.0e-12);
    println!(
        "RPA property norm squared {unnormalized:.12e}; normalized tracking overlap {:.12e}",
        initial.overlap_previous
    );
}

/// A periodic cell at fixed lattice vectors: the run converges, and the
/// geometry it stops at is a minimum of the excited-state energy itself.
#[test]
fn a_cell_relaxes_to_a_minimum_of_its_excited_surface() {
    let calculator = calculator();
    let cell = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.05, -0.02, 0.03],
            },
            Atom {
                atomic_number: 1,
                position: [1.40, 0.43, 0.50],
            },
        ],
        0,
    )
    .expect("H2")
    .with_cell(
        gxtb_rs::periodic::Lattice::new([[12.0, 0.0, 0.0], [0.4, 11.4, 0.0], [-0.2, 0.3, 11.8]])
            .expect("cell"),
    );
    let scf = options();
    let run = ExcitedStateOptimizationOptions {
        lbfgs: LbfgsOptions::default(),
        ..short_run(0, None)
    };
    let result = optimize_excited_state(&calculator, &cell, &scf, &run).expect("cell optimization");
    assert!(result.converged, "{:?}", result.warnings);
    assert_eq!(
        result.molecule.cell(),
        cell.cell(),
        "the lattice is held fixed"
    );

    let energy = |molecule: &Molecule| -> f64 {
        gxtb_rs::response::excited_state_gradient(
            &calculator,
            molecule,
            &scf,
            &run.td,
            result.final_root,
        )
        .expect("excited-state energy")
        .1
        .total_energy
    };
    let start = energy(&cell);
    let end = energy(&result.molecule);
    assert!(
        (end - result.total_energy).abs() <= 1.0e-9,
        "{end:.12} vs {:.12}",
        result.total_energy
    );
    assert!(end < start - 1.0e-3, "{start:.6} -> {end:.6}");
    // Along the bond the energy rises on both sides of the end point.
    let atoms = result.molecule.atoms();
    let bond: Vec<f64> = (0..3)
        .map(|k| atoms[1].position[k] - atoms[0].position[k])
        .collect();
    for scale in [-0.02, 0.02] {
        let mut moved = atoms.to_vec();
        for (k, component) in bond.iter().enumerate() {
            moved[1].position[k] += scale * component;
        }
        let moved = Molecule::new(moved, 0)
            .expect("H2")
            .with_cell(cell.cell().expect("cell").clone());
        let raised = energy(&moved) - end;
        assert!(raised > 0.0, "scale {scale}: {raised:.3e}");
    }
}
