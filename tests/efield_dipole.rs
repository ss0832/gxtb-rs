// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! External-electric-field + dipole-moment consistency tests (full SCF).

use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn water() -> Molecule {
    Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water geometry")
}

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn energy_only_options(field: Option<[f64; 3]>) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options.electric_field = field;
    options
}

/// The molecular dipole (Mulliken monopoles + cumulative atomic dipoles)
/// reproduces the reference implementation's printed water dipole.
#[test]
fn water_dipole_matches_reference() {
    let result = calculator()
        .calculate_with_generated_scf(&water(), energy_only_options(None))
        .expect("water calculation");
    let dipole = result
        .dipole
        .expect("water is molecular, so it has a length-gauge dipole");
    assert!(dipole[0].abs() < 1.0e-5, "mu_x = {}", dipole[0]);
    assert!(dipole[1].abs() < 1.0e-5, "mu_y = {}", dipole[1]);
    assert!(
        (dipole[2] - 0.809228).abs() < 5.0e-6,
        "mu_z = {} (reference 0.809228 au)",
        dipole[2]
    );
}

/// dE/dF = -mu: the finite-difference field derivative of the total energy
/// matches the zero-field dipole moment.
#[test]
fn field_energy_derivative_matches_dipole() {
    let calculator = calculator();
    let molecule = water();
    let zero_field = calculator
        .calculate_with_generated_scf(&molecule, energy_only_options(None))
        .expect("zero-field calculation");
    let zero_dipole = zero_field
        .dipole
        .expect("water is molecular, so it has a length-gauge dipole");
    let h = 1.0e-3;
    for axis in 0..3 {
        let mut field = [0.0; 3];
        field[axis] = h;
        let plus = calculator
            .calculate_with_generated_scf(&molecule, energy_only_options(Some(field)))
            .expect("plus-field calculation");
        field[axis] = -h;
        let minus = calculator
            .calculate_with_generated_scf(&molecule, energy_only_options(Some(field)))
            .expect("minus-field calculation");
        let slope = (plus.energy.total() - minus.energy.total()) / (2.0 * h);
        assert!(
            (slope + zero_dipole[axis]).abs() < 2.0e-5,
            "axis {axis}: dE/dF = {slope}, -mu = {}",
            -zero_dipole[axis]
        );
    }
}

/// The analytic gradient with a field applied matches central finite
/// differences of the total energy.
#[test]
fn field_gradient_matches_finite_difference() {
    let calculator = calculator();
    let molecule = water();
    let field = Some([0.002, -0.001, 0.003]);

    let mut options = GeneratedScfOptions::default();
    options.electric_field = field;
    let analytic = calculator
        .calculate_with_generated_scf(&molecule, options)
        .expect("analytic gradient");

    // ALL 3N components, not a sample: the field term's gradient has a
    // per-atom explicit-position channel (−q_A field) that a sampled subset
    // can miss on the atoms it skips.
    let bohr_step = 2.0e-4;
    for atom in 0..molecule.len() {
        for axis in 0..3 {
            let displaced = |sign: f64| -> f64 {
                let mut atoms = molecule.atoms().to_vec();
                atoms[atom].position[axis] += sign * bohr_step;
                let shifted = Molecule::new(atoms, molecule.total_charge()).expect("geometry");
                calculator
                    .calculate_with_generated_scf(&shifted, energy_only_options(field))
                    .expect("displaced energy")
                    .energy
                    .total()
            };
            let fd = (displaced(1.0) - displaced(-1.0)) / (2.0 * bohr_step);
            let have = analytic.gradient[atom][axis];
            assert!(
                (fd - have).abs() < 5.0e-6,
                "atom {atom} axis {axis}: analytic {have} vs FD {fd}"
            );
        }
    }
}

/// The analytic Hessian with a field applied matches the numerical Hessian —
/// full matrix, RHF water and UHF hydroxyl radical.
///
/// Two-layer gate, deliberately: the ABSOLUTE comparison is calibrated
/// in-test against the field-free baseline of the same fixture (its deviation
/// is numerical-reference truncation at step 5e-3, not analytic error), while
/// the FIELD-INDUCED DIFFERENCE `H(field) − H(0)` is gated at 5e-6 — the
/// truncation error largely cancels in the difference, so this layer isolates
/// exactly the new field wiring (the frozen field blocks + the F_R field
/// columns) from the baseline's known reference noise.
#[test]
fn field_hessian_matches_finite_difference() {
    use gxtb_rs::hessian::numerical::numerical_hessian;
    use gxtb_rs::{HessianOptions, analytic_hessian};

    let calculator = calculator();
    let field = [0.002, -0.001, 0.003];
    let hydroxyl = Molecule::with_charge_and_multiplicity(
        vec![
            gxtb_rs::Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            gxtb_rs::Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.83],
            },
        ],
        0,
        2,
    )
    .expect("OH radical");

    for (label, molecule) in [("water RHF", water()), ("OH UHF", hydroxyl)] {
        let mut with_field = GeneratedScfOptions::default();
        with_field.electric_field = Some(field);
        let zero_field = GeneratedScfOptions::default();
        let fd_options = HessianOptions {
            step_bohr: 5.0e-3,
            ..Default::default()
        };

        let analytic_f = analytic_hessian(&calculator, &molecule, &with_field).expect("analytic");
        let analytic_0 = analytic_hessian(&calculator, &molecule, &zero_field).expect("analytic");
        let numerical_f =
            numerical_hessian(&calculator, &molecule, &with_field, &fd_options).expect("fd");
        let numerical_0 =
            numerical_hessian(&calculator, &molecule, &zero_field, &fd_options).expect("fd");

        let n = 3 * molecule.len();
        let mut worst_baseline = 0.0f64;
        let mut worst_absolute = 0.0f64;
        let mut worst_difference = 0.0f64;
        for a in 0..n {
            for b in 0..n {
                worst_baseline =
                    worst_baseline.max((analytic_0[(a, b)] - numerical_0[(a, b)]).abs());
                worst_absolute =
                    worst_absolute.max((analytic_f[(a, b)] - numerical_f[(a, b)]).abs());
                let analytic_shift = analytic_f[(a, b)] - analytic_0[(a, b)];
                let numerical_shift = numerical_f[(a, b)] - numerical_0[(a, b)];
                worst_difference = worst_difference.max((analytic_shift - numerical_shift).abs());
            }
        }
        eprintln!(
            "FIELD_HESSIAN {label}: baseline {worst_baseline:.3e}, with field \
             {worst_absolute:.3e}, field-induced shift {worst_difference:.3e} Eh/bohr²"
        );
        // The absolute layer is calibrated against the FIELD-FREE baseline of
        // the same fixture (measured: water RHF ~1e-5, OH UHF ~2e-5 — both are
        // numerical-reference truncation at step 5e-3, not analytic error):
        // the field may not degrade the agreement by more than the wiring
        // tolerance itself. A fixed absolute constant would either mask a
        // regression on the good fixture or fail on the noisy one.
        assert!(
            worst_absolute < worst_baseline + 5.0e-6,
            "{label}: the field DEGRADES the Hessian agreement: baseline \
             {worst_baseline:.3e} -> with field {worst_absolute:.3e} Eh/bohr²"
        );
        assert!(
            worst_difference < 5.0e-6,
            "{label}: FIELD-INDUCED Hessian shift analytic vs numerical, worst |Δ| = \
             {worst_difference:.3e} Eh/bohr² — the field wiring itself is off"
        );
    }
}

/// A zero-vector field must change nothing: the analytic Hessian with
/// `Some([0,0,0])` equals the `None` Hessian element-by-element (numeric
/// equality — the ±0.0 sign is not distinguished).
#[test]
fn zero_field_hessian_is_identical_to_no_field() {
    use gxtb_rs::analytic_hessian;

    let calculator = calculator();
    let molecule = water();
    let none = analytic_hessian(&calculator, &molecule, &GeneratedScfOptions::default())
        .expect("no-field Hessian");
    let mut zero_options = GeneratedScfOptions::default();
    zero_options.electric_field = Some([0.0; 3]);
    let zero = analytic_hessian(&calculator, &molecule, &zero_options).expect("zero-field");

    let n = 3 * molecule.len();
    for a in 0..n {
        for b in 0..n {
            assert!(
                none[(a, b)] == zero[(a, b)],
                "[{a},{b}]: no-field {} vs zero-field {} — a zero field must be inert",
                none[(a, b)],
                zero[(a, b)]
            );
        }
    }
}

#[test]
fn thermal_apt_matches_the_reconverged_dipole_in_both_spin_models() -> gxtb_rs::Result<()> {
    use gxtb_rs::Atom;
    use gxtb_rs::response::apt::analytic_apt;

    let calculator = calculator();
    for (element, multiplicity, field) in [(8, 1, None), (7, 2, Some([0.002, -0.001, 0.004]))] {
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: element,
                    position: [0.04, -0.04, 0.07],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.51, 1.08, 0.15],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.49, 1.12, -0.12],
                },
            ],
            0,
            multiplicity,
        )?;
        let mut options = energy_only_options(field);
        options.scf.electronic_kt = Some(0.063336);
        options.scf.energy_tolerance = 1e-13;
        options.scf.density_tolerance = 1e-11;
        options.scf.residual_tolerance = 1e-11;
        let measured = analytic_apt(&calculator, &molecule, &options)?;
        assert_eq!(measured.len(), 3 * molecule.len());

        let mut cold_options = options.clone();
        cold_options.scf.electronic_kt = Some(0.0);
        let cold = analytic_apt(&calculator, &molecule, &cold_options)?;
        let temperature_effect = cold
            .iter()
            .flatten()
            .zip(measured.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            temperature_effect > 1e-4,
            "the thermal reference must change the APT"
        );
        let mut max_diff = 0.0_f64;
        let mut max_step_drift = 0.0_f64;
        for (coordinate, row) in measured.iter().enumerate() {
            let calculate = |delta: f64| -> gxtb_rs::Result<[f64; 3]> {
                let mut atoms = molecule.atoms().to_vec();
                atoms[coordinate / 3].position[coordinate % 3] += delta;
                let displaced = Molecule::with_charge_and_multiplicity(atoms, 0, multiplicity)?;
                let (point, state) =
                    calculator.calculate_with_generated_state(&displaced, options.clone())?;
                assert!(state.scf.converged && state.scc_converged);
                Ok(point.dipole.expect("molecular dipole"))
            };
            let mut differences = Vec::<[f64; 3]>::new();
            for h in [0.006, 0.003, 0.0015, 0.00075] {
                let plus = calculate(h)?;
                let minus = calculate(-h)?;
                differences.push(std::array::from_fn(|axis| {
                    (plus[axis] - minus[axis]) / (2.0 * h)
                }));
            }
            for (axis, &value) in row.iter().enumerate() {
                let extrapolate =
                    |i: usize| (4.0 * differences[i + 1][axis] - differences[i][axis]) / 3.0;
                max_diff = max_diff.max((value - extrapolate(2)).abs());
                max_step_drift = max_step_drift.max((extrapolate(2) - extrapolate(1)).abs());
            }
        }
        for axis in 0..3 {
            for component in 0..3 {
                let sum: f64 = measured
                    .iter()
                    .skip(axis)
                    .step_by(3)
                    .map(|row| row[component])
                    .sum();
                assert!(sum.abs() < 1e-7);
            }
        }
        println!(
            "thermal multiplicity {multiplicity}: APT max error {max_diff:.3e} e, step drift {max_step_drift:.3e}, cold difference {temperature_effect:.3e} e"
        );
        assert!(max_diff < 2e-6 && max_step_drift < 2e-6);
    }
    Ok(())
}

#[test]
fn analytic_raman_at_an_electric_bias_matches_reconverged_polarizabilities() -> gxtb_rs::Result<()>
{
    use gxtb_rs::Atom;
    use gxtb_rs::response::perturbation::Provenance;
    use gxtb_rs::response::raman::analytic_raman_tensor;
    use gxtb_rs::vibrational::dalpha_from_displaced_polarizabilities_reported;

    let calculator = calculator();
    for molecule in [
        water(),
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 7,
                    position: [0.04, -0.04, 0.07],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.51, 1.08, 0.15],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.49, 1.12, -0.12],
                },
            ],
            0,
            2,
        )?,
    ] {
        let mut scf = energy_only_options(None);
        scf.scf.electronic_kt = Some(0.0);
        scf.scf.energy_tolerance = 1e-13;
        scf.scf.density_tolerance = 1e-11;
        scf.scf.residual_tolerance = 1e-11;
        let baseline = analytic_raman_tensor(&calculator, &molecule, &scf)?;
        scf.electric_field = Some([0.004, -0.003, 0.008]);
        let analytic = analytic_raman_tensor(&calculator, &molecule, &scf)?;
        assert_eq!(analytic.provenance, Provenance::Analytic);
        assert!(analytic.converged);
        let mut references = Vec::new();
        for step in [0.008, 0.004, 0.002, 0.001] {
            let result = dalpha_from_displaced_polarizabilities_reported(
                &calculator,
                &molecule,
                &scf,
                step,
            )?;
            assert!(result.converged);
            references.push(result.dalpha_dr);
        }
        let mut worst = 0.0_f64;
        let mut drift = 0.0_f64;
        let mut field_effect = 0.0_f64;
        for (coordinate, tensor) in analytic.dalpha_dr.iter().enumerate() {
            for (axis, row) in tensor.iter().enumerate() {
                for (field, &value) in row.iter().enumerate() {
                    let component = |step: usize| references[step][coordinate][axis][field];
                    let extrapolate = |i: usize| (4.0 * component(i + 1) - component(i)) / 3.0;
                    worst = worst.max((value - extrapolate(2)).abs());
                    drift = drift.max((extrapolate(2) - extrapolate(1)).abs());
                    field_effect = field_effect
                        .max((value - baseline.dalpha_dr[coordinate][axis][field]).abs());
                }
            }
        }
        println!(
            "multiplicity {}: Raman max error {worst:.3e} bohr^2, step drift {drift:.3e}, bias effect {field_effect:.3e}",
            molecule.spin_multiplicity()
        );
        assert!(worst < 2e-6 && drift < 2e-6);
        assert!(field_effect > 1e-5);
    }
    Ok(())
}

#[test]
fn isothermal_analytic_raman_matches_reconverged_polarizabilities() -> gxtb_rs::Result<()> {
    use gxtb_rs::Atom;
    use gxtb_rs::response::perturbation::Provenance;
    use gxtb_rs::response::raman::analytic_raman_tensor;
    use gxtb_rs::solvation::SolvationRequest;
    use gxtb_rs::vibrational::dalpha_from_displaced_polarizabilities_reported;

    let calculator = calculator();
    let amidogen = Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 7,
                position: [0.04, -0.04, 0.07],
            },
            Atom {
                atomic_number: 1,
                position: [1.51, 1.08, 0.15],
            },
            Atom {
                atomic_number: 1,
                position: [-1.49, 1.12, -0.12],
            },
        ],
        0,
        2,
    )?;
    let solvation = SolvationRequest::from_solvent_name("data/parameters", "water")?;
    for (label, molecule, solvent) in [
        ("water", water(), None),
        ("amidogen", amidogen, None),
        ("water in ALPB", water(), Some(solvation)),
    ] {
        let mut scf = energy_only_options(Some([0.004, -0.003, 0.008]));
        scf.solvation = solvent;
        scf.scf.energy_tolerance = 1e-13;
        scf.scf.density_tolerance = 1e-11;
        scf.scf.residual_tolerance = 1e-11;
        scf.scf.electronic_kt = Some(0.0);
        let baseline = analytic_raman_tensor(&calculator, &molecule, &scf)?;
        scf.scf.electronic_kt = Some(0.063336);
        let analytic = analytic_raman_tensor(&calculator, &molecule, &scf)?;
        assert_eq!(analytic.provenance, Provenance::Analytic);
        assert!(analytic.converged);
        assert_eq!(analytic.solve_count, 9);
        let mut references = Vec::new();
        for step in [0.008, 0.004, 0.002, 0.001] {
            let result = dalpha_from_displaced_polarizabilities_reported(
                &calculator,
                &molecule,
                &scf,
                step,
            )?;
            assert!(result.converged);
            references.push(result.dalpha_dr);
        }
        let mut worst = 0.0_f64;
        let mut drift = 0.0_f64;
        let mut temperature_effect = 0.0_f64;
        for coordinate in 0..3 * molecule.len() {
            for a in 0..3 {
                for b in 0..3 {
                    let value = analytic.dalpha_dr[coordinate][a][b];
                    assert_eq!(value, analytic.dalpha_dr[coordinate][b][a]);
                    let extrapolate = |i: usize| {
                        (4.0 * references[i + 1][coordinate][a][b]
                            - references[i][coordinate][a][b])
                            / 3.0
                    };
                    worst = worst.max((value - extrapolate(2)).abs());
                    drift = drift.max((extrapolate(2) - extrapolate(1)).abs());
                    temperature_effect = temperature_effect
                        .max((value - baseline.dalpha_dr[coordinate][a][b]).abs());
                }
            }
        }
        println!(
            "{label}: isothermal Raman max error {worst:.3e} bohr^2, step drift {drift:.3e}, temperature effect {temperature_effect:.3e}"
        );
        assert!(worst < 2e-6 && drift < 2e-6, "{label}");
        assert!(temperature_effect > 1e-5);
    }
    Ok(())
}
