// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Pure B^4 response: an independent finite-field SCF oracle, the analytic
//! chi cross check, rigid motions, collinear spin and convergence refusals.
use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::magnetic::{
    ExchangeAntisym, MagneticFieldOptions, MagneticModel, fourth_directional, hypermagnetizability,
    magnetic_field_scf, magnetizability,
};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap())
}
fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.03, 0.05, 0.10],
            },
            Atom {
                atomic_number: 1,
                position: [1.45, 1.10, -0.20],
            },
            Atom {
                atomic_number: 1,
                position: [-1.52, 1.04, 0.17],
            },
        ],
        0,
    )
    .unwrap()
}
fn options() -> GeneratedScfOptions {
    let mut o = GeneratedScfOptions::default();
    o.scf.energy_tolerance = 1e-12;
    o.scf.density_tolerance = 1e-11;
    o.scf.residual_tolerance = 1e-11;
    o.scf.max_cycles = 500;
    o
}
fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1e-30)
}

#[test]
fn pure_magnetic_fourth_matches_a_finite_field_scf_and_analytic_chi() {
    let calculator = calculator();
    let o = options();
    let mut state = calculator.generate_scf_state(&water(), o.clone()).unwrap();
    let analytic =
        hypermagnetizability(&mut state, &o, MagneticModel::LondonPhasePlusTmag).unwrap();
    assert!(analytic.converged);
    assert_eq!(analytic.solve_count, 21);
    assert!(analytic.max_abs > 1e-12, "non-vacuous quartic tensor");
    let chi = magnetizability(
        &state,
        &o,
        MagneticModel::LondonPhasePlusTmag,
        ExchangeAntisym::TracePairing,
    )
    .unwrap();
    for a in 0..3 {
        for b in 0..3 {
            assert!(
                relative(chi.chi[a][b], analytic.magnetizability[a][b]) < 1e-6,
                "chi ({a},{b}): {:e} versus {:e}",
                chi.chi[a][b],
                analytic.magnetizability[a][b]
            );
        }
    }
    let mut field = MagneticFieldOptions::default();
    field.include_zero_field_reference = false;
    field.include_spin_zeeman = false;
    field.scf.energy_tolerance = 1e-13;
    field.scf.residual_tolerance = 1e-12;
    field.scf.max_cycles = 500;
    let energy = |b: [f64; 3]| {
        let run = magnetic_field_scf(&state, &o, b, &field).unwrap();
        assert!(run.converged, "finite field {b:?}: {:?}", run.warnings);
        run.breakdown.total
    };
    let zero = energy([0.0; 3]);
    for vector in [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.75, -1.0]] {
        let fourth = |h: f64| {
            let e = |t: f64| energy(vector.map(|x| x * t)) - zero;
            -(e(2.0 * h) - 4.0 * e(h) - 4.0 * e(-h) + e(-2.0 * h)) / h.powi(4)
        };
        let a = fourth(4.0);
        let b = fourth(2.0);
        let c = fourth(1.0);
        let ratio = (a - b) / (b - c);
        // Remove both the h^2 and h^4 truncation terms using the three
        // independently converged finite-field stencils. No analytic values
        // enter the oracle or its observed h^2 convergence-ratio check.
        let coarse = (4.0 * b - a) / 3.0;
        let fine = (4.0 * c - b) / 3.0;
        let richardson = (16.0 * fine - coarse) / 15.0;
        let expected = fourth_directional(&analytic.tensor, vector);
        eprintln!(
            "quartic {vector:?}: analytic {expected:e}, oracle {richardson:e}, ratio {ratio:e}, relative {:e}",
            relative(expected, richardson)
        );
        assert!(
            relative(expected, richardson) < 1e-5,
            "quartic oracle: {expected:e} versus {richardson:e}"
        );
        assert!(
            (3.5..4.5).contains(&ratio),
            "unresolved Richardson oracle: ratio {ratio:e}"
        );
    }
}

#[test]
fn magnetic_fourth_is_translation_and_rotation_covariant() {
    let calculator = calculator();
    let o = options();
    let molecule = water();
    let mut state = calculator.generate_scf_state(&molecule, o.clone()).unwrap();
    let a = hypermagnetizability(&mut state, &o, MagneticModel::LondonPhasePlusTmag).unwrap();
    let transformed = Molecule::new(
        molecule
            .atoms()
            .iter()
            .map(|atom| Atom {
                atomic_number: atom.atomic_number,
                position: [
                    atom.position[2] + 0.7,
                    atom.position[0] - 0.4,
                    atom.position[1] + 0.6,
                ],
            })
            .collect(),
        0,
    )
    .unwrap();
    let mut state = calculator
        .generate_scf_state(&transformed, o.clone())
        .unwrap();
    let b = hypermagnetizability(&mut state, &o, MagneticModel::LondonPhasePlusTmag).unwrap();
    let map = [2, 0, 1];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                for l in 0..3 {
                    let expected = a.tensor[map[i]][map[j]][map[k]][map[l]];
                    let error = (b.tensor[i][j][k][l] - expected).abs() / a.max_abs.max(b.max_abs);
                    assert!(error < 1e-7, "covariance {i}{j}{k}{l}: {error:e}");
                }
            }
        }
    }
}

#[test]
fn unrestricted_closed_shell_limit_preserves_the_magnetic_fourth_tensor() {
    let calculator = calculator();
    let restricted = options();
    let mut state = calculator
        .generate_scf_state(&water(), restricted.clone())
        .unwrap();
    let a =
        hypermagnetizability(&mut state, &restricted, MagneticModel::LondonPhasePlusTmag).unwrap();
    let mut unrestricted = restricted.clone();
    unrestricted.force_unrestricted = true;
    let mut state = calculator
        .generate_scf_state(&water(), unrestricted.clone())
        .unwrap();
    let b = hypermagnetizability(
        &mut state,
        &unrestricted,
        MagneticModel::LondonPhasePlusTmag,
    )
    .unwrap();
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                for l in 0..3 {
                    let error = (a.tensor[i][j][k][l] - b.tensor[i][j][k][l]).abs()
                        / a.max_abs.max(b.max_abs);
                    assert!(error < 1e-7, "restricted limit {i}{j}{k}{l}: {error:e}");
                }
            }
        }
    }
}

#[test]
fn doublet_magnetic_fourth_matches_a_coupled_finite_field_scf() {
    let calculator = calculator();
    let o = options();
    let radical = Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.10, -0.20, 0.05],
            },
            Atom {
                atomic_number: 1,
                position: [2.01, 0.11, 0.17],
            },
            Atom {
                atomic_number: 1,
                position: [-1.01, 1.77, -0.19],
            },
            Atom {
                atomic_number: 1,
                position: [-0.93, -1.75, 0.12],
            },
        ],
        0,
        2,
    )
    .unwrap();
    let mut state = calculator.generate_scf_state(&radical, o.clone()).unwrap();
    let analytic =
        hypermagnetizability(&mut state, &o, MagneticModel::LondonPhasePlusTmag).unwrap();
    assert!(analytic.converged);
    assert!(analytic.max_abs > 1e-12);
    assert!(matches!(
        analytic.reference,
        gxtb_rs::magnetic::MagnetizabilityReference::Unrestricted {
            alpha_electrons: 4,
            beta_electrons: 3
        }
    ));
    let chi = magnetizability(
        &state,
        &o,
        MagneticModel::LondonPhasePlusTmag,
        ExchangeAntisym::TracePairing,
    )
    .unwrap();
    let chi_scale = chi
        .chi
        .iter()
        .flatten()
        .fold(0.0_f64, |a, b| a.max(b.abs()));
    for a in 0..3 {
        for b in 0..3 {
            assert!((chi.chi[a][b] - analytic.magnetizability[a][b]).abs() / chi_scale < 1e-6);
        }
    }
    let mut field = MagneticFieldOptions::default();
    field.include_zero_field_reference = false;
    field.include_spin_zeeman = false;
    field.scf.energy_tolerance = 1e-13;
    field.scf.residual_tolerance = 1e-12;
    field.scf.max_cycles = 500;
    let energy = |b: [f64; 3]| {
        let run = magnetic_field_scf(&state, &o, b, &field).unwrap();
        assert!(run.converged);
        run.breakdown.total
    };
    let zero = energy([0.0; 3]);
    for vector in [[1.0, 0.0, 0.0], [0.5, 0.75, -1.0]] {
        let fourth = |h: f64| {
            let e = |t: f64| energy(vector.map(|x| x * t)) - zero;
            -(e(2.0 * h) - 4.0 * e(h) - 4.0 * e(-h) + e(-2.0 * h)) / h.powi(4)
        };
        let a = fourth(4.0);
        let b = fourth(2.0);
        let c = fourth(1.0);
        let ratio = (a - b) / (b - c);
        let richardson = (16.0 * (4.0 * c - b) / 3.0 - (4.0 * b - a) / 3.0) / 15.0;
        let expected = fourth_directional(&analytic.tensor, vector);
        eprintln!(
            "doublet quartic {vector:?}: analytic {expected:e}, oracle {richardson:e}, ratio {ratio:e}, relative {:e}",
            relative(expected, richardson)
        );
        assert!(
            relative(expected, richardson) < 1e-5,
            "doublet quartic oracle"
        );
        assert!(
            (3.5..4.5).contains(&ratio),
            "unresolved doublet Richardson oracle: {ratio:e}"
        );
    }
}

#[test]
fn magnetic_fourth_refuses_inapplicable_references_and_controls() {
    use gxtb_rs::GxtbError;
    use gxtb_rs::magnetic::hypermagnetizability_with_config;
    use gxtb_rs::response::solver_config::ResponseSolverConfig;
    let calculator = calculator();
    let o = options();
    let mut state = calculator.generate_scf_state(&water(), o.clone()).unwrap();
    let model = MagneticModel::LondonPhasePlusTmag;
    let mut field = o.clone();
    field.magnetic_field = Some(gxtb_rs::magnetic::MagneticFieldRequest::new([
        0.0, 0.0, 0.1,
    ]));
    assert!(
        matches!(hypermagnetizability(&mut state,&field,model),Err(GxtbError::InvalidInput(message)) if message.contains("zero-magnetic-field"))
    );
    state.electronic_state.electronic_kt = Some(1e-3);
    assert!(
        matches!(hypermagnetizability(&mut state,&o,model),Err(GxtbError::NotImplemented {stage,..}) if stage.starts_with("metallic DFPT"))
    );
    state.electronic_state.electronic_kt = None;
    state.scf.converged = false;
    assert!(
        matches!(hypermagnetizability(&mut state,&o,model),Err(GxtbError::InvalidInput(message)) if message.contains("converged SCF"))
    );
    state.scf.converged = true;
    let mut nonvariational = o.clone();
    nonvariational.include_first_order_onsite_charge = true;
    nonvariational.include_first_order_onsite_switch_derivative = false;
    assert!(
        matches!(hypermagnetizability(&mut state,&nonvariational,model),Err(GxtbError::InvalidInput(message)) if message.contains("variational"))
    );
    let mut config = ResponseSolverConfig::default();
    config.max_iterations = 0;
    assert!(matches!(
        hypermagnetizability_with_config(&mut state, &o, model, &config),
        Err(GxtbError::InvalidInput(_))
    ));
    let periodic = water().with_cell(
        gxtb_rs::periodic::Lattice::new([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]])
            .unwrap(),
    );
    let mut state = calculator.generate_scf_state(&periodic, o.clone()).unwrap();
    let cell = hypermagnetizability(&mut state, &o, model).unwrap();
    let direct = gxtb_rs::magnetic::periodic::periodic_hypermagnetizability(
        &state,
        &gxtb_rs::magnetic::periodic::UniformFieldOptions::default(),
    )
    .unwrap();
    assert!(cell.converged && cell.max_abs > 0.0);
    assert_eq!((cell.tensor, cell.magnetizability), (direct.tensor, direct.chi));
}
