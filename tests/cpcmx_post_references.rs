// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Post-SCF CPCM-X on references without a second-order charge response of
//! their own: spinors, restricted open shells, MRSF states and magnetic
//! fields. Their restoring part is the slope of the self-consistent model in
//! the strength of the free energy.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::hessian::analytic_hessian;
use gxtb_rs::integrals::{GeneratedScfOptions, RoksDriver, restricted_open_shell_gradient};
use gxtb_rs::magnetic::MagneticFieldRequest;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::apt::analytic_apt;
use gxtb_rs::response::dynamic_polarizability::{
    DynamicPolarizabilityOptions, dynamic_polarizability,
};
use gxtb_rs::response::mrsf::gradient::{MrsfGradientRequest, mrsf_gradient};
use gxtb_rs::response::mrsf::hessian::{mrsf_hessian, restricted_open_shell_hessian};
use gxtb_rs::response::polarizability::static_polarizability;
use gxtb_rs::response::spinor_polarizability::spin_orbit_dynamic_polarizability;
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::solvation::cpcmx::CpcmxMode;
use gxtb_rs::spin::generalized_ks::molecular_gks_hessian;
use gxtb_rs::spin::{SpinOrbitScfOptions, ZetaModel};

const PARAMETERS: &str = "data/parameters";
const FIELD: [f64; 3] = [0.6, -0.5, 0.7];
const PATTERN: [[f64; 3]; 3] = [[0.3, -0.2, 0.5], [0.1, 0.4, -0.3], [-0.6, 0.2, 0.1]];

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).unwrap())
}

fn molecule(central: u8, multiplicity: usize, step: f64) -> Molecule {
    let atoms = [central, 1, 1]
        .into_iter()
        .zip([
            [0.03, 0.07, -0.143],
            [0.08, 1.489, 1.136],
            [-0.04, -1.43, 1.10],
        ])
        .zip(PATTERN)
        .map(|((atomic_number, position), shift)| Atom {
            atomic_number,
            position: std::array::from_fn(|axis| position[axis] + step * shift[axis]),
        })
        .collect();
    Molecule::with_charge_and_multiplicity(atoms, 0, multiplicity as _).unwrap()
}

/// Post-SCF CPCM-X, or its conductor alone.
fn options(restoring: bool) -> GeneratedScfOptions {
    let request = if restoring {
        SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", CpcmxMode::PostScf)
    } else {
        SolvationRequest::cpcm_from_dielectric(PARAMETERS, 1.0e30)
    };
    let mut options = GeneratedScfOptions {
        solvation: Some(request.unwrap()),
        include_derivative_buffers: true,
        ..GeneratedScfOptions::default()
    };
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

fn largest<'a>(values: impl IntoIterator<Item = &'a f64>) -> f64 {
    values.into_iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn difference<'a>(
    left: impl IntoIterator<Item = &'a f64>,
    right: impl IntoIterator<Item = &'a f64>,
) -> f64 {
    left.into_iter().zip(right).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

/// Central differences extrapolated twice, with the change of the last
/// extrapolation.
fn slope(largest: f64, f: impl Fn(f64) -> Vec<f64>) -> (Vec<f64>, f64) {
    let [a, b, c] = [1.0, 0.5, 0.25].map(|factor| {
        let h = largest * factor;
        f(h).iter().zip(f(-h)).map(|(p, m)| (p - m) / (2.0 * h)).collect::<Vec<f64>>()
    });
    let refine = |weight: f64, coarse: &[f64], fine: &[f64]| -> Vec<f64> {
        coarse.iter().zip(fine).map(|(c, f)| (weight * f - c) / (weight - 1.0)).collect()
    };
    let (ab, bc) = (refine(4.0, &a, &b), refine(4.0, &b, &c));
    let result = refine(16.0, &ab, &bc);
    let spread = difference(&result, &bc);
    (result, spread)
}

/// Without spin–orbit coupling the spinor solution is the collinear one, whose
/// post-SCF derivatives have closed forms.
#[test]
fn spinor_hessian_matches_the_collinear_one() {
    let calculator = calculator();
    let system = molecule(7, 2, 0.0);
    let spinor = molecular_gks_hessian(&calculator, &system, options(true), None).unwrap();
    let conductor = molecular_gks_hessian(&calculator, &system, options(false), None).unwrap();
    let collinear = analytic_hessian(&calculator, &system, &options(true)).unwrap();
    let restoring = difference(spinor.matrix.data(), conductor.matrix.data());
    let error = difference(spinor.matrix.data(), collinear.data());

    let electric = spinor.electric.unwrap();
    let mut state = calculator.generate_scf_state(&system, options(true)).unwrap();
    let alpha =
        gxtb_rs::response::polarizability::static_polarizability_with_config(
            &mut state,
            &options(true),
            &ResponseSolverConfig::default(),
        )
        .unwrap();
    let apt = analytic_apt(&calculator, &system, &options(true)).unwrap();
    let alpha_error =
        difference(electric.polarizability.iter().flatten(), alpha.tensor.iter().flatten());
    let apt_error = difference(electric.polar_tensor.iter().flatten(), apt.iter().flatten());
    // The slope repeats the moment that the gradient route gives in closed form.
    let dipole_error = difference(&electric.dipole, &spinor.reference.dipole.unwrap());
    eprintln!(
        "spinor Hessian: error {error:.3e}, restoring {restoring:.3e}; alpha {alpha_error:.3e}, \
         polar tensor {apt_error:.3e}, dipole {dipole_error:.3e}"
    );
    assert!(restoring > 1.0e-3);
    assert!(error < 1.0e-6);
    assert!(alpha_error < 1.0e-4 && apt_error < 1.0e-6 && dipole_error < 1.0e-7);
}

fn along(matrix: &gxtb_rs::matrix::Matrix) -> Vec<f64> {
    (0..9)
        .map(|a| PATTERN.iter().flatten().enumerate().map(|(b, v)| matrix[(a, b)] * v).sum())
        .collect()
}

fn against_the_displaced_gradient(
    label: &str,
    total: &[f64],
    conductor: &[f64],
    gradient: impl Fn(f64) -> Vec<[f64; 3]>,
) {
    let restoring = difference(total, conductor);
    let reference = slope(1.0e-3, |step| gradient(step).into_iter().flatten().collect());
    let error = difference(total, &reference.0);
    eprintln!("{label}: error {error:.3e}, spread {:.3e}, restoring {restoring:.3e}", reference.1);
    assert!(restoring > 1.0e-3);
    assert!(error < 1.0e-6 + 3.0 * reference.1);
}

#[test]
fn restricted_open_shell_hessian_follows_the_gradient() {
    let calculator = calculator();
    let hessian = |restoring: bool| {
        restricted_open_shell_hessian(
            &calculator,
            &molecule(7, 2, 0.0),
            &options(restoring),
            1.0e-10,
        )
        .unwrap()
    };
    let total = hessian(true);
    let gradient = |step: f64| {
        restricted_open_shell_gradient(
            &calculator,
            &molecule(7, 2, step),
            &options(true),
            1.0e-10,
            RoksDriver::Both,
        )
        .unwrap()
        .1
    };
    against_the_displaced_gradient(
        "ROKS Hessian",
        &along(&total.matrix),
        &along(&hessian(false).matrix),
        |step| gradient(step).gradient,
    );
    let electric = total.electric.unwrap();
    let dipole = difference(&electric.dipole, &gradient(0.0).dipole.unwrap());
    let tensor: Vec<f64> = (0..3)
        .map(|gamma| {
            let column = electric.polar_tensor.iter().map(|row| row[gamma]);
            PATTERN.iter().flatten().zip(column).map(|(step, value)| step * value).sum()
        })
        .collect();
    let reference = slope(4.0e-3, |step| gradient(step).dipole.unwrap().to_vec());
    let error = difference(&tensor, &reference.0);
    eprintln!("ROKS polar tensor: error {error:.3e}; dipole {dipole:.3e}");
    assert!(dipole < 1.0e-7 && error < 1.0e-6 + 3.0 * reference.1);
}

#[test]
fn mrsf_hessian_follows_the_gradient() {
    let calculator = calculator();
    let request = MrsfGradientRequest::default();
    let hessian = |restoring: bool| {
        mrsf_hessian(&calculator, &molecule(8, 1, 0.0), &options(restoring), &request)
            .unwrap()
            .matrix
    };
    against_the_displaced_gradient(
        "MRSF Hessian",
        &along(&hessian(true)),
        &along(&hessian(false)),
        |step| {
            mrsf_gradient(&calculator, &molecule(8, 1, step), &options(true), &request)
                .unwrap()
                .gradient
        },
    );
}

/// In a magnetic field the energy is the free energy on the magnetic density,
/// and the gradient, the moment and the polarizability its derivatives.
fn in_a_magnetic_field(label: &str, central: u8, multiplicity: usize) {
    let calculator = calculator();
    let prepare = |restoring: bool, step: f64| {
        let mut request = MagneticFieldRequest::new([0.03, -0.02, 0.04]);
        request.options.scf.energy_tolerance = 1.0e-12;
        request.options.scf.residual_tolerance = 1.0e-10;
        let mut options = options(restoring);
        options.magnetic_field = Some(request);
        options.electric_field = (step != 0.0).then(|| FIELD.map(|value| step * value));
        options
    };
    let point = |restoring: bool, displacement: f64, field: f64| {
        calculator
            .calculate_with_generated_state(
                &molecule(central, multiplicity, displacement),
                prepare(restoring, field),
            )
            .unwrap()
            .0
    };
    let total = point(true, 0.0, 0.0);
    let conductor = point(false, 0.0, 0.0);
    let free = total.energy.total() - conductor.energy.total();
    let restoring = difference(total.gradient.iter().flatten(), conductor.gradient.iter().flatten());
    let displaced = slope(4.0e-3, |step| vec![point(true, step, 0.0).energy.total()]);
    let forces: f64 =
        total.gradient.iter().flatten().zip(PATTERN.iter().flatten()).map(|(g, v)| g * v).sum();
    let gradient_error = (forces - displaced.0[0]).abs();
    let biased = slope(2.0e-3, |step| {
        let result = point(true, 0.0, step);
        let mut values = result.dipole.unwrap().to_vec();
        values.push(-result.energy.total());
        values
    });
    let moment: f64 = total.dipole.unwrap().iter().zip(FIELD).map(|(mu, f)| mu * f).sum();
    let moment_error = (moment - biased.0[3]).abs();
    let alpha =
        static_polarizability(&calculator, &molecule(central, multiplicity, 0.0), &prepare(true, 0.0))
            .unwrap()
            .tensor
            .map(|row| row.iter().zip(FIELD).map(|(a, f)| a * f).sum::<f64>());
    let alpha_error = difference(&alpha, &biased.0[..3]);
    eprintln!(
        "{label} in B: free energy {free:.6e}, gradient {gradient_error:.3e} (restoring \
         {restoring:.3e}), moment {moment_error:.3e}, alpha {alpha_error:.3e}, spreads {:.3e} {:.3e}",
        displaced.1, biased.1
    );
    assert!(free.abs() > 1.0e-3 && restoring > 1.0e-3);
    assert!(gradient_error < 1.0e-6 + 3.0 * displaced.1);
    assert!(moment_error < 1.0e-6 + 3.0 * biased.1);
    assert!(alpha_error < 1.0e-4 + 3.0 * biased.1);
}

#[test]
fn closed_shell_in_a_magnetic_field() {
    in_a_magnetic_field("water", 8, 1);
}

#[test]
fn doublet_in_a_magnetic_field() {
    in_a_magnetic_field("NH2", 7, 2);
}

/// The excited-state surface is the post-SCF energy of the reference plus the
/// excitation energy on the conductor density.
fn excited_surface_gradient(central: u8, multiplicity: usize) {
    use gxtb_rs::response::{TdOptions, gradient::excited_state_gradient};
    let calculator = calculator();
    let td = TdOptions { n_states: 2, tolerance: 1.0e-9, ..TdOptions::default() };
    let surface = |step: f64| {
        let molecule = molecule(central, multiplicity, step);
        excited_state_gradient(&calculator, &molecule, &options(true), &td, 0).unwrap().1
    };
    let here = surface(0.0);
    let run = |restoring| {
        calculator
            .calculate_with_generated_state(&molecule(central, multiplicity, 0.0), options(restoring))
            .unwrap()
            .0
    };
    let (ground, conductor) = (run(true), run(false));
    assert!((here.ground_energy - ground.energy.total()).abs() < 1.0e-9);
    assert!((ground.energy.total() - conductor.energy.total()).abs() > 1.0e-3);
    let analytic: f64 =
        here.total_gradient.iter().flatten().zip(PATTERN.iter().flatten()).map(|(g, v)| g * v).sum();
    let (numeric, spread) = slope(2.0e-3, |step| vec![surface(step).total_energy]);
    let error = (analytic - numeric[0]).abs();
    eprintln!("excited surface Z = {central}: error {error:.2e}, spread {spread:.2e}");
    assert!(error < 5.0e-7 + 3.0 * spread);
}

#[test]
fn a_singlet_surface_differentiates_the_total_energy() {
    excited_surface_gradient(8, 1);
}

#[test]
fn an_open_shell_surface_differentiates_the_total_energy() {
    excited_surface_gradient(7, 2);
}

/// At vanishing field the magnetic route must return the field-free energy,
/// whose restoring part is evaluated on the conductor density directly.
#[test]
fn the_weak_field_limit_is_the_field_free_model() {
    let calculator = calculator();
    let mut weak = options(true);
    let mut request = MagneticFieldRequest::new([0.0, 0.0, 1.0e-6]);
    request.options.scf.energy_tolerance = 1.0e-12;
    request.options.scf.residual_tolerance = 1.0e-10;
    weak.magnetic_field = Some(request);
    let run = |options: GeneratedScfOptions| {
        calculator.calculate_with_generated_state(&molecule(8, 1, 0.0), options).unwrap().0
    };
    let (weak, plain) = (run(weak), run(options(true)));
    let energy = (weak.energy.total() - plain.energy.total()).abs();
    let gradient = difference(weak.gradient.iter().flatten(), plain.gradient.iter().flatten());
    let dipole = difference(&weak.dipole.unwrap(), &plain.dipole.unwrap());
    eprintln!("weak field: energy {energy:.3e}, gradient {gradient:.3e}, dipole {dipole:.3e}");
    assert!(energy < 1.0e-8 && gradient < 1.0e-6 && dipole < 1.0e-6);
}

/// Without spin–orbit coupling the spinor tensor is the collinear one, whose
/// restoring part has a closed quasi-energy form.
#[test]
fn spinor_polarizability_matches_the_collinear_one() {
    let calculator = calculator();
    let system = molecule(7, 2, 0.0);
    let omegas = [0.0, 0.02];
    let config = ResponseSolverConfig::default();
    let spinor = |restoring: bool| {
        let options = options(restoring);
        let mut state = calculator.generate_scf_state(&system, options.clone()).unwrap();
        spin_orbit_dynamic_polarizability(
            &mut state,
            &options,
            &ZetaModel::Supplied {
                values: (1..=3).flat_map(|l| [((1, l), 0.0), ((7, l), 0.0)]).collect(),
                provenance: "zero coupling".into(),
            },
            &omegas,
            &DynamicPolarizabilityOptions::default(),
            &config,
            &SpinOrbitScfOptions::default(),
        )
        .unwrap()
        .1
    };
    let (total, conductor) = (spinor(true), spinor(false));
    let mut state = calculator.generate_scf_state(&system, options(true)).unwrap();
    let collinear = dynamic_polarizability(&mut state, &options(true), &config, &omegas).unwrap();
    for ((total, conductor), collinear) in total.at.iter().zip(&conductor.at).zip(&collinear) {
        let restoring =
            difference(total.real.iter().flatten(), conductor.real.iter().flatten());
        let error = difference(total.real.iter().flatten(), collinear.tensor.iter().flatten());
        let imaginary = largest(total.imaginary.iter().flatten());
        eprintln!(
            "spinor alpha({}): error {error:.3e}, restoring {restoring:.3e}, imaginary {imaginary:.3e}",
            total.omega
        );
        assert!(restoring > 1.0e-3 && error < 1.0e-4 && imaginary < 1.0e-6);
    }
}
