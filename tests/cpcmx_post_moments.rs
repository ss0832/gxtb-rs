// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The dipole moment and the polar tensor of post-SCF CPCM-X against the
//! field slope of the total energy and the displaced dipole.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::{GeneratedScfOptions, RoksDriver, restricted_open_shell_gradient};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::apt::analytic_apt;
use gxtb_rs::response::polarizability::static_polarizability;
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::solvation::cpcmx::CpcmxMode;
use gxtb_rs::spin::generalized_ks::molecular_gks;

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

/// Post-SCF CPCM-X, or its conductor alone, in the field `step · FIELD`.
fn options(restoring: bool, step: f64) -> GeneratedScfOptions {
    let request = if restoring {
        SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", CpcmxMode::PostScf)
    } else {
        SolvationRequest::cpcm_from_dielectric(PARAMETERS, 1.0e30)
    };
    let mut options = GeneratedScfOptions {
        solvation: Some(request.unwrap()),
        electric_field: (step != 0.0).then(|| FIELD.map(|value| step * value)),
        ..GeneratedScfOptions::default()
    };
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

/// Central differences extrapolated twice, with the change of the last
/// extrapolation. The restoring free energy varies on a short scale in the
/// charges and needs small steps.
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
    let spread = result.iter().zip(&bc).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    (result, spread)
}

fn along_field(dipole: Option<[f64; 3]>) -> f64 {
    dipole.unwrap().iter().zip(FIELD).map(|(mu, f)| mu * f).sum()
}

/// `restoring` is the part of the moment that the free energy adds: it must
/// be far above the tolerance for the comparison to test it.
fn compare(label: &str, analytic: f64, restoring: f64, reference: (Vec<f64>, f64)) {
    let (error, spread) = ((analytic - reference.0[0]).abs(), reference.1);
    eprintln!("{label}: error {error:.3e}, spread {spread:.3e}, restoring {restoring:.3e}");
    assert!(spread < 1.0e-6, "{label}: the reference did not settle");
    assert!(restoring.abs() > 1.0e-3, "{label}: the restoring part is not tested");
    assert!(error < 2.0e-7, "{label}");
}

fn collinear_dipole(label: &str, central: u8, multiplicity: usize, kelvin: f64) {
    let calculator = calculator();
    let system = molecule(central, multiplicity, 0.0);
    let point = |restoring: bool, step: f64, gradient: bool| {
        let mut options = options(restoring, step);
        options.include_derivative_buffers = gradient;
        if kelvin > 0.0 {
            options.scf.electronic_kt = Some(kelvin * gxtb_rs::scf::KT_PER_KELVIN);
        }
        calculator.calculate_with_generated_state(&system, options).unwrap().0
    };
    let total = along_field(point(true, 0.0, true).dipole);
    let restoring = total - along_field(point(false, 0.0, false).dipole);
    // An energy alone reports the same moment.
    assert!((along_field(point(true, 0.0, false).dipole) - total).abs() < 1.0e-8);
    let reference = slope(2.0e-3, |step| vec![-point(true, step, false).energy.free_energy()]);
    compare(label, total, restoring, reference);
}

#[test]
fn dipole_of_a_closed_shell() {
    collinear_dipole("closed shell", 8, 1, 0.0);
}

#[test]
fn dipole_of_a_doublet() {
    collinear_dipole("doublet", 7, 2, 0.0);
}

#[test]
fn dipole_of_a_thermal_ensemble() {
    collinear_dipole("15000 K", 8, 1, 15000.0);
}

#[test]
fn dipole_of_a_restricted_open_shell() {
    let calculator = calculator();
    let system = molecule(7, 2, 0.0);
    let point = |restoring: bool, step: f64| {
        let mut options = options(restoring, step);
        options.include_derivative_buffers = true;
        restricted_open_shell_gradient(&calculator, &system, &options, 1.0e-10, RoksDriver::Both)
            .unwrap()
            .1
    };
    let total = along_field(point(true, 0.0).dipole);
    let restoring = total - along_field(point(false, 0.0).dipole);
    let reference = slope(2.0e-3, |step| vec![-point(true, step).energy_total]);
    compare("ROKS", total, restoring, reference);
}

#[test]
fn dipole_of_a_spinor_reference() {
    let calculator = calculator();
    let system = molecule(7, 2, 0.0);
    let point = |restoring: bool, step: f64, gradient: bool| {
        molecular_gks(&calculator, &system, options(restoring, step), None, gradient).unwrap()
    };
    let total = along_field(point(true, 0.0, true).dipole);
    let restoring = total - along_field(point(false, 0.0, true).dipole);
    let reference = slope(2.0e-3, |step| {
        let energy = point(true, step, false).energy;
        vec![-(energy.components.total() + energy.spin_orbit)]
    });
    compare("spinor GKS", total, restoring, reference);
}

/// The energy of the iterated q-vSZP model is not stationary in the basis
/// charges and its dipole is the moment of the density. The restoring part
/// is the field slope of the free energy, and the polarizability the field
/// slope of the reported moment.
#[test]
fn moments_on_the_iterated_basis() {
    let calculator = calculator();
    let system = molecule(8, 1, 0.0);
    let point = |restoring: bool, step: f64| {
        let mut options = options(restoring, step);
        options.include_derivative_buffers = false;
        options.iterate_qvszp_basis_charges = true;
        options.scc_charge_tolerance = 1.0e-11;
        options
    };
    let run = |restoring: bool, step: f64| {
        calculator.calculate_with_generated_state(&system, point(restoring, step)).unwrap().0
    };
    let restoring =
        along_field(run(true, 0.0).dipole) - along_field(run(false, 0.0).dipole);
    let reference = slope(2.0e-3, |step| {
        vec![run(false, step).energy.total() - run(true, step).energy.total()]
    });
    compare("iterated basis", restoring, restoring, reference);

    let alpha = |restoring: bool| {
        let tensor =
            static_polarizability(&calculator, &system, &point(restoring, 0.0)).unwrap().tensor;
        (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .map(|(i, j)| FIELD[i] * tensor[i][j] * FIELD[j])
            .sum::<f64>()
    };
    let total = alpha(true);
    let extra = total - alpha(false);
    let reference = slope(1.0e-3, |step| vec![along_field(run(true, step).dipole)]);
    let error = (total - reference.0[0]).abs();
    eprintln!("iterated basis alpha: error {error:.3e}, spread {:.3e}, restoring {extra:.3e}", reference.1);
    assert!(extra.abs() > 1.0e-2);
    assert!(error < 1.0e-5 + 3.0 * reference.1);
}

fn polar_tensor(label: &str, central: u8, multiplicity: usize, kelvin: f64) {
    let calculator = calculator();
    let prepare = |restoring: bool| {
        let mut options = options(restoring, 0.0);
        if kelvin > 0.0 {
            options.scf.electronic_kt = Some(kelvin * gxtb_rs::scf::KT_PER_KELVIN);
        }
        options
    };
    let along = |restoring: bool| -> [f64; 3] {
        let system = molecule(central, multiplicity, 0.0);
        let tensor = analytic_apt(&calculator, &system, &prepare(restoring)).unwrap();
        // Zero charge: the translations carry no moment.
        for gamma in 0..3 {
            for axis in 0..3 {
                let sum: f64 = (0..3).map(|atom| tensor[3 * atom + axis][gamma]).sum();
                assert!(sum.abs() < 1.0e-7, "{label}: translation sum {sum:.3e}");
            }
        }
        std::array::from_fn(|gamma| {
            PATTERN.iter().flatten().zip(&tensor).map(|(step, row)| step * row[gamma]).sum()
        })
    };
    let (total, conductor) = (along(true), along(false));
    let restoring = total.iter().zip(conductor).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    let reference = slope(4.0e-3, |step| {
        let mut options = prepare(true);
        options.include_derivative_buffers = false;
        let system = molecule(central, multiplicity, step);
        calculator
            .calculate_with_generated_state(&system, options)
            .unwrap()
            .0
            .dipole
            .unwrap()
            .to_vec()
    });
    let error = total.iter().zip(&reference.0).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("{label}: error {error:.3e}, spread {:.3e}, restoring {restoring:.3e}", reference.1);
    assert!(restoring > 1.0e-3);
    assert!(error < 1.0e-6 + 3.0 * reference.1);
}

#[test]
fn polar_tensor_of_a_closed_shell() {
    polar_tensor("polar tensor, closed shell", 8, 1, 0.0);
}

#[test]
fn polar_tensor_of_a_doublet() {
    polar_tensor("polar tensor, doublet", 7, 2, 0.0);
}

#[test]
fn polar_tensor_of_a_thermal_ensemble() {
    polar_tensor("polar tensor, 15000 K", 8, 1, 15000.0);
}
