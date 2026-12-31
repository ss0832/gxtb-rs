// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! ROKS and MRSF beyond the gas-phase molecule at zero temperature: fields,
//! solvents, cells, momentum meshes and thermal occupations. Every
//! derivative is compared with central differences of what it differentiates.

use gxtb_rs::integrals::{
    PeriodicRoks, PeriodicRoksRequest, RoksDriver, RoksGradient, periodic_roks,
    restricted_open_shell_gradient,
};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::mrsf::gradient::{MrsfGradientRequest, mrsf_gradient};
use gxtb_rs::response::mrsf::hessian::{mrsf_hessian, restricted_open_shell_hessian};
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const TOLERANCE: f64 = 1.0e-10;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::standard())
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.max_cycles = 1000;
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-10;
    options.include_derivative_buffers = true;
    options
}

fn molecule(elements: &[u8], positions: &[[f64; 3]], charge: i32, multiplicity: u8) -> Molecule {
    let atoms = elements
        .iter()
        .zip(positions)
        .map(|(&atomic_number, &position)| Atom {
            atomic_number,
            position,
        })
        .collect();
    Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity).unwrap()
}

/// Triplet methylene with one hydrogen off the mirror plane.
fn methylene() -> Molecule {
    molecule(
        &[6, 1, 1],
        &[[0.0; 3], [0.0, 1.881, 0.780], [0.0945, -1.881, 0.780]],
        0,
        3,
    )
}

fn water_cation() -> Molecule {
    molecule(
        &[8, 1, 1],
        &[[0.0; 3], [1.42, 0.10, 1.13], [-1.45, 0.04, 1.10]],
        1,
        2,
    )
}

/// `1 + strain` applied to the OH radical and its short-axis cell.
fn hydroxyl_cell(strain: [[f64; 3]; 3]) -> Molecule {
    let map = |v: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|a| v[a] + (0..3).map(|b| strain[a][b] * v[b]).sum::<f64>())
    };
    let cell = [[5.1, 0.0, 0.0], [0.4, 8.2, 0.0], [-0.3, 0.5, 8.4]].map(map);
    molecule(&[8, 1], &[[0.0; 3], [0.3, 0.5, 1.75]].map(map), 0, 2)
        .with_cell(Lattice::new(cell).unwrap())
}

fn displaced(reference: &Molecule, coordinate: usize, step: f64) -> Molecule {
    let mut atoms = reference.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += step;
    let moved = Molecule::with_charge_and_multiplicity(
        atoms,
        reference.total_charge(),
        reference.spin_multiplicity(),
    )
    .unwrap();
    match reference.cell() {
        Some(cell) => moved.with_cell(cell.clone()),
        None => moved,
    }
}

/// Fourth-order central difference of a vector function.
fn slope(mut f: impl FnMut(f64) -> Vec<f64>, step: f64) -> Vec<f64> {
    let [p1, m1, p2, m2] = [step, -step, 0.5 * step, -0.5 * step].map(&mut f);
    (0..p1.len())
        .map(|i| {
            let coarse = (p1[i] - m1[i]) / (2.0 * step);
            let fine = (p2[i] - m2[i]) / step;
            (4.0 * fine - coarse) / 3.0
        })
        .collect()
}

fn assert_close(label: &str, analytic: &[f64], reference: &[f64], tolerance: f64) {
    let error = analytic
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!("{label}: largest difference {error:.2e}");
    assert!(
        analytic.len() == reference.len() && error < tolerance,
        "{label}: {error:e} exceeds {tolerance:e}"
    );
}

fn solvent(mode: Option<&str>) -> Option<SolvationRequest> {
    Some(SolvationRequest::cpcmx_from_spec("data/parameters", "water", mode).unwrap())
}

fn roks(molecule: &Molecule, options: &GeneratedScfOptions) -> RoksGradient {
    restricted_open_shell_gradient(
        &calculator(),
        molecule,
        options,
        TOLERANCE,
        RoksDriver::Both,
    )
    .unwrap()
    .1
}

/// The gradient against the energy, and one Hessian column against the
/// gradient. A solvated surface is smooth only between the switching points of
/// its cavity, so it takes the short step.
fn check_roks(label: &str, options: &GeneratedScfOptions, step: f64, hessian: bool) {
    let reference = methylene();
    let analytic = roks(&reference, options);
    let energy = slope(
        |h| vec![roks(&displaced(&reference, 4, h), options).energy_total],
        step,
    );
    assert_close(
        &format!("{label} gradient"),
        &[analytic.gradient[1][1]],
        &energy,
        3.0e-8,
    );
    if !hessian {
        return;
    }
    let result =
        restricted_open_shell_hessian(&calculator(), &reference, options, TOLERANCE).unwrap();
    assert!(result.asymmetry < 1.0e-7);
    let column = slope(
        |h| {
            roks(&displaced(&reference, 4, h), options)
                .gradient
                .concat()
        },
        step,
    );
    let analytic: Vec<f64> = (0..9).map(|a| result.matrix[(a, 4)]).collect();
    assert_close(&format!("{label} Hessian"), &analytic, &column, 3.0e-7);
}

#[test]
fn roks_derivatives_in_an_electric_field() {
    let mut settings = options();
    settings.electric_field = Some([0.004, -0.003, 0.006]);
    check_roks("field", &settings, 4.0e-3, true);
}

#[test]
fn roks_derivatives_in_alpb_water() {
    let mut settings = options();
    settings.solvation =
        Some(SolvationRequest::from_solvent_name("data/parameters", "water").unwrap());
    check_roks("ALPB", &settings, 5.0e-4, true);
}

#[test]
fn roks_derivatives_in_cpcmx_water() {
    let mut settings = options();
    settings.solvation = solvent(None);
    check_roks("CPCM-X", &settings, 5.0e-4, true);
}

#[test]
fn roks_derivatives_with_the_post_scf_solvent() {
    let mut settings = options();
    settings.solvation = solvent(Some("post-scf"));
    check_roks("post-SCF CPCM-X", &settings, 5.0e-4, true);
}

#[test]
fn thermal_roks_derivatives() {
    let mut settings = options();
    settings.scf.electronic_kt = Some(0.02);
    check_roks("thermal", &settings, 4.0e-3, true);
}

#[test]
fn roks_electric_response() {
    let reference = water_cation();
    for field in [None, Some([0.004, -0.003, 0.006])] {
        let mut settings = options();
        settings.electric_field = field;
        let response =
            restricted_open_shell_hessian(&calculator(), &reference, &settings, TOLERANCE)
                .unwrap()
                .electric
                .unwrap();
        for axis in 0..3 {
            let at = |h: f64| {
                let mut biased = settings.clone();
                let mut value = field.unwrap_or([0.0; 3]);
                value[axis] += h;
                biased.electric_field = Some(value);
                roks(&reference, &biased)
            };
            let energy = slope(|h| vec![-at(h).energy_total], 4.0e-3);
            assert_close("dipole", &[response.dipole[axis]], &energy, 5.0e-8);
            let dipole = slope(|h| at(h).dipole.unwrap().to_vec(), 4.0e-3);
            assert_close(
                "polarizability",
                &response.polarizability[axis],
                &dipole,
                2.0e-6,
            );
            let force = slope(
                |h| at(h).gradient.concat().iter().map(|g| -g).collect(),
                4.0e-3,
            );
            let analytic: Vec<f64> = response.polar_tensor.iter().map(|row| row[axis]).collect();
            assert_close("polar tensor", &analytic, &force, 1.0e-6);
        }
    }
}

/// The dispersion sums end at sharp radii, which a strain moves images across,
/// so the mesh checks leave dispersion out. Its stress and gradient are those
/// of the unrestricted reference.
fn mesh(molecule: &Molecule, kt: f64, request: PeriodicRoksRequest) -> PeriodicRoks {
    let mut settings = options();
    settings.include_d4 = false;
    settings.kpoint_grid = Some([2, 1, 1]);
    settings.scf.electronic_kt = Some(kt);
    periodic_roks(&calculator(), molecule, &settings, TOLERANCE, request).unwrap()
}

fn check_mesh(kt: f64) {
    let still = [[0.0; 3]; 3];
    let reference = hydroxyl_cell(still);
    let result = mesh(
        &reference,
        kt,
        PeriodicRoksRequest {
            gradient: true,
            stress: true,
            hessian: false,
        },
    );
    assert_eq!(result.replicas, 2);
    assert!(result.supercell.converged);
    assert!(result.translation_residual < 1.0e-10);
    assert!(kt == 0.0 || result.supercell.entropy_term < 0.0);
    let energy = |m: &Molecule| vec![mesh(m, kt, PeriodicRoksRequest::default()).energy_total];
    let difference = slope(|h| energy(&displaced(&reference, 4, h)), 8.0e-3);
    assert_close(
        "mesh gradient",
        &[result.gradient.unwrap()[1][1]],
        &difference,
        2.0e-8,
    );
    let stress = result.stress.unwrap();
    let volume = reference.cell().unwrap().volume();
    let difference = slope(
        |h| {
            let mut strain = still;
            strain[1][2] = 0.5 * h;
            strain[2][1] = 0.5 * h;
            energy(&hydroxyl_cell(strain))
        },
        4.0e-3,
    );
    assert_close(
        "mesh stress",
        &[0.5 * (stress[1][2] + stress[2][1]) * volume],
        &difference,
        1.0e-7,
    );
}

#[test]
fn momentum_mesh_roks_with_integer_occupations() {
    check_mesh(0.0);
}

#[test]
fn momentum_mesh_roks_with_thermal_occupations() {
    check_mesh(0.03);
}

#[test]
fn momentum_mesh_roks_hessian_of_periodic_displacements() {
    let reference = molecule(&[2, 1], &[[0.0; 3], [0.2, 0.3, 1.70]], 0, 2)
        .with_cell(Lattice::new([[5.1, 0.0, 0.0], [0.4, 8.2, 0.0], [-0.3, 0.5, 8.4]]).unwrap());
    let result = mesh(
        &reference,
        0.0,
        PeriodicRoksRequest {
            gradient: true,
            stress: false,
            hessian: true,
        },
    );
    assert!(result.hessian_asymmetry.unwrap() < 1.0e-8);
    let hessian = result.hessian.unwrap();
    let request = PeriodicRoksRequest {
        gradient: true,
        ..PeriodicRoksRequest::default()
    };
    let column = slope(
        |h| {
            mesh(&displaced(&reference, 5, h), 0.0, request)
                .gradient
                .unwrap()
                .concat()
        },
        8.0e-3,
    );
    let analytic: Vec<f64> = (0..6).map(|a| hessian[(a, 5)]).collect();
    assert_close("mesh Hessian", &analytic, &column, 1.0e-7);
}

/// The S0 gradient against its energy, and one Hessian column against the
/// gradient.
fn check_mrsf(
    label: &str,
    reference: &Molecule,
    settings: &GeneratedScfOptions,
    step: f64,
    hessian: bool,
) {
    let request = MrsfGradientRequest::default();
    let run = |m: &Molecule| mrsf_gradient(&calculator(), m, settings, &request).unwrap();
    let analytic = run(reference);
    let energy = slope(
        |h| vec![run(&displaced(reference, 4, h)).energy_total],
        step,
    );
    assert_close(
        &format!("MRSF {label} gradient"),
        &[analytic.gradient[1][1]],
        &energy,
        1.0e-7,
    );
    if hessian {
        let result = mrsf_hessian(&calculator(), reference, settings, &request).unwrap();
        let column = slope(|h| run(&displaced(reference, 4, h)).gradient.concat(), step);
        let analytic: Vec<f64> = (0..9).map(|a| result.matrix[(a, 4)]).collect();
        assert_close(&format!("MRSF {label} Hessian"), &analytic, &column, 1.0e-6);
    }
}

#[test]
fn mrsf_derivatives_in_an_electric_field() {
    let mut settings = options();
    settings.electric_field = Some([0.004, -0.003, 0.006]);
    check_mrsf("field", &methylene(), &settings, 4.0e-3, true);
}

#[test]
fn mrsf_derivatives_in_cpcmx_water() {
    let mut settings = options();
    settings.solvation = solvent(None);
    check_mrsf("CPCM-X", &methylene(), &settings, 5.0e-4, false);
}

#[test]
#[ignore = "about three minutes on one core"]
fn mrsf_hessian_in_cpcmx_water() {
    let mut settings = options();
    settings.solvation = solvent(None);
    check_mrsf("CPCM-X", &methylene(), &settings, 5.0e-4, true);
}

#[test]
fn mrsf_gradient_with_the_post_scf_solvent() {
    let mut settings = options();
    settings.solvation = solvent(Some("post-scf"));
    check_mrsf("post-SCF CPCM-X", &methylene(), &settings, 5.0e-4, false);
}

#[test]
fn mrsf_gradient_of_a_cell() {
    let cell = Lattice::new([[8.0, 0.0, 0.0], [0.4, 8.2, 0.0], [-0.3, 0.5, 8.4]]).unwrap();
    check_mrsf(
        "cell",
        &methylene().with_cell(cell),
        &options(),
        4.0e-3,
        false,
    );
}
