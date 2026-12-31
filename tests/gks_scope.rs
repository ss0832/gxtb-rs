// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Convergence, stability, stress, solvation and electric response of the
//! noncollinear spinor reference.

use gxtb_rs::periodic::Lattice;
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::spin::generalized_ks::{
    GksDerivativeOrder, MolecularGksResult, molecular_gks, molecular_gks_hessian,
    molecular_gks_hessian_with_soc, molecular_gks_with_soc, periodic_gks, periodic_gks_with_stress,
};
use gxtb_rs::spin::{SpinRotation, ZetaModel};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::standard())
}

fn tight() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.max_cycles = 1000;
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-10;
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

fn water_cation() -> Molecule {
    molecule(
        &[8, 1, 1],
        &[[0.0; 3], [1.42, 0.10, 1.13], [-1.45, 0.04, 1.10]],
        1,
        2,
    )
}

fn hydroxyl_cell(strain: [[f64; 3]; 3]) -> Molecule {
    let map = |v: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|a| v[a] + (0..3).map(|b| strain[a][b] * v[b]).sum::<f64>())
    };
    let cell = [[5.1, 0.0, 0.0], [0.4, 8.2, 0.0], [-0.3, 0.5, 8.4]].map(map);
    molecule(&[8, 1], &[[0.0; 3], [0.3, 0.5, 1.75]].map(map), 0, 2)
        .with_cell(Lattice::new(cell).unwrap())
}

fn oxygen_soc() -> ZetaModel {
    ZetaModel::Supplied {
        values: (1..=3)
            .flat_map(|l| [((1, l), 0.0), ((8, l), 0.015)])
            .collect(),
        provenance: "test table".into(),
    }
}

fn twisted(atoms: usize) -> Vec<SpinRotation> {
    (0..atoms)
        .map(|i| SpinRotation::about([0.3, 1.0, 0.2], 0.9 * i as f64).unwrap())
        .collect()
}

fn displaced(reference: &Molecule, coordinate: usize, step: f64) -> Molecule {
    let mut atoms = reference.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += step;
    Molecule::with_charge_and_multiplicity(
        atoms,
        reference.total_charge(),
        reference.spin_multiplicity(),
    )
    .unwrap()
}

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

/// Default tolerances, from collinear and from twisted starts. The cycle bound
/// is about twice what each case takes.
#[test]
fn difficult_molecular_spinors_converge() {
    let cases = [
        (
            "NO2",
            molecule(
                &[7, 8, 8],
                &[[0.0; 3], [2.08, 0.0, 0.88], [-2.08, 0.0, 0.88]],
                0,
                2,
            ),
        ),
        (
            "stretched O2",
            molecule(&[8, 8], &[[0.0; 3], [0.0, 0.0, 4.2]], 0, 3),
        ),
        (
            "FeO",
            molecule(&[26, 8], &[[0.0; 3], [0.0, 0.0, 3.10]], 0, 5),
        ),
        (
            "CuCl2",
            molecule(
                &[29, 17, 17],
                &[[0.0; 3], [0.2, 0.1, 3.95], [0.0, -0.3, -3.95]],
                0,
                2,
            ),
        ),
    ];
    for (name, system) in cases {
        let texture = twisted(system.len());
        for rotations in [None, Some(texture.as_slice())] {
            let result = molecular_gks(
                &calculator(),
                &system,
                GeneratedScfOptions::default(),
                rotations,
                false,
            )
            .unwrap();
            println!(
                "{name}: twisted {}, {} cycles, {:.8} Eh",
                rotations.is_some(),
                result.spinor.cycles,
                result.energy.free_energy()
            );
            assert!(result.spinor.converged && result.spinor.cycles <= 90);
        }
    }
}

/// Finite temperature with spin–orbit coupling on a mesh took 314 to 416
/// cycles before the second-order step used the thermal metric.
#[test]
fn thermal_spin_orbit_mesh_converges() {
    let mut options = tight();
    options.kpoint_grid = Some([2, 1, 1]);
    options.scf.electronic_kt = Some(0.02);
    let result = periodic_gks(
        &calculator(),
        &hydroxyl_cell([[0.0; 3]; 3]),
        options,
        GksDerivativeOrder::Energy,
        None,
        Some(&oxygen_soc()),
    )
    .unwrap();
    println!("{} cycles", result.supercell.spinor.cycles);
    assert!(result.supercell.spinor.converged && result.supercell.spinor.cycles <= 100);
}

#[test]
fn an_unstable_spinor_is_followed_to_a_lower_state() {
    let system = molecule(&[8, 8], &[[0.0; 3], [0.0, 0.0, 4.2]], 0, 3);
    let plain = molecular_gks(
        &calculator(),
        &system,
        GeneratedScfOptions::default(),
        None,
        false,
    )
    .unwrap();
    assert!(plain.spinor.stability.is_none());
    let mut options = GeneratedScfOptions::default();
    options.scf.follow_spinor_instabilities = true;
    let followed = molecular_gks(&calculator(), &system, options, None, true).unwrap();
    let stability = followed.spinor.stability.unwrap();
    println!(
        "{:.8} -> {:.8} Eh, {stability:?}",
        plain.energy.free_energy(),
        followed.energy.free_energy()
    );
    assert!(stability.descents >= 1);
    assert!(stability.lowest_curvature > -1.0e-4);
    assert!(followed.energy.free_energy() < plain.energy.free_energy() - 0.1);
}

/// The dispersion sums of the model end at sharp radii, so the energy jumps
/// when a strain moves an image across one. The strain difference therefore
/// leaves dispersion out, and [`collinear_stress_matches_the_unrestricted_one`]
/// covers the complete functional.
fn check_stress(kt: f64, soc: Option<&ZetaModel>) {
    let mut options = tight();
    options.include_d4 = false;
    if kt > 0.0 {
        options.scf.electronic_kt = Some(kt);
    }
    let still = [[0.0; 3]; 3];
    let reference = hydroxyl_cell(still);
    let result = periodic_gks_with_stress(
        &calculator(),
        &reference,
        options.clone(),
        GksDerivativeOrder::Energy,
        None,
        soc,
    )
    .unwrap();
    let stress = result.stress.unwrap();
    let volume = reference.cell().unwrap().volume();
    for (a, b) in [(0, 0), (1, 2)] {
        let difference = slope(
            |h| {
                let mut strain = still;
                strain[a][b] += 0.5 * h;
                strain[b][a] += 0.5 * h;
                vec![
                    periodic_gks(
                        &calculator(),
                        &hydroxyl_cell(strain),
                        options.clone(),
                        GksDerivativeOrder::Energy,
                        None,
                        soc,
                    )
                    .unwrap()
                    .free_energy(),
                ]
            },
            4.0e-3,
        );
        assert_close(
            &format!("stress {a}{b} times the volume"),
            &[0.5 * (stress[a][b] + stress[b][a]) * volume],
            &difference,
            1.0e-7,
        );
    }
}

#[test]
fn collinear_stress_matches_the_unrestricted_one() {
    let cell = hydroxyl_cell([[0.0; 3]; 3]);
    let spinor = periodic_gks_with_stress(
        &calculator(),
        &cell,
        tight(),
        GksDerivativeOrder::Energy,
        None,
        None,
    )
    .unwrap()
    .stress
    .unwrap();
    let scalar = gxtb_rs::periodic_analytic_stress(&calculator(), &cell, &tight()).unwrap();
    assert_close("stress", &spinor.concat(), &scalar.concat(), 1.0e-10);
}

#[test]
fn collinear_stress_is_the_strain_derivative() {
    check_stress(0.0, None);
}

#[test]
fn thermal_spin_orbit_stress_is_the_strain_derivative() {
    check_stress(0.02, Some(&oxygen_soc()));
}

fn check_electric_response(options: &GeneratedScfOptions, soc: Option<&ZetaModel>) {
    let reference = water_cation();
    let hessian = match soc {
        Some(model) => {
            molecular_gks_hessian_with_soc(&calculator(), &reference, options.clone(), None, model)
        }
        None => molecular_gks_hessian(&calculator(), &reference, options.clone(), None),
    };
    let response = hessian.unwrap().electric.unwrap();
    for axis in 0..3 {
        let at = |h: f64| -> MolecularGksResult {
            let mut biased = options.clone();
            let mut field = options.electric_field.unwrap_or([0.0; 3]);
            field[axis] += h;
            biased.electric_field = Some(field);
            match soc {
                Some(model) => {
                    molecular_gks_with_soc(&calculator(), &reference, biased, None, true, model)
                }
                None => molecular_gks(&calculator(), &reference, biased, None, true),
            }
            .unwrap()
        };
        let energy = slope(|h| vec![-at(h).energy.free_energy()], 4.0e-3);
        assert_close("dipole", &[response.dipole[axis]], &energy, 5.0e-8);
        let dipole = slope(|h| at(h).dipole.unwrap().to_vec(), 4.0e-3);
        assert_close(
            "polarizability",
            &response.polarizability[axis],
            &dipole,
            2.0e-6,
        );
        let force = slope(
            |h| {
                at(h)
                    .gradient
                    .unwrap()
                    .concat()
                    .iter()
                    .map(|g| -g)
                    .collect()
            },
            4.0e-3,
        );
        let analytic: Vec<f64> = response.polar_tensor.iter().map(|row| row[axis]).collect();
        assert_close("polar tensor", &analytic, &force, 1.0e-6);
    }
}

#[test]
fn electric_response_in_a_field() {
    let mut options = tight();
    options.electric_field = Some([0.004, -0.003, 0.006]);
    check_electric_response(&options, None);
}

#[test]
fn thermal_electric_response_with_spin_orbit_coupling() {
    let mut options = tight();
    options.scf.electronic_kt = Some(0.02);
    check_electric_response(&options, Some(&oxygen_soc()));
}

/// A collinear spinor and the unrestricted determinant are the same state, so
/// each CPCM-X mode must give the unrestricted energy and gradient.
#[test]
fn cpcmx_modes_match_the_unrestricted_reference() {
    let reference = water_cation();
    for mode in [None, Some("post-scf"), Some("electrostatic")] {
        let mut options = tight();
        options.solvation =
            Some(SolvationRequest::cpcmx_from_spec("data/parameters", "water", mode).unwrap());
        let spinor = molecular_gks(&calculator(), &reference, options.clone(), None, true).unwrap();
        let mut unrestricted = options.clone();
        unrestricted.include_derivative_buffers = true;
        unrestricted.need_hessian = mode == Some("post-scf");
        let scalar = calculator()
            .calculate_with_generated_scf(&reference, unrestricted)
            .unwrap();
        assert!((spinor.energy.free_energy() - scalar.energy.free_energy()).abs() < 1.0e-9);
        let energy = slope(
            |h| {
                vec![
                    molecular_gks(
                        &calculator(),
                        &displaced(&reference, 3, h),
                        options.clone(),
                        None,
                        false,
                    )
                    .unwrap()
                    .energy
                    .free_energy(),
                ]
            },
            5.0e-4,
        );
        assert_close(
            &format!("{mode:?} gradient"),
            &[spinor.gradient.unwrap()[1][0]],
            &energy,
            5.0e-8,
        );
        // The derivative of the gradient component along the same coordinate.
        let hessian = molecular_gks_hessian(&calculator(), &reference, options.clone(), None).unwrap();
        let force = slope(
            |h| {
                let moved = displaced(&reference, 3, h);
                let point = molecular_gks(&calculator(), &moved, options.clone(), None, true).unwrap();
                vec![point.gradient.unwrap()[1][0]]
            },
            5.0e-4,
        );
        assert_close(&format!("{mode:?} Hessian"), &[hessian.matrix[(3, 3)]], &force, 2.0e-6);
    }
}
