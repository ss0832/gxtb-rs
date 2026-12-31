// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Excited-state derivatives of PERIODIC cells: `dω/dR` against the
//! Richardson difference of the excitation energy itself, and `d²ω/dR²`
//! against that of the analytic gradient. The cells are small enough that
//! lattice images contribute in every sector.

use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::response::excited_hessian::excited_state_hessian;
use gxtb_rs::response::{
    ResponseSolverConfig, TdMethod, TdOptions, TdSpin, excitations_from_state,
    excited_state_gradient,
};
use gxtb_rs::{GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
    Atom {
        atomic_number,
        position,
    }
}

/// One water molecule in a sheared cell (bohr). Coordinates in round
/// hundredths put an image exactly on a cutoff radius, where the energy jumps
/// by about 1e-11 Eh and a difference quotient with it.
fn water_crystal() -> Molecule {
    Molecule::new(
        vec![
            atom(8, [0.031_7, 0.052_9, 0.104_3]),
            atom(1, [1.453_1, 1.102_7, -0.203_9]),
            atom(1, [-1.521_3, 1.041_9, 0.171_1]),
        ],
        0,
    )
    .expect("water")
    .with_cell(Lattice::new([[6.4, 0.0, 0.0], [0.5, 6.1, 0.0], [0.2, -0.4, 5.8]]).expect("cell"))
}

/// A bent NH2 radical in its own small cell (bohr), off round hundredths like
/// the water cell.
fn amino_crystal() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            atom(7, [0.021_7, -0.042_3, 0.053_1]),
            atom(1, [1.523_9, 1.161_3, -0.112_7]),
            atom(1, [-1.491_9, 1.232_1, 0.141_3]),
        ],
        0,
        2,
    )
    .expect("NH2")
    .with_cell(Lattice::new([[6.6, 0.0, 0.0], [0.4, 6.3, 0.0], [-0.3, 0.2, 6.0]]).expect("cell"))
}

/// One hydrogen molecule in a sheared cell (bohr).
fn hydrogen_crystal() -> Molecule {
    Molecule::new(
        vec![atom(1, [0.05, -0.02, 0.03]), atom(1, [1.31, 0.42, -0.25])],
        0,
    )
    .expect("H2")
    .with_cell(Lattice::new([[6.6, 0.0, 0.0], [0.4, 6.1, 0.0], [-0.2, 0.3, 6.3]]).expect("cell"))
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

fn td(method: TdMethod, spin: TdSpin, root: usize) -> TdOptions {
    TdOptions {
        n_states: root + 2,
        method,
        spin,
        tolerance: 1.0e-10,
        max_iterations: 400,
        include_antisym_exchange: false,
    }
}

fn displaced(molecule: &Molecule, coordinate: usize, step: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += step;
    let moved = Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
    .expect("displaced cell");
    match molecule.cell() {
        Some(cell) => moved.with_cell(cell.clone()),
        None => moved,
    }
}

fn gradient_gate(label: &str, cell: &Molecule, td: &TdOptions, root: usize, coordinates: &[usize]) {
    let calculator = calculator();
    let clock = std::time::Instant::now();
    let (spectrum, result) =
        excited_state_gradient(&calculator, cell, &options(), td, root).expect("gradient");
    let elapsed = clock.elapsed();
    assert!(result.converged, "{label}: {:?}", result.warnings);
    for (k, state) in spectrum.states.iter().enumerate() {
        assert!(
            k == root || (state.omega - spectrum.states[root].omega).abs() > 4.0e-3,
            "{label}: root {root} is not isolated from root {k}"
        );
    }
    let analytic: Vec<f64> = result
        .excitation_gradient
        .iter()
        .flatten()
        .copied()
        .collect();
    let omega = |coordinate: usize, step: f64| -> f64 {
        let mut state = calculator
            .generate_scf_state(&displaced(cell, coordinate, step), options())
            .expect("SCF");
        excitations_from_state(&mut state, &options(), td)
            .expect("spectrum")
            .states[root]
            .omega
    };
    let scale = analytic.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let (mut worst, mut ratio_deviation) = (0.0_f64, 0.0_f64);
    for &a in coordinates {
        let central = |h: f64| (omega(a, h) - omega(a, -h)) / (2.0 * h);
        let (full, half) = (central(2.0e-3), central(1.0e-3));
        worst = worst.max((analytic[a] - (4.0 * half - full) / 3.0).abs());
        let error_half = (analytic[a] - half).abs();
        if error_half > 1.0e-7 {
            ratio_deviation =
                ratio_deviation.max(((analytic[a] - full).abs() / error_half - 4.0).abs());
        }
    }
    let translation = (0..3)
        .map(|axis| analytic.iter().skip(axis).step_by(3).sum::<f64>().abs())
        .fold(0.0, f64::max);
    eprintln!(
        "{label}: ω {:.6}, |dω| {scale:.3e}, vs Richardson FD {worst:.3e} (|ratio − 4| \
         {ratio_deviation:.3}), translation {translation:.2e}, {elapsed:.1?}",
        spectrum.states[root].omega
    );
    assert!(scale > 1.0e-2, "{label}: vacuous gradient");
    assert!(translation <= 1.0e-9, "{label}: {translation:.3e}");
    assert!(ratio_deviation <= 0.2, "{label}: {ratio_deviation:.3}");
    // An image that crosses a cutoff radius within the step moves ω by about
    // 1e-11 Eh, hence the quotient by 1e-8; without a crossing the agreement
    // is 1e-10 or better.
    assert!(worst <= 2.0e-8, "{label}: {worst:.3e}");
}

/// `d²ω/dR_a dR_b` against the Richardson difference of the analytic gradient
/// in the columns `b` of `coordinates`.
fn hessian_gate(label: &str, cell: &Molecule, td: &TdOptions, root: usize, coordinates: &[usize]) {
    let calculator = calculator();
    let clock = std::time::Instant::now();
    let hessian = excited_state_hessian(
        &calculator,
        cell,
        &options(),
        td,
        root,
        &ResponseSolverConfig::default(),
    )
    .expect("Hessian");
    let elapsed = clock.elapsed();
    assert!(hessian.converged, "{label}: {:?}", hessian.warnings);
    let ndof = 3 * cell.len();
    let gradient = |coordinate: usize, step: f64| -> Vec<f64> {
        let (_, result) = excited_state_gradient(
            &calculator,
            &displaced(cell, coordinate, step),
            &options(),
            td,
            root,
        )
        .expect("displaced gradient");
        result
            .excitation_gradient
            .iter()
            .flatten()
            .copied()
            .collect()
    };
    let scale = hessian.omega_hessian.max_abs();
    let (mut worst, mut ratio_deviation) = (0.0_f64, 0.0_f64);
    for &b in coordinates {
        let central = |h: f64| -> Vec<f64> {
            gradient(b, h)
                .iter()
                .zip(gradient(b, -h))
                .map(|(plus, minus)| (plus - minus) / (2.0 * h))
                .collect()
        };
        let (full, half) = (central(2.0e-3), central(1.0e-3));
        for a in 0..ndof {
            let analytic = hessian.omega_hessian[(a, b)];
            worst = worst.max((analytic - (4.0 * half[a] - full[a]) / 3.0).abs());
            let error_half = (analytic - half[a]).abs();
            if error_half > 3.0e-6 {
                ratio_deviation =
                    ratio_deviation.max(((analytic - full[a]).abs() / error_half - 4.0).abs());
            }
        }
    }
    let translation = (0..ndof)
        .flat_map(|b| (0..3).map(move |axis| (axis, b)))
        .map(|(axis, b)| {
            (axis..ndof)
                .step_by(3)
                .map(|a| hessian.omega_hessian[(a, b)])
                .sum::<f64>()
                .abs()
        })
        .fold(0.0, f64::max);
    eprintln!(
        "{label}: |d²ω| {scale:.3e}, vs Richardson FD {worst:.3e} (|ratio − 4| \
         {ratio_deviation:.3}), asymmetry {:.2e}, translation {translation:.2e}, {elapsed:.1?}",
        hessian.permutation_asymmetry
    );
    assert!(scale > 1.0e-2, "{label}: vacuous Hessian");
    assert!(hessian.permutation_asymmetry <= 1.0e-8, "{label}");
    assert!(translation <= 1.0e-8, "{label}: {translation:.3e}");
    assert!(ratio_deviation <= 0.2, "{label}: {ratio_deviation:.3}");
    assert!(worst <= 1.0e-7 * scale.max(1.0), "{label}: {worst:.3e}");
}

macro_rules! cell_gates {
    ($($(#[$attribute:meta])* $name:ident, $gate:ident, $cell:ident, $method:ident, $spin:ident, $root:expr, $coordinates:expr;)*) => {$(
        #[test]
        $(#[$attribute])*
        fn $name() {
            gate_case($gate, $cell(), TdMethod::$method, TdSpin::$spin, $root, $coordinates);
        }
    )*};
}

type Gate = fn(&str, &Molecule, &TdOptions, usize, &[usize]);

fn gate_case(
    gate: Gate,
    cell: Molecule,
    method: TdMethod,
    spin: TdSpin,
    root: usize,
    coordinates: &[usize],
) {
    let label = format!(
        "Z = {} cell {method:?} {spin:?}",
        cell.atoms()[0].atomic_number
    );
    gate(&label, &cell, &td(method, spin, root), root, coordinates);
}

cell_gates! {
    water_rpa_singlet_gradient, gradient_gate, water_crystal, Rpa, Singlet, 0, &[0, 4, 8];
    amino_rpa_gradient, gradient_gate, amino_crystal, Rpa, Singlet, 0, &[0, 4, 8];
    hydrogen_rpa_singlet_hessian, hessian_gate, hydrogen_crystal, Rpa, Singlet, 0, &[4];
    #[ignore = "minutes"]
    water_tda_singlet_gradient, gradient_gate, water_crystal, Tda, Singlet, 0, &[0, 4, 8];
    #[ignore = "minutes"]
    water_tda_triplet_gradient, gradient_gate, water_crystal, Tda, Triplet, 0, &[0, 4, 8];
    #[ignore = "minutes"]
    water_rpa_triplet_gradient, gradient_gate, water_crystal, Rpa, Triplet, 2, &[0, 4, 8];
    #[ignore = "minutes"]
    amino_tda_gradient, gradient_gate, amino_crystal, Tda, Singlet, 0, &[0, 4, 8];
    #[ignore = "minutes"]
    hydrogen_rpa_triplet_hessian, hessian_gate, hydrogen_crystal, Rpa, Triplet, 0, &[0, 4];
    #[ignore = "minutes"]
    water_tda_singlet_hessian, hessian_gate, water_crystal, Tda, Singlet, 0, &[4];
    #[ignore = "minutes"]
    water_rpa_triplet_hessian, hessian_gate, water_crystal, Rpa, Triplet, 2, &[4];
    #[ignore = "minutes"]
    amino_tda_hessian, hessian_gate, amino_crystal, Tda, Singlet, 0, &[4];
    #[ignore = "minutes"]
    amino_rpa_hessian, hessian_gate, amino_crystal, Rpa, Singlet, 0, &[4];
}

/// A k mesh is the Γ point of its Born–von Kármán supercell: the k-split SCF
/// and the plain supercell SCF give the same excitation and gradient, listed
/// for every supercell atom.
#[test]
fn a_k_mesh_is_the_gamma_point_of_its_supercell() {
    let calculator = calculator();
    let grid = [2, 1, 1];
    let cell = supercell(&hydrogen_crystal(), grid).expect("supercell");
    let mut meshed = options();
    meshed.kpoint_grid = Some(grid);
    let td = td(TdMethod::Rpa, TdSpin::Singlet, 0);
    let (gamma_spectrum, gamma) =
        excited_state_gradient(&calculator, &cell, &options(), &td, 0).expect("supercell");
    let (mesh_spectrum, mesh) =
        excited_state_gradient(&calculator, &cell, &meshed, &td, 0).expect("k mesh");
    let omega = (gamma_spectrum.states[0].omega - mesh_spectrum.states[0].omega).abs();
    assert_eq!(mesh.excitation_gradient.len(), cell.len());
    let gradient = gamma
        .excitation_gradient
        .iter()
        .flatten()
        .zip(mesh.excitation_gradient.iter().flatten())
        .fold(0.0_f64, |worst, (a, b)| worst.max((a - b).abs()));
    eprintln!("k mesh vs supercell: ω {omega:.2e}, gradient {gradient:.2e}");
    assert!(omega <= 1.0e-10, "{omega:.3e}");
    assert!(gradient <= 1.0e-8, "{gradient:.3e}");
}

/// The Hessian of the same pair.
#[test]
#[ignore = "minutes"]
fn the_hessian_of_a_k_mesh_is_that_of_its_supercell() {
    let calculator = calculator();
    let grid = [2, 1, 1];
    let cell = supercell(&hydrogen_crystal(), grid).expect("supercell");
    let mut meshed = options();
    meshed.kpoint_grid = Some(grid);
    let td = td(TdMethod::Rpa, TdSpin::Singlet, 0);
    let hessian = |options: &GeneratedScfOptions| {
        excited_state_hessian(
            &calculator,
            &cell,
            options,
            &td,
            0,
            &ResponseSolverConfig::default(),
        )
        .expect("Hessian")
        .omega_hessian
    };
    let (gamma, mesh) = (hessian(&options()), hessian(&meshed));
    assert_eq!(gamma.nrows(), 3 * cell.len());
    let mut worst = 0.0_f64;
    for a in 0..gamma.nrows() {
        for b in 0..gamma.ncols() {
            worst = worst.max((gamma[(a, b)] - mesh[(a, b)]).abs());
        }
    }
    eprintln!(
        "k mesh vs supercell: Hessian {worst:.2e} on {:.2e}",
        gamma.max_abs()
    );
    assert!(worst <= 1.0e-7, "{worst:.3e}");
}
