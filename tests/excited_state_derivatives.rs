// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Excited-state derivative gates on every track, by ROOT INDEX: the analytic
//! Hessian of `ω` against the Richardson difference of the shipped analytic
//! excited-state gradient, and the Herzberg–Teller derivatives against the
//! Richardson difference of the transition dipole.
//!
//! Every fixture root is isolated by far more than a displacement of 1e-3
//! bohr can move it, which is asserted, so its index labels the state at all
//! displaced geometries. That also makes the gates independent of the orbital
//! basis: a molecule with degenerate orbitals has no continuous amplitudes to
//! follow, while its nondegenerate states are perfectly regular.

use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::response::excited_hessian::{excited_state_hessian, transition_dipole_derivatives};
use gxtb_rs::response::{
    ResponseSolverConfig, TdMethod, TdOptions, TdSpin, excitations_from_state,
    excited_state_gradient,
};
use gxtb_rs::{GxtbCalculator, ParameterStore};

fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
    Atom {
        atomic_number,
        position,
    }
}

fn distorted_water() -> Molecule {
    Molecule::new(
        vec![
            atom(8, [0.03, 0.05, 0.10]),
            atom(1, [1.45, 1.10, -0.20]),
            atom(1, [-1.52, 1.04, 0.17]),
        ],
        0,
    )
    .expect("water")
}

/// Three hydrogens on an exact threefold axis (bohr): the `e` orbitals are
/// degenerate to rounding.
fn threefold(center: u8, radius: f64, height: f64, multiplicity: u8) -> Molecule {
    let mut atoms = vec![atom(center, [0.0, 0.0, 0.0])];
    for k in 0..3 {
        let angle = 2.0 * std::f64::consts::PI * k as f64 / 3.0;
        atoms.push(atom(
            1,
            [radius * angle.cos(), radius * angle.sin(), height],
        ));
    }
    Molecule::with_charge_and_multiplicity(atoms, 0, multiplicity).expect("threefold molecule")
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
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
    Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
    .expect("displaced molecule")
}

/// `dω/dR` of root `root`, with the root's isolation asserted.
fn omega_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    td: &TdOptions,
    root: usize,
) -> Vec<f64> {
    let (spectrum, gradient) =
        excited_state_gradient(calculator, molecule, &options(), td, root).expect("gradient");
    for (k, state) in spectrum.states.iter().enumerate() {
        assert!(
            k == root || (state.omega - spectrum.states[root].omega).abs() > 5.0e-3,
            "root {root} is not isolated from root {k}"
        );
    }
    gradient.excitation_gradient.into_iter().flatten().collect()
}

/// The analytic `d²ω` against the Richardson difference of the analytic
/// gradient over the coordinates `columns`. The step sets the fourth-order
/// error the extrapolation leaves, which grows as a neighbouring root nears.
fn hessian_gate(
    label: &str,
    molecule: &Molecule,
    td: &TdOptions,
    root: usize,
    columns: &[usize],
    step: f64,
) {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let result = excited_state_hessian(
        &calculator,
        molecule,
        &options(),
        td,
        root,
        &ResponseSolverConfig::default(),
    )
    .unwrap_or_else(|error| panic!("{label}: {error}"));
    assert!(result.converged, "{label}: {:?}", result.warnings);
    let h = &result.omega_hessian;
    let ndof = h.nrows();
    let scale = h.max_abs();
    let reference = omega_gradient(&calculator, molecule, td, root);
    let gradient_error = reference
        .iter()
        .zip(&result.omega_gradient)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let mut translation = 0.0_f64;
    for a in 0..ndof {
        for axis in 0..3 {
            let sum: f64 = (0..ndof / 3).map(|atom| h[(a, 3 * atom + axis)]).sum();
            translation = translation.max(sum.abs());
        }
    }
    let (mut worst, mut ratio_deviation) = (0.0_f64, 0.0_f64);
    for &b in columns {
        let central = |step: f64| -> Vec<f64> {
            let at = |s| omega_gradient(&calculator, &displaced(molecule, b, s), td, root);
            at(step)
                .iter()
                .zip(at(-step))
                .map(|(p, m)| (p - m) / (2.0 * step))
                .collect()
        };
        let (full, half) = (central(step), central(0.5 * step));
        let (mut error_full, mut error_half) = (0.0_f64, 0.0_f64);
        for a in 0..ndof {
            worst = worst.max((h[(a, b)] - (4.0 * half[a] - full[a]) / 3.0).abs());
            error_full = error_full.max((h[(a, b)] - full[a]).abs());
            error_half = error_half.max((h[(a, b)] - half[a]).abs());
        }
        if error_half > 1.0e-6 * scale {
            ratio_deviation = ratio_deviation.max((error_full / error_half - 4.0).abs());
        }
    }
    eprintln!(
        "{label}: ω = {:.6}, |d²ω| {scale:.3e}, vs Richardson FD {worst:.3e} (|ratio − 4| \
         {ratio_deviation:.3}), ω^b {gradient_error:.2e}, asymmetry {:.2e}, translation \
         {translation:.2e}",
        result.omega, result.permutation_asymmetry
    );
    assert!(scale > 1.0e-2, "{label}: vacuous Hessian");
    assert!(
        gradient_error <= 1.0e-8,
        "{label}: ω^b {gradient_error:.3e}"
    );
    assert!(
        result.permutation_asymmetry <= 1.0e-8,
        "{label}: asymmetry {:.3e}",
        result.permutation_asymmetry
    );
    assert!(translation <= 1.0e-8 * scale, "{label}: {translation:.3e}");
    assert!(ratio_deviation <= 0.1, "{label}: {ratio_deviation:.3}");
    assert!(
        worst <= 3.0e-7 * scale.max(1.0),
        "{label}: d²ω vs FD {worst:.3e} on {scale:.3e}"
    );
}

/// Triplet roots ABOVE the lowest, TDA and RPA: the indefinite amplitude
/// response with the triplet kernel (theory §20.8).
#[test]
fn higher_triplet_tda_hessians_match_the_gradient_difference() {
    let water = distorted_water();
    let all: Vec<usize> = (0..9).collect();
    for root in [2, 4] {
        hessian_gate(
            &format!("water TDA triplet root {root}"),
            &water,
            &td(TdMethod::Tda, TdSpin::Triplet, root),
            root,
            &all,
            1.0e-3,
        );
    }
}

/// The paired RPA twin of the gate above.
#[test]
fn higher_triplet_rpa_hessians_match_the_gradient_difference() {
    let water = distorted_water();
    let all: Vec<usize> = (0..9).collect();
    for root in [1, 4] {
        hessian_gate(
            &format!("water RPA triplet root {root}"),
            &water,
            &td(TdMethod::Rpa, TdSpin::Triplet, root),
            root,
            &all,
            1.0e-3,
        );
    }
}

/// The lowest triplet of water at its equilibrium geometry, whose shifted
/// operator is not positive definite.
#[test]
fn the_lowest_triplet_hessian_at_the_equilibrium_geometry_is_exact() {
    const BOHR: f64 = 0.529_177_210_903;
    let water = Molecule::new(
        vec![
            atom(8, [0.0, 0.0, 0.1173 / BOHR]),
            atom(1, [0.0, 0.7572 / BOHR, -0.4692 / BOHR]),
            atom(1, [0.0, -0.7572 / BOHR, -0.4692 / BOHR]),
        ],
        0,
    )
    .expect("water");
    for method in [TdMethod::Tda, TdMethod::Rpa] {
        hessian_gate(
            &format!("equilibrium water {method:?} triplet root 0"),
            &water,
            &td(method, TdSpin::Triplet, 0),
            0,
            &[0, 1, 2, 4, 5],
            1.0e-3,
        );
    }
}

/// Nondegenerate states of molecules with DEGENERATE ORBITALS: the paired RPA
/// response has no orbital-energy denominator (theory §20.6).
#[test]
fn degenerate_orbitals_leave_the_closed_shell_rpa_hessian_regular() {
    let ammonia = threefold(7, 1.77, 0.72, 1);
    for (spin, root) in [(TdSpin::Singlet, 2), (TdSpin::Triplet, 0)] {
        hessian_gate(
            &format!("NH3 {spin:?} RPA root {root}"),
            &ammonia,
            &td(TdMethod::Rpa, spin, root),
            root,
            &[0, 2, 3, 5, 7],
            4.0e-4,
        );
    }
}

/// The open-shell twin of the gate above, on the planar CH3 radical.
#[test]
fn degenerate_orbitals_leave_the_open_shell_rpa_hessian_regular() {
    hessian_gate(
        "CH3 RPA root 2",
        &threefold(6, 2.04, 0.0, 2),
        &td(TdMethod::Rpa, TdSpin::Singlet, 2),
        2,
        &[0, 2, 3, 5, 7],
        1.0e-3,
    );
}

/// `d|μ|²/dR` and `df/dR` against the Richardson difference of the
/// spectrum's own `|μ|²` and oscillator strength, and `ω^b` against the
/// analytic gradient.
fn dipole_gate(label: &str, molecule: &Molecule, td: &TdOptions, root: usize, step: f64) {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let result = transition_dipole_derivatives(
        &calculator,
        molecule,
        &options(),
        td,
        root,
        &ResponseSolverConfig::default(),
    )
    .unwrap_or_else(|error| panic!("{label}: {error}"));
    assert!(result.converged, "{label}: {:?}", result.warnings);
    let gradient_error = omega_gradient(&calculator, molecule, td, root)
        .iter()
        .zip(&result.omega_gradient)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let strengths = |coordinate: usize, step: f64| -> [f64; 2] {
        let mut generated = calculator
            .generate_scf_state(&displaced(molecule, coordinate, step), options())
            .expect("SCF");
        let spectrum = excitations_from_state(&mut generated, &options(), td).expect("spectrum");
        let state = &spectrum.states[root];
        [
            state.transition_dipole.iter().map(|v| v * v).sum(),
            state.oscillator_strength,
        ]
    };
    let scale = result
        .square_gradient
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let (mut worst, mut ratio_deviation) = (0.0_f64, 0.0_f64);
    for b in 0..3 * molecule.len() {
        let central = |step: f64| -> [f64; 2] {
            let (plus, minus) = (strengths(b, step), strengths(b, -step));
            std::array::from_fn(|k| (plus[k] - minus[k]) / (2.0 * step))
        };
        let (full, half) = (central(step), central(0.5 * step));
        let analytic = [
            result.square_gradient[b],
            result.oscillator_strength_gradient[b],
        ];
        for k in 0..2 {
            worst = worst.max((analytic[k] - (4.0 * half[k] - full[k]) / 3.0).abs());
            let error_half = (analytic[k] - half[k]).abs();
            if error_half > 1.0e-6 * scale {
                ratio_deviation =
                    ratio_deviation.max(((analytic[k] - full[k]).abs() / error_half - 4.0).abs());
            }
        }
    }
    eprintln!(
        "{label}: |μ|² {:.4e}, d|μ|² {scale:.3e}, vs Richardson FD {worst:.3e} (|ratio − 4| \
         {ratio_deviation:.3}), ω^b {gradient_error:.2e}",
        result.transition_dipole.iter().map(|v| v * v).sum::<f64>()
    );
    assert!(scale > 1.0e-4, "{label}: vacuous dipole gradient");
    assert!(
        gradient_error <= 1.0e-8,
        "{label}: ω^b {gradient_error:.3e}"
    );
    assert!(ratio_deviation <= 0.2, "{label}: {ratio_deviation:.3}");
    assert!(worst <= 1.0e-6 * scale.max(1.0e-2), "{label}: {worst:.3e}");
}

/// Herzberg–Teller derivatives of closed-shell singlets, both tracks, the
/// lowest and a higher root.
#[test]
fn closed_shell_transition_dipole_derivatives_match_finite_differences() {
    let water = distorted_water();
    for (method, root) in [
        (TdMethod::Tda, 0),
        (TdMethod::Tda, 1),
        (TdMethod::Rpa, 0),
        (TdMethod::Rpa, 3),
    ] {
        dipole_gate(
            &format!("water {method:?} singlet root {root}"),
            &water,
            &td(method, TdSpin::Singlet, root),
            root,
            1.0e-3,
        );
    }
}

/// The open-shell twin of the gate above: a distorted CH3 radical.
#[test]
fn open_shell_transition_dipole_derivatives_match_finite_differences() {
    let mut atoms = threefold(6, 2.04, 0.0, 2).atoms().to_vec();
    atoms[0].position = [0.02, -0.05, 0.12];
    atoms[1].position[1] += 0.15;
    let methyl = Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("CH3");
    for (method, root) in [
        (TdMethod::Tda, 0),
        (TdMethod::Tda, 2),
        (TdMethod::Rpa, 0),
        (TdMethod::Rpa, 2),
    ] {
        dipole_gate(
            &format!("CH3 {method:?} root {root}"),
            &methyl,
            &td(method, TdSpin::Singlet, root),
            root,
            1.0e-3,
        );
    }
}

/// A closed-shell triplet has no spin-free transition dipole anywhere: exact
/// zeros beside the root's energy gradient.
#[test]
fn triplet_transition_dipole_derivatives_are_exact_zeros() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let result = transition_dipole_derivatives(
        &calculator,
        &distorted_water(),
        &options(),
        &td(TdMethod::Tda, TdSpin::Triplet, 2),
        2,
        &ResponseSolverConfig::default(),
    )
    .expect("triplet derivatives");
    assert!(result.dipole_gradient.iter().flatten().all(|v| *v == 0.0));
    assert!(
        result
            .oscillator_strength_gradient
            .iter()
            .all(|v| *v == 0.0)
    );
    assert!(result.omega_gradient.iter().any(|v| v.abs() > 1.0e-3));
}
