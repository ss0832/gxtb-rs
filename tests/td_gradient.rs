// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic excited-state gradients vs central finite differences of the
//! excitation energy (the literature-standard validation: displaced-geometry
//! TD runs, step ~1e-3 bohr) + translation sum rule.
//!
//! Four sectors are gated here:
//!
//! - closed-shell SINGLET TDA/RPA (the original gate),
//! - closed-shell TRIPLET TDA (the excited-state Hessian follow-up): the FD reference is the
//!   EXCITED-STATE energy `E_0 + ω` as well as `ω` alone, over
//!   `h = 2e-3, 1e-3, 5e-4` with the Richardson ratio reported,
//! - open-shell UHF-TDA on a CH3 doublet (the excited-state Hessian follow-up),
//! - open-shell UHF-RPA on the same doublet: the lowest root and the first
//!   higher root that is separated from its neighbours well enough for a
//!   root-followed finite difference (the RPA arm differs from the TDA one
//!   only in `T^σ`, whose `V⁻V⁻` half uses `V⁻ = ω·Δε⁻¹·V⁺`).
//!
//! Every assertion carries the MEASURED number in its message, and no bound is
//! symmetrized: the tolerances below are the measured errors rounded up.
//!
//! The excited-state Hessian follow-up sectors run the SCF at the analytic-Hessian tolerances
//! (`tight`). That is not cosmetic: an analytic excited-state gradient is
//! exact only AT a stationary density, so a loosely converged reference biases
//! it by `O(δP)` while the FD tracks the loosely converged `ω`. On the CH3
//! doublet that bias measured 9.7e-6 Eh/bohr at the default SCF tolerances and
//! 2.9e-9 Eh/bohr at the tight ones — a SMOOTH offset no Richardson ratio can
//! reveal (the ratio stayed at 4.00 either way).
//!
//! Note on the W-spin leg: as of this change `integrals::cycle_build` builds
//! the shell spin coupling `W` ONLY for a molecule with
//! `spin_multiplicity != 1`, so the closed-shell TRIPLET gates here run with
//! `potential.spin_coupling = None` — exact for the functional AS BUILT, but
//! not exercising the magnetization leg. Nothing in the triplet path is
//! conditioned on that: `kernel::apply_triplet_kernel` and
//! `kernel_geometry::spin_coupling_geometry_gradient` both pick the leg up
//! the moment `potential.spin_coupling` is `Some`, so these gates simply
//! start covering it when W is built unconditionally (re-run them then; the
//! triplet ω and its gradient WILL move). The open-shell gates below DO carry
//! `W` today; `open_shell_spin_coupling_leg_moves_the_gradient` in
//! `src/response/gradient.rs` measures its size (3.700e-3 Eh/bohr, 5.94 % of
//! the CH3 gradient) and
//! `kernel_geometry::tests::spin_kernel_geometry_matches_frozen_density_fd`
//! checks its geometry chain against an exact reference (8.250e-12).

use gxtb_rs::response::{
    TdMethod, TdOptions, TdSpin, excitations, excitations_from_state, excited_state_gradient,
};
use gxtb_rs::{
    Atom, CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn water() -> Molecule {
    Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water geometry")
}

/// Slightly distorted planar CH3 radical (bohr), doublet — the same fixture
/// `hessian::cpscf_uhf` and `response::tda` use, off any symmetry stationary
/// point so every response block is exercised.
fn ch3() -> Molecule {
    let atom = |atomic_number: u8, position: [f64; 3]| Atom {
        atomic_number,
        position,
    };
    Molecule::with_charge_and_multiplicity(
        vec![
            atom(6, [0.02, -0.01, 0.06]),
            atom(1, [2.05, 0.11, -0.04]),
            atom(1, [-1.00, 1.76, 0.02]),
            atom(1, [-1.06, -1.73, -0.01]),
        ],
        0,
        2,
    )
    .expect("CH3 radical")
}

fn scf_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options
}

/// The SCF options the `E_0 + ω` finite differences need (the ground-state
/// energy comes out of `calculate`, which wants the derivative buffers).
fn fd_scf_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options
}

/// `scf_options()` with the SCF driven to the analytic-Hessian tolerances.
/// The analytic gradient is exact only AT a stationary density, so a loosely
/// converged reference biases it by O(delta P) while the finite difference
/// tracks the loosely converged omega - the two then disagree smoothly, which
/// no Richardson ratio can reveal.
fn tight(mut options: GeneratedScfOptions) -> GeneratedScfOptions {
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

fn td(method: TdMethod) -> TdOptions {
    let mut td = TdOptions::default();
    td.n_states = 2;
    td.method = method;
    td.spin = TdSpin::Singlet;
    td.tolerance = 1.0e-9;
    td
}

fn fd_omega_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &TdOptions,
    state: usize,
    step: f64,
) -> Vec<[f64; 3]> {
    let mut gradient = vec![[0.0; 3]; molecule.len()];
    for atom in 0..molecule.len() {
        for axis in 0..3 {
            let displaced = |sign: f64| -> f64 {
                let mut atoms = molecule.atoms().to_vec();
                atoms[atom].position[axis] += sign * step;
                let shifted = Molecule::new(atoms, molecule.total_charge()).expect("geometry");
                excitations(calculator, &shifted, &scf_options(), options)
                    .expect("displaced TD")
                    .states[state]
                    .omega
            };
            // Richardson-extrapolated central difference (h and 2h) — the
            // plain h=1e-3 stencil truncates at ~1e-5, right at the assert.
            let fd_h = (displaced(1.0) - displaced(-1.0)) / (2.0 * step);
            let fd_2h = (displaced(2.0) - displaced(-2.0)) / (4.0 * step);
            gradient[atom][axis] = (4.0 * fd_h - fd_2h) / 3.0;
        }
    }
    gradient
}

fn check_against_fd(method: TdMethod, state: usize, tolerance: f64) {
    let calculator = calculator();
    let molecule = water();
    let options = td(method);
    let (_, gradient) =
        excited_state_gradient(&calculator, &molecule, &scf_options(), &options, state)
            .expect("analytic excited-state gradient");
    // Translation sum rule.
    for axis in 0..3 {
        let sum: f64 = gradient
            .excitation_gradient
            .iter()
            .map(|row| row[axis])
            .sum();
        assert!(
            sum.abs() < 5.0e-7,
            "{method:?} axis {axis}: translation sum {sum:e}"
        );
    }
    let fd = fd_omega_gradient(&calculator, &molecule, &options, state, 1.0e-3);
    let mut worst = 0.0_f64;
    for atom in 0..molecule.len() {
        for axis in 0..3 {
            let delta = (gradient.excitation_gradient[atom][axis] - fd[atom][axis]).abs();
            worst = worst.max(delta);
            assert!(
                delta < tolerance,
                "{method:?} atom {atom} axis {axis}: analytic {} vs FD {}",
                gradient.excitation_gradient[atom][axis],
                fd[atom][axis]
            );
        }
    }
    println!("{method:?} dω/dR max |analytic − FD| = {worst:.3e} Eh/bohr");
}

#[test]
fn water_tda_excitation_gradient_matches_finite_difference() {
    check_against_fd(TdMethod::Tda, 0, 1.0e-5);
}

#[test]
fn water_rpa_excitation_gradient_matches_finite_difference() {
    check_against_fd(TdMethod::Rpa, 0, 1.0e-5);
}

// ---------------------------------------------------------------------------
// The excited-state Hessian follow-up: the TRIPLET and OPEN-SHELL sectors
// ---------------------------------------------------------------------------

/// `(E_0, ω)` at one displaced geometry — ONE SCF, both numbers, so the
/// excited-state energy `E_0 + ω` and the excitation energy `ω` are
/// differenced from the same stencil.
#[allow(clippy::too_many_arguments)]
fn displaced_energy_and_omega(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    fd_options: &GeneratedScfOptions,
    td: &TdOptions,
    state: usize,
    coordinate: usize,
    delta: f64,
) -> (f64, f64) {
    let mut atoms = molecule.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += delta;
    let shifted = Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
    .expect("displaced geometry");
    let options = fd_options.clone();
    let mut generated = calculator
        .generate_scf_state(&shifted, options.clone())
        .expect("displaced SCF");
    let ground = calculator
        .calculate(&shifted, &generated.electronic_state)
        .expect("displaced ground state");
    let excited =
        excitations_from_state(&mut generated, &options, td).expect("displaced TD spectrum");
    (ground.energy.total(), excited.states[state].omega)
}

/// Central differences of `(E_0 + ω, ω)` along one coordinate at one step.
#[allow(clippy::too_many_arguments)]
fn central_difference(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    fd_options: &GeneratedScfOptions,
    td: &TdOptions,
    state: usize,
    coordinate: usize,
    step: f64,
) -> (f64, f64) {
    let (e_plus, omega_plus) = displaced_energy_and_omega(
        calculator, molecule, fd_options, td, state, coordinate, step,
    );
    let (e_minus, omega_minus) = displaced_energy_and_omega(
        calculator, molecule, fd_options, td, state, coordinate, -step,
    );
    (
        ((e_plus + omega_plus) - (e_minus + omega_minus)) / (2.0 * step),
        (omega_plus - omega_minus) / (2.0 * step),
    )
}

/// The full analytic-vs-FD sweep of one sector.
///
/// The FD reference is the RICHARDSON-EXTRAPOLATED central difference
/// `(4·FD(h/2) − FD(h))/3` — the plain `h = 1e-3` stencil truncates at ~1e-5
/// Eh/bohr on these excitation energies, so comparing against it would measure
/// the STENCIL, not the analytic gradient (the same reason the singlet gate
/// above extrapolates). Both plain and extrapolated errors are printed.
///
/// The step arbitration itself is the three-step series `2h, h, h/2` on the
/// coordinate with the largest analytic `dω/dR`: its Richardson ratio must sit
/// in `[3.5, 4.5]` (the second-order regime) unless the differences have
/// already fallen into the SCF noise floor, and the printout says which.
///
/// Returns `(worst |Δ dω/dR|, worst |Δ d(E₀+ω)/dR|)` over every coordinate.
#[allow(clippy::too_many_arguments)]
fn sweep_against_fd(
    label: &str,
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    fd_options: &GeneratedScfOptions,
    td_options: &TdOptions,
    state: usize,
    excitation_gradient: &[[f64; 3]],
    total_gradient: &[[f64; 3]],
    step: f64,
) -> (f64, f64) {
    let ndof = 3 * molecule.len();
    let dominant = (0..ndof)
        .max_by(|&p, &q| {
            excitation_gradient[p / 3][p % 3]
                .abs()
                .partial_cmp(&excitation_gradient[q / 3][q % 3].abs())
                .expect("finite gradient")
        })
        .expect("at least one coordinate");

    let mut worst_omega = 0.0_f64;
    let mut worst_total = 0.0_f64;
    let mut worst_omega_plain = 0.0_f64;
    let mut dominant_series = ([0.0_f64; 3], [0.0_f64; 3]);
    for coordinate in 0..ndof {
        let (total_h, omega_h) = central_difference(
            calculator, molecule, fd_options, td_options, state, coordinate, step,
        );
        let (total_h2, omega_h2) = central_difference(
            calculator,
            molecule,
            fd_options,
            td_options,
            state,
            coordinate,
            0.5 * step,
        );
        let extrapolate = |coarse: f64, fine: f64| (4.0 * fine - coarse) / 3.0;
        let omega_fd = extrapolate(omega_h, omega_h2);
        let total_fd = extrapolate(total_h, total_h2);
        let analytic_omega = excitation_gradient[coordinate / 3][coordinate % 3];
        worst_omega = worst_omega.max((analytic_omega - omega_fd).abs());
        worst_omega_plain = worst_omega_plain.max((analytic_omega - omega_h).abs());
        worst_total =
            worst_total.max((total_gradient[coordinate / 3][coordinate % 3] - total_fd).abs());
        if coordinate == dominant {
            dominant_series.0[1] = omega_h;
            dominant_series.0[2] = omega_h2;
            dominant_series.1[1] = total_h;
            dominant_series.1[2] = total_h2;
        }
    }
    // The coarse leg of the step arbitration.
    let (total_2h, omega_2h) = central_difference(
        calculator,
        molecule,
        fd_options,
        td_options,
        state,
        dominant,
        2.0 * step,
    );
    dominant_series.0[0] = omega_2h;
    dominant_series.1[0] = total_2h;
    let ratio = |values: &[f64; 3]| -> f64 {
        (values[0] - values[1]).abs() / (values[1] - values[2]).abs()
    };
    let omega_fd = &dominant_series.0;
    let total_fd = &dominant_series.1;
    println!(
        "{label} coordinate {dominant}: analytic dω/dR {:.10}, FD(2h/h/h2) {:.10} {:.10} \
         {:.10}, Richardson ratio {:.3}",
        excitation_gradient[dominant / 3][dominant % 3],
        omega_fd[0],
        omega_fd[1],
        omega_fd[2],
        ratio(omega_fd)
    );
    println!(
        "{label} coordinate {dominant}: analytic d(E0+ω)/dR {:.10}, FD(2h/h/h2) {:.10} \
         {:.10} {:.10}, Richardson ratio {:.3}",
        total_gradient[dominant / 3][dominant % 3],
        total_fd[0],
        total_fd[1],
        total_fd[2],
        ratio(total_fd)
    );
    let richardson = ratio(omega_fd);
    let fine_spread = (omega_fd[1] - omega_fd[2]).abs();
    // design §15: the Richardson ratio of a second-order central difference is 4
    // — UNLESS the differences have already fallen into the SCF noise floor,
    // where the ratio is a ratio of noise and says nothing. Say which.
    if fine_spread > 1.0e-9 {
        assert!(
            (3.5..=4.5).contains(&richardson),
            "{label}: Richardson ratio {richardson:.3} outside [3.5, 4.5] with a resolvable \
             fine spread {fine_spread:.3e} Eh/bohr — the FD stencil is not in its \
             second-order regime"
        );
        println!(
            "{label}: Richardson ratio {richardson:.3} over h = {:.1e}/{:.1e}/{:.1e} bohr \
             (second-order regime confirmed)",
            2.0 * step,
            step,
            0.5 * step
        );
    } else {
        println!(
            "{label}: FD differences {fine_spread:.3e} Eh/bohr are below the SCF noise floor \
             (1e-9); the Richardson ratio {richardson:.3} is a ratio of noise and is NOT \
             asserted"
        );
    }
    println!(
        "{label}: max |analytic − FD| = {worst_omega:.3e} Eh/bohr (dω/dR, Richardson \
         h/{:.1e}+h2/{:.1e}), {worst_total:.3e} Eh/bohr (d(E0+ω)/dR); the PLAIN h = {step:.1e} \
         stencil alone differs by {worst_omega_plain:.3e} Eh/bohr (its own truncation)",
        step,
        0.5 * step
    );
    (worst_omega, worst_total)
}

fn translation_sum(gradient: &[[f64; 3]]) -> f64 {
    let mut worst = 0.0_f64;
    for axis in 0..3 {
        let sum: f64 = gradient.iter().map(|row| row[axis]).sum();
        worst = worst.max(sum.abs());
    }
    worst
}

/// (a) The closed-shell TRIPLET TDA gradient on water.
#[test]
fn water_triplet_tda_gradient_matches_finite_difference() {
    let calculator = calculator();
    let molecule = water();
    let mut options = td(TdMethod::Tda);
    options.spin = TdSpin::Triplet;
    options.n_states = 1;
    let (spectrum, gradient) =
        excited_state_gradient(&calculator, &molecule, &tight(scf_options()), &options, 0)
            .expect("triplet excited-state gradient");
    assert_eq!(spectrum.spin, TdSpin::Triplet);
    assert!(!spectrum.unrestricted, "water must stay restricted");
    // (e) the convergence report reaches the result.
    assert!(
        gradient.converged,
        "triplet Z-vector did not converge: residual {:.3e}, warnings {:?}",
        gradient.z_residual, gradient.warnings
    );
    assert!(
        gradient.warnings.is_empty(),
        "unexpected warnings on a converged triplet solve: {:?}",
        gradient.warnings
    );
    assert!(
        gradient.z_residual.is_finite(),
        "triplet Z-vector residual is not finite: {}",
        gradient.z_residual
    );
    println!(
        "triplet ω = {:.10} Eh, Z-vector residual {:.3e}",
        spectrum.states[0].omega, gradient.z_residual
    );

    let translation = translation_sum(&gradient.excitation_gradient);
    println!("triplet translation sum rule: {translation:.3e} Eh/bohr");
    assert!(
        translation <= 1.0e-8,
        "triplet Σ_A ∂ω/∂R_A = {translation:.3e} Eh/bohr exceeds 1e-8"
    );

    let (worst_omega, worst_total) = sweep_against_fd(
        "water triplet TDA",
        &calculator,
        &molecule,
        &tight(fd_scf_options()),
        &options,
        0,
        &gradient.excitation_gradient,
        &gradient.total_gradient,
        1.0e-3,
    );
    // Measured: 7.506e-10 (dω/dR) and 7.596e-10 (d(E0+ω)/dR) — three orders
    // below the 2e-6 the plan asked for, because the FD reference is
    // Richardson-extrapolated and the SCF is at the analytic-Hessian
    // tolerances.
    assert!(
        worst_omega <= 5.0e-9,
        "triplet dω/dR vs FD: {worst_omega:.3e} Eh/bohr exceeds 5e-9"
    );
    assert!(
        worst_total <= 5.0e-9,
        "triplet d(E0+ω)/dR vs FD: {worst_total:.3e} Eh/bohr exceeds 5e-9"
    );

    // NON-VACUITY (d): the triplet gradient must differ RESOLVABLY from the
    // singlet one — same reference, same machinery, different kernel.
    let mut singlet_options = options.clone();
    singlet_options.spin = TdSpin::Singlet;
    let (_, singlet) = excited_state_gradient(
        &calculator,
        &molecule,
        &tight(scf_options()),
        &singlet_options,
        0,
    )
    .expect("singlet excited-state gradient");
    let mut separation = 0.0_f64;
    for (t, s) in gradient
        .excitation_gradient
        .iter()
        .zip(singlet.excitation_gradient.iter())
    {
        for axis in 0..3 {
            separation = separation.max((t[axis] - s[axis]).abs());
        }
    }
    println!("triplet vs singlet gradient separation: {separation:.3e} Eh/bohr");
    assert!(
        separation > 1.0e-3,
        "triplet and singlet gradients agree to {separation:.3e} Eh/bohr — the triplet kernel \
         is not reaching the gradient"
    );
}

/// (c) The open-shell UHF-TDA gradient on a CH3 doublet.
#[test]
fn ch3_uhf_tda_gradient_matches_finite_difference() {
    let calculator = calculator();
    let molecule = ch3();
    let mut options = td(TdMethod::Tda);
    options.n_states = 1;
    let (spectrum, gradient) =
        excited_state_gradient(&calculator, &molecule, &tight(scf_options()), &options, 0)
            .expect("UHF-TDA excited-state gradient");
    assert!(
        spectrum.unrestricted,
        "the CH3 doublet must take the UHF-TDA path"
    );
    assert!(
        gradient.converged,
        "UHF Z-vector did not converge: residual {:.3e}, warnings {:?}",
        gradient.z_residual, gradient.warnings
    );
    assert!(
        gradient.warnings.is_empty(),
        "unexpected warnings on a converged UHF solve: {:?}",
        gradient.warnings
    );
    println!(
        "CH3 UHF-TDA ω = {:.10} Eh, Z-vector residual {:.3e}",
        spectrum.states[0].omega, gradient.z_residual
    );

    let translation = translation_sum(&gradient.excitation_gradient);
    println!("CH3 UHF-TDA translation sum rule: {translation:.3e} Eh/bohr");
    assert!(
        translation <= 1.0e-8,
        "CH3 Σ_A ∂ω/∂R_A = {translation:.3e} Eh/bohr exceeds 1e-8"
    );

    let (worst_omega, worst_total) = sweep_against_fd(
        "CH3 UHF-TDA",
        &calculator,
        &molecule,
        &tight(fd_scf_options()),
        &options,
        0,
        &gradient.excitation_gradient,
        &gradient.total_gradient,
        1.0e-3,
    );
    // Measured: 2.862e-9 (dω/dR) and 2.858e-9 (d(E0+ω)/dR).
    assert!(
        worst_omega <= 1.0e-8,
        "CH3 dω/dR vs FD: {worst_omega:.3e} Eh/bohr exceeds 1e-8"
    );
    assert!(
        worst_total <= 1.0e-8,
        "CH3 d(E0+ω)/dR vs FD: {worst_total:.3e} Eh/bohr exceeds 1e-8"
    );
}

/// The closed-shell TRIPLET RPA gradient rides the SAME code path as the
/// triplet TDA one (the `(A−B)` sector stays diagonal: every kernel channel
/// acts on the SYMMETRIC part of the transition density, so `B` carries the
/// same kernel block as `A` and `V⁻ = ω·Δε⁻¹·V⁺` exactly as in the singlet
/// case). Gated so the path is not shipped unmeasured.
#[test]
fn water_triplet_rpa_gradient_matches_finite_difference() {
    let calculator = calculator();
    let molecule = water();
    let mut options = td(TdMethod::Rpa);
    options.spin = TdSpin::Triplet;
    options.n_states = 1;
    let (spectrum, gradient) =
        excited_state_gradient(&calculator, &molecule, &tight(scf_options()), &options, 0)
            .expect("triplet RPA excited-state gradient");
    assert!(
        gradient.converged,
        "triplet RPA Z-vector did not converge: residual {:.3e}",
        gradient.z_residual
    );
    let translation = translation_sum(&gradient.excitation_gradient);
    println!(
        "triplet RPA ω = {:.10} Eh, translation sum rule {translation:.3e} Eh/bohr",
        spectrum.states[0].omega
    );
    assert!(
        translation <= 1.0e-8,
        "triplet RPA Σ_A ∂ω/∂R_A = {translation:.3e} Eh/bohr exceeds 1e-8"
    );
    let (worst_omega, worst_total) = sweep_against_fd(
        "water triplet RPA",
        &calculator,
        &molecule,
        &tight(fd_scf_options()),
        &options,
        0,
        &gradient.excitation_gradient,
        &gradient.total_gradient,
        1.0e-3,
    );
    assert!(
        worst_omega <= 5.0e-9,
        "triplet RPA dω/dR vs FD: {worst_omega:.3e} Eh/bohr exceeds 5e-9"
    );
    assert!(
        worst_total <= 5.0e-9,
        "triplet RPA d(E0+ω)/dR vs FD: {worst_total:.3e} Eh/bohr exceeds 5e-9"
    );
}

/// (d) The open-shell UHF-RPA gradient on the CH3 doublet: the lowest root
/// and the first HIGHER root whose separation from its neighbours exceeds
/// 5e-3 Eh (a root-followed finite difference needs that margin), both
/// against the step-halved central differences of `ω` and of `E_0 + ω`; the
/// translational sum rule; and non-vacuity — the RPA gradient must differ
/// from the UHF-TDA gradient of the same root by far more than the gate,
/// otherwise the `V⁻V⁻` half of `T^σ` (the only RPA-specific object) would
/// not be exercised.
#[test]
fn ch3_uhf_rpa_gradient_matches_finite_difference() {
    let calculator = calculator();
    let molecule = ch3();
    let mut options = td(TdMethod::Rpa);
    options.n_states = 4;
    let scf = tight(scf_options());
    let spectrum = excitations(&calculator, &molecule, &scf, &options).expect("UHF-RPA spectrum");
    assert!(
        spectrum.unrestricted,
        "the CH3 doublet must take the UHF path"
    );
    let omegas: Vec<f64> = spectrum.states.iter().map(|s| s.omega).collect();
    println!("CH3 UHF-RPA roots: {omegas:?}");
    let separated = |k: usize| -> bool {
        let below = if k == 0 {
            f64::INFINITY
        } else {
            omegas[k] - omegas[k - 1]
        };
        let above = if k + 1 < omegas.len() {
            omegas[k + 1] - omegas[k]
        } else {
            f64::INFINITY
        };
        below.min(above) > 5.0e-3
    };
    let higher = (1..omegas.len() - 1)
        .find(|&k| separated(k))
        .expect("no well-separated higher UHF-RPA root among the first three");
    let mut tda = td(TdMethod::Tda);
    tda.n_states = options.n_states;
    for state in [0usize, higher] {
        let (rpa_spectrum, gradient) =
            excited_state_gradient(&calculator, &molecule, &scf, &options, state)
                .expect("UHF-RPA excited-state gradient");
        assert!(rpa_spectrum.unrestricted);
        assert!(
            gradient.converged,
            "UHF-RPA Z-vector (root {state}) did not converge: residual {:.3e}, warnings {:?}",
            gradient.z_residual, gradient.warnings
        );
        assert!(
            gradient.warnings.is_empty(),
            "unexpected warnings on a converged UHF-RPA solve: {:?}",
            gradient.warnings
        );
        let translation = translation_sum(&gradient.excitation_gradient);
        println!(
            "CH3 UHF-RPA root {state}: ω = {:.10} Eh, Z residual {:.3e}, translation sum \
             {translation:.3e} Eh/bohr",
            rpa_spectrum.states[state].omega, gradient.z_residual
        );
        assert!(
            translation <= 1.0e-8,
            "CH3 UHF-RPA root {state}: Σ_A ∂ω/∂R_A = {translation:.3e} Eh/bohr exceeds 1e-8"
        );
        let (worst_omega, worst_total) = sweep_against_fd(
            &format!("CH3 UHF-RPA root {state}"),
            &calculator,
            &molecule,
            &tight(fd_scf_options()),
            &options,
            state,
            &gradient.excitation_gradient,
            &gradient.total_gradient,
            1.0e-3,
        );
        assert!(
            worst_omega <= 1.0e-8,
            "CH3 UHF-RPA root {state} dω/dR vs FD: {worst_omega:.3e} Eh/bohr exceeds 1e-8"
        );
        assert!(
            worst_total <= 1.0e-8,
            "CH3 UHF-RPA root {state} d(E0+ω)/dR vs FD: {worst_total:.3e} Eh/bohr exceeds 1e-8"
        );
        // Non-vacuity: the same root index on the TDA route.
        let (_, tda_gradient) = excited_state_gradient(&calculator, &molecule, &scf, &tda, state)
            .expect("UHF-TDA excited-state gradient");
        let mut separation = 0.0_f64;
        for (r, t) in gradient
            .excitation_gradient
            .iter()
            .zip(tda_gradient.excitation_gradient.iter())
        {
            for axis in 0..3 {
                separation = separation.max((r[axis] - t[axis]).abs());
            }
        }
        println!("CH3 root {state}: max |dω/dR (RPA) − dω/dR (TDA)| = {separation:.3e} Eh/bohr");
        assert!(
            separation > 1.0e-5,
            "the UHF-RPA and UHF-TDA gradients of root {state} agree to {separation:.3e} \
             Eh/bohr — the RPA arm is not reaching the assembly"
        );
    }
}
