// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! ECD rotatory strengths (design §8 magnetic follow-up, ECD rotatory strengths): the
//! gates that pin every sign and every convention of `magnetic::ecd`.
//!
//! Each gate PRINTS the numbers it measured (`-- --nocapture`), because the
//! thresholds below are only meaningful beside the scale they are compared
//! against. Nothing here symmetrizes, and nothing is asserted that the
//! derivation in `magnetic::ecd`'s module docs does not predict in closed
//! form.
//!
//! | gate | what it pins |
//! |---|---|
//! | (a) | the complete-manifold sum `Σ_n R_n` against the finite-basis Condon defect it is ALLOWED to have, with `max_n|R_n|` non-vacuous |
//! | (b) | the closed-form gauge-origin shift `ΔR^len = +(1/2c)·d·(e×w)`, and `R^vel` origin invariance |
//! | (c) | achiral molecules (C2v water, planar trans-HOOH) give exact zeros |
//! | (d) | enantiomers flip every `R_n` and share every `ω_n` |
//! | (e) | the length/velocity ratio, `[experimental]` — the SIGN is gated, the magnitude is not |
//! | (f) | TDA vs RPA, printed |
//! | — | the recomputed velocity moment `w` reproduces the crate's `f_vel` |
//! | — | triplets are an exact SPIN-selection zero; PBC is a typed PBC orbital magnetization refusal |

use std::process::Command;

use gxtb_rs::magnetic::{EcdOptions, EcdSpectrum, td_ecd};
use gxtb_rs::response::{TdMethod, TdOptions, TdSpin};
use gxtb_rs::{
    Atom, CoordinateUnit, GeneratedScfOptions, GxtbCalculator, GxtbError, Molecule, ParameterStore,
};

/// `c` in atomic units, the same constant the module divides by.
const SPEED_OF_LIGHT_AU: f64 = 1.0 / 7.297_352_564_3e-3;

// H2O2 in BOHR: O-O = 1.475 A along z, O-H = 0.95 A at an O-O-H angle of
// 100 degrees. The HOOH dihedral is set by where the second H goes.
const O_Z: f64 = 1.393_673;
const H_R: f64 = 1.767_968;
const H_Z: f64 = 1.705_407;

/// H2O2 with the second O-H rotated to `dihedral` (degrees) about the O-O
/// axis. 90 deg is chiral (C2), 180 deg is the PLANAR trans isomer (C2h,
/// achiral), and -90 deg is the mirror image of +90 deg.
fn hydrogen_peroxide(dihedral_deg: f64) -> Molecule {
    let phi = dihedral_deg.to_radians();
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, O_Z],
            },
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -O_Z],
            },
            Atom {
                atomic_number: 1,
                position: [H_R, 0.0, H_Z],
            },
            Atom {
                atomic_number: 1,
                position: [H_R * phi.cos(), H_R * phi.sin(), -H_Z],
            },
        ],
        0,
    )
    .expect("H2O2 geometry")
}

/// The same molecule with every `y` reflected — the enantiomer of a `+phi`
/// structure is the `-phi` one, and reflecting is the construction the gate
/// (d) statement is written in.
fn mirrored(molecule: &Molecule) -> Molecule {
    let atoms: Vec<Atom> = molecule
        .atoms()
        .iter()
        .map(|atom| Atom {
            atomic_number: atom.atomic_number,
            position: [atom.position[0], -atom.position[1], atom.position[2]],
        })
        .collect();
    Molecule::new(atoms, molecule.total_charge()).expect("mirrored geometry")
}

fn water() -> Molecule {
    Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water geometry")
}

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn scf_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options
}

fn td_options(n_states: usize) -> TdOptions {
    TdOptions {
        n_states,
        method: TdMethod::Tda,
        spin: TdSpin::Singlet,
        tolerance: 1.0e-8,
        max_iterations: 200,
        include_antisym_exchange: false,
    }
}

fn spectrum(molecule: &Molecule, td: &TdOptions, origin: [f64; 3]) -> EcdSpectrum {
    td_ecd(
        &calculator(),
        molecule,
        &scf_options(),
        td,
        &EcdOptions { origin },
    )
    .expect("ECD spectrum")
    .1
}

fn cross(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

fn dot(u: [f64; 3], v: [f64; 3]) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

fn norm(u: [f64; 3]) -> f64 {
    dot(u, u).sqrt()
}

/// Gate (a): the sum over the COMPLETE TDA manifold.
///
/// `Σ_n R_n^length` collapses (the amplitudes of the complete manifold are an
/// orthonormal basis of the ov space) to the pure-integral trace
/// `−(1/c)·Σ_α Σ_{ia} ⟨i|r_α|a⟩ (CᵀM_αC)_{ia}` — that identity is asserted to
/// 1e-10·max|R| by the unit test in `src/magnetic/ecd.rs`, which has the
/// crate-internal access to rebuild the trace.
///
/// Whether the trace is itself ZERO is the Condon sum rule, and it is NOT
/// exact in a finite basis: `Σ_α r_α L_α = O·(r×p)` (and `≡ 0` at `O = 0`)
/// only as an OPERATOR identity, and the finite-basis matrix product inserts
/// the basis projector `S⁻¹` between the two factors instead of a resolution
/// of the identity. `r_α|i⟩` is a higher-angular-momentum Gaussian that the
/// valence basis cannot represent, so the defect is a BASIS number, not a
/// bug. This gate therefore measures it against `max_n|R_n|` and prints the
/// ratio; what it asserts is that the fixture is non-vacuously chiral and
/// that the defect stays at the basis level rather than at the signal level.
#[test]
fn gate_a_complete_manifold_sum_rule() {
    let molecule = hydrogen_peroxide(90.0);
    let probe = spectrum(&molecule, &td_options(1), [0.0; 3]);
    let dim = probe.excitation_space_dim;
    let full = spectrum(&molecule, &td_options(dim), [0.0; 3]);
    assert!(
        full.manifold_complete,
        "{} of {dim} states",
        full.states.len()
    );
    assert!(full.converged, "TD residual {:e}", full.max_residual);
    let scale = full.max_abs_rotatory_length;
    println!(
        "gate (a): dim = {dim}, sum_n R_n(length) = {:+.6e} a.u., max_n |R_n| = {:.6e} a.u., \
         |sum| / max = {:.3e}",
        full.sum_rotatory_length,
        scale,
        full.sum_rotatory_length.abs() / scale
    );
    assert!(
        scale > 1.0e-6,
        "the chiral fixture must be non-vacuous: max|R| = {scale:e} a.u."
    );
    // The finite-basis Condon defect, MEASURED on this fixture
    // (dim = 21 on the q-vSZP valence basis): |sum| / max|R| = 6.37e-4. The
    // bar is ~8x above that — loose enough that the basis defect itself is not
    // the thing under test, tight enough that a sign error or an incomplete
    // manifold (both of which move the sum by O(1) relative) fails.
    assert!(
        full.sum_rotatory_length.abs() <= 5.0e-3 * scale,
        "sum_n R_n = {:+.6e} against max|R| = {:.6e}: that is far beyond a basis defect",
        full.sum_rotatory_length,
        scale
    );
}

/// Gate (b): the gauge-origin shift, in closed form.
///
/// `M_α(O+e) = M_α(O) − (e × V)_α` exactly ⇒ `ℓ(O+e) = ℓ(O) − (e × w)` ⇒
///
/// ```text
///   R^length(O+e) = R^length(O) + (1/2c)·d·(e × w)
///   R^velocity(O+e) = R^velocity(O)          (exactly: w·(e × w) ≡ 0)
/// ```
#[test]
fn gate_b_gauge_origin_shift_is_the_closed_form() {
    let molecule = hydrogen_peroxide(90.0);
    let shift = [0.73, -0.41, 0.55];
    let base = spectrum(&molecule, &td_options(6), [0.0; 3]);
    let moved = spectrum(&molecule, &td_options(6), shift);
    let scale = base.max_abs_rotatory_length;
    let mut worst_length = 0.0f64;
    let mut worst_velocity = 0.0f64;
    let mut largest_delta = 0.0f64;
    for (index, (before, after)) in base.states.iter().zip(moved.states.iter()).enumerate() {
        let predicted = 0.5 / SPEED_OF_LIGHT_AU
            * dot(before.electric_dipole, cross(shift, before.velocity_dipole));
        let observed = after.rotatory_length - before.rotatory_length;
        let length_error = (observed - predicted).abs();
        let velocity_error = (after.rotatory_velocity - before.rotatory_velocity).abs();
        println!(
            "gate (b) state {}: dR(len) observed {:+.6e} predicted {:+.6e} error {:.3e}; \
             dR(vel) {:.3e}",
            index + 1,
            observed,
            predicted,
            length_error,
            velocity_error
        );
        worst_length = worst_length.max(length_error);
        worst_velocity = worst_velocity.max(velocity_error);
        largest_delta = largest_delta.max(predicted.abs());
    }
    println!(
        "gate (b): max|R_n| = {scale:.6e} a.u.; worst length-shift error {worst_length:.3e} \
         (bar {:.3e}); worst velocity drift {worst_velocity:.3e} (bar {:.3e}); \
         largest |dR| over the states {largest_delta:.3e}",
        1.0e-10 * scale,
        1.0e-12 * scale
    );
    // Non-vacuity is a statement about the SHIFT existing, not about every
    // state feeling it: `dR = (1/2c)·d·(e×w)` vanishes identically whenever
    // `w ∥ d`, which symmetry forces for several C2 states of this fixture
    // (and which the complete-basis limit `w = −ω d` would force for ALL of
    // them). Those states still match the closed form — to 6e-21 above, on a
    // predicted value of 3.5e-18 — which is the more demanding half of the
    // check, so they are kept in the comparison and only excluded from the
    // "did anything move" question.
    assert!(
        largest_delta > 1.0e-6,
        "the origin shift must be non-vacuous: largest |dR| = {largest_delta:e}"
    );
    assert!(
        worst_length <= 1.0e-10 * scale,
        "the length-gauge origin shift deviates from its closed form by {worst_length:e} \
         (bar {:e})",
        1.0e-10 * scale
    );
    assert!(
        worst_velocity <= 1.0e-12 * scale,
        "the velocity gauge is not origin invariant: drift {worst_velocity:e} (bar {:e})",
        1.0e-12 * scale
    );
}

/// Gate (c): achiral molecules.
///
/// `R = −d·m` with `d` a POLAR and `m` an AXIAL vector, so a state with a
/// definite parity under an improper operation of the point group has
/// `R ≡ 0`. Water (C2v, molecular plane `y = 0`, C2 axis through the origin)
/// and the PLANAR trans-HOOH (C2h, inversion centre AT the origin) are both
/// covered by the mirror alone. The bar is `1e-12·max_n(|d_n|·|m_n|)`, the
/// scale of the product whose cancellation is being asserted — not `1e-12` of
/// nothing.
///
/// **The gauge origin has to respect the symmetry, and that is a statement,
/// not a convenience.** `L̂ = (r − O) × p̂` is covariant under an improper
/// operation only when `O` is ON the symmetry element; a gauge origin off the
/// mirror plane breaks the very symmetry the zero is derived from, and
/// `R^length` then picks up EXACTLY the `+(1/2c)·d·(e×w)` shift of gate (b)
/// — measured at `3.33e-4` a.u. on trans-HOOH for the off-plane origin below,
/// which is signal, not noise. `R^velocity`, being origin invariant, stays at
/// zero in both cases. This gate asserts all three statements rather than
/// quietly choosing the origin that makes the first one true.
#[test]
fn gate_c_achiral_molecules_have_zero_rotatory_strength() {
    let off_symmetry = [0.31, -0.72, 0.45];
    for (label, molecule) in [
        ("water (C2v)", water()),
        ("trans-HOOH (planar, C2h)", hydrogen_peroxide(180.0)),
    ] {
        // The bar is measured at the OFF-SYMMETRY origin, and applied at both.
        // Reason: trans-HOOH is CENTROSYMMETRIC (inversion centre at the
        // coordinate origin), so at the symmetric origin every state has
        // either d = 0 (g) or m = 0 (u) and the per-state product |d|*|m| is
        // itself 1e-17 — a bar built on it would be a bar built on nothing.
        // Moving the origin off the symmetry element makes m non-vacuous
        // (4.7e-3 a.u. on trans-HOOH) without changing what has to vanish.
        let moved = spectrum(&molecule, &td_options(6), off_symmetry);
        let scale = moved.states.iter().fold(0.0f64, |acc, state| {
            acc.max(norm(state.electric_dipole) * norm(state.magnetic_dipole))
        });
        let result = spectrum(&molecule, &td_options(6), [0.0; 3]);
        let worst = result
            .states
            .iter()
            .fold(0.0f64, |acc, state| acc.max(state.rotatory_length.abs()));
        let worst_velocity = result
            .states
            .iter()
            .fold(0.0f64, |acc, state| acc.max(state.rotatory_velocity.abs()));
        println!(
            "gate (c) {label} @ symmetric origin: max|R(len)| = {worst:.3e}, max|R(vel)| = \
             {worst_velocity:.3e}; moment scale max(|d|*|m|) measured off-symmetry = \
             {scale:.6e} a.u.; bar {:.3e}",
            1.0e-12 * scale
        );
        assert!(
            scale > 1.0e-8,
            "{label}: the moment scale is itself zero, so the gate would be vacuous \
             ({scale:e})"
        );
        assert!(
            worst <= 1.0e-12 * scale,
            "{label}: max|R(length)| = {worst:e} exceeds 1e-12 * {scale:e}"
        );
        assert!(
            worst_velocity <= 1.0e-12 * scale,
            "{label}: max|R(velocity)| = {worst_velocity:e} exceeds 1e-12 * {scale:e}"
        );

        // Off the symmetry element: the velocity gauge must STILL be zero,
        // and whatever the length gauge picks up must be the closed form.
        let mut worst_moved_velocity = 0.0f64;
        let mut worst_closed_form = 0.0f64;
        let mut largest_pickup = 0.0f64;
        for (before, after) in result.states.iter().zip(moved.states.iter()) {
            let predicted = 0.5 / SPEED_OF_LIGHT_AU
                * dot(
                    before.electric_dipole,
                    cross(off_symmetry, before.velocity_dipole),
                );
            worst_closed_form = worst_closed_form.max((after.rotatory_length - predicted).abs());
            worst_moved_velocity = worst_moved_velocity.max(after.rotatory_velocity.abs());
            largest_pickup = largest_pickup.max(after.rotatory_length.abs());
        }
        println!(
            "gate (c) {label} @ off-symmetry origin {off_symmetry:?}: max|R(len)| = \
             {largest_pickup:.3e} (the broken-symmetry pickup), worst deviation from the \
             closed form {worst_closed_form:.3e}, max|R(vel)| = {worst_moved_velocity:.3e}"
        );
        assert!(
            worst_closed_form <= 1.0e-10 * scale,
            "{label}: the off-symmetry length-gauge pickup is not the closed form \
             ({worst_closed_form:e})"
        );
        assert!(
            worst_moved_velocity <= 1.0e-12 * scale,
            "{label}: R(velocity) moved with the gauge origin ({worst_moved_velocity:e})"
        );
    }
    // ...and the chiral partner is non-vacuous in the unit other programs
    // print, so the zeros above are a SYMMETRY statement and not a silent zero.
    let chiral = spectrum(&hydrogen_peroxide(90.0), &td_options(6), [0.0; 3]);
    let worst_cgs = chiral.states.iter().fold(0.0f64, |acc, state| {
        acc.max(state.rotatory_length_cgs.abs())
    });
    println!("gate (c) chiral HOOH(90 deg): max|R(len)| = {worst_cgs:.5} x 1e-40 cgs");
    assert!(
        worst_cgs > 1.0e-4,
        "the chiral fixture must reach 1e-4 in 1e-40 cgs; got {worst_cgs:e}"
    );
}

/// Gate (d): enantiomers. A mirror sends the polar `d → Qd` and the axial
/// `m → −Qm`, so `R → −R` while every `ω_n` is unchanged.
#[test]
fn gate_d_enantiomers_flip_every_rotatory_strength() {
    let right = hydrogen_peroxide(90.0);
    let left = mirrored(&right);
    let a = spectrum(&right, &td_options(6), [0.0; 3]);
    let b = spectrum(&left, &td_options(6), [0.0; 3]);
    let scale = a.max_abs_rotatory_length;
    let mut worst_energy = 0.0f64;
    let mut worst_length = 0.0f64;
    let mut worst_velocity = 0.0f64;
    for (index, (right_state, left_state)) in a.states.iter().zip(b.states.iter()).enumerate() {
        let energy = (right_state.omega - left_state.omega).abs();
        let length = (right_state.rotatory_length + left_state.rotatory_length).abs();
        let velocity = (right_state.rotatory_velocity + left_state.rotatory_velocity).abs();
        println!(
            "gate (d) state {}: omega {:.10} vs {:.10} (delta {energy:.3e}); \
             R(len) {:+.6e} vs {:+.6e} (sum {length:.3e})",
            index + 1,
            right_state.omega,
            left_state.omega,
            right_state.rotatory_length,
            left_state.rotatory_length
        );
        worst_energy = worst_energy.max(energy);
        worst_length = worst_length.max(length);
        worst_velocity = worst_velocity.max(velocity);
    }
    println!(
        "gate (d): worst |domega| = {worst_energy:.3e} Eh, worst |R + R_mirror| = \
         {worst_length:.3e} (length) / {worst_velocity:.3e} (velocity) against max|R| = \
         {scale:.6e} a.u."
    );
    assert!(scale > 1.0e-6, "vacuous fixture: max|R| = {scale:e}");
    assert!(
        worst_energy <= 1.0e-12,
        "the enantiomers must be isoenergetic: worst |domega| = {worst_energy:e} Eh"
    );
    assert!(
        worst_length <= 1.0e-10 * scale,
        "R did not flip sign under reflection: worst |R + R_mirror| = {worst_length:e}"
    );
    assert!(
        worst_velocity <= 1.0e-10 * scale,
        "R(velocity) did not flip sign under reflection: {worst_velocity:e}"
    );
}

/// Gate (e): the two gauges on the chiral fixture. `[experimental]` — they
/// agree only in a complete basis, so the RATIO is printed, not bounded.
///
/// The one thing that IS asserted is the SIGN of the ratio on the states that
/// carry the signal: `w → −ω d` in the complete-basis limit makes
/// `R^velocity → R^length`, so a ratio near `−1` would mean a flipped sign
/// somewhere in the `w` or `ℓ` chain — the failure mode the whole derivation
/// is written to exclude. That is a sign gate, not a magnitude gate.
#[test]
fn gate_e_length_versus_velocity_gauge() {
    let result = spectrum(&hydrogen_peroxide(90.0), &td_options(8), [0.0; 3]);
    let scale = result.max_abs_rotatory_length;
    let mut checked = 0;
    for (index, state) in result.states.iter().enumerate() {
        // How far this basis is from the completeness both gauges assume:
        // the exact-state relation is w = -omega*d, so |w + omega*d| / |omega*d|
        // is the single number that explains the ratio spread below.
        let target = [
            -state.omega * state.electric_dipole[0],
            -state.omega * state.electric_dipole[1],
            -state.omega * state.electric_dipole[2],
        ];
        let defect = norm([
            state.velocity_dipole[0] - target[0],
            state.velocity_dipole[1] - target[1],
            state.velocity_dipole[2] - target[2],
        ]) / norm(target).max(1.0e-30);
        println!(
            "gate (e) state {}: E = {:.4} eV, R(len) = {:+.5} , R(vel) = {:+.5} (1e-40 cgs), \
             ratio = {}, |w + omega*d| / |omega*d| = {defect:.3e}",
            index + 1,
            state.omega_ev,
            state.rotatory_length_cgs,
            state.rotatory_velocity_cgs,
            match state.gauge_ratio {
                Some(value) => format!("{value:+.4}"),
                None => "-".to_string(),
            }
        );
        if state.rotatory_length.abs() >= 0.2 * scale {
            let ratio = state.gauge_ratio.expect("a signal state has a ratio");
            assert!(
                ratio > 0.0,
                "state {}: the two gauges disagree in SIGN (ratio {ratio}), which is a \
                 convention error, not basis incompleteness",
                index + 1
            );
            checked += 1;
        }
    }
    assert!(
        checked > 0,
        "no state carried enough signal to check the sign"
    );
    println!("gate (e): sign-checked {checked} state(s) at or above 20% of max|R|");
}

/// Gate (f): TDA vs RPA on the same fixture, printed.
#[test]
fn gate_f_tda_versus_rpa() {
    let molecule = hydrogen_peroxide(90.0);
    let tda = spectrum(&molecule, &td_options(4), [0.0; 3]);
    let mut rpa_options = td_options(4);
    rpa_options.method = TdMethod::Rpa;
    let rpa = spectrum(&molecule, &rpa_options, [0.0; 3]);
    for (index, (t, r)) in tda.states.iter().zip(rpa.states.iter()).enumerate() {
        println!(
            "gate (f) state {}: TDA E = {:.4} eV R(len) = {:+.5}; RPA E = {:.4} eV \
             R(len) = {:+.5} (1e-40 cgs)",
            index + 1,
            t.omega_ev,
            t.rotatory_length_cgs,
            r.omega_ev,
            r.rotatory_length_cgs
        );
    }
    assert!(rpa.converged, "RPA residual {:e}", rpa.max_residual);
    assert_eq!(rpa.method, TdMethod::Rpa);
    assert!(
        rpa.max_abs_rotatory_length > 1.0e-6,
        "RPA rotatory strengths are vacuous: {:e}",
        rpa.max_abs_rotatory_length
    );
}

/// The velocity moment this module rebuilds must be the one the crate already
/// contracted into `oscillator_strength_velocity` — `f_vel = (2/3ω)|w|²`. A
/// transposed `(a, i)` index or a lost `√2` shows up here and nowhere else.
#[test]
fn the_velocity_moment_reproduces_the_crate_oscillator_strength() {
    for (label, molecule) in [("HOOH(90)", hydrogen_peroxide(90.0)), ("water", water())] {
        let result = spectrum(&molecule, &td_options(5), [0.61, 0.13, -0.44]);
        let mut worst = 0.0f64;
        for state in &result.states {
            let rebuilt =
                2.0 / (3.0 * state.omega) * dot(state.velocity_dipole, state.velocity_dipole);
            let reference = state.oscillator_strength_velocity;
            let deviation = (rebuilt - reference).abs();
            let denominator = rebuilt.abs().max(reference.abs()).max(1.0e-30);
            worst = worst.max(deviation / denominator);
        }
        println!("velocity-moment parity {label}: worst relative deviation {worst:.3e}");
        assert!(
            worst <= 1.0e-12,
            "{label}: the rebuilt velocity moment disagrees with f_vel by {worst:e} relative"
        );
    }
}

/// Triplets: `r` and `L` are spin-free, so every rotatory strength is an
/// exact SPIN-selection zero — reported as zero, with a message, not deferred.
#[test]
fn triplet_rotatory_strengths_are_exact_spin_selection_zeros() {
    let mut td = td_options(4);
    td.spin = TdSpin::Triplet;
    let result = spectrum(&hydrogen_peroxide(90.0), &td, [0.5, -0.2, 0.3]);
    for state in &result.states {
        assert_eq!(state.rotatory_length, 0.0);
        assert_eq!(state.rotatory_velocity, 0.0);
        assert_eq!(state.magnetic_dipole, [0.0; 3]);
        assert_eq!(state.velocity_dipole, [0.0; 3]);
    }
    assert!(
        result
            .messages
            .iter()
            .any(|line| line.contains("SPIN-SELECTION zero")),
        "the triplet zeros must be explained: {:?}",
        result.messages
    );
}

/// Open shell (UHF-TDA): the spin-orbital amplitudes make it a straight
/// generalization, so it produces numbers rather than a deferral. The
/// internal `f_vel` parity is re-checked on this path because it is the one
/// place the alpha/beta block OFFSET could be wrong.
#[test]
fn open_shell_uhf_tda_produces_rotatory_strengths() {
    let neutral = hydrogen_peroxide(90.0);
    let cation = Molecule::with_charge_and_multiplicity(neutral.atoms().to_vec(), 1, 2)
        .expect("HOOH cation");
    let result = td_ecd(
        &calculator(),
        &cation,
        &scf_options(),
        &td_options(4),
        &EcdOptions::default(),
    )
    .expect("open-shell ECD")
    .1;
    assert!(result.unrestricted, "the reference must be unrestricted");
    let mut worst = 0.0f64;
    for (index, state) in result.states.iter().enumerate() {
        let rebuilt = 2.0 / (3.0 * state.omega) * dot(state.velocity_dipole, state.velocity_dipole);
        let reference = state.oscillator_strength_velocity;
        let denominator = rebuilt.abs().max(reference.abs()).max(1.0e-30);
        worst = worst.max((rebuilt - reference).abs() / denominator);
        println!(
            "open shell state {}: E = {:.4} eV, R(len) = {:+.5}, R(vel) = {:+.5} (1e-40 cgs)",
            index + 1,
            state.omega_ev,
            state.rotatory_length_cgs,
            state.rotatory_velocity_cgs
        );
    }
    println!("open shell: worst f_vel relative deviation {worst:.3e}");
    assert!(worst <= 1.0e-12, "UHF velocity-moment parity {worst:e}");
    assert!(
        result.max_abs_rotatory_length > 0.0,
        "the open-shell path produced only zeros"
    );
}

/// Periodic input is a TYPED, stage-named refusal — never a zero built on the
/// crate's zeroed periodic length-gauge dipole.
#[test]
fn periodic_input_is_a_typed_orbital_magnetization_refusal() {
    let lattice = gxtb_rs::Lattice::new([[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]])
        .expect("lattice");
    let molecule = hydrogen_peroxide(90.0).with_cell(lattice);
    let error = td_ecd(
        &calculator(),
        &molecule,
        &scf_options(),
        &td_options(2),
        &EcdOptions::default(),
    )
    .expect_err("periodic ECD must refuse");
    match error {
        GxtbError::NotImplemented { feature, stage } => {
            println!("periodic refusal: stage {stage:?}, feature {feature:?}");
            assert!(
                stage.starts_with("PBC orbital magnetization"),
                "stage {stage:?}"
            );
        }
        other => panic!("expected a typed NotImplemented, got {other:?}"),
    }
}

/// `--td-ecd` without `--td N` is refused BEFORE the SCF: the message names
/// the combination, and the run costs milliseconds rather than a converged
/// ground state.
#[test]
fn cli_refuses_td_ecd_without_td() {
    let output = Command::new(env!("CARGO_BIN_EXE_gxtb-rs"))
        .args(["--params", "data/parameters", "--td-ecd", "data/water.xyz"])
        .output()
        .expect("run the CLI");
    assert!(!output.status.success(), "--td-ecd alone must fail");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("--td-ecd requires --td N"),
        "the refusal must name the combination; got:\n{text}"
    );
    // Nothing from the SCF may have been printed before the refusal.
    assert!(
        !text.contains("total energy"),
        "the refusal must come BEFORE the SCF; got:\n{text}"
    );
}


#[test]
fn real_ecd_rejects_a_later_root_with_a_different_amplitude_space() {
    use gxtb_rs::magnetic::ecd::rotatory_strengths;
    use gxtb_rs::response::excitations_from_state;

    let molecule = hydrogen_peroxide(65.0);
    let scf = scf_options();
    let mut generated = calculator()
        .generate_scf_state(&molecule, scf.clone())
        .unwrap();
    let td = td_options(3);
    let options = EcdOptions::default();
    let roots = excitations_from_state(&mut generated, &scf, &td).unwrap();
    let computed = rotatory_strengths(&generated, &roots, td.tolerance, &options).unwrap();
    assert_eq!(computed.states.len(), 3);
    assert!(computed.max_abs_rotatory_length > 1.0e-7);
    let count = roots.states[1].amplitudes.len();
    for length in [count - 1, count + 1] {
        let mut invalid = roots.clone();
        invalid.states[1].amplitudes.resize(length, 0.1);
        let error = rotatory_strengths(&generated, &invalid, td.tolerance, &options).unwrap_err();
        let GxtbError::DimensionMismatch {
            context,
            expected,
            actual,
        } = error
        else {
            panic!("unexpected ECD result {error}");
        };
        assert!(context.ends_with("root 2"));
        assert!(expected.starts_with(&format!("{count} ")));
        assert!(actual.starts_with(&format!("{length} ")));
    }
}
