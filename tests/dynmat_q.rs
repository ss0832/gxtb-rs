// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! DFPT steps 4–5 (the periodic open-shell response, design §3) acceptance gates on the PUBLIC API: the
//! `D(q)` assembly with the `W(q)` metric term
//! (`docs/theory.md` §5), held against two references that
//! share nothing but the SCF.
//!
//! The decisive gate is the SUPERCELL-FOLDING IDENTITY: a per-q complex Bloch
//! solve (`dfpt::dynmat_q`) against a real supercell Hessian folded to the
//! same `q` (`phonon::dynmat`). A wrong phase keeps `D(q)` Hermitian and its
//! frequencies real, so Hermiticity, reality and the acoustic sum rule cannot
//! catch one — only an identity against an independent route can, and only at
//! a `q` whose phase is genuinely complex. `q = 0` and `q = ½` have phases
//! `±1` and are recorded here as structurally blind to a conjugation error;
//! `[4,1,1]` at `q = ¼` (phases `±i`) is the one that is not, and it asserts
//! that the imaginary part it produced is non-vanishing before it compares.
//!
//! Nothing here symmetrizes or Hermitizes: `D(q) = D(q)ᴴ` and
//! `D(−q) = D(q)*` are ASSERTED on the raw assembly.

use gxtb_rs::dfpt::dynmat_q::{DynmatQInputs, dynamical_matrix_q, fourier_force_constants};
use gxtb_rs::error::GxtbError;
use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::Atom;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::dynmat::{
    ForceConstants, dynamical_matrix, force_constants_from_supercell, frequencies_cm,
};
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// The polar LiH chain (8 bohr along x, vacuum in y/z) — the `dfpt_q` fixture:
/// an insulator whose atoms carry dipoles and quadrupoles, so every
/// production sector of the q-phased kernel is exercised by the solves below.
fn lithium_hydride_chain() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [3.0, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("LiH chain")
    .with_cell(Lattice::new([[8.0, 0.0, 0.0], [0.0, 16.0, 0.0], [0.0, 0.0, 16.0]]).expect("cell"))
}

/// `(worst |ΔRe| ∪ |ΔIm|, worst |reference|)` between a DFPT `D(q)` and a
/// folded supercell reference.
fn compare(
    have_real: &Matrix,
    have_imag: &Matrix,
    want_real: &Matrix,
    want_imag: &Matrix,
) -> (f64, f64) {
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for row in 0..want_real.nrows() {
        for column in 0..want_real.ncols() {
            worst = worst.max((have_real[(row, column)] - want_real[(row, column)]).abs());
            worst = worst.max((have_imag[(row, column)] - want_imag[(row, column)]).abs());
            scale = scale.max(want_real[(row, column)].abs());
            scale = scale.max(want_imag[(row, column)].abs());
        }
    }
    (worst, scale)
}

/// The supercell-folded reference: one SCF + one analytic relaxed Hessian of
/// the BvK supercell, translation-averaged onto the torus. Shares only the
/// SCF settings with the DFPT route — a different basis (real AO supercell vs
/// complex Bloch), a different kernel implementation and a different set of
/// CPHF equations (`3·N·nat` real ones vs `3·nat` complex ones).
fn reference(replication: [usize; 3], options: &GeneratedScfOptions) -> ForceConstants {
    let calc = calculator();
    let (fc, _supercell) =
        force_constants_from_supercell(&calc, &lithium_hydride_chain(), replication, options)
            .expect("supercell force constants");
    fc
}

fn worst_frequency_gap(have: &[f64], want: &[f64]) -> f64 {
    have.iter()
        .zip(want.iter())
        .fold(0.0f64, |acc, (a, b)| acc.max((a - b).abs()))
}

/// `[2,1,1]`, the REAL-PHASE points.
///
/// - `q = 0`: theory §5's Scheme-A equivalence makes the DFPT assembly and the
///   Γ block of the relaxed supercell Hessian the SAME number, so this is the
///   first gate to close — it proves the `W(q)` metric term and the `ε^b_q`
///   multiplier before any phase is involved.
/// - `q = ½`: the folding identity with phases `±1`.
/// - the acoustic sum rule at `q = 0`, with the removed magnitude reported.
///
/// Both points are structurally blind to a conjugation error (every phase is
/// real); `the_quarter_zone_identity_is_the_phase_gate` is the one that is not.
#[test]
fn the_gamma_and_half_zone_identities_close_and_the_sum_rule_is_projected() {
    let calc = calculator();
    let primitive = lithium_hydride_chain();
    let replication = [2usize, 1, 1];
    let options = GeneratedScfOptions::default();
    let config = ResponseSolverConfig::default();

    let mut inputs = DynmatQInputs::build(&calc, &primitive, replication, &options)
        .expect("q-independent DFPT inputs");
    let fc = reference(replication, &options);

    // ---- gate 1: q = 0 against the Γ relaxed Hessian block ------------------
    let gamma = dynamical_matrix_q(&mut inputs, [0.0; 3], &config).expect("D(0)");
    // The frozen part sums the periodic finite-difference rows FdRows, so D(q) reports
    // FiniteDifference and names them (the periodic AES F_R AES `F_R` rows closed on
    //). Reported here, gated in `dfpt::dynmat_q`.
    eprintln!("D(0) provenance: {:?}", gamma.provenance);
    let (want_real, want_imag) =
        fourier_force_constants(&fc, [0.0; 3]).expect("folded reference at Γ");
    let (worst, scale) = compare(&gamma.real, &gamma.imag, &want_real, &want_imag);
    eprintln!(
        "GATE 1 q = 0 [2,1,1]: worst |D_DFPT − D_supercell| = {worst:.3e} Eh/bohr² against \
         {scale:.3e}; Hermiticity defect {:.3e}, |Im D| {:.3e}, CG residual {:.3e} \
         ({} iterations, converged {})",
        gamma.hermiticity,
        gamma.imaginary_magnitude,
        gamma.residual,
        gamma.iterations,
        gamma.converged
    );
    assert!(
        gamma.converged,
        "a q = 0 solve did not converge: {:?}",
        gamma.warnings
    );
    assert!(scale > 1.0e-3, "vacuous Γ reference");
    assert!(
        gamma.imaginary_magnitude <= 1.0e-14 * scale,
        "D(0) is not real: |Im| = {:.3e}",
        gamma.imaginary_magnitude
    );
    assert!(
        worst <= 1.0e-12,
        "the q = 0 DFPT assembly does not reduce to the Γ relaxed Hessian block: {worst:.3e} \
         Eh/bohr² (theory §5 makes this an identity, not an approximation)"
    );

    // ---- gate 3 (part): Hermiticity ASSERTED, never imposed -----------------
    assert!(
        gamma.hermiticity <= 1.0e-9,
        "D(0) is not Hermitian: {:.3e} Eh/bohr²",
        gamma.hermiticity
    );

    // ---- gate 4: the acoustic sum rule at q = 0 -----------------------------
    let mut projected = gamma.clone();
    let removed = projected
        .apply_acoustic_sum_rule()
        .expect("q = 0 sum-rule projection");
    let after = projected
        .acoustic_sum_rule_residual()
        .expect("residual after projection");
    eprintln!(
        "GATE 4 ASR at q = 0: removed {removed:.3e} Eh/bohr², residual after projection \
         {after:.3e}"
    );
    assert!(
        removed <= 1.0e-4,
        "the q = 0 sum-rule violation is {removed:.3e} Eh/bohr² — far above the force-constant \
         quality this route should have"
    );
    assert!(after <= 1.0e-14, "the projection left {after:.3e}");
    // A q ≠ 0 object must REFUSE the projection rather than return a number.
    let mut half = dynamical_matrix_q(&mut inputs, [0.5, 0.0, 0.0], &config).expect("D(½)");
    let refusal = half
        .apply_acoustic_sum_rule()
        .expect_err("ASR is a q = 0 statement");
    eprintln!("ASR refusal off Γ: {refusal}");

    // ---- gate 2 at the real-phase q = ½ -------------------------------------
    let (want_real, want_imag) =
        fourier_force_constants(&fc, [0.5, 0.0, 0.0]).expect("folded reference at q = ½");
    let (worst, scale) = compare(&half.real, &half.imag, &want_real, &want_imag);
    eprintln!(
        "GATE 2 q = ½ [2,1,1]: worst |D_DFPT − D_supercell| = {worst:.3e} Eh/bohr² against \
         {scale:.3e}; Hermiticity defect {:.3e}, |Im D| {:.3e}, CG residual {:.3e}",
        half.hermiticity, half.imaginary_magnitude, half.residual
    );
    assert!(
        half.converged,
        "a q = ½ solve did not converge: {:?}",
        half.warnings
    );
    assert!(scale > 1.0e-3, "vacuous q = ½ reference");
    assert!(
        half.hermiticity <= 1.0e-9,
        "D(½) is not Hermitian: {:.3e}",
        half.hermiticity
    );
    assert!(
        half.imaginary_magnitude <= 1.0e-14 * scale,
        "q = ½ has phases ±1: D(½) must be real, |Im| = {:.3e}",
        half.imaginary_magnitude
    );
    assert!(
        worst <= 1.0e-6,
        "the q = ½ DFPT D(q) disagrees with the supercell folding by {worst:.3e} Eh/bohr²"
    );

    // Frequencies, on both real-phase points.
    for (label, have, q) in [
        ("q = 0", &gamma, [0.0f64; 3]),
        ("q = ½", &half, [0.5, 0.0, 0.0]),
    ] {
        let mine = frequencies_cm(&have.mass_weighted(&primitive).expect("mass weighting"))
            .expect("DFPT frequencies");
        let theirs = frequencies_cm(&dynamical_matrix(&fc, &primitive, q).expect("reference D(q)"))
            .expect("reference frequencies");
        let gap = worst_frequency_gap(&mine, &theirs);
        eprintln!(
            "{label}: worst frequency gap {gap:.4} cm⁻¹ over {} branches",
            mine.len()
        );
        assert!(gap <= 0.5, "{label}: frequency gap {gap:.4} cm⁻¹");
    }
}

/// `[4,1,1]` at `q = ¼` — THE PHASE GATE.
///
/// The phases are `±i`, so a conjugated `e^{iq·T}` anywhere in the chain
/// (perturbation, kernel, density image, the `−q` partner of the `W(q)`
/// metric term) changes `D(q)` while leaving it Hermitian and its frequencies
/// real. The test therefore (a) asserts the assembly produced a genuinely
/// non-vanishing imaginary part, (b) compares against the supercell folding,
/// and (c) checks time reversal `D(−q) = D(q)*` on `q = ¾`, which the raw
/// assembly is never allowed to impose.
#[test]
fn the_quarter_zone_identity_is_the_phase_gate() {
    let calc = calculator();
    let primitive = lithium_hydride_chain();
    let replication = [4usize, 1, 1];
    let options = GeneratedScfOptions::default();
    let config = ResponseSolverConfig::default();

    let mut inputs = DynmatQInputs::build(&calc, &primitive, replication, &options)
        .expect("q-independent DFPT inputs");
    let fc = reference(replication, &options);

    let quarter = dynamical_matrix_q(&mut inputs, [0.25, 0.0, 0.0], &config).expect("D(¼)");
    let (want_real, want_imag) =
        fourier_force_constants(&fc, [0.25, 0.0, 0.0]).expect("folded reference at q = ¼");
    let (worst, scale) = compare(&quarter.real, &quarter.imag, &want_real, &want_imag);
    let reference_imaginary = want_imag
        .data()
        .iter()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    eprintln!(
        "GATE 2/5 q = ¼ [4,1,1]: worst |D_DFPT − D_supercell| = {worst:.3e} Eh/bohr² against \
         {scale:.3e}; |Im D_DFPT| = {:.3e}, |Im D_supercell| = {reference_imaginary:.3e}; \
         Hermiticity defect {:.3e}, CG residual {:.3e} ({} iterations)",
        quarter.imaginary_magnitude, quarter.hermiticity, quarter.residual, quarter.iterations
    );
    assert!(
        quarter.converged,
        "a q = ¼ solve did not converge: {:?}",
        quarter.warnings
    );
    assert!(scale > 1.0e-3, "vacuous q = ¼ reference");
    // NON-VACUITY: without a genuinely complex phase this gate proves nothing.
    assert!(
        reference_imaginary > 1.0e-4,
        "the q = ¼ reference is real ({reference_imaginary:.3e}) — this fixture cannot see a \
         conjugation error"
    );
    assert!(
        quarter.imaginary_magnitude > 0.1 * reference_imaginary,
        "the DFPT D(¼) imaginary part vanished ({:.3e} against {reference_imaginary:.3e}): the \
         complex phase never reached the assembly",
        quarter.imaginary_magnitude
    );
    assert!(
        quarter.hermiticity <= 1.0e-9,
        "D(¼) is not Hermitian: {:.3e}",
        quarter.hermiticity
    );
    assert!(
        worst <= 1.0e-6,
        "the q = ¼ DFPT D(q) disagrees with the supercell folding by {worst:.3e} Eh/bohr² — at \
         phases ±i this is the phase convention itself"
    );

    // ---- gate 3: time reversal D(−q) = D(q)*, asserted on the raw matrices --
    let three_quarters = dynamical_matrix_q(&mut inputs, [0.75, 0.0, 0.0], &config).expect("D(¾)");
    let mut worst_tr = 0.0f64;
    for row in 0..quarter.real.nrows() {
        for column in 0..quarter.real.ncols() {
            worst_tr = worst_tr
                .max((three_quarters.real[(row, column)] - quarter.real[(row, column)]).abs());
            worst_tr = worst_tr
                .max((three_quarters.imag[(row, column)] + quarter.imag[(row, column)]).abs());
        }
    }
    eprintln!("GATE 3 time reversal: worst |D(−q) − D(q)*| = {worst_tr:.3e} Eh/bohr²");
    assert!(
        three_quarters.converged,
        "a q = ¾ solve did not converge: {:?}",
        three_quarters.warnings
    );
    assert!(
        worst_tr <= 1.0e-9,
        "time reversal is broken: {worst_tr:.3e} Eh/bohr² (the two q were assembled \
         independently; nothing conjugates one into the other)"
    );

    // ---- frequencies --------------------------------------------------------
    let mine = frequencies_cm(&quarter.mass_weighted(&primitive).expect("mass weighting"))
        .expect("DFPT frequencies");
    let theirs = frequencies_cm(
        &dynamical_matrix(&fc, &primitive, [0.25, 0.0, 0.0]).expect("reference D(¼)"),
    )
    .expect("reference frequencies");
    let gap = worst_frequency_gap(&mine, &theirs);
    eprintln!(
        "q = ¼: worst frequency gap {gap:.4} cm⁻¹ over {} branches (DFPT {:?})",
        mine.len(),
        mine.iter()
            .map(|f| (f * 10.0).round() / 10.0)
            .collect::<Vec<_>>()
    );
    assert!(gap <= 0.5, "q = ¼: frequency gap {gap:.4} cm⁻¹");
}

/// Typed refusals: an incommensurate `q` is Route A (incommensurate q), not a silently
/// rounded grid point, and the acoustic sum rule is a `q = 0` statement.
#[test]
fn off_grid_wavevectors_are_refused() {
    let calc = calculator();
    let primitive = lithium_hydride_chain();
    let replication = [2usize, 1, 1];
    let options = GeneratedScfOptions::default();
    let mut inputs = DynmatQInputs::build(&calc, &primitive, replication, &options)
        .expect("q-independent DFPT inputs");
    let error = dynamical_matrix_q(
        &mut inputs,
        [0.25, 0.0, 0.0],
        &ResponseSolverConfig::default(),
    )
    .expect_err("q = ¼ is incommensurate with [2,1,1]");
    eprintln!("incommensurate refusal: {error}");
    assert!(matches!(error, GxtbError::InvalidInput(_)));

    let error = fourier_force_constants(&inputs.frozen, [0.3, 0.0, 0.0])
        .expect_err("an off-grid Fourier transform");
    eprintln!("off-grid Fourier refusal: {error}");
    assert!(matches!(error, GxtbError::InvalidInput(_)));
}
