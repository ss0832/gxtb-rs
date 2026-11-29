// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Γ-point OPEN-SHELL (UHF) analytic Hessian: the per-ingredient measurements
//! behind the periodic open-shell route.
//!
//! The unrestricted relaxed Hessian
//! ([`crate::hessian::relaxed_total::relaxed_density_hessian_fd_fr_unrestricted`])
//! is assembled from three ingredients, each of which reads the periodic
//! machinery the closed-shell Γ Hessian already exercises:
//!
//! 1. the per-spin `F_R,a^s` columns
//!    ([`crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives`]),
//! 2. the coupled UCPHF kernel
//!    ([`crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply`]),
//! 3. the open-shell-routed frozen Hessian
//!    ([`crate::hessian::frozen_total::frozen_density_hessian_with_shared`]),
//!    whose spin-specific blocks are the spin polarization and the all-channel
//!    unrestricted unified exchange.
//!
//! Each ingredient gate below compares one ingredient against an independent
//! cell-preserving finite-difference reference on a COMPACT cell, where image
//! interactions are large, so a home-cell loop cannot hide; each also asserts
//! that the periodic quantity differs from the molecular one. No ingredient
//! needed a fix: the first measurement (before the public refusal
//! was lifted) already read at the FD-truncation level everywhere. The
//! acceptance gates then run the PUBLIC entry point: the compact cell against
//! the Richardson-extrapolated numerical Hessian (with the acoustic sum rule
//! and the convergence verdict), and the big-box limit against the molecular
//! Hessian.

use crate::calculator::GxtbCalculator;
use crate::hessian::cpscf_uhf::{
    SpinFockKernelAction, frozen_density_spin_focks_at, ucphf_analytic_kernel_apply,
};
use crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives;
use crate::hessian::frozen_row::displaced_preserving_cell;
use crate::hessian::numerical::numerical_hessian;
use crate::hessian::{HessianOptions, relaxed_total};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::{Atom, Molecule};
use crate::parameters::ParameterStore;
use crate::periodic::Lattice;
use crate::response::ResponseSolverConfig;

pub(super) fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// A slightly distorted NH2 radical (bohr), doublet: N–H 1.92 / 1.93 bohr,
/// H–N–H ~101°, off every symmetry element so no Hessian block vanishes by
/// symmetry.
fn nh2_atoms() -> Vec<Atom> {
    vec![
        Atom {
            atomic_number: 7,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [1.50, 0.05, 1.20],
        },
        Atom {
            atomic_number: 1,
            position: [-1.46, 0.10, 1.25],
        },
    ]
}

/// The COMPACT sheared cell (~7.5 bohr), modelled on the closed-shell
/// `coverage_probe` water cell: nearest image N–H contacts are ~5.5 bohr.
fn compact_cell() -> Lattice {
    Lattice::new([[7.5, 0.0, 0.0], [0.3, 7.6, 0.0], [-0.2, 0.25, 7.4]]).expect("compact cell")
}

fn radical(cell: Option<Lattice>) -> Molecule {
    let molecule = Molecule::with_charge_and_multiplicity(nh2_atoms(), 0, 2).expect("NH2 radical");
    match cell {
        Some(cell) => molecule.with_cell(cell),
        None => molecule,
    }
}

/// Full default physics with the analytic-Hessian SCF tolerances (a loosely
/// converged density feeds a residual straight into the response; see the
/// closed-shell `coverage_probe`).
fn tight_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

pub(super) fn max_abs_diff(a: &Matrix, b: &Matrix) -> f64 {
    let mut worst = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            let delta = (a[(i, j)] - b[(i, j)]).abs();
            // NaN-propagating: `f64::max` would silently drop a NaN delta.
            worst = if delta.is_nan() {
                f64::NAN
            } else {
                worst.max(delta)
            };
        }
    }
    worst
}

pub(super) fn frobenius_diff(a: &Matrix, b: &Matrix) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            let delta = a[(i, j)] - b[(i, j)];
            sum += delta * delta;
        }
    }
    sum.sqrt()
}

pub(super) fn max_abs(a: &Matrix) -> f64 {
    a.data()
        .iter()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()))
}

fn unrestricted_state(
    calc: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> GeneratedScfState {
    let generated = calc
        .generate_scf_state(molecule, options.clone())
        .expect("open-shell SCF state");
    assert!(
        generated.electronic_state.alpha_density.is_some()
            && generated.electronic_state.beta_density.is_some(),
        "the doublet must take the unrestricted path"
    );
    generated
}

/// ★ ACCEPTANCE GATE — the PUBLIC analytic Hessian on a compact OPEN-SHELL
/// cell (full default physics), covering the lift of the periodic open-shell
/// refusal in one fixture:
///
/// * (a) against the cell-preserving numerical Hessian, RICHARDSON-extrapolated
///   from `h = 5e-3, 2.5e-3`, `≤ 2e-5` Eh/bohr², with the extrapolation's
///   premise ARBITRATED rather than assumed: the successive-difference ratio
///   `|D(1e-2) − D(5e-3)| / |D(5e-3) − D(2.5e-3)|` must lie in `[3.5, 4.5]`
///   (O(h²) regime) in both the max and the Frobenius norm;
/// * (c) the acoustic sum rule `Σ_B H[(A,α),(B,β)] = 0` `≤ 1e-6`, reference
///   free, so an error shared by the analytic Hessian and its FD reference
///   cannot cancel here;
/// * (d) the design §2.2 verdict: converged, no warnings, `Provenance::Analytic`
///   — exactly what the closed-shell periodic Hessian reports for the same
///   option set, because both come from the same `ResponseReport` — and an
///   artificially capped UCPHF (one iteration) reaching the report as
///   `converged = false`, one warning per coordinate, `Provenance::Unconverged`;
/// * non-vacuity: the periodic Hessian differs from the SAME radical's
///   molecular analytic Hessian by far more than the gate, so the cell is
///   exercising image interactions rather than reproducing the molecule.
///
/// Measured (before the lift, on the direct
/// `relaxed_density_hessian_fd_fr_unrestricted` call): relaxed vs Richardson
/// `4.85e-7` (single step `5.55e-6`), regime ratio `3.750` (max) / `3.784`
/// (Frobenius), frozen-only `1.04e-1`, raw antisymmetry `2.5e-12` against
/// `|H|_max 0.51`, ASR `1.1e-8`, periodic-vs-molecular contrast `3.0e-2`.
#[test]
fn open_shell_cell_analytic_hessian_matches_richardson_finite_difference() {
    use crate::response::perturbation::Provenance;
    let calc = calculator();
    let options = tight_options();
    let crystal = radical(Some(compact_cell()));
    let nat = crystal.len();
    let ndof = 3 * nat;

    let started = std::time::Instant::now();
    let report = crate::hessian::analytic_hessian_report(&calc, &crystal, &options)
        .expect("the public analytic Hessian accepts an open-shell periodic cell");
    eprintln!(
        "UHFPBC_GATE analytic Hessian wall time {:.2?}",
        started.elapsed()
    );
    // (d) the clean verdict.
    assert!(report.converged, "{:?}", report.warnings);
    // Default EEQ periodic frozen rows and Fock derivatives are analytic.
    assert!(
        matches!(report.provenance, Provenance::Analytic),
        "{:?}",
        report.provenance
    );
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    assert!(report.cartesian.data().iter().all(|v| v.is_finite()));
    let scale = max_abs(&report.cartesian);
    assert!(scale > 1.0e-2, "|H|_max {scale:.3e} is vacuous");
    // Assert, do not symmetrize: the pre-symmetrization defect of the Scheme-A
    // assembly (the same relative bound the smeared gate carries).
    assert!(
        report.antisymmetry <= 1.0e-8 * scale,
        "raw open-shell periodic Hessian antisymmetry {:.3e} against |H|_max {scale:.3e}",
        report.antisymmetry
    );

    // (a) Richardson reference with regime arbitration.
    let fd_at = |step: f64| {
        numerical_hessian(
            &calc,
            &crystal,
            &options,
            &HessianOptions {
                step_bohr: step,
                ..Default::default()
            },
        )
        .expect("cell-preserving numerical Hessian")
    };
    let d_2h = fd_at(1.0e-2);
    let d_h = fd_at(5.0e-3);
    let d_half = fd_at(2.5e-3);
    let ratio_max = max_abs_diff(&d_2h, &d_h) / max_abs_diff(&d_h, &d_half);
    let ratio_fro = frobenius_diff(&d_2h, &d_h) / frobenius_diff(&d_h, &d_half);
    let mut richardson = d_half.scaled(4.0 / 3.0);
    richardson
        .add_scaled_assign(&d_h, -1.0 / 3.0)
        .expect("richardson");
    let dev = max_abs_diff(&report.cartesian, &richardson);
    let dev_single = max_abs_diff(&report.cartesian, &d_h);

    // (c) acoustic sum rule.
    let mut asr = 0.0_f64;
    for row in 0..ndof {
        for beta in 0..3 {
            let sum: f64 = (0..nat)
                .map(|atom| report.cartesian[(row, 3 * atom + beta)])
                .sum();
            asr = if sum.is_nan() {
                f64::NAN
            } else {
                asr.max(sum.abs())
            };
        }
    }

    // Non-vacuity: the same radical without a cell, same public entry.
    let molecular = crate::hessian::analytic_hessian_report(&calc, &radical(None), &options)
        .expect("molecular open-shell analytic Hessian");
    let contrast = max_abs_diff(&report.cartesian, &molecular.cartesian);

    eprintln!(
        "UHFPBC_GATE relaxed vs Richardson {dev:.3e} (single step 5e-3 {dev_single:.3e}); regime \
         ratio max {ratio_max:.3} / Frobenius {ratio_fro:.3}; ASR {asr:.3e}; raw antisymmetry \
         {:.3e}; |H|_max {scale:.3e}; periodic-vs-molecular contrast {contrast:.3e}",
        report.antisymmetry
    );
    for (label, ratio) in [("max-norm", ratio_max), ("Frobenius", ratio_fro)] {
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the numerical reference is not in its O(h^2) regime ({label} ratio {ratio:.3}); \
             the Richardson extrapolation would be meaningless"
        );
    }
    assert!(
        contrast > 2.0e-5,
        "the compact cell reproduces the molecular Hessian to {contrast:.3e}: the gate below \
         would not see a home-cell defect"
    );
    assert!(
        dev <= 2.0e-5,
        "open-shell periodic analytic Hessian vs Richardson FD: {dev:.3e} Eh/bohr^2"
    );
    assert!(
        asr <= 1.0e-6,
        "open-shell periodic acoustic sum rule violated: {asr:.3e} Eh/bohr^2"
    );

    // (d) the unconverged verdict reaches the public report.
    let capped = crate::hessian::analytic_hessian_report_with_solver(
        &calc,
        &crystal,
        &options,
        &ResponseSolverConfig {
            max_iterations: 1,
            ..ResponseSolverConfig::default()
        },
    )
    .expect("an unconverged-but-finite Hessian is returned, not an error");
    assert!(
        !capped.converged,
        "a one-iteration UCPHF reported convergence"
    );
    assert!(
        matches!(capped.provenance, Provenance::Unconverged { .. }),
        "{:?}",
        capped.provenance
    );
    // All periodic frozen rows (the periodic finite-difference rows) and F_R rows (the periodic AES F_R) are analytic.
    // Capping UCPHF changes convergence, not the derivative provenance:
    // exactly `ndof` solver warnings, with no finite-difference warnings.
    let (provenance_lines, cpscf): (Vec<&String>, Vec<&String>) = capped
        .warnings
        .iter()
        .partition(|line| line.contains("WARNING [provenance] periodic"));
    let a4 = provenance_lines
        .iter()
        .filter(|line| line.contains("WARNING [provenance] periodic AES"))
        .count();
    assert_eq!(
        a4, 0,
        "the periodic AES F_R rows are closed: {:?}",
        capped.warnings
    );
    assert_eq!(
        provenance_lines.len(),
        0,
        "analytic frozen rows must not report finite-difference provenance: {:?}",
        capped.warnings
    );
    assert_eq!(cpscf.len(), ndof, "{:?}", capped.warnings);
    for line in cpscf {
        assert!(
            line.starts_with(crate::response::solver::WARNING_PREFIX)
                && line.contains("converged = false"),
            "{line}"
        );
    }
    assert!(capped.cartesian.data().iter().all(|v| v.is_finite()));
    assert!(
        max_abs_diff(&capped.cartesian, &report.cartesian) > 1.0e-6,
        "one UCPHF iteration reproduced the converged Hessian; the verdict is untested"
    );
}

/// INGREDIENT GATE (a): the analytic per-spin `F_R,a^s` columns vs the
/// central difference of the periodic per-spin frozen-density Fock oracle
/// ([`frozen_density_spin_focks_at`]) over cell-preserving displacements, all
/// `3N` coordinates, both spins.
///
/// Measured: worst `6.26e-8` (coordinate 3) against max `|F_R|`
/// `0.22` — the `h = 1e-3` truncation of the oracle difference. The bound
/// `5e-7` is the molecular sibling's (`cpscf_uhf::tests::
/// analytic_spin_fock_geometry_matches_oracle_fd`). Non-vacuity: the periodic
/// columns differ from the same radical's MOLECULAR columns by far more.
#[test]
fn open_shell_cell_spin_fock_geometry_matches_oracle_fd() {
    let calc = calculator();
    let options = tight_options();
    let crystal = radical(Some(compact_cell()));
    let ndof = 3 * crystal.len();
    let generated = unrestricted_state(&calc, &crystal, &options);
    let state = &generated.electronic_state;
    let pa = state.alpha_density.clone().expect("alpha density");
    let pb = state.beta_density.clone().expect("beta density");
    let h = 1.0e-3;
    let mut worst = (0.0_f64, 0usize);
    let mut scale = 0.0_f64;
    for coordinate in 0..ndof {
        let (analytic_alpha, analytic_beta) = analytic_spin_fock_geometry_derivatives(
            &calc, &crystal, &options, &generated, &pa, &pb, coordinate,
        )
        .expect("analytic spin F_R");
        let displaced = |delta: f64| {
            let shifted = displaced_preserving_cell(&crystal, coordinate, delta).expect("shift");
            let mut state = calc
                .generate_scf_state(&shifted, options.clone())
                .expect("displaced state");
            frozen_density_spin_focks_at(&mut state, &pa, &pb).expect("spin Fock oracle")
        };
        let (fa_plus, fb_plus) = displaced(h);
        let (fa_minus, fb_minus) = displaced(-h);
        let mut fd_alpha = fa_plus.sub(&fa_minus).expect("fd").scaled(1.0 / (2.0 * h));
        fd_alpha.symmetrize();
        let mut fd_beta = fb_plus.sub(&fb_minus).expect("fd").scaled(1.0 / (2.0 * h));
        fd_beta.symmetrize();
        let da = max_abs_diff(&analytic_alpha, &fd_alpha);
        let db = max_abs_diff(&analytic_beta, &fd_beta);
        scale = scale.max(max_abs(&fd_alpha)).max(max_abs(&fd_beta));
        eprintln!("UHFPBC_FR coordinate {coordinate}: alpha {da:.3e}, beta {db:.3e}");
        let local = if da.is_nan() || db.is_nan() {
            f64::NAN
        } else {
            da.max(db)
        };
        if local.is_nan() || local > worst.0 {
            worst = (local, coordinate);
        }
    }
    // Non-vacuity: the same columns on the radical WITHOUT a cell.
    let molecule = radical(None);
    let molecular_state = unrestricted_state(&calc, &molecule, &options);
    let mpa = molecular_state
        .electronic_state
        .alpha_density
        .clone()
        .expect("alpha");
    let mpb = molecular_state
        .electronic_state
        .beta_density
        .clone()
        .expect("beta");
    let mut contrast = 0.0_f64;
    for coordinate in 0..ndof {
        let (periodic_alpha, _) = analytic_spin_fock_geometry_derivatives(
            &calc, &crystal, &options, &generated, &pa, &pb, coordinate,
        )
        .expect("periodic spin F_R");
        let (molecular_alpha, _) = analytic_spin_fock_geometry_derivatives(
            &calc,
            &molecule,
            &options,
            &molecular_state,
            &mpa,
            &mpb,
            coordinate,
        )
        .expect("molecular spin F_R");
        contrast = contrast.max(max_abs_diff(&periodic_alpha, &molecular_alpha));
    }
    eprintln!(
        "UHFPBC_FR worst |analytic - FD| = {:.3e} (coordinate {}), max |F_R| {scale:.3e}, \
         periodic-vs-molecular contrast {contrast:.3e}",
        worst.0, worst.1
    );
    assert!(scale > 1.0e-2, "F_R reference vacuous: {scale:.3e}");
    assert!(
        contrast > 1.0e-4,
        "the periodic F_R columns reproduce the molecular ones ({contrast:.3e}); the cell \
         does not exercise the image sums"
    );
    assert!(
        worst.0 <= 5.0e-7,
        "periodic per-spin F_R vs the cell-preserving oracle FD: {:.3e} (coordinate {})",
        worst.0,
        worst.1
    );
}

/// INGREDIENT GATE (b): the analytic coupled UCPHF kernel vs the density-space
/// central difference of the periodic per-spin Fock builder
/// ([`SpinFockKernelAction`]), with DIFFERENT alpha/beta perturbations so the
/// total-density, per-spin exchange and magnetization channels are all
/// exercised.
///
/// Measured: `1.18e-12` (alpha) / `1.33e-12` (beta) against max
/// `|K|` `6.7e-2`. Non-vacuity: the same perturbation through the MOLECULAR
/// radical's kernel gives a different action.
#[test]
fn open_shell_cell_ucphf_kernel_matches_fd_action() {
    let calc = calculator();
    let options = tight_options();
    let crystal = radical(Some(compact_cell()));
    let mut generated = unrestricted_state(&calc, &crystal, &options);
    let pa = generated
        .electronic_state
        .alpha_density
        .clone()
        .expect("alpha");
    let pb = generated
        .electronic_state
        .beta_density
        .clone()
        .expect("beta");
    let n = pa.nrows();
    let trial = |seed: usize| {
        let mut delta = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let v = (((i * 7 + j * 13 + seed) % 17) as f64 - 8.0) * 1.0e-2;
                delta[(i, j)] = v;
                delta[(j, i)] = v;
            }
        }
        delta
    };
    let da = trial(3);
    let db = trial(11);
    let snapshot = generated.electronic_state.clone();
    let (analytic_alpha, analytic_beta) = ucphf_analytic_kernel_apply(
        &snapshot,
        &mut generated.scc_potential,
        &options,
        &pa,
        &pb,
        &da,
        &db,
    )
    .expect("analytic coupled kernel");
    let (fd_alpha, fd_beta) = SpinFockKernelAction::new(&mut generated.scc_potential)
        .apply(&pa, &pb, &da, &db)
        .expect("FD coupled kernel");
    let molecule = radical(None);
    let mut molecular_state = unrestricted_state(&calc, &molecule, &options);
    let mpa = molecular_state
        .electronic_state
        .alpha_density
        .clone()
        .expect("alpha");
    let mpb = molecular_state
        .electronic_state
        .beta_density
        .clone()
        .expect("beta");
    let molecular_snapshot = molecular_state.electronic_state.clone();
    let (molecular_alpha, _) = ucphf_analytic_kernel_apply(
        &molecular_snapshot,
        &mut molecular_state.scc_potential,
        &options,
        &mpa,
        &mpb,
        &da,
        &db,
    )
    .expect("molecular coupled kernel");
    let diff_alpha = max_abs_diff(&analytic_alpha, &fd_alpha);
    let diff_beta = max_abs_diff(&analytic_beta, &fd_beta);
    let scale = max_abs(&fd_alpha).max(max_abs(&fd_beta));
    let contrast = max_abs_diff(&analytic_alpha, &molecular_alpha);
    eprintln!(
        "UHFPBC_KERNEL alpha {diff_alpha:.3e}, beta {diff_beta:.3e} (max |K| {scale:.3e}); \
         periodic-vs-molecular contrast {contrast:.3e}"
    );
    assert!(scale > 1.0e-3, "kernel action vacuous: {scale:.3e}");
    assert!(
        contrast > 1.0e-4,
        "the periodic kernel action equals the molecular one ({contrast:.3e})"
    );
    assert!(
        diff_alpha <= 1.0e-9 && diff_beta <= 1.0e-9,
        "periodic coupled UCPHF kernel vs FD action: {diff_alpha:.3e} / {diff_beta:.3e}"
    );
}

/// INGREDIENT GATE (c) + PROVENANCE CENSUS: the spin-specific frozen blocks
/// vs the cell-preserving central difference of their own analytic
/// frozen-(Pα, Pβ) gradient rows — the unrestricted unified exchange
/// ([`crate::hessian::frozen_bocorr_molecular::unified_exchange_uhf_frozen_gradient_row`])
/// and the spin polarization `½ mᵀ W_spin m` with `m = pop(Pα − Pβ, S(R))`.
/// The spin-free blocks are the closed-shell periodic assemblers at the total
/// density, gated by the closed-shell periodic suite.
///
/// Measured: UHF exchange block `1.40e-7` against max `|block|`
/// `0.135` (the `h = 1e-3` row-difference truncation), spin polarization
/// `3.3e-10` against `6.7e-4`.
///
/// The default-EEQ open-shell census inherits analytic periodic frozen
/// blocks, including ACP/H0/AES and the two spin-specific terms.
#[test]
fn open_shell_cell_frozen_blocks_match_row_fd_and_inherit_the_closed_shell_provenance() {
    use crate::response::perturbation::Provenance;
    /// The closed-shell census's cell-routed rows (kept in step with
    /// `frozen_term_provenance_matches_the_routing`).
    const CELL_ROUTED: [&str; 3] = [
        "AES multipole",
        "ACP projector",
        "H0 anisotropy (dipole-field)",
    ];
    const SPIN_ROWS: [&str; 2] = ["spin polarization", "unified exchange (UHF, all channels)"];
    const CLOSED_SHELL_ONLY: [&str; 3] = [
        "MFX exchange",
        "MFX bond-order correction (BOCORR)",
        "unified exchange lambda+ri channel",
    ];
    let calc = calculator();
    let options = tight_options();
    let crystal = radical(Some(compact_cell()));
    let nat = crystal.len();
    let ndof = 3 * nat;
    let generated = unrestricted_state(&calc, &crystal, &options);
    let state = &generated.electronic_state;
    let pa = state.alpha_density.clone().expect("alpha");
    let pb = state.beta_density.clone().expect("beta");
    let mut total = pa.clone();
    total.add_assign(&pb).expect("total");
    let mut spin_density = pa.clone();
    spin_density
        .add_scaled_assign(&pb, -1.0)
        .expect("spin density");

    let step = 1.0e-3;
    let frozen = crate::hessian::frozen_total::frozen_density_hessian(
        &calc, &crystal, &options, state, step,
    )
    .expect("frozen Hessian");
    let exchange_block_of = |result: &crate::hessian::FrozenDensityHessian| {
        result
            .term_matrices
            .iter()
            .find(|(name, _)| *name == "unified exchange (UHF, all channels)")
            .map(|(_, block)| block.clone())
            .expect("UHF exchange block present")
    };
    let exchange_block = exchange_block_of(&frozen);

    // --- Provenance census ------------------------------------------------
    assert!(
        frozen.unrestricted,
        "the doublet cell must route open-shell"
    );
    for name in CELL_ROUTED.iter().chain(SPIN_ROWS.iter()) {
        assert!(
            frozen.included_terms().any(|t| t.name == *name),
            "the open-shell periodic status map has no included {name:?} row"
        );
    }
    for name in CLOSED_SHELL_ONLY {
        assert!(
            !frozen.terms.iter().any(|t| t.name == name),
            "the open-shell periodic map carries the closed-shell-only row {name:?}"
        );
    }
    for term in frozen.included_terms() {
        assert!(
            matches!(term.provenance, Provenance::Analytic),
            "open-shell periodic row {:?}: {:?}",
            term.name,
            term.provenance
        );
    }

    // Spin polarization block, rebuilt with the frozen assembler's inputs.
    let spin_moments = state.spin_moments.clone().expect("spin moments");
    let coupling = state.spin_coupling.clone().expect("spin coupling");
    let nshell = spin_moments.len();
    let mut spin_block = Matrix::zeros(ndof, ndof);
    {
        let context = crate::hessian::overlap::RawOverlapHessianContext::build(
            calc.parameters(),
            &crystal,
            &options,
            1.0e-3,
        )
        .expect("context");
        let ao_shell = context.ao_shell();
        let d2m: Vec<Vec<Vec<f64>>> = (0..nshell)
            .map(|sh| {
                let mut mask = Matrix::zeros(pa.nrows(), pa.nrows());
                for mu in 0..pa.nrows() {
                    if ao_shell[mu] == sh {
                        for nu in 0..pa.nrows() {
                            mask[(mu, nu)] = spin_density[(mu, nu)];
                        }
                    }
                }
                let m = context.contract(&mask).expect("contract");
                (0..ndof)
                    .map(|a| (0..ndof).map(|b| m[(a, b)]).collect())
                    .collect()
            })
            .collect();
        crate::hessian::energy_response::add_spin_polarization_hessian(
            &mut spin_block,
            &spin_moments,
            state.spin_moment_derivatives.as_ref().expect("dm/dR"),
            Some(&d2m),
            &coupling,
            nat,
        )
        .expect("spin block");
    }

    // Reference quantities for the rows.
    let potential = &generated.scc_potential;
    let ao_shell_ref = state.h0_ao_shell.clone().expect("h0 ao shell");
    let q_ref = state.charge_shell_charges.clone().expect("shell charges");
    let overlap = state.overlap.clone().expect("overlap");
    let sp = overlap.mul(&total).expect("SP");
    let mut pop_ref = vec![0.0; q_ref.len()];
    for mu in 0..overlap.nrows() {
        pop_ref[ao_shell_ref[mu]] += sp[(mu, mu)];
    }
    let spin_ao_shell = potential.ao_shell.clone();
    let reference_m = crate::scf::mulliken_shell_populations(
        &spin_density,
        &potential.overlap,
        &spin_ao_shell,
        nshell,
    )
    .expect("reference m");
    let moment_consistency = spin_moments
        .iter()
        .zip(&reference_m)
        .fold(0.0_f64, |w, (a, b)| {
            let delta = (a - b).abs();
            if delta.is_nan() {
                f64::NAN
            } else {
                w.max(delta)
            }
        });
    eprintln!(
        "UHFPBC_FROZEN spin moments consistency |m(state) - pop(Pa-Pb,S)| = \
         {moment_consistency:.3e}"
    );
    // The row below rebuilds m from (Pα − Pβ, S); it is only the frozen
    // block's own functional if that reproduces the state's moments.
    assert!(moment_consistency <= 1.0e-12, "{moment_consistency:.3e}");
    let w_sym = |l: usize, lp: usize| 0.5 * (coupling[l * nshell + lp] + coupling[lp * nshell + l]);
    let spin_row = |displaced: &GeneratedScfState| -> Vec<f64> {
        let dstate = &displaced.electronic_state;
        let s = dstate.overlap.as_ref().expect("overlap");
        let m = crate::scf::mulliken_shell_populations(&spin_density, s, &spin_ao_shell, nshell)
            .expect("m");
        let wm: Vec<f64> = (0..nshell)
            .map(|l| (0..nshell).map(|lp| w_sym(l, lp) * m[lp]).sum())
            .collect();
        let ds = dstate.overlap_derivatives.as_ref().expect("dS");
        (0..ndof)
            .map(|a| {
                let dm = crate::scf::mulliken_shell_populations(
                    &spin_density,
                    &ds[a],
                    &spin_ao_shell,
                    nshell,
                )
                .expect("dm");
                (0..nshell).map(|l| dm[l] * wm[l]).sum()
            })
            .collect()
    };

    let h = 1.0e-3;
    let mut exchange_fd = Matrix::zeros(ndof, ndof);
    let mut spin_fd = Matrix::zeros(ndof, ndof);
    for b in 0..ndof {
        let plus = calc
            .generate_scf_state(
                &displaced_preserving_cell(&crystal, b, h).expect("shift"),
                options.clone(),
            )
            .expect("plus");
        let minus = calc
            .generate_scf_state(
                &displaced_preserving_cell(&crystal, b, -h).expect("shift"),
                options.clone(),
            )
            .expect("minus");
        let x_plus =
            crate::hessian::frozen_bocorr_molecular::unified_exchange_uhf_frozen_gradient_row(
                &plus, &pa, &pb, &q_ref, &pop_ref,
            )
            .expect("row +");
        let x_minus =
            crate::hessian::frozen_bocorr_molecular::unified_exchange_uhf_frozen_gradient_row(
                &minus, &pa, &pb, &q_ref, &pop_ref,
            )
            .expect("row -");
        let s_plus = spin_row(&plus);
        let s_minus = spin_row(&minus);
        for a in 0..ndof {
            exchange_fd[(a, b)] = (x_plus[a] - x_minus[a]) / (2.0 * h);
            spin_fd[(a, b)] = (s_plus[a] - s_minus[a]) / (2.0 * h);
        }
    }
    // Non-vacuity: the same block of the radical WITHOUT a cell.
    let molecule = radical(None);
    let molecular_state = unrestricted_state(&calc, &molecule, &options);
    let molecular_frozen = crate::hessian::frozen_total::frozen_density_hessian(
        &calc,
        &molecule,
        &options,
        &molecular_state.electronic_state,
        step,
    )
    .expect("molecular frozen Hessian");
    let contrast = max_abs_diff(&exchange_block, &exchange_block_of(&molecular_frozen));

    let exchange_dev = max_abs_diff(&exchange_block, &exchange_fd);
    let exchange_scale = max_abs(&exchange_block);
    let spin_dev = max_abs_diff(&spin_block, &spin_fd);
    let spin_scale = max_abs(&spin_block);
    eprintln!(
        "UHFPBC_FROZEN UHF exchange block vs row FD {exchange_dev:.3e} (max |block| \
         {exchange_scale:.3e}, periodic-vs-molecular contrast {contrast:.3e}); spin polarization \
         block vs row FD {spin_dev:.3e} (max |block| {spin_scale:.3e})"
    );
    assert!(exchange_scale > 1.0e-2 && spin_scale > 1.0e-4);
    assert!(
        contrast > 1.0e-4,
        "the periodic UHF exchange block equals the molecular one ({contrast:.3e})"
    );
    assert!(
        exchange_dev <= 1.0e-6,
        "periodic UHF unified-exchange frozen block vs its row FD: {exchange_dev:.3e}"
    );
    assert!(
        spin_dev <= 1.0e-8,
        "periodic spin-polarization frozen block vs its row FD: {spin_dev:.3e}"
    );
}

/// CONSUMER GATE: the per-spin nuclear first-order legs of the 2n+1
/// assemblies ([`crate::response::assembly_2np1::nuclear_first_order_legs_unrestricted`])
/// on the compact cell — the coupled first-order spin densities `P^{R,σ}`
/// against the cell-preserving central difference of the CONVERGED spin
/// densities, all `3N` coordinates, both spins.
///
/// Measured: worst `5.19e-7` against max `|dP_σ/dR|` `0.53` (the
/// `h = 1e-3` truncation), every solve converged (max residual `9.6e-11`).
#[test]
fn open_shell_cell_nuclear_legs_match_converged_spin_density_fd() {
    let calc = calculator();
    let options = tight_options();
    let crystal = radical(Some(compact_cell()));
    let ndof = 3 * crystal.len();
    let mut generated = unrestricted_state(&calc, &crystal, &options);
    let state = &generated.electronic_state;
    let system = crate::hessian::cpscf_uhf::UcphfSystem::from_converged(
        state.alpha_fock.as_ref().expect("alpha Fock"),
        state.beta_fock.as_ref().expect("beta Fock"),
        state.overlap.as_ref().expect("overlap"),
        state.alpha_electron_count.expect("alpha electrons"),
        state.beta_electron_count.expect("beta electrons"),
    )
    .expect("UCPHF system");
    let response_system =
        crate::response::solver::ResponseSystem::molecular_unrestricted(&system).expect("system");
    let ([alpha_legs, beta_legs], status) =
        crate::response::assembly_2np1::nuclear_first_order_legs_unrestricted(
            &calc,
            &crystal,
            &options,
            &mut generated,
            &system,
            &response_system,
            &ResponseSolverConfig::default(),
        )
        .expect("periodic unrestricted nuclear legs");
    let h = 1.0e-3;
    let mut worst = 0.0_f64;
    let mut scale = 0.0_f64;
    for coordinate in 0..ndof {
        let displaced = |delta: f64| {
            calc.generate_scf_state(
                &displaced_preserving_cell(&crystal, coordinate, delta).expect("shift"),
                options.clone(),
            )
            .expect("displaced state")
        };
        let plus = displaced(h);
        let minus = displaced(-h);
        for (legs, pick) in [(&alpha_legs, 0usize), (&beta_legs, 1usize)] {
            let density = |g: &GeneratedScfState| {
                if pick == 0 {
                    g.electronic_state.alpha_density.clone().expect("alpha")
                } else {
                    g.electronic_state.beta_density.clone().expect("beta")
                }
            };
            let fd = density(&plus)
                .sub(&density(&minus))
                .expect("fd")
                .scaled(1.0 / (2.0 * h));
            scale = scale.max(max_abs(&fd));
            let delta = max_abs_diff(&legs[coordinate].density, &fd);
            worst = if delta.is_nan() {
                f64::NAN
            } else {
                worst.max(delta)
            };
        }
    }
    eprintln!(
        "UHFPBC_LEGS worst |P^(R,s) - dP_s/dR (FD)| = {worst:.3e} (max |dP/dR| {scale:.3e}); \
         converged {}, max residual {:.3e}",
        status.converged, status.max_residual
    );
    assert!(status.converged, "max residual {:.3e}", status.max_residual);
    assert!(scale > 1.0e-2, "density response vacuous: {scale:.3e}");
    assert!(
        worst <= 5.0e-6,
        "periodic open-shell nuclear legs vs converged spin-density FD: {worst:.3e}"
    );
}

/// PROBE (Fermi-smeared open-shell cell): the open-shell metallic DFPT branch of the
/// unrestricted relaxed Hessian on the compact cell at 20000 K, against the
/// Richardson-extrapolated cell-preserving numerical Hessian at the same
/// temperature, with the integer-filling Hessian as the non-vacuity contrast.
///
/// Measured (the reason the periodic open-shell lift does NOT add a
/// smeared refusal): relaxed vs Richardson `3.6e-7` (Frobenius regime ratio
/// `3.903`), converged, raw antisymmetry `2.3e-11`, `|H(20000 K) − H(integer)|`
/// `3.2e-2`. A probe, not a gate: the fixture is a gapped radical, so it does
/// not assert that the filling is genuinely fractional, and the falsifier /
/// per-spin `δμ` legs of a smeared acceptance gate are not measured here.
#[test]
#[ignore = "probe for the smeared open-shell periodic route; run with --ignored"]
fn open_shell_cell_smeared_hessian_probe() {
    let calc = calculator();
    let mut options = tight_options();
    options.scf.electronic_kt = Some(20000.0 * crate::scf::KT_PER_KELVIN);
    let crystal = radical(Some(compact_cell()));
    let mut generated = unrestricted_state(&calc, &crystal, &options);
    let hot = relaxed_total::relaxed_density_hessian_fd_fr_unrestricted(
        &calc,
        &crystal,
        &options,
        &mut generated,
        1.0e-3,
        1.0e-3,
        &ResponseSolverConfig::default(),
    )
    .expect("smeared periodic unrestricted Hessian");
    let fd_at = |step: f64| {
        numerical_hessian(
            &calc,
            &crystal,
            &options,
            &HessianOptions {
                step_bohr: step,
                ..Default::default()
            },
        )
        .expect("numerical Hessian")
    };
    let d_2h = fd_at(1.0e-2);
    let d_h = fd_at(5.0e-3);
    let d_half = fd_at(2.5e-3);
    let ratio = frobenius_diff(&d_2h, &d_h) / frobenius_diff(&d_h, &d_half);
    let mut richardson = d_half.scaled(4.0 / 3.0);
    richardson
        .add_scaled_assign(&d_h, -1.0 / 3.0)
        .expect("richardson");
    let cold_options = tight_options();
    let mut cold_state = unrestricted_state(&calc, &crystal, &cold_options);
    let cold = relaxed_total::relaxed_density_hessian_fd_fr_unrestricted(
        &calc,
        &crystal,
        &cold_options,
        &mut cold_state,
        1.0e-3,
        1.0e-3,
        &ResponseSolverConfig::default(),
    )
    .expect("integer periodic unrestricted Hessian");
    eprintln!(
        "UHFPBC_SMEARED relaxed vs Richardson {:.3e} (Frobenius regime ratio {ratio:.3}), \
         converged {}, raw antisymmetry {:.3e}, |H(20000 K) - H(integer)| {:.3e}",
        max_abs_diff(&hot.matrix, &richardson),
        hot.converged,
        hot.antisymmetry,
        max_abs_diff(&hot.matrix, &cold.matrix)
    );
}

/// ★ ACCEPTANCE GATE (b) — the BIG-BOX limit of the public open-shell periodic
/// analytic Hessian against the MOLECULAR unrestricted analytic Hessian.
///
/// # Why the comparison is extrapolated in `L`
///
/// NH2 carries a permanent dipole, so a Γ-point box keeps a PHYSICAL image
/// curvature `~ (dμ/dR)²/L³` (plus the tin-foil `(4π/3V) q_i q_j` term, also
/// `1/L³`). Measured on the public route's direct assembly:
/// `|H_box − H_mol|` = `6.807e-5` (L = 30), `2.017e-5` (L = 45), `8.519e-6`
/// (L = 60) Eh/bohr² — successive ratios `3.375` and `2.368` against the pure
/// `(L₂/L₁)³` values `3.375` and `2.370`. A raw 30-bohr comparison therefore
/// cannot reach `1e-6` for ANY correct implementation (the closed-shell water
/// sibling in `tests/pbc_hessian.rs` records `5.8e-5` at L = 30 for the same
/// reason), and loosening the bound would stop it seeing a defect of that size.
///
/// The gate instead (i) ARBITRATES the tail: both successive difference ratios
/// must lie within `±12.5%` of `(L₂/L₁)³` — the same relative window as the
/// Richardson `[3.5, 4.5]` around 4 — which a defect that does not decay with
/// the box would break; and (ii) removes the arbitrated `C/L³` leading term by
/// the element-wise two-box extrapolant `(L₂³ H(L₂) − L₁³ H(L₁)) / (L₂³ − L₁³)`
/// from the two largest boxes, which must match the molecular Hessian to
/// `≤ 1e-6` Eh/bohr².
#[test]
fn open_shell_big_box_limit_matches_the_molecular_hessian() {
    let calc = calculator();
    let options = tight_options();
    let hessian_of = |molecule: &Molecule| {
        let report = crate::hessian::analytic_hessian_report(&calc, molecule, &options)
            .expect("open-shell analytic Hessian");
        assert!(report.converged, "{:?}", report.warnings);
        report.cartesian
    };
    let molecular = hessian_of(&radical(None));
    let edges = [30.0_f64, 45.0, 60.0];
    let boxed: Vec<Matrix> = edges
        .iter()
        .map(|&edge| {
            let cell = Lattice::new([[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]])
                .expect("cubic box");
            hessian_of(&radical(Some(cell)))
        })
        .collect();
    let gaps: Vec<f64> = boxed
        .iter()
        .map(|matrix| max_abs_diff(matrix, &molecular))
        .collect();
    let (l1, l2) = (edges[1], edges[2]);
    let (w1, w2) = (l1.powi(3), l2.powi(3));
    let mut extrapolated = boxed[2].scaled(w2 / (w2 - w1));
    extrapolated
        .add_scaled_assign(&boxed[1], -w1 / (w2 - w1))
        .expect("extrapolant");
    let limit = max_abs_diff(&extrapolated, &molecular);
    eprintln!(
        "UHFPBC_BIGBOX |H_box - H_mol| = {:.3e} (L=30), {:.3e} (L=45), {:.3e} (L=60); \
         1/L^3-extrapolated (45, 60) vs molecular {limit:.3e}",
        gaps[0], gaps[1], gaps[2]
    );
    for pair in 0..2 {
        let expected = (edges[pair + 1] / edges[pair]).powi(3);
        let ratio = gaps[pair] / gaps[pair + 1];
        eprintln!(
            "UHFPBC_BIGBOX tail ratio L={} -> L={}: {ratio:.4} (pure 1/L^3: {expected:.4})",
            edges[pair],
            edges[pair + 1]
        );
        assert!(
            (0.875 * expected..=1.125 * expected).contains(&ratio),
            "the periodic-minus-molecular gap does not decay as 1/L^3 between L = {} and {} \
             (ratio {ratio:.4}, expected {expected:.4}): something other than the image tail",
            edges[pair],
            edges[pair + 1]
        );
    }
    // Non-vacuity: the tail being removed is resolvably larger than the bound.
    assert!(
        gaps[0] > 1.0e-5,
        "the L = 30 tail {:.3e} is vacuous",
        gaps[0]
    );
    assert!(
        limit <= 1.0e-6,
        "the 1/L^3-extrapolated open-shell box Hessian misses the molecular one by {limit:.3e}"
    );
}
