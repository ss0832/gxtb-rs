// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic second-derivative gates (the foundation work).
//!
//! Prior to v0.4.0 the Hessian path had no periodic guard at all: the
//! numerical Hessian rebuilt each displaced molecule WITHOUT the cell
//! (silently returning a molecular-cluster Hessian for a crystal), and the
//! analytic Hessian mixed a periodic SCF density with molecular geometric
//! second derivatives. These gates pin the fixed behaviour:
//!  - the numerical Hessian preserves the cell, so it differentiates the
//!    analytic PERIODIC gradient (big-box molecular limit + acoustic sum
//!    rule below),
//!  - IR/Raman still refuse periodic cells (the position operator is
//!    ill-defined under PBC — a physics limit, not a wiring gap),
//!  - the analytic Hessian ACCEPTS a closed-shell periodic cell as of the periodic Γ Hessian work,
//!    and an open-shell one since the Γ UCPHF route was gated. The Stage-0
//!    rejection test that used to live here was inverted when the periodic Γ
//!    Hessian landed, and its open-shell negative control was inverted in
//!    turn; each spin case is compared against the cell-preserving numerical
//!    Hessian through the PUBLIC entry point.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{
    GeneratedScfOptions, GxtbCalculator, HessianOptions, ParameterStore, analytic_hessian,
    analytic_hessian_report, numerical_hessian,
};

const ANGSTROM: f64 = 1.889_726_124_626_2;

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -0.143225],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.489554, 1.136548],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.489554, 1.136548],
            },
        ],
        0,
    )
    .expect("water")
}

fn cubic_cell(l: f64) -> Lattice {
    Lattice::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]).expect("cell")
}

fn methane() -> Molecule {
    let d = 1.18;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [d, d, d],
            },
            Atom {
                atomic_number: 1,
                position: [-d, -d, d],
            },
            Atom {
                atomic_number: 1,
                position: [-d, d, -d],
            },
            Atom {
                atomic_number: 1,
                position: [d, -d, -d],
            },
        ],
        0,
    )
    .expect("methane")
}

fn nacl() -> Molecule {
    let h = 5.6 * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

/// the periodic Γ Hessian work (guard INVERTED): the public analytic Hessian now ACCEPTS a
/// closed-shell periodic cell, and its answer must be the periodic one.
///
/// Accuracy lives in the unit gate
/// (`periodic_relaxed_hessian_matches_richardson_finite_difference`, 2.9e-6
/// Eh/bohr² on full default physics). What this end-to-end gate adds is that
/// the PUBLIC entry point actually reaches that machinery: a large-but-finite
/// box must give a Hessian that is periodic-correct, which the cell-preserving
/// numerical Hessian defines. A regressed guard (silently molecular, or an
/// unnoticed molecular fallback inside) fails here even though the unit gate,
/// which calls `relaxed_density_hessian_fd_fr` directly, would still pass.
#[test]
fn analytic_hessian_accepts_closed_shell_periodic_cell() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let crystal = water().with_cell(cubic_cell(14.0));
    let options = GeneratedScfOptions::default();
    let analytic =
        analytic_hessian(&calculator, &crystal, &options).expect("periodic analytic Hessian");

    let reference = numerical_hessian(
        &calculator,
        &crystal,
        &options,
        &HessianOptions {
            step_bohr: 5.0e-3,
            ..Default::default()
        },
    )
    .expect("cell-preserving numerical Hessian");

    let n = 3 * crystal.len();
    let mut max_dev = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for a in 0..n {
        for b in 0..n {
            max_dev = max_dev.max((analytic[(a, b)] - reference[(a, b)]).abs());
            max_ref = max_ref.max(reference[(a, b)].abs());
        }
    }
    assert!(max_ref > 1.0e-2, "reference vacuous: {max_ref:.3e}");
    assert!(
        max_dev < 2.0e-5,
        "public periodic analytic Hessian vs cell-preserving numerical: max dev \
         {max_dev:.3e} Eh/bohr^2 (max |H_fd| {max_ref:.3e})"
    );
}

/// The OPEN-shell sibling of the gate above (guard INVERTED again): the
/// public analytic Hessian ACCEPTS an open-shell periodic cell, routes it
/// through the coupled UCPHF, and its answer is the periodic one.
///
/// This used to be the negative control that kept the closed-shell guard
/// honest. The open-shell Γ route is now wired and gated per ingredient
/// (`hessian::periodic::open_shell`, where the compact-cell Richardson gate
/// lives); what THIS gate adds is the public entry point on a separate
/// fixture and the default SCF settings, exactly as the closed-shell gate
/// does. The radical is NH2 (²B1, non-degenerate) rather than the OH radical
/// the refusal used to take: OH is ²Π, an orbitally degenerate open shell
/// whose displaced UHF solutions can fall into different symmetry-broken
/// branches, which makes a central difference measure the branch switch
/// rather than the curvature (the negative result recorded for NO's β).
#[test]
fn analytic_hessian_accepts_open_shell_periodic_cell() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let radical = Molecule::with_charge_and_multiplicity(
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
        ],
        0,
        2,
    )
    .expect("NH2 radical")
    .with_cell(cubic_cell(14.0));
    let options = GeneratedScfOptions::default();
    let report = analytic_hessian_report(&calculator, &radical, &options)
        .expect("open-shell periodic analytic Hessian");
    assert!(
        report.converged,
        "the open-shell periodic UCPHF did not converge: {:?}",
        report.warnings
    );
    // The default periodic route now uses analytic ACP, H0 and AES blocks.
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);

    let reference = numerical_hessian(
        &calculator,
        &radical,
        &options,
        &HessianOptions {
            step_bohr: 5.0e-3,
            ..Default::default()
        },
    )
    .expect("cell-preserving numerical Hessian");

    let n = 3 * radical.len();
    let mut max_dev = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for a in 0..n {
        for b in 0..n {
            max_dev = max_dev.max((report.cartesian[(a, b)] - reference[(a, b)]).abs());
            max_ref = max_ref.max(reference[(a, b)].abs());
        }
    }
    assert!(max_ref > 1.0e-2, "reference vacuous: {max_ref:.3e}");
    assert!(
        max_dev < 2.0e-5,
        "public open-shell periodic analytic Hessian vs cell-preserving numerical: max dev \
         {max_dev:.3e} Eh/bohr^2 (max |H_fd| {max_ref:.3e})"
    );
}

/// IR/Raman need the molecular dipole/polarizability and must refuse cells.
#[test]
fn vibrational_ir_rejects_periodic_cell() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let crystal = water().with_cell(cubic_cell(30.0));
    let options = gxtb_rs::VibrationalOptions {
        ir: true,
        ..Default::default()
    };
    let err = gxtb_rs::vibrational_analysis(
        &calculator,
        &crystal,
        &GeneratedScfOptions::default(),
        &options,
    )
    .expect_err("periodic IR analysis must be refused");
    assert!(
        err.to_string().contains("molecular-only"),
        "unexpected error message: {err}"
    );
}

/// Big-box molecular limit: with the cell preserved, the periodic numerical
/// Hessian in a 60-bohr cube must reduce to the molecular numerical Hessian.
/// Two REAL periodic-electrostatics tails set the reachable tolerance (both
/// measured, both physics rather than bugs):
///  - a permanent molecular dipole keeps an image-interaction curvature of
///    order (dmu/dR)^2/L^3 (5.8e-5 Eh/bohr^2 for water at L = 30) — hence
///    the probe is METHANE, whose leading multipole is the octupole;
///  - the tin-foil Ewald pair potential adds (2pi/3V) q_i q_j r_ij^2, whose
///    Hessian is a constant (4pi/3V) q_i q_j per pair: 5.8e-6 for methane at
///    L = 30, SCF-tolerance-independent, scaling as 1/V (~7e-7 at L = 60).
///
/// Before the cell fix the displaced probes dropped the cell, which made
/// this gate pass VACUOUSLY — it is therefore paired with the compact-cell
/// ASR test below, which the cell-less path fails.
#[test]
fn periodic_numerical_hessian_molecular_limit() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    // The default SCC thresholds (density 2e-5 e) leave ~5e-8 Eh/bohr of
    // path-dependent gradient noise, which the central difference amplifies
    // by 1/(2*step) to a ~5e-6 Eh/bohr^2 floor — above the gate. Tighten the
    // SCF on BOTH paths so the comparison probes image tails, not SCC noise.
    let mut scf = GeneratedScfOptions::default();
    scf.scf.energy_tolerance = 1.0e-10;
    scf.scf.density_tolerance = 1.0e-8;
    scf.scf.residual_tolerance = 1.0e-8;
    let hessian_options = HessianOptions::default();

    let molecular = numerical_hessian(&calculator, &methane(), &scf, &hessian_options)
        .expect("molecular Hessian");
    let crystal = methane().with_cell(cubic_cell(60.0));
    let periodic =
        numerical_hessian(&calculator, &crystal, &scf, &hessian_options).expect("periodic Hessian");

    let n = molecular.nrows();
    let mut max_dev: f64 = 0.0;
    for row in 0..n {
        for col in 0..n {
            max_dev = max_dev.max((periodic[(row, col)] - molecular[(row, col)]).abs());
        }
    }
    assert!(
        max_dev < 1.0e-6,
        "big-box periodic Hessian must match the molecular Hessian, max dev = {max_dev:.3e} Eh/bohr^2"
    );
}

/// Acoustic sum rule on a COMPACT cell: rigid translation of the whole
/// crystal leaves the periodic energy invariant, so every Hessian column
/// block must sum to zero over atoms. A cell-dropping numerical Hessian
/// (the pre-fix behaviour) violates this at the ~1e-2 Eh/bohr^2 level on
/// NaCl because the probes see a bare Na-Cl dimer instead of the crystal;
/// the FD floor for the fixed path is ~1e-5.
#[test]
fn nacl_numerical_hessian_acoustic_sum_rule() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let crystal = nacl();
    let hessian = numerical_hessian(
        &calculator,
        &crystal,
        &GeneratedScfOptions::default(),
        &HessianOptions::default(),
    )
    .expect("periodic Hessian");

    let nat = crystal.len();
    let n = 3 * nat;
    let mut max_violation: f64 = 0.0;
    for row in 0..n {
        for beta in 0..3 {
            let mut sum = 0.0;
            for atom in 0..nat {
                sum += hessian[(row, 3 * atom + beta)];
            }
            max_violation = max_violation.max(sum.abs());
        }
    }
    assert!(
        max_violation < 1.0e-5,
        "acoustic sum rule violated: max |sum_B H(row, B beta)| = {max_violation:.3e} Eh/bohr^2"
    );
}

/// the acceptance, second fixture and REFERENCE-FREE check: NaCl.
///
/// Two things this adds over the water gate. First the system: NaCl is ionic
/// and Ewald-dominated where the sheared water cell is molecular and
/// short-range, so it exercises the `∇∇Γ_per` reciprocal channel that water
/// barely touches. Second, and more important, the acoustic sum rule needs NO
/// FD reference at all — a rigid translation of every atom at fixed cell leaves
/// the energy invariant, so `Σ_B H[(A,α),(B,β)] = 0` exactly. A shared error
/// between the analytic Hessian and its FD reference (a wrong image set used by
/// both, say) cancels in a comparison gate and CANNOT cancel here. The tighter
/// `1e-6` bound versus the numerical sibling's `1e-5` is the point: the
/// analytic Hessian has no step-size truncation to hide behind.
#[test]
fn nacl_analytic_hessian_acoustic_sum_rule() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let crystal = nacl();
    let hessian = analytic_hessian(&calculator, &crystal, &GeneratedScfOptions::default())
        .expect("periodic analytic Hessian");

    let nat = crystal.len();
    let n = 3 * nat;
    let mut max_violation: f64 = 0.0;
    let mut max_element: f64 = 0.0;
    for row in 0..n {
        for beta in 0..3 {
            let mut sum = 0.0;
            for atom in 0..nat {
                sum += hessian[(row, 3 * atom + beta)];
            }
            max_violation = max_violation.max(sum.abs());
        }
        for col in 0..n {
            max_element = max_element.max(hessian[(row, col)].abs());
        }
    }
    // Non-vacuity: an all-zero matrix would satisfy the sum rule trivially.
    assert!(
        max_element > 1.0e-2,
        "analytic periodic Hessian vacuous: max |H| = {max_element:.3e}"
    );
    assert!(
        max_violation < 1.0e-6,
        "analytic periodic acoustic sum rule violated: max |sum_B H(row, B beta)| = \
         {max_violation:.3e} Eh/bohr^2 (max |H| = {max_element:.3e})"
    );
}

/// Fixed externally supplied basis charges have zero coordinate response.
/// Exercise the public response assembly, not only the isolated frozen terms.
#[test]
fn fixed_basis_charges_periodic_hessian_matches_richardson() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let base = water();
    for open_shell in [false, true] {
        let crystal = if open_shell {
            Molecule::with_charge_and_multiplicity(base.atoms()[..2].to_vec(), 0, 2).unwrap()
        } else {
            base.clone()
        }
        .with_cell(cubic_cell(9.0));
        let mut options = GeneratedScfOptions::default();
        options.initial_charges = Some(if open_shell {
            vec![-0.3, 0.3]
        } else {
            vec![-0.4, 0.2, 0.2]
        });
        options.scf.energy_tolerance = 1e-12;
        options.scf.density_tolerance = 1e-10;
        options.scf.residual_tolerance = 1e-10;
        if open_shell {
            // OH (²Π) has a soft mode: the singly occupied π orbital's
            // orientation. An x displacement breaks the yz mirror plane and
            // turns it by an energy-flat rotation that the DIIS-family mixers
            // (Legacy, the open-shell default; ADIIS/CDIIS) only creep along —
            // MEASURED: energy settled to 1e-15, density still moving 1.5e-9
            // per cycle (all of it in the quadrupoles), 500 cycles unconverged.
            // GDM (L-BFGS on the orbital rotations) converges the same fixed
            // point in 2 cycles, warm or cold (energies equal to 1e-14), so the
            // reference is solved with it; the Hessian is a property of the
            // fixed point, not of the path to it. SOSCF (alone or after
            // ADIIS/CDIIS) reaches it too on the tilted displacements but
            // refuses the ones that START converged: eight trust-region
            // shrinks without an energy-lowering step.
            options.scf.mixer = Some(gxtb_rs::accel::MixerKind::Gdm);
        }
        // Follow the same electronic branch at displaced points; a cold UHF
        // start can oscillate at this compact-cell radical geometry.
        let base_state = calculator
            .generate_scf_state(&crystal, options.clone())
            .unwrap();
        options.initial_density = base_state.electronic_state.density.clone();
        options.initial_spin_density = base_state
            .electronic_state
            .alpha_density
            .clone()
            .zip(base_state.electronic_state.beta_density.clone());
        let report = analytic_hessian_report(&calculator, &crystal, &options).unwrap();
        assert!(
            report.converged && report.warnings.is_empty(),
            "{:?}",
            report.warnings
        );
        assert!(matches!(
            report.provenance,
            gxtb_rs::response::perturbation::Provenance::Analytic
        ));
        let reference = |step| {
            numerical_hessian(
                &calculator,
                &crystal,
                &options,
                &HessianOptions {
                    step_bohr: step,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let coarse = reference(2e-3);
        let fine = reference(1e-3);
        let richardson = fine.scaled(4.0).sub(&coarse).unwrap().scaled(1.0 / 3.0);
        let error = report
            .cartesian
            .data()
            .iter()
            .zip(richardson.data())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        eprintln!("fixed basis charges public periodic open={open_shell}: {error:.3e}");
        // Set before running: covers the SCF/response residual, not FD truncation.
        assert!(error < 2e-6, "fixed charge full Hessian error {error}");
    }
}
