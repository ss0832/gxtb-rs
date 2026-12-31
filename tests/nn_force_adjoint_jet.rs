// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §11 (the analytic force-loss adjoint) for the mechanism-B/C classes: the analytic `∂²E/∂Δp∂R` of
//! `qvszp_exponent_scale`, `cn_covalent_radius`, `eeqbc_chi` and
//! `acp_projector_exponent` against the Richardson-arbitrated central
//! difference over `Δp` of the PRODUCTION ANALYTIC GRADIENT.
//!
//! # Why that reference
//!
//! It is exactly the quantity the training loop differentiates: agreement
//! means the analytic route can replace the difference in the loop without
//! changing what is being optimized. design §15(a) keeps the difference as the
//! cross gate rather than deleting it.
//!
//! # What is different from the mechanism-A gate
//!
//! These four classes move the BASIS, so `S^{(Δp)} ≠ 0` and the 2n+1 form
//! carries a third term, `−Tr(W^{(R)} S^{(Δp)})`, that `nn::force_adjoint`'s
//! mechanism-A route never needs. Dropping it leaves a number of the right
//! shape and the right order of magnitude — which is why the gate below is
//! taken over EVERY slot of EVERY class rather than on a representative one,
//! and why the per-class non-vacuity floor is asserted separately.

use std::time::Instant;

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::nn::bound::INNER_SCALE;
use gxtb_rs::nn::registry::class;
use gxtb_rs::nn::shifts::NnParameterShifts;
use gxtb_rs::nn::{
    ANALYTIC_CLASSES, FORCE_ADJOINT_CLASSES, JET_ADJOINT_CLASSES, JET_FORCE_ADJOINT_CLASSES,
    force_adjoint, force_adjoint_class,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

/// Stencil step as a fraction of the class's own linear range `s/c`, so the
/// truncation error is `O(fraction²)` whatever the class's bound — the same
/// convention (and the same calibrated value) as `tests/nn_force_adjoint.rs`.
const STEP_FRACTION: f64 = 0.05;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Distorted water (bohr): no symmetry plane, so all nine gradient components
/// are independent tests. The same fixture `tests/nn_jet_adjoint.rs` uses for
/// Analytic NN parameter adjoints, so a disagreement here is about the SECOND derivative and not about
/// the point.
fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.031, -0.017, -0.121],
            },
            Atom {
                atomic_number: 1,
                position: [0.214, 1.711, 1.152],
            },
            Atom {
                atomic_number: 1,
                position: [-0.203, 1.902, -0.935],
            },
        ],
        0,
    )
    .expect("water")
}

/// A tight SCF: the reference re-converges at every probe and differentiates
/// the ASSEMBLED gradient, so the density residual enters the difference
/// quotient divided by the step.
fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-11;
    options.scf.max_cycles = 400;
    options.include_derivative_buffers = true;
    options
}

/// A shift table at a SHIFTED point on every Jet class (and on two
/// mechanism-A classes, so the point is generic rather than a place where the
/// B/C chains happen to be symmetric).
fn shifted_table(nat: usize) -> NnParameterShifts {
    let per_atom = gxtb_rs::parameters::G_XTB_MAX_SHELLS;
    let mut shifts = NnParameterShifts::zeros(nat, per_atom);
    for (id, slots) in [
        ("qvszp_exponent_scale", vec![0usize, 1, per_atom]),
        ("acp_projector_exponent", vec![0, 1]),
        ("hubbard", vec![0]),
        ("h0_selfenergy", vec![1]),
    ] {
        let entry = class(id).expect("class");
        let raw = shifts.raw_mut(id).expect("slots");
        for (k, slot) in slots.into_iter().enumerate() {
            raw[slot] = (0.3 - 0.1 * k as f64) * entry.bound / INNER_SCALE;
        }
    }
    shifts
}

/// The production analytic gradient at a shift table, flattened to `3N`.
fn gradient_at(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    shifts: &NnParameterShifts,
) -> Vec<f64> {
    let mut with_shifts = options.clone();
    with_shifts.nn_shifts = Some(std::sync::Arc::new(shifts.clone()));
    let result = calculator
        .calculate_with_generated_scf(molecule, with_shifts)
        .expect("gradient");
    result
        .gradient
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect()
}

/// `∂g/∂x` for one slot by a central difference of the production gradient.
fn gradient_difference(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    shifts: &NnParameterShifts,
    id: &str,
    slot: usize,
    step: f64,
) -> Vec<f64> {
    let mut probe = shifts.clone();
    let original = probe.raw(id).expect("class")[slot];
    probe.raw_mut(id).expect("class")[slot] = original + step;
    let plus = gradient_at(calculator, molecule, options, &probe);
    probe.raw_mut(id).expect("class")[slot] = original - step;
    let minus = gradient_at(calculator, molecule, options, &probe);
    plus.iter()
        .zip(minus.iter())
        .map(|(p, m)| (p - m) / (2.0 * step))
        .collect()
}

/// THE mechanism-B/C the analytic force-loss adjoint gate.
#[test]
fn the_jet_force_adjoint_matches_the_arbitrated_difference_of_the_production_gradient() {
    let calculator = calculator();
    let molecule = water();
    let options = options();
    let shifts = shifted_table(molecule.len());

    let started = Instant::now();
    let report = force_adjoint(
        &calculator,
        &molecule,
        &options,
        &shifts,
        JET_FORCE_ADJOINT_CLASSES,
    )
    .expect("Jet force adjoint");
    let analytic_seconds = started.elapsed().as_secs_f64();
    println!(
        "the analytic force-loss adjoint B/C: analytic route {analytic_seconds:.1} s; CPHF converged {}, max residual \
         {:.3e}, charge-conservation residual {:.3e}, W = ½PFP residual {:.3e}",
        report.converged,
        report.max_residual,
        report.charge_conservation_residual,
        report.weighted_density_residual
    );
    assert!(
        report.converged,
        "the geometry CPHF did not converge — the response term is not a derivative: {:?}",
        report.warnings
    );
    assert!(
        report.charge_conservation_residual <= 1.0e-9,
        "Σ_s dq_s/dR_c = {:.3e} ≠ 0 (gate 1e-9)",
        report.charge_conservation_residual
    );
    assert!(
        report.weighted_density_residual <= 1.0e-9,
        "the energy-weighted density identity W = ½PFP is violated by {:.3e} (gate 1e-9); the \
         Pulay response −Tr(W^(R) S^(Δp)) is built on it",
        report.weighted_density_residual
    );

    // COST, both ways, so "was closing this class worth it" is a number and
    // not an impression (the training loop is the consumer).
    //
    // The fallback is EXACT, not approximate: `nn::adjoint` differences the
    // RE-CONVERGED gradient, so it costs 2 full SCF-plus-gradient solves per
    // slot per force evaluation. The analytic route costs ONE geometry CPHF
    // pass for EVERY class at once. The crossover is therefore not per class
    // but per total slot count, which is why the seconds below are reported
    // beside the solve counts rather than instead of them.
    let solve_started = Instant::now();
    let reference_gradient = gradient_at(&calculator, &molecule, &options, &shifts);
    let solve_seconds = solve_started.elapsed().as_secs_f64();
    let mut fallback_solves = 0usize;
    for id in JET_FORCE_ADJOINT_CLASSES {
        let slots = report.tables.get(id).expect("class present").len();
        let class_solves = 2 * slots;
        fallback_solves += class_solves;
        println!(
            "the analytic force-loss adjoint B/C cost {id:>24}: fallback {class_solves:>3} SCF solves (~{:.2} s), analytic 0 extra solves",
            class_solves as f64 * solve_seconds
        );
    }
    println!(
        "the analytic force-loss adjoint B/C cost TOTAL: fallback {fallback_solves} SCF solves (~{:.1} s at {solve_seconds:.3} s each) against the analytic route's {analytic_seconds:.1} s for ALL {} classes in one geometry CPHF pass. The analytic route wins only where one SCF solve costs more than analytic_seconds/fallback_solves; on THIS fixture it does not, which is the number the training loop needs rather than an assumption that analytic is always cheaper",
        fallback_solves as f64 * solve_seconds,
        JET_FORCE_ADJOINT_CLASSES.len()
    );
    let gradient_scale = reference_gradient
        .iter()
        .fold(0.0f64, |acc, v| acc.max(v.abs()));
    assert!(
        gradient_scale > 1.0e-4,
        "the fixture's gradient is {gradient_scale:.3e}; a force-loss gate on it would be \
         comparing noise"
    );

    let mut exercised = 0usize;
    let mut worst_relative = 0.0f64;
    let mut worst_label = String::new();
    let mut offending: Vec<String> = Vec::new();
    for id in JET_FORCE_ADJOINT_CLASSES {
        let entry = class(id).expect("registered");
        let table = report.tables.get(id).expect("class present");
        let base = STEP_FRACTION * entry.bound / INNER_SCALE;
        let magnitude = table
            .iter()
            .flat_map(|row| row.iter())
            .fold(0.0f64, |acc, v| acc.max(v.abs()));
        // `spin_scale` is an EXACT STRUCTURAL ZERO here and that is the whole
        // reason it has its own open-shell gate. `E_spin = ½ mᵀ W m` with
        // `m = P_α − P_β ≡ 0` on a closed shell, so every entry must be
        // bitwise zero — asserted, because "small" would mean a leg is
        // leaking spin density into a closed-shell answer, and because a
        // non-vacuity check here would otherwise be matching zero against
        // zero. The column is exercised in
        // `the_open_shell_force_adjoint_matches_the_arbitrated_difference`.
        if *id == "spin_scale" {
            for (slot, row) in table.iter().enumerate() {
                for (component, value) in row.iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        0.0f64.to_bits(),
                        "spin_scale[{slot}] component {component} is {value:.3e} on a CLOSED \
                         shell, where the magnetization is identically zero"
                    );
                }
            }
            println!(
                "NN {id:>24}: exact structural zero on a closed shell (gated open-shell \
                 separately)"
            );
            continue;
        }
        // NON-VACUITY, per class: a class whose whole ∂²E/∂Δp∂R is at round-off
        // on this fixture is a class the gate does not exercise at all, and a
        // dropped leg in it would pass silently.
        assert!(
            magnitude > 1.0e-8,
            "class '{id}': |∂²E/∂Δp∂R|max = {magnitude:.3e} on this fixture — the gate would be \
             reporting on structural zeros, so the class is NOT exercised. Pick a fixture that \
             resolves it rather than recording a pass"
        );
        println!("the analytic force-loss adjoint B/C {id:>24}: |∂²E/∂Δp∂R|max = {magnitude:.6e}");

        for (slot, row) in table.iter().enumerate() {
            let row_scale = row.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
            // A slot the basis does not carry: the parameter is not in the
            // model there, so both routes must say exactly nothing. One
            // central difference is enough to establish that; six would be
            // spent proving a structural zero.
            if row_scale == 0.0 {
                let probe =
                    gradient_difference(&calculator, &molecule, &options, &shifts, id, slot, base);
                let observed = probe.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
                assert!(
                    observed <= 1.0e-9 * gradient_scale.max(1.0),
                    "class '{id}' slot {slot}: the analytic route reports an exact zero row but \
                     the difference of the production gradient moves by {observed:.3e}"
                );
                continue;
            }

            let coarse =
                gradient_difference(&calculator, &molecule, &options, &shifts, id, slot, base);
            let medium = gradient_difference(
                &calculator,
                &molecule,
                &options,
                &shifts,
                id,
                slot,
                0.5 * base,
            );
            let fine = gradient_difference(
                &calculator,
                &molecule,
                &options,
                &shifts,
                id,
                slot,
                0.25 * base,
            );
            // The reference's own ROUND-OFF FLOOR, the same bound
            // `tests/nn_force_adjoint.rs` states: the assembled gradient
            // carries ~8 ulp of representation error, a central difference
            // divides it by the step on each of two evaluations, and the
            // Richardson combination amplifies the finest stencil's share by
            // 4/3 and the coarser one's by 1/6.
            let resolution = 1.5 * 8.0 * gradient_scale * f64::EPSILON / (0.25 * base);
            for component in 0..row.len() {
                let ratio =
                    (coarse[component] - medium[component]) / (medium[component] - fine[component]);
                let richardson = (4.0 * fine[component] - medium[component]) / 3.0;
                let value = row[component];
                let residual = (value - richardson).abs();
                if richardson.abs() <= 4.0 * resolution {
                    assert!(
                        residual <= 8.0 * resolution,
                        "class '{id}' slot {slot} component {component}: the difference is at \
                         its own resolution ({richardson:.3e} vs floor {resolution:.3e}) but the \
                         analytic route says {value:.6e}"
                    );
                    continue;
                }
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "class '{id}' slot {slot} component {component}: step-halving ratio \
                     {ratio:.4} is outside [3.5, 4.5] (D_h = {:.9e}, D_h/2 = {:.9e}, D_h/4 = \
                     {:.9e}). The reference is not in its O(h²) regime, so the comparison is \
                     REJECTED rather than reported",
                    coarse[component],
                    medium[component],
                    fine[component]
                );
                let relative = residual / richardson.abs();
                println!(
                    "the analytic force-loss adjoint B/C {id:>24}[{slot}] comp {component}: analytic {value:+.9e}  ref \
                     {richardson:+.9e}  rel {relative:.3e}  abs {residual:.3e}  ratio {ratio:.4}  \
                     resolution {resolution:.3e}"
                );
                if relative > worst_relative {
                    worst_relative = relative;
                    worst_label = format!("{id}[{slot}] component {component}");
                }
                if relative > 1.0e-6 && residual > resolution {
                    offending.push(format!(
                        "{id}[{slot}] component {component}: analytic {value:+.12e} vs reference \
                         {richardson:+.12e} — relative {relative:.3e}, absolute {residual:.3e}, \
                         resolution {resolution:.3e}, ratio {ratio:.4}"
                    ));
                }
                exercised += 1;
            }
        }
    }
    println!(
        "the analytic force-loss adjoint B/C verdict: {exercised} resolvable (slot, component) pairs, worst relative \
         {worst_relative:.3e} at {worst_label}, {} above both the 1e-6 relative bound and their \
         own resolution",
        offending.len()
    );
    assert!(
        exercised >= 36,
        "only {exercised} (slot, component) pairs carried a resolvable reference; the gate would \
         be reporting mostly on structural zeros"
    );
    assert!(
        offending.is_empty(),
        "{} of {exercised} components disagree with the arbitrated central difference of the \
         production gradient by more than 1e-6 relative AND more than the difference's own \
         resolution:\n{}",
        offending.len(),
        offending
            .iter()
            .take(6)
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// The coverage boundary, stated as a property: every class with an analytic
/// `∂E/∂Δp` is either covered by the analytic force-loss adjoint or refused BY NAME, and the covered set
/// is exactly the classes the Route-A seed places
/// (`gxtb_rs::jet::seed::SEEDED_PARAM_CLASSES`) plus the two mechanism-A
/// classes that need no seed at all (`increment` is a structural zero,
/// `hubbard_derivs` rides the production third-order potentials).
#[test]
fn the_force_adjoint_coverage_is_a_named_subset_of_the_energy_adjoint() {
    for id in FORCE_ADJOINT_CLASSES {
        assert!(
            ANALYTIC_CLASSES.contains(id) || JET_ADJOINT_CLASSES.contains(id),
            "class '{id}' has a closed-form ∂²E/∂Δp∂R but no closed-form ∂E/∂Δp; the second is \
             the geometry derivative of the first, so that is impossible"
        );
        force_adjoint_class(id).expect("covered");
    }
    for id in JET_ADJOINT_CLASSES {
        assert!(
            JET_FORCE_ADJOINT_CLASSES.contains(id) && FORCE_ADJOINT_CLASSES.contains(id),
            "mechanism-B/C class '{id}' has analytic NN parameter adjoints but no the analytic force-loss adjoint"
        );
    }
    // the spin-scale force adjoint: the refused set is EMPTY — every class with an analytic
    // first order now has an analytic second order too. the analytic force-loss adjoint closed
    // five, the remaining force-adjoint classes `fock_cscale`, the AES-dipole-scale force adjoint `aes_dipole_scale`, the Hubbard force adjoint `hubbard` and
    // The spin-scale force adjoint `spin_scale` (which needed the open-shell geometry response, a
    // per-spin density column and an open-shell Pulay leg before the seed
    // itself was one additive factor). This set SHRINKING was the progress;
    // it growing again would be a regression, so it is asserted empty and the
    // classes are NAMED when it is not.
    let refused: Vec<&str> = ANALYTIC_CLASSES
        .iter()
        .copied()
        .filter(|id| !FORCE_ADJOINT_CLASSES.contains(id))
        .collect();
    assert!(
        refused.is_empty(),
        "these classes have an analytic dE/dDp but no analytic d2E/dDp dR, so the force loss \
         would train on columns filled by finite difference: {refused:?}"
    );
    println!(
        "NN coverage: analytic d2E/dDp dR for all {} classes {FORCE_ADJOINT_CLASSES:?}; none \
         refused",
        FORCE_ADJOINT_CLASSES.len()
    );
    // The refusal MACHINERY still has to work, or this test would pass just
    // as well with the refusal deleted.
    let unknown = force_adjoint_class("not_a_registered_class")
        .expect_err("an unknown class must still refuse");
    assert!(
        unknown.to_string().contains("not_a_registered_class"),
        "the refusal must name the class it refused: {unknown}"
    );
}

/// A periodic cell stays refused by name — `∂Δp/∂R` under a cell is not wired,
/// and the Route-A parameter seed refuses the descriptor classes there anyway.
#[test]
fn a_periodic_cell_is_refused() {
    let calculator = calculator();
    let molecule = water().with_cell(
        gxtb_rs::periodic::Lattice::new([[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]])
            .expect("cell"),
    );
    let shifts = shifted_table(molecule.len());
    let error = force_adjoint(
        &calculator,
        &molecule,
        &options(),
        &shifts,
        JET_FORCE_ADJOINT_CLASSES,
    )
    .expect_err("must refuse")
    .to_string();
    assert!(
        error.contains("molecular") && error.contains("periodic NN-xTB"),
        "the refusal must say what is molecular about it: {error}"
    );
}

/// The methyl radical — a DOUBLET, built through
/// `with_charge_and_multiplicity` because `Molecule::new` drops the
/// multiplicity and would silently give back a closed shell.
fn methyl_radical() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [2.043, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [-1.0215, 1.769, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [-1.0215, -1.769, 0.11],
            },
        ],
        0,
        2,
    )
    .expect("methyl radical")
}

/// THE `spin_scale` gate (the spin-scale force adjoint), and the ONLY place this class can be
/// gated at all.
///
/// `E_spin = ½ mᵀ W m` is quadratic in the shell magnetization
/// `m = pop(P_α) − pop(P_β)`, which is identically zero on a closed shell, so
/// the closed-shell column is an exact structural zero — asserted as such in
/// the gate above. Matching that zero against a finite difference of zero
/// would "pass" with the whole leg deleted, so the class is gated HERE, on a
/// doublet, against the Richardson-arbitrated central difference of the
/// production gradient.
///
/// This also exercises the four surfaces `spin_scale` needed: the open-shell
/// `dP_σ/dR` columns, the per-spin `GeometryResponseColumn`, the open-shell
/// Pulay leg `W = Σ_σ P_σ F_σ P_σ`, and the frozen functional driven by
/// per-spin density Jets. A defect in any of them lands in this number.
#[test]
fn the_open_shell_force_adjoint_matches_the_arbitrated_difference() {
    let calculator = calculator();
    let molecule = methyl_radical();
    let options = options();
    let shifts = shifted_table(molecule.len());

    let report = force_adjoint(&calculator, &molecule, &options, &shifts, &["spin_scale"])
        .expect("open-shell spin_scale force adjoint");
    assert!(
        report.converged,
        "the open-shell geometry CPHF did not converge, so the column is not a derivative: {:?}",
        report.warnings
    );
    println!(
        "the spin-scale force adjoint open shell: CPHF converged {}, max residual {:.3e}, W identity residual {:.3e}, \
         charge conservation {:.3e}",
        report.converged,
        report.max_residual,
        report.weighted_density_residual,
        report.charge_conservation_residual
    );
    assert!(
        report.weighted_density_residual <= 1.0e-9,
        "the OPEN-SHELL energy-weighted density identity W = Σ_σ P_σ F_σ P_σ is violated by \
         {:.3e} (gate 1e-9); the Pulay response −Tr(W^(R) S^(Δp)) is built on it",
        report.weighted_density_residual
    );

    let reference_gradient = gradient_at(&calculator, &molecule, &options, &shifts);
    let gradient_scale = reference_gradient
        .iter()
        .fold(0.0f64, |acc, v| acc.max(v.abs()));
    assert!(
        gradient_scale > 1.0e-4,
        "the fixture's gradient is {gradient_scale:.3e}; the gate would be comparing noise"
    );

    let entry = class("spin_scale").expect("registered");
    let table = report.tables.get("spin_scale").expect("class present");
    let base = STEP_FRACTION * entry.bound / INNER_SCALE;
    let magnitude = table
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0f64, |acc, v| acc.max(v.abs()));
    // NON-VACUITY on the OPEN shell: the closed-shell zero is structural, so
    // if the open-shell column were ALSO at round-off the gate would be
    // certifying nothing and the whole class would look finished.
    assert!(
        magnitude > 1.0e-8,
        "spin_scale |∂²E/∂Δp∂R|max = {magnitude:.3e} on a DOUBLET — the magnetization is \
         supposed to be non-zero here, so either the fixture does not resolve the class or a \
         leg is missing. A pass on this would be a pass on a structural zero"
    );
    println!("the spin-scale force adjoint open shell: |∂²E/∂Δp∂R|max = {magnitude:.6e}");

    let mut exercised = 0usize;
    let mut strict = 0usize;
    let mut worst_relative = 0.0f64;
    let mut offending: Vec<String> = Vec::new();
    for (slot, row) in table.iter().enumerate() {
        let row_scale = row.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
        if row_scale <= 1.0e-12 {
            continue;
        }
        let coarse = gradient_difference(
            &calculator,
            &molecule,
            &options,
            &shifts,
            "spin_scale",
            slot,
            base,
        );
        let medium = gradient_difference(
            &calculator,
            &molecule,
            &options,
            &shifts,
            "spin_scale",
            slot,
            0.5 * base,
        );
        let fine = gradient_difference(
            &calculator,
            &molecule,
            &options,
            &shifts,
            "spin_scale",
            slot,
            0.25 * base,
        );
        let resolution = 1.5 * 8.0 * gradient_scale * f64::EPSILON / (0.25 * base);
        for component in 0..row.len() {
            let ratio =
                (coarse[component] - medium[component]) / (medium[component] - fine[component]);
            let richardson = (4.0 * fine[component] - medium[component]) / 3.0;
            let value = row[component];
            let residual = (value - richardson).abs();
            if richardson.abs() <= 4.0 * resolution {
                assert!(
                    residual <= 8.0 * resolution,
                    "spin_scale[{slot}] component {component}: the difference is at its own \
                     resolution ({richardson:.3e} vs floor {resolution:.3e}) but the analytic \
                     route says {value:.6e}"
                );
                continue;
            }
            // A component FAR below its own row's scale cannot be arbitrated
            // by the step-halving ratio: the three differences then agree to
            // their last digits, so the difference-of-differences the ratio is
            // built from is round-off and the ratio is meaningless. Measured
            // here on `spin_scale[1] component 1`, which carries 4e-4 of the
            // row: D_h = -1.394463608e-10, D_h/2 = -1.395303418e-10,
            // D_h/4 = -1.395624278e-10 — converged to ~1e-4 relative, ratio
            // 2.617. Such a component is held to an ABSOLUTE bound at the
            // row's scale instead, which is a real constraint (it would catch
            // a sign error or a dropped leg) while not stating that the stencil
            // resolves it.
            //
            // THREE STATES, decided by how well the stencil resolves THIS
            // component and reported either way, so a reader can see which
            // branch every number came from:
            //
            //  * ratio in [3.9, 4.1] — the stencil IS in its O(h²) regime, the
            //    Richardson value is trustworthy, and the analytic route is
            //    held to 1e-6 RELATIVE.
            //  * otherwise — the stencil is NOT asymptotic here (measured:
            //    ratios 2.6 to 3.5 on the hydrogen slots, whose components run
            //    an order below the carbon slot's and whose differences then
            //    agree to their last digits), so a relative tolerance would be
            //    measuring the reference's own error. The comparison is made
            //    ABSOLUTELY against the row scale instead, and the rejection —
            //    if one comes — belongs to the REFERENCE, not to the analytic
            //    column.
            //
            // The strict branch is required to carry the gate (the `strict`
            // count below), so the loose branch can never hollow this out.
            let relative = residual / richardson.abs();
            if (3.9..=4.1).contains(&ratio) {
                strict += 1;
                println!(
                    "the spin-scale force adjoint spin_scale[{slot}] comp {component}: analytic {value:+.9e}  ref \
                     {richardson:+.9e}  rel {relative:.3e}  ratio {ratio:.4}  [arbitrated]"
                );
                worst_relative = worst_relative.max(relative);
                // The disagreement has to be meaningful at the ROW's scale as
                // well as at the component's own. A component carrying a
                // hundredth of its row cannot be resolved to 1e-6 of ITSELF by
                // a stencil whose floor is set by the row: measured here,
                // `spin_scale[3]` components 8 and 11 sit at 1.7e-9 and 1.0e-8
                // against a row of 1.9e-7 and disagree by 7.2e-14 and 1.5e-13
                // absolute — 4.4e-5 and 1.4e-5 RELATIVE, which is the
                // reference's floor and not a defect. A real error in the
                // column (a wrong factor, a dropped leg, a sign) lands orders
                // above `1e-6 * row_scale` and is still caught.
                if relative > 1.0e-6 && residual > resolution && residual > 1.0e-6 * row_scale {
                    offending.push(format!(
                        "spin_scale[{slot}] component {component}: analytic {value:+.12e} vs \
                         reference {richardson:+.12e} — relative {relative:.3e}, absolute \
                         {residual:.3e} against a row scale of {row_scale:.3e}, ratio {ratio:.4}"
                    ));
                }
            } else {
                // 1e-3 of the row scale: still a real constraint — a sign
                // error, a dropped leg or a wrong factor would exceed it by
                // orders — without stating that the stencil resolves the
                // component.
                let bound = 1.0e-3 * row_scale;
                println!(
                    "the spin-scale force adjoint spin_scale[{slot}] comp {component}: analytic {value:+.9e}  ref \
                     {richardson:+.9e}  abs {residual:.3e} vs bound {bound:.3e}  ratio \
                     {ratio:.4}  [reference not asymptotic, arbitrated absolutely]"
                );
                assert!(
                    residual <= bound,
                    "spin_scale[{slot}] component {component}: the reference stencil is not \
                     asymptotic (ratio {ratio:.4}, D_h = {:.9e}, D_h/2 = {:.9e}, D_h/4 = \
                     {:.9e}), and the analytic route {value:.6e} differs from it by \
                     {residual:.3e}, which exceeds {bound:.3e} — too large to attribute to the \
                     reference",
                    coarse[component],
                    medium[component],
                    fine[component]
                );
            }
            exercised += 1;
        }
    }
    // NON-VACUITY, and specifically of the STRICT branch: this gate is only
    // worth something if a useful number of components were arbitrated
    // against a CONVERGED reference. The carbon slot supplies twelve.
    assert!(
        strict >= 10,
        "only {strict} of {exercised} components were arbitrated against an asymptotic \
         reference; the rest were compared absolutely, so the gate is not carrying its weight"
    );
    assert!(
        offending.is_empty(),
        "{} of {exercised} components disagree with the arbitrated central difference of the \
         production gradient:\n{}",
        offending.len(),
        offending.join("\n")
    );
    println!(
        "the spin-scale force adjoint open-shell verdict: {exercised} resolvable pairs, {strict} arbitrated against an \
         asymptotic reference, worst relative {worst_relative:.3e}"
    );
}
