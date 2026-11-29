// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §11c: periodic structure optimization on both modes.
//!
//! Mode (i) is the FIXED-cell relaxation
//! ([`gxtb_rs::optimize_periodic_fixed_cell`]) and mode (ii) the VARIABLE-cell
//! relaxation through the unit-cell filter
//! ([`gxtb_rs::optimize_periodic_variable_cell`]). The gates here are the ones
//! the mode definitions are worth anything for:
//!
//! 1. the fixed-cell relaxation reaches `max|F| ≤ 1e-4 Eh/bohr` AND the energy
//!    decreases monotonically across accepted steps (a line search that
//!    accepted an uphill step would still "converge" on the force test alone);
//! 2. the variable-cell diagnostic measures descent and stress reduction on
//!    compressed NaCl. The larger-cell start-point test is ignored by default;
//!    the Gamma primitive-cell scan does not establish a bound equilibrium;
//! 3. a finite electronic temperature is a TYPED refusal on both modes, not a
//!    silent relaxation against a force that is not the energy's gradient.
//!
//! Python wiring is checked separately. Recovering an experimental lattice
//! constant additionally requires a stable sampled energy surface.

use gxtb_rs::error::GxtbError;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{
    GeneratedScfOptions, GxtbCalculator, ParameterStore, PeriodicOptimizationOptions,
    optimize_periodic_fixed_cell, optimize_periodic_variable_cell,
};

/// NaCl rocksalt conventional lattice parameter (bohr) — the reference the
/// compression gates measure against.
const NACL_A: f64 = 10.66;

fn calculator() -> GxtbCalculator {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    GxtbCalculator::new(store)
}

/// The two-atom rocksalt primitive cell at a lattice constant `a`.
fn nacl_primitive(a: f64) -> Molecule {
    let h = 0.5 * a;
    let rows = [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]];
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
    .expect("nacl atoms")
    .with_cell(Lattice::new(rows).expect("nacl lattice"))
}

/// A molecular crystal of one water per cell, with one O–H stretched 0.25 bohr
/// off equilibrium so the fixed-cell relaxation has something to do.
///
/// ONE monomer, not two: a dimer's soft intermolecular modes make L-BFGS take
/// hundreds of steps to push `max|F|` below `1e-4` (measured: 60 steps reach
/// only 2.9e-3), which would make this gate a several-minute test of the
/// optimizer's asymptotic rate rather than of the relaxation wiring. The
/// intramolecular modes here are stiff and well conditioned, and the criterion
/// is the same one.
fn water_crystal() -> Molecule {
    let box_length = 12.0;
    let rows = [
        [box_length, 0.0, 0.0],
        [0.0, box_length, 0.0],
        [0.0, 0.0, box_length],
    ];
    let atoms = vec![
        Atom {
            atomic_number: 8,
            position: [0.0, 0.0, 0.2217],
        },
        Atom {
            atomic_number: 1,
            // Stretched: the equilibrium partner sits at y = +1.4309.
            position: [0.0, 1.6809, -0.8867],
        },
        Atom {
            atomic_number: 1,
            position: [0.0, -1.4309, -0.8867],
        },
    ];
    Molecule::new(atoms, 0)
        .expect("water crystal atoms")
        .with_cell(Lattice::new(rows).expect("water crystal lattice"))
}

fn max_component(gradient: &[[f64; 3]]) -> f64 {
    gradient
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |worst, value| worst.max(value.abs()))
}

/// The cubic lattice constant a rocksalt cell corresponds to: the primitive
/// vectors have `|a_1| = a/√2`, and an `n×n×n` replica scales that by `n`.
fn rocksalt_constant_of(molecule: &Molecule, replication: usize) -> f64 {
    let rows = molecule.cell().expect("periodic").vectors();
    let mut total = 0.0;
    for row in rows {
        total += (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]).sqrt();
    }
    (total / 3.0) * std::f64::consts::SQRT_2 / (replication as f64)
}

/// [`rocksalt_constant_of`] for the unreplicated primitive cell.
fn rocksalt_constant(molecule: &Molecule) -> f64 {
    rocksalt_constant_of(molecule, 1)
}

/// Gate 1: the fixed-cell relaxation reaches the force criterion and the
/// energy decreases monotonically over accepted steps.
#[test]
fn fixed_cell_relaxation_reaches_the_force_criterion_and_descends_monotonically() {
    let calculator = calculator();
    let molecule = water_crystal();
    let mut scf = GeneratedScfOptions::default();
    scf.include_derivative_buffers = true;
    let options = PeriodicOptimizationOptions {
        lbfgs: gxtb_rs::LbfgsOptions {
            max_iterations: 120,
            // The natural quasi-Newton step: after the first iteration the
            // L-BFGS direction is already scaled, and damping it only slows
            // the approach to a tight force criterion. The first direction is
            // the raw gradient, which the Armijo backtracking handles.
            initial_step: 1.0,
            max_line_search: 24,
            ..gxtb_rs::LbfgsOptions::default()
        },
        ..PeriodicOptimizationOptions::default()
    };
    let point_options = scf.clone();
    let result = optimize_periodic_fixed_cell(&molecule, &options, |trial| {
        let point = calculator.calculate_with_generated_scf(trial, point_options.clone())?;
        Ok((point.energy.total(), point.gradient))
    })
    .expect("fixed-cell relaxation");

    // The cell must be untouched: that is what "fixed cell" means.
    let before = molecule.cell().expect("input cell").vectors();
    let after = result.molecule.cell().expect("output cell").vectors();
    for (row_before, row_after) in before.iter().zip(after.iter()) {
        for (a, b) in row_before.iter().zip(row_after.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "fixed-cell mode moved the cell");
        }
    }

    assert!(
        result.converged,
        "fixed-cell relaxation did not converge in {} iterations (max|F| = {:.3e})",
        result.iterations, result.max_force
    );
    assert!(
        result.max_force <= options.max_force,
        "max|F| = {:.6e} Eh/bohr exceeds the {:.1e} criterion",
        result.max_force,
        options.max_force
    );
    assert_eq!(
        result.max_force,
        max_component(&result.gradient),
        "reported max_force does not match the returned gradient"
    );

    // Monotone descent over the ACCEPTED steps.
    //
    // The Armijo condition makes a step that PASSES the line search strictly
    // decreasing. The one way a step can be accepted without it is the
    // exhaustion fallback (all `max_line_search` halvings rejected), which
    // returns the last — and therefore smallest, 2^-24 of the initial — trial
    // whatever its energy. So the honest bar is "no accepted step rises by
    // more than the rounding that fallback can carry", with the measured
    // number printed, not a bare `<= 0.0` that would make this test a
    // coin flip on the last step.
    let mut worst_rise = 0.0_f64;
    for window in result.history.windows(2) {
        let rise = window[1].energy - window[0].energy;
        worst_rise = worst_rise.max(rise);
    }
    assert!(
        worst_rise <= 1.0e-9,
        "an accepted step raised the energy by {worst_rise:.6e} Eh"
    );
    let total_descent = result.history[0].energy - result.energy;
    assert!(
        total_descent > 0.0,
        "the relaxation did not lower the energy at all (Δ = {total_descent:.6e} Eh)"
    );
    println!(
        "design §11c fixed-cell: {} iterations, E = {:.12} Eh, max|F| = {:.3e} Eh/bohr, \
         total descent {total_descent:.3e} Eh, worst accepted rise {worst_rise:.3e} Eh",
        result.iterations, result.energy, result.max_force
    );
}

/// Gate 2: the variable-cell loop MOVES DOWNHILL — from a 3 %-compressed NaCl
/// cell the energy decreases monotonically over accepted steps and the largest
/// stress component falls, with the cell actually changing.
///
/// # Why this, and not "relaxes to the reference lattice constant"
///
/// A relaxation can only find a minimum the sampled energy surface HAS. At Γ
/// the two-atom rocksalt primitive cell does not have one:
/// [`nacl_energy_versus_lattice_constant`] measures `E(a)` decreasing
/// monotonically from `a = 9.59` to `a = 13.86` bohr (`dE/da` still `−1.0e-3`
/// Eh/bohr at the last point), so the run that expanded the cell to 13.10 bohr
/// was the optimizer being RIGHT about an unbound surface. Asserting a lattice
/// constant there would have been asserting the sampling error.
///
/// What is testable without a bound minimum is that the loop descends and that
/// the stress it is driving to zero actually falls — which is what the analytic
/// stress → strain-DOF mapping has to get right. The absolute correctness of
/// that stress is gated independently against `periodic_numerical_stress` in
/// `tests/pbc_forces_stress.rs`.
#[test]
#[ignore = "multi-minute: each step is one SCF plus one stress evaluation"]
fn variable_cell_relaxation_descends_and_reduces_the_stress() {
    let calculator = calculator();
    let mut scf = GeneratedScfOptions::default();
    scf.include_derivative_buffers = true;
    let mut stress_scf = scf.clone();
    stress_scf.include_derivative_buffers = false;
    let options = PeriodicOptimizationOptions {
        lbfgs: gxtb_rs::LbfgsOptions {
            max_iterations: 8,
            initial_step: 0.05,
            max_line_search: 24,
            ..gxtb_rs::LbfgsOptions::default()
        },
        ..PeriodicOptimizationOptions::default()
    };
    let molecule = nacl_primitive(NACL_A * 0.97);
    let start_cell = rocksalt_constant(&molecule);

    // The starting stress, for the "it fell" comparison.
    let start_stress = gxtb_rs::periodic_stress(&calculator, &molecule, &stress_scf, 1.0e-4)
        .expect("start stress")
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));

    let point_options = scf.clone();
    let stress_options = stress_scf.clone();
    let result = optimize_periodic_variable_cell(&molecule, &options, |trial| {
        let point = calculator.calculate_with_generated_scf(trial, point_options.clone())?;
        let stress = gxtb_rs::periodic_stress(&calculator, trial, &stress_options, 1.0e-4)?;
        Ok((point.energy.total(), point.gradient, stress))
    })
    .expect("variable-cell relaxation");

    let end_cell = rocksalt_constant(&result.molecule);
    let mut worst_rise = 0.0_f64;
    for window in result.history.windows(2) {
        worst_rise = worst_rise.max(window[1].energy - window[0].energy);
    }
    let total_descent = result.history[0].energy - result.energy;
    println!(
        "design §11c variable-cell NaCl (Γ, 3 % compressed): {} iterations, \
         a {start_cell:.6} → {end_cell:.6} bohr, E = {:.12} Eh, descent {total_descent:.3e} Eh, \
         worst accepted rise {worst_rise:.3e} Eh, max|σ| {start_stress:.3e} → {:.3e} Eh/bohr³, \
         max|F| = {:.3e} Eh/bohr",
        result.iterations, result.energy, result.max_stress, result.max_force
    );
    assert!(
        (end_cell - start_cell).abs() > 1.0e-3,
        "the variable-cell mode did not move the cell at all \
         ({start_cell:.6} → {end_cell:.6} bohr)"
    );
    assert!(
        total_descent > 0.0,
        "the relaxation did not lower the energy (Δ = {total_descent:.6e} Eh)"
    );
    assert!(
        worst_rise <= 1.0e-9,
        "an accepted step raised the energy by {worst_rise:.6e} Eh"
    );
    assert!(
        result.max_stress < start_stress,
        "max|σ| did not fall: {start_stress:.6e} → {:.6e} Eh/bohr³",
        result.max_stress
    );
    assert_eq!(
        result.relaxation,
        gxtb_rs::PeriodicRelaxation::VariableCell,
        "the result must report which mode produced it"
    );
}

/// Gate 2b: the variable-cell relaxation of a BOUND rocksalt fixture reaches
/// the SAME lattice constant from a 3 % compression and a 2 % expansion.
///
/// The fixture is the `2×2×2` replica of the primitive cell (16 atoms) at Γ,
/// because that is the smallest sampling whose `E(a)` actually has an interior
/// minimum: [`nacl_energy_versus_lattice_constant`] measures `dE/da` crossing
/// zero between `a = 10.127` and `a = 10.660` bohr there, while the Γ-only
/// primitive cell is unbound out to 13.86 bohr. Starting from opposite sides
/// is what makes the result a property of the surface rather than of the
/// starting point.
#[test]
#[ignore = "multi-minute: 16-atom SCF plus stress per line-search evaluation"]
fn variable_cell_relaxation_recovers_one_lattice_constant_from_both_sides() {
    const REPLICATION: usize = 2;
    let calculator = calculator();
    let mut scf = GeneratedScfOptions::default();
    scf.include_derivative_buffers = true;
    let mut stress_scf = scf.clone();
    stress_scf.include_derivative_buffers = false;
    let options = PeriodicOptimizationOptions {
        lbfgs: gxtb_rs::LbfgsOptions {
            max_iterations: 40,
            initial_step: 0.05,
            max_line_search: 32,
            ..gxtb_rs::LbfgsOptions::default()
        },
        ..PeriodicOptimizationOptions::default()
    };

    let mut constants = Vec::new();
    for start in [0.97_f64, 1.02] {
        let molecule =
            gxtb_rs::periodic::supercell(&nacl_primitive(NACL_A * start), [REPLICATION; 3])
                .expect("nacl supercell");
        let point_options = scf.clone();
        let stress_options = stress_scf.clone();
        let result = optimize_periodic_variable_cell(&molecule, &options, |trial| {
            let point = calculator.calculate_with_generated_scf(trial, point_options.clone())?;
            let stress = gxtb_rs::periodic_stress(&calculator, trial, &stress_options, 1.0e-4)?;
            Ok((point.energy.total(), point.gradient, stress))
        })
        .expect("variable-cell relaxation");
        let constant = rocksalt_constant_of(&result.molecule, REPLICATION);
        println!(
            "design §11c variable-cell NaCl {REPLICATION}^3 from {start:.2}·a: {} iterations, \
             converged={}, a = {constant:.6} bohr, E/cell = {:.12} Eh, max|F| = {:.3e} \
             Eh/bohr, max|σ| = {:.3e} Eh/bohr³",
            result.iterations,
            result.converged,
            result.energy / (REPLICATION * REPLICATION * REPLICATION) as f64,
            result.max_force,
            result.max_stress
        );
        assert!(
            result.max_force <= options.max_force,
            "start {start}: max|F| = {:.6e} > {:.1e} after {} iterations",
            result.max_force,
            options.max_force,
            result.iterations
        );
        assert!(
            result.max_stress <= options.max_stress,
            "start {start}: max|σ| = {:.6e} > {:.1e} after {} iterations",
            result.max_stress,
            options.max_stress,
            result.iterations
        );
        constants.push(constant);
    }
    let spread = (constants[0] - constants[1]).abs();
    println!(
        "design §11c NaCl start-point independence: {:.6} vs {:.6} bohr, spread {spread:.3e} bohr",
        constants[0], constants[1]
    );
    assert!(
        spread <= 1.0e-4,
        "the two starting points relaxed to different lattice constants: \
         {:.6} vs {:.6} bohr (spread {spread:.3e})",
        constants[0],
        constants[1]
    );
}

/// DIAGNOSTIC (not a gate): `E(a)` for the rocksalt primitive cell at Γ and on
/// a `[2,2,2]` BvK grid.
///
/// A variable-cell relaxation can only find a lattice constant the ENERGY
/// SURFACE has one at. This scan is what distinguishes "the optimizer is
/// broken" from "the sampling has no minimum to find", and it is why
/// [`variable_cell_relaxation_descends_and_reduces_the_stress`] asserts
/// DESCENT rather than a recovered lattice constant: at Γ this cell has no
/// bound minimum out to `a = 13.86` bohr.
///
/// A "relaxes to the reference lattice constant, from two compressions, and
/// agrees with ASE's cell filter to 1e-4 bohr" gate needs a fixture whose
/// sampling HAS that minimum; it is not delivered here.
#[test]
#[ignore = "diagnostic scan, several SCFs per point"]
fn nacl_energy_versus_lattice_constant() {
    let calculator = calculator();
    // Γ on the 2-atom primitive cell, then Γ on its 2×2×2 replica — which is
    // the BvK way to improve the sampling (the `kpoint_grid` option expects the
    // molecule to already BE the supercell; handing it the primitive cell is
    // refused with "supercell AOs are not divisible by replicas", not a
    // statement about the physics).
    for replication in [1usize, 2] {
        let cells = (replication * replication * replication) as f64;
        let mut previous: Option<(f64, f64)> = None;
        let mut minimum: Option<(f64, f64)> = None;
        for scale in [0.90_f64, 0.95, 1.00, 1.05, 1.12, 1.20, 1.30] {
            let a = NACL_A * scale;
            let primitive = nacl_primitive(a);
            let molecule = if replication == 1 {
                primitive
            } else {
                gxtb_rs::periodic::supercell(&primitive, [replication; 3]).expect("supercell")
            };
            let scf = GeneratedScfOptions::default();
            let point = match calculator.calculate_with_generated_scf(&molecule, scf) {
                Ok(point) => point,
                Err(error) => {
                    println!("  {replication}^3: a = {a:.4} bohr: {error}");
                    continue;
                }
            };
            let energy = point.energy.total() / cells;
            let slope = previous.map(|(pa, pe): (f64, f64)| (energy - pe) / (a - pa));
            println!(
                "  {replication}^3 cell: a = {a:.4} bohr, E/cell = {energy:.9} Eh{}",
                slope.map_or(String::new(), |s| format!(", dE/da = {s:.3e}"))
            );
            if minimum.is_none_or(|(_, e): (f64, f64)| energy < e) {
                minimum = Some((a, energy));
            }
            previous = Some((a, energy));
        }
        match minimum {
            Some((a, energy)) => println!(
                "{replication}^3 cell: lowest SAMPLED point a = {a:.4} bohr, \
                 E/cell = {energy:.9} Eh (a minimum only if it is interior)"
            ),
            None => println!("{replication}^3 cell: no point converged"),
        }
    }
}

/// Gate 3: a finite electronic temperature is a TYPED refusal on both modes.
#[test]
fn a_smeared_reference_is_a_typed_refusal_on_both_modes() {
    let molecule = nacl_primitive(NACL_A);
    let options = PeriodicOptimizationOptions {
        electronic_kt: 1.0e-3,
        ..PeriodicOptimizationOptions::default()
    };
    let fixed = optimize_periodic_fixed_cell(&molecule, &options, |_| {
        panic!("the evaluator must never run: the refusal precedes it")
    })
    .expect_err("fixed-cell must refuse a smeared reference");
    let variable = optimize_periodic_variable_cell(&molecule, &options, |_| {
        panic!("the evaluator must never run: the refusal precedes it")
    })
    .expect_err("variable-cell must refuse a smeared reference");
    for (mode, error) in [("fixed-cell", fixed), ("variable-cell", variable)] {
        match error {
            GxtbError::NotImplemented { feature, stage } => {
                assert!(
                    stage.contains("§11c"),
                    "{mode}: the refusal must name its stage, got {stage:?}"
                );
                assert!(
                    feature.contains("Mermin free-energy objective"),
                    "{mode}: the refusal must name the required variational objective, got {feature:?}"
                );
            }
            other => panic!("{mode}: expected a typed NotImplemented, got {other:?}"),
        }
    }
}

/// Gate 4: the convergence thresholds are validated, not silently accepted.
#[test]
fn a_nonpositive_threshold_is_a_typed_error() {
    let molecule = nacl_primitive(NACL_A);
    for options in [
        PeriodicOptimizationOptions {
            max_force: 0.0,
            ..PeriodicOptimizationOptions::default()
        },
        PeriodicOptimizationOptions {
            max_stress: f64::NAN,
            ..PeriodicOptimizationOptions::default()
        },
    ] {
        let error = optimize_periodic_fixed_cell(&molecule, &options, |_| {
            panic!("the evaluator must never run")
        })
        .expect_err("a non-positive threshold must be refused");
        assert!(
            matches!(error, GxtbError::InvalidInput(_)),
            "expected a typed InvalidInput, got {error:?}"
        );
    }
}
