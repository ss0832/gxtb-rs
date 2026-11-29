// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! CPCM-X (electrostatic core) end-to-end gates: energy, analytic gradient and
//! analytic Hessian, closed AND open shell.
//!
//! The unit gates in `solvation::cpcm` pin the cavity in isolation (Born-ion
//! identity, fixed-charge gradient FD, operator definiteness). These gates pin
//! the INTEGRATION: the operator must reach the Fock matrix during the SCF,
//! the charge-response leg must reach the force, and the CPSCF solvation
//! channel plus the frozen row must reach the Hessian. Each of those is a
//! place where CPCM could silently fall off the path ALPB wired, because the
//! two share it.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const PARAMETERS: &str = "data/parameters";

fn calculator() -> GxtbCalculator {
    let store = ParameterStore::from_path(PARAMETERS).expect("parameters");
    GxtbCalculator::new(store)
}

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

/// Hydroxyl radical: a doublet, so the whole chain runs unrestricted.
fn hydroxyl() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.3, 1.82],
            },
        ],
        0,
        2,
    )
    .expect("hydroxyl radical")
}

fn cpcm_options(solvent: &str) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.solvation =
        Some(SolvationRequest::cpcm_from_solvent_name(PARAMETERS, solvent).expect("solvent"));
    options
}

/// CPCM must stabilize, and a more polar continuum must stabilize MORE.
///
/// The conductor factor `f(ε) = (ε−1)/(ε+½)` is monotone in ε and the operator
/// is negative semidefinite, so `E(ε = 80) ≤ E(ε = 2) ≤ E(gas)` — an ordering
/// that survives density relaxation because each SCF minimizes its own total.
/// A sign error anywhere in the chain (operator, Fock coupling, energy
/// bookkeeping) inverts it.
#[test]
fn a_more_polar_continuum_stabilizes_more() {
    let calc = calculator();
    let molecule = water();

    let gas = calc
        .calculate_with_generated_scf(&molecule, GeneratedScfOptions::default())
        .expect("gas")
        .energy
        .total();
    let energy_at = |dielectric: f64| -> f64 {
        let mut options = GeneratedScfOptions::default();
        options.solvation = Some(
            SolvationRequest::cpcm_from_dielectric(PARAMETERS, dielectric).expect("dielectric"),
        );
        calc.calculate_with_generated_scf(&molecule, options)
            .expect("solvated")
            .energy
            .total()
    };
    let weak = energy_at(2.0);
    let strong = energy_at(80.0);

    assert!(
        strong < weak && weak < gas,
        "expected E(eps=80) < E(eps=2) < E(gas), got {strong:.8} / {weak:.8} / {gas:.8}"
    );
    // And the effect must be a real solvation energy, not round-off.
    assert!(
        gas - strong > 1.0e-3,
        "water in an eps=80 continuum gained only {:.3e} Eh",
        gas - strong
    );
}

/// The analytic force matches a finite difference of the SCF total energy —
/// closed shell.
///
/// This exercises the full chain at once: the operator in the Fock (otherwise
/// the FD energy and the analytic gradient describe different functionals),
/// the fixed-charge geometry gradient, and the Mulliken charge-response leg
/// (dropping it leaves a smooth, plausible, wrong force — the same failure
/// mode ALPB's gate guards).
#[test]
fn the_cpcm_analytic_force_matches_finite_differences() {
    let calc = calculator();
    let molecule = water();
    let options = cpcm_options("water");

    let analytic = calc
        .calculate_with_generated_scf(&molecule, options.clone())
        .expect("solvated")
        .gradient;

    let base: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let step = 5.0e-4;
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for atom in 0..base.len() {
        for axis in 0..3 {
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus[atom][axis] += step;
            minus[atom][axis] -= step;
            let displaced_energy = |positions: &Vec<[f64; 3]>| -> f64 {
                let atoms: Vec<Atom> = molecule
                    .atoms()
                    .iter()
                    .zip(positions.iter())
                    .map(|(atom, position)| Atom {
                        atomic_number: atom.atomic_number,
                        position: *position,
                    })
                    .collect();
                let displaced = Molecule::new(atoms, molecule.total_charge()).expect("displaced");
                calc.calculate_with_generated_scf(&displaced, options.clone())
                    .expect("displaced energy")
                    .energy
                    .total()
            };
            let reference = (displaced_energy(&plus) - displaced_energy(&minus)) / (2.0 * step);
            worst = worst.max((analytic[atom][axis] - reference).abs());
            scale = scale.max(reference.abs());
        }
    }
    println!(
        "CPCM closed-shell force vs FD (step {step:.1e}): max dev {worst:.3e} Eh/bohr, \
         max |dE/dR| = {scale:.3e}"
    );
    assert!(
        scale > 1.0e-3,
        "the fixture's forces are too small to test: max |dE/dR| = {scale:.3e}"
    );
    // TIGHTENED from 5e-6 to the measurement: 1.53e-8 Eh/bohr on forces of
    // 7.1e-2, i.e. 2e-7 relative, which is the FD reference's own O(h^2)
    // truncation at h = 5e-4. The analytic side is unchanged by the Jet-valued CPCM-X charges work
    // (the CPCM force is bit-identical, `solvation::cpcm` legacy force gate);
    // the old threshold simply had 300x of unused room.
    assert!(
        worst < 1.5e-7,
        "CPCM analytic force vs FD: max dev {worst:.3e} Eh/bohr (max |dE/dR| = {scale:.3e})"
    );
}

/// The analytic force matches finite differences — OPEN shell.
///
/// The solvation operator couples to TOTAL Mulliken charges, so the
/// unrestricted path shares the closed-shell wiring — but "shares" is a claim
/// about code, and this gate is what makes it a fact about physics: the UHF
/// charge-response leg and the spin-resolved SCF both sit between the operator
/// and this number.
#[test]
fn the_open_shell_cpcm_force_matches_finite_differences() {
    let calc = calculator();
    let molecule = hydroxyl();
    let options = cpcm_options("water");

    let analytic = calc
        .calculate_with_generated_scf(&molecule, options.clone())
        .expect("solvated radical")
        .gradient;

    let base: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let step = 5.0e-4;
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for atom in 0..base.len() {
        for axis in 0..3 {
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus[atom][axis] += step;
            minus[atom][axis] -= step;
            let displaced_energy = |positions: &Vec<[f64; 3]>| -> f64 {
                let atoms: Vec<Atom> = molecule
                    .atoms()
                    .iter()
                    .zip(positions.iter())
                    .map(|(atom, position)| Atom {
                        atomic_number: atom.atomic_number,
                        position: *position,
                    })
                    .collect();
                let displaced = Molecule::with_charge_and_multiplicity(
                    atoms,
                    molecule.total_charge(),
                    molecule.spin_multiplicity(),
                )
                .expect("displaced");
                calc.calculate_with_generated_scf(&displaced, options.clone())
                    .expect("displaced energy")
                    .energy
                    .total()
            };
            let reference = (displaced_energy(&plus) - displaced_energy(&minus)) / (2.0 * step);
            worst = worst.max((analytic[atom][axis] - reference).abs());
            scale = scale.max(reference.abs());
        }
    }
    println!(
        "CPCM open-shell force vs FD (step {step:.1e}): max dev {worst:.3e} Eh/bohr, \
         max |dE/dR| = {scale:.3e}"
    );
    assert!(
        scale > 1.0e-3,
        "the radical fixture's forces are too small to test: max |dE/dR| = {scale:.3e}"
    );
    // TIGHTENED from 5e-6 to the measurement: 2.87e-8 Eh/bohr. The radical's
    // forces are 40x smaller than water's, so the same FD truncation is a
    // larger RELATIVE number; 3e-7 keeps a 10x margin over the measurement.
    assert!(
        worst < 3.0e-7,
        "open-shell CPCM force vs FD: max dev {worst:.3e} Eh/bohr"
    );
}

/// The analytic Hessian matches the numerical one, closed AND open shell.
///
/// Two separate pieces must both be present for this to pass: the frozen
/// solvation row (the semi-analytic FD of the analytic solvation gradient) and
/// the CPSCF solvation kernel channel (`K·δP = shell_map(G·mulliken(δP))`).
/// ALPB's history is the warning here: adding a correct frozen block while the
/// kernel channel was missing made its Hessian WORSE, and only per-term
/// attribution found it. CPCM enters through the same dispatcher, so a
/// method-dispatch mistake would reproduce exactly that failure — which is why
/// the gate covers both spins at the full-matrix level.
///
/// The reference step is 2.5e-3 bohr because the deviation was measured to be
/// the REFERENCE's truncation, not the analytic side's: sweeping the numerical
/// step 5e-3 → 2.5e-3 → 1.25e-3 moved the worst deviation 9.3e-6 → 2.1e-6 →
/// 2.1e-7 — pure O(h²), converging TOWARD the analytic matrix. Loosening the
/// tolerance instead would have hidden real defects behind the reference's
/// noise floor.
#[test]
fn the_cpcm_analytic_hessian_matches_the_numerical_one() {
    use gxtb_rs::hessian::numerical::numerical_hessian;
    use gxtb_rs::{HessianOptions, analytic_hessian};

    let calc = calculator();
    for (label, molecule) in [("water (RHF)", water()), ("hydroxyl (UHF)", hydroxyl())] {
        let options = cpcm_options("water");
        let analytic = analytic_hessian(&calc, &molecule, &options)
            .unwrap_or_else(|e| panic!("{label}: analytic Hessian: {e}"));
        let reference = numerical_hessian(
            &calc,
            &molecule,
            &options,
            &HessianOptions {
                step_bohr: 2.5e-3,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{label}: numerical Hessian: {e}"));

        let n = 3 * molecule.len();
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for a in 0..n {
            for b in 0..n {
                worst = worst.max((analytic[(a, b)] - reference[(a, b)]).abs());
                scale = scale.max(reference[(a, b)].abs());
            }
        }
        println!(
            "CPCM analytic vs numerical Hessian [{label}]: max dev {worst:.3e} Eh/bohr^2, \
             max |H| = {scale:.3e}"
        );
        assert!(
            scale > 1.0e-2,
            "{label}: the Hessian is too small to test (max |H| = {scale:.3e})"
        );
        // NOT tightened: measured 2.13e-6 (RHF) and 3.56e-6 (UHF) against the
        // 5e-6 threshold, so the margin is 1.4x and it is the REFERENCE's
        // truncation (the docstring above traces the O(h^2) sweep), not the
        // analytic side's error. The Jet-valued CPCM-X charges work removed the `charge.alpb` F_R
        // row's own FD error, measured at 6e-8 Eh/bohr^2 in `jet::cpcm_slice`
        // gate 5 — two orders below what this gate can resolve, so this number
        // did not move. The frozen-P CPCM block is still a semi-analytic FD row
        // (`hessian::frozen_total`), which is what keeps the margin at 1.4x.
        assert!(
            worst < 5.0e-6,
            "{label}: CPCM analytic vs numerical Hessian: max dev {worst:.3e} Eh/bohr² \
             (max |H| = {scale:.3e})"
        );
    }
}

/// A periodic cell is refused — CPCM's cavity is a cluster construction.
#[test]
fn a_periodic_cell_is_refused() {
    let calc = calculator();
    let mut molecule = water();
    molecule.set_cell(Some(
        gxtb_rs::periodic::Lattice::new([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]])
            .expect("cell"),
    ));
    let error = calc
        .calculate_with_generated_scf(&molecule, cpcm_options("water"))
        .expect_err("periodic CPCM must be refused")
        .to_string();
    assert!(
        error.contains("molecular-only"),
        "the refusal must say why: {error}"
    );
}
