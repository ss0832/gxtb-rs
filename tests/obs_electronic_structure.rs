// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Exposing existing quantities (design §16.2): the converged electronic structure as a returned
//! object — property-list items 11, 13, 14, 15, 16, 17, 18, 21, 22.
//!
//! Every gate here is an IDENTITY of one converged wavefunction, not a
//! reference number: `Tr(PS) = N`, the population ladder summing, the
//! occupations summing to the electron count, and the reference valence
//! electron count minus the molecular charge being that same count. Each is
//! paired with a non-vacuity assert, because a report full of zeros satisfies
//! every one of them.

use gxtb_rs::calculator::properties::{
    ELECTRONIC_STRUCTURE_IDENTITY_TOLERANCE, SpinResolved, electronic_structure_report,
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

fn atom(z: u8, position: [f64; 3]) -> Atom {
    Atom {
        atomic_number: z,
        position,
    }
}

/// The CH3 radical (bohr, doublet) — the crate's standard open-shell fixture.
fn methyl_radical() -> Molecule {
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

fn energy_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options
}

/// Items 13/14/16/17/18/21/22 on water: every identity, measured.
#[test]
fn the_water_report_satisfies_every_identity_and_is_not_vacuous() {
    let calculator = calculator();
    let molecule = water();
    let options = energy_options();
    let state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("water SCF");
    let report = electronic_structure_report(&state, &options).expect("report");

    eprintln!(
        "exposing existing quantities water identities: {:?} (worst {:.3e})",
        report.identities,
        report.identities.worst()
    );
    assert!(
        report.identities.worst() <= ELECTRONIC_STRUCTURE_IDENTITY_TOLERANCE,
        "identity residual {:.3e} exceeds {:.1e}: {:?}",
        report.identities.worst(),
        ELECTRONIC_STRUCTURE_IDENTITY_TOLERANCE,
        report.identities
    );
    assert!(report.converged, "warnings: {:?}", report.warnings);

    // Item 13 / 14 / 16: the matrices are the SCF's own, not empty.
    let nao = report.ao_count();
    assert!(nao >= 6, "water should carry at least 6 AOs, got {nao}");
    assert_eq!(report.core_hamiltonian.nrows(), nao);
    assert_eq!(report.density.nrows(), nao);
    assert!(report.overlap.is_symmetric(1.0e-12), "S is not symmetric");
    assert!(report.density.is_symmetric(1.0e-12), "P is not symmetric");
    // Non-vacuity: an all-zero H0 would satisfy every identity above.
    assert!(
        report.core_hamiltonian.max_abs() > 1.0e-3,
        "H0 is vacuously zero"
    );
    assert!(report.density.max_abs() > 1.0e-3, "P is vacuously zero");
    // The overlap diagonal is 1 for a metric-normalized basis. MEASURED at
    // 1.00000001 on water: the q-vSZP contraction normalization is tabulated,
    // not recomputed, so it carries the parameter file's own ~1e-8 residual.
    // The gate is set just above that measured value rather than at 1e-10,
    // which the basis does not claim.
    let worst_diagonal = (0..nao).fold(0.0_f64, |acc, index| {
        acc.max((report.overlap[(index, index)] - 1.0).abs())
    });
    eprintln!("exposing existing quantities water item 13: max |S_uu - 1| = {worst_diagonal:.3e}");
    assert!(
        worst_diagonal < 2.0e-8,
        "max |S_uu - 1| = {worst_diagonal:.3e}"
    );

    // Item 17: at kt = 0 the occupations are the integer aufbau fill.
    let occupations = match &report.occupations {
        SpinResolved::Restricted(values) => values.clone(),
        SpinResolved::Unrestricted { .. } => panic!("water is closed shell"),
    };
    assert!(
        occupations
            .iter()
            .all(|f| f.abs() < 1.0e-12 || (f - 2.0).abs() < 1.0e-12),
        "kt = 0 occupations are not integer: {occupations:?}"
    );
    assert!(
        (occupations.iter().sum::<f64>() - report.electron_count).abs() < 1.0e-12,
        "occupations do not sum to the electron count"
    );

    // Item 18: at kt = 0 the level is the HOMO/LUMO midpoint, a finite number.
    let level = *report.fermi_level.restricted().expect("restricted level");
    assert!(level.is_finite(), "Fermi level is {level}");

    // Item 22: the population ladder. AO -> shell -> atom, exactly.
    let mulliken = &report.mulliken;
    assert_eq!(mulliken.ao.len(), nao);
    assert_eq!(mulliken.shell.len(), report.shell_count());
    assert_eq!(mulliken.atomic_charges.len(), molecule.len());
    let mut rebuilt_shell = vec![0.0; report.shell_count()];
    for (ao, population) in mulliken.ao.iter().enumerate() {
        rebuilt_shell[mulliken.ao_shell[ao]] += population;
    }
    let worst_shell = rebuilt_shell
        .iter()
        .zip(mulliken.shell.iter())
        .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
    assert!(
        worst_shell < 1.0e-12,
        "per-AO populations do not sum to the per-shell ones: {worst_shell:.3e}"
    );
    let mut rebuilt_atomic = vec![0.0; molecule.len()];
    for (shell, charge) in mulliken.shell_charges.iter().enumerate() {
        rebuilt_atomic[mulliken.shell_atoms[shell]] += charge;
    }
    let worst_atomic = rebuilt_atomic
        .iter()
        .zip(mulliken.atomic_charges.iter())
        .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
    assert!(
        worst_atomic < 1.0e-12,
        "shell charges do not sum to the atomic ones: {worst_atomic:.3e}"
    );
    // Non-vacuity: water is polar, so the charges are far from zero.
    let largest = mulliken
        .atomic_charges
        .iter()
        .fold(0.0_f64, |acc, q| acc.max(q.abs()));
    assert!(
        largest > 0.1,
        "the Mulliken charges are vacuously small ({largest:.3e}); the ladder gates prove nothing"
    );

    // Item 21: the reference valence electron count is a real number, and it
    // is what the charges are measured against.
    eprintln!(
        "exposing existing quantities water item 21: reference valence electrons = {}, molecular charge = {}, N = {}",
        report.reference_valence_electrons, report.molecular_charge, report.electron_count
    );
    // MEASURED at 7.99999999995016: the tabulated `ps_reference_occ` values do
    // not sum to an exact integer (a 5e-11 residual of the parameter file),
    // which is why the report's own identity tolerance is 1e-9 and not 0.
    assert!(
        (report.reference_valence_electrons - 8.0).abs() < 1.0e-9,
        "water's valence reference should be 8 (O 6 + 2 x H 1), got {}",
        report.reference_valence_electrons
    );

    // Item 11: the EEQ-BC charges are present, and they are NOT the Mulliken
    // charges — the assert that proves the accessor did not just alias item 22.
    assert!(report.eeq_charges_are_seeded, "{:?}", report.warnings);
    assert_eq!(report.eeq_charges.len(), molecule.len());
    let separation = report
        .eeq_charges
        .iter()
        .zip(mulliken.atomic_charges.iter())
        .fold(0.0_f64, |acc, (eeq, mulliken)| {
            acc.max((eeq - mulliken).abs())
        });
    eprintln!(
        "exposing existing quantities water item 11: EEQ {:?} vs Mulliken {:?} (max separation {separation:.3e})",
        report.eeq_charges, mulliken.atomic_charges
    );
    assert!(
        separation > 1.0e-3,
        "the EEQ charges are indistinguishable from the Mulliken ones ({separation:.3e}); item 11 \
         would be an alias of item 22"
    );
}

/// Item 17/18 at a finite electronic temperature: the occupations must be the
/// FERMI ones (fractional near the gap), not the integer fill with the same sum.
#[test]
fn a_smeared_run_reports_fractional_occupations_and_a_finite_level() {
    let calculator = calculator();
    let molecule = water();
    let mut options = energy_options();
    // Large enough that water's gap really smears; the point is the fill, not
    // a physical temperature.
    options.scf.electronic_kt = Some(0.25);
    let state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("smeared SCF");
    let report = electronic_structure_report(&state, &options).expect("report");

    let occupations = report.occupations.restricted().expect("restricted").clone();
    let fractional = occupations
        .iter()
        .filter(|f| **f > 1.0e-6 && **f < 2.0 - 1.0e-6)
        .count();
    eprintln!(
        "exposing existing quantities smeared water: kt = {}, level = {}, occupations = {:?}",
        report.electronic_kt,
        report.fermi_level.restricted().copied().unwrap_or(f64::NAN),
        occupations
    );
    assert!(
        fractional >= 2,
        "kt = {} produced {fractional} fractional occupations; the report is carrying the aufbau \
         fill, not the SCF's own filling",
        report.electronic_kt
    );
    assert!(
        (occupations.iter().sum::<f64>() - report.electron_count).abs() < 1.0e-10,
        "the smeared occupations do not sum to the electron count"
    );
    assert!(
        report
            .fermi_level
            .restricted()
            .copied()
            .unwrap_or(f64::NAN)
            .is_finite(),
        "no Fermi level at kt > 0"
    );
    assert!(
        report.identities.worst() <= ELECTRONIC_STRUCTURE_IDENTITY_TOLERANCE,
        "smeared identities: {:?}",
        report.identities
    );
}

/// Item 18 open shell: the alpha and beta channels are SEPARATE numbers, and
/// the result type says which is which.
#[test]
fn an_open_shell_report_keeps_the_two_spin_channels_apart() {
    let calculator = calculator();
    let molecule = methyl_radical();
    let options = energy_options();
    let state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("CH3 SCF");
    let report = electronic_structure_report(&state, &options).expect("report");

    assert!(report.is_open_shell());
    assert!(
        report.occupations.is_open_shell() && report.fermi_level.is_open_shell(),
        "the report collapsed the two channels"
    );
    assert!(
        report.occupations.restricted().is_none(),
        "an open-shell report must not offer a restricted channel"
    );

    let alpha: f64 = report.occupations.alpha().iter().sum();
    let beta: f64 = report.occupations.beta().iter().sum();
    eprintln!(
        "exposing existing quantities CH3: N_alpha = {alpha}, N_beta = {beta}, E_F(alpha) = {}, E_F(beta) = {}",
        report.fermi_level.alpha(),
        report.fermi_level.beta()
    );
    assert!(
        (alpha - beta - 1.0).abs() < 1.0e-10,
        "a doublet must carry exactly one more alpha electron: {alpha} vs {beta}"
    );
    // Non-vacuity of "separate": the two levels really differ.
    let separation = (report.fermi_level.alpha() - report.fermi_level.beta()).abs();
    assert!(
        separation > 1.0e-6,
        "the two Fermi levels agree to {separation:.3e}; the open-shell gate proves nothing"
    );
    assert!(
        report.identities.worst() <= ELECTRONIC_STRUCTURE_IDENTITY_TOLERANCE,
        "CH3 identities: {:?}",
        report.identities
    );
    assert!(
        report.alpha_density.is_some() && report.beta_density.is_some(),
        "item 16 must carry both spin densities for an open shell"
    );
}

/// Item 21 on a charged species: the reference count is the NEUTRAL valence
/// count, and the molecular charge is what separates it from `N`.
#[test]
fn the_reference_valence_count_is_charge_independent() {
    let calculator = calculator();
    let options = energy_options();
    let neutral = water();
    let cation = Molecule::with_charge_and_multiplicity(neutral.atoms().to_vec(), 1, 2)
        .expect("water cation");

    let neutral_report = electronic_structure_report(
        &calculator
            .generate_scf_state(&neutral, options.clone())
            .expect("neutral SCF"),
        &options,
    )
    .expect("neutral report");
    let cation_report = electronic_structure_report(
        &calculator
            .generate_scf_state(&cation, options.clone())
            .expect("cation SCF"),
        &options,
    )
    .expect("cation report");

    eprintln!(
        "exposing existing quantities item 21: neutral ref {} / N {} ; cation ref {} / N {} (charge {})",
        neutral_report.reference_valence_electrons,
        neutral_report.electron_count,
        cation_report.reference_valence_electrons,
        cation_report.electron_count,
        cation_report.molecular_charge
    );
    assert!(
        (neutral_report.reference_valence_electrons - cation_report.reference_valence_electrons)
            .abs()
            < 1.0e-12,
        "the reference valence count must not depend on the molecular charge"
    );
    assert_eq!(cation_report.molecular_charge, 1);
    assert!(
        (cation_report.electron_count - (neutral_report.electron_count - 1.0)).abs() < 1.0e-10,
        "the cation must carry one electron fewer"
    );
    assert!(
        cation_report.identities.worst() <= ELECTRONIC_STRUCTURE_IDENTITY_TOLERANCE,
        "cation identities: {:?}",
        cation_report.identities
    );
}
