// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! References that the SCF leaves on a saddle of their energy
//! (`response::saddle_reference`).
//!
//! Before the fix, the default SCF of rock-salt MgO (a = 4.21 Angstrom) and
//! LiH (a = 4.08 Angstrom) stopped on saddles in the orbital rotations with
//! no warning (lowest eigenvalue of the electronic Hessian -0.353 and
//! -0.0151 Eh), and LiH sheared by 4e-4 jumped to another stationary point
//! 1.6e-3 Eh lower, so its stress did not follow its energy. The default SCF
//! of ferrocene (-0.241 Eh) and of the cobaltocene radical (-0.113 Eh)
//! stopped on saddles too, as the reference g-xTB program does.
//!
//! What these tests hold the code to:
//! - for MgO, LiH and LiH with its atoms moved off the symmetric sites, the
//!   state returned by default is a minimum (lowest eigenvalue above the
//!   saddle bound) and not above any state that three mixers reach with the
//!   step switched off;
//! - for four saddles of the official records (W(CH3)6 restricted, FeCl2
//!   and CeCl3 and the cobaltocene radical unrestricted), the default energy
//!   is the reference program's (within 1e-6 Eh) and bit-identical to the
//!   run with the probe off; the saddle is reported with one RESULT LIKELY
//!   WRONG line, a derivative carries its own line, and `descend_saddle`
//!   reaches a minimum below it; with `saddle_check = Off` there is neither
//!   report nor line;
//! - a molecule with a main-group metal only (methyllithium) and an organic
//!   one (water) are not probed by default, and are minima when every
//!   molecule is probed;
//! - a molecule whose default mixer fails at tight tolerances (ferrocene)
//!   is retried, with the settling on and off, and says once that the retry
//!   may have reached another solution than the reference program's;
//! - along a shear ladder of LiH (six strains from -1e-3 to 1e-3 and the
//!   cell itself) the energy is smooth (the curvatures extrapolated from two
//!   pairs of steps agree) and the stress matches its central difference;
//! - crystals and molecules whose SCF already stops on a minimum (NaCl,
//!   LiF, Si, a water box, water, caffeine, the CH3 radical, nickelocene)
//!   are not touched: no report and the same energy, to the bit, as with
//!   the step switched off; a cell kept that way says once that it was not
//!   checked, a molecule says nothing;
//! - with the step switched off, a cell's saddle is kept and one warning says
//!   that the state was not checked.
use gxtb_rs::accel::MixerKind;
use gxtb_rs::diagnostics::warning_sink::capture;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::saddle_reference::SADDLE_CURVATURE;
use gxtb_rs::response::stability::{StabilityChannel, StabilityOptions, stability_from_state};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.0 / 0.529177210544;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn fcc2(z1: u8, z2: u8, a: f64, shift: f64) -> Molecule {
    let h = a * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom { atomic_number: z1, position: [1.25 * shift, 0.0, 0.0] },
            Atom { atomic_number: z2, position: [h, h + shift, h] },
        ],
        0,
    )
    .expect("crystal")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

fn diamond(z: u8, a: f64) -> Molecule {
    let h = a * ANGSTROM / 2.0;
    let q = a * ANGSTROM / 4.0;
    Molecule::new(vec![Atom { atomic_number: z, position: [0.0; 3] }, Atom { atomic_number: z, position: [q, q, q] }], 0)
        .expect("diamond")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

fn water_box() -> Molecule {
    let l = 9.0;
    Molecule::new(
        vec![
            Atom { atomic_number: 8, position: [0.0, 0.0, -0.143225] },
            Atom { atomic_number: 1, position: [0.07, 1.489554, 1.136548] },
            Atom { atomic_number: 1, position: [0.0, -1.42, 1.18] },
        ],
        0,
    )
    .expect("water")
    .with_cell(Lattice::new([[l, 0.0, 0.3], [0.0, l + 0.5, 0.0], [0.2, 0.0, l - 0.4]]).expect("cell"))
}

fn tight() -> GeneratedScfOptions {
    let mut o = GeneratedScfOptions::default();
    o.scf.energy_tolerance = 1e-12;
    o.scf.density_tolerance = 1e-10;
    o.scf.residual_tolerance = 1e-9;
    o.include_derivative_buffers = false;
    o
}

fn kept() -> GeneratedScfOptions {
    let mut o = tight();
    o.settle_degenerate_shell = false;
    o
}

fn parity(name: &str, multiplicity: u8) -> Molecule {
    let base = Molecule::from_xyz_file(
        format!("validation/oracle/parity_cases/{name}.xyz"),
        gxtb_rs::molecule::CoordinateUnit::Angstrom,
    )
    .expect("xyz");
    Molecule::with_charge_and_multiplicity(base.atoms().to_vec(), 0, multiplicity).expect("molecule")
}

fn lowest(calculator: &GxtbCalculator, molecule: &Molecule) -> (f64, f64) {
    let mut state = calculator.generate_scf_state(molecule, tight()).expect("scf");
    let mut analysis = StabilityOptions::default();
    analysis.channels = vec![if molecule.spin_multiplicity() == 1 {
        StabilityChannel::InternalReal
    } else {
        StabilityChannel::UnrestrictedInternal
    }];
    analysis.n_roots = 1;
    let report = stability_from_state(&mut state, &tight(), &analysis).expect("stability");
    (state.scf.energy_electronic, report.reports[0].lowest)
}

#[test]
fn a_saddle_left_by_the_scf_of_a_cell_is_followed_down_to_a_minimum() {
    let calculator = calculator();
    let mut failures = Vec::new();
    for (name, crystal) in [
        ("MgO", fcc2(12, 8, 4.21, 0.0)),
        ("LiH", fcc2(3, 1, 4.08, 0.0)),
        ("LiH off-site", fcc2(3, 1, 4.0, 0.04)),
    ] {
        let reference = [None, Some(MixerKind::Gdm), Some(MixerKind::Cdiis)]
            .into_iter()
            .filter_map(|mixer| {
                let mut o = kept();
                o.scf.mixer = mixer;
                let (state, _) = capture(|| calculator.generate_scf_state(&crystal, o));
                state.ok().map(|s| s.scf.energy_electronic)
            })
            .fold(f64::INFINITY, f64::min);
        let (state, warnings) = capture(|| calculator.generate_scf_state(&crystal, tight()));
        let state = state.expect("scf");
        let report = state.saddle_reference.clone();
        let (energy, curvature) = lowest(&calculator, &crystal);
        println!(
            "{name}: lowest kept state {reference:.10}, default {energy:.10}, curvature {curvature:.3e}, report {report:?}, warnings {warnings:?}"
        );
        if curvature < SADDLE_CURVATURE {
            failures.push(format!("{name}: the default state is a saddle (curvature {curvature:.3e} Eh)"));
        }
        if energy > reference + 1e-9 {
            failures.push(format!("{name}: {energy:.10} lies above a kept state {reference:.10}"));
        }
        let (plain, _) = capture(|| calculator.generate_scf_state(&crystal, kept()));
        let plain_saddle = plain.as_ref().is_ok_and(|p| p.scf.energy_electronic > energy + 1e-6);
        if plain_saddle && !report.as_ref().is_some_and(|r| r.settled && r.descents > 0) {
            failures.push(format!("{name}: no descent was reported ({report:?})"));
        }
        if !plain_saddle && plain.is_ok() && report.is_some() {
            failures.push(format!("{name}: a state that was a minimum got a report ({report:?})"));
        }
        if !warnings.is_empty() {
            failures.push(format!("{name}: a settled state warned: {warnings:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

fn official_energy(name: &str) -> f64 {
    let text = std::fs::read_to_string(format!("validation/oracle/parity_cases/{name}.engrad")).expect("engrad");
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if line.contains("current total energy") {
            return lines.nth(1).expect("energy line").trim().parse().expect("energy");
        }
    }
    panic!("{name}: no energy");
}

fn default_options() -> GeneratedScfOptions {
    let mut o = GeneratedScfOptions::default();
    o.include_derivative_buffers = false;
    o
}

fn total(calculator: &GxtbCalculator, molecule: &Molecule, state: &gxtb_rs::GeneratedScfState) -> f64 {
    calculator.calculate(molecule, &state.electronic_state).expect("energy").energy.total()
}

struct Reference {
    name: &'static str,
    molecule: Molecule,
    official: f64,
    restricted: bool,
}

fn official_record(set: &str, id: &str) -> Reference {
    let text = std::fs::read_to_string(format!("validation/oracle/official-v2.0.1/{set}/{id}.json")).expect("record");
    let field = |key: &str| -> f64 {
        let at = text.find(&format!("\"{key}\"")).expect(key);
        let rest = &text[at + key.len() + 3..];
        let end = rest.find([',', '}', '\n']).expect("end");
        rest[..end].trim().parse().expect(key)
    };
    let input = &text[text.find("\"input\"").expect("input")..];
    let at = input.find("\"total_eh\"").expect("total");
    let rest = &input[at + 11..];
    let official: f64 = rest[..rest.find([',', '}']).expect("end")].trim().trim_start_matches(':').trim().parse().expect("energy");
    let path = if set == "distorted" {
        format!("validation/oracle/structures/{id}.xyz")
    } else {
        format!("validation/oracle/official-v2.0.1/{set}/{id}.input.xyz")
    };
    let base = Molecule::from_xyz_file(path, gxtb_rs::molecule::CoordinateUnit::Angstrom).expect("xyz");
    let uhf = field("uhf") as u8;
    let molecule = Molecule::with_charge_and_multiplicity(base.atoms().to_vec(), field("charge") as i32, uhf + 1).expect("molecule");
    Reference { name: Box::leak(id.to_string().into_boxed_str()), molecule, official, restricted: uhf == 0 }
}

/// Saddles of the official records whose default state is the reference
/// program's: a closed-shell d-block molecule (W(CH3)6), an open-shell 3d
/// one (FeCl2, quintet), a 4f one (CeCl3, doublet), and the cobaltocene
/// radical of `parity_cases`.
fn saddle_references() -> Vec<Reference> {
    let cobaltocene = Reference {
        name: "cobaltocene",
        molecule: parity("metallocenes/cobaltocene", 2),
        official: official_energy("metallocenes/cobaltocene"),
        restricted: false,
    };
    vec![
        official_record("organometallic", "om26_WMe6"),
        official_record("distorted", "A026_FeCl2"),
        official_record("distorted", "A058_CeCl3"),
        cobaltocene,
    ]
}

#[test]
fn a_molecule_keeps_the_reference_programs_state_and_says_its_saddle() {
    use gxtb_rs::response::saddle_reference::{SaddleCheck, WARNING_PREFIX};
    let calculator = calculator();
    let mut failures = Vec::new();
    for Reference { name, molecule, official, restricted } in saddle_references() {
        let (state, warnings) = capture(|| calculator.generate_scf_state(&molecule, default_options()));
        let state = state.expect("scf");
        let energy = total(&calculator, &molecule, &state);
        println!("{name}: default {energy:.10}, official {official:.10}, report {:?}", state.saddle_reference);
        if (energy - official).abs() > 1e-6 {
            failures.push(format!("{name}: default {energy:.10} is not the reference program's {official:.10}"));
        }
        let mut off = default_options();
        off.saddle_check = SaddleCheck::Off;
        let (unchecked, unchecked_warnings) = capture(|| calculator.generate_scf_state(&molecule, off));
        let unchecked = unchecked.expect("scf");
        if state.scf.energy_electronic.to_bits() != unchecked.scf.energy_electronic.to_bits() {
            failures.push(format!("{name}: the probe moved the state"));
        }
        if unchecked.saddle_reference.is_some() || unchecked_warnings.iter().any(|w| w.starts_with(WARNING_PREFIX)) {
            failures.push(format!("{name}: saddle_check = Off still probed ({:?}, {unchecked_warnings:?})", unchecked.saddle_reference));
        }
        let curvature = state.saddle_reference.as_ref().and_then(|r| r.kept_saddle);
        if !curvature.is_some_and(|c| c < SADDLE_CURVATURE) {
            failures.push(format!("{name}: the saddle was not reported ({:?})", state.saddle_reference));
        }
        let said = warnings.iter().filter(|w| w.starts_with(WARNING_PREFIX) && w.contains("RESULT LIKELY WRONG")).count();
        if said != 1 {
            failures.push(format!("{name}: {said} saddle lines: {warnings:?}"));
        }
        match gxtb_rs::response::degenerate_shell::derivative_warning(&state, "analytic Hessian") {
            Some(line) if line.contains("RESULT LIKELY WRONG") && line.contains("analytic Hessian") => {}
            other => failures.push(format!("{name}: no derivative line ({other:?})")),
        }
        // Opt-in descent, at tight tolerances so that the curvature of the
        // state reached is resolved.
        let mut down = tight();
        down.descend_saddle = true;
        let (descended, _) = capture(|| calculator.generate_scf_state(&molecule, down.clone()));
        let mut descended = descended.expect("descended scf");
        if !(descended.scf.energy_electronic < state.scf.energy_electronic - 1e-6) {
            failures.push(format!(
                "{name}: descend_saddle did not go below the saddle ({:.10} vs {:.10})",
                descended.scf.energy_electronic, state.scf.energy_electronic
            ));
        }
        let mut analysis = StabilityOptions::default();
        analysis.channels = vec![if restricted { StabilityChannel::InternalReal } else { StabilityChannel::UnrestrictedInternal }];
        analysis.n_roots = 1;
        let curvature = stability_from_state(&mut descended, &down, &analysis).expect("stability").reports[0].lowest;
        println!("{name}: descended {:.10}, curvature {curvature:.3e}", descended.scf.energy_electronic);
        if curvature < SADDLE_CURVATURE {
            failures.push(format!("{name}: the descended state is a saddle ({curvature:.3e})"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn molecules_without_a_d_or_f_block_element_are_probed_only_when_asked() {
    use gxtb_rs::response::saddle_reference::SaddleCheck;
    let calculator = calculator();
    let methyllithium = Molecule::from_xyz_file(
        "validation/oracle/official-v2.0.1/organometallic/om01_LiMe.input.xyz",
        gxtb_rs::molecule::CoordinateUnit::Angstrom,
    )
    .expect("xyz");
    let water = Molecule::new(
        vec![
            Atom { atomic_number: 8, position: [0.0, 0.0, -0.143225] },
            Atom { atomic_number: 1, position: [0.0, 1.489554, 1.136548] },
            Atom { atomic_number: 1, position: [0.0, -1.489554, 1.136548] },
        ],
        0,
    )
    .expect("water");
    for (name, molecule) in [("methyllithium", methyllithium), ("water", water)] {
        let (plain, _) = capture(|| calculator.generate_scf_state(&molecule, default_options()));
        let plain = plain.expect("scf");
        assert!(plain.saddle_reference.is_none(), "{name}: probed by default");
        let mut all = default_options();
        all.saddle_check = SaddleCheck::All;
        let (checked, warnings) = capture(|| calculator.generate_scf_state(&molecule, all));
        let checked = checked.expect("scf");
        assert!(checked.saddle_reference.is_none(), "{name}: a minimum got a report {:?}", checked.saddle_reference);
        assert!(warnings.is_empty(), "{name}: {warnings:?}");
        assert_eq!(checked.scf.energy_electronic.to_bits(), plain.scf.energy_electronic.to_bits(), "{name}");
    }
    for z in 1..=103u8 {
        let expected = (21..=30).contains(&z) || (39..=48).contains(&z) || (57..=80).contains(&z) || z >= 89;
        assert_eq!(gxtb_rs::response::saddle_reference::is_d_or_f_block(z), expected, "Z = {z}");
    }
}

#[test]
fn a_molecule_whose_default_mixer_fails_says_that_the_retry_may_differ() {
    let calculator = calculator();
    let molecule = parity("ferrocene", 1);
    // The restricted default mixer, named, is not retried.
    let mut named = kept();
    named.scf.mixer = Some(MixerKind::AdiisCdiis);
    let (plain, _) = capture(|| calculator.generate_scf_state(&molecule, named));
    assert!(plain.is_err(), "the default mixer converged at tight tolerances; the case no longer retries");
    // Unnamed, with the settling on and off: retried and said once.
    for options in [tight(), kept()] {
        let (state, warnings) = capture(|| calculator.generate_scf_state(&molecule, options));
        state.expect("retried scf");
        let said = warnings.iter().filter(|w| w.contains("RESULT MAY DIFFER FROM THE REFERENCE PROGRAM")).count();
        assert_eq!(said, 1, "{warnings:?}");
    }
}

fn sheared(m: &Molecule, e: f64) -> Molecule {
    let f = [[1.0, 0.5 * e, 0.0], [0.5 * e, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let apply = |v: [f64; 3]| -> [f64; 3] { std::array::from_fn(|i| (0..3).map(|j| f[i][j] * v[j]).sum()) };
    let v = m.cell().expect("cell").vectors();
    Molecule::new(
        m.atoms().iter().map(|a| Atom { atomic_number: a.atomic_number, position: apply(a.position) }).collect(),
        0,
    )
    .expect("sheared")
    .with_cell(Lattice::new([apply(v[0]), apply(v[1]), apply(v[2])]).expect("cell"))
}

#[test]
fn the_energy_of_a_sheared_crystal_is_smooth_and_its_stress_follows_it() {
    let calculator = calculator();
    let crystal = fcc2(3, 1, 4.0, 0.04);
    let energy = |e: f64| {
        calculator
            .calculate_with_generated_scf(&sheared(&crystal, e), tight())
            .expect("energy")
            .energy
            .free_energy()
    };
    let steps = [2.5e-4, 5e-4, 1e-3];
    let e0 = energy(0.0);
    let ladder: Vec<(f64, f64, f64)> = steps.iter().map(|&h| (h, energy(h), energy(-h))).collect();
    let curvatures: Vec<f64> = ladder.iter().map(|(h, p, m)| (p + m - 2.0 * e0) / (h * h)).collect();
    // A smooth energy has c(h) = c0 + a h^2 + O(h^4): the extrapolations
    // from (h, 2h) and (2h, 4h) agree. A jump to another stationary point
    // (before the fix: c = -1.5e3 at h = 1e-3 against -0.37 below) does not.
    let extrapolated = [(4.0 * curvatures[0] - curvatures[1]) / 3.0, (4.0 * curvatures[1] - curvatures[2]) / 3.0];
    println!("curvatures along the shear: {curvatures:?}, extrapolated {extrapolated:?}");
    assert!(
        (extrapolated[0] - extrapolated[1]).abs() <= 1e-2 * extrapolated[0].abs().max(1.0),
        "the energy along the shear is not smooth: curvatures {curvatures:?}"
    );
    let mut options = tight();
    options.include_derivative_buffers = true;
    let stress = gxtb_rs::periodic_stress(&calculator, &crystal, &options, 1e-4).expect("stress");
    let volume = crystal.cell().expect("cell").volume();
    let d = |h: f64| (energy(h) - energy(-h)) / (2.0 * h);
    let fd = (4.0 * d(1e-4) - d(2e-4)) / 3.0 / volume;
    println!("sigma_xy analytic {:.10e}, difference {fd:.10e}", stress[0][1]);
    assert!((stress[0][1] - fd).abs() < 1e-8, "sigma_xy {:.6e} vs difference {fd:.6e}", stress[0][1]);
}

#[test]
fn states_that_the_scf_leaves_on_a_minimum_are_not_touched() {
    let calculator = calculator();
    for (name, crystal) in [
        ("NaCl", fcc2(11, 17, 5.64, 0.0)),
        ("LiF", fcc2(3, 9, 4.03, 0.0)),
        ("Si", diamond(14, 5.43)),
        ("water box", water_box()),
        ("water", parity("water", 1)),
        ("caffeine", parity("caffeine", 1)),
        ("CH3", parity("ch3", 2)),
        ("nickelocene", parity("metallocenes/nickelocene", 1)),
    ] {
        let (settled, warnings) = capture(|| calculator.generate_scf_state(&crystal, tight()));
        let settled = settled.expect("scf");
        let (kept, kept_warnings) = capture(|| calculator.generate_scf_state(&crystal, kept()));
        let kept = kept.expect("scf");
        assert!(settled.saddle_reference.is_none(), "{name}: {:?}", settled.saddle_reference);
        assert!(warnings.is_empty(), "{name}: {warnings:?}");
        assert_eq!(
            settled.scf.energy_electronic.to_bits(),
            kept.scf.energy_electronic.to_bits(),
            "{name}: the minimum moved"
        );
        // A cell kept as the SCF left it says that it was not checked; a
        // molecule's kept state is the reference program's and says nothing.
        let expected = usize::from(crystal.cell().is_some());
        assert_eq!(kept_warnings.len(), expected, "{name}: {kept_warnings:?}");
    }
}

#[test]
fn with_the_step_switched_off_the_saddle_is_kept_and_said() {
    let calculator = calculator();
    let crystal = fcc2(12, 8, 4.21, 0.0);
    let (state, warnings) = capture(|| calculator.generate_scf_state(&crystal, kept()));
    let state = state.expect("scf");
    let (settled, _) = capture(|| calculator.generate_scf_state(&crystal, tight()));
    let settled = settled.expect("scf");
    assert!(state.saddle_reference.is_none());
    assert!(
        state.scf.energy_electronic > settled.scf.energy_electronic + 1e-3,
        "kept {:.10} vs settled {:.10}",
        state.scf.energy_electronic,
        settled.scf.energy_electronic
    );
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("RESULT MAY BE WRONG") && warnings[0].contains("not checked"), "{}", warnings[0]);
}
