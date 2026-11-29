// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! broken-symmetry exchange coupling: the broken-symmetry exchange coupling `J` (theory §28) — the
//! gates of §28.8 and the measurements the property-validation protocol asks
//! for.
//!
//! 1. The localized limit: two H atoms, the triplet against the flipped
//!    `M_s = 0` determinant — the BS keeps the flip, `⟨Ŝ²⟩_BS → 1`, `J_Y →
//!    J_N`, `J < 0`, and `|J|` decays with the separation.
//! 2. The collapse identity: H₂ at its equilibrium separation, where the BS
//!    SCF lands on the closed-shell singlet — `localized = false`, `J_Y =
//!    J_B`, and `J_Y = (E_S − E_T)/⟨Ŝ²⟩_T` against an independent restricted
//!    singlet SCF.
//! 3. Site-swap invariance for `n_A = n_B`.
//! 4. The typed refusals.
//! 5. Measurements on real open-shell pairs (H–He–H, two methyl radicals):
//!    the sign and the magnitude, reported, with the model-scope statement.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::spin::{BrokenSymmetryExchange, BrokenSymmetryRequest, broken_symmetry_exchange};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, GxtbError, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
    Atom {
        atomic_number,
        position,
    }
}

fn hydrogen_pair(separation: f64) -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![atom(1, [0.0, 0.0, 0.0]), atom(1, [0.0, 0.0, separation])],
        0,
        3,
    )
    .expect("H...H triplet")
}

fn request(site_a: &[usize], site_b: &[usize]) -> BrokenSymmetryRequest {
    BrokenSymmetryRequest {
        site_a: site_a.to_vec(),
        site_b: site_b.to_vec(),
        unpaired: None,
    }
}

fn run(molecule: &Molecule, site_a: &[usize], site_b: &[usize]) -> BrokenSymmetryExchange {
    broken_symmetry_exchange(
        &calculator(),
        molecule,
        &options(),
        &request(site_a, site_b),
    )
    .expect("broken-symmetry exchange")
}

fn describe(label: &str, result: &BrokenSymmetryExchange) {
    eprintln!(
        "broken-symmetry exchange coupling {label}: J_Y {:+.6e} Eh ({:+.2} cm^-1), J_N {:+.6e}, J_B {:+.6e}; <S2> HS {:.6} BS \
         {:.6}; site spin HS {:+.4}/{:+.4} BS {:+.4}/{:+.4}; localized {}; counts {:?} ({})",
        result.j_yamaguchi,
        result.j_yamaguchi_cm(),
        result.j_noodleman,
        result.j_bencini,
        result.high_spin.spin_squared,
        result.broken_symmetry.spin_squared,
        result.high_spin.site_spin[0],
        result.high_spin.site_spin[1],
        result.broken_symmetry.site_spin[0],
        result.broken_symmetry.site_spin[1],
        result.localized,
        result.unpaired,
        result.unpaired_source
    );
}

/// Gate 1: the localized limit on H...H.
#[test]
fn the_localized_limit_on_two_hydrogen_atoms() {
    let separations = [3.0, 4.0, 5.0, 6.0];
    let results: Vec<BrokenSymmetryExchange> = separations
        .iter()
        .map(|&r| run(&hydrogen_pair(r), &[0], &[1]))
        .collect();
    for (r, result) in separations.iter().zip(results.iter()) {
        describe(&format!("H...H R = {r} bohr"), result);
        assert!(result.localized, "R = {r}: the BS lost the flip");
        assert_eq!(
            result.unpaired,
            (1, 1),
            "R = {r}: counts from the populations"
        );
        assert!(
            result.j_yamaguchi < 0.0,
            "R = {r}: H...H must couple antiferromagnetically"
        );
    }
    // |J| decays, and the BS approaches the ideal Ising state.
    for pair in results.windows(2) {
        assert!(
            pair[1].j_yamaguchi.abs() < pair[0].j_yamaguchi.abs(),
            "|J| does not decrease with the separation"
        );
        let gap = |r: &BrokenSymmetryExchange| (r.broken_symmetry.spin_squared - 1.0).abs();
        assert!(
            gap(&pair[1]) <= gap(&pair[0]) + 1.0e-9,
            "<S2>_BS moves away from 1"
        );
    }
    let last = results.last().expect("results");
    let ideal = (last.broken_symmetry.spin_squared - 1.0).abs();
    let mapping_gap = (last.j_yamaguchi - last.j_noodleman).abs() / last.j_noodleman.abs();
    eprintln!(
        "broken-symmetry exchange coupling H...H 6 bohr: |<S2>_BS - 1| {ideal:.3e}, |J_Y - J_N|/|J_N| {mapping_gap:.3e}"
    );
    assert!(
        ideal < 5.0e-2,
        "at 6 bohr the BS is not Ising-like: {ideal:.3e}"
    );
    assert!(
        mapping_gap < 5.0e-2,
        "J_Y has not reached J_N: {mapping_gap:.3e}"
    );
}

/// Gate 2: the collapse identity on H2 at its equilibrium separation.
#[test]
fn the_collapse_identity_on_h2() {
    let calculator = calculator();
    let triplet = hydrogen_pair(1.4);
    let result = run(&triplet, &[0], &[1]);
    describe("H2 R = 1.4 bohr", &result);
    let singlet = Molecule::new(triplet.atoms().to_vec(), 0).expect("H2 singlet");
    let (restricted, _) = calculator
        .calculate_with_generated_state(&singlet, options())
        .expect("restricted singlet");
    let e_singlet = restricted.energy.total();
    let expected = (e_singlet - result.high_spin.energy) / result.high_spin.spin_squared;
    eprintln!(
        "broken-symmetry exchange coupling H2: E_BS {:+.12e}, E_RHF {e_singlet:+.12e}, J_Y {:+.10e} vs (E_S - E_T)/<S2>_T \
         {expected:+.10e}",
        result.broken_symmetry.energy, result.j_yamaguchi
    );
    assert!(
        !result.localized,
        "H2 at 1.4 bohr kept a broken-symmetry solution"
    );
    assert!(
        result.broken_symmetry.spin_squared.abs() < 1.0e-6,
        "the collapsed BS is not a singlet: <S2> = {:.3e}",
        result.broken_symmetry.spin_squared
    );
    assert!(
        (result.broken_symmetry.energy - e_singlet).abs() < 1.0e-8,
        "the collapsed BS is not the restricted singlet"
    );
    assert!((result.j_yamaguchi - expected).abs() < 1.0e-8 * expected.abs().max(1.0e-3));
    // Yamaguchi's denominator is Bencini's in this limit (theory §28.3),
    // up to <S2>_T's distance from 2.
    let bencini_gap = (result.j_yamaguchi - result.j_bencini).abs() / result.j_bencini.abs();
    let triplet_gap = (result.high_spin.spin_squared - 2.0).abs() / 2.0;
    eprintln!(
        "broken-symmetry exchange coupling H2: |J_Y - J_B|/|J_B| {bencini_gap:.3e} (|<S2>_T - 2|/2 {triplet_gap:.3e})"
    );
    assert!(bencini_gap <= 1.0e-6 + 2.0 * triplet_gap);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("did not keep the flipped site"))
    );
}

/// Gate 3: flipping either site of a symmetric pair is the same state.
#[test]
fn swapping_the_sites_leaves_j_unchanged() {
    let molecule = hydrogen_pair(4.0);
    let ab = run(&molecule, &[0], &[1]);
    let ba = run(&molecule, &[1], &[0]);
    eprintln!(
        "broken-symmetry exchange coupling swap: J(A,B) {:+.12e}, J(B,A) {:+.12e}",
        ab.j_yamaguchi, ba.j_yamaguchi
    );
    assert!((ab.j_yamaguchi - ba.j_yamaguchi).abs() <= 1.0e-8 * ab.j_yamaguchi.abs());
    assert!((ab.broken_symmetry.energy - ba.broken_symmetry.energy).abs() < 1.0e-9);
}

/// Gate 4: the typed refusals.
#[test]
fn the_refusals_are_typed_and_named() {
    let calculator = calculator();
    let molecule = hydrogen_pair(4.0);
    let refuse = |molecule: &Molecule, request: &BrokenSymmetryRequest, needle: &str| {
        let error = broken_symmetry_exchange(&calculator, molecule, &options(), request)
            .expect_err("must be refused");
        let text = error.to_string();
        assert!(text.contains(needle), "expected '{needle}' in: {text}");
    };
    let doublet =
        Molecule::with_charge_and_multiplicity(molecule.atoms().to_vec(), 0, 1).expect("singlet");
    refuse(
        &doublet,
        &request(&[0], &[1]),
        "multiplicity must be at least 3",
    );
    refuse(&molecule, &request(&[], &[1]), "site A is empty");
    refuse(&molecule, &request(&[0], &[0]), "is in both sites");
    refuse(&molecule, &request(&[0], &[5]), "names atom 6");
    refuse(
        &molecule,
        &BrokenSymmetryRequest {
            site_a: vec![0],
            site_b: vec![1],
            unpaired: Some((2, 1)),
        },
        "add up to the high-spin multiplicity minus one",
    );
    let cell = molecule.clone().with_cell(
        Lattice::new([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 12.0]]).expect("cell"),
    );
    let error = broken_symmetry_exchange(&calculator, &cell, &options(), &request(&[0], &[1]))
        .expect_err("a cell is refused");
    assert!(
        matches!(&error, GxtbError::NotImplemented { stage, .. } if stage.contains("periodic broken-symmetry exchange")),
        "{error}"
    );
}

/// The number of AOs one isolated atom of `atomic_number` carries.
fn atom_ao_count(atomic_number: u8) -> usize {
    let multiplicity = if atomic_number % 2 == 1 { 2 } else { 1 };
    let lone = Molecule::with_charge_and_multiplicity(
        vec![atom(atomic_number, [0.0; 3])],
        0,
        multiplicity,
    )
    .expect("atom");
    let (_, state) = calculator()
        .calculate_with_generated_state(&lone, options())
        .expect("atom SCF");
    state.overlap.nrows()
}

/// `E_BS − E_HS` term by term for a pair whose flipped site owns the AO
/// range `flipped` (the library's guess reproduced: that block exchanged
/// between the channels, the blocks coupling it averaged) — the breakdown the
/// validation protocol asks for before a sign is called a model property.
fn print_term_difference(label: &str, high_spin: &Molecule, flipped: std::ops::Range<usize>) {
    let calculator = calculator();
    let (hs, hs_state) = calculator
        .calculate_with_generated_state(high_spin, options())
        .expect("HS");
    let alpha = hs_state
        .electronic_state
        .alpha_density
        .clone()
        .expect("alpha");
    let beta = hs_state
        .electronic_state
        .beta_density
        .clone()
        .expect("beta");
    let n = alpha.nrows();
    let (mut guess_alpha, mut guess_beta) = (alpha.clone(), beta.clone());
    for i in 0..n {
        for j in 0..n {
            match (flipped.contains(&i), flipped.contains(&j)) {
                (true, true) => {
                    guess_alpha[(i, j)] = beta[(i, j)];
                    guess_beta[(i, j)] = alpha[(i, j)];
                }
                (true, false) | (false, true) => {
                    let average = 0.5 * (alpha[(i, j)] + beta[(i, j)]);
                    guess_alpha[(i, j)] = average;
                    guess_beta[(i, j)] = average;
                }
                (false, false) => {}
            }
        }
    }
    let singlet =
        Molecule::with_charge_and_multiplicity(high_spin.atoms().to_vec(), 0, 1).expect("M_s = 0");
    let mut bs_options = options();
    bs_options.force_unrestricted = true;
    bs_options.initial_spin_density = Some((guess_alpha, guess_beta));
    let (bs, _) = calculator
        .calculate_with_generated_state(&singlet, bs_options)
        .expect("BS");
    let (b, h) = (&bs.energy, &hs.energy);
    eprintln!(
        "broken-symmetry exchange coupling {label}: E_BS - E_HS {:+.3e}; eht {:+.3e} spin {:+.3e} mfx {:+.3e} ofx {:+.3e} \
         vsh {:+.3e} q1 {:+.3e} q2 {:+.3e} q3 {:+.3e} q4 {:+.3e} rep {:+.3e} acp {:+.3e} d4 {:+.3e}",
        b.total() - h.total(),
        b.eht_h0 - h.eht_h0,
        b.spin - h.spin,
        b.fock_mfx - h.fock_mfx,
        b.onsite_ofx - h.onsite_ofx,
        b.onsite_vsh - h.onsite_vsh,
        b.first_order_charge - h.first_order_charge,
        b.second_order_charge - h.second_order_charge,
        b.third_order_charge - h.third_order_charge,
        b.fourth_order_charge - h.fourth_order_charge,
        b.repulsion - h.repulsion,
        b.acp - h.acp,
        b.d4srev - h.d4srev,
    );
}

/// Measurement 5: real open-shell pairs (the validation protocol): linear
/// H–He–H, the textbook superexchange model, and two methyl radicals facing
/// each other through space. Asserted: the flip survives everywhere, the
/// strongly coupled H–He–H (1.25 Å) is antiferromagnetic, and the coupling
/// at the longer separations is small against it. The SIGN at 1.625 Å and
/// beyond is REPORTED with its term breakdown, not asserted: there the
/// model's kinetic superexchange through He's minimal basis and its
/// mean-field exchange/polarization terms are of the same size (theory
/// §28.9, a model property, measured).
#[test]
fn measured_couplings_of_two_real_pairs() {
    let angstrom = 1.0 / 0.529_177_210_903;
    let mut couplings = Vec::new();
    for r_he in [1.25, 1.625, 2.0] {
        let d = r_he * angstrom;
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                atom(1, [0.0, 0.0, -d]),
                atom(2, [0.0, 0.0, 0.0]),
                atom(1, [0.0, 0.0, d]),
            ],
            0,
            3,
        )
        .expect("H-He-H triplet");
        let result = run(&molecule, &[0], &[2]);
        describe(&format!("H-He-H R(H-He) = {r_he} A"), &result);
        assert!(result.localized, "H-He-H at {r_he} A lost the flip");
        if r_he == 1.625 {
            let (n_h, n_he) = (atom_ao_count(1), atom_ao_count(2));
            print_term_difference("H-He-H 1.625 A", &molecule, n_h + n_he..2 * n_h + n_he);
        }
        couplings.push(result.j_yamaguchi);
    }
    assert!(couplings[0] < 0.0, "H-He-H at 1.25 A is antiferromagnetic");
    for (r_he, j) in [1.625, 2.0].iter().zip(&couplings[1..]) {
        assert!(
            j.abs() < 0.1 * couplings[0].abs(),
            "H-He-H at {r_he} A: |J| = {:.3e} is not small against 1.25 A ({:.3e})",
            j.abs(),
            couplings[0].abs()
        );
    }
    // Two methyl radicals, carbons 4 A apart along z, C3v-staggered.
    let c = 4.0 * angstrom;
    let (rch, h_z) = (1.079 * angstrom, 0.0);
    let hydrogens = |z0: f64, sign: f64| -> Vec<Atom> {
        (0..3)
            .map(|k| {
                let phi = 2.0 * std::f64::consts::PI * f64::from(k) / 3.0
                    + if sign > 0.0 {
                        0.0
                    } else {
                        std::f64::consts::PI / 3.0
                    };
                atom(1, [rch * phi.cos(), rch * phi.sin(), z0 + h_z])
            })
            .collect()
    };
    let mut atoms = vec![atom(6, [0.0, 0.0, 0.0])];
    atoms.extend(hydrogens(0.0, 1.0));
    atoms.push(atom(6, [0.0, 0.0, c]));
    atoms.extend(hydrogens(c, -1.0));
    let molecule =
        Molecule::with_charge_and_multiplicity(atoms, 0, 3).expect("two methyl radicals");
    let result = run(&molecule, &[0, 1, 2, 3], &[4, 5, 6, 7]);
    describe("CH3...CH3 4 A", &result);
    assert!(result.localized, "two methyl radicals at 4 A lost the flip");
}

/// The CLI surface: `--uhf 2 --heisenberg 1:2` on H...H prints the library's
/// J (the per-process file name keeps concurrent test binaries apart).
#[test]
fn the_cli_prints_the_library_coupling() {
    let text = "2\nH...H\nH 0.0 0.0 0.0\nH 0.0 0.0 2.1167\n";
    let dir = std::env::temp_dir().join(format!("gxtb_bsj_cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch directory");
    let path = dir.join("hh.xyz");
    std::fs::write(&path, text).expect("geometry");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_gxtb-rs"))
        .arg(&path)
        .args(["--uhf", "2", "--heisenberg", "1:2"])
        .env(
            "GXTB_PARAMS",
            concat!(env!("CARGO_MANIFEST_DIR"), "/data/parameters"),
        )
        .output()
        .expect("run the CLI");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "the CLI failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let printed: f64 = stdout
        .lines()
        .find_map(|line| line.trim().strip_prefix("J_Yamaguchi = "))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|value| value.parse().ok())
        .expect("a J_Yamaguchi line");
    let parsed = Molecule::from_xyz_str(text, gxtb_rs::CoordinateUnit::Angstrom).expect("geometry");
    let molecule =
        Molecule::with_charge_and_multiplicity(parsed.atoms().to_vec(), 0, 3).expect("triplet");
    let library = broken_symmetry_exchange(
        &calculator(),
        &molecule,
        &GeneratedScfOptions::default(),
        &request(&[0], &[1]),
    )
    .expect("library");
    eprintln!(
        "broken-symmetry exchange coupling CLI: printed {printed:+.6e}, library {:+.6e}",
        library.j_yamaguchi
    );
    assert!((printed - library.j_yamaguchi).abs() <= 1.0e-5 * library.j_yamaguchi.abs());
    assert!(stdout.contains("H = -2 J S_A.S_B"));
}

/// Gate 6: the separated-site limit. At 20 bohr the HS triplet, the BS
/// determinant and two isolated H atoms have one energy (to the D4 tail), so
/// `J → 0`; the per-term breakdown of the BS determinant is printed beside the
/// atom's. This is the gate that caught the spin-polarization energy missing
/// from every `force_unrestricted` M_s = 0 state (the BS came out
/// `2 E_spin(H) = 1.63e-2` Eh below `2 E(H)`).
#[test]
fn the_separated_sites_have_additive_energies() {
    let calculator = calculator();
    let far = hydrogen_pair(20.0);
    let result = run(&far, &[0], &[1]);
    describe("H...H R = 20 bohr", &result);
    let atom_h = Molecule::with_charge_and_multiplicity(vec![atom(1, [0.0, 0.0, 0.0])], 0, 2)
        .expect("H atom");
    let (atom_result, _) = calculator
        .calculate_with_generated_state(&atom_h, options())
        .expect("H atom");
    let singlet =
        Molecule::with_charge_and_multiplicity(far.atoms().to_vec(), 0, 1).expect("M_s = 0 pair");
    let mut bs_options = options();
    bs_options.force_unrestricted = true;
    // The flipped guess the library builds (site B's AO block exchanged
    // between the channels, the cross blocks averaged), reproduced here only
    // to print the BS breakdown. The two H atoms carry equal AO counts.
    let (hs, hs_state) = calculator
        .calculate_with_generated_state(&far, options())
        .expect("HS");
    let alpha = hs_state
        .electronic_state
        .alpha_density
        .clone()
        .expect("alpha");
    let beta = hs_state
        .electronic_state
        .beta_density
        .clone()
        .expect("beta");
    let n = alpha.nrows();
    let half = n / 2;
    let (mut guess_alpha, mut guess_beta) = (alpha.clone(), beta.clone());
    for i in 0..n {
        for j in 0..n {
            match (i >= half, j >= half) {
                (true, true) => {
                    guess_alpha[(i, j)] = beta[(i, j)];
                    guess_beta[(i, j)] = alpha[(i, j)];
                }
                (true, false) | (false, true) => {
                    let average = 0.5 * (alpha[(i, j)] + beta[(i, j)]);
                    guess_alpha[(i, j)] = average;
                    guess_beta[(i, j)] = average;
                }
                (false, false) => {}
            }
        }
    }
    bs_options.initial_spin_density = Some((guess_alpha, guess_beta));
    let (bs, _) = calculator
        .calculate_with_generated_state(&singlet, bs_options)
        .expect("BS");
    let rows = [
        ("2 x H atom", &atom_result.energy, 2.0),
        ("HS triplet", &hs.energy, 1.0),
        ("BS M_s = 0", &bs.energy, 1.0),
    ];
    for (label, e, scale) in rows {
        eprintln!(
            "broken-symmetry exchange coupling far {label}: total {:+.10e}; eht {:+.6e} spin {:+.6e} mfx {:+.6e} q1 {:+.6e} \
             q2 {:+.6e} q3 {:+.6e} rep {:+.6e} acp {:+.6e} d4 {:+.6e}",
            scale * e.total(),
            scale * e.eht_h0,
            scale * e.spin,
            scale * e.fock_mfx,
            scale * e.first_order_charge,
            scale * e.second_order_charge,
            scale * e.third_order_charge,
            scale * e.repulsion,
            scale * e.acp,
            scale * e.d4srev,
        );
    }
    let two_atoms = 2.0 * atom_result.energy.total();
    let (e_hs, e_bs) = (result.high_spin.energy, result.broken_symmetry.energy);
    eprintln!(
        "broken-symmetry exchange coupling far: E_BS {e_bs:+.10e}, E_HS {e_hs:+.10e}, 2 E_H {two_atoms:+.10e}; J_Y {:+.3e}",
        result.j_yamaguchi
    );
    assert!(result.localized, "the BS lost the flip at 20 bohr");
    assert!(
        (e_hs - two_atoms).abs() < 1.0e-6,
        "E_HS is not 2 E(H) at 20 bohr"
    );
    assert!(
        (e_bs - two_atoms).abs() < 1.0e-6,
        "E_BS is not 2 E(H) at 20 bohr"
    );
    assert!(
        result.j_yamaguchi.abs() < 1.0e-6,
        "J does not vanish at 20 bohr"
    );
    assert!(
        (bs.energy.total() - e_bs).abs() < 1.0e-8,
        "the printed BS is not the library's"
    );
}

/// DIAGNOSTIC (not a gate): `J(R)` of linear H–He–H on a fine scan with the
/// `E_BS − E_HS` term breakdown at every point, to classify the
/// non-monotonic coupling measured at 1.25 / 1.625 / 2.0 Å (theory §28.9).
#[test]
#[ignore = "diagnostic: the H-He-H coupling scan"]
fn h_he_h_scan_diagnostic() {
    let angstrom = 1.0 / 0.529_177_210_903;
    let (n_h, n_he) = (atom_ao_count(1), atom_ao_count(2));
    for step in 0..=24 {
        let r_he = 1.2 + 0.05 * f64::from(step);
        let d = r_he * angstrom;
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                atom(1, [0.0, 0.0, -d]),
                atom(2, [0.0, 0.0, 0.0]),
                atom(1, [0.0, 0.0, d]),
            ],
            0,
            3,
        )
        .expect("H-He-H triplet");
        let result = run(&molecule, &[0], &[2]);
        eprintln!(
            "broken-symmetry exchange coupling scan R {r_he:.3} A: J_Y {:+.4e} Eh ({:+.2} cm^-1), <S2>_BS {:.6}, localized {}",
            result.j_yamaguchi,
            result.j_yamaguchi_cm(),
            result.broken_symmetry.spin_squared,
            result.localized
        );
        print_term_difference(
            &format!("scan R {r_he:.3} A"),
            &molecule,
            n_h + n_he..2 * n_h + n_he,
        );
    }
}


#[test]
fn the_fractional_spin_square_matches_the_explicit_fermion_ensemble() {
    use gxtb_rs::calculator::ElectronicState;
    use gxtb_rs::matrix::Matrix;
    use gxtb_rs::spin::broken_symmetry::spin_squared;

    let (sin, cos) = 0.41_f64.sin_cos();
    let spatial = [[cos, -sin], [sin, cos]];
    let rotation = Matrix::from_vec(2, 2, spatial.into_iter().flatten().collect()).unwrap();
    let basis = Matrix::from_vec(2, 2, vec![1.2, 0.3, 0.0, 0.9]).unwrap();
    let inverse = Matrix::from_vec(2, 2, vec![1.0/1.2, -0.3/(1.2*0.9), 0.0, 1.0/0.9]).unwrap();
    let spin_flip_norm = |det: u32, raise: bool| {
        let mut out = [0.0; 16];
        for alpha in 0..2 {
            for beta in 0..2 {
                let (created, removed) = if raise { (alpha, 2 + beta) } else { (2 + beta, alpha) };
                if det & (1 << removed) == 0 || det & (1 << created) != 0 {
                    continue;
                }
                let intermediate = det ^ (1 << removed);
                let target = intermediate | (1 << created);
                let parity = ((det & ((1 << removed) - 1)).count_ones()
                    + (intermediate & ((1 << created) - 1)).count_ones()) % 2;
                let sign = if parity == 0 { 1.0 } else { -1.0 };
                out[target as usize] += sign * spatial[alpha][beta];
            }
        }
        out.iter().map(|x| x * x).sum::<f64>()
    };
    let mut max_error = 0.0_f64;
    for occupations in [[0.91, 0.26, 0.53, 0.38], [0.0; 4], [1.0; 4], [1.0, 0.0, 0.0, 0.0]] {
        let mut expected = 0.0;
        for det in 0..16_u32 {
            let probability: f64 = occupations.iter().enumerate().map(|(i, f)| {
                if det & (1 << i) == 0 { 1.0 - f } else { *f }
            }).product();
            let sz = 0.5 * (f64::from((det & 3).count_ones()) - f64::from((det >> 2).count_ones()));
            expected += probability * (sz * sz + 0.5 * (spin_flip_norm(det, true) + spin_flip_norm(det, false)));
        }
        let [a0, a1, b0, b1] = occupations;
        let diagonal = |first, second| Matrix::from_vec(2, 2, vec![first, 0.0, 0.0, second]).unwrap();
        let p_alpha = diagonal(a0, a1);
        let p_beta = rotation.mul(&diagonal(b0, b1)).unwrap().mul(&rotation.transpose()).unwrap();
        for (change, metric) in [
            (Matrix::identity(2), Matrix::identity(2)),
            (inverse.clone(), basis.transpose().mul(&basis).unwrap()),
        ] {
            let convert = |p: &Matrix| change.mul(p).unwrap().mul(&change.transpose()).unwrap();
            let state = ElectronicState {
                alpha_density: Some(convert(&p_alpha)),
                beta_density: Some(convert(&p_beta)),
                overlap: Some(metric),
                ..ElectronicState::default()
            };
            let observed = spin_squared(&state).unwrap().unwrap();
            max_error = max_error.max((expected - observed).abs());
        }
    }
    assert!(max_error < 2.0e-14, "explicit thermal spin-square error {max_error:e}");
    println!("four-spin-orbital ensemble: maximum spin-square error {max_error:.3e}");
}
