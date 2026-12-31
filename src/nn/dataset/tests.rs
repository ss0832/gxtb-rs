// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates for dataset ingestion and validation.

use super::*;

const EXAMPLE: &str = "data/nn-example/manifest.toml";

fn scratch(name: &str) -> PathBuf {
    let directory = std::env::temp_dir().join("gxtb_nn_dataset").join(name);
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).expect("scratch directory");
    directory
}

/// The SHIPPED example loads, validates, and reports the numbers `dataset
/// check` prints — including the COMPUTED `|dE|_avg,total`.
#[test]
fn the_shipped_example_dataset_checks() {
    let set = load(EXAMPLE).expect("load");
    let report = check(&set).expect("check");
    print!("{}", report.render());

    assert_eq!(report.kind, DatasetKind::Reaction);
    assert_eq!(report.structures, 8, "eight structures across two subsets");
    assert_eq!(report.elements, vec![1, 6, 7, 8, 9]);
    assert_eq!(set.subsets.len(), 2);
    assert_eq!(set.reactions.len(), 4);

    let wtmad2 = report.wtmad2.as_ref().expect("a reaction dataset has one");
    assert_eq!(wtmad2.reactions, 4);
    // ASSOC2: |5.0| and |4.6|  -> 4.8 kcal/mol.
    // ISOM2:  |14.4| and |24.0| -> 19.2 kcal/mol.
    // total = (2*4.8 + 2*19.2)/4 = 12.0 kcal/mol.
    let assoc = &wtmad2.subsets[0];
    let isom = &wtmad2.subsets[1];
    assert_eq!(assoc.name, "ASSOC2");
    assert_eq!(isom.name, "ISOM2");
    assert!(
        (hartree_to_kcal(assoc.reference_scale) - 4.8).abs() <= 1.0e-9,
        "|dE|_avg,ASSOC2 = {} kcal/mol",
        hartree_to_kcal(assoc.reference_scale)
    );
    assert!(
        (hartree_to_kcal(isom.reference_scale) - 19.2).abs() <= 1.0e-9,
        "|dE|_avg,ISOM2 = {} kcal/mol",
        hartree_to_kcal(isom.reference_scale)
    );
    assert!(
        (wtmad2.total_scale_kcal() - 12.0).abs() <= 1.0e-9,
        "|dE|_avg,total = {} kcal/mol, expected the N_i-weighted 12.0",
        wtmad2.total_scale_kcal()
    );
    assert!((assoc.weight - 12.0 / 4.8).abs() <= 1.0e-12);
    assert!((isom.weight - 12.0 / 19.2).abs() <= 1.0e-12);

    // The example must SURVIVE a holdout split: every subset keeps at least
    // one reaction on each side of the default fraction, or the shipped
    // template's first run fails on the dataset it ships with.
    let (train_half, holdout) = set.split(0.34, 2026);
    println!(
        "split 0.34: {} train / {} holdout reactions",
        train_half.reactions.len(),
        holdout.reactions.len()
    );
    assert!(!train_half.reactions.is_empty() && !holdout.reactions.is_empty());
    // And both halves carry the FULL dataset's weight basis, so their losses
    // are weighted the same way.
    assert_eq!(train_half.subset_weights.len(), 2);
    assert_eq!(train_half.subset_weights, holdout.subset_weights);
    assert!((train_half.subset_weights[0] - 12.0 / 4.8).abs() <= 1.0e-12);
    assert!(
        wtmad2.value.is_none(),
        "a reference-only check reports no WTMAD-2 value"
    );
}

/// The unit conversion happens ONCE, at ingestion: the loaded references are
/// Hartree.
#[test]
fn reaction_references_are_converted_to_hartree_at_ingestion() {
    let set = load(EXAMPLE).expect("load");
    // 5.0 kcal/mol is about 7.97e-3 Hartree; anything near 5 would mean the
    // conversion did not happen.
    let mut references: Vec<f64> = set.reactions.iter().map(|r| r.reference).collect();
    references.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    println!(
        "reaction references (Hartree): {references:?}  == {:?} kcal/mol",
        references
            .iter()
            .map(|v| hartree_to_kcal(*v))
            .collect::<Vec<_>>()
    );
    for (value, expected_kcal) in references.iter().zip([4.6, 5.0, 14.4, 24.0]) {
        assert!(
            (hartree_to_kcal(*value) - expected_kcal).abs() <= 1.0e-9,
            "{value} Eh is {} kcal/mol, expected {expected_kcal}",
            hartree_to_kcal(*value)
        );
        assert!(
            value.abs() < 0.1,
            "{value} looks like kcal/mol, not Hartree — the conversion did not run"
        );
    }
}

/// A malformed reactions row is refused BY ROW, not silently skipped.
#[test]
fn malformed_reaction_rows_are_refused_by_name() {
    let directory = scratch("bad_rows");
    let structures = directory.join("S/structures");
    std::fs::create_dir_all(&structures).expect("dirs");
    for name in ["a", "b"] {
        std::fs::write(
            structures.join(format!("{name}.xyz")),
            "1\n\nH 0.0 0.0 0.0\n",
        )
        .expect("write");
    }
    let manifest = directory.join("manifest.toml");
    std::fs::write(
        &manifest,
        "[dataset]\nname = \"bad\"\nkind = \"reaction\"\n\n[[subset]]\nname = \"S\"\n\
         structures = \"S/structures\"\nreactions = \"S/reactions.csv\"\n",
    )
    .expect("write");
    let csv = directory.join("S/reactions.csv");

    let cases: &[(&str, &str)] = &[
        ("a,-1,b,1\n", "ODD"),
        ("a,-0.5,b,1,3.0\n", "not an integer"),
        ("a,0,b,1,3.0\n", "coefficient 0"),
        ("a,-1,3.0\n", "at least two species"),
        ("a,-1,b,1,not-a-number\n", "is not a number"),
        ("a,-1,missing,1,3.0\n", "could not be read"),
    ];
    for (body, expected) in cases {
        std::fs::write(&csv, body).expect("write");
        let error = load(&manifest)
            .expect_err(&format!("must refuse: {body:?}"))
            .to_string();
        assert!(
            error.contains(expected),
            "row {body:?} must be refused with '{expected}', got: {error}"
        );
        println!("refused {body:?} -> {error}");
    }
}

/// A charge/multiplicity pair whose parities disagree is refused.
///
/// An odd-electron species labelled a singlet trains the model against a
/// closed-shell calculation of a radical — which converges, and is wrong.
#[test]
fn a_parity_inconsistent_label_is_refused() {
    let directory = scratch("parity");
    let frames = directory.join("frames.xyz");
    // CH3 has 9 electrons; multiplicity 1 needs an even count.
    std::fs::write(&frames, "1\nenergy=-0.5 multiplicity=1\nH 0.0 0.0 0.0\n").expect("write");
    let manifest = directory.join("manifest.toml");
    std::fs::write(
        &manifest,
        "[dataset]\nname = \"parity\"\nkind = \"frame\"\nframes = \"frames.xyz\"\n",
    )
    .expect("write");
    let set = load(&manifest).expect("load");
    let error = check(&set).expect_err("must refuse").to_string();
    assert!(
        error.contains("parities disagree"),
        "the refusal must name the parity problem: {error}"
    );
    println!("parity refusal: {error}");
}

/// An unknown reference tag is refused rather than ignored.
#[test]
fn an_unknown_reference_tag_is_refused() {
    let directory = scratch("unknown_tag");
    let frames = directory.join("frames.xyz");
    std::fs::write(
        &frames,
        "1\nenergy=-0.5 polarisability=\"1 1 1 0 0 0\"\nH 0.0 0.0 0.0\n",
    )
    .expect("write");
    let error = load_extxyz(&frames).expect_err("must refuse").to_string();
    assert!(
        error.contains("unknown reference tag") && error.contains("polarisability"),
        "the refusal must name the tag: {error}"
    );
    println!("unknown-tag refusal: {error}");
}

/// The tensor tags parse into a SYMMETRIC tensor in the documented order.
#[test]
fn tensor_tags_expand_to_the_symmetric_tensor() {
    let directory = scratch("tensors");
    let frames = directory.join("frames.xyz");
    std::fs::write(
        &frames,
        "1\nenergy=-0.5 polarizability=\"1 2 3 4 5 6\" magnetizability=\"-1 -2 -3 0 0 0\"\n\
         H 0.0 0.0 0.0\n",
    )
    .expect("write");
    let samples = load_extxyz(&frames).expect("load");
    let alpha = samples[0].polarizability.expect("tag");
    assert_eq!(alpha[0], [1.0, 4.0, 5.0]);
    assert_eq!(alpha[1], [4.0, 2.0, 6.0]);
    assert_eq!(alpha[2], [5.0, 6.0, 3.0]);
    let chi = samples[0].magnetizability.expect("tag");
    assert_eq!(chi[0], [-1.0, 0.0, 0.0]);
    assert_eq!(chi[2], [0.0, 0.0, -3.0]);
    // Six components, not nine.
    std::fs::write(
        &frames,
        "1\nenergy=-0.5 polarizability=\"1 2 3 4 5 6 7 8 9\"\nH 0.0 0.0 0.0\n",
    )
    .expect("write");
    let error = load_extxyz(&frames).expect_err("must refuse").to_string();
    assert!(error.contains("exactly 6 components"), "{error}");
}

/// `dataset build` round-trips an extended-XYZ file through the manifest
/// layout, and the rebuilt dataset carries the same references.
#[test]
fn build_from_extxyz_round_trips() {
    let directory = scratch("build_extxyz");
    let source = directory.join("source.xyz");
    // The second frame is H2+ : one electron, so charge +1 needs a DOUBLET,
    // which is exactly the parity rule `check` enforces.
    std::fs::write(
        &source,
        "2\nenergy=-1.25 dipole=\"0.1 0.2 0.3\"\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\
         2\nenergy=-0.5 charge=1 multiplicity=2\nH 0.0 0.0 0.0\nH 0.0 0.0 1.06\n",
    )
    .expect("write");
    let out = directory.join("built");
    let manifest = build_frames_from_extxyz(&source, &out, "built").expect("build");
    let set = load(&manifest).expect("load");
    let report = check(&set).expect("check");
    print!("{}", report.render());
    assert_eq!(set.samples.len(), 2);
    assert_eq!(set.samples[0].energy, Some(-1.25));
    assert_eq!(set.samples[0].dipole, Some([0.1, 0.2, 0.3]));
    assert_eq!(set.samples[1].molecule.total_charge(), 1);
    assert_eq!(set.samples[1].molecule.spin_multiplicity(), 2);
    // The geometry survived the bohr/angstrom boundary.
    let z = set.samples[0].molecule.atoms()[1].position[2];
    assert!(
        (z - 0.74 * crate::molecule::BOHR_PER_ANGSTROM).abs() <= 1.0e-9,
        "the second hydrogen is at {z} bohr"
    );
}

/// `dataset build` from a directory of xyz plus an energy CSV, including the
/// two ways it can be incomplete.
#[test]
fn build_from_an_xyz_directory_needs_every_label() {
    let directory = scratch("build_dir");
    let xyz = directory.join("xyz");
    std::fs::create_dir_all(&xyz).expect("dirs");
    for name in ["a", "b"] {
        std::fs::write(xyz.join(format!("{name}.xyz")), "1\n\nH 0.0 0.0 0.0\n").expect("write");
    }
    let csv = directory.join("energies.csv");

    std::fs::write(&csv, "system,energy\na,-0.5\n").expect("write");
    let error = build_frames_from_xyz_dir(
        &xyz,
        &csv,
        directory.join("out"),
        "partial",
        EnergyUnit::Hartree,
    )
    .expect_err("must refuse")
    .to_string();
    assert!(error.contains("no row in the energy CSV"), "{error}");

    std::fs::write(&csv, "system,energy\na,-0.5\nb,-0.6\nc,-0.7\n").expect("write");
    let error = build_frames_from_xyz_dir(
        &xyz,
        &csv,
        directory.join("out"),
        "extra",
        EnergyUnit::Hartree,
    )
    .expect_err("must refuse")
    .to_string();
    assert!(error.contains("has no"), "{error}");

    std::fs::write(&csv, "system,energy\na,-0.5\nb,-0.6\n").expect("write");
    let manifest = build_frames_from_xyz_dir(
        &xyz,
        &csv,
        directory.join("out"),
        "complete",
        EnergyUnit::Hartree,
    )
    .expect("build");
    let set = load(&manifest).expect("load");
    assert_eq!(set.samples.len(), 2);
    assert_eq!(set.samples[0].energy, Some(-0.5));
}

/// A frame manifest with subsets, or a reaction manifest with frames, is
/// refused — the two shapes are not interchangeable.
#[test]
fn the_two_dataset_shapes_are_not_mixed() {
    let directory = scratch("shapes");
    let manifest = directory.join("manifest.toml");
    std::fs::write(
        &manifest,
        "[dataset]\nname = \"x\"\nkind = \"frame\"\nframes = \"f.xyz\"\n\n[[subset]]\n\
         name = \"S\"\nstructures = \"s\"\nreactions = \"r.csv\"\n",
    )
    .expect("write");
    let error = load(&manifest).expect_err("must refuse").to_string();
    assert!(error.contains("carries no [[subset]]"), "{error}");

    std::fs::write(
        &manifest,
        "[dataset]\nname = \"x\"\nkind = \"reaction\"\nframes = \"f.xyz\"\n",
    )
    .expect("write");
    let error = load(&manifest).expect_err("must refuse").to_string();
    assert!(error.contains("takes its structures"), "{error}");
}

/// The predicted-reaction grouping pairs each reaction with its own subset.
#[test]
fn predicted_reaction_energies_group_by_subset() {
    let set = load(EXAMPLE).expect("load");
    // Artificial structure energies: index order is first-seen order.
    let energies: Vec<f64> = (0..set.samples.len()).map(|i| -(i as f64)).collect();
    let grouped = predicted_by_subset(&set, &energies).expect("group");
    assert_eq!(grouped.len(), 2);
    assert_eq!(grouped[0].0, "ASSOC2");
    assert_eq!(grouped[0].1.len(), 2, "two reactions in ASSOC2");
    assert_eq!(grouped[1].0, "ISOM2");
    assert_eq!(grouped[1].1.len(), 2, "two reactions in ISOM2");
    // And a wrong-length energy list is refused rather than zipped short.
    assert!(predicted_by_subset(&set, &energies[..2]).is_err());
}
