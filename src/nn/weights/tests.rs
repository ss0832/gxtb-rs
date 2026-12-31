// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates for the JSON weight export/import round trip.

use super::*;
use crate::nn::layers::SplitMix64;
use crate::nn::model::Architecture;

fn scratch(name: &str) -> std::path::PathBuf {
    let directory = std::env::temp_dir().join("gxtb_nn_weights");
    std::fs::create_dir_all(&directory).expect("scratch directory");
    directory.join(name)
}

fn populated_model() -> (NnModel, CheckpointMetadata) {
    let mut model = NnModel::with_species(
        Architecture {
            layers: 2,
            lmax: 2,
            hidden_lmax: 1,
            correlation: 3,
            channels: 5,
            radial_basis: 4,
            cutoff: 7.5,
            radial_hidden: 6,
            radial_depth: 2,
            readout_hidden: 7,
            readout_mode: crate::nn::model::ReadoutMode::FinalIndependent,
            avg_neighbors: 4.0,
            global_heads: true,
            density_head: false,
        },
        &[1, 6, 7, 8],
        31,
    )
    .expect("model");
    let mut rng = SplitMix64::new(4242);
    for slot in model.parameters.iter_mut() {
        *slot = rng.next_symmetric() * 2.0;
    }
    // Values that a decimal round trip with too few digits would damage.
    model.parameters[0] = f64::MIN_POSITIVE;
    model.parameters[1] = f64::from_bits((-0.1_f64).to_bits() - 1);
    model.parameters[2] = 1.0 / 3.0;
    model.parameters[3] = -0.0;
    model.parameters[4] = 1.0e-300;
    model.covered_elements = vec![1, 6, 7, 8];
    let mut metadata = CheckpointMetadata::default();
    metadata.set(crate::nn::checkpoint::keys::STEPS, "20");
    metadata.set_number(crate::nn::checkpoint::keys::FINAL_LOSS, 1.0 / 7.0);
    metadata.set(crate::nn::checkpoint::keys::NORMALIZATION, "wtmad2");
    metadata.set(
        crate::nn::checkpoint::keys::DATASET,
        "data/nn-example/manifest.toml",
    );
    (model, metadata)
}

/// `export → import → export` is BYTE-IDENTICAL, and every weight comes back
/// bit for bit.
///
/// Decimal text is only a lossless container for an `f64` if the writer emits
/// the shortest round-tripping form and the reader is correctly rounded. Both
/// are true in Rust, and this is what pins it: a writer that switched to
/// `{:.6}` would still produce a plausible file, a model that still ran, and a
/// potential energy surface displaced in the seventh digit.
#[test]
fn export_import_export_is_byte_identical() {
    let (model, metadata) = populated_model();
    let first = to_json(&model, &metadata).expect("export");
    let (reloaded, reloaded_metadata) = from_json(&first).expect("import");
    let second = to_json(&reloaded, &reloaded_metadata).expect("re-export");

    assert_eq!(
        first, second,
        "the second export differs from the first; the JSON round trip is lossy"
    );
    assert_eq!(reloaded.architecture, model.architecture);
    assert_eq!(reloaded.covered_elements, model.covered_elements);
    assert_eq!(reloaded_metadata, metadata, "the metadata did not survive");
    assert_eq!(reloaded.parameters.len(), model.parameters.len());
    for (index, (a, b)) in model
        .parameters
        .iter()
        .zip(reloaded.parameters.iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "weight {index} changed: {a:.20e} -> {b:.20e}"
        );
    }
    println!(
        "weights round trip: {} bytes, {} parameters, {} tensors, all bits identical",
        first.len(),
        model.parameters.len(),
        model.tensor_layout().len()
    );
}

/// The same round trip through the FILES the CLI writes, and through the
/// binary checkpoint in between — `export` then `import` then `export`.
#[test]
fn the_file_round_trip_goes_through_the_binary_checkpoint() {
    let (model, metadata) = populated_model();
    let gxnn = scratch("round.gxnn");
    let first_json = scratch("round1.json");
    let second_gxnn = scratch("round2.gxnn");
    let second_json = scratch("round2.json");

    crate::nn::checkpoint::save_with_metadata(&model, &metadata, &gxnn).expect("save");
    let (from_file, meta_from_file) =
        crate::nn::checkpoint::load_with_metadata(&gxnn).expect("load");
    assert_eq!(
        meta_from_file, metadata,
        "the GXNN metadata section is lossy"
    );
    export(&from_file, &meta_from_file, &first_json).expect("export");

    let (imported, imported_metadata) = import(&first_json).expect("import");
    crate::nn::checkpoint::save_with_metadata(&imported, &imported_metadata, &second_gxnn)
        .expect("save");
    let (round, round_metadata) =
        crate::nn::checkpoint::load_with_metadata(&second_gxnn).expect("load");
    export(&round, &round_metadata, &second_json).expect("export");

    let a = std::fs::read(&first_json).expect("read");
    let b = std::fs::read(&second_json).expect("read");
    assert_eq!(
        a, b,
        "the JSON changed across a binary-checkpoint round trip"
    );
    let ga = std::fs::read(&gxnn).expect("read");
    let gb = std::fs::read(&second_gxnn).expect("read");
    assert_eq!(
        ga, gb,
        "the GXNN checkpoint changed across the JSON round trip"
    );
    println!(
        "file round trip: {} JSON bytes, {} GXNN bytes, both identical after export -> import \
         -> export",
        a.len(),
        ga.len()
    );

    for path in [&gxnn, &first_json, &second_gxnn, &second_json] {
        let _ = std::fs::remove_file(path);
    }
}

/// A pre-MACE checkpoint (`v001` / `v002`) is refused by name, not
/// reinterpreted: its weights index the two-body network the MACE layout
/// replaced, so reading them into the MACE shape would be a model of
/// arbitrary numbers that still runs. The JSON side refuses schema version 1
/// for the same reason.
#[test]
fn a_pre_mace_checkpoint_is_refused_by_name() {
    let (model, metadata) = populated_model();
    let path = scratch("current.gxnn");
    crate::nn::checkpoint::save(&model, &path).expect("save");
    let bytes = std::fs::read(&path).expect("read");
    for magic in [b"GXNNv001", b"GXNNv002"] {
        let mut legacy_bytes = bytes.clone();
        legacy_bytes[..8].copy_from_slice(magic);
        let legacy = scratch("legacy.gxnn");
        std::fs::write(&legacy, &legacy_bytes).expect("write");
        let error = crate::nn::checkpoint::load_with_metadata(&legacy)
            .expect_err("a pre-MACE checkpoint must be refused")
            .to_string();
        assert!(error.contains("pre-MACE"), "{error}");
        let _ = std::fs::remove_file(&legacy);
    }
    let text = to_json(&model, &metadata).expect("export");
    let version_one = text.replacen(&format!("\"version\": {VERSION}"), "\"version\": 1", 1);
    assert_ne!(text, version_one, "the version field was not found");
    assert!(
        from_json(&version_one).is_err(),
        "a version-1 weights file must be refused"
    );
    let _ = std::fs::remove_file(&path);
}

/// Weights trained against a different class BOUND are refused by name.
///
/// `B(x) = s·tanh(c·x/s)`: loading a head trained at one `s` under another
/// rescales every shift of that class. The surface stays smooth and the SCF
/// still converges, so nothing but this check would notice.
#[test]
fn weights_trained_against_another_bound_are_refused() {
    let (model, metadata) = populated_model();
    let text = to_json(&model, &metadata).expect("export");
    let entry = crate::nn::registry::class("increment").expect("registered");
    assert!(
        text.contains("\"id\": \"increment\""),
        "the class table is not in the file"
    );
    // Move `increment`'s bound and nothing else.
    let from = format!(
        "\"id\": \"increment\", \"array\": \"pa_increment\", \"layout\": \"Atom\", \"mechanism\": \"FockLevel\", \"parameterization\": \"Additive\", \"bound\": {}",
        entry.bound
    );
    assert!(
        text.contains(&from),
        "class row not found verbatim:\n{text}"
    );
    let tampered = text.replace(
        &from,
        &from.replace(&format!("\"bound\": {}", entry.bound), "\"bound\": 0.5"),
    );
    let error = from_json(&tampered).expect_err("must refuse").to_string();
    assert!(
        error.contains("increment") && error.contains("bound"),
        "the refusal must name the class and the bound: {error}"
    );
    println!("bound-mismatch refusal: {error}");
}

/// A non-finite weight is refused at export rather than written as `NaN`.
#[test]
fn a_diverged_model_is_not_exported_as_nan() {
    let (mut model, metadata) = populated_model();
    model.parameters[7] = f64::NAN;
    let error = to_json(&model, &metadata)
        .expect_err("must refuse")
        .to_string();
    assert!(error.contains("non-finite"), "{error}");
    model.parameters[7] = f64::INFINITY;
    assert!(to_json(&model, &metadata).is_err());
}

/// Malformed or foreign JSON is refused with the offset, not silently
/// half-loaded.
#[test]
fn malformed_weights_are_refused() {
    assert!(from_json("").is_err(), "empty input");
    assert!(from_json("{}").is_err(), "no format field");
    assert!(
        from_json("{\"format\": \"something-else\", \"version\": 1}").is_err(),
        "a foreign format must be rejected"
    );
    let (model, metadata) = populated_model();
    let text = to_json(&model, &metadata).expect("export");
    // Truncated mid-array.
    let cut = &text[..text.len() / 2];
    assert!(from_json(cut).is_err(), "a truncated file must be rejected");
    // Trailing text after the object.
    let trailing = format!("{text} oops");
    assert!(
        from_json(&trailing).is_err(),
        "trailing content must be rejected"
    );
    // A tensor with the wrong number of values.
    let broken = text.replacen("\"data\": [", "\"data\": [1.0, ", 1);
    assert!(
        from_json(&broken).is_err(),
        "a tensor whose data length disagrees with its shape must be rejected"
    );
}

/// The imported model reproduces the exporting model's ENERGY exactly.
///
/// The bit-identity check above is the mechanism; this is the consequence a
/// user cares about, measured on a real SCF rather than inferred.
#[test]
fn an_imported_model_reproduces_the_energy() {
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -0.143225],
            },
            Atom {
                atomic_number: 1,
                position: [0.21, 1.489554, 1.136548],
            },
            Atom {
                atomic_number: 1,
                position: [-0.37, -1.612, 0.97],
            },
        ],
        0,
    )
    .expect("water");
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));

    // A model with REAL (non-zero) readout weights, so the shifts are not all
    // zero and the comparison is not 0 == 0.
    let mut model = NnModel::new(Architecture::lite(), 7).expect("model");
    let mut rng = SplitMix64::new(11);
    for slot in model.parameters.iter_mut() {
        *slot = rng.next_symmetric() * 0.5;
    }
    model.covered_elements = vec![1, 8];
    let metadata = CheckpointMetadata::default();

    let energy_of = |model: &NnModel| -> f64 {
        let shifts = model.predict(&molecule).expect("predict");
        assert!(
            shifts.max_abs() > 0.0,
            "the probe model predicts all-zero shifts, so this gate would compare baselines"
        );
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-12;
        options.nn_shifts = Some(std::sync::Arc::new(shifts));
        calculator
            .calculate_with_generated_scf(&molecule, options)
            .expect("scf")
            .energy
            .total()
    };

    let before = energy_of(&model);
    let text = to_json(&model, &metadata).expect("export");
    let (imported, _) = from_json(&text).expect("import");
    let after = energy_of(&imported);
    println!(
        "imported model energy {after:.15} Eh vs original {before:.15} Eh (difference {:.3e} Eh)",
        (after - before).abs()
    );
    assert_eq!(
        before.to_bits(),
        after.to_bits(),
        "the imported model gives {after:.17e} Eh where the original gives {before:.17e} Eh"
    );
}

/// A version-3 weights file (independent heads, no `global_heads` flag, a class
/// table without the global classes) reads as a model WITHOUT global heads.
/// The version-3 text is today's export of such a model with the version
/// number and the flag line put back the way the version-3 writer wrote them.
#[test]
fn a_version_three_file_reads_as_a_model_without_global_heads() {
    let (model, metadata) = populated_model();
    let mut plain = NnModel::with_species(
        Architecture {
            global_heads: false,
            density_head: false,
            ..model.architecture.clone()
        },
        model.species(),
        31,
    )
    .expect("model");
    let prefix = plain.parameters.len();
    plain
        .parameters
        .copy_from_slice(&model.parameters[..prefix]);
    plain.covered_elements = model.covered_elements.clone();
    let text = to_json(&plain, &metadata).expect("export");
    assert!(
        !text.contains("h0_kshell"),
        "a model without global heads lists no global class"
    );
    let version_three = text
        .replacen(&format!("\"version\": {VERSION}"), "\"version\": 3", 1)
        .replacen(",\n    \"global_heads\": false", "", 1);
    assert_ne!(version_three, text);
    assert!(!version_three.contains("global_heads"));
    let (restored, _) = from_json(&version_three).expect("a version-3 file must read");
    assert!(!restored.architecture.global_heads);
    assert_eq!(restored.parameters, plain.parameters);
}
