// This file is part of gxtb-rs.
//! GXNN streaming must preserve the established bytes and exact Adam resume.

use gxtb_rs::nn::{
    checkpoint::{self, CheckpointMetadata},
    model::{Architecture, NnModel, ReadoutMode},
    train::{AdamW, TrainOptions},
};

/// Independent reference for the pre-streaming GXNN writer's wire format.
fn legacy_bytes(model: &NnModel, metadata: &CheckpointMetadata) -> Vec<u8> {
    let mut bytes = b"GXNNv005".to_vec();
    let a = &model.architecture;
    assert_eq!(a.readout_mode, ReadoutMode::FinalIndependent);
    for value in [
        a.layers,
        a.lmax,
        a.hidden_lmax,
        a.correlation,
        a.channels,
        a.radial_basis,
        a.radial_hidden,
        a.radial_depth,
        a.readout_hidden,
        usize::from(a.global_heads),
    ] {
        bytes.extend_from_slice(&u32::try_from(value).unwrap().to_le_bytes());
    }
    bytes.extend_from_slice(&a.cutoff.to_le_bytes());
    bytes.extend_from_slice(&a.avg_neighbors.to_le_bytes());
    for elements in [model.species(), model.covered_elements.as_slice()] {
        bytes.extend_from_slice(&u32::try_from(elements.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(elements);
    }
    bytes.extend_from_slice(&(model.parameters.len() as u64).to_le_bytes());
    for value in &model.parameters {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let entries = metadata.entries();
    bytes.extend_from_slice(&u32::try_from(entries.len()).unwrap().to_le_bytes());
    for (key, value) in entries {
        for text in [key, value] {
            bytes.extend_from_slice(&u32::try_from(text.len()).unwrap().to_le_bytes());
            bytes.extend_from_slice(text.as_bytes());
        }
    }
    bytes
}

#[test]
fn streaming_preserves_legacy_checkpoint_bytes_and_the_next_adam_update() {
    let mut model = NnModel::with_species(
        Architecture {
            layers: 2,
            lmax: 2,
            hidden_lmax: 1,
            correlation: 2,
            channels: 6,
            radial_basis: 5,
            radial_hidden: 7,
            radial_depth: 2,
            readout_hidden: 9,
            global_heads: true,
            density_head: false,
            ..Architecture::lite()
        },
        &[1, 6, 8],
        2026,
    )
    .unwrap();
    model.covered_elements = vec![1, 6, 8];
    assert!(
        model.parameter_count() > 4096,
        "exercise multiple hex-buffer chunks"
    );
    assert_ne!(
        model.parameter_count() % 4096,
        0,
        "exercise the partial final chunk"
    );
    let options = TrainOptions::default();
    let mut optimizer = AdamW::new(
        model.parameter_count(),
        options.learning_rate,
        options.weight_decay,
    );
    let gradient: Vec<f64> = (0..model.parameter_count())
        .map(|i| ((i % 37) as f64 - 18.0) * 1.0e-5)
        .collect();
    for _ in 0..3 {
        optimizer.update(&mut model.parameters, &gradient);
    }
    // Preserve bit patterns at the wire boundary, including signed zero and
    // subnormals. These are valid finite checkpoint parameters.
    model.parameters[0] = -0.0;
    model.parameters[1] = f64::from_bits(1);
    model.parameters[2] = 1.0 / 3.0;
    let mut metadata = CheckpointMetadata::default();
    metadata.set("external.provenance", "UTF-8: na\u{00ef}ve");
    metadata.set("steps", "3");
    optimizer.store(&mut metadata);
    let expected = legacy_bytes(&model, &metadata);
    let directory =
        std::env::temp_dir().join(format!("gxtb-streaming-adam-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("model.gxnn");
    // Deliberately stale serialized moments must be replaced, not reused.
    let mut stale = metadata.clone();
    stale.set("adam.first", "stale");
    stale.set("adam.second", "stale");
    optimizer.save_checkpoint(&model, &stale, &path).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), expected);
    let (mut restored_model, restored_metadata) = checkpoint::load_with_metadata(&path).unwrap();
    assert_eq!(restored_metadata, metadata);
    let mut restored =
        AdamW::restore(model.parameter_count(), &options, &restored_metadata).unwrap();
    optimizer.update(&mut model.parameters, &gradient);
    restored.update(&mut restored_model.parameters, &gradient);
    for (index, (left, right)) in model
        .parameters
        .iter()
        .zip(&restored_model.parameters)
        .enumerate()
    {
        assert_eq!(left.to_bits(), right.to_bits(), "resumed parameter {index}");
    }
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(directory).unwrap();
}
