// This file is part of gxtb-rs.
//! Shared Adam checkpoint metadata must work without the optional training CLI.
use gxtb_rs::nn::{
    checkpoint::CheckpointMetadata,
    train::{AdamDenominator, AdamW},
};

#[test]
fn switching_optimizer_modes_removes_stale_denominator_and_ema_metadata() {
    let mut metadata = CheckpointMetadata::default();
    metadata.set("external.provenance", "keep this value");
    let log_rms = AdamW::with_denominator(2, 1.0e-5, 0.0, AdamDenominator::LogRms);
    log_rms.store(&mut metadata);
    assert_eq!(metadata.get("adam.denominator"), Some("log_rms"));
    assert_eq!(
        metadata.get("adam.second_encoding"),
        Some("log_undecayed_rms_v1")
    );
    let ema_keys = [
        "version",
        "span",
        "warmup",
        "cooldown",
        "observations",
        "value",
        "bad",
        "cooldown_left",
        "history",
    ];
    for key in ema_keys {
        metadata.set(&format!("plateau.train_ema.{key}"), "stale");
    }
    let epsilon = AdamW::new(2, 1.0e-5, 0.0);
    epsilon.store(&mut metadata);
    assert_eq!(metadata.get("adam.denominator"), None);
    assert_eq!(metadata.get("adam.second_encoding"), None);
    for key in ema_keys {
        assert_eq!(metadata.get(&format!("plateau.train_ema.{key}")), None);
    }
    assert_eq!(metadata.get("external.provenance"), Some("keep this value"));
    assert_eq!(metadata.get("adam.step"), Some("0"));
}
