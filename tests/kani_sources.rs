// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

//! The Kani proofs of `validation/kani/orientation` belong to the source of
//! `src/response/orientation_rules.rs` as it is now, and that source is the
//! one the Hessian runs.

use std::fs;

/// FNV-1a over the code with line comments and blank space removed (the
/// same as `validation/kani/orientation/record.py`).
fn code_hash(text: &str) -> String {
    let kept: Vec<String> = text
        .lines()
        .filter_map(|line| {
            if line.trim_start().starts_with("//") {
                return None;
            }
            let code = line.split("//").next().unwrap_or("").trim();
            (!code.is_empty()).then(|| code.split_whitespace().collect::<Vec<_>>().join(" "))
        })
        .collect();
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for byte in kept.join("\n").bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
    format!("{hash:016x}")
}

#[test]
fn the_kani_record_matches_the_orientation_rules() {
    let rules = fs::read_to_string("src/response/orientation_rules.rs").unwrap();
    let record = fs::read_to_string("validation/kani/orientation/proved-source.txt").unwrap();
    let recorded = record
        .lines()
        .find(|line| line.ends_with(" src/response/orientation_rules.rs"))
        .and_then(|line| line.split_whitespace().next())
        .expect("a recorded hash");
    assert_eq!(
        code_hash(&rules),
        recorded,
        "src/response/orientation_rules.rs changed since its Kani proofs were run: \
         run `python3 record.py` in validation/kani/orientation"
    );
}

/// The proved functions are the ones that decide: the orientation step and
/// the Hessian call them, and the decisions are not written out again there.
#[test]
fn the_hessian_decides_through_the_proved_rules() {
    let read = |path: &str| fs::read_to_string(path).unwrap();
    let orientation = read("src/response/pi_orientation.rs");
    let hessian = read("src/hessian/mod.rs");
    let soft = read("src/response/soft_reference.rs");
    let relaxed = read("src/hessian/relaxed_total.rs");
    let nn_hessian = read("src/nn/path_hessian.rs");
    for (text, call, file) in [
        (&orientation, "orientation_rules::choose_at_geometry(", "pi_orientation.rs"),
        (&orientation, "orientation_rules::choose_on_probe(", "pi_orientation.rs"),
        // The orientation test lives in one place, `soft_reference::is_oriented`,
        // which calls the proved rule; the Hessian, the relaxed density and
        // the NN-xTB Hessian ask it.
        (&soft, "orientation_rules::is_oriented(", "soft_reference.rs"),
        (&hessian, "soft_reference::is_oriented(", "hessian/mod.rs"),
        (&relaxed, "soft_reference::is_oriented(", "relaxed_total.rs"),
        (&nn_hessian, "soft_reference::is_oriented(", "nn/path_hessian.rs"),
        (&hessian, "orientation_rules::reference_flags(", "hessian/mod.rs"),
        (&hessian, "orientation_rules::converged_after(", "hessian/mod.rs"),
        (&soft, "orientation_rules::next_refinement(", "soft_reference.rs"),
    ] {
        assert!(text.contains(call), "{file} no longer calls {call}");
    }
    assert!(!orientation.contains("ENERGY_RESOLUTION {"), "an energy comparison written out again");
    assert!(!hessian.contains("soft.warning().filter("), "the old flag rule is back");
    // No caller decides "oriented" by itself again.
    for (text, file) in [(&hessian, "hessian/mod.rs"), (&relaxed, "relaxed_total.rs"), (&nn_hessian, "nn/path_hessian.rs")] {
        assert!(!text.contains("orientation_rules::is_oriented("), "{file} writes the orientation test out again");
    }
}
