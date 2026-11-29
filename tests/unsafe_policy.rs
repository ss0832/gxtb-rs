// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `unsafe` is forbidden for this package AT THE CARGO LEVEL.
//!
//! `src/lib.rs` has carried `#![forbid(unsafe_code)]` since the start, but a
//! crate-root attribute governs ONE target: the library. The two binaries,
//! the examples and every integration test under `tests/` are separate
//! crates that never saw it, and a single `#![allow(unsafe_code)]` edit to
//! `lib.rs` would have reopened the library as well. The `[lints.rust]`
//! table in `Cargo.toml` (`unsafe_code = "forbid"`) is passed to rustc as
//! `-F unsafe_code` for EVERY target of the package, and `forbid` cannot be
//! relaxed from inside the source: an `#[allow(unsafe_code)]` anywhere is a
//! hard error ("allow(unsafe_code) incompatible with previous forbid"), as is
//! any `unsafe` block, `unsafe fn` or `unsafe impl`. The compiler is the
//! gate; this test pins the manifest line the compiler reads, so the policy
//! cannot be deleted from `Cargo.toml` without a test naming it.
//!
//! What this does NOT cover, stated so nobody assumes it: dependencies are
//! compiled with their own lint settings (`faer`, `rayon`, `pyo3`, `numpy`
//! contain `unsafe` by necessity). Auditing dependency `unsafe` is a
//! separate tool's job (`cargo geiger`, `cargo deny`), not a manifest lint.

/// The manifest as the compiler sees it (the test and the lint read the same
/// bytes, so a stale copy cannot pass here).
const MANIFEST: &str = include_str!("../Cargo.toml");

/// Returns the body of the `[lints.rust]` table: the lines after its header
/// up to the next table header.
fn lints_rust_table(manifest: &str) -> Option<Vec<&str>> {
    let mut lines = manifest.lines();
    lines.by_ref().find(|line| line.trim() == "[lints.rust]")?;
    Some(
        lines
            .take_while(|line| !line.trim_start().starts_with('['))
            .collect(),
    )
}

/// A `key = value` line with comments stripped, or `None` for blank/comment
/// lines — enough TOML for a lint table (no strings contain `#`).
fn key_value(line: &str) -> Option<(&str, &str)> {
    let code = line.split('#').next().unwrap_or("").trim();
    if code.is_empty() {
        return None;
    }
    let (key, value) = code.split_once('=')?;
    Some((key.trim(), value.trim()))
}

#[test]
fn unsafe_code_is_forbidden_for_every_target_in_the_manifest() {
    let table = lints_rust_table(MANIFEST)
        .expect("Cargo.toml must carry a `[lints.rust]` table; it is where unsafe is forbidden");
    let level = table
        .iter()
        .filter_map(|line| key_value(line))
        .find(|(key, _)| *key == "unsafe_code")
        .map(|(_, value)| value)
        .expect("`[lints.rust]` must set `unsafe_code`");
    // The level must be FORBID: `deny` can be overridden by an in-source
    // `#[allow(unsafe_code)]`, which is exactly the loophole this closes.
    // Both the bare-string and the `{ level = "forbid", ... }` spellings are
    // accepted; anything else is a policy change and must fail here.
    let forbids = level == "\"forbid\""
        || (level.starts_with('{') && level.contains("level") && level.contains("\"forbid\""));
    assert!(
        forbids,
        "Cargo.toml `[lints.rust] unsafe_code` is `{level}`; the policy is `\"forbid\"` \
         (it applies to the library, both binaries, the examples and these tests)"
    );
}

#[test]
fn the_library_root_still_states_the_policy_for_readers() {
    // Redundant with the manifest lint by construction, kept because it is
    // the line a reader of `lib.rs` sees first. Dropping it is allowed only
    // together with this test, i.e. deliberately.
    let lib = include_str!("../src/lib.rs");
    assert!(
        lib.lines()
            .any(|line| line.trim() == "#![forbid(unsafe_code)]"),
        "src/lib.rs no longer carries `#![forbid(unsafe_code)]`; the Cargo-level lint \
         still forbids unsafe, but the crate root should say so where readers look"
    );
}

#[test]
fn the_table_parser_reads_the_shape_it_claims_to() {
    // The parser above is deliberately tiny; make sure it cannot pass on a
    // manifest that merely mentions the words.
    let none = "[package]\nname = \"x\"\n# unsafe_code = \"forbid\"\n";
    assert!(lints_rust_table(none).is_none());

    let deny = "[lints.rust]\nunsafe_code = \"deny\" # not enough\n[lints.clippy]\n";
    let table = lints_rust_table(deny).unwrap();
    let level = table
        .iter()
        .filter_map(|line| key_value(line))
        .find(|(k, _)| *k == "unsafe_code")
        .map(|(_, v)| v)
        .unwrap();
    assert_eq!(
        level, "\"deny\"",
        "comment must be stripped, value kept verbatim"
    );

    let other_table = "[lints.clippy]\nunsafe_code = \"forbid\"\n";
    assert!(
        lints_rust_table(other_table).is_none(),
        "`unsafe_code` under `[lints.clippy]` is not the rustc lint"
    );
}
