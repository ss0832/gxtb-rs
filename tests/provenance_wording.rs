// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Attribution and publication-record checks.
//!
//! These tests preserve license notices and scientific citations. They do not
//! determine where implementation code originated or whether an expression is
//! protected by copyright.
//!
//! Version 0.4.10 removes the former repository-wide phrase blacklist. Accurate
//! references to binary analysis, reverse engineering, and inspected programs
//! belong in the development record. A text scan cannot certify authorship or
//! replace the source and license evidence documented in
//! `docs/license-and-code-provenance-review.md`.

use std::fs;
use std::path::Path;

/// The licence itself must stay. An audit that only removed text could be
/// "passed" by deleting the attribution, which is the opposite of the intent.
#[test]
fn the_licence_and_attribution_are_still_stated() {
    let manifest = fs::read_to_string("Cargo.toml").expect("Cargo.toml");
    assert!(
        manifest.contains("license = \"GPL-3.0-or-later\""),
        "the crate licence must remain GPL-3.0-or-later"
    );
    assert!(
        Path::new("LICENSE").exists(),
        "the LICENSE file must be distributed"
    );

    let lib = fs::read_to_string("src/lib.rs").expect("src/lib.rs");
    for required in [
        "GPL-3.0-or-later",
        "tblite",
        "dftd4",
        "Attribution",
        "Copyright (C)",
    ] {
        assert!(
            lib.contains(required),
            "src/lib.rs must still state {required:?}"
        );
    }
}

/// The papers the plan requires to be cited must actually be cited.
///
/// A reference that is only in a commit message is not a citation.
#[test]
fn the_required_papers_are_cited_in_the_readme() {
    let readme = fs::read_to_string("README.md").expect("README.md");
    for (what, needle) in [
        ("NN-xTB", "s41467-026-73184"),
        ("DC-g-xTB", "10.26434/chemrxiv.15007156/v1"),
        ("ALPB", "Ehlert"),
        // Author names as registered with the DOI.
        ("NN-xTB authors", "Y. Xia, A. Thie, J. Soon"),
        ("DC-g-xTB authors", "L. B. Dittmer, A. J. Müller"),
        ("DC-xTB authors", "M. Nishida, K. Fujiwara"),
    ] {
        assert!(
            readme.contains(needle),
            "the README must cite {what} (looking for {needle:?})"
        );
    }
}
