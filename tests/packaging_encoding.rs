// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Packaging encoding gates: a wheel/sdist that installs everywhere.
//!
//! A UTF-8 BOM in `Cargo.toml`/`pyproject.toml` breaks some TOML parsers
//! outright (older cargo reported "expected a table key"), and non-UTF-8
//! bytes or non-ASCII FILENAMES in packaged files are the classic causes of
//! platform-dependent `pip install` failures (zip extraction and metadata
//! reads use locale encodings on some systems). These gates pin the invariant
//! so a stray editor default cannot reintroduce it.
//!
//! Deliberately NOT gated: the parameter TSVs under `data/parameters` carry a
//! historical BOM that the flat loader reads as-is — they are wheel data
//! payload (pip never parses them), and rewriting them risks the byte-level
//! parameter parity this project is built on.

use std::path::Path;

/// Files whose bytes are parsed by packaging toolchains (cargo, maturin, pip).
const PARSED_METADATA: &[&str] = &["Cargo.toml", "pyproject.toml", "README.md"];

#[test]
fn packaging_metadata_is_bom_free_utf8() {
    for name in PARSED_METADATA {
        let bytes = std::fs::read(name).unwrap_or_else(|e| panic!("cannot read {name}: {e}"));
        assert!(
            !bytes.starts_with(&[0xEF, 0xBB, 0xBF]),
            "{name} starts with a UTF-8 BOM; some TOML/metadata parsers reject it"
        );
        assert!(
            std::str::from_utf8(&bytes).is_ok(),
            "{name} is not valid UTF-8; pip metadata reads decode it as UTF-8"
        );
    }
}

/// Every file that ships in the wheel (python package + parameter data) must
/// have an ASCII path: zip extraction of non-ASCII names depends on the
/// consumer's locale and filesystem, which is exactly the class of
/// platform-dependent install failure this suite exists to prevent.
#[test]
fn packaged_file_names_are_ascii() {
    fn walk(dir: &Path, hits: &mut Vec<String>) {
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(_) => return,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = path.to_string_lossy();
            if !name.is_ascii() {
                hits.push(name.into_owned());
            }
            if path.is_dir() {
                walk(&path, hits);
            }
        }
    }
    let mut hits = Vec::new();
    for root in ["python", "data/parameters"] {
        walk(Path::new(root), &mut hits);
    }
    assert!(
        hits.is_empty(),
        "non-ASCII file names would make the wheel install locale-dependent: {hits:?}"
    );
}
