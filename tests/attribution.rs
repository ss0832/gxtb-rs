// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Every crate we distribute must carry its own notice.
//!
//! The `gxtb-rs` binary and the `gxtb_rs` extension module STATICALLY LINK
//! their Rust dependencies, so each published artifact is a copy of a
//! substantial portion of every one of them. MIT — the licence of most of the
//! closure — requires that "the above copyright notice and this permission
//! notice shall be included in all copies or substantial portions of the
//! Software"; Apache-2.0 §4 and the BSD licences say the same thing in their
//! own words. Until this repository shipped `LICENSE` (its own
//! GPL-3.0 text) and nothing else, so ~168 crates were being redistributed
//! inside every wheel with no notice at all.
//!
//! These gates ask the GENERAL question rather than checking the crates that
//! happened to be noticed: every `[[package]]` in `Cargo.lock` except the root
//! must appear in `THIRD_PARTY_NOTICES.md`, and every entry there must carry
//! an actual permission grant, not merely name a licence. A dependency added
//! tomorrow fails the build instead of shipping unattributed.
//!
//! Data provenance is covered separately: PARAMETER_NOTICES.md records the
//! axtb-derived baseline tables, and tests/test_axtb_parameter_import.py checks
//! their sources, hashes, coverage and packaging. Solvation and other data
//! retain their separate provenance; this gate covers Rust dependencies.

use std::collections::BTreeSet;

const NOTICES: &str = include_str!("../THIRD_PARTY_NOTICES.md");
const LOCK: &str = include_str!("../Cargo.lock");
const PYPROJECT: &str = include_str!("../pyproject.toml");

/// The root package: it is the thing being licensed, not a dependency.
const ROOT: &str = "gxtb-rs";

/// `(name, version)` of every package in `Cargo.lock`.
///
/// This crate declares no `dev-dependencies`, so the lock file IS the
/// distributed closure once the root is removed — which makes this test exact
/// rather than approximate. Should a dev-dependency ever be added, this list
/// grows and the notices file must grow with it (or the generator must learn
/// to exclude dev-only crates and this doc must say so).
fn locked_packages() -> Vec<(String, String)> {
    let mut packages = Vec::new();
    let mut name: Option<String> = None;
    for line in LOCK.lines() {
        let line = line.trim();
        if line == "[[package]]" {
            name = None;
        } else if let Some(rest) = line.strip_prefix("name = ") {
            name = Some(rest.trim_matches('"').to_string());
        } else if let Some(rest) = line.strip_prefix("version = ") {
            if let Some(name) = name.take() {
                packages.push((name, rest.trim_matches('"').to_string()));
            }
        }
    }
    packages
}

/// Crate names the notices file lists in its index table.
fn noticed_crates() -> BTreeSet<String> {
    NOTICES
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            let rest = line.strip_prefix("| `")?;
            let (name, _) = rest.split_once('`')?;
            Some(name.to_string())
        })
        .collect()
}

#[test]
fn every_distributed_crate_has_a_notice() {
    let noticed = noticed_crates();
    assert!(
        noticed.len() > 100,
        "the notices index parsed as {} rows; the parser or the file shape changed",
        noticed.len()
    );
    let missing: Vec<String> = locked_packages()
        .into_iter()
        .map(|(name, _version)| name)
        .filter(|name| name != ROOT && !noticed.contains(name))
        .collect();
    assert!(
        missing.is_empty(),
        "these crates are linked into the published artifacts but have no entry in \
         THIRD_PARTY_NOTICES.md: {missing:?}. Regenerate it with \
         tools/scripts/gen_third_party_notices.sh — a dependency must not ship unattributed"
    );
}

#[test]
fn the_notices_file_carries_permission_grants_not_just_licence_names() {
    // The failure this catches is a notices file that lists SPDX identifiers
    // and nothing else: an index is not a notice, because the requirement is
    // to reproduce the copyright and permission text itself.
    let mit = NOTICES
        .matches("Permission is hereby granted, free of charge")
        .count();
    let apache = NOTICES.matches("Apache License").count();
    assert!(
        mit >= 20,
        "only {mit} MIT permission grants in THIRD_PARTY_NOTICES.md; most of the \
         dependency closure is MIT, so the texts are not actually being reproduced"
    );
    assert!(
        apache >= 1,
        "no Apache-2.0 text in THIRD_PARTY_NOTICES.md, though crates in the closure \
         declare it"
    );
    // `faer` vendors Eigen, LAPACK and SuiteSparse and ships THEIR notices in
    // its tarball; those must reach our file too, since they reach our binary.
    for upstream in ["Mozilla Public License", "Redistributions in binary form"] {
        assert!(
            NOTICES.contains(upstream),
            "THIRD_PARTY_NOTICES.md is missing {upstream:?}, which a crate in the \
             closure ships as a vendored upstream notice"
        );
    }
}

#[test]
fn the_notices_file_reports_no_unresolved_crate() {
    // The generator writes an "Unresolved" section for a crate whose declared
    // licence no bundled text covers and for which it has no canonical text.
    // That is a question for a human, and it must not be answered by silence.
    assert!(
        !NOTICES.contains("## Unresolved"),
        "THIRD_PARTY_NOTICES.md has an Unresolved section: a crate declares a licence \
         whose text is neither bundled nor known to the generator. Resolve it (add the \
         text, or the licence to tools/scripts/gen_third_party_notices.py) before releasing"
    );
}

/// The `[tool.maturin] include = [ … ]` array of `pyproject`, as raw text.
///
/// A hand parser rather than a TOML dependency: this crate declares no
/// dev-dependencies (which is what makes
/// [`every_distributed_crate_has_a_notice`] exact), and adding one to read
/// four lines of manifest would trade that away.
fn maturin_include_list(pyproject: &str) -> Option<&str> {
    let start = pyproject.find("\ninclude = [")? + "\ninclude = [".len();
    let end = start + pyproject[start..].find(']')?;
    Some(&pyproject[start..end])
}

/// Does that array carry `path` for `format` ("sdist" / "wheel")?
///
/// One entry per line, which is how the file is written and how `maturin`'s
/// own examples are written; a reflowed array would fail this gate loudly
/// rather than pass it vacuously.
fn include_has(pyproject: &str, path: &str, format: &str) -> bool {
    let Some(list) = maturin_include_list(pyproject) else {
        return false;
    };
    list.lines().any(|line| {
        line.contains(&format!("\"{path}\"")) && line.contains(&format!("\"{format}\""))
    })
}

#[test]
fn the_wheel_and_sdist_ship_the_notices() {
    // A notices file that stays in the repository does not discharge the
    // obligation: it has to be IN the artifact that contains the code.
    let license_files = PYPROJECT
        .lines()
        .find(|line| line.trim_start().starts_with("license-files"))
        .expect("pyproject.toml must declare license-files");
    assert!(
        license_files.contains("THIRD_PARTY_NOTICES.md"),
        "pyproject.toml license-files does not include THIRD_PARTY_NOTICES.md, so the \
         wheel ships the dependency code without the dependency notices: {license_files}"
    );
    assert!(
        license_files.contains("LICENSE"),
        "pyproject.toml license-files does not include LICENSE: {license_files}"
    );
    // The sdist half. This used to read
    //
    //     PYPROJECT.contains("path = \"THIRD_PARTY_NOTICES.md\", format = \"sdist\"")
    //         || PYPROJECT.contains("\"THIRD_PARTY_NOTICES.md\"")
    //
    // whose second disjunct is implied by the `license-files` assert above, so
    // the whole assertion could not fail: deleting the `[tool.maturin]
    // include` entries left it green. It now reads the include array.
    for shipped in ["LICENSE", "THIRD_PARTY_NOTICES.md"] {
        assert!(
            include_has(PYPROJECT, shipped, "sdist"),
            "pyproject.toml `[tool.maturin] include` has no `sdist` entry for {shipped:?}, so \
             the source distribution ships the code without it"
        );
    }
}

/// The include-array parser, on inputs that cannot drift with `pyproject.toml`
/// — so the gate above is known to be able to FAIL, not merely to pass.
#[test]
fn the_include_parser_reads_the_shape_it_claims_to() {
    let real = "[tool.maturin]\ninclude = [\n    { path = \"data/**/*.tsv\", format = \"wheel\" },\n    \
                { path = \"LICENSE\", format = \"sdist\" },\n]\n";
    assert!(include_has(real, "LICENSE", "sdist"));
    // The FORMAT is read, not ignored: the same path under another format is
    // not a match, which is what makes the sdist assertion mean something.
    assert!(!include_has(real, "LICENSE", "wheel"));
    assert!(!include_has(real, "data/**/*.tsv", "sdist"));
    // A path mentioned anywhere else in the file is not an include entry —
    // exactly the confusion the old assertion fell into.
    let elsewhere = "[project]\nlicense-files = [\"LICENSE\", \"THIRD_PARTY_NOTICES.md\"]\n\
                     [tool.maturin]\ninclude = [\n    { path = \"LICENSE\", format = \"sdist\" },\n]\n";
    assert!(!include_has(elsewhere, "THIRD_PARTY_NOTICES.md", "sdist"));
    // No include array at all.
    assert!(maturin_include_list("[tool.maturin]\nfeatures = [\"python\"]\n").is_none());
    assert!(!include_has("[tool.maturin]\n", "LICENSE", "sdist"));
    // A truncated array is not silently treated as empty-and-fine either.
    assert!(
        maturin_include_list("[tool.maturin]\ninclude = [\n    { path = \"LICENSE\"").is_none()
    );
}

#[test]
fn the_generator_is_committed_next_to_what_it_generates() {
    // The notices file is only trustworthy if it can be regenerated and
    // diffed; a hand-maintained one drifts from Cargo.lock silently.
    assert!(
        NOTICES.contains("GENERATED FILE"),
        "THIRD_PARTY_NOTICES.md does not identify itself as generated"
    );
    assert!(
        NOTICES.contains("tools/scripts/gen_third_party_notices.sh"),
        "THIRD_PARTY_NOTICES.md does not name the script that regenerates it"
    );
    assert!(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tools/scripts/gen_third_party_notices.py")
            .is_file(),
        "the generator named by THIRD_PARTY_NOTICES.md is not in the repository"
    );
}

/// The oldest `maturin` that implements PEP 639, i.e. that does anything at
/// all with the `license-files` key [`the_wheel_and_sdist_ship_the_notices`]
/// checks for.
///
/// Raise this together with `pyproject.toml`'s `requires` line if the first
/// supporting release turns out to be later than recorded here.
const PEP639_MATURIN_FLOOR: (u32, u32) = (1, 8);

/// `(major, minor)` of the `maturin>=X.Y` floor in `[build-system] requires`.
fn maturin_floor(pyproject: &str) -> Option<(u32, u32)> {
    let start = pyproject.find("maturin>=")? + "maturin>=".len();
    let rest = &pyproject[start..];
    let digits: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let mut parts = digits.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().unwrap_or("0").parse().ok()?;
    Some((major, minor))
}

/// `license-files` only ships the notices if the BACKEND understands it.
///
/// The wheel is where the 168 statically linked crates actually go, and
/// `license-files` is the only thing putting `THIRD_PARTY_NOTICES.md` into its
/// `.dist-info`: maturin's own license auto-detection globs `LICENSE*`,
/// `COPYING*` and `NOTICE*`, none of which match that name. A backend older
/// than PEP 639 support parses the key, ignores it, and produces a wheel that
/// is missing exactly the file this whole test module is about — silently, with
/// every other gate here still green, because they all read the repository
/// rather than the artifact.
#[test]
fn the_build_backend_floor_can_honour_license_files() {
    let floor = maturin_floor(PYPROJECT).expect(
        "pyproject.toml [build-system] requires must pin a `maturin>=X.Y` floor; without one \
         the wheel may be built by a backend that ignores `license-files`",
    );
    assert!(
        floor >= PEP639_MATURIN_FLOOR,
        "pyproject.toml allows maturin {}.{}, older than the {}.{} that implements PEP 639 \
         `license-files` — a wheel built by such a backend ships the dependency code with no \
         THIRD_PARTY_NOTICES.md in its .dist-info",
        floor.0,
        floor.1,
        PEP639_MATURIN_FLOOR.0,
        PEP639_MATURIN_FLOOR.1,
    );
}

/// The floor parser, on inputs that cannot drift with `pyproject.toml`.
#[test]
fn the_maturin_floor_parser_reads_the_shape_it_claims_to() {
    assert_eq!(
        maturin_floor("requires = [\"maturin>=1.8,<2.0\"]"),
        Some((1, 8))
    );
    assert_eq!(
        maturin_floor("requires = [\"maturin>=1.5,<2.0\"]"),
        Some((1, 5))
    );
    assert_eq!(maturin_floor("requires = [\"maturin>=2\"]"), Some((2, 0)));
    assert_eq!(maturin_floor("requires = [\"maturin\"]"), None);
    assert_eq!(maturin_floor("requires = [\"setuptools\"]"), None);
    // Ordering is on the tuple, so 1.10 must outrank 1.8 rather than sort as
    // a string would.
    assert!(maturin_floor("maturin>=1.10").unwrap() > (1, 8));
}

/// Two sources of NN-xTB training data ask for attribution: author, version,
/// deposit and licence stand in the notices and in the documentation.
#[test]
fn the_notices_name_the_training_data_that_asks_for_it() {
    let manual = include_str!("../docs/nn-xtb.md");
    for (name, version, doi, licence) in [
        ("RDB7", "1.0.1", "10.5281/zenodo.6618262", "CC BY 4.0"),
        (
            "MSR-ACC/TAE25",
            "3",
            "10.5281/zenodo.17629321",
            "CDLA-Permissive-2.0",
        ),
    ] {
        for (file, text, version) in [
            (
                "THIRD_PARTY_NOTICES.md",
                NOTICES,
                format!("version {version}"),
            ),
            ("docs/nn-xtb.md", manual, version.to_string()),
        ] {
            let entry = text
                .lines()
                .find(|line| line.contains(name) && line.contains(doi))
                .unwrap_or_else(|| panic!("{file} does not name {name} with its deposit"));
            for part in [version.as_str(), licence] {
                assert!(entry.contains(part), "{file}, {name}: {part} is missing");
            }
        }
    }
}
