// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `validation/nn_xtb_tests.md` names tests that exist, and every test of the
//! files it covers is named there.

use std::collections::BTreeSet;

/// The functions under a `#[test]` attribute, those that never run left out.
fn tests_of(path: &str) -> BTreeSet<String> {
    let source = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    source
        .split("#[test]")
        .skip(1)
        .filter(|rest| !rest.trim_start().starts_with("#[ignore"))
        .map(|rest| {
            let start = rest.find("fn ").expect("a function follows #[test]") + 3;
            rest[start..].split('(').next().expect("a name").to_string()
        })
        .collect()
}

#[test]
fn every_named_test_exists_and_the_new_files_are_covered() {
    let table = std::fs::read_to_string("validation/nn_xtb_tests.md").expect("table");
    let mut named: BTreeSet<(String, String)> = BTreeSet::new();
    for quoted in table.split('`').skip(1).step_by(2) {
        if let Some((path, test)) = quoted.split_once(".rs::") {
            named.insert((format!("{path}.rs"), test.to_string()));
        } else if let Some((path, test)) = quoted.split_once(".py::") {
            let source = std::fs::read_to_string(format!("{path}.py")).expect("a Python file");
            assert!(
                source.contains(&format!("def {test}(")),
                "{path}.py has no test {test}"
            );
        }
    }
    assert!(named.len() > 30, "the table was not read");
    for (path, test) in &named {
        assert!(tests_of(path).contains(test), "{path} has no test {test}");
    }
    for path in [
        "src/nn/density.rs",
        "src/nn/response_fit.rs",
        "tests/nn_checkpoint_integrity.rs",
        "tests/nn_density_head.rs",
        "tests/nn_following.rs",
        "tests/nn_higher_derivatives.rs",
        "tests/nn_lattice.rs",
        "tests/nn_moved_structure.rs",
        "tests/nn_unknown_elements.rs",
        "tests/nn_linear_response.rs",
        "tests/nn_periodic_force.rs",
        "tests/nn_property_derivatives.rs",
    ] {
        for test in tests_of(path) {
            assert!(
                named.contains(&(path.to_string(), test.clone())),
                "{path}::{test} is missing from the table"
            );
        }
    }
}
