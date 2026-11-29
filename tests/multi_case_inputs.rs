// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::collections::BTreeSet;
use std::path::Path;

use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

struct ParityCase {
    file: &'static str,
    atom_count: usize,
    elements: &'static [u8],
}

const PARITY_CASES: &[ParityCase] = &[
    ParityCase {
        file: "phosphine.xyz",
        atom_count: 4,
        elements: &[1, 15],
    },
    ParityCase {
        file: "borane.xyz",
        atom_count: 4,
        elements: &[1, 5],
    },
    ParityCase {
        file: "methane.xyz",
        atom_count: 5,
        elements: &[1, 6],
    },
    ParityCase {
        file: "ethane.xyz",
        atom_count: 8,
        elements: &[1, 6],
    },
    ParityCase {
        file: "benzene.xyz",
        atom_count: 12,
        elements: &[1, 6],
    },
    ParityCase {
        file: "ferrocene.xyz",
        atom_count: 21,
        elements: &[1, 6, 26],
    },
    ParityCase {
        file: "cucl.xyz",
        atom_count: 2,
        elements: &[17, 29],
    },
    ParityCase {
        file: "uranium_hexafluoride.xyz",
        atom_count: 7,
        elements: &[9, 92],
    },
];

const REQUESTED_SCC_CASES: &[&str] = &[
    "methane.xyz",
    "ethane.xyz",
    "benzene.xyz",
    "phosphine.xyz",
    "ferrocene.xyz",
    "uranium_hexafluoride.xyz",
];

#[test]
fn non_water_parity_inputs_parse_and_cover_requested_elements() {
    let root = Path::new("validation/oracle/parity_cases");
    for case in PARITY_CASES {
        let molecule =
            Molecule::from_xyz_file(root.join(case.file), CoordinateUnit::Angstrom).unwrap();
        assert_eq!(molecule.len(), case.atom_count, "{}", case.file);
        assert_eq!(molecule.total_charge(), 0, "{}", case.file);
        assert_eq!(molecule.spin_multiplicity(), 1, "{}", case.file);

        let actual: BTreeSet<u8> = molecule.atomic_numbers().into_iter().collect();
        let expected: BTreeSet<u8> = case.elements.iter().copied().collect();
        assert_eq!(actual, expected, "{}", case.file);
    }
}

#[test]
fn requested_non_water_cases_run_generated_scc_smoke() {
    let root = Path::new("validation/oracle/parity_cases");
    let store = ParameterStore::from_path("data/parameters").unwrap();
    let calculator = GxtbCalculator::new(store);

    for file in REQUESTED_SCC_CASES {
        let molecule = Molecule::from_xyz_file(root.join(file), CoordinateUnit::Angstrom).unwrap();
        let mut options = GeneratedScfOptions::default();
        options.scf.max_cycles = 24;
        options.scf.energy_tolerance = 1.0e2;
        options.scf.density_tolerance = 1.0e2;
        options.scf.residual_tolerance = 1.0e2;
        options.include_derivative_buffers = false;
        options.scc_max_cycles = 1;
        options.scc_charge_tolerance = 1.0e2;
        let generated = calculator
            .generate_scf_state(&molecule, options)
            .unwrap_or_else(|err| panic!("{file}: generated SCC smoke failed: {err}"));
        let charges = generated
            .electronic_state
            .atomic_charges
            .as_ref()
            .unwrap_or_else(|| panic!("{file}: missing generated atomic charges"));
        assert!(charges.iter().all(|value| value.is_finite()), "{file}");
        let fock = generated
            .electronic_state
            .fock
            .as_ref()
            .unwrap_or_else(|| panic!("{file}: missing generated Fock matrix"));
        assert!(fock.data().iter().all(|value| value.is_finite()), "{file}");
    }
}

#[test]
fn non_water_parity_elements_have_core_gxtb_parameters() {
    let store = ParameterStore::from_path("data/parameters").unwrap();
    let view = store.gxtb();
    let elements = PARITY_CASES
        .iter()
        .flat_map(|case| case.elements.iter().copied())
        .collect::<BTreeSet<_>>();

    for z in elements {
        assert!(view.cn_rcov(z).is_ok(), "missing covalent radius for Z={z}");
        assert!(view.nshell(z).is_ok(), "missing shell count for Z={z}");
        assert!(
            view.reference_occ(z, 0).is_ok(),
            "missing reference occupation for Z={z}"
        );
        assert!(
            view.h0_shell(z, 0).is_ok(),
            "missing H0 shell data for Z={z}"
        );
        assert!(
            view.shell_hardness(z, 0, 1.0).is_ok(),
            "missing second-order charge hardness for Z={z}"
        );
    }
}
