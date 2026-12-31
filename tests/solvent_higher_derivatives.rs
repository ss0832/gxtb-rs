// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Third and fourth nuclear derivatives in an implicit solvent warn that the
//! cavity is not smooth that far (`response::solvent_smoothness`). The values
//! are not changed, the Hessian does not warn, and the gas phase does not
//! warn.

use gxtb_rs::anharmonic::{AnharmonicOptions, AnharmonicRoute, cubic_force_constants};
use gxtb_rs::diagnostics::warning_sink::capture;
use gxtb_rs::hessian::analytic_hessian_report;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants_along};
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, analytic_quartic_force_constants_along,
};
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::solvation::cpcmx::CpcmxMode;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const PARAMETERS: &str = "data/parameters";

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).expect("parameters"))
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom { atomic_number: 8, position: [0.0, 0.0, -0.143225] },
            Atom { atomic_number: 1, position: [0.0, 1.489554, 1.136548] },
            Atom { atomic_number: 1, position: [0.0, -1.489554, 1.136548] },
        ],
        0,
    )
    .expect("water")
}

fn options(solvation: Option<SolvationRequest>) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions { solvation, ..Default::default() };
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

/// Every solvent model, named as the warning names it.
fn solvents() -> Vec<(&'static str, SolvationRequest)> {
    let small = |mut request: SolvationRequest| {
        request.grid_size = 110;
        request
    };
    vec![
        ("ALPB", small(SolvationRequest::from_solvent_name(PARAMETERS, "water").unwrap())),
        ("CPCM", small(SolvationRequest::cpcm_from_dielectric(PARAMETERS, 78.4).unwrap())),
        (
            "CPCM-X",
            small(
                SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", CpcmxMode::SelfConsistent)
                    .unwrap(),
            ),
        ),
    ]
}

/// The `[solvation]` lines that speak of `order` (`"third"` or `"fourth"`).
fn lines_about<'a>(lines: &'a [String], order: &str) -> Vec<&'a String> {
    lines
        .iter()
        .filter(|line| line.starts_with("WARNING [solvation]") && line.contains(order))
        .collect()
}

fn unit_patterns(molecule: &Molecule) -> Vec<Vec<[f64; 3]>> {
    (0..3 * molecule.len())
        .map(|dof| {
            let mut pattern = vec![[0.0; 3]; molecule.len()];
            pattern[dof / 3][dof % 3] = 1.0;
            pattern
        })
        .collect()
}

#[test]
fn cubic_and_quartic_constants_in_every_solvent_model_warn_once_and_name_the_model() {
    let calc = calculator();
    let molecule = water();
    let patterns = unit_patterns(&molecule);
    for (model, solvent) in solvents() {
        let scf = options(Some(solvent));
        let (cubic, lines) = capture(|| {
            analytic_cubic_force_constants_along(
                &calc,
                &molecule,
                &scf,
                &AnalyticCubicOptions::default(),
                &patterns,
                &[[2, 2, 2], [2, 2, 5]],
            )
        });
        cubic.unwrap_or_else(|error| panic!("{model} cubic: {error}"));
        let third = lines_about(&lines, "third nuclear derivatives");
        assert_eq!(third.len(), 1, "{model}: {lines:?}");
        assert!(third[0].contains(&format!("with {model}:")), "{model}: {}", third[0]);
        assert!(lines_about(&lines, "fourth").is_empty(), "{model}: {lines:?}");

        let (quartic, lines) = capture(|| {
            analytic_quartic_force_constants_along(
                &calc,
                &molecule,
                &scf,
                &AnalyticQuarticOptions::default(),
                &patterns,
                &[[2, 2, 2, 2]],
            )
        });
        quartic.unwrap_or_else(|error| panic!("{model} quartic: {error}"));
        let fourth = lines_about(&lines, "fourth nuclear derivatives");
        assert_eq!(fourth.len(), 1, "{model}: {lines:?}");
        assert!(fourth[0].contains(&format!("with {model}:")), "{model}: {}", fourth[0]);
    }
}

/// VPT2's force field, by both routes: one line for the cubic and one for the
/// quartic constants it is built on.
#[test]
fn the_vpt2_force_field_in_a_solvent_warns_for_both_orders_on_both_routes() {
    let calc = calculator();
    let molecule = water();
    for (model, solvent) in solvents().into_iter().filter(|(model, _)| *model != "CPCM") {
        for route in [AnharmonicRoute::Analytic, AnharmonicRoute::ModeDifferenced] {
            let scf = options(Some(solvent.clone()));
            let anharmonic = AnharmonicOptions { route, ..Default::default() };
            let (field, lines) =
                capture(|| cubic_force_constants(&calc, &molecule, &scf, &anharmonic));
            field.unwrap_or_else(|error| panic!("{model} {route:?}: {error}"));
            assert_eq!(lines_about(&lines, "third nuclear").len(), 1, "{model} {route:?}: {lines:?}");
            assert_eq!(lines_about(&lines, "fourth nuclear").len(), 1, "{model} {route:?}: {lines:?}");
            for line in lines_about(&lines, "nuclear derivatives") {
                assert!(line.contains(&format!("with {model}:")), "{model} {route:?}: {line}");
            }
        }
    }
}

#[test]
fn the_hessian_in_a_solvent_does_not_warn() {
    let calc = calculator();
    let molecule = water();
    for (model, solvent) in solvents() {
        let scf = options(Some(solvent));
        let (hessian, lines) = capture(|| analytic_hessian_report(&calc, &molecule, &scf));
        hessian.unwrap_or_else(|error| panic!("{model} Hessian: {error}"));
        assert!(
            !lines.iter().any(|line| line.starts_with("WARNING [solvation]")),
            "{model}: {lines:?}"
        );
    }
}

#[test]
fn the_gas_phase_does_not_warn_on_any_route() {
    let calc = calculator();
    let molecule = water();
    let patterns = unit_patterns(&molecule);
    let scf = options(None);
    let ((), lines) = capture(|| {
        analytic_cubic_force_constants_along(
            &calc,
            &molecule,
            &scf,
            &AnalyticCubicOptions::default(),
            &patterns,
            &[[2, 2, 2]],
        )
        .expect("cubic");
        analytic_quartic_force_constants_along(
            &calc,
            &molecule,
            &scf,
            &AnalyticQuarticOptions::default(),
            &patterns,
            &[[2, 2, 2, 2]],
        )
        .expect("quartic");
        for route in [AnharmonicRoute::Analytic, AnharmonicRoute::ModeDifferenced] {
            let anharmonic = AnharmonicOptions { route, ..Default::default() };
            cubic_force_constants(&calc, &molecule, &scf, &anharmonic).expect("force field");
        }
    });
    assert!(
        !lines.iter().any(|line| line.starts_with("WARNING [solvation]")),
        "{lines:?}"
    );
}

/// Capturing the warning changes no number: the solvated cubic constants are
/// the same bits whether the sink buffers the line or prints it. (That the
/// values are those of the model is checked against energy differences by
/// `anharmonic::the_solvated_cubic_constants_match_a_triple_energy_difference`
/// and `cpcmx_anharmonic`.)
#[test]
fn capturing_the_warning_changes_no_value() {
    let calc = calculator();
    let molecule = water();
    let patterns = unit_patterns(&molecule);
    let (_, solvent) = solvents().remove(0);
    let scf = options(Some(solvent));
    let run = || {
        analytic_cubic_force_constants_along(
            &calc,
            &molecule,
            &scf,
            &AnalyticCubicOptions::default(),
            &patterns,
            &[[2, 2, 2], [2, 5, 8]],
        )
        .expect("cubic")
        .values
    };
    let (captured, _) = capture(run);
    let printed = run();
    assert_eq!(captured, printed);
}

// ---------------------------------------------------------------------------
// The command line
// ---------------------------------------------------------------------------

const WATER_XYZ: &str =
    "3\nbohr\nO 0.0 0.0 -0.143225\nH 0.0 1.489554 1.136548\nH 0.0 -1.489554 1.136548\n";

/// The `WARNING [solvation]` lines of one CLI run on water.
fn cli_lines(name: &str, args: &[&str]) -> Vec<String> {
    let path = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("solvent-higher-{name}.xyz"));
    std::fs::write(&path, WATER_XYZ).expect("structure file");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_gxtb-rs"))
        .arg(&path)
        .arg("--bohr")
        .args(args)
        .env("GXTB_PARAMS", PARAMETERS)
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .expect("CLI process");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{args:?}\n{stdout}\n{stderr}");
    stdout
        .lines()
        .chain(stderr.lines())
        .filter(|line| line.trim_start().starts_with("WARNING [solvation]"))
        .map(str::to_string)
        .collect()
}

fn count(lines: &[String], needle: &str) -> usize {
    lines.iter().filter(|line| line.contains(needle)).count()
}

#[test]
fn the_cli_warns_for_cubic_quartic_and_vpt2_in_both_solvents_and_never_otherwise() {
    // (name, arguments, third-order lines, fourth-order lines, model named)
    let cases: [(&str, &[&str], usize, usize, &str); 8] = [
        ("alpb-cubic", &["--alpb", "water", "--cubic-along", "1,1,1"], 1, 0, "ALPB"),
        ("cpcmx-cubic", &["--cpcmx", "water", "--cubic-along", "1,1,1"], 1, 0, "CPCM-X"),
        ("alpb-quartic", &["--alpb", "water", "--quartic-cartesian", "3,3,3,3"], 0, 1, "ALPB"),
        ("cpcmx-quartic", &["--cpcmx", "water", "--quartic-cartesian", "3,3,3,3"], 0, 1, "CPCM-X"),
        ("alpb-vpt2", &["--alpb", "water", "--anharm"], 1, 1, "ALPB"),
        (
            "cpcmx-vpt2-differenced",
            &["--cpcmx", "water", "--anharm", "--anharm-route", "mode-differenced"],
            1,
            1,
            "CPCM-X",
        ),
        ("alpb-hessian", &["--alpb", "water", "--hessian"], 0, 0, ""),
        ("cpcmx-hessian", &["--cpcmx", "water", "--hessian"], 0, 0, ""),
    ];
    for (name, args, third, fourth, model) in cases {
        let lines = cli_lines(name, args);
        assert_eq!(count(&lines, "third nuclear"), third, "{name}: {lines:?}");
        assert_eq!(count(&lines, "fourth nuclear"), fourth, "{name}: {lines:?}");
        assert_eq!(lines.len(), third + fourth, "{name}: {lines:?}");
        for line in &lines {
            assert!(line.contains(&format!("with {model}:")), "{name}: {line}");
        }
    }
    for (name, args) in [
        ("gas-cubic", &["--cubic-along", "1,1,1"][..]),
        ("gas-quartic", &["--quartic-cartesian", "3,3,3,3"][..]),
        ("gas-vpt2", &["--anharm"][..]),
    ] {
        assert!(cli_lines(name, args).is_empty(), "{name}");
    }
}
