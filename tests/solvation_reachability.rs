// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Solvent model and nuclear derivative order coverage.
//!
//! The explicit probes check each model and spin reference. The default
//! tests verify that the open-shell CPCM-X and closed-shell solvent force
//! constants are analytic and carry their solvent contribution.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants_along};
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, analytic_quartic_force_constants_along,
};
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::solvation::cpcmx::CpcmxMode;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const PARAMETERS: &str = "data/parameters";

fn requests() -> Vec<(&'static str, SolvationRequest)> {
    vec![
        (
            "ALPB",
            SolvationRequest::from_solvent_name(PARAMETERS, "water").expect("alpb"),
        ),
        (
            "CPCM-X/electrostatic",
            SolvationRequest::cpcm_from_solvent_name(PARAMETERS, "water").expect("cpcm"),
        ),
        (
            "CPCM-X/post-scf",
            SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", CpcmxMode::PostScf)
                .expect("post-scf"),
        ),
        (
            "CPCM-X/scf",
            SolvationRequest::cpcmx_from_solvent_name(
                PARAMETERS,
                "water",
                CpcmxMode::SelfConsistent,
            )
            .expect("scf"),
        ),
    ]
}

fn closed_shell() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 9,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.75, 0.15, 0.05],
            },
        ],
        0,
    )
    .expect("HF")
}

fn open_shell() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.83, 0.11, 0.04],
            },
        ],
        0,
        2,
    )
    .expect("OH")
}

fn probe(label: &str, molecule: &Molecule, request: SolvationRequest, shell: &str) {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).expect("parameters"));
    let mut scf = GeneratedScfOptions::default();
    let mut request = request;
    request.grid_size = 110;
    scf.solvation = Some(request);
    scf.include_derivative_buffers = true;

    let say = |order: usize, outcome: Result<f64, gxtb_rs::GxtbError>| match outcome {
        Ok(value) => println!("REACH {label:22} {shell:6} order {order}: OK {value:+.6e}"),
        Err(error) => {
            let stage = match &error {
                gxtb_rs::GxtbError::NotImplemented { stage, .. } => stage.clone(),
                _ => "<not a NotImplemented>".to_string(),
            };
            println!("REACH {label:22} {shell:6} order {order}: REFUSED [{stage}] {error}");
        }
    };

    say(
        1,
        calculator
            .calculate_with_generated_scf(molecule, scf.clone())
            .map(|result| result.gradient.first().map_or(0.0, |g| g[0])),
    );
    say(
        2,
        gxtb_rs::hessian::analytic_hessian(&calculator, molecule, &scf).map(|h| h[(3, 3)]),
    );
    let patterns = vec![vec![[0.0; 3], [1.0, 0.0, 0.0]]];
    say(
        3,
        analytic_cubic_force_constants_along(
            &calculator,
            molecule,
            &scf,
            &AnalyticCubicOptions::default(),
            &patterns,
            &[[0, 0, 0]],
        )
        .map(|r| r.values[0]),
    );
    say(
        4,
        analytic_quartic_force_constants_along(
            &calculator,
            molecule,
            &scf,
            &AnalyticQuarticOptions::default(),
            &patterns,
            &[[0, 0, 0, 0]],
        )
        .map(|r| r.values[0]),
    );
}

#[test]
#[ignore = "reachability probe; run explicitly"]
fn probe_closed_shell() {
    for (label, request) in requests() {
        probe(label, &closed_shell(), request, "closed");
    }
}

#[test]
#[ignore = "reachability probe; run explicitly"]
fn probe_open_shell() {
    for (label, request) in requests() {
        probe(label, &open_shell(), request, "open");
    }
}

/// Both CPCM-X modes contribute to the open-shell analytic force constants.
#[test]
fn open_shell_cpcmx_third_and_fourth_derivatives_carry_the_solvent() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).expect("parameters"));
    let molecule = open_shell();
    let patterns = vec![vec![[0.0; 3], [1.0, 0.0, 0.0]]];
    let evaluate = |request: Option<SolvationRequest>| {
        let mut scf = GeneratedScfOptions::default();
        scf.scf.electronic_kt = Some(0.0);
        scf.solvation = request;
        let third = analytic_cubic_force_constants_along(
            &calculator,
            &molecule,
            &scf,
            &AnalyticCubicOptions::default(),
            &patterns,
            &[[0, 0, 0]],
        )
        .expect("analytic open-shell cubic force constant");
        let fourth = analytic_quartic_force_constants_along(
            &calculator,
            &molecule,
            &scf,
            &AnalyticQuarticOptions::default(),
            &patterns,
            &[[0, 0, 0, 0]],
        )
        .expect("analytic open-shell quartic force constant");
        assert!(third.converged && fourth.converged);
        assert_eq!(third.provenance, Provenance::Analytic);
        assert_eq!(fourth.provenance, Provenance::Analytic);
        let values = [third.values[0], fourth.values[0]];
        assert!(values.iter().all(|value| value.is_finite()));
        values
    };
    let gas = evaluate(None);
    for mode in [CpcmxMode::PostScf, CpcmxMode::SelfConsistent] {
        let mut request = SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", mode)
            .expect("cpcmx request");
        request.grid_size = 110;
        let solvated = evaluate(Some(request));
        let shifts = [solvated[0] - gas[0], solvated[1] - gas[1]];
        eprintln!("CPCM-X/{} open-shell cubic and quartic shifts {shifts:?}", mode.tag());
        assert!(shifts.iter().all(|shift| shift.abs() > 1e-6));
    }
}

/// GATE: the REACHABLE high-order solvated cells really carry the solvent.
///
/// ALPB and the CPCM-X electrostatic core at orders 3 and 4, closed shell:
/// the number must differ from the gas-phase one. A route that silently
/// dropped the solvent would return a vacuum tensor under a solvated name,
/// which no downstream caller could detect — the failure this asserts away.
#[test]
fn solvated_high_order_values_differ_from_the_gas_phase() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).expect("parameters"));
    let molecule = closed_shell();
    let patterns = vec![vec![[0.0; 3], [1.0, 0.0, 0.0]]];
    let evaluate = |request: Option<SolvationRequest>| -> (f64, f64) {
        let mut scf = GeneratedScfOptions::default();
        scf.solvation = request.map(|mut r| {
            r.grid_size = 110;
            r
        });
        scf.include_derivative_buffers = true;
        let third = analytic_cubic_force_constants_along(
            &calculator,
            &molecule,
            &scf,
            &AnalyticCubicOptions::default(),
            &patterns,
            &[[0, 0, 0]],
        )
        .expect("third derivative")
        .values[0];
        let fourth = analytic_quartic_force_constants_along(
            &calculator,
            &molecule,
            &scf,
            &AnalyticQuarticOptions::default(),
            &patterns,
            &[[0, 0, 0, 0]],
        )
        .expect("fourth derivative")
        .values[0];
        (third, fourth)
    };
    let (gas_third, gas_fourth) = evaluate(None);
    for (label, request) in [
        (
            "ALPB",
            SolvationRequest::from_solvent_name(PARAMETERS, "water").expect("alpb"),
        ),
        (
            "CPCM-X/electrostatic",
            SolvationRequest::cpcm_from_solvent_name(PARAMETERS, "water").expect("cpcm"),
        ),
    ] {
        let (third, fourth) = evaluate(Some(request));
        eprintln!(
            "{label}: d3 {third:+.10e} vs gas {gas_third:+.10e}; d4 {fourth:+.10e} vs gas \
             {gas_fourth:+.10e}"
        );
        assert!(
            (third - gas_third).abs() > 1.0e-8 * gas_third.abs().max(1.0),
            "{label}: the third derivative is the GAS-PHASE one — the solvent was dropped"
        );
        assert!(
            (fourth - gas_fourth).abs() > 1.0e-8 * gas_fourth.abs().max(1.0),
            "{label}: the fourth derivative is the GAS-PHASE one — the solvent was dropped"
        );
    }
}
