// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `--elastic-moduli` must take the SAME elastic route `--elastic` and
//! `--christoffel` take, and must NAME it.
//!
//! History. [`gxtb_rs::elastic::moduli::elastic_moduli_report`]
//! called [`gxtb_rs::elastic::elastic_constants`] unconditionally — the
//! finite-difference stress cross gate `B_IJ = ∂σ_I/∂ε_J`, 12 stress SCFs —
//! while `--elastic` had been on the analytic `2n+1` energy second derivative
//! `C_IJ = (1/V) ∂²E/∂ε_I∂ε_J` since design §7 (strain response). Three consequences, all
//! measured on the Γ-only 2-atom NaCl cell at `a = 5.6 Å` (base stress
//! `−25.5 GPa`, i.e. a cell that is nowhere near relaxed):
//!
//! 1. A single `--elastic --elastic-moduli` run printed the ANALYTIC tensor
//!    (`C11 58.463`, `C12 99.404`, `C44 +1.198` GPa) and then, four lines
//!    later, a Born stability verdict taken from the FINITE-DIFFERENCE tensor
//!    (`B11 58.534`, `B12 124.851`, `B44 −11.542` GPa) with nothing on either
//!    surface saying they were two different objects.
//! 2. The finite-difference tensor reports a SHEAR INSTABILITY the energy
//!    Hessian does not have (`B44 = −11.542` GPa against `C44 = +1.198` GPa);
//!    the Born criteria are the positive definiteness of the energy Hessian.
//! 3. design §12 (the heavy-gate backlog) entry 3 quotes the finite-difference eigenvalues
//!    (`−66.317 −66.317 −11.542 ×3 +308.235` GPa) as "the symmetrized Voigt
//!    tensor of rock-salt NaCl", i.e. the misquote reached the normative
//!    record. The analytic route gives `−40.941 ×2`, `+1.198 ×3`, `+257.271`.
//!
//! That `B ≠ C` away from a stress-free reference is not new: it is the
//! closed form `B_IJ = C_IJ + [σ·ε^J]_I − σ_I·tr ε^J` already gated by
//! `tests/elastic.rs::the_fd_route_is_the_analytic_tensor_plus_the_closed_form_stress_terms`.
//! What was missing was the ROUTING and the label, which is what this file
//! gates.

use gxtb_rs::elastic::moduli::elastic_moduli_report;
use gxtb_rs::elastic::{
    EH_PER_BOHR3_TO_GPA, ElasticOptions, analytic_elastic_constants, elastic_constants,
};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_2;

fn calculator() -> GxtbCalculator {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    GxtbCalculator::new(store)
}

/// The helium crystal of the `--elastic` CLI golden and the Python
/// `helium_cell` fixture: one atom in an orthorhombic 3.0 × 3.1 × 3.2 Å cell.
/// Far from its equilibrium volume, so it carries a large DIAGONAL stress and
/// the two routes are resolvably different on it — which is exactly what
/// makes it a fixture for this gate rather than a cell that cannot tell them
/// apart.
fn helium_cell() -> Molecule {
    Molecule::new(
        vec![Atom {
            atomic_number: 2,
            position: [0.0, 0.0, 0.0],
        }],
        0,
    )
    .expect("He")
    .with_cell(
        Lattice::new([
            [3.0 * ANGSTROM, 0.0, 0.0],
            [0.0, 3.1 * ANGSTROM, 0.0],
            [0.0, 0.0, 3.2 * ANGSTROM],
        ])
        .expect("orthorhombic cell"),
    )
}

#[test]
fn the_elastic_moduli_report_takes_the_analytic_route_and_names_it() {
    let calculator = calculator();
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    let crystal = helium_cell();

    let analytic_reference =
        analytic_elastic_constants(&calculator, &crystal, &options, &ElasticOptions::default())
            .expect("analytic reference tensor");
    let fd_reference =
        elastic_constants(&calculator, &crystal, &options, &ElasticOptions::default())
            .expect("finite-difference reference tensor");

    let default_report =
        elastic_moduli_report(&calculator, &crystal, &options, &ElasticOptions::default())
            .expect("default moduli report");
    let fd_report = elastic_moduli_report(
        &calculator,
        &crystal,
        &options,
        &ElasticOptions {
            finite_difference: true,
            ..ElasticOptions::default()
        },
    )
    .expect("finite-difference moduli report");

    assert!(
        default_report.route.contains("analytic 2n+1"),
        "the default route is not named as the analytic one: {:?}",
        default_report.route
    );
    assert!(
        fd_report.route.contains("central differences"),
        "the finite-difference route is not named: {:?}",
        fd_report.route
    );
    assert!(
        default_report
            .messages
            .iter()
            .any(|line| line.contains("source:") && line.contains("analytic 2n+1")),
        "the printed report does not carry the route: {:?}",
        default_report.messages
    );

    // Bit equality, not a tolerance: the report must be running the SAME
    // assembly, not a second one that happens to agree.
    for i in 0..6 {
        for j in 0..6 {
            assert_eq!(
                default_report.constants.voigt[i][j].to_bits(),
                analytic_reference.constants.voigt[i][j].to_bits(),
                "the default moduli tensor is not the analytic tensor at ({i},{j})"
            );
            assert_eq!(
                fd_report.constants.voigt[i][j].to_bits(),
                fd_reference.voigt[i][j].to_bits(),
                "the finite-difference moduli tensor is not the cross-gate tensor at ({i},{j})"
            );
        }
    }
    // The analytic route has no strain step, and the header must not invent
    // one.
    assert_eq!(default_report.constants.strain_step, 0.0);
    assert!(
        !default_report
            .messages
            .iter()
            .any(|line| line.contains("Derived elastic properties") && line.contains("strain step")),
        "the analytic report printed a strain step it does not have: {:?}",
        default_report.messages
    );

    // Non-vacuity: on this deliberately stressed cell the routes must give
    // resolvably different stability spectra, or every assertion above could
    // pass on a fixture that cannot separate them.
    let mut worst = 0.0_f64;
    for index in 0..6 {
        worst = worst.max(
            (default_report.derived.stability_eigenvalues[index]
                - fd_report.derived.stability_eigenvalues[index])
                .abs(),
        );
    }
    let scale = default_report
        .derived
        .stability_eigenvalues
        .iter()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    eprintln!(
        "moduli route separation (He cell): max |lambda_analytic - lambda_FD| = {worst:.3e} \
         Eh/bohr^3 ({:.4} GPa) on a scale of {scale:.3e} ({:.4} GPa)",
        worst * EH_PER_BOHR3_TO_GPA,
        scale * EH_PER_BOHR3_TO_GPA
    );
    assert!(
        worst >= 1.0e-3 * scale.max(1.0e-12),
        "the two routes are indistinguishable on this fixture ({worst:.3e} against a scale of \
         {scale:.3e}); it no longer gates the routing"
    );

    // And the base-stress warning is emitted: a Born verdict at a cell this
    // far from equilibrium is not a material property, and the report has to
    // say so where the verdict is printed.
    let base_stress_max = default_report
        .constants
        .base_stress
        .iter()
        .flatten()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    assert!(
        default_report
            .warnings
            .iter()
            .any(|line| line.contains("base stress")),
        "a cell at {base_stress_max:.3e} Eh/bohr^3 of base stress produced no base-stress \
         warning: {:?}",
        default_report.warnings
    );
}
