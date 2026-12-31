// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The SURFACE contract of the periodic electric-field response family
//! (`dfpt::report`, design §6 + §11c).
//!
//! `tests/phonon_structures_polar.rs` and `tests/phonon_structures.rs` own the
//! PHYSICS of these three observables — the acoustic sum rule on `Z*`, the
//! symmetry and positive definiteness of `ε∞` on wurtzite ZnO, the
//! Berry-vs-`d/dk` cross-check — on fixtures that cost tens of minutes. This
//! file owns what those cannot: that the report-level driver every surface
//! wraps builds its own supercell state, refuses what it cannot do BEFORE
//! paying for an SCF, and hands the caller the diagnostics rather than a bare
//! number.
//!
//! The fixture is H2 in a 3.2 Å cubic box — the same cell
//! `python/tests/conftest.py::hydrogen_cell` uses, so the Rust, Python and ASE
//! surfaces are compared on ONE geometry.
//!
//! # What is asserted here, and what deliberately is not
//!
//! Homonuclear H2 has `Z* = 0` and `P^el = 0` BY SYMMETRY, so this file makes
//! no claim about their MAGNITUDE — that is what the polar fixtures are for.
//! What it claims is structural and is exactly what a surface can break:
//!
//! * `ε∞` comes back symmetric, positive definite and labelled `Analytic`;
//! * `Z*` comes back labelled with its ROUTE (`dfpt`) and with its
//!   provenance, `Analytic` under PBC since the periodic AES F_R ledger item closed (the AES channel
//!   gave it `FiniteDifference` before) — carried, never rewritten;
//! * the Berry report never separates `total` from `quantum` / `sampled` /
//!   `determined`, and a torus too coarse for any string is REFUSED rather
//!   than reported as zero;
//! * an artificially capped response solve reaches the end of the driver as
//!   `converged = false` plus a verbatim `WARNING [cpscf]` line (design §2.2).

use gxtb_rs::dfpt::report::{
    BornChargeSource, berry_polarization_report, born_charges_dfpt_report, dielectric_tensor_report,
};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const BOHR: f64 = 0.52917721067;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// H2 in a 3.2 Å cubic box, in BOHR — `conftest.py::hydrogen_cell`.
fn hydrogen_cell() -> Molecule {
    let atoms = vec![
        Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 0.90 / BOHR],
        },
    ];
    let a = 3.2 / BOHR;
    Molecule::new(atoms, 0)
        .expect("H2")
        .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cell"))
}

fn options() -> GeneratedScfOptions {
    GeneratedScfOptions::default()
}

/// `ε∞` on the cheap fixture: symmetric, positive definite, analytic, and its
/// narration says out loud that it is not `--nac-epsilon`.
#[test]
fn the_dielectric_driver_reports_a_symmetric_positive_definite_analytic_tensor() {
    let report = dielectric_tensor_report(
        &calculator(),
        &hydrogen_cell(),
        &options(),
        [1, 1, 1],
        &ResponseSolverConfig::default(),
    )
    .expect("dielectric report");
    eprintln!(
        "SURFACE eps_inf (H2, 3.2 A box, [1,1,1]) = diag({:.6}, {:.6}, {:.6}), \
         alpha^cell_zz {:.6} bohr^3, V {:.4} bohr^3, |eps - eps^T| {:.3e}, min eig {:.6}, \
         |Omega - Omega^H| {:.3e}, provenance {:?}",
        report.response.epsilon_infinity[0][0],
        report.response.epsilon_infinity[1][1],
        report.response.epsilon_infinity[2][2],
        report.response.polarizability[2][2],
        report.response.volume,
        report.asymmetry,
        report.minimum_eigenvalue,
        report.response.operator_hermiticity,
        report.provenance
    );
    assert!(report.converged, "the field solve did not converge");
    assert_eq!(
        report.provenance,
        Provenance::Analytic,
        "a converged d/dk field response is analytic: no ingredient of eps_inf is an FD row"
    );
    assert!(
        report.warnings.is_empty(),
        "unexpected warnings: {:?}",
        report.warnings
    );
    // The same gate `phonon_structures_polar.rs` applies to ZnO, at the same
    // tolerance: eps is a second energy derivative and is symmetric by
    // construction, so any asymmetry is an assembly fault.
    assert!(
        report.asymmetry <= 1.0e-10,
        "eps_inf is asymmetric by {:.3e}",
        report.asymmetry
    );
    assert!(
        report.minimum_eigenvalue > 0.0,
        "the symmetrized eps_inf is not positive definite (smallest eigenvalue {:.6})",
        report.minimum_eigenvalue
    );
    assert_eq!(report.replication, [1, 1, 1]);
    // The narration is the surface: the CLI prints these lines verbatim and
    // Python/ASE read them as `messages`.
    let text = report.messages.join("\n");
    assert!(
        text.contains("NOT --nac-epsilon"),
        "the dielectric report does not say it is unrelated to the band path's eps_inf \
         INPUT — that confusion is the whole reason this row was NotWired:\n{text}"
    );
    assert!(
        text.contains("eps_inf"),
        "no eps_inf line in the report:\n{text}"
    );
}

/// design §2.2 at the END of the driver: an artificially capped CG comes back
/// FLAGGED, not silently.
///
/// The cap has to matter, and on this fixture that decides the torus: on
/// `[1,1,1]` the occupied–virtual space of H2 is small enough that the field
/// solve reaches residual `0` in ONE application, so `max_iterations = 1`
/// would be a vacuous cap and this gate would pass for the wrong reason. On
/// `[2,1,1]` the uncapped solve needs 7 applications,
/// and the control below asserts exactly that — a future change that makes
/// `[2,1,1]` one-step-solvable fails the control rather than quietly
/// hollowing out the cap.
#[test]
fn a_capped_field_solve_reaches_the_end_of_the_driver_flagged() {
    let torus = [2, 1, 1];
    let converged = dielectric_tensor_report(
        &calculator(),
        &hydrogen_cell(),
        &options(),
        torus,
        &ResponseSolverConfig::default(),
    )
    .expect("uncapped dielectric report");
    assert!(converged.converged, "the control run did not converge");
    assert!(
        converged.response.iterations > 3,
        "the uncapped {torus:?} solve took only {} operator applications (one per axis); \
         a max_iterations = 1 cap cannot then fail, and the gate below would be vacuous",
        converged.response.iterations
    );

    let capped = dielectric_tensor_report(
        &calculator(),
        &hydrogen_cell(),
        &options(),
        torus,
        &ResponseSolverConfig {
            max_iterations: 1,
            ..ResponseSolverConfig::default()
        },
    )
    .expect("a capped solve is RETURNED, not refused (design §2.2)");
    eprintln!(
        "SURFACE capped field solve: converged {}, residual {:.3e}, provenance {:?}, \
         {} warning line(s)",
        capped.converged,
        capped.response.residual,
        capped.provenance,
        capped.warnings.len()
    );
    assert!(!capped.converged, "a capped solve reported converged");
    assert!(
        matches!(capped.provenance, Provenance::Unconverged { .. }),
        "a capped solve kept the provenance {:?}",
        capped.provenance
    );
    assert!(!capped.warnings.is_empty(), "no warning reached the report");
    assert!(
        capped.warnings.iter().any(|line| line.contains("[cpscf]")),
        "the solver's own WARNING [cpscf] line did not pass through verbatim: {:?}",
        capped.warnings
    );
    // The warnings are a SUBSET of the messages, so the CLI prints them too.
    for warning in &capped.warnings {
        assert!(
            capped.messages.contains(warning),
            "warning {warning:?} is not in the printed message log"
        );
    }
    assert!(
        capped
            .response
            .epsilon_infinity
            .iter()
            .all(|row| row.iter().all(|value| value.is_finite())),
        "the returned tensor is not finite; the policy is to RETURN a flagged result"
    );
}

/// The first-principles `Z*` names its route and reports its (analytic) provenance.
#[test]
fn the_born_dfpt_driver_names_its_route_and_reports_an_analytic_provenance() {
    let report = born_charges_dfpt_report(
        &calculator(),
        &hydrogen_cell(),
        &options(),
        [1, 1, 1],
        &ResponseSolverConfig::default(),
    )
    .expect("Born charges report");
    eprintln!(
        "SURFACE Z* (H2, 3.2 A box, [1,1,1]): ASR |sum_kappa Z*| {:.3e} e, grid residue \
         {:.3e}, |Z* - Z*_frozen| {:.3e} e, converged {}, provenance {:?}",
        report.charges.sum_rule_residual,
        report.charges.grid_residue,
        report.response_size,
        report.converged,
        report.provenance
    );
    assert_eq!(report.source, BornChargeSource::Dfpt);
    assert_eq!(report.source.as_str(), "dfpt");
    assert!(report.converged, "a displacement solve did not converge");
    assert_eq!(report.charges.tensors.len(), 2);
    assert_eq!(report.charges.frozen.len(), 2);
    assert_eq!(report.charges.ionic, vec![1.0, 1.0]);
    // The acoustic sum rule, on the surface as well as in the library. The
    // polar fixtures gate it at 1e-5 on ZnO; homonuclear H2 is far tighter,
    // and the SURFACE threshold that produces a WARNING is 1e-3.
    assert!(
        report.charges.sum_rule_residual <= 1.0e-6,
        "the acoustic sum rule is violated by {:.3e} e",
        report.charges.sum_rule_residual
    );
    // Homonuclear H2: Z* = 0 by inversion symmetry. Asserted as an upper
    // bound only — the MAGNITUDE of a real Z* is the polar fixtures' job.
    for tensor in &report.charges.tensors {
        for row in tensor {
            for value in row {
                assert!(
                    value.abs() <= 1.0e-6,
                    "homonuclear H2 carries a Born charge {value:.3e} e; inversion symmetry \
                     forbids it"
                );
            }
        }
    }
    // Ledger the periodic AES F_R closed: the periodic AES F_R columns and the
    // AES field-channel derivative are analytic, so Z* is `Analytic` and the
    // surface narrates no finite difference.
    assert_eq!(
        report.provenance,
        Provenance::Analytic,
        "the d/dk Born route under PBC with AES active is analytic since the periodic AES F_R closed"
    );
    let text = report.messages.join("\n");
    assert!(
        text.contains("NOT Z_model"),
        "the report does not distinguish itself from the MODEL charges --nac consumes:\n{text}"
    );
    assert!(
        !text.contains("FiniteDifference"),
        "an analytic Z* narrates a finite difference:\n{text}"
    );
}

/// The Berry surface never hands out `total` on its own, and says which
/// branch bookkeeping applies.
#[test]
fn the_berry_driver_exposes_the_quantum_the_sampling_and_the_determination() {
    let primitive = hydrogen_cell();
    let torus = [3, 1, 1];
    let report = berry_polarization_report(&calculator(), &primitive, &options(), torus)
        .expect("Berry report");
    let polarization = &report.polarization;
    eprintln!(
        "SURFACE Berry P (H2, 3.2 A box, [3,1,1]): total {:?}, quantum a_1/V {:?}, \
         string_length {:?}, sampled {:?}, determined {:?}, worst link deficit {:.3e}, \
         V {:.4} bohr^3",
        polarization.total,
        polarization.quantum[0],
        polarization.string_length,
        polarization.sampled,
        polarization.determined,
        polarization.worst_link_deficit,
        report.volume
    );
    assert!(report.converged);
    assert_eq!(report.provenance, Provenance::Analytic);
    // The three fields that make `total` readable at all.
    assert_eq!(polarization.sampled, [true, false, false]);
    assert_eq!(polarization.determined, [true, false, false]);
    assert_eq!(polarization.string_length, [3, 0, 0]);
    // The quantum IS a_alpha / V, component by component.
    let vectors = *primitive.cell().expect("cell").vectors();
    for axis in 0..3 {
        for component in 0..3 {
            let expected = vectors[axis][component] / report.volume;
            assert!(
                (polarization.quantum[axis][component] - expected).abs() <= 1.0e-12,
                "quantum[{axis}][{component}] is {:.6e}, not a_{axis}/V = {expected:.6e}",
                polarization.quantum[axis][component]
            );
        }
    }
    // Every unsampled direction and every undetermined component is a
    // WARNING, not a footnote: `total` on this torus is incomplete along y
    // and z, and a caller reading only `total` would not know.
    assert_eq!(
        report.warnings.len(),
        4,
        "expected two 'no string' and two 'not determined' warnings, got {:?}",
        report.warnings
    );
    let text = report.messages.join("\n");
    assert!(
        text.contains("MODULO the polarization quantum"),
        "the report does not say P is multivalued:\n{text}"
    );
    // `difference` is the only physically meaningful operation, and it reduces
    // onto the branch nearest zero: shifting one report by a whole quantum
    // must leave the difference at zero rather than at a quantum.
    let mut shifted = polarization.clone();
    for component in 0..3 {
        shifted.total[component] += polarization.quantum[0][component];
    }
    let delta = polarization.difference(&shifted);
    for component in 0..3 {
        assert!(
            delta[component].abs() <= 1.0e-12,
            "a shift by exactly one quantum survived the branch reduction: {delta:?}"
        );
    }
}

/// A torus too coarse for ANY Wilson-loop string is refused, not reported as
/// zero — and `[1,1,1]`, the default replication on every surface, is that
/// torus.
#[test]
fn a_torus_with_no_berry_string_is_refused() {
    let error = berry_polarization_report(&calculator(), &hydrogen_cell(), &options(), [1, 1, 1])
        .expect_err("a [1,1,1] Berry phase was returned");
    let text = error.to_string();
    eprintln!("SURFACE Berry [1,1,1] refusal: {text}");
    assert!(
        text.contains("three divisions"),
        "the refusal does not explain that a string needs three k points: {text}"
    );
}

/// The drivers refuse a molecule and a slab before any SCF, with the right
/// error KIND in each case.
#[test]
fn the_drivers_refuse_a_molecule_and_a_slab_on_every_route() {
    let calculator = calculator();
    let options = options();
    let config = ResponseSolverConfig::default();
    let molecular = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.4],
            },
        ],
        0,
    )
    .expect("H2");
    for message in [
        dielectric_tensor_report(&calculator, &molecular, &options, [1, 1, 1], &config)
            .expect_err("a molecule was accepted by the dielectric driver")
            .to_string(),
        born_charges_dfpt_report(&calculator, &molecular, &options, [1, 1, 1], &config)
            .expect_err("a molecule was accepted by the Born driver")
            .to_string(),
        berry_polarization_report(&calculator, &molecular, &options, [1, 1, 1])
            .expect_err("a molecule was accepted by the Berry driver")
            .to_string(),
    ] {
        assert!(
            message.contains("needs periodic input"),
            "the molecular refusal does not name the missing cell: {message}"
        );
    }

    let a = 6.0;
    let slab = hydrogen_cell().with_cell(
        Lattice::with_periodicity(
            [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, 4.0 * a]],
            gxtb_rs::periodic::Periodicity::new([true, true, false]).expect("slab mask"),
        )
        .expect("slab lattice"),
    );
    for error in [
        dielectric_tensor_report(&calculator, &slab, &options, [1, 1, 1], &config)
            .expect_err("a slab was accepted by the dielectric driver"),
        born_charges_dfpt_report(&calculator, &slab, &options, [1, 1, 1], &config)
            .expect_err("a slab was accepted by the Born driver"),
        berry_polarization_report(&calculator, &slab, &options, [1, 1, 1])
            .expect_err("a slab was accepted by the Berry driver"),
    ] {
        assert!(
            matches!(error, gxtb_rs::GxtbError::NotImplemented { .. }),
            "a slab must be the crate's typed reduced-periodicity refusal, got {error}"
        );
    }
}
