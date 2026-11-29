// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the ANALYTIC third-order elastic constants (`--toec-route
//! analytic`, `elastic::third_order::analytic_third_order_elastic_constants`
//! on `response::cubic_force::analytic_third_derivatives_along` with
//! `Slot::Strain`) and of the typed refusals around them.
//!
//! The fixture is the one the stress-difference route's own gates use
//! (`src/elastic/third_order.rs::tests::nacl`, the ideal rock-salt Γ cell at
//! `a = 5.6 Å`), so the two routes are compared on the same crystal at the
//! same physics and a disagreement cannot be blamed on the input.
//!
//! # What is gated
//!
//! 1. **Richardson arbitration against the stencil route, PER COMPONENT.**
//!    The analytic value is the `h → 0` limit the stress-difference stencil is
//!    trying to reach, so `|analytic − FD(h)| / |analytic − FD(h/2)|` must be
//!    `4` for a second central difference. A ratio outside `[3.5, 4.5]`
//!    REJECTS that component's comparison — no residual is read off it.
//!    Per component and not over the worst of several: dividing the worst
//!    error at `h` over one component by the worst at `h/2` over ANOTHER
//!    produces a ratio belonging to neither sequence, which is how an earlier
//!    revision of this gate read `3.750` for a pair one of whose members
//!    converges at `4.745`.
//!
//!    MEASURED: `C_112`, the mixed `(ε₁, ε₂)` corner stencil,
//!    arbitrates at `3.750` and the analytic value sits `7.226e-5 Eh/bohr³`
//!    (`1.34e-3` relative) from the extrapolated stencil. `C_211`, the pure
//!    `ε₁` second difference, ratios at `4.745` and is REJECTED. The reason
//!    is the REFERENCE: the stencil's own two orderings of the same constant
//!    differ by `1.394e-3` at `h` and `1.260e-3` at `h/2` — `h`-independent —
//!    while the analytic pair agrees to `5.3e-13` relative. For a rejected
//!    component the gate asserts only that the gap stays inside the stencil's
//!    documented `1e-8/h²` noise floor, so the rejection cannot hide a
//!    disagreement the reference does not explain.
//! 2. **Permutation symmetry MEASURED.** `C⁽³⁾` is a third energy derivative
//!    and therefore symmetric in its three indices, but the `2n+1` assembly
//!    is written in the non-symmetric slot order: the six orderings of a
//!    strict triple are six INDEPENDENT contractions. They are computed and
//!    compared, never scattered from one another.
//! 3. **Provenance.** The strain legs of `response::strain_response` carry no
//!    finite-difference row anywhere (nor, since the periodic AES F_R ledger item closed, does the
//!    Cartesian `F_R`), so a pure-strain analytic tensor
//!    on the DEFAULT physics reports `Provenance::Analytic` and emits no
//!    `WARNING [provenance]` line. That is asserted, not assumed.
//! 4. **The refusals, by name and stage.** The analytic FOURTH order
//!    (analytic fourth-order elastic constants), an open-shell cell (the periodic open-shell response), a molecule, a strain step handed
//!    to the analytic route, and a RELAXED-ION higher-order request
//!    (relaxed-ion higher-order elastic constants, asserted through the binary because the decision lives in
//!    the CLI's cross-flag block).

use gxtb_rs::elastic::third_order::{
    DEFAULT_HIGH_ORDER_STRAIN_STEP, HighOrderElasticRoute, ThirdOrderElasticOptions,
    analytic_fourth_order_elastic_constants, analytic_third_order_components,
    third_order_components, third_order_elastic_report,
};
use gxtb_rs::error::GxtbError;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_1;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// The stress-difference route's own gate fixture, verbatim.
fn nacl() -> Molecule {
    let h = 5.6 * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

fn analytic_options() -> ThirdOrderElasticOptions {
    ThirdOrderElasticOptions {
        route: HighOrderElasticRoute::Analytic,
        ..ThirdOrderElasticOptions::default()
    }
}

fn difference_options(step: f64) -> ThirdOrderElasticOptions {
    ThirdOrderElasticOptions {
        route: HighOrderElasticRoute::StressDifferences { step },
        ..ThirdOrderElasticOptions::default()
    }
}

/// Gate 1 + 3: the analytic `C_112` and `C_211` against the SAME two
/// components from the stencil route at `h` and `h/2`, under Richardson
/// arbitration, with the provenance asserted.
///
/// Cost: 2 analytic assemblies (+6 strain CPHF legs, one SCF) and 2 × 7
/// cached stress SCFs. The pair `(112, 211)` is the stencil route's own
/// always-on spot gate, so the two routes are being held to each other on
/// exactly the constants the older gate already watches.
#[test]
#[ignore = "runtime: 6 strain CPHF legs + 2 order-3 frozen triples + 14 stress SCFs; run explicitly"]
fn analytic_toec_matches_the_stencil_route_under_richardson_arbitration() {
    let calculator = calculator();
    let crystal = nacl();
    let scf = GeneratedScfOptions::default();
    let components = [[0usize, 0, 1], [1, 0, 0]];

    let (analytic, provenance, converged) = analytic_third_order_components(
        &calculator,
        &crystal,
        &scf,
        &analytic_options(),
        &components,
    )
    .expect("analytic C112/C211");
    assert!(converged, "the strain legs did not converge");
    // The strain carriers are analytic in every sector (as the Cartesian F_R
    // is since the periodic AES F_R ledger item closed), so nothing here may be relabelled as a
    // finite difference.
    assert_eq!(
        provenance,
        Provenance::Analytic,
        "a pure-strain analytic tensor on the default physics must be Analytic"
    );

    let h = DEFAULT_HIGH_ORDER_STRAIN_STEP;
    let fd = |step: f64| -> Vec<f64> {
        third_order_components(
            &calculator,
            &crystal,
            &scf,
            &difference_options(step),
            &components,
        )
        .expect("stencil C112/C211")
        .0
    };
    let (d1, d2) = (fd(h), fd(0.5 * h));

    let scale = analytic.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(
        scale > 1.0e-2,
        "vacuous gate: max |C3| = {scale:.3e} Eh/bohr^3 is at the stencil's own noise floor"
    );
    // The stencil route's OWN permutation asymmetry between these two
    // components — they are independently stencilled (a mixed (e1, e2) corner
    // difference of T1 against a pure e1 second difference of T2), so their
    // disagreement is a property of the REFERENCE and is measured here beside
    // the comparison it limits.
    let stencil_permutation_h = (d1[0] - d1[1]).abs();
    let stencil_permutation_h2 = (d2[0] - d2[1]).abs();
    // The stencil's documented noise floor: the ~1e-8 Eh/bohr^3 stress plateau
    // divided by h^2 by a second central difference (the module header of
    // `elastic::third_order` calibrates the default step on exactly this).
    let stencil_floor = |step: f64| 1.0e-8 / (step * step);

    // ARBITRATION IS PER COMPONENT. Taking the worst error at h over one
    // component and the worst at h/2 over another silently divides two
    // different convergence sequences and produces a ratio that belongs to
    // neither — which is how an earlier revision of this gate read 3.750 for a
    // pair one of whose members converges at 4.75.
    let names = ["C112", "C211"];
    let mut arbitrated = 0usize;
    for k in 0..components.len() {
        let e1 = (analytic[k] - d1[k]).abs();
        let e2 = (analytic[k] - d2[k]).abs();
        let richardson = (analytic[k] - (4.0 * d2[k] - d1[k]) / 3.0).abs();
        let ratio = e1 / e2.max(1.0e-300);
        eprintln!(
            "\nanalytic TOEC vs stencil [{}]: analytic {:+.6e}, stencil {:+.6e} (h = {h:.1e}) / \
             {:+.6e} (h/2); error {e1:.3e} / {e2:.3e}, ratio {ratio:.3}; Richardson residual \
             {richardson:.3e} ({:.3e} relative to max |C3| {scale:.6e} Eh/bohr^3)",
            names[k],
            analytic[k],
            d1[k],
            d2[k],
            richardson / scale
        );
        if (3.5..=4.5).contains(&ratio) {
            arbitrated += 1;
            assert!(
                richardson <= 1.0e-2 * scale,
                "[{}] ARBITRATED (ratio {ratio:.3}) and then disagreed: the analytic value vs \
                 the Richardson-extrapolated stencil is {richardson:.3e} > 1e-2 x {scale:.3e} \
                 Eh/bohr^3",
                names[k]
            );
        } else {
            // The protocol's own verdict: outside the window the stencil is
            // not converging to the analytic value at the O(h^2) rate a second
            // central difference must, so the comparison yields NO residual
            // and none is read from it. What IS asserted is that the gap stays
            // inside the reference's own noise floor — otherwise the rejection
            // would be hiding a disagreement too large for the stencil to
            // explain.
            let floor = stencil_floor(0.5 * h);
            eprintln!(
                "analytic TOEC vs stencil [{}]: REJECTED by Richardson arbitration (ratio \
                 {ratio:.3} outside [3.5, 4.5]); no residual is read from this pair. The \
                 stencil's own permutation asymmetry on these two components is \
                 {stencil_permutation_h:.3e} at h and {stencil_permutation_h2:.3e} at h/2 — an \
                 h-INDEPENDENT bias of the reference that no extrapolation removes, against an \
                 analytic pair whose two slot orders agree at machine precision (the \
                 permutation gate measures it). Reference noise floor at h/2: {floor:.3e} \
                 Eh/bohr^3",
                names[k]
            );
            assert!(
                richardson <= floor,
                "[{}] the comparison was REJECTED by arbitration, and the gap {richardson:.3e} \
                 is larger than the stencil's own noise floor {floor:.3e} Eh/bohr^3 — so the \
                 rejection does not explain it",
                names[k]
            );
        }
    }
    assert!(
        arbitrated > 0,
        "no component arbitrated: both Richardson ratios fell outside [3.5, 4.5], so this gate \
         compared nothing. Re-calibrate the step pair rather than reading a residual"
    );
}

/// Gate 2: the permutation symmetry of the analytic tensor, MEASURED.
///
/// Six orderings of the strict triple `(1, 2, 3)` (Voigt `xx, yy, zz`) plus
/// the two orderings of `(1, 1, 2)`: eight INDEPENDENT `2n+1` assemblies of
/// two constants. `C⁽³⁾` is a third derivative of one energy, so the spread
/// inside each group is an assembly residual and nothing else.
#[test]
#[ignore = "runtime: 6 strain CPHF legs + 8 order-3 frozen triples; run explicitly"]
fn analytic_toec_permutation_symmetry_is_measured_not_imposed() {
    let calculator = calculator();
    let crystal = nacl();
    let scf = GeneratedScfOptions::default();
    let components = [
        [0usize, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
    ];
    let (values, provenance, converged) = analytic_third_order_components(
        &calculator,
        &crystal,
        &scf,
        &analytic_options(),
        &components,
    )
    .expect("analytic permutation set");
    assert!(converged);
    assert_eq!(provenance, Provenance::Analytic);
    let spread = |slice: &[f64]| -> f64 {
        let mut worst = 0.0_f64;
        for a in slice {
            for b in slice {
                worst = worst.max((a - b).abs());
            }
        }
        worst
    };
    let c123 = spread(&values[0..6]);
    let c112 = spread(&values[6..8]);
    let scale = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    eprintln!(
        "analytic TOEC permutation: C123 six orderings {:?} (spread {c123:.3e}), C112/C211 \
         {:?} (spread {c112:.3e}); max |C3| {scale:.6e} Eh/bohr^3",
        &values[0..6],
        &values[6..8]
    );
    assert!(
        scale > 1.0e-3,
        "vacuous permutation gate: max |C3| = {scale:.3e}"
    );
    // The bar is the one `response::cubic_force` holds its own tensor to
    // (PERMUTATION_TOLERANCE, relative), loosened by three orders because a
    // strain leg carries the whole lattice sum where a nuclear one carries
    // one atom: the point of the number is that it is MEASURED.
    let bound = 1.0e-6 * scale;
    assert!(
        c123 <= bound && c112 <= bound,
        "the 2n+1 strain assembly is not symmetric under its slot order: C123 spread \
         {c123:.3e}, C112/C211 spread {c112:.3e}, bound {bound:.3e} Eh/bohr^3"
    );
}

/// Gate 4a: the FULL analytic fourth-order tensor is a COMPUTATION since
/// (the user made the analytic `C(4)` a v0.4.0 requirement); the
/// heavy gate in `tests/analytic_foec.rs` runs it against the stencil route
/// and measures its cost for design §12 (the heavy-gate backlog) entry 6. What still refuses here,
/// before any SCF, is a MOLECULE: strain needs a cell, and the refusal says so
/// as a statement about the input rather than a stage.
///
/// **What moved.** This gate used to pin a COST refusal (four named strings,
/// the heavy-gate backlog), and before that a MISSING-OBJECT refusal; both are gone
/// because the objects exist and the cost is now measured rather than
/// declined.
#[test]
fn the_analytic_fourth_order_refuses_a_molecule_before_any_scf() {
    let atoms = vec![
        Atom {
            atomic_number: 11,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 17,
            position: [0.0, 0.0, 4.5],
        },
    ];
    let molecule = Molecule::new(atoms, 0).expect("NaCl molecule");
    let error = analytic_fourth_order_elastic_constants(
        &calculator(),
        &molecule,
        &GeneratedScfOptions::default(),
        &analytic_options(),
    )
    .expect_err("strain needs a cell");
    match error {
        GxtbError::InvalidInput(message) => assert!(
            message.contains("periodic input (a cell)"),
            "the refusal must name the cell: {message}"
        ),
        other => panic!("expected InvalidInput for a molecule, got {other:?}"),
    }
}
/// Gate 4a': a MIXED strain quadruple — a strain leg beside a nuclear or field
/// leg — is still refused at analytic fourth-order elastic constants, before any SCF, and names the
/// AMPLITUDE REGISTRY as the reason rather than a missing Jet.
///
/// This is the half of the old gate 4a that is still true, kept as its own
/// gate rather than deleted: the mixed pair's frozen objects would have to
/// cross `Slot::Strain` (a CONV-VOIGT amplitude) and
/// `PerturbationId::Strain { a, b }` (the raw tensor component), which differ
/// by a factor of two on every shear.
#[test]
fn a_mixed_strain_quadruple_is_still_refused_at_rf_s4() {
    use gxtb_rs::response::quartic_force::{
        AnalyticQuarticOptions, Slot, analytic_fourth_derivatives_along,
    };
    let pattern = vec![vec![[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]];
    let error = analytic_fourth_derivatives_along(
        &calculator(),
        &nacl(),
        &GeneratedScfOptions::default(),
        &AnalyticQuarticOptions::default(),
        &pattern,
        &[[
            Slot::Strain(0),
            Slot::Strain(0),
            Slot::Strain(0),
            Slot::Pattern(0),
        ]],
    )
    .expect_err("a mixed strain quadruple has no frozen pair");
    match error {
        GxtbError::NotImplemented { feature, stage } => {
            assert!(
                stage.starts_with("analytic fourth-order elastic constants"),
                "the mixed refusal must keep its stage, got {stage:?}"
            );
            for needle in ["MIXED strain slot", "CONV-VOIGT", "C_44"] {
                assert!(
                    feature.contains(needle),
                    "the mixed refusal must name {needle:?}; got {feature}"
                );
            }
        }
        other => panic!("expected a typed NotImplemented, got {other:?}"),
    }
}

/// Gate 4b: `--foec-route analytic` through the REPORT — the entry point a
/// caller actually meets — never falls back to the difference route. Since
/// the analytic full tensor COMPUTES (its cost is the `#[ignore]`d
/// gate of `tests/analytic_foec.rs`, design §12 (the heavy-gate backlog) entry 6), so the
/// no-fallback statement is made where the analytic route refuses: an
/// open-shell cell gets the analytic route's own periodic open-shell response refusal back from
/// the report, not a stencil number.
#[test]
fn the_foec_report_on_the_analytic_route_refuses_rather_than_falling_back() {
    let h = 5.6 * ANGSTROM / 2.0;
    let doublet = Molecule::with_charge_and_multiplicity(
        vec![Atom {
            atomic_number: 11,
            position: [0.0, 0.0, 0.0],
        }],
        0,
        2,
    )
    .expect("Na doublet")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));
    let error = gxtb_rs::elastic::third_order::fourth_order_elastic_report(
        &calculator(),
        &doublet,
        &GeneratedScfOptions::default(),
        &analytic_options(),
    )
    .expect_err("--foec-route analytic on an open-shell cell must refuse, not fall back");
    assert!(
        matches!(&error, GxtbError::NotImplemented { stage, .. } if stage.starts_with("periodic open-shell response")),
        "expected the analytic route's periodic open-shell response refusal through the report, got {error:?}"
    );
}

/// Gate 4c: a STRAIN slot needs a cell, and says so.
#[test]
fn the_analytic_route_refuses_a_molecule() {
    let water = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.81, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [-0.45, 1.75, 0.0],
            },
        ],
        0,
    )
    .expect("water");
    let error = third_order_elastic_report(
        &calculator(),
        &water,
        &GeneratedScfOptions::default(),
        &analytic_options(),
    )
    .expect_err("a molecule has no cell to strain");
    assert!(
        matches!(&error, GxtbError::InvalidInput(message) if message.contains("periodic input")),
        "expected the no-cell refusal, got {error:?}"
    );
}

/// Gate 4d: an OPEN-SHELL cell is refused by name before any SCF — the same
/// stage (the periodic open-shell response) the production `--elastic` analytic route names, because it
/// is the same missing object (the unrestricted strain response).
#[test]
fn the_analytic_route_refuses_an_open_shell_cell_by_stage() {
    let h = 5.6 * ANGSTROM / 2.0;
    let doublet = Molecule::with_charge_and_multiplicity(
        vec![Atom {
            atomic_number: 11,
            position: [0.0, 0.0, 0.0],
        }],
        0,
        2,
    )
    .expect("Na doublet")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));
    let error = third_order_elastic_report(
        &calculator(),
        &doublet,
        &GeneratedScfOptions::default(),
        &analytic_options(),
    )
    .expect_err("an open-shell cell has no strain response");
    match error {
        GxtbError::NotImplemented { stage, .. } => assert!(
            stage.starts_with("periodic open-shell response"),
            "the open-shell strain refusal must name periodic open-shell response, got {stage:?}"
        ),
        other => panic!("expected a typed NotImplemented, got {other:?}"),
    }
}

/// Gate 4f: RELAXED ION is out of scope at third and fourth order, and the
/// CLI says so instead of quietly handing back the clamped-ion tensor.
///
/// This one is asserted through the BINARY because the decision lives in the
/// cross-flag block: `--elastic-relax-ions` is a flag of `--elastic`, and the
/// question is what happens when it is passed with `--toec`/`--foec` and
/// nothing that owns it. The refusal fires before any higher-order run, so
/// the test costs one small SCF at most.
#[test]
fn the_cli_refuses_a_relaxed_ion_higher_order_tensor_by_stage() {
    use std::process::Command;
    let work = std::env::temp_dir().join(format!("gxtb-toec-relax-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).expect("create the working directory");
    let fixture = work.join("h2box.xyz");
    std::fs::write(
        &fixture,
        "2\nLattice=\"7.0 0.0 0.0 0.0 7.1 0.0 0.0 0.0 7.2\" pbc=\"T T T\"\n\
         H 0.00 0.00 0.00\nH 0.00 0.00 0.74\n",
    )
    .expect("write the fixture");
    let output = Command::new(env!("CARGO_BIN_EXE_gxtb-rs"))
        .args(["--toec", "--elastic-relax-ions", "h2box.xyz"])
        .current_dir(&work)
        .env(
            "GXTB_PARAMS",
            concat!(env!("CARGO_MANIFEST_DIR"), "/data/parameters"),
        )
        .output()
        .expect("run the CLI");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !output.status.success(),
        "--toec --elastic-relax-ions must refuse, not silently return the clamped-ion \
         tensor:\n{text}"
    );
    assert!(
        text.contains("RELAXED-ION third- or fourth-order elastic tensor")
            && text.contains("relaxed-ion higher-order elastic constants"),
        "the refusal must name what is missing and its stage:\n{text}"
    );
    let _ = std::fs::remove_dir_all(&work);
}

/// Gate 4e: an options struct whose route is ANALYTIC cannot reach the
/// stencil, and the stencil cannot be asked for a step that is not there.
/// This is the library half of the `--toec-step` CLI refusal.
#[test]
fn the_stencil_refuses_an_analytic_options_struct() {
    let error = third_order_components(
        &calculator(),
        &nacl(),
        &GeneratedScfOptions::default(),
        &analytic_options(),
        &[[0, 0, 1]],
    )
    .expect_err("the stencil needs a step, the analytic route has none");
    assert!(
        matches!(&error, GxtbError::InvalidInput(message) if message.contains("ANALYTIC")),
        "expected the route/step mismatch refusal, got {error:?}"
    );
}
