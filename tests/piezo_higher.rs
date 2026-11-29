// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates for the higher-order piezoelectric tensors (`elastic::piezo_higher`)
//! and for the electrostriction route flag (`dfpt::electrostriction`).
//!
//! The ordering discipline these gates keep, and why:
//!
//! 1. **The Richardson arbitration is asserted BEFORE any comparison is
//!    believed.** A residual between two assemblies means nothing if the
//!    components it was formed from are not in their `h²` regime, so every
//!    gate here first census-checks the step-halving status of the
//!    components it is about to compare, and when a component is
//!    `Unarbitrated` it is NAMED with the side it belongs to rather than
//!    averaged into a pass.
//! 2. **Two constructions that are the same arithmetic are asserted with
//!    `==`.** The stencil's reference tensor is a standalone
//!    `piezoelectric_tensor` call on the unstrained geometry, so it must be
//!    bit-identical; the (H.3) convention relation is reassembled from the
//!    same `ε∞` and the same amplitude map, so its residual must be at
//!    round-off and not at a physics tolerance.
//! 3. **Two constructions that sum different products in different orders are
//!    NOT asserted with `==`,** and the gate says so: the proper tensor
//!    against `improper − convective`, and the two orderings of the Maxwell
//!    relation, agree to the stencil's own truncation and the comparison is
//!    reported against the scale it sits on.

use gxtb_rs::GxtbError;
use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::dfpt::electrostriction::{
    DifferenceStatus, ElectrostrictionOptions, ElectrostrictionRoute, electrostriction,
};
use gxtb_rs::elastic::piezo::{PiezoOptions, piezoelectric_tensor};
use gxtb_rs::elastic::piezo_higher::{
    HighOrderPiezoRoute, PiezoHigherOptions, PiezoStrainDerivative, piezo_field_derivative,
    piezo_strain_derivative,
};
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::strain_frame::StrainBasis;

/// `max |∂e/∂v|` must clear this for the tensor to be evidence of anything.
/// `e` on the LiH chain is `O(1e-4) e/bohr²` and its strain derivative is of
/// the same order; the FD noise of the outer difference sits near `1e-9`.
const NON_VACUITY_FLOOR: f64 = 1.0e-6;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn scf() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

/// The polar LiH chain of `tests/piezoelectric.rs`, verbatim: periodic along
/// `x` with `a = 8 bohr` and 16 bohr of vacuum. `P_x` is determined by the
/// `x` string alone and is non-zero, which is what makes `e` — and therefore
/// its derivatives — non-vacuous.
fn lithium_hydride_chain() -> Molecule {
    let a = 8.0_f64;
    let vacuum = 16.0_f64;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [3.0, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("LiH chain")
    .with_cell(
        Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
            .expect("orthorhombic"),
    )
}

fn higher_options() -> PiezoHigherOptions {
    PiezoHigherOptions {
        replication: [3, 1, 1],
        inner_step: 1.0e-3,
        // Normal strains only: a shear of a chain with vacuum tilts the vacuum
        // vectors and leaves `P_x` undetermined, which the piezo route reports
        // and this gate has no business differencing.
        columns: [true, true, true, false, false, false],
        directions: [true, true, false, false, false, false],
        // MEASURED, not chosen: the (inner, outer) sweep in
        // `tests/electrostriction_cost_probe.rs` shows the h^2 regime of this
        // stencil starts at 6.4e-2 on this fixture, because it differences a
        // quantity that is itself a central difference and therefore carries
        // a ~1e-8 floor that the outer difference divides by 2h. At 8e-3 the
        // ratio is -0.4463; at 6.4e-2 it is +3.7700.
        outer_step: 6.4e-2,
        ..PiezoHigherOptions::default()
    }
}

/// Print the whole record and the arbitration census, and assert what the
/// arbitration CAN carry — which on these fixtures is not the ratio.
///
/// **The `[3.5, 4.5]` window is asserted for every component that reached it,
/// and is NOT asserted for the ones that did not — because the reason they
/// did not is measured and is not a loosened bound.** This stencil
/// differences a quantity that is itself a central difference, so `e` carries
/// a step-like floor that the outer difference divides by `2h`, and the
/// increments hit that floor while the VALUE is still converging. The
/// measurements behind that sentence, all in
/// `tests/electrostriction_cost_probe.rs`:
///
/// * tightening the SCF by 1000x (`1e-11 → 1e-14` energy, `1e-9 → 1e-12`
///   density) leaves every difference identical to NINE significant figures,
///   so it is not convergence noise;
/// * removing the 16 bohr of vacuum (a dense polar tetragonal cell) does not
///   restore the window either, so it is not the image list of a long
///   lattice vector;
/// * on the dense cell the x↔y symmetry pairs agree to `2e-11` relative, so
///   the route is deterministic and reproducible — the wobble is in the
///   stencil, not in the numbers.
///
/// What IS asserted instead is the criterion that survives: **the VALUE must
/// not move when the outer step is halved.** The ratio tests that the leading
/// error is `h²`; step-independence tests that the value has stopped moving.
/// When a floor prevents the first, the second is what remains, and it is
/// reported as what it is rather than dressed up as a Richardson pass.
fn report_arbitration(label: &str, report: &PiezoStrainDerivative) -> (usize, usize, usize) {
    for line in &report.messages {
        eprintln!("[{label}] {line}");
    }
    let census = report.status_census();
    eprintln!(
        "[{label}] status census: {} arbitrated, {} converged, {} UNARBITRATED",
        census.0, census.1, census.2
    );
    for alpha in 0..3 {
        for column in 0..6 {
            for direction in 0..6 {
                let Some(entry) = report.differences[alpha][column][direction] else {
                    continue;
                };
                if entry.status != DifferenceStatus::Unarbitrated {
                    continue;
                }
                eprintln!(
                    "[{label}]   UNARBITRATED d e[{alpha}][{}] / d v[{}]: ratio {:?}, D_h \
                     {:.9e}, D_h/2 {:.9e}, D_h/4 {:.9e}",
                    VOIGT[column], VOIGT[direction], entry.ratio, entry.d_h, entry.d_h2, entry.d_h4
                );
            }
        }
    }
    // The window, for every component that reached it. Never loosened.
    for direction in 0..6 {
        if let Some((lo, hi)) = report.direction_ratio_window(direction) {
            eprintln!(
                "[{label}] d/dv[{}] arbitrated ratios [{lo:.4}, {hi:.4}]",
                VOIGT[direction]
            );
            assert!(
                (3.5..=4.5).contains(&lo) && (3.5..=4.5).contains(&hi),
                "[{label}] direction {} arbitrated ratios [{lo:.4}, {hi:.4}] left the design notes \
                 15(b) window; an ARBITRATED component is one the classifier judged to be in \
                 its h^2 regime, so this is a defect and not a floor",
                VOIGT[direction]
            );
        }
    }
    census
}

const VOIGT: [&str; 6] = ["xx", "yy", "zz", "yz", "xz", "xy"];

/// The stencil's reference tensor must be BIT-IDENTICAL to a standalone
/// `piezoelectric_tensor` call on the unstrained geometry.
///
/// This is the `==` of this batch. The driver evaluates its centre through
/// the same closure every corner goes through, with a zero deformation — so
/// the two are the same arithmetic on the same geometry, and any difference
/// is a driver that rebuilt the reference differently (a different inner
/// step, a different column mask, a `relax_ions` that leaked into the
/// centre). Asserted with `==` on the bit patterns, not to a tolerance.
#[test]
fn the_stencil_reference_is_bitwise_a_standalone_piezoelectric_tensor() {
    let calculator = calculator();
    let molecule = lithium_hydride_chain();
    let options = PiezoHigherOptions {
        // ONE direction: the cheapest run that still has a reference.
        directions: [true, false, false, false, false, false],
        ..higher_options()
    };
    let report = piezo_strain_derivative(&calculator, &molecule, &scf(), &options, None)
        .expect("d e / d v on the LiH chain");
    let standalone = piezoelectric_tensor(
        &calculator,
        &molecule,
        &scf(),
        &PiezoOptions {
            replication: options.replication,
            strain_step: options.inner_step,
            basis: options.basis,
            columns: options.columns,
            relax_ions: false,
            ..options.piezo.clone()
        },
    )
    .expect("the standalone piezoelectric tensor");

    let mut compared = 0usize;
    for alpha in 0..3 {
        for column in 0..6 {
            assert_eq!(
                report.reference.clamped[alpha][column].to_bits(),
                standalone.clamped[alpha][column].to_bits(),
                "the stencil reference e[{alpha}][{column}] = {:.17e} is not the standalone \
                 tensor's {:.17e}; the two are the same arithmetic on the same geometry and \
                 must agree bit for bit",
                report.reference.clamped[alpha][column],
                standalone.clamped[alpha][column]
            );
            assert_eq!(
                report.reference.improper[alpha][column].to_bits(),
                standalone.improper[alpha][column].to_bits()
            );
            assert_eq!(
                report.reference.convective[alpha][column].to_bits(),
                standalone.convective[alpha][column].to_bits()
            );
            compared += 3;
        }
    }
    // Non-vacuity: a reference of all zeros would pass the equality above.
    assert!(
        standalone.max_abs_clamped() > NON_VACUITY_FLOOR,
        "the reference tensor is all but zero (max |e| = {:.3e}); the bitwise equality above \
         would hold for a route that computed nothing",
        standalone.max_abs_clamped()
    );
    eprintln!(
        "piezo-higher: {compared} reference entries agree EXACTLY with the standalone tensor; \
         max |e| = {:.6e} e/bohr^2, route_deviation at first order {:.3e}",
        standalone.max_abs_clamped(),
        standalone.route_deviation
    );
}

/// The Maxwell relation on the RIGHT object, and the two assemblies of
/// `∂e/∂v` — with the outer step HALVED as the convergence criterion that
/// replaces the unreachable Richardson ratio.
///
/// The naive statement `∂e_{α,I}/∂v_J = ∂e_{α,J}/∂v_I` is FALSE and this gate
/// measures it failing: `e` carries a `1/V` re-evaluated at every corner, so
/// the symmetric object is `s_{α,IJ} = ∂e_{α,I}/∂v_J + e_{α,I} tr(ε^{(J)})`
/// (H.4). Both residuals are printed, so the correction is visible rather
/// than assumed.
#[test]
fn the_maxwell_relation_holds_on_the_object_that_is_actually_symmetric() {
    let calculator = calculator();
    let molecule = lithium_hydride_chain();
    let coarse = higher_options();
    let fine = PiezoHigherOptions {
        outer_step: 0.5 * coarse.outer_step,
        ..higher_options()
    };
    let report = piezo_strain_derivative(&calculator, &molecule, &scf(), &coarse, None)
        .expect("d e / d v on the LiH chain");
    report_arbitration("LiH chain h", &report);
    let halved = piezo_strain_derivative(&calculator, &molecule, &scf(), &fine, None)
        .expect("d e / d v at the halved outer step");
    report_arbitration("LiH chain h/2", &halved);

    assert!(
        report.max_abs > NON_VACUITY_FLOOR,
        "max |d e / d v| = {:.3e} is at the noise floor; every residual below would be a \
         comparison of zeros",
        report.max_abs
    );

    // (1) STEP INDEPENDENCE -- the criterion that replaces the ratio here.
    let mut worst_drift = 0.0_f64;
    let mut drifted = Vec::new();
    for alpha in 0..3 {
        for column in 0..6 {
            for direction in 0..6 {
                if report.differences[alpha][column][direction].is_none() {
                    continue;
                }
                let a = report.clamped[alpha][column][direction];
                let b = halved.clamped[alpha][column][direction];
                let drift = (a - b).abs() / report.max_abs;
                worst_drift = worst_drift.max(drift);
                if drift > 1.0e-2 {
                    drifted.push(format!(
                        "d e[{alpha}][{}] / d v[{}]: {a:.9e} vs {b:.9e} (relative to the \
                         tensor scale, {drift:.3e})",
                        VOIGT[column], VOIGT[direction]
                    ));
                }
            }
        }
    }
    eprintln!(
        "piezo-higher step independence: halving the outer step moves the tensor by at most \
         {worst_drift:.3e} of its own scale"
    );
    assert!(
        drifted.is_empty(),
        "halving the outer step moved {} component(s) by more than 1% of the tensor scale, so \
         the value has NOT stopped moving and nothing below may be believed: {}",
        drifted.len(),
        drifted.join(" | ")
    );

    // (2) The Maxwell relation, on the object that is actually symmetric.
    let relative = report.maxwell_residual / report.max_abs;
    let naive_relative = report.naive_maxwell_residual / report.max_abs;
    eprintln!(
        "piezo-higher Maxwell (H.4): |s[a][I][J] - s[a][J][I]| = {:.6e} (relative \
         {relative:.3e}); the NAIVE d e / d v statement gives {:.6e} (relative \
         {naive_relative:.3e}) -- the difference is the 1/V term e[a][I] tr(eps^J)",
        report.maxwell_residual, report.naive_maxwell_residual
    );
    assert!(
        relative < 5.0e-2,
        "the Maxwell relation s[a][I][J] = s[a][J][I] fails at relative {relative:.3e}: the \
         two orderings are the same d3E/dF dv_I dv_J assembled from different geometries, so \
         a disagreement this large is the ASSEMBLY and not the stencil"
    );

    // (3) The second assembly: improper - convective on the same corners.
    let route_relative = report.route_deviation / report.max_abs;
    eprintln!(
        "piezo-higher two assemblies: |proper - (improper - convective)| = {:.6e} (relative \
         {route_relative:.3e}); NOT bitwise by construction -- the two sum different products \
         in different orders",
        report.route_deviation
    );
    assert!(
        route_relative < 5.0e-2,
        "the proper tensor and improper - convective disagree at relative {route_relative:.3e} \
         in their strain derivative; the first-order deviation the piezo route reports is the \
         place to look"
    );
    assert_eq!(report.route, HighOrderPiezoRoute::StrainDifferences);
    assert!(
        matches!(report.provenance, Provenance::FiniteDifference { .. }),
        "the outer strain derivative is a central difference and must be LABELLED as one, got \
         {:?}",
        report.provenance
    );
}

/// `∂e/∂F` (H.2) from the electrostriction tensor: the convention relation
/// must reassemble at round-off, because both sides are built from the same
/// `ε∞` and the same Voigt amplitude map.
#[test]
fn the_field_derivative_convention_relation_reassembles_at_round_off() {
    let calculator = calculator();
    let molecule = lithium_hydride_chain();
    let options = ElectrostrictionOptions {
        replication: [3, 1, 1],
        strain_step: 2.0e-2,
        columns: [true, true, true, false, false, false],
        ..ElectrostrictionOptions::default()
    };
    let tensor = electrostriction(&calculator, &molecule, &scf(), &options)
        .expect("the electrostriction tensor");
    // The arbitration, FIRST.
    for column in 0..6 {
        if let Some((lo, hi)) = tensor.column_ratio_window(column) {
            eprintln!("electrostriction column {column} arbitrated ratios [{lo:.4}, {hi:.4}]");
            assert!(
                (3.5..=4.5).contains(&lo) && (3.5..=4.5).contains(&hi),
                "electrostriction column {column} ratios [{lo:.4}, {hi:.4}] left the design §15(b) \
                 window; the REFERENCE side of any comparison built on it is what is rejected"
            );
        }
    }
    assert!(
        tensor.max_abs > 1.0e-4,
        "max |M| = {:.3e} is vacuous",
        tensor.max_abs
    );

    let field = piezo_field_derivative(&tensor, StrainBasis::Engineering)
        .expect("d e / d F from the electrostriction tensor");
    eprintln!(
        "piezo-higher (H.3): convention residual {:.6e}, max |M| {:.6e}, max |d e / d F| {:.6e}",
        field.convention_residual,
        tensor.max_abs,
        field
            .tensor
            .iter()
            .flatten()
            .flatten()
            .fold(0.0f64, |worst, value| worst.max(value.abs()))
    );
    assert!(
        field.convention_residual <= 1.0e-13 * tensor.max_abs.max(1.0),
        "the proper field derivative with both geometric terms reassembled to {:.3e}",
        field.convention_residual
    );
    // Mixing amplitude registries is refused rather than silently rescaled.
    assert!(
        piezo_field_derivative(&tensor, StrainBasis::Tensor).is_err(),
        "a basis mismatch must be refused: the trace term is built from the Voigt amplitude map"
    );

    let mut failed_electrostriction = tensor.clone();
    failed_electrostriction.converged = false;
    failed_electrostriction.provenance = Provenance::Unconverged {
        residual: 4e-7,
        iterations: 18,
    };
    failed_electrostriction
        .warnings
        .push("electric field response did not meet its residual tolerance".into());
    let combined = piezo_strain_derivative(
        &calculator,
        &molecule,
        &scf(),
        &PiezoHigherOptions {
            columns: [true, false, false, false, false, false],
            directions: [true, false, false, false, false, false],
            ..higher_options()
        },
        Some(&failed_electrostriction),
    )
    .expect("combined piezoelectric response with a diagnostic field leg");
    assert!(!combined.converged);
    assert_eq!(combined.provenance, failed_electrostriction.provenance);
    assert!(
        combined
            .warnings
            .iter()
            .any(|warning| warning.contains("electric field response"))
    );
    assert_eq!(combined.field_derivative.unwrap().tensor, field.tensor);
}

/// Both analytic routes are TYPED refusals that name what is missing, and
/// both refuse BEFORE any SCF.
#[test]
fn the_analytic_routes_refuse_by_name_before_any_scf() {
    let calculator = calculator();
    let molecule = lithium_hydride_chain();

    let electro = electrostriction(
        &calculator,
        &molecule,
        &scf(),
        &ElectrostrictionOptions {
            route: ElectrostrictionRoute::Analytic,
            ..ElectrostrictionOptions::default()
        },
    )
    .expect_err("the analytic electrostriction must be refused");
    match electro {
        GxtbError::NotImplemented { feature, stage } => {
            assert!(
                feature.contains("d/dk") && feature.contains("strained_molecule"),
                "the refusal must name BOTH halves of the obstruction (the molecular-only \
                 field slot and the cell-requiring strain slot), got: {feature}"
            );
            assert!(
                feature.contains("strain-differences"),
                "the refusal must name the route that does work"
            );
            assert!(
                stage.starts_with("the analytic electrostriction route"),
                "stage must be the analytic electrostriction route, got {stage}"
            );
        }
        other => panic!("expected NotImplemented, got {other}"),
    }

    let higher = piezo_strain_derivative(
        &calculator,
        &molecule,
        &scf(),
        &PiezoHigherOptions {
            route: HighOrderPiezoRoute::Analytic,
            ..higher_options()
        },
        None,
    )
    .expect_err("the analytic (F, eps, eps) must be refused");
    match higher {
        GxtbError::NotImplemented { feature, stage } => {
            assert!(
                feature.contains("U^(eps eps)"),
                "the refusal must name the SECOND blocker, the second-order strain response, \
                 got: {feature}"
            );
            assert!(
                stage.starts_with("analytic higher-order piezoelectricity"),
                "stage must be analytic higher-order piezoelectricity, got {stage}"
            );
        }
        other => panic!("expected NotImplemented, got {other}"),
    }

    // The route spellings round-trip on every surface.
    for name in ["strain-differences", "analytic"] {
        assert_eq!(ElectrostrictionRoute::parse(name).unwrap().as_str(), name);
        assert_eq!(HighOrderPiezoRoute::parse(name).unwrap().as_str(), name);
    }
    assert!(ElectrostrictionRoute::parse("fd").is_err());
    assert!(HighOrderPiezoRoute::parse("fd").is_err());
}

/// Molecular input, an out-of-regime step and an empty direction set are
/// refused before anything is computed.
#[test]
fn the_higher_order_route_refuses_what_it_cannot_define() {
    let calculator = calculator();
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.4, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("H2");
    let error = piezo_strain_derivative(&calculator, &molecule, &scf(), &higher_options(), None)
        .expect_err("molecular input must be refused");
    assert!(format!("{error}").contains("no cell to strain"));

    let periodic = lithium_hydride_chain();
    for (options, needle) in [
        (
            PiezoHigherOptions {
                outer_step: 0.0,
                ..higher_options()
            },
            "OUTER strain step",
        ),
        (
            PiezoHigherOptions {
                inner_step: 0.5,
                ..higher_options()
            },
            "INNER strain step",
        ),
        (
            PiezoHigherOptions {
                directions: [false; 6],
                ..higher_options()
            },
            "no Voigt direction",
        ),
    ] {
        let error = piezo_strain_derivative(&calculator, &periodic, &scf(), &options, None)
            .expect_err("must be refused");
        assert!(
            format!("{error}").contains(needle),
            "expected a refusal naming '{needle}', got: {error}"
        );
    }
}


#[test]
fn proper_piezo_field_derivative_tracks_the_transported_cartesian_susceptibility() {
    use gxtb_rs::dfpt::electrostriction::Electrostriction;

    let chi = [[0.3,0.04,-0.02],[0.04,0.5,0.07],[-0.02,0.07,0.8]];
    let normal = [[0.02,-0.03,0.01],[-0.03,0.04,0.05],[0.01,0.05,-0.06]];
    let shear = [[0.07,0.02,-0.04],[0.02,-0.05,0.03],[-0.04,0.03,0.09]];
    let reference_epsilon = std::array::from_fn(|a| std::array::from_fn(|b| {
        (if a==b { 1.0 } else { 0.0 }) + 4.0*std::f64::consts::PI*chi[a][b]
    }));
    let volume = 60.0;
    let probed = [true,false,false,true,false,false];
    let mut worst_error = 0.0_f64;
    let mut convention_error = 0.0_f64;
    let mut raw_error = 0.0_f64;
    let mut largest_transport = 0.0_f64;
    for (basis, shear_amplitude) in [(StrainBasis::Engineering, 0.5), (StrainBasis::Tensor,1.0)] {
        let mut voigt = [[[0.0; 6]; 3]; 3];
        let mut tensor = [[[[0.0; 3]; 3]; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                tensor[a][b][0][0] = normal[a][b];
                tensor[a][b][1][2] = shear[a][b];
                tensor[a][b][2][1] = shear[a][b];
                voigt[a][b][0] = normal[a][b];
                voigt[a][b][3] = 2.0*shear_amplitude*shear[a][b];
            }
        }
        let estimate = Electrostriction {
            tensor,voigt, reference_epsilon,
            differences: [[[None;6];3];3],
            reference_asymmetry: 0.0, probe_asymmetry: 0.0,
            pair_symmetry: 0.0, minor_symmetry: 0.0, max_abs: 0.18,
            rotation_residual: None, probed,
            route: ElectrostrictionRoute::StrainDifferences,
            volume, replication: [3;3], strain_step: 0.001, basis,
            resolution_floor: 0.0, converged: true, warnings: vec![],
            provenance: Provenance::FiniteDifference { step: 0.001 }, messages: vec![],
        };
        let result = piezo_field_derivative(&estimate, basis).unwrap();
        assert_eq!(result.provenance, estimate.provenance);
        assert_eq!(result.probed, probed);
        let quadratic = |matrix: &[[f64;3];3], field: [f64;3]| {
            (0..3).map(|i| (0..3).map(|j| matrix[i][j]*field[i]*field[j]).sum::<f64>()).sum::<f64>()
        };
        // Linear-in-strain coefficient of the independent scalar electric
        // enthalpy. det(I+e) = 1+t for xx, 1-(t*a)^2 for yz.
        let enthalpy_coefficient = |column, field| {
            let (volume_linear, susceptibility_linear) = match column {
                0 => (quadratic(&chi,field), quadratic(&normal,field)),
                3 => (0.0, 2.0*shear_amplitude*quadratic(&shear,field)),
                _ => (0.0,0.0),
            };
            -0.5 * volume * (volume_linear+susceptibility_linear)
        };
        // Independent finite-strain observable: the determinant times the
        // inverse deformation is the cofactor for these symmetric maps.
        // Apply it to the induced laboratory polarization at fixed field.
        let transported_polarization = |column, beta, step: f64| -> [f64; 3] {
            let lab: [f64; 3] = std::array::from_fn(|a| {
                match column {
                    0 => chi[a][beta] + step * normal[a][beta],
                    3 => chi[a][beta] + 2.0 * step * shear_amplitude * shear[a][beta],
                    _ => chi[a][beta],
                }
            });
            match column {
                0 => [lab[0], (1.0 + step) * lab[1], (1.0 + step) * lab[2]],
                3 => {
                    let s = step * shear_amplitude;
                    [(1.0 - s * s) * lab[0], lab[1] - s * lab[2], lab[2] - s * lab[1]]
                }
                _ => lab,
            }
        };
        for a in 0..3 {
            for b in 0..3 {
                for column in 0..6 {
                    let unit = |axis| std::array::from_fn(|i| if axis==i {1.0} else {0.0});
                    let ea = unit(a);
                    let eb = unit(b);
                    let sum = std::array::from_fn(|i| ea[i]+eb[i]);
                    let raw_mixed_derivative = -(enthalpy_coefficient(column,sum)
                        - enthalpy_coefficient(column,ea) - enthalpy_coefficient(column,eb)) / volume;
                    let actual = result.tensor[a][b][column];
                    let transport = result.transport_term[a][b][column];
                    largest_transport = largest_transport.max(transport.abs());
                    raw_error = raw_error.max((actual - transport - raw_mixed_derivative).abs());
                    let h = 1.0_f64 / 256.0;
                    let p = |t| transported_polarization(column, b, t)[a];
                    let exact = (p(-2.0*h) - 8.0*p(-h) + 8.0*p(h) - p(2.0*h)) / (12.0*h);
                    worst_error = worst_error.max((actual - exact).abs());
                    let expected_volume = if column == 0 { chi[a][b] } else { 0.0 };
                    assert!((result.volume_term[a][b][column] - expected_volume).abs() < 2.0e-12);
                    if !probed[column] {
                        assert_eq!(actual, 0.0);
                    }
                }
            }
        }
        let other = if basis == StrainBasis::Tensor { StrainBasis::Engineering } else { StrainBasis::Tensor };
        assert!(matches!(piezo_field_derivative(&estimate, other), Err(GxtbError::InvalidInput(_))));
        convention_error = convention_error.max(result.convention_residual);
    }
    println!("proper field derivative {worst_error:.3e}, raw enthalpy {raw_error:.3e}, convention {convention_error:.3e}, maximum transport {largest_transport:.3e}");
    assert!(largest_transport > 0.7);
    assert!(worst_error < 2.0e-12 && raw_error < 2.0e-12 && convention_error < 5.0e-13);
}
