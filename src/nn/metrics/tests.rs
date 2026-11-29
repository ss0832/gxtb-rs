// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates for the benchmark metrics.
//!
//! The WTMAD-2 gate is a HAND-COMPUTED two-subset case, written out in the
//! doc comment so the expected number can be checked by reading rather than by
//! re-running the code that produced it.

use super::*;

/// WTMAD-2 against a case computed by hand.
///
/// ```text
/// subset A: N_A = 2, references  10, 20   ->  |dE|_avg,A = 15
/// subset B: N_B = 3, references   1,  2, 3 -> |dE|_avg,B = 2
///
/// |dE|_avg,total = (2*15 + 3*2) / (2 + 3) = 36 / 5 = 7.2
/// w_A = 7.2 / 15 = 0.48
/// w_B = 7.2 /  2 = 3.6
///
/// predictions A: 11, 18      -> deviations 1, 2        -> MAD_A = 1.5
/// predictions B: 1.5, 2, 2   -> deviations 0.5, 0, 1   -> MAD_B = 0.5
///
/// WTMAD-2 = (N_A w_A MAD_A + N_B w_B MAD_B) / (N_A + N_B)
///         = (2*0.48*1.5 + 3*3.6*0.5) / 5
///         = (1.44 + 5.4) / 5
///         = 1.368
/// ```
///
/// The energies are fed in the metric's own unit (the formula is homogeneous
/// of degree one, so the arithmetic is unit-free) and compared without any
/// conversion, so what this gate measures is the FORMULA and not the
/// Hartree/kcal factor. The conversion has its own gate below.
#[test]
fn wtmad2_matches_a_hand_computed_two_subset_case() {
    let reference_a = [10.0, 20.0];
    let reference_b = [1.0, 2.0, 3.0];
    let predicted_a = [11.0, 18.0];
    let predicted_b = [1.5, 2.0, 2.0];
    let report = wtmad2(&[
        SubsetEnergies {
            name: "A",
            reference: &reference_a,
            predicted: Some(&predicted_a),
        },
        SubsetEnergies {
            name: "B",
            reference: &reference_b,
            predicted: Some(&predicted_b),
        },
    ])
    .expect("WTMAD-2");

    println!(
        "WTMAD-2 hand case: |dE|_avg,total = {:.15}, w = [{:.15}, {:.15}], MAD = [{:?}, {:?}], \
         value = {:.15}",
        report.total_scale,
        report.subsets[0].weight,
        report.subsets[1].weight,
        report.subsets[0].mad,
        report.subsets[1].mad,
        report.value.expect("value")
    );

    assert_eq!(report.reactions, 5);
    assert!(
        (report.total_scale - 7.2).abs() <= 1.0e-12,
        "|dE|_avg,total = {:.17} != 7.2",
        report.total_scale
    );
    assert!(
        (report.subsets[0].reference_scale - 15.0).abs() <= 1.0e-12
            && (report.subsets[1].reference_scale - 2.0).abs() <= 1.0e-12,
        "subset scales {:?}",
        (
            report.subsets[0].reference_scale,
            report.subsets[1].reference_scale
        )
    );
    assert!(
        (report.subsets[0].weight - 0.48).abs() <= 1.0e-12
            && (report.subsets[1].weight - 3.6).abs() <= 1.0e-12,
        "weights {:?}",
        (report.subsets[0].weight, report.subsets[1].weight)
    );
    assert!(
        (report.subsets[0].mad.expect("MAD_A") - 1.5).abs() <= 1.0e-12
            && (report.subsets[1].mad.expect("MAD_B") - 0.5).abs() <= 1.0e-12,
        "MADs {:?}",
        (report.subsets[0].mad, report.subsets[1].mad)
    );
    let value = report.value.expect("value");
    assert!(
        (value - 1.368).abs() <= 1.0e-12,
        "WTMAD-2 = {value:.17} != 1.368 (hand-computed)"
    );
}

/// `|dE|_avg,total` is computed from the dataset, and the GMTKN55 literature
/// value never appears.
///
/// Hardcoding `56.84 kcal/mol` would mis-weight every dataset that is not the
/// whole of GMTKN55 — including a SUBSET of GMTKN55, whose average is
/// different by construction — and the run would still print a number.
#[test]
fn the_total_scale_is_computed_and_never_the_literature_constant() {
    // Two datasets differing only in their references must get different
    // total scales, which a hardcoded constant could not produce.
    let small = [1.0, 2.0];
    let large = [100.0, 200.0];
    let a = wtmad2(&[SubsetEnergies {
        name: "only",
        reference: &small,
        predicted: None,
    }])
    .expect("report");
    let b = wtmad2(&[SubsetEnergies {
        name: "only",
        reference: &large,
        predicted: None,
    }])
    .expect("report");
    println!(
        "computed total scales: {:.12} and {:.12} Hartree",
        a.total_scale, b.total_scale
    );
    assert!((a.total_scale - 1.5).abs() <= 1.0e-12);
    assert!((b.total_scale - 150.0).abs() <= 1.0e-12);
    // A single subset always weighs 1: `|dE|_avg,total == |dE|_avg,i`.
    assert!((a.subsets[0].weight - 1.0).abs() <= 1.0e-12);
    assert!((b.subsets[0].weight - 1.0).abs() <= 1.0e-12);
    // The source file must not contain the GMTKN55 figure as a literal.
    let source = include_str!("../metrics.rs");
    assert!(
        !source.contains("56.84_f64") && !source.contains("= 56.84"),
        "the GMTKN55 literature |dE|_avg,total is present as a constant in metrics.rs"
    );
}

/// The subset weights depend ONLY on the references, so WTMAD-2 normalization
/// leaves every training adjoint unchanged.
///
/// This is the claim that lets `[train] normalization = "wtmad2"` reuse the
/// design §11 (analytic NN parameter adjoints and the analytic force-loss adjoint) chains verbatim: the loss picks up a constant factor per
/// reaction, and `∂L/∂Δp` picks up the same constant. If the weight depended
/// on the prediction it would contribute its own `∂w/∂Δp` term and every
/// analytic column would be wrong by it — while the loss still descended.
#[test]
fn the_subset_weights_do_not_depend_on_the_predictions() {
    let reference_a = [10.0, 20.0];
    let reference_b = [1.0, 2.0, 3.0];
    let baseline = wtmad2(&[
        SubsetEnergies {
            name: "A",
            reference: &reference_a,
            predicted: Some(&[11.0, 18.0]),
        },
        SubsetEnergies {
            name: "B",
            reference: &reference_b,
            predicted: Some(&[1.5, 2.0, 2.0]),
        },
    ])
    .expect("report");
    // Predictions moved by orders of magnitude, including sign flips.
    let moved = wtmad2(&[
        SubsetEnergies {
            name: "A",
            reference: &reference_a,
            predicted: Some(&[-500.0, 900.0]),
        },
        SubsetEnergies {
            name: "B",
            reference: &reference_b,
            predicted: Some(&[0.0, -7.0, 40.0]),
        },
    ])
    .expect("report");
    // And the reference-only summary, which has no predictions at all.
    let bare = wtmad2(&[
        SubsetEnergies {
            name: "A",
            reference: &reference_a,
            predicted: None,
        },
        SubsetEnergies {
            name: "B",
            reference: &reference_b,
            predicted: None,
        },
    ])
    .expect("report");

    for index in 0..2 {
        for other in [&moved, &bare] {
            assert_eq!(
                baseline.subsets[index].weight.to_bits(),
                other.subsets[index].weight.to_bits(),
                "subset '{}': the weight moved with the predictions",
                baseline.subsets[index].name
            );
        }
    }
    assert_eq!(
        baseline.total_scale.to_bits(),
        moved.total_scale.to_bits(),
        "|dE|_avg,total moved with the predictions"
    );
    assert!(bare.value.is_none(), "a reference-only report has no value");
    println!(
        "weights invariant under prediction changes: {:?}",
        baseline.weights()
    );
}

/// WTMAD-2 is homogeneous of degree one, so the Hartree value and the kcal/mol
/// value are the same number in two units.
#[test]
fn the_unit_conversion_is_a_single_factor() {
    let reference_kcal = [10.0, 20.0, 1.0];
    let predicted_kcal = [11.0, 18.0, 1.5];
    let reference: Vec<f64> = reference_kcal
        .iter()
        .map(|v| v * HARTREE_PER_KCAL)
        .collect();
    let predicted: Vec<f64> = predicted_kcal
        .iter()
        .map(|v| v * HARTREE_PER_KCAL)
        .collect();
    let in_kcal = wtmad2(&[SubsetEnergies {
        name: "only",
        reference: &reference_kcal,
        predicted: Some(&predicted_kcal),
    }])
    .expect("report")
    .value
    .expect("value");
    let report = wtmad2(&[SubsetEnergies {
        name: "only",
        reference: &reference,
        predicted: Some(&predicted),
    }])
    .expect("report");
    let converted = report.value_kcal().expect("value");
    println!(
        "WTMAD-2 in kcal/mol directly {in_kcal:.15}, via Hartree {converted:.15} (Hartree value \
         {:.9e})",
        report.value.expect("value")
    );
    assert!(
        (in_kcal - converted).abs() <= 1.0e-12 * in_kcal.abs(),
        "the unit conversion is not a single factor: {in_kcal:.17} vs {converted:.17}"
    );
}

/// The refusals: an empty set, an empty subset, a thermoneutral subset, a
/// length mismatch and a half-predicted set.
#[test]
fn malformed_reaction_sets_are_refused_by_name() {
    assert!(wtmad2(&[]).is_err(), "an empty subset list has no metric");

    let empty: [f64; 0] = [];
    let error = wtmad2(&[SubsetEnergies {
        name: "empty",
        reference: &empty,
        predicted: None,
    }])
    .expect_err("must refuse")
    .to_string();
    assert!(error.contains("empty"), "{error}");

    let zeros = [0.0, 0.0];
    let error = wtmad2(&[SubsetEnergies {
        name: "flat",
        reference: &zeros,
        predicted: None,
    }])
    .expect_err("must refuse")
    .to_string();
    assert!(
        error.contains("flat") && error.contains("thermoneutral"),
        "the refusal must name the subset and why its weight is undefined: {error}"
    );

    let reference = [1.0, 2.0];
    let short = [1.0];
    assert!(
        wtmad2(&[SubsetEnergies {
            name: "short",
            reference: &reference,
            predicted: Some(&short),
        }])
        .is_err(),
        "a prediction list shorter than the references must be refused"
    );

    let other = [3.0, 4.0];
    let error = wtmad2(&[
        SubsetEnergies {
            name: "has",
            reference: &reference,
            predicted: Some(&other),
        },
        SubsetEnergies {
            name: "lacks",
            reference: &reference,
            predicted: None,
        },
    ])
    .expect_err("must refuse")
    .to_string();
    assert!(
        error.contains("some subsets carry predictions"),
        "a half-predicted benchmark must be refused: {error}"
    );
}

/// The paired-deviation summary.
#[test]
fn the_deviation_summary_is_the_plain_definition() {
    let predicted = [1.0, 2.0, 3.0];
    let reference = [1.5, 2.0, 1.0];
    let deviation = Deviation::of(predicted.iter().zip(reference.iter()));
    // |−0.5| + |0| + |2| = 2.5 over 3 -> MAD = 0.8333...
    // (0.25 + 0 + 4)/3 = 1.41666... -> RMSD = 1.19023...
    assert_eq!(deviation.count, 3);
    assert!((deviation.mad - 2.5 / 3.0).abs() <= 1.0e-15);
    assert!((deviation.rmsd - (4.25f64 / 3.0).sqrt()).abs() <= 1.0e-15);
    assert!((deviation.max - 2.0).abs() <= 1.0e-15);
    let empty = Deviation::of([].iter().zip([].iter()));
    assert_eq!(empty.count, 0, "an empty series is not a score");
}
