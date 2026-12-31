// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Benchmark metrics for NN-xTB training and evaluation — WTMAD-2 above all.
//!
//! # WTMAD-2, and why the weights are dataset constants
//!
//! A reaction-energy benchmark spanning many chemistries cannot be summarised
//! by a plain mean absolute deviation: a subset whose reactions are hundreds of
//! kcal/mol (atomisation energies) would drown out one whose reactions are
//! tenths of a kcal/mol (conformer energies), and a model could look good on
//! the average while being inaccurate on everything small. GMTKN55's WTMAD-2
//! answers that by weighting each subset's MAD by how large its reactions are:
//!
//! ```text
//!               Σ_i N_i · (|ΔE|_avg,total / |ΔE|_avg,i) · MAD_i
//! WTMAD-2  =   ------------------------------------------------
//!                              Σ_i N_i
//! ```
//!
//! with `N_i` the number of reactions in subset `i`, `MAD_i` the mean absolute
//! deviation of the PREDICTED reaction energies from the references,
//! `|ΔE|_avg,i` the mean absolute REFERENCE reaction energy of the subset, and
//!
//! ```text
//! |ΔE|_avg,total = (Σ_i N_i · |ΔE|_avg,i) / (Σ_i N_i)
//! ```
//!
//! the `N_i`-weighted mean of those subset scales. **`|ΔE|_avg,total` is
//! COMPUTED from the dataset, never hardcoded.** The literature figure for
//! GMTKN55 itself is `56.84 kcal/mol`, and writing that number into the code
//! would silently mis-weight every other dataset — including a subset of
//! GMTKN55, which has a different average by construction.
//!
//! Everything the weight depends on — `N_i` and `|ΔE|_avg,i` — is a property of
//! the REFERENCE data. None of it depends on the model's predictions. That is
//! what makes WTMAD-2 usable as a training normalization without touching a
//! single adjoint: the per-reaction weight
//!
//! ```text
//! w_i = |ΔE|_avg,total / |ΔE|_avg,i
//! ```
//!
//! is a constant that multiplies a residual, so `∂L/∂Δp` picks up the same
//! constant and the design §11 (analytic NN parameter adjoints and the analytic force-loss adjoint) chains are unchanged. That claim is
//! asserted, not assumed: see
//! [`the_subset_weights_do_not_depend_on_the_predictions`](self).
//!
//! # Units
//!
//! Everything here is in HARTREE, the crate's native unit, because the dataset
//! layer converts once at ingestion (`nn::dataset`, feature `train`). WTMAD-2 is
//! conventionally quoted in kcal/mol, so the reporting helpers convert at the
//! point of display through the crate's single conversion constant and print
//! the unit next to the number.

use std::collections::BTreeMap;

use crate::error::{GxtbError, Result};

/// Hartree per kcal/mol — the crate's one conversion factor, borrowed from the
/// solvation model so there is no second copy of it to drift.
pub const HARTREE_PER_KCAL: f64 = crate::solvation::model::KCAL_TO_HARTREE;

/// kcal/mol per Hartree, for display only.
pub fn hartree_to_kcal(value: f64) -> f64 {
    value / HARTREE_PER_KCAL
}

/// One subset's contribution to WTMAD-2.
#[derive(Clone, Debug, PartialEq)]
pub struct SubsetStatistics {
    /// Subset name, as the manifest spells it.
    pub name: String,
    /// `N_i`, the number of reactions.
    pub reactions: usize,
    /// `|ΔE|_avg,i`, the mean absolute REFERENCE reaction energy (Hartree).
    pub reference_scale: f64,
    /// `MAD_i`, the mean absolute deviation of the predictions (Hartree).
    /// `None` for a reference-only summary (`dataset check`), which has no
    /// predictions to deviate.
    pub mad: Option<f64>,
    /// The subset weight `w_i = |ΔE|_avg,total / |ΔE|_avg,i` (dimensionless).
    pub weight: f64,
}

/// The assembled WTMAD-2 report.
#[derive(Clone, Debug, PartialEq)]
pub struct Wtmad2Report {
    /// Per subset, in manifest order.
    pub subsets: Vec<SubsetStatistics>,
    /// `|ΔE|_avg,total` (Hartree), COMPUTED from the references.
    pub total_scale: f64,
    /// `Σ_i N_i`.
    pub reactions: usize,
    /// WTMAD-2 (Hartree). `None` when no predictions were supplied.
    pub value: Option<f64>,
}

impl Wtmad2Report {
    /// WTMAD-2 in kcal/mol, the unit the literature quotes.
    pub fn value_kcal(&self) -> Option<f64> {
        self.value.map(hartree_to_kcal)
    }

    /// `|ΔE|_avg,total` in kcal/mol.
    pub fn total_scale_kcal(&self) -> f64 {
        hartree_to_kcal(self.total_scale)
    }

    /// The per-subset weight table, for a training run that normalizes by it.
    pub fn weights(&self) -> BTreeMap<String, f64> {
        self.subsets
            .iter()
            .map(|subset| (subset.name.clone(), subset.weight))
            .collect()
    }

    /// A human-readable block with the unit on every number.
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(
            "  subset                         N_i   |dE|_avg,i (kcal/mol)      MAD_i (kcal/mol)   \
             w_i\n",
        );
        for subset in &self.subsets {
            let mad = match subset.mad {
                Some(mad) => format!("{:>18.6}", hartree_to_kcal(mad)),
                None => format!("{:>18}", "-"),
            };
            out.push_str(&format!(
                "  {:<28} {:>5}   {:>20.6}  {mad}  {:>8.4}\n",
                subset.name,
                subset.reactions,
                hartree_to_kcal(subset.reference_scale),
                subset.weight
            ));
        }
        out.push_str(&format!(
            "  TOTAL: {} reactions in {} subsets, |dE|_avg,total = {:.6} kcal/mol (COMPUTED from \
             this dataset, not the GMTKN55 literature value)\n",
            self.reactions,
            self.subsets.len(),
            self.total_scale_kcal()
        ));
        if let Some(value) = self.value {
            out.push_str(&format!(
                "  WTMAD-2 = {:.6} kcal/mol ({:.9e} Hartree)\n",
                hartree_to_kcal(value),
                value
            ));
        }
        out
    }
}

/// One subset's reference and (optionally) predicted reaction energies.
///
/// Both slices are in HARTREE and must be the same length: a prediction list
/// shorter than the reference list would silently score a subset on the
/// reactions that happened to be computed.
#[derive(Clone, Debug)]
pub struct SubsetEnergies<'a> {
    /// Subset name.
    pub name: &'a str,
    /// Reference reaction energies (Hartree).
    pub reference: &'a [f64],
    /// Predicted reaction energies (Hartree), or `None` for a reference-only
    /// summary.
    pub predicted: Option<&'a [f64]>,
}

/// Assemble the WTMAD-2 report.
///
/// # Errors
///
/// An empty subset list; a subset with no reactions; a prediction list whose
/// length differs from its reference list; a non-finite energy; a subset whose
/// `|ΔE|_avg,i` is zero (its weight would be infinite, which is the dataset
/// saying every reaction in it is thermoneutral — a normalization that cannot
/// be defined rather than a number to be clamped).
pub fn wtmad2(subsets: &[SubsetEnergies<'_>]) -> Result<Wtmad2Report> {
    if subsets.is_empty() {
        return Err(GxtbError::InvalidInput(
            "WTMAD-2 needs at least one subset; an empty reaction set has no metric".to_string(),
        ));
    }
    // Pass 1: the per-subset scales and the total, both from the REFERENCES
    // only. Nothing here reads a prediction, which is the property that makes
    // the weights usable as training constants.
    let mut scales = Vec::with_capacity(subsets.len());
    let mut total_reactions = 0usize;
    let mut weighted_scale_sum = 0.0;
    for subset in subsets {
        if subset.reference.is_empty() {
            return Err(GxtbError::InvalidInput(format!(
                "WTMAD-2 subset '{}' carries no reactions; N_i = 0 would divide the weight by \
                 zero and contribute nothing, so an empty subset is a dataset error rather than \
                 a silent skip",
                subset.name
            )));
        }
        if let Some(predicted) = subset.predicted
            && predicted.len() != subset.reference.len()
        {
            return Err(GxtbError::DimensionMismatch {
                context: format!("WTMAD-2 subset '{}'", subset.name),
                expected: format!("{} predicted reaction energies", subset.reference.len()),
                actual: format!("{} predicted", predicted.len()),
            });
        }
        let mut sum = 0.0;
        for (index, value) in subset.reference.iter().enumerate() {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "WTMAD-2 subset '{}' reaction {index}: the reference energy is {value}",
                    subset.name
                )));
            }
            sum += value.abs();
        }
        let count = subset.reference.len();
        let scale = sum / count as f64;
        if !(scale > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "WTMAD-2 subset '{}': |dE|_avg,i = {scale} Hartree, so its weight \
                 |dE|_avg,total / |dE|_avg,i is not defined. Every reaction in the subset is \
                 exactly thermoneutral; drop the subset or give it real references",
                subset.name
            )));
        }
        total_reactions += count;
        weighted_scale_sum += count as f64 * scale;
        scales.push(scale);
    }
    let total_scale = weighted_scale_sum / total_reactions as f64;

    // Pass 2: the MADs and the weighted sum.
    let mut numerator = 0.0;
    let mut any_prediction = false;
    let mut all_predicted = true;
    let mut rows = Vec::with_capacity(subsets.len());
    for (subset, &scale) in subsets.iter().zip(scales.iter()) {
        let weight = total_scale / scale;
        let mad = match subset.predicted {
            Some(predicted) => {
                any_prediction = true;
                let mut sum = 0.0;
                for (index, (p, r)) in predicted.iter().zip(subset.reference.iter()).enumerate() {
                    if !p.is_finite() {
                        return Err(GxtbError::InvalidInput(format!(
                            "WTMAD-2 subset '{}' reaction {index}: the predicted energy is {p}",
                            subset.name
                        )));
                    }
                    sum += (p - r).abs();
                }
                let mad = sum / predicted.len() as f64;
                numerator += predicted.len() as f64 * weight * mad;
                Some(mad)
            }
            None => {
                all_predicted = false;
                None
            }
        };
        rows.push(SubsetStatistics {
            name: subset.name.to_string(),
            reactions: subset.reference.len(),
            reference_scale: scale,
            mad,
            weight,
        });
    }
    // A partially-predicted set would produce a WTMAD-2 over the subsets that
    // happened to be computed while looking like the whole benchmark.
    if any_prediction && !all_predicted {
        return Err(GxtbError::InvalidInput(
            "WTMAD-2: some subsets carry predictions and some do not. A metric assembled from \
             the subsets that happened to be computed reads as the whole benchmark and is not \
             comparable to anything"
                .to_string(),
        ));
    }
    Ok(Wtmad2Report {
        subsets: rows,
        total_scale,
        reactions: total_reactions,
        value: all_predicted.then(|| numerator / total_reactions as f64),
    })
}

/// Mean absolute deviation and root-mean-square deviation of a paired series.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Deviation {
    /// Number of paired values.
    pub count: usize,
    /// Mean absolute deviation.
    pub mad: f64,
    /// Root-mean-square deviation.
    pub rmsd: f64,
    /// Largest absolute deviation.
    pub max: f64,
}

impl Deviation {
    /// Accumulate a paired series. Empty input gives an all-zero summary with
    /// `count = 0`, which the printers render as "-" rather than as a score.
    pub fn of<'a>(pairs: impl Iterator<Item = (&'a f64, &'a f64)>) -> Self {
        let mut count = 0usize;
        let mut sum = 0.0;
        let mut square = 0.0;
        let mut max = 0.0f64;
        for (predicted, reference) in pairs {
            let difference = (predicted - reference).abs();
            count += 1;
            sum += difference;
            square += difference * difference;
            max = max.max(difference);
        }
        if count == 0 {
            return Self::default();
        }
        Self {
            count,
            mad: sum / count as f64,
            rmsd: (square / count as f64).sqrt(),
            max,
        }
    }
}

#[cfg(test)]
mod tests;
