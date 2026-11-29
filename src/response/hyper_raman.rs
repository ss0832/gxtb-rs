// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic hyper-Raman derivatives `∂β_{αβγ}/∂R_a` (design §13 row
//! "hyper-Raman", `(R, F, F, F)`): the mixed `2n+2` engine of
//! [`super::quartic_force`] on one nuclear slot and three field slots,
//!
//! ```text
//!   ∂β_{αβγ}/∂R_a = −∂⁴E/∂R_a ∂F_α ∂F_β ∂F_γ = −Φ(R_a, F_α, F_β, F_γ)
//! ```
//!
//! with `β = −∂³E/∂F³` (the crate's sign, `response::hyperpolarizability`).
//! The legs are `U^{R_a}` (the 3N nuclear legs, one per requested
//! coordinate used) and `U^{F}` (the production field CPHF); the pairs are
//! `U^{(R_a F)}` (three per coordinate, on the adapter's mixed
//! field-geometry table) and `U^{(FF)}` (six, proven-zero frozen objects);
//! the frozen scalars are the density-Jet frozen functional seeded on the
//! coordinate and the unit field axes — the field enters it through its
//! `external_field` sector, so nothing here is special-cased. Every one of
//! the 27 field-index orders is assembled in its own slot order; nothing is
//! symmetrized, and the intrinsic permutation asymmetry is measured by the
//! gate (`tests/hyper_raman.rs`), not hidden. Molecules at zero or finite
//! applied field (the base field is part of the frozen functional's field
//! sector); an open shell routes to the per-spin engine
//! ([`super::quartic_force_uhf`], gated in `tests/analytic_quartic_uhf.rs`);
//! a periodic cell is a typed refusal of the engine. For the general
//! quadratic-response formulation, see
//! [Olsen and Jørgensen](https://doi.org/10.1063/1.448223).

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;

use super::perturbation::Provenance;
use super::quartic_force::{AnalyticQuarticOptions, Slot, analytic_fourth_derivatives_along};

/// The analytic hyper-Raman derivatives of the requested coordinates.
#[derive(Clone, Debug)]
pub struct HyperRamanDerivatives {
    /// The Cartesian coordinates (`3·atom + axis`), in the order requested.
    pub coordinates: Vec<usize>,
    /// `dbeta_dr[c][α][β][γ] = ∂β_{αβγ}/∂R_{coordinates[c]}` (a.u. per bohr),
    /// each entry assembled in the slot order `(R, F_α, F_β, F_γ)`.
    pub dbeta_dr: Vec<[[[f64; 3]; 3]; 3]>,
    /// The CPHF solves of the legs.
    pub leg_solves: usize,
    /// The second-order pair solves.
    pub pair_solves: usize,
    /// Every leg and pair solve converged (design §2.2).
    pub converged: bool,
    /// The largest relative residual over those solves.
    pub max_residual: f64,
    /// [`Provenance::Analytic`], or the unconverged marker.
    pub provenance: Provenance,
}

impl HyperRamanDerivatives {
    /// The largest `|∂β/∂R|`.
    pub fn max_abs(&self) -> f64 {
        self.dbeta_dr
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    /// The largest difference between two field-index orders of the same
    /// element, over every coordinate — the assembly's own permutation
    /// residual (Kleinman symmetry holds for the exact tensor).
    pub fn field_permutation_asymmetry(&self) -> f64 {
        let mut worst = 0.0_f64;
        for tensor in &self.dbeta_dr {
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        let value = tensor[a][b][c];
                        for other in [
                            tensor[a][c][b],
                            tensor[b][a][c],
                            tensor[b][c][a],
                            tensor[c][a][b],
                            tensor[c][b][a],
                        ] {
                            worst = worst.max((value - other).abs());
                        }
                    }
                }
            }
        }
        worst
    }
}

/// `∂β/∂R_a` for every requested Cartesian coordinate (module docs).
///
/// # Errors
/// An empty request or a coordinate outside `0..3N`; the refusals of the
/// mixed engine (a periodic cell, an unconverged response under the default
/// assembly policy).
pub fn analytic_hyper_raman_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticQuarticOptions,
    coordinates: &[usize],
) -> Result<HyperRamanDerivatives> {
    let nat = molecule.len();
    let ndof = 3 * nat;
    if coordinates.is_empty() {
        return Err(GxtbError::InvalidInput(
            "analytic hyper-Raman derivatives: no coordinate requested".to_string(),
        ));
    }
    let mut patterns: Vec<Vec<[f64; 3]>> = Vec::new();
    let mut pattern_by_coordinate = vec![None; ndof];
    let mut requested_patterns = Vec::with_capacity(coordinates.len());
    for &coordinate in coordinates {
        if coordinate >= ndof {
            return Err(GxtbError::InvalidInput(format!(
                "analytic hyper-Raman derivatives: coordinate {coordinate} is outside 0..{ndof}"
            )));
        }
        let pattern_index = *pattern_by_coordinate[coordinate].get_or_insert_with(|| {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            patterns.push(pattern);
            patterns.len() - 1
        });
        requested_patterns.push(pattern_index);
    }
    let mut quadruples: Vec<[Slot; 4]> = Vec::with_capacity(27 * patterns.len());
    for pattern in 0..patterns.len() {
        for alpha in 0..3 {
            for beta in 0..3 {
                for gamma in 0..3 {
                    quadruples.push([
                        Slot::Pattern(pattern),
                        Slot::Field(alpha),
                        Slot::Field(beta),
                        Slot::Field(gamma),
                    ]);
                }
            }
        }
    }
    let mixed = analytic_fourth_derivatives_along(
        calculator,
        molecule,
        scf_options,
        options,
        &patterns,
        &quadruples,
    )?;
    let dbeta_dr = requested_patterns
        .into_iter()
        .map(|pattern| {
            let base = 27 * pattern;
            std::array::from_fn(|alpha| {
                std::array::from_fn(|beta| {
                    std::array::from_fn(|gamma| -mixed.values[base + 9 * alpha + 3 * beta + gamma])
                })
            })
        })
        .collect();
    Ok(HyperRamanDerivatives {
        coordinates: coordinates.to_vec(),
        dbeta_dr,
        leg_solves: mixed.leg_solves,
        pair_solves: mixed.pair_solves,
        converged: mixed.converged,
        max_residual: mixed.max_residual,
        provenance: mixed.provenance,
    })
}

// ---------------------------------------------------------------------------
// Report (design §11c (the surface-wiring backlog)): one narration behind all three surfaces.
// ---------------------------------------------------------------------------

/// `∂β/∂R` plus the diagnostics every surface must be able to read.
///
/// The bare [`HyperRamanDerivatives`] already carries `converged` and
/// `max_residual`, but it carries no WARNING TEXT — so an unconverged leg
/// reached a caller as a `false` with nothing saying what to do about it, and
/// the intrinsic permutation asymmetry (Kleinman symmetry holds for the exact
/// tensor, and nothing in the assembly enforces it) was a number with no
/// threshold attached. Both are decided HERE, once, and handed identically to
/// the Rust, Python and ASE callers.
pub struct HyperRamanReport {
    /// The derivatives themselves.
    pub derivatives: HyperRamanDerivatives,
    /// Every response solve converged (design §2.2) — [`HyperRamanDerivatives::converged`].
    pub converged: bool,
    /// Every line a report printer emits, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that is a warning.
    pub warnings: Vec<String>,
}

/// The permutation asymmetry above which the field indices of `∂β/∂R` are
/// reported as inconsistent rather than as clean.
///
/// Kleinman symmetry is EXACT for the static tensor, so the measured spread
/// between the 27 field-index orders is a pure assembly residual. The wave-25
/// gate measured `8.9e-16` on water against a `6.0` a.u./bohr magnitude, i.e.
/// machine precision; `1e-8` RELATIVE to the largest element leaves seven
/// orders of headroom over that and still fires long before the number could
/// be mistaken for physics.
pub const PERMUTATION_ASYMMETRY_TOLERANCE: f64 = 1.0e-8;

/// `∂β/∂R_a` for the requested coordinates, narrated (module docs).
///
/// # Errors
/// Everything [`analytic_hyper_raman_derivatives`] refuses.
pub fn hyper_raman_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticQuarticOptions,
    coordinates: &[usize],
) -> Result<HyperRamanReport> {
    let derivatives =
        analytic_hyper_raman_derivatives(calculator, molecule, scf_options, options, coordinates)?;
    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    log.say("hyper-Raman derivatives dbeta/dR (a.u. per bohr)");
    log.say(format!(
        "  coordinates        = {:?} (3*atom + axis)",
        derivatives.coordinates
    ));
    log.say(format!(
        "  solves             = {} leg(s) + {} pair(s); largest relative residual {:.3e}",
        derivatives.leg_solves, derivatives.pair_solves, derivatives.max_residual
    ));
    log.say(format!(
        "  max |dbeta/dR|     = {:.10e}",
        derivatives.max_abs()
    ));
    let asymmetry = derivatives.field_permutation_asymmetry();
    log.say(format!(
        "  field permutation asymmetry = {asymmetry:.3e} (Kleinman symmetry is EXACT for the \
         static tensor; this is the assembly's own residual, MEASURED, never symmetrized)"
    ));
    let scale = derivatives.max_abs();
    if scale > 0.0 && asymmetry > PERMUTATION_ASYMMETRY_TOLERANCE * scale {
        log.warn(format!(
            "  warning: the field-index orders of dbeta/dR disagree by {asymmetry:.3e} on a \
             largest element of {scale:.3e} ({:.3e} relative, above {:.0e}). Kleinman symmetry \
             holds for the exact tensor, so this is an assembly residual and not a property of \
             the molecule.",
            asymmetry / scale,
            PERMUTATION_ASYMMETRY_TOLERANCE
        ));
    }
    if !derivatives.converged {
        log.warn(format!(
            "  WARNING [cpscf] hyper-Raman derivatives: a response solve did not converge \
             (largest relative residual {:.3e}); dbeta/dR is built from an UNCONVERGED \
             response (design §2.2 propagation rule)",
            derivatives.max_residual
        ));
    }
    // The tensor itself (0.4.2: the report printed only its summary). The ten
    // Kleinman-unique components per coordinate, each as ASSEMBLED in the
    // slot order (R, F_a, F_b, F_c) with a <= b <= c — the other orders differ
    // by the permutation asymmetry above, not by physics.
    const UNIQUE: [(usize, usize, usize, &str); 10] = [
        (0, 0, 0, "xxx"),
        (0, 0, 1, "xxy"),
        (0, 0, 2, "xxz"),
        (0, 1, 1, "xyy"),
        (0, 1, 2, "xyz"),
        (0, 2, 2, "xzz"),
        (1, 1, 1, "yyy"),
        (1, 1, 2, "yyz"),
        (1, 2, 2, "yzz"),
        (2, 2, 2, "zzz"),
    ];
    let mut header = String::from("  atom axis");
    for (_, _, _, label) in UNIQUE {
        header.push_str(&format!(" {label:>13}"));
    }
    log.say("  dbeta_abc/dR (a.u. per bohr), the Kleinman-unique components:");
    log.say(header);
    for (coordinate, tensor) in derivatives.coordinates.iter().zip(&derivatives.dbeta_dr) {
        let mut line = format!(
            "  {:4} {:>4}",
            coordinate / 3 + 1,
            ["x", "y", "z"][coordinate % 3]
        );
        for (a, b, c, _) in UNIQUE {
            line.push_str(&format!(" {:>+13.6e}", tensor[a][b][c]));
        }
        log.say(line);
    }
    // Look up columns in Cartesian order so a permutation or repeated
    // coordinates cannot change the translational sum.
    let mut by_coordinate = vec![None; 3 * molecule.len()];
    for (&coordinate, tensor) in derivatives.coordinates.iter().zip(&derivatives.dbeta_dr) {
        by_coordinate[coordinate].get_or_insert(tensor);
    }
    if let Some(columns) = by_coordinate.into_iter().collect::<Option<Vec<_>>>() {
        let mut residual = 0.0_f64;
        for axis in 0..3 {
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        let sum: f64 = columns
                            .iter()
                            .skip(axis)
                            .step_by(3)
                            .map(|tensor| tensor[a][b][c])
                            .sum();
                        residual = residual.max(sum.abs());
                    }
                }
            }
        }
        log.say(format!(
            "  translational sum rule: max |Sum_atoms dbeta/dR| = {residual:.3e} (a rigid \
             translation leaves beta unchanged)"
        ));
    } else {
        log.say("  translational sum rule: not evaluated (requires all Cartesian coordinates)");
    }
    let (messages, warnings) = log.into_parts();
    Ok(HyperRamanReport {
        converged: derivatives.converged,
        derivatives,
        messages,
        warnings,
    })
}
