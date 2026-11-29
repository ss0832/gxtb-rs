// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Electrostriction, FIRST INCREMENT (design §13 row "piezoelectric e /
//! electrostriction", §6): the strain derivative of the clamped-ion
//! high-frequency dielectric tensor, as a Richardson-arbitrated central
//! difference of the periodic electric-field response `ε∞`.
//!
//! # The convention this module adopts (and the one it is not)
//!
//! ```text
//!   M_ijkl := (1/4π) ∂ε∞_ij / ∂ε_kl                                     (E.1)
//! ```
//!
//! — dimensionless, with `ε∞` the CLAMPED-ION dielectric tensor of
//! [`super::field::dielectric_response`] (Gaussian tin-foil,
//! `ε∞ = 1 + 4π α^cell / V`) and `ε_kl` the affine strain
//! [`crate::elastic::strained_molecule`] applies: cell `A → A(1+ε)ᵀ`,
//! positions `r → (1+ε)r`, FRACTIONAL coordinates fixed. Because
//! `ε∞ = 1 + 4π χ`, (E.1) is exactly `∂χ_ij/∂ε_kl`, the strain derivative of
//! the cell susceptibility.
//!
//! The strain directions are the six Voigt columns of the crate's single
//! amplitude registry `CONV-VOIGT`
//! ([`crate::response::strain_frame::StrainBasis`]), the same one
//! `--elastic`, `--toec`, the internal-strain routes and
//! [`crate::elastic::piezo`] seed — so a shear column's amplitude means the
//! same thing here as it does there, and the factor of two that a second
//! hand-written Voigt map would introduce cannot appear.
//! [`Electrostriction::voigt`] is what is MEASURED (one column per probe);
//! [`Electrostriction::tensor`] is (E.1) expanded from it.
//!
//! **The alternative convention, and the exact relation.** A common variant
//! differentiates the cell POLARIZABILITY at fixed volume,
//! `A_ijkl := (1/V) ∂α^cell_ij/∂ε_kl`. Since `ε∞ = 1 + 4πα/V` and
//! `∂V/∂ε_kl = V δ_kl` (the affine deformation above),
//!
//! ```text
//!   M_ijkl = A_ijkl − (α^cell_ij / V) δ_kl
//!          = A_ijkl − ((ε∞_ij − δ_ij)/4π) δ_kl .                        (E.2)
//! ```
//!
//! The two therefore differ by a pure TRACE term and agree identically on the
//! shear columns; a number quoted without saying which one it is is wrong by
//! `(ε∞−1)/4π` on every normal column, which for NaCl is O(0.1) against an
//! `M` of the same order. The third convention in the literature, the
//! impermeability form `m_ijkl = ∂(ε∞⁻¹)_ij/∂ε_kl`, follows from (E.1) by
//! `m = −4π ε∞⁻¹ M ε∞⁻¹` (contracting the first index pair); nothing here
//! produces it, because inverting a tensor whose smallest eigenvalue is a
//! reported diagnostic would hide a near-singular `ε∞` inside a plausible
//! number.
//!
//! # This is an EXPLICIT finite-difference first increment
//!
//! (E.1) is a mixed third derivative `(ε, F, F)` of the energy. The analytic
//! route is the `2n+1` assembly of that tuple, and it is a TYPED REFUSAL that
//! names what is missing ([`analytic_route_refusal`], reachable as
//! [`ElectrostrictionRoute::Analytic`] on every surface): the analytic field
//! slot is molecular-only because under PBC the uniform field is a `d/dk`
//! perturbation, the strain slot requires a cell, and a finite applied field
//! under PBC is refused at the SCF — so the two slots have mutually exclusive
//! preconditions and the field leg has to be rebuilt on the `d/dk` side
//! first.
//!
//! What this module does instead is difference the ANALYTIC `ε∞` over strain,
//! so exactly one of the three derivatives is numerical. Every result therefore
//! carries [`Provenance::FiniteDifference`] with the coarsest step, exactly
//! as [`crate::elastic::piezo`] and the elastic constants ship, and the
//! report names it. It is a LABELLED first-increment observable, not a
//! production analytic value; design §15(e)'s type-level refusal
//! ([`Provenance::require_analytic`]) keeps it out of any higher-order
//! assembly.
//!
//! # What the symmetries here do and do not measure
//!
//! * `M_ijkl = M_jikl` (the FIRST pair) is a genuine measurement. `ε∞` is a
//!   second energy derivative and so symmetric by construction, but
//!   [`super::field::dielectric_response`] returns it UNSYMMETRIZED and
//!   reports [`super::field::DielectricResponse::epsilon_asymmetry`]; the difference
//!   quotient inherits that asymmetry, and
//!   [`Electrostriction::pair_symmetry`] is its size in `M`.
//! * `M_ijkl = M_ijlk` (the SECOND pair) is **exactly zero BY CONSTRUCTION**
//!   and is reported as such rather than asserted: the Voigt probe applies a
//!   SYMMETRIC `ε`, which cannot resolve the `kl`-antisymmetric part at all.
//!   That part is not "small" — it is the rigid-rotation response
//!   `δε∞ = [ω, ε∞]`, which is non-zero whenever `ε∞` is anisotropic. The
//!   measurement that makes the second-pair symmetry non-vacuous is therefore
//!   [`ElectrostrictionOptions::rotation_probe`]: an ANTISYMMETRIC
//!   deformation `ω` is applied and the response is compared with the
//!   commutator `[ω, ε∞]` it must equal
//!   ([`Electrostriction::rotation_residual`]). Passing that is the statement
//!   "the `kl` symmetrization discarded the rigid rotation and nothing else".
//!
//! # Scope and refusals (all BEFORE any SCF)
//!
//! Molecular input, a reduced-periodicity cell (slab / chain
//! [`crate::periodic::Periodicity`] mask), an open-shell state, a
//! non-positive or out-of-regime step and a zero replication are typed
//! refusals that name themselves. A BULK cell that happens to contain vacuum
//! (the LiH fixture of `tests/piezoelectric.rs`) is a 3-periodic lattice and
//! is accepted: `ε∞` there is that cell's own, which is exactly what the
//! gates compare.
//!
//! # Surfaces
//!
//! Wired on all three (design §11c): `--electrostriction`,
//! `gxtb_native.electrostriction`, `GxTB.get_electrostriction()`, with a
//! `features::feature_registry()` row. The `(F, F, ε)` object it measures is
//! ALSO the electric-field derivative of the piezoelectric tensor — see
//! [`crate::elastic::piezo_higher`], which carries that relation with every
//! convention factor written out and says plainly that it is one assembly
//! seen from two sides rather than two independent ones.

use std::collections::HashMap;

use crate::calculator::GxtbCalculator;
use crate::elastic::strained_molecule;
use crate::error::{GxtbError, Result};
use crate::features::ReportLog;
use crate::integrals::GeneratedScfOptions;
use crate::jet::richardson_arbitrated;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::Provenance;
use crate::response::strain_frame::{StrainBasis, VOIGT_PAIRS};

use super::report::dielectric_tensor_report;

/// The Voigt column names, in the order of
/// [`crate::response::strain_frame::VOIGT_PAIRS`].
pub const VOIGT_NAMES: [&str; 6] = ["xx", "yy", "zz", "yz", "xz", "xy"];

/// Classify ONE component's step-halving sequence into
/// [`ColumnDifference`] — the SINGLE implementation of the three-state
/// arbitration this crate's strain-difference routes share.
///
/// `sample(t)` must return the differentiated quantity at Voigt amplitude
/// `t`; `coarsest` is `h`; `d` is `[D_h, D_{h/2}, D_{h/4}]` already formed
/// from the same cached samples (passed in rather than recomputed so the
/// caller's cache is hit by bit-identical keys). `scale` is the GROUP's own
/// magnitude — the backstop that keeps a symmetry zero's round-off from being
/// promoted to a resolvable increment, and keeps a small-but-resolved group
/// from being called converged.
///
/// It lives here, beside the tensor that first needed it, and
/// [`crate::elastic::piezo_higher`] imports it rather than writing a second
/// copy: two step-halving classifiers that disagreed in their third state
/// would report a CONVERGED difference as a failed gate on one surface and
/// not the other.
///
/// # Errors
/// A non-finite central difference — the probes did not all produce a number,
/// which is a refusal and not a classification.
#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_step_halving(
    sample: impl Fn(f64) -> f64,
    coarsest: f64,
    d: [f64; 3],
    resolution_floor: f64,
    scale: f64,
    route: &str,
    label: &str,
    quantity: &str,
    log: &mut ReportLog,
) -> Result<ColumnDifference> {
    let [d_h, d_h2, d_h4] = d;
    if !(d_h.is_finite() && d_h2.is_finite() && d_h4.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "{route} {label}: a central difference is not finite (D_h {d_h:e}, D_h/2 \
             {d_h2:e}, D_h/4 {d_h4:e}); the {quantity} probes did not all produce a number"
        )));
    }
    // The classification is on the INCREMENT, not the value: what a
    // step-halving ratio needs is an `h²` signal that survives the solver's
    // own reproducibility, and a component whose successive differences
    // already agree has nothing left to arbitrate.
    let increment = (d_h2 - d_h4).abs();
    // RELATIVE to the difference's own size, with the GROUP's scale as the
    // backstop: an absolute backstop would call a small-but-perfectly-resolved
    // group "converged", and none at all would promote a symmetry zero's
    // round-off to a resolvable increment.
    let increment_scale = d_h4.abs().max(resolution_floor * scale);
    if increment <= resolution_floor * increment_scale {
        return Ok(ColumnDifference {
            d_h,
            d_h2,
            d_h4,
            value: d_h4,
            ratio: None,
            status: DifferenceStatus::Converged,
            spread: increment,
        });
    }
    // The audited arbitration of design §15(b), on the cached samples — not a
    // second copy of its window logic.
    Ok(match richardson_arbitrated(sample, coarsest) {
        Ok(estimate) => ColumnDifference {
            d_h: estimate.d_h,
            d_h2: estimate.d_h2,
            d_h4: estimate.d_h4,
            value: estimate.richardson,
            ratio: Some(estimate.ratio),
            status: DifferenceStatus::Arbitrated,
            spread: (estimate.richardson - estimate.d_h4).abs(),
        },
        Err(error) => {
            // A resolvable component whose ratio left the window is a REPORTED
            // defect, not a silent extrapolation: the finest difference is
            // kept and the reason is carried verbatim.
            log.warn(format!(
                "WARNING [{route}] {label} has a RESOLVABLE step-halving increment \
                 (|D_h/2 - D_h/4| = {increment:.3e} > floor {resolution_floor:.1e} x \
                 {increment_scale:.3e}) but failed the Richardson arbitration: {error}. \
                 {quantity} is not in its h^2 regime across this probe; the finest central \
                 difference D_h/4 is kept and the entry is marked Unarbitrated."
            ));
            let ratio = (d_h - d_h2) / (d_h2 - d_h4);
            ColumnDifference {
                d_h,
                d_h2,
                d_h4,
                value: d_h4,
                ratio: ratio.is_finite().then_some(ratio),
                status: DifferenceStatus::Unarbitrated,
                spread: increment,
            }
        }
    })
}

/// Which assembly [`electrostriction`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ElectrostrictionRoute {
    /// The production route: difference the ANALYTIC `ε∞` over strain, with
    /// the design §15(b) arbitration on every component. Exactly one of the
    /// three derivatives is numerical, and the result carries
    /// [`Provenance::FiniteDifference`].
    #[default]
    StrainDifferences,
    /// The `2n+1` assembly of the `(ε, F, F)` tuple — a TYPED REFUSAL
    /// ([`analytic_route_refusal`]) naming the two objects that are missing
    /// under PBC, not a silent fall-back to the difference route.
    Analytic,
}

impl ElectrostrictionRoute {
    /// The flag/keyword spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StrainDifferences => "strain-differences",
            Self::Analytic => "analytic",
        }
    }

    /// Parse the surface spelling.
    ///
    /// # Errors
    /// Any other word, named.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "strain-differences" => Ok(Self::StrainDifferences),
            "analytic" => Ok(Self::Analytic),
            other => Err(GxtbError::InvalidInput(format!(
                "invalid electrostriction route '{other}' (expected strain-differences or \
                 analytic)"
            ))),
        }
    }
}

/// The analytic `(ε, F, F)` assembly does not exist under PBC, and this names
/// exactly what is missing rather than falling back to the difference route.
///
/// design §13's row gives the tuple's second-order requirement as `−`: the
/// `2n+1` theorem needs only the FIRST-order responses `U^ε` and `U^F`. Both
/// of those exist in this crate — but not in a combination that can be
/// contracted, and the obstruction is structural rather than missing work:
///
/// * the analytic field slot is MOLECULAR-ONLY. Every entry point that solves
///   `U^F` from the dipole operator
///   (`response::raman::analytic_raman_applies`,
///   `response::hyperpolarizability`) refuses `molecule.cell().is_some()`,
///   because under PBC the uniform field is a `d/dk` perturbation (the periodic
///   electric-field response);
/// * the strain slot REQUIRES a cell: `elastic::strained_molecule` refuses a
///   molecule without one, since `ε` is defined by `A → A(1+ε)ᵀ`;
/// * and a finite applied field under PBC is refused at the SCF itself
///   (`integrals::state_generation`: "a uniform external field couples
///   through the position operator, which is ill-defined under PBC").
///
/// So the two slots have mutually exclusive preconditions, and the analytic
/// route needs the field leg rebuilt on the `d/dk` side: the strain
/// derivative of the Bloch field coupling `Ω(k) = CᴴX(k)C + iU^k` at fixed
/// density (`F^{(F ε)}_frozen` under PBC, whose `X(k)` is the ket-cell
/// position operator of `CONV-POS`, so its strain derivative mixes the cell
/// metric into the `∂_k` leg), together with a strain perturbation on the
/// same BvK k stack the field response is solved on.
pub fn analytic_route_refusal() -> GxtbError {
    GxtbError::NotImplemented {
        feature: "the ANALYTIC (eps, F, F) assembly of the electrostriction tensor. The 2n+1 \
                  theorem needs only U^eps and U^F, and both exist -- but not together: the \
                  analytic field slot is MOLECULAR-ONLY (response::raman and \
                  response::hyperpolarizability both refuse molecule.cell().is_some(), because \
                  under PBC the uniform field is a d/dk perturbation), the strain slot REQUIRES \
                  a cell (elastic::strained_molecule refuses a molecule without one), and a \
                  finite applied field under PBC is refused at the SCF itself. Missing, \
                  concretely: (i) F^(F eps)_frozen under PBC -- the strain derivative of the \
                  Bloch field coupling Omega(k) = C^H X(k) C + i U^k at fixed density, whose \
                  X(k) is the CONV-POS ket-cell position operator, so its strain derivative \
                  mixes the cell metric into the d/dk leg; and (ii) a STRAIN perturbation on \
                  the BvK k stack the field response is solved on (the crate's U^eps is the \
                  Gamma/supercell one). Use --electrostriction-route strain-differences, which \
                  differences the ANALYTIC eps_inf and is labelled FiniteDifference"
            .to_string(),
        stage: "the analytic electrostriction route (design §6, §13 row 'piezoelectric e / electrostriction'; the periodic \
                field leg is the periodic electric-field response)"
            .to_string(),
    }
}

/// Options of [`electrostriction`].
#[derive(Clone, Debug)]
pub struct ElectrostrictionOptions {
    /// Which assembly to run. The analytic one is a typed refusal that names
    /// what is missing ([`analytic_route_refusal`]).
    pub route: ElectrostrictionRoute,
    /// The BvK torus every `ε∞` is solved on. `ε∞` converges to its dense-`k`
    /// limit IN THIS NUMBER (`DielectricReport::replication`), so the same
    /// torus is used for the reference and for every strained probe and it
    /// travels with the result.
    pub replication: [usize; 3],
    /// The COARSEST central-difference Voigt amplitude. The arbitration also
    /// evaluates `h/2` and `h/4`, so a column costs six `ε∞` solves.
    /// Default `4e-3`.
    pub strain_step: f64,
    /// `CONV-VOIGT`: the shear amplitude convention, shared with `C`, `Λ` and
    /// the piezoelectric tensor.
    pub basis: StrainBasis,
    /// Which Voigt columns to probe (`xx yy zz yz xz xy`). A column left out
    /// costs nothing and stays zero in both [`Electrostriction::voigt`] and
    /// [`Electrostriction::tensor`], and is named in
    /// [`Electrostriction::probed`]. Default: all six.
    pub columns: [bool; 6],
    /// The RELATIVE size the finest step-halving INCREMENT
    /// `|D_{h/2} − D_{h/4}|` must exceed, against `|D_{h/4}|`, for the
    /// component to be arbitrated at all.
    ///
    /// This is a statement about the increments, not about the value: a
    /// component whose successive central differences already agree to the
    /// solver's own reproducibility has CONVERGED, and a step-halving ratio
    /// built from what is left is round-off over round-off. Such a component
    /// is classified [`DifferenceStatus::Converged`] — a pass — rather than
    /// reported as a failed arbitration. Default `1e-5`.
    pub resolution_floor: f64,
    /// Run the ROTATION identity on this Voigt SHEAR column (`3 = yz`,
    /// `4 = xz`, `5 = xy`): apply the ANTISYMMETRIC deformation of that index
    /// pair and compare the `ε∞` response against the commutator `[ω, ε∞]`.
    /// Two extra `ε∞` solves. This is the measurement that makes the
    /// `M_ijkl = M_ijlk` symmetry non-vacuous (module docs). Default
    /// [`None`].
    pub rotation_probe: Option<usize>,
    /// The `d/dk` field-response solver every `ε∞` runs on.
    pub solver: ResponseSolverConfig,
}

impl Default for ElectrostrictionOptions {
    fn default() -> Self {
        Self {
            route: ElectrostrictionRoute::StrainDifferences,
            replication: [2, 2, 2],
            strain_step: 4.0e-3,
            basis: StrainBasis::Engineering,
            columns: [true; 6],
            resolution_floor: 1.0e-5,
            rotation_probe: None,
            solver: ResponseSolverConfig::default(),
        }
    }
}

/// What the step-halving sequence of one component turned out to be.
///
/// Three states, not two, because "no ratio" has two completely different
/// meanings and collapsing them would report a CONVERGED difference as a
/// failed gate (and vice versa).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DifferenceStatus {
    /// The increments were resolvable and the design §15(b) ratio landed inside
    /// `[3.5, 4.5]`: the difference is in its `h²` regime and the value is the
    /// Richardson extrapolation.
    Arbitrated,
    /// The finest increment `|D_{h/2} − D_{h/4}|` was at or below
    /// [`ElectrostrictionOptions::resolution_floor`]: the central difference
    /// has already converged, there is no `h²` signal left to arbitrate, and
    /// the value is `D_{h/4}`. A PASS.
    Converged,
    /// The increments were resolvable but the ratio left the window: the
    /// difference is NOT in its `h²` regime (a step outside the linear
    /// response, a discontinuity of `ε∞` across the probe, a near-degenerate
    /// response). The value falls back to `D_{h/4}` and the reason is carried
    /// in [`Electrostriction::warnings`]. This is a DEFECT to report, never a
    /// number to quote.
    Unarbitrated,
}

/// The step-halving record of ONE component of ONE Voigt column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnDifference {
    /// Central difference at the coarsest step.
    pub d_h: f64,
    /// Central difference at `h/2`.
    pub d_h2: f64,
    /// Central difference at `h/4`.
    pub d_h4: f64,
    /// The value kept: the Richardson extrapolation `(4 D_{h/2} − D_h)/3`
    /// when the component was resolvable, otherwise `D_{h/4}`.
    pub value: f64,
    /// `(D_h − D_{h/2}) / (D_{h/2} − D_{h/4})`, the design §15(b) arbitration
    /// ratio. [`None`] exactly when [`Self::status`] is
    /// [`DifferenceStatus::Converged`] — a ratio of round-off over round-off is
    /// not evidence and is not reported as if it were. An
    /// [`DifferenceStatus::Unarbitrated`] component DOES carry its ratio,
    /// because the number is the diagnosis.
    pub ratio: Option<f64>,
    /// How this component's sequence was classified.
    pub status: DifferenceStatus,
    /// `|value − D_{h/4}|`: how far the extrapolation moved the finest
    /// difference. The honest error bar of this entry.
    pub spread: f64,
}

/// The electrostriction tensor of one primitive cell, design §13 row
/// "piezoelectric e / electrostriction" — an EXPLICIT finite-difference first
/// increment (module docs).
#[derive(Clone, Debug)]
pub struct Electrostriction {
    /// `M_ijkl = (1/4π) ∂ε∞_ij/∂ε_kl`, dimensionless, indexed
    /// `[i][j][k][l]`. Expanded from [`Self::voigt`] by the `CONV-VOIGT`
    /// amplitude map; the `kl` pair is filled symmetrically, which is a
    /// property of the symmetric strain probe and NOT a measurement (module
    /// docs, and [`Self::rotation_residual`]).
    pub tensor: [[[[f64; 3]; 3]; 3]; 3],
    /// What was actually differenced: `(1/4π) ∂ε∞_ij/∂v_I` per Voigt column
    /// `I`, indexed `[i][j][I]`.
    pub voigt: [[[f64; 6]; 3]; 3],
    /// The full step-halving record behind every entry of [`Self::voigt`].
    pub differences: [[[Option<ColumnDifference>; 6]; 3]; 3],
    /// `ε∞` of the UNSTRAINED cell, unsymmetrized.
    pub reference_epsilon: [[f64; 3]; 3],
    /// `max |ε∞ − ε∞ᵀ|` of the unstrained cell.
    pub reference_asymmetry: f64,
    /// Largest `|ε∞ − ε∞ᵀ|` over every probe geometry — the input to
    /// [`Self::pair_symmetry`].
    pub probe_asymmetry: f64,
    /// `max_{ijkl} |M_ijkl − M_jikl|` on the UNSYMMETRIZED tensor: the
    /// first-pair symmetry, measured.
    pub pair_symmetry: f64,
    /// `max_{ijkl} |M_ijkl − M_ijlk|`. **Exactly `0.0` by construction** —
    /// see the module docs; the non-vacuous partner is
    /// [`Self::rotation_residual`].
    pub minor_symmetry: f64,
    /// `max |M|` over the probed columns.
    pub max_abs: f64,
    /// The rotation identity, when [`ElectrostrictionOptions::rotation_probe`]
    /// was set: `max |(dε∞/dω)_ij − [ω, ε∞]_ij|` with `ω` the unit
    /// antisymmetric deformation of the probed index pair, beside the size
    /// `max |[ω, ε∞]|` of the commutator it is compared with (a residual is
    /// only evidence next to the scale it sits on).
    pub rotation_residual: Option<(f64, f64)>,
    /// Which Voigt columns were probed.
    pub probed: [bool; 6],
    /// Which assembly produced this tensor — echoed so the number can never
    /// be quoted without it.
    pub route: ElectrostrictionRoute,
    /// Primitive cell volume of the UNSTRAINED cell (bohr³).
    pub volume: f64,
    /// The BvK torus every `ε∞` ran on.
    pub replication: [usize; 3],
    /// The coarsest step differenced.
    pub strain_step: f64,
    /// `CONV-VOIGT` of every column.
    pub basis: StrainBasis,
    /// The floor below which a component was left unarbitrated.
    pub resolution_floor: f64,
    /// Every SCF and every field solve behind this tensor converged.
    pub converged: bool,
    /// Every `WARNING [...]` line of the ingredients, verbatim.
    pub warnings: Vec<String>,
    /// [`Provenance::FiniteDifference`] with [`Self::strain_step`] when
    /// `converged`; [`Provenance::Unconverged`] otherwise.
    pub provenance: Provenance,
    /// Every line a report surface would print, in order.
    pub messages: Vec<String>,
}

impl Electrostriction {
    /// `A_ijkl = (1/V) ∂α^cell_ij/∂ε_kl`, the fixed-volume POLARIZABILITY
    /// convention, by the exact relation (E.2) of the module docs.
    ///
    /// Provided so a caller comparing against a source that uses that
    /// convention converts with the crate's own algebra rather than guessing
    /// the trace term.
    pub fn polarizability_convention(&self) -> [[[[f64; 3]; 3]; 3]; 3] {
        let mut out = self.tensor;
        for i in 0..3 {
            for j in 0..3 {
                let chi = (self.reference_epsilon[i][j] - if i == j { 1.0 } else { 0.0 })
                    / (4.0 * std::f64::consts::PI);
                for k in 0..3 {
                    out[i][j][k][k] += chi;
                }
            }
        }
        out
    }

    /// The step-halving ratio window over the ARBITRATED components of one
    /// Voigt column, as `(min, max)`; [`None`] when the column was not probed
    /// or carried no arbitrated component.
    pub fn column_ratio_window(&self, column: usize) -> Option<(f64, f64)> {
        let mut window: Option<(f64, f64)> = None;
        for i in 0..3 {
            for j in 0..3 {
                let Some(entry) = self.differences[i][j].get(column)?.as_ref() else {
                    continue;
                };
                if entry.status != DifferenceStatus::Arbitrated {
                    continue;
                }
                let Some(ratio) = entry.ratio else { continue };
                window = Some(match window {
                    None => (ratio, ratio),
                    Some((lo, hi)) => (lo.min(ratio), hi.max(ratio)),
                });
            }
        }
        window
    }

    /// Largest [`ColumnDifference::spread`] over the ARBITRATED components of
    /// one Voigt column: the extrapolation's own error bar for that column.
    pub fn column_spread(&self, column: usize) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                if let Some(Some(entry)) = self.differences[i][j].get(column)
                    && entry.status == DifferenceStatus::Arbitrated
                {
                    worst = worst.max(entry.spread);
                }
            }
        }
        worst
    }

    /// `(arbitrated, converged, unarbitrated)` over every probed component.
    ///
    /// A non-zero third entry is the only one that is a defect; the second is
    /// a difference that has already converged.
    pub fn status_counts(&self) -> (usize, usize, usize) {
        let mut counts = (0usize, 0usize, 0usize);
        for i in 0..3 {
            for j in 0..3 {
                for column in 0..6 {
                    let Some(entry) = self.differences[i][j][column].as_ref() else {
                        continue;
                    };
                    match entry.status {
                        DifferenceStatus::Arbitrated => counts.0 += 1,
                        DifferenceStatus::Converged => counts.1 += 1,
                        DifferenceStatus::Unarbitrated => counts.2 += 1,
                    }
                }
            }
        }
        counts
    }

    /// Refuse to be consumed when any ingredient did not converge
    /// (design §2.2).
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] naming the warnings when `converged` is
    /// false.
    pub fn require_converged(&self) -> Result<()> {
        if self.converged {
            Ok(())
        } else {
            Err(GxtbError::InvalidInput(format!(
                "the electrostriction tensor was built from an unconverged ingredient: {}",
                self.warnings.join(" | ")
            )))
        }
    }
}

/// `ε∞` of one geometry, plus its unsymmetrized asymmetry.
struct Probe {
    epsilon: [[f64; 3]; 3],
    asymmetry: f64,
    converged: bool,
    warnings: Vec<String>,
    provenance: Provenance,
}

/// Run one `ε∞` at a deformation `1+e` applied to `primitive`.
fn probe_at(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ElectrostrictionOptions,
    deformation: &[[f64; 3]; 3],
) -> Result<Probe> {
    let strained = strained_molecule(primitive, deformation)?;
    let report = dielectric_tensor_report(
        calculator,
        &strained,
        scf_options,
        options.replication,
        &options.solver,
    )?;
    Ok(Probe {
        epsilon: report.response.epsilon_infinity,
        asymmetry: report.asymmetry,
        converged: report.converged,
        warnings: report.warnings,
        provenance: report.provenance,
    })
}

/// The strain tensor of Voigt column `component` at amplitude `t`, in
/// `basis`.
fn voigt_deformation(basis: StrainBasis, component: usize, t: f64) -> Result<[[f64; 3]; 3]> {
    crate::elastic::voigt_strain_in(basis, component, t)
}

/// The unit ANTISYMMETRIC deformation of the index pair of Voigt shear
/// column `component`: `ω_kl = +1`, `ω_lk = −1`.
fn rotation_deformation(component: usize) -> Result<[[f64; 3]; 3]> {
    let (k, l) = VOIGT_PAIRS.get(component).copied().ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "electrostriction rotation probe: Voigt column {component} does not exist \
             (0..=5, of which 3..=5 are the shears)"
        ))
    })?;
    if k == l {
        return Err(GxtbError::InvalidInput(format!(
            "electrostriction rotation probe: Voigt column {component} ({}) is a NORMAL \
             component, whose index pair has no antisymmetric part; use a shear column \
             (3 = yz, 4 = xz, 5 = xy)",
            VOIGT_NAMES[component]
        )));
    }
    let mut omega = [[0.0; 3]; 3];
    omega[k][l] = 1.0;
    omega[l][k] = -1.0;
    Ok(omega)
}

/// The electrostriction tensor `M_ijkl = (1/4π) ∂ε∞_ij/∂ε_kl` of `primitive`
/// (module docs for the convention and for what the symmetries measure).
///
/// Six `ε∞` solves per requested Voigt column (`±h`, `±h/2`, `±h/4`), one for
/// the unstrained reference, and two more when
/// [`ElectrostrictionOptions::rotation_probe`] is set.
///
/// # Errors
/// Typed refusals, all before any SCF: molecular input (no cell); a
/// reduced-periodicity cell (slab or chain); a
/// non-finite / non-positive / out-of-regime strain step; a zero replication;
/// no column requested; a [`ElectrostrictionOptions::rotation_probe`] that is
/// not a shear column. Then any SCF or field-solve failure, propagated.
pub fn electrostriction(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ElectrostrictionOptions,
) -> Result<Electrostriction> {
    // ---- Refusals, before anything is computed --------------------------
    // The route first: an analytic request is refused BY NAME before any SCF,
    // never silently served by the difference route.
    if options.route == ElectrostrictionRoute::Analytic {
        return Err(analytic_route_refusal());
    }
    let cell = primitive.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the electrostriction tensor requires periodic input (a cell): it is the strain \
             derivative of the crystal's dielectric tensor, and a molecule has neither a \
             cell to strain nor the 1/V normalization eps_inf is defined by"
                .to_string(),
        )
    })?;
    crate::periodic::reduced::require_bulk(cell, "the electrostriction tensor")?;
    // The dielectric report dispatches on the converged reference of each
    // geometry, including the coupled collinear response. Its occupation and
    // stability checks must apply at all stencil points.
    let h = options.strain_step;
    if !(h.is_finite() && h > 0.0 && h < 0.1) {
        return Err(GxtbError::InvalidInput(format!(
            "electrostriction strain step must satisfy 0 < h < 0.1 (linear-response FD \
             regime), got {h}"
        )));
    }
    if options.replication.contains(&0) {
        return Err(GxtbError::InvalidInput(format!(
            "the electrostriction tensor's BvK replication must be positive in every \
             direction, got {:?}",
            options.replication
        )));
    }
    if !options.columns.iter().any(|keep| *keep) {
        return Err(GxtbError::InvalidInput(
            "electrostriction: no Voigt column requested, so there is nothing to \
             differentiate (columns are xx yy zz yz xz xy)"
                .to_string(),
        ));
    }
    if !(options.resolution_floor.is_finite() && options.resolution_floor > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "electrostriction resolution floor must be finite and positive, got {}",
            options.resolution_floor
        )));
    }
    if let Some(component) = options.rotation_probe {
        // Validated here so a bad request costs no SCF at all.
        rotation_deformation(component)?;
    }

    let mut log = ReportLog::new();
    let mut converged = true;
    let mut warnings: Vec<String> = Vec::new();
    let mut worst_unconverged: Option<(f64, usize)> = None;
    let mut absorb = |label: &str, probe: &Probe| {
        converged &= probe.converged;
        for line in &probe.warnings {
            if !warnings.iter().any(|kept| kept.ends_with(line.as_str())) {
                warnings.push(format!("[{label}] {line}"));
            }
        }
        if let Provenance::Unconverged {
            residual,
            iterations,
        } = probe.provenance
        {
            let worse = match worst_unconverged {
                None => true,
                Some((worst, _)) => residual > worst,
            };
            if worse {
                worst_unconverged = Some((residual, iterations));
            }
        }
    };

    // ---- Reference -------------------------------------------------------
    let volume = cell.volume();
    let reference = probe_at(calculator, primitive, scf_options, options, &[[0.0; 3]; 3])?;
    absorb("reference", &reference);
    let reference_epsilon = reference.epsilon;
    let reference_asymmetry = reference.asymmetry;
    let mut probe_asymmetry = reference_asymmetry;

    // ---- The six strain probes per column --------------------------------
    let four_pi = 4.0 * std::f64::consts::PI;
    let mut voigt = [[[0.0_f64; 6]; 3]; 3];
    let mut differences: [[[Option<ColumnDifference>; 6]; 3]; 3] = Default::default();
    let mut probed = [false; 6];
    for component in 0..6 {
        if !options.columns[component] {
            continue;
        }
        // The SAME arithmetic `richardson_arbitrated` uses to form its
        // arguments, so the cache below is hit by bit-identical keys rather
        // than by a tolerance.
        let steps = [h, 0.5 * h, 0.25 * h];
        let mut samples: HashMap<u64, [[f64; 3]; 3]> = HashMap::new();
        for step in steps {
            for t in [step, -step] {
                let deformation = voigt_deformation(options.basis, component, t)?;
                let probe = probe_at(calculator, primitive, scf_options, options, &deformation)?;
                absorb(
                    &format!(
                        "column {} ({}) t={t:+.3e}",
                        component + 1,
                        VOIGT_NAMES[component]
                    ),
                    &probe,
                );
                probe_asymmetry = probe_asymmetry.max(probe.asymmetry);
                samples.insert(t.to_bits(), probe.epsilon);
            }
        }
        probed[component] = true;
        // TWO passes over the nine components. The first only measures, so the
        // second can classify against the COLUMN's own scale: a component that
        // is zero by symmetry (`ε∞_xy` of a cubic crystal under a normal
        // strain, measured at `|D| ~ 1e-11` beside a diagonal of `1e2`) has no
        // `h²` signal to arbitrate and no value to gate, and calling it a
        // failed arbitration would bury the real ones under two dozen
        // round-off reports.
        let mut raw = [[[0.0_f64; 3]; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let sample = |t: f64| -> f64 {
                    samples
                        .get(&t.to_bits())
                        .map_or(f64::NAN, |epsilon| epsilon[i][j] / four_pi)
                };
                let central = |step: f64| (sample(step) - sample(-step)) / (2.0 * step);
                for (slot, step) in steps.iter().enumerate() {
                    raw[slot][i][j] = central(*step);
                }
            }
        }
        let column_scale = raw[2]
            .iter()
            .flatten()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        for i in 0..3 {
            for j in 0..3 {
                // `(1/4π) ε∞_ij` as a function of the Voigt amplitude, read
                // from the cache the six solves above filled.
                let sample = |t: f64| -> f64 {
                    samples
                        .get(&t.to_bits())
                        .map_or(f64::NAN, |epsilon| epsilon[i][j] / four_pi)
                };
                let record = classify_step_halving(
                    sample,
                    steps[0],
                    [raw[0][i][j], raw[1][i][j], raw[2][i][j]],
                    options.resolution_floor,
                    column_scale,
                    "electrostriction",
                    &format!(
                        "column {} ({}) component ({i},{j})",
                        component + 1,
                        VOIGT_NAMES[component]
                    ),
                    "eps_inf",
                    &mut log,
                )?;
                voigt[i][j][component] = record.value;
                differences[i][j][component] = Some(record);
            }
        }
    }

    // ---- Expand the Voigt columns into M_ijkl ----------------------------
    //
    // Column `I = (k,l)` applies `ε_kk = v_I` (normal) or
    // `ε_kl = ε_lk = w_I v_I` (shear, `w_I` the CONV-VOIGT shear weight), so
    // `∂χ_ij/∂v_I` is `M_ijkk` on a normal column and `2 w_I M_ijkl` on a
    // shear one. The `kl` pair is filled symmetrically; that is the
    // construction, not a measurement (module docs).
    let mut tensor = [[[[0.0_f64; 3]; 3]; 3]; 3];
    for (component, &(k, l)) in VOIGT_PAIRS.iter().enumerate() {
        if !probed[component] {
            continue;
        }
        let weight = options.basis.shear_weight(component)?;
        for i in 0..3 {
            for j in 0..3 {
                if k == l {
                    tensor[i][j][k][k] = voigt[i][j][component];
                } else {
                    let half = voigt[i][j][component] / (2.0 * weight);
                    tensor[i][j][k][l] = half;
                    tensor[i][j][l][k] = half;
                }
            }
        }
    }

    // ---- The measured symmetries -----------------------------------------
    let mut pair_symmetry = 0.0_f64;
    let mut minor_symmetry = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                for l in 0..3 {
                    pair_symmetry =
                        pair_symmetry.max((tensor[i][j][k][l] - tensor[j][i][k][l]).abs());
                    minor_symmetry =
                        minor_symmetry.max((tensor[i][j][k][l] - tensor[i][j][l][k]).abs());
                    max_abs = max_abs.max(tensor[i][j][k][l].abs());
                }
            }
        }
    }

    // ---- The rotation identity (the non-vacuous partner) ------------------
    let mut rotation_residual = None;
    if let Some(component) = options.rotation_probe {
        let omega = rotation_deformation(component)?;
        let mut response = [[0.0_f64; 3]; 3];
        for sign in [1.0_f64, -1.0_f64] {
            let mut deformation = omega;
            for row in deformation.iter_mut() {
                for value in row.iter_mut() {
                    *value *= sign * h;
                }
            }
            let probe = probe_at(calculator, primitive, scf_options, options, &deformation)?;
            absorb(
                &format!("rotation {} sign {sign:+.0}", VOIGT_NAMES[component]),
                &probe,
            );
            probe_asymmetry = probe_asymmetry.max(probe.asymmetry);
            for i in 0..3 {
                for j in 0..3 {
                    response[i][j] += sign * probe.epsilon[i][j] / (2.0 * h);
                }
            }
        }
        // `δε∞ = ω ε∞ + ε∞ ωᵀ = [ω, ε∞]` for antisymmetric `ω`.
        let mut commutator = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut value = 0.0;
                for a in 0..3 {
                    value += omega[i][a] * reference_epsilon[a][j]
                        - reference_epsilon[i][a] * omega[a][j];
                }
                commutator[i][j] = value;
            }
        }
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                worst = worst.max((response[i][j] - commutator[i][j]).abs());
                scale = scale.max(commutator[i][j].abs());
            }
        }
        rotation_residual = Some((worst, scale));
    }

    // ---- Report -----------------------------------------------------------
    log.say(String::new());
    log.say(format!(
        "Electrostriction M_ijkl = (1/4pi) d(eps_inf)_ij/d(strain)_kl on a {}x{}x{} BvK torus \
         (CONV-VOIGT {:?}, FINITE DIFFERENCE of the periodic electric-field response eps_inf)",
        options.replication[0], options.replication[1], options.replication[2], options.basis
    ));
    log.say(format!(
        "  cell volume {volume:.6} bohr^3, coarsest step {h:.3e}, resolution floor {:.1e}",
        options.resolution_floor
    ));
    log.say(format!(
        "  reference eps_inf diag ({:.6}, {:.6}, {:.6}), |eps - eps^T| {reference_asymmetry:.3e}, \
         worst over probes {probe_asymmetry:.3e}",
        reference_epsilon[0][0], reference_epsilon[1][1], reference_epsilon[2][2]
    ));
    for component in 0..6 {
        if !probed[component] {
            continue;
        }
        let mut line = format!(
            "  column {} ({}) dM/dv:",
            component + 1,
            VOIGT_NAMES[component]
        );
        for i in 0..3 {
            for j in 0..3 {
                line.push_str(&format!(" {:>11.6}", voigt[i][j][component]));
            }
        }
        log.say(line);
        let mut window: Option<(f64, f64)> = None;
        let mut spread = 0.0_f64;
        let mut counts = (0usize, 0usize, 0usize);
        for i in 0..3 {
            for j in 0..3 {
                let Some(entry) = differences[i][j][component].as_ref() else {
                    continue;
                };
                match entry.status {
                    DifferenceStatus::Arbitrated => {
                        counts.0 += 1;
                        spread = spread.max(entry.spread);
                        if let Some(ratio) = entry.ratio {
                            window = Some(match window {
                                None => (ratio, ratio),
                                Some((lo, hi)) => (lo.min(ratio), hi.max(ratio)),
                            });
                        }
                    }
                    DifferenceStatus::Converged => counts.1 += 1,
                    DifferenceStatus::Unarbitrated => counts.2 += 1,
                }
            }
        }
        match window {
            Some((lo, hi)) => log.say(format!(
                "    {} arbitrated (ratio in [{lo:.4}, {hi:.4}], extrapolation spread \
                 {spread:.3e}), {} already converged, {} UNARBITRATED",
                counts.0, counts.1, counts.2
            )),
            None => log.say(format!(
                "    0 arbitrated, {} already converged, {} UNARBITRATED — no h^2 signal to \
                 extrapolate, every entry keeps D_h/4",
                counts.1, counts.2
            )),
        }
    }
    log.say(format!(
        "  max |M| {max_abs:.6}; first-pair symmetry |M_ijkl - M_jikl| {pair_symmetry:.3e} \
         (MEASURED, from the unsymmetrized eps_inf)"
    ));
    log.say(format!(
        "  second-pair |M_ijkl - M_ijlk| {minor_symmetry:.3e} — BY CONSTRUCTION, not a \
         measurement: a symmetric Voigt strain cannot resolve the kl-antisymmetric part"
    ));
    match rotation_residual {
        Some((residual, scale)) => log.say(format!(
            "  rotation identity d(eps_inf)/d(omega) = [omega, eps_inf]: residual \
             {residual:.3e} on a commutator of size {scale:.3e} — this is what makes the \
             second-pair symmetry non-vacuous"
        )),
        None => log.say(
            "  rotation identity NOT run (ElectrostrictionOptions::rotation_probe is None), \
             so the second-pair symmetry above is unbacked by a measurement"
                .to_string(),
        ),
    }
    let provenance = if converged {
        Provenance::FiniteDifference { step: h }
    } else {
        let (residual, iterations) = worst_unconverged.unwrap_or((f64::INFINITY, 0));
        Provenance::Unconverged {
            residual,
            iterations,
        }
    };
    log.say(format!(
        "  converged {converged}, provenance {provenance:?} — design §13 FIRST INCREMENT: this \
         is the strain FD of the analytic eps_inf; the analytic (eps,F,F) route is design §7's \
         U^(epsF) with §4's U^(FF) and is not implemented"
    ));
    for line in &warnings {
        log.warn(line.clone());
    }
    let (messages, log_warnings) = log.into_parts();
    Ok(Electrostriction {
        tensor,
        voigt,
        differences,
        reference_epsilon,
        reference_asymmetry,
        probe_asymmetry,
        pair_symmetry,
        minor_symmetry,
        max_abs,
        rotation_residual,
        probed,
        route: options.route,
        volume,
        replication: options.replication,
        strain_step: h,
        basis: options.basis,
        resolution_floor: options.resolution_floor,
        converged,
        warnings: log_warnings,
        provenance,
        messages,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::{Lattice, Periodicity};

    fn hydrogen(cell: Option<Lattice>, multiplicity: u8) -> Molecule {
        let atoms = vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.4, 0.0, 0.0],
            },
        ];
        let molecule =
            Molecule::with_charge_and_multiplicity(atoms, 0, multiplicity).expect("molecule");
        match cell {
            Some(cell) => molecule.with_cell(cell),
            None => molecule,
        }
    }

    /// Every refusal is taken BEFORE an SCF, so the test needs no parameter
    /// tree for the ones that fire on the input alone.
    #[test]
    fn the_input_refusals_name_themselves_and_cost_no_scf() {
        let store = ParameterStore::from_path("data/parameters")
            .expect("parameters: a test that returns early when they are missing asserts nothing");
        let calculator = GxtbCalculator::new(store);
        let scf = GeneratedScfOptions::default();
        let bulk = Lattice::new([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]])
            .expect("bulk lattice");

        let err = electrostriction(
            &calculator,
            &hydrogen(None, 1),
            &scf,
            &ElectrostrictionOptions::default(),
        )
        .expect_err("a molecule was accepted");
        assert!(err.to_string().contains("periodic input"), "{err}");

        let slab = hydrogen(
            Some(
                Lattice::with_periodicity(
                    [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 20.0]],
                    Periodicity::new([true, true, false]).expect("slab mask"),
                )
                .expect("slab lattice"),
            ),
            1,
        );
        let err = electrostriction(
            &calculator,
            &slab,
            &scf,
            &ElectrostrictionOptions::default(),
        )
        .expect_err("a slab was accepted");
        assert!(
            matches!(err, GxtbError::NotImplemented { .. }),
            "a slab must be a typed NotImplemented refusal, got {err}"
        );

        for (options, needle) in [
            (
                ElectrostrictionOptions {
                    strain_step: 0.0,
                    ..ElectrostrictionOptions::default()
                },
                "strain step",
            ),
            (
                ElectrostrictionOptions {
                    replication: [1, 0, 1],
                    ..ElectrostrictionOptions::default()
                },
                "positive in every direction",
            ),
            (
                ElectrostrictionOptions {
                    columns: [false; 6],
                    ..ElectrostrictionOptions::default()
                },
                "no Voigt column requested",
            ),
            (
                ElectrostrictionOptions {
                    resolution_floor: -1.0,
                    ..ElectrostrictionOptions::default()
                },
                "resolution floor",
            ),
            (
                ElectrostrictionOptions {
                    rotation_probe: Some(0),
                    ..ElectrostrictionOptions::default()
                },
                "NORMAL component",
            ),
        ] {
            let err = electrostriction(
                &calculator,
                &hydrogen(Some(bulk.clone()), 1),
                &scf,
                &options,
            )
            .expect_err("an invalid option was accepted");
            assert!(err.to_string().contains(needle), "{needle}: {err}");
        }
    }

    /// The antisymmetric probe of a shear column is exactly `ω_kl = +1`,
    /// `ω_lk = −1`, and a normal column has none.
    #[test]
    fn the_rotation_probe_is_the_antisymmetric_unit_of_its_index_pair() {
        let omega = rotation_deformation(5).expect("xy is a shear column");
        assert_eq!(omega[0][1], 1.0);
        assert_eq!(omega[1][0], -1.0);
        assert_eq!(omega[2][2], 0.0);
        for component in 0..3 {
            assert!(rotation_deformation(component).is_err());
        }
        assert!(rotation_deformation(6).is_err());
    }
}
