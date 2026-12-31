// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic CUBIC force constants (finite-difference cubic force constants): the three-phonon input
//! `Φ⁽³⁾(0κβ; Δ'κ'β'; Δ''κ''β'')` from central differences of the ANALYTIC
//! BvK supercell Hessian over home-cell displacements.
//!
//! # Route and cost (said out loud)
//!
//! One displaced supercell geometry costs one full analytic Hessian, and the
//! home-cell columns suffice by lattice translation symmetry (displacing the
//! `T` image of κ gives the `Δ → Δ − T` relabeling of the home column), so
//! the full tensor costs `2 × 3·nat_prim` supercell Hessians — the same
//! semi-analytic grade as the molecular `--anharm` route (analytic second
//! derivative, FD third), and the plan's designated form until the
//! fully-analytic `2n+1` third derivative lands. The no-production-FD
//! ledger carries this as a B-class item (needs new response theory), not a
//! silent omission.
//!
//! # Conventions
//!
//! - `constants[c][i][j]` with `c = 3κ+β` a HOME-cell displacement
//!   coordinate and `(i, j)` supercell DOF in the cell-major layout of
//!   [`super::supercell::Supercell`] — i.e. `∂³E/∂u_{0κβ}∂u_i∂u_j` in
//!   Eh/bohr³.
//! - The tightened phonon SCF tolerances apply to every displaced Hessian
//!   (the same reason as [`super::dynmat`]: a loose SCF feeds its residual
//!   straight through the CPHF fixed point).
//! - Symmetry in `(i, j)` is inherited from each analytic Hessian
//!   (symmetric by construction); the FIRST-index permutation
//!   `Φ(c; i, j) = Φ(i; c, j)` (equality of mixed partials across the FD
//!   and analytic directions) is NOT imposed — the home-block permutation
//!   residual is measured and returned, and the gates assert on it. That
//!   makes this tensor an integrability check on the analytic Hessian
//!   itself, the same design as the elastic Maxwell gates.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::phonon::probe::{
    DisplacementProbe, IntegrabilityCoverage, SupercellDisplacements, acoustic_residual,
    integrability_coverage,
};
use crate::response::cubic_force::{
    AnalyticCubicForceConstants, AnalyticCubicOptions, PERMUTATION_TOLERANCE,
    TRANSLATION_TOLERANCE, analytic_cubic_force_constants_home,
};
use crate::response::perturbation::Provenance;

/// Default displacement (bohr) for the Hessian central difference — the
/// molecular anharmonic track's Cartesian-scale choice: large enough that
/// the ~1e-8-level Hessian CG floor divided by `2h` stays ~1e-6 Eh/bohr³,
/// small enough that the O(h²) quartic truncation stays comparable.
pub const DEFAULT_CUBIC_STEP: f64 = 5.0e-3;

/// How many strictly ordered triples the analytic route re-assembles in a
/// second slot order when the caller asks for none: the permutation
/// asymmetry is the analytic tensor's only measured mixed-partial identity
/// (the Hessian-difference route measures it on every home pair), so the
/// report never lets it go unmeasured.
pub const DEFAULT_PERMUTATION_SAMPLES: usize = 8;

/// Which route produced a [`CubicForceConstants`] tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CubicRoute {
    /// The analytic `2n+1` tensor of [`crate::response::cubic_force`] on the
    /// BvK supercell — `3N` CPHF solves and one order-3 frozen functional per
    /// unordered triple, no displacement step (the production default for a
    /// closed-shell cell).
    Analytic,
    /// Central differences of the analytic supercell Hessian over the
    /// home-cell coordinates, `2·3·N_primitive` Hessians (the route the
    /// analytic one supersedes; kept as the cross gate, design §15(a)).
    HessianDifferences {
        /// The displacement (bohr).
        step: f64,
    },
}

impl CubicRoute {
    /// A one-line description for reports.
    pub fn label(self) -> String {
        match self {
            Self::Analytic => "analytic (2n+1 on the BvK supercell, no displacement)".to_string(),
            Self::HessianDifferences { step } => {
                format!(
                    "central differences of the analytic supercell Hessian, step {step:.1e} bohr"
                )
            }
        }
    }

    /// The displacement of the Hessian-difference route, `None` for the
    /// analytic one.
    pub fn step(self) -> Option<f64> {
        match self {
            Self::Analytic => None,
            Self::HessianDifferences { step } => Some(step),
        }
    }
}

/// Result of [`periodic_cubic_force_constants`].
pub struct CubicForceConstants {
    /// `∂³E/∂u_{0κβ}∂u_i∂u_j` (Eh/bohr³): `constants[3κ+β]` is a symmetric
    /// `3N_super × 3N_super` matrix.
    pub constants: Vec<Matrix>,
    /// Atoms in the primitive cell.
    pub primitive_atoms: usize,
    /// BvK replication the supercell DOF live on.
    pub replication: [usize; 3],
    /// Worst `|Φ(c; c', j) − Φ(c'; c, j)|` over home-block index pairs
    /// (Eh/bohr³) — the mixed-partial (integrability) residual between the
    /// FD direction and the analytic Hessian directions. FD-floor sized when
    /// the analytic Hessian is consistent.
    pub permutation_residual: f64,
    /// Whether EVERY displaced Hessian's response solve converged (design §2.2).
    /// One unconverged displacement makes the whole tensor unconverged: the
    /// central difference mixes the two sides, so a stalled solve on either
    /// contaminates every constant derived from it.
    pub converged: bool,
    /// Solver warnings from the displaced Hessians, deduplicated and
    /// propagated verbatim (design §2.2).
    pub warnings: Vec<String>,
    /// Worst acoustic-sum-rule residual `|Σ_j Φ(c; i, j·β'')|` over rows
    /// (Eh/bohr³): the translation invariance of the tensor (of the
    /// DIFFERENTIATED Hessian on the difference route).
    pub acoustic_residual: f64,
    /// Which route produced the tensor.
    pub route: CubicRoute,
    /// What the numbers are: `FiniteDifference { step }` on the
    /// Hessian-difference route (its own step); on the analytic route
    /// `Analytic`, or `FiniteDifference` when the periodic AES `F_R` rows
    /// of the legs are the retired the periodic AES F_R finite-difference rows (the
    /// `DIAG_PERIODIC_AES_FR_FD` switch,
    /// `response::cubic_force::periodic_aes_fd_rows`), or the unconverged
    /// marker of a leg solve. Every surface prints it.
    pub provenance: Provenance,
}

/// Central differences of the analytic supercell Hessian over the home-cell
/// coordinates. A collinear open-shell cell takes the open-shell periodic
/// analytic Hessian (public).
pub fn periodic_cubic_force_constants(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &GeneratedScfOptions,
    step: f64,
) -> Result<CubicForceConstants> {
    if primitive.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "periodic cubic force constants need periodic input (a cell); the \
             molecular route is --anharm"
                .to_string(),
        ));
    }
    if !(step.is_finite() && step > 0.0 && step < 0.1) {
        return Err(GxtbError::InvalidInput(format!(
            "cubic displacement step must satisfy 0 < h < 0.1 bohr, got {step}"
        )));
    }
    let supercell = crate::phonon::supercell::build_supercell(primitive, replication)?;
    let molecule = &supercell.molecule;
    let nat_prim = primitive.len();
    let dof_super = 3 * molecule.len();
    let options = crate::phonon::dynmat::tightened_scf(scf_options);

    // `build_supercell` always carries the replicated cell through, but the
    // library path must not depend on that with a panic: a typed refusal
    // costs nothing and survives a future change to the builder.
    let supercell_cell = molecule
        .cell()
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "the BvK supercell lost its cell; cubic force constants are periodic-only"
                    .to_string(),
            )
        })?
        .clone();
    // design §2.2: the verdict travels with the numbers. `analytic_hessian`
    // returns a bare matrix and drops the report, so this route uses
    // `analytic_hessian_report` and accumulates over every displacement.
    let mut converged = true;
    let mut warnings: Vec<String> = Vec::new();
    let mut displaced_hessian = |coordinate: usize, sign: f64| -> Result<Matrix> {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += sign * step;
        let shifted = crate::molecule::Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )?
        .with_cell(supercell_cell.clone());
        let report = crate::hessian::analytic_hessian_report(calculator, &shifted, &options)?;
        converged &= report.converged;
        for line in report.warnings {
            if !warnings.contains(&line) {
                warnings.push(line);
            }
        }
        Ok(report.cartesian)
    };

    let mut constants = Vec::with_capacity(3 * nat_prim);
    for coordinate in 0..3 * nat_prim {
        let plus = displaced_hessian(coordinate, 1.0)?;
        let minus = displaced_hessian(coordinate, -1.0)?;
        let mut derivative = Matrix::zeros(dof_super, dof_super);
        for i in 0..dof_super {
            for j in 0..dof_super {
                let value = (plus[(i, j)] - minus[(i, j)]) / (2.0 * step);
                if !value.is_finite() {
                    return Err(GxtbError::InvalidInput(format!(
                        "non-finite cubic force constant at ({coordinate}, {i}, {j})"
                    )));
                }
                derivative[(i, j)] = value;
            }
        }
        constants.push(derivative);
    }

    // Mixed-partial (integrability) residual over the home block: the FD
    // direction c against the analytic direction c' must commute.
    let mut permutation_residual = 0.0f64;
    for c in 0..3 * nat_prim {
        for c_prime in 0..3 * nat_prim {
            for j in 0..dof_super {
                let deviation = (constants[c][(c_prime, j)] - constants[c_prime][(c, j)]).abs();
                if !(deviation <= permutation_residual) {
                    permutation_residual = deviation;
                }
            }
        }
    }
    // ASR of the differentiated Hessian: rigid translation of the THIRD
    // index (row sums over each Cartesian sub-axis).
    let mut acoustic_residual = 0.0f64;
    for block in &constants {
        for i in 0..dof_super {
            for beta in 0..3 {
                let mut sum = 0.0;
                let mut column = beta;
                while column < dof_super {
                    sum += block[(i, column)];
                    column += 3;
                }
                if !(sum.abs() <= acoustic_residual) {
                    acoustic_residual = sum.abs();
                }
            }
        }
    }
    if !(permutation_residual.is_finite() && acoustic_residual.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "non-finite cubic force-constant residuals".to_string(),
        ));
    }

    Ok(CubicForceConstants {
        constants,
        primitive_atoms: nat_prim,
        replication,
        permutation_residual,
        acoustic_residual,
        converged,
        warnings,
        route: CubicRoute::HessianDifferences { step },
        provenance: Provenance::FiniteDifference { step },
    })
}

/// The analytic route: the `2n+1` tensor of `response::cubic_force` on the
/// BvK supercell, reshaped into the home-row form of
/// [`periodic_cubic_force_constants`] (same DOF layout, same residual
/// definitions, same export). An open-shell cell routes to the per-spin
/// `2n+1` engine (periodic open-shell response).
///
/// The SCF options are the caller's, as for the analytic Hessian: nothing
/// is differenced, so the tightened tolerances of the difference route are
/// not needed. The assembly is restricted to the triples touching the home
/// cell (`leading_coordinates = 3·N_primitive`, overriding the caller's).
/// `options.permutation_samples` decides how many triples are
/// re-assembled in a second slot order to MEASURE the permutation residual;
/// `0` leaves it unmeasured (the report route substitutes
/// [`DEFAULT_PERMUTATION_SAMPLES`]).
///
/// # Errors
/// Molecular input; everything `analytic_cubic_force_constants` refuses.
pub fn periodic_cubic_force_constants_analytic(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &GeneratedScfOptions,
    options: &AnalyticCubicOptions,
) -> Result<CubicForceConstants> {
    if primitive.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "periodic cubic force constants need periodic input (a cell); the \
             molecular route is --anharm / analytic_cubic_force_constants"
                .to_string(),
        ));
    }
    let supercell = crate::phonon::supercell::build_supercell(primitive, replication)?;
    // Only the home rows are exported, so only the triples touching the
    // home cell are assembled (translation invariance supplies the rest).
    let options = AnalyticCubicOptions {
        leading_coordinates: Some(3 * primitive.len()),
        ..options.clone()
    };
    let scf_options = &crate::nn::path::fitted(scf_options, &supercell.molecule)?;
    let tensor = analytic_cubic_force_constants_home(
        calculator,
        &supercell.molecule,
        scf_options,
        &options,
    )?;
    CubicForceConstants::from_home_blocks(
        tensor.cartesian, primitive.len(), replication, tensor.permutation_asymmetry,
        tensor.converged, tensor.warnings, tensor.provenance,
    )
}

// ---------------------------------------------------------------------------
// Block and directional requests (design §13 Φ⁽³⁾ row)
// ---------------------------------------------------------------------------

/// `Φ⁽³⁾` contracted on its FIRST index with each of a caller's probes.
///
/// One entry per probe, in the order the probes were given. A
/// [`DisplacementProbe::Coordinate`] entry is bit-for-bit the corresponding
/// row of the full tensor (same stencil, same arithmetic); a
/// [`DisplacementProbe::Direction`] entry is `Σ_c v_c Φ(c; i, j)`, obtained
/// in ONE pair of Hessians rather than by computing and summing the columns.
#[derive(Clone, Debug)]
pub struct CubicForceConstantBlock {
    /// `blocks[p]` is the symmetric `3N_super × 3N_super` matrix belonging to
    /// `probes[p]` (Eh/bohr³ per unit of that probe's amplitude — see
    /// [`crate::phonon::probe`] on the amplitude convention).
    pub blocks: Vec<Matrix>,
    /// The probes, in the order of `blocks`.
    pub probes: Vec<DisplacementProbe>,
    /// Atoms in the primitive cell.
    pub primitive_atoms: usize,
    /// BvK replication the supercell DOF live on.
    pub replication: [usize; 3],
    /// The displacement used (bohr).
    pub step: f64,
    /// The mixed-partial residual over whichever first-index pairs this
    /// request contains, and HOW MANY it could check. A request of one probe,
    /// or of direction probes only, checks nothing — and
    /// [`IntegrabilityCoverage::value`] returns `None` there rather than
    /// `0.0`, so an unchecked request cannot read as a clean one.
    pub integrability: IntegrabilityCoverage,
    /// Acoustic-sum-rule residual of the differentiated Hessian — available
    /// on every request, since it needs no index pairing.
    pub acoustic_residual: f64,
    /// Analytic supercell Hessians evaluated.
    pub hessian_evaluations: usize,
    /// Whether every displaced Hessian's response solve converged (design §2.2).
    pub converged: bool,
    /// The solver's `WARNING [cpscf]` lines, deduplicated.
    pub warnings: Vec<String>,
}

/// Compute only the requested part of `Φ⁽³⁾`.
///
/// This is the BLOCK and DIRECTION entry point: it costs `2` analytic
/// supercell Hessians per probe, against the full tensor's
/// `2 × 3·N_primitive`, and the entries it returns are the same numbers the
/// full tensor would carry — restricting the request is exact, not an
/// approximation.
///
/// # When to use which
///
/// - A three-phonon solver that wants one mode's coupling passes that mode's
///   displacement pattern as a single [`DisplacementProbe::Direction`]: two
///   Hessians, whatever the cell size.
/// - A caller that wants a few atoms' columns passes their
///   [`DisplacementProbe::Coordinate`]s and gets exactly the rows of the full
///   tensor it asked for.
/// - A caller that wants everything should call
///   [`periodic_cubic_force_constants`], which is this routine over every home
///   coordinate plus the full integrability check.
///
/// # Errors
/// Molecular input, a step outside `0 < h < 0.1` bohr, an empty probe list, a
/// probe outside the home block, a direction of the wrong length or the zero
/// vector, or a non-finite force constant.
pub fn periodic_cubic_force_constants_for(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &GeneratedScfOptions,
    step: f64,
    probes: &[DisplacementProbe],
) -> Result<CubicForceConstantBlock> {
    if probes.is_empty() {
        return Err(GxtbError::InvalidInput(
            "cubic force constants: no displacement probe was requested. An empty request has \
             no answer, and returning an empty tensor would read like a computed one"
                .to_string(),
        ));
    }
    let displacements =
        SupercellDisplacements::new(calculator, primitive, replication, scf_options, step)?;
    cubic_probe_report(displacements, replication, step, probes)
}

pub(super) fn cubic_probe_report(
    mut displacements: SupercellDisplacements<'_>,
    replication: [usize; 3],
    step: f64,
    probes: &[DisplacementProbe],
) -> Result<CubicForceConstantBlock> {
    let home = displacements.home_coordinates();
    let dof = displacements.supercell_dof();

    let mut blocks = Vec::with_capacity(probes.len());
    for probe in probes {
        let (direction, norm) = probe.resolve(home, dof)?;
        // The finite difference walks the NORMALISED direction, so `step` is
        // a displacement in bohr whatever the caller's normalisation, and the
        // chain rule `∂/∂v = ‖v‖ ∂/∂v̂` puts the amplitude back afterwards.
        let unit: Vec<f64> = direction.iter().map(|value| value / norm).collect();
        let plus = displacements.hessian_at(&[(&unit, step)])?;
        let minus = displacements.hessian_at(&[(&unit, -step)])?;
        // Written as `/ (2h) * norm`, not `* (norm / 2h)`: for a unit probe
        // `norm` is exactly `1.0` and `x * 1.0 == x`, so a coordinate probe is
        // BIT-IDENTICAL to the corresponding row of the full tensor, which is
        // what makes that gate an equality rather than a tolerance.
        let mut derivative = Matrix::zeros(dof, dof);
        for i in 0..dof {
            for j in 0..dof {
                let value = (plus[(i, j)] - minus[(i, j)]) / (2.0 * step) * norm;
                if !value.is_finite() {
                    return Err(GxtbError::InvalidInput(format!(
                        "non-finite cubic force constant at ({}, {i}, {j})",
                        probe.label()
                    )));
                }
                derivative[(i, j)] = value;
            }
        }
        blocks.push(derivative);
    }

    let integrability = integrability_coverage(probes, &blocks);
    let acoustic = acoustic_residual(&blocks);
    if !acoustic.is_finite() || !integrability.residual.is_finite() {
        return Err(GxtbError::InvalidInput(
            "non-finite cubic force-constant residuals".to_string(),
        ));
    }
    Ok(CubicForceConstantBlock {
        blocks,
        probes: probes.to_vec(),
        primitive_atoms: home / 3,
        replication,
        step,
        integrability,
        acoustic_residual: acoustic,
        hessian_evaluations: displacements.evaluations(),
        converged: displacements.converged(),
        warnings: displacements.warnings().to_vec(),
    })
}

impl CubicForceConstantBlock {
    /// Largest `|Φ⁽³⁾|` in the requested part — the scale every residual is
    /// judged against.
    pub fn magnitude(&self) -> f64 {
        let mut worst = 0.0f64;
        for block in &self.blocks {
            for i in 0..block.nrows() {
                for j in 0..block.ncols() {
                    let value = block[(i, j)].abs();
                    if !(value <= worst) {
                        worst = value;
                    }
                }
            }
        }
        worst
    }

    /// Contract the remaining two indices with `left` and `right`, giving the
    /// fully mode-resolved scalar `Φ⁽³⁾[v, w, x]` for each probe `v`.
    ///
    /// This is what a three-phonon rate actually consumes. Both vectors run
    /// over the supercell DOF.
    ///
    /// # Errors
    /// [`GxtbError::DimensionMismatch`] when either vector is not
    /// `3·N_super` long.
    pub fn contract(&self, left: &[f64], right: &[f64]) -> Result<Vec<f64>> {
        let dof = self.blocks.first().map_or(0, Matrix::nrows);
        for (label, vector) in [("left", left), ("right", right)] {
            if vector.len() != dof {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("cubic contraction {label} vector"),
                    expected: format!("{dof} supercell coordinates"),
                    actual: format!("{} components", vector.len()),
                });
            }
        }
        Ok(self
            .blocks
            .iter()
            .map(|block| {
                let mut total = 0.0;
                for i in 0..dof {
                    let mut row = 0.0;
                    for j in 0..dof {
                        row += block[(i, j)] * right[j];
                    }
                    total += left[i] * row;
                }
                total
            })
            .collect())
    }
}
impl CubicForceConstants {
    /// The home-row form of an analytic supercell tensor: `constants[c]` is
    /// the `Φ_{c,ij}` slice for each home-cell coordinate `c` (the supercell
    /// of [`crate::phonon::supercell::build_supercell`] lists the home cell
    /// first, so the home coordinates are `0..3·N_primitive`). The
    /// permutation residual is the tensor's MEASURED slot-order asymmetry
    /// (`0` when no triple was sampled — the report says so), the acoustic
    /// residual the same third-index sum rule the difference route reports.
    ///
    /// # Errors
    /// A tensor whose dimension is not `3 · N_primitive · N_cells`; a
    /// non-finite entry.
    pub fn from_analytic(
        tensor: &AnalyticCubicForceConstants,
        primitive_atoms: usize,
        replication: [usize; 3],
    ) -> Result<Self> {
        let cells = replication[0] * replication[1] * replication[2];
        let dof = tensor.cartesian.len();
        if primitive_atoms == 0 || cells == 0 || dof != 3 * primitive_atoms * cells {
            return Err(GxtbError::DimensionMismatch {
                context: "analytic cubic force constants on the BvK supercell".to_string(),
                expected: format!("{} supercell coordinates", 3 * primitive_atoms * cells),
                actual: format!("{dof}"),
            });
        }
        let mut constants = Vec::with_capacity(3 * primitive_atoms);
        for c in 0..3 * primitive_atoms {
            let mut block = Matrix::zeros(dof, dof);
            for i in 0..dof {
                for j in 0..dof {
                    let value = tensor.cartesian[c][i][j];
                    if !value.is_finite() {
                        return Err(GxtbError::InvalidInput(format!(
                            "non-finite analytic cubic force constant at ({c}, {i}, {j})"
                        )));
                    }
                    block[(i, j)] = value;
                }
            }
            constants.push(block);
        }
        Self::from_home_blocks(
            constants,
            primitive_atoms,
            replication,
            tensor.permutation_asymmetry,
            tensor.converged,
            tensor.warnings.clone(),
            tensor.provenance,
        )
    }

    fn from_home_blocks(
        constants: Vec<Matrix>,
        primitive_atoms: usize,
        replication: [usize; 3],
        permutation_residual: f64,
        converged: bool,
        warnings: Vec<String>,
        provenance: Provenance,
    ) -> Result<Self> {
        let acoustic = acoustic_residual(&constants);
        if !acoustic.is_finite() {
            return Err(GxtbError::InvalidInput(
                "non-finite cubic force-constant residuals".to_string(),
            ));
        }
        Ok(Self {
            constants,
            primitive_atoms,
            replication,
            permutation_residual,
            acoustic_residual: acoustic,
            converged,
            warnings,
            route: CubicRoute::Analytic,
            provenance,
        })
    }

    /// Loadtxt-able export for three-phonon post-processing: a
    /// self-describing header plus one line per entry above `threshold`
    /// (`c i j value`), keeping files finite for large supercells. The
    /// header documents the DOF layout so no reader has to guess it.
    pub fn export_text(&self, threshold: f64) -> Result<String> {
        let mut bytes = Vec::new();
        self.write_text(&mut bytes, threshold)?;
        Ok(String::from_utf8(bytes).expect("tensor export writes only UTF-8"))
    }

    /// Write the tensor in text format and propagate I/O failures.
    pub fn write_text(&self, writer: &mut (impl std::io::Write + ?Sized), threshold: f64) -> Result<()> {
        if !(threshold.is_finite() && threshold >= 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "cubic export threshold must be finite and non-negative, got {threshold}"
            )));
        }
        let mut text = String::new();
        text.push_str("# gxtb-rs periodic cubic force constants (Eh/bohr^3)\n");
        text.push_str(&format!(
            "# replication {} {} {}; primitive atoms {}; supercell DOF {}\n",
            self.replication[0],
            self.replication[1],
            self.replication[2],
            self.primitive_atoms,
            self.constants.first().map(|m| m.nrows()).unwrap_or(0)
        ));
        text.push_str(
            "# c = 3*kappa + beta over HOME-cell atoms; i, j = supercell DOF, \
             cell-major (cell*3nat + 3*atom + axis), cells lexicographic\n",
        );
        text.push_str(&format!(
            "# route: {}; provenance {:?}\n",
            self.route.label(),
            self.provenance
        ));
        text.push_str(&format!(
            "# permutation residual {:.6e}; acoustic residual {:.6e}; threshold {:.3e}\n",
            self.permutation_residual, self.acoustic_residual, threshold
        ));
        let entries = || {
            self.constants.iter().enumerate().flat_map(|(c, block)| {
                (0..block.nrows()).flat_map(move |i| {
                    (0..block.ncols()).map(move |j| (c, i, j, block[(i, j)]))
                })
            })
        };
        let total = self.constants.iter().map(|block| block.data().len()).sum::<usize>();
        let written = entries().filter(|entry| entry.3.abs() > threshold).count();
        // Say what the sparse listing leaves out (0.4.1, the same line as the
        // molecular exports): an omitted entry must not read as a missing one.
        text.push_str(&format!(
            "# entries: {written} of the {total} (c, i, j) written; the {} with |value| <= \
             {threshold:.3e} are OMITTED and read as 0 (the symmetry zeros and the couplings \
             below the threshold)\n",
            total - written
        ));
        text.push_str("# columns: c i j value\n");
        writer.write_all(text.as_bytes())?;
        for (c, i, j, value) in entries() {
            if value.abs() > threshold {
                writeln!(writer, "{c} {i} {j} {value:.12e}")?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// Distorted NaCl Γ cell ([1,1,1]): the inversion-broken geometry gives
    /// NONZERO cubic constants (an ideal rock-salt Γ cell zeroes many of
    /// them by symmetry — the invariant-probe trap), and the [1,1,1] torus
    /// keeps the run at 12 displaced Hessians on a 2-atom cell (2 signs ×
    /// 3 axes × 2 atoms).
    fn distorted_nacl() -> Molecule {
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.55, h, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
    }

    /// Three gates on one 12-Hessian run: (i) the mixed-partial residual —
    /// FD direction vs the analytic Hessian's own directions commute; a
    /// broken chain in the analytic Hessian shows up here at its own
    /// magnitude (integrability, the Maxwell-gate design), (ii) the ASR of
    /// the differentiated Hessian, (iii) non-vacuity (the distortion buys
    /// O(1e-2)-level constants). Bounds are FD-floor calibrated: the
    /// Hessian's ~1e-8 CG floor over 2h = 1e-6-level noise, quartic O(h²)
    /// truncation on the permutation residual measured at bring-up — the
    /// printed numbers are the record.
    #[test]
    #[ignore = "runtime: 12 analytic supercell Hessians (~10 min); run explicitly for cubic force-constant calibration"]
    fn distorted_nacl_cubic_constants_satisfy_integrability_and_asr() {
        let calc = calculator();
        let primitive = distorted_nacl();
        let options = GeneratedScfOptions::default();
        let result = periodic_cubic_force_constants(
            &calc,
            &primitive,
            [1, 1, 1],
            &options,
            DEFAULT_CUBIC_STEP,
        )
        .expect("cubic force constants");
        let mut magnitude = 0.0f64;
        for block in &result.constants {
            for i in 0..block.nrows() {
                for j in 0..block.ncols() {
                    magnitude = magnitude.max(block[(i, j)].abs());
                }
            }
        }
        eprintln!(
            "CUBIC NaCl[1,1,1]: max |Phi3| = {magnitude:.3e}, permutation residual = \
             {:.3e}, acoustic residual = {:.3e} Eh/bohr³",
            result.permutation_residual, result.acoustic_residual
        );
        assert!(
            magnitude > 1.0e-2,
            "cubic constants collapsed ({magnitude:.3e}) — vacuous probe"
        );
        assert!(
            result.permutation_residual < 1.0e-4,
            "mixed-partial integrability broken at {:.3e} Eh/bohr³",
            result.permutation_residual
        );
        assert!(
            result.acoustic_residual < 1.0e-4,
            "cubic ASR broken at {:.3e} Eh/bohr³",
            result.acoustic_residual
        );
        // Export round trip: header + thresholded entries parse back, and
        // the header counts what it wrote.
        let text = result.export_text(1.0e-8).expect("export");
        assert!(text.lines().count() > 10, "export suspiciously empty");
        let data = text.lines().filter(|line| !line.starts_with('#')).count();
        assert!(
            text.contains(&format!("# entries: {data} of the ")),
            "the export must count what it writes"
        );
    }
}

// ---------------------------------------------------------------------------
// Report (design §11c (the surface-wiring backlog)): the two thresholds `cli.rs` used to own.
// ---------------------------------------------------------------------------

/// A `--cubic-fc` run: the tensor plus the mixed-partial and acoustic
/// judgements that decide whether it can be trusted at all.
pub struct CubicForceConstantReport {
    /// The third-order force constants.
    pub constants: CubicForceConstants,
    /// Which route produced them.
    pub route: CubicRoute,
    /// Every line the CLI prints for this report, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that crossed a threshold.
    pub warnings: Vec<String>,
}

impl CubicForceConstantReport {
    /// The displacement of the Hessian-difference route, `None` for the
    /// analytic one.
    pub fn step(&self) -> Option<f64> {
        self.route.step()
    }
}

/// Periodic cubic force constants WITH the integrability/acoustic judgement.
///
/// Prefer this over the bare routes in application code. `route` selects the
/// analytic `2n+1` tensor (the default of every surface for a closed-shell
/// cell) or the Hessian-difference cross-gate route; `options` are the
/// analytic route's (its permutation sampling defaults to
/// [`DEFAULT_PERMUTATION_SAMPLES`] when left at `0`) and are ignored by the
/// difference route.
///
/// The judgements differ by route because the residuals mean different
/// things. On the difference route the permutation residual is a
/// MIXED-PARTIAL identity between the finite-difference direction and the
/// analytic Hessian's own directions: above 1e-4 Eh/bohr³ it says the
/// analytic Hessian is not integrable rather than that the step is coarse.
/// On the analytic route it is the slot-order asymmetry of the non-symmetric
/// assembly, an identity of the exact tensor held to the relative bars of
/// `response::cubic_force` (`PERMUTATION_TOLERANCE`, `TRANSLATION_TOLERANCE`),
/// and the acoustic residual is held to the same relative bar.
pub fn periodic_cubic_force_constant_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &GeneratedScfOptions,
    route: CubicRoute,
    options: &AnalyticCubicOptions,
) -> Result<CubicForceConstantReport> {
    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    let result = match route {
        CubicRoute::Analytic => {
            let mut analytic = options.clone();
            if analytic.permutation_samples == 0 {
                analytic.permutation_samples = DEFAULT_PERMUTATION_SAMPLES;
            }
            log.say(format!(
                "cubic-fc: [experimental] third-order force constants on the {replication:?} BvK \
                 supercell -- {}",
                route.label()
            ));
            let result = periodic_cubic_force_constants_analytic(
                calculator,
                primitive,
                replication,
                scf_options,
                &analytic,
            )?;
            let dof = result.constants.first().map(|m| m.nrows()).unwrap_or(0);
            log.say(format!(
                "cubic-fc: {dof} CPHF leg solves, permutation asymmetry measured on {} \
                 re-assembled triple(s); provenance {:?}",
                analytic.permutation_samples, result.provenance
            ));
            result
        }
        CubicRoute::HessianDifferences { step } => {
            log.say(format!(
                "cubic-fc: [experimental] third-order force constants on the {replication:?} BvK \
                 supercell -- {} analytic supercell Hessians ({}); the analytic 2n+1 route is the \
                 production default, this is its cross gate",
                6 * primitive.len(),
                route.label()
            ));
            periodic_cubic_force_constants(calculator, primitive, replication, scf_options, step)?
        }
    };
    log.say(format!(
        "cubic-fc: permutation residual = {:.3e} Eh/bohr^3, acoustic residual = \
         {:.3e} Eh/bohr^3",
        result.permutation_residual, result.acoustic_residual
    ));
    // Negated forms so a NaN warns.
    match route {
        CubicRoute::HessianDifferences { .. } => {
            if !(result.permutation_residual <= 1.0e-4) {
                log.warn(
                    "cubic-fc: WARNING the mixed-partial (integrability) residual \
                     exceeds 1e-4 Eh/bohr^3 -- the FD and analytic differentiation \
                     directions do not commute; treat the tensor as suspect",
                );
            }
            if !(result.acoustic_residual <= 1.0e-4) {
                log.warn(
                    "cubic-fc: WARNING the acoustic sum rule of the differentiated \
                     Hessian is violated beyond 1e-4 Eh/bohr^3 -- translation \
                     invariance is broken at third order",
                );
            }
        }
        CubicRoute::Analytic => {
            let scale = result
                .constants
                .iter()
                .map(|block| block.max_abs())
                .fold(0.0_f64, f64::max);
            if !(result.permutation_residual <= PERMUTATION_TOLERANCE * scale) {
                log.warn(format!(
                    "cubic-fc: WARNING two slot orders of one triple disagree by {:.3e} on a \
                     largest element of {scale:.3e} (above {PERMUTATION_TOLERANCE:.0e} relative); \
                     Phi_abc is symmetric, so this is an assembly residual",
                    result.permutation_residual
                ));
            }
            if !(result.acoustic_residual <= TRANSLATION_TOLERANCE * scale) {
                log.warn(format!(
                    "cubic-fc: WARNING the acoustic sum rule is violated by {:.3e} on a largest \
                     element of {scale:.3e} (above {TRANSLATION_TOLERANCE:.0e} relative)",
                    result.acoustic_residual
                ));
            }
        }
    }
    for line in &result.warnings {
        log.warn(format!("cubic-fc: {line}"));
    }
    let (messages, warnings) = log.into_parts();
    Ok(CubicForceConstantReport {
        constants: result,
        route,
        messages,
        warnings,
    })
}
