// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic FOURTH-order force constants `Φ⁽⁴⁾` — the material a four-phonon
//! transport solver consumes (design §18.2, route quasi-harmonic expansion and thermal transport).
//!
//! A complete periodic tensor fixes the first coordinate to the home
//! cell. The other three coordinates span the Born–von Kármán supercell.
//! Both the analytic report and the Hessian-difference report cover this
//! layout. The low-level two-home-coordinate functions retain their
//! smaller, explicitly restricted result.
//!
//! ```text
//!   Φ⁽⁴⁾(c, c'; i, j) = ∂⁴E / ∂u_c ∂u_{c'} ∂u_i ∂u_j
//!                     ≈ [H(+c,+c') − H(+c,−c') − H(−c,+c') + H(−c,−c')]_{ij}
//!                       / (4h²)                                    (c ≠ c')
//!                     ≈ [H(+c) − 2H(0) + H(−c)]_{ij} / h²          (c = c')
//! ```
//!
//! **This is a SEMI-ANALYTIC route and is on the finite-difference ledger as
//! such.** The fully analytic `(R,R,R,R)` assembly of design §13 replaces it
//! since the periodic frozen-kernel Jet ([`QuarticRoute::Analytic`], the default of every
//! surface: `response::quartic_force`'s `2n+2` engine on the BvK supercell,
//! restricted to the quadruples the home-row export needs), and this route is
//! its cross gate — the same relationship `--cubic-fc` has with the analytic
//! `(R,R,R)`.
//!
//! ## Cost, and why it is `#[ignore]`d
//!
//! With `h = 3·N_primitive` home coordinates and `d = 3·N_super`
//! supercell coordinates, the complete stencil evaluates
//! `1 + 2h + 2h(2d − h − 1)` analytic Hessians. The analytic route
//! shares its prepared response across batches of distinct Cartesian
//! quadruples. The report retains the measured permutation and acoustic
//! residuals for both routes.
//!
//! ## What the second difference costs in accuracy
//!
//! A first difference of a quantity with noise floor `ε` carries `ε/h`; a
//! second difference carries `ε/h²`. At the analytic Hessian's ~1e-8 CG floor
//! and the default step this is a structural-level tensor — good enough to
//! say which quartic couplings are large and which vanish by symmetry, and
//! NOT good enough to quote to three digits. The module says so here rather
//! than letting a tight-looking export imply otherwise.

use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::phonon::probe::{
    DisplacementProbe, IntegrabilityCoverage, SupercellDisplacements, acoustic_residual,
    quartic_integrability_coverage,
};
use crate::response::perturbation::Provenance;
use crate::response::quartic_force::{
    AnalyticQuarticOptions, canonical_quartic_indices, quartic_orders, visit_cartesian_quartic,
};
use crate::{GxtbCalculator, Result as CrateResult};

/// Default displacement for the second difference (bohr).
///
/// Larger than the cubic route's `5e-3`: the noise amplification is `1/h²`
/// rather than `1/h`, so the optimum sits at a larger step. Calibrated at
/// bring-up on the distorted NaCl fixture — the printed residuals are the
/// record.
pub const DEFAULT_QUARTIC_STEP: f64 = 1.5e-2;

/// Largest dense output tensor this route will allocate: 4 GiB.
///
/// With `h` home and `d` supercell coordinates, the full report stores
/// `h·d³` doubles and the two-home-coordinate routes store `h²·d²`.
/// The cap is checked before the first electronic calculation.
pub const QUARTIC_OUTPUT_BYTE_CAP: u128 = 4 * (1u128 << 30);

/// How many quadruples the analytic route re-assembles in a second slot order
/// when the caller asks for none: the slot-order asymmetry is the analytic
/// tensor's measured identity (the tensor is filled from sorted quadruples),
/// so the report never lets it go unmeasured.
pub const DEFAULT_QUARTIC_PERMUTATION_SAMPLES: usize = 4;

/// Which route produced a [`QuarticForceConstants`] tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QuarticRoute {
    /// The analytic `2n+2` tensor of [`crate::response::quartic_force`] on the
    /// BvK supercell — `3N_super` CPHF legs, one second-order pair per
    /// distinct coordinate pair used, and the frozen scalars per quadruple; no
    /// displacement step (the production default for a closed-shell cell).
    Analytic,
    /// Second central differences of the analytic supercell Hessian. The first
    /// displacement is a home coordinate. The public report takes the second
    /// displacement anywhere in the supercell, for `1 + 2h² + 4h(d-h)` Hessians
    /// with `h` home and `d` supercell coordinates. The two-home Rust entry
    /// takes both displacements in the home cell (`1 + 2h²` Hessians).
    HessianDifferences {
        /// The displacement (bohr).
        step: f64,
    },
}

impl QuarticRoute {
    /// A one-line description for reports.
    pub fn label(self) -> String {
        match self {
            Self::Analytic => "analytic (2n+2 on the BvK supercell, no displacement)".to_string(),
            Self::HessianDifferences { step } => format!(
                "second central differences of the analytic supercell Hessian, step {step:.1e} bohr"
            ),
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

#[derive(Clone, Copy)]
enum QuarticCoverage {
    HomePair,
    AllCellQuartets,
}

impl QuarticCoverage {
    fn second_coordinates(self, home: usize, supercell: usize) -> usize {
        match self {
            Self::HomePair => home,
            Self::AllCellQuartets => supercell,
        }
    }
}

/// Result of [`periodic_quartic_force_constants`].
#[derive(Debug, Clone)]
pub struct QuarticForceConstants {
    /// `constants[c][c']` is `∂⁴E/∂u_{0c}∂u_{c'}∂u_i∂u_j` as a
    /// square supercell matrix (Eh/bohr⁴). The report fixes the first
    /// coordinate to its home cell. Its other three slots span the entire
    /// supercell; the two-home-coordinate Rust functions restrict `c'`.
    pub constants: Vec<Vec<Matrix>>,
    /// Atoms in the primitive cell.
    pub primitive_atoms: usize,
    /// BvK replication the supercell DOF live on.
    pub replication: [usize; 3],
    /// Which route produced the tensor (the difference route carries its
    /// displacement).
    pub route: QuarticRoute,
    /// What the numbers are: `FiniteDifference { step }` on the
    /// Hessian-difference route; on the analytic route `Analytic`, or
    /// `FiniteDifference` when the periodic AES `F_R` rows of the legs are the
    /// retired ledger-row finite-difference rows (`DIAG_PERIODIC_AES_FR_FD`
    /// only), or the unconverged marker. Every surface prints it.
    pub provenance: Provenance,
    /// On the difference route, the worst deviation on exchanging an FD index
    /// with an analytic-Hessian index: `|Φ(c, c'; c'', j) − Φ(c, c''; c', j)|`
    /// over home triples (Eh/bohr⁴). On the analytic route, the worst
    /// slot-order asymmetry `|Φ(a,b,c,d) − Φ(permuted)|` over the sampled
    /// quadruples re-assembled in a second slot order (`0` when none was
    /// sampled — the report says so).
    ///
    /// On the difference route this is the integrability measurement, and it
    /// is the whole point of having one: the `(c, c')` symmetry is built into
    /// the stencil and would be satisfied by an arbitrarily wrong Hessian,
    /// whereas exchanging an index the FD produced with one the analytic
    /// Hessian produced tests that the two agree about the same fourth
    /// derivative.
    pub permutation_residual: f64,
    /// Worst acoustic-sum-rule residual `|Σ_j Φ(c, c'; i, j·β)|` over rows
    /// (Eh/bohr⁴): translation invariance of the twice-differentiated
    /// Hessian.
    pub acoustic_residual: f64,
    /// How many analytic supercell Hessians were evaluated (difference route;
    /// `0` on the analytic route).
    pub hessian_evaluations: usize,
    /// How many quadruples the analytic `2n+2` engine assembled (the sorted
    /// quadruples the home-row export needs plus the permutation samples;
    /// `0` on the difference route).
    pub quadruple_evaluations: usize,
    /// Whether EVERY displaced Hessian's response solve converged (design §2.2).
    /// One unconverged corner makes the whole tensor unconverged.
    pub converged: bool,
    /// The solver's own `WARNING [cpscf]` lines from the displaced Hessians,
    /// deduplicated.
    pub warnings: Vec<String>,
}

/// Second central differences of the analytic supercell Hessian over pairs of
/// home-cell coordinates. A collinear open-shell cell takes the open-shell
/// periodic analytic Hessian (public).
pub fn periodic_quartic_force_constants(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &GeneratedScfOptions,
    step: f64,
) -> Result<QuarticForceConstants> {
    periodic_quartic_force_constants_with_coverage(
        calculator, primitive, replication, scf_options, step, QuarticCoverage::HomePair,
    )
}

fn periodic_quartic_force_constants_with_coverage(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &GeneratedScfOptions,
    step: f64,
    coverage: QuarticCoverage,
) -> Result<QuarticForceConstants> {
    if primitive.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "periodic quartic force constants need periodic input (a cell); the molecular \
             semi-diagonal route is --anharm"
                .to_string(),
        ));
    }
    if !(step.is_finite() && step > 0.0 && step < 0.1) {
        return Err(GxtbError::InvalidInput(format!(
            "quartic displacement step must satisfy 0 < h < 0.1 bohr, got {step}"
        )));
    }
    let supercell = crate::phonon::supercell::build_supercell(primitive, replication)?;
    let molecule = &supercell.molecule;
    let scf_options = &crate::nn::path::fitted(scf_options, molecule)?;
    let nat_prim = primitive.len();
    let home = 3 * nat_prim;
    let dof_super = 3 * molecule.len();
    let second = coverage.second_coordinates(home, dof_super);
    let options = crate::phonon::dynmat::tightened_scf(scf_options);
    let supercell_cell = molecule
        .cell()
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "the BvK supercell lost its cell; quartic force constants are periodic-only"
                    .to_string(),
            )
        })?
        .clone();

    // The displaced Hessian accepts up to two coordinate shifts.
    // The design §2.2 verdict of every displaced Hessian is folded here: one
    // unconverged corner makes the whole tensor unconverged, and the solver's
    // lines are kept (deduplicated) so the report can say which.
    let mut converged = true;
    let mut warnings: Vec<String> = Vec::new();
    let mut hessian_at = |shifts: &[(usize, f64)]| -> CrateResult<Matrix> {
        let mut atoms = molecule.atoms().to_vec();
        for (coordinate, delta) in shifts {
            atoms[coordinate / 3].position[coordinate % 3] += delta;
        }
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

    // Bound dense output before evaluating a displaced Hessian.
    let output_bytes = home as u128 * second as u128 * (dof_super as u128).pow(2) * 8;
    if output_bytes > QUARTIC_OUTPUT_BYTE_CAP {
        return Err(GxtbError::InvalidInput(format!(
            "the quartic force-constant tensor for {home} home coordinates on {dof_super} \
             supercell DOF is {:.1} GiB dense ({home}×{second} blocks of {dof_super}² f64), above the \
             {:.0} GiB cap. Use a smaller torus or fewer primitive atoms; the export is \
             thresholded-sparse, but the tensor this returns is not",
            output_bytes as f64 / (1u64 << 30) as f64,
            QUARTIC_OUTPUT_BYTE_CAP as f64 / (1u64 << 30) as f64
        )));
    }

    let (constants, evaluations) =
        quartic_hessian_stencils(home, second, dof_super, step, &mut hessian_at)?;

    // Integrability: exchange an FD index with an analytic-Hessian index.
    // `(c, c')` symmetry is a stencil identity and is deliberately NOT what
    // is measured here.
    let mut permutation_residual = 0.0f64;
    for c in 0..home {
        for c_prime in 0..second {
            for c_second in 0..second {
                for j in 0..dof_super {
                    let deviation = (constants[c][c_prime][(c_second, j)]
                        - constants[c][c_second][(c_prime, j)])
                        .abs();
                    if !(deviation <= permutation_residual) {
                        permutation_residual = deviation;
                    }
                }
            }
        }
    }
    // ASR on the fourth index.
    let mut acoustic_residual = 0.0f64;
    for row in &constants {
        for block in row {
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
    }
    if !(permutation_residual.is_finite() && acoustic_residual.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "non-finite quartic force-constant residuals".to_string(),
        ));
    }

    Ok(QuarticForceConstants {
        constants,
        primitive_atoms: nat_prim,
        replication,
        route: QuarticRoute::HessianDifferences { step },
        provenance: Provenance::FiniteDifference { step },
        permutation_residual,
        acoustic_residual,
        hessian_evaluations: evaluations,
        quadruple_evaluations: 0,
        converged,
        warnings,
    })
}

fn quartic_hessian_stencils(
    home: usize,
    second: usize,
    dof_super: usize,
    step: f64,
    hessian_at: &mut impl FnMut(&[(usize, f64)]) -> Result<Matrix>,
) -> Result<(Vec<Vec<Matrix>>, usize)> {
    let mut evaluations = 0;
    let mut constants: Vec<Vec<Matrix>> = (0..home)
        .map(|_| {
            (0..second)
                .map(|_| Matrix::zeros(dof_super, dof_super))
                .collect()
        })
        .collect();

    // DIAGONAL FIRST, then the stencil is freed. The centre and the `2n`
    // single displacements feed only the three-point diagonal difference, so
    // they are evaluated, consumed and dropped before any corner Hessian
    // exists — peak residency is then the output plus FIVE matrices (the four
    // corners of one pair and the running result), not `2n + 5`.
    {
        let centre = hessian_at(&[])?;
        evaluations += 1;
        let scale = 1.0 / (step * step);
        for c in 0..home {
            let plus = hessian_at(&[(c, step)])?;
            let minus = hessian_at(&[(c, -step)])?;
            evaluations += 2;
            for i in 0..dof_super {
                for j in 0..dof_super {
                    let value = (plus[(i, j)] - 2.0 * centre[(i, j)] + minus[(i, j)]) * scale;
                    if !value.is_finite() {
                        return Err(GxtbError::InvalidInput(format!(
                            "non-finite quartic force constant at ({c}, {c}, {i}, {j})"
                        )));
                    }
                    constants[c][c][(i, j)] = value;
                }
            }
            // `plus` and `minus` drop here: nothing else reads them.
        }
    }

    for c in 0..home {
        // Off-diagonal: the four-corner stencil, one pair at a time.
        for c_prime in (c + 1)..second {
            let pp = hessian_at(&[(c, step), (c_prime, step)])?;
            let pm = hessian_at(&[(c, step), (c_prime, -step)])?;
            let mp = hessian_at(&[(c, -step), (c_prime, step)])?;
            let mm = hessian_at(&[(c, -step), (c_prime, -step)])?;
            evaluations += 4;
            let scale = 1.0 / (4.0 * step * step);
            for i in 0..dof_super {
                for j in 0..dof_super {
                    let value = (pp[(i, j)] - pm[(i, j)] - mp[(i, j)] + mm[(i, j)]) * scale;
                    if !value.is_finite() {
                        return Err(GxtbError::InvalidInput(format!(
                            "non-finite quartic force constant at ({c}, {c_prime}, {i}, {j})"
                        )));
                    }
                    constants[c][c_prime][(i, j)] = value;
                    if c_prime < home {
                        constants[c_prime][c][(i, j)] = value;
                    }
                }
            }
        }
    }

    Ok((constants, evaluations))
}

fn insert_quartic_permutations(constants: &mut [Vec<Matrix>], q: [usize; 4], value: f64) {
    let home = constants.len();
    let second = constants[0].len();
    for [a, b, c, d] in quartic_orders(q) {
        if a < home && b < second {
            constants[a][b][(c, d)] = value;
        }
    }
}

/// The analytic route: the `2n+2` quartic tensor of
/// `response::quartic_force` on the BvK supercell (closed-shell cells, the periodic frozen-kernel Jet),
/// reshaped into the home-row form of [`periodic_quartic_force_constants`]
/// (same DOF layout, same residual names, same export).
///
/// Only the SORTED quadruples the home-row export needs are assembled — every
/// `a ≤ b ≤ c ≤ d` with `b` a home coordinate — and each value is scattered to
/// the export entries that are its permutations; `permutation_samples`
/// strictly ordered quadruples are re-assembled in a second slot order
/// (`(c, d, a, b)`: the pair exchange, which also swaps the roles in every
/// pairing functional) to MEASURE the slot-order asymmetry, never to
/// symmetrize. The acoustic residual is the fourth-index sum rule of the
/// filled blocks, as on the difference route.
///
/// The SCF options are the caller's, as for the analytic Hessian: nothing is
/// differenced, so the tightened tolerances of the difference route are not
/// needed.
///
/// # Errors
/// Molecular input; the output cap of the difference route (the same dense
/// layout); everything `analytic_quartic_force_constants` refuses
/// (solvation, the non-unified exchange; an open-shell cell is carried by the
/// per-spin engine, periodic open-shell response), an unconverged
/// response unless `options.assembly.allow_unconverged`.
pub fn periodic_quartic_force_constants_analytic(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &GeneratedScfOptions,
    options: &AnalyticQuarticOptions,
    permutation_samples: usize,
) -> Result<QuarticForceConstants> {
    periodic_quartic_force_constants_analytic_with_coverage(
        calculator, primitive, replication, scf_options, options, permutation_samples, QuarticCoverage::HomePair,
    )
}

fn periodic_quartic_force_constants_analytic_with_coverage(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &GeneratedScfOptions,
    options: &AnalyticQuarticOptions,
    permutation_samples: usize,
    coverage: QuarticCoverage,
) -> Result<QuarticForceConstants> {
    if primitive.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "periodic quartic force constants need periodic input (a cell); the molecular \
             route is --anharm / analytic_quartic_force_constants"
                .to_string(),
        ));
    }
    let supercell = crate::phonon::supercell::build_supercell(primitive, replication)?;
    let molecule = &supercell.molecule;
    let scf_options = &crate::nn::path::fitted(scf_options, molecule)?;
    let nat_prim = primitive.len();
    let home = 3 * nat_prim;
    let dof_super = 3 * molecule.len();
    let second = coverage.second_coordinates(home, dof_super);
    let output_bytes = home as u128 * second as u128 * (dof_super as u128).pow(2) * 8;
    if output_bytes > QUARTIC_OUTPUT_BYTE_CAP {
        return Err(GxtbError::InvalidInput(format!(
            "the quartic force-constant tensor for {home} home coordinates on {dof_super} \
             supercell DOF is {:.1} GiB dense, above the {:.0} GiB cap",
            output_bytes as f64 / (1u64 << 30) as f64,
            QUARTIC_OUTPUT_BYTE_CAP as f64 / (1u64 << 30) as f64
        )));
    }
    let canonical = canonical_quartic_indices(home, second, dof_super).count();
    let reordered: Vec<_> = canonical_quartic_indices(home, second, dof_super)
        .filter(|q| q[0] < q[1] && q[1] < q[2] && q[2] < q[3])
        .take(permutation_samples)
        .map(|q| [q[2], q[3], q[0], q[1]])
        .collect();

    let mut constants = Vec::<Vec<Matrix>>::new();
    let mut permutation_residual = 0.0_f64;
    let mut entries = 0usize;
    let tensor = visit_cartesian_quartic(
        calculator, molecule, scf_options, options, home, second, &reordered,
        &mut |q, value| {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "non-finite analytic quartic force constant at {q:?}"
                )));
            }
            if entries == 0 {
                constants = vec![vec![Matrix::zeros(dof_super, dof_super); second]; home];
            }
            if entries < canonical {
                insert_quartic_permutations(&mut constants, q, value);
            } else {
                let mut sorted = q;
                sorted.sort_unstable();
                let [c, c_prime, i, j] = sorted;
                permutation_residual =
                    permutation_residual.max((constants[c][c_prime][(i, j)] - value).abs());
            }
            entries += 1;
            Ok(())
        },
    )?;
    let mut acoustic = 0.0_f64;
    for row in &constants {
        for block in row {
            for i in 0..dof_super {
                for beta in 0..3 {
                    let mut sum = 0.0;
                    let mut column = beta;
                    while column < dof_super {
                        sum += block[(i, column)];
                        column += 3;
                    }
                    if !(sum.abs() <= acoustic) {
                        acoustic = sum.abs();
                    }
                }
            }
        }
    }
    if !(permutation_residual.is_finite() && acoustic.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "non-finite quartic force-constant residuals".to_string(),
        ));
    }
    let mut warnings = tensor.warnings.clone();
    if !tensor.converged {
        warnings.push(format!(
            "WARNING [cpscf] analytic quartic force constants: a leg or pair solve did not \
             converge (largest relative residual {:.3e})",
            tensor.max_residual
        ));
    }
    Ok(QuarticForceConstants {
        constants,
        primitive_atoms: nat_prim,
        replication,
        route: QuarticRoute::Analytic,
        provenance: tensor.provenance,
        permutation_residual,
        acoustic_residual: acoustic,
        hessian_evaluations: 0,
        quadruple_evaluations: entries,
        converged: tensor.converged,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Block and directional requests (design §13 Φ⁽⁴⁾ row)
// ---------------------------------------------------------------------------

/// `Φ⁽⁴⁾` contracted on its FIRST TWO indices with each of a caller's probe
/// pairs.
///
/// One entry per pair, in the order given: `blocks[p]` is
/// `∂²H_ij/∂v_p ∂w_p = Σ_{c,c′} v_c w_{c′} Φ⁽⁴⁾(c, c′; i, j)`.
#[derive(Clone, Debug)]
pub struct QuarticForceConstantBlock {
    /// `blocks[p]`, a `3N_super × 3N_super` matrix (Eh/bohr⁴ per unit of the
    /// two probes' amplitudes).
    pub blocks: Vec<Matrix>,
    /// The probe pairs, in the order of `blocks`.
    pub pairs: Vec<(DisplacementProbe, DisplacementProbe)>,
    /// Atoms in the primitive cell.
    pub primitive_atoms: usize,
    /// BvK replication the supercell DOF live on.
    pub replication: [usize; 3],
    /// The displacement used (bohr).
    pub step: f64,
    /// The mixed-partial residual over whichever first-index exchanges this
    /// request contains, and HOW MANY it could check.
    ///
    /// The identity is the full tensor's own,
    /// `Φ⁽⁴⁾(c, c′; c″, j) = Φ⁽⁴⁾(c, c″; c′, j)`, and it is computable here
    /// whenever the request holds the two pairs `(c, c′)` and `(c, c″)`. A
    /// request that holds no such two entries checks nothing, and
    /// [`IntegrabilityCoverage::value`] returns `None` there rather than
    /// `0.0` — an unchecked request must not read as a clean one. Before
    /// this route carried no coverage marker at all, so every
    /// restricted `Φ⁽⁴⁾` read as clean by omission.
    pub integrability: IntegrabilityCoverage,
    /// Acoustic-sum-rule residual of the twice-differentiated Hessian —
    /// available on every request, since it needs no index pairing.
    pub acoustic_residual: f64,
    /// Analytic supercell Hessians evaluated.
    pub hessian_evaluations: usize,
    /// Whether every displaced Hessian's response solve converged (design §2.2).
    pub converged: bool,
    /// The solver's `WARNING [cpscf]` lines, deduplicated.
    pub warnings: Vec<String>,
}

/// Compute only the requested part of `Φ⁽⁴⁾`.
///
/// The BLOCK and DIRECTION entry point. A pair of DISTINCT probes costs four
/// analytic supercell Hessians (the corners of one mixed stencil); a pair of
/// EQUAL probes costs two plus the centre, which is shared across every such
/// pair in one request. Against the full tensor's
/// `1 + 2n + 4·binom(n,2)` Hessians for `n = 3·N_primitive`, a single
/// mode-resolved pair is four — the same saving, and for the same reason, as
/// the cubic route's two.
///
/// The equal-probe case is detected from the RESOLVED direction vectors, not
/// from the enum, so `Coordinate(c)` paired with the unit `Direction` on the
/// same axis takes the three-point stencil too rather than a four-corner one
/// whose two off-diagonal corners are the same geometry.
///
/// # What a restricted request can still MEASURE
///
/// [`QuarticForceConstantBlock::integrability`] carries the full tensor's own
/// mixed-partial identity over whichever exchanges the request contains: two
/// entries `(c, c′)` and `(c, c″)` sharing one first coordinate give
/// `Φ⁽⁴⁾(c, c′; c″, j) = Φ⁽⁴⁾(c, c″; c′, j)`, which exchanges an index the
/// FINITE DIFFERENCE produced with one the ANALYTIC HESSIAN produced. Ask for
/// such a pair of entries and the request diagnoses itself; ask for one entry
/// and it cannot, which is reported as `checked = 0` and
/// [`IntegrabilityCoverage::value`] `== None` rather than as a residual of
/// `0.0`. The acoustic sum rule needs no pairing and is on every request.
///
/// # Errors
/// Molecular input, a step outside `0 < h < 0.1` bohr, an empty request, a
/// probe outside the home block, a direction of the wrong length or the zero
/// vector, or a non-finite force constant.
pub fn periodic_quartic_force_constants_for(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &GeneratedScfOptions,
    step: f64,
    pairs: &[(DisplacementProbe, DisplacementProbe)],
) -> Result<QuarticForceConstantBlock> {
    if pairs.is_empty() {
        return Err(GxtbError::InvalidInput(
            "quartic force constants: no displacement pair was requested. An empty request has \
             no answer, and returning an empty tensor would read like a computed one"
                .to_string(),
        ));
    }
    let displacements =
        SupercellDisplacements::new(calculator, primitive, replication, scf_options, step)?;
    quartic_probe_report(displacements, replication, step, pairs)
}

fn quartic_probe_report(
    mut displacements: SupercellDisplacements<'_>,
    replication: [usize; 3],
    step: f64,
    pairs: &[(DisplacementProbe, DisplacementProbe)],
) -> Result<QuarticForceConstantBlock> {
    let home = displacements.home_coordinates();
    let dof = displacements.supercell_dof();

    // The centre is shared by every equal-probe pair, so it is evaluated at
    // most once per request and only when one of them exists.
    let mut centre: Option<Matrix> = None;
    let mut blocks = Vec::with_capacity(pairs.len());
    for (left, right) in pairs {
        let (left_direction, left_norm) = left.resolve(home, dof)?;
        let (right_direction, right_norm) = right.resolve(home, dof)?;
        let left_unit: Vec<f64> = left_direction.iter().map(|v| v / left_norm).collect();
        let right_unit: Vec<f64> = right_direction.iter().map(|v| v / right_norm).collect();
        let scale = left_norm * right_norm;
        let same = left_unit.iter().zip(right_unit.iter()).all(|(a, b)| a == b);

        let mut derivative = Matrix::zeros(dof, dof);
        if same {
            // Three-point second difference along one direction. Lower noise
            // than a four-corner stencil at the same step, and it reuses the
            // undisplaced Hessian.
            if centre.is_none() {
                centre = Some(displacements.hessian_at(&[])?);
            }
            let zero = centre.as_ref().expect("centre was just evaluated");
            let plus = displacements.hessian_at(&[(&left_unit, step)])?;
            let minus = displacements.hessian_at(&[(&left_unit, -step)])?;
            let factor = scale / (step * step);
            for i in 0..dof {
                for j in 0..dof {
                    derivative[(i, j)] =
                        (plus[(i, j)] - 2.0 * zero[(i, j)] + minus[(i, j)]) * factor;
                }
            }
        } else {
            let pp = displacements.hessian_at(&[(&left_unit, step), (&right_unit, step)])?;
            let pm = displacements.hessian_at(&[(&left_unit, step), (&right_unit, -step)])?;
            let mp = displacements.hessian_at(&[(&left_unit, -step), (&right_unit, step)])?;
            let mm = displacements.hessian_at(&[(&left_unit, -step), (&right_unit, -step)])?;
            let factor = scale / (4.0 * step * step);
            for i in 0..dof {
                for j in 0..dof {
                    derivative[(i, j)] =
                        (pp[(i, j)] - pm[(i, j)] - mp[(i, j)] + mm[(i, j)]) * factor;
                }
            }
        }
        for i in 0..dof {
            for j in 0..dof {
                if !derivative[(i, j)].is_finite() {
                    return Err(GxtbError::InvalidInput(format!(
                        "non-finite quartic force constant at ({}, {}, {i}, {j})",
                        left.label(),
                        right.label()
                    )));
                }
            }
        }
        blocks.push(derivative);
    }

    let integrability = quartic_integrability_coverage(pairs, &blocks);
    let acoustic = acoustic_residual(&blocks);
    if !acoustic.is_finite() || !integrability.residual.is_finite() {
        return Err(GxtbError::InvalidInput(
            "non-finite quartic force-constant residuals".to_string(),
        ));
    }
    Ok(QuarticForceConstantBlock {
        blocks,
        pairs: pairs.to_vec(),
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

impl QuarticForceConstantBlock {
    /// Largest `|Φ⁽⁴⁾|` in the requested part.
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

    /// Contract the remaining two indices, giving the fully mode-resolved
    /// scalar `Φ⁽⁴⁾[v, w, x, y]` for each requested pair `(v, w)` — what a
    /// four-phonon rate consumes.
    ///
    /// # Errors
    /// [`GxtbError::DimensionMismatch`] when either vector is not
    /// `3·N_super` long.
    pub fn contract(&self, left: &[f64], right: &[f64]) -> Result<Vec<f64>> {
        let dof = self.blocks.first().map_or(0, Matrix::nrows);
        for (label, vector) in [("left", left), ("right", right)] {
            if vector.len() != dof {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("quartic contraction {label} vector"),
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
impl QuarticForceConstants {
    /// Read a component by four cell-major supercell coordinates.
    /// Translate all four cells together to bring the first to the origin.
    /// A two-home-coordinate result returns `None` for an uncomputed block.
    pub fn component(&self, coordinates: [usize; 4]) -> Option<f64> {
        let home = self.primitive_atoms.checked_mul(3)?;
        let cells = self.replication.into_iter().try_fold(1, usize::checked_mul)?;
        let dof = cells.checked_mul(home)?;
        if dof == 0 || coordinates.iter().any(|&index| index >= dof) {
            return None;
        }
        let [_, ny, nz] = self.replication;
        let decode = |index: usize| {
            let cell = index / home;
            [cell / nz / ny, cell / nz % ny, cell % nz]
        };
        let origin = decode(coordinates[0]);
        let [a, b, c, d] = coordinates.map(|index| {
            let cell = decode(index);
            let shifted: [usize; 3] = std::array::from_fn(|axis| {
                if cell[axis] >= origin[axis] {
                    cell[axis] - origin[axis]
                } else {
                    self.replication[axis] - (origin[axis] - cell[axis])
                }
            });
            ((shifted[0] * ny + shifted[1]) * nz + shifted[2]) * home + index % home
        });
        let block = self.constants.get(a)?.get(b)?;
        (c < block.nrows() && d < block.ncols()).then(|| block[(c, d)])
    }


    /// Largest `|Φ⁽⁴⁾|`, Eh/bohr⁴ — the scale the residuals must be read
    /// against.
    pub fn magnitude(&self) -> f64 {
        let mut worst = 0.0f64;
        for row in &self.constants {
            for block in row {
                for i in 0..block.nrows() {
                    for j in 0..block.ncols() {
                        worst = worst.max(block[(i, j)].abs());
                    }
                }
            }
        }
        worst
    }

    /// Self-describing export for four-phonon post-processing: a header that
    /// states every convention a reader would otherwise have to guess, then
    /// one line per entry above `threshold` as `c c' i j value`.
    ///
    /// A tensor whose conventions are not in the file is not a material, so
    /// the header carries the DOF layout, the supercell, the units, the
    /// stencil, the threshold and BOTH measured residuals. The residuals in
    /// particular travel with the data because this is a second difference:
    /// a reader who does not know the integrability residual cannot know how
    /// many digits of the numbers below are real.
    pub fn export_text(&self, threshold: f64) -> Result<String> {
        let mut bytes = Vec::new();
        self.write_text(&mut bytes, threshold)?;
        Ok(String::from_utf8(bytes).expect("tensor export writes only UTF-8"))
    }

    /// Write the tensor in text format and propagate I/O failures.
    pub fn write_text(&self, writer: &mut (impl std::io::Write + ?Sized), threshold: f64) -> Result<()> {
        if !(threshold.is_finite() && threshold >= 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "quartic export threshold must be finite and non-negative, got {threshold}"
            )));
        }
        let home = 3 * self.primitive_atoms;
        let second = self.constants.first().map_or(0, Vec::len);
        if self.constants.len() != home || self.constants.iter().any(|row| row.len() != second) {
            return Err(GxtbError::InvalidInput(format!(
                "quartic export requires {home} home-coordinate rows of equal length"
            )));
        }
        let dof_super = self
            .constants
            .first()
            .and_then(|row| row.first())
            .map(|block| block.nrows())
            .unwrap_or(0);
        if dof_super == 0
            || (second != home && second != dof_super)
            || self
                .constants
                .iter()
                .flatten()
                .any(|block| block.nrows() != dof_super || block.ncols() != dof_super)
        {
            return Err(GxtbError::InvalidInput(
                "quartic export requires home or supercell columns and square supercell blocks"
                    .into(),
            ));
        }
        let mut text = String::new();
        text.push_str("# gxtb-rs periodic quartic force constants (Eh/bohr^4)\n");
        text.push_str(&format!(
            "# replication {} {} {}; primitive atoms {}; supercell DOF {}\n",
            self.replication[0],
            self.replication[1],
            self.replication[2],
            self.primitive_atoms,
            dof_super
        ));
        text.push_str(&format!(
            "# DOF layout: index = 3*atom + axis, axis in (x, y, z); supercell atoms are\n\
             #   CELL-MAJOR (cell*3*nat_primitive + 3*atom + axis), cells enumerated\n\
             #   lexicographically over (n1, n2, n3) — the same convention as the cubic\n\
             #   export, so a solver can map j -> (kappa, T) without guessing\n\
             # Phi4(c, c'; i, j) = d^4 E / du_c du_c' du_i du_j\n"
        ));
        if second == dof_super {
            text.push_str(&format!(
                "# coverage: all cell quartets; c is a HOME-cell coordinate 0..{home}; \
                 c', i and j are supercell coordinates 0..{dof_super}\n"
            ));
        } else {
            text.push_str(&format!(
                "# coverage: two home coordinates; c and c' run over 0..{home}; \
                 i and j are supercell coordinates 0..{dof_super}\n"
            ));
        }
        match self.route {
            QuarticRoute::HessianDifferences { step } => {
                text.push_str(&format!(
                    "# stencil: SECOND central differences of the ANALYTIC supercell Hessian,\n\
                     #   step h = {:.6e} bohr; semi-analytic (finite-difference ledger)\n\
                     # Hessian evaluations: {}\n",
                    step, self.hessian_evaluations
                ));
                text.push_str(&format!(
                    "# measured residuals: integrability {:.6e}, acoustic sum rule {:.6e} \
                     Eh/bohr^4,\n\
                     #   against max |Phi4| = {:.6e}. A second difference amplifies the Hessian's\n\
                     #   own floor by 1/h^2, so read these BEFORE the numbers below.\n",
                    self.permutation_residual,
                    self.acoustic_residual,
                    self.magnitude()
                ));
            }
            QuarticRoute::Analytic => {
                text.push_str(&format!(
                    "# route: ANALYTIC 2n+2 quartic tensor on the BvK supercell (no displacement);\n\
                     #   {} sorted quadruples assembled, each scattered to its permutations\n\
                     # provenance: {:?}\n",
                    self.quadruple_evaluations, self.provenance
                ));
                text.push_str(&format!(
                    "# measured residuals: slot-order (permutation) asymmetry {:.6e}, acoustic sum \
                     rule {:.6e} Eh/bohr^4,\n\
                     #   against max |Phi4| = {:.6e}\n",
                    self.permutation_residual,
                    self.acoustic_residual,
                    self.magnitude()
                ));
            }
        }
        text.push_str(&format!("# threshold: |value| > {threshold:.6e}\n"));
        let entries = || {
            self.constants.iter().enumerate().flat_map(|(c, row)| {
                row.iter().enumerate().flat_map(move |(c_prime, block)| {
                    (0..dof_super).flat_map(move |i| {
                        (0..dof_super).map(move |j| (c, c_prime, i, j, block[(i, j)]))
                    })
                })
            })
        };
        let written = entries().filter(|entry| entry.4.abs() > threshold).count();
        // Say what the sparse listing leaves out (0.4.1, the same line as the
        // molecular exports): an omitted entry must not read as a missing one.
        let total = home * second * dof_super * dof_super;
        text.push_str(&format!(
            "# entries: {written} of the {total} (c, c', i, j) written; the {} with |value| <= \
             {threshold:.3e} are OMITTED and read as 0 (the symmetry zeros and the couplings \
             below the threshold)\n",
            total - written
        ));
        text.push_str("# columns: c c_prime i j value\n");
        writer.write_all(text.as_bytes())?;
        for (c, c_prime, i, j, value) in entries() {
            if value.abs() > threshold {
                writeln!(writer, "{c} {c_prime} {i} {j} {value:.12e}")?;
            }
        }
        Ok(())
    }
}

/// A `--quartic-fc` run: the tensor plus the judgements that decide whether
/// it can be trusted (design §11c — the thresholds live here, not in `cli.rs`,
/// so every surface receives the same diagnosis).
pub struct QuarticForceConstantReport {
    /// The fourth-order force constants.
    pub constants: QuarticForceConstants,
    /// Which route produced them.
    pub route: QuarticRoute,
    /// Every line a surface prints, in order.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold.
    pub warnings: Vec<String>,
    /// Whether every displaced Hessian's response solve converged (design §2.2).
    pub converged: bool,
}

/// Integrability residual above this FRACTION of `max |Φ⁽⁴⁾|` is a warning.
///
/// A fraction rather than an absolute: the second difference's noise scales
/// with the tensor, and an absolute bound would fire on every stiff system
/// and never on a soft one.
pub const INTEGRABILITY_WARNING_FRACTION: f64 = 1.0e-2;

/// Acoustic-sum-rule residual above this fraction of `max |Φ⁽⁴⁾|` is a
/// warning.
pub const ACOUSTIC_WARNING_FRACTION: f64 = 1.0e-2;

/// The analytic route's slot-order asymmetry bar (relative to `max |Φ⁽⁴⁾|`):
/// the molecular quartic gate's `1e-7`, an identity of the exact tensor.
pub const ANALYTIC_PERMUTATION_TOLERANCE: f64 = 1.0e-7;

/// The analytic route's acoustic-sum-rule bar (relative to `max |Φ⁽⁴⁾|`): the
/// molecular quartic gate's translational bar.
pub const ANALYTIC_ACOUSTIC_TOLERANCE: f64 = 1.0e-7;

impl QuarticForceConstantReport {
    /// The displacement of the Hessian-difference route, `None` for the
    /// analytic one.
    pub fn step(&self) -> Option<f64> {
        self.route.step()
    }
}

/// Compute all cell quartets of `Φ⁽⁴⁾` on the chosen route and report
/// the two residuals against the tensor's scale. Storage fixes only the
/// first coordinate to its home cell. Use [`QuarticForceConstants::component`]
/// to read an arbitrary translated component.
///
/// `route` selects the analytic `2n+2` tensor (the default of every surface
/// for a closed-shell cell) or the Hessian-difference cross-gate route;
/// `options` are the analytic route's (ignored by the difference route), and
/// its permutation sampling is [`DEFAULT_QUARTIC_PERMUTATION_SAMPLES`].
///
/// # Errors
/// Everything the chosen route refuses.
pub fn periodic_quartic_force_constant_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &GeneratedScfOptions,
    route: QuarticRoute,
    options: &AnalyticQuarticOptions,
) -> Result<QuarticForceConstantReport> {
    let constants = match route {
        QuarticRoute::Analytic => periodic_quartic_force_constants_analytic_with_coverage(
            calculator,
            primitive,
            replication,
            scf_options,
            options,
            DEFAULT_QUARTIC_PERMUTATION_SAMPLES,
            QuarticCoverage::AllCellQuartets,
        )?,
        QuarticRoute::HessianDifferences { step } => {
            periodic_quartic_force_constants_with_coverage(
                calculator, primitive, replication, scf_options, step,
                QuarticCoverage::AllCellQuartets,
            )?
        }
    };
    let magnitude = constants.magnitude();
    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    for line in &constants.warnings {
        log.warn(line.clone());
    }
    if !constants.converged {
        log.warn(match route {
            QuarticRoute::HessianDifferences { .. } => {
                "WARNING [quartic] at least one displaced Hessian carries an unconverged response \
                 solve; every second difference below inherits that verdict"
            }
            QuarticRoute::Analytic => {
                "WARNING [quartic] at least one leg or pair response solve of the analytic \
                 quartic tensor did not converge; every constant below inherits that verdict"
            }
        });
    }
    match route {
        QuarticRoute::HessianDifferences { step } => {
            log.say(format!(
                "Periodic quartic force constants Phi4 ({}x{}x{} torus, {} analytic Hessians, \
                 step {:.3e} bohr)",
                replication[0], replication[1], replication[2], constants.hessian_evaluations, step
            ));
            log.say(
                "  SEMI-ANALYTIC: second differences of the analytic Hessian — the cross-gate \
                 route of the analytic (R,R,R,R) tensor (the default route)."
                    .to_string(),
            );
        }
        QuarticRoute::Analytic => {
            log.say(format!(
                "Periodic quartic force constants Phi4 ({}x{}x{} torus, {}; {} quadruples \
                 assembled)",
                replication[0],
                replication[1],
                replication[2],
                route.label(),
                constants.quadruple_evaluations
            ));
        }
    }
    log.say("  coverage: one home coordinate, all three other coordinates across the supercell");
    log.say(format!("  provenance: {:?}", constants.provenance));
    log.say(format!("  max |Phi4| = {magnitude:.6e} Eh/bohr^4"));
    let scale = magnitude.max(f64::MIN_POSITIVE);
    log.say(format!(
        "  {}: {:.6e} ({:.3} % of the scale)",
        match route {
            QuarticRoute::HessianDifferences { .. } => "integrability residual",
            QuarticRoute::Analytic => "slot-order asymmetry",
        },
        constants.permutation_residual,
        100.0 * constants.permutation_residual / scale
    ));
    log.say(format!(
        "  acoustic sum rule:      {:.6e} ({:.3} % of the scale)",
        constants.acoustic_residual,
        100.0 * constants.acoustic_residual / scale
    ));
    if let QuarticRoute::Analytic = route {
        // The analytic tensor's residuals are identities of the exact tensor:
        // hold them to the relative bars of the molecular quartic gates.
        if !(constants.permutation_residual <= ANALYTIC_PERMUTATION_TOLERANCE * scale) {
            log.warn(format!(
                "WARNING [quartic] two slot orders of one quadruple disagree by {:.3e} on a \
                 largest element of {magnitude:.3e} (above {ANALYTIC_PERMUTATION_TOLERANCE:.0e} \
                 relative); Phi4 is symmetric, so this is an assembly residual",
                constants.permutation_residual
            ));
        }
        if !(constants.acoustic_residual <= ANALYTIC_ACOUSTIC_TOLERANCE * scale) {
            log.warn(format!(
                "WARNING [quartic] the acoustic sum rule is violated by {:.3e} on a largest \
                 element of {magnitude:.3e} (above {ANALYTIC_ACOUSTIC_TOLERANCE:.0e} relative)",
                constants.acoustic_residual
            ));
        }
    } else {
        // Negated forms so a NaN warns.
        if !(constants.permutation_residual <= INTEGRABILITY_WARNING_FRACTION * scale) {
            log.warn(format!(
                "WARNING [quartic] the integrability residual is {:.3} % of max |Phi4|: \
                 exchanging a finite-difference index with an analytic-Hessian one does NOT \
                 commute at this step, so the two are not describing the same fourth \
                 derivative. Vary the step before using this tensor",
                100.0 * constants.permutation_residual / scale
            ));
        }
        if !(constants.acoustic_residual <= ACOUSTIC_WARNING_FRACTION * scale) {
            log.warn(format!(
                "WARNING [quartic] the acoustic sum rule is violated by {:.3} % of max |Phi4|: \
                 the twice-differentiated Hessian is not translation invariant, which a \
                 four-phonon solver will read as spurious scattering from rigid motion",
                100.0 * constants.acoustic_residual / scale
            ));
        }
    }
    if magnitude <= 0.0 {
        log.warn(
            "WARNING [quartic] every quartic constant is zero: either the cell is too \
             symmetric for this displacement set to see anything, or the stencil never moved \
             the Hessian"
                .to_string(),
        );
    }
    let (messages, warnings) = log.into_parts();
    Ok(QuarticForceConstantReport {
        converged: constants.converged,
        constants,
        route,
        messages,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_periodic_quartets_export_the_four_distinct_cell_sector() {
        use std::collections::BTreeMap;

        let cells = 8;
        let home = 3;
        let dof = home * cells;
        let mut terms = BTreeMap::new();
        // E = Σ_n (u_n−u_{n+1})(u_{n+2}−u_{n+3})(u_{n+4}−u_{n+5})(u_{n+6}−u_{n+7}).
        // Expand the independent energy polynomial; all factors have
        // different cell indices so each coefficient is a mixed derivative.
        for n in 0..cells {
            for mask in 0usize..16 {
                let mut q = std::array::from_fn(|slot| {
                    home * ((n + 2 * slot + ((mask >> slot) & 1)) % cells)
                });
                q.sort_unstable();
                *terms.entry(q).or_insert(0.0) += if mask.count_ones() % 2 == 0 { 1.0 } else { -1.0 };
            }
        }
        assert_eq!(terms.values().filter(|&&value| value != 0.0).count(), 30);
        let make_constants = |second| {
            let mut blocks = vec![vec![Matrix::zeros(dof, dof); second]; home];
            for q in canonical_quartic_indices(home, second, dof) {
                if let Some(&value) = terms.get(&q) {
                    insert_quartic_permutations(&mut blocks, q, value);
                }
            }
            QuarticForceConstants {
                constants: blocks,
                primitive_atoms: 1,
                replication: [cells, 1, 1],
                route: QuarticRoute::Analytic,
                provenance: Provenance::Analytic,
                permutation_residual: 0.0,
                acoustic_residual: 0.0,
                hessian_evaluations: 0,
                quadruple_evaluations: canonical_quartic_indices(home, second, dof).count(),
                converged: true,
                warnings: Vec::new(),
            }
        };
        let mut hessian = |shifts: &[(usize, f64)]| {
            let mut u = vec![0.0; dof];
            for &(i, value) in shifts {
                u[i] = value;
            }
            let mut matrix = Matrix::zeros(dof, dof);
            for (indices, &coefficient) in &terms {
                for (i, left) in indices.iter().enumerate() {
                    for (j, right) in indices.iter().enumerate() {
                        if i != j {
                            let remaining = indices.iter().enumerate().filter(|(k, _)| *k != i && *k != j);
                            matrix[(*left, *right)] += coefficient * remaining.map(|(_, &k)| u[k]).product::<f64>();
                        }
                    }
                }
            }
            Ok(matrix)
        };
        let (difference, evaluations) = quartic_hessian_stencils(home, dof, dof, 1.0 / 32.0, &mut hessian).unwrap();
        assert_eq!(evaluations, 1 + 2 * home + 2 * home * (2 * dof - home - 1));
        let restricted = make_constants(home);
        let complete = make_constants(dof);
        assert_eq!(difference, complete.constants);
        assert_eq!(restricted.magnitude(), 0.0);
        assert_eq!(restricted.component([0, 6, 12, 18]), None);
        assert_eq!(complete.component([0, 6, 12, 18]), Some(8.0));
        assert_eq!(complete.component([15, 9, 3, 21]), Some(8.0));
        assert_eq!(complete.component([0, dof, 0, 0]), None);

        let patterns = [[1., 0., 1., 0., 1., 0., 1., 0.], [2.7, 1.7, 2.7, 1.7, 2.7, 1.7, 2.7, 1.7]];
        for u in patterns {
            let mut energy = 0.0;
            for a in 0..cells {
                for b in 0..cells {
                    for c in 0..cells {
                        let mut translation = 0.0;
                        for d in 0..cells {
                            let value = complete.component([a, b, c, d].map(|cell| home * cell)).unwrap();
                            energy += value * u[a] * u[b] * u[c] * u[d] / 24.0;
                            translation += value;
                        }
                        assert_eq!(translation, 0.0);
                    }
                }
            }
            assert!((energy - 8.0).abs() < 1.0e-11, "quartic energy {energy}");
        }
        let export = complete.export_text(0.0).unwrap();
        assert!(export.contains("# coverage: all cell quartets;"));
        assert!(export.lines().any(|line| line == "0 6 12 18 8.000000000000e0"));
        assert!(!restricted.export_text(0.0).unwrap().lines().any(|line| !line.starts_with('#')));
    }

    use crate::ParameterStore;
    use crate::molecule::Atom;
    use crate::periodic::Lattice;

    #[test]
    fn periodic_probe_stencils_preserve_bond_amplitudes_and_translation_nulls() {
        use crate::phonon::cubic::cubic_probe_report;

        const DOF: usize = 12;
        fn exact_hessian(base: &Molecule, shifted: &Molecule) -> Result<Matrix> {
            let dx = |atom: usize| {
                shifted.atoms()[atom].position[0] - base.atoms()[atom].position[0]
            };
            let mut result = Matrix::zeros(DOF, DOF);
            for atom in [0, 2] {
                let extension = dx(atom + 1) - dx(atom);
                let curvature = 0.6 * extension + 0.6 * extension.powi(2);
                let first = 3 * atom;
                let second = first + 3;
                result[(first, first)] = curvature;
                result[(second, second)] = curvature;
                result[(first, second)] = -curvature;
                result[(second, first)] = -curvature;
            }
            Ok(result)
        }

        let calculator = calculator();
        let molecule = Molecule::from_xyz_str(
            "2\nPeriodic bond pair\nH 0 0 0\nH 1.4 0 0\n",
            crate::CoordinateUnit::Bohr,
        ).unwrap().with_cell(
            Lattice::new([[5.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 9.0]]).unwrap(),
        );
        let replication = [2, 1, 1];
        let step = 1.0 / 32.0;
        let scf = GeneratedScfOptions::default();
        let evaluator = || SupercellDisplacements::new(&calculator, &molecule, replication, &scf, step)
            .unwrap().with_hessian_provider(exact_hessian);
        let basis_probe = |index, value| {
            let mut vector = vec![0.0; DOF];
            vector[index] = value;
            DisplacementProbe::Direction(vector)
        };
        let p = basis_probe(0, 1.0);
        let q = basis_probe(3, 2.0);
        let small = 2.0_f64.powi(-600);
        let large = 2.0_f64.powi(600);
        let translation: [f64; DOF] = std::array::from_fn(|i| if i % 3 == 0 { 1.0 } else { 0.0 });
        let t = DisplacementProbe::Direction(translation.to_vec());
        let cubic = cubic_probe_report(evaluator(), replication, step, &[
            p.clone(), basis_probe(0, 2.0), t.clone(), basis_probe(0, small), basis_probe(0, large)
        ]).unwrap();
        let quartic = quartic_probe_report(evaluator(), replication, step, &[
            (p.clone(), q.clone()), (basis_probe(0, 2.0), q.clone()),
            (q.clone(), p.clone()), (p.clone(), p.clone()),
            (p.clone(), basis_probe(0, -3.0)), (p.clone(), t),
            (basis_probe(0, small), basis_probe(3, 2.0 * large)),
        ]).unwrap();
        assert_eq!(cubic.hessian_evaluations, 10);
        assert_eq!(quartic.hessian_evaluations, 27);
        assert!(cubic.converged && quartic.converged);
        assert_eq!(cubic.integrability.value(), None);
        assert_eq!(quartic.integrability.value(), None);
        assert_eq!(cubic.acoustic_residual, 0.0);
        assert_eq!(quartic.acoustic_residual, 0.0);

        let left = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -2.0, 1.0, 0.0, 3.0, -1.0, 2.0];
        let right = [-1.0, 0.0, 2.0, 3.0, 1.0, -2.0, 4.0, 0.0, 1.0, -3.0, 2.0, 0.0];
        let pair_factor = (left[3] - left[0]) * (right[3] - right[0]);
        let scale = 2.0_f64.powi(20);
        let scaled_left = left.map(|v| v * scale);
        let scaled_right = right.map(|v| v / scale);
        let cubic_exact = [-0.6, -1.2, 0.0, -0.6 * small, -0.6 * large];
        let quartic_exact = [-2.4, -4.8, -2.4, 1.2, -3.6, 0.0, -2.4];

        let mut error = 0.0_f64;
        for (a, b) in [(&left, &right), (&right, &left), (&scaled_left, &scaled_right)] {
            for (actual, expected) in cubic.contract(a, b).unwrap().into_iter().zip(cubic_exact)
                .chain(quartic.contract(a, b).unwrap().into_iter().zip(quartic_exact))
            {
                let expected = expected * pair_factor;
                if expected == 0.0 {
                    assert!(actual.abs() < 2.0e-12);
                } else {
                    error = error.max((actual / expected - 1.0).abs());
                }
            }
        }
        for (a, b) in [(&translation, &right), (&left, &translation)] {
            assert!(cubic.contract(a, b).unwrap().into_iter().all(|v| v == 0.0));
            assert!(quartic.contract(a, b).unwrap().into_iter().all(|v| v == 0.0));
        }
        assert!(error < 2.0e-12);
        println!("periodic cubic and quartic directional derivatives, max relative error {error:.3e}");
    }

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// Distorted NaCl: the inversion-broken geometry gives NONZERO quartic
    /// constants (an ideal rock-salt cell zeroes many of them by symmetry —
    /// the invariant-probe trap this crate has been caught by before).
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

    /// The input validation, which is cheap and worth having standing: a
    /// molecule, and a step outside the usable window, are typed refusals.
    #[test]
    fn quartic_force_constants_refuse_a_molecule_and_a_bad_step() {
        let calc = calculator();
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
        let options = GeneratedScfOptions::default();
        let error = periodic_quartic_force_constants(
            &calc,
            &molecular,
            [1, 1, 1],
            &options,
            DEFAULT_QUARTIC_STEP,
        )
        .expect_err("a molecule has no cell");
        assert!(error.to_string().contains("--anharm"), "{error}");

        let periodic = distorted_nacl();
        for bad in [0.0, -1.0e-3, 0.5, f64::NAN] {
            assert!(
                periodic_quartic_force_constants(&calc, &periodic, [1, 1, 1], &options, bad)
                    .is_err(),
                "step {bad} must be refused"
            );
        }
    }

    /// The export is self-describing and thresholds correctly. Built from a
    /// synthetic tensor so the gate is standing rather than a calibration
    /// run — the header is the part a reader depends on, and it must not be
    /// able to go out of date behind an `#[ignore]`.
    #[test]
    fn the_export_states_its_conventions_and_applies_its_threshold() {
        let dof = 6;
        let home = 6;
        let mut constants: Vec<Vec<Matrix>> = (0..home)
            .map(|_| (0..home).map(|_| Matrix::zeros(dof, dof)).collect())
            .collect();
        constants[0][1][(2, 3)] = 1.0e-2;
        constants[1][0][(2, 3)] = 1.0e-2;
        constants[0][0][(0, 0)] = 1.0e-9; // below the threshold used below
        let tensor = QuarticForceConstants {
            constants,
            primitive_atoms: 2,
            replication: [1, 1, 1],
            route: QuarticRoute::HessianDifferences {
                step: DEFAULT_QUARTIC_STEP,
            },
            provenance: Provenance::FiniteDifference {
                step: DEFAULT_QUARTIC_STEP,
            },
            permutation_residual: 3.0e-5,
            acoustic_residual: 1.0e-6,
            hessian_evaluations: 73,
            quadruple_evaluations: 0,
            converged: true,
            warnings: Vec::new(),
        };
        let text = tensor.export_text(1.0e-8).expect("export");
        for required in [
            "gxtb-rs periodic quartic force constants (Eh/bohr^4)",
            "DOF layout: index = 3*atom + axis",
            "Phi4(c, c'; i, j)",
            "SECOND central differences",
            "semi-analytic",
            "integrability",
            "acoustic sum rule",
            "columns: c c_prime i j value",
            "# entries: 2 of the ",
        ] {
            assert!(
                text.contains(required),
                "the export header lost {required:?}:\n{text}"
            );
        }
        let entries: Vec<&str> = text
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
            .collect();
        assert_eq!(
            entries.len(),
            2,
            "exactly the two above-threshold entries should be written: {entries:?}"
        );
        assert!(
            entries
                .iter()
                .all(|line| line.ends_with("1.000000000000e-2"))
        );
        // The magnitude the header quotes is the tensor's own.
        assert!((tensor.magnitude() - 1.0e-2).abs() < 1.0e-18);
        assert!(tensor.export_text(-1.0).is_err(), "a negative threshold");
    }

    /// The calibration run: 73 analytic supercell Hessians on the distorted
    /// two-atom cell. Gates integrability, the acoustic sum rule and
    /// non-vacuity, all against the tensor's OWN scale — an absolute bound
    /// would be meaningless for a second difference.
    #[test]
    #[ignore = "runtime: 73 analytic supercell Hessians (~1 h); run explicitly for quasi-harmonic expansion and thermal transport calibration"]
    fn distorted_nacl_quartic_constants_satisfy_integrability_and_asr() {
        let calc = calculator();
        let primitive = distorted_nacl();
        let options = GeneratedScfOptions::default();
        let report = periodic_quartic_force_constant_report(
            &calc,
            &primitive,
            [1, 1, 1],
            &options,
            QuarticRoute::HessianDifferences {
                step: DEFAULT_QUARTIC_STEP,
            },
            &AnalyticQuarticOptions::default(),
        )
        .expect("quartic force constants");
        for line in &report.messages {
            eprintln!("QUARTIC {line}");
        }
        let magnitude = report.constants.magnitude();
        assert!(
            magnitude > 1.0e-3,
            "quartic constants collapsed ({magnitude:.3e}) - vacuous probe"
        );
        assert!(
            report.constants.permutation_residual
                < INTEGRABILITY_WARNING_FRACTION * 10.0 * magnitude,
            "integrability broken at {:.3e} against a scale of {magnitude:.3e}",
            report.constants.permutation_residual
        );
        assert!(
            report.constants.acoustic_residual < ACOUSTIC_WARNING_FRACTION * 10.0 * magnitude,
            "quartic ASR broken at {:.3e} against a scale of {magnitude:.3e}",
            report.constants.acoustic_residual
        );
        assert_eq!(report.constants.hessian_evaluations, 1 + 2 * 6 + 4 * 15);
    }
}
