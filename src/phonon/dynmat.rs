// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Force constants from the analytic supercell Hessian, and the mass-weighted
//! dynamical matrix `D(q)` on the commensurate BvK grid.
//!
//! # Conventions (all load-bearing)
//!
//! - `blocks[Δ]` is `Φ(0κα; Δκ'β)` in Eh/bohr², rows = base-cell DOF `3κ+α`,
//!   columns = displaced-cell DOF `3κ'+β`, with Δ the LINEAR cell index of
//!   [`super::supercell::Supercell`]'s lexicographic (third-fastest) rule.
//! - `q` is FRACTIONAL, in units of the PRIMITIVE reciprocal vectors, so the
//!   Fourier phase is `exp(+i·2π·q·Δ)` over integer cell coordinates — no
//!   cartesian vectors enter. Only commensurate `q` (each `q_i·N_i` integer)
//!   is accepted here; interpolation between grid points lives in
//!   [`super::dd_split`] (the Gonze–Lee route), never in this raw transform.
//! - `D(q) = (m_κ m_κ')^{-1/2} Σ_Δ Φ(Δ) e^{iq·Δ}` — the plan's
//!   `D(q) = Σ_T Φ(T) e^{iq·T}` convention, mass-weighted.
//!
//! # Hermiticity is asserted, not imposed
//!
//! `D(q)` is accumulated complex and its Hermiticity CHECKED afterwards
//! (tolerance 1e-8 Eh/bohr², the plan's default calibration against the
//! CG-residual floor of the underlying Hessian solves). Symmetrizing first
//! would make the check pass vacuously — the D(q)-hermitization lesson the
//! plan records from its own review rounds.

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::phonon::supercell::Supercell;

/// Hermiticity tolerance for the assembled `D(q)` (Eh/bohr², mass-unweighted
/// scale; calibrated to the analytic Hessian's CG residual floor).
const HERMITICITY_TOLERANCE: f64 = 1.0e-8;

/// Real-space force constants on the BvK torus.
pub struct ForceConstants {
    /// Replication `[N₁, N₂, N₃]` the blocks live on.
    pub replication: [usize; 3],
    /// Atoms per primitive cell.
    pub primitive_atoms: usize,
    /// `Φ(0κα; Δκ'β)` per linear cell index Δ (`3·nat × 3·nat` each).
    pub blocks: Vec<Matrix>,
    /// Every response solve behind the Hessian these came from converged
    /// (design §2.2). `true` for routes with no solve (the frozen-phonon FD
    /// builder, the synthetic test constructors). Until a review (H3)
    /// the analytic route read `analytic_hessian`, which DROPS its CPHF
    /// verdict, so no phonon report could say whether its spectrum was built
    /// on a converged response.
    pub converged: bool,
    /// The `WARNING [cpscf]` lines of those solves, verbatim, for the reports
    /// downstream to re-emit.
    pub warnings: Vec<String>,
    /// Worst deviation of any base-cell copy of a block from the average
    /// (Eh/bohr²) — the translation-violation warning translation-invariance measure. `None` when the
    /// source computed only the base-cell row (the frozen-phonon FD route),
    /// where the measure does not exist.
    pub translation_invariance: Option<f64>,
    /// Worst `|Φ(Δ)_{rc} − Φ(−Δ)_{cr}|` (Eh/bohr²) REMOVED by pair
    /// symmetrization. The BUILDERS set it as follows: `None` on the analytic
    /// route, where the property holds by construction (the supercell Hessian
    /// is symmetric and the base-cell average preserves that exactly — so
    /// `D(q)` Hermiticity is ASSERTED there, never imposed); `Some` on the
    /// frozen-phonon FD route, whose gradient finite differences carry
    /// ~1e-7-level asymmetry noise that would otherwise trip the honest
    /// Hermiticity assert. [`apply_acoustic_sum_rule`] then maxes in what its
    /// own re-symmetrization pass removed, on EVERY route — so after ASR the
    /// analytic route carries a measured value too, and the phonon suite
    /// gates it at ≤1e-8 Eh/bohr² (the “no-op by construction” claim as a
    /// number, not a comment).
    pub symmetrization_residual: Option<f64>,
}

/// Extract `Φ(Δ)` from a full supercell Hessian by averaging the
/// translation-equivalent blocks, and measure how badly translation symmetry
/// was broken before the averaging (the translation-violation warning gate's number: a Fourier
/// transform would silently average the violation away, so it is measured
/// FIRST).
pub fn force_constants_from_supercell_hessian(
    hessian: &Matrix,
    supercell: &Supercell,
) -> Result<ForceConstants> {
    let nat = supercell.primitive_atoms;
    let dof = 3 * nat;
    let cells = supercell.cell_count();
    let total = dof * cells;
    if hessian.nrows() != total || hessian.ncols() != total {
        return Err(GxtbError::DimensionMismatch {
            context: "supercell Hessian for force-constant extraction".to_string(),
            expected: format!("{total}x{total}"),
            actual: format!("{}x{}", hessian.nrows(), hessian.ncols()),
        });
    }

    let mut blocks = vec![Matrix::zeros(dof, dof); cells];
    // Average over the `cells` base copies of each Δ block.
    for base in 0..cells {
        let base_cell = supercell.cells[base];
        for delta in 0..cells {
            let delta_cell = supercell.cells[delta];
            let target = supercell.linear([
                base_cell[0] as i64 + delta_cell[0] as i64,
                base_cell[1] as i64 + delta_cell[1] as i64,
                base_cell[2] as i64 + delta_cell[2] as i64,
            ]);
            let block = &mut blocks[delta];
            for row in 0..dof {
                for column in 0..dof {
                    block[(row, column)] += hessian[(base * dof + row, target * dof + column)];
                }
            }
        }
    }
    let scale = 1.0 / cells as f64;
    for block in &mut blocks {
        for row in 0..dof {
            for column in 0..dof {
                block[(row, column)] *= scale;
            }
        }
    }

    // the translation-violation warning: worst per-entry deviation of any copy from its average.
    let mut invariance = 0.0f64;
    for base in 0..cells {
        let base_cell = supercell.cells[base];
        for delta in 0..cells {
            let delta_cell = supercell.cells[delta];
            let target = supercell.linear([
                base_cell[0] as i64 + delta_cell[0] as i64,
                base_cell[1] as i64 + delta_cell[1] as i64,
                base_cell[2] as i64 + delta_cell[2] as i64,
            ]);
            let block = &blocks[delta];
            for row in 0..dof {
                for column in 0..dof {
                    let copy = hessian[(base * dof + row, target * dof + column)];
                    // `total_cmp`, not `f64::max`, for the same reason
                    // `acoustic_sum_rule_residual` below gives: the translation-violation warning number
                    // is a QUALITY measure, and `f64::max` would swallow a NaN
                    // block into the largest finite deviation.
                    let deviation = (copy - block[(row, column)]).abs();
                    if deviation.total_cmp(&invariance).is_gt() {
                        invariance = deviation;
                    }
                }
            }
        }
    }

    Ok(ForceConstants {
        replication: supercell.replication,
        primitive_atoms: nat,
        blocks,
        translation_invariance: Some(invariance),
        symmetrization_residual: None,
        converged: true,
        warnings: Vec::new(),
    })
}

/// The production route: analytic Γ Hessian of the BvK supercell → `Φ(Δ)`.
/// One SCF + one analytic Hessian, exact for every commensurate `q` (the
/// supercell-folding identity — see the module docs for why no per-q solver
/// exists here). An open shell takes its reference on the k-point mesh of the
/// torus, so that the averaged blocks are copies of one another.
pub fn force_constants_from_supercell(
    calculator: &crate::calculator::GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &crate::integrals::GeneratedScfOptions,
) -> Result<(ForceConstants, Supercell)> {
    // design §12 PERF instrumentation: one scope per CALL, so each
    // periodic property has a total to attribute its children against.
    let _profile = crate::profiler::profile_scope("phonon.force_constants_supercell");
    let supercell = crate::phonon::supercell::build_supercell(primitive, replication)?;
    let options = crate::dfpt::ground_state::bloch_reference_options(
        &supercell.molecule,
        replication,
        tightened_scf(scf_options),
    );
    // `analytic_hessian_report`, not `analytic_hessian`: the latter drops the
    // CPHF verdict, and every phonon report downstream needs it (design §2.2).
    let report =
        crate::hessian::analytic_hessian_report(calculator, &supercell.molecule, &options)?;
    let mut fc = force_constants_from_supercell_hessian(&report.cartesian, &supercell)?;
    fc.converged = report.converged;
    fc.warnings = report.warnings;
    Ok((fc, supercell))
}

/// Enforce the tight SCF tolerances every phonon route runs at (the
/// anharmonic track's rule, for the same reason): the CPHF response is built
/// at the SCF fixed point, so a loosely converged density feeds its residual
/// straight into the Hessian — the periodic Γ Hessian sector-ladder probe measured
/// e-1-to-e-2-level Hessian noise at the DEFAULT tolerances, dwarfing every
/// phonon gate. Only ever tightens; explicit tighter user settings survive.
pub(crate) fn tightened_scf(
    scf_options: &crate::integrals::GeneratedScfOptions,
) -> crate::integrals::GeneratedScfOptions {
    let mut options = scf_options.clone();
    options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-11);
    options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-9);
    options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-9);
    options
}

/// The acoustic-sum-rule residual `max_{καβ} |Σ_{Δκ'} Φ(0κα; Δκ'β)|`
/// (Eh/bohr²).
///
/// This is the periodic form of the translational sum rule
/// [`crate::hessian::rigid_body::translation_sum_rule_residual`] measures on
/// a molecular Cartesian Hessian: rigid translation of the whole crystal
/// leaves the energy invariant, so an exact `Φ` has it at zero, and whatever
/// is left is the force constants' own numerical quality. Reported on both
/// routes so the Γ-Hessian projection and the force-constant correction are
/// comparable rather than merely coexisting.
pub fn acoustic_sum_rule_residual(fc: &ForceConstants) -> f64 {
    let nat = fc.primitive_atoms;
    let mut worst = 0.0f64;
    for kappa in 0..nat {
        for alpha in 0..3 {
            let row = 3 * kappa + alpha;
            for beta in 0..3 {
                let mut sum = 0.0;
                for block in &fc.blocks {
                    for kp in 0..nat {
                        sum += block[(row, 3 * kp + beta)];
                    }
                }
                // total_cmp: a NaN entry must carry through to the measurement rather
                // than be swallowed by `f64::max`.
                if sum.abs().total_cmp(&worst).is_gt() {
                    worst = sum.abs();
                }
            }
        }
    }
    worst
}

/// What [`apply_acoustic_sum_rule_reported`] did, as numbers.
///
/// `#[must_use]`: the correction is applied in place whether or not this is
/// read, so dropping it silently discards the only record of the violation
/// that was removed -- which is the entire reason to call the `_reported`
/// entry instead of [`apply_acoustic_sum_rule`].
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct AcousticSumRuleReport {
    /// `max |Σ Φ|` BEFORE the correction (Eh/bohr²) — the force constants'
    /// translational-invariance error, the quantity the correction removes.
    pub residual_before: f64,
    /// `max |Σ Φ|` after the selected correction (Eh/bohr²).
    /// The on-site policy can leave half the asymmetric part of its on-site
    /// adjustment. The orthogonal policy leaves only arithmetic roundoff.
    pub residual_after: f64,
    /// Worst pair asymmetry `|Φ(Δ)_{rc} − Φ(−Δ)_{cr}|` averaged away
    /// (Eh/bohr²), measured at the policy's pair symmetrization step.
    pub symmetrization_removed: f64,
}

/// [`apply_acoustic_sum_rule`] with the residual MEASURED on both sides.
///
/// Prefer this at any production call site: the correction is only
/// interpretable next to the violation it removed, and the post-correction
/// residual is the number the acoustic-mode gates actually budget for.
pub fn apply_acoustic_sum_rule_reported(fc: &mut ForceConstants) -> AcousticSumRuleReport {
    let residual_before = acoustic_sum_rule_residual(fc);
    let symmetrization_removed = apply_acoustic_sum_rule(fc);
    AcousticSumRuleReport {
        residual_before,
        residual_after: acoustic_sum_rule_residual(fc),
        symmetrization_removed,
    }
}

/// Enforce the acoustic sum rule `Σ_{Δκ'} Φ(0κα; Δκ'β) = 0` by correcting the
/// self block `Φ(0κα; 0κβ)` — the standard projection, applied to the
/// on-site block only so every interatomic constant stays what the Hessian
/// said it was — followed by a pair re-symmetrization.
///
/// This is the periodic twin of the molecular Eckart projection
/// ([`crate::hessian::rigid_body`]): both remove the translational subspace
/// so the acoustic/rigid-body modes are zero by construction rather than by a
/// frequency cut. They differ in WHERE they act, and deliberately so — the
/// force-constant correction has to hold at every `q`, not only at Γ, so it
/// repairs `Φ` itself, while the Γ-Hessian route projects the one matrix it
/// has. At Γ the two agree to the size of the residual, which
/// [`apply_acoustic_sum_rule_reported`] reports so the claim is checkable
/// (and `the_gamma_hessian_projection_agrees_with_the_force_constant_asr`
/// below checks it).
///
/// Note there is NO rotational subspace here: under Born–von Kármán boundary
/// conditions the lattice is fixed in space, so rotating the basis rigidly
/// changes the energy and only the three acoustic (translational) modes are
/// exact zeros at Γ.
///
/// The second pass exists because the row-sum tensor `S_κ` being subtracted
/// is pure violation (exact force constants have `S_κ = 0`), and its
/// ANTISYMMETRIC part — FD noise on the frozen-phonon route, ~7e-7 Eh/bohr²
/// measured — would otherwise land in the on-site block and (correctly!)
/// trip the D(q) Hermiticity assert. Symmetrizing after the subtraction
/// removes that injected asymmetry at the price of a row-sum residual
/// `≤ ½·asym(S_κ)`; the post-ASR acoustic-mode gates budget for it (a 3.5e-7
/// residual is ≲0.8 cm⁻¹ on light atoms, within the ≤1 cm⁻¹ gates). On the
/// analytic route both effects are at the 5e-10 level — and instead of
/// trusting that claim, the pass MEASURES the worst pair asymmetry it
/// averages away, maxes it into
/// [`ForceConstants::symmetrization_residual`], and returns it; the phonon
/// suite gates the analytic route at ≤1e-8 Eh/bohr² (mass-weighted that is
/// ≲0.01 cm⁻¹ — a violation means the supercell Hessian itself went
/// asymmetric, which is structural, not noise).
pub fn apply_acoustic_sum_rule(fc: &mut ForceConstants) -> f64 {
    let nat = fc.primitive_atoms;
    for kappa in 0..nat {
        for alpha in 0..3 {
            let row = 3 * kappa + alpha;
            for beta in 0..3 {
                let mut sum = 0.0;
                for block in &fc.blocks {
                    for kp in 0..nat {
                        sum += block[(row, 3 * kp + beta)];
                    }
                }
                fc.blocks[0][(row, 3 * kappa + beta)] -= sum;
            }
        }
    }
    symmetrize_force_constant_pairs(fc)
}

/// The orthogonal, joint acoustic and pair-symmetry projection on the
/// Born–von Kármán supercell. If `T` contains the three normalized rigid
/// translations, it applies `P sym(Φ) P` with `P = I − T Tᵀ`. The correction
/// is distributed uniformly over translations, so it changes only the Γ
/// Fourier block of the pair-symmetric input at commensurate wave vectors.
/// On-site and interatomic constants can both change.
pub fn apply_projected_acoustic_sum_rule(fc: &mut ForceConstants) -> AcousticSumRuleReport {
    let residual_before = acoustic_sum_rule_residual(fc);
    let symmetrization_removed = symmetrize_force_constant_pairs(fc);
    let atoms = fc.primitive_atoms;
    let dof = 3 * atoms;
    let mut averages = vec![[0.0; 3]; dof];
    for block in &fc.blocks {
        for (row, directions) in averages.iter_mut().enumerate() {
            for (axis, mean) in directions.iter_mut().enumerate() {
                *mean += (0..atoms).map(|atom| block[(row, 3 * atom + axis)]).sum::<f64>();
            }
        }
    }
    let copies = atoms as f64 * fc.blocks.len() as f64;
    for value in averages.iter_mut().flatten() {
        *value /= copies;
    }
    let mut global = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in a..3 {
            let mean = (0..atoms)
                .map(|atom| 0.5 * (averages[3 * atom + a][b] + averages[3 * atom + b][a]))
                .sum::<f64>() / atoms as f64;
            global[a][b] = mean;
            global[b][a] = mean;
        }
    }
    for block in &mut fc.blocks {
        for (row, mean_row) in averages.iter().enumerate() {
            for (col, mean_col) in averages.iter().enumerate() {
                let (a, b) = (row % 3, col % 3);
                let correction = global[a][b] - (mean_row[b] + mean_col[a]);
                block[(row, col)] += correction;
            }
        }
    }
    AcousticSumRuleReport {
        residual_before,
        residual_after: acoustic_sum_rule_residual(fc),
        symmetrization_removed,
    }
}

fn symmetrize_force_constant_pairs(fc: &mut ForceConstants) -> f64 {
    // blocks[Δ] = blocks[−Δ]ᵀ, using the supercell's third-fastest wrap.
    let mut removed = 0.0f64;
    let [n1, n2, n3] = fc.replication;
    let dof = 3 * fc.primitive_atoms;
    let linear = |c1: usize, c2: usize, c3: usize| -> usize {
        let i1 = (n1 - c1) % n1;
        let i2 = (n2 - c2) % n2;
        let i3 = (n3 - c3) % n3;
        (i1 * n2 + i2) * n3 + i3
    };
    let mut delta = 0usize;
    for c1 in 0..n1 {
        for c2 in 0..n2 {
            for c3 in 0..n3 {
                let inverse = linear(c1, c2, c3);
                if inverse >= delta {
                    for row in 0..dof {
                        for column in 0..dof {
                            let a = fc.blocks[delta][(row, column)];
                            let b = fc.blocks[inverse][(column, row)];
                            // total_cmp, not f64::max: a NaN block entry must
                            // carry through to the measurement (max would swallow it and
                            // let the ≤1e-8 suite gate pass on corrupt data).
                            let asymmetry = (a - b).abs();
                            if asymmetry.total_cmp(&removed).is_gt() {
                                removed = asymmetry;
                            }
                            let average = 0.5 * (a + b);
                            fc.blocks[delta][(row, column)] = average;
                            fc.blocks[inverse][(column, row)] = average;
                        }
                    }
                }
                delta += 1;
            }
        }
    }
    fc.symmetrization_residual = Some(match fc.symmetrization_residual {
        // total_cmp again: a NaN measurement must survive the merge, not
        // vanish into `f64::max`.
        Some(previous) if previous.total_cmp(&removed).is_gt() => previous,
        _ => removed,
    });
    removed
}

/// The complex dynamical matrix, stored as (real, imaginary) parts.
#[derive(Debug)]
pub struct DynamicalMatrix {
    /// Real part (symmetric for a Hermitian `D(q)`), mass-weighted Eh/bohr².
    pub real: Matrix,
    /// Imaginary part (antisymmetric for a Hermitian `D(q)`).
    pub imag: Matrix,
}

/// `D(q)` at a commensurate fractional `q` (units of the primitive reciprocal
/// vectors). Refuses incommensurate `q`: the naive transform silently
/// distorts polar branches between grid points, so interpolation is ONLY
/// available through the dipole–dipole split
/// ([`super::dd_split::InterpolableForceConstants`], `--phonons-band`).
pub fn dynamical_matrix(
    fc: &ForceConstants,
    primitive: &Molecule,
    q_fractional: [f64; 3],
) -> Result<DynamicalMatrix> {
    let nat = fc.primitive_atoms;
    if primitive.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "dynamical matrix primitive molecule".to_string(),
            expected: format!("{nat} atoms"),
            actual: format!("{} atoms", primitive.len()),
        });
    }
    for (axis, (&q, &count)) in q_fractional.iter().zip(fc.replication.iter()).enumerate() {
        let scaled = q * count as f64;
        // Negated form: a NaN/Inf q must land in the refusal, not pass as
        // "commensurate" (NaN comparisons are false).
        if !((scaled - scaled.round()).abs() <= 1.0e-9) {
            return Err(GxtbError::InvalidInput(format!(
                "q = {q_fractional:?} is not commensurate with the {:?} supercell along \
                 axis {axis} (q_i*N_i = {scaled:.6}); on-grid q are exact here, and \
                 interpolation between them goes through the Gonze-Lee dipole-dipole \
                 split (--phonons-band / phonon::dd_split), never this raw transform \
                 (the phonon work)",
                fc.replication
            )));
        }
    }

    let dof = 3 * nat;
    let mut inverse_sqrt_mass = Vec::with_capacity(dof);
    for atom in primitive.atoms() {
        let mass = crate::hessian::atomic_mass(atom.atomic_number)?;
        for _ in 0..3 {
            inverse_sqrt_mass.push(1.0 / mass.sqrt());
        }
    }

    let [n1, n2, n3] = fc.replication;
    let mut real = Matrix::zeros(dof, dof);
    let mut imag = Matrix::zeros(dof, dof);
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut delta = 0usize;
    for c1 in 0..n1 {
        for c2 in 0..n2 {
            for c3 in 0..n3 {
                let phase = two_pi
                    * (q_fractional[0] * c1 as f64
                        + q_fractional[1] * c2 as f64
                        + q_fractional[2] * c3 as f64);
                let (sin, cos) = phase.sin_cos();
                let block = &fc.blocks[delta];
                for row in 0..dof {
                    for column in 0..dof {
                        let weighted = block[(row, column)]
                            * inverse_sqrt_mass[row]
                            * inverse_sqrt_mass[column];
                        real[(row, column)] += weighted * cos;
                        imag[(row, column)] += weighted * sin;
                    }
                }
                delta += 1;
            }
        }
    }
    Ok(DynamicalMatrix { real, imag })
}

/// One phonon mode: its frequency and its polarization vector.
#[derive(Clone, Debug)]
pub struct PhononMode {
    /// cm⁻¹; an imaginary mode is reported as a NEGATIVE frequency, never
    /// dropped or clamped.
    pub frequency_cm: f64,
    /// The complex MASS-WEIGHTED polarization vector `e_{κβ}` as `(re, im)`
    /// pairs, atom-major `(x, y, z)`, normalized to `Σ |e|² = 1`.
    ///
    /// Two properties a consumer must know, because neither is a defect:
    ///
    /// - **The overall phase is arbitrary.** `e` and `e^{iθ}e` are the same
    ///   mode; only relative phases between components carry meaning. At a `q`
    ///   whose phases are all `±1` (`q = 0`, zone boundary) a real
    ///   representative exists, but which one the solver returns is still up
    ///   to a sign.
    /// - **Inside a degenerate multiplet only the SPAN is defined.** A cubic
    ///   crystal's threefold mode has no canonical basis, so the individual
    ///   vectors returned there depend on the eigensolver. Gate a degenerate
    ///   set by projecting onto its span (as this module's
    ///   `the_acoustic_modes_span_the_mass_weighted_translations` test does —
    ///   named rather than linked, since rustdoc refuses a link from a public
    ///   item into a `#[cfg(test)]` module), never by comparing vectors one to
    ///   one.
    ///
    /// To get a Cartesian displacement pattern, divide component `κβ` by
    /// `√m_κ`; the mass-weighted form is what is orthonormal.
    pub eigenvector: Vec<[f64; 2]>,
}

/// Phonon frequencies (cm⁻¹, imaginary modes returned negative) of one
/// `D(q)`.
///
/// A thin projection of [`modes`], which is the one implementation: the
/// eigenvectors come out of the same solve at no extra cost, so keeping two
/// code paths would only create somewhere for them to disagree.
pub fn frequencies_cm(dynamical: &DynamicalMatrix) -> Result<Vec<f64>> {
    Ok(modes(dynamical)?
        .into_iter()
        .map(|mode| mode.frequency_cm)
        .collect())
}

/// Frequencies AND polarization vectors of one `D(q)`, via the real embedding
/// `[[Re, −Im], [Im, Re]]` of the Hermitian eigenproblem.
///
/// The embedding's spectrum is that of `D(q)` doubled, so the paired
/// eigenvalues are averaged — and their agreement is itself a numerical
/// Hermiticity check on top of the explicit assertion below. The eigenvectors
/// pair up the same way: a complex `v = x + iy` of `D(q)` appears as the real
/// pair `(x, y)` and `(−y, x)`, which span one two-dimensional real
/// eigenspace, so ONE embedded vector per pair carries the whole complex mode
/// — its top half is `Re e`, its bottom half is `Im e`. Taking either member
/// of the pair (or any combination of them) differs only by the arbitrary
/// global phase.
pub fn modes(dynamical: &DynamicalMatrix) -> Result<Vec<PhononMode>> {
    let n = dynamical.real.nrows();
    // Hermiticity: Re symmetric, Im antisymmetric — asserted, never imposed.
    let mut asymmetry = 0.0f64;
    for row in 0..n {
        for column in 0..n {
            asymmetry = asymmetry
                .max((dynamical.real[(row, column)] - dynamical.real[(column, row)]).abs());
            asymmetry = asymmetry
                .max((dynamical.imag[(row, column)] + dynamical.imag[(column, row)]).abs());
        }
    }
    // Negated form: NaN entries cannot surface here (f64::max ignores NaN in
    // the accumulation) — they are refused at the eigenvalue finiteness check
    // below instead.
    if !(asymmetry <= HERMITICITY_TOLERANCE) {
        return Err(GxtbError::InvalidInput(format!(
            "D(q) is not Hermitian to {HERMITICITY_TOLERANCE:.1e} (worst deviation \
             {asymmetry:.3e}); the force constants behind it are inconsistent — check the \
             translation-invariance measure and the underlying Hessian's CG residual"
        )));
    }

    let mut embedded = Matrix::zeros(2 * n, 2 * n);
    for row in 0..n {
        for column in 0..n {
            let re = dynamical.real[(row, column)];
            let im = dynamical.imag[(row, column)];
            embedded[(row, column)] = re;
            embedded[(n + row, n + column)] = re;
            embedded[(row, n + column)] = -im;
            embedded[(n + row, column)] = im;
        }
    }
    embedded.symmetrize();
    let identity = Matrix::identity(2 * n);
    let eigen = crate::scf::generalized_symmetric_eigen(&embedded, &identity)?;
    // Non-finite eigenvalues would sail through the pair-split check below
    // (every NaN comparison is false) and leave as NaN frequencies — refuse.
    if eigen.values.iter().any(|value| !value.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "the embedded D(q) eigenproblem returned non-finite eigenvalues".to_string(),
        ));
    }
    // Sort an index PERMUTATION, not the values alone: the eigenvectors have
    // to travel with their eigenvalues, and a bare `values.sort()` silently
    // relies on the solver already returning ascending order.
    let mut order: Vec<usize> = (0..2 * n).collect();
    order.sort_by(|&i, &j| eigen.values[i].total_cmp(&eigen.values[j]));

    // `(pair index, eigenvalue, embedded column, its partner column)` — the
    // eigenvalues are settled first, and the polarization vectors are built
    // afterwards a degenerate GROUP at a time (see below).
    let mut candidates: Vec<(usize, f64, usize, usize)> = Vec::with_capacity(n);
    for pair in 0..n {
        let (first, second) = (order[2 * pair], order[2 * pair + 1]);
        let a = eigen.values[first];
        let b = eigen.values[second];
        // The doubling must produce exact pairs; a split pair means the
        // embedding was fed a non-Hermitian matrix past the tolerance above.
        // Negated form so the check stays honest under any future NaN leak.
        let scale = a.abs().max(b.abs()).max(1.0e-12);
        if !((a - b).abs() <= 1.0e-6 * scale.max(1.0e-3)) {
            return Err(GxtbError::InvalidInput(format!(
                "real-embedding eigenvalue pair {pair} split: {a:.6e} vs {b:.6e}"
            )));
        }
        let lambda = 0.5 * (a + b);

        // Top half = Re e, bottom half = Im e (see the embedding above).
        //
        // Taking the FIRST column of each consecutive pair is correct for a
        // NON-degenerate mode and wrong for a degenerate one, which is what
        // the orthonormality gate caught: an eigenvalue of complex
        // multiplicity `m` occupies a `2m`-dimensional real eigenspace, the
        // solver returns some orthonormal real basis of it, and there is no
        // reason for columns `2k` and `2k+2` of that basis to map to two
        // COMPLEX-orthogonal vectors — measured `|⟨e_j,e_k⟩| = 0.997` on the
        // chain's degenerate transverse modes. Both candidates are genuine
        // eigenvectors (the residual gate was 2e-17 throughout); they simply
        // are not a basis.
        //
        // So collect the candidates of a degenerate GROUP and orthonormalize
        // within it. That is not cleaning up a defect: inside a degenerate
        // multiplet only the span is physical, so ANY orthonormal basis of it
        // is a correct answer, and Gram-Schmidt keeps every vector inside the
        // eigenspace and so keeps `D e = λ e` exact.
        candidates.push((pair, lambda, first, second));
    }

    // Group by eigenvalue with the same tolerance the pair split uses, so the
    // grouping and the split cannot disagree about what "degenerate" means.
    let mut modes: Vec<PhononMode> = Vec::with_capacity(n);
    let mut start = 0usize;
    while start < candidates.len() {
        let lambda = candidates[start].1;
        let mut end = start + 1;
        while end < candidates.len() {
            let other = candidates[end].1;
            let scale = lambda.abs().max(other.abs()).max(1.0e-12);
            if !((lambda - other).abs() <= 1.0e-6 * scale.max(1.0e-3)) {
                break;
            }
            end += 1;
        }
        let multiplicity = end - start;

        // Every embedded column of the group is a candidate; a non-degenerate
        // group has two and needs one, a degenerate one has `2m` and needs
        // `m`. Modified Gram-Schmidt in the COMPLEX inner product, keeping a
        // vector when what survives projection is not numerical dust.
        let mut columns: Vec<usize> = Vec::with_capacity(2 * multiplicity);
        for &(_, _, first, second) in &candidates[start..end] {
            columns.push(first);
            columns.push(second);
        }
        let mut basis: Vec<Vec<[f64; 2]>> = Vec::with_capacity(multiplicity);
        for column in columns {
            if basis.len() == multiplicity {
                break;
            }
            let mut candidate: Vec<[f64; 2]> = (0..n)
                .map(|row| {
                    [
                        eigen.vectors[(row, column)],
                        eigen.vectors[(n + row, column)],
                    ]
                })
                .collect();
            for kept in &basis {
                // ⟨kept, candidate⟩ with the conjugate on the left.
                let (mut re, mut im) = (0.0, 0.0);
                for (k, c) in kept.iter().zip(candidate.iter()) {
                    re += k[0] * c[0] + k[1] * c[1];
                    im += k[0] * c[1] - k[1] * c[0];
                }
                for (k, c) in kept.iter().zip(candidate.iter_mut()) {
                    c[0] -= re * k[0] - im * k[1];
                    c[1] -= re * k[1] + im * k[0];
                }
            }
            let norm_squared: f64 = candidate.iter().map(|[re, im]| re * re + im * im).sum();
            if norm_squared <= 1.0e-16 {
                continue;
            }
            let inverse_norm = 1.0 / norm_squared.sqrt();
            for component in &mut candidate {
                component[0] *= inverse_norm;
                component[1] *= inverse_norm;
            }
            basis.push(candidate);
        }
        if basis.len() != multiplicity {
            return Err(GxtbError::InvalidInput(format!(
                "the eigenvalue group starting at mode {start} has complex multiplicity \
                 {multiplicity} but only {} independent polarization vectors could be \
                 extracted from its {} embedded columns; the eigensolver's layout is not \
                 what this extraction assumes",
                basis.len(),
                2 * multiplicity
            )));
        }

        for (offset, eigenvector) in basis.into_iter().enumerate() {
            let lambda = candidates[start + offset].1;
            modes.push(PhononMode {
                frequency_cm: lambda.signum()
                    * lambda.abs().sqrt()
                    * crate::hessian::FREQUENCY_AU_TO_CM,
                eigenvector,
            });
        }
        start = end;
    }
    Ok(modes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::periodic::Lattice;

    fn chain_molecule(atoms: Vec<Atom>, length: f64) -> Molecule {
        Molecule::new(atoms, 0).expect("chain").with_cell(
            Lattice::new([[length, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]]).expect("cell"),
        )
    }

    /// Monatomic 1D chain with nearest-neighbour springs: the whole Fourier +
    /// mass-weighting + real-embedding pipeline against the closed form
    /// `ω(q) = 2 √(k/m) |sin(πq)|`.
    #[test]
    fn the_monatomic_chain_dispersion_is_exact() {
        let primitive = chain_molecule(
            vec![Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            }],
            3.0,
        );
        let mass = crate::hessian::atomic_mass(1).expect("mass");
        let spring = 0.2; // Eh/bohr²
        let cells = 8usize;
        let mut blocks = vec![Matrix::zeros(3, 3); cells];
        blocks[0][(0, 0)] = 2.0 * spring;
        blocks[1][(0, 0)] = -spring;
        blocks[cells - 1][(0, 0)] = -spring;
        let fc = ForceConstants {
            replication: [cells, 1, 1],
            primitive_atoms: 1,
            blocks,
            translation_invariance: Some(0.0),
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        };
        for step in 0..=4 {
            let q = step as f64 / cells as f64;
            let dynamical = dynamical_matrix(&fc, &primitive, [q, 0.0, 0.0]).expect("D(q)");
            let frequencies = frequencies_cm(&dynamical).expect("frequencies");
            let expected = 2.0
                * (spring / mass).sqrt()
                * (std::f64::consts::PI * q).sin().abs()
                * crate::hessian::FREQUENCY_AU_TO_CM;
            let have = frequencies[2].max(frequencies[1]).max(frequencies[0]);
            assert!(
                (have - expected).abs() < 1.0e-6 * (1.0 + expected),
                "q = {q}: ω = {have:.6} cm⁻¹ vs closed form {expected:.6}"
            );
        }
    }

    /// Diatomic 1D chain: acoustic + optical branches against the closed form
    /// `ω²± = k(1/m₁ + 1/m₂) ± k √(1/m₁² + 1/m₂² + 2 cos(2πq)/(m₁m₂))`.
    /// The off-diagonal coupling `−k(1 + e^{−i2πq})` is genuinely complex away
    /// from q = 0, ½ — this is the imaginary-part gate of the pipeline.
    #[test]
    fn the_diatomic_chain_dispersion_is_exact() {
        let primitive = chain_molecule(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 9,
                    position: [1.5, 0.0, 0.0],
                },
            ],
            3.0,
        );
        let m1 = crate::hessian::atomic_mass(1).expect("mass");
        let m2 = crate::hessian::atomic_mass(9).expect("mass");
        let spring = 0.15;
        let cells = 8usize;
        let mut blocks = vec![Matrix::zeros(6, 6); cells];
        // On-site: each atom bound by two springs.
        blocks[0][(0, 0)] = 2.0 * spring;
        blocks[0][(3, 3)] = 2.0 * spring;
        // In-cell coupling atom0–atom1.
        blocks[0][(0, 3)] = -spring;
        blocks[0][(3, 0)] = -spring;
        // Atom1 couples to atom0 of the NEXT cell (Δ = +1); Hermitian partner
        // is atom0 to atom1 of the PREVIOUS cell (Δ = N−1).
        blocks[1][(3, 0)] = -spring;
        blocks[cells - 1][(0, 3)] = -spring;
        let fc = ForceConstants {
            replication: [cells, 1, 1],
            primitive_atoms: 2,
            blocks,
            translation_invariance: Some(0.0),
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        };
        for step in 0..=4 {
            let q = step as f64 / cells as f64;
            let dynamical = dynamical_matrix(&fc, &primitive, [q, 0.0, 0.0]).expect("D(q)");
            let frequencies = frequencies_cm(&dynamical).expect("frequencies");
            let base = spring * (1.0 / m1 + 1.0 / m2);
            let root = spring
                * (1.0 / (m1 * m1)
                    + 1.0 / (m2 * m2)
                    + 2.0 * (2.0 * std::f64::consts::PI * q).cos() / (m1 * m2))
                    .sqrt();
            let mut expected: Vec<f64> = vec![
                ((base - root).max(0.0)).sqrt() * crate::hessian::FREQUENCY_AU_TO_CM,
                (base + root).sqrt() * crate::hessian::FREQUENCY_AU_TO_CM,
            ];
            expected.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
            // The x-polarized branches are the only physical modes; the four
            // transverse ones are zero springs whose eigenvalues come back as
            // numerical noise (λ ~ 1e-16 → √λ ~ 5e-5 cm⁻¹), hence the 1e-2
            // cm⁻¹ filter — far below the ~240 cm⁻¹ acoustic branch it must
            // not swallow.
            let mut have: Vec<f64> = frequencies
                .iter()
                .copied()
                .filter(|f| f.abs() > 1.0e-2)
                .collect();
            have.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
            if q == 0.0 {
                // Acoustic mode is exactly zero and filtered; only optical.
                assert_eq!(have.len(), 1, "q=0 leaves one x-polarized mode");
                assert!(
                    (have[0] - expected[1]).abs() < 1.0e-6 * expected[1],
                    "q = 0 optical: {have:?} vs {expected:?}"
                );
            } else {
                assert_eq!(have.len(), 2, "two x-polarized branches at q = {q}");
                for (h, e) in have.iter().zip(expected.iter()) {
                    assert!(
                        (h - e).abs() < 1.0e-6 * (1.0 + e),
                        "q = {q}: branches {have:?} vs {expected:?}"
                    );
                }
            }
        }
    }

    /// A diatomic chain whose in-cell/inter-cell springs make `D(q)` genuinely
    /// complex away from `q = 0, ½`, reused by the eigenvector gates below.
    fn diatomic_chain() -> (Molecule, ForceConstants) {
        let primitive = chain_molecule(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 9,
                    position: [1.5, 0.0, 0.0],
                },
            ],
            3.0,
        );
        let spring = 0.15;
        let cells = 8usize;
        let mut blocks = vec![Matrix::zeros(6, 6); cells];
        blocks[0][(0, 0)] = 2.0 * spring;
        blocks[0][(3, 3)] = 2.0 * spring;
        blocks[0][(0, 3)] = -spring;
        blocks[0][(3, 0)] = -spring;
        blocks[1][(3, 0)] = -spring;
        blocks[cells - 1][(0, 3)] = -spring;
        (
            primitive,
            ForceConstants {
                replication: [cells, 1, 1],
                primitive_atoms: 2,
                blocks,
                translation_invariance: Some(0.0),
                symmetrization_residual: None,
                converged: true,
                warnings: Vec::new(),
            },
        )
    }

    /// `‖D(q) e − λ e‖` in COMPLEX arithmetic, against the stored `real`/`imag`
    /// parts rather than the real embedding the modes were extracted from.
    ///
    /// This is the gate that makes the extraction independent of the embedding
    /// convention: a swapped top/bottom half, a conjugated imaginary part or a
    /// vector paired with the wrong eigenvalue all keep the vector normalized
    /// and the frequency real, and only the eigen-equation itself notices.
    fn residual(dynamical: &DynamicalMatrix, mode: &PhononMode) -> f64 {
        let n = dynamical.real.nrows();
        let lambda = {
            let omega = mode.frequency_cm / crate::hessian::FREQUENCY_AU_TO_CM;
            omega.signum() * omega * omega
        };
        let mut worst = 0.0f64;
        for row in 0..n {
            let (mut re, mut im) = (0.0, 0.0);
            for column in 0..n {
                let (dr, di) = (dynamical.real[(row, column)], dynamical.imag[(row, column)]);
                let [vr, vi] = mode.eigenvector[column];
                re += dr * vr - di * vi;
                im += dr * vi + di * vr;
            }
            let [er, ei] = mode.eigenvector[row];
            worst = worst.max((re - lambda * er).hypot(im - lambda * ei));
        }
        worst
    }

    /// The polarization vectors solve the eigenproblem they claim to, are
    /// orthonormal, and are genuinely COMPLEX where the physics is complex.
    ///
    /// `q = 1/8` on the diatomic chain is the point of the sweep: at `q = 0`
    /// and the zone boundary every phase is `±1`, so a conjugation error in
    /// the extraction is invisible — the same blind spot the Fourier
    /// interpolation once shipped a bug through.
    #[test]
    fn the_polarization_vectors_solve_the_eigenproblem_and_are_orthonormal() {
        let (primitive, fc) = diatomic_chain();
        for (index, q) in [0.0, 0.125, 0.25, 0.5].into_iter().enumerate() {
            let dynamical = dynamical_matrix(&fc, &primitive, [q, 0.0, 0.0]).expect("D(q)");
            let modes = modes(&dynamical).expect("modes");
            let n = dynamical.real.nrows();
            assert_eq!(modes.len(), n, "one mode per degree of freedom");

            let mut worst_residual = 0.0f64;
            let mut worst_orthonormality = 0.0f64;
            let mut largest_imaginary = 0.0f64;
            for (j, mode) in modes.iter().enumerate() {
                assert_eq!(mode.eigenvector.len(), n);
                worst_residual = worst_residual.max(residual(&dynamical, mode));
                for [_, im] in &mode.eigenvector {
                    largest_imaginary = largest_imaginary.max(im.abs());
                }
                for (k, other) in modes.iter().enumerate() {
                    // ⟨e_j, e_k⟩ = δ_jk, with the conjugate on the left.
                    let (mut re, mut im) = (0.0, 0.0);
                    for (a, b) in mode.eigenvector.iter().zip(other.eigenvector.iter()) {
                        re += a[0] * b[0] + a[1] * b[1];
                        im += a[0] * b[1] - a[1] * b[0];
                    }
                    let expected = if j == k { 1.0 } else { 0.0 };
                    worst_orthonormality = worst_orthonormality.max((re - expected).hypot(im));
                }
            }
            eprintln!(
                "PHONON EIGENVECTORS q = {q}: worst |D e - lambda e| = {worst_residual:.3e}, \
                 worst |<e_j,e_k> - delta| = {worst_orthonormality:.3e}, \
                 max |Im e| = {largest_imaginary:.3e}"
            );
            assert!(
                worst_residual < 1.0e-10,
                "q = {q}: the vectors do not solve D e = lambda e ({worst_residual:.3e})"
            );
            assert!(
                worst_orthonormality < 1.0e-10,
                "q = {q}: the vectors are not orthonormal ({worst_orthonormality:.3e})"
            );
            // Non-vacuity: at q = 1/8 and 1/4 the coupling −k(1 + e^{−i2πq})
            // is complex, so a real-only extraction would be caught here.
            if index == 1 || index == 2 {
                assert!(
                    largest_imaginary > 1.0e-2,
                    "q = {q} must produce a genuinely complex mode, else the gate is vacuous \
                     (max |Im e| = {largest_imaginary:.3e})"
                );
            }
        }
    }

    /// At `q = 0` the acoustic modes ARE the uniform translations, and in
    /// mass-weighted coordinates that vector is `e_{κβ} ∝ √m_κ δ_{βα}`.
    ///
    /// A physical identity rather than a solver comparison, and it is stated
    /// as a projection onto the acoustic SPAN because the three translations
    /// are degenerate at exactly zero: no individual vector is defined there,
    /// only the subspace. The chain's transverse springs are zero, so five of
    /// its six `q = 0` modes sit at zero and the span is the whole of that
    /// null space — the x-translation is the component this pins.
    #[test]
    fn the_acoustic_modes_span_the_mass_weighted_translations() {
        let (primitive, fc) = diatomic_chain();
        let dynamical = dynamical_matrix(&fc, &primitive, [0.0, 0.0, 0.0]).expect("D(0)");
        let modes = modes(&dynamical).expect("modes");

        // The mass-weighted x-translation, normalized.
        let masses: Vec<f64> = primitive
            .atoms()
            .iter()
            .map(|atom| crate::hessian::atomic_mass(atom.atomic_number).expect("mass"))
            .collect();
        let mut translation = vec![0.0; 3 * masses.len()];
        for (atom, mass) in masses.iter().enumerate() {
            translation[3 * atom] = mass.sqrt();
        }
        let norm: f64 = translation.iter().map(|t| t * t).sum::<f64>().sqrt();
        for value in &mut translation {
            *value /= norm;
        }

        // Project onto the modes at (numerically) zero frequency: for an exact
        // eigenbasis the projection recovers the whole vector.
        let mut projected = 0.0f64;
        let mut acoustic = 0usize;
        for mode in &modes {
            if mode.frequency_cm.abs() > 1.0e-2 {
                continue;
            }
            acoustic += 1;
            let (mut re, mut im) = (0.0, 0.0);
            for (component, t) in mode.eigenvector.iter().zip(translation.iter()) {
                re += component[0] * t;
                im -= component[1] * t;
            }
            projected += re * re + im * im;
        }
        eprintln!(
            "PHONON ACOUSTIC SPAN: {acoustic} modes at ~0 cm^-1, |P_acoustic t|^2 = \
             {projected:.12} (1 = the translation lies entirely in the span)"
        );
        assert!(
            acoustic > 0,
            "no zero-frequency mode at q = 0 — the fixture cannot see this identity"
        );
        assert!(
            (projected - 1.0).abs() < 1.0e-10,
            "the mass-weighted translation is not in the acoustic span ({projected:.12})"
        );
    }

    /// Time-reversal identity `D(−q) = D(q)*` — the plan's own gate, checked
    /// where the imaginary part is genuinely nonzero (the diatomic chain at
    /// q = 1/8). Real force constants make this an exact property of the
    /// Fourier sum; a sign slip in either phase convention breaks it.
    #[test]
    fn time_reversal_conjugates_the_dynamical_matrix() {
        let primitive = chain_molecule(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 9,
                    position: [1.5, 0.0, 0.0],
                },
            ],
            3.0,
        );
        let cells = 8usize;
        let mut blocks = vec![Matrix::zeros(6, 6); cells];
        blocks[0][(0, 0)] = 0.3;
        blocks[0][(3, 3)] = 0.3;
        blocks[0][(0, 3)] = -0.15;
        blocks[0][(3, 0)] = -0.15;
        blocks[1][(3, 0)] = -0.15;
        blocks[cells - 1][(0, 3)] = -0.15;
        let fc = ForceConstants {
            replication: [cells, 1, 1],
            primitive_atoms: 2,
            blocks,
            translation_invariance: Some(0.0),
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        };
        let q = [0.125, 0.0, 0.0];
        let plus = dynamical_matrix(&fc, &primitive, q).expect("D(+q)");
        let minus = dynamical_matrix(&fc, &primitive, [-q[0], -q[1], -q[2]]).expect("D(-q)");
        let mut worst_imaginary = 0.0f64;
        for row in 0..6 {
            for column in 0..6 {
                assert!(
                    (plus.real[(row, column)] - minus.real[(row, column)]).abs() < 1e-14
                        && (plus.imag[(row, column)] + minus.imag[(row, column)]).abs() < 1e-14,
                    "D(-q) != conj(D(q)) at ({row}, {column})"
                );
                worst_imaginary = worst_imaginary.max(plus.imag[(row, column)].abs());
            }
        }
        assert!(
            worst_imaginary > 1e-9,
            "the fixture's imaginary part is ~zero ({worst_imaginary:.1e}); this gate \
             would be checking an invariant probe"
        );
    }

    /// Incommensurate q is refused, not interpolated.
    #[test]
    fn incommensurate_q_is_refused() {
        let primitive = chain_molecule(
            vec![Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            }],
            3.0,
        );
        let fc = ForceConstants {
            replication: [4, 1, 1],
            primitive_atoms: 1,
            blocks: vec![Matrix::zeros(3, 3); 4],
            translation_invariance: Some(0.0),
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        };
        let error = dynamical_matrix(&fc, &primitive, [0.3, 0.0, 0.0])
            .expect_err("incommensurate")
            .to_string();
        assert!(
            error.contains("commensurate"),
            "the refusal must say what is wrong: {error}"
        );
    }

    /// The ASR projection zeroes the acoustic frequencies at Γ and touches
    /// only the on-site block.
    #[test]
    fn the_acoustic_sum_rule_projection_works() {
        let primitive = chain_molecule(
            vec![Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            }],
            3.0,
        );
        let cells = 4usize;
        let mut blocks = vec![Matrix::zeros(3, 3); cells];
        blocks[0][(0, 0)] = 0.41; // deliberately violates the sum rule
        blocks[1][(0, 0)] = -0.2;
        blocks[cells - 1][(0, 0)] = -0.2;
        let off_site_before = blocks[1].clone();
        let mut fc = ForceConstants {
            replication: [cells, 1, 1],
            primitive_atoms: 1,
            blocks,
            translation_invariance: Some(0.0),
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        };
        apply_acoustic_sum_rule(&mut fc);
        assert!(
            (fc.blocks[0][(0, 0)] - 0.4).abs() < 1e-14,
            "on-site corrected"
        );
        for row in 0..3 {
            for column in 0..3 {
                assert_eq!(
                    fc.blocks[1][(row, column)],
                    off_site_before[(row, column)],
                    "off-site blocks must be untouched"
                );
            }
        }
        let dynamical = dynamical_matrix(&fc, &primitive, [0.0; 3]).expect("D(0)");
        let frequencies = frequencies_cm(&dynamical).expect("frequencies");
        assert!(
            frequencies.iter().all(|f| f.abs() < 1.0e-8),
            "Γ acoustic modes must vanish after ASR: {frequencies:?}"
        );
    }

    /// The residual is MEASURED on both sides of the correction, not asserted.
    /// Non-vacuity: the fixture must actually violate the sum rule before the
    /// correction, or the "after" number proves nothing.
    #[test]
    fn the_acoustic_sum_rule_residual_is_reported_before_and_after() {
        let cells = 4usize;
        let mut blocks = vec![Matrix::zeros(3, 3); cells];
        blocks[0][(0, 0)] = 0.41;
        blocks[0][(1, 1)] = 0.37;
        blocks[1][(0, 0)] = -0.2;
        blocks[cells - 1][(0, 0)] = -0.2;
        blocks[1][(1, 1)] = -0.18;
        blocks[cells - 1][(1, 1)] = -0.18;
        let mut fc = ForceConstants {
            replication: [cells, 1, 1],
            primitive_atoms: 1,
            blocks,
            translation_invariance: Some(0.0),
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        };
        let report = apply_acoustic_sum_rule_reported(&mut fc);
        eprintln!(
            "ASR REPORT: before {:.3e}, after {:.3e}, symmetrization removed {:.3e} Eh/bohr^2",
            report.residual_before, report.residual_after, report.symmetrization_removed
        );
        // NON-VACUITY: 0.41 - 0.4 = 0.01 along x, 0.37 - 0.36 = 0.01 along y.
        assert!(
            report.residual_before > 1.0e-3,
            "the fixture does not violate the sum rule ({:.3e})",
            report.residual_before
        );
        assert!(
            report.residual_after <= 1.0e-14,
            "the correction left {:.3e} Eh/bohr^2",
            report.residual_after
        );
        assert!(report.residual_after < report.residual_before);
    }

    /// The Γ-Hessian route and the force-constant route impose the SAME
    /// acoustic sum rule, and must therefore return the same Γ frequencies.
    ///
    /// On a `[1,1,1]` torus `Φ(0) = H`, so the comparison is direct:
    /// - route A corrects `Φ` ([`apply_acoustic_sum_rule`]) and diagonalises
    ///   `D(Γ)`;
    /// - route B projects the translational subspace out of the mass-weighted
    ///   Hessian ([`crate::hessian::harmonic_modes`]).
    ///
    /// They act on different objects on purpose (route A must hold at every
    /// `q`), so this gate is what makes "consistent" a measured claim. Route B
    /// gives EXACT zeros for the three acoustic modes; route A gives them to
    /// the residual it reports.
    #[test]
    fn the_gamma_hessian_projection_agrees_with_the_force_constant_asr() {
        use crate::hessian::{RigidBodyTreatment, harmonic_modes};
        use crate::periodic::Lattice;

        let primitive = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 9,
                    position: [1.6, 0.2, -0.1],
                },
            ],
            0,
        )
        .expect("HF")
        .with_cell(
            Lattice::new([[9.0, 0.0, 0.0], [0.0, 9.2, 0.0], [0.0, 0.0, 8.8]]).expect("cell"),
        );

        // A two-atom spring block `H = [[C, -C], [-C, C]]` satisfies the
        // acoustic sum rule EXACTLY, then one entry is nudged by `violation`
        // so both routes have something to remove. The size is the analytic
        // Hessian's own noise scale (1e-5 Eh/bohr^2), which is the regime the
        // two treatments are claimed to agree in.
        let block = [[0.50, 0.05, 0.02], [0.05, 0.45, 0.03], [0.02, 0.03, 0.40]];
        let violation = 1.0e-5;
        let mut hessian = Matrix::zeros(6, 6);
        for a in 0..3 {
            for b in 0..3 {
                hessian[(a, b)] = block[a][b];
                hessian[(3 + a, 3 + b)] = block[a][b];
                hessian[(a, 3 + b)] = -block[a][b];
                hessian[(3 + a, b)] = -block[a][b];
            }
        }
        hessian[(0, 0)] += violation;
        hessian.symmetrize();

        let mut fc = ForceConstants {
            replication: [1, 1, 1],
            primitive_atoms: 2,
            blocks: vec![hessian.clone()],
            translation_invariance: Some(0.0),
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        };
        let asr = apply_acoustic_sum_rule_reported(&mut fc);
        let route_a = frequencies_cm(&dynamical_matrix(&fc, &primitive, [0.0; 3]).expect("D(0)"))
            .expect("route A frequencies");

        let modes = harmonic_modes(&hessian, &primitive, RigidBodyTreatment::Project)
            .expect("route B modes");
        let route_b = modes.frequencies_cm.clone();

        eprintln!(
            "GAMMA ASR CONSISTENCY: residual before {:.3e} / after {:.3e} Eh/bohr^2; \
             projection ASR {:.3e}; route A {route_a:?}; route B {route_b:?}",
            asr.residual_before, asr.residual_after, modes.projection.translation_sum_rule_residual
        );
        // NON-VACUITY: the fixture really violates the sum rule, and both
        // routes see the SAME violation.
        assert!(
            asr.residual_before > 0.5e-5,
            "vacuous fixture: ASR residual {:.3e}",
            asr.residual_before
        );
        assert!(
            (modes.projection.translation_sum_rule_residual - asr.residual_before).abs()
                <= 1.0e-12 * asr.residual_before,
            "the two routes disagree about the residual itself: {:.6e} vs {:.6e}",
            modes.projection.translation_sum_rule_residual,
            asr.residual_before
        );
        // NON-VACUITY: the spectrum is not all zeros.
        assert!(
            route_b.iter().any(|f| f.abs() > 100.0),
            "vacuous spectrum: {route_b:?}"
        );
        // Route B: EXACT zeros, no cut consulted. There is NO rotational
        // subspace under PBC, so exactly three.
        assert_eq!(modes.rigid_body.iter().filter(|r| **r).count(), 3);
        for (frequency, rigid) in route_b.iter().zip(modes.rigid_body.iter()) {
            if *rigid {
                assert_eq!(frequency.to_bits(), 0.0f64.to_bits());
            }
        }
        // The two routes act on different objects on purpose, so they can only
        // agree to the frequency impact of the violation they each removed.
        // That bound is DERIVED, not chosen: `λ = (ω/F)²` gives
        // `δω = F² δλ / (2ω)` with `δλ ≤ residual / m_min`, and the factor 2
        // covers the second-order term.
        let mass_min = crate::hessian::atomic_mass(1)
            .expect("mass")
            .min(crate::hessian::atomic_mass(9).expect("mass"));
        let omega_min = route_b
            .iter()
            .map(|f| f.abs())
            .filter(|f| *f > 1.0)
            .fold(f64::INFINITY, f64::min);
        let bound = 2.0 * crate::hessian::FREQUENCY_AU_TO_CM.powi(2) * asr.residual_before
            / (mass_min * 2.0 * omega_min);
        let mut worst = 0.0f64;
        for (a, b) in route_a.iter().zip(route_b.iter()) {
            worst = worst.max((a - b).abs());
        }
        eprintln!(
            "GAMMA ASR CONSISTENCY: worst frequency difference {worst:.3e} cm^-1 \
             (derived bound {bound:.3e}, omega_min {omega_min:.2} cm^-1)"
        );
        assert!(omega_min.is_finite(), "vacuous: no real mode to compare");
        assert!(
            worst <= bound,
            "the Γ Hessian projection and the force-constant ASR disagree by {worst:.3e} cm^-1, \
             above the {bound:.3e} cm^-1 the {:.3e} Eh/bohr^2 residual can explain",
            asr.residual_before
        );
    }
}
