// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Finite-q EEQ-BC charge response (the phonon work item 5, `eeq_response_q`).
//!
//! The g-xTB q-vSZP basis charges come from the EEQ-BC 2025 model whose
//! periodic Γ solve is the SHORT-RANGED real-space image fold owned by
//! `fold_periodic_eeqbc` (src/formula/eeqbc.rs) — no Ewald anywhere in this
//! model. This module Bloch-folds that same linear system at a finite
//! fractional q so the phonon long-range machinery can ask for the charge
//! response to a wave-modulated perturbation.
//!
//! # Derivation: the q-fold of the EEQ-BC system matrix
//!
//! On the infinite crystal every atom copy `(j, T)` (primitive atom `j` in
//! cell `T`) carries a charge unknown, and the EEQ-BC stationarity conditions
//! form a lattice-translation-invariant linear system `A∞ q = x`. A Bloch
//! modulation `δx_{(j,T)} = b_j e^{iq·T}` therefore produces the response
//! `δq_{(j,T)} = δq_j e^{iq·T}` with
//!
//! ```text
//!   Ã(q)_{ij} = Σ_T A∞[(i,0),(j,T)] e^{iq·T},      Ã(q) δq(q) = b .
//! ```
//!
//! The phase convention matches the dynamical-matrix fold
//! `D(q) = Σ_T Φ(T) e^{iq·T}` and the finite-q Ewald kernel
//! (src/periodic/ewald_q.rs): the coupling from home to cell `T` carries
//! `e^{+iq·T}`, `q` fractional in units of the primitive reciprocal vectors
//! (`q·T = 2π Σ_k q_k n_k` for `T = Σ_k n_k a_k`).
//!
//! What folds with a phase and what does not follows from the Laplacian
//! structure of the bond-capacitance graph:
//!
//! - **Capacitance Laplacian.** Each image bond `{(i,0),(j,T)}` with
//!   capacitance `c` contributes `−c` to the coupling entry between its two
//!   endpoints and `+c` to BOTH endpoint diagonals. The diagonal (incidence)
//!   parts are per-site sums of coupling magnitudes — they sit at `T = 0`
//!   relative to their own site and are q-INDEPENDENT — while every `−c`
//!   coupling transports charge across `T` and picks up `e^{iq·T}`:
//!
//!   ```text
//!     C̃(q)_{ij} = δ_ij Σ_{bonds at i} c  −  Σ_T c_{ij}(T) e^{iq·T} .
//!   ```
//!
//!   The first term is exactly the Γ fold's FULL incidence (self-bonds
//!   included). At q = 0 the self-bond (`i = j`, `T ≠ 0`) contributions
//!   cancel against the incidence — the folded-Laplacian cancellation of the
//!   Γ assembly — but at q ≠ 0 they survive as
//!   `C̃(q)_{ii} ⊃ Σ_{T≠0} c(|T|) (1 − e^{iq·T})`, a real, non-negative
//!   diagonal stiffening (the image set is ±T symmetric, so the sine parts
//!   cancel).
//!
//! - **Coulomb matrix.** The off-site entries `g(r, γ²)·(−c)` are couplings
//!   and fold with the phase, including the self-bond terms
//!   `Σ_{T≠0} g(|T|)·(−c(|T|)) e^{iq·T}` on the diagonal. The on-site part
//!   `(η_i + √(2/π)/radv_i)·incidence_i + 1` rides the q-independent full
//!   incidence and the identity — no phase.
//!
//! Hermiticity: `A∞[(j,0),(i,T)] = A∞[(i,0),(j,−T)]` (every kernel depends
//! on the image distance only, and the pair parameters are symmetric), so
//! `Ã(q)_{ji} = conj(Ã(q)_{ij})`; time reversal `Ã(−q) = conj(Ã(q))` holds
//! because all real-space kernels are real. Both are gated below.
//!
//! # Why the total-charge constraint row disappears at q ≠ 0
//!
//! The Γ solve is augmented by the charge-conservation row `1ᵀ q = q_tot`
//! with a Lagrange multiplier. Charge conservation constrains only the
//! q = 0 Fourier component of the charge field: a Bloch modulation with
//! `q ≢ 0 (mod reciprocal lattice)` carries ZERO net charge on any
//! commensurate torus (`Σ_T e^{iq·T} = 0`), and the multiplier couples
//! exclusively to the uniform component. So `Ã(q)` is the plain `nat×nat`
//! complex Hermitian matrix, solved WITHOUT augmentation, and the exact
//! supercell solve of a twisted probe returns a zero multiplier response —
//! the same mechanism as the plan's phase-twist Ewald identity, asserted in
//! the supercell gate below.
//!
//! # The q → 0 limit (worked out, then gated)
//!
//! `Ã(q) → Ã(0) =: A₀` entrywise as q → 0, where `A₀` is the atom block of
//! the Γ fold — NONSINGULAR on its own: the Γ augmentation exists to pin the
//! total charge, not to regularize a singular block. The constrained Γ
//! response to a probe `b` is
//!
//! ```text
//!   δq_Γ = A₀⁻¹ b − λ·A₀⁻¹·1,   λ = (1ᵀ A₀⁻¹ b) / (1ᵀ A₀⁻¹ 1) ,
//! ```
//!
//! while the unconstrained q → 0 limit is `A₀⁻¹ b`. The two agree exactly
//! when `1ᵀ A₀⁻¹ b = 0` — i.e. for probes with no projection on the
//! charge-injection mode `A₀⁻¹·1`; the canonical construction is
//! `b = A₀·w` with `1ᵀ w = 0`, for which the constrained Γ response IS `w`
//! (the multiplier is inert) and `δq(q → 0) → w`. Both the decomposition
//! identity and the continuity limit are gated below.
//!
//! # Solver choice
//!
//! The complex Hermitian system is solved through the real embedding
//! `[[Re, −Im], [Im, Re]]` (symmetric, dimension `2·nat`) with the same
//! partial-pivot dense elimination as the production Γ solve — one solver
//! implementation, no hand-rolled complex arithmetic on the pivoting path.
//!
//! # What is deliberately NOT here
//!
//! The assembly of the physical phonon RHS (the q-folded
//! `C̃(q)·δx̃(q)` chain with CN/qloc derivatives) belongs to the later NAC /
//! polar-split stage; this module takes a caller-supplied complex RHS and
//! also exposes `C̃(q)` so that stage does not have to re-derive the fold.

use crate::error::{GxtbError, Result};
use crate::formula::eeqbc::{
    EEQBC_PERIODIC_CUTOFF, Eeqbc2025Input, SQRT_2_OVER_PI, cpair, eeqbc_vdw_rad_pair,
    fold_periodic_eeqbc, solve_dense,
};
use crate::formula::special::erf;

/// The q-folded EEQ-BC system, stored as (real, imaginary) parts like the
/// dynamical matrix. `a` is the `nat×nat` Hermitian system matrix `Ã(q)`
/// (units hartree/e²); `c` is the q-folded bond-capacitance Laplacian `C̃(q)`
/// (units e²/hartree), kept for the future phonon RHS assembly.
pub struct QFoldedEeqbc {
    /// Fractional q (units of the primitive reciprocal vectors).
    pub q_fractional: [f64; 3],
    /// `Ã(q)` real part, `nat×nat`.
    pub a_real: Vec<Vec<f64>>,
    /// `Ã(q)` imaginary part, `nat×nat`.
    pub a_imag: Vec<Vec<f64>>,
    /// `C̃(q)` real part, `nat×nat`.
    pub c_real: Vec<Vec<f64>>,
    /// `C̃(q)` imaginary part, `nat×nat`.
    pub c_imag: Vec<Vec<f64>>,
}

/// Assemble `Ã(q)` and `C̃(q)` for a periodic [`Eeqbc2025Input`] at a
/// fractional q (commensurate or not).
///
/// The base geometry state (image list, CN-contracted charge widths `radv`,
/// full bond incidence) comes from the Γ fold's single assembly owner
/// (`fold_periodic_eeqbc`, the single-convention ownership work) so the value convention cannot drift; only
/// the per-image PHASES are new here. The pair walk below mirrors the owner's
/// `for_each_pair_image` skip rules (home self-pair skipped, distance window
/// `(1e-12, cutoff]` in bohr) because the phase needs the image's integer
/// cell offset, which that walker does not expose; the mirror is pinned by
/// the q = 0 exactness gate (`Ã(0)`/`C̃(0)` reproduce the Γ fold's atom
/// blocks to ≤ 1e-13, i.e. to accumulation-order roundoff).
///
/// q on the Γ lattice (all components integral) IS accepted here — the
/// assembly is well defined and the q = 0 matrix is what the continuity
/// gates need — but solving it yields the UNCONSTRAINED response; the
/// physics-facing [`eeq_charge_response_q`] refuses that case.
pub fn fold_eeqbc_system_q(input: &Eeqbc2025Input, q_fractional: [f64; 3]) -> Result<QFoldedEeqbc> {
    if q_fractional.iter().any(|component| !component.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "q-folded EEQ-BC needs a finite fractional q, got {q_fractional:?}"
        )));
    }
    // Validates the input (cell present, parameter lengths) and owns the
    // image list / radv / incidence conventions.
    let fold = fold_periodic_eeqbc(input)?;
    let nat = input.numbers.len();
    let radv = &fold.radv;
    let two_pi = 2.0 * std::f64::consts::PI;

    let mut a_real = vec![vec![0.0; nat]; nat];
    let mut a_imag = vec![vec![0.0; nat]; nat];
    let mut c_real = vec![vec![0.0; nat]; nat];
    let mut c_imag = vec![vec![0.0; nat]; nat];

    for i in 0..nat {
        for j in 0..nat {
            let same_atom = i == j;
            let rvdw = eeqbc_vdw_rad_pair(input.numbers[i], input.numbers[j])
                * 0.5
                * (input.rvdw_scale[i] + input.rvdw_scale[j]);
            let gam2 = 1.0 / (radv[i] * radv[i] + radv[j] * radv[j]);
            // Per-pair accumulators keep the image-sum order identical to the
            // Γ fold's local `coulomb` accumulator (bit-compatible at q = 0).
            let mut coup_a = (0.0_f64, 0.0_f64); // Σ_T g·(−c)·e^{iq·T}
            let mut coup_c = (0.0_f64, 0.0_f64); // Σ_T (−c)·e^{iq·T}
            for image in &fold.images {
                if same_atom && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let s = [
                    input.positions[i][0] - input.positions[j][0] + t[0],
                    input.positions[i][1] - input.positions[j][1] + t[1],
                    input.positions[i][2] - input.positions[j][2] + t[2],
                ];
                let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                if !(1.0e-12..=EEQBC_PERIODIC_CUTOFF).contains(&r) {
                    continue;
                }
                let c = cpair(r, rvdw, input.cap[i], input.cap[j]);
                let g = erf((r * r * gam2).sqrt()) / r;
                // The walker displacement is s = r_i − r_j + t = r_i − r_j − T
                // with T = −t, so the e^{iq·T} convention gives the angle
                // θ = −2π q·n(t).
                let theta = -two_pi
                    * (q_fractional[0] * image.n[0] as f64
                        + q_fractional[1] * image.n[1] as f64
                        + q_fractional[2] * image.n[2] as f64);
                let (sin, cos) = theta.sin_cos();
                coup_c.0 += (-c) * cos;
                coup_c.1 += (-c) * sin;
                coup_a.0 += g * (-c) * cos;
                coup_a.1 += g * (-c) * sin;
            }
            a_real[i][j] += coup_a.0;
            a_imag[i][j] += coup_a.1;
            c_real[i][j] += coup_c.0;
            c_imag[i][j] += coup_c.1;
        }
        // On-site parts, q-independent (see the module derivation): the full
        // incidence for the Laplacian diagonal, and the hardness/width row
        // plus identity for the Coulomb diagonal.
        c_real[i][i] += fold.full_incidence[i];
        let diag = input.eta[i] + SQRT_2_OVER_PI / radv[i];
        a_real[i][i] += diag * fold.full_incidence[i] + 1.0;
    }

    Ok(QFoldedEeqbc {
        q_fractional,
        a_real,
        a_imag,
        c_real,
        c_imag,
    })
}

impl QFoldedEeqbc {
    /// Number of primitive atoms.
    pub fn atoms(&self) -> usize {
        self.a_real.len()
    }

    /// Solve `Ã(q) δq = rhs` for a complex RHS, via the real embedding
    /// `[[Re, −Im], [Im, Re]]` of the Hermitian system (symmetric `2n×2n`,
    /// partial-pivot elimination — the production Γ solver). Returns
    /// `(Re δq, Im δq)` in e.
    ///
    /// Guards Hermiticity before solving: the assembly proves it
    /// analytically, so a defect above 1e-10 hartree/e² (assembly roundoff
    /// is ≤ 1e-14; a defect that large would corrupt charges at the ≥ 1e-10 e
    /// level through `‖Ã⁻¹‖ = O(1)`) can only be an assembly bug and is
    /// reported, never repaired.
    pub fn solve(&self, rhs_real: &[f64], rhs_imag: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let nat = self.atoms();
        if rhs_real.len() != nat || rhs_imag.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "q-folded EEQ-BC response RHS".to_string(),
                expected: format!("{nat} real and {nat} imaginary entries"),
                actual: format!("{} real, {} imaginary", rhs_real.len(), rhs_imag.len()),
            });
        }
        let mut defect = 0.0_f64;
        for i in 0..nat {
            for j in 0..nat {
                defect = defect.max((self.a_real[i][j] - self.a_real[j][i]).abs());
                defect = defect.max((self.a_imag[i][j] + self.a_imag[j][i]).abs());
            }
        }
        if !(defect <= 1.0e-10) {
            return Err(GxtbError::InvalidInput(format!(
                "q-folded EEQ-BC matrix at q = {:?} is not Hermitian \
                 (max defect {defect:.3e} hartree/e^2): assembly bug",
                self.q_fractional
            )));
        }
        let doubled = 2 * nat;
        let mut embedding = vec![vec![0.0; doubled]; doubled];
        for i in 0..nat {
            for j in 0..nat {
                embedding[i][j] = self.a_real[i][j];
                embedding[i][nat + j] = -self.a_imag[i][j];
                embedding[nat + i][j] = self.a_imag[i][j];
                embedding[nat + i][nat + j] = self.a_real[i][j];
            }
        }
        let mut rhs = vec![0.0; doubled];
        rhs[..nat].copy_from_slice(rhs_real);
        rhs[nat..].copy_from_slice(rhs_imag);
        let solution = solve_dense(embedding, rhs).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "q-folded EEQ-BC system is singular at q = {:?}",
                self.q_fractional
            ))
        })?;
        // `solve_dense` pivots by magnitude comparisons that every NaN fails,
        // so a non-finite assembly or RHS comes back as Some(NaN…) rather than
        // None — refuse it (the CPHF divergence-guard rule: unconverged charges
        // never escape silently).
        if solution.iter().any(|value| !value.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "q-folded EEQ-BC solve at q = {:?} produced non-finite charges: the \
                 folded matrix or the RHS carries NaN/Inf",
                self.q_fractional
            )));
        }
        Ok((solution[..nat].to_vec(), solution[nat..].to_vec()))
    }
}

/// The finite-q EEQ-BC charge response `δq(q) = Ã(q)⁻¹ rhs` for a
/// caller-supplied complex RHS (`rhs` in hartree/e, `δq` in e), fractional q
/// commensurate or not.
///
/// q on the Γ lattice (all components integral to 1e-12) is refused: at
/// exactly q = 0 the physical response carries the total-charge constraint
/// (the augmented system of `fold_periodic_eeqbc` and the implicit-
/// differentiation builders), which this unconstrained solve deliberately
/// drops — see the module docs for the exact relation between the two.
pub fn eeq_charge_response_q(
    input: &Eeqbc2025Input,
    q_fractional: [f64; 3],
    rhs_real: &[f64],
    rhs_imag: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    if q_fractional
        .iter()
        .all(|&component| (component - component.round()).abs() < 1.0e-12)
    {
        return Err(GxtbError::InvalidInput(format!(
            "q = {q_fractional:?} is a Γ-lattice point; the q = 0 EEQ-BC response carries \
             the total-charge constraint and belongs to the augmented Γ solve, not to \
             this unconstrained finite-q system"
        )));
    }
    fold_eeqbc_system_q(input, q_fractional)?.solve(rhs_real, rhs_imag)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};
    use crate::periodic::Lattice;
    use crate::phonon::supercell::build_supercell;

    /// Water motif with the reference-calibrated EEQ-BC parameters (the
    /// eeqbc.rs reference geometry), placed in the given cell. A 12-bohr
    /// cell makes the images genuinely interact (pinned by the existing
    /// supercell-invariance gate).
    fn water_crystal(cell: Lattice) -> Eeqbc2025Input {
        let aatoau = 1.0 / 0.529_177_210_67;
        let ang = [
            [0.0, 0.0, 0.0],
            [0.758_602, 0.0, 0.504_284],
            [-0.758_602, 0.0, 0.504_284],
        ];
        Eeqbc2025Input {
            positions: ang
                .iter()
                .map(|p| [p[0] * aatoau, p[1] * aatoau, p[2] * aatoau])
                .collect(),
            numbers: vec![8, 1, 1],
            total_charge: 0.0,
            chi: vec![1.968_035_346, 1.519_149_906_6, 1.519_149_906_6],
            eta: vec![-0.563_896_771_6, 9.058_206_151_1, 9.058_206_151_1],
            rad: vec![0.253_104_215_5, 0.983_941_008_4, 0.983_941_008_4],
            kcnchi: vec![1.664_205_594_8, 4.496_830_253_8, 4.496_830_253_8],
            kqchi: vec![1.742_423_317_5, 1.330_353_112_5, 1.330_353_112_5],
            cap: vec![7.347_860_698_2, 2.521_627_619_6, 2.521_627_619_6],
            rvdw_scale: vec![1.08, 1.0, 1.0],
            rcov: vec![1.273_558_323_9, 0.543_683_945_1, 0.543_683_945_1],
            avg_cn: vec![0.871_81, 0.392_11, 0.392_11],
            cell: Some(cell),
        }
    }

    fn cubic_cell() -> Lattice {
        Lattice::new([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]).unwrap()
    }

    /// Triclinic variant — no accidental symmetry helping the gates.
    fn triclinic_cell() -> Lattice {
        Lattice::new([[12.0, 0.0, 0.0], [0.6, 12.0, 0.0], [-0.4, 0.3, 12.0]]).unwrap()
    }

    /// q = 0 exactness pin: the mirror pair walk (needed for per-image
    /// phases) reproduces the Γ fold's atom blocks. Threshold 1e-13
    /// (dimensionless matrix-entry scale ~1; the only allowed difference is
    /// accumulation-order roundoff ≤ 1e-15 — measured 0 for `Ã`, and this
    /// pins the mirrored skip rules/window against convention drift in the
    /// single assembly owner).
    #[test]
    fn q_fold_matches_the_gamma_fold_at_q_zero() {
        let input = water_crystal(triclinic_cell());
        let fold = fold_periodic_eeqbc(&input).unwrap();
        let folded = fold_eeqbc_system_q(&input, [0.0, 0.0, 0.0]).unwrap();
        let nat = folded.atoms();
        let mut max_a = 0.0_f64;
        let mut max_c = 0.0_f64;
        let mut max_imag = 0.0_f64;
        for i in 0..nat {
            for j in 0..nat {
                max_a = max_a.max((folded.a_real[i][j] - fold.amat[i][j]).abs());
                max_c = max_c.max((folded.c_real[i][j] - fold.cmat[i][j]).abs());
                max_imag = max_imag
                    .max(folded.a_imag[i][j].abs())
                    .max(folded.c_imag[i][j].abs());
            }
        }
        eprintln!("EEQ_Q_ZERO_PIN max |A - A_fold| = {max_a:.3e}, |C - C_fold| = {max_c:.3e}");
        assert!(max_a < 1.0e-13, "A(0) drifts from the Γ fold: {max_a:.3e}");
        assert!(max_c < 1.0e-13, "C(0) drifts from the Γ fold: {max_c:.3e}");
        // sin(−0.0) products keep the imaginary parts at signed zero exactly.
        assert!(max_imag == 0.0, "imaginary part at q = 0: {max_imag:.3e}");
    }

    /// Part-level gates (a) + (b): Hermiticity and time reversal at a generic
    /// incommensurate q in a triclinic cell, plus non-vacuity of the phases.
    #[test]
    fn hermiticity_and_time_reversal_hold_at_generic_q() {
        let input = water_crystal(triclinic_cell());
        let q = [0.123, 0.456, -0.789];
        let plus = fold_eeqbc_system_q(&input, q).unwrap();
        let minus = fold_eeqbc_system_q(&input, [-q[0], -q[1], -q[2]]).unwrap();
        let nat = plus.atoms();

        // (a) Hermiticity. Threshold 1e-12 hartree/e² on O(1) entries: the
        // two triangle assemblies traverse the same image multiset in
        // different orders, so only accumulation roundoff (≤ 1e-15 over
        // ~300 images) may differ; anything larger is a broken fold. Impact:
        // a defect δ reaches the charges as ~δ·‖Ã⁻¹‖·‖rhs‖ ≈ δ e, far below
        // the 1e-8 e response gates.
        let mut defect = 0.0_f64;
        for i in 0..nat {
            for j in 0..nat {
                defect = defect.max((plus.a_real[i][j] - plus.a_real[j][i]).abs());
                defect = defect.max((plus.a_imag[i][j] + plus.a_imag[j][i]).abs());
                defect = defect.max((plus.c_real[i][j] - plus.c_real[j][i]).abs());
                defect = defect.max((plus.c_imag[i][j] + plus.c_imag[j][i]).abs());
            }
        }
        eprintln!("EEQ_Q_HERMITICITY max defect = {defect:.3e} hartree/e^2");
        assert!(defect < 1.0e-12, "Hermiticity defect {defect:.3e}");

        // (b) Time reversal Ã(−q) = conj(Ã(q)). Exact in IEEE arithmetic
        // (θ negates exactly, sin is odd / cos even exactly, identical
        // summation order), so the gate is machine zero with a 1e-15 guard
        // for portability.
        let mut tr = 0.0_f64;
        for i in 0..nat {
            for j in 0..nat {
                tr = tr.max((minus.a_real[i][j] - plus.a_real[i][j]).abs());
                tr = tr.max((minus.a_imag[i][j] + plus.a_imag[i][j]).abs());
                tr = tr.max((minus.c_real[i][j] - plus.c_real[i][j]).abs());
                tr = tr.max((minus.c_imag[i][j] + plus.c_imag[i][j]).abs());
            }
        }
        eprintln!("EEQ_Q_TIME_REVERSAL max defect = {tr:.3e} hartree/e^2");
        assert!(tr < 1.0e-15, "time-reversal defect {tr:.3e}");

        // Non-vacuity of the fold itself: a generic q must produce genuinely
        // complex couplings, or the phase plumbing is dead (e.g. n unused).
        // Measured 7.0e-5 hartree/e² (inter-cell capacitances are small at a
        // 12-bohr spacing); a dead phase path would leave ~1e-16, so 1e-6
        // separates the two by ten orders.
        let max_imag = (0..nat)
            .flat_map(|i| (0..nat).map(move |j| (i, j)))
            .map(|(i, j)| plus.a_imag[i][j].abs())
            .fold(0.0_f64, f64::max);
        eprintln!("EEQ_Q_FOLD max |Im A| = {max_imag:.3e} hartree/e^2");
        assert!(
            max_imag > 1.0e-6,
            "fold has no imaginary part: {max_imag:.3e}"
        );
    }

    /// THE gate (the phonon work(5)): the supercell EEQ modulation identity — an
    /// independent two-route check of the entire q-fold. For q commensurate
    /// with an N-supercell, the REAL supercell Γ solve (constraint row and
    /// all) of the phase-twisted probe `b̂_(T,κ) = Re[b_κ e^{iq·T}]` must
    /// reproduce `Re[δq_κ(q) e^{iq·T}]` from the primitive complex solve —
    /// and likewise for Im. The twisted probe has zero total weight
    /// (`Σ_T e^{iq·T} = 0`), so the supercell constraint is inert and its
    /// multiplier response vanishes — the same mechanism as the plan's
    /// phase-twist Ewald identity; both are asserted.
    ///
    /// Thresholds: 1e-8 e (plan-mandated ceiling; the measured agreement is
    /// ≤ 2e-18 e — the two routes are bitwise-consistent on this torus, so
    /// any future convention drift between them surfaces with ten orders of
    /// margin). Non-vacuity 1e-4 e: the measured response to the ~0.03
    /// hartree/e probe is 1.2e-3 e, so a dead solve (zeros) or a probe
    /// absorbed into a gauge mode fails loudly.
    #[test]
    fn the_supercell_eeq_modulation_identity_holds() {
        let two_pi = 2.0 * std::f64::consts::PI;
        // [2,1,1] exercises the real ±1 phase alternation (sign-sensitive),
        // [3,1,1] the genuinely complex third roots of unity.
        for (q, replication) in [
            ([0.5, 0.0, 0.0], [2usize, 1, 1]),
            ([1.0 / 3.0, 0.0, 0.0], [3, 1, 1]),
        ] {
            let primitive_input = water_crystal(cubic_cell());
            let nat = primitive_input.numbers.len();

            // Non-uniform complex probe (hartree/e). Non-uniformity is the
            // project's gauge-mode lesson: uniform probes can be absorbed at
            // Γ, so a vacuously passing identity must be impossible.
            let b_real = [0.03, -0.01, -0.02];
            let b_imag = [0.015, 0.025, -0.04];

            let (dq_real, dq_imag) =
                eeq_charge_response_q(&primitive_input, q, &b_real, &b_imag).unwrap();

            // Supercell geometry through the canonical builder (cell-major,
            // primitive-atom-minor ordering; integer cell coordinates).
            let atoms: Vec<Atom> = primitive_input
                .positions
                .iter()
                .zip(primitive_input.numbers.iter())
                .map(|(&position, &atomic_number)| Atom {
                    atomic_number,
                    position,
                })
                .collect();
            let molecule = Molecule::new(atoms, 0).unwrap().with_cell(cubic_cell());
            let supercell = build_supercell(&molecule, replication).unwrap();
            let cells = supercell.cell_count();

            let mut sc_input = primitive_input.clone();
            sc_input.positions = supercell
                .molecule
                .atoms()
                .iter()
                .map(|atom| atom.position)
                .collect();
            sc_input.cell = supercell.molecule.cell().cloned();
            let replicate =
                |values: &[f64]| -> Vec<f64> { (0..cells).flat_map(|_| values.to_vec()).collect() };
            sc_input.numbers = (0..cells)
                .flat_map(|_| primitive_input.numbers.clone())
                .collect();
            sc_input.chi = replicate(&primitive_input.chi);
            sc_input.eta = replicate(&primitive_input.eta);
            sc_input.rad = replicate(&primitive_input.rad);
            sc_input.kcnchi = replicate(&primitive_input.kcnchi);
            sc_input.kqchi = replicate(&primitive_input.kqchi);
            sc_input.cap = replicate(&primitive_input.cap);
            sc_input.rvdw_scale = replicate(&primitive_input.rvdw_scale);
            sc_input.rcov = replicate(&primitive_input.rcov);
            sc_input.avg_cn = replicate(&primitive_input.avg_cn);

            let sc_fold = fold_periodic_eeqbc(&sc_input).unwrap();
            let sc_nat = cells * nat;

            let phases: Vec<f64> = (0..cells)
                .map(|cell| {
                    let n = supercell.cells[cell];
                    two_pi * (q[0] * n[0] as f64 + q[1] * n[1] as f64 + q[2] * n[2] as f64)
                })
                .collect();

            // Route both Re and Im probes through the REAL augmented
            // supercell solve.
            for (part, expected_of) in [
                ("Re", 0usize), // b̂ = Re[b e^{iqT}], expect Re[δq e^{iqT}]
                ("Im", 1usize), // b̂ = Im[b e^{iqT}], expect Im[δq e^{iqT}]
            ] {
                let mut rhs = vec![0.0; sc_nat + 1];
                for cell in 0..cells {
                    let (sin, cos) = phases[cell].sin_cos();
                    for kappa in 0..nat {
                        rhs[cell * nat + kappa] = if expected_of == 0 {
                            b_real[kappa] * cos - b_imag[kappa] * sin
                        } else {
                            b_real[kappa] * sin + b_imag[kappa] * cos
                        };
                    }
                }
                // Commensurability makes the twisted probe traceless — the
                // constraint row sees nothing (mechanism check).
                let weight: f64 = rhs[..sc_nat].iter().sum();
                assert!(
                    weight.abs() < 1.0e-12,
                    "{part} twisted probe carries net weight {weight:.3e}"
                );

                let solution = solve_dense(sc_fold.amat.clone(), rhs).unwrap();
                // Constraint inertness: the multiplier response must vanish.
                assert!(
                    solution[sc_nat].abs() < 1.0e-10,
                    "{part} multiplier response {:.3e} at q = {q:?}",
                    solution[sc_nat]
                );
                let mut max_dev = 0.0_f64;
                for cell in 0..cells {
                    let (sin, cos) = phases[cell].sin_cos();
                    for kappa in 0..nat {
                        let expected = if expected_of == 0 {
                            dq_real[kappa] * cos - dq_imag[kappa] * sin
                        } else {
                            dq_real[kappa] * sin + dq_imag[kappa] * cos
                        };
                        max_dev = max_dev.max((solution[cell * nat + kappa] - expected).abs());
                    }
                }
                eprintln!(
                    "EEQ_Q_SUPERCELL {replication:?} q = {q:?} {part}: max dev = {max_dev:.3e} e"
                );
                assert!(
                    max_dev < 1.0e-8,
                    "supercell modulation identity broken ({part}, q = {q:?}): {max_dev:.3e} e"
                );
            }

            // Non-vacuity (gate d): the probe must actually move the charges.
            let max_dq = dq_real
                .iter()
                .chain(dq_imag.iter())
                .map(|value| value.abs())
                .fold(0.0_f64, f64::max);
            eprintln!("EEQ_Q_SUPERCELL max |δq(q)| = {max_dq:.3e} e");
            assert!(max_dq > 1.0e-4, "vacuous response: {max_dq:.3e} e");
        }
    }

    /// Part-level gate (c): the q → 0 limit, in the two halves worked out in
    /// the module docs.
    ///
    /// 1. Constraint algebra at Γ: for ANY probe b, the constrained Γ
    ///    response is `A₀⁻¹b − λ·A₀⁻¹1` with `λ = (1ᵀA₀⁻¹b)/(1ᵀA₀⁻¹1)` —
    ///    verified against the augmented solve to 1e-11 e (two independent
    ///    solver paths, entries O(1e-2) e).
    /// 2. Continuity: for the constraint-inert probe `b = A₀·w`, `1ᵀw = 0`,
    ///    the constrained Γ response is exactly `w` and `δq(q) → w`. The
    ///    approach is O(q) (the folded couplings have nonzero first moments):
    ///    measured err(1e-3) = 8.1e-10 e, err(1e-4) = 8.1e-11 e (ratio 10.0,
    ///    clean first order; the prefactor is small because the inter-cell
    ///    couplings carrying the phases are ~1e-4 hartree/e²). Gates:
    ///    monotone decrease plus err(q = 1e-4) ≤ 1e-9 e — an order of
    ///    headroom over the measurement while still catching any O(q⁰)
    ///    discontinuity (which would show up at the ~1e-2 e probe scale).
    #[test]
    fn the_q_to_zero_limit_matches_the_constrained_gamma_response() {
        let input = water_crystal(triclinic_cell());
        let fold = fold_periodic_eeqbc(&input).unwrap();
        let folded0 = fold_eeqbc_system_q(&input, [0.0, 0.0, 0.0]).unwrap();
        let nat = folded0.atoms();
        let zeros = vec![0.0; nat];

        // --- 1. The constraint-removal algebra at Γ (exact identity). ---
        let b_generic = [0.04, 0.01, -0.02];
        let (u, u_imag) = folded0.solve(&b_generic, &zeros).unwrap(); // A₀⁻¹ b
        let ones = vec![1.0; nat];
        let (v, v_imag) = folded0.solve(&ones, &zeros).unwrap(); // A₀⁻¹ 1
        assert!(
            u_imag
                .iter()
                .chain(v_imag.iter())
                .all(|x| x.abs() < 1.0e-14),
            "real system produced imaginary response"
        );
        let lambda = u.iter().sum::<f64>() / v.iter().sum::<f64>();
        let mut rhs_aug = vec![0.0; nat + 1];
        rhs_aug[..nat].copy_from_slice(&b_generic);
        let constrained = solve_dense(fold.amat.clone(), rhs_aug).unwrap();
        let mut max_dev = (constrained[nat] - lambda).abs();
        for i in 0..nat {
            max_dev = max_dev.max((constrained[i] - (u[i] - lambda * v[i])).abs());
        }
        eprintln!("EEQ_Q_GAMMA_ALGEBRA max dev = {max_dev:.3e} e");
        assert!(
            max_dev < 1.0e-11,
            "constraint algebra broken: {max_dev:.3e}"
        );

        // --- 2. Continuity onto a constraint-inert probe. ---
        let w = [0.02, -0.05, 0.03]; // 1ᵀw = 0, non-uniform (gauge lesson)
        let mut b_inert = vec![0.0; nat];
        for i in 0..nat {
            for j in 0..nat {
                b_inert[i] += folded0.a_real[i][j] * w[j];
            }
        }
        // The augmented Γ solve must return exactly (w, λ = 0): the inert
        // probe has no charge-injection component by construction.
        let mut rhs_aug = vec![0.0; nat + 1];
        rhs_aug[..nat].copy_from_slice(&b_inert);
        let gamma = solve_dense(fold.amat.clone(), rhs_aug).unwrap();
        let mut gamma_dev = gamma[nat].abs();
        for i in 0..nat {
            gamma_dev = gamma_dev.max((gamma[i] - w[i]).abs());
        }
        eprintln!("EEQ_Q_GAMMA_INERT max dev = {gamma_dev:.3e} e");
        assert!(
            gamma_dev < 1.0e-12,
            "inert-probe Γ response: {gamma_dev:.3e}"
        );

        let error_at = |scale: f64| -> f64 {
            let (dq_real, dq_imag) =
                eeq_charge_response_q(&input, [scale, 0.0, 0.0], &b_inert, &zeros).unwrap();
            let mut err = 0.0_f64;
            for i in 0..nat {
                err = err.max((dq_real[i] - w[i]).abs()).max(dq_imag[i].abs());
            }
            err
        };
        let coarse = error_at(1.0e-3);
        let fine = error_at(1.0e-4);
        eprintln!("EEQ_Q_CONTINUITY err(1e-3) = {coarse:.3e} e, err(1e-4) = {fine:.3e} e");
        assert!(
            fine < coarse,
            "response does not approach the Γ limit: {fine:.3e} !< {coarse:.3e}"
        );
        assert!(fine < 1.0e-9, "q → 0 limit off: err(1e-4) = {fine:.3e} e");

        // Non-vacuity (gate d): the limit response itself is non-trivial.
        let max_w = w.iter().map(|value| value.abs()).fold(0.0_f64, f64::max);
        assert!(max_w > 1.0e-2, "probe too weak to be a meaningful gate");
    }

    /// The physics-facing entry refuses Γ-lattice q (the constraint belongs
    /// to the augmented Γ machinery, not to this unconstrained solve).
    #[test]
    fn gamma_lattice_q_is_refused_by_the_response_entry() {
        let input = water_crystal(cubic_cell());
        let rhs = vec![0.0; 3];
        for q in [[0.0, 0.0, 0.0], [1.0, -2.0, 3.0]] {
            let error = eeq_charge_response_q(&input, q, &rhs, &rhs).unwrap_err();
            let message = error.to_string();
            assert!(
                message.contains("Γ-lattice"),
                "wrong refusal message: {message}"
            );
        }
    }
}
