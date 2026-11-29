// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! DFPT the d/dk state: the `d/dk` state (design §6 (the periodic electric-field response)) — closed form, no kernel.
//!
//! # What this module is
//!
//! Everything the periodic electric field needs that is NOT a response solve:
//! the analytic `k` derivatives of the Bloch matrices, the orbital rotation
//! `U^{k_α}` they imply, and the periodic POSITION operator `X(k)`
//! (`CONV-POS`). [`super::field`] assembles them into the field perturbation;
//! [`super::berry`] uses the same `X` in its finite-`b` (Wilson-loop) form.
//!
//! # The k derivatives
//!
//! With `M(k) = Σ_T M(T) e^{ik·T}` (`CONV-BLOCH`),
//!
//! ```text
//!   ∂M/∂k_α        = Σ_T (i T_α) e^{ik·T} M(T)
//!   ∂²M/∂k_α∂k_β   = Σ_T (−T_α T_β) e^{ik·T} M(T)
//! ```
//!
//! exactly — the fold is an entire function of `k`, so no difference is taken
//! anywhere in this file. [`bloch_derivative`] is the one place the factor
//! `Π_a (i T_a)` is written.
//!
//! # The rotation `U^{k_α}`, and the two gauges it comes in
//!
//! Differentiating `H(k) C = S(k) C ε` with `Cᴴ S C = 1` and writing
//! `∂_{k_α} C = C U^{k_α}`,
//!
//! ```text
//!   U^{k_α}_mn = [Cᴴ(H_α − ε_n S_α)C]_mn / (ε_n − ε_m)          (m ≠ n)
//!   U^{k_α} + U^{k_α ᴴ} = − Cᴴ S_α C                            (normalization)
//! ```
//!
//! over ALL band pairs — a finite AO basis is self-complete, so this is not an
//! occupied–virtual response and there is no sum over states outside the
//! basis. The normalization identity fixes only the HERMITIAN part of each
//! diagonal / degenerate block; the anti-Hermitian part is the gauge:
//!
//! * [`KDerivative::eigenvector_rotation`] is the TRUE derivative of the
//!   individually normalized eigenvectors — the closed form everywhere off the
//!   diagonal, `U_nn = −½[CᴴS_αC]_nn` on it. It needs every band pair to be
//!   non-degenerate and REFUSES otherwise, because the closed form divides by
//!   `ε_n − ε_m`. This is the object the `∂²ε/∂k∂k` gate differentiates.
//! * [`KDerivative::response_rotation`] is the PARALLEL-TRANSPORT gauge design §6
//!   prescribes for the field response: closed form on the occupied–virtual
//!   blocks (gapped by the degeneracy screen, so always well defined) and
//!   `U_oo = −½[C_oᴴ S_α C_o]`, `U_vv = −½[C_vᴴ S_α C_v]` inside each
//!   manifold. It is defined at every `k` of a BvK grid, degeneracies at high
//!   symmetry included — which the eigenvector gauge is not, and the grid is
//!   full of them.
//!
//! Nothing observable distinguishes them: the field right-hand side reads only
//! the occupied–virtual block, where the two agree exactly, and the diagonal
//! enters only through the Hermitian combination the normalization fixes.
//!
//! # The position operator (`CONV-POS`, design §6, theory §8)
//!
//! ```text
//!   X^α(T) := ⟨μ,0| (r − T)_α |ν,T⟩          (KET-cell referenced)
//!   X(k)    = Σ_T e^{ik·T} X(T)
//! ```
//!
//! g-xTB's own field coupling is not the exact dipole integral: a uniform
//! field enters the production Fock through the Mulliken-charge channel
//! (`v_A = −F·R_A` mapped as `½(v_μ + v_ν) S_μν`) plus the AES atomic-dipole
//! channel. The first channel IS the symmetric-site position operator, so the
//! model-consistent `X` is
//!
//! ```text
//!   X^α(T)_μν = ½ (τ_μ + τ_ν − T)_α S(T)_μν
//!   X(k)      = ½(τ_μ + τ_ν) S(k) + (i/2) ∂_kS(k)
//! ```
//!
//! and the on-site (intra-atomic) part of the dipole lives in the AES channel,
//! which [`super::field`] adds separately. Using the exact `⟨μ|r|ν⟩` moment
//! here instead would build a field operator the SCF does not have, and the
//! large-box limit against the molecular `static_polarizability` — whose
//! operator is the production one — would miss by the difference between the
//! two models rather than by a convergence error.
//!
//! # Where the field operator comes from, and what pins its two signs
//!
//! Derivation (no hand-waving about `r` on a lattice). With
//! `|u_{nk}⟩ = e^{−ik·r}|ψ_{nk}⟩` and `|χ_{μk}⟩ = e^{−ik·r}|φ_{μk}⟩`,
//!
//! ```text
//!   ∂_k |χ_{νk}⟩ = −i Σ_T e^{ik·T} e^{−ik·r} (r − T) |ν,T⟩   ⇒
//!   ⟨χ_μ|∂_kχ_ν⟩ = −i X(k)_μν
//!   ⟨u_m|∂_k u_n⟩ = [CᴴS ∂_kC]_mn − i[CᴴXC]_mn = U^k_mn − i[CᴴXC]_mn
//!   ⟨ψ_m| r |ψ_n⟩ = i ⟨u_m|∂_k u_n⟩ = [CᴴXC]_mn + i U^k_mn  =:  Ω(k)_mn
//! ```
//!
//! Two identities are asserted numerically:
//!
//! ```text
//!   ∂_kS(k) = i ( X(k)ᴴ − X(k) )        (exact; the Peierls form S·diag(R) fails it)
//!   Ω(k) = Cᴴ X(k) C + i U^{k}          is HERMITIAN
//! ```
//!
//! What Hermiticity does and does NOT settle, stated precisely because the
//! first draft of this module overclaimed it. Writing `B := Cᴴ(∂_kS)C` and
//! using `X − Xᴴ = i∂_kS` with `U + Uᴴ = −CᴴS_αC`:
//!
//! | operator | `Ω − Ωᴴ` |
//! |---|---|
//! | `CᴴXC + iU`  (correct)  | `iB − iB = 0` |
//! | `CᴴXᴴC + iU` (ket-cell phase dropped) | `−2iB` |
//! | `CᴴXC − iU`  (covariant sign flipped) | `+2iB` |
//! | `CᴴXᴴC − iU` (both) | `0` |
//!
//! So Hermiticity rules out exactly the two MIXED combinations — which are
//! precisely the two realistic bugs, since dropping the ket-cell phase turns
//! `X` into `Xᴴ` WITHOUT touching the covariant sign, and flipping the
//! covariant sign leaves `X` alone. It does NOT separate the correct operator
//! from its mirror `CᴴXᴴC − iU`; that one is Hermitian too, and differs by
//! `−i(U − Uᴴ)`. The mirror is excluded by the REPRESENTATIVE-INDEPENDENCE
//! gate in [`super::field`]: under a change of representative the correct
//! combination is invariant (`X` gains `SΔ`, `iU` loses `CᴴSΔC`, and they
//! cancel) while the mirror gains `Cᴴ(ΔS + SΔ)C`. The two gates together pin
//! the operator; either one alone does not.

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::molecule::dot;
use crate::periodic::complex::{
    ComplexEigenDecomposition, bloch_matrix, generalized_hermitian_eigen,
};

use super::ground_state::BlochGroundState;

/// Smallest `|ε_n − ε_m|` (Eh) [`KDerivative::eigenvector_rotation`] accepts.
/// The eigenvector derivative divides by it; inside a degenerate block the
/// individual eigenvectors are not differentiable at all (only the projector
/// is), so this is a typed refusal, never a floored denominator.
pub const EIGENVECTOR_GAUGE_FLOOR: f64 = 1.0e-6;

/// The MINIMUM-IMAGE image family a `k` derivative must be taken over.
///
/// # Why this type exists (it is not bookkeeping)
///
/// `crate::integrals::kpoint_realspace_blocks` labels the BvK cells
/// `T_c = c·a` with `c = 0 … N−1`, all on ONE side. Every Bloch fold on the
/// grid is unaffected — `e^{ik·N a} = 1` there — so the ground state does not
/// care. A `k` DERIVATIVE does: `Σ_T (iT) e^{ik·T} M(T)` with `T = 2a` where
/// the physical image is `−a` differentiates a completely different
/// interpolant, and the identity `∂_kS = i(Xᴴ − X)` (which needs
/// `X(−T)ᵀ`-type pairing) fails outright. The same applies to `solve_at` at
/// any k BETWEEN grid points, which the Berry string and every finite-
/// difference gate use.
///
/// # The minimum image is per AO PAIR, not per cell
///
/// The obvious relabelling — send cell `c` to whichever of `c` and `c − N` is
/// shorter — is WRONG here, and the representative-independence gate is what
/// says so (it moved `ε∞` on NaCl from 14.6 to 79.2). A per-cell rule does not
/// commute with a change of representative: relabelling AO `ν` into cell `δ_ν`
/// maps `M(T) → M(T + δ_ν − δ_μ)`, and `T^min(c + δ_ν − δ_μ) ≠ T^min(c) + δ_μ
/// − δ_ν` whenever the two wrap differently, so `S̃(k) = D S Dᴴ` holds on the
/// grid but its DERIVATIVE does not.
///
/// The convention that does commute is the standard pair minimum image: for
/// each entry `(μ,ν)` of each cell block, choose the periodic image minimizing
/// the PHYSICAL separation `|T + τ_ν − τ_μ|`. Under the relabelling both `T`
/// and `τ` shift so that the separation set is identical, the minimizer tracks
/// it exactly, and `S̃(k) = D(k) S(k) D(k)ᴴ` holds together with every
/// derivative. It is also the physically right interpolant — the shortest bond
/// rather than the shortest cell.
///
/// Exact ties (a separation equidistant between two images, which symmetry
/// produces routinely) are SPLIT equally between them. That keeps the family
/// closed under `T → −T` with transposition — which the `∂_kS = i(Xᴴ − X)`
/// identity needs — and it makes the derivative of a half-period shell zero,
/// the honest answer for a mesh that carries no information about `∂_k` there.
///
/// [`BlochImages::minimum_image`] asserts the fold is unchanged at every grid
/// point (`e^{ik·N a} = 1`), so a relabelling bug cannot pass silently.
///
/// The relabelling is a fixed linear map from cell-major blocks to
/// minimum-image blocks, decided by the AO centres alone, and it is STORED
/// ([`BlochImages::relabel`]) so that any other block family on the same
/// cells — the displacement derivatives `∂S/∂u(T)` the Born charges need —
/// lands on exactly the same translations with exactly the same tie
/// weights. Deciding the image per family from its own sparsity would let
/// `S(T)` and `∂S/∂u(T)` disagree wherever an overlap vanishes by symmetry
/// while its derivative does not.
#[derive(Clone, Debug)]
pub struct BlochImages {
    /// Cell-major Fock blocks relabelled onto minimum images.
    /// For the unfolded metric family, use `fock_derivative` to obtain the
    /// matched orthogonal-Hamiltonian interpolant and its derivatives.
    pub fock: Vec<Matrix>,
    /// `S(T)` blocks, same order.
    pub overlap: Vec<Matrix>,
    /// Minimum-image Cartesian translations.
    pub translations: Vec<[f64; 3]>,
    /// Reciprocal rows (fractional → Cartesian `k`).
    pub reciprocal: [[f64; 3]; 3],
    /// Primitive lattice vectors.
    pub primitive_vectors: [[f64; 3]; 3],
    /// AOs per primitive cell.
    pub nao_primitive: usize,
    /// Cell-major block count the map was built for.
    cells: usize,
    /// The relabelling: `(cell, row, col, slot, weight)` — entry `(row, col)`
    /// of cell block `cell` goes to minimum-image block `slot` with `weight`
    /// (`1` except at an exact tie, which is split).
    map: Vec<(usize, usize, usize, usize, f64)>,
    pub(crate) unaliased_metric: bool,
    orthogonal_fock: Option<super::orthogonal_interpolation::OrthogonalFock>,
}

impl BlochImages {
    /// Relabel a cell-indexed family onto its minimum images (see the type
    /// docs). `fock` / `overlap` are the CELL-MAJOR blocks; `replication` the
    /// BvK factors.
    pub fn minimum_image(
        fock: &[Matrix],
        overlap: &[Matrix],
        replication: [usize; 3],
        primitive_vectors: [[f64; 3]; 3],
        reciprocal: [[f64; 3]; 3],
        grid: &[[f64; 3]],
        ao_position: &[[f64; 3]],
    ) -> Result<Self> {
        let cells = replication
            .into_iter()
            .try_fold(1usize, |n, m| n.checked_mul(m))
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "minimum-image replication must be positive and representable".into(),
                )
            })?;
        if fock.len() != cells || overlap.len() != cells {
            return Err(GxtbError::DimensionMismatch {
                context: "minimum-image relabelling".to_string(),
                expected: format!("{cells} blocks"),
                actual: format!("{} Fock / {} overlap", fock.len(), overlap.len()),
            });
        }
        let nao_primitive = fock.first().map(Matrix::nrows).unwrap_or(0);
        if ao_position.len() != nao_primitive {
            return Err(GxtbError::DimensionMismatch {
                context: "minimum-image relabelling: AO centres".to_string(),
                expected: format!("{nao_primitive} AO positions"),
                actual: format!("{}", ao_position.len()),
            });
        }
        // Distinct chosen translations, keyed by the integer triple
        // `n + m·N` so the same lattice vector is never stored twice.
        let mut keys: Vec<[i64; 3]> = Vec::new();
        let cartesian = |key: [i64; 3]| -> [f64; 3] {
            let mut tau = [0.0f64; 3];
            for axis in 0..3 {
                for (component, row) in primitive_vectors.iter().enumerate() {
                    tau[axis] += key[component] as f64 * row[axis];
                }
            }
            tau
        };
        let supercell = crate::periodic::Lattice::new(std::array::from_fn(|i| {
            primitive_vectors[i].map(|x| x * replication[i] as f64)
        }))?;
        if ao_position.iter().flatten().any(|x| !x.is_finite()) {
            return Err(GxtbError::InvalidInput(
                "minimum-image AO centres must be finite".into(),
            ));
        }
        // The map is decided for EVERY entry, zero or not: a block family
        // relabelled later through it may be non-zero where `F` and `S` both
        // vanish (an overlap zero by symmetry whose derivative is not).
        let mut map: Vec<(usize, usize, usize, usize, f64)> =
            Vec::with_capacity(cells * nao_primitive * nao_primitive);
        for cell in 0..cells {
            let n3 = (cell % replication[2]) as i64;
            let n2 = ((cell / replication[2]) % replication[1]) as i64;
            let n1 = (cell / (replication[1] * replication[2])) as i64;
            let base = [n1, n2, n3];
            for row in 0..nao_primitive {
                for col in 0..nao_primitive {
                    // Shortest PHYSICAL separation `T + τ_ν − τ_μ` over the
                    // periodic images of this cell.
                    let translation = cartesian(base);
                    let separation = std::array::from_fn(|i| {
                        translation[i] + ao_position[col][i] - ao_position[row][i]
                    });
                    let shifts = supercell.nearest_shifts(separation, |_| 1.0e-9);
                    if shifts.is_empty() {
                        return Err(GxtbError::InvalidInput(
                            "no finite minimum-image AO separation".into(),
                        ));
                    }
                    let weight = 1.0 / shifts.len() as f64;
                    for shift in shifts {
                        let key =
                            std::array::from_fn(|i| base[i] + shift[i] * replication[i] as i64);
                        let slot = match keys.iter().position(|existing| *existing == key) {
                            Some(position) => position,
                            None => {
                                keys.push(key);
                                keys.len() - 1
                            }
                        };
                        map.push((cell, row, col, slot, weight));
                    }
                }
            }
        }
        let translations: Vec<[f64; 3]> = keys.iter().map(|key| cartesian(*key)).collect();
        let mut images = Self {
            fock: Vec::new(),
            overlap: Vec::new(),
            translations,
            reciprocal,
            primitive_vectors,
            nao_primitive,
            cells,
            map,
            unaliased_metric: false,
            orthogonal_fock: None,
        };
        images.fock = images.relabel(fock)?;
        images.overlap = images.relabel(overlap)?;
        // The relabelling must preserve both the metric and the
        // Hamiltonian pencil on every commensurate grid point.
        let cell_translations: Vec<_> = (0..cells)
            .map(|cell| cartesian([
                (cell / (replication[1] * replication[2])) as i64,
                ((cell / replication[2]) % replication[1]) as i64,
                (cell % replication[2]) as i64,
            ]))
            .collect();
        let grid_points: Vec<_> = grid.iter().map(|&k| images.cartesian_k(k)).collect();
        validate_grid_fold(
            overlap, &cell_translations, &images.overlap, &images.translations, &grid_points,
        )?;
        let raw = grid_fold_error(
            fock, &cell_translations, &images.fock, &images.translations, &grid_points,
        )?;
        if raw > 1.0e-10 {
            // A common term c*S carries an arbitrary energy origin. This
            // term is already certified by the overlap check, and its
            // absolute rounding error does not quantify a relabelling error
            // of the physical Hamiltonian.
            let centered = center_image_pencil(fock, overlap);
            let relabelled = images.relabel(&centered)?;
            validate_grid_fold(
                &centered, &cell_translations, &relabelled, &images.translations, &grid_points,
            )?;
        }
        Ok(images)
    }

    /// Put another CELL-MAJOR block family (same cells, same AO layout) onto
    /// this family's minimum-image translations, through the stored map.
    pub fn relabel(&self, blocks: &[Matrix]) -> Result<Vec<Matrix>> {
        if self.unaliased_metric {
            return Err(GxtbError::InvalidInput("geometry block relabelling requires the torus metric; an unfolded metric needs its own geometry derivatives".into()));
        }
        if blocks.len() != self.cells {
            return Err(GxtbError::DimensionMismatch {
                context: "minimum-image relabelling of a block family".to_string(),
                expected: format!("{} cell blocks", self.cells),
                actual: format!("{}", blocks.len()),
            });
        }
        for block in blocks {
            if block.nrows() != self.nao_primitive || block.ncols() != self.nao_primitive {
                return Err(GxtbError::DimensionMismatch {
                    context: "minimum-image relabelling of a block family".to_string(),
                    expected: format!("{0}x{0} blocks", self.nao_primitive),
                    actual: format!("{}x{}", block.nrows(), block.ncols()),
                });
            }
        }
        let mut out: Vec<Matrix> = (0..self.translations.len())
            .map(|_| Matrix::zeros(self.nao_primitive, self.nao_primitive))
            .collect();
        for &(cell, row, col, slot, weight) in &self.map {
            let value = blocks[cell][(row, col)];
            if value != 0.0 {
                out[slot][(row, col)] += value * weight;
            }
        }
        Ok(out)
    }

    /// The whole family of a [`BlochGroundState`], minimum-image relabelled.
    pub fn of(ground: &BlochGroundState, ao_position: &[[f64; 3]]) -> Result<Self> {
        let mut images = Self::minimum_image(
            ground.fock_blocks(),
            ground.overlap_blocks(),
            ground.replication,
            *ground.primitive_vectors(),
            *ground.reciprocal(),
            ground.kpoints(),
            ao_position,
        )?;
        if hermitian_bloch_derivative(&images.fock, &images.translations, [0.0; 3], &[]).is_err() {
            // A home row need not satisfy exact translation symmetry at the
            // last SCF residual. Reconstruct its validated Hermitian pencil,
            // rather than weakening the real-space adjoint-image check.
            let blocks = canonical_grid_fock(ground)?;
            images.fock = images.relabel(&blocks)?;
            hermitian_bloch_derivative(&images.fock, &images.translations, [0.0; 3], &[])?;
        }
        Ok(images)
    }

    /// Off-grid, fixed-geometry family for band transport and Wilson loops.
    /// Interpolate the SCF Hamiltonian in symmetric orthogonal AO coordinates
    /// and reconstruct the AO Fock with the unfolded Gaussian metric.
    /// Both matrices reproduce the SCF grid without off-grid metric aliasing.
    /// Geometry-response relabelling is refused on this family; those callers
    /// must supply derivatives of the unfolded integrals as well.
    pub fn of_unaliased_metric(
        ground: &BlochGroundState,
        ao_position: &[[f64; 3]],
        state: &crate::integrals::GeneratedScfState,
        molecule: &crate::molecule::Molecule,
    ) -> Result<Self> {
        let mut images = Self::of(ground, ao_position)?;
        let (overlap, translations) =
            crate::integrals::kpoint_unaliased_overlap(state, molecule, ground.replication)?;
        images.overlap = vec![
            Matrix::zeros(images.nao_primitive, images.nao_primitive);
            images.translations.len()
        ];
        for (block, translation) in overlap.into_iter().zip(translations) {
            let slot = match images
                .translations
                .iter()
                .position(|old| (0..3).all(|a| (old[a] - translation[a]).abs() < 1.0e-9))
            {
                Some(slot) => slot,
                None => {
                    images.translations.push(translation);
                    images
                        .fock
                        .push(Matrix::zeros(images.nao_primitive, images.nao_primitive));
                    images
                        .overlap
                        .push(Matrix::zeros(images.nao_primitive, images.nao_primitive));
                    images.translations.len() - 1
                }
            };
            images.overlap[slot].add_assign(&block)?;
        }
        images.orthogonal_fock = Some(
            super::orthogonal_interpolation::OrthogonalFock::from_ground(ground, ao_position)?,
        );
        images.unaliased_metric = true;
        Ok(images)
    }

    /// Matched AO Fock matrix or its Cartesian k derivative through order two.
    /// The unfolded family includes derivatives of both metric square roots.
    pub fn fock_derivative(&self, k: [f64; 3], axes: &[usize]) -> Result<Mat<c64>> {
        if let Some(model) = &self.orthogonal_fock {
            model.ao_fock(&self.overlap, &self.translations, k, axes)
        } else {
            hermitian_bloch_derivative(&self.fock, &self.translations, k, axes)
        }
    }

    /// Cartesian `k` from fractional (primitive reciprocal units).
    pub fn cartesian_k(&self, fractional: [f64; 3]) -> [f64; 3] {
        let mut cartesian = [0.0f64; 3];
        for (index, row) in self.reciprocal.iter().enumerate() {
            for axis in 0..3 {
                cartesian[axis] += fractional[index] * row[axis];
            }
        }
        cartesian
    }

    /// The FRACTIONAL step whose Cartesian image is `delta`.
    pub fn fractional_step(&self, delta: [f64; 3]) -> [f64; 3] {
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut out = [0.0f64; 3];
        for (index, vector) in self.primitive_vectors.iter().enumerate() {
            out[index] = dot(*vector, delta) / two_pi;
        }
        out
    }

    /// `F(k) C = S(k) C ε` over THIS family — the interpolant every derivative
    /// in this module differentiates, so a finite-difference gate must use it
    /// rather than [`BlochGroundState::solve_at`] (which agrees on the grid
    /// and nowhere else).
    pub fn solve_at(&self, fractional: [f64; 3]) -> Result<ComplexEigenDecomposition> {
        if fractional.iter().any(|component| !component.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "Bloch solve needs a finite fractional k, got {fractional:?}"
            )));
        }
        let k = self.cartesian_k(fractional);
        let fock = self.fock_derivative(k, &[])?;
        let overlap = bloch_matrix(&self.overlap, &self.translations, k)?;
        let defect = hermiticity_defect(&fock).max(hermiticity_defect(&overlap));
        if !(defect <= super::ground_state::BLOCH_HERMITICITY_TOLERANCE) {
            return Err(GxtbError::InvalidInput(format!(
                "the minimum-image Bloch fold is not Hermitian at k = {fractional:?} \
                 ({defect:.3e}): the image family is not closed under T → −T"
            )));
        }
        let eigen = generalized_hermitian_eigen(&fock, &overlap)?;
        for value in &eigen.values {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "non-finite band energy at k = {fractional:?}"
                )));
            }
        }
        Ok(eigen)
    }
}

fn center_image_pencil(fock: &[Matrix], overlap: &[Matrix]) -> Vec<Matrix> {
    let home_metric = &overlap[0];
    let mut most_weight = 0.0_f64;
    let mut origin = 0.0;
    for i in 0..home_metric.nrows() {
        let weight = home_metric[(i, i)];
        if weight.abs() > most_weight {
            let estimate = fock[0][(i, i)] / weight;
            if estimate.is_finite() {
                most_weight = weight.abs();
                origin = estimate;
            }
        }
    }
    fock.iter().zip(overlap).map(|(h, s)| {
        let mut centered = h.clone();
        for row in 0..h.nrows() {
            for col in 0..h.ncols() {
                centered[(row, col)] = (-origin).mul_add(s[(row, col)], h[(row, col)]);
            }
        }
        centered
    }).collect()
}

fn grid_fold_error(
    original: &[Matrix],
    original_translations: &[[f64; 3]],
    relabelled: &[Matrix],
    image_translations: &[[f64; 3]],
    grid: &[[f64; 3]],
) -> Result<f64> {
    let mut worst = 0.0_f64;
    for &k in grid {
        let old = bloch_matrix(original, original_translations, k)?;
        let new = bloch_matrix(relabelled, image_translations, k)?;
        for row in 0..old.nrows() {
            for col in 0..old.ncols() {
                let delta = new[(row, col)] - old[(row, col)];
                let deviation = delta.re.hypot(delta.im);
                if !deviation.is_finite() {
                    return Err(GxtbError::InvalidInput(
                        "the minimum-image relabelling produced a nonfinite Bloch fold".into(),
                    ));
                }
                worst = worst.max(deviation);
            }
        }
    }
    Ok(worst)
}

fn validate_grid_fold(
    original: &[Matrix],
    original_translations: &[[f64; 3]],
    relabelled: &[Matrix],
    image_translations: &[[f64; 3]],
    grid: &[[f64; 3]],
) -> Result<()> {
    let mismatch = grid_fold_error(original, original_translations, relabelled, image_translations, grid)?;
    if mismatch > 1.0e-10 {
        return Err(GxtbError::InvalidInput(format!(
            "the minimum-image relabelling moved a Bloch fold on the grid by {mismatch:.3e}; \
             check the real-space image assignment and that the grid is commensurate"
        )));
    }
    Ok(())
}

/// AO Fock blocks reconstructed from the cached SCF eigensystem:
/// F(k) = (S C) epsilon (S C)^H. The inverse Fourier transform is assembled
/// by independent adjoint pairs. A correction exceeding the existing
/// 1e-10 grid-fidelity criterion is refused, including nonfinite input.
fn canonical_grid_fock(ground: &BlochGroundState) -> Result<Vec<Matrix>> {
    let n = ground.nao_primitive;
    let cells = ground.kpoints().len();
    let mut grid = Vec::with_capacity(cells);
    for (index, point) in ground.kpoints().iter().enumerate() {
        let k = std::array::from_fn(|a| (0..3).map(|b| point[b] * ground.reciprocal()[b][a]).sum());
        let s = bloch_matrix(ground.overlap_blocks(), ground.translations(), k)?;
        let eigen = ground.eigen_at(index)?;
        let sc = super::metric_transport::product(&s, &eigen.vectors);
        let adjoint = Mat::from_fn(n, n, |i, j| sc[(j, i)].conj());
        let energies = Mat::from_fn(n, n, |i, j| {
            c64::new(if i == j { eigen.values[i] } else { 0.0 }, 0.0)
        });
        grid.push(hermitian_mo_derivative(&adjoint, &energies)?);
    }
    let factors = ground.replication;
    let mut blocks = vec![Matrix::zeros(n, n); cells];
    for cell in 0..cells {
        let key = [
            cell / (factors[1] * factors[2]),
            (cell / factors[2]) % factors[1],
            cell % factors[2],
        ];
        let negative = std::array::from_fn::<_, 3, _>(|a| (factors[a] - key[a]) % factors[a]);
        let partner = (negative[0] * factors[1] + negative[1]) * factors[2] + negative[2];
        for i in 0..n {
            for j in 0..n {
                if (cell, i, j) > (partner, j, i) {
                    continue;
                }
                let mut value = c64::new(0.0, 0.0);
                for (point, f) in ground.kpoints().iter().zip(&grid) {
                    let angle = -std::f64::consts::TAU
                        * (0..3).map(|a| point[a] * key[a] as f64).sum::<f64>();
                    value +=
                        f[(i, j)] * (crate::periodic::complex::unit_phase(angle) / cells as f64);
                }
                if !value.re.is_finite() || !value.im.is_finite() || value.im.abs() > 1.0e-10 {
                    return Err(GxtbError::InvalidInput("SCF Fock inverse Fourier transform is not finite and real within grid fidelity".into()));
                }
                blocks[cell][(i, j)] = value.re;
                blocks[partner][(j, i)] = value.re;
            }
        }
    }
    for point in ground.kpoints() {
        let k = std::array::from_fn(|a| (0..3).map(|b| point[b] * ground.reciprocal()[b][a]).sum());
        let original = bloch_matrix(ground.fock_blocks(), ground.translations(), k)?;
        let reconstructed = bloch_matrix(&blocks, ground.translations(), k)?;
        for i in 0..n {
            for j in 0..n {
                let difference = (original[(i, j)] - reconstructed[(i, j)]).norm();
                if !(difference <= 1.0e-10) {
                    return Err(GxtbError::InvalidInput(format!(
                        "SCF Fock reconstruction changes its grid pencil by {difference:.3e} Eh"
                    )));
                }
            }
        }
    }
    Ok(blocks)
}

/// `Σ_T [Π_{a ∈ axes} (i T_a)] e^{ik·T} M(T)` — the `|axes|`-th `k` derivative
/// of the [`bloch_matrix`] fold (`CONV-BLOCH`), exactly.
///
/// `axes = []` reproduces [`bloch_matrix`]; `[α]` gives `∂_{k_α}M`; `[α, β]`
/// gives `∂²M/∂k_α∂k_β = Σ_T (−T_αT_β) e^{ik·T} M(T)`.
pub fn bloch_derivative(
    blocks: &[Matrix],
    translations: &[[f64; 3]],
    k_cartesian: [f64; 3],
    axes: &[usize],
) -> Result<Mat<c64>> {
    if blocks.len() != translations.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "Bloch k-derivative fold".to_string(),
            expected: format!("{} translations", blocks.len()),
            actual: format!("{} translations", translations.len()),
        });
    }
    for &axis in axes {
        if axis >= 3 {
            return Err(GxtbError::InvalidInput(format!(
                "Bloch k-derivative: Cartesian axis {axis} is not one of 0, 1, 2"
            )));
        }
    }
    let n = blocks.first().map(Matrix::nrows).unwrap_or(0);
    // i^{|axes|}: the derivative brings down one factor `i T_a` per axis.
    let unit = match axes.len() % 4 {
        0 => c64::new(1.0, 0.0),
        1 => c64::new(0.0, 1.0),
        2 => c64::new(-1.0, 0.0),
        _ => c64::new(0.0, -1.0),
    };
    let mut folded = Mat::<c64>::zeros(n, n);
    for (block, translation) in blocks.iter().zip(translations.iter()) {
        let mut weight = 1.0f64;
        for &axis in axes {
            weight *= translation[axis];
        }
        if weight == 0.0 {
            continue;
        }
        let angle = dot(k_cartesian, *translation);
        let phase = unit * crate::periodic::complex::unit_phase(angle) * weight;
        for row in 0..n {
            for col in 0..n {
                let value = block[(row, col)];
                if value != 0.0 {
                    folded[(row, col)] += phase * c64::new(value, 0.0);
                }
            }
        }
    }
    Ok(folded)
}

/// Differentiate a Hermitian real-space family by pairing opposite images.
/// Validate the real-space adjoint relation before cancellation. Unlike an
/// output-relative check, this remains meaningful at a symmetry-zero
/// derivative. The general `bloch_derivative` also serves non-Hermitian
/// connection operators and retains its original behavior.
pub fn hermitian_bloch_derivative(
    blocks: &[Matrix],
    translations: &[[f64; 3]],
    k: [f64; 3],
    axes: &[usize],
) -> Result<Mat<c64>> {
    adjoint_image_bloch_derivative(blocks, translations, k, axes, false)
}

/// Fold the Hermitian operator `i A(T)` when its real image coefficients
/// obey `A(-T) = -A(T)^T`. Build the independent triangle using each
/// conjugate-image pair, including the real diagonal contribution at k ≠ 0.
pub(crate) fn imaginary_bloch_derivative(
    blocks: &[Matrix],
    translations: &[[f64; 3]],
    k: [f64; 3],
    axes: &[usize],
) -> Result<Mat<c64>> {
    adjoint_image_bloch_derivative(blocks, translations, k, axes, true)
}

fn adjoint_image_bloch_derivative(
    blocks: &[Matrix],
    translations: &[[f64; 3]],
    k: [f64; 3],
    axes: &[usize],
    imaginary: bool,
) -> Result<Mat<c64>> {
    if blocks.len() != translations.len() || axes.iter().any(|&a| a >= 3) {
        return Err(GxtbError::InvalidInput(
            "Hermitian Bloch derivative has inconsistent images or axes".into(),
        ));
    }
    if k.iter()
        .chain(translations.iter().flatten())
        .any(|v| !v.is_finite())
    {
        return Err(GxtbError::InvalidInput(
            "Hermitian Bloch coordinates must be finite".into(),
        ));
    }
    let n = blocks.first().map(Matrix::nrows).unwrap_or(0);
    let mut scale = 0.0_f64;
    for block in blocks {
        if block.nrows() != n || block.ncols() != n {
            return Err(GxtbError::InvalidInput(
                "Hermitian Bloch image must be square and have a common size".into(),
            ));
        }
        for &value in block.data() {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(
                    "Hermitian Bloch images must be finite".into(),
                ));
            }
            scale = scale.max(value.abs());
        }
    }
    let unit = match axes.len() % 4 {
        0 => c64::new(1.0, 0.0),
        1 => c64::new(0.0, 1.0),
        2 => c64::new(-1.0, 0.0),
        _ => c64::new(0.0, -1.0),
    };
    let mut used = vec![false; blocks.len()];
    // Lattice translations generated from opposite integer keys are exact
    // floating-point negatives. Index those pairs once; retain a roundoff
    // fallback for externally supplied coordinates. No matrix term changes.
    let key = |t: [f64; 3]| t.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
    let mut image_index = std::collections::HashMap::with_capacity(translations.len());
    for (i, &translation) in translations.iter().enumerate() {
        image_index.entry(key(translation)).or_insert(i);
    }
    let mut out = Mat::<c64>::zeros(n, n);
    let coefficient = |value| {
        if imaginary {
            c64::new(0.0, value)
        } else {
            c64::new(value, 0.0)
        }
    };
    for index in 0..blocks.len() {
        if used[index] {
            continue;
        }
        let t = translations[index];
        let partner = image_index
            .get(&key(t.map(|v| -v)))
            .copied()
            .or_else(|| {
                translations.iter().position(|r| {
                    (0..3).all(|a| {
                        (t[a] + r[a]).abs()
                            <= 8.0 * f64::EPSILON * t[a].abs().max(r[a].abs()).max(1.0)
                    })
                })
            })
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "Hermitian Bloch family is missing an opposite image".into(),
                )
            })?;
        let block = &blocks[index];
        let other = &blocks[partner];
        for i in 0..n {
            for j in 0..n {
                let partner = other[(j, i)];
                let paired = if imaginary { -partner } else { partner };
                if (block[(i, j)] - paired).abs() > 64.0 * f64::EPSILON * scale {
                    return Err(GxtbError::InvalidInput(
                        "Hermitian Bloch images violate the real-space adjoint relation".into(),
                    ));
                }
            }
        }
        used[index] = true;
        used[partner] = true;
        let weight: f64 = axes.iter().map(|&a| t[a]).product();
        if weight == 0.0 {
            continue;
        }
        let phase = unit * crate::periodic::complex::unit_phase(dot(k, t)) * weight;
        for i in 0..n {
            for j in i..n {
                let value = if index == partner {
                    if imaginary && i == j {
                        c64::new(0.0, 0.0)
                    } else {
                        coefficient(block[(i, j)]) * phase
                    }
                } else if i == j {
                    let diagonal_phase = if imaginary { -phase.im } else { phase.re };
                    c64::new(2.0 * diagonal_phase * block[(i, i)], 0.0)
                } else if imaginary {
                    phase * coefficient(block[(i, j)]) + (phase * coefficient(block[(j, i)])).conj()
                } else {
                    phase * block[(i, j)] + phase.conj() * block[(j, i)]
                };
                out[(i, j)] += value;
            }
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            out[(j, i)] = out[(i, j)].conj();
        }
    }
    Ok(out)
}

/// The real home-row blocks of the position operator, `CONV-POS`:
/// `X^α(T)_μν = ½ (τ_μ + τ_ν − T)_α S(T)_μν` (symmetric-site / Mulliken form,
/// the operator the production field coupling uses — see the module docs).
///
/// `ao_position[μ]` is the HOME-CELL Cartesian position of the atom carrying
/// primitive AO `μ`; shifting one by a lattice vector is a legal change of
/// representative and must leave every observable alone
/// ([`super::field`]'s representative-independence gate).
pub fn position_operator_blocks(
    overlap_blocks: &[Matrix],
    translations: &[[f64; 3]],
    ao_position: &[[f64; 3]],
    axis: usize,
) -> Result<Vec<Matrix>> {
    if axis >= 3 {
        return Err(GxtbError::InvalidInput(format!(
            "position operator: Cartesian axis {axis} is not one of 0, 1, 2"
        )));
    }
    if overlap_blocks.len() != translations.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "position operator blocks".to_string(),
            expected: format!("{} translations", overlap_blocks.len()),
            actual: format!("{} translations", translations.len()),
        });
    }
    let n = overlap_blocks.first().map(Matrix::nrows).unwrap_or(0);
    if ao_position.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "position operator: AO centres".to_string(),
            expected: format!("{n} AO positions"),
            actual: format!("{} AO positions", ao_position.len()),
        });
    }
    let mut out = Vec::with_capacity(overlap_blocks.len());
    for (block, translation) in overlap_blocks.iter().zip(translations.iter()) {
        let mut x = Matrix::zeros(n, n);
        for row in 0..n {
            for col in 0..n {
                let centre = 0.5 * (ao_position[row][axis] + ao_position[col][axis])
                    - 0.5 * translation[axis];
                x[(row, col)] = centre * block[(row, col)];
            }
        }
        out.push(x);
    }
    Ok(out)
}

/// `Aᴴ B C`-style MO projection `Cᴴ A C`.
pub fn mo_project(coefficients: &Mat<c64>, ao: &Mat<c64>) -> Result<Mat<c64>> {
    let nao = coefficients.nrows();
    if ao.nrows() != nao || ao.ncols() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "MO projection".to_string(),
            expected: format!("{nao}x{nao}"),
            actual: format!("{}x{}", ao.nrows(), ao.ncols()),
        });
    }
    let bands = coefficients.ncols();
    // (Cᴴ A) then (· C): two ordinary products, written out because faer's
    // adjoint view would otherwise allocate a second copy per call and this
    // sits inside the k loop.
    let mut left = Mat::<c64>::zeros(bands, nao);
    for m in 0..bands {
        for nu in 0..nao {
            let mut acc = c64::new(0.0, 0.0);
            for mu in 0..nao {
                acc += coefficients[(mu, m)].conj() * ao[(mu, nu)];
            }
            left[(m, nu)] = acc;
        }
    }
    let mut out = Mat::<c64>::zeros(bands, bands);
    for m in 0..bands {
        for n in 0..bands {
            let mut acc = c64::new(0.0, 0.0);
            for nu in 0..nao {
                acc += left[(m, nu)] * coefficients[(nu, n)];
            }
            out[(m, n)] = acc;
        }
    }
    Ok(out)
}

/// Project a Hermitian AO derivative by constructing its independent
/// triangle. Validate the input before applying the congruence.
pub fn hermitian_mo_derivative(coefficients: &Mat<c64>, ao: &Mat<c64>) -> Result<Mat<c64>> {
    let adjoint = Mat::from_fn(coefficients.ncols(), coefficients.nrows(), |i, j| {
        coefficients[(j, i)].conj()
    });
    super::kernel_q::hermitian_band_density(&adjoint, ao, 1.0)
}

/// Largest `|A − Aᴴ|` entry.
pub fn hermiticity_defect(matrix: &Mat<c64>) -> f64 {
    let n = matrix.nrows().min(matrix.ncols());
    let mut worst = 0.0f64;
    for row in 0..n {
        for col in 0..n {
            let d = matrix[(row, col)] - matrix[(col, row)].conj();
            let size = (d.re * d.re + d.im * d.im).sqrt();
            if size > worst {
                worst = size;
            }
        }
    }
    worst
}

/// The `d/dk` state at one `k`: eigenpairs plus the first `k` derivatives of
/// the Bloch matrices, in both AO and MO form.
pub struct KDerivative {
    /// Fractional `k` (primitive reciprocal units).
    pub k_fractional: [f64; 3],
    /// Cartesian `k`.
    pub k_cartesian: [f64; 3],
    /// Band energies (ascending).
    pub energies: Vec<f64>,
    /// `C(k)`, AO × band.
    pub coefficients: Mat<c64>,
    /// `∂_{k_α} H(k)` (AO).
    pub fock_first: [Mat<c64>; 3],
    /// `∂_{k_α} S(k)` (AO).
    pub overlap_first: [Mat<c64>; 3],
    /// `A^α = Cᴴ H_α C`.
    pub fock_first_mo: [Mat<c64>; 3],
    /// `B^α = Cᴴ S_α C`.
    pub overlap_first_mo: [Mat<c64>; 3],
}

impl KDerivative {
    /// Build at an arbitrary fractional `k`, over the MINIMUM-IMAGE family
    /// (see [`BlochImages`] for why that is not optional).
    pub fn at(images: &BlochImages, k_fractional: [f64; 3]) -> Result<Self> {
        let eigen = images.solve_at(k_fractional)?;
        let k_cartesian = images.cartesian_k(k_fractional);
        let mut fock_first = Vec::with_capacity(3);
        let mut overlap_first = Vec::with_capacity(3);
        for axis in 0..3 {
            fock_first.push(images.fock_derivative(k_cartesian, &[axis])?);
            overlap_first.push(hermitian_bloch_derivative(
                &images.overlap,
                &images.translations,
                k_cartesian,
                &[axis],
            )?);
        }
        let mut fock_first_mo = Vec::with_capacity(3);
        let mut overlap_first_mo = Vec::with_capacity(3);
        for axis in 0..3 {
            fock_first_mo.push(hermitian_mo_derivative(&eigen.vectors, &fock_first[axis])?);
            overlap_first_mo.push(hermitian_mo_derivative(
                &eigen.vectors,
                &overlap_first[axis],
            )?);
        }
        // `Vec<_> -> [_; 3]` without an `expect`: the library path takes no
        // panics, so a length that is not three is a typed error even though
        // the loops above cannot produce one.
        let unpack = |v: Vec<Mat<c64>>, what: &str| -> Result<[Mat<c64>; 3]> {
            let length = v.len();
            <[Mat<c64>; 3]>::try_from(v).map_err(|_| GxtbError::DimensionMismatch {
                context: format!("d/dk: {what} per Cartesian axis"),
                expected: "3".to_string(),
                actual: length.to_string(),
            })
        };
        Ok(Self {
            k_fractional,
            k_cartesian,
            energies: eigen.values,
            coefficients: eigen.vectors,
            fock_first: unpack(fock_first, "AO Fock k-derivatives")?,
            overlap_first: unpack(overlap_first, "AO overlap k-derivatives")?,
            fock_first_mo: unpack(fock_first_mo, "MO Fock k-derivatives")?,
            overlap_first_mo: unpack(overlap_first_mo, "MO overlap k-derivatives")?,
        })
    }

    /// Bands at this `k`.
    pub fn bands(&self) -> usize {
        self.energies.len()
    }

    /// `∂ε_n/∂k_α = [Cᴴ(H_α − ε_n S_α)C]_nn` — EXACT (design §6 gate (v)).
    ///
    /// The imaginary part is identically zero for a Hermitian pencil; it is
    /// returned as the second element so a caller can assert it rather than
    /// discard it silently.
    pub fn band_energy_gradient(&self, band: usize, axis: usize) -> Result<(f64, f64)> {
        self.check(band, axis)?;
        let value = self.fock_first_mo[axis][(band, band)]
            - self.overlap_first_mo[axis][(band, band)] * self.energies[band];
        Ok((value.re, value.im))
    }

    /// `∂²ε_n/∂k_α∂k_β`, closed form:
    ///
    /// ```text
    ///   ε^{(αβ)}_n = [Cᴴ(H_{αβ} − ε_n S_{αβ})C]_nn − ε^{(α)}_n B^β_nn
    ///                + 2 Re Σ_m (A^β − ε_n B^β)_nm U^{k_α}_mn
    /// ```
    ///
    /// with `U^{k_α}` the EIGENVECTOR-gauge rotation (its `m = n` term
    /// contributes `−ε^{(β)}_n B^α_nn`, which is what makes the expression
    /// symmetric in `α ↔ β` — asserted by the gate).
    pub fn band_energy_hessian(
        &self,
        images: &BlochImages,
        band: usize,
        alpha: usize,
        beta: usize,
    ) -> Result<f64> {
        self.check(band, alpha)?;
        self.check(band, beta)?;
        let fock_second = images.fock_derivative(self.k_cartesian, &[alpha, beta])?;
        let overlap_second = bloch_derivative(
            &images.overlap,
            &images.translations,
            self.k_cartesian,
            &[alpha, beta],
        )?;
        let energy = self.energies[band];
        let a2 = mo_project(&self.coefficients, &fock_second)?;
        let b2 = mo_project(&self.coefficients, &overlap_second)?;
        let rotation = self.eigenvector_rotation(alpha, EIGENVECTOR_GAUGE_FLOOR)?;
        let mut total = (a2[(band, band)] - b2[(band, band)] * energy).re;
        total -= self.band_energy_gradient(band, alpha)?.0
            * self.overlap_first_mo[beta][(band, band)].re;
        for m in 0..self.bands() {
            let coupling = self.fock_first_mo[beta][(band, m)]
                - self.overlap_first_mo[beta][(band, m)] * energy;
            total += 2.0 * (coupling * rotation[(m, band)]).re;
        }
        Ok(total)
    }

    /// The TRUE eigenvector rotation `∂_{k_α}C = C U` (module docs): closed
    /// form off the diagonal, `U_nn = −½ B^α_nn` on it. Refuses when any band
    /// pair is closer than `floor` — inside a degenerate block the individual
    /// eigenvectors are not differentiable and a floored denominator would
    /// return a plausible wrong matrix.
    pub fn eigenvector_rotation(&self, axis: usize, floor: f64) -> Result<Mat<c64>> {
        if axis >= 3 {
            return Err(GxtbError::InvalidInput(format!(
                "d/dk rotation: Cartesian axis {axis} is not one of 0, 1, 2"
            )));
        }
        let bands = self.bands();
        let mut out = Mat::<c64>::zeros(bands, bands);
        for n in 0..bands {
            for m in 0..bands {
                if m == n {
                    out[(m, n)] = -self.overlap_first_mo[axis][(n, n)] * 0.5;
                    continue;
                }
                let gap = self.energies[n] - self.energies[m];
                if !(gap.abs() >= floor) {
                    return Err(GxtbError::InvalidInput(format!(
                        "d/dk eigenvector gauge at k = {:?}: bands {m} and {n} are separated by \
                         {:.3e} Eh, below the {floor:.1e} Eh floor. Inside a degenerate block \
                         the individual eigenvectors are not differentiable (only the projector \
                         is), so this gauge is refused rather than floored — use \
                         `response_rotation`, which never divides by an intra-manifold gap",
                        self.k_fractional,
                        gap.abs()
                    )));
                }
                let numerator = self.fock_first_mo[axis][(m, n)]
                    - self.overlap_first_mo[axis][(m, n)] * self.energies[n];
                out[(m, n)] = numerator / c64::new(gap, 0.0);
            }
        }
        Ok(out)
    }

    /// The PARALLEL-TRANSPORT rotation the field response uses (design §6):
    /// closed form across the occupied–virtual gap, `−½ B^α` inside each
    /// manifold. `occupied` is the number of occupied bands.
    ///
    /// Well defined at every `k` — the only denominators are occupied–virtual
    /// gaps, which the design §2.2 degeneracy screen already certifies.
    pub fn response_rotation(&self, axis: usize, occupied: usize) -> Result<Mat<c64>> {
        if axis >= 3 {
            return Err(GxtbError::InvalidInput(format!(
                "d/dk rotation: Cartesian axis {axis} is not one of 0, 1, 2"
            )));
        }
        let bands = self.bands();
        if occupied > bands {
            return Err(GxtbError::InvalidInput(format!(
                "d/dk rotation: {occupied} occupied bands against {bands} bands"
            )));
        }
        let mut out = Mat::<c64>::zeros(bands, bands);
        for n in 0..bands {
            for m in 0..bands {
                let same_manifold = (m < occupied) == (n < occupied);
                if same_manifold {
                    out[(m, n)] = -self.overlap_first_mo[axis][(m, n)] * 0.5;
                    continue;
                }
                let gap = self.energies[n] - self.energies[m];
                if gap == 0.0 {
                    return Err(GxtbError::InvalidInput(format!(
                        "d/dk response gauge at k = {:?}: occupied band {n} and virtual band \
                         {m} are exactly degenerate; the state is metallic here and the \
                         first-order response is not defined",
                        self.k_fractional
                    )));
                }
                let numerator = self.fock_first_mo[axis][(m, n)]
                    - self.overlap_first_mo[axis][(m, n)] * self.energies[n];
                out[(m, n)] = numerator / c64::new(gap, 0.0);
            }
        }
        Ok(out)
    }

    fn check(&self, band: usize, axis: usize) -> Result<()> {
        if axis >= 3 {
            return Err(GxtbError::InvalidInput(format!(
                "d/dk: Cartesian axis {axis} is not one of 0, 1, 2"
            )));
        }
        if band >= self.bands() {
            return Err(GxtbError::InvalidInput(format!(
                "d/dk: band {band} out of range ({} bands)",
                self.bands()
            )));
        }
        Ok(())
    }
}

/// `X_α(k) = Σ_T e^{ik·T} X_α(T)` from [`position_operator_blocks`], over the
/// MINIMUM-IMAGE family (the `−T` term makes the labelling load-bearing).
pub fn position_operator(
    images: &BlochImages,
    ao_position: &[[f64; 3]],
    axis: usize,
    k_cartesian: [f64; 3],
) -> Result<Mat<c64>> {
    let blocks =
        position_operator_blocks(&images.overlap, &images.translations, ao_position, axis)?;
    bloch_matrix(&blocks, &images.translations, k_cartesian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    #[test]
    fn imaginary_bloch_fold_constructs_exact_hermitian_pairs_at_finite_momentum() -> Result<()> {
        let home = Matrix::from_vec(2, 2, vec![0.0, 1.7e-5, -1.7e-5, 0.0])?;
        let positive = Matrix::from_vec(2, 2, vec![0.8e-5, 1.1e-5, -1.3e-5, -0.6e-5])?;
        let negative = positive.transpose().scaled(-1.0);
        let mut blocks = [home, positive, negative];
        let images = [[0.0; 3], [2.3, -0.1, 0.4], [-2.3, 0.1, -0.4]];
        let k = [0.31, 0.19, 0.23];
        for axes in [&[][..], &[0], &[2], &[0, 2][..]] {
            let paired = imaginary_bloch_derivative(&blocks, &images, k, axes)?;
            let direct = bloch_derivative(&blocks, &images, k, axes)?;
            assert_eq!(0.0, hermiticity_defect(&paired));
            assert!(paired[(0, 0)].re.abs() > 1e-7);
            for i in 0..2 {
                for j in 0..2 {
                    assert!((paired[(i, j)] - c64::new(0.0, 1.0) * direct[(i, j)]).norm() < 1e-19);
                }
            }
        }
        blocks[2][(1, 0)] += 1e-7;
        assert!(
            imaginary_bloch_derivative(&blocks, &images, k, &[])
                .unwrap_err()
                .to_string()
                .contains("adjoint relation")
        );
        Ok(())
    }

    /// The BvK replication every gate here runs on. THREE cells along `x`:
    /// with two, the `±a` shell is exactly half a period, the minimum-image
    /// split symmetrizes it, and `∂_kS` is identically zero — a vacuous probe
    /// (see [`BlochImages`]). Three is the smallest that carries a derivative.
    const REPLICATION: [usize; 3] = [3, 1, 1];

    /// A GENERIC k — never a zone centre or boundary, where bands are
    /// degenerate by symmetry and the eigenvector gauge does not exist (the
    /// "generic-point probe" rule). Only the `x` component does anything on a
    /// `[3,1,1]` torus; the others are carried to keep the probe honest if the
    /// fixture is ever widened.
    const GENERIC_K: [f64; 3] = [0.137, 0.211, 0.331];

    fn calculator() -> crate::calculator::GxtbCalculator {
        crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        )
    }

    /// NaCl rocksalt, fcc primitive cell, with the anion DISPLACED off the
    /// symmetry site.
    ///
    /// The displacement is not decoration. On the undistorted rocksalt the
    /// chlorine `p` bands are degenerate by symmetry at every `k` of a
    /// `[3,1,1]` torus (measured `8.3e-16 Eh` apart), and the EIGENVECTOR
    /// gauge — the true `∂C/∂k` the second-derivative gate differentiates —
    /// does not exist inside a degenerate block: only the projector is
    /// differentiable there. The distortion lifts it, which is what makes this
    /// a generic-point probe in the band index as well as in `k`.
    pub(super) fn nacl() -> Molecule {
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.13, h - 0.07, h + 0.05],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
    }

    struct Fixture {
        ground: BlochGroundState,
        images: BlochImages,
        ao_position: Vec<[f64; 3]>,
    }

    fn nacl_state(replication: [usize; 3]) -> Fixture {
        let calc = calculator();
        let supercell =
            crate::phonon::supercell::build_supercell(&nacl(), replication).expect("supercell");
        let state = calc
            .generate_scf_state(&supercell.molecule, GeneratedScfOptions::default())
            .expect("supercell SCF");
        let ground =
            BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)
                .expect("Bloch ground state");
        let ao_position = crate::dfpt::field::primitive_ao_positions(
            &state,
            &supercell.molecule,
            ground.nao_primitive,
        )
        .expect("AO centres");
        let images = BlochImages::of(&ground, &ao_position).expect("minimum-image family");
        Fixture {
            ground,
            images,
            ao_position,
        }
    }

    /// GATE (design §6 (v), first half): `∂ε_n/∂k_α` from the closed form
    /// against a central difference of the SAME interpolant, along a CARTESIAN
    /// axis.
    #[test]
    fn band_energy_gradient_matches_a_central_difference() {
        let fixture = nacl_state(REPLICATION);
        let images = &fixture.images;
        let state = KDerivative::at(images, GENERIC_K).expect("k derivative");
        // Richardson-arbitrated central difference (design §1.6(d)): the band
        // dispersion here reaches |∂ε/∂k| ≈ 7 Eh·bohr, so a plain O(h²)
        // difference at any usable step leaves ~1e-7 of truncation — larger
        // than the identity being tested. `(4 D_{h/2} − D_h)/3` is O(h⁴) and
        // still far above the 1e-11 round-off floor at these steps.
        let step = 1.0e-4_f64; // bohr⁻¹, Cartesian
        let mut worst = 0.0f64;
        let mut spread = 0.0f64;
        for axis in 0..3 {
            let mut delta = [0.0f64; 3];
            delta[axis] = step;
            let fractional = images.fractional_step(delta);
            let energies = |scale: f64, sign: f64| -> Vec<f64> {
                let mut k = GENERIC_K;
                for i in 0..3 {
                    k[i] += sign * scale * fractional[i];
                }
                images.solve_at(k).expect("shifted k").values
            };
            let plus = energies(1.0, 1.0);
            let minus = energies(1.0, -1.0);
            let plus_half = energies(0.5, 1.0);
            let minus_half = energies(0.5, -1.0);
            for band in 0..state.bands() {
                let (analytic, imaginary) =
                    state.band_energy_gradient(band, axis).expect("gradient");
                assert!(
                    imaginary.abs() < 1.0e-12,
                    "the band gradient must be real, got {imaginary:e} on band {band}"
                );
                let coarse = (plus[band] - minus[band]) / (2.0 * step);
                let fine = (plus_half[band] - minus_half[band]) / step;
                let numeric = (4.0 * fine - coarse) / 3.0;
                worst = worst.max((analytic - numeric).abs());
                spread = spread.max(analytic.abs());
            }
        }
        eprintln!(
            "d/dk gate: worst |dE/dk analytic - FD| = {worst:.3e} (largest |dE/dk| = {spread:.3e})"
        );
        assert!(spread > 1.0e-3, "the bands are flat — vacuous probe");
        assert!(
            worst <= 1.0e-8,
            "the band gradient does not match its central difference: {worst:.3e}"
        );
    }

    /// GATE (design §6 (v), second half): the band-energy Hessian against a
    /// Richardson-extrapolated central difference of the ANALYTIC first
    /// derivative, plus the `α ↔ β` symmetry the closed form must have.
    ///
    /// # Why this is a STEP SWEEP and not a single step
    ///
    /// At a single step of `3e-4 bohr⁻¹` this gate read `3.5e-6` against a
    /// `1e-7` tolerance, and the two obvious suspects were both wrong. It was
    /// not a missing term in the analytic second derivative — the formula was
    /// re-derived term by term (`ε^{(αβ)} = [Cᴴ(H_{αβ} − εS_{αβ})C]_nn −
    /// ε^{(α)}B^β_nn + 2Re Σ_m (A^β − εB^β)_nm U^{k_α}_mn`, the `m = n` term
    /// supplying `−ε^{(β)}B^α_nn`) — and it was not band tracking across a
    /// near degeneracy: the worst entry was band 12, the TOP band, `2.05 Eh`
    /// from its nearest neighbour, while the genuinely close pairs (`2e-5`
    /// and `4e-5 Eh`) were fine. What distinguished the hypotheses was the
    /// step dependence: the deviation went `5.68e-5 → 3.55e-6 → 2.15e-7 →
    /// 1.52e-8` for `h = 6e-4 → 3e-4 → 1.5e-4 → 7.5e-5`, ratios `16.0 / 16.5
    /// / 14.1` — exactly the `h⁴` of the REFERENCE's own truncation — and the
    /// Richardson values converged monotonically onto the analytic
    /// `4.023872840e3`. A derivation error is step-independent; a
    /// band-tracking error sits on the small-gap pairs. Neither was present.
    /// The top band's sixth `k` derivative on this 3-cell interpolant is
    /// simply enormous (`~T⁶ ε` with `|T| = 7.5 bohr` and `ε = 4.6 Eh`), and a
    /// fixed step cannot know that.
    ///
    /// So the gate now (a) measures the deviation at three steps and ASSERTS
    /// the `h⁴` ratio (window `[8, 32]`, the Richardson attribution the
    /// project's checklist asks for — a formula error would give a ratio of
    /// `1`, an `O(h²)` reference `4`, round-off `< 1`), and (b) applies the
    /// the design notes tolerance at the finest step, where the reference has converged.
    /// The tolerance itself is unchanged.
    #[test]
    fn band_energy_hessian_matches_a_central_difference() {
        let fixture = nacl_state(REPLICATION);
        let images = &fixture.images;
        let state = KDerivative::at(images, GENERIC_K).expect("k derivative");
        let bands = state.bands();

        // The `α ↔ β` symmetry, once (step-independent).
        let mut asymmetry = 0.0f64;
        let mut spread = 0.0f64;
        for alpha in 0..3 {
            for beta in 0..3 {
                for band in 0..bands {
                    let analytic = state
                        .band_energy_hessian(images, band, alpha, beta)
                        .expect("hessian");
                    spread = spread.max(analytic.abs());
                    if alpha != beta {
                        let swapped = state
                            .band_energy_hessian(images, band, beta, alpha)
                            .expect("swapped");
                        asymmetry = asymmetry.max((analytic - swapped).abs());
                    }
                }
            }
        }

        // The step sweep: worst deviation over every band and axis pair, at
        // each step. The four shifted states per axis are shared across the
        // second axis (only `β` moves `k`).
        const STEPS: [f64; 3] = [3.0e-4, 1.5e-4, 7.5e-5];
        let mut worst_at_step = [0.0f64; 3];
        for (index, &step) in STEPS.iter().enumerate() {
            let mut worst = 0.0f64;
            for beta in 0..3 {
                let mut delta = [0.0f64; 3];
                delta[beta] = step;
                let fractional = images.fractional_step(delta);
                let shifted = |scale: f64, sign: f64| -> KDerivative {
                    let mut k = GENERIC_K;
                    for i in 0..3 {
                        k[i] += sign * scale * fractional[i];
                    }
                    KDerivative::at(images, k).expect("shifted k")
                };
                let plus = shifted(1.0, 1.0);
                let minus = shifted(1.0, -1.0);
                let plus_half = shifted(0.5, 1.0);
                let minus_half = shifted(0.5, -1.0);
                for alpha in 0..3 {
                    for band in 0..bands {
                        let analytic = state
                            .band_energy_hessian(images, band, alpha, beta)
                            .expect("hessian");
                        let gradient = |derivative: &KDerivative| {
                            derivative
                                .band_energy_gradient(band, alpha)
                                .expect("gradient")
                                .0
                        };
                        let coarse = (gradient(&plus) - gradient(&minus)) / (2.0 * step);
                        let fine = (gradient(&plus_half) - gradient(&minus_half)) / step;
                        let numeric = (4.0 * fine - coarse) / 3.0;
                        worst = worst.max((analytic - numeric).abs());
                    }
                }
            }
            worst_at_step[index] = worst;
        }
        let ratio_a = worst_at_step[0] / worst_at_step[1];
        let ratio_b = worst_at_step[1] / worst_at_step[2];
        eprintln!(
            "d/dk gate: worst |d2E/dk2 analytic - Richardson FD| = {:.3e} / {:.3e} / {:.3e} at \
             h = {:.1e} / {:.1e} / {:.1e} (ratios {ratio_a:.2}, {ratio_b:.2}; h^4 = 16); largest \
             |d2E/dk2| = {spread:.3e}, alpha/beta asymmetry {asymmetry:.3e}",
            worst_at_step[0], worst_at_step[1], worst_at_step[2], STEPS[0], STEPS[1], STEPS[2]
        );
        assert!(
            spread > 1.0e-2,
            "the band curvature vanished — vacuous probe"
        );
        assert!(
            asymmetry <= 1.0e-9,
            "the band Hessian is not symmetric under a swap of axes: {asymmetry:.3e}"
        );
        // Richardson attribution: the residual belongs to the reference.
        for (label, ratio) in [("3e-4 -> 1.5e-4", ratio_a), ("1.5e-4 -> 7.5e-5", ratio_b)] {
            assert!(
                (8.0..=32.0).contains(&ratio),
                "the deviation from the Richardson reference does not scale as h^4 on halving \
                 the step ({label}: ratio {ratio:.2}, expected ~16). A ratio near 1 would be a \
                 formula error, near 4 an O(h^2) reference, below 1 round-off"
            );
        }
        assert!(
            worst_at_step[2] <= 1.0e-7,
            "the band Hessian does not match its converged central difference: {:.3e}",
            worst_at_step[2]
        );
    }

    /// GATE (design §6, `CONV-POS`): the EXACT identity `∂_kS = i(Xᴴ − X)`,
    /// which the Peierls approximation `X = S·diag(R)` violates — and the
    /// violation is MEASURED here rather than asserted in prose.
    #[test]
    fn position_operator_satisfies_the_overlap_derivative_identity() {
        let fixture = nacl_state(REPLICATION);
        let (ground, images) = (&fixture.ground, &fixture.images);
        let ao_position = fixture.ao_position.clone();
        let nao = ground.nao_primitive;

        let k = images.cartesian_k(GENERIC_K);
        let derivative = KDerivative::at(images, GENERIC_K).expect("k derivative");
        let mut worst = 0.0f64;
        let mut spread = 0.0f64;
        let mut peierls_defect = 0.0f64;
        for axis in 0..3 {
            let x = position_operator(images, &ao_position, axis, k).expect("X(k)");
            // Peierls: X = S diag(R) — the ket SITE only, no ket-CELL term.
            let mut peierls_blocks = Vec::with_capacity(images.translations.len());
            for block in images.overlap.iter() {
                let mut m = Matrix::zeros(nao, nao);
                for row in 0..nao {
                    for col in 0..nao {
                        m[(row, col)] = ao_position[col][axis] * block[(row, col)];
                    }
                }
                peierls_blocks.push(m);
            }
            let peierls =
                bloch_matrix(&peierls_blocks, &images.translations, k).expect("Peierls X");
            for row in 0..nao {
                for col in 0..nao {
                    let identity = (x[(col, row)].conj() - x[(row, col)]) * c64::new(0.0, 1.0);
                    let reference = derivative.overlap_first[axis][(row, col)];
                    let d = identity - reference;
                    worst = worst.max((d.re * d.re + d.im * d.im).sqrt());
                    spread = spread.max((reference.re.powi(2) + reference.im.powi(2)).sqrt());
                    let wrong = (peierls[(col, row)].conj() - peierls[(row, col)])
                        * c64::new(0.0, 1.0)
                        - reference;
                    peierls_defect =
                        peierls_defect.max((wrong.re * wrong.re + wrong.im * wrong.im).sqrt());
                }
            }
        }
        eprintln!(
            "CONV-POS gate: worst |dS/dk - i(X^H - X)| = {worst:.3e} (largest |dS/dk| = \
             {spread:.3e}); the Peierls form S diag(R) misses by {peierls_defect:.3e}"
        );
        assert!(
            spread > 1.0e-3,
            "the overlap k-derivative vanished — vacuous probe"
        );
        assert!(
            worst <= 1.0e-10,
            "the CONV-POS identity fails for the position operator: {worst:.3e}"
        );
        assert!(
            peierls_defect > 1.0e-3,
            "the Peierls form passed the identity — the probe cannot tell the two apart"
        );
    }

    /// GATE (design §6): `Ω = CᴴXC + iU^k` is HERMITIAN, and the two MIXED
    /// combinations — `Xᴴ` with `+i` (a dropped ket-cell phase) and `X` with
    /// `−i` (a flipped covariant sign) — are not.
    ///
    /// The mirror `Xᴴ` with `−i` is Hermitian as well and is deliberately NOT
    /// claimed here (the module docs give the table); it is excluded by the
    /// representative-independence gate in `super::field`. Overclaiming this
    /// assert is exactly what the first draft did, and the test caught it.
    #[test]
    fn the_field_operator_is_hermitian_only_in_the_ket_cell_convention() {
        let fixture = nacl_state(REPLICATION);
        let (ground, images) = (&fixture.ground, &fixture.images);
        let ao_position = fixture.ao_position.clone();
        let _nao = ground.nao_primitive;
        let occupied = ground.occupied_bands().expect("occupied bands");

        let k = images.cartesian_k(GENERIC_K);
        let derivative = KDerivative::at(images, GENERIC_K).expect("k derivative");
        let mut worst = 0.0f64;
        let mut wrong_worst = 0.0f64;
        let mut mirror = 0.0f64;
        for axis in 0..3 {
            let x = position_operator(images, &ao_position, axis, k).expect("X(k)");
            let x_mo = mo_project(&derivative.coefficients, &x).expect("MO projection");
            let rotation = derivative
                .response_rotation(axis, occupied)
                .expect("response rotation");
            let bands = derivative.bands();
            let build = |adjoint: bool, sign: f64| -> Mat<c64> {
                let mut omega = Mat::<c64>::zeros(bands, bands);
                for m in 0..bands {
                    for n in 0..bands {
                        let position = if adjoint {
                            x_mo[(n, m)].conj()
                        } else {
                            x_mo[(m, n)]
                        };
                        omega[(m, n)] = position + rotation[(m, n)] * c64::new(0.0, sign);
                    }
                }
                omega
            };
            worst = worst.max(hermiticity_defect(&build(false, 1.0)));
            // The two MIXED combinations, per axis. Their defect is `2|B|`
            // with `B = Cᴴ(∂_kS)C`, which VANISHES on any axis the lattice has
            // no component along — here `a₁ = [0, h, h]`, so `T_x ≡ 0` and
            // every combination is Hermitian along x. The falsifier is
            // therefore that there EXISTS an axis where BOTH mixed
            // combinations fail: minimum over the two, maximum over the axes.
            let per_axis = [(true, 1.0), (false, -1.0)]
                .into_iter()
                .map(|(adjoint, sign)| hermiticity_defect(&build(adjoint, sign)))
                .fold(f64::INFINITY, f64::min);
            wrong_worst = wrong_worst.max(per_axis);
            // The MIRROR (Xᴴ, −i) is Hermitian too — asserted, so the claim in
            // the module docs stays honest if anyone re-derives it.
            mirror = mirror.max(hermiticity_defect(&build(true, -1.0)));
        }
        eprintln!(
            "field-operator gate: |Omega - Omega^H| = {worst:.3e}; on the best-separated axis the \
             smaller defect of the two MIXED combinations is {wrong_worst:.3e}; the mirror \
             (adjoint, minus-i) is Hermitian to {mirror:.3e} (excluded by the representative \
             gate, not by this one)"
        );
        assert!(
            worst <= 1.0e-10,
            "the field operator is not Hermitian: {worst:.3e}"
        );
        assert!(
            wrong_worst > 1.0e-3,
            "a MIXED sign/adjoint combination is also Hermitian here — the probe is vacuous"
        );
        assert!(
            mirror <= 1.0e-10,
            "the mirror (Xᴴ, −i) came out NON-Hermitian ({mirror:.3e}); the module docs claim it \
             is Hermitian and that the representative gate is what excludes it, so the algebra \
             would need revisiting"
        );
    }

    /// The normalization identity `U + Uᴴ = −CᴴS_αC` holds in BOTH gauges, and
    /// they agree EXACTLY on the occupied–virtual block — the one algebraic
    /// fact that makes them interchangeable in the response.
    #[test]
    fn both_rotation_gauges_satisfy_the_normalization_identity() {
        let fixture = nacl_state(REPLICATION);
        let (ground, images) = (&fixture.ground, &fixture.images);
        let occupied = ground.occupied_bands().expect("occupied");
        let derivative = KDerivative::at(images, GENERIC_K).expect("k derivative");
        let mut worst = 0.0f64;
        let mut spread = 0.0f64;
        let mut cross = 0.0f64;
        for axis in 0..3 {
            let response = derivative
                .response_rotation(axis, occupied)
                .expect("response gauge");
            let eigen = derivative
                .eigenvector_rotation(axis, EIGENVECTOR_GAUGE_FLOOR)
                .expect("eigenvector gauge");
            for m in 0..derivative.bands() {
                for n in 0..derivative.bands() {
                    let b = derivative.overlap_first_mo[axis][(m, n)];
                    for gauge in [&response, &eigen] {
                        let sum = gauge[(m, n)] + gauge[(n, m)].conj() + b;
                        worst = worst.max((sum.re * sum.re + sum.im * sum.im).sqrt());
                    }
                    spread = spread.max((b.re * b.re + b.im * b.im).sqrt());
                    if (m < occupied) != (n < occupied) {
                        let d = response[(m, n)] - eigen[(m, n)];
                        cross = cross.max((d.re * d.re + d.im * d.im).sqrt());
                    }
                }
            }
        }
        eprintln!(
            "d/dk gauge gate: worst |U + U^H + C^H S_a C| = {worst:.3e} (largest |C^H S_a C| = \
             {spread:.3e}); occupied-virtual difference between the gauges {cross:.3e}"
        );
        assert!(
            spread > 1.0e-3,
            "the MO overlap derivative vanished — vacuous probe"
        );
        assert!(
            worst <= 1.0e-10,
            "the normalization identity fails: {worst:.3e}"
        );
        assert!(
            cross <= 1.0e-12,
            "the two gauges disagree on the occupied-virtual block: {cross:.3e}"
        );
    }

    /// The minimum-image relabelling is not cosmetic: with the raw `c·a`
    /// labels the `∂_kS = i(Xᴴ − X)` identity FAILS, and by a lot. Measured so
    /// the reason [`BlochImages`] exists cannot be argued away later.
    #[test]
    fn the_raw_cell_labelling_breaks_the_position_identity() {
        let fixture = nacl_state(REPLICATION);
        let ground = &fixture.ground;
        let ao_position = fixture.ao_position.clone();
        let nao = ground.nao_primitive;
        let k = ground.cartesian_q(GENERIC_K);
        let axis = 0usize;
        let raw_derivative =
            bloch_derivative(ground.overlap_blocks(), ground.translations(), k, &[axis])
                .expect("raw overlap k-derivative");
        let raw_position = position_operator_blocks(
            ground.overlap_blocks(),
            ground.translations(),
            &ao_position,
            axis,
        )
        .expect("raw X blocks");
        let x = bloch_matrix(&raw_position, ground.translations(), k).expect("raw X(k)");
        let mut worst = 0.0f64;
        for row in 0..nao {
            for col in 0..nao {
                let identity = (x[(col, row)].conj() - x[(row, col)]) * c64::new(0.0, 1.0);
                let d = identity - raw_derivative[(row, col)];
                worst = worst.max((d.re * d.re + d.im * d.im).sqrt());
            }
        }
        eprintln!(
            "minimum-image gate: with the raw cell labels the CONV-POS identity misses by \
             {worst:.3e}"
        );
        assert!(
            worst > 1.0e-4,
            "the raw labelling passed the identity — then the relabelling would be cosmetic, \
             and this test would be measuring nothing"
        );
    }
}
