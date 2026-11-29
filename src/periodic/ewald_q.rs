// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Finite-q Ewald summation (the phonon work item 4).
//!
//! # The kernel and its phase convention (the earlier plan correction)
//!
//! For `q ≠ 0` the lattice-Fourier Coulomb kernel between two sites at
//! displacement `r = r_κ − r_κ'` is the SINGLE Poisson-split object
//!
//! ```text
//!   Γ̃_q(r) = Σ_T e^{iq·T} erfc(α|r − T|)/|r − T|                     (real)
//!          + (4π/V) Σ_G e^{−|q+G|²/4α²}/|q+G|² e^{+i(q+G)·r}        (reciprocal)
//!          − δ_{r=0} 2α/√π                                            (self)
//! ```
//!
//! with the `G` sum over ALL reciprocal vectors (G = 0 included — no
//! background term: for q ≠ 0 the kernel is absolutely well-defined without
//! one). The signs are tied together: `Σ_T e^{iq·T} f(r − T)` on the real
//! side forces `e^{+i(q+G)·r}` on the reciprocal side, or the two halves are
//! not a split of the same function and α-independence, Hermiticity and the
//! phase-twist identity all fail (the plan's the earlier plan phase-convention
//! correction records exactly that failure mode). The matrix convention is
//! `D(q) = Σ_T Φ(T) e^{iq·T}`-compatible: `Γ̃_q[κκ'] = Γ̃_q(r_κ − r_κ')`,
//! Hermitian in (κ, κ'), and Bloch-covariant — shifting a position by a
//! lattice vector multiplies a row/column by a phase, so positions must be
//! passed consistently (home-cell representatives).
//!
//! # Why q = 0 is refused
//!
//! At q = 0 the G = 0 term diverges and the physical kernel needs the uniform
//! background of [`super::ewald::EwaldSummation`] — a DIFFERENT object. The
//! q → 0 limit of THIS kernel exists only against neutral charge patterns
//! (the continuity gate) and diverges as `4π/(V|q|²)` against charged ones
//! (the divergence gate); both behaviours are asserted in the tests.
//!
//! # the periodic and strain Jet seeds genericization (design §1.3 (the periodic and strain Jet seeds), §1.4(e))
//!
//! [`EwaldQT`] carries the `(re, im)` kernel over a generic
//! [`Scalar`]; [`EwaldQ`] is the `f64` builder that owns
//! the cell and enumerates the per-pair image set, and its
//! [`pair_potential`](EwaldQ::pair_potential) is the `T = f64` instantiation of
//! [`EwaldQT::pair_potential`], bit for bit. [`EwaldQ::lift`] rebuilds the
//! kernel over seeded lattice rows `A(ε) = A⁰(1+ε)ᵀ` at the SAME α, the SAME
//! `G` triples and the SAME real cutoff (see
//! [`super::ewald`] for why fixing them is exact).
//!
//! BOTH phases of this kernel are strain-invariant: `q_cart(ε) = (1+ε)^{−T}q⁰`
//! against `T(ε) = (1+ε)T⁰` on the real side and against `r(ε) = (1+ε)r⁰` on
//! the reciprocal side, so `q·T` and `(q+G)·r` are `ε`-independent and
//! [`ReciprocalPhase::StrainInvariant`] applies to both — but only for a
//! PURE-strain seed (design §1.4(e), plan the strain-only constancy of G·r).

use super::ewald::{ReciprocalPhase, ReciprocalTermT};
use super::lattice::{
    ImageT, Lattice, det, dot, reciprocal as reciprocal_rows_of, translation_rows,
};
use super::neighbors::{lattice_translations_iter, lattice_translations_iter_bulk};
use crate::error::{GxtbError, Result};
use crate::jet::{LhsOps, Scalar};

fn tail_parameter(tolerance: f64) -> f64 {
    (-tolerance.ln()).max(1.0).sqrt()
}

/// `4π` — see [`super::ewald`] for why every `f64 ∘ f64` product of a generic
/// body is hoisted into a non-generic helper (design §1.2, the `LhsOps` rule).
#[inline(always)]
fn four_pi() -> f64 {
    4.0 * std::f64::consts::PI
}

/// `4α²`, in the operation order of the pre-the periodic and strain Jet seeds `4.0 * alpha * alpha`.
#[inline(always)]
fn four_alpha_squared(alpha: f64) -> f64 {
    4.0 * alpha * alpha
}

/// The `(re, im)` finite-q Ewald kernel over a generic [`Scalar`], at a FIXED
/// α and a FIXED `(q + G)` set. The real-space image set is NOT a field: it
/// depends on the pair's spread, so it is passed to
/// [`Self::pair_potential`] by the caller.
#[derive(Clone, Debug)]
pub struct EwaldQT<T> {
    alpha: f64,
    real_cutoff: f64,
    /// Cartesian q (bohr⁻¹), from the fractional input.
    q_cartesian: [T; 3],
    /// `q + G` with the prefactor `(4π/V)·e^{−|q+G|²/4α²}/|q+G|²`, G = 0
    /// included; the `m` field of [`ReciprocalTermT`] is the `G` triple, so a
    /// strained lift can rebuild `q + G` from the strained reciprocal rows.
    reciprocal: Vec<ReciprocalTermT<T>>,
    self_term: f64,
    phase: ReciprocalPhase,
}

impl<T: Scalar> EwaldQT<T>
where
    f64: LhsOps<T>,
{
    /// The Cartesian q this kernel was built for (bohr⁻¹).
    pub fn q_cartesian(&self) -> [T; 3] {
        self.q_cartesian
    }

    /// The real-space cutoff (bohr) — a computational constant, so it does NOT
    /// scale under strain.
    pub fn real_cutoff(&self) -> f64 {
        self.real_cutoff
    }

    /// The `(q + G)` terms — FIXED for every instantiation built from the same
    /// `f64` builder.
    pub fn reciprocal_terms(&self) -> &[ReciprocalTermT<T>] {
        &self.reciprocal
    }

    /// `Γ̃_q(r)` for one displacement, `(re, im)`, over the real-space image
    /// set `images` (which the caller enumerates for the pair's spread —
    /// FIXED at the base point under a Jet, the same convention as
    /// [`super::ewald`]). `same_site` marks the diagonal (`r = 0`): the
    /// `T = 0` real term is skipped and the self correction applied — the
    /// q = 0 module's convention, phase-extended.
    pub fn pair_potential(
        &self,
        images: &[ImageT<T>],
        displacement: [T; 3],
        same_site: bool,
    ) -> (T, T) {
        let mut real = T::from_f64(0.0);
        let mut imag = T::from_f64(0.0);
        for image in images {
            if same_site && image.is_home() {
                continue;
            }
            let t = image.translation;
            let separation = [
                displacement[0] - t[0],
                displacement[1] - t[1],
                displacement[2] - t[2],
            ];
            let distance = dot(separation, separation).sqrt();
            if distance.value() > self.real_cutoff || distance.value() <= 0.0 {
                continue;
            }
            let value = (self.alpha * distance).erfc() / distance;
            let phase = self.phase.phase(&self.q_cartesian, &t);
            real += value * phase.cos();
            imag += value * phase.sin();
        }
        for term in &self.reciprocal {
            let phase = self.phase.phase(&term.g, &displacement);
            real += term.coefficient * phase.cos();
            imag += term.coefficient * phase.sin();
        }
        if same_site {
            real -= self.self_term;
        }
        (real, imag)
    }
}

/// Finite-q Ewald evaluator for one (lattice, α, q): the `f64` builder that
/// owns the cell, the fractional q and the `(q + G)` set.
pub struct EwaldQ {
    lattice: Lattice,
    /// The fractional q the kernel was built for — a strained lift needs it to
    /// rebuild `q_cart(ε) = Σ_i q_i b_i(ε)`.
    q_fractional: [f64; 3],
    kernel: EwaldQT<f64>,
}

impl EwaldQ {
    /// Build for a FRACTIONAL q (units of the reciprocal vectors, so
    /// `q_cart = Σ_i q_i b_i`). Refuses q on the Γ lattice (all components
    /// integral): that limit is [`super::ewald::EwaldSummation`]'s job.
    pub fn new(
        lattice: &Lattice,
        q_fractional: [f64; 3],
        alpha: f64,
        tolerance: f64,
    ) -> Result<Self> {
        if !(alpha.is_finite() && alpha > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "Ewald alpha must be positive and finite, got {alpha}"
            )));
        }
        if !(tolerance.is_finite() && tolerance > 0.0 && tolerance < 1.0) {
            return Err(GxtbError::InvalidInput(format!(
                "Ewald tolerance must be in (0, 1), got {tolerance}"
            )));
        }
        // Finiteness first: a NaN component fails the Γ-lattice test below
        // (NaN comparisons are false) and would otherwise build a silently
        // NaN kernel.
        if q_fractional.iter().any(|component| !component.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "finite-q Ewald needs a finite fractional q, got {q_fractional:?}"
            )));
        }
        if q_fractional
            .iter()
            .all(|&value| (value - value.round()).abs() < 1.0e-12)
        {
            return Err(GxtbError::InvalidInput(format!(
                "q = {q_fractional:?} is a Γ-lattice point; the q = 0 kernel needs the \
                 background convention of EwaldSummation, not this object"
            )));
        }
        let reciprocal_rows = *lattice.reciprocal();
        let mut q_cartesian = [0.0; 3];
        for (i, row) in reciprocal_rows.iter().enumerate() {
            for axis in 0..3 {
                q_cartesian[axis] += q_fractional[i] * row[axis];
            }
        }

        let x = tail_parameter(tolerance);
        let real_cutoff = x / alpha;
        let g_max = 2.0 * alpha * x;
        let volume = lattice.volume();
        let q_norm = dot(q_cartesian, q_cartesian).sqrt();

        // Enumerate G with |G| within g_max + |q| so every |q + G| ≤ g_max
        // survives the filter; G = 0 is included (no background at q ≠ 0).
        let reciprocal_cell = Lattice::new(reciprocal_rows)?;
        let mut reciprocal = Vec::new();
        for image in lattice_translations_iter(&reciprocal_cell, g_max + q_norm, 0.0)? {
            let g = image.translation;
            let qg = [
                q_cartesian[0] + g[0],
                q_cartesian[1] + g[1],
                q_cartesian[2] + g[2],
            ];
            let qg2 = dot(qg, qg);
            if qg2 <= 0.0 || qg2.sqrt() > g_max {
                continue;
            }
            let coefficient =
                4.0 * std::f64::consts::PI / volume * (-qg2 / (4.0 * alpha * alpha)).exp() / qg2;
            reciprocal.push(ReciprocalTermT {
                m: image.n,
                g: qg,
                coefficient,
            });
        }

        Ok(Self {
            lattice: lattice.clone(),
            q_fractional,
            kernel: EwaldQT {
                alpha,
                real_cutoff,
                q_cartesian,
                reciprocal,
                self_term: 2.0 * alpha / std::f64::consts::PI.sqrt(),
                phase: ReciprocalPhase::General,
            },
        })
    }

    /// The Cartesian q this kernel was built for (bohr⁻¹).
    pub fn q_cartesian(&self) -> [f64; 3] {
        self.kernel.q_cartesian
    }

    /// The `f64` kernel this builder owns.
    pub fn kernel(&self) -> &EwaldQT<f64> {
        &self.kernel
    }

    /// The real-space image set for a pair of the given `spread` (`|r|`), as
    /// `Scalar`-valued translations over `rows` — the FIXED set a Jet
    /// evaluation differentiates (design §1.4(f)). `spread` is a base-point
    /// `f64` on purpose: the set membership is a value-level decision.
    pub fn images_for<T: Scalar>(&self, rows: &[[T; 3]; 3], spread: f64) -> Result<Vec<ImageT<T>>>
    where
        f64: LhsOps<T>,
    {
        // BULK enumeration whatever the periodicity mask — the reciprocal
        // half of this split is 3D, so the real-space half must be too
        // (`lattice_translations_within_bulk`, THEORY.md §13.2).
        Ok(
            lattice_translations_iter_bulk(&self.lattice, self.kernel.real_cutoff, spread)?
                .map(|image| ImageT {
                    n: image.n,
                    translation: translation_rows(rows, image.n),
                })
                .collect(),
        )
    }

    /// Rebuild the kernel over a `Scalar`-valued cell — the SAME α, the SAME
    /// `G` triples, the SAME real cutoff — from seeded lattice rows
    /// `A(ε) = A⁰(1+ε)ᵀ`. See [`EwaldSummation::lift`](super::ewald::EwaldSummation::lift)
    /// for why fixing them is exact, and [`ReciprocalPhase`] for `phase`.
    pub fn lift<T: Scalar>(&self, rows: &[[T; 3]; 3], phase: ReciprocalPhase) -> EwaldQT<T>
    where
        f64: LhsOps<T>,
    {
        let alpha = self.kernel.alpha;
        let volume = det(rows);
        let reciprocal_rows = reciprocal_rows_of(rows, volume);
        let mut q_cartesian = [T::from_f64(0.0); 3];
        for (i, row) in reciprocal_rows.iter().enumerate() {
            for axis in 0..3 {
                q_cartesian[axis] += self.q_fractional[i] * row[axis];
            }
        }
        let reciprocal = self
            .kernel
            .reciprocal
            .iter()
            .map(|term| {
                let g = translation_rows(&reciprocal_rows, term.m);
                let qg = [
                    q_cartesian[0] + g[0],
                    q_cartesian[1] + g[1],
                    q_cartesian[2] + g[2],
                ];
                let qg2 = dot(qg, qg);
                let coefficient =
                    four_pi() / volume * (-qg2 / four_alpha_squared(alpha)).exp() / qg2;
                ReciprocalTermT {
                    m: term.m,
                    g: qg,
                    coefficient,
                }
            })
            .collect();
        EwaldQT {
            alpha,
            real_cutoff: self.kernel.real_cutoff,
            q_cartesian,
            reciprocal,
            self_term: self.kernel.self_term,
            phase,
        }
    }

    /// `Γ̃_q(r)` for one displacement, `(re, im)` — the `T = f64`
    /// instantiation of [`EwaldQT::pair_potential`] over the image set of this
    /// pair's spread.
    pub fn pair_potential(&self, displacement: [f64; 3], same_site: bool) -> Result<(f64, f64)> {
        let spread = dot(displacement, displacement).sqrt();
        let images = self.images_for(self.lattice.vectors(), spread)?;
        Ok(self.kernel.pair_potential(&images, displacement, same_site))
    }

    /// The Hermitian kernel matrix `(re, im)` over home-cell positions.
    pub fn matrix(&self, positions: &[[f64; 3]]) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        let n = positions.len();
        let mut real = vec![vec![0.0; n]; n];
        let mut imag = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                let displacement = [
                    positions[i][0] - positions[j][0],
                    positions[i][1] - positions[j][1],
                    positions[i][2] - positions[j][2],
                ];
                let (re, im) = self.pair_potential(displacement, i == j)?;
                real[i][j] = re;
                imag[i][j] = im;
            }
        }
        Ok((real, imag))
    }
}

/// the periodic and strain Jet seeds bit-identity reference (design §1.2 / §1.6(b)): the pre-the periodic and strain Jet seeds `f64`
/// body of [`EwaldQ::pair_potential`], retained **verbatim**.
///
/// Nothing here is production code. The receiver was flattened into a
/// [`legacy::EwaldQ`](EwaldQ) struct holding the pre-the periodic and strain Jet seeds field shape (a
/// `Vec<([f64; 3], f64)>` reciprocal list and the image list passed in), which
/// changes no floating-point operation. The `to_bits` gate lives in
/// [`crate::jet`]`::periodic_slice`. Delete in retiring the legacy dual numbers.
#[cfg(test)]
pub(crate) mod legacy {
    use crate::formula::special::erfc;
    use crate::molecule::dot;
    use crate::periodic::neighbors::LatticeImage;

    /// The pre-the periodic and strain Jet seeds `EwaldQ` field shape (minus the owned `Lattice`, whose only
    /// job was to enumerate the images the caller now passes in).
    pub(crate) struct EwaldQ {
        pub alpha: f64,
        pub real_cutoff: f64,
        pub q_cartesian: [f64; 3],
        pub reciprocal: Vec<([f64; 3], f64)>,
        pub self_term: f64,
    }

    impl EwaldQ {
        pub(crate) fn from_production(kernel: &super::EwaldQT<f64>) -> Self {
            Self {
                alpha: kernel.alpha,
                real_cutoff: kernel.real_cutoff,
                q_cartesian: kernel.q_cartesian,
                reciprocal: kernel
                    .reciprocal
                    .iter()
                    .map(|term| (term.g, term.coefficient))
                    .collect(),
                self_term: kernel.self_term,
            }
        }

        pub fn pair_potential(
            &self,
            images: &[LatticeImage],
            displacement: [f64; 3],
            same_site: bool,
        ) -> (f64, f64) {
            let mut real = 0.0;
            let mut imag = 0.0;
            for image in images {
                if same_site && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let separation = [
                    displacement[0] - t[0],
                    displacement[1] - t[1],
                    displacement[2] - t[2],
                ];
                let distance = dot(separation, separation).sqrt();
                if distance > self.real_cutoff || distance <= 0.0 {
                    continue;
                }
                let value = erfc(self.alpha * distance) / distance;
                let phase = dot(self.q_cartesian, t);
                real += value * phase.cos();
                imag += value * phase.sin();
            }
            for (qg, coefficient) in &self.reciprocal {
                let phase = dot(*qg, displacement);
                real += coefficient * phase.cos();
                imag += coefficient * phase.sin();
            }
            if same_site {
                real -= self.self_term;
            }
            (real, imag)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::periodic::ewald::EwaldSummation;

    const TOLERANCE: f64 = 1.0e-14;

    fn nacl_lattice() -> Lattice {
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc")
    }

    fn nacl_positions() -> Vec<[f64; 3]> {
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        vec![[0.0, 0.0, 0.0], [h, h, h]]
    }

    /// α-independence: the same Γ̃_q from three very different α values.
    /// This is THE split-consistency test — with the wrong phase convention
    /// on either half, the α dependence does not cancel (the earlier plan lesson).
    #[test]
    fn the_finite_q_kernel_is_alpha_independent() {
        let lattice = nacl_lattice();
        let positions = nacl_positions();
        let q = [0.3, 0.1, -0.2];
        let reference = EwaldQ::new(&lattice, q, 0.35, TOLERANCE)
            .expect("kernel")
            .matrix(&positions)
            .expect("matrix");
        for alpha in [0.2, 0.55] {
            let probe = EwaldQ::new(&lattice, q, alpha, TOLERANCE)
                .expect("kernel")
                .matrix(&positions)
                .expect("matrix");
            for i in 0..positions.len() {
                for j in 0..positions.len() {
                    let scale = reference.0[i][j].abs().max(reference.1[i][j].abs());
                    assert!(
                        (probe.0[i][j] - reference.0[i][j]).abs() <= 1.0e-10 * scale.max(1.0),
                        "alpha = {alpha}: Re[{i}][{j}] {} vs {}",
                        probe.0[i][j],
                        reference.0[i][j]
                    );
                    assert!(
                        (probe.1[i][j] - reference.1[i][j]).abs() <= 1.0e-10 * scale.max(1.0),
                        "alpha = {alpha}: Im[{i}][{j}] {} vs {}",
                        probe.1[i][j],
                        reference.1[i][j]
                    );
                }
            }
        }
    }

    /// Hermiticity: `Γ̃_q[i][j] = conj(Γ̃_q[j][i])`.
    #[test]
    fn the_finite_q_kernel_is_hermitian() {
        let (real, imag) = EwaldQ::new(&nacl_lattice(), [0.25, -0.4, 0.15], 0.4, TOLERANCE)
            .expect("kernel")
            .matrix(&nacl_positions())
            .expect("matrix");
        for i in 0..2 {
            for j in 0..2 {
                assert!((real[i][j] - real[j][i]).abs() < 1.0e-11);
                assert!((imag[i][j] + imag[j][i]).abs() < 1.0e-11);
            }
        }
    }

    /// THE decisive gate (plan the spin-dipolar sign decomposition): the phase-twist supercell identity.
    /// For q commensurate with an `N₁×N₂×N₃` torus and any test vector `c`,
    /// the twisted supercell vector `ĉ_(T,κ) = c_κ e^{iq·T}` satisfies
    ///
    /// ```text
    ///   ĉ† Γ_super ĉ = N_cells · Σ_{κκ'} c_κ* [Γ̃_q]_{κκ'} c_κ'
    /// ```
    ///
    /// — two INDEPENDENT code paths (the real q = 0 supercell Ewald vs this
    /// module), agreeing to 1e-9 relative. The supercell background term drops
    /// automatically because `Σ_T e^{iq·T} = 0` makes the twisted vector's
    /// total charge exactly zero — the reason this identity is well-defined
    /// without any background bookkeeping (documented in the plan).
    #[test]
    fn the_phase_twist_supercell_identity_holds() {
        let lattice = nacl_lattice();
        let positions = nacl_positions();
        let vectors = *lattice.vectors();
        for (replication, q) in [
            ([2usize, 1, 1], [0.5, 0.0, 0.0]),
            ([3usize, 1, 1], [1.0 / 3.0, 0.0, 0.0]),
            ([2usize, 2, 1], [0.5, 0.5, 0.0]),
        ] {
            // Primitive-side quadratic form.
            let kernel = EwaldQ::new(&lattice, q, 0.35, TOLERANCE).expect("kernel");
            let (re, im) = kernel.matrix(&positions).expect("matrix");
            // A deterministic complex test vector.
            let c = [(0.7, -0.3), (-0.2, 0.5)];
            let mut primitive = (0.0f64, 0.0f64);
            for i in 0..2 {
                for j in 0..2 {
                    // conj(c_i) * Γ_ij * c_j
                    let (a, b) = c[i]; // c_i = a + ib, conj = a − ib
                    let (d, e) = c[j];
                    let (g, h) = (re[i][j], im[i][j]);
                    // (a − ib)(g + ih)(d + ie)
                    let (t1, t2) = (g * d - h * e, g * e + h * d); // Γ c_j
                    primitive.0 += a * t1 + b * t2;
                    primitive.1 += a * t2 - b * t1;
                }
            }

            // Supercell side: q = 0 Ewald on the replicated cell.
            let [n1, n2, n3] = replication;
            let cells = n1 * n2 * n3;
            let super_lattice = Lattice::new([
                [
                    vectors[0][0] * n1 as f64,
                    vectors[0][1] * n1 as f64,
                    vectors[0][2] * n1 as f64,
                ],
                [
                    vectors[1][0] * n2 as f64,
                    vectors[1][1] * n2 as f64,
                    vectors[1][2] * n2 as f64,
                ],
                [
                    vectors[2][0] * n3 as f64,
                    vectors[2][1] * n3 as f64,
                    vectors[2][2] * n3 as f64,
                ],
            ])
            .expect("supercell lattice");
            let mut super_positions = Vec::new();
            let mut phases = Vec::new();
            let two_pi = 2.0 * std::f64::consts::PI;
            for c1 in 0..n1 {
                for c2 in 0..n2 {
                    for c3 in 0..n3 {
                        let phase =
                            two_pi * (q[0] * c1 as f64 + q[1] * c2 as f64 + q[2] * c3 as f64);
                        for position in &positions {
                            super_positions.push([
                                position[0]
                                    + c1 as f64 * vectors[0][0]
                                    + c2 as f64 * vectors[1][0]
                                    + c3 as f64 * vectors[2][0],
                                position[1]
                                    + c1 as f64 * vectors[0][1]
                                    + c2 as f64 * vectors[1][1]
                                    + c3 as f64 * vectors[2][1],
                                position[2]
                                    + c1 as f64 * vectors[0][2]
                                    + c2 as f64 * vectors[1][2]
                                    + c3 as f64 * vectors[2][2],
                            ]);
                            phases.push(phase);
                        }
                    }
                }
            }
            let summation =
                EwaldSummation::with_alpha(&super_lattice, 0.35, TOLERANCE).expect("q=0 Ewald");
            let gamma = summation.coulomb_matrix(&super_positions);
            let nat = positions.len();
            let mut supercell_form = (0.0f64, 0.0f64);
            for (index_i, phase_i) in phases.iter().enumerate() {
                let kappa_i = index_i % nat;
                let (a0, b0) = c[kappa_i];
                // ĉ_i = c_κ e^{iφ}: (a0 + i b0)(cos φ + i sin φ)
                let (a, b) = (
                    a0 * phase_i.cos() - b0 * phase_i.sin(),
                    a0 * phase_i.sin() + b0 * phase_i.cos(),
                );
                for (index_j, phase_j) in phases.iter().enumerate() {
                    let kappa_j = index_j % nat;
                    let (d0, e0) = c[kappa_j];
                    let (d, e) = (
                        d0 * phase_j.cos() - e0 * phase_j.sin(),
                        d0 * phase_j.sin() + e0 * phase_j.cos(),
                    );
                    let g = gamma[index_i][index_j];
                    // conj(ĉ_i) g ĉ_j = (a − ib) g (d + ie)
                    supercell_form.0 += g * (a * d + b * e);
                    supercell_form.1 += g * (a * e - b * d);
                }
            }

            let scale = supercell_form
                .0
                .abs()
                .max(supercell_form.1.abs())
                .max(1.0e-30);
            let expected = (primitive.0 * cells as f64, primitive.1 * cells as f64);
            assert!(
                (supercell_form.0 - expected.0).abs() <= 1.0e-9 * scale
                    && (supercell_form.1 - expected.1).abs() <= 1.0e-9 * scale,
                "{replication:?} q={q:?}: supercell ({:.12e}, {:.12e}) vs N·primitive \
                 ({:.12e}, {:.12e})",
                supercell_form.0,
                supercell_form.1,
                expected.0,
                expected.1
            );
        }
    }

    /// Bloch covariance: `Γ̃_q(r + L) = e^{iq·L} Γ̃_q(r)` for a lattice
    /// vector L — the property that makes the home-cell-representative
    /// convention consistent, and one a phase-convention slip on EITHER the
    /// real or the reciprocal half breaks (they must transform in lockstep).
    #[test]
    fn the_kernel_is_bloch_covariant() {
        let lattice = nacl_lattice();
        let q = [0.2, -0.35, 0.1];
        let kernel = EwaldQ::new(&lattice, q, 0.4, TOLERANCE).expect("kernel");
        let r = [0.7, -0.4, 1.1];
        let l = lattice.vectors()[1];
        let shifted = [r[0] + l[0], r[1] + l[1], r[2] + l[2]];
        let (re, im) = kernel.pair_potential(r, false).expect("Γ(r)");
        let (re_shifted, im_shifted) = kernel.pair_potential(shifted, false).expect("Γ(r+L)");
        let phase = dot(kernel.q_cartesian(), l);
        let (expected_re, expected_im) = (
            re * phase.cos() - im * phase.sin(),
            re * phase.sin() + im * phase.cos(),
        );
        let scale = re.abs().max(im.abs()).max(1.0e-12);
        assert!(
            (re_shifted - expected_re).abs() < 1.0e-9 * scale.max(1.0)
                && (im_shifted - expected_im).abs() < 1.0e-9 * scale.max(1.0),
            "Γ(r+L) = ({re_shifted:.12e}, {im_shifted:.12e}) vs e^{{iqL}}Γ(r) = \
             ({expected_re:.12e}, {expected_im:.12e})"
        );
    }

    /// The q → 0 limits — including the LO–TO physics this kernel exists to
    /// carry. Against a NEUTRAL pattern with dipole `d = Σ_i c_i r_i` the
    /// limit is NOT the q = 0 kernel: the G = 0 channel leaves the
    /// direction-dependent nonanalytic term
    ///
    /// ```text
    ///   c†Γ̃_q c → c†Γ_0 c + (4π/V)(q̂·d)²      (q → 0, real c, Σc = 0)
    /// ```
    ///
    /// — the scalar prototype of `D^NA(q̂)`. The first version of this test
    /// asserted plain continuity and failed by EXACTLY `(4π/V)(q̂·d)²`
    /// (measured 0.396 vs closed form 0.395 on NaCl), which is this gate's
    /// origin story: the "failure" was the kernel getting the physics right.
    /// Against a CHARGED pattern the form diverges as `4π|Σc|²/(V|q|²)`.
    #[test]
    fn the_q_to_zero_limits_behave() {
        let lattice = nacl_lattice();
        let positions = nacl_positions();
        let summation = EwaldSummation::with_alpha(&lattice, 0.35, TOLERANCE).expect("q=0");
        let gamma0 = summation.coulomb_matrix(&positions);

        // Neutral pattern (+1, −1): continuity UP TO the nonanalytic term.
        let small = 1.0e-4;
        let kernel = EwaldQ::new(&lattice, [small, 0.0, 0.0], 0.35, TOLERANCE).expect("kernel");
        let (re, _) = kernel.matrix(&positions).expect("matrix");
        let neutral_q = re[0][0] - re[0][1] - re[1][0] + re[1][1];
        let neutral_0 = gamma0[0][0] - gamma0[0][1] - gamma0[1][0] + gamma0[1][1];
        let q_cart = kernel.q_cartesian();
        let q_norm = dot(q_cart, q_cart).sqrt();
        let q_hat = [q_cart[0] / q_norm, q_cart[1] / q_norm, q_cart[2] / q_norm];
        // d = (+1)·r_0 + (−1)·r_1.
        let dipole = [
            positions[0][0] - positions[1][0],
            positions[0][1] - positions[1][1],
            positions[0][2] - positions[1][2],
        ];
        let projection = dot(q_hat, dipole);
        let nonanalytic = 4.0 * std::f64::consts::PI / lattice.volume() * projection * projection;
        let expected = neutral_0 + nonanalytic;
        assert!(
            (neutral_q - expected).abs() < 1.0e-4 * expected.abs().max(1.0),
            "neutral q→0: {neutral_q:.10} vs Γ₀ + (4π/V)(q̂·d)² = {expected:.10} \
             (nonanalytic part {nonanalytic:.10})"
        );
        assert!(
            nonanalytic > 0.1,
            "the fixture's dipole term is ~zero ({nonanalytic:.3e}); this gate would \
             not be probing the nonanalytic channel at all"
        );

        // Charged pattern (+1, +1): the quadratic form diverges as
        // 4π/(V|q|²)·|Σc|².
        let charged = re[0][0] + re[0][1] + re[1][0] + re[1][1];
        let q_cart = kernel.q_cartesian();
        let q2 = dot(q_cart, q_cart);
        let expected = 4.0 * std::f64::consts::PI / lattice.volume() / q2 * 4.0;
        assert!(
            (charged - expected).abs() < 1.0e-4 * expected,
            "charged divergence: {charged:.6e} vs 4π|Σc|²/(V|q|²) = {expected:.6e}"
        );
    }
}
