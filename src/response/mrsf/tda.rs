// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! MRSF-TDA on a ROKS triplet (theory §31.4–§31.8, MRSF-TDA).
//!
//! Amplitudes `X_{qp}` flip an α electron out of `p ∈ o' = C ∪ O` into a β
//! spin orbital `q ∈ v' = O ∪ V` of the high-spin reference `T+`; the
//! transverse AO density is `T = C_{v'} X C_{o'}ᵀ` (row β, column α).
//!
//! ```text
//!   A⁺[X] = F̃^β_{v'v'} X − X F̃^α_{o'o'} + C_{v'}ᵀ K_SF[T] C_{o'}                  (31.5)
//!   U: C→O/C→O  −𝒦(i,j;q,s) + δ_qs Σ_{c∈O} 𝒦(i,j;c,c)
//!      O→V/O→V  −𝒦(a,b;p,r) + δ_pr Σ_{c∈O} 𝒦(a,b;c,c)
//!      C→O/O→V  −𝒦(i,q;r,b) + 𝒦(i,r;q,b);   none for C→V and O→O
//! ```
//!
//! with `𝒦(a,b;c,d) = C_aᵀ K_SF[C_c C_dᵀ] C_b`. These are Chakraborty–Pei–
//! Shao–Krylov [ChemRxiv 10.26434/chemrxiv.15002538/v2] Eq. (7) and the
//! pairing strengths of their Eq. (12) (Lee, Kim, Nakata, Lee, Choi,
//! J. Chem. Phys. 150, 184111 (2019)) read through the kernel (§31.3); every
//! orientation is fixed by the toy CI of the tests.
//!
//! **Channels.** Singlet `A⁺ − U`, triplet `A⁺ + U` on the non-O→O pairs, each
//! paired state `(|p→q̄⟩₊ ∓ |p̄→q⟩₋)/√2` carried by its `+` amplitude. The O→O
//! block: singlet = the traceless 2×2 subspace (`(x→x̄ − y→ȳ)/√2`, `x→ȳ`,
//! `y→x̄`), triplet = the identity direction `(x→x̄ + y→ȳ)/√2` (`Ŝ⁻T+`).
//!
//! **The O→O–non-O→O coupling.** The published MRSF (Eq.
//! 11, `A^{(k)(0)} = U^{(k)} A^{SF} U^{(k)}`) takes the `A⁺` projection; the
//! union-space CI has `√2` times it (§31.5, a finding of the toy).
//! [`MrsfCoupling::Published`] is the default and [`MrsfCoupling::UnionCi`]
//! is selectable; the toy gate checks both.

use super::kernel::SfKernel;
use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;

/// `K_SF` as the MRSF matrices consume it: a linear map on transverse AO
/// densities. The production kernel is [`SfKernel`]; the toy CI gate plugs in
/// a two-body operator with only the kernel's symmetries.
pub trait SpinFlipKernelMap {
    /// `K_SF[T]` for a transverse AO density `T` (row β, column α).
    ///
    /// # Errors
    /// Anything the kernel evaluation returns.
    fn apply(&self, t: &Matrix) -> Result<Matrix>;
}

impl SpinFlipKernelMap for SfKernel<'_> {
    fn apply(&self, t: &Matrix) -> Result<Matrix> {
        SfKernel::apply(self, t)
    }
}

/// How the O→O states couple to the paired ones.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MrsfCoupling {
    /// The published MRSF: the `A⁺` projection (Chakraborty et al. Eq. 11).
    #[default]
    Published,
    /// The union-space CI: `√2 ×` the `A⁺` projection.
    UnionCi,
}

/// A spin channel of the union space (`Θ` sector).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MrsfChannel {
    /// `A⁺ − U` plus the traceless O→O subspace.
    Singlet,
    /// `A⁺ + U` plus the O→O identity direction.
    Triplet,
}

/// The block of an amplitude `(q, p)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Block {
    ClosedOpen,
    OpenVirtual,
    ClosedVirtual,
    OpenOpen,
}

/// One kernel bilinear `w ⟨C L Cᵀ, K_SF[C R Cᵀ]⟩` of an [`MrsfExpansion`]
/// (`L`, `R` in the orbital basis, `n × n`).
#[derive(Clone, Debug)]
pub(crate) struct KernelTerm {
    pub(crate) weight: f64,
    pub(crate) left: Matrix,
    pub(crate) right: Matrix,
}

/// `ω = vᵀ A_k v` of one channel vector written through the objects the
/// gradient differentiates (theory §31.9):
///
/// ```text
///   ω = Σ_σ tr(F̃^σ M_σ) + Σ_t w_t ⟨C L_t Cᵀ, K_SF[C R_t Cᵀ]⟩
/// ```
///
/// with `M_σ` symmetric orbital-basis matrices. `A⁺` gives `M_β = X Xᵀ`,
/// `M_α = −XᵀX` and `(1, X, X)` (`X` the embedded amplitudes); the union-space
/// coupling adds `2(√2 − 1)⟨X_n, A⁺ X_o⟩`; `U` gives nine bilinears through
/// the rank-one groupings `ξ_q = Σ_i x_{iq} e_i` (C→O) and `η_p = Σ_a
/// w_{pa} e_a` (O→V).
#[derive(Clone, Debug)]
pub(crate) struct MrsfExpansion {
    /// `[M_α, M_β]`.
    pub(crate) fock: [Matrix; 2],
    pub(crate) terms: Vec<KernelTerm>,
}

impl MrsfExpansion {
    /// The value of the expansion (a gate: it must be the eigenvalue).
    ///
    /// # Errors
    /// Anything the kernel returns.
    pub(crate) fn value<K: SpinFlipKernelMap>(
        &self,
        c: &Matrix,
        mo_focks: [&Matrix; 2],
        kernel: &K,
    ) -> Result<f64> {
        let mut value =
            frobenius(mo_focks[0], &self.fock[0]) + frobenius(mo_focks[1], &self.fock[1]);
        let ct = c.transpose();
        for term in &self.terms {
            let left = c.mul(&term.left)?.mul(&ct)?;
            let right = kernel.apply(&c.mul(&term.right)?.mul(&ct)?)?;
            value += term.weight * frobenius(&left, &right);
        }
        Ok(value)
    }
}

/// `Σ_ij A_ij B_ij`.
pub(crate) fn frobenius(a: &Matrix, b: &Matrix) -> f64 {
    a.data().iter().zip(b.data()).map(|(x, y)| x * y).sum()
}

/// `½(M + Mᵀ)`: the part of `M` a trace against a symmetric `F̃` reads (an
/// exact rewriting, not a repair).
fn symmetric_part(m: &Matrix) -> Matrix {
    let n = m.nrows();
    let mut out = Matrix::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            out[(r, c)] = 0.5 * (m[(r, c)] + m[(c, r)]);
        }
    }
    out
}

/// The one-body part of `⟨Y, A⁺X⟩`: `M_β += w·sym(X Yᵀ)`, `M_α −= w·sym(Yᵀ X)`
/// (the particle and hole densities of the spin-flip configurations).
fn add_one_body(weight: f64, y: &Matrix, x: &Matrix, one_body: &mut [Matrix; 2]) -> Result<()> {
    let beta = symmetric_part(&x.mul(&y.transpose())?);
    let alpha = symmetric_part(&y.transpose().mul(x)?);
    one_body[1].add_scaled_assign(&beta, weight)?;
    one_body[0].add_scaled_assign(&alpha, -weight)?;
    Ok(())
}

/// `⟨Y, A⁺X⟩` into an expansion: its one-body part and the bilinear `(w, Y, X)`.
fn push_bilinear(weight: f64, y: &Matrix, x: &Matrix, expansion: &mut MrsfExpansion) -> Result<()> {
    add_one_body(weight, y, x, &mut expansion.fock)?;
    expansion.terms.push(KernelTerm {
        weight,
        left: y.clone(),
        right: x.clone(),
    });
    Ok(())
}

/// The MRSF operator of one ROKS reference with two open shells.
pub struct MrsfOperator<'k, K: SpinFlipKernelMap> {
    kernel: &'k K,
    /// AO × MO coefficients `[C_C | C_O | C_V]`.
    c: Matrix,
    n_c: usize,
    n: usize,
    /// `F̃^α`, `F̃^β` in the orbital basis.
    fa: Matrix,
    fb: Matrix,
    coupling: MrsfCoupling,
    antisymmetric_exchange: bool,
    /// The non-O→O amplitudes `(q, p)` (MO indices), C→O, O→V and C→V, in the
    /// flattened `(q, p)` order.
    non_oo: Vec<(usize, usize)>,
    /// Positions in `non_oo` of the C→O and O→V amplitudes (where `U` acts).
    paired: Vec<usize>,
    /// `U` over `paired`.
    u: Matrix,
}

fn outer(a: &[f64], b: &[f64]) -> Matrix {
    let mut m = Matrix::zeros(a.len(), b.len());
    for (r, &x) in a.iter().enumerate() {
        for (c, &y) in b.iter().enumerate() {
            m[(r, c)] = x * y;
        }
    }
    m
}

fn column(c: &Matrix, p: usize) -> Vec<f64> {
    (0..c.nrows()).map(|mu| c[(mu, p)]).collect()
}

fn columns(c: &Matrix, range: std::ops::Range<usize>) -> Matrix {
    let mut out = Matrix::zeros(c.nrows(), range.len());
    for (k, p) in range.enumerate() {
        for mu in 0..c.nrows() {
            out[(mu, k)] = c[(mu, p)];
        }
    }
    out
}

fn quadratic(left: &[f64], m: &Matrix, right: &[f64]) -> Result<f64> {
    let mr = m.mul_vec(right)?;
    Ok(left.iter().zip(mr.iter()).map(|(a, b)| a * b).sum())
}

impl<'k, K: SpinFlipKernelMap> MrsfOperator<'k, K> {
    /// The operator on the orbitals `c` (AO × MO, `[C_C | C_O | C_V]` with two
    /// open shells) and the orbital Focks `F̃^α`, `F̃^β`. Builds `U` once:
    /// `K_SF` on the four O-O densities and on the `2 n_C` C-O densities.
    ///
    /// # Errors
    /// Fewer than two orbitals beyond `C`; anything the kernel returns.
    pub fn new(
        kernel: &'k K,
        c: Matrix,
        n_closed: usize,
        fa: Matrix,
        fb: Matrix,
        coupling: MrsfCoupling,
        antisymmetric_exchange: bool,
    ) -> Result<Self> {
        let n = c.ncols();
        if n < n_closed + 2 {
            return Err(GxtbError::InvalidInput(
                "MRSF: the reference needs two open shells".to_string(),
            ));
        }
        let n_c = n_closed;
        let block = |q: usize, p: usize| -> Block {
            match (p < n_c, q < n_c + 2) {
                (true, true) => Block::ClosedOpen,
                (false, false) => Block::OpenVirtual,
                (true, false) => Block::ClosedVirtual,
                (false, true) => Block::OpenOpen,
            }
        };
        let mut non_oo = Vec::new();
        let mut paired = Vec::new();
        for q in n_c..n {
            for p in 0..n_c + 2 {
                match block(q, p) {
                    Block::OpenOpen => {}
                    Block::ClosedVirtual => non_oo.push((q, p)),
                    Block::ClosedOpen | Block::OpenVirtual => {
                        paired.push(non_oo.len());
                        non_oo.push((q, p));
                    }
                }
            }
        }
        // The X-independent kernel applications.
        let o = [n_c, n_c + 1];
        let mut k_oo = Vec::with_capacity(4);
        for &q in &o {
            for &s in &o {
                k_oo.push(kernel.apply(&outer(&column(&c, q), &column(&c, s)))?);
            }
        }
        let oo_index = |q: usize, s: usize| 2 * (q - n_c) + (s - n_c);
        let mut k_co = Vec::with_capacity(2 * n_c);
        for i in 0..n_c {
            for &s in &o {
                k_co.push(kernel.apply(&outer(&column(&c, i), &column(&c, s)))?);
            }
        }
        let co_index = |i: usize, s: usize| 2 * i + (s - n_c);
        let reading = |a: usize, m: &Matrix, b: usize| -> Result<f64> {
            quadratic(&column(&c, a), m, &column(&c, b))
        };
        let mut u = Matrix::zeros(paired.len(), paired.len());
        for (row, &k1) in paired.iter().enumerate() {
            let (q1, p1) = non_oo[k1];
            for (col, &k2) in paired.iter().enumerate() {
                let (q2, p2) = non_oo[k2];
                let value = match (block(q1, p1), block(q2, p2)) {
                    (Block::ClosedOpen, Block::ClosedOpen) => {
                        // (i q), (j s): −𝒦(i,j;q,s) + δ_qs Σ_c 𝒦(i,j;c,c).
                        let (i, q, j, s) = (p1, q1, p2, q2);
                        let mut v = -reading(i, &k_oo[oo_index(q, s)], j)?;
                        if q == s {
                            for &cc in &o {
                                v += reading(i, &k_oo[oo_index(cc, cc)], j)?;
                            }
                        }
                        v
                    }
                    (Block::OpenVirtual, Block::OpenVirtual) => {
                        // (p a), (r b): −𝒦(a,b;p,r) + δ_pr Σ_c 𝒦(a,b;c,c).
                        let (p, a, r, b) = (p1, q1, p2, q2);
                        let mut v = -reading(a, &k_oo[oo_index(p, r)], b)?;
                        if p == r {
                            for &cc in &o {
                                v += reading(a, &k_oo[oo_index(cc, cc)], b)?;
                            }
                        }
                        v
                    }
                    (Block::ClosedOpen, Block::OpenVirtual) => {
                        // (i q), (r b): −𝒦(i,q;r,b) + 𝒦(i,r;q,b), read by
                        // self-adjointness as −C_rᵀK[C_iC_qᵀ]C_b + C_qᵀK[C_iC_rᵀ]C_b.
                        let (i, q, r, b) = (p1, q1, p2, q2);
                        -reading(r, &k_co[co_index(i, q)], b)?
                            + reading(q, &k_co[co_index(i, r)], b)?
                    }
                    (Block::OpenVirtual, Block::ClosedOpen) => {
                        let (i, q, r, b) = (p2, q2, p1, q1);
                        -reading(r, &k_co[co_index(i, q)], b)?
                            + reading(q, &k_co[co_index(i, r)], b)?
                    }
                    _ => 0.0,
                };
                u[(row, col)] = value;
            }
        }
        Ok(Self {
            kernel,
            c,
            n_c,
            n,
            fa,
            fb,
            coupling,
            antisymmetric_exchange,
            non_oo,
            paired,
            u,
        })
    }

    /// `max |U − Uᵀ|` (the `Θ` symmetry of the pairing block).
    pub fn pairing_asymmetry(&self) -> f64 {
        let m = self.u.nrows();
        let mut worst = 0.0_f64;
        for r in 0..m {
            for c in 0..m {
                worst = worst.max((self.u[(r, c)] - self.u[(c, r)]).abs());
            }
        }
        worst
    }

    fn n_vprime(&self) -> usize {
        self.n - self.n_c
    }

    fn n_oprime(&self) -> usize {
        self.n_c + 2
    }

    /// `A⁺[X]` on a full `v' × o'` amplitude matrix (row `q − n_C`, column `p`).
    ///
    /// # Errors
    /// Anything the kernel returns.
    pub fn a_plus(&self, x: &Matrix) -> Result<Matrix> {
        let (nv, no, nc) = (self.n_vprime(), self.n_oprime(), self.n_c);
        let mut out = Matrix::zeros(nv, no);
        for r in 0..nv {
            for p in 0..no {
                let mut value = 0.0;
                for s in 0..nv {
                    value += self.fb[(nc + r, nc + s)] * x[(s, p)];
                }
                for t in 0..no {
                    value -= x[(r, t)] * self.fa[(t, p)];
                }
                out[(r, p)] = value;
            }
        }
        let cv = columns(&self.c, nc..self.n);
        let co = columns(&self.c, 0..no);
        let mut t = cv.mul(x)?.mul(&co.transpose())?;
        if !self.antisymmetric_exchange {
            // The TD-DFTB reading Ê(P) = E(Sym P): only T_s acts.
            let (symmetric, _) = crate::response::kernel::split_symmetric_antisymmetric(&t);
            t = symmetric;
        }
        let k = self.kernel.apply(&t)?;
        out.add_assign(&cv.transpose().mul(&k)?.mul(&co)?)?;
        Ok(out)
    }

    /// The orthonormal O→O vectors of a channel, as `((q, p), coefficient)`.
    fn oo_vectors(&self, channel: MrsfChannel) -> Vec<Vec<((usize, usize), f64)>> {
        let (x, y) = (self.n_c, self.n_c + 1);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        match channel {
            MrsfChannel::Singlet => vec![
                vec![((x, x), h), ((y, y), -h)],
                vec![((y, x), 1.0)],
                vec![((x, y), 1.0)],
            ],
            MrsfChannel::Triplet => vec![vec![((x, x), h), ((y, y), h)]],
        }
    }

    /// The dimension of a channel.
    pub fn dimension(&self, channel: MrsfChannel) -> usize {
        self.non_oo.len() + self.oo_vectors(channel).len()
    }

    fn embed(&self, v: &[f64], channel: MrsfChannel, which: (bool, bool)) -> Matrix {
        let mut x = Matrix::zeros(self.n_vprime(), self.n_oprime());
        if which.0 {
            for (k, &(q, p)) in self.non_oo.iter().enumerate() {
                x[(q - self.n_c, p)] = v[k];
            }
        }
        if which.1 {
            for (k, vector) in self.oo_vectors(channel).iter().enumerate() {
                let coefficient = v[self.non_oo.len() + k];
                for &((q, p), weight) in vector {
                    x[(q - self.n_c, p)] += weight * coefficient;
                }
            }
        }
        x
    }

    /// The channel matrix on a channel vector.
    ///
    /// # Errors
    /// A wrong dimension; anything the kernel returns.
    pub fn apply_channel(&self, channel: MrsfChannel, v: &[f64]) -> Result<Vec<f64>> {
        let dim = self.dimension(channel);
        if v.len() != dim {
            return Err(GxtbError::DimensionMismatch {
                context: "MRSF channel vector".to_string(),
                expected: format!("{dim} amplitudes"),
                actual: format!("{}", v.len()),
            });
        }
        let n_non = self.non_oo.len();
        let oo = self.oo_vectors(channel);
        // (non-O→O part, O→O part) of A⁺ on (non-O→O input, O→O input).
        let read = |y: &Matrix| -> (Vec<f64>, Vec<f64>) {
            let non: Vec<f64> = self
                .non_oo
                .iter()
                .map(|&(q, p)| y[(q - self.n_c, p)])
                .collect();
            let projected: Vec<f64> = oo
                .iter()
                .map(|vector| {
                    vector
                        .iter()
                        .map(|&((q, p), w)| w * y[(q - self.n_c, p)])
                        .sum()
                })
                .collect();
            (non, projected)
        };
        let mut out = vec![0.0; dim];
        match self.coupling {
            MrsfCoupling::Published => {
                let y = self.a_plus(&self.embed(v, channel, (true, true)))?;
                let (non, projected) = read(&y);
                out[..n_non].copy_from_slice(&non);
                out[n_non..].copy_from_slice(&projected);
            }
            MrsfCoupling::UnionCi => {
                let s = std::f64::consts::SQRT_2;
                let (non_n, oo_n) = read(&self.a_plus(&self.embed(v, channel, (true, false)))?);
                let (non_o, oo_o) = read(&self.a_plus(&self.embed(v, channel, (false, true)))?);
                for k in 0..n_non {
                    out[k] = non_n[k] + s * non_o[k];
                }
                for k in 0..oo.len() {
                    out[n_non + k] = s * oo_n[k] + oo_o[k];
                }
            }
        }
        let sign = match channel {
            MrsfChannel::Singlet => -1.0,
            MrsfChannel::Triplet => 1.0,
        };
        for (row, &k1) in self.paired.iter().enumerate() {
            let mut value = 0.0;
            for (col, &k2) in self.paired.iter().enumerate() {
                value += self.u[(row, col)] * v[k2];
            }
            out[k1] += sign * value;
        }
        Ok(out)
    }

    /// The channel matrix, densely (the gates' reference).
    ///
    /// # Errors
    /// As [`Self::apply_channel`].
    pub fn dense(&self, channel: MrsfChannel) -> Result<Matrix> {
        let dim = self.dimension(channel);
        let mut m = Matrix::zeros(dim, dim);
        for col in 0..dim {
            let mut e = vec![0.0; dim];
            e[col] = 1.0;
            let applied = self.apply_channel(channel, &e)?;
            for row in 0..dim {
                m[(row, col)] = applied[row];
            }
        }
        Ok(m)
    }

    /// The Davidson preconditioner diagonal: `F̃^β_qq − F̃^α_pp`.
    pub fn diagonal(&self, channel: MrsfChannel) -> Vec<f64> {
        let mut d: Vec<f64> = self
            .non_oo
            .iter()
            .map(|&(q, p)| self.fb[(q, q)] - self.fa[(p, p)])
            .collect();
        for vector in self.oo_vectors(channel) {
            let value = vector
                .iter()
                .map(|&((q, p), w)| w * w * (self.fb[(q, q)] - self.fa[(p, p)]))
                .sum();
            d.push(value);
        }
        d
    }

    /// `⟨Ŝ²⟩` of a normalized channel vector. The channel basis is
    /// orthonormal and `Ŝ²` is diagonal in it: 0 for every singlet C→O, O→V
    /// and O→O state, 2 for every triplet state and for BOTH signs of a C→V
    /// pair (2 of the 6 `M_s = 0` determinants of four open shells).
    pub fn spin_expectation(&self, channel: MrsfChannel, v: &[f64]) -> f64 {
        match channel {
            MrsfChannel::Triplet => 2.0,
            MrsfChannel::Singlet => {
                let mut contamination = 0.0;
                for (k, &(q, p)) in self.non_oo.iter().enumerate() {
                    if p < self.n_c && q >= self.n_c + 2 {
                        contamination += v[k] * v[k];
                    }
                }
                2.0 * contamination
            }
        }
    }

    /// The Goldstone identity of §31.6 (covariant mode): with `X_G` the O→O
    /// identity, `(A⁺X_G)_{qp} = [q∈V] F̃^α_qp − [p∈C] F̃^β_qp`. Returns
    /// `(max |A⁺X_G − rhs|, max |rhs|)`.
    ///
    /// # Errors
    /// Anything the kernel returns.
    pub fn goldstone_residual(&self) -> Result<(f64, f64)> {
        let (nc, nv, no) = (self.n_c, self.n_vprime(), self.n_oprime());
        let mut x = Matrix::zeros(nv, no);
        x[(0, nc)] = 1.0;
        x[(1, nc + 1)] = 1.0;
        let applied = self.a_plus(&x)?;
        let (mut worst, mut scale) = (0.0_f64, 0.0_f64);
        for r in 0..nv {
            let q = nc + r;
            for p in 0..no {
                let mut expected = 0.0;
                if q >= nc + 2 {
                    expected += self.fa[(q, p)];
                }
                if p < nc {
                    expected -= self.fb[(q, p)];
                }
                worst = worst.max((applied[(r, p)] - expected).abs());
                scale = scale.max(expected.abs());
            }
        }
        Ok((worst, scale))
    }

    /// The dominant `(q, p)` configurations of a channel vector (O→O states
    /// reported by their channel index as `(usize::MAX, k)`).
    pub fn dominant(
        &self,
        channel: MrsfChannel,
        v: &[f64],
        count: usize,
    ) -> Vec<((usize, usize), f64)> {
        let mut entries: Vec<((usize, usize), f64)> = self
            .non_oo
            .iter()
            .enumerate()
            .map(|(k, &qp)| (qp, v[k]))
            .collect();
        for k in 0..self.oo_vectors(channel).len() {
            entries.push(((usize::MAX, k), v[self.non_oo.len() + k]));
        }
        entries.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        entries.truncate(count);
        entries
    }

    /// The orbital coefficients `[C_C | C_O | C_V]` (the expansion gate).
    #[cfg(test)]
    pub(crate) fn coefficients(&self) -> &Matrix {
        &self.c
    }

    /// `[F̃^α, F̃^β]` (the expansion gate).
    #[cfg(test)]
    pub(crate) fn mo_focks(&self) -> [&Matrix; 2] {
        [&self.fa, &self.fb]
    }

    /// The `v' × o'` amplitudes as an `n × n` orbital-basis matrix.
    fn full(&self, x: &Matrix) -> Matrix {
        let mut out = Matrix::zeros(self.n, self.n);
        for r in 0..x.nrows() {
            for p in 0..x.ncols() {
                out[(self.n_c + r, p)] = x[(r, p)];
            }
        }
        out
    }

    /// [`MrsfExpansion`] of a channel vector (theory §31.9). The full
    /// operator only (the antisymmetric exchange on): the gradient is of the
    /// reported `ω`.
    ///
    /// # Errors
    /// An operator built without the antisymmetric exchange; a wrong length.
    pub(crate) fn energy_expansion(
        &self,
        channel: MrsfChannel,
        v: &[f64],
    ) -> Result<MrsfExpansion> {
        if !self.antisymmetric_exchange {
            return Err(GxtbError::InvalidInput(
                "MRSF: the energy expansion is of the full operator (antisymmetric exchange on)"
                    .to_string(),
            ));
        }
        if v.len() != self.dimension(channel) {
            return Err(GxtbError::DimensionMismatch {
                context: "MRSF expansion vector".to_string(),
                expected: format!("{} amplitudes", self.dimension(channel)),
                actual: format!("{}", v.len()),
            });
        }
        let n = self.n;
        let nc = self.n_c;
        let mut expansion = MrsfExpansion {
            fock: [Matrix::zeros(n, n), Matrix::zeros(n, n)],
            terms: Vec::new(),
        };
        let x = self.full(&self.embed(v, channel, (true, true)));
        push_bilinear(1.0, &x, &x, &mut expansion)?;
        if self.coupling == MrsfCoupling::UnionCi {
            let x_n = self.full(&self.embed(v, channel, (true, false)));
            let x_o = self.full(&self.embed(v, channel, (false, true)));
            push_bilinear(
                2.0 * (std::f64::consts::SQRT_2 - 1.0),
                &x_n,
                &x_o,
                &mut expansion,
            )?;
        }
        // U: ξ_q[i] = x_{iq} (C→O), η_p[a] = w_{pa} (O→V).
        let sign = match channel {
            MrsfChannel::Singlet => -1.0,
            MrsfChannel::Triplet => 1.0,
        };
        let open = [nc, nc + 1];
        let mut xi = [vec![0.0; n], vec![0.0; n]];
        let mut eta = [vec![0.0; n], vec![0.0; n]];
        for (k, &(q, p)) in self.non_oo.iter().enumerate() {
            if p < nc && q < nc + 2 {
                xi[q - nc][p] = v[k];
            } else if p >= nc && q >= nc + 2 {
                eta[p - nc][q] = v[k];
            }
        }
        let unit = |p: usize| -> Vec<f64> {
            let mut e = vec![0.0; n];
            e[p] = 1.0;
            e
        };
        let mut diagonal_sum = Matrix::zeros(n, n);
        for t in 0..2 {
            diagonal_sum.add_assign(&outer(&xi[t], &xi[t]))?;
            diagonal_sum.add_assign(&outer(&eta[t], &eta[t]))?;
        }
        // C→O/C→O and O→V/O→V on the four O-O densities.
        for (a, &q) in open.iter().enumerate() {
            for (b, &s) in open.iter().enumerate() {
                let mut left = outer(&xi[a], &xi[b]).scaled(-1.0);
                left.add_scaled_assign(&outer(&eta[a], &eta[b]), -1.0)?;
                if q == s {
                    left.add_assign(&diagonal_sum)?;
                }
                expansion.terms.push(KernelTerm {
                    weight: sign,
                    left,
                    right: outer(&unit(q), &unit(s)),
                });
            }
        }
        // C→O/O→V, both off-diagonal blocks: −2⟨C N Cᵀ, K[C Ξ Cᵀ]⟩ with
        // N = Σ_r e_r η_rᵀ, Ξ = Σ_q ξ_q e_qᵀ, and 2⟨C e_q η_rᵀ Cᵀ, K[C ξ_q e_rᵀ Cᵀ]⟩.
        let mut n_left = Matrix::zeros(n, n);
        let mut xi_right = Matrix::zeros(n, n);
        for (a, &r) in open.iter().enumerate() {
            n_left.add_assign(&outer(&unit(r), &eta[a]))?;
            xi_right.add_assign(&outer(&xi[a], &unit(r)))?;
        }
        expansion.terms.push(KernelTerm {
            weight: -2.0 * sign,
            left: n_left,
            right: xi_right,
        });
        for (a, &q) in open.iter().enumerate() {
            for (b, &r) in open.iter().enumerate() {
                expansion.terms.push(KernelTerm {
                    weight: 2.0 * sign,
                    left: outer(&unit(q), &eta[b]),
                    right: outer(&xi[a], &unit(r)),
                });
            }
        }
        Ok(expansion)
    }

    /// The one-body transition density `⟨K|Ê_rs|L⟩ − δ_KL ⟨T+|Ê_rs|T+⟩` of two
    /// channel vectors, as `[M_α, M_β]` in the orbital basis, so that
    /// `⟨K|Ô|L⟩ = Σ_σ tr(õ M_σ)` for a spin-free one-body operator `õ`
    /// (theory §31.8b, MRSF transition dipoles). It is the one-body part of the bilinear
    /// `⟨X^K, A⁺ X^L⟩` with the channel's O→O coupling: `U` couples the two
    /// references by a double spin flip and carries no one-body part, and in
    /// the union-space CI the O→O–paired cross elements carry the same `√2`
    /// as the Hamiltonian's (a recorded design decision). So [`MrsfCoupling::UnionCi`] is the CI
    /// transition density exactly (the toy gate), and
    /// [`MrsfCoupling::Published`] takes the projection consistently with its
    /// energy.
    ///
    /// # Errors
    /// Wrong vector lengths.
    pub(crate) fn transition_density(
        &self,
        channel: MrsfChannel,
        left: &[f64],
        right: &[f64],
    ) -> Result<[Matrix; 2]> {
        let dim = self.dimension(channel);
        if left.len() != dim || right.len() != dim {
            return Err(GxtbError::DimensionMismatch {
                context: "MRSF transition density vectors".to_string(),
                expected: format!("{dim} amplitudes each"),
                actual: format!("{} and {}", left.len(), right.len()),
            });
        }
        let n = self.n;
        let mut one_body = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
        let both = (true, true);
        add_one_body(
            1.0,
            &self.full(&self.embed(left, channel, both)),
            &self.full(&self.embed(right, channel, both)),
            &mut one_body,
        )?;
        if self.coupling == MrsfCoupling::UnionCi {
            let c = std::f64::consts::SQRT_2 - 1.0;
            let (non, oo) = ((true, false), (false, true));
            add_one_body(
                c,
                &self.full(&self.embed(left, channel, non)),
                &self.full(&self.embed(right, channel, oo)),
                &mut one_body,
            )?;
            add_one_body(
                c,
                &self.full(&self.embed(left, channel, oo)),
                &self.full(&self.embed(right, channel, non)),
                &mut one_body,
            )?;
        }
        Ok(one_body)
    }

    /// The lowest `n_states` of a channel by Davidson.
    ///
    /// # Errors
    /// Anything the kernel or the eigensolver returns.
    pub(crate) fn lowest(
        &self,
        channel: MrsfChannel,
        n_states: usize,
        tolerance: f64,
    ) -> Result<crate::response::davidson::DavidsonResult> {
        let dim = self.dimension(channel);
        let diagonal = self.diagonal(channel);
        let n_states = n_states.min(dim);
        let block = (n_states + 4).min(dim);
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|&a, &b| diagonal[a].total_cmp(&diagonal[b]));
        let guess: Vec<Vec<f64>> = order
            .iter()
            .take(block)
            .map(|&k| {
                let mut e = vec![0.0; dim];
                e[k] = 1.0;
                e
            })
            .collect();
        let options = crate::response::davidson::DavidsonOptions {
            n_states,
            tolerance,
            max_iterations: 200,
            max_subspace: (8 * block).max(40),
            block_size: block,
        };
        let mut matvec = |v: &[f64]| self.apply_channel(channel, v);
        let mut preconditioner = |r: &[f64], theta: f64| -> Vec<f64> {
            r.iter()
                .zip(diagonal.iter())
                .map(|(x, d)| {
                    let denominator = d - theta;
                    let denominator = if denominator.abs() < 1.0e-4 {
                        1.0e-4_f64.copysign(denominator)
                    } else {
                        denominator
                    };
                    x / denominator
                })
                .collect()
        };
        crate::response::davidson::davidson_lowest(
            dim,
            &mut matvec,
            &mut preconditioner,
            guess,
            &options,
        )
    }
}

/// What to compute (theory §31.8).
#[derive(Clone, Debug)]
pub struct MrsfRequest {
    /// Roots per channel.
    pub n_states: usize,
    pub kernel: super::kernel::SfKernelMode,
    pub coupling: MrsfCoupling,
    /// Davidson residual norm per root.
    pub tolerance: f64,
    /// The ROKS orbital-gradient tolerance.
    pub reference_tolerance: f64,
}

impl Default for MrsfRequest {
    fn default() -> Self {
        Self {
            n_states: 3,
            kernel: super::kernel::SfKernelMode::Covariant,
            coupling: MrsfCoupling::Published,
            tolerance: 1.0e-7,
            reference_tolerance: 1.0e-8,
        }
    }
}

/// One MRSF state.
#[derive(Clone, Debug)]
pub struct MrsfState {
    pub channel: MrsfChannel,
    /// Root index within its channel (0 = lowest).
    pub root: usize,
    /// `ω = Xᵀ A_k X` relative to the ROKS triplet (Eh).
    pub omega: f64,
    /// `E_ROKS + ω` (electronic, Eh).
    pub energy_electronic: f64,
    /// `⟨Ŝ²⟩` (C→V contamination made visible in the singlet channel).
    pub spin_squared: f64,
    /// `ω` of the same root with the antisymmetric exchange sector dropped
    /// (the TD-DFTB reading of the collinear TD; obligation 9).
    pub omega_without_antisymmetric_exchange: f64,
    /// The dominant `((q, p), amplitude)`; an O→O channel state is
    /// `(usize::MAX, k)`.
    pub dominant: Vec<((usize, usize), f64)>,
    /// `⟨S0|r|K⟩` (bohr, the electronic position matrix element) from the
    /// lowest singlet (S0) to this singlet (MRSF transition dipoles); `None` for S0 itself
    /// and for triplets (spin-forbidden, zero by `Θ`).
    pub transition_dipole: Option<[f64; 3]>,
    /// `f = ⅔ (ω_K − ω_{S0}) |⟨S0|r|K⟩|²`; `None` where the dipole is.
    pub oscillator_strength: Option<f64>,
}

/// The MRSF energies of one geometry (theory §31.8).
#[derive(Clone, Debug)]
pub struct MrsfReport {
    /// The ROKS TRIPLET the states are built on (a singlet input's is the
    /// triplet of the same electron count, [`mrsf_reference_molecule`]).
    pub reference: crate::integrals::RoksReference,
    /// The multiplicity of the molecule as given: 1 (a singlet, run on the
    /// triplet of the same electron count) or 3.
    pub input_multiplicity: u8,
    /// Every computed state, ordered by energy (the lowest singlet is S0).
    pub states: Vec<MrsfState>,
    /// `(max |A⁺X_G − rhs|, max |rhs|)` of §31.6 (covariant mode only).
    pub goldstone: Option<(f64, f64)>,
    pub converged: bool,
    /// Notes worth printing (the triplet `T0` quotient, refusals avoided).
    pub messages: Vec<String>,
}

/// `"covariant"` / `"exchange"` (the CLI's `--mrsf-kernel`, Python's `kernel=`).
///
/// # Errors
/// Any other name.
pub fn parse_mrsf_kernel(name: &str) -> Result<super::kernel::SfKernelMode> {
    match name {
        "covariant" => Ok(super::kernel::SfKernelMode::Covariant),
        "exchange" => Ok(super::kernel::SfKernelMode::ExchangeOnly),
        other => Err(GxtbError::InvalidInput(format!(
            "unknown MRSF kernel '{other}' (expected covariant or exchange)"
        ))),
    }
}

/// `"mrsf"` (the published MRSF, the default) / `"ci"` (the union-space CI
/// coupling) — the CLI's `--mrsf-coupling`, Python's `coupling=`.
///
/// # Errors
/// Any other name.
pub fn parse_mrsf_coupling(name: &str) -> Result<MrsfCoupling> {
    match name {
        "mrsf" => Ok(MrsfCoupling::Published),
        "ci" => Ok(MrsfCoupling::UnionCi),
        other => Err(GxtbError::InvalidInput(format!(
            "unknown MRSF coupling '{other}' (expected mrsf or ci)"
        ))),
    }
}

/// A state label `S<k>` / `T<k>` (0-based within its channel: `S0` is the
/// lowest singlet, `T0` the lowest triplet) as `(channel, root)`.
///
/// # Errors
/// Anything that is not `S` or `T` followed by a non-negative integer.
pub fn parse_mrsf_state(label: &str) -> Result<(MrsfChannel, usize)> {
    let bad = || {
        GxtbError::InvalidInput(format!(
            "invalid MRSF state '{label}' (expected S<k> or T<k>, 0-based within the \
             channel: S0 is the lowest singlet)"
        ))
    };
    let mut chars = label.chars();
    let channel = match chars.next() {
        Some('S') | Some('s') => MrsfChannel::Singlet,
        Some('T') | Some('t') => MrsfChannel::Triplet,
        _ => return Err(bad()),
    };
    let root: usize = chars.as_str().parse().map_err(|_| bad())?;
    Ok((channel, root))
}

/// The molecule MRSF builds its reference on (theory §31.1): the high-spin
/// `M_s = 1` ROKS TRIPLET of the input's own atoms, charge and electron
/// count. MRSF describes the singlets and triplets of that electron count
/// by spin flip from it, so a SINGLET input (closed shell or not) is mapped
/// onto the triplet — same atoms, same charge, same `N` — and its ground
/// state is the `S0` root, not the RHF. A triplet input is used as it is.
///
/// Nothing else is reachable: the states are the `M_s = 0` singlets and
/// triplets of the two-open-shell reference. An odd electron count has no
/// such reference (doublets and quartets are outside MRSF: from a quartet,
/// `M_s = +1/2` is one flip away from `M_s = +3/2` but not from `−3/2`, so
/// the mixed-reference construction does not exist there), and a quintet or
/// higher reference (`n_O ≥ 4`) is refused by name.
///
/// # Errors
/// Those multiplicities, and a singlet with fewer than two electrons.
pub fn mrsf_reference_molecule(
    molecule: &crate::molecule::Molecule,
) -> Result<crate::molecule::Molecule> {
    match molecule.spin_multiplicity() {
        3 => Ok(molecule.clone()),
        1 => crate::molecule::Molecule::with_charge_and_multiplicity(
            molecule.atoms().to_vec(),
            molecule.total_charge(),
            3,
        )
        .map(|triplet| match molecule.cell() {
            Some(cell) => triplet.with_cell(cell.clone()),
            None => triplet,
        })
        .map_err(|error| {
            GxtbError::InvalidInput(format!(
                "MRSF maps a singlet onto the M_s = 1 ROKS triplet of the same electron count, \
                 and this singlet has none: {error}"
            ))
        }),
        m if m % 2 == 1 => Err(GxtbError::NotImplemented {
            feature: format!(
                "MRSF on a multiplicity-{m} reference (n_O = {}): MRSF produces the singlets \
                 and triplets of a two-open-shell reference",
                m - 1
            ),
            stage: "MRSF-TDA (n_O = 2 only)".to_string(),
        }),
        m => Err(GxtbError::InvalidInput(format!(
            "MRSF starts from a ROKS TRIPLET of the same electron count (a singlet input is \
             mapped onto it); a multiplicity-{m} molecule has an ODD electron count and no \
             triplet: doublets and quartets are outside MRSF (theory §31.1)"
        ))),
    }
}

/// The scope every MRSF stage shares: a molecule or a Γ-point cell (one cell of
/// the torus, so the excitation is that of the cell as given), the integer
/// ROKS triplet (`kT = 0`), no divide and conquer, no finite magnetic field. A
/// uniform electric field, a solvent (at equilibrium with the REFERENCE
/// density) and NN shifts are in the reference functional and reach the states
/// through its Focks. Returns the molecule the reference is built on
/// ([`mrsf_reference_molecule`]: a singlet input becomes the triplet of the
/// same electron count).
///
/// # Errors
/// The refusals above and those of [`mrsf_reference_molecule`].
pub(crate) fn mrsf_scope(
    molecule: &crate::molecule::Molecule,
    options: &crate::integrals::GeneratedScfOptions,
) -> Result<crate::molecule::Molecule> {
    let refuse = |what: &str| -> Result<crate::molecule::Molecule> {
        Err(GxtbError::NotImplemented {
            feature: format!("MRSF {what}"),
            stage: "MRSF (theory §31: molecules and Γ-point cells)".to_string(),
        })
    };
    if options.kpoint_grid.is_some_and(|grid| grid != [1; 3]) {
        return refuse("on a k mesh (a supercell at Γ holds the same states)");
    }
    if options.scf.dc.is_some() {
        return refuse("under divide and conquer");
    }
    if options.magnetic_field.is_some() {
        return refuse("in a finite magnetic field (its orbitals are complex)");
    }
    if options.scf.resolved_electronic_kt() > 0.0 {
        return Err(GxtbError::NotImplemented {
            feature: "MRSF on a smeared ROKS reference (MRSF needs the integer C | O | V \
                      partition, §31.2a)"
                .to_string(),
            stage: "MRSF-TDA".to_string(),
        });
    }
    mrsf_reference_molecule(molecule)
}

/// MRSF-TDA energies of `molecule` on its ROKS triplet (theory §31.4–§31.8,
/// MRSF-TDA): singlets and triplets, with `⟨Ŝ²⟩`, the dominant configurations,
/// and `ω` with and without the antisymmetric exchange.
///
/// # Errors
/// A k mesh, divide and conquer or a finite magnetic field, a multiplicity
/// other than 3 (`n_O = 2`; quintets are refused by name), smearing (the
/// reference needs the integer `C | O | V` partition); a ROKS reference
/// that does not converge; anything the kernel or the solver returns.
pub fn mrsf_states(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    request: &MrsfRequest,
) -> Result<MrsfReport> {
    let input_multiplicity = molecule.spin_multiplicity();
    // A singlet input runs on the triplet of the same electron count (§31.1).
    let reference_molecule = mrsf_scope(molecule, options)?;
    let molecule = &reference_molecule;
    let (generated, reference) = crate::integrals::restricted_open_shell_reference(
        calculator,
        molecule,
        options,
        request.reference_tolerance,
        crate::integrals::RoksDriver::Both,
    )?;
    if !reference.converged {
        return Err(GxtbError::InvalidInput(format!(
            "MRSF: the ROKS reference did not converge (max |g| {:.3e} after {} cycles)",
            reference.gradient_max, reference.cycles
        )));
    }
    let mut messages = Vec::new();
    if input_multiplicity == 1 {
        messages.push(format!(
            "MODEL [mrsf] the input is a SINGLET: its states are computed by spin flip from the \
             M_s = 1 ROKS triplet of the same {} electrons (E_ROKS = {:.10} Eh); its ground state \
             is S0, not the RHF, and the triplets are those of the same molecule",
            reference.n_closed * 2 + reference.n_open,
            reference.energy_electronic
        ));
    }
    let kernel = SfKernel::new(
        &generated.scc_potential,
        &reference.alpha_density,
        &reference.beta_density,
        request.kernel,
    )?;
    let c = reference.coefficients.clone();
    let ct = c.transpose();
    let fa = ct.mul(&reference.alpha_fock)?.mul(&c)?;
    let fb = ct.mul(&reference.beta_fock)?.mul(&c)?;
    let full = MrsfOperator::new(
        &kernel,
        c.clone(),
        reference.n_closed,
        fa.clone(),
        fb.clone(),
        request.coupling,
        true,
    )?;
    let symmetric_only = MrsfOperator::new(
        &kernel,
        c,
        reference.n_closed,
        fa,
        fb,
        request.coupling,
        false,
    )?;
    // The position operator is not defined on a torus: a cell reports no
    // transition dipoles.
    let dipole_mo: Option<Vec<Matrix>> = if molecule.cell().is_some() {
        None
    } else {
        Some(
            crate::response::dipole::ao_dipole_matrices(&generated.scc_potential)?
                .iter()
                .map(|d| -> Result<Matrix> { ct.mul(d)?.mul(&reference.coefficients) })
                .collect::<Result<Vec<Matrix>>>()?,
        )
    };
    let mut states = Vec::new();
    let mut converged = true;
    for channel in [MrsfChannel::Singlet, MrsfChannel::Triplet] {
        let solved = full.lowest(channel, request.n_states, request.tolerance)?;
        let without = symmetric_only.lowest(channel, request.n_states, request.tolerance)?;
        converged &= solved.converged && without.converged;
        for (root, (omega, vector)) in solved
            .eigenvalues
            .iter()
            .zip(solved.eigenvectors.iter())
            .enumerate()
        {
            let (transition_dipole, oscillator_strength) = if channel == MrsfChannel::Singlet
                && root > 0
                && let Some(dipole_mo) = &dipole_mo
            {
                let density = full.transition_density(channel, &solved.eigenvectors[0], vector)?;
                let mut mu = [0.0; 3];
                for (axis, d) in dipole_mo.iter().enumerate() {
                    mu[axis] = frobenius(d, &density[0]) + frobenius(d, &density[1]);
                }
                let strength = 2.0 / 3.0
                    * (omega - solved.eigenvalues[0])
                    * mu.iter().map(|v| v * v).sum::<f64>();
                (Some(mu), Some(strength))
            } else {
                (None, None)
            };
            states.push(MrsfState {
                channel,
                root,
                omega: *omega,
                energy_electronic: reference.energy_electronic + omega,
                spin_squared: full.spin_expectation(channel, vector),
                omega_without_antisymmetric_exchange: without
                    .eigenvalues
                    .get(root)
                    .copied()
                    .unwrap_or(f64::NAN),
                dominant: full.dominant(channel, vector, 3),
                transition_dipole,
                oscillator_strength,
            });
        }
        if channel == MrsfChannel::Triplet
            && let Some(&lowest) = solved.eigenvalues.first()
        {
            messages.push(format!(
                "MODEL [mrsf] the lowest triplet root is {lowest:+.3e} Eh relative to the ROKS \
                 triplet: T0 = S⁻T+ has Rayleigh quotient 0 in this channel (theory §31.6), so \
                 this is <= 0 variationally; it is measured, not set to 0"
            ));
        }
    }
    states.sort_by(|a, b| a.energy_electronic.total_cmp(&b.energy_electronic));
    let goldstone = if request.kernel == super::kernel::SfKernelMode::Covariant {
        Some(full.goldstone_residual()?)
    } else {
        None
    };
    Ok(MrsfReport {
        reference,
        input_multiplicity,
        states,
        goldstone,
        converged,
        messages,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// A two-body operator with ONLY the symmetries of the g-xTB spin-flip
    /// kernel: pair swap and simultaneous in-pair reversal,
    /// `(pq|rs) = (rs|pq) = (qp|sr) = (sr|qp)`, no in-pair swap — so every
    /// formula is fixed in its index ORIENTATION (theory §31, the toy).
    struct Toy {
        n: usize,
        h: Vec<f64>,
        eri: Vec<f64>,
    }

    impl Toy {
        fn new(n: usize, seed: u64) -> Self {
            let mut state = seed;
            let mut next = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
            };
            let mut h = vec![0.0; n * n];
            for p in 0..n {
                for q in 0..=p {
                    let v = next();
                    h[p * n + q] = v;
                    h[q * n + p] = v;
                }
            }
            let mut g = vec![0.0; n * n * n * n];
            for v in g.iter_mut() {
                *v = 0.6 * next();
            }
            let at = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
            let mut eri = vec![0.0; n * n * n * n];
            for p in 0..n {
                for q in 0..n {
                    for r in 0..n {
                        for s in 0..n {
                            eri[at(p, q, r, s)] = 0.25
                                * (g[at(p, q, r, s)]
                                    + g[at(r, s, p, q)]
                                    + g[at(q, p, s, r)]
                                    + g[at(s, r, q, p)]);
                        }
                    }
                }
            }
            Self { n, h, eri }
        }

        fn eri(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
            self.eri[((p * self.n + q) * self.n + r) * self.n + s]
        }

        /// The ROHF-shaped Focks of `T+` (α occupied `C ∪ O`, β `C`).
        fn focks(&self, n_c: usize) -> (Matrix, Matrix) {
            let n = self.n;
            let mut fa = Matrix::zeros(n, n);
            let mut fb = Matrix::zeros(n, n);
            for p in 0..n {
                for q in 0..n {
                    let mut a = self.h[p * n + q];
                    let mut b = self.h[p * n + q];
                    for k in 0..n_c + 2 {
                        a += self.eri(p, q, k, k) - self.eri(p, k, k, q);
                        b += self.eri(p, q, k, k);
                    }
                    for k in 0..n_c {
                        b += self.eri(p, q, k, k) - self.eri(p, k, k, q);
                        a += self.eri(p, q, k, k);
                    }
                    fa[(p, q)] = a;
                    fb[(p, q)] = b;
                }
            }
            (fa, fb)
        }
    }

    impl SpinFlipKernelMap for Toy {
        /// `δF_{qp} = −Σ_{sr} (qs|rp) D_{sr}`, the spinor mean field of the toy.
        fn apply(&self, d: &Matrix) -> Result<Matrix> {
            let n = self.n;
            let mut out = Matrix::zeros(n, n);
            for q in 0..n {
                for p in 0..n {
                    let mut v = 0.0;
                    for s in 0..n {
                        for r in 0..n {
                            v -= self.eri(q, s, r, p) * d[(s, r)];
                        }
                    }
                    out[(q, p)] = v;
                }
            }
            Ok(out)
        }
    }

    type State = BTreeMap<u64, f64>;

    fn so(p: usize, spin: usize) -> u32 {
        (2 * p + spin) as u32
    }

    fn create(k: u32, state: &State) -> State {
        let mut out = State::new();
        for (&det, &c) in state {
            if det >> k & 1 == 1 {
                continue;
            }
            let sign = if (det & ((1u64 << k) - 1)).count_ones() % 2 == 1 {
                -1.0
            } else {
                1.0
            };
            *out.entry(det | 1u64 << k).or_insert(0.0) += sign * c;
        }
        out
    }

    fn annihilate(k: u32, state: &State) -> State {
        let mut out = State::new();
        for (&det, &c) in state {
            if det >> k & 1 == 0 {
                continue;
            }
            let sign = if (det & ((1u64 << k) - 1)).count_ones() % 2 == 1 {
                -1.0
            } else {
                1.0
            };
            *out.entry(det & !(1u64 << k)).or_insert(0.0) += sign * c;
        }
        out
    }

    fn add(target: &mut State, other: &State, factor: f64) {
        for (&det, &c) in other {
            *target.entry(det).or_insert(0.0) += factor * c;
        }
    }

    fn dot(a: &State, b: &State) -> f64 {
        a.iter()
            .map(|(det, c)| c * b.get(det).copied().unwrap_or(0.0))
            .sum()
    }

    /// `Ŝ² = Ŝ₋Ŝ₊ + Ŝ_z(Ŝ_z + 1)` on an `M_s = 0` state: `Ŝ₋Ŝ₊`, with
    /// `Ŝ₊ = Σ_p a†_{pα} a_{pβ}` and `Ŝ₋ = Σ_p a†_{pβ} a_{pα}`.
    fn apply_s2(n: usize, state: &State) -> State {
        let mut raised = State::new();
        for p in 0..n {
            add(
                &mut raised,
                &create(so(p, 0), &annihilate(so(p, 1), state)),
                1.0,
            );
        }
        let mut out = State::new();
        for p in 0..n {
            add(
                &mut out,
                &create(so(p, 1), &annihilate(so(p, 0), &raised)),
                1.0,
            );
        }
        out
    }

    fn apply_h(toy: &Toy, state: &State) -> State {
        let n = toy.n;
        let mut out = State::new();
        for p in 0..n {
            for q in 0..n {
                for s in 0..2 {
                    let t = create(so(p, s), &annihilate(so(q, s), state));
                    add(&mut out, &t, toy.h[p * n + q]);
                }
            }
        }
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let v = 0.5 * toy.eri(p, q, r, s);
                        for s1 in 0..2 {
                            for s2 in 0..2 {
                                let t = annihilate(so(q, s1), state);
                                if t.is_empty() {
                                    continue;
                                }
                                let t = annihilate(so(s, s2), &t);
                                if t.is_empty() {
                                    continue;
                                }
                                let t = create(so(r, s2), &t);
                                if t.is_empty() {
                                    continue;
                                }
                                let t = create(so(p, s1), &t);
                                add(&mut out, &t, v);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// One toy size: the operator's `A⁺`, `U` and both channel matrices in
    /// both couplings against the brute-force determinant CI.
    fn toy_gate(n_c: usize, n_v: usize, seed: u64) {
        let n = n_c + 2 + n_v;
        let toy = Toy::new(n, seed);
        let (fa, fb) = toy.focks(n_c);
        let identity = Matrix::identity(n);
        let (x, y) = (n_c, n_c + 1);
        // References.
        let mut core: State = BTreeMap::from([(0u64, 1.0)]);
        for i in (0..n_c).rev() {
            core = create(so(i, 0), &create(so(i, 1), &core));
        }
        let t_plus = create(so(x, 0), &create(so(y, 0), &core));
        let t_minus = create(so(x, 1), &create(so(y, 1), &core));
        let energy_plus = dot(&t_plus, &apply_h(&toy, &t_plus));
        let plus = |p: usize, q: usize| create(so(q, 1), &annihilate(so(p, 0), &t_plus));
        let minus = |p: usize, q: usize| create(so(q, 0), &annihilate(so(p, 1), &t_minus));

        for coupling in [MrsfCoupling::Published, MrsfCoupling::UnionCi] {
            let op = MrsfOperator::new(
                &toy,
                identity.clone(),
                n_c,
                fa.clone(),
                fb.clone(),
                coupling,
                true,
            )
            .expect("operator");
            // (a) A⁺ elementwise.
            let mut worst_a = 0.0_f64;
            let nv = n - n_c;
            let no = n_c + 2;
            for q in n_c..n {
                for p in 0..no {
                    let mut e = Matrix::zeros(nv, no);
                    e[(q - n_c, p)] = 1.0;
                    let column = op.a_plus(&e).expect("A+");
                    let ket = apply_h(&toy, &plus(p, q));
                    for s in n_c..n {
                        for r in 0..no {
                            let ci = dot(&plus(r, s), &ket)
                                - if (r, s) == (p, q) { energy_plus } else { 0.0 };
                            worst_a = worst_a.max((ci - column[(s - n_c, r)]).abs());
                        }
                    }
                }
            }
            // (b) U elementwise (C→O and O→V pairs, the − partner of the same pair).
            let mut worst_u = 0.0_f64;
            for (col, &k2) in op.paired.iter().enumerate() {
                let (q2, p2) = op.non_oo[k2];
                let ket = apply_h(&toy, &minus(p2, q2));
                for (row, &k1) in op.paired.iter().enumerate() {
                    let (q1, p1) = op.non_oo[k1];
                    let ci = dot(&plus(p1, q1), &ket);
                    worst_u = worst_u.max((ci - op.u[(row, col)]).abs());
                }
            }
            // (c) the channel matrices against the union-space CI per Θ sector.
            let mut worst_channel = [0.0_f64; 2];
            let mut worst_transition = [0.0_f64; 2];
            let mut worst_spin = [0.0_f64; 2];
            let mut channel_bases: Vec<Vec<State>> = Vec::new();
            for (index, channel) in [MrsfChannel::Singlet, MrsfChannel::Triplet]
                .into_iter()
                .enumerate()
            {
                let sign = match channel {
                    MrsfChannel::Singlet => -1.0,
                    MrsfChannel::Triplet => 1.0,
                };
                let h = std::f64::consts::FRAC_1_SQRT_2;
                let mut basis: Vec<State> = Vec::new();
                for &(q, p) in &op.non_oo {
                    let mut state = State::new();
                    add(&mut state, &plus(p, q), h);
                    add(&mut state, &minus(p, q), sign * h);
                    basis.push(state);
                }
                for vector in op.oo_vectors(channel) {
                    let mut state = State::new();
                    for ((q, p), w) in vector {
                        add(&mut state, &plus(p, q), w);
                    }
                    basis.push(state);
                }
                let dim = basis.len();
                let mut ci = Matrix::zeros(dim, dim);
                for (c_index, ket) in basis.iter().enumerate() {
                    let applied = apply_h(&toy, ket);
                    for (r_index, bra) in basis.iter().enumerate() {
                        let norm = dot(bra, ket);
                        ci[(r_index, c_index)] = dot(bra, &applied) - energy_plus * norm;
                    }
                }
                let mrsf = op.dense(channel).expect("dense");
                let n_non = op.non_oo.len();
                let mut worst = 0.0_f64;
                for r in 0..dim {
                    for c in 0..dim {
                        let mut reference = ci[(r, c)];
                        let cross = (r < n_non) != (c < n_non);
                        if cross && coupling == MrsfCoupling::Published {
                            // Eq. (11): the A⁺ projection, 1/√2 of the union CI.
                            reference *= h;
                        }
                        worst = worst.max((mrsf[(r, c)] - reference).abs());
                    }
                }
                worst_channel[index] = worst;
                // (e) ⟨Ŝ²⟩: the reported expectation is the quadratic form
                // `2·Σ_{C→V} v²` (singlet) or 2 (triplet), i.e. a diagonal Ŝ²
                // in the channel basis. The exact Ŝ² of the determinants must
                // be that diagonal — off-diagonal elements included, so the
                // formula is exact for every vector, not only for basis
                // states. Ŝ² does not depend on the Hamiltonian: the toy
                // sizes cover every block type of any molecule.
                let mut worst_s2 = 0.0_f64;
                for (c_index, ket) in basis.iter().enumerate() {
                    let applied = apply_s2(n, ket);
                    for (r_index, bra) in basis.iter().enumerate() {
                        let expected = if r_index == c_index {
                            let mut unit = vec![0.0; dim];
                            unit[c_index] = 1.0;
                            op.spin_expectation(channel, &unit)
                        } else {
                            0.0
                        };
                        worst_s2 = worst_s2.max((dot(bra, &applied) - expected).abs());
                    }
                }
                worst_spin[index] = worst_s2;
                channel_bases.push(basis.clone());
                // (d) MRSF transition dipoles: the one-body transition elements of a random
                // symmetric operator against the same CI basis.
                let one = Toy::new(n, seed + 101);
                let apply_one = |state: &State| -> State {
                    let mut out = State::new();
                    for p in 0..n {
                        for q in 0..n {
                            for s in 0..2 {
                                let t = create(so(p, s), &annihilate(so(q, s), state));
                                add(&mut out, &t, one.h[p * n + q]);
                            }
                        }
                    }
                    out
                };
                let o_mo = Matrix::from_vec(n, n, one.h.clone()).expect("o");
                let reference_value = dot(&t_plus, &apply_one(&t_plus));
                let mut worst_one = 0.0_f64;
                for (c_index, ket) in basis.iter().enumerate() {
                    let applied = apply_one(ket);
                    let mut e_c = vec![0.0; dim];
                    e_c[c_index] = 1.0;
                    for (r_index, bra) in basis.iter().enumerate() {
                        let mut e_r = vec![0.0; dim];
                        e_r[r_index] = 1.0;
                        let mut expected = dot(bra, &applied) - reference_value * dot(bra, ket);
                        let cross = (r_index < n_non) != (c_index < n_non);
                        if cross && coupling == MrsfCoupling::Published {
                            expected *= h;
                        }
                        let density = op.transition_density(channel, &e_r, &e_c).expect("density");
                        let value = frobenius(&o_mo, &density[0]) + frobenius(&o_mo, &density[1]);
                        worst_one = worst_one.max((value - expected).abs());
                    }
                }
                worst_transition[index] = worst_one;
            }
            // (f) the channels do not couple: neither H nor Ŝ² connects a
            // singlet-channel state with a triplet-channel one (the Θ
            // separation the channel matrices assume).
            let mut worst_cross = 0.0_f64;
            for ket in &channel_bases[1] {
                let (h_ket, s2_ket) = (apply_h(&toy, ket), apply_s2(n, ket));
                for bra in &channel_bases[0] {
                    worst_cross = worst_cross
                        .max((dot(bra, &h_ket) - energy_plus * dot(bra, ket)).abs())
                        .max(dot(bra, &s2_ket).abs());
                }
            }
            eprintln!(
                "MRSF toy (C,O,V) = ({n_c},2,{n_v}) {coupling:?}: A+ {worst_a:.2e}, U {worst_u:.2e}, \
                 U asymmetry {:.2e}; singlet channel vs CI {:.2e}, triplet {:.2e}; one-body \
                 transition elements {:.2e} / {:.2e}; exact S^2 vs the reported form {:.2e} / \
                 {:.2e}; singlet-triplet coupling (H, S^2) {worst_cross:.2e}",
                op.pairing_asymmetry(),
                worst_channel[0],
                worst_channel[1],
                worst_transition[0],
                worst_transition[1],
                worst_spin[0],
                worst_spin[1]
            );
            assert!(
                worst_spin[0] <= 1.0e-12 && worst_spin[1] <= 1.0e-12,
                "<S^2>"
            );
            assert!(worst_cross <= 1.0e-12, "the channels couple");
            assert!(
                worst_transition[0] <= 1.0e-12 && worst_transition[1] <= 1.0e-12,
                "MRSF transition dipoles transition densities"
            );
            assert!(worst_a <= 1.0e-12, "A+");
            assert!(worst_u <= 1.0e-12, "U");
            assert!(op.pairing_asymmetry() <= 1.0e-12, "U symmetric");
            assert!(
                worst_channel[0] <= 1.0e-12 && worst_channel[1] <= 1.0e-12,
                "channels"
            );
        }
    }

    /// Gate (§31.13 toy CI), at the two sizes of review point 4.
    #[test]
    fn the_mrsf_matrices_are_the_union_space_ci_of_a_toy_two_body_operator() {
        toy_gate(2, 2, 11);
        toy_gate(3, 4, 29);
    }

    fn twisted_ethylene() -> crate::molecule::Molecule {
        use crate::molecule::{Atom, Molecule};
        let a = 1.8897261246257702;
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 1.40 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.92 * a, 0.0, -0.56 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.92 * a, 0.0, -0.56 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.92 * a, 1.96 * a],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -0.92 * a, 1.96 * a],
                },
            ],
            0,
            3,
        )
        .expect("ethylene")
    }

    /// An orthogonal matrix acting inside the blocks `[0, n_c)`, `[n_c,
    /// n_c + 2)`, `[n_c + 2, n)` (Gram–Schmidt of a random block).
    fn block_rotation(n: usize, n_c: usize, seed: u64) -> Matrix {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut r = Matrix::zeros(n, n);
        for (start, end) in [(0, n_c), (n_c, n_c + 2), (n_c + 2, n)] {
            let size = end - start;
            let mut vectors: Vec<Vec<f64>> = Vec::new();
            for k in 0..size {
                let mut v: Vec<f64> = (0..size)
                    .map(|j| if j == k { 1.0 } else { 0.0 } + 0.4 * next())
                    .collect();
                for u in &vectors {
                    let overlap: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
                    for (a, b) in v.iter_mut().zip(u) {
                        *a -= overlap * b;
                    }
                }
                let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
                for a in v.iter_mut() {
                    *a /= norm;
                }
                vectors.push(v);
            }
            for (k, v) in vectors.iter().enumerate() {
                for (j, value) in v.iter().enumerate() {
                    r[(start + j, start + k)] = *value;
                }
            }
        }
        r
    }

    /// Gates of §31.13 on a real ROKS triplet (twisted ethylene, covariant
    /// kernel, both couplings): Davidson = dense diagonalization to 1e-10;
    /// the Goldstone identity of §31.6 to 1e-10 of its scale, with the C→V
    /// block `(F̃^α − F̃^β)_VC` as the non-vacuous part; the channel spectra
    /// invariant under C-C / O-O / V-V rotations to 1e-10; the energy table.
    #[test]
    fn mrsf_on_a_real_roks_triplet_is_solved_invariant_and_goldstone_exact() {
        let calculator = crate::calculator::GxtbCalculator::new(
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let mut options = crate::integrals::GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        let molecule = twisted_ethylene();
        let (generated, reference) = crate::integrals::restricted_open_shell_reference(
            &calculator,
            &molecule,
            &options,
            1.0e-9,
            crate::integrals::RoksDriver::Both,
        )
        .expect("ROKS");
        let kernel = SfKernel::new(
            &generated.scc_potential,
            &reference.alpha_density,
            &reference.beta_density,
            super::super::kernel::SfKernelMode::Covariant,
        )
        .expect("kernel");
        let c = reference.coefficients.clone();
        let mo = |f: &Matrix, c: &Matrix| c.transpose().mul(f).expect("F").mul(c).expect("F");
        let n = c.ncols();
        let rotation = block_rotation(n, reference.n_closed, 3);
        let rotated_c = c.mul(&rotation).expect("rotated");
        for coupling in [MrsfCoupling::Published, MrsfCoupling::UnionCi] {
            let op = MrsfOperator::new(
                &kernel,
                c.clone(),
                reference.n_closed,
                mo(&reference.alpha_fock, &c),
                mo(&reference.beta_fock, &c),
                coupling,
                true,
            )
            .expect("operator");
            let rotated = MrsfOperator::new(
                &kernel,
                rotated_c.clone(),
                reference.n_closed,
                mo(&reference.alpha_fock, &rotated_c),
                mo(&reference.beta_fock, &rotated_c),
                coupling,
                true,
            )
            .expect("rotated operator");
            let (goldstone, goldstone_scale) = op.goldstone_residual().expect("Goldstone");
            eprintln!(
                "MRSF {coupling:?}: Goldstone |A+X_G - rhs| {goldstone:.3e} on \
                 {goldstone_scale:.3e}; U asymmetry {:.3e}",
                op.pairing_asymmetry()
            );
            assert!(
                goldstone_scale > 1.0e-4,
                "vacuous Goldstone right-hand side"
            );
            assert!(goldstone <= 1.0e-10 * goldstone_scale.max(1.0), "Goldstone");
            for channel in [MrsfChannel::Singlet, MrsfChannel::Triplet] {
                let dense = op.dense(channel).expect("dense");
                let dim = dense.nrows();
                let mut asymmetry = 0.0_f64;
                for r in 0..dim {
                    for s in 0..dim {
                        asymmetry = asymmetry.max((dense[(r, s)] - dense[(s, r)]).abs());
                    }
                }
                let identity = Matrix::identity(dim);
                let eigen = crate::scf::GeneralizedEigenContext::new(&identity)
                    .expect("I")
                    .eigen(&dense)
                    .expect("eigen");
                let rotated_eigen = crate::scf::GeneralizedEigenContext::new(&identity)
                    .expect("I")
                    .eigen(&rotated.dense(channel).expect("dense"))
                    .expect("eigen");
                let solved = op.lowest(channel, 4, 1.0e-8).expect("Davidson");
                let davidson = solved
                    .eigenvalues
                    .iter()
                    .zip(eigen.values.iter())
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                let invariance = eigen
                    .values
                    .iter()
                    .zip(rotated_eigen.values.iter())
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                eprintln!(
                    "  {channel:?} (dim {dim}): lowest {:+.10} {:+.10} {:+.10}; |Davidson - dense| \
                     {davidson:.3e}; rotation invariance {invariance:.3e}; matrix asymmetry \
                     {asymmetry:.3e}; {} matvecs",
                    eigen.values[0], eigen.values[1], eigen.values[2], solved.matvec_count
                );
                let mut expansion_error = 0.0_f64;
                for (omega, vector) in solved.eigenvalues.iter().zip(solved.eigenvectors.iter()) {
                    let value = op
                        .energy_expansion(channel, vector)
                        .expect("expansion")
                        .value(op.coefficients(), op.mo_focks(), &kernel)
                        .expect("value");
                    expansion_error = expansion_error.max((value - omega).abs());
                }
                eprintln!("  {channel:?}: |expansion - omega| {expansion_error:.3e}");
                assert!(
                    expansion_error <= 1.0e-10,
                    "{channel:?}: the expansion is not omega"
                );
                assert!(
                    asymmetry <= 1.0e-10,
                    "{channel:?}: the channel matrix is not symmetric"
                );
                assert!(davidson <= 1.0e-10, "{channel:?}: Davidson");
                assert!(invariance <= 1.0e-10, "{channel:?}: invariance");
            }
        }
        let report = mrsf_states(&calculator, &molecule, &options, &MrsfRequest::default())
            .expect("MRSF states");
        eprintln!(
            "MRSF twisted ethylene: E_ROKS {:.10} (E_UHF {:.10}); converged {}",
            report.reference.energy_electronic,
            report.reference.uhf_energy_electronic,
            report.converged
        );
        for state in &report.states {
            eprintln!(
                "  {:?}{} omega {:+.6} Eh ({:+.4} eV), <S^2> {:.4}, without antisymmetric \
                 exchange {:+.6}",
                state.channel,
                state.root,
                state.omega,
                state.omega * 27.211386245988,
                state.spin_squared,
                state.omega_without_antisymmetric_exchange
            );
        }
        for message in &report.messages {
            eprintln!("  {message}");
        }
        assert!(report.converged);
    }
}
