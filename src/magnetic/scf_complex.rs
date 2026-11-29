// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The COMPLEX-ARITHMETIC layer of the finite-`B` Hamiltonian: a `c64`
//! Hermitian density, the London-phased exchange and ACP blocks, and the
//! self-consistent field that closes on them (design §8.2 (iii)'s
//! `scf_complex.rs`).
//!
//! # Why a separate SCF exists at all
//!
//! At finite `B` the London phase makes every two-centre block COMPLEX, so
//! the Fock is complex Hermitian and the density is complex Hermitian. The
//! production driver (`integrals::run_generated_density_mixed_scf`)
//! is real-symmetric throughout — from `generalized_symmetric_eigen` to the
//! `Matrix::symmetrize` calls — so a finite-`B` state cannot be represented
//! in it. This module is the `c64` sibling, built on
//! [`crate::periodic::complex::generalized_hermitian_eigen`].
//!
//! # What is reused, EXACTLY, and why that matters
//!
//! Nothing here re-derives a g-xTB term. Two structural facts (proved in
//! [`crate::magnetic::field`], the `P_eff` theorem) let the whole SCC stack
//! be reused unchanged:
//!
//! 1. every block the model builds as `(real pair function) ∘ (overlap-type
//!    integral)` picks up the SAME scalar pair phase, so its contraction with
//!    a complex Hermitian `P` equals the PRODUCTION real contraction with the
//!    real symmetric `P_eff = Re(P ∘ Θ̄)`;
//! 2. the two families that are NOT pair-local — the exchange stage's
//!    `S·P·S` chains and the ACP projector's three-centre sum — genuinely
//!    need complex arithmetic, and they are the only two rebuilt here.
//!
//! The rebuilt pair is a TRANSLITERATION of
//! [`crate::formula::fock::kfock_unified_with_adjoint`] and
//! [`crate::formula::acp::acp_hamiltonian_weighted`], call for call and in
//! the same order, with `ᵀ → †` on every transposed read (theory §15.8
//! (15.13)). At `B = 0` the imaginary channel is identically zero and the
//! real channel is the production call sequence, so the reduction is
//! BIT-IDENTICAL rather than approximate — which is what the zero-field gate
//! in [`crate::magnetic::field`] measures.
//!
//! # Status
//!
//! PRODUCTION-shaped but NOT wired into the main SCF driver: the finite-`B`
//! state is reachable only through [`crate::magnetic::field`]'s entry point,
//! because adding a `magnetic_field` option to `GeneratedScfOptions` and a
//! complex branch to the shared driver touches files outside this module.
//! Everything it returns carries `converged`, the residual and the warning
//! list (design §2.2).

use faer::{Mat, c64};

use crate::error::{GxtbError, Result};
use crate::formula::fock::{
    atom_hadamard_add, fx_d_probe_scales, onsite_fx_hadamard_add, onsite_fx_hadamard_x_adjoint_add,
    onsite_fx_symv, onsite_fx_symv_lambda_adjoint_add, onsite_fx_symv_x_adjoint_add,
    onsite_ri_hadamard_add, sameshell_ri_factor, shell_hadamard_add, shell_l,
};
use crate::integrals::{GeneratedSccPotential, UnifiedExchangeKernelInputs};
use crate::matrix::Matrix;
use crate::periodic::complex::ComplexMetric;

/// A complex matrix held as two real [`Matrix`] channels.
///
/// Deliberately NOT `faer::Mat<c64>`: every production kernel this module
/// reuses takes `&Matrix`, and holding the channels separately lets the real
/// channel be handed to those kernels UNTOUCHED. That is the mechanism behind
/// the zero-field bit-identity — at `B = 0` the imaginary channel is exactly
/// zero and the real channel is the production argument itself.
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexMatrix {
    /// Real part.
    pub re: Matrix,
    /// Imaginary part.
    pub im: Matrix,
}

impl ComplexMatrix {
    /// A zero matrix of the given shape.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            re: Matrix::zeros(nrows, ncols),
            im: Matrix::zeros(nrows, ncols),
        }
    }

    /// A real matrix promoted to complex (imaginary channel exactly zero).
    pub fn from_real(re: Matrix) -> Self {
        let (rows, cols) = (re.nrows(), re.ncols());
        Self {
            re,
            im: Matrix::zeros(rows, cols),
        }
    }

    /// Row count.
    pub fn nrows(&self) -> usize {
        self.re.nrows()
    }

    /// Column count.
    pub fn ncols(&self) -> usize {
        self.re.ncols()
    }

    /// `self * rhs`, as the four real products
    /// `(A_R B_R − A_I B_I) + i (A_R B_I + A_I B_R)`.
    ///
    /// Written without a "the imaginary channel is zero" shortcut on purpose:
    /// `x − 0.0` and `0.0 + 0.0` are bit-preserving, so the zero-field path
    /// reduces to the production `Matrix::mul` result WITHOUT a branch that
    /// could drift from the general path.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        let re = self.re.mul(&rhs.re)?.sub(&self.im.mul(&rhs.im)?)?;
        let mut im = self.re.mul(&rhs.im)?;
        im.add_assign(&self.im.mul(&rhs.re)?)?;
        Ok(Self { re, im })
    }

    /// `self += rhs`.
    pub fn add_assign(&mut self, rhs: &Self) -> Result<()> {
        self.re.add_assign(&rhs.re)?;
        self.im.add_assign(&rhs.im)
    }

    /// `self * scale` for a REAL scale.
    pub fn scaled(&self, scale: f64) -> Self {
        Self {
            re: self.re.scaled(scale),
            im: self.im.scaled(scale),
        }
    }

    /// The conjugate transpose `self†`.
    pub fn adjoint(&self) -> Self {
        Self {
            re: self.re.transpose(),
            im: self.im.transpose().scaled(-1.0),
        }
    }

    /// `max_{μν} |X_μν − (X†)_μν|` — the Hermiticity defect, MEASURED so a
    /// caller can assert on it (design §8.1 N3: assert, never symmetrize).
    pub fn hermiticity_defect(&self) -> f64 {
        let mut worst = 0.0_f64;
        for r in 0..self.nrows() {
            for c in 0..self.ncols() {
                let dre = self.re[(r, c)] - self.re[(c, r)];
                let dim = self.im[(r, c)] + self.im[(c, r)];
                worst = worst.max(dre.abs()).max(dim.abs());
            }
        }
        worst
    }

    /// `Re tr(self · rhs) = Re ⟨self, rhs⟩_F` — the energy pairing (equal for
    /// two Hermitian factors, which is what both sides always are here).
    ///
    /// Written as `Re Σ_k conj(a_k) b_k` over the FLAT data in the same order
    /// [`Matrix::trace_product`] folds, with the two channels accumulated
    /// separately and added last. Both choices are for the zero-field gate:
    /// with `im ≡ 0` the real channel is production's fold, digit for digit,
    /// and the imaginary channel adds an exact `0.0`.
    pub fn trace_product_real(&self, rhs: &Self) -> Result<f64> {
        let real = self.re.trace_product(&rhs.re)?;
        let imaginary = self.im.trace_product(&rhs.im)?;
        Ok(real + imaginary)
    }

    /// `Im ⟨self, rhs⟩_F` — zero for two Hermitian factors, kept as a
    /// measurable diagnostic rather than discarded.
    pub fn trace_product_imaginary(&self, rhs: &Self) -> Result<f64> {
        let a = self.re.trace_product(&rhs.im)?;
        let b = self.im.trace_product(&rhs.re)?;
        Ok(a - b)
    }

    /// Largest absolute entry of either channel.
    pub fn max_abs(&self) -> f64 {
        self.re.max_abs().max(self.im.max_abs())
    }

    /// The `faer` view the complex eigensolver consumes.
    pub fn to_faer(&self) -> Mat<c64> {
        Mat::from_fn(self.nrows(), self.ncols(), |i, j| {
            c64::new(self.re[(i, j)], self.im[(i, j)])
        })
    }
}

/// The ACP projector rows, London-phased for one field
/// (`u^P_μ = Θ_{Pμ} V_{Pμ}`), and their weights.
///
/// `H^ACP(B)_μν = Σ_P w_P conj(u^P_μ) u^P_ν` — the three-centre object of
/// design §8.1's "the ACP projector is phased as well". The projector centre
/// `R_P` sits in the phase, so the product `Θ_{μP} Θ_{Pν}` does NOT collapse
/// to `Θ_{μν}`; the mismatch is the flux through the triangle `(μ, P, ν)`,
/// which is exactly the physics a Peierls-type phase carries.
#[derive(Clone, Debug)]
pub struct PhasedAcpProjectors {
    /// `u^P_μ`, one row per projector function.
    pub rows: ComplexMatrix,
    /// Per-projector weights (`acp_projector_weights`, or all-ones).
    pub weights: Vec<f64>,
}

impl PhasedAcpProjectors {
    /// `H^ACP(B)_μν = Σ_P w_P conj(u^P_μ) u^P_ν`.
    ///
    /// The loop mirrors [`crate::formula::acp::acp_hamiltonian_weighted`]
    /// exactly — the same `weight == 0.0` and `left == 0.0` skips, the same
    /// accumulation order, and (this one matters) the same ASSOCIATION
    /// `(w · left) · right`. Float multiplication is not associative, so
    /// writing `w · (left · right)` instead moves the last bit and the
    /// zero-field gate catches it (it did, on the water O `s`–`p` block, by
    /// 3.3e-18).
    pub fn hamiltonian(&self) -> ComplexMatrix {
        let nao = self.rows.ncols();
        let mut out = ComplexMatrix::zeros(nao, nao);
        for projector in 0..self.rows.nrows() {
            let weight = self.weights[projector];
            if weight == 0.0 {
                continue;
            }
            for mu in 0..nao {
                let left_re = self.rows.re[(projector, mu)];
                let left_im = self.rows.im[(projector, mu)];
                if left_re == 0.0 && left_im == 0.0 {
                    continue;
                }
                // `weight * left`, hoisted exactly as production computes it.
                let weighted_re = weight * left_re;
                let weighted_im = weight * left_im;
                for nu in 0..nao {
                    let right_re = self.rows.re[(projector, nu)];
                    let right_im = self.rows.im[(projector, nu)];
                    // conj(u_mu) * u_nu, each channel accumulated on its own
                    // so the real one is production's `(w*left)*right` term
                    // by term.
                    out.re[(mu, nu)] += weighted_re * right_re;
                    out.re[(mu, nu)] += weighted_im * right_im;
                    out.im[(mu, nu)] += weighted_re * right_im;
                    out.im[(mu, nu)] -= weighted_im * right_re;
                }
            }
        }
        out
    }
}

/// The London-phased unified exchange: energy, complex Fock, and the `λ`/`RI`
/// adjoints the dynamic-OFX shell-potential channel consumes.
#[derive(Clone, Debug)]
pub struct ComplexExchange {
    /// `E_x` (real; its imaginary residual is asserted by the caller).
    pub energy: f64,
    /// `∂E_x/∂P`, complex Hermitian.
    pub fock: ComplexMatrix,
    /// `∂E_x/∂λ_ab` (shell-resolved, REAL — `E_x` is real and linear in `λ`).
    pub lambda_adjoint: Matrix,
    /// `∂E_x/∂RI_a`.
    pub ri_adjoint: Vec<f64>,
    /// The adjoints a GEOMETRY gradient needs — `Some` only when
    /// [`complex_unified_exchange_with_geometry_adjoints`] was the entry point.
    /// The SCF never asks for them, and the buffers they accumulate into are
    /// disjoint from every buffer above, so their presence cannot move an f64
    /// word of the energy, the Fock or the `λ`/`RI` adjoints.
    pub geometry: Option<ComplexExchangeGeometryAdjoints>,
}

/// The adjoints of the phased exchange with respect to the objects a NUCLEAR
/// DISPLACEMENT moves: the phased metric `S(B)`, the MFX shell kernel `γ` and
/// the BOCORR atom kernel `κ`.
///
/// # The channel convention, stated because the whole backward sweep rests on it
///
/// A real-valued `E` of a complex matrix `A` has TWO real derivatives, one per
/// channel. They are carried here as one complex matrix,
///
/// ```text
///   Ā := ∂E/∂(Re A)  +  i ∂E/∂(Im A) ,
/// ```
///
/// and under exactly that convention the complex chain rule is the REAL one
/// with `ᵀ → †`:
///
/// ```text
///   Z = X·Y   ⇒   X̄ = Z̄ · Y† ,   Ȳ = X† · Z̄ .
/// ```
///
/// (Proof, entrywise: `Z_R = X_R Y_R − X_I Y_I`, `Z_I = X_R Y_I + X_I Y_R`, so
/// `∂E/∂X_R = Z̄_R Y_Rᵀ + Z̄_I Y_Iᵀ` and `∂E/∂X_I = −Z̄_R Y_Iᵀ + Z̄_I Y_Rᵀ`;
/// adding `i` times the second to the first gives `(Z̄_R + iZ̄_I)(Y_Rᵀ − iY_Iᵀ)
/// = Z̄ Y†`.) So the backward sweep is production's, transliterated by the SAME
/// `ᵀ → †` rule the forward pass uses — not a second, independently guessed
/// derivation. `γ` and `κ` are REAL parameters, so their adjoints are real and
/// pick up BOTH channels: `∂E/∂γ = Σ (Ā_R X_R + Ā_I X_I)`.
///
/// At `B = 0` the imaginary channel is identically zero and every real channel
/// is production's own accumulation, so this reduces to
/// [`crate::formula::fock::kfock_unified_with_adjoint`]'s
/// `overlap_adjoint` / `gamma_adjoint` / `bocorr_adjoint` BITWISE.
#[derive(Clone, Debug)]
pub struct ComplexExchangeGeometryAdjoints {
    /// `∂E_x/∂(Re S(B)) + i ∂E_x/∂(Im S(B))`.
    pub overlap: ComplexMatrix,
    /// `∂E_x/∂γ_ab`, shell-resolved and REAL.
    pub gamma: Matrix,
    /// `∂E_x/∂κ_AB`, atom-resolved and REAL.
    pub bocorr: Matrix,
}

/// `y_uv += c · conj(x_vu)` and the same-shell branch of
/// [`onsite_fx_hadamard_add`], IMAGINARY channel.
///
/// The production pass reads the TRANSPOSE `x_vu`; theory §15.8 (15.13) turns
/// every such read into a CONJUGATE transpose, so the imaginary channel picks
/// up a sign the real channel does not. The two branches differ:
///
/// - `else` branch (`y_uv += c x_vu`) → `Im: −c x^I_vu`;
/// - same-shell `m ≠ m'` branch (`y_uv += r[(fac+2) x_vu − 2 x_uv]`) →
///   `Im: r[−(fac+2) x^I_vu − 2 x^I_uv]` (only the transposed read flips).
///
/// The consistency check on this assignment is not this comment: it is the
/// Hermiticity of the assembled Fock, asserted (never symmetrized) by the
/// caller. A wrong sign here makes `H(B)` non-Hermitian by an `O(B)` amount.
fn onsite_fx_hadamard_imaginary_add(
    y: &mut Matrix,
    x: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) {
    let n = ao_shell.len();
    let (fxcross, fxdiag) = fx_d_probe_scales();
    for u in 0..n {
        for v in 0..n {
            if ao_atom[u] != ao_atom[v] {
                continue;
            }
            if u != v && ao_shell[u] == ao_shell[v] {
                let r = ri[ao_shell[u]];
                let fac = sameshell_ri_factor(ao_shell, ao_shell[u]);
                y[(u, v)] += r * (-(fac + 2.0) * x[(v, u)] - 2.0 * x[(u, v)]);
            } else {
                let mut c = 0.5 * lambda[(ao_shell[u], ao_shell[v])];
                if shell_l(ao_shell, ao_shell[u]).max(shell_l(ao_shell, ao_shell[v])) >= 2 {
                    c *= if u == v { fxdiag } else { fxcross };
                }
                y[(u, v)] += -c * x[(v, u)];
            }
        }
    }
}

/// The complex form of [`onsite_fx_hadamard_add`]: real channel through the
/// PRODUCTION helper, imaginary channel through
/// [`onsite_fx_hadamard_imaginary_add`].
pub(crate) fn complex_onsite_fx_hadamard_add(
    y: &mut ComplexMatrix,
    x: &ComplexMatrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) {
    onsite_fx_hadamard_add(&mut y.re, &x.re, lambda, ri, ao_shell, ao_atom);
    onsite_fx_hadamard_imaginary_add(&mut y.im, &x.im, lambda, ri, ao_shell, ao_atom);
}

/// `λ`/`RI` adjoint of the onsite-FX pass, complex inputs.
///
/// Mirrors [`crate::formula::fock::onsite_fx_hadamard_lambda_adjoint_add`]
/// with the real pairing `Re⟨y_adj, dy⟩_F` of the backward sweep:
///
/// ```text
///   λ̄_{s(u)s(v)} += ½ Re[ ȳ_uv · x_vu ]
///   RĪ_{s(u)}    += (fac+2) Re[ ȳ_uv · x_vu ] − 2 Re[ conj(ȳ_uv) · x_uv ]
/// ```
///
/// (`Re[ȳ x]` for the CONJUGATED read, `Re[conj(ȳ) x]` for the direct one).
/// With a real `x` and a real `ȳ` both reduce to the production expressions.
fn complex_fx_lambda_ri_adjoint_add(
    lambda_adjoint: &mut Matrix,
    ri_adjoint: &mut [f64],
    x: &ComplexMatrix,
    y_adjoint: &ComplexMatrix,
    ao_shell: &[usize],
    ao_atom: &[usize],
) {
    let n = ao_shell.len();
    for u in 0..n {
        for v in 0..n {
            if ao_atom[u] != ao_atom[v] {
                continue;
            }
            // Re[ ȳ_uv · x_vu ] (the conjugated/transposed read).
            let conj_read =
                y_adjoint.re[(u, v)] * x.re[(v, u)] - y_adjoint.im[(u, v)] * x.im[(v, u)];
            if u != v && ao_shell[u] == ao_shell[v] {
                // Re[ conj(ȳ_uv) · x_uv ] (the direct read).
                let direct =
                    y_adjoint.re[(u, v)] * x.re[(u, v)] + y_adjoint.im[(u, v)] * x.im[(u, v)];
                let fac = sameshell_ri_factor(ao_shell, ao_shell[u]);
                ri_adjoint[ao_shell[u]] += (fac + 2.0) * conj_read - 2.0 * direct;
            } else {
                lambda_adjoint[(ao_shell[u], ao_shell[v])] += 0.5 * conj_read;
            }
        }
    }
}

/// `RI` adjoint of the diagonal onsite pass `y_uu += −2 RI_{s(u)} x_uu`.
fn complex_ri_hadamard_adjoint_add(
    ri_adjoint: &mut [f64],
    x: &ComplexMatrix,
    y_adjoint: &ComplexMatrix,
    ao_shell: &[usize],
) {
    for u in 0..ao_shell.len() {
        let direct = y_adjoint.re[(u, u)] * x.re[(u, u)] + y_adjoint.im[(u, u)] * x.im[(u, u)];
        ri_adjoint[ao_shell[u]] += -2.0 * direct;
    }
}

/// The `x` adjoint of the diagonal onsite `RI` pass, both channels.
///
/// Split out from [`complex_ri_hadamard_adjoint_add`] rather than folded into
/// it so the `RI` accumulation order stays exactly production's; this writes
/// only into `x_adjoint`.
fn complex_ri_hadamard_x_adjoint_add(
    x_adjoint: &mut ComplexMatrix,
    y_adjoint: &ComplexMatrix,
    ri: &[f64],
    ao_shell: &[usize],
) {
    for u in 0..ao_shell.len() {
        let scale = -2.0 * ri[ao_shell[u]];
        x_adjoint.re[(u, u)] += scale * y_adjoint.re[(u, u)];
        x_adjoint.im[(u, u)] += scale * y_adjoint.im[(u, u)];
    }
}

/// The `x` adjoint of the IMAGINARY channel of the onsite-FX pass.
///
/// The adjoint of [`onsite_fx_hadamard_imaginary_add`], term by term — every
/// coefficient there reappears here on the transposed slot:
///
/// ```text
///   same-shell m ≠ m' :  x̄_vu += −r(fac+2) ȳ_uv ,  x̄_uv += −2r ȳ_uv
///   else              :  x̄_vu += −c ȳ_uv
/// ```
///
/// The `−` signs are the `ᵀ → †` conjugation of the transposed read, i.e. the
/// same sign assignment the forward pass carries, and the live check on it is
/// the Hermiticity of `H(B)` — never a symmetrization.
fn onsite_fx_hadamard_imaginary_x_adjoint_add(
    x_adjoint: &mut Matrix,
    lambda: &Matrix,
    ri: &[f64],
    y_adjoint: &Matrix,
    ao_shell: &[usize],
    ao_atom: &[usize],
) {
    let n = ao_shell.len();
    let (fxcross, fxdiag) = fx_d_probe_scales();
    for u in 0..n {
        for v in 0..n {
            if ao_atom[u] != ao_atom[v] {
                continue;
            }
            let adj = y_adjoint[(u, v)];
            if u != v && ao_shell[u] == ao_shell[v] {
                let r = ri[ao_shell[u]];
                let fac = sameshell_ri_factor(ao_shell, ao_shell[u]);
                x_adjoint[(v, u)] += -r * (fac + 2.0) * adj;
                x_adjoint[(u, v)] += -2.0 * r * adj;
            } else {
                let mut c = 0.5 * lambda[(ao_shell[u], ao_shell[v])];
                if shell_l(ao_shell, ao_shell[u]).max(shell_l(ao_shell, ao_shell[v])) >= 2 {
                    c *= if u == v { fxdiag } else { fxcross };
                }
                x_adjoint[(v, u)] += -c * adj;
            }
        }
    }
}

/// The `x` adjoint of [`complex_onsite_fx_hadamard_add`]: the PRODUCTION
/// helper on the real channel, [`onsite_fx_hadamard_imaginary_x_adjoint_add`]
/// on the imaginary one.
fn complex_onsite_fx_hadamard_x_adjoint_add(
    x_adjoint: &mut ComplexMatrix,
    lambda: &Matrix,
    ri: &[f64],
    y_adjoint: &ComplexMatrix,
    ao_shell: &[usize],
    ao_atom: &[usize],
) {
    onsite_fx_hadamard_x_adjoint_add(
        &mut x_adjoint.re,
        lambda,
        ri,
        &y_adjoint.re,
        ao_shell,
        ao_atom,
    );
    onsite_fx_hadamard_imaginary_x_adjoint_add(
        &mut x_adjoint.im,
        lambda,
        ri,
        &y_adjoint.im,
        ao_shell,
        ao_atom,
    );
}

/// The London-phased unified exchange stage.
///
/// A call-for-call transliteration of
/// [`crate::formula::fock::kfock_unified_with_adjoint`] with
///
/// - `S → S(B)` (complex Hermitian) in all four slots,
/// - `P` complex Hermitian,
/// - every TRANSPOSED read conjugated (`ᵀ → †`, theory §15.8 (15.13)),
/// - the diagonal (onsite `symv`) inputs taken as `Re diag(·)`, which is the
///   SYMMETRIC DUAL `½ diag(XY + YX)` theory §15.5 item 9 requires and the
///   only reading under which those inputs stay real.
///
/// `diag(P)` and `diag(½ S P S)` are real automatically for Hermitian
/// factors; only `diag(S P)` needs the projection, and it is the same
/// projection the Mulliken channel uses.
///
/// The `γ`/`bocorr`/overlap adjoints of the production routine are built ONLY
/// when [`complex_unified_exchange_with_geometry_adjoints`] is the entry
/// point: the SCF differentiates with respect to `P` (the Fock) and `λ`/`RI`
/// (the dynamic-OFX shell potential) and needs nothing else, so the extra
/// backward sweep is not paid for on the iteration.
#[allow(clippy::too_many_arguments)]
pub fn complex_unified_exchange(
    density: &ComplexMatrix,
    overlap: &ComplexMatrix,
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) -> Result<ComplexExchange> {
    complex_unified_exchange_inner(
        density, overlap, g_shell, k_atom, lambda, ri, ao_shell, ao_atom, false,
    )
}

/// [`complex_unified_exchange`] plus the GEOMETRY adjoints
/// ([`ComplexExchangeGeometryAdjoints`]): `∂E_x/∂S(B)`, `∂E_x/∂γ`, `∂E_x/∂κ`.
///
/// The energy, the Fock and the `λ`/`RI` adjoints it returns are BIT-IDENTICAL
/// to [`complex_unified_exchange`]'s — the added sweep accumulates into
/// disjoint buffers and inserts no operation into any buffer the SCF reads.
#[allow(clippy::too_many_arguments)]
pub fn complex_unified_exchange_with_geometry_adjoints(
    density: &ComplexMatrix,
    overlap: &ComplexMatrix,
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
) -> Result<ComplexExchange> {
    complex_unified_exchange_inner(
        density, overlap, g_shell, k_atom, lambda, ri, ao_shell, ao_atom, true,
    )
}

#[allow(clippy::too_many_arguments)]
fn complex_unified_exchange_inner(
    density: &ComplexMatrix,
    overlap: &ComplexMatrix,
    g_shell: &Matrix,
    k_atom: &Matrix,
    lambda: &Matrix,
    ri: &[f64],
    ao_shell: &[usize],
    ao_atom: &[usize],
    geometry: bool,
) -> Result<ComplexExchange> {
    let n = density.nrows();
    let p1 = density;
    let t1 = overlap.mul(p1)?; // S(B)·P
    let k1 = t1.mul(overlap)?.scaled(0.5); // ½ S(B)·P·S(B)
    let mut diag_p = vec![0.0; n];
    let mut diag_sp = vec![0.0; n];
    let mut diag_sps = vec![0.0; n];
    for i in 0..n {
        diag_p[i] = p1.re[(i, i)];
        diag_sp[i] = t1.re[(i, i)];
        diag_sps[i] = 2.0 * k1.re[(i, i)];
    }
    let symv_p = onsite_fx_symv(&diag_p, lambda, ao_shell, ao_atom);
    let symv_sp = onsite_fx_symv(&diag_sp, lambda, ao_shell, ao_atom);
    let symv_sps = onsite_fx_symv(&diag_sps, lambda, ao_shell, ao_atom);

    // Pass A -> P2 (reads T1).
    let mut p2 = ComplexMatrix::zeros(n, n);
    shell_hadamard_add(&mut p2.re, &t1.re, g_shell, ao_shell);
    shell_hadamard_add(&mut p2.im, &t1.im, g_shell, ao_shell);
    atom_hadamard_add(&mut p2.re, &t1.re, k_atom, ao_atom);
    atom_hadamard_add(&mut p2.im, &t1.im, k_atom, ao_atom);
    complex_onsite_fx_hadamard_add(&mut p2, &t1, lambda, ri, ao_shell, ao_atom);
    onsite_ri_hadamard_add(&mut p2.re, &t1.re, ri, ao_shell);
    onsite_ri_hadamard_add(&mut p2.im, &t1.im, ri, ao_shell);
    for i in 0..n {
        p2.re[(i, i)] += 0.5 * symv_sp[i];
    }

    // Pass B -> Kbase (reads K1; no atom channel).
    let mut kbase = ComplexMatrix::zeros(n, n);
    complex_onsite_fx_hadamard_add(&mut kbase, &k1, lambda, ri, ao_shell, ao_atom);
    onsite_ri_hadamard_add(&mut kbase.re, &k1.re, ri, ao_shell);
    onsite_ri_hadamard_add(&mut kbase.im, &k1.im, ri, ao_shell);
    shell_hadamard_add(&mut kbase.re, &k1.re, g_shell, ao_shell);
    shell_hadamard_add(&mut kbase.im, &k1.im, g_shell, ao_shell);
    for i in 0..n {
        kbase.re[(i, i)] += 0.25 * symv_sps[i];
    }

    // Pass C -> P3 (reads P; no atom channel).
    let mut p3 = ComplexMatrix::zeros(n, n);
    shell_hadamard_add(&mut p3.re, &p1.re, g_shell, ao_shell);
    shell_hadamard_add(&mut p3.im, &p1.im, g_shell, ao_shell);
    complex_onsite_fx_hadamard_add(&mut p3, p1, lambda, ri, ao_shell, ao_atom);
    onsite_ri_hadamard_add(&mut p3.re, &p1.re, ri, ao_shell);
    onsite_ri_hadamard_add(&mut p3.im, &p1.im, ri, ao_shell);
    for i in 0..n {
        p3.re[(i, i)] += 0.5 * symv_p[i];
    }

    let half_s_p3 = overlap.mul(&p3)?.scaled(0.5);
    let mut t = p2.clone();
    t.add_assign(&half_s_p3)?;
    let mut kstage = kbase.clone();
    kstage.add_assign(&t.mul(overlap)?)?;

    // finalize_ktrue with ᵀ → †: K = −⅛(kstage + kstage†), diagonal −¼ Re.
    let mut fock = ComplexMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if i == j {
                fock.re[(i, i)] = -0.25 * kstage.re[(i, i)];
            } else {
                fock.re[(i, j)] = -0.125 * (kstage.re[(i, j)] + kstage.re[(j, i)]);
                fock.im[(i, j)] = -0.125 * (kstage.im[(i, j)] - kstage.im[(j, i)]);
            }
        }
    }
    let energy = 0.5 * density.trace_product_real(&fock)?;

    // Backward sweep for λ and RI only. `dE = Re⟨SA, d kstage⟩_F` with
    // `SA = −⅛ P` — the complex form of production's
    // `fock_adjoint = ½P` followed by the finalize adjoint (identical on a
    // real symmetric density, as the zero-field gate measures).
    let stage_adjoint = density.scaled(-0.125);
    let kbase_adjoint = stage_adjoint.clone();
    let t_adjoint = stage_adjoint.mul(overlap)?; // SA · S(B)† = SA · S(B)
    let p2_adjoint = t_adjoint.clone();
    let p3_adjoint = overlap.mul(&t_adjoint)?.scaled(0.5);

    let mut lambda_adjoint = Matrix::zeros(lambda.nrows(), lambda.ncols());
    let mut ri_adjoint = vec![0.0; ri.len()];
    // The geometry buffers. They start at `+0.0` and are only ever accumulated
    // into, so no `+= 0.0` from a vanishing imaginary channel can turn one into
    // `−0.0` — which is what makes the zero-field reduction a BIT identity and
    // not merely a numerical one.
    let mut t1_adjoint = ComplexMatrix::zeros(n, n);
    let mut k1_adjoint = ComplexMatrix::zeros(n, n);
    let mut gamma_adjoint = Matrix::zeros(g_shell.nrows(), g_shell.ncols());
    let mut bocorr_adjoint = Matrix::zeros(k_atom.nrows(), k_atom.ncols());

    // Pass A backward (p2, input T1 = S(B)·P): shell + atom + fx + ri.
    if geometry {
        for u in 0..n {
            for v in 0..n {
                let adj_re = p2_adjoint.re[(u, v)];
                let adj_im = p2_adjoint.im[(u, v)];
                let shell_u = ao_shell[u];
                let shell_v = ao_shell[v];
                let g = g_shell[(shell_u, shell_v)];
                t1_adjoint.re[(u, v)] += g * adj_re;
                t1_adjoint.im[(u, v)] += g * adj_im;
                gamma_adjoint[(shell_u, shell_v)] += t1.re[(u, v)] * adj_re;
                gamma_adjoint[(shell_u, shell_v)] += t1.im[(u, v)] * adj_im;
                if ao_atom[u] != ao_atom[v] {
                    let atom_u = ao_atom[u];
                    let atom_v = ao_atom[v];
                    let k = -4.0 * k_atom[(atom_u, atom_v)];
                    t1_adjoint.re[(u, v)] += k * adj_re;
                    t1_adjoint.im[(u, v)] += k * adj_im;
                    bocorr_adjoint[(atom_u, atom_v)] += -4.0 * t1.re[(u, v)] * adj_re;
                    bocorr_adjoint[(atom_u, atom_v)] += -4.0 * t1.im[(u, v)] * adj_im;
                }
            }
        }
    }
    complex_fx_lambda_ri_adjoint_add(
        &mut lambda_adjoint,
        &mut ri_adjoint,
        &t1,
        &p2_adjoint,
        ao_shell,
        ao_atom,
    );
    if geometry {
        complex_onsite_fx_hadamard_x_adjoint_add(
            &mut t1_adjoint,
            lambda,
            ri,
            &p2_adjoint,
            ao_shell,
            ao_atom,
        );
    }
    complex_ri_hadamard_adjoint_add(&mut ri_adjoint, &t1, &p2_adjoint, ao_shell);
    if geometry {
        complex_ri_hadamard_x_adjoint_add(&mut t1_adjoint, &p2_adjoint, ri, ao_shell);
    }

    // Pass B backward (kbase, input K1 = ½ S(B)·P·S(B)): shell + fx + ri, NO atom.
    if geometry {
        for u in 0..n {
            for v in 0..n {
                let adj_re = kbase_adjoint.re[(u, v)];
                let adj_im = kbase_adjoint.im[(u, v)];
                let shell_u = ao_shell[u];
                let shell_v = ao_shell[v];
                let g = g_shell[(shell_u, shell_v)];
                k1_adjoint.re[(u, v)] += g * adj_re;
                k1_adjoint.im[(u, v)] += g * adj_im;
                gamma_adjoint[(shell_u, shell_v)] += k1.re[(u, v)] * adj_re;
                gamma_adjoint[(shell_u, shell_v)] += k1.im[(u, v)] * adj_im;
            }
        }
    }
    complex_fx_lambda_ri_adjoint_add(
        &mut lambda_adjoint,
        &mut ri_adjoint,
        &k1,
        &kbase_adjoint,
        ao_shell,
        ao_atom,
    );
    if geometry {
        complex_onsite_fx_hadamard_x_adjoint_add(
            &mut k1_adjoint,
            lambda,
            ri,
            &kbase_adjoint,
            ao_shell,
            ao_atom,
        );
    }
    complex_ri_hadamard_adjoint_add(&mut ri_adjoint, &k1, &kbase_adjoint, ao_shell);
    if geometry {
        complex_ri_hadamard_x_adjoint_add(&mut k1_adjoint, &kbase_adjoint, ri, ao_shell);
    }

    // Pass C backward (p3, input P): shell + fx + ri, NO atom. Production
    // discards the `P` adjoint here (the density is not a geometry variable),
    // and so does this sweep — only `γ` is read out.
    if geometry {
        for u in 0..n {
            for v in 0..n {
                let adj_re = p3_adjoint.re[(u, v)];
                let adj_im = p3_adjoint.im[(u, v)];
                let shell_u = ao_shell[u];
                let shell_v = ao_shell[v];
                gamma_adjoint[(shell_u, shell_v)] += p1.re[(u, v)] * adj_re;
                gamma_adjoint[(shell_u, shell_v)] += p1.im[(u, v)] * adj_im;
            }
        }
    }
    complex_fx_lambda_ri_adjoint_add(
        &mut lambda_adjoint,
        &mut ri_adjoint,
        p1,
        &p3_adjoint,
        ao_shell,
        ao_atom,
    );
    complex_ri_hadamard_adjoint_add(&mut ri_adjoint, p1, &p3_adjoint, ao_shell);

    // The `symv` outputs are REAL, so only the real part of the diagonal
    // adjoint reaches them.
    let mut symv_sp_adjoint = vec![0.0; n];
    let mut symv_sps_adjoint = vec![0.0; n];
    let mut symv_p_adjoint = vec![0.0; n];
    for i in 0..n {
        symv_sp_adjoint[i] += 0.5 * p2_adjoint.re[(i, i)];
        symv_sps_adjoint[i] += 0.25 * kbase_adjoint.re[(i, i)];
        symv_p_adjoint[i] += 0.5 * p3_adjoint.re[(i, i)];
    }
    onsite_fx_symv_lambda_adjoint_add(
        &mut lambda_adjoint,
        &diag_sp,
        &symv_sp_adjoint,
        ao_shell,
        ao_atom,
    );
    let mut diag_sp_adjoint = vec![0.0; n];
    onsite_fx_symv_x_adjoint_add(
        &mut diag_sp_adjoint,
        lambda,
        &symv_sp_adjoint,
        ao_shell,
        ao_atom,
    );
    onsite_fx_symv_lambda_adjoint_add(
        &mut lambda_adjoint,
        &diag_sps,
        &symv_sps_adjoint,
        ao_shell,
        ao_atom,
    );
    let mut diag_sps_adjoint = vec![0.0; n];
    onsite_fx_symv_x_adjoint_add(
        &mut diag_sps_adjoint,
        lambda,
        &symv_sps_adjoint,
        ao_shell,
        ao_atom,
    );
    onsite_fx_symv_lambda_adjoint_add(
        &mut lambda_adjoint,
        &diag_p,
        &symv_p_adjoint,
        ao_shell,
        ao_atom,
    );

    // The metric adjoint, in production's own order (which matters: the last
    // line reads `t1_adjoint` AFTER the `k1` back-substitution has been added
    // to it). `S(B)† = S(B)`, so every `S†` slot is written as `overlap` — the
    // same reading the forward pass makes; the non-Hermitian factors `t`, `t1`
    // and `p3` take a genuine `.adjoint()`.
    //
    // The `symv` diagonal channels feed back on the REAL channel only, because
    // `diag_sp` and `diag_sps` were read as `Re diag(·)`.
    let geometry_adjoints = if geometry {
        let mut overlap_adjoint = t.adjoint().mul(&stage_adjoint)?;
        overlap_adjoint.add_assign(&t_adjoint.mul(&p3.adjoint())?.scaled(0.5))?;
        for i in 0..n {
            t1_adjoint.re[(i, i)] += diag_sp_adjoint[i];
            k1_adjoint.re[(i, i)] += 2.0 * diag_sps_adjoint[i];
        }
        t1_adjoint.add_assign(&k1_adjoint.mul(overlap)?.scaled(0.5))?;
        overlap_adjoint.add_assign(&t1.adjoint().mul(&k1_adjoint)?.scaled(0.5))?;
        overlap_adjoint.add_assign(&t1_adjoint.mul(&p1.adjoint())?)?;
        Some(ComplexExchangeGeometryAdjoints {
            overlap: overlap_adjoint,
            gamma: gamma_adjoint,
            bocorr: bocorr_adjoint,
        })
    } else {
        None
    };

    Ok(ComplexExchange {
        energy,
        fock,
        lambda_adjoint,
        ri_adjoint,
        geometry: geometry_adjoints,
    })
}

/// The shell-resolved inputs of the unified exchange, plus the pieces the
/// dynamic-OFX `λ`-response shell potential needs.
pub(crate) struct ExchangeInputs {
    pub(crate) kernel: UnifiedExchangeKernelInputs,
    pub(crate) base_shell_lambda: Matrix,
    pub(crate) kq_shell: Vec<f64>,
    pub(crate) shell_angular: Vec<f64>,
}

/// Rebuild the exchange kernel inputs for the CURRENT shell charges (the OFX
/// `λ` is charge-dependent), together with the base `λ` and `k_q` the
/// response potential is built from.
///
/// `Ok(None)` means this potential has no unified exchange (a structural
/// statement, not a deferral).
pub(crate) fn exchange_inputs(
    potential: &GeneratedSccPotential,
    shell_charges: &[f64],
) -> Option<ExchangeInputs> {
    let kernel = potential.unified_exchange_kernel_inputs(shell_charges)?;
    let base_lambda = potential.ofx_lambda.as_ref()?;
    let kq = potential.ofx_kq.as_ref()?;
    let nsh = potential.shells.len();
    let mut base_shell_lambda = Matrix::zeros(nsh, nsh);
    for a in 0..nsh {
        for b in 0..nsh {
            base_shell_lambda[(a, b)] = base_lambda[(kernel.rep[a], kernel.rep[b])];
        }
    }
    let kq_shell: Vec<f64> = kernel.rep.iter().map(|&ao| kq[ao]).collect();
    let shell_angular: Vec<f64> = potential
        .shells
        .iter()
        .map(|shell| shell.angular_momentum as f64)
        .collect();
    Some(ExchangeInputs {
        kernel,
        base_shell_lambda,
        kq_shell,
        shell_angular,
    })
}

/// The dynamic-OFX `λ`-response SHELL POTENTIAL of a finite-`B` exchange —
/// production's `unified_vsh_potential` block, fed the complex exchange's
/// adjoints.
///
/// The potential itself is a real per-shell field; it reaches the Fock
/// through `add_shell_potential_to_ao`, i.e. as `½(v_μ+v_ν) S_μν`, which is
/// a PAIR-LOCAL block and therefore inherits the London phase like every
/// other one (it is applied by the caller as `Θ ∘ (…)`).
pub(crate) fn exchange_lambda_response_potential(
    inputs: &ExchangeInputs,
    exchange: &ComplexExchange,
) -> Vec<f64> {
    let mut lambda_total_adjoint = exchange.lambda_adjoint.clone();
    for (shell, &lang) in inputs.shell_angular.iter().enumerate() {
        lambda_total_adjoint[(shell, shell)] +=
            exchange.ri_adjoint[shell] / (2.0 * (2.0 * lang + 1.0));
    }
    crate::integrals::dynamic_ofx_lambda_response_potential(
        &lambda_total_adjoint,
        &inputs.base_shell_lambda,
        &inputs.kq_shell,
    )
}

/// A converged (or explicitly non-converged) complex SCF.
#[derive(Clone, Debug)]
pub struct ComplexScfResult {
    /// Total electronic energy on the same footing as
    /// [`crate::scf::ScfResult::energy_electronic`].
    pub energy: f64,
    /// The converged complex Hermitian density.
    pub density: ComplexMatrix,
    /// The converged complex Hermitian Fock.
    pub fock: ComplexMatrix,
    /// Orbital energies (real, ascending).
    pub orbital_energies: Vec<f64>,
    /// Cycles actually run.
    pub cycles: usize,
    /// Whether the energy, commutator and canonical density all converged.
    pub converged: bool,
    /// The final commutator residual RMS `‖F P S − S P F‖`.
    pub residual: f64,
    /// Final RMS distance to the raw Fock's canonical density in the orthonormal basis.
    pub occupation_residual: f64,
    /// The final energy change between cycles.
    pub energy_delta: f64,
    /// Solver warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// The largest Hermiticity defect of `H(B)` seen over the iteration
    /// (ASSERTED by the caller, never symmetrized away).
    pub hermiticity_defect: f64,
    /// Hermitian energy-weighted density of the returned density and Fock.
    /// At stationarity this is the canonical occupied orbital sum used in
    /// the Pulay derivative. On an unconverged exit it is the Hermitian
    /// part of S⁻¹ F P for the evaluated state.
    pub energy_weighted_density: ComplexMatrix,
}

/// Controls for [`run_complex_scf`].
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexScfOptions {
    /// Maximum cycles.
    pub max_cycles: usize,
    /// `|ΔE|` stop threshold (Hartree).
    pub energy_tolerance: f64,
    /// RMS tolerance for both the commutator and the canonical density difference.
    pub residual_tolerance: f64,
    /// Linear Fock damping, `F ← (1−d) F_new + d F_old`, used before the DIIS
    /// subspace is large enough.
    pub damping: f64,
    /// DIIS subspace size (0 disables DIIS).
    pub diis_size: usize,
    /// Electronic temperature (Hartree). Production's default is 0 (aufbau).
    pub electronic_kt: f64,
}

impl Default for ComplexScfOptions {
    fn default() -> Self {
        Self {
            max_cycles: 200,
            // Matched to `crate::scf::ScfOptions::default()` so the finite-B
            // iteration is stopped by the same numbers the production SCF is.
            energy_tolerance: 1.0e-10,
            residual_tolerance: 1.0e-7,
            damping: 0.4,
            diis_size: 8,
            electronic_kt: 0.0,
        }
    }
}

impl ComplexScfOptions {
    /// Apply explicit convergence controls from a public finite-field
    /// calculation. The complex driver uses one threshold for its
    /// commutator and final density consistency checks.
    pub(crate) fn apply_convergence_controls(
        &mut self,
        max_cycles: Option<usize>,
        energy_tolerance: Option<f64>,
        density_tolerance: Option<f64>,
        residual_tolerance: Option<f64>,
    ) {
        if let Some(cycles) = max_cycles {
            self.max_cycles = cycles;
        }
        if let Some(tolerance) = energy_tolerance {
            self.energy_tolerance = tolerance;
        }
        if let Some(tolerance) = residual_tolerance {
            self.residual_tolerance = tolerance;
        }
        if let Some(tolerance) = density_tolerance {
            self.residual_tolerance = self.residual_tolerance.min(tolerance);
        }
    }
}

/// The complex Fock/energy evaluator a [`run_complex_scf`] caller supplies.
///
/// Taking it as a closure keeps this module free of any g-xTB term: the
/// Hamiltonian assembly lives in [`crate::magnetic::field`], where the
/// per-term London-phase assignment is declared.
pub trait ComplexFockBuilder {
    /// `(E, F)` at the given complex Hermitian density.
    fn energy_and_fock(&mut self, density: &ComplexMatrix) -> Result<(f64, ComplexMatrix)>;
}

/// `F P S − S P F`, the complex Roothaan commutator (anti-Hermitian).
fn commutator(
    fock: &ComplexMatrix,
    density: &ComplexMatrix,
    overlap: &ComplexMatrix,
) -> Result<ComplexMatrix> {
    let fps = fock.mul(density)?.mul(overlap)?;
    let spf = overlap.mul(density)?.mul(fock)?;
    Ok(ComplexMatrix {
        re: fps.re.sub(&spf.re)?,
        im: fps.im.sub(&spf.im)?,
    })
}

/// RMS over both channels (the Frobenius norm of the complex matrix divided
/// by the entry count).
fn complex_rms(matrix: &ComplexMatrix) -> f64 {
    let n = (matrix.nrows() * matrix.ncols()) as f64;
    if n == 0.0 {
        return 0.0;
    }
    let mut total = 0.0;
    for r in 0..matrix.nrows() {
        for c in 0..matrix.ncols() {
            total += matrix.re[(r, c)] * matrix.re[(r, c)] + matrix.im[(r, c)] * matrix.im[(r, c)];
        }
    }
    (total / n).sqrt()
}

// The commutator tests stationarity with respect to orbital rotations. A
// different filling can commute with F as well, so test the canonical map
// separately in an orthonormal basis.
fn canonical_density_residual(
    metric: &ComplexMetric,
    density: &ComplexMatrix,
    canonical: &ComplexMatrix,
) -> f64 {
    let difference = density.to_faer() - canonical.to_faer();
    metric.density_rms(&difference)
}

fn evaluated_energy_weighted_density(
    metric: &ComplexMetric,
    fock: &ComplexMatrix,
    density: &ComplexMatrix,
) -> Result<ComplexMatrix> {
    // For an eigensolution F C = S C ε, S⁻¹ F P = C ε n C†.
    // Its Hermitian part is also defined for the evaluated, nonstationary
    // iterate. This keeps P and W on the same filling even on a cycle limit.
    let mut left = fock.mul(density)?.to_faer();
    metric.solve_metric(&mut left);
    let mut weighted = ComplexMatrix::zeros(density.nrows(), density.ncols());
    for i in 0..weighted.nrows() {
        for j in 0..weighted.ncols() {
            let value = 0.5 * (left[(i, j)] + left[(j, i)].conj());
            weighted.re[(i, j)] = value.re;
            weighted.im[(i, j)] = value.im;
        }
    }
    Ok(weighted)
}

fn finite_field_metric(overlap: &ComplexMatrix, options: &ComplexScfOptions) -> Result<ComplexMetric> {
    if options.max_cycles == 0 {
        return Err(GxtbError::InvalidInput(
            "finite-field SCF requires at least one cycle".into(),
        ));
    }
    ComplexMetric::new(&overlap.to_faer())
}

fn convergence_warning(
    label: &str,
    options: &ComplexScfOptions,
    energy_delta: f64,
    residual: f64,
    occupation_residual: f64,
) -> String {
    format!(
        "WARNING [{label}] the finite-field SCF did not converge in {} cycles \
         (|dE| = {energy_delta:.3e}, target {:.1e}; commutator RMS = {residual:.3e}; \
         canonical density RMS = {occupation_residual:.3e}, residual target {:.1e})",
        options.max_cycles, options.energy_tolerance, options.residual_tolerance
    )
}

/// Pulay DIIS over the complex Fock, with the commutator as the error vector.
struct ComplexDiis {
    capacity: usize,
    focks: Vec<ComplexMatrix>,
    errors: Vec<ComplexMatrix>,
}

impl ComplexDiis {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            focks: Vec::new(),
            errors: Vec::new(),
        }
    }

    fn push(&mut self, fock: ComplexMatrix, error: ComplexMatrix) {
        if self.capacity == 0 {
            return;
        }
        self.focks.push(fock);
        self.errors.push(error);
        if self.focks.len() > self.capacity {
            self.focks.remove(0);
            self.errors.remove(0);
        }
    }

    /// The real inner product `Re Σ conj(a) b` of two error matrices.
    fn inner(a: &ComplexMatrix, b: &ComplexMatrix) -> f64 {
        let mut total = 0.0;
        for r in 0..a.nrows() {
            for c in 0..a.ncols() {
                total += a.re[(r, c)] * b.re[(r, c)] + a.im[(r, c)] * b.im[(r, c)];
            }
        }
        total
    }

    /// The extrapolated Fock, or `None` when the subspace is too small or the
    /// B-matrix solve is ill-conditioned (the caller then damps instead —
    /// never silently returns an unextrapolated matrix as extrapolated).
    fn extrapolate(&self) -> Option<ComplexMatrix> {
        let m = self.focks.len();
        if m < 2 {
            return None;
        }
        // (m+1)x(m+1) Lagrange system, solved by Gaussian elimination with
        // partial pivoting.
        let dim = m + 1;
        let mut a = vec![vec![0.0_f64; dim]; dim];
        for i in 0..m {
            for j in 0..m {
                a[i][j] = Self::inner(&self.errors[i], &self.errors[j]);
            }
            a[i][m] = -1.0;
            a[m][i] = -1.0;
        }
        let mut rhs = vec![0.0_f64; dim];
        rhs[m] = -1.0;
        for col in 0..dim {
            let mut pivot = col;
            for row in (col + 1)..dim {
                if a[row][col].abs() > a[pivot][col].abs() {
                    pivot = row;
                }
            }
            if a[pivot][col].abs() < 1.0e-14 {
                return None;
            }
            a.swap(col, pivot);
            rhs.swap(col, pivot);
            for row in (col + 1)..dim {
                let factor = a[row][col] / a[col][col];
                if factor == 0.0 {
                    continue;
                }
                for k in col..dim {
                    a[row][k] -= factor * a[col][k];
                }
                rhs[row] -= factor * rhs[col];
            }
        }
        let mut solution = vec![0.0_f64; dim];
        for row in (0..dim).rev() {
            let mut value = rhs[row];
            for k in (row + 1)..dim {
                value -= a[row][k] * solution[k];
            }
            solution[row] = value / a[row][row];
        }
        if solution.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let first = &self.focks[0];
        let mut out = ComplexMatrix::zeros(first.nrows(), first.ncols());
        for (index, fock) in self.focks.iter().enumerate() {
            let coefficient = solution[index];
            out.re.add_scaled_assign(&fock.re, coefficient).ok()?;
            out.im.add_scaled_assign(&fock.im, coefficient).ok()?;
        }
        Some(out)
    }
}

/// Fixed-number filling of a magnetic spin channel. The thermal SCC and
/// its isothermal response share the same guarded Fermi-level solver.
fn magnetic_occupations(energies: &[f64], electrons: f64, kt: f64) -> Result<Vec<f64>> {
    if kt > 0. {
        let weights = vec![1.; energies.len()];
        return Ok(crate::scf::weighted_fermi_occupations_with_level(
            energies, &weights, electrons, kt,
        )?.0);
    }
    Ok(crate::scf::fermi_occupations(energies, electrons, kt))
}

/// The complex Hermitian density of ONE SPIN CHANNEL,
/// `P^σ = Σ_i f_i C_i C_i†` with `f_i ∈ [0,1]`.
///
/// The restricted sibling below is the same construction at `2 f_i`; kept
/// separate rather than parameterised so the restricted path's `weight = 2 f`
/// is not perturbed by a factor that is 1.0 there.
fn complex_spin_density_from_orbitals(
    vectors: &Mat<c64>,
    values: &[f64],
    electrons: usize,
    kt: f64,
) -> Result<ComplexMatrix> {
    let n = vectors.nrows();
    let norb = vectors.ncols();
    if electrons > norb {
        return Err(GxtbError::InvalidInput(format!(
            "{electrons} electrons cannot fit into {norb} spin orbitals of one channel"
        )));
    }
    let occupations = magnetic_occupations(values, electrons as f64, kt)?;
    let mut out = ComplexMatrix::zeros(n, n);
    for (orbital, &occupation) in occupations.iter().enumerate() {
        if occupation == 0.0 {
            continue;
        }
        for mu in 0..n {
            let cmu = vectors[(mu, orbital)];
            for nu in 0..n {
                let cnu = vectors[(nu, orbital)];
                out.re[(mu, nu)] += occupation * (cmu.re * cnu.re + cmu.im * cnu.im);
                out.im[(mu, nu)] += occupation * (cmu.im * cnu.re - cmu.re * cnu.im);
            }
        }
    }
    Ok(out)
}

/// Stack two `n×n` complex blocks into one `2n×n` block, so the DIIS subspace
/// sees the α and β channels as ONE vector.
///
/// A per-channel DIIS would extrapolate two Focks against two independent
/// error vectors and lose the coupling between the channels — which at finite
/// `B` is exactly what the spin-Zeeman term and the same-spin exchange create.
fn stack(alpha: &ComplexMatrix, beta: &ComplexMatrix) -> ComplexMatrix {
    let n = alpha.nrows();
    let cols = alpha.ncols();
    let mut out = ComplexMatrix::zeros(2 * n, cols);
    for row in 0..n {
        for col in 0..cols {
            out.re[(row, col)] = alpha.re[(row, col)];
            out.im[(row, col)] = alpha.im[(row, col)];
            out.re[(n + row, col)] = beta.re[(row, col)];
            out.im[(n + row, col)] = beta.im[(row, col)];
        }
    }
    out
}

/// The inverse of [`stack`].
fn unstack(stacked: &ComplexMatrix, n: usize) -> (ComplexMatrix, ComplexMatrix) {
    let cols = stacked.ncols();
    let mut alpha = ComplexMatrix::zeros(n, cols);
    let mut beta = ComplexMatrix::zeros(n, cols);
    for row in 0..n {
        for col in 0..cols {
            alpha.re[(row, col)] = stacked.re[(row, col)];
            alpha.im[(row, col)] = stacked.im[(row, col)];
            beta.re[(row, col)] = stacked.re[(n + row, col)];
            beta.im[(row, col)] = stacked.im[(n + row, col)];
        }
    }
    (alpha, beta)
}

/// The complex Fock/energy evaluator of a COLLINEAR OPEN-SHELL (UHF) finite-`B`
/// state: two channels that share the total-density charge stage and differ in
/// the same-spin exchange, the spin-polarization term and the spin-Zeeman
/// shift.
pub trait ComplexUnrestrictedFockBuilder {
    /// `(E, F^α, F^β)` at the given pair of complex Hermitian densities.
    fn energy_and_focks(
        &mut self,
        alpha: &ComplexMatrix,
        beta: &ComplexMatrix,
    ) -> Result<(f64, ComplexMatrix, ComplexMatrix)>;
}

/// A converged (or explicitly non-converged) complex UNRESTRICTED SCF.
#[derive(Clone, Debug)]
pub struct ComplexUnrestrictedScfResult {
    /// Total electronic energy.
    pub energy: f64,
    /// The converged α-channel density (complex Hermitian).
    pub alpha_density: ComplexMatrix,
    /// The converged β-channel density.
    pub beta_density: ComplexMatrix,
    /// The converged α Fock.
    pub alpha_fock: ComplexMatrix,
    /// The converged β Fock.
    pub beta_fock: ComplexMatrix,
    /// α orbital energies (real, ascending).
    pub alpha_orbital_energies: Vec<f64>,
    /// β orbital energies (real, ascending).
    pub beta_orbital_energies: Vec<f64>,
    /// The α channel's Hermitian energy-weighted density. Its definition is
    /// the same as the restricted result, using the α density and Fock.
    ///
    /// The two channels are reported separately because the SPIN-ZEEMAN shift
    /// enters `ε^α` and `ε^β` with OPPOSITE signs: the Pulay leg needs the sum
    /// `W^α + W^β`, but a caller that wants to know how much of it the Zeeman
    /// block contributes has to see the channels.
    pub alpha_energy_weighted_density: ComplexMatrix,
    /// `W^β` — the β channel's energy-weighted density.
    pub beta_energy_weighted_density: ComplexMatrix,
    /// Cycles actually run.
    pub cycles: usize,
    /// Whether the energy, commutator and both canonical densities converged.
    pub converged: bool,
    /// The final commutator residual RMS over BOTH channels.
    pub residual: f64,
    /// Maximum of the two final orthonormal canonical density RMS residuals.
    pub occupation_residual: f64,
    /// The final energy change between cycles.
    pub energy_delta: f64,
    /// Solver warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// The largest Hermiticity defect of either Fock over the iteration.
    pub hermiticity_defect: f64,
}

/// The finite-`B` self-consistent field for a COLLINEAR OPEN-SHELL reference.
///
/// The same iteration shape as [`run_complex_scf`] with the two channels
/// carried together: one energy, two Focks, two commutator residuals, ONE DIIS
/// subspace over the stacked pair, and two independent fillings at FIXED
/// `(N_α, N_β)`.
///
/// The fixed fillings are a stated choice, not an oversight. Letting the
/// occupations follow a single global aufbau over the union of the two spectra
/// is what a spontaneous spin flip in a strong field would need, and that is an
/// OCCUPATION response — the same machinery the metallic / fractional-filling
/// deferral owns (design §15). At fixed `(N_α, N_β)` the crossover is instead
/// read off by COMPARING the converged energies of two multiplicities, which
/// is exact and needs no new solver.
///
/// Convergence requires a stationary energy, small commutators and fixed
/// canonical densities in both spin channels. The final evaluated state is
/// returned with a warning when any of these tests fails on the last cycle.
pub fn run_complex_unrestricted_scf(
    builder: &mut dyn ComplexUnrestrictedFockBuilder,
    overlap: &ComplexMatrix,
    initial_alpha: ComplexMatrix,
    initial_beta: ComplexMatrix,
    alpha_electrons: usize,
    beta_electrons: usize,
    options: &ComplexScfOptions,
) -> Result<ComplexUnrestrictedScfResult> {
    let metric = finite_field_metric(overlap, options)?;
    let n = overlap.nrows();
    let mut alpha_density = initial_alpha;
    let mut beta_density = initial_beta;
    let mut diis = ComplexDiis::new(options.diis_size);
    let mut mixed: Option<ComplexMatrix> = None;
    let mut previous_energy: Option<f64> = None;
    let mut hermiticity_defect = 0.0_f64;

    for cycle in 1..=options.max_cycles {
        let (energy, alpha_fock, beta_fock) =
            builder.energy_and_focks(&alpha_density, &beta_density)?;
        hermiticity_defect = hermiticity_defect
            .max(alpha_fock.hermiticity_defect())
            .max(beta_fock.hermiticity_defect());

        let alpha_error = commutator(&alpha_fock, &alpha_density, overlap)?;
        let beta_error = commutator(&beta_fock, &beta_density, overlap)?;
        let error = stack(&alpha_error, &beta_error);
        let residual = complex_rms(&error);
        let energy_delta = previous_energy
            .map(|previous| (energy - previous).abs())
            .unwrap_or(f64::INFINITY);
        let stationary =
            energy_delta <= options.energy_tolerance && residual <= options.residual_tolerance;
        let last_cycle = cycle == options.max_cycles;
        if stationary || last_cycle {
            let alpha_eigen = metric.solve(&alpha_fock.to_faer())?;
            let beta_eigen = metric.solve(&beta_fock.to_faer())?;
            let canonical_alpha = complex_spin_density_from_orbitals(
                &alpha_eigen.vectors,
                &alpha_eigen.values,
                alpha_electrons,
                options.electronic_kt,
            )?;
            let canonical_beta = complex_spin_density_from_orbitals(
                &beta_eigen.vectors,
                &beta_eigen.values,
                beta_electrons,
                options.electronic_kt,
            )?;
            let alpha_occupation =
                canonical_density_residual(&metric, &alpha_density, &canonical_alpha);
            let beta_occupation = canonical_density_residual(&metric, &beta_density, &canonical_beta);
            let occupation_residual = alpha_occupation.max(beta_occupation);
            let converged = stationary
                && alpha_occupation <= options.residual_tolerance
                && beta_occupation <= options.residual_tolerance;
            if converged || last_cycle {
                let warnings = if converged {
                    Vec::new()
                } else {
                    vec![convergence_warning(
                        "bfield-uscf",
                        options,
                        energy_delta,
                        residual,
                        occupation_residual,
                    )]
                };
                let alpha_energy_weighted_density =
                    evaluated_energy_weighted_density(&metric, &alpha_fock, &alpha_density)?;
                let beta_energy_weighted_density =
                    evaluated_energy_weighted_density(&metric, &beta_fock, &beta_density)?;
                return Ok(ComplexUnrestrictedScfResult {
                    energy,
                    alpha_density,
                    beta_density,
                    alpha_fock,
                    beta_fock,
                    alpha_orbital_energies: alpha_eigen.values,
                    beta_orbital_energies: beta_eigen.values,
                    alpha_energy_weighted_density,
                    beta_energy_weighted_density,
                    cycles: cycle,
                    converged,
                    residual,
                    occupation_residual,
                    energy_delta,
                    warnings,
                    hermiticity_defect,
                });
            }
        }
        previous_energy = Some(energy);

        let stacked_fock = stack(&alpha_fock, &beta_fock);
        diis.push(stacked_fock.clone(), error);
        let next = match (diis.extrapolate(), mixed.as_ref()) {
            (Some(extrapolated), _) => extrapolated,
            (None, Some(previous)) => {
                let mut damped = stacked_fock.scaled(1.0 - options.damping);
                damped.add_assign(&previous.scaled(options.damping))?;
                damped
            }
            (None, None) => stacked_fock,
        };
        let (next_alpha, next_beta) = unstack(&next, n);
        let alpha_eigen = metric.solve(&next_alpha.to_faer())?;
        let beta_eigen = metric.solve(&next_beta.to_faer())?;
        alpha_density = complex_spin_density_from_orbitals(
            &alpha_eigen.vectors,
            &alpha_eigen.values,
            alpha_electrons,
            options.electronic_kt,
        )?;
        beta_density = complex_spin_density_from_orbitals(
            &beta_eigen.vectors,
            &beta_eigen.values,
            beta_electrons,
            options.electronic_kt,
        )?;
        mixed = Some(next);
    }
    unreachable!("the final cycle returns the evaluated state");
}

/// The complex Hermitian density `P = Σ_i n_i C_i C_i†` from a complex
/// eigenvector set and Fermi occupations.
fn complex_density_from_orbitals(
    vectors: &Mat<c64>,
    values: &[f64],
    electrons: usize,
    kt: f64,
) -> Result<ComplexMatrix> {
    let n = vectors.nrows();
    let norb = vectors.ncols();
    if electrons > 2 * norb {
        return Err(GxtbError::InvalidInput(format!(
            "{electrons} electrons cannot fit into {norb} restricted orbitals"
        )));
    }
    let occupations = magnetic_occupations(values, electrons as f64 / 2.0, kt)?;
    let mut out = ComplexMatrix::zeros(n, n);
    for (orbital, &occupation) in occupations.iter().enumerate() {
        let weight = 2.0 * occupation;
        if weight == 0.0 {
            continue;
        }
        for mu in 0..n {
            let cmu = vectors[(mu, orbital)];
            for nu in 0..n {
                let cnu = vectors[(nu, orbital)];
                // P_μν = Σ n C_μ conj(C_ν)  (Hermitian).
                out.re[(mu, nu)] += weight * (cmu.re * cnu.re + cmu.im * cnu.im);
                out.im[(mu, nu)] += weight * (cmu.im * cnu.re - cmu.re * cnu.im);
            }
        }
    }
    Ok(out)
}

/// The finite-`B` self-consistent field.
///
/// Iteration shape: build `H(B)` at the current complex density, form the
/// commutator residual, extrapolate (DIIS) or damp the Fock, diagonalize
/// `H C = S(B) C ε` with
/// [`crate::periodic::complex::generalized_hermitian_eigen`], refill.
///
/// A stationary energy, small commutator and fixed canonical density are
/// required for convergence. A cycle-limit exit retains the evaluated state
/// and reports which tests the state failed.
pub fn run_complex_scf(
    builder: &mut dyn ComplexFockBuilder,
    overlap: &ComplexMatrix,
    initial_density: ComplexMatrix,
    electrons: usize,
    options: &ComplexScfOptions,
) -> Result<ComplexScfResult> {
    let metric = finite_field_metric(overlap, options)?;
    let mut density = initial_density;
    let mut diis = ComplexDiis::new(options.diis_size);
    let mut mixed_fock: Option<ComplexMatrix> = None;
    let mut previous_energy: Option<f64> = None;
    let mut hermiticity_defect = 0.0_f64;

    for cycle in 1..=options.max_cycles {
        let (energy, fock) = builder.energy_and_fock(&density)?;
        hermiticity_defect = hermiticity_defect.max(fock.hermiticity_defect());
        let error = commutator(&fock, &density, overlap)?;
        let residual = complex_rms(&error);
        let energy_delta = previous_energy
            .map(|previous| (energy - previous).abs())
            .unwrap_or(f64::INFINITY);
        let stationary =
            energy_delta <= options.energy_tolerance && residual <= options.residual_tolerance;
        let last_cycle = cycle == options.max_cycles;
        if stationary || last_cycle {
            let eigen = metric.solve(&fock.to_faer())?;
            let canonical = complex_density_from_orbitals(
                &eigen.vectors,
                &eigen.values,
                electrons,
                options.electronic_kt,
            )?;
            let occupation_residual = canonical_density_residual(&metric, &density, &canonical);
            let converged = stationary && occupation_residual <= options.residual_tolerance;
            if converged || last_cycle {
                let warnings = if converged {
                    Vec::new()
                } else {
                    vec![convergence_warning(
                        "bfield-scf",
                        options,
                        energy_delta,
                        residual,
                        occupation_residual,
                    )]
                };
                let energy_weighted_density =
                    evaluated_energy_weighted_density(&metric, &fock, &density)?;
                return Ok(ComplexScfResult {
                    energy,
                    density,
                    fock,
                    orbital_energies: eigen.values,
                    cycles: cycle,
                    converged,
                    residual,
                    occupation_residual,
                    energy_delta,
                    warnings,
                    hermiticity_defect,
                    energy_weighted_density,
                });
            }
        }
        previous_energy = Some(energy);

        diis.push(fock.clone(), error);
        let next_fock = match (diis.extrapolate(), mixed_fock.as_ref()) {
            (Some(extrapolated), _) => extrapolated,
            (None, Some(previous)) => {
                let mut damped = fock.scaled(1.0 - options.damping);
                damped.add_assign(&previous.scaled(options.damping))?;
                damped
            }
            (None, None) => fock,
        };
        let eigen = metric.solve(&next_fock.to_faer())?;
        density = complex_density_from_orbitals(
            &eigen.vectors,
            &eigen.values,
            electrons,
            options.electronic_kt,
        )?;
        mixed_fock = Some(next_fock);
    }
    unreachable!("the final cycle returns the evaluated state");
}
