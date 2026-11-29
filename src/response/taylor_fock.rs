// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The g-xTB electronic energy functional and its Fock evaluated on a
//! JET-VALUED density — arbitrary-order response (design §4b, theory §7), the "SCC Fock
//! functional on a Jet-valued density" that the arbitrary-order response
//! recursion of [`crate::response::taylor_response::TaylorResponse`] consumes.
//!
//! # What is computed
//!
//! Let `P(λ) = P₀ + Σ_{|α|≥1} λ^α P_α` be a density given by its Taylor
//! coefficients over `D` perturbation parameters (`CONV-TAYLOR`: the
//! coefficient of `λ^α`, NOT the mixed partial), and `E₀[P]` the electronic
//! energy functional at fixed external parameters, `F[P] = ∂E₀/∂P` the
//! production Fock and `K = ∂F/∂P` the production CPSCF kernel
//! (`hessian::cpscf::cpscf_analytic_kernel_apply`). Expanding around the
//! converged `P₀`,
//!
//! ```text
//!   F[P(λ)] − F₀      =  Σ_α λ^α ( K[P_α] + N_α ),
//!   E₀[P(λ)] − E₀[P₀] =  Σ_α λ^α ( Tr(F₀ P_α) + ½ Σ_{β+γ=α, β,γ≠0} Tr(P_β K[P_γ]) + R_α ),
//! ```
//!
//! where `N_α` (the Fock remainder, degree ≥ 2 in the density deviation) and
//! `R_α` (the energy remainder, degree ≥ 3) collect everything the linear
//! kernel does not see. By the registry's `density_polynomial_degree`
//! (design §5.2), a term of degree `n` has `∂^{n+1}E/∂P^{n+1} = 0`, so `N` and
//! `R` are non-zero exactly on `{degree ≥ 3} ∪ {non-polynomial}` — the SAME
//! channel set `third_derivative::restricted_g_matrix` realizes, and the
//! test `remainder_channels_match_the_registry` pins the two lists against
//! each other. Every other channel (γ2 and its reference branch, the
//! repulsion charge, AES, spin, ALPB, VSH, the field, H0, ACP) is exactly
//! captured by `K` and contributes nothing here — a derived property of the
//! model, not an omission.
//!
//! The remainders are evaluated on the Jet WITHOUT going through the
//! hand-written `g`/`h` kernels:
//!
//! - `charge.third_onsite` (`E = Σ γ3 q³/3`, `v = γ3 q²`):
//!   `N = γ3 δq²`, `R = γ3 δq³/3`;
//! - `charge.third_twobody` (`E = ⅓ Σ_i γ3_i q_i² (τq)_i`):
//!   `N_i = ⅔ γ3_i δq_i (τδq)_i + ⅓ [τ(γ3∘δq²)]_i`, `R = ⅓ Σ γ3_i δq_i² (τδq)_i`;
//! - `charge.fourth` (`E = Σ γ4 q⁴/24`, `v = γ4 q³/6`):
//!   `N = γ4 (3q₀δq² + δq³)/6`, `R = γ4 (4q₀δq³ + δq⁴)/24`;
//! - `charge.first_onsite` (`E = Σ_A M_A S(Q_A)`, `M_A = Σ_{s∈A} μ_s q_s`,
//!   `Q_A` the atomic charge): the switch `S` is composed with the Jet `δQ_A`
//!   through its derivative table `S^{(k)}(Q₀)`, obtained in CLOSED FORM for
//!   every `k` from the Hermite form of `erf^{(k)}`
//!   ([`switch_derivative_table`]); the degree filter keeps `k ≥ 2` in the
//!   potential and `k ≥ 3` (with `M₀`) / `k ≥ 2` (with `δM`) in the energy;
//! - `dispersion.d4_scf` (`E = ½ Σ_{A,B} Σ'_T Σ_refs d_AB(T) W_A(q_A) W_B(q_B)`,
//!   `W = G(CN)·ζ(q)` at fixed CN; `Σ'_T` is the single home image with
//!   `A ≠ B` for a molecule and, under PBC, the 60-bohr lattice sum of the
//!   periodic SCF potential with the self-images `A = B, T ≠ 0` — the image
//!   set of `third_derivative::d4_charge_channel_images`, so this channel and
//!   the `g`/`h` kernels differentiate the same energy): the tanh charge
//!   scaling `ζ` is composed through its derivative table
//!   ([`d4_zeta_derivative_table`], the ODE `y′ = 1 − y²` of `tanh` as a
//!   power series, valid at every order) and the pair product is filtered to
//!   `k + l ≥ 2` (potential) / `≥ 3` (energy);
//! - the unified exchange (`E_x = ½ Tr(P K_Λ[P])`, `Λ = (g, k, λ(q), ri(q))`
//!   with `λ` AFFINE in `q` and `K_Λ` BILINEAR in `(Λ, P)`): the production
//!   `formula::fock::kfock_unified` is called on COEFFICIENT arguments,
//!   `N_α ∋ Σ_{β+γ=α, β,γ≠0} K_{Λ_β}[P_γ]` with `Λ_β = (0, 0, λ_β, ri_β)`,
//!   `R_α = ½ Σ_{β+γ+δ=α, all≠0} Tr(P_β K_{Λ_δ}[P_γ])`, and the λ-response
//!   potential (the `vsh` chain, quadratic in `P`) is polarized from the
//!   production `lambda_response_fock`, `vsh(X,Y) = ½[vsh(X+Y) − vsh(X) − vsh(Y)]`.
//!
//! # Why the split `K[P_α] + N_α`
//!
//! The linear part of every channel is taken from the production kernel, so
//! the remainders never re-implement `γ2`, AES, ALPB or the D4/exchange
//! Jacobians; and because the remainders are degree-filtered on the density
//! deviation, `N_α` depends only on `P_β` with `|β| < |α|` and `R_α` only on
//! `|β| ≤ |α| − 2`. That is what lets the response recursion evaluate the
//! order-`n` right-hand side BEFORE the order-`n` amplitudes exist
//! ([`TaylorFunctional::remainders_at_degree`]), and it is what makes the
//! the kernel-hierarchy check cross-check (`P(λ) = P₀ + λX`, higher coefficients zero ⇒
//! `F_2 = ½ g[X,X]`, `F_3 = ⅙ h[X,X,X]`) a genuine comparison of two
//! independent evaluations.
//!
//! # Normalization
//!
//! Everything in this module is TAYLOR-normalized (`CONV-TAYLOR`); the
//! `α!` conversion to mixed partials happens once, in
//! [`crate::response::taylor_response::TaylorResponse`]. Nothing here is
//! symmetrized: the AO maps and `kfock_unified` produce symmetric matrices
//! by construction, and the tests assert the symmetry instead of imposing it.

use std::collections::HashMap;

use crate::calculator::ElectronicState;
use crate::error::{GxtbError, Result};
use crate::formula::d4srev::{d4_screened_damping, d4srev_pairwise_reference_weight_values};
use crate::formula::fock::kfock_unified;
// The D4 value path's own `ζ` (model.rs), not the `charge.rs` twin.
use crate::formula::d4srev_zeta_tanh as d4_zeta_tanh;
use crate::formula::{
    D4ElementReferenceTable, d4_dynamic_polarizability_integral, first_order_switch,
};
use crate::hessian::cpscf::cpscf_analytic_kernel_apply;
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions};
use crate::matrix::Matrix;
use crate::scf::{
    add_shell_population_potential_to_ao, add_shell_potential_to_ao, mulliken_shell_charges,
};

/// `√π`, spelled the way `formula::charge` spells it.
const SQRT_PI: f64 = 1.772_453_850_905_516;

/// Upper bound on the coefficient count of a [`MultiIndexTable`]: a Jet
/// density is `nao² × N` doubles, and design §1.5's materialization rule
/// refuses to grow that without an explicit request.
pub const MAX_COEFFICIENTS: usize = 20_000;

// ---------------------------------------------------------------------------
// Multi-index table (runtime `D`, runtime order)
// ---------------------------------------------------------------------------

/// The graded-lexicographic multi-index list of `d` variables up to total
/// degree `order`, with its factorial and product tables — the RUNTIME twin
/// of [`crate::jet::tables`] (same ordering convention: degree blocks in
/// ascending degree, descending lex inside a block, so the first-order
/// coefficient of direction `k` sits at index `1 + k`).
///
/// The response recursion needs `D` and the order as run-time values (the
/// solve count is `binom(D+n, n) − 1` and the user chooses both), which the
/// const-generic `Jet<D, ORDER, N>` cannot provide; the test
/// `table_ordering_matches_the_jet_engine` pins the two conventions against
/// each other.
#[derive(Clone, Debug)]
pub struct MultiIndexTable {
    d: usize,
    order: usize,
    indices: Vec<Vec<u8>>,
    degree: Vec<usize>,
    factorial: Vec<f64>,
    position: HashMap<Vec<u8>, usize>,
    product: Vec<Vec<Option<usize>>>,
    degree_start: Vec<usize>,
}

impl MultiIndexTable {
    /// The table for `d ≥ 1` directions and total degree `≤ order` (`order ≥ 1`).
    ///
    /// # Errors
    /// `d == 0`, `order == 0`, or more than [`MAX_COEFFICIENTS`] entries.
    pub fn new(d: usize, order: usize) -> Result<Self> {
        if d == 0 || order == 0 {
            return Err(GxtbError::InvalidInput(format!(
                "MultiIndexTable: need at least one direction and order ≥ 1 (got d = {d}, \
                 order = {order})"
            )));
        }
        if order > u8::MAX as usize {
            return Err(GxtbError::InvalidInput(format!(
                "MultiIndexTable: order {order} exceeds the u8 multi-index component range"
            )));
        }
        // binom(d + order, order) with CHECKED arithmetic: an absurd (D, order)
        // must be a typed refusal, not an overflow.
        let mut count: usize = 1;
        for k in 1..=order {
            count = count
                .checked_mul(d + k)
                .map(|value| value / k)
                .filter(|value| *value <= MAX_COEFFICIENTS)
                .ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "MultiIndexTable: binom({d}+{order}, {order}) exceeds the \
                         materialization bound {MAX_COEFFICIENTS} (design §1.5); reduce D or the \
                         order"
                    ))
                })?;
        }
        debug_assert_eq!(count, crate::jet::tables::ncoef(d, order));
        if count > MAX_COEFFICIENTS {
            return Err(GxtbError::InvalidInput(format!(
                "MultiIndexTable: binom({d}+{order}, {order}) = {count} coefficients exceeds the \
                 materialization bound {MAX_COEFFICIENTS} (design §1.5); reduce D or the order"
            )));
        }
        let mut indices: Vec<Vec<u8>> = Vec::with_capacity(count);
        let mut degree_start = Vec::with_capacity(order + 2);
        for total in 0..=order {
            degree_start.push(indices.len());
            let mut alpha = vec![0u8; d];
            alpha[0] = total as u8;
            loop {
                indices.push(alpha.clone());
                // Successor in descending lex (the `jet::tables` scheme).
                let mut i = d - 1;
                let mut found = false;
                while i > 0 {
                    i -= 1;
                    if alpha[i] > 0 {
                        found = true;
                        break;
                    }
                }
                if !found {
                    break;
                }
                let tail = alpha[d - 1];
                alpha[d - 1] = 0;
                alpha[i] -= 1;
                alpha[i + 1] += tail + 1;
            }
        }
        degree_start.push(indices.len());
        if indices.len() != count {
            return Err(GxtbError::InvalidInput(format!(
                "MultiIndexTable: generated {} multi-indices, expected {count}",
                indices.len()
            )));
        }
        let degree: Vec<usize> = indices
            .iter()
            .map(|alpha| alpha.iter().map(|&a| a as usize).sum())
            .collect();
        let factorial: Vec<f64> = indices
            .iter()
            .map(|alpha| {
                alpha
                    .iter()
                    .map(|&a| (1..=a as u64).product::<u64>() as f64)
                    .product()
            })
            .collect();
        let position: HashMap<Vec<u8>, usize> = indices
            .iter()
            .enumerate()
            .map(|(i, alpha)| (alpha.clone(), i))
            .collect();
        let mut product = vec![vec![None; count]; count];
        for i in 0..count {
            for j in 0..count {
                if degree[i] + degree[j] > order {
                    continue;
                }
                let sum: Vec<u8> = indices[i]
                    .iter()
                    .zip(indices[j].iter())
                    .map(|(a, b)| a + b)
                    .collect();
                product[i][j] = position.get(&sum).copied();
            }
        }
        Ok(Self {
            d,
            order,
            indices,
            degree,
            factorial,
            position,
            product,
            degree_start,
        })
    }

    /// Number of directions `D`.
    pub fn directions(&self) -> usize {
        self.d
    }

    /// The truncation order.
    pub fn order(&self) -> usize {
        self.order
    }

    /// Number of multi-indices (`binom(D + order, order)`).
    pub fn len(&self) -> usize {
        self.indices.len()
    }

    /// Never empty (index 0 is always `α = 0`).
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// The multi-index at list position `i`.
    pub fn multi_index(&self, i: usize) -> &[u8] {
        &self.indices[i]
    }

    /// `|α_i|`.
    pub fn degree(&self, i: usize) -> usize {
        self.degree[i]
    }

    /// `α_i!` (exact in `f64`).
    pub fn factorial(&self, i: usize) -> f64 {
        self.factorial[i]
    }

    /// List position of `alpha`, or `None` when it is not in the truncation
    /// (wrong length or `|α| > order`).
    pub fn index_of(&self, alpha: &[u8]) -> Option<usize> {
        self.position.get(alpha).copied()
    }

    /// Position of `α_i + α_j`, or `None` when truncated.
    pub fn sum(&self, i: usize, j: usize) -> Option<usize> {
        self.product[i][j]
    }

    /// The list positions of degree exactly `k` (empty when `k > order`).
    pub fn degree_range(&self, k: usize) -> std::ops::Range<usize> {
        if k > self.order {
            return 0..0;
        }
        self.degree_start[k]..self.degree_start[k + 1]
    }

    /// Position of the unit multi-index `e_k`.
    pub fn unit(&self, k: usize) -> Option<usize> {
        (k < self.d).then_some(1 + k)
    }

    /// Every ordered pair `(i, j)` with `α_i + α_j = α_a` (both may be zero).
    pub fn pairs_summing_to(&self, a: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for i in 0..self.len() {
            if self.degree[i] > self.degree[a] {
                break;
            }
            for j in 0..self.len() {
                if self.degree[i] + self.degree[j] > self.degree[a] {
                    break;
                }
                if self.product[i][j] == Some(a) {
                    out.push((i, j));
                }
            }
        }
        out
    }

    /// Every ordered triple `(i, j, k)` with `α_i + α_j + α_k = α_a`.
    pub fn triples_summing_to(&self, a: usize) -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        for (i, rest) in self.pairs_summing_to(a) {
            for (j, k) in self.pairs_summing_to(rest) {
                out.push((i, j, k));
            }
        }
        out
    }

    /// A short human-readable form of `α_i` over the given direction labels.
    pub fn describe(&self, i: usize, labels: &[String]) -> String {
        let mut parts = Vec::new();
        for (k, &power) in self.indices[i].iter().enumerate() {
            if power == 0 {
                continue;
            }
            let label = labels.get(k).cloned().unwrap_or_else(|| format!("λ{k}"));
            if power == 1 {
                parts.push(label);
            } else {
                parts.push(format!("{label}^{power}"));
            }
        }
        if parts.is_empty() {
            "1".to_string()
        } else {
            parts.join(" ")
        }
    }
}

// ---------------------------------------------------------------------------
// Truncated multivariate polynomials over a table
// ---------------------------------------------------------------------------

/// A truncated polynomial in the table's `D` variables (Taylor-normalized
/// coefficients in the table's order) — the scalar arithmetic the descriptor
/// chain (`δq`, `δQ_A`, their powers and products) runs on.
#[derive(Clone, Debug, PartialEq)]
pub struct Poly {
    c: Vec<f64>,
}

impl Poly {
    /// The zero polynomial.
    pub fn zero(table: &MultiIndexTable) -> Self {
        Self {
            c: vec![0.0; table.len()],
        }
    }

    /// The constant `v`.
    pub fn constant(table: &MultiIndexTable, v: f64) -> Self {
        let mut out = Self::zero(table);
        out.c[0] = v;
        out
    }

    /// From a full coefficient vector (length must be the table's).
    pub fn from_coefficients(table: &MultiIndexTable, c: Vec<f64>) -> Result<Self> {
        if c.len() != table.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "Poly::from_coefficients".to_string(),
                expected: format!("{} coefficients", table.len()),
                actual: format!("{} coefficients", c.len()),
            });
        }
        Ok(Self { c })
    }

    /// The coefficient at list position `i`.
    pub fn coefficient(&self, i: usize) -> f64 {
        self.c[i]
    }

    /// All coefficients, in table order.
    pub fn coefficients(&self) -> &[f64] {
        &self.c
    }

    /// `self += scale · other`.
    pub fn add_scaled_assign(&mut self, other: &Self, scale: f64) {
        for (a, b) in self.c.iter_mut().zip(other.c.iter()) {
            *a += scale * b;
        }
    }

    /// `self *= scale`.
    pub fn scale_assign(&mut self, scale: f64) {
        for a in self.c.iter_mut() {
            *a *= scale;
        }
    }

    /// The truncated product (plain convolution — Taylor normalization has no
    /// binomial factors, design §1.1).
    pub fn mul(&self, table: &MultiIndexTable, other: &Self) -> Self {
        let n = table.len();
        let mut out = Self::zero(table);
        for i in 0..n {
            let a = self.c[i];
            if a == 0.0 {
                // Bit-neutral: every term is finite and `x + 0·b == x`
                // (design §1.2 sparsity rule; there is no derivative hidden
                // in a zero coefficient of a plain polynomial product).
                continue;
            }
            for j in 0..n {
                if let Some(k) = table.sum(i, j) {
                    out.c[k] += a * other.c[j];
                }
            }
        }
        out
    }

    /// `self^k` (`k ≥ 0`) by repeated truncated multiplication.
    pub fn pow(&self, table: &MultiIndexTable, k: usize) -> Self {
        let mut out = Self::constant(table, 1.0);
        for _ in 0..k {
            out = out.mul(table, self);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Arbitrary-order derivative tables of the two non-polynomial descriptors
// ---------------------------------------------------------------------------

/// `S^{(k)}(q)` for `k = 0..=kmax` of the first-order onsite charge switch
/// `S(q) = 1 + ½ k_dis (erf(k_x(q−k_s)) + erf(k_x(q+k_s)))`, in CLOSED FORM
/// at every order through the Hermite representation
/// `erf^{(m)}(x) = (2/√π)(−1)^{m−1} H_{m−1}(x) e^{−x²}` (`m ≥ 1`), with
/// `d^m/dq^m erf(k_x(q ∓ k_s)) = k_x^m erf^{(m)}(k_x(q ∓ k_s))`.
///
/// `k = 0` is the production value path [`first_order_switch`] (bit-identical
/// to what the SCF used); `k = 1..=4` are gated against the `Jet1x4`
/// evaluation of that value path and against the hand-written
/// `d2switch_first_order_dq` / `d3switch_first_order_dq`.
pub fn switch_derivative_table(q: f64, kdis: f64, kx: f64, ks: f64, kmax: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(kmax + 1);
    out.push(first_order_switch(q, kdis, kx, ks));
    if kmax == 0 {
        return out;
    }
    let x_minus = kx * (q - ks);
    let x_plus = kx * (q + ks);
    let gauss_minus = (-x_minus * x_minus).exp();
    let gauss_plus = (-x_plus * x_plus).exp();
    // Physicists' Hermite polynomials H_0 = 1, H_1 = 2x, H_{n+1} = 2x H_n − 2n H_{n−1},
    // tabulated up front for n = 0..kmax−1 (order m needs H_{m−1}).
    let hermite = |x: f64| -> Vec<f64> {
        let mut h = Vec::with_capacity(kmax);
        h.push(1.0);
        if kmax >= 2 {
            h.push(2.0 * x);
        }
        for n in 1..kmax.saturating_sub(1) {
            let next = 2.0 * x * h[n] - 2.0 * n as f64 * h[n - 1];
            h.push(next);
        }
        h
    };
    let h_minus = hermite(x_minus);
    let h_plus = hermite(x_plus);
    let mut kx_power = 1.0;
    for m in 1..=kmax {
        kx_power *= kx;
        let sign = if (m - 1) % 2 == 0 { 1.0 } else { -1.0 };
        let erf_m = |h: f64, gauss: f64| 2.0 / SQRT_PI * sign * h * gauss;
        out.push(
            0.5 * kdis
                * kx_power
                * (erf_m(h_minus[m - 1], gauss_minus) + erf_m(h_plus[m - 1], gauss_plus)),
        );
    }
    out
}

/// Taylor coefficients `y_j` of `tanh(u₀ + t) = Σ_j y_j t^j`, `j = 0..=m`,
/// from the ODE `y′ = 1 − y²`: `(j+1) y_{j+1} = δ_{j0} − Σ_{i≤j} y_i y_{j−i}`.
/// Exact at every order (no nilpotent table, no truncated composition).
pub fn tanh_series(u0: f64, m: usize) -> Vec<f64> {
    let mut y = Vec::with_capacity(m + 1);
    y.push(u0.tanh());
    for j in 0..m {
        let mut conv = 0.0;
        for i in 0..=j {
            conv += y[i] * y[j - i];
        }
        let source = if j == 0 { 1.0 } else { 0.0 };
        y.push((source - conv) / (j as f64 + 1.0));
    }
    y
}

/// `ζ^{(k)}(q)` for `k = 0..=kmax` of the D4 tanh charge scaling
/// `ζ(q) = (a₀ + a₁ tanh(x₀ + k q)) / (a₀ + a₁ tanh(x₀ + k x_ref))`
/// ([`d4_zeta_tanh`]): `k = 0` is the production value path, `k ≥ 1` comes
/// from [`tanh_series`] (`ζ^{(j)} = j!·a₁·k^j·y_j / den`).
pub fn d4_zeta_derivative_table(
    q: f64,
    xref: f64,
    a0: f64,
    a1: f64,
    x0: f64,
    k: f64,
    kmax: usize,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(kmax + 1);
    out.push(d4_zeta_tanh(q, xref, a0, a1, x0, k));
    if kmax == 0 {
        return out;
    }
    let den = a0 + a1 * (x0 + k * xref).tanh();
    let y = tanh_series(x0 + k * q, kmax);
    let mut factorial = 1.0;
    let mut k_power = 1.0;
    for j in 1..=kmax {
        factorial *= j as f64;
        k_power *= k;
        out.push(factorial * a1 * k_power * y[j] / den);
    }
    out
}

// ---------------------------------------------------------------------------
// The functional
// ---------------------------------------------------------------------------

/// The static (density-independent) data of one remainder channel set,
/// gathered once per functional.
struct ChannelData {
    nshell: usize,
    shell_atoms: Vec<usize>,
    /// `charge.third_onsite`: γ3 per shell.
    gamma3_onsite: Option<Vec<f64>>,
    /// `charge.third_twobody`: (γ3, τ).
    twobody: Option<(Vec<f64>, Matrix)>,
    /// `charge.fourth`: (γ4, q₀) per shell.
    gamma4: Option<(Vec<f64>, Vec<f64>)>,
    /// `charge.first_onsite`: μ per shell, `S^{(k)}(Q₀_A)` per atom
    /// (`k ≤ order + 1`), `M₀_A`, the switch-derivative branch flag.
    switch: Option<SwitchData>,
    /// `dispersion.d4_scf`: per ordered atom pair the reference-summed
    /// coefficient table `c[k][l]` (module docs).
    d4: Option<D4Data>,
    /// The production AO-map sign flags (mirrored from `restricted_g_matrix`).
    population_sign_first_order: bool,
    population_sign_charge: bool,
}

struct SwitchData {
    mu: Vec<f64>,
    derivative_tables: Vec<Vec<f64>>,
    m0: Vec<f64>,
    include_derivative_branch: bool,
}

struct D4Data {
    nat: usize,
    /// `pairs[i][j]` = `c[k][l]`, `k ≤ order + 1`, `l ≤ order`, summed over
    /// the in-range images of the ordered pair (empty when no image is in
    /// range — always so for `i == j` of a molecule, whose only image is the
    /// home cell; a periodic `i == j` carries its self-images).
    pairs: Vec<Vec<Vec<Vec<f64>>>>,
}

/// The exchange caches (present iff `include_ofx`).
struct ExchangeCache {
    nshell: usize,
    nat: usize,
    ao_atom: Vec<usize>,
    /// `λ_base` reduced to shells (the `q`-independent factor).
    base_shell_lambda: Matrix,
    /// `k_q` per shell.
    kq_shell: Vec<f64>,
    /// Angular momentum per shell (for `ri = λ_ll / (2(2l+1))`).
    shell_angular: Vec<f64>,
    /// `Λ_β = (λ_β, ri_β)` per set index.
    lambda: Vec<Option<(Matrix, Vec<f64>)>>,
    /// `vsh(P_β)` — the production λ-response Fock of `P_β` (AO).
    vsh: Vec<Option<Matrix>>,
    /// `vsh(P_β + P_γ)` per unordered pair.
    vsh_pair: HashMap<(usize, usize), Matrix>,
    /// `K_{Λ_δ}[P_γ]` per `(γ, δ)`.
    direct: HashMap<(usize, usize), Matrix>,
}

/// The incremental evaluator of the module docs: densities are supplied
/// coefficient by coefficient (the response recursion produces `P_α` only
/// after solving for `U_α`), the remainders of a whole degree are formed
/// from the lower degrees, and the Fock / energy coefficients are read out
/// once the coefficient itself is known.
pub struct TaylorFunctional {
    table: MultiIndexTable,
    base_fock: Matrix,
    densities: Vec<Option<Matrix>>,
    kernel: Vec<Option<Matrix>>,
    dq_shell: Vec<Option<Vec<f64>>>,
    nonlinear: Vec<Option<Matrix>>,
    remainder_energy: Vec<Option<f64>>,
    channels: ChannelData,
    exchange: Option<ExchangeCache>,
}

/// The values of the functional over a COMPLETE density sequence
/// ([`TaylorFunctional::evaluate`]).
#[derive(Clone, Debug)]
pub struct TaylorFunctionalValues {
    /// `F_α = K[P_α] + N_α` for `|α| ≥ 1`; index 0 holds the base Fock `F₀`.
    pub fock: Vec<Matrix>,
    /// The Fock remainders `N_α` (index 0 is zero).
    pub nonlinear: Vec<Matrix>,
    /// `E_α` of the module docs (index 0 is zero: the coefficients are those
    /// of `E₀[P(λ)] − E₀[P₀]`).
    pub energy: Vec<f64>,
}

impl TaylorFunctional {
    /// Gather the static channel data of the converged `state` for `table`.
    ///
    /// # Errors
    /// A missing converged object; `include_ofx` with absent exchange inputs
    /// (the same refusal `restricted_g_matrix` gives); or the first-order
    /// onsite channel active WITHOUT `include_first_order_onsite_switch_derivative`
    /// — in that configuration the production potential is not the gradient
    /// of the production energy (`∂v_t/∂q_s ≠ ∂v_s/∂q_t`), so no energy
    /// functional exists whose Fock the SCF used, and the Taylor energy is
    /// undefined rather than approximated.
    pub fn new(
        state: &ElectronicState,
        potential: &GeneratedSccPotential,
        options: &GeneratedScfOptions,
        table: MultiIndexTable,
    ) -> Result<Self> {
        let base_fock = state
            .fock
            .clone()
            .ok_or_else(|| missing("converged Fock"))?;
        let nshell = potential.reference_shell_populations.len();
        let shell_atoms = potential.shell_atoms.clone();
        let order = table.order();

        // --- charge channels (the same guards as `charge_d2v_vectors`) ------
        // RCHANNEL: charge.third_onsite
        let gamma3_onsite = if options.include_third_order_onsite_charge {
            state.charge_gamma3_shell.clone()
        } else {
            None
        };
        // RCHANNEL: charge.third_twobody
        let twobody = if options.include_third_order_charge
            && let (Some(gamma3), Some(tau3)) = (
                state.charge_gamma3_shell.as_ref(),
                state.charge_tau3.as_ref(),
            ) {
            Some((gamma3.clone(), tau3.clone()))
        } else {
            None
        };
        // RCHANNEL: charge.fourth
        let gamma4 = if options.include_fourth_order_charge
            && let (Some(gamma4), Some(q_shell)) = (
                state.charge_gamma4_shells.as_ref(),
                state.charge_shell_charges.as_ref(),
            ) {
            Some((gamma4.clone(), q_shell.clone()))
        } else {
            None
        };
        // RCHANNEL: charge.first_onsite
        let switch = if options.include_first_order_onsite_charge
            && let (Some(mu), Some(kdis), Some(kx), Some(ks), Some(q_atom), Some(q_shell)) = (
                state.charge_first_order_mu.as_ref(),
                state.charge_first_order_kdis,
                state.charge_first_order_kx,
                state.charge_first_order_ks,
                state.atomic_charges.as_ref(),
                state.charge_shell_charges.as_ref(),
            ) {
            if !options.include_first_order_onsite_switch_derivative {
                return Err(GxtbError::InvalidInput(
                    "TaylorFunctional: the first-order onsite channel is active but \
                     include_first_order_onsite_switch_derivative is off, so the production \
                     shell potential v_t = μ_t S(Q_A) is NOT the gradient of the production \
                     energy Σ μ_s q_s S(Q_A) (∂v_t/∂q_s ≠ ∂v_s/∂q_t); no energy functional has \
                     the SCF's Fock as its derivative and the Taylor energy is undefined"
                        .to_string(),
                ));
            }
            let nat = q_atom.len();
            let mut m0 = vec![0.0; nat];
            for s in 0..nshell {
                m0[shell_atoms[s]] += mu[s] * q_shell[s];
            }
            let derivative_tables = q_atom
                .iter()
                .map(|&q| switch_derivative_table(q, kdis, kx, ks, order + 1))
                .collect();
            Some(SwitchData {
                mu: mu.clone(),
                derivative_tables,
                m0,
                include_derivative_branch: true,
            })
        } else {
            None
        };
        // RCHANNEL: dispersion.d4_scf
        let d4 = if options.include_d4 {
            d4_pair_data(potential, state, order)?
        } else {
            None
        };
        let population_sign_first_order =
            options.use_population_sign_for_first_order_onsite_potential_ao_mapping;
        let population_sign_charge = potential.use_population_sign_for_charge_potential_ao_mapping;

        // --- the unified exchange -------------------------------------------
        // RCHANNEL: exchange.unified
        // RCHANNEL: exchange.mfx
        // RCHANNEL: exchange.bocorr
        // RCHANNEL: exchange.ofx
        let exchange = if options.include_ofx {
            let q0 = state
                .charge_shell_charges
                .clone()
                .ok_or_else(|| missing("converged shell charges"))?;
            let inputs = potential
                .unified_exchange_kernel_inputs(&q0)
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "TaylorFunctional: `include_ofx` is on but the unified exchange kernel \
                     inputs are absent (DIAG_SPLIT_KFOCK, or missing MFX/OFX parameter \
                     tables); continuing would drop the whole exchange arm"
                            .to_string(),
                    )
                })?;
            let (Some(base_lambda), Some(kq)) =
                (potential.ofx_lambda.as_ref(), potential.ofx_kq.as_ref())
            else {
                return Err(missing("OFX λ and k_q tables"));
            };
            let nsh = potential.shells.len();
            let mut base_shell_lambda = Matrix::zeros(nsh, nsh);
            for a in 0..nsh {
                for b in 0..nsh {
                    base_shell_lambda[(a, b)] = base_lambda[(inputs.rep[a], inputs.rep[b])];
                }
            }
            let kq_shell: Vec<f64> = inputs.rep.iter().map(|&ao| kq[ao]).collect();
            let shell_angular: Vec<f64> = potential
                .shells
                .iter()
                .map(|shell| shell.angular_momentum as f64)
                .collect();
            let nat = inputs.ao_atom.iter().copied().max().map_or(0, |m| m + 1);
            Some(ExchangeCache {
                nshell: nsh,
                nat,
                ao_atom: inputs.ao_atom,
                base_shell_lambda,
                kq_shell,
                shell_angular,
                lambda: vec![None; table.len()],
                vsh: vec![None; table.len()],
                vsh_pair: HashMap::new(),
                direct: HashMap::new(),
            })
        } else {
            None
        };

        let n = table.len();
        Ok(Self {
            table,
            base_fock,
            densities: vec![None; n],
            kernel: vec![None; n],
            dq_shell: vec![None; n],
            nonlinear: vec![None; n],
            remainder_energy: vec![None; n],
            channels: ChannelData {
                nshell,
                shell_atoms,
                gamma3_onsite,
                twobody,
                gamma4,
                switch,
                d4,
                population_sign_first_order,
                population_sign_charge,
            },
            exchange,
        })
    }

    /// The table this functional is indexed by.
    pub fn table(&self) -> &MultiIndexTable {
        &self.table
    }

    /// The converged Fock `F₀` (the `α = 0` Fock coefficient).
    pub fn base_fock(&self) -> &Matrix {
        &self.base_fock
    }

    /// Supply the coefficient `P_α` (index `i`; `i = 0` is the converged
    /// density and must be supplied first). Computes and caches `K[P_α]`,
    /// the shell-charge deviation and the exchange per-coefficient objects.
    ///
    /// # Errors
    /// A shape mismatch, an index out of range, a coefficient supplied
    /// twice, or a kernel failure.
    pub fn set_density(
        &mut self,
        state: &ElectronicState,
        potential: &mut GeneratedSccPotential,
        options: &GeneratedScfOptions,
        i: usize,
        density: Matrix,
    ) -> Result<()> {
        let nao = self.base_fock.nrows();
        if i >= self.table.len() {
            return Err(GxtbError::InvalidInput(format!(
                "TaylorFunctional::set_density: index {i} is outside the table (len {})",
                self.table.len()
            )));
        }
        if density.nrows() != nao || density.ncols() != nao {
            return Err(GxtbError::DimensionMismatch {
                context: format!("TaylorFunctional::set_density(index {i})"),
                expected: format!("{nao}x{nao}"),
                actual: format!("{}x{}", density.nrows(), density.ncols()),
            });
        }
        if self.densities[i].is_some() {
            return Err(GxtbError::InvalidInput(format!(
                "TaylorFunctional::set_density: coefficient {i} was already supplied"
            )));
        }
        if i > 0 && self.densities[0].is_none() {
            return Err(GxtbError::InvalidInput(
                "TaylorFunctional::set_density: the converged density (index 0) must be \
                 supplied before any deviation coefficient"
                    .to_string(),
            ));
        }
        if i > 0 {
            let kernel = cpscf_analytic_kernel_apply(state, potential, options, &density)?;
            let zero_reference = vec![0.0; self.channels.nshell];
            let dq = mulliken_shell_charges(
                &zero_reference,
                &density,
                &potential.overlap,
                &potential.ao_shell,
            )?;
            if let Some(exchange) = self.exchange.as_mut() {
                // Λ_β = (0, 0, λ_β, ri_β): λ_β,ab = λ_base,ab · (−½)(δq_a k_a + δq_b k_b).
                let nsh = exchange.nshell;
                let mut lambda = Matrix::zeros(nsh, nsh);
                for a in 0..nsh {
                    for b in 0..nsh {
                        lambda[(a, b)] = exchange.base_shell_lambda[(a, b)]
                            * (-0.5
                                * (dq[a] * exchange.kq_shell[a] + dq[b] * exchange.kq_shell[b]));
                    }
                }
                let ri: Vec<f64> = (0..nsh)
                    .map(|l| lambda[(l, l)] / (2.0 * (2.0 * exchange.shell_angular[l] + 1.0)))
                    .collect();
                exchange.lambda[i] = Some((lambda, ri));
                exchange.vsh[i] = Some(lambda_response_fock(potential, state, &density)?);
            }
            self.kernel[i] = Some(kernel);
            self.dq_shell[i] = Some(dq);
        }
        self.densities[i] = Some(density);
        Ok(())
    }

    /// True when every coefficient of degree `< n` has been supplied.
    fn lower_degrees_present(&self, n: usize) -> bool {
        (0..n).all(|k| {
            self.table
                .degree_range(k)
                .all(|i| self.densities[i].is_some())
        })
    }

    /// Form the remainders `N_α`, `R_α` of every `α` with `|α| = n` from the
    /// coefficients of degree `< n` (module docs). Idempotent per degree.
    ///
    /// # Errors
    /// A missing lower-degree coefficient, `n = 0` or `n > order`, or a
    /// kernel/AO-map failure.
    pub fn remainders_at_degree(
        &mut self,
        state: &ElectronicState,
        potential: &GeneratedSccPotential,
        n: usize,
    ) -> Result<()> {
        if n == 0 || n > self.table.order() {
            return Err(GxtbError::InvalidInput(format!(
                "TaylorFunctional::remainders_at_degree: degree {n} is outside 1..={}",
                self.table.order()
            )));
        }
        if !self.lower_degrees_present(n) {
            return Err(GxtbError::InvalidInput(format!(
                "TaylorFunctional::remainders_at_degree({n}): a coefficient of degree < {n} \
                 has not been supplied"
            )));
        }
        let nao = self.base_fock.nrows();
        let range = self.table.degree_range(n);
        let mut nonlinear: Vec<Matrix> = range.clone().map(|_| Matrix::zeros(nao, nao)).collect();
        let mut remainder: Vec<f64> = vec![0.0; range.len()];

        // --- charge channels through the polynomial descriptor chain -------
        self.charge_remainders(potential, n, &mut nonlinear, &mut remainder)?;

        // --- the unified exchange ------------------------------------------
        self.exchange_remainders(state, potential, n, &mut nonlinear, &mut remainder)?;

        for (slot, a) in range.enumerate() {
            self.nonlinear[a] = Some(std::mem::replace(&mut nonlinear[slot], Matrix::zeros(0, 0)));
            self.remainder_energy[a] = Some(remainder[slot]);
        }
        Ok(())
    }

    /// The charge-channel remainders (γ3 onsite, τ3, γ4, switch, D4) of
    /// degree `n`, mapped to the AO basis with the production sign flags.
    fn charge_remainders(
        &self,
        potential: &GeneratedSccPotential,
        n: usize,
        nonlinear: &mut [Matrix],
        remainder: &mut [f64],
    ) -> Result<()> {
        let table = &self.table;
        let ch = &self.channels;
        let nshell = ch.nshell;
        let range = table.degree_range(n);
        // δq_s(λ) as polynomials (the degree-n coefficients are unknown and
        // irrelevant: every remainder term has at least two factors).
        let dq: Vec<Poly> = (0..nshell)
            .map(|s| {
                let mut p = Poly::zero(table);
                for i in 1..table.len() {
                    if let Some(d) = self.dq_shell[i].as_ref() {
                        p.c[i] = d[s];
                    }
                }
                p
            })
            .collect();
        let mut charge_orders: Option<Vec<Poly>> = None;
        let mut energy = Poly::zero(table);
        let ensure = |v: &mut Option<Vec<Poly>>| {
            if v.is_none() {
                *v = Some((0..nshell).map(|_| Poly::zero(table)).collect());
            }
        };

        if let Some(gamma3) = ch.gamma3_onsite.as_ref() {
            ensure(&mut charge_orders);
            let v = charge_orders.as_mut().expect("ensured");
            for s in 0..nshell {
                let dq2 = dq[s].mul(table, &dq[s]);
                let dq3 = dq2.mul(table, &dq[s]);
                v[s].add_scaled_assign(&dq2, gamma3[s]);
                energy.add_scaled_assign(&dq3, gamma3[s] / 3.0);
            }
        }
        if let Some((gamma3, tau)) = ch.twobody.as_ref() {
            ensure(&mut charge_orders);
            let v = charge_orders.as_mut().expect("ensured");
            // u = τ δq, w_i = γ3_i δq_i².
            let mut u: Vec<Poly> = (0..nshell).map(|_| Poly::zero(table)).collect();
            let mut w: Vec<Poly> = Vec::with_capacity(nshell);
            for i in 0..nshell {
                for j in 0..nshell {
                    u[i].add_scaled_assign(&dq[j], tau[(i, j)]);
                }
                let mut wi = dq[i].mul(table, &dq[i]);
                wi.scale_assign(gamma3[i]);
                w.push(wi);
            }
            for i in 0..nshell {
                let dq_u = dq[i].mul(table, &u[i]);
                v[i].add_scaled_assign(&dq_u, 2.0 / 3.0 * gamma3[i]);
                for j in 0..nshell {
                    v[i].add_scaled_assign(&w[j], tau[(i, j)] / 3.0);
                }
                let dq2_u = w[i].mul(table, &u[i]);
                energy.add_scaled_assign(&dq2_u, 1.0 / 3.0);
            }
        }
        if let Some((gamma4, q0)) = ch.gamma4.as_ref() {
            ensure(&mut charge_orders);
            let v = charge_orders.as_mut().expect("ensured");
            for s in 0..nshell {
                let dq2 = dq[s].mul(table, &dq[s]);
                let dq3 = dq2.mul(table, &dq[s]);
                let dq4 = dq3.mul(table, &dq[s]);
                v[s].add_scaled_assign(&dq2, gamma4[s] * 3.0 * q0[s] / 6.0);
                v[s].add_scaled_assign(&dq3, gamma4[s] / 6.0);
                energy.add_scaled_assign(&dq3, gamma4[s] * 4.0 * q0[s] / 24.0);
                energy.add_scaled_assign(&dq4, gamma4[s] / 24.0);
            }
        }

        let mut first_order: Option<Vec<Poly>> = None;
        if let Some(switch) = ch.switch.as_ref() {
            let nat = switch.m0.len();
            let order = table.order();
            // δQ_A and δM_A.
            let mut dq_atom: Vec<Poly> = (0..nat).map(|_| Poly::zero(table)).collect();
            let mut dm_atom: Vec<Poly> = (0..nat).map(|_| Poly::zero(table)).collect();
            for s in 0..nshell {
                let atom = ch.shell_atoms[s];
                dq_atom[atom].add_scaled_assign(&dq[s], 1.0);
                dm_atom[atom].add_scaled_assign(&dq[s], switch.mu[s]);
            }
            let mut v: Vec<Poly> = (0..nshell).map(|_| Poly::zero(table)).collect();
            for atom in 0..nat {
                let table_s = &switch.derivative_tables[atom];
                // Powers δQ^k / k! for k = 0..=order.
                let mut powers = Vec::with_capacity(order + 1);
                let mut factorial = 1.0;
                for k in 0..=order {
                    if k > 0 {
                        factorial *= k as f64;
                    }
                    let mut p = dq_atom[atom].pow(table, k);
                    p.scale_assign(1.0 / factorial);
                    powers.push(p);
                }
                // Potential: μ_t Σ_{k≥2} S^{(k)} δQ^k/k!  (per shell t of A)
                //          + Σ_{k≥2} S^{(k+1)} δQ^k/k! · M₀
                //          + Σ_{k≥1} S^{(k+1)} δQ^k/k! · δM     (derivative branch).
                let mut common = Poly::zero(table);
                let mut branch = Poly::zero(table);
                for k in 2..=order {
                    common.add_scaled_assign(&powers[k], table_s[k]);
                    if switch.include_derivative_branch {
                        branch.add_scaled_assign(&powers[k], table_s[k + 1] * switch.m0[atom]);
                    }
                }
                if switch.include_derivative_branch {
                    let mut dm_part = Poly::zero(table);
                    for k in 1..=order {
                        dm_part.add_scaled_assign(&powers[k], table_s[k + 1]);
                    }
                    branch.add_scaled_assign(&dm_part.mul(table, &dm_atom[atom]), 1.0);
                }
                for s in 0..nshell {
                    if ch.shell_atoms[s] != atom {
                        continue;
                    }
                    v[s].add_scaled_assign(&common, switch.mu[s]);
                    v[s].add_scaled_assign(&branch, 1.0);
                }
                // Energy: M₀ Σ_{k≥3} S^{(k)} δQ^k/k! + δM Σ_{k≥2} S^{(k)} δQ^k/k!.
                let mut e_m0 = Poly::zero(table);
                for k in 3..=order {
                    e_m0.add_scaled_assign(&powers[k], table_s[k]);
                }
                energy.add_scaled_assign(&e_m0, switch.m0[atom]);
                let mut e_dm = Poly::zero(table);
                for k in 2..=order {
                    e_dm.add_scaled_assign(&powers[k], table_s[k]);
                }
                energy.add_scaled_assign(&e_dm.mul(table, &dm_atom[atom]), 1.0);
            }
            first_order = Some(v);
        }

        let mut d4_shell: Option<Vec<Poly>> = None;
        if let Some(d4) = ch.d4.as_ref() {
            let nat = d4.nat;
            let order = table.order();
            let mut dq_atom: Vec<Poly> = (0..nat).map(|_| Poly::zero(table)).collect();
            for s in 0..nshell {
                dq_atom[ch.shell_atoms[s]].add_scaled_assign(&dq[s], 1.0);
            }
            // δq_A^k / k!, k = 0..=order.
            let powers: Vec<Vec<Poly>> = (0..nat)
                .map(|atom| {
                    let mut factorial = 1.0;
                    (0..=order)
                        .map(|k| {
                            if k > 0 {
                                factorial *= k as f64;
                            }
                            let mut p = dq_atom[atom].pow(table, k);
                            p.scale_assign(1.0 / factorial);
                            p
                        })
                        .collect()
                })
                .collect();
            let mut v_atom: Vec<Poly> = (0..nat).map(|_| Poly::zero(table)).collect();
            for i in 0..nat {
                for j in 0..nat {
                    // No `i == j` skip: a periodic self-image pair is the same
                    // generic product at `j = i` (the potential `Σ c[k+1][l]
                    // δq^k δq^l` is `∂/∂δq` of `½ Σ c[k][l] δq^k δq^l` because
                    // `c[k][l] = c[l][k]` there); a molecule's `pairs[i][i]` is
                    // empty.
                    if d4.pairs[i][j].is_empty() {
                        continue;
                    }
                    let c = &d4.pairs[i][j];
                    for k in 0..=order {
                        for l in 0..=order {
                            if k + l > order || k + l < 2 {
                                continue;
                            }
                            let product = powers[i][k].mul(table, &powers[j][l]);
                            // Potential on A = i: W_i^{(k+1)} W_j^{(l)}.
                            v_atom[i].add_scaled_assign(&product, c[k + 1][l]);
                            // Energy: ½ W_i^{(k)} W_j^{(l)}, degree ≥ 3.
                            if k + l >= 3 {
                                energy.add_scaled_assign(&product, 0.5 * c[k][l]);
                            }
                        }
                    }
                }
            }
            let mut v_shell: Vec<Poly> = Vec::with_capacity(nshell);
            for s in 0..nshell {
                v_shell.push(v_atom[ch.shell_atoms[s]].clone());
            }
            d4_shell = Some(v_shell);
        }

        // --- AO maps, per multi-index of degree n ---------------------------
        let overlap = &potential.overlap;
        let ao_shell = &potential.ao_shell;
        for (slot, a) in range.enumerate() {
            remainder[slot] += energy.coefficient(a);
            if let Some(v) = charge_orders.as_ref() {
                let potential_a: Vec<f64> = v.iter().map(|p| p.coefficient(a)).collect();
                // The plain map, as `restricted_g_matrix` uses for this group.
                add_shell_potential_to_ao(&mut nonlinear[slot], overlap, ao_shell, &potential_a)?;
            }
            if let Some(v) = first_order.as_ref() {
                let potential_a: Vec<f64> = v.iter().map(|p| p.coefficient(a)).collect();
                if ch.population_sign_first_order {
                    add_shell_population_potential_to_ao(
                        &mut nonlinear[slot],
                        overlap,
                        ao_shell,
                        &potential_a,
                    )?;
                } else {
                    add_shell_potential_to_ao(
                        &mut nonlinear[slot],
                        overlap,
                        ao_shell,
                        &potential_a,
                    )?;
                }
            }
            if let Some(v) = d4_shell.as_ref() {
                let potential_a: Vec<f64> = v.iter().map(|p| p.coefficient(a)).collect();
                if ch.population_sign_charge {
                    add_shell_population_potential_to_ao(
                        &mut nonlinear[slot],
                        overlap,
                        ao_shell,
                        &potential_a,
                    )?;
                } else {
                    add_shell_potential_to_ao(
                        &mut nonlinear[slot],
                        overlap,
                        ao_shell,
                        &potential_a,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// The exchange remainders of degree `n` (module docs).
    fn exchange_remainders(
        &mut self,
        state: &ElectronicState,
        potential: &GeneratedSccPotential,
        n: usize,
        nonlinear: &mut [Matrix],
        remainder: &mut [f64],
    ) -> Result<()> {
        let Some(exchange) = self.exchange.as_mut() else {
            return Ok(());
        };
        let table = &self.table;
        let range = table.degree_range(n);
        let zero_shell = Matrix::zeros(exchange.nshell, exchange.nshell);
        let zero_atom = Matrix::zeros(exchange.nat, exchange.nat);
        for (slot, a) in range.enumerate() {
            let mut lambda_sum = Matrix::zeros(self.base_fock.nrows(), self.base_fock.ncols());
            for (b, c) in table.pairs_summing_to(a) {
                if b == 0 || c == 0 {
                    continue;
                }
                // Direct: K_{Λ_c}[P_b] (density index b, coefficient index c).
                let density_b = self.densities[b]
                    .as_ref()
                    .ok_or_else(|| missing("a lower-order density coefficient"))?;
                let (lambda_c, ri_c) = exchange.lambda[c]
                    .as_ref()
                    .ok_or_else(|| missing("a lower-order exchange coefficient"))?;
                let direct = kfock_unified(
                    density_b,
                    &potential.overlap,
                    &zero_shell,
                    &zero_atom,
                    lambda_c,
                    ri_c,
                    &potential.ao_shell,
                    &exchange.ao_atom,
                )?;
                nonlinear[slot].add_assign(&direct)?;
                exchange.direct.insert((b, c), direct);
                // λ-response: ½[vsh(P_b + P_c) − vsh(P_b) − vsh(P_c)] (b ≠ c),
                // vsh(P_b) for b == c.
                if b == c {
                    lambda_sum.add_assign(
                        exchange.vsh[b]
                            .as_ref()
                            .ok_or_else(|| missing("a lower-order λ-response"))?,
                    )?;
                } else {
                    let key = (b.min(c), b.max(c));
                    if let std::collections::hash_map::Entry::Vacant(slot) =
                        exchange.vsh_pair.entry(key)
                    {
                        let mut sum = self.densities[key.0]
                            .clone()
                            .ok_or_else(|| missing("a lower-order density coefficient"))?;
                        sum.add_assign(
                            self.densities[key.1]
                                .as_ref()
                                .ok_or_else(|| missing("a lower-order density coefficient"))?,
                        )?;
                        slot.insert(lambda_response_fock(potential, state, &sum)?);
                    }
                    let mut pair = exchange.vsh_pair[&key].clone();
                    pair.add_scaled_assign(exchange.vsh[b].as_ref().expect("checked"), -1.0)?;
                    pair.add_scaled_assign(exchange.vsh[c].as_ref().expect("checked"), -1.0)?;
                    lambda_sum.add_scaled_assign(&pair, 0.5)?;
                }
            }
            nonlinear[slot].add_assign(&lambda_sum)?;
            // Energy: ½ Σ_{b+c+d=a, all ≠ 0} Tr(P_b K_{Λ_d}[P_c]).
            let mut e = 0.0;
            for (b, c, d) in table.triples_summing_to(a) {
                if b == 0 || c == 0 || d == 0 {
                    continue;
                }
                let direct = exchange.direct.get(&(c, d)).ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "TaylorFunctional: the exchange direct term ({c}, {d}) of degree {} \
                         was not formed before degree {n}",
                        table.degree(c) + table.degree(d)
                    ))
                })?;
                let density_b = self.densities[b].as_ref().expect("checked");
                e += 0.5 * density_b.trace_product(direct)?;
            }
            remainder[slot] += e;
        }
        Ok(())
    }

    /// `K[P_α]` (cached by [`Self::set_density`]).
    pub fn kernel_image(&self, i: usize) -> Result<&Matrix> {
        self.kernel
            .get(i)
            .and_then(Option::as_ref)
            .ok_or_else(|| missing(&format!("K[P_{i}] (coefficient {i} not supplied)")))
    }

    /// `N_α` (formed by [`Self::remainders_at_degree`]).
    pub fn nonlinear_fock(&self, i: usize) -> Result<&Matrix> {
        self.nonlinear
            .get(i)
            .and_then(Option::as_ref)
            .ok_or_else(|| missing(&format!("N_{i} (remainders of its degree not formed)")))
    }

    /// `F_α = K[P_α] + N_α` for `|α| ≥ 1`.
    pub fn fock(&self, i: usize) -> Result<Matrix> {
        if i == 0 {
            return Ok(self.base_fock.clone());
        }
        let mut f = self.kernel_image(i)?.clone();
        f.add_assign(self.nonlinear_fock(i)?)?;
        Ok(f)
    }

    /// `E_α = Tr(F₀ P_α) + ½ Σ_{β+γ=α, β,γ≠0} Tr(P_β K[P_γ]) + R_α` for
    /// `|α| ≥ 1` (module docs); `0` at `α = 0`.
    pub fn energy(&self, i: usize) -> Result<f64> {
        if i == 0 {
            return Ok(0.0);
        }
        let density = self.densities[i]
            .as_ref()
            .ok_or_else(|| missing(&format!("P_{i} (coefficient {i} not supplied)")))?;
        let mut e = self.base_fock.trace_product(density)?;
        for (b, c) in self.table.pairs_summing_to(i) {
            if b == 0 || c == 0 {
                continue;
            }
            let p_b = self.densities[b].as_ref().expect("lower coefficient");
            e += 0.5 * p_b.trace_product(self.kernel_image(c)?)?;
        }
        e += self.remainder_energy[i]
            .ok_or_else(|| missing(&format!("R_{i} (remainders of its degree not formed)")))?;
        Ok(e)
    }

    /// `Tr(F₀ · X)` — the first-order energy response to a density variation.
    pub fn first_order_energy(&self, x: &Matrix) -> Result<f64> {
        self.base_fock.trace_product(x)
    }

    /// Evaluate the functional over a COMPLETE density sequence (index 0 the
    /// converged density), all degrees at once — the form the cross gates use.
    ///
    /// # Errors
    /// See [`Self::new`], [`Self::set_density`], [`Self::remainders_at_degree`].
    pub fn evaluate(
        state: &ElectronicState,
        potential: &mut GeneratedSccPotential,
        options: &GeneratedScfOptions,
        table: MultiIndexTable,
        densities: &[Matrix],
    ) -> Result<TaylorFunctionalValues> {
        if densities.len() != table.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "TaylorFunctional::evaluate".to_string(),
                expected: format!("{} density coefficients", table.len()),
                actual: format!("{}", densities.len()),
            });
        }
        let order = table.order();
        let mut functional = Self::new(state, potential, options, table)?;
        for (i, density) in densities.iter().enumerate() {
            functional.set_density(state, potential, options, i, density.clone())?;
        }
        for n in 1..=order {
            functional.remainders_at_degree(state, potential, n)?;
        }
        let n = functional.table.len();
        let nao = functional.base_fock.nrows();
        let mut fock = Vec::with_capacity(n);
        let mut nonlinear = Vec::with_capacity(n);
        let mut energy = Vec::with_capacity(n);
        for i in 0..n {
            fock.push(functional.fock(i)?);
            nonlinear.push(if i == 0 {
                Matrix::zeros(nao, nao)
            } else {
                functional.nonlinear_fock(i)?.clone()
            });
            energy.push(functional.energy(i)?);
        }
        Ok(TaylorFunctionalValues {
            fock,
            nonlinear,
            energy,
        })
    }
}

/// The production λ-response (vsh) Fock of one density — the quadratic
/// object polarized in the exchange remainders. Independent of the shell
/// charges handed to the components (the λ-adjoint of `½Tr(P K_Λ[P])` does
/// not read `Λ`), so the converged charges are passed.
fn lambda_response_fock(
    potential: &GeneratedSccPotential,
    state: &ElectronicState,
    density: &Matrix,
) -> Result<Matrix> {
    let q0 = state
        .charge_shell_charges
        .as_ref()
        .ok_or_else(|| missing("converged shell charges"))?;
    potential
        .unified_exchange_components(density, q0)?
        .map(|components| components.lambda_response_fock)
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "TaylorFunctional: the unified exchange components vanished mid-evaluation"
                    .to_string(),
            )
        })
}

/// The D4 pair coefficient tables `c[k][l] = Σ'_T Σ_refs d_AB(T) W_A^{(k)} W_B^{(l)}`
/// over the image set of the periodic SCF potential (module docs), `None`
/// when the potential carries no D4 model or the state no converged atomic
/// charges (the same `Ok(None)` arms as `d4_d2v_shell`).
fn d4_pair_data(
    potential: &GeneratedSccPotential,
    state: &ElectronicState,
    order: usize,
) -> Result<Option<D4Data>> {
    let Some(bundle) = potential.d4srev() else {
        return Ok(None);
    };
    let (Some(frequencies), Some(reference_tables)) = (
        bundle.frequencies.as_ref(),
        bundle.reference_tables.as_ref(),
    ) else {
        return Ok(None);
    };
    let Some(base_q_atom) = state.atomic_charges.as_ref() else {
        return Ok(None);
    };
    let molecule = &potential.molecule;
    let nat = molecule.len();
    let params = &bundle.parameters;
    let coordination = crate::coordination::d4_erf_coordination_numbers(
        &potential.parameters,
        molecule,
        7.5,
        40.0,
    )?;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let numbers = molecule.atomic_numbers();
    let tables: Vec<&D4ElementReferenceTable> = numbers
        .iter()
        .map(|&number| {
            reference_tables
                .iter()
                .find(|table| table.atomic_number == number)
                .ok_or_else(|| {
                    GxtbError::MissingParameter(format!("D4 reference table for Z={number}"))
                })
        })
        .collect::<Result<_>>()?;
    // The production screen (`d4srev_pairwise_scf_energy_potential`).
    const GWCUT: f64 = 1.0e-7;
    // PBC: the lattice sum of the periodic SCF potential, self-images
    // included — the image set the `g`/`h` kernels use
    // (`third_derivative::d4_charge_channel_images`); this
    // table summed the HOME cell only (`iat != jat`), so on a cell every D4
    // remainder was the molecular one. A molecule keeps its home-image loop
    // operation for operation (bit-identical).
    let (images, cutoff) = crate::response::third_derivative::d4_charge_channel_images(molecule)?;
    let mut pairs: Vec<Vec<Vec<Vec<f64>>>> = vec![vec![Vec::new(); nat]; nat];
    for iat in 0..nat {
        for jat in 0..nat {
            let distances = crate::response::third_derivative::d4_pair_image_distances(
                &positions, iat, jat, &images, cutoff,
            );
            if distances.is_empty() {
                continue;
            }
            let r4r2_i = tables[iat].states.first().map(|s| s.r4r2).unwrap_or(0.0);
            let r4r2_j = tables[jat].states.first().map(|s| s.r4r2).unwrap_or(0.0);
            let rdamp = (3.0 * r4r2_i * r4r2_j).sqrt();
            let orders_i = d4_weight_derivative_tables(
                coordination.values[iat],
                base_q_atom[iat],
                tables[iat],
                numbers[jat],
                order + 1,
            );
            let orders_j = d4_weight_derivative_tables(
                coordination.values[jat],
                base_q_atom[jat],
                tables[jat],
                numbers[iat],
                order,
            );
            // The r-independent reference integrals, once per ordered pair
            // rather than once per image.
            let mut references = Vec::new();
            for (iref, state_i) in tables[iat].states.iter().enumerate() {
                for (jref, state_j) in tables[jat].states.iter().enumerate() {
                    let wi = &orders_i[iref];
                    let wj = &orders_j[jref];
                    if wi[0].abs() * wj[0].abs() < GWCUT {
                        continue;
                    }
                    let ref_c6 = d4_dynamic_polarizability_integral(
                        frequencies,
                        &state_i.polarizability,
                        &state_j.polarizability,
                    )?;
                    references.push((iref, jref, ref_c6));
                }
            }
            let mut c = vec![vec![0.0; order + 1]; order + 2];
            for &r in &distances {
                let damp = d4_screened_damping(r, rdamp, *params);
                let dispmat_scale =
                    -(params.base.s6 * damp.inv_reff6 + params.base.s8 * damp.inv_reff8);
                for &(iref, jref, ref_c6) in &references {
                    let wi = &orders_i[iref];
                    let wj = &orders_j[jref];
                    let dispmat = dispmat_scale * ref_c6;
                    for k in 0..=order + 1 {
                        for l in 0..=order {
                            c[k][l] += dispmat * wi[k] * wj[l];
                        }
                    }
                }
            }
            pairs[iat][jat] = c;
        }
    }
    Ok(Some(D4Data { nat, pairs }))
}

/// `∂^k W/∂q^k` for `k = 0..=kmax`, per reference state, of the D4-S-rev
/// pairwise weight `W = G(CN)·ζ(q)` at FIXED coordination number: `k = 0`
/// from the production value path (charge scaling on), `k ≥ 1` as
/// `G · ζ^{(k)}` with `G` the charge-scaling-free value and `ζ^{(k)}` from
/// [`d4_zeta_derivative_table`].
pub fn d4_weight_derivative_tables(
    cn: f64,
    q: f64,
    table: &D4ElementReferenceTable,
    partner_atomic_number: u8,
    kmax: usize,
) -> Vec<Vec<f64>> {
    let values = d4srev_pairwise_reference_weight_values(cn, q, table, partner_atomic_number, true);
    let gaussians =
        d4srev_pairwise_reference_weight_values(cn, q, table, partner_atomic_number, false);
    table
        .states
        .iter()
        .enumerate()
        .map(|(idx, state)| {
            let zeta = d4_zeta_derivative_table(
                q,
                state.charge,
                state.weight.a0,
                state.weight.a1,
                state.weight.x0,
                state.weight.k,
                kmax,
            );
            let mut row = Vec::with_capacity(kmax + 1);
            row.push(values[idx]);
            for k in 1..=kmax {
                row.push(gaussians[idx] * zeta[k]);
            }
            row
        })
        .collect()
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("TaylorFunctional requires the {what}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::formula::{
        d2switch_first_order_dq, d3switch_first_order_dq, dswitch_first_order_dq,
    };
    use crate::integrals::GeneratedScfState;
    use crate::jet::{Jet1x4, Jet2x4, Jet3x2};
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::fourth_kernel::restricted_h_trilinear;
    use crate::response::third_derivative::{
        restricted_g_bilinear, restricted_g_matrix, third_order_kernel_channels,
    };

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// A DISTORTED water (bohr): no symmetry, so every channel and every
    /// mixed coefficient is non-trivial.
    fn distorted_water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.031, -0.017, -0.121],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.214, 1.611, 1.052],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.148, -1.372, 1.219],
                },
            ],
            0,
        )
        .expect("distorted water")
    }

    fn tight_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-12);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-10);
        options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-10);
        options
    }

    fn converged(options: &GeneratedScfOptions) -> GeneratedScfState {
        calculator()
            .generate_scf_state(&distorted_water(), options.clone())
            .expect("SCF")
    }

    fn random_symmetric(n: usize, seed: u64, scale: f64) -> Matrix {
        let mut state = seed.max(1);
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as f64 / u64::MAX as f64) - 0.5
        };
        let mut m = Matrix::zeros(n, n);
        for r in 0..n {
            for c in r..n {
                let v = scale * next();
                m[(r, c)] = v;
                m[(c, r)] = v;
            }
        }
        m
    }

    fn max_abs_difference(a: &Matrix, b: &Matrix) -> f64 {
        let mut worst = 0.0_f64;
        for r in 0..a.nrows() {
            for c in 0..a.ncols() {
                worst = worst.max((a[(r, c)] - b[(r, c)]).abs());
            }
        }
        worst
    }

    fn asymmetry(m: &Matrix) -> f64 {
        max_abs_difference(m, &m.transpose())
    }

    // -- the table ----------------------------------------------------------

    /// The runtime ordering is the `jet::tables` ordering, index for index.
    #[test]
    fn table_ordering_matches_the_jet_engine() {
        let t = MultiIndexTable::new(2, 4).expect("table");
        assert_eq!(t.len(), 15);
        for (i, alpha) in Jet2x4::MULTI_INDEX.iter().enumerate() {
            assert_eq!(t.multi_index(i), &alpha[..], "index {i}");
            assert_eq!(t.index_of(alpha), Some(i));
            assert_eq!(t.factorial(i), Jet2x4::FACTORIAL[i]);
        }
        let t3 = MultiIndexTable::new(3, 2).expect("table");
        for (i, alpha) in Jet3x2::MULTI_INDEX.iter().enumerate() {
            assert_eq!(t3.multi_index(i), &alpha[..], "index {i}");
        }
        for i in 0..t3.len() {
            for j in 0..t3.len() {
                let expected = Jet3x2::PRODUCT[i][j];
                let got = t3.sum(i, j);
                if expected == u16::MAX {
                    assert_eq!(got, None);
                } else {
                    assert_eq!(got, Some(expected as usize));
                }
            }
        }
        assert_eq!(t3.degree_range(0), 0..1);
        assert_eq!(t3.degree_range(1), 1..4);
        assert_eq!(t3.degree_range(2), 4..10);
        assert_eq!(t3.unit(2), Some(3));
        assert!(MultiIndexTable::new(0, 2).is_err());
        assert!(MultiIndexTable::new(2, 0).is_err());
        // Convolution partners of (1,1) in D=2: (0,ab),(a,b),(b,a),(ab,0).
        let ab = t.index_of(&[1, 1]).unwrap();
        let pairs = t.pairs_summing_to(ab);
        assert_eq!(pairs.len(), 4);
        assert!(pairs.contains(&(0, ab)) && pairs.contains(&(1, 2)) && pairs.contains(&(2, 1)));
        // Each of the two unit factors of (1,1) goes to one of three slots: 3² = 9.
        assert_eq!(t.triples_summing_to(ab).len(), 9);
    }

    /// Polynomial products agree with `Jet2x4` products coefficient for
    /// coefficient (both are the same truncated convolution).
    #[test]
    fn poly_products_match_jet_products() {
        let t = MultiIndexTable::new(2, 4).expect("table");
        let coeffs = |seed: u64| -> Vec<f64> {
            let mut s = seed;
            (0..15)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s as f64 / u64::MAX as f64) - 0.5
                })
                .collect()
        };
        let a = coeffs(11);
        let b = coeffs(23);
        let pa = Poly::from_coefficients(&t, a.clone()).unwrap();
        let pb = Poly::from_coefficients(&t, b.clone()).unwrap();
        let product = pa.mul(&t, &pb);
        // Rebuild the same polynomials as Jets: Σ c_α λ^α.
        let jet_of = |c: &[f64]| -> Jet2x4 {
            let x = Jet2x4::variable(0.0, 0);
            let y = Jet2x4::variable(0.0, 1);
            let mut total = Jet2x4::constant(0.0);
            for (i, alpha) in Jet2x4::MULTI_INDEX.iter().enumerate() {
                let term = (0..alpha[0]).fold(Jet2x4::constant(c[i]), |t, _| t * x);
                let term = (0..alpha[1]).fold(term, |t, _| t * y);
                total += term;
            }
            total
        };
        let jet_product = jet_of(&a) * jet_of(&b);
        let mut worst = 0.0_f64;
        for (i, alpha) in Jet2x4::MULTI_INDEX.iter().enumerate() {
            let reference = jet_product.derivative(alpha).unwrap() / Jet2x4::FACTORIAL[i];
            worst = worst.max((product.coefficient(i) - reference).abs());
        }
        assert!(worst <= 1.0e-15, "poly vs jet product: {worst:e}");
        let cube = pa.pow(&t, 3);
        let cube_ref = pa.mul(&t, &pa).mul(&t, &pa);
        assert_eq!(cube, cube_ref);
    }

    // -- the derivative tables ----------------------------------------------

    /// The closed-form switch table equals the `Jet1x4` read-out of the
    /// production value path (orders 1–4) and the hand-written first, second
    /// and third derivatives; the tanh series equals the `Jet1x4` `tanh`.
    #[test]
    fn derivative_tables_match_the_jet_engine() {
        let (kdis, kx, ks) = (0.35, 1.7, 0.4);
        let mut worst = 0.0_f64;
        for &q in &[-0.63, -0.21, 0.0, 0.17, 0.42, 0.95] {
            let table = switch_derivative_table(q, kdis, kx, ks, 7);
            let jet = first_order_switch(Jet1x4::variable(q, 0), kdis, kx, ks);
            for k in 0..=4u8 {
                let reference = jet.derivative(&[k]).unwrap();
                let scale = reference.abs().max(1.0);
                worst = worst.max((table[k as usize] - reference).abs() / scale);
            }
            for (k, hand) in [
                (1, dswitch_first_order_dq(q, kdis, kx, ks)),
                (2, d2switch_first_order_dq(q, kdis, kx, ks)),
                (3, d3switch_first_order_dq(q, kdis, kx, ks)),
            ] {
                let scale = hand.abs().max(1.0);
                worst = worst.max((table[k] - hand).abs() / scale);
            }
            // Orders 5–7 exist and are finite (the closed form has no truncation).
            assert!(table[5].is_finite() && table[6].is_finite() && table[7].is_finite());
            assert_eq!(table.len(), 8);
        }
        for &u in &[-1.3, -0.2, 0.0, 0.45, 1.1] {
            let series = tanh_series(u, 6);
            let jet = Jet1x4::variable(u, 0).tanh();
            for k in 0..=4u8 {
                let reference = jet.derivative(&[k]).unwrap() / Jet1x4::FACTORIAL[k as usize];
                worst = worst.max((series[k as usize] - reference).abs());
            }
            // ζ table against the Jet1x4 value path of `d4_zeta_tanh`.
            let (xref, a0, a1, x0, k) = (0.3, 1.0, 0.7, -0.2, 2.1);
            let zeta = d4_zeta_derivative_table(u, xref, a0, a1, x0, k, 5);
            let jet_zeta = d4_zeta_tanh(Jet1x4::variable(u, 0), xref, a0, a1, x0, k);
            for m in 0..=4u8 {
                let reference = jet_zeta.derivative(&[m]).unwrap();
                let scale = reference.abs().max(1.0);
                worst = worst.max((zeta[m as usize] - reference).abs() / scale);
            }
        }
        eprintln!(
            "arbitrary-order response derivative tables vs Jet1x4 / hand-written: {worst:.3e}"
        );
        assert!(worst <= 1.0e-12, "derivative tables: {worst:e}");
    }

    /// The D4 weight table `W^{(k)}` equals the `Jet1x4` read-out of the
    /// production value path with CN seeded constant (orders 0–4) on the
    /// real reference tables of the fixture.
    #[test]
    fn d4_weight_tables_match_the_jet_engine() {
        let options = tight_options();
        let generated = converged(&options);
        let bundle = generated.scc_potential.d4srev().expect("D4 bundle");
        let tables = bundle.reference_tables.as_ref().expect("reference tables");
        let mut worst = 0.0_f64;
        let mut compared = 0usize;
        for table in tables
            .iter()
            .filter(|t| t.atomic_number == 8 || t.atomic_number == 1)
        {
            for &(cn, q) in &[(1.9, -0.31), (0.97, 0.12), (2.3, 0.0)] {
                let mine = d4_weight_derivative_tables(cn, q, table, 1, 6);
                let jets = d4srev_pairwise_reference_weight_values(
                    Jet1x4::constant(cn),
                    Jet1x4::variable(q, 0),
                    table,
                    1,
                    true,
                );
                for (idx, jet) in jets.iter().enumerate() {
                    for k in 0..=4u8 {
                        let reference = jet.derivative(&[k]).unwrap();
                        let scale = reference.abs().max(1.0e-3);
                        worst = worst.max((mine[idx][k as usize] - reference).abs() / scale);
                        compared += 1;
                    }
                    assert!(mine[idx][5].is_finite() && mine[idx][6].is_finite());
                }
            }
        }
        assert!(compared >= 20, "only {compared} coefficients compared");
        eprintln!(
            "arbitrary-order response D4 weight tables vs Jet1x4: {worst:.3e} over {compared}"
        );
        assert!(worst <= 1.0e-12, "D4 weight tables: {worst:e}");
    }

    // -- the registry -------------------------------------------------------

    /// The remainder channels of this module are EXACTLY the third-order
    /// kernel channels (`{degree ≥ 3} ∪ {None}`): every channel with a
    /// non-linear remainder is marked `RCHANNEL:` in `TaylorFunctional::new`
    /// and the scraped set equals `third_order_kernel_channels`.
    #[test]
    fn remainder_channels_match_the_registry() {
        let source = include_str!("taylor_fock.rs");
        let mut found: Vec<&str> = source
            .lines()
            .filter_map(|line| line.trim().strip_prefix("// RCHANNEL: "))
            .collect();
        found.sort_unstable();
        found.dedup();
        let mut expected: Vec<&str> = third_order_kernel_channels().to_vec();
        expected.sort_unstable();
        assert_eq!(found, expected);
    }

    // -- the kernel-hierarchy check kernel-hierarchy cross-check (design §4b (vi)) ---------------

    /// design §4b (vi), in the kernel-hierarchy check form ONLY: seed the density LINEARLY,
    /// `P(λ) = P₀ + λX` (higher coefficients zero), then `F_1 = K[X]`
    /// (`N_1 ≡ 0` bit for bit), `F_2 = ½ g[X,X]` and `F_3 = ⅙ h[X,X,X]`
    /// against the hand-written kernels, at `≤ 1e-12`; and, with two and
    /// three directions, the bilinear `F_(1,1) = g[X,Y]` and the trilinear
    /// `F_(1,1,1) = h[X,Y,Z]`, `F_(2,1) = ½ h[X,X,Y]`. Run with the default
    /// channel set and with the γ3-onsite channel switched on.
    #[test]
    fn linear_seed_reproduces_the_g_and_h_kernels() {
        for onsite in [false, true] {
            let mut options = tight_options();
            options.include_third_order_onsite_charge = onsite;
            let mut generated = converged(&options);
            let p0 = generated.electronic_state.density.clone().expect("density");
            let nao = p0.nrows();
            let x = random_symmetric(nao, 101, 0.08);
            let y = random_symmetric(nao, 103, 0.06);
            let z = random_symmetric(nao, 107, 0.07);
            let zero = Matrix::zeros(nao, nao);

            let (g_xx, g_xy, h_xxx, h_xxy, h_xyz) = {
                let state = &generated.electronic_state;
                let potential = &generated.scc_potential;
                (
                    restricted_g_matrix(state, potential, &options, &x).expect("g[X,X]"),
                    restricted_g_bilinear(state, potential, &options, &x, &y).expect("g[X,Y]"),
                    restricted_h_trilinear(state, potential, &options, &x, &x, &x)
                        .expect("h[X,X,X]"),
                    restricted_h_trilinear(state, potential, &options, &x, &x, &y)
                        .expect("h[X,X,Y]"),
                    restricted_h_trilinear(state, potential, &options, &x, &y, &z)
                        .expect("h[X,Y,Z]"),
                )
            };
            let kernel_x = cpscf_analytic_kernel_apply(
                &generated.electronic_state,
                &mut generated.scc_potential,
                &options,
                &x,
            )
            .expect("K[X]");

            // D = 1, order 3.
            let table = MultiIndexTable::new(1, 3).unwrap();
            let values = TaylorFunctional::evaluate(
                &generated.electronic_state,
                &mut generated.scc_potential,
                &options,
                table,
                &[p0.clone(), x.clone(), zero.clone(), zero.clone()],
            )
            .expect("functional");
            assert_eq!(
                values.nonlinear[1].max_abs(),
                0.0,
                "N_1 must vanish identically"
            );
            let f1 = max_abs_difference(&values.fock[1], &kernel_x);
            let scale_g = g_xx.max_abs();
            let scale_h = h_xxx.max_abs();
            let f2 = max_abs_difference(&values.fock[2], &g_xx.scaled(0.5));
            let f3 = max_abs_difference(&values.fock[3], &h_xxx.scaled(1.0 / 6.0));
            let asym = values.fock.iter().map(asymmetry).fold(0.0_f64, f64::max);
            eprintln!(
                "arbitrary-order response the kernel-hierarchy check (onsite={onsite}): |F_1 − K[X]| = {f1:.3e}; |F_2 − ½g| = {f2:.3e} \
                 (|g| = {scale_g:.3e}); |F_3 − ⅙h| = {f3:.3e} (|h| = {scale_h:.3e}); \
                 asymmetry {asym:.3e}"
            );
            assert!(scale_g > 1.0e-4 && scale_h > 1.0e-6, "vacuous kernels");
            assert!(f1 == 0.0, "F_1 is K[X] by construction: {f1:e}");
            assert!(f2 <= 1.0e-12 * scale_g, "F_2 vs ½g: {f2:e}");
            assert!(f3 <= 1.0e-12 * scale_h, "F_3 vs ⅙h: {f3:e}");
            assert!(
                asym <= 1.0e-14 * scale_g.max(1.0),
                "F_α not symmetric: {asym:e}"
            );

            // D = 2, order 2: the bilinear g.
            let table = MultiIndexTable::new(2, 2).unwrap();
            let ab = table.index_of(&[1, 1]).unwrap();
            let values = TaylorFunctional::evaluate(
                &generated.electronic_state,
                &mut generated.scc_potential,
                &options,
                table,
                &[
                    p0.clone(),
                    x.clone(),
                    y.clone(),
                    zero.clone(),
                    zero.clone(),
                    zero.clone(),
                ],
            )
            .expect("functional");
            let f_xy = max_abs_difference(&values.fock[ab], &g_xy);
            eprintln!(
                "arbitrary-order response the kernel-hierarchy check (onsite={onsite}): |F_(1,1) − g[X,Y]| = {f_xy:.3e} (|g| = {:.3e})",
                g_xy.max_abs()
            );
            assert!(
                f_xy <= 1.0e-12 * g_xy.max_abs(),
                "F_(1,1) vs g[X,Y]: {f_xy:e}"
            );

            // D = 3, order 3: the trilinear h and the (2,1) mixed coefficient.
            let table = MultiIndexTable::new(3, 3).unwrap();
            let abc = table.index_of(&[1, 1, 1]).unwrap();
            let aab = table.index_of(&[2, 1, 0]).unwrap();
            let mut densities = vec![zero.clone(); table.len()];
            densities[0] = p0.clone();
            densities[1] = x.clone();
            densities[2] = y.clone();
            densities[3] = z.clone();
            let values = TaylorFunctional::evaluate(
                &generated.electronic_state,
                &mut generated.scc_potential,
                &options,
                table,
                &densities,
            )
            .expect("functional");
            let f_xyz = max_abs_difference(&values.fock[abc], &h_xyz);
            let f_xxy = max_abs_difference(&values.fock[aab], &h_xxy.scaled(0.5));
            eprintln!(
                "arbitrary-order response the kernel-hierarchy check (onsite={onsite}): |F_(1,1,1) − h[X,Y,Z]| = {f_xyz:.3e}, \
                 |F_(2,1) − ½h[X,X,Y]| = {f_xxy:.3e} (|h| = {:.3e})",
                h_xyz.max_abs()
            );
            assert!(h_xyz.max_abs() > 1.0e-7, "vacuous h");
            assert!(
                f_xyz <= 1.0e-12 * h_xyz.max_abs(),
                "F_(1,1,1) vs h: {f_xyz:e}"
            );
            assert!(
                f_xxy <= 1.0e-12 * h_xxy.max_abs(),
                "F_(2,1) vs ½h: {f_xxy:e}"
            );
        }
    }

    /// The kernel-hierarchy check cross-check on a Γ CELL (the NaCl rock-salt pair, Cl off its
    /// inversion centre): `F_2 = ½ g[X,X]`, `F_3 = ⅙ h[X,X,X]` and
    /// `F_(1,1) = g[X,Y]` against the periodic `g`/`h` kernels, which are
    /// themselves gated against the density-Jet functional on a cell
    /// (`kernel_jet::periodic_gates`). `TaylorFunctional` is public, so a
    /// periodic state reaches it from the Rust API. Until its D4
    /// pair table summed the HOME cell only (`iat != jat`) while the SCF
    /// potential and the kernels sum the 60-bohr lattice with self-images:
    /// on this cell `F_2` missed the kernel by the lattice part of the D4
    /// sector. Non-vacuity: the D4 sector of `g` (the same kernel with the
    /// channel switched off on the same state) is asserted far above the gap.
    #[test]
    fn linear_seed_reproduces_the_periodic_g_and_h_kernels_on_a_cell() {
        let h_cell = 5.6 * 1.889_726_124_626_1 / 2.0;
        let crystal = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h_cell + 0.55, h_cell, h_cell],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(
            crate::periodic::Lattice::new([
                [0.0, h_cell, h_cell],
                [h_cell, 0.0, h_cell],
                [h_cell, h_cell, 0.0],
            ])
            .expect("fcc"),
        );
        let options = tight_options();
        let mut generated = calculator()
            .generate_scf_state(&crystal, options.clone())
            .expect("periodic SCF");
        let p0 = generated.electronic_state.density.clone().expect("density");
        let nao = p0.nrows();
        let x = random_symmetric(nao, 101, 0.08);
        let y = random_symmetric(nao, 103, 0.06);
        let zero = Matrix::zeros(nao, nao);
        let mut without_d4 = options.clone();
        without_d4.include_d4 = false;
        let (g_xx, g_xy, h_xxx, g_xx_no_d4) = {
            let state = &generated.electronic_state;
            let potential = &generated.scc_potential;
            (
                restricted_g_matrix(state, potential, &options, &x).expect("g[X,X]"),
                restricted_g_bilinear(state, potential, &options, &x, &y).expect("g[X,Y]"),
                restricted_h_trilinear(state, potential, &options, &x, &x, &x).expect("h[X,X,X]"),
                restricted_g_matrix(state, potential, &without_d4, &x).expect("g[X,X] without D4"),
            )
        };
        let d4_sector = max_abs_difference(&g_xx, &g_xx_no_d4);

        let table = MultiIndexTable::new(1, 3).unwrap();
        let values = TaylorFunctional::evaluate(
            &generated.electronic_state,
            &mut generated.scc_potential,
            &options,
            table,
            &[p0.clone(), x.clone(), zero.clone(), zero.clone()],
        )
        .expect("functional on the cell");
        let scale_g = g_xx.max_abs();
        let scale_h = h_xxx.max_abs();
        let f2 = max_abs_difference(&values.fock[2], &g_xx.scaled(0.5));
        let f3 = max_abs_difference(&values.fock[3], &h_xxx.scaled(1.0 / 6.0));

        let table = MultiIndexTable::new(2, 2).unwrap();
        let ab = table.index_of(&[1, 1]).unwrap();
        let values = TaylorFunctional::evaluate(
            &generated.electronic_state,
            &mut generated.scc_potential,
            &options,
            table,
            &[p0, x, y, zero.clone(), zero.clone(), zero],
        )
        .expect("bilinear functional on the cell");
        let f_xy = max_abs_difference(&values.fock[ab], &g_xy);
        eprintln!(
            "arbitrary-order response the kernel-hierarchy check on the NaCl cell: |F_2 − ½g| = {f2:.3e} (|g| = {scale_g:.3e}, D4 sector \
             {d4_sector:.3e}); |F_3 − ⅙h| = {f3:.3e} (|h| = {scale_h:.3e}); |F_(1,1) − g[X,Y]| = \
             {f_xy:.3e}"
        );
        assert!(scale_g > 1.0e-4 && scale_h > 1.0e-6, "vacuous kernels");
        assert!(
            d4_sector > 1.0e3 * f2.max(1.0e-12 * scale_g),
            "the D4 sector {d4_sector:.3e} does not dominate the gap {f2:.3e}: the gate would not \
             see a home-cell D4 table"
        );
        assert!(f2 <= 1.0e-12 * scale_g, "F_2 vs ½g on the cell: {f2:e}");
        assert!(f3 <= 1.0e-12 * scale_h, "F_3 vs ⅙h on the cell: {f3:e}");
        assert!(
            f_xy <= 1.0e-12 * g_xy.max_abs(),
            "F_(1,1) vs g[X,Y] on the cell: {f_xy:e}"
        );
    }

    /// The Euler identity along a general one-parameter density curve:
    /// `dE/dλ = Tr(F[P(λ)] P′(λ))` ⇒ `m E_m = Σ_{j+k=m} k Tr(F_j P_k)` with
    /// `F_0 = F₀`, for every `m` — the energy remainders `R` are the exact
    /// antiderivative of the Fock remainders `N` along the curve, channel by
    /// channel (a GENERAL polynomial density, all four coefficients random).
    #[test]
    fn energy_and_fock_coefficients_satisfy_the_euler_identity() {
        for onsite in [false, true] {
            let mut options = tight_options();
            options.include_third_order_onsite_charge = onsite;
            let mut generated = converged(&options);
            let p0 = generated.electronic_state.density.clone().expect("density");
            let nao = p0.nrows();
            let table = MultiIndexTable::new(1, 5).unwrap();
            let densities: Vec<Matrix> = (0..table.len())
                .map(|k| {
                    if k == 0 {
                        p0.clone()
                    } else {
                        random_symmetric(nao, 200 + k as u64, 0.05)
                    }
                })
                .collect();
            let values = TaylorFunctional::evaluate(
                &generated.electronic_state,
                &mut generated.scc_potential,
                &options,
                table.clone(),
                &densities,
            )
            .expect("functional");
            let mut worst = 0.0_f64;
            for m in 1..=table.order() {
                let mut rhs = 0.0;
                let mut scale = 0.0_f64;
                for j in 0..=m {
                    let k = m - j;
                    if k == 0 {
                        continue;
                    }
                    let term = k as f64 * values.fock[j].trace_product(&densities[k]).unwrap();
                    rhs += term;
                    scale = scale.max(term.abs());
                }
                let lhs = m as f64 * values.energy[m];
                let error = (lhs - rhs).abs() / scale.max(1.0e-30);
                eprintln!(
                    "arbitrary-order response Euler identity (onsite={onsite}) m={m}: m·E_m = {lhs:.12e}, \
                     Σ k Tr(F_j P_k) = {rhs:.12e}, rel {error:.3e}"
                );
                assert!(scale > 1.0e-8, "vacuous at m = {m}");
                worst = worst.max(error);
            }
            assert!(worst <= 1.0e-12, "Euler identity: {worst:e}");
        }
    }

    /// The incremental interface agrees with the all-at-once evaluation, and
    /// its guards fire (a coefficient supplied twice, a degree formed before
    /// its lower degrees, a read before the coefficient exists).
    #[test]
    fn the_incremental_interface_matches_evaluate_and_guards_its_order() {
        let options = tight_options();
        let mut generated = converged(&options);
        let p0 = generated.electronic_state.density.clone().expect("density");
        let nao = p0.nrows();
        let table = MultiIndexTable::new(2, 3).unwrap();
        let densities: Vec<Matrix> = (0..table.len())
            .map(|k| {
                if k == 0 {
                    p0.clone()
                } else {
                    random_symmetric(nao, 300 + k as u64, 0.05)
                }
            })
            .collect();
        let reference = TaylorFunctional::evaluate(
            &generated.electronic_state,
            &mut generated.scc_potential,
            &options,
            table.clone(),
            &densities,
        )
        .expect("functional");
        let mut functional = TaylorFunctional::new(
            &generated.electronic_state,
            &generated.scc_potential,
            &options,
            table.clone(),
        )
        .expect("functional");
        assert!(
            functional
                .set_density(
                    &generated.electronic_state,
                    &mut generated.scc_potential,
                    &options,
                    1,
                    densities[1].clone()
                )
                .is_err(),
            "a deviation before the base density"
        );
        assert!(
            functional
                .remainders_at_degree(&generated.electronic_state, &generated.scc_potential, 1)
                .is_err()
        );
        for n in 0..=table.order() {
            for i in table.degree_range(n) {
                functional
                    .set_density(
                        &generated.electronic_state,
                        &mut generated.scc_potential,
                        &options,
                        i,
                        densities[i].clone(),
                    )
                    .expect("set");
            }
            if n >= 1 {
                assert!(functional.fock(table.degree_range(n).start).is_err());
                functional
                    .remainders_at_degree(&generated.electronic_state, &generated.scc_potential, n)
                    .expect("remainders");
            }
        }
        assert!(
            functional
                .set_density(
                    &generated.electronic_state,
                    &mut generated.scc_potential,
                    &options,
                    1,
                    densities[1].clone()
                )
                .is_err(),
            "supplied twice"
        );
        let mut worst = 0.0_f64;
        for i in 1..table.len() {
            worst = worst.max(max_abs_difference(
                &functional.fock(i).unwrap(),
                &reference.fock[i],
            ));
            worst = worst.max((functional.energy(i).unwrap() - reference.energy[i]).abs());
        }
        assert_eq!(worst, 0.0, "incremental vs all-at-once: {worst:e}");
    }
}
