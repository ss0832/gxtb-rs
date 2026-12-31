// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The EXECUTABLE convention registry (design §0.4).
//!
//! Every sign, phase and normalization convention the response framework
//! relies on has an ID here (`CONV-*`), a doc comment stating the convention,
//! and a doctest that pins a NUMERICAL example of it. Tests and comments
//! elsewhere cite the ID; the stale-doc audits that motivated this module
//! (a `−i∂_b` that should have been `+i∂_b`, a `λ²/2` normalization that
//! doubled `F^{(aa)}`, a Nyquist-invisible conjugated phase, a factor 2–4 in
//! `C_44`) are each turned into a check that runs under `cargo test --doc`.
//!
//! The helpers below are deliberately tiny and pure (a 2×2 complex toy
//! algebra, no SCF): the point is that the registry is self-contained and
//! fast, and that the conventions are stated as formulas a reader can
//! evaluate by hand. Where a production function embodies the same
//! convention the unit tests at the bottom tie the two together
//! (`bloch_fold_2x2` vs `crate::periodic::complex::bloch_matrix`;
//! `StrainBasis::Engineering` vs `elastic::voigt_strain` in `strain_frame`).
//!
//! | ID | Convention | Where it matters |
//! |---|---|---|
//! | [`CONV_BLOCH`] | `M(k) = Σ_T M(T) e^{+ik·T}` | every fold/unfold, `D(q)` |
//! | [`CONV_ROWMOD`] | `δP_{(Lμ),(L+Tν)} = e^{iq·L} b(T)` | phased kernels, `δpop` |
//! | [`CONV_COLPHASE`] | AO map: column-cell phase `e^{+iq·T}` | Route A shell→AO map (trap 2) |
//! | [`CONV_POS`] | `X(T) = ⟨μ0\|(r−T)\|νT⟩`, `∂_kS = i(X†−X)` | d/dk field, Berry |
//! | [`CONV_METRIC`] | `g_mn = f_n(k) − f_m(k+q)` | the CG inner product |
//! | [`CONV_VOIGT`] | `StrainBasis` amplitude map | elastic constants ×2/×4 |
//! | [`CONV_TAYLOR`] | `c_α = ∂^αf/α!`, `derivative = α!·c_α` | Jet readout (§1.5) |
//! | [`CONV_DERIV`] | `X^{(ab)} = ∂²X/∂λ_a∂λ_b`, `λ_a²` carries `½X^{(aa)}` | 2n+1/2n+2 assembly |
//! | [`CONV_FRAME`] | `MixedDerivativeFrame`, `−δ_jβF_κi` per basis | Λ, Maxwell gate |

// ---------------------------------------------------------------------------
// Minimal complex toy algebra (doctest-facing; NOT a production numeric type)
// ---------------------------------------------------------------------------

/// A complex scalar for the convention examples: `re + i·im`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    /// `0`.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    /// `re + i·im`.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// `e^{iθ} = cos θ + i sin θ`.
    pub fn from_phase(theta: f64) -> Self {
        Self::new(theta.cos(), theta.sin())
    }

    /// `self · s` for real `s`.
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    /// Complex conjugate.
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// `i · self`.
    pub fn times_i(self) -> Self {
        Self::new(-self.im, self.re)
    }

    /// `|self|`.
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}

impl std::ops::Add for Complex {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }
}

impl std::ops::Sub for Complex {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self::new(self.re - other.re, self.im - other.im)
    }
}

impl std::ops::Mul for Complex {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }
}

/// A real 2×2 block (two AOs per cell in the chain toys).
pub type Block2 = [[f64; 2]; 2];
/// A complex 2×2 block.
pub type ComplexBlock2 = [[Complex; 2]; 2];

/// Elementwise `Σ_T e^{ikT} M(T)` for 1-D home-row blocks `(T, M(T))` with
/// `T` the Cartesian translation and `k` Cartesian ([`CONV_BLOCH`]).
pub fn bloch_fold_2x2(blocks: &[(f64, Block2)], k: f64) -> ComplexBlock2 {
    let mut out = [[Complex::ZERO; 2]; 2];
    for &(t, block) in blocks {
        let phase = Complex::from_phase(k * t);
        for m in 0..2 {
            for n in 0..2 {
                out[m][n] = out[m][n] + phase.scale(block[m][n]);
            }
        }
    }
    out
}

/// `∂_k M(k) = Σ_T (iT) e^{ikT} M(T)` — the k-derivative of the
/// [`CONV_BLOCH`] fold (equivalently `Σ_T T e^{ikT} M(T) = −i ∂_kM`).
pub fn bloch_k_derivative_2x2(blocks: &[(f64, Block2)], k: f64) -> ComplexBlock2 {
    let mut out = [[Complex::ZERO; 2]; 2];
    for &(t, block) in blocks {
        let phase = Complex::from_phase(k * t).times_i().scale(t);
        for m in 0..2 {
            for n in 0..2 {
                out[m][n] = out[m][n] + phase.scale(block[m][n]);
            }
        }
    }
    out
}

/// Conjugate transpose `M†`.
pub fn adjoint_2x2(m: &ComplexBlock2) -> ComplexBlock2 {
    let mut out = [[Complex::ZERO; 2]; 2];
    for row in 0..2 {
        for col in 0..2 {
            out[row][col] = m[col][row].conj();
        }
    }
    out
}

/// The row-cell modulation phase `e^{iq·L}` of [`CONV_ROWMOD`].
pub fn row_modulation_phase(q: [f64; 3], cell_l: [f64; 3]) -> Complex {
    Complex::from_phase(q[0] * cell_l[0] + q[1] * cell_l[1] + q[2] * cell_l[2])
}

/// The column-cell phase `e^{+iq·T}` of [`CONV_COLPHASE`].
pub fn column_cell_phase(q: [f64; 3], translation_t: [f64; 3]) -> Complex {
    row_modulation_phase(q, translation_t)
}

/// One home-row AO entry of a q-modulated shell-potential map,
/// `½ (δv_row + e^{+iq·T} δv_col) · S(T)_{μν}` ([`CONV_COLPHASE`]): the
/// column AO sits in cell `T` and carries the phase; the row AO sits in the
/// home cell. The production map multiplies this by its population-sign
/// factor (`−1` for the charge potential), which does not touch the phase.
pub fn phased_pair_potential_ao_entry(
    dv_row: f64,
    dv_col: f64,
    q: [f64; 3],
    translation_t: [f64; 3],
    overlap_t: f64,
) -> Complex {
    (column_cell_phase(q, translation_t).scale(dv_col) + Complex::new(dv_row, 0.0))
        .scale(0.5 * overlap_t)
}

/// The symmetric-site position operator of [`CONV_POS`],
/// `X(k)_{μν} = ½(τ_μ + τ_ν) S(k)_{μν} + (i/2) ∂_kS(k)_{μν}` (1-D toy: `τ`
/// the AO site coordinates in the home cell).
pub fn position_operator_symmetric_site_2x2(
    tau: [f64; 2],
    s_k: &ComplexBlock2,
    ds_k: &ComplexBlock2,
) -> ComplexBlock2 {
    let mut out = [[Complex::ZERO; 2]; 2];
    for m in 0..2 {
        for n in 0..2 {
            out[m][n] = s_k[m][n].scale(0.5 * (tau[m] + tau[n])) + ds_k[m][n].times_i().scale(0.5);
        }
    }
    out
}

/// The signed occupation-difference metric weight `g_mn = f_n(k) − f_m(k+q)`
/// of [`CONV_METRIC`] for a band pair `(m at k+q, n at k)`.
pub fn signed_occupation_metric(f_n_k: f64, f_m_kq: f64) -> f64 {
    f_n_k - f_m_kq
}

/// `n!` as a float (exact through `n = 22`; the response orders are ≤ 4).
pub fn factorial(n: u32) -> f64 {
    (1..=n).fold(1.0, |acc, i| acc * f64::from(i))
}

/// `α! = Π_d α_d!` for a multi-index.
pub fn multi_index_factorial(alpha: &[u32]) -> f64 {
    alpha.iter().map(|&a| factorial(a)).product()
}

/// [`CONV_TAYLOR`]: the derivative `∂^α f = α! · c_α` from a Taylor
/// coefficient.
pub fn taylor_to_derivative(alpha: &[u32], c_alpha: f64) -> f64 {
    multi_index_factorial(alpha) * c_alpha
}

/// [`CONV_TAYLOR`]: the Taylor coefficient `c_α = ∂^α f / α!` from a
/// derivative.
pub fn derivative_to_taylor(alpha: &[u32], derivative: f64) -> f64 {
    derivative / multi_index_factorial(alpha)
}

/// [`CONV_DERIV`]: the coefficient of `λ_a λ_b` in the expansion
/// `X = X⁰ + Σ_a λ_a X^a + ½ Σ_{ab} λ_a λ_b X^{(ab)} + …` given the mixed
/// partial `X^{(ab)}`: `½ X^{(aa)}` on the diagonal, `X^{(ab)}` off it (the
/// `½` is consumed by the `(a,b)` + `(b,a)` double count).
pub fn second_order_expansion_coefficient(a: usize, b: usize, x_ab: f64) -> f64 {
    if a == b { 0.5 * x_ab } else { x_ab }
}

// ---------------------------------------------------------------------------
// The registry
// ---------------------------------------------------------------------------

/// **CONV-BLOCH** — Bloch transform sign: `M(k) = Σ_T M(T) e^{+ik·T}` with
/// `k` CARTESIAN and `T` the Cartesian lattice translations; real space is
/// the home-row block `X(T) = X_{(0μ),(Tν)}`; the inverse is
/// `X(T) = Σ_k w_k e^{−ik·T} X(k)`. This is the convention of
/// `crate::periodic::complex::bloch_matrix` and of `D(q) = Σ_T Φ(T) e^{iq·T}`
/// (unit test below ties the toy to the production function).
///
/// ```
/// use gxtb_rs::response::conventions::bloch_fold_2x2;
/// // A chain with two AOs per cell, lattice constant 1, neighbours at T = ±1
/// // with M(−1) = M(+1)ᵀ (so the fold is Hermitian).
/// let m0 = [[0.5, 0.2], [0.2, -0.3]];
/// let m1 = [[0.1, 0.05], [0.02, 0.1]];
/// let m1t = [[0.1, 0.02], [0.05, 0.1]];
/// let k = std::f64::consts::FRAC_PI_2; // k·a = π/2 ⇒ e^{+ik·a} = +i
/// let mk = bloch_fold_2x2(&[(0.0, m0), (1.0, m1), (-1.0, m1t)], k);
/// // M(k)_{01} = M(0)_{01} + i·M(+1)_{01} − i·M(−1)_{01} = 0.2 + i(0.05 − 0.02).
/// assert!((mk[0][1].re - 0.2).abs() <= 1e-15);
/// assert!((mk[0][1].im - 0.03).abs() <= 1e-15);
/// // The opposite sign convention (e^{−ik·T}) would give 0.2 − 0.03i.
/// assert!((mk[1][0].im + 0.03).abs() <= 1e-15); // Hermitian partner
/// ```
pub const CONV_BLOCH: &str = "CONV-BLOCH";

/// **CONV-ROWMOD** — row-cell modulation of a q-perturbed quantity:
/// `X_{(Lμ),(L+Tν)} = e^{iq·L} X(T)`, i.e. the phase is carried by the ROW
/// cell `L` and the block itself is the home-row block. Its Bloch block is
/// the `(k+q, k)` matrix `X_q(k) = Σ_T X(T) e^{ik·T}`. Consequence (design §3
/// the phase sign of the dual population): the transposed partner of the entry `(0μ),(Tν)` is
/// `X_{(Tν),(0μ)} = e^{+iq·T} X(−T)_{νμ}` — with `e^{+iq·T}`, not
/// `e^{−iq·T}` (the latter belongs to the `−q` partner `X_q^†`). Invisible
/// at `q = 0` and `q = ½` where every phase is real (design §15(d)).
///
/// ```
/// use gxtb_rs::response::conventions::row_modulation_phase;
/// let q = [std::f64::consts::FRAC_PI_2, 0.0, 0.0]; // q·a = π/2 ⇒ e^{iq·a} = i
/// let b_plus = 0.5;  // b(T = +a)
/// let b_minus = 0.25; // b(T = −a)  (asymmetric on purpose)
/// // δP_{(L=1),(L+T=2)} = e^{iq·1} b(+a) = +0.5 i
/// let entry_12 = row_modulation_phase(q, [1.0, 0.0, 0.0]).scale(b_plus);
/// assert!(entry_12.re.abs() <= 1e-15 && (entry_12.im - 0.5).abs() <= 1e-15);
/// // The partner δP_{(T=1),(0)} = e^{+iq·T} b(−T) = +0.25 i (row cell L = T = 1).
/// let entry_10 = row_modulation_phase(q, [1.0, 0.0, 0.0]).scale(b_minus);
/// assert!(entry_10.re.abs() <= 1e-15 && (entry_10.im - 0.25).abs() <= 1e-15);
/// // A conjugated phase would have given −0.25 i here.
/// ```
pub const CONV_ROWMOD: &str = "CONV-ROWMOD";

/// **CONV-COLPHASE** — the shell→AO map of a q-modulated potential puts the
/// phase on the COLUMN cell (design §3, trap 2): with `δv_{(Lν)} = e^{iq·L} δv_ν`
/// the home-row AO block is
/// `δF(T)_{μν} = ½ (δv_{s(μ)} + e^{+iq·T} δv_{s(ν)}) S(T)_{μν}` (times the
/// production population-sign factor). The AES dipole/quadrupole channels
/// and the pair kernels of Route A carry the same `e^{+iq·T}`; onsite
/// channels carry no phase; the density-bilinear (exchange) channels are
/// `(0,T)`-block local.
///
/// ```
/// use gxtb_rs::response::conventions::phased_pair_potential_ao_entry;
/// let q = [std::f64::consts::FRAC_PI_2, 0.0, 0.0];
/// let t = [1.0, 0.0, 0.0];
/// // ½ (v_μ + e^{iq·T} v_ν) S(T) = ½ (1 + 2i) · 0.3 = 0.15 + 0.3 i
/// let entry = phased_pair_potential_ao_entry(1.0, 2.0, q, t, 0.3);
/// assert!((entry.re - 0.15).abs() <= 1e-15 && (entry.im - 0.3).abs() <= 1e-15);
/// // Putting the phase on the ROW instead gives ½ (2 + i)·0.3 = 0.3 + 0.15 i:
/// // a different number, which is what this ID pins.
/// let swapped = phased_pair_potential_ao_entry(2.0, 1.0, q, t, 0.3);
/// assert!((swapped.re - 0.3).abs() <= 1e-15 && (swapped.im - 0.15).abs() <= 1e-15);
/// // At q = 0 it collapses onto the real Γ map ½ (v_μ + v_ν) S(T).
/// let gamma = phased_pair_potential_ao_entry(1.0, 2.0, [0.0; 3], t, 0.3);
/// assert!((gamma.re - 0.45).abs() <= 1e-15 && gamma.im.abs() <= 1e-15);
/// ```
pub const CONV_COLPHASE: &str = "CONV-COLPHASE";

/// **CONV-POS** — the periodic position operator is KET-cell referenced
/// (design §6): `X^α(T) := ⟨μ,0| (r − T)_α |ν,T⟩`, `X(k) = Σ_T e^{ik·T} X(T)`.
/// In the symmetric-site approximation `X(T) ≈ ½(τ_μ + τ_ν − T) S(T)`, hence
/// `X(k) = ½(τ_μ + τ_ν) S(k) + (i/2) ∂_kS(k)` (using
/// `Σ_T T e^{ik·T} S(T) = −i ∂_kS`), and this `X` satisfies the identity
/// `∂_kS(k) = i (X(k)† − X(k))` — the numerical gate of §8.4. The Berry
/// relation reads `X(k) = +i ∂_b S(k, k+b)|_0`, `X†(k) = −i ∂_b S(k+b, k)|_0`.
///
/// ```
/// use gxtb_rs::response::conventions::{
///     adjoint_2x2, bloch_fold_2x2, bloch_k_derivative_2x2,
///     position_operator_symmetric_site_2x2,
/// };
/// // S(T) for T ∈ {−1, 0, +1} with S(−1) = S(+1)ᵀ ⇒ S(k) Hermitian.
/// let s0 = [[1.0, 0.2], [0.2, 1.0]];
/// let s1 = [[0.1, 0.05], [0.02, 0.1]];
/// let s1t = [[0.1, 0.02], [0.05, 0.1]];
/// let blocks = [(0.0, s0), (1.0, s1), (-1.0, s1t)];
/// let k = 0.7;
/// let s_k = bloch_fold_2x2(&blocks, k);
/// let ds_k = bloch_k_derivative_2x2(&blocks, k);
/// let x_k = position_operator_symmetric_site_2x2([0.0, 0.3], &s_k, &ds_k);
/// let x_dag = adjoint_2x2(&x_k);
/// for m in 0..2 {
///     for n in 0..2 {
///         // ∂_kS = i (X† − X)
///         let rhs = (x_dag[m][n] - x_k[m][n]).times_i();
///         assert!((rhs.re - ds_k[m][n].re).abs() <= 1e-14);
///         assert!((rhs.im - ds_k[m][n].im).abs() <= 1e-14);
///     }
/// }
/// // The identity is NOT satisfied by the bra-referenced sign (−(i/2)∂_kS):
/// let wrong = position_operator_symmetric_site_2x2([0.0, 0.3], &s_k, &{
///     let mut neg = ds_k;
///     for row in neg.iter_mut() { for v in row.iter_mut() { *v = v.scale(-1.0); } }
///     neg
/// });
/// let wrong_dag = adjoint_2x2(&wrong);
/// let probe = (wrong_dag[0][1] - wrong[0][1]).times_i();
/// assert!((probe.re - ds_k[0][1].re).abs() > 1e-3 || (probe.im - ds_k[0][1].im).abs() > 1e-3);
/// ```
pub const CONV_POS: &str = "CONV-POS";

/// **CONV-METRIC** — the response inner product is the SIGNED occupation
/// difference (design §2.2): for a band pair `(m at k+q, n at k)`,
/// `g_mn := f_n(k) − f_m(k+q)` and `⟨X,Y⟩_g := Σ_s Σ_k w_k Σ_mn g_mn Re(X̄_mn Y_mn)`.
/// Only in this metric is the kernel term self-adjoint
/// (`⟨X,K̃Y⟩_g = Tr[δP(X)ᴴ K[δP(Y)]]`) AND the diagonal positive on BOTH
/// blocks: resonant `g > 0, Δε > 0`; antiresonant `g < 0, Δε < 0`. The
/// `|f|`-weight-plus-sign-flip alternative is rejected (it breaks the
/// symmetry and CG converges to the wrong fixed point). At `q = 0`, RHF,
/// `g = 2` on the resonant block — a uniform power of two relative to the
/// legacy `2Σf_i X_ai Y_ai` weight (element weight 4), which is why the CG
/// ratios stay bit-identical. Pairs with `g = 0` are not in the system
/// and are excluded from the degeneracy screen.
///
/// ```
/// use gxtb_rs::response::conventions::signed_occupation_metric;
/// // Toy spectrum: ε(k) = [−0.5, 0.3], ε(k+q) = [−0.4, 0.2]; f = 2 (occ) / 0 (virt).
/// let (eps_k, f_k) = ([-0.5, 0.3], [2.0, 0.0]);
/// let (eps_kq, f_kq) = ([-0.4, 0.2], [2.0, 0.0]);
/// // Resonant: m = virtual at k+q, n = occupied at k.
/// let g_res = signed_occupation_metric(f_k[0], f_kq[1]);
/// let de_res = eps_kq[1] - eps_k[0];
/// assert_eq!(g_res, 2.0);
/// assert!(g_res * de_res > 0.0);
/// // Antiresonant: m = occupied at k+q, n = virtual at k — g and Δε BOTH flip.
/// let g_anti = signed_occupation_metric(f_k[1], f_kq[0]);
/// let de_anti = eps_kq[0] - eps_k[1];
/// assert_eq!(g_anti, -2.0);
/// assert!(g_anti * de_anti > 0.0);
/// // occ–occ / virt–virt pairs carry g = 0: absent from the equations.
/// assert_eq!(signed_occupation_metric(f_k[0], f_kq[0]), 0.0);
/// ```
pub const CONV_METRIC: &str = "CONV-METRIC";

/// **CONV-VOIGT** — the Voigt shear amplitude map is a TYPE,
/// `crate::response::strain_frame::StrainBasis` (design §1.4(e)):
/// `Engineering` (`γ_I = ε_ij + ε_ji`, amplitude sets `ε_ij = ε_ji = γ/2`;
/// the crate default of `elastic::voigt_strain`) versus `Tensor` (amplitude
/// sets `ε_ij = ε_ji = t`). Second derivatives with respect to tensor
/// amplitudes are 2× per shear index the engineering `C_IJ` (4× for `C_44`,
/// 2× for `C_14`); the elastic/TOEC/FOEC/Jet strain seeds all share the enum.
///
/// ```
/// use gxtb_rs::response::strain_frame::StrainBasis;
/// // Toy energy U = ½ C_44 γ_yz² with C_44 = 1 (engineering).
/// // In the tensor basis (ε_yz = ε_zy = t, γ = 2t) it reads U = 2 t², so ∂²U/∂t² = 4.
/// let c44_eng = StrainBasis::Engineering.second_derivative_to_engineering(3, 3, 1.0).unwrap();
/// let c44_from_tensor = StrainBasis::Tensor.second_derivative_to_engineering(3, 3, 4.0).unwrap();
/// assert_eq!(c44_eng, 1.0);
/// assert_eq!(c44_from_tensor, 1.0);
/// // A mixed normal–shear entry carries the factor 2 once.
/// assert_eq!(StrainBasis::Tensor.second_derivative_to_engineering(0, 3, 2.0).unwrap(), 1.0);
/// // The amplitude map itself: γ_yz = 0.1 sets ε_yz = ε_zy = 0.05 (engineering) or 0.1 (tensor).
/// let eng = StrainBasis::Engineering.tensor_from_voigt(&[0.0, 0.0, 0.0, 0.1, 0.0, 0.0]);
/// let ten = StrainBasis::Tensor.tensor_from_voigt(&[0.0, 0.0, 0.0, 0.1, 0.0, 0.0]);
/// assert_eq!((eng[1][2], eng[2][1]), (0.05, 0.05));
/// assert_eq!((ten[1][2], ten[2][1]), (0.1, 0.1));
/// assert_eq!(StrainBasis::default(), StrainBasis::Engineering);
/// ```
pub const CONV_VOIGT: &str = "CONV-VOIGT";

/// **CONV-TAYLOR** — Jet coefficients are Taylor-normalized,
/// `c_α = ∂^αf/α!` (graded-lex order), and the assembly layer only ever sees
/// `derivative(α) = α!·c_α` (design §1.5: `Normalization::{Taylor, Derivative}`
/// on the return type so `c` cannot be read as a derivative — the `a = b`
/// case `F^{(aa)} = 2 c_{(2)}` is exactly where the factor 2 went missing
/// before).
///
/// ```
/// use gxtb_rs::response::conventions::{
///     derivative_to_taylor, multi_index_factorial, taylor_to_derivative,
/// };
/// // f(x) = x² at order 2: Taylor coefficient c_2 = 1, derivative f'' = 2!·1 = 2.
/// assert_eq!(taylor_to_derivative(&[2], 1.0), 2.0);
/// assert_eq!(derivative_to_taylor(&[2], 2.0), 1.0);
/// // f(x, y) = x² y: c_(2,1) = 1 ⇒ ∂³f/∂x²∂y = 2!·1!·1 = 2.
/// assert_eq!(taylor_to_derivative(&[2, 1], 1.0), 2.0);
/// // f(x, y) = x y: c_(1,1) = 1 ⇒ ∂²f/∂x∂y = 1 (no factor — mixed indices are distinct).
/// assert_eq!(taylor_to_derivative(&[1, 1], 1.0), 1.0);
/// assert_eq!(multi_index_factorial(&[3, 2]), 12.0);
/// ```
pub const CONV_TAYLOR: &str = "CONV-TAYLOR";

/// **CONV-DERIV** — the mixed-partial convention (design §0.4):
/// `X^{(ab)} := ∂²X/∂λ_a∂λ_b` is the mixed partial ITSELF, so in the
/// expansion `X = X⁰ + Σ_a λ_a X^a + ½ Σ_{ab} λ_a λ_b X^{(ab)} + …` the `λ_a²`
/// coefficient is `½ X^{(aa)}` and the `λ_a λ_b` (`a ≠ b`) coefficient is
/// `X^{(ab)}`. The "`λ²/2` convention" `Ũ = ½ U^{(aa)}` is NOT adopted.
/// Consistency with [`CONV_TAYLOR`]: `c_{(2)} = ½ X^{(aa)}`, `c_{(1,1)} = X^{(ab)}`.
///
/// ```
/// use gxtb_rs::response::conventions::{derivative_to_taylor, second_order_expansion_coefficient};
/// // X(λ) = 3 λ_a² + 5 λ_a λ_b  ⇒  X^{(aa)} = 6, X^{(ab)} = 5.
/// assert_eq!(second_order_expansion_coefficient(0, 0, 6.0), 3.0); // λ_a² carries ½ X^{(aa)}
/// assert_eq!(second_order_expansion_coefficient(0, 1, 5.0), 5.0); // λ_a λ_b carries X^{(ab)}
/// // The same numbers through the Taylor normalization of CONV-TAYLOR.
/// assert_eq!(derivative_to_taylor(&[2], 6.0), 3.0);
/// assert_eq!(derivative_to_taylor(&[1, 1], 5.0), 5.0);
/// ```
pub const CONV_DERIV: &str = "CONV-DERIV";

/// **CONV-FRAME** — a mixed `(strain, position)` derivative names its frame,
/// `crate::response::strain_frame::MixedDerivativeFrame` (design §7):
/// `PreStrainAffine` (`r = (1+ε)(r⁰+u)`, fractional coordinates fixed — the
/// frame of `∂(Vσ)/∂R|cell` and of `Λ`) versus `PostStrainCartesian`
/// (`r = (1+ε)r⁰ + u`, the frame of the Cartesian force at the strained
/// geometry). They differ by the force term `−δ_jβ F_κi`, carried through
/// the [`CONV_VOIGT`] chain rule when the strain variable is a Voigt
/// amplitude: `−δ_iβ F_κi` (normal), `−w_I (δ_jβ F_κi + δ_iβ F_κj)` (shear,
/// `w_I` = ½ engineering / 1 tensor). Zero at equilibrium, NOT on a
/// pre-stressed fixture.
///
/// ```
/// use gxtb_rs::response::strain_frame::{MixedDerivativeFrame, StrainBasis};
/// let force = [1.0, 2.0, 3.0]; // F_κ, nonzero: not at equilibrium
/// // Voigt yz (i = y, j = z), β = z: −w (δ_zz F_y + δ_yz F_z) = −w F_y.
/// let eng = MixedDerivativeFrame::affine_force_correction(StrainBasis::Engineering, 3, 2, force).unwrap();
/// let ten = MixedDerivativeFrame::affine_force_correction(StrainBasis::Tensor, 3, 2, force).unwrap();
/// assert_eq!(eng, -1.0);
/// assert_eq!(ten, -2.0);
/// // Normal xx, β = x: −F_x; β = y: no correction.
/// assert_eq!(MixedDerivativeFrame::affine_force_correction(StrainBasis::Engineering, 0, 0, force).unwrap(), -1.0);
/// assert_eq!(MixedDerivativeFrame::affine_force_correction(StrainBasis::Engineering, 0, 1, force).unwrap(), 0.0);
/// // Frame conversion: post-strain Cartesian value 0.25 → pre-strain affine.
/// let pre = MixedDerivativeFrame::PostStrainCartesian
///     .convert(MixedDerivativeFrame::PreStrainAffine, StrainBasis::Engineering, 3, 2, force, 0.25)
///     .unwrap();
/// assert_eq!(pre, -0.75);
/// ```
pub const CONV_FRAME: &str = "CONV-FRAME";

/// Every registered convention ID, for audits that grep citations.
pub const ALL_CONVENTIONS: [&str; 9] = [
    CONV_BLOCH,
    CONV_ROWMOD,
    CONV_COLPHASE,
    CONV_POS,
    CONV_METRIC,
    CONV_VOIGT,
    CONV_TAYLOR,
    CONV_DERIV,
    CONV_FRAME,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Matrix;

    /// The toy fold and the PRODUCTION `bloch_matrix` share the CONV-BLOCH
    /// sign, entry by entry, at a k where the phase is genuinely complex.
    #[test]
    fn toy_fold_matches_production_bloch_matrix() {
        let m0 = [[0.5, 0.2], [0.2, -0.3]];
        let m1 = [[0.1, 0.05], [0.02, 0.1]];
        let m1t = [[0.1, 0.02], [0.05, 0.1]];
        let toy = bloch_fold_2x2(&[(0.0, m0), (1.0, m1), (-1.0, m1t)], 0.7);
        let to_matrix = |block: Block2| {
            let mut m = Matrix::zeros(2, 2);
            for i in 0..2 {
                for j in 0..2 {
                    m[(i, j)] = block[i][j];
                }
            }
            m
        };
        let production = crate::periodic::complex::bloch_matrix(
            &[to_matrix(m0), to_matrix(m1), to_matrix(m1t)],
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            [0.7, 0.0, 0.0],
        )
        .expect("bloch_matrix");
        for i in 0..2 {
            for j in 0..2 {
                let p = production[(i, j)];
                assert!((p.re - toy[i][j].re).abs() <= 1.0e-15, "({i},{j}) re");
                assert!((p.im - toy[i][j].im).abs() <= 1.0e-15, "({i},{j}) im");
            }
        }
        // And the complex part is really exercised (not a ±1-phase blind spot).
        assert!(toy[0][1].im.abs() > 1.0e-3);
    }

    #[test]
    fn complex_toy_algebra_is_consistent() {
        let z = Complex::new(0.3, -0.4);
        assert!((z.abs() - 0.5).abs() <= 1.0e-15);
        assert_eq!(z.times_i(), Complex::new(0.4, 0.3));
        assert_eq!(z * Complex::new(0.0, 1.0), z.times_i());
        assert_eq!((z.conj() * z).im, 0.0);
        assert_eq!(z + z - z, z);
        let e = Complex::from_phase(std::f64::consts::PI);
        assert!((e.re + 1.0).abs() <= 1.0e-15 && e.im.abs() <= 1.0e-15);
    }

    #[test]
    fn factorials_and_ids() {
        assert_eq!(factorial(0), 1.0);
        assert_eq!(factorial(4), 24.0);
        assert_eq!(multi_index_factorial(&[]), 1.0);
        assert_eq!(ALL_CONVENTIONS.len(), 9);
        for id in ALL_CONVENTIONS {
            assert!(id.starts_with("CONV-"));
        }
    }
}
