// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Monopole Ewald summation with tin-foil (conducting) boundary conditions
//! (`src/periodic/THEORY.md` §3).
//!
//! The pair-potential matrix `Γ_per` realizes the conditionally-convergent
//! `1/r` lattice sum for cell charges `{q_i}`:
//!
//! ```text
//!   E = ½ Σ_ij q_i q_j Γ_per[i][j]
//!   Γ_per[i][j] = Σ_T' erfc(α|r_ij+T|)/|r_ij+T|                (real)
//!               + (4π/V) Σ_{G≠0} e^{−G²/4α²}/G² cos(G·r_ij)    (reciprocal)
//!               − δ_ij 2α/√π                                    (self)
//!               − π/(α²V)                                       (G=0 background)
//! ```
//!
//! `Σ_T'` skips the `T=0, i=j` singular term. The background term makes
//! charged cells well-defined against the uniform neutralizing background and
//! vanishes from the energy for neutral cells. The bulk has no surface-dipole
//! term (tin-foil); for a slab (`T T F`) every kernel here, and every
//! derivative of one, contains `−(2π/V)(n̂·r)²`, which turns the sum over the
//! stack of copies into that of the slab alone (THEORY.md §13.5). The result is α-INDEPENDENT once the real/reciprocal sums are
//! converged — that independence is the module's primary self-test, alongside
//! the NaCl/CsCl Madelung constants.
//!
//! The SCC usage (THEORY.md §4) replaces the long-range `1/r` part of the
//! second-order γ matrix: `Γ_per` is k-independent classical electrostatics
//! of the BZ-integrated cell charges. The real-image bounds cover one
//! fractional cell of pair separation. Changing atomic representatives
//! reindexes the real sum and leaves each cosine invariant. On the strain
//! path any subtracted lattice translation deforms with the cell.
//! See [Ewald (1921)](https://doi.org/10.1002/andp.19213690304).
//!
//! # the periodic and strain Jet seeds genericization (design §1.3 (the periodic and strain Jet seeds), §1.4(e), §1.2)
//! [`EwaldSummationT`] carries the evaluator over a generic [`Scalar`], and
//! `EwaldSummation` is its `f64` instantiation — every production call site,
//! bit-identical. The four displacement kernels ([`EwaldSummationT::pair_potential`],
//! [`EwaldSummationT::field_kernel`], [`EwaldSummationT::field_gradient_kernel`],
//! [`EwaldSummationT::field_hessian_kernel`]) are generic, so seeding the
//! displacement and the lattice rows with a [`Jet`](crate::jet::Jet) gives
//! their Cartesian **and** strain derivatives to fourth order.
//!
//! ## Fixed α, fixed image / G set
//! [`EwaldSummation::lift`] rebuilds the `T`-valued image translations
//! `T(ε) = n·A(ε)`, reciprocal vectors `G(ε) = m·B(ε)`, prefactors
//! `A_G = (4π/V)e^{−G²/4α²}/G²` and background `π/(α²V)` from the SAME integer
//! triples and the SAME α as the `f64` evaluator. That is exact, not an
//! approximation: the tolerance-converged energy is α-INDEPENDENT (the module's
//! primary self-test) and, at converged cutoffs, insensitive to the image/G set
//! at the tolerance level, so differentiating at fixed α and fixed sets is the
//! derivative of the converged object — the same convention the existing
//! `stress` / `*_strain` gates use. The α-invariance gate of
//! [`crate::jet`]`::periodic_slice` checks it on the derivatives too.
//!
//! ## The reciprocal phase `G·r` (design §1.4(e), plan the strain-only constancy of G·r)
//! Under a PURE-strain seed `G(ε)·r(ε) = G⁰·r⁰` exactly
//! (`G(ε) = (1+ε)^{−T}G⁰`, `r(ε) = (1+ε)r⁰`), so its ε-direction Jet
//! components are identically zero; [`ReciprocalPhase::StrainInvariant`]
//! takes the phase from the base point and skips both the algebra and its
//! rounding. In a MIXED `(R, ε)` seed the `u`-direction component of
//! `G·(r⁰+u)` SURVIVES, so the constification is NOT blanket:
//! [`ReciprocalPhase::General`] — the default — keeps the full Jet algebra
//! there. `mod legacy` holds the pre-the periodic and strain Jet seeds `f64` kernel bodies verbatim.

use super::lattice::{
    ImageT, Lattice, cartesian_from_fractional_rows, det, dot, fractional_from_cartesian_rows,
    norm3, reciprocal as reciprocal_rows_of, translation_rows,
};
use super::neighbors::{lattice_translations_iter, lattice_translations_iter_bulk};
use crate::error::{GxtbError, Result};
use crate::formula::special::erfc;
use crate::jet::{LhsOps, Scalar};

/// `√(−ln tol)`-style Gaussian tail bound used for both cutoffs: with
/// `x = √(−ln tol)`, `erfc(x) ≤ e^{−x²} = tol` and the reciprocal Gaussian at
/// `G = 2αx` is likewise `≤ tol`.
fn tail_parameter(tolerance: f64) -> f64 {
    (-tolerance.ln()).max(1.0).sqrt()
}

// ---------------------------------------------------------------------------
// `f64 ∘ f64` hoists (design §1.2, the `LhsOps` rule)
// ---------------------------------------------------------------------------
//
// Inside a scope carrying `where f64: LhsOps<T>` an `f64 ∘ f64` binary
// operation resolves against the param-env candidate `f64: Op<T>` and fails to
// compile, so every purely-`f64` prefactor of a generic body is computed by a
// NON-generic `#[inline(always)]` helper below, in the EXACT operation order of
// the pre-the periodic and strain Jet seeds body (the `to_bits` grid gate pins that).

/// `4π` (`4.0 * std::f64::consts::PI`).
#[inline(always)]
fn four_pi() -> f64 {
    4.0 * std::f64::consts::PI
}

/// `α²`, written as the `self.alpha * self.alpha` of the pre-the periodic and strain Jet seeds bodies.
#[inline(always)]
fn alpha_squared(alpha: f64) -> f64 {
    alpha * alpha
}

/// `−α²`, written as the `-self.alpha * self.alpha` of the pre-the periodic and strain Jet seeds Gaussian
/// `(-self.alpha * self.alpha * r * r).exp()`: the unary minus binds tighter
/// than `*`, so this reproduces `((−α)·α)` and not `−(α·α)`. (The two are the
/// same bits — IEEE negation only flips the sign — but reproducing the literal
/// order keeps the hoist outside the bit-parity argument entirely.)
#[inline(always)]
fn minus_alpha_squared(alpha: f64) -> f64 {
    -alpha * alpha
}

/// `2α²` — the `2.0 * self.alpha * self.alpha` of `field_gradient_kernel` and
/// the `2.0 * alpha2` of `field_hessian_kernel` (identical bits: scaling by a
/// power of two commutes with round-to-nearest).
#[inline(always)]
fn two_alpha_squared(alpha: f64) -> f64 {
    2.0 * alpha * alpha
}

/// `4α²` — the `4.0 * alpha2` of `field_hessian_kernel`, and the
/// `4.0 * alpha * alpha` divisor of the reciprocal Gaussian.
#[inline(always)]
fn four_alpha_squared(alpha: f64) -> f64 {
    4.0 * alpha * alpha
}

/// `4α⁴` — the `4.0 * alpha2 * alpha2` of `field_hessian_kernel`.
#[inline(always)]
fn four_alpha_fourth(alpha: f64) -> f64 {
    4.0 * alpha * alpha * (alpha * alpha)
}

/// `2α/√π` — the `2.0 * self.alpha / std::f64::consts::PI.sqrt()` of the
/// field kernels.
#[inline(always)]
fn two_alpha_over_sqrt_pi(alpha: f64) -> f64 {
    2.0 * alpha / std::f64::consts::PI.sqrt()
}

/// `4α³/(3√π)` — the same-site Gaussian self-Hessian of
/// `field_gradient_kernel`.
#[inline(always)]
fn self_hessian(alpha: f64) -> f64 {
    4.0 * alpha.powi(3) / (3.0 * std::f64::consts::PI.sqrt())
}

/// `a · b` for two plain `f64` vectors, in the expression of
/// [`crate::molecule::dot`] — the base-point reduction of
/// [`ReciprocalPhase::StrainInvariant`], hoisted out of the generic scope.
#[inline(always)]
fn dot_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The base-point values of a `Scalar` 3-vector.
#[inline]
fn values<T: Scalar>(v: &[T; 3]) -> [f64; 3]
where
    f64: LhsOps<T>,
{
    [v[0].value(), v[1].value(), v[2].value()]
}

/// How the reciprocal-space phase `G·r` is carried through a Jet
/// (design §1.4(e), plan the strain-only constancy of G·r).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ReciprocalPhase {
    /// Full Jet algebra. The only correct choice for a MIXED `(R, ε)` seed,
    /// where the `u`-direction component of `G·(r⁰+u)` survives, and the safe
    /// default everywhere else (on a pure-strain seed it merely spends the
    /// arithmetic and returns ε components of size `~1e-17`).
    #[default]
    General,
    /// PURE-strain seeds only: `G(ε)·r(ε) = G⁰·r⁰` identically, so the phase is
    /// taken from the base point as a CONSTANT and every ε-direction component
    /// is EXACTLY zero.
    ///
    /// Choosing this for a seed that carries any Cartesian direction would
    /// silently delete the surviving `u` components — the gate
    /// `gate7_reciprocal_phase_is_strain_invariant_but_not_mixed` pins both
    /// halves of that statement.
    StrainInvariant,
}

impl ReciprocalPhase {
    /// The phase `G·r` under this convention.
    #[inline]
    pub fn phase<T: Scalar>(self, g: &[T; 3], r: &[T; 3]) -> T
    where
        f64: LhsOps<T>,
    {
        match self {
            Self::General => dot(*g, *r),
            Self::StrainInvariant => T::from_f64(dot_f64(values(g), values(r))),
        }
    }
}

/// One reciprocal-space term: the integer triple `m` (so a strained lift can
/// rebuild `G = m·B(ε)`), the vector `G` and the prefactor
/// `A_G = (4π/V)·e^{−G²/4α²}/G²`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReciprocalTermT<T> {
    pub m: [i32; 3],
    pub g: [T; 3],
    pub coefficient: T,
}

/// The term that turns the sum over the stack of a slab's copies into the sum
/// over the slab alone (THEORY.md §13.5): with `n̂` the unit normal of the slab,
///
/// ```text
///   K(r) = −(2π/V)·(n̂·r)²
/// ```
///
/// for every pair, a site with itself included. For a neutral cell
/// `½ Σ_ij q_i q_j K(r_ij) = (2π/V)·M_⊥²`, the slab dipole correction of
/// [Yeh and Berkowitz (1999)](https://doi.org/10.1063/1.479595), and
/// `Σ_j q_j K(r_ij)` also fixes the zero of the potential halfway between the
/// two vacuum levels. As a pair kernel it reaches every multipole channel
/// through its derivatives, exactly like `1/r`.
///
/// `K` is not periodic along the normal, so it takes the separation of the
/// atoms as they are given, never a representative shifted by the cell.
#[derive(Clone, Copy, Debug)]
struct SlabTerm<T> {
    /// The lattice vector that spans the vacuum.
    axis: usize,
    normal: [T; 3],
    /// `4π/V`.
    strength: T,
}

impl<T: Scalar> SlabTerm<T>
where
    f64: LhsOps<T>,
{
    fn new(axis: usize, rows: &[[T; 3]; 3], volume: T) -> Self {
        let (a, b) = (rows[(axis + 1) % 3], rows[(axis + 2) % 3]);
        let normal: [T; 3] = std::array::from_fn(|c| {
            let (d, e) = ((c + 1) % 3, (c + 2) % 3);
            a[d] * b[e] - a[e] * b[d]
        });
        let area = norm3(normal);
        Self {
            axis,
            normal: normal.map(|value| value / area),
            strength: four_pi() / volume,
        }
    }

    fn potential(&self, displacement: [T; 3]) -> T {
        let height = dot(displacement, self.normal);
        -(0.5 * self.strength * height * height)
    }

    fn field(&self, displacement: [T; 3]) -> [T; 3] {
        let scale = self.strength * dot(displacement, self.normal);
        self.normal.map(|value| -(scale * value))
    }

    fn field_gradient(&self) -> [[T; 3]; 3] {
        self.normal
            .map(|row| self.normal.map(|col| -(self.strength * row * col)))
    }
}

/// Derivatives by the strain, which moves the atoms, the normal and the
/// volume: `∂(n̂·r)/∂ε_αβ = (n̂·r) n̂_α n̂_β`, `∂n̂_γ/∂ε_αβ = n̂_γ n̂_α n̂_β − δ_γβ n̂_α`.
impl SlabTerm<f64> {
    /// `(1/K)·∂K/∂ε_αβ`.
    fn relative_strain(&self, a: usize, b: usize) -> f64 {
        2.0 * self.normal[a] * self.normal[b] - if a == b { 1.0 } else { 0.0 }
    }

    /// Adds `∂K/∂ε_αβ`.
    fn add_potential_strain(&self, displacement: [f64; 3], out: &mut [[f64; 3]; 3]) {
        let value = self.potential(displacement);
        for (a, row) in out.iter_mut().enumerate() {
            for (b, cell) in row.iter_mut().enumerate() {
                *cell += value * self.relative_strain(a, b);
            }
        }
    }

    /// Adds `∂(∂_γ K)/∂ε_αβ`, by `[γ][α][β]`.
    fn add_field_strain(&self, displacement: [f64; 3], out: &mut [[[f64; 3]; 3]; 3]) {
        let n = self.normal;
        let field = self.field(displacement);
        let scale = self.strength * dot(displacement, n);
        for gamma in 0..3 {
            for a in 0..3 {
                for b in 0..3 {
                    out[gamma][a][b] += field[gamma] * self.relative_strain(a, b);
                }
                out[gamma][a][gamma] += scale * n[a];
            }
        }
    }

    /// Adds `∂(∂_r ∂_c K)/∂ε_αβ`, by `[r][c][α][β]`.
    fn add_field_gradient_strain(&self, out: &mut [[[[f64; 3]; 3]; 3]; 3]) {
        let n = self.normal;
        let gradient = self.field_gradient();
        for row in 0..3 {
            for col in 0..3 {
                for a in 0..3 {
                    for b in 0..3 {
                        out[row][col][a][b] += gradient[row][col] * self.relative_strain(a, b);
                    }
                    out[row][col][a][row] += self.strength * n[a] * n[col];
                    out[row][col][a][col] += self.strength * n[a] * n[row];
                }
            }
        }
    }
}

/// Monopole Ewald evaluator for one lattice (fixed α and converged cutoffs),
/// over a generic [`Scalar`]. See the [module documentation](self) for the
/// fixed-α / fixed-set convention and the reciprocal-phase rule.
#[derive(Clone, Debug)]
pub struct EwaldSummationT<T> {
    alpha: f64,
    direct_rows: [[T; 3]; 3],
    reference_reciprocal: [[f64; 3]; 3],
    /// Real-space images within the erfc cutoff (home first).
    real_images: Vec<ImageT<T>>,
    real_cutoff: f64,
    /// Non-zero reciprocal vectors with their prefactor
    /// `(4π/V)·e^{−G²/4α²}/G²`.
    reciprocal: Vec<ReciprocalTermT<T>>,
    /// `2α/√π` (self) and `π/(α²V)` (uniform background). The self term is
    /// α-only, hence strain- and position-inert; the background carries the
    /// cell volume and is therefore `T`-valued.
    self_term: f64,
    background: T,
    /// How `G·r` is carried through a Jet (design §1.4(e)).
    phase: ReciprocalPhase,
    /// Present for a slab: the sum over the slab instead of over its stack.
    slab: Option<SlabTerm<T>>,
}

/// The derivatives of `Γ_per` by the displacement, see
/// [`EwaldSummation::field_derivatives`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct FieldDerivatives {
    pub field: [f64; 3],
    pub gradient: [[f64; 3]; 3],
    pub hessian: [[[f64; 3]; 3]; 3],
}

/// The `f64` monopole Ewald evaluator (see [`EwaldSummationT`]).
pub type EwaldSummation = EwaldSummationT<f64>;

impl<T> EwaldSummationT<T> {
    /// The Ewald splitting parameter α this evaluator was built for.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// The reciprocal-phase convention (design §1.4(e)).
    pub fn reciprocal_phase(&self) -> ReciprocalPhase {
        self.phase
    }

    /// The real-space image set (home first) — FIXED for every instantiation
    /// built from the same `f64` evaluator.
    pub fn real_images(&self) -> &[ImageT<T>] {
        &self.real_images
    }

    /// The reciprocal terms — likewise FIXED.
    pub fn reciprocal_terms(&self) -> &[ReciprocalTermT<T>] {
        &self.reciprocal
    }

    /// The real-space cutoff (bohr); a computational constant, not a
    /// lab-frame length, so it does NOT scale under strain.
    pub fn real_cutoff(&self) -> f64 {
        self.real_cutoff
    }

    /// `2α/√π`, the α-only self term — strain- and position-inert.
    pub fn self_term(&self) -> f64 {
        self.self_term
    }
}

impl<T: Copy> EwaldSummationT<T> {
    /// `π/(α²V)`, the uniform-background term — `T`-valued because it carries
    /// the cell volume.
    pub fn background(&self) -> T {
        self.background
    }
}

impl<T: Scalar> EwaldSummationT<T>
where
    f64: LhsOps<T>,
{
    // The translation bounds include a spread of one fractional cell.
    // Preserve the compact input arithmetic and reduce any offending axis.
    // The image choice uses the reference point, while the lattice
    // translation itself carries all seeded strain derivatives.
    fn pair_representative(&self, displacement: [T; 3], same_site: bool) -> [T; 3] {
        if same_site {
            return displacement;
        }
        let fractional = fractional_from_cartesian_rows::<f64>(
            &self.reference_reciprocal,
            displacement.map(|value| value.value()),
        );
        let shift = fractional.map(|value| {
            if value.abs() > 1.0 {
                value.round()
            } else {
                0.0
            }
        });
        if shift == [0.0; 3] {
            return displacement;
        }
        let translation = cartesian_from_fractional_rows(&self.direct_rows, shift.map(T::from_f64));
        std::array::from_fn(|axis| displacement[axis] - translation[axis])
    }

    /// `Γ_per` for one pair: `displacement = r_i − r_j` (use `[0,0,0]` with
    /// `same_site = true` for the diagonal). Integer shifts of either
    /// atomic representative preserve the periodic kernel.
    ///
    /// Generic since the periodic and strain Jet seeds: at `T = f64` this is the pre-the periodic and strain Jet seeds body bit for bit
    /// (`mod legacy` + the `to_bits` grid gate); at `T = Jet` it delivers the
    /// Cartesian and strain derivatives of `Γ_per` at fixed α and a fixed
    /// image / G set.
    pub fn pair_potential(&self, displacement: [T; 3], same_site: bool) -> T {
        let separation = displacement;
        let displacement = self.pair_representative(displacement, same_site);
        let mut value = T::from_f64(0.0);
        for image in &self.real_images {
            if same_site && image.is_home() {
                continue;
            }
            let t = image.translation;
            let shifted = [
                displacement[0] + t[0],
                displacement[1] + t[1],
                displacement[2] + t[2],
            ];
            let r = norm3(shifted);
            if r.value() <= 1.0e-14 || r.value() > self.real_cutoff {
                continue;
            }
            value += (self.alpha * r).erfc() / r;
        }
        for term in &self.reciprocal {
            value += term.coefficient * self.phase.phase(&term.g, &displacement).cos();
        }
        value -= self.background;
        if same_site {
            value -= self.self_term;
        }
        if let Some(slab) = &self.slab {
            value += slab.potential(separation);
        }
        value
    }

    /// Periodic `∇(1/r)` analogue (PBC Phase 6, THEORY.md §8): the gradient
    /// of `Γ_per` with respect to `displacement = r_i − r_j`. Odd in the
    /// displacement; exactly zero at `r = 0` (the `same_site` diagonal has no
    /// field). Contracted with dipoles for the conditionally-convergent
    /// charge–dipole AES channel.
    pub fn field_kernel(&self, displacement: [T; 3], same_site: bool) -> [T; 3] {
        let separation = displacement;
        let displacement = self.pair_representative(displacement, same_site);
        let mut value = [T::from_f64(0.0); 3];
        for image in &self.real_images {
            if same_site && image.is_home() {
                continue;
            }
            let t = image.translation;
            let shifted = [
                displacement[0] + t[0],
                displacement[1] + t[1],
                displacement[2] + t[2],
            ];
            let r = norm3(shifted);
            if r.value() <= 1.0e-14 || r.value() > self.real_cutoff {
                continue;
            }
            // d/dr [erfc(αr)/r] applied through ∇r = r̂:
            // ∇ = −[erfc(αr)/r³ + (2α/√π) e^{−α²r²}/r²] · (r+T).
            let gaussian = (minus_alpha_squared(self.alpha) * r * r).exp();
            let radial = -((self.alpha * r).erfc() / (r * r * r)
                + two_alpha_over_sqrt_pi(self.alpha) * gaussian / (r * r));
            for axis in 0..3 {
                value[axis] += radial * shifted[axis];
            }
        }
        for term in &self.reciprocal {
            let sine = self.phase.phase(&term.g, &displacement).sin();
            for axis in 0..3 {
                value[axis] -= term.coefficient * sine * term.g[axis];
            }
        }
        if let Some(slab) = &self.slab {
            for (sum, term) in value.iter_mut().zip(slab.field(separation)) {
                *sum += term;
            }
        }
        value
    }

    /// Periodic `∇∇(1/r)` analogue: the Hessian of `Γ_per` with respect to
    /// the displacement. Even in the displacement; the `same_site` diagonal
    /// is the finite kernel `lim_{r→0}[∇∇Γ_per − ∇∇(1/r)]` (real-space images
    /// T≠0, the full reciprocal sum, and the removed Gaussian self-term
    /// `∇∇[erf(αr)/r]|₀ = −(4α³/3√π)δ`). Contracted with dipole–dipole and
    /// charge–quadrupole moments (both `1/r³` conditionally convergent).
    pub fn field_gradient_kernel(&self, displacement: [T; 3], same_site: bool) -> [[T; 3]; 3] {
        let displacement = self.pair_representative(displacement, same_site);
        let mut value = [[T::from_f64(0.0); 3]; 3];
        for image in &self.real_images {
            if same_site && image.is_home() {
                continue;
            }
            let t = image.translation;
            let shifted = [
                displacement[0] + t[0],
                displacement[1] + t[1],
                displacement[2] + t[2],
            ];
            let r = norm3(shifted);
            if r.value() <= 1.0e-14 || r.value() > self.real_cutoff {
                continue;
            }
            // f(r) = erfc(αr)/r:  H = (f'' − f'/r)·r̂r̂ + (f'/r)·δ.
            let gaussian = (minus_alpha_squared(self.alpha) * r * r).exp();
            let erfc_value = (self.alpha * r).erfc();
            let two_alpha_over_sqrt_pi = two_alpha_over_sqrt_pi(self.alpha);
            let f_prime = -(erfc_value / (r * r) + two_alpha_over_sqrt_pi * gaussian / r);
            let f_second = 2.0 * erfc_value / (r * r * r)
                + two_alpha_over_sqrt_pi
                    * gaussian
                    * (2.0 / (r * r) + two_alpha_squared(self.alpha));
            let radial = (f_second - f_prime / r) / (r * r);
            let isotropic = f_prime / r;
            for row in 0..3 {
                for col in 0..3 {
                    value[row][col] += radial * shifted[row] * shifted[col];
                }
                value[row][row] += isotropic;
            }
        }
        for term in &self.reciprocal {
            let cosine = self.phase.phase(&term.g, &displacement).cos();
            for row in 0..3 {
                for col in 0..3 {
                    value[row][col] -= term.coefficient * cosine * term.g[row] * term.g[col];
                }
            }
        }
        if same_site {
            // Remove the T=0 Gaussian screening charge that the reciprocal
            // sum re-added: ∇∇[erf(αr)/r]|₀ = −(4α³/3√π)δ.
            let self_hessian = self_hessian(self.alpha);
            for row in 0..3 {
                value[row][row] += self_hessian;
            }
        }
        if let Some(slab) = &self.slab {
            let term = slab.field_gradient();
            for row in 0..3 {
                for col in 0..3 {
                    value[row][col] += term[row][col];
                }
            }
        }
        value
    }

    /// Periodic `∇∇∇(1/r)` analogue (PBC Phase 7): the third derivative of
    /// `Γ_per` with respect to the displacement — the force kernel of the
    /// dipole–dipole / charge–quadrupole AES channels (`∇` of the
    /// [`Self::field_gradient_kernel`]; the q–µ force leg is that kernel
    /// itself). Odd in the displacement; the same-site diagonal has no
    /// gradient (`Γ_∇∇(0)` is lattice-only). For a radial term `f(s)`:
    /// `T_αβγ = (g′ − 2g/s)·ŝ_αŝ_βŝ_γ + (g/s)·(δ_αβŝ_γ + δ_αγŝ_β + δ_βγŝ_α)`
    /// with `g = f″ − f′/s`.
    pub fn field_hessian_kernel(&self, displacement: [T; 3], same_site: bool) -> [[[T; 3]; 3]; 3] {
        let displacement = self.pair_representative(displacement, same_site);
        let mut value = [[[T::from_f64(0.0); 3]; 3]; 3];
        for image in &self.real_images {
            if same_site && image.is_home() {
                continue;
            }
            let t = image.translation;
            let shifted = [
                displacement[0] + t[0],
                displacement[1] + t[1],
                displacement[2] + t[2],
            ];
            let r = norm3(shifted);
            if r.value() <= 1.0e-14 || r.value() > self.real_cutoff {
                continue;
            }
            let gaussian = (minus_alpha_squared(self.alpha) * r * r).exp();
            let erfc_value = (self.alpha * r).erfc();
            let two_alpha_over_sqrt_pi = two_alpha_over_sqrt_pi(self.alpha);
            let f_prime = -(erfc_value / (r * r) + two_alpha_over_sqrt_pi * gaussian / r);
            let f_second = 2.0 * erfc_value / (r * r * r)
                + two_alpha_over_sqrt_pi
                    * gaussian
                    * (2.0 / (r * r) + two_alpha_squared(self.alpha));
            let f_third = -6.0 * erfc_value / (r * r * r * r)
                - two_alpha_over_sqrt_pi
                    * gaussian
                    * (6.0 / (r * r * r)
                        + four_alpha_squared(self.alpha) / r
                        + four_alpha_fourth(self.alpha) * r);
            let g = f_second - f_prime / r;
            let g_prime = f_third - f_second / r + f_prime / (r * r);
            let unit = [shifted[0] / r, shifted[1] / r, shifted[2] / r];
            let radial = g_prime - 2.0 * g / r;
            let isotropic = g / r;
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        let mut term = radial * unit[a] * unit[b] * unit[c];
                        if a == b {
                            term += isotropic * unit[c];
                        }
                        if a == c {
                            term += isotropic * unit[b];
                        }
                        if b == c {
                            term += isotropic * unit[a];
                        }
                        value[a][b][c] += term;
                    }
                }
            }
        }
        for term in &self.reciprocal {
            let sine = self.phase.phase(&term.g, &displacement).sin();
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        value[a][b][c] +=
                            term.coefficient * sine * term.g[a] * term.g[b] * term.g[c];
                    }
                }
            }
        }
        value
    }
}

impl EwaldSummation {
    /// `∇Γ`, `∇∇Γ` and, with `third`, `∇∇∇Γ` of one pair in one pass: the
    /// values of [`Self::field_kernel`], [`Self::field_gradient_kernel`] and
    /// [`Self::field_hessian_kernel`], which share every exponential, `erfc`
    /// and phase. The terms `G` and `−G` are equal and taken once.
    pub(crate) fn field_derivatives(
        &self,
        displacement: [f64; 3],
        same_site: bool,
        third: bool,
    ) -> FieldDerivatives {
        let separation = displacement;
        let displacement = self.pair_representative(displacement, same_site);
        let mut out = FieldDerivatives {
            field: [0.0; 3],
            gradient: [[0.0; 3]; 3],
            hessian: [[[0.0; 3]; 3]; 3],
        };
        let alpha2 = self.alpha * self.alpha;
        for image in &self.real_images {
            if same_site && image.is_home() {
                continue;
            }
            let u: [f64; 3] = std::array::from_fn(|c| displacement[c] + image.translation[c]);
            let r2 = dot(u, u);
            let r = r2.sqrt();
            if r <= 1.0e-14 || r > self.real_cutoff {
                continue;
            }
            // B₀ = erfc(αr)/r, B_{n+1} = [(2n+1) B_n + (2α²)ⁿ·(2α/√π)·e^{−α²r²}]/r²:
            // ∂_a = −u_a B₁, and each further derivative raises the index.
            let bell = self.self_term * (-alpha2 * r2).exp();
            let b0 = crate::formula::special::erfc(self.alpha * r) / r;
            let b1 = (b0 + bell) / r2;
            let b2 = (3.0 * b1 + 2.0 * alpha2 * bell) / r2;
            for a in 0..3 {
                out.field[a] -= b1 * u[a];
                for b in 0..3 {
                    out.gradient[a][b] += b2 * u[a] * u[b];
                }
                out.gradient[a][a] -= b1;
            }
            if third {
                let b3 = (5.0 * b2 + 4.0 * alpha2 * alpha2 * bell) / r2;
                for a in 0..3 {
                    for b in 0..3 {
                        for c in 0..3 {
                            out.hessian[a][b][c] -= b3 * u[a] * u[b] * u[c];
                        }
                        out.hessian[a][a][b] += b2 * u[b];
                        out.hessian[a][b][a] += b2 * u[b];
                        out.hessian[b][a][a] += b2 * u[b];
                    }
                }
            }
        }
        for term in self.reciprocal.iter().filter(|term| term.m > [0; 3]) {
            let g = term.g;
            let (sine, cosine) = dot(g, displacement).sin_cos();
            let (sine, cosine) = (2.0 * term.coefficient * sine, 2.0 * term.coefficient * cosine);
            for a in 0..3 {
                out.field[a] -= sine * g[a];
                for b in 0..3 {
                    out.gradient[a][b] -= cosine * g[a] * g[b];
                    if third {
                        for c in 0..3 {
                            out.hessian[a][b][c] += sine * g[a] * g[b] * g[c];
                        }
                    }
                }
            }
        }
        if same_site {
            for a in 0..3 {
                out.gradient[a][a] += self_hessian(self.alpha);
            }
        }
        if let Some(slab) = &self.slab {
            let (field, gradient) = (slab.field(separation), slab.field_gradient());
            for a in 0..3 {
                out.field[a] += field[a];
                for b in 0..3 {
                    out.gradient[a][b] += gradient[a][b];
                }
            }
        }
        out
    }

    /// Work-balancing split `α = √π (N/V²)^{1/6}` with tolerance-driven cutoffs.
    /// Uniform cell scaling changes α inversely with the cell length, so the
    /// two image sets have scale-independent sizes at fixed atom count.
    pub fn new(lattice: &Lattice, natoms: usize, tolerance: f64) -> Result<Self> {
        let volume = lattice.volume();
        let atoms = natoms.max(1) as f64;
        let density_scale = atoms / (volume * volume);
        let alpha = std::f64::consts::PI.sqrt()
            * if density_scale.is_normal() {
                density_scale.powf(1.0 / 6.0)
            } else {
                atoms.powf(1.0 / 6.0) / volume.cbrt()
            };
        Self::with_alpha(lattice, alpha, tolerance)
    }

    /// Explicit α (the α-independence test's entry point).
    pub fn with_alpha(lattice: &Lattice, alpha: f64, tolerance: f64) -> Result<Self> {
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
        let x = tail_parameter(tolerance);
        let real_cutoff = x / alpha;
        let g_max = 2.0 * alpha * x;
        let volume = lattice.volume();

        // The real-space enumeration covers pair differences of at most
        // one fractional cell along each axis. Use BULK enumeration
        // regardless of the mask: the reciprocal half runs over the full 3D reciprocal
        // cell, and the two halves of an Ewald split must describe the same
        // image set (`lattice_translations_within_bulk`, THEORY.md §13.2).
        let real_images = lattice_translations_iter_bulk(lattice, real_cutoff, 0.0)?
            .map(|image| ImageT::from_lattice_image(&image))
            .collect();

        // Reciprocal vectors: reuse the translation enumerator on the
        // reciprocal cell (its rows are the b_i, and det B = (2π)³/V > 0).
        let reciprocal_cell = Lattice::new(*lattice.reciprocal())?;
        let mut reciprocal_terms = Vec::new();
        for image in lattice_translations_iter(&reciprocal_cell, g_max, 0.0)? {
            if image.is_home() {
                continue;
            }
            let g = image.translation;
            let g2 = dot(g, g);
            if g2 <= 0.0 || g2.sqrt() > g_max {
                continue;
            }
            let coefficient =
                4.0 * std::f64::consts::PI / volume * (-g2 / (4.0 * alpha * alpha)).exp() / g2;
            reciprocal_terms.push(ReciprocalTermT {
                m: image.n,
                g,
                coefficient,
            });
        }

        Ok(Self {
            alpha,
            direct_rows: *lattice.vectors(),
            reference_reciprocal: *lattice.reciprocal(),
            real_images,
            real_cutoff,
            reciprocal: reciprocal_terms,
            self_term: 2.0 * alpha / std::f64::consts::PI.sqrt(),
            background: std::f64::consts::PI / (alpha * alpha * volume),
            phase: ReciprocalPhase::General,
            slab: lattice
                .slab_axis()
                .map(|axis| SlabTerm::new(axis, lattice.vectors(), volume)),
        })
    }

    /// Rebuild this evaluator over a `Scalar`-valued cell — the SAME α, the
    /// SAME integer image / G triples, the SAME real cutoff — from seeded
    /// lattice rows `A(ε) = A⁰(1+ε)ᵀ` (design §1.4(e)/(f)).
    ///
    /// Everything that carries the strain is recomputed from the rows:
    /// `T = n·A(ε)`, `V = det A(ε)`, `B(ε)`, `G = m·B(ε)`, the prefactors
    /// `A_G = (4π/V)e^{−G²/4α²}/G²` and the background `π/(α²V)`. The self term
    /// `2α/√π` is α-only and therefore strain-inert. See the module
    /// documentation for why fixing α and the sets is exact, and
    /// [`ReciprocalPhase`] for the `phase` argument (pass
    /// [`ReciprocalPhase::General`] for any seed carrying a Cartesian
    /// direction).
    ///
    /// `lift::<f64>(lattice.vectors(), ReciprocalPhase::General)` reproduces
    /// `self` bit for bit — that is the first thing the periodic and strain Jet seeds gate checks.
    pub fn lift<T: Scalar>(&self, rows: &[[T; 3]; 3], phase: ReciprocalPhase) -> EwaldSummationT<T>
    where
        f64: LhsOps<T>,
    {
        let alpha = self.alpha;
        let volume = det(rows);
        let reciprocal_rows = reciprocal_rows_of(rows, volume);
        let real_images = self
            .real_images
            .iter()
            .map(|image| ImageT {
                n: image.n,
                translation: translation_rows(rows, image.n),
            })
            .collect();
        let reciprocal = self
            .reciprocal
            .iter()
            .map(|term| {
                let g = translation_rows(&reciprocal_rows, term.m);
                let g2 = dot(g, g);
                let coefficient = four_pi() / volume * (-g2 / four_alpha_squared(alpha)).exp() / g2;
                ReciprocalTermT {
                    m: term.m,
                    g,
                    coefficient,
                }
            })
            .collect();
        EwaldSummationT {
            alpha,
            direct_rows: *rows,
            reference_reciprocal: reciprocal_rows.map(|row| row.map(|value| value.value())),
            real_images,
            real_cutoff: self.real_cutoff,
            reciprocal,
            self_term: self.self_term,
            background: std::f64::consts::PI / (alpha_squared(alpha) * volume),
            phase,
            slab: self
                .slab
                .as_ref()
                .map(|slab| SlabTerm::new(slab.axis, rows, volume)),
        }
    }

    /// The plain sum over the stack, without the slab term.
    pub(crate) fn over_the_stack(mut self) -> Self {
        self.slab = None;
        self
    }

    /// `(n̂, 4π/V)` of the slab term `−(2π/V)(n̂·r)²` that every kernel of this
    /// evaluator carries for a slab; `None` for the bulk and for a chain.
    pub(crate) fn slab_term(&self) -> Option<([f64; 3], f64)> {
        self.slab.as_ref().map(|slab| (slab.normal, slab.strength))
    }

    /// Compact bulk representatives for real-space neighbor lists and
    /// reciprocal structure factors. Ewald uses all three lattice axes.
    pub(super) fn bulk_representatives(&self, positions: &[[f64; 3]]) -> Vec<[f64; 3]> {
        positions
            .iter()
            .map(|&position| {
                let fractional =
                    fractional_from_cartesian_rows(&self.reference_reciprocal, position);
                let shift = fractional.map(f64::round);
                if shift == [0.0; 3] {
                    return position;
                }
                let translation = cartesian_from_fractional_rows(&self.direct_rows, shift);
                std::array::from_fn(|axis| position[axis] - translation[axis])
            })
            .collect()
    }

    /// The full symmetric `nat×nat` `Γ_per` matrix (diagonal includes the
    /// self and background pieces, so `E = ½ qᵀ Γ q` is the complete
    /// tin-foil Ewald energy).
    pub fn coulomb_matrix(&self, positions: &[[f64; 3]]) -> Vec<Vec<f64>> {
        use rayon::prelude::*;
        let nat = positions.len();
        let mut matrix: Vec<Vec<f64>> = (0..nat)
            .into_par_iter()
            .map(|i| {
                let mut row = vec![0.0; nat];
                for j in i..nat {
                    let displacement = std::array::from_fn(|c| positions[i][c] - positions[j][c]);
                    row[j] = self.pair_potential(displacement, i == j);
                }
                row
            })
            .collect();
        for i in 0..nat {
            let (above, below) = matrix.split_at_mut(i + 1);
            for (row, value) in below.iter_mut().zip(&above[i][i + 1..]) {
                row[i] = *value;
            }
        }
        matrix
    }

    /// Analytic STRESS of the monopole Ewald energy `E = ½ qᵀ Γ q` (analytic
    /// periodic stress, electronic sector): `σ_αβ = (1/V) ∂E/∂ε_αβ` under the
    /// metric-tensor strain (THEORY.md §10). Three additive pieces (self is
    /// α-fixed ⇒ no stress):
    ///   * real-space virial `½ Σ_{ij,T} q_i q_j φ_r′(r) s_α s_β / r`,
    ///     `φ_r(r)=erfc(αr)/r`;
    ///   * reciprocal `½ Σ_G A_G |S(G)|² [−δ_αβ + G_αG_β(1/2α² + 2/G²)]`
    ///     (`A_G|S|²`/2 = the per-G reciprocal energy; `S(G)=Σ_i q_i e^{iG·r_i}`,
    ///     `G·r` and `G·r_ij` are strain-invariant, only `A_G`'s `1/V`, `1/G²`,
    ///     `e^{−G²/4α²}` carry the strain);
    ///   * uniform background `½ (Σq)² (π/α²V) δ_αβ` (nonzero only for a
    ///     charged cell).
    pub fn stress(&self, positions: &[[f64; 3]], charges: &[f64], volume: f64) -> [[f64; 3]; 3] {
        let mut virial = [[0.0; 3]; 3];
        if let Some(slab) = &self.slab {
            let mut unit = [[0.0; 3]; 3];
            slab.add_potential_strain(slab.normal, &mut unit);
            // ½ Σ_ij q_i q_j z_ij² from the moments of the charges.
            let (mut charge, mut first, mut second) = (0.0, 0.0, 0.0);
            for (position, q) in positions.iter().zip(charges) {
                let height = dot(*position, slab.normal);
                charge += q;
                first += q * height;
                second += q * height * height;
            }
            let pairs = charge * second - first * first;
            for (row, term) in virial.iter_mut().zip(unit) {
                for (cell, value) in row.iter_mut().zip(term) {
                    *cell += pairs * value;
                }
            }
        }
        let positions = self.bulk_representatives(positions);
        let nat = positions.len();
        let inv_sqrt_pi = 1.0 / std::f64::consts::PI.sqrt();
        // Real-space virial (full i,j with the ½; self-images skip only home).
        for i in 0..nat {
            for j in 0..nat {
                let d = [
                    positions[i][0] - positions[j][0],
                    positions[i][1] - positions[j][1],
                    positions[i][2] - positions[j][2],
                ];
                let same = i == j;
                for image in &self.real_images {
                    if same && image.is_home() {
                        continue;
                    }
                    let t = image.translation;
                    let s = [d[0] + t[0], d[1] + t[1], d[2] + t[2]];
                    let r = norm3(s);
                    if r <= 1.0e-14 || r > self.real_cutoff {
                        continue;
                    }
                    // d/dr [erfc(αr)/r] = −2α/(√π r) e^{−α²r²} − erfc(αr)/r².
                    let dphi = -2.0 * self.alpha * inv_sqrt_pi / r
                        * (-self.alpha * self.alpha * r * r).exp()
                        - erfc(self.alpha * r) / (r * r);
                    let scale = 0.5 * charges[i] * charges[j] * dphi / r;
                    for (a, row) in virial.iter_mut().enumerate() {
                        for (b, cell) in row.iter_mut().enumerate() {
                            *cell += scale * s[a] * s[b];
                        }
                    }
                }
            }
        }
        // Reciprocal-space stress.
        for &ReciprocalTermT { g, coefficient, .. } in &self.reciprocal {
            let g2 = dot(g, g);
            let mut re = 0.0;
            let mut im = 0.0;
            for (i, &charge) in charges.iter().enumerate() {
                let phase = dot(g, positions[i]);
                re += charge * phase.cos();
                im += charge * phase.sin();
            }
            let structure = re * re + im * im;
            let energy_g = 0.5 * coefficient * structure;
            let factor = 1.0 / (2.0 * self.alpha * self.alpha) + 2.0 / g2;
            for (a, row) in virial.iter_mut().enumerate() {
                for (b, cell) in row.iter_mut().enumerate() {
                    let delta = if a == b { 1.0 } else { 0.0 };
                    *cell += energy_g * (g[a] * g[b] * factor - delta);
                }
            }
        }
        // Uniform-background stress (charged cells only).
        let qsum: f64 = charges.iter().sum();
        let background_stress = 0.5 * qsum * qsum * self.background;
        for a in 0..3 {
            virial[a][a] += background_stress;
        }
        let mut sigma = [[0.0; 3]; 3];
        for (a, row) in sigma.iter_mut().enumerate() {
            for (b, cell) in row.iter_mut().enumerate() {
                *cell = virial[a][b] / volume;
            }
        }
        sigma
    }

    /// Strain derivative `∂Γ_per[i][j]/∂ε_αβ` of ONE pair potential (the
    /// per-pair analogue of [`Self::stress`], WITHOUT the `½ q_i q_j` weight or
    /// the sum over pairs). Same three pieces as `stress`:
    ///   * real `φ_r′(r) s_α s_β / r`, `φ_r(r)=erfc(αr)/r`, self-images skip
    ///     only the home image;
    ///   * reciprocal `Σ_G A_G cos(G·d) [G_αG_β(1/2α²+2/G²) − δ_αβ]` (`G·d`
    ///     strain-invariant, only `A_G` carries the strain);
    ///   * uniform background `+background·δ_αβ` (the pair carries `−background`,
    ///     whose strain is `+background·δ`).
    ///
    /// The self term is α-fixed ⇒ strain-inert. Feeds the shell-resolved γ2
    /// strain matrices consumed by the reference-offsite direct virial.
    pub fn pair_potential_strain(&self, displacement: [f64; 3], same_site: bool) -> [[f64; 3]; 3] {
        let separation = displacement;
        let displacement = self.pair_representative(displacement, same_site);
        let inv_sqrt_pi = 1.0 / std::f64::consts::PI.sqrt();
        let mut virial = [[0.0; 3]; 3];
        for image in &self.real_images {
            if same_site && image.is_home() {
                continue;
            }
            let t = image.translation;
            let s = [
                displacement[0] + t[0],
                displacement[1] + t[1],
                displacement[2] + t[2],
            ];
            let r = norm3(s);
            if r <= 1.0e-14 || r > self.real_cutoff {
                continue;
            }
            let dphi = -2.0 * self.alpha * inv_sqrt_pi / r
                * (-self.alpha * self.alpha * r * r).exp()
                - erfc(self.alpha * r) / (r * r);
            let scale = dphi / r;
            for (a, row) in virial.iter_mut().enumerate() {
                for (b, cell) in row.iter_mut().enumerate() {
                    *cell += scale * s[a] * s[b];
                }
            }
        }
        for &ReciprocalTermT { g, coefficient, .. } in &self.reciprocal {
            let g2 = dot(g, g);
            let cos_gd = dot(g, displacement).cos();
            let factor = 1.0 / (2.0 * self.alpha * self.alpha) + 2.0 / g2;
            for (a, row) in virial.iter_mut().enumerate() {
                for (b, cell) in row.iter_mut().enumerate() {
                    let delta = if a == b { 1.0 } else { 0.0 };
                    *cell += coefficient * cos_gd * (g[a] * g[b] * factor - delta);
                }
            }
        }
        for a in 0..3 {
            virial[a][a] += self.background;
        }
        if let Some(slab) = &self.slab {
            slab.add_potential_strain(separation, &mut virial);
        }
        virial
    }

    /// STRAIN derivative `∂field_kernel_γ/∂ε_αβ` (index `[γ][α][β]`) of the
    /// periodic `∇(1/r)` field kernel, at FIXED `α` (Ewald splitting parameter).
    /// The REAL part reuses the per-image field-GRADIENT integrand contracted
    /// with `shifted_β` (`∂field_γ/∂ε_αβ = Σ_T (∂field_γ/∂shifted_α) shifted_β`,
    /// both displacement and lattice image straining). The RECIPROCAL part
    /// carries `∂coeff/∂ε = coeff[−δ_αβ + G_αG_β(1/2α² + 2/G²)]` (the monopole
    /// Ewald form — `G·disp` is strain-invariant) PLUS the `∇→iG` prefactor
    /// strain `∂G_γ/∂ε_αβ = −δ_γβ G_α`. The `α`-only self-term is strain-inert.
    pub fn field_kernel_strain(
        &self,
        displacement: [f64; 3],
        same_site: bool,
    ) -> [[[f64; 3]; 3]; 3] {
        let separation = displacement;
        let displacement = self.pair_representative(displacement, same_site);
        let mut out = [[[0.0; 3]; 3]; 3];
        let alpha2 = self.alpha * self.alpha;
        for image in &self.real_images {
            if same_site && image.is_home() {
                continue;
            }
            let t = image.translation;
            let shifted = [
                displacement[0] + t[0],
                displacement[1] + t[1],
                displacement[2] + t[2],
            ];
            let r = norm3(shifted);
            if r <= 1.0e-14 || r > self.real_cutoff {
                continue;
            }
            let gaussian = (-alpha2 * r * r).exp();
            let erfc_value = erfc(self.alpha * r);
            let two_alpha = 2.0 * self.alpha / std::f64::consts::PI.sqrt();
            let f_prime = -(erfc_value / (r * r) + two_alpha * gaussian / r);
            let f_second = 2.0 * erfc_value / (r * r * r)
                + two_alpha * gaussian * (2.0 / (r * r) + 2.0 * alpha2);
            let radial = (f_second - f_prime / r) / (r * r);
            let iso = f_prime / r;
            for gamma in 0..3 {
                for a in 0..3 {
                    let fg =
                        radial * shifted[gamma] * shifted[a] + if gamma == a { iso } else { 0.0 };
                    for b in 0..3 {
                        out[gamma][a][b] += fg * shifted[b];
                    }
                }
            }
        }
        for &ReciprocalTermT {
            g: g_vec,
            coefficient,
            ..
        } in &self.reciprocal
        {
            let sine = dot(g_vec, displacement).sin();
            let g2 = dot(g_vec, g_vec);
            for a in 0..3 {
                for b in 0..3 {
                    let dcoeff = coefficient
                        * (-(if a == b { 1.0 } else { 0.0 })
                            + g_vec[a] * g_vec[b] * (1.0 / (2.0 * alpha2) + 2.0 / g2));
                    for gamma in 0..3 {
                        out[gamma][a][b] -= dcoeff * sine * g_vec[gamma];
                        if gamma == b {
                            out[gamma][a][b] += coefficient * sine * g_vec[a];
                        }
                    }
                }
            }
        }
        if let Some(slab) = &self.slab {
            slab.add_field_strain(separation, &mut out);
        }
        out
    }

    /// STRAIN derivative `∂field_gradient_kernel_{rc}/∂ε_αβ` (index `[r][c][α][β]`)
    /// of the periodic `∇∇(1/r)` kernel, at FIXED `α`. REAL part = the per-image
    /// field-HESSIAN integrand contracted with `shifted_β`; RECIPROCAL part =
    /// `∂coeff/∂ε` × `G_rG_c` plus the `∂(G_rG_c)/∂ε_αβ = −G_α(δ_rβG_c + δ_cβG_r)`
    /// prefactor strain. The `α`-only same-site self-term is strain-inert.
    pub fn field_gradient_kernel_strain(
        &self,
        displacement: [f64; 3],
        same_site: bool,
    ) -> [[[[f64; 3]; 3]; 3]; 3] {
        let displacement = self.pair_representative(displacement, same_site);
        let mut out = [[[[0.0; 3]; 3]; 3]; 3];
        let alpha2 = self.alpha * self.alpha;
        for image in &self.real_images {
            if same_site && image.is_home() {
                continue;
            }
            let t = image.translation;
            let shifted = [
                displacement[0] + t[0],
                displacement[1] + t[1],
                displacement[2] + t[2],
            ];
            let r = norm3(shifted);
            if r <= 1.0e-14 || r > self.real_cutoff {
                continue;
            }
            let gaussian = (-alpha2 * r * r).exp();
            let erfc_value = erfc(self.alpha * r);
            let two_alpha = 2.0 * self.alpha / std::f64::consts::PI.sqrt();
            let f_prime = -(erfc_value / (r * r) + two_alpha * gaussian / r);
            let f_second = 2.0 * erfc_value / (r * r * r)
                + two_alpha * gaussian * (2.0 / (r * r) + 2.0 * alpha2);
            let f_third = -6.0 * erfc_value / (r * r * r * r)
                - two_alpha
                    * gaussian
                    * (6.0 / (r * r * r) + 4.0 * alpha2 / r + 4.0 * alpha2 * alpha2 * r);
            let g_val = f_second - f_prime / r;
            let g_prime = f_third - f_second / r + f_prime / (r * r);
            let unit = [shifted[0] / r, shifted[1] / r, shifted[2] / r];
            let radial = g_prime - 2.0 * g_val / r;
            let iso = g_val / r;
            for row in 0..3 {
                for col in 0..3 {
                    for a in 0..3 {
                        let mut h = radial * unit[row] * unit[col] * unit[a];
                        if row == col {
                            h += iso * unit[a];
                        }
                        if row == a {
                            h += iso * unit[col];
                        }
                        if col == a {
                            h += iso * unit[row];
                        }
                        for b in 0..3 {
                            out[row][col][a][b] += h * shifted[b];
                        }
                    }
                }
            }
        }
        for &ReciprocalTermT {
            g: g_vec,
            coefficient,
            ..
        } in &self.reciprocal
        {
            let cosine = dot(g_vec, displacement).cos();
            let g2 = dot(g_vec, g_vec);
            for a in 0..3 {
                for b in 0..3 {
                    let dcoeff = coefficient
                        * (-(if a == b { 1.0 } else { 0.0 })
                            + g_vec[a] * g_vec[b] * (1.0 / (2.0 * alpha2) + 2.0 / g2));
                    for row in 0..3 {
                        for col in 0..3 {
                            out[row][col][a][b] -= dcoeff * cosine * g_vec[row] * g_vec[col];
                            let mut dgg = 0.0;
                            if row == b {
                                dgg += g_vec[col];
                            }
                            if col == b {
                                dgg += g_vec[row];
                            }
                            out[row][col][a][b] += coefficient * cosine * g_vec[a] * dgg;
                        }
                    }
                }
            }
        }
        if let Some(slab) = &self.slab {
            slab.add_field_gradient_strain(&mut out);
        }
        out
    }

    /// `E = ½ qᵀ Γ_per q` for cell charges.
    pub fn energy(&self, positions: &[[f64; 3]], charges: &[f64]) -> Result<f64> {
        if positions.len() != charges.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "Ewald energy".to_string(),
                expected: format!("{} charges", positions.len()),
                actual: format!("{} charges", charges.len()),
            });
        }
        let matrix = self.coulomb_matrix(positions);
        let mut energy = 0.0;
        for (i, row) in matrix.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                energy += 0.5 * charges[i] * charges[j] * value;
            }
        }
        Ok(energy)
    }
}

/// the periodic and strain Jet seeds bit-identity references (design §1.2 / §1.6(b)): the pre-the periodic and strain Jet seeds `f64`
/// bodies of the four displacement kernels genericized in this file, retained
/// **verbatim**.
///
/// Nothing here is production code. The receiver was flattened into a
/// [`legacy::Ewald`](Ewald) struct holding the pre-the periodic and strain Jet seeds field shapes
/// (`Vec<LatticeImage>` images, `Vec<([f64; 3], f64)>` reciprocal terms, an
/// `f64` background), which changes no floating-point operation; the bodies
/// themselves are the exact text their generic siblings replaced. The
/// `to_bits` gate lives in [`crate::jet`]`::periodic_slice`. Delete in retiring the legacy dual numbers.
#[cfg(test)]
pub(crate) mod legacy {
    use super::EwaldSummation;
    use crate::formula::special::erfc;
    use crate::molecule::{dot, norm};
    use crate::periodic::neighbors::LatticeImage;

    /// The pre-the periodic and strain Jet seeds `EwaldSummation` field shape.
    pub(crate) struct Ewald {
        pub alpha: f64,
        pub real_images: Vec<LatticeImage>,
        pub real_cutoff: f64,
        pub reciprocal: Vec<([f64; 3], f64)>,
        pub self_term: f64,
        pub background: f64,
    }

    impl Ewald {
        /// The same data the production constructor built, in the pre-the periodic and strain Jet seeds
        /// layout (a pure re-packing: every number is moved, none recomputed).
        pub(crate) fn from_production(ewald: &EwaldSummation) -> Self {
            Self {
                alpha: ewald.alpha,
                real_images: ewald
                    .real_images
                    .iter()
                    .map(|image| LatticeImage {
                        n: image.n,
                        translation: image.translation,
                    })
                    .collect(),
                real_cutoff: ewald.real_cutoff,
                reciprocal: ewald
                    .reciprocal
                    .iter()
                    .map(|term| (term.g, term.coefficient))
                    .collect(),
                self_term: ewald.self_term,
                background: ewald.background,
            }
        }

        pub fn pair_potential(&self, displacement: [f64; 3], same_site: bool) -> f64 {
            let mut value = 0.0;
            for image in &self.real_images {
                if same_site && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let shifted = [
                    displacement[0] + t[0],
                    displacement[1] + t[1],
                    displacement[2] + t[2],
                ];
                let r = norm(shifted);
                if r <= 1.0e-14 || r > self.real_cutoff {
                    continue;
                }
                value += erfc(self.alpha * r) / r;
            }
            for (g, coefficient) in &self.reciprocal {
                value += coefficient * dot(*g, displacement).cos();
            }
            value -= self.background;
            if same_site {
                value -= self.self_term;
            }
            value
        }

        pub fn field_kernel(&self, displacement: [f64; 3], same_site: bool) -> [f64; 3] {
            let mut value = [0.0; 3];
            for image in &self.real_images {
                if same_site && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let shifted = [
                    displacement[0] + t[0],
                    displacement[1] + t[1],
                    displacement[2] + t[2],
                ];
                let r = norm(shifted);
                if r <= 1.0e-14 || r > self.real_cutoff {
                    continue;
                }
                // d/dr [erfc(αr)/r] applied through ∇r = r̂:
                // ∇ = −[erfc(αr)/r³ + (2α/√π) e^{−α²r²}/r²] · (r+T).
                let gaussian = (-self.alpha * self.alpha * r * r).exp();
                let radial = -(erfc(self.alpha * r) / (r * r * r)
                    + 2.0 * self.alpha / std::f64::consts::PI.sqrt() * gaussian / (r * r));
                for axis in 0..3 {
                    value[axis] += radial * shifted[axis];
                }
            }
            for (g, coefficient) in &self.reciprocal {
                let sine = dot(*g, displacement).sin();
                for axis in 0..3 {
                    value[axis] -= coefficient * sine * g[axis];
                }
            }
            value
        }

        pub fn field_gradient_kernel(
            &self,
            displacement: [f64; 3],
            same_site: bool,
        ) -> [[f64; 3]; 3] {
            let mut value = [[0.0; 3]; 3];
            for image in &self.real_images {
                if same_site && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let shifted = [
                    displacement[0] + t[0],
                    displacement[1] + t[1],
                    displacement[2] + t[2],
                ];
                let r = norm(shifted);
                if r <= 1.0e-14 || r > self.real_cutoff {
                    continue;
                }
                // f(r) = erfc(αr)/r:  H = (f'' − f'/r)·r̂r̂ + (f'/r)·δ.
                let gaussian = (-self.alpha * self.alpha * r * r).exp();
                let erfc_value = erfc(self.alpha * r);
                let two_alpha_over_sqrt_pi = 2.0 * self.alpha / std::f64::consts::PI.sqrt();
                let f_prime = -(erfc_value / (r * r) + two_alpha_over_sqrt_pi * gaussian / r);
                let f_second = 2.0 * erfc_value / (r * r * r)
                    + two_alpha_over_sqrt_pi
                        * gaussian
                        * (2.0 / (r * r) + 2.0 * self.alpha * self.alpha);
                let radial = (f_second - f_prime / r) / (r * r);
                let isotropic = f_prime / r;
                for row in 0..3 {
                    for col in 0..3 {
                        value[row][col] += radial * shifted[row] * shifted[col];
                    }
                    value[row][row] += isotropic;
                }
            }
            for (g, coefficient) in &self.reciprocal {
                let cosine = dot(*g, displacement).cos();
                for row in 0..3 {
                    for col in 0..3 {
                        value[row][col] -= coefficient * cosine * g[row] * g[col];
                    }
                }
            }
            if same_site {
                // Remove the T=0 Gaussian screening charge that the reciprocal
                // sum re-added: ∇∇[erf(αr)/r]|₀ = −(4α³/3√π)δ.
                let self_hessian = 4.0 * self.alpha.powi(3) / (3.0 * std::f64::consts::PI.sqrt());
                for row in 0..3 {
                    value[row][row] += self_hessian;
                }
            }
            value
        }

        pub fn field_hessian_kernel(
            &self,
            displacement: [f64; 3],
            same_site: bool,
        ) -> [[[f64; 3]; 3]; 3] {
            let mut value = [[[0.0; 3]; 3]; 3];
            for image in &self.real_images {
                if same_site && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let shifted = [
                    displacement[0] + t[0],
                    displacement[1] + t[1],
                    displacement[2] + t[2],
                ];
                let r = norm(shifted);
                if r <= 1.0e-14 || r > self.real_cutoff {
                    continue;
                }
                let gaussian = (-self.alpha * self.alpha * r * r).exp();
                let erfc_value = erfc(self.alpha * r);
                let two_alpha_over_sqrt_pi = 2.0 * self.alpha / std::f64::consts::PI.sqrt();
                let alpha2 = self.alpha * self.alpha;
                let f_prime = -(erfc_value / (r * r) + two_alpha_over_sqrt_pi * gaussian / r);
                let f_second = 2.0 * erfc_value / (r * r * r)
                    + two_alpha_over_sqrt_pi * gaussian * (2.0 / (r * r) + 2.0 * alpha2);
                let f_third = -6.0 * erfc_value / (r * r * r * r)
                    - two_alpha_over_sqrt_pi
                        * gaussian
                        * (6.0 / (r * r * r) + 4.0 * alpha2 / r + 4.0 * alpha2 * alpha2 * r);
                let g = f_second - f_prime / r;
                let g_prime = f_third - f_second / r + f_prime / (r * r);
                let unit = [shifted[0] / r, shifted[1] / r, shifted[2] / r];
                let radial = g_prime - 2.0 * g / r;
                let isotropic = g / r;
                for a in 0..3 {
                    for b in 0..3 {
                        for c in 0..3 {
                            let mut term = radial * unit[a] * unit[b] * unit[c];
                            if a == b {
                                term += isotropic * unit[c];
                            }
                            if a == c {
                                term += isotropic * unit[b];
                            }
                            if b == c {
                                term += isotropic * unit[a];
                            }
                            value[a][b][c] += term;
                        }
                    }
                }
            }
            for (g_vec, coefficient) in &self.reciprocal {
                let sine = dot(*g_vec, displacement).sin();
                for a in 0..3 {
                    for b in 0..3 {
                        for c in 0..3 {
                            value[a][b][c] += coefficient * sine * g_vec[a] * g_vec[b] * g_vec[c];
                        }
                    }
                }
            }
            value
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Analytic-stress gate (electronic sector): the monopole Ewald stress
    /// `EwaldSummation::stress` matches central FD of `E = ½ qᵀ Γ q` under a
    /// single-component strain. The FD rebuilds the Ewald sum at a FIXED α
    /// (energy is α-independent to the 1e-12 tolerance) so real/reciprocal set
    /// changes at the cutoffs contribute only ~tolerance — well under the gate.
    /// Charged cell (Σq ≠ 0) so the uniform-background piece is exercised too.
    #[test]
    fn monopole_ewald_stress_matches_finite_differences() {
        let a = 6.5;
        let base_rows = [[a, 0.0, 0.0], [0.4, a, 0.0], [-0.2, 0.3, a]];
        let base_positions = [[0.0, 0.0, 0.0], [2.2, 1.3, 0.8], [1.0, 3.1, 2.0]];
        let charges = [0.4, -0.25, -0.1]; // Σq = 0.05 (charged → background piece)
        let alpha = 0.35;
        let tol = 1.0e-12;
        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let positions: Vec<[f64; 3]> = base_positions
                .iter()
                .map(|&p| strain_apply(eps, p))
                .collect();
            let lattice = Lattice::new([
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ])
            .expect("strained lattice");
            let ewald = EwaldSummation::with_alpha(&lattice, alpha, tol).expect("ewald");
            let gamma = ewald.coulomb_matrix(&positions);
            let mut e = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    e += 0.5 * charges[i] * charges[j] * gamma[i][j];
                }
            }
            e
        };
        let base_lattice = Lattice::new(base_rows).expect("lattice");
        let volume = base_lattice.volume();
        let base_ewald = EwaldSummation::with_alpha(&base_lattice, alpha, tol).expect("ewald");
        let sigma = base_ewald.stress(&base_positions, &charges, volume);
        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step) / volume;
                let analytic = sigma[a_ax][b_ax];
                assert!(
                    (analytic - fd).abs() < 1.0e-7,
                    "monopole Ewald stress mismatch at ({a_ax},{b_ax}): \
                     analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// NaCl rocksalt: fcc primitive cell, Na at the origin, Cl at the body
    /// center of the primitive cell (= (½,½,½) fractional), conventional
    /// lattice parameter `a`, nearest-neighbor distance `a/2`.
    fn rocksalt(a: f64) -> (Lattice, Vec<[f64; 3]>, Vec<f64>) {
        let h = 0.5 * a;
        let lattice = Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc");
        let na = [0.0, 0.0, 0.0];
        let cl = lattice.cartesian_from_fractional([0.5, 0.5, 0.5]);
        (lattice, vec![na, cl], vec![1.0, -1.0])
    }

    const NACL_MADELUNG: f64 = 1.747_564_594_633_182_2;
    const CSCL_MADELUNG: f64 = 1.762_674_773_070_99;

    #[test]
    fn nacl_madelung_constant() {
        let a = 10.66;
        let (lattice, positions, charges) = rocksalt(a);
        let ewald = EwaldSummation::new(&lattice, 2, 1.0e-12).expect("ewald");
        let energy = ewald.energy(&positions, &charges).expect("energy");
        // E per ion pair = −M / r_nn with r_nn = a/2.
        let madelung = -energy * (0.5 * a);
        assert!(
            (madelung - NACL_MADELUNG).abs() < 1.0e-8 * NACL_MADELUNG,
            "NaCl Madelung: {madelung} vs {NACL_MADELUNG}"
        );
    }

    #[test]
    fn cscl_madelung_constant() {
        let a = 7.7;
        let lattice = Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic");
        let positions = vec![[0.0, 0.0, 0.0], [0.5 * a, 0.5 * a, 0.5 * a]];
        let charges = vec![1.0, -1.0];
        let ewald = EwaldSummation::new(&lattice, 2, 1.0e-12).expect("ewald");
        let energy = ewald.energy(&positions, &charges).expect("energy");
        // r_nn = √3 a / 2; M defined against the nearest-neighbor distance.
        let r_nn = 3.0_f64.sqrt() * 0.5 * a;
        let madelung = -energy * r_nn;
        assert!(
            (madelung - CSCL_MADELUNG).abs() < 1.0e-8 * CSCL_MADELUNG,
            "CsCl Madelung: {madelung} vs {CSCL_MADELUNG}"
        );
    }

    /// The primary self-test: the total is α-independent (real/reciprocal/
    /// self/background all correct) — for a NEUTRAL and, crucially, for a
    /// CHARGED cell (the background term is exercised only there).
    #[test]
    fn alpha_independence_neutral_and_charged() {
        let a = 10.66;
        let (lattice, positions, charges) = rocksalt(a);
        let reference = EwaldSummation::with_alpha(&lattice, 0.35, 1.0e-12)
            .expect("ewald")
            .energy(&positions, &charges)
            .expect("energy");
        for alpha in [0.2, 0.5, 0.7] {
            let value = EwaldSummation::with_alpha(&lattice, alpha, 1.0e-12)
                .expect("ewald")
                .energy(&positions, &charges)
                .expect("energy");
            assert!(
                (value - reference).abs() < 1.0e-9,
                "neutral alpha dependence: {value} vs {reference} at alpha={alpha}"
            );
        }

        // Charged cell: one bare cation on a cubic lattice.
        let cubic = Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic");
        let ion_positions = vec![[0.0, 0.0, 0.0]];
        let ion_charges = vec![1.0];
        let charged_reference = EwaldSummation::with_alpha(&cubic, 0.35, 1.0e-12)
            .expect("ewald")
            .energy(&ion_positions, &ion_charges)
            .expect("energy");
        assert!(charged_reference.is_finite() && charged_reference < 0.0);
        for alpha in [0.2, 0.5, 0.7] {
            let value = EwaldSummation::with_alpha(&cubic, alpha, 1.0e-12)
                .expect("ewald")
                .energy(&ion_positions, &ion_charges)
                .expect("energy");
            assert!(
                (value - charged_reference).abs() < 1.0e-9,
                "charged alpha dependence: {value} vs {charged_reference} at alpha={alpha}"
            );
        }
    }

    /// The derivative kernels are consistent with the potential: the field
    /// is the FD gradient of `pair_potential`, the field gradient the FD
    /// gradient of the field (off-diagonal pair, so no self subtleties).
    /// The lattices of the slab tests: the vacuum along each of the three
    /// lattice vectors, oblique in the plane and tilted against it.
    fn slabs(vacuum: f64) -> Vec<(usize, Lattice)> {
        let rows = [[7.3, 0.4, -0.9], [1.9, 8.1, 0.7], [0.12, 0.05, 1.0]];
        (0..3)
            .map(|axis| {
                // Cyclic, so the cell stays right-handed.
                let mut cell = [[0.0; 3]; 3];
                cell[(axis + 1) % 3] = rows[0];
                cell[(axis + 2) % 3] = rows[1];
                cell[axis] = rows[2].map(|value| value * vacuum);
                let mut mask = [true; 3];
                mask[axis] = false;
                let mask = crate::periodic::Periodicity::new(mask).unwrap();
                (axis, Lattice::with_periodicity(cell, mask).unwrap())
            })
            .collect()
    }

    /// `Σ_T' 1/|r + T|` over the slab alone without its divergent constant: the
    /// two-dimensional Ewald sum of
    /// [Parry (1975)](https://doi.org/10.1016/0039-6028(75)90362-3) in the form of
    /// [Grzybowski, Gwóźdź and Bródka (2000)](https://doi.org/10.1103/PhysRevB.61.6706),
    /// written here from scratch.
    fn two_dimensional_sum(
        lattice: &Lattice,
        axis: usize,
        r: [f64; 3],
        same_site: bool,
        alpha: f64,
    ) -> f64 {
        let pi = std::f64::consts::PI;
        let (a, b) = (
            lattice.vectors()[(axis + 1) % 3],
            lattice.vectors()[(axis + 2) % 3],
        );
        let normal = super::super::lattice::cross(a, b);
        let area = norm3(normal);
        let n = normal.map(|value| value / area);
        let z = dot(r, n);
        let mut sum = 0.0;
        for i in -9..=9 {
            for j in -9..=9 {
                let u: [f64; 3] =
                    std::array::from_fn(|c| r[c] + f64::from(i) * a[c] + f64::from(j) * b[c]);
                let distance = norm3(u);
                if same_site && i == 0 && j == 0 {
                    sum -= 2.0 * alpha / pi.sqrt();
                } else {
                    sum += erfc(alpha * distance) / distance;
                }
            }
        }
        let scale = 2.0 * pi / area;
        let ga = super::super::lattice::cross(b, n).map(|value| value * scale);
        let gb = super::super::lattice::cross(n, a).map(|value| value * scale);
        for i in -14..=14 {
            for j in -14..=14 {
                if i == 0 && j == 0 {
                    continue;
                }
                let g: [f64; 3] =
                    std::array::from_fn(|c| f64::from(i) * ga[c] + f64::from(j) * gb[c]);
                let k = norm3(g);
                let half = k / (2.0 * alpha);
                sum += pi / (area * k)
                    * dot(g, r).cos()
                    * ((k * z).exp() * erfc(half + alpha * z)
                        + (-k * z).exp() * erfc(half - alpha * z));
            }
        }
        sum - 2.0 * pi.sqrt() / area
            * ((-alpha * alpha * z * z).exp() / alpha
                + pi.sqrt() * z * (1.0 - erfc(alpha * z)))
    }

    #[test]
    fn a_slab_has_the_sum_of_the_isolated_slab() {
        // Against the two-dimensional sum every pair, on one site or two and
        // at any height, differs by the same constant, which a neutral slab
        // does not see: `πh/(3A)`.
        let separations = [
            ([0.0; 3], true),
            ([2.1, 3.3, 0.4], false),
            ([-3.4, 2.2, 5.7], false),
            ([4.9, -1.2, -7.9], false),
        ];
        for vacuum in [38.0, 70.0] {
            for (axis, lattice) in slabs(vacuum) {
                let volume = lattice.volume();
                let area = norm3(super::super::lattice::cross(
                    lattice.vectors()[(axis + 1) % 3],
                    lattice.vectors()[(axis + 2) % 3],
                ));
                let constant = std::f64::consts::PI * volume / (3.0 * area * area);
                let ewald = EwaldSummation::with_alpha(&lattice, 0.4, 1.0e-13).unwrap();
                let stack = ewald.clone().over_the_stack();
                let mut largest = 0.0f64;
                for (r, same_site) in separations {
                    let planar = two_dimensional_sum(&lattice, axis, r, same_site, 0.5);
                    let other = two_dimensional_sum(&lattice, axis, r, same_site, 0.42);
                    assert!((planar - other).abs() < 1.0e-11, "{planar} {other}");
                    let error = ewald.pair_potential(r, same_site) - planar - constant;
                    assert!(error.abs() < 2.0e-10, "axis {axis}, {vacuum}, {r:?}: {error:e}");
                    let plain = stack.pair_potential(r, same_site) - planar - constant;
                    largest = largest.max(plain.abs());
                }
                assert!(largest > 1.0e-2, "the stack misses nothing: {largest:e}");
            }
        }
    }

    #[test]
    fn the_slab_term_is_differentiated_by_position_and_strain() {
        for (axis, lattice) in slabs(26.0) {
            let ewald = EwaldSummation::with_alpha(&lattice, 0.35, 1.0e-13).unwrap();
            let step = 1.0e-3;
            // Fourth-order central difference of a function of the step.
            let slope = |f: &dyn Fn(f64) -> f64| {
                (8.0 * (f(step) - f(-step)) - (f(2.0 * step) - f(-2.0 * step))) / (12.0 * step)
            };
            for (r, same_site) in [([0.0; 3], true), ([2.4, 1.3, 6.2], false)] {
                let moved = |c: usize, h: f64| {
                    let mut out = r;
                    out[c] += h;
                    out
                };
                let field = ewald.field_kernel(r, same_site);
                let gradient = ewald.field_gradient_kernel(r, same_site);
                let joint = ewald.field_derivatives(r, same_site, true);
                let third = ewald.field_hessian_kernel(r, same_site);
                for a in 0..3 {
                    assert!((joint.field[a] - field[a]).abs() < 1.0e-13);
                    for b in 0..3 {
                        assert!((joint.gradient[a][b] - gradient[a][b]).abs() < 1.0e-13);
                    }
                    if same_site {
                        continue;
                    }
                    let value = slope(&|h| ewald.pair_potential(moved(a, h), false));
                    assert!((field[a] - value).abs() < 1.0e-10, "{axis} {a}");
                    for b in 0..3 {
                        let value = slope(&|h| ewald.field_kernel(moved(b, h), false)[a]);
                        assert!((gradient[a][b] - value).abs() < 1.0e-10, "{axis} {a} {b}");
                        for c in 0..3 {
                            let value =
                                slope(&|h| ewald.field_gradient_kernel(moved(c, h), false)[a][b]);
                            assert!((third[a][b][c] - value).abs() < 1.0e-10);
                        }
                    }
                }
                let strains = (
                    ewald.pair_potential_strain(r, same_site),
                    ewald.field_kernel_strain(r, same_site),
                    ewald.field_gradient_kernel_strain(r, same_site),
                );
                for a in 0..3 {
                    for b in 0..3 {
                        let strained = |h: f64| {
                            let deform = |v: [f64; 3]| {
                                let mut out = v;
                                out[a] += h * v[b];
                                out
                            };
                            let rows = lattice.vectors().map(deform);
                            // The same image and wave-vector sets.
                            (
                                ewald.lift::<f64>(&rows, ReciprocalPhase::General),
                                deform(r),
                            )
                        };
                        let value = slope(&|h| {
                            let (ewald, r) = strained(h);
                            ewald.pair_potential(r, same_site)
                        });
                        assert!((strains.0[a][b] - value).abs() < 1.0e-9, "{axis} {a}{b}");
                        for c in 0..3 {
                            let value = slope(&|h| {
                                let (ewald, r) = strained(h);
                                ewald.field_kernel(r, same_site)[c]
                            });
                            assert!((strains.1[c][a][b] - value).abs() < 1.0e-9);
                            for d in 0..3 {
                                let value = slope(&|h| {
                                    let (ewald, r) = strained(h);
                                    ewald.field_gradient_kernel(r, same_site)[c][d]
                                });
                                assert!((strains.2[c][d][a][b] - value).abs() < 1.0e-9);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_slab_term_takes_the_separation_as_it_is_given() {
        // Beyond a cell the periodic part goes to a representative; the term,
        // which is not periodic along the normal, must not.
        for (axis, lattice) in slabs(26.0) {
            let ewald = EwaldSummation::with_alpha(&lattice, 0.35, 1.0e-12).unwrap();
            let stack = ewald.clone().over_the_stack();
            let (normal, strength) = ewald.slab_term().unwrap();
            for turns in [1.3, -2.4] {
                let far = lattice.vectors()[axis].map(|value| turns * value);
                let height = dot(far, normal);
                assert!(height.abs() > 26.0);
                let term =
                    ewald.pair_potential(far, false) - stack.pair_potential(far, false);
                assert!((term + 0.5 * strength * height * height).abs() < 1.0e-12);
                let joint = ewald.field_derivatives(far, false, false).field;
                let [with, without] =
                    [&ewald, &stack].map(|ewald| ewald.field_kernel(far, false));
                for c in 0..3 {
                    let term = -strength * height * normal[c];
                    assert!((with[c] - without[c] - term).abs() < 1.0e-12);
                    assert!((joint[c] - with[c]).abs() < 1.0e-12);
                }
            }
        }
    }

    #[test]
    fn the_stress_of_a_slab_is_that_of_its_pairs() {
        let positions = [[0.3, 0.2, 0.1], [2.9, 3.1, 4.4], [-1.7, 4.0, 7.3]];
        for (_, lattice) in slabs(26.0) {
            let ewald = EwaldSummation::with_alpha(&lattice, 0.35, 1.0e-12).unwrap();
            // Charged as well as neutral: the pair form holds for both.
            for charges in [[0.5, -0.2, -0.3], [0.7, 0.4, -0.3]] {
                let volume = lattice.volume();
                let stress = ewald.stress(&positions, &charges, volume);
                let mut pairs = [[0.0; 3]; 3];
                for i in 0..3 {
                    for j in 0..3 {
                        let r = std::array::from_fn(|c| positions[i][c] - positions[j][c]);
                        let term = ewald.pair_potential_strain(r, i == j);
                        for a in 0..3 {
                            for b in 0..3 {
                                pairs[a][b] += 0.5 * charges[i] * charges[j] * term[a][b] / volume;
                            }
                        }
                    }
                }
                for a in 0..3 {
                    for b in 0..3 {
                        assert!((stress[a][b] - pairs[a][b]).abs() < 1.0e-14);
                    }
                }
            }
        }
    }

    #[test]
    fn only_a_slab_carries_the_term() {
        use crate::periodic::Periodicity;
        let rows = [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 30.0]];
        for mask in 1..8 {
            let axes: [bool; 3] = std::array::from_fn(|axis| mask >> axis & 1 == 1);
            let lattice =
                Lattice::with_periodicity(rows, Periodicity::new(axes).unwrap()).unwrap();
            let ewald = EwaldSummation::new(&lattice, 2, 1.0e-9).unwrap();
            let periodic = axes.iter().filter(|axis| **axis).count();
            assert_eq!(ewald.slab_term().is_some(), periodic == 2, "{axes:?}");
            if let Some((normal, strength)) = ewald.slab_term() {
                let vacuum = axes.iter().position(|axis| !axis).unwrap();
                for (axis, value) in normal.iter().enumerate() {
                    assert_eq!(value.abs(), if axis == vacuum { 1.0 } else { 0.0 });
                }
                assert!((strength - four_pi() / (64.0 * 30.0)).abs() < 1.0e-16);
            }
        }
    }

    #[test]
    fn derivative_kernels_match_finite_differences() {
        let a = 10.66;
        let (lattice, _, _) = rocksalt(a);
        let ewald = EwaldSummation::with_alpha(&lattice, 0.35, 1.0e-12).expect("ewald");
        let displacement = [1.3, -0.7, 2.1];
        let step = 1.0e-5;

        let field = ewald.field_kernel(displacement, false);
        let hessian = ewald.field_gradient_kernel(displacement, false);
        for axis in 0..3 {
            let mut plus = displacement;
            let mut minus = displacement;
            plus[axis] += step;
            minus[axis] -= step;
            let fd_field = (ewald.pair_potential(plus, false) - ewald.pair_potential(minus, false))
                / (2.0 * step);
            assert!(
                (field[axis] - fd_field).abs() < 1.0e-8,
                "field FD mismatch on axis {axis}: {} vs {fd_field}",
                field[axis]
            );
            let field_plus = ewald.field_kernel(plus, false);
            let field_minus = ewald.field_kernel(minus, false);
            for row in 0..3 {
                let fd_hessian = (field_plus[row] - field_minus[row]) / (2.0 * step);
                assert!(
                    (hessian[row][axis] - fd_hessian).abs() < 1.0e-7,
                    "hessian FD mismatch at ({row},{axis}): {} vs {fd_hessian}",
                    hessian[row][axis]
                );
            }
        }
    }

    /// The third-derivative kernel is the FD gradient of the field-gradient
    /// kernel (PBC Phase 7 — the µ–µ/q–Θ force leg).
    #[test]
    fn field_hessian_kernel_matches_finite_differences() {
        let a = 10.66;
        let (lattice, _, _) = rocksalt(a);
        let ewald = EwaldSummation::with_alpha(&lattice, 0.35, 1.0e-12).expect("ewald");
        let displacement = [1.3, -0.7, 2.1];
        let step = 1.0e-5;

        let third = ewald.field_hessian_kernel(displacement, false);
        for axis in 0..3 {
            let mut plus = displacement;
            let mut minus = displacement;
            plus[axis] += step;
            minus[axis] -= step;
            let hessian_plus = ewald.field_gradient_kernel(plus, false);
            let hessian_minus = ewald.field_gradient_kernel(minus, false);
            for row in 0..3 {
                for col in 0..3 {
                    let fd = (hessian_plus[row][col] - hessian_minus[row][col]) / (2.0 * step);
                    assert!(
                        (third[row][col][axis] - fd).abs() < 1.0e-6,
                        "third-kernel FD mismatch at ({row},{col},{axis}): {} vs {fd}",
                        third[row][col][axis]
                    );
                }
            }
        }
    }

    /// One pass against the three separate kernels, for pairs inside, outside
    /// and on the edge of the reduced cell, for the same site, and on a skew
    /// cell whose `G` list has no accidental symmetry.
    #[test]
    fn field_derivatives_are_the_three_kernels() {
        let lattice = Lattice::new([[9.0, 0.3, -0.5], [1.1, 8.2, 0.7], [-0.4, 2.0, 10.5]]).unwrap();
        let ewald = EwaldSummation::new(&lattice, 4, 1.0e-13).unwrap();
        for m in ewald.reciprocal_terms() {
            let opposite = m.m.map(|x| -x);
            assert!(ewald.reciprocal_terms().iter().any(|n| n.m == opposite), "{:?}", m.m);
        }
        let pairs = [
            ([0.0; 3], true),
            ([1.3, -0.4, 2.2], false),
            ([4.5, 4.1, 5.2], false),
            ([25.0, -3.0, 14.0], false),
            ([0.02, 0.01, -0.03], false),
        ];
        for (displacement, same_site) in pairs {
            for third in [false, true] {
                let one = ewald.field_derivatives(displacement, same_site, third);
                let close = |what: &str, x: f64, y: f64, scale: f64| {
                    let error = (x - y).abs();
                    assert!(
                        error <= 1.0e-12 * scale.max(1.0),
                        "{what} {displacement:?}: {x:e} vs {y:e}"
                    );
                };
                let field = ewald.field_kernel(displacement, same_site);
                let gradient = ewald.field_gradient_kernel(displacement, same_site);
                let hessian = ewald.field_hessian_kernel(displacement, same_site);
                let field_scale = field.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let gradient_scale = gradient.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
                let hessian_scale =
                    hessian.iter().flatten().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
                assert!(gradient_scale > 1.0e-3);
                assert_eq!(hessian_scale > 1.0e-3, !same_site);
                for a in 0..3 {
                    close("field", one.field[a], field[a], field_scale);
                    for b in 0..3 {
                        close("gradient", one.gradient[a][b], gradient[a][b], gradient_scale);
                        for c in 0..3 {
                            let expected = if third { hessian[a][b][c] } else { 0.0 };
                            close("hessian", one.hessian[a][b][c], expected, hessian_scale);
                        }
                    }
                }
            }
        }
    }

    /// Toy multipole lattice energy with charges, dipoles, and traceless
    /// quadrupoles contracted against the derivative kernels — including the
    /// SAME-SITE diagonal kernels. α-independence is the decisive test of
    /// the real/reciprocal/self split for every tensor order.
    #[test]
    fn multipole_kernel_alpha_independence() {
        let a = 9.4;
        let lattice = Lattice::new([[a, 0.0, 0.0], [0.2, a, 0.0], [-0.1, 0.3, a]]).expect("cell");
        let positions = [[0.0, 0.0, 0.0], [2.9, 1.1, 3.4]];
        let charges = [0.4, -0.4];
        let dipoles = [[0.1, -0.2, 0.05], [-0.15, 0.08, 0.12]];
        // Traceless symmetric quadrupoles.
        let quadrupoles = [
            [[0.2, 0.05, -0.1], [0.05, -0.12, 0.03], [-0.1, 0.03, -0.08]],
            [
                [-0.15, 0.02, 0.07],
                [0.02, 0.06, -0.04],
                [0.07, -0.04, 0.09],
            ],
        ];

        let toy_energy = |alpha: f64| -> f64 {
            let ewald = EwaldSummation::with_alpha(&lattice, alpha, 1.0e-12).expect("ewald");
            let mut energy = 0.0;
            for i in 0..2 {
                for j in i..2 {
                    let weight = if i == j { 0.5 } else { 1.0 };
                    let displacement = [
                        positions[i][0] - positions[j][0],
                        positions[i][1] - positions[j][1],
                        positions[i][2] - positions[j][2],
                    ];
                    let field = ewald.field_kernel(displacement, i == j);
                    let hessian = ewald.field_gradient_kernel(displacement, i == j);
                    // q–µ (both directions), µ–µ, q–Θ — the AES bare forms.
                    let mut mu_i_g = 0.0;
                    let mut mu_j_g = 0.0;
                    let mut mu_h_mu = 0.0;
                    let mut theta_i_h = 0.0;
                    let mut theta_j_h = 0.0;
                    for row in 0..3 {
                        mu_i_g += dipoles[i][row] * field[row];
                        mu_j_g += dipoles[j][row] * field[row];
                        for col in 0..3 {
                            mu_h_mu += dipoles[i][row] * hessian[row][col] * dipoles[j][col];
                            theta_i_h += quadrupoles[i][row][col] * hessian[row][col];
                            theta_j_h += quadrupoles[j][row][col] * hessian[row][col];
                        }
                    }
                    energy += weight
                        * (-(charges[j] * mu_i_g) + charges[i] * mu_j_g - mu_h_mu
                            + (charges[j] * theta_i_h + charges[i] * theta_j_h) / 3.0);
                }
            }
            energy
        };

        let reference = toy_energy(0.35);
        assert!(reference.is_finite() && reference.abs() > 1.0e-8);
        for alpha in [0.22, 0.5, 0.65] {
            let value = toy_energy(alpha);
            assert!(
                (value - reference).abs() < 1.0e-9,
                "multipole kernel alpha dependence: {value} vs {reference} at alpha={alpha}"
            );
        }
    }

    /// Molecular limit: in a huge box the kernels reduce to the bare
    /// `∇(1/r)` and `∇∇(1/r)` tensors, and the same-site kernels vanish.
    #[test]
    fn derivative_kernels_molecular_limit() {
        let l = 220.0;
        let lattice = Lattice::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]).expect("box");
        let ewald = EwaldSummation::new(&lattice, 2, 1.0e-12).expect("ewald");
        let displacement = [1.9, -1.1, 0.7];
        let r2: f64 = displacement.iter().map(|x| x * x).sum();
        let r = r2.sqrt();

        let field = ewald.field_kernel(displacement, false);
        let hessian = ewald.field_gradient_kernel(displacement, false);
        for row in 0..3 {
            let bare_field = -displacement[row] / (r * r2);
            assert!(
                (field[row] - bare_field).abs() < 1.0e-6,
                "field molecular limit on {row}: {} vs {bare_field}",
                field[row]
            );
            for col in 0..3 {
                let mut bare = 3.0 * displacement[row] * displacement[col] / (r2 * r2 * r);
                if row == col {
                    bare -= 1.0 / (r * r2);
                }
                assert!(
                    (hessian[row][col] - bare).abs() < 1.0e-6,
                    "hessian molecular limit at ({row},{col}): {} vs {bare}",
                    hessian[row][col]
                );
            }
        }

        let self_field = ewald.field_kernel([0.0; 3], true);
        let self_hessian = ewald.field_gradient_kernel([0.0; 3], true);
        for row in 0..3 {
            assert!(self_field[row].abs() < 1.0e-9, "self field nonzero");
            for col in 0..3 {
                assert!(
                    self_hessian[row][col].abs() < 1.0e-6,
                    "self hessian survives the molecular limit at ({row},{col}): {}",
                    self_hessian[row][col]
                );
            }
        }
    }

    #[test]
    fn large_cell_keeps_a_well_conditioned_reciprocal_lattice() {
        let positions = [[0.0, 0.0, 0.0], [1.0, -0.5, 0.25]];
        let distance = (1.0_f64 + 0.25 + 0.0625).sqrt();
        let bare_energy = -1.0 / distance;
        let mut image_counts = None;
        for scale in [1.0_f64, 2.0, 4.0] {
            let cell = Lattice::new([
                [1024.0 * scale, 0.0, 0.0],
                [0.0, 1056.0 * scale, 0.0],
                [0.0, 0.0, 1088.0 * scale],
            ])
            .expect("large orthorhombic cell");
            let ewald = EwaldSummation::new(&cell, 2, 1.0e-12).expect("large-cell Ewald split");
            let counts = (ewald.real_images().len(), ewald.reciprocal_terms().len());
            assert!(counts.0 > 0 && counts.1 > 0);
            assert_eq!(*image_counts.get_or_insert(counts), counts);
            let energy = ewald.energy(&positions, &[1.0, -1.0]).unwrap();
            let energy_error = (energy - bare_energy).abs();
            assert!(energy_error * scale.powi(3) < 1.0e-8, "{energy_error:.16e}");
            let field = ewald.field_kernel(positions[1], false);
            for (axis, component) in field.into_iter().enumerate() {
                let bare_field = -positions[1][axis] / distance.powi(3);
                assert!((component - bare_field).abs() * scale.powi(3) < 1.0e-8);
            }
            println!("large-cell neutral energy error {energy_error:.3e} Eh");
        }
    }

    /// Gate 3: the Ewald energy is size-extensive on a supercell.
    #[test]
    fn supercell_invariance() {
        let a = 10.66;
        let (lattice, positions, charges) = rocksalt(a);
        let unit = EwaldSummation::new(&lattice, 2, 1.0e-12)
            .expect("ewald")
            .energy(&positions, &charges)
            .expect("energy");

        let vectors = lattice.vectors();
        let doubled = Lattice::new([
            [
                2.0 * vectors[0][0],
                2.0 * vectors[0][1],
                2.0 * vectors[0][2],
            ],
            vectors[1],
            vectors[2],
        ])
        .expect("supercell");
        let shift = lattice.translation([1, 0, 0]);
        let mut super_positions = positions.clone();
        for position in &positions {
            super_positions.push([
                position[0] + shift[0],
                position[1] + shift[1],
                position[2] + shift[2],
            ]);
        }
        let super_charges = vec![1.0, -1.0, 1.0, -1.0];
        let doubled_energy = EwaldSummation::new(&doubled, 4, 1.0e-12)
            .expect("ewald")
            .energy(&super_positions, &super_charges)
            .expect("energy");
        assert!(
            (doubled_energy - 2.0 * unit).abs() < 1.0e-9,
            "Ewald not size-extensive: {doubled_energy} vs 2×{unit}"
        );
    }
}
