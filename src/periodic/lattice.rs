// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Lattice for periodic boundary conditions (conventions in
//! `src/periodic/THEORY.md` §1; per-axis periodicity in §13).
//!
//! Lattice vectors are the ROWS of a 3×3 matrix `A` (ASE convention), stored
//! in Bohr. A fractional coordinate `f` maps to Cartesian `r = fᵀA`
//! (`r_α = Σ_i f_i A[i][α]`). The reciprocal rows satisfy
//! `a_i · b_j = 2π δ_ij`.
//!
//! # Per-axis periodicity (v0.4.0)
//! A [`Lattice`] carries a [`Periodicity`] mask. [`Lattice::new`] builds the
//! 3D bulk (`T T T`, every historical call site, bit-identical);
//! [`Lattice::with_periodicity`] builds a slab (`T T F`) or a chain (`T F F`)
//! whose non-periodic rows only span the vacuum. Every real-space image
//! enumeration reads the mask ([`super::neighbors::lattice_translations_within`]
//! and the softmin window here emit only `n = 0` along a vacuum axis), so the
//! short-range physics of a slab is EXACTLY the slab's. The Ewald sums stay 3D
//! over the vacuum-padded cell — a real-space/reciprocal pair that must share
//! one lattice ([`super::neighbors::lattice_translations_within_bulk`]) — and
//! the resulting stack interaction is measured and gated in
//! [`super::reduced`].
//!
//! # the periodic and strain Jet seeds genericization (design §1.3 (the periodic and strain Jet seeds), §1.4(e)/(f), §1.2)
//! The cell algebra the STRAIN chain runs through — [`dot`], [`cross`],
//! [`det`], [`reciprocal`], [`cartesian_from_fractional_rows`],
//! [`fractional_from_cartesian_rows`], [`translation_rows`] — and the whole
//! softmin image window ([`softmin_weights`], [`softmin_images_window`],
//! [`softmin_images`]) are generic over [`Scalar`], so the same bodies run at
//! `T = f64` (every production call site, bit-identical) and at `T = Jet`
//! (analytic strain / Cartesian derivatives to fourth order). [`Lattice`]
//! itself stays an `f64` type: its methods are thin `T = f64` instantiations
//! of those free functions, and the Jet consumers call the free functions on
//! seeded rows `A(ε) = A⁰(1+ε)ᵀ`
//! ([`crate::jet::seed::seed`]) instead of building a strained `Lattice`.
//!
//! Under a strain seed the image translation `T = n·A(ε)` is Jet-valued
//! ([`translation_rows`], design §1.4(f)) and the softmin weights
//! `w_T ∝ exp(−(d_T² − best)/τ²)/Σ` differentiate automatically; `best` stays
//! an `f64` CONSTANT because it cancels identically in the normalization
//! (design §1.2 — see [`softmin_weights`]).
//!
//! `mod legacy` holds the pre-the periodic and strain Jet seeds `f64` bodies verbatim; the `to_bits` gate
//! against them lives in [`crate::jet`]`::periodic_slice`.

use crate::error::{GxtbError, Result};
use crate::jet::{LhsOps, Scalar};
pub use crate::molecule::Periodicity;

/// Minimum signed volume relative to the product of the three row norms.
const MIN_RELATIVE_CELL_VOLUME: f64 = 32.0 * f64::EPSILON;

// ---------------------------------------------------------------------------
// `f64 ∘ f64` hoists (design §1.2, the `LhsOps` rule)
// ---------------------------------------------------------------------------
//
// Inside a scope carrying `where f64: LhsOps<T>` an `f64 ∘ f64` binary
// operation resolves against the param-env candidate `f64: Op<T>` and fails to
// compile. Every purely-`f64` product below is therefore computed by a
// NON-generic `#[inline(always)]` helper, in the exact operation order of the
// pre-the periodic and strain Jet seeds body.

/// `2π` — the literal `2.0 * std::f64::consts::PI` of the pre-the periodic and strain Jet seeds bodies.
#[inline(always)]
fn two_pi() -> f64 {
    2.0 * std::f64::consts::PI
}

/// The softmin window-edge test `boundary_best − best < 37 τ²` of
/// [`softmin_images_window`], hoisted out of the generic scope.
#[inline(always)]
fn window_is_tight(boundary_best: f64, best: f64, tau_sq: f64) -> bool {
    boundary_best - best < SOFTMIN_EDGE_FACTOR * tau_sq
}

/// `37 τ²`, the softmin weight horizon quoted in the refusal message —
/// hoisted for the same reason.
#[inline(always)]
fn edge_gap(tau_sq: f64) -> f64 {
    SOFTMIN_EDGE_FACTOR * tau_sq
}

/// Window-edge criterion for [`Lattice::softmin_images`]: an EXCLUDED image
/// must satisfy `d^2 - d^2_min >= 37 tau^2` so its softmin weight
/// `exp(-37) < 1e-16` is below f64 resolution — otherwise the smoothed
/// kernel would jump when a wrap event shifts the candidate window.
const SOFTMIN_EDGE_FACTOR: f64 = 37.0;

/// One retained image of [`Lattice::softmin_images`]: the image displacement,
/// its length, and its normalized softmin weight, over a generic [`Scalar`].
///
/// the periodic and strain Jet seeds: the `f64` alias [`SoftminImage`] is what every production
/// consumer uses; a Jet instantiation carries the strain / Cartesian
/// derivatives of the same three numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftminImageT<T> {
    pub displacement: [T; 3],
    pub distance: T,
    pub weight: T,
}

/// The `f64` softmin image of [`Lattice::softmin_images`] (see
/// [`SoftminImageT`]).
pub type SoftminImage = SoftminImageT<f64>;

/// One lattice image with a [`Scalar`]-valued translation: the integer triple
/// `n` and `T = n·A`, which is Jet-valued under a strain seed
/// (design §1.4(f)). The `f64` instantiation carries exactly the data of
/// [`crate::periodic::LatticeImage`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageT<T> {
    pub n: [i32; 3],
    pub translation: [T; 3],
}

impl<T> ImageT<T> {
    /// The home cell `T = 0`.
    #[inline]
    pub fn is_home(&self) -> bool {
        self.n == [0, 0, 0]
    }
}

impl ImageT<f64> {
    /// Lift a `f64` enumerator image (`neighbors::lattice_translations_within`).
    #[inline]
    pub fn from_lattice_image(image: &super::neighbors::LatticeImage) -> Self {
        Self {
            n: image.n,
            translation: image.translation,
        }
    }
}

/// A periodic cell: lattice vectors (rows, Bohr), the derived reciprocal rows
/// (including the 2π), the cell volume, and the per-axis [`Periodicity`].
///
/// Two lattices with the same rows but different masks are DIFFERENT cells
/// (`PartialEq` includes the mask): a slab is not the bulk it is padded into.
#[derive(Clone, Debug, PartialEq)]
pub struct Lattice {
    vectors: [[f64; 3]; 3],
    reciprocal: [[f64; 3]; 3],
    volume: f64,
    periodicity: Periodicity,
}

impl Lattice {
    /// Build the 3D BULK cell from row lattice vectors in Bohr. Rejects
    /// numerically coplanar and left-handed cells using a dimensionless
    /// signed volume. The volume and reciprocal rows must be representable.
    pub fn new(vectors: [[f64; 3]; 3]) -> Result<Self> {
        Self::with_periodicity(vectors, Periodicity::BULK)
    }

    /// Build a cell with an explicit per-axis mask: a slab (two periodic
    /// rows) or a chain (one). The non-periodic rows must still make `A`
    /// non-singular and right-handed — they define the vacuum-padded cell the
    /// 3D Ewald sum runs over — and the same geometric checks as
    /// [`Self::new`] apply. `Periodicity::BULK` reproduces [`Self::new`]
    /// exactly.
    pub fn with_periodicity(vectors: [[f64; 3]; 3], periodicity: Periodicity) -> Result<Self> {
        for row in &vectors {
            for value in row {
                if !value.is_finite() {
                    return Err(GxtbError::InvalidInput(
                        "lattice vectors must be finite".to_string(),
                    ));
                }
            }
        }
        let scales = vectors.map(|row| row.into_iter().map(f64::abs).fold(0.0, f64::max));
        if scales.contains(&0.0) {
            return Err(GxtbError::InvalidInput(
                "lattice vectors must have nonzero length".to_string(),
            ));
        }
        // Scale each row independently so anisotropic cells and their duals
        // use the same angular test. Row max scaling also avoids squaring
        // quantities in the physical units during the shape check.
        let scaled_rows = std::array::from_fn(|i| vectors[i].map(|value| value / scales[i]));
        let scaled_volume = det(&scaled_rows);
        let relative_volume = scaled_volume / scaled_rows.into_iter().map(norm3).product::<f64>();
        if relative_volume <= MIN_RELATIVE_CELL_VOLUME {
            return Err(GxtbError::InvalidInput(format!(
                "lattice must be right-handed with linearly independent rows; relative signed volume = {relative_volume:.6e}"
            )));
        }

        // Keep the established operation order at ordinary physical scales.
        // Outside this range, cofactors and the cubic determinant may overflow
        // or underflow even when the final volume and reciprocal fit in f64.
        let (volume, reciprocal_rows) = if scales.iter().all(|s| (1.0e-90..=1.0e90).contains(s)) {
            let volume = det(&vectors);
            (volume, reciprocal(&vectors, volume))
        } else {
            let mut ordered = scales;
            ordered.sort_by(f64::total_cmp);
            let mut lo = 0;
            let mut hi = ordered.len();
            let mut volume = scaled_volume;
            while lo < hi {
                // Alternate towards unit scale to keep intermediate products
                // representable when the row magnitudes compensate.
                if volume >= 1.0 {
                    volume *= ordered[lo];
                    lo += 1;
                } else {
                    hi -= 1;
                    volume *= ordered[hi];
                }
            }
            let dual = reciprocal(&scaled_rows, scaled_volume);
            let reciprocal_rows = std::array::from_fn(|i| dual[i].map(|value| value / scales[i]));
            (volume, reciprocal_rows)
        };
        if !volume.is_finite() || volume <= 0.0 {
            return Err(GxtbError::InvalidInput(
                "lattice volume is outside the positive f64 range".to_string(),
            ));
        }
        if reciprocal_rows
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
        {
            return Err(GxtbError::InvalidInput(
                "reciprocal lattice vectors are outside the finite f64 range".to_string(),
            ));
        }
        Ok(Self {
            vectors,
            reciprocal: reciprocal_rows,
            volume,
            periodicity,
        })
    }

    /// The per-axis periodicity mask.
    pub fn periodicity(&self) -> Periodicity {
        self.periodicity
    }

    /// `T T T`: every lattice vector is a repeat direction.
    pub fn is_bulk(&self) -> bool {
        self.periodicity.is_bulk()
    }

    /// The lattice vector that spans the vacuum of a slab; `None` for the bulk
    /// and for a chain.
    pub(crate) fn slab_axis(&self) -> Option<usize> {
        (self.periodicity.dimension() == 2).then(|| self.periodicity.vacuum_axes()[0])
    }

    /// The same rows with the 3D bulk mask. The Ewald evaluators enumerate
    /// their real-space images on THIS lattice, because the reciprocal sum is
    /// over the full 3D lattice and the two halves of an Ewald split must
    /// describe the same set of images (THEORY.md §13.2).
    pub fn as_bulk(&self) -> Lattice {
        Lattice {
            vectors: self.vectors,
            reciprocal: self.reciprocal,
            volume: self.volume,
            periodicity: Periodicity::BULK,
        }
    }

    /// Row lattice vectors (Bohr).
    pub fn vectors(&self) -> &[[f64; 3]; 3] {
        &self.vectors
    }

    /// Reciprocal rows `b_i` with `a_i · b_j = 2π δ_ij` (Bohr⁻¹).
    pub fn reciprocal(&self) -> &[[f64; 3]; 3] {
        &self.reciprocal
    }

    /// Cell volume `det A` (bohr³).
    pub fn volume(&self) -> f64 {
        self.volume
    }

    /// `r = fᵀA` (the `T = f64` instantiation of
    /// [`cartesian_from_fractional_rows`]).
    pub fn cartesian_from_fractional(&self, fractional: [f64; 3]) -> [f64; 3] {
        cartesian_from_fractional_rows(&self.vectors, fractional)
    }

    /// `f_i = r · b_i / 2π` (the `T = f64` instantiation of
    /// [`fractional_from_cartesian_rows`]).
    pub fn fractional_from_cartesian(&self, cartesian: [f64; 3]) -> [f64; 3] {
        fractional_from_cartesian_rows(&self.reciprocal, cartesian)
    }

    /// Cartesian lattice translation `T = Σ_i n_i a_i` (the `T = f64`
    /// instantiation of [`translation_rows`]).
    pub fn translation(&self, n: [i32; 3]) -> [f64; 3] {
        translation_rows(&self.vectors, n)
    }

    /// Perpendicular widths `h_i = V / |a_j × a_k|` — the distance between
    /// the two opposite cell faces NOT containing `a_i`. These bound the
    /// lattice-translation ranges a real-space cutoff needs (`neighbors`).
    pub fn perpendicular_widths(&self) -> [f64; 3] {
        let [a1, a2, a3] = self.vectors;
        let faces = [cross(a2, a3), cross(a3, a1), cross(a1, a2)];
        std::array::from_fn(|i| {
            let area_squared = dot(faces[i], faces[i]);
            if area_squared.is_normal() {
                self.volume / area_squared.sqrt()
            } else {
                let row = self.reciprocal[i];
                let scale = row.into_iter().map(f64::abs).fold(0.0, f64::max);
                (two_pi() / norm3(row.map(|value| value / scale))) / scale
            }
        })
    }

    /// The strained lattice `A' = A(1+ε)ᵀ` (row-vector form of
    /// `r → (1+ε)r`; THEORY.md §10). The periodicity mask rides along: a
    /// strained slab is still a slab.
    pub fn apply_strain(&self, strain: &[[f64; 3]; 3]) -> Result<Self> {
        let mut vectors = [[0.0; 3]; 3];
        for (row, out) in self.vectors.iter().zip(vectors.iter_mut()) {
            for alpha in 0..3 {
                let mut value = row[alpha];
                for beta in 0..3 {
                    value += row[beta] * strain[alpha][beta];
                }
                out[alpha] = value;
            }
        }
        Self::with_periodicity(vectors, self.periodicity)
    }

    /// Wrap a Cartesian position into the home cell (fractional in `[0,1)`).
    pub fn wrap_to_cell(&self, cartesian: [f64; 3]) -> [f64; 3] {
        let f = self.fractional_from_cartesian(cartesian);
        self.cartesian_from_fractional([
            f[0] - f[0].floor(),
            f[1] - f[1].floor(),
            f[2] - f[2].floor(),
        ])
    }

    /// Shortest distance over all translations along periodic directions.
    pub fn minimum_image_distance(&self, displacement: [f64; 3]) -> f64 {
        norm3(self.minimum_image_displacement(displacement))
    }

    /// Shortest Cartesian displacement. At exact ties, select the
    /// lexicographically smallest Cartesian displacement.
    pub fn minimum_image_displacement(&self, displacement: [f64; 3]) -> [f64; 3] {
        closest_displacement(
            &self.vectors,
            &self.reciprocal,
            self.periodicity.axes(),
            displacement,
        )
    }

    /// Integer supercell shifts tied for the shortest physical separation.
    pub(crate) fn nearest_shifts(
        &self,
        displacement: [f64; 3],
        tolerance: impl FnOnce(f64) -> f64,
    ) -> Vec<[i64; 3]> {
        if displacement.iter().any(|component| !component.is_finite()) {
            return Vec::new();
        }
        let shortest = self.minimum_image_distance(displacement);
        let radius = shortest + tolerance(shortest);
        let mut shifts = Vec::new();
        visit_images(
            &self.vectors,
            &self.reciprocal,
            self.periodicity.axes(),
            displacement,
            radius,
            |shift, image| {
                if norm3(image) <= radius {
                    shifts.push(shift);
                }
            },
        );
        shifts
    }

    /// Softmin partition-of-unity over the image candidates of a pair
    /// displacement: `w_T ∝ exp(−(d_T² − d²_min)/τ²)`, normalized (Σw = 1).
    /// C^∞ in positions and strain — the v0.4.0 replacement for the sharp
    /// minimum image in the Γ-point exchange kernels (THEORY.md §7): at an
    /// exact k-fold distance tie the k images carry weight 1/k (reproducing
    /// the tie-averaged value and the symmetric subgradient force), while a
    /// tie-free pair retains one image with weight `1 − O(e^{−Δ(d²)/τ²})`.
    /// Requires a reduced (Niggli-like) cell for the 3×3×3 scan to bracket
    /// the true minimum; the window-edge weight criterion widens the scan to
    /// 5×5×5 for skewed/small cells and rejects cells where even that window
    /// cannot contain the weight horizon. Along a non-periodic axis the scan
    /// is the single `n = 0` candidate with no wrap (the pair is not imaged
    /// there), so a slab's exchange kernel sees only in-plane images.
    pub fn softmin_images(
        &self,
        displacement: [f64; 3],
        tau_sq: f64,
    ) -> crate::error::Result<Vec<SoftminImage>> {
        softmin_images_masked(
            &self.vectors,
            &self.reciprocal,
            self.periodicity,
            displacement,
            tau_sq,
        )
    }
}

/// Enumerate the lattice images in a bounding box containing the specified
/// sphere. If |d + nA| <= r, reciprocal duality and Cauchy-Schwarz give
/// |fractional(d)[i] + n[i]| <= r |b_i| / (2 pi) for each periodic axis.
/// The bound holds for unreduced and oblique bases as well as orthogonal ones.
fn visit_images(
    rows: &[[f64; 3]; 3],
    reciprocal: &[[f64; 3]; 3],
    periodic: [bool; 3],
    displacement: [f64; 3],
    radius: f64,
    mut visit: impl FnMut([i64; 3], [f64; 3]),
) {
    if !radius.is_finite() {
        return;
    }
    let fractional = fractional_from_cartesian_rows(reciprocal, displacement);
    let bounds: [(i64, i64); 3] = std::array::from_fn(|axis| {
        if !periodic[axis] {
            return (0, 0);
        }
        let center = -fractional[axis];
        let width = radius * norm3(reciprocal[axis]) / std::f64::consts::TAU;
        let roundoff = 16.0 * f64::EPSILON * (1.0 + center.abs() + width);
        (
            (center - width - roundoff).ceil() as i64,
            (center + width + roundoff).floor() as i64,
        )
    });
    for i in bounds[0].0..=bounds[0].1 {
        for j in bounds[1].0..=bounds[1].1 {
            for k in bounds[2].0..=bounds[2].1 {
                let shift = [i, j, k];
                let offset = cartesian_from_fractional_rows(rows, shift.map(|n| n as f64));
                visit(shift, std::array::from_fn(|a| displacement[a] + offset[a]));
            }
        }
    }
}

pub(crate) fn closest_displacement(
    rows: &[[f64; 3]; 3],
    reciprocal: &[[f64; 3]; 3],
    periodic: [bool; 3],
    displacement: [f64; 3],
) -> [f64; 3] {
    let fractional = fractional_from_cartesian_rows(reciprocal, displacement);
    let center = std::array::from_fn(|i| {
        if periodic[i] {
            -fractional[i].round()
        } else {
            0.0
        }
    });
    let offset = cartesian_from_fractional_rows(rows, center);
    let wrapped = std::array::from_fn(|i| displacement[i] + offset[i]);
    let mut nearest = if norm3(wrapped) < norm3(displacement) {
        wrapped
    } else {
        displacement
    };
    let mut shortest = dot(nearest, nearest);
    visit_images(
        rows,
        reciprocal,
        periodic,
        displacement,
        shortest.sqrt(),
        |_, image| {
            let d2 = dot(image, image);
            if d2 < shortest || (d2 == shortest && image < nearest) {
                shortest = d2;
                nearest = image;
            }
        },
    );
    nearest
}

// ---------------------------------------------------------------------------
// Generic cell algebra (design §1.3 (the periodic and strain Jet seeds))
// ---------------------------------------------------------------------------

/// `a · b`, the expression of [`crate::molecule::dot`] over a generic
/// [`Scalar`]; `dot::<f64>` is that function bit for bit.
#[inline]
pub fn dot<T: Scalar>(a: [T; 3], b: [T; 3]) -> T
where
    f64: LhsOps<T>,
{
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `a × b`.
#[inline]
pub fn cross<T: Scalar>(a: [T; 3], b: [T; 3]) -> [T; 3]
where
    f64: LhsOps<T>,
{
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `factor · v`.
#[inline]
pub fn scaled<T: Scalar>(v: [T; 3], factor: T) -> [T; 3]
where
    f64: LhsOps<T>,
{
    [v[0] * factor, v[1] * factor, v[2] * factor]
}

/// `|v| = √(v·v)`, the expression of [`crate::molecule::norm`].
#[inline]
pub fn norm3<T: Scalar>(v: [T; 3]) -> T
where
    f64: LhsOps<T>,
{
    dot(v, v).sqrt()
}

/// `det A = a₁ · (a₂ × a₃)` — the CELL VOLUME, in the exact operation order of
/// [`Lattice::new`]. Under a strain seed `A(ε) = A⁰(1+ε)ᵀ` this is
/// `V(ε) = V⁰ det(1+ε)` (design §1.4(e)) with all its strain derivatives.
#[inline]
pub fn det<T: Scalar>(vectors: &[[T; 3]; 3]) -> T
where
    f64: LhsOps<T>,
{
    let [a1, a2, a3] = *vectors;
    dot(a1, cross(a2, a3))
}

/// The reciprocal rows `b_i` with `a_i · b_j = 2π δ_ij`, given the cell volume
/// (`det A`, [`det`]). Under a strain seed this is `b_i(ε) = (1+ε)^{−T} b_i⁰`
/// (design §1.4(e)).
#[inline]
pub fn reciprocal<T: Scalar>(vectors: &[[T; 3]; 3], volume: T) -> [[T; 3]; 3]
where
    f64: LhsOps<T>,
{
    let [a1, a2, a3] = *vectors;
    let two_pi = two_pi();
    let scale = two_pi / volume;
    [
        scaled(cross(a2, a3), scale),
        scaled(cross(a3, a1), scale),
        scaled(cross(a1, a2), scale),
    ]
}

/// `r = fᵀA` over generic rows (the body of [`Lattice::cartesian_from_fractional`]).
#[inline]
pub fn cartesian_from_fractional_rows<T: Scalar>(
    vectors: &[[T; 3]; 3],
    fractional: [T; 3],
) -> [T; 3]
where
    f64: LhsOps<T>,
{
    let mut r = [T::from_f64(0.0); 3];
    for (f, row) in fractional.iter().zip(vectors.iter()) {
        for axis in 0..3 {
            r[axis] += *f * row[axis];
        }
    }
    r
}

/// `f_i = r · b_i / 2π` over generic reciprocal rows (the body of
/// [`Lattice::fractional_from_cartesian`]).
#[inline]
pub fn fractional_from_cartesian_rows<T: Scalar>(
    reciprocal: &[[T; 3]; 3],
    cartesian: [T; 3],
) -> [T; 3]
where
    f64: LhsOps<T>,
{
    let two_pi = two_pi();
    [
        dot(cartesian, reciprocal[0]) / two_pi,
        dot(cartesian, reciprocal[1]) / two_pi,
        dot(cartesian, reciprocal[2]) / two_pi,
    ]
}

/// The image translation `T = Σ_i n_i a_i = n·A` over generic rows — Jet-valued
/// under a strain seed, constant under a Cartesian one (design §1.4(f)); the body
/// of [`Lattice::translation`].
#[inline]
pub fn translation_rows<T: Scalar>(vectors: &[[T; 3]; 3], n: [i32; 3]) -> [T; 3]
where
    f64: LhsOps<T>,
{
    cartesian_from_fractional_rows(
        vectors,
        [
            T::from_f64(n[0] as f64),
            T::from_f64(n[1] as f64),
            T::from_f64(n[2] as f64),
        ],
    )
}

/// NORMALIZED softmin weights `w_T = exp(−(d_T² − best)/τ²) / Σ_S exp(…)` over
/// a FIXED candidate set, in candidate order (design §1.3 (the periodic and strain Jet seeds), §1.4(f)).
///
/// `best` is an `f64` CONSTANT on purpose (design §1.2): it cancels IDENTICALLY
/// in the normalization — `exp(−(d²−best)/τ²)/Σ_S exp(−(d_S²−best)/τ²)` is
/// `exp(−d²/τ²)/Σ_S exp(−d_S²/τ²)` for ANY shift — so a Jet-valued `best`
/// would carry derivative coefficients that provably cancel between numerator
/// and denominator while costing every one of them a rounding error. Its only
/// job is to keep the exponent's argument at most `0`, i.e. to guard the
/// `exp` against overflow. Gated by
/// `gate8_softmin_best_shift_cancels_in_the_normalization`.
pub fn softmin_weights<T: Scalar>(squared_distances: &[T], best: f64, tau_sq: f64) -> Vec<T>
where
    f64: LhsOps<T>,
{
    let mut weights = Vec::with_capacity(squared_distances.len());
    let mut total = T::from_f64(0.0);
    for &d2 in squared_distances {
        let weight = (-(d2 - best) / tau_sq).exp();
        weights.push(weight);
        total += weight;
    }
    // `x /= y` is `x = x / y` for `f64`, for `Jet` (`DivAssign` forwards to the
    // same `convolve_from(&rhs.recip(), 0)` as `Div`) and for the nested dual,
    // so this is the pre-the periodic and strain Jet seeds `weight / total` unchanged.
    for weight in weights.iter_mut() {
        *weight /= total;
    }
    weights
}

/// Softmin partition-of-unity over the image candidates of a pair
/// displacement, over generic rows, for the 3D BULK mask — see
/// [`Lattice::softmin_images`] for the convention and the cell requirements
/// and [`softmin_images_masked`] for slabs and chains. Kept with this
/// signature because it is the body the periodic and strain Jet seeds `to_bits` gate compares against
/// `mod legacy`.
pub fn softmin_images<T: Scalar>(
    vectors: &[[T; 3]; 3],
    reciprocal: &[[T; 3]; 3],
    displacement: [T; 3],
    tau_sq: f64,
) -> crate::error::Result<Vec<SoftminImageT<T>>>
where
    f64: LhsOps<T>,
{
    softmin_images_masked(vectors, reciprocal, Periodicity::BULK, displacement, tau_sq)
}

/// [`softmin_images`] honouring a per-axis [`Periodicity`]: a non-periodic
/// axis is neither wrapped nor imaged (its only candidate is `n = 0`, and it
/// never counts as a window boundary). For `Periodicity::BULK` the operation
/// sequence is that of the pre-mask body, bit for bit.
pub fn softmin_images_masked<T: Scalar>(
    vectors: &[[T; 3]; 3],
    reciprocal: &[[T; 3]; 3],
    periodicity: Periodicity,
    displacement: [T; 3],
    tau_sq: f64,
) -> crate::error::Result<Vec<SoftminImageT<T>>>
where
    f64: LhsOps<T>,
{
    // 3×3×3 first (rigorous minimum for reduced cells), widening to 5×5×5
    // when the window edge fails the weight criterion below (strongly
    // skewed or small cells).
    for half_width in [1_i64, 2] {
        if let Some(images) = softmin_images_window_masked(
            vectors,
            reciprocal,
            periodicity,
            displacement,
            tau_sq,
            half_width,
        ) {
            return Ok(images);
        }
    }
    Err(crate::error::GxtbError::InvalidInput(format!(
        "softmin exchange images: the cell is too small (or too skewed) for the \
         smooth minimum-image convention — an image on the 5x5x5 window edge \
         would carry weight >= 1e-16 (excluded d^2 gap < {:.1} bohr^2 at \
         tau^2 = {tau_sq}), so the smoothed kernel would jump at wrap events. \
         Use a supercell.",
        edge_gap(tau_sq)
    )))
}

/// Candidate scan over `[-w, w]^3` for the 3D BULK mask (the periodic and strain Jet seeds gate body;
/// see [`softmin_images_window_masked`]). Returns `None` when an image on the
/// window BOUNDARY layer sits within the softmin weight horizon of the
/// minimum (`d^2 - d^2_min < 37 tau^2` ⇔ weight >= ~1e-16): images just
/// OUTSIDE the window would then matter too, so the caller must widen.
///
/// # Value-level decisions (design §1.2 items 3–5)
/// Three things are decided on the BASE-POINT value and then held fixed, the
/// same "fixed image set" convention the Ewald kernels use (design §1.4(e)):
/// the integer wrap `round(f)`, the minimum `best = min d²`, and which
/// candidates survive the `1e-16` weight filter. All three are
/// piecewise-constant integer/selection decisions, so the returned Jet is the
/// exact derivative of the smooth branch the base point sits in; gate fixtures
/// keep a margin from the half-integer wrap edge and from an exact weight tie
/// at the filter threshold.
pub fn softmin_images_window<T: Scalar>(
    vectors: &[[T; 3]; 3],
    reciprocal: &[[T; 3]; 3],
    displacement: [T; 3],
    tau_sq: f64,
    half_width: i64,
) -> Option<Vec<SoftminImageT<T>>>
where
    f64: LhsOps<T>,
{
    softmin_images_window_masked(
        vectors,
        reciprocal,
        Periodicity::BULK,
        displacement,
        tau_sq,
        half_width,
    )
}

/// [`softmin_images_window`] honouring a per-axis [`Periodicity`]. Along a
/// non-periodic axis the fractional coordinate is NOT wrapped (`round` is
/// skipped — the two atoms are where they are), the scan is `n = 0` only, and
/// the axis never marks a candidate as "on the window boundary" (there is no
/// outside to widen into). The retained set of a slab therefore consists of
/// in-plane images only, and a pair separated along the vacuum axis by more
/// than the cell keeps its true distance instead of being folded back.
pub fn softmin_images_window_masked<T: Scalar>(
    vectors: &[[T; 3]; 3],
    reciprocal: &[[T; 3]; 3],
    periodicity: Periodicity,
    displacement: [T; 3],
    tau_sq: f64,
    half_width: i64,
) -> Option<Vec<SoftminImageT<T>>>
where
    f64: LhsOps<T>,
{
    let axes = periodicity.axes();
    let f = fractional_from_cartesian_rows(reciprocal, displacement);
    let wrap = |axis: usize| -> T {
        if axes[axis] {
            f[axis] - f[axis].value().round()
        } else {
            f[axis]
        }
    };
    let wrapped = [wrap(0), wrap(1), wrap(2)];
    let range = |axis: usize| -> std::ops::RangeInclusive<i64> {
        if axes[axis] {
            -half_width..=half_width
        } else {
            0..=0
        }
    };
    let mut candidates: Vec<([T; 3], T, bool)> = Vec::new();
    let mut best = f64::INFINITY;
    let mut boundary_best = f64::INFINITY;
    for n1 in range(0) {
        for n2 in range(1) {
            for n3 in range(2) {
                let r = cartesian_from_fractional_rows(
                    vectors,
                    [
                        wrapped[0] + n1 as f64,
                        wrapped[1] + n2 as f64,
                        wrapped[2] + n3 as f64,
                    ],
                );
                let d2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                let on_boundary = (axes[0] && n1.abs() == half_width)
                    || (axes[1] && n2.abs() == half_width)
                    || (axes[2] && n3.abs() == half_width);
                if d2.value() < best {
                    best = d2.value();
                }
                if on_boundary && d2.value() < boundary_best {
                    boundary_best = d2.value();
                }
                candidates.push((r, d2, on_boundary));
            }
        }
    }
    if window_is_tight(boundary_best, best, tau_sq) {
        return None;
    }
    // Normalized softmin weights w_T ∝ exp(−(d_T² − d²_min)/τ²); the
    // d²_min shift cancels in the normalization (it only guards the exp).
    let squared: Vec<T> = candidates.iter().map(|&(_, d2, _)| d2).collect();
    let weights = softmin_weights(&squared, best, tau_sq);
    let mut images = Vec::new();
    for ((r, d2, _), normalized) in candidates.into_iter().zip(weights) {
        // Sub-1e-16 weights contribute below f64 resolution of the kernel
        // value — dropped to keep the retained set tiny (usually 1).
        if normalized.value() >= 1.0e-16 {
            images.push(SoftminImageT {
                displacement: r,
                distance: d2.sqrt(),
                weight: normalized,
            });
        }
    }
    Some(images)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cubic(a: f64) -> Lattice {
        Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic")
    }

    /// fcc primitive cell with conventional lattice parameter `a`.
    fn fcc(a: f64) -> Lattice {
        let h = 0.5 * a;
        Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc")
    }

    #[test]
    fn volume_and_reciprocal_duality() {
        let a = 10.26; // Si conventional, bohr
        for lattice in [cubic(a), fcc(a)] {
            let two_pi = 2.0 * std::f64::consts::PI;
            for i in 0..3 {
                for j in 0..3 {
                    let product = dot(lattice.vectors()[i], lattice.reciprocal()[j]);
                    let expected = if i == j { two_pi } else { 0.0 };
                    assert!(
                        (product - expected).abs() < 1.0e-10,
                        "a_{i}.b_{j} = {product}"
                    );
                }
            }
        }
        assert!((cubic(a).volume() - a.powi(3)).abs() < 1.0e-8);
        assert!((fcc(a).volume() - a.powi(3) / 4.0).abs() < 1.0e-8);
    }

    #[test]
    fn fractional_roundtrip() {
        let lattice = fcc(10.26);
        let f = [0.25, -0.4, 1.7];
        let r = lattice.cartesian_from_fractional(f);
        let back = lattice.fractional_from_cartesian(r);
        for axis in 0..3 {
            assert!((back[axis] - f[axis]).abs() < 1.0e-12);
        }
    }

    #[test]
    fn perpendicular_widths_cubic() {
        let widths = cubic(8.0).perpendicular_widths();
        for w in widths {
            assert!((w - 8.0).abs() < 1.0e-12);
        }
    }

    #[test]
    fn scaled_cells_preserve_duality_and_reject_coplanar_rows() {
        let rows = [[2.0, 0.0, 0.0], [0.5, 3.0, 0.0], [-0.25, 0.75, 4.0]];
        let angles: [[f64; 3]; 3] = [
            [0.5, -1.0 / 12.0, 3.0 / 64.0],
            [0.0, 1.0 / 3.0, -1.0 / 16.0],
            [0.0, 0.0, 0.25],
        ];
        let fraction = [0.23, -0.41, 0.37];
        let mask = Periodicity::new([true, false, true]).unwrap();
        for scale in [1.0e-102_f64, 1.0e-4, 1.0, 512.0, 1.0e102] {
            let input = rows.map(|row| row.map(|value| value * scale));
            let lattice = Lattice::with_periodicity(input, mask).unwrap();
            let volume = 24.0 * scale.powi(3);
            assert!((lattice.volume() / volume - 1.0).abs() < 1.0e-14);
            assert_eq!(lattice.periodicity(), mask);

            let back =
                lattice.fractional_from_cartesian(lattice.cartesian_from_fractional(fraction));
            let widths = lattice.perpendicular_widths();
            for (axis, expected) in angles.into_iter().enumerate() {
                assert!((back[axis] - fraction[axis]).abs() < 1.0e-14);
                let norm = expected[0].hypot(expected[1]).hypot(expected[2]);
                assert!((widths[axis] * norm / scale - 1.0).abs() < 1.0e-14);
                for (component, expected) in expected.into_iter().enumerate() {
                    let actual = lattice.reciprocal()[axis][component] * scale / two_pi();
                    assert!((actual - expected).abs() < 1.0e-14, "{axis}:{component}");
                }
            }
            let dual = Lattice::new(*lattice.reciprocal()).unwrap();
            for (actual, expected) in dual
                .reciprocal()
                .iter()
                .flatten()
                .zip(input.iter().flatten())
            {
                assert!(((actual - expected) / scale).abs() < 1.0e-14);
            }
            let mut coplanar = input;
            coplanar[2] = [scale, 0.0, 1.0e-16 * scale];
            assert!(Lattice::new(coplanar).is_err());
        }

        for lengths in [[1.0e-180, 1.0e200, 1.0e170], [1.0e200, 1.0e-180, 1.0e-180]] {
            let rows = std::array::from_fn(|i| {
                std::array::from_fn(|j| if i == j { lengths[i] } else { 0.0 })
            });
            let lattice = Lattice::new(rows).unwrap();
            for (i, length) in lengths.into_iter().enumerate() {
                assert!((lattice.perpendicular_widths()[i] / length - 1.0).abs() < 1.0e-14);
                assert!((lattice.reciprocal()[i][i] * length / two_pi() - 1.0).abs() < 1.0e-14);
            }
        }
        for unrepresentable in [1.0e-150, 1.0e150] {
            let rows = std::array::from_fn(|i| {
                std::array::from_fn(|j| if i == j { unrepresentable } else { 0.0 })
            });
            let error = Lattice::new(rows).unwrap_err().to_string();
            assert!(error.contains("outside the positive f64 range"), "{error}");
        }
    }

    #[test]
    fn strain_scales_volume() {
        let lattice = cubic(8.0);
        let eps = 1.0e-3;
        let strain = [[eps, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let strained = lattice.apply_strain(&strain).expect("strained");
        // dV/V = tr(eps) to first order.
        let ratio = strained.volume() / lattice.volume();
        assert!((ratio - (1.0 + eps)).abs() < 1.0e-9);
    }

    #[test]
    fn rejects_singular_and_left_handed() {
        assert!(Lattice::new([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).is_err());
        assert!(Lattice::new([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).is_err());
    }

    #[test]
    fn wrap_to_cell_stays_in_cell() {
        let lattice = fcc(10.26);
        let wrapped = lattice.wrap_to_cell([37.0, -12.3, 4.2]);
        let f = lattice.fractional_from_cartesian(wrapped);
        for axis in 0..3 {
            assert!((0.0..1.0).contains(&f[axis]), "f[{axis}] = {}", f[axis]);
        }
    }
}

/// the periodic and strain Jet seeds bit-identity references (design §1.2 / §1.6(b)): the pre-the periodic and strain Jet seeds `f64`
/// bodies of every function genericized in this file, retained here
/// **verbatim** — the only edit is that a method's `self.vectors` /
/// `self.reciprocal` became a parameter, which changes no floating-point
/// operation.
///
/// Nothing here is production code. The `to_bits` gate that compares these
/// against the generic bodies instantiated at `T = f64` lives in
/// [`crate::jet`]`::periodic_slice`. Delete in retiring the legacy dual numbers.
#[cfg(test)]
pub(crate) mod legacy {
    use crate::molecule::dot;

    pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    pub(crate) fn scaled(v: [f64; 3], factor: f64) -> [f64; 3] {
        [v[0] * factor, v[1] * factor, v[2] * factor]
    }

    pub(crate) fn norm3(v: [f64; 3]) -> f64 {
        dot(v, v).sqrt()
    }

    /// The volume + reciprocal construction of the pre-the periodic and strain Jet seeds `Lattice::new`.
    pub(crate) fn volume_and_reciprocal(vectors: [[f64; 3]; 3]) -> (f64, [[f64; 3]; 3]) {
        let [a1, a2, a3] = vectors;
        let volume = dot(a1, cross(a2, a3));
        let two_pi = 2.0 * std::f64::consts::PI;
        let scale = two_pi / volume;
        let reciprocal = [
            scaled(cross(a2, a3), scale),
            scaled(cross(a3, a1), scale),
            scaled(cross(a1, a2), scale),
        ];
        (volume, reciprocal)
    }

    pub(crate) fn cartesian_from_fractional(
        vectors: &[[f64; 3]; 3],
        fractional: [f64; 3],
    ) -> [f64; 3] {
        let mut r = [0.0; 3];
        for (f, row) in fractional.iter().zip(vectors.iter()) {
            for axis in 0..3 {
                r[axis] += f * row[axis];
            }
        }
        r
    }

    pub(crate) fn fractional_from_cartesian(
        reciprocal: &[[f64; 3]; 3],
        cartesian: [f64; 3],
    ) -> [f64; 3] {
        let two_pi = 2.0 * std::f64::consts::PI;
        [
            dot(cartesian, reciprocal[0]) / two_pi,
            dot(cartesian, reciprocal[1]) / two_pi,
            dot(cartesian, reciprocal[2]) / two_pi,
        ]
    }

    pub(crate) fn translation(vectors: &[[f64; 3]; 3], n: [i32; 3]) -> [f64; 3] {
        cartesian_from_fractional(vectors, [n[0] as f64, n[1] as f64, n[2] as f64])
    }

    pub(crate) fn softmin_images_window(
        vectors: &[[f64; 3]; 3],
        reciprocal: &[[f64; 3]; 3],
        displacement: [f64; 3],
        tau_sq: f64,
        half_width: i64,
    ) -> Option<Vec<super::SoftminImage>> {
        let f = fractional_from_cartesian(reciprocal, displacement);
        let wrapped = [
            f[0] - f[0].round(),
            f[1] - f[1].round(),
            f[2] - f[2].round(),
        ];
        let mut candidates: Vec<([f64; 3], f64, bool)> = Vec::new();
        let mut best = f64::INFINITY;
        let mut boundary_best = f64::INFINITY;
        for n1 in -half_width..=half_width {
            for n2 in -half_width..=half_width {
                for n3 in -half_width..=half_width {
                    let r = cartesian_from_fractional(
                        vectors,
                        [
                            wrapped[0] + n1 as f64,
                            wrapped[1] + n2 as f64,
                            wrapped[2] + n3 as f64,
                        ],
                    );
                    let d2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                    let on_boundary =
                        n1.abs() == half_width || n2.abs() == half_width || n3.abs() == half_width;
                    if d2 < best {
                        best = d2;
                    }
                    if on_boundary && d2 < boundary_best {
                        boundary_best = d2;
                    }
                    candidates.push((r, d2, on_boundary));
                }
            }
        }
        if boundary_best - best < super::SOFTMIN_EDGE_FACTOR * tau_sq {
            return None;
        }
        // Normalized softmin weights w_T ∝ exp(−(d_T² − d²_min)/τ²); the
        // d²_min shift cancels in the normalization (it only guards the exp).
        let mut weights = Vec::with_capacity(candidates.len());
        let mut total = 0.0;
        for &(_, d2, _) in &candidates {
            let weight = (-(d2 - best) / tau_sq).exp();
            weights.push(weight);
            total += weight;
        }
        let mut images = Vec::new();
        for ((r, d2, _), weight) in candidates.into_iter().zip(weights) {
            let normalized = weight / total;
            // Sub-1e-16 weights contribute below f64 resolution of the kernel
            // value — dropped to keep the retained set tiny (usually 1).
            if normalized >= 1.0e-16 {
                images.push(super::SoftminImage {
                    displacement: r,
                    distance: d2.sqrt(),
                    weight: normalized,
                });
            }
        }
        Some(images)
    }
}
