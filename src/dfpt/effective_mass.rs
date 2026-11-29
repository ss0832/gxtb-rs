// This file is part of gxtb-rs.
//! Band group velocities and the EFFECTIVE MASS TENSOR (design §18.2 (band-derived quantities)).
//!
//! # What this module adds over [`super::dk_sternheimer`]
//!
//! [`KDerivative::band_energy_gradient`] and
//! [`KDerivative::band_energy_hessian`] already give `∂ε_n/∂k_α` and
//! `∂²ε_n/∂k_α∂k_β` in closed form, and both are gated. They are BAND-BY-BAND
//! objects, and the second one REFUSES inside a degenerate multiplet — by
//! construction, through [`KDerivative::eigenvector_rotation`]'s gauge floor,
//! because the individual eigenvectors of a degenerate block are not
//! differentiable and a floored denominator would return a plausible wrong
//! matrix.
//!
//! That refusal is correct and it is also the whole difficulty band-derived quantities
//! names: band edges sit at high-symmetry points, and high-symmetry points are
//! exactly where bands are degenerate. A crystal's heavy-hole / light-hole
//! masses are a property of a multiplet, not of a band index.
//!
//! # The construction
//!
//! Work in the MO basis at `k₀`, where the pencil `H(k)C = S(k)Cε` has
//! `Ã₀ = diag(ε)` and `B̃₀ = I`. Symmetrically orthogonalize at `k₀ + q`,
//! `K(q) = B̃(q)^{−1/2} Ã(q) B̃(q)^{−1/2}`, whose eigenvalues ARE the band
//! energies and which is an ordinary Hermitian matrix — so ordinary
//! Rayleigh–Schrödinger perturbation theory applies, degenerate or not.
//! Expanding `B̃^{−1/2} = I − ½X + (3/8)X² + …` with `X = B̃ − I`:
//!
//! ```text
//!   K^{(1)}_α = A¹_α − ½(B¹_α E + E B¹_α),          E = diag(ε)
//!
//!   κ^{αβ}    = A²_{αβ}
//!               − ½ sym(B¹_α A¹_β + A¹_β B¹_α)·2
//!               − ½ (B²_{αβ} E + E B²_{αβ})
//!               + (3/8) sym(B¹_α B¹_β E + E B¹_α B¹_β)·2
//!               + ¼ sym(B¹_α E B¹_β)·2
//! ```
//!
//! (`sym` is the average over `α ↔ β`; `A¹`, `B¹`, `A²`, `B²` are the MO
//! projections of the `k` derivatives of `H(k)` and `S(k)`.) The diagonal of
//! `K^{(1)}_α` is `A¹_{nn} − ε_n B¹_{nn}`, i.e. the group velocity, which is
//! the first check that the expansion is the right one.
//!
//! For a multiplet `D` at energy `ε_D`, second-order degenerate perturbation
//! theory gives the `|D| × |D|` Hermitian MASS MATRICES
//!
//! ```text
//!   M^{αβ}_{mn} = κ^{αβ}_{mn}
//!               + Σ_{p ∉ D} [K¹_α]_{mp}[K¹_β]_{pn} + [K¹_β]_{mp}[K¹_α]_{pn}
//!                           ─────────────────────────────────────────────
//!                                            ε_D − ε_p
//! ```
//!
//! and `|D| = 1` is the same formula, where it reduces EXACTLY to
//! [`KDerivative::band_energy_hessian`] — verified algebraically before it was
//! written, and gated as a containment against that object. One code path
//! covers both cases; there is no separate non-degenerate branch to drift.
//!
//! # What a degenerate multiplet can and cannot be asked for
//!
//! Two things are reported honestly rather than papered over.
//!
//! 1. **First-order splitting.** If `K^{(1)}_α` restricted to `D` is not a
//!    multiple of the identity, its linear eigenbranches must be resolved
//!    before assigning branch curvatures along that direction. The deviation
//!    from a common slope is measured per axis
//!    ([`BandMultiplet::linear_splitting`]) and the axial masses along an axis
//!    that splits are withheld, with the number in the message.
//! 2. **The `M^{αβ}` do not generally commute.** When they do not, there is no
//!    basis inside `D` that diagonalizes the mass tensor along every
//!    direction at once, so "the mass tensor of band `n`" does not exist as a
//!    3×3 object. This module therefore reports, for a multiplet, the `|D|`
//!    eigenvalues of `M^{αα}` along EACH Cartesian axis — "diagonalized within
//!    the multiplet, and said so" — together with the MEASURED commutator
//!    defect, so a reader can see when the three axes happen to share a basis
//!    and when they do not.
//!
//! # Units
//!
//! Everything is atomic units, where `ħ = m_e = 1`: `∂ε/∂k` is a velocity in
//! bohr·Eh/ħ and the curvature `∂²ε/∂k_α∂k_β` is an INVERSE mass, so the
//! effective mass in electron masses is `1/curvature`. A band with the
//! free-electron dispersion `ε = k²/2` has curvature 1 and mass 1.

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;

use super::dk_sternheimer::{BlochImages, KDerivative, bloch_derivative, mo_project};

/// Bands closer than this (Eh) are one multiplet.
///
/// The same `1e-6` [`super::dk_sternheimer::EIGENVECTOR_GAUGE_FLOOR`] uses to
/// refuse a band-by-band eigenvector rotation, so the two modules draw the
/// degeneracy line in the same place: every multiplet this module groups is
/// exactly a block the band-by-band route declines.
pub const MASS_DEGENERACY_TOLERANCE: f64 = 1.0e-6;

/// Below this (Eh·bohr) a multiplet does not split at first order along an
/// axis and its second-order mass along that axis is well defined.
pub const LINEAR_SPLITTING_FLOOR: f64 = 1.0e-8;

/// One band, or one degenerate multiplet, with its velocity and mass.
#[derive(Clone, Debug)]
pub struct BandMultiplet {
    /// The band indices this multiplet spans, `[first, last]` INCLUSIVE.
    pub bands: (usize, usize),
    /// `|D|`.
    pub degeneracy: usize,
    /// The mean band energy of the multiplet (Eh) — the `ε_D` the
    /// second-order denominators use.
    pub energy: f64,
    /// `max − min` over the multiplet (Eh). Reported so the grouping is
    /// auditable: a "degenerate" multiplet with a spread near the tolerance
    /// is a different object from one that is degenerate by symmetry.
    pub energy_spread: f64,
    /// `∂ε/∂k_α` per member (Eh·bohr). For `|D| > 1` this is the DIAGONAL of
    /// `K^{(1)}_α` in the incoming band order, which is only the group
    /// velocity when the multiplet does not split linearly — see
    /// [`Self::linear_splitting`].
    pub velocity: Vec<[f64; 3]>,
    /// Spectral radius of the traceless projected velocity per axis (Eh·bohr).
    /// Exactly zero for `|D| = 1` by construction.
    pub linear_splitting: [f64; 3],
    /// `∂²ε/∂k_α∂k_β` (inverse electron masses), for `|D| = 1` only.
    pub curvature: Option<[[f64; 3]; 3]>,
    /// Principal inverse masses (ascending) and their Cartesian axes, for
    /// `|D| = 1` only.
    pub principal: Option<([f64; 3], [[f64; 3]; 3])>,
    /// For each Cartesian axis, the `|D|` eigenvalues of `M^{αα}` (ascending)
    /// — the mass tensor DIAGONALIZED WITHIN the multiplet. `None` on an axis
    /// whose first-order splitting is above [`LINEAR_SPLITTING_FLOOR`], where
    /// the linear eigenbranches must be resolved before computing branch masses.
    pub axial_curvature: [Option<Vec<f64>>; 3],
    /// Largest Frobenius norm of any commutator of two axial curvature operators
    /// (inverse electron masses squared). Its vanishing characterizes a common
    /// eigenbasis for these three operators, irrespective of the basis in the multiplet.
    pub commutator_defect: f64,
    /// Everything withheld, and why.
    pub warnings: Vec<String>,
}

impl BandMultiplet {
    /// The effective masses (electron masses) along each Cartesian axis: the
    /// reciprocals of [`Self::axial_curvature`].
    ///
    /// A curvature that is exactly zero has no mass (an infinitely heavy
    /// band), and is returned as `f64::INFINITY` rather than as a division
    /// that silently produces one.
    #[must_use]
    pub fn axial_mass(&self, axis: usize) -> Option<Vec<f64>> {
        self.axial_curvature.get(axis)?.as_ref().map(|values| {
            values
                .iter()
                .map(|&c| if c == 0.0 { f64::INFINITY } else { 1.0 / c })
                .collect()
        })
    }
}

/// The band velocities and masses at one `k`.
#[derive(Clone, Debug)]
pub struct EffectiveMassReport {
    /// Fractional `k` (primitive reciprocal units).
    pub k_fractional: [f64; 3],
    /// Cartesian `k`.
    pub k_cartesian: [f64; 3],
    /// Multiplets in ascending energy, covering every band exactly once.
    pub multiplets: Vec<BandMultiplet>,
    /// The tolerance the grouping used (Eh).
    pub degeneracy_tolerance: f64,
    /// The largest imaginary part of any `∂ε/∂k` (identically zero for a
    /// Hermitian pencil; reported so it is asserted, not discarded).
    pub worst_gradient_imaginary: f64,
    /// Largest magnitude of an anti-Hermitian residual entry among all computed
    /// axial multiplet operators and all components of singleton curvatures.
    pub worst_hermiticity_defect: f64,
    /// Warnings gathered from every multiplet, prefixed with its band range.
    pub warnings: Vec<String>,
}

impl EffectiveMassReport {
    /// The multiplet containing `band`, if any.
    #[must_use]
    pub fn multiplet_of(&self, band: usize) -> Option<&BandMultiplet> {
        self.multiplets
            .iter()
            .find(|m| band >= m.bands.0 && band <= m.bands.1)
    }
}

/// `C = A · B` for band-sized complex matrices.
fn matmul(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
    let n = a.nrows();
    let inner = a.ncols();
    let m = b.ncols();
    let mut out = Mat::<c64>::zeros(n, m);
    for row in 0..n {
        for col in 0..m {
            let mut acc = c64::new(0.0, 0.0);
            for t in 0..inner {
                acc += a[(row, t)] * b[(t, col)];
            }
            out[(row, col)] = acc;
        }
    }
    out
}

/// `A · diag(d)`.
fn right_diagonal(a: &Mat<c64>, d: &[f64]) -> Mat<c64> {
    let n = a.nrows();
    let m = a.ncols();
    let mut out = Mat::<c64>::zeros(n, m);
    for row in 0..n {
        for col in 0..m {
            out[(row, col)] = a[(row, col)] * d[col];
        }
    }
    out
}

/// `diag(d) · A`.
fn left_diagonal(d: &[f64], a: &Mat<c64>) -> Mat<c64> {
    let n = a.nrows();
    let m = a.ncols();
    let mut out = Mat::<c64>::zeros(n, m);
    for row in 0..n {
        for col in 0..m {
            out[(row, col)] = a[(row, col)] * d[row];
        }
    }
    out
}

/// `into += scale · term`.
fn accumulate(into: &mut Mat<c64>, term: &Mat<c64>, scale: f64) {
    for row in 0..into.nrows() {
        for col in 0..into.ncols() {
            into[(row, col)] += term[(row, col)] * scale;
        }
    }
}

/// Both triangles contribute to the Hermitian operator passed to the eigensolver.
fn hermitian_part(block: &Mat<c64>) -> Mat<c64> {
    Mat::from_fn(block.nrows(), block.ncols(), |i, j| {
        (block[(i, j)] + block[(j, i)].conj()) * 0.5
    })
}

fn hermitian_spectrum(block: &Mat<c64>) -> Result<Vec<f64>> {
    if block.nrows() == 1 {
        return Ok(vec![block[(0, 0)].re]);
    }
    let eigen = block
        .self_adjoint_eigen(faer::Side::Lower)
        .map_err(|error| {
            GxtbError::InvalidInput(format!(
                "effective-mass Hermitian eigensolve failed: {error:?}"
            ))
        })?;
    Ok((0..block.nrows()).map(|i| eigen.S()[i].re).collect())
}

fn directional_splitting(velocity: &Mat<c64>) -> Result<f64> {
    let slopes = hermitian_spectrum(&hermitian_part(velocity))?;
    let mean = slopes.iter().sum::<f64>() / slopes.len() as f64;
    Ok(slopes
        .iter()
        .map(|slope| (slope - mean).abs())
        .fold(0.0, f64::max))
}

fn commutator_norm(left: &Mat<c64>, right: &Mat<c64>) -> f64 {
    let forward = matmul(left, right);
    let reverse = matmul(right, left);
    (forward - reverse).norm_l2()
}

/// Ascending eigenvalues (and, for 3×3, eigenvectors) of a real symmetric
/// matrix, through the production solver with an identity metric.
fn symmetric_eigen(values: &[Vec<f64>]) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = values.len();
    let mut m = Matrix::zeros(n, n);
    let mut identity = Matrix::zeros(n, n);
    for row in 0..n {
        identity[(row, row)] = 1.0;
        for col in 0..n {
            m[(row, col)] = values[row][col];
        }
    }
    let eigen = crate::scf::generalized_symmetric_eigen(&m, &identity)?;
    let vectors = (0..n)
        .map(|column| (0..n).map(|row| eigen.vectors[(row, column)]).collect())
        .collect();
    Ok((eigen.values, vectors))
}

/// The interband VELOCITY MATRIX `K^{(1)}_α` at one `k`, one per Cartesian
/// axis, in the band basis.
///
/// ```text
///   [K^{(1)}_α]_{mn} = A¹_{α,mn} − ½ B¹_{α,mn} (ε_m + ε_n)
/// ```
///
/// Its DIAGONAL is the group velocity `∂ε_n/∂k_α` — the same number
/// [`KDerivative::band_energy_gradient`] returns, which is the cheapest check
/// that this is the right object.
///
/// # Why the off-diagonal block is not optional
///
/// Inside a DEGENERATE multiplet the individual eigenvectors are an arbitrary
/// basis of the degenerate subspace, so the DIAGONAL of the velocity operator
/// there is BASIS-DEPENDENT and means nothing on its own. What is invariant
/// is the trace over the multiplet, `tr_D(K_α K_β)` — and that is what a
/// transport integral needs, because a δ-function in energy cannot tell the
/// members of a multiplet apart. `Σ_{n∈D} v_{nα} v_{nβ}` is a DIFFERENT
/// number, and on a cubic crystal it is not even isotropic. Away from a
/// degeneracy the two coincide exactly.
///
/// # Errors
/// Anything the MO projection raises.
pub fn band_velocity_matrices(derivative: &KDerivative) -> Result<[Mat<c64>; 3]> {
    let energies = &derivative.energies;
    let mut out = Vec::with_capacity(3);
    for axis in 0..3 {
        let a1 = &derivative.fock_first_mo[axis];
        let b1 = &derivative.overlap_first_mo[axis];
        for matrix in [a1, b1] {
            let mut scale = 0.0_f64;
            for i in 0..matrix.nrows() {
                for j in 0..matrix.ncols() {
                    let value = matrix[(i, j)];
                    if !value.re.is_finite() || !value.im.is_finite() {
                        return Err(GxtbError::InvalidInput(
                            "band velocity derivative must be finite".into(),
                        ));
                    }
                    scale = scale.max(value.re.abs()).max(value.im.abs());
                }
            }
            if super::dk_sternheimer::hermiticity_defect(matrix) > 64.0 * f64::EPSILON * scale {
                return Err(GxtbError::InvalidInput(
                    "band velocity input derivative is not Hermitian".into(),
                ));
            }
        }
        let mut k1 = Mat::zeros(energies.len(), energies.len());
        // Use the Hermitian matrix elements from one congruence and one
        // energy prefactor. Independently evaluating both triangles leaves
        // imaginary diagonal roundoff that can make tr(V^2) negative when
        // the physical group velocity vanishes at a symmetry point.
        for m in 0..energies.len() {
            for n in m..energies.len() {
                let value = a1[(m, n)] - b1[(m, n)] * (0.5 * (energies[m] + energies[n]));
                k1[(m, n)] = if m == n {
                    c64::new(value.re, 0.0)
                } else {
                    value
                };
                if m != n {
                    k1[(n, m)] = value.conj();
                }
            }
        }
        out.push(k1);
    }
    let length = out.len();
    <[Mat<c64>; 3]>::try_from(out).map_err(|_| GxtbError::DimensionMismatch {
        context: "band velocity matrices per Cartesian axis".to_string(),
        expected: "3".to_string(),
        actual: length.to_string(),
    })
}

/// Group ASCENDING band energies into multiplets by chaining on ADJACENT
/// gaps: `[first, last]` inclusive, covering every band exactly once.
///
/// Chaining on adjacent gaps rather than on the distance from the group's
/// first member is what makes a multiplet a connected component of the
/// "within `tolerance` of your neighbour" relation, so no band outside a
/// multiplet is ever closer than `tolerance` to its nearest member.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for a non-finite or non-positive tolerance.
pub fn band_multiplets(energies: &[f64], tolerance: f64) -> Result<Vec<(usize, usize)>> {
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "band multiplets: the degeneracy tolerance must be finite and positive, got \
             {tolerance}"
        )));
    }
    for (index, &energy) in energies.iter().enumerate() {
        if !energy.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "band multiplets: energy at band {index} must be finite"
            )));
        }
        if index > 0 && energy < energies[index - 1] {
            return Err(GxtbError::InvalidInput(format!(
                "band multiplets: band energies must be in ascending order, but band {index} descends"
            )));
        }
    }
    let mut groups = Vec::new();
    if energies.is_empty() {
        return Ok(groups);
    }
    let mut start = 0usize;
    for band in 1..energies.len() {
        if energies[band] - energies[band - 1] > tolerance {
            groups.push((start, band - 1));
            start = band;
        }
    }
    groups.push((start, energies.len() - 1));
    Ok(groups)
}

/// The band velocities and effective masses at one `k` of a converged BvK
/// state's minimum-image family.
///
/// `tolerance` is the energy window (Eh) that groups bands into multiplets;
/// pass [`MASS_DEGENERACY_TOLERANCE`] unless a fixture needs otherwise.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for a non-finite or non-positive tolerance, or
/// when a band outside a multiplet sits inside the tolerance of it (which
/// would mean the grouping did not close); anything the underlying `d/dk`
/// construction raises.
pub fn effective_mass_at(
    images: &BlochImages,
    k_fractional: [f64; 3],
    tolerance: f64,
) -> Result<EffectiveMassReport> {
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "effective mass: the degeneracy tolerance must be finite and positive, got \
             {tolerance}"
        )));
    }
    let derivative = KDerivative::at(images, k_fractional)?;
    let bands = derivative.bands();
    let energies = derivative.energies.clone();

    // `K^{(1)}_α` and the second-order coefficients `κ^{αβ}`.
    let first = band_velocity_matrices(&derivative)?;

    let mut second: Vec<Vec<Mat<c64>>> = (0..3).map(|_| Vec::with_capacity(3)).collect();
    for alpha in 0..3 {
        for beta in 0..3 {
            let a2 = mo_project(
                &derivative.coefficients,
                &images.fock_derivative(derivative.k_cartesian, &[alpha, beta])?,
            )?;
            let b2 = mo_project(
                &derivative.coefficients,
                &bloch_derivative(
                    &images.overlap,
                    &images.translations,
                    derivative.k_cartesian,
                    &[alpha, beta],
                )?,
            )?;
            let a1_alpha = &derivative.fock_first_mo[alpha];
            let a1_beta = &derivative.fock_first_mo[beta];
            let b1_alpha = &derivative.overlap_first_mo[alpha];
            let b1_beta = &derivative.overlap_first_mo[beta];

            let mut kappa = a2;
            // −½ (B¹_α A¹_β + A¹_β B¹_α + B¹_β A¹_α + A¹_α B¹_β)
            for (left, right) in [
                (b1_alpha, a1_beta),
                (a1_beta, b1_alpha),
                (b1_beta, a1_alpha),
                (a1_alpha, b1_beta),
            ] {
                accumulate(&mut kappa, &matmul(left, right), -0.5);
            }
            // −½ (B²_{αβ} E + E B²_{αβ})
            accumulate(&mut kappa, &right_diagonal(&b2, &energies), -0.5);
            accumulate(&mut kappa, &left_diagonal(&energies, &b2), -0.5);
            // +3/8 (B¹_α B¹_β E + E B¹_α B¹_β + B¹_β B¹_α E + E B¹_β B¹_α)
            for (left, right) in [(b1_alpha, b1_beta), (b1_beta, b1_alpha)] {
                let product = matmul(left, right);
                accumulate(&mut kappa, &right_diagonal(&product, &energies), 0.375);
                accumulate(&mut kappa, &left_diagonal(&energies, &product), 0.375);
            }
            // +¼ (B¹_α E B¹_β + B¹_β E B¹_α)
            for (left, right) in [(b1_alpha, b1_beta), (b1_beta, b1_alpha)] {
                let sandwich = matmul(&right_diagonal(left, &energies), right);
                accumulate(&mut kappa, &sandwich, 0.25);
            }
            second[alpha].push(kappa);
        }
    }

    // Group into multiplets. Ascending energies are guaranteed by the solver.
    let groups = band_multiplets(&energies, tolerance)?;

    let mut worst_gradient_imaginary = 0.0f64;
    for band in 0..bands {
        for axis in 0..3 {
            let (_, imaginary) = derivative.band_energy_gradient(band, axis)?;
            worst_gradient_imaginary = worst_gradient_imaginary.max(imaginary.abs());
        }
    }

    let mut multiplets = Vec::with_capacity(groups.len());
    let mut warnings: Vec<String> = Vec::new();
    let mut worst_hermiticity_defect = 0.0f64;
    for (first_band, last_band) in groups {
        let degeneracy = last_band - first_band + 1;
        let members: Vec<usize> = (first_band..=last_band).collect();
        let energy = members.iter().map(|&b| energies[b]).sum::<f64>() / degeneracy as f64;
        let energy_spread = energies[last_band] - energies[first_band];
        let mut local_warnings: Vec<String> = Vec::new();

        // The second-order sum divides by `ε_D − ε_p` for every band `p`
        // outside the multiplet. The grouping chains on ADJACENT gaps, so `p`
        // is always more than `tolerance` from its nearest member — but a
        // multiplet that is a CHAIN of small gaps rather than a true
        // degeneracy can have a MEAN that sits closer than that. Guard the
        // quantity actually divided by, rather than a proxy for it.
        for band in 0..bands {
            if members.contains(&band) {
                continue;
            }
            let gap = (energy - energies[band]).abs();
            if gap <= 0.5 * tolerance {
                return Err(GxtbError::InvalidInput(format!(
                    "effective mass: the multiplet [{first_band}, {last_band}] has mean energy \
                     {energy:.9} Eh and spread {energy_spread:.3e} Eh, which puts it \
                     {gap:.3e} Eh from band {band} — inside half the {tolerance:.3e} grouping \
                     tolerance. The second-order denominator `eps_D - eps_p` is then not \
                     resolved. This multiplet is a CHAIN of small gaps, not a degeneracy; \
                     lower the tolerance so the chain breaks, or raise it so the block closes"
                )));
            }
        }
        if energy_spread > tolerance {
            local_warnings.push(format!(
                "WARNING [mass] bands [{first_band}, {last_band}] were grouped by a CHAIN of \
                 adjacent gaps below {tolerance:.3e} Eh, and the multiplet's own spread is \
                 {energy_spread:.3e} Eh — wider than the tolerance. Second-order degenerate \
                 perturbation theory expands about ONE energy, so the masses below use the \
                 multiplet mean and are only as good as that spread"
            ));
        }

        let mut velocity = Vec::with_capacity(degeneracy);
        for &band in &members {
            let mut row = [0.0f64; 3];
            for (axis, slot) in row.iter_mut().enumerate() {
                *slot = first[axis][(band, band)].re;
            }
            velocity.push(row);
        }

        // First-order splitting inside the multiplet, per axis.
        let mut linear_splitting = [0.0f64; 3];
        for (axis, slot) in linear_splitting.iter_mut().enumerate() {
            let projected = Mat::from_fn(degeneracy, degeneracy, |i, j| {
                first[axis][(members[i], members[j])]
            });
            *slot = directional_splitting(&projected)?;
        }

        // `M^{αβ}` over the multiplet.
        let mass = |alpha: usize, beta: usize| -> Mat<c64> {
            Mat::from_fn(degeneracy, degeneracy, |i, j| {
                let (m, n) = (members[i], members[j]);
                let mut value = second[alpha][beta][(m, n)];
                for band in 0..bands {
                    if members.contains(&band) {
                        continue;
                    }
                    let denominator = energy - energies[band];
                    value += (first[alpha][(m, band)] * first[beta][(band, n)]
                        + first[beta][(m, band)] * first[alpha][(band, n)])
                        / c64::new(denominator, 0.0);
                }
                value
            })
        };

        let mut axial: [Option<Vec<f64>>; 3] = [None, None, None];
        let mut axial_matrices = Vec::with_capacity(3);
        for axis in 0..3 {
            let block = mass(axis, axis);
            for i in 0..degeneracy {
                for j in 0..degeneracy {
                    let residual = block[(i, j)] - block[(j, i)].conj();
                    worst_hermiticity_defect = worst_hermiticity_defect.max(residual.norm());
                }
            }
            axial_matrices.push(hermitian_part(&block));
            if linear_splitting[axis] > LINEAR_SPLITTING_FLOOR {
                local_warnings.push(format!(
                    "WARNING [mass] bands [{first_band}, {last_band}] split at FIRST order \
                     along axis {axis} by {:.3e} Eh*bohr (floor {LINEAR_SPLITTING_FLOOR:.1e}): \
                     the linear eigenbranches must be resolved before assigning masses along \
                     that axis",
                    linear_splitting[axis]
                ));
                continue;
            }
            axial[axis] = Some(hermitian_spectrum(&axial_matrices[axis])?);
        }

        let mut commutator_defect = 0.0f64;
        for alpha in 0..3 {
            for beta in (alpha + 1)..3 {
                let norm = commutator_norm(&axial_matrices[alpha], &axial_matrices[beta]);
                commutator_defect = commutator_defect.max(norm);
            }
        }

        let (curvature, principal) = if degeneracy == 1 {
            let mut tensor = [[0.0f64; 3]; 3];
            for alpha in 0..3 {
                for beta in 0..3 {
                    let block = mass(alpha, beta);
                    let entry = block[(0, 0)];
                    worst_hermiticity_defect = worst_hermiticity_defect.max(2.0 * entry.im.abs());
                    tensor[alpha][beta] = entry.re;
                }
            }
            let rows: Vec<Vec<f64>> = tensor.iter().map(|row| row.to_vec()).collect();
            let (values, vectors) = symmetric_eigen(&rows)?;
            let mut principal_values = [0.0f64; 3];
            let mut principal_axes = [[0.0f64; 3]; 3];
            for index in 0..3 {
                principal_values[index] = values[index];
                for component in 0..3 {
                    principal_axes[index][component] = vectors[index][component];
                }
            }
            (Some(tensor), Some((principal_values, principal_axes)))
        } else {
            local_warnings.push(format!(
                "WARNING [mass] bands [{first_band}, {last_band}] are {degeneracy}-fold \
                 degenerate (spread {energy_spread:.3e} Eh): there is no per-band 3x3 mass \
                 tensor. The mass is reported as the {degeneracy} eigenvalues of M^aa along \
                 each Cartesian axis, i.e. DIAGONALIZED WITHIN the multiplet; the axial mass \
                 matrices commute to {commutator_defect:.3e}, and only a value at round-off \
                 there would mean the three axes share one eigenbasis"
            ));
            (None, None)
        };

        for line in &local_warnings {
            warnings.push(line.clone());
        }
        multiplets.push(BandMultiplet {
            bands: (first_band, last_band),
            degeneracy,
            energy,
            energy_spread,
            velocity,
            linear_splitting,
            curvature,
            principal,
            axial_curvature: axial,
            commutator_defect,
            warnings: local_warnings,
        });
    }

    Ok(EffectiveMassReport {
        k_fractional,
        k_cartesian: derivative.k_cartesian,
        multiplets,
        degeneracy_tolerance: tolerance,
        worst_gradient_imaginary,
        worst_hermiticity_defect,
        warnings,
    })
}
