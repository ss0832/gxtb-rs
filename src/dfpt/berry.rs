// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! DFPT the Berry-phase reference: the Berry-phase polarization — the INDEPENDENT reference
//! the `d/dk` route is checked against (design §6, a minimal Berry-phase reference).
//!
//! # What it is for
//!
//! [`super::field`] computes a mixed second derivative and never needs the
//! polarization itself. This module computes the polarization, so that a
//! finite difference of it with respect to an atomic displacement gives Born
//! effective charges by a route that shares nothing with the response solve
//! but the SCF. It is a REFERENCE: the production route is `d/dk`
//! (no-production-FD ledger), and both are kept.
//!
//! # The discretized phase, in THIS crate's conventions
//!
//! ```text
//!   φ_α = Σ_j Im ln det M(k_j, k_{j+1}),
//!   M_mn(k_j, k_{j+1}) = [C_o(k_j)ᴴ S(k_j, k_{j+1}) C_o(k_{j+1})]_mn
//! ```
//!
//! with the finite-`b` overlap of `CONV-POS` / theory §8,
//! `S(k, k+b) = Σ_T e^{i(k+b)·T} ⟨μ,0| e^{−ib·r} |ν,T⟩`. In the symmetric-site
//! model this crate's field coupling uses,
//! `⟨μ,0|e^{−ib·r}|ν,T⟩ = e^{−ib·½(τ_μ+τ_ν+T)} S(T)_μν`, so
//!
//! ```text
//!   S(k, k+b)_μν = e^{−i b·τ_μ/2} [ S(k + b/2) ]_μν e^{−i b·τ_ν/2}
//! ```
//!
//! — one Bloch fold at the MIDPOINT, dressed with half the site phase on each
//! side. Differentiating it reproduces the position operator exactly:
//!
//! ```text
//!   + i ∂_b S(k, k+b)|_{b=0} = ½(τ_μ+τ_ν) S(k) + (i/2) ∂_kS(k) = X(k)
//! ```
//!
//! which is theory §8's `X = +i ∂_b S(k,k+b)|_0` INCLUDING the ket-cell phase
//! `e^{ib·T}` (it is what turns `e^{i(k+b)T}` into `e^{i(k+b/2)T}`; dropping it
//! would leave `e^{ik·T}` at the midpoint fold and produce `Xᴴ` instead of
//! `X`). A gate in this module differentiates the link numerically and
//! compares against [`super::dk_sternheimer::position_operator`].
//!
//! Unaliased off-grid images additionally transport this finite-step link
//! between the positive endpoint metrics by polar decomposition. This retains
//! its first derivative but does not claim an exact finite-wavevector position
//! matrix element. Geometry-response images retain the midpoint link matched
//! to their overlap derivatives.
//!
//! # Cell gauge: the closing link is an ORDINARY link
//!
//! `S(k) = Σ_T e^{ik·T} S(T)` is exactly periodic under `k → k + G`, so
//! `C(k_0 + G) = C(k_0)` and the last link reuses the `k_0` coefficients with
//! the same `b` and the same site dressing as every other. The `e^{−iG·τ}`
//! that closes the loop is the product of the `J` per-link factors, NOT an
//! extra term — an independent NDDO implementation of the same construction
//! records that applying the closure factor on top (an ATOMIC-gauge habit) put
//! a Born charge at `+21.8 e` against a true `−0.33`.
//!
//! # The branch, and what a per-link phase is NOT
//!
//! Only the loop product `Π_j det M_j` is gauge invariant. Each endpoint of a
//! link is diagonalized independently, so `C_o(k_j)` carries an arbitrary
//! phase (an arbitrary occupied unitary, for several bands) and the phase of
//! an individual `det M_j` is RANDOM in `(−π, π]`. A first draft summed the
//! link arguments as "branch tracking" and refused a link past `π`; measured
//! on the LiH chain, its "worst link phase" came out at `3.05 ≈ π` for every
//! string length — gauge noise, and a refusal that would have fired at
//! random. So:
//!
//! * the phase is `arg Π_j (det M_j / |det M_j|)`, defined modulo `2π` — the
//!   polarization quantum, which is physics, not a defect;
//! * polarization differences are reduced onto the nearest lattice branch
//!   ([`BerryPolarization::difference`]);
//! * transverse phases are lifted by following adjacent Wilson loops over
//!   the periodic transverse grid. Every closure must return to the same
//!   lift before averaging. See [King-Smith and Vanderbilt](https://doi.org/10.1103/PhysRevB.47.1651)
//!   and [Soluyanov and Vanderbilt](https://doi.org/10.1103/PhysRevB.83.235401)
//!   for crystalline polarization and the flow of hybrid Wannier centers;
//! * the discretization diagnostic is the gauge-invariant MODULUS of each
//!   link, `|det M_j|` — `1` for a perfectly followed manifold — reported as
//!   [`BerryPolarization::worst_link_deficit`] `= max_j |1 − |det M_j||`; a
//!   link below [`MINIMUM_LINK_MODULUS`] is a typed refusal (the manifold
//!   cannot be followed from one point to the next).
//!
//! # Convergence in the string length — a REFERENCE, and a coarse one
//!
//! The Wilson loop on `N` points converges as `O(Δk²)`, algebraically. On the
//! LiH chain the Born charge from this route moved `0.8338 → 0.8014` for
//! `N = 4 → 6`, the deviations from the converged value in the ratio
//! `2.24 = (6/4)²`, while the `d/dk` route — a trapezoidal sum of a smooth
//! periodic integrand — was already converged at `N = 4` (`0.77529 →
//! 0.77520`). The cross gate in [`super::field`] therefore extrapolates this
//! route in `1/N²` and asserts the scaling, rather than comparing a coarse
//! string to a converged derivative and calling the residual a tolerance.
//!
//! # The string runs on the SCF's own k grid
//!
//! `strings = N_axis`, and an axis with fewer than three BvK divisions carries
//! no string at all. Interpolating to more points would leave the SCF's k set,
//! and the folded `S(k)` between grid points is not an overlap matrix: on a
//! `[3,1,1]` NaCl it has eigenvalues down to `−4.1e-2` and the Cholesky
//! factorization fails outright. [`BerryPolarization::sampled`] and
//! [`BerryPolarization::determined`] carry which directions and which Cartesian
//! components survive that, rather than returning a plausible zero.
//!
//! # The sign, derived here rather than quoted
//!
//! One doubly occupied orbital at `τ` in a large box: `S(T) = δ_{T0}`, `C = 1`,
//! every link contributes `e^{−ib·τ}` and the `J` of them multiply to
//! `e^{−iG·τ}`, so `φ_α = −G_α·τ = −2π s_α` with `s_α` the fractional
//! coordinate. That electron pair carries `P = −2τ/V`, and
//! `−2τ/V = +(2/V) Σ_α (φ_α/2π) a_α`. Hence
//!
//! ```text
//!   P^el = + (f / (V N_⊥)) Σ_{k_⊥} Σ_α (φ_α / 2π) a_α ,   f = 2
//! ```
//!
//! a PLUS. Writing the textbook `−(e/V) φ a` on top of an `e^{−ib·r}` overlap
//! counts the electron's charge sign twice. (design §6 currently records a minus
//! here; the derivation above and an independent implementation using the same
//! `e^{−ib·r}` convention both give a plus — reported, not silently followed.)
//!
//! # What the model adds to the position operator
//!
//! The Wilson loop above knows only the symmetric-site part of the position
//! operator. g-xTB's field coupling also has an AES atomic-dipole channel, and
//! the polarization needs it: [`BerryPolarization::atomic_dipole`] is
//! `−Tr(P · ∂F/∂F_α|_AES)/(V N_cells)`, built from the SAME operator
//! [`super::field`] puts in the response right-hand side. Omitting it makes
//! the Berry route and the `d/dk` route disagree by exactly that term — the
//! NDDO reference measured its own analogue of this (`0.063`–`0.147 e` on a
//! Born charge) rather than arguing it away.

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfState;
use crate::matrix::Matrix;
use crate::molecule::{Molecule, dot};
use crate::periodic::complex::bloch_matrix;

use super::dk_sternheimer::BlochImages;
use super::ground_state::BlochGroundState;

/// Smallest `|det M_j|` a link may have. The modulus is the gauge-invariant
/// measure of how well the occupied manifold at `k_j` overlaps the one at
/// `k_{j+1}`: `1` when the string is dense, `0` when the two are orthogonal
/// and the phase is meaningless. Below this the string is refused rather than
/// read (design §6's "typed refusal", on the quantity that is actually
/// gauge invariant — see the module docs for why a per-link PHASE is not).
pub const MINIMUM_LINK_MODULUS: f64 = 0.1;

/// The Berry-phase polarization of one primitive cell (atomic units,
/// `e·bohr / bohr³`).
#[derive(Clone, Debug)]
pub struct BerryPolarization {
    /// Berry-phase electronic term.
    pub electronic: [f64; 3],
    /// `(1/V) Σ_A Z_A τ_A` over the primitive cell's valence (reference) charges.
    pub ionic: [f64; 3],
    /// The AES atomic-dipole channel's contribution (see the module docs).
    pub atomic_dipole: [f64; 3],
    /// Their sum. Defined modulo [`Self::quantum`].
    pub total: [f64; 3],
    /// Mean string phases (radians) in (−π, π], defined modulo 2π.
    /// Each transverse grid is lifted along adjacent strings before averaging.
    pub phase: [f64; 3],
    /// The polarization quantum along each lattice vector, `a_α / V`.
    pub quantum: [[f64; 3]; 3],
    /// k points per string, per lattice direction (`0` where unsampled).
    pub string_length: [usize; 3],
    /// Whether each LATTICE direction carried a string at all. A direction
    /// with fewer than three BvK divisions cannot: the string would have to
    /// use k points BETWEEN the SCF's own, where the folded `S(k)` is an
    /// interpolation rather than an overlap and is not even positive definite
    /// (measured `eig(S) ∈ [−4.1e-2, 5.5]` on a `[3,1,1]` NaCl). The k set is
    /// the SCF's k set, here as everywhere.
    pub sampled: [bool; 3],
    /// Whether each CARTESIAN component of the polarization is fully
    /// determined: true unless some UNSAMPLED lattice vector has a component
    /// along it. On an orthorhombic cell periodic along `x` with vacuum in
    /// `y`/`z`, `P_x` is determined by the `x` string alone even though the
    /// other two directions carry no string.
    pub determined: [bool; 3],
    /// Largest `|1 − |det M_j||` over every link — the gauge-invariant
    /// discretization diagnostic (`0` for a perfectly followed manifold).
    pub worst_link_deficit: f64,
}

impl BerryPolarization {
    /// `other − self`, reduced by the nearest point of the polarization
    /// quantum lattice in Cartesian norm.
    ///
    /// The only physically meaningful thing to do with two polarizations:
    /// subtracting the totals is wrong whenever the two landed on different
    /// branches, and the error is exactly one quantum — a number that looks
    /// like a catastrophe rather than a bookkeeping choice.
    pub fn difference(&self, other: &Self) -> [f64; 3] {
        use crate::periodic::lattice::{closest_displacement, det, reciprocal};
        let delta = std::array::from_fn(|axis| other.total[axis] - self.total[axis]);
        let dual = reciprocal(&self.quantum, det(&self.quantum));
        closest_displacement(&self.quantum, &dual, [true; 3], delta)
    }
}

/// `det A` of a small complex matrix by Gaussian elimination with partial
/// pivoting. Returns zero for a singular matrix: a vanishing link overlap is a
/// real condition (the string is too coarse), detected by the caller.
fn determinant(mut a: Vec<Vec<c64>>) -> c64 {
    let n = a.len();
    let mut det = c64::new(1.0, 0.0);
    for col in 0..n {
        let mut pivot = col;
        let mut best = (a[col][col].re.powi(2) + a[col][col].im.powi(2)).sqrt();
        for row in (col + 1)..n {
            let size = (a[row][col].re.powi(2) + a[row][col].im.powi(2)).sqrt();
            if size > best {
                best = size;
                pivot = row;
            }
        }
        if best == 0.0 {
            return c64::new(0.0, 0.0);
        }
        if pivot != col {
            a.swap(pivot, col);
            det = -det;
        }
        det *= a[col][col];
        let diagonal = a[col][col];
        for row in (col + 1)..n {
            let factor = a[row][col] / diagonal;
            for k in col..n {
                let value = a[col][k] * factor;
                a[row][k] -= value;
            }
        }
    }
    det
}

/// `S(k, k+b)_μν = e^{−i b·τ_μ/2} [Σ_T e^{i(k+b/2)·T} S(T)]_μν e^{−i b·τ_ν/2}`
/// — the finite-`b` overlap of `CONV-POS` (module docs).
pub fn link_overlap(
    images: &BlochImages,
    ao_position: &[[f64; 3]],
    k_cartesian: [f64; 3],
    b_cartesian: [f64; 3],
) -> Result<Mat<c64>> {
    let nao = images.nao_primitive;
    if ao_position.len() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "Berry link: AO centres".to_string(),
            expected: format!("{nao} AO positions"),
            actual: format!("{}", ao_position.len()),
        });
    }
    let mut midpoint = [0.0f64; 3];
    for axis in 0..3 {
        midpoint[axis] = k_cartesian[axis] + 0.5 * b_cartesian[axis];
    }
    let folded = bloch_matrix(&images.overlap, &images.translations, midpoint)?;
    let phases: Vec<c64> = ao_position
        .iter()
        .map(|position| {
            let angle = -0.5 * dot(b_cartesian, *position);
            c64::new(angle.cos(), angle.sin())
        })
        .collect();
    let mut out = Mat::<c64>::zeros(nao, nao);
    for row in 0..nao {
        for col in 0..nao {
            out[(row, col)] = phases[row] * folded[(row, col)] * phases[col];
        }
    }
    if images.unaliased_metric {
        let left = bloch_matrix(&images.overlap, &images.translations, k_cartesian)?;
        let right_k = std::array::from_fn(|a| k_cartesian[a] + b_cartesian[a]);
        let right = bloch_matrix(&images.overlap, &images.translations, right_k)?;
        return super::metric_transport::compatible_link(&left, &right, &out);
    }
    Ok(out)
}

/// One Berry string along `axis` at a transverse offset: `(phase, worst
/// link deficit)`, the phase in `(−π, π]`.
///
/// `strings` k points. `transverse` is the FRACTIONAL offset (its `axis`
/// component is ignored).
pub fn berry_string_phase(
    images: &BlochImages,
    ao_position: &[[f64; 3]],
    occupied: usize,
    axis: usize,
    transverse: [f64; 3],
    strings: usize,
) -> Result<(f64, f64)> {
    if axis >= 3 {
        return Err(GxtbError::InvalidInput(format!(
            "Berry string: axis {axis} is not one of 0, 1, 2"
        )));
    }
    if strings < 3 {
        return Err(GxtbError::InvalidInput(format!(
            "a Berry string needs at least 3 k points, got {strings}: the discretized phase is a \
             product of nearest-neighbour overlaps and two points cannot resolve a winding"
        )));
    }
    if occupied > images.nao_primitive || ao_position.len() != images.nao_primitive {
        return Err(GxtbError::InvalidInput(
            "Berry string: inconsistent AO and occupied-band dimensions".into(),
        ));
    }
    if occupied == 0 {
        return Err(GxtbError::InvalidInput(
            "no occupied bands: there is no manifold to follow".to_string(),
        ));
    }
    // The reciprocal vector spanned by the string, and the step `b = G/J`.
    let reciprocal = images.reciprocal[axis];
    let mut step = [0.0f64; 3];
    for component in 0..3 {
        step[component] = reciprocal[component] / strings as f64;
    }
    // Coefficients along the string, in the CELL gauge (so `C(k_0+G) = C(k_0)`
    // and the closing link needs no extra phase).
    let mut coefficients = Vec::with_capacity(strings);
    let mut cartesian = Vec::with_capacity(strings);
    for j in 0..strings {
        let mut fractional = transverse;
        fractional[axis] = j as f64 / strings as f64;
        let eigen = images.solve_at(fractional)?;
        super::hall::validate_isolated_occupied(&eigen.values, occupied, fractional)?;
        cartesian.push(images.cartesian_k(fractional));
        coefficients.push(eigen.vectors);
    }
    let nao = images.nao_primitive;
    occupied_loop_phase(strings, axis, |j, right| {
        let overlap = link_overlap(images, ao_position, cartesian[j], step)?;
        // M_mn = C_o(k_j)ᴴ S C_o(k_{j+1}) over the occupied manifold.
        let mut block = vec![vec![c64::new(0.0, 0.0); occupied]; occupied];
        for (m, row) in block.iter_mut().enumerate() {
            for (n, entry) in row.iter_mut().enumerate() {
                let mut total = c64::new(0.0, 0.0);
                for mu in 0..nao {
                    let mut inner = c64::new(0.0, 0.0);
                    for nu in 0..nao {
                        inner += overlap[(mu, nu)] * coefficients[right][(nu, n)];
                    }
                    total += coefficients[j][(mu, m)].conj() * inner;
                }
                *entry = total;
            }
        }
        Ok(block)
    })
}

/// Accumulate the normalized determinants of consecutive occupied links.
/// The closed-loop product is gauge invariant and the individual moduli
/// provide a separate measure of the mesh resolution.
fn occupied_loop_phase(
    strings: usize,
    axis: usize,
    mut link: impl FnMut(usize, usize) -> Result<Vec<Vec<c64>>>,
) -> Result<(f64, f64)> {
    let mut product = c64::new(1.0, 0.0);
    let mut worst = 0.0_f64;
    for j in 0..strings {
        let right = (j + 1) % strings;
        let block = link(j, right)?;
        let value = determinant(block);
        let modulus = value.re.hypot(value.im);
        if !modulus.is_finite() || modulus < MINIMUM_LINK_MODULUS {
            return Err(GxtbError::InvalidInput(format!(
                "the link overlap between points {j} and {right} of the Berry string along axis \
                 {axis} has |det M| = {modulus:.3e} (floor {MINIMUM_LINK_MODULUS}): the \
                 occupied manifold cannot be followed from one to the next. Increase the BvK \
                 divisions along this axis above {strings}"
            )));
        }
        worst = worst.max((1.0 - modulus).abs());
        product *= value / modulus;
    }
    let phase = product.im.atan2(product.re);
    if !phase.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the Berry string along axis {axis} produced a non-finite phase"
        )));
    }
    let phase = if phase == -std::f64::consts::PI { -phase } else { phase };
    Ok((phase, worst))
}

/// Average the continuous lift of the Wilson-loop phase on a transverse torus.
fn mean_transverse_phase(phases: &[f64], rows: usize, cols: usize, axis: usize) -> Result<f64> {
    use std::f64::consts::{PI, TAU};

    // Track integer shifts so that testing closures introduces no accumulated
    // floating-point error. Positive-direction edges reach every grid point,
    // including across the periodic seam. Reaching a point twice must give
    // the same lift on a grid resolving a periodic continuous phase.
    let mut lifts = vec![None; phases.len()];
    lifts[0] = Some(0_i64);
    for row in 0..rows {
        for col in 0..cols {
            let index = row * cols + col;
            let lift = lifts[index].expect("the preceding row or column assigns this phase");
            let neighbors = [
                ((row + 1) % rows) * cols + col,
                row * cols + (col + 1) % cols,
            ];
            for next in neighbors {
                let delta = phases[next] - phases[index];
                let shift = (delta / TAU).round();
                let nearest = delta - TAU * shift;
                if (nearest.abs() - PI).abs() <= 64.0 * f64::EPSILON * PI {
                    return Err(GxtbError::InvalidInput(format!(
                        "Berry phase on axis {axis}: adjacent transverse strings ({row}, {col}) \
                         and ({}, {}) differ by half a turn. Refine the transverse BvK grid to \
                         resolve the branch",
                        next / cols,
                        next % cols,
                    )));
                }
                let same_lift = lift - shift as i64;
                if let Some(existing) = lifts[next] {
                    if existing != same_lift {
                        return Err(GxtbError::InvalidInput(format!(
                            "Berry phase on axis {axis}: adjacent transverse strings ({row}, {col}) \
                             and ({}, {}) do not close on the same branch. The transverse Wilson \
                             phases wind or the grid is too coarse to resolve them",
                            next / cols,
                            next % cols,
                        )));
                    }
                } else {
                    lifts[next] = Some(same_lift);
                }
            }
        }
    }
    let mean = phases
        .iter()
        .zip(lifts)
        .map(|(phase, lift)| phase + TAU * lift.expect("each transverse string has a lift") as f64)
        .sum::<f64>()
        / phases.len() as f64;
    let wrapped = mean - TAU * (mean / TAU).round();
    Ok(if wrapped == -PI { PI } else { wrapped })
}

/// The full polarization: Berry electronic term + valence-ion term + the AES
/// atomic-dipole channel (module docs).
///
/// `state` / `molecule` are the converged BvK supercell the `ground` state was
/// built from; `aes_field_channel[α]` is the SUPERCELL AES atomic-dipole Fock
/// per unit field along `α`, exactly as [`super::field`] builds it.
#[allow(clippy::too_many_arguments)]
pub fn berry_polarization(
    images: &BlochImages,
    ground: &BlochGroundState,
    state: &GeneratedScfState,
    molecule: &Molecule,
    ao_position: &[[f64; 3]],
    aes_field_channel: &[Matrix; 3],
) -> Result<BerryPolarization> {
    berry_polarization_over_channels(
        &[(images, ground)],
        state,
        molecule,
        ao_position,
        aes_field_channel,
    ).map(|(polarization, _)| polarization)
}

/// The polarization of a COLLINEAR OPEN-SHELL cell (periodic open-shell response): the `α` and
/// `β` Berry phases, each with `f = 1`, plus the ONE valence-ion term and the
/// ONE AES atomic-dipole term (which is a trace against the SPIN-SUMMED
/// density and must not be counted twice).
///
/// `alpha` / `beta` are the per-channel `(images, ground)` pairs
/// [`BlochGroundState::from_supercell_state_for_spin`] builds.
///
/// # Errors
/// Everything [`berry_polarization`] refuses, plus a disagreement between the
/// two channels about which lattice directions were sampled.
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_berry_polarization(
    alpha: (&BlochImages, &BlochGroundState),
    beta: (&BlochImages, &BlochGroundState),
    state: &GeneratedScfState,
    molecule: &Molecule,
    ao_position: &[[f64; 3]],
    aes_field_channel: &[Matrix; 3],
) -> Result<BerryPolarization> {
    berry_polarization_over_channels(
        &[alpha, beta],
        state,
        molecule,
        ao_position,
        aes_field_channel,
    ).map(|(polarization, _)| polarization)
}

/// Reduced phase and occupation factor of one spin channel.
#[derive(Clone, Copy)]
pub(crate) struct BerryChannelPhase {
    pub phase: [f64; 3],
    pub occupancy: f64,
}

/// The shared assembly: one electronic Berry term per CHANNEL (each weighted
/// by that channel's own `f_max`), one ionic term, one AES term.
#[allow(clippy::too_many_arguments)]
pub(crate) fn berry_polarization_over_channels(
    channels: &[(&BlochImages, &BlochGroundState)],
    state: &GeneratedScfState,
    molecule: &Molecule,
    ao_position: &[[f64; 3]],
    aes_field_channel: &[Matrix; 3],
) -> Result<(BerryPolarization, Vec<BerryChannelPhase>)> {
    // The lattice geometry is spin-free, so the first channel supplies it and
    // every other channel is CHECKED against it inside the loop below.
    let (_, ground) = *channels.first().ok_or_else(|| {
        GxtbError::InvalidInput("a Berry polarization needs at least one channel".to_string())
    })?;
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput("a Berry phase needs a periodic cell".to_string())
    })?;
    let cells: usize = ground.replication.iter().product();
    let volume = cell.volume() / cells as f64;
    if !(volume > 0.0) {
        return Err(GxtbError::InvalidInput(
            "the primitive cell volume is not positive".to_string(),
        ));
    }
    let vectors = *ground.primitive_vectors();
    let replication = ground.replication;
    let two_pi = 2.0 * std::f64::consts::PI;

    // `phase` is reported for the FIRST channel (the restricted state has
    // only one, and for an open shell the alpha phase is shown). The
    // polarization itself sums
    // every channel's own phase with that channel's `f_max`, accumulated in
    // `electronic` inside the loop.
    let mut channel_phases = Vec::with_capacity(channels.len());
    let mut electronic = [0.0f64; 3];
    let mut worst_link_deficit = 0.0f64;
    let mut sampled = [false; 3];
    let mut string_length = [0usize; 3];
    for &(images, ground) in channels {
        let occupied = ground.occupied_bands()?;
        let occupancy = ground.f_max();
        let mut phase = [0.0; 3];
        if ground.replication != replication {
            return Err(GxtbError::InvalidInput(
                "the spin channels of a Berry polarization disagree about the BvK \
                 replication; they come from ONE state and must be identical"
                    .to_string(),
            ));
        }
        for axis in 0..3 {
            // The string runs ON the SCF's own k grid: `strings = N_axis`.
            // Fewer than three divisions cannot resolve a winding, and
            // interpolating to get more points would leave the SCF's k set
            // (see `sampled`).
            if replication[axis] < 3 {
                continue;
            }
            sampled[axis] = true;
            string_length[axis] = replication[axis];
            // The empty occupied subspace has determinant one on every link.
            if occupied == 0 {
                continue;
            }
            let (t1, t2) = ((axis + 1) % 3, (axis + 2) % 3);
            let rows = replication[t1].max(1);
            let cols = replication[t2].max(1);
            let mut phases = Vec::with_capacity(rows * cols);
            for row in 0..rows {
                for col in 0..cols {
                    let mut transverse = [0.0f64; 3];
                    transverse[t1] = row as f64 / rows as f64;
                    transverse[t2] = col as f64 / cols as f64;
                    let (string, worst) = berry_string_phase(
                        images,
                        ao_position,
                        occupied,
                        axis,
                        transverse,
                        replication[axis],
                    )?;
                    phases.push(string);
                    worst_link_deficit = worst_link_deficit.max(worst);
                }
            }
            let channel_phase = mean_transverse_phase(&phases, rows, cols, axis)?;
            phase[axis] = channel_phase;
            // P^el = +(f/V) Σ_α (φ_α/2π) a_α, f = f_max of THIS channel.
            for component in 0..3 {
                electronic[component] +=
                    occupancy * (channel_phase / two_pi) * vectors[axis][component] / volume;
            }
        }
        channel_phases.push(BerryChannelPhase { phase, occupancy });
    }
    if !sampled.iter().any(|&flag| flag) {
        return Err(GxtbError::InvalidInput(format!(
            "no lattice direction of the {replication:?} BvK grid has the three divisions a \
             Berry string needs; the polarization is not computable on this mesh"
        )));
    }
    // Which CARTESIAN components survive the unsampled directions.
    let mut determined = [true; 3];
    for axis in 0..3 {
        if sampled[axis] {
            continue;
        }
        let length = dot(vectors[axis], vectors[axis]).sqrt();
        for component in 0..3 {
            if vectors[axis][component].abs() > 1.0e-8 * length.max(1.0) {
                determined[component] = false;
            }
        }
    }

    // Valence-ion term, over the PRIMITIVE cell's atoms.
    let potential = &state.scc_potential;
    let primitive_atoms = molecule.len() / cells;
    let mut reference_charge = vec![0.0f64; molecule.len()];
    for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
        let population = *potential
            .reference_shell_populations
            .get(shell)
            .ok_or_else(|| {
                GxtbError::InvalidInput(format!("shell {shell} has no reference population"))
            })?;
        reference_charge[atom] += population;
    }
    let mut ionic = [0.0f64; 3];
    for atom in 0..primitive_atoms {
        let position = molecule.atoms()[atom].position;
        for component in 0..3 {
            ionic[component] += reference_charge[atom] * position[component] / volume;
        }
    }

    // AES atomic-dipole channel: `−Tr(P A^{AES}_α) / (V · N_cells)`.
    let density =
        state.electronic_state.density.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("the polarization needs the density".to_string())
        })?;
    let mut atomic_dipole = [0.0f64; 3];
    for axis in 0..3 {
        let operator = &aes_field_channel[axis];
        if operator.nrows() != density.nrows() {
            return Err(GxtbError::DimensionMismatch {
                context: "AES field channel".to_string(),
                expected: format!("{}", density.nrows()),
                actual: format!("{}", operator.nrows()),
            });
        }
        let mut trace = 0.0f64;
        for row in 0..density.nrows() {
            for col in 0..density.ncols() {
                trace += density[(row, col)] * operator[(col, row)];
            }
        }
        atomic_dipole[axis] = -trace / (volume * cells as f64);
    }

    let mut total = [0.0f64; 3];
    for axis in 0..3 {
        total[axis] = electronic[axis] + ionic[axis] + atomic_dipole[axis];
        if !total[axis].is_finite() {
            return Err(GxtbError::InvalidInput(
                "the Berry polarization is not finite".to_string(),
            ));
        }
    }
    let mut quantum = [[0.0f64; 3]; 3];
    for axis in 0..3 {
        for component in 0..3 {
            quantum[axis][component] = vectors[axis][component] / volume;
        }
    }
    let polarization = BerryPolarization {
        electronic,
        ionic,
        atomic_dipole,
        total,
        phase: channel_phases[0].phase,
        quantum,
        string_length,
        sampled,
        determined,
        worst_link_deficit,
    };
    Ok((polarization, channel_phases))
}

/// One Born-charge COLUMN from a central difference of the polarization:
/// `Z*_{κ,αβ} = V (P_α[+h] − P_α[−h]) / (2h)`, with the difference reduced
/// onto the branch nearest zero (a finite displacement routinely moves the two
/// endpoints onto different branches, and subtracting the raw totals is then
/// wrong by exactly one quantum).
///
/// This is the REFERENCE route of design §6 gate (ii); the production route is
/// `d/dk`.
pub fn born_charge_column(
    minus: &BerryPolarization,
    plus: &BerryPolarization,
    step: f64,
    volume: f64,
) -> Result<([f64; 3], [bool; 3])> {
    if !(step.is_finite() && step > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "a Born-charge finite difference needs a positive step, got {step}"
        )));
    }
    if !(volume.is_finite() && volume > 0.0) {
        return Err(GxtbError::InvalidInput(
            "Born charge requires a finite positive cell volume".into(),
        ));
    }
    if minus.determined != plus.determined
        || minus.sampled != plus.sampled
        || minus.string_length != plus.string_length
    {
        return Err(GxtbError::InvalidInput(format!(
            "the two polarizations were sampled differently ({:?} vs {:?}); a finite difference \
             across two different k meshes is not a derivative",
            minus.string_length, plus.string_length
        )));
    }
    for (left, right) in minus.quantum.iter().zip(&plus.quantum) {
        let scale = dot(*left, *left).sqrt();
        if !(scale > 0.0 && scale.is_finite())
            || (0..3).any(|i| {
                !right[i].is_finite() || (left[i] - right[i]).abs() > 64.0 * f64::EPSILON * scale
            })
        {
            return Err(GxtbError::InvalidInput(
                "Born charge requires the same polarization quantum lattice on both displacements"
                    .into(),
            ));
        }
    }
    let expected_volume = crate::periodic::lattice::det(&minus.quantum).sqrt().recip();
    if !(expected_volume.is_finite() && (volume - expected_volume).abs() <= 1e-10 * volume) {
        return Err(GxtbError::InvalidInput(
            "Born charge volume is inconsistent with the polarization quantum lattice".into(),
        ));
    }
    let delta = minus.difference(plus);
    let mut out = [0.0f64; 3];
    for axis in 0..3 {
        out[axis] = volume * delta[axis] / (2.0 * step);
        if !out[axis].is_finite() {
            return Err(GxtbError::InvalidInput(
                "the Born charge column is not finite".to_string(),
            ));
        }
    }
    Ok((out, minus.determined))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn occupied_loop_phase_is_gauge_invariant_across_the_branch_cut() {
        use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

        let z = |re, im| c64::new(re, im);
        let zero = z(0.0, 0.0);
        let gauges = [
            [[z(1.0, 0.0), zero], [zero, z(1.0, 0.0)]],
            [[z(FRAC_1_SQRT_2, 0.0), z(0.0, FRAC_1_SQRT_2)],
             [z(0.0, FRAC_1_SQRT_2), z(FRAC_1_SQRT_2, 0.0)]],
            [[z(0.6, 0.0), z(-0.8, 0.0)], [z(0.8, 0.0), z(0.6, 0.0)]],
        ];
        let lengths = [[0.98, 0.95], [0.97, 0.94], [0.96, 0.93]];
        let expected_deficit = 1.0 - 0.96 * 0.93;
        let circular_distance = |a: f64, b: f64| {
            let delta = a - b;
            (delta - (delta / TAU).round() * TAU).abs()
        };
        let mut maximum_phase_error = 0.0_f64;
        let mut maximum_deficit_error = 0.0_f64;
        for final_shift in [0.0, 0.4] {
            let angles = [[0.2, -0.1], [2.8, 0.4], [0.3 + final_shift, -0.7]];
            for reverse in [false, true] {
                for use_gauge in [false, true] {
                    let get_link = |j: usize, right: usize| {
                        let (left_gauge, right_gauge) = if use_gauge {
                            (gauges[j], gauges[right])
                        } else {
                            (gauges[0], gauges[0])
                        };
                        (0..2).map(|row| {
                            (0..2).map(|col| {
                                (0..2).map(|p| {
                                    let angle: f64 = angles[j][p];
                                    left_gauge[p][row].conj()
                                        * z(angle.cos(), angle.sin()) * lengths[j][p]
                                        * right_gauge[p][col]
                                }).sum::<c64>()
                            }).collect::<Vec<_>>()
                        }).collect::<Vec<_>>()
                    };
                    let (phase, deficit) = occupied_loop_phase(3, 0, |j, right| {
                        if reverse {
                            let block = get_link(2 - j, (3 - j) % 3);
                            Ok(vec![vec![block[0][0].conj(), block[1][0].conj()],
                                    vec![block[0][1].conj(), block[1][1].conj()]])
                        } else {
                            Ok(get_link(j, right))
                        }
                    }).unwrap();
                    let exact = (2.9 + final_shift) * if reverse { -1.0 } else { 1.0 };
                    maximum_phase_error = maximum_phase_error.max(circular_distance(phase, exact));
                    maximum_deficit_error = maximum_deficit_error.max((deficit - expected_deficit).abs());
                    assert!(phase > -PI && phase <= PI);
                    assert_eq!(phase.is_sign_positive(), reverse == (final_shift != 0.0));
                }
            }
        }
        assert!(maximum_phase_error < 2.0e-12);
        assert!(maximum_deficit_error < 1.0e-13);
        println!("Berry loop phase error {maximum_phase_error:.3e} rad, deficit {maximum_deficit_error:.3e}");

        let edge = occupied_loop_phase(3, 0, |j, _| {
            Ok(vec![vec![if j == 0 { z(-1.0, -0.0) } else { z(1.0, 0.0) }]])
        }).unwrap();
        assert_eq!(edge.0, PI);
        let singular = occupied_loop_phase(3, 0, |_, _| Ok(vec![vec![zero]]));
        assert!(matches!(singular, Err(GxtbError::InvalidInput(_))));
    }

    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    const REPLICATION: [usize; 3] = [3, 1, 1];

    #[test]
    fn transverse_average_follows_the_two_band_wilson_phase() {
        use std::f64::consts::{PI, TAU};

        // The lower band of a gapped two-band model has each longitudinal
        // link equal to c^2 + s^2 exp(-i dk). Its continuum loop phase is
        // -2*pi*s^2 and oscillates periodically across the transverse grid.
        let step = TAU / 512.0;
        let unwrapped: Vec<_> = (0..5)
            .map(|j| {
                let s2 = (1.0 - 0.8 * (TAU * j as f64 / 5.0).cos()) * 0.5;
                512.0 * (-s2 * step.sin()).atan2(1.0 - s2 + s2 * step.cos())
            })
            .collect();
        let mut principal: Vec<_> = unwrapped
            .iter()
            .map(|phase| phase.sin().atan2(phase.cos()))
            .collect();

        let old_mean = principal
            .iter()
            .map(|&phase| phase - TAU * ((phase - principal[0]) / TAU).round())
            .sum::<f64>()
            / 5.0;
        let reference = unwrapped.iter().sum::<f64>() / 5.0;
        let old_quanta_error = 2.0 * (old_mean - reference) / TAU;
        assert!((old_quanta_error - 0.8).abs() < 1e-14);
        assert!((reference + PI).abs() < 1e-8);

        // At the principal-interval seam compare modulo one complete turn.
        for _ in 0..principal.len() {
            for (rows, cols) in [(1, 5), (5, 1)] {
                let actual = mean_transverse_phase(&principal, rows, cols, 0).unwrap();
                let residual = actual - reference;
                assert!(residual.sin().abs() < 1e-14 && residual.cos() > 0.0);
            }
            principal.rotate_left(1);
        }
    }

    #[test]
    fn transverse_average_closes_both_periodic_directions() {
        use std::f64::consts::{PI, TAU};

        let phases: Vec<_> = (0..5)
            .flat_map(|row| {
                (0..4).map(move |col| {
                    let phase = -2.4
                        + 1.9 * (TAU * row as f64 / 5.0).cos()
                        + 1.2 * (TAU * col as f64 / 4.0).sin();
                    phase.sin().atan2(phase.cos())
                })
            })
            .collect();
        for row_shift in 0..5 {
            for col_shift in 0..4 {
                let translated: Vec<_> = (0..5)
                    .flat_map(|row| {
                        let phases = &phases;
                        (0..4).map(move |col| {
                            phases[((row + row_shift) % 5) * 4 + (col + col_shift) % 4]
                        })
                    })
                    .collect();
                let actual = mean_transverse_phase(&translated, 5, 4, 2).unwrap();
                assert!((actual + 2.4).abs() < 1e-14);
            }
        }

        let winding = [0.0, 0.4 * TAU, -0.2 * TAU];
        assert!(matches!(
            mean_transverse_phase(&winding, 3, 1, 0),
            Err(GxtbError::InvalidInput(message)) if message.contains("wind")
        ));
        assert!(matches!(
            mean_transverse_phase(&[0.0, PI], 1, 2, 1),
            Err(GxtbError::InvalidInput(message)) if message.contains("half a turn")
        ));
    }

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// NaCl rocksalt, fcc primitive cell — used only where a SINGLE `k` is
    /// needed (the link-overlap derivative), never for a string.
    fn nacl() -> Molecule {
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

    /// A POLAR LiH chain along `x`, with vacuum in `y` and `z`.
    ///
    /// Why a chain and not the crystal: a Berry string may only use the SCF's
    /// own k points, so it needs three BvK divisions along the string. A
    /// `[3,3,3]` NaCl is 54 atoms per displaced SCF and four of those are
    /// needed for one Born-charge column. On an ORTHORHOMBIC cell periodic
    /// along `x`, `P_x` depends on the `x` string alone — `a₂` and `a₃` have no
    /// `x` component — so `[3,1,1]` gives a fully determined `P_x`, and that is
    /// the component a displacement along `x` moves. Two electrons, one
    /// occupied band, so the per-link phase stays far from the branch cut.
    fn lithium_hydride_chain(displacement: [f64; 3], atom_index: usize) -> Molecule {
        let a = 8.0_f64;
        let vacuum = 16.0_f64;
        let mut atoms = vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [3.0, 0.0, 0.0],
            },
        ];
        for axis in 0..3 {
            atoms[atom_index].position[axis] += displacement[axis];
        }
        Molecule::new(atoms, 0).expect("LiH chain").with_cell(
            Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
                .expect("orthorhombic"),
        )
    }

    struct Prepared {
        images: BlochImages,
        ground: BlochGroundState,
        state: GeneratedScfState,
        molecule: Molecule,
        ao_position: Vec<[f64; 3]>,
        aes: [Matrix; 3],
        volume: f64,
    }

    fn prepare(primitive: &Molecule) -> Prepared {
        let calc = calculator();
        let supercell =
            crate::phonon::supercell::build_supercell(primitive, REPLICATION).expect("supercell");
        let options = GeneratedScfOptions::default();
        let mut state = calc
            .generate_scf_state(&supercell.molecule, options)
            .expect("supercell SCF");
        let ground =
            BlochGroundState::from_supercell_state(&state, &supercell.molecule, REPLICATION)
                .expect("Bloch ground state");
        let ao_position = crate::dfpt::field::primitive_ao_positions(
            &state,
            &supercell.molecule,
            ground.nao_primitive,
        )
        .expect("AO centres");
        let images = BlochImages::of(&ground, &ao_position).expect("minimum-image family");
        let aes = crate::dfpt::field::aes_field_channel(&mut state, &supercell.molecule)
            .expect("AES field channel");
        let cells: usize = REPLICATION.iter().product();
        let volume = supercell.molecule.cell().expect("cell").volume() / cells as f64;
        Prepared {
            images,
            ground,
            state,
            molecule: supercell.molecule,
            ao_position,
            aes,
            volume,
        }
    }

    /// GATE (theory §8, `CONV-POS` the ket phase of the Berry overlap): the finite-`b` Wilson-loop overlap
    /// differentiates to the position operator,
    /// `X(k) = +i ∂_b S(k, k+b)|_{b=0}`, INCLUDING the ket-cell phase.
    ///
    /// This is what ties `berry` to `dk_sternheimer`: the same `X` appears in
    /// the response right-hand side and inside the exponential of the Berry
    /// link, so a dropped `e^{ib·T}` — which would leave the fold at `k`
    /// instead of `k + b/2` and produce `Xᴴ` — is caught here as well as by
    /// the Hermiticity assert.
    #[test]
    fn the_link_overlap_differentiates_to_the_position_operator() {
        let prepared = prepare(&nacl());
        let k_fractional = [0.137, 0.211, 0.331];
        let k = prepared.images.cartesian_k(k_fractional);
        let nao = prepared.images.nao_primitive;
        let step = 1.0e-5_f64;
        let mut worst = 0.0f64;
        let mut spread = 0.0f64;
        let mut adjoint_separation = 0.0f64;
        for axis in 0..3 {
            let mut plus = [0.0f64; 3];
            let mut minus = [0.0f64; 3];
            plus[axis] = step;
            minus[axis] = -step;
            let sp =
                link_overlap(&prepared.images, &prepared.ao_position, k, plus).expect("S(k, k+b)");
            let sm =
                link_overlap(&prepared.images, &prepared.ao_position, k, minus).expect("S(k, k-b)");
            let analytic = crate::dfpt::dk_sternheimer::position_operator(
                &prepared.images,
                &prepared.ao_position,
                axis,
                k,
            )
            .expect("X(k)");
            for row in 0..nao {
                for col in 0..nao {
                    let derivative = (sp[(row, col)] - sm[(row, col)]) / (2.0 * step);
                    let numeric = derivative * c64::new(0.0, 1.0);
                    let d = numeric - analytic[(row, col)];
                    worst = worst.max((d.re * d.re + d.im * d.im).sqrt());
                    spread = spread.max(
                        (analytic[(row, col)].re.powi(2) + analytic[(row, col)].im.powi(2)).sqrt(),
                    );
                    // How far the BRA-cell reading (Xᴴ) sits from X — the
                    // maximum over entries, since the two agree wherever both
                    // are zero and a minimum would report a vacuous 0.
                    let mirror = analytic[(row, col)] - analytic[(col, row)].conj();
                    adjoint_separation = adjoint_separation
                        .max((mirror.re * mirror.re + mirror.im * mirror.im).sqrt());
                }
            }
        }
        eprintln!(
            "Berry/CONV-POS gate: worst |i dS/db - X| = {worst:.3e} (largest |X| = {spread:.3e}); \
             X and its bra-cell reading X^H differ by up to {adjoint_separation:.3e}"
        );
        assert!(spread > 1.0e-2, "X vanished — vacuous probe");
        assert!(
            adjoint_separation > 1.0e-3,
            "X is Hermitian here, so the probe could not tell the ket-cell reading from the \
             bra-cell one"
        );
        assert!(
            worst <= 1.0e-8,
            "the Wilson-loop overlap does not differentiate to X: {worst:.3e}"
        );
    }

    /// The polarization itself, on the polar chain: reported with its quantum
    /// and its branch diagnostics, and checked for the one property a
    /// polarization must have — that the quantum reduction is a no-op on a
    /// zero difference.
    #[test]
    fn chain_polarization_is_finite_and_branch_tracked() {
        let prepared = prepare(&lithium_hydride_chain([0.0; 3], 0));
        let polarization = berry_polarization(
            &prepared.images,
            &prepared.ground,
            &prepared.state,
            &prepared.molecule,
            &prepared.ao_position,
            &prepared.aes,
        )
        .expect("Berry polarization");
        eprintln!(
            "the periodic electric-field response Berry [LiH chain, V = {:.2} bohr^3]: phase = {:?} rad, sampled = {:?}, \
             determined = {:?}, P_el = {:?}, P_ion = {:?}, P_AES = {:?}, P = {:?}, quantum along \
             a1 = {:?}, worst link modulus deficit {:.4} (refused below |det M| = {:.2})",
            prepared.volume,
            polarization.phase,
            polarization.sampled,
            polarization.determined,
            polarization.electronic,
            polarization.ionic,
            polarization.atomic_dipole,
            polarization.total,
            polarization.quantum[0],
            polarization.worst_link_deficit,
            MINIMUM_LINK_MODULUS
        );
        assert!(
            polarization.phase[0].abs() <= std::f64::consts::PI,
            "the string phase is not reduced to (-pi, pi]"
        );
        assert!(
            polarization.worst_link_deficit < 0.9,
            "the string could not follow the occupied manifold"
        );
        assert!(
            polarization.sampled[0],
            "the periodic axis carried no string"
        );
        assert!(
            polarization.determined[0],
            "P_x is not determined even though a2 and a3 have no x component"
        );
        for axis in 0..3 {
            assert!(
                polarization.total[axis].is_finite(),
                "the polarization is not finite"
            );
        }
        let quantum_size = dot(polarization.quantum[0], polarization.quantum[0]).sqrt();
        assert!(quantum_size > 1.0e-6, "the polarization quantum vanished");
        let self_difference = polarization.difference(&polarization);
        for axis in 0..3 {
            assert!(
                self_difference[axis].abs() <= 1.0e-14,
                "the quantum reduction moved a zero difference: {self_difference:?}"
            );
        }
    }

    /// GATE (design §6 (iii)): the acoustic sum rule `Σ_κ Z*_κ = 0` for Born
    /// charges from a central difference of the Berry polarization.
    ///
    /// The falsifier matters: an implementation returning only the rigid point
    /// charges satisfies the sum rule EXACTLY in a neutral cell, so the rule
    /// alone certifies nothing. What makes this a test is that the two columns
    /// are individually LARGE and still cancel.
    #[test]
    fn berry_born_charges_satisfy_the_acoustic_sum_rule() {
        let step = 0.02_f64;
        let axis = 0usize;
        let mut columns = Vec::new();
        let mut determined = [true; 3];
        let mut volume = 0.0f64;
        for atom in 0..2 {
            let mut ends = Vec::new();
            for sign in [-1.0f64, 1.0] {
                let mut displacement = [0.0f64; 3];
                displacement[axis] = sign * step;
                let prepared = prepare(&lithium_hydride_chain(displacement, atom));
                volume = prepared.volume;
                ends.push(
                    berry_polarization(
                        &prepared.images,
                        &prepared.ground,
                        &prepared.state,
                        &prepared.molecule,
                        &prepared.ao_position,
                        &prepared.aes,
                    )
                    .expect("Berry polarization"),
                );
            }
            let (column, mask) =
                born_charge_column(&ends[0], &ends[1], step, volume).expect("Born column");
            determined = mask;
            eprintln!(
                "the periodic electric-field response Berry Z* column (atom {atom}, displaced along x): {column:?} e \
                 (determined components {mask:?})"
            );
            columns.push(column);
        }
        let mut residual = 0.0f64;
        let mut magnitude = 0.0f64;
        for component in 0..3 {
            if !determined[component] {
                continue;
            }
            let total: f64 = columns.iter().map(|c| c[component]).sum();
            residual = residual.max(total.abs());
            magnitude = magnitude.max(
                columns
                    .iter()
                    .map(|c| c[component].abs())
                    .fold(0.0, f64::max),
            );
        }
        eprintln!(
            "the periodic electric-field response ASR gate (Berry route, V = {volume:.2} bohr^3, step {step} bohr): \
             |sum_kappa Z*| = {residual:.3e} e over the determined components, largest |Z*| \
             component {magnitude:.4} e"
        );
        assert!(
            magnitude > 0.05,
            "every Born charge is ~0 — the sum rule would hold vacuously"
        );
        assert!(
            residual <= 1.0e-3,
            "the acoustic sum rule is violated by {residual:.3e} e"
        );
    }
}
