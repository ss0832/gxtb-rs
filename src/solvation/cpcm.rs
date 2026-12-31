// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! CPCM electrostatics on a smooth Gaussian cavity (the CPCM-X electrostatic
//! core).
//!
//! The conductor-like polarizable continuum model places apparent surface
//! charges `σ` on a cavity around the molecule and screens them by the
//! conductor factor `f(ε) = (ε − 1)/(ε + 1/2)`:
//!
//! ```text
//! A σ = −f B q,        E = ½ σᵀ B q = −(f/2) qᵀ Bᵀ A⁻¹ B q
//! ```
//!
//! with `A` the segment–segment and `B` the segment–nucleus Coulomb operators
//! and `q` the atomic (Mulliken) charges. Everything downstream — the Fock
//! coupling, the charge-response force chain, the CPSCF kernel — only ever sees
//! the effective atom–atom operator `G = −f Bᵀ A⁻¹ B`, which has exactly the
//! quadratic form ALPB's operator has, so the whole solvation derivative stack
//! is shared rather than duplicated.
//!
//! # Why the cavity is SWIG and not the classical tessellation
//!
//! The classical COSMO cavity (fixed tesserae, points switched off when buried)
//! is DISCONTINUOUS: a surface point appearing or disappearing as atoms move
//! steps the energy, and no analytic gradient exists at the step. This module
//! needs analytic gradients and a Hessian, so it uses the Switching/Gaussian
//! formulation (Lange and Herbert, *J. Chem. Phys.* **133**, 244111 (2010)):
//! each Lebedev point carries a spherical Gaussian instead of a point charge,
//! and a `C²` switching function `F_k ∈ [0, 1]` grades each point's exposure.
//! The switching enters through the SELF-interaction, `A_kk = ζ_k√(2/π)/F_k`:
//! as a point buries, its self-energy diverges and its charge goes to zero
//! SMOOTHLY. The Gaussian smearing also keeps `A` finite when points of two
//! different atoms approach each other at a cavity seam — with point charges
//! the classical `1/r` blows up exactly where interlocking spheres put points.
//!
//! # The gradient needs no `dA⁻¹`, but every higher order does
//!
//! `E = min_σ [σᵀAσ/(2f) + σᵀBq]` is VARIATIONAL in `σ`, so at the solved `σ`
//! the FIRST geometry derivative is simply
//!
//! ```text
//! dE/dR = σᵀ(dA/dR)σ/(2f) + σᵀ(dB/dR)q
//! ```
//!
//! — contractions of explicit derivative kernels, no derivative of the inverse.
//! Same-owner point pairs contribute nothing (they move rigidly together), and
//! a point's interaction with its OWN nucleus is at the fixed distance `R_i`,
//! so it too drops out; both exclusions are exact, not approximations.
//!
//! Variationality buys the FIRST order and nothing beyond it: `d²E/dR²` and
//! every higher order genuinely carry `d²(A⁻¹)/dR²` and the mixed
//! `dA/dR · dB/dR`, which is why the CPCM `F_R` row and the frozen-`P` block
//! were finite differences until now. The fix (design §11b, review item the Jet-valued CPCM-X charges) is
//! to solve the linear system **in Jet arithmetic**: the whole cavity, `A` and
//! `B` are `<T: Scalar>` value paths here, and
//! [`JetLinearSolve`] turns
//! `A(λ)σ(λ) = −f B(λ)q` into one LU of the value matrix plus a back-solve per
//! multi-index. The degree-0 coefficient of `σ` is the production dense
//! Cholesky solution, passed through verbatim, so the VALUE of every consumer
//! is bit-identical to what it was before this module grew derivatives.
//!
//! # Smoothness, and why nothing here is smoothed further
//!
//! The quintic switching cubic is `C²` and no more: `s(t) = 10t³ − 15t⁴ + 6t⁵`
//! has `s'''(0) = 60`, so the THIRD derivative jumps at each switching-band
//! edge `d = R_j ∓ w`. That is a property of the model, not of this code, and
//! design §1.2 forbids widening the switch to make a gate pass (it would move the
//! energy). The gates in `crate::jet::cpcm_slice` therefore carry an END
//! MARGIN: every (cavity point, neighbour) distance sits at least `5h` from
//! both band edges, `h` being the largest step any stencil takes, and the
//! measured margin is printed.
//!
//! # What of CPCM-X this is, and is not
//!
//! CPCM-X (Stahn, Ehlert and Grimme) is CPCM electrostatics at the conductor
//! limit PLUS a COSMO-RS-style restoring free energy and an SMD/CDS term.
//! This module is the electrostatic core with full analytic derivatives; the
//! restoring free energy lives in [`crate::solvation::cosmors`] (geometry
//! chain) and [`crate::solvation::restoring_charge`] (charge chain), the
//! SMD/CDS term in `smd` / `smd_complete`, and [`crate::solvation::cpcmx`]
//! assembles the full model in its two modes. Used ALONE (`--cpcmx eps:VALUE`,
//! or `--cpcmx-mode electrostatic`), the core's absolute solvation free
//! energies are systematically incomplete — trends across geometries of one
//! solute are then the meaningful output.

use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Mat, Par, Side};

use crate::formula::special::{GAUSSIAN_ERF_SERIES, GAUSSIAN_ERF_SERIES_LIMIT};
use crate::error::{GxtbError, Result};
use crate::jet::linear::{JetLinearSolve, JetValueFactorization};
use crate::jet::seed::{Direction, seed};
use crate::jet::{Jet, LhsOps, Scalar};

mod active_variables;

/// COSMO cavity scaling on the van-der-Waals radii (the standard 1.2).
pub const CAVITY_RADIUS_SCALE: f64 = 1.2;

/// Per-grid Gaussian width constants, CALIBRATED so the discretized cavity
/// reproduces the exact conductor capacity of a sphere: `ζ` is the root of
/// `1ᵀA(ζ)⁻¹1 = 1` on the unit sphere (bisection to 1e-12; the `zeta_probe`
/// test regenerates these).
///
/// Why calibrated rather than transcribed: the SWIG constant is quoted for
/// weights normalized to `4π`, ours sum to 1, and the conversion is exactly
/// what the calibration finds for the positive-weight grids — `4.9/sqrt(4π) =
/// 1.3823`, against 1.38255 (110) and 1.38367 (302) measured. The 230-point
/// grid carries NEGATIVE Lebedev weights, `|w|` distorts its widths, and its
/// constant lands elsewhere (1.7462) — a value no transcription would have
/// produced. Calibration also turns the Born ion into an EXACT identity at
/// every radius (the whole problem scales linearly with `R`), which the gate
/// exploits.
fn zeta_constant(grid_size: usize) -> Result<f64> {
    match grid_size {
        110 => Ok(1.382549567480),
        230 => Ok(1.746154412581),
        302 => Ok(1.383669560482),
        other => Err(GxtbError::InvalidInput(format!(
            "CPCM: no calibrated cavity constant for a {other}-point grid; available sizes \
             are {:?} (run the zeta_probe test to calibrate a new one)",
            crate::solvation::lebedev::AVAILABLE_GRID_SIZES
        ))),
    }
}

/// Switching half-width (bohr) around each neighbour sphere.
pub const SWITCH_HALF_WIDTH: f64 = 0.3;

/// Points with a switching factor below this are dropped. Their surface charge
/// vanishes with `F_k` as they bury, so at this threshold they carry ~1e-10 of
/// a charge and their removal moves nothing at double precision — while
/// KEEPING them would put a ~1e10 diagonal into `A` for no information.
const MIN_SWITCH: f64 = 1.0e-10;

/// Conductor screening `f(ε) = (ε − 1)/(ε + ½)`.
pub fn conductor_factor(dielectric: f64) -> f64 {
    (dielectric - 1.0) / (dielectric + 0.5)
}

// ---------------------------------------------------------------------------
// `f64`-only pieces of the generic bodies (design §1.2 `LhsOps` trap): NON-generic
// `#[inline(always)]` helpers in the EXACT operation order of the pre-the Jet-valued CPCM-X charges
// bodies, which `mod legacy` pins bit for bit. Inside a scope carrying
// `where f64: LhsOps<T>` an `f64 * f64` resolves against the param-env
// candidate and fails to compile, so every constant-only sub-expression is
// hoisted out here rather than re-associated.
// ---------------------------------------------------------------------------

/// `radius * direction[axis]` — the Lebedev offset of a surface point from its
/// owner's centre (both factors are geometry-independent).
#[inline(always)]
fn scaled_direction(radius: f64, direction: f64) -> f64 {
    radius * direction
}

/// `ζ / (R |w|^½)` — the per-point Gaussian width. The `|w|` is the 230-point
/// grid's NEGATIVE Lebedev weight made into a length scale (see
/// [`zeta_constant`]); it is an f64 table entry, never a `T`.
#[inline(always)]
fn point_zeta(zeta: f64, radius: f64, weight: f64) -> f64 {
    zeta / (radius * weight.abs().sqrt())
}

/// `R_j − w`: the inner edge of a neighbour's switching band.
#[inline(always)]
fn switch_inner_edge(radius: f64) -> f64 {
    radius - SWITCH_HALF_WIDTH
}

/// `2w`: the width of the switching band.
#[inline(always)]
fn switch_band_width() -> f64 {
    2.0 * SWITCH_HALF_WIDTH
}

/// `ζ_k √(2/π)` — the numerator of the regularized self-interaction
/// `A_kk = ζ_k√(2/π)/F_k`.
#[inline(always)]
fn self_interaction_numerator(zeta: f64) -> f64 {
    zeta * (2.0 / std::f64::consts::PI).sqrt()
}

/// `2ζ/√π` — the `d → 0` limit of `erf(ζd)/d`.
#[inline(always)]
fn coincident_gaussian_limit(zeta: f64) -> f64 {
    zeta * 2.0 / std::f64::consts::PI.sqrt()
}

/// `½ q_A` — the `½` of the quadratic form, applied to the charge first (the
/// same shape `solvation::gb` uses, so the two energies associate alike).
///
/// `#[cfg(test)]` for exactly as long as its only callers are: see
/// [`fixed_charge_atom_block`].
#[inline(always)]
fn half(charge: f64) -> f64 {
    0.5 * charge
}

/// One kept cavity point, generic over the scalar its geometry was seeded in
/// (`f64` for production, a [`Jet`] when the cavity carries derivatives).
///
/// `owner` and `zeta` are NOT `T`: a point rides rigidly on its owner, and its
/// Gaussian width is built from the element radius and the Lebedev weight
/// alone, both geometry-independent.
#[derive(Clone, Debug)]
struct CavityPointT<T> {
    /// Atom this point rides on (it moves rigidly with it).
    owner: usize,
    position: [T; 3],
    /// Gaussian exponent parameter (1/bohr).
    zeta: f64,
    /// Switching factor `F_k` in `(MIN_SWITCH, 1]`.
    switch: T,
}

/// The production (`f64`) cavity point.
type CavityPoint = CavityPointT<f64>;

/// The geometry-only CPCM data: the effective atom–atom operator, plus
/// diagnostics.
#[derive(Clone, Debug)]
pub struct CpcmState {
    /// `G = −f Bᵀ A⁻¹ B` (Eh/e²), symmetric. `E = ½qᵀGq`, `∂E/∂q = Gq` —
    /// the same quadratic contract as the ALPB operator, which is what lets
    /// the Fock coupling and the CPSCF kernel be shared.
    pub operator: Vec<Vec<f64>>,
    /// Number of cavity points kept (diagnostic).
    pub cavity_points: usize,
    /// Solvent dielectric constant the operator was screened with.
    pub dielectric: f64,
}

/// Quintic smoothstep: `0 → 1` over `[0, 1]` with zero first AND second
/// derivatives at both ends — the cavity must be `C²` because the Hessian
/// row differentiates the gradient.
///
/// It is `C²` and NOT more: `s'''(0⁺) = 60` against `0` below, so a stencil
/// that straddles `t = 0` or `t = 1` mis-measures the third and fourth
/// derivatives. The gates keep an end margin instead of widening the switch.
fn smoothstep<T: Scalar>(t: T) -> T
where
    f64: LhsOps<T>,
{
    if t.value() <= 0.0 {
        T::from_f64(0.0)
    } else if t.value() >= 1.0 {
        T::from_f64(1.0)
    } else {
        t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
    }
}

fn smoothstep_derivative(t: f64) -> f64 {
    if t <= 0.0 || t >= 1.0 {
        0.0
    } else {
        30.0 * t * t * (1.0 - t) * (1.0 - t)
    }
}

/// The elementwise switch of a point at distance `d` from a neighbour sphere of
/// radius `radius`: 0 well inside, 1 well outside.
fn element_switch<T: Scalar>(d: T, radius: f64) -> T
where
    f64: LhsOps<T>,
{
    smoothstep((d - switch_inner_edge(radius)) / switch_band_width())
}

fn element_switch_derivative(d: f64, radius: f64) -> f64 {
    smoothstep_derivative((d - (radius - SWITCH_HALF_WIDTH)) / (2.0 * SWITCH_HALF_WIDTH))
        / (2.0 * SWITCH_HALF_WIDTH)
}

/// Build the kept cavity points for the geometry.
///
/// The radii are `f64`: they come from the element table, not from the
/// geometry. Only the point positions and the switching factors carry `T`.
fn build_cavity<T: Scalar>(
    positions: &[[T; 3]],
    radii: &[f64],
    grid_size: usize,
) -> Result<Vec<CavityPointT<T>>>
where
    f64: LhsOps<T>,
{
    // design §12 (CPCM-X performance). This scope's CALL COUNT is the load-immune
    // number that prices the CPCM-X redundancy: the cavity is a pure function
    // of (positions, radii, grid_size), so every call beyond the first per
    // geometry is repeated work. `conductor_surface_jet` alone builds it
    // twice, and `cpcmx::fixed_gradient` calls that once PER ATOM.
    let _scope = crate::profiler::profile_scope("solvation.cpcm.build_cavity");
    let zeta = zeta_constant(grid_size)?;
    let grid = crate::solvation::lebedev::lebedev_grid(grid_size).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "CPCM: no Lebedev grid of {grid_size} points; available sizes are {:?}",
            crate::solvation::lebedev::AVAILABLE_GRID_SIZES
        ))
    })?;
    let mut points = Vec::new();
    for (owner, (&center, &radius)) in positions.iter().zip(radii.iter()).enumerate() {
        for (direction, weight) in grid.0.iter().zip(grid.1.iter()) {
            let position = [
                center[0] + scaled_direction(radius, direction[0]),
                center[1] + scaled_direction(radius, direction[1]),
                center[2] + scaled_direction(radius, direction[2]),
            ];
            let mut switch = T::from_f64(1.0);
            for (other, (&other_center, &other_radius)) in
                positions.iter().zip(radii.iter()).enumerate()
            {
                if other == owner {
                    continue;
                }
                let d = distance(position, other_center);
                switch *= element_switch(d, other_radius);
                if switch.value() <= MIN_SWITCH {
                    break;
                }
            }
            if switch.value() <= MIN_SWITCH {
                continue;
            }
            points.push(CavityPointT {
                owner,
                position,
                // |w|: the 230-point grid carries NEGATIVE Lebedev weights, and
                // the width is a length scale from the segment's share of the
                // sphere, not a signed quadrature weight.
                zeta: point_zeta(zeta, radius, *weight),
                switch,
            });
        }
    }
    if points.is_empty() {
        return Err(GxtbError::InvalidInput(
            "CPCM: the cavity has no exposed surface points".to_string(),
        ));
    }
    Ok(points)
}

fn squared_distance<T: Scalar>(a: [T; 3], b: [T; 3]) -> T
where
    f64: LhsOps<T>,
{
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn distance<T: Scalar>(a: [T; 3], b: [T; 3]) -> T
where
    f64: LhsOps<T>,
{
    squared_distance(a, b).sqrt()
}

/// Gaussian Coulomb interaction in squared distance. Expanding in r²
/// retains the finite Cartesian derivatives of all terms at contact.
fn gaussian_coulomb<T: Scalar>(zeta: f64, r2: T) -> T
where
    f64: LhsOps<T>,
{
    let x = r2 * zeta.powi(2);
    if x.value() < GAUSSIAN_ERF_SERIES_LIMIT {
        let polynomial = GAUSSIAN_ERF_SERIES
            .iter()
            .rev()
            .fold(T::from_f64(0.0), |sum, &coefficient| sum * x + coefficient);
        return coincident_gaussian_limit(zeta) * polynomial;
    }
    let d = r2.sqrt();
    erf(zeta * d) / d
}

/// Radial derivative and its Cartesian normalization. Near contact evaluate
/// the regular coefficient multiplying the displacement directly.
fn gaussian_radial_gradient(zeta: f64, d: f64) -> (f64, f64) {
    let x = (zeta * d).powi(2);
    if x < GAUSSIAN_ERF_SERIES_LIMIT {
        let slope = GAUSSIAN_ERF_SERIES
            .iter()
            .enumerate()
            .skip(1)
            .rev()
            .fold(0.0, |sum, (power, &coefficient)| {
                sum * x + power as f64 * coefficient
            });
        return (
            2.0 * coincident_gaussian_limit(zeta) * zeta.powi(2) * slope,
            1.0,
        );
    }
    let two_over_sqrt_pi = 2.0 / std::f64::consts::PI.sqrt();
    (
        two_over_sqrt_pi * zeta * (-zeta * zeta * d * d).exp() / d - erf(zeta * d) / (d * d),
        d,
    )
}

/// Double-precision error function (W. J. Cody's rational approximations).
///
/// `std` has no `f64::erf`, and the quick Abramowitz–Stegun formulas are NOT
/// good enough here — their ~1e-7 error would land directly in the Hessian
/// gates. Cody's three-region rational fit is accurate to ~1e-15 below
/// `x = 4` (where the kernels live) and ~3e-13 in the asymptotic tail, where
/// `erf` is 1 to eight digits and the kernel no longer cares; the test pins
/// both regions.
///
/// Genericized over [`Scalar`] rather than routed through
/// [`Scalar::erf`](crate::jet::Scalar::erf): the crate's `formula::special::erf`
/// is a DIFFERENT (Cephes) rational fit, so calling it here would move the
/// CPCM energy in the last bits. Differentiating Cody's fit through a Jet costs
/// accuracy only at the size of the fit error's own derivative (~1e-15 per
/// order), and both sides of every gate use the same fit, so it cancels.
fn erf<T: Scalar>(x: T) -> T
where
    f64: LhsOps<T>,
{
    let ax = x.abs();
    let result = if ax.value() < 0.5 {
        let t = x * x;
        let top = x
            * (((-0.356098437018154e-1 * t + 0.699638348861914e1) * t + 0.219792616182942e2) * t
                + 0.242667955230532e3);
        let bottom =
            ((t + 0.150827976304078e2) * t + 0.911649054045149e2) * t + 0.215058875869861e3;
        return top / bottom;
    } else if ax.value() < 4.0 {
        let top = ((((((-0.136864857382717e-6 * ax + 0.564195517478974e0) * ax
            + 0.721175825088309e1)
            * ax
            + 0.431622272220567e2)
            * ax
            + 0.152989285046940e3)
            * ax
            + 0.339320816734344e3)
            * ax
            + 0.451918953711873e3)
            * ax
            + 0.300459261020162e3;
        let bottom = ((((((ax + 0.127827273196294e2) * ax + 0.770001529352295e2) * ax
            + 0.277585444743988e3)
            * ax
            + 0.638980264465631e3)
            * ax
            + 0.931354094850610e3)
            * ax
            + 0.790950925327898e3)
            * ax
            + 0.300459260956983e3;
        1.0 - (-ax * ax).exp() * top / bottom
    } else {
        let t = 1.0 / (ax * ax);
        let top = ((0.223192459734185e-1 * t + 0.278661308609648e0) * t + 0.226956593539687e0) * t
            + 0.494730910623251e-1;
        let bottom =
            ((t + 0.198733201817135e1) * t + 0.105167510706793e1) * t + 0.191308926107830e0;
        1.0 - (-ax * ax).exp() * (0.564189583547756e0 - t * top / bottom) / ax
    };
    if x.value() < 0.0 { -result } else { result }
}

/// Cavity radii for the atoms: scaled van-der-Waals radii from the shared
/// solvation table.
fn cavity_radii(model: &crate::solvation::AlpbModel, atomic_numbers: &[u8]) -> Result<Vec<f64>> {
    atomic_numbers
        .iter()
        .map(|&z| Ok(CAVITY_RADIUS_SCALE * model.vdw_radius_of(z)?))
        .collect()
}

/// Assemble `A` for a cavity, row-major.
///
/// A `Vec<Vec<T>>` rather than a `faer::Mat`, because the Jet instantiation is
/// what [`JetLinearSolve`] consumes and faer is `f64`-only; the production path
/// copies the rows into a `Mat` for the Cholesky. The operation ORDER is the
/// pre-the Jet-valued CPCM-X charges one, so the `f64` instantiation is bit-identical (`mod legacy`).
fn cavity_operator<T: Scalar>(points: &[CavityPointT<T>]) -> Vec<Vec<T>>
where
    f64: LhsOps<T>,
{
    let n = points.len();
    let mut a = vec![vec![T::from_f64(0.0); n]; n];
    for k in 0..n {
        a[k][k] = self_interaction_numerator(points[k].zeta) / points[k].switch;
        for l in (k + 1)..n {
            let value = cavity_pair_entry(&points[k], &points[l]);
            a[k][l] = value;
            a[l][k] = value;
        }
    }
    a
}

/// The off-diagonal entry `A_kl = erf(ζ_kl d_kl)/d_kl` of the cavity operator
/// — the one expression every builder of `A` evaluates (the `f64` production
/// operator, the Jet operator, and [`JetCavityBase`], whose reuse is sound
/// only because it evaluates exactly this).
#[inline]
fn cavity_pair_entry<T: Scalar>(k: &CavityPointT<T>, l: &CavityPointT<T>) -> T
where
    f64: LhsOps<T>,
{
    let combined = combined_zeta(k.zeta, l.zeta);
    gaussian_coulomb(combined, squared_distance(k.position, l.position))
}

/// The seed-independent entries of the Jet cavity operator, for callers that
/// evaluate the SAME base geometry under many different seeds (design §12 (CPCM-X performance):
/// the CPCM-X frozen Hessian seeds two atoms per evaluation and repeats that
/// `nat(nat+1)/2` times).
///
/// # Why reusing these is bit-identical, by construction
/// An off-diagonal entry is [`cavity_pair_entry`] of its two points, i.e. a
/// pure function of the two point positions (Jets) and widths (`f64`). A point
/// owned by an UNSEEDED atom carries exactly the position Jet the base cavity
/// below carries — the same `J::constant(row) + offset`, bit for bit — so an
/// entry between two such points is the very Jet this base computed, down to
/// the sign of every zero. The base stores its VALUE only, and only when that
/// Jet is exactly `J::constant(value)` (every derivative coefficient `+0.0`,
/// the value finite); every other entry is left to the caller to compute.
/// Whether a point matches is decided per call, by comparing its width and
/// every Taylor coefficient of its position with the base's, with `to_bits`
/// — nothing is assumed about which atoms a caller seeded.
///
/// The diagonal depends on the point's switching factor, which reads every
/// atom's position, and is always computed.
pub(crate) struct JetCavityBase<const D: usize, const ORDER: usize, const N: usize> {
    points: Vec<CavityPointT<Jet<D, ORDER, N>>>,
    radii: Vec<f64>,
    grid_size: usize,
    /// `values[k * n + l]` for `k < l`: the entry's value when its base Jet
    /// is exactly a constant, `NaN` (never a legal entry) otherwise.
    values: Vec<f64>,
}

impl<const D: usize, const ORDER: usize, const N: usize> JetCavityBase<D, ORDER, N> {
    /// The base cavity of the UNSEEDED geometry (every position a
    /// `Jet::constant`) and the constant entries of its operator.
    pub(crate) fn build(
        model: &crate::solvation::AlpbModel,
        positions: &[[f64; 3]],
        atomic_numbers: &[u8],
        grid_size: usize,
    ) -> Result<Self> {
        let _scope = crate::profiler::profile_scope("solvation.cpcm.jet_cavity_base");
        let radii = cavity_radii(model, atomic_numbers)?;
        let constant: Vec<[Jet<D, ORDER, N>; 3]> = positions
            .iter()
            .map(|row| row.map(Jet::<D, ORDER, N>::constant))
            .collect();
        let points = build_cavity(&constant, &radii, grid_size)?;
        let n = points.len();
        let mut values = vec![f64::NAN; n * n];
        for k in 0..n {
            for l in (k + 1)..n {
                let entry = cavity_pair_entry(&points[k], &points[l]);
                let coefficients = entry.taylor_coefficients();
                if coefficients[0].is_finite()
                    && coefficients[1..].iter().all(|value| value.to_bits() == 0)
                {
                    values[k * n + l] = coefficients[0];
                }
            }
        }
        Ok(Self {
            points,
            radii,
            grid_size,
            values,
        })
    }

    /// The number of kept points of the base cavity (`n`).
    pub(crate) fn cavity_points(&self) -> usize {
        self.points.len()
    }

    /// The base cavity's segments as the conductor surface reports them:
    /// `(owner, centre (bohr), area (bohr²))` per kept point, from the same
    /// expressions `conductor_surface_jet` uses.
    pub(crate) fn surface(&self) -> Result<Vec<(usize, [Jet<D, ORDER, N>; 3], Jet<D, ORDER, N>)>> {
        let zeta = zeta_constant(self.grid_size)?;
        Ok(self
            .points
            .iter()
            .map(|point| {
                (
                    point.owner,
                    point.position,
                    segment_area(point, zeta, &self.radii),
                )
            })
            .collect())
    }

    /// Per point of `points`, whether its width and position are the base's
    /// bit for bit (all `false` when the cavities do not correspond).
    fn matching_points(
        &self,
        points: &[CavityPointT<Jet<D, ORDER, N>>],
        radii: &[f64],
        grid_size: usize,
    ) -> Vec<bool> {
        let same_frame = points.len() == self.points.len()
            && grid_size == self.grid_size
            && radii.len() == self.radii.len()
            && radii
                .iter()
                .zip(self.radii.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits());
        if !same_frame {
            return vec![false; points.len()];
        }
        let same_jet = |x: &Jet<D, ORDER, N>, y: &Jet<D, ORDER, N>| {
            x.taylor_coefficients()
                .iter()
                .zip(y.taylor_coefficients().iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        };
        points
            .iter()
            .zip(self.points.iter())
            .map(|(point, base)| {
                point.owner == base.owner
                    && point.zeta.to_bits() == base.zeta.to_bits()
                    && (0..3).all(|axis| same_jet(&point.position[axis], &base.position[axis]))
            })
            .collect()
    }

    /// The Jet cavity operator of `points` (the [`cavity_operator`] of them,
    /// bit for bit), taking every entry between two base-matching points
    /// from the base instead of evaluating it.
    fn operator(
        &self,
        points: &[CavityPointT<Jet<D, ORDER, N>>],
        radii: &[f64],
        grid_size: usize,
    ) -> Vec<Vec<Jet<D, ORDER, N>>> {
        let matching = self.matching_points(points, radii, grid_size);
        let n = points.len();
        let mut a = vec![vec![Jet::<D, ORDER, N>::constant(0.0); n]; n];
        for k in 0..n {
            a[k][k] = self_interaction_numerator(points[k].zeta) / points[k].switch;
            for l in (k + 1)..n {
                let reused = if matching[k] && matching[l] {
                    let value = self.values[k * n + l];
                    value
                        .is_finite()
                        .then(|| Jet::<D, ORDER, N>::constant(value))
                } else {
                    None
                };
                let value = match reused {
                    Some(value) => value,
                    None => cavity_pair_entry(&points[k], &points[l]),
                };
                a[k][l] = value;
                a[l][k] = value;
            }
        }
        a
    }
}

/// Assemble `B` (cavity point × nucleus), row-major `n × nat`.
fn surface_nucleus_matrix<T: Scalar>(
    points: &[CavityPointT<T>],
    positions: &[[T; 3]],
) -> Vec<Vec<T>>
where
    f64: LhsOps<T>,
{
    points
        .iter()
        .map(|point| {
            positions
                .iter()
                .map(|&center| gaussian_coulomb(point.zeta, squared_distance(point.position, center)))
                .collect()
        })
        .collect()
}

fn combined_zeta(zeta_k: f64, zeta_l: f64) -> f64 {
    zeta_k * zeta_l / (zeta_k * zeta_k + zeta_l * zeta_l).sqrt()
}

/// The `f64` cavity operator as a dense `faer` matrix (the Cholesky's input).
fn dense_cavity_operator(points: &[CavityPoint]) -> Mat<f64> {
    let _scope = crate::profiler::profile_scope("solvation.cpcm.dense_operator");
    let rows = cavity_operator(points);
    let n = rows.len();
    let mut a = Mat::<f64>::zeros(n, n);
    for (k, row) in rows.iter().enumerate() {
        for (l, value) in row.iter().enumerate() {
            a[(k, l)] = *value;
        }
    }
    a
}

/// Build the CPCM state: cavity, `A`, `B`, one Cholesky solve, and the
/// effective operator `G = −f Bᵀ A⁻¹ B`.
/// Everything [`conductor_response`] and [`build_state`] need from a geometry:
/// the cavity, `B`, and `X = A⁻¹B` — ONE cavity build, ONE dense operator,
/// ONE Cholesky.
///
/// design §12 (CPCM-X performance). `cpcmx::build_state` calls both entry points with the SAME
/// four arguments, and each used to compute all of this independently, so a
/// CPCM-X state build factorized the same `n×n` matrix TWICE. The two differ
/// only in what they FORM from `X`: the response keeps `−X` as the
/// charge-to-sigma map, the state contracts it to `G = −f BᵀX`.
struct ConductorCore {
    points: Vec<CavityPoint>,
    radii: Vec<f64>,
    /// `B` as rows, `[segment][atom]`.
    b_rows: Vec<Vec<f64>>,
    /// `X = A⁻¹B`, `n × nat`.
    x: Mat<f64>,
}

/// The shared cavity/factorization step.
///
/// Every operation is in the ORDER both entry points used, which is what
/// makes the fusion bit-identical rather than merely close: `f64` addition is
/// not associative, so the guarantee comes from not reassociating anything.
/// `tests/cpcmx_shared_factorization.rs` is the arbiter.
fn conductor_core(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    grid_size: usize,
) -> Result<ConductorCore> {
    let _scope = crate::profiler::profile_scope("solvation.cpcm.conductor_core");
    let radii = cavity_radii(model, atomic_numbers)?;
    let points = build_cavity(positions, &radii, grid_size)?;
    let a = dense_cavity_operator(&points);
    let b_rows = surface_nucleus_matrix(&points, positions);
    let x = solve_conductor_operator(&a, &b_rows, positions.len())?;
    Ok(ConductorCore {
        points,
        radii,
        b_rows,
        x,
    })
}

/// Solve the raw cavity equations before forming the reaction operator.
fn solve_conductor_operator(a: &Mat<f64>, b_rows: &[Vec<f64>], nat: usize) -> Result<Mat<f64>> {
    let n = a.nrows();
    let mut x = Mat::<f64>::zeros(n, nat);
    for (k, row) in b_rows.iter().enumerate() {
        for (atom, value) in row.iter().enumerate() {
            x[(k, atom)] = *value;
        }
    }

    // A is symmetric positive definite (Gaussian Coulomb energies with the
    // regularized diagonal), so LLT both solves and CHECKS that: a cavity so
    // degenerate that A loses definiteness is reported, not silently inverted.
    let llt = a.llt(Side::Lower).map_err(|err| {
        GxtbError::InvalidInput(format!(
            "CPCM: the cavity operator lost positive definiteness ({err:?}); the cavity is \
             degenerate (two atoms nearly coincide?)"
        ))
    })?;
    let lower = llt.L();
    solve_lower_triangular_in_place(lower, x.as_mut(), Par::rayon(0));
    solve_upper_triangular_in_place(lower.transpose(), x.as_mut(), Par::rayon(0));

    Ok(x)
}

/// `G = −f BᵀX`, symmetrized against round-off (it is symmetric exactly).
///
/// `b_rows[k][i]` holds exactly the `f64` the old `Mat` copy `b[(k, i)]` did,
/// and `k` still ascends, so the sum is the same additions in the same order.
fn effective_operator(core: &ConductorCore, dielectric: f64, nat: usize) -> CpcmState {
    let f = conductor_factor(dielectric);
    let n = core.points.len();
    let mut operator = vec![vec![0.0f64; nat]; nat];
    for i in 0..nat {
        for j in 0..nat {
            let mut sum = 0.0;
            for k in 0..n {
                sum += core.b_rows[k][i] * core.x[(k, j)];
            }
            operator[i][j] = -f * sum;
        }
    }
    for i in 0..nat {
        for j in (i + 1)..nat {
            let mean = 0.5 * (operator[i][j] + operator[j][i]);
            operator[i][j] = mean;
            operator[j][i] = mean;
        }
    }

    CpcmState {
        operator,
        cavity_points: n,
        dielectric,
    }
}

/// `sigma = −X` plus the segment geometry. Consumes the core, since `b_rows`
/// becomes `potential_from_charge` without a copy.
fn conductor_response_from_core(
    core: ConductorCore,
    grid_size: usize,
    nat: usize,
) -> Result<ConductorResponse> {
    let zeta = zeta_constant(grid_size)?;
    let n = core.points.len();

    let mut sigma_from_charge = vec![vec![0.0f64; nat]; n];
    for (k, row) in sigma_from_charge.iter_mut().enumerate() {
        for (atom, element) in row.iter_mut().enumerate() {
            *element = -core.x[(k, atom)];
        }
    }

    let mut owners = Vec::with_capacity(n);
    let mut centres = Vec::with_capacity(n);
    let mut areas = Vec::with_capacity(n);
    for point in &core.points {
        owners.push(point.owner);
        centres.push(point.position);
        areas.push(point.switch * segment_area_constant(zeta, point.zeta, core.radii[point.owner]));
    }

    Ok(ConductorResponse {
        owners,
        positions: centres,
        areas,
        sigma_from_charge,
        potential_from_charge: core.b_rows,
    })
}

/// Build the CPCM state: cavity, `A`, `B`, one Cholesky solve, and the
/// effective operator `G = −f Bᵀ A⁻¹ B`.
pub fn build_state(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    grid_size: usize,
) -> Result<CpcmState> {
    let _scope = crate::profiler::profile_scope("solvation.cpcm.build_state");
    let core = conductor_core(model, positions, atomic_numbers, grid_size)?;
    Ok(effective_operator(
        &core,
        model.dielectric_constant,
        positions.len(),
    ))
}

/// BOTH outputs from ONE cavity, ONE dense operator and ONE Cholesky.
///
/// This is what `cpcmx::build_state` calls. Calling [`conductor_response`] and
/// [`build_state`] in sequence instead computes the identical core twice; the
/// values are the same either way (`tests/cpcmx_shared_factorization.rs`
/// compares every element with `f64::to_bits`), so the only difference is the
/// second `O(n³)` factorization.
pub fn conductor_response_and_state(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    grid_size: usize,
) -> Result<(ConductorResponse, CpcmState)> {
    let _scope = crate::profiler::profile_scope("solvation.cpcm.response_and_state");
    let core = conductor_core(model, positions, atomic_numbers, grid_size)?;
    let nat = positions.len();
    // The operator first: it borrows the core, the response consumes it.
    let state = effective_operator(&core, model.dielectric_constant, nat);
    let response = conductor_response_from_core(core, grid_size, nat)?;
    Ok((response, state))
}

/// The production apparent surface charge `σ` of `A σ = −f B q`, by the dense
/// Cholesky solve.
///
/// Factored out of [`gradient`] so that the Jet route can hand exactly this
/// vector to [`JetLinearSolve`] as the degree-0 coefficient — that is what
/// keeps every CPCM VALUE bit-identical while the higher coefficients come
/// from the Jet recursion.
fn dense_surface_charge(
    points: &[CavityPoint],
    positions: &[[f64; 3]],
    charges: &[f64],
    f: f64,
    context: &str,
) -> Result<Vec<f64>> {
    let n = points.len();
    let a = dense_cavity_operator(points);
    let mut sigma = Mat::<f64>::zeros(n, 1);
    for (k, point) in points.iter().enumerate() {
        let mut sum = 0.0;
        for (atom, &center) in positions.iter().enumerate() {
            sum += gaussian_coulomb(point.zeta, squared_distance(point.position, center)) * charges[atom];
        }
        sigma[(k, 0)] = -f * sum;
    }
    let llt = a.llt(Side::Lower).map_err(|err| {
        GxtbError::InvalidInput(format!("{context}: cavity operator not SPD ({err:?})"))
    })?;
    let lower = llt.L();
    solve_lower_triangular_in_place(lower, sigma.as_mut(), Par::rayon(0));
    solve_upper_triangular_in_place(lower.transpose(), sigma.as_mut(), Par::rayon(0));
    Ok((0..n).map(|k| sigma[(k, 0)]).collect())
}

/// The geometry gradient of the CPCM energy at FIXED charges (Eh/bohr).
///
/// Uses the variational identity from the module docs: solve for `σ` once,
/// then contract the explicit `dA` and `dB` kernels. The `dA_kk` diagonal term
/// carries the switching-function derivatives — the only place the cavity's
/// smoothness machinery enters the force.
pub fn gradient(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    grid_size: usize,
) -> Result<Vec<[f64; 3]>> {
    let _scope = crate::profiler::profile_scope("solvation.cpcm.gradient");
    if positions.len() != atomic_numbers.len() || positions.len() != charges.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "CPCM gradient".into(),
            expected: format!("{} atomic numbers and charges", positions.len()),
            actual: format!("{} atomic numbers and {} charges", atomic_numbers.len(), charges.len()),
        });
    }
    let radii = cavity_radii(model, atomic_numbers)?;
    let points = build_cavity(positions, &radii, grid_size)?;
    let n = points.len();
    let nat = positions.len();
    let f = conductor_factor(model.dielectric_constant);

    if f == 0.0 {
        return Ok(vec![[0.0; 3]; nat]);
    }
    let sigma = dense_surface_charge(&points, positions, charges, f, "CPCM gradient")?;

    let mut grad = vec![[0.0f64; 3]; nat];
    let half_inv_f = 0.5 / f;

    // (a) off-diagonal A: only cross-owner pairs move relative to each other.
    for k in 0..n {
        for l in (k + 1)..n {
            if points[k].owner == points[l].owner {
                continue;
            }
            let d = distance(points[k].position, points[l].position);
            let combined = combined_zeta(points[k].zeta, points[l].zeta);
            // σᵀ dA σ /(2f): the pair (k,l) appears twice in the quadratic
            // form, cancelling the ½.
            let (radial, norm) = gaussian_radial_gradient(combined, d);
            let scale = 2.0 * half_inv_f * sigma[k] * sigma[l] * radial;
            for axis in 0..3 {
                let step = scale * (points[k].position[axis] - points[l].position[axis]) / norm;
                grad[points[k].owner][axis] += step;
                grad[points[l].owner][axis] -= step;
            }
        }
    }

    // (b) diagonal A: dA_kk = −(ζ_k√(2/π)/F_k²)·dF_k, with dF_k from the
    // element switches against every OTHER atom.
    for (k, point) in points.iter().enumerate() {
        let self_scale = half_inv_f
            * sigma[k]
            * sigma[k]
            * (-point.zeta * (2.0 / std::f64::consts::PI).sqrt() / (point.switch * point.switch));
        if self_scale == 0.0 {
            continue;
        }
        for (other, &other_center) in positions.iter().enumerate() {
            if other == point.owner {
                continue;
            }
            let d = distance(point.position, other_center);
            let h = element_switch(d, radii[other]);
            if h <= 0.0 || h >= 1.0 {
                continue; // outside the switching band: no derivative.
            }
            // dF_k through THIS element switch = (F_k / h) · dh.
            let df_dd = point.switch / h * element_switch_derivative(d, radii[other]);
            let scale = self_scale * df_dd;
            for axis in 0..3 {
                let unit = (point.position[axis] - other_center[axis]) / d;
                // r_k rides on the owner: ∂d/∂x_owner = +unit; ∂d/∂x_other = −unit.
                grad[point.owner][axis] += scale * unit;
                grad[other][axis] -= scale * unit;
            }
        }
    }

    // (c) B: point–nucleus, skipping the own nucleus (fixed distance R_i).
    for (k, point) in points.iter().enumerate() {
        for (atom, &center) in positions.iter().enumerate() {
            if atom == point.owner {
                continue;
            }
            let d = distance(point.position, center);
            let (radial, norm) = gaussian_radial_gradient(point.zeta, d);
            let scale = sigma[k] * charges[atom] * radial;
            for axis in 0..3 {
                let unit = (point.position[axis] - center[axis]) / norm;
                grad[point.owner][axis] += scale * unit;
                grad[atom][axis] -= scale * unit;
            }
        }
    }

    Ok(grad)
}

impl CpcmState {
    /// `E_CPCM` at the given atomic charges (Eh). No constant term: the
    /// electrostatic core has no charge-independent energy.
    pub fn energy(&self, charges: &[f64]) -> f64 {
        let mut total = 0.0;
        for (i, row) in self.operator.iter().enumerate() {
            for (j, element) in row.iter().enumerate() {
                total += 0.5 * charges[i] * element * charges[j];
            }
        }
        total
    }

    /// `∂E/∂q_A` (Eh/e) — full matrix–vector product, no ½.
    pub fn charge_potential(&self, charges: &[f64]) -> Vec<f64> {
        self.operator
            .iter()
            .map(|row| {
                row.iter()
                    .zip(charges.iter())
                    .map(|(element, charge)| element * charge)
                    .sum()
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Jet consumers (design §11b review item the Jet-valued CPCM-X charges): σ through `JetLinearSolve`
// ---------------------------------------------------------------------------

/// `f64` charges as constant Jets — a call that differentiates with respect to
/// the GEOMETRY alone.
fn constant_charges<const D: usize, const ORDER: usize, const N: usize>(
    charges: &[f64],
) -> Vec<Jet<D, ORDER, N>> {
    charges
        .iter()
        .map(|charge| Jet::<D, ORDER, N>::constant(*charge))
        .collect()
}

/// A single Cartesian direction pattern (unit displacement of `coordinate =
/// 3·atom + axis`) over `nat` atoms.
pub(crate) fn unit_direction(nat: usize, coordinate: usize) -> Direction {
    let mut pattern = vec![[0.0f64; 3]; nat];
    pattern[coordinate / 3][coordinate % 3] = 1.0;
    Direction::Cartesian(pattern)
}

/// The apparent surface charge `σ` and the atomic potential `v = Bᵀσ = Gq`, as
/// Jets over a seeded geometry (design §11b, review item the Jet-valued CPCM-X charges).
///
/// `A(λ)σ(λ) = −f B(λ)q` is the same shape as the EEQ-BC system that
/// [`JetLinearSolve`] was built for: one LU of the value matrix `A_0`, then a
/// back-solve per multi-index in graded order. The degree-0 coefficient is the
/// production dense Cholesky solve
/// ([`dense_surface_charge`] at the Jet's base point), copied through verbatim,
/// so no consumer's VALUE moves.
///
/// The kept point SET is decided on the VALUES (`build_cavity` branches on
/// `switch.value()`), which is what makes the Jet the derivative of the smooth
/// branch the base point sits on; the base-point `f64` cavity is rebuilt and
/// checked to agree point for point, so a `MIN_SWITCH` truncation that fell
/// differently between the two paths is an error rather than a silent
/// dimension mismatch.
///
/// # Errors
/// - whatever [`build_cavity`] / [`dense_surface_charge`] / [`JetLinearSolve`]
///   report;
/// - [`GxtbError::DimensionMismatch`] if the Jet and `f64` cavities disagree.
pub(crate) fn surface_charge_jet<const D: usize, const ORDER: usize, const N: usize>(
    model: &crate::solvation::AlpbModel,
    positions: &[[Jet<D, ORDER, N>; 3]],
    atomic_numbers: &[u8],
    charges: &[Jet<D, ORDER, N>],
    grid_size: usize,
) -> Result<(Vec<Jet<D, ORDER, N>>, Vec<Jet<D, ORDER, N>>)> {
    let factor = conductor_factor(model.dielectric_constant);
    surface_charge_jet_at_factor(model, positions, atomic_numbers, charges, grid_size, factor)
}

/// The VALUE-level half of [`surface_charge_jet_at_factor`], held across a
/// sequence of calls that differ ONLY in which Jet direction is seeded
/// (design §12 (CPCM-X performance)).
///
/// # What is in here and why it is legitimate to reuse
/// A Jet carries its base point in the degree-0 coefficient and the seed in
/// every coefficient above it. Two calls that seed different atoms of one
/// geometry therefore agree, bit for bit, on every degree-0 quantity — and the
/// two items cached here are exactly the degree-0 quantities of this function:
///
/// * `factorization` is the partial-pivot LU of `A_0`, the value part of the
///   Jet cavity operator. `O(n³)`, and measured at 66.5 % of a benzene CPCM-X
///   single point when it was paid once per atom.
/// * `sigma0` is the production `f64` surface charge at the base point, the
///   `q0` the order-by-order recursion copies through verbatim. It costs an
///   `n × n` assembly plus a Cholesky, measured at a further ~8 %.
///
/// Neither depends on the seed. Both DO depend on the base geometry, the
/// atomic numbers, the grid, the dielectric factor `f` and the VALUE charges
/// — and those, unlike the `n × n` matrix, are `O(nat)` numbers. The cache
/// therefore CHECKS them, bit for bit, on every call ([`JetValueKey`]) and
/// recomputes when they have moved. That is what makes this a pure
/// optimization: a cache handed to the wrong base point produces the same
/// answer as no cache at all, slowly, rather than a wrong one quietly.
///
/// It is deliberately not keyed on the CONTENTS of `A_0`: hashing an `n × n`
/// `f64` matrix costs `O(n²)` and would have to answer, for itself, the
/// bitwise question at issue — see [`crate::jet::linear`].
#[derive(Clone, Default)]
pub(crate) struct JetSurfaceValueCache {
    /// The `O(nat)` inputs the two cached items are a function of.
    key: Option<JetValueKey>,
    /// LU of the value cavity operator `A_0`, filled on first use.
    factorization: Option<JetValueFactorization>,
    /// The base-point production `σ`, filled on first use.
    sigma0: Option<Vec<f64>>,
}

/// The `O(nat)` VALUE-level inputs that decide everything a
/// [`JetSurfaceValueCache`] holds.
///
/// `A_0` is a function of the base geometry, the atomic numbers (through the
/// cavity radii) and the grid alone; the base-point `σ` additionally reads the
/// dielectric factor and the VALUE charges. One key covers both, so a change
/// in `f` or in the charges also drops the factorization — over-invalidating
/// is free here (the measured caller holds all of them fixed) and never wrong.
#[derive(Clone)]
struct JetValueKey {
    /// Base-point positions (bohr).
    positions: Vec<[f64; 3]>,
    atomic_numbers: Vec<u8>,
    grid_size: usize,
    /// The dielectric factor the base-point `σ` was solved at.
    f: f64,
    /// Base-point charges (e).
    charges: Vec<f64>,
}

impl JetValueKey {
    /// Bit-for-bit equality. `to_bits` and not `==`, so that a `-0.0`
    /// coordinate that became `+0.0` invalidates: they compare EQUAL under
    /// `==` and are different values to every consumer that divides by them.
    fn matches(&self, other: &Self) -> bool {
        let same = |left: &[f64], right: &[f64]| {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
        };
        self.grid_size == other.grid_size
            && self.f.to_bits() == other.f.to_bits()
            && self.atomic_numbers == other.atomic_numbers
            && self.positions.len() == other.positions.len()
            && self
                .positions
                .iter()
                .zip(other.positions.iter())
                .all(|(left, right)| same(left, right))
            && same(&self.charges, &other.charges)
    }
}

impl JetSurfaceValueCache {
    /// An empty cache; every half is filled by the first call that uses it.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Point the cache at `key`, discarding everything it holds if the
    /// previous call was at different VALUE inputs.
    fn rekey(&mut self, key: JetValueKey) {
        if !self.key.as_ref().is_some_and(|held| held.matches(&key)) {
            self.factorization = None;
            self.sigma0 = None;
            self.key = Some(key);
        }
    }

    /// Both halves are populated — i.e. a further call against this cache
    /// will REUSE them rather than recompute. The gate asserts this so that
    /// its bit comparison cannot pass by accidentally never sharing anything.
    #[cfg(test)]
    pub(crate) fn is_filled(&self) -> bool {
        self.factorization.is_some() && self.sigma0.is_some()
    }
}

/// The seeded-GEOMETRY half of [`surface_charge_jet_at_factor_cached`]: the
/// Jet cavity points, the Jet operator `A(λ)` and the Jet surface–nucleus
/// matrix `B(λ)`, held across calls that seed the SAME Jet positions and
/// differ only in the charges (design §12 (CPCM-X performance)).
///
/// The analytic CPCM-X Hessian's `charge.alpb` row
/// (`cpcmx::potential_geometry`) evaluates, for every Cartesian coordinate,
/// `nat` energy Jets that seed that coordinate and ONE atom's charge each.
/// All `nat` of them build the identical `n × n` Jet operator — the charges
/// never enter it — so that row built `3N · nat` operators where `3N`
/// suffice. The three objects are functions of the Jet positions (every
/// Taylor coefficient), the cavity radii and the grid alone; the cache
/// compares all of those BIT FOR BIT on every call ([`JetGeometryKey`]) and
/// rebuilds when anything moved, so a cache handed a different seed costs a
/// rebuild and never an answer. The reused objects are the very values a
/// rebuild would produce (the same pure functions of the same inputs), which
/// is why sharing them cannot move a bit; `cpcmx`'s
/// `the_shared_potential_geometry_moves_no_bits` gates it with `to_bits`.
pub(crate) struct JetSurfaceGeometryCache<const D: usize, const ORDER: usize, const N: usize> {
    key: Option<JetGeometryKey<D, ORDER, N>>,
    points: Vec<CavityPointT<Jet<D, ORDER, N>>>,
    a: Vec<Vec<Jet<D, ORDER, N>>>,
    b: Vec<Vec<Jet<D, ORDER, N>>>,
    /// The seed-independent operator entries of the base geometry, when the
    /// caller evaluates one base geometry under many seeds.
    base: Option<std::sync::Arc<JetCavityBase<D, ORDER, N>>>,
}

/// Everything [`JetSurfaceGeometryCache`] holds is a function of.
struct JetGeometryKey<const D: usize, const ORDER: usize, const N: usize> {
    positions: Vec<[Jet<D, ORDER, N>; 3]>,
    radii: Vec<f64>,
    grid_size: usize,
}

impl<const D: usize, const ORDER: usize, const N: usize> JetGeometryKey<D, ORDER, N> {
    /// Bit-for-bit equality of every Taylor coefficient of every position
    /// and of every radius (`to_bits`, so `-0.0` against `+0.0` misses).
    fn matches(
        &self,
        positions: &[[Jet<D, ORDER, N>; 3]],
        radii: &[f64],
        grid_size: usize,
    ) -> bool {
        let same = |left: &[f64], right: &[f64]| {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
        };
        self.grid_size == grid_size
            && same(&self.radii, radii)
            && self.positions.len() == positions.len()
            && self
                .positions
                .iter()
                .zip(positions.iter())
                .all(|(held, asked)| {
                    held.iter()
                        .zip(asked.iter())
                        .all(|(x, y)| same(x.taylor_coefficients(), y.taylor_coefficients()))
                })
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> JetSurfaceGeometryCache<D, ORDER, N> {
    /// An empty cache; the first call fills it.
    pub(crate) fn new() -> Self {
        Self {
            key: None,
            points: Vec::new(),
            a: Vec::new(),
            b: Vec::new(),
            base: None,
        }
    }

    /// An empty cache whose operator build takes the seed-independent
    /// entries from `base` (see [`JetCavityBase`]).
    pub(crate) fn with_cavity_base(base: std::sync::Arc<JetCavityBase<D, ORDER, N>>) -> Self {
        Self {
            base: Some(base),
            ..Self::new()
        }
    }

    /// Make the held objects those of `(positions, radii, grid_size)`,
    /// building them only when the key does not match.
    fn ensure(
        &mut self,
        positions: &[[Jet<D, ORDER, N>; 3]],
        radii: &[f64],
        grid_size: usize,
    ) -> Result<()> {
        if self
            .key
            .as_ref()
            .is_some_and(|key| key.matches(positions, radii, grid_size))
        {
            return Ok(());
        }
        // Invalidate BEFORE building, so an error below leaves an empty
        // cache rather than a key over stale objects.
        self.key = None;
        let points = build_cavity(positions, radii, grid_size)?;
        // design §12 (CPCM-X performance): this scope's call count is the load-immune evidence
        // of the sharing (one per distinct seeded geometry).
        let a = {
            let _build = crate::profiler::profile_scope("solvation.cpcm.jet_cavity_operator");
            match &self.base {
                Some(base) => base.operator(&points, radii, grid_size),
                None => cavity_operator(&points),
            }
        };
        let b = surface_nucleus_matrix(&points, positions);
        self.points = points;
        self.a = a;
        self.b = b;
        self.key = Some(JetGeometryKey {
            positions: positions.to_vec(),
            radii: radii.to_vec(),
            grid_size,
        });
        Ok(())
    }
}

/// [`surface_charge_jet`] at an EXPLICIT dielectric factor.
///
/// The restoring free energy needs the CONDUCTOR limit (`f = 1`), which is not
/// the model's `f`: CPCM-X's first step is a COSMO calculation at
/// `epsilon = infinity`, and the restoring term is precisely what turns that
/// ideal conductor into a real solvent. Passing `f` explicitly is preferred
/// over dividing the model's `σ` by its own factor: `σ ∝ f` is exact here, but
/// a caller that relied on it would silently divide by zero at `ε = 1`.
pub(crate) fn surface_charge_jet_at_factor<const D: usize, const ORDER: usize, const N: usize>(
    model: &crate::solvation::AlpbModel,
    positions: &[[Jet<D, ORDER, N>; 3]],
    atomic_numbers: &[u8],
    charges: &[Jet<D, ORDER, N>],
    grid_size: usize,
    f: f64,
) -> Result<(Vec<Jet<D, ORDER, N>>, Vec<Jet<D, ORDER, N>>)> {
    let surface = active_variables::Surface {
        model,
        positions,
        atomic_numbers,
        charges,
        grid_size,
        factor: f,
    };
    if let Some(solved) = surface.solve()? {
        return Ok((solved.charges, solved.atomic_potentials));
    }
    surface_charge_jet_at_factor_cached(
        model,
        positions,
        atomic_numbers,
        charges,
        grid_size,
        f,
        None,
        None,
    )
}

/// [`surface_charge_jet_at_factor`] with the seed-independent VALUE work held
/// in a caller-owned [`JetSurfaceValueCache`] (design §12 (CPCM-X performance)).
///
/// `cache = None` is the standalone call and factorizes for itself; `Some` is
/// a caller that will seed the SAME base point again. The arithmetic on the
/// seeded half is identical either way — the cache never touches a
/// coefficient above degree 0 — and the cache re-checks its own `O(nat)` key
/// here, so passing a stale one costs time and not correctness.
#[allow(clippy::too_many_arguments)]
pub(crate) fn surface_charge_jet_at_factor_cached<
    const D: usize,
    const ORDER: usize,
    const N: usize,
>(
    model: &crate::solvation::AlpbModel,
    positions: &[[Jet<D, ORDER, N>; 3]],
    atomic_numbers: &[u8],
    charges: &[Jet<D, ORDER, N>],
    grid_size: usize,
    f: f64,
    cache: Option<&mut JetSurfaceValueCache>,
    geometry_cache: Option<&mut JetSurfaceGeometryCache<D, ORDER, N>>,
) -> Result<(Vec<Jet<D, ORDER, N>>, Vec<Jet<D, ORDER, N>>)> {
    let nat = positions.len();
    if charges.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "CPCM surface-charge Jet".to_string(),
            expected: format!("{nat} charges"),
            actual: format!("{} charges", charges.len()),
        });
    }
    let _scope = crate::profiler::profile_scope("solvation.cpcm.surface_charge_jet");
    // A caller with nothing to share gets a cache of its own, used once and
    // dropped: one code path serves both, so the shared route cannot drift
    // from the standalone one.
    let mut standalone = JetSurfaceValueCache::new();
    let cache = match cache {
        Some(shared) => shared,
        None => &mut standalone,
    };
    let radii = cavity_radii(model, atomic_numbers)?;
    // design §12 (CPCM-X performance): measured on benzene, `fixed_gradient` is 90.6 % of a
    // CPCM-X single point and essentially all of it is THIS function, entered
    // once per atom. Three scopes split one entry into the Jet operator build
    // (inside `JetSurfaceGeometryCache::ensure`), the f64 base solve and the
    // Jet solve, which is what says how much of the per-atom cost is
    // genuinely seed-dependent and how much is repeated work. The Jet cavity,
    // `A(λ)` and `B(λ)` depend on the seeded positions alone: a caller that
    // seeds the same geometry again hands a geometry cache in and reuses them.
    let mut standalone_geometry = JetSurfaceGeometryCache::new();
    let geometry = match geometry_cache {
        Some(shared) => shared,
        None => &mut standalone_geometry,
    };
    geometry.ensure(positions, &radii, grid_size)?;
    let (points, a, b) = (&geometry.points, &geometry.a, &geometry.b);
    let n = points.len();

    // The base-point f64 cavity and its production σ.
    let base: Vec<[f64; 3]> = positions
        .iter()
        .map(|p| [p[0].value(), p[1].value(), p[2].value()])
        .collect();
    let base_points = build_cavity(&base, &radii, grid_size)?;
    if base_points.len() != n
        || base_points
            .iter()
            .zip(points.iter())
            .any(|(base, jet)| base.owner != jet.owner)
    {
        return Err(GxtbError::DimensionMismatch {
            context: "CPCM surface-charge Jet: the Jet and f64 cavities differ".to_string(),
            expected: format!("{n} Jet-seeded points"),
            actual: format!("{} f64 points", base_points.len()),
        });
    }
    let charge_values: Vec<f64> = charges.iter().map(|charge| charge.value()).collect();
    // Everything held in the cache is a function of these `O(nat)` numbers, so
    // checking them costs nothing and makes the reuse unconditionally safe: a
    // cache carried to a different base point is emptied here, not consulted.
    cache.rekey(JetValueKey {
        positions: base.clone(),
        atomic_numbers: atomic_numbers.to_vec(),
        grid_size,
        f,
        charges: charge_values.clone(),
    });
    // The f64 base leg. Its inputs are the VALUE-level geometry and charges,
    // which do not depend on which atom `fixed_gradient` seeded, so every
    // call past the first in that loop recomputes an identical result — which
    // is why the cache holds it. The reused `Vec` is copied, not recomputed,
    // so it is the same bits by construction.
    let sigma0: Vec<f64> = match &cache.sigma0 {
        Some(kept) => kept.clone(),
        None => {
            let computed = {
                let _base = crate::profiler::profile_scope("solvation.cpcm.jet_base_sigma");
                dense_surface_charge(
                    &base_points,
                    &base,
                    &charge_values,
                    f,
                    "CPCM surface-charge Jet",
                )?
            };
            cache.sigma0 = Some(computed.clone());
            computed
        }
    };
    if sigma0.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "CPCM surface-charge Jet: the reused base-point sigma".to_string(),
            expected: format!("{n} cavity points"),
            actual: format!("{} entries", sigma0.len()),
        });
    }

    // rhs = −f B q, in Jet arithmetic. BOTH legs can carry derivatives: seeding
    // the positions gives the fixed-charge geometry chain, seeding the charges
    // gives ∂/∂q for the post-SCF charge-response leg.
    let rhs: Vec<Jet<D, ORDER, N>> = b
        .iter()
        .map(|row| {
            let mut sum = Jet::<D, ORDER, N>::constant(0.0);
            for (element, charge) in row.iter().zip(charges.iter()) {
                sum += *element * *charge;
            }
            sum * (-f)
        })
        .collect();

    let sigma = {
        let _solve = crate::profiler::profile_scope("solvation.cpcm.jet_linear_solve");
        // The `O(n³)` half, taken ONCE per base point. The back-solve below
        // it stays per call: `a` and `rhs` above degree 0 are what the seed
        // changes, and they are the whole right-hand side of the recursion.
        if cache.factorization.is_none() {
            cache.factorization = Some(JetLinearSolve::factor(a)?);
        }
        let factorization = cache
            .factorization
            .as_ref()
            .expect("the factorization was just filled");
        JetLinearSolve::solve_with(factorization, a, &rhs, &sigma0)?
    };

    // v_A = (Bᵀσ)_A = (Gq)_A.
    let potential: Vec<Jet<D, ORDER, N>> = (0..nat)
        .map(|atom| {
            let mut sum = Jet::<D, ORDER, N>::constant(0.0);
            for (row, surface_charge) in b.iter().zip(sigma.iter()) {
                sum += row[atom] * *surface_charge;
            }
            sum
        })
        .collect();

    Ok((sigma, potential))
}

/// The CPCM atomic potential `(Gq)_A` and its geometry derivative
/// `∂(Gq)_A/∂R_a` at FIXED charges, for ONE Cartesian coordinate
/// (`coordinate = 3·atom + axis`), from a first-order single-direction Jet.
///
/// This is the object the analytic `charge.alpb` `F_R` row needs under CPCM-X
/// (`dv/dR_a = (∂G/∂R_a) q + G dq_a`, with `dq_a` the fixed-density Mulliken
/// response supplied by the caller) — the CPCM sibling of
/// [`crate::solvation::gb::operator_geometry_derivative`]. The VALUE half it
/// returns agrees with the production `CpcmState::charge_potential` to a few
/// ulp (Jet division is `a·b⁻¹` in the derivative slots, and `G` is symmetrized
/// there but not here), which is why the `F_R` row takes its value from the
/// production state and only the derivative from here.
pub(crate) fn charge_potential_geometry_derivative(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    coordinate: usize,
    grid_size: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let nat = positions.len();
    let seeded = seed::<1, 1, 2>(positions, None, &[unit_direction(nat, coordinate)])?.positions;
    let (_, potential) = surface_charge_jet::<1, 1, 2>(
        model,
        &seeded,
        atomic_numbers,
        &constant_charges(charges),
        grid_size,
    )?;
    Ok((
        potential.iter().map(|v| v.value()).collect(),
        potential.iter().map(|v| v.gradient()[0]).collect(),
    ))
}

/// The fixed-charge second derivatives of the CPCM electrostatic energy over
/// the three Cartesian directions of `atom` (`∂²E/∂R_{A,α}∂R_{A,β}|_q`, 3×3)
/// together with `∂(Gq)_B/∂R_{A,α}` for every atom `B` (indexed `[B][α]`),
/// from ONE second-order three-direction Jet.
///
/// The CPCM sibling of [`crate::solvation::gb::fixed_charge_atom_block`]: the
/// two return the same pair, so the frozen-`P` solvation Hessian assembly of
/// `hessian::frozen_alpb_molecular` serves both models through one method
/// dispatch. That dispatch is the production caller (the semi-analytic FD row
/// it replaced is kept as a test-only cross gate); the block itself is gated
/// by `jet::cpcm_slice` gate 6.
///
/// `E = ½ σᵀBq` is the stationary value of the CPCM functional, and
/// with `σ` a Jet its `hessian()` is the fixed-charge block including the
/// `d²(A⁻¹)` and `dA·dB` terms that variationality does NOT remove.
pub(crate) fn fixed_charge_atom_block(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    atom: usize,
    grid_size: usize,
) -> Result<([[f64; 3]; 3], Vec<[f64; 3]>)> {
    let nat = positions.len();
    let dirs: Vec<Direction> = (0..3)
        .map(|axis| unit_direction(nat, 3 * atom + axis))
        .collect();
    let seeded = seed::<3, 2, 10>(positions, None, &dirs)?.positions;
    let (_, potential) = surface_charge_jet::<3, 2, 10>(
        model,
        &seeded,
        atomic_numbers,
        &constant_charges(charges),
        grid_size,
    )?;
    let mut energy = Jet::<3, 2, 10>::constant(0.0);
    for (atom_index, v) in potential.iter().enumerate() {
        energy += *v * half(charges[atom_index]);
    }
    Ok((
        energy.hessian(),
        potential.iter().map(|v| v.gradient()).collect(),
    ))
}

/// The fixed-charge mixed second derivatives of the CPCM electrostatic energy
/// between the three Cartesian directions of `atom_a` and the three of
/// `atom_b` (`∂²E/∂R_{A,α}∂R_{B,β}|_q`, indexed `[α][β]`), from ONE
/// second-order six-direction Jet.
///
/// The CPCM sibling of [`crate::solvation::gb::fixed_charge_pair_block`].
/// Cost note for the caller: the Jet cavity operator is `n²` Jets of 28
/// coefficients (`n` = kept cavity points), i.e. ~100 MB at `n = 700`, so the
/// pair loop must NOT be run with one `rayon` task per pair the way the ALPB
/// assembly can afford to.
pub(crate) fn fixed_charge_pair_block(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    atom_a: usize,
    atom_b: usize,
    grid_size: usize,
) -> Result<[[f64; 3]; 3]> {
    if atom_a == atom_b {
        return Err(GxtbError::InvalidInput(format!(
            "CPCM fixed_charge_pair_block: the diagonal block of atom {atom_a} is \
             fixed_charge_atom_block's, not a six-direction Jet's"
        )));
    }
    let nat = positions.len();
    let dirs: Vec<Direction> = (0..3)
        .map(|axis| unit_direction(nat, 3 * atom_a + axis))
        .chain((0..3).map(|axis| unit_direction(nat, 3 * atom_b + axis)))
        .collect();
    let seeded = seed::<6, 2, 28>(positions, None, &dirs)?.positions;
    let (_, potential) = surface_charge_jet::<6, 2, 28>(
        model,
        &seeded,
        atomic_numbers,
        &constant_charges(charges),
        grid_size,
    )?;
    let mut energy = Jet::<6, 2, 28>::constant(0.0);
    for (atom_index, v) in potential.iter().enumerate() {
        energy += *v * half(charges[atom_index]);
    }
    let hessian = energy.hessian();
    Ok(std::array::from_fn(|alpha| {
        std::array::from_fn(|beta| hessian[alpha][3 + beta])
    }))
}

// ---------------------------------------------------------------------------
// Gate helpers for `crate::jet::cpcm_slice` (the END-MARGIN rule, design §1.2)
// ---------------------------------------------------------------------------

/// The `MIN_SWITCH` truncation threshold, so the gates can assert a margin from
/// it instead of hard-coding the number a second time.
#[cfg(test)]
pub(crate) fn min_switch() -> f64 {
    MIN_SWITCH
}

/// The smallest distance from any (cavity point, neighbour sphere) pair to
/// either switching-band edge `d = R_j ∓ w`, over the WHOLE grid — including
/// the points `build_cavity` drops.
///
/// The quintic switch is `C²` and no more, so a central-difference stencil
/// that straddles an edge does not measure the third or fourth derivative of
/// the smooth branch. Gate fixtures pick their step from this margin
/// (`h = min(margin/5, cap)`) rather than assuming one.
#[cfg(test)]
pub(crate) fn switch_band_margin(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    grid_size: usize,
) -> Result<f64> {
    let radii = cavity_radii(model, atomic_numbers)?;
    let grid = crate::solvation::lebedev::lebedev_grid(grid_size).ok_or_else(|| {
        GxtbError::InvalidInput(format!("CPCM: no Lebedev grid of {grid_size} points"))
    })?;
    let mut margin = f64::INFINITY;
    for (owner, (&center, &radius)) in positions.iter().zip(radii.iter()).enumerate() {
        for direction in grid.0.iter() {
            let position = [
                center[0] + radius * direction[0],
                center[1] + radius * direction[1],
                center[2] + radius * direction[2],
            ];
            for (other, (&other_center, &other_radius)) in
                positions.iter().zip(radii.iter()).enumerate()
            {
                if other == owner {
                    continue;
                }
                let d = distance(position, other_center);
                margin = margin
                    .min((d - (other_radius - SWITCH_HALF_WIDTH)).abs())
                    .min((d - (other_radius + SWITCH_HALF_WIDTH)).abs());
            }
        }
    }
    Ok(margin)
}

/// How many cavity points the geometry keeps, and the smallest switching
/// factor among them (the `MIN_SWITCH` truncation's own margin).
#[cfg(test)]
pub(crate) fn cavity_diagnostics(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    grid_size: usize,
) -> Result<(usize, f64)> {
    let radii = cavity_radii(model, atomic_numbers)?;
    let points = build_cavity(positions, &radii, grid_size)?;
    let smallest = points
        .iter()
        .map(|point| point.switch)
        .fold(f64::INFINITY, f64::min);
    Ok((points.len(), smallest))
}

/// The production dense `σ` at an `f64` geometry — the gate reference the Jet
/// coefficients of `σ` are finite-differenced against.
#[cfg(test)]
pub(crate) fn surface_charge_value(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    grid_size: usize,
) -> Result<Vec<f64>> {
    let radii = cavity_radii(model, atomic_numbers)?;
    let points = build_cavity(positions, &radii, grid_size)?;
    let f = conductor_factor(model.dielectric_constant);
    dense_surface_charge(&points, positions, charges, f, "CPCM surface charge")
}

/// `σ` as a Jet at an `f64` base geometry seeded along `dirs` — the gated
/// object of `crate::jet::cpcm_slice`.
#[cfg(test)]
pub(crate) fn surface_charge_jet_at<const D: usize, const ORDER: usize, const N: usize>(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    dirs: &[Direction],
    grid_size: usize,
) -> Result<(Vec<Jet<D, ORDER, N>>, Vec<Jet<D, ORDER, N>>)> {
    let seeded = seed::<D, ORDER, N>(positions, None, dirs)?.positions;
    surface_charge_jet::<D, ORDER, N>(
        model,
        &seeded,
        atomic_numbers,
        &constant_charges(charges),
        grid_size,
    )
}

/// The conductor-limit cavity of a FIXED geometry, expressed as a linear map
/// from the atomic charges.
///
/// Built once per geometry and reused for every SCF cycle: the cavity, the
/// operator `A` and its factorization do not depend on the charges, and
/// `sigma = M q` with `M = -A^{-1} B` is exact because the conductor-limit
/// equation is linear in `q`. What remains per cycle is two matrix-vector
/// products; the linear solve is gone from the loop entirely.
pub struct ConductorResponse {
    /// Atom each segment rides on.
    pub owners: Vec<usize>,
    /// Segment centres (bohr).
    pub positions: Vec<[f64; 3]>,
    /// Segment areas (bohr squared).
    pub areas: Vec<f64>,
    /// `M` with `sigma = M q` at `f = 1` — `[segment][atom]`.
    pub sigma_from_charge: Vec<Vec<f64>>,
    /// `B` with `potential = B q` — `[segment][atom]`.
    pub potential_from_charge: Vec<Vec<f64>>,
}

impl ConductorResponse {
    /// The apparent surface charges at the given atomic charges.
    #[must_use]
    pub fn surface_charges(&self, charges: &[f64]) -> Vec<f64> {
        matrix_vector(&self.sigma_from_charge, charges)
    }

    /// The solute potential on each segment at the given atomic charges.
    #[must_use]
    pub fn segment_potentials(&self, charges: &[f64]) -> Vec<f64> {
        matrix_vector(&self.potential_from_charge, charges)
    }
}

#[inline]
fn matrix_vector(rows: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    rows.iter()
        .map(|row| {
            row.iter()
                .zip(vector.iter())
                .map(|(element, value)| element * value)
                .sum()
        })
        .collect()
}

/// Build the per-geometry conductor response.
pub fn conductor_response(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    grid_size: usize,
) -> Result<ConductorResponse> {
    let _scope = crate::profiler::profile_scope("solvation.cpcm.conductor_response");
    let core = conductor_core(model, positions, atomic_numbers, grid_size)?;
    conductor_response_from_core(core, grid_size, positions.len())
}

/// The geometry-independent part of a segment's area,
/// `4π R² w_k` — pure `f64`, so it is computed outside any
/// `where f64: LhsOps<T>` scope (design §1.2).
///
/// `|w_k|` is recovered from the point's own `ζ_k = ζ/(R√|w_k|)`, the exact
/// inverse of the cavity construction. The only GEOMETRY dependence of the
/// area is the switching factor, which multiplies this constant.
#[inline]
fn segment_area_constant(zeta: f64, point_zeta: f64, radius: f64) -> f64 {
    let root_weight = zeta / (point_zeta * radius);
    4.0 * std::f64::consts::PI * radius * radius * root_weight * root_weight
}

/// The conductor-limit cavity of a SEEDED geometry, with every geometry-carried
/// quantity as a Jet.
///
/// This is [`conductor_surface_segments`] with the scalar opened up, and it is
/// what makes the restoring free energy differentiable: the areas carry the
/// switching function's derivative, the positions carry their own, and the
/// charges come from [`surface_charge_jet_at_factor`] at `f = 1`.
///
/// The cavity is built twice — once here and once inside the charge solve —
/// because the construction is deterministic in the seeded positions and the
/// kept point set is decided on VALUES, so both builds agree index for index.
/// The duplicate build is cheap next to the linear solve.
pub(crate) struct ConductorJetSurface<const D: usize, const ORDER: usize, const N: usize> {
    pub owners: Vec<usize>,
    /// Segment centres (bohr).
    pub positions: Vec<[Jet<D, ORDER, N>; 3]>,
    /// Segment areas (bohr²).
    pub areas: Vec<Jet<D, ORDER, N>>,
    /// Apparent surface charges at `f = 1` (e).
    pub charges: Vec<Jet<D, ORDER, N>>,
    /// Solute potential on each segment (Eh/e).
    pub potentials: Vec<Jet<D, ORDER, N>>,
}

/// The conductor-limit surface charges and segment potentials from the DENSE
/// solve, at `f = 1`.
///
/// This is the reference [`ConductorResponse`] claims to reproduce as a linear
/// map. It runs the production Jet chain at order zero, so it is the same
/// assembly the restoring-term derivatives use and not a second transcription
/// of it.
pub fn conductor_surface_charges(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    charges: &[f64],
    grid_size: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let seeded: Vec<[Jet<1, 1, 2>; 3]> = positions
        .iter()
        .map(|row| {
            [
                Jet::<1, 1, 2>::constant(row[0]),
                Jet::<1, 1, 2>::constant(row[1]),
                Jet::<1, 1, 2>::constant(row[2]),
            ]
        })
        .collect();
    let surface = conductor_surface_jet::<1, 1, 2>(
        model,
        &seeded,
        atomic_numbers,
        &constant_charges(charges),
        grid_size,
    )?;
    Ok((
        surface.charges.iter().map(|value| value.value()).collect(),
        surface
            .potentials
            .iter()
            .map(|value| value.value())
            .collect(),
    ))
}

pub(crate) fn conductor_surface_jet<const D: usize, const ORDER: usize, const N: usize>(
    model: &crate::solvation::AlpbModel,
    positions: &[[Jet<D, ORDER, N>; 3]],
    atomic_numbers: &[u8],
    charges: &[Jet<D, ORDER, N>],
    grid_size: usize,
) -> Result<ConductorJetSurface<D, ORDER, N>> {
    conductor_surface_jet_cached(
        model,
        positions,
        atomic_numbers,
        charges,
        grid_size,
        None,
        None,
    )
}

/// [`conductor_surface_jet`] carrying a caller-owned
/// [`JetSurfaceValueCache`] down to the charge solve (design §12 (CPCM-X performance)).
pub(crate) fn conductor_surface_jet_cached<const D: usize, const ORDER: usize, const N: usize>(
    model: &crate::solvation::AlpbModel,
    positions: &[[Jet<D, ORDER, N>; 3]],
    atomic_numbers: &[u8],
    charges: &[Jet<D, ORDER, N>],
    grid_size: usize,
    cache: Option<&mut JetSurfaceValueCache>,
    geometry_cache: Option<&mut JetSurfaceGeometryCache<D, ORDER, N>>,
) -> Result<ConductorJetSurface<D, ORDER, N>> {
    let _scope = crate::profiler::profile_scope("solvation.cpcm.conductor_surface_jet");
    if cache.is_none() && geometry_cache.is_none() {
        let surface = active_variables::Surface {
            model,
            positions,
            atomic_numbers,
            charges,
            grid_size,
            factor: 1.0,
        };
        if let Some(solved) = surface.solve()? {
            return Ok(ConductorJetSurface {
                owners: solved.owners,
                positions: solved.positions,
                areas: solved.areas,
                charges: solved.charges,
                potentials: solved.segment_potentials,
            });
        }
    }
    let radii = cavity_radii(model, atomic_numbers)?;
    // The charge solve builds (or reuses) the Jet cavity of these positions;
    // its point set is the `build_cavity(positions, radii, grid)` this body
    // needs for the areas and the solute potentials, so it is read back
    // rather than built a second time — the same pure function of the same
    // inputs.
    let mut standalone_geometry = JetSurfaceGeometryCache::new();
    let geometry = match geometry_cache {
        Some(shared) => shared,
        None => &mut standalone_geometry,
    };
    // f = 1: the conductor limit CPCM-X's first step produces.
    let (surface_charge, _) = surface_charge_jet_at_factor_cached(
        model,
        positions,
        atomic_numbers,
        charges,
        grid_size,
        1.0,
        cache,
        Some(&mut *geometry),
    )?;
    let points = &geometry.points;
    let zeta = zeta_constant(grid_size)?;
    if surface_charge.len() != points.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "CPCM-X conductor surface".to_string(),
            expected: format!("{} charges", points.len()),
            actual: format!("{} charges", surface_charge.len()),
        });
    }

    let mut owners = Vec::with_capacity(points.len());
    let mut centres = Vec::with_capacity(points.len());
    let mut areas = Vec::with_capacity(points.len());
    let mut potentials = Vec::with_capacity(points.len());
    for point in points {
        owners.push(point.owner);
        centres.push(point.position);
        areas.push(segment_area(point, zeta, &radii));
        let mut potential = Jet::<D, ORDER, N>::from_f64(0.0);
        for (atom, centre) in positions.iter().enumerate() {
            potential +=
                gaussian_coulomb(point.zeta, squared_distance(point.position, *centre)) * charges[atom];
        }
        potentials.push(potential);
    }

    Ok(ConductorJetSurface {
        owners,
        positions: centres,
        areas,
        charges: surface_charge,
        potentials,
    })
}

/// A point's segment area `F_k · w_k 4π R²` (bohr²) — the one expression
/// the conductor surface and [`JetCavityBase::surface`] share.
fn segment_area<const D: usize, const ORDER: usize, const N: usize>(
    point: &CavityPointT<Jet<D, ORDER, N>>,
    zeta: f64,
    radii: &[f64],
) -> Jet<D, ORDER, N> {
    let constant = segment_area_constant(zeta, point.zeta, radii[point.owner]);
    point.switch * constant
}

/// One cavity segment at the CONDUCTOR limit, for the CPCM-X restoring free
/// energy ([`crate::solvation::cosmors`]).
#[derive(Clone, Copy, Debug)]
pub struct ConductorSegment {
    /// Atom the segment rides on.
    pub owner: usize,
    /// Segment centre (bohr).
    pub position: [f64; 3],
    /// Segment area (bohr²): `w_k · 4π R_owner² · F_k`.
    pub area: f64,
    /// Apparent surface charge `σ_k` (e) at `f = 1`.
    pub charge: f64,
    /// Solute potential on the segment, `(Bq)_k` (Eh/e).
    pub potential: f64,
}

/// The cavity's apparent surface charges at the CONDUCTOR limit (`ε = ∞`,
/// `f = 1`), with each segment's area and the solute potential on it.
///
/// This is the surface CPCM-X's first step produces — every shipped `.cosmo`
/// header reads `epsilon=infinity`, and
/// `reference/cpcmx/src/cpcmx/qc_calc.f90:322` writes exactly that into the
/// TURBOMOLE control file. The restoring free energy is what converts that
/// ideal conductor into a real solvent, so it must be fed the conductor
/// surface; a finite-ε surface would double-count the screening.
///
/// The segment area is `w_k · 4π R² · F_k`, the Lebedev weight's share of the
/// sphere graded by the switching function, so `Σ_k A_k` is the switched cavity
/// area. `|w_k|` is recovered from the point's own `ζ_k = ζ/(R√|w_k|)`, which
/// is the exact inverse of `build_cavity`'s construction (one division; the
/// 230-point grid's negative weights enter as `|w|` in both directions).
///
/// This function is a pure ADDITION to this module: it allocates its own
/// cavity and shares no state with [`build_state`] or [`gradient`].
pub fn conductor_surface_segments(
    model: &crate::solvation::AlpbModel,
    positions: &[[f64; 3]],
    atomic_numbers: &[u8],
    grid_size: usize,
    charges: &[f64],
) -> Result<Vec<ConductorSegment>> {
    if charges.len() != positions.len() {
        return Err(GxtbError::InvalidInput(
            "CPCM: the charge vector does not match the geometry".to_string(),
        ));
    }
    let radii = cavity_radii(model, atomic_numbers)?;
    let points = build_cavity(positions, &radii, grid_size)?;
    let zeta = zeta_constant(grid_size)?;
    let n = points.len();

    let a = dense_cavity_operator(&points);
    let mut rhs = Mat::<f64>::zeros(n, 1);
    let mut potential = vec![0.0f64; n];
    for (k, point) in points.iter().enumerate() {
        let mut value = 0.0;
        for (atom, &center) in positions.iter().enumerate() {
            value += gaussian_coulomb(point.zeta, squared_distance(point.position, center)) * charges[atom];
        }
        potential[k] = value;
        rhs[(k, 0)] = value;
    }

    let llt = a.llt(Side::Lower).map_err(|err| {
        GxtbError::InvalidInput(format!(
            "CPCM: the cavity operator lost positive definiteness ({err:?}); the cavity is \
             degenerate (two atoms nearly coincide?)"
        ))
    })?;
    let lower = llt.L();
    solve_lower_triangular_in_place(lower, rhs.as_mut(), Par::rayon(0));
    solve_upper_triangular_in_place(lower.transpose(), rhs.as_mut(), Par::rayon(0));

    Ok(points
        .iter()
        .enumerate()
        .map(|(k, point)| {
            let radius = radii[point.owner];
            let root_weight = zeta / (point.zeta * radius);
            ConductorSegment {
                owner: point.owner,
                position: point.position,
                area: 4.0
                    * std::f64::consts::PI
                    * radius
                    * radius
                    * root_weight
                    * root_weight
                    * point.switch,
                // A σ = −f B q with f = 1 at the conductor limit.
                charge: -rhs[(k, 0)],
                potential: potential[k],
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solvation::SolvationRequest;

    fn water_model() -> std::sync::Arc<crate::solvation::AlpbModel> {
        SolvationRequest::from_solvent_name("data/parameters", "water")
            .expect("water parameters")
            .model
    }

    #[test]
    fn screening_spans_vacuum_and_conductor_limits_on_one_cavity() {
        let model = water_model();
        let core = conductor_core(&model, &[[0.0; 3], [5.0, 0.0, 0.0]], &[11, 17], 110).unwrap();
        let conductor = effective_operator(&core, 2.0_f64.powi(100), 2);
        assert!(conductor.operator[0][0] < -1.0e-2 && conductor.operator[0][1].abs() > 1.0e-3);
        let mut worst = 0.0_f64;
        for epsilon in [
            1.0,
            1.0 + 2.0_f64.powi(-20),
            1.0 + 2.0_f64.powi(-40),
            2.0,
            80.0,
            2.0_f64.powi(100),
        ] {
            let displacement = epsilon - 1.0;
            let factor = if displacement <= 1.0 {
                (displacement / 1.5) / (1.0 + displacement / 1.5)
            } else {
                1.0 - 1.5 / (epsilon + 0.5)
            };
            assert!((conductor_factor(epsilon) - factor).abs() < 2e-15);
            let actual = effective_operator(&core, epsilon, 2);
            for (a, base) in actual
                .operator
                .iter()
                .flatten()
                .zip(conductor.operator.iter().flatten())
            {
                let expected = base * factor;
                worst = worst.max(if expected == 0.0 {
                    a.abs()
                } else {
                    ((a - expected) / expected).abs()
                });
            }
            for charges in [[0.4, -0.4], [1.0, 0.0]] {
                let energy = actual.energy(&charges);
                let potential = actual.charge_potential(&charges);
                let expectation = conductor.energy(&charges) * factor;
                worst = worst.max(if expectation == 0.0 {
                    energy.abs()
                } else {
                    ((energy - expectation) / expectation).abs()
                });
                for (a, base) in potential
                    .into_iter()
                    .zip(conductor.charge_potential(&charges))
                {
                    let expected = base * factor;
                    worst = worst.max(if expected == 0.0 {
                        a.abs()
                    } else {
                        ((a - expected) / expected).abs()
                    });
                }
            }
        }
        assert!(worst < 1e-12);
        let slopes = [20, 40].map(|exponent| {
            let step = 2.0_f64.powi(-exponent);
            conductor_factor(1.0 + step) / step
        });
        assert!((slopes[1] - 2.0 / 3.0).abs() < 1e-10);
        let step = 2.0_f64.powi(-20);
        let derivative =
            (conductor_factor(2.0 + step) - conductor_factor(2.0 - step)) / (2.0 * step);
        assert!((derivative - 1.5 / 2.5_f64.powi(2)).abs() < 1.0e-10);
        let vacuum = effective_operator(&core, 1.0, 2);
        assert!(vacuum.operator.iter().flatten().all(|&x| x == 0.0));
        assert_eq!(vacuum.energy(&[1.0, 0.0]), 0.0);
        assert_eq!(vacuum.charge_potential(&[0.4, -0.4]), [0.0; 2]);
        eprintln!(
            "Common-cavity dielectric scaling error {worst:.3e}, finite-dielectric scalar derivative {derivative:.12e}"
        );
    }

    #[test]
    fn nearly_dependent_cavity_solve_preserves_stationarity_and_negative_reaction_energy() {
        let magnitude = 14.0_f64.sqrt();
        let axis = [1.0 / magnitude, 2.0 / magnitude, 3.0 / magnitude];
        let (sin, cos) = 0.37_f64.sin_cos();
        let rotation: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let cross = if i == j {
                    0.0
                } else if (i + 1) % 3 == j {
                    -axis[(j + 1) % 3]
                } else {
                    axis[(i + 1) % 3]
                };
                cos * f64::from(i == j) + (1.0 - cos) * axis[i] * axis[j] + sin * cross
            })
        });
        let b = vec![vec![0.4, 0.1], vec![-0.2, 0.3], vec![0.5, -0.4]];
        let mut forward = 0.0_f64;
        let mut backward = 0.0_f64;
        for exponent in [4, 12, 24] {
            let eigenvalues = [1.0, 2.0_f64.powi(-exponent), 2.0];
            let a = Mat::from_fn(3, 3, |i, j| {
                (0..3)
                    .map(|k| rotation[i][k] * eigenvalues[k] * rotation[j][k])
                    .sum()
            });
            let x = solve_conductor_operator(&a, &b, 2).unwrap();
            let core = ConductorCore {
                points: vec![
                    CavityPoint {
                        owner: 0,
                        position: [0.0; 3],
                        zeta: 1.0,
                        switch: 1.0
                    };
                    3
                ],
                radii: Vec::new(),
                b_rows: b.clone(),
                x,
            };
            let state = effective_operator(&core, 4.5, 2);
            for column in 0..2 {
                for row in 0..3 {
                    let terms =
                        std::array::from_fn::<_, 3, _>(|k| a[(row, k)] * core.x[(k, column)]);
                    let residual = (terms.iter().sum::<f64>() - b[row][column]).abs();
                    let norm = terms.iter().map(|v| v.abs()).sum::<f64>() + b[row][column].abs();
                    backward = backward.max(residual / norm);
                }
            }
            let project = |state: usize, column: usize| {
                (0..3)
                    .map(|row| rotation[row][state] * b[row][column])
                    .sum::<f64>()
            };
            let oracle: [[f64; 2]; 2] = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    -0.7 * (0..3)
                        .map(|k| project(k, i) * project(k, j) / eigenvalues[k])
                        .sum::<f64>()
                })
            });
            let norm = oracle
                .iter()
                .flatten()
                .map(|value| value.abs())
                .fold(0.0_f64, f64::max);
            let tolerance = (64.0 * f64::EPSILON * 2.0 / eigenvalues[1]).max(1.0e-10);
            for (actual, reference) in state.operator.iter().flatten().zip(oracle.iter().flatten())
            {
                let error = (actual - reference).abs() / norm;
                forward = forward.max(error);
                assert!(error < tolerance);
            }
            for charges in [[1.0, 0.0], [0.0, 1.0], [1.0, -1.0], [0.3, 0.7]] {
                let potential = state.charge_potential(&charges);
                let expected = oracle.map(|row| row[0] * charges[0] + row[1] * charges[1]);
                for (actual, expected) in potential.into_iter().zip(expected) {
                    assert!((actual - expected).abs() < 2.0 * tolerance * norm);
                }
                let energy = state.energy(&charges);
                let expected_energy = 0.5 * (charges[0] * expected[0] + charges[1] * expected[1]);
                assert!(energy < 0.0 && (energy - expected_energy).abs() < 2.0 * tolerance * norm);
            }
        }
        let rank_loss = Mat::from_fn(3, 3, |i, j| if i == j { [1.0, 0.0, 2.0][i] } else { 0.0 });
        assert!(matches!(
            solve_conductor_operator(&rank_loss, &b, 2),
            Err(GxtbError::InvalidInput(_))
        ));
        assert!(backward < 1.0e-12);
        eprintln!("CPCM normalized raw residual {backward:.3e}, Schur forward error {forward:.3e}");
    }

    #[test]
    fn gaussian_small_radii_preserve_the_cartesian_gradient_and_hessian() {
        type J = Jet<3, 2, 10>;
        let normal = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
        let mut errors = [0.0_f64; 3];
        for zeta in [0.25_f64, 1.0, 4.0] {
            for exponent in [-4, -10, -20, -30] {
                let radius = 2.0_f64.powi(exponent) / zeta;
                let x = (radius * zeta).powi(2);
                let mut term = 1.0;
                let mut series = [0.0; 3];
                for n in 0..20 {
                    let degree = f64::from(n);
                    let scale = std::f64::consts::FRAC_2_SQRT_PI * zeta * term;
                    series[0] += scale;
                    series[1] += scale * 2.0 * degree / radius;
                    series[2] += scale * 2.0 * degree * (2.0 * degree - 1.0) / (radius * radius);
                    term *= -x * (2.0 * degree + 1.0) / ((degree + 1.0) * (2.0 * degree + 3.0));
                }
                for sign in [-1.0, 1.0] {
                    let point =
                        std::array::from_fn(|axis| J::variable(sign * radius * normal[axis], axis));
                    let value =
                        gaussian_coulomb(zeta, squared_distance(point, [J::constant(0.0); 3]));
                    errors[0] = errors[0].max((value.value() - series[0]).abs() / zeta);
                    let (numerator, denominator) = gaussian_radial_gradient(zeta, radius);
                    for i in 0..3 {
                        let expected_gradient = sign * normal[i] * series[1];
                        let gradient = sign * radius * normal[i] * numerator / denominator;
                        errors[1] =
                            errors[1].max((expected_gradient - gradient).abs() / zeta.powi(2));
                        errors[1] = errors[1]
                            .max((expected_gradient - value.gradient()[i]).abs() / zeta.powi(2));
                        for j in 0..3 {
                            let tangential = series[1] / radius;
                            let expected = f64::from(i == j) * tangential
                                + (series[2] - tangential) * normal[i] * normal[j];
                            errors[2] = errors[2]
                                .max((expected - value.hessian()[i][j]).abs() / zeta.powi(3));
                        }
                    }
                }
            }
        }
        assert!(errors[0] < 1.0e-13 && errors[1..].iter().all(|&v| v < 1.0e-10));
        eprintln!("Gaussian cavity kernel scaled value, gradient and Hessian errors {errors:?}");
    }

    #[test]
    fn gaussian_contacts_preserve_cartesian_curvature() {
        type J = Jet<3, 2, 10>;
        let zeta: f64 = 1.7;
        let centre = [J::constant(0.0); 3];
        let point = std::array::from_fn(|axis| J::variable(0.0, axis));
        let value = gaussian_coulomb(zeta, squared_distance(point, centre));
        let curvature = -4.0 * zeta.powi(3) / (3.0 * std::f64::consts::PI.sqrt());
        assert_eq!(value.gradient(), [0.0; 3]);
        for (i, row) in value.hessian().iter().enumerate() {
            for (j, &element) in row.iter().enumerate() {
                assert!((element - if i == j { curvature } else { 0.0 }).abs() < 2e-15);
            }
        }
    }

    #[test]
    fn tangent_cavity_gradient_and_vacuum_limit_match_energy() {
        let mut model = (*water_model()).clone();
        let numbers = [1, 1];
        let charges = [0.4, -0.4];
        let radii = cavity_radii(&model, &numbers).unwrap();
        for multiple in [2.0, 3.0] {
            let base = [[0.0; 3], [multiple * radii[0], 0.0, 0.0]];
            if multiple == 3.0 {
                model.dielectric_constant = 1.0;
            } else {
                let points = build_cavity(&base, &radii, 110).unwrap();
                assert_eq!(points.len(), 220);
                let pairs = points.iter().enumerate().map(|(k, a)| {
                    points[k+1..].iter().filter(|b| a.owner != b.owner && a.position == b.position).count()
                }).sum::<usize>();
                assert_eq!(pairs, 1);
            }
            let energy = |shift: f64| {
                let mut geometry = base;
                geometry[1][0] += shift;
                build_state(&model, &geometry, &numbers, 110).unwrap().energy(&charges)
            };
            let grad = gradient(&model, &base, &numbers, &charges, 110).unwrap();
            if multiple == 3.0 {
                assert_eq!(energy(0.0), 0.0);
                assert_eq!(grad, [[0.0; 3]; 2]);
            } else {
                assert!((energy(0.0) + 0.03173779824146394).abs() < 3e-13);
            }
            for axis in 0..3 {
                assert!((grad[0][axis] + grad[1][axis]).abs() < 1e-12);
            }
            for h in [0.004, 0.002, 0.001, 0.0005] {
                let fd = (8.0 * (energy(h) - energy(-h)) - energy(2.0*h) + energy(-2.0*h)) / (12.0*h);
                assert!((fd - grad[1][0]).abs() < 2e-8, "separation {multiple}R, h={h}, FD={fd}, gradient={grad:?}");
            }
        }
    }

    /// ZERO-MOVED-BITS gate on [`JetCavityBase`]: for seeds that move one
    /// atom, two atoms (the CPCM-X frozen-Hessian shape, `+ 0.0` value
    /// seeds), or none, the operator with the unseeded entries taken from the
    /// base is [`cavity_operator`] of the same points in every Taylor
    /// coefficient of every entry (`to_bits`). Non-vacuous: asserts that the
    /// base supplied entries in every seeded case, and that a seed which moves
    /// a point's VALUE (so its Jet no longer matches the base) is recomputed
    /// rather than reused.
    #[test]
    fn the_cavity_base_operator_is_the_cavity_operator_bit_for_bit() {
        type J = Jet<6, 2, 28>;
        let model = water_model();
        let numbers = [8u8, 1, 1, 9, 1];
        let positions = [
            [0.03, 0.07, -0.143],
            [0.08, 1.489, 1.136],
            [-0.04, -1.43, 1.10],
            [0.50, 5.40, 0.80],
            [0.50, 3.70, 0.80],
        ];
        let grid = 110;
        let base = JetCavityBase::<6, 2, 28>::build(&model, &positions, &numbers, grid)
            .expect("cavity base");
        let radii = cavity_radii(&model, &numbers).expect("radii");
        // (atoms seeded along 0..3, atoms seeded along 3..6, value shift)
        let cases: [(&[usize], &[usize], f64); 5] = [
            (&[], &[], 0.0),
            (&[1], &[], 0.0),
            (&[0], &[3], 0.0),
            (&[2], &[2], 0.0),
            (&[4], &[], 1.0e-3),
        ];
        for (first, second, shift) in cases {
            let seeded: Vec<[J; 3]> = positions
                .iter()
                .enumerate()
                .map(|(index, row)| {
                    std::array::from_fn(|axis| {
                        let mut value = J::constant(row[axis]);
                        if first.contains(&index) {
                            value += J::variable(shift, axis);
                        }
                        if second.contains(&index) {
                            value += J::variable(0.0, axis + 3);
                        }
                        value
                    })
                })
                .collect();
            let points = build_cavity(&seeded, &radii, grid).expect("seeded cavity");
            let reference = cavity_operator(&points);
            let shared = base.operator(&points, &radii, grid);
            let matching = base.matching_points(&points, &radii, grid);
            let n = points.len();
            assert_eq!(shared.len(), n, "rows");
            let mut reused = 0usize;
            for k in 0..n {
                assert_eq!(shared[k].len(), n, "columns");
                for l in 0..n {
                    if k < l && matching[k] && matching[l] && base.values[k * n + l].is_finite() {
                        reused += 1;
                    }
                    for (c, (x, y)) in reference[k][l]
                        .taylor_coefficients()
                        .iter()
                        .zip(shared[k][l].taylor_coefficients().iter())
                        .enumerate()
                    {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "seeds {first:?}/{second:?} shift {shift}: A[{k}][{l}] coefficient {c}"
                        );
                    }
                }
            }
            let owned_by_seeded = points
                .iter()
                .filter(|point| first.contains(&point.owner) || second.contains(&point.owner))
                .count();
            if shift == 0.0 {
                // `+ 0.0` seeds keep every value, so exactly the points of
                // unseeded atoms match.
                assert_eq!(
                    matching.iter().filter(|&&m| !m).count(),
                    owned_by_seeded,
                    "seeds {first:?}/{second:?}: the matching set is not the unseeded points"
                );
            } else {
                // A moved value (atom 4 shifted by 1e-3 in the value slot)
                // must NOT be reused.
                assert!(
                    points
                        .iter()
                        .zip(matching.iter())
                        .all(|(point, &m)| !(m && first.contains(&point.owner))),
                    "a point whose value moved was treated as the base's"
                );
            }
            if shift == 0.0 || n == base.cavity_points() {
                assert!(reused > 0, "seeds {first:?}/{second:?}: nothing was reused");
            }
        }
    }

    /// ZERO-MOVED-BITS gate on the sharing MECHANISM (design §12 (CPCM-X performance)).
    ///
    /// Two different seeds of ONE base point, run first with a cache each
    /// (the standalone route, which factorizes for itself) and then with ONE
    /// cache between them (the shared route). Every Taylor coefficient of the
    /// surface charge AND of the atomic potential is compared with
    /// `f64::to_bits`, not with a tolerance: `f64` addition is not
    /// associative, so any difference at all would be the signature of a
    /// changed summation or pivoting order — the one thing this reuse must
    /// not do.
    ///
    /// The cache is asserted FILLED after the first shared call, so the
    /// second one provably reuses rather than silently recomputing; without
    /// that the bit comparison could pass while sharing nothing.
    #[test]
    fn a_shared_value_cache_moves_no_bits_in_the_surface_charge_jet() {
        type J = Jet<3, 1, 4>;
        let model = water_model();
        let numbers = [8u8, 1, 1, 9, 1];
        let positions = [
            [0.03, 0.07, -0.143],
            [0.08, 1.489, 1.136],
            [-0.04, -1.43, 1.10],
            [0.50, 5.40, 0.80],
            [0.50, 3.70, 0.80],
        ];
        let charges = [-0.62_f64, 0.31, 0.31, -0.28, 0.28];
        let jet_charges: Vec<J> = charges.iter().map(|&q| J::constant(q)).collect();
        let seed = |atom: usize| -> Vec<[J; 3]> {
            positions
                .iter()
                .enumerate()
                .map(|(index, row)| {
                    std::array::from_fn(|axis| {
                        if index == atom {
                            J::variable(row[axis], axis)
                        } else {
                            J::constant(row[axis])
                        }
                    })
                })
                .collect()
        };
        let grid = 110;
        let seeds: Vec<Vec<[J; 3]>> = (0..positions.len()).map(seed).collect();

        // Route A: a fresh cache per call, i.e. one factorization each.
        let separate: Vec<(Vec<J>, Vec<J>)> = seeds
            .iter()
            .map(|seeded| {
                surface_charge_jet_at_factor(&model, seeded, &numbers, &jet_charges, grid, 1.0)
                    .expect("standalone surface charge")
            })
            .collect();

        // Route B: ONE cache for every seed.
        let mut cache = JetSurfaceValueCache::new();
        let mut shared = Vec::with_capacity(seeds.len());
        for (index, seeded) in seeds.iter().enumerate() {
            assert_eq!(
                cache.is_filled(),
                index > 0,
                "the cache should be empty only before the first call"
            );
            shared.push(
                surface_charge_jet_at_factor_cached(
                    &model,
                    seeded,
                    &numbers,
                    &jet_charges,
                    grid,
                    1.0,
                    Some(&mut cache),
                    None,
                )
                .expect("shared surface charge"),
            );
        }
        assert!(cache.is_filled(), "the cache was never populated");

        // Lengths first: every comparison below is a `zip`, and a `zip` over a
        // shorter iterator reports success.
        let n = separate[0].0.len();
        assert!(n > 0, "the cavity is empty, so this gate is vacuous");
        assert_eq!(separate.len(), positions.len());
        assert_eq!(shared.len(), positions.len());

        let mut compared = 0usize;
        let mut derivatives = 0usize;
        for (atom, ((sigma_a, potential_a), (sigma_b, potential_b))) in
            separate.iter().zip(shared.iter()).enumerate()
        {
            assert_eq!(sigma_a.len(), n, "seed {atom}: sigma length moved");
            assert_eq!(sigma_b.len(), n, "seed {atom}: shared sigma length moved");
            assert_eq!(
                potential_a.len(),
                positions.len(),
                "seed {atom}: potential length"
            );
            assert_eq!(potential_b.len(), positions.len());
            for (label, left, right) in [
                ("sigma", sigma_a, sigma_b),
                ("potential", potential_a, potential_b),
            ] {
                for (index, (want, got)) in left.iter().zip(right.iter()).enumerate() {
                    let (want, got) = (want.taylor_coefficients(), got.taylor_coefficients());
                    for k in 0..4 {
                        assert_eq!(
                            want[k].to_bits(),
                            got[k].to_bits(),
                            "seed {atom} {label}[{index}].c[{k}]: separate {:e} vs shared {:e}",
                            want[k],
                            got[k]
                        );
                        compared += 1;
                        if k > 0 && want[k] != 0.0 {
                            derivatives += 1;
                        }
                    }
                }
            }
        }
        assert!(
            derivatives >= 3 * positions.len(),
            "only {derivatives} non-zero DERIVATIVE coefficients of {compared} compared"
        );
        println!(
            "CPCM Jet value cache: {compared} coefficients compared, {derivatives} non-zero \
             derivatives, 0 moved bits (n = {n})"
        );

        // A cache carried to a DIFFERENT base point must empty itself. The
        // moved geometry is checked against the standalone route, so a stale
        // reuse would show up as a wrong answer here rather than as a
        // silently plausible one in production.
        let moved: Vec<[J; 3]> = seeds[0]
            .iter()
            .enumerate()
            .map(|(index, row)| {
                std::array::from_fn(|axis| {
                    if index == 3 && axis == 1 {
                        row[axis] + 0.25
                    } else {
                        row[axis]
                    }
                })
            })
            .collect();
        let fresh = surface_charge_jet_at_factor(&model, &moved, &numbers, &jet_charges, grid, 1.0)
            .expect("moved standalone");
        let recycled = surface_charge_jet_at_factor_cached(
            &model,
            &moved,
            &numbers,
            &jet_charges,
            grid,
            1.0,
            Some(&mut cache),
            None,
        )
        .expect("moved against a stale cache");
        assert_eq!(fresh.0.len(), recycled.0.len(), "moved sigma length");
        assert!(!fresh.0.is_empty(), "the moved cavity is empty");
        for (index, (want, got)) in fresh.0.iter().zip(recycled.0.iter()).enumerate() {
            let (want, got) = (want.taylor_coefficients(), got.taylor_coefficients());
            for k in 0..4 {
                assert_eq!(
                    want[k].to_bits(),
                    got[k].to_bits(),
                    "stale cache changed moved sigma[{index}].c[{k}]"
                );
            }
        }
        // ...and the displacement really did change the answer, so the check
        // above is not comparing a geometry to itself.
        let unmoved = &separate[0].0;
        let moved_differs = fresh.0.len() != unmoved.len()
            || fresh
                .0
                .iter()
                .zip(unmoved.iter())
                .any(|(left, right)| left.value().to_bits() != right.value().to_bits());
        assert!(
            moved_differs,
            "the displaced geometry produced the same sigma, so the staleness check is vacuous"
        );
    }

    /// The Born ion: a single sphere with a central unit charge has the EXACT
    /// conductor answer `E = −f/(2R)`, with no discretization freedom in it.
    ///
    /// This is the one gate that pins every convention at once — the diagonal
    /// `ζ√(2/π)`, the ζ definition, the weight normalization, the sign and the
    /// screening factor. Any of them wrong moves this number, and none of them
    /// can be checked against a reference table because the conventions differ
    /// between codes. The refinement direction (302 closer than 110) confirms
    /// the deviation that remains is discretization, not convention.
    #[test]
    fn a_born_ion_reproduces_the_exact_conductor_energy() {
        let model = water_model();
        let positions = [[0.0, 0.0, 0.0]];
        let numbers = [11u8]; // sodium
        let radius = CAVITY_RADIUS_SCALE * model.vdw_radius_of(11).expect("radius");
        let f = conductor_factor(model.dielectric_constant);
        let exact = -0.5 * f / radius;

        let coarse = build_state(&model, &positions, &numbers, 110)
            .expect("state")
            .energy(&[1.0]);
        let fine = build_state(&model, &positions, &numbers, 302)
            .expect("state")
            .energy(&[1.0]);

        // The ζ calibration makes the single sphere EXACT (the whole problem
        // scales linearly in R, so the unit-sphere capacity condition IS the
        // Born ion at every radius): the gate is an identity at solver
        // precision, and any sign, screening-factor or weight error still
        // breaks it by orders of magnitude.
        let coarse_error = (coarse - exact).abs() / exact.abs();
        let fine_error = (fine - exact).abs() / exact.abs();
        assert!(
            coarse_error < 1.0e-8,
            "Born ion at 110 points: E = {coarse:.10} vs exact {exact:.10} (relative error \
             {coarse_error:.2e}); the capacity calibration makes this an identity, so any \
             deviation is a convention error, not discretization"
        );
        assert!(
            fine_error < 1.0e-8,
            "Born ion at 302 points: relative error {fine_error:.2e}"
        );
    }

    /// The fixed-charge gradient matches a finite difference of the energy —
    /// including through the switching seam of two overlapping spheres.
    ///
    /// The fixture deliberately overlaps two spheres at a bonded distance, so
    /// cavity points sit INSIDE the switching band during the stencil: the
    /// term the classical discontinuous cavity gets wrong is exactly the one
    /// probed.
    #[test]
    fn the_fixed_charge_gradient_matches_a_finite_difference() {
        let model = water_model();
        let base = [[0.0, 0.0, 0.0], [0.0, 0.7, 2.2]];
        let numbers = [7u8, 7u8];
        let charges = [0.35, -0.35];
        let grid = 110;

        let analytic = gradient(&model, &base, &numbers, &charges, grid).expect("gradient");
        let step = 2.0e-5;
        for atom in 0..2 {
            for axis in 0..3 {
                let mut plus = base;
                plus[atom][axis] += step;
                let mut minus = base;
                minus[atom][axis] -= step;
                let e_plus = build_state(&model, &plus, &numbers, grid)
                    .expect("state")
                    .energy(&charges);
                let e_minus = build_state(&model, &minus, &numbers, grid)
                    .expect("state")
                    .energy(&charges);
                let numerical = (e_plus - e_minus) / (2.0 * step);
                assert!(
                    (analytic[atom][axis] - numerical).abs() < 1.0e-8,
                    "atom {atom} axis {axis}: analytic {:.12e} vs FD {numerical:.12e}",
                    analytic[atom][axis]
                );
            }
        }
        // Translational invariance: the surface rides rigidly, so the total
        // force must vanish. A dropped reaction term breaks this first.
        for axis in 0..3 {
            let total: f64 = analytic.iter().map(|g| g[axis]).sum();
            assert!(
                total.abs() < 1.0e-12,
                "axis {axis}: forces sum to {total:.3e}, not zero"
            );
        }
    }

    /// The operator is symmetric negative semidefinite: solvation of any charge
    /// distribution is stabilizing.
    ///
    /// `G = −f Bᵀ A⁻¹ B` with `A` SPD and `f > 0` is ≤ 0 by construction, so a
    /// positive quadratic-form value can only come from an assembly error — and
    /// it would mean some charge distribution is DESTABILIZED by the solvent,
    /// which no conductor screening can do.
    #[test]
    fn the_operator_is_negative_semidefinite_and_symmetric() {
        let model = water_model();
        let positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 2.1], [2.0, 0.0, -0.4]];
        let numbers = [8u8, 1u8, 1u8];
        let state = build_state(&model, &positions, &numbers, 110).expect("state");
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (state.operator[i][j] - state.operator[j][i]).abs() < 1.0e-12,
                    "G[{i}][{j}] asymmetric"
                );
            }
        }
        for probe in [
            [1.0, 0.0, 0.0],
            [1.0, -2.0, 1.0],
            [0.3, 0.3, 0.3],
            [-1.0, 0.5, 0.5],
        ] {
            let mut value = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    value += probe[i] * state.operator[i][j] * probe[j];
                }
            }
            assert!(
                value <= 1.0e-14,
                "qᵀGq = {value:.3e} > 0 for q = {probe:?}; the solvent would DESTABILIZE \
                 this charge distribution"
            );
        }
    }

    /// The erf implementation is accurate where the kernels use it.
    ///
    /// Its error would propagate straight into the Hessian gates, so it is
    /// pinned against exact reference values at 1e-14.
    #[test]
    fn the_erf_implementation_is_accurate() {
        let known: [(f64, f64); 6] = [
            (0.0, 0.0),
            (0.5, 0.5204998778130465),
            (1.0, 0.8427007929497149),
            (2.0, 0.9953222650189527),
            (4.5, 0.9999999998033839),
            (-1.0, -0.8427007929497149),
        ];
        for (x, reference) in known {
            let tolerance = if x.abs() < 4.0 { 1.0e-14 } else { 5.0e-13 };
            assert!(
                (erf(x) - reference).abs() < tolerance,
                "erf({x}) = {:.16} vs {reference:.16}",
                erf(x)
            );
        }
    }

    /// `E = ½σᵀBq` (the stationary value the Jet route differentiates) is the
    /// SAME number as `½qᵀGq` (what the production state reports).
    ///
    /// The two disagree the moment a sign or a screening factor is dropped on
    /// one side, and the Jet gates would then be differentiating a different
    /// functional from the one the SCF minimizes.
    #[test]
    fn the_stationary_sigma_energy_is_the_operator_energy() {
        let model = water_model();
        let positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 2.1], [2.0, 0.0, -0.4]];
        let numbers = [8u8, 1u8, 1u8];
        let charges = [-0.6, 0.31, 0.29];
        let grid = 110;
        let state = build_state(&model, &positions, &numbers, grid).expect("state");
        let reference = state.energy(&charges);

        let radii = cavity_radii(&model, &numbers).expect("radii");
        let points = build_cavity(&positions, &radii, grid).expect("cavity");
        let f = conductor_factor(model.dielectric_constant);
        let sigma =
            dense_surface_charge(&points, &positions, &charges, f, "test").expect("dense sigma");
        let b = surface_nucleus_matrix(&points, &positions);
        let mut energy = 0.0;
        for (row, s) in b.iter().zip(sigma.iter()) {
            for (atom, element) in row.iter().enumerate() {
                energy += 0.5 * charges[atom] * element * s;
            }
        }
        let scale = reference.abs().max(1.0e-12);
        assert!(
            (energy - reference).abs() / scale <= 1.0e-12,
            "half sigma^T B q = {energy:.16e} vs half q^T G q = {reference:.16e}"
        );
        assert!(
            reference.abs() > 1.0e-4,
            "the fixture is vacuous: E = {reference:.3e}"
        );
    }

    /// The genericized value path is BIT-IDENTICAL to the pre-the Jet-valued CPCM-X charges `f64`
    /// bodies (design §1.2 zero-cost contract).
    ///
    /// `mod legacy` holds the pre-genericization cavity, `A`, `B` and
    /// `build_state` assembly verbatim. Comparing the operator with `to_bits`
    /// (not a tolerance) is what makes "the CPCM energy and gradient are
    /// unchanged by this work" a measurement rather than a claim: the operator
    /// is the only thing the SCF, the Fock coupling and the CPSCF kernel ever
    /// see.
    #[test]
    fn the_generic_value_path_is_bit_identical_to_the_legacy_bodies() {
        let model = water_model();
        let fixtures: [(&[[f64; 3]], &[u8]); 3] = [
            (&[[0.0, 0.0, 0.0]], &[11u8]),
            (&[[0.0, 0.0, 0.0], [0.0, 0.7, 2.2]], &[7u8, 7u8]),
            (
                &[[0.0, 0.0, 0.0], [0.0, 0.0, 2.1], [2.0, 0.0, -0.4]],
                &[8u8, 1u8, 1u8],
            ),
        ];
        let mut compared = 0usize;
        for grid in [110usize, 230, 302] {
            for (positions, numbers) in fixtures {
                let live = build_state(&model, positions, numbers, grid).expect("live state");
                let frozen =
                    legacy::build_state(&model, positions, numbers, grid).expect("legacy state");
                assert_eq!(
                    live.cavity_points, frozen.cavity_points,
                    "grid {grid}: the kept cavity changed ({} vs {})",
                    live.cavity_points, frozen.cavity_points
                );
                for (i, (live_row, frozen_row)) in
                    live.operator.iter().zip(frozen.operator.iter()).enumerate()
                {
                    for (j, (a, b)) in live_row.iter().zip(frozen_row.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "grid {grid}: G[{i}][{j}] = {a:.17e} vs legacy {b:.17e}"
                        );
                        compared += 1;
                    }
                }
            }
        }
        assert!(
            compared >= 40,
            "only {compared} operator elements compared — the bit gate is vacuous"
        );
        println!("CPCM legacy bit gate: {compared} operator elements bit-identical");
    }

    /// The production fixed-charge FORCE is bit-identical to the pre-the Jet-valued CPCM-X charges body.
    ///
    /// The only structural change to [`gradient`] was factoring the inline
    /// σ solve out into [`dense_surface_charge`] so the Jet route could hand
    /// the same vector to `JetLinearSolve`. That is a code move, not an
    /// arithmetic one, and this is the measurement that says so: the CPCM
    /// contribution to every analytic force is the same f64 it was.
    #[test]
    fn the_production_force_is_bit_identical_to_the_legacy_body() {
        let model = water_model();
        let cases: [(&[[f64; 3]], &[u8], &[f64]); 2] = [
            (
                &[[0.0, 0.0, 0.0], [0.0, 0.7, 2.2]],
                &[7u8, 7u8],
                &[0.35, -0.35],
            ),
            (
                &[[0.0, 0.0, 0.0], [0.0, 0.0, 2.1], [2.0, 0.0, -0.4]],
                &[8u8, 1u8, 1u8],
                &[-0.62, 0.33, 0.29],
            ),
        ];
        let mut compared = 0usize;
        let mut largest = 0.0f64;
        for grid in [110usize, 230, 302] {
            for (positions, numbers, charges) in cases {
                let live = gradient(&model, positions, numbers, charges, grid).expect("live");
                let frozen =
                    legacy::gradient(&model, positions, numbers, charges, grid).expect("legacy");
                for (atom, (a, b)) in live.iter().zip(frozen.iter()).enumerate() {
                    for axis in 0..3 {
                        assert_eq!(
                            a[axis].to_bits(),
                            b[axis].to_bits(),
                            "grid {grid}: force[{atom}][{axis}] = {:.17e} vs legacy {:.17e}",
                            a[axis],
                            b[axis]
                        );
                        largest = largest.max(a[axis].abs());
                        compared += 1;
                    }
                }
            }
        }
        assert!(
            compared >= 30 && largest > 1.0e-5,
            "the force bit gate is vacuous: {compared} components, max |F| = {largest:.3e}"
        );
        println!(
            "CPCM legacy force bit gate: {compared} components bit-identical, \
             max |F| = {largest:.3e} Eh/bohr"
        );
    }

    /// Cody erf, genericized, is bit-identical at `f64` to the frozen body.
    #[test]
    fn the_generic_erf_is_bit_identical_to_the_legacy_body() {
        let mut compared = 0usize;
        for i in -4000i32..=4000 {
            let x = f64::from(i) * 2.5e-3;
            assert_eq!(
                erf(x).to_bits(),
                legacy::erf(x).to_bits(),
                "erf({x}) = {:.17e} vs legacy {:.17e}",
                erf(x),
                legacy::erf(x)
            );
            compared += 1;
        }
        assert!(compared > 8000, "only {compared} erf points compared");
    }
}

/// The pre-the Jet-valued CPCM-X charges `f64` bodies, verbatim, as the bit-parity reference of the
/// genericized ones (design §1.2 zero-cost contract). Frozen on purpose: a change
/// to the live bodies must either keep these bits or say in the ledger why it
/// moved the CPCM energy.
#[cfg(test)]
mod legacy {
    use super::{
        CAVITY_RADIUS_SCALE, CpcmState, MIN_SWITCH, SWITCH_HALF_WIDTH, combined_zeta,
        conductor_factor, zeta_constant,
    };
    use crate::error::{GxtbError, Result};
    use faer::linalg::triangular_solve::{
        solve_lower_triangular_in_place, solve_upper_triangular_in_place,
    };
    use faer::{Mat, Par, Side};

    /// The pre-the Jet-valued CPCM-X charges point, verbatim.
    #[derive(Clone, Debug)]
    struct CavityPoint {
        owner: usize,
        position: [f64; 3],
        zeta: f64,
        switch: f64,
    }

    fn smoothstep(t: f64) -> f64 {
        if t <= 0.0 {
            0.0
        } else if t >= 1.0 {
            1.0
        } else {
            t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
        }
    }

    fn element_switch(d: f64, radius: f64) -> f64 {
        smoothstep((d - (radius - SWITCH_HALF_WIDTH)) / (2.0 * SWITCH_HALF_WIDTH))
    }

    fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    fn gaussian_coulomb(zeta: f64, d: f64) -> f64 {
        if d < 1.0e-12 {
            return zeta * 2.0 / std::f64::consts::PI.sqrt();
        }
        erf(zeta * d) / d
    }

    pub(super) fn erf(x: f64) -> f64 {
        let ax = x.abs();
        let result = if ax < 0.5 {
            let t = x * x;
            let top = x
                * (((-0.356098437018154e-1 * t + 0.699638348861914e1) * t + 0.219792616182942e2)
                    * t
                    + 0.242667955230532e3);
            let bottom =
                ((t + 0.150827976304078e2) * t + 0.911649054045149e2) * t + 0.215058875869861e3;
            return top / bottom;
        } else if ax < 4.0 {
            let top = ((((((-0.136864857382717e-6 * ax + 0.564195517478974e0) * ax
                + 0.721175825088309e1)
                * ax
                + 0.431622272220567e2)
                * ax
                + 0.152989285046940e3)
                * ax
                + 0.339320816734344e3)
                * ax
                + 0.451918953711873e3)
                * ax
                + 0.300459261020162e3;
            let bottom = ((((((ax + 0.127827273196294e2) * ax + 0.770001529352295e2) * ax
                + 0.277585444743988e3)
                * ax
                + 0.638980264465631e3)
                * ax
                + 0.931354094850610e3)
                * ax
                + 0.790950925327898e3)
                * ax
                + 0.300459260956983e3;
            1.0 - (-ax * ax).exp() * top / bottom
        } else {
            let t = 1.0 / (ax * ax);
            let top = ((0.223192459734185e-1 * t + 0.278661308609648e0) * t + 0.226956593539687e0)
                * t
                + 0.494730910623251e-1;
            let bottom =
                ((t + 0.198733201817135e1) * t + 0.105167510706793e1) * t + 0.191308926107830e0;
            1.0 - (-ax * ax).exp() * (0.564189583547756e0 - t * top / bottom) / ax
        };
        if x < 0.0 { -result } else { result }
    }

    fn build_cavity(
        positions: &[[f64; 3]],
        radii: &[f64],
        grid_size: usize,
    ) -> Result<Vec<CavityPoint>> {
        let zeta = zeta_constant(grid_size)?;
        let grid = crate::solvation::lebedev::lebedev_grid(grid_size).ok_or_else(|| {
            GxtbError::InvalidInput(format!("CPCM: no Lebedev grid of {grid_size} points"))
        })?;
        let mut points = Vec::new();
        for (owner, (&center, &radius)) in positions.iter().zip(radii.iter()).enumerate() {
            for (direction, weight) in grid.0.iter().zip(grid.1.iter()) {
                let position = [
                    center[0] + radius * direction[0],
                    center[1] + radius * direction[1],
                    center[2] + radius * direction[2],
                ];
                let mut switch = 1.0;
                for (other, (&other_center, &other_radius)) in
                    positions.iter().zip(radii.iter()).enumerate()
                {
                    if other == owner {
                        continue;
                    }
                    let d = distance(position, other_center);
                    switch *= element_switch(d, other_radius);
                    if switch <= MIN_SWITCH {
                        break;
                    }
                }
                if switch <= MIN_SWITCH {
                    continue;
                }
                points.push(CavityPoint {
                    owner,
                    position,
                    zeta: zeta / (radius * weight.abs().sqrt()),
                    switch,
                });
            }
        }
        if points.is_empty() {
            return Err(GxtbError::InvalidInput(
                "CPCM: the cavity has no exposed surface points".to_string(),
            ));
        }
        Ok(points)
    }

    fn cavity_operator(points: &[CavityPoint]) -> Mat<f64> {
        let n = points.len();
        let mut a = Mat::<f64>::zeros(n, n);
        for k in 0..n {
            a[(k, k)] = points[k].zeta * (2.0 / std::f64::consts::PI).sqrt() / points[k].switch;
            for l in (k + 1)..n {
                let combined = combined_zeta(points[k].zeta, points[l].zeta);
                let value =
                    gaussian_coulomb(combined, distance(points[k].position, points[l].position));
                a[(k, l)] = value;
                a[(l, k)] = value;
            }
        }
        a
    }

    fn smoothstep_derivative(t: f64) -> f64 {
        if t <= 0.0 || t >= 1.0 {
            0.0
        } else {
            30.0 * t * t * (1.0 - t) * (1.0 - t)
        }
    }

    fn element_switch_derivative(d: f64, radius: f64) -> f64 {
        smoothstep_derivative((d - (radius - SWITCH_HALF_WIDTH)) / (2.0 * SWITCH_HALF_WIDTH))
            / (2.0 * SWITCH_HALF_WIDTH)
    }

    fn gaussian_coulomb_derivative(zeta: f64, d: f64) -> f64 {
        let two_over_sqrt_pi = 2.0 / std::f64::consts::PI.sqrt();
        two_over_sqrt_pi * zeta * (-zeta * zeta * d * d).exp() / d - erf(zeta * d) / (d * d)
    }

    /// The pre-the Jet-valued CPCM-X charges fixed-charge force, verbatim (the sigma solve is INLINE
    /// here; the live body factors it into `dense_surface_charge`, which is the
    /// only structural change and which this gate pins to be bit-neutral).
    pub(super) fn gradient(
        model: &crate::solvation::AlpbModel,
        positions: &[[f64; 3]],
        atomic_numbers: &[u8],
        charges: &[f64],
        grid_size: usize,
    ) -> Result<Vec<[f64; 3]>> {
        let radii: Vec<f64> = atomic_numbers
            .iter()
            .map(|&z| Ok(CAVITY_RADIUS_SCALE * model.vdw_radius_of(z)?))
            .collect::<Result<Vec<f64>>>()?;
        let points = build_cavity(positions, &radii, grid_size)?;
        let n = points.len();
        let nat = positions.len();
        let f = conductor_factor(model.dielectric_constant);

        let a = cavity_operator(&points);
        let mut sigma = Mat::<f64>::zeros(n, 1);
        for (k, point) in points.iter().enumerate() {
            let mut sum = 0.0;
            for (atom, &center) in positions.iter().enumerate() {
                sum +=
                    gaussian_coulomb(point.zeta, distance(point.position, center)) * charges[atom];
            }
            sigma[(k, 0)] = -f * sum;
        }
        let llt = a.llt(Side::Lower).map_err(|err| {
            GxtbError::InvalidInput(format!("CPCM gradient: cavity operator not SPD ({err:?})"))
        })?;
        let lower = llt.L();
        solve_lower_triangular_in_place(lower, sigma.as_mut(), Par::rayon(0));
        solve_upper_triangular_in_place(lower.transpose(), sigma.as_mut(), Par::rayon(0));

        let mut grad = vec![[0.0f64; 3]; nat];
        let half_inv_f = 0.5 / f;

        for k in 0..n {
            for l in (k + 1)..n {
                if points[k].owner == points[l].owner {
                    continue;
                }
                let d = distance(points[k].position, points[l].position);
                let combined = combined_zeta(points[k].zeta, points[l].zeta);
                let scale = 2.0
                    * half_inv_f
                    * sigma[(k, 0)]
                    * sigma[(l, 0)]
                    * gaussian_coulomb_derivative(combined, d);
                for axis in 0..3 {
                    let step = scale * (points[k].position[axis] - points[l].position[axis]) / d;
                    grad[points[k].owner][axis] += step;
                    grad[points[l].owner][axis] -= step;
                }
            }
        }

        for (k, point) in points.iter().enumerate() {
            let self_scale = half_inv_f
                * sigma[(k, 0)]
                * sigma[(k, 0)]
                * (-point.zeta * (2.0 / std::f64::consts::PI).sqrt()
                    / (point.switch * point.switch));
            if self_scale == 0.0 {
                continue;
            }
            for (other, &other_center) in positions.iter().enumerate() {
                if other == point.owner {
                    continue;
                }
                let d = distance(point.position, other_center);
                let h = element_switch(d, radii[other]);
                if h <= 0.0 || h >= 1.0 {
                    continue;
                }
                let df_dd = point.switch / h * element_switch_derivative(d, radii[other]);
                let scale = self_scale * df_dd;
                for axis in 0..3 {
                    let unit = (point.position[axis] - other_center[axis]) / d;
                    grad[point.owner][axis] += scale * unit;
                    grad[other][axis] -= scale * unit;
                }
            }
        }

        for (k, point) in points.iter().enumerate() {
            for (atom, &center) in positions.iter().enumerate() {
                if atom == point.owner {
                    continue;
                }
                let d = distance(point.position, center);
                let scale =
                    sigma[(k, 0)] * charges[atom] * gaussian_coulomb_derivative(point.zeta, d);
                for axis in 0..3 {
                    let unit = (point.position[axis] - center[axis]) / d;
                    grad[point.owner][axis] += scale * unit;
                    grad[atom][axis] -= scale * unit;
                }
            }
        }

        Ok(grad)
    }

    pub(super) fn build_state(
        model: &crate::solvation::AlpbModel,
        positions: &[[f64; 3]],
        atomic_numbers: &[u8],
        grid_size: usize,
    ) -> Result<CpcmState> {
        let radii: Vec<f64> = atomic_numbers
            .iter()
            .map(|&z| Ok(CAVITY_RADIUS_SCALE * model.vdw_radius_of(z)?))
            .collect::<Result<Vec<f64>>>()?;
        let points = build_cavity(positions, &radii, grid_size)?;
        let n = points.len();
        let nat = positions.len();
        let f = conductor_factor(model.dielectric_constant);

        let a = cavity_operator(&points);
        let mut b = Mat::<f64>::zeros(n, nat);
        for (k, point) in points.iter().enumerate() {
            for (atom, &center) in positions.iter().enumerate() {
                b[(k, atom)] = gaussian_coulomb(point.zeta, distance(point.position, center));
            }
        }

        let llt = a
            .llt(Side::Lower)
            .map_err(|err| GxtbError::InvalidInput(format!("CPCM legacy: not SPD ({err:?})")))?;
        let lower = llt.L();
        let mut x = b.clone();
        solve_lower_triangular_in_place(lower, x.as_mut(), Par::rayon(0));
        solve_upper_triangular_in_place(lower.transpose(), x.as_mut(), Par::rayon(0));

        let mut operator = vec![vec![0.0f64; nat]; nat];
        for i in 0..nat {
            for j in 0..nat {
                let mut sum = 0.0;
                for k in 0..n {
                    sum += b[(k, i)] * x[(k, j)];
                }
                operator[i][j] = -f * sum;
            }
        }
        for i in 0..nat {
            for j in (i + 1)..nat {
                let mean = 0.5 * (operator[i][j] + operator[j][i]);
                operator[i][j] = mean;
                operator[j][i] = mean;
            }
        }

        Ok(CpcmState {
            operator,
            cavity_points: n,
            dielectric: model.dielectric_constant,
        })
    }
}

#[cfg(test)]
mod zeta_probe {
    use super::*;

    /// CALIBRATION TOOL, not a gate: regenerates the `zeta_constant` table by
    /// root-finding the per-grid ζ with `1ᵀA⁻¹1 = 1` on the unit sphere.
    /// Run with `cargo test zeta_probe -- --ignored --nocapture` after adding
    /// a Lebedev grid.
    #[test]
    #[ignore = "calibration tool; regenerates the zeta_constant table"]
    fn probe_optimal_zeta() {
        for grid in [110usize, 230, 302] {
            let (dirs, weights) = crate::solvation::lebedev::lebedev_grid(grid).unwrap();
            let n = dirs.len();
            let energy_for = |zeta: f64| -> f64 {
                let mut a = Mat::<f64>::zeros(n, n);
                let zk: Vec<f64> = weights.iter().map(|w| zeta / w.abs().sqrt()).collect();
                for k in 0..n {
                    a[(k, k)] = zk[k] * (2.0 / std::f64::consts::PI).sqrt();
                    for l in (k + 1)..n {
                        let d = distance(dirs[k], dirs[l]);
                        let combined = combined_zeta(zk[k], zk[l]);
                        let v = gaussian_coulomb(combined, d);
                        a[(k, l)] = v;
                        a[(l, k)] = v;
                    }
                }
                let llt = a.llt(Side::Lower).unwrap();
                let lower = llt.L();
                let mut x = Mat::<f64>::zeros(n, 1);
                for k in 0..n {
                    x[(k, 0)] = 1.0;
                }
                solve_lower_triangular_in_place(lower, x.as_mut(), Par::rayon(0));
                solve_upper_triangular_in_place(lower.transpose(), x.as_mut(), Par::rayon(0));
                let mut sum = 0.0;
                for k in 0..n {
                    sum += x[(k, 0)];
                }
                sum // should be 1.0 (unit sphere, B=1) for the exact conductor
            };
            // bisect on zeta in [1, 20]
            let (mut lo, mut hi) = (1.0f64, 20.0f64);
            let f_lo = energy_for(lo) - 1.0;
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                let f_mid = energy_for(mid) - 1.0;
                if (f_mid > 0.0) == (f_lo > 0.0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            eprintln!(
                "ZETA_PROBE grid={grid} zeta={:.12} capacity={:.12}",
                0.5 * (lo + hi),
                energy_for(0.5 * (lo + hi))
            );
        }
    }
}
