// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `[experimental]` COSMO surface segments, σ-averaging and σ-profiles — the
//! input half of the CPCM-X restoring free energy.
//!
//! # Provenance — read this before you use a number from here
//!
//! This module is transcribed from **grimme-lab/CPCM-X v1.1.0**
//! (`reference/cpcmx`, LGPL-3.0-or-later, absorbed into this GPL-3.0-or-later
//! work the same way the ALPB tables were taken from xtb):
//! `src/cpcmx/sigma_av.f90` (`average_one_charge`, `ortho_charge`) and
//! `src/cpcmx/profile.f90` (`single_sigma`, `split_sigma`).
//!
//! **The averaging radius `r_av` and every other constant these routines
//! consume are FITTED CONSTANTS FROM ANOTHER METHOD.** `load_param`
//! (`reference/cpcmx/src/cpcmx/initialize.f90:322`) carries internal parameter
//! sets for the method `"xtb"` (GFN2-xTB) alone and makes every other method a
//! `fatal_error`; the alternative `gtb` set that ships as
//! `reference/cpcmx/DB/gtb/crs.param_*` was fitted to a TURBOMOLE COSMO surface
//! seeded by a P-gTB density (see [`crate::solvation::cosmors`] for the exact
//! route), **not** to this crate's g-xTB Mulliken charges on a SWIG cavity.
//! Either way the constants were fitted somewhere else and transferred here.
//! The refit route is [`crate::param_fit`].
//!
//! # Units
//!
//! Everything in this module is in the REFERENCE's units — Ångström for
//! lengths, Å² for areas, e/Å² for charge densities — because the fitted
//! constants are. The conversion from the crate's atomic units happens once, at
//! [`SurfaceSegments::from_cavity`], and nowhere else.
//!
//! # What is and is not differentiable here
//!
//! [`single_sigma`] is **not** a plain histogram: `profile.f90:128-133` splits
//! each segment's area LINEARLY between the two bins that bracket its charge
//! density, so the profile is a continuous, piecewise-linear function of every
//! `σ_k` — `C⁰` but not `C¹`, with kinks exactly at the 51 bin centres. A
//! `dE/dR` taken through a σ-profile therefore exists almost everywhere and is
//! discontinuous on a measure-zero set. This module does not provide that
//! derivative, and it does not need to: the CPCM-X energy this crate computes
//! does **not** route through the profile at all (see
//! [`crate::solvation::cosmors`]), which is a fact about the reference, not a
//! simplification — `reference/cpcmx/src/cpcmx/cpxcalc.f90:216`
//! (`calculate_cpcmx`) calls the segment-wise `compute_solvent`/`compute_solute`
//! of `crs.f90`, while `calc_sigma`/`split_sigma` only produce the printed
//! `*_sigma.txt` diagnostics and feed the SAC models, every one of which is a
//! `fatal_error("… not implemented yet")` in v1.1.0
//! (`cpxcalc.f90:186-192`).

use crate::error::{GxtbError, Result};
use crate::jet::scalar::{LhsOps, Scalar};

/// Bohr → Ångström, the value the reference uses
/// (`reference/cpcmx/src/cpcmx/globals.f90:24`, `BtoA`). Transcribed rather
/// than taken from this crate's own (more accurate) constant, because the
/// fitted parameters were produced with THIS number and a "better" constant
/// would silently move every transferred value.
pub const BOHR_TO_ANGSTROM: f64 = 0.529177;

/// Number of σ-profile bins (`profile.f90:113`, `n_sig`).
pub const PROFILE_BINS: usize = 51;
/// Bin spacing in e/Å² (`profile.f90:116`, `punit`).
pub const PROFILE_STEP: f64 = 0.001;
/// Half-width of the profile window in e/Å² (`profile.f90:112`, `sig_width`).
pub const PROFILE_HALF_WIDTH: f64 = 0.025;
/// Width of the hydrogen-bond probability Gaussian (`profile.f90:180`, `s_0`).
const HB_PROBABILITY_WIDTH: f64 = 0.007;
/// Orthogonalization coefficient (`sigma_av.f90:82`).
const ORTHO_COEFFICIENT: f64 = 0.816;

/// The charge density at the centre of bin `index`
/// (`profile.f90:121`, `counter(i) = -sig_width + punit*i`).
#[must_use]
pub fn profile_bin_centre(index: usize) -> f64 {
    -PROFILE_HALF_WIDTH + PROFILE_STEP * index as f64
}

/// The 51 bin centres, in e/Å².
#[must_use]
pub fn profile_grid() -> [f64; PROFILE_BINS] {
    std::array::from_fn(profile_bin_centre)
}

/// One COSMO surface segment, in the reference's units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment<T = f64> {
    /// Index of the atom the segment rides on.
    pub owner: usize,
    /// Segment centre (Å).
    pub position: [T; 3],
    /// Segment area (Å²).
    pub area: T,
    /// Raw screening charge density `σ_u` (e/Å²) — the reference's `su`.
    pub charge_density: T,
}

/// A molecule's COSMO surface plus the σ-averaged densities built on it.
#[derive(Clone, Debug)]
pub struct SurfaceSegments {
    /// The segments themselves.
    pub segments: Vec<Segment>,
    /// Atomic numbers of the atoms the segments ride on (index = atom).
    pub atomic_numbers: Vec<u8>,
    /// Atom positions (Å), same indexing.
    pub atom_positions: Vec<[f64; 3]>,
    /// `sv`: densities averaged over `r_av` (`sigma_av.f90:41`).
    pub averaged: Vec<f64>,
    /// `svt`: the orthogonalized density `sv0 − 0.816·sv` (`sigma_av.f90:76`).
    pub orthogonalized: Vec<f64>,
}

impl SurfaceSegments {
    /// Total cavity area (Å²).
    #[must_use]
    pub fn total_area(&self) -> f64 {
        self.segments.iter().map(|segment| segment.area).sum()
    }

    /// Total apparent surface charge `Σ_k σ_k A_k` (e).
    #[must_use]
    pub fn total_charge(&self) -> f64 {
        self.segments
            .iter()
            .map(|segment| segment.area * segment.charge_density)
            .sum()
    }

    /// Build the averaged (`sv`) and orthogonalized (`svt`) densities.
    ///
    /// `average_one_charge` is called at `r_av` and at `2·r_av`, and
    /// `ortho_charge` combines them — exactly `cpxcalc.f90:291-299`.
    pub fn with_averaging(mut self, averaging_radius: f64) -> Result<Self> {
        if !(averaging_radius > 0.0) || !averaging_radius.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "CPCM-X: the σ-averaging radius must be a finite positive length, got \
                 {averaging_radius}"
            )));
        }
        let raw: Vec<f64> = self
            .segments
            .iter()
            .map(|segment| segment.charge_density)
            .collect();
        let short = average_charge_density(&self.segments, &raw, averaging_radius);
        let long = average_charge_density(&self.segments, &raw, 2.0 * averaging_radius);
        self.orthogonalized = long
            .iter()
            .zip(short.iter())
            .map(|(&far, &near)| far - ORTHO_COEFFICIENT * near)
            .collect();
        self.averaged = short;
        Ok(self)
    }

    /// The segments' COSMO surface built from this crate's CPCM cavity at the
    /// CONDUCTOR limit, converted into the reference's units.
    ///
    /// The conductor limit (`f = 1`, i.e. `ε = ∞`) is not a choice: CPCM-X's
    /// first step is a COSMO calculation at `epsilon=infinity`
    /// (`reference/cpcmx/src/cpcmx/qc_calc.f90:322`, and every shipped
    /// `.cosmo` header says `epsilon=infinity`), and the restoring free energy
    /// is precisely what converts that ideal conductor into a real solvent.
    /// Feeding it a finite-ε surface would double-count the screening.
    pub fn from_cavity(
        owners: &[usize],
        positions_bohr: &[[f64; 3]],
        areas_bohr2: &[f64],
        charges: &[f64],
        atomic_numbers: &[u8],
        atom_positions_bohr: &[[f64; 3]],
    ) -> Result<Self> {
        if owners.len() != positions_bohr.len()
            || owners.len() != areas_bohr2.len()
            || owners.len() != charges.len()
        {
            return Err(GxtbError::InvalidInput(
                "CPCM-X: the cavity arrays disagree in length".to_string(),
            ));
        }
        let angstrom2_per_bohr2 = BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM;
        let mut segments = Vec::with_capacity(owners.len());
        for index in 0..owners.len() {
            let area = areas_bohr2[index] * angstrom2_per_bohr2;
            if !(area > 0.0) || !area.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "CPCM-X: cavity segment {index} has a non-physical area {area} Å²"
                )));
            }
            segments.push(Segment {
                owner: owners[index],
                position: [
                    positions_bohr[index][0] * BOHR_TO_ANGSTROM,
                    positions_bohr[index][1] * BOHR_TO_ANGSTROM,
                    positions_bohr[index][2] * BOHR_TO_ANGSTROM,
                ],
                area,
                charge_density: charges[index] / area,
            });
        }
        Ok(Self {
            segments,
            atomic_numbers: atomic_numbers.to_vec(),
            atom_positions: atom_positions_bohr
                .iter()
                .map(|position| {
                    [
                        position[0] * BOHR_TO_ANGSTROM,
                        position[1] * BOHR_TO_ANGSTROM,
                        position[2] * BOHR_TO_ANGSTROM,
                    ]
                })
                .collect(),
            averaged: Vec::new(),
            orthogonalized: Vec::new(),
        })
    }
}

/// `average_one_charge` (`reference/cpcmx/src/cpcmx/sigma_av.f90:41`).
///
/// ```text
///   r_u²  = A_j/π
///   w_ij  = (r_u² r_av²)/(r_u² + r_av²) · exp(−d_ij²/(r_u² + r_av²))
///   σ̄_i  = Σ_j w_ij σ_j / Σ_j w_ij
/// ```
///
/// The `j = i` term is INCLUDED, as it is in the reference; dropping it would
/// remove a segment's own (largest) weight.
/// The σ-averaged and orthogonalized densities of a segment set, generic over
/// the scalar.
///
/// This is [`SurfaceSegments::with_averaging`]'s body with the type opened up:
/// a short average at `r_av`, a long one at `2·r_av`, and
/// `σ̃ = σ_long − 0.816·σ_short`. It is the first link of the restoring free
/// energy's geometry chain, and the whole chain is smooth, which is why the
/// derivative exists in closed form.
pub fn averaged_densities<T: Scalar>(
    segments: &[Segment<T>],
    averaging_radius: f64,
) -> Result<(Vec<T>, Vec<T>)>
where
    f64: LhsOps<T>,
{
    averaged_densities_with(segments, averaging_radius, None)
}

/// A caller-held averaging weight: `known(pass, target, source)` for the
/// short (`pass = 0`, radius `r_av`) and long (`pass = 1`, `2·r_av`) average,
/// or `None` to have [`average_charge_density_with`] evaluate it.
pub(crate) type KnownAveragingWeight<'a, T> = &'a dyn Fn(usize, usize, usize) -> Option<T>;

/// [`averaged_densities`] with weights the caller already holds (design §12
/// CPCM-X performance): every weight `known` returns must be, bit for bit, the one
/// [`averaging_weight`] would evaluate for that target, source and radius.
pub(crate) fn averaged_densities_with<T: Scalar>(
    segments: &[Segment<T>],
    averaging_radius: f64,
    known: Option<KnownAveragingWeight<'_, T>>,
) -> Result<(Vec<T>, Vec<T>)>
where
    f64: LhsOps<T>,
{
    if !(averaging_radius > 0.0) || !averaging_radius.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "CPCM-X: the σ-averaging radius must be a finite positive length, got \
             {averaging_radius}"
        )));
    }
    let raw: Vec<T> = segments
        .iter()
        .map(|segment| segment.charge_density)
        .collect();
    let short_known = |target: usize, source: usize| known.and_then(|k| k(0, target, source));
    let long_known = |target: usize, source: usize| known.and_then(|k| k(1, target, source));
    let short = average_charge_density_with(
        segments,
        &raw,
        averaging_radius,
        known.map(|_| &short_known as &dyn Fn(usize, usize) -> Option<T>),
    );
    let long = average_charge_density_with(
        segments,
        &raw,
        double_f64(averaging_radius),
        known.map(|_| &long_known as &dyn Fn(usize, usize) -> Option<T>),
    );
    let orthogonalized = long
        .iter()
        .zip(short.iter())
        .map(|(&far, &near)| far - near * ORTHO_COEFFICIENT)
        .collect();
    Ok((short, orthogonalized))
}

/// `2·x`, outside any `where f64: LhsOps<T>` scope (design §1.2).
#[inline]
fn double_f64(x: f64) -> f64 {
    2.0 * x
}

/// `radius²`, computed OUTSIDE any `where f64: LhsOps<T>` scope.
///
/// Inside such a scope `f64 * f64` resolves against the param-env candidate
/// `f64: Mul<T>` and fails to compile (design §1.2, the `LhsOps` pitfall); the
/// fix on record is to hoist pure-`f64` arithmetic into a non-generic helper.
#[inline]
fn square_f64(x: f64) -> f64 {
    x * x
}

pub(crate) fn average_charge_density<T: Scalar>(
    segments: &[Segment<T>],
    raw: &[T],
    radius: f64,
) -> Vec<T>
where
    f64: LhsOps<T>,
{
    average_charge_density_with(segments, raw, radius, None)
}

/// [`average_charge_density`] taking every weight `known(target, source)`
/// returns instead of evaluating it; each must be, bit for bit, the
/// [`averaging_weight`] of that target and source at this radius. The
/// accumulation is unchanged — every source in order, known or evaluated.
pub(crate) fn average_charge_density_with<T: Scalar>(
    segments: &[Segment<T>],
    raw: &[T],
    radius: f64,
    known: Option<&dyn Fn(usize, usize) -> Option<T>>,
) -> Vec<T>
where
    f64: LhsOps<T>,
{
    let radius2 = square_f64(radius);
    let mut averaged = vec![T::from_f64(0.0); segments.len()];
    // Pre-compute the per-j constants: they do not depend on i.
    let shapes: Vec<(T, T)> = segments
        .iter()
        .map(|segment| averaging_shape(segment, radius2))
        .collect();
    for (i, target) in segments.iter().enumerate() {
        let mut numerator = T::from_f64(0.0);
        let mut denominator = T::from_f64(0.0);
        for (j, source) in segments.iter().enumerate() {
            let weight = match known.and_then(|known| known(i, j)) {
                Some(weight) => weight,
                None => averaging_weight(target, source, shapes[j]),
            };
            numerator += raw[j] * weight;
            denominator += weight;
        }
        averaged[i] = numerator / denominator;
    }
    averaged
}

/// [`average_charge_density`] of SEVERAL charge-density vectors on ONE
/// segment geometry: every weight is evaluated once and applied to each
/// `raws[s]` in turn (design §12 (CPCM-X performance)).
///
/// For each `s` the arithmetic is the single-vector loop's, operation for
/// operation: the weight of every source in source order into `numerator[s]`,
/// the same `denominator`, the same division. A weight reads only the
/// target's position and the source's position and area, so `result[s]` is,
/// bit for bit, `average_charge_density(segments_s, raws[s], radius)` for any
/// segment set `segments_s` whose positions and areas are `segments`' in every
/// bit — the caller's precondition, and the caller's to check.
pub(crate) fn average_charge_density_many<T: Scalar>(
    segments: &[Segment<T>],
    raws: &[Vec<T>],
    radius: f64,
) -> Vec<Vec<T>>
where
    f64: LhsOps<T>,
{
    let radius2 = square_f64(radius);
    let mut averaged = vec![vec![T::from_f64(0.0); segments.len()]; raws.len()];
    let shapes: Vec<(T, T)> = segments
        .iter()
        .map(|segment| averaging_shape(segment, radius2))
        .collect();
    let mut numerators = vec![T::from_f64(0.0); raws.len()];
    for (i, target) in segments.iter().enumerate() {
        for numerator in numerators.iter_mut() {
            *numerator = T::from_f64(0.0);
        }
        let mut denominator = T::from_f64(0.0);
        for (j, source) in segments.iter().enumerate() {
            let weight = averaging_weight(target, source, shapes[j]);
            for (numerator, raw) in numerators.iter_mut().zip(raws.iter()) {
                *numerator += raw[j] * weight;
            }
            denominator += weight;
        }
        for (set, numerator) in averaged.iter_mut().zip(numerators.iter()) {
            set[i] = *numerator / denominator;
        }
    }
    averaged
}

/// [`averaged_densities`] of several charge-density vectors on ONE segment
/// geometry (see [`average_charge_density_many`] for the precondition that
/// makes entry `s` the single-set result bit for bit): per vector, the short
/// average and `σ̃ = σ_long − 0.816·σ_short`.
pub(crate) fn averaged_densities_many<T: Scalar>(
    segments: &[Segment<T>],
    raws: &[Vec<T>],
    averaging_radius: f64,
) -> Result<Vec<(Vec<T>, Vec<T>)>>
where
    f64: LhsOps<T>,
{
    if !(averaging_radius > 0.0) || !averaging_radius.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "CPCM-X: the σ-averaging radius must be a finite positive length, got \
             {averaging_radius}"
        )));
    }
    let short = average_charge_density_many(segments, raws, averaging_radius);
    let long = average_charge_density_many(segments, raws, double_f64(averaging_radius));
    Ok(short
        .into_iter()
        .zip(long)
        .map(|(short, long)| {
            let orthogonalized = long
                .iter()
                .zip(short.iter())
                .map(|(&far, &near)| far - near * ORTHO_COEFFICIENT)
                .collect();
            (short, orthogonalized)
        })
        .collect())
}

/// A source segment's averaging shape at squared radius `radius2`:
/// `(r_u² r_av² / (r_u² + r_av²), r_u² + r_av²)` with `r_u² = A/π`.
pub(crate) fn averaging_shape<T: Scalar>(segment: &Segment<T>, radius2: f64) -> (T, T)
where
    f64: LhsOps<T>,
{
    let ru2 = segment.area / std::f64::consts::PI;
    let sum = ru2 + radius2;
    (ru2 * radius2 / sum, sum)
}

/// The averaging weight of `source` at `target`,
/// `prefactor · exp(−|r_s − r_t|² / sum)` for the source's
/// [`averaging_shape`] — the one expression every averaging evaluates.
pub(crate) fn averaging_weight<T: Scalar>(
    target: &Segment<T>,
    source: &Segment<T>,
    (prefactor, sum): (T, T),
) -> T
where
    f64: LhsOps<T>,
{
    let dx = source.position[0] - target.position[0];
    let dy = source.position[1] - target.position[1];
    let dz = source.position[2] - target.position[2];
    prefactor * (-((dx * dx + dy * dy + dz * dz) / sum)).exp()
}

/// `r_av²`, `(2 r_av)²` — the squared radii of the two averaging passes of
/// [`averaged_densities`], in pass order.
pub(crate) fn averaging_radii2(averaging_radius: f64) -> [f64; 2] {
    [
        square_f64(averaging_radius),
        square_f64(double_f64(averaging_radius)),
    ]
}

/// `single_sigma` (`reference/cpcmx/src/cpcmx/profile.f90:93`): the area-weighted
/// σ-profile, in Å² per bin.
///
/// Each segment's area is split LINEARLY between the two bins bracketing its
/// density, with the bin index clamped to `[0, 49]`. Both identities the gates
/// assert follow from that and hold for clamped segments too, because the two
/// weights are the linear Lagrange coefficients of the bracketing centres:
///
/// * `Σ_bins p(bin) = Σ_k A_k` exactly (the weights sum to 1);
/// * `Σ_bins centre(bin)·p(bin) = Σ_k A_k σ_k` exactly (linear interpolation
///   reproduces the abscissa).
///
/// # Errors
/// A dimension mismatch, a nonfinite density, or an invalid segment area.
pub fn single_sigma(densities: &[f64], areas: &[f64]) -> Result<[f64; PROFILE_BINS]> {
    sigma_profile(densities, areas, false)
}

pub(crate) fn physical_sigma(densities: &[f64], areas: &[f64]) -> Result<[f64; PROFILE_BINS]> {
    sigma_profile(densities, areas, true)
}

fn validate_profile_samples(densities: &[f64], areas: &[f64]) -> Result<()> {
    if densities.len() != areas.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "COSMO-RS sigma profile".into(),
            expected: format!("{} areas", densities.len()),
            actual: format!("{} areas", areas.len()),
        });
    }
    if densities.iter().any(|value| !value.is_finite())
        || areas.iter().any(|&area| !area.is_finite() || area < 0.0)
    {
        return Err(GxtbError::InvalidInput(
            "COSMO-RS sigma profiles need finite densities and finite nonnegative areas".into(),
        ));
    }
    Ok(())
}

fn sigma_profile(
    densities: &[f64],
    areas: &[f64],
    physical_area: bool,
) -> Result<[f64; PROFILE_BINS]> {
    validate_profile_samples(densities, areas)?;
    let grid = profile_grid();
    let mut profile = [0.0; PROFILE_BINS];
    for (&density, &area) in densities.iter().zip(areas) {
        add_segment_to_profile(&mut profile, &grid, density, area, physical_area);
    }
    Ok(profile)
}

fn add_segment_to_profile(
    profile: &mut [f64; PROFILE_BINS],
    grid: &[f64; PROFILE_BINS],
    density: f64,
    area: f64,
    physical_area: bool,
) {
    let density = if physical_area {
        density.clamp(grid[0], grid[PROFILE_BINS - 1])
    } else {
        density
    };
    let boundary = grid
        .partition_point(|&centre| centre <= density)
        .clamp(1, PROFILE_BINS - 1);
    let lower = boundary - 1;
    let upper_weight = (density - grid[lower]) / (grid[boundary] - grid[lower]);
    profile[lower] += area * (1.0 - upper_weight);
    profile[boundary] += area * upper_weight;
}

/// Which hydrogen-bonding profile a segment belongs to
/// (`profile.f90:145`, `split_sigma`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HydrogenBondGroup {
    /// Everything that is not an OH or OT donor/acceptor.
    Nh,
    /// Hydroxyl-type.
    Oh,
    /// "Other" (N–H, F, ether/carbonyl oxygen).
    Ot,
}

/// The three-way split σ-profile, `[NH, OH, OT]`
/// (`reference/cpcmx/src/cpcmx/profile.f90:143`).
///
/// Each group's profile is scaled by the hydrogen-bond probability
/// `p(σ) = 1 − exp(−σ²/(2 s_0²))` and the complement is moved into NH, so the
/// three profiles still sum to [`single_sigma`] bin by bin — which is the third
/// identity the gates assert.
///
/// **Deviation from the reference, stated rather than hidden.**
/// `profile.f90:191` selects the group from `elements(ident(i))`, i.e. from the
/// element of the segment's own atom, but `bonding.f90:118-152` (`hb_grouping`)
/// fills `hb_group` by indexing a SEGMENT loop variable into an ATOM-indexed
/// bond matrix and then writes `hb_group(j)` for that segment index. Here the
/// grouping is a property of the ATOM (computed once per atom and broadcast to
/// its segments), which is what the model means. This function is diagnostic in
/// both codes — see the module docs — so nothing energetic depends on it.
///
/// # Errors
/// A dimension mismatch, a nonfinite density, or an invalid segment area.
pub fn split_sigma(
    densities: &[f64],
    areas: &[f64],
    groups: &[HydrogenBondGroup],
) -> Result<[[f64; PROFILE_BINS]; 3]> {
    split_sigma_profile(densities, areas, groups, false)
}

pub(crate) fn split_physical_sigma(
    densities: &[f64],
    areas: &[f64],
    groups: &[HydrogenBondGroup],
) -> Result<[[f64; PROFILE_BINS]; 3]> {
    split_sigma_profile(densities, areas, groups, true)
}

fn split_sigma_profile(
    densities: &[f64],
    areas: &[f64],
    groups: &[HydrogenBondGroup],
    physical_area: bool,
) -> Result<[[f64; PROFILE_BINS]; 3]> {
    validate_profile_samples(densities, areas)?;
    if groups.len() != densities.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "COSMO-RS split sigma profile".into(),
            expected: format!("{} groups", densities.len()),
            actual: format!("{} groups", groups.len()),
        });
    }
    let grid = profile_grid();
    let mut profiles = [[0.0; PROFILE_BINS]; 3];
    for ((&density, &area), &group) in densities.iter().zip(areas).zip(groups) {
        let slot = match group {
            HydrogenBondGroup::Nh => 0,
            HydrogenBondGroup::Oh => 1,
            HydrogenBondGroup::Ot => 2,
        };
        add_segment_to_profile(&mut profiles[slot], &grid, density, area, physical_area);
    }
    for bin in 0..PROFILE_BINS {
        let sigma = PROFILE_STEP * bin as f64 - PROFILE_HALF_WIDTH;
        let probability =
            1.0 - (-(sigma * sigma) / (2.0 * HB_PROBABILITY_WIDTH * HB_PROBABILITY_WIDTH)).exp();
        let nh = profiles[0][bin] + (profiles[1][bin] + profiles[2][bin]) * (1.0 - probability);
        let oh = profiles[1][bin] * probability;
        let ot = profiles[2][bin] * probability;
        profiles[0][bin] = nh;
        profiles[1][bin] = oh;
        profiles[2][bin] = ot;
    }
    Ok(profiles)
}

/// Assign each segment to a hydrogen-bonding group from its atom's element and
/// the sign of its charge density (`profile.f90:191-262`).
#[must_use]
pub fn segment_hydrogen_bond_groups(
    segments: &[Segment],
    densities: &[f64],
    atom_groups: &[HydrogenBondGroup],
    atomic_numbers: &[u8],
) -> Vec<HydrogenBondGroup> {
    segments
        .iter()
        .zip(densities.iter())
        .map(|(segment, &density)| {
            let group = atom_groups[segment.owner];
            match atomic_numbers[segment.owner] {
                // O, N, F act as ACCEPTORS: only positive σ counts.
                7..=9 if density > 0.0 => group,
                // H acts as a DONOR: only negative σ counts.
                1 if density < 0.0 => group,
                _ => HydrogenBondGroup::Nh,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigma_profile_slopes_follow_the_two_adjacent_bin_intervals() {
        let grid = profile_grid();
        let delta = PROFILE_STEP * 2.0_f64.powi(-12);
        let area = 2.5;
        let mut maximum_slope_error = 0.0_f64;
        let mut conservation_error = 0.0_f64;
        for j in 0..PROFILE_BINS {
            let node = grid[j];
            let center = single_sigma(&[node], &[area]).unwrap();
            assert_eq!(center[j], area);
            assert_eq!(center.iter().sum::<f64>(), area);
            for direction in [-1.0, 1.0] {
                let offset = node + direction * delta;
                let raw = single_sigma(&[offset], &[area]).unwrap();
                let split = split_sigma(
                    &[offset, offset],
                    &[1.0, 1.5],
                    &[HydrogenBondGroup::Ot, HydrogenBondGroup::Oh],
                )
                .unwrap();
                let permuted = split_sigma(
                    &[offset, offset],
                    &[1.5, 1.0],
                    &[HydrogenBondGroup::Oh, HydrogenBondGroup::Ot],
                )
                .unwrap();
                assert_eq!(split, permuted);
                let lower = if direction < 0.0 {
                    j.saturating_sub(1)
                } else {
                    j.min(PROFILE_BINS - 2)
                };
                let slope = area / (grid[lower + 1] - grid[lower]);
                for k in 0..PROFILE_BINS {
                    let expected = if k == lower {
                        -slope
                    } else if k == lower + 1 {
                        slope
                    } else {
                        0.0
                    };
                    let derivative = (raw[k] - center[k]) / (offset - node);
                    maximum_slope_error =
                        maximum_slope_error.max((derivative - expected).abs() / slope);
                    assert!(
                        (split.iter().map(|group| group[k]).sum::<f64>() - raw[k]).abs() < 3.0e-12
                    );
                }
                conservation_error = conservation_error.max((raw.iter().sum::<f64>() - area).abs());
                let moment = raw
                    .iter()
                    .zip(grid)
                    .map(|(weight, sigma)| weight * sigma)
                    .sum::<f64>();
                assert!((moment - area * offset).abs() < 2.0e-14);
            }
        }
        for density in [-0.030, 0.030] {
            let raw = single_sigma(&[density], &[1.0]).unwrap();
            assert!(raw.iter().any(|&bin| bin < -4.9));
            let physical = physical_sigma(&[density], &[1.0]).unwrap();
            let by_group =
                split_physical_sigma(&[density], &[1.0], &[HydrogenBondGroup::Oh]).unwrap();
            let active = if density < 0.0 { 0 } else { PROFILE_BINS - 1 };
            assert_eq!(physical[active], 1.0);
            assert_eq!(physical.iter().sum::<f64>(), 1.0);
            assert!(physical.iter().all(|&bin| bin >= 0.0));
            assert!(by_group.iter().flatten().all(|&bin| bin >= 0.0));
            assert_eq!(by_group.iter().flatten().sum::<f64>(), 1.0);
        }
        assert!(maximum_slope_error < 1e-8 && conservation_error < 1e-12);
        eprintln!(
            "Sigma profile relative one-sided slope error {maximum_slope_error:.3e}, area error {conservation_error:.3e}"
        );
    }

    #[test]
    fn sigma_profiles_reject_misaligned_sample_vectors() {
        for result in [
            single_sigma(&[0.0], &[1.0, 2.0]),
            physical_sigma(&[0.0], &[1.0, 2.0]),
        ] {
            assert!(matches!(result, Err(GxtbError::DimensionMismatch { .. })));
        }
        for result in [
            split_sigma(&[0.0, 0.001], &[1.0, 2.0], &[HydrogenBondGroup::Nh]),
            split_physical_sigma(&[0.0, 0.001], &[1.0, 2.0], &[HydrogenBondGroup::Nh]),
        ] {
            assert!(matches!(result, Err(GxtbError::DimensionMismatch { .. })));
        }
        let two = physical_sigma(
            &[profile_bin_centre(25), profile_bin_centre(26)],
            &[1.0, 2.0],
        )
        .unwrap();
        assert_eq!(two[25], 1.0);
        assert_eq!(two[26], 2.0);
        assert_eq!(two.iter().sum::<f64>(), 3.0);
    }

    fn fixture() -> (Vec<f64>, Vec<f64>) {
        // Deliberately includes densities OUTSIDE the [-0.025, 0.025] window,
        // so the clamped branch is exercised by the conservation identities.
        let densities = vec![
            0.0, 0.0005, -0.0123, 0.0249, -0.0249, 0.041, -0.037, 0.0007123,
        ];
        let areas = vec![0.31, 0.12, 0.44, 0.09, 0.27, 0.51, 0.18, 0.33];
        (densities, areas)
    }

    /// HARD gate: the profile integrates to the cavity area, exactly.
    #[test]
    fn the_profile_conserves_area() {
        let (densities, areas) = fixture();
        let profile = single_sigma(&densities, &areas).unwrap();
        let total: f64 = areas.iter().sum();
        let binned: f64 = profile.iter().sum();
        let error = (binned - total).abs() / total;
        assert!(
            error <= 1.0e-15,
            "σ-profile area conservation: |Σ_bins − Σ_k A_k|/A = {error:e}"
        );
    }

    /// HARD gate: the profile's first moment reproduces the total surface
    /// charge, exactly — including for the clamped out-of-window segments.
    #[test]
    fn the_profile_conserves_charge() {
        let (densities, areas) = fixture();
        let profile = single_sigma(&densities, &areas).unwrap();
        let total: f64 = densities
            .iter()
            .zip(areas.iter())
            .map(|(&density, &area)| density * area)
            .sum();
        let binned: f64 = profile
            .iter()
            .enumerate()
            .map(|(bin, &value)| profile_bin_centre(bin) * value)
            .sum();
        let error = (binned - total).abs() / total.abs();
        assert!(
            error <= 1.0e-13,
            "σ-profile charge conservation: |Σ_bins σ·p − Σ_k A_k σ_k|/Q = {error:e}"
        );
    }

    /// The clamp is not vacuous in the fixture: at least one segment falls
    /// outside the window, which is what makes the two identities above a test
    /// of the linear extrapolation rather than of the interior case only.
    #[test]
    fn the_conservation_fixture_exercises_the_clamp() {
        let (densities, _) = fixture();
        let outside = densities
            .iter()
            .filter(|&&density| density.abs() > PROFILE_HALF_WIDTH)
            .count();
        assert!(outside >= 2, "the clamp branch is never taken: {outside}");
    }

    /// The split profiles sum, bin by bin, to the single profile — the
    /// probability weighting moves area between groups and creates none.
    #[test]
    fn the_split_profile_sums_to_the_single_profile() {
        let (densities, areas) = fixture();
        let groups = vec![
            HydrogenBondGroup::Nh,
            HydrogenBondGroup::Oh,
            HydrogenBondGroup::Ot,
            HydrogenBondGroup::Oh,
            HydrogenBondGroup::Nh,
            HydrogenBondGroup::Ot,
            HydrogenBondGroup::Oh,
            HydrogenBondGroup::Nh,
        ];
        let single = single_sigma(&densities, &areas).unwrap();
        let split = split_sigma(&densities, &areas, &groups).unwrap();
        let mut worst = 0.0f64;
        for bin in 0..PROFILE_BINS {
            let sum = split[0][bin] + split[1][bin] + split[2][bin];
            worst = worst.max((sum - single[bin]).abs());
        }
        assert!(
            worst <= 1.0e-14,
            "split profiles do not sum to the single profile: {worst:e} Å²"
        );
    }

    /// σ-averaging is a normalized convex combination, so a CONSTANT density
    /// field must come back unchanged at any radius — the identity that
    /// catches a wrong normalization in the weight.
    #[test]
    fn averaging_reproduces_a_constant_field() {
        let segments: Vec<Segment> = (0..12)
            .map(|index| Segment {
                owner: index % 3,
                position: [index as f64 * 0.37, (index % 5) as f64 * 0.51, 0.13],
                area: 0.2 + 0.01 * index as f64,
                charge_density: 0.004,
            })
            .collect();
        let raw = vec![0.004; segments.len()];
        for radius in [0.3, 0.7, 1.3] {
            let averaged = average_charge_density(&segments, &raw, radius);
            let worst = averaged
                .iter()
                .map(|value| (value - 0.004).abs())
                .fold(0.0f64, f64::max);
            assert!(worst <= 1.0e-17, "r_av = {radius}: drift {worst:e}");
        }
    }

    /// A single segment lands entirely in the bin it belongs to when it sits
    /// exactly on a bin centre — the alignment check that a half-bin offset
    /// would fail.
    #[test]
    fn a_segment_on_a_bin_centre_lands_in_one_bin() {
        let profile = single_sigma(&[profile_bin_centre(30)], &[1.0]).unwrap();
        for (bin, &value) in profile.iter().enumerate() {
            let expected = if bin == 30 { 1.0 } else { 0.0 };
            assert!(
                (value - expected).abs() <= 1.0e-15,
                "bin {bin}: {value} (expected {expected})"
            );
        }
    }
}
