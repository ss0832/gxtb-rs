// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The Hall response of a periodic reference (design §8.9 (the Hall conductance)) —
//! `Response<Current, E>` in the §20 algebra.
//!
//! The sheet conductance follows D. J. Thouless, M. Kohmoto, M. P. Nightingale
//! and M. den Nijs, *Phys. Rev. Lett.* **49**, 405 (1982),
//! [DOI](https://doi.org/10.1103/PhysRevLett.49.405). The oriented link
//! determinant and plaquette phase follow T. Fukui, Y. Hatsugai and H. Suzuki,
//! *J. Phys. Soc. Jpn.* **74**, 1674–1677 (2005),
//! [DOI](https://doi.org/10.1143/JPSJ.74.1674). The two-offset stack check,
//! nonorthogonal AO link and diagnostics below are project-specific.
//!
//! # Why this is the electric half of the Hall observable
//!
//! `dfpt::field` answers `Response<Polarization, E>` (`ε∞`, `Z*`, `β`) and
//! `dfpt::berry` answers `Polarization` itself. Neither is the Hall response:
//! the Hall conductivity is a CURRENT per field, and its intrinsic part is not
//! a property of the energy at all but of the GEOMETRY of the occupied Bloch
//! manifold — the Berry curvature. The observable here is
//!
//! ```text
//!   σ_ab = −(e²/ħ) (1/V) Σ_n ∫_BZ f_n(k) Ω^{ab}_n(k) d³k/(2π)³
//! ```
//!
//! and for an isolated FILLED manifold the integral is quantized: the
//! Thouless–Kohmoto–Nightingale–den Nijs integer
//!
//! ```text
//!   C_ab = (1/2π) ∫ Ω^{ab} d²k ∈ ℤ,      σ_ab(2D) = C_ab e²/h.
//! ```
//!
//! # Lattice quantization and mesh resolution
//!
//! The curvature is NOT differenced. This module uses the Fukui–Hatsugai–Suzuki
//! lattice construction: on a plaquette of the `k` mesh, the product of the four
//! link determinants
//!
//! ```text
//!   U_a(k) = det[ C(k)ᴴ S(k, k+b_a) C(k+b_a) ]   (occupied block, unit modulus)
//!   F_ab(k) = Arg[ U_a(k) U_b(k+b_a) U_a(k+b_b)⁻¹ U_b(k)⁻¹ ] ∈ (−π, π]
//!   C_ab    = (1/2π) Σ_k F_ab(k)
//! ```
//!
//! is an integer up to roundoff on a periodic mesh with defined links. This
//! algebraic quantization does not establish the continuum Chern number.
//! Unresolved phase winding can cross a principal-phase branch between mesh
//! points and produce a different integer. Gap, link and mesh diagnostics
//! therefore remain necessary. The link deficit `1 − |det M|` is reported;
//! a link below [`MINIMUM_LINK_MODULUS`] is refused.
//!
//! # The sign convention, stated because both appear in the literature
//!
//! The lattice construction fixes the Berry connection as `A_μ = −Im ln U_μ`,
//! i.e. the discretization of `A_μ = −i⟨u|∂_μ u⟩`, and the plaquette above
//! orients `a → b`. The textbook Chern numbers of the Qi–Wu–Zhang model
//! (`C = −1` for `0 < m < 2`) are quoted with the OPPOSITE connection sign,
//! `A_μ = +i⟨u|∂_μ u⟩`, so this module returns `+1` there. Nothing physical
//! distinguishes the two: the conductivity sign follows the current and field
//! orientation the caller applies, and a plane given as `(b, a)` instead of
//! `(a, b)` flips it as well. What is convention-independent — and what the
//! gates assert — is that `|C| = 1` in both topological regions, that the sign
//! FLIPS with the sign of the mass, and that `C = 0` outside them.
//!
//! # The gauge
//!
//! The link is [`link_overlap`] and coefficients use the cell gauge
//! (`C(k+G) = C(k)`). Folded geometry-response images use the midpoint
//! `CONV-POS` link. Unaliased off-grid images use endpoint-metric polar
//! transport of that link, retaining the same infinitesimal position
//! operator. The finite-step discretizations differ at second order.
//!
//! # What this module does NOT do
//!
//! - It does not converge a finite electric field. The intrinsic Hall response
//!   is a ground-state geometric quantity; a finite-field (electric-enthalpy)
//!   SCF is a different object and is not built.
//! - It does not produce a quantum Hall STAIRCASE by itself. That needs the
//!   magnetic supercell of design §8.8 (the commensurate-flux magnetic supercell) to break time
//!   reversal with a commensurate flux; this module is the half that turns the
//!   resulting bands into `σ_xy`, and it is written so that it takes any
//!   occupied manifold, including that one, through [`OccupiedManifold`].
//! - It does not give the extrinsic (skew-scattering, side-jump) contributions,
//!   which need a scattering time this model does not carry.
//! - A partially filled manifold is REFUSED: the Chern number of a metal is not
//!   defined, and the anomalous Hall integral of one needs the Fermi-surface
//!   term this module does not assemble.

use faer::Mat;
use faer::c64;

use crate::error::{GxtbError, Result};

use super::berry::{MINIMUM_LINK_MODULUS, link_overlap};
use super::dk_sternheimer::BlochImages;

/// `e²/h` in SI siemens — the conductance quantum divided by two.
///
/// `e²/h = 3.874045865…e-5 S` (CODATA: the von Klitzing constant
/// `R_K = h/e² ≈ 25812.80745 Ω`; the revised SI fixes `e` and `h` exactly).
/// Reported alongside the integer so a caller never has to
/// guess which convention the number is in.
pub const CONDUCTANCE_QUANTUM_E2_OVER_H: f64 = 1.602_176_634e-19 * 1.602_176_634e-19 / 6.626_070_15e-34;

/// An occupied Bloch manifold a Chern number can be computed on.
///
/// The trait exists so that the plaquette algebra has exactly one
/// implementation. The crystal supplies [`CrystalManifold`]; a synthetic
/// two-band model supplies its own in the tests, and the magnetic supercell of
/// design §8.8 will supply a third without touching the algebra.
pub trait OccupiedManifold {
    /// The occupied coefficients at a FRACTIONAL `k`, `nao × occupied`, in the
    /// cell gauge.
    fn occupied(&self, fractional: [f64; 3]) -> Result<Mat<c64>>;

    /// The finite-`b` overlap metric `S(k, k+b)`, `nao × nao`.
    fn link(&self, k_cartesian: [f64; 3], b_cartesian: [f64; 3]) -> Result<Mat<c64>>;

    /// Fractional → Cartesian `k`.
    fn cartesian_k(&self, fractional: [f64; 3]) -> [f64; 3];

    /// The reciprocal rows, so the mesh step `b_a = G_a / n_a` is built here
    /// rather than by the caller.
    fn reciprocal(&self) -> [[f64; 3]; 3];

    /// How many bands the occupied block carries.
    fn occupied_bands(&self) -> usize;
}

/// The crystal's occupied manifold: the converged BvK state's Bloch images.
pub struct CrystalManifold<'a> {
    images: &'a BlochImages,
    ao_position: &'a [[f64; 3]],
    occupied: usize,
}

impl<'a> CrystalManifold<'a> {
    /// # Errors
    /// [`GxtbError::InvalidInput`] for an empty occupied manifold, for an
    /// occupied count above the primitive basis size, or when the AO centre
    /// list does not match the primitive basis.
    pub fn new(
        images: &'a BlochImages,
        ao_position: &'a [[f64; 3]],
        occupied: usize,
    ) -> Result<Self> {
        if occupied == 0 {
            return Err(GxtbError::InvalidInput(
                "Chern number: no occupied bands, so there is no manifold to follow".to_string(),
            ));
        }
        if occupied > images.nao_primitive {
            return Err(GxtbError::InvalidInput(format!(
                "Chern number: {occupied} occupied bands in a primitive basis of \
                 {} functions",
                images.nao_primitive
            )));
        }
        if ao_position.len() != images.nao_primitive {
            return Err(GxtbError::DimensionMismatch {
                context: "Chern number: AO centres".to_string(),
                expected: format!("{} AO positions", images.nao_primitive),
                actual: format!("{}", ao_position.len()),
            });
        }
        Ok(Self {
            images,
            ao_position,
            occupied,
        })
    }
}

impl OccupiedManifold for CrystalManifold<'_> {
    fn occupied(&self, fractional: [f64; 3]) -> Result<Mat<c64>> {
        let eigen = self.images.solve_at(fractional)?;
        validate_isolated_occupied(&eigen.values, self.occupied, fractional)?;
        let nao = self.images.nao_primitive;
        let mut block = Mat::<c64>::zeros(nao, self.occupied);
        for row in 0..nao {
            for band in 0..self.occupied {
                block[(row, band)] = eigen.vectors[(row, band)];
            }
        }
        Ok(block)
    }

    fn link(&self, k_cartesian: [f64; 3], b_cartesian: [f64; 3]) -> Result<Mat<c64>> {
        link_overlap(self.images, self.ao_position, k_cartesian, b_cartesian)
    }

    fn cartesian_k(&self, fractional: [f64; 3]) -> [f64; 3] {
        self.images.cartesian_k(fractional)
    }

    fn reciprocal(&self) -> [[f64; 3]; 3] {
        self.images.reciprocal
    }

    fn occupied_bands(&self) -> usize {
        self.occupied
    }
}

/// The insulating projector is undefined when occupied and virtual blocks
/// meet within the resolution used to identify a band degeneracy. Internal
/// degeneracies on either side do not invalidate their block projectors.
pub(super) fn validate_isolated_occupied(
    values: &[f64],
    occupied: usize,
    fractional: [f64; 3],
) -> Result<()> {
    if occupied == 0 || occupied > values.len() {
        return Err(GxtbError::InvalidInput(format!(
            "occupied Bloch manifold needs 1..={} bands, got {occupied}",
            values.len()
        )));
    }
    if occupied < values.len() {
        let below = values[occupied - 1];
        let above = values[occupied];
        let gap = above - below;
        let tolerance = 1.0e-8_f64.max(64.0 * f64::EPSILON * below.abs().max(above.abs()));
        if !(gap > tolerance) {
            return Err(GxtbError::InvalidInput(format!(
                "occupied Bloch manifold is not isolated at k={fractional:?}: \
                     interpolated occupied/virtual gap {gap:.6e} Eh (required >{tolerance:.6e}); \
                     an insulating Bloch projector is undefined here. \
                     Degeneracy within the occupied block is allowed; refine the SCF grid \
                     or use a metallic response for a gap closing"
            )));
        }
    }
    Ok(())
}

/// One Chern number, with everything a reader needs to judge it.
#[derive(Clone, Debug)]
pub struct ChernNumber {
    /// The two reciprocal axes the plane is spanned by.
    pub plane: (usize, usize),
    /// Fractional offset along the third axis.
    pub offset: f64,
    /// Mesh divisions along the two plane axes.
    pub mesh: (usize, usize),
    /// `(1/2π) Σ F_ab` before rounding. The construction makes this an integer
    /// EXACTLY, so the deviation below is the arithmetic error, not a
    /// discretization error.
    pub value: f64,
    /// The integer.
    pub integer: i64,
    /// `|value − integer|`. A number that is not ~1e-10 here means the sum did
    /// not close, which is an arithmetic bug, not a coarse mesh.
    pub deviation: f64,
    /// The worst `1 − |det M|` over every link. A large deficit means the mesh
    /// does not resolve the manifold; it does NOT by itself invalidate the
    /// integer, but it is the quantity that decides whether a plaquette phase
    /// could have crossed the branch cut.
    pub worst_link_deficit: f64,
    /// The largest `|F_ab|` over the plaquettes, in units of `π`. A value that
    /// approaches `1` is the real danger signal: the branch cut is at `π`.
    pub worst_plaquette_phase_over_pi: f64,
    /// Threshold lines, verbatim.
    pub warnings: Vec<String>,
}

impl ChernNumber {
    /// The two-dimensional sheet conductance `σ_ab = C e²/h`, in siemens.
    ///
    /// This is the conductance of ONE layer. For a three-dimensional stack the
    /// conductivity also needs the repeat distance; see
    /// [`hall_conductivity`].
    pub fn sheet_conductance(&self) -> f64 {
        self.integer as f64 * CONDUCTANCE_QUANTUM_E2_OVER_H
    }
}

/// Above this plaquette phase (in units of `π`) the branch cut is close enough
/// that the integer is reported with a warning.
///
/// The Fukui–Hatsugai–Suzuki sum is exact while every plaquette phase stays
/// inside `(−π, π]`. At `0.5π` the mesh still has a factor of two of headroom;
/// past it, refining the mesh is the answer, and the report says so rather than
/// letting a silently wrong integer out.
pub const PLAQUETTE_PHASE_WARNING: f64 = 0.5;

/// The TKNN integer of the occupied manifold on the `plane` of the mesh.
///
/// `plane` is a pair of DISTINCT reciprocal axes; `offset` is the fractional
/// coordinate along the remaining one. `mesh` is the number of divisions along
/// each plane axis.
///
/// # Errors
/// - [`GxtbError::InvalidInput`] for a degenerate or out-of-range plane, a mesh
///   below `3 × 3` (two points cannot resolve a winding), a link modulus below
///   [`MINIMUM_LINK_MODULUS`], or a non-finite phase.
/// - whatever the manifold's own solve returns.
pub fn chern_number(
    manifold: &dyn OccupiedManifold,
    plane: (usize, usize),
    offset: f64,
    mesh: (usize, usize),
) -> Result<ChernNumber> {
    let (axis_a, axis_b) = plane;
    if axis_a >= 3 || axis_b >= 3 || axis_a == axis_b {
        return Err(GxtbError::InvalidInput(format!(
            "Chern number: the plane must be two DISTINCT reciprocal axes in 0..3, got \
             ({axis_a}, {axis_b})"
        )));
    }
    if mesh.0 < 3 || mesh.1 < 3 {
        return Err(GxtbError::InvalidInput(format!(
            "Chern number: the mesh is {}x{}; a plaquette product needs at least 3 divisions \
             along each axis, because two points cannot resolve a winding",
            mesh.0, mesh.1
        )));
    }
    if !offset.is_finite() {
        return Err(GxtbError::InvalidInput(
            "Chern number: the transverse offset must be finite".to_string(),
        ));
    }
    let axis_c = 3 - axis_a - axis_b;
    let occupied = manifold.occupied_bands();
    let reciprocal = manifold.reciprocal();
    let step = |axis: usize, divisions: usize| -> [f64; 3] {
        let mut b = [0.0f64; 3];
        for component in 0..3 {
            b[component] = reciprocal[axis][component] / divisions as f64;
        }
        b
    };
    let step_a = step(axis_a, mesh.0);
    let step_b = step(axis_b, mesh.1);

    // Coefficients on the whole mesh, in the cell gauge, so the wrap-around
    // links need no closing phase (the same argument `berry_string_phase`
    // makes for a string).
    let fractional = |i: usize, j: usize| -> [f64; 3] {
        let mut point = [0.0f64; 3];
        point[axis_a] = i as f64 / mesh.0 as f64;
        point[axis_b] = j as f64 / mesh.1 as f64;
        point[axis_c] = offset;
        point
    };
    let mut coefficients: Vec<Mat<c64>> = Vec::with_capacity(mesh.0 * mesh.1);
    for i in 0..mesh.0 {
        for j in 0..mesh.1 {
            coefficients.push(manifold.occupied(fractional(i, j))?);
        }
    }
    let at =
        |i: usize, j: usize| -> &Mat<c64> { &coefficients[(i % mesh.0) * mesh.1 + (j % mesh.1)] };

    let mut worst_deficit = 0.0f64;
    // `det M` of the link from (i, j) along `b`, as a UNIT-modulus complex
    // number, with the deficit accumulated.
    let mut unit_link = |i: usize, j: usize, b: [f64; 3], di: usize, dj: usize| -> Result<c64> {
        let k = manifold.cartesian_k(fractional(i, j));
        let metric = manifold.link(k, b)?;
        let left = at(i, j);
        let right = at(i + di, j + dj);
        let nao = left.nrows();
        let mut block = vec![vec![c64::new(0.0, 0.0); occupied]; occupied];
        for (m, row) in block.iter_mut().enumerate() {
            for (n, entry) in row.iter_mut().enumerate() {
                let mut total = c64::new(0.0, 0.0);
                for mu in 0..nao {
                    let mut inner = c64::new(0.0, 0.0);
                    for nu in 0..nao {
                        inner += metric[(mu, nu)] * right[(nu, n)];
                    }
                    total += left[(mu, m)].conj() * inner;
                }
                *entry = total;
            }
        }
        let value = determinant(block);
        let modulus = (value.re * value.re + value.im * value.im).sqrt();
        if !(modulus >= MINIMUM_LINK_MODULUS) {
            return Err(GxtbError::InvalidInput(format!(
                "Chern number: the link at mesh point ({i}, {j}) has |det M| = {modulus:.3e} \
                 (floor {MINIMUM_LINK_MODULUS}); the occupied manifold cannot be followed from \
                 one mesh point to the next. Refine the mesh above {}x{}",
                mesh.0, mesh.1
            )));
        }
        let deficit = (1.0 - modulus).abs();
        if deficit > worst_deficit {
            worst_deficit = deficit;
        }
        Ok(value / c64::new(modulus, 0.0))
    };

    let mut total = 0.0f64;
    let mut worst_phase = 0.0f64;
    for i in 0..mesh.0 {
        for j in 0..mesh.1 {
            // F_ab(k) = Arg[ U_a(k) U_b(k+b_a) U_a(k+b_b)^{-1} U_b(k)^{-1} ].
            let u_a = unit_link(i, j, step_a, 1, 0)?;
            let u_b_shifted = unit_link(i + 1, j, step_b, 0, 1)?;
            let u_a_shifted = unit_link(i, j + 1, step_a, 1, 0)?;
            let u_b = unit_link(i, j, step_b, 0, 1)?;
            let loop_value = u_a * u_b_shifted / (u_a_shifted * u_b);
            let phase = loop_value.im.atan2(loop_value.re);
            if !phase.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "Chern number: plaquette ({i}, {j}) produced a non-finite phase"
                )));
            }
            let magnitude = (phase / std::f64::consts::PI).abs();
            if 1.0 - magnitude <= 1024.0 * f64::EPSILON {
                return Err(GxtbError::InvalidInput(format!(
                    "Chern number: plaquette ({i}, {j}) is on the principal-phase branch \
                     cut ({phase:.16e} rad); its orientation is unresolved. Refine the mesh \
                     and check that the occupied manifold remains isolated"
                )));
            }
            if magnitude > worst_phase {
                worst_phase = magnitude;
            }
            total += phase;
        }
    }
    let value = total / (2.0 * std::f64::consts::PI);
    let integer = value.round();
    let deviation = (value - integer).abs();
    let mut warnings = Vec::new();
    if worst_phase > PLAQUETTE_PHASE_WARNING {
        warnings.push(format!(
            "WARNING [chern] the largest plaquette phase is {worst_phase:.3} pi on a \
             {}x{} mesh. The lattice sum is exact only while every plaquette stays inside \
             (-pi, pi]; past that the sum lands on a DIFFERENT integer without any other \
             symptom. Refine the mesh and check that the integer does not move",
            mesh.0, mesh.1
        ));
    }
    if worst_link_deficit_is_large(worst_deficit) {
        warnings.push(format!(
            "WARNING [chern] the worst link deficit 1 - |det M| is {worst_deficit:.3e}: the \
             mesh barely follows the occupied manifold, so the plaquette phases are not well \
             resolved"
        ));
    }
    Ok(ChernNumber {
        plane,
        offset,
        mesh,
        value,
        integer: integer as i64,
        deviation,
        worst_link_deficit: worst_deficit,
        worst_plaquette_phase_over_pi: worst_phase,
        warnings,
    })
}

/// The deficit above which the mesh is reported as barely resolving.
fn worst_link_deficit_is_large(deficit: f64) -> bool {
    deficit > 0.5
}

/// The Hall conductivity assembled from a Chern number and a geometry.
#[derive(Clone, Debug)]
pub struct HallConductivity {
    /// The integer it came from.
    pub chern: ChernNumber,
    /// `σ = C e²/h` for one layer, in siemens.
    pub sheet_conductance_si: f64,
    /// The repeat distance perpendicular to the plane, in bohr — the thickness
    /// the sheet conductance is divided by to get a bulk conductivity.
    pub repeat_distance_bohr: f64,
    /// `σ_ab = C e²/(h d)`, in siemens per metre.
    pub conductivity_si: f64,
    /// The Chern number at a SECOND transverse offset. A three-dimensional
    /// quantum Hall state is a stack of two-dimensional ones, and that is only
    /// true while the integer does not depend on the transverse momentum. This
    /// is that check, MEASURED rather than assumed.
    pub transverse_check: Option<i64>,
    /// Threshold lines, verbatim.
    pub warnings: Vec<String>,
}

impl HallConductivity {
    /// A stack conversion conditional on equal integers at the two sampled slices.
    pub fn checked_stack_conductivity(&self) -> Option<f64> {
        (self.transverse_check == Some(self.chern.integer)).then_some(self.conductivity_si)
    }
}

/// `σ_ab` from the occupied manifold, with the transverse-independence check.
///
/// `repeat_distance_bohr` is the lattice repeat perpendicular to the plane —
/// the thickness one layer occupies. For a genuinely two-dimensional model pass
/// the vacuum-padded cell height and read [`HallConductivity::sheet_conductance_si`]
/// instead of the bulk number.
///
/// # Errors
/// Everything [`chern_number`] refuses, plus a non-positive repeat distance.
pub fn hall_conductivity(
    manifold: &dyn OccupiedManifold,
    plane: (usize, usize),
    mesh: (usize, usize),
    repeat_distance_bohr: f64,
) -> Result<HallConductivity> {
    hall_conductivity_at(manifold, plane, 0.0, mesh, repeat_distance_bohr)
}

/// The sheet conductance at a selected transverse fractional coordinate.
/// A second plane half a reciprocal period away tests the stack assumption.
pub fn hall_conductivity_at(
    manifold: &dyn OccupiedManifold,
    plane: (usize, usize),
    offset: f64,
    mesh: (usize, usize),
    repeat_distance_bohr: f64,
) -> Result<HallConductivity> {
    if !(repeat_distance_bohr > 0.0) || !repeat_distance_bohr.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "Hall conductivity: the repeat distance perpendicular to the plane must be a \
             positive length in bohr, got {repeat_distance_bohr}"
        )));
    }
    let offset = offset.rem_euclid(1.0);
    let check_offset = (offset + 0.5).rem_euclid(1.0);
    let chern = chern_number(manifold, plane, offset, mesh)?;
    // The stack assumption, measured: a 3D quantum Hall state is a stack of 2D
    // ones only while the integer is independent of the transverse momentum.
    let transverse = chern_number(manifold, plane, check_offset, mesh);
    let mut warnings = chern.warnings.clone();
    if let Ok(other) = transverse.as_ref() {
        warnings.extend(other.warnings.iter().cloned());
        if other.integer != chern.integer {
            warnings.push(format!(
                "WARNING [chern] the Chern number depends on the transverse momentum \
                 ({} at offset {offset}, {} at offset {check_offset}): the layers are NOT decoupled, so the \
                 bulk conductivity below is not a stack of quantized sheets. The gap along \
                 the third axis is the thing to check",
                chern.integer, other.integer
            ));
        }
    } else if let Err(err) = &transverse {
        warnings.push(format!("WARNING [chern] transverse plane at {check_offset} could not be evaluated: {err}. The stack conversion is unverified."));
    }
    let sheet = chern.sheet_conductance();
    const BOHR_TO_METRE: f64 = 1e-10 / crate::molecule::BOHR_PER_ANGSTROM;
    let thickness = repeat_distance_bohr * BOHR_TO_METRE;
    Ok(HallConductivity {
        sheet_conductance_si: sheet,
        repeat_distance_bohr,
        conductivity_si: sheet / thickness,
        transverse_check: transverse.ok().map(|c| c.integer),
        warnings,
        chern,
    })
}

/// `det A` of a small complex matrix by Gaussian elimination with partial
/// pivoting. Zero for a singular matrix; a vanishing link is a real condition
/// and the caller detects it.
fn determinant(mut a: Vec<Vec<c64>>) -> c64 {
    let n = a.len();
    let mut det = c64::new(1.0, 0.0);
    for column in 0..n {
        let mut pivot = column;
        let mut best = a[column][column].re.hypot(a[column][column].im);
        for (row, entries) in a.iter().enumerate().skip(column + 1) {
            let magnitude = entries[column].re.hypot(entries[column].im);
            if magnitude > best {
                best = magnitude;
                pivot = row;
            }
        }
        if best == 0.0 {
            return c64::new(0.0, 0.0);
        }
        if pivot != column {
            a.swap(pivot, column);
            det = -det;
        }
        det *= a[column][column];
        let diagonal = a[column][column];
        for row in column + 1..n {
            let factor = a[row][column] / diagonal;
            for k in column..n {
                let value = a[column][k];
                a[row][k] -= factor * value;
            }
        }
    }
    det
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn internal_degeneracy_preserves_the_occupied_block() {
        assert!(validate_isolated_occupied(&[-2.0, -1.0, -1.0, 1.0], 3, [0.0; 3]).is_ok());
        assert!(validate_isolated_occupied(&[-2.0, -1.0, -1.0, 1.0], 4, [0.0; 3]).is_ok());
    }

    #[test]
    fn a_degeneracy_crossing_the_occupation_boundary_has_no_insulating_projector() {
        let error =
            validate_isolated_occupied(&[-2.0, -1.0, -1.0, 1.0], 2, [0.25, 0.25, 0.0]).unwrap_err();
        assert!(error.to_string().contains("not isolated"));
    }

    /// A two-band Haldane-like model on a square lattice, as its own
    /// [`OccupiedManifold`].
    ///
    /// `H(k) = d(k)·σ` with
    /// `d = (sin k_x, sin k_y, m − cos k_x − cos k_y)`, the standard
    /// Qi–Wu–Zhang lattice Dirac model. Its lower band carries `|C| = 1` in
    /// both topological regions and `C = 0` outside them:
    ///
    /// ```text
    ///   |C| = 1   for 0 < |m| < 2, with the sign set by the sign of m
    ///   C   = 0   for |m| > 2
    /// ```
    ///
    /// In THIS module's connection convention (module docs) the sign is `+1`
    /// for `0 < m < 2`; the textbook `−1` is the other connection sign.
    ///
    /// so one model gives the non-vacuity arm, the sign arm and the trivial
    /// arm, and the orthonormal basis makes the link metric the identity —
    /// which isolates the PLAQUETTE ALGEBRA from the AO machinery. If this
    /// passes and the crystal gate fails, the fault is in the crystal's
    /// coefficients, not here.
    struct LatticeDirac {
        mass: f64,
    }

    impl OccupiedManifold for LatticeDirac {
        fn occupied(&self, fractional: [f64; 3]) -> Result<Mat<c64>> {
            let (kx, ky) = (
                2.0 * std::f64::consts::PI * fractional[0],
                2.0 * std::f64::consts::PI * fractional[1],
            );
            let d = [kx.sin(), ky.sin(), self.mass - kx.cos() - ky.cos()];
            let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            // The LOWER band of d·sigma, eigenvalue −|d|. Written in the form
            // that stays finite at both poles of the Bloch sphere by choosing
            // the larger of the two representations.
            let mut vector = if norm + d[2] > norm * 1.0e-8 {
                [c64::new(-(d[0]), d[1]), c64::new(norm + d[2], 0.0)]
            } else {
                [c64::new(norm - d[2], 0.0), c64::new(d[0], d[1])]
            };
            let length = (vector[0].re.hypot(vector[0].im).powi(2)
                + vector[1].re.hypot(vector[1].im).powi(2))
            .sqrt();
            assert!(length > 0.0, "degenerate point at {fractional:?}");
            vector[0] /= c64::new(length, 0.0);
            vector[1] /= c64::new(length, 0.0);
            let mut block = Mat::<c64>::zeros(2, 1);
            block[(0, 0)] = vector[0];
            block[(1, 0)] = vector[1];
            Ok(block)
        }

        fn link(&self, _k: [f64; 3], _b: [f64; 3]) -> Result<Mat<c64>> {
            let mut identity = Mat::<c64>::zeros(2, 2);
            identity[(0, 0)] = c64::new(1.0, 0.0);
            identity[(1, 1)] = c64::new(1.0, 0.0);
            Ok(identity)
        }

        fn cartesian_k(&self, fractional: [f64; 3]) -> [f64; 3] {
            fractional
        }

        fn reciprocal(&self) -> [[f64; 3]; 3] {
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        }

        fn occupied_bands(&self) -> usize {
            1
        }
    }

    /// The plaquette algebra, on a model whose answer is known in closed form.
    ///
    /// Three arms, and the third is the one that makes the first two mean
    /// something: a construction that always returned an integer would pass a
    /// "C is an integer" gate on any input.
    #[test]
    fn the_lattice_dirac_model_reproduces_its_known_chern_numbers() {
        let mut signs = Vec::new();
        for (mass, expected) in [(1.0, 1_i64), (-1.0, -1), (3.0, 0), (-3.0, 0)] {
            let model = LatticeDirac { mass };
            let chern = chern_number(&model, (0, 1), 0.0, (24, 24)).expect("chern");
            eprintln!(
                "lattice Dirac m = {mass}: C = {} (raw {:.12}, deviation {:.3e}, worst \
                 plaquette {:.3} pi, worst deficit {:.3e})",
                chern.integer,
                chern.value,
                chern.deviation,
                chern.worst_plaquette_phase_over_pi,
                chern.worst_link_deficit
            );
            assert!(
                chern.deviation <= 1.0e-9,
                "m = {mass}: the lattice sum must close on an integer, deviation {:.3e}",
                chern.deviation
            );
            assert_eq!(
                chern.integer, expected,
                "m = {mass}: in this module's connection convention the Qi-Wu-Zhang lower \
                 band has C = {expected}"
            );
            signs.push(chern.integer);
        }
        // The convention-independent physics, asserted separately from the
        // values above: equal magnitude in the two topological regions,
        // OPPOSITE signs, and nothing outside them.
        assert_eq!(signs[0], -signs[1], "the sign must flip with the sign of m");
        assert_eq!(signs[0].abs(), 1, "both topological regions carry |C| = 1");
        assert_eq!(
            (signs[2], signs[3]),
            (0, 0),
            "the trivial region carries no charge"
        );
    }

    #[test]
    fn oriented_sheet_and_stack_match_continuum_dirac_curvature() {
        // For the lower band H=d·sigma the curvature is -d·(d_x × d_y)/(2 |d|³).
        // This integral uses only the analytic Hamiltonian, independently of
        // band eigenvectors, phase choices and discrete link determinants.
        let mass = 1.0;
        let model = LatticeDirac { mass };
        let tau = std::f64::consts::TAU;
        let mut errors = Vec::new();
        for n in [12, 24, 48] {
            let step = tau / f64::from(n);
            let mut integral = 0.0;
            for i in 0..n { for j in 0..n {
                let (sx,cx) = ((f64::from(i)+0.5)*step).sin_cos();
                let (sy,cy) = ((f64::from(j)+0.5)*step).sin_cos();
                let norm = sx.hypot(sy).hypot(mass-cx-cy);
                integral += (cx+cy-mass*cx*cy) / (2.0*norm.powi(3));
            }}
            integral *= step*step/tau;
            let h = hall_conductivity_at(&model, (0,1), 0.125, (n as usize,n as usize+1), 7.25).unwrap();
            let reversed = hall_conductivity_at(&model, (1,0), 0.125, (n as usize+1,n as usize), 7.25).unwrap();
            let error = (h.chern.value-integral).abs();
            println!("Dirac quadrature {n}: C {integral:.14} FHS {:.14} error {error:.5e}, sheet {:.13e} S, bulk {:?} S/m", h.chern.value,h.sheet_conductance_si,h.checked_stack_conductivity());
            assert!((h.chern.value+reversed.chern.value).abs() < 1e-12);
            assert_eq!(h.chern.offset,0.125);
            assert_eq!(h.transverse_check,Some(1));
            assert!((h.sheet_conductance_si/3.874_045_865e-5-1.0).abs() < 1e-9);
            let bulk=3.874_045_865e-5/(7.25*5.291_772_109_03e-11);
            assert!((h.checked_stack_conductivity().unwrap()/bulk-1.0).abs() < 1e-9);
            errors.push(error);
        }
        assert!(errors[1]<errors[0] && errors[2]<errors[1] && errors[2]<1e-10, "{errors:?}");
    }

    #[test]
    fn different_chern_slices_withhold_the_bulk_conversion() {
        struct WeylStack;
        impl OccupiedManifold for WeylStack {
            fn occupied(&self, k:[f64;3]) -> Result<Mat<c64>> {
                LatticeDirac { mass:(std::f64::consts::TAU*k[2]).cos() }.occupied(k)
            }
            fn link(&self,k:[f64;3],b:[f64;3])->Result<Mat<c64>> {
                LatticeDirac { mass:1.0 }.link(k,b)
            }
            fn cartesian_k(&self,k:[f64;3])->[f64;3] { LatticeDirac { mass:1.0 }.cartesian_k(k) }
            fn reciprocal(&self)->[[f64;3];3] { LatticeDirac { mass:1.0 }.reciprocal() }
            fn occupied_bands(&self)->usize { 1 }
        }
        let sheet=hall_conductivity_at(&WeylStack,(0,1),0.125,(17,19),7.25).unwrap();
        assert_eq!(sheet.chern.integer,1);
        assert_eq!(sheet.transverse_check,Some(-1));
        assert_eq!(sheet.checked_stack_conductivity(),None);
        assert!(sheet.sheet_conductance_si>0.0);
    }

    /// The integer does not move with the mesh.
    ///
    /// This is the property that separates the lattice construction from a
    /// differenced curvature: the answer is not "converging" to an integer, it
    /// IS the integer on every mesh that resolves the manifold.
    #[test]
    fn the_chern_number_does_not_depend_on_the_mesh() {
        let model = LatticeDirac { mass: 1.0 };
        let mut seen = Vec::new();
        for divisions in [8_usize, 12, 20, 32] {
            let chern = chern_number(&model, (0, 1), 0.0, (divisions, divisions)).expect("chern");
            eprintln!(
                "mesh {divisions}x{divisions}: C = {}, deviation {:.3e}, worst plaquette \
                 {:.3} pi",
                chern.integer, chern.deviation, chern.worst_plaquette_phase_over_pi
            );
            seen.push(chern.integer);
        }
        assert!(
            seen.windows(2).all(|pair| pair[0] == pair[1]),
            "the integer moved with the mesh: {seen:?}"
        );
        assert_eq!(seen[0], 1);
    }

    /// A time-reversal-symmetric manifold has `C = 0` EXACTLY.
    ///
    /// The Qi-Wu-Zhang model at `|m| > 2` is the trivial phase, and its
    /// curvature integrates to zero rather than cancelling numerically: every
    /// plaquette phase is small and the sum closes on `0`, not on `1e-9`.
    #[test]
    fn the_trivial_phase_integrates_to_exactly_zero() {
        let model = LatticeDirac { mass: 4.0 };
        let chern = chern_number(&model, (0, 1), 0.0, (16, 16)).expect("chern");
        eprintln!(
            "trivial phase: raw {:.12e}, deviation {:.3e}",
            chern.value, chern.deviation
        );
        assert_eq!(chern.integer, 0);
        assert!(chern.deviation <= 1.0e-10);
    }

    /// The refusals are by name.
    #[test]
    fn a_degenerate_plane_and_a_coarse_mesh_are_refused_by_name() {
        let model = LatticeDirac { mass: 1.0 };
        let same_axis = chern_number(&model, (1, 1), 0.0, (8, 8));
        match same_axis {
            Err(GxtbError::InvalidInput(message)) => {
                assert!(
                    message.contains("DISTINCT reciprocal axes"),
                    "unexpected message: {message}"
                );
            }
            other => panic!("a degenerate plane must be refused, got {other:?}"),
        }
        let coarse = chern_number(&model, (0, 1), 0.0, (2, 8));
        match coarse {
            Err(GxtbError::InvalidInput(message)) => {
                assert!(
                    message.contains("at least 3 divisions"),
                    "unexpected message: {message}"
                );
            }
            other => panic!("a 2-division mesh must be refused, got {other:?}"),
        }
    }

    /// The conductivity carries its own stack check.
    #[test]
    fn the_hall_conductivity_reports_the_quantum_and_checks_the_stack() {
        let model = LatticeDirac { mass: 1.0 };
        let sigma = hall_conductivity(&model, (0, 1), (16, 16), 10.0).expect("sigma");
        eprintln!(
            "sigma: C = {}, sheet {:.6e} S, repeat {} bohr, bulk {:.6e} S/m, transverse \
             check {:?}",
            sigma.chern.integer,
            sigma.sheet_conductance_si,
            sigma.repeat_distance_bohr,
            sigma.conductivity_si,
            sigma.transverse_check
        );
        assert_eq!(sigma.chern.integer, 1);
        // One conductance quantum, to the precision of the constant.
        assert!(
            (sigma.sheet_conductance_si.abs() - CONDUCTANCE_QUANTUM_E2_OVER_H).abs() <= 1.0e-18,
            "the sheet conductance must be exactly one conductance quantum"
        );
        // The model has no transverse dispersion, so the check must agree.
        assert_eq!(sigma.transverse_check, Some(1));
        assert!(
            !sigma
                .warnings
                .iter()
                .any(|line| line.contains("NOT decoupled")),
            "a k_z-independent model must not report coupled layers: {:?}",
            sigma.warnings
        );
    }
}
