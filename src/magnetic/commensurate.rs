// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Finite `B` under PBC by COMMENSURATE FLUX — the magnetic supercell
//! (design §8.8 (the commensurate-flux magnetic supercell)).
//!
//! # The obstruction, and where it stops
//!
//! [`super::periodic`] states it correctly for a GENERAL field: a uniform `B`
//! has `A(r) = ½ B × r`, which is not lattice periodic, so there is no
//! London/Peierls-phased Bloch Hamiltonian. That statement is complete only
//! for a general field. The magnetic translations
//!
//! ```text
//!   T̃(R) = T(R) · exp( i (e/2ħ) B · (R × r) )
//! ```
//!
//! commute with `H(B)`. With `Φ_cell/Φ₀ = p/q` in lowest terms, translating
//! by `q` primitive steps in one in-plane direction gives a commuting pair
//! of magnetic translations. The ordinary Bloch problem is on that magnetic
//! supercell. In bulk, the remaining faces must also enclose integer flux.
//!
//! # Quantization is a REFUSAL, not a snap
//!
//! [`quantize_flux`] refuses a field whose flux per cell is not `p/q Φ₀` for
//! some `q` inside the configured budget, and the refusal NAMES the nearest
//! admissible fields and the `q` each one would cost
//! ([`nearest_admissible`]). Snapping silently would report a field the caller
//! did not ask for, under the name of the one they did.
//!
//! # The gauge, and why it is the Landau one
//!
//! In the symmetric gauge the electron pair phase is
//! `exp(+i B·(R_bra × R_ket)/(2c))`, the London phase used by [`super::field`]
//! for molecules. On the magnetic supercell the
//! LANDAU gauge is used instead, for a structural reason theory §16.4 records:
//! in the Landau gauge the phase is periodic along the column direction with
//! period `q` and has NO dependence on the other in-plane coordinate, so the
//! magnetic cell is `q × 1` (times the orbital basis) rather than `q × q` —
//! `q = 128` would otherwise be 16384 orbitals and unrunnable.
//!
//! The two are the SAME Hamiltonian: `A_L − A_S = ∇χ` with
//! `χ(r) = ½ B u v` (in the plane's fractional coordinates times the cell
//! area), so `H_L = D H_S D†` with `D = diag(e^{-iχ(τ_μ)/c})` a DIAGONAL
//! unitary. That is not asserted by assertion — it is
//! [`MagneticSupercell::symmetric_gauge_defect`], measured on the same cell,
//! and it is what ties
//! this construction to the molecular pair phase rather than leaving them two
//! conventions.
//!
//! # Restricted and unrestricted
//!
//! The orbital (Peierls) coupling is spin-free and applies to both channels.
//! The spin-Zeeman term `h^σ = ∓(g_e μ_B/2)|B| S` is PROPORTIONAL TO THE
//! METRIC in the collinear basis, so on the generalized eigenproblem
//! `H C = S C ε` it shifts every eigenvalue of that channel by the same
//! constant and leaves every eigenvector alone. It is therefore carried here
//! as an exact scalar [`MagneticSupercell::zeeman_shift`] rather than as a
//! matrix — which also makes visible that the Chern numbers of §8.9 are
//! spin-Zeeman-independent while the FILLING is not.
//!
//! # Frozen bands and self-consistency
//!
//! [`magnetic_bands`] applies the Peierls phase to field-free amplitudes.
//! [`periodic_magnetic_gamma_scf`] re-converges shell charges and unified
//! exchange in a restricted fixed-basis model at magnetic Γ.
//! [`periodic_magnetic_gamma_unrestricted_scf`] uses separate occupied spin
//! channels at fixed populations in the same orbital field.
//! The general magnetic `k`-SCF has a separate capability error in
//! [`periodic_magnetic_scf`].

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::periodic::Lattice;
use crate::periodic::complex::{ComplexEigenDecomposition, generalized_hermitian_eigen};

use super::giao::SPEED_OF_LIGHT_AU;

mod acp;
mod gaussian_kinetic;
mod magnetic_density;
mod peierls_response;
mod self_consistent;
use gaussian_kinetic::GaussianKineticImages;
pub use magnetic_density::MagneticPrimitiveDensity;
pub use peierls_response::{
    FrozenPeierlsDensityDerivative, FrozenPeierlsFourthResponse, FrozenPeierlsOptions,
    FrozenPeierlsResponse,
};
pub use self_consistent::{
    MagneticGammaScf, MagneticGammaUnrestrictedScf, periodic_magnetic_gamma_scf,
    periodic_magnetic_gamma_unrestricted_scf,
};

/// The stage code design §8.8 owns.
pub const MAG_PBC_STAGE: &str = "the commensurate-flux magnetic supercell (design §8.8)";

/// The flux quantum in this crate's GAUSSIAN atomic units, `Φ₀ = 2π c`.
///
/// The electron Peierls phase of a closed loop is `−(1/c) ∮ A·dl = −Φ/c`,
/// so one flux quantum has magnitude `2π c`. This is the same normalization
/// [`super::synthetic_tb`] states ("`φ` the flux per primitive cell in units
/// of `Φ₀ = 2πc`") and the same `c` [`super::field::BOHR_MAGNETON_AU`] is
/// built from, so the three cannot drift apart.
pub const FLUX_QUANTUM_AU: f64 = std::f64::consts::TAU * SPEED_OF_LIGHT_AU;

/// Largest `q` [`quantize_flux`] will accept unless the caller says otherwise.
///
/// The magnetic cell is `q ×` the primitive basis, so the cost of a request
/// is linear in `q` in memory and cubic in the diagonalization. `64` is the
/// value the Hofstadter instrument of [`super::synthetic_tb`] runs at.
pub const DEFAULT_MAX_DENOMINATOR: usize = 64;

/// How close, in flux quanta, a request must be to `p/q` to be accepted as
/// that field. Tighter than round-off but far tighter than the spacing
/// between neighbouring admissible fluxes at any usable `q`.
pub const DEFAULT_FLUX_TOLERANCE: f64 = 1.0e-9;

/// `gcd`, for the coprimality reduction.
fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// One admissible (commensurate) field: the fraction, the flux, and the field
/// it corresponds to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdmissibleFlux {
    /// `p` (coprime with `q`).
    pub numerator: i64,
    /// `q`, the number of primitive cells in the magnetic supercell.
    pub denominator: usize,
    /// `p/q`, the flux per primitive cell in units of `Φ₀`.
    pub flux_quanta: f64,
    /// The field normal to the plane, in atomic units, that produces it.
    pub field_au: f64,
    /// The same field in Tesla (report only).
    pub field_tesla: f64,
    /// `|p/q − requested|`, in flux quanta.
    pub flux_error: f64,
}

/// A REQUEST that was accepted: the fraction and the field it fixes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommensurateFlux {
    /// `p`.
    pub numerator: i64,
    /// `q`.
    pub denominator: usize,
    /// `p/q`.
    pub flux_quanta: f64,
    /// The admissible field, in atomic units.
    pub field_au: f64,
    /// The same, in Tesla.
    pub field_tesla: f64,
    /// What the caller asked for, in atomic units — kept so a report can say
    /// both numbers rather than only the one that was used.
    pub requested_field_au: f64,
    /// The in-plane cell area, in bohr², the flux was taken through.
    pub cell_area_bohr2: f64,
}

impl CommensurateFlux {
    /// The zero-field case, `p = 0`, `q = 1` — the one the reduction gate
    /// runs at.
    pub fn zero(cell_area_bohr2: f64) -> Self {
        Self {
            numerator: 0,
            denominator: 1,
            flux_quanta: 0.0,
            field_au: 0.0,
            field_tesla: 0.0,
            requested_field_au: 0.0,
            cell_area_bohr2,
        }
    }

    /// `|B|` of the admissible field, as the magnitude the spin-Zeeman term
    /// takes (the Peierls phase carries the sign through `p`).
    pub fn field_magnitude_au(&self) -> f64 {
        self.field_au.abs()
    }
}

/// How a caller names the field: by the field itself, or by the FRACTION.
///
/// The admissible set is the fractions, so naming one is exact and naming a
/// field is a request that has to be checked against them. Both reach the
/// same [`CommensurateFlux`]; the difference is that [`Self::Fraction`] cannot
/// be incommensurate by construction and is therefore never subject to the
/// tolerance, only to the supercell budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FluxRequest {
    /// The component of `B` normal to the plane, in atomic units.
    FieldAu(f64),
    /// `p/q` directly. Reduced to lowest terms here.
    Fraction {
        /// `p`.
        numerator: i64,
        /// `q`, before reduction.
        denominator: usize,
    },
}

impl FluxRequest {
    /// Resolve against a cell area and a supercell budget.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] for an incommensurate field
    /// ([`quantize_flux`]'s refusal, with the nearest admissible fields
    /// named), a zero denominator, or a reduced `q` above the budget.
    pub fn resolve(
        self,
        cell_area_bohr2: f64,
        max_denominator: usize,
        tolerance: f64,
    ) -> Result<CommensurateFlux> {
        match self {
            Self::FieldAu(field) => {
                quantize_flux(field, cell_area_bohr2, max_denominator, tolerance)
            }
            Self::Fraction {
                numerator,
                denominator,
            } => {
                if denominator == 0 {
                    return Err(GxtbError::InvalidInput(
                        "the flux denominator q must be positive".to_string(),
                    ));
                }
                if !(cell_area_bohr2 > 0.0) || !cell_area_bohr2.is_finite() {
                    return Err(GxtbError::InvalidInput(format!(
                        "the in-plane cell area must be a positive number of bohr², got \
                         {cell_area_bohr2}"
                    )));
                }
                let (p, q) = reduce(numerator, denominator);
                if q > max_denominator {
                    return Err(GxtbError::InvalidInput(format!(
                        "REFUSED (stage {MAG_PBC_STAGE}): the flux {numerator}/{denominator} \
                         reduces to {p}/{q}, whose magnetic supercell is {q} primitive cells \
                         — above the budget of {max_denominator}. The magnetic cell is q x \
                         the primitive basis, so raise the budget deliberately rather than \
                         having a coarser flux substituted for the one you asked for"
                    )));
                }
                let value = p as f64 / q as f64;
                let field = field_from_flux(value, cell_area_bohr2);
                Ok(CommensurateFlux {
                    numerator: p,
                    denominator: q,
                    flux_quanta: value,
                    field_au: field,
                    field_tesla: field * super::field::TESLA_PER_ATOMIC_UNIT,
                    requested_field_au: field,
                    cell_area_bohr2,
                })
            }
        }
    }
}

/// The signed flux per cell, in units of `Φ₀`, of a field normal to a plane of
/// area `cell_area_bohr2`.
pub fn flux_per_cell_quanta(field_au: f64, cell_area_bohr2: f64) -> f64 {
    field_au * cell_area_bohr2 / FLUX_QUANTUM_AU
}

/// The field (atomic units) whose flux per cell is `flux_quanta` quanta.
pub fn field_from_flux(flux_quanta: f64, cell_area_bohr2: f64) -> f64 {
    flux_quanta * FLUX_QUANTUM_AU / cell_area_bohr2
}

/// The best reduced fractions `p/q` with `q ≤ max_denominator` in the
/// requested field direction, including zero. A zero request uses the
/// positive direction. Ties prefer the smaller denominator and then the
/// smaller numerator magnitude.
pub fn nearest_admissible(
    flux_quanta: f64,
    cell_area_bohr2: f64,
    max_denominator: usize,
    count: usize,
) -> Result<Vec<AdmissibleFlux>> {
    if max_denominator == 0 {
        return Err(GxtbError::InvalidInput(
            "the magnetic supercell budget max_denominator must be at least 1".to_string(),
        ));
    }
    if !flux_quanta.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the requested flux per cell must be finite, got {flux_quanta}"
        )));
    }
    if !(cell_area_bohr2 > 0.0) || !cell_area_bohr2.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the in-plane cell area must be a positive number of bohr², got {cell_area_bohr2}"
        )));
    }
    let magnitude = flux_quanta.abs();
    let negative = flux_quanta < 0.0;
    let maximum_p = if negative {
        i64::MIN.unsigned_abs()
    } else {
        i64::MAX as u64
    };
    let mut candidates = Vec::new();
    for q in 1..=max_denominator {
        let qf = q as f64;
        let start = ((magnitude * qf).floor() as u64).min(maximum_p);
        let mut below = Some(start);
        let mut above = (start < maximum_p).then(|| start + 1);
        let error = |p: u64| (p as f64 / qf - magnitude).abs();
        let mut found = 0;
        while found < count {
            let p = match (below, above) {
                (Some(low), high) if high.is_none_or(|high| error(low) <= error(high)) => {
                    below = low.checked_sub(1);
                    low
                }
                (_, Some(high)) => {
                    above = (high < maximum_p).then(|| high + 1);
                    high
                }
                _ => break,
            };
            if gcd(p, q as u64) != 1 {
                continue;
            }
            found += 1;
            let p = if negative {
                -i128::from(p)
            } else {
                i128::from(p)
            } as i64;
            let value = p as f64 / qf;
            let field = field_from_flux(value, cell_area_bohr2);
            candidates.push(AdmissibleFlux {
                numerator: p,
                denominator: q,
                flux_quanta: value,
                field_au: field,
                field_tesla: field * super::field::TESLA_PER_ATOMIC_UNIT,
                flux_error: (value - flux_quanta).abs(),
            });
        }
    }
    candidates.sort_by(|a, b| {
        a.flux_error
            .total_cmp(&b.flux_error)
            .then(a.denominator.cmp(&b.denominator))
            .then(a.numerator.unsigned_abs().cmp(&b.numerator.unsigned_abs()))
    });
    candidates.truncate(count);
    Ok(candidates)
}

/// `p/q` in lowest terms, with `q ≥ 1`.
fn reduce(p: i64, q: usize) -> (i64, usize) {
    if p == 0 {
        return (0, 1);
    }
    let divisor = gcd(p.unsigned_abs(), q as u64).max(1);
    (
        (i128::from(p) / i128::from(divisor)) as i64,
        q / divisor as usize,
    )
}

/// Accept a requested field as a commensurate flux, or REFUSE it by name.
///
/// `field_au` is the component of `B` normal to the plane, in atomic units;
/// `cell_area_bohr2` is the area of the in-plane primitive cell.
///
/// # Errors
/// [`GxtbError::InvalidInput`] when the flux per cell is not within
/// `tolerance` of any `p/q` with `q ≤ max_denominator`. The message NAMES the
/// nearest admissible fields, their fractions, their `q` (the cost) and how
/// far each is from the request — never a silent snap.
pub fn quantize_flux(
    field_au: f64,
    cell_area_bohr2: f64,
    max_denominator: usize,
    tolerance: f64,
) -> Result<CommensurateFlux> {
    if !field_au.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the magnetic field must be finite, got {field_au} a.u."
        )));
    }
    if !(tolerance >= 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the flux tolerance must be non-negative, got {tolerance}"
        )));
    }
    let flux = flux_per_cell_quanta(field_au, cell_area_bohr2);
    let candidates = nearest_admissible(flux, cell_area_bohr2, max_denominator, 4)?;
    let best = candidates.first().copied().ok_or_else(|| {
        GxtbError::InvalidInput("no admissible flux in the requested budget".to_string())
    })?;
    if best.flux_error <= tolerance {
        return Ok(CommensurateFlux {
            numerator: best.numerator,
            denominator: best.denominator,
            flux_quanta: best.flux_quanta,
            field_au: best.field_au,
            field_tesla: best.field_tesla,
            requested_field_au: field_au,
            cell_area_bohr2,
        });
    }
    let mut lines = String::new();
    for entry in &candidates {
        lines.push_str(&format!(
            "\n    p/q = {}/{} (flux {:.12} quanta, q = {} cells in the magnetic supercell): \
             B = {:.6e} a.u. = {:.6e} T, off the request by {:.3e} quanta",
            entry.numerator,
            entry.denominator,
            entry.flux_quanta,
            entry.denominator,
            entry.field_au,
            entry.field_tesla,
            entry.flux_error
        ));
    }
    Err(GxtbError::InvalidInput(format!(
        "REFUSED (stage {MAG_PBC_STAGE}): the requested field B = {field_au:.6e} a.u. \
         ({:.6e} T) threads {flux:.12} flux quanta through a cell of area \
         {cell_area_bohr2:.6} bohr², which is INCOMMENSURATE — it is not p/q Φ₀ for any \
         coprime p, q with q ≤ {max_denominator} (nearest miss {:.3e} quanta, tolerance \
         {tolerance:.3e}). A uniform B breaks lattice translation at a general flux, and \
         the magnetic translations commute only at a rational flux, so there is no Bloch \
         problem to solve here at all. Snapping to the nearest value would report a field \
         you did not ask for under the name of the one you did. The nearest ADMISSIBLE \
         fields, with the supercell each one costs, are:{lines}\n  Raise the budget above \
         q = {max_denominator} to reach finer fluxes (the magnetic cell is q x the \
         primitive basis).",
        field_au * super::field::TESLA_PER_ATOMIC_UNIT,
        best.flux_error
    )))
}

// ---------------------------------------------------------------------------
// The zero-field cell the supercell is built from
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum MagneticImages {
    Real {
        translations: Vec<[f64; 3]>,
        fock: Vec<Matrix>,
        overlap: Vec<Matrix>,
    },
    Complex {
        fock: Vec<Mat<c64>>,
        overlap: Vec<Mat<c64>>,
    },
}

impl MagneticImages {
    fn counts(&self) -> [usize; 2] {
        match self {
            Self::Real { fock, overlap, .. } => [fock.len(), overlap.len()],
            Self::Complex { fock, overlap } => [fock.len(), overlap.len()],
        }
    }

    fn shapes(&self, image: usize) -> [[usize; 2]; 2] {
        match self {
            Self::Real { fock, overlap, .. } => {
                [&fock[image], &overlap[image]].map(|m| [m.nrows(), m.ncols()])
            }
            Self::Complex { fock, overlap } => {
                [&fock[image], &overlap[image]].map(|m| [m.nrows(), m.ncols()])
            }
        }
    }

    fn values(&self, image: usize, ao: (usize, usize)) -> [c64; 2] {
        match self {
            Self::Real { fock, overlap, .. } => {
                [fock[image][ao], overlap[image][ao]].map(|value| c64::new(value, 0.0))
            }
            Self::Complex { fock, overlap } => [fock[image][ao], overlap[image][ao]],
        }
    }
}

/// The ZERO-FIELD periodic description a magnetic supercell is phased from:
/// the real-space blocks `H(T)`, `S(T)` on integer translations, the orbital
/// positions, and which two lattice vectors span the flux plane.
///
/// Both inputs reach the same type: the synthetic Peierls lattice of
/// [`super::synthetic_tb`] (the §8.8 gate-4 instrument) and a converged g-xTB
/// crystal ([`MagneticCell::from_bloch_blocks`]). One type means one
/// assembly, so the instrument that certifies the construction is the same
/// code the crystal runs through.
#[derive(Clone, Debug)]
pub struct MagneticCell {
    lattice: Lattice,
    /// In-plane dual vectors of the physical field-normal plane.
    plane_dual: [[f64; 3]; 2],
    /// Orbital positions inside the home cell (Cartesian, bohr).
    positions: Vec<[f64; 3]>,
    /// Integer lattice translations of the blocks.
    translations: Vec<[i64; 3]>,
    images: MagneticImages,
    gaussian_kinetic: Option<GaussianKineticImages>,
    /// The two lattice-vector indices spanning the flux plane. `plane.0` is
    /// the COLUMN axis the Landau gauge is `q`-periodic along.
    plane: (usize, usize),
}

impl MagneticCell {
    /// Validate and build.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] for an empty block list, a degenerate or
    /// out-of-range plane, or a non-finite entry;
    /// [`GxtbError::DimensionMismatch`] when the families disagree in length
    /// or the blocks are not square and equal-sized.
    pub fn new(
        lattice: Lattice,
        positions: Vec<[f64; 3]>,
        translations: Vec<[i64; 3]>,
        hamiltonian: Vec<Mat<c64>>,
        overlap: Vec<Mat<c64>>,
        plane: (usize, usize),
    ) -> Result<Self> {
        Self::with_images(
            lattice,
            positions,
            translations,
            MagneticImages::Complex {
                fock: hamiltonian,
                overlap,
            },
            plane,
        )
    }

    fn with_images(
        lattice: Lattice,
        positions: Vec<[f64; 3]>,
        translations: Vec<[i64; 3]>,
        images: MagneticImages,
        plane: (usize, usize),
    ) -> Result<Self> {
        if plane.0 >= 3 || plane.1 >= 3 || plane.0 == plane.1 {
            return Err(GxtbError::InvalidInput(format!(
                "the flux plane must be two DISTINCT lattice axes in 0..3, got {plane:?}"
            )));
        }
        if translations.is_empty() {
            return Err(GxtbError::InvalidInput(
                "a magnetic cell needs at least the T = 0 block".to_string(),
            ));
        }
        let [fock_images, overlap_images] = images.counts();
        if fock_images != translations.len() || overlap_images != translations.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "magnetic cell blocks".to_string(),
                expected: format!("{} blocks per family", translations.len()),
                actual: format!("{fock_images} H, {overlap_images} S"),
            });
        }
        let n = positions.len();
        if n == 0 {
            return Err(GxtbError::InvalidInput(
                "a magnetic cell needs at least one orbital".to_string(),
            ));
        }
        for index in 0..translations.len() {
            let [[hr, hc], [sr, sc]] = images.shapes(index);
            if [hr, hc, sr, sc] != [n; 4] {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("magnetic cell block {index}"),
                    expected: format!("square {n}x{n}"),
                    actual: format!("{hr}x{hc} H, {sr}x{sc} S"),
                });
            }
            for j in 0..n {
                for i in 0..n {
                    for (name, z) in ["Hamiltonian", "overlap"]
                        .into_iter()
                        .zip(images.values(index, (i, j)))
                    {
                        if !(z.re.is_finite() && z.im.is_finite()) {
                            return Err(GxtbError::InvalidInput(format!(
                                "non-finite magnetic {name} at block {index}, ({i},{j})"
                            )));
                        }
                    }
                }
            }
        }
        for position in &positions {
            if position.iter().any(|value| !value.is_finite()) {
                return Err(GxtbError::InvalidInput(
                    "magnetic cell orbital positions must be finite".to_string(),
                ));
            }
        }
        let a = lattice.vectors()[plane.0];
        let b = lattice.vectors()[plane.1];
        let normal = cross_product(a, b);
        let area = normal[0].hypot(normal[1]).hypot(normal[2]);
        let unit = normal.map(|x| x / area);
        let plane_dual = [
            cross_product(b, unit).map(|x| x / area),
            cross_product(unit, a).map(|x| x / area),
        ];
        Ok(Self {
            lattice,
            plane_dual,
            positions,
            translations,
            images,
            gaussian_kinetic: None,
            plane,
        })
    }

    /// Add the pair-midpoint Gaussian orbital kinetic energy to the Peierls
    /// pencil. The basis is taken from the same zero-field periodic SCF used
    /// to construct this magnetic cell. The displaced image pairs use local
    /// Gaussian integrals, including the angular and transverse moments.
    ///
    /// # Errors
    /// The reference must have converged and its primitive shell centres
    /// and orbital count must match this cell.
    pub fn with_pair_midpoint_kinetic(
        mut self,
        reference: &crate::integrals::GeneratedScfState,
    ) -> Result<Self> {
        crate::calculator::require_converged_probe(reference, "magnetic Gaussian image basis")?;
        if reference.magnetic_field.is_some() || reference.scc_potential.molecule.cell().is_none() {
            return Err(GxtbError::InvalidInput(
                "magnetic Gaussian kinetic images need a zero-field periodic SCF reference".into(),
            ));
        }
        let shells = &reference.scc_potential.shells;
        let dimension = self.orbitals();
        let primitive = &shells[..shells.partition_point(|shell| shell.ao_offset < dimension)];
        let mut offset = 0;
        for shell in primitive {
            let end = offset + shell.ao_count;
            if shell.ao_offset != offset
                || end > dimension
                || self.positions[offset..end]
                    .iter()
                    .any(|centre| centre != &shell.center)
            {
                return Err(GxtbError::InvalidInput(
                    "the magnetic cell and the SCF reference have different primitive Gaussian orbitals".into(),
                ));
            }
            offset = end;
        }
        if offset != dimension {
            return Err(GxtbError::InvalidInput(
                "the SCF reference does not cover the orbitals of the magnetic cell".into(),
            ));
        }
        let translations: Vec<_> = self
            .translations
            .iter()
            .map(|&image| self.cell_vector(image))
            .collect();
        let a = self.lattice.vectors()[self.plane.0];
        let b = self.lattice.vectors()[self.plane.1];
        let normal = cross_product(a, b).map(|x| x / self.cell_area());
        self.gaussian_kinetic = Some(GaussianKineticImages::build(
            primitive,
            &translations,
            normal,
            dimension,
        )?);
        Ok(self)
    }

    /// Build from the SYNTHETIC Peierls lattice of [`super::synthetic_tb`] —
    /// the design §8.8 gate-4 instrument.
    ///
    /// The same lattice description also feeds
    /// [`super::synthetic_tb::harper_energy`], so the two routes of gate 4
    /// read ONE model rather than two hand-written copies.
    ///
    /// # Errors
    /// Everything [`Self::new`] refuses.
    pub fn from_peierls_lattice(
        lattice: &super::synthetic_tb::PeierlsLattice,
        plane: (usize, usize),
    ) -> Result<Self> {
        let (translations, hamiltonian, overlap) = lattice.integer_blocks();
        Self::new(
            lattice.lattice().clone(),
            lattice.site_positions(),
            translations,
            hamiltonian,
            overlap,
            plane,
        )
    }

    /// Build from a converged crystal's REAL home-row blocks — the
    /// `(F(T), S(T), translations)` family
    /// [`crate::integrals::kpoint_realspace_blocks`] extracts, with the AO
    /// centres [`crate::dfpt::field::primitive_ao_positions`] gives.
    ///
    /// `translations` are the CARTESIAN translations of those blocks and are
    /// converted to integer lattice coordinates here; a translation that is
    /// not an integer combination of the primitive vectors is REFUSED, because
    /// the magnetic supercell's column arithmetic is integer arithmetic and a
    /// silently rounded translation would put a block in the wrong column.
    ///
    /// # Errors
    /// Everything [`Self::new`] refuses, plus a non-lattice translation.
    pub fn from_bloch_blocks(
        lattice: Lattice,
        positions: Vec<[f64; 3]>,
        translations_cartesian: &[[f64; 3]],
        hamiltonian: &[Matrix],
        overlap: &[Matrix],
        plane: (usize, usize),
    ) -> Result<Self> {
        let reciprocal = *lattice.reciprocal();
        let two_pi = std::f64::consts::TAU;
        let mut integer = Vec::with_capacity(translations_cartesian.len());
        for translation in translations_cartesian {
            let mut cell = [0i64; 3];
            for axis in 0..3 {
                let fractional = crate::molecule::dot(*translation, reciprocal[axis]) / two_pi;
                let rounded = fractional.round();
                if (fractional - rounded).abs() > 1.0e-6 {
                    return Err(GxtbError::InvalidInput(format!(
                        "the block translation {translation:?} is not an integer combination \
                         of the primitive lattice vectors (fractional component {fractional} \
                         along axis {axis}); the magnetic supercell's column arithmetic is \
                         integer arithmetic and cannot round it"
                    )));
                }
                cell[axis] = rounded as i64;
            }
            integer.push(cell);
        }
        Self::with_images(
            lattice,
            positions,
            integer,
            MagneticImages::Real {
                translations: translations_cartesian.to_vec(),
                fock: hamiltonian.to_vec(),
                overlap: overlap.to_vec(),
            },
            plane,
        )
    }

    /// Orbitals per primitive cell.
    pub fn orbitals(&self) -> usize {
        self.positions.len()
    }

    /// The primitive lattice.
    pub fn lattice(&self) -> &Lattice {
        &self.lattice
    }

    /// The flux plane.
    pub fn plane(&self) -> (usize, usize) {
        self.plane
    }

    /// The orbital positions inside the home cell.
    pub fn positions(&self) -> &[[f64; 3]] {
        &self.positions
    }

    /// The signed in-plane cell area `(a_{p0} × a_{p1}) · n̂`, in bohr².
    pub fn cell_area(&self) -> f64 {
        let vectors = self.lattice.vectors();
        let a = vectors[self.plane.0];
        let b = vectors[self.plane.1];
        let cross = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt()
    }

    /// Cartesian displacement of an integer cell translation.
    fn cell_vector(&self, cell: [i64; 3]) -> [f64; 3] {
        let vectors = self.lattice.vectors();
        let mut out = [0.0f64; 3];
        for axis in 0..3 {
            for component in 0..3 {
                out[component] += cell[axis] as f64 * vectors[axis][component];
            }
        }
        out
    }

    /// Coordinates after orthogonal projection onto the physical field plane.
    fn plane_coordinates(&self, position: [f64; 3]) -> [f64; 2] {
        self.plane_dual
            .map(|dual| crate::molecule::dot(dual, position))
    }
}

/// The magnetic cell of a CONVERGED g-xTB CRYSTAL, from one reference channel.
///
/// `images` is the MINIMUM-IMAGE family of the converged BvK state
/// ([`crate::dfpt::dk_sternheimer::BlochImages::of`] over a
/// [`crate::dfpt::ground_state::BlochGroundState`] — `from_supercell_state`
/// for a closed shell, `..._for_spin` for one channel of a collinear open
/// shell, periodic open-shell response). `ao_position` is the primitive AO centre list
/// [`crate::dfpt::field::primitive_ao_positions`] builds, and `replication`
/// the BvK factors the state was converged on.
///
/// # Why the MINIMUM-IMAGE family and not the raw torus blocks
///
/// This is the difference between a correct flux and a plausible wrong one.
/// The raw cell-major family `H_torus(T) = Σ_n H(T + n·N·a)` labels every
/// contribution by the REPRESENTATIVE `T` of its torus class, so on a
/// `[3,1,1]` torus the `−a₁` hopping is stored in the `+2a₁` block. The
/// Peierls phase is a function of the DISPLACEMENT, so phasing that block as
/// `+2a₁` gives the `−a₁` bond the wrong area — a wrong flux, with nothing
/// downstream to notice. [`crate::dfpt::dk_sternheimer::BlochImages`] relabels
/// each AO PAIR onto its own minimum image and SPLITS an exact tie in half,
/// which is exactly what a Peierls phase needs: at `N = 2` the `±a₁` halves
/// then carry opposite phases and the assembled Hamiltonian stays Hermitian
/// (the Hermiticity assert in [`MagneticSupercell::bloch_cartesian`] is what
/// would catch the alternative).
///
/// # Which phase this applies, and to what
///
/// The converged `F(T)` and `S(T)` are phased pair by pair with the
/// Peierls/London phase of design §8.1's `LondonPhaseModel::PairMidpoint`,
/// expressed in the Landau gauge (see the module docs for the exact
/// relation). Phasing the whole converged Fock block is the design §8.1
/// convention "`H0(B)` inherits the London phase of the overlap it was built
/// from" carried to the SCF Fock: every two-centre channel inside it — `H0`,
/// the charge potential's `½(v_μ+v_ν)S_μν` map, the AES blocks, the exchange
/// — is a multiple of a two-centre overlap-like object on the same pair and
/// inherits the same scalar.
///
/// # The BvK range condition, enforced and stated
///
/// The family carries only the translations of the BvK torus the SCF ran on,
/// so the construction is exact while the Hamiltonian's real-space range fits
/// inside that torus. A torus with a SINGLE cell along either in-plane axis
/// has no range at all — every image folds onto `T = 0` and every in-plane
/// bond would enclose zero area — so that case is REFUSED rather than
/// answered with a flux of zero.
///
/// # Errors
/// [`GxtbError::InvalidInput`] when either in-plane replication is `1`, plus
/// an unfolded k-dependent family, and everything
/// [`MagneticCell::from_bloch_blocks`] refuses.
pub fn crystal_magnetic_cell(
    images: &crate::dfpt::dk_sternheimer::BlochImages,
    replication: [usize; 3],
    ao_position: &[[f64; 3]],
    plane: (usize, usize),
) -> Result<MagneticCell> {
    if images.unaliased_metric {
        return Err(GxtbError::InvalidInput(
            "Peierls magnetic cells require matched real-space Fock/overlap blocks; the k-dependent orthogonal interpolant must not be consumed through its legacy Fock blocks. Use BlochImages::of for this finite-range model".into(),
        ));
    }
    if plane.0 >= 3 || plane.1 >= 3 || plane.0 == plane.1 {
        return Err(GxtbError::InvalidInput(format!(
            "the flux plane must be two DISTINCT lattice axes in 0..3, got {plane:?}"
        )));
    }
    for axis in [plane.0, plane.1] {
        if replication[axis] < 2 {
            return Err(GxtbError::InvalidInput(format!(
                "REFUSED (stage {MAG_PBC_STAGE}): the BvK torus is {replication:?}, which has \
                 a SINGLE cell along lattice axis {} of the flux plane. The magnetic \
                 supercell phases the real-space blocks by their DISPLACEMENT, and on a \
                 one-cell torus every image of a bond folds onto T = 0 — so every in-plane \
                 bond would enclose zero area and the flux would be silently zero. Converge \
                 the state on a torus with at least two cells along each in-plane axis \
                 (three or more resolves the +T / -T pair without splitting a tie)",
                axis + 1
            )));
        }
    }
    let lattice = Lattice::new(images.primitive_vectors)?;
    MagneticCell::from_bloch_blocks(
        lattice,
        ao_position.to_vec(),
        &images.translations,
        &images.fock,
        &images.overlap,
        plane,
    )
}

// ---------------------------------------------------------------------------
// The magnetic supercell
// ---------------------------------------------------------------------------

/// A `q × 1` magnetic supercell at flux `p/q`, as an ordinary Bloch problem.
///
/// The supercell lattice is `A_{p0} = q a_{p0}`, `A_{p1} = a_{p1}`,
/// `A_third = a_third`, and the orbital index is `(column, orbital)` with
/// `column ∈ 0..q`.
#[derive(Clone, Debug)]
pub struct MagneticSupercell<'a> {
    cell: &'a MagneticCell,
    flux: CommensurateFlux,
    /// The rigid spin-Zeeman shift of THIS channel, in Hartree (see the
    /// module docs: it is exactly a constant because the operator is
    /// proportional to the metric).
    zeeman_shift: f64,
}

struct MagneticImagePlacement {
    column: usize,
    wrapped_column: usize,
    bloch_translation: [f64; 3],
    bra_shift: [f64; 3],
    ket_shift: [f64; 3],
    translated_u: f64,
    shear_phase: f64,
}

/// Largest `|H − Hᴴ|` the assembled magnetic supercell may show.
///
/// Both the Hamiltonian and metric must satisfy this bound after the magnetic translations.
pub const SUPERCELL_HERMITICITY_TOLERANCE: f64 = 1.0e-10;

impl<'a> MagneticSupercell<'a> {
    /// Build at a quantized flux, with no spin-Zeeman shift (the restricted
    /// reference, or the orbital half of an unrestricted one).
    pub fn new(cell: &'a MagneticCell, flux: CommensurateFlux) -> Self {
        Self {
            cell,
            flux,
            zeeman_shift: 0.0,
        }
    }

    /// The same, for one collinear spin channel: `α` is the LOWERED channel
    /// (`super::field::spin_zeeman_shift`'s convention), so
    /// `shift_α = −(g_e μ_B/2)|B|` and `shift_β = +(g_e μ_B/2)|B|`.
    pub fn for_spin(cell: &'a MagneticCell, flux: CommensurateFlux, alpha: bool) -> Self {
        let magnitude = super::field::ELECTRON_G_FACTOR
            * super::field::BOHR_MAGNETON_AU
            * 0.5
            * flux.field_magnitude_au();
        Self {
            cell,
            flux,
            zeeman_shift: if alpha { -magnitude } else { magnitude },
        }
    }

    /// The flux this supercell was built at.
    pub fn flux(&self) -> CommensurateFlux {
        self.flux
    }

    /// The rigid spin-Zeeman shift of this channel (Hartree).
    pub fn zeeman_shift(&self) -> f64 {
        self.zeeman_shift
    }

    /// The zero-field cell.
    pub fn cell(&self) -> &MagneticCell {
        self.cell
    }

    /// `q · orbitals` — the dimension of the magnetic Bloch problem.
    pub fn dimension(&self) -> usize {
        self.flux.denominator * self.cell.orbitals()
    }

    /// The supercell lattice vectors (`q a_{p0}` along the column axis).
    pub fn supercell_vectors(&self) -> [[f64; 3]; 3] {
        let mut vectors = *self.cell.lattice.vectors();
        for component in 0..3 {
            vectors[self.cell.plane.0][component] *= self.flux.denominator as f64;
        }
        vectors
    }

    /// The supercell reciprocal rows.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] when the supercell vectors are degenerate.
    pub fn supercell_reciprocal(&self) -> Result<[[f64; 3]; 3]> {
        Ok(*Lattice::new(self.supercell_vectors())?.reciprocal())
    }

    /// Cartesian position of supercell orbital `(column, orbital)`.
    pub fn orbital_position(&self, column: usize, orbital: usize) -> [f64; 3] {
        let mut cell = [0i64; 3];
        cell[self.cell.plane.0] = column as i64;
        let shift = self.cell.cell_vector(cell);
        let base = self.cell.positions[orbital];
        [base[0] + shift[0], base[1] + shift[1], base[2] + shift[2]]
    }

    /// Every supercell orbital position, in the index order
    /// `column * orbitals + orbital`.
    pub fn orbital_positions(&self) -> Vec<[f64; 3]> {
        let mut out = Vec::with_capacity(self.dimension());
        for column in 0..self.flux.denominator {
            for orbital in 0..self.cell.orbitals() {
                out.push(self.orbital_position(column, orbital));
            }
        }
        out
    }

    /// The LANDAU-gauge Peierls phase angle of a directed pair, bra at
    /// `to`, ket at `from` (Cartesian positions).
    ///
    /// `θ = −2π φ ū (v_to − v_from)` in fractional coordinates of the flux
    /// plane, `ū = ½(u_to + u_from)`. The minus sign is the electron's
    /// charge and gives the molecular London phase
    /// `+B·(R_bra×R_ket)/(2c)` in the symmetric gauge.
    pub fn peierls_angle(&self, to: [f64; 3], from: [f64; 3]) -> f64 {
        let [u_to, v_to] = self.cell.plane_coordinates(to);
        let [u_from, v_from] = self.cell.plane_coordinates(from);
        -std::f64::consts::TAU * self.flux.flux_quanta * (0.5 * (u_to + u_from)) * (v_to - v_from)
    }

    fn transverse_magnetic_geometry(&self) -> Result<(usize, [f64; 2])> {
        let third = 3 - self.cell.plane.0 - self.cell.plane.1;
        let [u, v] = self
            .cell
            .plane_coordinates(self.cell.lattice.vectors()[third]);
        for flux in [self.flux.flux_quanta * u, self.flux.numerator as f64 * v] {
            if (flux - flux.round()).abs() > 1e-10 {
                return Err(GxtbError::InvalidInput(format!(
                    "the field normal to the selected plane threads {flux:.12} flux quanta through a transverse magnetic-supercell face; the magnetic translations require integer flux through each face"
                )));
            }
        }
        Ok((third, [u, v]))
    }

    fn place_image(
        &self,
        column: usize,
        translation: [i64; 3],
        (third, [u, v]): (usize, [f64; 2]),
    ) -> MagneticImagePlacement {
        let axis = self.cell.plane.0;
        let q = self.flux.denominator as i64;
        let mut ket_cell = translation;
        ket_cell[axis] += column as i64;
        let mut bra_cell = [0i64; 3];
        bra_cell[axis] = column as i64;
        let wrapped = ket_cell[axis].rem_euclid(q);
        let shift = (ket_cell[axis] - wrapped) / q;
        let mut supercell_translation = ket_cell;
        supercell_translation[axis] = shift * q;
        let turns = translation[third] as f64;
        MagneticImagePlacement {
            column,
            wrapped_column: wrapped as usize,
            bloch_translation: self.cell.cell_vector(supercell_translation),
            bra_shift: self.cell.cell_vector(bra_cell),
            ket_shift: self.cell.cell_vector(ket_cell),
            translated_u: shift as f64 * q as f64 + turns * u,
            // Each repeat of the skew vector translates the gauge origin.
            shear_phase: 0.5 * turns * (turns - 1.0) * u * v,
        }
    }

    fn image_phase(&self, image: &MagneticImagePlacement, bra: usize, ket: usize) -> c64 {
        self.image_phase_at(image, self.cell.positions[bra], self.cell.positions[ket])
    }

    fn image_phase_at(
        &self,
        image: &MagneticImagePlacement,
        bra: [f64; 3],
        ket: [f64; 3],
    ) -> c64 {
        let bra_position = std::array::from_fn(|a| bra[a] + image.bra_shift[a]);
        let ket_position = std::array::from_fn(|a| ket[a] + image.ket_shift[a]);
        let v_ket = self.cell.plane_coordinates(ket)[1];
        let boundary = -std::f64::consts::TAU
            * self.flux.flux_quanta
            * (image.translated_u * v_ket + image.shear_phase);
        let angle = self.peierls_angle(bra_position, ket_position) + boundary;
        c64::new(angle.cos(), angle.sin())
    }

    /// `(H(k), S(k))` of the magnetic supercell at a SUPERCELL-fractional `k`.
    ///
    /// The `k` is in units of the SUPERCELL reciprocal rows, so the Brillouin
    /// zone it runs over is the magnetic one (`q` times smaller along the
    /// column axis than the primitive zone).
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] for a non-finite `k` or when the assembled
    /// Hamiltonian is not Hermitian, or the chosen supercell is incommensurate with the field.
    pub fn bloch(&self, k_fractional: [f64; 3]) -> Result<(Mat<c64>, Mat<c64>)> {
        if k_fractional.iter().any(|value| !value.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "the magnetic Bloch solve needs a finite fractional k, got {k_fractional:?}"
            )));
        }
        let reciprocal = self.supercell_reciprocal()?;
        let mut k = [0.0f64; 3];
        for (axis, row) in reciprocal.iter().enumerate() {
            for component in 0..3 {
                k[component] += k_fractional[axis] * row[component];
            }
        }
        self.bloch_cartesian(k)
    }

    /// [`Self::bloch`] at a CARTESIAN `k`.
    ///
    /// # Errors
    /// As [`Self::bloch`].
    pub fn bloch_cartesian(&self, k: [f64; 3]) -> Result<(Mat<c64>, Mat<c64>)> {
        self.bloch_cartesian_derivative(k, &[])
    }

    /// Cartesian momentum derivatives of the magnetic Bloch Hamiltonian
    /// and overlap at fixed flux. Each entry in `axes` selects a Cartesian
    /// component of `k` in inverse bohr. Repeated axes give higher
    /// derivatives, and an empty slice gives the undifferentiated operators.
    /// The magnetic boundary phase is held fixed while differentiating the
    /// ordinary Bloch phase of each magnetic-supercell translation.
    ///
    /// # Errors
    /// An invalid Cartesian axis, a non-Hermitian pencil, or an
    /// incommensurate field. Real field-free Fock images must have their
    /// adjoint partners on the opposite translations.
    pub fn bloch_cartesian_derivative(
        &self,
        k: [f64; 3],
        axes: &[usize],
    ) -> Result<(Mat<c64>, Mat<c64>)> {
        if k.iter().any(|v| !v.is_finite()) {
            return Err(GxtbError::InvalidInput(
                "magnetic Cartesian k must be finite".into(),
            ));
        }
        if axes.iter().any(|&axis| axis >= 3) {
            return Err(GxtbError::InvalidInput(
                "magnetic Bloch derivatives need Cartesian axes in 0..3".into(),
            ));
        }
        if self.flux.flux_quanta == 0.0
            && self.flux.denominator == 1
            && let MagneticImages::Real {
                translations,
                fock,
                overlap,
            } = &self.cell.images
        {
            use crate::dfpt::dk_sternheimer::{bloch_derivative, hermitian_bloch_derivative};
            use crate::periodic::complex::bloch_matrix;

            // Use the same real-space image pairs as the field-free crystal,
            // including its exact Hermitian accumulation of the Fock.
            let h = hermitian_bloch_derivative(fock, translations, k, axes)?;
            let s = if axes.is_empty() {
                bloch_matrix(overlap, translations, k)?
            } else {
                bloch_derivative(overlap, translations, k, axes)?
            };
            return self.checked_bloch_pencil(h, s);
        }
        let transverse = self.transverse_magnetic_geometry()?;
        let q = self.flux.denominator;
        let orbitals = self.cell.orbitals();
        let dimension = q * orbitals;
        let mut hamiltonian = Mat::<c64>::zeros(dimension, dimension);
        let mut overlap = Mat::<c64>::zeros(dimension, dimension);
        let magnetic_scale = self.flux.field_au / (2.0 * SPEED_OF_LIGHT_AU);
        // Use the order of the supplied translation blocks for the finite
        // magnetic phase. The field-free real crystal uses its paired fold
        // above, while a cell supplied with complex blocks keeps this order.
        for (index, &translation) in self.cell.translations.iter().enumerate() {
            for column in 0..q {
                let placement = self.place_image(column, translation, transverse);
                let bloch_angle = crate::molecule::dot(k, placement.bloch_translation);
                let mut bloch = c64::new(bloch_angle.cos(), bloch_angle.sin());
                for &axis in axes {
                    bloch *= c64::new(0.0, placement.bloch_translation[axis]);
                }
                for bra in 0..orbitals {
                    for ket in 0..orbitals {
                        let [mut h, s] = self.cell.images.values(index, (bra, ket));
                        if magnetic_scale != 0.0
                            && let Some(kinetic) = &self.cell.gaussian_kinetic
                        {
                            let [first, second] = kinetic.coefficients(index, (bra, ket));
                            h += magnetic_scale * (first + magnetic_scale * second);
                        }
                        if h == c64::new(0.0, 0.0) && s == c64::new(0.0, 0.0) {
                            continue;
                        }
                        let peierls = self.image_phase(&placement, bra, ket);
                        let row = placement.column * orbitals + bra;
                        let col = placement.wrapped_column * orbitals + ket;
                        hamiltonian[(row, col)] += h * peierls * bloch;
                        overlap[(row, col)] += s * peierls * bloch;
                    }
                }
            }
        }
        self.checked_bloch_pencil(hamiltonian, overlap)
    }

    fn checked_bloch_pencil(
        &self,
        hamiltonian: Mat<c64>,
        overlap: Mat<c64>,
    ) -> Result<(Mat<c64>, Mat<c64>)> {
        let defect = hermiticity_defect(&hamiltonian).max(hermiticity_defect(&overlap));
        if !(defect <= SUPERCELL_HERMITICITY_TOLERANCE) {
            return Err(GxtbError::InvalidInput(format!(
                "magnetic Bloch Hamiltonian or overlap violates Hermiticity (defect {defect:.3e}) at flux {}/{}",
                self.flux.numerator, self.flux.denominator
            )));
        }
        Ok((hamiltonian, overlap))
    }

    /// `H(k) C = S(k) C ε` on the magnetic supercell, with the spin-Zeeman
    /// shift of this channel already added to the eigenvalues.
    ///
    /// # Errors
    /// As [`Self::bloch`], plus whatever the generalized eigensolver refuses.
    pub fn solve_at(&self, k_fractional: [f64; 3]) -> Result<ComplexEigenDecomposition> {
        let (hamiltonian, overlap) = self.bloch(k_fractional)?;
        let mut eigen = generalized_hermitian_eigen(&hamiltonian, &overlap)?;
        if self.zeeman_shift != 0.0 {
            for value in eigen.values.iter_mut() {
                *value += self.zeeman_shift;
            }
        }
        for value in &eigen.values {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "a magnetic band energy at k = {k_fractional:?} is not finite"
                )));
            }
        }
        Ok(eigen)
    }

    /// The finite-`b` overlap metric `S(k, k+b)` of the magnetic supercell —
    /// the `CONV-POS` object [`crate::dfpt::berry::link_overlap`] builds for a
    /// crystal, here over the magnetic orbitals.
    ///
    /// # Errors
    /// As [`Self::bloch_cartesian`].
    pub fn link(&self, k_cartesian: [f64; 3], b_cartesian: [f64; 3]) -> Result<Mat<c64>> {
        let mut midpoint = [0.0f64; 3];
        for axis in 0..3 {
            midpoint[axis] = k_cartesian[axis] + 0.5 * b_cartesian[axis];
        }
        let (_, folded) = self.bloch_cartesian(midpoint)?;
        let positions = self.orbital_positions();
        let phases: Vec<c64> = positions
            .iter()
            .map(|position| {
                let angle = -0.5 * crate::molecule::dot(b_cartesian, *position);
                c64::new(angle.cos(), angle.sin())
            })
            .collect();
        let n = folded.nrows();
        let mut out = Mat::<c64>::zeros(n, n);
        for row in 0..n {
            for col in 0..n {
                out[(row, col)] = phases[row] * folded[(row, col)] * phases[col];
            }
        }
        Ok(out)
    }

    /// The SYMMETRIC-gauge magnetic supercell minus `D H_L D†`, as a measured
    /// defect.
    ///
    /// The symmetric-gauge pair factor is `exp(+i B·(R_bra × R_ket)/(2c))`.
    /// The Landau gauge permits a `q × 1` magnetic cell. The two gauges differ
    /// by `A_L − A_S = ∇χ`, `χ(r) = ½ B u v · area` in the plane's fractional
    /// coordinates, i.e. by the DIAGONAL unitary `D = diag(e^{iχ(τ_μ)/c})`.
    /// This returns `max |H_S − D H_L D†|`, so the identity is measured on the
    /// caller's own cell rather than asserted in a comment.
    ///
    /// The comparison is made at `k = 0` on the `T = 0` block only, because
    /// the symmetric-gauge phase is NOT `q`-column periodic and its wrapped
    /// blocks are not the same operator at all — the identity that can be
    /// checked is the one between the two gauges' PAIR PHASES, which is what
    /// the `T = 0` (intra-supercell) block carries in full.
    ///
    /// # Errors
    /// As [`Self::bloch_cartesian`].
    pub fn symmetric_gauge_defect(&self) -> Result<f64> {
        let orbitals = self.cell.orbitals();
        let q = self.flux.denominator;
        let field = field_from_flux(self.flux.flux_quanta, self.cell.cell_area());
        // The gauge function `χ(r)/c`, written in the plane's own FRACTIONAL
        // coordinates times the cell area — the same coordinates the Landau
        // phase is written in, which is what makes the difference below a
        // pure site function.
        let chi = |position: [f64; 3]| -> f64 {
            let [u, v] = self.cell.plane_coordinates(position);
            0.5 * field * self.cell.cell_area() * u * v / SPEED_OF_LIGHT_AU
        };
        let mut worst = 0.0f64;
        for column in 0..q {
            for bra in 0..orbitals {
                let bra_position = self.orbital_position(column, bra);
                for ket_column in 0..q {
                    for ket in 0..orbitals {
                        let ket_position = self.orbital_position(ket_column, ket);
                        // The symmetric-gauge pair phase of design §8.8:
                        // (1/2c) B·(R_A × R_B) with B along the plane normal.
                        let cross = signed_area(bra_position, ket_position, self.cell);
                        let symmetric = 0.5 * field * cross / SPEED_OF_LIGHT_AU;
                        let landau = self.peierls_angle(bra_position, ket_position);
                        let gauge = chi(bra_position) - chi(ket_position);
                        // exp(i symmetric) vs exp(i(landau + gauge)).
                        let difference = symmetric - (landau + gauge);
                        let wrapped = difference
                            - std::f64::consts::TAU * (difference / std::f64::consts::TAU).round();
                        worst = worst.max(wrapped.abs());
                    }
                }
            }
        }
        Ok(worst)
    }
}

/// `n̂ · (R_A × R_B)` with `n̂` the plane normal — the area the symmetric-gauge
/// pair phase integrates.
fn cross_product(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn signed_area(a: [f64; 3], b: [f64; 3], cell: &MagneticCell) -> f64 {
    let vectors = cell.lattice.vectors();
    let (u_axis, v_axis) = cell.plane;
    let u = vectors[u_axis];
    let v = vectors[v_axis];
    let normal = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let norm = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    let cross = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    (cross[0] * normal[0] + cross[1] * normal[1] + cross[2] * normal[2]) / norm
}

fn hermiticity_defect(matrix: &Mat<c64>) -> f64 {
    let n = matrix.nrows();
    let mut worst = 0.0f64;
    for row in 0..n {
        for col in 0..n {
            let difference = matrix[(row, col)] - matrix[(col, row)].conj();
            let norm = difference.re.hypot(difference.im);
            if !norm.is_finite() {
                return f64::INFINITY;
            }
            worst = worst.max(norm);
        }
    }
    worst
}

// ---------------------------------------------------------------------------
// The spectrum
// ---------------------------------------------------------------------------

/// The magnetic band structure at one flux: `E_n(k; p/q)` on a mesh.
#[derive(Clone, Debug)]
pub struct MagneticBands {
    /// The flux.
    pub flux: CommensurateFlux,
    /// Supercell-fractional `k` points, in the mesh order.
    pub kpoints: Vec<[f64; 3]>,
    /// `energies[k][band]`, ascending in `band`.
    pub energies: Vec<Vec<f64>>,
    /// The rigid spin-Zeeman shift already included (Hartree).
    pub zeeman_shift: f64,
    /// Every energy, sorted — the column of the Hofstadter butterfly.
    pub spectrum: Vec<f64>,
}

impl MagneticBands {
    /// `min_k ε_{n+1} − max_k ε_n` — the INDIRECT gap above band `n` (bands
    /// counted from 0). An empty or incomplete sample has no gap.
    ///
    /// The indirect gap is the one that governs the filling; a positive
    /// DIRECT gap at a fixed band count does not make a filling insulating,
    /// and using it is the trap theory §16.4 names.
    pub fn indirect_gap(&self, band: usize) -> Option<f64> {
        let next = band.checked_add(1)?;
        if self.energies.is_empty() || self.kpoints.len() != self.energies.len() {
            return None;
        }
        let mut highest = f64::NEG_INFINITY;
        let mut lowest = f64::INFINITY;
        for energies in &self.energies {
            let (occupied, vacant) = (*energies.get(band)?, *energies.get(next)?);
            if !occupied.is_finite() || !vacant.is_finite() {
                return None;
            }
            highest = highest.max(occupied);
            lowest = lowest.min(vacant);
        }
        let gap = lowest - highest;
        gap.is_finite().then_some(gap)
    }
}

/// `E_n(k; p/q)` over a uniform mesh of the MAGNETIC Brillouin zone.
///
/// `mesh` is given per SUPERCELL reciprocal axis.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for a mesh with a zero division, plus
/// everything [`MagneticSupercell::solve_at`] refuses.
pub fn magnetic_bands(
    supercell: &MagneticSupercell<'_>,
    mesh: [usize; 3],
) -> Result<MagneticBands> {
    if mesh.contains(&0) {
        return Err(GxtbError::InvalidInput(format!(
            "the magnetic band mesh needs at least one point per axis, got {mesh:?}"
        )));
    }
    let mut kpoints = Vec::with_capacity(mesh[0] * mesh[1] * mesh[2]);
    let mut energies = Vec::with_capacity(mesh[0] * mesh[1] * mesh[2]);
    let mut spectrum = Vec::new();
    for n0 in 0..mesh[0] {
        for n1 in 0..mesh[1] {
            for n2 in 0..mesh[2] {
                let k = [
                    n0 as f64 / mesh[0] as f64,
                    n1 as f64 / mesh[1] as f64,
                    n2 as f64 / mesh[2] as f64,
                ];
                let eigen = supercell.solve_at(k)?;
                spectrum.extend_from_slice(&eigen.values);
                energies.push(eigen.values.clone());
                kpoints.push(k);
            }
        }
    }
    spectrum.sort_by(f64::total_cmp);
    Ok(MagneticBands {
        flux: supercell.flux,
        kpoints,
        energies,
        zeeman_shift: supercell.zeeman_shift,
        spectrum,
    })
}

// ---------------------------------------------------------------------------
// The Hall half: the occupied manifold of §8.9
// ---------------------------------------------------------------------------

/// The occupied manifold of a magnetic supercell, for
/// [`crate::dfpt::hall::chern_number`].
///
/// design §8.9 says `dfpt::hall` "takes ANY occupied Bloch manifold through the
/// [`crate::dfpt::hall::OccupiedManifold`] trait … without touching the
/// plaquette algebra". This is that third implementation; the plaquette
/// algebra is untouched.
pub struct MagneticManifold<'a> {
    supercell: &'a MagneticSupercell<'a>,
    occupied: usize,
    reciprocal: [[f64; 3]; 3],
}

impl<'a> MagneticManifold<'a> {
    /// `occupied` bands of the magnetic supercell, counted per magnetic `k`.
    ///
    /// The FULL manifold (`occupied == dimension`) is allowed on purpose: its
    /// Chern number is `0` identically, and that is the TKNN sum rule
    /// `Σ_n C_n = 0` of design §8.8 gate 3 in the form that can be MEASURED
    /// rather than summed from per-band numbers that a gap closing would
    /// interrupt.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] for an empty or over-full manifold, or a
    /// degenerate supercell lattice.
    pub fn new(supercell: &'a MagneticSupercell<'a>, occupied: usize) -> Result<Self> {
        let dimension = supercell.dimension();
        if occupied == 0 || occupied > dimension {
            return Err(GxtbError::InvalidInput(format!(
                "the magnetic Chern number needs 1 ≤ N_occ ≤ {dimension}, got {occupied}; an \
                 empty manifold has nothing to follow"
            )));
        }
        Ok(Self {
            supercell,
            occupied,
            reciprocal: supercell.supercell_reciprocal()?,
        })
    }
}

impl crate::dfpt::hall::OccupiedManifold for MagneticManifold<'_> {
    fn occupied(&self, fractional: [f64; 3]) -> Result<Mat<c64>> {
        let eigen = self.supercell.solve_at(fractional)?;
        let dimension = self.supercell.dimension();
        let mut block = Mat::<c64>::zeros(dimension, self.occupied);
        for row in 0..dimension {
            for band in 0..self.occupied {
                block[(row, band)] = eigen.vectors[(row, band)];
            }
        }
        Ok(block)
    }

    fn link(&self, k_cartesian: [f64; 3], b_cartesian: [f64; 3]) -> Result<Mat<c64>> {
        self.supercell.link(k_cartesian, b_cartesian)
    }

    fn cartesian_k(&self, fractional: [f64; 3]) -> [f64; 3] {
        let mut out = [0.0f64; 3];
        for (axis, row) in self.reciprocal.iter().enumerate() {
            for component in 0..3 {
                out[component] += fractional[axis] * row[component];
            }
        }
        out
    }

    fn reciprocal(&self) -> [[f64; 3]; 3] {
        self.reciprocal
    }

    fn occupied_bands(&self) -> usize {
        self.occupied
    }
}

// ---------------------------------------------------------------------------
// What is NOT built
// ---------------------------------------------------------------------------

/// Capability guard for the general self-consistent magnetic `k`-SCF.
///
/// Use [`periodic_magnetic_gamma_scf`] for the restricted fixed-basis Γ model.
/// A general magnetic momentum mesh also needs to assemble the shared density
/// and exchange kernel from all its complex momentum blocks.
///
/// # Errors
/// Always [`GxtbError::NotImplemented`].
pub fn periodic_magnetic_scf() -> Result<()> {
    Err(GxtbError::NotImplemented {
        feature: "a SELF-CONSISTENT finite-B periodic SCF on the magnetic supercell: the \
                  magnetic bands of the commensurate-flux magnetic supercell are the Peierls spectrum of the converged \
                  ZERO-FIELD Hamiltonian, and re-converging the density in the field needs \
                  the complex k-SCF on the magnetic supercell together with the exchange \
                  kernel on a COMPLEX real-space density (the design §12 (the primitive-cell Fock) blocker that also \
                  holds §8.6 step 2 of design §8.6)"
            .to_string(),
        stage: "the self-consistent periodic magnetic SCF (design §8.8 follow-on)".to_string(),
    })
}

/// A general THREE-DIMENSIONAL `B` — REFUSED by name.
///
/// design §8.8 scopes the commensurate-flux magnetic supercell to two dimensions, or a 3D cell with `B`
/// along a reciprocal-lattice vector and the flux taken through the plane
/// normal to it. A general 3D `B` needs commensuration in two INDEPENDENT
/// plaquettes at once, which is a different supercell construction.
///
/// # Errors
/// Always [`GxtbError::NotImplemented`].
pub fn general_three_dimensional_field(field: [f64; 3]) -> Result<()> {
    Err(GxtbError::NotImplemented {
        feature: format!(
            "a general three-dimensional B = [{:.6e}, {:.6e}, {:.6e}] a.u.: commensuration in \
             ONE plaquette gives the q x 1 magnetic cell of the commensurate-flux magnetic supercell, but a field with \
             components through two independent plaquettes must be commensurate in BOTH at \
             once, and the magnetic cell is then q1 x q2",
            field[0], field[1], field[2]
        ),
        stage: "a general three-dimensional magnetic field (design §8.8 scope)".to_string(),
    })
}
