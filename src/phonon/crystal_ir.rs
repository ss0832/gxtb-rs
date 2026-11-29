// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Crystal lattice IR: the mode oscillator strengths, the frequency-dependent
//! dielectric function and the normal-incidence reflectivity (design §18.2,
//! route crystal lattice IR).
//!
//! ```text
//!   ε_αβ(ω) = ε∞_αβ + (4π/V) Σ_m  S^m_αβ / (ω_m² − ω² − iγω)
//!   R_α(ω)  = |(√ε_αα(ω) − 1) / (√ε_αα(ω) + 1)|²
//! ```
//!
//! with `S^m_αβ = Z^m_α Z^m_β` the oscillator strength
//! ([`crate::phonon::dielectric`], which owns the mode effective charge and
//! the `ω → 0` limit of this same expression). The static route is the `ω = 0,
//! γ = 0` case of what is here, and both read the SAME `S^m` so they cannot
//! drift apart.
//!
//! # `γ` is an INPUT. It is never modelled.
//!
//! The damping has no first-principles value in this crate: it stands for
//! anharmonic decay, isotope and defect scattering, and instrumental width,
//! none of which the harmonic spectrum knows about. It is a required argument,
//! it is echoed on every result and written into the header of every spectrum
//! file, and there is no default that would let a number be quoted without
//! one. A `γ ≤ 0` is refused rather than clamped: at `γ = 0` the expression
//! has a real pole and `R(ω)` at `ω = ω_m` is not a number.
//!
//! # What the result says about where it came from
//!
//! [`CrystalIrSource`] carries the Born-charge route, the `ε∞` that went in,
//! the BvK torus the spectrum was computed on, the cell volume and — because
//! this module CANNOT detect it — the caller's declaration of whether the
//! phonon spectrum is the TRANSVERSE one. `ε(ω)` built from an LO-split
//! spectrum double counts the macroscopic field, so
//! [`SpectrumDeclaration::LoSplit`] is a typed refusal rather than a warning.
//!
//! # The numerically hostile part, and what is done about it
//!
//! `S^m/(ω_m² − ω² − iγω)` is evaluated near its own pole, and the modes span
//! orders of magnitude. Two things:
//!
//! * **The denominator is FACTORED**: `ω_m² − ω²` is computed as
//!   `(ω_m − ω)(ω_m + ω)`, never as a difference of two squares. Near
//!   resonance the squares agree in their leading digits and subtracting them
//!   throws those digits away, while the factored form keeps the small
//!   difference at the precision of the inputs. This is the direct sibling of
//!   the Vandermonde-centering defect found in `phonon::qha`.
//! * **The complex division is SMITH'S ALGORITHM**, not `(a − ib)/(a² + b²)`.
//!   The squares in that textbook form overflow or underflow when the real
//!   and imaginary parts differ by many orders of magnitude — a lightly
//!   damped mode far from resonance — and at `ω = 0` it computes `n·a/a²`
//!   where the static route computes `n/a`, which costs an ULP and makes the
//!   two routes disagree in the last digit. Smith's form reduces to exactly
//!   `n/a` there, so [`epsilon_at`] at `ω = 0` IS
//!   `dielectric::StaticDielectric::epsilon_static`, bit for bit, and the
//!   gate that says so needs no tolerance.
//! * **The cancellation is MEASURED, not assumed away.** The sum is
//!   accumulated in mode order (so it is reproducible), and
//!   [`CrystalIrSpectrum::worst_cancellation`] is
//!   `max over the grid of Σ_m|term| / |Σ_m term|` on the real part — the
//!   standard conditioning number of a signed sum. A reader can see whether
//!   the curve is a sum of comparable terms or a cancellation of large ones.
//!
//! # The two gates design §18.2 asks for
//!
//! * **LST.** `ε(0)/ε∞ = Π_m (ω_LO,m/ω_TO,m)²`, with the LO spectrum obtained
//!   by adding the non-analytic term to the Γ dynamical matrix
//!   ([`crate::phonon::dd_split::DipoleDipoleSplit::nonanalytic_gamma_matrix`],
//!   the Ewald-split kernel with its Gonze–Lee on-site correction). The two
//!   sides consume the same `Z*` and `ε∞` but are built by INDEPENDENT code
//!   with independent prefactor, mass-weighting and volume conventions, which
//!   is the class of error this catches. It is NOT a falsification of `Z*`
//!   itself, and the report says so.
//! * **The acoustic branches carry ZERO oscillator strength**, asserted on
//!   their computed `S^m` (`dielectric::StaticDielectric::acoustic_strength`)
//!   rather than by skipping them. A rigid translation's mode effective
//!   charge is the acoustic sum `Σ_κ Z*_κ`; asserting it is zero is a real
//!   check on the charges, whereas stepping over the mode checks nothing.

use crate::anharmonic::vpt2::HARTREE_TO_CM;
use crate::error::{GxtbError, Result};
use crate::phonon::dielectric::{BornSource, StaticDielectric, StaticDielectricReport};

/// Whether the Γ spectrum handed to `ε(ω)` is the transverse one.
///
/// The module cannot tell: a frequency list carries no record of whether the
/// non-analytic term was added. So the caller states it and the statement is
/// echoed on the result and in the spectrum file's header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpectrumDeclaration {
    /// The caller declares the spectrum TRANSVERSE — `D(Γ)` without `D^NA`.
    /// This is what `ε(ω)` needs.
    Transverse,
    /// The caller declares it LO-split. Refused: the macroscopic field is
    /// already in those frequencies and the sum would count it twice.
    LoSplit,
}

/// The `γ ≤ 0` and LO-split refusals, and the roadmap deferral, in one place.
fn lo_split_refusal() -> GxtbError {
    GxtbError::InvalidInput(
        "the phonon spectrum was declared LO-SPLIT. epsilon(omega) sums the ionic response to \
         the macroscopic field, which the LO-TO splitting has ALREADY put into those \
         frequencies, so the field would be counted twice and every oscillator strength would \
         sit at the wrong pole. Supply the TRANSVERSE spectrum (the Gamma dynamical matrix \
         without the non-analytic term) and declare it as such"
            .to_string(),
    )
}

/// Where the ingredients came from — echoed by every surface.
#[derive(Debug, Clone, PartialEq)]
pub struct CrystalIrSource {
    /// Which Born charges.
    pub born_source: BornSource,
    /// The scalar `ε∞` the caller supplied.
    pub epsilon_infinity: f64,
    /// The BvK torus the Γ spectrum and the charges were computed on.
    pub replication: [usize; 3],
    /// The caller's declaration about the spectrum (module docs).
    pub declaration: SpectrumDeclaration,
    /// Primitive cell volume, bohr³.
    pub volume: f64,
    /// The damping `γ` in cm⁻¹ — an INPUT, never modelled.
    pub damping_cm: f64,
}

impl CrystalIrSource {
    /// One line naming everything, for every surface to print verbatim.
    pub fn label(&self) -> String {
        format!(
            "Z* = {:?}, eps_inf = {:.6} (input), Gamma spectrum on {}x{}x{} DECLARED {}, \
             V = {:.4} bohr^3, damping gamma = {:.4} cm^-1 (an INPUT, not modelled)",
            self.born_source,
            self.epsilon_infinity,
            self.replication[0],
            self.replication[1],
            self.replication[2],
            match self.declaration {
                SpectrumDeclaration::Transverse => "TRANSVERSE",
                SpectrumDeclaration::LoSplit => "LO-SPLIT",
            },
            self.volume,
            self.damping_cm
        )
    }
}

/// One infrared-active mode as a spectroscopist reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IrMode {
    /// Branch index in the Γ spectrum.
    pub mode: usize,
    /// Transverse frequency, cm⁻¹.
    pub frequency_cm: f64,
    /// Mode effective charge `Z^m_α`, `e/√amu`-weighted atomic units.
    pub effective_charge: [f64; 3],
    /// `Tr S^m = |Z^m|²` — the orientationally averaged IR intensity, in the
    /// same atomic units as `effective_charge` squared. It is PROPORTIONAL to
    /// what an experiment measures and is not a km/mol: the crystal quantity
    /// is the oscillator strength, and converting it to a molecular unit
    /// would invent a normalization.
    pub intensity: f64,
    /// `(4π/V)·S^m_αα/ω_m²` per axis — this mode's share of `ε(0) − ε∞`.
    pub static_contribution: [f64; 3],
}

/// `ε(ω)` and `R(ω)` on a frequency grid.
#[derive(Debug, Clone)]
pub struct CrystalIrSpectrum {
    /// The frequency grid, cm⁻¹.
    pub frequencies_cm: Vec<f64>,
    /// `Re ε_αα(ω)` per axis: `real[axis][point]`.
    pub epsilon_real: [Vec<f64>; 3],
    /// `Im ε_αα(ω)` per axis.
    pub epsilon_imaginary: [Vec<f64>; 3],
    /// Normal-incidence reflectivity per axis, for light polarized along it.
    pub reflectivity: [Vec<f64>; 3],
    /// `max over the grid of Σ|term| / |Σ term|` on `Re ε` — the conditioning
    /// of the signed mode sum, MEASURED (module docs).
    pub worst_cancellation: f64,
    /// The largest off-diagonal complex modulus relative to the diagonal scale at the same frequency.
    /// The per-axis reflectivity above is the normal-incidence formula for a
    /// medium whose `ε` is diagonal in the Cartesian frame; this number says
    /// how far that is from true.
    pub off_diagonal_fraction: f64,
    /// Frequency and Cartesian tensor component at the maximum fraction.
    pub off_diagonal_frequency_cm: f64,
    pub off_diagonal_axes: [usize; 2],
}

/// Everything a surface needs.
#[derive(Debug, Clone)]
pub struct CrystalIrReport {
    /// Where the ingredients came from.
    pub source: CrystalIrSource,
    /// The static tensor and its per-mode parts (the `ω = 0` limit).
    pub statics: StaticDielectric,
    /// The IR-active modes.
    pub modes: Vec<IrMode>,
    /// `ε(ω)`, `R(ω)`.
    pub spectrum: CrystalIrSpectrum,
    /// `ε(0)/ε∞` per axis — the LST left-hand side.
    pub lst_left: [f64; 3],
    /// `Π_m (ω_LO/ω_TO)²` per axis from the non-analytic term — the right.
    pub lst_right: [f64; 3],
    /// `max_α |left_α − right_α| / |left_α|`, the achieved residual.
    pub lst_residual: f64,
    /// The largest acoustic `|Z^m|` against the largest optical one. Must be
    /// zero for a neutral, sum-rule-clean cell.
    pub acoustic_strength_fraction: f64,
    /// Every response solve behind the inputs converged (design §2.2).
    pub converged: bool,
    /// Every line a surface prints, in order.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold.
    pub warnings: Vec<String>,
}

/// The relative bound the LST identity is held to, and the number the report
/// prints beside the achieved residual.
///
/// Both sides are assembled in atomic units from the same `Z*` and `ε∞` but
/// by independent code (a direct mode sum against the Ewald-split
/// dipole-dipole kernel), so the agreement is limited by the eigen-solve and
/// the kernel's own convergence, not by physics.
pub const LST_TOLERANCE: f64 = 1.0e-6;

/// The bound on the acoustic oscillator strength, relative to the largest
/// optical one.
pub const ACOUSTIC_STRENGTH_TOLERANCE: f64 = 1.0e-6;

/// `ε_αβ(ω)` as `(real, imaginary)` 3×3 tensors, plus the terms' absolute sum
/// for the cancellation measure.
///
/// `frequency_cm` may be zero (then this is the static tensor) but must not be
/// negative: a negative frequency is not a point of a spectrum.
///
/// # Errors
/// A negative or non-finite frequency; a non-positive damping.
pub fn epsilon_at(
    statics: &StaticDielectric,
    frequency_cm: f64,
    damping_cm: f64,
) -> Result<([[f64; 3]; 3], [[f64; 3]; 3], f64)> {
    if !frequency_cm.is_finite() || frequency_cm < 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "a spectrum frequency must be finite and non-negative, got {frequency_cm}"
        )));
    }
    if !(damping_cm > 0.0) || !damping_cm.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the damping gamma must be positive and finite, got {damping_cm}. It is an INPUT: \
             at gamma = 0 the dielectric function has a real pole and the reflectivity at a \
             mode frequency is not a number"
        )));
    }
    let omega = frequency_cm / HARTREE_TO_CM;
    let gamma = damping_cm / HARTREE_TO_CM;
    let prefactor = 4.0 * std::f64::consts::PI / statics.volume;
    let mut real = statics.epsilon_infinity;
    let mut imaginary = [[0.0f64; 3]; 3];
    let mut absolute = 0.0f64;
    // Mode order: a fixed, reproducible accumulation, so the curve does not
    // depend on how the modes were enumerated.
    for mode in &statics.modes {
        let omega_m = mode.frequency_cm / HARTREE_TO_CM;
        // FACTORED, never `omega_m*omega_m - omega*omega`: near resonance the
        // two squares agree in their leading digits (module docs).
        let real_part = (omega_m - omega) * (omega_m + omega);
        let imaginary_part = -gamma * omega;
        if !(real_part.abs() > 0.0 || imaginary_part.abs() > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "the dielectric denominator vanished at {frequency_cm} cm^-1 for mode {} at \
                 {} cm^-1 — with a positive damping this cannot happen, so an input is not \
                 finite",
                mode.mode, mode.frequency_cm
            )));
        }
        // SMITH'S ALGORITHM for `1/(a + ib)`, not `(a − ib)/(a² + b²)`.
        //
        // Two reasons, and the second is the one that shows up in a gate.
        // (1) The squares in `a² + b²` overflow or underflow when `a` and `b`
        // differ by many orders of magnitude, which is exactly the regime a
        // lightly damped mode far from resonance sits in. (2) At `ω = 0` the
        // imaginary part is exactly zero, and the textbook form then computes
        // `n·a/a²` — one multiply and one divide that lose an ULP against the
        // `n/a` the static route (`dielectric::static_dielectric_tensor`)
        // performs. Smith's form reduces to exactly `n/a` there, so `ε(0)` from
        // this function IS the static tensor bit for bit and the two routes
        // cannot drift.
        let (scale, denominator, swapped) = if real_part.abs() >= imaginary_part.abs() {
            let ratio = imaginary_part / real_part;
            (ratio, real_part + imaginary_part * ratio, false)
        } else {
            let ratio = real_part / imaginary_part;
            (ratio, real_part * ratio + imaginary_part, true)
        };
        for alpha in 0..3 {
            for beta in 0..3 {
                let numerator = prefactor * mode.strength[alpha][beta];
                let (contribution_real, contribution_imaginary) = if swapped {
                    (numerator * scale / denominator, -numerator / denominator)
                } else {
                    (numerator / denominator, -numerator * scale / denominator)
                };
                real[alpha][beta] += contribution_real;
                imaginary[alpha][beta] += contribution_imaginary;
                if alpha == beta {
                    absolute += contribution_real.abs();
                }
            }
        }
    }
    Ok((real, imaginary, absolute))
}

/// Normal-incidence reflectivity from a complex `ε = re + i·im`.
///
/// `R = |(n − 1)/(n + 1)|²` with `n = √ε` the complex refractive index, taking
/// the branch with `Im n ≥ 0` (an absorbing medium). Inside a reststrahlen
/// band `Re ε < 0` and `R → 1`; that is the physics, not an overflow, so
/// nothing is clamped.
pub fn reflectivity(real: f64, imaginary: f64) -> f64 {
    let modulus = real.hypot(imaginary);
    let p;
    let q;
    if real >= 0.0 {
        p = (0.5 * modulus + 0.5 * real).sqrt();
        q = if p == 0.0 { 0.0 } else { 0.5 * imaginary / p };
    } else {
        q = (0.5 * modulus - 0.5 * real).sqrt().copysign(imaginary);
        p = 0.5 * imaginary / q;
    }
    // (n-1)/(n+1) = (epsilon-1)/(n+1)^2 also preserves weak real contrast.
    let norm = (1.0 + p).hypot(q);
    ((real - 1.0).hypot(imaginary) / norm / norm).powi(2)
}

// Roundoff in a sum of mode charges, in e/sqrt(amu).
const ACOUSTIC_CHARGE_FLOOR: f64 = 64.0 * f64::EPSILON;

fn check_acoustic_charge(acoustic: f64, optical: f64) -> Result<f64> {
    let limit = ACOUSTIC_CHARGE_FLOOR.max(ACOUSTIC_STRENGTH_TOLERANCE * optical);
    if !acoustic.is_finite() || !optical.is_finite() || acoustic > limit {
        return Err(GxtbError::InvalidInput(format!(
            "an ACOUSTIC branch violates the Born charge sum rule: maximum acoustic charge {acoustic:.3e}, optical charge {optical:.3e}, allowed acoustic charge {limit:.3e} e/sqrt(amu)"
        )));
    }
    Ok(if optical > ACOUSTIC_CHARGE_FLOOR {
        acoustic / optical
    } else {
        0.0
    })
}

/// `ε(ω)` and `R(ω)` on a uniform grid from `0` to `stop_cm`.
///
/// # Errors
/// A non-positive damping or point count; a non-positive `stop_cm`.
pub fn crystal_ir_spectrum(
    statics: &StaticDielectric,
    stop_cm: f64,
    points: usize,
    damping_cm: f64,
) -> Result<CrystalIrSpectrum> {
    if !(stop_cm > 0.0) || !stop_cm.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the spectrum must stop at a positive finite frequency, got {stop_cm}"
        )));
    }
    if points == 0 {
        return Err(GxtbError::InvalidInput(
            "a spectrum needs at least one grid point".to_string(),
        ));
    }
    let mut frequencies_cm = Vec::with_capacity(points + 1);
    let mut epsilon_real: [Vec<f64>; 3] = Default::default();
    let mut epsilon_imaginary: [Vec<f64>; 3] = Default::default();
    let mut reflectivity_curves: [Vec<f64>; 3] = Default::default();
    let mut worst_cancellation = 1.0f64;
    let mut off_diagonal_fraction = 0.0;
    let mut off_diagonal_frequency_cm = 0.0;
    let mut off_diagonal_axes = [0, 1];
    for point in 0..=points {
        let frequency = stop_cm * point as f64 / points as f64;
        let (real, imaginary, absolute) = epsilon_at(statics, frequency, damping_cm)?;
        frequencies_cm.push(frequency);
        let diagonal = (0..3)
            .map(|a| real[a][a].hypot(imaginary[a][a]))
            .fold(0.0_f64, f64::max);
        for a in 0..3 {
            for b in (a + 1)..3 {
                let magnitude = real[a][b].hypot(imaginary[a][b]);
                if magnitude > 0.0 {
                    let fraction = magnitude / diagonal;
                    if fraction > off_diagonal_fraction {
                        off_diagonal_fraction = fraction;
                        off_diagonal_frequency_cm = frequency;
                        off_diagonal_axes = [a, b];
                    }
                }
            }
        }
        // The conditioning of the signed diagonal sum, on the IONIC part
        // alone: eps_inf is a constant and would flatter the ratio.
        let ionic: f64 = (0..3)
            .map(|axis| real[axis][axis] - statics.epsilon_infinity[axis][axis])
            .map(f64::abs)
            .sum();
        if ionic > 0.0 {
            let ratio = absolute / ionic;
            if ratio > worst_cancellation {
                worst_cancellation = ratio;
            }
        }
        for axis in 0..3 {
            epsilon_real[axis].push(real[axis][axis]);
            epsilon_imaginary[axis].push(imaginary[axis][axis]);
            reflectivity_curves[axis].push(reflectivity(real[axis][axis], imaginary[axis][axis]));
        }
    }
    Ok(CrystalIrSpectrum {
        frequencies_cm,
        epsilon_real,
        epsilon_imaginary,
        reflectivity: reflectivity_curves,
        worst_cancellation,
        off_diagonal_fraction,
        off_diagonal_frequency_cm,
        off_diagonal_axes,
    })
}

/// The spectrum as a file, in the house style of `--ir-spectrum`: a header
/// that states the axis, the line shape and what the intensity is and is not,
/// the mode sticks, then the grid.
pub fn spectrum_text(report: &CrystalIrReport) -> String {
    let mut out = String::new();
    out.push_str("# g-xTB crystal lattice IR: epsilon(omega) and normal-incidence reflectivity\n");
    out.push_str(&format!("# source: {}\n", report.source.label()));
    out.push_str(
        "# line shape: DAMPED HARMONIC OSCILLATOR (Lorentzian in omega^2),\n\
         #   eps_ab(w) = eps_inf_ab + (4 pi / V) sum_m S^m_ab / (w_m^2 - w^2 - i gamma w).\n\
         #   gamma is an INPUT and is NOT modelled: it stands for anharmonic decay, isotope\n\
         #   and defect scattering and instrumental width, none of which a harmonic spectrum\n\
         #   knows about. Quoting a width from this file is quoting the width that was\n\
         #   supplied to it.\n",
    );
    out.push_str(
        "# intensity: the stick value is Tr S^m = |Z^m|^2, the orientationally averaged\n\
         #   oscillator strength in atomic units (e^2/m_e). It is PROPORTIONAL to an IR\n\
         #   absorbance and is NOT a km/mol and NOT an absorption cross-section: the crystal\n\
         #   quantity is the oscillator strength, and a molecular unit here would invent a\n\
         #   normalization.\n",
    );
    out.push_str(&format!(
        "# reflectivity: normal incidence, R = |(sqrt(eps_aa) - 1)/(sqrt(eps_aa) + 1)|^2, for\n\
         #   light polarized along each Cartesian axis. That formula assumes eps is DIAGONAL\n\
         #   in this frame; the largest relative off-diagonal modulus is {:.3e} at {:.6} cm^-1 (axes {:?}, zero-based).\n",
        report.spectrum.off_diagonal_fraction, report.spectrum.off_diagonal_frequency_cm, report.spectrum.off_diagonal_axes
    ));
    out.push_str(&format!(
        "# conditioning: worst sum|term|/|sum term| on the ionic Re eps over the grid = {:.4}\n",
        report.spectrum.worst_cancellation
    ));
    out.push_str(&format!(
        "# LST: eps(0)/eps_inf = [{:.6}, {:.6}, {:.6}] vs prod (w_LO/w_TO)^2 = \
         [{:.6}, {:.6}, {:.6}], residual {:.3e} (bound {:.0e})\n",
        report.lst_left[0],
        report.lst_left[1],
        report.lst_left[2],
        report.lst_right[0],
        report.lst_right[1],
        report.lst_right[2],
        report.lst_residual,
        LST_TOLERANCE
    ));
    out.push_str("# sticks: mode  freq/cm^-1  Tr S^m (a.u.)  Z^m_x Z^m_y Z^m_z\n");
    for mode in &report.modes {
        out.push_str(&format!(
            "# stick {} {:.4} {:.8e} {:.6e} {:.6e} {:.6e}\n",
            mode.mode,
            mode.frequency_cm,
            mode.intensity,
            mode.effective_charge[0],
            mode.effective_charge[1],
            mode.effective_charge[2]
        ));
    }
    out.push_str(
        "# grid: freq/cm^-1  Re eps_xx Re eps_yy Re eps_zz  Im eps_xx Im eps_yy Im eps_zz  \
         R_x R_y R_z\n",
    );
    for (point, frequency) in report.spectrum.frequencies_cm.iter().enumerate() {
        out.push_str(&format!(
            "{frequency:.4} {:.8e} {:.8e} {:.8e} {:.8e} {:.8e} {:.8e} {:.8} {:.8} {:.8}\n",
            report.spectrum.epsilon_real[0][point],
            report.spectrum.epsilon_real[1][point],
            report.spectrum.epsilon_real[2][point],
            report.spectrum.epsilon_imaginary[0][point],
            report.spectrum.epsilon_imaginary[1][point],
            report.spectrum.epsilon_imaginary[2][point],
            report.spectrum.reflectivity[0][point],
            report.spectrum.reflectivity[1][point],
            report.spectrum.reflectivity[2][point],
        ));
    }
    out
}

/// Options of [`crystal_ir_report`].
#[derive(Debug, Clone)]
pub struct CrystalIrOptions {
    /// BvK torus for the Γ spectrum and the Born charges.
    pub replication: [usize; 3],
    /// The scalar `ε∞` (an input; `--dielectric-tensor` computes one).
    pub epsilon_infinity: f64,
    /// Which Born charges.
    pub born_source: BornSource,
    /// The damping `γ` in cm⁻¹ — REQUIRED, never modelled.
    pub damping_cm: f64,
    /// The caller's declaration about the spectrum.
    pub declaration: SpectrumDeclaration,
    /// Grid points of the spectrum.
    pub points: usize,
    /// Upper frequency of the grid, cm⁻¹; `None` puts it at
    /// `1.5 × max mode frequency`, which shows the whole reststrahlen band.
    pub stop_cm: Option<f64>,
}

impl Default for CrystalIrOptions {
    fn default() -> Self {
        Self {
            replication: [1, 1, 1],
            epsilon_infinity: 1.0,
            born_source: BornSource::Model,
            // NO default that could be quoted: 4 cm^-1 is a placeholder the
            // surfaces require the caller to override, and every result
            // carries the value used.
            damping_cm: 4.0,
            declaration: SpectrumDeclaration::Transverse,
            points: 1000,
            stop_cm: None,
        }
    }
}

/// The LONGITUDINAL Γ frequencies along `direction`, cm⁻¹, ascending.
///
/// `D_LO(q̂) = Σ_m ω_m² e_m e_mᵀ + M^{−1/2} D^NA(q̂) M^{−1/2}`: the transverse
/// dynamical matrix rebuilt in its own spectral form (exact at Γ, where it is
/// real symmetric) plus the non-analytic term of
/// [`crate::phonon::dd_split::DipoleDipoleSplit::nonanalytic_gamma_matrix`].
/// The mass convention is that module's own
/// (`dynamical_matrix_with_gamma_nonanalytic`), so the two cannot drift.
///
/// This is the INDEPENDENT side of the LST gate: the Ewald-split kernel, its
/// Gonze–Lee on-site correction and its prefactor are a different assembly
/// from the direct mode sum of `ε(0)`, even though both consume the same
/// `Z*` and `ε∞`.
///
/// # Errors
/// A non-finite frequency or eigenvector; anything the dipole-dipole split or
/// the eigensolver refuses.
pub fn longitudinal_gamma_frequencies(
    molecule: &crate::Molecule,
    frequencies_cm: &[f64],
    eigenvectors: &[Vec<[f64; 2]>],
    born: &[[[f64; 3]; 3]],
    epsilon_infinity: f64,
    direction: [f64; 3],
) -> Result<Vec<f64>> {
    use faer::{Mat, c64};
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput("the longitudinal Gamma spectrum needs a cell".to_string())
    })?;
    let nat = molecule.len();
    let dof = 3 * nat;
    if frequencies_cm.len() != dof || eigenvectors.len() != dof {
        return Err(GxtbError::DimensionMismatch {
            context: "longitudinal Gamma spectrum".to_string(),
            expected: format!("{dof} branches"),
            actual: format!(
                "{} frequencies, {} eigenvectors",
                frequencies_cm.len(),
                eigenvectors.len()
            ),
        });
    }
    // D_TO in its spectral form. `omega^2` carries the SIGN of the frequency
    // (negative for an imaginary branch), which is what makes an unstable
    // spectrum produce an unstable LO one instead of silently squaring away
    // the instability.
    crate::phonon::thermo::validate_mode_basis(eigenvectors, dof)?;
    let mut dynamical = Mat::<c64>::zeros(dof, dof);
    for (mode, frequency) in frequencies_cm.iter().enumerate() {
        if !frequency.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "the Gamma spectrum has a non-finite frequency at mode {mode}"
            )));
        }
        let omega = frequency / HARTREE_TO_CM;
        let eigenvalue = omega * omega * frequency.signum();
        for row in 0..dof {
            for column in 0..dof {
                let [u, v] = eigenvectors[mode][row];
                let [x, y] = eigenvectors[mode][column];
                dynamical[(row, column)] += c64::new(u * x + v * y, v * x - u * y) * eigenvalue;
            }
        }
    }
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let charges = crate::phonon::dd_split::BornCharges::new(born.to_vec())?;
    let mut dielectric = [[0.0f64; 3]; 3];
    for axis in 0..3 {
        dielectric[axis][axis] = epsilon_infinity;
    }
    let damping = crate::phonon::dd_split::DipoleDipoleSplit::default_damping(cell);
    let split = crate::phonon::dd_split::DipoleDipoleSplit::new(
        cell, positions, charges, dielectric, damping, 1.0e-12,
    )?;
    let nonanalytic = split.nonanalytic_gamma_matrix(direction)?;
    let mut inverse_root = Vec::with_capacity(dof);
    for atom in molecule.atoms() {
        let mass = crate::hessian::atomic_mass(atom.atomic_number)?;
        for _ in 0..3 {
            inverse_root.push(1.0 / (mass * crate::anharmonic::vpt2::AMU_TO_ELECTRON_MASS).sqrt());
        }
    }
    for row in 0..dof {
        for column in 0..dof {
            dynamical[(row, column)].re +=
                nonanalytic[(row, column)] * inverse_root[row] * inverse_root[column];
        }
    }
    let eigen = crate::periodic::complex::generalized_hermitian_eigen(
        &dynamical,
        &Mat::<c64>::identity(dof, dof),
    )?;
    let mut out: Vec<f64> = eigen
        .values
        .iter()
        .map(|value| value.abs().sqrt() * HARTREE_TO_CM * value.signum())
        .collect();
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Ok(out)
}

/// The whole route: one analytic supercell Hessian, the Born charges, the
/// static tensor, `ε(ω)`, `R(ω)` and the two gates — the ONE entry point
/// behind the CLI, Python and ASE surfaces (design §11c).
///
/// # Errors
/// A molecule; a non-positive `ε∞`, damping or point count; a
/// [`SpectrumDeclaration::LoSplit`] declaration; a soft or imaginary optical
/// mode (the static route refuses it, because `S/ω²` would be an artefact of
/// the floor); an acoustic branch with a non-zero oscillator strength; an LST
/// residual above [`LST_TOLERANCE`]; anything the phonon, Born-charge or
/// eigen routes refuse.
pub fn crystal_ir_report(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    options: &CrystalIrOptions,
) -> Result<CrystalIrReport> {
    // Refused before any SCF: the declaration is a statement about the input,
    // not a result of the calculation.
    if options.declaration == SpectrumDeclaration::LoSplit {
        return Err(lo_split_refusal());
    }
    if !(options.damping_cm > 0.0) || !options.damping_cm.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the damping gamma must be positive and finite, got {}. It is an INPUT and is \
             never modelled",
            options.damping_cm
        )));
    }
    if options.points == 0 {
        return Err(GxtbError::InvalidInput(
            "a spectrum needs at least one grid point".to_string(),
        ));
    }
    let static_report: StaticDielectricReport =
        crate::phonon::dielectric::static_dielectric_report(
            calculator,
            molecule,
            scf_options,
            options.replication,
            options.epsilon_infinity,
            options.born_source,
        )?;
    let mut log = crate::features::ReportLog::new();
    for line in &static_report.messages {
        if static_report.warnings.contains(line) {
            log.warn(line.clone());
        } else {
            log.say(line.clone());
        }
    }
    let source = CrystalIrSource {
        born_source: static_report.born_source,
        epsilon_infinity: static_report.epsilon_infinity_input,
        replication: static_report.replication,
        declaration: options.declaration,
        volume: static_report.result.volume,
        damping_cm: options.damping_cm,
    };
    log.say(String::new());
    log.say("Crystal lattice IR: epsilon(omega) and normal-incidence reflectivity".to_string());
    log.say(format!("  source: {}", source.label()));

    // GATE (ii): the acoustic branches carry ZERO oscillator strength.
    // Asserted on their COMPUTED strength, not by having skipped them.
    let optical_scale = static_report
        .result
        .modes
        .iter()
        .map(|mode| {
            mode.effective_charge
                .iter()
                .fold(0.0f64, |m, c| m.max(c.abs()))
        })
        .fold(0.0f64, f64::max);
    let acoustic_scale = static_report
        .result
        .acoustic_strength
        .iter()
        .map(|mode| {
            mode.effective_charge
                .iter()
                .fold(0.0f64, |m, c| m.max(c.abs()))
        })
        .fold(0.0f64, f64::max);
    let acoustic_strength_fraction = check_acoustic_charge(acoustic_scale, optical_scale)?;
    log.say(format!(
        "  maximum acoustic and optical mode charge components = {acoustic_scale:.3e}, {optical_scale:.3e} e/sqrt(amu); fraction {acoustic_strength_fraction:.3e}"
    ));

    let modes: Vec<IrMode> = static_report
        .result
        .modes
        .iter()
        .map(|mode| IrMode {
            mode: mode.mode,
            frequency_cm: mode.frequency_cm,
            effective_charge: mode.effective_charge,
            intensity: mode.effective_charge.iter().map(|c| c * c).sum(),
            static_contribution: [
                mode.contribution[0][0],
                mode.contribution[1][1],
                mode.contribution[2][2],
            ],
        })
        .collect();
    if modes.is_empty() {
        return Err(GxtbError::InvalidInput(
            "no optical mode contributed: there is no lattice IR spectrum to report".to_string(),
        ));
    }
    let highest = modes
        .iter()
        .map(|mode| mode.frequency_cm)
        .fold(0.0f64, f64::max);
    let stop_cm = options.stop_cm.unwrap_or(1.5 * highest);
    let spectrum = crystal_ir_spectrum(
        &static_report.result,
        stop_cm,
        options.points,
        options.damping_cm,
    )?;

    // GATE (i): the Lyddane-Sachs-Teller identity.
    let transverse: Vec<f64> = modes.iter().map(|mode| mode.frequency_cm).collect();
    let mut lst_left = [0.0f64; 3];
    let mut lst_right = [0.0f64; 3];
    let mut lst_residual = 0.0f64;
    for axis in 0..3 {
        let mut direction = [0.0f64; 3];
        direction[axis] = 1.0;
        let longitudinal_all = longitudinal_gamma_frequencies(
            molecule,
            &static_report.gamma_frequencies_cm,
            &static_report.gamma_eigenvectors,
            &static_report.born_charges,
            static_report.epsilon_infinity_input,
            direction,
        )?;
        // The three lowest are the acoustic branches; the LST product runs
        // over the optical ones, and there are exactly as many as on the
        // transverse side.
        let longitudinal: Vec<f64> = longitudinal_all.iter().skip(3).cloned().collect();
        if longitudinal.len() != transverse.len() {
            return Err(GxtbError::InvalidInput(format!(
                "the LST gate has {} transverse optical branches and {} longitudinal ones \
                 along axis {axis}: the acoustic separation disagrees between the two sides",
                transverse.len(),
                longitudinal.len()
            )));
        }
        let mut sorted = transverse.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        lst_left[axis] = static_report.lst_ratio[axis];
        lst_right[axis] =
            crate::phonon::dielectric::lyddane_sachs_teller_ratio(&sorted, &longitudinal)?;
        let scale = lst_left[axis].abs().max(1.0e-30);
        let deviation = (lst_left[axis] - lst_right[axis]).abs() / scale;
        if deviation > lst_residual {
            lst_residual = deviation;
        }
    }
    log.say(format!(
        "  LST: eps(0)/eps_inf = [{:.6}, {:.6}, {:.6}] vs prod (w_LO/w_TO)^2 = \
         [{:.6}, {:.6}, {:.6}], residual {lst_residual:.3e} (bound {LST_TOLERANCE:.0e})",
        lst_left[0], lst_left[1], lst_left[2], lst_right[0], lst_right[1], lst_right[2]
    ));
    log.say(
        "  the two LST sides consume the same Z* and eps_inf but are assembled by INDEPENDENT \
         code (a direct mode sum against the Ewald-split dipole-dipole kernel), so this gate \
         falsifies the prefactor, mass-weighting and volume conventions - NOT Z* itself"
            .to_string(),
    );
    if !(lst_residual <= LST_TOLERANCE) {
        return Err(GxtbError::InvalidInput(format!(
            "the Lyddane-Sachs-Teller identity is violated by {lst_residual:.3e} relative \
             (bound {LST_TOLERANCE:.0e}): eps(0)/eps_inf = {lst_left:?} against \
             prod (w_LO/w_TO)^2 = {lst_right:?}. The two sides are built from the same Z* and \
             eps_inf by independent code, so a disagreement is a convention error in one of \
             them and the spectrum is refused rather than reported"
        )));
    }

    log.say(format!(
        "  {} IR-active mode(s); grid 0 to {stop_cm:.1} cm^-1 in {} points; worst \
         sum|term|/|sum term| on the ionic Re eps = {:.4}",
        modes.len(),
        options.points,
        spectrum.worst_cancellation
    ));
    for mode in &modes {
        log.say(format!(
            "    mode {:3}  {:10.4} cm^-1   Tr S^m = {:.6e} a.u.   Z^m = [{:+.4e}, {:+.4e}, \
             {:+.4e}]",
            mode.mode,
            mode.frequency_cm,
            mode.intensity,
            mode.effective_charge[0],
            mode.effective_charge[1],
            mode.effective_charge[2]
        ));
    }
    if !(spectrum.off_diagonal_fraction <= 1.0e-6) {
        log.warn(format!(
            "WARNING [crystal-ir] the off-diagonal dielectric component on axes {:?} (zero-based) reaches {:.3e} of the diagonal modulus at {:.6} cm^-1. The per-axis reflectivity uses a diagonal approximation at this frequency.",
            spectrum.off_diagonal_axes, spectrum.off_diagonal_fraction, spectrum.off_diagonal_frequency_cm
        ));
    }

    let (messages, warnings) = log.into_parts();
    Ok(CrystalIrReport {
        source,
        statics: static_report.result,
        modes,
        spectrum,
        lst_left,
        lst_right,
        lst_residual,
        acoustic_strength_fraction,
        converged: static_report.converged,
        messages,
        warnings,
    })
}

#[cfg(test)]
mod acoustic_tests {
    use super::*;

    #[test]
    fn acoustic_charge_is_tested_on_absolute_and_optical_scales() {
        assert_eq!(check_acoustic_charge(0.0, 0.0).unwrap(), 0.0);
        assert!(check_acoustic_charge(ACOUSTIC_CHARGE_FLOOR / 2.0, 0.0).is_ok());
        assert!(check_acoustic_charge(2.0 * ACOUSTIC_CHARGE_FLOOR, 0.0).is_err());
        assert!(check_acoustic_charge(1e-7, 1.0).is_ok());
        assert!(check_acoustic_charge(2e-6, 1.0).is_err());
    }
}
