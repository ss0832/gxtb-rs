// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The static dielectric tensor, mode oscillator strengths, and the
//! Lyddane–Sachs–Teller relation (design §18.2, route static dielectric response and crystal IR).
//!
//! ```text
//!   Z^m_α  = Σ_κγ Z*_{κ,αγ} e^m_{κγ} / √m_κ          (mode effective charge)
//!   S^m_αβ = Z^m_α Z^m_β                              (oscillator strength)
//!   ε⁰_αβ  = ε∞_αβ + (4π/V) Σ_m S^m_αβ / ω_m²
//! ```
//!
//! Every ingredient already exists: `Z*` from `dfpt::field` (or the model
//! `Z_model` of `phonon::nac`), `ε∞` from `dfpt::field::dielectric_response`,
//! and the Γ frequencies AND eigenvectors from `phonon::band` — the
//! polarization vectors being an output at all is what makes this route
//! possible, which is why design §18.3 puts it after that work rather than
//! beside it.
//!
//! ## Two traps, both of which produce a plausible wrong number
//!
//! **The sum runs over the OPTICAL modes.** The three acoustic branches are
//! rigid translations; their mode effective charge is the acoustic sum
//! `Σ_κ Z*_κ`, which is zero for a neutral cell — so `S/ω²` is `0/0`, and on
//! a real spectrum it is (tiny)/(tiny), i.e. numerical noise multiplied by a
//! huge factor. They are identified by PROJECTION
//! ([`crate::phonon::thermo::gamma_acoustic_modes`], the same routine the
//! thermodynamic sums use), never by a frequency cut.
//!
//! **The frequencies must be the TRANSVERSE ones** — the eigenvalues of
//! `D(Γ)` WITHOUT the non-analytic term. `ε⁰` is the ionic screening the
//! macroscopic field produces; feeding it the LO-split spectrum counts that
//! same field twice. This module cannot check which spectrum it was given, so
//! it says so here, in the entry point's rustdoc, and in the report.
//!
//! ## The LST relation: what is gated today, and what is not
//!
//! For a cubic diatomic, `ε⁰/ε∞ = (ω_LO/ω_TO)²`. design §18.2 (static dielectric response and crystal IR) calls this
//! the strongest available check BECAUSE its two sides can come from
//! independent objects — `Z*` and `ε∞` on one side, the LO–TO splitting that
//! [`crate::phonon::dd_split`] measures on the other.
//!
//! **That admission is now discharged.** It used to read: the
//! test module supplied the right-hand side from the closed form
//! `ω_LO² = ω_TO² + 4πZ*²/(Vμ ε∞)`, which is the SAME expression as the `ε⁰`
//! sum divided through by `ω_TO²`, so nothing falsified `dd_split`'s
//! splitting against `Z*`/`ε∞`.
//!
//! [`crate::phonon::crystal_ir`] closes it.
//! `crystal_ir::longitudinal_gamma_frequencies` builds the LO spectrum by
//! adding `dd_split`'s Ewald-split non-analytic term — a different assembly,
//! with its own reciprocal-space kernel, Gonze–Lee on-site correction,
//! prefactor and mass convention — to the Γ dynamical matrix, and
//! `crystal_ir_report` runs `ε⁰/ε∞ = Π (ω_LO/ω_TO)²` as a GATE on every call,
//! refusing rather than reporting when it fails. The two sides still consume
//! the same `Z*` and `ε∞`, so the gate falsifies the conventions and not `Z*`
//! itself, and it says so where it prints.
//! [`lyddane_sachs_teller_ratio`] is that gate's right-hand side and now has
//! a production caller.
//!
//! ## Units
//!
//! `Z*` in `e`, `ε∞` dimensionless, frequencies in cm⁻¹, masses in amu,
//! volume in bohr³. The sum is evaluated in atomic units throughout.

use crate::anharmonic::vpt2::{AMU_TO_ELECTRON_MASS, HARTREE_TO_CM};
use crate::error::{GxtbError, Result};

/// One infrared-active mode's contribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModeOscillatorStrength {
    /// Index into the Γ spectrum.
    pub mode: usize,
    /// Its frequency, cm⁻¹ (transverse; see the module docs).
    pub frequency_cm: f64,
    /// The mode effective charge `Z^m_α`, in `e·√(m_e/amu)`-free atomic
    /// units (the mass weighting is already inside the eigenvector).
    pub effective_charge: [f64; 3],
    /// `S^m_αβ = Z^m_α Z^m_β`, the oscillator strength.
    pub strength: [[f64; 3]; 3],
    /// This mode's own contribution to `ε⁰ − ε∞`.
    pub contribution: [[f64; 3]; 3],
}

/// The static dielectric tensor and what it is made of.
#[derive(Debug, Clone)]
pub struct StaticDielectric {
    /// The electronic (clamped-ion) tensor that went in.
    pub epsilon_infinity: [[f64; 3]; 3],
    /// `ε⁰ = ε∞ + ionic`.
    pub epsilon_static: [[f64; 3]; 3],
    /// The ionic (lattice) part alone.
    pub ionic: [[f64; 3]; 3],
    /// Every optical mode that contributed.
    pub modes: Vec<ModeOscillatorStrength>,
    /// The ACOUSTIC branches' own oscillator strengths, computed and carried
    /// rather than skipped. For a neutral cell with sum-rule-clean Born
    /// charges every entry must be zero; [`crate::phonon::crystal_ir`] asserts
    /// that instead of trusting this loop to have stepped over them.
    pub acoustic_strength: Vec<ModeOscillatorStrength>,
    /// The primitive cell volume the `4π/V` prefactor used, bohr³ — carried
    /// so a consumer can rebuild `ε(ω)` from `modes[].strength` without being
    /// handed the volume a second time and possibly a different one.
    pub volume: f64,
    /// The mode indices excluded as acoustic.
    pub acoustic_modes: Vec<usize>,
    /// How much of the rigid-translation subspace those three held (`3.0`
    /// when the acoustic sum rule is clean).
    pub acoustic_capture: f64,
    /// Threshold crossings, verbatim.
    pub warnings: Vec<String>,
}

impl StaticDielectric {
    /// `ε⁰/ε∞` along a Cartesian axis, the left-hand side of the
    /// Lyddane–Sachs–Teller relation for a uniaxial or cubic case.
    pub fn lst_ratio_along(&self, axis: usize) -> Result<f64> {
        if axis >= 3 {
            return Err(GxtbError::InvalidInput(format!(
                "axis must be 0, 1 or 2; got {axis}"
            )));
        }
        let denominator = self.epsilon_infinity[axis][axis];
        if !(denominator.abs() > 0.0) {
            return Err(GxtbError::InvalidInput(
                "epsilon_infinity is zero along this axis; the LST ratio is undefined".to_string(),
            ));
        }
        Ok(self.epsilon_static[axis][axis] / denominator)
    }
}

/// Modes whose frequency is below this (cm⁻¹) are refused rather than divided
/// by: `S/ω²` diverges, and a soft mode means the static dielectric constant
/// of this structure does not exist.
pub const SOFT_MODE_FLOOR_CM: f64 = 1.0;

/// `Z^m_α = Σ_κγ Z*_{κ,αγ} e^m_{κγ} / √m_κ`, and the worst imaginary part.
///
/// The eigenvector is MASS-WEIGHTED, so the `1/√m` here undoes that weighting
/// and turns the polarization vector into a displacement pattern — which is
/// what the Born charge multiplies. Leaving it out is the classic error and
/// shows up as an LST ratio wrong by the mass ratio.
///
/// The imaginary part is returned rather than dropped: at Γ the dynamical
/// matrix is real symmetric, so a complex mode effective charge means the
/// eigenvector does not belong to the real spectrum it was paired with. The
/// CALLER decides what to do about it, because the acoustic branches
/// (`crate::phonon::crystal_ir`, which asserts their strength is zero) and the
/// optical ones need the same arithmetic but not the same verdict.
pub(crate) fn mode_effective_charge(
    eigenvector: &[[f64; 2]],
    masses: &[f64],
    born: &[[[f64; 3]; 3]],
) -> ([f64; 3], f64) {
    let mut charge = [0.0f64; 3];
    let mut imaginary = 0.0f64;
    for alpha in 0..3 {
        let mut re = 0.0;
        let mut im = 0.0;
        for (atom, tensor) in born.iter().enumerate() {
            let inverse_root = 1.0 / (masses[atom] * AMU_TO_ELECTRON_MASS).sqrt();
            for gamma in 0..3 {
                let component = eigenvector[3 * atom + gamma];
                re += tensor[alpha][gamma] * component[0] * inverse_root;
                im += tensor[alpha][gamma] * component[1] * inverse_root;
            }
        }
        charge[alpha] = re;
        imaginary = imaginary.max(im.abs());
    }
    (charge, imaginary)
}

/// The static dielectric tensor from the Γ spectrum, the Born charges and
/// `ε∞`.
///
/// `frequencies_cm` and `eigenvectors` are the Γ point of
/// [`crate::phonon::band::phonon_grid_report`] — **the TRANSVERSE spectrum**,
/// i.e. without the non-analytic LO–TO term (see the module docs; using the
/// LO-split spectrum double counts the macroscopic field). `born[κ]` is
/// `Z*_{κ,αβ}` in `e`, `masses` in amu, `volume` the PRIMITIVE cell volume in
/// bohr³.
pub fn static_dielectric_tensor(
    frequencies_cm: &[f64],
    eigenvectors: &[Vec<[f64; 2]>],
    masses: &[f64],
    born: &[[[f64; 3]; 3]],
    epsilon_infinity: [[f64; 3]; 3],
    volume: f64,
) -> Result<StaticDielectric> {
    if frequencies_cm.len() != eigenvectors.len() {
        return Err(GxtbError::InvalidInput(format!(
            "{} frequencies and {} eigenvectors",
            frequencies_cm.len(),
            eigenvectors.len()
        )));
    }
    if born.len() != masses.len() {
        return Err(GxtbError::InvalidInput(format!(
            "{} Born tensors for {} atoms",
            born.len(),
            masses.len()
        )));
    }
    if !(volume > 0.0) || !volume.is_finite() {
        return Err(GxtbError::InvalidInput(
            "the primitive cell volume must be positive and finite".to_string(),
        ));
    }
    if frequencies_cm.len() != 3 * masses.len() {
        return Err(GxtbError::InvalidInput(format!(
            "a Gamma spectrum of {} atoms has 3N = {} branches, got {}",
            masses.len(),
            3 * masses.len(),
            frequencies_cm.len()
        )));
    }

    if frequencies_cm.iter().any(|v| !v.is_finite())
        || born.iter().flatten().flatten().any(|v| !v.is_finite())
        || epsilon_infinity.iter().flatten().any(|v| !v.is_finite())
        || eigenvectors
            .iter()
            .flatten()
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err(GxtbError::InvalidInput("the Gamma frequencies, eigenvectors, Born charges and electronic dielectric tensor must be finite".into()));
    }
    let mut warnings = Vec::new();
    let (acoustic_modes, acoustic_capture) =
        crate::phonon::thermo::gamma_acoustic_modes(eigenvectors, masses)?;
    if acoustic_capture < 0.99 * 3.0 {
        warnings.push(format!(
            "WARNING [dielectric] the three modes identified as acoustic hold only \
             {acoustic_capture:.6} of the 3.0 units of rigid translation: the acoustic \
             branches are MIXED into the optical ones, so the ionic sum below both omits \
             part of an optical mode and keeps part of a translation"
        ));
    }
    // The acoustic sum rule ON THE BORN CHARGES is the other half: a non-zero
    // `Σ_κ Z*_κ` gives the rigid translation a real dipole, and the ionic sum
    // then diverges as `ω → 0` no matter how cleanly the modes are separated.
    let mut born_sum = 0.0f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            let total: f64 = born.iter().map(|z| z[alpha][beta]).sum();
            born_sum = born_sum.max(total.abs());
        }
    }
    if born_sum > 1.0e-3 {
        warnings.push(format!(
            "WARNING [dielectric] the Born charges violate the acoustic sum rule by \
             {born_sum:.3e} e. A rigid translation then carries a dipole, so the ionic \
             contribution is contaminated by the very mode that should not contribute. \
             Project the charges before using them"
        ));
    }

    let mut modes = Vec::new();
    let mut acoustic_strength = Vec::new();
    let mut ionic = [[0.0f64; 3]; 3];
    let prefactor = 4.0 * std::f64::consts::PI / volume;
    for (mode, frequency) in frequencies_cm.iter().enumerate() {
        if acoustic_modes.contains(&mode) {
            // Their strength is COMPUTED and carried, not skipped: a rigid
            // translation must have `Z^m = Σ_κ Z*_κ = 0` for a neutral cell,
            // and `crate::phonon::crystal_ir` asserts exactly that rather than
            // relying on this loop having stepped over it. Their
            // `contribution` stays zero because they enter no sum.
            let (charge, _) = mode_effective_charge(&eigenvectors[mode], masses, born);
            let mut strength = [[0.0f64; 3]; 3];
            for (alpha, row) in strength.iter_mut().enumerate() {
                for (beta, entry) in row.iter_mut().enumerate() {
                    *entry = charge[alpha] * charge[beta];
                }
            }
            acoustic_strength.push(ModeOscillatorStrength {
                mode,
                frequency_cm: *frequency,
                effective_charge: charge,
                strength,
                contribution: [[0.0; 3]; 3],
            });
            continue;
        }
        if *frequency <= SOFT_MODE_FLOOR_CM {
            return Err(GxtbError::InvalidInput(format!(
                "optical mode {mode} is at {frequency:.3} cm⁻¹, at or below the soft-mode \
                 floor of {SOFT_MODE_FLOOR_CM} cm⁻¹. The ionic term goes as S/omega^2, so \
                 this structure has no static dielectric constant — it is unstable or \
                 unrelaxed, and a finite number here would be an artefact of the floor"
            )));
        }
        let omega = frequency / HARTREE_TO_CM;
        // Z^m_alpha = sum over atoms and axes of Z*_{k,alpha,gamma}
        //             * e^m_{k,gamma} / sqrt(m_k).
        //
        // The eigenvector is MASS-WEIGHTED, so the 1/sqrt(m) here undoes that
        // weighting and turns the polarization vector into a displacement
        // pattern — which is what the Born charge multiplies. Leaving it out
        // is the classic error and shows up as an LST ratio that is wrong by
        // the mass ratio.
        //
        // The imaginary part is carried through and must vanish: at Γ the
        // dynamical matrix is real symmetric, so a complex mode effective
        // charge means the eigenvector is not the one that belongs to this
        // real spectrum.
        let (charge, imaginary) = mode_effective_charge(&eigenvectors[mode], masses, born);
        let scale = charge.iter().fold(0.0f64, |worst, c| worst.max(c.abs()));
        // A REFUSAL, not a warning (an audit): at Γ the dynamical
        // matrix is real symmetric, but `modes()` fixes no phase, so a solver
        // may legitimately return `e = i·x`. Keeping only the real part would
        // then give `S = 0` and the mode would drop out of the ionic sum with
        // nothing but a warning line to say so — a plausible, wrong `ε⁰`.
        if imaginary > 1.0e-8 * scale.max(1.0e-8) {
            return Err(GxtbError::InvalidInput(format!(
                "mode {mode} has a mode effective charge with an imaginary part of \
                 {imaginary:.3e} against a real scale of {scale:.3e}. At Gamma the dynamical \
                 matrix is real, so this eigenvector either does not belong to the real \
                 spectrum it was paired with, or carries an arbitrary complex phase that this \
                 route does not remove; either way the oscillator strength would be silently \
                 wrong, so the tensor is refused rather than reported"
            )));
        }
        let mut strength = [[0.0f64; 3]; 3];
        let mut contribution = [[0.0f64; 3]; 3];
        for alpha in 0..3 {
            for beta in 0..3 {
                strength[alpha][beta] = charge[alpha] * charge[beta];
                let value = prefactor * strength[alpha][beta] / (omega * omega);
                contribution[alpha][beta] = value;
                ionic[alpha][beta] += value;
            }
        }
        modes.push(ModeOscillatorStrength {
            mode,
            frequency_cm: *frequency,
            effective_charge: charge,
            strength,
            contribution,
        });
    }

    let mut epsilon_static = epsilon_infinity;
    for alpha in 0..3 {
        for beta in 0..3 {
            epsilon_static[alpha][beta] += ionic[alpha][beta];
        }
    }
    Ok(StaticDielectric {
        epsilon_infinity,
        epsilon_static,
        ionic,
        modes,
        acoustic_strength,
        volume,
        acoustic_modes,
        acoustic_capture,
        warnings,
    })
}

/// The Lyddane–Sachs–Teller ratio `Π_m (ω_LO,m/ω_TO,m)²` along an axis, from
/// the LO and TO spectra.
///
/// The GATE, not an output: its value must equal `ε⁰/ε∞` along the same axis,
/// and the two sides are built from independent objects — this one from the
/// LO–TO splitting, the other from `Z*` and `ε∞`. `transverse` and
/// `longitudinal` are the OPTICAL frequencies only, in matching order.
pub fn lyddane_sachs_teller_ratio(transverse: &[f64], longitudinal: &[f64]) -> Result<f64> {
    if transverse.len() != longitudinal.len() {
        return Err(GxtbError::InvalidInput(format!(
            "{} transverse and {} longitudinal frequencies",
            transverse.len(),
            longitudinal.len()
        )));
    }
    if transverse.is_empty() {
        return Err(GxtbError::InvalidInput(
            "the LST relation needs at least one optical mode".to_string(),
        ));
    }
    let mut log_ratio: f64 = 0.;
    let mut correction: f64 = 0.;
    for (to, lo) in transverse.iter().zip(longitudinal.iter()) {
        if !lo.is_finite() || *lo <= 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "a longitudinal optical frequency must be positive and finite, got {lo} cm^-1"
            )));
        }
        if !to.is_finite() || *to <= SOFT_MODE_FLOOR_CM {
            return Err(GxtbError::InvalidInput(format!(
                "a transverse frequency of {to:.3} cm⁻¹ is at or below the soft-mode floor"
            )));
        }
        let relative = (lo - to) / to;
        let term = if relative.abs() < 0.5 {
            relative.ln_1p()
        } else if (lo / to).is_normal() {
            (lo / to).ln()
        } else {
            lo.ln() - to.ln()
        };
        let next = log_ratio + term;
        correction += if log_ratio.abs() >= term.abs() {
            (log_ratio - next) + term
        } else {
            (term - next) + log_ratio
        };
        log_ratio = next;
    }
    let ratio = (2. * (log_ratio + correction)).exp();
    if !(ratio.is_finite() && ratio > 0.) {
        return Err(GxtbError::InvalidInput(
            "LST ratio is outside the representable positive range".into(),
        ));
    }
    Ok(ratio)
}

/// Which Born charges the report contracts with (design §18.2 (static dielectric response and crystal IR)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BornSource {
    /// `Z_model` from [`crate::phonon::nac::model_born_charges`] — the default,
    /// and what `--nac` consumes.
    Model,
    /// The first-principles `d/dk` route of [`crate::dfpt::field`], one
    /// response solve per primitive degree of freedom.
    Dfpt,
}

impl BornSource {
    /// `"model"` / `"dfpt"`, case-insensitively.
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "model" => Ok(Self::Model),
            "dfpt" => Ok(Self::Dfpt),
            other => Err(GxtbError::InvalidInput(format!(
                "Born-charge source must be 'model' or 'dfpt', got {other:?}"
            ))),
        }
    }

    /// The name the surfaces print.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Dfpt => "dfpt",
        }
    }
}

/// The `--static-dielectric` report: the tensor plus everything a surface
/// prints, in one place.
///
/// Introduced because the CLI and the Python binding each carried their own
/// copy of this driver and had already diverged — one supported `dfpt` Born
/// charges and the other did not, and BOTH discarded the phonon grid's
/// warnings (a review, H5). design §11c forbids exactly that shape: the
/// library owns the decision logic, the surfaces are thin.
#[derive(Debug, Clone)]
pub struct StaticDielectricReport {
    /// The tensor and its parts.
    pub result: StaticDielectric,
    /// Which Born charges went in.
    pub born_source: BornSource,
    /// The Born tensors actually contracted, `e`.
    pub born_charges: Vec<[[f64; 3]; 3]>,
    /// The scalar `ε∞` the caller supplied.
    pub epsilon_infinity_input: f64,
    /// The BvK torus the Γ spectrum and the charges were computed on.
    pub replication: [usize; 3],
    /// `ε⁰/ε∞` along the three Cartesian axes.
    pub lst_ratio: [f64; 3],
    /// The Γ frequencies the tensor was built from, cm⁻¹ — carried so a
    /// consumer (`crate::phonon::crystal_ir`) can form the LO spectrum
    /// without paying for a SECOND supercell Hessian.
    pub gamma_frequencies_cm: Vec<f64>,
    /// The matching Γ eigenvectors, mass-weighted, `[mode][3κ+γ] = [re, im]`.
    pub gamma_eigenvectors: Vec<Vec<[f64; 2]>>,
    /// Every response solve behind the inputs converged (design §2.2): the
    /// supercell Hessian's CPHF and, for the `dfpt` source, the field solves.
    pub converged: bool,
    /// Every line a surface prints, in order — the phonon grid's own
    /// narration first, then the Born-charge route's, then this report's.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold, from every stage.
    pub warnings: Vec<String>,
}

/// One analytic supercell Hessian, the Born charges of the chosen source, and
/// the static dielectric tensor from them.
///
/// The Γ point is ASSERTED, not assumed: the grid's first entry must be a
/// reciprocal-lattice point, or the three "acoustic" modes the projection
/// removes would be three ordinary vibrations of some other q.
pub fn static_dielectric_report(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    replication: [usize; 3],
    epsilon_infinity: f64,
    born_source: BornSource,
) -> Result<StaticDielectricReport> {
    if !(epsilon_infinity > 0.0) || !epsilon_infinity.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "the high-frequency dielectric constant must be positive and finite, got \
             {epsilon_infinity}"
        )));
    }
    let volume = molecule
        .cell()
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "the static dielectric tensor needs a periodic cell".to_string(),
            )
        })?
        .volume();

    let (grid, _fc) =
        crate::phonon::band::phonon_grid_report(calculator, molecule, scf_options, replication)?;
    let mut log = crate::features::ReportLog::new();
    for line in &grid.messages {
        if grid.warnings.contains(line) {
            log.warn(line.clone());
        } else {
            log.say(line.clone());
        }
    }
    let gamma = grid
        .q_points
        .first()
        .ok_or_else(|| GxtbError::InvalidInput("the phonon grid is empty".to_string()))?;
    if !gamma.iter().all(|c| (c - c.round()).abs() < 1.0e-9) {
        return Err(GxtbError::InvalidInput(format!(
            "the first grid point is q = {gamma:?}, not a reciprocal-lattice point; the static \
             dielectric tensor needs the Gamma spectrum"
        )));
    }

    let masses = molecule
        .atoms()
        .iter()
        .map(|atom| crate::hessian::atomic_mass(atom.atomic_number))
        .collect::<Result<Vec<f64>>>()?;

    let mut converged = grid.converged;
    let born_charges: Vec<[[f64; 3]; 3]> = match born_source {
        BornSource::Model => {
            let model = crate::phonon::nac::model_born_charges(
                calculator,
                molecule,
                replication,
                scf_options,
            )?;
            log.say(format!(
                "born charges: Z_model (ASR projection removed {:.3e} e, charge-conservation \
                 residual {:.3e} e/bohr)",
                model.born.asr_removed(),
                model.charge_conservation_residual
            ));
            model.born.tensors().to_vec()
        }
        BornSource::Dfpt => {
            let solver = crate::response::ResponseSolverConfig::default();
            let report = crate::dfpt::report::born_charges_dfpt_report(
                calculator,
                molecule,
                scf_options,
                replication,
                &solver,
            )?;
            for line in &report.messages {
                if report.warnings.contains(line) {
                    log.warn(line.clone());
                } else {
                    log.say(line.clone());
                }
            }
            converged &= report.charges.converged;
            report.charges.tensors.clone()
        }
    };

    let mut epsilon = [[0.0f64; 3]; 3];
    for axis in 0..3 {
        epsilon[axis][axis] = epsilon_infinity;
    }
    let gamma_frequencies_cm = grid.frequencies_cm[0].clone();
    let gamma_eigenvectors = grid.eigenvectors[0].clone();
    let result = static_dielectric_tensor(
        &gamma_frequencies_cm,
        &gamma_eigenvectors,
        &masses,
        &born_charges,
        epsilon,
        volume,
    )?;
    for line in &result.warnings {
        log.warn(line.clone());
    }
    let mut lst_ratio = [0.0f64; 3];
    for (axis, slot) in lst_ratio.iter_mut().enumerate() {
        *slot = result.lst_ratio_along(axis)?;
    }

    log.say(String::new());
    log.say(format!(
        "Static dielectric tensor (eps_inf = {epsilon_infinity} INPUT, {} Born charges, {} \
         optical mode(s), {}x{}x{} torus)",
        born_source.as_str(),
        result.modes.len(),
        replication[0],
        replication[1],
        replication[2]
    ));
    for axis in 0..3 {
        log.say(format!(
            "  eps_0 row {axis}: {:12.6} {:12.6} {:12.6}   (ionic {:12.6})",
            result.epsilon_static[axis][0],
            result.epsilon_static[axis][1],
            result.epsilon_static[axis][2],
            result.ionic[axis][axis]
        ));
    }
    for mode in &result.modes {
        log.say(format!(
            "  mode {:2} at {:9.3} cm^-1: Z^m = ({:8.4}, {:8.4}, {:8.4})",
            mode.mode,
            mode.frequency_cm,
            mode.effective_charge[0],
            mode.effective_charge[1],
            mode.effective_charge[2]
        ));
    }
    log.say(format!(
        "  acoustic modes {:?} holding {:.6} of 3.0 rigid translation; eps_0/eps_inf along \
         x,y,z = {:.6}, {:.6}, {:.6}",
        result.acoustic_modes, result.acoustic_capture, lst_ratio[0], lst_ratio[1], lst_ratio[2]
    ));
    if !converged {
        log.warn(
            "WARNING [cpscf] a response solve behind the static dielectric tensor did not \
             converge; the numbers above are of an unconverged response"
                .to_string(),
        );
    }

    let (messages, warnings) = log.into_parts();
    Ok(StaticDielectricReport {
        result,
        born_source,
        born_charges,
        epsilon_infinity_input: epsilon_infinity,
        replication,
        lst_ratio,
        gamma_frequencies_cm,
        gamma_eigenvectors,
        converged,
        messages,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cubic diatomic, built so every quantity has a closed form: two atoms
    /// with opposite isotropic Born charges, one triply degenerate TO mode.
    struct Diatomic {
        masses: [f64; 2],
        z: f64,
        volume: f64,
        epsilon_infinity: f64,
        omega_to_cm: f64,
    }

    impl Diatomic {
        fn new() -> Self {
            Self {
                masses: [22.990, 35.45], // Na, Cl
                z: 1.1,
                volume: 300.0,
                epsilon_infinity: 2.4,
                omega_to_cm: 180.0,
            }
        }

        fn born(&self) -> Vec<[[f64; 3]; 3]> {
            let mut plus = [[0.0f64; 3]; 3];
            let mut minus = [[0.0f64; 3]; 3];
            for axis in 0..3 {
                plus[axis][axis] = self.z;
                minus[axis][axis] = -self.z;
            }
            vec![plus, minus]
        }

        fn epsilon_infinity_tensor(&self) -> [[f64; 3]; 3] {
            let mut tensor = [[0.0f64; 3]; 3];
            for axis in 0..3 {
                tensor[axis][axis] = self.epsilon_infinity;
            }
            tensor
        }

        /// The reduced mass in ELECTRON masses.
        fn reduced_mass_au(&self) -> f64 {
            let (a, b) = (
                self.masses[0] * AMU_TO_ELECTRON_MASS,
                self.masses[1] * AMU_TO_ELECTRON_MASS,
            );
            a * b / (a + b)
        }

        /// Three acoustic modes (rigid translation) and three optical ones
        /// (relative motion), mass-weighted and normalized — the exact Γ
        /// eigenvectors of a two-atom cell by symmetry.
        fn spectrum(&self) -> (Vec<f64>, Vec<Vec<[f64; 2]>>) {
            let total: f64 = self.masses.iter().sum();
            let mut frequencies = Vec::new();
            let mut vectors = Vec::new();
            for axis in 0..3 {
                let mut acoustic = vec![[0.0f64; 2]; 6];
                for atom in 0..2 {
                    acoustic[3 * atom + axis] = [(self.masses[atom] / total).sqrt(), 0.0];
                }
                frequencies.push(0.0);
                vectors.push(acoustic);
            }
            for axis in 0..3 {
                let mut optical = vec![[0.0f64; 2]; 6];
                optical[axis] = [(self.masses[1] / total).sqrt(), 0.0];
                optical[3 + axis] = [-(self.masses[0] / total).sqrt(), 0.0];
                frequencies.push(self.omega_to_cm);
                vectors.push(optical);
            }
            (frequencies, vectors)
        }
    }

    /// The ionic contribution must equal the closed form
    /// `4π Z*²/(V μ ω_TO²)`, which is what the whole route reduces to for a
    /// cubic diatomic. This pins the prefactor, the mass weighting (the
    /// `1/√m` that turns a polarization vector into a displacement) and the
    /// volume convention in one number.
    #[test]
    fn the_cubic_diatomic_matches_its_closed_form() {
        let system = Diatomic::new();
        let (frequencies, vectors) = system.spectrum();
        let result = static_dielectric_tensor(
            &frequencies,
            &vectors,
            &system.masses,
            &system.born(),
            system.epsilon_infinity_tensor(),
            system.volume,
        )
        .expect("static dielectric");

        assert_eq!(result.acoustic_modes, vec![0, 1, 2]);
        assert!(
            (result.acoustic_capture - 3.0).abs() < 1.0e-12,
            "the acoustic subspace was not cleanly identified: {}",
            result.acoustic_capture
        );
        assert_eq!(result.modes.len(), 3, "three optical branches must remain");

        let omega = system.omega_to_cm / HARTREE_TO_CM;
        let expected = 4.0 * std::f64::consts::PI * system.z * system.z
            / (system.volume * system.reduced_mass_au() * omega * omega);
        for axis in 0..3 {
            assert!(
                (result.ionic[axis][axis] - expected).abs() < 1.0e-10 * expected,
                "axis {axis}: ionic {} vs the closed form {expected}",
                result.ionic[axis][axis]
            );
            assert!(
                (result.epsilon_static[axis][axis] - (system.epsilon_infinity + expected)).abs()
                    < 1.0e-10 * expected
            );
        }
        // Isotropy: the off-diagonals vanish exactly.
        for alpha in 0..3 {
            for beta in 0..3 {
                if alpha != beta {
                    assert!(
                        result.ionic[alpha][beta].abs() < 1.0e-18,
                        "({alpha},{beta}) = {}",
                        result.ionic[alpha][beta]
                    );
                }
            }
        }
        // Non-vacuity: the ionic term has to be a real contribution, not dust.
        assert!(
            expected > 0.1 * system.epsilon_infinity,
            "the fixture's ionic term ({expected:.4}) is negligible against eps_inf, so the \
             gate would pass on eps_inf alone"
        );
        assert!(result.warnings.is_empty(), "{:?}", result.warnings);
    }

    /// **The Lyddane–Sachs–Teller relation, closed as an algebraic identity of
    /// this module's own model.**
    ///
    /// What this DOES check: that `ionic = 4πZ*²/(Vμω_TO²)`, i.e. the
    /// prefactor, the mass weighting and the volume convention. It is the same
    /// statement [`the_cubic_diatomic_matches_its_closed_form`] makes, written
    /// in ratio form.
    ///
    /// What it does NOT check, and must not be read as checking: the two sides
    /// are NOT independent. Dividing `ω_LO² = ω_TO² + 4πZ*²/(Vμ ε∞)` by
    /// `ω_TO²` gives `1 + 4πZ*²/(Vμ ε∞ ω_TO²) = 1 + (ε⁰−ε∞)/ε∞ = ε⁰/ε∞`
    /// term by term, so the equality below is a rearrangement of one
    /// expression, not two routes meeting. A `ω_LO` computed here from the
    /// same closed form cannot falsify anything the closed-form test above
    /// would not already have caught.
    ///
    /// **The gate design §18.2 (static dielectric response and crystal IR) actually asks for is not this one**: it
    /// wants `ω_LO` from the LO–TO splitting that
    /// [`crate::phonon::dd_split`] produces on a real spectrum — an object
    /// built from the non-analytic term rather than from `Z*`/`ε∞` — which is
    /// what would make the two sides independent. That gate is NOT
    /// implemented; [`lyddane_sachs_teller_ratio`] has no production caller,
    /// and until one exists this test should be described as the consistency
    /// check it is.
    #[test]
    fn the_lyddane_sachs_teller_relation_holds() {
        let system = Diatomic::new();
        let (frequencies, vectors) = system.spectrum();
        let result = static_dielectric_tensor(
            &frequencies,
            &vectors,
            &system.masses,
            &system.born(),
            system.epsilon_infinity_tensor(),
            system.volume,
        )
        .expect("static dielectric");

        let omega_to = system.omega_to_cm / HARTREE_TO_CM;
        let splitting = 4.0 * std::f64::consts::PI * system.z * system.z
            / (system.volume * system.reduced_mass_au() * system.epsilon_infinity);
        let omega_lo = (omega_to * omega_to + splitting).sqrt();
        let omega_lo_cm = omega_lo * HARTREE_TO_CM;
        assert!(
            omega_lo_cm > 1.05 * system.omega_to_cm,
            "the fixture has no LO-TO splitting ({omega_lo_cm:.2} vs {:.2} cm⁻¹), so the \
             relation would be 1 = 1",
            system.omega_to_cm
        );

        let from_splitting =
            lyddane_sachs_teller_ratio(&[system.omega_to_cm], &[omega_lo_cm]).expect("LST");
        let from_dielectric = result.lst_ratio_along(0).expect("ratio");
        assert!(
            (from_splitting - from_dielectric).abs() < 1.0e-10 * from_dielectric,
            "LST broken: (omega_LO/omega_TO)^2 = {from_splitting} vs eps0/eps_inf = \
             {from_dielectric}"
        );
    }

    /// A soft mode is REFUSED. `S/ω²` diverges, and a finite number would be
    /// an artefact of wherever the floor happened to sit.
    #[test]
    fn a_soft_optical_mode_is_refused() {
        let system = Diatomic::new();
        let (mut frequencies, vectors) = system.spectrum();
        frequencies[3] = 0.4; // below the floor
        let error = static_dielectric_tensor(
            &frequencies,
            &vectors,
            &system.masses,
            &system.born(),
            system.epsilon_infinity_tensor(),
            system.volume,
        )
        .expect_err("a soft mode has no static dielectric constant");
        assert!(error.to_string().contains("soft-mode floor"), "{error}");
    }

    /// Born charges that break their own sum rule are reported, because the
    /// rigid translation then carries a dipole and contaminates the sum.
    #[test]
    fn born_charges_that_break_the_acoustic_sum_rule_are_reported() {
        let system = Diatomic::new();
        let (frequencies, vectors) = system.spectrum();
        let mut born = system.born();
        born[1][0][0] = -system.z + 0.05; // Sum_k Z*_k = 0.05 e
        let result = static_dielectric_tensor(
            &frequencies,
            &vectors,
            &system.masses,
            &born,
            system.epsilon_infinity_tensor(),
            system.volume,
        )
        .expect("still computable");
        assert!(
            result
                .warnings
                .iter()
                .any(|line| line.contains("acoustic sum rule")),
            "{:?}",
            result.warnings
        );
    }

    /// Shape validation, so a transposed or truncated input is a typed error
    /// rather than a wrong tensor.
    #[test]
    fn mismatched_inputs_are_refused() {
        let system = Diatomic::new();
        let (frequencies, vectors) = system.spectrum();
        let born = system.born();
        let epsilon = system.epsilon_infinity_tensor();
        assert!(
            static_dielectric_tensor(
                &frequencies[..5],
                &vectors,
                &system.masses,
                &born,
                epsilon,
                system.volume
            )
            .is_err()
        );
        assert!(
            static_dielectric_tensor(
                &frequencies,
                &vectors,
                &system.masses,
                &born[..1],
                epsilon,
                system.volume
            )
            .is_err()
        );
        for bad_volume in [0.0, -1.0, f64::NAN] {
            assert!(
                static_dielectric_tensor(
                    &frequencies,
                    &vectors,
                    &system.masses,
                    &born,
                    epsilon,
                    bad_volume
                )
                .is_err(),
                "volume {bad_volume}"
            );
        }
    }
}
