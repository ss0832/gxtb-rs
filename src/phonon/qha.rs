// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Quasi-harmonic thermal expansion: minimizing `F(V, T)` over volume
//! (design §18.2, route quasi-harmonic expansion and thermal transport).
//!
//! ```text
//!   F(V, T) = E_static(V) + F_vib(V, T)
//!   V(T)    = argmin_V F(V, T)          at P = 0
//! ```
//!
//! The harmonic approximation gives no thermal expansion at all — every
//! frequency is volume-independent, so `F_vib` does not move the minimum. The
//! QUASI-harmonic one keeps the harmonic form at each volume and lets the
//! frequencies depend on `V`; that dependence is the whole effect, which is
//! why this module recomputes the phonon spectrum at every sampled volume
//! rather than scaling one spectrum by a Grüneisen parameter.
//!
//! # What is stated rather than assumed
//!
//! * **The volume grid and the fit.** `V(T)` and `B_T(T)` are the minimum and
//!   the curvature of an equation of state FITTED to `F(V, T)` at the sampled
//!   volumes ([`crate::elastic::eos::fit_birch_murnaghan`] /
//!   [`crate::elastic::eos::fit_vinet`]), so the fit
//!   form, the grid and the per-temperature fit residual are all on the
//!   result and printed. A quantity read off a fit is only as good as the fit
//!   said it was.
//! * **No extrapolation.** If the fitted minimum of `F(V, T)` falls outside
//!   the sampled volume range, that temperature is REFUSED and recorded in
//!   [`QhaReport::refused_temperatures`] — never reported from outside the
//!   data. This is the failure mode that makes published QHA expansion curves
//!   diverge at high `T`. A grid that does not BRACKET a minimum at all is
//!   the same kind of refusal with the same fix ("widen the scan"), so it is
//!   recorded per temperature rather than thrown as an error that would
//!   discard the volumes the caller already paid a Hessian each for.
//! * **An imaginary mode refuses its VOLUME, it does not lose its mode.**
//!   [`crate::phonon::thermo::ImaginaryModePolicy::Refuse`] is what this
//!   module passes, so a volume whose spectrum has an imaginary branch
//!   produces no thermodynamics at all; the volume is dropped from the fit
//!   and named, with its frequencies, in [`QhaReport::refused_volumes`].
//!   Unconverged and failed children are also excluded. Their diagnostics
//!   remain available by volume in [`QhaReport::volume_diagnostics`].
//!   Excluding the mode and keeping the volume — the other available
//!   policy — would quietly replace the crystal with a different one at that
//!   point of the grid.
//!
//! # Why `α_V` is an IDENTITY here and not a difference
//!
//! `α_V = (1/V)(∂V/∂T)_P` looks like it needs a temperature difference of the
//! `V(T)` curve. It does not. At the minimum `∂F/∂V = 0` for every `T`, so
//! differentiating that condition gives
//!
//! ```text
//!   (∂²F/∂V²)(dV/dT) + ∂²F/∂V∂T = 0,     ∂F/∂T = −S
//!   ⇒ dV/dT = V (∂S/∂V)_T / B_T,   α_V = (∂S/∂V)_T / B_T
//! ```
//!
//! Both ingredients are V-derivatives at FIXED `T`: `B_T` from the analytic
//! second derivative of the fitted equation of state, and `(∂S/∂V)_T` from
//! the derivative of an entropy fit. The Birch-Murnaghan route uses the
//! same cubic Eulerian-strain basis for free energy, entropy and heat
//! capacity, so temperature differentiation commutes with the volume fit.
//! The Vinet route uses a quadratic entropy fit and linear interpolation
//! of heat capacity between adjacent samples. The free-energy and entropy
//! fit residuals are reported.
//!
//! # `C_p − C_v` is the point of the exercise, so it is printed separately
//!
//! ```text
//!   C_p − C_v = T V α_V² B_T
//! ```
//!
//! is identically zero in the harmonic approximation (no expansion, no
//! difference) and is the first thing the quasi-harmonic treatment buys. The
//! report carries `heat_capacity_v`, `heat_capacity_p` AND their difference,
//! so a reader can see how much of `C_p` is the anharmonic correction rather
//! than having to subtract two printed numbers.

use crate::elastic::eos::{EosForm, StrainPolynomial, fit_birch_murnaghan, fit_vinet};
use crate::error::{GxtbError, Result};
use crate::phonon::band::{PhononGridReport, phonon_grid_report};
use crate::phonon::thermo::{ImaginaryModePolicy, ThermoOptions, phonon_thermodynamics_from_grid};

/// The fewest volumes a four-parameter equation of state can be fitted to and
/// still leave a residual. The same bar [`crate::elastic::eos`] sets.
pub const MINIMUM_VOLUMES: usize = 5;

/// Options of [`quasi_harmonic_report`].
#[derive(Debug, Clone)]
pub struct QhaOptions {
    /// Linear scale factors of the cell (the volume grid is their cubes).
    /// At least [`MINIMUM_VOLUMES`] of them, all positive.
    pub scales: Vec<f64>,
    /// Temperatures to report, K. Finite and non-negative.
    pub temperatures: Vec<f64>,
    /// BvK replication the phonon spectrum is computed on at every volume.
    pub replication: [usize; 3],
    /// Which equation of state is fitted to `F(V, T)`.
    pub form: EosForm,
}

impl Default for QhaOptions {
    fn default() -> Self {
        Self {
            scales: vec![0.97, 0.985, 1.0, 1.015, 1.03],
            temperatures: (0..=6).map(|i| 100.0 * i as f64).collect(),
            replication: [1, 1, 1],
            form: EosForm::Vinet,
        }
    }
}

/// One sampled volume that produced a usable spectrum.
#[derive(Debug, Clone)]
pub struct QhaVolumePoint {
    /// Linear scale factor applied to the cell vectors.
    pub scale: f64,
    /// Cell volume, bohr³.
    pub volume: f64,
    /// `E_static(V)`, Eh.
    pub static_energy: f64,
    /// Zero-point energy, Eh.
    pub zero_point_energy: f64,
    /// `F_vib(V, T)` per requested temperature, Eh.
    pub vibrational_free_energy: Vec<f64>,
    /// `S(V, T)` per requested temperature, Eh/K.
    pub entropy: Vec<f64>,
    /// `C_v(V, T)` per requested temperature, Eh/K.
    pub heat_capacity: Vec<f64>,
}

/// One temperature that the fit could answer for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QhaTemperaturePoint {
    /// Temperature, K.
    pub temperature: f64,
    /// `V(T)`, bohr³ — the minimum of the fitted `F(V, T)`.
    pub volume: f64,
    /// `F(V(T), T)`, Eh.
    pub free_energy: f64,
    /// Isothermal bulk modulus `B_T = V ∂²F/∂V²` at the minimum, Eh/bohr³.
    pub bulk_modulus: f64,
    /// `(∂S/∂V)_T` at `V(T)`, Eh/(K·bohr³) — the analytic derivative of the
    /// entropy fit.
    pub entropy_volume_slope: f64,
    /// `α_V = (∂S/∂V)_T / B_T`, 1/K.
    pub thermal_expansion: f64,
    /// `C_v` evaluated at `V(T)` with the selected volume model, Eh/K.
    pub heat_capacity_v: f64,
    /// `C_p = C_v + T V α_V² B_T`, Eh/K.
    pub heat_capacity_p: f64,
    /// `C_p − C_v` — printed on its own because it is what the quasi-harmonic
    /// treatment adds and the harmonic one cannot have.
    pub cp_minus_cv: f64,
    /// RMS residual of the `F(V, T)` equation-of-state fit, Eh.
    pub fit_residual_rms: f64,
    /// RMS residual of the entropy fit, Eh/K.
    pub entropy_fit_residual_rms: f64,
}

/// Diagnostics at a sampled volume, including volumes excluded from all fits.
#[derive(Debug, Clone)]
pub struct QhaVolumeDiagnostic {
    pub scale: f64,
    pub volume: f64,
    /// The child solver verdict, if a verdict was produced.
    pub converged: Option<bool>,
    /// The reason this volume was excluded, if any.
    pub refusal: Option<String>,
    pub messages: Vec<String>,
    pub warnings: Vec<String>,
}

impl QhaVolumeDiagnostic {
    fn new(scale: f64, volume: f64) -> Self {
        Self {
            scale,
            volume,
            converged: None,
            refusal: None,
            messages: Vec::new(),
            warnings: Vec::new(),
        }
    }

    fn thermal_point(
        &mut self,
        molecule: &crate::Molecule,
        grid: PhononGridReport,
        static_energy: f64,
        options: &ThermoOptions,
    ) -> Result<QhaVolumePoint> {
        self.converged = Some(grid.converged);
        self.messages = grid.messages.clone();
        self.warnings = grid.warnings.clone();
        if !grid.converged {
            return Err(GxtbError::InvalidInput(
                "the phonon response did not converge".into(),
            ));
        }
        let report = phonon_thermodynamics_from_grid(molecule, grid, options, None)?;
        self.messages = report.messages;
        self.warnings = report.warnings;
        let thermo = report.thermodynamics;
        Ok(QhaVolumePoint {
            scale: self.scale,
            volume: self.volume,
            static_energy,
            zero_point_energy: thermo.zero_point_energy,
            vibrational_free_energy: thermo.free_energy,
            entropy: thermo.entropy,
            heat_capacity: thermo.heat_capacity,
        })
    }
}

/// The whole run.
#[derive(Debug, Clone)]
pub struct QhaReport {
    /// Which equation of state was fitted to `F(V, T)`.
    pub form: EosForm,
    /// Whether every requested volume produced converged, usable thermodynamics.
    pub converged: bool,
    /// Child messages, warnings and refusal reasons on the entire sampled grid.
    pub volume_diagnostics: Vec<QhaVolumeDiagnostic>,
    /// The volumes that produced a usable spectrum, ascending.
    pub volumes: Vec<QhaVolumePoint>,
    /// `(min, max)` of [`Self::volumes`], bohr³ — the range outside which
    /// nothing is reported.
    pub volume_range: (f64, f64),
    /// The temperatures the fit could answer for.
    pub temperatures: Vec<QhaTemperaturePoint>,
    /// `(volume, the imaginary frequencies in cm⁻¹)` of every volume dropped
    /// because its spectrum was not stable. The mode is NAMED, not discarded.
    pub refused_volumes: Vec<(f64, Vec<f64>)>,
    /// `(temperature, why)` for every temperature whose minimum fell outside
    /// the sampled range.
    pub refused_temperatures: Vec<(f64, String)>,
    /// Every line a surface prints, in order.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold.
    pub warnings: Vec<String>,
}

/// A least-squares quadratic in the CENTERED variable `u = v − v̄`.
///
#[derive(Debug, Clone, Copy)]
struct QuadraticFit {
    center: f64,
    b: f64,
    c: f64,
    rms: f64,
}

impl QuadraticFit {
    /// The ANALYTIC derivative `dy/dv` at `v` — what `(∂S/∂V)_T` is read from,
    /// so no finite difference enters a production value.
    fn slope(&self, v: f64) -> f64 {
        self.b + 2.0 * self.c * (v - self.center)
    }
}

/// Least-squares quadratic through `(v, y)`.
///
/// Three coefficients through at least four points, so the residual is a real
/// measurement of how well a quadratic describes the data rather than an
/// artefact of an exactly-determined system.
fn quadratic_fit(v: &[f64], y: &[f64]) -> Result<QuadraticFit> {
    if v.len() != y.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "quasi-harmonic quadratic fit".to_string(),
            expected: format!("{} values", v.len()),
            actual: format!("{} values", y.len()),
        });
    }
    if v.len() < 4 {
        return Err(GxtbError::InvalidInput(format!(
            "a quadratic fit with a meaningful residual needs at least 4 points, got {}",
            v.len()
        )));
    }
    let center = v.iter().sum::<f64>() / v.len() as f64;
    // Normal equations of the 3-column Vandermonde in the CENTERED variable,
    // solved by Gaussian elimination with partial pivoting on a 3x3 —
    // deterministic and small.
    let mut ata = [[0.0f64; 3]; 3];
    let mut atb = [0.0f64; 3];
    for (x, value) in v.iter().zip(y.iter()) {
        let u = x - center;
        let basis = [1.0, u, u * u];
        for i in 0..3 {
            for j in 0..3 {
                ata[i][j] += basis[i] * basis[j];
            }
            atb[i] += basis[i] * value;
        }
    }
    let mut m = [[0.0f64; 4]; 3];
    for i in 0..3 {
        m[i][..3].copy_from_slice(&ata[i]);
        m[i][3] = atb[i];
    }
    for column in 0..3 {
        let mut pivot = column;
        for row in (column + 1)..3 {
            if m[row][column].abs() > m[pivot][column].abs() {
                pivot = row;
            }
        }
        if !(m[pivot][column].abs() > 0.0) {
            return Err(GxtbError::InvalidInput(
                "the quasi-harmonic quadratic fit is singular: the sampled volumes are not \
                 distinct"
                    .to_string(),
            ));
        }
        m.swap(column, pivot);
        for row in 0..3 {
            if row == column {
                continue;
            }
            let factor = m[row][column] / m[column][column];
            for k in column..4 {
                m[row][k] -= factor * m[column][k];
            }
        }
    }
    let coefficients = [m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]];
    let mut sum = 0.0;
    for (x, value) in v.iter().zip(y.iter()) {
        let u = x - center;
        let model = coefficients[0] + coefficients[1] * u + coefficients[2] * u * u;
        sum += (model - value) * (model - value);
    }
    let rms = (sum / v.len() as f64).sqrt();
    Ok(QuadraticFit {
        center,
        b: coefficients[1],
        c: coefficients[2],
        rms,
    })
}

/// What one temperature produced: a point, or the reason it was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum QhaOutcome {
    /// The fit answered for this temperature.
    Point(QhaTemperaturePoint),
    /// It did not, and this is why. A refusal is a sentence, not a `None`:
    /// "the minimum is outside the sampled range" and "the fit did not
    /// converge" are different problems with different fixes.
    Refused(String),
}

/// One temperature of the quasi-harmonic minimization, from data the caller
/// already has — the pure-algebra half of [`quasi_harmonic_report`].
///
/// `free_energies[i]` is the TOTAL `F(V_i, T) = E_static(V_i) + F_vib(V_i, T)`
/// at the same volumes as `entropies` and `heat_capacities`. Separated from
/// the driver so the identities it implements can be gated on constructed
/// data, which is where a unit or an index slips — the physics costs a
/// Hessian per volume, this costs nothing.
///
/// `V(T)` and `B_T(T)` are the minimum and the curvature of the fitted
/// equation of state; `(∂S/∂V)_T` is the analytic derivative of a
/// least-squares fit through `entropies` in the basis described above; and
/// `α_V = (∂S/∂V)_T / B_T` is the identity of the module docs, never a
/// temperature difference.
///
/// # Errors
/// Invalid temperature, fewer than five distinct positive volumes, mismatched
/// columns, non-finite inputs or a negative heat capacity.
pub fn quasi_harmonic_point(
    volumes: &[f64],
    free_energies: &[f64],
    entropies: &[f64],
    heat_capacities: &[f64],
    temperature: f64,
    form: EosForm,
) -> Result<QhaOutcome> {
    if volumes.len() != free_energies.len()
        || volumes.len() != entropies.len()
        || volumes.len() != heat_capacities.len()
    {
        return Err(GxtbError::DimensionMismatch {
            context: "quasi-harmonic temperature point".to_string(),
            expected: format!("{} values in every column", volumes.len()),
            actual: format!(
                "{} free energies, {} entropies, {} heat capacities",
                free_energies.len(),
                entropies.len(),
                heat_capacities.len()
            ),
        });
    }
    validate_temperature(temperature)?;
    if volumes.len() < MINIMUM_VOLUMES || volumes.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "a quasi-harmonic point needs at least {MINIMUM_VOLUMES} positive finite volumes"
        )));
    }
    if free_energies
        .iter()
        .chain(entropies)
        .any(|v| !v.is_finite())
        || heat_capacities.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(GxtbError::InvalidInput(
            "free energies and entropies must be finite, and heat capacities must be finite and non-negative".into(),
        ));
    }
    let mut capacities: Vec<_> = volumes
        .iter()
        .copied()
        .zip(heat_capacities.iter().copied())
        .collect();
    capacities.sort_by(|a, b| a.0.total_cmp(&b.0));
    if capacities.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(GxtbError::InvalidInput(
            "sampled volumes must be distinct".into(),
        ));
    }
    let low = capacities[0].0;
    let high = capacities[capacities.len() - 1].0;
    // A fit that cannot be formed is a statement about THIS temperature's
    // F(V) curve, not a reason to throw away the volumes the caller already
    // paid a Hessian each for: the commonest case is a grid that does not
    // BRACKET the minimum, which is a refusal with a fix ("widen the scan"),
    // not a crash. It is recorded per temperature like any other refusal.
    let start = match fit_birch_murnaghan(volumes, free_energies) {
        Ok(fit) => fit,
        Err(error) => {
            return Ok(QhaOutcome::Refused(format!(
                "the Birch-Murnaghan fit of F(V,T) could not be formed on the \
                 sampled volumes [{low:.4}, {high:.4}]: {error}"
            )));
        }
    };
    let fit = match form {
        EosForm::BirchMurnaghan3 => start,
        EosForm::Vinet => match fit_vinet(volumes, free_energies, &start) {
            Ok(fit) => fit,
            Err(error) => {
                return Ok(QhaOutcome::Refused(format!(
                    "the Vinet fit of F(V,T) could not be formed on the sampled \
                     volumes [{low:.4}, {high:.4}]: {error}"
                )));
            }
        },
    };
    if !fit.converged {
        return Ok(QhaOutcome::Refused(format!(
            "the {form:?} fit of F(V,T) did not converge (residual {:.3e} Eh)",
            fit.residual_rms
        )));
    }
    // NO EXTRAPOLATION: a minimum outside the sampled range is a statement
    // about volumes nobody computed.
    if !(fit.v0 >= low && fit.v0 <= high) {
        return Ok(QhaOutcome::Refused(format!(
            "the minimum of F(V,T) is at {:.4} bohr^3, OUTSIDE the sampled \
             range [{low:.4}, {high:.4}] - reporting it would be extrapolation",
            fit.v0
        )));
    }
    let (entropy_volume_slope, entropy_residual, heat_capacity_v) = match form {
        EosForm::BirchMurnaghan3 => {
            // With a fixed Eulerian basis the fitting operator is linear.
            // Applying it to F, -F_T and -T F_TT keeps their fitted
            // temperature derivatives consistent at the same volume.
            let entropy = StrainPolynomial::fit(volumes, entropies)?;
            let capacity = StrainPolynomial::fit(volumes, heat_capacities)?;
            (entropy.volume_derivative(fit.v0), entropy.rms, capacity.value(fit.v0))
        }
        EosForm::Vinet => {
            let entropy = quadratic_fit(volumes, entropies)?;
            let upper = capacities.partition_point(|(v, _)| *v < fit.v0).max(1);
            let (v1, cv1) = capacities[upper - 1];
            let (v2, cv2) = capacities[upper];
            let fraction = (fit.v0 - v1) / (v2 - v1);
            (entropy.slope(fit.v0), entropy.rms, (1.0 - fraction) * cv1 + fraction * cv2)
        }
    };
    if !heat_capacity_v.is_finite() || heat_capacity_v < 0.0 {
        return Ok(QhaOutcome::Refused(format!(
            "the volume fit gives an invalid constant-volume heat capacity at equilibrium \
             ({heat_capacity_v:.6e} Eh/K)"
        )));
    }
    let thermal_expansion = entropy_volume_slope / fit.b0;
    let cp_minus_cv = temperature * fit.v0 * thermal_expansion * thermal_expansion * fit.b0;
    let heat_capacity_p = heat_capacity_v + cp_minus_cv;
    if !(fit.b0 > 0.0)
        || [
            fit.b0,
            fit.e0,
            fit.residual_rms,
            entropy_residual,
            thermal_expansion,
            heat_capacity_p,
        ]
        .iter()
        .any(|v| !v.is_finite())
    {
        return Ok(QhaOutcome::Refused(
            "the fits did not yield finite thermodynamics at a stable minimum".into(),
        ));
    }
    Ok(QhaOutcome::Point(QhaTemperaturePoint {
        temperature,
        volume: fit.v0,
        free_energy: fit.e0,
        bulk_modulus: fit.b0,
        entropy_volume_slope,
        thermal_expansion,
        heat_capacity_v,
        heat_capacity_p,
        cp_minus_cv,
        fit_residual_rms: fit.residual_rms,
        entropy_fit_residual_rms: entropy_residual,
    }))
}

fn validate_temperature(temperature: f64) -> Result<()> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "every quasi-harmonic temperature must be finite and non-negative, got {temperature}"
        )));
    }
    Ok(())
}

/// The cell and atoms scaled isotropically by `scale`, fractional coordinates
/// fixed — the same affine convention the clamped-ion elastic tensor and the
/// `E(V)` scan use.
fn scaled_cell(molecule: &crate::Molecule, scale: f64) -> Result<crate::Molecule> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput("the quasi-harmonic scan needs a cell".to_string())
    })?;
    let mut vectors = *cell.vectors();
    for row in vectors.iter_mut() {
        for value in row.iter_mut() {
            *value *= scale;
        }
    }
    let lattice = crate::periodic::Lattice::with_periodicity(vectors, cell.periodicity())?;
    let mut atoms = molecule.atoms().to_vec();
    for atom in atoms.iter_mut() {
        for value in atom.position.iter_mut() {
            *value *= scale;
        }
    }
    Ok(crate::Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )?
    .with_cell(lattice))
}

/// `F(V, T) = E_static(V) + F_vib(V, T)` minimized over `V` at every
/// requested temperature — the ONE entry point behind the CLI, Python and
/// ASE surfaces (design §11c).
///
/// Cost: one analytic supercell Hessian per sampled volume, which is the
/// dominant term and scales with the BvK replication.
///
/// # Errors
/// A molecule; fewer than [`MINIMUM_VOLUMES`] scales, or fewer than that many
/// SURVIVING after the imaginary-mode refusals (the refused volumes are named
/// in the message); a non-positive or non-finite scale; a negative
/// temperature; anything the phonon or SCF routes refuse.
pub fn quasi_harmonic_report(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    options: &QhaOptions,
) -> Result<QhaReport> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "quasi-harmonic thermal expansion needs a periodic input (a cell): the whole \
             quantity is dV/dT, and a molecule has no volume"
                .to_string(),
        ));
    }
    if molecule.periodicity().is_some_and(|mask| !mask.is_bulk()) {
        return Err(GxtbError::InvalidInput(
            "quasi-harmonic volume expansion requires a three-dimensional periodic bulk cell"
                .into(),
        ));
    }
    if options.scales.len() < MINIMUM_VOLUMES {
        return Err(GxtbError::InvalidInput(format!(
            "a quasi-harmonic scan needs at least {MINIMUM_VOLUMES} volumes for a \
             four-parameter fit to leave a residual; got {}",
            options.scales.len()
        )));
    }
    for scale in &options.scales {
        if !(*scale > 0.0) || !scale.is_finite() {
            return Err(GxtbError::InvalidInput(
                "every linear scale factor must be positive and finite".to_string(),
            ));
        }
    }
    if options.temperatures.is_empty() {
        return Err(GxtbError::InvalidInput(
            "a quasi-harmonic scan needs at least one temperature".to_string(),
        ));
    }
    for &temperature in &options.temperatures {
        validate_temperature(temperature)?;
    }
    let mut scales = options.scales.clone();
    scales.sort_by(f64::total_cmp);
    if scales.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(GxtbError::InvalidInput(
            "sampled scale factors must be distinct".into(),
        ));
    }
    let thermo_options = ThermoOptions {
        temperatures: options.temperatures.clone(),
        // The mode is never discarded: a volume whose spectrum is unstable is
        // refused whole, and named.
        imaginary: ImaginaryModePolicy::Refuse,
        ..ThermoOptions::default()
    };

    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    log.say(format!(
        "Quasi-harmonic thermal expansion: {} isotropic volumes (linear scales {:.4} to \
         {:.4}), phonons on a {}x{}x{} BvK grid, F(V,T) fitted to {:?}",
        scales.len(),
        scales[0],
        scales[scales.len() - 1],
        options.replication[0],
        options.replication[1],
        options.replication[2],
        options.form
    ));

    let mut samples = Vec::with_capacity(scales.len());
    for &scale in &scales {
        let scaled = scaled_cell(molecule, scale)?;
        let volume = scaled.cell().expect("scaled cell").volume();
        let mut diagnostic = QhaVolumeDiagnostic::new(scale, volume);
        let sample = (|| {
            let (point, state) =
                calculator.calculate_with_generated_state(&scaled, scf_options.clone())?;
            if !state.scf.converged
                || state
                    .unrestricted_scf
                    .as_ref()
                    .is_some_and(|u| !u.converged)
            {
                diagnostic.converged = Some(false);
                return Err(GxtbError::InvalidInput(
                    "the static-energy SCF did not converge".into(),
                ));
            }
            let static_energy = point.energy.free_energy();
            if !static_energy.is_finite() {
                return Err(GxtbError::InvalidInput(
                    "the static energy is non-finite".into(),
                ));
            }
            drop(state);
            let (grid, _) =
                phonon_grid_report(calculator, &scaled, scf_options, options.replication)?;
            diagnostic.thermal_point(&scaled, grid, static_energy, &thermo_options)
        })();
        samples.push((diagnostic, sample));
    }
    fit_volume_samples(options, samples, log)
}

fn fit_volume_samples(
    options: &QhaOptions,
    samples: Vec<(QhaVolumeDiagnostic, Result<QhaVolumePoint>)>,
    mut log: crate::features::ReportLog,
) -> Result<QhaReport> {
    let mut volumes = Vec::new();
    let mut refused_volumes = Vec::new();
    let mut volume_diagnostics = Vec::with_capacity(samples.len());
    for (mut diagnostic, sample) in samples {
        let volume = diagnostic.volume;
        let scale = diagnostic.scale;
        for message in &diagnostic.messages {
            let line = format!("  [V={volume:.4} bohr^3] {message}");
            if diagnostic.warnings.contains(message) {
                log.warn(line);
            } else {
                log.say(line);
            }
        }
        match sample {
            Ok(point) => volumes.push(point),
            Err(error) => {
                let reason = error.to_string();
                if let GxtbError::ImaginaryPhononModes(modes) = error {
                    let mut frequencies: Vec<_> = modes
                        .into_iter()
                        .map(|(_, _, frequency)| frequency)
                        .collect();
                    frequencies.sort_by(f64::total_cmp);
                    refused_volumes.push((volume, frequencies));
                }
                log.warn(format!(
                    "WARNING [qha] volume {volume:.4} bohr^3 (scale {scale:.4}) refused: {reason}"
                ));
                diagnostic.refusal = Some(reason);
            }
        }
        volume_diagnostics.push(diagnostic);
    }

    let refused_count = volume_diagnostics.len() - volumes.len();
    if volumes.len() < MINIMUM_VOLUMES {
        let reasons = volume_diagnostics
            .iter()
            .filter_map(|d| {
                d.refusal.as_ref().map(|reason| {
                    let warnings = d.warnings.join(" | ");
                    format!("{:.4} bohr^3: {reason} {warnings}", d.volume)
                })
            })
            .collect::<Vec<_>>()
            .join("; ");
        return Err(GxtbError::InvalidInput(format!(
            "the quasi-harmonic fit needs at least {MINIMUM_VOLUMES} usable volumes and {} survived; refusals: {reasons}",
            volumes.len()
        )));
    }

    let grid: Vec<f64> = volumes.iter().map(|point| point.volume).collect();
    let volume_range = (
        grid.iter().cloned().fold(f64::INFINITY, f64::min),
        grid.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    );
    log.say(format!(
        "  usable volume grid: {} points, {:.4} to {:.4} bohr^3{}",
        grid.len(),
        volume_range.0,
        volume_range.1,
        if refused_count == 0 {
            String::new()
        } else {
            format!(" ({refused_count} refused, see the warnings)")
        }
    ));

    let mut temperatures = Vec::new();
    let mut refused_temperatures = Vec::new();
    for (index, temperature) in options.temperatures.iter().enumerate() {
        let total: Vec<f64> = volumes
            .iter()
            .map(|point| point.static_energy + point.vibrational_free_energy[index])
            .collect();
        let entropies: Vec<f64> = volumes.iter().map(|point| point.entropy[index]).collect();
        let capacities: Vec<f64> = volumes
            .iter()
            .map(|point| point.heat_capacity[index])
            .collect();
        match quasi_harmonic_point(
            &grid,
            &total,
            &entropies,
            &capacities,
            *temperature,
            options.form,
        )? {
            QhaOutcome::Point(point) => temperatures.push(point),
            QhaOutcome::Refused(reason) => refused_temperatures.push((*temperature, reason)),
        }
    }

    if temperatures.is_empty() {
        log.warn(
            "WARNING [qha] NO temperature could be answered from this grid: every fitted \
             minimum fell outside the sampled volumes or the fit did not converge. Widen the \
             scan rather than reading the numbers from outside it"
                .to_string(),
        );
    } else {
        log.say(
            "    T/K      V/bohr^3      B_T/GPa     alpha_V/1e-6K^-1     C_v/kB     C_p/kB  \
             C_p-C_v/kB"
                .to_string(),
        );
        for point in &temperatures {
            log.say(format!(
                "  {:6.1}  {:12.4}  {:11.3}  {:18.4}  {:9.4}  {:9.4}  {:10.4}",
                point.temperature,
                point.volume,
                point.bulk_modulus * crate::elastic::EH_PER_BOHR3_TO_GPA,
                point.thermal_expansion * 1.0e6,
                point.heat_capacity_v / crate::scf::KT_PER_KELVIN,
                point.heat_capacity_p / crate::scf::KT_PER_KELVIN,
                point.cp_minus_cv / crate::scf::KT_PER_KELVIN
            ));
        }
        let worst_fit = temperatures
            .iter()
            .map(|point| point.fit_residual_rms)
            .fold(0.0f64, f64::max);
        let worst_entropy = temperatures
            .iter()
            .map(|point| point.entropy_fit_residual_rms)
            .fold(0.0f64, f64::max);
        log.say(format!(
            "  worst F(V,T) fit residual {worst_fit:.3e} Eh; worst entropy fit residual {worst_entropy:.3e} Eh/K"
        ));
    }
    for (temperature, reason) in &refused_temperatures {
        log.warn(format!(
            "WARNING [qha] T = {temperature:.1} K REFUSED: {reason}"
        ));
    }

    let (messages, warnings) = log.into_parts();
    Ok(QhaReport {
        form: options.form,
        converged: refused_count == 0,
        volume_diagnostics,
        volumes,
        volume_range,
        temperatures,
        refused_volumes,
        refused_temperatures,
        messages,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(frequencies: [f64; 3], converged: bool) -> PhononGridReport {
        use crate::phonon::band::PhononGridDiagnostics;
        let warning = if converged {
            "sample warning"
        } else {
            "response residual = 0.125"
        };
        PhononGridReport {
            replication: [2, 1, 1],
            q_points: vec![[0.5, 0., 0.]],
            frequencies_cm: vec![frequencies.to_vec()],
            eigenvectors: vec![vec![]],
            diagnostics: PhononGridDiagnostics {
                translation_invariance: None,
                asr_removed: 0.,
                acoustic_residual_before: 0.,
                acoustic_residual_after: 0.,
            },
            table: String::new(),
            vectors_table: String::new(),
            messages: vec!["sample message".into(), warning.into()],
            warnings: vec![warning.into()],
            converged,
        }
    }

    #[test]
    fn child_solver_status_controls_volume_selection_and_report_diagnostics() {
        use crate::molecule::{Atom, Molecule};
        let molecule = Molecule::new(
            vec![Atom {
                atomic_number: 2,
                position: [0.; 3],
            }],
            0,
        )
        .unwrap();
        let options = QhaOptions {
            form: EosForm::BirchMurnaghan3,
            temperatures: vec![300.],
            ..QhaOptions::default()
        };
        let thermo = ThermoOptions {
            temperatures: vec![300.],
            ..ThermoOptions::default()
        };
        let make = |volume: f64, frequencies, converged, energy: f64| {
            let mut diagnostic = QhaVolumeDiagnostic::new((volume / 100.).cbrt(), volume);
            let result =
                diagnostic.thermal_point(&molecule, grid(frequencies, converged), energy, &thermo);
            (diagnostic, result)
        };
        let stable = || {
            [90., 95., 100., 105., 110.]
                .map(|v| {
                    make(
                        v,
                        [100., 200., 300.],
                        true,
                        ((100.0 / v).powf(2.0 / 3.0) - 1.0).powi(2),
                    )
                })
                .into_iter()
                .collect::<Vec<_>>()
        };
        let complete = fit_volume_samples(&options, stable(), Default::default()).unwrap();
        assert!(complete.converged);
        assert!(
            complete
                .volume_diagnostics
                .iter()
                .all(|d| d.converged == Some(true) && d.refusal.is_none())
        );
        assert_eq!(complete.temperatures.len(), 1);
        let mut samples = stable();
        samples.push(make(104., [100., 200., 300.], false, -1000.));
        samples.push(make(106., [100., f64::NAN, 300.], true, -1000.));
        samples.push(make(108., [-3.25, -9.5, 200.], true, -1000.));
        let mixed = fit_volume_samples(&options, samples, Default::default()).unwrap();
        assert!(!mixed.converged);
        assert_eq!(mixed.temperatures, complete.temperatures);
        assert_eq!(mixed.volumes.len(), 5);
        assert_eq!(mixed.volume_diagnostics.len(), 8);
        assert_eq!(mixed.refused_volumes, [(108., vec![-9.5, -3.25])]);
        let failed = &mixed.volume_diagnostics[5];
        assert_eq!(failed.converged, Some(false));
        assert!(
            failed
                .refusal
                .as_ref()
                .unwrap()
                .contains("did not converge")
        );
        assert!(
            mixed.volume_diagnostics[6]
                .refusal
                .as_ref()
                .unwrap()
                .contains("non-finite")
        );
        assert!(
            mixed
                .messages
                .iter()
                .any(|line| line.contains("V=104.0000") && line.contains("sample message"))
        );
        assert!(
            mixed
                .warnings
                .iter()
                .any(|line| line.contains("V=104.0000") && line.contains("residual = 0.125"))
        );
        let only_bad = vec![make(99., [100., 200., 300.], false, 0.)];
        let error = fit_volume_samples(&options, only_bad, Default::default()).unwrap_err();
        let reason = error.to_string();
        assert!(
            reason.contains("0 survived")
                && reason.contains("99.0000")
                && reason.contains("residual = 0.125")
        );
    }
}
