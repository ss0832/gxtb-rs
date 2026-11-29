// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Harmonic phonon thermodynamics and the phonon density of states
//! (design §18.2, route phonon thermodynamics).
//!
//! A Brillouin-zone sum over the spectrum
//! [`crate::phonon::band::phonon_grid_report`] already returns. No SCF, no
//! response solve, no finite difference — the frequencies are the input and
//! everything here is the closed form
//!
//! ```text
//!   F_vib(T) = Σ_qν w_q [ ½ħω + kT ln(1 − e^{−ħω/kT}) ]
//!   U_vib(T) = Σ_qν w_q   ħω [ ½ + 1/(e^{ħω/kT} − 1) ]
//!   S(T)     = (U − F)/T
//!   C_v(T)   = Σ_qν w_q k_B x² eˣ/(eˣ − 1)²,   x = ħω/kT
//! ```
//!
//! per PRIMITIVE CELL, with `w_q` the q-point weights (uniform on the
//! commensurate grid). `C_v` reuses [`crate::phonon::gruneisen::einstein_heat_capacity`]
//! rather than repeating the expression, so the two routes cannot drift.
//!
//! ## The two modes that must not be summed over, and why they are not
//!
//! **Acoustic modes at Γ.** They are the rigid translation of the whole
//! crystal, not vibrations. After the acoustic sum rule they are small but NOT
//! exactly zero (the ASR re-symmetrization leaves −43.9 cm⁻¹ on the H2
//! `[2,1,1]` fixture), and one that does land at zero meets
//! `ln(1 − e^{0}) = −∞`; so they are identified by PROJECTION onto the
//! mass-weighted rigid translations ([`gamma_acoustic_modes`]), never by a
//! magnitude cut, excluded — and the count is reported. This is also where the discretisation shows: on a coarse grid
//! the acoustic branches near Γ are represented by a handful of points, so
//! the low-temperature limit converges slowly in the grid. The report says
//! so rather than presenting a table whose first column is unconverged.
//!
//! **Imaginary modes.** The default is [`ImaginaryModePolicy::Refuse`].
//! Silently dropping them is how a thermodynamic table becomes fiction, and a
//! soft mode is precisely the case someone runs this on: an unstable
//! structure has no harmonic free energy, and printing one anyway is worse
//! than printing nothing. [`ImaginaryModePolicy::Exclude`] is available for
//! the deliberate case, and then the count AND the frequencies appear in the
//! warnings.
//!
//! ## Units
//!
//! Frequencies in cm⁻¹ (negative = imaginary, the crate's convention);
//! energies in Eh per primitive cell; entropies and heat capacities in Eh/K
//! per primitive cell; temperatures in K. `k_B` is
//! [`crate::scf::KT_PER_KELVIN`], the crate's single thermodynamic constant.

use crate::error::{GxtbError, Result};

/// `Eh` per cm⁻¹ (the crate's single wavenumber conversion).
use crate::anharmonic::vpt2::HARTREE_TO_CM;

const THERMAL_WAVENUMBER_PER_K: f64 = crate::scf::KT_PER_KELVIN * HARTREE_TO_CM;

/// Reduced oscillator frequency at positive temperature. Form the ratio
/// before changing units so two independently subnormal inputs stay usable.
pub(super) fn reduced_frequency(frequency_cm: f64, temperature: f64) -> f64 {
    (frequency_cm / temperature) / THERMAL_WAVENUMBER_PER_K
}


/// What to do when the spectrum contains an imaginary frequency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImaginaryModePolicy {
    /// Refuse to produce a table (the default; see the module docs).
    Refuse,
    /// Exclude them, and name every one of them in the warnings.
    Exclude,
}

/// Inputs that are choices rather than data.
#[derive(Debug, Clone)]
pub struct ThermoOptions {
    /// Temperatures to evaluate at, K. Must be finite and non-negative.
    pub temperatures: Vec<f64>,
    /// FALLBACK ONLY: modes with `|ω|` below this (cm⁻¹) are treated as the
    /// Γ acoustic subspace when no [`AcousticIdentification`] is supplied.
    ///
    /// A magnitude cut is the wrong instrument and the default is tight so
    /// that it mostly refuses to act: the ASR projection reduces the acoustic
    /// frequencies but does not zero them (measured on the H2 `[2,1,1]`
    /// fixture: one acoustic branch at −43.9 cm⁻¹), so any cut wide enough to
    /// catch them is also wide enough to eat a real soft mode. Pass the
    /// eigenvectors instead and the branches are identified by PROJECTION
    /// onto the rigid translations, which is what they are.
    pub acoustic_floor_cm: f64,
    /// How to treat imaginary frequencies.
    pub imaginary: ImaginaryModePolicy,
}

/// The data needed to identify the Γ acoustic branches STRUCTURALLY.
///
/// At a reciprocal-lattice point the three acoustic modes are the rigid
/// translations of the crystal: in the mass-weighted metric the translation
/// along `α` is `√m_a δ_{βα}`, normalized. The three modes with the largest
/// projection onto that 3-dimensional subspace are the acoustic ones, whatever
/// their frequencies happen to be — which is the point, because after the ASR
/// projection they are small but not zero, and a magnitude cut wide enough to
/// catch them would also swallow a genuine soft mode.
///
/// The captured weight is measured, not assumed: if the three selected modes
/// do not hold essentially all of the translation subspace, the acoustic
/// branches are mixed into the optical ones and the report says so instead of
/// quietly removing the wrong three.
#[derive(Debug, Clone, Copy)]
pub struct AcousticIdentification<'a> {
    /// Fractional q of each grid point, in the order of `frequencies`.
    pub q_points: &'a [[f64; 3]],
    /// `eigenvectors[q][mode][component] = [re, im]`, mass-weighted and
    /// normalized — exactly what
    /// [`crate::phonon::band::PhononGridReport::eigenvectors`] carries.
    pub eigenvectors: &'a [Vec<Vec<[f64; 2]>>],
    /// Atomic masses (amu) in the order the 3N components run.
    pub masses: &'a [f64],
}

/// How much of the rigid-translation subspace the selected modes must hold
/// before the identification is trusted.
pub const ACOUSTIC_CAPTURE_FLOOR: f64 = 0.99;

/// 100 K, 200 K, 298.15 K, 400 K, 500 K — the same ladder the Grüneisen
/// report uses, so the two tables line up.
pub const DEFAULT_TEMPERATURES: [f64; 5] = [100.0, 200.0, 298.15, 400.0, 500.0];

impl Default for ThermoOptions {
    fn default() -> Self {
        Self {
            temperatures: DEFAULT_TEMPERATURES.to_vec(),
            acoustic_floor_cm: 1.0e-6,
            imaginary: ImaginaryModePolicy::Refuse,
        }
    }
}

/// The harmonic thermodynamic functions, per primitive cell.
#[derive(Debug, Clone)]
pub struct PhononThermodynamics {
    /// The temperatures, K, in the order given.
    pub temperatures: Vec<f64>,
    /// `Σ ½ħω`, Eh. Temperature independent, so it is a scalar.
    pub zero_point_energy: f64,
    /// `F_vib(T)`, Eh — INCLUDING the zero-point term, so `F(0) = ZPE`.
    pub free_energy: Vec<f64>,
    /// `U_vib(T)`, Eh, likewise including the zero-point term.
    pub internal_energy: Vec<f64>,
    /// `S(T) = (U − F)/T`, Eh/K. `S(0)` is set to exactly 0 (third law).
    pub entropy: Vec<f64>,
    /// `C_v(T)`, Eh/K.
    pub heat_capacity: Vec<f64>,
    /// `3·nat` × the number of q points — every branch the grid carries.
    pub modes_total: usize,
    /// How many entered the sums.
    pub modes_used: usize,
    /// Sum of q weights over all retained branches, per primitive cell.
    pub weighted_modes_used: f64,
    /// How many were excluded as the Γ acoustic / rigid-body subspace.
    pub acoustic_excluded: usize,
    /// The imaginary frequencies that were excluded (cm⁻¹, negative), empty
    /// under [`ImaginaryModePolicy::Refuse`] because that policy errors out.
    pub imaginary_excluded: Vec<f64>,
    /// Threshold crossings, verbatim, for the surfaces to re-emit.
    pub warnings: Vec<String>,
}

impl PhononThermodynamics {
    /// The classical (Dulong–Petit) limit the heat capacity must approach,
    /// `N_used · k_B` per cell, where `N_used` counts the modes that entered
    /// the sums PER q POINT (i.e. weighted). Exposed because it is the gate.
    pub fn classical_heat_capacity(&self, q_points: usize) -> f64 {
        if q_points == 0 {
            return 0.0;
        }
        crate::scf::KT_PER_KELVIN * self.weighted_modes_used
    }
}

/// The harmonic thermodynamic functions from a phonon spectrum.
///
/// `frequencies[q][mode]` in cm⁻¹, negative meaning imaginary.
/// `weights` defaults to the uniform `1/nq` of a commensurate grid; when
/// supplied it must be positive and sum to one.
pub fn phonon_thermodynamics(
    frequencies: &[Vec<f64>],
    weights: Option<&[f64]>,
    options: &ThermoOptions,
) -> Result<PhononThermodynamics> {
    phonon_thermodynamics_with(frequencies, weights, None, options)
}

/// [`phonon_thermodynamics`] with the Γ acoustic branches identified by
/// projection rather than by magnitude — see [`AcousticIdentification`].
pub fn phonon_thermodynamics_with(
    frequencies: &[Vec<f64>],
    weights: Option<&[f64]>,
    acoustic: Option<AcousticIdentification<'_>>,
    options: &ThermoOptions,
) -> Result<PhononThermodynamics> {
    if frequencies.is_empty() {
        return Err(GxtbError::InvalidInput(
            "phonon thermodynamics needs at least one q point".to_string(),
        ));
    }
    let weights = resolve_weights(frequencies.len(), weights)?;
    // (q index, mode index) of every branch the projection identified as an
    // acoustic one, plus the captured weight per Γ point for the report.
    let fallback_floor = acoustic.is_none();
    let (structural, capture) = match acoustic {
        None => (std::collections::BTreeSet::new(), Vec::new()),
        Some(identification) => identify_acoustic(frequencies, &identification)?,
    };
    for temperature in &options.temperatures {
        if !temperature.is_finite() || *temperature < 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "a temperature must be finite and ≥ 0 K, got {temperature}"
            )));
        }
    }
    if !options.acoustic_floor_cm.is_finite() || options.acoustic_floor_cm < 0.0 {
        return Err(GxtbError::InvalidInput(
            "the acoustic floor must be a non-negative wavenumber".to_string(),
        ));
    }

    let mut warnings = Vec::new();
    let mut imaginary_modes = Vec::new();
    let mut acoustic_excluded = 0usize;
    let mut modes_total = 0usize;
    // (weight, ω in cm⁻¹) for every mode that survives.
    let mut used: Vec<(f64, f64)> = Vec::new();

    for (index, branch) in frequencies.iter().enumerate() {
        for (mode, frequency) in branch.iter().enumerate() {
            modes_total += 1;
            if !frequency.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "the spectrum contains a non-finite frequency at q index {index}"
                )));
            }
            if structural.contains(&(index, mode))
                || (fallback_floor && frequency.abs() <= options.acoustic_floor_cm)
            {
                acoustic_excluded += 1;
                continue;
            }
            if *frequency < 0.0 {
                imaginary_modes.push((index, mode, *frequency));
                continue;
            }
            if *frequency == 0.0 {
                return Err(GxtbError::InvalidInput(format!(
                    "zero-frequency mode {mode} at q index {index} has no finite harmonic partition function"
                )));
            }
            used.push((weights[index], *frequency));
        }
    }

    if !imaginary_modes.is_empty() && matches!(options.imaginary, ImaginaryModePolicy::Refuse) {
        return Err(GxtbError::ImaginaryPhononModes(imaginary_modes));
    }
    let imaginary_excluded: Vec<f64> = imaginary_modes
        .into_iter()
        .map(|(_, _, frequency)| frequency)
        .collect();
    if used.is_empty() {
        return Err(GxtbError::InvalidInput(
            "every mode was excluded: there is no spectrum left to sum".to_string(),
        ));
    }
    if !imaginary_excluded.is_empty() {
        let named: Vec<String> = imaginary_excluded
            .iter()
            .map(|f| format!("{f:.3}"))
            .collect();
        warnings.push(format!(
            "WARNING [thermo] {} imaginary mode(s) were EXCLUDED from every thermodynamic \
             sum ({} cm⁻¹). The structure is not a harmonic minimum, so the table below \
             describes a system that does not exist at these temperatures",
            imaginary_excluded.len(),
            named.join(", ")
        ));
    }
    if acoustic_excluded > 0 {
        let how = if fallback_floor {
            format!(
                "by the |ω| < {:.1e} cm⁻¹ FALLBACK cut (no eigenvectors were supplied, so the \
                 branches could not be identified by projection)",
                options.acoustic_floor_cm
            )
        } else {
            "by PROJECTION onto the rigid translations at Gamma".to_string()
        };
        warnings.push(format!(
            "WARNING [thermo] {acoustic_excluded} mode(s) were excluded as the Γ acoustic / \
             rigid-body subspace, {how}. On a coarse q grid the acoustic branches are sampled \
             by few points, so the LOW-temperature end of the table converges slowly in the \
             grid — densify the grid before reading it quantitatively"
        ));
    }
    for (q_index, captured) in &capture {
        if *captured < ACOUSTIC_CAPTURE_FLOOR * 3.0 {
            warnings.push(format!(
                "WARNING [thermo] at q index {q_index} the three modes identified as acoustic \
                 hold only {captured:.6} of the 3.0 units of rigid translation: the acoustic \
                 branches are MIXED into the optical ones (a poor acoustic sum rule), so the \
                 three that were removed are not cleanly the three that should have been"
            ));
        }
    }

    let mut zero_point_energy = 0.0;
    for (weight, frequency) in &used {
        zero_point_energy += weight * 0.5 * frequency / HARTREE_TO_CM;
    }

    let n = options.temperatures.len();
    let mut free_energy = Vec::with_capacity(n);
    let mut internal_energy = Vec::with_capacity(n);
    let mut entropy = Vec::with_capacity(n);
    let mut heat_capacity = Vec::with_capacity(n);

    for &temperature in &options.temperatures {
        if temperature == 0.0 {
            free_energy.push(zero_point_energy);
            internal_energy.push(zero_point_energy);
            entropy.push(0.0);
            heat_capacity.push(0.0);
            continue;
        }
        let kt = crate::scf::KT_PER_KELVIN * temperature;
        let mut f = 0.0;
        let mut u = 0.0;
        let mut c = 0.0;
        let mut s = 0.0;
        for (weight, frequency) in &used {
            let energy = frequency / HARTREE_TO_CM;
            let x = reduced_frequency(*frequency, temperature);
            // log(1 - exp(-x)) with full relative precision on either side of ln 2.
            let log_partition_inverse = if x <= std::f64::consts::LN_2 {
                if x == 0.0 {
                    frequency.ln() - temperature.ln() - THERMAL_WAVENUMBER_PER_K.ln()
                } else {
                    (-(-x).exp_m1()).ln()
                }
            } else {
                (-(-x).exp()).ln_1p()
            };
            let thermal_ratio = if x == 0.0 {
                1.0
            } else if x.is_infinite() {
                0.0
            } else if x > 50.0 {
                x * (-x).exp()
            } else {
                x / x.exp_m1()
            };
            f += weight * (0.5 * energy + kt * log_partition_inverse);
            u += weight * (0.5 * energy + kt * thermal_ratio);
            s += weight * crate::scf::KT_PER_KELVIN * (thermal_ratio - log_partition_inverse);
            c += weight * crate::phonon::gruneisen::einstein_heat_capacity(*frequency, temperature);
        }
        free_energy.push(f);
        internal_energy.push(u);
        entropy.push(s);
        heat_capacity.push(c);
    }

    Ok(PhononThermodynamics {
        temperatures: options.temperatures.clone(),
        zero_point_energy,
        free_energy,
        internal_energy,
        entropy,
        heat_capacity,
        modes_total,
        modes_used: used.len(),
        weighted_modes_used: used.iter().map(|(weight, _)| weight).sum(),
        acoustic_excluded,
        imaginary_excluded,
        warnings,
    })
}

/// A Gaussian-broadened phonon density of states.
#[derive(Debug, Clone)]
pub struct PhononDos {
    /// Bin centres, cm⁻¹.
    pub frequencies_cm: Vec<f64>,
    /// States per cm⁻¹ per primitive cell.
    pub density: Vec<f64>,
    /// `∫ g(ω) dω` by the trapezoid rule over the grid above. Equals the
    /// number of branches per cell when the window and the smearing contain
    /// the whole spectrum, which is the DOS's own gate.
    pub integral: f64,
    /// Broadening actually used, cm⁻¹.
    pub smearing_cm: f64,
    /// Number of branches per cell that went in — what `integral` must
    /// reproduce.
    pub branches: f64,
    /// Threshold crossings, verbatim.
    pub warnings: Vec<String>,
}

/// Gaussian-broadened phonon DOS over `bins` points spanning the spectrum
/// plus `4·smearing` on each side.
///
/// Imaginary modes are placed at their NEGATIVE frequency rather than folded
/// or dropped: a DOS with weight below zero is the correct picture of an
/// unstable structure, and hiding it would make the plot agree with a table
/// that [`phonon_thermodynamics`] refuses to produce.
pub fn phonon_dos(
    frequencies: &[Vec<f64>],
    weights: Option<&[f64]>,
    bins: usize,
    smearing_cm: f64,
) -> Result<PhononDos> {
    if frequencies.is_empty() {
        return Err(GxtbError::InvalidInput(
            "a phonon DOS needs at least one q point".to_string(),
        ));
    }
    if bins < 2 {
        return Err(GxtbError::InvalidInput(
            "a phonon DOS needs at least two bins".to_string(),
        ));
    }
    if !(smearing_cm > 0.0) || !smearing_cm.is_finite() {
        return Err(GxtbError::InvalidInput(
            "the DOS smearing must be a positive wavenumber".to_string(),
        ));
    }
    let weights = resolve_weights(frequencies.len(), weights)?;
    let mut lowest = f64::INFINITY;
    let mut highest = f64::NEG_INFINITY;
    let mut branches = 0.0f64;
    for (index, branch) in frequencies.iter().enumerate() {
        for frequency in branch {
            if !frequency.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "the spectrum contains a non-finite frequency at q index {index}"
                )));
            }
            lowest = lowest.min(*frequency);
            highest = highest.max(*frequency);
        }
        branches += weights[index] * branch.len() as f64;
    }
    let margin = 4.0 * smearing_cm;
    let start = lowest - margin;
    let end = highest + margin;
    let step = (end - start) / (bins - 1) as f64;
    if !(step > 0.0) {
        return Err(GxtbError::InvalidInput(
            "the spectrum has no width: the DOS window collapsed".to_string(),
        ));
    }
    let norm = 1.0 / (smearing_cm * (2.0 * std::f64::consts::PI).sqrt());
    let mut frequencies_cm = Vec::with_capacity(bins);
    let mut density = vec![0.0f64; bins];
    for bin in 0..bins {
        frequencies_cm.push(start + step * bin as f64);
    }
    for (index, branch) in frequencies.iter().enumerate() {
        for frequency in branch {
            for (bin, value) in density.iter_mut().enumerate() {
                let z = (frequencies_cm[bin] - frequency) / smearing_cm;
                *value += weights[index] * norm * (-0.5 * z * z).exp();
            }
        }
    }
    // Trapezoid over the bin grid.
    let mut integral = 0.0;
    for bin in 1..bins {
        integral += 0.5 * (density[bin] + density[bin - 1]) * step;
    }
    let mut warnings = Vec::new();
    let drift = (integral - branches).abs();
    if drift > 1.0e-3 * branches.max(1.0) {
        warnings.push(format!(
            "WARNING [dos] the density of states integrates to {integral:.6} instead of the \
             {branches:.6} branches per cell that went in (drift {drift:.3e}): the window or \
             the bin count is too coarse for this smearing"
        ));
    }
    Ok(PhononDos {
        frequencies_cm,
        density,
        integral,
        smearing_cm,
        branches,
        warnings,
    })
}

/// Check the Hermitian Gram matrix of a complete mass-weighted mode basis.
pub(crate) fn validate_mode_basis(eigenvectors: &[Vec<[f64; 2]>], components: usize) -> Result<()> {
    if eigenvectors.len() != components || eigenvectors.iter().any(|v| v.len() != components) {
        return Err(GxtbError::InvalidInput(format!(
            "expected {components} mode vectors of length {components}"
        )));
    }
    for (i, left) in eigenvectors.iter().enumerate() {
        for (j, right) in eigenvectors[..=i].iter().enumerate() {
            let mut re = 0.;
            let mut im = 0.;
            for (a, b) in left.iter().zip(right) {
                re += a[0] * b[0] + a[1] * b[1];
                im += a[0] * b[1] - a[1] * b[0];
            }
            let expected = if i == j { 1. } else { 0. };
            let error = (re - expected).hypot(im);
            if !error.is_finite() || error > 1e-7 {
                return Err(GxtbError::InvalidInput(format!(
                    "mode vectors {i} and {j} are non-finite or not orthonormal (Gram error {error:.3e})"
                )));
            }
        }
    }
    Ok(())
}

/// The three modes at ONE Γ point that are the rigid translations, and how
/// much of the translation subspace they hold.
///
/// Returns `(indices, captured)` with `indices` ascending and `captured` the
/// summed squared projection onto the orthonormal rigid-translation basis —
/// `3.0` when the three modes span it exactly. A `captured` well below `3`
/// means the acoustic branches are MIXED into the optical ones (a poor
/// acoustic sum rule), and every consumer must say so rather than removing
/// the wrong three.
///
/// `eigenvectors[mode][component] = [re, im]`, mass-weighted and normalized;
/// `masses` in amu, in the order the `3N` components run. This is the shared
/// implementation: the thermodynamic sums and the static dielectric tensor
/// both need "which three are acoustic", and asking the question twice in two
/// places is how the two answers drift apart.
pub fn gamma_acoustic_modes(
    eigenvectors: &[Vec<[f64; 2]>],
    masses: &[f64],
) -> Result<(Vec<usize>, f64)> {
    let components = 3 * masses.len();
    // EACH mass, not just the sum: `translation` below takes `masses[a].sqrt()`,
    // so one negative or non-finite mass makes an overlap NaN, and the sort at
    // the end of this function is a `partial_cmp(..).expect(..)` — a PANIC out of
    // a `pub fn` on caller-supplied data. A `Σm > 0` check alone does not
    // exclude it.
    for (atom, mass) in masses.iter().enumerate() {
        if !(*mass > 0.0) || !mass.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "atom {atom} has mass {mass}; every atomic mass must be positive and finite"
            )));
        }
    }
    let scale: f64 = masses.iter().sum::<f64>().sqrt();
    if !(scale > 0.0) {
        return Err(GxtbError::InvalidInput(
            "the atomic masses must be positive".to_string(),
        ));
    }
    if eigenvectors.len() < 3 {
        return Err(GxtbError::InvalidInput(format!(
            "a Gamma point has three acoustic branches and only {} modes were given",
            eigenvectors.len()
        )));
    }
    validate_mode_basis(eigenvectors, components)?;
    let translation = |axis: usize, component: usize| -> f64 {
        if component % 3 == axis {
            masses[component / 3].sqrt() / scale
        } else {
            0.0
        }
    };
    let mut overlaps: Vec<(usize, f64)> = Vec::with_capacity(eigenvectors.len());
    for (mode, vector) in eigenvectors.iter().enumerate() {
        if vector.len() != components {
            return Err(GxtbError::InvalidInput(format!(
                "mode {mode} has {} components for {} atoms",
                vector.len(),
                masses.len()
            )));
        }
        let mut captured = 0.0;
        for axis in 0..3 {
            let mut re = 0.0;
            let mut im = 0.0;
            for (component, value) in vector.iter().enumerate() {
                let t = translation(axis, component);
                re += t * value[0];
                im += t * value[1];
            }
            captured += re * re + im * im;
        }
        // Negated so a NaN component (which makes `captured` NaN) is refused
        // here rather than reaching the sort's `partial_cmp(..).expect(..)`.
        if !captured.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "mode {mode}'s polarization vector has a non-finite component, so its overlap \
                 with the rigid translations is not a number"
            )));
        }
        overlaps.push((mode, captured));
    }
    overlaps.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("finite overlaps"));
    let mut indices: Vec<usize> = overlaps.iter().take(3).map(|(mode, _)| *mode).collect();
    let total: f64 = overlaps.iter().take(3).map(|(_, captured)| captured).sum();
    indices.sort_unstable();
    Ok((indices, total))
}

/// The `(q index, mode index)` pairs that are rigid translations, and the
/// captured translation weight at each Γ point.
///
/// Only reciprocal-lattice points carry acoustic modes to remove: away from Γ
/// the "acoustic" branches are ordinary vibrations with finite frequencies and
/// belong in the sums.
#[allow(clippy::type_complexity)]
fn identify_acoustic(
    frequencies: &[Vec<f64>],
    identification: &AcousticIdentification<'_>,
) -> Result<(
    std::collections::BTreeSet<(usize, usize)>,
    Vec<(usize, f64)>,
)> {
    let AcousticIdentification {
        q_points,
        eigenvectors,
        masses,
    } = *identification;
    if q_points.len() != frequencies.len() || eigenvectors.len() != frequencies.len() {
        return Err(GxtbError::InvalidInput(format!(
            "the acoustic identification has {} q points and {} eigenvector sets for {} \
             frequency sets",
            q_points.len(),
            eigenvectors.len(),
            frequencies.len()
        )));
    }
    let mut selected = std::collections::BTreeSet::new();
    let mut capture = Vec::new();

    for (index, modes) in eigenvectors.iter().enumerate() {
        // Γ means "a reciprocal-lattice point": every fractional component is
        // an integer.
        let gamma = q_points[index]
            .iter()
            .all(|value| (value - value.round()).abs() < 1.0e-9);
        if !gamma {
            continue;
        }
        if modes.len() != frequencies[index].len() {
            return Err(GxtbError::InvalidInput(format!(
                "q index {index} has {} eigenvectors for {} frequencies",
                modes.len(),
                frequencies[index].len()
            )));
        }
        let (indices, total) = gamma_acoustic_modes(modes, masses)?;
        for mode in indices {
            selected.insert((index, mode));
        }
        capture.push((index, total));
    }
    Ok((selected, capture))
}

/// Uniform `1/nq` unless weights are supplied; validates positivity and the
/// unit sum.
fn resolve_weights(q_points: usize, weights: Option<&[f64]>) -> Result<Vec<f64>> {
    match weights {
        None => Ok(vec![1.0 / q_points as f64; q_points]),
        Some(values) => {
            if values.len() != q_points {
                return Err(GxtbError::InvalidInput(format!(
                    "got {} q-point weights for {q_points} q points",
                    values.len()
                )));
            }
            let mut total = 0.0;
            for weight in values {
                if !weight.is_finite() || *weight <= 0.0 {
                    return Err(GxtbError::InvalidInput(
                        "every q-point weight must be finite and positive".to_string(),
                    ));
                }
                total += weight;
            }
            if (total - 1.0).abs() > 1.0e-10 {
                return Err(GxtbError::InvalidInput(format!(
                    "the q-point weights sum to {total}, not 1"
                )));
            }
            Ok(values.to_vec())
        }
    }
}

/// The DOS is optional and its two knobs are choices, so they travel
/// together.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DosOptions {
    /// Number of sample points across the window.
    pub bins: usize,
    /// Gaussian broadening, cm⁻¹.
    pub smearing_cm: f64,
}

impl Default for DosOptions {
    fn default() -> Self {
        Self {
            bins: 2001,
            smearing_cm: 10.0,
        }
    }
}

/// Everything a surface needs for the phonon thermodynamics report.
///
/// The spectrum is carried alongside the tables because the numbers are only
/// as good as the grid they came from, and a reader who cannot see the
/// frequencies cannot tell a converged table from an unconverged one.
#[derive(Debug, Clone)]
pub struct PhononThermoReport {
    /// The BvK torus the spectrum came from.
    pub replication: [usize; 3],
    /// Fractional q of every grid point.
    pub q_points: Vec<[f64; 3]>,
    /// `frequencies_cm[q][mode]`.
    pub frequencies_cm: Vec<Vec<f64>>,
    /// The thermodynamic functions.
    pub thermodynamics: PhononThermodynamics,
    /// The density of states, when one was asked for.
    pub dos: Option<PhononDos>,
    /// Every line a surface prints, in order — the phonon grid's own
    /// narration first, then this report's.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold, from both stages.
    pub warnings: Vec<String>,
    /// The phonon grid's design §2.2 verdict, carried through unchanged: an
    /// unconverged response solve behind the spectrum makes every table here
    /// unconverged too.
    pub converged: bool,
}

/// One analytic supercell Hessian, then the harmonic thermodynamics on the
/// whole commensurate grid.
///
/// One entry point for all three surfaces (design §11c). The phonon grid's
/// messages and warnings are carried through unchanged — an unconverged or
/// ASR-heavy spectrum must not lose its warning label by passing through a
/// second report.
pub fn phonon_thermodynamics_report(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    replication: [usize; 3],
    options: &ThermoOptions,
    dos_options: Option<DosOptions>,
) -> Result<PhononThermoReport> {
    let (grid, _fc) =
        crate::phonon::band::phonon_grid_report(calculator, molecule, scf_options, replication)?;
    phonon_thermodynamics_from_grid(molecule, grid, options, dos_options)
}

pub(crate) fn phonon_thermodynamics_from_grid(
    molecule: &crate::Molecule,
    grid: crate::phonon::band::PhononGridReport,
    options: &ThermoOptions,
    dos_options: Option<DosOptions>,
) -> Result<PhononThermoReport> {
    let replication = grid.replication;
    let mut log = crate::features::ReportLog::new();
    for line in &grid.messages {
        if grid.warnings.contains(line) {
            log.warn(line.clone());
        } else {
            log.say(line.clone());
        }
    }

    // The grid carries the eigenvectors, so the Γ acoustic branches are
    // identified by PROJECTION, never by a magnitude cut — the ASR leaves
    // them small but not zero, and any cut wide enough to catch them would
    // also eat a soft mode.
    let masses: Vec<f64> = molecule
        .atoms()
        .iter()
        .map(|atom| crate::hessian::atomic_mass(atom.atomic_number))
        .collect::<Result<Vec<f64>>>()?;
    let identification = AcousticIdentification {
        q_points: &grid.q_points,
        eigenvectors: &grid.eigenvectors,
        masses: &masses,
    };
    let thermodynamics =
        phonon_thermodynamics_with(&grid.frequencies_cm, None, Some(identification), options)?;
    for line in &thermodynamics.warnings {
        log.warn(line.clone());
    }
    log.say(String::new());
    log.say(format!(
        "Harmonic phonon thermodynamics per primitive cell ({}x{}x{} torus, {} of {} modes \
         used)",
        replication[0],
        replication[1],
        replication[2],
        thermodynamics.modes_used,
        thermodynamics.modes_total
    ));
    log.say(format!(
        "  zero-point energy: {:.9} Eh ({:.4} kcal/mol)",
        thermodynamics.zero_point_energy,
        thermodynamics.zero_point_energy * 627.509_474_06
    ));
    log.say("  T (K)        F_vib (Eh)      U_vib (Eh)     S (Eh/K)     C_v (Eh/K)".to_string());
    for (index, temperature) in thermodynamics.temperatures.iter().enumerate() {
        log.say(format!(
            "  {temperature:8.2}  {:14.9}  {:14.9}  {:11.4e}  {:11.4e}",
            thermodynamics.free_energy[index],
            thermodynamics.internal_energy[index],
            thermodynamics.entropy[index],
            thermodynamics.heat_capacity[index]
        ));
    }

    let dos = match dos_options {
        None => None,
        Some(dos_options) => {
            let dos = phonon_dos(
                &grid.frequencies_cm,
                None,
                dos_options.bins,
                dos_options.smearing_cm,
            )?;
            for line in &dos.warnings {
                log.warn(line.clone());
            }
            log.say(format!(
                "  phonon DOS: {} bins, {:.2} cm^-1 Gaussian, integral {:.6} vs {:.6} branches",
                dos.frequencies_cm.len(),
                dos.smearing_cm,
                dos.integral,
                dos.branches
            ));
            // The two sums run over DIFFERENT sets, and the reader must be
            // told (an audit): the DOS histograms every branch,
            // acoustic and imaginary ones included — it is the spectrum —
            // while the table above excluded the Γ acoustic modes and any
            // imaginary ones. Weight below zero in the DOS is exactly the
            // thing the table refused to integrate.
            let excluded =
                thermodynamics.acoustic_excluded + thermodynamics.imaginary_excluded.len();
            if excluded > 0 {
                log.say(format!(
                    "  NOTE: the DOS includes all {} branches per q point; the table above \
                     excluded {excluded} of them ({} acoustic, {} imaginary) — the two are not \
                     sums over the same set",
                    dos.branches.round() as usize,
                    thermodynamics.acoustic_excluded,
                    thermodynamics.imaginary_excluded.len()
                ));
            }
            Some(dos)
        }
    };

    let (messages, warnings) = log.into_parts();
    Ok(PhononThermoReport {
        replication,
        converged: grid.converged,
        q_points: grid.q_points,
        frequencies_cm: grid.frequencies_cm,
        thermodynamics,
        dos,
        messages,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One Einstein oscillator per cell, so every function has a closed form
    /// to be checked against — and the check is at a temperature where none
    /// of the limits are doing the work.
    fn einstein(frequency_cm: f64) -> Vec<Vec<f64>> {
        vec![vec![frequency_cm]]
    }

    fn options(temperatures: Vec<f64>) -> ThermoOptions {
        ThermoOptions {
            temperatures,
            ..ThermoOptions::default()
        }
    }

    #[test]
    fn soft_modes_off_gamma_keep_their_sign_and_weight() {
        let eigen: Vec<Vec<[f64; 2]>> = (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| [if i == j { 1.0 } else { 0.0 }, 0.0])
                    .collect()
            })
            .collect();
        let eigenvectors = [eigen.clone(), eigen];
        let q_points = [[0.; 3], [0.5, 0., 0.]];
        let masses = [1.0];
        let identity = || {
            Some(AcousticIdentification {
                q_points: &q_points,
                eigenvectors: &eigenvectors,
                masses: &masses,
            })
        };
        let mut opts = options(vec![300.0]);
        opts.acoustic_floor_cm = 1.0;
        let mut w = vec![vec![0.; 3], vec![-0.5, 100., 200.]];
        assert!(phonon_thermodynamics_with(&w, None, identity(), &opts).is_err());
        opts.imaginary = ImaginaryModePolicy::Exclude;
        let report = phonon_thermodynamics_with(&w, None, identity(), &opts).unwrap();
        assert_eq!(report.imaginary_excluded, vec![-0.5]);
        assert_eq!(report.acoustic_excluded, 3);
        w[1][0] = 0.5;
        let positive = phonon_thermodynamics_with(&w, None, identity(), &opts).unwrap();
        assert_eq!(positive.modes_used, 3);
        let mut ref_opts = opts;
        ref_opts.acoustic_floor_cm = 0.0;
        let reference = phonon_thermodynamics(&w[1..], None, &ref_opts).unwrap();
        for (a, b) in [
            (positive.free_energy[0], reference.free_energy[0]),
            (positive.entropy[0], reference.entropy[0]),
            (positive.heat_capacity[0], reference.heat_capacity[0]),
        ] {
            assert!((a - 0.5 * b).abs() < 1e-15);
        }
    }

    #[test]
    fn weighted_heat_capacity_matches_internal_energy_derivative() {
        let frequencies = vec![vec![0., 0., 100.], vec![100.; 3]];
        for weights in [[0.75, 0.25], [0.5, 0.5]] {
            let report = phonon_thermodynamics(
                &frequencies,
                Some(&weights),
                &options(vec![299.99, 300., 300.01, 1e6]),
            )
            .unwrap();
            let kb = crate::scf::KT_PER_KELVIN;
            let expected = weights[0] + 3. * weights[1];
            assert_eq!(report.weighted_modes_used, expected);
            assert!((report.classical_heat_capacity(2) / kb - expected).abs() < 1e-14);
            assert!((report.heat_capacity[3] / kb - expected).abs() < 1e-8);
            let slope = (report.internal_energy[2] - report.internal_energy[0]) / 0.02;
            assert!((slope - report.heat_capacity[1]).abs() < 1e-13);
        }
    }

    #[test]
    fn finite_positive_soft_modes_have_a_finite_classical_free_energy() {
        let kt = 300.0 * crate::scf::KT_PER_KELVIN;
        let mut opts = options(vec![300.0]);
        opts.acoustic_floor_cm = 0.0;
        for frequency in [2.0_f64.powi(-55) * kt * HARTREE_TO_CM, f64::from_bits(1)] {
            let thermo=phonon_thermodynamics(&einstein(frequency),None,&opts).unwrap();
            let classical=kt*(frequency.ln()-HARTREE_TO_CM.ln()-kt.ln());
            assert!((thermo.free_energy[0]-classical).abs()<3e-15);
        }
    }

    #[test]
    fn oscillator_entropy_survives_cold_and_classical_limits() {
        let kb = crate::scf::KT_PER_KELVIN;
        let r = phonon_thermodynamics(&einstein(1000.0), None, &options(vec![1e-320, 30., 1e20]))
            .unwrap();
        assert_eq!(r.heat_capacity[0], 0.);
        assert_eq!(r.entropy[0], 0.);
        let x = 1000. / HARTREE_TO_CM / (30. * kb);
        let predicted = kb * (x + 1.0) * (-x).exp();
        assert!((r.entropy[1] / predicted - 1.0).abs() < 1e-13);
        let x = 1000. / HARTREE_TO_CM / (1e20 * kb);
        assert!((r.entropy[2] / kb - (1.0 - x.ln())).abs() < 1e-12);
        assert!((r.free_energy[2] / (kb * 1e20) - x.ln()).abs() < 1e-12);
    }

    #[test]
    fn the_single_oscillator_matches_its_closed_form() {
        let omega = 1000.0;
        let options = ThermoOptions {
            temperatures: vec![300.0],
            ..ThermoOptions::default()
        };
        let thermo = phonon_thermodynamics(&einstein(omega), None, &options).expect("thermo");
        let energy = omega / HARTREE_TO_CM;
        let kt = crate::scf::KT_PER_KELVIN * 300.0;
        let x: f64 = energy / kt;
        let expected_f = 0.5 * energy + kt * (1.0 - (-x).exp()).ln();
        let expected_u = energy * (0.5 + 1.0 / (x.exp() - 1.0));
        assert!(
            (thermo.free_energy[0] - expected_f).abs() < 1.0e-15,
            "F {} vs {expected_f}",
            thermo.free_energy[0]
        );
        assert!(
            (thermo.internal_energy[0] - expected_u).abs() < 1.0e-15,
            "U {} vs {expected_u}",
            thermo.internal_energy[0]
        );
        assert!((thermo.zero_point_energy - 0.5 * energy).abs() < 1.0e-18);
        // S = (U − F)/T, so the residual below is the identity, not the
        // definition — see the dedicated test for the −∂F/∂T route.
        assert!((thermo.entropy[0] * 300.0 - (expected_u - expected_f)).abs() < 1.0e-15);
    }

    /// `S = −∂F/∂T`. `S` is computed as `(U − F)/T`, and `F` and `U` are
    /// independent closed forms, so differentiating `F` numerically is a
    /// genuine second route onto the same number — this catches a wrong Bose
    /// factor in `U`, which the closed-form test above would share.
    #[test]
    fn the_entropy_is_minus_the_temperature_derivative_of_the_free_energy() {
        let spectrum = vec![vec![250.0, 800.0, 1600.0, 3200.0]];
        let t = 400.0;
        let h = 0.5;
        let options = |temps: Vec<f64>| ThermoOptions {
            temperatures: temps,
            ..ThermoOptions::default()
        };
        let at = |temps: Vec<f64>| {
            phonon_thermodynamics(&spectrum, None, &options(temps))
                .expect("thermo")
                .free_energy
        };
        let plus = at(vec![t + h])[0];
        let minus = at(vec![t - h])[0];
        let derivative = -(plus - minus) / (2.0 * h);
        let entropy = phonon_thermodynamics(&spectrum, None, &options(vec![t]))
            .expect("thermo")
            .entropy[0];
        assert!(
            (derivative - entropy).abs() < 1.0e-6 * entropy.abs(),
            "−dF/dT = {derivative:.12e} vs S = {entropy:.12e}"
        );
        assert!(entropy > 0.0, "the entropy of a real spectrum is positive");
    }

    /// The two limits that make the table a thermodynamic one: Dulong–Petit
    /// at high `T` and the third law at low `T`.
    ///
    /// The high-`T` end is asserted against the leading APPROACH
    /// `C_v/(N k_B) = 1 − ⟨x²⟩/12 + O(x⁴)` rather than against the bare
    /// limit, because at any finite temperature the difference is physical:
    /// at `T = 10⁵ K` it is 6e-6 relative, which a naive "equals `3Nk_B`"
    /// assert would either fail on or hide behind a tolerance loose enough to
    /// accept a wrong `k_B`. Checking the approach pins the constant AND the
    /// shape.
    #[test]
    fn the_heat_capacity_reaches_both_limits() {
        let spectrum = vec![vec![200.0, 400.0, 600.0]];
        let hot = 1.0e5;
        let options = ThermoOptions {
            temperatures: vec![1.0, hot],
            ..ThermoOptions::default()
        };
        let thermo = phonon_thermodynamics(&spectrum, None, &options).expect("thermo");
        let classical = thermo.classical_heat_capacity(1);
        let kt = crate::scf::KT_PER_KELVIN * hot;
        let correction: f64 = spectrum[0]
            .iter()
            .map(|omega| {
                let x = (omega / HARTREE_TO_CM) / kt;
                x * x / 12.0
            })
            .sum::<f64>()
            / spectrum[0].len() as f64;
        let predicted = classical * (1.0 - correction);
        assert!(
            correction > 1.0e-6,
            "the fixture is so hot that the leading correction ({correction:.3e}) is below \
             the assert tolerance — the test would then pass on any constant"
        );
        assert!(
            (thermo.heat_capacity[1] - predicted).abs() < 1.0e-9 * classical,
            "classical approach: {} vs 3Nk_B(1 − <x²>/12) = {predicted} (3Nk_B = {classical})",
            thermo.heat_capacity[1]
        );
        assert!(
            thermo.heat_capacity[0] < 1.0e-12 * classical,
            "third law: C_v({} K) = {}",
            thermo.temperatures[0],
            thermo.heat_capacity[0]
        );
        assert!(
            thermo.entropy[0] < 1.0e-12 * classical,
            "third law: S({} K) = {}",
            thermo.temperatures[0],
            thermo.entropy[0]
        );
    }

    /// `F(0) = ZPE` exactly, and `T = 0` does not divide by zero.
    #[test]
    fn the_zero_temperature_free_energy_is_the_zero_point_energy() {
        let spectrum = vec![vec![100.0, 900.0]];
        let options = ThermoOptions {
            temperatures: vec![0.0],
            ..ThermoOptions::default()
        };
        let thermo = phonon_thermodynamics(&spectrum, None, &options).expect("thermo");
        assert_eq!(thermo.free_energy[0], thermo.zero_point_energy);
        assert_eq!(thermo.internal_energy[0], thermo.zero_point_energy);
        assert_eq!(thermo.entropy[0], 0.0);
        assert_eq!(thermo.heat_capacity[0], 0.0);
    }

    /// An imaginary mode is REFUSED by default, and the Exclude policy names
    /// it. The default matters more than the option: a soft mode is the case
    /// this gets run on.
    #[test]
    fn an_imaginary_mode_is_refused_unless_exclusion_is_asked_for() {
        let spectrum = vec![vec![-120.0, 500.0, 900.0]];
        let refused = phonon_thermodynamics(&spectrum, None, &ThermoOptions::default());
        let message = refused.expect_err("must refuse").to_string();
        assert!(message.contains("imaginary mode"), "{message}");
        let thermo = phonon_thermodynamics(
            &spectrum,
            None,
            &ThermoOptions {
                imaginary: ImaginaryModePolicy::Exclude,
                ..ThermoOptions::default()
            },
        )
        .expect("exclusion is allowed when asked for");
        assert_eq!(thermo.imaginary_excluded, vec![-120.0]);
        assert_eq!(thermo.modes_used, 2);
        assert!(
            thermo.warnings.iter().any(|line| line.contains("-120.000")),
            "the excluded frequency must be named: {:?}",
            thermo.warnings
        );
    }

    /// The Γ acoustic modes are exact zeros and must not reach `ln(1 − e^0)`.
    #[test]
    fn exact_zero_modes_are_excluded_and_counted() {
        let spectrum = vec![vec![0.0, 0.0, 0.0, 700.0, 700.0, 1400.0]];
        let options = ThermoOptions {
            temperatures: vec![300.0],
            ..ThermoOptions::default()
        };
        let thermo = phonon_thermodynamics(&spectrum, None, &options).expect("thermo");
        assert_eq!(thermo.acoustic_excluded, 3);
        assert_eq!(thermo.modes_used, 3);
        assert_eq!(thermo.modes_total, 6);
        assert!(thermo.free_energy[0].is_finite());
        assert!(
            thermo
                .warnings
                .iter()
                .any(|line| line.contains("acoustic / rigid-body")),
            "{:?}",
            thermo.warnings
        );
    }

    /// The DOS integrates to the number of branches per cell — the one gate
    /// a broadened histogram has.
    #[test]
    fn the_density_of_states_integrates_to_the_branch_count() {
        let spectrum = vec![
            vec![120.0, 340.0, 900.0, 1500.0],
            vec![150.0, 360.0, 950.0, 1550.0],
        ];
        let dos = phonon_dos(&spectrum, None, 4001, 10.0).expect("dos");
        assert!((dos.branches - 4.0).abs() < 1.0e-12);
        assert!(
            (dos.integral - 4.0).abs() < 1.0e-4,
            "the DOS integrates to {}",
            dos.integral
        );
        assert!(dos.warnings.is_empty(), "{:?}", dos.warnings);
        // Non-vacuity: the DOS has to actually have structure, or the
        // integral would be satisfied by any smooth bump.
        let peak = dos.density.iter().copied().fold(0.0f64, f64::max);
        assert!(peak > 1.0e-3, "the DOS is flat: peak {peak:.3e}");
    }

    /// Imaginary weight appears at NEGATIVE frequency rather than folded.
    #[test]
    fn the_density_of_states_shows_imaginary_modes_below_zero() {
        let spectrum = vec![vec![-200.0, 600.0]];
        let dos = phonon_dos(&spectrum, None, 2001, 8.0).expect("dos");
        let negative_weight: f64 = dos
            .frequencies_cm
            .iter()
            .zip(dos.density.iter())
            .filter(|(frequency, _)| **frequency < 0.0)
            .map(|(_, value)| *value)
            .sum();
        assert!(
            negative_weight > 0.0,
            "an imaginary mode must leave weight below zero"
        );
    }

    /// The Γ acoustic branches are found by PROJECTION, not by magnitude.
    ///
    /// The fixture is built so the two routes disagree: the three rigid
    /// translations are given LARGE frequencies (900–1100 cm⁻¹) and the three
    /// genuine vibrations SMALL ones (40–60 cm⁻¹), and they are interleaved
    /// in the mode order. A magnitude cut removes exactly the wrong three (or
    /// nothing); the projection removes the right three. This is the whole
    /// reason `AcousticIdentification` exists — on the real H2 `[2,1,1]`
    /// fixture the ASR leaves an acoustic branch at −43.9 cm⁻¹, which no
    /// defensible cut can catch without also catching soft modes.
    #[test]
    fn the_gamma_acoustic_branches_are_selected_by_projection_not_by_magnitude() {
        // Two atoms with DIFFERENT masses, so the translation vectors are not
        // uniform and a "√m" that was left out would fail the capture check.
        let masses = [1.008_f64, 15.999];
        let scale: f64 = masses.iter().sum::<f64>().sqrt();
        let translations: Vec<Vec<[f64; 2]>> = (0..3)
            .map(|axis| {
                (0..6)
                    .map(|component| {
                        if component % 3 == axis {
                            [masses[component / 3].sqrt() / scale, 0.0]
                        } else {
                            [0.0, 0.0]
                        }
                    })
                    .collect()
            })
            .collect();
        // The orthogonal complement: the same pattern with the mass ratio
        // inverted, which is the relative (optical) motion along each axis.
        let optical: Vec<Vec<[f64; 2]>> = (0..3)
            .map(|axis| {
                let mut vector = vec![[0.0, 0.0]; 6];
                vector[axis] = [masses[1].sqrt() / scale, 0.0];
                vector[3 + axis] = [-masses[0].sqrt() / scale, 0.0];
                vector
            })
            .collect();
        // Interleaved, with the translations carrying the LARGE frequencies.
        let modes = vec![
            optical[0].clone(),
            translations[0].clone(),
            optical[1].clone(),
            translations[1].clone(),
            optical[2].clone(),
            translations[2].clone(),
        ];
        let spectrum = vec![vec![40.0, 900.0, 50.0, 1000.0, 60.0, 1100.0]];
        let eigenvectors = vec![modes];
        let q_points = [[0.0, 0.0, 0.0]];
        let identification = AcousticIdentification {
            q_points: &q_points,
            eigenvectors: &eigenvectors,
            masses: &masses,
        };
        let options = ThermoOptions {
            temperatures: vec![300.0],
            ..ThermoOptions::default()
        };
        let thermo = phonon_thermodynamics_with(&spectrum, None, Some(identification), &options)
            .expect("thermo");
        assert_eq!(thermo.acoustic_excluded, 3);
        assert_eq!(thermo.modes_used, 3);
        // The surviving modes are the SMALL ones — i.e. the projection kept
        // what a magnitude cut would have thrown away.
        let expected: f64 = [40.0_f64, 50.0, 60.0]
            .iter()
            .map(|omega| 0.5 * omega / HARTREE_TO_CM)
            .sum();
        assert!(
            (thermo.zero_point_energy - expected).abs() < 1.0e-15,
            "ZPE {} vs the three low modes {expected}",
            thermo.zero_point_energy
        );
        assert!(
            !thermo
                .warnings
                .iter()
                .any(|line| line.contains("MIXED into the optical")),
            "the fixture is exactly separable, so nothing should be reported as mixed: {:?}",
            thermo.warnings
        );
        assert!(
            thermo
                .warnings
                .iter()
                .any(|line| line.contains("by PROJECTION")),
            "the report must say how the branches were identified: {:?}",
            thermo.warnings
        );
    }

    /// Away from Γ nothing is removed: the low branches there are ordinary
    /// vibrations and belong in the sums. Removing three modes per q point
    /// would silently discard a quarter of a `[2,1,1]` spectrum.
    #[test]
    fn only_reciprocal_lattice_points_lose_their_acoustic_branches() {
        let masses = [1.008_f64, 1.008];
        let unit = vec![
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ];
        let modes: Vec<Vec<[f64; 2]>> = (0..6)
            .map(|index| {
                let mut vector = vec![[0.0, 0.0]; 6];
                vector[index] = [1.0, 0.0];
                vector
            })
            .collect();
        let _ = unit;
        let spectrum = vec![vec![100.0; 6], vec![200.0; 6]];
        let eigenvectors = vec![modes.clone(), modes];
        let q_points = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]];
        let identification = AcousticIdentification {
            q_points: &q_points,
            eigenvectors: &eigenvectors,
            masses: &masses,
        };
        let thermo = phonon_thermodynamics_with(
            &spectrum,
            None,
            Some(identification),
            &ThermoOptions {
                temperatures: vec![300.0],
                ..ThermoOptions::default()
            },
        )
        .expect("thermo");
        assert_eq!(
            thermo.acoustic_excluded, 3,
            "only the Γ point may lose branches"
        );
        assert_eq!(thermo.modes_used, 9);
    }

    /// Non-uniform weights are validated rather than trusted.
    #[test]
    fn weights_must_be_positive_and_sum_to_one() {
        let spectrum = vec![vec![100.0], vec![200.0]];
        assert!(
            phonon_thermodynamics(&spectrum, Some(&[0.5, 0.5]), &ThermoOptions::default()).is_ok()
        );
        assert!(
            phonon_thermodynamics(&spectrum, Some(&[0.5, 0.4]), &ThermoOptions::default()).is_err()
        );
        assert!(
            phonon_thermodynamics(&spectrum, Some(&[1.5, -0.5]), &ThermoOptions::default())
                .is_err()
        );
        assert!(phonon_thermodynamics(&spectrum, Some(&[1.0]), &ThermoOptions::default()).is_err());
    }
}
