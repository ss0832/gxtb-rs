// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Thermal electric-dipole absorption on two harmonic vibrational surfaces.
//!
//! The linear transition moment follows G. Herzberg and E. Teller, *Z. Phys.
//! Chem.* **21B**, 410–446 (1933), [DOI](https://doi.org/10.1515/zpch-1933-2136).
//! The joint harmonic generating function follows E. V. Doktorov, I. A.
//! Malkin and V. I. Man'ko, *J. Mol. Spectrosc.* **64**, 302–326 (1977),
//! [DOI](https://doi.org/10.1016/0022-2852(77)90269-7). The signed coordinate
//! insertion is obtained by differentiating this project's Gaussian in its
//! stated ground-normal-mode coordinates. See `docs/vibronic-absorption.md`
//! for the single-state condition, units and independent real-space checks.

use std::collections::BTreeMap;

use super::{
    DuschinskyTransform, OccupationSpace, OscillatorGaussian, check_mode_overlap,
    oscillator_gaussian, validate_transform_components,
};
use crate::anharmonic::vpt2::HARTREE_TO_CM;
use crate::error::{GxtbError, Result};

/// Initial and final occupation truncations and absolute 0–0 wavenumber.
#[derive(Clone, Debug)]
pub struct VibronicAbsorptionOptions {
    pub origin_cm: f64,
    pub temperature_kelvin: f64,
    pub initial_quanta_per_mode: usize,
    pub initial_total_quanta: usize,
    pub final_quanta_per_mode: usize,
    pub final_total_quanta: usize,
}

impl VibronicAbsorptionOptions {
    fn validate(&self) -> Result<()> {
        if !(self.origin_cm > 0.0 && self.origin_cm.is_finite()) {
            return Err(GxtbError::InvalidInput(
                "vibronic absorption requires a positive finite absolute 0-0 wavenumber in cm^-1"
                    .into(),
            ));
        }
        if !(self.temperature_kelvin >= 0.0 && self.temperature_kelvin.is_finite()) {
            return Err(GxtbError::InvalidInput(
                "vibronic absorption requires a finite nonnegative temperature in kelvin".into(),
            ));
        }
        for (per_mode, total) in [
            (self.initial_quanta_per_mode, self.initial_total_quanta),
            (self.final_quanta_per_mode, self.final_total_quanta),
        ] {
            if per_mode.min(total) > usize::from(u8::MAX) {
                return Err(GxtbError::InvalidInput(
                    "vibronic occupations support at most 255 quanta in one mode".into(),
                ));
            }
        }
        Ok(())
    }

    /// A vibrational ground-state population and up to six total final quanta.
    pub fn new(origin_cm: f64) -> Self {
        Self {
            origin_cm,
            temperature_kelvin: 0.0,
            initial_quanta_per_mode: 4,
            initial_total_quanta: 6,
            final_quanta_per_mode: 4,
            final_total_quanta: 6,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VibronicAbsorptionLine {
    pub initial_quanta: Vec<u8>,
    pub final_quanta: Vec<u8>,
    pub wavenumber_cm: f64,
    pub thermal_population: f64,
    /// Signed overlap of the ground- and excited-surface vibrational states.
    pub overlap: f64,
    /// Condon and linear Herzberg–Teller amplitudes added coherently, in e·bohr.
    pub transition_dipole_au: [f64; 3],
    /// Isotropically averaged, before thermal weighting.
    pub oscillator_strength: f64,
    /// Population-weighted integral of the cross section over wavenumber, cm/molecule.
    pub integrated_cross_section_cm: f64,
}

#[derive(Clone, Debug)]
pub struct VibronicAbsorptionSpectrum {
    pub lines: Vec<VibronicAbsorptionLine>,
    /// Population of the retained initial states using the full harmonic partition function.
    pub retained_population: f64,
    /// Sum of population times squared overlap over all retained initial and final states.
    pub captured_overlap_probability: f64,
}

/// Electronic transition moment and optional analytic gradients in the very
/// same ground normal-mode basis used to construct the Duschinsky transform.
#[derive(Clone, Debug)]
pub struct VibronicDipoleSurface {
    pub dipole_au: [f64; 3],
    pub derivatives_au_per_q: Option<Vec<[f64; 3]>>,
    pub converged: bool,
    pub max_residual: Option<f64>,
    pub warnings: Vec<String>,
}

/// A molecular absorption band, including the electronic and vibrational convergence verdict.
#[derive(Clone, Debug)]
pub struct MolecularVibronicAbsorption {
    pub spectrum: VibronicAbsorptionSpectrum,
    pub dipole: VibronicDipoleSurface,
    pub transform: DuschinskyTransform,
    pub zero_point_difference_cm: f64,
    pub converged: bool,
    pub max_residual: f64,
    pub warnings: Vec<String>,
}

/// Electronic and harmonic inputs for a band between two specified geometries.
/// The roots are zero-based on their respective surfaces. The origin in
/// `options` is a supplied absolute 0–0 wavenumber, including the zero-point shift.
#[allow(clippy::too_many_arguments)]
pub fn molecular_vibronic_absorption(
    calculator: &crate::GxtbCalculator,
    ground: &crate::Molecule,
    excited: &crate::Molecule,
    scf: &crate::GeneratedScfOptions,
    td: &crate::TdOptions,
    ground_root: usize,
    excited_root: usize,
    minimum_frequency_cm: f64,
    herzberg_teller: bool,
    options: &VibronicAbsorptionOptions,
) -> Result<MolecularVibronicAbsorption> {
    options.validate()?;
    let ground_hessian = crate::hessian::analytic_hessian_report(calculator, ground, scf)?;
    let excited_hessian = crate::response::excited_hessian::excited_state_hessian(
        calculator,
        excited,
        scf,
        td,
        excited_root,
        &Default::default(),
    )?;
    let (transform, zero_point_difference_cm, reference) =
        super::duschinsky_transform_with_reference_in_field(
            ground,
            &ground_hessian.cartesian,
            excited,
            &excited_hessian.total_hessian,
            minimum_frequency_cm,
            scf.electric_field,
        )?;
    let dipole = molecular_transition_dipole_surface(
        calculator,
        ground,
        scf,
        td,
        ground_root,
        &reference,
        None,
        herzberg_teller,
    )?;
    let spectrum = vibronic_absorption_spectrum(
        &transform,
        dipole.dipole_au,
        dipole.derivatives_au_per_q.as_deref(),
        options,
    )?;
    let mut warnings = ground_hessian.warnings;
    warnings.extend(excited_hessian.warnings);
    warnings.extend(dipole.warnings.iter().cloned());
    Ok(MolecularVibronicAbsorption {
        spectrum,
        transform,
        zero_point_difference_cm,
        converged: ground_hessian.converged && excited_hessian.converged && dipole.converged,
        max_residual: ground_hessian
            .max_cg_residual
            .max(excited_hessian.max_residual)
            .max(dipole.max_residual.unwrap_or(0.0)),
        warnings,
        dipole,
    })
}

/// Build the optical surface at the ground equilibrium. A previously solved
/// transition dipole suffices at Condon order. The linear Herzberg–Teller
/// term uses the signed dipole and its derivative from the same TDA root.
#[allow(clippy::too_many_arguments)]
pub fn molecular_transition_dipole_surface(
    calculator: &crate::GxtbCalculator,
    ground: &crate::Molecule,
    scf: &crate::GeneratedScfOptions,
    td: &crate::TdOptions,
    ground_root: usize,
    reference: &crate::anharmonic::HarmonicReference,
    cached_dipole: Option<[f64; 3]>,
    herzberg_teller: bool,
) -> Result<VibronicDipoleSurface> {
    if herzberg_teller {
        let ncart = 3 * ground.len();
        if reference.inverse_sqrt_mass.len() != ncart
            || reference.modes.len() != reference.frequencies_cm.len()
            || reference.modes.iter().any(|row| row.len() != ncart)
        {
            return Err(GxtbError::InvalidInput(format!(
                "Herzberg-Teller projection requires {ncart} Cartesian components in each normal mode and mass vector and one frequency per mode"
            )));
        }
        let result = crate::response::excited_hessian::transition_dipole_derivatives(
            calculator,
            ground,
            scf,
            td,
            ground_root,
            &Default::default(),
        )?;
        let derivatives = (0..reference.modes.len())
            .map(|mode| {
                let pattern = crate::anharmonic::mode_pattern(reference, mode);
                std::array::from_fn(|axis| {
                    pattern
                        .iter()
                        .flatten()
                        .zip(&result.dipole_gradient)
                        .map(|(d, mu)| d * mu[axis])
                        .sum()
                })
            })
            .collect();
        return Ok(VibronicDipoleSurface {
            dipole_au: result.transition_dipole,
            derivatives_au_per_q: Some(derivatives),
            converged: result.converged,
            max_residual: Some(result.max_residual),
            warnings: result.warnings,
        });
    }
    let (dipole, max_residual) = if let Some(dipole) = cached_dipole {
        (dipole, None)
    } else {
        let spectrum = crate::response::excitations(calculator, ground, scf, td)?;
        let root=spectrum.states.get(ground_root).ok_or_else(||GxtbError::InvalidInput(
            format!("vibronic absorption: root {ground_root} is outside the solved ground-geometry spectrum")))?;
        (root.transition_dipole, Some(spectrum.max_residual))
    };
    Ok(VibronicDipoleSurface {
        dipole_au: dipole,
        derivatives_au_per_q: None,
        converged: true,
        max_residual,
        warnings: Vec::new(),
    })
}

impl VibronicAbsorptionSpectrum {
    /// Absorption cross section in cm²/molecule on a wavenumber grid in cm⁻¹.
    /// The unit-area Gaussian has standard deviation `broadening_cm` in cm⁻¹.
    pub fn cross_section_cm2(&self, grid_cm: &[f64], broadening_cm: f64) -> Result<Vec<f64>> {
        if !(broadening_cm > 0.0 && broadening_cm.is_finite())
            || grid_cm.iter().any(|w| !w.is_finite())
        {
            return Err(GxtbError::InvalidInput("vibronic cross section needs a finite wavenumber grid and a positive finite Gaussian width in cm^-1".into()));
        }
        let normalization = std::f64::consts::TAU.sqrt() * broadening_cm;
        Ok(grid_cm
            .iter()
            .map(|w| {
                self.lines
                    .iter()
                    .map(|line| {
                        let z = (w - line.wavenumber_cm) / broadening_cm;
                        line.integrated_cross_section_cm * (-0.5 * z * z).exp() / normalization
                    })
                    .sum()
            })
            .collect())
    }
}

/// The normalized joint Hermite generating function has exponent
/// `l·t + tᵀCt/2`, with initial-state generators followed by final-state generators.
fn joint_generator(gaussian: &OscillatorGaussian) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = gaussian.linear.len();
    let mut linear = vec![0.0; 2 * n];
    let mut quadratic = vec![vec![0.0; 2 * n]; 2 * n];
    for i in 0..n {
        linear[n + i] = gaussian.linear[i];
        linear[i] = std::f64::consts::SQRT_2 * gaussian.displacement[i]
            + gaussian.rotation[i]
                .iter()
                .zip(&gaussian.linear)
                .map(|(a, b)| a * b)
                .sum::<f64>();
        for j in 0..n {
            quadratic[n + i][n + j] = gaussian.quadratic[i][j];
            let cross = gaussian.rotation[i][j]
                + (0..n)
                    .map(|k| gaussian.rotation[i][k] * gaussian.quadratic[k][j])
                    .sum::<f64>();
            quadratic[i][n + j] = cross;
            quadratic[n + j][i] = cross;
        }
    }
    for i in 0..n {
        for j in 0..n {
            quadratic[i][j] = (0..n)
                .map(|k| quadratic[i][n + k] * gaussian.rotation[j][k])
                .sum::<f64>()
                - f64::from(i == j);
        }
    }
    (linear, quadratic)
}

fn vibrational_energy(state: &[u8], frequencies: &[f64]) -> f64 {
    state
        .iter()
        .zip(frequencies)
        .map(|(&q, &w)| f64::from(q) * w)
        .sum()
}

/// Electric-dipole absorption with an optional first-order transition moment.
/// The supplied dipole is in e·bohr at the ground equilibrium. Its derivative
/// rows follow the retained ground modes, per mass-weighted Q in sqrt(amu)·bohr.
/// The electronic ground state is populated, with harmonic vibrational Boltzmann weights.
pub fn vibronic_absorption_spectrum(
    transform: &DuschinskyTransform,
    transition_dipole_au: [f64; 3],
    dipole_derivatives_au_per_q: Option<&[[f64; 3]]>,
    options: &VibronicAbsorptionOptions,
) -> Result<VibronicAbsorptionSpectrum> {
    validate_transform_components(transform)?;
    let n = transform.ground_frequencies_cm.len();
    options.validate()?;
    if transition_dipole_au.iter().any(|x| !x.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "vibronic absorption requires finite transition dipole components".into(),
        ));
    }
    if let Some(derivatives) = dipole_derivatives_au_per_q {
        if derivatives.len() != n {
            return Err(GxtbError::DimensionMismatch {
                context: "Herzberg-Teller derivatives".into(),
                expected: format!("{n} ground-mode rows"),
                actual: format!("{} rows", derivatives.len()),
            });
        }
        if derivatives.iter().flatten().any(|x| !x.is_finite()) {
            return Err(GxtbError::InvalidInput(
                "Herzberg-Teller derivatives must be finite".into(),
            ));
        }
    }
    let initial_total = if options.temperature_kelvin == 0.0 {
        0
    } else {
        options.initial_total_quanta
    };
    let initial_space = OccupationSpace::new(n, options.initial_quanta_per_mode, initial_total)?;
    let final_space = OccupationSpace::new(
        n,
        options.final_quanta_per_mode,
        options.final_total_quanta,
    )?;
    check_mode_overlap(&transform.rotation)?;
    let gaussian = oscillator_gaussian(transform)?;
    let (linear, quadratic) = joint_generator(&gaussian);
    let initial = initial_space.enumerate();
    let final_states = final_space.enumerate();
    // k_B/(h c) in cm^-1/K, from the exact SI definitions.
    const KELVIN_TO_WAVENUMBER: f64 = 1.380_649e-23 / (6.626_070_15e-34 * 29_979_245_800.0);
    let thermal_energy_cm = options.temperature_kelvin * KELVIN_TO_WAVENUMBER;
    let ground_probability = if thermal_energy_cm == 0.0 {
        1.0
    } else {
        transform
            .ground_frequencies_cm
            .iter()
            .map(|w| -(-w / thermal_energy_cm).exp_m1())
            .product()
    };
    // Integration over wavenumber gives pi times the classical electron radius times f.
    const CLASSICAL_ELECTRON_RADIUS_CM: f64 = 2.817_940_320_5e-13;
    let mut lines = Vec::new();
    let mut retained_population = 0.0;
    let mut captured_overlap_probability = 0.0;
    let mut overlaps: BTreeMap<Vec<u8>, f64> = BTreeMap::new();
    for ground in initial {
        let eg = vibrational_energy(&ground, &transform.ground_frequencies_cm);
        let population = if thermal_energy_cm == 0.0 {
            1.0
        } else {
            ground_probability * (-eg / thermal_energy_cm).exp()
        };
        retained_population += population;
        for excited in &final_states {
            let mut index = ground.clone();
            index.extend(excited);
            let overlap = if let Some(k) = index.iter().position(|&q| q != 0) {
                let norm = f64::from(index[k]).sqrt();
                index[k] -= 1;
                let mut value = linear[k] * overlaps[&index];
                for j in 0..2 * n {
                    let count = index[j];
                    if count > 0 {
                        index[j] -= 1;
                        value += quadratic[k][j] * f64::from(count).sqrt() * overlaps[&index];
                        index[j] += 1;
                    }
                }
                index[k] += 1;
                value / norm
            } else {
                gaussian.vacuum
            };
            let mut dipole = transition_dipole_au.map(|mu| mu * overlap);
            if let Some(gradient) = dipole_derivatives_au_per_q {
                // Insert the ground dimensionless coordinate in the same Gaussian integral.
                for i in 0..n {
                    let mut coordinate = linear[i] * overlap;
                    for j in 0..2 * n {
                        let count = index[j];
                        if count > 0 {
                            index[j] -= 1;
                            coordinate += (quadratic[i][j] + f64::from(i == j))
                                * f64::from(count).sqrt()
                                * overlaps[&index];
                            index[j] += 1;
                        }
                    }
                    let q = coordinate / (std::f64::consts::SQRT_2 * gaussian.ground_scale[i]);
                    for axis in 0..3 {
                        dipole[axis] += q * gradient[i][axis];
                    }
                }
            }
            overlaps.insert(index, overlap);
            captured_overlap_probability += population * overlap * overlap;
            let wavenumber_cm = options.origin_cm
                + vibrational_energy(excited, &transform.excited_frequencies_cm)
                - eg;
            if wavenumber_cm > 0.0 {
                let oscillator_strength = 2.0 / 3.0 * wavenumber_cm / HARTREE_TO_CM
                    * dipole.iter().map(|mu| mu * mu).sum::<f64>();
                lines.push(VibronicAbsorptionLine {
                    initial_quanta: ground.clone(),
                    final_quanta: excited.clone(),
                    wavenumber_cm,
                    thermal_population: population,
                    overlap,
                    transition_dipole_au: dipole,
                    oscillator_strength,
                    integrated_cross_section_cm: std::f64::consts::PI
                        * CLASSICAL_ELECTRON_RADIUS_CM
                        * population
                        * oscillator_strength,
                });
            }
        }
    }
    lines.sort_by(|a, b| a.wavenumber_cm.total_cmp(&b.wavenumber_cm));
    Ok(VibronicAbsorptionSpectrum {
        lines,
        retained_population,
        captured_overlap_probability,
    })
}
