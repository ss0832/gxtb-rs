// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Arguments and spectrum export for thermal vibronic absorption.

use crate::error::{GxtbError, Result};
use crate::vibronic::{
    DuschinskyTransform, VibronicAbsorptionOptions, molecular_transition_dipole_surface,
    vibronic_absorption_spectrum,
};
use std::io::Write;
use std::path::PathBuf;

#[derive(Default)]
pub(super) struct VibronicAbsorptionArgs {
    pub(super) path: Option<PathBuf>,
    temperature: Option<f64>,
    herzberg_teller: bool,
    initial_quanta: Option<usize>,
    initial_total: Option<usize>,
    origin: Option<f64>,
    grid: Option<[f64; 3]>,
}

impl VibronicAbsorptionArgs {
    pub(super) fn needs_computed_origin(&self) -> bool {
        self.path.is_some() && self.origin.is_none()
    }

    pub(super) fn parse(&mut self, args: &[String], i: &mut usize) -> Result<bool> {
        let option = &args[*i];
        let mut next = || {
            *i += 1;
            args.get(*i)
                .map(String::as_str)
                .ok_or_else(|| GxtbError::InvalidInput(format!("{option} requires a value")))
        };
        let number = |s: &str| {
            s.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| {
                    GxtbError::InvalidInput(format!("{option} requires a finite number, got {s}"))
                })
        };
        let count = |s: &str| {
            s.parse::<usize>().map_err(|_| {
                GxtbError::InvalidInput(format!("{option} requires a nonnegative integer, got {s}"))
            })
        };
        match option.as_str() {
            "--vibronic-absorption" => self.path = Some(PathBuf::from(next()?)),
            "--vibronic-temperature" => self.temperature = Some(number(next()?)?),
            "--herzberg-teller" => self.herzberg_teller = true,
            "--vibronic-initial-quanta" => self.initial_quanta = Some(count(next()?)?),
            "--vibronic-initial-total" => self.initial_total = Some(count(next()?)?),
            "--vibronic-origin" => self.origin = Some(number(next()?)?),
            "--vibronic-grid" => {
                self.grid = Some([number(next()?)?, number(next()?)?, number(next()?)?])
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub(super) fn validate(&self) -> Result<()> {
        if self.path.is_none()
            && (self.herzberg_teller
                || self.temperature.is_some()
                || self.initial_quanta.is_some()
                || self.initial_total.is_some()
                || self.origin.is_some()
                || self.grid.is_some())
        {
            return Err(GxtbError::InvalidInput(
                "vibronic absorption options require --vibronic-absorption PATH".into(),
            ));
        }
        if self.temperature.is_some_and(|t| t < 0.) || self.origin.is_some_and(|w| w <= 0.) {
            return Err(GxtbError::InvalidInput("vibronic absorption requires nonnegative temperature and positive absolute 0-0 wavenumber".into()));
        }
        if let Some([lo, hi, step]) = self.grid {
            if step <= 0.0 || hi < lo || ((hi - lo) / step).floor() >= usize::MAX as f64 {
                return Err(GxtbError::InvalidInput("vibronic grid requires MAX >= MIN and a positive representable spacing in cm^-1".into()));
            }
        }
        Ok(())
    }

    /// Reuse the two previously calculated Hessians' transform and the selected
    /// ground-geometry electronic moment. The optional absolute origin is in cm⁻¹.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write(
        &self,
        calculator: &crate::GxtbCalculator,
        ground: &crate::Molecule,
        scf: &crate::GeneratedScfOptions,
        td: &crate::TdOptions,
        ground_root: usize,
        reference: &crate::anharmonic::HarmonicReference,
        transform: &DuschinskyTransform,
        cached_dipole: [f64; 3],
        computed_origin_cm: Option<f64>,
        final_quanta_per_mode: usize,
        final_total_quanta: usize,
        broadening_cm: f64,
        surfaces_converged: bool,
        hessian_max_residual: f64,
        geometry_and_hessian_warnings: Vec<String>,
    ) -> Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        self.validate()?;
        let origin_cm=self.origin.or(computed_origin_cm).ok_or_else(||GxtbError::InvalidInput(
            "absolute vibronic absorption needs --vibronic-origin CM or converged ground and excited optimizations and Hessians".into()))?;
        let mut options = VibronicAbsorptionOptions::new(origin_cm);
        options.temperature_kelvin = self.temperature.unwrap_or(0.);
        options.initial_quanta_per_mode = self
            .initial_quanta
            .unwrap_or(options.initial_quanta_per_mode);
        options.initial_total_quanta = self.initial_total.unwrap_or(options.initial_total_quanta);
        options.final_quanta_per_mode = final_quanta_per_mode;
        options.final_total_quanta = final_total_quanta;
        let optical = molecular_transition_dipole_surface(
            calculator,
            ground,
            scf,
            td,
            ground_root,
            reference,
            Some(cached_dipole),
            self.herzberg_teller,
        )?;
        let result = vibronic_absorption_spectrum(
            transform,
            optical.dipole_au,
            optical.derivatives_au_per_q.as_deref(),
            &options,
        )?;
        let curve = if let Some([lo, hi, step]) = self.grid {
            let count = ((hi - lo) / step).floor() as usize + 1;
            let mut grid = Vec::new();
            grid.try_reserve_exact(count).map_err(|_| {
                GxtbError::InvalidInput(
                    "the requested vibronic grid exceeds available memory".into(),
                )
            })?;
            grid.extend((0..count).map(|i| lo + i as f64 * step));
            let sigma = result.cross_section_cm2(&grid, broadening_cm)?;
            Some((grid, sigma))
        } else {
            None
        };
        let mut data = Vec::new();
        writeln!(
            data,
            "# limits: initial_per_mode {} initial_total {} final_per_mode {} final_total {}",
            options.initial_quanta_per_mode,
            options.initial_total_quanta,
            options.final_quanta_per_mode,
            options.final_total_quanta
        )?;
        writeln!(
            data,
            "# ground_frequencies_cm^-1 {:?}; excited_frequencies_cm^-1 {:?}",
            transform.ground_frequencies_cm, transform.excited_frequencies_cm
        )?;
        writeln!(
            data,
            "# Molecular vibronic absorption; isotropic electric dipole"
        )?;
        writeln!(
            data,
            "# absolute_origin_cm^-1 {origin_cm:.12e}; temperature_K {:.12e}; dipole_surface {}",
            options.temperature_kelvin,
            if self.herzberg_teller {
                "analytic-linear-herzberg-teller"
            } else {
                "condon"
            }
        )?;
        writeln!(
            data,
            "# converged {}; max_relative_residual {:.12e}",
            surfaces_converged && optical.converged,
            hessian_max_residual.max(optical.max_residual.unwrap_or(0.0))
        )?;
        for warning in geometry_and_hessian_warnings
            .iter()
            .chain(&optical.warnings)
        {
            writeln!(data, "# {warning}")?;
        }
        writeln!(
            data,
            "# retained_population {:.12e}; captured_overlap_probability {:.12e}",
            result.retained_population, result.captured_overlap_probability
        )?;
        writeln!(
            data,
            "# initial_quanta final_quanta wavenumber_cm^-1 population overlap dipole_x_e_bohr dipole_y_e_bohr dipole_z_e_bohr oscillator_strength integrated_cross_section_cm_per_molecule"
        )?;
        let labels = |s: &[u8]| s.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
        for line in &result.lines {
            writeln!(
                data,
                "{} {} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e}",
                labels(&line.initial_quanta),
                labels(&line.final_quanta),
                line.wavenumber_cm,
                line.thermal_population,
                line.overlap,
                line.transition_dipole_au[0],
                line.transition_dipole_au[1],
                line.transition_dipole_au[2],
                line.oscillator_strength,
                line.integrated_cross_section_cm
            )?;
        }
        if let Some((grid, curve)) = curve {
            writeln!(
                data,
                "# wavenumber_cm^-1 cross_section_cm2_per_molecule; Gaussian standard deviation {broadening_cm} cm^-1"
            )?;
            for (w, sigma) in grid.into_iter().zip(curve) {
                writeln!(data, "{w:.12e} {sigma:.12e}")?;
            }
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, data)?;
        println!(
            "vibronic absorption: {} lines, retained population {:.9}, output {}",
            result.lines.len(),
            result.retained_population,
            path.display()
        );
        Ok(())
    }
}
