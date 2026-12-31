// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! CLI options for augmented Gaussian orbital calculations.

use crate::response::{ResponseSolverConfig, TdMethod};
use crate::virtual_orbitals::IonicVirtualOptions;
use crate::virtual_orbitals::derivatives::{
    IonicRoot, ionic_energy_gradient, ionic_energy_hessian,
};
use crate::virtual_orbitals::extended::{
    ExtendedGroundHessian, ExtendedTdOptions, extended_excitations, extended_excited_gradient,
    extended_excited_hessian, extended_ground_gradient, extended_ground_hessian,
};
use crate::{GeneratedScfOptions, GxtbCalculator, GxtbError, Molecule, Result};

#[derive(Default)]
pub(super) struct Request {
    pub levels: bool,
    parent_states: Option<usize>,
    attachment_states: Option<usize>,
    gradient: Option<IonicRoot>,
    hessian: Option<IonicRoot>,
    spin_orbit_multiplets: Option<usize>,
    two_component_levels: Option<usize>,
    curie_multiplets: Option<usize>,
    curie_temperature: Option<f64>,
    extended: Option<(TdMethod, usize)>,
    extended_ground: bool,
    extended_gradient: Option<(TdMethod, usize)>,
    extended_ground_hessian: bool,
    extended_hessian: Option<(TdMethod, usize)>,
    pub options: IonicVirtualOptions,
    pub modified: bool,
}

impl Request {
    pub fn enabled(&self) -> bool {
        self.levels
            || self.parent_states.is_some()
            || self.attachment_states.is_some()
            || self.gradient.is_some()
            || self.hessian.is_some()
            || self.spin_orbit_multiplets.is_some()
            || self.two_component_levels.is_some()
            || self.curie_multiplets.is_some()
            || self.extended.is_some()
            || self.extended_ground
            || self.extended_gradient.is_some()
            || self.extended_ground_hessian
            || self.extended_hessian.is_some()
    }

    pub fn validate(&self) -> Result<()> {
        if self.curie_temperature.is_some() && self.curie_multiplets.is_none() {
            return Err(GxtbError::InvalidInput(
                "--ionic-mcd-temperature requires --ionic-mcd-curie".into(),
            ));
        }
        Ok(())
    }

    pub fn report(
        &self,
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        scf: &GeneratedScfOptions,
    ) -> Result<()> {
        if self.extended.is_some()
            || self.extended_ground
            || self.extended_gradient.is_some()
            || self.extended_ground_hessian
            || self.extended_hessian.is_some()
        {
            if self.options.ion_multiplicity.is_some()
                && !(self.levels
                    || self.parent_states.is_some()
                    || self.attachment_states.is_some()
                    || self.gradient.is_some()
                    || self.hessian.is_some()
                    || self.spin_orbit_multiplets.is_some()
                    || self.two_component_levels.is_some()
                    || self.curie_multiplets.is_some())
            {
                return Err(GxtbError::InvalidInput(
                    "ionic multiplicity requires a frozen ionic-core calculation".into(),
                ));
            }
        }
        let extended_options = |method, states| ExtendedTdOptions {
            shells: self.options.shells,
            largest_exponent: self.options.largest_exponent,
            ratio: self.options.ratio,
            max_l: self.options.max_l,
            metric_cutoff: self.options.metric_cutoff,
            states,
            method,
            memory_limit_bytes: self.options.memory_limit_bytes,
        };
        if let Some((method, states)) = self.extended {
            let options = extended_options(method, states);
            let spectrum = extended_excitations(calculator, molecule, scf, &options)?;
            print!("{}", spectrum.export_text());
            if method == TdMethod::Rpa {
                println!("# static_polarizability_e2bohr2_per_Eh");
                for row in spectrum.polarizability(0.0)? {
                    println!("{:.15} {:.15} {:.15}", row[0], row[1], row[2]);
                }
            }
        }
        if self.extended_ground {
            let r = extended_ground_gradient(
                calculator,
                molecule,
                scf,
                &extended_options(TdMethod::Rpa, 1),
                None,
            )?;
            println!("# Analytic augmented ground-state Cartesian gradient");
            println!(
                "# parent_Eh {:.15} ground_Eh {:.15} ground_SCF_residual_Eh {:.6e}",
                r.parent_energy_hartree, r.ground_energy_hartree, r.ground_scf_residual_hartree
            );
            println!("# atom axis parent_Eh_per_bohr correction_Eh_per_bohr ground_Eh_per_bohr");
            for (i, &k) in r.coordinates.iter().enumerate() {
                println!(
                    "{} {} {:.15} {:.15} {:.15}",
                    k / 3 + 1,
                    ["x", "y", "z"][k % 3],
                    r.parent_gradient[i],
                    r.correction_gradient[i],
                    r.ground_gradient[i]
                );
            }
        }
        if let Some((method, root)) = self.extended_gradient {
            let r = extended_excited_gradient(
                calculator,
                molecule,
                scf,
                &extended_options(method, root + 1),
                root,
                None,
            )?;
            println!(
                "# Analytic augmented {method:?} Cartesian gradient, root {}",
                root + 1
            );
            println!(
                "# ground_Eh {:.15} excitation_Eh {:.15} total_Eh {:.15} response_relative_residual {:.6e}",
                r.ground.ground_energy_hartree,
                r.excitation_energy_hartree,
                r.total_energy_hartree,
                r.max_response_residual
            );
            println!("# atom axis ground_Eh_per_bohr gap_Eh_per_bohr total_Eh_per_bohr");
            for (i, &k) in r.ground.coordinates.iter().enumerate() {
                println!(
                    "{} {} {:.15} {:.15} {:.15}",
                    k / 3 + 1,
                    ["x", "y", "z"][k % 3],
                    r.ground.ground_gradient[i],
                    r.excitation_gradient[i],
                    r.total_gradient[i]
                );
            }
        }
        if self.extended_ground_hessian {
            let r = extended_ground_hessian(
                calculator,
                molecule,
                scf,
                &extended_options(TdMethod::Rpa, 1),
                None,
                &ResponseSolverConfig::default(),
            )?;
            println!("# Analytic augmented ground-state Cartesian Hessian");
            report_augmented_hessian(&r, None, r.antisymmetry, r.max_response_residual);
        }
        if let Some((method, root)) = self.extended_hessian {
            let r = extended_excited_hessian(
                calculator,
                molecule,
                scf,
                &extended_options(method, root + 1),
                root,
                None,
                &ResponseSolverConfig::default(),
            )?;
            println!(
                "# Analytic augmented {method:?} Cartesian Hessian, root {}",
                root + 1
            );
            println!(
                "# excitation_Eh {:.15} total_Eh {:.15}",
                r.excitation_energy_hartree, r.total_energy_hartree
            );
            if let Some(value) = r.excitation_acoustic_sum_residual() {
                println!("# gap_acoustic_sum_residual_Eh_per_bohr2 {value:.9e}");
            }
            if let Some(value) = r.total_acoustic_sum_residual() {
                println!("# total_acoustic_sum_residual_Eh_per_bohr2 {value:.9e}");
            }
            report_augmented_hessian(
                &r.ground,
                Some([&r.excitation_hessian, &r.total_hessian]),
                r.antisymmetry,
                r.max_response_residual,
            );
        }
        if self.levels || self.attachment_states.is_some() {
            let levels = crate::virtual_orbitals::ionic_virtual_orbitals(
                calculator,
                molecule,
                scf,
                &self.options,
            )?;
            if self.levels {
                print!("{}", levels.export_text());
            }
            if let Some(n) = self.attachment_states {
                print!("{}", levels.optical_excitations(n)?.export_text());
            }
        }
        if let Some(n) = self.parent_states {
            let spectrum = crate::virtual_orbitals::ionic_parent_excitations(
                calculator,
                molecule,
                scf,
                &self.options,
                n,
            )?;
            print!("{}", spectrum.export_text());
        }
        if let Some(root) = self.gradient {
            let result = ionic_energy_gradient(
                calculator,
                molecule,
                scf,
                &self.options,
                root,
                None,
                &ResponseSolverConfig::default(),
            )?;
            let (kind, index) = match root {
                IonicRoot::Attachment(i) => ("attachment", i),
                IonicRoot::ParentOrthogonal(i) => ("parent-orthogonal", i),
            };
            println!(
                "# Analytic frozen ionic core nuclear gradient, {kind} root {}",
                index + 1
            );
            println!(
                "# orbital_Eh {:.15} final_Eh {:.15} excitation_Eh {:.15} response_relative_residual {:.4e}",
                result.orbital_energy_hartree,
                result.final_energy_hartree,
                result.excitation_energy_hartree,
                result.max_response_residual
            );
            println!(
                "# discarded_metric_directions {} metric_cutoff_margin {:.6e}",
                result.discarded_metric_directions, result.metric_cutoff_margin
            );
            println!(
                "# atom axis parent_Eh_per_bohr ion_Eh_per_bohr attachment_Eh_per_bohr final_Eh_per_bohr excitation_Eh_per_bohr"
            );
            for (i, &coordinate) in result.coordinates.iter().enumerate() {
                println!(
                    "{} {} {:.15} {:.15} {:.15} {:.15} {:.15}",
                    coordinate / 3 + 1,
                    ["x", "y", "z"][coordinate % 3],
                    result.parent_gradient[i],
                    result.ion_gradient[i],
                    result.attachment_gradient[i],
                    result.final_gradient[i],
                    result.excitation_gradient[i]
                );
            }
        }
        if let Some(root) = self.hessian {
            let result = ionic_energy_hessian(
                calculator,
                molecule,
                scf,
                &self.options,
                root,
                None,
                &ResponseSolverConfig::default(),
            )?;
            let (kind, index) = match root {
                IonicRoot::Attachment(i) => ("attachment", i),
                IonicRoot::ParentOrthogonal(i) => ("parent-orthogonal", i),
            };
            println!(
                "# Analytic frozen ionic core nuclear Hessian, {kind} root {}",
                index + 1
            );
            println!(
                "# orbital_Eh {:.15} final_Eh {:.15} excitation_Eh {:.15} response_relative_residual {:.4e}",
                result.orbital_energy_hartree,
                result.final_energy_hartree,
                result.excitation_energy_hartree,
                result.max_response_residual
            );
            println!("# antisymmetry_Eh_per_bohr2 {:.9e}", result.antisymmetry);
            if let Some(error) = result.excitation_acoustic_sum_residual() {
                println!("# excitation_acoustic_sum_residual_Eh_per_bohr2 {error:.9e}");
            }
            println!(
                "# row column parent_Eh_per_bohr2 ion_Eh_per_bohr2 attachment_Eh_per_bohr2 final_Eh_per_bohr2 excitation_Eh_per_bohr2"
            );
            for (i, &row) in result.coordinates.iter().enumerate() {
                for (j, &column) in result.coordinates.iter().enumerate() {
                    println!(
                        "{} {} {:.15} {:.15} {:.15} {:.15} {:.15}",
                        row + 1,
                        column + 1,
                        result.parent_hessian[(i, j)],
                        result.ion_hessian[(i, j)],
                        result.attachment_hessian[(i, j)],
                        result.final_hessian[(i, j)],
                        result.excitation_hessian[(i, j)]
                    );
                }
            }
        }
        if let Some(n) = self.spin_orbit_multiplets {
            let spectrum = crate::virtual_orbitals::ionic_spin_orbit_excitations(
                calculator,
                molecule,
                scf,
                &self.options,
                n,
            )?;
            print!("{}", spectrum.export_text());
        }
        if let Some(n) = self.two_component_levels {
            let spectrum = crate::virtual_orbitals::ionic_two_component_excitations(
                calculator,
                molecule,
                scf,
                &self.options,
                n,
            )?;
            print!("{}", spectrum.export_text());
        }
        if let Some(n) = self.curie_multiplets {
            let spectrum = crate::magnetic::faraday_curie_with_options(
                calculator,
                molecule,
                scf,
                &self.options,
                n,
                self.curie_temperature.unwrap_or(300.0),
            )?;
            print!("{}", spectrum.export_text());
        }
        Ok(())
    }

    pub fn parse(&mut self, args: &[String], i: &mut usize) -> Result<()> {
        let flag = &args[*i];
        if flag == "--ionic-virtuals" {
            self.levels = true;
            return Ok(());
        }
        if flag == "--extended-ground-gradient" {
            self.extended_ground = true;
            return Ok(());
        }
        if flag == "--extended-ground-hessian" {
            self.extended_ground_hessian = true;
            return Ok(());
        }
        self.modified = true;
        *i += 1;
        let s = args
            .get(*i)
            .ok_or_else(|| GxtbError::InvalidInput(format!("{flag} needs a value")))?;
        let bad = || GxtbError::InvalidInput(format!("invalid {flag} value {s}"));
        match flag.as_str() {
            "--ionic-parent-excitations" | "--ionic-attachment-excitations" => {
                let n = s.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(bad)?;
                if flag == "--ionic-parent-excitations" {
                    self.parent_states = Some(n);
                } else {
                    self.attachment_states = Some(n);
                }
            }
            "--ionic-parent-gradient"
            | "--ionic-attachment-gradient"
            | "--ionic-parent-hessian"
            | "--ionic-attachment-hessian" => {
                let n = s
                    .parse::<usize>()
                    .ok()
                    .and_then(|v| v.checked_sub(1))
                    .ok_or_else(bad)?;
                let root = if flag.starts_with("--ionic-parent-") {
                    IonicRoot::ParentOrthogonal(n)
                } else {
                    IonicRoot::Attachment(n)
                };
                let request = if flag.ends_with("-gradient") {
                    &mut self.gradient
                } else {
                    &mut self.hessian
                };
                if request.replace(root).is_some() {
                    return Err(GxtbError::InvalidInput(format!(
                        "one ionic root is allowed for {flag}"
                    )));
                }
            }
            "--extended-tda" | "--extended-rpa" => {
                let n = s.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(bad)?;
                let method = if flag == "--extended-tda" {
                    TdMethod::Tda
                } else {
                    TdMethod::Rpa
                };
                if self.extended.replace((method, n)).is_some() {
                    return Err(GxtbError::InvalidInput(
                        "select one extended-space response method".into(),
                    ));
                }
            }
            "--extended-tda-gradient"
            | "--extended-rpa-gradient"
            | "--extended-tda-hessian"
            | "--extended-rpa-hessian" => {
                let root = s
                    .parse::<usize>()
                    .ok()
                    .and_then(|n| n.checked_sub(1))
                    .ok_or_else(bad)?;
                let method = if flag.starts_with("--extended-tda-") {
                    TdMethod::Tda
                } else {
                    TdMethod::Rpa
                };
                let hessian = flag.ends_with("-hessian");
                let selected = if hessian {
                    &mut self.extended_hessian
                } else {
                    &mut self.extended_gradient
                };
                if selected.replace((method, root)).is_some() {
                    let order = if hessian { "Hessian" } else { "gradient" };
                    return Err(GxtbError::InvalidInput(format!(
                        "select one extended-space {order} root"
                    )));
                }
            }
            "--ionic-spin-orbit-excitations" => {
                self.spin_orbit_multiplets =
                    Some(s.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(bad)?);
            }
            "--ionic-two-component-excitations" => {
                self.two_component_levels =
                    Some(s.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(bad)?);
            }
            "--ionic-mcd-curie" => {
                self.curie_multiplets =
                    Some(s.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(bad)?);
            }
            "--ionic-mcd-temperature" => {
                self.curie_temperature = Some(
                    s.parse::<f64>()
                        .ok()
                        .filter(|&t| t.is_finite() && t > 0.0)
                        .ok_or_else(bad)?,
                );
            }
            "--ionic-shells" => self.options.shells = s.parse().map_err(|_| bad())?,
            "--ionic-exponent" => self.options.largest_exponent = s.parse().map_err(|_| bad())?,
            "--ionic-ratio" => self.options.ratio = s.parse().map_err(|_| bad())?,
            "--ionic-max-l" => self.options.max_l = s.parse().map_err(|_| bad())?,
            "--ionic-multiplicity" => {
                self.options.ion_multiplicity = Some(s.parse().map_err(|_| bad())?)
            }
            "--ionic-memory-limit" => {
                self.options.memory_limit_bytes = Some(
                    s.parse::<u64>()
                        .ok()
                        .and_then(|mebibytes| mebibytes.checked_mul(1 << 20))
                        .ok_or_else(bad)?,
                );
            }
            "--ionic-metric-cutoff" => self.options.metric_cutoff = s.parse().map_err(|_| bad())?,
            _ => return Err(bad()),
        }
        Ok(())
    }
}

fn report_augmented_hessian(
    h: &ExtendedGroundHessian,
    excited: Option<[&crate::matrix::Matrix; 2]>,
    antisymmetry: f64,
    residual: f64,
) {
    println!(
        "# parent_Eh {:.15} ground_Eh {:.15} antisymmetry_Eh_per_bohr2 {:.9e} response_relative_residual {:.6e}",
        h.parent_energy_hartree, h.ground_energy_hartree, antisymmetry, residual
    );
    if let Some(value) = h.ground_acoustic_sum_residual() {
        println!("# ground_acoustic_sum_residual_Eh_per_bohr2 {value:.9e}");
    }
    if excited.is_some() {
        println!("# row column ground_Eh_per_bohr2 gap_Eh_per_bohr2 total_Eh_per_bohr2");
    } else {
        println!("# row column parent_Eh_per_bohr2 correction_Eh_per_bohr2 ground_Eh_per_bohr2");
    }
    for (i, &a) in h.coordinates.iter().enumerate() {
        for (j, &b) in h.coordinates.iter().enumerate() {
            let value = |matrix: &crate::matrix::Matrix| matrix[(i, j)];
            let columns = match excited {
                Some([gap, total]) => [&h.ground_hessian, gap, total],
                None => [&h.parent_hessian, &h.correction_hessian, &h.ground_hessian],
            };
            println!(
                "{} {} {:.15} {:.15} {:.15}",
                a + 1,
                b + 1,
                value(columns[0]),
                value(columns[1]),
                value(columns[2])
            );
        }
    }
}
