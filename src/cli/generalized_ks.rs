// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Command-line report for molecular noncollinear spinor g-xTB.

use crate::spin::ZetaModel;
use crate::spin::generalized_ks::{
    GksDerivativeOrder, MolecularGksResult, molecular_gks, molecular_gks_hessian,
    molecular_gks_hessian_with_soc, molecular_gks_with_soc, periodic_gks,
    periodic_gks_orbital_magnetization, periodic_gks_with_stress,
};
use crate::spin::noncollinear::SpinRotation;
use crate::{GeneratedScfOptions, GxtbCalculator, GxtbError, Molecule, Result};

#[derive(Default)]
pub(super) struct Request {
    pub order: Option<u8>,
    pub rotations: Vec<SpinRotation>,
    pub spin_weights: bool,
    pub spin_orbit: bool,
    pub stress: bool,
    pub follow_instabilities: bool,
    pub orbital_magnetization: bool,
    pub orbital_chemical_potential: Option<f64>,
}

impl Request {
    pub fn add_rotation(&mut self, value: Option<&str>) -> Result<()> {
        let malformed =
            || GxtbError::InvalidInput("--gks-spin requires X,Y,Z,ANGLE_DEGREES".into());
        let fields = value
            .ok_or_else(malformed)?
            .split(',')
            .map(|field| field.parse::<f64>().map_err(|_| malformed()))
            .collect::<Result<Vec<_>>>()?;
        let &[x, y, z, angle] = fields.as_slice() else {
            return Err(malformed());
        };
        self.rotations
            .push(SpinRotation::about([x, y, z], angle.to_radians())?);
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        if self.orbital_chemical_potential.is_some() && !self.orbital_magnetization {
            return Err(GxtbError::InvalidInput(
                "--gks-orbital-mu requires --gks-orbital-magnetization".into(),
            ));
        }
        if self.orbital_magnetization
            && (self.order.is_some_and(|order| order > 0) || self.spin_weights || self.stress)
        {
            return Err(GxtbError::InvalidInput(
                "--gks-orbital-magnetization is a separate periodic result from geometry derivatives or spin weights".into(),
            ));
        }
        if self.order.is_none() && !self.rotations.is_empty() {
            return Err(GxtbError::InvalidInput(
                "--gks-spin requires a GKS calculation".into(),
            ));
        }
        if self.order.is_none() && self.follow_instabilities {
            return Err(GxtbError::InvalidInput(
                "--gks-follow-instabilities requires a GKS calculation".into(),
            ));
        }
        if self.order.is_none() && self.spin_weights {
            return Err(GxtbError::InvalidInput(
                "--gks-spin-weights requires --gks, --gks-gradient, or --gks-hessian".into(),
            ));
        }
        if self.order.is_none() && self.spin_orbit {
            return Err(GxtbError::InvalidInput(
                "--gks-soc requires a GKS calculation".into(),
            ));
        }
        Ok(())
    }

    pub fn report(
        &self,
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        soc_model: Option<&ZetaModel>,
    ) -> Result<()> {
        let Some(order) = self.order else {
            return Ok(());
        };
        if self.stress {
            return Err(GxtbError::InvalidInput(
                "--gks-stress needs a periodic cell".into(),
            ));
        }
        let mut options = options.clone();
        options.scf.follow_spinor_instabilities = self.follow_instabilities;
        let options = &options;
        let seed = (!self.rotations.is_empty()).then_some(self.rotations.as_slice());
        let soc_model = soc_model.filter(|_| self.spin_orbit);
        if order == 2 {
            let result = match soc_model {
                Some(model) => molecular_gks_hessian_with_soc(
                    calculator,
                    molecule,
                    options.clone(),
                    seed,
                    model,
                )?,
                None => molecular_gks_hessian(calculator, molecule, options.clone(), seed)?,
            };
            print_reference(
                &result.reference,
                self.spin_weights,
                1,
                result.reference.gradient.as_deref(),
            )?;
            let response_unit = if result.reference.spinor.thermal.is_some() {
                "Eh^1/2"
            } else {
                "Eh"
            };
            println!(
                "GKS response residual ({response_unit}): {:.12e}",
                result.response_residual
            );
            if let Some(floor) = result.thermal_stability_floor {
                println!("GKS thermally preconditioned stability floor: {floor:.12e}");
            }
            println!(
                "GKS spin-rotation nullity: {}",
                result.spin_rotation_nullity
            );
            println!(
                "GKS Hessian antisymmetry (Eh/bohr^2): {:.12e}",
                result.asymmetry
            );
            print_hessian(&result.matrix);
            if let Some(electric) = &result.electric {
                super::restricted_open::print_electric(
                    "GKS",
                    molecule,
                    &result.matrix,
                    electric,
                    options.electric_field,
                )?;
            }
        } else {
            let result = match soc_model {
                Some(model) => molecular_gks_with_soc(
                    calculator,
                    molecule,
                    options.clone(),
                    seed,
                    order == 1,
                    model,
                )?,
                None => molecular_gks(calculator, molecule, options.clone(), seed, order == 1)?,
            };
            print_reference(&result, self.spin_weights, 1, result.gradient.as_deref())?;
        }
        Ok(())
    }

    /// The variational free energy and its gradient: the surface `--opt`
    /// descends when a GKS calculation is requested.
    pub fn surface(
        &self,
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        soc_model: Option<&ZetaModel>,
    ) -> Result<(f64, Vec<[f64; 3]>)> {
        let seed = (!self.rotations.is_empty()).then_some(self.rotations.as_slice());
        let mut options = options.clone();
        options.scf.follow_spinor_instabilities = self.follow_instabilities;
        let result = match soc_model.filter(|_| self.spin_orbit) {
            Some(model) => {
                molecular_gks_with_soc(calculator, molecule, options, seed, true, model)?
            }
            None => molecular_gks(calculator, molecule, options, seed, true)?,
        };
        let gradient = result.gradient.ok_or_else(|| {
            GxtbError::InvalidInput("the GKS surface returned no gradient".into())
        })?;
        Ok((result.energy.free_energy(), gradient))
    }

    pub fn report_periodic(
        &self,
        calculator: &GxtbCalculator,
        primitive: &Molecule,
        mut options: GeneratedScfOptions,
        soc_model: Option<&ZetaModel>,
    ) -> Result<()> {
        options.scf.follow_spinor_instabilities = self.follow_instabilities;
        let order = match self.order {
            Some(2) => GksDerivativeOrder::Hessian,
            Some(1) => GksDerivativeOrder::Gradient,
            _ => GksDerivativeOrder::Energy,
        };
        let seed = (!self.rotations.is_empty()).then_some(self.rotations.as_slice());
        if self.orbital_magnetization {
            let result = periodic_gks_orbital_magnetization(
                calculator,
                primitive,
                options,
                seed,
                soc_model.filter(|_| self.spin_orbit),
                self.orbital_chemical_potential,
            )?;
            println!("GKS full mesh: {:?}", result.kpoint_grid);
            println!(
                "GKS primitive cell volume (bohr^3): {:.15e}",
                result.cell_volume_bohr3
            );
            println!(
                "GKS orbital chemical potential (Eh): {:.15e}",
                result.chemical_potential_hartree
            );
            let [x, y, z] = result.orbital.m;
            println!(
                "GKS projected orbital magnetization (atomic units per bohr^3): {x:+.15e} {y:+.15e} {z:+.15e}"
            );
            println!(
                "GKS orbital magnetization provenance: {:?}",
                result.orbital.provenance
            );
            println!(
                "GKS orbital magnetization converged: {}",
                result.orbital.converged
            );
            for warning in result.orbital.warnings {
                println!("WARNING [gks] {warning}");
            }
            return Ok(());
        }
        let evaluate = if self.stress {
            periodic_gks_with_stress
        } else {
            periodic_gks
        };
        let result = evaluate(
            calculator,
            primitive,
            options,
            order,
            seed,
            soc_model.filter(|_| self.spin_orbit),
        )?;
        println!(
            "GKS normalization: per primitive cell ({} BvK replicas)",
            result.replicas
        );
        println!("GKS periodic axes: {:?}", result.periodic_axes);
        println!("GKS full mesh: {:?}", result.grid);
        print_reference(
            &result.supercell,
            self.spin_weights,
            result.replicas,
            result.gradient.as_deref(),
        )?;
        if let Some(stress) = result.stress {
            println!("# GKS analytic stress (1/V) dA/d(strain) (Eh/bohr^3)");
            for [x, y, z] in stress {
                println!("{x:+.15e} {y:+.15e} {z:+.15e}");
            }
        }
        let bands = result
            .supercell
            .spinor
            .bands
            .as_ref()
            .expect("periodic spinor bands");
        println!("# GKS Bloch bands (k index, band index, energy in Eh, occupation)");
        for (ik, k) in bands.kpoints.iter().enumerate() {
            println!(
                "GKS k-point {}: {:?} weight {:.15e}",
                ik + 1,
                k.fractional,
                k.weight
            );
            for (band, (&energy, &occupation)) in bands.energies[ik]
                .iter()
                .zip(&bands.occupations[ik])
                .enumerate()
            {
                println!("{} {} {energy:+.15e} {occupation:.15e}", ik + 1, band + 1);
            }
        }
        if let Some(matrix) = &result.hessian {
            let units = if result.supercell.spinor.thermal.is_some() {
                "Eh^1/2"
            } else {
                "Eh"
            };
            if let Some(residual) = result.response_residual {
                println!("GKS response residual ({units}): {residual:.12e}");
            }
            if let Some(floor) = result.thermal_stability_floor {
                println!("GKS thermally preconditioned stability floor: {floor:.12e}");
            }
            if let Some(nullity) = result.spin_rotation_nullity {
                println!("GKS spin-rotation nullity: {nullity}");
            }
            if let Some(asymmetry) = result.supercell_hessian_asymmetry {
                println!("GKS BvK Hessian antisymmetry (Eh/bohr^2): {asymmetry:.12e}");
            }
            print_hessian(matrix);
        }
        Ok(())
    }
}

fn print_hessian(matrix: &crate::matrix::Matrix) {
    println!("# GKS analytic Hessian (Eh/bohr^2)");
    for row in matrix.data().chunks(matrix.ncols()) {
        println!(
            "{}",
            row.iter()
                .map(|x| format!("{x:+.15e}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
}

fn print_reference(
    result: &MolecularGksResult,
    spin_weights: bool,
    replicas: usize,
    gradient: Option<&[[f64; 3]]>,
) -> Result<()> {
    let spin = spin_weights.then(|| result.spin_weights()).transpose()?;
    let periodic = result.spinor.bands.is_some();
    println!(
        "# {} noncollinear spinor g-xTB",
        if periodic { "Periodic" } else { "Molecular" }
    );
    let scale = 1.0 / replicas as f64;
    println!(
        "GKS total energy (Eh): {:+.15e}",
        result.energy.total() * scale
    );
    if let Some(thermal) = &result.spinor.thermal {
        println!("GKS electronic kT (Eh): {:.15e}", thermal.kt);
        println!(
            "GKS negative entropy times temperature (Eh): {:+.15e}",
            result.energy.components.electronic_entropy * scale
        );
        println!(
            "GKS free energy (Eh): {:+.15e}",
            result.energy.free_energy() * scale
        );
        if let Some(mu) = thermal.chemical_potential {
            println!("GKS chemical potential (Eh): {mu:+.15e}");
        }
        if !periodic {
            println!("# GKS thermal spinors (energy in Eh, electron occupation)");
            for (&energy, &occupation) in result
                .spinor
                .orbital_energies
                .iter()
                .zip(&thermal.occupations)
            {
                println!("{energy:+.15e} {occupation:.15e}");
            }
        }
    }
    if let Some(soc) = &result.spin_orbit {
        println!(
            "GKS spin-orbit energy (Eh): {:+.15e}",
            result.energy.spin_orbit * scale
        );
        println!("GKS spin-orbit max coefficient (Eh): {:.15e}", soc.max_abs);
        println!(
            "GKS spin-orbit Hermiticity residual (Eh): {:.15e}",
            soc.hermiticity_residual
        );
        println!("GKS spin-orbit source: {}", soc.provenance);
        println!("GKS spin-orbit scope: {}", soc.limitation);
    }
    println!("GKS converged: {}", result.spinor.converged);
    println!("GKS SCF cycles: {}", result.spinor.cycles);
    if let Some(stability) = result.spinor.stability {
        println!(
            "GKS lowest curvature ({}): {:+.6e}; instabilities followed: {}",
            if result.spinor.thermal.is_some() {
                "dimensionless"
            } else {
                "Eh"
            },
            stability.lowest_curvature,
            stability.descents
        );
    }
    for warning in &result.spinor.warnings {
        println!("WARNING [gks] {warning}");
    }
    println!("# GKS shell magnetization (electron)");
    for [x, y, z] in result
        .spinor
        .magnetization
        .iter()
        .take(result.spinor.magnetization.len() / replicas)
    {
        println!("{x:+.15e} {y:+.15e} {z:+.15e}");
    }
    if let Some(gradient) = gradient {
        println!("# GKS analytic gradient (Eh/bohr)");
        for [x, y, z] in gradient {
            println!("{x:+.15e} {y:+.15e} {z:+.15e}");
        }
    }
    if let Some(spin) = spin {
        if let (Some(electrons), Some(probability)) =
            (spin.conditional_electron_count, spin.sector_probability)
        {
            let scope = if periodic { "finite BvK" } else { "molecular" };
            println!(
                "GKS spin projection scope: fixed electron sector of the {scope} Fermi ensemble"
            );
            println!("GKS spin electron sector: {electrons}");
            println!("GKS unconditioned sector probability: {probability:.15e}");
        } else if periodic {
            println!("GKS spin projection scope: full finite BvK determinant");
        }
        println!("# GKS total-spin weights (2S, multiplicity, fraction)");
        for entry in spin.weights {
            println!(
                "{} {} {:.15e}",
                entry.two_s, entry.multiplicity, entry.weight
            );
        }
        println!("GKS spin squared: {:.15e}", spin.spin_squared);
        let reference = if spin.conditional_electron_count.is_some() {
            "independent sector"
        } else {
            "determinant"
        };
        println!(
            "GKS {reference} spin squared: {:.15e}",
            spin.determinant_spin_squared
        );
        println!(
            "GKS spin projection residuals (normalization, imaginary, spin squared, occupied metric): {:.5e} {:.5e} {:.5e} {:.5e}",
            spin.normalization_residual,
            spin.imaginary_residual,
            spin.spin_squared_residual,
            spin.occupied_metric_residual,
        );
        println!(
            "GKS minimum raw spin weight: {:.5e}",
            spin.minimum_raw_weight
        );
        println!("GKS spin quadrature rotations: {}", spin.quadrature_points);
    }
    Ok(())
}
