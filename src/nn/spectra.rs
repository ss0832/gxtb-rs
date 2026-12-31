// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! IR and Raman spectra on the NN-xTB energy surface.
//!
//! The modes are those of the analytic Hessian of the NN-xTB energy
//! ([`super::hessian`]). The property derivatives `dμ/dR` and `dα/dR` are TOTAL
//! derivatives as well: moving an atom also moves the parameter shifts, and
//! the density with them. They are mixed second and third derivatives of the
//! energy with one coordinate and one or two field axes
//! ([`super::path_hessian`]).

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::{HessianMethod, HessianReport};
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::vibrational::{PropertyDerivatives, VibrationalAnalysis, VibrationalOptions};

use super::model::NnModel;

/// `dμ/dR` and `dα/dR` of the NN-xTB energy, as `options` asks.
fn property_derivatives(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &VibrationalOptions,
    solver: &ResponseSolverConfig,
) -> Result<PropertyDerivatives> {
    let mut out = PropertyDerivatives {
        converged: true,
        ..PropertyDerivatives::default()
    };
    if !(options.ir || options.raman) {
        return Ok(out);
    }
    let following = super::following::following_options(model, molecule, scf_options)?;
    if options.ir {
        let (dipole, status) =
            super::path_hessian::following_polar_tensor(calculator, molecule, &following, solver)?;
        out.converged &= status.converged;
        out.max_residual = status.max_residual;
        out.dipole = Some((dipole, status.provenance()));
    }
    if options.raman {
        let raman = crate::response::raman::analytic_raman_tensor_with_options(
            calculator,
            molecule,
            &following,
            &crate::response::raman::RamanOptions {
                solver: *solver,
                ..Default::default()
            },
        )?;
        out.converged &= raman.converged;
        // `total_cmp`: a diverged solve's NaN must stay the worst one.
        if raman.max_cg_residual.total_cmp(&out.max_residual).is_gt() {
            out.max_residual = raman.max_cg_residual;
        }
        out.warnings.extend(raman.warnings);
        out.polarizability = Some((raman.dalpha_dr, raman.provenance));
    }
    Ok(out)
}

/// The harmonic analysis of a molecule on the NN-xTB energy with IR
/// intensities and Raman activities as `options` asks, all of them analytic.
///
/// # Errors
/// Everything the NN-xTB Hessian refuses (a thermal reference), post-SCF
/// CPCM-X, a cell, and the numerical Hessian engine.
pub fn consistent_vibrational_analysis(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &VibrationalOptions,
    solver: &ResponseSolverConfig,
) -> Result<VibrationalAnalysis> {
    if options.hessian.method == HessianMethod::Numerical {
        return Err(GxtbError::InvalidInput(
            "the NN-xTB spectra take the analytic Hessian; the numerical one differentiates \
             fixed-shift gradients"
                .to_string(),
        ));
    }
    solver.validate()?;
    let report = super::consistent_hessian(calculator, model, molecule, scf_options, solver)?;
    consistent_vibrational_analysis_from_report(
        calculator,
        model,
        molecule,
        scf_options,
        options,
        solver,
        report,
    )
}

/// [`consistent_vibrational_analysis`] with the NN-xTB Hessian already in
/// hand.
///
/// # Errors
/// A cell or post-SCF CPCM-X in `scf_options`, or an SCF or response failure.
pub fn consistent_vibrational_analysis_from_report(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &VibrationalOptions,
    solver: &ResponseSolverConfig,
    report: HessianReport,
) -> Result<VibrationalAnalysis> {
    solver.validate()?;
    if options.diffuse.is_some() {
        return Err(GxtbError::InvalidInput(
            "the response with diffuse functions is parametrised on the g-xTB density; the \
             NN-xTB spectra do not take it"
                .to_string(),
        ));
    }
    let properties =
        property_derivatives(calculator, model, molecule, scf_options, options, solver)?;
    crate::vibrational::vibrational_analysis_from_tensors(
        molecule,
        report,
        properties,
        options.masses_amu.as_deref(),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::molecule::Atom;
    use crate::nn::layers::SplitMix64;
    use crate::nn::model::Architecture;
    use crate::parameters::ParameterStore;

    fn water() -> Molecule {
        let atoms = [
            (8, [0.02, 0.0, -0.14]),
            (1, [0.1, 1.49, 1.137]),
            (1, [0.0, -1.45, 1.10]),
        ]
        .into_iter()
        .map(|(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .collect();
        Molecule::new(atoms, 0).expect("water")
    }

    fn model() -> NnModel {
        let mut model = NnModel::with_species(Architecture::lite(), &[1, 8], 21).expect("model");
        let mut rng = SplitMix64::new(4);
        for tensor in model.tensor_layout() {
            if tensor.name.starts_with("readout") && tensor.name.contains(".2.") {
                for value in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
                    *value = 300.0 * rng.next_symmetric();
                }
            }
        }
        model
    }

    /// `dμ/dR` of the NN-xTB energy against `−∂²E/∂R∂F` of the same energy,
    /// SCFs in finite fields with the shifts of their own geometry: the two
    /// routes share the network and the SCF, not the dipole assembly.
    #[test]
    fn the_polar_tensor_is_the_mixed_derivative_of_the_nn_energy() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule = water();
        let model = model();
        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1.0e-12;
        scf.scf.density_tolerance = 1.0e-10;
        let options = VibrationalOptions {
            raman: true,
            ..VibrationalOptions::default()
        };
        let analysis = consistent_vibrational_analysis(
            &calculator,
            &model,
            &molecule,
            &scf,
            &options,
            &ResponseSolverConfig::default(),
        )
        .expect("analysis");
        assert!(analysis.converged, "{:?}", analysis.warnings);
        let apt = analysis.apt.as_ref().expect("polar tensor");

        let center = Arc::new(model.predict(&molecule).expect("shifts"));
        // `∂²E/∂R∂F`, the shifts following the atom or held at the center's.
        let mixed = |coordinate: usize, axis: usize, follow: bool| {
            let energy = |r: f64, field: f64| {
                let mut atoms = molecule.atoms().to_vec();
                atoms[coordinate / 3].position[coordinate % 3] += r;
                let moved = Molecule::new(atoms, 0).expect("moved");
                let mut options = scf.clone();
                let mut vector = [0.0; 3];
                vector[axis] = field;
                options.electric_field = Some(vector);
                options.nn_shifts = Some(if follow {
                    Arc::new(model.predict(&moved).expect("shifts"))
                } else {
                    center.clone()
                });
                crate::calculator::periodic_total_energy(&calculator, &moved, &options, "probe")
                    .expect("energy")
            };
            let at = |scale: f64| {
                let (h, f) = (5.0e-3 * scale, 2.0e-3 * scale);
                (energy(h, f) - energy(h, -f) - energy(-h, f) + energy(-h, -f)) / (4.0 * h * f)
            };
            // The O(h²) and O(f²) terms, removed together.
            let (coarse, fine) = (at(1.0), at(0.5));
            println!("({coordinate}, {axis}) {follow}: {coarse:.9} {fine:.9}");
            (4.0 * fine - coarse) / 3.0
        };
        let mut chain = 0.0_f64;
        for (coordinate, axis) in [(2, 2), (4, 1), (5, 2), (7, 2)] {
            let expected = -mixed(coordinate, axis, true);
            let value = apt[coordinate][axis];
            println!("({coordinate}, {axis}): {value:.9} against {expected:.9}");
            assert!(
                (value - expected).abs() < 2.0e-8,
                "({coordinate}, {axis}): {value:.8} against {expected:.8}"
            );
            chain = chain.max((value + mixed(coordinate, axis, false)).abs());
        }
        // The shifts' own motion is part of it, far above the agreement.
        assert!(chain > 5.0e-5, "the chain {chain:.3e} is not tested");

        // A neutral molecule's dipole and any molecule's polarizability do
        // not change when it moves as a whole.
        let alpha = analysis.dalpha_dr.as_ref().expect("Raman tensor");
        for axis in 0..3 {
            for k in 0..3 {
                let sum: f64 = (0..3).map(|atom| apt[3 * atom + axis][k]).sum();
                assert!(sum.abs() < 1.0e-8, "polar sum rule {sum:.3e}");
                for l in 0..3 {
                    let sum: f64 = (0..3).map(|atom| alpha[3 * atom + axis][k][l]).sum();
                    assert!(sum.abs() < 1.0e-6, "Raman sum rule {sum:.3e}");
                }
            }
        }
        assert_eq!(analysis.modes.iter().filter(|m| !m.rigid_body).count(), 3);
        assert!(
            analysis
                .modes
                .iter()
                .any(|m| m.ir_intensity_km_mol.is_some_and(|i| i > 1.0))
        );
    }
}
