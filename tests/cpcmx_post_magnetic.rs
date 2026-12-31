// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Magnetizability, nuclear shielding and VCD dipole derivative of the
//! post-SCF CPCM-X energy.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::magnetic::{
    ExchangeAntisym, MagneticFieldRequest, MagneticModel, VcdOptions, add_restoring_magnetizability,
    add_restoring_shieldings, magnetizability, nmr_shieldings, vibrational_circular_dichroism,
};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::apt::analytic_apt;
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::solvation::cpcmx::CpcmxMode;

const PARAMETERS: &str = "data/parameters";
const MODEL: MagneticModel = MagneticModel::LondonPhasePlusTmag;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).unwrap())
}

fn molecule(central: u8, multiplicity: usize) -> Molecule {
    let atoms = [(central, [0.03, 0.07, -0.143]), (1, [0.08, 1.489, 1.136]), (1, [-0.04, -1.43, 1.10])]
        .into_iter()
        .map(|(atomic_number, position)| Atom { atomic_number, position })
        .collect();
    Molecule::with_charge_and_multiplicity(atoms, 0, multiplicity as _).unwrap()
}

fn options(mode: CpcmxMode) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions {
        solvation: Some(SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", mode).unwrap()),
        ..GeneratedScfOptions::default()
    };
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

fn difference<'a>(
    left: impl IntoIterator<Item = &'a f64>,
    right: impl IntoIterator<Item = &'a f64>,
) -> f64 {
    left.into_iter().zip(right).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

/// `v·χ·v = −d²E/dB²` along `v`, with the total energy of runs in the field.
fn magnetizability_is_the_field_curvature(central: u8, multiplicity: usize) {
    let direction = [0.48, -0.6, 0.64];
    let (calculator, molecule) = (calculator(), molecule(central, multiplicity));
    let options = options(CpcmxMode::PostScf);
    let state = calculator.generate_scf_state(&molecule, options.clone()).unwrap();
    let conductor = magnetizability(&state, &options, MODEL, ExchangeAntisym::TracePairing).unwrap();
    let mut total = conductor.clone();
    add_restoring_magnetizability(&calculator, &molecule, &options, &mut total).unwrap();
    let along = |tensor: &[[f64; 3]; 3]| -> f64 {
        (0..3)
            .flat_map(|a| (0..3).map(move |b| (a, b)))
            .map(|(a, b)| direction[a] * tensor[a][b] * direction[b])
            .sum()
    };
    let energy = |strength: f64| {
        let mut request = MagneticFieldRequest::new(direction.map(|v| strength * v));
        request.options.scf.energy_tolerance = 1.0e-12;
        request.options.scf.residual_tolerance = 1.0e-10;
        // The spin term is linear in |B| and no part of the susceptibility.
        request.options.include_spin_zeeman = false;
        let mut options = options.clone();
        options.magnetic_field = Some(request);
        calculator.calculate_with_generated_state(&molecule, options).unwrap().0.energy.total()
    };
    let middle = energy(0.0);
    let curvature =
        |step: f64| -(energy(step) + energy(-step) - 2.0 * middle) / (step * step);
    let (coarse, fine) = (curvature(0.4), curvature(0.2));
    let reference = fine + (fine - coarse) / 3.0;
    let restoring = along(&total.chi) - along(&conductor.chi);
    let error = (along(&total.chi) - reference).abs();
    let missing = (along(&conductor.chi) - reference).abs();
    eprintln!(
        "Z = {central}: chi {:.5e}, reference {reference:.5e}, error {error:.2e}, restoring part \
         {restoring:.3e}, step term {:.2e}",
        along(&total.chi),
        (fine - coarse).abs()
    );
    // The energies carry about 1e-12 Eh, four of them over h² = 0.04 give
    // 1e-10. The extrapolation removes the h² term up to a relative h².
    let tolerance = 3.0e-10 + 0.04 * (fine - coarse).abs();
    assert!(missing > 10.0 * tolerance, "the fixture does not resolve the restoring part");
    assert!(error < tolerance, "error {error:e}, tolerance {tolerance:e}");
    assert!(total.warnings.iter().any(|line| line.contains("CPCM-X post-SCF")));
}

#[test]
fn closed_shell_magnetizability() {
    magnetizability_is_the_field_curvature(8, 1);
}

#[test]
fn doublet_magnetizability() {
    magnetizability_is_the_field_curvature(7, 2);
}

/// The post-SCF value is the self-consistent one through first order in the
/// restoring free energy, the conductor value through zeroth order.
#[test]
fn shielding_follows_the_self_consistent_model_through_first_order() {
    let (calculator, molecule) = (calculator(), molecule(8, 1));
    let shieldings = |mode| {
        let options = options(mode);
        let state = calculator.generate_scf_state(&molecule, options.clone()).unwrap();
        (nmr_shieldings(&state, &options, MODEL).unwrap(), options)
    };
    let flat = |result: &gxtb_rs::magnetic::ShieldingResult| -> Vec<f64> {
        result.atoms.iter().flat_map(|atom| atom.sigma_ppm.into_iter().flatten()).collect()
    };
    let (consistent, consistent_options) = shieldings(CpcmxMode::SelfConsistent);
    let (conductor, post_options) = shieldings(CpcmxMode::PostScf);
    let mut total = conductor.clone();
    let solver = ResponseSolverConfig::default();
    add_restoring_shieldings(&calculator, &molecule, &post_options, &solver, &mut total).unwrap();
    let zeroth = difference(&flat(&conductor), &flat(&consistent));
    let first = difference(&flat(&total), &flat(&consistent));
    eprintln!("shielding / ppm: conductor {zeroth:.3e}, post-SCF {first:.3e} from the SCF mode");
    assert!(zeroth > 1.0e-2);
    assert!(first < 0.2 * zeroth, "{first:e} against {zeroth:e}");
    // The breakdown belongs to the conductor density and leaves the total.
    assert!(conductor.atoms.iter().all(|atom| atom.breakdown.is_some()));
    assert!(total.atoms.iter().all(|atom| atom.breakdown.is_none()));
    // Another mode is returned as it came.
    let mut same = consistent.clone();
    add_restoring_shieldings(&calculator, &molecule, &consistent_options, &solver, &mut same).unwrap();
    assert_eq!(flat(&same), flat(&consistent));
    assert_eq!(same.warnings, consistent.warnings);
}

/// The VCD uses the dipole derivative of the total energy and says which
/// tensor stays with the conductor density.
#[test]
fn vcd_takes_the_total_dipole_derivative() {
    let (calculator, molecule) = (calculator(), molecule(8, 1));
    let run = |mode| {
        let options = options(mode);
        vibrational_circular_dichroism(&calculator, &molecule, &options, &VcdOptions::default())
            .unwrap()
    };
    let spectrum = run(CpcmxMode::PostScf);
    let post = options(CpcmxMode::PostScf);
    let total = analytic_apt(&calculator, &molecule, &post).unwrap();
    let conductor = analytic_apt(
        &calculator,
        &molecule,
        &GeneratedScfOptions {
            solvation: Some(SolvationRequest::cpcm_from_dielectric(PARAMETERS, 1.0e30).unwrap()),
            ..post
        },
    )
    .unwrap();
    let error = difference(spectrum.apt.iter().flatten(), total.iter().flatten());
    let restoring = difference(conductor.iter().flatten(), total.iter().flatten());
    eprintln!("VCD polar tensor: error {error:.2e}, restoring part {restoring:.2e}");
    assert!(restoring > 1.0e-3 && error < 1.0e-9);
    let named = |lines: &[String]| lines.iter().any(|line| line.contains("axial tensor"));
    assert!(named(&spectrum.warnings));
    assert!(!named(&run(CpcmxMode::SelfConsistent).warnings));
}
