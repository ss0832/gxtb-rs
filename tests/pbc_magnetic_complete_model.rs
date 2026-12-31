// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The magnetic Γ SCF with the AES moments, the H0 anisotropy and a finite
//! electronic temperature: the zero-flux limit, the molecular limit and a
//! rigid translation.

use gxtb_rs::magnetic::commensurate::{
    CommensurateFlux, FluxRequest, field_from_flux, periodic_magnetic_gamma_scf,
    periodic_magnetic_gamma_unrestricted_scf,
};
use gxtb_rs::magnetic::field::{MagneticFieldOptions, magnetic_field_scf};
use gxtb_rs::magnetic::scf_complex::ComplexScfOptions;
use gxtb_rs::{
    Atom, GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Lattice, Molecule,
    ParameterStore, Result,
};

const KT: f64 = 0.03;

fn atoms(rows: &[(u8, [f64; 3])], shift: [f64; 3]) -> Vec<Atom> {
    rows.iter()
        .map(|&(atomic_number, position)| Atom {
            atomic_number,
            position: std::array::from_fn(|axis| position[axis] + shift[axis]),
        })
        .collect()
}

const WATER: [(u8, [f64; 3]); 3] = [
    (8, [0.18, -0.04, 0.12]),
    (1, [1.96, 0.17, 0.51]),
    (1, [-0.29, 1.70, 0.34]),
];
const AMIDOGEN: [(u8, [f64; 3]); 3] = [
    (7, [0.18, -0.04, 0.12]),
    (1, [1.96, 0.17, 0.51]),
    (1, [-0.19, 1.70, 0.34]),
];

fn options(aes: bool, anisotropy: bool, kt: f64) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions {
        include_derivative_buffers: false,
        include_aes: aes,
        include_h0_anisotropy: anisotropy,
        include_d4: false,
        ..GeneratedScfOptions::default()
    };
    options.scf.energy_tolerance = 1e-13;
    options.scf.density_tolerance = 1e-10;
    options.scf.residual_tolerance = 1e-10;
    options.scf.electronic_kt = Some(kt);
    options
}

fn controls(kt: f64) -> ComplexScfOptions {
    ComplexScfOptions {
        energy_tolerance: 1e-13,
        residual_tolerance: 1e-10,
        electronic_kt: kt,
        ..ComplexScfOptions::default()
    }
}

fn calculator() -> Result<GxtbCalculator> {
    Ok(GxtbCalculator::new(ParameterStore::from_path(
        "data/parameters",
    )?))
}

/// The electronic energy at `flux`; either spin treatment.
fn energy(state: &GeneratedScfState, flux: CommensurateFlux, kt: f64) -> Result<f64> {
    if state.unrestricted_scf.is_some() {
        let result = periodic_magnetic_gamma_unrestricted_scf(state, flux, (0, 1), &controls(kt))?;
        assert!(result.scf.converged, "{:?}", result.scf.warnings);
        assert!(
            result
                .zero_field_anisotropy_difference
                .is_none_or(|x| x < 1e-10)
        );
        Ok(result.scf.energy)
    } else {
        let result = periodic_magnetic_gamma_scf(state, flux, (0, 1), &controls(kt))?;
        assert!(result.scf.converged, "{:?}", result.scf.warnings);
        assert!(
            result
                .zero_field_anisotropy_difference
                .is_none_or(|x| x < 1e-10)
        );
        Ok(result.scf.energy)
    }
}

fn check_dilute(
    label: &str,
    rows: &[(u8, [f64; 3])],
    multiplicity: u8,
    (aes, anisotropy, kt): (bool, bool, f64),
) -> Result<f64> {
    let calculator = calculator()?;
    let molecule = Molecule::with_charge_and_multiplicity(atoms(rows, [0.0; 3]), 0, multiplicity)?;
    let lattice = Lattice::new([[128.0, 0.0, 0.0], [0.0, 132.0, 0.0], [0.0, 0.0, 136.0]])?;
    let area = 128.0 * 132.0;
    let flux = FluxRequest::Fraction {
        numerator: 16,
        denominator: 1,
    }
    .resolve(area, 1, 1e-12)?;
    let scf = options(aes, anisotropy, kt);
    let molecular = calculator.generate_scf_state(&molecule, scf.clone())?;
    let periodic = calculator.generate_scf_state(&molecule.clone().with_cell(lattice), scf)?;
    assert!(molecular.scc_converged && periodic.scc_converged);
    let zero = energy(&periodic, CommensurateFlux::zero(area), kt)?;
    let driven = energy(&periodic, flux, kt)?;
    let london = magnetic_field_scf(
        &molecular,
        &molecular.scc_options,
        [0.0, 0.0, field_from_flux(16.0, area)],
        &MagneticFieldOptions {
            include_spin_zeeman: false,
            scf: controls(kt),
            ..MagneticFieldOptions::default()
        },
    )?;
    assert!(london.converged, "{:?}", london.warnings);
    let target = london.breakdown.magnetic.expect("molecular field response");
    let zero_error = zero - periodic.scf.energy_electronic;
    // The thermal filling of the reference conserves the electron number to its
    // own tolerance only; the magnetic SCF conserves it to rounding. The
    // energies differ by the Fermi level times that number.
    let defect = periodic.scf.density.trace_product(&periodic.overlap)?
        - periodic.electronic_state.electron_count.expect("electrons") as f64;
    println!(
        "{label}: zero flux {zero_error:e} (electron defect {defect:e}), induced {:.12e}, molecular {target:.12e} Eh, difference {:e}",
        driven - zero,
        driven - zero - target
    );
    assert!(zero_error.abs() < 1e-9 + defect.abs());
    assert!(target.abs() > 1e-7 && (driven - zero - target).abs() < 1e-8);
    Ok(driven - zero)
}

#[test]
fn dilute_restricted_operators_match_the_molecular_field_scf() -> Result<()> {
    let bare = check_dilute(
        "water, no AES or anisotropy",
        &WATER,
        1,
        (false, false, 0.0),
    )?;
    let aes = check_dilute("water, AES", &WATER, 1, (true, false, 0.0))?;
    let anisotropy = check_dilute("water, anisotropy", &WATER, 1, (false, true, 0.0))?;
    let full = check_dilute("water, both at finite kT", &WATER, 1, (true, true, KT))?;
    // Each operator must move the field response by more than the tolerance.
    for other in [aes, anisotropy, full] {
        assert!((other - bare).abs() > 1e-8, "{other:e} against {bare:e}");
    }
    Ok(())
}

#[test]
fn dilute_unrestricted_operators_match_the_molecular_field_scf() -> Result<()> {
    check_dilute("amidogen, both", &AMIDOGEN, 2, (true, true, 0.0))?;
    check_dilute(
        "amidogen, both at finite kT",
        &AMIDOGEN,
        2,
        (true, true, KT),
    )?;
    Ok(())
}

/// A dense crystal at a third of a flux quantum per primitive cell, where the
/// phases of the neighbouring images all contribute.
fn dense(shift: [f64; 3], kt: f64) -> Result<f64> {
    let lattice = Lattice::new([[6.4, 0.0, 0.0], [0.35, 6.9, 0.0], [0.0, 0.0, 7.1]])?;
    let primitive = Molecule::new(atoms(&WATER, shift), 0)?.with_cell(lattice);
    let supercell = gxtb_rs::phonon::supercell::build_supercell(&primitive, [3, 1, 1])?;
    let state = calculator()?.generate_scf_state(&supercell.molecule, options(true, true, kt))?;
    assert!(state.scc_converged);
    let flux = FluxRequest::Fraction {
        numerator: 1,
        denominator: 3,
    }
    .resolve(6.4 * 6.9, 3, 1e-12)?;
    energy(&state, flux, kt)
}

/// A translation in the flux plane moves the crystal through the gauge. The
/// lattice translations and any translation along the field leave the
/// boundary phases, and so the energy, unchanged.
#[test]
fn dense_crystal_is_invariant_under_the_allowed_translations() -> Result<()> {
    for kt in [0.0, KT] {
        let reference = dense([0.0; 3], kt)?;
        for shift in [[0.0, 0.0, 1.3], [6.4, 0.0, 0.0], [0.35, 6.9, 0.0]] {
            let moved = dense(shift, kt)?;
            println!(
                "dense water kT {kt}, shift {shift:?}: {:e}",
                moved - reference
            );
            assert!((moved - reference).abs() < 1e-9);
        }
    }
    Ok(())
}
