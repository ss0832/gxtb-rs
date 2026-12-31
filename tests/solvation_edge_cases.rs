// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Boundary values, degenerate systems, invalid input and the separate effect
//! of each routing condition for the solvent derivatives.
//! `tests/solvation-requirements.md` says which requirement each test covers.

use gxtb_rs::GxtbError;
use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::{GeneratedScfOptions, RoksDriver, restricted_open_shell_gradient};
use gxtb_rs::magnetic::MagneticFieldRequest;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::analytic_hyperpolarizability;
use gxtb_rs::response::apt::analytic_apt;
use gxtb_rs::response::cubic_force::analytic_third_derivatives_along;
use gxtb_rs::response::mrsf::hessian::restricted_open_shell_hessian;
use gxtb_rs::response::polarizability::static_polarizability;
use gxtb_rs::response::quartic_force::Slot;
use gxtb_rs::response::raman::{analytic_raman_applies, analytic_raman_tensor};
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::solvation::cosmors::ParameterProvenance;
use gxtb_rs::solvation::cpcmx::CpcmxMode;
use gxtb_rs::spin::generalized_ks::molecular_gks;

const PARAMETERS: &str = "data/parameters";

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).unwrap())
}

fn system(atoms: &[(u8, [f64; 3])], charge: i32, multiplicity: usize) -> Molecule {
    let atoms =
        atoms.iter().map(|&(atomic_number, position)| Atom { atomic_number, position }).collect();
    Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity as _).unwrap()
}

const WATER: [(u8, [f64; 3]); 3] =
    [(8, [0.03, 0.07, -0.143]), (1, [0.08, 1.489, 1.136]), (1, [-0.04, -1.43, 1.10])];

fn post() -> SolvationRequest {
    SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", CpcmxMode::PostScf).unwrap()
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions {
        solvation: Some(post()),
        include_derivative_buffers: false,
        ..GeneratedScfOptions::default()
    };
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

fn dipole(molecule: &Molecule, options: &GeneratedScfOptions) -> [f64; 3] {
    calculator()
        .calculate_with_generated_state(molecule, options.clone())
        .unwrap()
        .0
        .dipole
        .unwrap()
}

fn difference<'a>(
    left: impl IntoIterator<Item = &'a f64>,
    right: impl IntoIterator<Item = &'a f64>,
) -> f64 {
    left.into_iter().zip(right).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

/// A singlet solved in two spin channels is the closed shell. Every property
/// then runs the open-shell routes, which share only the energy functional
/// with the closed-shell ones. Both sides solve to 1e-10, and the largest
/// tensor entries are of order ten.
#[test]
fn two_spin_channels_reproduce_the_closed_shell() {
    let (calculator, molecule) = (calculator(), system(&WATER, 0, 1));
    let closed = options();
    let mut open = options();
    open.force_unrestricted = true;
    let moments = difference(&dipole(&molecule, &closed), &dipole(&molecule, &open));
    let alpha = |options| static_polarizability(&calculator, &molecule, options).unwrap().tensor;
    let alphas = difference(alpha(&closed).iter().flatten(), alpha(&open).iter().flatten());
    let apt = |options| analytic_apt(&calculator, &molecule, options).unwrap();
    let tensors = difference(apt(&closed).iter().flatten(), apt(&open).iter().flatten());
    let raman = |options| analytic_raman_tensor(&calculator, &molecule, options).unwrap();
    let (first, second) = (raman(&closed), raman(&open));
    let flat = |tensor: &gxtb_rs::response::raman::RamanDerivatives| -> Vec<f64> {
        tensor.dalpha_dr.iter().flatten().flatten().copied().collect()
    };
    let ramans = difference(&flat(&first), &flat(&second));
    eprintln!("dipole {moments:.2e}, alpha {alphas:.2e}, APT {tensors:.2e}, Raman {ramans:.2e}");
    assert!(moments < 1.0e-8 && alphas < 1.0e-6 && tensors < 1.0e-7 && ramans < 1.0e-5);
}

/// A rigid shift `d` moves the dipole of an ion by `Q d` and the polar
/// tensor sums to `Q` over the atoms: the restoring charge response to a
/// uniform field moves no net charge. The cavity grid moves with the atoms,
/// so both hold to the solver tolerance.
#[test]
fn an_ion_keeps_the_translation_rules() {
    let calculator = calculator();
    let hydronium = [
        (8, [0.02, -0.01, 0.14]),
        (1, [0.05, 1.77, -0.38]),
        (1, [1.55, -0.91, -0.41]),
        (1, [-1.52, -0.86, -0.35]),
    ];
    let shift = [1.3, -0.7, 2.1];
    let moved = hydronium.map(|(z, r)| (z, std::array::from_fn(|axis| r[axis] + shift[axis])));
    let here = system(&hydronium, 1, 1);
    let (first, second) = (dipole(&here, &options()), dipole(&system(&moved, 1, 1), &options()));
    for axis in 0..3 {
        assert!((second[axis] - first[axis] - shift[axis]).abs() < 1.0e-7);
    }
    let tensor = analytic_apt(&calculator, &here, &options()).unwrap();
    for gamma in 0..3 {
        for axis in 0..3 {
            let sum: f64 = (0..4).map(|atom| tensor[3 * atom + axis][gamma]).sum();
            let expected = if gamma == axis { 1.0 } else { 0.0 };
            assert!((sum - expected).abs() < 1.0e-7, "{gamma}{axis}: {sum}");
        }
    }
}

/// A free atom has a filled degenerate shell, no moment, no force and a polar
/// tensor of zero. The 110-point grid has octahedral symmetry, so none of the
/// zeros needs a tolerance beyond rounding of the solves.
#[test]
fn a_neutral_atom_has_no_moments() {
    let atom = system(&[(10, [0.4, -0.2, 0.7])], 0, 1);
    let mut options = options();
    options.include_derivative_buffers = true;
    let result = calculator().calculate_with_generated_state(&atom, options.clone()).unwrap().0;
    assert!(result.gradient.iter().flatten().all(|g| g.abs() < 1.0e-8));
    assert!(result.dipole.unwrap().iter().all(|mu| mu.abs() < 1.0e-8));
    let tensor = analytic_apt(&calculator(), &atom, &options).unwrap();
    assert!(tensor.iter().flatten().all(|value| value.abs() < 1.0e-7));
}

/// Degenerate occupied and virtual pairs (hydrogen cyanide) against the
/// displaced dipole. The step error of the reference, h² = 1e-6 times a
/// third derivative of order one, is removed once.
#[test]
fn a_linear_molecule_follows_its_displaced_dipole() {
    let at = |step: f64| {
        system(
            &[
                (1, [0.0, 0.3 * step, -3.05 - 0.4 * step]),
                (6, [0.2 * step, 0.0, -1.03]),
                (7, [-0.1 * step, 0.5 * step, 1.16 + 0.3 * step]),
            ],
            0,
            1,
        )
    };
    let direction = [[0.0, 0.3, -0.4], [0.2, 0.0, 0.0], [-0.1, 0.5, 0.3]];
    let tensor = analytic_apt(&calculator(), &at(0.0), &options()).unwrap();
    let central = |h: f64| -> [f64; 3] {
        let (plus, minus) = (dipole(&at(h), &options()), dipole(&at(-h), &options()));
        std::array::from_fn(|axis| (plus[axis] - minus[axis]) / (2.0 * h))
    };
    let (coarse, fine) = (central(1.0e-3), central(5.0e-4));
    for gamma in 0..3 {
        let analytic: f64 =
            direction.iter().flatten().zip(&tensor).map(|(v, row)| v * row[gamma]).sum();
        let reference = (4.0 * fine[gamma] - coarse[gamma]) / 3.0;
        assert!((analytic - reference).abs() < 1.0e-6, "{gamma}: {analytic} against {reference}");
    }
}

/// Two equal molecules 60 bohr apart: each keeps the moment it has alone.
/// Equal fragments exchange no charge, so what is left is the dipole field
/// `2 μ/R³ = 8e-6` au times a polarizability of six bohr³.
#[test]
fn distant_fragments_add_their_moments() {
    let copy = WATER.map(|(z, r)| (z, [r[0], r[1], r[2] + 60.0]));
    let both = [WATER, copy].concat();
    let (whole, single) =
        (dipole(&system(&both, 0, 1), &options()), dipole(&system(&WATER, 0, 1), &options()));
    for axis in 0..3 {
        let error = whole[axis] - 2.0 * single[axis];
        assert!(error.abs() < 1.0e-4, "{axis}: {error:.3e}");
    }
}

/// The energy alone, with the gradient, and the ROKS and spinor energies
/// carry a moment only where its density response is known.
#[test]
fn a_moment_comes_only_with_its_density_response() {
    let (calculator, amidogen) = (calculator(), {
        let mut atoms = WATER;
        atoms[0].0 = 7;
        system(&atoms, 0, 2)
    });
    let spinor = |gradient| molecular_gks(&calculator, &amidogen, options(), None, gradient);
    assert!(spinor(true).unwrap().dipole.is_some());
    assert!(spinor(false).unwrap().dipole.is_none());
    let mut conductor = options();
    conductor.solvation = Some(SolvationRequest::cpcm_from_dielectric(PARAMETERS, 1e30).unwrap());
    let plain = molecular_gks(&calculator, &amidogen, conductor, None, false).unwrap();
    assert!(plain.dipole.is_some(), "a variational energy needs no response");

    // Iterated basis charges have no field response at fractional occupation:
    // the energy is still reported, without a moment.
    let mut hot = options();
    hot.iterate_qvszp_basis_charges = true;
    hot.scf.electronic_kt = Some(5000.0 * gxtb_rs::scf::KT_PER_KELVIN);
    let water = system(&WATER, 0, 1);
    let result = calculator.calculate_with_generated_state(&water, hot.clone()).unwrap().0;
    assert!(result.energy.total().is_finite() && result.dipole.is_none());
    // Each of the two conditions alone leaves the moment.
    let mut cold = hot.clone();
    cold.scf.electronic_kt = None;
    let mut fixed = hot;
    fixed.iterate_qvszp_basis_charges = false;
    for options in [cold, fixed] {
        let result = calculator.calculate_with_generated_state(&water, options).unwrap().0;
        assert!(result.dipole.is_some());
    }
}

/// One SCF cycle leaves no stationary density. No route may report a
/// restoring response of it.
#[test]
fn an_unconverged_reference_is_refused() {
    let water = system(&WATER, 0, 1);
    for gradient in [false, true] {
        let mut options = options();
        options.scf.max_cycles = 1;
        options.include_derivative_buffers = gradient;
        let error = calculator().calculate_with_generated_state(&water, options);
        assert!(error.is_err(), "gradient {gradient}");
    }
    let mut options = options();
    options.scf.max_cycles = 1;
    assert!(analytic_apt(&calculator(), &water, &options).is_err());
    assert!(static_polarizability(&calculator(), &water, &options)
        .map_or(true, |alpha| !alpha.converged));
}

/// Each argument of the solvent selector alone, at and beyond its limits.
#[test]
fn the_solvent_selector_checks_every_argument() {
    let spec = |name: &str, mode| SolvationRequest::cpcmx_from_spec(PARAMETERS, name, mode);
    for mode in [None, Some("scf"), Some("post-scf"), Some("electrostatic")] {
        assert!(spec("water", mode).is_ok(), "{mode:?}");
        assert_eq!(
            spec("eps:78.4", mode).is_ok(),
            mode.is_none() || mode == Some("electrostatic"),
            "{mode:?}"
        );
    }
    assert!(spec("water", Some("post")).is_err());
    assert!(spec("no such solvent", Some("post-scf")).is_err());
    for value in ["", "abc", "nan", "inf", "0", "-3", "0.99"] {
        assert!(spec(&format!("eps:{value}"), None).is_err(), "eps:{value}");
    }
    let at = |temperature| {
        SolvationRequest::cpcmx_with_options(
            PARAMETERS,
            "water",
            CpcmxMode::PostScf,
            ParameterProvenance::Gtb,
            temperature,
        )
    };
    for temperature in [0.0, -298.15, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(at(temperature).is_err(), "{temperature}");
    }
    assert!(at(273.15).is_ok());
}

/// The solvent models are molecular. The cell alone turns each of them off.
#[test]
fn a_cell_is_refused() {
    let cell = system(&WATER, 0, 1)
        .with_cell(Lattice::new([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]).unwrap());
    assert!(calculator().calculate_with_generated_state(&cell, options()).is_err());
    assert!(analytic_apt(&calculator(), &cell, &options()).is_err());
    assert!(static_polarizability(&calculator(), &cell, &options()).is_err());
}

/// Malformed directions of the mixed derivatives, one defect at a time.
#[test]
fn mixed_derivatives_check_their_directions() {
    let (calculator, water) = (calculator(), system(&WATER, 0, 1));
    let good = vec![[0.3, -0.2, 0.5], [0.1, 0.4, -0.3], [-0.6, 0.2, 0.1]];
    let run = |pattern: Vec<[f64; 3]>, triples: &[[Slot; 3]]| {
        analytic_third_derivatives_along(
            &calculator,
            &water,
            &options(),
            &Default::default(),
            &[pattern],
            triples,
        )
    };
    let triple = [[Slot::Pattern(0), Slot::Field(0), Slot::Field(2)]];
    let value = run(good.clone(), &triple).unwrap().values[0];
    assert!(value.is_finite() && value.abs() > 1.0e-3);
    assert!(run(good.clone(), &[]).is_err(), "no request");
    assert!(run(good[..2].to_vec(), &triple).is_err(), "a pattern of two atoms");
    for bad in [f64::NAN, f64::INFINITY] {
        let mut pattern = good.clone();
        pattern[1][2] = bad;
        assert!(run(pattern, &triple).is_err(), "{bad}");
    }
    for slot in [Slot::Pattern(1), Slot::Field(3), Slot::Strain(0)] {
        assert!(run(good.clone(), &[[slot, Slot::Field(0), Slot::Field(1)]]).is_err(), "{slot:?}");
    }
    // A pattern that moves nothing has zero derivatives.
    let still = run(vec![[0.0; 3]; 3], &triple).unwrap().values[0];
    assert!(still.abs() < 1.0e-9, "{still}");
}

/// The analytic Raman tensor applies to both spin references at any
/// occupation. An iterated basis alone, or a cell alone, sends the caller to
/// another route.
#[test]
fn raman_applies_condition_by_condition() {
    let water = system(&WATER, 0, 1);
    let applies = |options: &GeneratedScfOptions| analytic_raman_applies(&water, options).is_ok();
    assert!(applies(&options()));
    let mut open = options();
    open.force_unrestricted = true;
    assert!(applies(&open));
    let mut hot = options();
    hot.scf.electronic_kt = Some(0.03);
    assert!(applies(&hot));
    let mut iterated = options();
    iterated.iterate_qvszp_basis_charges = true;
    assert!(!applies(&iterated));
}

/// The nonlinear response covers real collinear references with fixed basis
/// charges. Each exclusion acts alone.
#[test]
fn the_first_hyperpolarizability_names_its_exclusions() {
    let (calculator, water) = (calculator(), system(&WATER, 0, 1));
    let run = |options: &GeneratedScfOptions| {
        analytic_hyperpolarizability(&calculator, &water, options)
    };
    assert!(run(&options()).is_ok());
    let mut iterated = options();
    iterated.iterate_qvszp_basis_charges = true;
    let mut magnetic = options();
    magnetic.magnetic_field = Some(MagneticFieldRequest::new([0.0, 0.0, 0.01]));
    for options in [iterated, magnetic] {
        assert!(matches!(run(&options), Err(GxtbError::NotImplemented { .. })));
    }
}

/// A triplet with two equal open shells and an even spin population: the ROKS
/// restoring Hessian keeps the translation sum rule, which no part of its
/// assembly imposes. The bound is the asymmetry of the conductor Hessian,
/// 1e-7, raised by the difference in the strength.
#[test]
fn a_triplet_restoring_hessian_has_no_net_force() {
    let methylene = system(
        &[(6, [0.0, 0.03, 0.2]), (1, [0.05, 1.87, -0.61]), (1, [-0.02, -1.85, -0.58])],
        0,
        3,
    );
    let mut options = options();
    options.include_derivative_buffers = true;
    let hessian =
        restricted_open_shell_hessian(&calculator(), &methylene, &options, 1.0e-10).unwrap();
    for column in 0..9 {
        for axis in 0..3 {
            let sum: f64 = (0..3).map(|atom| hessian.matrix[(3 * atom + axis, column)]).sum();
            assert!(sum.abs() < 1.0e-6, "{axis} {column}: {sum:.3e}");
        }
    }
    assert!(hessian.asymmetry < 1.0e-6, "{:.3e}", hessian.asymmetry);
    let gradient = restricted_open_shell_gradient(
        &calculator(), &methylene, &options, 1.0e-10, RoksDriver::Both,
    )
    .unwrap()
    .1;
    assert_eq!(hessian.energy_total, gradient.energy_total);
}
