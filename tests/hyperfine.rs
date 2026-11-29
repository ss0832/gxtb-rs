// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Hyperfine A tensors through the PUBLIC API: the C-9 identity, the
//! closed-shell zero gate with its non-vacuity partner, the typed dipolar
//! deferral, and the unknown-isotope skip. The closed-form unit gates and the
//! rotation gate live next to the implementation (`src/magnetic/hyperfine.rs`).

use gxtb_rs::magnetic::{
    DipolarPart, default_isotope, hyperfine_couplings, hyperfine_couplings_from_state,
    spin_density_at_nuclei, spin_density_at_nuclei_from_orbital_sets,
};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::{
    Atom, CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn scf_options() -> GeneratedScfOptions {
    GeneratedScfOptions {
        include_derivative_buffers: false,
        ..GeneratedScfOptions::default()
    }
}

fn water() -> Molecule {
    Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water geometry")
}

fn water_cation() -> Molecule {
    Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 2).expect("H2O+ doublet")
}

fn relative_difference(a: f64, b: f64) -> f64 {
    let scale = a.abs().max(b.abs()).max(1.0e-300);
    (a - b).abs() / scale
}

#[test]
fn water_cation_full_pipeline_reports_couplings_and_defers_dipolar() {
    let calculator = calculator();
    let molecule = water_cation();
    let options = scf_options();
    let state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("H2O+ SCF");
    let result = hyperfine_couplings(
        calculator.parameters(),
        &molecule,
        &options,
        &state.electronic_state,
    )
    .expect("hyperfine");

    assert_eq!(result.atoms.len(), molecule.len());
    assert_eq!(result.two_s_z, 1.0);
    for atom in &result.atoms {
        assert!(atom.spin_density.is_finite());
        let isotope = atom.isotope.expect("O and H both tabulated");
        let a_iso = atom.a_iso_mhz.expect("tabulated isotope has a value");
        assert!(a_iso.is_finite());
        assert!(
            a_iso.abs() > 0.0,
            "open-shell coupling must be nonzero for {} (atom {})",
            isotope.label,
            atom.atom_index
        );
        println!(
            "H2O+ atom {} ({}): rho_spin(R_N) = {:+.6e} a.u., A_iso = {:+.3} MHz",
            atom.atom_index, isotope.label, atom.spin_density, a_iso
        );
    }
    // The dipolar part is COMPUTED for molecular input (NMR integral families): one
    // traceless tensor per atom, and resolvably non-zero on the radical.
    match &result.dipolar {
        DipolarPart::Computed { tensors } => {
            assert_eq!(tensors.len(), result.atoms.len());
            let mut largest = 0.0_f64;
            for tensor in tensors {
                let t = tensor.spin_dipole_tensor;
                let trace = t[0][0] + t[1][1] + t[2][2];
                let scale = t
                    .iter()
                    .flatten()
                    .fold(0.0_f64, |worst, value| worst.max(value.abs()));
                largest = largest.max(scale);
                assert!(
                    trace.abs() <= 1.0e-12 * scale.max(1.0),
                    "atom {}: traceless spin-dipole tensor, trace {trace:.3e} (scale {scale:.3e})",
                    tensor.atom_index
                );
            }
            assert!(
                largest > 1.0e-4,
                "H2O+ must carry a resolvable dipolar tensor: max |T| = {largest:.3e}"
            );
        }
        DipolarPart::Deferred { reason } => {
            panic!("molecular input must compute the dipolar part, got a deferral: {reason}")
        }
    }
}

/// Gate C-9 through the public API: spin density via the density-matrix
/// operator pipeline vs direct |psi(R_N)|^2 summation from the SAME MO
/// coefficients, <= 1e-10 relative.
#[test]
fn c9_identity_holds_through_the_public_api() {
    let calculator = calculator();
    let molecule = water_cation();
    let options = scf_options();
    let state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("H2O+ SCF");
    let analysis = state
        .electronic_state
        .orbital_analysis()
        .expect("orbital analysis");
    let alpha = analysis.alpha.as_ref().expect("alpha orbitals");
    let beta = analysis.beta.as_ref().expect("beta orbitals");

    // Spin density matrix built from the SAME coefficients (P = C occ C^T per
    // channel), pushed through the operator pipeline.
    let nao = alpha.coefficients.nrows();
    let mut delta = Matrix::zeros(nao, nao);
    for (set, sign) in [(alpha, 1.0), (beta, -1.0)] {
        for (p, &occ) in set.occupations.iter().enumerate() {
            if occ == 0.0 {
                continue;
            }
            for mu in 0..nao {
                let c_mu = set.coefficients[(mu, p)];
                for nu in 0..nao {
                    delta[(mu, nu)] += sign * occ * c_mu * set.coefficients[(nu, p)];
                }
            }
        }
    }
    let mut mo_state = state.electronic_state.clone();
    mo_state.alpha_density = Some(delta);
    mo_state.beta_density = Some(Matrix::zeros(nao, nao));

    let pipeline = spin_density_at_nuclei(calculator.parameters(), &molecule, &options, &mo_state)
        .expect("operator pipeline");
    let direct = spin_density_at_nuclei_from_orbital_sets(
        calculator.parameters(),
        &molecule,
        &options,
        alpha,
        beta,
    )
    .expect("direct MO summation");
    let mut worst = 0.0_f64;
    for (atom, (a, b)) in pipeline.iter().zip(direct.iter()).enumerate() {
        let diff = relative_difference(*a, *b);
        worst = worst.max(diff);
        // Threshold: the C-9 gate demands <= 1e-10 relative (same
        // coefficients, two code paths; measured at rounding level).
        assert!(diff <= 1.0e-10, "atom {atom}: {a:e} vs {b:e} ({diff:e})");
        assert!(a.abs() > 0.0, "atom {atom}: identity is vacuous at zero");
    }
    println!("C-9 identity: max relative difference {worst:.3e} (gate 1e-10)");
}

#[test]
fn closed_shell_water_has_exactly_zero_couplings() {
    let calculator = calculator();
    let molecule = water();
    let options = scf_options();
    let state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("H2O SCF");
    let result = hyperfine_couplings(
        calculator.parameters(),
        &molecule,
        &options,
        &state.electronic_state,
    )
    .expect("hyperfine");
    assert_eq!(result.two_s_z, 0.0);
    for atom in &result.atoms {
        // EXACT zeros: a restricted state's spin density is identically zero.
        assert_eq!(atom.spin_density, 0.0, "atom {}", atom.atom_index);
        assert_eq!(atom.a_iso_mhz, Some(0.0), "atom {}", atom.atom_index);
    }
    // Non-vacuity of the zero gate is the cation test above: the same
    // geometry as a radical gives nonzero couplings.
}

/// Elements without a tabulated magnetic isotope get a typed skip
/// (isotope: None, a_iso_mhz: None) while the spin density is still reported.
#[test]
fn unknown_isotope_atoms_are_skipped_with_typed_none() {
    assert!(default_isotope(2).is_none(), "He is not tabulated");
    assert!(default_isotope(1).is_some());
    assert!(default_isotope(8).is_some());

    let calculator = calculator();
    let options = scf_options();
    let helium = Molecule::new(
        vec![Atom {
            atomic_number: 2,
            position: [0.0; 3],
        }],
        0,
    )
    .expect("He atom");
    let state = calculator
        .generate_scf_state(&helium, options.clone())
        .expect("He SCF");
    let result = hyperfine_couplings(
        calculator.parameters(),
        &helium,
        &options,
        &state.electronic_state,
    )
    .expect("hyperfine");
    assert!(result.atoms[0].isotope.is_none());
    assert_eq!(result.atoms[0].a_iso_mhz, None);
    assert_eq!(result.atoms[0].spin_density, 0.0);
}

/// The H-atom diagnostic through the public API (a PRINT, not a gate): the
/// exact value is 1420.4 MHz. A Gaussian basis has no nuclear cusp, so the
/// contact density is uncontrolled; the q-vSZP H s-contraction is dominated
/// by tight primitives and measures an ~1.5x OVERSHOOT (2162 MHz).
#[test]
fn hydrogen_atom_diagnostic_print() {
    let calculator = calculator();
    let options = scf_options();
    let hydrogen = Molecule::with_charge_and_multiplicity(
        vec![Atom {
            atomic_number: 1,
            position: [0.0; 3],
        }],
        0,
        2,
    )
    .expect("H atom");
    let state = calculator
        .generate_scf_state(&hydrogen, options.clone())
        .expect("H SCF");
    let result = hyperfine_couplings(
        calculator.parameters(),
        &hydrogen,
        &options,
        &state.electronic_state,
    )
    .expect("hyperfine");
    let a = result.atoms[0].a_iso_mhz.expect("1H tabulated");
    println!(
        "H-atom diagnostic: A_iso(1H) = {a:.1} MHz vs exact 1420.4 MHz (ratio {:.3}) — \
         a Gaussian basis has no nuclear cusp, so the contact density is uncontrolled; \
         the q-vSZP H s-contraction (tight primitives, not variationally tied to the \
         free atom) OVERSHOOTS the exact |psi(0)|^2 = 1/pi here. Not a unit error: the \
         constant chain is anchored by the closed-form 1422.81 MHz gate in the lib \
         tests, and quadrature of the same AO point values reproduces the production \
         overlap matrix.",
        a / 1_420.405_751_768
    );
    assert!(a > 0.0 && a < 4000.0, "diagnostic sanity bracket: {a} MHz");
}

#[test]
fn hyperfine_uses_the_basis_after_the_outer_charge_iteration() {
    let calculator = calculator();
    let molecule = water_cation();
    let ordinary = scf_options();
    let initial = calculator
        .generate_scf_state(&molecule, ordinary.clone())
        .unwrap();
    // Seed a different distribution with the same total charge so the
    // comparison exercises a resolved contraction change on this cation.
    let mut first_basis = initial.basis_q_input;
    first_basis[0] += 0.25;
    first_basis[1] -= 0.125;
    first_basis[2] -= 0.125;
    let initial_options = GeneratedScfOptions {
        initial_charges: Some(first_basis.clone()),
        ..ordinary
    };
    let options = GeneratedScfOptions {
        iterate_qvszp_basis_charges: true,
        ..initial_options.clone()
    };
    let state = calculator
        .generate_scf_state(&molecule, options.clone())
        .unwrap();
    assert!(state.scc_converged && state.scf.converged);
    assert!(state.scc_cycles > 1);
    let basis_change = first_basis
        .iter()
        .zip(&state.basis_q_input)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    assert!(basis_change > 0.01);
    let report = hyperfine_couplings_from_state(&state).unwrap();
    let frozen_options = GeneratedScfOptions {
        initial_charges: Some(state.basis_q_input.clone()),
        ..initial_options.clone()
    };
    // Independently rebuild the AO contraction with the final charge
    // drivers. Both reference contractions use the fixed final density.
    let expected = hyperfine_couplings(
        calculator.parameters(),
        &molecule,
        &frozen_options,
        &state.electronic_state,
    )
    .unwrap();
    let first_guess = hyperfine_couplings(
        calculator.parameters(),
        &molecule,
        &initial_options,
        &state.electronic_state,
    )
    .unwrap();
    let missed_contact = report
        .atoms
        .iter()
        .zip(&first_guess.atoms)
        .map(|(a, b)| (a.spin_density - b.spin_density).abs())
        .fold(0., f64::max);
    assert!(missed_contact > 1e-6);
    for (actual, reference) in report.atoms.iter().zip(&expected.atoms) {
        assert!((actual.spin_density - reference.spin_density).abs() < 1e-12);
        assert!((actual.a_iso_mhz.unwrap() - reference.a_iso_mhz.unwrap()).abs() < 1e-9);
    }
    let dipolar = |report: &gxtb_rs::magnetic::HyperfineResult| {
        let DipolarPart::Computed { tensors } = &report.dipolar else {
            panic!("molecular hyperfine requires anisotropic tensors");
        };
        tensors
            .iter()
            .flat_map(|t| t.spin_dipole_tensor.into_iter().flatten())
            .collect::<Vec<_>>()
    };
    let raw = dipolar(&report);
    let expected_dipolar = dipolar(&expected);
    let first_guess_dipolar = dipolar(&first_guess);
    assert_eq!(raw.len(), 27);
    assert!(
        raw.iter()
            .zip(expected_dipolar)
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
    let missed_dipolar = raw
        .iter()
        .zip(first_guess_dipolar)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    assert!(missed_dipolar > 1e-6);
    let legacy = hyperfine_couplings(
        calculator.parameters(),
        &molecule,
        &options,
        &state.electronic_state,
    )
    .unwrap_err();
    assert!(
        legacy
            .to_string()
            .contains("requires the generated SCF state")
    );
    println!(
        "H2O+ final q-vSZP shift {basis_change:.9e}, first-guess differences in contact \
         {missed_contact:.9e} and dipolar {missed_dipolar:.9e} bohr^-3"
    );
}


#[test]
fn fermi_contact_normalizes_the_spin_density_before_unit_conversion() {
    use gxtb_rs::magnetic::hyperfine::a_iso_mhz;

    // Hydrogen isotope and CODATA 2022 unit chain, evaluated independently
    // to 64 decimal digits and multiplied by the exact spin ratio 1/8.
    let exact = 558.7352291384237;
    let mut worst = 0.0_f64;
    for binary_exponent in [-1000,0,1020] {
        for sign in [-1.0,1.0] {
            let spin = sign * 2.0_f64.powi(binary_exponent);
            let actual = a_iso_mhz(1,spin/8.0,spin).unwrap().unwrap();
            println!("spin scale 2^{binary_exponent}, hydrogen contact {actual:.12} MHz");
            assert!(actual.is_finite());
            worst = worst.max((actual/exact-1.0).abs());
        }
    }
    assert_eq!(a_iso_mhz(1,0.0,0.0).unwrap(), Some(0.0));
    assert!(matches!(a_iso_mhz(1,0.125,0.0), Err(gxtb_rs::GxtbError::InvalidInput(_))));
    assert!(matches!(a_iso_mhz(1,f64::INFINITY,1.0), Err(gxtb_rs::GxtbError::InvalidInput(_))));
    println!("per-spin Fermi contact worst relative error {worst:.3e}");
    assert!(worst < 3.0e-13);
}
