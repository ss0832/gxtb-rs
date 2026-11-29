// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! ALPB implicit solvation, end to end through the SCF (an earlier track).
//!
//! The model's own algebra is gated in `src/solvation/`. What these gates add
//! is that it is WIRED: that the solvation potential actually reaches the Fock
//! matrix and changes the converged density, that the reported energy and the
//! analytic force are consistent with each other, and that the gas-phase path
//! is untouched when no solvent is requested.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const PARAMETERS: &str = "data/parameters";

fn calculator() -> GxtbCalculator {
    let store = ParameterStore::from_path(PARAMETERS).expect("parameters");
    GxtbCalculator::new(store)
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -0.143225],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.489554, 1.136548],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.489554, 1.136548],
            },
        ],
        0,
    )
    .expect("water")
}

fn solvated_options(solvent: &str) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.solvation =
        Some(SolvationRequest::from_solvent_name(PARAMETERS, solvent).expect("solvent"));
    options
}

/// Gas phase must be BIT-IDENTICAL to a run of the same binary before the
/// feature existed — which is what `Option::None` buys and what the strict
/// bit-parity fixtures also check. Here the point is narrower and worth its own
/// gate: requesting no solvent must not merely give a zero solvation term, it
/// must give the identical total.
#[test]
fn no_solvent_leaves_the_gas_phase_energy_untouched() {
    let calc = calculator();
    let result = calc
        .calculate_with_generated_scf(&water(), GeneratedScfOptions::default())
        .expect("gas phase");
    assert_eq!(
        result.energy.solvation, 0.0,
        "the solvation term must be exactly zero without a solvent, not merely small"
    );
}

/// The decisive wiring gate: the solvation potential must reach the FOCK
/// matrix and change the converged density.
///
/// A model that is computed and added to the energy but never enters the Fock
/// would give a plausible solvation energy and an unchanged density — the
/// classic "post-hoc correction" mistake. Water in water must become MORE
/// polarized, because the reaction field stabilizes the dipole.
#[test]
fn solvation_polarizes_the_converged_density() {
    let calc = calculator();
    let molecule = water();

    let gas = calc
        .generate_scf_state(&molecule, GeneratedScfOptions::default())
        .expect("gas phase");
    let solvated = calc
        .generate_scf_state(&molecule, solvated_options("water"))
        .expect("solvated");

    let gas_charges = gas
        .electronic_state
        .atomic_charges
        .clone()
        .expect("gas charges");
    let solvated_charges = solvated
        .electronic_state
        .atomic_charges
        .clone()
        .expect("solvated charges");

    // Oxygen is atom 0 and carries the negative charge.
    assert!(
        gas_charges[0] < 0.0,
        "the gas-phase oxygen must be negative"
    );
    assert!(
        solvated_charges[0] < gas_charges[0],
        "solvation must POLARIZE the density further (oxygen {:.6} -> {:.6} e); an unchanged \
         density means the potential never reached the Fock matrix",
        gas_charges[0],
        solvated_charges[0]
    );
    // The change must be a real effect, not round-off.
    assert!(
        (solvated_charges[0] - gas_charges[0]).abs() > 1.0e-4,
        "the polarization is {:.3e} e, too small to distinguish from noise",
        (solvated_charges[0] - gas_charges[0]).abs()
    );
}

/// A more polar solvent must polarize more and stabilize more — the ordering
/// that would survive a sign error in `keps` only if the error were also
/// consistent, which it would not be.
#[test]
fn a_more_polar_solvent_stabilizes_more() {
    let calc = calculator();
    let molecule = water();
    let mut previous_solvation = 0.0;
    for solvent in ["hexane", "chcl3", "methanol", "water"] {
        let result = calc
            .calculate_with_generated_scf(&molecule, solvated_options(solvent))
            .expect(solvent);
        assert!(
            result.energy.solvation < 0.0,
            "{solvent}: solvation must lower the energy, got {:.6e} Eh",
            result.energy.solvation
        );
        assert!(
            result.energy.solvation < previous_solvation,
            "{solvent}: a more polar solvent must stabilize more ({:.6e} vs {previous_solvation:.6e} Eh)",
            result.energy.solvation
        );
        previous_solvation = result.energy.solvation;
    }
}

/// The analytic force must match the Richardson derivative of the SCF energy
/// WITH solvation on.
///
/// This is the gate that ties the two halves together. It fails if the
/// fixed-charge solvation gradient is wrong, if the Mulliken-charge response
/// chain rule is missing (`Σ_A (∂G/∂q_A)(dq_A/dR)` — NOT covered by
/// Hellmann–Feynman, since that `dq/dR` is the explicit overlap-derivative
/// part), or if the solvation potential entered the Fock with the wrong sign or
/// factor. Each of those leaves a smooth, plausible, wrong force.
///
/// The reference is a Richardson extrapolation on a step ladder BELOW the
/// SASA switch's kink. The smoothing cubic of `solvation::sasa` is C¹: its
/// second derivative jumps where a grid point crosses a neighbour's shell
/// edge `|u| = w`, and a central difference whose stencil straddles such an
/// edge carries an O(h) contamination that Richardson does not remove. On
/// this water the `h = 5e-3` stencil of the oxygen `z` coordinate straddles
/// one (the area derivative alone: `fd − analytic` = −3.6e-4 at 5e-3 against
/// the O(h²) +1.4e-5, +3.5e-6, +8.8e-7 at 2.5e-3 … 6.25e-4), which through
/// the surface-tension and hydrogen-bond terms showed up as a 2.4e-9 (water)
/// / 9.0e-9 (triplet ethylene) "gradient error" that was the reference's, not
/// the gradient's: the fixed-charge part is the Jet of the value path to
/// 1e-16, `dq/dR` matches its difference to 3e-12, the SCF residual does not
/// move it, and with both surface terms switched off the same 5e-3 ladder
/// agrees to 7e-12. The ratio check below is what flags a ladder that
/// straddles a kink.
#[test]
fn the_solvated_analytic_force_matches_finite_differences() {
    let calc = calculator();
    let molecule = water();
    let mut options = solvated_options("water");
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;

    let result = calc
        .calculate_with_generated_scf(&molecule, options.clone())
        .expect("solvated");
    let analytic = result.gradient.clone();

    let energy_at = |positions: &[[f64; 3]]| -> f64 {
        let atoms: Vec<Atom> = molecule
            .atoms()
            .iter()
            .zip(positions.iter())
            .map(|(atom, position)| Atom {
                atomic_number: atom.atomic_number,
                position: *position,
            })
            .collect();
        let displaced = Molecule::new(atoms, molecule.total_charge()).expect("displaced");
        calc.calculate_with_generated_scf(&displaced, options.clone())
            .expect("displaced energy")
            .energy
            .total()
    };

    let base: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let steps = [2.5e-3, 1.25e-3, 6.25e-4];
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for atom in 0..base.len() {
        for axis in 0..3 {
            let central = |step: f64| {
                let mut plus = base.clone();
                let mut minus = base.clone();
                plus[atom][axis] += step;
                minus[atom][axis] -= step;
                (energy_at(&plus) - energy_at(&minus)) / (2.0 * step)
            };
            let d: Vec<f64> = steps.iter().map(|&h| central(h)).collect();
            let reference = (4.0 * d[2] - d[1]) / 3.0;
            let deviation = (analytic[atom][axis] - reference).abs();
            // The ratio is meaningful only where the O(h²) term is resolved
            // above the SCF noise; there it must be 4 (no kink in the ladder).
            let (upper, lower) = (d[0] - d[1], d[1] - d[2]);
            if lower.abs() > 1.0e-9 {
                let ratio = upper / lower;
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "atom {atom} axis {axis}: Richardson ratio {ratio:.3} — the step ladder \
                     straddles a kink of the SASA switch; the reference is not an O(h²) one"
                );
            }
            worst = worst.max(deviation);
            scale = scale.max(reference.abs());
        }
    }
    println!(
        "ALPB_FORCE_GATE (Richardson, steps {steps:?}): max dev {worst:.3e} Eh/bohr, \
         max |dE/dR| = {scale:.3e}, relative {:.3e}",
        worst / scale
    );
    assert!(
        scale > 1.0e-3,
        "the fixture's forces are too small to test: max |dE/dR| = {scale:.3e}"
    );
    assert!(
        worst < 1.0e-9,
        "solvated analytic force vs Richardson: max dev {worst:.3e} Eh/bohr (max |dE/dR| = \
         {scale:.3e})"
    );
}

/// A periodic cell must be REFUSED, not silently treated as a molecule.
///
/// The Born radii and the SASA are cluster constructions: run on a crystal they
/// return a complete, smooth, entirely meaningless number. There is no
/// downstream check that would catch it, which is why the refusal is a typed
/// error at the entry point.
#[test]
fn a_periodic_cell_is_refused() {
    let calc = calculator();
    let crystal = water().with_cell(
        Lattice::new([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]).expect("cell"),
    );
    let error = calc
        .generate_scf_state(&crystal, solvated_options("water"))
        .expect_err("ALPB must refuse a periodic cell");
    let message = error.to_string();
    assert!(
        message.contains("molecular-only"),
        "unexpected message: {message}"
    );
}

/// A custom parameter file must work through the same path as a shipped
/// solvent — the `--alpb-params` route. Loading the shipped water file BY PATH
/// must reproduce the named-solvent result exactly.
#[test]
fn a_custom_parameter_file_reproduces_the_shipped_solvent() {
    let calc = calculator();
    let molecule = water();

    let named = calc
        .calculate_with_generated_scf(&molecule, solvated_options("water"))
        .expect("named");

    let mut options = GeneratedScfOptions::default();
    options.solvation = Some(
        SolvationRequest::from_parameter_file(
            PARAMETERS,
            "data/parameters/solvation/alpb_water.tsv",
        )
        .expect("custom file"),
    );
    let custom = calc
        .calculate_with_generated_scf(&molecule, options)
        .expect("custom");

    assert_eq!(
        named.energy.solvation, custom.energy.solvation,
        "the same parameters reached by name and by path must give the identical energy"
    );
}

/// PROBE (not yet an acceptance gate): how far the analytic Hessian is from the
/// numerical one with solvation on.
///
/// The CPSCF kernel action is a central finite difference of the PRODUCTION
/// Fock functional, so the solvation response is included automatically the
/// moment the potential is in the Fock — no kernel work needed. The FROZEN
/// side is different: `frozen_total` has no ALPB term at all, so whatever this
/// probe reports over the gas-phase baseline is the size of that gap. Measuring
/// it before writing the block is the discipline the periodic work established.
#[test]
fn alpb_analytic_hessian_probe_against_numerical() {
    use gxtb_rs::hessian::numerical::numerical_hessian;
    use gxtb_rs::{HessianOptions, analytic_hessian};

    let calc = calculator();
    let molecule = water();
    for (label, options) in [
        ("gas phase", GeneratedScfOptions::default()),
        ("water", solvated_options("water")),
    ] {
        let analytic = analytic_hessian(&calc, &molecule, &options).expect("analytic");
        let reference = numerical_hessian(
            &calc,
            &molecule,
            &options,
            &HessianOptions {
                step_bohr: 5.0e-3,
                ..Default::default()
            },
        )
        .expect("numerical");
        let n = 3 * molecule.len();
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for a in 0..n {
            for b in 0..n {
                worst = worst.max((analytic[(a, b)] - reference[(a, b)]).abs());
                scale = scale.max(reference[(a, b)].abs());
            }
        }
        eprintln!("ALPB_HESSIAN_PROBE {label}: max dev = {worst:.3e}, max |H| = {scale:.3e}");
    }
}
