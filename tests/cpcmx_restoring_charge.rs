// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `[experimental]` Gates for the CPCM-X restoring free energy as a function of
//! the ATOMIC CHARGES — the object the SCF needs if the term is to enter
//! variationally.
//!
//! # Why these gates, and why in charge space
//!
//! The variational route feeds `dG_res/dq_A` to the SCF as a charge potential
//! and `d2 G_res/dq_A dq_B` to the CPSCF response equations. Both are cheap to
//! falsify HERE — a central difference in charge space costs two evaluations of
//! a single functional and never runs an SCF — and expensive to falsify later,
//! where a wrong charge derivative would show up as a geometry-gradient error
//! entangled with the density response.
//!
//! So the whole charge-space chain is closed before anything is wired:
//!
//! 1. the cached linear map reproduces the dense conductor solve;
//! 2. the map-based energy reproduces the Jet-chain energy already gated in
//!    `cpcmx_restoring.rs`;
//! 3. `charge_potential` is the charge derivative of that energy;
//! 4. `charge_kernel` is the charge derivative of `charge_potential`;
//! 5. the kernel is symmetric WITHOUT being symmetrized.
//!
//! # Gate policy
//!
//! Identities only, as in `cpcmx_restoring.rs`: the fitted constants were
//! transferred from another method, so no absolute free energy is asserted.
//! Every finite-difference comparison is arbitrated by a Richardson
//! convergence ratio — a number near 4 says the residual IS the central
//! difference's own truncation, which is what separates a correct analytic
//! derivative from one that merely sits nearby.

use gxtb_rs::solvation::cosmors::{
    DEFAULT_TEMPERATURE, ParameterProvenance, RestoringContext, RestoringInputs, data_directory,
    energy_at,
};
use gxtb_rs::solvation::cpcm::{conductor_response, conductor_surface_charges};
use gxtb_rs::solvation::restoring_charge::RestoringCoupling;
use gxtb_rs::solvation::{AlpbModel, SolvationRequest};

const PARAMETERS: &str = "data/parameters";
const GRID: usize = 110;

/// Charge steps (e) for the central differences, coarse to fine.
///
/// They are SMALL on purpose. The smoothed hydrogen-bond hinges have a width
/// of `1e-2·|shb|` in the averaged density, and the map from an atomic charge
/// to a segment density has entries of order `1/A_k` (tens of 1/Å²), so a
/// step of `1e-3 e` moves a density by many hinge widths and the difference
/// formula is nowhere near its `O(h²)` regime — the Richardson ratio then sits
/// well below 4, which is exactly what it is there to detect. At `1e-5 e` the
/// truncation is resolved while the round-off floor of the energy (`~1e-16 ×
/// |G| / h ≈ 1e-13 Eh/e`) is still far below every potential gated here.
const CHARGE_STEPS: [f64; 3] = [4.0e-5, 2.0e-5, 1.0e-5];

fn water_model() -> std::sync::Arc<AlpbModel> {
    SolvationRequest::from_solvent_name(PARAMETERS, "water")
        .expect("water parameters")
        .model
}

/// Water at its experimental geometry (bohr) with a plausible charge set.
fn water() -> (Vec<u8>, Vec<[f64; 3]>, Vec<f64>) {
    let angstrom = [
        [0.000_000, 0.000_000, 0.117_300],
        [0.000_000, 0.757_200, -0.469_100],
        [0.000_000, -0.757_200, -0.469_100],
    ];
    let bohr = angstrom
        .iter()
        .map(|row| [row[0] / 0.529_177, row[1] / 0.529_177, row[2] / 0.529_177])
        .collect();
    (vec![8, 1, 1], bohr, vec![-0.6, 0.3, 0.3])
}

fn coupling() -> (RestoringCoupling, Vec<f64>, Vec<u8>, Vec<[f64; 3]>) {
    let model = water_model();
    let (numbers, positions, charges) = water();
    let response = conductor_response(&model, &positions, &numbers, GRID)
        .expect("the per-geometry conductor response builds");
    let inputs = RestoringInputs::load(
        data_directory(PARAMETERS),
        "water",
        ParameterProvenance::Gtb,
        DEFAULT_TEMPERATURE,
    )
    .expect("the solvent side loads");
    let coupling =
        RestoringCoupling::new(&response, std::sync::Arc::new(inputs), DEFAULT_TEMPERATURE)
            .expect("the charge coupling builds");
    (coupling, charges, numbers, positions)
}

/// HARD gate (step 1): the cached linear map IS the dense conductor solve.
///
/// `sigma = M q` is exact because the conductor-limit equation is linear in the
/// charges — but "exact in the algebra" and "exact in this code" are different
/// claims, and only the second one matters. A single factorization reused for
/// `nat` right-hand sides is precisely the kind of change that survives every
/// energy gate while permuting a column.
#[test]
fn the_cached_linear_map_reproduces_the_dense_conductor_solve() {
    let model = water_model();
    let (numbers, positions, charges) = water();
    let response = conductor_response(&model, &positions, &numbers, GRID).expect("response");
    let (dense_sigma, dense_potential) =
        conductor_surface_charges(&model, &positions, &numbers, &charges, GRID).expect("dense");

    // A SECOND, unrelated charge vector: a map that happened to be right for
    // one vector (a scaled identity, say) would pass on that vector alone.
    for probe in [charges.clone(), vec![0.17, -0.41, 0.93]] {
        let mapped_sigma = response.surface_charges(&probe);
        let mapped_potential = response.segment_potentials(&probe);
        let (reference_sigma, reference_potential) =
            conductor_surface_charges(&model, &positions, &numbers, &probe, GRID).expect("dense");
        assert_eq!(mapped_sigma.len(), reference_sigma.len());
        let scale = reference_sigma
            .iter()
            .fold(0.0f64, |acc, value| acc.max(value.abs()));
        assert!(
            scale > 1.0e-8,
            "the reference surface charge is numerically zero ({scale:e}); the gate is vacuous"
        );
        let worst_sigma = mapped_sigma
            .iter()
            .zip(reference_sigma.iter())
            .fold(0.0f64, |acc, (a, b)| acc.max((a - b).abs()));
        let worst_potential = mapped_potential
            .iter()
            .zip(reference_potential.iter())
            .fold(0.0f64, |acc, (a, b)| acc.max((a - b).abs()));
        println!(
            "probe {probe:?}: |sigma_map - sigma_solve| {worst_sigma:e} on a scale of {scale:e}, \
             potential {worst_potential:e}"
        );
        assert!(
            worst_sigma <= 1.0e-10 * scale.max(1.0),
            "the cached map disagrees with the dense solve by {worst_sigma:e}"
        );
        assert!(
            worst_potential <= 1.0e-12,
            "the cached segment potential disagrees by {worst_potential:e}"
        );
    }
    let _ = dense_sigma;
    let _ = dense_potential;
}

/// HARD gate (step 2): the charge-space energy IS the geometry-chain energy.
///
/// The two assemble the same functional through different machinery — one
/// composes geometry-only linear maps, the other runs the whole chain in Jet
/// arithmetic — and `cpcmx_restoring.rs` already gates the second against its
/// own derivatives. Tying the fast path to it is what lets the derivative gates
/// below be about the derivatives rather than about the energy.
#[test]
fn the_charge_map_reproduces_the_jet_energy() {
    let (coupling, charges, numbers, positions) = coupling();
    let model = water_model();
    let inputs = RestoringInputs::load(
        data_directory(PARAMETERS),
        "water",
        ParameterProvenance::Gtb,
        DEFAULT_TEMPERATURE,
    )
    .expect("solvent side");
    for probe in [charges.clone(), vec![0.17, -0.41, 0.93]] {
        let context = RestoringContext {
            model: &model,
            atomic_numbers: &numbers,
            charges: &probe,
            grid_size: GRID,
            parameters: &inputs.parameters,
            solvent: &inputs.solvent,
            solvent_potential: &inputs.solvent_potential,
            temperature: DEFAULT_TEMPERATURE,
        };
        let reference = energy_at(&context, &positions).expect("Jet-chain energy");
        let mapped = coupling.energy(&probe);
        let error = (mapped - reference).abs();
        println!(
            "probe {probe:?}: map {mapped:.12e} Eh, Jet chain {reference:.12e} Eh, \
             |delta| {error:e}"
        );
        assert!(
            reference.abs() > 1.0e-8,
            "the reference energy is numerically zero; the gate is vacuous"
        );
        assert!(
            error <= 1.0e-10 * reference.abs().max(1.0),
            "the charge map and the geometry chain disagree by {error:e} Eh"
        );
    }
}

/// The central difference of the energy along one atomic charge.
fn energy_difference(coupling: &RestoringCoupling, charges: &[f64], atom: usize, step: f64) -> f64 {
    let mut plus = charges.to_vec();
    let mut minus = charges.to_vec();
    plus[atom] += step;
    minus[atom] -= step;
    (coupling.energy(&plus) - coupling.energy(&minus)) / (2.0 * step)
}

/// HARD gate (step 3): `charge_potential` is the charge derivative of `energy`.
///
/// This is the object that would make the term variational, so it is the one
/// that must not merely be plausible. The Richardson arbitration is the point:
/// a ratio near 4 says the residual is the difference formula's own truncation.
#[test]
fn the_charge_potential_is_the_charge_derivative_of_the_energy() {
    let (coupling, charges, _, _) = coupling();
    let analytic = coupling.charge_potential(&charges);
    for atom in 0..charges.len() {
        let reference = analytic[atom];
        assert!(
            reference.abs() > 1.0e-9,
            "atom {atom} has a vanishing analytic potential ({reference:e}); the gate would pass \
             on any implementation"
        );
        let coarse = energy_difference(&coupling, &charges, atom, CHARGE_STEPS[0]);
        let medium = energy_difference(&coupling, &charges, atom, CHARGE_STEPS[1]);
        let fine = energy_difference(&coupling, &charges, atom, CHARGE_STEPS[2]);
        let first = (coarse - reference).abs();
        let second = (medium - reference).abs();
        let third = (fine - reference).abs();
        let ratio_a = first / second;
        let ratio_b = second / third;
        println!(
            "atom {atom}: analytic {reference:.6e} Eh/e, |Delta| {first:.3e} -> {second:.3e} -> \
             {third:.3e}, ratios {ratio_a:.3} / {ratio_b:.3}"
        );
        assert!(
            (3.5..=4.5).contains(&ratio_a) && (3.5..=4.5).contains(&ratio_b),
            "the difference does not converge at second order (ratios {ratio_a:.3}, \
             {ratio_b:.3}); the analytic potential and the differenced energy are not the same \
             derivative"
        );
    }
}

/// HARD gate (step 4): `charge_kernel` is the charge derivative of
/// `charge_potential`.
///
/// The CPSCF path obtains its solvation response by applying the charge
/// potential to a DELTA charge vector, which is exact only for a quadratic form
/// with a constant operator. The restoring term is not one, so the kernel is a
/// separate object and needs a separate gate; without it the Hessian would be
/// wrong in a way no energy or gradient gate can see.
#[test]
fn the_charge_kernel_is_the_charge_derivative_of_the_charge_potential() {
    let (coupling, charges, _, _) = coupling();
    let kernel = coupling.charge_kernel(&charges);
    let nat = charges.len();

    let row = |atom: usize, step: f64| -> Vec<f64> {
        let mut plus = charges.clone();
        let mut minus = charges.clone();
        plus[atom] += step;
        minus[atom] -= step;
        let a = coupling.charge_potential(&plus);
        let b = coupling.charge_potential(&minus);
        (0..nat).map(|j| (a[j] - b[j]) / (2.0 * step)).collect()
    };

    for atom in 0..nat {
        let reference = &kernel[atom];
        let scale = reference
            .iter()
            .fold(0.0f64, |acc, value| acc.max(value.abs()));
        assert!(
            scale > 1.0e-8,
            "kernel row {atom} is numerically zero ({scale:e}); the gate would be vacuous"
        );
        let coarse = row(atom, CHARGE_STEPS[0]);
        let medium = row(atom, CHARGE_STEPS[1]);
        let fine = row(atom, CHARGE_STEPS[2]);
        let worst = |differenced: &[f64]| {
            differenced
                .iter()
                .zip(reference.iter())
                .fold(0.0f64, |acc, (a, b)| acc.max((a - b).abs()))
        };
        let first = worst(&coarse);
        let second = worst(&medium);
        let third = worst(&fine);
        let ratio_a = first / second;
        let ratio_b = second / third;
        println!(
            "kernel row {atom}: scale {scale:.3e}, worst |Delta| {first:.3e} -> {second:.3e} -> \
             {third:.3e}, ratios {ratio_a:.3} / {ratio_b:.3}"
        );
        assert!(
            (3.5..=4.5).contains(&ratio_a) && (3.5..=4.5).contains(&ratio_b),
            "the kernel row does not converge at second order (ratios {ratio_a:.3}, {ratio_b:.3})"
        );
    }
}

/// HARD gate (step 5): the kernel comes out symmetric WITHOUT symmetrization.
///
/// The assembly writes `[a][b]` and `[b][a]` from separate products of the
/// transposed maps, so a transposed block or a mis-paired cross term shows up
/// here and in no other gate. Symmetrizing first would make this pass on a
/// wrong matrix.
#[test]
fn the_charge_kernel_is_symmetric_without_symmetrization() {
    let (coupling, charges, _, _) = coupling();
    let kernel = coupling.charge_kernel(&charges);
    let nat = charges.len();
    let scale = kernel
        .iter()
        .flatten()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    let mut worst = 0.0f64;
    for i in 0..nat {
        for j in 0..nat {
            worst = worst.max((kernel[i][j] - kernel[j][i]).abs());
        }
    }
    println!("kernel asymmetry {worst:.3e} on a scale of {scale:.3e}");
    assert!(scale > 1.0e-8, "the kernel is numerically zero");
    assert!(
        worst <= 1.0e-12 * scale.max(1.0),
        "the charge kernel is not symmetric ({worst:e} on {scale:e})"
    );
}

/// HARD gate: the restoring term is NOT a quadratic form in the charges.
///
/// The whole reason `charge_kernel` has to exist is that the existing
/// solvation path may not treat `v(q)` as linear here. If the functional
/// happened to be quadratic, that path would be right and this module would be
/// dead weight — so measure it: `G != (1/2) q . v` and `K` is not constant.
#[test]
fn the_restoring_term_is_not_a_quadratic_form_in_the_charges() {
    let (coupling, charges, _, _) = coupling();
    let energy = coupling.energy(&charges);
    let potential = coupling.charge_potential(&charges);
    let contraction: f64 = 0.5
        * charges
            .iter()
            .zip(potential.iter())
            .map(|(charge, value)| charge * value)
            .sum::<f64>();
    let quadratic_gap = (energy - contraction).abs();
    println!("G_res {energy:.9e} Eh vs (1/2) q.v {contraction:.9e} Eh, gap {quadratic_gap:.3e}");
    assert!(
        quadratic_gap > 1.0e-6,
        "G_res agrees with (1/2) q.v to {quadratic_gap:e}: if the term really were a quadratic \
         form the variational wiring could reuse the electrostatic path unchanged, and this \
         module would be unnecessary"
    );

    let near = coupling.charge_kernel(&charges);
    let shifted: Vec<f64> = charges.iter().map(|charge| charge * 1.3).collect();
    let far = coupling.charge_kernel(&shifted);
    let scale = near
        .iter()
        .flatten()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    let drift = near
        .iter()
        .flatten()
        .zip(far.iter().flatten())
        .fold(0.0f64, |acc, (a, b)| acc.max((a - b).abs()));
    println!("kernel drift between q and 1.3 q: {drift:.3e} on a scale of {scale:.3e}");
    assert!(
        drift > 1.0e-3 * scale,
        "the charge kernel barely moves with the charges ({drift:e} on {scale:e}); the claim that \
         it must be evaluated at the converged charges would then be unfounded"
    );
}
