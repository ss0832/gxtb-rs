// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the contracted mechanism-B/C slopes (design §12 (NN-xTB performance) step 1).
//!
//! Both bars were set before the first run.

use std::sync::Arc;
use std::time::Instant;

use super::*;
use crate::calculator::streamed_gradient_captured;
use crate::molecule::{Atom, CoordinateUnit};
use crate::nn::bound::INNER_SCALE;
use crate::parameters::{G_XTB_MAX_SHELLS, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Distorted water (bohr): no symmetry (the `tests/nn_jet_adjoint.rs` one).
fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.031, -0.017, -0.121],
            },
            Atom {
                atomic_number: 1,
                position: [0.214, 1.711, 1.152],
            },
            Atom {
                atomic_number: 1,
                position: [-0.203, 1.902, -0.935],
            },
        ],
        0,
    )
    .expect("water")
}

fn caffeine() -> Molecule {
    Molecule::from_xyz_file(
        "validation/oracle/parity_cases/caffeine.xyz",
        CoordinateUnit::Angstrom,
    )
    .expect("caffeine")
}

/// A generic shifted point: EVERY slot of the four classes and of three
/// mechanism-A classes carries a distinct raw output in `±0.3·bound/INNER`,
/// so no slot is evaluated at the element parameters and the `B'(x)` chain
/// is exercised away from its maximum.
fn shifted_table(nat: usize) -> NnParameterShifts {
    let mut shifts = NnParameterShifts::zeros(nat, G_XTB_MAX_SHELLS);
    for (k, id) in [
        "qvszp_exponent_scale",
        "cn_covalent_radius",
        "eeqbc_chi",
        "acp_projector_exponent",
        "hubbard",
        "h0_selfenergy",
        "aes_dipole_scale",
    ]
    .iter()
    .enumerate()
    {
        let entry = class(id).expect("class");
        let raw = shifts.raw_mut(id).expect("slots");
        for (slot, value) in raw.iter_mut().enumerate() {
            *value = 0.3 * ((slot as f64) * 0.37 + k as f64).sin() * entry.bound / INNER_SCALE;
        }
    }
    shifts
}

/// Tight SCF, derivative buffers on, the shifts installed.
fn options(shifts: &NnParameterShifts) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.include_derivative_buffers = true;
    options.nn_shifts = Some(Arc::new(shifts.clone()));
    options
}

/// THE gate: every slot of the four classes, on water and caffeine at a
/// generic shifted point, against the Jet frozen-functional route
/// ([`super::super::adjoint_jet::jet_energy_gradient`], itself gated against
/// the arbitrated full-SCF difference). Two analytic routes to one object;
/// they differ only through the two SCF solves (streamed here, materialized
/// there). Bar: `max |Δ| ≤ 1e-8 · max |column|` per class, and every column
/// non-vacuous.
#[test]
fn the_contracted_slopes_are_the_jet_functional_slopes() {
    let calculator = calculator();
    for (name, molecule) in [("water", water()), ("caffeine", caffeine())] {
        let shifts = shifted_table(molecule.len());
        let options = options(&shifts);
        let started = Instant::now();
        let (_, state, _, captured) =
            streamed_gradient_captured(&calculator, &molecule, options.clone()).expect("streamed");
        let streamed = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let contracted = contracted_energy_gradient_from_state(
            &calculator,
            &molecule,
            &state,
            &captured,
            &shifts,
        )
        .expect("contracted");
        let contracted_time = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let jet = super::super::adjoint_jet::jet_energy_gradient(
            &calculator,
            &molecule,
            &options,
            &shifts,
        )
        .expect("jet");
        let jet_time = started.elapsed().as_secs_f64();
        eprintln!(
            "[{name}] streamed g-xTB gradient {streamed:.3} s; contracted B/C slopes \
             {contracted_time:.3} s; Jet route (SCF + slopes) {jet_time:.3} s"
        );
        for id in CONTRACTED_CLASSES {
            let a = contracted.raw(id).expect("contracted column");
            let b = jet.raw(id).expect("jet column");
            assert_eq!(a.len(), b.len(), "[{name}] {id}: column lengths");
            let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let worst = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max);
            eprintln!(
                "[{name}] {id}: max|jet| {scale:.3e}, max|contracted − jet| {worst:.3e} \
                 ({:.2e} relative)",
                worst / scale.max(f64::MIN_POSITIVE)
            );
            assert!(
                scale > 1.0e-9,
                "[{name}] {id}: vacuous column ({scale:.3e})"
            );
            assert!(
                worst <= 1.0e-8 * scale,
                "[{name}] {id}: contracted slopes differ from the Jet route by {worst:.3e} of \
                 {scale:.3e}"
            );
        }
    }
}

/// [`super::super::kernel_hubbard::charge_hardness_adjoint`] on the TRACED
/// `γ₂`/`τ₃` adjoints reproduces the per-slot kernel legs of `hubbard` and
/// `shell_hubbard`, which hand one direction matrix per slot to the
/// production energy routines: `η_s ∝ U_A` and `η_s ∝ S_s`, so
/// `∂E/∂U_A = Σ_{s∈A} (∂E/∂η_s) η_s/U_A` and `∂E/∂S_s = (∂E/∂η_s) η_s/S_s`.
/// This certifies the all-shells-at-once contraction AND that the captured
/// adjoints are `∂E/∂γ₂`, `∂E/∂τ₃` with nothing missing or doubled. Bar:
/// 1e-10 of the largest leg.
#[test]
fn the_hardness_adjoint_reproduces_the_kernel_legs() {
    let calculator = calculator();
    for (name, molecule) in [("water", water()), ("caffeine", caffeine())] {
        let shifts = shifted_table(molecule.len());
        let (_, state, _, captured) =
            streamed_gradient_captured(&calculator, &molecule, options(&shifts)).expect("streamed");
        let shells = state.scc_potential.shells.as_slice();
        let legs = super::super::kernel_hubbard::kernel_parameter_legs(
            &calculator,
            &molecule,
            &state,
            shells,
            &shifts,
        )
        .expect("kernel legs");
        let view = calculator
            .parameters()
            .gxtb_with_shifts(ShiftView::new(&shifts));
        let (eta, _, gexp) = crate::integrals::charge_second_order_hardness_inputs(
            &view,
            shells,
            &state.coordination.values,
            state.scc_options.include_second_order_hubbard_cn_scaling,
        )
        .expect("hardness");
        let active: Vec<bool> = shells
            .iter()
            .map(crate::integrals::charge_shell_active)
            .collect();
        let hardness = super::super::kernel_hubbard::charge_hardness_adjoint(
            shells,
            &eta,
            &active,
            gexp,
            captured.adjoint(DerivativeFamily::ChargeGamma2),
            captured.adjoint(DerivativeFamily::ChargeTau3),
        )
        .expect("hardness adjoint");
        let numbers = molecule.atomic_numbers();
        let width = shifts.shells_per_atom();
        let mut largest = 0.0_f64;
        let mut worst = 0.0_f64;
        for atom in 0..molecule.len() {
            let u = view
                .hubbard_parameter_for_atom(numbers[atom], atom)
                .expect("U");
            let mut contracted = 0.0;
            for (index, shell) in shells.iter().enumerate() {
                if shell.atom_index == atom && active[index] && u != 0.0 {
                    contracted += hardness[index] * eta[index] / u;
                }
            }
            let expected = legs.hubbard_gamma2[atom] + legs.hubbard_tau3[atom];
            largest = largest.max(expected.abs());
            worst = worst.max((expected - contracted).abs());
        }
        for (index, shell) in shells.iter().enumerate() {
            let slot = shell.atom_index * width + shell.shell0;
            let s = view
                .shell_hubbard_for_atom(shell.atomic_number, shell.shell0, shell.atom_index)
                .expect("shell hubbard");
            let contracted = if active[index] && s != 0.0 {
                hardness[index] * eta[index] / s
            } else {
                0.0
            };
            let expected = legs.shell_hubbard_gamma2[slot] + legs.shell_hubbard_tau3[slot];
            largest = largest.max(expected.abs());
            worst = worst.max((expected - contracted).abs());
        }
        eprintln!(
            "[{name}] hardness adjoint vs kernel legs: max|leg| {largest:.3e}, worst {worst:.3e}"
        );
        assert!(
            largest > 1.0e-6,
            "[{name}] vacuous hardness gate ({largest:.3e})"
        );
        assert!(
            worst <= 1.0e-10 * largest,
            "[{name}] the hardness adjoint misses the kernel legs by {worst:.3e} of {largest:.3e}"
        );
    }
}

/// The AES basis response the state aggregated while it built its AES
/// derivative blocks, contracted with the AES potential, is the response
/// re-evaluated from the integrals (`aes_moment_basis_driver_adjoint`) — the
/// same per-item moments summed in a different order. Caffeine at a generic
/// shifted point; bar 1e-12 of the largest entry (set before the run), for
/// both drivers (the EEQ-BC charge and the basis CN).
#[test]
fn the_captured_aes_basis_response_is_the_reevaluated_one() {
    let calculator = calculator();
    let molecule = caffeine();
    let shifts = shifted_table(molecule.len());
    let (_, state, _, _) =
        streamed_gradient_captured(&calculator, &molecule, options(&shifts)).expect("streamed");
    let electronic = &state.electronic_state;
    let multipoles = electronic
        .aes_atomic_multipoles
        .as_ref()
        .expect("AES multipoles");
    let response = electronic
        .aes_basis_response
        .as_ref()
        .expect("captured AES response");
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let potential = crate::formula::aes_atomic_multipole_energy_potential(&positions, multipoles);
    let (captured_q, captured_cn) = response
        .contract(
            molecule.len(),
            &potential.dipole_potential,
            &potential.quadrupole_potential,
        )
        .expect("contract");
    let (direct_q, direct_cn) = crate::integrals::aes_moment_basis_driver_adjoint(
        &molecule,
        &state.scc_potential.shells,
        electronic.density.as_ref().expect("density"),
        &potential.dipole_potential,
        &potential.quadrupole_potential,
    )
    .expect("re-evaluated");
    for (label, a, b) in [
        ("charge", &captured_q, &direct_q),
        ("coordination", &captured_cn, &direct_cn),
    ] {
        let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let worst = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "AES basis response ({label}): max {scale:.3e}, captured vs re-evaluated {worst:.3e}"
        );
        assert!(scale > 1.0e-8, "vacuous AES {label} response ({scale:.3e})");
        assert!(
            worst <= 1.0e-12 * scale,
            "AES {label} response: {worst:.3e} of {scale:.3e}"
        );
    }
}

/// The traced charge legs (`kernel_parameter_legs_with` fed the streamed
/// gradient's `γ₂`/`τ₃` adjoints) are the per-slot legs, field by field, on
/// water and caffeine at a generic shifted point. Bar 1e-10 of each field's
/// largest entry (set before the run); every field non-vacuous.
#[test]
fn the_traced_kernel_legs_are_the_per_slot_legs() {
    let calculator = calculator();
    for (name, molecule) in [("water", water()), ("caffeine", caffeine())] {
        let shifts = shifted_table(molecule.len());
        let (_, state, _, captured) =
            streamed_gradient_captured(&calculator, &molecule, options(&shifts)).expect("streamed");
        let shells = state.scc_potential.shells.as_slice();
        let per_slot = super::super::kernel_hubbard::kernel_parameter_legs(
            &calculator,
            &molecule,
            &state,
            shells,
            &shifts,
        )
        .expect("per-slot legs");
        let traced = super::super::kernel_hubbard::kernel_parameter_legs_with(
            &calculator,
            &molecule,
            &state,
            shells,
            &shifts,
            Some((
                captured.adjoint(DerivativeFamily::ChargeGamma2),
                captured.adjoint(DerivativeFamily::ChargeTau3),
            )),
        )
        .expect("traced legs");
        for (label, a, b) in [
            (
                "hubbard_gamma2",
                &traced.hubbard_gamma2,
                &per_slot.hubbard_gamma2,
            ),
            ("hubbard_tau3", &traced.hubbard_tau3, &per_slot.hubbard_tau3),
            (
                "shell_hubbard_gamma2",
                &traced.shell_hubbard_gamma2,
                &per_slot.shell_hubbard_gamma2,
            ),
            (
                "shell_hubbard_tau3",
                &traced.shell_hubbard_tau3,
                &per_slot.shell_hubbard_tau3,
            ),
            (
                "hubbard_exchange",
                &traced.hubbard_exchange,
                &per_slot.hubbard_exchange,
            ),
            (
                "fock_cscale_bocorr",
                &traced.fock_cscale_bocorr,
                &per_slot.fock_cscale_bocorr,
            ),
        ] {
            let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let worst = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max);
            eprintln!("[{name}] {label}: max {scale:.3e}, traced vs per-slot {worst:.3e}");
            assert_eq!(a.len(), b.len(), "[{name}] {label}: lengths");
            assert!(scale > 0.0, "[{name}] {label}: vacuous");
            assert!(
                worst <= 1.0e-10 * scale,
                "[{name}] {label}: {worst:.3e} of {scale:.3e}"
            );
        }
    }
}

/// The pair route of `qvszp_exponent_scale` (every shell pair once, on a
/// two-variable Jet) is the per-slot route (one seeded geometry per slot, the
/// builder's pair blocks), slot by slot, on water and caffeine. Bar 1e-12 of
/// the largest slot (set before the run).
#[test]
fn the_qvszp_pair_route_is_the_per_slot_route() {
    let calculator = calculator();
    for (name, molecule) in [("water", water()), ("caffeine", caffeine())] {
        let shifts = shifted_table(molecule.len());
        let (_, state, _, captured) =
            streamed_gradient_captured(&calculator, &molecule, options(&shifts)).expect("streamed");
        let slopes = ContractedSlopes::new(&calculator, &molecule, &state, &captured, &shifts)
            .expect("slopes");
        let slots = shifts.raw("qvszp_exponent_scale").expect("slots").len();
        let pairs = slopes.qvszp_exponent_scale(slots).expect("pair route");
        let per_slot = slopes
            .qvszp_exponent_scale_per_slot(slots)
            .expect("per-slot route");
        let scale = per_slot.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let worst = pairs
            .iter()
            .zip(&per_slot)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        eprintln!("[{name}] qvszp pair vs per-slot: max {scale:.3e}, worst {worst:.3e}");
        assert!(scale > 1.0e-6, "[{name}] vacuous ({scale:.3e})");
        assert!(
            worst <= 1.0e-12 * scale,
            "[{name}] {worst:.3e} of {scale:.3e}"
        );
    }
}
