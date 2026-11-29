// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! magnetic anisotropy: the magnetic anisotropy energy under `H_SO`
//! (`gxtb_rs::spin::magnetic_anisotropy`, design §8.7), gated on identities:
//!
//! 1. the reference band energy of the rotated collinear density is
//!    axis-independent (SU(2) covariance of the spin-free Hamiltonian);
//! 2. on a linear `³Σ⁻` molecule (NH) the two perpendicular axes are
//!    degenerate and the parallel axis is not — the zero-field splitting;
//! 3. the anisotropy is second order in `ζ` (ratio 4 on doubling);
//! 4. the self-consistent anisotropy is ALSO second order in `ζ`, and its
//!    ratio to the force-theorem anisotropy is a MEASURED constant of the
//!    system rather than a number that tends to one: on NH it is 3.0 (the
//!    relaxation of the spin density under `H_SO` is not a small correction
//!    here), which is why the self-consistent energies are the deliverable
//!    where the moment stayed on the requested axis, and the force theorem
//!    the non-self-consistent estimate beside them. The relaxed moment stays
//!    on the axis where the axis is a stationary direction (the molecular
//!    axis and the perpendiculars) and turns where it is not (the diagonal).

use std::collections::BTreeMap;

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::{GeneratedScfOptions, GeneratedScfState};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::spin::{MagneticAnisotropy, SpinOrbitScfOptions, ZetaModel, magnetic_anisotropy};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn table(zeta_p: f64, zeta_d: f64) -> ZetaModel {
    let mut values = BTreeMap::new();
    for l in 1..=3usize {
        values.insert(
            (7usize, l),
            if l == 1 {
                zeta_p
            } else if l == 2 {
                zeta_d
            } else {
                0.0
            },
        );
        values.insert((1usize, l), 0.0);
    }
    ZetaModel::Supplied {
        values,
        provenance: "magnetic anisotropy gate: a hand-entered worked example, not a fitted table"
            .to_string(),
    }
}

/// The NH radical, a linear `³Σ⁻` molecule along `z`.
fn nh_triplet() -> GeneratedScfState {
    let atoms = vec![
        Atom {
            atomic_number: 7,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 1.95],
        },
    ];
    let molecule = Molecule::with_charge_and_multiplicity(atoms, 0, 3).expect("NH triplet");
    calculator()
        .generate_scf_state(&molecule, GeneratedScfOptions::default())
        .expect("UHF")
}

const AXES: [[f64; 3]; 4] = [
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 1.0],
];

fn run(zeta_p: f64, zeta_d: f64) -> MagneticAnisotropy {
    let mut state = nh_triplet();
    magnetic_anisotropy(
        &mut state,
        &table(zeta_p, zeta_d),
        &AXES,
        &SpinOrbitScfOptions::default(),
    )
    .expect("magnetic anisotropy")
}

fn report(label: &str, mae: &MagneticAnisotropy) {
    println!(
        "[magnetic anisotropy {label}] reference E_el {:.10}, band spread {:.3e}",
        mae.reference_energy, mae.reference_band_spread
    );
    for (entry, (ft, sc)) in mae.axes.iter().zip(
        mae.force_theorem_anisotropy
            .iter()
            .zip(&mae.self_consistent_anisotropy),
    ) {
        println!(
            "[magnetic anisotropy {label}] axis {:?}: force theorem shift {:+.6e} (anisotropy {:+.6e}), \
             self-consistent shift {:+.6e} (anisotropy {:+.6e}), moment {:?} deviation {:?} \
             rad, {} cycles, converged {}",
            entry.axis,
            entry.force_theorem_shift,
            ft,
            entry.self_consistent_shift,
            sc,
            entry.moment,
            entry.moment_deviation,
            entry.cycles,
            entry.converged
        );
    }
}

#[test]
fn the_anisotropy_of_a_linear_triplet_is_axial_second_order_and_self_consistently_confirmed() {
    let small = run(4.0e-3, 1.0e-3);
    let large = run(8.0e-3, 2.0e-3);
    report("zeta", &small);
    report("2 zeta", &large);
    for (label, mae) in [("zeta", &small), ("2 zeta", &large)] {
        // The symmetric axes are stationary directions and converge; the
        // diagonal is not one, and its unconstrained SCF is REPORTED (moment
        // deviation, converged = false) rather than asserted.
        for axis in 0..3 {
            assert!(
                mae.axes[axis].converged,
                "{label}: the spinor SCF along {:?} must converge",
                mae.axes[axis].axis
            );
        }
        // Gate 1: SU(2) — the rotated reference has one band energy.
        assert!(
            mae.reference_band_spread <= 1.0e-9,
            "{label}: the reference band energy must not depend on the axis; spread {:.3e}",
            mae.reference_band_spread
        );
        // Gate 2: the two perpendicular axes of a linear molecule are
        // degenerate, the parallel one is not.
        let perpendicular_gap =
            (mae.axes[1].force_theorem_shift - mae.axes[2].force_theorem_shift).abs();
        let axial = mae.force_theorem_anisotropy[1];
        assert!(
            perpendicular_gap <= 1.0e-10,
            "{label}: E(x) and E(y) must coincide on a linear molecule; gap {perpendicular_gap:.3e}"
        );
        assert!(
            axial.abs() > 1.0e-9,
            "{label}: vacuous — no axial anisotropy resolved ({axial:+.3e})"
        );
        // The self-consistent run of the parallel axis (a stationary
        // direction by symmetry) keeps its moment on the axis.
        let deviation = mae.axes[0]
            .moment_deviation
            .expect("the moment along the molecular axis must not collapse");
        assert!(
            deviation <= 1.0e-3,
            "{label}: the moment along the molecular axis turned by {deviation:.3e} rad"
        );
    }
    // Gate 3: second order in zeta.
    let ratio = large.force_theorem_anisotropy[1] / small.force_theorem_anisotropy[1];
    println!(
        "[magnetic anisotropy] axial anisotropy ratio on doubling zeta {ratio:.4} (4 expected)"
    );
    assert!(
        (3.8..=4.2).contains(&ratio),
        "the anisotropy of a real reference is second order in zeta: ratio {ratio:.4}"
    );
    // Gate 4: the self-consistent anisotropy is second order too, and its
    // ratio to the force theorem is a constant of the system — MEASURED, not
    // assumed to be one (on NH it is 3.0: the force theorem is a third of the
    // self-consistent value, both scaling as zeta^2).
    let sc_ratio = large.self_consistent_anisotropy[1] / small.self_consistent_anisotropy[1];
    let sc_over_ft_small = small.self_consistent_anisotropy[1] / small.force_theorem_anisotropy[1];
    let sc_over_ft_large = large.self_consistent_anisotropy[1] / large.force_theorem_anisotropy[1];
    println!(
        "[magnetic anisotropy] self-consistent axial anisotropy ratio on doubling zeta {sc_ratio:.4}; \
         self-consistent / force theorem = {sc_over_ft_small:.4} at zeta, {sc_over_ft_large:.4} \
         at 2 zeta"
    );
    assert!(
        (3.8..=4.2).contains(&sc_ratio),
        "the self-consistent anisotropy is second order in zeta: ratio {sc_ratio:.4}"
    );
    assert!(
        sc_over_ft_small > 0.0
            && (sc_over_ft_small - sc_over_ft_large).abs() <= 0.05 * sc_over_ft_small,
        "the self-consistent / force-theorem ratio must be a constant of the system with the \
         force theorem's sign: {sc_over_ft_small:.4} at zeta vs {sc_over_ft_large:.4} at 2 zeta"
    );
}

#[test]
fn a_zero_axis_and_an_empty_axis_list_are_refused_before_any_work() {
    let mut state = nh_triplet();
    for axes in [Vec::new(), vec![[0.0, 0.0, 0.0]]] {
        let error = magnetic_anisotropy(
            &mut state,
            &table(4.0e-3, 1.0e-3),
            &axes,
            &SpinOrbitScfOptions::default(),
        )
        .expect_err("a request without a direction is refused");
        assert!(
            matches!(error, gxtb_rs::GxtbError::InvalidInput(_)),
            "expected InvalidInput, got {error:?}"
        );
    }
}
