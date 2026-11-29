// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the Dzyaloshinskii-Moriya interaction: the Dzyaloshinskii–Moriya energy as the ODD-in-`q_s` part
//! of the spin–orbit energy of a commensurate lab-frame spiral
//! (`gxtb_rs::spin::dzyaloshinskii_moriya`, design §9.3).
//!
//! Three gates, each an identity or a symmetry statement rather than a number
//! from a table:
//!
//! 1. **Without inversion symmetry the first-order DMI exists, is exactly
//!    linear in `ζ`, and the reference odd part without `H_SO` is a structural
//!    zero.** A carbon chain with one pendant hydrogen per cell (`C–H` units
//!    along `x`, the hydrogens all on the same side) has no inversion centre
//!    at any bond midpoint, and the planar spiral about `z` carries
//!    `S_i × S_j ∥ z`, the direction Moriya's mirror rule leaves open.
//! 2. **Moriya's mirror rule, as a sign.** The chain with its hydrogens on
//!    the `−y` side is the mirror image (`σ_y`) of the `+y` chain; `D⃗` is a
//!    pseudovector whose `z` component flips under that mirror, and a planar
//!    spiral maps onto the reversed spiral, so `E_DM(q)` of the mirrored
//!    chain is EXACTLY `−E_DM(q)` of the original — a symmetry statement on
//!    a non-zero number. (A straight monatomic chain, the first fixture
//!    tried, has an inversion centre at every bond midpoint AND the mirrors
//!    that make `⟨H_SO⟩` on the spiral state vanish outright — measured
//!    `E₁ = ±6e-20` on a boron chain — so its `D = 0` tests nothing; the
//!    mirror pair does.)
//! 3. The self-consistent route (unconstrained spinor SCF with `H_SO`) is
//!    compared with the first-order route where it stays in the spiral
//!    sector. MEASURED on the carbon chain: it does not — the unconstrained
//!    SCF leaves the spiral (residual 1.5 at `|m| = 1.04`) and does not
//!    converge within its budget, which is why that route is a reported
//!    companion and the first-order energy is the deliverable.

use std::collections::BTreeMap;

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::{GeneratedScfOptions, GeneratedScfState};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::scf::ScfOptions;
use gxtb_rs::spin::{
    DzyaloshinskiiMoriya, LabFrameSpiral, NoncollinearExchangeRoute, SpinRotation, SpinSpiral,
    ZetaModel, dzyaloshinskii_moriya,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Damping-only spinor options (the spinor SCF declines DIIS and a level shift).
fn spinor_options() -> ScfOptions {
    let mut options = ScfOptions::default();
    options.diis_size = 1;
    options.level_shift = 0.0;
    // The projected reference converges in tens of cycles; the unconstrained
    // self-consistent companion escapes the spiral on this fixture and would
    // otherwise spend its whole budget reporting that.
    options.max_cycles = 1200;
    options.damping = 0.4;
    options
}

fn table(entries: &[(usize, f64, f64)]) -> ZetaModel {
    let mut values = BTreeMap::new();
    for &(z, p, d) in entries {
        values.insert((z, 1), p);
        values.insert((z, 2), d);
        values.insert((z, 3), 0.0);
    }
    ZetaModel::Supplied {
        values,
        provenance: "the Dzyaloshinskii-Moriya interaction gate: a hand-entered worked example, not a fitted table".to_string(),
    }
}

/// `C–H` units along `x`, hydrogens on the `side · y` side: no inversion centre.
fn ch_chain(spacing: f64, side: f64) -> (Lattice, Molecule) {
    let cell = Lattice::new([[spacing, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]])
        .expect("chain cell");
    let atoms = vec![
        Atom {
            atomic_number: 6,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [0.0, 2.05 * side, 0.0],
        },
    ];
    let molecule = Molecule::with_charge_and_multiplicity(atoms, 0, 2)
        .expect("CH chain")
        .with_cell(cell.clone());
    (cell, molecule)
}

fn torus_state(primitive: &Molecule, factors: [usize; 3]) -> GeneratedScfState {
    let torus = supercell(primitive, factors).expect("supercell");
    calculator()
        .generate_scf_state(&torus, GeneratedScfOptions::default())
        .expect("Gamma supercell SCF")
}

fn planar_spiral(cell: &Lattice, factors: [usize; 3], turns: f64) -> LabFrameSpiral {
    // One full turn over the torus is q_s = 2π / (n a) along x.
    let length = cell.vectors()[0][0] * factors[0] as f64;
    LabFrameSpiral {
        spiral: SpinSpiral {
            q_s: [turns * std::f64::consts::TAU / length, 0.0, 0.0],
        },
        cone_angle: std::f64::consts::FRAC_PI_2,
        primitive: cell.clone(),
        factors,
        global_rotation: SpinRotation::identity(),
        route: NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder,
    }
}

fn report(label: &str, dmi: &DzyaloshinskiiMoriya) {
    println!(
        "[the Dzyaloshinskii-Moriya interaction {label}] cells {}, |m| {:.4}, reference E0(+q) {:.10} E0(-q) {:.10} (odd \
         {:+.3e}), E1(+q) {:+.6e} E1(-q) {:+.6e} -> D1 {:+.6e}, even {:+.6e}; self-consistent \
         odd {:+.6e} (in sector: {}, residuals {:.2e}/{:.2e}), converged {}",
        dmi.cells,
        dmi.reference_plus.moment_magnitude,
        dmi.reference_plus.energy_per_cell,
        dmi.reference_minus.energy_per_cell,
        dmi.reference_odd_part,
        dmi.first_order_plus,
        dmi.first_order_minus,
        dmi.d_first_order,
        dmi.symmetric_first_order,
        dmi.d_self_consistent,
        dmi.self_consistent_in_sector,
        dmi.self_consistent_plus.spiral_residual,
        dmi.self_consistent_minus.spiral_residual,
        dmi.converged
    );
}

#[test]
fn without_inversion_symmetry_the_first_order_dmi_is_linear_in_zeta_and_odd_in_q() {
    let factors = [4usize, 1, 1];
    let (cell, primitive) = ch_chain(4.0, 1.0);
    let mut state = torus_state(&primitive, factors);
    let request = planar_spiral(&cell, factors, 1.0);
    let options = spinor_options();
    let small = dzyaloshinskii_moriya(
        &mut state,
        &request,
        &table(&[(6, 4.0e-3, 1.0e-3), (1, 0.0, 0.0)]),
        &options,
    )
    .expect("DMI at zeta");
    report("CH zeta", &small);
    let large = dzyaloshinskii_moriya(
        &mut state,
        &request,
        &table(&[(6, 8.0e-3, 2.0e-3), (1, 0.0, 0.0)]),
        &options,
    )
    .expect("DMI at 2 zeta");
    report("CH 2zeta", &large);
    for (label, dmi) in [("zeta", &small), ("2 zeta", &large)] {
        assert!(
            dmi.reference_plus.converged && dmi.reference_minus.converged,
            "{label}: the reference spirals must converge"
        );
        dmi.reference_plus
            .require_spiral_preserved(1.0e-8)
            .expect("the projected reference is in its sector");
        dmi.reference_minus
            .require_spiral_preserved(1.0e-8)
            .expect("the projected reference is in its sector");
        assert!(
            dmi.reference_plus.moment_magnitude > 0.5,
            "{label}: the torus lost its moment (max |m_A| = {})",
            dmi.reference_plus.moment_magnitude
        );
        // Without H_SO the spiral energy is EVEN in q_s: a structural zero.
        assert!(
            dmi.reference_odd_part.abs() <= 1.0e-9,
            "{label}: E0(q) must be even in q_s without spin-orbit coupling; odd part \
             {:+.3e} Eh/cell",
            dmi.reference_odd_part
        );
    }
    // The first-order DMI exists on the chain without an inversion centre.
    assert!(
        small.d_first_order.abs() > 1.0e-8,
        "vacuous: no first-order DMI on the non-centrosymmetric chain ({:+.3e})",
        small.d_first_order
    );
    // ... and is EXACTLY linear in zeta: the spiral state does not depend on
    // zeta, and <H_SO> scales with the operator.
    let ratio = large.d_first_order / small.d_first_order;
    println!("[the Dzyaloshinskii-Moriya interaction CH] D1(2 zeta) / D1(zeta) = {ratio:.12}");
    assert!(
        (ratio - 2.0).abs() <= 1.0e-8,
        "the first-order DMI must be exactly linear in zeta: ratio {ratio:.12}"
    );
    // The self-consistent route, where it stayed in the sector: its gap to
    // the first-order number must shrink faster than zeta.
    if small.self_consistent_in_sector && large.self_consistent_in_sector {
        let gap_small = (small.d_self_consistent - small.d_first_order).abs();
        let gap_large = (large.d_self_consistent - large.d_first_order).abs();
        println!(
            "[the Dzyaloshinskii-Moriya interaction CH] |D_sc - D1| at zeta {gap_small:.3e}, at 2 zeta {gap_large:.3e}, ratio \
             {:.4} (0.25 for a zeta^2 gap, 0.5 would be first order)",
            gap_small / gap_large
        );
        assert!(
            gap_small <= 0.6 * gap_large,
            "the self-consistent DMI does not approach the first-order one as zeta -> 0: gaps \
             {gap_small:.3e} (zeta) vs {gap_large:.3e} (2 zeta)"
        );
    } else {
        println!(
            "[the Dzyaloshinskii-Moriya interaction CH] the unconstrained self-consistent run left the spiral sector on this \
             fixture (residuals {:.2e}/{:.2e}); the first-order route is the deliverable and \
             the comparison is not made",
            small.self_consistent_plus.spiral_residual, small.self_consistent_minus.spiral_residual
        );
    }
}

#[test]
fn the_mirror_image_chain_has_the_opposite_first_order_dmi() {
    let factors = [4usize, 1, 1];
    let zeta = table(&[(6, 4.0e-3, 1.0e-3), (1, 0.0, 0.0)]);
    let mut reports = Vec::new();
    for side in [1.0_f64, -1.0] {
        let (cell, primitive) = ch_chain(4.0, side);
        let mut state = torus_state(&primitive, factors);
        let request = planar_spiral(&cell, factors, 1.0);
        let dmi =
            dzyaloshinskii_moriya(&mut state, &request, &zeta, &spinor_options()).expect("DMI");
        report(if side > 0.0 { "H at +y" } else { "H at -y" }, &dmi);
        assert!(dmi.reference_plus.converged && dmi.reference_minus.converged);
        dmi.reference_plus
            .require_spiral_preserved(1.0e-8)
            .expect("the projected reference is in its sector");
        assert!(
            dmi.reference_plus.moment_magnitude > 0.5,
            "the torus lost its moment (max |m_A| = {})",
            dmi.reference_plus.moment_magnitude
        );
        assert!(
            dmi.reference_odd_part.abs() <= 1.0e-9,
            "E0(q) must be even in q_s: {:+.3e}",
            dmi.reference_odd_part
        );
        reports.push(dmi);
    }
    let plus = reports[0].d_first_order;
    let minus = reports[1].d_first_order;
    println!(
        "[the Dzyaloshinskii-Moriya interaction MIRROR] D1(+y) = {plus:+.9e}, D1(-y) = {minus:+.9e}, sum {:+.3e}",
        plus + minus
    );
    assert!(
        plus.abs() > 1.0e-8,
        "vacuous: no first-order DMI on the +y chain ({plus:+.3e})"
    );
    // sigma_y flips D_z and maps the planar spiral onto the reversed one:
    // E_DM(q) of the mirror image is exactly minus E_DM(q) of the original.
    assert!(
        (plus + minus).abs() <= 1.0e-9 * plus.abs().max(1.0e-12),
        "the mirror rule: D1(-y) must be exactly -D1(+y); got {plus:+.6e} and {minus:+.6e}"
    );
}
