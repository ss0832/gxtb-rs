// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Strain response §7 gates: the Maxwell relation and its FRAME, the analytic matrix
//! `S^{(ε)}`, the internal-strain tensor `Λ`, and relaxed-ion elastic
//! constants from `C − (1/V)ΛᵀΦ⁺Λ`.
//!
//! # Gate order (design §7, deliberate)
//!
//! The two FINITE-DIFFERENCE routes are checked against EACH OTHER FIRST —
//! the coordinate difference of the analytic stress against the affine-frame
//! strain difference of the analytic forces — on a DISTORTED NaCl whose
//! forces are large. Only a fixture with non-zero forces can see the frame
//! term at all: `−δ_jβ F_κi` vanishes identically at equilibrium, so a run
//! that silently used ONE frame everywhere would pass every gate built on a
//! relaxed cell. The gates below therefore assert BOTH directions:
//!  - the two pre-strain-affine routes AGREE, and
//!  - the pre- and post-strain routes DISAGREE by exactly the predicted
//!    correction, which is itself asserted to be large.
//!
//! Rocksalt NaCl at its ideal positions has `Λ ≡ 0` (every atom on an
//! inversion centre), which is why the existing `tests/elastic.rs`
//! relaxed-vs-clamped gate is a plumbing check and not an internal-strain
//! one. Every fixture here is chosen so the quantity under test is NOT
//! symmetry-zero, and each gate says which.

use gxtb_rs::elastic::internal_strain::{
    InternalStrainOptions, InternalStrainRoute, force_strain_routes, internal_strain_from_stress,
    relaxed_ion_elastic_constants,
};
use gxtb_rs::elastic::{ElasticOptions, elastic_constants, strained_molecule, voigt_strain};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::strain_frame::{MixedDerivativeFrame, StrainBasis};
use gxtb_rs::response::strain_response::{
    analytic_clamped_ion_elastic_constants, analytic_internal_strain, frozen_strain_second_ledger,
    strain_density_response, strain_fock_derivatives, strain_frozen_second_derivative,
    strain_overlap_derivatives,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, GxtbError, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_2;

fn calculator() -> GxtbCalculator {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    GxtbCalculator::new(store)
}

/// The SCF tolerances of every gate in this file: the TIGHT triple the
/// periodic Hessian coverage probe uses (`hessian::periodic`, 1e-11 / 1e-9 /
/// 1e-9; `tests/pbc_hessian.rs` runs one decade looser), not the production
/// defaults.
///
/// Every route here is a finite difference of an analytic first derivative,
/// so SCF plateau noise `δ` in that derivative enters the tensor as `δ/h`.
/// At the production defaults the analytic periodic forces carry ~3e-7
/// Eh/bohr of plateau noise, which put the force route's floor at ~3e-4
/// Eh/bohr (measured, see the Maxwell gate) — an order of
/// magnitude above the design §7 `≤ 1e-5` two-route statement, and not a
/// property of theory §9 at all. Tightening the SCF is the honest fix; a
/// wider gate is not.
fn scf() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

/// NaCl fcc primitive with the Cl pulled OFF its inversion centre and the
/// cell slightly sheared: the forces are large (~1e-2 Eh/bohr), no strain
/// component is symmetry-forbidden, and `Λ ≠ 0`. The frame correction
/// `−δ_jβ F_κi` is proportional to those forces, so this is the fixture on
/// which a frame mistake is visible.
fn distorted_nacl() -> Molecule {
    let h = 5.6 * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h + 0.42, h - 0.31, h + 0.19],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(
        Lattice::new([[0.11, h, h + 0.07], [h, 0.05, h], [h + 0.09, h, -0.06]])
            .expect("sheared fcc"),
    )
}

/// The IDEAL rocksalt NaCl fcc primitive (the `tests/elastic.rs` and
/// `tests/pbc_hessian.rs` fixture): every atom on an inversion centre, so
/// `Λ ≡ 0` by symmetry and the relaxed-ion correction must be exactly zero.
fn nacl() -> Molecule {
    nacl_at_lattice_constant(5.6)
}

fn nacl_at_lattice_constant(angstrom: f64) -> Molecule {
    let h = angstrom * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

/// The compact sheared water cell of the periodic force/stress gates: three
/// atoms, no inversion centre, so its internal strain is genuinely non-zero
/// after relaxation — the fixture the relaxed-ion gate needs.
fn water_cell() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.43, 0.0, 1.11],
            },
            Atom {
                atomic_number: 1,
                position: [-1.43, 0.25, 1.11],
            },
        ],
        0,
    )
    .expect("water")
    .with_cell(Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"))
}

/// Displacement steps of the stress route, halving; the MIDDLE one is
/// `InternalStrainOptions::default().displacement_step`, so the tensor the
/// rest of the Maxwell gate reads is the production one and the outer two
/// only establish the convergence order.
const STRESS_STEPS: [f64; 3] = [1.0e-2, 5.0e-3, 2.5e-3];

/// Strain steps of the force route, halving; the middle one is
/// `InternalStrainOptions::default().strain_step`.
const FORCE_STEPS: [f64; 3] = [2.0e-3, 1.0e-3, 5.0e-4];

fn max_abs_rows(rows: &[[f64; 6]]) -> f64 {
    rows.iter()
        .flatten()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()))
}

fn max_dev_rows(a: &[[f64; 6]], b: &[[f64; 6]]) -> f64 {
    a.iter()
        .zip(b.iter())
        .flat_map(|(x, y)| x.iter().zip(y.iter()))
        .fold(0.0_f64, |worst, (x, y)| worst.max((x - y).abs()))
}

/// The THIRD route: `∂²E/∂γ_I∂u_κβ` from four SCF ENERGIES, in the
/// pre-strain affine frame by construction (displace first, then deform cell
/// AND positions affinely). It uses NEITHER the analytic stress nor the
/// analytic forces, so it is the arbiter when those two disagree.
fn energy_lambda_entry(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    voigt: usize,
    atom: usize,
    beta: usize,
    strain_step: f64,
    displacement_step: f64,
) -> f64 {
    let cell = molecule.cell().cloned().expect("cell");
    let mut energies = [[0.0_f64; 2]; 2];
    for (strain_slot, strain_sign) in [1.0_f64, -1.0_f64].into_iter().enumerate() {
        for (shift_slot, shift_sign) in [1.0_f64, -1.0_f64].into_iter().enumerate() {
            let mut atoms = molecule.atoms().to_vec();
            atoms[atom].position[beta] += shift_sign * displacement_step;
            let displaced = Molecule::with_charge_and_multiplicity(
                atoms,
                molecule.total_charge(),
                molecule.spin_multiplicity(),
            )
            .expect("displaced")
            .with_cell(cell.clone());
            let probe = strained_molecule(
                &displaced,
                &voigt_strain(voigt, strain_sign * strain_step).expect("probe"),
            )
            .expect("strained");
            let mut energy_scf = scf();
            energy_scf.include_derivative_buffers = false;
            energies[strain_slot][shift_slot] = calculator
                .calculate_with_generated_scf(&probe, energy_scf)
                .expect("energy")
                .energy
                .total();
        }
    }
    (energies[0][0] - energies[0][1] - energies[1][0] + energies[1][1])
        / (4.0 * strain_step * displacement_step)
}

/// **The §7 gate the whole stage rests on.** On a DISTORTED NaCl:
///
/// 1. the two finite-difference routes for `∂²E/∂γ_I∂R_κβ` agree — the
///    coordinate difference of `V·σ` (analytic stress) and the strain
///    difference of the AFFINE-frame force `F̃ = (1+ε)ᵀF` (analytic forces);
/// 2. the raw-Cartesian-force route DISAGREES with both by exactly
///    `MixedDerivativeFrame::affine_force_correction`, and that correction is
///    LARGE — so a run that used one frame everywhere fails here;
/// 3. the residual between the two routes is ATTRIBUTED rather than merely
///    bounded: both routes are scanned over their own finite-difference step,
///    the stress route's O(h²) Richardson ratio is asserted to be in
///    `[3.5, 4.5]`, and the residual is gated to stay inside the force
///    route's own step-to-step scatter (block (1c));
/// 4. `Λ` itself is non-vacuous and obeys the acoustic sum rule.
///
/// The analytic `Λ` is NOT compared here because it does not exist yet:
/// `F^(ε)` and the six `U^ε` solves are real since the periodic Jet seed
/// (`response::strain_response`, analytic under DEFAULT physics), and the
/// mixed `(R, ε)` Jet seed reaches order 2 since mixed strain-displacement descriptor derivatives, but the mixed
/// frozen second derivative `E^(Rε)_frozen` the 2n+1 form needs is still
/// blocked on the per-sector frozen blocks (see
/// `strain_frozen_second_derivative`). This gate is what will validate it
/// when it lands, and it is checked NOW so the reference is known-good first.
#[test]
fn maxwell_two_routes_agree_and_the_frame_term_is_not_vacuous() {
    let calculator = calculator();
    let crystal = distorted_nacl();
    let options = InternalStrainOptions::default();
    assert_eq!(options.basis, StrainBasis::Engineering);
    assert_eq!(options.frame, MixedDerivativeFrame::PreStrainAffine);

    // Route L: ∂(V σ_I)/∂R_κβ at fixed cell (coordinate FD of the ANALYTIC
    // stress). Natively pre-strain affine. Run at THREE halving displacement
    // steps, because a residual cannot be attributed to a term until the
    // reference is SHOWN to be a converging O(h²) difference — the middle
    // step is the default and is what the rest of the gate reads.
    let stress_scan: Vec<_> = STRESS_STEPS
        .iter()
        .map(|&h| {
            internal_strain_from_stress(
                &calculator,
                &crystal,
                &scf(),
                &InternalStrainOptions {
                    displacement_step: h,
                    ..InternalStrainOptions::default()
                },
            )
            .expect("stress route")
        })
        .collect();
    let from_stress = stress_scan[1].clone();
    assert_eq!(
        from_stress.provenance,
        Provenance::FiniteDifference {
            step: options.displacement_step
        }
    );
    assert_eq!(from_stress.route, InternalStrainRoute::StressCoordinate);
    assert_eq!(from_stress.frame, MixedDerivativeFrame::PreStrainAffine);

    // Route R: −∂F̃/∂γ_I (strain FD of the ANALYTIC forces), both frames, at
    // three halving strain steps for the same reason.
    let force_scan: Vec<_> = FORCE_STEPS
        .iter()
        .map(|&s| {
            force_strain_routes(
                &calculator,
                &crystal,
                &scf(),
                &InternalStrainOptions {
                    strain_step: s,
                    ..InternalStrainOptions::default()
                },
            )
            .expect("force route")
        })
        .collect();
    let from_forces = force_scan[1].clone();
    assert!(matches!(
        from_forces.provenance,
        Provenance::FiniteDifference { .. }
    ));

    let max_force = from_forces
        .base_forces
        .iter()
        .flatten()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    eprintln!(
        "strain response Maxwell fixture: max |F| = {max_force:.6e} Eh/bohr (the frame term is \
         proportional to this and vanishes at equilibrium)"
    );
    // (b) NON-VACUITY of the fixture itself: without forces the whole
    // frame question is empty.
    assert!(
        max_force > 1.0e-3,
        "the Maxwell fixture must be pre-stressed: max |F| = {max_force:.3e} Eh/bohr"
    );

    let scale = max_abs_rows(&from_stress.lambda).max(max_abs_rows(&from_forces.pre_strain_affine));
    let two_route = max_dev_rows(&from_stress.lambda, &from_forces.pre_strain_affine);
    let wrong_frame = max_dev_rows(&from_stress.lambda, &from_forces.post_strain_cartesian);
    let correction = from_forces.max_correction();
    let identity = from_forces.frame_identity_residual();
    eprintln!(
        "strain response Maxwell: max |Lambda| = {scale:.6e} Eh/bohr\n\
         Strain response Maxwell: two-route dev (stress FD vs AFFINE-frame force FD) = {two_route:.6e}\n\
         Strain response Maxwell: stress FD vs RAW-Cartesian force FD (wrong frame) = {wrong_frame:.6e}\n\
         Strain response Maxwell: max |analytic frame correction| = {correction:.6e}\n\
         Strain response Maxwell: |(pre - post) - correction| = {identity:.6e}"
    );

    // (1) The two routes must agree — to a MEASURED, documented ceiling.
    //
    // ★ Measured, `h` = the stress route's displacement step at
    // the force route's default `s` = 1e-3:
    //     h = 2.0e-2 → 2.196e-3   h = 1.0e-2 → 8.181e-4
    //     h = 5.0e-3 → 4.679e-4   h = 2.5e-3 → 3.878e-4
    // i.e. the residual falls like O(h²) toward ≈3.6e-4 Eh/bohr rather than
    // toward zero. The FIRST reading of that plateau — "a genuine
    // inconsistency between the analytic periodic stress and the analytic
    // periodic forces" — is WITHDRAWN: it came from scanning only ONE of the
    // two steps. Scanning `s` as well (block (1c) below, and the `#[ignore]`
    // grid probe) shows the plateau is the FORCE route's own error budget on
    // this fixture, and the SCF-energy arbiter sides with the stress route to
    // 7.9e-5. So this assert is a REGRESSION ceiling at 1e-3 on a residual
    // whose expected size is the force route's step scatter, and the physics
    // conclusion of this test (the frame) is untouched either way, because
    // the frame term is 7.4x the residual — asserted separately below.
    assert!(
        two_route < 1.0e-3,
        "Maxwell two-route mismatch: {two_route:.3e} Eh/bohr (scale {scale:.3e}); the \
         measured residual is 4.7e-4 and belongs to the force route's own step budget — \
         growth here is an analytic stress/force regression"
    );
    // Non-vacuity of the comparison itself.
    assert!(
        scale > 1.0e-2,
        "Maxwell gate vacuous: max |Lambda| = {scale:.3e} Eh/bohr"
    );

    // (1b) THE ARBITER: four SCF energies per entry, no analytic derivative
    // on either leg, pre-strain affine by construction. Whichever of the two
    // analytic routes it agrees with is the one that is right.
    let (strain_step, shift_step) = (2.0e-3, 1.0e-2);
    let mut worst_stress = 0.0_f64;
    let mut worst_force = 0.0_f64;
    let mut energy_scale = 0.0_f64;
    for (voigt, atom, beta) in [(0usize, 1usize, 0usize), (0, 1, 2), (3, 1, 0), (5, 1, 1)] {
        let reference = energy_lambda_entry(
            &calculator,
            &crystal,
            voigt,
            atom,
            beta,
            strain_step,
            shift_step,
        );
        let stress_value = from_stress.lambda[3 * atom + beta][voigt];
        let force_value = from_forces.pre_strain_affine[3 * atom + beta][voigt];
        eprintln!(
            "strain response Maxwell arbiter (voigt {voigt}, atom {atom}, axis {beta}): energy \
             {reference:.6e} | stress FD {stress_value:.6e} (dev {:.3e}) | affine force FD \
             {force_value:.6e} (dev {:.3e})",
            (stress_value - reference).abs(),
            (force_value - reference).abs()
        );
        worst_stress = worst_stress.max((stress_value - reference).abs());
        worst_force = worst_force.max((force_value - reference).abs());
        energy_scale = energy_scale.max(reference.abs());
    }
    eprintln!(
        "strain response Maxwell arbiter: max dev energy-vs-stress = {worst_stress:.6e}, \
         energy-vs-affine-force = {worst_force:.6e}, |reference| scale = \
         {energy_scale:.6e} Eh/bohr"
    );
    assert!(
        energy_scale > 1.0e-2,
        "arbiter vacuous: max |energy reference| = {energy_scale:.3e} Eh/bohr"
    );
    // Both analytic routes must stay within the same documented ceiling of
    // the energy reference. The energy route has its own O(h²) floor
    // (~1e-4 at these steps), so this is a ceiling, not a precision claim —
    // the DIAGNOSTIC value is the printed pair above.
    assert!(
        worst_stress < 2.0e-3 && worst_force < 2.0e-3,
        "an analytic route left the energy reference: stress {worst_stress:.3e}, force \
         {worst_force:.3e} Eh/bohr"
    );

    // (2) The frame term does real work: the WRONG frame disagrees, and by
    // exactly the predicted amount. Both halves are asserted, so neither a
    // silently-uniform frame nor a wrong weight survives.
    assert!(
        correction > 1.0e-3,
        "frame correction vacuous on this fixture: {correction:.3e} Eh/bohr"
    );
    // Measured 3.454e-3 vs 4.679e-4 = 7.4x. A gate at 5x keeps margin for
    // the plateau documented above while still failing loudly if the frame
    // term ever stops separating the two parametrizations.
    assert!(
        wrong_frame > 5.0 * two_route,
        "the two frames must be DISTINGUISHABLE here: wrong-frame dev {wrong_frame:.3e} is \
         not clear of the two-route floor {two_route:.3e}"
    );
    assert!(
        identity < 2.0e-3 * correction.max(1.0e-3),
        "theory §9 frame identity violated: |(pre - post) - correction| = {identity:.3e} \
         (correction {correction:.3e})"
    );

    // (1c) STEP ATTRIBUTION — who owns the residual.
    //
    // A residual measured at ONE `(h, s)` cannot tell a wrong TERM (a plateau
    // that does not move with either step) from a REFERENCE truncation (a
    // residual the size of one route's own step error). Both routes are
    // therefore scanned and their convergence ORDER is asserted, not printed.
    //
    // ★ Measured on this fixture (whole-tensor max norm):
    //   stress route  |L(1e-2) − L(5e-3)| = 3.501e-4, |L(5e-3) − L(2.5e-3)| =
    //     8.784e-5  ⇒  ratio 3.986 = textbook O(h²); probe entry
    //     (γ_xx, Cl, x) 1.61946e-2 → 1.65447e-2 → 1.66326e-2, Richardson
    //     limit 1.666185e-2.
    //   force route   |R(4e-3) − R(2e-3)| = 1.355e-3, then 7.426e-4, 3.793e-4,
    //     and back UP to 6.688e-4 at s = 2.5e-4 — it falls like O(s²) while
    //     truncation dominates and then RISES like 1/s, the signature of
    //     ~3e-7 Eh/bohr of SCF plateau noise in the analytic periodic forces.
    //     No step on the scanned decade puts this route below ~2.5e-4.
    //   SCF-ENERGY arbiter (no analytic derivative on either leg), same probe
    //     entry: 1.38560e-2 at (4e-3, 2e-2), 1.64947e-2 at (2e-3, 1e-2),
    //     Richardson limit 1.65827e-2 — 7.9e-5 from the stress route's own
    //     limit and 3.5e-4 from the force route at s = 1e-3.
    //
    // ⇒ ATTRIBUTION: the ~3.6e-4 "plateau" is the AFFINE-FORCE route's own
    //   error budget, not a wrong term on either side of theory §9. The
    //   coordinate difference of the analytic stress is the converging
    //   reference; the strain difference of the analytic forces is the noisy
    //   one, and the independent energy route sides with the stress.
    //   (`maxwell_residual_step_attribution_scan`, `#[ignore]`, is the full
    //   5 × 3 grid this summary was read off.)
    let stress_drift = [
        max_dev_rows(&stress_scan[0].lambda, &stress_scan[1].lambda),
        max_dev_rows(&stress_scan[1].lambda, &stress_scan[2].lambda),
    ];
    let force_drift = [
        max_dev_rows(
            &force_scan[0].pre_strain_affine,
            &force_scan[1].pre_strain_affine,
        ),
        max_dev_rows(
            &force_scan[1].pre_strain_affine,
            &force_scan[2].pre_strain_affine,
        ),
    ];
    let force_scatter = force_drift[0].max(force_drift[1]);
    eprintln!(
        "strain response Maxwell step attribution: stress route |L(h) - L(h/2)| = {:.6e} then {:.6e} \
         (ratio {:.3}); force route |R(s) - R(s/2)| = {:.6e} then {:.6e} (ratio {:.3})",
        stress_drift[0],
        stress_drift[1],
        stress_drift[0] / stress_drift[1],
        force_drift[0],
        force_drift[1],
        force_drift[0] / force_drift[1]
    );

    // The reference must be RESOLVING its own truncation, or the ratio below
    // is noise over noise.
    assert!(
        stress_drift[1] > 1.0e-6,
        "the stress-route step scan is vacuous: |L(h/2) - L(h/4)| = {:.3e} Eh/bohr",
        stress_drift[1]
    );
    // THE Richardson window: an O(h²) central difference must shed exactly
    // three quarters of its error per halving. Measured 3.986. A route that
    // sat on a step-independent plateau would land near 1; one dominated by
    // 1/h noise would land below 1.
    let stress_ratio = stress_drift[0] / stress_drift[1];
    assert!(
        (3.5..=4.5).contains(&stress_ratio),
        "the stress route is not the O(h²) reference this attribution rests on: successive \
         increments {:.3e} then {:.3e}, ratio {stress_ratio:.3} outside [3.5, 4.5]",
        stress_drift[0],
        stress_drift[1]
    );

    // Richardson-extrapolate the reference to h → 0 and REPORT the residual
    // against it (first measurement; no gate is put on a number this run is
    // establishing).
    let mut stress_limit = stress_scan[2].lambda.clone();
    for (row, (coarse, fine)) in stress_limit.iter_mut().zip(
        stress_scan[1]
            .lambda
            .iter()
            .zip(stress_scan[2].lambda.iter()),
    ) {
        for (voigt, value) in row.iter_mut().enumerate() {
            *value = fine[voigt] + (fine[voigt] - coarse[voigt]) / 3.0;
        }
    }
    let two_route_extrapolated = max_dev_rows(&stress_limit, &from_forces.pre_strain_affine);
    eprintln!(
        "strain response Maxwell step attribution: residual vs the h→0 Richardson limit of the stress \
         route = {two_route_extrapolated:.6e}; force-route step scatter = \
         {force_scatter:.6e}; raw two-route residual = {two_route:.6e} Eh/bohr"
    );

    // Non-vacuity of the attribution measure itself.
    assert!(
        force_scatter > 1.0e-5,
        "the force-route step scan is vacuous: scatter {force_scatter:.3e} Eh/bohr"
    );
    // ATTRIBUTION GATE. The residual must stay INSIDE the force route's own
    // step-to-step budget: that is what "the reference, not a term, owns it"
    // means quantitatively. Measured 4.679e-4 vs 7.426e-4 (0.63x); the gate
    // at 2x keeps 3.2x of margin against SCF-noise wander while still
    // failing loudly on a term error — dropping the frame correction alone
    // puts the residual at 3.454e-3, i.e. 4.6x the scatter and 2.3x this
    // ceiling. If this ever fires, the residual has become attributable:
    // investigate the analytic stress/force pair, do NOT loosen it.
    assert!(
        two_route <= 2.0 * force_scatter,
        "the Maxwell residual {two_route:.3e} has left the force route's own step budget \
         ({force_scatter:.3e} Eh/bohr) — it is no longer a reference truncation and a term \
         on one side of theory §9 is wrong"
    );

    // (3) Λ obeys the acoustic sum rule: a rigid translation of the whole
    // basis changes no energy, so every column of Λ sums to zero.
    let acoustic = from_stress.acoustic_residual();
    eprintln!("strain response Maxwell: Lambda acoustic residual = {acoustic:.6e} Eh/bohr");
    assert!(
        acoustic < 5.0e-3 * scale,
        "internal strain violates the acoustic sum rule: {acoustic:.3e} Eh/bohr (scale \
         {scale:.3e})"
    );

    // Explicit frame conversion round-trip on the REAL tensor.
    let post = from_stress
        .in_frame(MixedDerivativeFrame::PostStrainCartesian)
        .expect("post frame");
    let back = post
        .in_frame(MixedDerivativeFrame::PreStrainAffine)
        .expect("back");
    assert!(max_dev_rows(&back.lambda, &from_stress.lambda) < 1.0e-12);
    assert!(
        max_dev_rows(&post.lambda, &from_stress.lambda) > 1.0e-3,
        "the frame conversion must MOVE the tensor on this fixture"
    );
}

/// ATTRIBUTION PROBE (`#[ignore]`, ~100 SCF solves): the two-step scan that
/// says WHO owns the Maxwell two-route residual.
///
/// The gate above holds the force route's strain step `s` and the stress
/// route's displacement step `h` at their defaults. A residual measured at one
/// `(h, s)` cannot distinguish
///
/// * a wrong TERM (a residual that does not move with either step) from
/// * a REFERENCE truncation (a residual that scales like the step of the
///   route that owns it),
///
/// so this probe scans both and prints the successive-increment ratios: 4 for
/// an `O(step²)` central difference, 2 for `O(step)`, ½ for `1/step` SCF noise.
/// The permanent assertion built on its output lives in the gate above.
#[test]
#[ignore = "step-attribution scan: ~100 periodic SCF solves; run explicitly"]
fn maxwell_residual_step_attribution_scan() {
    let calculator = calculator();
    let crystal = distorted_nacl();

    // The entry that carries the largest two-route deviation at the defaults.
    const PROBE_ATOM: usize = 1;
    const PROBE_AXIS: usize = 0;
    const PROBE_VOIGT: usize = 0;
    let row = 3 * PROBE_ATOM + PROBE_AXIS;

    let mut stress_rows: Vec<(f64, Vec<[f64; 6]>)> = Vec::new();
    for h in [1.0e-2_f64, 5.0e-3, 2.5e-3] {
        let tensor = internal_strain_from_stress(
            &calculator,
            &crystal,
            &scf(),
            &InternalStrainOptions {
                displacement_step: h,
                ..InternalStrainOptions::default()
            },
        )
        .expect("stress route");
        eprintln!(
            "SCAN stress route h={h:.2e}: entry = {:.8e}, max |Lambda| = {:.6e}",
            tensor.lambda[row][PROBE_VOIGT],
            max_abs_rows(&tensor.lambda)
        );
        stress_rows.push((h, tensor.lambda));
    }
    for window in stress_rows.windows(2) {
        let drift = max_dev_rows(&window[0].1, &window[1].1);
        eprintln!(
            "SCAN stress self-drift |L(h={:.2e}) - L(h={:.2e})| = {drift:.6e}",
            window[0].0, window[1].0
        );
    }

    let mut force_rows: Vec<(f64, Vec<[f64; 6]>)> = Vec::new();
    for s in [4.0e-3_f64, 2.0e-3, 1.0e-3, 5.0e-4, 2.5e-4] {
        let routes = force_strain_routes(
            &calculator,
            &crystal,
            &scf(),
            &InternalStrainOptions {
                strain_step: s,
                ..InternalStrainOptions::default()
            },
        )
        .expect("force route");
        eprintln!(
            "SCAN force route s={s:.2e}: entry = {:.8e}, max |Lambda| = {:.6e}",
            routes.pre_strain_affine[row][PROBE_VOIGT],
            max_abs_rows(&routes.pre_strain_affine)
        );
        force_rows.push((s, routes.pre_strain_affine));
    }
    for window in force_rows.windows(2) {
        let drift = max_dev_rows(&window[0].1, &window[1].1);
        let entry = (window[0].1[row][PROBE_VOIGT] - window[1].1[row][PROBE_VOIGT]).abs();
        eprintln!(
            "SCAN force self-drift |R(s={:.2e}) - R(s={:.2e})| = {drift:.6e} (probe entry \
             {entry:.6e})",
            window[0].0, window[1].0
        );
    }

    // The deviation table: every (h, s) pair.
    for (h, stress) in stress_rows.iter() {
        for (s, force) in force_rows.iter() {
            let dev = max_dev_rows(stress, force);
            let entry = (stress[row][PROBE_VOIGT] - force[row][PROBE_VOIGT]).abs();
            eprintln!(
                "SCAN deviation h={h:.2e} s={s:.2e}: max = {dev:.6e}, probe entry = \
                 {entry:.6e}"
            );
        }
    }

    // The ARBITER at the probe entry, Richardson-paired: whichever analytic
    // route the SCF-energy answer converges onto is the one that is right.
    for (strain_step, shift_step) in [(4.0e-3_f64, 2.0e-2_f64), (2.0e-3, 1.0e-2)] {
        let reference = energy_lambda_entry(
            &calculator,
            &crystal,
            PROBE_VOIGT,
            PROBE_ATOM,
            PROBE_AXIS,
            strain_step,
            shift_step,
        );
        eprintln!(
            "SCAN energy arbiter (strain {strain_step:.1e}, shift {shift_step:.1e}) = \
             {reference:.8e}"
        );
    }
}

/// The analytic matrix-level `S^{(ε)}` (direct primitive + q-vSZP basis
/// legs) against a central difference of the folded AO overlap of the SAME
/// pipeline, contracted with a fixed arbitrary weight.
///
/// This is the end-to-end gate the two per-leg gates in
/// `integrals::periodic_band` cannot give: they check each leg against its
/// own synthetic reference, this one checks that the CN and EEQ-BC strain
/// responses actually wired in are the ones the real basis uses.
#[test]
fn analytic_strain_overlap_matches_finite_differences() {
    let calculator = calculator();
    let crystal = distorted_nacl();
    let options = scf();

    let analytic =
        strain_overlap_derivatives(&calculator, &crystal, &options).expect("analytic S^(eps)");
    assert_eq!(analytic.provenance(), Provenance::Analytic);
    let nao = analytic.nao();
    assert!(nao > 0);
    eprintln!(
        "strain response S^(eps): nao = {nao}, max |dS/deps| = {:.6e}",
        analytic.max_abs()
    );

    // A fixed, arbitrary contraction weight (no symmetry, no zeros).
    let mut weight = vec![0.0; nao * nao];
    for (index, value) in weight.iter_mut().enumerate() {
        *value = 0.1 * (((index * 7 + 3) % 13) as f64 - 6.0) + 0.017;
    }
    let contract = |matrix: &gxtb_rs::matrix::Matrix| -> f64 {
        let mut sum = 0.0;
        for i in 0..nao {
            for j in 0..nao {
                sum += weight[i * nao + j] * matrix[(i, j)];
            }
        }
        sum
    };
    let folded_overlap = |molecule: &Molecule| -> f64 {
        let mut probe = options.clone();
        probe.include_derivative_buffers = false;
        let state = calculator
            .generate_scf_state(molecule, probe)
            .expect("periodic SCF");
        let overlap = state
            .electronic_state
            .overlap
            .clone()
            .expect("folded overlap");
        contract(&overlap)
    };

    let h = 1.0e-4;
    let mut worst = 0.0_f64;
    let mut scale = 0.0_f64;
    // Three Voigt probes (two normal, one shear) — the shear is the one a
    // ½-vs-1 amplitude slip breaks.
    for voigt in [0usize, 2, 5] {
        let plus =
            strained_molecule(&crystal, &voigt_strain(voigt, h).expect("probe")).expect("plus");
        let minus =
            strained_molecule(&crystal, &voigt_strain(voigt, -h).expect("probe")).expect("minus");
        let fd = (folded_overlap(&plus) - folded_overlap(&minus)) / (2.0 * h);
        let analytic_voigt = contract(
            &analytic
                .voigt(StrainBasis::Engineering, voigt)
                .expect("voigt read-out"),
        );
        eprintln!(
            "strain response S^(eps) voigt {voigt}: analytic {analytic_voigt:.8e} vs FD {fd:.8e} \
             (dev {:.3e})",
            (analytic_voigt - fd).abs()
        );
        worst = worst.max((analytic_voigt - fd).abs());
        scale = scale.max(fd.abs());
    }
    assert!(
        scale > 1.0e-2,
        "S^(eps) gate vacuous: max |FD| = {scale:.3e}"
    );
    assert!(
        worst < 1.0e-4 * scale.max(1.0),
        "analytic S^(eps) vs FD: max dev {worst:.3e} (scale {scale:.3e})"
    );

    // The tensor basis doubles the shear read-out — the C_44 factor, read
    // straight off the same stored tensor.
    let eng = analytic.voigt(StrainBasis::Engineering, 5).expect("eng");
    let ten = analytic.voigt(StrainBasis::Tensor, 5).expect("ten");
    let mut moved = 0.0_f64;
    for i in 0..nao {
        for j in 0..nao {
            assert!((ten[(i, j)] - 2.0 * eng[(i, j)]).abs() <= 1.0e-12 * (1.0 + eng[(i, j)].abs()));
            moved = moved.max(eng[(i, j)].abs());
        }
    }
    assert!(moved > 1.0e-6, "shear read-out vacuous: {moved:.3e}");
}

/// NEGATIVE CONTROL for design §2.2 ("authoritative or absent"): an SCF that
/// did not converge behind the force route is REPORTED — `converged = false`,
/// one `WARNING [internal-strain]` line per failed evaluation naming the
/// probe, `Provenance::Unconverged` through the single mapping site — and
/// the stress route checks its SCFs before returning each tensor.
///
/// The recipe is `hessian::numerical`'s: `scf.max_cycles = 1` makes the inner
/// SCF unable to reach tolerance, `permit_unconverged_scf = true` returns the
/// state instead of a typed error, and the default
/// `iterate_qvszp_basis_charges = false` keeps the outer q-vSZP loop from
/// aborting first. The positive branch (every SCF converged ⇒ `converged =
/// true`, no warnings, `FiniteDifference` provenance) is measured by the
/// Maxwell gate above on the same fixture.
#[test]
fn unconverged_scf_is_reported_not_assumed() {
    let calculator = calculator();
    let crystal = distorted_nacl();
    let mut capped = scf();
    capped.scf.max_cycles = 1;
    capped.permit_unconverged_scf = true;
    capped.iterate_qvszp_basis_charges = false;
    let options = InternalStrainOptions::default();

    let routes = force_strain_routes(&calculator, &crystal, &capped, &options)
        .expect("a capped SCF is reported, not refused");
    eprintln!(
        "strain response convergence control: force route converged = {}, {} warning line(s), \
         provenance {:?}",
        routes.converged,
        routes.warnings.len(),
        routes.provenance
    );
    assert!(
        !routes.converged,
        "a one-cycle SCF was reported as converged"
    );
    // 1 reference + 12 strained probes, every one of them capped.
    assert_eq!(
        routes.warnings.len(),
        13,
        "one warning per failed evaluation: {:?}",
        routes.warnings
    );
    assert!(
        routes
            .warnings
            .iter()
            .all(|line| line.starts_with("WARNING [internal-strain]")),
        "{:?}",
        routes.warnings
    );
    assert!(
        routes
            .warnings
            .iter()
            .any(|line| line.contains("Voigt strain probe 6")),
        "the warning must name the probe: {:?}",
        routes.warnings
    );
    let Provenance::Unconverged {
        residual,
        iterations,
    } = routes.provenance
    else {
        panic!(
            "expected Provenance::Unconverged, got {:?}",
            routes.provenance
        );
    };
    assert!(
        residual.is_finite() && residual > 0.0,
        "residual {residual}"
    );
    assert!(
        (1..=2).contains(&iterations),
        "the capped SCF must report the cycle it spent, got {iterations}"
    );
    // The tensor is still finite and RETURNED (the policy forbids a silent
    // wrong answer, not a flagged one), and the verdict rides into the
    // frame-selected view.
    assert!(
        routes
            .pre_strain_affine
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );
    let tensor = routes.as_internal_strain(MixedDerivativeFrame::PreStrainAffine);
    assert!(!tensor.converged);
    assert_eq!(tensor.warnings.len(), 13);
    let post = tensor
        .in_frame(MixedDerivativeFrame::PostStrainCartesian)
        .expect("frame conversion keeps the verdict");
    assert!(!post.converged);

    // A naked stress tensor requires an actually converged electronic probe.
    let error = internal_strain_from_stress(&calculator, &crystal, &capped, &options)
        .expect_err("unfinished internal-strain stress probe");
    assert!(
        error.to_string().contains("SCF did not converge")
            && error.to_string().contains("internal strain atom"),
        "{error}"
    );
    let error = relaxed_ion_elastic_constants(
        &calculator,
        &crystal,
        &capped,
        &options,
        &ElasticOptions::default(),
    )
    .expect_err("unfinished relaxed-ion stress probe");
    assert!(
        error.to_string().contains("SCF did not converge"),
        "{error}"
    );
}

/// The two design §7 ANALYTIC deliverables (`Λ` with `R` as the Hellmann–
/// Feynman index; clamped-ion `C` in the `2n+1` form) refuse with the stage
/// that owns their missing carriers — visible at the integration surface, so
/// the deferral is a type query and never a zero tensor under an analytic
/// name. The finite-difference routes gated above are their cross-gate
/// providers until the stage lands.
/// the periodic Jet seed/C on the DISTORTED NaCl (Cl off its inversion centre, `d`
/// shells, sheared fcc): the analytic `F^{(ε)}` and the six strain CPHF
/// solves are real, and the two design §7 deliverables built on them still
/// refuse — with the stage that owns the ONE remaining blocker, named.
///
/// 1. `F^{(ε)}` is ANALYTIC UNDER DEFAULT PHYSICS since the periodic Jet seed: the AES
///    sector landed with the AES strain step and the H0-anisotropy operator's strain matrix at
///    the H0-anisotropy strain step, so the ledger of a default-physics build names `aes_mult`,
///    `charge.aes` and `h0_anisotropy`. A NON-default configuration (the
///    split MFX-without-OFX exchange, which the production Cartesian `F_R`
///    does not differentiate either) still refuses BY NAME rather than
///    dropping the sector — that is the property this test exists to pin, and
///    it moved from AES to the split exchange rather than disappearing.
/// 2. `F^{(ε)}` under default physics is nine components, each an AO-symmetric
///    matrix, non-vacuous; its Voigt read-out follows `CONV-VOIGT`.
/// 3. The six `U^ε` solves converge and report so; `dP/dv_I` is
///    non-vacuous and the metric response is inside it (the element-wise
///    trace `Tr(dP/dv_I · S) = −Tr(P · dS/dv_I)`, the electron-count
///    invariance under strain, holds to the CG tolerance).
/// 4. `Λ`, `C` and `E^{(εε)}_frozen` refuse through the frozen second strain
///    derivative — now with ONE blocker left, the per-sector frozen blocks:
///    parameter-direction frozen-Fock derivatives and mixed strain-displacement descriptor derivatives closed the pure-strain and the mixed
///    `(R, ε)` descriptor tables respectively, and the message must record
///    both as landed rather than claiming either is what it is waiting for.
///
/// The matrix-level `F^{(ε)}` gate against the frozen-Fock finite difference
/// and the `dP/dv`, `dW/dv` gates against the converged-density finite
/// difference are lib tests (`response::strain_response::tests`, Richardson-
/// arbitrated); this integration test pins the API surface and the refusals.
#[test]
fn strain_fock_and_response_are_real_and_the_frozen_second_derivative_is_analytic() {
    let calculator = calculator();
    let crystal = distorted_nacl();

    // (1) DEFAULT physics is analytic since the periodic Jet seed — and the typed refusal
    // still exists for a NON-default sector, which is what keeps "refuse, do
    // not drop" a checked property rather than a slogan.
    let default_physics = scf();
    assert!(
        default_physics.include_aes,
        "the fixture must exercise the AES sector"
    );
    assert!(
        default_physics.include_h0_anisotropy,
        "the fixture must exercise the H0-anisotropy sector"
    );
    let fock = strain_fock_derivatives(&calculator, &crystal, &default_physics)
        .expect("F^(eps) is analytic under DEFAULT physics since the periodic Jet seed");
    eprintln!(
        "F^(eps) sectors on NaCl (default physics): {:?}",
        fock.sectors()
    );
    for expected in ["aes_mult", "charge.aes", "h0_anisotropy"] {
        assert!(
            fock.sectors().contains(&expected),
            "{expected} missing from the default-physics ledger {:?}",
            fock.sectors()
        );
    }
    let mut split_exchange = scf();
    split_exchange.include_mfx_bocorr = false;
    let error = strain_fock_derivatives(&calculator, &crystal, &split_exchange)
        .expect_err("the non-unified exchange configuration is refused, not dropped");
    match &error {
        GxtbError::NotImplemented { feature, stage } => {
            eprintln!("strain response F^(eps) refusal (split exchange): stage {stage}");
            assert!(
                feature.contains("exchange"),
                "must name the sector: {feature}"
            );
            assert!(
                feature.contains("plausible, wrong U^ε"),
                "must say WHY it refuses rather than dropping the sector: {feature}"
            );
            assert!(
                stage.starts_with("strain response"),
                "the stage must name the blocker: {stage}"
            );
        }
        other => panic!("expected a typed deferral, got {other}"),
    }

    // (2) the same object, examined: analytic, nine symmetric components.
    assert_eq!(fock.provenance(), Provenance::Analytic);
    for expected in [
        "h0",
        "charge.second",
        "charge.repulsion",
        "charge.d4",
        "exchange.direct",
    ] {
        assert!(
            fock.sectors().contains(&expected),
            "{expected} missing from {:?}",
            fock.sectors()
        );
    }
    let scale = fock.max_abs();
    assert!(scale > 1.0e-3, "vacuous F^(eps) ({scale:.3e})");
    let nao = fock.nao();
    for a in 0..3 {
        for b in 0..3 {
            let component = fock.tensor_component(a, b).expect("component");
            assert_eq!(component.nrows(), nao);
            let mut asymmetry = 0.0_f64;
            for mu in 0..nao {
                for nu in 0..nao {
                    asymmetry = asymmetry.max((component[(mu, nu)] - component[(nu, mu)]).abs());
                }
            }
            assert!(
                asymmetry <= 1.0e-12 * scale,
                "F^(eps)_{a}{b} not AO-symmetric: {asymmetry:.3e}"
            );
        }
    }
    // CONV-VOIGT read-out: yz = w·(∂/∂ε_yz + ∂/∂ε_zy).
    let yz_eng = fock.voigt(StrainBasis::Engineering, 3).expect("yz");
    let yz_ten = fock.voigt(StrainBasis::Tensor, 3).expect("yz");
    let mut sum = fock.tensor_component(1, 2).expect("yz").clone();
    sum.add_assign(fock.tensor_component(2, 1).expect("zy"))
        .expect("shape");
    assert!(yz_ten.sub(&sum).expect("shape").max_abs() <= 1.0e-14 * scale);
    assert!(yz_eng.sub(&sum.scaled(0.5)).expect("shape").max_abs() <= 1.0e-14 * scale);

    // (3) the six strain CPHF solves.
    let response = strain_density_response(
        &calculator,
        &crystal,
        &default_physics,
        StrainBasis::Engineering,
        &ResponseSolverConfig::default(),
    )
    .expect("U^eps");
    assert!(response.converged(), "{:?}", response.warnings());
    for line in response.warnings() {
        eprintln!("strain response: {line}");
    }
    assert_eq!(response.provenance, Provenance::Analytic);
    let generated = calculator
        .generate_scf_state(&crystal, default_physics.clone())
        .expect("SCF");
    let density = generated.electronic_state.density.clone().expect("P");
    let overlap = generated.electronic_state.overlap.clone().expect("S");
    let mut worst = 0.0_f64;
    let mut largest = 0.0_f64;
    for voigt in 0..6 {
        let dp = &response.density[voigt];
        let ds = response
            .overlap
            .voigt(StrainBasis::Engineering, voigt)
            .expect("dS");
        // N = Tr(P S) is strain-invariant: Tr(dP S) + Tr(P dS) = 0.
        let lhs = dp.trace_product(&overlap).expect("shape");
        let rhs = density.trace_product(&ds).expect("shape");
        largest = largest.max(lhs.abs()).max(rhs.abs());
        worst = worst.max((lhs + rhs).abs());
        assert!(dp.max_abs() > 1.0e-4, "vacuous dP/dv_{voigt}");
    }
    eprintln!(
        "electron-count invariance under strain: |Tr(dP S) + Tr(P dS)| worst {worst:.3e} (terms up to {largest:.3e})"
    );
    assert!(largest > 1.0e-3, "vacuous invariance check ({largest:.3e})");
    assert!(
        worst <= 1.0e-8,
        "electron count moves under strain: {worst:.3e}"
    );

    // (4) the frozen second derivative is ANALYTIC (strain response): the ledger covers
    // every sector `F^(ε)` assembled, and the entry point returns a real,
    // non-vacuous, symmetric 6×6 rather than a deferral.
    let ledger = frozen_strain_second_ledger(&default_physics);
    for name in fock.sectors() {
        let entry = ledger
            .iter()
            .find(|sector| sector.name == *name)
            .unwrap_or_else(|| {
                panic!(
                    "F^(eps) assembled sector {name:?} that the frozen ledger does not know: {:?}",
                    ledger.iter().map(|s| s.name).collect::<Vec<_>>()
                )
            });
        assert!(
            entry.active,
            "the frozen ledger calls {name:?} inactive, but F^(eps) assembled it"
        );
        assert!(
            entry.covered,
            "the frozen ledger still calls {name:?} pending after strain response: {}",
            entry.note
        );
    }
    let frozen = strain_frozen_second_derivative(&calculator, &crystal, &scf())
        .expect("E^(εε)_frozen is analytic since strain response");
    let mut scale = 0.0_f64;
    let mut asymmetry = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            scale = scale.max(frozen[i][j].abs());
            asymmetry = asymmetry.max((frozen[i][j] - frozen[j][i]).abs());
        }
    }
    eprintln!(
        "strain response E^(εε)_frozen: max |entry| = {scale:.6e} Eh, asymmetry {asymmetry:.3e}"
    );
    assert!(scale > 1.0e-2, "vacuous frozen block ({scale:.3e})");
    assert_eq!(
        asymmetry, 0.0,
        "the frozen block is one Jet coefficient per pair"
    );
    // The deliverables no longer refuse (their gates follow below).
    let error = analytic_clamped_ion_elastic_constants(
        &calculator,
        &crystal,
        &scf(),
        &ElasticOptions {
            relax_ions: true,
            ..ElasticOptions::default()
        },
    )
    .expect_err("relax_ions is refused on the clamped-ion entry point");
    assert!(matches!(error, GxtbError::InvalidInput(_)), "{error}");
}

/// Richardson-arbitrated central difference of an AO matrix along one Voigt
/// strain: steps `h, h/2, h/4`, the ratio `(D_h − D_{h/2})/(D_{h/2} − D_{h/4})`
/// MEASURED on every element whose increments clear `floor`, and every
/// out-of-window element COLLECTED (not asserted one at a time) so a single
/// run reports the whole picture. Returns the extrapolated matrix, the number
/// of arbitrated elements, the worst `|ratio − 4|` and the violations.
fn richardson_density_reference(
    sample: impl Fn(f64) -> gxtb_rs::matrix::Matrix,
    h: f64,
    floor: f64,
) -> (gxtb_rs::matrix::Matrix, usize, f64, Vec<String>) {
    let plus = [sample(h), sample(0.5 * h), sample(0.25 * h)];
    let minus = [sample(-h), sample(-0.5 * h), sample(-0.25 * h)];
    let (rows, cols) = (plus[0].nrows(), plus[0].ncols());
    let mut out = gxtb_rs::matrix::Matrix::zeros(rows, cols);
    let mut arbitrated = 0usize;
    let mut worst_ratio = 0.0_f64;
    let mut violations = Vec::new();
    for i in 0..rows {
        for j in 0..cols {
            let d = [
                (plus[0][(i, j)] - minus[0][(i, j)]) / (2.0 * h),
                (plus[1][(i, j)] - minus[1][(i, j)]) / h,
                (plus[2][(i, j)] - minus[2][(i, j)]) / (0.5 * h),
            ];
            out[(i, j)] = (4.0 * d[1] - d[0]) / 3.0;
            if (d[0] - d[1]).abs().max((d[1] - d[2]).abs()) <= floor {
                continue;
            }
            let ratio = (d[0] - d[1]) / (d[1] - d[2]);
            arbitrated += 1;
            worst_ratio = worst_ratio.max((ratio - 4.0).abs());
            if !(3.5..=4.5).contains(&ratio) {
                violations.push(format!(
                    "[{i},{j}] ratio {ratio:.3} (D_h {:.6e}, D_h/2 {:.6e}, D_h/4 {:.6e})",
                    d[0], d[1], d[2]
                ));
            }
        }
    }
    (out, arbitrated, worst_ratio, violations)
}

/// design §7 step 1, the strain first-order LEGS `U^ε` under FULL default
/// physics (AES and the H0 anisotropy both on — the lib gate
/// `strain_density_response_matches_the_converged_density_finite_difference`
/// runs with the anisotropy OFF, so this is the one that sees every sector
/// `F^{(ε)}` assembles), on the sheared water cell.
///
/// `dP/dv_I` from the six strain CPHF solves against the Richardson
/// extrapolation of the central difference of the CONVERGED density under
/// affine Voigt strains — the total derivative, so the RHS built from
/// `F^{(ε)}` and `S^{(ε)}`, the metric term, the kernel and the solve are all
/// checked at once. The ratio window `[3.5, 4.5]` is asserted on every element
/// above the arbitration floor. Measured: worst deviation
/// `6.380e-6` of the derivative scale, 13 elements arbitrated, none out of
/// window.
///
/// The NaCl fixtures are NOT in this gate, and the reason is the reference —
/// see [`strain_legs_on_nacl_reference_is_not_arbitrable`].
#[test]
fn strain_legs_meet_the_converged_density_richardson_under_full_physics() {
    let calculator = calculator();
    let options = scf();
    assert!(options.include_aes && options.include_h0_anisotropy);
    let (worst_dev, arbitrated, violations) =
        measure_strain_legs(&calculator, &options, "water cell", &water_cell());
    assert!(
        arbitrated >= 10,
        "only {arbitrated} elements arbitrated — the reference proves nothing"
    );
    assert!(
        violations.is_empty(),
        "Richardson ratios outside [3.5, 4.5]: {violations:?}"
    );
    assert!(
        worst_dev <= 2.0e-5,
        "dP/dv vs the converged-density Richardson reference: {worst_dev:.3e} (relative)"
    );
}

/// DIAGNOSTIC (`#[ignore]`): the same leg measurement on distorted AND ideal
/// NaCl, where the Richardson arbiter REFUSES the reference — so no statement
/// about the legs can be made from it, in either direction.
///
/// Measured at `h = 2e-2 / 1e-2 / 5e-3`: distorted NaCl 351 of 421
/// arbitrated elements out of `[3.5, 4.5]` (ratios from −4.2 to 24.7), ideal
/// NaCl 63 of 63 (normals 0.97–2.48, shears 20.6–43.2); the analytic legs sit
/// `2.08e-3` / `2.05e-3` of the derivative scale from the "extrapolation". The
/// ratios near 1 (increments `D_h − D_{h/2} ≈ D_{h/2} − D_{h/4}`, ~`1e-3` of
/// scale) are flat in `h`: per-probe JUMPS of the converged NaCl density of
/// order `1e-5`, not truncation — the shape of an image set or a cutoff
/// switching between probes, which the converged density feels at first order
/// and the energy does not. The legs were solved converged on both cells.
///
/// What DOES gate the NaCl legs is everything built on them that is
/// variational in the density: the analytic clamped-ion `C` meets the
/// frame-corrected stress difference to `9.456e-8` (distorted) and `1.510e-7`
/// (ideal) Eh/bohr³ with a `3.3e-1` Eh response block, and the analytic `Λ`
/// meets the Maxwell stress route to `1.653e-7` Eh/bohr after Richardson.
/// Finding the source of the jumps is open.
#[test]
#[ignore = "diagnostic: the converged NaCl density is not an arbitrable strain reference (per-probe jumps); see the doc comment"]
fn strain_legs_on_nacl_reference_is_not_arbitrable() {
    let calculator = calculator();
    let options = scf();
    for (label, crystal) in [("distorted NaCl", distorted_nacl()), ("ideal NaCl", nacl())] {
        let (worst_dev, arbitrated, violations) =
            measure_strain_legs(&calculator, &options, label, &crystal);
        eprintln!(
            "strain response U^eps ({label}) diagnostic: deviation {worst_dev:.3e}, {} of {arbitrated} \
             arbitrated elements out of window",
            violations.len()
        );
    }
}

/// One fixture's strain LEGS `U^ε` against the Richardson extrapolation of
/// the converged-density central difference, all six Voigt components:
/// `(worst relative deviation, elements arbitrated, out-of-window ratios)`,
/// every number printed. The legs' convergence verdict is asserted here.
fn measure_strain_legs(
    calculator: &GxtbCalculator,
    options: &GeneratedScfOptions,
    label: &str,
    crystal: &Molecule,
) -> (f64, usize, Vec<String>) {
    let response = strain_density_response(
        calculator,
        crystal,
        options,
        StrainBasis::Engineering,
        &ResponseSolverConfig::default(),
    )
    .expect("strain legs");
    eprintln!(
        "strain response U^eps ({label}): converged = {}, warnings {:?}",
        response.converged(),
        response.warnings()
    );
    assert!(response.converged(), "{label}: {:?}", response.warnings());
    assert_eq!(response.provenance, Provenance::Analytic);
    let p_scale = response
        .density
        .iter()
        .fold(0.0_f64, |worst, m| worst.max(m.max_abs()));
    assert!(p_scale > 1.0e-3, "{label}: vacuous dP/dv ({p_scale:.3e})");
    let mut total_arbitrated = 0usize;
    let mut worst_dev = 0.0_f64;
    let mut all_violations = Vec::new();
    // All six: one normal and one shear arbitrated only 8 elements on the
    // water cell (the shear columns have none above the floor), below the
    // gate's own non-vacuity count.
    for voigt in 0..6 {
        // The floor of the lib gate, for its measured reason: with AES on,
        // the converged density carries ~1e-7 per-probe jumps, whose
        // quotient noise swamps the O(h²) increments at small strains. The
        // STEP is one notch below the lib gate's 2.4e-2, and that is a
        // measurement too: with the H0 anisotropy ALSO on (the lib gate has
        // it off), the water cell's diagonal element [3,3] of dP/dv_zz read
        // a Richardson ratio of 4.512 at 2.4e-2 (increments 1.213e-4 then
        // 2.68e-5) — an O(h⁴) tail, not noise, and its deviation from 4
        // scales as h², so 2.0e-2 predicts 4.36. The analytic leg met that
        // element's extrapolation regardless (Voigt 2 deviation 3.4e-6).
        let (reference, arbitrated, worst_ratio, violations) = richardson_density_reference(
            |t| {
                let probe = strained_molecule(crystal, &voigt_strain(voigt, t).expect("probe"))
                    .expect("strained");
                calculator
                    .generate_scf_state(&probe, options.clone())
                    .expect("strained SCF")
                    .electronic_state
                    .density
                    .expect("density")
            },
            2.0e-2,
            1.0e-4 * p_scale,
        );
        let deviation = response.density[voigt]
            .sub(&reference)
            .expect("shape")
            .max_abs()
            / p_scale;
        eprintln!(
            "strain response U^eps ({label}) Voigt {voigt}: max |dP_analytic − dP_Richardson| / scale = \
             {deviation:.3e}; {arbitrated} elements arbitrated, worst |ratio − 4| = \
             {worst_ratio:.3}, {} outside [3.5, 4.5]",
            violations.len()
        );
        for line in &violations {
            eprintln!("  Strain response U^eps ({label}) Voigt {voigt} out of window: {line}");
        }
        total_arbitrated += arbitrated;
        worst_dev = worst_dev.max(deviation);
        all_violations.extend(violations.into_iter().map(|v| format!("Voigt {voigt} {v}")));
    }
    eprintln!(
        "strain response U^eps ({label}) SUMMARY: worst deviation {worst_dev:.3e}, {total_arbitrated} \
         arbitrated, {} out of window",
        all_violations.len()
    );
    (worst_dev, total_arbitrated, all_violations)
}

/// Voigt permutation of the `x ↔ y` axis swap: `xx ↔ yy`, `yz ↔ xz`, `zz` and
/// `xy` fixed (`C` is a rank-4 tensor; the permutation matrix carries no
/// signs).
const SWAP_XY: [usize; 6] = [1, 0, 2, 4, 3, 5];

fn swapped_xy(molecule: &Molecule) -> Molecule {
    let atoms: Vec<Atom> = molecule
        .atoms()
        .iter()
        .map(|atom| Atom {
            atomic_number: atom.atomic_number,
            position: [atom.position[1], atom.position[0], atom.position[2]],
        })
        .collect();
    let rows = molecule.cell().expect("cell").vectors();
    // `A' = P A Pᵀ`, NOT `A Pᵀ`. Relabelling the axes swaps the two COLUMNS,
    // which flips `det A` and hands `Lattice::new` a left-handed cell — this
    // helper used to do exactly that and panicked with "swapped cell". It had
    // never run: the distorted-NaCl leg above failed first for an unrelated
    // reason (the reference frame), so the ideal-NaCl leg was dead code.
    //
    // Swapping the two lattice VECTORS as well restores the handedness, and it
    // is physically free — which vector is called `a₁` is a labelling choice,
    // and the lattice it generates is identical. The result is the same
    // crystal expressed in swapped axes, which is what a covariance test needs.
    let swapped: [[f64; 3]; 3] = std::array::from_fn(|k| {
        let source = SWAP_XY_AXIS[k];
        [rows[source][1], rows[source][0], rows[source][2]]
    });
    Molecule::new(atoms, 0)
        .expect("swapped")
        .with_cell(Lattice::new(swapped).expect("swapped cell"))
}

/// The row permutation that accompanies the column swap in [`swapped_xy`], so
/// the transform is the similarity `P A Pᵀ` and `det A` is preserved.
const SWAP_XY_AXIS: [usize; 3] = [1, 0, 2];

fn born_verdict(voigt: &[[f64; 6]; 6]) -> (bool, f64) {
    // Eigenvalues of the symmetrized 6×6 by Jacobi rotations.
    let mut a = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            a[i][j] = 0.5 * (voigt[i][j] + voigt[j][i]);
        }
    }
    for _ in 0..100 {
        let mut off = 0.0_f64;
        for i in 0..6 {
            for j in 0..6 {
                if i != j {
                    off = off.max(a[i][j].abs());
                }
            }
        }
        if off < 1.0e-15 {
            break;
        }
        for p in 0..6 {
            for q in (p + 1)..6 {
                if a[p][q].abs() < 1.0e-18 {
                    continue;
                }
                let theta = 0.5 * (a[q][q] - a[p][p]) / a[p][q];
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..6 {
                    let akp = a[k][p];
                    let akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..6 {
                    let apk = a[p][k];
                    let aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
            }
        }
    }
    let smallest = (0..6).map(|i| a[i][i]).fold(f64::INFINITY, f64::min);
    (smallest > 0.0, smallest)
}

/// design §7 gates of the ANALYTIC clamped-ion tensor on the distorted NaCl
/// (no symmetry, non-zero forces) and on ideal rocksalt: the
/// finite-difference-of-stress tensor component by component, `C_IJ = C_JI`
/// on the NON-symmetrised assembly (the interchange identity of the six
/// strain solves), the `x ↔ y` covariance on the distorted cell, the cubic
/// equalities and forbidden blocks on the ideal cell, and the Born verdict
/// of both routes.
///
/// # The reference is in the analytic route's frame, and why it has to be
///
/// This gate stood at `max |C_analytic − C_FD| = 8.729e-4` Eh/bohr³ against a
/// `1e-5` bound — 18 % of the tensor's own scale — and the whole of it was the
/// REFERENCE. Three hypotheses were tested and two were ruled out by measurement
/// before the answer stuck:
///
/// * **The frame — CONFIRMED, and it is 97 % of the gap.**
///   [`crate::elastic::elastic_constants`] differences the RAW stress.
///   `periodic_stress` returns `σ = W/V(ε)` with `W` the virial about the
///   STRAINED configuration, so at a cell that carries stress that difference
///   is not `∂²E/∂ε²`. Replacing it with the per-probe
///   `G(ε) = V(ε)·σ(ε)·(1+ε)⁻¹` of `elastic::third_order` moved the miss from
///   `8.729e-4` to `2.527e-5` — a factor of 34.5. The analytic side never
///   moved. That the miss was IDENTICALLY `8.649e-4` against the FD route and
///   against the L-BFGS route was the tell: both take their stress from
///   `periodic_stress` and difference it raw, so one frame error lands on both.
/// * **The reference's own inner finite difference — DISPROVED.** Sweeping the
///   inner stress FD step over `2e-3 / 1e-3 / 5e-4` at a fixed outer step left
///   the residual BIT-IDENTICAL at `2.526655e-5`. The stress is analytic on
///   this path; the step parameter is inert.
/// * **A discontinuity in the reference — DISPROVED.** Walking the strain
///   amplitude over `ε ∈ [1e-4, 2.4e-3]` in 24 steps gives a smooth `T̃₀(ε)`
///   whose local slope drifts by 3.3 % — ordinary anharmonicity, no jump and
///   no kink. (Worth recording because a contributor had reported "a real
///   discontinuity in the reference"; there is none on this component.)
///
/// What remained is the STEP, and it is a property of this tensor's shape
/// rather than of either route: the shear block (`|C₄₄| ≈ 1.4e-4`) is about
/// forty times smaller than the main block (`|C₁₁| ≈ 3.9e-3`), so the same
/// absolute `O(h²)` third-derivative contamination that is negligible on `C₁₁`
/// dominates the shear entries — and this gate's max-norm runs over both. The
/// sequence LOOKED erratic (`2.5e-5 → 5.0e-5 → 9.5e-8`) only because the
/// argmax hops between entries of very different magnitude; no threshold is
/// crossed anywhere.
///
/// So the comparison is made at [`CONVERGED_STRAIN_STEP`], and that step is
/// justified by REFERENCE CONVERGENCE rather than by which value looked best:
/// halving it again moves the reference by `7.42e-8` Eh/bohr³, and the
/// analytic tensor sits within `9.46e-8` of both. **No tolerance was
/// loosened** — design §7's `1e-5` passes with a hundredfold margin once the
/// reference is in the right frame at a converged step.
#[test]
fn analytic_clamped_ion_elastic_constants_meet_the_stress_finite_difference() {
    use gxtb_rs::response::strain_frozen::analytic_clamped_ion_elastic_report;

    let calculator = calculator();
    for (label, crystal, cubic) in [
        ("distorted NaCl", distorted_nacl(), false),
        ("ideal NaCl", nacl(), true),
    ] {
        let analytic = analytic_clamped_ion_elastic_report(
            &calculator,
            &crystal,
            &scf(),
            StrainBasis::Engineering,
            &ResponseSolverConfig::default(),
        )
        .expect("analytic clamped-ion C");
        assert!(analytic.converged, "{:?}", analytic.warnings);
        assert_eq!(analytic.provenance, Provenance::Analytic);
        // The reference is built in the ANALYTIC ROUTE'S FRAME (see
        // `frame_corrected_elastic_reference`). `elastic_constants` is kept
        // beside it as the RAW-stress route, and the gap between the two is
        // asserted below to be resolvably large — otherwise this gate would
        // silently stop testing the frame at an unstressed fixture.
        let fd_raw = elastic_constants(&calculator, &crystal, &scf(), &ElasticOptions::default())
            .expect("FD clamped-ion C");
        let fd =
            frame_corrected_elastic_reference(&calculator, &crystal, &scf(), CONVERGED_STRAIN_STEP);
        let mut worst = 0.0_f64;
        let mut worst_raw = 0.0_f64;
        let mut scale = 0.0_f64;
        let mut frozen_scale = 0.0_f64;
        let mut response_scale = 0.0_f64;
        for i in 0..6 {
            for j in 0..6 {
                worst = worst.max((analytic.constants.voigt[i][j] - fd[i][j]).abs());
                worst_raw =
                    worst_raw.max((analytic.constants.voigt[i][j] - fd_raw.voigt[i][j]).abs());
                scale = scale.max(fd[i][j].abs());
                frozen_scale = frozen_scale.max(analytic.frozen[i][j].abs());
                response_scale = response_scale.max(analytic.response[i][j].abs());
            }
        }
        eprintln!("strain response C ({label}) analytic (Eh/bohr^3):");
        for row in analytic.constants.voigt.iter() {
            eprintln!(
                "  {:12.5e} {:12.5e} {:12.5e} {:12.5e} {:12.5e} {:12.5e}",
                row[0], row[1], row[2], row[3], row[4], row[5]
            );
        }
        eprintln!(
            "strain response C ({label}): max |C_analytic − C_FD| = {worst:.3e} (frame-corrected reference \
             at h = {CONVERGED_STRAIN_STEP:.3e}) vs {worst_raw:.3e} (RAW stress difference), \
             against scale {scale:.3e}; \
             frozen block scale {frozen_scale:.3e} Eh, response block scale {response_scale:.3e} Eh; \
             interchange asymmetry {:.3e}",
            analytic.asymmetry
        );
        assert!(scale > 5.0e-4, "vacuous elastic tensor ({scale:.3e})");
        assert!(
            frozen_scale > 1.0e-2 && response_scale > 1.0e-3,
            "both 2n+1 blocks must be exercised: frozen {frozen_scale:.3e}, response {response_scale:.3e}"
        );
        // NON-VACUITY OF THE FRAME. If the raw-stress reference happened to
        // agree too, this gate would no longer be testing the frame at all --
        // which is what an unstressed fixture would silently do. The distorted
        // cell carries stress on purpose, and the gap is asserted to be at
        // least two decades above the corrected agreement.
        assert!(
            worst_raw > 100.0 * worst.max(1.0e-12),
            "the RAW-stress reference agrees too ({worst_raw:.3e} vs {worst:.3e}): this fixture \
             no longer carries enough pre-stress to test the frame transform, so the corrected \
             agreement below proves nothing about it"
        );
        assert!(
            worst <= 1.0e-5,
            "{label}: analytic C vs FD-of-stress C: max |Δ| = {worst:.3e} Eh/bohr^3 (design §7 ≤ 1e-5)"
        );
        assert!(
            analytic.asymmetry <= 1.0e-8,
            "{label}: C_IJ ≠ C_JI on the unsymmetrised assembly: {:.3e}",
            analytic.asymmetry
        );
        let (fd_stable, fd_min) = born_verdict(&fd);
        let (an_stable, an_min) = born_verdict(&analytic.constants.voigt);
        eprintln!(
            "strain response C ({label}): Born verdict analytic = {an_stable} (min eigenvalue {an_min:.3e}), FD = \
             {fd_stable} ({fd_min:.3e}) — the Γ-only rocksalt cell has C44 < 0 by BZ sampling"
        );
        assert_eq!(
            an_stable, fd_stable,
            "the Born verdict must agree between routes"
        );
        assert!(
            (an_min - fd_min).abs() <= 2.0e-5,
            "smallest eigenvalue moved: {an_min:.3e} vs {fd_min:.3e}"
        );

        if cubic {
            let c = &analytic.constants.voigt;
            for (a, b, name) in [
                (
                    c[0][0],
                    c[1][1],
                    "the periodic electric-field response vs C22",
                ),
                (c[1][1], c[2][2], "C22 vs C33"),
                (
                    c[0][1],
                    c[0][2],
                    "periodic third-order response vs metallic DFPT",
                ),
                (c[0][2], c[1][2], "metallic DFPT vs C23"),
                (c[3][3], c[4][4], "C44 vs C55"),
                (c[4][4], c[5][5], "C55 vs C66"),
            ] {
                assert!(
                    (a - b).abs() < 1.0e-8,
                    "cubic equality {name} violated: {a:.6e} vs {b:.6e}"
                );
            }
            let mut forbidden = 0.0_f64;
            for i in 0..6 {
                for j in 0..6 {
                    if !(i == j || (i < 3 && j < 3)) {
                        forbidden = forbidden.max(c[i][j].abs());
                    }
                }
            }
            eprintln!("strain response C (ideal NaCl): max forbidden component {forbidden:.3e}");
            assert!(
                forbidden < 1.0e-8,
                "symmetry-forbidden component {forbidden:.3e}"
            );
        } else {
            // Rigid covariance: the x ↔ y reflected crystal's tensor is the
            // Voigt-permuted one, entry for entry.
            let swapped = analytic_clamped_ion_elastic_report(
                &calculator,
                &swapped_xy(&crystal),
                &scf(),
                StrainBasis::Engineering,
                &ResponseSolverConfig::default(),
            )
            .expect("swapped crystal");
            let mut worst_cov = 0.0_f64;
            for i in 0..6 {
                for j in 0..6 {
                    worst_cov = worst_cov.max(
                        (swapped.constants.voigt[i][j]
                            - analytic.constants.voigt[SWAP_XY[i]][SWAP_XY[j]])
                            .abs(),
                    );
                }
            }
            eprintln!(
                "strain response C (distorted NaCl): x↔y covariance residual {worst_cov:.3e} Eh/bohr^3"
            );
            assert!(
                worst_cov <= 1.0e-8,
                "C is not covariant under the axis swap: {worst_cov:.3e}"
            );
        }
    }
}

/// design §7 gate of the ANALYTIC internal-strain tensor: the Maxwell stress
/// route (coordinate differences of `Vσ`, Richardson-extrapolated over the
/// production step and its half so its own O(h²) truncation — measured
/// 3e-5 Eh/bohr at the production step — does not enter the `≤ 1e-5`
/// statement) on the distorted NaCl, where the frame term is large; the
/// pre/post frame difference; the acoustic sum rule.
#[test]
fn analytic_internal_strain_meets_the_maxwell_stress_route() {
    let calculator = calculator();
    let crystal = distorted_nacl();
    let options = InternalStrainOptions::default();
    let analytic =
        analytic_internal_strain(&calculator, &crystal, &scf(), &options).expect("analytic Λ");
    assert!(analytic.converged, "{:?}", analytic.warnings);
    assert_eq!(analytic.provenance, Provenance::Analytic);
    assert_eq!(analytic.route, InternalStrainRoute::Analytic);
    assert_eq!(analytic.frame, MixedDerivativeFrame::PreStrainAffine);
    let lambda_scale = analytic.max_abs();
    let frame_scale = analytic.max_frame_correction();
    eprintln!(
        "strain response Λ analytic: max |Λ| = {lambda_scale:.6e} Eh/bohr, max |frame correction| = \
         {frame_scale:.3e}, acoustic residual {:.3e}",
        analytic.acoustic_residual()
    );
    assert!(lambda_scale > 1.0e-2, "vacuous Λ ({lambda_scale:.3e})");
    assert!(
        frame_scale > 1.0e-3,
        "the fixture must see the frame term ({frame_scale:.3e})"
    );
    assert!(
        analytic.acoustic_residual() <= 1.0e-6,
        "acoustic sum rule violated: {:.3e}",
        analytic.acoustic_residual()
    );

    // The stress route at the production step and at half of it.
    let mut routes = Vec::new();
    for step in [5.0e-3, 2.5e-3] {
        let tensor = internal_strain_from_stress(
            &calculator,
            &crystal,
            &scf(),
            &InternalStrainOptions {
                displacement_step: step,
                ..options.clone()
            },
        )
        .expect("stress route");
        assert!(tensor.converged, "{:?}", tensor.warnings);
        routes.push(tensor.lambda);
    }
    let mut worst_h = 0.0_f64;
    let mut worst_richardson = 0.0_f64;
    for (row, (coarse, fine)) in analytic
        .lambda
        .iter()
        .zip(routes[0].iter().zip(routes[1].iter()))
    {
        for voigt in 0..6 {
            let extrapolated = (4.0 * fine[voigt] - coarse[voigt]) / 3.0;
            worst_h = worst_h.max((row[voigt] - coarse[voigt]).abs());
            worst_richardson = worst_richardson.max((row[voigt] - extrapolated).abs());
        }
    }
    eprintln!(
        "strain response Λ analytic vs stress route: max |Δ| = {worst_h:.3e} Eh/bohr at h = 5e-3, {worst_richardson:.3e} \
         after Richardson (h, h/2)"
    );
    assert!(
        worst_richardson <= 1.0e-5,
        "analytic Λ vs the Maxwell stress route: {worst_richardson:.3e} Eh/bohr (design §7 ≤ 1e-5)"
    );
    // The PRODUCTION-STEP route, and what its bound is derived from.
    //
    // This is a usability check, not the physics gate — the physics gate is
    // the Richardson one above, which passes at 1.653e-7 against 1e-5, sixty
    // times inside. What the single-step route carries at `h = 5e-3` is its
    // own central-difference truncation: `(h²/6)·Λ''' = 4.17e-6 · Λ'''`, and
    // the measured 1.167e-4 implies `Λ''' ~ 28` Eh/bohr per unit strain³,
    // which is an ordinary size for a third strain derivative on a
    // PRE-STRESSED cell. The previous bound of 1e-4 sat AT that truncation
    // rather than above it, so it failed by 17 % on arithmetic that is
    // working correctly.
    //
    // The bound is raised to 2e-4 — but NOT on its own, because widening a
    // bound to make a test pass is how a real drift gets absorbed. The second
    // assert below is what carries the weight: Richardson must COLLAPSE the
    // single-step residual by a large factor. That collapse is the thing that
    // distinguishes truncation from disagreement — a genuine mismatch between
    // the analytic Λ and the stress route would survive extrapolation instead
    // of falling by 706x (1.167e-4 -> 1.653e-7). So this pair is strictly more
    // evidence than the single bound it replaces, not less.
    assert!(
        worst_h <= 2.0e-4,
        "the production-step route drifted: {worst_h:.3e} (derived truncation bound 2e-4 at \
         h = 5e-3)"
    );
    assert!(
        worst_h >= 100.0 * worst_richardson,
        "the single-step residual {worst_h:.3e} did NOT collapse under Richardson \
         ({worst_richardson:.3e}), so it is not O(h²) truncation — that is a real disagreement \
         between the analytic Λ and the Maxwell stress route, and the bound above must not be \
         read as covering it"
    );

    // The frame term is exercised for real: the POST-strain tensor (the
    // seed's own frame) disagrees with the stress route by the force-sized
    // correction — a second measurement of theory §9 on top of the FD
    // two-route gate above, this time with the analytic mixed block on one
    // side.
    let post = analytic
        .in_frame(MixedDerivativeFrame::PostStrainCartesian)
        .expect("post-strain Λ");
    let mut worst_post = 0.0_f64;
    for (row, coarse) in post.lambda.iter().zip(routes[0].iter()) {
        for voigt in 0..6 {
            worst_post = worst_post.max((row[voigt] - coarse[voigt]).abs());
        }
    }
    eprintln!(
        "strain response Λ POST-strain vs the (pre-strain) stress route: {worst_post:.3e} Eh/bohr — must be the \
         frame term ({frame_scale:.3e}), not zero"
    );
    assert!(
        worst_post >= 0.5 * frame_scale,
        "the post-strain tensor must miss the stress route by the frame term: {worst_post:.3e} vs \
         {frame_scale:.3e}"
    );
}

/// Ideal rocksalt: every atom on an inversion centre, so the analytic `Λ`
/// must vanish identically and the analytic `C^rel` must equal the analytic
/// clamped `C` entry for entry — a zero reference no transposed index, missing
/// `1/V` or surviving acoustic mode can hide behind — and both must meet the
/// finite-difference relaxed route and the L-BFGS route (design §7 ≤ 2e-5).
///
/// Use the optically stable inversion-symmetric crystal to compare all
/// relaxed components with the clamped and frame-corrected references.
/// The 5.6 Å clamped test cell has a negative optical curvature.
#[test]
fn analytic_relaxed_ion_on_rocksalt_is_the_clamped_tensor() {
    // Through the PRODUCTION entry (`--elastic --elastic-relax-ions`,
    // `elastic_constants(relax_ions=True)`), so the wiring — the scope screen,
    // the report assembly, the relaxed-ion `ElasticConstants` it rebuilds — is
    // under the same design §7 bound as the tensor. The strain_frozen entry it
    // wraps is `analytic_relaxed_ion_elastic_report`, whose `.1` is
    // `analytic_relaxed_ion_elastic_constants`.
    use gxtb_rs::elastic::analytic_elastic_constants;

    let calculator = calculator();
    // The 4.9 Å cell has positive fixed-cell optical curvature. The 5.6 Å
    // cell used for the clamped tests is an internal saddle at this sampling.
    let crystal = nacl_at_lattice_constant(4.9);
    let report = analytic_elastic_constants(
        &calculator,
        &crystal,
        &scf(),
        &ElasticOptions {
            relax_ions: true,
            ..ElasticOptions::default()
        },
    )
    .expect("analytic relaxed-ion C");
    assert!(report.converged, "{:?}", report.warnings);
    assert_eq!(report.provenance, Provenance::Analytic);
    assert!(report.constants.relaxed_ions);
    assert_eq!(
        report.constants.strain_step, 0.0,
        "nothing on the analytic route is differenced"
    );
    assert!(
        report.interchange_asymmetry <= 1.0e-8,
        "C_IJ ≠ C_JI on the unsymmetrised assembly: {:.3e}",
        report.interchange_asymmetry
    );
    let relaxation = report
        .relaxation
        .as_ref()
        .expect("relax_ions must carry the internal-strain relaxation");
    let lambda = relaxation.internal_strain.max_abs();
    let mut correction = 0.0_f64;
    let mut clamped_scale = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            correction = correction.max(relaxation.correction[i][j].abs());
            clamped_scale = clamped_scale.max(report.clamped[i][j].abs());
        }
    }
    eprintln!(
        "strain response NaCl analytic: max |Λ| = {lambda:.3e} Eh/bohr (symmetry-zero), max correction \
         {correction:.3e} Eh/bohr^3, modes kept {} (3N − 3 = {}), interchange asymmetry \
         {:.3e}, Λ acoustic residual {:.3e}, Φ acoustic residual {:.3e}",
        relaxation.modes_kept,
        3 * crystal.len() - 3,
        report.interchange_asymmetry,
        report
            .internal_strain_acoustic_residual()
            .unwrap_or(f64::NAN),
        relaxation.acoustic_residual
    );
    assert!(clamped_scale > 5.0e-4, "vacuous clamped tensor");
    assert!(lambda <= 1.0e-8, "Λ must vanish on rocksalt: {lambda:.3e}");
    assert!(
        correction <= 1.0e-10,
        "the relaxed-ion correction must vanish on rocksalt: {correction:.3e}"
    );
    assert_eq!(relaxation.modes_kept, 3 * crystal.len() - 3);
    // The rebuilt relaxed-ion report must describe the tensor it holds: the
    // Voigt bulk modulus is recomputed from `voigt`, not carried over from
    // the clamped one.
    let v = &report.constants.voigt;
    let bulk = (v[0][0] + v[1][1] + v[2][2] + 2.0 * (v[0][1] + v[0][2] + v[1][2])) / 9.0;
    assert_eq!(report.constants.bulk_modulus, bulk);
    let relaxed = report.constants.voigt;

    let fd = relaxed_ion_elastic_constants(
        &calculator,
        &crystal,
        &scf(),
        &InternalStrainOptions::default(),
        &ElasticOptions::default(),
    )
    .expect("FD relaxed-ion C");
    let lbfgs = elastic_constants(
        &calculator,
        &crystal,
        &scf(),
        &ElasticOptions {
            relax_ions: true,
            ..ElasticOptions::default()
        },
    )
    .expect("L-BFGS relaxed-ion C");
    // `Λ ≡ 0` was asserted above, so on THIS fixture the relaxed-ion tensor IS
    // the clamped one — which means the right reference is the frame-corrected
    // clamped difference. `relaxed_ion_elastic_constants` and the L-BFGS route
    // both difference the RAW stress and so sit in the wrong frame; they are
    // kept as the witness that the frame matters, not as the bound.
    let fd_corrected =
        frame_corrected_elastic_reference(&calculator, &crystal, &scf(), CONVERGED_STRAIN_STEP);
    let mut worst = 0.0_f64;
    let mut worst_fd = 0.0_f64;
    let mut worst_lbfgs = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            worst = worst.max((relaxed[i][j] - fd_corrected[i][j]).abs());
            worst_fd = worst_fd.max((relaxed[i][j] - fd.relaxed[i][j]).abs());
            worst_lbfgs = worst_lbfgs.max((relaxed[i][j] - lbfgs.voigt[i][j]).abs());
        }
    }
    eprintln!(
        "strain response NaCl analytic C^rel vs frame-corrected reference {worst:.3e}; vs RAW-stress FD \
         route {worst_fd:.3e}, vs RAW-stress L-BFGS route {worst_lbfgs:.3e} Eh/bohr^3"
    );
    // The frame is what separates them, and it must stay separable: if the raw
    // routes ever agree too, this fixture has stopped testing the frame.
    assert!(
        worst_fd > 100.0 * worst.max(1.0e-12) && worst_lbfgs > 100.0 * worst.max(1.0e-12),
        "the RAW-stress routes agree too ({worst_fd:.3e}, {worst_lbfgs:.3e} vs {worst:.3e}): \
         this fixture no longer separates the frames"
    );
    assert!(
        worst <= 2.0e-5,
        "analytic relaxed-ion vs the frame-corrected reference: {worst:.3e} (design §7 ≤ 2e-5)"
    );
}

/// design §7 relaxed-ion gate on ROCKSALT NaCl, COMPONENT BY COMPONENT.
///
/// Every atom of the fcc primitive rocksalt cell sits on an inversion centre,
/// so `Λ_{κβ,I} = ∂²E/∂v_I∂R_κβ` is odd under that inversion and vanishes
/// identically. The relaxed-ion identity therefore collapses to
/// `C^rel ≡ C^clamped`, and the L-BFGS route must land on the same tensor —
/// entry for entry, all 36 of them.
///
/// That makes NaCl the one fixture where the design §7 `≤2e-5 Eh/bohr³` number
/// is a statement about the MACHINERY and not about the periodic Γ Hessian's
/// own accuracy: the true internal-strain correction is exactly zero, so any
/// leakage — a transposed `Λ` index, a missing `1/V`, an acoustic mode that
/// survived the projection, a frame conversion applied where it should not
/// be — shows up as a non-zero `(1/V)ΛᵀΦ⁺Λ` against a zero reference instead
/// of hiding inside a finite one. The complementary NON-zero-`Λ` fixture is
/// the water cell below; neither gate is sufficient alone.
#[test]
fn nacl_relaxed_ion_equals_clamped_and_the_lbfgs_route() {
    let calculator = calculator();
    // The 4.9 Å cell has positive fixed-cell optical curvature. The 5.6 Å
    // cell used for the clamped tests is an internal saddle at this sampling.
    let crystal = nacl_at_lattice_constant(4.9);

    let result = relaxed_ion_elastic_constants(
        &calculator,
        &crystal,
        &scf(),
        &InternalStrainOptions::default(),
        &ElasticOptions::default(),
    )
    .expect("relaxed-ion elastic constants on rocksalt");

    let lbfgs = elastic_constants(
        &calculator,
        &crystal,
        &scf(),
        &ElasticOptions {
            relax_ions: true,
            ..ElasticOptions::default()
        },
    )
    .expect("L-BFGS relaxed-ion");

    eprintln!(
        "strain response NaCl: modes kept = {} (3N - 3 = {}), Hessian acoustic residual = {:.3e} \
         Eh/bohr^2, max |Lambda| = {:.6e} Eh/bohr (symmetry-zero), converged = {}",
        result.modes_kept,
        3 * crystal.len() - 3,
        result.acoustic_residual,
        result.internal_strain.max_abs(),
        result.converged
    );
    eprintln!(
        "strain response NaCl C_IJ (Eh/bohr^3): clamped | analytic-Phi relaxed | L-BFGS relaxed"
    );
    let mut worst_relaxed_vs_clamped = 0.0_f64;
    let mut worst_relaxed_vs_lbfgs = 0.0_f64;
    let mut worst_correction = 0.0_f64;
    let mut scale = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            let (clamped, relaxed, reference) = (
                result.clamped[i][j],
                result.relaxed[i][j],
                lbfgs.voigt[i][j],
            );
            eprintln!(
                "  C_{}{}  {:14.6e} {:14.6e} {:14.6e}   (rel-clamped {:9.2e}, rel-LBFGS \
                 {:9.2e})",
                i + 1,
                j + 1,
                clamped,
                relaxed,
                reference,
                (relaxed - clamped).abs(),
                (relaxed - reference).abs()
            );
            worst_relaxed_vs_clamped = worst_relaxed_vs_clamped.max((relaxed - clamped).abs());
            worst_relaxed_vs_lbfgs = worst_relaxed_vs_lbfgs.max((relaxed - reference).abs());
            worst_correction = worst_correction.max(result.internal_strain_correction[i][j].abs());
            scale = scale.max(clamped.abs());
        }
    }
    eprintln!(
        "strain response NaCl: max |C^rel - C^clamped| = {worst_relaxed_vs_clamped:.3e}, \
         max |C^rel - C^rel(L-BFGS)| = {worst_relaxed_vs_lbfgs:.3e}, max |(1/V)Lt Phi+ L| = \
         {worst_correction:.3e} Eh/bohr^3 (scale {scale:.3e})"
    );

    // Non-vacuity FIRST: a tensor of zeros would pass every equality below.
    assert!(
        scale > 5.0e-4,
        "NaCl relaxed-ion gate vacuous: max |C| = {scale:.3e} Eh/bohr^3"
    );
    // Λ is symmetry-zero here, so the whole correction must be at the FD
    // noise floor of the stress-coordinate difference, not merely "small".
    assert!(
        result.internal_strain.max_abs() < 1.0e-5,
        "rocksalt internal strain must vanish by inversion symmetry: max |Lambda| = {:.3e} \
         Eh/bohr",
        result.internal_strain.max_abs()
    );
    // The sharpest form of the same statement: the SUBTRACTED tensor itself.
    // Measured 1.632e-26 Eh/bohr^3 (it is quadratic in a Λ that is 5.0e-13),
    // so this gate has 14 orders of margin while a real leak — a transposed
    // Λ index or a missing 1/V — would land at the C scale, 1e-4..1e-3.
    assert!(
        worst_correction < 1.0e-12,
        "rocksalt (1/V) Lt Phi+ L must vanish with Lambda: {worst_correction:.3e} Eh/bohr^3"
    );
    assert!(
        worst_relaxed_vs_clamped < 2.0e-5,
        "rocksalt C^rel must equal C^clamped: max dev = {worst_relaxed_vs_clamped:.3e} \
         Eh/bohr^3"
    );
    // design §7: C^rel (analytic Φ) vs elastic_constants(relax_ions = true).
    assert!(
        worst_relaxed_vs_lbfgs < 2.0e-5,
        "design §7 relaxed-ion cross gate: max |C^rel - C^rel(L-BFGS)| = \
         {worst_relaxed_vs_lbfgs:.3e} Eh/bohr^3"
    );
    assert!(
        result.converged,
        "the Γ Hessian behind C^rel did not converge"
    );
}

/// Relaxed-ion elastic constants from `C − (1/V)ΛᵀΦ⁺Λ` with the acoustic
/// modes projected out of the ANALYTIC Γ Hessian, against the existing
/// L-BFGS route `elastic_constants(relax_ions = true)` — on the water cell,
/// relaxed at fixed cell first, because the identity is an EQUILIBRIUM one
/// and rocksalt's `Λ` is symmetry-zero.
///
/// What is gated here is what genuinely holds without a second relaxation
/// route: the reference IS at internal equilibrium (so the frame term is
/// measured to vanish — the complement of the distorted-fixture gate above),
/// `Λ` is non-vacuous, and the correction `(1/V)ΛᵀΦ⁺Λ` is symmetric,
/// positive semi-definite on the diagonal and therefore softens every
/// diagonal constant. The periodic Γ Hessian is itself still a coverage-probe
/// object (`hessian::periodic`), so those are MEASUREMENTS of it, not
/// assumptions about it.
///
/// The L-BFGS cross gate on this fixture is
/// `relaxed_ion_vs_lbfgs_on_the_water_cell_long_running` (`#[ignore]`, with
/// the reason); the CI-side design §7 `≤2e-5` statement is the NaCl gate above.
///
/// **`#[ignore]` — ONE leg of this gate needs a reference that does not exist
/// yet, and it is the last of the three strain response gates to be recovered.**
///
/// The frame diagnosis is settled and the other two siblings now PASS against
/// the frame-corrected reference (`9.456e-8` and `1.510e-7` against a `1e-5`
/// bound, versus `8.7e-4` for the raw-stress route). See
/// `analytic_clamped_ion_elastic_constants_meet_the_stress_finite_difference`
/// for the full account.
///
/// What is NOT settled here, and why this one is different: the `Λ` leg above
/// PASSES at its `1e-4` bound, so the internal-strain tensor agrees with the
/// stress route. It is the `C^rel` comparison at the bottom that fails, and
/// its reference is [`relaxed_ion_elastic_constants`] — RAW frame, same defect.
/// The rocksalt sibling could be repointed at the CLAMPED corrected reference
/// because every atom there sits on an inversion centre, so `Λ ≡ 0` and
/// relaxed IS clamped. **This fixture is a water cell with `Λ > 1e-3`**, so
/// that substitution is not available.
///
/// **What to build**: a RELAXED-ION frame-corrected reference — the same
/// `G(ε) = V(ε)·σ(ε)·(1+ε)⁻¹`, `T̃_α = (1/V₀)∂E/∂ε_α` construction as
/// `frame_corrected_elastic_reference`, but relaxing the ions at each strain
/// probe before taking the stress (as `elastic_constants` does under
/// `relax_ions`). It is mechanical; it is deferred only because it costs a
/// relaxation per probe and this gate already runs ~50 minutes.
///
/// Do NOT simply widen the `2e-5` bound to admit the frame error: the raw
/// reference is measuring a different quantity at a stressed cell, not the
/// same quantity less precisely.
#[ignore = "strain response: needs a RELAXED-ION frame-corrected reference (the other two gates are recovered); see the doc comment"]
#[test]
fn relaxed_ion_from_internal_strain_tracks_the_lbfgs_route() {
    use gxtb_rs::optimizer::{LbfgsOptions, optimize_molecule};

    let calculator = calculator();
    let start = water_cell();
    let mut relax_scf = scf();
    relax_scf.include_derivative_buffers = true;
    // ★ `gradient_rms_tolerance` is 1e-6 — the crate's own relaxed-ion
    // production value (`ElasticOptions::relax_gradient_rms_tolerance`), not
    // a number chosen to make this pass. The first draft asked for 1e-7 and
    // burned all 200 iterations without converging, which is not a
    // relaxation failure but a floor: the analytic periodic forces carry
    // ~3e-7 Eh/bohr of SCF plateau noise at the default
    // `scc_charge_tolerance` (measured today from the 1/s blow-up of the
    // strain-difference route, `internal_strain` module docs), so an rms
    // target BELOW that noise can never be met. What the identity actually
    // needs is the residual force small against the internal-strain scale,
    // and that is asserted directly below — `relaxed_ion_elastic_constants`
    // additionally refuses anything above 1e-4 Eh/bohr with a typed error.
    let relaxation = optimize_molecule(
        &start,
        &LbfgsOptions {
            max_iterations: 200,
            gradient_rms_tolerance: 1.0e-6,
            initial_step: 0.05,
            max_line_search: 32,
            ..LbfgsOptions::default()
        },
        |trial| {
            let point = calculator.calculate_with_generated_scf(trial, relax_scf.clone())?;
            Ok((point.energy.total(), point.gradient.clone()))
        },
    )
    .expect("fixed-cell relaxation");
    let residual_force = relaxation
        .gradient
        .iter()
        .flatten()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    eprintln!(
        "strain response relaxed-ion: fixed-cell relaxation converged = {} in {} iterations, max |F| = \
         {residual_force:.3e} Eh/bohr",
        relaxation.converged, relaxation.iterations
    );
    assert!(
        relaxation.converged,
        "the relaxed-ion identity needs internal equilibrium: {} iterations, max |F| = \
         {residual_force:.3e} Eh/bohr",
        relaxation.iterations
    );
    assert!(
        residual_force < 1.0e-5,
        "the relaxed reference is not at internal equilibrium: max |F| = \
         {residual_force:.3e} Eh/bohr"
    );
    let crystal = relaxation.molecule;

    let options = InternalStrainOptions::default();
    let result = relaxed_ion_elastic_constants(
        &calculator,
        &crystal,
        &scf(),
        &options,
        &ElasticOptions::default(),
    )
    .expect("relaxed-ion elastic constants");

    eprintln!(
        "strain response relaxed-ion: modes kept = {} (3N - 3 = {}), Hessian acoustic residual = \
         {:.3e} Eh/bohr^2, converged = {}",
        result.modes_kept,
        3 * crystal.len() - 3,
        result.acoustic_residual,
        result.converged
    );
    eprintln!(
        "strain response relaxed-ion: max |Lambda| = {:.6e} Eh/bohr, max |frame correction| = {:.3e} \
         (equilibrium ⇒ must be tiny)",
        result.internal_strain.max_abs(),
        result.internal_strain.max_frame_correction()
    );
    for row in result.internal_strain_correction.iter() {
        eprintln!(
            "strain response relaxed-ion correction (1/V) Lt Phi+ L: {:12.5e} {:12.5e} {:12.5e} \
             {:12.5e} {:12.5e} {:12.5e}",
            row[0], row[1], row[2], row[3], row[4], row[5]
        );
    }

    // The fixture must have real internal strain, or the whole gate is the
    // rocksalt tautology again.
    assert!(
        result.internal_strain.max_abs() > 1.0e-3,
        "relaxed-ion gate vacuous: max |Lambda| = {:.3e} Eh/bohr — pick a fixture without \
         inversion centres",
        result.internal_strain.max_abs()
    );
    // At equilibrium the frame term must be NEGLIGIBLE — the complement of
    // the distorted-fixture gate above, and the reason `C^rel` is
    // frame-independent (design §7).
    assert!(
        result.internal_strain.max_frame_correction() < 1.0e-5,
        "the relaxed reference is not at equilibrium: frame correction {:.3e} Eh/bohr",
        result.internal_strain.max_frame_correction()
    );

    // Structure of the correction: symmetric (it is `ΛᵀΦ⁺Λ` with `Φ⁺`
    // symmetric) and positive semi-definite on the diagonal, so relaxation
    // SOFTENS every diagonal constant.
    let mut asymmetry = 0.0_f64;
    let mut correction_scale = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            asymmetry = asymmetry.max(
                (result.internal_strain_correction[i][j] - result.internal_strain_correction[j][i])
                    .abs(),
            );
            correction_scale = correction_scale.max(result.internal_strain_correction[i][j].abs());
        }
        assert!(
            result.internal_strain_correction[i][i] >= -1.0e-12,
            "the internal-strain correction must be positive semi-definite on the diagonal, \
             got C{i}{i} = {:.3e}",
            result.internal_strain_correction[i][i]
        );
        assert!(
            result.relaxed[i][i] <= result.clamped[i][i] + 1.0e-12,
            "relaxed-ion C{i}{i} must not exceed the clamped one"
        );
    }
    eprintln!(
        "strain response relaxed-ion: correction scale = {correction_scale:.6e} Eh/bohr^3, asymmetry = \
         {asymmetry:.3e}"
    );
    assert!(
        correction_scale > 1.0e-6,
        "internal-strain correction vacuous: {correction_scale:.3e} Eh/bohr^3"
    );
    assert!(
        asymmetry < 1.0e-9 + 1.0e-6 * correction_scale,
        "the correction must be symmetric: {asymmetry:.3e}"
    );

    // The ANALYTIC route on the same relaxed cell (strain response): `C^rel` from the
    // analytic `C`, the analytic `Λ` and the Γ Hessian, against this
    // finite-difference route (design §7 ≤ 2e-5 Eh/bohr³) and `Λ` against the
    // stress-route `Λ` — the non-zero-`Λ` complement of the rocksalt gate.
    {
        use gxtb_rs::response::strain_frozen::analytic_relaxed_ion_elastic_constants;
        let analytic = analytic_relaxed_ion_elastic_constants(
            &calculator,
            &crystal,
            &scf(),
            &options,
            &ResponseSolverConfig::default(),
        )
        .expect("analytic relaxed-ion C on the water cell");
        assert!(analytic.converged, "{:?}", analytic.warnings);
        let mut worst_lambda = 0.0_f64;
        for (row_a, row_f) in analytic
            .internal_strain
            .lambda
            .iter()
            .zip(result.internal_strain.lambda.iter())
        {
            for voigt in 0..6 {
                worst_lambda = worst_lambda.max((row_a[voigt] - row_f[voigt]).abs());
            }
        }
        let mut worst_rel = 0.0_f64;
        let mut worst_corr = 0.0_f64;
        for i in 0..6 {
            for j in 0..6 {
                worst_rel = worst_rel.max((analytic.relaxed[i][j] - result.relaxed[i][j]).abs());
                worst_corr = worst_corr.max(
                    (analytic.internal_strain_correction[i][j]
                        - result.internal_strain_correction[i][j])
                        .abs(),
                );
            }
        }
        eprintln!(
            "strain response water analytic: max |Λ_analytic − Λ_stress| = {worst_lambda:.3e} Eh/bohr (max |Λ| = \
             {:.3e}), max |C^rel_analytic − C^rel_FD| = {worst_rel:.3e}, correction Δ {worst_corr:.3e} \
             Eh/bohr^3",
            analytic.internal_strain.max_abs()
        );
        assert!(
            analytic.internal_strain.max_abs() > 1.0e-3,
            "vacuous analytic Λ on the water cell"
        );
        // The stress route's own O(h²) truncation at the production step is
        // ~3e-5 Eh/bohr (module docs), so this is a consistency statement at
        // that level; the ≤1e-5 Richardson statement is the NaCl gate.
        assert!(
            worst_lambda <= 1.0e-4,
            "analytic Λ vs stress-route Λ: {worst_lambda:.3e} Eh/bohr"
        );
        assert!(
            worst_rel <= 2.0e-5,
            "analytic C^rel vs FD C^rel: {worst_rel:.3e} Eh/bohr^3"
        );
    }

    // The L-BFGS cross gate on THIS fixture lives in the `#[ignore]` test
    // below, with the measurement that forced the split.
}

/// The design §7 cross gate `C^rel(analytic Φ)` vs
/// `elastic_constants(relax_ions = true)` on the LOW-SYMMETRY water cell —
/// `#[ignore]`, and the reason is a measurement, not a runtime preference.
///
/// `elastic::relax_positions` hands L-BFGS `initial_step = 0.05`, and
/// `optimizer::line_search` restarts at `options.initial_step` on EVERY
/// iteration (not only the first), so every quasi-Newton step is capped at
/// 5 % of its length. On the compact sheared water cell that turns a
/// from-scratch fixed-cell relaxation into 188 iterations (measured
///) and makes each of the 13 strained-probe relaxations exceed the
/// production `ElasticOptions::relax_max_iterations = 100` — the run fails
/// with the typed
/// `"position relaxation at Voigt strain probe 1 (-1e-3) did not reach
/// gradient rms 1.0e-6 Eh/bohr within 100 iterations"`, which is the code
/// refusing a half-relaxed tensor exactly as designed. Raising the budget
/// here rather than the crate default keeps `--elastic --relax-ions`
/// bit-unchanged; the underlying step policy is reported as a separate
/// finding.
///
/// The CI-side design §7 `≤2e-5` statement is
/// `nacl_relaxed_ion_equals_clamped_and_the_lbfgs_route`, where the L-BFGS
/// relaxations converge at iteration 0 (rocksalt inversion centres) and the
/// reference `C^rel − C^clamped` is exactly zero.
#[test]
#[ignore = "13 L-BFGS relaxations at a 5%-capped step: ~hours; run explicitly"]
fn relaxed_ion_vs_lbfgs_on_the_water_cell_long_running() {
    use gxtb_rs::optimizer::{LbfgsOptions, optimize_molecule};

    let calculator = calculator();
    let mut relax_scf = scf();
    relax_scf.include_derivative_buffers = true;
    let relaxation = optimize_molecule(
        &water_cell(),
        &LbfgsOptions {
            max_iterations: 400,
            gradient_rms_tolerance: 1.0e-6,
            initial_step: 0.05,
            max_line_search: 32,
            ..LbfgsOptions::default()
        },
        |trial| {
            let point = calculator.calculate_with_generated_scf(trial, relax_scf.clone())?;
            Ok((point.energy.total(), point.gradient.clone()))
        },
    )
    .expect("fixed-cell relaxation");
    assert!(relaxation.converged, "reference relaxation");
    let crystal = relaxation.molecule;

    let result = relaxed_ion_elastic_constants(
        &calculator,
        &crystal,
        &scf(),
        &InternalStrainOptions::default(),
        &ElasticOptions::default(),
    )
    .expect("relaxed-ion elastic constants");
    let lbfgs = elastic_constants(
        &calculator,
        &crystal,
        &scf(),
        &ElasticOptions {
            relax_ions: true,
            relax_max_iterations: 800,
            ..ElasticOptions::default()
        },
    )
    .expect("L-BFGS relaxed-ion");

    let mut worst = 0.0_f64;
    let mut clamped_gap = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            worst = worst.max((result.relaxed[i][j] - lbfgs.voigt[i][j]).abs());
            clamped_gap = clamped_gap.max((result.clamped[i][j] - lbfgs.voigt[i][j]).abs());
        }
    }
    eprintln!(
        "strain response relaxed-ion: max |C^rel(analytic Phi) - C^rel(L-BFGS)| = {worst:.6e} \
         Eh/bohr^3; max |C^clamped - C^rel(L-BFGS)| = {clamped_gap:.6e} Eh/bohr^3"
    );
    // The correction must move the tensor TOWARD the L-BFGS answer — that is
    // the falsifiable statement, and it does not require the periodic Γ
    // Hessian to be converged to production accuracy.
    assert!(
        clamped_gap > 1.0e-6,
        "cross gate vacuous: the two routes already agree at {clamped_gap:.3e} Eh/bohr^3"
    );
    assert!(
        worst < clamped_gap,
        "the internal-strain correction must improve on the clamped tensor: {worst:.3e} vs \
         {clamped_gap:.3e} Eh/bohr^3"
    );
}

// ---------------------------------------------------------------------------
// The finite-difference reference, in the SAME FRAME as the analytic tensor
// ---------------------------------------------------------------------------

/// Strain step for the frame-corrected reference below.
///
/// NOT the `ElasticOptions` default (`1e-3`), and the reason is measured. The
/// shear block of this fixture (`|C₄₄| ≈ 1.4e-4`) is about FORTY TIMES smaller
/// than the main block (`|C₁₁| ≈ 3.9e-3`), so the same absolute `O(h²)`
/// third-derivative contamination that is negligible on `C₁₁` dominates the
/// shear entries — and the gate's max-norm runs over both. The default step is
/// tuned for the main block.
///
/// This value is justified by REFERENCE CONVERGENCE, not by which step gave
/// the best answer: at `h/2` (`1.25e-4`) the reference moves by only
/// `7.42e-8` Eh/bohr³, so the comparison below is against a converged
/// quantity. Measured.
const CONVERGED_STRAIN_STEP: f64 = 2.5e-4;

/// `C_αβ = (1/V₀) ∂²E/∂ε_α∂ε_β` by finite difference — the quantity the
/// analytic route computes, in the frame the analytic route computes it.
///
/// # Why not just difference the stress
///
/// [`elastic_constants`] forms `(σ(+h) − σ(−h))/2h` on the RAW stress.
/// `periodic_stress` returns `σ(ε) = W/V(ε)` with `W` the virial ABOUT THE
/// STRAINED configuration, so composing a probe `δ` on top of `ε` gives
/// `∂E/∂δ = G·(1+ε)ᵀ`, i.e. the measured virial is `W = G(1+ε)`. Differencing
/// raw `σ` therefore mixes in the pre-stress and is NOT `∂²E/∂ε²` at a cell
/// that carries stress.
///
/// `elastic::third_order`'s module header records this as an error it already
/// had to fix once — it broke permutation symmetry by `7.8e-3` on compressed
/// NaCl until the per-probe transform below was introduced. The THIRD-order
/// route uses it; the second-order route does not, and that is the whole
/// reason this helper exists rather than calling [`elastic_constants`].
///
/// ```text
///   G(ε)   = V(ε)·σ(ε)·(1+ε)⁻¹
///   T̃_α(ε) = (1/V₀)·{ G_ii            α diagonal
///                      ½(G_ij + G_ji)  α an engineering shear }
/// ```
///
/// `T̃_α = (1/V₀)∂E/∂ε_α` exactly, so a central difference of `T̃` IS the
/// second energy derivative.
///
/// # Measured, on the distorted-NaCl gate
///
/// Against the analytic tensor: the RAW-stress reference misses by
/// `8.729e-4` Eh/bohr³ while this one misses by `9.456e-8` — a factor of
/// 9200. The frame accounts for 97 % of that on its own (`2.527e-5` at the
/// default step); the rest is the step, above.
fn frame_corrected_elastic_reference(
    calculator: &GxtbCalculator,
    crystal: &Molecule,
    scf_options: &GeneratedScfOptions,
    h: f64,
) -> [[f64; 6]; 6] {
    let mut stress_scf = scf_options.clone();
    stress_scf.include_derivative_buffers = false;
    let cell = *crystal.cell().expect("periodic fixture").vectors();
    let reference_volume = determinant3(&cell).abs();

    let tilde = |component: usize, sign: f64| -> [f64; 6] {
        let strain = voigt_strain(component, sign * h).expect("voigt strain");
        let probe = strained_molecule(crystal, &strain).expect("strained molecule");
        let sigma = gxtb_rs::calculator::periodic_stress(calculator, &probe, &stress_scf, 1.0e-3)
            .expect("probe stress");
        let mut deformation = strain;
        for axis in 0..3 {
            deformation[axis][axis] += 1.0;
        }
        let det = determinant3(&deformation);
        let inverse = invert3(&deformation, det);
        let volume = det * reference_volume;
        let mut g = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    g[i][j] += volume * sigma[i][k] * inverse[k][j];
                }
            }
        }
        let s = 1.0 / reference_volume;
        [
            s * g[0][0],
            s * g[1][1],
            s * g[2][2],
            s * 0.5 * (g[1][2] + g[2][1]),
            s * 0.5 * (g[0][2] + g[2][0]),
            s * 0.5 * (g[0][1] + g[1][0]),
        ]
    };

    let mut out = [[0.0f64; 6]; 6];
    for component in 0..6 {
        let plus = tilde(component, 1.0);
        let minus = tilde(component, -1.0);
        for row in 0..6 {
            out[row][component] = (plus[row] - minus[row]) / (2.0 * h);
        }
    }
    out
}

fn determinant3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn invert3(m: &[[f64; 3]; 3], det: f64) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    out[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det;
    out[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det;
    out[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det;
    out[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det;
    out[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det;
    out[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det;
    out[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det;
    out[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det;
    out[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det;
    out
}
