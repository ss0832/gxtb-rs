// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Part-level gates for the mechanism-B/C force adjoint: each leg of the 2n+1
//! form measured on its own, against an identity that does not go through the
//! other two.
//!
//! The end-to-end comparison against the arbitrated difference of the
//! production gradient lives in `tests/nn_force_adjoint_jet.rs`. What is here
//! is what that comparison cannot separate: a wrong leg and a wrong total look
//! identical on the assembled table.

use super::*;
use crate::calculator::GxtbCalculator;
use crate::molecule::{Atom, Molecule};
use crate::response::ResponseSolverConfig;

fn calculator() -> GxtbCalculator {
    let store =
        crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
    GxtbCalculator::new(store)
}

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

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-11;
    options.scf.max_cycles = 400;
    options.include_derivative_buffers = true;
    options
}

/// A shift table at a SHIFTED point on the two Jet classes whose shift the
/// production `F_R` builder can see, plus two mechanism-A classes.
///
/// `cn_covalent_radius` and `eeqbc_chi` are deliberately left at zero: the
/// geometry CPHF is blind to them
/// ([`super::super::force_adjoint::shift_invisible_to_the_geometry_cphf`],
/// measured by [`the_geometry_cphf_sees_every_shift`]
/// below), so a gate that moved them would be measuring that defect and not
/// this route. Their own `∂²E/∂Δp∂R` COLUMNS are still exercised — the
/// derivative with respect to a parameter is not zero because the parameter is
/// unshifted.
fn shifted_table(nat: usize) -> NnParameterShifts {
    let per_atom = crate::parameters::G_XTB_MAX_SHELLS;
    let mut shifts = NnParameterShifts::zeros(nat, per_atom);
    let inner = super::super::bound::INNER_SCALE;
    for (id, slots) in [
        ("qvszp_exponent_scale", vec![0usize, 1, per_atom]),
        ("acp_projector_exponent", vec![0, 1]),
        ("hubbard", vec![0]),
        ("h0_selfenergy", vec![1]),
    ] {
        let entry = class(id).expect("class");
        let raw = shifts.raw_mut(id).expect("slots");
        for (k, slot) in slots.into_iter().enumerate() {
            raw[slot] = (0.3 - 0.1 * k as f64) * entry.bound / inner;
        }
    }
    shifts
}

/// Everything the gates below share: a state converged with `shifts`, its `3N`
/// density responses and the frozen functional of that state.
struct Fixture {
    calculator: GxtbCalculator,
    molecule: Molecule,
    options: GeneratedScfOptions,
    state: GeneratedScfState,
    density: crate::matrix::Matrix,
    density_response: Vec<crate::matrix::Matrix>,
}

fn fixture(shifts: &NnParameterShifts) -> Fixture {
    let calculator = calculator();
    let molecule = water();
    let mut options = options();
    options.nn_shifts = Some(std::sync::Arc::new(shifts.clone()));
    let mut state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("state");
    let coordinates: Vec<usize> = (0..3 * molecule.len()).collect();
    let (density_response, report) =
        crate::response::geometry_density::density_geometry_derivatives_for_with_report(
            &calculator,
            &molecule,
            &options,
            &mut state,
            &coordinates,
            &ResponseSolverConfig::default(),
        )
        .expect("dP/dR");
    assert!(report.converged, "CPHF: {:?}", report.warnings);
    let density = state.electronic_state.density.clone().expect("density");
    Fixture {
        calculator,
        molecule,
        options,
        state,
        density,
        density_response,
    }
}

/// The two FIRST-order coefficients of the mixed density-Jet seed are the two
/// objects the crate already gates, so they pin the seed before the mixed
/// coefficient is believed.
///
///  * `(0, 1)` is `∂L/∂Δp|_{P,W}`, which IS the analytic NN parameter adjoints Jet adjoint's own column
///    ([`super::super::adjoint_jet`], gated in `tests/nn_jet_adjoint.rs`
///    against the full-SCF difference).
///  * `(1, 0)` over a density Jet carrying `P^{(R_c)}` is
///    `∂E/∂R_c|_P + Tr(F P^{(R_c)}) − Tr(W S^{(R_c)})`, and the first two
///    terms are the production gradient `g_c` exactly (`dE/dR = ∂E/∂R|_P +
///    Tr(F dP/dR)`). So the coefficient must be `g_c − Tr(W ∂S/∂R_c)`, with
///    every object on the right-hand side a production one — which checks the
///    DENSITY leg of the Jet and the pairing of `P^{(R_c)}` with its own
///    coordinate, without any finite difference at all.
#[test]
fn the_first_order_slots_of_the_mixed_seed_are_the_production_objects() {
    let shifts = shifted_table(3);
    let f = fixture(&shifts);
    let nat = f.molecule.len();

    // The MATERIALIZED route, whose objects (`W`, `∂S/∂R`) the check pairs
    // the gradient with; the result-only driver would stream it.
    let gradient: Vec<f64> = f
        .calculator
        .calculate_with_generated_state(&f.molecule, f.options.clone())
        .expect("gradient")
        .0
        .gradient
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect();
    let weighted = crate::hessian::hessian_energy_weighted_density(&f.state.electronic_state)
        .expect("W")
        .expect("W");
    let overlap_derivatives = f
        .state
        .electronic_state
        .overlap_derivatives
        .clone()
        .expect("dS/dR");
    let context = crate::response::strain_frozen::FrozenContext::gather(
        &f.calculator,
        &f.molecule,
        &f.options,
        &f.state,
        &f.density,
    )
    .expect("frozen context");
    let seed = context.seed();
    let jet = super::super::adjoint_jet::jet_energy_gradient_from_state(
        &f.calculator,
        &f.molecule,
        &f.options,
        &f.state,
        &shifts,
    )
    .expect("analytic NN parameter adjoints Jet adjoint");

    let mut worst_param = 0.0f64;
    let mut worst_geometry = 0.0f64;
    for (id, slot) in [
        ("qvszp_exponent_scale", 0usize),
        ("cn_covalent_radius", 0),
        ("eeqbc_chi", 1),
        ("acp_projector_exponent", 0),
    ] {
        let entry = class(id).expect("class");
        let raw = shifts.raw(id).expect("class")[slot];
        let param = Direction::Param {
            class: entry.id,
            index: slot,
        };
        for coordinate in [1usize, 4] {
            let mut pattern = vec![[0.0f64; 3]; nat];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            let dirs = JetDirections::new(vec![Direction::Cartesian(pattern), param.clone()], 2)
                .expect("dirs");
            let geometry = seed.seed_route_a::<2, 2, 6>(&dirs).expect("mixed seed");
            let jet_density = context
                .density_jet::<2, 2, 6>(&[(0, &f.density_response[coordinate])])
                .expect("density jet");
            let frozen = context
                .on_seed_with_density(&geometry, &jet_density)
                .expect("frozen functional");

            let param_slot = frozen.total.derivative(&[0, 1]).expect("(0,1)");
            let chain = super::super::bound::bounded_shift_derivative(raw, entry.bound);
            let expected_param = jet.raw(id).expect("column")[slot];
            let param_error =
                (param_slot * chain - expected_param).abs() / expected_param.abs().max(1.0e-300);
            worst_param = worst_param.max(param_error);

            let geometry_slot = frozen.total.derivative(&[1, 0]).expect("(1,0)");
            let pulay = weighted
                .trace_product(&overlap_derivatives[coordinate])
                .expect("Tr(W dS/dR)");
            let expected_geometry = gradient[coordinate] - pulay;
            let geometry_error =
                (geometry_slot - expected_geometry).abs() / expected_geometry.abs().max(1.0e-300);
            worst_geometry = worst_geometry.max(geometry_error);
            println!(
                "the analytic force-loss adjoint B/C seed {id}[{slot}] R{coordinate}: (0,1)·B' {:+.12e} vs analytic NN parameter adjoints {:+.12e} \
                 (rel {param_error:.3e}); (1,0) {geometry_slot:+.12e} vs g − Tr(W dS/dR) \
                 {expected_geometry:+.12e} (rel {geometry_error:.3e})",
                param_slot * chain,
                expected_param
            );
        }
    }
    println!(
        "the analytic force-loss adjoint B/C seed: worst relative (0,1) {worst_param:.3e}, worst relative (1,0) \
         {worst_geometry:.3e}"
    );
    assert!(
        worst_param <= 1.0e-12,
        "the parameter slot of the mixed seed disagrees with the analytic NN parameter adjoints Jet adjoint by \
         {worst_param:.3e} relative; the two read the SAME functional along the same direction, \
         so they must agree to round-off"
    );
    assert!(
        worst_geometry <= 1.0e-12,
        "the geometry slot of the mixed density Jet disagrees with g_c − Tr(W dS/dR_c) by \
         {worst_geometry:.3e} relative; either the density leg of the functional or the pairing \
         of P^(R_c) with its coordinate is wrong"
    );
}

/// WHICH of the four classes actually moves the METRIC, measured.
///
/// The mechanism tag says "basis-affecting", but the object the Pulay leg
/// needs is `S^{(Δp)}` of the q-vSZP METRIC basis specifically, and that is not
/// the same thing: `qvszp_exponent_scale` scales the H0-basis Gaussian
/// exponents and `acp_projector_exponent` the ACP projector exponents, neither
/// of which the metric is built from. Recording it as a measurement rather
/// than as a comment is what keeps the module documentation true, and what
/// would catch a future change that made one of them move the metric after all
/// — the assembly contracts the leg for every class either way, so such a
/// change is silent.
#[test]
fn which_classes_move_the_metric_is_measured_not_assumed() {
    let shifts = shifted_table(3);
    let f = fixture(&shifts);
    let context = crate::response::strain_frozen::FrozenContext::gather(
        &f.calculator,
        &f.molecule,
        &f.options,
        &f.state,
        &f.density,
    )
    .expect("frozen context");
    let seed = context.seed();
    let mut moves = Vec::new();
    for id in JET_FORCE_ADJOINT_CLASSES {
        let entry = class(id).expect("class");
        let mut largest = 0.0f64;
        let width = shifts.raw(entry.id).expect("column").len();
        for slot in 0..width {
            if !slot_is_seeded(seed, seed.shells(), entry, slot, f.molecule.len()) {
                continue;
            }
            let dirs = JetDirections::new(
                vec![Direction::Param {
                    class: entry.id,
                    index: slot,
                }],
                1,
            )
            .expect("dirs");
            let geometry = seed.seed_route_a::<1, 1, 2>(&dirs).expect("seed");
            let builder = seed
                .builder(&geometry, MatrixKind::RawOverlap)
                .expect("builder");
            let set = materialize(
                &builder,
                &MaterializeMask::<1>::exactly(vec![[1]]).expect("mask"),
            )
            .expect("materialize");
            largest = largest.max(set.derivative(&[1]).expect("S^(Δp)").max_abs());
        }
        println!(
            "the analytic force-loss adjoint B/C metric leg {id:>24}: |S^(Δp)|max = {largest:.6e}"
        );
        if largest != 0.0 {
            moves.push(entry.id);
        }
    }
    // The two EXPONENT classes are structural zeros — an exact `0.0`, not a
    // small number, because the metric basis does not read their table at all.
    for id in ["qvszp_exponent_scale", "acp_projector_exponent"] {
        assert!(
            !moves.contains(&id),
            "class '{id}' now moves the q-vSZP METRIC basis; the module documentation says it \
             cannot, and the Pulay leg's share of its ∂²E/∂Δp∂R has changed"
        );
    }
    println!(
        "the analytic force-loss adjoint B/C: the classes with a live Pulay leg are {moves:?}"
    );
}

/// `W^{(R)} = ½ d(PFP)/dR` against a central difference of the PRODUCTION
/// energy-weighted density at re-converged displaced geometries.
///
/// The Pulay leg `−Tr(W^{(R)} S^{(Δp)})` is the one term of the 2n+1 form that
/// the frozen functional cannot supply (it holds `W` fixed), so it is the one
/// term with no Jet behind it — and it is invisible to the assembled gate on
/// `acp_projector_exponent` and `qvszp_exponent_scale`, whose `S^{(Δp)}` is
/// exactly zero. This measures it directly.
#[test]
fn the_energy_weighted_density_response_matches_a_difference_of_the_converged_w() {
    let shifts = shifted_table(3);
    let mut f = fixture(&shifts);
    let legs = weighted_density_geometry_derivatives(
        &f.calculator,
        &f.molecule,
        &f.options.clone(),
        &mut f.state,
        &f.density_response,
        None,
    )
    .expect("W response");
    println!(
        "the analytic force-loss adjoint B/C: W = ½PFP certification residual {:.3e}",
        legs.weighted_residual
    );
    assert!(
        legs.weighted_residual <= 1.0e-9,
        "W ≠ ½PFP by {:.3e}",
        legs.weighted_residual
    );

    let coordinate = 1usize;
    let at = |h: f64| -> crate::matrix::Matrix {
        let displaced = |sign: f64| {
            let mut atoms = f.molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += sign * h;
            let probe = Molecule::new(atoms, f.molecule.total_charge()).expect("displaced");
            let state = f
                .calculator
                .generate_scf_state(&probe, f.options.clone())
                .expect("state");
            crate::hessian::hessian_energy_weighted_density(&state.electronic_state)
                .expect("W")
                .expect("W")
        };
        displaced(1.0)
            .sub(&displaced(-1.0))
            .expect("sub")
            .scaled(1.0 / (2.0 * h))
    };
    let scale = legs.weighted[coordinate].max_abs();
    let worst_of = |fd: &crate::matrix::Matrix| {
        let mut worst = 0.0f64;
        for i in 0..fd.nrows() {
            for j in 0..fd.ncols() {
                worst = worst.max((fd[(i, j)] - legs.weighted[coordinate][(i, j)]).abs());
            }
        }
        worst
    };
    let coarse = worst_of(&at(4.0e-4));
    let fine = worst_of(&at(2.0e-4));
    println!(
        "the analytic force-loss adjoint B/C: W^(R{coordinate}) vs the difference of the converged W — worst |Δ| \
         {coarse:.3e} at h = 4e-4, {fine:.3e} at h = 2e-4, scale {scale:.3e}"
    );
    assert!(
        fine <= 1.0e-6 * scale.max(1.0),
        "the energy-weighted density response disagrees with the difference of the converged W \
         by {fine:.3e} (scale {scale:.3e}); the Pulay leg −Tr(W^(R) S^(Δp)) rests on it and no \
         gate on a class with S^(Δp) = 0 would see the error"
    );
    assert!(
        fine < coarse,
        "the difference is not converging ({coarse:.3e} at h, {fine:.3e} at h/2), so the \
         comparison arbitrates nothing"
    );
}

/// WHICH parameter shifts the production `F_R` builder can see, MEASURED — and
/// the refusal list kept in step with the measurement.
///
/// `P^{(R)}` is solved from a CPHF right-hand side built out of `F_R`, so a
/// shift `F_R` does not read puts the density response at a different
/// parameter point than the density and contaminates every column of
/// `∂²E/∂Δp∂R` with every shape intact.
/// [`super::super::force_adjoint::SHIFTS_INVISIBLE_TO_THE_GEOMETRY_CPHF`] names
/// the classes where that happens; this test measures the residual class by
/// class against the frozen functional's own `∂F/∂R|_P` and asserts the list is
/// EXACTLY the set that fails. An earlier change made `fock_geometry` shift-aware, so
/// the expected set is now EMPTY — and this test is what keeps it that way: a
/// new sector reading an unshifted parameter view shows up here with its
/// class named, rather than as a wrong `∂²E/∂Δp∂R` of the right shape.
#[test]
fn the_geometry_cphf_sees_every_shift() {
    let nat = 3usize;
    let per_atom = crate::parameters::G_XTB_MAX_SHELLS;
    let inner = super::super::bound::INNER_SCALE;
    let mut failing: Vec<&'static str> = Vec::new();
    for id in [
        "hubbard",
        "h0_selfenergy",
        "qvszp_exponent_scale",
        "cn_covalent_radius",
        "eeqbc_chi",
        "acp_projector_exponent",
    ] {
        let entry = class(id).expect("class");
        let mut shifts = NnParameterShifts::zeros(nat, per_atom);
        {
            let raw = shifts.raw_mut(id).expect("slots");
            for (k, slot) in [0usize, 1, 2].into_iter().enumerate() {
                if slot < raw.len() {
                    raw[slot] = (0.3 - 0.1 * k as f64) * entry.bound / inner;
                }
            }
        }
        let f = fixture(&shifts);
        let fock_geometry = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
            &f.calculator,
            &f.molecule,
            &f.options,
            &f.state,
            &f.density,
        )
        .expect("F_R");
        let context = crate::response::strain_frozen::FrozenContext::gather(
            &f.calculator,
            &f.molecule,
            &f.options,
            &f.state,
            &f.density,
        )
        .expect("context");
        let residual =
            certify_fock_geometry(&context, &fock_geometry, &f.density_response, nat, None)
                .expect("certification");
        println!(
            "the analytic force-loss adjoint B/C F_R visibility [{id}]: relative residual {residual:.3e}"
        );
        if residual > 1.0e-10 {
            failing.push(entry.id);
        }
    }
    let expected: Vec<&'static str> =
        super::super::force_adjoint::SHIFTS_INVISIBLE_TO_THE_GEOMETRY_CPHF.to_vec();
    assert_eq!(
        failing, expected,
        "the classes whose shift the production F_R builder cannot see are {failing:?}, but \
         nn::force_adjoint refuses exactly {expected:?}. If the measured set SHRANK, \
         src/hessian/fock_geometry.rs became shift-aware and the refusal must be lifted; if it \
         GREW, a new sector reads an unshifted parameter view and the analytic force-loss adjoint is silently wrong there"
    );
    assert!(
        expected.is_empty(),
        "an earlier change made the geometry Fock derivative shift-aware; a non-empty list means the \
         defect came back"
    );
}

/// A parameter point the geometry CPHF cannot see is refused BY NAME, not
/// answered.
///
/// The list is EMPTY so the loop body does not run and what
/// this test asserts is the other half of the contract: a shifted point of a
/// class that WAS listed previously now goes through. The refusal branch
/// itself is therefore not exercised while the list is empty — that is stated
/// here rather than implied, and re-listing a class is what brings its
/// coverage back.
#[test]
fn a_parameter_point_the_geometry_cphf_cannot_see_is_refused() {
    let calculator = calculator();
    let molecule = water();
    let per_atom = crate::parameters::G_XTB_MAX_SHELLS;
    {
        // The other half: a class the list does NOT name is admissible at a
        // shifted point. Without this the test is vacuous now.
        let entry = class("cn_covalent_radius").expect("class");
        let mut shifts = NnParameterShifts::zeros(molecule.len(), per_atom);
        shifts.raw_mut("cn_covalent_radius").expect("slots")[0] =
            0.3 * entry.bound / super::super::bound::INNER_SCALE;
        super::super::force_adjoint::force_adjoint(
            &calculator,
            &molecule,
            &options(),
            &shifts,
            &["increment"],
        )
        .expect("a class the list does not name is admissible at a shifted point");
    }
    for id in super::super::force_adjoint::SHIFTS_INVISIBLE_TO_THE_GEOMETRY_CPHF {
        let entry = class(id).expect("class");
        let mut shifts = NnParameterShifts::zeros(molecule.len(), per_atom);
        shifts.raw_mut(id).expect("slots")[0] =
            0.3 * entry.bound / super::super::bound::INNER_SCALE;
        let error = super::super::force_adjoint::force_adjoint(
            &calculator,
            &molecule,
            &options(),
            &shifts,
            &["increment"],
        )
        .expect_err("must refuse");
        let message = error.to_string();
        assert!(
            matches!(error, GxtbError::InvalidInput(_)),
            "a property of the INPUT with a working alternative route is InvalidInput \
             (design §15(h2)), got {error:?}"
        );
        assert!(
            message.contains(id)
                && message.contains("fock_geometry.rs")
                && message.contains("nn::adjoint"),
            "the refusal must name the class, the file that cannot see it and the route that \
             still produces the number: {message}"
        );
    }
}
