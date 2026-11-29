// This file is part of gxtb-rs.
//! Zero-moved-bits gate for the shared conductor core (design §12 (CPCM-X performance)).
//!
//! `cpcmx::build_state` used to call [`conductor_response`] and
//! [`build_state`] one after the other with the SAME four arguments. Both
//! built the cavity, both assembled the dense `n×n` operator `A`, both
//! factorized it, and both solved `A X = B` for all `nat` right-hand sides.
//! The second copy of that work was pure duplication: the two entry points
//! differ only in what they FORM from `X`.
//!
//! [`conductor_response_and_state`] does the core once. This file is the
//! arbiter that the fusion moved ZERO BITS: every element of every output is
//! compared with `f64::to_bits`, not with a tolerance. A tolerance would hide
//! exactly the reassociation that is forbidden here — `f64` addition is not
//! associative, so a "small" difference is the signature of a changed
//! summation order, not of acceptable noise.
//!
//! The comparison covers the payloads a consumer can actually read: the
//! effective operator `G`, the charge-to-sigma map, the potential map, the
//! segment areas and centres, and the two scalars. Comparing only `G` would
//! miss a reordered cavity.

use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::solvation::cpcm;
use gxtb_rs::solvation::cpcmx::CpcmxMode;

const PARAMETERS: &str = "data/parameters";

/// Bit-level equality with a locating message. `to_bits` and not `==` so that
/// a `-0.0` that became `+0.0` is caught: they compare EQUAL under `==` and
/// are different values for every consumer that divides by them.
fn same_bits(what: &str, index: String, fused: f64, separate: f64) {
    assert_eq!(
        fused.to_bits(),
        separate.to_bits(),
        "{what}{index}: fused {fused:e} ({:#018x}) vs separate {separate:e} ({:#018x})",
        fused.to_bits(),
        separate.to_bits()
    );
}

/// Run both routes over one geometry and assert every output is bit-identical.
fn assert_fusion_moves_no_bits(label: &str, numbers: &[u8], positions: &[[f64; 3]], grid: usize) {
    let request =
        SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", CpcmxMode::SelfConsistent)
            .expect("CPCM-X request");

    // The route as it was: two independent builds from the same arguments.
    let separate_response =
        cpcm::conductor_response(&request.model, positions, numbers, grid).expect("response");
    let separate_state =
        cpcm::build_state(&request.model, positions, numbers, grid).expect("state");

    // The route as it is: one cavity, one operator, one factorization.
    let (fused_response, fused_state) =
        cpcm::conductor_response_and_state(&request.model, positions, numbers, grid)
            .expect("fused");

    // Lengths FIRST. Every comparison below is a `zip`, and a `zip` over a
    // shorter iterator stops early and reports success: without these the
    // whole gate could pass vacuously on an empty cavity.
    let n = fused_response.owners.len();
    let nat = positions.len();
    assert!(
        n > 0,
        "{label}: the cavity is empty, so this gate is vacuous"
    );
    assert_eq!(
        fused_state.cavity_points, separate_state.cavity_points,
        "{label}: cavity point count moved"
    );
    assert_eq!(
        n,
        separate_response.owners.len(),
        "{label}: segment count moved"
    );
    assert_eq!(
        fused_response.owners, separate_response.owners,
        "{label}: segment ownership moved"
    );
    assert_eq!(fused_state.operator.len(), nat, "{label}: operator rows");
    assert_eq!(
        fused_response.sigma_from_charge.len(),
        n,
        "{label}: sigma rows"
    );
    same_bits(
        label,
        " dielectric".to_string(),
        fused_state.dielectric,
        separate_state.dielectric,
    );

    for (i, (fused_row, separate_row)) in fused_state
        .operator
        .iter()
        .zip(&separate_state.operator)
        .enumerate()
    {
        assert_eq!(fused_row.len(), nat, "{label}: operator[{i}] width");
        for (j, (fused, separate)) in fused_row.iter().zip(separate_row).enumerate() {
            same_bits(label, format!(" operator[{i}][{j}]"), *fused, *separate);
        }
    }

    for (k, (fused, separate)) in fused_response
        .areas
        .iter()
        .zip(&separate_response.areas)
        .enumerate()
    {
        same_bits(label, format!(" areas[{k}]"), *fused, *separate);
    }

    for (k, (fused_point, separate_point)) in fused_response
        .positions
        .iter()
        .zip(&separate_response.positions)
        .enumerate()
    {
        for (axis, (fused, separate)) in fused_point.iter().zip(separate_point).enumerate() {
            same_bits(label, format!(" positions[{k}][{axis}]"), *fused, *separate);
        }
    }

    for (k, (fused_row, separate_row)) in fused_response
        .sigma_from_charge
        .iter()
        .zip(&separate_response.sigma_from_charge)
        .enumerate()
    {
        assert_eq!(
            fused_row.len(),
            nat,
            "{label}: sigma_from_charge[{k}] width"
        );
        for (atom, (fused, separate)) in fused_row.iter().zip(separate_row).enumerate() {
            same_bits(
                label,
                format!(" sigma_from_charge[{k}][{atom}]"),
                *fused,
                *separate,
            );
        }
    }

    for (k, (fused_row, separate_row)) in fused_response
        .potential_from_charge
        .iter()
        .zip(&separate_response.potential_from_charge)
        .enumerate()
    {
        assert_eq!(
            fused_row.len(),
            nat,
            "{label}: potential_from_charge[{k}] width"
        );
        for (atom, (fused, separate)) in fused_row.iter().zip(separate_row).enumerate() {
            same_bits(
                label,
                format!(" potential_from_charge[{k}][{atom}]"),
                *fused,
                *separate,
            );
        }
    }
}

#[test]
fn the_fused_core_moves_no_bits_for_water() {
    assert_fusion_moves_no_bits(
        "water",
        &[8, 1, 1],
        &[
            [0.03, 0.07, -0.143],
            [0.08, 1.489, 1.136],
            [-0.04, -1.43, 1.10],
        ],
        110,
    );
}

/// A second grid size, because `grid_size` sets `n` and therefore the whole
/// shape of the factorization. 230 is the production default.
#[test]
fn the_fused_core_moves_no_bits_at_the_production_grid() {
    assert_fusion_moves_no_bits(
        "water/230",
        &[8, 1, 1],
        &[
            [0.03, 0.07, -0.143],
            [0.08, 1.489, 1.136],
            [-0.04, -1.43, 1.10],
        ],
        230,
    );
}

/// Several atoms of DIFFERENT elements, so the cavity radii differ and the
/// per-atom blocks of `B` are not interchangeable. A fusion bug that
/// transposed or reused a block survives a homonuclear test.
#[test]
fn the_fused_core_moves_no_bits_for_a_mixed_element_solute() {
    assert_fusion_moves_no_bits(
        "formaldehyde+HF",
        &[6, 8, 1, 1, 9, 1],
        &[
            [0.000, 0.000, 0.000],
            [0.000, 0.000, 2.300],
            [1.760, 0.000, -1.030],
            [-1.760, 0.000, -1.030],
            [0.500, 5.400, 0.800],
            [0.500, 3.700, 0.800],
        ],
        110,
    );
}
