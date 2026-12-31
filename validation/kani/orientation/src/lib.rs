// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

//! Kani proofs of the orientation decision rules. The rules are the crate's
//! own file, included by path, so the proofs are about the code that runs.

#[path = "../../../../src/response/orientation_rules.rs"]
#[allow(dead_code)]
pub mod rules;

#[cfg(kani)]
mod proofs {
    use super::rules::*;

    /// A NaN or infinite energy, or a non-finite or negative resolution,
    /// never orders two states.
    #[kani::proof]
    fn non_finite_inputs_never_decide() {
        let energies: [f64; 2] = kani::any();
        let resolution: f64 = kani::any();
        kani::assume(
            !energies[0].is_finite()
                || !energies[1].is_finite()
                || !resolution.is_finite()
                || !(resolution >= 0.0),
        );
        assert_eq!(order_by_energy(energies, resolution), EnergyOrder::Unresolved);
    }

    /// A decided order is true: both energies finite, and the one called
    /// lower is lower by more than the resolution.
    #[kani::proof]
    fn a_decided_order_is_true() {
        let energies: [f64; 2] = kani::any();
        let resolution: f64 = kani::any();
        match order_by_energy(energies, resolution) {
            EnergyOrder::FirstLower => {
                assert!(energies[0].is_finite() && energies[1].is_finite() && resolution >= 0.0);
                assert!(energies[1] - energies[0] > resolution && energies[0] < energies[1]);
            }
            EnergyOrder::SecondLower => {
                assert!(energies[0].is_finite() && energies[1].is_finite() && resolution >= 0.0);
                assert!(energies[0] - energies[1] > resolution && energies[1] < energies[0]);
            }
            EnergyOrder::Unresolved => {}
        }
    }

    /// The kept index is 0 or 1 on every path (it indexes two states and
    /// `1 - index` the other one); a seed that stayed on its orientation
    /// wins over one that left it; an unresolved probe keeps state 0 and
    /// says so.
    #[kani::proof]
    fn the_choice_is_one_of_the_two_states() {
        let landed: [bool; 2] = kani::any();
        let energies: [f64; 2] = kani::any();
        let probe: [f64; 2] = kani::any();
        let resolution: f64 = kani::any();
        let chosen = match choose_at_geometry(landed, energies, resolution) {
            Some(index) => {
                if landed[0] != landed[1] {
                    assert!(landed[index]);
                }
                index
            }
            None => {
                assert!(landed[0] == landed[1]);
                let (index, degenerate) = choose_on_probe(probe, resolution);
                assert_eq!(degenerate, order_by_energy(probe, resolution) == EnergyOrder::Unresolved);
                if degenerate {
                    assert_eq!(index, 0);
                }
                index
            }
        };
        assert!(chosen < 2);
        let _other = 1 - chosen;
    }

    /// NaN never counts as oriented, nor does a degenerate choice.
    #[kani::proof]
    fn nan_or_degenerate_is_never_oriented() {
        let degenerate: bool = kani::any();
        let asymmetry: f64 = kani::any();
        let bound: f64 = kani::any();
        if is_oriented(degenerate, asymmetry, bound) {
            assert!(!degenerate && !asymmetry.is_nan() && !bound.is_nan() && asymmetry < bound);
        }
    }

    /// Whenever the orientation step ran and did not settle the orientation
    /// (degenerate, or the kept state's asymmetry not below the bound, NaN
    /// included), the result carries the warning and is not converged,
    /// whatever the soft-rotation check found.
    #[kani::proof]
    fn an_undetermined_orientation_is_always_flagged() {
        let degenerate: bool = kani::any();
        let asymmetry: f64 = kani::any();
        let bound: f64 = kani::any();
        let suspect: bool = kani::any();
        let soft_warning: bool = kani::any();
        let converged: bool = kani::any();
        kani::assume(degenerate || !(asymmetry < bound));
        let flags = reference_flags(Some((degenerate, asymmetry)), bound, suspect, soft_warning);
        assert!(flags.undetermined_orientation);
        assert!(!converged_after(converged, flags));
    }

    /// A suspect from the Newton check keeps its warning, oriented or not.
    #[kani::proof]
    fn a_suspect_reference_is_always_flagged() {
        let orientation: Option<(bool, f64)> = if kani::any() { Some((kani::any(), kani::any())) } else { None };
        let bound: f64 = kani::any();
        let converged: bool = kani::any();
        let flags = reference_flags(orientation, bound, true, true);
        assert!(flags.soft_rotation);
        assert!(!converged_after(converged, flags));
    }

    /// The convergence flag is never set back: false stays false, and true
    /// only survives with no warning.
    #[kani::proof]
    fn the_unconverged_flag_is_never_lost() {
        let flags = ReferenceFlags { undetermined_orientation: kani::any(), soft_rotation: kani::any() };
        let converged: bool = kani::any();
        let after = converged_after(converged, flags);
        assert!(!after || converged);
        assert!(!after || !flags.any());
    }

    /// The refinement loop of the soft-rotation check stops at its bound:
    /// from 0 it takes exactly `max` further steps, each one more than the
    /// last, and never overflows (also at `usize::MAX`).
    #[kani::proof]
    #[kani::unwind(18)]
    fn the_refinement_loop_stops_at_its_bound() {
        let max: usize = kani::any();
        kani::assume(max <= 16);
        let mut refinement = 0usize;
        let mut steps = 0usize;
        while let Some(next) = next_refinement(refinement, max) {
            assert_eq!(next, refinement + 1);
            refinement = next;
            steps += 1;
            assert!(steps <= max);
        }
        assert_eq!(refinement, max);
        assert_eq!(next_refinement(usize::MAX, usize::MAX), None);
        let any: usize = kani::any();
        let bound: usize = kani::any();
        if let Some(next) = next_refinement(any, bound) {
            assert!(next <= bound && next == any + 1);
        }
    }

    /// A soft mode counts as resolved only with a finite curvature at or
    /// above a finite floor (NaN or infinity never).
    #[kani::proof]
    fn a_resolved_soft_mode_has_a_finite_curvature_above_the_floor() {
        let schur: f64 = kani::any();
        let floor: f64 = kani::any();
        if soft_mode_is_resolved(schur, floor) {
            assert!(schur.is_finite() && floor.is_finite() && schur >= floor);
        }
    }

    /// The soft-turn warnings: a turn solved around on a reference of
    /// unknown orientation is always flagged; a large dropped contribution
    /// is always flagged; a turn solved for on a symmetric reference never
    /// is; and no warning appears without one of those causes.
    #[kani::proof]
    fn the_soft_turn_is_flagged_exactly_when_it_must_be() {
        let unresolved: bool = kani::any();
        let oriented: bool = kani::any();
        let large: bool = kani::any();
        let flags = soft_mode_flags(unresolved, oriented, large);
        if unresolved && !oriented {
            assert!(flags.unresolved_orientation);
        }
        if unresolved && large {
            assert!(flags.contribution);
        }
        if !unresolved && oriented {
            assert!(!flags.contribution && !flags.unresolved_orientation);
        }
        if flags.contribution {
            assert!(large && (unresolved || !oriented));
        }
        if flags.unresolved_orientation {
            assert!(unresolved && !oriented);
        }
    }

    /// A state breaks a symmetry only when both numbers are finite, the
    /// displacement is not negative, and the asymmetry exceeds what the
    /// floor and the slope explain (written out here, not through the
    /// rule's own helper, so a change to the helper is caught).
    #[kani::proof]
    fn symmetry_is_broken_only_beyond_what_the_geometry_explains() {
        let asymmetry: f64 = kani::any();
        let displacement: f64 = kani::any();
        if breaks_symmetry(asymmetry, displacement) {
            assert!(asymmetry.is_finite() && displacement.is_finite() && displacement >= 0.0);
            assert!(asymmetry > ASYMMETRY_FLOOR + ASYMMETRY_SLOPE * displacement);
        }
    }

    /// A state no more asymmetric than the floor never breaks a symmetry,
    /// whatever the geometry.
    #[kani::proof]
    fn a_state_at_the_floor_never_breaks() {
        let asymmetry: f64 = kani::any();
        let displacement: f64 = kani::any();
        kani::assume(asymmetry <= ASYMMETRY_FLOOR);
        assert!(!breaks_symmetry(asymmetry, displacement));
    }

    /// The decision is monotone: more asymmetry, or a geometry nearer the
    /// symmetry, never turns a broken state into an unbroken one.
    #[kani::proof]
    fn the_decision_is_monotone() {
        let asymmetry: f64 = kani::any();
        let displacement: f64 = kani::any();
        let more: f64 = kani::any();
        let nearer: f64 = kani::any();
        kani::assume(breaks_symmetry(asymmetry, displacement));
        kani::assume(more.is_finite() && more >= asymmetry);
        kani::assume(nearer >= 0.0 && nearer <= displacement);
        assert!(breaks_symmetry(more, displacement));
        assert!(breaks_symmetry(asymmetry, nearer));
    }
}
