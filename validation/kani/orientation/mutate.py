#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Break src/response/orientation_rules.rs on purpose, one change at a time,
and check that the named Kani harness then FAILS. The file is restored after
each run (also on an error). Run from this directory: python3 mutate.py"""
import pathlib, subprocess, sys

RULES = pathlib.Path(__file__).resolve().parents[3] / "src/response/orientation_rules.rs"

MUTATIONS = [
    ("non_finite_inputs_never_decide", "drop the finiteness check",
     "    if !(energies[0].is_finite() && energies[1].is_finite() && resolution.is_finite() && resolution >= 0.0)\n",
     "    if !(resolution.is_finite() && resolution >= 0.0)\n"),
    ("a_decided_order_is_true", "reverse the comparison",
     "    if difference > resolution {\n        EnergyOrder::FirstLower",
     "    if difference < -resolution {\n        EnergyOrder::FirstLower"),
    ("the_choice_is_one_of_the_two_states", "an index past the second state",
     "        return Some(usize::from(landed[1]));",
     "        return Some(usize::from(landed[1]) + usize::from(landed[0]) * 2);"),
    ("the_choice_is_one_of_the_two_states", "prefer the seed that left its orientation",
     "        return Some(usize::from(landed[1]));",
     "        return Some(usize::from(landed[0]));"),
    ("nan_or_degenerate_is_never_oriented", "NaN counts as oriented",
     "    !degenerate && final_asymmetry < bound\n",
     "    !degenerate && !(final_asymmetry >= bound)\n"),
    ("an_undetermined_orientation_is_always_flagged", "flag only the degenerate case",
     "        undetermined_orientation: orientation.is_some() && !oriented,",
     "        undetermined_orientation: orientation.is_some_and(|(degenerate, _)| degenerate),"),
    ("a_suspect_reference_is_always_flagged", "an oriented reference drops a suspect",
     "        soft_rotation: soft_warning && (!oriented || soft_suspect),",
     "        soft_rotation: soft_warning && !oriented,"),
    ("the_unconverged_flag_is_never_lost", "recompute the flag from the warnings only",
     "    converged && !flags.any()\n",
     "    !flags.any()\n"),
    ("the_refinement_loop_stops_at_its_bound", "one step past the bound",
     "    if refinement < max { refinement.checked_add(1) } else { None }",
     "    if refinement <= max { refinement.checked_add(1) } else { None }"),
    ("a_resolved_soft_mode_has_a_finite_curvature_above_the_floor", "an infinite curvature counts",
     "    schur.is_finite() && floor.is_finite() && schur >= floor",
     "    floor.is_finite() && schur >= floor"),
    ("the_soft_turn_is_flagged_exactly_when_it_must_be", "a dropped contribution on a symmetric reference passes",
     "        contribution: large && (unresolved || !oriented),",
     "        contribution: large && !oriented,"),
    ("the_soft_turn_is_flagged_exactly_when_it_must_be", "a solved turn on a symmetric reference is flagged",
     "        unresolved_orientation: unresolved && !oriented,",
     "        unresolved_orientation: unresolved || !oriented,"),
    ("symmetry_is_broken_only_beyond_what_the_geometry_explains", "an infinite asymmetry breaks",
     "    asymmetry.is_finite()\n        && displacement.is_finite()",
     "    displacement.is_finite()"),
    ("symmetry_is_broken_only_beyond_what_the_geometry_explains", "a negative displacement explains less",
     "        && displacement >= 0.0\n",
     "\n"),
    ("symmetry_is_broken_only_beyond_what_the_geometry_explains", "the slope subtracted",
     "    ASYMMETRY_FLOOR + ASYMMETRY_SLOPE * displacement\n",
     "    ASYMMETRY_FLOOR - ASYMMETRY_SLOPE * displacement\n"),
    ("a_state_at_the_floor_never_breaks", "the floor itself breaks",
     "        && asymmetry > explained_asymmetry(displacement)",
     "        && asymmetry >= explained_asymmetry(displacement)"),
    ("the_decision_is_monotone", "a band in the middle does not break",
     "        && asymmetry > explained_asymmetry(displacement)",
     "        && asymmetry > explained_asymmetry(displacement)\n        && !(asymmetry > 0.5 && asymmetry < 0.6)"),
]

def run(harness):
    out = subprocess.run(["cargo", "kani", "--harness", harness, "--exact"],
                         capture_output=True, text=True)
    text = out.stdout + out.stderr
    return ("VERIFICATION:- FAILED" in text, "VERIFICATION:- SUCCESSFUL" in text, text)

original = RULES.read_text()
failures = 0
try:
    for harness, what, old, new in MUTATIONS:
        assert original.count(old) == 1, f"mutation anchor not unique: {what}"
        RULES.write_text(original.replace(old, new, 1))
        failed, succeeded, text = run(f"proofs::{harness}")
        status = "caught" if failed else ("NOT CAUGHT" if succeeded else "did not run")
        if not failed:
            failures += 1
            print(text[-2000:])
        print(f"{status}: {harness}: {what}", flush=True)
finally:
    RULES.write_text(original)
sys.exit(1 if failures else 0)
