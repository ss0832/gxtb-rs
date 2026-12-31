# Kani proofs of the degenerate-shell decision rules

`src/response/orientation_rules.rs` holds the decisions of the orientation
step for nearly linear π radicals (`src/response/pi_orientation.rs`), of
the symmetry-breaking test of `src/response/degenerate_shell.rs`, and of
the soft-rotation flag of the Hessian (`src/hessian/mod.rs`,
`src/hessian/relaxed_total.rs`, `src/response/soft_reference.rs`). This crate
includes that file by path and proves, for every input Kani can represent
(all `f64` bit patterns, NaN and infinities included):

| Harness | Property |
|---|---|
| `non_finite_inputs_never_decide` | a NaN or infinite energy, or a non-finite or negative resolution, never orders the two states |
| `a_decided_order_is_true` | a decided order has both energies finite and the lower one lower by more than the resolution |
| `the_choice_is_one_of_the_two_states` | the kept index is 0 or 1 on every path (no out-of-range index, `1 - index` does not wrap); a seed that stayed on its orientation wins over one that left it; an unresolved probe keeps state 0 and reports it as unresolved |
| `nan_or_degenerate_is_never_oriented` | a NaN asymmetry or bound, or an unresolved choice, never counts as oriented |
| `an_undetermined_orientation_is_always_flagged` | when the step ran and did not settle the orientation, the result always carries the warning and is not converged |
| `a_suspect_reference_is_always_flagged` | a suspect from the Newton check keeps its warning and the unconverged flag, oriented or not |
| `the_unconverged_flag_is_never_lost` | the convergence flag is never set back to true |
| `the_refinement_loop_stops_at_its_bound` | the refinement loop takes exactly `max` steps (checked for `max` up to 16) and the step function never overflows (any `usize`) |
| `a_resolved_soft_mode_has_a_finite_curvature_above_the_floor` | a soft mode counts as solved only with a finite curvature at or above a finite floor |
| `the_soft_turn_is_flagged_exactly_when_it_must_be` | a dropped soft contribution is flagged unless the turn was solved on an oriented reference, and a solved turn on an oriented reference is never flagged |
| `symmetry_is_broken_only_beyond_what_the_geometry_explains` | a state breaks a symmetry only with finite numbers, a non-negative displacement and an asymmetry above the floor plus the slope times the displacement (written out, so a change to the helper is caught) |
| `a_state_at_the_floor_never_breaks` | a state no more asymmetric than the floor never breaks a symmetry, whatever the geometry |
| `the_decision_is_monotone` | more asymmetry, or a geometry nearer the symmetry, never turns a broken state into an unbroken one |

Each proof was checked to fail when the rule it is about is broken on
purpose: `python3 mutate.py` makes seventeen such changes one at a time
and expects the named harness to fail (all seventeen did on 2026-12-30). `python3
record.py` runs every harness and records the hash of the proved source;
`tests/kani_sources.rs` fails when the source changes without a new run, and
checks that the orientation step and the Hessian call these functions.

Kani 0.69.0, default solver (CaDiCaL): a few minutes for all thirteen.

## Not covered by these proofs

- Which state is physically lower, the spin-density moments and
  populations, the search for symmetry operations, the rotation of the
  orbitals, the descent and the SCF: numerical code, tested in
  `tests/linear_hessian_orientation.rs` (the lower state is chosen, warm and
  cold starts agree over ten bends and seven orientations, the Hessian is the
  derivative of the gradient) and `tests/degenerate_shell.rs` (CH3O, C5H5,
  C6H6+ and CH4+ in four orientations, cold, warm from a nearby geometry and
  with the atoms reversed; five distortions; the derivatives; molecules that
  break no symmetry untouched; the step switched off keeps a chosen state).
- The values of the floor and the slope (1e-3 and 4 per bohr): measured on
  CH3, NH3+ and the four radicals, not proved.
- That the linearity decision is the same on every path: the response, the
  soft check and the vibrational analysis all call
  `response::axial_null::invariant_axes` (one function), but a geometric
  computation with a rank decision is not proved here; the orientation test
  covers the bends 0, 1e-8 and 1e-7 Å where the decision matters.
- The loop bound for `max` above 16 (the crate uses 8).
- Warnings reaching the CLI and Python: tested where those are tested.
