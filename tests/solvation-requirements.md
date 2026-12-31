# Requirements and tests of the solvent derivatives

Each line states what the code has to do, where it applies, and the tests that
look at it. Expected values come from finite differences of a lower order, from
a second derivation of the same quantity, from a symmetry of the model, or from
a limit with a known value. Test names are functions; the file is given once per
block. In-crate tests are written `module::tests::name`.

## Surface term (SMD/CDS), `src/solvation/smd*.rs`

| Requirement | Tests |
| --- | --- |
| The energy of every solvent of the catalogue uses that solvent's descriptors and tensions | `smd::tests::the_entry_point_covers_every_solvent_class`, `the_tensions_reproduce_the_reference_formulas`; `smd_complete::tests::non_aqueous_models_load_the_shipped_nc3_block`; `cpcmx_restoring.rs`: `a_non_aqueous_solvent_gets_the_restoring_and_the_cds_term` |
| The gradient is the derivative of the energy, pair tensions included | `smd::tests::the_cds_gradient_matches_a_central_difference`, `the_pair_tension_leg_moves_the_gradient` |
| The cutoff of a pair tension closes smoothly; the one pair of zero width is a step whose edge is refused | `smd_complete::tests::the_cutoff_switch_closes_smoothly`; `smd::tests::the_zero_width_pair_is_a_flat_step_with_a_refused_edge` |
| An unknown solvent or a missing table is an error that names it | `cpcmx_restoring.rs`: `an_unknown_solvent_is_refused_by_name`; `smd::tests::a_missing_radius_table_is_named` |
| Surface areas and their derivatives | `sasa::tests` |

## Post-SCF CPCM-X, `E = E_c[P_c] + ΔG(q[P_c])`

| Requirement | Tests |
| --- | --- |
| Gradient and Hessian, closed and open shell, zero and finite temperature | `cpcmx_full.rs`; `cpcmx_post::tests::the_one_solve_hessian_*` (second derivation) |
| Dipole `−dE/dF`: closed shell, doublet, thermal, ROKS, spinor, iterated basis | `cpcmx_post_moments.rs`: `dipole_of_*`, `moments_on_the_iterated_basis` |
| Polar tensor `dμ/dR`: closed shell, doublet, thermal | `cpcmx_post_moments.rs`: `polar_tensor_*`; `cpcmx_post::tests::the_polar_tensor_matches_the_lines` (second derivation) |
| Static α, β, γ | `cpcmx_optical_response.rs` |
| Dynamic α, β, γ: static limit, static legs, permutation symmetry, line width | `cpcmx_dynamic_response.rs`; `cpcmx_post_electric::tests::the_driven_correction_*` (second derivation) |
| Raman tensor: closed shell, doublet, thermal | `cpcmx_raman.rs` |
| Mixed nuclear and field derivatives of third and fourth order | `cpcmx_post::tests::raman_matches_the_lines_*`, `mixed_lines_*`; `solvated_high_order.rs`; `cpcmx_anharmonic.rs` |
| Hessian of spinor, ROKS and MRSF references | `cpcmx_post_references.rs`: `spinor_hessian_matches_the_collinear_one`, `*_hessian_follows_the_gradient` |
| Energy, gradient, dipole and α in a magnetic field | `cpcmx_post_references.rs`: `*_in_a_magnetic_field`, `the_weak_field_limit_is_the_field_free_model` |
| Magnetizability `−d²E/dB²`, closed shell and doublet; shielding; dipole derivative of the VCD | `cpcmx_post_magnetic.rs` |
| Excited-state surface: total energy of the reference plus `ω`, singlet and open shell | `cpcmx_post_references.rs`: `*_surface_differentiates_the_total_energy` |
| Dynamic α of spinors | `cpcmx_post_references.rs`: `spinor_polarizability_matches_the_collinear_one` |
| A property of the conductor density says so, in the post-SCF mode only | `cpcmx_cli.rs`: `conductor_properties_are_named`; `python/tests/test_cpcmx_post_surfaces.py` |
| The strength slope: exact for quartics, its error estimate, its acceptance bound | `restoring_strength::tests` |

## Surface solve in the geometry variables, `src/solvation/cpcm/active_variables.rs`

| Requirement | Tests |
| --- | --- |
| Every Taylor coefficient equals the one of the solve in all variables, for one to four geometry variables and orders one to four | `active_variables::tests::the_reduced_solve_reproduces_the_full_jet` |
| It applies from zero to four geometry variables and only with another variable left | `a_geometry_in_every_variable_or_in_too_many_takes_the_direct_solve` |
| A fixed geometry gives constant areas and a charge linear in the atomic charges | `a_fixed_geometry_carries_constants_and_a_linear_charge` |
| NaN or infinity in a value or a derivative, and a wrong charge count, are refused | `a_non_finite_seed_or_a_wrong_charge_count_is_refused` |

## Symmetry and degenerate systems, `solvation_edge_cases.rs`

| Requirement | Tests |
| --- | --- |
| A singlet in two spin channels equals the closed shell | `two_spin_channels_reproduce_the_closed_shell` |
| Translation: dipole of an ion, polar-tensor sum, zero net force | `an_ion_keeps_the_translation_rules`, `a_triplet_restoring_hessian_has_no_net_force` |
| Degenerate shells: a free atom, a linear molecule | `a_neutral_atom_has_no_moments`, `a_linear_molecule_follows_its_displaced_dipole` |
| Distant fragments are independent | `distant_fragments_add_their_moments` |

## Input and routing conditions

| Condition | Effect of the condition alone | Tests |
| --- | --- | --- |
| periodic cell | refused | `a_cell_is_refused`; `cpcmx_solvation.rs`: `a_periodic_cell_is_refused` |
| solvent name, mode, dielectric constant, temperature | refused outside its range | `the_solvent_selector_checks_every_argument` |
| pattern length, NaN, infinity, slot index, slot kind, no request | refused | `mixed_derivatives_check_their_directions` |
| SCF not converged | refused with and without gradient | `an_unconverged_reference_is_refused` |
| frequency; line width | each selects the driven response | `cpcmx_post_electric::tests::either_a_frequency_or_a_width_drives_the_response` |
| electric order above four; magnetic field | each refused | `cpcmx_post_electric::tests::the_static_reference_checks_order_and_field_separately` |
| iterated basis; magnetic field | each excludes β and γ | `the_first_hyperpolarizability_names_its_exclusions` |
| open shell; temperature; iterated basis | the first two keep the analytic Raman tensor, the third does not | `raman_applies_condition_by_condition` |
| iterated basis and temperature | only both together leave an energy without a dipole | `a_moment_comes_only_with_its_density_response` |
| NaN, infinity, a jump, a changed size, an error in one sample of the slope | each refused | `restoring_strength::tests::unsettled_and_invalid_observables_are_refused` |

## Branches without a test

- `cpcmx_post_electric::restoring_field_density_jet`, order above four: the
  callers check the order first.
- `dipole_from_charge_response`, a number of field axes other than three: every
  caller passes the three axes of a molecule.
- `cpcmx_post`, state without density, overlap or charges: a converged state
  always carries them. The checks turn a wiring error into a message.
