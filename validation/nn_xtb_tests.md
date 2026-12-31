# NN-xTB: which test checks which rule

One row per rule, with the tests that fail when it is broken.
`tests/nn_test_table.rs` checks that every test named here exists. Paths are
relative to the repository; `src/...` tests run with `cargo test --lib`.

## Reading a checkpoint

| Rule | Test |
|---|---|
| The bytes follow the described layout, v005 and v006 | `tests/nn_checkpoint_integrity.rs::bytes_written_from_the_format_description_load` |
| A file cut at any byte, or longer than its content, is refused | `tests/nn_checkpoint_integrity.rs::a_file_cut_or_continued_anywhere_is_refused` |
| A weight that is NaN or infinite is refused on reading and on writing, and a good file is not overwritten by a bad one | `tests/nn_checkpoint_integrity.rs::a_weight_that_is_not_a_number_is_refused_by_reader_and_writer` |
| A count larger than the file is refused before memory is reserved | `tests/nn_checkpoint_integrity.rs::a_count_larger_than_the_file_is_refused_before_memory_is_reserved` |
| Each dimension has its own lower and upper limit | `tests/nn_checkpoint_integrity.rs::each_dimension_is_checked_by_itself` |
| The element list is ascending, unique and inside the table; a trained element has weights | `tests/nn_checkpoint_integrity.rs::an_element_list_that_does_not_fit_the_weights_is_refused` |
| Metadata is UTF-8 | `tests/nn_checkpoint_integrity.rs::metadata_that_is_not_text_is_refused` |
| Files of earlier versions keep their bytes and their meaning | `tests/nn_checkpoint_streaming.rs::streaming_preserves_legacy_checkpoint_bytes_and_the_next_adam_update`, `src/nn/checkpoint.rs::v003_reproduces_its_record_up_to_the_edge_envelope`, `src/nn/checkpoint.rs::a_v004_file_loads_as_a_model_without_global_heads` |
| A small model stays small with every element in it | `src/nn/checkpoint.rs::a_small_model_stays_small_over_every_element` |

## The density head (charge and spin)

| Rule | Test |
|---|---|
| `v = ∂E/∂q`, `w = ∂E/∂m`, kernel `= ∂²E/∂(q,m)²` | `tests/nn_density_head.rs::potentials_and_kernel_are_the_derivatives_of_the_energy` |
| All orders in the populations agree with those two | `src/nn/density.rs::the_jet_form_has_the_energy_and_its_derivatives` |
| Reversing every spin changes nothing; a closed shell has no spin potential; the bound holds; lengths are checked | `tests/nn_density_head.rs::spin_reversal_bound_and_lengths` |
| The correction of distant fragments is the sum of theirs | `tests/nn_density_head.rs::the_correction_of_distant_fragments_is_their_sum` |
| The gradient is the derivative of the energy: closed shell, anion, radical cation; streamed and stored route | `tests/nn_density_head.rs::the_gradient_of_a_neutral_molecule_is_the_derivative_of_its_energy`, `tests/nn_density_head.rs::the_gradient_of_an_anion_is_the_derivative_of_its_energy`, `tests/nn_density_head.rs::the_gradient_of_a_cation_radical_is_the_derivative_of_its_energy` |
| Force and stress of a cell are the derivatives of its energy | `tests/nn_density_head.rs::force_and_stress_of_a_cell_are_derivatives_of_its_energy` |
| The ROKS gradient is the derivative of the ROKS energy | `tests/nn_density_head.rs::the_roks_gradient_is_the_derivative_of_its_energy` |
| The gradient in an implicit solvent is the derivative of the energy | `tests/nn_density_head.rs::the_gradient_in_a_solvent_is_the_derivative_of_its_energy` |
| Singlet and triplet excitations contain the kernel | `tests/nn_density_head.rs::excitations_use_the_same_kernel_as_the_ground_state_response` |
| An SCF that does not converge is an error | `tests/nn_density_head.rs::an_unconverged_scf_is_an_error` |
| `--nn` runs the head and prints its term | `tests/cli_commands.rs::a_model_that_reads_charges_reports_its_term` |
| Python: the Hessian of such a model is symmetric and contains it | `python/tests/test_nn_density_head.py::test_the_hessian_is_symmetric_and_the_model_acts_on_it` |
| Python and ASE: forces are the slope of the energy, molecule and ion | `python/tests/test_nn_density_head.py::test_forces_are_the_slope_of_the_energy` |
| A stored file keeps its meaning | `tests/nn_density_head.rs::the_stored_model_keeps_its_meaning` |
| A route without the head's response refuses it by name | `tests/nn_density_head.rs::routes_without_the_response_of_the_head_refuse_it` |
| The linear response contains the kernel, closed and open shell | `tests/nn_density_head.rs::the_polarizability_is_the_derivative_of_the_dipole` |
| The Hessian is the derivative of the deployed gradient | `tests/nn_density_head.rs::the_hessian_is_the_derivative_of_the_deployed_gradient` |
| Each hyperpolarizability is the field derivative of the order below | `tests/nn_density_head.rs::the_hyperpolarizabilities_are_the_derivatives_of_the_order_below` |
| An untrained head changes nothing | `tests/nn_density_head.rs::an_untrained_head_leaves_the_energy_alone` |
| An element outside the training set has no correction and is no neighbour | `tests/nn_density_head.rs::an_unknown_element_takes_no_part` |
| Every format keeps the head; a model without one keeps its format | `tests/nn_density_head.rs::checkpoints_keep_the_head_and_the_old_formats` |
| Every charge potential of the Fock matrix has its kernel | `src/hessian/cpscf.rs::analytic_kernel_covers_every_charge_channel` |

## Training on stored responses

| Rule | Test |
|---|---|
| The stored slope is the derivative of the converged energy | `src/nn/response_fit.rs::the_stored_slope_is_the_derivative_of_the_converged_energy` |
| The density head's stored energy is right to first order, exact at its anchor | `src/nn/response_fit.rs::the_stored_energy_of_a_density_head_is_exact_to_first_order` |
| The weight gradient is the derivative of the loss, with and without a density head | `src/nn/response_fit.rs::the_weight_gradient_is_the_derivative_of_the_loss` |
| Training lowers the loss; an excluded class stays zero | `src/nn/response_fit.rs::a_fit_reduces_the_loss_and_leaves_excluded_classes_at_zero` |
| A store resumes after an interruption; another setting, another format and damaged values are refused | `src/nn/response_fit.rs::the_response_store_resumes_and_refuses_another_contract` |

## Cells and spectra

| Rule | Test |
|---|---|
| The force in a cell is the derivative of the energy | `tests/nn_periodic_force.rs::the_periodic_force_of_the_analytic_classes_is_the_derivative_of_the_energy`, `tests/nn_periodic_force.rs::the_periodic_force_of_every_class_is_the_derivative_of_the_energy` |
| The stress is the strain derivative | `tests/nn_periodic_force.rs::the_periodic_stress_of_the_analytic_classes_is_the_strain_derivative`, `tests/nn_periodic_force.rs::the_periodic_stress_of_every_class_is_the_strain_derivative` |
| A k-point grid has the force of its supercell | `tests/nn_periodic_force.rs::a_k_point_grid_has_the_force_of_its_supercell` |
| A model that predicts nothing leaves the stress of g-xTB | `tests/nn_periodic_force.rs::a_silent_model_has_the_baseline_stress` |
| The polar tensor is the mixed derivative of the energy | `src/nn/spectra.rs::the_polar_tensor_is_the_mixed_derivative_of_the_nn_energy` |

## Derivatives with shifts that follow the structure

| Rule | Test |
|---|---|
| Forces of closed and open shells, both kinds of model, molecules and cells | `tests/nn_following.rs::the_force_of_every_molecule_is_the_derivative_of_its_energy`, `tests/nn_following.rs::the_force_of_every_cell_is_the_derivative_of_its_energy` |
| Stress of the same cells | `tests/nn_following.rs::the_stress_of_every_cell_is_the_strain_derivative_of_its_energy` |
| Hessians of the same structures | `tests/nn_following.rs::the_hessian_of_every_molecule_is_the_derivative_of_its_force`, `tests/nn_following.rs::the_hessian_of_every_cell_is_the_derivative_of_its_force` |
| Hessians in ALPB, CPCM-X (both modes), a field, and a field with ALPB | `tests/nn_environment.rs::the_hessian_in_alpb_is_the_derivative_of_the_gradient`, `tests/nn_environment.rs::the_hessian_in_a_field_is_the_derivative_of_the_gradient`, `tests/nn_environment.rs::the_hessian_in_self_consistent_cpcmx_is_the_derivative_of_the_gradient`, `tests/nn_environment.rs::the_hessian_with_post_scf_cpcmx_is_the_derivative_of_the_gradient` |
| IR and Raman tensors in ALPB, CPCM-X, a field, and a field with ALPB; refused with post-SCF CPCM-X | `tests/nn_environment.rs::infrared_and_raman_tensors_of_a_closed_shell_follow_the_environment`, `tests/nn_environment.rs::infrared_and_raman_tensors_of_a_radical_follow_the_environment` |
| A linear radical has one Hessian whichever way it points | `tests/nn_following.rs::a_linear_radical_has_one_hessian_in_every_orientation` |
| An almost linear radical: Hessian against differences of forces, in four orientations, with and without the density head | `tests/nn_following.rs::almost_linear_radicals_of_three_atoms_have_the_hessian_of_the_ground_orientation`, `tests/nn_following.rs::an_almost_linear_radical_of_four_atoms_has_the_hessian_of_the_ground_orientation` |
| The same in a solvent | `tests/nn_following.rs::an_almost_linear_radical_in_a_solvent_has_the_derivative_of_the_force` |
| Closer to the line (1e-3 to 1e-6 Å): the same in every orientation within a bar that follows the rounding of each bend, and below 1e-5 Å the report says that the response did not converge | `tests/nn_following.rs::a_radical_closer_to_the_line_keeps_one_hessian` |
| Each parameter class by itself | `tests/nn_following.rs::every_class_alone_has_its_force_and_hessian` |
| A model that predicts nothing changes nothing | `tests/nn_following.rs::a_silent_network_changes_nothing` |
| Another structure gets its own shifts | `tests/nn_following.rs::options_of_another_structure_predict_again` |
| Third and fourth derivatives of molecules | `tests/nn_higher_derivatives.rs::the_third_derivatives_of_every_molecule_are_those_of_its_forces`, `tests/nn_higher_derivatives.rs::the_fourth_derivatives_of_every_molecule_are_those_of_the_third` |
| Third and fourth derivatives in a cell | `tests/nn_higher_derivatives.rs::the_third_derivatives_of_a_cell_are_those_of_its_forces`, `tests/nn_higher_derivatives.rs::the_fourth_derivatives_of_a_cell_are_those_of_the_third` |
| Higher strain derivatives | `tests/nn_higher_derivatives.rs::the_higher_strain_derivatives_are_those_of_the_stress`, `tests/nn_higher_derivatives.rs::the_fourth_strain_derivative_is_that_of_the_third` |
| VPT2 fundamentals | `tests/nn_higher_derivatives.rs::the_vpt2_fundamentals_are_those_of_differenced_hessians` |
| IR and Raman tensors, their second derivatives, the hyper-Raman tensor | `tests/nn_property_derivatives.rs::the_first_derivatives_of_dipole_and_polarizability_follow_the_network`, `tests/nn_property_derivatives.rs::the_second_derivatives_of_dipole_and_polarizability_follow_the_network`, `tests/nn_property_derivatives.rs::the_first_derivative_of_the_hyperpolarizability_follows_the_network` |
| The density derivative dP/dR; withheld for constant shifts | `tests/nn_property_derivatives.rs::the_density_derivative_follows_the_network` |
| A structure with nothing but untrained elements has the energy, forces and Hessian of g-xTB | `tests/nn_unknown_elements.rs::a_structure_of_unknown_elements_has_the_results_of_plain_gxtb` |
| An untrained element is named in a warning that says what becomes of it and of its neighbours, on the command line, in Python and in ASE | `src/nn/driver.rs::the_coverage_warning_names_what_is_outside_the_training`, `tests/cli_commands.rs::an_untrained_element_is_said_on_the_command_line`, `python/tests/test_nn_surfaces.py::test_an_element_outside_the_training_is_said` |
| An element outside the training keeps the parameters of g-xTB and no trained atom reads it | `tests/nn_unknown_elements.rs::an_unknown_element_has_no_shift_and_no_part_in_those_of_the_others`, `tests/nn_unknown_elements.rs::no_result_depends_on_the_untrained_weights`, `tests/nn_unknown_elements.rs::the_forces_and_the_hessian_beside_an_unknown_element_are_derivatives` |
| The fast terms of the closed-shell Hessian equal the whole functional's | `src/nn/path_hessian.rs::the_local_terms_give_the_second_derivatives_of_the_seeds` |
| A structure moved after its options were made has its own shifts | `tests/nn_moved_structure.rs::a_moved_closed_shell_has_its_own_shifts`, `tests/nn_moved_structure.rs::a_moved_radical_has_its_own_shifts`, `tests/nn_moved_structure.rs::a_moved_cell_has_its_own_shifts` |
| A result that no test compares says that it is likely to be wrong, on the command line, in Python and in ASE, and a compared one does not | `src/nn/unverified.rs::every_function_that_takes_a_model_is_classified`, `src/nn/unverified.rs::each_kind_of_row_speaks_where_it_applies_only`, `tests/cli_commands.rs::an_unverified_result_with_a_model_says_so`, `python/tests/test_nn_surfaces.py::test_an_unverified_result_with_a_model_says_so` |
| The bundled model gives its stored energies, its forces are derivatives, and an untrained element keeps the parameters of g-xTB | `tests/nn_bundled_model.rs::the_energies_are_those_stored_for_the_shipped_file`, `tests/nn_bundled_model.rs::the_forces_are_derivatives_of_the_energy`, `tests/nn_bundled_model.rs::an_element_outside_the_training_keeps_the_parameters_of_gxtb` |
| `bundled` is the file in `data/nn` on every surface | `src/nn/checkpoint.rs::the_bundled_selector_loads_the_model_of_the_crate`, `tests/cli_commands.rs::nn_bundled_is_the_model_that_ships`, `python/tests/test_nn_surfaces.py::test_the_bundled_model_is_the_file_that_ships` |
| A derivative that holds the shifts fixed refuses a model | `tests/nn_property_derivatives.rs::a_derivative_that_holds_the_shifts_fixed_refuses_a_network` |
| Force constants of a supercell | `tests/nn_lattice.rs::the_force_constants_are_the_derivatives_of_the_supercell_forces` |
| Elastic constants and the internal strain | `tests/nn_lattice.rs::the_elastic_constants_are_the_strain_derivatives_of_the_stress`, `tests/nn_lattice.rs::the_internal_strain_is_the_displacement_derivative_of_the_stress` |
| Born charges of both sources | `tests/nn_lattice.rs::the_model_born_charges_are_the_derivatives_of_the_charge_dipole`, `tests/nn_lattice.rs::the_first_principles_born_charges_approach_the_dipole_derivatives` |
| Equation of state, Grüneisen parameters, piezoelectric constants | `tests/nn_lattice.rs::the_equation_of_state_predicts_again_at_every_volume`, `tests/nn_lattice.rs::the_gruneisen_parameters_use_the_shifts_of_each_volume`, `tests/nn_lattice.rs::the_piezoelectric_constants_use_the_shifts_of_each_strain` |

## Linear response

| Rule | Test |
|---|---|
| The polarizability at every frequency is that of the excitations | `tests/nn_linear_response.rs::the_polarizability_follows_the_spectrum_at_every_frequency`, `tests/lanczos_spectrum.rs::the_spectrum_is_that_of_the_complete_set_of_excitations` |
| Excitations and stability share one coupling matrix | `tests/nn_linear_response.rs::two_orbitals_tie_excitations_and_stability_together` |
| The magnetizability, and the polarizability in a magnetic field, are field derivatives of the energy | `tests/nn_linear_response.rs::the_magnetizability_is_the_curvature_of_the_energy_in_a_field`, `tests/nn_linear_response.rs::the_polarizability_in_a_magnetic_field_is_the_curvature_of_the_energy` |
| The damped response is causal and passive and keeps its first moment | `tests/lanczos_spectrum.rs::the_damped_response_obeys_the_dispersion_relations_and_the_first_moment` |
| Both static hyperpolarizabilities are derivatives of the dipole moment in a field | `tests/nn_response_values.rs::both_hyperpolarizabilities_are_derivatives_of_the_dipole_in_a_field` |
| Nuclear shieldings are the field derivatives of the energy of a nuclear moment | `tests/nn_response_values.rs::the_shieldings_are_the_field_derivatives_of_the_moment_energy` |
| The dielectric tensor of a molecule in a box is that of its polarizability | `tests/nn_response_values.rs::the_dielectric_tensor_of_a_boxed_molecule_is_that_of_its_polarizability` |
| A truncated Krylov space keeps the first moment and bounds the static value | `tests/lanczos_spectrum.rs::every_truncation_keeps_the_first_moment_and_bounds_the_static_value` |
| The time-odd exchange enters `A − B` | `tests/lanczos_spectrum.rs::the_time_odd_exchange_enters_as_in_the_solve_per_frequency` |
| The quantum metric of a boxed molecule is its dipole fluctuation; the conductivity integrates to the metric | `tests/quantum_metric.rs::a_molecule_in_a_box_has_the_metric_of_its_dipole_operator`, `tests/quantum_metric.rs::the_conductivity_integrates_to_the_metric` |

## Training data and the training command

| Rule | Test |
|---|---|
| Every molecule in a byte range of an HDF5 file is read, the small ones too | `tests/test_spice_corpus.py::test_every_molecule_is_found_when_the_trees_and_heaps_are_not_in_pairs` |
| A range where data sets with other fields meet gives each molecule its own data | `tests/test_spice_corpus.py::test_a_range_with_two_sets_of_names_gives_each_molecule_its_own` |
| Data outside the range are an error, never the data of another molecule | `tests/test_spice_corpus.py::test_a_molecule_whose_data_lie_outside_the_range_is_an_error_and_not_another_molecule` |
| The charge of a molecule is the sum of its formal charges | `tests/test_spice_corpus.py::test_net_charge_counts_the_formal_charges_and_no_bonds` |
| Energies refer to the lowest conformation of the same molecule | `tests/test_spice_corpus.py::test_energies_refer_to_the_lowest_conformation_and_steep_ones_are_left_out` |
| Joined data sets keep every reaction in one subset, each with its own structures | `tests/test_spice_corpus.py::test_merging_keeps_every_reaction_in_one_subset_with_its_own_structures` |
| Bonds that break and form are read from atom-mapped SMILES with rings, branches and fragments | `tests/test_reaction_corpus.py::test_bonds_of_a_mapped_smiles`, `tests/test_reaction_corpus.py::test_changed_bonds` |
| Barriers and reaction energies are the differences of the electronic energies in the logs, over every product | `tests/test_reaction_corpus.py::test_energies_are_the_differences_of_the_logs` |
| Atomization energies count each element once per atom, and doubtful molecules are left out | `tests/test_reaction_corpus.py::test_an_atomization_energy_counts_every_atom`, `tests/test_reaction_corpus.py::test_doubtful_molecules_are_left_out_one_reason_at_a_time` |
| No benchmark molecule is trained on, and no composition is in two splits | `tests/test_reaction_corpus.py::test_benchmark_molecules_and_compositions_stay_apart` |
| The choice favours what is rare at every size | `tests/test_reaction_corpus.py::test_rare_features_are_taken_first_at_every_size` |
| `eval` prints the deviation of references with known offsets | `tests/nn_train_cli.rs::frames_are_built_checked_and_scored_with_their_known_offsets`, `tests/nn_train_cli.rs::a_reaction_set_is_scored_by_its_deviation` |
| `eval --report` writes the error of every reaction, with the model and without it | `tests/nn_train_cli.rs::every_reaction_is_reported_with_the_model_and_without_it` |
| A structure without a converged energy takes its reactions out and no others | `src/nn/cli/tests.rs::a_failed_structure_takes_its_reactions_out` |
| A structure without a reference stops the build of a data set, and the unit is converted | `tests/nn_train_cli.rs::a_directory_of_structures_needs_an_energy_for_each` |
| The loss falls at every step of a small problem, and a run stopped after any step and continued gives the losses and weights of the uninterrupted run | `tests/nn_train_cli.rs::the_loss_falls_at_every_step_and_any_split_of_a_run_gives_the_same_steps`, `tests/nn_train_cli.rs::training_lowers_the_loss_and_a_run_in_two_parts_is_the_run_in_one` |
| A continued run refuses each changed setting that enters the numbers (rate, decay, clipping, weights, both batch sizes, penalty, denominator, classes, bounds, schedule, data) and accepts the others | `tests/nn_train_cli.rs::a_run_goes_on_only_with_the_settings_it_was_started_with` |
| Each option that names a change lets the run go on | `tests/nn_train_cli.rs::training_lowers_the_loss_and_a_run_in_two_parts_is_the_run_in_one` |
| Every step of Adam (`train`) is the update from the definition, for both denominators | `src/nn/train.rs::epsilon_adam_matches_independent_history_and_resumes_exactly`, `src/nn/train.rs::log_rms_adam_matches_independent_history_and_resumes_exactly` |
| Every step of the optimizer of `fit` is the update from the definition: clipping, decay, the unit of each head, the running average | `src/nn/response_fit.rs::every_step_of_the_fit_optimizer_is_the_defined_update` |
| Every epoch of `fit` has the rate of the warm-up and the cosine, and the loss and weights of the replayed epoch | `src/nn/response_fit.rs::every_epoch_of_a_fit_is_the_replayed_epoch` |
| Every epoch uses each row once, for every batch size | `src/nn/response_fit.rs::every_epoch_uses_every_row_once` |
| A later batch adds molecules that no earlier one has, and none of a held-out family | `tests/test_spice_corpus.py::test_a_later_batch_adds_other_molecules_and_leaves_the_held_out_sets_as_they_are` |
| The parts of the learning curve have the same composition, share no molecule, and only the first is held out | `tests/test_spice_corpus.py::test_every_stage_has_the_same_composition_and_only_the_first_is_held_out`, `tests/test_spice_corpus.py::test_the_check_of_the_stages_sees_each_fault` |
| `[fit] force_seed` alone decides the directions of the force rows, and defaults to the seed of the model | `tests/nn_train_cli.rs::a_run_from_other_weights_needs_new_electronic_structures_only_for_other_force_directions` |
| Contradicting or misspelt settings stop the run before a calculation | `tests/nn_train_cli.rs::options_that_contradict_each_other_are_refused_before_any_calculation` |
| Weights survive export and import unchanged, and a compact file predicts the same shifts | `tests/nn_train_cli.rs::weights_go_out_and_in_and_a_compact_file_predicts_the_same` |
| A template never overwrites a file without `--force` | `tests/nn_train_cli.rs::init_writes_a_template_and_does_not_overwrite_a_file` |
| Every command is in the help, and an unknown one is refused | `tests/nn_train_cli.rs::help_version_and_unknown_commands` |
| A damaged weights file (JSON) is refused by what is wrong with it and leaves no model behind | `tests/nn_train_cli.rs::a_damaged_weights_file_is_refused_by_what_is_wrong_with_it` |
| A fault in a data file is refused with its file and line | `tests/nn_train_cli.rs::faulty_data_files_are_refused_with_their_place` |
| `fit` reports the baseline error of every row, lowers it, and goes on from a file where it ended | `tests/nn_train_cli.rs::fit_reports_every_row_and_goes_on_from_a_file` |
| A `fit` stopped after any epoch, or killed in any round, goes on to the same bits | `src/nn/fit_state.rs::a_stopped_fit_goes_on_to_the_same_bits`, `tests/nn_train_cli.rs::a_killed_fit_continues_to_the_same_model` |
| Only the whole state file of the same data, options and initial weights is taken | `src/nn/fit_state.rs::only_the_whole_file_of_the_same_fit_is_read`, `src/nn/fit_state.rs::the_fingerprint_sees_every_part_of_the_data`, `tests/nn_train_cli.rs::a_killed_fit_continues_to_the_same_model` |
