// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! build_generated_cycle: assembles one outer-iteration electronic state.

use super::*;

pub(crate) fn build_generated_cycle(
    parameters: &ParameterStore,
    molecule: &Molecule,
    coordination: &[f64],
    coordination_derivatives: &[Vec<[f64; 3]>],
    qvszp_basis_coordination: &[f64],
    qvszp_basis_coordination_derivatives: &[Vec<[f64; 3]>],
    atom_charges_for_basis: &[f64],
    initial_density: Option<Matrix>,
    // Spin-resolved (alpha, beta) warm-start densities for the unrestricted path.
    // The total `initial_density` cannot warm-start an open-shell SCF because
    // splitting it by electron fraction discards the magnetization; passing the
    // real alpha/beta pair preserves the converged spin state.
    initial_spin_density: Option<(Matrix, Matrix)>,
    options: &GeneratedScfOptions,
    // Only reuse with identical geometry, basis charges and basis options.
    aes_moment_block_cache: Option<AesMomentBlockCache>,
) -> Result<GeneratedCycleData> {
    let _scope = profiler::profile_scope("generated_scf.cycle");
    let setup_t0 = std::time::Instant::now();
    let setup_timing = crate::diagnostics::flag("DIAG_DUMP_SCF_SETUP");
    let shell_basis = {
        let _scope = profiler::profile_scope("generated_scf.setup.basis");
        build_shell_basis(
            parameters,
            molecule,
            qvszp_basis_coordination,
            coordination,
            atom_charges_for_basis,
            options,
        )?
    };
    if setup_timing {
        eprintln!("TIMING basis = {} ms", setup_t0.elapsed().as_millis());
    }
    if shell_basis.is_empty() {
        return Err(GxtbError::InvalidInput(
            "q-vSZP basis construction produced no shells".to_string(),
        ));
    }
    let basis_qeff = collect_basis_qeff(molecule.len(), &shell_basis)?;

    // Periodic (Γ-point) branch: the image-folded S_Γ/S̃_Γ/H0_Γ come from one
    // band builder (periodic/THEORY.md §6); the molecular branch builds S/S̃
    // over the molecular shell pairs. With derivative buffers the builders
    // also produce the 3·nat TOTAL derivatives (direct + q-vSZP response) and,
    // periodic only, the full dH0_Γ (PBC Phase 7).
    // design §12 (response caching and streaming (iv)): the streamed gradient driver contracts every `3N`-long
    // family itself, after the assembly; this pass then builds the VALUE
    // matrices only — for a cell and for a molecule alike. `materialize_families` gates the builders that take the
    // flag explicitly; `band_options` is the copy handed to the ones that read
    // it from the options.
    let materialize_families = options.include_derivative_buffers && !options.derivative_streaming;
    // The state this cycle returns is then only complete TOGETHER with the
    // streamed driver's contraction pass; it is marked so (see
    // `ElectronicState::derivative_families_streamed`).
    let streamed_families = options.include_derivative_buffers && options.derivative_streaming;
    let band_options_storage;
    let band_options: &GeneratedScfOptions = if options.derivative_streaming {
        let mut streamed = options.clone();
        streamed.include_derivative_buffers = false;
        band_options_storage = streamed;
        &band_options_storage
    } else {
        options
    };
    let mut periodic_h0: Option<(Matrix, Vec<Matrix>)> = None;
    let (mut overlap, overlap_derivatives, scaled_overlap, scaled_overlap_derivatives) =
        if let Some(cell) = molecule.cell() {
            let _scope = profiler::profile_scope("generated_scf.setup.overlap");
            // design §12 (response caching and streaming (iv)): the streamed gradient driver contracts the band
            // derivative families itself, after the assembly; this pass then
            // builds the VALUE matrices only, and every `3N`-long family it
            // would have parked on the state stays empty.
            let band = build_periodic_band_matrices(
                molecule,
                cell,
                &shell_basis,
                coordination_derivatives,
                qvszp_basis_coordination_derivatives,
                band_options,
                crate::integrals::periodic_band::periodic_band_cutoff(&shell_basis),
            )?;
            periodic_h0 = Some((band.h0, band.h0_derivatives));
            (
                band.raw_overlap,
                band.raw_overlap_derivatives,
                band.scaled_overlap,
                band.scaled_overlap_derivatives,
            )
        } else {
            let _scope = profiler::profile_scope("generated_scf.setup.overlap");
            build_overlap_matrices(
                molecule,
                &shell_basis,
                qvszp_basis_coordination_derivatives,
                band_options,
            )?
        };
    for i in 0..overlap.nrows() {
        overlap[(i, i)] += options.overlap_diagonal_shift;
    }
    if setup_timing {
        eprintln!(
            "TIMING +overlap+derivs = {} ms",
            setup_t0.elapsed().as_millis()
        );
    }

    crate::diagnostics::rss_lap("cycle: S/S~/H0 (+3N derivative families) built");
    let ao_shell = build_ao_shell_map(&shell_basis);
    let shell_atoms = build_shell_atom_map(&shell_basis);
    let shells: Vec<EhtShell> = shell_basis.iter().map(|shell| shell.h0_shell).collect();
    let interatomic_distances = build_interatomic_distances(molecule);
    // design §12 (response caching and streaming (iv)), increment 3: the EHT distance derivatives are ONE unit
    // vector per atom pair (`O(nat²)`), not the former `3N` dense `nat×nat`
    // matrices (`nat²·3N`, ~24 GB at 1000 atoms). A periodic state never reads
    // them (its folded `dH0_Γ/dR` carries the distance chain image by image),
    // so a cell builds none.
    let pair_distance_derivatives = (options.include_derivative_buffers
        && molecule.cell().is_none())
    .then(|| {
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        crate::formula::PairDistanceDerivatives::from_positions(&positions)
    });
    // The H0 shell-level CN shift consumes the general g-xTB erf CN, so its
    // derivative chain uses those CN derivatives (the q-vSZP basis CN only
    // drives the basis-coefficient response).
    let shell_level_derivatives = if options.include_derivative_buffers {
        build_shell_level_derivatives(molecule.len(), &shell_basis, coordination_derivatives)
    } else {
        Vec::new()
    };

    let reference_shell_populations: Vec<_> = shell_basis
        .iter()
        .map(|shell| shell.reference_occupation)
        .collect();
    let mut periodic_h0_derivatives: Option<Vec<Matrix>> = None;
    let h0 = match periodic_h0 {
        Some((h0, derivatives)) => {
            if options.include_derivative_buffers {
                periodic_h0_derivatives = Some(derivatives);
            }
            h0
        }
        None => build_eht_hamiltonian(&scaled_overlap, &ao_shell, &shells, &interatomic_distances)?,
    };
    if setup_timing {
        eprintln!("TIMING +h0 = {} ms", setup_t0.elapsed().as_millis());
    }
    crate::diagnostics::rss_lap("cycle: H0 assembled");
    let h0_anisotropy = {
        let _scope = profiler::profile_scope("generated_scf.setup.h0_anisotropy");
        // Periodic cells fold the anisotropy blocks over lattice images
        // (PBC Phase 6; dispatch inside build_generated_h0_anisotropy).
        resolve_generated_h0_anisotropy(
            parameters,
            molecule,
            &shell_basis,
            qvszp_basis_coordination_derivatives,
            band_options,
            h0.nrows(),
        )?
    };
    let mut h_core = if let Some((matrix, _)) = &h0_anisotropy {
        let mut core = h0.clone();
        core.add_assign(matrix)?;
        core
    } else {
        h0.clone()
    };
    let electrons = generated_electron_count(&shell_basis, molecule, overlap.nrows());
    if crate::diagnostics::flag("DIAG_DUMP_SCF_SETUP") {
        eprintln!(
            "TIMING +h0aniso (full build done) = {} ms",
            setup_t0.elapsed().as_millis()
        );
        let nao = overlap.nrows();
        eprintln!(
            "SETUP nao={nao} electrons={electrons} nocc={}",
            electrons / 2
        );
        let ident = Matrix::identity(nao);
        match crate::generalized_symmetric_eigen(&overlap, &ident) {
            Ok(d) => {
                let v = &d.values;
                eprintln!(
                    "SETUP overlap_eig min={:.3e} max={:.3e} cond={:.2e}",
                    v[0],
                    v[nao - 1],
                    v[nao - 1] / v[0]
                );
            }
            Err(e) => eprintln!("SETUP overlap_eig FAILED: {e}"),
        }
        match crate::generalized_symmetric_eigen(&h_core, &overlap) {
            Ok(d) => {
                let eps = &d.values;
                eprintln!("SETUP eps[0]={:.4} eps[last]={:.4}", eps[0], eps[nao - 1]);
                let nocc = electrons / 2;
                if nocc > 0 && nocc < nao {
                    eprintln!(
                        "SETUP guess HOMO={:.4} LUMO={:.4} gap_eV={:.4}",
                        eps[nocc - 1],
                        eps[nocc],
                        (eps[nocc] - eps[nocc - 1]) * 27.2114
                    );
                }
            }
            Err(e) => eprintln!("SETUP h_core/S eigen FAILED: {e}"),
        }
        std::process::exit(0);
    }
    let initial_density = initial_density
        .filter(|density| density.nrows() == overlap.nrows() && density.ncols() == overlap.ncols());
    // NN-xTB shifts reach the SCC kernels from here: this view feeds the spin
    // coupling, gamma3, MFX and BOCORR builders, and propagates into
    // `required_shell_hardness` through their `view` arguments.
    let view = parameters.gxtb_with_shifts(options.nn_shift_view());
    let include_first_order_onsite =
        options.include_first_order_charge && options.include_first_order_onsite_charge;
    let include_first_order_offsite =
        options.include_first_order_charge && options.include_first_order_offsite_charge;
    let need_gamma3 =
        options.include_third_order_charge || options.include_third_order_onsite_charge;
    // reference analysis V128: the reference implementation computes ALL third-order shell pairs (incl. intra-atomic)
    // in its two-body module; rust's tau3 is zero on same-atom pairs, so the
    // intra-atomic third-order must come from the onsite-shell term. With it off,
    // rust's 3rd-order is ~4x too small (+0.000588 vs the reference two-body +0.002249).
    // DIAG_THIRD_ONSITE forces it on to verify the fix before flipping the default.
    let include_third_order_onsite = need_gamma3
        && (options.include_third_order_onsite_charge
            || crate::diagnostics::flag("DIAG_THIRD_ONSITE"));
    let first_order_switch = if include_first_order_onsite {
        Some(resolve_first_order_switch(
            &view,
            options.first_order_switch,
        )?)
    } else {
        None
    };
    // The shell spin coupling `W` is built for EVERY reference, not only for
    // `spin_multiplicity != 1`: a restricted SCF never reads it (its energy
    // and Fock carry no magnetization, so this is bit-neutral for the
    // ground state), but the TRIPLET response kernels do — the closed-shell
    // triplet TD kernel (`response::kernel::apply_triplet_kernel`) and the
    // local spin susceptibility (`spin::collinear`) run on a closed-shell
    // reference and need the W-spin leg beside the same-spin exchange.
    // Measured on H2O+ (collinear spin response gate): the W leg is 11 % of
    // `χ_spin`; building `W` only for open shells silently dropped it from
    // every closed-shell triplet response.
    let spin_coupling = Some(build_spin_coupling(&view, &shell_basis)?);
    let need_gamma2 = include_first_order_offsite || options.include_second_order_charge;
    // design §12 (the Ewald structure-factor route): the periodic opt-in replaces the dense `nshell × nshell`
    // kernel with the matrix-free operator. It is honoured ONLY for a periodic
    // system without derivative buffers — the `∂γ₂/∂R` tables the gradient and
    // Hessian consume are still a dense-matrix product, so asking for both is a
    // typed refusal naming the stage rather than a silent fall-back that would
    // report a speed-up that did not happen.
    let matrix_free_gamma2 = need_gamma2
        && options.periodic_matrix_free_ewald
        && {
            if molecule.cell().is_none() {
                false
            } else if materialize_families {
                return Err(GxtbError::NotImplemented {
                feature: "matrix-free periodic gamma2 together with the derivative buffers \
                          (the ∂γ₂/∂R tables are still built from the dense kernel)"
                    .to_string(),
                stage: "the Ewald structure-factor route (design §12 follow-up: streamed ∂γ₂/∂R through the operator)"
                    .to_string(),
            });
            } else {
                true
            }
        };
    let charge_gamma2_operator = if matrix_free_gamma2 {
        let _scope = profiler::profile_scope("generated_scf.setup.gamma2_operator");
        let cell = molecule.cell().expect("periodic cell checked above");
        let shell_atoms: Vec<usize> = shell_basis.iter().map(|shell| shell.atom_index).collect();
        let shell_active: Vec<bool> = shell_basis.iter().map(charge_shell_active).collect();
        let (hardness, _d_eta_dcn, gexp) = charge_second_order_hardness_inputs(
            &view,
            &shell_basis,
            coordination,
            options.include_second_order_hubbard_cn_scaling,
        )?;
        Some(std::sync::Arc::new(PeriodicGamma2Operator::new(
            cell,
            molecule,
            &shell_atoms,
            &shell_active,
            &hardness,
            gexp,
        )?))
    } else {
        None
    };
    let charge_gamma2 = if need_gamma2 && !matrix_free_gamma2 {
        let _scope = profiler::profile_scope("generated_scf.setup.gamma2");
        Some(build_charge_gamma2(
            &view,
            molecule,
            &shell_basis,
            coordination,
            coordination_derivatives,
            options.include_second_order_hubbard_cn_scaling,
            materialize_families,
        )?)
    } else {
        None
    };
    let charge_first_order_mu = include_first_order_onsite
        .then(|| {
            build_charge_first_order_mu(
                &view,
                &shell_basis,
                coordination,
                options.include_first_order_ipea_legacy_cn_scaling,
            )
        })
        .transpose()?;
    let charge_first_order_mu_derivatives =
        if include_first_order_onsite && options.include_derivative_buffers {
            Some(build_charge_first_order_mu_derivatives(
                &view,
                &shell_basis,
                coordination,
                coordination_derivatives,
                molecule.len(),
                options.include_first_order_ipea_legacy_cn_scaling,
            )?)
        } else {
            None
        };
    let need_charge_reference_shell = include_first_order_offsite
        || (options.include_second_order_reference && options.include_second_order_charge);
    let charge_first_order_delta_reference = need_charge_reference_shell
        .then(|| build_charge_first_order_delta_reference(&view, &shell_basis))
        .transpose()?;
    let charge_gamma3_shell = need_gamma3
        .then(|| build_charge_gamma3_shell(&view, &shell_basis))
        .transpose()?;
    let charge_gamma3_shell_derivatives =
        if include_third_order_onsite && options.include_derivative_buffers {
            Some(vec![vec![0.0; 3 * molecule.len()]; shell_basis.len()])
        } else {
            None
        };
    let charge_tau3 = if options.include_third_order_charge {
        let _scope = profiler::profile_scope("generated_scf.setup.tau3");
        Some(build_charge_tau3(
            &view,
            molecule,
            &shell_basis,
            coordination,
            coordination_derivatives,
            options.include_second_order_hubbard_cn_scaling,
            materialize_families,
        )?)
    } else {
        None
    };
    let charge_gamma4_shells = options
        .include_fourth_order_charge
        .then(|| build_charge_gamma4_shells(&view, &shell_basis))
        .transpose()?;

    let (mut mfx_gamma, mfx_gamma_derivatives) = if options.include_mfx {
        let _scope = profiler::profile_scope("generated_scf.setup.mfx_gamma");
        let mfx = build_mfx_gamma(
            &view,
            molecule,
            &shell_basis,
            &ao_shell,
            coordination,
            materialize_families,
        )?;
        (Some(mfx.0), Some(mfx.1))
    } else {
        (None, None)
    };
    crate::diagnostics::rss_lap("cycle: anisotropy + gamma2/tau3 + mfx-gamma built");
    let (mut mfx_bocorr, mfx_bocorr_derivatives) =
        if options.include_mfx && options.include_mfx_bocorr {
            let _scope = profiler::profile_scope("generated_scf.setup.bocorr");
            let bocorr = build_bocorr_kernel(
                &view,
                molecule,
                &shell_basis,
                &ao_shell,
                materialize_families,
            )?;
            (Some(bocorr.0), Some(bocorr.1))
        } else {
            (None, None)
        };
    let ofx_angular_momenta = options
        .include_ofx
        .then(|| build_ao_angular_momenta(&shell_basis));
    let mut ofx_lambda = if options.include_ofx {
        Some(build_ofx_lambda(&view, &shell_basis, &ao_shell)?)
    } else {
        None
    };
    let ofx_kq = if options.include_ofx {
        Some(build_ofx_kq(&view, &shell_basis, &ao_shell)?)
    } else {
        None
    };
    let ofx_lambda_derivatives = if options.include_ofx {
        Some(Vec::new())
    } else {
        None
    };
    // design §12 (the scaling survey): with `acp_projector_derivative_pieces` the largest `3N`
    // family is kept in the rank-2 form it is generated in. The two routes
    // share one builder and one replay, so this is a storage choice and not a
    // second algorithm.
    let mut acp_projector_derivative_pieces = None;
    let acp_wants_pieces =
        materialize_families && options.acp_projector_derivative_pieces && options.include_acp;
    let (mut acp_projector_overlap, acp_projector_weights, acp_projector_overlap_derivatives) =
        if acp_wants_pieces {
            let _scope = profiler::profile_scope("generated_scf.setup.acp");
            let (base, weights, pieces) = build_acp_projector_overlap_pieces(
                &view,
                molecule,
                &shell_basis,
                qvszp_basis_coordination_derivatives,
                options,
            )?;
            acp_projector_derivative_pieces = pieces;
            // An EMPTY expansion, not a missing one: a consumer that indexes it
            // then fails its own length check instead of adding a silent zero.
            (base, weights, Some(Vec::new()))
        } else if options.include_acp {
            let _scope = profiler::profile_scope("generated_scf.setup.acp");
            build_acp_projector_overlap(
                &view,
                molecule,
                &shell_basis,
                // The ACP projector overlaps the SCF wavefunction basis (the regular
                // q-vSZP basis, `shell.response.dcoeff_dcn`), whose CN dependence is the
                // q-vSZP basis CN ??NOT the general g-xTB erf CN. The basis-response
                // derivative must therefore use the q-vSZP basis CN derivatives, exactly
                // like `build_overlap_matrices`. (Passing the general CN derivatives here
                // was the source of the residual analytic-vs-FD ACP force error.)
                qvszp_basis_coordination_derivatives,
                options,
                materialize_families,
            )?
        } else {
            (None, None, None)
        };
    crate::diagnostics::rss_lap("cycle: bocorr + acp built");
    let aes_multipole_parameters = options
        .include_aes
        .then(|| {
            let _scope = profiler::profile_scope("generated_scf.setup.aes_params");
            build_aes_multipole_parameters(molecule, &view)
        })
        .transpose()?
        .map(|mut p| {
            // V132 reference spec: fill the CN-dependent per-atom dipole-leg scale
            // S_mu(A) on the STORED params used by the per-cycle SCF AES build.
            p.dipole_kernel_scale = aes_dipole_kernel_scale_from_cn(&p.dipole_scales, coordination);
            p
        });

    let d4_frequencies = if options.include_d4 {
        Some(parameters.float_array("freq")?.to_vec())
    } else {
        None
    };
    let d4_reference_tables = if options.include_d4 {
        let _scope = profiler::profile_scope("generated_scf.setup.d4_tables");
        Some(build_d4_reference_tables(&view)?)
    } else {
        None
    };
    let d4_dispersion_alpha_zeta_mode = if options.include_d4 {
        Some(
            crate::diagnostics::env_value("DIAG_D4_DISP_ALPHA_ZETA_MODE")
                .unwrap_or("tanh")
                .to_string(),
        )
    } else {
        None
    };
    let d4_dispersion_refq_name = if options.include_d4 {
        crate::diagnostics::env_value("DIAG_D4_DISP_REFQ_ARRAY")
            .unwrap_or("gxtbq")
            .to_string()
    } else {
        String::new()
    };
    let d4_dispersion_reference_tables = if options.include_d4 {
        let _scope = profiler::profile_scope("generated_scf.setup.d4_disp_tables");
        Some(build_d4_reference_tables_for_with_alpha_mode(
            &view,
            &d4_dispersion_refq_name,
            d4_dispersion_alpha_zeta_mode.as_deref(),
        )?)
    } else {
        None
    };
    let d4_parameters = if options.include_d4 {
        let parameters = options
            .dispersion
            .as_ref()
            .and_then(DispersionSpec::as_d4srev)
            .map(|bundle| bundle.parameters)
            .unwrap_or(view.d4srev_parameters()?);
        Some(crate::formula::D4SRevParameters {
            periodic: molecule.cell().is_some(),
            ..parameters
        })
    } else {
        None
    };

    // the single-convention ownership work: the zeff repulsion feedback (charge.repulsion energy + charge
    // potential in the SCC Fock) rides the SAME switch as the assembly's
    // repulsion legs — see `include_repulsion_scc_feedback`'s doc. All three
    // fields drop together so the charge stage skips the sector cleanly.
    let repulsion_elements = if !options.include_repulsion_scc_feedback {
        None
    } else {
        let mut elements = Vec::with_capacity(molecule.len());
        for (atom_index, atom) in molecule.atoms().iter().enumerate() {
            elements.push(crate::formula::RepulsionElement::from_view(
                &view,
                atom.atomic_number,
                atom_index,
            )?);
        }
        Some(elements)
    };
    let repulsion_matrix = if !options.include_repulsion_scc_feedback {
        None
    } else {
        let _scope = profiler::profile_scope("generated_scf.setup.repulsion");
        let mut alpha = vec![0.0; molecule.len()];
        let mut elements = Vec::with_capacity(molecule.len());
        for (i, atom) in molecule.atoms().iter().enumerate() {
            let elem = crate::formula::RepulsionElement::from_view(&view, atom.atomic_number, i)?;
            elements.push(elem);
            alpha[i] = crate::formula::repulsion_scaled_alpha(elem, coordination[i]).alpha;
        }
        let pair = crate::formula::RepulsionPair::from_store_required(parameters)?;
        let base_positions: Vec<_> = molecule.atoms().iter().map(|atom| atom.position).collect();
        // the single-convention ownership work: the cutoff is the option-threaded value (== the calculator's
        // `repulsion_cutoff_bohr`), no longer a local literal 50.0.
        let cutoff = options.repulsion_scc_cutoff_bohr;
        Some(match molecule.cell() {
            Some(cell) => {
                // Periodic: image-summed kernel matrix (self-images on the
                // diagonal); the ½ zᵀMz consumer is unchanged.
                let images = crate::periodic::lattice_translations_within(
                    cell,
                    cutoff,
                    crate::periodic::pair_margin(cell, molecule.atoms()),
                )?;
                crate::formula::repulsion_matrix_images(
                    &base_positions,
                    &elements,
                    &alpha,
                    &pair,
                    cutoff,
                    &images,
                )?
            }
            None => {
                crate::formula::repulsion_matrix(&base_positions, &elements, &alpha, &pair, cutoff)?
            }
        })
    };
    let repulsion_pair = if !options.include_repulsion_scc_feedback {
        None
    } else {
        Some(crate::formula::RepulsionPair::from_store_required(
            parameters,
        )?)
    };

    let mut potential = GeneratedSccPotential {
        overlap: overlap.clone(),
        molecule: molecule.clone(),
        shells: shell_basis.clone(),
        ao_shell: ao_shell.clone(),
        reference_shell_populations: reference_shell_populations.clone(),
        shell_atoms: shell_atoms.clone(),
        aes_enabled: options.include_aes,
        aes_multipole_parameters,
        first_order_mu: charge_first_order_mu.clone(),
        first_order_delta_reference: charge_first_order_delta_reference.clone(),
        include_first_order_onsite,
        include_first_order_offsite,
        include_first_order_onsite_switch_derivative: options
            .include_first_order_onsite_switch_derivative,
        use_population_sign_for_first_order_onsite_potential_ao_mapping: options
            .use_population_sign_for_first_order_onsite_potential_ao_mapping,
        use_population_sign_for_second_order_charge_potential_ao_mapping: options
            .use_population_sign_for_second_order_charge_potential_ao_mapping,
        exclude_second_order_same_atom_pairs: options.exclude_second_order_same_atom_pairs,
        exclude_second_order_diagonal_pairs: options.exclude_second_order_diagonal_pairs,
        include_second_order_reference: options.include_second_order_reference,
        use_population_sign_for_charge_potential_ao_mapping: options
            .use_population_sign_for_charge_potential_ao_mapping,
        first_order_kdis: first_order_switch.map(|switch| switch.kdis),
        first_order_kx: first_order_switch.map(|switch| switch.kx),
        first_order_ks: first_order_switch.map(|switch| switch.ks),
        gamma2: charge_gamma2.as_ref().map(|value| value.0.clone()),
        gamma2_operator: charge_gamma2_operator.clone(),
        gamma3_shell: charge_gamma3_shell.clone(),
        include_third_order_onsite,
        tau3: charge_tau3.as_ref().map(|value| value.0.clone()),
        gamma4_shell: charge_gamma4_shells.clone(),
        // Built below, and only for the split exchange path (its one reader).
        mfx_overlap: None,
        // design §12 (the scaling survey) (memory): MOVED, not cloned — the local copies of the
        // AO-expanded exchange kernels and of the ACP projector overlap were a
        // second copy of each through the whole SCF. The state's copies are
        // taken from the potential after the SCF, where nothing else is live.
        mfx_gamma: mfx_gamma.take(),
        mfx_bocorr: mfx_bocorr.take(),
        mfx_post_scale: if options.include_mfx
            && options.include_mfx_post_hadamard_scaling
            && !options.include_mfx_legacy_overlap_scaling
        {
            Some(build_mfx_post_hadamard_scale(
                &view,
                &shell_basis,
                &ao_shell,
            )?)
        } else {
            None
        },
        ofx_angular_momenta: ofx_angular_momenta.clone(),
        ofx_lambda: ofx_lambda.take(),
        ofx_kq: ofx_kq.clone(),
        acp_projector_overlap: acp_projector_overlap.take(),
        acp_projector_weights: acp_projector_weights.clone(),
        // Filled on the first SCC cycle that needs it and reused for the rest
        // (see the field's own documentation for the measurement).
        acp_hamiltonian_memo: None,
        spin_coupling: spin_coupling.clone(),
        kernel_template: None,
        parameters: parameters.clone(),
        repulsion_elements,
        repulsion_matrix,
        repulsion_pair,
        dispersion: d4_parameters.map(|parameters| {
            DispersionSpec::D4SRev(D4SRevBundle {
                frequencies: d4_frequencies.clone(),
                reference_tables: d4_reference_tables.clone(),
                ..D4SRevBundle::from_parameters(parameters)
            })
        }),
        trace_charge_iterations: options.trace_charge_iterations,
        print_charge_trace: options.trace_charge_iterations && options.scf.verbose,
        charge_trace: Vec::new(),
        charge_evaluation: 0,
        aes_moment_block_cache,
        aes_lattice: std::sync::OnceLock::new(),
        torus: None,
        d4_pair_images: std::sync::OnceLock::new(),
        electric_field: options.electric_field,
        // Built ONCE per geometry: the Born radii, the surface quadrature and
        // the interaction operator depend only on the nuclear positions, so
        // rebuilding them per SCF iteration would repeat the most expensive
        // part of the model for no change in its value.
        solvation_state: match options.solvation.as_ref() {
            Some(request) => {
                if molecule.cell().is_some() {
                    return Err(GxtbError::InvalidInput(
                        "implicit solvation is molecular-only: the cavity and the \
                         surface are cluster constructions, so a periodic cell would get a \
                         plausible but meaningless solvation free energy"
                            .to_string(),
                    ));
                }
                let positions: Vec<[f64; 3]> =
                    molecule.atoms().iter().map(|atom| atom.position).collect();
                let atomic_numbers: Vec<u8> = molecule
                    .atoms()
                    .iter()
                    .map(|atom| atom.atomic_number)
                    .collect();
                Some(crate::solvation::build_solvation_state(
                    request,
                    &positions,
                    &atomic_numbers,
                )?)
            }
            None => None,
        },
        density_head: options
            .nn_shifts
            .as_ref()
            .and_then(|shifts| shifts.density().cloned()),
    };
    // design §12 (the scaling survey) (memory): the potential's MFX overlap is read by the SPLIT
    // exchange path alone, so a potential that runs the unified stage (the
    // default) does not carry it — one `nao²` less through the SCF. The
    // decision is the potential's own (`uses_unified_kfock`), so the two
    // cannot disagree; the state's MFX overlap is built separately below.
    if options.include_mfx && !potential.uses_unified_kfock() {
        let _scope = profiler::profile_scope("generated_scf.setup.mfx_overlap");
        potential.mfx_overlap = Some(build_mfx_overlap(
            &overlap,
            &view,
            &shell_basis,
            &ao_shell,
            options.include_mfx_legacy_overlap_scaling,
        )?);
    }
    // The direct-minimization mixers apply the EXACT kernel mid-SCF (theory
    // §29.3): the geometry-only tables the final state will carry, built
    // into a template now, by the same assignments as below.
    if options
        .scf
        .mixer
        .and_then(super::direct_minimization::direct_plan)
        .is_some()
    {
        let mut template = ElectronicState::neutral(molecule);
        template.overlap = Some(overlap.clone());
        template.electronic_kt = Some(options.resolved_electronic_kt());
        template.charge_shell_atoms = Some(shell_atoms.clone());
        template.charge_first_order_mu = charge_first_order_mu.clone();
        template.charge_first_order_delta_reference = charge_first_order_delta_reference.clone();
        template.charge_first_order_offsite_enabled = Some(include_first_order_offsite);
        template.charge_second_order_reference_enabled =
            Some(options.include_second_order_reference);
        template.charge_first_order_kdis = first_order_switch.map(|switch| switch.kdis);
        template.charge_first_order_kx = first_order_switch.map(|switch| switch.kx);
        template.charge_first_order_ks = first_order_switch.map(|switch| switch.ks);
        template.charge_gamma2 = charge_gamma2.as_ref().map(|value| value.0.clone());
        template.charge_gamma3_shell = charge_gamma3_shell.clone();
        template.charge_third_order_onsite_enabled = Some(include_third_order_onsite);
        template.charge_tau3 = charge_tau3.as_ref().map(|value| value.0.clone());
        template.charge_gamma4_shells = charge_gamma4_shells.clone();
        potential.kernel_template = Some(std::sync::Arc::new(
            super::direct_minimization::KernelTemplate {
                state: template,
                options: options.clone(),
            },
        ));
    }
    // Diagnostic: evaluate rust's UNRESTRICTED Fock at a supplied spin-resolved density
    // (the reference implementation's alpha/beta density from build_pconv's pspin.txt: "PALPHA/PBETA idx v").
    // Reports the electronic energy + per-spin Roothaan residual ||F P S - S P F||: if the
    // residual is ~0, the reference implementation state IS a stationary point of rust's Fock (state-selection
    // issue); if large, rust's open-shell Fock differs. Exits after printing.
    if let Some(path) = crate::diagnostics::env_value("DIAG_UHF_STEP_FROM") {
        let n = overlap.nrows();
        let text = std::fs::read_to_string(path)
            .map_err(|e| GxtbError::InvalidInput(format!("cannot read {path}: {e}")))?;
        let mut pa = Matrix::zeros(n, n);
        let mut pb = Matrix::zeros(n, n);
        for line in text.lines() {
            let mut it = line.split_whitespace();
            let tag = it.next();
            let idx: usize = it.next().and_then(|t| t.parse().ok()).unwrap_or(usize::MAX);
            let v: f64 = it.next().and_then(|t| t.parse().ok()).unwrap_or(0.0);
            if idx >= n * n {
                continue;
            }
            match tag {
                Some("PALPHA") => pa[(idx % n, idx / n)] = v,
                Some("PBETA") => pb[(idx % n, idx / n)] = v,
                _ => {}
            }
        }
        let ptot = summed_spin_density(&pa, &pb)?;
        let variables = potential.scc_variables_from_density(&ptot)?;
        let (alpha_electrons, beta_electrons) =
            unrestricted_electron_counts(electrons, molecule.spin_multiplicity())?.ok_or_else(
                || GxtbError::InvalidInput("DIAG_UHF_STEP_FROM needs an open-shell system".into()),
            )?;
        let uinput = UnrestrictedScfInput {
            h_core: h_core.clone(),
            overlap: overlap.clone(),
            alpha_electrons,
            beta_electrons,
            initial_alpha_density: None,
            initial_beta_density: None,
        };
        let (af, bf, energy) = build_generated_unrestricted_focks_for_variables(
            &uinput,
            &mut potential,
            &pa,
            &pb,
            &variables,
        )?;
        let ares = generated_fock_commutator_residual(&af, &pa, &overlap)?;
        let bres = generated_fock_commutator_residual(&bf, &pb, &overlap)?;
        // Localize comm(F_rust, rho_reference): where rust's Fock is NON-stationary at the reference implementation
        // density. Report the largest element + its atoms (ao_shell->shell_atoms) and per-atom
        // row norms; dump the matrices for offline analysis.
        {
            let m = ares.nrows();
            let atom_of = |ao: usize| shell_atoms[ao_shell[ao]];
            let mut dump = String::new();
            for (label, res) in [("A", &ares), ("B", &bres)] {
                let mut mx = 0.0f64;
                let (mut mi, mut mj) = (0usize, 0usize);
                let mut atom_norm = vec![0.0f64; molecule.len()];
                for i in 0..m {
                    for j in 0..m {
                        let v = res[(i, j)];
                        atom_norm[atom_of(i)] += v * v;
                        if v.abs() > mx {
                            mx = v.abs();
                            mi = i;
                            mj = j;
                        }
                        dump.push_str(&format!("RES{label} {} {:.12}\n", i + m * j, v));
                    }
                }
                let mut ranked: Vec<(usize, f64)> = atom_norm
                    .iter()
                    .enumerate()
                    .map(|(a, s)| (a, s.sqrt()))
                    .collect();
                ranked.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
                eprintln!(
                    "UHF_STEP_FROM res{label} max={mx:.4e} at AO({mi},{mj}) atoms({},{}); top-atom-rownorms {:?}",
                    atom_of(mi),
                    atom_of(mj),
                    &ranked[..ranked.len().min(4)]
                );
            }
            let _ = std::fs::write("debug_dumps/uhf_residual.txt", dump);
            // Also dump rust's alpha/beta Fock at rho_reference so it can be diffed against the
            // reference's reconstructed F_alpha/F_beta (build_pconv fspin.txt) offline.
            let mut fdump = String::new();
            for (label, fock) in [("FRUSTA", &af), ("FRUSTB", &bf)] {
                for j in 0..m {
                    for i in 0..m {
                        fdump.push_str(&format!("{label} {} {:.12}\n", i + m * j, fock[(i, j)]));
                    }
                }
            }
            let _ = std::fs::write("debug_dumps/frust_spin.txt", fdump);
        }
        let step_shell =
            mulliken_shell_charges(&reference_shell_populations, &ptot, &overlap, &ao_shell)?;
        let step_atomic = mulliken_atomic_charges(&step_shell, &shell_atoms, molecule.len())?;
        eprintln!(
            "UHF_STEP_FROM electronic_energy={energy:.10} alpha_res_rms={:.6e} beta_res_rms={:.6e}",
            ares.rms(),
            bres.rms()
        );
        eprintln!("UHF_STEP_FROM charges = {step_atomic:?}");
        std::process::exit(0);
    }
    // Set by the k-point branch below; `None` on every other SCF route.
    let mut kpoint_bands: Option<KscfBands> = None;
    // PBC Phase 5b: the k-split BvK supercell SCF of either spin class.
    let kpoint_spec = match options.kpoint_grid {
        Some(factors) => {
            let cell = molecule.cell().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "kpoint_grid requires a periodic molecule (cell)".to_string(),
                )
            })?;
            let spec = KpointSpec::from_supercell_with_symmetry(
                cell,
                factors,
                overlap.nrows(),
                options.reduce_kpoints_by_time_reversal,
            )?;
            spec.validate_ao_layout(&ao_shell, &shell_atoms, molecule.len())?;
            Some(spec)
        }
        None => None,
    };
    let mut kpoint_bands_beta: Option<KscfBands> = None;
    let mut mesh_energy_weighted: Option<Matrix> = None;
    let uhf_counts = resolved_unrestricted_counts(electrons, molecule, options)?;
    let (scf, unrestricted_scf, alpha_density, beta_density, alpha_fock, beta_fock) = if let Some(
        (alpha_electrons, beta_electrons),
    ) =
        uhf_counts
    {
        let (initial_alpha_density, initial_beta_density) =
            if let Some(seed_path) = crate::diagnostics::env_value("DIAG_UHF_SEED_FROM") {
                // Seed the unrestricted SCF from a supplied spin-resolved density
                // (build_pconv pspin.txt) to test whether rust can converge to the
                // reference's open-shell state when started there.
                load_spin_densities(seed_path, overlap.nrows())?
            } else if let Some((alpha, beta)) = &initial_spin_density {
                // Faithful open-shell warm start: reuse the converged alpha/beta
                // densities directly (splitting the total density by electron
                // fraction would erase the magnetization and re-converge to a
                // different spin basin).
                (Some(alpha.clone()), Some(beta.clone()))
            } else {
                split_initial_density(initial_density.as_ref(), alpha_electrons, beta_electrons)?
            };
        // design §12 (the scaling survey) (memory): `H_core` and `S` are MOVED into the SCF
        // input and taken back after it, instead of cloned: the input's
        // copies were two more `nao²` through the whole SCF.
        let scf_input = UnrestrictedScfInput {
            h_core: std::mem::replace(&mut h_core, Matrix::zeros(0, 0)),
            overlap: std::mem::replace(&mut overlap, Matrix::zeros(0, 0)),
            alpha_electrons,
            beta_electrons,
            initial_alpha_density,
            initial_beta_density,
        };
        let initial_variables = if let Some(density) = initial_density.as_ref() {
            potential.scc_variables_from_density(density)?
        } else if crate::diagnostics::flag("DIAG_SAD_INITIAL_GUESS") {
            let sad_charge = molecule.total_charge() as f64 / molecule.len() as f64;
            let sad_atomic_charges = vec![sad_charge; molecule.len()];
            potential.initial_scc_variables_from_atomic_charges(&sad_atomic_charges)?
        } else {
            potential.initial_scc_variables_from_atomic_charges(atom_charges_for_basis)?
        };
        let mesh = kpoint_spec.as_ref();
        // The mixing drivers of a mesh form their products per k point, as
        // the restricted k-point driver does; the direct minimizers do not.
        let mixes = options
            .scf
            .mixer
            .and_then(super::direct_minimization::direct_plan)
            .is_none();
        if let (Some(spec), true) = (mesh, mixes) {
            potential.torus = Some(std::sync::Arc::new(
                crate::periodic::torus::TorusAlgebra::new(spec.factors, scf_input.overlap.nrows())?,
            ));
        }
        let unrestricted = (|| -> Result<UnrestrictedScfResult> {
            let _scope = profiler::profile_scope("generated_scf.unrestricted_scf");
            Ok(if crate::diagnostics::flag("DIAG_GENERIC_UHF_SCF") {
                run_unrestricted_scf_with_potential(&scf_input, &mut potential, &options.scf)?
            } else if options.use_scc_variable_mixer
                || crate::diagnostics::flag("DIAG_UHF_SCC_VARIABLE_MIXER")
            {
                match options
                    .scf
                    .mixer
                    .and_then(super::direct_minimization::direct_plan)
                {
                    // Theory §29.12: the Broyden driver is the warm-up of the
                    // direct minimizer, whose own DIIS warm-up is skipped.
                    Some(plan) => {
                        let warm = run_generated_unrestricted_scc_variable_scf(
                            &scf_input,
                            &mut potential,
                            &super::direct_minimization::scc_variable_warmup_options(&options.scf),
                            mesh,
                        )?;
                        let seeded = UnrestrictedScfInput {
                            initial_alpha_density: Some(warm.alpha_density.clone()),
                            initial_beta_density: Some(warm.beta_density.clone()),
                            ..scf_input.clone()
                        };
                        let variables = potential.scc_variables_from_density(
                            &summed_spin_density(&warm.alpha_density, &warm.beta_density)?,
                        )?;
                        let mut result =
                                super::direct_minimization::run_generated_unrestricted_direct_minimization(
                                    &seeded,
                                    &mut potential,
                                    &options.scf,
                                    variables,
                                    super::direct_minimization::scc_variable_warmup_plan(plan),
                                    mesh,
                                )?;
                        result.cycles += warm.cycles;
                        let mut history = warm.history;
                        history.append(&mut result.history);
                        result.history = history;
                        result
                    }
                    None => run_generated_unrestricted_scc_variable_scf(
                        &scf_input,
                        &mut potential,
                        &options.scf,
                        mesh,
                    )?,
                }
            } else {
                run_generated_unrestricted_fock_mixed_scf(
                    &scf_input,
                    &mut potential,
                    &options.scf,
                    initial_variables,
                    mesh,
                )?
            })
        })();
        potential.torus = None;
        let unrestricted = unrestricted?;
        if let Some(spec) = mesh {
            let metric = super::kscf::PreparedKpointMetric::new(&scf_input.overlap, spec)?;
            let kt = options.resolved_electronic_kt();
            let channel = |fock: &Matrix, electrons: usize| -> Result<KscfBands> {
                Ok(metric.density_step(fock, electrons, 1, kt)?.1)
            };
            kpoint_bands = Some(channel(&unrestricted.alpha_fock, alpha_electrons)?);
            kpoint_bands_beta = Some(channel(&unrestricted.beta_fock, beta_electrons)?);
            mesh_energy_weighted = Some(mesh_energy_weighted_density(&scf_input.overlap, spec, [
                (&unrestricted.alpha_fock, &unrestricted.alpha_density),
                (&unrestricted.beta_fock, &unrestricted.beta_density),
            ])?);
        }
        h_core = scf_input.h_core;
        overlap = scf_input.overlap;
        if !unrestricted.converged && !options.permit_unconverged_scf {
            return Err(GxtbError::InvalidInput(format!(
                "generated unrestricted SCF did not converge in {} cycles",
                unrestricted.cycles
            )));
        }
        let scf = restricted_result_from_unrestricted(&unrestricted)?;
        (
            scf,
            Some(unrestricted.clone()),
            Some(unrestricted.alpha_density.clone()),
            Some(unrestricted.beta_density.clone()),
            Some(unrestricted.alpha_fock.clone()),
            Some(unrestricted.beta_fock.clone()),
        )
    } else {
        // As above: moved in, taken back after the SCF.
        let scf_input = ScfInput {
            h_core: std::mem::replace(&mut h_core, Matrix::zeros(0, 0)),
            overlap: std::mem::replace(&mut overlap, Matrix::zeros(0, 0)),
            electrons,
            initial_density,
        };
        let restricted = {
            let _scope = profiler::profile_scope("generated_scf.restricted_scf");
            if crate::diagnostics::flag("DIAG_DENSITY_SCF") {
                run_density_mixed_scf_with_potential(&scf_input, &mut potential, &options.scf)?
            } else {
                let initial_variables = if let Some(density) = scf_input.initial_density.as_ref() {
                    potential.scc_variables_from_density(density)?
                } else if crate::diagnostics::flag("DIAG_SAD_INITIAL_GUESS") {
                    let sad_charge = molecule.total_charge() as f64 / molecule.len() as f64;
                    let sad_atomic_charges = vec![sad_charge; molecule.len()];
                    potential.initial_scc_variables_from_atomic_charges(&sad_atomic_charges)?
                } else {
                    potential.initial_scc_variables_from_atomic_charges(atom_charges_for_basis)?
                };
                if let Some(spec) = &kpoint_spec {
                    let (result, bands) = run_generated_kpoint_scf(
                        &scf_input,
                        &mut potential,
                        &options.scf,
                        initial_variables,
                        spec,
                    )?;
                    // RETAINED: dropping these left the k identity of every
                    // eigenvalue unrecoverable downstream, since the flat
                    // `orbital_energies` list is sorted across k.
                    kpoint_bands = Some(bands);
                    result
                } else if options.use_scc_variable_mixer
                    || crate::diagnostics::flag("DIAG_SCC_VARIABLE_MIXER")
                {
                    match options
                        .scf
                        .mixer
                        .and_then(super::direct_minimization::direct_plan)
                    {
                        // Theory §29.12 (see the unrestricted branch).
                        Some(plan) => {
                            let warm = run_generated_scc_variable_scf(
                                &scf_input,
                                &mut potential,
                                &super::direct_minimization::scc_variable_warmup_options(
                                    &options.scf,
                                ),
                                initial_variables,
                            )?;
                            let seeded = ScfInput {
                                initial_density: Some(warm.density.clone()),
                                ..scf_input.clone()
                            };
                            let variables = potential.scc_variables_from_density(&warm.density)?;
                            let mut result =
                                super::direct_minimization::run_generated_direct_minimization(
                                    &seeded,
                                    &mut potential,
                                    &options.scf,
                                    variables,
                                    super::direct_minimization::scc_variable_warmup_plan(plan),
                                )?;
                            result.cycles += warm.cycles;
                            let mut history = warm.history;
                            history.append(&mut result.history);
                            result.history = history;
                            result
                        }
                        None => run_generated_scc_variable_scf(
                            &scf_input,
                            &mut potential,
                            &options.scf,
                            initial_variables,
                        )?,
                    }
                } else {
                    run_generated_density_mixed_scf(
                        &scf_input,
                        &mut potential,
                        &options.scf,
                        initial_variables,
                    )?
                }
            }
        };
        h_core = scf_input.h_core;
        overlap = scf_input.overlap;
        if !restricted.converged && !options.permit_unconverged_scf {
            return Err(GxtbError::InvalidInput(format!(
                "generated restricted SCF did not converge in {} cycles",
                restricted.cycles
            )));
        }
        (restricted, None, None, None, None, None)
    };
    // V158 diagnostic: single drift-free SCF step from an externally supplied density
    // (rust AO order, either "PRHO i j v" or legacy "PCONV idx v" lines). With
    // max_cycles=1 + damping=1, the returned density is the pure diagonalization of
    // rust's full Fock built exactly at rho_in.
    if let Some(path) = crate::diagnostics::env_value("DIAG_SCF_STEP_FROM") {
        fn load_rho(path: &str, n: usize) -> Result<Matrix> {
            let text = std::fs::read_to_string(path)
                .map_err(|e| GxtbError::InvalidInput(format!("cannot read {path}: {e}")))?;
            let mut m = Matrix::zeros(n, n);
            let mut seen = 0usize;
            for line in text.lines() {
                let mut it = line.split_whitespace();
                match it.next() {
                    Some("PRHO") => {
                        let i: usize = it.next().and_then(|t| t.parse().ok()).unwrap_or(usize::MAX);
                        let j: usize = it.next().and_then(|t| t.parse().ok()).unwrap_or(usize::MAX);
                        let v: f64 = it.next().and_then(|t| t.parse().ok()).unwrap_or(0.0);
                        if i < n && j < n {
                            m[(i, j)] = v;
                            seen += 1;
                        }
                    }
                    Some("PCONV") => {
                        let idx: usize =
                            it.next().and_then(|t| t.parse().ok()).unwrap_or(usize::MAX);
                        let v: f64 = it.next().and_then(|t| t.parse().ok()).unwrap_or(0.0);
                        if idx < n * n {
                            m[(idx % n, idx / n)] = v;
                            seen += 1;
                        }
                    }
                    _ => {}
                }
            }
            if seen == 0 {
                return Err(GxtbError::InvalidInput(format!(
                    "density file {path} contains no PRHO or PCONV entries"
                )));
            }
            Ok(m)
        }
        let rho = load_rho(path, overlap.nrows())?;
        let mut step_opts = options.scf.clone();
        step_opts.max_cycles = 1;
        step_opts.adaptive_damping = false;
        step_opts.damping = 1.0;
        step_opts.level_shift = 0.0;
        let step_input = ScfInput {
            h_core: h_core.clone(),
            overlap: overlap.clone(),
            electrons,
            initial_density: Some(rho.clone()),
        };
        let step = run_scf_with_potential(&step_input, &mut potential, &step_opts)?;
        let step_shell = mulliken_shell_charges(
            &reference_shell_populations,
            &step.density,
            &overlap,
            &ao_shell,
        )?;
        let step_atomic = mulliken_atomic_charges(&step_shell, &shell_atoms, molecule.len())?;
        // The cycle-1 commutator residual is computed at rho (the input), so it is NOT
        // affected by the (overshooting) undamped step: it is the TOTAL Roothaan residual
        // ||F(rho) P S - S P F(rho)|| of rust's FULL Fock at rho. Compare to the per-
        // component (core/exchange) deviation commutators from cross_eval to see whether
        // they account for all of it (or if charge/AES hide more) at the 1e-6 level.
        if let Some(c0) = step.history.first() {
            let nrm = step.density.nrows() as f64;
            eprintln!(
                "STEP_FROM_RHO total_roothaan_residual rms={:.6e} fro~{:.6e}",
                c0.residual_rms,
                c0.residual_rms * nrm
            );
        }
        if crate::diagnostics::flag("DIAG_DUMP_HCORE") {
            let mut h = String::new();
            for j in 0..h_core.ncols() {
                for i in 0..h_core.nrows() {
                    h.push_str(&format!(
                        "HCORE {} {:.12}\n",
                        i + h_core.nrows() * j,
                        h_core[(i, j)]
                    ));
                }
            }
            let _ = std::fs::write("debug_dumps/rust_hcore.txt", h);
        }
        // Dump the FULL Roothaan residual matrix R = F(rho) P S - S P F(rho) of rust's
        // full Fock at rho, so cross_eval can subtract the measured core/exchange
        // deviation commutators and isolate the charge(1st/2nd)+AES contribution (the
        // dominant un-measured piece). For an idempotent P this commutator is purely
        // occupied-virtual, i.e. exactly the charge-driving residual.
        {
            let n = overlap.nrows();
            let mut f_full = h_core.clone();
            let _ = potential.energy_and_fock(&rho, &mut f_full)?;
            f_full.symmetrize();
            if crate::diagnostics::flag("DIAG_DUMP_FFULL") {
                let mut ff = String::new();
                for j in 0..n {
                    for i in 0..n {
                        ff.push_str(&format!("FFULL {} {:.12}\n", i + n * j, f_full[(i, j)]));
                    }
                }
                for i in 0..n {
                    ff.push_str(&format!("SRUST {} {:.12}\n", i, overlap[(i, i)]));
                    ff.push_str(&format!("H0RUST {} {:.12}\n", i, h_core[(i, i)]));
                }
                let _ = std::fs::write("debug_dumps/rust_ffull.txt", ff);
            }
            let fps = f_full.mul(&rho)?.mul(&overlap)?;
            let spf = overlap.mul(&rho)?.mul(&f_full)?;
            let mut out = String::new();
            for j in 0..n {
                for i in 0..n {
                    out.push_str(&format!(
                        "COMM {} {:.12}\n",
                        i + n * j,
                        fps[(i, j)] - spf[(i, j)]
                    ));
                }
            }
            let _ = std::fs::write("debug_dumps/rust_total_comm.txt", out);
            eprintln!(
                "STEP_FROM_RHO wrote full residual matrix -> debug_dumps/rust_total_comm.txt"
            );
        }
        // Dump the ACTUAL per-term SCF Fock contributions at rho (no reconstruction) so
        // cross_eval can form rust's true exchange Fock (mfx+bocorr+ofx+ofx_level_shift)
        // and the charge/AES/acp terms, and compare deviations vs the reference implementation (ktrue/hit1)
        // WITHOUT the contaminated cross_eval reconstruction. TERM <name> <idx> <value>,
        // col-major. Per user: only fresh, self-consistent Rust dumps are trustworthy.
        {
            let n = overlap.nrows();
            let breakdown = potential.nonlinear_energy_and_fock_inner(&rho, true)?;
            eprintln!(
                "STEP_FROM_RHO aes_energy_on_rho={:.10} (target reference 0.0032168, reference-derived; rust w/ S_mu = 0.0032168059 ~6e-9)",
                breakdown.aes_energy
            );
            // Per-term energies evaluated at rho (same-density comparison against a
            // reference per-container energy waterfall).
            eprintln!(
                "STEP_FROM_RHO term_energy hcore(EHT+aniso)    {:+.12}",
                rho.trace_product(&h_core)?
            );
            for term in &breakdown.energy_terms {
                eprintln!(
                    "STEP_FROM_RHO term_energy {:<20} {:+.12}",
                    term.name, term.energy
                );
            }
            // DIAG_DUMP_KERNELS: dump the exchange kernel matrices for elementwise
            // comparison against a reference kernel fixture.
            if crate::diagnostics::flag("DIAG_DUMP_KERNELS") {
                fn dump(out: &mut String, name: &str, matrix: &Option<Matrix>) {
                    if let Some(m) = matrix {
                        out.push_str(&format!("DIMS {} {} {}\n", name, m.nrows(), m.ncols()));
                        for j in 0..m.ncols() {
                            for i in 0..m.nrows() {
                                out.push_str(&format!(
                                    "KERN {} {} {:.12e}\n",
                                    name,
                                    i + m.nrows() * j,
                                    m[(i, j)]
                                ));
                            }
                        }
                    }
                }
                let mut out = String::new();
                dump(&mut out, "gamma", &potential.mfx_gamma);
                dump(&mut out, "bocorr", &potential.mfx_bocorr);
                dump(&mut out, "lambda", &potential.ofx_lambda);
                // Dynamic lambda at the STEP_FROM density's shell charges (the
                // quantity the reference evaluates each cycle).
                if let (Some(base_lambda), Some(kq)) = (&potential.ofx_lambda, &potential.ofx_kq) {
                    let dynamic =
                        build_dynamic_ofx_lambda(base_lambda, kq, &potential.ao_shell, &step_shell);
                    dump(&mut out, "lambda_dyn", &Some(dynamic));
                    out.push_str(&format!("DIMS kq {} 1\n", kq.len()));
                    for (i, v) in kq.iter().enumerate() {
                        out.push_str(&format!("KERN kq {i} {v:.12e}\n"));
                    }
                }
                let _ = std::fs::write("debug_dumps/rust_kernels.txt", out);
                eprintln!("STEP_FROM_RHO wrote kernels -> debug_dumps/rust_kernels.txt");
            }
            let fro = |m: &Matrix| -> f64 {
                let mut a = 0.0;
                for i in 0..n {
                    for j in 0..n {
                        a += m[(i, j)] * m[(i, j)];
                    }
                }
                a.sqrt()
            };
            // comm(M, rho) = M rho S - S rho M : each term's charge-driving residual
            // contribution (P idempotent ??purely occupied-virtual). These are rust's
            // ACTUAL SCF per-term Fock commutators at rho (no reconstruction).
            let comm = |m: &Matrix| -> Result<Matrix> {
                let mrs = m.mul(&rho)?.mul(&overlap)?;
                let srm = overlap.mul(&rho)?.mul(m)?;
                let mut o = Matrix::zeros(n, n);
                for i in 0..n {
                    for j in 0..n {
                        o[(i, j)] = mrs[(i, j)] - srm[(i, j)];
                    }
                }
                Ok(o)
            };
            // core (EHT + anisotropy; ACP is a nonlinear term below) commutator:
            let core_c = comm(&h_core)?;
            eprintln!(
                "STEP_FROM_RHO term_comm h_core(EHT+aniso) fro={:.6e}",
                fro(&core_c)
            );
            let mut out = String::new();
            for term in &breakdown.terms {
                let c = comm(&term.fock)?;
                eprintln!(
                    "STEP_FROM_RHO term_comm {:<16} fro={:.6e}",
                    term.name,
                    fro(&c)
                );
                for j in 0..n {
                    for i in 0..n {
                        out.push_str(&format!(
                            "TERM {} {} {:.12}\n",
                            term.name,
                            i + n * j,
                            term.fock[(i, j)]
                        ));
                    }
                }
            }
            let _ = std::fs::write("debug_dumps/rust_term_fock.txt", out);
        }
        eprintln!("STEP_FROM_RHO charges = {step_atomic:?}");
    }
    let shell_charges = mulliken_shell_charges(
        &reference_shell_populations,
        &scf.density,
        &overlap,
        &ao_shell,
    )?;
    let atomic_charges = mulliken_atomic_charges(&shell_charges, &shell_atoms, molecule.len())?;
    crate::diagnostics::rss_lap("cycle: SCF converged");
    let atomic_charge_derivative_components =
        if options.include_derivative_buffers && !options.derivative_streaming {
            Some(build_mulliken_atomic_charge_derivatives(
                &scf.density,
                &overlap_derivatives,
                &ao_shell,
                &shell_atoms,
                molecule.len(),
            )?)
        } else {
            None
        };

    crate::diagnostics::rss_lap("cycle: dq/dR built");
    let mut electronic_state = ElectronicState::neutral(molecule);
    electronic_state.atomic_charges = Some(atomic_charges.clone());
    electronic_state.density = Some(scf.density.clone());
    electronic_state.alpha_density = alpha_density.clone();
    electronic_state.beta_density = beta_density.clone();
    electronic_state.fock = Some(scf.fock.clone());
    // Under DC there is no global eigenproblem to recover W from, so the solver
    // hands it over explicitly and the Pulay leg reads it instead of rebuilding.
    // An open-shell mesh hands its own over too.
    electronic_state.nn_shifts = options.nn_shifts.clone();
    electronic_state.energy_weighted_density_override =
        scf.dc.as_ref().map(|dc| dc.energy_weighted_density.clone()).or(mesh_energy_weighted);
    electronic_state.alpha_fock = alpha_fock;
    electronic_state.beta_fock = beta_fock;
    electronic_state.electron_count = Some(electrons);
    // The temperature the density was filled at, so the energy-weighted density
    // `W` can be built from the SAME occupations `P` carries. Set here because
    // this is where the options and the converged state meet; every downstream
    // consumer of `W` sees only the state.
    electronic_state.electronic_kt = Some(options.resolved_electronic_kt());
    // The SAME resolution the routing decision above used: a forced
    // unrestricted singlet has alpha/beta ORBITALS, so it must also carry the
    // alpha/beta COUNTS, or every consumer that refills occupations (the
    // orbital report, the smeared refill, the UHF CPSCF) refuses on a state
    // the SCF itself produced.
    if let Some((alpha_electrons, beta_electrons)) =
        resolved_unrestricted_counts(electrons, molecule, options)?
    {
        electronic_state.alpha_electron_count = Some(alpha_electrons);
        electronic_state.beta_electron_count = Some(beta_electrons);
    }
    electronic_state.h0_hamiltonian = Some(h0.clone());
    electronic_state.h0_hamiltonian_derivatives = periodic_h0_derivatives;
    if let Some((anisotropy_matrix, anisotropy_derivatives)) = h0_anisotropy {
        electronic_state.h0_anisotropy = Some(anisotropy_matrix);
        electronic_state.h0_anisotropy_derivatives = Some(anisotropy_derivatives);
    }
    if let Some(path) = crate::diagnostics::env_value("DIAG_DUMP_HCORE_FD") {
        let n = h0.nrows();
        let mut hc = h0.clone();
        if let Some(aniso) = electronic_state.h0_anisotropy.as_ref() {
            let _ = hc.add_assign(aniso);
        }
        let mut out = String::new();
        for j in 0..n {
            for i in 0..n {
                out.push_str(&format!("HCORE {} {:.12}\n", i + n * j, hc[(i, j)]));
                out.push_str(&format!(
                    "PDENS {} {:.12}\n",
                    i + n * j,
                    scf.density[(i, j)]
                ));
            }
        }
        let _ = std::fs::write(path, out);
        eprintln!("DIAG_DUMP_HCORE_FD wrote h_core + density -> {path} (n={n})");
    }
    electronic_state.h0_scaled_overlap = Some(scaled_overlap.clone());
    electronic_state.overlap = Some(overlap.clone());
    electronic_state.h0_ao_shell = Some(ao_shell.clone());
    electronic_state.h0_shells = Some(shells);
    electronic_state.h0_interatomic_distances = Some(interatomic_distances);
    if crate::diagnostics::flag("DIAG_DUMP_OVERLAP_DERIVS") {
        let n = overlap.nrows();
        let mut out = String::new();
        for (comp, m) in overlap_derivatives.iter().enumerate() {
            for j in 0..n {
                for i in 0..n {
                    out.push_str(&format!("DSRAW {} {} {:.12}\n", comp, i + n * j, m[(i, j)]));
                }
            }
        }
        for (comp, m) in scaled_overlap_derivatives.iter().enumerate() {
            for j in 0..n {
                for i in 0..n {
                    out.push_str(&format!(
                        "DSSCALED {} {} {:.12}\n",
                        comp,
                        i + n * j,
                        m[(i, j)]
                    ));
                }
            }
        }
        let path = crate::diagnostics::env_value("DIAG_DUMP_OVERLAP_DERIVS").unwrap();
        let _ = std::fs::write(path, out);
        eprintln!("DIAG_DUMP_OVERLAP_DERIVS wrote analytic overlap derivative buffers -> {path}");
    }
    // design §12 (response caching and streaming (iv)): `∂S̃/∂R` is MOVED, not cloned. It is a full `3N·nao²`
    // family (192 MiB at 126 atoms / nao 252) and this function has no reader
    // left for the local — the diagnostic dump above is the last one — so the
    // former `.clone()` kept a second copy live until `build_generated_cycle`
    // returned, for nothing. `∂S/∂R` still has to be cloned: `GeneratedScfState`
    // publishes its own copy, which the DFPT/response/Hessian callers read.
    // A streamed state carries NO `3N` overlap family: `None`, not an empty
    // table, so a consumer that needs one fails on the missing field by name
    // instead of indexing an empty list (see `derivative_families_streamed`).
    electronic_state.h0_scaled_overlap_derivatives =
        (!streamed_families).then_some(scaled_overlap_derivatives);
    electronic_state.h0_pair_distance_derivatives = pair_distance_derivatives;
    electronic_state.h0_shell_level_derivatives = Some(shell_level_derivatives);
    electronic_state.charge_shell_charges = Some(shell_charges.clone());
    electronic_state.charge_shell_atoms = Some(shell_atoms.clone());
    electronic_state.charge_first_order_mu = charge_first_order_mu.clone();
    electronic_state.charge_first_order_mu_derivatives = charge_first_order_mu_derivatives;
    electronic_state.charge_first_order_delta_reference = charge_first_order_delta_reference;
    electronic_state.charge_first_order_offsite_enabled = Some(include_first_order_offsite);
    electronic_state.charge_second_order_reference_enabled =
        Some(options.include_second_order_reference);
    electronic_state.charge_first_order_kdis = first_order_switch.map(|switch| switch.kdis);
    electronic_state.charge_first_order_kx = first_order_switch.map(|switch| switch.kx);
    electronic_state.charge_first_order_ks = first_order_switch.map(|switch| switch.ks);
    if let Some((gamma2, gamma2_derivatives)) = charge_gamma2 {
        electronic_state.charge_gamma2 = Some(gamma2);
        electronic_state.charge_gamma2_derivatives = Some(gamma2_derivatives);
    } else if matrix_free_gamma2 {
        // The operator served the cycles; the energy of the converged state is
        // assembled from the matrix, which without it lacks the term.
        electronic_state.charge_gamma2 = Some(
            build_charge_gamma2(
                &view,
                molecule,
                &shell_basis,
                coordination,
                coordination_derivatives,
                options.include_second_order_hubbard_cn_scaling,
                false,
            )?
            .0,
        );
    }
    electronic_state.charge_gamma3_shell = charge_gamma3_shell;
    electronic_state.charge_gamma3_shell_derivatives = charge_gamma3_shell_derivatives;
    electronic_state.charge_third_order_onsite_enabled = Some(include_third_order_onsite);
    if let Some((tau3, tau3_derivatives)) = charge_tau3 {
        electronic_state.charge_tau3 = Some(tau3);
        electronic_state.charge_tau3_derivatives = Some(tau3_derivatives);
    }
    electronic_state.charge_gamma4_shells = charge_gamma4_shells;
    electronic_state.charge_atom_derivatives = atomic_charge_derivative_components
        .as_deref()
        .map(|components| charge_component_derivatives_to_atom_axes(components, molecule.len()))
        .transpose()?;
    electronic_state.acp_projector_overlap = potential.acp_projector_overlap.clone();
    electronic_state.acp_projector_weights = acp_projector_weights;
    electronic_state.acp_projector_overlap_derivatives = acp_projector_overlap_derivatives;
    electronic_state.acp_projector_derivative_pieces = acp_projector_derivative_pieces;
    if let (Some(path), Some(base), derivs) = (
        crate::diagnostics::env_value("DIAG_DUMP_ACP_DERIVS"),
        electronic_state.acp_projector_overlap.as_ref(),
        electronic_state.acp_projector_overlap_derivatives.as_ref(),
    ) {
        let nrows = base.nrows();
        let ncols = base.ncols();
        let mut out = String::new();
        for j in 0..ncols {
            for i in 0..nrows {
                out.push_str(&format!("ACPBASE {} {:.12}\n", i + nrows * j, base[(i, j)]));
            }
        }
        if let Some(derivs) = derivs {
            for (comp, m) in derivs.iter().enumerate() {
                for j in 0..ncols {
                    for i in 0..nrows {
                        out.push_str(&format!(
                            "ACPDERIV {} {} {:.12}\n",
                            comp,
                            i + nrows * j,
                            m[(i, j)]
                        ));
                    }
                }
            }
        }
        if let Some(w) = electronic_state.acp_projector_weights.as_ref() {
            for (r, wv) in w.iter().enumerate() {
                out.push_str(&format!("ACPWEIGHT {} {:.12}\n", r, wv));
            }
        }
        for j in 0..scf.density.ncols() {
            for i in 0..scf.density.nrows() {
                out.push_str(&format!(
                    "ACPDENS {} {:.12}\n",
                    i + scf.density.nrows() * j,
                    scf.density[(i, j)]
                ));
            }
        }
        let _ = std::fs::write(path, out);
        eprintln!(
            "DIAG_DUMP_ACP_DERIVS wrote ACP projector overlap + derivs -> {path} (nrows={nrows} ncols={ncols})"
        );
    }
    if options.include_aes {
        let _scope = profiler::profile_scope("generated_scf.state.aes_multipoles");
        let mut aes_parameters = build_aes_multipole_parameters(molecule, &view)?;
        // V132 reference spec: fill the CN-dependent per-atom dipole-leg scale S_mu(A)
        // (the source of the AES VDP target-asymmetry). Uses the general g-xTB CN.
        aes_parameters.dipole_kernel_scale =
            aes_dipole_kernel_scale_from_cn(&aes_parameters.dipole_scales, coordination);
        // Reuse the SCF potential's moment-block cache (identical shells) instead
        // of rebuilding the full shell-pair integral set for the state assembly.
        potential.ensure_aes_moment_block_cache()?;
        let mut basis_response = crate::integrals::AesBasisResponse::default();
        let (multipoles, derivatives) = build_aes_atomic_multipoles_with_derivatives_capturing(
            &aes_parameters,
            molecule,
            &shell_basis,
            potential.aes_moment_block_cache.as_ref(),
            &scf.density,
            &atomic_charges,
            atomic_charge_derivative_components.as_deref(),
            coordination,
            coordination_derivatives,
            qvszp_basis_coordination_derivatives,
            options,
            options.include_derivative_buffers,
            Some(&mut basis_response),
        )?;
        if options.include_derivative_buffers && molecule.cell().is_none() {
            electronic_state.aes_basis_response = Some(basis_response);
        }
        if let Some(path) = crate::diagnostics::env_value("DIAG_DUMP_AES_MULT") {
            let mp = &multipoles;
            let mut out = String::new();
            for a in 0..mp.charges.len() {
                out.push_str(&format!("AQ {} {:.12}\n", a, mp.charges[a]));
                for k in 0..3 {
                    out.push_str(&format!("AD {} {} {:.12}\n", a, k, mp.dipoles[a][k]));
                }
                for r in 0..3 {
                    for c in 0..3 {
                        out.push_str(&format!(
                            "AT {} {} {} {:.12}\n",
                            a, r, c, mp.quadrupoles[a][r][c]
                        ));
                    }
                }
            }
            if let Some(derivs) = derivatives.as_ref() {
                for (comp, d) in derivs.iter().enumerate() {
                    for a in 0..d.charges.len() {
                        out.push_str(&format!("DAQ {} {} {:.12}\n", comp, a, d.charges[a]));
                        for k in 0..3 {
                            out.push_str(&format!(
                                "DAD {} {} {} {:.12}\n",
                                comp, a, k, d.dipoles[a][k]
                            ));
                        }
                        for r in 0..3 {
                            for c in 0..3 {
                                out.push_str(&format!(
                                    "DAT {} {} {} {} {:.12}\n",
                                    comp, a, r, c, d.quadrupoles[a][r][c]
                                ));
                            }
                        }
                    }
                }
            }
            let _ = std::fs::write(path, out);
            eprintln!("DIAG_DUMP_AES_MULT wrote AES multipoles + derivs -> {path}");
        }
        electronic_state.aes_atomic_multipoles = Some(multipoles);
        crate::diagnostics::rss_lap("cycle: AES multipoles + derivatives built");
        electronic_state.aes_atomic_multipole_derivatives = derivatives;
    }
    electronic_state.mfx_overlap = options
        .include_mfx
        .then(|| {
            build_mfx_overlap(
                &overlap,
                &view,
                &shell_basis,
                &ao_shell,
                options.include_mfx_legacy_overlap_scaling,
            )
        })
        .transpose()?;
    electronic_state.mfx_gamma = potential.mfx_gamma.clone();
    electronic_state.mfx_bocorr = potential.mfx_bocorr.clone();
    electronic_state.mfx_post_scale = if options.include_mfx
        && options.include_mfx_post_hadamard_scaling
        && !options.include_mfx_legacy_overlap_scaling
    {
        Some(build_mfx_post_hadamard_scale(
            &view,
            &shell_basis,
            &ao_shell,
        )?)
    } else {
        None
    };
    electronic_state.mfx_gamma_derivatives = mfx_gamma_derivatives;
    electronic_state.mfx_bocorr_derivatives = mfx_bocorr_derivatives;
    electronic_state.ofx_angular_momenta = ofx_angular_momenta;
    let final_ofx_dual_density = if options.include_ofx {
        let _scope = profiler::profile_scope("generated_scf.ofx_dual_density");
        Some(symmetric_dual_density(&scf.density, &overlap)?)
    } else {
        None
    };
    electronic_state.ofx_symv_work_vectors = {
        let _scope = profiler::profile_scope("generated_scf.ofx_work_vectors");
        final_ofx_dual_density
            .as_ref()
            .map(|pdual| ofx_symv_work_vectors(pdual, &overlap))
            .transpose()?
    };
    electronic_state.ofx_dual_density = final_ofx_dual_density;
    // Store the dynamic OFX coupling at the converged shell charges so the
    // post-SCF energy/gradient report matches the SCF potential path.
    // Preserve the charge-INdependent base alpha*onecx for the onsite vsh term
    // BEFORE ofx_lambda is replaced by/moved into the dynamic coupling below.
    let ofx_lambda = potential.ofx_lambda.clone();
    electronic_state.ofx_lambda_base = ofx_lambda.clone();
    electronic_state.ofx_lambda = match (&ofx_lambda, &ofx_kq) {
        (Some(base), Some(kq)) => Some(build_dynamic_ofx_lambda(
            base,
            kq,
            &ao_shell,
            &shell_charges,
        )),
        _ => ofx_lambda,
    };
    electronic_state.ofx_kq = ofx_kq;
    electronic_state.ofx_lambda_derivatives = ofx_lambda_derivatives;

    // design §12 (response caching and streaming (iv)) — the two derivative families that the DEFAULT route
    // never reads.
    //
    // `mfx_overlap_derivatives` and `ofx_dual_density_derivatives` are consumed
    // in exactly one place each: the SPLIT MFX and OFX legs of
    // `calculator::assembly`. When the state carries the full unified-exchange
    // input set — which the default `GeneratedScfOptions` always produces —
    // the assembly takes `kfock_unified_with_adjoint` instead, contracts
    // `overlap_derivatives` itself, and both families are written and dropped
    // unread. That is `2 × 3N·nao²` of peak residency (2 × 192 MiB at 126
    // atoms / nao 252) plus, for the OFX one, `2 × 3N` dense `nao³` products.
    //
    // The gate is `ElectronicState::uses_unified_exchange`, i.e. the assembly's
    // OWN route predicate, evaluated here only after every field it reads has
    // been stored. A state that would take the split route therefore still gets
    // both families, built by the same call in the same order — bit-identical
    // by construction.
    //
    // Skipping the MFX one additionally requires the non-legacy scaling, where
    // `scale_mfx_overlap_derivatives` is the identity: that keeps the split
    // leg's fallback onto `overlap_derivatives` exact rather than approximate.
    let unified_exchange = electronic_state.uses_unified_exchange();
    let skip_split_only_families = unified_exchange && !options.include_mfx_legacy_overlap_scaling;
    electronic_state.mfx_overlap_derivatives = options
        .include_mfx
        .then(|| {
            if options.include_derivative_buffers && !skip_split_only_families {
                scale_mfx_overlap_derivatives(
                    &overlap_derivatives,
                    &view,
                    &shell_basis,
                    &ao_shell,
                    options.include_mfx_legacy_overlap_scaling,
                )
            } else {
                Ok(Vec::new())
            }
        })
        .transpose()?;
    electronic_state.ofx_dual_density_derivatives =
        if options.include_ofx && options.include_derivative_buffers && !unified_exchange {
            Some(build_ofx_dual_density_derivatives(
                &scf.density,
                &overlap,
                &overlap_derivatives,
            )?)
        } else if options.include_ofx {
            Some(Vec::new())
        } else {
            None
        };
    // Every UNRESTRICTED state carries its spin moments, not only an open-shell
    // molecule: a `force_unrestricted` M_s = 0 determinant (the broken-symmetry
    // singlet of theory §28) minimized the spin-polarization energy in its SCF,
    // so the reported energy and gradient must contain it too. Gating this on
    // the multiplicity dropped `E_spin` from exactly those states — at two
    // separated H atoms the BS energy came out `2 E_spin(H)` below `2 E(H)`.
    if molecule.spin_multiplicity() != 1 || (alpha_density.is_some() && beta_density.is_some()) {
        if let (Some(alpha), Some(beta)) = (&alpha_density, &beta_density) {
            electronic_state.spin_moments = Some(build_spin_moments_from_densities(
                alpha,
                beta,
                &overlap,
                &ao_shell,
                shell_basis.len(),
            )?);
        } else {
            electronic_state.spin_moments =
                Some(build_open_shell_spin_moments(molecule, &shell_basis));
        }
        electronic_state.spin_coupling = spin_coupling;
        electronic_state.spin_moment_derivatives = if options.include_derivative_buffers {
            if let (Some(alpha), Some(beta)) = (&alpha_density, &beta_density) {
                Some(build_spin_moment_derivatives_from_densities(
                    alpha,
                    beta,
                    &overlap_derivatives,
                    &ao_shell,
                    shell_basis.len(),
                    molecule.len(),
                )?)
            } else {
                Some(vec![vec![[0.0; 3]; molecule.len()]; shell_basis.len()])
            }
        } else {
            None
        };
    }
    electronic_state.electric_field = options.electric_field;
    electronic_state.solvation = options.solvation.clone();
    electronic_state.dispersion = match d4_parameters {
        Some(d4srev_parameters) => Some(DispersionSpec::D4SRev(D4SRevBundle {
            parameters: d4srev_parameters,
            // Same plain erf CN (7.5, 40 bohr) as the D4 energy evaluation.
            cn_derivatives: Some(
                d4_erf_coordination_numbers(parameters, molecule, 7.5, 40.0)?.derivatives,
            ),
            frequencies: d4_frequencies,
            reference_tables: d4_reference_tables,
            dispersion_reference_tables: d4_dispersion_reference_tables,
            two_body_pairs: None,
            three_body_triples: None,
            model_update_options: options.include_d4.then(D4ModelUpdateOptions::default),
            scf_coordination_cache: None,
        })),
        None => None,
    };
    // design §12 (response caching and streaming (iv)): `∂S/∂R` is MOVED onto the state here, at the last
    // point in this function, rather than cloned onto it at the point it was
    // built. The local is what the MFX/OFX/spin-moment builders above read, and
    // `GeneratedScfState` no longer publishes a second copy of the family, so
    // exactly one `3N·nao²` buffer (23 MiB at 63 atoms / nao 126, 1.59 GiB at
    // 255 atoms / nao 510) now exists at any moment instead of two.
    crate::diagnostics::rss_lap("cycle: every family assigned to the state");
    electronic_state.overlap_derivatives = (!streamed_families).then_some(overlap_derivatives);
    electronic_state.derivative_families_streamed = streamed_families;
    electronic_state.cartesian_gradient_omitted = !options.include_derivative_buffers;

    let charge_trace = potential.charge_trace.clone();
    // design §12 (the scaling survey) (memory): MOVED into the result, not cloned — the clone
    // (the AES moment-block cache, every kernel, the ACP memo) coexisted with
    // the original until this function returned.
    let scc_potential = potential;

    Ok(GeneratedCycleData {
        electronic_state,
        scc_potential,
        scf,
        unrestricted_scf,
        overlap,
        scaled_overlap,
        ao_count: h0.nrows(),
        h0,
        shell_count: shell_basis.len(),
        shell_charges,
        atomic_charges,
        basis_qeff,
        basis_q_input: atom_charges_for_basis.to_vec(),
        basis_cn_input: qvszp_basis_coordination.to_vec(),
        charge_trace,
        shell_atoms,
        reference_shell_populations,
        first_order_mu: charge_first_order_mu,
        kpoint_bands,
        kpoint_bands_beta,
        coordination: CoordinationSnapshot {
            values: coordination.to_vec(),
            derivatives: coordination_derivatives.to_vec(),
            basis_values: qvszp_basis_coordination.to_vec(),
            basis_derivatives: qvszp_basis_coordination_derivatives.to_vec(),
        },
        scc_options: options.clone(),
    })
}

/// The FINITE-`B` branch of the generated SCF driver (design §8.1).
///
/// Called once, on the converged zero-field state, by the q-vSZP driver. When
/// [`GeneratedScfOptions::magnetic_field`] is `None` — every existing path —
/// this returns immediately and NOTHING about the run changes: no allocation,
/// no arithmetic, no reordering. That is what makes the branch safe to add,
/// and it is asserted by a bit-parity gate rather than argued.
///
/// When a field IS requested, the complex Hermitian SCF of
/// [`crate::magnetic::magnetic_field_scf`] runs on this state and its whole
/// result — the energy breakdown with the field's contribution
/// `E(B) − E(0)` named, `converged`, `residual`, the warning list, the
/// asserted Hermiticity defect and the Full-minus-Peierls diagnostic — is
/// attached to [`GeneratedScfState::magnetic_field`].
///
/// The finite-`B` solve does NOT overwrite the real state's density, energy or
/// orbitals: they are two different states of two different Hamiltonians, and a
/// caller that asks for `B` must see which one it is reading. An unconverged
/// finite-`B` solve is attached WITH `converged = false` and its warnings
/// (design §2.2), never dropped and never reported as converged.
///
/// # Errors
///
/// Propagates [`crate::magnetic::magnetic_field_scf`]'s typed refusals
/// verbatim — a periodic cell (the periodic magnetism stages), the H0 anisotropy under the full
/// operator-valued phase (molecular GIAO conventions) — so a caller that asks for something the
/// finite-`B` Hamiltonian cannot represent gets the named refusal instead of a
/// state whose `magnetic_field` is silently `None`.
/// The `(Nalpha, Nbeta)` split this SCF will actually run with.
///
/// [`unrestricted_electron_counts`] answers for the MOLECULE: multiplicity 1
/// is restricted and returns `None`. `force_unrestricted` overrides that for a
/// closed shell with an even electron count -- the UHF loop on the
/// broken-symmetry `M_s = 0` basin (`GeneratedScfOptions::force_unrestricted`,
/// refused at any other multiplicity by `support::validate_options`, at an
/// odd electron count HERE, and with a k-point grid by the k-point branch).
///
/// One function, because the routing decision and the counts written onto the
/// state must not be able to disagree: a state with alpha/beta orbitals and no
/// alpha/beta counts is refused by every consumer that refills occupations.
fn resolved_unrestricted_counts(
    electrons: usize,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<Option<(usize, usize)>> {
    if let Some(counts) = unrestricted_electron_counts(electrons, molecule.spin_multiplicity())? {
        return Ok(Some(counts));
    }
    if !(options.force_unrestricted && molecule.spin_multiplicity() == 1) {
        return Ok(None);
    }
    // `N_α = N_β = N/2` needs an even count. This used to fall through to
    // `None` — the RESTRICTED driver — so an odd forced request came back as
    // a restricted state under an unrestricted request, the one case in
    // which `force_unrestricted` did not decide the reference class
    // (`ReferenceClass`). The option's own documentation says it is refused.
    if !electrons.is_multiple_of(2) {
        return Err(GxtbError::InvalidInput(format!(
            "force_unrestricted runs the M_s = 0 UHF loop (N_alpha = N_beta = N/2) and needs an \
             even electron count; this multiplicity-1 request has {electrons}. State the \
             multiplicity of the open shell instead"
        )));
    }
    Ok(Some((electrons / 2, electrons / 2)))
}

pub(crate) fn attach_magnetic_field(
    state: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<()> {
    let Some(request) = options.magnetic_field.as_ref() else {
        return Ok(());
    };
    let run = crate::magnetic::magnetic_field_scf(state, options, request.field, &request.options)?;
    state.magnetic_field = Some(run);
    Ok(())
}
