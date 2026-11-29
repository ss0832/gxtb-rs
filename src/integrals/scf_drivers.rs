// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Restricted/unrestricted SCF driver loops and their diagnostics.

use super::*;

pub(crate) fn generated_fock_commutator_residual(
    fock: &Matrix,
    density: &Matrix,
    overlap: &Matrix,
) -> Result<Matrix> {
    let fps = fock.mul(density)?.mul(overlap)?;
    let spf = overlap.mul(density)?.mul(fock)?;
    // `fps.sub(&spf)` is `clone(fps)` then `add_scaled_assign(spf, -1)`; the
    // clone of a buffer that dies here was one more `nao²` (design §12 (the scaling survey)).
    let mut residual = fps;
    residual.add_scaled_assign(&spf, -1.0)?;
    Ok(residual)
}

pub(crate) fn apply_generated_level_shift_to_fock(
    fock: &mut Matrix,
    overlap: &Matrix,
    density: &Matrix,
    max_occupation: f64,
    level_shift: f64,
) -> Result<()> {
    if level_shift <= 0.0 {
        return Ok(());
    }
    let occupied_projector = overlap
        .mul(density)?
        .mul(overlap)?
        .scaled(1.0 / max_occupation);
    let mut virtual_projector = overlap.clone();
    virtual_projector.add_scaled_assign(&occupied_projector, -1.0)?;
    virtual_projector.symmetrize();
    fock.add_scaled_assign(&virtual_projector, level_shift)?;
    fock.symmetrize();
    Ok(())
}

fn apply_generated_iteration_shift(
    eigen: &crate::scf::GeneralizedEigenContext,
    fock: &mut Matrix,
    overlap: &Matrix,
    density: &Matrix,
    electrons: usize,
    degeneracy: usize,
    options: &ScfOptions,
) -> Result<()> {
    if options.level_shift <= 0.0 {
        return Ok(());
    }
    let k_t = options.resolved_electronic_kt();
    if k_t <= 0.0 {
        return apply_generated_level_shift_to_fock(
            fock, overlap, density, degeneracy as f64, options.level_shift,
        );
    }
    let canonical = match &options.dc {
        Some(solver) => solver
            .step_with_occupancy(fock, overlap, electrons as f64, degeneracy as f64)?
            .density,
        None => eigen.iteration_density(fock, electrons, degeneracy, k_t)?.0,
    };
    crate::scf::apply_thermal_level_shift_to_fock(
        fock, overlap, density, &canonical, degeneracy as f64, options.level_shift, k_t,
    )
}

fn generated_density_is_stationary(
    eigen: &crate::scf::GeneralizedEigenContext,
    fock: &Matrix,
    density: &Matrix,
    electrons: usize,
    degeneracy: usize,
    k_t: f64,
    tolerance: f64,
) -> Result<bool> {
    let (canonical, _) = eigen.iteration_density(fock, electrons, degeneracy, k_t)?;
    Ok(canonical.sub(density)?.max_abs() <= tolerance)
}

pub(crate) fn build_generated_fock_for_variables(
    input: &ScfInput,
    potential: &mut GeneratedSccPotential,
    density: &Matrix,
    variables: &GeneratedSccVariables,
) -> Result<(Matrix, f64)> {
    let breakdown =
        potential.nonlinear_energy_and_fock_inner_with_variables(density, variables, false)?;
    // `F = H_core + F_nl`, formed IN the nonlinear accumulator instead of in a
    // clone of `H_core` (design §12 (the scaling survey): one `nao²` less at the SCF peak). Each
    // element is `f + h` where the `H_core.clone() += F_nl` it replaces formed
    // `h + f`: IEEE-754 addition is commutative, so the two are the same word
    // for every pair of non-NaN operands (only the propagated NaN payload
    // could differ).
    let mut fock = breakdown.fock;
    if fock.nrows() != input.h_core.nrows() || fock.ncols() != input.h_core.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "matrix addition".to_string(),
            expected: format!("{}x{}", input.h_core.nrows(), input.h_core.ncols()),
            actual: format!("{}x{}", fock.nrows(), fock.ncols()),
        });
    }
    for (value, core) in fock.data_mut().iter_mut().zip(input.h_core.data()) {
        *value += *core;
    }
    fock.symmetrize();
    let h0_energy = density.trace_product(&input.h_core)?;
    Ok((fock, h0_energy + breakdown.energy))
}

pub(crate) fn summed_spin_density(alpha_density: &Matrix, beta_density: &Matrix) -> Result<Matrix> {
    let mut total_density = alpha_density.clone();
    total_density.add_assign(beta_density)?;
    Ok(total_density)
}

pub(crate) fn generated_pair_rms(alpha: &Matrix, beta: &Matrix) -> Result<f64> {
    let total_len = alpha.data().len() + beta.data().len();
    if total_len == 0 {
        return Ok(0.0);
    }
    let sum_sq = alpha.data().iter().map(|value| value * value).sum::<f64>()
        + beta.data().iter().map(|value| value * value).sum::<f64>();
    Ok((sum_sq / total_len as f64).sqrt())
}

pub(crate) fn combined_spin_matrix_vector(alpha: &Matrix, beta: &Matrix) -> Vec<f64> {
    let mut values = Vec::with_capacity(alpha.data().len() + beta.data().len());
    values.extend_from_slice(alpha.data());
    values.extend_from_slice(beta.data());
    values
}

pub(crate) fn split_combined_spin_matrix_vector(
    n: usize,
    values: Vec<f64>,
) -> Result<(Matrix, Matrix)> {
    let matrix_len = n * n;
    if values.len() != 2 * matrix_len {
        return Err(GxtbError::DimensionMismatch {
            context: "combined unrestricted Fock DIIS vector".to_string(),
            expected: format!("{} values", 2 * matrix_len),
            actual: format!("{} values", values.len()),
        });
    }
    let beta = values[matrix_len..].to_vec();
    let alpha = values[..matrix_len].to_vec();
    Ok((
        Matrix::from_vec(n, n, alpha)?,
        Matrix::from_vec(n, n, beta)?,
    ))
}

pub(crate) fn build_generated_unrestricted_focks_for_variables(
    input: &UnrestrictedScfInput,
    potential: &mut GeneratedSccPotential,
    alpha_density: &Matrix,
    beta_density: &Matrix,
    variables: &GeneratedSccVariables,
) -> Result<(Matrix, Matrix, f64)> {
    build_generated_unrestricted_focks_impl(
        input,
        potential,
        alpha_density,
        beta_density,
        variables,
        None,
    )
}

/// Core unrestricted Fock builder. `spin_magnetization`, when supplied, drives
/// the spin potential from that (mixed, self-consistent) shell magnetization
/// instead of the raw α/β densities — used by the Broyden variable-mixing SCF.
pub(crate) fn build_generated_unrestricted_focks_impl(
    input: &UnrestrictedScfInput,
    potential: &mut GeneratedSccPotential,
    alpha_density: &Matrix,
    beta_density: &Matrix,
    variables: &GeneratedSccVariables,
    spin_magnetization: Option<&[f64]>,
) -> Result<(Matrix, Matrix, f64)> {
    let total_density = summed_spin_density(alpha_density, beta_density)?;
    let mut alpha_fock = input.h_core.clone();
    let mut beta_fock = input.h_core.clone();
    let breakdown = potential.nonlinear_energy_and_fock_inner_with_variables(
        &total_density,
        variables,
        false,
    )?;
    alpha_fock.add_assign(&breakdown.fock)?;
    beta_fock.add_assign(&breakdown.fock)?;
    let mut energy = breakdown.energy;
    if let (Some(total_exchange), Some(alpha_exchange), Some(beta_exchange)) = (
        potential.unified_exchange_components(&total_density, &variables.shell_charges)?,
        potential.unified_exchange_components(alpha_density, &variables.shell_charges)?,
        potential.unified_exchange_components(beta_density, &variables.shell_charges)?,
    ) {
        // Diagnostic-only per-spin exchange scales (default 1.0 = no-op) to probe the
        // open-shell same-spin exchange convention against the reference implementation (UHF_STEP_FROM residual).
        let ka = crate::diagnostics::env_parse_or("DIAG_UHF_KA_SCALE", 1.0);
        let kb = crate::diagnostics::env_parse_or("DIAG_UHF_KB_SCALE", 1.0);
        energy += 2.0 * (alpha_exchange.energy + beta_exchange.energy) - total_exchange.energy;
        alpha_fock.add_scaled_assign(&total_exchange.direct_fock, -1.0)?;
        beta_fock.add_scaled_assign(&total_exchange.direct_fock, -1.0)?;
        alpha_fock.add_scaled_assign(&alpha_exchange.direct_fock, 2.0 * ka)?;
        beta_fock.add_scaled_assign(&beta_exchange.direct_fock, 2.0 * kb)?;

        let mut common_lambda_response = alpha_exchange.lambda_response_fock.clone();
        common_lambda_response.add_assign(&beta_exchange.lambda_response_fock)?;
        alpha_fock.add_scaled_assign(&total_exchange.lambda_response_fock, -1.0)?;
        beta_fock.add_scaled_assign(&total_exchange.lambda_response_fock, -1.0)?;
        alpha_fock.add_scaled_assign(&common_lambda_response, 2.0)?;
        beta_fock.add_scaled_assign(&common_lambda_response, 2.0)?;
    }
    let spin_result = match spin_magnetization {
        Some(magnetization) => potential.spin_fock_for_magnetization(magnetization)?,
        None => potential
            .spin_energy_and_fock(alpha_density, beta_density)?
            .map(|(spin_energy, spin_alpha_fock, spin_beta_fock, _)| {
                (spin_energy, spin_alpha_fock, spin_beta_fock)
            }),
    };
    if let Some((spin_energy, spin_alpha_fock, spin_beta_fock)) = spin_result {
        energy += spin_energy;
        alpha_fock.add_assign(&spin_alpha_fock)?;
        beta_fock.add_assign(&spin_beta_fock)?;
    }
    alpha_fock.symmetrize();
    beta_fock.symmetrize();
    let h0_energy = total_density.trace_product(&input.h_core)?;
    Ok((alpha_fock, beta_fock, h0_energy + energy))
}

/// `kt` is passed in rather than read from the environment here: the guess must
/// be filled at the SAME temperature as the SCF that follows it, and this
/// function has no `ScfOptions` of its own to resolve it from.
pub(crate) fn generated_unrestricted_spin_guess_densities(
    input: &UnrestrictedScfInput,
    potential: &mut GeneratedSccPotential,
    initial_variables: &GeneratedSccVariables,
    kt: f64,
) -> Result<(Matrix, Matrix)> {
    let n = input.h_core.nrows();
    let zero_density = Matrix::zeros(n, n);
    let (mut alpha_fock, mut beta_fock) =
        if crate::diagnostics::flag("DIAG_UHF_SPIN_GUESS_HCORE_ONLY") {
            (input.h_core.clone(), input.h_core.clone())
        } else {
            let (alpha_fock, beta_fock, _) = build_generated_unrestricted_focks_for_variables(
                input,
                potential,
                &zero_density,
                &zero_density,
                initial_variables,
            )?;
            (alpha_fock, beta_fock)
        };
    if let Some(coupling) = &potential.spin_coupling {
        let mut moments =
            if let Some(spec) = crate::diagnostics::env_value("DIAG_UHF_SPIN_GUESS_FORCE_SHELL") {
                build_forced_open_shell_spin_moments(&potential.molecule, &potential.shells, spec)
            } else {
                build_open_shell_spin_moments(&potential.molecule, &potential.shells)
            };
        if let Some(scale) = crate::diagnostics::env_value("DIAG_UHF_SPIN_GUESS_SCALE")
            && let Ok(scale) = scale.trim().parse::<f64>()
        {
            for moment in &mut moments {
                *moment *= scale;
            }
        }
        if crate::diagnostics::flag("DIAG_DUMP_UHF_SPIN_GUESS") {
            for (idx, (moment, shell)) in moments.iter().zip(potential.shells.iter()).enumerate() {
                eprintln!(
                    "RUST_SPIN_GUESS idx={idx} atom={} z={} l={} level={:.17e} refocc={:.17e} moment={:.17e}",
                    shell.atom_index,
                    shell.atomic_number,
                    shell.angular_momentum,
                    shell.h0_shell.level,
                    shell.reference_occupation,
                    moment
                );
            }
        }
        let spin =
            spin_energy_potential_gradient(&moments, coupling, potential.molecule.len(), None)?;
        add_shell_population_potential_to_ao(
            &mut alpha_fock,
            &potential.overlap,
            &potential.ao_shell,
            &spin.alpha_shell_potential,
        )?;
        add_shell_population_potential_to_ao(
            &mut beta_fock,
            &potential.overlap,
            &potential.ao_shell,
            &spin.beta_shell_potential,
        )?;
        alpha_fock.symmetrize();
        beta_fock.symmetrize();
    }
    let alpha_eigen = generalized_symmetric_eigen(&alpha_fock, &input.overlap)?;
    let beta_eigen = generalized_symmetric_eigen(&beta_fock, &input.overlap)?;
    if crate::diagnostics::flag("DIAG_DUMP_UHF_SPIN_GUESS_EIGS") {
        for (idx, value) in alpha_eigen.values.iter().enumerate() {
            eprintln!("RUST_SPIN_GUESS_EIG spin=a idx={idx} value={value:.17e}");
        }
        for (idx, value) in beta_eigen.values.iter().enumerate() {
            eprintln!("RUST_SPIN_GUESS_EIG spin=b idx={idx} value={value:.17e}");
        }
    }
    Ok((
        spin_density_from_orbitals_fermi(
            &alpha_eigen.vectors,
            &alpha_eigen.values,
            input.alpha_electrons as f64,
            kt,
        )?,
        spin_density_from_orbitals_fermi(
            &beta_eigen.vectors,
            &beta_eigen.values,
            input.beta_electrons as f64,
            kt,
        )?,
    ))
}

pub(crate) fn diagnostic_cycle_requested(env_name: &str, cycle: usize) -> bool {
    let Some(spec) = crate::diagnostics::env_value(env_name) else {
        return false;
    };
    let spec = spec.trim();
    if spec.eq_ignore_ascii_case("all") {
        return true;
    }
    spec.split(',').any(|item| {
        item.trim()
            .parse::<usize>()
            .is_ok_and(|requested| requested == cycle)
    })
}

pub(crate) fn diagnostic_exchange_term(name: &str) -> bool {
    matches!(
        name,
        "unified_kfock" | "mfx" | "bocorr" | "ofx" | "ofx_vsh_exchange"
    )
}

pub(crate) fn push_diagnostic_matrix(out: &mut String, tag: &str, matrix: &Matrix) {
    let nrow = matrix.nrows();
    for col in 0..matrix.ncols() {
        for row in 0..nrow {
            out.push_str(&format!(
                "{tag} {} {:.17e}\n",
                row + nrow * col,
                matrix[(row, col)]
            ));
        }
    }
}

pub(crate) fn dump_generated_scf_cycle_fock(
    cycle: usize,
    input: &ScfInput,
    potential: &mut GeneratedSccPotential,
    density: &Matrix,
    variables: &GeneratedSccVariables,
) -> Result<()> {
    if !diagnostic_cycle_requested("DIAG_DUMP_SCF_CYCLE_FOCK", cycle) {
        return Ok(());
    }

    let breakdown =
        potential.nonlinear_energy_and_fock_inner_with_variables(density, variables, true)?;
    let mut full = input.h_core.clone();
    full.add_assign(&breakdown.fock)?;

    let mut no_exchange = input.h_core.clone();
    let mut no_exchange_no_acp = input.h_core.clone();
    for term in &breakdown.terms {
        if !diagnostic_exchange_term(&term.name) {
            no_exchange.add_assign(&term.fock)?;
            if term.name != "acp" {
                no_exchange_no_acp.add_assign(&term.fock)?;
            }
        }
    }

    let path = crate::diagnostics::env_value("DIAG_DUMP_SCF_CYCLE_FOCK_FILE")
        .map(str::to_string)
        .unwrap_or_else(|| format!("debug_dumps/rust_scf_cycle{cycle}_fock.txt"));
    if let Some(parent) = std::path::Path::new(&path).parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|err| {
            GxtbError::InvalidInput(format!(
                "cannot create diagnostic directory {}: {err}",
                parent.display()
            ))
        })?;
    }

    let mut out = String::new();
    out.push_str(&format!(
        "RUST_CYCLE_FOCK cycle={cycle} energy={:.17e} aes_energy={:.17e}\n",
        breakdown.energy, breakdown.aes_energy
    ));
    for (idx, value) in variables.shell_charges.iter().enumerate() {
        out.push_str(&format!("RUST_QSH input {idx} {:.17e}\n", value));
    }
    for (idx, value) in variables.atomic_charges.iter().enumerate() {
        out.push_str(&format!("RUST_QAT input {idx} {:.17e}\n", value));
    }
    push_diagnostic_matrix(&mut out, "RUST_DENSITY", density);
    push_diagnostic_matrix(&mut out, "RUST_HCORE", &input.h_core);
    push_diagnostic_matrix(&mut out, "RUST_FULL_FOCK", &full);
    push_diagnostic_matrix(&mut out, "RUST_NO_EXCHANGE_FOCK", &no_exchange);
    push_diagnostic_matrix(
        &mut out,
        "RUST_NO_EXCHANGE_NO_ACP_FOCK",
        &no_exchange_no_acp,
    );
    for term in &breakdown.terms {
        for col in 0..term.fock.ncols() {
            for row in 0..term.fock.nrows() {
                out.push_str(&format!(
                    "RUST_TERM {} {} {:.17e}\n",
                    term.name,
                    row + term.fock.nrows() * col,
                    term.fock[(row, col)]
                ));
            }
        }
    }
    for term in &breakdown.shell_terms {
        for (shell, value) in term.shell_potential.iter().enumerate() {
            out.push_str(&format!(
                "RUST_SHELLTERM {} {} {:.17e}\n",
                term.name, shell, value
            ));
        }
        for col in 0..term.fock.ncols() {
            for row in 0..term.fock.nrows() {
                out.push_str(&format!(
                    "RUST_SHELLTERM_FOCK {} {} {:.17e}\n",
                    term.name,
                    row + term.fock.nrows() * col,
                    term.fock[(row, col)]
                ));
            }
        }
    }
    std::fs::write(&path, out).map_err(|err| {
        GxtbError::InvalidInput(format!("cannot write diagnostic fock dump {path}: {err}"))
    })?;
    eprintln!("RUST_CYCLE_FOCK_DUMP cycle={cycle} path={path}");
    Ok(())
}

pub(crate) fn run_generated_scc_variable_scf(
    input: &ScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    initial_variables: GeneratedSccVariables,
) -> Result<ScfResult> {
    let kt = options.resolved_electronic_kt();
    let eigen_context = crate::scf::GeneralizedEigenContext::new(&input.overlap)?;
    let mut density = match &input.initial_density {
        Some(initial) => initial.clone(),
        None if crate::diagnostics::flag("DIAG_H0_INITIAL_DENSITY") => {
            let eigen = generalized_symmetric_eigen(&input.h_core, &input.overlap)?;
            density_from_orbitals_fermi(
                &eigen.vectors,
                &eigen.values,
                input.electrons,
                options.resolved_electronic_kt(),
            )?
        }
        None => Matrix::zeros(input.h_core.nrows(), input.h_core.ncols()),
    };
    density.symmetrize();

    let shell_count = initial_variables.shell_charges.len();
    let atom_count = initial_variables.atomic_charges.len();
    let mut variables = initial_variables;
    let packed = variables.pack();
    let mut mixer = SccBroydenMixer::new(
        packed.len(),
        options.max_cycles.max(1),
        options.damping,
        packed,
    )?;
    let mut history = Vec::new();
    let mut previous_energy = None;

    for cycle in 1..=options.max_cycles {
        let _iteration_scope = crate::profiler::profile_scope("scf.iteration.generated");
        if cycle > 1 {
            let mixed = mixer.next()?;
            variables = GeneratedSccVariables::unpack(
                &mixed,
                shell_count,
                atom_count,
                &potential.shell_atoms,
            )?;
        }
        print_generated_scc_variables("input", cycle, &variables);

        let (fock, _) = build_generated_fock_for_variables(input, potential, &density, &variables)?;
        dump_generated_scf_cycle_fock(cycle, input, potential, &density, &variables)?;
        let residual = generated_fock_commutator_residual(&fock, &density, &input.overlap)?;
        let residual_rms = residual.rms();

        let mut diagonalization_fock = fock.clone();
        apply_generated_iteration_shift(
            &eigen_context,
            &mut diagonalization_fock,
            &input.overlap,
            &density,
            input.electrons,
            2,
            options,
        )?;
        let (mut next_density, _) = eigen_context.iteration_density(
            &diagonalization_fock, input.electrons, 2, kt,
        )?;
        next_density.symmetrize();
        let next_variables = potential.scc_variables_from_density(&next_density)?;
        print_generated_scc_variables("output", cycle, &next_variables);

        mixer.set(&variables.pack())?;
        mixer.diff(&next_variables.pack())?;
        let variable_rms = mixer.error();
        let density_delta = next_density.sub(&density)?.rms();
        let (_, energy) =
            build_generated_fock_for_variables(input, potential, &next_density, &next_variables)?;
        let energy_delta = previous_energy
            .map(|previous| f64::abs(energy - previous))
            .unwrap_or(f64::INFINITY);

        history.push(ScfCycleInfo {
            cycle,
            energy,
            energy_delta,
            density_rms: variable_rms,
            residual_rms,
        });
        if options.verbose {
            let (shell_rms, atom_rms, dipole_rms, quadrupole_rms) =
                generated_scc_variable_component_rms(&variables, &next_variables)?;
            eprintln!(
                "scf {:>4} energy={:>18.10e} dE={:>12.4e} dQ={:>12.4e} dP={:>12.4e} residual={:>12.4e} dQ_shell={:>12.4e} dQ_atom={:>12.4e} dQ_dip={:>12.4e} dQ_quad={:>12.4e}",
                cycle,
                energy,
                energy_delta,
                variable_rms,
                density_delta,
                residual_rms,
                shell_rms,
                atom_rms,
                dipole_rms,
                quadrupole_rms
            );
        }

        if energy_delta <= options.energy_tolerance
            && variable_rms <= options.density_tolerance
            && residual_rms <= options.residual_tolerance
        {
            let (final_fock, final_energy) = build_generated_fock_for_variables(
                input,
                potential,
                &next_density,
                &next_variables,
            )?;
            if kt <= 0.0 || generated_density_is_stationary(
                &eigen_context, &final_fock, &next_density, input.electrons, 2, kt,
                options.density_tolerance,
            )? {
                let final_eigen = eigen_context.eigen(&final_fock)?;
                return Ok(ScfResult {
                    energy_electronic: final_energy,
                    density: next_density,
                    fock: final_fock,
                    orbital_energies: final_eigen.values,
                    cycles: cycle,
                    converged: true,
                    history,
                    dc: None,
                });
            }
        }

        density = next_density;
        variables = next_variables;
        previous_energy = Some(energy);
    }

    let (final_fock, final_energy) =
        build_generated_fock_for_variables(input, potential, &density, &variables)?;
    let final_eigen = generalized_symmetric_eigen(&final_fock, &input.overlap)?;
    Ok(ScfResult {
        energy_electronic: final_energy,
        density,
        fock: final_fock,
        orbital_energies: final_eigen.values,
        cycles: options.max_cycles,
        converged: false,
        history,
        dc: None,
    })
}

/// Instantiate the non-legacy Fock accelerator for the RESOLVED mixer kind
/// (`None` = the historical Fock-difference-DIIS path). A direct-minimization
/// kind is not a Fock accelerator: the drivers hand it to
/// `direct_minimization` before they get here, and reaching this factory with
/// one is an error rather than a silent fallback to the legacy path.
pub(crate) fn make_fock_accelerator(
    kind: crate::accel::MixerKind,
    options: &ScfOptions,
) -> Result<Option<Box<dyn crate::accel::FockAccelerator>>> {
    Ok(match kind {
        crate::accel::MixerKind::Legacy => None,
        crate::accel::MixerKind::AdiisCdiis => Some(Box::new(crate::accel::AdiisCdiis::new(
            options.diis_size,
            options.diis_reset_factor,
        ))),
        crate::accel::MixerKind::Cdiis => {
            Some(Box::new(crate::accel::Cdiis::new(options.diis_size)))
        }
        crate::accel::MixerKind::Adiis => {
            Some(Box::new(crate::accel::Adiis::new(options.diis_size)))
        }
        crate::accel::MixerKind::Gdm
        | crate::accel::MixerKind::Soscf
        | crate::accel::MixerKind::AdiisCdiisSoscf
        | crate::accel::MixerKind::AdiisGdm => {
            return Err(GxtbError::InvalidInput(format!(
                "the direct-minimization mixer '{}' is not a Fock accelerator (a driver \
                 that does not delegate to direct_minimization received it)",
                kind.label()
            )));
        }
    })
}

/// The historical Fock-difference-DIIS mixing step (`MixerKind::Legacy`),
/// extracted verbatim from the restricted driver loop — the trajectory that
/// was verified digit-exact against the reference SCF table. Sets
/// `fock_mixer_error` for cycles > 1.
fn legacy_fock_mix_step(
    cycle: usize,
    target_fock: &Matrix,
    mixed_fock: Option<&Matrix>,
    fock_diis: &mut DensityDiisMixer,
    fock_mixer_error: &mut f64,
    options: &ScfOptions,
    n: usize,
) -> Result<Matrix> {
    if cycle == 1 {
        return Ok(target_fock.clone());
    }
    let current_fock = mixed_fock
        .ok_or_else(|| GxtbError::InvalidInput("missing previous mixed Fock".to_string()))?;
    let fock_residual = target_fock.sub(current_fock)?;
    *fock_mixer_error = fock_residual.rms();
    if crate::diagnostics::flag("DIAG_DUMP_FOCK_MIXER") {
        eprintln!(
            "RUST_FOCK_MIX cycle={cycle} q0={:.17e} dq0={:.17e} target0={:.17e} dF_rms={:.6e}",
            current_fock[(0, 0)],
            fock_residual[(0, 0)],
            target_fock[(0, 0)],
            *fock_mixer_error
        );
    }
    if cycle + 1 >= options.diis_start_cycle && options.diis_size > 1 {
        let mut diis_value = current_fock.clone();
        diis_value.add_assign(&fock_residual)?;
        fock_diis.push(diis_value.data().to_vec(), fock_residual.data().to_vec())?;
    }
    if cycle >= options.diis_start_cycle && options.diis_size > 1 {
        match fock_diis.extrapolate()? {
            Some(extrapolated) => Ok(Matrix::from_vec(n, n, extrapolated)?),
            None => {
                let mut simple = current_fock.clone();
                simple.add_scaled_assign(&fock_residual, options.damping)?;
                Ok(simple)
            }
        }
    } else {
        let mut simple = current_fock.clone();
        simple.add_scaled_assign(&fock_residual, options.damping)?;
        Ok(simple)
    }
}

pub(crate) fn run_generated_density_mixed_scf(
    input: &ScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    initial_variables: GeneratedSccVariables,
) -> Result<ScfResult> {
    let kt = options.resolved_electronic_kt();
    // The direct-minimization mixers (theory §29) are a different driver.
    let kind = options.mixer.unwrap_or(crate::accel::MixerKind::AdiisCdiis);
    if let Some(plan) = super::direct_minimization::direct_plan(kind) {
        return super::direct_minimization::run_generated_direct_minimization(
            input,
            potential,
            options,
            initial_variables,
            plan,
        );
    }
    let n = input.h_core.nrows();
    let mut density = match &input.initial_density {
        Some(initial) => initial.clone(),
        None if crate::diagnostics::flag("DIAG_H0_INITIAL_DENSITY") => {
            let eigen = generalized_symmetric_eigen(&input.h_core, &input.overlap)?;
            density_from_orbitals_fermi(
                &eigen.vectors,
                &eigen.values,
                input.electrons,
                options.resolved_electronic_kt(),
            )?
        }
        None => Matrix::zeros(n, n),
    };
    density.symmetrize();

    let mut variables = initial_variables;
    let mut fock_diis = DensityDiisMixer::new(options.diis_size);
    let mut mixed_fock: Option<Matrix> = None;
    let mut history = Vec::new();
    let mut previous_energy = None;
    // S is fixed across the SCF: factor it once (bit-identical to per-cycle
    // refactorization).
    let eigen_context = crate::scf::GeneralizedEigenContext::new(&input.overlap)?;
    // Cycle n's energy evaluation F(P_next, q_next) has EXACTLY the inputs of
    // cycle n+1's target build after the swap, and of the converged final
    // build — memoize the (Fock, energy) pair and build the potential once
    // per cycle instead of twice (plus once at convergence). Disabled when
    // the charge trace counts evaluations (its frame count is part of the
    // diagnostic contract) or via DIAG_NO_FOCK_MEMO.
    let memo_enabled =
        !potential.trace_charge_iterations && !crate::diagnostics::flag("DIAG_NO_FOCK_MEMO");
    let mut fock_memo: Option<(Matrix, f64)> = None;
    // Non-legacy mixers (the ADIIS→CDIIS hybrid default, pure CDIIS/ADIIS)
    // run through the accel module; Legacy keeps the historical
    // Fock-difference-DIIS code path bit-identical.
    let mut accelerator = make_fock_accelerator(
        options.mixer.unwrap_or(crate::accel::MixerKind::AdiisCdiis),
        options,
    )?;
    let mut last_dc_step: Option<crate::dc::DcStep> = None;

    for cycle in 1..=options.max_cycles {
        let _iteration_scope = crate::profiler::profile_scope("scf.iteration.generated");
        print_generated_scc_variables("input", cycle, &variables);

        let target_fock = match fock_memo.take() {
            Some((fock, _)) => fock,
            None => build_generated_fock_for_variables(input, potential, &density, &variables)?.0,
        };
        dump_generated_scf_cycle_fock(cycle, input, potential, &density, &variables)?;

        // Convergence metric shared by every mixer: the Fock-mixer residual
        // RMS sqrt(sum((F_target - F_mixed_prev)^2)/nao^2) — for Legacy this
        // is verified digit-exact against the reference SCF table's
        // per-cycle "density error".
        let mut fock_mixer_error = f64::INFINITY;
        let (next_mixed_fock, residual_rms) = if let Some(accelerator) = accelerator.as_mut() {
            // Accelerated path: the Roothaan commutator IS the mixer
            // residual (orthonormalized), so it is computed every cycle.
            let raw_commutator =
                generated_fock_commutator_residual(&target_fock, &density, &input.overlap)?;
            let residual_rms = raw_commutator.rms();
            let residual = eigen_context.orthonormalize(&raw_commutator)?;
            if cycle > 1 {
                let current_fock = mixed_fock.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput("missing previous mixed Fock".to_string())
                })?;
                fock_mixer_error = target_fock.sub(current_fock)?.rms();
            }
            let mixed = accelerator.advance(crate::accel::MixInput {
                fock: target_fock.data(),
                density: density.data(),
                residual: residual.data(),
            })?;
            let mut mixed = Matrix::from_vec(n, n, mixed)?;
            mixed.symmetrize();
            (mixed, residual_rms)
        } else {
            // The Roothaan commutator ||FPS - SPF|| is diagnostic on the
            // legacy path (the stop rule uses the Fock-mixer residual):
            // computed only when something consumes it (cycle 1 feeds the
            // STEP_FROM_RHO diagnostic; --scf-verbose prints it).
            let residual_rms = if cycle == 1 || options.verbose {
                generated_fock_commutator_residual(&target_fock, &density, &input.overlap)?.rms()
            } else {
                f64::NAN
            };
            let next_mixed_fock = legacy_fock_mix_step(
                cycle,
                &target_fock,
                mixed_fock.as_ref(),
                &mut fock_diis,
                &mut fock_mixer_error,
                options,
                n,
            )?;
            (next_mixed_fock, residual_rms)
        };
        if crate::diagnostics::flag("DIAG_DUMP_FOCK_MIXER") {
            eprintln!(
                "RUST_FOCK_NEXT cycle={cycle} q0={:.17e}",
                next_mixed_fock[(0, 0)]
            );
        }
        // design §12 (the scaling survey) (memory): the target Fock and the previous mixed Fock
        // have been read for the last time (the residual, the mixer, the
        // stop metric); holding them through the Fock build below kept two
        // more `nao²` at the SCF peak.
        drop(target_fock);
        drop(mixed_fock.take());

        let mut diagonalization_fock = next_mixed_fock.clone();
        apply_generated_iteration_shift(
            &eigen_context,
            &mut diagonalization_fock,
            &input.overlap,
            &density,
            input.electrons,
            2,
            options,
        )?;
        // Divide-and-conquer substitutes THIS step and nothing else: local
        // eigenproblems, one shared Fermi level, weighted reassembly. The Fock
        // build above and the stop rule below are production's, so the
        // single-subsystem limit is the same iteration rather than a parallel
        // one that happens to agree.
        let mut next_density;
        let mut dc_step = None;
        match options.dc.as_ref() {
            Some(solver) => {
                let step = solver.step(
                    &diagonalization_fock,
                    &input.overlap,
                    input.electrons as f64,
                )?;
                next_density = step.density.clone();
                dc_step = Some(step);
            }
            None => {
                (next_density, _) = eigen_context.iteration_density(
                    &diagonalization_fock, input.electrons, 2, kt,
                )?;
            }
        }
        drop(diagonalization_fock);
        next_density.symmetrize();
        if should_print_generated_scc_variables(cycle) {
            let target_variables = potential.scc_variables_from_density(&next_density)?;
            print_generated_scc_variables("target", cycle, &target_variables);
        }

        let density_delta = next_density.sub(&density)?.rms();
        // DIAG_DUMP_CYCLE_DENSITIES: append the per-cycle input/output densities
        // for offline comparison against a reference mixer trace.
        if crate::diagnostics::flag("DIAG_DUMP_CYCLE_DENSITIES") {
            use std::io::Write as _;
            if let Ok(mut fh) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open("debug_dumps/rust_cycle_densities.txt")
            {
                for (tag, m) in [("in", &density), ("out", &next_density)] {
                    for j in 0..m.ncols() {
                        for i in 0..m.nrows() {
                            let _ = writeln!(
                                fh,
                                "CD {cycle} {tag} {} {:.12e}",
                                i + m.nrows() * j,
                                m[(i, j)]
                            );
                        }
                    }
                }
            }
        }
        let next_variables = potential.scc_variables_from_density(&next_density)?;
        print_generated_scc_variables("output", cycle, &next_variables);
        let (next_fock, energy) =
            build_generated_fock_for_variables(input, potential, &next_density, &next_variables)?;
        let energy_delta = previous_energy
            .map(|previous| f64::abs(energy - previous))
            .unwrap_or(f64::INFINITY);
        let candidate = energy_delta <= options.energy_tolerance
            && fock_mixer_error <= options.density_tolerance;
        let consistent = !candidate || kt <= 0.0 || dc_step.is_some()
            || generated_density_is_stationary(
                &eigen_context, &next_fock, &next_density, input.electrons, 2, kt,
                options.density_tolerance,
            )?;
        if memo_enabled {
            fock_memo = Some((next_fock, energy));
        }

        history.push(ScfCycleInfo {
            cycle,
            energy,
            energy_delta,
            density_rms: density_delta,
            residual_rms,
        });
        if options.verbose {
            let (shell_rms, atom_rms, dipole_rms, quadrupole_rms) =
                generated_scc_variable_component_rms(&variables, &next_variables)?;
            eprintln!(
                "scf {:>4} energy={:>18.10e} dE={:>12.4e} dP={:>12.4e} residual={:>12.4e} dQ_shell={:>12.4e} dQ_atom={:>12.4e} dQ_dip={:>12.4e} dQ_quad={:>12.4e}",
                cycle,
                energy,
                energy_delta,
                density_delta,
                residual_rms,
                shell_rms,
                atom_rms,
                dipole_rms,
                quadrupole_rms
            );
        }

        // Reference stop rule: energy delta AND the Fock-mixer residual RMS
        // (verified digit-exact against the reference per-cycle density
        // error). A thermal candidate must also have the unshifted filling.
        if candidate && consistent {
            // The final build's inputs are exactly (next_density,
            // next_variables) — the memoized pair from just above.
            let (final_fock, final_energy) = match fock_memo.take() {
                Some(pair) => pair,
                None => build_generated_fock_for_variables(
                    input,
                    potential,
                    &next_density,
                    &next_variables,
                )?,
            };
            // Under DC the pooled subsystem spectra ARE the spectrum; running a
            // global eigensolve here purely to fill `orbital_energies` would
            // put back the O(N³) step the whole method removed.
            let (orbital_energies, dc) = match dc_step {
                Some(step) => (
                    step.pooled_orbital_energies,
                    Some(crate::scf::DcScfOutputs {
                        energy_weighted_density: step.energy_weighted_density,
                        fermi_level: step.fermi_level,
                        entropy_term: step.entropy_term,
                        subsystem_count: options
                            .dc
                            .as_ref()
                            .map_or(0, |solver| solver.subsystem_count()),
                    }),
                ),
                None => (eigen_context.eigen(&final_fock)?.values, None),
            };
            return Ok(ScfResult {
                energy_electronic: final_energy,
                density: next_density,
                fock: final_fock,
                orbital_energies,
                cycles: cycle,
                converged: true,
                history,
                dc,
            });
        }

        // Kept for the non-converged exit below, where it pairs with `density`.
        last_dc_step = dc_step;
        density = next_density;
        variables = next_variables;
        mixed_fock = Some(next_mixed_fock);
        previous_energy = Some(energy);
    }

    let (final_fock, final_energy) = match fock_memo.take() {
        Some(pair) => pair,
        None => build_generated_fock_for_variables(input, potential, &density, &variables)?,
    };
    let (orbital_energies, dc) = match last_dc_step {
        Some(step) => (
            step.pooled_orbital_energies,
            Some(crate::scf::DcScfOutputs {
                energy_weighted_density: step.energy_weighted_density,
                fermi_level: step.fermi_level,
                entropy_term: step.entropy_term,
                subsystem_count: options
                    .dc
                    .as_ref()
                    .map_or(0, |solver| solver.subsystem_count()),
            }),
        ),
        None => (eigen_context.eigen(&final_fock)?.values, None),
    };
    Ok(ScfResult {
        energy_electronic: final_energy,
        density,
        fock: final_fock,
        orbital_energies,
        cycles: options.max_cycles,
        converged: false,
        history,
        dc,
    })
}

pub(crate) fn run_generated_unrestricted_fock_mixed_scf(
    input: &UnrestrictedScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    initial_variables: GeneratedSccVariables,
) -> Result<UnrestrictedScfResult> {
    // The direct-minimization mixers (theory §29) are a different driver.
    let kind = options.mixer.unwrap_or(crate::accel::MixerKind::Legacy);
    if let Some(plan) = super::direct_minimization::direct_plan(kind) {
        return super::direct_minimization::run_generated_unrestricted_direct_minimization(
            input,
            potential,
            options,
            initial_variables,
            plan,
        );
    }
    let n = input.h_core.nrows();
    let (mut alpha_density, mut beta_density) =
        match (&input.initial_alpha_density, &input.initial_beta_density) {
            (Some(alpha), Some(beta)) => (alpha.clone(), beta.clone()),
            (None, None) if crate::diagnostics::flag("DIAG_H0_INITIAL_DENSITY") => {
                let eigen = generalized_symmetric_eigen(&input.h_core, &input.overlap)?;
                let kt = options.resolved_electronic_kt();
                (
                    spin_density_from_orbitals_fermi(
                        &eigen.vectors,
                        &eigen.values,
                        input.alpha_electrons as f64,
                        kt,
                    )?,
                    spin_density_from_orbitals_fermi(
                        &eigen.vectors,
                        &eigen.values,
                        input.beta_electrons as f64,
                        kt,
                    )?,
                )
            }
            (None, None) if crate::diagnostics::flag("DIAG_UHF_LEGACY_SPIN_GUESS") => {
                generated_unrestricted_spin_guess_densities(
                    input,
                    potential,
                    &initial_variables,
                    options.resolved_electronic_kt(),
                )?
            }
            // Reference tblite starts UHF with zero density/magnetization and
            // performs the first alpha/beta filling inside the SCF iterator.
            (None, None) => (Matrix::zeros(n, n), Matrix::zeros(n, n)),
            _ => {
                return Err(GxtbError::InvalidInput(
                    "unrestricted SCF requires both or neither initial spin density".to_string(),
                ));
            }
        };
    alpha_density.symmetrize();
    beta_density.symmetrize();

    let mut variables = initial_variables;
    let mut fock_diis = DensityDiisMixer::new(options.diis_size);
    let mut mixed_alpha_fock: Option<Matrix> = None;
    let mut mixed_beta_fock: Option<Matrix> = None;
    let mut history = Vec::new();
    let mut previous_energy = None;
    // See the restricted driver: one S factorization per SCF and one
    // potential build per cycle (both bit-identical rearrangements).
    let eigen_context = crate::scf::GeneralizedEigenContext::new(&input.overlap)?;
    let memo_enabled =
        !potential.trace_charge_iterations && !crate::diagnostics::flag("DIAG_NO_FOCK_MEMO");
    let mut fock_memo: Option<(Matrix, Matrix, f64)> = None;
    // Open-shell auto default = Legacy: on transition-metal systems the
    // hybrid can settle a different (often lower-energy, non-reference) SCF
    // basin — measured 0.126 Eh on cobaltocene — so the reference-validated
    // trajectory stays the default until explicitly overridden.
    let mut accelerator = make_fock_accelerator(
        options.mixer.unwrap_or(crate::accel::MixerKind::Legacy),
        options,
    )?;
    let mut last_dc_spin_steps: Option<(crate::dc::DcStep, crate::dc::DcStep)> = None;

    for cycle in 1..=options.max_cycles {
        let _iteration_scope = crate::profiler::profile_scope("scf.iteration.generated");
        print_generated_scc_variables("input", cycle, &variables);
        if diagnostic_cycle_requested("DIAG_PRINT_UHF_MAG", cycle) {
            let magnetization = potential.shell_magnetization(&alpha_density, &beta_density)?;
            for (idx, value) in magnetization.iter().enumerate() {
                eprintln!("RUST_MAG label=input cycle={cycle} idx={idx} value={value:.17e}");
            }
        }

        let (target_alpha_fock, target_beta_fock) = match fock_memo.take() {
            Some((alpha, beta, _)) => (alpha, beta),
            None => {
                let (alpha, beta, _) = build_generated_unrestricted_focks_for_variables(
                    input,
                    potential,
                    &alpha_density,
                    &beta_density,
                    &variables,
                )?;
                (alpha, beta)
            }
        };

        // Combined alpha+beta Fock-mixer residual RMS: the stop metric shared
        // by every mixer (Legacy: reference-validated).
        let mut fock_mixer_error = f64::INFINITY;
        let (next_mixed_alpha_fock, next_mixed_beta_fock, residual_rms) = if let Some(accelerator) =
            accelerator.as_mut()
        {
            let alpha_raw = generated_fock_commutator_residual(
                &target_alpha_fock,
                &alpha_density,
                &input.overlap,
            )?;
            let beta_raw = generated_fock_commutator_residual(
                &target_beta_fock,
                &beta_density,
                &input.overlap,
            )?;
            let residual_rms = generated_pair_rms(&alpha_raw, &beta_raw)?;
            let alpha_residual = eigen_context.orthonormalize(&alpha_raw)?;
            let beta_residual = eigen_context.orthonormalize(&beta_raw)?;
            if cycle > 1 {
                let current_alpha = mixed_alpha_fock.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput("missing previous mixed alpha Fock".to_string())
                })?;
                let current_beta = mixed_beta_fock.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput("missing previous mixed beta Fock".to_string())
                })?;
                fock_mixer_error = generated_pair_rms(
                    &target_alpha_fock.sub(current_alpha)?,
                    &target_beta_fock.sub(current_beta)?,
                )?;
            }
            let mixed = accelerator.advance(crate::accel::MixInput {
                fock: &combined_spin_matrix_vector(&target_alpha_fock, &target_beta_fock),
                density: &combined_spin_matrix_vector(&alpha_density, &beta_density),
                residual: &combined_spin_matrix_vector(&alpha_residual, &beta_residual),
            })?;
            let (mut alpha, mut beta) = split_combined_spin_matrix_vector(n, mixed)?;
            alpha.symmetrize();
            beta.symmetrize();
            (alpha, beta, residual_rms)
        } else {
            let residual_rms = if cycle == 1 || options.verbose {
                let alpha_residual = generated_fock_commutator_residual(
                    &target_alpha_fock,
                    &alpha_density,
                    &input.overlap,
                )?;
                let beta_residual = generated_fock_commutator_residual(
                    &target_beta_fock,
                    &beta_density,
                    &input.overlap,
                )?;
                generated_pair_rms(&alpha_residual, &beta_residual)?
            } else {
                f64::NAN
            };
            let (alpha, beta) = if cycle == 1 {
                (target_alpha_fock.clone(), target_beta_fock.clone())
            } else {
                let current_alpha_fock = mixed_alpha_fock.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput("missing previous mixed alpha Fock".to_string())
                })?;
                let current_beta_fock = mixed_beta_fock.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput("missing previous mixed beta Fock".to_string())
                })?;
                let alpha_fock_residual = target_alpha_fock.sub(current_alpha_fock)?;
                let beta_fock_residual = target_beta_fock.sub(current_beta_fock)?;
                fock_mixer_error = generated_pair_rms(&alpha_fock_residual, &beta_fock_residual)?;
                if crate::diagnostics::flag("DIAG_DUMP_FOCK_MIXER") {
                    eprintln!(
                        "RUST_UHF_FOCK_MIX cycle={cycle} a00={:.17e} da00={:.17e} b00={:.17e} db00={:.17e}",
                        current_alpha_fock[(0, 0)],
                        alpha_fock_residual[(0, 0)],
                        current_beta_fock[(0, 0)],
                        beta_fock_residual[(0, 0)]
                    );
                }
                if cycle + 1 >= options.diis_start_cycle && options.diis_size > 1 {
                    let mut diis_alpha_fock = current_alpha_fock.clone();
                    diis_alpha_fock.add_assign(&alpha_fock_residual)?;
                    let mut diis_beta_fock = current_beta_fock.clone();
                    diis_beta_fock.add_assign(&beta_fock_residual)?;
                    fock_diis.push(
                        combined_spin_matrix_vector(&diis_alpha_fock, &diis_beta_fock),
                        combined_spin_matrix_vector(&alpha_fock_residual, &beta_fock_residual),
                    )?;
                }
                if cycle >= options.diis_start_cycle && options.diis_size > 1 {
                    match fock_diis.extrapolate()? {
                        Some(extrapolated) => {
                            let (mut alpha, mut beta) =
                                split_combined_spin_matrix_vector(n, extrapolated)?;
                            alpha.symmetrize();
                            beta.symmetrize();
                            (alpha, beta)
                        }
                        None => {
                            let mut alpha = current_alpha_fock.clone();
                            alpha.add_scaled_assign(&alpha_fock_residual, options.damping)?;
                            let mut beta = current_beta_fock.clone();
                            beta.add_scaled_assign(&beta_fock_residual, options.damping)?;
                            (alpha, beta)
                        }
                    }
                } else {
                    let mut alpha = current_alpha_fock.clone();
                    alpha.add_scaled_assign(&alpha_fock_residual, options.damping)?;
                    let mut beta = current_beta_fock.clone();
                    beta.add_scaled_assign(&beta_fock_residual, options.damping)?;
                    (alpha, beta)
                }
            };
            (alpha, beta, residual_rms)
        };
        if crate::diagnostics::flag("DIAG_DUMP_FOCK_MIXER") {
            eprintln!(
                "RUST_UHF_FOCK_NEXT cycle={cycle} a00={:.17e} b00={:.17e}",
                next_mixed_alpha_fock[(0, 0)],
                next_mixed_beta_fock[(0, 0)]
            );
        }

        let mut diagonalization_alpha_fock = next_mixed_alpha_fock.clone();
        apply_generated_iteration_shift(
            &eigen_context,
            &mut diagonalization_alpha_fock,
            &input.overlap,
            &alpha_density,
            input.alpha_electrons,
            1,
            options,
        )?;
        let mut diagonalization_beta_fock = next_mixed_beta_fock.clone();
        apply_generated_iteration_shift(
            &eigen_context,
            &mut diagonalization_beta_fock,
            &input.overlap,
            &beta_density,
            input.beta_electrons,
            1,
            options,
        )?;
        let kt = options.resolved_electronic_kt();
        // Divide-and-conquer, per spin. The two channels are filled
        // INDEPENDENTLY — each gets its own chemical potential from its own
        // electron count — exactly as they are molecularly. Sharing one level
        // across both would fix the magnetization at whatever the level implied
        // and quietly turn an unrestricted calculation into a constrained one.
        let mut next_alpha_density;
        let mut next_beta_density;
        match options.dc.as_ref() {
            Some(solver) => {
                let alpha_step = solver.step_with_occupancy(
                    &diagonalization_alpha_fock,
                    &input.overlap,
                    input.alpha_electrons as f64,
                    1.0,
                )?;
                let beta_step = solver.step_with_occupancy(
                    &diagonalization_beta_fock,
                    &input.overlap,
                    input.beta_electrons as f64,
                    1.0,
                )?;
                next_alpha_density = alpha_step.density.clone();
                next_beta_density = beta_step.density.clone();
                last_dc_spin_steps = Some((alpha_step, beta_step));
            }
            None => {
                (next_alpha_density, next_beta_density) = spin_iteration_densities(
                    &eigen_context, &diagonalization_alpha_fock, &diagonalization_beta_fock,
                    input, kt, cycle,
                )?;
            }
        }
        next_alpha_density.symmetrize();
        next_beta_density.symmetrize();
        if should_print_generated_scc_variables(cycle) {
            let target_total_density =
                summed_spin_density(&next_alpha_density, &next_beta_density)?;
            let target_variables = potential.scc_variables_from_density(&target_total_density)?;
            print_generated_scc_variables("target", cycle, &target_variables);
        }

        let density_delta = generated_pair_rms(
            &next_alpha_density.sub(&alpha_density)?,
            &next_beta_density.sub(&beta_density)?,
        )?;
        let next_total_density = summed_spin_density(&next_alpha_density, &next_beta_density)?;
        let next_variables = potential.scc_variables_from_density(&next_total_density)?;
        print_generated_scc_variables("output", cycle, &next_variables);
        let (next_alpha_fock, next_beta_fock, energy) =
            build_generated_unrestricted_focks_for_variables(
                input,
                potential,
                &next_alpha_density,
                &next_beta_density,
                &next_variables,
            )?;
        let energy_delta = previous_energy
            .map(|previous| f64::abs(energy - previous))
            .unwrap_or(f64::INFINITY);
        let candidate = energy_delta <= options.energy_tolerance
            && fock_mixer_error <= options.density_tolerance;
        // A nearly stationary mixed Fock can still have the wrong occupied
        // subspace. Test the density of the physical Fock at the candidate,
        // using the same overlap, spin electron counts, and temperature.
        let mut consistent = true;
        if candidate && last_dc_spin_steps.is_none() {
            for (fock, density, electrons) in [
                (&next_alpha_fock, &next_alpha_density, input.alpha_electrons),
                (&next_beta_fock, &next_beta_density, input.beta_electrons),
            ] {
                if !generated_density_is_stationary(
                    &eigen_context, fock, density, electrons, 1, kt, options.density_tolerance,
                )? {
                    consistent = false;
                    break;
                }
            }
            // Continue with the selected mixer after an inconsistent
            // candidate. Changing the mixer here can change the occupied
            // solution, even when the original trajectory converges later.
        }
        if memo_enabled {
            fock_memo = Some((next_alpha_fock, next_beta_fock, energy));
        }

        history.push(ScfCycleInfo {
            cycle,
            energy,
            energy_delta,
            density_rms: density_delta,
            residual_rms,
        });
        if options.verbose {
            let (shell_rms, atom_rms, dipole_rms, quadrupole_rms) =
                generated_scc_variable_component_rms(&variables, &next_variables)?;
            eprintln!(
                "uhf {:>4} energy={:>18.10e} dE={:>12.4e} dP={:>12.4e} residual={:>12.4e} dQ_shell={:>12.4e} dQ_atom={:>12.4e} dQ_dip={:>12.4e} dQ_quad={:>12.4e}",
                cycle,
                energy,
                energy_delta,
                density_delta,
                residual_rms,
                shell_rms,
                atom_rms,
                dipole_rms,
                quadrupole_rms
            );
        }

        if candidate && consistent {
            return finalize_generated_unrestricted_result_with(
                input,
                potential,
                next_alpha_density,
                next_beta_density,
                &next_variables,
                cycle,
                true,
                history,
                Some(&eigen_context),
                fock_memo.take(),
                last_dc_spin_steps,
            );
        }

        alpha_density = next_alpha_density;
        beta_density = next_beta_density;
        variables = next_variables;
        mixed_alpha_fock = Some(next_mixed_alpha_fock);
        mixed_beta_fock = Some(next_mixed_beta_fock);
        previous_energy = Some(energy);
    }

    finalize_generated_unrestricted_result_with(
        input,
        potential,
        alpha_density,
        beta_density,
        &variables,
        options.max_cycles,
        false,
        history,
        Some(&eigen_context),
        fock_memo.take(),
        last_dc_spin_steps,
    )
}

/// Unrestricted SCF that mixes the self-consistent SCC quantities (shell charges,
/// atomic dipoles, atomic quadrupoles) with a modified Broyden scheme, matching
/// the reference tblite iterator (`next_scf` + `broyden` mixer, damping 0.4) which
/// mixes exactly these quantities (`get_mixer_dimension`: charge+dipole+quadrupole)
/// rather than the Fock matrix. For open-shell transition-metal complexes with
/// several nearly self-consistent density basins, the mixed-quantity trajectory is
/// what selects the same basin as the reference implementation; the Fock-DIIS path can settle in a
/// different (often lower-energy but non-reference) basin. The spin/exchange enter
/// through the per-cycle α/β densities (rebuilt by diagonalization each cycle, as
/// the reference density is), while the coulomb/AES potential comes from the mixed
/// total quantities.
/// Build the final Fock pair/eigenvalues for a converged (or exhausted)
/// unrestricted SCF state and assemble the result struct. Shared by the
/// Fock-mixing and SCC-variable-mixing unrestricted drivers.
pub(crate) fn finalize_generated_unrestricted_result(
    input: &UnrestrictedScfInput,
    potential: &mut GeneratedSccPotential,
    alpha_density: Matrix,
    beta_density: Matrix,
    variables: &GeneratedSccVariables,
    cycles: usize,
    converged: bool,
    history: Vec<ScfCycleInfo>,
) -> Result<UnrestrictedScfResult> {
    finalize_generated_unrestricted_result_with(
        input,
        potential,
        alpha_density,
        beta_density,
        variables,
        cycles,
        converged,
        history,
        None,
        None,
        None,
    )
}

/// [`finalize_generated_unrestricted_result`] with an optional cached
/// eigenproblem context and an optional precomputed `(F_a, F_b, E)` triple
/// (the Fock-mixed driver's per-cycle memo — its inputs are exactly the
/// final densities/variables, so reuse skips the duplicate build).
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_generated_unrestricted_result_with(
    input: &UnrestrictedScfInput,
    potential: &mut GeneratedSccPotential,
    alpha_density: Matrix,
    beta_density: Matrix,
    variables: &GeneratedSccVariables,
    cycles: usize,
    converged: bool,
    history: Vec<ScfCycleInfo>,
    eigen_context: Option<&crate::scf::GeneralizedEigenContext>,
    precomputed_focks: Option<(Matrix, Matrix, f64)>,
    dc_steps: Option<(crate::dc::DcStep, crate::dc::DcStep)>,
) -> Result<UnrestrictedScfResult> {
    let (final_alpha_fock, final_beta_fock, final_energy) = match precomputed_focks {
        Some(triple) => triple,
        None => build_generated_unrestricted_focks_for_variables(
            input,
            potential,
            &alpha_density,
            &beta_density,
            variables,
        )?,
    };
    // Under DC the pooled subsystem spectra ARE the spectrum, and `W` is the
    // sum of the two channels' weighted assemblies. Running two global
    // eigensolves here purely to fill `orbital_energies_*` would put back the
    // O(N³) step the method removed, and rebuilding `W` from the DC Focks would
    // give the energy-weighted density of a state that was never computed.
    let (alpha_energies, beta_energies, dc) = match dc_steps {
        Some((alpha_step, beta_step)) => {
            let mut weighted = alpha_step.energy_weighted_density;
            weighted.add_assign(&beta_step.energy_weighted_density)?;
            (
                alpha_step.pooled_orbital_energies,
                beta_step.pooled_orbital_energies,
                Some(crate::scf::DcScfOutputs {
                    energy_weighted_density: weighted,
                    // The two spins have their OWN chemical potentials; the
                    // reported one is alpha's, and beta's differs whenever the
                    // system is polarized. Reporting a single number that is
                    // only half true is worse than reporting the pair, so the
                    // field is documented as alpha's rather than as "the"
                    // Fermi level.
                    fermi_level: alpha_step.fermi_level,
                    entropy_term: alpha_step.entropy_term + beta_step.entropy_term,
                    subsystem_count: 0,
                }),
            )
        }
        None => {
            let (alpha_eigen, beta_eigen) = match eigen_context {
                Some(context) => (
                    context.eigen(&final_alpha_fock)?,
                    context.eigen(&final_beta_fock)?,
                ),
                None => (
                    generalized_symmetric_eigen(&final_alpha_fock, &input.overlap)?,
                    generalized_symmetric_eigen(&final_beta_fock, &input.overlap)?,
                ),
            };
            (alpha_eigen.values, beta_eigen.values, None)
        }
    };
    let total_density = summed_spin_density(&alpha_density, &beta_density)?;
    Ok(UnrestrictedScfResult {
        energy_electronic: final_energy,
        alpha_density,
        beta_density,
        density: total_density,
        alpha_fock: final_alpha_fock,
        beta_fock: final_beta_fock,
        orbital_energies_alpha: alpha_energies,
        orbital_energies_beta: beta_energies,
        cycles,
        converged,
        history,
        dc,
    })
}

fn spin_iteration_densities(
    eigen: &crate::scf::GeneralizedEigenContext,
    alpha_fock: &Matrix,
    beta_fock: &Matrix,
    input: &UnrestrictedScfInput,
    kt: f64,
    cycle: usize,
) -> Result<(Matrix, Matrix)> {
    let (alpha, alpha_values) =
        eigen.iteration_density(alpha_fock, input.alpha_electrons, 1, kt)?;
    let (beta, beta_values) = eigen.iteration_density(beta_fock, input.beta_electrons, 1, kt)?;
    if diagnostic_cycle_requested("DIAG_PRINT_UHF_EIGS", cycle) {
        for (spin, values) in [("a", alpha_values), ("b", beta_values)] {
            for (idx, value) in values.iter().enumerate() {
                eprintln!("RUST_EIG cycle={cycle} spin={spin} idx={idx} value={value:.12e}");
            }
        }
    }
    Ok((alpha, beta))
}

pub(crate) fn run_generated_unrestricted_scc_variable_scf(
    input: &UnrestrictedScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
) -> Result<UnrestrictedScfResult> {
    let kt = options.resolved_electronic_kt();
    let eigen_context = crate::scf::GeneralizedEigenContext::new(&input.overlap)?;
    // Reference trajectory (tblite xtb singlepoint): the wavefunction starts from
    // the sad guess (qat = charge/nat, qsh partitioned by reference occupation,
    // dpat = qpat = 0) with a literal zero density, so the first Fock is the bare
    // H0 (all density- and charge-dependent potentials vanish). Any other seed
    // walks a different trajectory and can settle in a different SCC basin.
    let (mut alpha_density, mut beta_density) =
        match (&input.initial_alpha_density, &input.initial_beta_density) {
            (Some(alpha), Some(beta)) => (alpha.clone(), beta.clone()),
            (None, None) => {
                let n = input.h_core.nrows();
                (Matrix::zeros(n, n), Matrix::zeros(n, n))
            }
            _ => {
                return Err(GxtbError::InvalidInput(
                    "unrestricted SCF requires both or neither initial spin density".to_string(),
                ));
            }
        };
    alpha_density.symmetrize();
    beta_density.symmetrize();
    let nat = potential.molecule.len();
    let sad_charge = potential.molecule.total_charge() as f64 / nat.max(1) as f64;
    let sad_atomic_charges = vec![sad_charge; nat];
    let mut variables = potential.initial_scc_variables_from_atomic_charges(&sad_atomic_charges)?;

    // tblite Broyden mixer defaults: damping 0.4, memory = max_iter.
    let broyden_damp = crate::diagnostics::env_parse_or("DIAG_UHF_BROYDEN_DAMP", 0.4);
    let shell_count = variables.shell_charges.len();
    let atom_count = variables.atomic_charges.len();
    let var_len = shell_count + 9 * atom_count;
    // The reference mixer damps the spin-resolved SCC quantities (nspin · ndim):
    // both the total and the magnetization channel of the shell charges, atomic
    // dipoles, and atomic quadrupoles enter one Broyden vector. The magnetization
    // channel [m_shell, m_dip, m_quad] is packed like a second variables block; the
    // spin potential is driven by its shell part so it is damped alongside the
    // charge channel.
    let mut mag_channel = vec![0.0; var_len];
    let magnetization_channel = |potential: &mut GeneratedSccPotential,
                                 alpha: &Matrix,
                                 beta: &Matrix|
     -> Result<Vec<f64>> {
        let mut channel = Vec::with_capacity(var_len);
        channel.extend(potential.shell_magnetization(alpha, beta)?);
        let diff = alpha.sub(beta)?;
        let moments = potential.scc_variables_from_density(&diff)?;
        for dipole in &moments.dipoles {
            channel.extend_from_slice(dipole);
        }
        for quadrupole in &moments.quadrupoles {
            for &(row, col) in AES_QUAD_ROWCOL.iter() {
                channel.push(quadrupole[row][col]);
            }
        }
        Ok(channel)
    };
    let pack_combined = |variables: &GeneratedSccVariables, mag_channel: &[f64]| -> Vec<f64> {
        let mut combined = variables.pack();
        combined.extend_from_slice(mag_channel);
        combined
    };
    let combined = pack_combined(&variables, &mag_channel);
    let mut mixer = SccBroydenMixer::new(
        combined.len(),
        options.max_cycles.max(1),
        broyden_damp,
        combined,
    )?;
    let mut history = Vec::new();
    let mut previous_energy = None;

    for cycle in 1..=options.max_cycles {
        let _iteration_scope = crate::profiler::profile_scope("scf.iteration.generated");
        if cycle > 1 {
            let mixed = mixer.next()?;
            variables = GeneratedSccVariables::unpack(
                &mixed[..var_len],
                shell_count,
                atom_count,
                &potential.shell_atoms,
            )?;
            mag_channel = mixed[var_len..].to_vec();
        }
        print_generated_scc_variables("input", cycle, &variables);

        let (alpha_fock, beta_fock, _) = build_generated_unrestricted_focks_impl(
            input,
            potential,
            &alpha_density,
            &beta_density,
            &variables,
            Some(&mag_channel[..shell_count]),
        )?;
        let alpha_residual =
            generated_fock_commutator_residual(&alpha_fock, &alpha_density, &input.overlap)?;
        let beta_residual =
            generated_fock_commutator_residual(&beta_fock, &beta_density, &input.overlap)?;
        let residual_rms = generated_pair_rms(&alpha_residual, &beta_residual)?;

        let mut diagonalization_alpha_fock = alpha_fock.clone();
        apply_generated_iteration_shift(
            &eigen_context,
            &mut diagonalization_alpha_fock,
            &input.overlap,
            &alpha_density,
            input.alpha_electrons,
            1,
            options,
        )?;
        let mut diagonalization_beta_fock = beta_fock.clone();
        apply_generated_iteration_shift(
            &eigen_context,
            &mut diagonalization_beta_fock,
            &input.overlap,
            &beta_density,
            input.beta_electrons,
            1,
            options,
        )?;
        let (mut next_alpha_density, mut next_beta_density) = spin_iteration_densities(
            &eigen_context, &diagonalization_alpha_fock, &diagonalization_beta_fock, input, kt, cycle,
        )?;
        next_alpha_density.symmetrize();
        next_beta_density.symmetrize();

        let density_delta = generated_pair_rms(
            &next_alpha_density.sub(&alpha_density)?,
            &next_beta_density.sub(&beta_density)?,
        )?;
        let next_total_density = summed_spin_density(&next_alpha_density, &next_beta_density)?;
        let next_variables = potential.scc_variables_from_density(&next_total_density)?;
        let next_mag_channel =
            magnetization_channel(potential, &next_alpha_density, &next_beta_density)?;
        print_generated_scc_variables("output", cycle, &next_variables);

        mixer.set(&pack_combined(&variables, &mag_channel))?;
        mixer.diff(&pack_combined(&next_variables, &next_mag_channel))?;
        let variable_rms = mixer.error();

        let (next_alpha_fock, next_beta_fock, energy) = build_generated_unrestricted_focks_for_variables(
            input,
            potential,
            &next_alpha_density,
            &next_beta_density,
            &next_variables,
        )?;
        let energy_delta = previous_energy
            .map(|previous| f64::abs(energy - previous))
            .unwrap_or(f64::INFINITY);

        history.push(ScfCycleInfo {
            cycle,
            energy,
            energy_delta,
            density_rms: variable_rms,
            residual_rms,
        });
        if options.verbose {
            let (shell_rms, atom_rms, dipole_rms, quadrupole_rms) =
                generated_scc_variable_component_rms(&variables, &next_variables)?;
            eprintln!(
                "uhf-scc {:>4} energy={:>18.10e} dE={:>12.4e} dQ={:>12.4e} dP={:>12.4e} residual={:>12.4e} dQ_shell={:>12.4e} dQ_atom={:>12.4e} dQ_dip={:>12.4e} dQ_quad={:>12.4e}",
                cycle,
                energy,
                energy_delta,
                variable_rms,
                density_delta,
                residual_rms,
                shell_rms,
                atom_rms,
                dipole_rms,
                quadrupole_rms
            );
        }

        // The reference minimizes the SCC variables. At positive temperature
        // the physical Fock must also reproduce both occupied distributions.
        let candidate = energy_delta <= options.energy_tolerance
            && variable_rms <= options.density_tolerance;
        let consistent = !candidate || kt <= 0.0
            || (generated_density_is_stationary(
                &eigen_context, &next_alpha_fock, &next_alpha_density, input.alpha_electrons, 1,
                kt, options.density_tolerance,
            )? && generated_density_is_stationary(
                &eigen_context, &next_beta_fock, &next_beta_density, input.beta_electrons, 1,
                kt, options.density_tolerance,
            )?);
        if candidate && consistent {
            return finalize_generated_unrestricted_result(
                input,
                potential,
                next_alpha_density,
                next_beta_density,
                &next_variables,
                cycle,
                true,
                history,
            );
        }

        alpha_density = next_alpha_density;
        beta_density = next_beta_density;
        variables = next_variables;
        mag_channel = next_mag_channel;
        previous_energy = Some(energy);
    }

    finalize_generated_unrestricted_result(
        input,
        potential,
        alpha_density,
        beta_density,
        &variables,
        options.max_cycles,
        false,
        history,
    )
}
