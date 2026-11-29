// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Top-level q-vSZP state generation: outer loop, basis CN, EEQ-BC input.

use super::*;

pub fn generate_qvszp_scf_state(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<GeneratedScfState> {
    // Periodic (Γ-point) policy check — NO silent term dropping. Every term
    // (S/H0 image folds, Ewald γ2, real-space repulsion/CN/τ3, folded ACP,
    // minimum-image exchange kernels, periodic EEQ-BC, AES multipole Ewald +
    // folded moment blocks, H0-anisotropy image fold) AND every derivative
    // buffer (dS_Γ/dS̃_Γ/dH0_Γ, γ2/τ3/MFX/BOCORR kernels, EEQ dq/dR, ACP,
    // H0-anisotropy, AES folded moments + periodic S_mu adjoint) dispatches
    // automatically on `molecule.cell()` (periodic/THEORY.md).
    if molecule.cell().is_some() && options.electric_field.is_some() {
        // A TYPED deferral with the stage design §8.9 gives it, not a bare
        // input error: the object that is missing is the finite-field
        // (electric-enthalpy) SCF under PBC, `E[F] = E₀ − Ω F·P` with `P` the
        // Berry-phase polarization, which is a different functional from the
        // one this driver minimizes rather than a mistake in the request.
        // Stating the stage is what lets the deferral ledger be a type query
        // (design §15(h2)) and is why `dfpt::field`'s LINEAR response in `F`
        // exists while a converged finite `F` does not.
        return Err(GxtbError::NotImplemented {
            feature: "periodic SCF: a uniform external field couples through the position \
                      operator, which is ill-defined under PBC — a converged finite field \
                      under PBC is the electric-enthalpy functional E[F] = E0 - Omega F.P \
                      with P the Berry-phase polarization, a DIFFERENT functional from the \
                      one this driver minimizes. The LINEAR response in F is built \
                      (dfpt::field / dfpt::field_unrestricted: eps_inf, Z*, beta)"
                .to_string(),
            stage: "a finite electric field under PBC (design §8.9 'what it does not cover')"
                .to_string(),
        });
    }
    // Reduced periodicity (slab / chain): a charged cell is refused BEFORE the
    // SCF — the 3D neutralizing background would fill the vacuum, which is a
    // different model from a charged slab (whose Coulomb energy per cell is
    // infinite anyway). The dipole / replica-interaction gate needs the
    // converged charges and runs at the two return sites below.
    if let Some(cell) = molecule.cell() {
        crate::periodic::reduced::charged_cell_gate(cell, molecule.total_charge())?;
    }
    let _scope = profiler::profile_scope("generated_scf.total");
    let scf_timing = crate::diagnostics::env_flag("DIAG_SCF_TIMING");
    let mut lap = std::time::Instant::now();
    macro_rules! scf_lap {
        ($label:expr) => {
            if scf_timing {
                crate::diagnostics::report_lap("SCF TIMING", $label, &mut lap);
            }
            crate::diagnostics::rss_lap($label);
        };
    }
    validate_options(molecule, options)?;
    // General g-xTB CN: erf count with kcn = 2.068 over `pa_cn_rcov` sums. This
    // CN feeds the H0 self-energy CN shift and the second-order hardness eta.
    // Shift-aware: the NN `cn_covalent_radius` class enters HERE and nowhere
    // upstream, so the CN the SCF consumes and the CN derivatives its force
    // buffers carry are built from the same shifted radii.
    let coordination = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
        parameters,
        molecule,
        options.nn_shift_view(),
    )?;
    let qvszp_basis_coordination = if options.use_mctc_erf_coordination_for_qvszp_basis_cn {
        qvszp_mctc_erf_coordination_numbers(parameters, molecule)?
    } else if options.use_global_coordination_for_qvszp_basis_cn {
        coordination.clone()
    } else {
        qvszp_basis_coordination_numbers(
            parameters,
            molecule,
            options.coordination_steepness,
            options.qvszp_basis_cn_pair_cutoff,
        )?
    };
    let mut options_local = options.clone();

    let mut basis_charges = match &options.initial_charges {
        Some(charges) => charges.clone(),
        None => {
            // q-vSZP basis `q_input` is the bond-capacitor EEQ (EEQ-BC 2025);
            // see `formula::eeqbc`.
            let charges =
                eeqbc2025_basis_charges_with_shifts(parameters, molecule, options.nn_shift_view())?;

            if options.include_derivative_buffers && options.initial_charge_derivatives.is_none() {
                // Exact implicit-differentiation EEQ response (replaces the
                // earlier central difference; identical to its FD truncation
                // floor ~1e-9, validated by the gradient parity suite).
                let dq = eeqbc2025_basis_charge_derivatives_analytic_with_shifts(
                    parameters,
                    molecule,
                    options.nn_shift_view(),
                )?;
                options_local.initial_charge_derivatives = Some(dq);
            }

            charges
        }
    };
    // V158 diagnostic: force the q-vSZP basis charges to an external value (e.g. the
    // reference's converged q) and freeze the basis iteration, so a single-step-from-rho
    // test uses a CONSISTENT (basis, density) pair instead of rust's self-fulfilling
    // under-polarized basis. Comma-separated per-atom charges.
    if let Some(s) = crate::diagnostics::env_value("DIAG_FORCE_BASIS_CHARGES") {
        let vals: Vec<f64> = s.split(',').filter_map(|t| t.trim().parse().ok()).collect();
        if vals.len() == basis_charges.len() {
            basis_charges = vals;
            options_local.iterate_qvszp_basis_charges = false;
        }
    }
    let source = if options.initial_charges.is_some() {
        "explicit input"
    } else {
        "EEQ-BC"
    };
    let mut initial_density = options.initial_density.clone();
    let mut initial_spin_density = options.initial_spin_density.clone();

    // The q-vSZP basis-response derivative buffers are O(nat^2) expensive (each
    // onsite shell pair x 3*nat components re-evaluates multipole-integral
    // responses) and are only needed ONCE for the final nuclear gradient — not for
    // every q-vSZP/SCC iteration. Iterate energy/charge only, then rebuild a single
    // time WITH derivatives at convergence (ferrocene: ~77 s/cycle -> ~77 s total).
    let want_derivative_buffers = options_local.include_derivative_buffers;
    options_local.include_derivative_buffers = false;
    scf_lap!("pre-loop (coordination + EEQ charges + EEQ derivatives)");

    for scc_cycle in 1..=options_local.scc_max_cycles {
        let generated = build_generated_cycle(
            parameters,
            molecule,
            &coordination.values,
            &coordination.derivatives,
            &qvszp_basis_coordination.values,
            &qvszp_basis_coordination.derivatives,
            &basis_charges,
            initial_density.clone(),
            initial_spin_density.clone(),
            &options_local,
            None,
        )?;
        scf_lap!("scc iteration build_generated_cycle (no deriv buffers)");
        let charge_delta = rms_delta(&generated.atomic_charges, &basis_charges)?;
        if options_local.scf.verbose {
            eprintln!(
                "qvszp scc {:>4} basis={} inner_cycles={:>4} inner_converged={} dq={:>12.4e}",
                scc_cycle, source, generated.scf.cycles, generated.scf.converged, charge_delta
            );
        }
        let converged = !options_local.iterate_qvszp_basis_charges
            || charge_delta <= options_local.scc_charge_tolerance;
        if converged {
            if want_derivative_buffers {
                // Single final pass WITH derivative buffers, warm-started from the
                // converged density and basis charges (the inner SCC re-converges in
                // ~1 step; only the gradient derivative buffers are rebuilt here).
                options_local.include_derivative_buffers = true;
                // Move densities and the geometry/basis-only AES value cache into
                // the buffered pass. Geometry, basis charges and basis options are
                // identical; derivative buffers do not change value integrals.
                // Drop other fields before rebuilding to bound peak memory.
                // Never reuse across outer iterations with changing basis charges.
                let (converged_density, initial_spin_density, aes_cache) = {
                    let converged = generated;
                    let GeneratedCycleData {
                        scf,
                        unrestricted_scf,
                        scc_potential,
                        ..
                    } = converged;
                    (
                        scf.density,
                        unrestricted_scf.map(|u| (u.alpha_density, u.beta_density)),
                        scc_potential.aes_moment_block_cache,
                    )
                };
                let final_generated = build_generated_cycle(
                    parameters,
                    molecule,
                    &coordination.values,
                    &coordination.derivatives,
                    &qvszp_basis_coordination.values,
                    &qvszp_basis_coordination.derivatives,
                    &basis_charges,
                    Some(converged_density),
                    initial_spin_density,
                    &options_local,
                    aes_cache,
                )?;
                scf_lap!("final build_generated_cycle (WITH derivative buffers)");
                let mut state = final_generated.into_state(scc_cycle, true);
                scf_lap!("into_state");
                reduced_periodicity_gate(molecule, &state, &options_local)?;
                // design §8.1: the finite-B complex SCF, when one was asked for.
                // A no-op (an immediate return) when it was not.
                attach_magnetic_field(&mut state, &options_local)?;
                return Ok(state);
            }
            let mut state = generated.into_state(scc_cycle, true);
            reduced_periodicity_gate(molecule, &state, &options_local)?;
            attach_magnetic_field(&mut state, &options_local)?;
            return Ok(state);
        }

        let damping = options_local.scc_charge_damping;
        let mut next_basis_charges = basis_charges.clone();
        for (next, current) in next_basis_charges
            .iter_mut()
            .zip(generated.atomic_charges.iter())
        {
            *next = (1.0 - damping) * *next + damping * *current;
        }
        initial_density = Some(generated.scf.density.clone());
        // The user-supplied spin guess seeds the FIRST cycle only; later
        // cycles warm-start from their own predecessor exactly like the
        // total density above.
        initial_spin_density = generated
            .unrestricted_scf
            .as_ref()
            .map(|u| (u.alpha_density.clone(), u.beta_density.clone()));
        basis_charges = next_basis_charges;
    }

    Err(GxtbError::InvalidInput(format!(
        "generated q-vSZP SCC did not converge in {} cycles",
        options_local.scc_max_cycles
    )))
}

/// The post-SCF electrostatics gate of a slab or chain (THEORY.md §13.3):
/// with the converged Mulliken charges and the AES atomic multipoles (when the
/// state carries them — the cell dipole is Mulliken monopoles + cumulative
/// atomic dipoles, the same sum `CalculationResult::dipole` reports), evaluate
/// the tin-foil depolarization energy and the replica-interaction bound of
/// the 3D Ewald stack and refuse the state when either exceeds
/// `options.reduced_periodicity_stack_tolerance`. A no-op for molecules and
/// for the 3D bulk, so the historical paths do not even build the estimate.
fn reduced_periodicity_gate(
    molecule: &Molecule,
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<()> {
    let Some(cell) = molecule.cell() else {
        return Ok(());
    };
    if cell.is_bulk() {
        return Ok(());
    }
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let multipoles = state.electronic_state.aes_atomic_multipoles.as_ref();
    let estimate = crate::periodic::reduced::stack_electrostatics_for_state(
        cell,
        &positions,
        &state.atomic_charges,
        multipoles,
    )?;
    if options.scf.verbose {
        eprintln!("{}", estimate.summary());
    }
    estimate.gate(options.reduced_periodicity_stack_tolerance)
}

pub(crate) fn qvszp_basis_coordination_numbers(
    parameters: &ParameterStore,
    molecule: &Molecule,
    steepness: f64,
    pair_contribution_cutoff: f64,
) -> Result<CoordinationResult> {
    if molecule.cell().is_some() {
        // Analysis-only variant: reject cells loudly rather than produce
        // edge-truncated replica-asymmetric CNs (see the periodic branch of
        // qvszp_mctc_erf_coordination_numbers for the production path).
        return Err(GxtbError::InvalidInput(
            "the filtered q-vSZP basis CN variant does not support periodic cells".to_string(),
        ));
    }
    let nat = molecule.len();
    let view = parameters.gxtb();
    let mut values = vec![0.0; nat];
    let mut derivatives = vec![vec![[0.0; 3]; nat]; nat];

    for i in 0..nat {
        for j in (i + 1)..nat {
            let zi = molecule.atoms()[i].atomic_number;
            let zj = molecule.atoms()[j].atomic_number;
            let rcov_i =
                required_positive_parameter("q-vSZP basis CN covalent radius", view.cn_rcov(zi)?)?;
            let rcov_j =
                required_positive_parameter("q-vSZP basis CN covalent radius", view.cn_rcov(zj)?)?;
            let threshold = coordination_threshold(rcov_i, rcov_j);
            let delta = molecule.displacement(i, j);
            let r2 = delta.iter().map(|value| value * value).sum::<f64>();
            let r = r2.sqrt();
            if r <= 1.0e-12 {
                continue;
            }

            let contribution = logistic_coordination(r, threshold, steepness);
            if contribution <= pair_contribution_cutoff {
                continue;
            }
            values[i] += contribution;
            values[j] += contribution;

            let dcn_dr = logistic_coordination_radial_derivative(r, threshold, steepness);
            for axis in 0..3 {
                let value = dcn_dr * delta[axis] / r;
                derivatives[i][i][axis] += value;
                derivatives[i][j][axis] -= value;
                derivatives[j][i][axis] += value;
                derivatives[j][j][axis] -= value;
            }
        }
    }

    Ok(CoordinationResult {
        values,
        derivatives,
    })
}

pub(crate) fn qvszp_mctc_erf_coordination_numbers(
    parameters: &ParameterStore,
    molecule: &Molecule,
) -> Result<CoordinationResult> {
    let nat = molecule.len();
    let view = parameters.gxtb();

    // Periodic branch (PBC Phase 5b fix): the q-vSZP BASIS CN must include
    // lattice images — a molecular pair loop on a supercell gives every
    // replica a different edge-truncated CN, which desymmetrizes the
    // charge-dependent basis coefficients and silently breaks the
    // block-circulant structure the k-point SCF rests on (caught by the NaCl
    // S(k) positive-definiteness failure; invisible on sparse molecular
    // crystals where inter-cell CN contributions vanish).
    if let Some(cell) = molecule.cell() {
        let mut rcov = Vec::with_capacity(nat);
        for atom in molecule.atoms() {
            let z = atom.atomic_number;
            rcov.push(required_positive_parameter(
                "q-vSZP mctc erf CN covalent radius",
                view.qvszp_cov_radius(z)?,
            )?);
        }
        return crate::coordination::periodic_coordination_sum(
            cell,
            molecule,
            QVSZP_BASIS_CN_PERIODIC_CUTOFF,
            |i, j, r| {
                let rc = rcov[i] + rcov[j];
                (
                    qvszp_mctc_erf_coordination_count(r, rc),
                    qvszp_mctc_erf_coordination_radial_derivative(r, rc),
                )
            },
        );
    }

    let mut values = vec![0.0; nat];
    let mut derivatives = vec![vec![[0.0; 3]; nat]; nat];

    for i in 0..nat {
        for j in (i + 1)..nat {
            let zi = molecule.atoms()[i].atomic_number;
            let zj = molecule.atoms()[j].atomic_number;
            let rcov_i = required_positive_parameter(
                "q-vSZP mctc erf CN covalent radius",
                view.qvszp_cov_radius(zi)?,
            )?;
            let rcov_j = required_positive_parameter(
                "q-vSZP mctc erf CN covalent radius",
                view.qvszp_cov_radius(zj)?,
            )?;
            let delta = molecule.displacement(i, j);
            let r2 = delta.iter().map(|value| value * value).sum::<f64>();
            let r = r2.sqrt();
            if r <= 1.0e-12 {
                continue;
            }

            let rc = rcov_i + rcov_j;
            let contribution = qvszp_mctc_erf_coordination_count(r, rc);
            values[i] += contribution;
            values[j] += contribution;

            let dcn_dr = qvszp_mctc_erf_coordination_radial_derivative(r, rc);
            for axis in 0..3 {
                let value = dcn_dr * delta[axis] / r;
                derivatives[i][i][axis] += value;
                derivatives[i][j][axis] -= value;
                derivatives[j][i][axis] += value;
                derivatives[j][j][axis] -= value;
            }
        }
    }

    Ok(CoordinationResult {
        values,
        derivatives,
    })
}

pub(crate) fn qvszp_mctc_erf_coordination_count(r: f64, rc: f64) -> f64 {
    let scaled = QVSZP_BASIS_CN_KCN * (r - rc) / rc.powf(QVSZP_BASIS_CN_NORM_EXP);
    0.5 * (1.0 + erf(-scaled))
}

pub(crate) fn qvszp_mctc_erf_coordination_radial_derivative(r: f64, rc: f64) -> f64 {
    let denominator = rc.powf(QVSZP_BASIS_CN_NORM_EXP);
    let scaled = QVSZP_BASIS_CN_KCN * (r - rc) / denominator;
    -QVSZP_BASIS_CN_KCN * (-scaled * scaled).exp()
        / (denominator * crate::formula::special::SQRT_PI)
}

/// Radial second derivative `d²(count)/dr²` of the q-vSZP MCTC erf coordination
/// count. With `scaled = k (r−rc)`, `k = kcn / rc^norm`, the count's first
/// derivative is `−(k/√π) e^{−scaled²}`, so the second is that × `(−2·scaled·k)`.
pub(crate) fn qvszp_mctc_erf_coordination_radial_second_derivative(r: f64, rc: f64) -> f64 {
    let denominator = rc.powf(QVSZP_BASIS_CN_NORM_EXP);
    let k = QVSZP_BASIS_CN_KCN / denominator;
    let scaled = QVSZP_BASIS_CN_KCN * (r - rc) / denominator;
    qvszp_mctc_erf_coordination_radial_derivative(r, rc) * (-2.0 * scaled * k)
}

/// Resolve the per-atom EEQ-BC 2025 parameters and geometry needed to solve the
/// q-vSZP basis input charge for `molecule`.
pub(crate) fn eeqbc2025_basis_input(
    parameters: &ParameterStore,
    molecule: &Molecule,
) -> Result<Eeqbc2025Input> {
    eeqbc2025_basis_input_with_shifts(parameters, molecule, crate::nn::ShiftView::none())
}

/// [`eeqbc2025_basis_input`] with NN-xTB per-atom shifts (the `eeqbc_chi`
/// class). The electronegativity is already a per-atom VECTOR in the solve, so
/// the injection is exactly one lookup.
pub(crate) fn eeqbc2025_basis_input_with_shifts(
    parameters: &ParameterStore,
    molecule: &Molecule,
    shifts: crate::nn::ShiftView<'_>,
) -> Result<Eeqbc2025Input> {
    let view = parameters.gxtb_with_shifts(shifts);
    let nat = molecule.len();
    let mut numbers = Vec::with_capacity(nat);
    let mut positions = Vec::with_capacity(nat);
    let mut chi = Vec::with_capacity(nat);
    let mut eta = Vec::with_capacity(nat);
    let mut rad = Vec::with_capacity(nat);
    let mut kcnchi = Vec::with_capacity(nat);
    let mut kqchi = Vec::with_capacity(nat);
    let mut cap = Vec::with_capacity(nat);
    let mut rvdw_scale = Vec::with_capacity(nat);
    let mut rcov = Vec::with_capacity(nat);
    let mut avg_cn = Vec::with_capacity(nat);
    for (atom_index, atom) in molecule.atoms().iter().enumerate() {
        let z = atom.atomic_number;
        numbers.push(z);
        positions.push(atom.position);
        chi.push(view.eeqbc_chi_for_atom(z, atom_index)?);
        eta.push(view.eeqbc_eta(z)?);
        rad.push(required_positive_parameter(
            "eeqbc_rad",
            view.eeqbc_radial_scale(z)?,
        )?);
        kcnchi.push(required_finite_parameter(
            "eeqbc_kcnchi",
            view.eeqbc_kcn_chi(z)?,
        )?);
        kqchi.push(required_finite_parameter(
            "eeqbc_kqchi",
            view.eeqbc_kq_chi(z)?,
        )?);
        cap.push(required_positive_parameter(
            "eeqbc_cap",
            view.eeqbc_cap(z)?,
        )?);
        rvdw_scale.push(required_positive_parameter(
            "eeqbc_rvdw_scale",
            view.eeqbc_rvdw_scale(z)?,
        )?);
        rcov.push(required_positive_parameter(
            "eeqbc_cov_radii",
            view.eeqbc_cov_radius(z)?,
        )?);
        avg_cn.push(required_finite_parameter(
            "eeqbc_avg_cn",
            view.eeqbc_average_cn(z)?,
        )?);
    }
    Ok(Eeqbc2025Input {
        positions,
        numbers,
        total_charge: f64::from(molecule.total_charge()),
        chi,
        eta,
        rad,
        kcnchi,
        kqchi,
        cap,
        rvdw_scale,
        rcov,
        avg_cn,
        cell: molecule.cell().cloned(),
    })
}

/// q-vSZP basis input charges from the EEQ-BC 2025 bond-capacitor model.
pub(crate) fn eeqbc2025_basis_charges(
    parameters: &ParameterStore,
    molecule: &Molecule,
) -> Result<Vec<f64>> {
    let input = eeqbc2025_basis_input(parameters, molecule)?;
    Ok(eeqbc2025_solve(&input)?.charges)
}

/// [`eeqbc2025_basis_charges`] under NN-xTB shifts (`eeqbc_chi`).
pub(crate) fn eeqbc2025_basis_charges_with_shifts(
    parameters: &ParameterStore,
    molecule: &Molecule,
    shifts: crate::nn::ShiftView<'_>,
) -> Result<Vec<f64>> {
    let input = eeqbc2025_basis_input_with_shifts(parameters, molecule, shifts)?;
    Ok(eeqbc2025_solve(&input)?.charges)
}

/// Central finite-difference Cartesian derivatives of the EEQ-BC 2025 basis
/// charges, `dq[i][j][axis] = d q_i / d r_j[axis]`.
#[cfg_attr(not(test), allow(dead_code))] // FD test reference (production uses the analytic implicit derivative)
pub(crate) fn eeqbc2025_basis_charge_derivatives(
    parameters: &ParameterStore,
    molecule: &Molecule,
    step: f64,
) -> Result<Vec<Vec<[f64; 3]>>> {
    let nat = molecule.len();
    let base = eeqbc2025_basis_input(parameters, molecule)?;
    let mut dq = vec![vec![[0.0f64; 3]; nat]; nat];
    for moved in 0..nat {
        for axis in 0..3 {
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus.positions[moved][axis] += step;
            minus.positions[moved][axis] -= step;
            let qp = eeqbc2025_solve(&plus)?.charges;
            let qm = eeqbc2025_solve(&minus)?.charges;
            for (i, row) in dq.iter_mut().enumerate() {
                row[moved][axis] = (qp[i] - qm[i]) / (2.0 * step);
            }
        }
    }
    Ok(dq)
}

/// Central finite-difference second derivatives of the EEQ-BC 2025 basis
/// charges, returned as `d2q[i][a][b] = d² q_i / dR_a dR_b` with the Cartesian
/// coordinate indices `a, b in 0..3*nat` (`a = 3*atom + axis`). The result is
/// the **total** geometry second derivative of the EEQ solve output (any
/// internal CN dependence of the EEQ model is already included), and is
/// symmetric in `(a, b)` — symmetrized here explicitly. Diagonal entries use a
/// 3-point stencil, off-diagonal entries the 4-corner mixed stencil.
///
/// This is the coefficient-driver companion to
/// [`eeqbc2025_basis_charge_derivatives`]. `O(nat^2)` linear solves.
///
/// It is NOT what the analytic-Hessian dynamic-basis composition runs: that
/// path takes the exact implicit derivative
/// ([`eeqbc2025_basis_charge_second_derivatives_analytic_with_shifts`], which
/// `hessian::overlap`'s CC channel calls). This FD route is the cross gate the
/// analytic one is pinned against (design §12 additions (a)), so its only
/// readers are `#[cfg(test)]` -- the `hessian::dynamic_basis`, `hessian::moment`
/// and `hessian::overlap` gates -- and the exemption below is what keeps
/// "kept as a cross gate" meaning "still called".
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn eeqbc2025_basis_charge_second_derivatives(
    parameters: &ParameterStore,
    molecule: &Molecule,
    step: f64,
) -> Result<Vec<Vec<Vec<f64>>>> {
    let nat = molecule.len();
    let ndof = 3 * nat;
    let base = eeqbc2025_basis_input(parameters, molecule)?;
    let q0 = eeqbc2025_solve(&base)?.charges;

    let solve_displaced = |displacements: &[(usize, usize, f64)]| -> Result<Vec<f64>> {
        let mut input = base.clone();
        for &(atom, axis, delta) in displacements {
            input.positions[atom][axis] += delta;
        }
        Ok(eeqbc2025_solve(&input)?.charges)
    };

    // Single-axis displacements (reused by every diagonal entry).
    let mut q_plus: Vec<Vec<f64>> = vec![Vec::new(); ndof];
    let mut q_minus: Vec<Vec<f64>> = vec![Vec::new(); ndof];
    for c in 0..ndof {
        let (atom, axis) = (c / 3, c % 3);
        q_plus[c] = solve_displaced(&[(atom, axis, step)])?;
        q_minus[c] = solve_displaced(&[(atom, axis, -step)])?;
    }

    let mut hessian = vec![vec![vec![0.0f64; ndof]; ndof]; nat];
    let inv_h2 = 1.0 / (step * step);
    for a in 0..ndof {
        for i in 0..nat {
            hessian[i][a][a] = (q_plus[a][i] - 2.0 * q0[i] + q_minus[a][i]) * inv_h2;
        }
        let (aa, ax) = (a / 3, a % 3);
        for b in (a + 1)..ndof {
            let (ba, bx) = (b / 3, b % 3);
            let pp = solve_displaced(&[(aa, ax, step), (ba, bx, step)])?;
            let pm = solve_displaced(&[(aa, ax, step), (ba, bx, -step)])?;
            let mp = solve_displaced(&[(aa, ax, -step), (ba, bx, step)])?;
            let mm = solve_displaced(&[(aa, ax, -step), (ba, bx, -step)])?;
            for i in 0..nat {
                let value = (pp[i] - pm[i] - mp[i] + mm[i]) / (4.0 * step * step);
                hessian[i][a][b] = value;
                hessian[i][b][a] = value;
            }
        }
    }
    Ok(hessian)
}

/// Analytic second derivatives of the EEQ-BC 2025 basis charges by exact
/// implicit differentiation of the augmented linear solve `A(R) q = x(R)`,
/// under NN-xTB shifts (`eeqbc_chi`) -- the second derivative is differentiated
/// at the SHIFTED charges, which is where a seed built under an installed model
/// differentiates. `ShiftView::none()` gives the unshifted derivative.
///
/// Same `d2q[i][a][b]` layout as the finite-difference
/// [`eeqbc2025_basis_charge_second_derivatives`], but with no FD step (and no
/// accompanying `q0`/`q±` truncation error). The analytic FIRST derivative is
/// used only internally as this solve's right-hand side; the overlap-Hessian
/// context keeps its own FD first derivative
/// ([`eeqbc2025_basis_charge_derivatives`]) so the frozen-density Mulliken
/// `dq_sh` path stays bit-consistent with the production gradient.
pub(crate) fn eeqbc2025_basis_charge_second_derivatives_analytic_with_shifts(
    parameters: &ParameterStore,
    molecule: &Molecule,
    shifts: crate::nn::ShiftView<'_>,
) -> Result<Vec<Vec<Vec<f64>>>> {
    let input = eeqbc2025_basis_input_with_shifts(parameters, molecule, shifts)?;
    let (_q_a, q_ab) = eeqbc2025_charge_derivatives_analytic(&input, true)?;
    Ok(q_ab)
}

/// ANALYTIC EEQ-BC basis-charge FIRST derivatives `dq[i][moved_atom][axis]`
/// (exact implicit differentiation of the augmented EEQ solve -- the same
/// machinery as the analytic second derivatives). Replaces the central
/// finite difference [`eeqbc2025_basis_charge_derivatives`] everywhere the
/// derivative is consumed (gradient basis response + Hessian drivers); the FD
/// version remains as the test reference.
///
/// Test-only since every production consumer reads the derivatives at the
/// state's NN shift table ([`eeqbc2025_basis_charge_derivatives_analytic_with_shifts`];
/// without a model the two are the same function).
#[cfg(test)]
pub(crate) fn eeqbc2025_basis_charge_derivatives_analytic(
    parameters: &ParameterStore,
    molecule: &Molecule,
) -> Result<Vec<Vec<[f64; 3]>>> {
    eeqbc2025_basis_charge_derivatives_analytic_with_shifts(
        parameters,
        molecule,
        crate::nn::ShiftView::none(),
    )
}

/// The analytic EEQ-BC basis-charge first derivatives under NN-xTB shifts. The
/// shifted electronegativities are position-independent, so the implicit
/// derivative machinery is unchanged — it simply solves with the shifted χ.
/// Building the FORCES from unshifted `dq/dR` while the SCF ran on shifted
/// charges would be the silent inconsistency this variant exists to prevent.
pub(crate) fn eeqbc2025_basis_charge_derivatives_analytic_with_shifts(
    parameters: &ParameterStore,
    molecule: &Molecule,
    shifts: crate::nn::ShiftView<'_>,
) -> Result<Vec<Vec<[f64; 3]>>> {
    let nat = molecule.len();
    let input = eeqbc2025_basis_input_with_shifts(parameters, molecule, shifts)?;
    // Gradient path: only the FIRST derivatives are needed — skip the O(N⁴)
    // second-derivative block (`need_second = false`).
    let (q_a, _q_ab) = eeqbc2025_charge_derivatives_analytic(&input, false)?;
    let mut dq = vec![vec![[0.0f64; 3]; nat]; nat];
    for (i, row) in q_a.iter().enumerate().take(nat) {
        for (dof, value) in row.iter().enumerate() {
            dq[i][dof / 3][dof % 3] = *value;
        }
    }
    Ok(dq)
}

#[cfg(test)]
mod cache_reuse_tests {
    use super::*;
    use crate::molecule::Atom;

    #[test]
    fn buffered_pass_aes_cache_matches_fresh_integrals() {
        let parameters = ParameterStore::from_path("data/parameters").unwrap();
        let atoms = vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.7, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [-0.4, 1.6, 0.0],
            },
        ];
        let water = Molecule::new(atoms.clone(), 0).unwrap();
        let radical = Molecule::with_charge_and_multiplicity(atoms[..2].to_vec(), 0, 2).unwrap();
        let periodic = water.clone().with_cell(
            crate::periodic::Lattice::new([[12., 0., 0.], [0., 13., 0.], [0., 0., 14.]]).unwrap(),
        );
        for molecule in [water, radical, periodic] {
            let mut options = GeneratedScfOptions::default();
            options.include_derivative_buffers = true;
            let state = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();
            assert!(state.scf.converged);
            let potential = &state.scc_potential;
            let reused = potential.aes_moment_block_cache.as_ref().unwrap();
            let fresh = build_aes_moment_block_cache(&potential.shells, molecule.cell()).unwrap();
            assert!(!fresh.is_empty());
            assert_eq!(reused.len(), fresh.len());
            for (key, expected) in &fresh {
                let actual = &reused[key];
                assert_eq!(actual.left_gauge.len(), expected.left_gauge.len());
                for (a, b) in actual.left_gauge.iter().zip(&expected.left_gauge) {
                    assert_eq!(a.data(), b.data(), "left gauge {key:?}");
                }
                assert_eq!(actual.right_gauge.is_some(), expected.right_gauge.is_some());
                if let (Some(a), Some(b)) = (&actual.right_gauge, &expected.right_gauge) {
                    assert_eq!(a.len(), b.len());
                    for (a, b) in a.iter().zip(b) {
                        assert_eq!(a.data(), b.data(), "right gauge {key:?}");
                    }
                }
            }
        }
    }
}
