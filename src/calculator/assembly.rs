// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! GxtbCalculator: the energy + analytic-gradient assembly over a converged electronic state.

use super::*;

/// Applies configured per-term-group correction factors: scales one or more
/// energy fields plus the GRADIENT contribution accumulated since the previous
/// boundary, so the corrected surface stays consistent with its forces. The
/// boundaries follow the assembly's term blocks (see
/// `CalculationOptions::term_scales` for the key list). The SCF density itself
/// is not re-converged under the scaled model — this is a post-SCF correction
/// hook for model experiments and fitting.
struct TermScaler {
    scales: std::collections::BTreeMap<String, f64>,
    previous: Vec<[f64; 3]>,
}

impl TermScaler {
    fn new(scales: &std::collections::BTreeMap<String, f64>, nat: usize) -> Option<Self> {
        if scales.is_empty() {
            None
        } else {
            Some(Self {
                scales: scales.clone(),
                previous: vec![[0.0; 3]; nat],
            })
        }
    }

    fn apply(&mut self, name: &str, energies: &mut [&mut f64], gradient: &mut [[f64; 3]]) {
        if let Some(&scale) = self.scales.get(name) {
            for energy in energies.iter_mut() {
                **energy *= scale;
            }
            for (current, previous) in gradient.iter_mut().zip(self.previous.iter()) {
                for axis in 0..3 {
                    current[axis] = previous[axis] + scale * (current[axis] - previous[axis]);
                }
            }
        }
        self.previous.clear();
        self.previous.extend_from_slice(gradient);
    }
}

impl GxtbCalculator {
    pub fn new(parameters: ParameterStore) -> Self {
        Self {
            parameters,
            options: CalculationOptions::default(),
        }
    }

    pub fn with_options(parameters: ParameterStore, options: CalculationOptions) -> Self {
        Self {
            parameters,
            options,
        }
    }

    pub fn parameters(&self) -> &ParameterStore {
        &self.parameters
    }

    pub fn options(&self) -> &CalculationOptions {
        &self.options
    }

    pub fn generate_scf_state(
        &self,
        molecule: &Molecule,
        options: GeneratedScfOptions,
    ) -> Result<GeneratedScfState> {
        let _scope = profiler::profile_scope("calculator.generate_scf_state");
        let mut options = crate::nn::path::retarget(&options, molecule)?.unwrap_or(options);
        // the single-convention ownership work: the SCC zeff repulsion feedback (charge.repulsion energy + Fock
        // charge potential) must ride the SAME switch as the assembly's
        // repulsion energy/gradient/stress legs. With the feedback left on while
        // the assembly drops the sector, the converged density is not a
        // stationary point of the assembled energy and analytic forces disagree
        // with FD by ~1e-3 Eh/bohr. Default calculators (include_repulsion =
        // true) are untouched — bit-identical production path.
        if !self.options.include_repulsion {
            options.include_repulsion_scc_feedback = false;
        }
        options.repulsion_scc_cutoff_bohr = self.options.repulsion_cutoff_bohr;
        // The ITERATED q-vSZP basis (experimental, outside g-xTB) needs its
        // derivative buffers on the coupled basis-charge derivative, not on the
        // cold EEQ-BC one; without buffers it is the plain outer loop.
        let build = |options: &GeneratedScfOptions| -> Result<GeneratedScfState> {
            if options.iterate_qvszp_basis_charges && options.include_derivative_buffers {
                return crate::response::basis_charge_response::iterated_basis_state(
                    self, molecule, options,
                );
            }
            let mut state = generate_qvszp_scf_state(&self.parameters, molecule, options)?;
            // Shifts that follow the geometry move the metric through the basis
            // charges; the derivative buffers carry the whole motion.
            if options.include_derivative_buffers
                && let Some(path) = options.nn_path()
                && crate::nn::path::metric_follows(path)
            {
                state.electronic_state.overlap_derivatives =
                    Some(crate::nn::path::overlap_columns(self, molecule, options)?);
            }
            Ok(state)
        };
        let state = match build(&options) {
            Ok(state) => state,
            // The default open-shell mixer can swing between the components
            // of a degenerate shell without converging; a direct minimisation
            // does not. Only where the caller named no mixer and the step is
            // on; the mixer used is the one in the state's `scc_options`.
            // The same holds near a saddle of the energy in the orbital
            // rotations (the default mixer of ferrocene stalled there), so
            // the retry is for every SCF at integer occupation in no
            // magnetic field.
            // Not inside a settling step, whose own SCFs choose their mixer;
            // with the settling off (`--keep-degenerate-state`) too, which
            // keeps the state the SCF reaches but has no reason to give up on
            // an SCF that a direct minimiser converges.
            Err(error)
                if !crate::response::saddle_reference::inside_settling()
                    && options.scf.mixer.is_none()
                    && crate::response::degenerate_shell::is_nonconvergence(&error)
                    && (options.kpoint_grid.is_none()
                        && options.scf.resolved_electronic_kt() <= 0.0
                        || crate::response::mesh_reference::retries(molecule, &options))
                    && options.magnetic_field.is_none() =>
            {
                let mut retry = options.clone();
                retry.scf.mixer = Some(crate::accel::MixerKind::Gdm);
                let state = match build(&retry) {
                    Ok(state) => state,
                    Err(_) => {
                        retry.scf.mixer = Some(crate::accel::MixerKind::AdiisCdiisSoscf);
                        build(&retry).map_err(|_| error)?
                    }
                };
                // The reference program converges a molecule with its own
                // mixer, and a direct minimiser can reach another of its
                // stationary states, so the energy may not be the program's.
                if molecule.cell().is_none() {
                    crate::diagnostics::warning_sink::emit(&format!(
                        "{} RESULT MAY DIFFER FROM THE REFERENCE PROGRAM: the default SCF mixer did \
                         not converge, and the SCF was converged with {:?}; it may have reached \
                         another solution than the one the reference g-xTB program converges to.",
                        crate::response::saddle_reference::WARNING_PREFIX,
                        retry.scf.mixer.expect("set above"),
                    ));
                }
                state
            }
            Err(error) => return Err(error),
        };
        if !options.settle_degenerate_shell {
            crate::response::saddle_reference::warn_unchecked(molecule, &options, &state);
            return Ok(state);
        }
        // A nearly linear radical: the lower of the two symmetric
        // orientations of its π shell (nothing for every other state).
        let (mut state, report) =
            crate::response::pi_orientation::orient_pi_shell(self, molecule, &options, state)?;
        state.pi_orientation = report;
        if state.pi_orientation.is_some() {
            return Ok(state);
        }
        // A state that broke a discrete symmetry of its geometry on a
        // degenerate shell (nothing for every other state beyond a
        // permutation test of the frame). For some f-block molecules this
        // reaches a lower state than the reference program's
        // (saddle_reference docs); `--keep-degenerate-state` keeps that one.
        if let Some((report, mut settled)) =
            crate::response::degenerate_shell::settle_degenerate_shell(self, molecule, &options, &state)?
        {
            settled.degenerate_shell = Some(report);
            return Ok(settled);
        }
        // A reference left on a saddle of its energy in the orbital
        // rotations: descend to a minimum (one SCF from a turned start for a
        // state that is a minimum already).
        let (mut state, report) =
            crate::response::saddle_reference::settle_saddle_reference(self, molecule, &options, state)?;
        state.saddle_reference = report;
        Ok(state)
    }

    /// Run the SCF and evaluate the energy and requested Cartesian gradient.
    ///
    /// A thin wrapper on [`Self::calculate_with_generated_state`]: callers that
    /// need the converged state afterwards (the CLI's orbital report, TD
    /// response) must use that method rather than re-inlining
    /// `generate_scf_state` + `calculate`. An inlined copy here is how the
    /// electronic entropy silently failed to reach the CLI report even though
    /// the library computed it, and the comment on that copy claimed it was
    /// "identical to calculate_with_generated_scf" — which it had stopped being.
    ///
    /// The converged state is dropped here, so nothing downstream can read
    /// its derivative families: an eligible MOLECULAR gradient request takes
    /// the streamed route by default (design §12 (response caching and streaming (iv)); decision —
    /// the two routes agree to the summation-order level, gated at 1e-12
    /// relative by `tests/streamed_molecular_gradient.rs`). The energy is the
    /// same SCF's, bit for bit.
    pub fn calculate_with_generated_scf(
        &self,
        molecule: &Molecule,
        options: GeneratedScfOptions,
    ) -> Result<CalculationResult> {
        if options.include_derivative_buffers && options.nn_path().is_some() {
            return crate::nn::following::calculate(self, molecule, &options, false)
                .map(|(result, _)| result);
        }
        if crate::calculator::streamed_gradient::streams_by_default(molecule, &options) {
            // The entry scope `calculate_with_generated_state` opens, so a
            // profile counts one SCF entry per call on either route.
            let _scope = profiler::profile_scope("calculator.calculate_with_generated_scf");
            return crate::calculator::streamed_gradient(self, molecule, options)
                .map(|(result, _, _)| result);
        }
        self.calculate_with_generated_state(molecule, options)
            .map(|(result, _)| result)
    }

    /// Run the SCF and return the energy, requested Cartesian gradient, and
    /// electronic state.
    pub fn calculate_with_generated_state(
        &self,
        molecule: &Molecule,
        options: GeneratedScfOptions,
    ) -> Result<(CalculationResult, GeneratedScfState)> {
        if options.include_derivative_buffers && options.nn_path().is_some() {
            return crate::nn::following::calculate(self, molecule, &options, true);
        }
        let _scope = profiler::profile_scope("calculator.calculate_with_generated_scf");
        let gradient_requested = options.include_derivative_buffers;
        let post_scf = crate::solvation::cpcmx_post::requested(&options);
        let post_options = post_scf.then(|| options.clone());
        // Captured before `options` is moved: the state does not carry them, and
        // the Mermin entropy at the bottom of this function needs the same kt
        // the SCF just filled at.
        // A finite `B` selects a different HAMILTONIAN, and this entry always
        // produces a geometry gradient. `attach_magnetic_field` stores the
        // finite-`B` SCF ALONGSIDE the zero-field state rather than replacing
        // it, so an unmodified path would return `E(0)` and `dE(0)/dR` — the
        // field-free answer, handed to a caller who asked for a field. It is
        // routed to `magnetic::magnetic_field_gradient` instead, at the bottom
        // of this function, where the finite-`B` state exists.
        //
        // The electric interaction is part of the phased SCC functional.
        // Its energy and the orbital magnetic extension have separate slots.
        let magnetic_request = options.magnetic_field.clone();
        let electronic_kt = options.resolved_electronic_kt();
        if let Some(request) = magnetic_request.as_ref() {
            request.options.require_zero_temperature_for_gradient()?;
        }
        // The SECOND refused combination, and also a statement about the
        // INPUT: a finite `B` with a SMEARED reference.
        //
        // At `kT > 0` the variational quantity is the Mermin free energy
        // `A = E − T·S_el` — that is the one whose gradient is the force — and
        // the only occupations this path can see are the ZERO-FIELD ones on
        // `generated.scf`. `H(B)` is a different Hamiltonian with a different
        // spectrum (spin-Zeeman shifted on an open-shell reference), so
        // reporting `E(B)` with `E(0)`'s entropy would hand back a free energy
        // that the gradient beside it is not the derivative of. At the default
        // `kt = 0` the term is exactly `0.0`, which is why this never bit and
        // why the branch below can now set it to zero outright.
        //
        // Refused HERE rather than after the assembly so the SCF is not paid
        // for first.
        if magnetic_request.is_some() && electronic_kt.is_finite() && electronic_kt > 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "a finite MAGNETIC field with a SMEARED reference (electronic kT = \
                 {electronic_kt:.3e} Eh) is refused: at kT > 0 the variational quantity is the \
                 Mermin free energy A = E - T*S_el, and the only occupations this path can see \
                 are the ZERO-FIELD ones — H(B) is a different Hamiltonian with a different \
                 spectrum, spin-Zeeman shifted on an open-shell reference. Reporting E(B) with \
                 E(0)'s entropy would give a free energy the gradient beside it is not the \
                 derivative of. Run the finite-B state at kT = 0, or read E(B) from \
                 GeneratedScfState::magnetic_field, which reports the SCF's own energy without \
                 claiming a gradient"
            )));
        }
        // An EXPLICIT streaming request returns the streamed route's result and
        // state (marked `derivative_families_streamed`); assembling it here with
        // `calculate` would drop every leg whose family was never built.
        if options.derivative_streaming && options.include_derivative_buffers {
            return crate::calculator::streamed_gradient(self, molecule, options)
                .map(|(result, generated, _)| (result, generated));
        }
        let mut generated = self.generate_scf_state(molecule, options)?;
        // Density-level diagnostic: the converged Mulliken charges are the
        // decisive faithfulness metric (energy can match at a wrong density).
        if crate::diagnostics::flag("DIAG_PRINT_CHARGES")
            && let Some(q) = &generated.electronic_state.atomic_charges
        {
            eprintln!("converged_charges = {q:?}");
            if let Some(sc) = &generated.electronic_state.charge_shell_charges {
                eprintln!("converged_shell_charges = {sc:?}");
            }
        }
        // Converged density-matrix dump for direct comparison vs the reference implementation pconv
        // (debug_dumps/ph0_dump.txt PBIN). Localizes the over-polarization in the
        // DENSITY (cleaner than the reference-Fock cross_eval). AO order = rust's.
        if crate::diagnostics::flag("DIAG_DUMP_DENSITY")
            && let Some(p) = &generated.electronic_state.density
        {
            for i in 0..p.nrows() {
                for j in 0..p.ncols() {
                    eprintln!("PRUST {i} {j} {:.10}", p[(i, j)]);
                }
            }
        }
        // Per-shell Mulliken populations (atom, l) = sum_mu (P*S)_mu,mu over the
        // shell's AOs; l inferred from the AO count (2l+1). Localizes which shell
        // over-/under-populates vs the reference implementation's "shell populations" output.
        if crate::diagnostics::flag("DIAG_PRINT_SHELL_POP")
            && let (Some(p), Some(s), Some(ao_shell), Some(shells)) = (
                &generated.electronic_state.density,
                &generated.electronic_state.overlap,
                &generated.electronic_state.h0_ao_shell,
                &generated.electronic_state.h0_shells,
            )
        {
            let nao = p.nrows();
            let mut ao_count = vec![0usize; shells.len()];
            for &sh in ao_shell.iter() {
                ao_count[sh] += 1;
            }
            let mut pop: std::collections::BTreeMap<(usize, usize), f64> =
                std::collections::BTreeMap::new();
            for mu in 0..nao {
                let mut ps = 0.0;
                for nu in 0..nao {
                    ps += p[(mu, nu)] * s[(nu, mu)];
                }
                let sh = ao_shell[mu];
                let l = ao_count[sh].saturating_sub(1) / 2;
                *pop.entry((shells[sh].atom, l)).or_insert(0.0) += ps;
            }
            for ((atom, l), val) in &pop {
                let label = ["s", "p", "d", "f", "g"].get(*l).copied().unwrap_or("?");
                eprintln!("SHELLPOP atom={atom} {label} pop={val:.4}");
            }
        }
        if crate::diagnostics::flag("DIAG_PRINT_SPIN_POP")
            && let (Some(moments), Some(ao_shell), Some(shells)) = (
                &generated.electronic_state.spin_moments,
                &generated.electronic_state.h0_ao_shell,
                &generated.electronic_state.h0_shells,
            )
        {
            let mut ao_count = vec![0usize; shells.len()];
            for &sh in ao_shell.iter() {
                ao_count[sh] += 1;
            }
            let mut atom_spin = vec![0.0; molecule.len()];
            let mut shell_spin: std::collections::BTreeMap<(usize, usize), f64> =
                std::collections::BTreeMap::new();
            for (shell, &value) in moments.iter().enumerate() {
                if let Some(h0_shell) = shells.get(shell) {
                    atom_spin[h0_shell.atom] += value;
                    let l = ao_count[shell].saturating_sub(1) / 2;
                    *shell_spin.entry((h0_shell.atom, l)).or_insert(0.0) += value;
                }
            }
            for (atom, value) in atom_spin.iter().enumerate() {
                eprintln!("SPINPOP atom={atom} total={value:.6}");
            }
            for ((atom, l), value) in &shell_spin {
                let label = ["s", "p", "d", "f", "g"].get(*l).copied().unwrap_or("?");
                eprintln!("SPINSHELL atom={atom} {label} m={value:.6}");
            }
        }
        // THE FINITE-`B` BRANCH. `generate_scf_state` has attached the
        // converged finite-`B` SCF; the energy and the gradient this entry
        // returns are `E(B)` and `dE(B)/dR`, both from
        // `magnetic::magnetic_field_gradient`, which assembles them from ONE
        // evaluation of `H(B)` at that converged density.
        //
        // The per-term breakdown is production's at `P_eff` with the two
        // families whose Hamiltonian actually changed swapped for their phased
        // values — `fock_mfx` for the London-phased unified exchange and `acp`
        // for the three-centre-phased projector — plus the DECLARED model
        // extension `T^mag`, which has no slot of its own and is carried in
        // `external_field` (see the refusal at the top of this function for the
        // one case that makes ambiguous). `total()` is then `E(B)` exactly, and
        // it is the functional the returned gradient is the derivative of
        // (`magnetic::gradient`'s Richardson-arbitrated finite-difference
        // gate).
        if let Some(request) = magnetic_request {
            let _scope = profiler::profile_scope("calculator.magnetic_field_gradient");
            let magnetic = generated.magnetic_field.as_ref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "a finite magnetic field was requested but the generated state carries no \
                     finite-B SCF; integrals::attach_magnetic_field did not run"
                        .to_string(),
                )
            })?;
            if !magnetic.converged {
                return Err(GxtbError::InvalidInput(format!(
                    "the finite-B SCF did not converge in {} cycles (residual {:.3e}, |dE| \
                     {:.3e}); its gradient would be the derivative of an unconverged energy. The \
                     unconverged state and its warnings are on \
                     GeneratedScfState::magnetic_field",
                    magnetic.cycles, magnetic.residual, magnetic.energy_delta
                )));
            }
            // RESTRICTED or OPEN-SHELL, decided by what the finite-`B` SCF
            // actually converged: `magnetic.spin` is `Some` exactly when the
            // two-channel driver ran, and it carries the two channel densities
            // AND their two energy-weighted densities — the second pair being
            // what the spin-Zeeman block needs, since the shift sits in the two
            // `ε` sets with opposite signs and the summed `W` alone cannot show
            // it.
            let magnetic_gradient = match magnetic.spin.as_ref() {
                Some(spin) => crate::magnetic::magnetic_field_unrestricted_gradient(
                    self,
                    &generated,
                    request.field,
                    &request.options,
                    &spin.alpha_density,
                    &spin.beta_density,
                    &spin.alpha_energy_weighted_density,
                    &spin.beta_energy_weighted_density,
                )?,
                None => {
                    let weighted = magnetic.energy_weighted_density.as_ref().ok_or_else(|| {
                        GxtbError::InvalidInput(
                            "the restricted finite-B SCF reported no energy-weighted density, so \
                             the Pulay leg of its geometry gradient has no W to contract; this is \
                             a wiring defect in magnetic::field, not an input problem"
                                .to_string(),
                        )
                    })?;
                    crate::magnetic::magnetic_field_gradient(
                        self,
                        &generated,
                        request.field,
                        &request.options,
                        &magnetic.density,
                        weighted,
                    )?
                }
            };
            let mut result = magnetic_gradient.result;
            debug_assert!(
                (result.energy.total() - magnetic_gradient.total_energy).abs() < 1.0e-10,
                "the swapped breakdown totals {:.12e} but the gradient is the derivative of \
                 {:.12e}",
                result.energy.total(),
                magnetic_gradient.total_energy
            );
            // EXACTLY zero, and asserted so rather than computed: a smeared
            // reference is refused above the SCF, so `kt = 0` here and the
            // Mermin term is `0.0` by definition. Taking it from
            // `generated.scf` — the ZERO-FIELD spectrum — is what the refusal
            // exists to prevent.
            debug_assert!(
                !(electronic_kt.is_finite() && electronic_kt > 0.0),
                "a smeared finite-B run (kT = {electronic_kt:.3e}) reached the assembly; the \
                 refusal above did not fire"
            );
            result.energy.electronic_entropy = 0.0;
            if let Some(options) = &post_options {
                self.add_restoring_response(molecule, options, &mut result)?;
            }
            return Ok((result, generated));
        }

        {
            let _scope = profiler::profile_scope("calculator.generated_state_energy");
            let mut result = self.calculate(molecule, &generated.electronic_state)?;
            // Mermin entropy. It lives HERE and not in `calculate` because it is
            // a property of the SCF's occupations, and `calculate` takes only an
            // `ElectronicState` — it would have to re-diagonalize to find them,
            // on a path that FD loops call thousands of times. Exactly 0.0 at
            // the default `kt = 0`, so nothing that reports `total()` moves.
            let kt = electronic_kt;
            result.energy.electronic_entropy = generated.electronic_entropy_term(kt)?;
            if let Some(options) = post_options {
                // The total energy is not stationary in the density, so its
                // dipole takes the density response to the field.
                if let Some(dipole) = result.dipole {
                    let restoring = crate::solvation::cpcmx_post::electric::dipole_correction(
                        &mut generated,
                        &options,
                        &crate::response::ResponseSolverConfig::default(),
                    );
                    result.dipole = match restoring {
                        Ok(extra) => {
                            Some(std::array::from_fn(|axis| dipole[axis] + extra[axis]))
                        }
                        // An energy alone needs no response of any kind.
                        Err(error) if !gradient_requested => {
                            crate::diagnostics::warning_sink::emit(&format!(
                                "WARNING [CPCM-X post-SCF] no dipole moment: its density response failed ({error})"
                            ));
                            None
                        }
                        Err(error) => return Err(error),
                    };
                }
                if gradient_requested {
                    let correction = crate::solvation::cpcmx_post::correction(
                        self,
                        molecule,
                        &options,
                        &mut generated,
                        false,
                        &crate::response::ResponseSolverConfig::default(),
                    )?;
                    result.energy.solvation += correction.energy;
                    for (g, extra) in result.gradient.iter_mut().zip(correction.gradient) {
                        for axis in 0..3 {
                            g[axis] += extra[axis];
                        }
                    }
                } else {
                    result.energy.solvation += crate::solvation::cpcmx_post::energy_correction(
                        molecule, &options, &generated,
                    )?;
                    result.gradient.clear();
                }
            }
            Ok((result, generated))
        }
    }

    /// The restoring part of the energy, gradient and dipole moment of a
    /// conductor reference in a magnetic field. The conductor density carries
    /// no real first-order nuclear response there, so the part is the slope of
    /// the self-consistent model in the strength of the free energy.
    fn add_restoring_response(
        &self,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        result: &mut CalculationResult,
    ) -> Result<()> {
        use crate::solvation::restoring_strength;
        let slope = restoring_strength::slope(options, |options| {
            let (result, _) = self.calculate_with_generated_state(molecule, options.clone())?;
            let gradient = result.gradient.iter().flatten();
            let dipole = result.dipole.iter().flatten();
            Ok(std::iter::once(&result.energy.total())
                .chain(gradient)
                .chain(dipole)
                .copied()
                .collect())
        })?;
        restoring_strength::add_to(
            std::iter::once(&mut result.energy.solvation)
                .chain(result.gradient.iter_mut().flatten())
                .chain(result.dipole.iter_mut().flatten()),
            &slope.values,
        );
        crate::diagnostics::warning_sink::emit(&restoring_strength::note(
            "energy, gradient and dipole moment",
            &slope,
        ));
        Ok(())
    }

    /// Assemble the energy and the Cartesian gradient available on the state.
    /// A generated state built without derivative buffers provides energy only.
    pub fn calculate(
        &self,
        molecule: &Molecule,
        state: &ElectronicState,
    ) -> Result<CalculationResult> {
        self.calculate_impl(molecule, state, None)
    }

    /// [`Self::calculate`] with an optional design §12 (response caching and streaming (iv)) gradient stream.
    ///
    /// With `stream = None` this IS `calculate`, unchanged. With a stream,
    /// every leg that would contract a `3N`-long derivative family the state
    /// does not carry registers the adjoint it would have traced instead —
    /// `crate::calculator::streamed_periodic_gradient` runs the builders
    /// afterwards with those adjoints. A leg whose table IS present keeps
    /// reading it, so a materialized state never registers anything.
    pub(crate) fn calculate_impl(
        &self,
        molecule: &Molecule,
        state: &ElectronicState,
        mut stream: Option<&mut crate::calculator::GradientStream>,
    ) -> Result<CalculationResult> {
        let _scope = profiler::profile_scope("calculator.calculate");
        crate::diagnostics::rss_lap("calculate: start");
        if stream.is_none() && state.derivative_families_streamed {
            return Err(GxtbError::InvalidInput(
                "this state was converged for the STREAMED gradient \
                 (GeneratedScfOptions::derivative_streaming): its 3N-long derivative families \
                 were never built, so the legs that read them would drop out of the gradient \
                 silently. Take the energy and gradient from calculator::streamed_gradient, or \
                 regenerate the state with derivative_streaming = false"
                    .to_string(),
            ));
        }
        let nat = molecule.len();
        let charges = match &state.atomic_charges {
            Some(charges) => {
                if charges.len() != nat {
                    return Err(GxtbError::DimensionMismatch {
                        context: "ElectronicState::atomic_charges".to_string(),
                        expected: format!("{nat} charges"),
                        actual: format!("{} charges", charges.len()),
                    });
                }
                charges.clone()
            }
            None => vec![0.0; nat],
        };

        let coordination = self.coordination(molecule, state.nn_shift_view())?;
        let mut energy = EnergyBreakdown::default();
        let mut gradient = zero_gradient(nat);
        let mut charge_shell_adjoint = state
            .charge_shell_charges
            .as_ref()
            .map(|charges| vec![0.0; charges.len()]);
        let mut debug_gradient_previous = if crate::diagnostics::flag("DIAG_PRINT_GRADIENT_BLOCKS")
        {
            Some(gradient.clone())
        } else {
            None
        };

        let mut term_scaler = TermScaler::new(&self.options.term_scales, nat);

        if self.options.include_increment {
            let numbers = molecule.atomic_numbers();
            energy.increment = e_increment_per_atom(
                &numbers,
                &self.parameters.gxtb_with_shifts(state.nn_shift_view()),
            )?;
        }
        if let Some(scaler) = &mut term_scaler {
            scaler.apply("increment", &mut [&mut energy.increment], &mut gradient);
        }

        if self.options.include_repulsion {
            let _scope = profiler::profile_scope("calculator.repulsion");
            let rep = self.repulsion_energy_gradient(
                molecule,
                &charges,
                &coordination,
                state.nn_shift_view(),
            )?;
            energy.repulsion = rep.energy;
            for (lhs, rhs) in gradient.iter_mut().zip(rep.gradient.iter()) {
                lhs[0] += rhs[0];
                lhs[1] += rhs[1];
                lhs[2] += rhs[2];
            }
            debug_gradient_snapshot("repulsion_direct", &mut debug_gradient_previous, &gradient);
            if !crate::diagnostics::env_flag("DIAG_NO_REP_CHARGE_RESPONSE") {
                if let Some(charge_derivatives) = &state.charge_atom_derivatives {
                    add_atom_charge_response_gradient(
                        &mut gradient,
                        &rep.charge_potential,
                        charge_derivatives,
                    )?;
                } else if let Some(stream) = stream.as_deref_mut() {
                    // design §12 (response caching and streaming (iv)): a streamed state carries no `dq/dR`;
                    // the potential folds into the `∂S` adjoint instead.
                    stream
                        .add_charge_potential("repulsion charge response", &rep.charge_potential)?;
                }
            }
        }
        if let Some(scaler) = &mut term_scaler {
            scaler.apply("repulsion", &mut [&mut energy.repulsion], &mut gradient);
        }
        debug_gradient_snapshot("repulsion", &mut debug_gradient_previous, &gradient);

        if let Some(density) = &state.density {
            // The recompute branch rebuilds H0 from molecular pair distances;
            // periodic states fall through to tr(P·H0_Γ) with the folded H0.
            if molecule.cell().is_none()
                && let (
                    Some(scaled_overlap),
                    Some(ao_shell),
                    Some(shells),
                    Some(interatomic_distances),
                ) = (
                    &state.h0_scaled_overlap,
                    &state.h0_ao_shell,
                    &state.h0_shells,
                    &state.h0_interatomic_distances,
                )
            {
                let empty_matrix_derivatives: Vec<Matrix> = Vec::new();
                let empty_level_derivatives: Vec<Vec<f64>> = Vec::new();
                let scaled_overlap_derivatives = state
                    .h0_scaled_overlap_derivatives
                    .as_ref()
                    .unwrap_or(&empty_matrix_derivatives);
                let distance_derivatives = state.h0_pair_distance_derivatives.as_ref();
                let shell_level_derivatives = state
                    .h0_shell_level_derivatives
                    .as_ref()
                    .unwrap_or(&empty_level_derivatives);
                if scaled_overlap_derivatives.is_empty()
                    && distance_derivatives.is_none()
                    && shell_level_derivatives.is_empty()
                {
                    energy.eht_h0 = eht_energy_gradient_components(
                        density,
                        scaled_overlap,
                        ao_shell,
                        shells,
                        interatomic_distances,
                        &[],
                        None,
                        &[],
                    )?
                    .energy;
                } else {
                    let eht = eht_energy_cartesian_gradient(
                        density,
                        scaled_overlap,
                        ao_shell,
                        shells,
                        interatomic_distances,
                        nat,
                        scaled_overlap_derivatives,
                        distance_derivatives,
                        shell_level_derivatives,
                    )?;
                    if scaled_overlap_derivatives.is_empty()
                        && let Some(stream) = stream.as_deref_mut()
                    {
                        // design §12 (response caching and streaming (iv)), molecular: the distance and
                        // shell-level chains above are complete; the
                        // `tr(A·∂S̃_c)` leg the missing family would have
                        // carried is registered instead, with the SAME adjoint
                        // `A_μν = P_μν · ∂H_μν/∂S̃_μν` the materialized trace uses.
                        stream.add_adjoint(
                            crate::integrals::DerivativeFamily::ScaledOverlap,
                            "EHT tr(A·dS~)",
                            &eht.overlap_adjoint,
                            1.0,
                        )?;
                    }
                    energy.eht_h0 = eht.energy;
                    for (lhs, rhs) in gradient.iter_mut().zip(eht.gradient.iter()) {
                        lhs[0] += rhs[0];
                        lhs[1] += rhs[1];
                        lhs[2] += rhs[2];
                    }
                }
            } else if let Some(h0) = &state.h0_hamiltonian {
                // Periodic Γ fold: the folded dH0_Γ (when present) carries
                // the FULL product rule, so the generic tr(P·dM) route
                // applies (PBC Phase 7).
                match &state.h0_hamiltonian_derivatives {
                    Some(derivatives) if !derivatives.is_empty() => {
                        let eht =
                            h0_matrix_energy_cartesian_gradient(density, h0, nat, derivatives)?;
                        energy.eht_h0 = eht.energy;
                        for (lhs, rhs) in gradient.iter_mut().zip(eht.gradient.iter()) {
                            lhs[0] += rhs[0];
                            lhs[1] += rhs[1];
                            lhs[2] += rhs[2];
                        }
                    }
                    _ => {
                        if let Some(stream) = stream.as_deref_mut() {
                            // `h0_matrix_energy_gradient_components` traces the
                            // density against `dH0_c`; the density IS the adjoint.
                            stream.add_h0_adjoint("H0_Γ tr(P·dH0)", density)?;
                        }
                        energy.eht_h0 = h0_energy(density, h0)?;
                    }
                }
            }

            if let Some(anisotropy) = &state.h0_anisotropy {
                let empty_anisotropy_derivatives: Vec<Matrix> = Vec::new();
                let anisotropy_derivatives = state
                    .h0_anisotropy_derivatives
                    .as_ref()
                    .unwrap_or(&empty_anisotropy_derivatives);
                if anisotropy_derivatives.is_empty() {
                    if let Some(stream) = stream.as_deref_mut() {
                        // `tr(P·dA_c)`: the density is the adjoint.
                        stream.add_adjoint(
                            crate::integrals::DerivativeFamily::H0Anisotropy,
                            "H0 anisotropy tr(P·dA)",
                            density,
                            1.0,
                        )?;
                    }
                    energy.eht_h0 += h0_energy(density, anisotropy)?;
                } else {
                    let anis = h0_matrix_energy_cartesian_gradient(
                        density,
                        anisotropy,
                        nat,
                        anisotropy_derivatives,
                    )?;
                    energy.eht_h0 += anis.energy;
                    for (lhs, rhs) in gradient.iter_mut().zip(anis.gradient.iter()) {
                        lhs[0] += rhs[0];
                        lhs[1] += rhs[1];
                        lhs[2] += rhs[2];
                    }
                }
            }
        }
        if let Some(scaler) = &mut term_scaler {
            scaler.apply("eht_h0", &mut [&mut energy.eht_h0], &mut gradient);
        }
        debug_gradient_snapshot("h0", &mut debug_gradient_previous, &gradient);

        if let (Some(shell_charges), Some(shell_atoms), Some(mu_shell)) = (
            &state.charge_shell_charges,
            &state.charge_shell_atoms,
            &state.charge_first_order_mu,
        ) {
            let kdis = state.charge_first_order_kdis.ok_or_else(|| {
                GxtbError::MissingParameter("charge_first_order_kdis".to_string())
            })?;
            let kx = state
                .charge_first_order_kx
                .ok_or_else(|| GxtbError::MissingParameter("charge_first_order_kx".to_string()))?;
            let ks = state
                .charge_first_order_ks
                .ok_or_else(|| GxtbError::MissingParameter("charge_first_order_ks".to_string()))?;
            let first = if let Some(mu_derivatives) = &state.charge_first_order_mu_derivatives {
                first_order_onsite_energy_potential_gradient_with_mu_derivatives(
                    shell_charges,
                    &charges,
                    shell_atoms,
                    mu_shell,
                    mu_derivatives,
                    kdis,
                    kx,
                    ks,
                )?
            } else {
                let base = first_order_onsite_energy_potential(
                    shell_charges,
                    &charges,
                    shell_atoms,
                    mu_shell,
                    kdis,
                    kx,
                    ks,
                )?;
                crate::formula::FirstOrderOnsiteGradientResult {
                    energy: base.energy,
                    shell_potential: base.shell_potential,
                    atom_charge_adjoint: base.atom_charge_adjoint,
                    gradient: vec![[0.0; 3]; nat],
                }
            };
            energy.first_order_charge += first.energy;
            add_shell_adjoint(&mut charge_shell_adjoint, &first.shell_potential)?;
            add_atom_adjoint_to_shells(
                &mut charge_shell_adjoint,
                &first.atom_charge_adjoint,
                shell_atoms,
            )?;
            for (lhs, rhs) in gradient.iter_mut().zip(first.gradient.iter()) {
                lhs[0] += rhs[0];
                lhs[1] += rhs[1];
                lhs[2] += rhs[2];
            }
        }
        debug_gradient_snapshot(
            "charge_first_onsite",
            &mut debug_gradient_previous,
            &gradient,
        );

        if state.charge_first_order_offsite_enabled.unwrap_or(false)
            && let (Some(shell_charges), Some(delta_reference), Some(gamma2)) = (
                &state.charge_shell_charges,
                &state.charge_first_order_delta_reference,
                &state.charge_gamma2,
            )
        {
            let empty_gamma_derivatives: Vec<Matrix> = Vec::new();
            let gamma_derivatives = state
                .charge_gamma2_derivatives
                .as_ref()
                .unwrap_or(&empty_gamma_derivatives);
            let shell_atoms = state.charge_shell_atoms.as_deref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "first-order offsite charge term requires shell atom ownership".to_string(),
                )
            })?;
            let first_offsite = first_order_offsite_energy_potential_gradient_with_atoms(
                shell_charges,
                shell_atoms,
                delta_reference,
                gamma2,
                gamma_derivatives,
            )?;
            energy.first_order_charge += first_offsite.energy;
            add_shell_adjoint(&mut charge_shell_adjoint, &first_offsite.shell_potential)?;
            if gamma_derivatives.is_empty()
                && let Some(stream) = stream.as_deref_mut()
            {
                // `−Σ_{atom(i)≠atom(j)} q_i Δρ_j dγ[j,i]`: the adjoint is
                // `A[j,i] = −q_i Δρ_j` on different-atom pairs.
                let nshell = shell_charges.len();
                let mut adjoint = Matrix::zeros(nshell, nshell);
                for i in 0..nshell {
                    for j in 0..nshell {
                        if shell_atoms[i] == shell_atoms[j] {
                            continue;
                        }
                        adjoint[(j, i)] = -shell_charges[i] * delta_reference[j];
                    }
                }
                stream.add_adjoint(
                    crate::integrals::DerivativeFamily::ChargeGamma2,
                    "first-order offsite charge",
                    &adjoint,
                    1.0,
                )?;
            }
            if !first_offsite.gradient_components.is_empty() {
                add_gradient_components(
                    &mut gradient,
                    nat,
                    &first_offsite.gradient_components,
                    "first-order offsite charge gradient",
                )?;
            }
        }
        debug_gradient_snapshot(
            "charge_first_offsite",
            &mut debug_gradient_previous,
            &gradient,
        );

        if let (Some(shell_charges), Some(gamma2)) =
            (&state.charge_shell_charges, &state.charge_gamma2)
        {
            let empty_gamma_derivatives: Vec<Matrix> = Vec::new();
            let gamma_derivatives = state
                .charge_gamma2_derivatives
                .as_ref()
                .unwrap_or(&empty_gamma_derivatives);
            if gamma_derivatives.is_empty() {
                let second = second_order_charge_energy_potential(shell_charges, gamma2)?;
                energy.second_order_charge = second.energy;
                add_shell_adjoint(&mut charge_shell_adjoint, &second.shell_potential)?;
                if let Some(stream) = stream.as_deref_mut() {
                    // `½ Σ_ij q_i dγ_ij q_j`: the adjoint is `½ q qᵀ`.
                    let nshell = shell_charges.len();
                    let mut adjoint = Matrix::zeros(nshell, nshell);
                    for i in 0..nshell {
                        for j in 0..nshell {
                            adjoint[(i, j)] = 0.5 * shell_charges[i] * shell_charges[j];
                        }
                    }
                    stream.add_adjoint(
                        crate::integrals::DerivativeFamily::ChargeGamma2,
                        "second-order charge ½ q·dγ·q",
                        &adjoint,
                        1.0,
                    )?;
                }
            } else {
                let second = second_order_charge_energy_potential_gradient(
                    shell_charges,
                    gamma2,
                    gamma_derivatives,
                )?;
                energy.second_order_charge = second.energy;
                add_shell_adjoint(&mut charge_shell_adjoint, &second.shell_potential)?;
                add_gradient_components(
                    &mut gradient,
                    nat,
                    &second.gradient_components,
                    "second-order charge gradient",
                )?;
            }
        }
        debug_gradient_snapshot("charge_second", &mut debug_gradient_previous, &gradient);

        if state.charge_second_order_reference_enabled.unwrap_or(false)
            && let (Some(shell_charges), Some(shell_atoms), Some(delta_reference), Some(gamma2)) = (
                &state.charge_shell_charges,
                &state.charge_shell_atoms,
                &state.charge_first_order_delta_reference,
                &state.charge_gamma2,
            )
        {
            let empty_gamma_derivatives: Vec<Matrix> = Vec::new();
            let gamma_derivatives = state
                .charge_gamma2_derivatives
                .as_ref()
                .unwrap_or(&empty_gamma_derivatives);
            let reference = reference_offsite_energy_potential_gradient_with_atoms(
                shell_charges,
                shell_atoms,
                delta_reference,
                gamma2,
                gamma_derivatives,
            )?;
            energy.second_order_charge += reference.energy;
            add_shell_adjoint(&mut charge_shell_adjoint, &reference.shell_potential)?;
            if gamma_derivatives.is_empty()
                && let Some(stream) = stream.as_deref_mut()
            {
                // `+Σ_{atom(i)≠atom(j)} q_i ρref_j dγ[j,i]`.
                let nshell = shell_charges.len();
                let mut adjoint = Matrix::zeros(nshell, nshell);
                for i in 0..nshell {
                    for j in 0..nshell {
                        if shell_atoms[i] == shell_atoms[j] {
                            continue;
                        }
                        adjoint[(j, i)] = shell_charges[i] * delta_reference[j];
                    }
                }
                stream.add_adjoint(
                    crate::integrals::DerivativeFamily::ChargeGamma2,
                    "second-order reference offsite charge",
                    &adjoint,
                    1.0,
                )?;
            }
            if !reference.gradient_components.is_empty() {
                add_gradient_components(
                    &mut gradient,
                    nat,
                    &reference.gradient_components,
                    "second-order reference charge gradient",
                )?;
            }
        }
        debug_gradient_snapshot(
            "charge_second_reference",
            &mut debug_gradient_previous,
            &gradient,
        );

        if state.charge_third_order_onsite_enabled.unwrap_or(true)
            && let (Some(shell_charges), Some(shell_atoms), Some(gamma3_shell)) = (
                &state.charge_shell_charges,
                &state.charge_shell_atoms,
                &state.charge_gamma3_shell,
            )
        {
            let third = third_order_onsite_shell_energy_potential(
                shell_charges,
                &charges,
                shell_atoms,
                gamma3_shell,
            )?;
            energy.third_order_charge += third.energy;
            add_shell_adjoint(&mut charge_shell_adjoint, &third.shell_potential)?;
            if let Some(gamma3_derivatives) = &state.charge_gamma3_shell_derivatives
                && !gamma3_derivatives.is_empty()
            {
                let components = third_order_onsite_shell_gradient(
                    shell_charges,
                    &charges,
                    shell_atoms,
                    gamma3_derivatives,
                )?;
                add_gradient_components(
                    &mut gradient,
                    nat,
                    &components,
                    "third-order onsite charge gradient",
                )?;
            }
        }
        debug_gradient_snapshot(
            "charge_third_onsite",
            &mut debug_gradient_previous,
            &gradient,
        );

        if let (Some(shell_charges), Some(shell_atoms), Some(gamma3_shell), Some(tau3)) = (
            &state.charge_shell_charges,
            &state.charge_shell_atoms,
            &state.charge_gamma3_shell,
            &state.charge_tau3,
        ) {
            if let Some(tau3_derivatives) = &state.charge_tau3_derivatives
                && !tau3_derivatives.is_empty()
            {
                let third = third_order_twobody_energy_potential_gradient(
                    shell_charges,
                    &charges,
                    shell_atoms,
                    gamma3_shell,
                    tau3,
                    tau3_derivatives,
                )?;
                energy.third_order_charge += third.energy;
                add_shell_adjoint(&mut charge_shell_adjoint, &third.shell_potential)?;
                add_gradient_components(
                    &mut gradient,
                    nat,
                    &third.gradient_components,
                    "third-order twobody charge gradient",
                )?;
            } else {
                let third = third_order_twobody_energy_potential(
                    shell_charges,
                    &charges,
                    shell_atoms,
                    gamma3_shell,
                    tau3,
                )?;
                energy.third_order_charge += third.energy;
                add_shell_adjoint(&mut charge_shell_adjoint, &third.shell_potential)?;
                if let Some(stream) = stream.as_deref_mut() {
                    // `(1/3) Σ_ab γ₃_a q_a² dτ[a,b] q_b` (third_order_twobody_
                    // energy_potential_gradient): `A[a,b] = γ₃_a q_a² q_b / 3`.
                    let nshell = shell_charges.len();
                    let mut adjoint = Matrix::zeros(nshell, nshell);
                    for a in 0..nshell {
                        let w_a = gamma3_shell[a] * shell_charges[a] * shell_charges[a];
                        for b in 0..nshell {
                            adjoint[(a, b)] = w_a * shell_charges[b] / 3.0;
                        }
                    }
                    stream.add_adjoint(
                        crate::integrals::DerivativeFamily::ChargeTau3,
                        "third-order two-body charge",
                        &adjoint,
                        1.0,
                    )?;
                }
            }
        }
        debug_gradient_snapshot(
            "charge_third_twobody",
            &mut debug_gradient_previous,
            &gradient,
        );

        if let (Some(gamma4), Some(shell_charges)) = (
            &state.charge_gamma4_shells,
            state.charge_shell_charges.as_deref(),
        ) {
            // Shell-resolved fourth order: E4 = sum_sh gamma4_sh q_sh^4 / 24.
            // gamma4 is geometry-independent, so the Cartesian gradient flows
            // entirely through the shell adjoint / Mulliken overlap response.
            let fourth = fourth_order_charge_energy_potential(shell_charges, gamma4)?;
            energy.fourth_order_charge = fourth.energy;
            if charge_shell_adjoint.is_some() {
                add_shell_adjoint(&mut charge_shell_adjoint, &fourth.atom_potential)?;
            }
        }
        debug_gradient_snapshot("charge_fourth", &mut debug_gradient_previous, &gradient);

        if let (Some(density), Some(overlap_derivatives), Some(ao_shell), Some(shell_adjoint)) = (
            &state.density,
            &state.overlap_derivatives,
            &state.h0_ao_shell,
            charge_shell_adjoint.as_ref(),
        ) && !overlap_derivatives.is_empty()
        {
            add_mulliken_shell_overlap_response_gradient(
                &mut gradient,
                density,
                overlap_derivatives,
                ao_shell,
                shell_adjoint,
                nat,
            )?;
        } else if let (Some(density), Some(ao_shell), Some(shell_adjoint), Some(stream)) = (
            &state.density,
            &state.h0_ao_shell,
            charge_shell_adjoint.as_ref(),
            stream.as_deref_mut(),
        ) {
            // The same `−Σ v_{s(μ)} P_μν ∂S_c[μν]` as the call above, with
            // the shell potential folded into the adjoint's rows.
            stream.add_shell_weighted_density(
                "Mulliken shell response",
                density,
                ao_shell,
                shell_adjoint,
                -1.0,
            )?;
        }
        debug_gradient_snapshot(
            "charge_mulliken_response",
            &mut debug_gradient_previous,
            &gradient,
        );
        if let Some(scaler) = &mut term_scaler {
            scaler.apply(
                "charge",
                &mut [
                    &mut energy.first_order_charge,
                    &mut energy.second_order_charge,
                    &mut energy.third_order_charge,
                    &mut energy.fourth_order_charge,
                ],
                &mut gradient,
            );
        }
        debug_gradient_snapshot("charge", &mut debug_gradient_previous, &gradient);
        crate::diagnostics::rss_lap("calculate: after the charge legs");

        // Set by the ACP ENERGY leg and consumed by the Hamiltonian-response leg
        // below, so one replay of the rank-2 pieces serves both traces.
        let mut acp_pieces_energy_adjoint: Option<Matrix> = None;
        if let (Some(density), Some(projector_overlap)) =
            (&state.density, &state.acp_projector_overlap)
        {
            let acp = if let Some(weights) = &state.acp_projector_weights {
                acp_energy_fock_weighted(projector_overlap, weights, density)?
            } else {
                acp_energy_fock(projector_overlap, density)?
            };
            energy.acp = acp.energy;
            if state.acp_projector_derivative_pieces.is_some() {
                // Deferred, not skipped: the Hamiltonian-response leg below
                // forms the SECOND adjoint against the same family, and one
                // replay of the pieces serves both. The two legs are still
                // added to `gradient` in their original order.
                acp_pieces_energy_adjoint = Some(acp.projector_overlap_adjoint.clone());
            } else if let Some(derivatives) = &state.acp_projector_overlap_derivatives {
                let acp_gradient = acp_cartesian_gradient_from_derivatives(
                    &acp.projector_overlap_adjoint,
                    nat,
                    derivatives,
                )?;
                for (lhs, rhs) in gradient.iter_mut().zip(acp_gradient.iter()) {
                    lhs[0] += rhs[0];
                    lhs[1] += rhs[1];
                    lhs[2] += rhs[2];
                }
            } else if let Some(stream) = stream.as_deref_mut() {
                stream.add_adjoint(
                    crate::integrals::DerivativeFamily::AcpProjector,
                    "ACP energy adjoint",
                    &acp.projector_overlap_adjoint,
                    1.0,
                )?;
            }
        }

        // design §12 (the scaling survey): the rank-2 route. Both ACP legs trace against the same
        // `∂B/∂R`, so the pieces are replayed ONCE and contracted against both
        // adjoints, in the legs' original order.
        if let Some(pieces) = &state.acp_projector_derivative_pieces {
            let hamiltonian_adjoint =
                match (&state.acp_projector_overlap, &state.acp_hamiltonian_adjoint) {
                    (Some(projector_overlap), Some(hamiltonian_adjoint)) => {
                        Some(if let Some(weights) = &state.acp_projector_weights {
                            crate::formula::acp::acp_hamiltonian_adjoint_weighted(
                                projector_overlap,
                                weights,
                                hamiltonian_adjoint,
                            )?
                        } else {
                            crate::formula::acp::acp_hamiltonian_adjoint(
                                projector_overlap,
                                hamiltonian_adjoint,
                            )?
                        })
                    }
                    _ => None,
                };
            let mut adjoints: Vec<&Matrix> = Vec::with_capacity(2);
            if let Some(energy_adjoint) = &acp_pieces_energy_adjoint {
                adjoints.push(energy_adjoint);
            }
            if let Some(adjoint) = &hamiltonian_adjoint {
                adjoints.push(adjoint);
            }
            if !adjoints.is_empty() {
                let traces = pieces.contract(&adjoints)?;
                for components in traces {
                    add_gradient_components(
                        &mut gradient,
                        nat,
                        &components,
                        "ACP projector-derivative contraction",
                    )?;
                }
            }
        } else if let (Some(projector_overlap), Some(hamiltonian_adjoint), Some(derivatives)) = (
            &state.acp_projector_overlap,
            &state.acp_hamiltonian_adjoint,
            &state.acp_projector_overlap_derivatives,
        ) {
            let response = if let Some(weights) = &state.acp_projector_weights {
                acp_hamiltonian_potential_gradient_weighted(
                    projector_overlap,
                    weights,
                    hamiltonian_adjoint,
                    derivatives,
                )?
            } else {
                acp_hamiltonian_potential_gradient(
                    projector_overlap,
                    hamiltonian_adjoint,
                    derivatives,
                )?
            };
            add_gradient_components(
                &mut gradient,
                nat,
                &response.gradient_components,
                "ACP Hamiltonian-adjoint Cartesian gradient",
            )?;
        } else if let (Some(projector_overlap), Some(hamiltonian_adjoint), Some(stream)) = (
            &state.acp_projector_overlap,
            &state.acp_hamiltonian_adjoint,
            stream.as_deref_mut(),
        ) {
            // The adjoint `acp_hamiltonian_potential_gradient(_weighted)`
            // forms before its trace, registered instead of traced.
            let adjoint = if let Some(weights) = &state.acp_projector_weights {
                crate::formula::acp::acp_hamiltonian_adjoint_weighted(
                    projector_overlap,
                    weights,
                    hamiltonian_adjoint,
                )?
            } else {
                crate::formula::acp::acp_hamiltonian_adjoint(
                    projector_overlap,
                    hamiltonian_adjoint,
                )?
            };
            stream.add_adjoint(
                crate::integrals::DerivativeFamily::AcpProjector,
                "ACP Hamiltonian adjoint",
                &adjoint,
                1.0,
            )?;
        }
        if let Some(scaler) = &mut term_scaler {
            scaler.apply("acp", &mut [&mut energy.acp], &mut gradient);
        }
        debug_gradient_snapshot("acp", &mut debug_gradient_previous, &gradient);

        if let (Some(multipoles), Some(cell)) = (&state.aes_atomic_multipoles, molecule.cell()) {
            // PBC Phase 6: the energy REPORT must use the same periodic AES
            // as the SCF (potential.rs). The molecular recomputation here was
            // home-pair-only — wrong magnitude AND mirror-asymmetric (caught
            // by the Phase 7 FD mirror gate; invisible to the molecular-limit
            // and size-extensivity gates, which it passes trivially).
            let _scope = profiler::profile_scope("calculator.aes");
            let positions: Vec<_> = molecule.atoms().iter().map(|atom| atom.position).collect();
            let (aes, scale_adjoint) =
                crate::formula::multipole::aes_energy_potential_scale_adjoint_periodic(
                    &positions, multipoles, cell,
                )?;
            energy.aes_multipole = aes.energy;
            // PBC Phase 7: fixed-moment (Hellmann–Feynman pair) gradient plus
            // the same response route as the molecular branch — the periodic
            // potential is the exact moment adjoint (Euler-identity gate) and
            // the S_mu chain uses the periodic scale adjoint.
            let fixed = crate::formula::aes_atomic_multipole_energy_gradient_periodic(
                &positions, multipoles, cell,
            )?;
            for (lhs, rhs) in gradient.iter_mut().zip(fixed.iter()) {
                lhs[0] += rhs[0];
                lhs[1] += rhs[1];
                lhs[2] += rhs[2];
            }
            if !crate::diagnostics::env_flag("DIAG_NO_AES_RESPONSE")
                && let Some(derivatives) = &state.aes_atomic_multipole_derivatives
            {
                let scale_adjoint =
                    (!crate::diagnostics::env_flag("DIAG_AES_NO_SMU_DERIV")).then_some(scale_adjoint);
                add_aes_atomic_multipole_response_gradient(
                    &mut gradient,
                    multipoles,
                    &aes,
                    derivatives,
                    scale_adjoint.as_deref(),
                )?;
                if let Some(stream) = stream.as_deref_mut() {
                    // A streamed state's `derivatives[c].charges` are zero (no
                    // `dq/dR` was built), so the charge leg of the call above
                    // contributed nothing; it is the potential folded here.
                    stream.add_charge_potential(
                        "AES charge potential (periodic)",
                        &aes.charge_potential,
                    )?;
                }
            }
        } else if let Some(multipoles) = &state.aes_atomic_multipoles {
            let _scope = profiler::profile_scope("calculator.aes");
            let positions: Vec<_> = molecule.atoms().iter().map(|atom| atom.position).collect();
            let aes = aes_atomic_multipole_energy_gradient(&positions, multipoles)?;
            let aes_potential = aes_atomic_multipole_energy_potential(&positions, multipoles);
            energy.aes_multipole = aes.energy;
            for (lhs, rhs) in gradient.iter_mut().zip(aes.gradient.iter()) {
                lhs[0] += rhs[0];
                lhs[1] += rhs[1];
                lhs[2] += rhs[2];
            }
            if !crate::diagnostics::env_flag("DIAG_NO_AES_RESPONSE")
                && let Some(derivatives) = &state.aes_atomic_multipole_derivatives
            {
                // The AES dipole-leg kernel scale S_mu(A) is CN-dependent, so its
                // geometry derivative is a genuine part of the AES force. It is ON by
                // default (verified against finite differences); DIAG_AES_NO_SMU_DERIV
                // restores the legacy behavior that omitted it.
                let scale_adjoint = if !crate::diagnostics::env_flag("DIAG_AES_NO_SMU_DERIV") {
                    Some(aes_atomic_multipole_dipole_scale_adjoint(
                        &positions, multipoles,
                    )?)
                } else {
                    None
                };
                add_aes_atomic_multipole_response_gradient(
                    &mut gradient,
                    multipoles,
                    &aes_potential,
                    derivatives,
                    scale_adjoint.as_deref(),
                )?;
                if let Some(stream) = stream.as_deref_mut() {
                    // As in the periodic branch: a streamed state's
                    // `derivatives[c].charges` are zero, so the charge leg of
                    // the call above contributed nothing; it is folded here.
                    stream.add_charge_potential(
                        "AES charge potential (molecular)",
                        &aes_potential.charge_potential,
                    )?;
                }
            }
        } else if let (Some(multipoles), Some(kernel)) = (&state.aes_multipoles, &state.aes_kernel)
        {
            let _scope = profiler::profile_scope("calculator.aes");
            let empty_kernel_derivatives = Vec::new();
            let empty_multipole_derivatives = Vec::new();
            let kernel_derivatives = state
                .aes_kernel_derivatives
                .as_ref()
                .unwrap_or(&empty_kernel_derivatives);
            let multipole_derivatives = state
                .aes_multipole_derivatives
                .as_ref()
                .unwrap_or(&empty_multipole_derivatives);
            if kernel_derivatives.is_empty() && multipole_derivatives.is_empty() {
                energy.aes_multipole =
                    aes_multipole_energy_potential_gradient(multipoles, kernel, &[], &[])?.energy;
            } else {
                let aes = aes_multipole_energy_cartesian_gradient(
                    multipoles,
                    kernel,
                    nat,
                    kernel_derivatives,
                    multipole_derivatives,
                )?;
                energy.aes_multipole = aes.energy;
                for (lhs, rhs) in gradient.iter_mut().zip(aes.gradient.iter()) {
                    lhs[0] += rhs[0];
                    lhs[1] += rhs[1];
                    lhs[2] += rhs[2];
                }
            }
        }
        if let Some(scaler) = &mut term_scaler {
            scaler.apply(
                "aes_multipole",
                &mut [&mut energy.aes_multipole],
                &mut gradient,
            );
        }
        debug_gradient_snapshot("aes", &mut debug_gradient_previous, &gradient);

        // Uniform external electric field: E = -F . mu with mu = sum_A q_A R_A
        // + sum_A mu_A. Direct position term plus the charge/multipole response
        // chains (the same channels every other charge-coupled term uses).
        if let Some(field) = state.electric_field.or(self.options.electric_field) {
            let mut field_energy = 0.0;
            let mut field_charge_potential = vec![0.0; nat];
            for (atom, charge) in charges.iter().enumerate() {
                let position = molecule.atoms()[atom].position;
                let potential =
                    -(field[0] * position[0] + field[1] * position[1] + field[2] * position[2]);
                field_charge_potential[atom] = potential;
                field_energy += charge * potential;
                for axis in 0..3 {
                    gradient[atom][axis] -= charge * field[axis];
                }
            }
            if let Some(charge_derivatives) = &state.charge_atom_derivatives {
                add_atom_charge_response_gradient(
                    &mut gradient,
                    &field_charge_potential,
                    charge_derivatives,
                )?;
            } else if let Some(stream) = stream.as_deref_mut() {
                stream.add_charge_potential(
                    "external field charge potential",
                    &field_charge_potential,
                )?;
            }
            if let Some(multipoles) = &state.aes_atomic_multipoles {
                for dipole in multipoles.dipoles.iter() {
                    field_energy -=
                        field[0] * dipole[0] + field[1] * dipole[1] + field[2] * dipole[2];
                }
                if let Some(derivatives) = &state.aes_atomic_multipole_derivatives {
                    let field_potential = crate::formula::AesAtomicMultipolePotential {
                        energy: 0.0,
                        charge_potential: vec![0.0; nat],
                        dipole_potential: vec![[-field[0], -field[1], -field[2]]; nat],
                        quadrupole_potential: vec![[[0.0; 3]; 3]; nat],
                    };
                    add_aes_atomic_multipole_response_gradient(
                        &mut gradient,
                        multipoles,
                        &field_potential,
                        derivatives,
                        None,
                    )?;
                }
            }
            energy.external_field = field_energy;
        }
        if let Some(scaler) = &mut term_scaler {
            scaler.apply(
                "external_field",
                &mut [&mut energy.external_field],
                &mut gradient,
            );
        }
        debug_gradient_snapshot("external_field", &mut debug_gradient_previous, &gradient);

        // ALPB implicit solvation. Two gradient routes, the same pair the
        // external-field channel above uses:
        //
        //   1. the explicit geometry derivative at FIXED charges (Born radii,
        //      surface areas, pair distances and the shape descriptor all move),
        //   2. the Mulliken-charge response `Σ_A (∂G/∂q_A)(dq_A/dR)`.
        //
        // Route 2 is NOT covered by Hellmann–Feynman: `dq/dR` here is the
        // EXPLICIT overlap-derivative part at fixed density, which no
        // variational argument removes. Dropping it leaves a smooth, plausible,
        // wrong force — the same defect the field channel would have without
        // its `add_atom_charge_response_gradient` call.
        if let Some(request) = state.solvation.as_ref() {
            let positions: Vec<[f64; 3]> =
                molecule.atoms().iter().map(|atom| atom.position).collect();
            let atomic_numbers: Vec<u8> = molecule
                .atoms()
                .iter()
                .map(|atom| atom.atomic_number)
                .collect();
            let solvation_state =
                crate::solvation::build_solvation_state(request, &positions, &atomic_numbers)?;
            energy.solvation = solvation_state.energy(&charges);
            let fixed_charge_gradient = crate::solvation::solvation_gradient(
                request,
                &positions,
                &atomic_numbers,
                &charges,
            )?;
            for (target, term) in gradient.iter_mut().zip(fixed_charge_gradient.iter()) {
                for axis in 0..3 {
                    target[axis] += term[axis];
                }
            }
            if let Some(charge_derivatives) = &state.charge_atom_derivatives {
                add_atom_charge_response_gradient(
                    &mut gradient,
                    &solvation_state.charge_potential(&charges),
                    charge_derivatives,
                )?;
            } else if let Some(stream) = stream.as_deref_mut() {
                stream.add_charge_potential(
                    "solvation charge potential",
                    &solvation_state.charge_potential(&charges),
                )?;
            }
        }
        if let Some(scaler) = &mut term_scaler {
            scaler.apply("solvation", &mut [&mut energy.solvation], &mut gradient);
        }
        debug_gradient_snapshot("solvation", &mut debug_gradient_previous, &gradient);

        // The charge- and spin-reading correction of an NN model, at fixed
        // `Δp` and fixed network features: only the populations move here. The
        // geometry inside the network is the chain of `nn::driver`.
        if let Some(density) = state.nn_shifts.as_ref().and_then(|s| s.density()) {
            let moments = match (&state.spin_moments, &state.charge_shell_atoms) {
                (Some(shells), Some(atoms)) => {
                    crate::scf::mulliken_atomic_charges(shells, atoms, nat)?
                }
                _ => vec![0.0; nat],
            };
            let correction = density.evaluate(&charges, &moments)?;
            energy.nn_density = correction.energy;
            if let Some(charge_derivatives) = &state.charge_atom_derivatives {
                add_atom_charge_response_gradient(
                    &mut gradient,
                    &correction.charge_potential,
                    charge_derivatives,
                )?;
            } else if let Some(stream) = stream.as_deref_mut() {
                stream.add_charge_potential(
                    "NN density-head charge potential",
                    &correction.charge_potential,
                )?;
            }
            if let (Some(shell_derivatives), Some(atoms)) =
                (&state.spin_moment_derivatives, &state.charge_shell_atoms)
            {
                for (derivatives, &atom) in shell_derivatives.iter().zip(atoms) {
                    for (target, derivative) in gradient.iter_mut().zip(derivatives) {
                        for axis in 0..3 {
                            target[axis] += correction.spin_potential[atom] * derivative[axis];
                        }
                    }
                }
            }
        }
        debug_gradient_snapshot("nn_density", &mut debug_gradient_previous, &gradient);

        if let (Some(moments), Some(coupling)) = (&state.spin_moments, &state.spin_coupling) {
            let nshell = moments.len();
            if coupling.len() != nshell * nshell {
                return Err(GxtbError::DimensionMismatch {
                    context: "ElectronicState::spin_coupling".to_string(),
                    expected: format!("{} spin coupling values", nshell * nshell),
                    actual: format!("{} spin coupling values", coupling.len()),
                });
            }
            let computed_spin_moment_derivatives = if state.spin_moment_derivatives.is_none() {
                if let (
                    Some(alpha_density),
                    Some(beta_density),
                    Some(overlap_derivatives),
                    Some(ao_shell),
                ) = (
                    &state.alpha_density,
                    &state.beta_density,
                    &state.overlap_derivatives,
                    &state.h0_ao_shell,
                ) && !overlap_derivatives.is_empty()
                {
                    Some(crate::integrals::build_spin_moment_derivatives_from_densities(
                        alpha_density,
                        beta_density,
                        overlap_derivatives,
                        ao_shell,
                        nshell,
                        nat,
                    )?)
                } else {
                    None
                }
            } else {
                None
            };
            let spin_moment_derivatives = state
                .spin_moment_derivatives
                .as_deref()
                .or(computed_spin_moment_derivatives.as_deref());
            let spin =
                spin_energy_potential_gradient(moments, coupling, nat, spin_moment_derivatives)?;
            energy.spin = spin.energy;
            for (lhs, rhs) in gradient.iter_mut().zip(spin.gradient.iter()) {
                lhs[0] += rhs[0];
                lhs[1] += rhs[1];
                lhs[2] += rhs[2];
            }
        }
        if let Some(scaler) = &mut term_scaler {
            scaler.apply("spin", &mut [&mut energy.spin], &mut gradient);
        }
        debug_gradient_snapshot("spin", &mut debug_gradient_previous, &gradient);

        let mut used_unified_exchange = false;
        // design §12 (response caching and streaming (iv)): the route gate is `ElectronicState::
        // unified_exchange_inputs` and NOT a second copy of the seven-field
        // pattern, because `integrals::build_generated_cycle` reads the same
        // predicate to decide which derivative families to build.
        if let Some(UnifiedExchangeInputs {
            density,
            overlap,
            gamma,
            bocorr,
            lambda,
            ao_shell,
            h0_shells,
        }) = state.unified_exchange_inputs()
        {
            let _scope = profiler::profile_scope("calculator.unified_exchange");
            let shell_atoms: Vec<usize> = h0_shells.iter().map(|shell| shell.atom).collect();
            let ao_atom: Vec<usize> = ao_shell
                .iter()
                .map(|&shell| {
                    shell_atoms.get(shell).copied().ok_or_else(|| {
                        GxtbError::InvalidInput(format!(
                            "AO references shell {shell}, but only {} shells are available",
                            shell_atoms.len()
                        ))
                    })
                })
                .collect::<Result<_>>()?;
            let shell_rep = representative_ao_per_shell(ao_shell, h0_shells.len())?;
            let atom_rep = representative_ao_per_atom(&ao_atom)?;
            let g_shell = reduce_ao_matrix_by_representatives(gamma, &shell_rep)?;
            let k_atom = reduce_ao_matrix_by_representatives(bocorr, &atom_rep)?;
            let shell_lambda = reduce_ao_matrix_by_representatives(lambda, &shell_rep)?;
            let mut shell_ao_count = vec![0usize; h0_shells.len()];
            for &shell in ao_shell {
                shell_ao_count[shell] += 1;
            }
            let mut ri = vec![0.0; h0_shells.len()];
            for shell in 0..h0_shells.len() {
                let lang = (shell_ao_count[shell].saturating_sub(1) / 2) as f64;
                ri[shell] = shell_lambda[(shell, shell)] / (2.0 * (2.0 * lang + 1.0));
            }
            let unified = kfock_unified_with_adjoint(
                density,
                overlap,
                &g_shell,
                &k_atom,
                &shell_lambda,
                &ri,
                ao_shell,
                &ao_atom,
            )?;
            // design §12 (the scaling survey) (memory): the result is taken apart by MOVE — its
            // adjoints were cloned and the whole result (the Fock included,
            // which nothing below reads) kept alive to the end of the block.
            let unified_energy = unified.energy;
            let unified_ri_adjoint = unified.ri_adjoint;
            let mut exchange_energy = unified_energy;
            let mut exchange_overlap_adjoint = unified.overlap_adjoint;
            let mut exchange_gamma_adjoint = unified.gamma_adjoint;
            let mut exchange_bocorr_adjoint = unified.bocorr_adjoint;
            let mut exchange_lambda_total_adjoint = unified.lambda_adjoint;
            drop(unified.fock);
            let add_ri_adjoint = |lambda_adjoint: &mut Matrix, ri_adjoint: &[f64]| {
                for shell in 0..h0_shells.len() {
                    let lang = (shell_ao_count[shell].saturating_sub(1) / 2) as f64;
                    lambda_adjoint[(shell, shell)] +=
                        ri_adjoint[shell] / (2.0 * (2.0 * lang + 1.0));
                }
            };
            add_ri_adjoint(&mut exchange_lambda_total_adjoint, &unified_ri_adjoint);
            drop(unified_ri_adjoint);
            energy.onsite_ofx = 0.0;
            energy.onsite_vsh = 0.0;
            used_unified_exchange = true;
            let spin_unified = if let (Some(alpha_density), Some(beta_density)) =
                (&state.alpha_density, &state.beta_density)
            {
                let alpha_unified = kfock_unified_with_adjoint(
                    alpha_density,
                    overlap,
                    &g_shell,
                    &k_atom,
                    &shell_lambda,
                    &ri,
                    ao_shell,
                    &ao_atom,
                )?;
                let beta_unified = kfock_unified_with_adjoint(
                    beta_density,
                    overlap,
                    &g_shell,
                    &k_atom,
                    &shell_lambda,
                    &ri,
                    ao_shell,
                    &ao_atom,
                )?;
                if crate::diagnostics::flag("DIAG_EXCHANGE_SPIN_VARIANTS") {
                    let spin_sum = alpha_unified.energy + beta_unified.energy;
                    eprintln!(
                        "EXCHANGE_SPIN_VARIANTS total={:.12e} spin_sum={:.12e} spin_double={:.12e}",
                        unified_energy,
                        spin_sum,
                        2.0 * spin_sum
                    );
                }
                Some((alpha_unified, beta_unified))
            } else {
                None
            };
            if let Some((alpha_unified, beta_unified)) = spin_unified {
                exchange_energy = 2.0 * (alpha_unified.energy + beta_unified.energy);
                // Each assignment drops the closed-shell value it replaces
                // before the next one is formed, and each spin Fock goes as
                // soon as the spin results are unpacked.
                drop(alpha_unified.fock);
                drop(beta_unified.fock);
                exchange_overlap_adjoint = alpha_unified.overlap_adjoint.scaled(2.0);
                exchange_overlap_adjoint.add_scaled_assign(&beta_unified.overlap_adjoint, 2.0)?;
                drop(alpha_unified.overlap_adjoint);
                drop(beta_unified.overlap_adjoint);
                exchange_gamma_adjoint = alpha_unified.gamma_adjoint.scaled(2.0);
                exchange_gamma_adjoint.add_scaled_assign(&beta_unified.gamma_adjoint, 2.0)?;
                exchange_bocorr_adjoint = alpha_unified.bocorr_adjoint.scaled(2.0);
                exchange_bocorr_adjoint.add_scaled_assign(&beta_unified.bocorr_adjoint, 2.0)?;

                let mut alpha_lambda_total_adjoint = alpha_unified.lambda_adjoint;
                add_ri_adjoint(&mut alpha_lambda_total_adjoint, &alpha_unified.ri_adjoint);
                let mut beta_lambda_total_adjoint = beta_unified.lambda_adjoint;
                add_ri_adjoint(&mut beta_lambda_total_adjoint, &beta_unified.ri_adjoint);
                exchange_lambda_total_adjoint = alpha_lambda_total_adjoint.scaled(2.0);
                exchange_lambda_total_adjoint.add_scaled_assign(&beta_lambda_total_adjoint, 2.0)?;
            }
            energy.fock_mfx = exchange_energy;

            if let Some(stream) = stream.as_deref_mut()
                && state
                    .overlap_derivatives
                    .as_ref()
                    .is_none_or(|table| table.is_empty())
            {
                // The `exchange_overlap_adjoint.trace_product(dS_c)` of the
                // loop below, registered instead of traced.
                stream.add_overlap_adjoint(
                    "unified exchange overlap adjoint",
                    &exchange_overlap_adjoint,
                    1.0,
                )?;
                // The representative-trace legs of the loop below, in the
                // families' own index spaces (shell for γ_MFX, atom for
                // BOCORR): `trace_representative_derivative` reads the
                // AO-expanded table at one representative AO per shell/atom,
                // which is exactly the shell/atom-level element.
                if state
                    .mfx_gamma_derivatives
                    .as_ref()
                    .is_none_or(|table| table.is_empty())
                {
                    stream.add_adjoint(
                        crate::integrals::DerivativeFamily::MfxGamma,
                        "unified exchange MFX-gamma adjoint",
                        &exchange_gamma_adjoint,
                        1.0,
                    )?;
                }
                if state
                    .mfx_bocorr_derivatives
                    .as_ref()
                    .is_none_or(|table| table.is_empty())
                {
                    stream.add_adjoint(
                        crate::integrals::DerivativeFamily::MfxBocorr,
                        "unified exchange BOCORR adjoint",
                        &exchange_bocorr_adjoint,
                        1.0,
                    )?;
                }
            }

            for component in 0..(3 * nat) {
                let mut component_gradient = 0.0;
                if let Some(overlap_derivatives) = &state.overlap_derivatives
                    && let Some(derivative) = overlap_derivatives.get(component)
                {
                    component_gradient += exchange_overlap_adjoint.trace_product(derivative)?;
                }
                if let Some(gamma_derivatives) = &state.mfx_gamma_derivatives
                    && let Some(derivative) = gamma_derivatives.get(component)
                {
                    component_gradient += trace_representative_derivative(
                        &exchange_gamma_adjoint,
                        derivative,
                        &shell_rep,
                    );
                }
                if let Some(bocorr_derivatives) = &state.mfx_bocorr_derivatives
                    && let Some(derivative) = bocorr_derivatives.get(component)
                {
                    component_gradient += trace_representative_derivative(
                        &exchange_bocorr_adjoint,
                        derivative,
                        &atom_rep,
                    );
                }
                if let Some(lambda_derivatives) = &state.ofx_lambda_derivatives
                    && let Some(derivative) = lambda_derivatives.get(component)
                {
                    component_gradient += trace_representative_derivative(
                        &exchange_lambda_total_adjoint,
                        derivative,
                        &shell_rep,
                    );
                }
                gradient[component / 3][component % 3] += component_gradient;
            }

            if let (Some(base_lambda), Some(kq)) = (&state.ofx_lambda_base, &state.ofx_kq)
                && (state
                    .overlap_derivatives
                    .as_ref()
                    .is_some_and(|table| !table.is_empty())
                    || stream.is_some())
            {
                let base_shell_lambda =
                    reduce_ao_matrix_by_representatives(base_lambda, &shell_rep)?;
                let kq_shell: Vec<f64> = shell_rep
                    .iter()
                    .map(|&ao| {
                        kq.get(ao).copied().ok_or_else(|| {
                            GxtbError::InvalidInput(format!(
                                "OFX kq has {} entries, but representative AO {ao} is required",
                                kq.len()
                            ))
                        })
                    })
                    .collect::<Result<_>>()?;
                let shell_response = dynamic_ofx_lambda_response_potential(
                    &exchange_lambda_total_adjoint,
                    &base_shell_lambda,
                    &kq_shell,
                );
                if let Some(overlap_derivatives) = state
                    .overlap_derivatives
                    .as_deref()
                    .filter(|table| !table.is_empty())
                {
                    add_mulliken_shell_overlap_response_gradient(
                        &mut gradient,
                        density,
                        overlap_derivatives,
                        ao_shell,
                        &shell_response,
                        nat,
                    )?;
                } else if let Some(stream) = stream.as_deref_mut() {
                    stream.add_shell_weighted_density(
                        "dynamic OFX lambda response",
                        density,
                        ao_shell,
                        &shell_response,
                        -1.0,
                    )?;
                }
            }
        }

        if !used_unified_exchange
            && let (Some(density), Some(overlap), Some(gamma)) =
                (&state.density, &state.mfx_overlap, &state.mfx_gamma)
        {
            let _scope = profiler::profile_scope("calculator.mfx");
            let empty_matrix_derivatives: Vec<Matrix> = Vec::new();
            let overlap_derivatives: &[Matrix] = match state.mfx_overlap_derivatives.as_deref() {
                // design §12 (response caching and streaming (iv)): the SCF does not build this family when it
                // built the state for the UNIFIED exchange route, where nothing
                // reads it. Reaching the split leg with such a state means the
                // state was edited after the SCF. The non-legacy MFX overlap
                // scaling is the identity, so the plain `∂S/∂R` family IS what
                // the skipped one would have held; rebuild the borrow from it
                // rather than silently assembling the MFX gradient without its
                // `∂S` leg.
                Some([]) => state.overlap_derivatives.as_deref().unwrap_or_default(),
                Some(derivatives) => derivatives,
                None => &empty_matrix_derivatives,
            };
            let gamma_derivatives = state
                .mfx_gamma_derivatives
                .as_ref()
                .unwrap_or(&empty_matrix_derivatives);
            if overlap_derivatives.is_empty() && gamma_derivatives.is_empty() {
                energy.fock_mfx = if let Some(post_scale) = &state.mfx_post_scale {
                    mfx_energy_fock_overlap_post_scaled(density, overlap, gamma, post_scale)?.energy
                } else {
                    mfx_energy_fock_overlap(density, overlap, gamma)?.energy
                };
            } else {
                let mfx = if let Some(post_scale) = &state.mfx_post_scale {
                    mfx_energy_fock_cartesian_gradient_post_scaled(
                        density,
                        overlap,
                        gamma,
                        post_scale,
                        nat,
                        overlap_derivatives,
                        gamma_derivatives,
                    )?
                } else {
                    mfx_energy_fock_cartesian_gradient(
                        density,
                        overlap,
                        gamma,
                        nat,
                        overlap_derivatives,
                        gamma_derivatives,
                    )?
                };
                energy.fock_mfx = mfx.energy;
                for (lhs, rhs) in gradient.iter_mut().zip(mfx.gradient.iter()) {
                    lhs[0] += rhs[0];
                    lhs[1] += rhs[1];
                    lhs[2] += rhs[2];
                }
            }

            if let Some(bocorr_kernel) = &state.mfx_bocorr {
                let bocorr_derivatives = state
                    .mfx_bocorr_derivatives
                    .as_ref()
                    .unwrap_or(&empty_matrix_derivatives);
                let bocorr_overlap = state.overlap.as_ref().unwrap_or(overlap);
                let bocorr_overlap_derivatives = state
                    .overlap_derivatives
                    .as_deref()
                    .unwrap_or(overlap_derivatives);
                if bocorr_overlap_derivatives.is_empty() && bocorr_derivatives.is_empty() {
                    // V128: match the SCF's dual-mapped bocorr (E = 0.5 ?? kat P~??);
                    // see integrals.rs. DIAG_BOCORR_OVERLAP restores the legacy form.
                    if crate::diagnostics::flag("DIAG_BOCORR_OVERLAP") {
                        energy.fock_mfx +=
                            bocorr_energy_fock_overlap(density, bocorr_overlap, bocorr_kernel)?.0;
                    } else {
                        let pdual =
                            crate::formula::symmetric_dual_density(density, bocorr_overlap)?;
                        energy.fock_mfx +=
                            crate::formula::bocorr_energy_fock_dual(&pdual, bocorr_kernel)?.energy;
                    }
                } else {
                    // the symmetric BOCORR dual (v0.4.0): the SAME symmetric Mulliken dual
                    // P̃ = ½(P·S + S·P) as the production SCF, the energy-only
                    // report above, and the periodic stress. The former S·P·S
                    // sandwich here made the buffers-ON energy/gradient the
                    // derivative of a DIFFERENT functional than the SCF
                    // converged (the latent inconsistency of THEORY.md §10.2).
                    let pdual = crate::formula::symmetric_dual_density(density, bocorr_overlap)?;
                    let computed_pdual_derivatives = if bocorr_overlap_derivatives.is_empty() {
                        Vec::new()
                    } else {
                        crate::formula::ofx_dual_density_overlap_derivatives(
                            density,
                            bocorr_overlap,
                            bocorr_overlap_derivatives,
                        )?
                    };
                    let bocorr = bocorr_energy_cartesian_gradient(
                        &pdual,
                        bocorr_kernel,
                        nat,
                        &computed_pdual_derivatives,
                        bocorr_derivatives,
                    )?;
                    energy.fock_mfx += bocorr.energy;
                    for (lhs, rhs) in gradient.iter_mut().zip(bocorr.gradient.iter()) {
                        lhs[0] += rhs[0];
                        lhs[1] += rhs[1];
                        lhs[2] += rhs[2];
                    }
                }
            }
        }

        if !used_unified_exchange
            && let (Some(angular), Some(pdual), Some(lambda)) = (
                &state.ofx_angular_momenta,
                &state.ofx_dual_density,
                &state.ofx_lambda,
            )
        {
            let _scope = profiler::profile_scope("calculator.ofx");
            let empty_matrix_derivatives: Vec<Matrix> = Vec::new();
            let stored_pdual_derivatives = state
                .ofx_dual_density_derivatives
                .as_ref()
                .unwrap_or(&empty_matrix_derivatives);
            let lambda_derivatives = state
                .ofx_lambda_derivatives
                .as_ref()
                .unwrap_or(&empty_matrix_derivatives);
            let computed_ofx_pdual_derivatives =
                if stored_pdual_derivatives.is_empty() && lambda_derivatives.is_empty() {
                    if let (Some(density), Some(overlap), Some(overlap_derivatives)) =
                        (&state.density, &state.overlap, &state.overlap_derivatives)
                        && !overlap_derivatives.is_empty()
                    {
                        Some(ofx_dual_density_overlap_derivatives(
                            density,
                            overlap,
                            overlap_derivatives,
                        )?)
                    } else {
                        None
                    }
                } else {
                    None
                };
            let pdual_derivatives = computed_ofx_pdual_derivatives
                .as_ref()
                .unwrap_or(stored_pdual_derivatives);
            if pdual_derivatives.is_empty() && lambda_derivatives.is_empty() {
                // OFX uses the SI Eq. 156 symmetric dual density stored in the
                // state; no S*P*S sandwich is applied on this energy path.
                energy.onsite_ofx = onsite_ofx_energy_fock(angular, pdual, lambda)?.0;
            } else {
                let ofx = onsite_ofx_energy_cartesian_gradient(
                    angular,
                    pdual,
                    lambda,
                    nat,
                    pdual_derivatives,
                    lambda_derivatives,
                )?;
                energy.onsite_ofx = ofx.energy;
                for (lhs, rhs) in gradient.iter_mut().zip(ofx.gradient.iter()) {
                    lhs[0] += rhs[0];
                    lhs[1] += rhs[1];
                    lhs[2] += rhs[2];
                }
            }
        }

        // Onsite-exchange LEVEL-SHIFT energy (the dominant reference onsite term).
        // Uses the BASE alpha*onecx (ofx_lambda_base), the converged density, and
        // the Mulliken shell populations; see integrals::onsite_vsh_shell_potential.
        if !used_unified_exchange
            && let (
                Some(density),
                Some(overlap),
                Some(base_lambda),
                Some(ao_shell),
                Some(h0_shells),
                Some(ang),
            ) = (
                &state.density,
                &state.overlap,
                &state.ofx_lambda_base,
                &state.h0_ao_shell,
                &state.h0_shells,
                &state.ofx_angular_momenta,
            )
        {
            let _scope = profiler::profile_scope("calculator.onsite_vsh");
            let shell_atoms: Vec<usize> = h0_shells.iter().map(|s| s.atom).collect();
            let nsh = h0_shells.len();
            let mut shell_angular = vec![0usize; nsh];
            let mut seen = vec![false; nsh];
            for (mu, &sh) in ao_shell.iter().enumerate() {
                if sh < nsh && !seen[sh] {
                    shell_angular[sh] = ang[mu];
                    seen[sh] = true;
                }
            }
            let (_, e_vsh) = crate::integrals::onsite_vsh_shell_potential(
                overlap,
                density,
                ao_shell,
                &shell_atoms,
                &shell_angular,
                base_lambda,
            )?;
            energy.onsite_vsh = e_vsh;
        }
        if let Some(scaler) = &mut term_scaler {
            scaler.apply(
                "exchange",
                &mut [
                    &mut energy.fock_mfx,
                    &mut energy.onsite_ofx,
                    &mut energy.onsite_vsh,
                ],
                &mut gradient,
            );
        }
        debug_gradient_snapshot("exchange", &mut debug_gradient_previous, &gradient);

        if let Some(d4_bundle) = state.d4srev() {
            let d4_parameters = d4_bundle.parameters;
            let _scope = profiler::profile_scope("calculator.d4");
            let positions: Vec<_> = molecule.atoms().iter().map(|atom| atom.position).collect();
            let mut pairs = d4_bundle.two_body_pairs.clone().unwrap_or_default();
            let mut triples = d4_bundle.three_body_triples.clone().unwrap_or_default();
            let mut dcn = d4_bundle.cn_derivatives.clone().unwrap_or_default();
            let mut d4_scf = None;
            let mut d4_dispersion = None;
            if let (Some(frequencies), Some(reference_tables)) =
                (&d4_bundle.frequencies, &d4_bundle.reference_tables)
            {
                // Two distinct CN counts drive the D4 model:
                // - the SCF (charge-dependent) piece uses the plain erf CN with the
                //   mctc ncoord defaults (steepness 7.5, cutoff 40 bohr; reference
                //   silane CN(Si)=3.8663/CN(H)=0.9666);
                // - the post-SCF dispersion model keeps the d4srev CN
                //   (kcn 16, cutoff 7.5).
                // The periodic image lists for the D4 lattice sums (SCF
                // pairwise piece + xtb ATM) are built inside the
                // `DispersionModel` trait methods; the CN builders dispatch on
                // the cell internally already.
                let d4_scf_coordination = {
                    let _s = profiler::profile_scope("calculator.d4.cn");
                    d4_erf_coordination_numbers(&self.parameters, molecule, 7.5, 40.0)?
                };
                // The post-SCF dispersion model uses the SAME plain erf CN
                // (steepness 7.5, cutoff 40 bohr) as the SCF piece: with it the
                // C60 dispersion matches the reference to all printed digits
                // (0.028817460153 vs 2.8817460153320e-2); the previously used
                // kcn/ncoord_cutoff count only agreed on small molecules where
                // the reference-max CN clamp hid the difference.
                let d4_coordination = d4_scf_coordination.clone();
                d4_scf = Some({
                    let _s = profiler::profile_scope("calculator.d4.scf_pairwise");
                    d4_bundle.scf_contribution(molecule, &charges, &d4_scf_coordination.values)?
                });
                if pairs.is_empty() && triples.is_empty() {
                    let update = d4_update_model_from_references(
                        &molecule.atomic_numbers(),
                        &positions,
                        &charges,
                        &d4_coordination.values,
                        frequencies,
                        reference_tables,
                        d4_bundle
                            .model_update_options
                            .clone()
                            .unwrap_or_default()
                            .with_srev_damping(d4_parameters),
                    )?;
                    pairs = update.two_body_pairs;
                    triples = update.three_body_triples;
                }
                let dispersion_reference_tables = d4_bundle
                    .dispersion_reference_tables
                    .as_ref()
                    .unwrap_or(reference_tables);
                // The dispersion model consumes the plain erf CN UNCUT: the
                // reference weighting function receives exactly these values
                // (reference-verified on compressed ferrocene, Fe CN 17.93). The
                // former reference-max clamp is kept as a study mode; with the
                // element-constant r4r2 damping radius the uncut CN reproduces
                // the reference implementation ATM term to all printed digits on ferrocene, C60,
                // and octadecane alike.
                let d4_dispersion_coordination =
                    match crate::diagnostics::value("DIAG_D4_POST_CN_MODE") {
                        Some("refcut") => d4_cut_coordination_to_reference_max(
                            &molecule.atomic_numbers(),
                            &d4_coordination,
                            dispersion_reference_tables,
                        )?,
                        Some("legacy") => {
                            d4_erf_coordination_numbers(&self.parameters, molecule, 16.0, 7.5)?
                        }
                        Some("gxtb") => coordination.clone(),
                        _ => d4_coordination.clone(),
                    };
                if crate::diagnostics::flag("DIAG_DUMP_D4_CN") {
                    for (atom, (raw, cut)) in d4_coordination
                        .values
                        .iter()
                        .zip(d4_dispersion_coordination.values.iter())
                        .enumerate()
                    {
                        eprintln!("D4CN atom={atom} raw={raw:.6} cut={cut:.6}");
                    }
                }
                // The neutral (geometry-only) dispersion model — the ATM
                // three-body term (with its nuclear frozen-Fock derivatives/r4r2 reconstruction and, under
                // PBC, the lattice triple sum) — lives behind
                // `DispersionModel::post_scf`.
                d4_dispersion = Some(d4_bundle.post_scf(molecule, &d4_dispersion_coordination)?);
                if dcn.is_empty() {
                    // dcn feeds the SCF-piece CN-adjoint chain below, so it must
                    // match the SCF CN (7.5/40), not the post-dispersion CN.
                    dcn = d4_scf_coordination.derivatives;
                }
            }
            if !pairs.is_empty() || !triples.is_empty() {
                let d4_charge_potential = if let Some(d4_scf) = &d4_scf {
                    energy.d4srev = d4_scf.energy;
                    for (lhs, rhs) in gradient.iter_mut().zip(d4_scf.gradient.iter()) {
                        lhs[0] += rhs[0];
                        lhs[1] += rhs[1];
                        lhs[2] += rhs[2];
                    }
                    for source_atom in 0..d4_scf.cn_adjoint.len() {
                        if let Some(source_derivatives) = dcn.get(source_atom) {
                            for moved_atom in 0..nat {
                                for axis in 0..3 {
                                    gradient[moved_atom][axis] += d4_scf.cn_adjoint[source_atom]
                                        * source_derivatives[moved_atom][axis];
                                }
                            }
                        }
                    }
                    d4_scf.charge_potential.clone()
                } else {
                    let d4 = d4srev_energy_potential_gradient(
                        &positions,
                        &pairs,
                        &triples,
                        &dcn,
                        d4_parameters,
                    )?;
                    energy.d4srev = d4.energy;
                    for (lhs, rhs) in gradient.iter_mut().zip(d4.gradient.iter()) {
                        lhs[0] += rhs[0];
                        lhs[1] += rhs[1];
                        lhs[2] += rhs[2];
                    }
                    d4.charge_potential
                };
                if let Some(charge_derivatives) = &state.charge_atom_derivatives {
                    add_atom_charge_response_gradient(
                        &mut gradient,
                        &d4_charge_potential,
                        charge_derivatives,
                    )?;
                } else if let Some(stream) = stream.as_deref_mut() {
                    stream.add_charge_potential("D4 SCF charge potential", &d4_charge_potential)?;
                }
            }
            if let Some(dispersion) = d4_dispersion {
                energy.dispersion = dispersion.energy;
                for (lhs, rhs) in gradient.iter_mut().zip(dispersion.gradient.iter()) {
                    lhs[0] += rhs[0];
                    lhs[1] += rhs[1];
                    lhs[2] += rhs[2];
                }
            }
        }
        if let Some(scaler) = &mut term_scaler {
            scaler.apply(
                "dispersion",
                &mut [&mut energy.d4srev, &mut energy.dispersion],
                &mut gradient,
            );
        }
        debug_gradient_snapshot("d4", &mut debug_gradient_previous, &gradient);

        if !crate::diagnostics::env_flag("DIAG_NO_VARIATIONAL_OVERLAP") {
            add_variational_overlap_response_gradient(state, nat, &mut gradient)?;
            if let Some(stream) = stream
                && state
                    .overlap_derivatives
                    .as_ref()
                    .is_none_or(|table| table.is_empty())
                && let Some(weighted) =
                    crate::hessian::energy_response::hessian_energy_weighted_density(state)?
            {
                // `−tr(W·dS_c)`: the energy-weighted density with the sign
                // folded into the scale.
                stream.add_overlap_adjoint("Pulay -tr(W·dS)", &weighted, -1.0)?;
            }
        }
        debug_gradient_snapshot(
            "variational_overlap",
            &mut debug_gradient_previous,
            &gradient,
        );

        // Molecular dipole (a.u.): Mulliken monopoles at the atom positions
        // plus the cumulative atomic dipole moments of the converged density.
        //
        // MOLECULAR only. `Σ q_A r_A` is the position operator, which under
        // PBC is `i ∂/∂k`; the home-cell sum is not translation covariant
        // (move one basis atom by a lattice vector — the same crystal — and
        // it changes) and is therefore not a property of the cell. See
        // `CalculationResult::dipole` for the measurement and for the
        // periodic objects that do exist.
        let dipole = if molecule.cell().is_some() {
            None
        } else {
            let mut dipole = [0.0; 3];
            for (atom, charge) in charges.iter().enumerate() {
                let position = molecule.atoms()[atom].position;
                for axis in 0..3 {
                    dipole[axis] += charge * position[axis];
                }
            }
            if let Some(multipoles) = &state.aes_atomic_multipoles {
                for atomic_dipole in multipoles.dipoles.iter() {
                    for axis in 0..3 {
                        dipole[axis] += atomic_dipole[axis];
                    }
                }
            }
            Some(dipole)
        };

        // Energy and shell-potential assembly can run without the geometry
        // response families. A partial contraction is never an output gradient.
        if state.cartesian_gradient_omitted {
            gradient.clear();
        }
        crate::diagnostics::rss_lap("calculate: end");
        Ok(CalculationResult {
            energy,
            gradient,
            coordination_numbers: coordination.values,
            dipole,
            shell_potential: charge_shell_adjoint,
        })
    }

    fn coordination(
        &self,
        molecule: &Molecule,
        shifts: crate::nn::ShiftView<'_>,
    ) -> Result<CoordinationResult> {
        // The repulsion alpha smoothing consumes the general g-xTB erf CN
        // (kcn = 2.068 over `pa_cn_rcov` sums), the same count that drives the
        // H0 self-energy shift and the second-order hardness — built from the
        // SAME shifted radii the SCF used, or the repulsion energy and the
        // electronic state would describe two different geometrical models.
        crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
            &self.parameters,
            molecule,
            shifts,
        )
    }

    fn repulsion_energy_gradient(
        &self,
        molecule: &Molecule,
        charges: &[f64],
        coordination: &CoordinationResult,
        shifts: crate::nn::ShiftView<'_>,
    ) -> Result<PairTermResult> {
        let positions: Vec<_> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let elements: Result<Vec<_>> = molecule
            .atoms()
            .iter()
            .enumerate()
            .map(|(atom_index, atom)| {
                RepulsionElement::from_view(
                    &self.parameters.gxtb_with_shifts(shifts),
                    atom.atomic_number,
                    atom_index,
                )
            })
            .collect();
        let pair_from_store;
        let pair = if let Some(pair) = self.options.repulsion_pair.as_ref() {
            pair
        } else {
            pair_from_store = RepulsionPair::from_store_required(&self.parameters)?;
            &pair_from_store
        };
        // Periodic (Γ-point): the image-summed kernel matrix + ½ zᵀMz — the
        // exact per-cell repulsion energy and its zeff charge potential
        // (self-images on the diagonal). The gradient (PBC Phase 7) is the
        // image-pair k′ scatter + the α(CN) adjoint chain; the zeff(q)
        // channel stays variational through the charge potential.
        if let Some(cell) = molecule.cell() {
            let elements = elements?;
            let nat = molecule.len();
            let mut scaled_alpha = Vec::with_capacity(nat);
            let mut alpha = vec![0.0; nat];
            let mut zeff = vec![0.0; nat];
            let mut dzeff_dq = vec![0.0; nat];
            for atom in 0..nat {
                let alpha_entry = crate::formula::repulsion_scaled_alpha(
                    elements[atom],
                    coordination.values[atom],
                );
                alpha[atom] = alpha_entry.alpha;
                scaled_alpha.push(alpha_entry);
                let scaled = crate::formula::repulsion_scaled_zeff(elements[atom], charges[atom]);
                zeff[atom] = scaled.zeff;
                dzeff_dq[atom] = scaled.dzeff_dq;
            }
            let images = crate::periodic::lattice_translations_within(
                cell,
                self.options.repulsion_cutoff_bohr,
                crate::periodic::pair_margin(cell, molecule.atoms()),
            )?;
            let matrix = crate::formula::repulsion_matrix_images(
                &positions,
                &elements,
                &alpha,
                pair,
                self.options.repulsion_cutoff_bohr,
                &images,
            )?;
            let result =
                crate::formula::repulsion_matrix_energy_potential(&zeff, &dzeff_dq, &matrix)?;
            let gradient = crate::formula::repulsion_gradient_images(
                &positions,
                &elements,
                &scaled_alpha,
                &zeff,
                &coordination.derivatives,
                pair,
                self.options.repulsion_cutoff_bohr,
                &images,
            )?;
            return Ok(PairTermResult {
                energy: result.energy,
                gradient,
                charge_potential: result.charge_potential,
            });
        }
        let result = repulsion_energy_potential_gradient(
            &positions,
            &elements?,
            charges,
            &coordination.values,
            &coordination.derivatives,
            pair,
            self.options.repulsion_cutoff_bohr,
        )?;
        Ok(PairTermResult {
            energy: result.energy,
            gradient: result.gradient,
            charge_potential: result.charge_potential,
        })
    }
}
