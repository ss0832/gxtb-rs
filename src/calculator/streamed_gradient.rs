// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The STREAMED gradient (design §12 (response caching and streaming (iv))): the same energy and force as
//! [`GxtbCalculator::calculate_with_generated_state`], computed without ever
//! holding a `3N`-long family of derivative matrices — for a periodic cell and,
//!, for a molecule.
//!
//! # What is different, and what is not
//!
//! `calculate` reads each geometry-derivative family the SCC build parked on
//! the state and contracts it leg by leg: `Σ_ij A_ij · ∂M_c[ij]` with an
//! adjoint `A` that the leg already had in hand (the density, the
//! energy-weighted density, the exchange overlap adjoint, a shell potential
//! times the density, `½ q qᵀ` for the second-order kernel, …). Here the legs
//! REGISTER those adjoints on a [`GradientStream`] instead, and the
//! derivative builders are run once more AFTER the assembly with a
//! [`ContractSink`] that turns every emitted block into `3N` scalars on the
//! spot. Nothing about a leg's algebra moves — the adjoint it registers is
//! the matrix it would have traced against, in the family's own index space
//! (AO, shell or atom).
//!
//! The contracted trace sums the same products in a different ORDER (pair
//! order instead of row-major), so the result is not bit-identical to the
//! materialized gradient; it agrees to round-off, and `tests/pbc_forces_stress`
//! gates the two routes against each other at design §12 (neighbour lists)'s ≤1e-12 relative
//! (measured 3.8e-16 on the band families). The SCF, the energies and the
//! strict bit-parity snapshot are untouched: the streamed state is converged
//! by the SAME driver with the SAME options, only the final derivative pass
//! is told to emit nothing.
//!
//! # Scope (second increment)
//!
//! Streamed: `∂S_Γ`, `∂H0_Γ`, the H0 anisotropy, the ACP projector overlap,
//! the shell kernels `γ₂` / `τ₃` / `γ_MFX` and the BOCORR kernel — every
//! `3N`-long family the periodic closed-shell gradient reads. `∂S̃_Γ` is not
//! read by that gradient and is simply not built. What the streamed state
//! still carries are the `O(nat·3N)` objects (`dCN/dR`, the AES multipole
//! derivatives, the shell-level chains), which are not the wall.
//!
//! A k-point SCF leaves the density of the Born–von Kármán supercell, and its
//! gradient is the same contraction over that supercell.
//!
//! # Molecules (third increment)
//!
//! The molecular overlap builder emits `∂S` and `∂S̃` into the same sink
//! (`integrals::build_overlap_matrices_into`). The molecular EHT branch keeps
//! its distance and shell-level chains (both `O(nat²)` or smaller) and
//! registers the `∂S̃` adjoint `A_μν = P_μν · ∂H_μν/∂S̃_μν` it traced before;
//! the molecular AES and the implicit-solvation legs fold their charge
//! potentials like every other `dq/dR` consumer. Every other family is built
//! by the builders the periodic route already runs, which dispatch on the
//! cell. The same parity bar applies (≤1e-12 relative,
//! `tests/streamed_molecular_gradient.rs`).
//!
//! Refused by name rather than routed silently: an open shell (the spin
//! moments read `∂S`), a smeared reference (the Mermin entropy is added by
//! the materialized driver, not here), a finite magnetic field (a different
//! Hamiltonian), the post-SCF CPCM-X correction (it reads the materialized
//! state), implicit solvation under a cell, and the
//! non-unified exchange (its split legs read `∂S` directly).
//!
//! The state this route returns is marked
//! [`ElectronicState::derivative_families_streamed`]: it has no `3N` families,
//! and `calculate` refuses it rather than assemble a gradient with those legs
//! missing.

use std::collections::HashMap;

use crate::calculator::{CalculationResult, ElectronicState, GxtbCalculator};
use crate::error::{GxtbError, Result};
use crate::integrals::{
    ContractSink, DerivativeFamily, GeneratedScfOptions, GeneratedScfState,
    build_acp_projector_overlap_into, build_bocorr_kernel_into, build_charge_gamma2_into,
    build_charge_tau3_into, build_generated_h0_anisotropy_into, build_mfx_gamma_into,
    build_overlap_matrices_into, build_periodic_band_matrices_into, periodic_band_cutoff,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;

/// The adjoints a streamed assembly registers instead of tracing.
///
/// One accumulated adjoint per family (summing the legs' adjoints before the
/// pass costs one trace per block instead of one per leg; the sum is exact
/// up to round-off, which is the regime the whole route already lives in),
/// plus the per-atom charge potentials whose `dq/dR` contraction is folded
/// into the `∂S` adjoint at the end.
#[derive(Debug)]
pub(crate) struct GradientStream {
    nat: usize,
    adjoints: HashMap<DerivativeFamily, Matrix>,
    charge_potential: Vec<f64>,
    legs: Vec<&'static str>,
}

impl GradientStream {
    pub(crate) fn new(nat: usize) -> Self {
        Self {
            nat,
            adjoints: HashMap::new(),
            charge_potential: vec![0.0; nat],
            legs: Vec::new(),
        }
    }

    /// The legs that registered something, in order — printed by the driver
    /// so a route that silently dropped a leg is visible.
    pub(crate) fn legs(&self) -> &[&'static str] {
        &self.legs
    }

    /// `gradient[c] += scale · Σ_ij adjoint_ij · ∂M_c[ij]` for `family`, the
    /// adjoint in the family's own index space (see [`DerivativeFamily`]).
    pub(crate) fn add_adjoint(
        &mut self,
        family: DerivativeFamily,
        leg: &'static str,
        adjoint: &Matrix,
        scale: f64,
    ) -> Result<()> {
        self.legs.push(leg);
        match self.adjoints.get_mut(&family) {
            Some(existing) => {
                if existing.nrows() != adjoint.nrows() || existing.ncols() != adjoint.ncols() {
                    return Err(GxtbError::DimensionMismatch {
                        context: format!("streamed gradient leg {leg} ({family:?})"),
                        expected: format!("{}x{} adjoint", existing.nrows(), existing.ncols()),
                        actual: format!("{}x{} adjoint", adjoint.nrows(), adjoint.ncols()),
                    });
                }
                existing.add_scaled_assign(adjoint, scale)
            }
            None => {
                self.adjoints.insert(family, adjoint.scaled(scale));
                Ok(())
            }
        }
    }

    /// `gradient[c] += scale · Σ_ij adjoint_ij · ∂S_c[ij]`.
    pub(crate) fn add_overlap_adjoint(
        &mut self,
        leg: &'static str,
        adjoint: &Matrix,
        scale: f64,
    ) -> Result<()> {
        self.add_adjoint(DerivativeFamily::RawOverlap, leg, adjoint, scale)
    }

    /// `gradient[c] += sign · Σ_μν w_{shell(μ)} · P_μν · ∂S_c[μν]` — the shape
    /// of `add_mulliken_shell_overlap_response_gradient`, with the shell
    /// weights folded into the adjoint's rows.
    pub(crate) fn add_shell_weighted_density(
        &mut self,
        leg: &'static str,
        density: &Matrix,
        ao_shell: &[usize],
        shell_weights: &[f64],
        sign: f64,
    ) -> Result<()> {
        let nao = density.nrows();
        if ao_shell.len() != nao || density.ncols() != nao {
            return Err(GxtbError::DimensionMismatch {
                context: format!("streamed gradient leg {leg}"),
                expected: format!("{nao}x{nao} density and {nao} AO shell indices"),
                actual: format!(
                    "{}x{} density and {} AO shell indices",
                    density.nrows(),
                    density.ncols(),
                    ao_shell.len()
                ),
            });
        }
        let mut adjoint = Matrix::zeros(nao, nao);
        for mu in 0..nao {
            let shell = ao_shell[mu];
            let weight = *shell_weights.get(shell).ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "streamed gradient leg {leg}: AO {mu} references shell {shell}, but only {} \
                     shell weights were provided",
                    shell_weights.len()
                ))
            })?;
            for nu in 0..nao {
                adjoint[(mu, nu)] = sign * weight * density[(mu, nu)];
            }
        }
        self.add_adjoint(DerivativeFamily::RawOverlap, leg, &adjoint, 1.0)
    }

    /// `gradient[c] += Σ_ij adjoint_ij · ∂H0_c[ij]`.
    pub(crate) fn add_h0_adjoint(&mut self, leg: &'static str, adjoint: &Matrix) -> Result<()> {
        self.add_adjoint(DerivativeFamily::H0, leg, adjoint, 1.0)
    }

    /// `gradient[c] += Σ_A V_A · dq_A/dR_c`, with the Mulliken
    /// `dq_A/dR_c = −Σ_{μ∈A} Σ_ν P_μν ∂S_c[μν]` folded into the `∂S` adjoint
    /// by [`Self::finish`]. Every consumer of `charge_atom_derivatives` in
    /// `calculate` is of this shape (repulsion, external field, D4, the AES
    /// charge leg), and folding them makes `dq/dR` a quantity that never
    /// exists.
    pub(crate) fn add_charge_potential(
        &mut self,
        leg: &'static str,
        potential: &[f64],
    ) -> Result<()> {
        if potential.len() != self.nat {
            return Err(GxtbError::DimensionMismatch {
                context: format!("streamed gradient leg {leg}"),
                expected: format!("{} atomic charge potentials", self.nat),
                actual: format!("{} atomic charge potentials", potential.len()),
            });
        }
        for (target, value) in self.charge_potential.iter_mut().zip(potential) {
            *target += value;
        }
        self.legs.push(leg);
        Ok(())
    }

    /// Fold the charge potentials into the `∂S` adjoint and return every
    /// registered adjoint, in [`DerivativeFamily::ALL`] order: `∂E/∂M` for
    /// every matrix family `M` the gradient traces. The driver registers them
    /// on a [`ContractSink`] and keeps them as [`CapturedAdjoints`].
    pub(crate) fn fold(
        mut self,
        state: &ElectronicState,
    ) -> Result<Vec<(DerivativeFamily, Matrix)>> {
        if self.charge_potential.iter().any(|value| *value != 0.0) {
            let density = state.density.as_ref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "streamed gradient: the charge-potential fold needs the converged density"
                        .to_string(),
                )
            })?;
            let ao_shell = state.h0_ao_shell.as_deref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "streamed gradient: the charge-potential fold needs the AO→shell map"
                        .to_string(),
                )
            })?;
            let shell_atoms = state.charge_shell_atoms.as_deref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "streamed gradient: the charge-potential fold needs the shell→atom map"
                        .to_string(),
                )
            })?;
            // Per-shell weight `V_{atom(shell)}`, then the same row-weighted
            // density as the Mulliken shell response, with the MINUS sign of
            // `dq_A = −Σ pop`.
            let shell_weights: Vec<f64> = shell_atoms
                .iter()
                .map(|&atom| self.charge_potential[atom])
                .collect();
            let potential = std::mem::take(&mut self.charge_potential);
            self.add_shell_weighted_density(
                "charge-potential fold (dq/dR)",
                density,
                ao_shell,
                &shell_weights,
                -1.0,
            )?;
            self.charge_potential = potential;
        }
        let mut out = Vec::new();
        for family in DerivativeFamily::ALL {
            if let Some(adjoint) = self.adjoints.remove(&family) {
                out.push((family, adjoint));
            }
        }
        Ok(out)
    }
}

/// What a streamed gradient knows about `∂E/∂(matrix)` besides the gradient:
/// the adjoint of every matrix family it traced, and the per-atom chain
/// traces of the q-vSZP basis response. An NN-xTB parameter slope whose
/// parameter moves one of these matrices is a contraction against them —
/// `nn::adjoint_contracted` — rather than a re-evaluation of the energy.
#[derive(Clone, Debug, Default)]
pub(crate) struct CapturedAdjoints {
    /// `∂E/∂M` per family, in the family's own index space (AO, shell, atom
    /// or projector rows): what the contraction pass traced.
    pub(crate) families: Vec<(DerivativeFamily, Matrix)>,
    /// `Σ_families Σ_ij A_ij ∂M_ij/∂q_A`: the energy's derivative with
    /// respect to atom `A`'s q-vSZP basis charge through the matrix families
    /// (the AES moments carry their own basis response, not included here).
    pub(crate) basis_charge: Vec<f64>,
    /// The same traces for atom `A`'s q-vSZP basis COORDINATION NUMBER
    /// (`ChainKey::Coordination`).
    pub(crate) basis_coordination: Vec<f64>,
}

impl CapturedAdjoints {
    /// The adjoint of `family`, if the gradient traced it.
    pub(crate) fn adjoint(&self, family: DerivativeFamily) -> Option<&Matrix> {
        self.families
            .iter()
            .find(|(candidate, _)| *candidate == family)
            .map(|(_, adjoint)| adjoint)
    }
}

/// What the streamed driver reports beside the result.
#[derive(Clone, Debug)]
pub struct StreamedGradientReport {
    /// The assembly legs that registered an adjoint, in order.
    pub legs: Vec<String>,
    /// The families the contraction pass produced, in order.
    pub families: Vec<String>,
}

/// Energy and gradient of a PERIODIC closed-shell cell without the
/// `3N`-long derivative families: [`streamed_gradient`] restricted to a
/// cell, kept under its original name and contract.
pub fn streamed_periodic_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: GeneratedScfOptions,
) -> Result<(CalculationResult, GeneratedScfState, StreamedGradientReport)> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "streamed_periodic_gradient is the PERIODIC route and this molecule has no cell; \
             the molecular streamed gradient is streamed_gradient"
                .to_string(),
        ));
    }
    streamed_gradient(calculator, molecule, options)
}

/// Why `options` cannot take the streamed route for `molecule`, or `None`
/// when it can — the screens [`streamed_gradient`] applies BEFORE the SCF,
/// shared with the default-route policy
/// ([`GxtbCalculator::calculate_with_generated_scf`]) so the two cannot
/// disagree about which requests are streamable. The unified-exchange screen
/// is applied here from the options, and again on the converged state after
/// the SCF, where it is the assertion that the two agree.
pub(crate) fn streaming_refusal(
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Option<String> {
    // An ALLOW-LIST of reference classes, not a multiplicity test: a
    // `force_unrestricted` singlet is unrestricted too, and since an earlier change
    // every unrestricted state carries its spin moments, whose `dm/dR` the
    // SCF's final pass builds from the `∂S/∂R` family this route leaves
    // unmaterialized (it used to fail there with a dimension mismatch).
    let class = options.reference_class_for(molecule);
    if !matches!(class, crate::integrals::ReferenceClass::Restricted) {
        return Some(format!(
            "the streamed gradient is closed-shell in this increment, and this request is \
             {}: the spin moments of an unrestricted state read the overlap derivative family \
             directly",
            class.label()
        ));
    }
    if options.nn_path().is_some() {
        return Some(
            "the streamed gradient holds the NN-xTB shifts fixed: \
             calculate_with_generated_scf adds the part of shifts that follow the geometry"
                .to_string(),
        );
    }
    if options.solvation.is_some() && molecule.cell().is_some() {
        return Some(
            "the streamed gradient does not take a solvent under a cell: implicit solvation \
             is a molecular leg"
                .to_string(),
        );
    }
    if crate::solvation::cpcmx_post::requested(options) {
        return Some(
            "the streamed gradient does not take the post-SCF CPCM-X correction: its restoring \
             and CDS legs read the materialized state (use --cpcmx-mode scf, or the \
             materialized route)"
                .to_string(),
        );
    }
    if options.magnetic_field.is_some() {
        return Some(
            "the streamed gradient does not take a finite magnetic field: that is a different \
             Hamiltonian, assembled by magnetic::magnetic_field_gradient"
                .to_string(),
        );
    }
    if options.resolved_electronic_kt() > 0.0 {
        return Some(
            "the streamed gradient is an integer-occupation route in this increment: the \
             Mermin entropy term is added by calculate_with_generated_state, not here"
                .to_string(),
        );
    }
    if options.iterate_qvszp_basis_charges {
        return Some(
            "the streamed gradient does not take the ITERATED q-vSZP basis (an experimental \
             option outside g-xTB): its coupled basis-charge derivative reads the overlap \
             derivative family"
                .to_string(),
        );
    }
    // The options that give the converged state the unified-exchange input set
    // (`ElectronicState::unified_exchange_inputs`: γ_MFX, the BOCORR kernel and
    // the OFX λ); the state-level check after the SCF stays as the assertion.
    if !(options.include_mfx && options.include_mfx_bocorr && options.include_ofx) {
        return Some(
            "the streamed gradient needs the UNIFIED exchange route (MFX with BOCORR and OFX \
             on): the split MFX / OFX / BOCORR legs read the overlap derivative family directly"
                .to_string(),
        );
    }
    None
}

/// Whether [`GxtbCalculator::calculate_with_generated_scf`] takes the
/// streamed route BY DEFAULT: a molecule or a cell (at Γ or on a k-point grid) whose request asks
/// for a gradient and passes every screen of [`streaming_refusal`]. The two
/// routes give the same energy and, to rounding, the same gradient; the
/// streamed one holds no array of `3N` matrices.
/// A caller that wants the materialized route calls
/// `calculate_with_generated_state`, which streams only on an explicit
/// `derivative_streaming`.
pub(crate) fn streams_by_default(molecule: &Molecule, options: &GeneratedScfOptions) -> bool {
    options.include_derivative_buffers
        && !options.need_hessian
        && !crate::diagnostics::flag("DIAG_MATERIALIZED_GRADIENT")
        && streaming_refusal(molecule, options).is_none()
}

/// Energy and gradient of a closed-shell molecule or cell without
/// the `3N`-long derivative families (design §12 (response caching and streaming (iv)); module docs for the
/// scope and the refusals).
pub fn streamed_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: GeneratedScfOptions,
) -> Result<(CalculationResult, GeneratedScfState, StreamedGradientReport)> {
    streamed_gradient_impl(calculator, molecule, options, None)
}

/// [`streamed_gradient`] that also returns its [`CapturedAdjoints`]: the
/// matrix adjoints the contraction pass traced and the per-atom basis-charge
/// chain traces. Same state, same energy and gradient.
pub(crate) fn streamed_gradient_captured(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: GeneratedScfOptions,
) -> Result<(
    CalculationResult,
    GeneratedScfState,
    StreamedGradientReport,
    CapturedAdjoints,
)> {
    let mut capture = CapturedAdjoints::default();
    let (result, generated, report) =
        streamed_gradient_impl(calculator, molecule, options, Some(&mut capture))?;
    Ok((result, generated, report, capture))
}

/// How many translated copies of its first cell the supercell of a k-point
/// grid holds, in the order of [`crate::periodic::supercell`]; one where the
/// atoms do not repeat.
fn repeated_cells(molecule: &Molecule, grid: Option<[usize; 3]>) -> usize {
    let (Some(cell), Some(grid)) = (molecule.cell(), grid) else {
        return 1;
    };
    let (cells, nat) = (grid.iter().product::<usize>(), molecule.len());
    if cells == 0 || nat % cells != 0 {
        return 1;
    }
    let first = nat / cells;
    let repeats = (first..nat).all(|index| {
        let index_of_cell = crate::index_maps::cell_indices(grid, index / first);
        let (atom, origin) = (&molecule.atoms()[index], &molecule.atoms()[index % first]);
        atom.atomic_number == origin.atomic_number
            && (0..3).all(|axis| {
                let shift: f64 = (0..3)
                    .map(|k| index_of_cell[k] as f64 / grid[k] as f64 * cell.vectors()[k][axis])
                    .sum();
                (atom.position[axis] - origin.position[axis] - shift).abs() < 1.0e-8
            })
    });
    if repeats { cells } else { 1 }
}

fn streamed_gradient_impl(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    mut options: GeneratedScfOptions,
    capture: Option<&mut CapturedAdjoints>,
) -> Result<(CalculationResult, GeneratedScfState, StreamedGradientReport)> {
    if let Some(reason) = streaming_refusal(molecule, &options) {
        return Err(GxtbError::InvalidInput(reason));
    }
    // The SCC build parks nothing `3N`-long; the streaming flag is what tells
    // it so, and `include_derivative_buffers` still turns on the small
    // per-atom chains (`dCN/dR`, the AES multipole derivatives, the EEQ
    // charge response the basis-response chain needs).
    options.include_derivative_buffers = true;
    options.derivative_streaming = true;
    let generated = calculator.generate_scf_state(molecule, options)?;
    crate::diagnostics::rss_lap("streamed: state generated (no 3N families)");
    let state = &generated.electronic_state;
    if !state.uses_unified_exchange() {
        return Err(GxtbError::InvalidInput(
            "the streamed gradient needs the UNIFIED exchange route: the split MFX / OFX / \
             BOCORR legs read the overlap derivative family directly"
                .to_string(),
        ));
    }
    let nat = molecule.len();
    let mut stream = GradientStream::new(nat);
    let mut result = calculator.calculate_impl(molecule, state, Some(&mut stream))?;
    let legs: Vec<String> = stream.legs().iter().map(|leg| leg.to_string()).collect();
    let folded = stream.fold(state)?;
    let mut sink = if capture.is_some() {
        ContractSink::with_chain_traces()
    } else {
        ContractSink::over_cells(repeated_cells(molecule, generated.scc_options.kpoint_grid))
    };
    let mut order = Vec::with_capacity(folded.len());
    for (family, adjoint) in folded {
        sink.register(family, adjoint, 3 * nat);
        order.push(family);
    }

    // The contraction pass: the same builders, the same options and inputs
    // the SCC build used, fed the adjoints instead of tables. Every builder
    // reserves its family's shape on the sink, which is where an adjoint in
    // the wrong index space is refused.
    let scc_options = &generated.scc_options;
    let shells = &generated.scc_potential.shells;
    let ao_shell = &generated.scc_potential.ao_shell;
    let coordination = &generated.coordination;
    let view = calculator
        .parameters()
        .gxtb_with_shifts(state.nn_shift_view());
    // A builder runs only when the assembly registered an adjoint for one of
    // its families — the registration IS the record of which legs are on for
    // this state, so no option is re-derived here.
    let wants = |family: DerivativeFamily| order.contains(&family);
    match molecule.cell() {
        Some(cell) => {
            if wants(DerivativeFamily::RawOverlap) || wants(DerivativeFamily::H0) {
                let _ = build_periodic_band_matrices_into(
                    molecule,
                    cell,
                    shells,
                    &coordination.derivatives,
                    &coordination.basis_derivatives,
                    scc_options,
                    periodic_band_cutoff(shells),
                    &mut sink,
                )?;
            }
        }
        None => {
            // `∂S` and `∂S̃` from the molecular pair builder, over the q-vSZP
            // BASIS CN chain — what `build_generated_cycle` hands it.
            if wants(DerivativeFamily::RawOverlap) || wants(DerivativeFamily::ScaledOverlap) {
                let _ = build_overlap_matrices_into(
                    molecule,
                    shells,
                    &coordination.basis_derivatives,
                    scc_options,
                    &mut sink,
                )?;
            }
        }
    }
    if wants(DerivativeFamily::H0Anisotropy) {
        // The anisotropy's CN chain runs over the q-vSZP BASIS CN (what
        // `build_generated_cycle` hands `resolve_generated_h0_anisotropy`),
        // not the general erf CN the shell kernels use. The first streamed
        // pass passed the general one and missed by 6.9e-5 relative — the
        // parity gate is what caught it.
        let _ = build_generated_h0_anisotropy_into(
            &view,
            molecule,
            shells,
            &coordination.basis_derivatives,
            scc_options,
            generated.ao_count,
            &mut sink,
        )?;
    }
    if wants(DerivativeFamily::AcpProjector) {
        let _ = build_acp_projector_overlap_into(
            &view,
            molecule,
            shells,
            &coordination.basis_derivatives,
            scc_options,
            true,
            &mut sink,
            None,
        )?;
    }
    if wants(DerivativeFamily::ChargeGamma2) {
        let _ = build_charge_gamma2_into(
            &view,
            molecule,
            shells,
            &coordination.values,
            &coordination.derivatives,
            scc_options.include_second_order_hubbard_cn_scaling,
            true,
            &mut sink,
        )?;
    }
    if wants(DerivativeFamily::ChargeTau3) {
        let _ = build_charge_tau3_into(
            &view,
            molecule,
            shells,
            &coordination.values,
            &coordination.derivatives,
            scc_options.include_second_order_hubbard_cn_scaling,
            true,
            &mut sink,
        )?;
    }
    if wants(DerivativeFamily::MfxGamma) {
        let _ = build_mfx_gamma_into(
            &view,
            molecule,
            shells,
            ao_shell,
            &coordination.values,
            true,
            &mut sink,
        )?;
    }
    if wants(DerivativeFamily::MfxBocorr) {
        let _ = build_bocorr_kernel_into(&view, molecule, shells, ao_shell, true, &mut sink)?;
    }
    crate::diagnostics::rss_lap("streamed: contraction pass done");
    let outputs = if let Some(captured) = capture {
        let _scope = crate::profiler::profile_scope("gradient.capture_adjoints");
        captured.basis_charge.resize(nat, 0.0);
        captured.basis_coordination.resize(nat, 0.0);
        for (key, value) in sink.chain_traces() {
            let target = match key {
                crate::integrals::ChainKey::Charge(atom) => captured.basis_charge.get_mut(atom),
                crate::integrals::ChainKey::Coordination(atom) => {
                    captured.basis_coordination.get_mut(atom)
                },
                crate::integrals::ChainKey::Field(..) => None,
            };
            if let Some(slot) = target {
                *slot += value;
            }
        }
        sink.finish_with_adjoints(Some(&mut captured.families))
    } else {
        sink.finish()
    };
    if outputs.len() != order.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "streamed gradient contraction slots".to_string(),
            expected: format!("{} slots", order.len()),
            actual: format!("{} slots", outputs.len()),
        });
    }
    for output in &outputs {
        if output.len() != 3 * nat {
            return Err(GxtbError::DimensionMismatch {
                context: "streamed gradient slot output".to_string(),
                expected: format!("{} components", 3 * nat),
                actual: format!("{} components", output.len()),
            });
        }
        for atom in 0..nat {
            for axis in 0..3 {
                result.gradient[atom][axis] += output[3 * atom + axis];
            }
        }
    }
    let report = StreamedGradientReport {
        legs,
        families: order.iter().map(|family| format!("{family:?}")).collect(),
    };
    Ok((result, generated, report))
}
