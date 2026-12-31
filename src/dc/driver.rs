// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Wiring divide-and-conquer to a molecule — or to a periodic cell at Γ
//! (the divide-and-conquer track): the torus partitioning of `partition` and the folded Γ Fock
//! of the production periodic SCF; a k-point grid is DC on the BvK supercell.
//!
//! There is deliberately very little here. [`run_dc`] partitions the molecule,
//! installs a [`DcSolver`] on the SCF options, and hands the whole thing to the
//! ordinary production entry point. The SCF, the SCC charges, the q-vSZP
//! effective charges, the energy assembly, the gradient and the stress all run
//! unchanged — they simply see the DC density, because the solver replaced the
//! step that produces it.
//!
//! # Honest accounting of what DC saves
//!
//! The one-electron setup (overlap, `H0`, the multipole integrals) is still
//! built for the whole molecule, and the global Fock is rebuilt once per cycle.
//! What DC removes is the `O(N³)` DIAGONALIZATION from every cycle: with `n`
//! subsystems of roughly `N/n` orbitals each it drops from `N³` to
//! `n·(N/n)³ = N³/n²`. The setup's own cost is untouched in v0.4.0 — a
//! linear-scaling setup needs neighbour-list and block-sparse machinery that
//! the divide-and-conquer track does not build. Anyone benchmarking this should say which part they
//! are measuring.
//!
//! One further cost note: the DEFAULT SCC mixer is the ADIIS/CDIIS hybrid,
//! whose residual is the commutator `FPS − SPF` — dense GEMMs, `O(N³)` per
//! cycle. That would put a cubic step back into every cycle, so a DC run
//! selects the legacy Fock-difference DIIS unless the caller asked for a
//! specific mixer. It is a different iteration path, not a different fixed
//! point.

use crate::calculator::{CalculationResult, GxtbCalculator};
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::Molecule;

use super::partition::{Partition, PartitionOptions, partition};
use super::scf::DcSolver;

/// A complete DC calculation: the ordinary result, plus what DC adds to it.
pub struct DcCalculation {
    /// The ordinary calculation result (energy, gradient, analyses).
    pub result: CalculationResult,
    /// The converged SCF state the result was assembled from.
    pub state: GeneratedScfState,
    /// The spatial partitioning the DC solver ran on.
    pub partition: Partition,
    /// The options the partitioning was built from (the exact gradient
    /// differentiates the smooth weights through them).
    pub partition_options: PartitionOptions,
    /// The one chemical potential shared by every subsystem (Eh).
    pub fermi_level: f64,
    /// `−T·S_el` (Eh, non-positive), central-region weighted.
    pub entropy_term: f64,
    /// Orbitals per subsystem — what the cubic diagonalization cost is paid on.
    pub subsystem_orbital_counts: Vec<usize>,
    /// The SCF options the run used, with the DC solver installed and the
    /// electronic temperature and mixer resolved — what a follow-up
    /// production pass (the stress, [`dc_stress`]) must be handed so it sees
    /// the same DC density.
    pub scf_options: GeneratedScfOptions,
}

impl DcCalculation {
    /// The Mermin free energy (Eh) — total energy minus `T·S_el`.
    ///
    /// This, not the total energy, is the DC energy: it is the quantity
    /// stationary in both the density and the occupations, so it is the one
    /// whose geometry derivative is the force.
    pub fn free_energy(&self) -> f64 {
        self.result.energy.free_energy()
    }
}

/// AO → atom map for the converged basis.
pub(crate) fn ao_atom_map(state: &GeneratedScfState) -> Result<Vec<usize>> {
    let ao_shell = state
        .electronic_state
        .h0_ao_shell
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("DC needs the AO→shell map".to_string()))?;
    let shells = state
        .electronic_state
        .h0_shells
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("DC needs the shell table".to_string()))?;
    ao_shell
        .iter()
        .map(|&shell| {
            shells.get(shell).map(|s| s.atom).ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "AO references shell {shell}, but only {} shells exist",
                    shells.len()
                ))
            })
        })
        .collect()
}

/// Run a DC-g-xTB calculation on a molecule or on a periodic cell at Γ.
///
/// # Errors
/// An explicit k-point grid is refused (run DC on the Born–von-Kármán
/// supercell at Γ instead); the partition's cell-width guard refuses a cell
/// narrower than one subsystem; SCF failures are annotated with the DC
/// remedy.
pub fn run_dc(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: GeneratedScfOptions,
    partition_options: &PartitionOptions,
    electronic_kt: f64,
) -> Result<DcCalculation> {
    // the periodic torus partition: a periodic cell runs at Γ on the torus partition (minimum-image
    // distances, the cell-width guard in `partition`); the folded Γ Fock is
    // what the local eigenproblems see, so nothing else changes. A k-point
    // grid is expressed as DC on the BvK supercell at Γ (the folding
    // identity of `tests/dc_periodic.rs` is the gate).
    if scf_options.kpoint_grid.is_some() {
        return Err(GxtbError::InvalidInput(
            "DC-g-xTB with an explicit k-point grid: run DC on the Born-von-Karman supercell at \
             Γ instead (the two are the same calculation by the folding identity; the k-point \
             driver has no local-eigenproblem seam)"
                .to_string(),
        ));
    }
    let partition = partition(molecule, partition_options)?;

    // The AO→atom map is only known once the basis exists, and the basis is
    // built inside the state builder. A one-cycle probe run gets it without
    // paying for a molecular solve; its density is discarded.
    let mut probe_options = scf_options.clone();
    probe_options.scf.max_cycles = 1;
    probe_options.permit_unconverged_scf = true;
    let probe = calculator.generate_scf_state(molecule, probe_options)?;
    let ao_atom = ao_atom_map(&probe)?;
    drop(probe);

    let solver = std::sync::Arc::new(DcSolver::new(&partition, &ao_atom, electronic_kt)?);
    let subsystem_orbital_counts = solver.subsystem_orbital_counts();

    let mut options = scf_options;
    options.scf.electronic_kt = Some(electronic_kt);
    // See the module docs: the default hybrid mixer's commutator residual is
    // O(N³) per cycle, which is the cost DC exists to remove.
    if options.scf.mixer.is_none() {
        options.scf.mixer = Some(crate::accel::MixerKind::Legacy);
    }
    options.scf.dc = Some(solver.clone());

    let run_options = options.clone();
    let (result, state) = match calculator.calculate_with_generated_state(molecule, run_options) {
        Ok(pair) => pair,
        Err(error) => return Err(annotate_dc_failure(error, &solver)),
    };

    let dc = state.scf.dc.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "DC solve produced no DC outputs — the solver was installed but the driver did \
             not use it"
                .to_string(),
        )
    })?;
    Ok(DcCalculation {
        fermi_level: dc.fermi_level,
        entropy_term: dc.entropy_term,
        result,
        partition,
        partition_options: partition_options.clone(),
        subsystem_orbital_counts,
        state,
        scf_options: options,
    })
}

/// The DC stress tensor (Eh/bohr³) of a periodic DC run: the production
/// stress path re-converges the SCF with the DC solver installed, so every
/// strain leg reads the DC density and the DC energy-weighted density (the
/// `energy_weighted_density_override` the DC step sets). Same two-layer
/// status as the DC gradient: exact in the single-subsystem limit, a
/// Yang–Lee residual on a real partition.
///
/// A fresh solver is built from the run's partition so the limit-cycle
/// history of the energy run does not leak into the stress run.
///
/// # Errors
/// A molecule without a cell; a DC run whose electronic temperature was not
/// resolved; whatever the stress path refuses.
pub fn dc_stress(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    dc: &DcCalculation,
    fd_strain_step: f64,
) -> Result<[[f64; 3]; 3]> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "DC stress needs a periodic cell".to_string(),
        ));
    }
    let electronic_kt = dc.scf_options.scf.electronic_kt.ok_or_else(|| {
        GxtbError::InvalidInput(
            "DC stress: the DC run carries no resolved electronic temperature".to_string(),
        )
    })?;
    let ao_atom = ao_atom_map(&dc.state)?;
    let solver = std::sync::Arc::new(DcSolver::new(&dc.partition, &ao_atom, electronic_kt)?);
    let mut options = dc.scf_options.clone();
    options.scf.dc = Some(solver);
    crate::calculator::periodic_stress(calculator, molecule, &options, fd_strain_step)
}

/// Turn a bare non-convergence into one that says what to do about it.
///
/// A DC SCF that oscillates with a stable period reports as "did not converge
/// in N cycles" — the message that sends a user to raise `max_cycles`, the one
/// remedy that cannot work on a limit cycle.
fn annotate_dc_failure(error: GxtbError, solver: &DcSolver) -> GxtbError {
    let message = error.to_string();
    if !message.contains("did not converge") {
        return error;
    }
    let hint = match solver.limit_cycle() {
        Some(period) => format!(
            " — the atomic charges settled into a LIMIT CYCLE of period {period}: they are \
             oscillating stably, not converging, so more cycles will not help. Raise the \
             electronic temperature (--etemp) or switch to smooth partitioning (--dc-smooth), \
             reading its applicability warnings first"
        ),
        None => " — the charges are still moving; more cycles, a smaller --scf-density-tol, or \
                 a higher --etemp may help"
            .to_string(),
    };
    GxtbError::InvalidInput(format!("DC: {message}{hint}"))
}

// ---------------------------------------------------------------------------
// Report (design §11c (the surface-wiring backlog)): the DC narration, including the two caveats that
// decide whether the numbers may be used at all.
// ---------------------------------------------------------------------------

/// A `--dc` run: the calculation plus the narration and the caveats.
///
/// Two of the lines are load-bearing rather than decorative:
///
/// - **smooth partitioning carries an over-binding bias** that does NOT cancel
///   between a complex and its fragments, so it must not be used for
///   interaction energies or NVE dynamics; and
/// - **the DC gradient is approximate**: the Yang–Lee DC energy is not
///   variational, so the ordinary assembly gradient evaluated at the DC
///   density carries a residual no implementation care removes.
///
/// Both reach every surface through `warnings` / `messages`.
pub struct DcReport {
    /// The DC calculation itself.
    pub calculation: DcCalculation,
    /// The electronic temperature actually used (Hartree).
    pub electronic_kt: f64,
    /// The partition options actually used (after the preset and overrides).
    pub partition_options: PartitionOptions,
    /// Both self-consistency loops closed (design §2.2): the inner SCF AND the
    /// outer SCC basis-charge loop.
    ///
    /// `run_dc` refuses an unconverged SCF unless the caller opted into
    /// `permit_unconverged_scf`, so on the default policy this is `true`
    /// wherever a report exists at all. It is still carried rather than
    /// implied, because the flag is what design §2.2 asks every surface to be
    /// able to READ — a caller that raised `permit_unconverged_scf` (or the
    /// SCC loop that ran out of cycles without the SCF failing) would
    /// otherwise get numbers indistinguishable from converged ones.
    pub converged: bool,
    /// Every line the CLI prints for this report, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that is a warning.
    pub warnings: Vec<String>,
}

/// Run DC-g-xTB and narrate it.
///
/// `preset` is `None`, `"conservative"` or `"delocalized"`; the delocalized
/// preset carries a 3000 K electronic temperature as PART OF THE PRESET, and an
/// explicit `electronic_kt` (Hartree) still wins. `central_angstrom` /
/// `buffer_angstrom` override the radii, `smooth` takes a
/// [`super::partition::parse_partition_kind`] spec.
///
/// DC reports a FREE energy: `A = E − T·S_el` is the quantity the method is
/// stationary in, and [`DcCalculation::free_energy`] is it. Calling the
/// internal `result.energy.total()` "the energy" would invite comparison with a
/// molecular `total()` that means something else.
#[allow(clippy::too_many_arguments)]
pub fn dc_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    preset: Option<&str>,
    central_angstrom: Option<f64>,
    buffer_angstrom: Option<f64>,
    smooth: Option<&str>,
    electronic_kt: Option<f64>,
) -> Result<DcReport> {
    use super::partition::{ANGSTROM_TO_BOHR, PartitionKind, parse_partition_kind};

    // The delocalized preset carries a 3000 K electronic temperature as part of
    // the preset, not as a separate suggestion — an explicit --etemp still wins.
    let mut partition_options = match preset {
        None => PartitionOptions::default(),
        Some("conservative") => PartitionOptions::conservative(),
        Some("delocalized") => PartitionOptions::delocalized(),
        Some(other) => {
            return Err(GxtbError::InvalidInput(format!(
                "unknown --dc-preset '{other}'; expected 'conservative' or 'delocalized'"
            )));
        }
    };
    let mut kt = electronic_kt.unwrap_or_else(|| {
        if preset == Some("delocalized") {
            3000.0 * crate::KT_PER_KELVIN
        } else {
            300.0 * crate::KT_PER_KELVIN
        }
    });
    if let Some(explicit) = electronic_kt {
        kt = explicit;
    }
    if let Some(value) = central_angstrom {
        partition_options.central_radius = value * ANGSTROM_TO_BOHR;
    }
    if let Some(value) = buffer_angstrom {
        partition_options.buffer_radius = value * ANGSTROM_TO_BOHR;
    }
    if let Some(spec) = smooth {
        partition_options.kind = parse_partition_kind(spec)?;
    }

    let mut calculation = run_dc(
        calculator,
        molecule,
        scf_options.clone(),
        &partition_options,
        kt,
    )?;
    // v0.6.0: the reported gradient is the EXACT derivative of the DC free
    // energy (the adjoint of the DC map, `super::gradient`) wherever the
    // adjoint is built — any run (restricted, or unrestricted with one
    // adjoint per spin channel) at a positive temperature. A zero-temperature
    // run keeps the assembly gradient and says so.
    let exact = if kt > 0.0 {
        let exact = super::gradient::exact_dc_gradient(calculator, molecule, &calculation)?;
        calculation.result.gradient = exact.gradient.clone();
        Some(exact)
    } else {
        None
    };

    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    log.say("DC-g-xTB (EXPERIMENTAL)");
    log.say(format!(
        "  partition          = {} subsystem(s), central {:.2} A, buffer {:.2} A, {}",
        calculation.partition.subsystems.len(),
        partition_options.central_radius / ANGSTROM_TO_BOHR,
        partition_options.buffer_radius / ANGSTROM_TO_BOHR,
        match partition_options.kind {
            PartitionKind::Hard => "hard weights".to_string(),
            PartitionKind::Becke { stiffness } => format!("Becke weights (k = {stiffness})"),
            PartitionKind::Erf { sigma } => {
                format!("erf weights (sigma = {:.3} A)", sigma / ANGSTROM_TO_BOHR)
            }
        }
    ));
    let counts = &calculation.subsystem_orbital_counts;
    let largest = counts.iter().copied().max().unwrap_or(0);
    log.say(format!(
        "  subsystem orbitals = {} max, {} summed (whole system {}) — the cubic \
         diagonalization cost is paid on the max, once per subsystem",
        largest,
        counts.iter().sum::<usize>(),
        calculation.state.ao_count
    ));
    log.say(format!(
        "  electronic temp    = {:.1} K",
        kt / crate::KT_PER_KELVIN
    ));
    log.say(format!(
        "  cycles             = {} SCC (basis-charge) x up to {} SCF",
        calculation.state.scc_cycles,
        calculation
            .state
            .scf
            .history
            .len()
            .max(calculation.state.scf.cycles)
    ));
    log.say(format!(
        "  chemical potential = {:.10} Eh",
        calculation.fermi_level
    ));
    log.say(format!(
        "  total energy       = {:.10} Eh   (E, internal, ALL terms)",
        calculation.result.energy.total()
    ));
    log.say(format!(
        "  -T*S_el            = {:.10} Eh   (central-region weighted)",
        calculation.entropy_term
    ));
    log.say(format!(
        "  free energy        = {:.10} Eh   (A = E - T*S_el; THIS is the DC energy)",
        calculation.free_energy()
    ));
    let max_force = calculation
        .result
        .gradient
        .iter()
        .flat_map(|g| g.iter())
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    log.say(format!("  max |gradient|     = {max_force:.6e} Eh/bohr"));
    for warning in calculation.partition.warnings() {
        log.warn(format!("  warning: {warning}"));
    }
    if !matches!(partition_options.kind, PartitionKind::Hard) {
        log.warn(
            "  warning: smooth partitioning is a convergence aid for delocalized systems. It \
             carries an over-binding bias that does NOT cancel between a complex and its \
             fragments, so do not use it for interaction energies, and it is not suitable for \
             NVE molecular dynamics.",
        );
    }
    match &exact {
        Some(exact) => log.say(format!(
            "  gradient route     = exact (the Yang-Lee DC energy is not variational; the \
             density response enters through the adjoint of the DC map: non-variational \
             residual {:.3e}, adjoint residual {:.3e} in {} kernel applications)",
            exact.non_variational_residual, exact.adjoint_residual, exact.adjoint_iterations
        )),
        None => log.warn(
            "  warning: the gradient is the ordinary g-xTB assembly evaluated at the DC density \
             (a zero-temperature DC map is not differentiable, so it has no adjoint). The \
             Yang-Lee DC energy is NOT variational, so this gradient carries a residual; treat \
             it as approximate.",
        ),
    }
    let converged = calculation.state.scf.converged && calculation.state.scc_converged;
    if !converged {
        log.warn(
            "  warning: the DC self-consistency did not close (the SCF or the outer SCC \
             basis-charge loop); every number above is from an UNCONVERGED density",
        );
    }
    let (messages, warnings) = log.into_parts();
    Ok(DcReport {
        calculation,
        electronic_kt: kt,
        partition_options,
        converged,
        messages,
        warnings,
    })
}

/// DC-g-xTB on a PERIODIC cell at Γ (the divide-and-conquer track), narrated.
///
/// The same driver as [`dc_report`] — [`run_dc`] partitions the TORUS
/// (minimum-image distances) and the folded Γ Fock is what the local
/// eigenproblems see, so nothing about the DC reduction changes — plus the two
/// statements that only a cell can make: the run is at Γ (an explicit k-point
/// grid is [`run_dc`]'s typed refusal toward the Born–von-Kármán supercell),
/// and the cell volume the free energy belongs to.
///
/// A molecule WITHOUT a cell is refused here rather than silently reported as
/// a molecular run: the two are different entry points on every surface
/// (`--dc` / `gxtb_rs.divide_conquer` / `GxTB.get_divide_conquer` against
/// `gxtb_rs.periodic_dc` / `GxTB.get_periodic_dc`), and a periodic request
/// answered with molecular numbers is the drift design §11c exists to stop.
///
/// # Errors
/// A molecule with no cell; everything [`dc_report`] refuses (an explicit
/// k-point grid, the cell-width guard, an unconverged DC SCF).
#[allow(clippy::too_many_arguments)]
pub fn periodic_dc_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    preset: Option<&str>,
    central_angstrom: Option<f64>,
    buffer_angstrom: Option<f64>,
    smooth: Option<&str>,
    electronic_kt: Option<f64>,
) -> Result<DcReport> {
    let volume = molecule
        .cell()
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "periodic DC-g-xTB needs a CELL: this structure has none. Use the molecular DC \
                 entry point (`dc::dc_report`, the CLI `--dc`, `gxtb_rs.divide_conquer`, \
                 `GxTB.get_divide_conquer`) for a molecule"
                    .to_string(),
            )
        })?
        .volume();
    let mut report = dc_report(
        calculator,
        molecule,
        scf_options,
        preset,
        central_angstrom,
        buffer_angstrom,
        smooth,
        electronic_kt,
    )?;
    let mut log = crate::features::ReportLog::new();
    log.say(format!(
        "  cell volume        = {volume:.6} bohr^3 ({} atom(s); the free energy is PER CELL)",
        molecule.len()
    ));
    log.say(
        "  sampling           = GAMMA only. A k-point grid is the SAME calculation as DC on \
         the Born-von-Karman supercell at Gamma (the folding identity), and `run_dc` refuses \
         an explicit grid rather than silently sampling one point of it.",
    );
    let (messages, warnings) = log.into_parts();
    report.messages.extend(messages);
    report.warnings.extend(warnings);
    Ok(report)
}

/// The DC stress of a periodic DC run: the tensor, the pressure and the
/// caveat that decides whether either may be used.
///
/// The stress is the ordinary production strain path evaluated with the DC
/// solver installed, so it is EXACT in the single-subsystem limit (gated
/// bit-for-bit against the production Γ stress in `tests/dc_periodic.rs`) and
/// carries the Yang–Lee residual of a real partition otherwise — the same
/// two-layer status the DC gradient has, for the same reason: the DC energy is
/// not variational.
pub struct DcStressReport {
    /// The DC run the stress was evaluated on (its own narration included).
    pub dc: DcReport,
    /// `σ_{ab}` in Eh/bohr³.
    pub stress: [[f64; 3]; 3],
    /// `−tr(σ)/3` (Eh/bohr³): positive under compression.
    pub pressure: f64,
    /// The finite strain step handed to the stress path. It is used only by
    /// the finite-difference fallback (standalone-OFX configurations); the
    /// production unified-exchange path is the analytic single-SCF tensor and
    /// ignores it.
    pub fd_strain_step: f64,
    /// The cell volume the tensor divides by (bohr³).
    pub volume: f64,
    /// The DC run's convergence (design §2.2); the stress path re-converges the
    /// SCF itself and REFUSES rather than returning an unconverged tensor, so
    /// this is the flag that can be false.
    pub converged: bool,
    /// Every line a report printer emits, in order: the DC narration followed
    /// by the stress block.
    pub messages: Vec<String>,
    /// The subset of `messages` that is a warning.
    pub warnings: Vec<String>,
}

/// Run periodic DC-g-xTB and take its stress tensor, narrated.
///
/// One entry point rather than two, because the stress needs the run's own
/// partition and resolved electronic temperature ([`DcCalculation::scf_options`]):
/// a surface that ran the two separately would be free to hand the stress a
/// different partition than the energy, which is exactly the kind of drift
/// design §11c removes.
///
/// # Errors
/// A structure with no cell; everything [`periodic_dc_report`] and
/// [`dc_stress`] refuse.
#[allow(clippy::too_many_arguments)]
pub fn dc_stress_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    preset: Option<&str>,
    central_angstrom: Option<f64>,
    buffer_angstrom: Option<f64>,
    smooth: Option<&str>,
    electronic_kt: Option<f64>,
    fd_strain_step: f64,
) -> Result<DcStressReport> {
    if !(fd_strain_step > 0.0) || !fd_strain_step.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "DC stress: the finite strain step must be finite and positive, got {fd_strain_step}"
        )));
    }
    let dc = periodic_dc_report(
        calculator,
        molecule,
        scf_options,
        preset,
        central_angstrom,
        buffer_angstrom,
        smooth,
        electronic_kt,
    )?;
    let volume = molecule
        .cell()
        .expect("periodic_dc_report refused a structure without a cell")
        .volume();
    // Restricted or (v0.6.0, the per-spin strain Focks) unrestricted: the
    // adjoint exists at every finite temperature.
    let exact_stress = dc.electronic_kt > 0.0;
    let stress = if exact_stress {
        super::gradient::exact_dc_stress(calculator, molecule, &dc.calculation)?.stress
    } else {
        dc_stress(calculator, molecule, &dc.calculation, fd_strain_step)?
    };
    let pressure = -(stress[0][0] + stress[1][1] + stress[2][2]) / 3.0;

    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    log.say("DC stress (EXPERIMENTAL)");
    log.say(format!("  volume             = {volume:.6} bohr^3"));
    log.say(format!(
        "  fd strain step     = {fd_strain_step:.3e} (used by the FD fallback only; the \
         production unified-exchange path is the analytic single-SCF tensor)"
    ));
    for (axis, row) in stress.iter().enumerate() {
        log.say(format!(
            "  sigma[{axis}]           = {:+.10e} {:+.10e} {:+.10e} Eh/bohr^3",
            row[0], row[1], row[2]
        ));
    }
    log.say(format!(
        "  pressure           = {pressure:+.10e} Eh/bohr^3   (-tr(sigma)/3)"
    ));
    let subsystems = dc.calculation.partition.subsystems.len();
    if exact_stress {
        log.say(format!(
            "  stress route       = exact (the density response of the DC map enters through \
             its adjoint; {subsystems} subsystem(s))"
        ));
    } else if subsystems > 1 {
        log.warn(format!(
            "  warning: the DC stress is the ordinary strain path evaluated at the DC density \
             (a zero-temperature DC run has no adjoint yet). On this \
             {subsystems}-subsystem partition it carries the Yang-Lee residual of the \
             non-variational DC energy. Validate before using it for cell relaxation."
        ));
    } else {
        log.say(
            "  note: one subsystem covers the cell, so the DC reduction is exact here and this \
             tensor reproduces the production Gamma stress (gated in tests/dc_periodic.rs).",
        );
    }
    let (messages, warnings) = log.into_parts();
    let mut all_messages = dc.messages.clone();
    all_messages.extend(messages);
    let mut all_warnings = dc.warnings.clone();
    all_warnings.extend(warnings);
    Ok(DcStressReport {
        converged: dc.converged,
        dc,
        stress,
        pressure,
        fd_strain_step,
        volume,
        messages: all_messages,
        warnings: all_warnings,
    })
}
