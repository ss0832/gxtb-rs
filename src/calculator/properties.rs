// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Exposing existing quantities (design §16.2): the converged electronic structure as ONE returnable
//! object — the quantities the crate already computes and then discards.
//!
//! Property-list items 11 (the EEQ-BC atomic charges the q-vSZP basis was
//! built from), 13 (the overlap matrix), 14 (the core Hamiltonian), 16 (the
//! density matrix), 17 (the occupations), 18 (the Fermi level), 21 (the
//! reference valence electron count) and 22 (the Mulliken gross populations
//! per AO and per shell) all exist inside [`crate::calculator::ElectronicState`]
//! or [`crate::integrals::GeneratedScfState`], and until this module existed
//! none of them was returned by a surface. All eight are returned NOW, by
//! [`electronic_structure_report`] below: it is the single `pub fn` the CLI,
//! Python (`gxtb_rs.electronic_structure`) and ASE
//! (`GxTB.get_electronic_structure`) wrappers call (design §11c), and it is the
//! place the free identities are MEASURED rather than assumed. (The sentence
//! read "none of them is returned by a surface" in the present tense until
//!, which this module had itself falsified.)
//!
//! # Why one report rather than eight accessors
//!
//! The eight quantities are not independent: `Tr(PS)` must be the electron
//! count, the per-AO gross populations must sum to the per-shell ones and
//! those to the atomic charges, and the occupations must sum to the same
//! electron count. Returned separately, a caller can pair a density from one
//! run with an overlap from another and every one of those identities becomes
//! unverifiable. Returned together, they are measured once, here, and the
//! measured residuals travel on the report ([`ElectronicStructureReport::identities`]).
//!
//! # The open-shell rule
//!
//! For an unrestricted state the occupations and the Fermi level are TWO
//! numbers, one per spin channel, and they are generally different. They are
//! therefore carried in [`SpinResolved`], which has no "the" variant: a caller
//! must say which channel it means, and an open-shell state cannot silently
//! deliver one channel's Fermi level as if it were the state's.

use crate::calculator::OrbitalAnalysis;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::output::orbitals::{FrontierOrbitals, orbital_report_for_run};

/// Largest residual an [`ElectronicStructureReport`] identity may show before
/// the report warns and reports `converged == false`.
///
/// These are ALGEBRAIC identities of one converged wavefunction (`Tr(PS) = N`,
/// the population sums, `Σf = N`), not convergence criteria: they hold for any
/// `(P, S)` pair that came from the same diagonalization, however loosely the
/// SCF was converged. The floor is therefore a floating-point floor, sized for
/// the `O(nao²)` accumulations behind `Tr(PS)`, and not a physics tolerance.
pub const ELECTRONIC_STRUCTURE_IDENTITY_TOLERANCE: f64 = 1.0e-9;

/// A quantity that is ONE number for a restricted state and TWO different
/// numbers for an unrestricted one.
///
/// There is deliberately no `fn get(&self) -> &T`. The Fermi level of an
/// open-shell state is not a number — the α and β fillings have their own
/// levels — and an accessor that returned "the" value would have to pick one
/// silently. Callers match, or ask for the channel they mean.
#[derive(Clone, Debug, PartialEq)]
pub enum SpinResolved<T> {
    /// A closed-shell (spin-restricted) state: one value for both spins.
    Restricted(T),
    /// An open-shell (spin-unrestricted) state: the α and β values, which are
    /// in general different.
    Unrestricted {
        /// The α channel's value.
        alpha: T,
        /// The β channel's value.
        beta: T,
    },
}

impl<T> SpinResolved<T> {
    /// The restricted value, or `None` for an unrestricted state.
    pub fn restricted(&self) -> Option<&T> {
        match self {
            Self::Restricted(value) => Some(value),
            Self::Unrestricted { .. } => None,
        }
    }

    /// The α value — the restricted value for a closed-shell state, where the
    /// two channels are equal by construction.
    pub fn alpha(&self) -> &T {
        match self {
            Self::Restricted(value) => value,
            Self::Unrestricted { alpha, .. } => alpha,
        }
    }

    /// The β value — the restricted value for a closed-shell state.
    pub fn beta(&self) -> &T {
        match self {
            Self::Restricted(value) => value,
            Self::Unrestricted { beta, .. } => beta,
        }
    }

    /// `true` when the two channels are carried separately.
    pub fn is_open_shell(&self) -> bool {
        matches!(self, Self::Unrestricted { .. })
    }
}

/// Property-list item 22: the Mulliken gross populations at every resolution,
/// with the index maps that relate them.
///
/// The three levels are nested sums — AO into shell, shell into atom — and the
/// report measures that they really are ([`ElectronicStructureIdentities`]).
/// The two charge vectors follow the g-xTB sign convention `q = q_reference −
/// population`, so a POSITIVE charge is electron-deficient.
#[derive(Clone, Debug, PartialEq)]
pub struct MullikenPopulations {
    /// Gross population per AO, `p_μ = Σ_ν P_μν S_μν` (length `nao`).
    pub ao: Vec<f64>,
    /// Gross population per shell, `Σ_{μ ∈ shell} p_μ` (length `nshell`).
    pub shell: Vec<f64>,
    /// Shell charge `q_s = q_ref,s − p_s` (length `nshell`).
    pub shell_charges: Vec<f64>,
    /// Atomic charge `q_A = Σ_{s ∈ A} q_s` (length `nat`).
    pub atomic_charges: Vec<f64>,
    /// AO index → shell index (length `nao`).
    pub ao_shell: Vec<usize>,
    /// Shell index → atom index (length `nshell`).
    pub shell_atoms: Vec<usize>,
}

/// The measured residuals of the identities that must hold between the parts
/// of one converged wavefunction.
///
/// Every entry is `|left − right|` of an identity, so `0` is perfect and the
/// report warns above [`ELECTRONIC_STRUCTURE_IDENTITY_TOLERANCE`]. They are
/// stored rather than asserted because a library must return its diagnostics,
/// not panic on them — the tests assert on these fields.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElectronicStructureIdentities {
    /// `|Tr(P S) − N|`, the density/overlap pair against the electron count.
    pub trace_ps_vs_electrons: f64,
    /// `|Σ_μ p_μ − Σ_s p_s|`, the per-AO populations against the per-shell ones.
    pub ao_sum_vs_shell_sum: f64,
    /// `|Σ_s q_s − Σ_A q_A|`, the shell charges against the atomic charges.
    pub shell_charge_sum_vs_atomic: f64,
    /// `|Σ_channels Σ_p f_p − N|`, the occupations against the electron count.
    pub occupation_sum_vs_electrons: f64,
    /// `|(reference valence electrons − molecular charge) − N|`, item 21
    /// against the electron count the SCF actually filled.
    pub reference_electrons_vs_electrons: f64,
}

impl ElectronicStructureIdentities {
    /// The largest residual of the five.
    pub fn worst(&self) -> f64 {
        [
            self.trace_ps_vs_electrons,
            self.ao_sum_vs_shell_sum,
            self.shell_charge_sum_vs_atomic,
            self.occupation_sum_vs_electrons,
            self.reference_electrons_vs_electrons,
        ]
        .into_iter()
        .fold(0.0_f64, f64::max)
    }
}

/// Exposing existing quantities: everything a converged single point knows about its own electronic
/// structure, in one object (property-list items 11, 13, 14, 15, 16, 17, 18,
/// 21, 22).
///
/// Built by [`electronic_structure_report`]. Matrices are in the internal AO
/// basis: metric-normalized real pure-spherical q-vSZP functions, AO order =
/// shell order with `m = −l..+l` ascending within a shell. ATOMIC UNITS
/// throughout.
#[derive(Clone, Debug)]
pub struct ElectronicStructureReport {
    /// Item 13: the AO overlap matrix `S` (`nao × nao`).
    pub overlap: Matrix,
    /// Item 14: the core Hamiltonian `H0` (`nao × nao`), the EHT/`H0` block
    /// BEFORE the SCC potential is added.
    pub core_hamiltonian: Matrix,
    /// Item 16: the converged TOTAL density matrix `P` (`nao × nao`).
    pub density: Matrix,
    /// Item 16, α channel — `None` for a restricted state.
    pub alpha_density: Option<Matrix>,
    /// Item 16, β channel — `None` for a restricted state.
    pub beta_density: Option<Matrix>,
    /// Item 15: the converged orbital energies (Eh, ascending) per channel.
    pub orbital_energies: SpinResolved<Vec<f64>>,
    /// Item 17: the occupations the converged density was built from, at the
    /// run's own electronic temperature. At `kt > 0` these are the FERMI
    /// occupations (fractional near the gap), not the integer aufbau fill.
    ///
    /// Restricted occupations run over `[0, 2]`; each unrestricted channel's
    /// run over `[0, 1]`.
    pub occupations: SpinResolved<Vec<f64>>,
    /// Item 18: the Fermi level (Eh) of the filling that produced
    /// [`Self::occupations`]. At `kt = 0` it is the aufbau HOMO/LUMO midpoint;
    /// `NaN` when there is no level to report (no electrons, or no orbitals).
    pub fermi_level: SpinResolved<f64>,
    /// The electronic temperature (Hartree) the occupations were built at.
    pub electronic_kt: f64,
    /// Item 11: the EEQ-BC atomic charges the q-vSZP basis was built from
    /// (length `nat`). See [`Self::eeq_charges_are_seeded`] before reading
    /// them as "the EEQ charges".
    pub eeq_charges: Vec<f64>,
    /// `true` when [`Self::eeq_charges`] really is the EEQ-BC solution of the
    /// input geometry. `false` when the run overrode the seed
    /// (`initial_charges`) or iterated the basis charges against the Mulliken
    /// ones (`iterate_qvszp_basis_charges`), in which case the vector is the
    /// basis charge the SCF used and NOT the EEQ model's own answer. A warning
    /// says so as well.
    pub eeq_charges_are_seeded: bool,
    /// Item 22: the Mulliken gross populations per AO, per shell, and the
    /// charges they sum to.
    pub mulliken: MullikenPopulations,
    /// Item 21: `Σ_shells` reference valence occupation — the model's total
    /// valence electron count of the NEUTRAL system, before the molecular
    /// charge is subtracted. This is the number `q = q_reference − population`
    /// is measured against.
    pub reference_valence_electrons: f64,
    /// Item 21, resolved per shell (length `nshell`).
    pub reference_shell_populations: Vec<f64>,
    /// The molecular charge that was subtracted from
    /// [`Self::reference_valence_electrons`] to get [`Self::electron_count`].
    pub molecular_charge: i32,
    /// The electron count the SCF filled (`Σ` over every channel of
    /// [`Self::occupations`]).
    pub electron_count: f64,
    /// The measured identity residuals — read these before trusting anything
    /// above.
    pub identities: ElectronicStructureIdentities,
    /// `true` when the SCF converged, the orbital report verified its own
    /// density, and every identity landed within
    /// [`ELECTRONIC_STRUCTURE_IDENTITY_TOLERANCE`].
    pub converged: bool,
    /// Non-fatal observations, from the RETURNED measurements above.
    pub warnings: Vec<String>,
}

impl ElectronicStructureReport {
    /// Number of AOs.
    pub fn ao_count(&self) -> usize {
        self.overlap.nrows()
    }

    /// Number of shells.
    pub fn shell_count(&self) -> usize {
        self.reference_shell_populations.len()
    }

    /// Number of atoms.
    pub fn atom_count(&self) -> usize {
        self.mulliken.atomic_charges.len()
    }

    /// `true` when the state carries separate α and β densities.
    pub fn is_open_shell(&self) -> bool {
        self.alpha_density.is_some()
    }
}

/// Exposing existing quantities: build the [`ElectronicStructureReport`] of a converged run.
///
/// `options` must be the options the state was generated with: the
/// occupations are rebuilt at `options.resolved_electronic_kt()` and checked
/// against the state's own density, so a wrong temperature shows up as a
/// warning and `converged == false` rather than as a plausible-looking table
/// (the same rule as [`orbital_report_for_run`]).
///
/// ```no_run
/// use gxtb_rs::calculator::properties::electronic_structure_report;
/// use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, Molecule, CoordinateUnit, ParameterStore};
///
/// let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
/// let molecule = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom)?;
/// let options = GeneratedScfOptions::default();
/// let state = calculator.generate_scf_state(&molecule, options.clone())?;
/// let report = electronic_structure_report(&state, &options)?;
/// assert!(report.identities.worst() < 1.0e-9);
/// # Ok::<(), gxtb_rs::GxtbError>(())
/// ```
///
/// # Errors
/// [`GxtbError::InvalidInput`] when the state carries no overlap, no `H0`, no
/// density or no shell map — i.e. when it did not come from a completed SCF.
pub fn electronic_structure_report(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<ElectronicStructureReport> {
    let state = &generated.electronic_state;
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!("electronic structure report: missing {what}"))
    };

    let overlap = state
        .overlap
        .as_ref()
        .ok_or_else(|| missing("the overlap"))?;
    let core_hamiltonian = state
        .h0_hamiltonian
        .as_ref()
        .ok_or_else(|| missing("the core Hamiltonian H0"))?;
    let density = state
        .density
        .as_ref()
        .ok_or_else(|| missing("the converged density"))?;
    let ao_shell = state
        .h0_ao_shell
        .as_ref()
        .ok_or_else(|| missing("the AO-to-shell map"))?;

    let mut warnings: Vec<String> = Vec::new();
    let electronic_kt = options.resolved_electronic_kt();

    // ---- items 15/17/18: the run's OWN filling ---------------------------
    // `orbital_report_for_run` refills at this kt with the SCF's own
    // `fermi_occupations_with_level` and checks the density it implies against
    // the density the SCF converged, so an aufbau column on a smeared state is
    // a reported mismatch rather than a plausible table.
    let orbitals = orbital_report_for_run(state, electronic_kt, options.scf.density_tolerance)?;
    for line in &orbitals.warnings {
        warnings.push(format!("[orbitals] {line}"));
    }
    let (orbital_energies, occupations, fermi_level) = spin_resolve(&orbitals.analysis, &orbitals)?;

    let electron_count = match &occupations {
        SpinResolved::Restricted(values) => values.iter().sum::<f64>(),
        SpinResolved::Unrestricted { alpha, beta } => {
            alpha.iter().sum::<f64>() + beta.iter().sum::<f64>()
        }
    };

    // ---- item 22: the Mulliken ladder ------------------------------------
    let shell_count = generated.reference_shell_populations.len();
    let ao = crate::scf::mulliken_ao_populations(density, overlap)?;
    let shell = crate::scf::mulliken_shell_populations(density, overlap, ao_shell, shell_count)?;
    let shell_charges = crate::scf::mulliken_shell_charges(
        &generated.reference_shell_populations,
        density,
        overlap,
        ao_shell,
    )?;
    let atom_count = generated.atomic_charges.len();
    let atomic_charges =
        crate::scf::mulliken_atomic_charges(&shell_charges, &generated.shell_atoms, atom_count)?;

    // ---- item 21: the reference valence electron count -------------------
    let reference_valence_electrons: f64 = generated.reference_shell_populations.iter().sum();
    let molecular_charge = generated.scc_potential.molecule.total_charge();

    // ---- item 11: the basis (EEQ-BC) charges ------------------------------
    let eeq_charges = generated.basis_q_input.clone();
    let eeq_charges_are_seeded =
        options.initial_charges.is_none() && !options.iterate_qvszp_basis_charges;
    if !eeq_charges_are_seeded {
        warnings.push(
            "the q-vSZP basis charges are NOT the EEQ-BC solution of this geometry (the run \
             supplied `initial_charges` or set `iterate_qvszp_basis_charges`); item 11 reports \
             the basis charge the SCF actually used"
                .to_string(),
        );
    }

    // ---- the identities ---------------------------------------------------
    let trace_ps = trace_product_symmetric(density, overlap)?;
    let identities = ElectronicStructureIdentities {
        trace_ps_vs_electrons: (trace_ps - electron_count).abs(),
        ao_sum_vs_shell_sum: (ao.iter().sum::<f64>() - shell.iter().sum::<f64>()).abs(),
        shell_charge_sum_vs_atomic: (shell_charges.iter().sum::<f64>()
            - atomic_charges.iter().sum::<f64>())
        .abs(),
        // Σ occupations against the electron count the SCF ITSELF filled
        // (`ElectronicState::electron_count`), which is set by the filling
        // routine from `nel` and not from the occupation vector — so this is
        // an independent identity. The first version compared against
        // `trace_ps`, which made it bit-identical to `trace_ps_vs_electrons`
        // and vacuous (an audit). When the state carries no count
        // (an older or hand-built state) the residual is NaN, which every
        // gate in the crate fails loudly rather than passes.
        occupation_sum_vs_electrons: match state.electron_count {
            Some(count) => (electron_count - count as f64).abs(),
            None => f64::NAN,
        },
        reference_electrons_vs_electrons: ((reference_valence_electrons
            - f64::from(molecular_charge))
            - electron_count)
            .abs(),
    };
    let worst = identities.worst();
    if !(worst <= ELECTRONIC_STRUCTURE_IDENTITY_TOLERANCE) {
        warnings.push(format!(
            "electronic-structure identity residual {worst:.3e} exceeds \
             {ELECTRONIC_STRUCTURE_IDENTITY_TOLERANCE:.1e} ({identities:?}); the returned parts \
             do not describe one wavefunction"
        ));
    }

    let scf_converged = generated.scc_converged
        && generated.scf.converged
        && generated
            .unrestricted_scf
            .as_ref()
            .is_none_or(|scf| scf.converged);
    if !scf_converged {
        warnings
            .push("the SCF did not converge; every quantity below is the last iterate".to_string());
    }

    Ok(ElectronicStructureReport {
        overlap: overlap.clone(),
        core_hamiltonian: core_hamiltonian.clone(),
        density: density.clone(),
        alpha_density: state.alpha_density.clone(),
        beta_density: state.beta_density.clone(),
        orbital_energies,
        occupations,
        fermi_level,
        electronic_kt,
        eeq_charges,
        eeq_charges_are_seeded,
        mulliken: MullikenPopulations {
            ao,
            shell,
            shell_charges,
            atomic_charges,
            ao_shell: ao_shell.clone(),
            shell_atoms: generated.shell_atoms.clone(),
        },
        reference_valence_electrons,
        reference_shell_populations: generated.reference_shell_populations.clone(),
        molecular_charge,
        electron_count,
        identities,
        converged: scf_converged
            && orbitals.converged
            && worst <= ELECTRONIC_STRUCTURE_IDENTITY_TOLERANCE,
        warnings,
    })
}

/// `Tr(P S)` for the symmetric pair, accumulated in AO-row order.
fn trace_product_symmetric(density: &Matrix, overlap: &Matrix) -> Result<f64> {
    if density.nrows() != overlap.nrows() || density.ncols() != overlap.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "Tr(P S)".to_string(),
            expected: format!("{} x {}", density.nrows(), density.ncols()),
            actual: format!("{} x {}", overlap.nrows(), overlap.ncols()),
        });
    }
    let mut trace = 0.0;
    for row in 0..density.nrows() {
        for col in 0..density.ncols() {
            trace += density[(row, col)] * overlap[(col, row)];
        }
    }
    Ok(trace)
}

/// Split the orbital report into the three [`SpinResolved`] columns, refusing
/// a report that carries neither a restricted nor a complete α/β pair.
type SpinColumns = (
    SpinResolved<Vec<f64>>,
    SpinResolved<Vec<f64>>,
    SpinResolved<f64>,
);

fn spin_resolve(
    analysis: &OrbitalAnalysis,
    report: &crate::output::orbitals::OrbitalReport,
) -> Result<SpinColumns> {
    let level = |frontier: Option<&FrontierOrbitals>| -> f64 {
        frontier.map(|f| f.fermi_level).unwrap_or(f64::NAN)
    };
    if let Some(set) = &analysis.restricted {
        return Ok((
            SpinResolved::Restricted(set.energies.clone()),
            SpinResolved::Restricted(set.occupations.clone()),
            SpinResolved::Restricted(level(report.restricted.as_ref())),
        ));
    }
    let (alpha, beta) = match (&analysis.alpha, &analysis.beta) {
        (Some(alpha), Some(beta)) => (alpha, beta),
        _ => {
            return Err(GxtbError::InvalidInput(
                "electronic structure report: the orbital analysis carries neither a restricted \
                 channel nor both spin channels"
                    .to_string(),
            ));
        }
    };
    Ok((
        SpinResolved::Unrestricted {
            alpha: alpha.energies.clone(),
            beta: beta.energies.clone(),
        },
        SpinResolved::Unrestricted {
            alpha: alpha.occupations.clone(),
            beta: beta.occupations.clone(),
        },
        SpinResolved::Unrestricted {
            alpha: level(report.alpha.as_ref()),
            beta: level(report.beta.as_ref()),
        },
    ))
}
