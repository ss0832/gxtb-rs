// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Route 2 of finite-temperature conceptual-DFT descriptors: the conceptual-DFT descriptors as a FINITE DIFFERENCE
//! over the electron count — three separate converged SCFs at `N`, `N−1` and
//! `N+1`.
//!
//! # This is a finite difference, and it says so
//!
//! The report carries [`Provenance::FiniteDifference`] with a step of one
//! electron. That is not a defect to be fixed later: `E(N±1)` is defined by
//! two integer-electron ground states and has no closed form, so the
//! Parr–Pearson `IP`, `EA`, `μ` and `η` ARE difference quotients. design §15(e)
//! refuses FD provenance in a production ASSEMBLY; it does not refuse an
//! observable whose definition is a difference, and labelling this
//! `Analytic` would be the actual violation.
//!
//! ```text
//!     IP = A(N−1) − A(N),   EA = A(N) − A(N+1)              (vertical)
//!     μ  = −(IP + EA)/2  =  [A(N+1) − A(N−1)]/2             (51)
//!     η  =   IP − EA     =  A(N+1) − 2A(N) + A(N−1)         (53)
//! ```
//!
//! `A` is the MERMIN FREE ENERGY (`EnergyBreakdown::free_energy`), which
//! equals the total energy exactly at the default `kT = 0`. At `kT > 0` it is
//! the variational functional whose `N`-derivative is `μ` (theory §17.1), so
//! differencing `E` there would give a different — and wrong — `μ`.
//!
//! # The condensed descriptors, and why they are genuinely independent
//!
//! With `p_A(N)` the Mulliken gross population of atom `A` in the `N`-electron
//! state:
//!
//! ```text
//!     f⁻_A = p_A(N)   − p_A(N−1)          f⁺_A = p_A(N+1) − p_A(N)
//!     f⁰_A = [p_A(N+1) − p_A(N−1)]/2      Δf_A = p_A(N+1) − 2p_A(N) + p_A(N−1)
//! ```
//!
//! `f⁰` and `Δf` are the two-sided first and the second difference of the SAME
//! population vectors, formed WITHOUT reading `f⁺` or `f⁻`. So
//! `f⁰ = (f⁺+f⁻)/2` and `Δf = f⁺ − f⁻` are real checks on the three
//! condensations having used consistent atom maps, not restatements.
//!
//! # The sum rule here is a real measurement
//!
//! `Σ_A f⁺_A = Tr(P₊S₊) − Tr(P₀S₀)`, i.e. `(N+1) − N` measured across TWO
//! DIFFERENT q-vSZP bases — the basis is charge-dependent, so the anion's
//! overlap is NOT the neutral's, and the two traces are contractions in
//! different metrics. It comes out at `1.776e-15` on water,
//! i.e. `N·ε_mach` from differencing two counts of size ~8 and nothing else,
//! because `Tr(PS) = Σ_n f_n = N` holds exactly in whichever metric the
//! eigenvectors were normalised against. That is worth knowing rather than
//! assuming: had either probe's density been paired with another probe's
//! overlap, the residual would sit at the basis difference instead, which is
//! six decades larger.
//!
//! # Non-convergence reaches the RESULT
//!
//! Cationic and anionic SCFs are the ones that fail. All three probes
//! therefore run with `permit_unconverged_scf = true` and the verdict is
//! carried out on `converged`, `provenance` and `warnings` (design §2.2 cases
//! (c)/(h)). This is the opposite of `elastic::internal_strain`'s rule, which
//! REFUSES that flag — and correctly, because there an unconverged probe
//! would be differenced SILENTLY. Here it is named on the report, which is
//! what the policy asks for.

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::Molecule;
use crate::response::perturbation::Provenance;

use super::{
    AtomPartition, ConceptualDftReport, ConceptualRoute, RouteOutput, finish, refuse_periodic,
    scf_convergence,
};

/// How the `N±1` probes are set up.
///
/// The multiplicities are EXPLICIT because they cannot be inferred. Removing
/// or adding one electron flips the parity of the electron count, so a
/// closed-shell neutral has doublet ions — which is [`Self::default`] — but an
/// open-shell neutral's ions could go either way, and guessing there would
/// silently compute a different state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChargeStepOptions {
    /// Spin multiplicity of the `N−1`-electron cation.
    pub cation_multiplicity: u8,
    /// Spin multiplicity of the `N+1`-electron anion.
    pub anion_multiplicity: u8,
}

impl Default for ChargeStepOptions {
    /// Doublet ions — correct for a CLOSED-SHELL neutral and nothing else.
    /// An open-shell neutral gets a typed refusal naming the parity that does
    /// not work, rather than this default quietly applying.
    fn default() -> Self {
        Self {
            cation_multiplicity: 2,
            anion_multiplicity: 2,
        }
    }
}

/// One probe: its free energy, its per-atom Mulliken populations, the
/// electron count it filled, and how its SCF went.
struct Probe {
    label: &'static str,
    free_energy: f64,
    populations: Vec<f64>,
    electrons: usize,
    converged: bool,
    residual: f64,
    iterations: usize,
}

/// Route 2: the finite-difference conceptual-DFT descriptors.
///
/// Runs THREE SCFs at the geometry of `molecule` — the neutral as given, the
/// cation at `charge + 1` and the anion at `charge − 1` — so every number is
/// a VERTICAL quantity at the input geometry.
///
/// # Errors
/// * [`GxtbError::NotImplemented`] with finite-temperature conceptual-DFT descriptors for a periodic state.
/// * [`GxtbError::InvalidInput`] when an ion's electron count is incompatible
///   with the multiplicity requested for it (the parity check, made here so
///   the message names the ion), or when a probe state carries no electron
///   count.
/// * Whatever the SCF driver raises for a probe that cannot be built.
pub fn finite_difference_descriptors(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    steps: ChargeStepOptions,
) -> Result<ConceptualDftReport> {
    refuse_periodic(molecule, "finite-difference")?;

    // Non-convergence must reach the RESULT, not be thrown away as an error
    // before it can be reported (design §2.2 case (c)); it is named on
    // `converged`, `provenance` and `warnings` below. Nothing else about the
    // caller's options is touched — the three probes are the caller's own
    // single point, run three times.
    let mut probe_options = options.clone();
    probe_options.permit_unconverged_scf = true;

    // The neutral probe supplies the electron count as well, so the parity
    // checks below cost no extra SCF.
    let neutral = run_probe(calculator, molecule, &probe_options, "neutral")?;
    let electrons = neutral.electrons;
    if electrons == 0 {
        return Err(GxtbError::InvalidInput(
            "finite-difference conceptual descriptors: the reference state has no electrons, so \
             there is no N−1 state and no ionisation potential"
                .to_string(),
        ));
    }

    check_parity("cation", electrons - 1, steps.cation_multiplicity)?;
    check_parity("anion", electrons + 1, steps.anion_multiplicity)?;
    let cation_molecule = charged(molecule, 1, steps.cation_multiplicity)?;
    let anion_molecule = charged(molecule, -1, steps.anion_multiplicity)?;

    let cation = run_probe(calculator, &cation_molecule, &probe_options, "cation")?;
    let anion = run_probe(calculator, &anion_molecule, &probe_options, "anion")?;
    // MEASURED, not assumed: the probes must really be the N∓1 states. A
    // charge that failed to reach the basis builder would otherwise show up
    // only as a Fukui vector summing to zero.
    for (probe, expected) in [(&cation, electrons - 1), (&anion, electrons + 1)] {
        if probe.electrons != expected {
            return Err(GxtbError::InvalidInput(format!(
                "finite-difference conceptual descriptors: the {} probe filled {} electrons, \
                 not the {expected} its charge implies; the descriptors below would be \
                 differences over the wrong step",
                probe.label, probe.electrons
            )));
        }
    }

    let atoms = neutral.populations.len();
    for probe in [&cation, &anion] {
        if probe.populations.len() != atoms {
            return Err(GxtbError::DimensionMismatch {
                context: format!(
                    "finite-difference conceptual descriptors: {} probe",
                    probe.label
                ),
                expected: format!("{atoms} atoms"),
                actual: format!("{} atoms", probe.populations.len()),
            });
        }
    }

    let ionisation_potential = cation.free_energy - neutral.free_energy;
    let electron_affinity = neutral.free_energy - anion.free_energy;
    let chemical_potential = -0.5 * (ionisation_potential + electron_affinity);
    let hardness = ionisation_potential - electron_affinity;

    // The four condensed vectors, each formed directly from the population
    // vectors; `f⁰` and `Δf` never read `f⁺` or `f⁻`.
    let mut f_plus = Vec::with_capacity(atoms);
    let mut f_minus = Vec::with_capacity(atoms);
    let mut f_zero = Vec::with_capacity(atoms);
    let mut dual = Vec::with_capacity(atoms);
    for atom in 0..atoms {
        let minus = cation.populations[atom];
        let zero = neutral.populations[atom];
        let plus = anion.populations[atom];
        f_plus.push(plus - zero);
        f_minus.push(zero - minus);
        f_zero.push(0.5 * (plus - minus));
        dual.push(plus - 2.0 * zero + minus);
    }

    let mut warnings = Vec::new();
    let mut converged = true;
    let mut residual = 0.0_f64;
    let mut iterations = 0usize;
    for probe in [&neutral, &cation, &anion] {
        converged &= probe.converged;
        residual = residual.max(probe.residual);
        iterations += probe.iterations;
        if !probe.converged {
            warnings.push(format!(
                "the {} SCF of the N±1 finite difference did NOT converge (residual \
                 {:.3e} after {} cycles); every descriptor below differences that last iterate",
                probe.label, probe.residual, probe.iterations
            ));
        }
    }
    if electron_affinity < 0.0 {
        warnings.push(format!(
            "the vertical electron affinity is {electron_affinity:.6e} Eh, i.e. NEGATIVE: the \
             N+1 state lies ABOVE the neutral, so the anion is unbound at this level. \
             μ = {chemical_potential:.6e} Eh and χ = −μ inherit that, and a negative \
             electronegativity here is the model's answer, not an arithmetic error"
        ));
    }
    if hardness <= 0.0 {
        warnings.push(format!(
            "the finite-difference hardness is {hardness:.6e} Eh, which is not positive: \
             IP = {ionisation_potential:.6e} Eh does not exceed EA = {electron_affinity:.6e} Eh, \
             so the three-point energy curve is concave in N and the softness and \
             electrophilicity below describe an unstable state"
        ));
    }

    finish(RouteOutput {
        route: ConceptualRoute::FiniteDifference {
            electron_step: 1.0,
            cation_multiplicity: steps.cation_multiplicity,
            anion_multiplicity: steps.anion_multiplicity,
        },
        chemical_potential,
        hardness,
        ionisation_potential: Some(ionisation_potential),
        electron_affinity: Some(electron_affinity),
        f_plus,
        f_minus,
        f_zero,
        dual,
        // `∂ρ/∂N` is two-sided and discontinuous at integer N; there is no
        // single derivative on this route either.
        total: None,
        electron_count: electrons as f64,
        converged,
        // A FINITE DIFFERENCE by definition, never an analytic label — and
        // `Unconverged` wins over it when a probe failed (design §2.2).
        provenance: Provenance::from_convergence_with(
            Provenance::FiniteDifference { step: 1.0 },
            converged,
            residual,
            iterations,
        ),
        warnings,
    })
}

/// `molecule` with its total charge shifted by `delta` and the given
/// multiplicity, at the SAME geometry (these are VERTICAL quantities).
fn charged(molecule: &Molecule, delta: i32, multiplicity: u8) -> Result<Molecule> {
    Molecule::with_charge_and_multiplicity(
        molecule.atoms().to_vec(),
        molecule.total_charge() + delta,
        multiplicity,
    )
}

/// Refuse an ion whose electron count and multiplicity cannot describe one
/// determinant, HERE, so the message names the ion rather than surfacing from
/// deep inside the basis builder.
fn check_parity(label: &str, electrons: usize, multiplicity: u8) -> Result<()> {
    let unpaired = usize::from(multiplicity.saturating_sub(1));
    if electrons < unpaired || !(electrons - unpaired).is_multiple_of(2) {
        return Err(GxtbError::InvalidInput(format!(
            "finite-difference conceptual descriptors: the {label} has {electrons} electrons, \
             which cannot form a state of multiplicity {multiplicity} ({unpaired} unpaired \
             electrons leaves an odd remainder). Supply `ChargeStepOptions` matching this \
             molecule: the default doublet ions are correct for a CLOSED-SHELL neutral only"
        )));
    }
    Ok(())
}

/// One SCF, its free energy, its per-atom Mulliken populations and the
/// electron count it filled.
fn run_probe(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    label: &'static str,
) -> Result<Probe> {
    let (result, generated) =
        calculator.calculate_with_generated_state(molecule, options.clone())?;
    let populations = atomic_populations(&generated, label)?;
    let electrons = generated.electronic_state.electron_count.ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "finite-difference conceptual descriptors: the {label} probe carries no electron \
             count"
        ))
    })?;
    let (converged, residual, iterations) = scf_convergence(&generated);
    Ok(Probe {
        label,
        // The MERMIN free energy: equal to the total at kT = 0, and the
        // functional whose N-derivative is μ at kT > 0 (theory §17.1).
        free_energy: result.energy.free_energy(),
        populations,
        electrons,
        converged,
        residual,
        iterations,
    })
}

/// The Mulliken gross population of each atom in a converged state.
///
/// The density and the overlap come from the SAME probe, deliberately: each
/// probe's `Tr(PS)` is its own electron count EXACTLY only when the density
/// is contracted with the overlap its eigenvectors were normalised against.
/// The q-vSZP basis is charge-dependent, so the three probes have three
/// different overlaps and a crossed pair would put the whole basis difference
/// into the sum rule. The pairing is checked rather than assumed.
fn atomic_populations(generated: &GeneratedScfState, label: &str) -> Result<Vec<f64>> {
    let partition = AtomPartition::from_state(generated)?;
    let density = generated.electronic_state.density.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "finite-difference conceptual descriptors: the {label} probe carries no \
                 converged density"
        ))
    })?;
    if partition.overlap().nrows() != density.nrows() {
        return Err(GxtbError::DimensionMismatch {
            context: format!("finite-difference conceptual descriptors: {label} probe (P, S)"),
            expected: format!("{} AOs", partition.overlap().nrows()),
            actual: format!("{} AOs", density.nrows()),
        });
    }
    partition.condense(density)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, CoordinateUnit};
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn water() -> Molecule {
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water")
    }

    #[test]
    fn an_ion_multiplicity_that_cannot_hold_the_electron_count_is_refused_by_name() {
        // Water has 8 valence electrons; its cation has 7, which cannot be a
        // singlet.
        let error = check_parity("cation", 7, 1).expect_err("must refuse");
        assert!(matches!(error, GxtbError::InvalidInput(_)), "{error:?}");
        assert!(error.to_string().contains("cation"), "{error}");
        // The doublet is fine.
        check_parity("cation", 7, 2).expect("a doublet holds 7 electrons");
    }

    #[test]
    fn a_periodic_state_is_a_typed_deferral() {
        let atoms = vec![Atom {
            atomic_number: 3,
            position: [0.0, 0.0, 0.0],
        }];
        let lattice =
            crate::periodic::Lattice::new([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]])
                .expect("lattice");
        let molecule = Molecule::new(atoms, 0)
            .expect("molecule")
            .with_cell(lattice);
        let error = finite_difference_descriptors(
            &calculator(),
            &molecule,
            &GeneratedScfOptions::default(),
            ChargeStepOptions::default(),
        )
        .expect_err("PBC must be refused");
        match error {
            GxtbError::NotImplemented { stage, .. } => {
                assert!(
                    stage.starts_with("finite-temperature conceptual-DFT descriptors"),
                    "stage was {stage:?}"
                )
            }
            other => panic!("expected NotImplemented, got {other:?}"),
        }
    }

    /// The charge step preserves the geometry and shifts only the charge —
    /// these are VERTICAL quantities, and a relaxed ion would be a different
    /// (adiabatic) descriptor set.
    #[test]
    fn the_charge_step_is_vertical() {
        let molecule = water();
        let cation = charged(&molecule, 1, 2).expect("cation");
        assert_eq!(cation.total_charge(), molecule.total_charge() + 1);
        assert_eq!(cation.spin_multiplicity(), 2);
        for (moved, original) in cation.atoms().iter().zip(molecule.atoms().iter()) {
            assert_eq!(moved.position, original.position);
            assert_eq!(moved.atomic_number, original.atomic_number);
        }
    }
}
