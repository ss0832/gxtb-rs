// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! A reference that the SCF left on a saddle of its own energy.
//!
//! The mixers converge to a stationary point of the energy in the orbital
//! rotations, and nothing in the loop tells a minimum from a saddle. On a
//! small Γ cell the default mixer was measured to stop on saddles with no
//! warning: rock-salt MgO at a = 4.21 Å (lowest eigenvalue of the electronic
//! Hessian −0.353 Eh, a minimum 0.085 Eh lower) and LiH at a = 4.08 Å
//! (−0.0151 Eh). Every derivative of such a state is a derivative at a
//! saddle, and a small strain or displacement can send the SCF to another
//! stationary point, so the energy is not even continuous along it (LiH
//! sheared by 4e-4 dropped by 1.6e-3 Eh).
//!
//! [`settle_saddle_reference`] runs after the SCF at the entry
//! ([`crate::GxtbCalculator::generate_scf_state`]): it turns the occupied
//! orbitals by [`PROBE_ANGLE`] along a fixed pseudo-random direction of the
//! rotations in the reference's own class (restricted or unrestricted) and
//! re-converges with a direct minimiser. A minimum returns to itself; a
//! saddle has a direction of negative curvature that the turn overlaps, and
//! the minimiser goes down from it. A lower state is kept and probed again,
//! until a probe finds nothing lower. One SCF per probe: a Davidson solve for
//! the lowest eigenvalue cost 100 times the SCF on a 16-atom cell. The class
//! of the state never changes.
//!
//! Molecules: the default SCF of a molecule stops where the reference g-xTB
//! program (v2.0.1) stops, and the default keeps that state, so energies
//! and derivatives match the reference program. Against the 487 official
//! records of `validation/oracle/official-v2.0.1` (160 molecules at their
//! input and optimized geometries, 167 distorted ones), the electronic
//! Hessian of the state was negative in 18: d- and f-block molecules (FeCl2, CuCl2, ten lanthanide trichlorides, PuF6, BkCl3,
//! FmCl3, MdCl3, W(CH3)6) and the benzene cation; ferrocene (-0.241 Eh),
//! cobaltocene (-0.113) and UCl4 (-6.7e-3) from the earlier survey are
//! d- and f-block too. None of the 44 records with main-group metals only
//! (Li, Na, K, Mg, Al, Ga and the like) was a saddle. So by default
//! ([`SaddleCheck::TransitionMetals`]) a molecule with a d- or f-block
//! element (Z = 21-30, 39-48, 57-80, 89-103) is probed, by the lowest
//! eigenvalue of its electronic Hessian in its own class (a Davidson solve;
//! the turned-start probe of the cells missed FeCl2 at -1.5e-3 Eh and CeCl3
//! at -2.3e-3 Eh, whose negative mode the pseudo-random turn barely
//! overlaps), below [`SADDLE_CURVATURE`], and a saddle is said
//! with a "RESULT LIKELY WRONG" line on the energy and on every derivative,
//! the state itself unchanged. [`SaddleCheck::All`] probes every molecule,
//! [`SaddleCheck::Off`] none (no line then either);
//! `descend_saddle = true` (`--descend-saddle`, `descend_saddle=True`)
//! follows a saddle down along its lowest mode to a minimum, which is then
//! no longer the reference program's state. Not checked: organic radicals other than those in the
//! records (the benzene cation is handled by [`super::degenerate_shell`]
//! when its geometry is symmetric), and molecules with main-group metals
//! beyond the 44 records.
//!
//! Periodic Γ cells are always probed and descended: the reference program
//! has no periodic boundary conditions to agree with, and a saddle of a
//! small cell is not even continuous under strain.
//!
//! Scope: molecules (linear ones included) and periodic Γ cells (not linear
//! or nearly linear ones) at integer occupation in no field.
//! An open-shell k-point mesh has its own check
//! (`super::mesh_reference`); a closed-shell mesh and a smeared reference
//! are left to the SCF. A state that
//! [`super::degenerate_shell`] or [`super::pi_orientation`] settled has had
//! its lowest mode followed already and is not probed again.
//! `settle_degenerate_shell = false` (`--keep-degenerate-state`,
//! `keep_degenerate_state=True`) keeps the state as the SCF leaves it, and
//! then says, for a cell, that it was not checked.

use crate::calculator::GxtbCalculator;
use crate::error::Result;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::Molecule;


/// Lowest electronic-Hessian eigenvalue (Eh) below which a state counts as
/// a saddle: the molecular check, and the tests that measure a cell's.
pub const SADDLE_CURVATURE: f64 = -1.0e-5;
/// Angle (radians) of the turned start of each probe. Small, so that a
/// minimum is re-converged in a few cycles: on a 54-atom NaCl cell the probe
/// costs 1.5 SCFs at 0.01 and 6.9 at 0.1, and the saddles of MgO and LiH are
/// left at either angle.
pub const PROBE_ANGLE: f64 = 0.01;
/// Energy drop (Eh) a probe must reach to count as a descent. Well above
/// what a direct minimiser gains along a soft but stable valley (the shell
/// turn of a nearly linear radical costs 4e-8 Eh of curvature), and far below
/// the drops from the saddles seen (3.5e-4 Eh for LiH, 0.085 for MgO).
pub(super) const DESCENT_DROP: f64 = 1.0e-6;
/// Residual and density tolerance of the probe SCF. The turned start of a
/// saddle has a residual of about |λ| times [`PROBE_ANGLE`] (2.4e-3 for
/// ferrocene, 6.7e-5 for UCl4), well above it.
pub(super) const PROBE_RESIDUAL: f64 = 1.0e-5;
/// Descents taken at most.
pub(super) const MAX_DESCENTS: usize = 6;

/// The prefix of the lines this module emits.
pub const WARNING_PREFIX: &str = "WARNING [reference]";

/// Which molecules [`settle_saddle_reference`] probes. Periodic Γ cells are
/// probed whatever this says.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SaddleCheck {
    /// Molecules with a d- or f-block element (module docs).
    #[default]
    TransitionMetals,
    /// Every molecule.
    All,
    /// No molecule.
    Off,
}

impl SaddleCheck {
    /// Parse the command-line value (`transition-metals`, `all`, `off`).
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "transition-metals" | "metals" | "d-f-block" => Some(Self::TransitionMetals),
            "all" => Some(Self::All),
            "off" | "none" => Some(Self::Off),
            _ => None,
        }
    }

    /// The command-line spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TransitionMetals => "transition-metals",
            Self::All => "all",
            Self::Off => "off",
        }
    }
}

/// Whether `z` is a d- or f-block element (Z = 21-30, 39-48, 57-80, 89-103).
pub fn is_d_or_f_block(z: u8) -> bool {
    matches!(z, 21..=30 | 39..=48 | 57..=80 | 89..=103)
}

/// What [`settle_saddle_reference`] did.
#[derive(Clone, Debug)]
pub struct SaddleSettling {
    /// Electronic energy of the SCF's state (Eh), with `−TS` on an open-shell
    /// k-point mesh at a finite electronic temperature.
    pub initial_energy: f64,
    /// The same energy of the state returned (Eh).
    pub energy: f64,
    /// Descents taken.
    pub descents: usize,
    /// Whether the state returned is a minimum.
    pub settled: bool,
    /// A molecule's saddle kept as the SCF left it (`descend_saddle` off):
    /// the lowest eigenvalue (Eh, negative) of its electronic Hessian. The
    /// state returned is the SCF's own, `energy == initial_energy`.
    pub kept_saddle: Option<f64>,
    /// The warnings emitted, if any.
    pub warnings: Vec<String>,
}

/// Whether [`settle_saddle_reference`] looks at this state at all.
pub fn applies(molecule: &Molecule, options: &GeneratedScfOptions, generated: &GeneratedScfState) -> bool {
    in_scope(molecule, options, generated) && probes_this_system(molecule, options)
}

/// Whether the system is probed under [`GeneratedScfOptions::saddle_check`]:
/// every periodic cell, and the molecules the setting names.
pub fn probes_this_system(molecule: &Molecule, options: &GeneratedScfOptions) -> bool {
    molecule.cell().is_some()
        || match options.saddle_check {
            SaddleCheck::TransitionMetals => molecule.atoms().iter().any(|atom| is_d_or_f_block(atom.atomic_number)),
            SaddleCheck::All => true,
            SaddleCheck::Off => false,
        }
}

fn in_scope(molecule: &Molecule, options: &GeneratedScfOptions, generated: &GeneratedScfState) -> bool {
    // A linear or nearly linear cell has a soft turn of its π shell about
    // the axis, which `soft_reference` handles and a turned-start probe
    // cannot tell from a descent. A molecule is checked by the eigenvalue,
    // where that turn is a zero mode, not a negative one (linear FeCl2 is a
    // saddle at -1.5e-3 Eh).
    (molecule.cell().is_none() || !super::soft_reference::applies(molecule, options))
        && options.kpoint_grid.is_none()
        && options.scf.resolved_electronic_kt() <= 0.0
        && options.electric_field.is_none()
        && options.magnetic_field.is_none()
        && generated.scf.converged
}

/// The warning for a state that was kept as the SCF left it.
pub fn unchecked_warning() -> String {
    format!(
        "{WARNING_PREFIX} RESULT MAY BE WRONG: this reference was kept as the SCF \
         left it (--keep-degenerate-state / keep_degenerate_state=True), so it was not checked \
         for being a saddle of the energy in the orbital rotations. Small cells have been seen \
         to stop on saddles (rock-salt MgO, LiH); every energy and derivative of such a state \
         is that of a saddle."
    )
}

thread_local! {
    /// Depth of this module's own SCFs on this thread: they keep their state
    /// on purpose and must not say that it was not checked.
    static INNER: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Whether the uncaptured warning was printed on this thread already (a
    /// command-line run prints it once, not once per SCF).
    static PRINTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Emit [`unchecked_warning`] for a state kept as the SCF left it, once per
/// capture (once per thread outside one), and not for the SCFs that this
/// module and the settling steps run with the check off on purpose.
pub fn warn_unchecked(molecule: &Molecule, options: &GeneratedScfOptions, generated: &GeneratedScfState) {
    use crate::diagnostics::warning_sink;
    // A molecule kept as the SCF left it is the reference program's state,
    // which is what the default returns too; only a cell, which the default
    // would have descended, is said to be unchecked.
    let checked = applies(molecule, options, generated)
        || super::mesh_reference::applies(options, generated);
    if INNER.with(std::cell::Cell::get) > 0 || molecule.cell().is_none() || !checked {
        return;
    }
    let line = unchecked_warning();
    if warning_sink::is_capturing() {
        if !warning_sink::captured_with_prefix(&line[..80]) {
            warning_sink::emit(&line);
        }
    } else if !PRINTED.with(|printed| printed.replace(true)) {
        warning_sink::emit(&line);
    }
}

/// Whether this thread is inside a settling step (this module's, or that of
/// [`super::degenerate_shell`], [`super::pi_orientation`] or
/// [`super::soft_reference`]).
pub fn inside_settling() -> bool {
    INNER.with(std::cell::Cell::get) > 0
}

/// Marks the SCFs of a settling step (this module's, and those of
/// [`super::degenerate_shell`], [`super::pi_orientation`] and
/// [`super::soft_reference`]), which keep their state on purpose.
pub(crate) struct InnerGuard;

impl InnerGuard {
    pub(crate) fn enter() -> Self {
        INNER.with(|depth| depth.set(depth.get() + 1));
        InnerGuard
    }
}

impl Drop for InnerGuard {
    fn drop(&mut self) {
        INNER.with(|depth| depth.set(depth.get() - 1));
    }
}

pub(super) fn inner(options: &GeneratedScfOptions) -> GeneratedScfOptions {
    let mut inner = options.clone();
    inner.settle_degenerate_shell = false;
    inner.include_derivative_buffers = false;
    if inner.scf.mixer.is_none() {
        inner.scf.mixer = Some(crate::accel::MixerKind::Gdm);
    }
    inner.scf.max_cycles = inner.scf.max_cycles.max(1000);
    inner
}

pub(super) fn seeded(mut options: GeneratedScfOptions, seed: &GeneratedScfState) -> GeneratedScfOptions {
    let es = &seed.electronic_state;
    options.initial_spin_density = es.alpha_density.clone().zip(es.beta_density.clone());
    options.initial_density = if options.initial_spin_density.is_some() { None } else { es.density.clone() };
    options
}

/// Check the state the SCF left and descend from a saddle (module docs).
/// The report is `None` when the check does not apply or the state is a
/// minimum.
///
/// # Errors
/// Only the final SCF's own errors, when the descended state must be
/// re-converged with the caller's options; every other failure is a warning
/// on a state kept as it was.
pub fn settle_saddle_reference(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: GeneratedScfState,
) -> Result<(GeneratedScfState, Option<SaddleSettling>)> {
    if super::mesh_reference::applies(options, &generated) {
        return super::mesh_reference::settle(calculator, molecule, options, generated);
    }
    if !applies(molecule, options, &generated) {
        return Ok((generated, None));
    }
    let _guard = InnerGuard::enter();
    if molecule.cell().is_none() {
        return settle_molecule(calculator, molecule, options, generated);
    }
    let initial_energy = generated.scf.energy_electronic;
    // The probe only has to tell a drop of DESCENT_DROP from none, so it runs
    // looser than the caller's SCF; a state it finds lower is re-converged
    // with the caller's own options below.
    let mut inner_options = inner(options);
    inner_options.scf.residual_tolerance = inner_options.scf.residual_tolerance.max(PROBE_RESIDUAL);
    inner_options.scf.density_tolerance = inner_options.scf.density_tolerance.max(PROBE_RESIDUAL);
    inner_options.scf.energy_tolerance = inner_options.scf.energy_tolerance.max(1.0e-8);
    let mut state = generated;
    let mut descents = 0;
    let mut settled = false;
    let mut probed = false;
    for round in 0..MAX_DESCENTS {
        let probe = super::stability::scrambled_restart(
            calculator,
            molecule,
            &inner_options,
            &state,
            PROBE_ANGLE,
            0x9E37_79B9_7F4A_7C15 ^ round as u64,
        )
        .ok()
        .filter(|candidate| candidate.scf.converged);
        let Some(candidate) = probe else { break };
        probed = true;
        if candidate.scf.energy_electronic < state.scf.energy_electronic - DESCENT_DROP {
            state = candidate;
            descents += 1;
        } else {
            settled = true;
            break;
        }
    }
    if !probed {
        let line = format!(
            "{WARNING_PREFIX} RESULT MAY BE WRONG: this reference could not be \
             checked for being a saddle of the energy in the orbital rotations (the SCF from a \
             turned start did not converge), so every quantity computed on it may be that of a \
             saddle."
        );
        crate::diagnostics::warning_sink::emit(&line);
        let report = SaddleSettling {
            initial_energy,
            energy: initial_energy,
            descents: 0,
            settled: false,
            kept_saddle: None,
            warnings: vec![line],
        };
        return Ok((state, Some(report)));
    }
    if descents == 0 {
        return Ok((state, None));
    }
    // The caller's own options (derivative buffers, mixer, tolerances) on the
    // state reached, kept only if the SCF did not climb back.
    let mut last = options.clone();
    last.settle_degenerate_shell = false;
    let reached = state.scf.energy_electronic;
    match calculator.generate_scf_state(molecule, seeded(last.clone(), &state)) {
        Ok(final_state) if final_state.scf.converged && final_state.scf.energy_electronic <= reached + DESCENT_DROP => {
            state = final_state;
        }
        _ => {
            let mut downhill = last;
            downhill.scf.mixer = Some(options.scf.mixer.unwrap_or(crate::accel::MixerKind::Gdm));
            state = calculator.generate_scf_state(molecule, seeded(downhill, &state))?;
        }
    }
    let mut warnings = Vec::new();
    if !settled {
        let line = format!(
            "{WARNING_PREFIX} RESULT LIKELY WRONG: the SCF of this reference \
             stopped on a saddle of the energy in the orbital rotations, and {descents} descents \
             did not reach a minimum (the energy fell from {initial_energy:.10} to {:.10} Eh and \
             was still falling). Every energy and derivative of this state is that of a saddle.",
            state.scf.energy_electronic
        );
        crate::diagnostics::warning_sink::emit(&line);
        warnings.push(line);
    }
    let report = SaddleSettling {
        initial_energy,
        energy: state.scf.energy_electronic,
        descents,
        settled,
        kept_saddle: None,
        warnings,
    };
    Ok((state, Some(report)))
}

/// The line for a molecule's saddle kept as the SCF left it.
pub fn kept_saddle_warning(curvature: f64) -> String {
    format!(
        "{WARNING_PREFIX} RESULT LIKELY WRONG: the SCF of this molecule stopped on a saddle \
         of the energy in the orbital rotations (lowest eigenvalue of the electronic Hessian \
         {curvature:.2e} Eh), so a lower state exists. The state is kept, as the reference \
         g-xTB program leaves it, so the energy matches that program, but every energy and \
         derivative of it is that of a saddle. --descend-saddle (descend_saddle=True) follows \
         it down to a minimum."
    )
}

/// Lowest eigenvalue and vector of the electronic Hessian in the
/// reference's own class; `None` when it could not be computed.
fn molecular_mode(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Option<super::stability::StabilityReport> {
    use super::stability::{StabilityChannel, StabilityOptions, stability_from_state};
    let mut analysis = StabilityOptions::default();
    analysis.channels = vec![if state.electronic_state.alpha_density.is_some() {
        StabilityChannel::UnrestrictedInternal
    } else {
        StabilityChannel::InternalReal
    }];
    analysis.n_roots = 1;
    analysis.tolerance = MOLECULE_TOLERANCE;
    let mut probe = state.clone();
    let result = stability_from_state(&mut probe, options, &analysis).ok()?;
    result.reports.into_iter().next()
}

/// Davidson residual of the molecular check. A Ritz value is an upper
/// bound, so a negative one names a saddle whether or not it converged.
const MOLECULE_TOLERANCE: f64 = 1.0e-6;

/// The molecular branch of [`settle_saddle_reference`]: the lowest
/// eigenvalue of the electronic Hessian, and, with `descend_saddle`, a
/// descent along its vector.
fn settle_molecule(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: GeneratedScfState,
) -> Result<(GeneratedScfState, Option<SaddleSettling>)> {
    let initial_energy = generated.scf.energy_electronic;
    let inner_options = inner(options);
    let Some(mut mode) = molecular_mode(&generated, &inner_options) else {
        return Ok(unchecked(generated, initial_energy));
    };
    if mode.lowest >= SADDLE_CURVATURE {
        if !mode.converged {
            return Ok(unchecked(generated, initial_energy));
        }
        return Ok((generated, None));
    }
    if !options.descend_saddle {
        let line = kept_saddle_warning(mode.lowest);
        crate::diagnostics::warning_sink::emit(&line);
        let report = SaddleSettling {
            initial_energy,
            energy: initial_energy,
            descents: 0,
            settled: false,
            kept_saddle: Some(mode.lowest),
            warnings: vec![line],
        };
        return Ok((generated, Some(report)));
    }
    let mut state = generated;
    let mut descents = 0;
    while mode.lowest < SADDLE_CURVATURE && descents < MAX_DESCENTS {
        let mut next = None;
        for theta in [0.3, -0.3, 0.7, -0.7] {
            let Ok(candidate) = super::stability::descend_once(calculator, molecule, &inner_options, &state, &mode, theta)
            else {
                continue;
            };
            if candidate.scf.converged && candidate.scf.energy_electronic < state.scf.energy_electronic - DESCENT_DROP {
                next = Some(candidate);
                break;
            }
        }
        let Some(candidate) = next else { break };
        state = candidate;
        descents += 1;
        match molecular_mode(&state, &inner_options) {
            Some(found) => mode = found,
            None => break,
        }
    }
    let settled = mode.lowest >= SADDLE_CURVATURE && descents > 0;
    if descents > 0 {
        state = reconverged(calculator, molecule, options, state)?;
    }
    let mut warnings = Vec::new();
    if !settled {
        let line = format!(
            "{WARNING_PREFIX} RESULT LIKELY WRONG: the SCF of this molecule stopped on a saddle \
             of the energy in the orbital rotations, and {descents} descents along the lowest \
             mode did not reach a minimum (lowest eigenvalue {:.2e} Eh; energy from \
             {initial_energy:.10} to {:.10} Eh). Every energy and derivative of this state is \
             that of a saddle.",
            mode.lowest, state.scf.energy_electronic
        );
        crate::diagnostics::warning_sink::emit(&line);
        warnings.push(line);
    }
    let report = SaddleSettling {
        initial_energy,
        energy: state.scf.energy_electronic,
        descents,
        settled,
        kept_saddle: None,
        warnings,
    };
    Ok((state, Some(report)))
}

fn unchecked(state: GeneratedScfState, initial_energy: f64) -> (GeneratedScfState, Option<SaddleSettling>) {
    let line = format!(
        "{WARNING_PREFIX} RESULT MAY BE WRONG: this reference could not be checked for being a \
         saddle of the energy in the orbital rotations (the lowest eigenvalue of its electronic \
         Hessian could not be computed), so every quantity computed on it may be that of a \
         saddle."
    );
    crate::diagnostics::warning_sink::emit(&line);
    let report = SaddleSettling {
        initial_energy,
        energy: initial_energy,
        descents: 0,
        settled: false,
        kept_saddle: None,
        warnings: vec![line],
    };
    (state, Some(report))
}

/// A descended state re-converged with the caller's own options (buffers,
/// mixer, tolerances), kept only if the SCF did not climb back.
fn reconverged(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: GeneratedScfState,
) -> Result<GeneratedScfState> {
    let mut last = options.clone();
    last.settle_degenerate_shell = false;
    let reached = state.scf.energy_electronic;
    match calculator.generate_scf_state(molecule, seeded(last.clone(), &state)) {
        Ok(final_state) if final_state.scf.converged && final_state.scf.energy_electronic <= reached + DESCENT_DROP => {
            Ok(final_state)
        }
        _ => {
            let mut downhill = last;
            downhill.scf.mixer = Some(options.scf.mixer.unwrap_or(crate::accel::MixerKind::Gdm));
            calculator.generate_scf_state(molecule, seeded(downhill, &state))
        }
    }
}

/// The prefix of [`derivative_warning`]'s line.
pub const DERIVATIVE_PREFIX: &str = "WARNING [reference saddle]";

/// The line for a derivative (`what`) of a molecule whose saddle was kept,
/// `None` for every other state.
pub fn derivative_warning(generated: &GeneratedScfState, what: &str) -> Option<String> {
    let report = generated.saddle_reference.as_ref()?;
    let curvature = report.kept_saddle?;
    Some(format!(
        "{DERIVATIVE_PREFIX} RESULT LIKELY WRONG: {what}: the reference state is a saddle of \
         the energy in the orbital rotations (lowest eigenvalue of the electronic Hessian \
         {curvature:.2e} Eh), so these are derivatives at a saddle; displacements or fields can \
         send the SCF to a lower state. --descend-saddle (descend_saddle=True) uses a minimum."
    ))
}
