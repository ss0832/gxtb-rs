// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `--orbitals-save`: the converged MO data as a self-describing JSON file.
//!
//! The file carries energies, occupations, HOMO/LUMO indices and the FULL MO
//! coefficient matrices for every spin channel present, plus per-AO labels so
//! the coefficients are interpretable without reading this source tree. The
//! AO basis is the internal one: metric-normalized real pure-spherical
//! q-vSZP functions, AO order = shell order with `m = -l..+l` ascending
//! within a shell (see `formula::diatomic::real_spherical_polynomials` for
//! the exact real-harmonic polynomials).
//!
//! The JSON is hand-written rather than serde-derived: the payload is plain
//! numeric arrays, `{:?}` on a finite f64 is the shortest round-trip
//! representation and valid JSON, and a serializer dependency would buy
//! nothing but a feature flag.
//!
//! # Which occupations
//!
//! [`crate::calculator::ElectronicState::orbital_analysis`] fills aufbau,
//! because it sees no run options and therefore no electronic temperature.
//! That is the production filling at the default `kt = 0`, and it is NOT the
//! filling of a run with `--etemp`/`etemp=`, whose density comes from a Fermi
//! distribution. The two lists carry the same electron COUNT, so nothing but
//! the density tells them apart. [`orbital_report`] takes `kt` explicitly,
//! rebuilds the occupations with the SCF's own
//! [`crate::scf::fermi_occupations_with_level`], and then refuses if the
//! density they imply is not the density the state converged.

use std::io::Write;
use std::path::Path;

use crate::calculator::{ElectronicState, OrbitalAnalysis, OrbitalSet};
use crate::error::{GxtbError, Result};
use crate::formula::h0::EhtShell;
use crate::matrix::Matrix;
use crate::molecule::Molecule;

/// One spin channel's frontier summary, in ATOMIC UNITS.
///
/// `homo`/`lumo` are the AUFBAU boundary indices — `nocc − 1` and `nocc` — at
/// every electronic temperature, which is the convention a HOMO-LUMO gap is
/// defined by. At a finite `kt` the occupation AT those indices is fractional
/// (that is what smearing means), so `homo` is not "the last index with
/// occupation 2"; read `electrons` for what the filling actually distributes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrontierOrbitals {
    /// Index of the highest occupied MO (aufbau boundary), and its energy (Eh).
    pub homo: Option<(usize, f64)>,
    /// Index of the lowest unoccupied MO (aufbau boundary), and its energy (Eh).
    pub lumo: Option<(usize, f64)>,
    /// `lumo − homo` (Eh); `None` when either side is missing.
    pub gap: Option<f64>,
    /// The Fermi level of the filling that produced the occupations (Eh).
    /// `NaN` when there is no level to report (no electrons or no orbitals);
    /// at `kt = 0` this is the aufbau HOMO/LUMO midpoint.
    pub fermi_level: f64,
    /// `Σ occupations` for this channel.
    pub electrons: f64,
}

impl FrontierOrbitals {
    fn from_set(set: &OrbitalSet, fermi_level: f64) -> Self {
        let homo = set.homo.map(|index| (index, set.energies[index]));
        let lumo = set.lumo.map(|index| (index, set.energies[index]));
        Self {
            homo,
            lumo,
            gap: match (homo, lumo) {
                (Some((_, occupied)), Some((_, virtual_))) => Some(virtual_ - occupied),
                _ => None,
            },
            fermi_level,
            electrons: set.occupations.iter().sum(),
        }
    }
}

/// The converged orbital set of a state, at the electronic temperature the SCF
/// actually ran at.
///
/// [`crate::calculator::ElectronicState::orbital_analysis`] fills AUFBAU
/// (2/0 restricted, 1/0 per spin) because it has no access to the run's `kt`.
/// That is the filling the production SCF uses at the default `kt = 0`, but a
/// run with `--etemp`/`etemp=` builds its density from a Fermi distribution
/// instead — and an occupation list that merely has the right SUM describes a
/// different density than the one that was converged. This report takes `kt`
/// explicitly and rebuilds the occupations with the SAME
/// [`crate::scf::fermi_occupations`] the density step used, so the numbers it
/// carries and the numbers the SCF converged are the same numbers.
#[derive(Clone, Debug)]
pub struct OrbitalReport {
    /// Energies, occupations and coefficients per spin channel.
    pub analysis: OrbitalAnalysis,
    /// Frontier summary of the restricted channel, when there is one.
    pub restricted: Option<FrontierOrbitals>,
    /// Frontier summary of the alpha channel, when there is one.
    pub alpha: Option<FrontierOrbitals>,
    /// Frontier summary of the beta channel, when there is one.
    pub beta: Option<FrontierOrbitals>,
    /// The electronic temperature (HARTREE) the occupations were built at.
    pub electronic_kt: f64,
    /// `max |P(occupations, coefficients) − P_scf|`, when the state carries a
    /// density to check against. This is what proves the occupation list and
    /// the coefficient columns describe the SAME wavefunction; a count check
    /// cannot, because an aufbau list and a smeared one carry equal counts.
    pub density_max_deviation: Option<f64>,
    /// The bound `density_max_deviation` was judged against: the fixed
    /// [`ORBITAL_DENSITY_TOLERANCE`] floor, or that floor scaled to the run's
    /// own SCF density tolerance by [`orbital_report_for_run`].
    pub density_tolerance: f64,
    /// `false` when the rebuilt density does NOT reproduce the state's own
    /// density within `density_tolerance` (see [`Self::density_verified`]);
    /// `true` when it does, or when there was no density to compare against
    /// (`density_max_deviation` is `None` and `warnings` says so). A report
    /// with `converged == false` is still returned -- its frontier summary
    /// is what an energy run prints -- but the exporters refuse to write it.
    pub converged: bool,
    /// Non-fatal observations, from the RETURNED measurements above.
    pub warnings: Vec<String>,
}

impl OrbitalReport {
    /// `true` when the occupations and coefficients were checked against the
    /// state's converged density and agree within [`Self::density_tolerance`]
    /// (or when no density was available to check -- see `warnings`). The
    /// exporters ([`write_orbital_report_json`], the Molden writer) refuse a
    /// report for which this is `false`; an energy run merely warns.
    pub fn density_verified(&self) -> bool {
        self.density_max_deviation
            .is_none_or(|deviation| deviation < self.density_tolerance)
    }

    /// The HOMO-LUMO gap (Eh): the restricted gap, or across both spins
    /// `min(lumo_alpha, lumo_beta) − max(homo_alpha, homo_beta)`.
    pub fn homo_lumo_gap(&self) -> Option<f64> {
        self.analysis.homo_lumo_gap()
    }
}

/// Floor of the tolerance on the report's density against the SCF's own.
///
/// The exported orbitals come from re-diagonalizing the stored converged Fock,
/// which differs from the SCF's MIXED density by the SCF's own convergence
/// residual: 2.2e-9 (max element) for water under the default RMS density
/// tolerance of 2e-5, but 1.4e-6 at `--scf-density-tol 1e-3` and 7e-4 at
/// 1e-2 -- the residual tracks whatever it was asked the SCF to converge
/// to. A fixed 1e-6 therefore cannot be the whole rule (a compliance review
/// H1: it aborted every loosely converged ENERGY run). The rule is
/// `max(ORBITAL_DENSITY_TOLERANCE, scf_density_tolerance)`
/// ([`orbital_report_for_run`]): the measured max-element residual stays a
/// factor >= 10 below the RMS tolerance on every fixture above, while a
/// filling mismatch (an aufbau column on a Fermi-smeared state) is orders of
/// magnitude larger than the default tolerance (8e-4 in the occupations at
/// kt = 0.05 Eh, see the smeared-state test in this module).
pub const ORBITAL_DENSITY_TOLERANCE: f64 = 1.0e-6;

/// Full orbital output for a converged state at a given electronic temperature
/// — energies, occupations, coefficients, HOMO/LUMO/gap and the Fermi level.
///
/// `electronic_kt` is in HARTREE and must be the run's own value
/// (`GeneratedScfOptions::resolved_electronic_kt()`), not a guess: the
/// occupations are rebuilt with it, and the result is then checked against the
/// state's density so a wrong temperature shows up as a refusal instead of a
/// plausible-looking table.
///
/// The returned [`OrbitalReport::analysis`] is also the analysis a Molden
/// export needs at a finite temperature: the bare
/// [`ElectronicState::orbital_analysis`] carries an AUFBAU `Occup` column,
/// which is not the filling a smeared SCF converged, and
/// [`crate::output::molden::write_molden_wavefunction_from_state`] refuses it
/// on exactly that ground. Pass `&report.analysis` instead.
///
/// A density mismatch is NOT an error here: the report comes back with
/// `converged == false`, the measured deviation, and a warning that names
/// both candidate causes (the SCF residual first, the temperature second).
/// Refusing belongs to the exporters, which is where a wrong column would do
/// harm; an energy run only prints the frontier summary (a compliance review
/// H1: the refusal here aborted every loosely converged energy run).
///
/// This entry judges the density against the fixed
/// [`ORBITAL_DENSITY_TOLERANCE`]; a CLI/Python run whose SCF was converged
/// loosely must use [`orbital_report_for_run`] instead, so the SCF's own
/// residual is not mistaken for a filling mismatch.
///
/// # Errors
/// [`GxtbError::InvalidInput`] when the state carries no orbital data or no
/// electron count.
pub fn orbital_report(state: &ElectronicState, electronic_kt: f64) -> Result<OrbitalReport> {
    orbital_report_with_tolerance(state, electronic_kt, ORBITAL_DENSITY_TOLERANCE)
}

/// [`orbital_report`] for a run whose SCF converged its density to
/// `scf_density_tolerance` (RMS): the density check uses
/// `max(ORBITAL_DENSITY_TOLERANCE, scf_density_tolerance)`, so a loosely
/// converged SCF is reported (and exportable) rather than refused for its own
/// residual, while a filling mismatch at the default tolerance is still
/// caught (see [`ORBITAL_DENSITY_TOLERANCE`]). A non-finite or non-positive
/// tolerance falls back to the floor.
pub fn orbital_report_for_run(
    state: &ElectronicState,
    electronic_kt: f64,
    scf_density_tolerance: f64,
) -> Result<OrbitalReport> {
    let tolerance = if scf_density_tolerance.is_finite() && scf_density_tolerance > 0.0 {
        ORBITAL_DENSITY_TOLERANCE.max(scf_density_tolerance)
    } else {
        ORBITAL_DENSITY_TOLERANCE
    };
    orbital_report_with_tolerance(state, electronic_kt, tolerance)
}

fn orbital_report_with_tolerance(
    state: &ElectronicState,
    electronic_kt: f64,
    density_tolerance: f64,
) -> Result<OrbitalReport> {
    let mut analysis = state.orbital_analysis()?;
    let mut fermi_levels = (f64::NAN, f64::NAN, f64::NAN);
    if let Some(set) = analysis.restricted.as_mut() {
        let electrons = state.electron_count.ok_or_else(|| {
            GxtbError::InvalidInput("orbital report: missing electron count".to_string())
        })?;
        fermi_levels.0 = refill(set, electrons as f64 / 2.0, 2.0, electronic_kt);
    }
    if let Some(set) = analysis.alpha.as_mut() {
        let electrons = state.alpha_electron_count.ok_or_else(|| {
            GxtbError::InvalidInput("orbital report: missing alpha electron count".to_string())
        })?;
        fermi_levels.1 = refill(set, electrons as f64, 1.0, electronic_kt);
    }
    if let Some(set) = analysis.beta.as_mut() {
        let electrons = state.beta_electron_count.ok_or_else(|| {
            GxtbError::InvalidInput("orbital report: missing beta electron count".to_string())
        })?;
        fermi_levels.2 = refill(set, electrons as f64, 1.0, electronic_kt);
    }

    let mut warnings = Vec::new();
    let density_max_deviation = match state.density.as_ref() {
        Some(production) => {
            let deviation = density_deviation(&analysis, production)?;
            // Negated form: `deviation >= tol` is FALSE for NaN, so the
            // positive form reports a non-finite rebuilt density as clean.
            if !(deviation < density_tolerance) {
                warnings.push(format!(
                    "the density implied by the reported occupations and coefficients \
                     differs from the state's converged density by {deviation:.3e} \
                     (tolerance {density_tolerance:.1e}). Likely causes, most common \
                     first: (1) the SCF was converged loosely -- the orbitals are the \
                     eigenvectors of the stored Fock and differ from the SCF's mixed \
                     density by its own residual, so tighten --scf-density-tol; (2) the \
                     electronic temperature this report was built at ({electronic_kt} \
                     Eh) is not the one the state was converged at. The frontier \
                     summary is reported; an orbital/Molden EXPORT of this state is \
                     refused"
                ));
            }
            Some(deviation)
        }
        None => {
            warnings.push(
                "the state carries no density: the occupations could not be checked against \
                 the filling the SCF actually used"
                    .to_string(),
            );
            None
        }
    };

    Ok(OrbitalReport {
        restricted: analysis
            .restricted
            .as_ref()
            .map(|set| FrontierOrbitals::from_set(set, fermi_levels.0)),
        alpha: analysis
            .alpha
            .as_ref()
            .map(|set| FrontierOrbitals::from_set(set, fermi_levels.1)),
        beta: analysis
            .beta
            .as_ref()
            .map(|set| FrontierOrbitals::from_set(set, fermi_levels.2)),
        analysis,
        electronic_kt,
        density_max_deviation,
        density_tolerance,
        converged: density_max_deviation.is_none_or(|deviation| deviation < density_tolerance),
        warnings,
    })
}

/// Replace a channel's aufbau occupations by the SCF's own Fermi filling and
/// return the Fermi level. At `kt <= 0` this reproduces the aufbau list
/// exactly (`fermi_occupations` short-circuits there), so the default path is
/// unchanged.
fn refill(set: &mut OrbitalSet, electrons: f64, occupancy: f64, kt: f64) -> f64 {
    let (occupations, level) =
        crate::scf::fermi_occupations_with_level(&set.energies, electrons, kt);
    for (target, value) in set.occupations.iter_mut().zip(occupations.iter()) {
        *target = occupancy * value;
    }
    level
}

/// `max |Σ_i f_i c_i c_iᵀ − P|` summed over the channels present.
fn density_deviation(analysis: &OrbitalAnalysis, production: &Matrix) -> Result<f64> {
    let nao = production.nrows();
    let mut density = Matrix::zeros(nao, nao);
    for set in analysis
        .restricted
        .iter()
        .chain(analysis.alpha.iter())
        .chain(analysis.beta.iter())
    {
        if set.coefficients.nrows() != nao {
            return Err(GxtbError::DimensionMismatch {
                context: "orbital report density rebuild".to_string(),
                expected: format!("{nao} coefficient rows"),
                actual: format!("{} coefficient rows", set.coefficients.nrows()),
            });
        }
        for (mo, &occupation) in set.occupations.iter().enumerate() {
            if occupation == 0.0 {
                continue;
            }
            for a in 0..nao {
                let left = occupation * set.coefficients[(a, mo)];
                for b in 0..nao {
                    density[(a, b)] += left * set.coefficients[(b, mo)];
                }
            }
        }
    }
    let mut worst = 0.0f64;
    for a in 0..nao {
        for b in 0..nao {
            // `total_cmp`, not `f64::max`: a NaN entry must carry through to the
            // measurement instead of being swallowed (`f64::max` returns the
            // other argument when one side is NaN).
            let deviation = (density[(a, b)] - production[(a, b)]).abs();
            if deviation.total_cmp(&worst).is_gt() {
                worst = deviation;
            }
        }
    }
    Ok(worst)
}

/// Write the converged orbital data as JSON. `shells` (when the state carries
/// them) produce the per-AO labels; without them the labels are omitted and
/// the file says so.
pub fn write_orbitals_json(
    path: &Path,
    molecule: &Molecule,
    shells: Option<&[EhtShell]>,
    analysis: &OrbitalAnalysis,
) -> Result<()> {
    let text = orbitals_json_text(molecule, shells, analysis, None)?;
    write_json(path, &text)
}

/// [`write_orbitals_json`] for a temperature-aware [`OrbitalReport`].
///
/// Writes the same payload plus the fields a reader needs to know WHICH
/// filling the occupations are: the electronic temperature, the per-channel
/// Fermi level and frontier indices, the HOMO-LUMO gap, and the measured
/// agreement between the reported occupations and the SCF's own density.
pub fn write_orbital_report_json(
    path: &Path,
    molecule: &Molecule,
    shells: Option<&[EhtShell]>,
    report: &OrbitalReport,
) -> Result<()> {
    // The report itself only WARNS about a density mismatch (an energy run
    // must not abort over it); writing the mismatched columns to a file a
    // viewer will draw is where it does harm, so this is where it is refused.
    // Checked before anything is created, so no wrong file survives on disk.
    if !report.density_verified() {
        return Err(GxtbError::InvalidInput(format!(
            "orbital export refused: {}",
            report
                .warnings
                .iter()
                .find(|line| line.contains("converged density"))
                .cloned()
                .unwrap_or_else(|| format!(
                    "the report's density deviates from the SCF's by {:?} (tolerance {:.1e})",
                    report.density_max_deviation, report.density_tolerance
                ))
        )));
    }
    let text = orbitals_json_text(molecule, shells, &report.analysis, Some(report))?;
    write_json(path, &text)
}

fn write_json(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    file.write_all(text.as_bytes())?;
    file.flush()?;
    Ok(())
}

fn orbitals_json_text(
    molecule: &Molecule,
    shells: Option<&[EhtShell]>,
    analysis: &OrbitalAnalysis,
    report: Option<&OrbitalReport>,
) -> Result<String> {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"energy_unit\": \"hartree\",\n");
    out.push_str(
        "  \"coefficient_convention\": \"coefficients[mo][ao]; AO basis = internal \
         metric-normalized real pure-spherical q-vSZP; AO order = shells in order, \
         m = -l..+l ascending within a shell\",\n",
    );
    match shells {
        Some(shells) => {
            out.push_str("  \"ao_labels\": [\n");
            let mut first = true;
            for shell in shells {
                let l = shell.angular_momentum as i64;
                let atom = shell.atom;
                let z = molecule
                    .atoms()
                    .get(atom)
                    .map(|a| a.atomic_number)
                    .ok_or_else(|| {
                        GxtbError::InvalidInput(format!(
                            "shell references atom {atom}, but the molecule has {} atoms",
                            molecule.len()
                        ))
                    })?;
                let element = crate::molecule::element_symbol(z).unwrap_or("?");
                for m in -l..=l {
                    if !first {
                        out.push_str(",\n");
                    }
                    first = false;
                    out.push_str(&format!(
                        "    {{\"atom\": {atom}, \"element\": \"{element}\", \"z\": {z}, \
                         \"l\": {l}, \"m\": {m}}}"
                    ));
                }
            }
            out.push_str("\n  ],\n");
        }
        None => out.push_str("  \"ao_labels\": null,\n"),
    }
    if let Some(report) = report {
        // Through `option_number` like every other scalar here: `{:?}` on a
        // non-finite f64 prints `NaN` / `inf`, which is not valid JSON, and
        // this writer's stated policy is to refuse rather than emit it.
        out.push_str(&format!(
            "  \"electronic_kt_hartree\": {},\n",
            option_number(
                report
                    .electronic_kt
                    .is_finite()
                    .then_some(report.electronic_kt)
            )
        ));
        out.push_str(
            "  \"occupation_convention\": \"Fermi filling at electronic_kt_hartree, the SAME \
             filling the SCF density step used; at kt = 0 this is the aufbau list. homo/lumo \
             are the AUFBAU boundary indices at every temperature, so occupations[homo] may \
             be fractional\",\n",
        );
        out.push_str(&format!(
            "  \"homo_lumo_gap\": {},\n",
            option_number(report.homo_lumo_gap())
        ));
        out.push_str(&format!(
            "  \"density_max_deviation\": {},\n",
            option_number(report.density_max_deviation)
        ));
        push_frontier(&mut out, "restricted_frontier", report.restricted);
        push_frontier(&mut out, "alpha_frontier", report.alpha);
        push_frontier(&mut out, "beta_frontier", report.beta);
    }
    push_channel(&mut out, "restricted", analysis.restricted.as_ref())?;
    out.push_str(",\n");
    push_channel(&mut out, "alpha", analysis.alpha.as_ref())?;
    out.push_str(",\n");
    push_channel(&mut out, "beta", analysis.beta.as_ref())?;
    out.push_str("\n}\n");
    Ok(out)
}

fn push_frontier(out: &mut String, name: &str, frontier: Option<FrontierOrbitals>) {
    let Some(frontier) = frontier else {
        out.push_str(&format!("  \"{name}\": null,\n"));
        return;
    };
    let index = |value: Option<(usize, f64)>| match value {
        Some((index, _)) => index.to_string(),
        None => "null".to_string(),
    };
    let energy = |value: Option<(usize, f64)>| option_number(value.map(|(_, energy)| energy));
    out.push_str(&format!(
        "  \"{name}\": {{\"homo\": {}, \"homo_energy\": {}, \"lumo\": {}, \
         \"lumo_energy\": {}, \"gap\": {}, \"fermi_level\": {}, \"electrons\": {}}},\n",
        index(frontier.homo),
        energy(frontier.homo),
        index(frontier.lumo),
        energy(frontier.lumo),
        option_number(frontier.gap),
        option_number(
            frontier
                .fermi_level
                .is_finite()
                .then_some(frontier.fermi_level)
        ),
        // Guarded like `fermi_level` beside it: `{:?}` on a non-finite f64
        // emits `NaN` / `inf`, which is not valid JSON.
        option_number(frontier.electrons.is_finite().then_some(frontier.electrons))
    ));
}

fn option_number(value: Option<f64>) -> String {
    match value {
        Some(value) if value.is_finite() => format!("{value:?}"),
        _ => "null".to_string(),
    }
}

fn push_channel(out: &mut String, name: &str, set: Option<&OrbitalSet>) -> Result<()> {
    let Some(set) = set else {
        out.push_str(&format!("  \"{name}\": null"));
        return Ok(());
    };
    out.push_str(&format!("  \"{name}\": {{\n"));
    out.push_str("    \"energies\": ");
    push_number_array(out, &set.energies)?;
    out.push_str(",\n    \"occupations\": ");
    push_number_array(out, &set.occupations)?;
    out.push_str(&format!(
        ",\n    \"homo\": {},\n    \"lumo\": {},\n",
        option_index(set.homo),
        option_index(set.lumo)
    ));
    out.push_str("    \"coefficients\": [\n");
    let nao = set.coefficients.nrows();
    let nmo = set.coefficients.ncols();
    for mo in 0..nmo {
        if mo > 0 {
            out.push_str(",\n");
        }
        let column: Vec<f64> = (0..nao).map(|ao| set.coefficients[(ao, mo)]).collect();
        out.push_str("      ");
        push_number_array(out, &column)?;
    }
    out.push_str("\n    ]\n  }");
    Ok(())
}

fn option_index(value: Option<usize>) -> String {
    match value {
        Some(index) => index.to_string(),
        None => "null".to_string(),
    }
}

fn push_number_array(out: &mut String, values: &[f64]) -> Result<()> {
    out.push('[');
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "orbital export hit a non-finite value ({value}); refusing to write \
                 invalid JSON"
            )));
        }
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!("{value:?}"));
    }
    out.push(']');
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::CoordinateUnit;
    use crate::parameters::ParameterStore;

    /// The written JSON parses (minimal structural check without a JSON
    /// dependency: balanced braces/brackets, key presence) and round-trips the
    /// HOMO index and coefficient count for water.
    #[test]
    fn the_orbital_json_is_structurally_sound() {
        let calc = crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf");
        let analysis = generated
            .electronic_state
            .orbital_analysis()
            .expect("orbitals");
        let directory = std::env::temp_dir().join("gxtb_orbitals_json");
        std::fs::create_dir_all(&directory).expect("scratch");
        let path = directory.join("water_orbitals.json");
        write_orbitals_json(
            &path,
            &molecule,
            generated.electronic_state.h0_shells.as_deref(),
            &analysis,
        )
        .expect("write");
        let text = std::fs::read_to_string(&path).expect("read back");

        for token in [
            "\"energy_unit\": \"hartree\"",
            "\"ao_labels\"",
            "\"restricted\"",
            "\"coefficients\"",
            "\"homo\"",
        ] {
            assert!(text.contains(token), "missing {token} in the export");
        }
        let opens = text.matches('{').count();
        let closes = text.matches('}').count();
        assert_eq!(opens, closes, "unbalanced braces");
        let opens = text.matches('[').count();
        let closes = text.matches(']').count();
        assert_eq!(opens, closes, "unbalanced brackets");

        // The restricted channel of water: count one coefficient row per MO.
        let set = analysis.restricted.as_ref().expect("closed shell");
        let rows = text.matches("\n      [").count();
        assert_eq!(
            rows,
            set.coefficients.ncols(),
            "one JSON coefficient row per MO"
        );
        let _ = std::fs::remove_file(&path);
    }

    fn water() -> (crate::calculator::GxtbCalculator, Molecule) {
        (
            crate::calculator::GxtbCalculator::new(
                ParameterStore::from_path("data/parameters").expect("parameters"),
            ),
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water"),
        )
    }

    /// At the production default (`kt = 0`) the report is the aufbau analysis,
    /// its density IS the SCF's, and the frontier summary agrees with the
    /// analysis' own HOMO/LUMO/gap.
    #[test]
    fn the_orbital_report_reproduces_the_scf_density_at_zero_temperature() {
        let (calc, molecule) = water();
        let options = GeneratedScfOptions::default();
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        let report = orbital_report(
            &generated.electronic_state,
            options.resolved_electronic_kt(),
        )
        .expect("report");
        let frontier = report.restricted.expect("closed shell");
        let analysis = generated
            .electronic_state
            .orbital_analysis()
            .expect("analysis");
        let set = analysis.restricted.as_ref().expect("closed shell");
        assert_eq!(frontier.homo.map(|(index, _)| index), set.homo);
        assert_eq!(frontier.lumo.map(|(index, _)| index), set.lumo);
        assert_eq!(report.homo_lumo_gap(), set.homo_lumo_gap());
        eprintln!(
            "ORBITAL REPORT (water, kt = 0): homo = {:?}, lumo = {:?}, gap = {:?} Eh, \
             fermi = {:.8} Eh, electrons = {}, max|dP| = {:?}",
            frontier.homo,
            frontier.lumo,
            report.homo_lumo_gap(),
            frontier.fermi_level,
            frontier.electrons,
            report.density_max_deviation
        );
        assert!(report.converged && report.warnings.is_empty());
        assert!(
            report.density_max_deviation.expect("measured") < ORBITAL_DENSITY_TOLERANCE,
            "the reported occupations must rebuild the SCF's own density"
        );
        // kt = 0 must leave the aufbau list bit-identical.
        for (reported, aufbau) in report
            .analysis
            .restricted
            .as_ref()
            .expect("channel")
            .occupations
            .iter()
            .zip(set.occupations.iter())
        {
            assert_eq!(reported.to_bits(), aufbau.to_bits());
        }
    }

    /// The failure a count check cannot see: at a finite electronic
    /// temperature the SCF's density is Fermi-smeared, while the bare
    /// `orbital_analysis` list is aufbau. Both carry the same number of
    /// electrons. Asking for the report at the WRONG temperature must be
    /// refused; at the run's own temperature it must reproduce the density.
    #[test]
    fn a_finite_electronic_temperature_changes_the_occupations_and_the_report_notices() {
        let (calc, molecule) = water();
        // Water's gap is ~0.79 Eh, so the filling only smears measurably well
        // above room temperature; 0.05 Eh (~15 800 K) is chosen to exercise the
        // mechanism, not to model anything.
        let kt = 0.05;
        let mut options = GeneratedScfOptions::default();
        options.scf.electronic_kt = Some(kt);
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        assert_eq!(options.resolved_electronic_kt(), kt);

        let hot = orbital_report(&generated.electronic_state, kt).expect("report at the run's kt");
        let smeared = hot
            .analysis
            .restricted
            .as_ref()
            .expect("closed shell")
            .occupations
            .clone();
        let aufbau = generated
            .electronic_state
            .orbital_analysis()
            .expect("analysis")
            .restricted
            .expect("closed shell")
            .occupations;
        let occupation_shift = smeared
            .iter()
            .zip(aufbau.iter())
            .map(|(hot, cold)| (hot - cold).abs())
            .fold(0.0f64, f64::max);
        let electron_shift = (smeared.iter().sum::<f64>() - aufbau.iter().sum::<f64>()).abs();
        eprintln!(
            "ORBITAL REPORT (water, kt = {kt} Eh): max|f_fermi - f_aufbau| = \
             {occupation_shift:.3e} while the electron COUNT moves by {electron_shift:.3e}; \
             report max|dP| = {:?}",
            hot.density_max_deviation
        );
        assert!(
            occupation_shift > 1.0e-5,
            "this temperature must actually smear the filling, else the gate proves nothing: \
             {occupation_shift:.3e}"
        );
        assert!(
            electron_shift < 1.0e-10,
            "the two fillings must carry the SAME electron count — that is why a count check \
             cannot tell them apart: {electron_shift:.3e}"
        );
        assert!(
            hot.density_max_deviation.expect("measured") < ORBITAL_DENSITY_TOLERANCE,
            "the run's own temperature must reproduce the converged density"
        );
        // The aufbau list at the wrong temperature comes back with the verdict
        // and the measurement (an energy run only prints the frontier line, so
        // it must not abort -- a compliance review), and the EXPORT of it
        // is refused, leaving nothing on disk.
        let cold = orbital_report(&generated.electronic_state, 0.0)
            .expect("the report is returned; only the export refuses");
        assert!(
            !cold.converged && !cold.density_verified(),
            "an aufbau occupation list on a Fermi-smeared state must be flagged"
        );
        assert!(
            cold.density_max_deviation.expect("measured") >= cold.density_tolerance,
            "the flag must come from the measurement, not from a side channel"
        );
        assert!(
            cold.warnings
                .iter()
                .any(|line| line.contains("converged density")),
            "the warning must name the mismatch: {:?}",
            cold.warnings
        );
        let path =
            std::env::temp_dir().join(format!("gxtb_orbitals_refused_{}.json", std::process::id()));
        let refused = write_orbital_report_json(
            &path,
            &molecule,
            generated.electronic_state.h0_shells.as_deref(),
            &cold,
        );
        assert!(
            refused.is_err(),
            "the exporter must refuse an unverified report"
        );
        assert!(!path.exists(), "a refused export must leave no file behind");
        // And the loose-SCF reading: the same state judged against a run whose
        // density tolerance is far above the mismatch is NOT flagged -- that
        // is the trade the run-aware entry makes explicit.
        let loose = orbital_report_for_run(&generated.electronic_state, 0.0, 1.0).expect("report");
        assert!(
            loose.density_verified(),
            "tolerance 1.0 must accept any mismatch"
        );
        assert!(
            loose.density_tolerance >= 1.0,
            "the run-aware tolerance must be the SCF's: {:e}",
            loose.density_tolerance
        );
    }

    /// The occupied/MO correspondence ACROSS the two writers — the user's
    /// "do the occupied orbitals match the molecular orbitals they label?".
    ///
    /// A Molden `[MO]` record is `Ene` + `Occup` + one coefficient column, and
    /// nothing in the format ties them together: an aufbau `Occup` column
    /// attached to the correct coefficient columns of a Fermi-smeared SCF is a
    /// perfectly well-formed file that draws the wrong density, and its
    /// electron count is right to machine precision. The Molden writer's
    /// density check must therefore refuse the bare
    /// `ElectronicState::orbital_analysis()` here, and must accept
    /// `orbital_report(...).analysis` — the SAME orbitals with the SCF's own
    /// filling. This is the one composition a caller has to get right, so it
    /// is gated rather than documented.
    #[test]
    fn the_molden_export_needs_the_reports_occupations_at_finite_temperature() {
        let (calc, molecule) = water();
        let kt = 0.05;
        let mut options = GeneratedScfOptions::default();
        options.scf.electronic_kt = Some(kt);
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        let aufbau = generated
            .electronic_state
            .orbital_analysis()
            .expect("analysis");
        let report = orbital_report(
            &generated.electronic_state,
            options.resolved_electronic_kt(),
        )
        .expect("report at the run's own kt");

        let directory = std::env::temp_dir().join("gxtb_orbitals_molden_filling");
        std::fs::create_dir_all(&directory).expect("scratch");
        let path = directory.join("water_hot.molden");
        let _ = std::fs::remove_file(&path);

        let refusal = crate::output::molden::write_molden_wavefunction_from_state(
            &path,
            calc.parameters(),
            &molecule,
            &options,
            &generated,
            &aufbau,
        );
        let message = match refusal {
            Ok(_) => panic!(
                "an aufbau Occup column on a Fermi-smeared SCF must be refused: the file \
                 would draw a density the calculation never produced"
            ),
            Err(error) => error.to_string(),
        };
        assert!(
            !path.exists(),
            "a refused export must not leave the file behind for a viewer to open"
        );

        let export = crate::output::molden::write_molden_wavefunction_from_state(
            &path,
            calc.parameters(),
            &molecule,
            &options,
            &generated,
            &report.analysis,
        )
        .expect("the report's filling is the one the SCF converged");
        eprintln!(
            "MOLDEN/REPORT FILLING GATE (water, kt = {kt} Eh): aufbau refused ({}); with the \
             report's occupations max|dS| = {:?}, max|dP| = {:?}, sum(Occup) = {}, warnings = {:?}",
            message.split(" (tolerance").next().unwrap_or(&message),
            export.overlap_max_deviation,
            export.density_max_deviation,
            export.written_electrons,
            export.warnings
        );
        assert!(
            export.overlap_max_deviation.expect("measured")
                < crate::output::molden::MOLDEN_OVERLAP_TOLERANCE,
            "the [GTO] block must still be the dynamic basis the coefficients belong to"
        );
        assert!(export.converged);
        let _ = std::fs::remove_file(&path);

        // The STATELESS route — the one the CLI and Python reach — has no
        // converged density to compare against, so it has to rebuild the
        // filling from the run's own temperature instead. It must reach the
        // same verdict, or `--etemp` + `--molden` writes an aufbau Occup column
        // on a smeared SCF with nothing complaining.
        let stateless = directory.join("water_hot_stateless.molden");
        let _ = std::fs::remove_file(&stateless);
        let refusal = crate::output::molden::write_molden_wavefunction_checked(
            &stateless,
            calc.parameters(),
            &molecule,
            &options,
            &aufbau,
        );
        let stateless_message = match refusal {
            Ok(_) => panic!(
                "the no-state route must also refuse an aufbau Occup column at kt > 0: it is \
                 the route the CLI and the Python binding use"
            ),
            Err(error) => error.to_string(),
        };
        assert!(
            !stateless.exists(),
            "a refused export must not leave the file behind for a viewer to open"
        );
        let accepted = crate::output::molden::write_molden_wavefunction_checked(
            &stateless,
            calc.parameters(),
            &molecule,
            &options,
            &report.analysis,
        )
        .expect("the report's filling passes the no-state route too");
        eprintln!(
            "MOLDEN NO-STATE FILLING GATE (water, kt = {kt} Eh): aufbau refused ({}); with the \
             report's occupations max|CtSC-I| = {:.3e}",
            stateless_message
                .split(". `ElectronicState")
                .next()
                .unwrap_or(&stateless_message),
            accepted.orthonormality_max_deviation
        );
        assert!(accepted.density_max_deviation.is_none());
        let _ = std::fs::remove_file(&stateless);
    }
}
