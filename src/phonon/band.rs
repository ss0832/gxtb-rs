// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Phonon REPORTS — the commensurate-grid walk (`--phonons`) and the
//! Gonze–Lee split band path (`--phonons-band`) as library result types.
//!
//! # Why this module exists (design §11c (the surface-wiring backlog))
//!
//! The physics of both routes lives in [`crate::phonon::dynmat`],
//! [`crate::phonon::dd_split`] and [`crate::phonon::nac`]. What used to live
//! ONLY in `cli.rs` was the *judgement*: which residual is a warning, at what
//! threshold, and — the one that changes a NUMBER a caller sees — whether the
//! Γ non-analytic (LO–TO) term may be added at all. A Python or ASE caller
//! that reached the same physics through the raw modules would have silently
//! got the un-judged version.
//!
//! So the decisions moved here. [`PhononGridReport`] and [`PhononBandReport`]
//! carry
//!
//! - the computed values (frequencies per q, the fitted dipole amplitude, the
//!   Born tensors actually used, …),
//! - `diagnostics` — the residuals as numbers, so a caller can gate on them,
//! - `warnings` — the human-readable subset that crossed a threshold, and
//! - `messages` — every line the CLI prints, in order.
//!
//! The CLI is now a `for line in &report.messages { println!("{line}") }` loop
//! plus the file writes, so the three surfaces cannot drift apart: a warning
//! added here appears in the CLI, in `gxtb_rs.phonon_band(...)["warnings"]`
//! and in `GxTB.get_phonon_band()` at the same time.
//!
//! # The two judgement calls worth reading before trusting a band plot
//!
//! 1. **The dipole model may explain nothing.** The split subtracts a
//!    Gonze–Lee dipole–dipole kernel whose amplitude is fitted by least
//!    squares to the off-site force constants; `dipole_r_squared` says how
//!    much of them it explains. Measured 0.088 with a NEGATIVE amplitude on
//!    g-xTB NaCl on a 4x1x1 torus — there the far shell is still overlap
//!    physics, not a dipole tail, and splitting cannot help. Grid-point
//!    values are unaffected
//!    (exact for any amplitude); only interpolation quality is at stake.
//! 2. **A non-positive fitted amplitude withholds the approximate Γ term.**
//!    The LO–TO term is the q → 0 limit of the same kernel, so a negative
//!    scale would put the LO frequency below the TO frequency. The approximate
//!    mode withholds the term and reports why. With external Born tensors the
//!    supplied kernel is used at all q, including the directional limit at Γ.
//!    The fit in that mode is reported as a diagnostic.

use std::path::Path;

use crate::error::{GxtbError, Result};
use crate::features::ReportLog;
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;
use crate::phonon::dd_split::{BornCharges, is_gamma_lattice};
use crate::phonon::dynmat::ForceConstants;

/// Where the Born effective charges of the dipole–dipole split come from
/// (the `--nac` mode). Every mode uses the split for INTERPOLATION — `(Z, ε,
/// Λ)` are split parameters and on-grid exactness never depends on them (plan
/// the Gonze-Lee split reading); the modes differ in the `Z` source and in whether `D^NA(q̂)` is added
/// back at exact Γ points along the path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BornChargeSource {
    /// Default: `Z_model` (static Mulliken + the supercell-CPHF charge-flow
    /// term), print the split ingredients, do NOT add `D^NA` at Γ — Γ shows
    /// the analytic (transverse-side) limit.
    Report,
    /// External `(Z*, ε)` file; `D^NA(q̂)` added at Γ along the path direction.
    Replace(std::path::PathBuf),
    /// Isotropic Mulliken `Z` from one primitive SCF (model-external
    /// approximation); `D^NA(q̂)` added at Γ for a positive fitted scale.
    ApproxMulliken,
}

/// A `--phonons-band` request: the fractional q path, its sampling, the `Z`
/// source and the scalar `ε∞` for the non-file modes.
#[derive(Clone, Debug)]
pub struct PhononBandOptions {
    /// Fractional q vertices of the path (at least two).
    pub path: Vec<[f64; 3]>,
    /// Intervals per segment. Both endpoints are evaluated.
    pub points_per_segment: usize,
    /// Where `Z` comes from.
    pub source: BornChargeSource,
    /// Scalar `ε∞` for the non-file modes (`None` = 1.0 with a warning).
    pub epsilon: Option<f64>,
}

/// Structured residuals of the commensurate-grid walk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhononGridDiagnostics {
    /// Translation-invariance residual of the raw supercell force constants
    /// (Eh/bohr²), `None` when the builder did not measure it. Warned above
    /// 1e-3: the Fourier transform AVERAGES the violation away, so a
    /// structural break stays printable but is not physical.
    pub translation_invariance: Option<f64>,
    /// Antisymmetric part of the projected row sums removed by the acoustic
    /// sum rule (Eh/bohr²); ~5e-10 on the analytic route.
    pub asr_removed: f64,
    /// `max |Σ_{Δκ'} Φ(0κα; Δκ'β)|` (Eh/bohr²) BEFORE the acoustic sum rule
    /// was imposed — the force constants' own translational-invariance error.
    /// The same quantity the molecular Γ-Hessian route reports as
    /// [`crate::hessian::RigidBodyProjection::translation_sum_rule_residual`],
    /// so the two treatments are comparable.
    pub acoustic_residual_before: f64,
    /// The same residual AFTER the correction. Not identically zero: the pair
    /// re-symmetrization that keeps `D(q)` Hermitian leaves `≤ ½·asym(S_κ)`.
    pub acoustic_residual_after: f64,
}

/// Frequencies on the commensurate q grid of a BvK torus, with the residuals
/// and warnings the CLI used to print by itself.
#[derive(Clone, Debug)]
pub struct PhononGridReport {
    /// The BvK replication the report was built on.
    pub replication: [usize; 3],
    /// Commensurate q points, fractional, in the emission order.
    pub q_points: Vec<[f64; 3]>,
    /// `frequencies_cm[i]` = the `3·nat` frequencies at `q_points[i]`, cm⁻¹,
    /// imaginary modes negative.
    pub frequencies_cm: Vec<Vec<f64>>,
    /// `eigenvectors[i][m]` = the complex mass-weighted polarization vector of
    /// mode `m` at `q_points[i]`, in the same order as `frequencies_cm[i]`.
    ///
    /// See [`crate::phonon::dynmat::PhononMode::eigenvector`] for the two
    /// properties a consumer must know before comparing any two of these: the
    /// overall phase is arbitrary, and inside a degenerate multiplet only the
    /// span is defined.
    pub eigenvectors: Vec<Vec<Vec<[f64; 2]>>>,
    /// Residuals as numbers.
    pub diagnostics: PhononGridDiagnostics,
    /// The `--phonons-save` table, ready to write.
    pub table: String,
    /// The `--phonons-vectors-save` table: the same modes as `table`, with
    /// their complex polarization vectors written out per atom.
    ///
    /// Kept separate from `table` rather than widened into it, because the
    /// frequency table is a fixed-width format other tools already parse, and
    /// because a vector row is per ATOM while a frequency row is per q.
    pub vectors_table: String,
    /// Every line the CLI prints for this report, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that crossed a threshold.
    pub warnings: Vec<String>,
    /// Whether every response solve behind the force constants converged
    /// (design §2.2): the supercell Hessian's CPHF verdict, carried through
    /// unchanged. `false` arrives together with the solver's own
    /// `WARNING [cpscf]` lines in `warnings`.
    pub converged: bool,
}

/// Structured diagnostics of the split band path.
#[derive(Clone, Debug, PartialEq)]
pub struct PhononBandDiagnostics {
    /// Fraction of the off-site force constants the dipole model explains
    /// (R²; 1 = the tail IS dipolar, 0 = the kernel explains none of it).
    pub dipole_r_squared: f64,
    /// Least-squares amplitude of the dipole kernel, in units of the `(Z, ε)`
    /// input. Applied in the `report`/`approx-mulliken` modes; a diagnostic
    /// only in `replace` mode, whose contract is to use the file as given.
    pub fitted_amplitude: f64,
    /// Whether `D^NA(q̂)` was added at Γ. A non-positive fitted amplitude
    /// withholds it only in the approximate Mulliken mode.
    pub nonanalytic_added: bool,
    /// `Σ_κ Z_κ` removed by the ASR projection of the Born tensors (e).
    pub born_asr_removed: f64,
    /// `q → −q` closure residual of the subtracted `D^DD` on the grid
    /// (Eh/bohr²); rounding-level when healthy.
    pub imaginary_residue: f64,
    /// Charge-conservation residual of the CPHF charge-flow columns
    /// (e/bohr) — `Some` only in the `Report` (`Z_model`) mode.
    pub charge_conservation_residual: Option<f64>,
    /// Gonze–Lee damping Λ (bohr⁻¹).
    pub damping: f64,
    /// The dielectric tensor used by the split.
    pub dielectric: [[f64; 3]; 3],
}

/// Interpolated frequencies along a q path, plus the split's diagnostics.
#[derive(Clone, Debug)]
pub struct PhononBandReport {
    /// Human-readable description of where `Z` came from.
    pub z_source: String,
    /// Human-readable `--nac` mode label.
    pub mode_label: &'static str,
    /// The Born tensors actually used (post-ASR projection), `e`.
    pub born_charges: Vec<[[f64; 3]; 3]>,
    /// Path coordinate `s` of each sample (bohr⁻¹).
    pub distances: Vec<f64>,
    /// Fractional q of each sample.
    pub q_points: Vec<[f64; 3]>,
    /// `true` where the sample sits on a reciprocal-lattice point (Γ).
    pub gamma_points: Vec<bool>,
    /// Zero-based indices where a new line starts at a directional Γ limit.
    pub path_breaks: Vec<usize>,
    /// `frequencies_cm[i]` = the `3·nat` frequencies at sample `i`, cm⁻¹.
    pub frequencies_cm: Vec<Vec<f64>>,
    /// `eigenvectors[i][m]` = the complex mass-weighted polarization vector of
    /// mode `m` at sample `i`, in the same order as `frequencies_cm[i]`. See
    /// [`crate::phonon::dynmat::PhononMode::eigenvector`].
    pub eigenvectors: Vec<Vec<Vec<[f64; 2]>>>,
    /// Residuals and the withhold decision as numbers.
    pub diagnostics: PhononBandDiagnostics,
    /// The `--phonons-band-save` table, ready to write.
    pub table: String,
    /// Every line the CLI prints for this report, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that crossed a threshold.
    pub warnings: Vec<String>,
    /// Whether every response solve behind the force constants converged
    /// (design §2.2): the supercell Hessian's CPHF verdict, carried through
    /// unchanged. `false` arrives together with the solver's own
    /// `WARNING [cpscf]` lines in `warnings`.
    pub converged: bool,
}

/// Re-emit the response solver's verdict on the force constants into a
/// report's log, so a phonon table never outlives the warning that its
/// Hessian came from an unconverged solve (design §2.2 propagation rule).
fn fold_force_constant_verdict(log: &mut ReportLog, fc: &ForceConstants) {
    for line in &fc.warnings {
        log.warn(line.clone());
    }
    if !fc.converged {
        log.warn(
            "WARNING [phonons] the supercell Hessian behind these force constants carries an \
             unconverged response solve; every frequency below inherits that verdict",
        );
    }
}

/// Parse `"q1,q2,q3:q4,q5,q6:..."` into fractional q vertices.
///
/// Refuses a single vertex, a wrong component count, a non-finite coordinate
/// and two identical adjacent vertices (a zero-length segment has no direction
/// for the Γ non-analytic term).
pub fn parse_band_path(spec: &str) -> Result<Vec<[f64; 3]>> {
    let mut vertices = Vec::new();
    for chunk in spec.split(':') {
        let components: Vec<&str> = chunk.split(',').collect();
        if components.len() != 3 {
            return Err(GxtbError::InvalidInput(format!(
                "--phonons-band vertex '{chunk}' must be three comma-separated \
                 fractional coordinates"
            )));
        }
        let mut vertex = [0.0f64; 3];
        for (slot, component) in vertex.iter_mut().zip(components.iter()) {
            *slot = component.trim().parse().map_err(|_| {
                GxtbError::InvalidInput(format!(
                    "invalid --phonons-band coordinate '{component}' in '{chunk}'"
                ))
            })?;
            if !slot.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "--phonons-band coordinate '{component}' is not finite"
                )));
            }
        }
        vertices.push(vertex);
    }
    validate_band_vertices(&vertices)?;
    Ok(vertices)
}

fn validate_band_vertices(vertices: &[[f64; 3]]) -> Result<()> {
    if vertices.len() < 2 {
        return Err(GxtbError::InvalidInput(
            "--phonons-band needs at least two vertices to make a path".to_string(),
        ));
    }
    for (index, vertex) in vertices.iter().enumerate() {
        if !vertex.iter().all(|value| value.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "--phonons-band vertex {index} contains a non-finite coordinate"
            )));
        }
    }
    for pair in vertices.windows(2) {
        if pair[0].iter().zip(pair[1]).all(|(a, b)| (a - b).abs() < 1.0e-12) {
            return Err(GxtbError::InvalidInput(format!(
                "--phonons-band has a zero-length segment at {:?}",
                pair[1]
            )));
        }
    }
    Ok(())
}

/// Parse a `--nac replace:FILE` `(Z*, ε)` file. Format (order-free lines, `#`
/// comments): `epsilon S` (scalar) or `epsilon xx xy xz yx yy yz zx zy zz`,
/// and one `born Zxx Zxy Zxz Zyx Zyy Zyz Zzx Zzy Zzz` line per atom in input
/// order (`Z_{γα} = ∂P_γ/∂u_α`, row-major).
///
/// Returns the projected charges, the dielectric tensor, and a human-readable
/// provenance string for the report.
pub fn parse_born_charge_file(
    path: &Path,
    nat: usize,
) -> Result<(BornCharges, [[f64; 3]; 3], String)> {
    let content = std::fs::read_to_string(path).map_err(|err| {
        GxtbError::InvalidInput(format!(
            "cannot read --nac replace file {}: {err}",
            path.display()
        ))
    })?;
    let mut dielectric: Option<[[f64; 3]; 3]> = None;
    let mut tensors: Vec<[[f64; 3]; 3]> = Vec::new();
    for (line_number, raw_line) in content.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut fields = line.split_whitespace();
        let keyword = fields.next().unwrap_or("");
        let values: Vec<f64> = fields
            .map(|field| {
                field.parse::<f64>().map_err(|_| {
                    GxtbError::InvalidInput(format!(
                        "{}:{}: '{field}' is not a number",
                        path.display(),
                        line_number + 1
                    ))
                })
            })
            .collect::<Result<_>>()?;
        match keyword {
            "epsilon" => {
                let tensor = match values.len() {
                    1 => {
                        let mut tensor = [[0.0; 3]; 3];
                        for axis in 0..3 {
                            tensor[axis][axis] = values[0];
                        }
                        tensor
                    }
                    9 => {
                        let mut tensor = [[0.0; 3]; 3];
                        for row in 0..3 {
                            for column in 0..3 {
                                tensor[row][column] = values[3 * row + column];
                            }
                        }
                        tensor
                    }
                    n => {
                        return Err(GxtbError::InvalidInput(format!(
                            "{}:{}: epsilon takes 1 (scalar) or 9 (tensor) values, got {n}",
                            path.display(),
                            line_number + 1
                        )));
                    }
                };
                dielectric = Some(tensor);
            }
            "born" => {
                if values.len() != 9 {
                    return Err(GxtbError::InvalidInput(format!(
                        "{}:{}: born takes 9 values (row-major 3x3), got {}",
                        path.display(),
                        line_number + 1,
                        values.len()
                    )));
                }
                let mut tensor = [[0.0; 3]; 3];
                for row in 0..3 {
                    for column in 0..3 {
                        tensor[row][column] = values[3 * row + column];
                    }
                }
                tensors.push(tensor);
            }
            other => {
                return Err(GxtbError::InvalidInput(format!(
                    "{}:{}: unknown keyword '{other}' (epsilon / born)",
                    path.display(),
                    line_number + 1
                )));
            }
        }
    }
    let Some(dielectric) = dielectric else {
        return Err(GxtbError::InvalidInput(format!(
            "{}: no epsilon line",
            path.display()
        )));
    };
    if tensors.len() != nat {
        return Err(GxtbError::InvalidInput(format!(
            "{}: {} born lines for {nat} atoms",
            path.display(),
            tensors.len()
        )));
    }
    Ok((
        BornCharges::new(tensors)?,
        dielectric,
        format!("external file {}", path.display()),
    ))
}

/// Frequencies on the commensurate q grid of an `n1 × n2 × n3` BvK torus, from
/// ONE analytic supercell Hessian (exact on that grid).
///
/// Returns the report and the ASR-projected force constants, which
/// [`phonon_band_report`] consumes for the interpolated path — running both
/// from one `ForceConstants` is what makes `--phonons --phonons-band` a single
/// Hessian rather than two.
///
/// Refuses molecular input: the commensurate grid needs a cell.
pub fn phonon_grid_report(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    replication: [usize; 3],
) -> Result<(PhononGridReport, ForceConstants)> {
    // design §12 PERF instrumentation: one scope per CALL, so each
    // periodic property has a total to attribute its children against.
    let _profile = crate::profiler::profile_scope("phonon.grid_report");
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "--phonons needs periodic input (a cell); molecular vibrations are --hessian / \
             --ir"
                .to_string(),
        ));
    }
    let [n1, n2, n3] = replication;
    let mut log = ReportLog::new();
    log.say(String::new());
    log.say(format!(
        "phonons: [{n1} x {n2} x {n3}] BvK supercell ({} atoms) — one analytic supercell \
         Hessian, exact on the commensurate q grid",
        molecule.len() * n1 * n2 * n3
    ));
    let (mut fc, _supercell) = crate::phonon::dynmat::force_constants_from_supercell(
        calculator,
        molecule,
        replication,
        options,
    )?;
    fold_force_constant_verdict(&mut log, &fc);
    if let Some(invariance) = fc.translation_invariance {
        log.say(format!(
            "phonons: translation-invariance residual = {invariance:.3e} Eh/bohr^2 \
             (averaged out of the force constants)"
        ));
        // the translation-violation warning runtime warning: the Fourier transform below silently AVERAGES
        // a translation-symmetry violation away, so a structural break (a
        // scrambled cell map is O(0.1-1) Eh/bohr^2) must be said out loud
        // here — the frequencies stay printable but are suspect. Negated
        // form so a NaN residual cannot slip through as “small”.
        if !(invariance <= 1.0e-3) {
            log.warn(
                "phonons: WARNING translation-invariance residual exceeds 1e-3 \
                 Eh/bohr^2 — structural, not noise; treat these frequencies as \
                 suspect (plan the translation-violation warning)",
            );
        }
    }
    // The REPORTED variant: the correction is only interpretable next to the
    // violation it removed, so both residuals travel in `diagnostics` (the
    // printed line is unchanged -- these are returned values, design §2.2, not
    // new stdout).
    let asr = crate::phonon::dynmat::apply_acoustic_sum_rule_reported(&mut fc);
    let asr_removed = asr.symmetrization_removed;
    log.say(format!(
        "phonons: ASR re-symmetrization removed = {asr_removed:.3e} Eh/bohr^2 \
         (antisymmetric part of the projected row sums; ~5e-10 on the analytic \
         route)"
    ));

    let mut table = String::new();
    table.push_str(
        "# gxtb-rs phonons: frequencies (cm^-1, imaginary modes negative) per commensurate q\n",
    );
    table.push_str(&format!(
        "# grid: {n1} x {n2} x {n3}; q fractional in primitive reciprocal-vector units\n"
    ));
    table.push_str("# columns: q1 q2 q3 f_1 .. f_3nat\n");
    // The polarization vectors get their own table. The header carries the two
    // properties a consumer MUST know before comparing any two of these, for
    // the same reason `PhononMode::eigenvector` documents them: a reader who
    // compares component by component across a degenerate pair will conclude
    // the implementation is broken when it is not.
    let mut vectors_table = String::new();
    vectors_table.push_str(
        "# gxtb-rs phonons: complex MASS-WEIGHTED polarization vectors per commensurate q\n",
    );
    vectors_table.push_str(&format!(
        "# grid: {n1} x {n2} x {n3}; q fractional in primitive reciprocal-vector units\n"
    ));
    vectors_table.push_str(
        "# normalization: sum over the 3N components of |e|^2 = 1\n\
         # the overall PHASE IS ARBITRARY (e and e^{i.theta} e are the same mode)\n\
         # within a DEGENERATE multiplet only the SPAN is defined: compare such a\n\
         #   set by projection, never vector against vector\n\
         # mode index matches the frequency table's column order (ascending)\n",
    );
    vectors_table.push_str("# columns: q1 q2 q3 mode freq_cm atom re_x im_x re_y im_y re_z im_z\n");
    let mut q_points = Vec::with_capacity(n1 * n2 * n3);
    let mut all_frequencies = Vec::with_capacity(n1 * n2 * n3);
    let mut all_eigenvectors = Vec::with_capacity(n1 * n2 * n3);
    for c1 in 0..n1 {
        for c2 in 0..n2 {
            for c3 in 0..n3 {
                let q = [
                    c1 as f64 / n1 as f64,
                    c2 as f64 / n2 as f64,
                    c3 as f64 / n3 as f64,
                ];
                let dynamical = crate::phonon::dynmat::dynamical_matrix(&fc, molecule, q)?;
                // One solve for both: the eigensolver produces the vectors
                // anyway, so carrying them costs nothing and keeps them in
                // lockstep with the frequencies they belong to.
                let solved = crate::phonon::dynmat::modes(&dynamical)?;
                let frequencies: Vec<f64> = solved.iter().map(|mode| mode.frequency_cm).collect();
                let eigenvectors: Vec<Vec<[f64; 2]>> =
                    solved.into_iter().map(|mode| mode.eigenvector).collect();
                let joined = frequencies
                    .iter()
                    .map(|f| format!("{f:9.2}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                log.say(format!(
                    "phonons: q = ({:6.3}, {:6.3}, {:6.3})  {joined}",
                    q[0], q[1], q[2]
                ));
                table.push_str(&format!("{} {} {}", q[0], q[1], q[2]));
                for frequency in &frequencies {
                    table.push_str(&format!(" {frequency:.6}"));
                }
                table.push('\n');
                for (mode, vector) in eigenvectors.iter().enumerate() {
                    // 3N components, emitted three at a time so a row is one
                    // atom's displacement and the file stays readable.
                    for (atom, component) in vector.chunks_exact(3).enumerate() {
                        vectors_table.push_str(&format!(
                            "{} {} {} {mode} {:.6} {atom}",
                            q[0], q[1], q[2], frequencies[mode]
                        ));
                        for axis in component {
                            vectors_table.push_str(&format!(" {:.12e} {:.12e}", axis[0], axis[1]));
                        }
                        vectors_table.push('\n');
                    }
                }
                q_points.push(q);
                all_frequencies.push(frequencies);
                all_eigenvectors.push(eigenvectors);
            }
        }
    }
    let (messages, warnings) = log.into_parts();
    let report = PhononGridReport {
        replication,
        q_points,
        frequencies_cm: all_frequencies,
        eigenvectors: all_eigenvectors,
        diagnostics: PhononGridDiagnostics {
            translation_invariance: fc.translation_invariance,
            asr_removed,
            acoustic_residual_before: asr.residual_before,
            acoustic_residual_after: asr.residual_after,
        },
        table,
        vectors_table,
        messages,
        warnings,
        converged: fc.converged,
    };
    Ok((report, fc))
}

/// The `--phonons-band` walk: split the (post-ASR) force constants with the
/// Gonze–Lee dipole–dipole kernel and interpolate along the path — the plan's
/// the Gonze-Lee split reading rule made real: naive interpolation of polar force constants is
/// silently wrong near Γ, so the ONLY interpolation route is the split one.
///
/// `fc` is the ASR-projected output of [`phonon_grid_report`]. Read the module
/// docs before trusting the result: the report can legitimately WITHHOLD the Γ
/// non-analytic term, and says so in `warnings`.
pub fn phonon_band_report(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    fc: &ForceConstants,
    band: &PhononBandOptions,
) -> Result<PhononBandReport> {
    use crate::phonon::dd_split::{DipoleDipoleSplit, fit_dd_amplitude, split_force_constants};
    validate_band_vertices(&band.path)?;
    if band.points_per_segment == 0 {
        return Err(GxtbError::InvalidInput(
            "--phonons-band needs at least one interval per segment".into(),
        ));
    }
    let cell = molecule
        .cell()
        .ok_or_else(|| {
            GxtbError::InvalidInput("--phonons-band needs periodic input (a cell)".to_string())
        })?
        .clone();
    let mut log = ReportLog::new();
    fold_force_constant_verdict(&mut log, fc);
    let scalar_dielectric = |log: &mut ReportLog| {
        let epsilon = band.epsilon.unwrap_or(1.0);
        if band.epsilon.is_none() {
            // The fitted amplitude absorbs the Z²/ε SCALE, so ε is only the
            // starting point for the split — but it is still the physical
            // screening of the Γ non-analytic term in the modes that add one
            // (`replace`, `approx-mulliken`), and an unscreened ε∞ = 1 there
            // overestimates the LO–TO splitting. Both halves get said.
            log.warn(
                "phonons band: WARNING no --nac-epsilon given; ε∞ = 1.0 (unscreened). \
                 The fitted split amplitude absorbs the Z²/ε scale, so interpolation \
                 is unaffected — but the Γ non-analytic term the non-report modes add \
                 is NOT fitted, and at ε∞ = 1 it overestimates the LO–TO splitting; \
                 pass the electronic dielectric constant",
            );
        }
        let mut tensor = [[0.0; 3]; 3];
        for axis in 0..3 {
            tensor[axis][axis] = epsilon;
        }
        tensor
    };
    let mut charge_conservation_residual = None;
    let (born, dielectric, z_source) = match &band.source {
        BornChargeSource::Replace(file) => parse_born_charge_file(file, molecule.len())?,
        BornChargeSource::Report => {
            // Z_model (plan the model Born-charge definition): static Mulliken + the supercell-CPHF
            // charge-flow term — one more supercell SCF plus 3·nat home-cell
            // CPHF columns on top of the Hessian this run already paid for
            // (reusing those solves is a recorded optimization, not done).
            log.say(format!(
                "phonons band: building Z_model on the {:?} supercell (one SCF + {} \
                 CPHF columns; --nac approx-mulliken skips the charge-flow term)",
                fc.replication,
                3 * molecule.len()
            ));
            let model = crate::phonon::nac::model_born_charges(
                calculator,
                molecule,
                fc.replication,
                options,
            )?;
            log.say(format!(
                "phonons band: Z_model charge-conservation residual = {:.3e} e/bohr",
                model.charge_conservation_residual
            ));
            if !(model.charge_conservation_residual <= 1.0e-6) {
                log.warn(
                    "phonons band: WARNING charge-flow columns do not conserve charge \
                     to 1e-6 e/bohr — the home-column Z_model construction assumes \
                     they do (module docs); treat Z_model as suspect",
                );
            }
            for (atom, (tensor, charge)) in model
                .raw_tensors
                .iter()
                .zip(model.static_charges.iter())
                .enumerate()
            {
                log.say(format!(
                    "phonons band: Z_model[{atom}] diag = ({:+.4}, {:+.4}, {:+.4}) e \
                     (static {:+.4} + charge flow)",
                    tensor[0][0], tensor[1][1], tensor[2][2], charge
                ));
            }
            charge_conservation_residual = Some(model.charge_conservation_residual);
            let dielectric = scalar_dielectric(&mut log);
            (
                model.born,
                dielectric,
                "Z_model (static Mulliken + supercell-CPHF charge flow)".to_string(),
            )
        }
        BornChargeSource::ApproxMulliken => {
            // One primitive-cell SCF for the STATIC Mulliken charges only —
            // the cheap grade that skips the charge-flow term; the split's
            // exactness on the grid never depends on Z (plan the Gonze-Lee split reading), its
            // interpolation quality does.
            let generated = calculator.generate_scf_state(molecule, options.clone())?;
            let charges = generated
                .electronic_state
                .atomic_charges
                .clone()
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "the SCF state carries no Mulliken charges for the isotropic Z \
                         approximation"
                            .to_string(),
                    )
                })?;
            let dielectric = scalar_dielectric(&mut log);
            (
                BornCharges::isotropic(&charges)?,
                dielectric,
                "isotropic Mulliken charges (model-external approximation, static \
                 only)"
                    .to_string(),
            )
        }
    };
    let mode_label = match &band.source {
        BornChargeSource::Report => "report (no D^NA at Γ)",
        BornChargeSource::Replace(_) => "replace (D^NA(q̂) added at Γ)",
        BornChargeSource::ApproxMulliken => "approx-mulliken (fitted dipole correction)",
    };
    let damping = DipoleDipoleSplit::default_damping(&cell);
    log.say(String::new());
    log.say(format!(
        "phonons band: Gonze–Lee split interpolation, Z source = {z_source}, mode = \
         {mode_label}, Λ = {damping:.4} bohr⁻¹"
    ));
    log.say(format!(
        "phonons band: Z ASR projection removed {:.3e} e (the Born-charge ASR projection: an unprojected Z would \
         inject an artificial acoustic non-analyticity)",
        born.asr_removed()
    ));
    // Negated form so a NaN warns. A LARGE removal is not a rounding
    // artefact: for Z_model the sum rule is an exact identity, and for an
    // external Z* file it means the supplied tensors do not sum to zero.
    if !(born.asr_removed() <= 1.0e-3) {
        log.warn(format!(
            "phonons band: WARNING the Z sum rule was violated by {:.3e} e before \
             projection — for Z_model that signals a broken construction, for \
             --nac replace:FILE a Z* set that does not obey Σ_κ Z_κ = 0",
            born.asr_removed()
        ));
    }
    for (atom, tensor) in born.tensors().iter().enumerate() {
        log.say(format!(
            "phonons band: Z[{atom}] diag = ({:+.4}, {:+.4}, {:+.4}) e",
            tensor[0][0], tensor[1][1], tensor[2][2]
        ));
    }
    let born_charges = born.tensors().to_vec();
    let born_asr_removed = born.asr_removed();
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let dd = DipoleDipoleSplit::new(&cell, positions, born, dielectric, damping, 1.0e-12)?;

    // AMPLITUDE CALIBRATION (plan the Gonze-Lee split reading made quantitative): the kernel is
    // linear in an overall amplitude, and the force constants in hand already
    // contain the model's true dipole tail — so the amplitude that minimizes
    // the off-site remainder is a closed-form LEAST SQUARES, not a guess.
    // It matters: the kernel goes as Z²/ε, so a Z overestimated by 1.6×
    // over-subtracts by 2.5× and can leave the remainder LONGER-ranged than
    // the input (measured on NaCl: a guessed amplitude made interpolation
    // worse than not splitting at all).
    //
    // `replace:FILE` is the exception — its contract is that the EXTERNAL
    // (Z*, ε) are used as given, so the fit runs only as a diagnostic there:
    // comparing it against 1.0 is a free consistency check between the
    // supplied Z* and the model's own long-range tail.
    let fit = fit_dd_amplitude(fc, &dd)?;
    let (suggested, explained) = fit.unwrap_or((1., 0.));
    // The R² of the dipole model against the off-site force constants: the
    // number that says whether splitting can help on THIS system at all. It
    // is printed rather than hidden because a low value is a statement about
    // the system (or the torus), and because the split's benefit on real
    // g-xTB force constants is NOT established — measured 0.088 with a
    // NEGATIVE amplitude on NaCl [4,1,1], where the far shell is still
    // dominated by overlap physics.
    if fit.is_none() {
        log.warn("phonons band: the off-site dipole model has zero norm; the measured force constants do not determine an amplitude. Keeping the supplied kernel scale.");
    } else {
        log.say(format!(
            "phonons band: dipole model explains {explained:.3} of the off-site force \
             constants (R^2; 1 = the tail IS dipolar, 0 = the kernel explains none of it)"
        ));
        if !(explained > 0.5) {
            log.warn(
                "phonons band: WARNING the dipole tail explains less than half of the \
                 off-site force constants, so the split is not expected to improve \
                 interpolation here — the remaining error is short-range truncation, \
                 which a larger BvK torus fixes and no split can. Grid-point values are \
                 unaffected (exact for any amplitude).",
            );
        }
    }
    // Whether the Γ non-analytic (LO–TO) term may be ADDED at all.
    //
    // It is the q → 0 limit of the same kernel the split subtracts, so it
    // carries the same amplitude — desynchronizing them would make the
    // dispersion jump between "approaching Γ" and "at Γ" for bookkeeping
    // reasons alone. An external model uses the supplied scale at both.
    // For the approximate Mulliken model the fit decides whether the
    // directional correction can be applied. A non-positive amplitude means the
    // force constants carry no dipole tail matching this Z pattern at this
    // cell size (measured α = −1.50, R² = 0.088 on g-xTB NaCl), and a
    // negative amplitude would make the term negative-semidefinite — LO BELOW
    // TO, inverting the splitting it exists to produce. Neither the fitted
    // value nor a forced 1.0 is defensible there (1.0 would just assert the
    // guessed Z with no evidence), so the term is WITHHELD and the
    // withholding is stated, leaving Γ at its analytic transverse-side limit.
    let add_nonanalytic = match &band.source {
        BornChargeSource::Report => false,
        BornChargeSource::Replace(_) => true,
        BornChargeSource::ApproxMulliken => {
            if suggested > 0.0 {
                true
            } else {
                log.warn(format!(
                    "phonons band: WARNING the Gamma LO-TO term is WITHHELD: the \
                     force constants show no dipole tail matching this Z pattern \
                     (fitted amplitude {suggested:.4} <= 0, R^2 {explained:.3}), and \
                     at a negative amplitude the term would put LO BELOW TO. Gamma is \
                     reported at its analytic (transverse-side) limit; supply a \
                     trusted (Z*, eps) via --nac replace:FILE, on a cell large enough \
                     to resolve the tail, if the splitting is needed."
                ));
                false
            }
        }
    };
    let dd = match &band.source {
        BornChargeSource::Replace(_) => {
            log.say(format!(
                "phonons band: amplitude diagnostic — the model's own force constants \
                 favour {suggested:.4}x the supplied (Z*, eps) dipole strength (not \
                 applied: replace mode uses the file as given)"
            ));
            dd
        }
        BornChargeSource::Report | BornChargeSource::ApproxMulliken => {
            log.say(format!(
                "phonons band: dipole amplitude fitted to the force constants: \
                 {suggested:.4}x the (Z, eps) input (least squares on the off-site \
                 remainder; exact on-grid for any amplitude, so only interpolation \
                 quality changes)"
            ));
            if !(suggested > 0.0) {
                log.warn(
                    "phonons band: WARNING the fitted amplitude is not positive — the \
                     force constants show no dipole tail matching this Z pattern; the \
                     split will not help and may hurt",
                );
            }
            dd.with_scale(suggested)?
        }
    };
    let ifc = split_force_constants(fc, dd)?;
    log.say(format!(
        "phonons band: grid back-transform imaginary residue = {:.3e} Eh/bohr^2 \
         (q -> -q closure of the subtracted D^DD; rounding-level when healthy)",
        ifc.imaginary_residue
    ));
    if !(ifc.imaginary_residue <= 1.0e-10) {
        log.warn(
            "phonons band: WARNING the imaginary residue exceeds 1e-10 Eh/bohr^2 — \
             the commensurate grid lost its q -> -q closure; the interpolated D(q) \
             is suspect",
        );
    }

    let reciprocal = *cell.reciprocal();
    let to_cartesian = |q: [f64; 3]| -> [f64; 3] {
        let mut cartesian = [0.0f64; 3];
        for (i, row) in reciprocal.iter().enumerate() {
            for axis in 0..3 {
                cartesian[axis] += q[i] * row[axis];
            }
        }
        cartesian
    };
    let mut table = String::new();
    table.push_str("# gxtb-rs phonon band: interpolated frequencies (cm^-1, imaginary negative)\n");
    table.push_str(&format!(
        "# Z source: {z_source}; mode: {mode_label}; damping {damping:.6} bohr^-1\n"
    ));
    table.push_str("# columns: s(bohr^-1) q1 q2 q3 f_1 .. f_3nat\n");
    let mut path_length = 0.0f64;
    let mut distances = Vec::new();
    let mut q_points = Vec::new();
    let mut gamma_points = Vec::new();
    let mut path_breaks = Vec::new();
    let mut all_frequencies = Vec::new();
    let mut all_eigenvectors = Vec::new();
    let mut previous_direction: Option<[f64; 3]> = None;
    for (segment, window) in band.path.windows(2).enumerate() {
        let [start, end] = [window[0], window[1]];
        let direction_fractional = [end[0] - start[0], end[1] - start[1], end[2] - start[2]];
        let direction = to_cartesian(direction_fractional);
        let segment_length = direction[0].hypot(direction[1]).hypot(direction[2]);
        if !segment_length.is_finite() || segment_length == 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "--phonons-band segment {segment} has no finite reciprocal-space length"
            )));
        }
        // The nonanalytic limit at a zone centre depends on the incident ray.
        // Opposite rays of the same line have the same dipole contribution.
        let unit = direction.map(|value| value / segment_length);
        let gamma = is_gamma_lattice(start);
        let split_endpoint = add_nonanalytic && gamma && previous_direction.is_some_and(|incoming| {
            let cross = [
                incoming[1] * unit[2] - incoming[2] * unit[1],
                incoming[2] * unit[0] - incoming[0] * unit[2],
                incoming[0] * unit[1] - incoming[1] * unit[0],
            ];
            cross.iter().any(|value| value.abs() > 64.0 * f64::EPSILON)
        });
        if split_endpoint {
            path_breaks.push(q_points.len());
            table.push('\n');
        }
        let first = usize::from(segment != 0 && !split_endpoint);
        previous_direction = Some(unit);
        for point in first..=band.points_per_segment {
            let t = point as f64 / band.points_per_segment as f64;
            let q = if point == 0 {
                start
            } else if point == band.points_per_segment {
                end
            } else {
                std::array::from_fn(|axis| start[axis] + t * direction_fractional[axis])
            };
            let s = path_length + t * segment_length;
            let gamma_lattice = is_gamma_lattice(q);
            let dynamical = if gamma_lattice && add_nonanalytic {
                ifc.dynamical_matrix_with_gamma_nonanalytic(molecule, q, direction)?
            } else {
                ifc.dynamical_matrix(molecule, q)?
            };
            let solved = crate::phonon::dynmat::modes(&dynamical)?;
            let frequencies: Vec<f64> = solved.iter().map(|mode| mode.frequency_cm).collect();
            let eigenvectors: Vec<Vec<[f64; 2]>> =
                solved.into_iter().map(|mode| mode.eigenvector).collect();
            let joined = frequencies
                .iter()
                .map(|f| format!("{f:9.2}"))
                .collect::<Vec<_>>()
                .join(" ");
            log.say(format!(
                "phonons band: q = ({:6.3}, {:6.3}, {:6.3}){}  {joined}",
                q[0],
                q[1],
                q[2],
                if gamma_lattice { " [Γ]" } else { "    " }
            ));
            table.push_str(&format!("{s:.6} {} {} {}", q[0], q[1], q[2]));
            for frequency in &frequencies {
                table.push_str(&format!(" {frequency:.6}"));
            }
            table.push('\n');
            all_eigenvectors.push(eigenvectors);
            distances.push(s);
            q_points.push(q);
            gamma_points.push(gamma_lattice);
            all_frequencies.push(frequencies);
        }
        path_length += segment_length;
    }
    let (messages, warnings) = log.into_parts();
    Ok(PhononBandReport {
        z_source,
        mode_label,
        born_charges,
        distances,
        q_points,
        gamma_points,
        path_breaks,
        frequencies_cm: all_frequencies,
        eigenvectors: all_eigenvectors,
        diagnostics: PhononBandDiagnostics {
            dipole_r_squared: explained,
            fitted_amplitude: suggested,
            nonanalytic_added: add_nonanalytic,
            born_asr_removed,
            imaginary_residue: ifc.imaginary_residue,
            charge_conservation_residual,
            damping,
            dielectric,
        },
        table,
        messages,
        warnings,
        converged: fc.converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_at_gamma_keeps_both_directional_lo_limits() {
        use crate::matrix::Matrix;
        use crate::molecule::CoordinateUnit;
        use crate::periodic::Lattice;
        use crate::{GxtbCalculator, ParameterStore};
        let molecule=Molecule::from_xyz_str("2\ncell\nH 0 0 0\nH 2 0 0\n",CoordinateUnit::Bohr).unwrap()
            .with_cell(Lattice::new([[10.,0.,0.],[0.,10.,0.],[0.,0.,10.]]).unwrap());
        let calculator=GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let mut spring=Matrix::zeros(6,6);
        for i in 0..3 {
            spring[(i,i)]=1.0; spring[(i+3,i+3)]=1.0;
            spring[(i,i+3)]=-1.0; spring[(i+3,i)]=-1.0;
        }
        let fc=ForceConstants {replication:[1;3],primitive_atoms:2,blocks:vec![spring],converged:true,
            warnings:Vec::new(),translation_invariance:None,symmetrization_residual:None};
        let mut band=PhononBandOptions {path:vec![[0.5,0.,0.],[0.;3],[0.,0.5,0.]],points_per_segment:2,
            source:BornChargeSource::Replace("tests/fixtures/anisotropic-born.dat".into()),epsilon:None};
        let solve=|b:&PhononBandOptions| phonon_band_report(&calculator,&molecule,&GeneratedScfOptions::default(),&fc,b).unwrap();
        let report=solve(&band);
        let gamma:Vec<_>=report.gamma_points.iter().enumerate().filter_map(|(i,&g)|g.then_some(i)).collect();
        assert_eq!(gamma,vec![2,3]);
        assert_eq!(report.distances[2],report.distances[3]);
        assert_eq!(report.q_points[2], report.q_points[3]);
        assert_eq!(report.path_breaks, vec![3]);
        assert_eq!(report.table.split("\n\n").count(), 2);
        let splitting=|row:&[f64]| row[5]*row[5]-row[4]*row[4];
        let x=splitting(&report.frequencies_cm[2]);
        let y=splitting(&report.frequencies_cm[3]);
        assert!(y>0.0 && (x/y-4.0).abs()<2e-10, "squared-frequency splittings {x}, {y}");
        band.path[2]=[-0.5,0.,0.];
        let straight = solve(&band);
        assert_eq!(straight.gamma_points.iter().filter(|&&g|g).count(),1);
        assert!(straight.path_breaks.is_empty());
        band.path = vec![[2.0_f64.powi(-60), 0.0, 0.0], [0.5, 0.0, 0.0]];
        let near_gamma = solve(&band);
        assert!(near_gamma.gamma_points.iter().all(|&point| !point));
        let near_x = splitting(&near_gamma.frequencies_cm[0]);
        assert!((near_x / x - 1.0).abs() < 2.0e-10, "near-Γ split {near_x}, limiting split {x}");
        band.points_per_segment = 0;
        let invalid = phonon_band_report(&calculator, &molecule, &GeneratedScfOptions::default(), &fc, &band);
        assert!(matches!(invalid, Err(GxtbError::InvalidInput(_))));
    }

    #[test]
    fn band_path_parser_accepts_and_refuses() {
        let path = parse_band_path("0,0,0:0.5,0,0:0.5,0.5,0").expect("valid path");
        assert_eq!(path.len(), 3);
        assert_eq!(path[1], [0.5, 0.0, 0.0]);
        assert!(parse_band_path("0,0,0").is_err(), "single vertex");
        assert!(parse_band_path("0,0:1,1,1").is_err(), "two components");
        assert!(parse_band_path("0,0,x:1,1,1").is_err(), "non-numeric");
        assert!(
            parse_band_path("0,0,0:0,0,0").is_err(),
            "zero-length segment"
        );
        assert!(parse_band_path("0,0,NaN:1,1,1").is_err(), "non-finite");
    }
}
