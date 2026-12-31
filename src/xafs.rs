// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! X-ray absorption fine structure (design §11g): EXAFS `χ(k)`, and why XANES
//! is a REFUSAL here rather than a spectrum.
//!
//! # What this model cannot do, stated first
//!
//! **g-xTB has no core shells.** The basis is valence-only — the same fact
//! `magnetic::shielding` records when it says absolute shieldings of heavy
//! nuclei miss their core contribution. A XANES spectrum is a transition
//! *from a core state into the unoccupied manifold*, and in this model the
//! initial state does not exist. A curve computed here and called XANES
//! would be a spectrum of something else wearing the name, so
//! [`xanes_refusal`] is what this module offers instead: a typed
//! [`GxtbError::NotImplemented`] naming the absent core basis. That is a
//! MODEL LIMITATION, not a missing feature, and no flag in this crate
//! produces a curve under that name.
//!
//! The same absence has one more consequence that is easy to miss: without a
//! core level there is no absorption edge `E₀`, so the ENERGY origin of the
//! spectrum is undefined. This module therefore works in `k` space only and
//! never claims a `μ(E)`.
//!
//! # Why EXAFS IS reachable
//!
//! EXAFS is dominated by the STRUCTURE around the absorber, not by the
//! absorber's own core state. In the single-scattering expansion
//!
//! ```text
//!   χ(k) = S₀² Σ_j  N_j |F_j(k)| / (k R_j²)
//!            · exp(−2σ_j² k²) · exp(−2R_j/λ(k))
//!            · sin(2k R_j + φ_j(k))
//! ```
//!
//! every factor is either GEOMETRY (`R_j`, `N_j` — the crate's own, including
//! the periodic image sums), a stated INPUT (`S₀²`, `λ`), a VIBRATIONAL
//! quantity the crate computes from its own Hessian (`σ_j²`), or an ATOMIC
//! scattering quantity it cannot compute (`|F_j(k)|`, `φ_j(k)`). Each of the
//! four is treated differently and visibly, which is the whole design.
//!
//! # The Debye–Waller factor is the point of doing this here
//!
//! `σ_j²` is the mean-square RELATIVE displacement of absorber and scatterer
//! along the bond,
//!
//! ```text
//!   σ_j² = ⟨[(u_a − u_b)·R̂_ab]²⟩
//!        = Σ_m  ħ coth(ħω_m / 2k_BT) / (2ω_m) · e_{m}²,
//!   e_m   = Σ_α R̂_α ( L_{m,aα}/√m_a − L_{m,bα}/√m_b ),
//! ```
//!
//! a sum over the crate's OWN Eckart-projected normal modes
//! ([`crate::hessian::rigid_body::harmonic_modes`], the same machinery
//! `vibronic` uses for the Duschinsky transform). A standalone EXAFS code
//! has to take `σ²` from a fit or from an Einstein/correlated-Debye model
//! with a fitted frequency; here it comes from the analytic Hessian of the
//! same molecule, at a stated temperature, with no fitted parameter at all.
//! That is what this implementation can offer that an existing one cannot,
//! and it is gated against closed forms
//! ([`tests/xafs.rs`](../../tests/xafs.rs)): a diatomic's
//! `σ² = ħ coth(ħω/2k_BT)/(2μω)` exactly, its classical high-temperature
//! limit `k_BT/(μω²)`, its zero-point value at `T = 0`, and monotonicity in
//! `T`.
//!
//! In a PERIODIC cell the scatterer sits in a lattice image `n`, and the sum
//! runs over the phonons of the Brillouin zone,
//!
//! ```text
//!   σ_j² = (1/N_q) Σ_{q,ν}  ħ coth(ħω_{qν} / 2k_BT) / (2ω_{qν}) · |e_{qν}|²,
//!   e_{qν} = Σ_α R̂_α ( e_{qν,aα}/√m_a − e_{qν,bα} e^{2πi q·n}/√m_b ),
//! ```
//!
//! on the q grid of a Born–von Kármán torus ([`crystal_path_debye_waller`],
//! from [`crate::phonon::band::phonon_grid_report`]). The three rigid
//! translations at Γ move both atoms together and are left out exactly as in a
//! molecule. A finite torus closes on itself: it reports the displacement of
//! an image beyond half of its length as that of a nearer one, and it has no
//! acoustic wave longer than itself. The first is reported per path; both
//! vanish as the grid grows, so converge `σ²` in it. The path enumeration is
//! the image sum the lattice code already does.
//!
//! # Scattering amplitudes and phases: where every number comes from
//!
//! `|F(k)|` and `φ(k) = 2δ_ℓ(k) + arg f_eff(k)` come from a relativistic
//! atomic potential with a self-energy — exactly the core-level physics this
//! model does not have. They are therefore a REQUIRED INPUT with a MANDATORY
//! PROVENANCE STRING ([`ScatteringTable::provenance`]), carried on every
//! surface that reports a number built from them, under the same obligation
//! the CPCM-X constants carry. A table without a provenance line is REFUSED
//! at the file boundary; a run with no table at all is
//! [`missing_scattering_refusal`], a typed deferral naming what is missing.
//! Nothing in this module invents `F` or `φ`, and no default table ships.
//!
//! # What `χ(R)` is, and what it is NOT
//!
//! The R-space curve is the windowed Fourier transform
//!
//! ```text
//!   χ̃(R) = (1/√(2π)) ∫ kⁿ χ(k) W(k) e^{2ikR} dk
//! ```
//!
//! with `n` = [`ExafsOptions::k_weight`] and `W` a Hanning window whose
//! limits and taper are STATED in the file header. `R` is the transform
//! conjugate of `2k` and is NOT a bond length: the peak sits below the true
//! distance by the derivative of the phase `φ(k)`, which this module does not
//! remove. The magnitude is not a radial distribution function and carries no
//! absolute scale.

use crate::error::{GxtbError, Result};
use crate::hessian::atomic_mass;
use crate::hessian::rigid_body::{RigidBodyTreatment, harmonic_modes};
use crate::matrix::Matrix;
use crate::molecule::{BOHR_PER_ANGSTROM, Molecule};
use crate::phonon::band::PhononGridReport;

/// Å per bohr.
const ANGSTROM_PER_BOHR: f64 = 1.0 / BOHR_PER_ANGSTROM;

/// XANES, refused by name.
///
/// Returned by every XANES entry point on every surface. The message names
/// the absent core basis in the g-xTB parameterization. The explicit
/// localized 1s model for C, N and O lives in the nexafs module.
#[must_use]
pub fn xanes_refusal() -> GxtbError {
    GxtbError::NotImplemented {
        feature: "XANES (X-ray absorption near-edge structure). g-xTB is a VALENCE-ONLY \
                  model: it carries no core shells, so the 1s (or any core) initial state \
                  of a core-level transition does not exist in the basis, and neither does \
                  the absorption edge E0 that sets the energy origin. This is a MODEL \
                  LIMITATION, not unimplemented work — a curve produced here would be a \
                  spectrum of the valence manifold wearing the XANES name. For the separate \
                  localized 1s C, N and O K-edge model, use --nexafs. The EXAFS side \
                  IS available (`xafs::exafs_spectrum`), because it is dominated by the \
                  structure around the absorber rather than by the absorber's core state"
            .to_string(),
        stage: "a core basis for XANES (design §11g): a core basis, which the g-xTB parameterization does \
                not define"
            .to_string(),
    }
}

/// The missing atomic scattering data, refused by name.
#[must_use]
pub fn missing_scattering_refusal(element: u8) -> GxtbError {
    GxtbError::NotImplemented {
        feature: format!(
            "the EXAFS scattering amplitude |F(k)| and phase shift phi(k) of element Z={element}. \
             They come from a RELATIVISTIC ATOMIC POTENTIAL with a self-energy (the \
             central-atom phase 2*delta_l(k) plus the scatterer's arg f_eff(k)) — the same \
             core-level physics this valence-only model does not have. They are a REQUIRED \
             INPUT with a mandatory provenance string, not a default: shipping a table \
             whose origin cannot be stated would put numbers of unknown provenance under \
             this crate's name. Supply one with `ScatteringData::from_text`"
        ),
        stage: "relativistic scattering phase shifts (design §11g): relativistic atomic phase shifts, which g-xTB \
                does not compute"
            .to_string(),
    }
}

// ---------------------------------------------------------------------------
// The scattering input, and its provenance obligation
// ---------------------------------------------------------------------------

/// `|F(k)|` and `φ(k)` for ONE scattering element, on a `k` grid.
///
/// The convention is FEFF's: `|F(k)|` in Å, `φ(k)` in radians, `k` in Å⁻¹,
/// so that `N |F| / (k R²)` is dimensionless.
#[derive(Clone, Debug)]
pub struct ScatteringTable {
    /// Atomic number of the SCATTERER.
    pub element: u8,
    /// Where these numbers came from. MANDATORY and non-empty: it is echoed
    /// on every surface that reports a `χ(k)` built from them.
    pub provenance: String,
    /// `k` grid, Å⁻¹, strictly increasing.
    pub k: Vec<f64>,
    /// `|F(k)|`, Å.
    pub amplitude: Vec<f64>,
    /// Total phase `φ(k) = 2δ_ℓ(k) + arg f_eff(k)`, radians.
    pub phase: Vec<f64>,
}

impl ScatteringTable {
    /// Linear interpolation of `(|F|, φ)` at `k`; the endpoints are held
    /// rather than extrapolated, and the caller is told when that happened
    /// through [`ExafsSpectrum::k_outside_table`].
    fn at(&self, k: f64) -> (f64, f64, bool) {
        if k <= self.k[0] {
            return (self.amplitude[0], self.phase[0], k < self.k[0]);
        }
        let last = self.k.len() - 1;
        if k >= self.k[last] {
            return (self.amplitude[last], self.phase[last], k > self.k[last]);
        }
        let index = self
            .k
            .partition_point(|grid| *grid <= k)
            .saturating_sub(1)
            .min(last - 1);
        let (k0, k1) = (self.k[index], self.k[index + 1]);
        let t = (k - k0) / (k1 - k0);
        // The table specifies phases modulo 2 pi. Follow the shorter arc
        // between samples, as required for a continuously sampled phase.
        let step = self.phase[index + 1] - self.phase[index];
        let phase_step = step.sin().atan2(step.cos());
        (
            self.amplitude[index] + t * (self.amplitude[index + 1] - self.amplitude[index]),
            self.phase[index] + t * phase_step,
            false,
        )
    }
}

/// Scattering tables for every element a path can reach.
#[derive(Clone, Debug, Default)]
pub struct ScatteringData {
    tables: Vec<ScatteringTable>,
}

impl ScatteringData {
    /// Parse the self-describing text format:
    ///
    /// ```text
    /// # provenance: <where these numbers came from>
    /// # Z  k/Angstrom^-1  |F(k)|/Angstrom  phase/radians
    /// 8  0.50  1.234  -2.110
    /// 8  1.00  1.190  -1.980
    /// ```
    ///
    /// The `provenance` line is REQUIRED. A table without one is refused at
    /// the boundary rather than carried into a result that cannot say where
    /// its numbers came from.
    ///
    /// # Errors
    /// A missing, empty, or conflicting provenance declaration, a malformed
    /// row, fewer than two `k` points for an element, a non-increasing `k`
    /// grid, a nonfinite entry, or a negative scattering amplitude.
    pub fn from_text(text: &str) -> Result<Self> {
        let mut provenance: Option<String> = None;
        let mut rows: Vec<(u8, f64, f64, f64)> = Vec::new();
        for (number, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("# provenance:") {
                let value = rest.trim();
                if value.is_empty() {
                    return Err(GxtbError::InvalidInput(
                        "EXAFS scattering table: the `# provenance:` line is empty. It is \
                         mandatory and is echoed wherever a chi(k) built from this table is \
                         reported; a table that cannot say where its numbers came from is \
                         refused here rather than downstream"
                            .to_string(),
                    ));
                }
                if let Some(previous) = provenance.as_deref() {
                    if previous != value {
                        return Err(GxtbError::InvalidInput(format!(
                            "EXAFS scattering table line {}: conflicting provenance `{value}`; \
                             this file already declares `{previous}`",
                            number + 1
                        )));
                    }
                } else {
                    provenance = Some(value.to_string());
                }
                continue;
            }
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = trimmed.split_whitespace().collect();
            if fields.len() != 4 {
                return Err(GxtbError::InvalidInput(format!(
                    "EXAFS scattering table line {}: expected `Z k |F| phase`, got {} field(s)",
                    number + 1,
                    fields.len()
                )));
            }
            let parse = |index: usize, what: &str| -> Result<f64> {
                fields[index].parse::<f64>().map_err(|_| {
                    GxtbError::InvalidInput(format!(
                        "EXAFS scattering table line {}: {what} '{}' is not a number",
                        number + 1,
                        fields[index]
                    ))
                })
            };
            let element: u8 = fields[0].parse().map_err(|_| {
                GxtbError::InvalidInput(format!(
                    "EXAFS scattering table line {}: atomic number '{}' is not a small \
                     positive integer",
                    number + 1,
                    fields[0]
                ))
            })?;
            let (k, amplitude, phase) = (parse(1, "k")?, parse(2, "|F|")?, parse(3, "phase")?);
            if ![k, amplitude, phase].iter().all(|v| v.is_finite()) {
                return Err(GxtbError::InvalidInput(format!(
                    "EXAFS scattering table line {}: a non-finite entry",
                    number + 1
                )));
            }
            if amplitude < 0.0 {
                return Err(GxtbError::InvalidInput(format!(
                    "EXAFS scattering table line {}: |F(k)| must be nonnegative, got {amplitude}",
                    number + 1
                )));
            }
            rows.push((element, k, amplitude, phase));
        }
        let Some(provenance) = provenance else {
            return Err(GxtbError::InvalidInput(
                "EXAFS scattering table: no `# provenance: ...` line. |F(k)| and phi(k) come \
                 from a relativistic atomic potential this model does not have, so their \
                 origin is part of the data and is required — see design §11g"
                    .to_string(),
            ));
        };
        let mut tables: Vec<ScatteringTable> = Vec::new();
        for (element, k, amplitude, phase) in rows {
            match tables.iter_mut().find(|table| table.element == element) {
                Some(table) => {
                    if k <= *table.k.last().expect("non-empty") {
                        return Err(GxtbError::InvalidInput(format!(
                            "EXAFS scattering table: the k grid of Z={element} is not strictly \
                             increasing at k = {k}"
                        )));
                    }
                    table.k.push(k);
                    table.amplitude.push(amplitude);
                    table.phase.push(phase);
                }
                None => tables.push(ScatteringTable {
                    element,
                    provenance: provenance.clone(),
                    k: vec![k],
                    amplitude: vec![amplitude],
                    phase: vec![phase],
                }),
            }
        }
        if tables.is_empty() {
            return Err(GxtbError::InvalidInput(
                "EXAFS scattering table: no data rows".to_string(),
            ));
        }
        for table in &tables {
            if table.k.len() < 2 {
                return Err(GxtbError::InvalidInput(format!(
                    "EXAFS scattering table: Z={} has {} point(s); at least two are needed to \
                     interpolate",
                    table.element,
                    table.k.len()
                )));
            }
        }
        Ok(Self { tables })
    }

    /// Read [`Self::from_text`] from a file.
    ///
    /// # Errors
    /// Any I/O error, plus everything [`Self::from_text`] refuses.
    pub fn from_path(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|err| {
            GxtbError::InvalidInput(format!("EXAFS scattering table {}: {err}", path.display()))
        })?;
        Self::from_text(&text)
    }

    /// The table for one scatterer, or the typed refusal naming it.
    ///
    /// # Errors
    /// [`missing_scattering_refusal`] when no table covers `element`.
    pub fn table(&self, element: u8) -> Result<&ScatteringTable> {
        self.tables
            .iter()
            .find(|table| table.element == element)
            .ok_or_else(|| missing_scattering_refusal(element))
    }

    /// The provenance strings carried, de-duplicated — what every surface
    /// echoes beside the numbers.
    #[must_use]
    pub fn provenance(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for table in &self.tables {
            if !out.contains(&table.provenance) {
                out.push(table.provenance.clone());
            }
        }
        out
    }

    /// The elements covered.
    #[must_use]
    pub fn elements(&self) -> Vec<u8> {
        self.tables.iter().map(|table| table.element).collect()
    }
}

// ---------------------------------------------------------------------------
// Path enumeration
// ---------------------------------------------------------------------------

/// One single-scattering path `absorber → scatterer → absorber`.
#[derive(Clone, Debug)]
pub struct ScatteringPath {
    /// Absorber index.
    pub absorber: usize,
    /// Scatterer index in the home cell.
    pub scatterer: usize,
    /// Atomic number of the scatterer.
    pub element: u8,
    /// Lattice image of the scatterer (`[0, 0, 0]` for a molecule).
    pub image: [i32; 3],
    /// Half-path length `R` in Å (the absorber–scatterer distance).
    pub distance_angstrom: f64,
    /// How many equivalent paths were merged into this one.
    pub degeneracy: f64,
    /// `σ²` in Å², once [`path_debye_waller`] has filled it or a caller has
    /// supplied it. `None` means the path has no Debye–Waller factor yet and
    /// [`exafs_spectrum`] will refuse rather than assume `0`.
    pub sigma_squared_angstrom2: Option<f64>,
}

/// Every single-scattering path from `absorber` within `cutoff` Å, with
/// equivalent paths MERGED into a degeneracy.
///
/// Molecular and periodic: on a cell the scatterers are enumerated over the
/// lattice images the crate's own `pair_images` produces for that cutoff, so
/// the path set is the same image sum every other periodic pair term uses.
///
/// Paths are merged when their half-path lengths agree to
/// `merge_tolerance_angstrom` AND the scatterer element matches — never on
/// distance alone, because two different elements at the same radius are two
/// different paths with different `F(k)`.
///
/// # Errors
/// An absorber index outside the molecule; a non-positive cutoff or merge
/// tolerance; any lattice error.
pub fn enumerate_single_scattering_paths(
    molecule: &Molecule,
    absorber: usize,
    cutoff_angstrom: f64,
    merge_tolerance_angstrom: f64,
) -> Result<Vec<ScatteringPath>> {
    let paths = individual_scattering_paths(molecule, absorber, cutoff_angstrom)?;
    Ok(group_paths(&paths, merge_tolerance_angstrom)?.0)
}

/// Enumerate atom and lattice-image resolved paths in ascending distance order.
pub fn individual_scattering_paths(
    molecule: &Molecule,
    absorber: usize,
    cutoff_angstrom: f64,
) -> Result<Vec<ScatteringPath>> {
    if absorber >= molecule.len() {
        return Err(GxtbError::InvalidInput(format!(
            "EXAFS: absorber index {absorber} is outside the {}-atom molecule",
            molecule.len()
        )));
    }
    if !(cutoff_angstrom > 0.0) || !cutoff_angstrom.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "EXAFS: the path cutoff must be positive and finite, got {cutoff_angstrom}"
        )));
    }
    let cutoff_bohr = cutoff_angstrom * BOHR_PER_ANGSTROM;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    // ONE enumeration, not two: the translations and their integer labels
    // must come from the same call or a path could carry the label of a
    // different image.
    let images: Vec<([f64; 3], [i32; 3])> = match molecule.cell() {
        Some(lattice) => {
            crate::periodic::neighborlist::pair_images(lattice, &positions, cutoff_bohr)?
                .iter()
                .map(|image| (image.translation, image.n))
                .collect()
        }
        None => vec![([0.0; 3], [0, 0, 0])],
    };

    let origin = positions[absorber];
    let mut raw: Vec<ScatteringPath> = Vec::new();
    for (translation, index) in images.iter().map(|(t, n)| (t, n)) {
        for (scatterer, position) in positions.iter().enumerate() {
            if scatterer == absorber && *index == [0, 0, 0] {
                continue;
            }
            let delta = [
                position[0] + translation[0] - origin[0],
                position[1] + translation[1] - origin[1],
                position[2] + translation[2] - origin[2],
            ];
            let distance_bohr =
                (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            if distance_bohr <= 0.0 || distance_bohr > cutoff_bohr {
                continue;
            }
            raw.push(ScatteringPath {
                absorber,
                scatterer,
                element: molecule.atoms()[scatterer].atomic_number,
                image: *index,
                distance_angstrom: distance_bohr * ANGSTROM_PER_BOHR,
                degeneracy: 1.0,
                sigma_squared_angstrom2: None,
            });
        }
    }
    raw.sort_by(|a, b| {
        a.distance_angstrom
            .partial_cmp(&b.distance_angstrom)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.element.cmp(&b.element))
    });

    Ok(raw)
}

/// Group physical paths for coordination-shell reports and supplied shell widths.
/// Membership maps each original path to its shell without losing its identity.
fn group_paths(
    raw: &[ScatteringPath],
    tolerance: f64,
) -> Result<(Vec<ScatteringPath>, Vec<usize>)> {
    if !(tolerance >= 0.0) || !tolerance.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "EXAFS: the path merge tolerance must be non-negative and finite, got \
             {tolerance}"
        )));
    }
    let mut shells: Vec<ScatteringPath> = Vec::new();
    let mut membership = Vec::with_capacity(raw.len());
    for path in raw {
        let matched = shells.iter().position(|shell| {
            shell.element == path.element
                && (shell.distance_angstrom - path.distance_angstrom).abs() <= tolerance
        });
        let index = if let Some(i) = matched {
            let shell = &mut shells[i];
            let count = shell.degeneracy + 1.0;
            shell.distance_angstrom =
                (shell.distance_angstrom * shell.degeneracy + path.distance_angstrom) / count;
            shell.degeneracy = count;
            i
        } else {
            shells.push(path.clone());
            shells.len() - 1
        };
        membership.push(index);
    }
    Ok((shells, membership))
}

// ---------------------------------------------------------------------------
// The Debye-Waller factor, from the crate's own vibrations
// ---------------------------------------------------------------------------

/// What [`path_debye_waller`] did, beside the numbers.
#[derive(Clone, Debug)]
pub struct DebyeWallerReport {
    /// `σ²` in Å², one per path, in the order given.
    pub sigma_squared_angstrom2: Vec<f64>,
    /// The temperature used (K).
    pub temperature_kelvin: f64,
    /// Genuine vibrations that entered the sum.
    pub modes_used: usize,
    /// Every line a report printer emits, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that is a warning.
    pub warnings: Vec<String>,
}

/// `σ²` for every path, from the crate's own Hessian (module docs).
///
/// The sum runs over the ECKART-PROJECTED genuine vibrations: a rigid
/// translation moves absorber and scatterer together and contributes exactly
/// nothing to a RELATIVE displacement, so including the projected-away
/// directions would add pure numerical noise with a `1/ω → ∞` weight.
///
/// # Errors
/// A PERIODIC cell, whose `σ²` is a Brillouin-zone sum
/// ([`crystal_path_debye_waller`]); a negative temperature; an imaginary frequency among the genuine modes (the geometry is not a
/// minimum, so `⟨Q²⟩` is not defined); any dimension mismatch.
pub fn path_debye_waller(
    molecule: &Molecule,
    hessian: &Matrix,
    paths: &[ScatteringPath],
    temperature_kelvin: f64,
    minimum_frequency_cm: f64,
) -> Result<DebyeWallerReport> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "EXAFS Debye-Waller: a Gamma-point Hessian of one cell does not hold the \
             displacement of a lattice image; a periodic cell takes its phonons on a q grid"
                .to_string(),
        ));
    }
    check_temperature(temperature_kelvin)?;
    let nat = molecule.len();
    if paths.iter().any(|p| {
        p.degeneracy != 1.0
            || p.absorber >= nat
            || p.scatterer >= nat
            || p.absorber == p.scatterer
            || p.image != [0; 3]
    }) {
        return Err(GxtbError::InvalidInput("molecular displacement projections require individual atom pairs; use individual_scattering_paths".into()));
    }
    let modes = harmonic_modes(hessian, molecule, RigidBodyTreatment::Project)?;
    let mut log = crate::features::ReportLog::new();

    let mut inverse_sqrt_mass = Vec::with_capacity(3 * nat);
    for atom in molecule.atoms() {
        let value = 1.0 / atomic_mass(atom.atomic_number)?.sqrt();
        for _ in 0..3 {
            inverse_sqrt_mass.push(value);
        }
    }

    // The genuine vibrations above the floor, with their angular frequencies
    // in atomic units.
    let mut used: Vec<(f64, &Vec<f64>)> = Vec::new();
    let mut dropped_soft = 0usize;
    for index in 0..modes.frequencies_cm.len() {
        if modes.rigid_body[index] {
            continue;
        }
        let frequency = modes.frequencies_cm[index];
        if frequency < 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "EXAFS Debye-Waller: an IMAGINARY frequency ({frequency:.2} cm^-1) among the \
                 genuine vibrations. The geometry is not a minimum, so <Q^2> of that mode is \
                 not defined and a sigma^2 built on it would be meaningless"
            )));
        }
        if frequency <= minimum_frequency_cm {
            dropped_soft += 1;
            continue;
        }
        used.push((
            frequency / crate::anharmonic::vpt2::HARTREE_TO_CM,
            &modes.eigenvectors[index],
        ));
    }
    if used.is_empty() {
        return Err(GxtbError::InvalidInput(format!(
            "EXAFS Debye-Waller: no genuine vibration above {minimum_frequency_cm} cm^-1; \
             sigma^2 would be exactly zero, which is a statement about the filter and not \
             about the molecule"
        )));
    }
    if dropped_soft > 0 {
        log.warn(format!(
            "  WARNING: {dropped_soft} genuine mode(s) below {minimum_frequency_cm} cm^-1 were \
             EXCLUDED from sigma^2. A soft mode carries a LARGE mean-square displacement \
             (the weight goes as 1/omega), so this is not a small omission — it is a \
             deliberate floor, and lowering it will raise every sigma^2 reported here"
        ));
    }

    let kt = crate::scf::KT_PER_KELVIN * temperature_kelvin;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
    let mut sigma_squared_angstrom2 = Vec::with_capacity(paths.len());
    for path in paths {
        if path.image != [0, 0, 0] {
            return Err(GxtbError::InvalidInput(
                "EXAFS Debye-Waller: a path to a periodic image reached the molecular route"
                    .to_string(),
            ));
        }
        let (a, b) = (path.absorber, path.scatterer);
        let delta = [
            positions[b][0] - positions[a][0],
            positions[b][1] - positions[a][1],
            positions[b][2] - positions[a][2],
        ];
        let norm = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        if norm <= 0.0 {
            return Err(GxtbError::InvalidInput(
                "EXAFS Debye-Waller: a path of zero length".to_string(),
            ));
        }
        let unit = [delta[0] / norm, delta[1] / norm, delta[2] / norm];
        let mut sigma2_bohr2 = 0.0_f64;
        for (omega_au, vector) in &used {
            // e_m = R̂ · ( L_a/√m_a − L_b/√m_b ), in amu^{-1/2}.
            let mut projection = 0.0_f64;
            for axis in 0..3 {
                let ia = 3 * a + axis;
                let ib = 3 * b + axis;
                projection += unit[axis]
                    * (vector[ia] * inverse_sqrt_mass[ia] - vector[ib] * inverse_sqrt_mass[ib]);
            }
            sigma2_bohr2 += mean_square_amplitude(*omega_au, kt) * projection * projection;
        }
        sigma_squared_angstrom2.push(sigma2_bohr2 * ANGSTROM_PER_BOHR * ANGSTROM_PER_BOHR);
    }

    log.say(format!(
        "EXAFS Debye-Waller: sigma^2 from the crate's OWN analytic Hessian ({} genuine \
         vibration(s) above {minimum_frequency_cm} cm^-1) at T = {temperature_kelvin} K — no \
         fitted frequency, no correlated-Debye model, no fitted sigma^2",
        used.len()
    ));
    for (path, sigma2) in paths.iter().zip(&sigma_squared_angstrom2) {
        log.say(format!(
            "  R = {:.4} A  N = {:.0}  Z = {}  sigma^2 = {:.6e} A^2",
            path.distance_angstrom, path.degeneracy, path.element, sigma2
        ));
    }
    let (messages, warnings) = log.into_parts();
    Ok(DebyeWallerReport {
        sigma_squared_angstrom2,
        temperature_kelvin,
        modes_used: used.len(),
        messages,
        warnings,
    })
}

fn check_temperature(temperature_kelvin: f64) -> Result<()> {
    if !(temperature_kelvin >= 0.0) || !temperature_kelvin.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "EXAFS Debye-Waller: the temperature must be non-negative and finite, got \
             {temperature_kelvin} K"
        )));
    }
    Ok(())
}

/// `⟨Q²⟩ = coth(ħω/2kT)/(2 ω_au · amu/mₑ)` in amu·bohr², for `ω` and `kT` in
/// atomic units.
fn mean_square_amplitude(omega_au: f64, kt: f64) -> f64 {
    let occupation = if kt > 0.0 {
        // coth(x) via tanh, which saturates cleanly at large x.
        1.0 / (omega_au / (2.0 * kt)).tanh()
    } else {
        1.0
    };
    occupation / (2.0 * omega_au * crate::anharmonic::vpt2::AMU_TO_ELECTRON_MASS)
}

/// Whether an EXAFS request says where its `σ²` comes from, checked before
/// any SCF: a periodic cell needs the q grid of its phonons or supplied
/// values, and a q grid needs a cell and no supplied values.
///
/// # Errors
/// An incomplete or contradictory request; a zero in the grid.
pub fn check_phonon_grid(periodic: bool, supplied: bool, grid: Option<[usize; 3]>) -> Result<()> {
    let message = match grid {
        None if periodic && !supplied => {
            "a periodic cell needs a phonon q grid N1 N2 N3 (--exafs-qgrid, qgrid=) for its \
             sigma^2, a sum over the Brillouin zone that one Gamma-point Hessian does not hold; \
             or supply sigma^2 per path"
        }
        Some(_) if !periodic => "a phonon q grid needs a periodic cell",
        Some(_) if supplied => {
            "supplied sigma^2 values leave the phonon q grid nothing to compute; give one of them"
        }
        Some(grid) if grid.contains(&0) => "the phonon q grid entries must be at least 1",
        _ => return Ok(()),
    };
    Err(GxtbError::InvalidInput(format!("EXAFS: {message}")))
}

/// `σ²` for every path of a PERIODIC cell, from its phonons on the q grid of a
/// Born–von Kármán torus (module docs).
///
/// `phonons` is the [`crate::phonon::band::phonon_grid_report`] of the same
/// cell and geometry.
///
/// # Errors
/// A molecule; a report of another cell; merged paths; a negative temperature;
/// a path whose scatterer is the absorber itself on the torus; an imaginary
/// frequency (the structure is not a minimum, so `⟨Q²⟩` is not defined).
pub fn crystal_path_debye_waller(
    molecule: &Molecule,
    phonons: &PhononGridReport,
    paths: &[ScatteringPath],
    temperature_kelvin: f64,
    minimum_frequency_cm: f64,
) -> Result<DebyeWallerReport> {
    let invalid = |message: String| GxtbError::InvalidInput(format!("EXAFS Debye-Waller: {message}"));
    let Some(lattice) = molecule.cell() else {
        return Err(invalid("a molecule has no Brillouin zone; pass its Hessian".to_string()));
    };
    check_temperature(temperature_kelvin)?;
    let nat = molecule.len();
    let grid = phonons.replication;
    let consistent = phonons.q_points.len() == grid.iter().product::<usize>()
        && phonons.frequencies_cm.len() == phonons.q_points.len()
        && phonons.eigenvectors.len() == phonons.q_points.len()
        && phonons.eigenvectors.iter().zip(&phonons.frequencies_cm).all(|(vectors, omegas)| {
            vectors.len() == 3 * nat
                && omegas.len() == 3 * nat
                && vectors.iter().all(|vector| vector.len() == 3 * nat)
        });
    if !consistent {
        return Err(invalid(format!(
            "the phonon report does not hold every mode of a {nat}-atom cell on its q grid {grid:?}"
        )));
    }
    let mut folded = Vec::new();
    for path in paths {
        if path.degeneracy != 1.0 || path.absorber >= nat || path.scatterer >= nat {
            return Err(invalid(
                "displacement projections require individual atom pairs; use \
                 individual_scattering_paths"
                    .to_string(),
            ));
        }
        let on_torus = |axis: usize| path.image[axis].rem_euclid(grid[axis] as i32);
        if path.absorber == path.scatterer && (0..3).all(|axis| on_torus(axis) == 0) {
            return Err(invalid(format!(
                "the image {:?} of absorber {} is the absorber itself on the {grid:?} q grid, so \
                 their relative displacement cannot be resolved; use a larger grid",
                path.image,
                path.absorber + 1
            )));
        }
        if (0..3).any(|axis| 2 * path.image[axis].unsigned_abs() as usize > grid[axis]) {
            folded.push(path.distance_angstrom);
        }
    }

    let masses: Vec<f64> = molecule
        .atoms()
        .iter()
        .map(|atom| atomic_mass(atom.atomic_number))
        .collect::<Result<_>>()?;
    let mut log = crate::features::ReportLog::new();
    let mut used: Vec<(usize, usize, f64)> = Vec::new();
    let mut soft = 0usize;
    for (q, frequencies) in phonons.frequencies_cm.iter().enumerate() {
        let gamma = phonons.q_points[q].iter().all(|x| (x - x.round()).abs() < 1.0e-9);
        let rigid = if gamma {
            crate::phonon::thermo::gamma_acoustic_modes(&phonons.eigenvectors[q], &masses)?.0
        } else {
            Vec::new()
        };
        for (mode, &frequency) in frequencies.iter().enumerate() {
            if rigid.contains(&mode) {
                continue;
            }
            if !(frequency >= 0.0) {
                return Err(invalid(format!(
                    "an IMAGINARY phonon ({frequency:.2} cm^-1) at q = {:?}. The structure is not \
                     a minimum, so <Q^2> of that mode is not defined",
                    phonons.q_points[q]
                )));
            }
            if frequency <= minimum_frequency_cm {
                soft += 1;
                continue;
            }
            used.push((q, mode, frequency / crate::anharmonic::vpt2::HARTREE_TO_CM));
        }
    }
    if used.is_empty() {
        return Err(invalid(format!("no phonon above {minimum_frequency_cm} cm^-1")));
    }
    if soft > 0 {
        log.warn(format!(
            "  WARNING: {soft} phonon(s) below {minimum_frequency_cm} cm^-1 were EXCLUDED from \
             sigma^2. A soft mode carries a LARGE mean-square displacement (the weight goes as \
             1/omega); lowering the floor raises every sigma^2 reported here"
        ));
    }
    if let Some(nearest) = folded.iter().copied().reduce(f64::min) {
        log.warn(format!(
            "  WARNING: {} path(s) from R = {nearest:.4} A reach a lattice image beyond half of \
             the {grid:?} torus, which moves with a nearer image there, so their sigma^2 is a \
             lower estimate; use a larger q grid",
            folded.len()
        ));
    }

    let kt = crate::scf::KT_PER_KELVIN * temperature_kelvin;
    let weight = 1.0 / phonons.q_points.len() as f64;
    let mut sigma_squared_angstrom2 = Vec::with_capacity(paths.len());
    for path in paths {
        let (a, b) = (path.absorber, path.scatterer);
        let translation = lattice.translation(path.image);
        let delta: [f64; 3] = std::array::from_fn(|axis| {
            molecule.atoms()[b].position[axis] + translation[axis]
                - molecule.atoms()[a].position[axis]
        });
        let norm = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(norm > 0.0) {
            return Err(invalid("a path of zero length".to_string()));
        }
        let mut sigma2 = 0.0_f64;
        for &(q, mode, omega) in &used {
            let vector = &phonons.eigenvectors[q][mode];
            let along = |atom: usize| -> [f64; 2] {
                std::array::from_fn(|part| {
                    (0..3)
                        .map(|axis| delta[axis] / norm * vector[3 * atom + axis][part])
                        .sum::<f64>()
                        / masses[atom].sqrt()
                })
            };
            let phase = 2.0
                * std::f64::consts::PI
                * (0..3)
                    .map(|axis| phonons.q_points[q][axis] * f64::from(path.image[axis]))
                    .sum::<f64>();
            let (sin, cos) = phase.sin_cos();
            let (home, image) = (along(a), along(b));
            let real = home[0] - (image[0] * cos - image[1] * sin);
            let imaginary = home[1] - (image[0] * sin + image[1] * cos);
            sigma2 += weight
                * mean_square_amplitude(omega, kt)
                * (real * real + imaginary * imaginary);
        }
        sigma_squared_angstrom2.push(sigma2 * ANGSTROM_PER_BOHR * ANGSTROM_PER_BOHR);
    }
    log.say(format!(
        "EXAFS Debye-Waller: sigma^2 from the crate's OWN phonons ({} modes above \
         {minimum_frequency_cm} cm^-1 on the {grid:?} q grid) at T = {temperature_kelvin} K — no \
         fitted frequency, no correlated-Debye model, no fitted sigma^2",
        used.len()
    ));
    for (path, sigma2) in paths.iter().zip(&sigma_squared_angstrom2) {
        log.say(format!(
            "  R = {:.4} A  image {:?}  Z = {}  sigma^2 = {:.6e} A^2",
            path.distance_angstrom, path.image, path.element, sigma2
        ));
    }
    if !phonons.converged {
        log.warn(
            "  WARNING: the supercell Hessian behind these phonons carries an unconverged \
             response solve; every sigma^2 inherits that verdict"
                .to_string(),
        );
    }
    let (messages, warnings) = log.into_parts();
    Ok(DebyeWallerReport {
        sigma_squared_angstrom2,
        temperature_kelvin,
        modes_used: used.len(),
        messages,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// chi(k), the R-space transform and the spectrum file
// ---------------------------------------------------------------------------

/// Where a path's `σ²` came from — reported, because a fitted `σ²` and a
/// computed one are different claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebyeWallerSource {
    /// From the crate's own analytic Hessian at a stated temperature.
    Vibrational,
    /// From the crate's own phonons of a periodic cell at a stated
    /// temperature.
    Phonons,
    /// Supplied by the caller, one value for every path.
    Supplied,
}

impl DebyeWallerSource {
    /// A one-line description for reports.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Vibrational => {
                "the crate's OWN normal modes (analytic Hessian, stated temperature, no \
                 fitted parameter)"
            }
            Self::Phonons => {
                "the crate's OWN phonons on a q grid (analytic supercell Hessian, stated \
                 temperature, no fitted parameter)"
            }
            Self::Supplied => "SUPPLIED by the caller (not computed here)",
        }
    }
}

/// Options of an EXAFS evaluation. Every one of `s02`, `mean_free_path` and
/// the `k` window is a REQUIRED input with no default that could pass for a
/// physical choice.
#[derive(Clone, Debug)]
pub struct ExafsOptions {
    /// The absorber, 0-based.
    pub absorber: usize,
    /// Amplitude reduction factor `S₀²`. An INPUT: it is a many-body
    /// (intrinsic loss) factor this model does not compute.
    pub s02: f64,
    /// Photoelectron mean free path `λ` in Å. An INPUT, never modelled: it
    /// is an inelastic loss length, not a ground-state property.
    pub mean_free_path_angstrom: f64,
    /// Longest half-path length kept, Å.
    pub path_cutoff_angstrom: f64,
    /// Distance tolerance for assigning supplied shell variances to paths of
    /// the same element, in Å.
    pub path_merge_tolerance_angstrom: f64,
    /// `k` grid, Å⁻¹.
    pub k_min: f64,
    /// `k` grid, Å⁻¹.
    pub k_max: f64,
    /// `k` step, Å⁻¹.
    pub k_step: f64,
    /// `kⁿ` weighting of the transform.
    pub k_weight: u32,
    /// Hanning taper width at each end of the `k` window, Å⁻¹.
    pub window_taper: f64,
    /// Largest `R` reported, Å.
    pub r_max_angstrom: f64,
    /// `R` step, Å.
    pub r_step_angstrom: f64,
    /// Temperature for the vibrational `σ²` (K).
    pub temperature_kelvin: f64,
    /// Modes below this are excluded from `σ²` (cm⁻¹); the exclusion is
    /// warned about, because a soft mode carries a large displacement.
    pub minimum_frequency_cm: f64,
    /// `σ²` per path in Å², supplied by the caller. `None` computes it from
    /// the vibrations.
    pub sigma_squared_angstrom2: Option<Vec<f64>>,
}

impl Default for ExafsOptions {
    fn default() -> Self {
        Self {
            absorber: 0,
            // Deliberately NOT physical defaults: `exafs_spectrum` refuses a
            // non-positive `s02` or mean free path, so a caller that forgot
            // them is told, not silently given someone's habit.
            s02: 0.0,
            mean_free_path_angstrom: 0.0,
            path_cutoff_angstrom: 6.0,
            path_merge_tolerance_angstrom: 0.02,
            k_min: 3.0,
            k_max: 12.0,
            k_step: 0.05,
            k_weight: 2,
            window_taper: 1.0,
            r_max_angstrom: 6.0,
            r_step_angstrom: 0.02,
            temperature_kelvin: 300.0,
            minimum_frequency_cm: 50.0,
            sigma_squared_angstrom2: None,
        }
    }
}

/// An EXAFS spectrum in `k` and `R` space.
#[derive(Clone, Debug)]
pub struct ExafsSpectrum {
    /// The paths that entered, with their `σ²` filled in.
    pub paths: Vec<ScatteringPath>,
    /// Where `σ²` came from.
    pub debye_waller_source: DebyeWallerSource,
    /// `k` grid, Å⁻¹.
    pub k: Vec<f64>,
    /// `χ(k)`, dimensionless.
    pub chi: Vec<f64>,
    /// The Hanning window on the same grid.
    pub window: Vec<f64>,
    /// `R` grid, Å.
    pub r: Vec<f64>,
    /// `|χ̃(R)|`.
    pub chi_r_magnitude: Vec<f64>,
    /// `Re χ̃(R)`.
    pub chi_r_real: Vec<f64>,
    /// `Im χ̃(R)`.
    pub chi_r_imaginary: Vec<f64>,
    /// `true` when the `k` grid ran outside a scattering table and the
    /// endpoint value was HELD rather than extrapolated.
    pub k_outside_table: bool,
    /// The provenance strings of every scattering table used — echoed on
    /// every surface, and written into the spectrum header.
    pub scattering_provenance: Vec<String>,
    /// Every line a report printer emits, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that is a warning.
    pub warnings: Vec<String>,
}

/// The Hanning window used by the transform, stated rather than implied.
fn hanning(k: f64, k_min: f64, k_max: f64, taper: f64) -> f64 {
    if k < k_min || k > k_max {
        return 0.0;
    }
    if taper <= 0.0 {
        return 1.0;
    }
    let rise = |x: f64| 0.5 * (1.0 - (std::f64::consts::PI * x).cos());
    if k < k_min + taper {
        return rise((k - k_min) / taper);
    }
    if k > k_max - taper {
        return rise((k_max - k) / taper);
    }
    1.0
}

/// A regular EXAFS grid including a terminal step resolved to rounding.
fn exafs_axis(start: f64, end: f64, step: f64, axis: &str) -> Result<Vec<f64>> {
    let intervals = (end - start) / step;
    let closest = intervals.round();
    let tolerance = 4.0 * f64::EPSILON * intervals.abs().max(1.0);
    let endpoint_on_grid = closest >= 1.0 && (intervals - closest).abs() <= tolerance;
    let last = if endpoint_on_grid { closest } else { intervals.floor() };
    if !last.is_finite() || last >= 2.0_f64.powi(53) {
        return Err(GxtbError::InvalidInput(format!(
            "EXAFS: the {axis} grid has more points than can be indexed exactly"
        )));
    }
    let count = (last as usize).checked_add(1).ok_or_else(|| {
        GxtbError::InvalidInput(format!("EXAFS: the {axis} grid has too many points"))
    })?;
    let mut grid = Vec::new();
    grid.try_reserve_exact(count).map_err(|_| {
        GxtbError::InvalidInput(format!("EXAFS: the {axis} grid cannot be allocated"))
    })?;
    for index in 0..count {
        let coordinate = if endpoint_on_grid && index + 1 == count {
            end
        } else {
            start + step * index as f64
        };
        if grid.last().is_some_and(|&previous| coordinate <= previous) {
            return Err(GxtbError::InvalidInput(format!(
                "EXAFS: the {axis} step is too small to give distinct grid coordinates"
            )));
        }
        grid.push(coordinate);
    }
    Ok(grid)
}

/// `χ(k)` and its windowed transform (module docs).
///
/// `hessian` is used only when `options.sigma_squared_angstrom2` is `None`;
/// pass the analytic Hessian of the same geometry. A periodic cell takes its
/// phonons through [`exafs_spectrum_from`].
///
/// # Errors
/// A non-positive `S₀²`, mean free path, `k` step, `R` step or window; an
/// empty `k` range; a supplied `σ²` list of the wrong length; a negative
/// supplied `σ²`; a missing scattering table (by element, named); everything
/// the path enumeration and the Debye–Waller route refuse.
pub fn exafs_spectrum(
    molecule: &Molecule,
    hessian: Option<&Matrix>,
    scattering: &ScatteringData,
    options: &ExafsOptions,
) -> Result<ExafsSpectrum> {
    exafs_spectrum_from(molecule, hessian.map(Vibrations::Hessian), scattering, options)
}

/// The vibrations behind a computed `σ²`.
#[derive(Clone, Copy, Debug)]
pub enum Vibrations<'a> {
    /// The analytic Hessian of a molecule.
    Hessian(&'a Matrix),
    /// The phonons of a periodic cell on a q grid.
    Phonons(&'a PhononGridReport),
}

/// [`exafs_spectrum`] with the vibrations of a molecule or of a periodic cell.
///
/// # Errors
/// As [`exafs_spectrum`], with [`crystal_path_debye_waller`]'s for phonons.
pub fn exafs_spectrum_from(
    molecule: &Molecule,
    vibrations: Option<Vibrations<'_>>,
    scattering: &ScatteringData,
    options: &ExafsOptions,
) -> Result<ExafsSpectrum> {
    // ---- every input validated BEFORE any work ---------------------------
    for (name, value) in [
        ("s02", options.s02),
        ("the mean free path", options.mean_free_path_angstrom),
        ("the k step", options.k_step),
        ("the R step", options.r_step_angstrom),
        ("the R maximum", options.r_max_angstrom),
    ] {
        if !(value > 0.0) || !value.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "EXAFS: {name} must be positive and finite, got {value}. S0^2 and the mean \
                 free path are INPUTS this model does not compute, and they have no default \
                 that could pass for a physical choice"
            )));
        }
    }
    if !(options.k_max > options.k_min) || !options.k_min.is_finite() || !options.k_max.is_finite()
    {
        return Err(GxtbError::InvalidInput(format!(
            "EXAFS: the k window must satisfy 0 <= k_min < k_max, got [{}, {}]",
            options.k_min, options.k_max
        )));
    }
    if options.k_min < 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "EXAFS: k_min must be non-negative, got {}",
            options.k_min
        )));
    }
    if !(options.window_taper >= 0.0) || !options.window_taper.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "EXAFS: the window taper must be non-negative and finite, got {}",
            options.window_taper
        )));
    }
    if 2.0 * options.window_taper > options.k_max - options.k_min {
        return Err(GxtbError::InvalidInput(format!(
            "EXAFS: the Hanning taper {} A^-1 is wider than half the k window [{}, {}]; the \
             window would never reach 1 and the transform's amplitude would be set by the \
             taper rather than by the data",
            options.window_taper, options.k_min, options.k_max
        )));
    }
    let mut log = crate::features::ReportLog::new();

    // ---- paths -----------------------------------------------------------
    let mut paths =
        individual_scattering_paths(molecule, options.absorber, options.path_cutoff_angstrom)?;
    let (shells, membership) = group_paths(&paths, options.path_merge_tolerance_angstrom)?;
    if paths.is_empty() {
        return Err(GxtbError::InvalidInput(format!(
            "EXAFS: no scatterer within {} A of absorber {}; chi(k) would be identically \
             zero, which is a statement about the cutoff and not about the structure",
            options.path_cutoff_angstrom, options.absorber
        )));
    }

    // ---- sigma^2 ---------------------------------------------------------
    let source = match &options.sigma_squared_angstrom2 {
        Some(supplied) => {
            if supplied.len() != paths.len() && supplied.len() != shells.len() {
                return Err(GxtbError::DimensionMismatch {
                    context: "EXAFS supplied sigma^2".to_string(),
                    expected: format!(
                        "{} individual paths or {} coordination shells",
                        paths.len(),
                        shells.len()
                    ),
                    actual: format!("{} value(s)", supplied.len()),
                });
            }
            let per_path = supplied.len() == paths.len();
            for (index, path) in paths.iter_mut().enumerate() {
                let value = &supplied[if per_path { index } else { membership[index] }];
                if !(*value >= 0.0) || !value.is_finite() {
                    return Err(GxtbError::InvalidInput(format!(
                        "EXAFS: a supplied sigma^2 must be non-negative and finite, got {value}"
                    )));
                }
                path.sigma_squared_angstrom2 = Some(*value);
            }
            DebyeWallerSource::Supplied
        }
        None => {
            let vibrations = vibrations.ok_or_else(|| {
                GxtbError::InvalidInput(
                    "EXAFS: no sigma^2 was supplied and no Hessian or phonons were given, so the \
                     Debye-Waller factor has nowhere to come from. It is NOT defaulted to \
                     zero: sigma^2 = 0 is a real physical claim (a rigid lattice at T = 0) \
                     and would silently raise every shell amplitude"
                        .to_string(),
                )
            })?;
            let (temperature, floor) = (options.temperature_kelvin, options.minimum_frequency_cm);
            let (report, source) = match vibrations {
                Vibrations::Hessian(hessian) => (
                    path_debye_waller(molecule, hessian, &paths, temperature, floor)?,
                    DebyeWallerSource::Vibrational,
                ),
                Vibrations::Phonons(phonons) => (
                    crystal_path_debye_waller(molecule, phonons, &paths, temperature, floor)?,
                    DebyeWallerSource::Phonons,
                ),
            };
            for line in &report.messages {
                if report.warnings.contains(line) {
                    log.warn(line.clone());
                } else {
                    log.say(line.clone());
                }
            }
            for (path, value) in paths.iter_mut().zip(&report.sigma_squared_angstrom2) {
                path.sigma_squared_angstrom2 = Some(*value);
            }
            source
        }
    };

    // ---- the scattering tables, by element, refusing by name -------------
    for path in &paths {
        scattering.table(path.element)?;
    }

    // ---- chi(k) ----------------------------------------------------------
    let k = exafs_axis(options.k_min, options.k_max, options.k_step, "k")?;
    let mut chi = Vec::with_capacity(k.len());
    let mut window = Vec::with_capacity(k.len());
    let mut k_outside_table = false;
    for &value in &k {
        let mut total = 0.0_f64;
        for path in &paths {
            let table = scattering.table(path.element)?;
            let (amplitude, phase, outside) = table.at(value);
            k_outside_table = k_outside_table || outside;
            let r = path.distance_angstrom;
            let sigma2 = path
                .sigma_squared_angstrom2
                .expect("every path carries a sigma^2 by construction");
            // k = 0 has no photoelectron and the 1/k is a coordinate
            // singularity, not a physical divergence: the grid simply does
            // not start there, and a k_min of exactly 0 contributes nothing.
            if value <= 0.0 {
                continue;
            }
            total += options.s02 * path.degeneracy * amplitude / (value * r * r)
                * (-2.0 * sigma2 * value * value).exp()
                * (-2.0 * r / options.mean_free_path_angstrom).exp()
                * (2.0 * value * r + phase).sin();
        }
        window.push(hanning(
            value,
            options.k_min,
            options.k_max,
            options.window_taper,
        ));
        chi.push(total);
    }

    // ---- the windowed transform -----------------------------------------
    let r = exafs_axis(0.0, options.r_max_angstrom, options.r_step_angstrom, "R")?;
    let mut chi_r_real = Vec::with_capacity(r.len());
    let mut chi_r_imaginary = Vec::with_capacity(r.len());
    let mut chi_r_magnitude = Vec::with_capacity(r.len());
    let weight: Vec<f64> = k
        .iter()
        .zip(&chi)
        .zip(&window)
        .map(|((value, amplitude), w)| value.powi(options.k_weight as i32) * amplitude * w)
        .collect();
    let prefactor = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    for &radius in &r {
        let mut real = 0.0_f64;
        let mut imaginary = 0.0_f64;
        for i in 1..k.len() {
            let (s0, c0) = (2.0 * k[i - 1] * radius).sin_cos();
            let (s1, c1) = (2.0 * k[i] * radius).sin_cos();
            let half_width = (k[i] - k[i - 1]) * 0.5;
            real += half_width * (weight[i - 1] * c0 + weight[i] * c1);
            imaginary += half_width * (weight[i - 1] * s0 + weight[i] * s1);
        }
        real *= prefactor;
        imaginary *= prefactor;
        chi_r_magnitude.push((real * real + imaginary * imaginary).sqrt());
        chi_r_real.push(real);
        chi_r_imaginary.push(imaginary);
    }

    // ---- narration -------------------------------------------------------
    let provenance = scattering.provenance();
    log.say(format!(
        "EXAFS: {} individual single-scattering path(s) from absorber {} within {} A; S0^2 = {}, \
         mean free path = {} A (both INPUTS, not computed here)",
        paths.len(),
        options.absorber,
        options.path_cutoff_angstrom,
        options.s02,
        options.mean_free_path_angstrom
    ));
    log.say(format!("  sigma^2 source      = {}", source.label()));
    log.say(format!(
        "  k window            = [{}, {}] A^-1, step {}, Hanning taper {} A^-1, k^{} weighting",
        options.k_min, options.k_max, options.k_step, options.window_taper, options.k_weight
    ));
    for line in &provenance {
        log.say(format!("  scattering data     = {line}"));
    }
    if k_outside_table {
        log.warn(
            "  WARNING: the k grid ran outside the supplied scattering table and the \
             ENDPOINT value was held. |F(k)| and phi(k) were not extrapolated — an \
             extrapolated phase is the fastest way to move a shell in R space — but the \
             held region is not data either; narrow the k window or widen the table"
                .to_string(),
        );
    }
    log.say(
        "  R is the transform conjugate of 2k and is NOT a bond length: the peak sits below \
         the true distance by dphi/dk, which is not removed here."
            .to_string(),
    );
    let (messages, warnings) = log.into_parts();
    Ok(ExafsSpectrum {
        paths,
        debye_waller_source: source,
        k,
        chi,
        window,
        r,
        chi_r_magnitude,
        chi_r_real,
        chi_r_imaginary,
        k_outside_table,
        scattering_provenance: provenance,
        messages,
        warnings,
    })
}

impl ExafsSpectrum {
    /// The self-describing spectrum file, in the house style of
    /// `--ir-spectrum` / `--nmr-spectrum`: a header that says what each axis
    /// is, what the transform window was, where every input came from, and
    /// what the intensity is NOT — then the path table, then `χ(k)`, then
    /// `χ̃(R)`.
    ///
    /// # Errors
    /// None today; the signature returns `Result` so a future format change
    /// can refuse rather than truncate.
    pub fn export_text(&self, options: &ExafsOptions) -> Result<String> {
        let mut out = String::new();
        out.push_str("# g-xTB EXAFS chi(k) and its windowed Fourier transform\n");
        out.push_str(
            "# NOTE: g-xTB is VALENCE-ONLY and has no core shells, so there is no absorption \
             edge E0 and no mu(E) here; this file is in k space by necessity, not by choice. \
             XANES is a typed refusal in this crate, never a curve.\n",
        );
        out.push_str(&format!(
            "# absorber: atom {} (0-based); {} individual single-scattering path(s) within {} A\n",
            options.absorber,
            self.paths.len(),
            options.path_cutoff_angstrom
        ));
        out.push_str(&format!(
            "# S0^2 = {} and mean free path = {} A are INPUTS, not computed by this model\n",
            options.s02, options.mean_free_path_angstrom
        ));
        out.push_str(&format!(
            "# sigma^2 source: {}\n",
            self.debye_waller_source.label()
        ));
        if self.debye_waller_source == DebyeWallerSource::Vibrational {
            out.push_str(&format!(
                "# sigma^2 temperature: {} K; modes below {} cm^-1 excluded\n",
                options.temperature_kelvin, options.minimum_frequency_cm
            ));
        }
        for line in &self.scattering_provenance {
            out.push_str(&format!("# scattering |F(k)|, phi(k) provenance: {line}\n"));
        }
        out.push_str(&format!(
            "# k window: [{}, {}] A^-1, step {}, Hanning taper {} A^-1; transform weight k^{}\n",
            options.k_min, options.k_max, options.k_step, options.window_taper, options.k_weight
        ));
        out.push_str(
            "# chi(k) IS the dimensionless single-scattering EXAFS function; it is NOT an \
             absorption coefficient and carries no absolute scale\n",
        );
        out.push_str(
            "# |chi(R)| is the magnitude of the windowed transform; R is conjugate to 2k and \
             is NOT a bond length (the peak sits below it by dphi/dk, not removed here), and \
             the curve is NOT a radial distribution function\n",
        );
        if self.k_outside_table {
            out.push_str(
                "# WARNING: the k grid ran outside the scattering table; the endpoint value \
                 was HELD, not extrapolated\n",
            );
        }
        out.push_str("# paths: index  R/A  N  Z  sigma^2/A^2  image\n");
        for (index, path) in self.paths.iter().enumerate() {
            out.push_str(&format!(
                "# path {} {:.6} {:.1} {} {:.8e} [{} {} {}]\n",
                index + 1,
                path.distance_angstrom,
                path.degeneracy,
                path.element,
                path.sigma_squared_angstrom2.unwrap_or(f64::NAN),
                path.image[0],
                path.image[1],
                path.image[2]
            ));
        }
        out.push_str("# chi columns: k/A^-1  chi(k)  window\n");
        for ((value, amplitude), w) in self.k.iter().zip(&self.chi).zip(&self.window) {
            out.push_str(&format!("chi {value:.4} {amplitude:.8e} {w:.6}\n"));
        }
        out.push_str("# ft columns: R/A  |chi(R)|  Re chi(R)  Im chi(R)\n");
        for (((radius, magnitude), real), imaginary) in self
            .r
            .iter()
            .zip(&self.chi_r_magnitude)
            .zip(&self.chi_r_real)
            .zip(&self.chi_r_imaginary)
        {
            out.push_str(&format!(
                "ft {radius:.4} {magnitude:.8e} {real:.8e} {imaginary:.8e}\n"
            ));
        }
        Ok(out)
    }
}
