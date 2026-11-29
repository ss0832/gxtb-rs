// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `[experimental]` The [CPCM-X](https://doi.org/10.1021/acs.jpca.3c04382) **restoring free energy** — the COSMO-RS half of
//! CPCM-X that this crate shipped without.
//!
//! # Provenance — the constants came from another method
//!
//! Transcribed from [grimme-lab/CPCM-X v1.1.0](https://github.com/grimme-lab/CPCM-X/blob/v1.1.0/src/cpcmx/crs.f90) (`reference/cpcmx`,
//! LGPL-3.0-or-later, absorbed into this GPL-3.0-or-later work by the same
//! route the ALPB tables were taken from xtb): `src/cpcmx/crs.f90`
//! (`E_dd`, `iterate_solvent`, `compute_solvent`, `compute_solute`,
//! `calcgas`, `state_correction`) and `src/cpcmx/bonding.f90`
//! (`det_bonds`, `hb_grouping`, `det_rings`).
//!
//! **There is no parameter set fitted to this crate.** Two sets ship, and
//! NEITHER was fitted to g-xTB Mulliken charges on this crate's SWIG cavity:
//!
//! * `xtb` — `reference/cpcmx/src/cpcmx/internaldb.f90`'s `xtb_water` /
//!   `xtb_other`, byte-identical to `DB/xtb/crs.param_h2o` / `crs.param_ot`,
//!   fitted to **GFN2-xTB**. `load_param`
//!   (`reference/cpcmx/src/cpcmx/initialize.f90:322`) carries this set for the
//!   method `"xtb"` alone and makes every other method a `fatal_error("No
//!   internal parameter files for …")`.
//! * `gtb` — `reference/cpcmx/DB/gtb/crs.param_h2o` / `crs.param_ot`, the
//!   DEFAULT here. These files exist (the brief for this work said they did
//!   not) but "gtb" does not mean g-xTB alone: `qc_calc.f90:134-360` runs the
//!   standalone `gtb` program only for a P-gTB guess density and then runs
//!   **TURBOMOLE `ridft`** — `functional libxc 117` plus `add 1 130`, vDZP
//!   basis, RI-J, `gridsize 1` — for exactly **two SCF iterations**
//!   (`$scfiterlimit 2`, `$scfdiis maxiter=0`), with the energy 2-point
//!   extrapolated as `E₂ + (E₂ − E₁)·scale`, and takes the COSMO surface from
//!   that. The `gtb` constants are therefore fitted to a hybrid-DFT COSMO
//!   surface seeded by g-xTB, which is CLOSER to this crate than the GFN2 set
//!   but still not this crate.
//!
//! The solvent σ-surfaces shipped under `data/parameters/solvation/cosmors/`
//! are the `DB/gtb` ones, chosen for the same reason — they are the surfaces
//! the `gtb` constants were fitted against, so constants and surfaces at least
//! agree with each other. **That is a SEPARATE provenance from the constants
//! and is reported separately** by [`CosmoRsReport::provenance`].
//!
//! Mark every number that leaves this module `[experimental]`. The refit route
//! is open: [`crate::param_fit`] differentiates a dataset loss with respect to
//! arbitrary TSV entries, and the ten constants of [`CosmoRsParameters`] are a
//! TSV (`data/parameters/solvation/cosmors/crs_*.tsv`). See
//! `docs/solvation.md` for the procedure.
//!
//! # What the model is
//!
//! CPCM-X is a COSMO calculation at `ε = ∞` (an ideal conductor) plus a
//! restoring free energy that converts the conductor into a real solvent. The
//! restoring term is a segment-wise COSMO-RS:
//!
//! ```text
//!   E_dd(1,2) = c_hb·max(0, σ_ac − σ_hb)·min(0, σ_do + σ_hb)          (H bond)
//!             + (α'/2)(σ₁+σ₂)[(σ₁+σ₂) + f_corr(σ₁ᵀ+σ₂ᵀ)]             (misfit)
//!   β         = R·T/a_eff
//!   μ(j)      = −ln[ Σ_i A_i exp(−E_dd(i,j)/β + μ(i)) / Σ_i A_i ]     (solvent, SC)
//!   μ_sol(j)  = −ln[ Σ_i A_i exp(−E_dd(j,i)/β + μ(i)) / Σ_i A_i ]     (solute, one pass)
//!   Δμ        = β Σ_j A_j μ_sol(j) − λ R T ln Σ_i A_i
//!   ΔG_res    = (Δμ + ω N_ear)/627.509                                 (Eh)
//! ```
//!
//! with the solvent potential `μ` solved self-consistently and the solute's
//! evaluated once on the converged solvent — `crs.f90:105-250`.
//!
//! **The σ-PROFILE (the 51-bin histogram) is not in this path.** That is the
//! reference's own structure, not a shortcut: `cpxcalc.f90:216`
//! (`calculate_cpcmx`) calls the segment-wise routines above, and
//! `calc_sigma`/`split_sigma` feed only the printed diagnostics and the SAC
//! models, all of which are `fatal_error("… not implemented yet")` in v1.1.0.
//! The profiles are still built and reported here (see
//! [`crate::solvation::sigma_profile`]) because they are what a COSMO-RS user
//! reads, and their two conservation identities are hard gates.
//!
//! # Units
//!
//! Internally: Ångström, Å², e/Å², kcal/mol — the reference's units, because
//! the constants were fitted in them. The public report is in Hartree.
//!
//! # Derivatives
//!
//! **Energy only.** `geometry_gradient` is a typed
//! [`GxtbError::NotImplemented`]: `μ` is the solution of a fixed-point problem
//! whose analytic `dμ/dR` needs the derivative of the whole `E_dd` matrix
//! through the σ-averaging AND `dσ/dR` of the conductor-limit cavity charges,
//! and this crate does not ship finite differences into production values. The
//! term is therefore reported as a free-energy CORRECTION and is deliberately
//! not added to the SCF energy, so no force is ever inconsistent with an
//! energy that contains it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::{GxtbError, Result};
use crate::jet::Jet;
use crate::jet::scalar::{LhsOps, Scalar};
use crate::jet::seed::{Direction, seed};
use crate::solvation::sigma_profile::{
    HydrogenBondGroup, PROFILE_BINS, Segment, SurfaceSegments, averaged_densities_with,
    physical_sigma, segment_hydrogen_bond_groups, split_physical_sigma,
};

/// Hartree → kcal/mol (`reference/cpcmx/src/cpcmx/globals.f90:23`, `autokcal`).
/// Transcribed, not taken from this crate's own constant: the parameters were
/// fitted with THIS value.
pub const HARTREE_TO_KCAL: f64 = 627.509;
/// Gas constant in J/(mol·K) (`globals.f90:23`, `R`).
pub const GAS_CONSTANT_J: f64 = 8.314;
/// Joule → kcal (`globals.f90:23`, `jtokcal`).
pub const JOULE_TO_KCAL: f64 = 0.000239006;
/// Default temperature (`cpxcalc.f90:163`).
pub const DEFAULT_TEMPERATURE: f64 = 298.15;
/// Default self-consistency tolerance in kcal/mol (`app/main.f90:217`,
/// `conv_crit=0.0001`). The residual is compared in Hartree, i.e. against
/// `conv_crit/autokcal` (`crs.f90:238`).
pub const DEFAULT_CONVERGENCE: f64 = 1.0e-4;
/// Default iteration cap (`app/main.f90:217`, `max_cycle=500`).
pub const DEFAULT_MAX_CYCLES: usize = 500;
/// Mixing damping, the reference's `mixer_damping` (`crs.f90:224`).
///
/// The value is not arbitrary. Writing the map in `x = exp(mu)` gives
/// `x_j (Sum_i A_i w_ij x_i) = A`, whose Jacobian has `x` itself as an
/// eigenvector with eigenvalue exactly `-1` (the reference's own SAC routines
/// meet the same mode and kill it with a hard `(new + old)/2`,
/// `sac.f90:207`). Any damping in `(0, 1)` contracts that mode; 0.4 is kept
/// because it is what the reference uses.
const MIXING_DAMPING: f64 = 0.4;
/// Covalent-radius scaling of the bond predicate (`bonding.f90:57`).
const BOND_SCALE: f64 = 1.15;
/// Recursion cut of the ring search (`bonding.f90:214`).
const RING_DEPTH_CUT: usize = 11;

/// Covalent radii in Å, `reference/cpcmx/src/cpcmx/initialize.f90:256`
/// (`setup_cov`), indexed by `Z − 1`. The reference's dictionary stops at
/// titanium and a heavier element is a lookup miss there; here it is a typed
/// refusal instead of a silent zero.
const COVALENT_RADII: [f64; 22] = [
    0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05,
    1.02, 1.06, 2.03, 1.76, 1.70, 1.60,
];

/// Which fitted parameter set a run uses. Neither was fitted to this crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParameterProvenance {
    /// `DB/gtb/crs.param_*` — the hybrid-DFT-on-a-P-gTB-density route. Default.
    Gtb,
    /// `internaldb.f90`'s `xtb_water`/`xtb_other` — fitted to GFN2-xTB.
    Xtb,
}

impl ParameterProvenance {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Gtb => "gtb",
            Self::Xtb => "xtb",
        }
    }

    /// One sentence naming what the constants were fitted to. This is the text
    /// that must reach the user in the report, not only in the docs.
    #[must_use]
    pub fn description(self) -> &'static str {
        match self {
            Self::Gtb => {
                "fitted to a TURBOMOLE ridft COSMO surface (libxc 117+130, vDZP, 2 SCF \
                 iterations) seeded with a P-gTB density -- not to g-xTB itself"
            }
            Self::Xtb => "fitted to GFN2-xTB",
        }
    }
}

/// The ten fitted COSMO-RS constants, in the reference's order
/// (`reference/cpcmx/src/cpcmx/type.f90:22`, `parameter_type`, read in this
/// order by `initialize.f90:219`, `initialize_param_crs`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CosmoRsParameters {
    /// σ-averaging radius (Å).
    pub rav: f64,
    /// Misfit prefactor `α'` (kcal·Å⁴/(mol·e²)).
    pub aprime: f64,
    /// Orthogonal-density mixing `f_corr`.
    pub fcorr: f64,
    /// Hydrogen-bond strength `c_hb`.
    pub chb: f64,
    /// Hydrogen-bond threshold `σ_hb` (e/Å²). Used as `|σ_hb|`
    /// (`sac.f90:97` notes it cannot be negative).
    pub shb: f64,
    /// Effective segment area `a_eff` (Å²).
    pub aeff: f64,
    /// Ideal-mixing / combinatorial coefficient `λ`.
    pub lambda: f64,
    /// Ring correction per effective ring atom `ω` (kcal/mol).
    pub omega: f64,
    /// Thermostatic coefficient `η`.
    pub eta: f64,
    /// Empirical shift (kcal/mol).
    pub shift: f64,
}

impl CosmoRsParameters {
    /// `β = R·T/a_eff` in kcal/(mol·Å²) — the scale that makes `E_dd/β`
    /// dimensionless (`crs.f90:143`).
    #[must_use]
    pub fn beta(&self, temperature: f64) -> f64 {
        GAS_CONSTANT_J * JOULE_TO_KCAL * temperature / self.aeff
    }

    /// Load a set from `data/parameters/solvation/cosmors/`.
    ///
    /// `water` selects between the two sets the reference keeps
    /// (`initialize.f90:322`: `xtb_water` for water/h2o, `xtb_other`
    /// otherwise).
    pub fn load(
        directory: impl Into<crate::parameters::ParameterSource>,
        provenance: ParameterProvenance,
        water: bool,
    ) -> Result<Self> {
        let name = format!(
            "crs_{}_{}.tsv",
            provenance.tag(),
            if water { "water" } else { "other" }
        );
        let path = directory.into().join(&name);
        let text = read_data_file(&path)?;
        let path = path.path();
        let mut values: HashMap<String, f64> = HashMap::new();
        for (number, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut fields = line.split('\t');
            let (Some(key), Some(value)) = (fields.next(), fields.next()) else {
                return Err(schema_error(&path, number, "expected 'key<TAB>value'"));
            };
            let parsed: f64 = value
                .trim()
                .parse()
                .map_err(|_| schema_error(&path, number, &format!("'{value}' is not a number")))?;
            values.insert(key.trim().to_string(), parsed);
        }
        let get = |key: &str| -> Result<f64> {
            values.get(key).copied().ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "CPCM-X: '{}' does not define '{key}'",
                    path.display()
                ))
            })
        };
        let parameters = Self {
            rav: get("rav")?,
            aprime: get("aprime")?,
            fcorr: get("fcorr")?,
            chb: get("chb")?,
            shb: get("shb")?,
            aeff: get("aeff")?,
            lambda: get("lambda")?,
            omega: get("omega")?,
            eta: get("eta")?,
            shift: get("shift")?,
        };
        parameters.validate(&path.display().to_string())?;
        Ok(parameters)
    }

    /// Physical sanity, checked once at load. A zero `a_eff` or `r_av` produces
    /// an infinity a long way from its cause.
    pub fn validate(&self, source: &str) -> Result<()> {
        let refuse = |what: &str, value: f64| {
            Err(GxtbError::InvalidInput(format!(
                "CPCM-X parameters ({source}): {what} = {value} is not physical"
            )))
        };
        if !(self.rav > 0.0) || !self.rav.is_finite() {
            return refuse("averaging radius r_av", self.rav);
        }
        if !(self.aeff > 0.0) || !self.aeff.is_finite() {
            return refuse("effective segment area a_eff", self.aeff);
        }
        for (name, value) in [
            ("aprime", self.aprime),
            ("fcorr", self.fcorr),
            ("chb", self.chb),
            ("shb", self.shb),
            ("lambda", self.lambda),
            ("omega", self.omega),
            ("eta", self.eta),
            ("shift", self.shift),
        ] {
            if !value.is_finite() {
                return refuse(name, value);
            }
        }
        Ok(())
    }
}

fn schema_error(path: &Path, line: usize, what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "CPCM-X: '{}' line {}: {what}",
        path.display(),
        line + 1
    ))
}

fn read_data_file(asset: &crate::parameters::ParameterSource) -> Result<std::borrow::Cow<'static, str>> {
    let path = asset.path();
    asset.read_text().map_err(|error| {
        GxtbError::InvalidInput(format!(
            "CPCM-X: cannot read '{}': {error}. The CPCM-X solvent database lives in \
             'solvation/cosmors/' under the parameter directory",
            path.display()
        ))
    })
}

/// A solvent's COSMO surface as shipped, before σ-averaging.
#[derive(Clone, Debug)]
pub struct SolventSurface {
    /// Canonical solvent name.
    pub name: String,
    /// Bulk density (kg/m³), from `reference/cpcmx/src/cpcmx/data.f90`.
    pub density: f64,
    /// Molar mass (amu), summed over the surface file's atoms.
    pub molar_mass: f64,
    /// The averaged surface.
    pub surface: SurfaceSegments,
}

/// Canonical solvent names plus their aliases, and per-solvent metadata.
#[derive(Clone, Debug)]
pub struct SolventCatalogue {
    entries: Vec<(String, f64, f64)>,
    aliases: HashMap<String, String>,
}

impl SolventCatalogue {
    /// Read `solvents.tsv` from the CPCM-X data directory.
    pub fn load(directory: impl Into<crate::parameters::ParameterSource>) -> Result<Self> {
        let path = directory.into().join("solvents.tsv");
        let text = read_data_file(&path)?;
        let path = path.path();
        let mut entries = Vec::new();
        let mut aliases = HashMap::new();
        for (number, line) in text.lines().enumerate() {
            let line = line.trim_end();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            if fields[0] == "alias" {
                if fields.len() < 3 {
                    return Err(schema_error(&path, number, "alias needs two fields"));
                }
                aliases.insert(normalize(fields[1]), fields[2].to_string());
                continue;
            }
            if fields.len() < 3 {
                return Err(schema_error(
                    &path,
                    number,
                    "expected name, density, molar mass",
                ));
            }
            let density: f64 = fields[1]
                .parse()
                .map_err(|_| schema_error(&path, number, "density is not a number"))?;
            let mass: f64 = fields[2]
                .parse()
                .map_err(|_| schema_error(&path, number, "molar mass is not a number"))?;
            entries.push((fields[0].to_string(), density, mass));
        }
        if entries.is_empty() {
            return Err(schema_error(&path, 0, "no solvents"));
        }
        Ok(Self { entries, aliases })
    }

    /// Every canonical solvent name, sorted.
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        self.entries.iter().map(|entry| entry.0.as_str()).collect()
    }

    /// Resolve a user-supplied name (case and punctuation insensitive, aliases
    /// from `reference/cpcmx/src/cpcmx/data.f90`'s `solvent_name`).
    pub fn resolve(&self, name: &str) -> Result<(&str, f64, f64)> {
        let normalized = normalize(name);
        let canonical = self
            .aliases
            .get(&normalized)
            .cloned()
            .unwrap_or(normalized.clone());
        self.entries
            .iter()
            .find(|entry| normalize(&entry.0) == canonical)
            .map(|entry| (entry.0.as_str(), entry.1, entry.2))
            .ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "CPCM-X: unknown solvent '{name}'. The shipped database has {} solvents; \
                     see data/parameters/solvation/cosmors/solvents.tsv",
                    self.entries.len()
                ))
            })
    }
}

fn normalize(name: &str) -> String {
    name.chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .map(|character| character.to_ascii_lowercase())
        .collect()
}

/// Load one solvent's σ-surface and average it at `r_av`.
pub fn load_solvent(
    directory: impl Into<crate::parameters::ParameterSource>,
    catalogue: &SolventCatalogue,
    name: &str,
    averaging_radius: f64,
) -> Result<SolventSurface> {
    let (canonical, density, molar_mass) = catalogue.resolve(name)?;
    let canonical = canonical.to_string();
    let path = directory
        .into()
        .join("segments")
        .join(format!("{canonical}.tsv"));
    let surface = match &path {
        crate::parameters::ParameterSource::Standard(_) => packed_solvent_surface(&path.load()?)?,
        crate::parameters::ParameterSource::External(_) => {
            parse_solvent_surface(&read_data_file(&path)?, path.path())?
        }
    }.with_averaging(averaging_radius)?;
    Ok(SolventSurface { name: canonical, density, molar_mass, surface })
}

fn packed_solvent_surface(store: &crate::ParameterStore) -> Result<SurfaceSegments> {
    let numbers = store.int_array("atomic_numbers")?;
    let positions = store.float_array("atom_positions")?;
    let owners = store.int_array("owners")?;
    let records = store.float_array("segments")?;
    if positions.len() != 3 * numbers.len() || records.len() != 5 * owners.len() {
        return Err(GxtbError::InvalidInput("inconsistent embedded solvent dimensions".into()));
    }
    let atomic_numbers = numbers.iter().map(|&z| u8::try_from(z)
        .map_err(|_| GxtbError::InvalidInput("invalid embedded atomic number".into())))
        .collect::<Result<_>>()?;
    let atom_positions = positions.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
    let segments = owners.iter().zip(records.chunks_exact(5)).map(|(&owner, row)| {
        if owner < 0 || owner as usize >= numbers.len() {
            return Err(GxtbError::InvalidInput("invalid embedded solvent segment owner".into()));
        }
        Ok(Segment { owner: owner as usize, position: [row[0], row[1], row[2]],
            area: row[3], charge_density: row[4] })
    }).collect::<Result<_>>()?;
    Ok(SurfaceSegments { segments, atomic_numbers, atom_positions, averaged: Vec::new(), orthogonalized: Vec::new() })
}

fn parse_solvent_surface(text: &str, path: &Path) -> Result<SurfaceSegments> {
    let mut atomic_numbers = Vec::new();
    let mut atom_positions = Vec::new();
    let mut segments = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim_end();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        let number_at = |index: usize| -> Result<f64> {
            fields
                .get(index)
                .and_then(|field| field.trim().parse::<f64>().ok())
                .ok_or_else(|| schema_error(path, number, "malformed numeric field"))
        };
        match fields.first().copied() {
            Some("atom") => {
                if fields.len() < 6 {
                    return Err(schema_error(path, number, "atom needs 5 fields"));
                }
                let index: usize = fields[1]
                    .parse()
                    .map_err(|_| schema_error(path, number, "atom index"))?;
                let element = element_number(fields[2]).ok_or_else(|| {
                    schema_error(path, number, &format!("unknown element '{}'", fields[2]))
                })?;
                if index != atomic_numbers.len() + 1 {
                    return Err(schema_error(path, number, "atoms must be consecutive"));
                }
                atomic_numbers.push(element);
                atom_positions.push([number_at(3)?, number_at(4)?, number_at(5)?]);
            }
            Some("segment") => {
                if fields.len() < 7 {
                    return Err(schema_error(path, number, "segment needs 6 fields"));
                }
                let owner: usize = fields[1]
                    .parse()
                    .map_err(|_| schema_error(path, number, "owner index"))?;
                if owner == 0 || owner > atomic_numbers.len() {
                    return Err(schema_error(path, number, "owner index out of range"));
                }
                segments.push(Segment {
                    owner: owner - 1,
                    position: [number_at(2)?, number_at(3)?, number_at(4)?],
                    area: number_at(5)?,
                    charge_density: number_at(6)?,
                });
            }
            _ => return Err(schema_error(path, number, "expected 'atom' or 'segment'")),
        }
    }
    if segments.is_empty() {
        return Err(schema_error(path, 0, "no segments"));
    }
    Ok(SurfaceSegments { segments, atomic_numbers, atom_positions, averaged: Vec::new(), orthogonalized: Vec::new() })

}

pub(crate) use super::elements::ELEMENT_SYMBOLS;
use super::elements::element_number;

/// The solute chemical potential and the σ-averaging correction, generic over
/// the scalar — the GEOMETRY-DEPENDENT half of the restoring free energy, in
/// Hartree.
///
/// # Why a closed form exists
///
/// The self-consistent segment potential `μ_S` is a property of the SOLVENT
/// alone: [`converge_solvent_potential`] takes the solvent surface and nothing
/// else, so moving the solute does not move the fixed point. The solute enters
/// only through its own segment areas and densities, in
///
/// ```text
///   μ_solute = β Σ_k A_k (−ln S_k) − λ R T ln A_solv
///   S_k      = (1/A_solv) Σ_l A_l exp(−E_kl/β) exp(μ_l)
/// ```
///
/// with `k` over solute segments (moving) and `l` over solvent segments
/// (fixed). Every link from the nuclear coordinates to `A_k` and `σ_k` — the
/// cavity, the conductor-limit surface charge, the σ-averaging — is smooth, so
/// `dΔG/dR` needs no derivative of a fixed point and no derivative of a
/// histogram. The σ-profiles are a REPORT, not a step on this path.
///
/// The hinges of `E_kl` are smoothed ([`HB_SMOOTHING_FRACTION`]) so the
/// derivative exists everywhere rather than almost everywhere.
pub fn geometry_dependent_energy<T: Scalar>(
    parameters: &CosmoRsParameters,
    solute_segments: &[Segment<T>],
    solute_potentials: &[T],
    solvent: &SurfaceSegments,
    solvent_potential: &[f64],
    temperature: f64,
) -> Result<T>
where
    f64: LhsOps<T>,
{
    geometry_dependent_energy_with(
        parameters,
        solute_segments,
        solute_potentials,
        solvent,
        solvent_potential,
        temperature,
        None,
    )
}

/// [`geometry_dependent_energy`] with σ-averaging weights the caller already
/// holds (see [`crate::solvation::sigma_profile::averaged_densities_with`]).
pub(crate) fn geometry_dependent_energy_with<T: Scalar>(
    parameters: &CosmoRsParameters,
    solute_segments: &[Segment<T>],
    solute_potentials: &[T],
    solvent: &SurfaceSegments,
    solvent_potential: &[f64],
    temperature: f64,
    known_weights: Option<crate::solvation::sigma_profile::KnownAveragingWeight<'_, T>>,
) -> Result<T>
where
    f64: LhsOps<T>,
{
    let (averaged, orthogonalized) = {
        let _averaging = crate::profiler::profile_scope("solvation.cosmors.sigma_averaging");
        averaged_densities_with(solute_segments, parameters.rav, known_weights)?
    };
    Ok(energy_from_averages(
        parameters,
        solute_segments,
        solute_potentials,
        &averaged,
        &orthogonalized,
        solvent,
        solvent_potential,
        temperature,
    ))
}

/// The restoring free energy of [`geometry_dependent_energy`] from its
/// σ-averages (`averaged`, `orthogonalized` — what
/// [`crate::solvation::sigma_profile::averaged_densities`] returns for
/// `solute_segments`): the averaging correction `ΔG_cc` and the solute
/// chemical potential. Split out so a caller holding the averages of several
/// charge sets on one geometry (design §12 (CPCM-X performance)) runs the SAME body per set.
#[allow(clippy::too_many_arguments)]
pub(crate) fn energy_from_averages<T: Scalar>(
    parameters: &CosmoRsParameters,
    solute_segments: &[Segment<T>],
    solute_potentials: &[T],
    averaged: &[T],
    orthogonalized: &[T],
    solvent: &SurfaceSegments,
    solvent_potential: &[f64],
    temperature: f64,
) -> T
where
    f64: LhsOps<T>,
{
    // ΔG_cc, the σ-averaging correction (crs.f90:45-50). `pot` is on the Å
    // length scale in the reference, so the crate's Eh/bohr potential is
    // scaled the same way.
    let mut correction = T::from_f64(0.0);
    for (index, segment) in solute_segments.iter().enumerate() {
        let potential =
            solute_potentials[index] * crate::solvation::sigma_profile::BOHR_TO_ANGSTROM;
        let raw = segment.charge_density;
        correction += segment.area * potential * (averaged[index] - raw);
    }
    // ΔG_cc is ALREADY in Hartree in the reference: `crs.f90:46` stores
    // `avcorr` as `dE_cc` and `cpxcalc.f90:104` adds it to the Hartree total,
    // while `crs.f90:50` multiplies it BY autokcal to reach kcal. Only the
    // chemical potential below is in kcal/mol — the report path
    // (`restoring_free_energy`) has always kept the two apart, and the
    // wave-40 audit caught this body dividing both.
    let averaging_correction_hartree = correction * 0.5 * 0.8;

    // μ_solute. The solvent legs are f64 and are hoisted out of the k loop.
    let beta = parameters.beta(temperature);
    let (solvent_area, log_weights) = solvent_log_weights(solvent, solvent_potential);
    let mut accumulator = T::from_f64(0.0);
    for (index, segment) in solute_segments.iter().enumerate() {
        let log_sum = segment_log_partition(&log_weights, beta, |other| {
            interaction_energy_smooth(parameters, averaged[index], orthogonalized[index],
                solvent.averaged[other], solvent.orthogonalized[other])
        });
        accumulator += segment.area * (-log_sum + solvent_area.ln());
    }
    let chemical_potential = accumulator * beta - lambda_leg(parameters, temperature, solvent_area);

    averaging_correction_hartree + chemical_potential / HARTREE_TO_KCAL
}

/// Add a positive exponential sum in a floating reference frame. The shift
/// is a scalar constant, so the same expression differentiates in Jet arithmetic.
/// The running maximum rescales the accumulator as in Algorithm 3 of
/// [Milakov and Gimelshein](https://arxiv.org/abs/1805.02867).
/// Floating-point error analysis of the shifted formulas is given by
/// [Blanchard, Higham and Higham](https://doi.org/10.1093/imanum/draa038).
/// The maximum is constant with respect to the Jet coordinates because its
/// contribution cancels algebraically after the logarithm.
fn log_sum_exp<T: Scalar>(terms: impl Iterator<Item = T>) -> T
where
    f64: LhsOps<T>,
{
    let mut shift = f64::NEG_INFINITY;
    let mut sum = T::from_f64(0.0);
    for term in terms {
        let value = term.value();
        if value == f64::NEG_INFINITY {
            continue;
        }
        if !value.is_finite() {
            return T::from_f64(value);
        }
        if value > shift {
            sum *= f64::exp(std::ops::Sub::<f64>::sub(shift, value));
            shift = value;
        }
        sum += (term - shift).exp();
    }
    if shift == f64::NEG_INFINITY { T::from_f64(shift) } else { sum.ln() + shift }
}

pub(crate) fn segment_log_partition<T: Scalar>(
    log_weights: &[f64], beta: f64, pair_energy: impl Fn(usize) -> T,
) -> T
where
    f64: LhsOps<T>,
{
    log_sum_exp(log_weights.iter().enumerate().map(|(other, &weight)| {
        -pair_energy(other) / beta + weight
    }))
}

/// Total solvent area and the logarithm of each area-weighted activity.
pub(crate) fn solvent_log_weights(
    solvent: &SurfaceSegments,
    solvent_potential: &[f64],
) -> (f64, Vec<f64>) {
    let area = solvent.segments.iter().map(|segment| segment.area).sum();
    let log_weights = solvent.segments.iter().zip(solvent_potential)
        .map(|(segment, potential)| segment.area.ln() + potential).collect();
    (area, log_weights)
}

/// The `−λ R T ln A_solv` leg — pure `f64`, so it lives outside the
/// `where f64: LhsOps<T>` scope (design §1.2).
#[inline]
pub(crate) fn lambda_leg(
    parameters: &CosmoRsParameters,
    temperature: f64,
    solvent_area: f64,
) -> f64 {
    parameters.lambda * GAS_CONSTANT_J * JOULE_TO_KCAL * temperature * solvent_area.ln()
}

/// Width (e/Å²) of the hydrogen-bond hinge smoothing, as a fraction of `|shb|`.
///
/// The reference's hydrogen-bond term is `chb·max(acc−shb, 0)·min(don+shb, 0)`
/// — two HINGES, so the term is `C⁰` and its derivative jumps where a segment
/// density crosses a threshold. The sharp form is kept as
/// [`interaction_energy`] and is what the transcription gates compare against;
/// the smooth form below is what the ENERGY and its derivatives use, so that a
/// force and a Hessian exist everywhere rather than almost everywhere.
///
/// The smoothing MOVES the energy away from the reference by construction.
/// The move is bounded by `chb·w²/4` per segment pair at the hinge and decays
/// exponentially away from it, and
/// `tests/cpcmx_restoring.rs::the_smoothing_recovers_the_sharp_pair_energy`
/// measures it. (Cited as `smoothing_recovers_the_sharp_limit` until
///; no such test existed.) `1e-2` of the threshold is small against the spread of segment
/// densities on a real cavity and wide enough to condition the second
/// derivative.
pub const HB_SMOOTHING_FRACTION: f64 = 1.0e-2;

/// `softplus(x) = ln(1 + eˣ)`, in the overflow-safe form
/// `max(x,0) + ln1p(e^{−|x|})`.
///
/// The branch is safe for a Jet even though it is written with `max` and
/// `abs`: both sides differentiate to `σ(x)`, and so do all higher orders, so
/// the value AND every derivative are continuous through `x = 0`. That is the
/// whole reason this form is used instead of `ln_1p(exp(x))`, which overflows
/// for `x ≳ 700`.
#[inline]
fn softplus<T: Scalar>(x: T) -> T
where
    f64: LhsOps<T>,
{
    // `max(x, 0) = (x + |x|)/2`, so BOTH halves read the same `abs`
    // tie-break and it cannot split them. Writing this as
    // `x.max_f64(0.0) + (-x.abs()).exp().ln_1p()` looks equivalent and is not:
    // `abs` returns `self` at exactly 0 (slope +1) while `max_f64` returns the
    // CONSTANT there (slope 0), so at x = 0 the two half-kinks ADD and the Jet
    // reports `-sigma(0) = -1/2` for a derivative whose true value is `+1/2`
    //. On either branch this form is `ln(1 + e^x)` as a
    // function of `x`, so every Taylor coefficient is right at every order.
    let magnitude = x.abs();
    (x + magnitude) * 0.5 + (-magnitude).exp().ln_1p()
}

/// `max(x, 0)` smoothed to `C^∞` with hinge width `w`: `w·softplus(x/w)`.
#[inline]
fn smooth_max_zero<T: Scalar>(x: T, width: f64) -> T
where
    f64: LhsOps<T>,
{
    softplus(x / width) * width
}

/// `min(x, 0)` smoothed the same way: `−w·softplus(−x/w)`.
#[inline]
fn smooth_min_zero<T: Scalar>(x: T, width: f64) -> T
where
    f64: LhsOps<T>,
{
    -(softplus(-(x / width)) * width)
}

/// The segment-pair interaction energy, generic over the scalar and with the
/// hydrogen-bond hinges smoothed (see [`HB_SMOOTHING_FRACTION`]).
///
/// The SOLUTE side is `T` and the SOLVENT side is `f64`: the solvent surface
/// and its self-consistent potential do not move when the solute moves, which
/// is why the restoring free energy has a closed-form geometry derivative at
/// all and needs no derivative of the SAC fixed point.
pub fn interaction_energy_smooth<T: Scalar>(
    parameters: &CosmoRsParameters,
    sigma_a: T,
    sigma_t_a: T,
    sigma_b: f64,
    sigma_t_b: f64,
) -> T
where
    f64: LhsOps<T>,
{
    let threshold = parameters.shb.abs();
    let width = hinge_width(parameters);
    // `acceptor = max(σa, σb)` and `donor = min(σa, σb)` is itself a hinge, and
    // it is the one that would bite hardest: it fires wherever the two
    // densities cross, which on a real cavity is everywhere. Smooth it with
    // the same width.
    let gap = sigma_a - sigma_b;
    let positive_gap = smooth_max_zero(gap, width);
    let acceptor = positive_gap + sigma_b;
    let donor = sigma_a - positive_gap;
    let hydrogen_bond = smooth_max_zero(acceptor - threshold, width)
        * smooth_min_zero(donor + threshold, width)
        * parameters.chb;
    let sum = sigma_a + sigma_b;
    let misfit = (sum + (sigma_t_a + sigma_t_b) * parameters.fcorr) * sum * parameters.aprime * 0.5;
    hydrogen_bond + misfit
}

/// The hinge width in the parameter set's own units.
#[inline]
fn hinge_width(parameters: &CosmoRsParameters) -> f64 {
    let threshold = parameters.shb.abs();
    // A parameter set with `shb = 0` switches the hydrogen-bond term off
    // entirely; the width then only has to be finite and positive.
    if threshold > 0.0 {
        threshold * HB_SMOOTHING_FRACTION
    } else {
        HB_SMOOTHING_FRACTION
    }
}

/// Charge derivatives of the smooth interaction with respect to the two
/// solute densities. Kept generic so a geometry/density Jet differentiates
/// the potential itself without requiring a fifth-order energy Jet.
pub(crate) fn interaction_charge_derivatives<T: Scalar>(
    p: &CosmoRsParameters,
    x: T,
    y: T,
    b: f64,
    bt: f64,
) -> (T, T)
where
    f64: LhsOps<T>,
{
    fn logistic<T: Scalar>(z: T) -> T
    where
        f64: LhsOps<T>,
    {
        (z.tanh() + 1.0) * 0.5
    }
    let w = hinge_width(p);
    let gap = x - b;
    let positive = smooth_max_zero(gap, w);
    let a = positive + b - p.shb.abs();
    let d = x - positive + p.shb.abs();
    let dg = logistic(gap / w * 0.5);
    let da = logistic(a / w * 0.5);
    let dd = logistic(-(d / w) * 0.5);
    let hb = (da * dg * smooth_min_zero(d, w)
        + smooth_max_zero(a, w) * dd * (T::from_f64(1.0) - dg))
        * p.chb;
    let sum = x + b;
    (
        hb + (sum + (y + bt) * p.fcorr * 0.5) * p.aprime,
        sum * p.fcorr * p.aprime * 0.5,
    )
}

/// `E_dd` — the segment–segment interaction
/// (`reference/cpcmx/src/cpcmx/crs.f90:69`), in kcal/mol.
///
/// The hydrogen-bond leg picks the acceptor as the LARGER of the two densities
/// and the donor as the smaller, so the function is symmetric under exchanging
/// its two segments exactly (not approximately) — that symmetry is a hard gate.
#[must_use]
pub fn interaction_energy(
    parameters: &CosmoRsParameters,
    sigma_a: f64,
    sigma_t_a: f64,
    sigma_b: f64,
    sigma_t_b: f64,
) -> f64 {
    let threshold = parameters.shb.abs();
    let (acceptor, donor) = if sigma_a > sigma_b {
        (sigma_a, sigma_b)
    } else {
        (sigma_b, sigma_a)
    };
    let hydrogen_bond =
        parameters.chb * (acceptor - threshold).max(0.0) * (donor + threshold).min(0.0);
    let sum = sigma_a + sigma_b;
    let misfit = 0.5 * parameters.aprime * sum * (sum + parameters.fcorr * (sigma_t_a + sigma_t_b));
    hydrogen_bond + misfit
}

/// How the self-consistent segment potential ended.
#[derive(Clone, Copy, Debug)]
pub struct SacConvergence {
    /// Did the residual reach the tolerance?
    pub converged: bool,
    /// Iterations taken.
    pub cycles: usize,
    /// Final RMS residual of `μ`, in Hartree — the quantity compared against
    /// the tolerance, matching `crs.f90:238`'s `conv_crit/autokcal`.
    pub residual: f64,
    /// The tolerance it was compared against.
    pub tolerance: f64,
}

/// Solve the solvent's self-consistent segment potential `μ`
/// (`reference/cpcmx/src/cpcmx/crs.f90:198`, `compute_solvent`).
///
/// ```text
///   μ_j = −ln[ Σ_i A_i exp(−E_dd(i,j)/β) exp(μ_i) / Σ_i A_i ]
/// ```
///
/// The symmetric pair interaction is cached as a logarithm. Area-weighted
/// activities are summed with a moving exponent origin so finite segment
/// potentials survive even when the individual exponentials would overflow.
///
/// * The reference's update is Gauss–Seidel plus a Broyden mixer at damping
///   0.4 (`crs.f90:110`, `crs.f90:224`). This one is a JACOBI update (order
///   independent, hence reproducible) plus Anderson acceleration at the same
///   damping. **The fixed point is identical** — a Gauss–Seidel and a Jacobi
///   sweep of the same equation have the same solution — and which one is
///   reached is certified by
///   [`converged_potential_residual`], the residual of the EQUATION rather
///   than of the step, which is what the gates assert.
///
/// The change was not cosmetic: plain damped mixing does not converge the
/// `xtb` parameter set on water within the reference's 500 cycles (measured
/// RMS residual 1.8e-4 Eh against a 1.6e-7 tolerance), because that set's
/// `a_eff = 16.58 Å²` and `α' = 7540` spread `exp(−E_dd/β)` over a range that
/// makes the Picard map's second eigenvalue sit very close to the unit circle.
///
/// # Convergence measure
///
/// `residual` is the RMS of `g(μ) − μ` — the amount by which the converged
/// vector fails its own equation, in Hartree — compared against
/// `conv_crit/627.509` exactly as `crs.f90:238` does. This is STRICTER than
/// the reference's measure, which is the RMS of the damped STEP and therefore
/// shrinks with the damping factor whether or not the equation is satisfied.
///
/// # Divergence guard
///
/// The convergence test is the positive `residual <= tolerance`, so the
/// not-converged branch is `!(residual <= tolerance)` and a **NaN residual
/// lands there** instead of being accepted — development record §6's standing lesson about
/// silent solver divergence. (The inverted spelling `!(residual > tolerance)`
/// would ACCEPT a NaN, since every comparison with a NaN is false.) A residual
/// that goes non-finite, or that grows by six orders of magnitude above the
/// best seen, stops the loop with a typed error naming the cycle, instead of
/// running out the iteration budget and returning garbage.
pub fn converge_solvent_potential(
    parameters: &CosmoRsParameters,
    surface: &SurfaceSegments,
    temperature: f64,
    max_cycles: usize,
    convergence_kcal: f64,
) -> Result<(Vec<f64>, SacConvergence)> {
    let _scope = crate::profiler::profile_scope("solvation.cosmors.converge");
    let count = surface.segments.len();
    let beta = parameters.beta(temperature);
    let areas: Vec<f64> = surface
        .segments
        .iter()
        .map(|segment| segment.area)
        .collect();
    let sv = &surface.averaged;
    let svt = &surface.orthogonalized;
    if sv.len() != count || svt.len() != count {
        return Err(GxtbError::InvalidInput(
            "CPCM-X: the solvent surface was not σ-averaged before the SAC solve".to_string(),
        ));
    }
    converge_segment_potential(&areas, beta, max_cycles, convergence_kcal, |i, j| {
        interaction_energy(parameters, sv[i], svt[i], sv[j], svt[j])
    })
}

/// The fixed-point image at a target segment, shared by the iteration,
/// residual, and evaluation of a solute in the converged solvent.
fn segment_fixed_point_image(
    log_area: f64,
    activities: &[f64],
    log_interaction: impl Fn(usize) -> f64,
) -> f64 {
    log_area
        - log_sum_exp(
            activities
                .iter()
                .enumerate()
                .map(|(i, &a)| log_interaction(i) + a),
        )
}

fn converge_segment_potential(
    areas: &[f64],
    beta: f64,
    max_cycles: usize,
    convergence_kcal: f64,
    interaction: impl Fn(usize, usize) -> f64,
) -> Result<(Vec<f64>, SacConvergence)> {
    let count = areas.len();
    let total_area = areas.iter().sum::<f64>();
    if !beta.is_finite()
        || beta <= 0.0
        || !total_area.is_finite()
        || total_area <= 0.0
        || areas.iter().any(|&area| area < 0.0)
    {
        return Err(GxtbError::InvalidInput(
            "CPCM-X: the SAC solve needs finite positive temperature and total area".into(),
        ));
    }
    // Store logarithms of the symmetric Boltzmann factors, not their values.
    let log_areas: Vec<_> = areas.iter().map(|area| area.ln()).collect();
    let log_area = total_area.ln();
    let mut log_pairs = vec![0.0; count * count];
    for j in 0..count {
        for i in j..count {
            let log_pair = -interaction(j, i) / beta;
            log_pairs[i * count + j] = log_pair;
            log_pairs[j * count + i] = log_pair;
        }
    }
    let apply = |potential: &[f64], out: &mut [f64]| -> Result<()> {
        let activities: Vec<_> = log_areas
            .iter()
            .zip(potential)
            .map(|(a, p)| a + p)
            .collect();
        for (j, target) in out.iter_mut().enumerate() {
            let column = &log_pairs[j * count..(j + 1) * count];
            let updated = segment_fixed_point_image(log_area, &activities, |source| column[source]);
            if !updated.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "CPCM-X: the solvent segment potential left the reals at segment {j}; the \
                     σ-surface or the fitted constants are inconsistent"
                )));
            }
            *target = updated;
        }
        Ok(())
    };

    let tolerance = convergence_kcal / HARTREE_TO_KCAL;
    let mut potential = vec![0.0f64; count];
    let mut image = vec![0.0f64; count];
    let mut history: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut residual = f64::INFINITY;
    let mut best_residual = f64::INFINITY;
    let mut cycles = 0usize;
    let mut converged = false;

    while cycles < max_cycles {
        cycles += 1;
        apply(&potential, &mut image)?;
        let step: Vec<f64> = image
            .iter()
            .zip(potential.iter())
            .map(|(target, current)| target - current)
            .collect();
        residual = (step.iter().map(|value| value * value).sum::<f64>() / count as f64).sqrt();
        // The convergence test is the POSITIVE form `residual <= tolerance`,
        // so its negation — the branch below — is `!(residual <= tolerance)`
        // and a NaN residual lands there rather than being declared converged.
        // Writing this as `!(residual > tolerance)` instead would accept a NaN,
        // because every comparison with a NaN is false; that is exactly the
        // silent-divergence shape development record §6 records.
        if residual <= tolerance {
            converged = true;
            break;
        }
        if !residual.is_finite() || residual > 1.0e6 * best_residual.min(1.0e6) {
            return Err(GxtbError::InvalidInput(format!(
                "CPCM-X: the solvent SAC iteration diverged at cycle {cycles} (RMS equation \
                 residual {residual:e} Eh)"
            )));
        }
        best_residual = best_residual.min(residual);

        history.push((potential.clone(), step));
        if history.len() > ANDERSON_DEPTH {
            history.remove(0);
        }
        potential = anderson_step(&history, MIXING_DAMPING);
        if potential.iter().any(|value| !value.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "CPCM-X: the solvent SAC iteration left the reals at cycle {cycles}"
            )));
        }
    }

    if !converged {
        // The last mixing step updated the returned potential after the
        // residual was measured. Test this iterate against the equation.
        apply(&potential, &mut image)?;
        residual = (image
            .iter()
            .zip(&potential)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / count as f64)
            .sqrt();
        converged = residual <= tolerance;
    }

    Ok((
        potential,
        SacConvergence {
            converged,
            cycles,
            residual,
            tolerance,
        },
    ))
}

/// Anderson history depth. Five is enough for this map (the measured cycle
/// counts are well under ten) and keeps the least-squares system trivially
/// small.
const ANDERSON_DEPTH: usize = 5;

/// One Anderson (Type-II / DIIS) step over the stored `(μ_k, r_k)` history.
///
/// Minimizes `‖Σ c_k r_k‖` subject to `Σ c_k = 1` and returns
/// `Σ c_k (μ_k + ω r_k)`. Falls back to plain damped mixing on the newest
/// entry whenever the small normal-equation system is singular or the
/// coefficients blow up — a fallback rather than a failure, because Anderson
/// is an accelerator and the underlying damped iteration is already a
/// convergent scheme.
fn anderson_step(history: &[(Vec<f64>, Vec<f64>)], damping: f64) -> Vec<f64> {
    let depth = history.len();
    let plain = || -> Vec<f64> {
        let (potential, step) = &history[depth - 1];
        potential
            .iter()
            .zip(step.iter())
            .map(|(value, delta)| value + damping * delta)
            .collect()
    };
    if depth == 1 {
        return plain();
    }
    // [ B  1 ] [c]   [0]
    // [ 1ᵀ 0 ] [λ] = [1]
    let size = depth + 1;
    let mut matrix = vec![0.0f64; size * size];
    let mut rhs = vec![0.0f64; size];
    let mut trace = 0.0f64;
    for row in 0..depth {
        for column in 0..depth {
            let value: f64 = history[row]
                .1
                .iter()
                .zip(history[column].1.iter())
                .map(|(a, b)| a * b)
                .sum();
            matrix[row * size + column] = value;
            if row == column {
                trace += value;
            }
        }
        matrix[row * size + depth] = 1.0;
        matrix[depth * size + row] = 1.0;
    }
    // Tikhonov on the diagonal: the residual vectors become linearly dependent
    // as the iteration converges, which is exactly when the system is solved.
    let shift = 1.0e-12 * trace / depth as f64;
    for row in 0..depth {
        matrix[row * size + row] += shift;
    }
    rhs[depth] = 1.0;
    let Some(coefficients) = solve_small_system(&mut matrix, &mut rhs, size) else {
        return plain();
    };
    if coefficients[..depth]
        .iter()
        .any(|value| !value.is_finite() || value.abs() > 1.0e4)
    {
        return plain();
    }
    let length = history[0].0.len();
    let mut mixed = vec![0.0f64; length];
    for (index, &coefficient) in coefficients[..depth].iter().enumerate() {
        let (potential, step) = &history[index];
        for position in 0..length {
            mixed[position] += coefficient * (potential[position] + damping * step[position]);
        }
    }
    if mixed.iter().any(|value| !value.is_finite()) {
        return plain();
    }
    mixed
}

/// Gaussian elimination with partial pivoting on a small dense system.
/// Returns `None` when the matrix is singular to working precision.
fn solve_small_system(matrix: &mut [f64], rhs: &mut [f64], size: usize) -> Option<Vec<f64>> {
    for column in 0..size {
        let mut pivot = column;
        for row in (column + 1)..size {
            if matrix[row * size + column].abs() > matrix[pivot * size + column].abs() {
                pivot = row;
            }
        }
        if !(matrix[pivot * size + column].abs() > 0.0) {
            return None;
        }
        if pivot != column {
            for index in 0..size {
                matrix.swap(column * size + index, pivot * size + index);
            }
            rhs.swap(column, pivot);
        }
        let diagonal = matrix[column * size + column];
        for row in (column + 1)..size {
            let factor = matrix[row * size + column] / diagonal;
            if factor == 0.0 {
                continue;
            }
            for index in column..size {
                matrix[row * size + index] -= factor * matrix[column * size + index];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    let mut solution = vec![0.0f64; size];
    for row in (0..size).rev() {
        let mut value = rhs[row];
        for column in (row + 1)..size {
            value -= matrix[row * size + column] * solution[column];
        }
        let diagonal = matrix[row * size + row];
        if !(diagonal.abs() > 0.0) {
            return None;
        }
        solution[row] = value / diagonal;
    }
    if solution.iter().any(|value| !value.is_finite()) {
        return None;
    }
    Some(solution)
}

/// The RMS residual of the fixed-point EQUATION at a given potential, in
/// Hartree — `‖g(μ) − μ‖/√N`.
///
/// Exposed because "self-consistent" is a property of the SOLUTION, not of the
/// iteration that produced it: a damped scheme can report a tiny step while
/// sitting a long way from the solution, and this is the function that tells
/// the difference. The gates use it.
pub fn converged_potential_residual(
    parameters: &CosmoRsParameters,
    surface: &SurfaceSegments,
    potential: &[f64],
    temperature: f64,
) -> f64 {
    let beta = parameters.beta(temperature);
    let count = surface.segments.len();
    if potential.len() != count
        || surface.averaged.len() != count
        || surface.orthogonalized.len() != count
        || count == 0
        || !beta.is_finite()
        || beta <= 0.0
    {
        return f64::INFINITY;
    }
    let (total_area, log_weights) = solvent_log_weights(surface, potential);
    segment_potential_residual(total_area.ln(), &log_weights, potential, beta, |j, i| {
        interaction_energy(
            parameters,
            surface.averaged[j],
            surface.orthogonalized[j],
            surface.averaged[i],
            surface.orthogonalized[i],
        )
    })
}

fn segment_potential_residual(
    log_area: f64,
    activities: &[f64],
    potential: &[f64],
    beta: f64,
    interaction: impl Fn(usize, usize) -> f64,
) -> f64 {
    let sum_square: f64 = potential
        .iter()
        .enumerate()
        .map(|(target, &current)| {
            let image = segment_fixed_point_image(log_area, activities, |source| {
                -interaction(target, source) / beta
            });
            (image - current).powi(2)
        })
        .sum();
    (sum_square / potential.len() as f64).sqrt()
}

/// The solute's chemical potential in the converged solvent
/// (`reference/cpcmx/src/cpcmx/crs.f90:150`, `compute_solute`), in kcal/mol.
///
/// The `λ` term is the model's ideal-mixing / combinatorial contribution: at
/// `λ = 0` the chemical potential is the pure segment average, and the term is
/// `−λ R T ln A_solvent` otherwise.
#[must_use]
pub fn solute_chemical_potential(
    parameters: &CosmoRsParameters,
    solute: &SurfaceSegments,
    solvent: &SurfaceSegments,
    solvent_potential: &[f64],
    temperature: f64,
) -> f64 {
    let beta = parameters.beta(temperature);
    let (solvent_area, log_weights) = solvent_log_weights(solvent, solvent_potential);
    let solute_term = solute_segment_chemical_potential(
        &solute.segments,
        solvent_area.ln(),
        &log_weights,
        beta,
        |index, other| {
            interaction_energy(
                parameters,
                solute.averaged[index],
                solute.orthogonalized[index],
                solvent.averaged[other],
                solvent.orthogonalized[other],
            )
        },
    );
    solute_term - lambda_leg(parameters, temperature, solvent_area)
}

fn solute_segment_chemical_potential(
    segments: &[Segment],
    log_area: f64,
    activities: &[f64],
    beta: f64,
    interaction: impl Fn(usize, usize) -> f64,
) -> f64 {
    let segment_sum: f64 = segments
        .iter()
        .enumerate()
        .map(|(target, segment)| {
            segment.area
                * segment_fixed_point_image(log_area, activities, |source| {
                    -interaction(target, source) / beta
                })
        })
        .sum();
    beta * segment_sum
}

/// The 1 bar → 1 mol/L standard-state correction, in Hartree
/// (`reference/cpcmx/src/cpcmx/crs.f90:274`, `state_correction`).
///
/// ```text
///   V_m = R T / 100   (L/mol)
///   ΔG  = −R T ln(ρ V_m / M) / 627.509
/// ```
#[must_use]
pub fn state_correction(density: f64, molar_mass: f64, temperature: f64) -> f64 {
    let molar_volume = GAS_CONSTANT_J * temperature / 100.0;
    -GAS_CONSTANT_J * JOULE_TO_KCAL * temperature * (density * molar_volume / molar_mass).ln()
        / HARTREE_TO_KCAL
}

/// Covalent bonds by the reference's distance predicate
/// (`reference/cpcmx/src/cpcmx/bonding.f90:28`, `det_bonds`).
///
/// **Deviation from the reference, stated rather than hidden.**
/// `bonding.f90:56` reads `radius = dict_get_key(cov_r, elements(i))` INSIDE
/// the `j` loop, so the reference's `cov_b` is a second copy of `cov_a` and the
/// predicate is `d ≤ 2·r_cov(i)·1.15` — order-dependent, and wrong for any
/// heteronuclear pair. This function uses `d ≤ (r_cov(i) + r_cov(j))·1.15`,
/// which is what the comment above that loop says it does. The predicate feeds
/// ring detection (hence `ω·N_ear`) and the hydrogen-bond grouping, so this
/// deviation MOVES `ΔG_res` for any molecule whose rings the two predicates
/// disagree about.
///
/// # Elements outside the reference's table
///
/// `setup_cov` stops at titanium, and `dict_get_key` returns
/// `DICT_NULL = eledata(0)` on a miss (`ElementParameters.f90:26,435`), so in
/// the reference a bromine or an iodine silently gets a covalent radius of ZERO
/// and forms no bonds at all. That behaviour is transcribed here, because
/// changing it would move `N_ear` away from what the constants were fitted
/// against -- but it is not left silent:
/// [`elements_without_covalent_radius`] names the offending elements and the
/// report warns about them.
#[must_use]
pub fn bonds(atomic_numbers: &[u8], positions: &[[f64; 3]]) -> Vec<Vec<bool>> {
    let count = atomic_numbers.len();
    let radii: Vec<f64> = atomic_numbers
        .iter()
        .map(|&z| {
            COVALENT_RADII
                .get(usize::from(z).wrapping_sub(1))
                .copied()
                .unwrap_or(0.0)
        })
        .collect();
    let mut bonded = vec![vec![false; count]; count];
    for i in 0..count {
        for j in (i + 1)..count {
            let dx = positions[i][0] - positions[j][0];
            let dy = positions[i][1] - positions[j][1];
            let dz = positions[i][2] - positions[j][2];
            let distance = (dx * dx + dy * dy + dz * dz).sqrt();
            if distance <= (radii[i] + radii[j]) * BOND_SCALE {
                bonded[i][j] = true;
                bonded[j][i] = true;
            }
        }
    }
    bonded
}

/// The atomic numbers in the input that the reference's covalent-radius table
/// does not cover, de-duplicated and sorted.
///
/// An element in this list contributes no bonds, hence no rings and no
/// hydrogen-bond group, exactly as it does in the reference — which is a real
/// limitation of the model and therefore worth naming rather than absorbing.
#[must_use]
pub fn elements_without_covalent_radius(atomic_numbers: &[u8]) -> Vec<u8> {
    let mut missing: Vec<u8> = atomic_numbers
        .iter()
        .copied()
        .filter(|&z| usize::from(z) > COVALENT_RADII.len() || z == 0)
        .collect();
    missing.sort_unstable();
    missing.dedup();
    missing
}

/// Which atoms sit in a ring, and the effective ring-atom count `N_ear`
/// (`reference/cpcmx/src/cpcmx/bonding.f90:157`, `det_rings`).
///
/// `N_ear` counts `+1` for a ring atom carrying at least one non-ring
/// neighbour and `+2` for a ring atom whose neighbours are all in rings —
/// transcribed literally from `bonding.f90:180-195`, including the `+2` branch,
/// which fires when the neighbour scan reaches the last atom without having
/// found an exocyclic partner.
#[must_use]
pub fn ring_atoms(bonded: &[Vec<bool>]) -> (Vec<bool>, usize) {
    let in_ring: Vec<bool> = (0..bonded.len())
        .map(|atom| {
            // A cycle through this atom connects two distinct neighbours in the
            // graph with the atom removed. Breadth-first search finds the shortest
            // such path regardless of the order of atoms or branches.
            let neighbours = &bonded[atom];
            neighbours.iter().enumerate().any(|(first, &connected)| {
                if !connected {
                    return false;
                }
                let mut visited = vec![false; bonded.len()];
                visited[atom] = true;
                visited[first] = true;
                let mut pending = std::collections::VecDeque::from([(first, 1usize)]);
                while let Some((current, depth)) = pending.pop_front() {
                    if current != first && neighbours[current] {
                        return true;
                    }
                    if depth < RING_DEPTH_CUT {
                        for (next, &edge) in bonded[current].iter().enumerate() {
                            if edge && !visited[next] {
                                visited[next] = true;
                                pending.push_back((next, depth + 1));
                            }
                        }
                    }
                }
                false
            })
        })
        .collect();
    let effective = (0..bonded.len())
        .filter(|&atom| in_ring[atom])
        .map(|atom| {
            let exocyclic = bonded[atom].iter().zip(&in_ring).any(|(&edge, &ring)| edge && !ring);
            if exocyclic { 1 } else { 2 }
        })
        .sum();
    (in_ring, effective)
}

/// Per-atom hydrogen-bond grouping
/// (`reference/cpcmx/src/cpcmx/bonding.f90:110`, `hb_grouping`), corrected to
/// index atoms rather than segments — see
/// [`crate::solvation::sigma_profile::split_sigma`] for why that is a
/// deviation and why nothing energetic depends on it.
#[must_use]
pub fn hydrogen_bond_groups(atomic_numbers: &[u8], bonded: &[Vec<bool>]) -> Vec<HydrogenBondGroup> {
    let count = atomic_numbers.len();
    let mut groups = vec![HydrogenBondGroup::Nh; count];
    for atom in 0..count {
        if atomic_numbers[atom] == 1 {
            for other in 0..count {
                if !bonded[atom][other] {
                    continue;
                }
                if atomic_numbers[other] == 8 {
                    groups[atom] = HydrogenBondGroup::Oh;
                    groups[other] = HydrogenBondGroup::Oh;
                    break;
                } else if atomic_numbers[other] == 7 || atomic_numbers[other] == 9 {
                    groups[atom] = HydrogenBondGroup::Ot;
                    groups[other] = HydrogenBondGroup::Ot;
                    break;
                }
            }
        }
        if atomic_numbers[atom] == 8 {
            for other in 0..count {
                if bonded[atom][other] && atomic_numbers[other] == 1 {
                    groups[atom] = HydrogenBondGroup::Oh;
                    groups[other] = HydrogenBondGroup::Oh;
                    break;
                }
            }
            if groups[atom] == HydrogenBondGroup::Nh {
                groups[atom] = HydrogenBondGroup::Ot;
            }
        }
        if atomic_numbers[atom] == 7 || atomic_numbers[atom] == 9 {
            groups[atom] = HydrogenBondGroup::Ot;
        }
    }
    groups
}

/// The restoring-free-energy report — everything the CPCM-X non-electrostatic
/// half produces, in Hartree, with its provenance and its convergence.
#[derive(Clone, Debug)]
pub struct CosmoRsReport {
    /// Restoring free energy `ΔG_res = (Δμ + ω N_ear)/627.509` (Eh).
    pub restoring: f64,
    /// The solute chemical potential `Δμ` before the ring correction
    /// (kcal/mol) — reported because it is the quantity a COSMO-RS user reads.
    pub chemical_potential_kcal: f64,
    /// The ring correction `ω N_ear` (kcal/mol).
    pub ring_correction_kcal: f64,
    /// Effective ring atoms `N_ear`.
    pub effective_ring_atoms: usize,
    /// The σ-averaging correction `ΔG_cc` (Eh), `crs.f90:45-50`.
    pub averaging_correction: f64,
    /// The thermostatic part of `ΔG_is`, `−η R T` (Eh). The rest of `ΔG_is` is
    /// `E_COSMO − E_gas` and needs two SCF runs — see
    /// [`CosmoRsReport::warnings`].
    pub thermostatic: f64,
    /// Standard-state correction `ΔG_ss` (Eh).
    pub state: f64,
    /// Empirical shift `ΔG_shift` (Eh).
    pub shift: f64,
    /// Total cavity area (Å²) and total apparent surface charge (e) of the
    /// solute — the two conserved quantities the σ-profile reproduces.
    pub cavity_area: f64,
    /// Total apparent surface charge of the solute (e).
    pub cavity_charge: f64,
    /// The solute σ-profile, Å² per bin.
    pub profile: [f64; PROFILE_BINS],
    /// The split σ-profile `[NH, OH, OT]`, Å² per bin.
    pub split_profile: [[f64; PROFILE_BINS]; 3],
    /// How the solvent SAC solve ended.
    pub convergence: SacConvergence,
    /// Which constants were used, and what they were fitted to.
    pub provenance: ParameterProvenance,
    /// Which solvent σ-surface database was used.
    pub surface_provenance: &'static str,
    /// Solvent name.
    pub solvent: String,
    /// Diagnostics a caller must surface — the provenance transfer first.
    pub warnings: Vec<String>,
    /// Did everything that was computed converge?
    pub converged: bool,
}

impl CosmoRsReport {
    /// The sum of the terms this report actually computed (Eh).
    ///
    /// **This is NOT a complete ΔG_solv.** `ΔG_is`'s `E_COSMO − E_gas` leg is
    /// missing (it needs a conductor-limit SCF and a gas-phase SCF), and the
    /// CDS term lives in [`crate::solvation::smd`]. The report says so.
    #[must_use]
    pub fn partial_total(&self) -> f64 {
        self.restoring + self.averaging_correction + self.thermostatic + self.state + self.shift
    }
}

/// Inputs the restoring term needs from the electrostatic side.
#[derive(Clone, Debug)]
pub struct SoluteSurfaceInput<'a> {
    /// Conductor-limit (`ε = ∞`) cavity segments, in bohr.
    pub positions_bohr: &'a [[f64; 3]],
    /// Which atom each segment rides on.
    pub owners: &'a [usize],
    /// Segment areas in bohr².
    pub areas_bohr2: &'a [f64],
    /// Conductor-limit apparent surface charges `σ_k` (e).
    pub charges: &'a [f64],
    /// Solute potential on each segment (Eh/e), `(Bq)_k`.
    pub potentials: &'a [f64],
    /// Atomic numbers.
    pub atomic_numbers: &'a [u8],
    /// Atom positions in bohr.
    pub atom_positions_bohr: &'a [[f64; 3]],
}

/// Compute the CPCM-X restoring free energy.
///
/// Every number this returns rests on constants fitted to another method; the
/// returned [`CosmoRsReport::warnings`] carries that statement so a caller that
/// prints only the warnings still prints it.
pub fn restoring_free_energy(
    directory: impl Into<crate::parameters::ParameterSource>,
    solvent_name: &str,
    solute: &SoluteSurfaceInput<'_>,
    provenance: ParameterProvenance,
    temperature: f64,
) -> Result<CosmoRsReport> {
    let directory = directory.into();
    let catalogue = SolventCatalogue::load(&directory)?;
    let (canonical, _, _) = catalogue.resolve(solvent_name)?;
    let is_water = canonical == "water";
    let parameters = CosmoRsParameters::load(&directory, provenance, is_water)?;
    let solvent = load_solvent(&directory, &catalogue, solvent_name, parameters.rav)?;

    let raw_surface = SurfaceSegments::from_cavity(
        solute.owners,
        solute.positions_bohr,
        solute.areas_bohr2,
        solute.charges,
        solute.atomic_numbers,
        solute.atom_positions_bohr,
    )?;
    let cavity_area = raw_surface.total_area();
    let cavity_charge = raw_surface.total_charge();
    let raw_density: Vec<f64> = raw_surface
        .segments
        .iter()
        .map(|segment| segment.charge_density)
        .collect();
    let surface = raw_surface.with_averaging(parameters.rav)?;

    // ΔG_cc: the averaging correction, crs.f90:45-50. `pot` is on the Å length
    // scale in the reference (initialize.f90:117 multiplies by BtoA), so the
    // crate's Eh/bohr potential is scaled the same way.
    let mut ediel = 0.0f64;
    let mut ediel_averaged = 0.0f64;
    for (index, segment) in surface.segments.iter().enumerate() {
        let potential =
            solute.potentials[index] * crate::solvation::sigma_profile::BOHR_TO_ANGSTROM;
        ediel += segment.area * potential * raw_density[index];
        ediel_averaged += segment.area * potential * surface.averaged[index];
    }
    let averaging_correction = (ediel_averaged - ediel) / 2.0 * 0.8;

    let (solvent_potential, convergence) = converge_solvent_potential(
        &parameters,
        &solvent.surface,
        temperature,
        DEFAULT_MAX_CYCLES,
        DEFAULT_CONVERGENCE,
    )?;
    let chemical_potential_kcal = solute_chemical_potential(
        &parameters,
        &surface,
        &solvent.surface,
        &solvent_potential,
        temperature,
    );

    let bonded = bonds(solute.atomic_numbers, &surface.atom_positions);
    let uncovered = elements_without_covalent_radius(solute.atomic_numbers);
    let (_, effective_ring_atoms) = ring_atoms(&bonded);
    let ring_correction_kcal = parameters.omega * effective_ring_atoms as f64;
    let restoring = (chemical_potential_kcal + ring_correction_kcal) / HARTREE_TO_KCAL;

    let areas: Vec<f64> = surface
        .segments
        .iter()
        .map(|segment| segment.area)
        .collect();
    let profile = physical_sigma(&surface.averaged, &areas)?;
    let atom_groups = hydrogen_bond_groups(solute.atomic_numbers, &bonded);
    let segment_groups = segment_hydrogen_bond_groups(
        &surface.segments,
        &surface.averaged,
        &atom_groups,
        solute.atomic_numbers,
    );
    let split_profile = split_physical_sigma(&surface.averaged, &areas, &segment_groups)?;

    let thermostatic =
        -parameters.eta * GAS_CONSTANT_J * JOULE_TO_KCAL * temperature / HARTREE_TO_KCAL;
    let state = state_correction(solvent.density, solvent.molar_mass, temperature);

    let mut warnings = vec![
        format!(
            "[experimental] CPCM-X restoring free energy: the fitted constants are the '{}' set, \
             {}. No g-xTB-fitted set exists; refit with param_fit (docs/solvation.md).",
            provenance.tag(),
            provenance.description()
        ),
        "[experimental] CPCM-X solvent sigma-surfaces come from CPCM-X's DB/gtb (TURBOMOLE \
         ridft COSMO on a P-gTB density) -- a SEPARATE provenance from the fitted constants."
            .to_string(),
        "CPCM-X ideal-screening energy (E_COSMO - E_gas) is NOT included: it needs a \
         conductor-limit SCF and a gas-phase SCF. Only its thermostatic leg (-eta R T) is here."
            .to_string(),
    ];
    if !uncovered.is_empty() {
        warnings.push(format!(
            "CPCM-X: Z = {uncovered:?} are outside the reference's covalent-radius table \
             (initialize.f90:256 stops at titanium), so they form no bonds, sit in no ring \
             and carry no hydrogen-bond group -- the reference behaves the same way \
             (DICT_NULL = 0)"
        ));
    }
    if !convergence.converged {
        warnings.push(format!(
            "CPCM-X: the solvent segment potential did NOT converge in {} cycles (RMS residual \
             {:e} Eh against {:e})",
            convergence.cycles, convergence.residual, convergence.tolerance
        ));
    }

    Ok(CosmoRsReport {
        restoring,
        chemical_potential_kcal,
        ring_correction_kcal,
        effective_ring_atoms,
        averaging_correction,
        thermostatic,
        state,
        shift: parameters.shift / HARTREE_TO_KCAL,
        cavity_area,
        cavity_charge,
        profile,
        split_profile,
        convergence,
        provenance,
        surface_provenance: "CPCM-X DB/gtb (TURBOMOLE ridft COSMO on a P-gTB density)",
        solvent: solvent.name,
        warnings,
        converged: convergence.converged,
    })
}

/// Both non-electrostatic halves of CPCM-X, as one report.
#[derive(Clone, Debug)]
pub struct NonElectrostaticReport {
    /// The COSMO-RS restoring free energy and everything around it.
    pub cosmors: CosmoRsReport,
    /// The SMD/CDS term (Eh), when its inputs are available. `None` carries the
    /// reason in [`NonElectrostaticReport::cds_refusal`].
    pub cds: Option<f64>,
    /// The CDS gradient (Eh/bohr), when the term was computed.
    pub cds_gradient: Option<Vec<[f64; 3]>>,
    /// Why the CDS term was not computed, verbatim from its typed refusal.
    pub cds_refusal: Option<String>,
    /// Everything a caller must print. Starts with the provenance transfer.
    pub warnings: Vec<String>,
    /// Did the self-consistent part converge?
    pub converged: bool,
}

impl NonElectrostaticReport {
    /// The sum of the non-electrostatic terms that were actually computed (Eh).
    ///
    /// Not a complete `ΔG_solv`: see [`CosmoRsReport::partial_total`].
    #[must_use]
    pub fn total(&self) -> f64 {
        self.cosmors.partial_total() + self.cds.unwrap_or(0.0)
    }

    /// The report block a CLI or a Python caller prints, provenance first.
    ///
    /// Every run prints the transfer statement — that is the whole point of
    /// this function existing rather than each surface formatting its own.
    #[must_use]
    pub fn render(&self) -> String {
        let report = &self.cosmors;
        let mut lines = vec![
            "cpcmx non-electrostatic terms [EXPERIMENTAL]".to_string(),
            format!(
                "  solvent                {} ({} segments, {:.2} A^2 solute cavity)",
                report.solvent,
                report.profile.len(),
                report.cavity_area
            ),
            format!(
                "  restoring dG_res       {:>14.8} Eh   ({:.4} kcal/mol chem. potential, ring \
                 {:.4} kcal/mol over {} effective ring atoms)",
                report.restoring,
                report.chemical_potential_kcal,
                report.ring_correction_kcal,
                report.effective_ring_atoms
            ),
            format!(
                "  averaging dG_cc        {:>14.8} Eh",
                report.averaging_correction
            ),
            format!("  thermostatic -eta R T  {:>14.8} Eh", report.thermostatic),
            format!("  state dG_ss            {:>14.8} Eh", report.state),
            format!("  empirical shift        {:>14.8} Eh", report.shift),
        ];
        match (self.cds, &self.cds_refusal) {
            (Some(value), _) => lines.push(format!("  SMD/CDS dG_cds         {value:>14.8} Eh")),
            (None, Some(reason)) => {
                lines.push(format!("  SMD/CDS dG_cds         not computed: {reason}"));
            }
            (None, None) => {}
        }
        lines.push(format!(
            "  sum of the above       {:>14.8} Eh   (NOT a complete dG_solv -- the ideal-screening \
             E_COSMO - E_gas leg is missing)",
            self.total()
        ));
        lines.push(format!(
            "  SAC self-consistency   residual {:.3e} Eh vs tolerance {:.3e} Eh after {} cycles \
             ({})",
            report.convergence.residual,
            report.convergence.tolerance,
            report.convergence.cycles,
            if report.convergence.converged {
                "converged"
            } else {
                "NOT CONVERGED"
            }
        ));
        for warning in &self.warnings {
            lines.push(format!("  ! {warning}"));
        }
        lines.join("\n")
    }
}

/// Evaluate both non-electrostatic halves of CPCM-X on a converged geometry and
/// charge set.
///
/// This is the Rust library entry point (design §11c surface 1). It builds the
/// CONDUCTOR-limit cavity itself — see
/// [`crate::solvation::cpcm::conductor_surface_segments`] for why a finite-ε
/// surface would be wrong here — so it does not disturb the electrostatic
/// state the SCF converged.
///
/// **Nothing this returns enters the SCF energy or the force.** The terms are
/// post-SCF free-energy corrections; adding them to the total would make the
/// existing analytic gradient inconsistent with its own energy, which is the
/// failure mode the surrounding documentation is about.
pub fn non_electrostatic_free_energy(
    parameter_directory: impl Into<crate::parameters::ParameterSource>,
    model: &crate::solvation::AlpbModel,
    positions_bohr: &[[f64; 3]],
    atomic_numbers: &[u8],
    grid_size: usize,
    charges: &[f64],
    solvent_name: &str,
    provenance: ParameterProvenance,
    temperature: f64,
) -> Result<NonElectrostaticReport> {
    let directory = parameter_directory.into().solvation().join("cosmors");
    let segments = crate::solvation::cpcm::conductor_surface_segments(
        model,
        positions_bohr,
        atomic_numbers,
        grid_size,
        charges,
    )?;
    let owners: Vec<usize> = segments.iter().map(|segment| segment.owner).collect();
    let segment_positions: Vec<[f64; 3]> =
        segments.iter().map(|segment| segment.position).collect();
    let areas: Vec<f64> = segments.iter().map(|segment| segment.area).collect();
    let segment_charges: Vec<f64> = segments.iter().map(|segment| segment.charge).collect();
    let potentials: Vec<f64> = segments.iter().map(|segment| segment.potential).collect();

    let solute = SoluteSurfaceInput {
        positions_bohr: &segment_positions,
        owners: &owners,
        areas_bohr2: &areas,
        charges: &segment_charges,
        potentials: &potentials,
        atomic_numbers,
        atom_positions_bohr: positions_bohr,
    };
    let cosmors =
        restoring_free_energy(&directory, solvent_name, &solute, provenance, temperature)?;

    let (cds, cds_gradient, cds_refusal) = match crate::solvation::smd::cds_energy(
        &directory,
        provenance,
        solvent_name,
        atomic_numbers,
        positions_bohr,
        // CPCM-X's own SMD conventions (`smd.f90`: the probe is 0.4 BOHR, the
        // SASA grid is numsa's `grid_size(8)`), the same the full model uses,
        // so the report and the total agree on the CDS term.
        crate::solvation::smd_complete::SMD_PROBE_RADIUS_BOHR
            * crate::solvation::sigma_profile::BOHR_TO_ANGSTROM,
        crate::solvation::cpcmx::SMD_LEBEDEV_GRID,
    ) {
        Ok((energy, gradient)) => (Some(energy), Some(gradient), None),
        Err(GxtbError::NotImplemented { feature, .. }) => (None, None, Some(feature)),
        Err(other) => return Err(other),
    };

    let mut warnings = cosmors.warnings.clone();
    if let Some(reason) = &cds_refusal {
        warnings.push(format!("CPCM-X SMD/CDS term not computed: {reason}"));
    } else {
        warnings.push(format!(
            "[experimental] CPCM-X SMD/CDS surface tensions are the '{}' set, {}.",
            provenance.tag(),
            provenance.description()
        ));
    }
    let converged = cosmors.converged;
    Ok(NonElectrostaticReport {
        cosmors,
        cds,
        cds_gradient,
        cds_refusal,
        warnings,
        converged,
    })
}

/// The solvent-side inputs of the restoring free energy, loaded once.
///
/// All three are functions of the SOLVENT alone. That is not a convenience —
/// it is the reason `dG_res/dR` is a closed form: the SAC fixed point does not
/// move when the solute moves, so no derivative of a fixed point is needed.
#[derive(Clone, Debug)]
pub struct RestoringInputs {
    pub parameters: CosmoRsParameters,
    pub solvent: SurfaceSegments,
    pub solvent_potential: Vec<f64>,
    pub convergence: SacConvergence,
}

impl RestoringInputs {
    /// Resolve the solvent, load the fitted constants and converge the segment
    /// potential.
    pub fn load(
        directory: impl Into<crate::parameters::ParameterSource>,
        solvent_name: &str,
        provenance: ParameterProvenance,
        temperature: f64,
    ) -> Result<Self> {
        let directory = directory.into();
        let catalogue = SolventCatalogue::load(&directory)?;
        let (canonical, _, _) = catalogue.resolve(solvent_name)?;
        let is_water = canonical == "water";
        let parameters = CosmoRsParameters::load(&directory, provenance, is_water)?;
        let solvent = load_solvent(&directory, &catalogue, solvent_name, parameters.rav)?;
        let (solvent_potential, convergence) = converge_solvent_potential(
            &parameters,
            &solvent.surface,
            temperature,
            DEFAULT_MAX_CYCLES,
            DEFAULT_CONVERGENCE,
        )?;
        Ok(Self {
            parameters,
            solvent: solvent.surface,
            solvent_potential,
            convergence,
        })
    }
}

/// Everything the geometry chain of the restoring free energy needs, other
/// than the geometry itself.
pub struct RestoringContext<'a> {
    /// The CPCM cavity model (radii, grid) — the SAME one the electrostatic
    /// core uses.
    pub model: &'a crate::solvation::AlpbModel,
    pub atomic_numbers: &'a [u8],
    /// Atomic charges the cavity is polarized by, held FIXED while the nuclei
    /// move: this is the frozen-charge geometry derivative of the restoring
    /// term, the same convention the CPCM electrostatic gradient uses before
    /// the charge-response chain is added on top.
    pub charges: &'a [f64],
    pub grid_size: usize,
    pub parameters: &'a CosmoRsParameters,
    pub solvent: &'a SurfaceSegments,
    pub solvent_potential: &'a [f64],
    pub temperature: f64,
}

/// `(bohr to Angstrom)^2`, outside any `where f64: LhsOps<T>` scope (design §1.2).
#[inline]
fn angstrom2_per_bohr2() -> f64 {
    crate::solvation::sigma_profile::BOHR_TO_ANGSTROM
        * crate::solvation::sigma_profile::BOHR_TO_ANGSTROM
}

/// The restoring free energy of a SEEDED geometry, as a Jet.
///
/// One call evaluates the whole chain — conductor cavity, surface charge,
/// sigma-averaging, `E_kl`, `mu_solute` — in Jet arithmetic, so the derivative
/// coefficients of the returned value ARE the derivatives of the energy. The
/// order of the Jet decides how far up: `ORDER = 1` gives the gradient
/// components along the seeded directions, `ORDER = 2` also gives every mixed
/// second derivative among them.
fn seeded_energy<const D: usize, const ORDER: usize, const N: usize>(
    context: &RestoringContext<'_>,
    positions_bohr: &[[f64; 3]],
    dirs: &[Direction],
) -> Result<Jet<D, ORDER, N>> {
    let seeded = seed::<D, ORDER, N>(positions_bohr, None, dirs)?.positions;
    // Constant charges: this call is the FIXED-CHARGE geometry chain. The
    // charge-response leg of the post-SCF gradient comes from the same
    // function with the charges seeded instead.
    let charges: Vec<Jet<D, ORDER, N>> = context
        .charges
        .iter()
        .map(|charge| Jet::<D, ORDER, N>::constant(*charge))
        .collect();
    let surface = crate::solvation::cpcm::conductor_surface_jet::<D, ORDER, N>(
        context.model,
        &seeded,
        context.atomic_numbers,
        &charges,
        context.grid_size,
    )?;

    // bohr to Angstrom, and sigma = q/A, exactly as
    // `SurfaceSegments::from_cavity` does for the f64 path. The two must agree
    // or the fitted parameters mean something different here than they do
    // there.
    let scale = angstrom2_per_bohr2();
    let length = crate::solvation::sigma_profile::BOHR_TO_ANGSTROM;
    let mut segments = Vec::with_capacity(surface.owners.len());
    for index in 0..surface.owners.len() {
        let area = surface.areas[index] * scale;
        if !(area.value() > 0.0) || !area.value().is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "CPCM-X: cavity segment {index} has a non-physical area {} A^2",
                area.value()
            )));
        }
        let position = surface.positions[index];
        segments.push(Segment {
            owner: surface.owners[index],
            position: [
                position[0] * length,
                position[1] * length,
                position[2] * length,
            ],
            area,
            charge_density: surface.charges[index] / area,
        });
    }

    geometry_dependent_energy(
        context.parameters,
        &segments,
        &surface.potentials,
        context.solvent,
        context.solvent_potential,
        context.temperature,
    )
}

/// Read one derivative coefficient, turning the Jet order mismatch into a
/// typed error.
///
/// `Jet::derivative` returns `None` when the multi-index exceeds the order the
/// Jet was built with. At these call sites that cannot happen for any input —
/// it would mean the driver asked for a derivative it did not seed — so it is
/// a defect, and a defect gets a named error rather than an `expect`.
fn coefficient<const D: usize, const ORDER: usize, const N: usize>(
    energy: &Jet<D, ORDER, N>,
    index: &[u8; D],
) -> Result<f64> {
    energy.derivative(index).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "CPCM-X derivative driver: multi-index {index:?} exceeds Jet order {ORDER}"
        ))
    })
}

/// The restoring free energy with the CHARGES seeded, as a Jet.
///
/// Positions become constants and `charges[offset + d]` becomes Jet variable
/// `d`. The energy assembly is the same one [`seeded_energy`] calls, so the
/// derivative belongs to the energy by construction rather than by review.
fn charge_seeded_energy<const D: usize, const ORDER: usize, const N: usize>(
    context: &RestoringContext<'_>,
    positions_bohr: &[[f64; 3]],
    offset: usize,
) -> Result<Jet<D, ORDER, N>> {
    let positions: Vec<[Jet<D, ORDER, N>; 3]> = positions_bohr
        .iter()
        .map(|row| {
            [
                Jet::<D, ORDER, N>::constant(row[0]),
                Jet::<D, ORDER, N>::constant(row[1]),
                Jet::<D, ORDER, N>::constant(row[2]),
            ]
        })
        .collect();
    let charges: Vec<Jet<D, ORDER, N>> = context
        .charges
        .iter()
        .enumerate()
        .map(|(atom, charge)| {
            if atom >= offset && atom < offset + D {
                Jet::<D, ORDER, N>::variable(*charge, atom - offset)
            } else {
                Jet::<D, ORDER, N>::constant(*charge)
            }
        })
        .collect();

    let surface = crate::solvation::cpcm::conductor_surface_jet::<D, ORDER, N>(
        context.model,
        &positions,
        context.atomic_numbers,
        &charges,
        context.grid_size,
    )?;

    let scale = angstrom2_per_bohr2();
    let length = crate::solvation::sigma_profile::BOHR_TO_ANGSTROM;
    let mut segments = Vec::with_capacity(surface.owners.len());
    for index in 0..surface.owners.len() {
        let area = surface.areas[index] * scale;
        if !(area.value() > 0.0) || !area.value().is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "CPCM-X: cavity segment {index} has a non-physical area {} A^2",
                area.value()
            )));
        }
        let position = surface.positions[index];
        segments.push(Segment {
            owner: surface.owners[index],
            position: [
                position[0] * length,
                position[1] * length,
                position[2] * length,
            ],
            area,
            charge_density: surface.charges[index] / area,
        });
    }

    geometry_dependent_energy(
        context.parameters,
        &segments,
        &surface.potentials,
        context.solvent,
        context.solvent_potential,
        context.temperature,
    )
}

/// `dG_res/dq_A` in Hartree per electron, one entry per atom.
///
/// Three charges per call. This is what makes the restoring term usable as a
/// VARIATIONAL contribution: fed to the SCF as a charge potential it polarizes
/// the density, and the existing solvation machinery then carries it through
/// the gradient and the Hessian without a separate response chain.
pub fn charge_gradient_at(
    context: &RestoringContext<'_>,
    positions_bohr: &[[f64; 3]],
) -> Result<Vec<f64>> {
    let nat = context.charges.len();
    let mut gradient = vec![0.0f64; nat];
    let mut offset = 0usize;
    while offset < nat {
        let energy = charge_seeded_energy::<3, 1, 4>(context, positions_bohr, offset)?;
        for d in 0..3 {
            if offset + d >= nat {
                break;
            }
            let mut index = [0u8; 3];
            index[d] = 1;
            gradient[offset + d] = coefficient(&energy, &index)?;
        }
        offset += 3;
    }
    Ok(gradient)
}

/// The geometry-dependent restoring free energy in Hartree, with no
/// derivatives.
///
/// Deliberately routed through `seeded_energy` rather than through a second
/// assembly: a finite-difference gate is only evidence if it differences the
/// very function the analytic driver differentiates. The seeded directions are
/// irrelevant to the value, so the cheapest legal seed is used.
pub fn energy_at(context: &RestoringContext<'_>, positions_bohr: &[[f64; 3]]) -> Result<f64> {
    let nat = positions_bohr.len();
    let dirs: Vec<Direction> = (0..3)
        .map(|axis| crate::solvation::cpcm::unit_direction(nat, axis))
        .collect();
    Ok(seeded_energy::<3, 1, 4>(context, positions_bohr, &dirs)?.value())
}

/// `dG_res/dR` in Hartree per bohr, one row per atom.
///
/// Three directions and first order per call, so the cost is ONE conductor
/// cavity solve and one `mu_solute` assembly per ATOM, not per coordinate.
pub fn geometry_gradient_at(
    context: &RestoringContext<'_>,
    positions_bohr: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>> {
    let nat = positions_bohr.len();
    let mut gradient = vec![[0.0f64; 3]; nat];
    for atom in 0..nat {
        let dirs: Vec<Direction> = (0..3)
            .map(|axis| crate::solvation::cpcm::unit_direction(nat, 3 * atom + axis))
            .collect();
        let energy = seeded_energy::<3, 1, 4>(context, positions_bohr, &dirs)?;
        for axis in 0..3 {
            let mut index = [0u8; 3];
            index[axis] = 1;
            gradient[atom][axis] = coefficient(&energy, &index)?;
        }
    }
    Ok(gradient)
}

/// `d2G_res/dR2` in Hartree per bohr squared, `(3N, 3N)`.
///
/// Six directions and second order per call: seeding atom `a` three
/// coordinates together with atom `b` three gives the whole `a x b` block of
/// the Hessian from ONE evaluation, so the run is `N(N+1)/2` evaluations
/// rather than `(3N)^2`.
///
/// The `a == b` call is NOT the same shape as the others and is handled
/// separately: it seeds one atom three coordinates TWICE, so the mixed
/// `(i, 3+j)` coefficients belong to a duplicated direction set and are not
/// the self block. The self block is the `(i, j)` coefficient of the first
/// three directions.
///
/// Nothing is symmetrized. Both the `a x b` and the `b x a` entries are
/// written from the same evaluation, so a caller that wants the assembly own
/// residual measures it by computing a pair in two orders.
pub fn geometry_hessian_at(
    context: &RestoringContext<'_>,
    positions_bohr: &[[f64; 3]],
) -> Result<Vec<Vec<f64>>> {
    let nat = positions_bohr.len();
    let n = 3 * nat;
    let mut hessian = vec![vec![0.0f64; n]; n];
    for a in 0..nat {
        for b in a..nat {
            let dirs: Vec<Direction> = (0..3)
                .map(|axis| crate::solvation::cpcm::unit_direction(nat, 3 * a + axis))
                .chain((0..3).map(|axis| crate::solvation::cpcm::unit_direction(nat, 3 * b + axis)))
                .collect();
            let energy = seeded_energy::<6, 2, 28>(context, positions_bohr, &dirs)?;
            if a == b {
                for i in 0..3 {
                    for j in 0..3 {
                        let mut index = [0u8; 6];
                        index[i] += 1;
                        index[j] += 1;
                        hessian[3 * a + i][3 * a + j] = coefficient(&energy, &index)?;
                    }
                }
            } else {
                for i in 0..3 {
                    for j in 0..3 {
                        let mut index = [0u8; 6];
                        index[i] += 1;
                        index[3 + j] += 1;
                        let value = coefficient(&energy, &index)?;
                        hessian[3 * a + i][3 * b + j] = value;
                        hessian[3 * b + j][3 * a + i] = value;
                    }
                }
            }
        }
    }
    Ok(hessian)
}

/// The geometry gradient of the restoring free energy.
///
/// Not implemented, and deliberately a typed refusal rather than a finite
/// difference: `dΔG_res/dR` needs `dμ/dR` of a fixed point, the derivative of
/// the σ-averaging kernel, and `dσ/dR` of the conductor-limit cavity charges.
/// The term is not added to the SCF energy, so no production force is
/// inconsistent with an energy that contains it.
pub fn geometry_gradient() -> Result<Vec<[f64; 3]>> {
    Err(GxtbError::NotImplemented {
        feature: "the geometry gradient of the CPCM-X restoring free energy".to_string(),
        stage: "the CPCM-X restoration term (design §11b (vi))".to_string(),
    })
}

/// The default CPCM-X data directory under a parameter directory.
#[must_use]
pub fn data_directory(parameter_directory: impl AsRef<Path>) -> PathBuf {
    parameter_directory.as_ref().join("solvation/cosmors")
}

#[cfg(test)]
mod tests {

    /// `softplus` must be differentiable AT EXACTLY ZERO, which is where the
    /// stable two-branch form is most likely to be wrong.
    ///
    /// The hinge this helper smooths is `sigma_a − sigma_b`, a difference of
    /// two charges: exactly zero is not an exotic input, it is what a
    /// symmetric pair gives. The obvious stable rewriting
    /// `x.max_f64(0.0) + (−x.abs()).exp().ln_1p()` is wrong there and only
    /// there — `abs` returns `self` at 0 (slope +1) while `max_f64` returns the
    /// constant (slope 0), so the two half-kinks add and the Jet reports
    /// `−1/2` for a derivative whose value is `+1/2`. An audit measured that
    ///; this pins the corrected form.
    ///
    /// The reference is the logistic `σ(x) = 1/(1 + e^{−x})`, `softplus′ = σ`,
    /// evaluated independently here.
    #[test]
    fn the_softplus_derivative_is_right_at_exactly_zero() {
        use crate::jet::Jet;
        let logistic = |x: f64| 1.0 / (1.0 + (-x).exp());
        // Both signed zeros, and points either side small enough that a
        // one-sided formula would still look right.
        for x in [
            -1.0e-3_f64,
            -1.0e-300,
            -0.0,
            0.0,
            1.0e-300,
            1.0e-3,
            0.75,
            -0.75,
        ] {
            let seeded = Jet::<1, 4, 5>::variable(x, 0);
            let value = softplus(seeded);
            let slope = value.derivative(&[1]).expect("first-order coefficient");
            let reference = logistic(x);
            let error = (slope - reference).abs();
            eprintln!(
                "softplus'({x:+.3e}) jet {slope:.17e} logistic {reference:.17e} err {error:.3e}"
            );
            assert!(
                error <= 1.0e-15,
                "softplus' at x = {x:+.3e} is {slope:.17e}, the logistic says {reference:.17e}"
            );
        }
        // And the VALUE at zero, which the broken form got right — so this
        // assertion alone would not have caught it.
        let at_zero = softplus(Jet::<1, 4, 5>::variable(0.0, 0));
        assert!(
            (at_zero.value() - std::f64::consts::LN_2).abs() <= 1.0e-15,
            "softplus(0) must be ln 2, got {}",
            at_zero.value()
        );
    }
    use super::*;

    fn directory() -> PathBuf {
        PathBuf::from("data/parameters/solvation/cosmors")
    }

    fn parameters() -> CosmoRsParameters {
        CosmoRsParameters::load(directory(), ParameterProvenance::Gtb, true).unwrap()
    }

    #[test]
    fn embedded_solvent_surfaces_match_every_external_field() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/parameters");
        let directory = root.join("solvation/cosmors/segments");
        let embedded = crate::parameters::ParameterSource::Standard(PathBuf::from("solvation/cosmors/segments"));
        let mut count = 0;
        for entry in std::fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            let raw = parse_solvent_surface(&std::fs::read_to_string(&path).unwrap(), &path).unwrap();
            let packed = embedded.join(path.file_name().unwrap()).load().unwrap();
            let native = packed_solvent_surface(&packed).unwrap();
            assert_eq!(native.atomic_numbers, raw.atomic_numbers, "{path:?}");
            assert_eq!(native.segments.len(), raw.segments.len(), "{path:?}");
            for (a, b) in native.atom_positions.iter().zip(&raw.atom_positions) {
                assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits), "{path:?}");
            }
            for (a, b) in native.segments.iter().zip(&raw.segments) {
                assert_eq!(a.owner, b.owner, "{path:?}");
                assert_eq!(a.position.map(f64::to_bits), b.position.map(f64::to_bits), "{path:?}");
                assert_eq!(a.area.to_bits(), b.area.to_bits(), "{path:?}");
                assert_eq!(a.charge_density.to_bits(), b.charge_density.to_bits(), "{path:?}");
            }
            count += 1;
        }
        assert_eq!(count, 88);
    }

    #[test]
    fn segment_fixed_point_and_solute_survive_unrepresentable_boltzmann_factors() {
        let mut maximum_potential_error = 0.0_f64;
        let mut maximum_residual = 0.0_f64;
        let mut maximum_solute_error = 0.0_f64;
        for offset in [-800.0_f64, 0.0, 800.0] {
            for gap in [0.0_f64, 2.0, 20.0] {
                let expected = 0.5 * (offset + 2.0_f64.ln() - (-gap).exp().ln_1p());
                for (areas, types) in [
                    (vec![1.0, 1.0], vec![0, 1]),
                    (vec![0.125, 1.0, 0.25, 0.625], vec![0, 1, 0, 0]),
                    (vec![0.625, 0.25, 1.0, 0.125], vec![0, 0, 1, 0]),
                ] {
                    let interaction =
                        |i: usize, j: usize| offset + gap * f64::from(types[i] != types[j]);
                    let tolerance = 2.0e-12 * HARTREE_TO_KCAL;
                    let (potential, report) =
                        converge_segment_potential(&areas, 1.0, 500, tolerance, interaction)
                            .unwrap();
                    assert!(report.converged && report.residual <= report.tolerance);
                    let activities: Vec<_> = areas
                        .iter()
                        .zip(&potential)
                        .map(|(area, mu)| area.ln() + mu)
                        .collect();
                    let area = 2.0_f64.ln();
                    let residual =
                        segment_potential_residual(area, &activities, &potential, 1.0, interaction);
                    assert!((residual - report.residual).abs() <= 8.0 * f64::EPSILON);
                    for (i, &mu) in potential.iter().enumerate() {
                        let mut shifted_partition = 0.0;
                        for (j, a) in areas.iter().enumerate() {
                            // Shift by the exact analytic root rather than the
                            // running maximum from the production summation.
                            shifted_partition += a
                                * (potential[j] - expected - gap * f64::from(types[i] != types[j]))
                                    .exp();
                        }
                        let independent = offset - expected + (2.0 / shifted_partition).ln();
                        maximum_potential_error =
                            maximum_potential_error.max((mu - expected).abs());
                        maximum_residual = maximum_residual.max((mu - independent).abs());
                    }
                    let solute: Vec<_> = areas
                        .iter()
                        .map(|&area| Segment {
                            owner: 0,
                            position: [0.0; 3],
                            area,
                            charge_density: 0.0,
                        })
                        .collect();
                    let chemical_potential = solute_segment_chemical_potential(
                        &solute,
                        area,
                        &activities,
                        1.0,
                        interaction,
                    );
                    maximum_solute_error =
                        maximum_solute_error.max((chemical_potential - 2.0 * expected).abs());
                }
            }
        }
        assert!(
            maximum_potential_error < 1.0e-9
                && maximum_residual < 1.0e-10
                && maximum_solute_error < 2.0e-9
        );
        assert!((-800.0_f64).exp() == 0.0 && 800.0_f64.exp().is_infinite());
        let _ = converge_segment_potential(&[0.0, 1.0], 1.0, 100, 1.0e-9, |_, _| 800.0).unwrap();
        assert!(converge_segment_potential(&[0.0, 0.0], 1.0, 100, 1.0e-9, |_, _| 0.0).is_err());
        eprintln!(
            "SAC maximum potential error {maximum_potential_error:.3e}, independent residual {maximum_residual:.3e}, solute error {maximum_solute_error:.3e}"
        );
    }

    #[test]
    fn solute_potential_remains_finite_for_large_segment_interactions() {
        let p = CosmoRsParameters::load(directory(), ParameterProvenance::Xtb, true).unwrap();
        let surface = |sigma: f64| SurfaceSegments {
            segments: vec![Segment { owner: 0, position: [0.0; 3], area: 1.0, charge_density: sigma }],
            atomic_numbers: vec![1],
            atom_positions: vec![[0.0; 3]],
            averaged: vec![sigma],
            orthogonalized: vec![sigma * (1.0 - 0.816)],
        };
        let solute = surface(0.1);
        let solvent = surface(0.0);
        let beta = p.beta(DEFAULT_TEMPERATURE);
        for offset in [0.0, 900.0, -900.0] {
            let actual = solute_chemical_potential(&p, &solute, &solvent, &[offset], DEFAULT_TEMPERATURE);
            let expected = 28.951591901591865 - beta * offset;
            assert!((actual - expected).abs() < 2e-13, "{offset}: {actual} versus {expected}");
        }
        // At equal log weights the analytic first and second derivatives are
        // the mean and variance of the two slopes, including under extreme offsets.
        use crate::jet::Jet;
        for offset in [-1000.0, 0.0, 1000.0] {
            let x = Jet::<1, 2, 3>::variable(0.0, 0);
            let partition = log_sum_exp([x + offset, -x + offset].into_iter());
            assert!((partition.value() - (offset + 2.0_f64.ln())).abs() < 1e-13);
            assert!(partition.derivative(&[1]).unwrap().abs() < 1e-14);
            assert!((partition.derivative(&[2]).unwrap() - 1.0).abs() < 1e-14);
        }
    }

    /// HARD gate: `E_dd` is symmetric under exchanging its two segments — the
    /// identity that the acceptor/donor selection must not break.
    #[test]
    fn the_pair_interaction_is_symmetric() {
        let parameters = parameters();
        let samples = [
            (0.012, -0.004),
            (-0.018, 0.009),
            (0.0, 0.0),
            (0.009005_45, -0.009005_45),
            (0.03, -0.03),
            (-0.001, -0.002),
        ];
        let mut worst = 0.0f64;
        for (index, &(sigma_a, sigma_t_a)) in samples.iter().enumerate() {
            for &(sigma_b, sigma_t_b) in samples.iter().skip(index) {
                let forward =
                    interaction_energy(&parameters, sigma_a, sigma_t_a, sigma_b, sigma_t_b);
                let reverse =
                    interaction_energy(&parameters, sigma_b, sigma_t_b, sigma_a, sigma_t_a);
                worst = worst.max((forward - reverse).abs());
            }
        }
        assert!(worst <= 0.0, "E_dd asymmetry: {worst:e} kcal/mol");
    }

    /// The hydrogen-bond leg is non-vacuous in the fixture above: at least one
    /// pair straddles ±σ_hb so that `max(0,·)·min(0,·)` is non-zero. Without
    /// this the symmetry gate would only be testing the misfit term.
    #[test]
    fn the_hydrogen_bond_leg_is_exercised() {
        let parameters = parameters();
        let with_hb = interaction_energy(&parameters, 0.03, 0.0, -0.03, 0.0);
        let misfit_only = {
            let sum = 0.03 + -0.03;
            0.5 * parameters.aprime * sum * sum
        };
        assert!(
            (with_hb - misfit_only).abs() > 1.0,
            "the hydrogen-bond leg contributes {:e} kcal/mol -- the symmetry gate is vacuous",
            (with_hb - misfit_only).abs()
        );
        assert!(with_hb < 0.0, "a donor/acceptor pair must stabilize");
    }

    /// The hydrogen-bond leg vanishes when both densities sit inside ±σ_hb —
    /// the threshold has to be a threshold.
    #[test]
    fn the_hydrogen_bond_leg_vanishes_inside_the_threshold() {
        let parameters = parameters();
        let inside = parameters.shb.abs() * 0.5;
        let value = interaction_energy(&parameters, inside, 0.0, -inside, 0.0);
        let sum = 0.0;
        let misfit = 0.5 * parameters.aprime * sum * (sum + parameters.fcorr * 0.0);
        assert!(
            (value - misfit).abs() <= 1.0e-18,
            "a sub-threshold pair still hydrogen-bonds: {:e}",
            (value - misfit).abs()
        );
    }

    /// Both shipped parameter sets, both solvent classes, load and validate.
    #[test]
    fn every_shipped_parameter_set_loads() {
        for provenance in [ParameterProvenance::Gtb, ParameterProvenance::Xtb] {
            for water in [true, false] {
                let set = CosmoRsParameters::load(directory(), provenance, water)
                    .unwrap_or_else(|error| panic!("{:?}/{water}: {error}", provenance));
                assert!(set.rav > 0.0);
                assert!(set.aeff > 0.0);
            }
        }
    }

    /// The gtb and xtb sets are genuinely different numbers — a gate against
    /// accidentally shipping one file twice, which would make the provenance
    /// statement a lie.
    #[test]
    fn the_two_parameter_sets_differ() {
        let gtb = CosmoRsParameters::load(directory(), ParameterProvenance::Gtb, true).unwrap();
        let xtb = CosmoRsParameters::load(directory(), ParameterProvenance::Xtb, true).unwrap();
        assert!((gtb.rav - xtb.rav).abs() > 1.0e-6);
        assert!((gtb.aeff - xtb.aeff).abs() > 1.0);
    }

    #[test]
    fn shipped_punctuated_aliases_resolve_without_accepting_split_fragments() {
        let catalogue = SolventCatalogue::load(directory()).expect("shipped solvent catalogue");
        for (alias, canonical) in [
            ("1,2,3,4-tetrahydronaphthalene", "tetralin"),
            ("1,2,3-trimethylbenzene", "trimethylbenzene"),
            ("1,3,5-trimethylbenzene", "mesitylene"),
            ("2,2,4-trimethylpentane", "isooctane"),
            ("1-iodohexadecane", "hexadecyliodide"),
        ] {
            let resolved = catalogue
                .resolve(alias)
                .unwrap_or_else(|error| panic!("shipped alias {alias}: {error}"));
            assert_eq!(resolved.0, canonical, "canonical solvent for {alias}");
        }
        for fragment in ["1", "2", "3"] {
            assert!(
                catalogue.resolve(fragment).is_err(),
                "a fragment of a comma-containing alias must not resolve: {fragment}"
            );
        }
    }

    /// Every shipped solvent surface loads, is σ-averaged, and has a positive
    /// area — a transcription slip in any of the 88 files is caught once.
    #[test]
    fn every_shipped_solvent_surface_loads() {
        let catalogue = SolventCatalogue::load(directory()).unwrap();
        let parameters = parameters();
        assert!(catalogue.names().len() >= 80, "{}", catalogue.names().len());
        for name in catalogue.names() {
            let solvent = load_solvent(directory(), &catalogue, name, parameters.rav)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(solvent.surface.total_area() > 0.0, "{name}");
            assert!(solvent.density > 0.0, "{name}");
            assert!(solvent.molar_mass > 0.0, "{name}");
            assert_eq!(
                solvent.surface.averaged.len(),
                solvent.surface.segments.len(),
                "{name}"
            );
        }
    }

    /// HARD gate: the σ-profile of every shipped solvent conserves area and
    /// charge. This is the identity on REAL data rather than on a fixture.
    #[test]
    fn every_shipped_solvent_profile_conserves_area_and_charge() {
        let catalogue = SolventCatalogue::load(directory()).unwrap();
        let parameters = parameters();
        let mut worst_area = 0.0f64;
        let mut worst_charge = 0.0f64;
        for name in catalogue.names() {
            let solvent = load_solvent(directory(), &catalogue, name, parameters.rav).unwrap();
            let areas: Vec<f64> = solvent
                .surface
                .segments
                .iter()
                .map(|segment| segment.area)
                .collect();
            let profile = crate::solvation::sigma_profile::single_sigma(&solvent.surface.averaged, &areas).unwrap();
            let area: f64 = areas.iter().sum();
            let binned: f64 = profile.iter().sum();
            worst_area = worst_area.max((binned - area).abs() / area);
            let charge: f64 = areas
                .iter()
                .zip(solvent.surface.averaged.iter())
                .map(|(&a, &s)| a * s)
                .sum();
            let binned_charge: f64 = profile
                .iter()
                .enumerate()
                .map(|(bin, &value)| {
                    crate::solvation::sigma_profile::profile_bin_centre(bin) * value
                })
                .sum();
            // Normalized by Sum |A_k sigma_k|, not by the total: a NEUTRAL
            // molecule's total screening charge is ~0 by Gauss, so a relative
            // error against it would divide by nothing.
            let scale: f64 = areas
                .iter()
                .zip(solvent.surface.averaged.iter())
                .map(|(&a, &s)| (a * s).abs())
                .sum();
            worst_charge = worst_charge.max((binned_charge - charge).abs() / scale);
        }
        assert!(worst_area <= 1.0e-13, "profile area drift {worst_area:e}");
        assert!(
            worst_charge <= 1.0e-13,
            "profile charge drift {worst_charge:e}"
        );
    }

    /// HARD gate: the solvent SAC solve converges on water to its stated
    /// tolerance, and the residual is REPORTED rather than assumed.
    #[test]
    fn the_solvent_sac_converges_on_water() {
        let catalogue = SolventCatalogue::load(directory()).unwrap();
        let parameters = parameters();
        let solvent = load_solvent(directory(), &catalogue, "water", parameters.rav).unwrap();
        let (potential, convergence) = converge_solvent_potential(
            &parameters,
            &solvent.surface,
            DEFAULT_TEMPERATURE,
            DEFAULT_MAX_CYCLES,
            DEFAULT_CONVERGENCE,
        )
        .unwrap();
        assert!(
            convergence.converged,
            "not converged after {} cycles, residual {:e}",
            convergence.cycles, convergence.residual
        );
        assert!(
            convergence.residual <= convergence.tolerance,
            "residual {:e} > tolerance {:e}",
            convergence.residual,
            convergence.tolerance
        );
        assert!(potential.iter().all(|value| value.is_finite()));
    }

    /// The converged `μ` satisfies its own fixed-point equation — the residual
    /// of the EQUATION, not of the iteration, which is what "self-consistent"
    /// actually means. A damped iteration can report a small step while sitting
    /// away from the solution, and this is the gate that would catch it.
    #[test]
    fn the_converged_potential_satisfies_its_fixed_point() {
        let catalogue = SolventCatalogue::load(directory()).unwrap();
        let parameters = parameters();
        let solvent = load_solvent(directory(), &catalogue, "water", parameters.rav).unwrap();
        let (potential, _) = converge_solvent_potential(
            &parameters,
            &solvent.surface,
            DEFAULT_TEMPERATURE,
            DEFAULT_MAX_CYCLES,
            DEFAULT_CONVERGENCE,
        )
        .unwrap();
        let residual = converged_potential_residual(
            &parameters,
            &solvent.surface,
            &potential,
            DEFAULT_TEMPERATURE,
        );
        assert!(
            residual <= DEFAULT_CONVERGENCE / HARTREE_TO_KCAL,
            "fixed-point residual of the converged potential: {residual:e}"
        );
    }

    #[test]
    fn an_exhausted_iteration_reports_the_returned_potentials_residual() {
        let catalogue = SolventCatalogue::load(directory()).unwrap();
        let parameters = parameters();
        let solvent = load_solvent(directory(), &catalogue, "water", parameters.rav).unwrap();
        let (potential, status) = converge_solvent_potential(
            &parameters, &solvent.surface, DEFAULT_TEMPERATURE, 1, DEFAULT_CONVERGENCE,
        ).unwrap();
        let independent = converged_potential_residual(
            &parameters, &solvent.surface, &potential, DEFAULT_TEMPERATURE,
        );
        assert!(!status.converged);
        assert_eq!(status.cycles, 1);
        assert!((status.residual - independent).abs() < 2e-14);
    }

    /// The SHAPE of the convergence test, pinned in code rather than in a
    /// comment: `residual <= tolerance` rejects a NaN, and the inverted
    /// spelling `!(residual > tolerance)` would have ACCEPTED it. This is the
    /// trap development record §6 records, and it is cheap to make unmistakable.
    #[test]
    fn the_convergence_test_shape_rejects_a_nan() {
        let tolerance = 1.0e-7f64;
        let residual = f64::NAN;
        assert!(
            !(residual <= tolerance),
            "the convergence test must not accept a NaN residual"
        );
        assert!(
            !(residual > tolerance),
            "the inverted spelling accepts a NaN -- which is why it is not used"
        );
    }

    /// The divergence guard is written so a NaN FAILS. Feeding the solver a
    /// NaN density must produce a typed error, never a "converged" verdict.
    #[test]
    fn a_nan_surface_is_refused_rather_than_converged() {
        let catalogue = SolventCatalogue::load(directory()).unwrap();
        let parameters = parameters();
        let mut solvent = load_solvent(directory(), &catalogue, "water", parameters.rav).unwrap();
        solvent.surface.averaged[0] = f64::NAN;
        let outcome = converge_solvent_potential(
            &parameters,
            &solvent.surface,
            DEFAULT_TEMPERATURE,
            DEFAULT_MAX_CYCLES,
            DEFAULT_CONVERGENCE,
        );
        assert!(outcome.is_err(), "a NaN surface produced a verdict");
    }

    /// The ideal-mixing limit: at `λ = 0` the chemical potential is exactly the
    /// area-weighted segment average `β Σ_j A_j μ_sol(j)`, and a solute
    /// IDENTICAL to the solvent must reproduce the solvent's own converged
    /// potential segment for segment — the documented limit of the model.
    #[test]
    fn a_solute_identical_to_the_solvent_reproduces_the_solvent_potential() {
        let catalogue = SolventCatalogue::load(directory()).unwrap();
        let parameters = parameters();
        let solvent = load_solvent(directory(), &catalogue, "water", parameters.rav).unwrap();
        let (potential, _) = converge_solvent_potential(
            &parameters,
            &solvent.surface,
            DEFAULT_TEMPERATURE,
            DEFAULT_MAX_CYCLES,
            DEFAULT_CONVERGENCE,
        )
        .unwrap();
        // compute_solute evaluated on the solvent itself IS iterate_solvent's
        // right-hand side, so the result must be the converged μ again.
        let beta = parameters.beta(DEFAULT_TEMPERATURE);
        let surface = &solvent.surface;
        let total_area: f64 = surface.segments.iter().map(|segment| segment.area).sum();
        let mut worst = 0.0f64;
        let mut area_weighted = 0.0f64;
        for j in 0..surface.segments.len() {
            let mut accumulator = 0.0f64;
            for (i, segment) in surface.segments.iter().enumerate() {
                let energy = interaction_energy(
                    &parameters,
                    surface.averaged[j],
                    surface.orthogonalized[j],
                    surface.averaged[i],
                    surface.orthogonalized[i],
                );
                accumulator += segment.area * (-energy / beta + potential[i]).exp();
            }
            let value = -(accumulator / total_area).ln();
            worst = worst.max((value - potential[j]).abs());
            area_weighted += surface.segments[j].area * value;
        }
        assert!(worst <= 1.0e-6, "self-consistency of the limit: {worst:e}");

        // With λ = 0 the chemical potential is exactly that area-weighted sum.
        let mut zero_lambda = parameters;
        zero_lambda.lambda = 0.0;
        let chemical = solute_chemical_potential(
            &zero_lambda,
            surface,
            surface,
            &potential,
            DEFAULT_TEMPERATURE,
        );
        let error = (chemical - beta * area_weighted).abs() / beta.abs().max(1e-30);
        assert!(error <= 1.0e-8, "λ = 0 ideal-mixing limit: {error:e}");
    }

    /// The `λ` (combinatorial / ideal-mixing) term has the analytic form
    /// `−λ R T ln A_solvent`: it is exactly LINEAR in `λ` and vanishes at
    /// `λ = 0`. Both limits are checked, because the term's only job is to be
    /// that expression.
    #[test]
    fn the_combinatorial_term_is_linear_in_lambda_and_vanishes_at_zero() {
        let catalogue = SolventCatalogue::load(directory()).unwrap();
        let parameters = parameters();
        let solvent = load_solvent(directory(), &catalogue, "water", parameters.rav).unwrap();
        let (potential, _) = converge_solvent_potential(
            &parameters,
            &solvent.surface,
            DEFAULT_TEMPERATURE,
            DEFAULT_MAX_CYCLES,
            DEFAULT_CONVERGENCE,
        )
        .unwrap();
        let surface = &solvent.surface;
        let total_area: f64 = surface.segments.iter().map(|segment| segment.area).sum();
        let expected_slope =
            -GAS_CONSTANT_J * JOULE_TO_KCAL * DEFAULT_TEMPERATURE * total_area.ln();
        let mut base = parameters;
        base.lambda = 0.0;
        let at_zero =
            solute_chemical_potential(&base, surface, surface, &potential, DEFAULT_TEMPERATURE);
        for lambda in [0.14, -0.23, 1.0] {
            let mut shifted = parameters;
            shifted.lambda = lambda;
            let value = solute_chemical_potential(
                &shifted,
                surface,
                surface,
                &potential,
                DEFAULT_TEMPERATURE,
            );
            let slope = (value - at_zero) / lambda;
            let error = (slope - expected_slope).abs() / expected_slope.abs();
            assert!(error <= 1.0e-12, "λ = {lambda}: slope error {error:e}");
        }
    }

    /// The standard-state correction is `−R T ln(ρ V_m / M)`, so it is exactly
    /// zero when `ρ V_m = M` — an analytic limit rather than a fitted number.
    #[test]
    fn the_state_correction_vanishes_at_its_reference_point() {
        let temperature = DEFAULT_TEMPERATURE;
        let molar_volume = GAS_CONSTANT_J * temperature / 100.0;
        let density = 1000.0;
        let mass = density * molar_volume;
        let value = state_correction(density, mass, temperature);
        assert!(value.abs() <= 1.0e-18, "state correction: {value:e} Eh");
        // And it is monotone decreasing in the density (more solvent per litre
        // means a larger entropy of compression).
        let denser = state_correction(density * 2.0, mass, temperature);
        assert!(denser < value, "{denser:e} !< {value:e}");
    }

    #[test]
    fn branched_rings_obey_the_size_cutoff_under_permutation() {
        for size in [12usize, 13] {
            let angle = std::f64::consts::TAU / size as f64;
            let radius = 0.7 / (angle / 2.0).sin();
            let mut positions: Vec<[f64; 3]> = (0..size)
                .map(|k| {
                    let phase = angle * k as f64;
                    [radius * phase.cos(), radius * phase.sin(), 0.0]
                })
                .collect();
            positions.push([radius + 1.4, 0.0, 0.0]);
            let elements = vec![6; size + 1];
            for _ in 0..=size {
                for reverse in [false, true] {
                    let mut permuted = positions.clone();
                    if reverse {
                        permuted.reverse();
                    }
                    let graph = bonds(&elements, &permuted);
                    let (membership, effective) = ring_atoms(&graph);
                    for (&in_ring, point) in membership.iter().zip(&permuted) {
                        assert_eq!(in_ring, size == 12 && point[0] < radius + 1.0);
                    }
                    assert_eq!(effective, if size == 12 { 23 } else { 0 });
                }
                positions.rotate_left(1);
            }
        }
    }

    /// Ring detection: benzene's six carbons are all ring atoms, each with one
    /// exocyclic hydrogen, so `N_ear = 6` under `bonding.f90:180-195`.
    #[test]
    fn benzene_has_six_effective_ring_atoms() {
        // Å, planar regular hexagon with C–H along the radius.
        let mut atomic_numbers = vec![6u8; 6];
        atomic_numbers.extend(std::iter::repeat_n(1u8, 6));
        let mut positions = Vec::new();
        for index in 0..6 {
            let angle = std::f64::consts::TAU * index as f64 / 6.0;
            positions.push([1.39 * angle.cos(), 1.39 * angle.sin(), 0.0]);
        }
        for index in 0..6 {
            let angle = std::f64::consts::TAU * index as f64 / 6.0;
            positions.push([2.47 * angle.cos(), 2.47 * angle.sin(), 0.0]);
        }
        let bonded = bonds(&atomic_numbers, &positions);
        let (in_ring, effective) = ring_atoms(&bonded);
        assert_eq!(in_ring.iter().filter(|value| **value).count(), 6);
        assert_eq!(effective, 6);
    }

    /// A linear chain has no ring, so the ring correction is exactly zero —
    /// the non-vacuity partner of the benzene gate.
    #[test]
    fn a_chain_has_no_effective_ring_atoms() {
        let atomic_numbers = vec![6u8, 6, 6, 6];
        let positions: Vec<[f64; 3]> = (0..4)
            .map(|index| [1.53 * index as f64, 0.0, 0.0])
            .collect();
        let bonded = bonds(&atomic_numbers, &positions);
        let (in_ring, effective) = ring_atoms(&bonded);
        assert!(in_ring.iter().all(|value| !value));
        assert_eq!(effective, 0);
    }

    /// The bond predicate is symmetric — the property the reference's own
    /// `det_bonds` loses by reading `elements(i)` twice.
    #[test]
    fn the_bond_predicate_is_symmetric() {
        let atomic_numbers = vec![8u8, 1, 1, 6, 17];
        let positions = vec![
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
            [1.9, 0.4, 0.0],
            [3.0, 1.2, 0.3],
        ];
        let bonded = bonds(&atomic_numbers, &positions);
        for i in 0..atomic_numbers.len() {
            for j in 0..atomic_numbers.len() {
                assert_eq!(bonded[i][j], bonded[j][i], "({i},{j})");
            }
        }
        assert!(bonded[0][1] && bonded[0][2], "water O-H not detected");
    }

    /// An element outside the reference's covalent-radius table gets the
    /// reference's own zero radius (so it forms no bonds), and is NAMED by
    /// `elements_without_covalent_radius` rather than absorbed silently.
    #[test]
    fn a_heavy_element_gets_the_references_zero_radius_and_is_named() {
        let missing = elements_without_covalent_radius(&[26u8, 26, 35, 6]);
        assert_eq!(missing, vec![26, 35]);
        // and such an atom forms no bonds, exactly as DICT_NULL makes it do.
        let bonded = bonds(&[26u8, 26], &[[0.0; 3], [2.0, 0.0, 0.0]]);
        assert!(!bonded[0][1] && !bonded[1][0]);
    }

    /// The gradient is a typed deferral naming its roadmap stage, never a
    /// finite difference.
    #[test]
    fn the_gradient_is_a_typed_deferral() {
        let error = geometry_gradient().unwrap_err();
        match error {
            GxtbError::NotImplemented { stage, .. } => {
                assert!(stage.contains("the CPCM-X restoration term"))
            }
            other => panic!("{other}"),
        }
    }
}
