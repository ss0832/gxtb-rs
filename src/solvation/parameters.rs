// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! ALPB solvent parameter loading and solvent-name resolution.
//!
//! The TSV files under `data/parameters/solvation/` are a 1:1 transcription of
//! the `gbsa_parameter` records in xtb's `param_alpb_<solvent>.fh` includes
//! (GPL-3.0-or-later), holding the RAW values in the units the Fortran source
//! stores them. Every unit conversion lives in [`RawAlpbParameters::to_model`],
//! mirroring xtb's `paramToModel` — one boundary, so a value can be traced from
//! the source file to the runtime model without hunting for scale factors.
//!
//! The solvation directory is a SUBdirectory of `data/parameters/`, and the
//! main [`crate::parameters::ParameterStore`] loader is non-recursive: solvent
//! parameters are never picked up implicitly, only by explicit request. That is
//! deliberate — a solvent is a physical choice, not a default.
//!
//! # Provenance and applicability
//!
//! These values were FITTED for GFN2 Mulliken charges. g-xTB's charges are not
//! GFN2's, so the model is `[experimental]` here: the functional form is exact,
//! the parameterization is borrowed. This is stated in the docs and at runtime
//! rather than buried, because a solvation free energy that is quietly off by a
//! few kcal/mol is worse than one the user knows to treat as indicative.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::error::{GxtbError, Result};
use crate::parameters::ParameterStore;

/// Number of elements the xtb solvent tables cover (Z = 1..94).
pub const ALPB_MAX_ELEMENT: usize = 94;

/// The raw `gbsa_parameter` record as transcribed, in the SOURCE units.
#[derive(Clone, Debug)]
pub struct RawAlpbParameters {
    /// Solvent dielectric constant (dimensionless).
    pub epsv: f64,
    /// Solvent molar mass (g/mol).
    pub smass: f64,
    /// Solvent density (g/cm³).
    pub rhos: f64,
    /// Born radius scaling (`c1`, dimensionless).
    pub born_scale: f64,
    /// Solvent probe radius (Å).
    pub probe_radius: f64,
    /// Constant free-energy shift (kcal/mol).
    pub gshift: f64,
    /// Born radius offset (`soset`, Å).
    pub born_offset: f64,
    /// ALPB `alpha` field parameter as stored (0 in the transcribed records —
    /// the ALPB constant `0.571412` is a MODEL constant, not a per-solvent one).
    pub alpha_field: f64,
    /// Per-element surface tension scaling (`gamscale`).
    pub gamscale: Vec<f64>,
    /// Per-element descreening parameter (`sx`).
    pub descreening: Vec<f64>,
    /// Per-element hydrogen-bond strength (`tmp`).
    pub hbond: Vec<f64>,
}

/// D3 van-der-Waals radii (Å as stored) used for the Born and SASA spheres.
#[derive(Clone, Debug)]
pub struct VdwRadii {
    pub angstrom: Vec<f64>,
}

fn scalar(store: &ParameterStore, name: &str, source: &str) -> Result<f64> {
    let values = store.float_array(name).map_err(|_| {
        GxtbError::InvalidInput(format!("ALPB parameters ({source}): missing '{name}'"))
    })?;
    match values.len() {
        1 => Ok(values[0]),
        other => Err(GxtbError::InvalidInput(format!(
            "ALPB parameters ({source}): '{name}' must be a single value, found {other}"
        ))),
    }
}

fn per_element(store: &ParameterStore, name: &str, source: &str) -> Result<Vec<f64>> {
    let values = store.float_array(name).map_err(|_| {
        GxtbError::InvalidInput(format!("ALPB parameters ({source}): missing '{name}'"))
    })?;
    if values.len() != ALPB_MAX_ELEMENT {
        return Err(GxtbError::InvalidInput(format!(
            "ALPB parameters ({source}): '{name}' must cover Z = 1..{ALPB_MAX_ELEMENT}, found {} \
             entries",
            values.len()
        )));
    }
    Ok(values.to_vec())
}

impl RawAlpbParameters {
    /// Read a solvent record from an already-loaded store.
    ///
    /// `source` is only used to make the error messages name the file the user
    /// actually pointed at, which matters most for `--alpb-params` where the
    /// file is theirs and the schema error is theirs to fix.
    pub fn from_store(store: &ParameterStore, source: &str) -> Result<Self> {
        Ok(Self {
            epsv: scalar(store, "alpb_epsv", source)?,
            smass: scalar(store, "alpb_smass", source)?,
            rhos: scalar(store, "alpb_rhos", source)?,
            born_scale: scalar(store, "alpb_born_scale", source)?,
            probe_radius: scalar(store, "alpb_probe_rad", source)?,
            gshift: scalar(store, "alpb_gshift", source)?,
            born_offset: scalar(store, "alpb_born_offset", source)?,
            alpha_field: scalar(store, "alpb_alpha_field", source)?,
            gamscale: per_element(store, "alpb_gamscale", source)?,
            descreening: per_element(store, "alpb_descreening", source)?,
            hbond: per_element(store, "alpb_hbond", source)?,
        })
    }

    /// Read a solvent record from a TSV file (the `--alpb-params PATH` route).
    pub fn from_tsv(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let store = ParameterStore::from_tsv_file(path)?;
        Self::from_store(&store, &path.display().to_string())
    }

    /// Physical sanity of a record, checked once at load rather than in the
    /// inner loops. A negative dielectric constant or a zero probe radius is a
    /// transcription error, and it produces NaNs a long way from its cause.
    pub fn validate(&self, source: &str) -> Result<()> {
        let refuse = |what: &str, value: f64| {
            Err(GxtbError::InvalidInput(format!(
                "ALPB parameters ({source}): {what} = {value} is not physical"
            )))
        };
        if !(self.epsv > 1.0) || !self.epsv.is_finite() {
            // ε = 1 is vacuum, where the Born term is identically zero and the
            // model is a no-op — refused as a likely mistake rather than run.
            return refuse("dielectric constant", self.epsv);
        }
        if !(self.probe_radius > 0.0) || !self.probe_radius.is_finite() {
            return refuse("probe radius", self.probe_radius);
        }
        if !(self.born_scale > 0.0) || !self.born_scale.is_finite() {
            return refuse("Born scaling", self.born_scale);
        }
        if !(self.smass > 0.0) || !(self.rhos > 0.0) {
            return refuse("solvent mass/density", self.smass.min(self.rhos));
        }
        for (index, value) in self.descreening.iter().enumerate() {
            if !value.is_finite() {
                return refuse(&format!("descreening[Z={}]", index + 1), *value);
            }
        }
        Ok(())
    }
}

impl VdwRadii {
    /// Load the D3 radii table that the Born and SASA spheres are built from.
    pub fn from_directory(directory: impl Into<crate::parameters::ParameterSource>) -> Result<Self> {
        let asset = directory.into().join("vdw_rad_d3.tsv");
        let store = asset.load()?;
        let path = asset.path();
        let angstrom = store
            .float_array("vdw_rad_d3")
            .map_err(|_| {
                GxtbError::InvalidInput(format!(
                    "ALPB: '{}' does not define vdw_rad_d3",
                    path.display()
                ))
            })?
            .to_vec();
        if angstrom.len() != ALPB_MAX_ELEMENT {
            return Err(GxtbError::InvalidInput(format!(
                "ALPB: vdw_rad_d3 must cover Z = 1..{ALPB_MAX_ELEMENT}, found {}",
                angstrom.len()
            )));
        }
        Ok(Self { angstrom })
    }
}

/// Canonical solvent names, and the aliases that resolve to them.
///
/// Aliases exist because the xtb file names are not what a chemist types:
/// `ch2cl2` is dichloromethane, `woctanol` is wet octanol. Matching is
/// case-insensitive and ignores spaces, hyphens and underscores, so
/// `"Ethyl Acetate"`, `"ethyl-acetate"` and `"ethylacetate"` are one solvent.
/// Unknown names are refused with the full list rather than silently falling
/// back to water.
fn alias_table() -> BTreeMap<&'static str, &'static str> {
    let mut table = BTreeMap::new();
    for (alias, canonical) in [
        ("h2o", "water"),
        ("dichloromethane", "ch2cl2"),
        ("methylenechloride", "ch2cl2"),
        ("dcm", "ch2cl2"),
        ("chloroform", "chcl3"),
        ("carbondisulfide", "cs2"),
        ("carbondisulphide", "cs2"),
        ("dimethylformamide", "dmf"),
        ("dimethylsulfoxide", "dmso"),
        ("dimethylsulphoxide", "dmso"),
        ("tetrahydrofuran", "thf"),
        ("diethylether", "ether"),
        ("ethoxyethane", "ether"),
        ("furan", "furane"),
        ("wetoctanol", "woctanol"),
        ("octanolwet", "woctanol"),
        ("acetonitril", "acetonitrile"),
        ("mecn", "acetonitrile"),
        ("meoh", "methanol"),
        ("etoh", "ethanol"),
        ("14dioxane", "dioxane"),
        ("nitromethan", "nitromethane"),
    ] {
        table.insert(alias, canonical);
    }
    table
}

fn normalize(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Every solvent shipped with the crate, in the order they are listed to the
/// user.
pub const BUILTIN_SOLVENTS: [&str; 25] = [
    "acetone",
    "acetonitrile",
    "aniline",
    "benzaldehyde",
    "benzene",
    "ch2cl2",
    "chcl3",
    "cs2",
    "dioxane",
    "dmf",
    "dmso",
    "ethanol",
    "ether",
    "ethylacetate",
    "furane",
    "hexadecane",
    "hexane",
    "methanol",
    "nitromethane",
    "octanol",
    "phenol",
    "thf",
    "toluene",
    "water",
    "woctanol",
];

/// Resolve a user-supplied solvent name to the shipped TSV path.
pub fn resolve_solvent_path(directory: impl AsRef<Path>, name: &str) -> Result<PathBuf> {
    Ok(directory.as_ref().join(solvent_filename(name)?))
}

pub(super) fn solvent_filename(name: &str) -> Result<String> {
    let normalized = normalize(name);
    let canonical = alias_table()
        .get(normalized.as_str())
        .copied()
        .unwrap_or(normalized.as_str());
    let matched = BUILTIN_SOLVENTS
        .iter()
        .find(|candidate| normalize(candidate) == canonical);
    let Some(solvent) = matched else {
        return Err(GxtbError::InvalidInput(format!(
            "unknown solvent '{name}'. Available: {}. Use --alpb-params PATH for a solvent \
             outside this set (see the TSV schema in the docs)",
            BUILTIN_SOLVENTS.join(", ")
        )));
    };
    Ok(format!("alpb_{solvent}.tsv"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solvation_directory() -> PathBuf {
        PathBuf::from("data/parameters/solvation")
    }

    /// Every shipped solvent must load and pass validation. This is the gate
    /// that a transcription slip in ANY of the 25 files is caught once, rather
    /// than by whoever first tries that solvent.
    #[test]
    fn every_builtin_solvent_loads_and_validates() {
        for solvent in BUILTIN_SOLVENTS {
            let path = resolve_solvent_path(solvation_directory(), solvent)
                .unwrap_or_else(|error| panic!("{solvent}: {error}"));
            let raw = RawAlpbParameters::from_tsv(&path)
                .unwrap_or_else(|error| panic!("{solvent}: {error}"));
            raw.validate(solvent)
                .unwrap_or_else(|error| panic!("{solvent}: {error}"));
            assert_eq!(raw.gamscale.len(), ALPB_MAX_ELEMENT, "{solvent}");
            assert_eq!(raw.descreening.len(), ALPB_MAX_ELEMENT, "{solvent}");
            assert_eq!(raw.hbond.len(), ALPB_MAX_ELEMENT, "{solvent}");
        }
    }

    /// Spot-check a few dielectric constants against their literature values.
    ///
    /// A transcription that shifted a column or dropped a record would still
    /// pass the structural checks above; ε is the one number in the record a
    /// reader can verify independently, so it is the one worth pinning.
    #[test]
    fn dielectric_constants_match_the_expected_solvents() {
        for (solvent, expected) in [
            ("water", 80.2),
            ("dmso", 46.68),
            ("acetonitrile", 37.5),
            ("methanol", 32.7),
            ("chcl3", 4.81),
            ("hexane", 1.88),
        ] {
            let path = resolve_solvent_path(solvation_directory(), solvent).expect("path");
            let raw = RawAlpbParameters::from_tsv(&path).expect("load");
            assert!(
                (raw.epsv - expected).abs() < 1.0e-9,
                "{solvent}: dielectric constant {} != {expected}",
                raw.epsv
            );
        }
    }

    #[test]
    fn solvent_names_resolve_through_aliases_and_punctuation() {
        let directory = solvation_directory();
        for name in ["water", "WATER", "H2O", "h2o"] {
            let path = resolve_solvent_path(&directory, name).expect(name);
            assert!(path.ends_with("alpb_water.tsv"), "{name} -> {path:?}");
        }
        for name in [
            "ethylacetate",
            "Ethyl Acetate",
            "ethyl-acetate",
            "ETHYL_ACETATE",
        ] {
            let path = resolve_solvent_path(&directory, name).expect(name);
            assert!(
                path.ends_with("alpb_ethylacetate.tsv"),
                "{name} -> {path:?}"
            );
        }
        for name in ["dichloromethane", "DCM", "ch2cl2"] {
            let path = resolve_solvent_path(&directory, name).expect(name);
            assert!(path.ends_with("alpb_ch2cl2.tsv"), "{name} -> {path:?}");
        }
    }

    /// An unknown solvent must be REFUSED with the list, never defaulted.
    ///
    /// Silently falling back to water would produce a complete, plausible
    /// solvation free energy for the wrong solvent — the failure mode with the
    /// worst ratio of harm to detectability.
    #[test]
    fn unknown_solvents_are_refused_with_the_available_list() {
        let error = resolve_solvent_path(solvation_directory(), "supercriticalxenon")
            .expect_err("unknown solvent must be refused");
        let message = error.to_string();
        assert!(message.contains("unknown solvent"), "{message}");
        assert!(
            message.contains("water"),
            "the list must be shown: {message}"
        );
        assert!(message.contains("--alpb-params"), "{message}");
    }

    #[test]
    fn vdw_radii_load_for_every_covered_element() {
        let radii = VdwRadii::from_directory(solvation_directory()).expect("radii");
        assert_eq!(radii.angstrom.len(), ALPB_MAX_ELEMENT);
        for (index, value) in radii.angstrom.iter().enumerate() {
            assert!(
                *value > 0.0 && value.is_finite(),
                "Z = {}: radius {value} is not physical",
                index + 1
            );
        }
        // Hydrogen is the smallest sphere in the D3 table; a shifted column
        // would break this ordering without breaking any structural check.
        assert!(
            radii.angstrom[0] < radii.angstrom[5],
            "H must be smaller than C"
        );
    }

    /// A malformed custom file must fail at LOAD with a message naming the file
    /// and the missing key — not at the first inner-loop NaN.
    #[test]
    fn a_custom_file_missing_a_key_is_refused_at_load() {
        let text = "name\tkind\tindex0\tvalue\nalpb_epsv\tfloat64\t0\t80.2\n";
        let store = ParameterStore::from_tsv_str(text).expect("store");
        let error = RawAlpbParameters::from_store(&store, "custom.tsv")
            .expect_err("an incomplete record must be refused");
        let message = error.to_string();
        assert!(message.contains("custom.tsv"), "{message}");
        assert!(message.contains("missing"), "{message}");
    }

    /// Vacuum (ε = 1) makes the Born term identically zero, so it is refused as
    /// a likely mistake rather than run as an expensive no-op.
    #[test]
    fn a_vacuum_dielectric_constant_is_refused() {
        let path = resolve_solvent_path(solvation_directory(), "water").expect("path");
        let mut raw = RawAlpbParameters::from_tsv(path).expect("load");
        raw.epsv = 1.0;
        assert!(raw.validate("test").is_err());
        raw.epsv = -3.0;
        assert!(raw.validate("test").is_err());
    }
}
