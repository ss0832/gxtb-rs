// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Datasets for NN-xTB training: preparation, validation and ingestion.
//!
//! # Two shapes, one manifest
//!
//! Training data for a semi-empirical model comes in two shapes, and they are
//! not interchangeable:
//!
//! * a **frame** dataset — structures each carrying their own reference
//!   properties (total energy, forces, dipole, polarizability,
//!   magnetizability). This is what a molecular-dynamics or single-point
//!   labelling run produces, and it is an extended-XYZ file.
//! * a **reaction** dataset — structures with no absolute reference at all,
//!   plus reactions that combine them with integer stoichiometry against a
//!   reference reaction energy. This is the GMTKN55 shape, and it is the one
//!   WTMAD-2 is defined over.
//!
//! Both are described by the same `manifest.toml`, so one `--dataset` flag
//! covers both and `dataset check` can validate either.
//!
//! ```toml
//! [dataset]
//! name = "example-mini"
//! kind = "reaction"          # or "frame"
//! energy_unit = "kcal/mol"   # reaction references only; default "hartree"
//! # frames = "frames.xyz"    # kind = "frame" only
//!
//! [[subset]]                 # kind = "reaction" only, one block per subset
//! name = "REACT3"
//! structures = "REACT3/structures"
//! reactions = "REACT3/reactions.csv"
//! ```
//!
//! # `reactions.csv`
//!
//! One reaction per line, `#` comments and blank lines ignored:
//!
//! ```text
//! # system,coeff,system,coeff,...,ref_energy
//! ch4,-1,ch3,1,h,1,105.0
//! ```
//!
//! An ODD field count: pairs of `(system, integer coefficient)` followed by the
//! reference. `system` is the STEM of a file in the subset's `structures`
//! directory (`ch4` → `ch4.xyz`).
//!
//! The coefficients are integers on purpose. A CSV column read as `f64` turns
//! a mistyped `0.5` into a reaction that is silently half of the one the author
//! meant, and no gate downstream can see it.
//!
//! # Units, converted once
//!
//! `energy_unit` applies to the reaction references and is converted to HARTREE
//! at ingestion — the crate's native unit — and never again. Frame energies in
//! extended XYZ are Hartree by the format's own convention here. Every number a
//! report prints carries its unit.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::error::{GxtbError, Result};
use crate::molecule::{CoordinateUnit, Molecule};

use super::metrics::{HARTREE_PER_KCAL, SubsetEnergies, Wtmad2Report, hartree_to_kcal, wtmad2};
use super::train::{Reaction, Sample, Subset, TrainingSet, load_extxyz};

// ---------------------------------------------------------------------------
// The manifest
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    dataset: DatasetSection,
    #[serde(default)]
    subset: Vec<SubsetSection>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DatasetSection {
    name: String,
    kind: String,
    #[serde(default)]
    energy_unit: Option<String>,
    #[serde(default)]
    frames: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SubsetSection {
    name: String,
    structures: PathBuf,
    reactions: PathBuf,
}

/// Which shape a manifest describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatasetKind {
    /// Structures with their own references.
    Frame,
    /// Structures plus reactions.
    Reaction,
}

/// The energy unit a manifest's reaction references are written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnergyUnit {
    /// Hartree, the crate's native unit.
    Hartree,
    /// kcal/mol, the unit GMTKN55 and most reaction benchmarks publish.
    KcalPerMole,
}

impl EnergyUnit {
    fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "hartree" | "eh" | "au" | "a.u." => Ok(Self::Hartree),
            "kcal/mol" | "kcal" | "kcalpermol" | "kcal_per_mol" => Ok(Self::KcalPerMole),
            other => Err(GxtbError::InvalidInput(format!(
                "unknown energy_unit '{other}'; implemented: hartree, kcal/mol"
            ))),
        }
    }

    /// The factor that takes this unit to Hartree.
    pub fn to_hartree(self) -> f64 {
        match self {
            Self::Hartree => 1.0,
            Self::KcalPerMole => HARTREE_PER_KCAL,
        }
    }

    /// The spelling a manifest uses.
    pub fn name(self) -> &'static str {
        match self {
            Self::Hartree => "hartree",
            Self::KcalPerMole => "kcal/mol",
        }
    }
}

/// Load a dataset from its manifest.
///
/// Relative paths inside the manifest resolve against the manifest's own
/// directory, so a dataset directory can be moved or copied whole.
pub fn load(manifest_path: impl AsRef<Path>) -> Result<TrainingSet> {
    let manifest_path = manifest_path.as_ref();
    let text = std::fs::read_to_string(manifest_path).map_err(|e| {
        GxtbError::InvalidInput(format!(
            "cannot read dataset manifest {}: {e}",
            manifest_path.display()
        ))
    })?;
    let manifest: Manifest = toml::from_str(&text)
        .map_err(|e| GxtbError::InvalidInput(format!("{}: {e}", manifest_path.display())))?;
    let root = manifest_path.parent().unwrap_or(Path::new("."));

    let kind = match manifest.dataset.kind.trim().to_ascii_lowercase().as_str() {
        "frame" | "frames" => DatasetKind::Frame,
        "reaction" | "reactions" => DatasetKind::Reaction,
        other => {
            return Err(GxtbError::InvalidInput(format!(
                "{}: unknown dataset kind '{other}'; implemented: frame, reaction",
                manifest_path.display()
            )));
        }
    };
    let unit = match &manifest.dataset.energy_unit {
        Some(name) => EnergyUnit::parse(name)?,
        None => EnergyUnit::Hartree,
    };

    match kind {
        DatasetKind::Frame => {
            if !manifest.subset.is_empty() {
                return Err(GxtbError::InvalidInput(format!(
                    "{}: a frame dataset carries no [[subset]] blocks — subsets exist to group \
                     REACTIONS for WTMAD-2, and a frame dataset has none",
                    manifest_path.display()
                )));
            }
            let frames = manifest.dataset.frames.as_ref().ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "{}: kind = \"frame\" needs a `frames = \"...\"` extended-XYZ file",
                    manifest_path.display()
                ))
            })?;
            let samples = load_extxyz(root.join(frames))?;
            Ok(TrainingSet::from_samples(manifest.dataset.name, samples))
        }
        DatasetKind::Reaction => {
            if manifest.dataset.frames.is_some() {
                return Err(GxtbError::InvalidInput(format!(
                    "{}: kind = \"reaction\" takes its structures from the [[subset]] blocks, \
                     not from a `frames` file",
                    manifest_path.display()
                )));
            }
            if manifest.subset.is_empty() {
                return Err(GxtbError::InvalidInput(format!(
                    "{}: a reaction dataset needs at least one [[subset]] block",
                    manifest_path.display()
                )));
            }
            load_reactions(&manifest, root, unit)
        }
    }
}

fn load_reactions(manifest: &Manifest, root: &Path, unit: EnergyUnit) -> Result<TrainingSet> {
    let mut samples: Vec<Sample> = Vec::new();
    let mut subsets: Vec<Subset> = Vec::new();
    let mut reactions: Vec<Reaction> = Vec::new();
    // `subset/system` is the key: two subsets may legitimately both have a
    // `h2o.xyz`, and merging them would make one subset's geometry stand in
    // for the other's.
    let mut index_of: BTreeMap<String, usize> = BTreeMap::new();

    for (subset_index, section) in manifest.subset.iter().enumerate() {
        if manifest
            .subset
            .iter()
            .take(subset_index)
            .any(|earlier| earlier.name == section.name)
        {
            return Err(GxtbError::InvalidInput(format!(
                "duplicate subset name '{}'; WTMAD-2 keys its weights on the name, so two \
                 subsets sharing one would be indistinguishable in the report",
                section.name
            )));
        }
        subsets.push(Subset {
            name: section.name.clone(),
        });
        let structures = root.join(&section.structures);
        let csv = root.join(&section.reactions);
        let rows = read_reaction_rows(&csv)?;
        if rows.is_empty() {
            return Err(GxtbError::InvalidInput(format!(
                "{}: subset '{}' has no reactions; an empty subset contributes nothing to \
                 WTMAD-2 while still appearing in the report",
                csv.display(),
                section.name
            )));
        }
        for row in rows {
            let mut terms = Vec::with_capacity(row.terms.len());
            for (system, coefficient) in &row.terms {
                let key = format!("{}/{}", section.name, system);
                let index = match index_of.get(&key) {
                    Some(index) => *index,
                    None => {
                        let path = structures.join(format!("{system}.xyz"));
                        let molecule = Molecule::from_xyz_file(&path, CoordinateUnit::Angstrom)
                            .map_err(|e| {
                                GxtbError::InvalidInput(format!(
                                    "{}:{}: reaction names the system '{system}', whose \
                                     structure {} could not be read: {e}",
                                    csv.display(),
                                    row.line,
                                    path.display()
                                ))
                            })?;
                        let index = samples.len();
                        samples.push(Sample {
                            molecule,
                            energy: None,
                            forces: None,
                            dipole: None,
                            polarizability: None,
                            magnetizability: None,
                            label: key.clone(),
                        });
                        index_of.insert(key, index);
                        index
                    }
                };
                terms.push((index, *coefficient));
            }
            reactions.push(Reaction {
                label: format!("{}:{}", section.name, row.line),
                subset: subset_index,
                terms,
                reference: row.reference * unit.to_hartree(),
            });
        }
    }
    Ok(TrainingSet {
        name: manifest.dataset.name.clone(),
        samples,
        subsets,
        reactions,
        // A freshly loaded set IS the full dataset, so it computes its own
        // WTMAD-2 weight basis; only a split half carries one.
        subset_weights: Vec::new(),
    })
}

/// One parsed `reactions.csv` row.
struct ReactionRow {
    line: usize,
    terms: Vec<(String, i32)>,
    reference: f64,
}

fn read_reaction_rows(path: &Path) -> Result<Vec<ReactionRow>> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        GxtbError::InvalidInput(format!("cannot read reactions {}: {e}", path.display()))
    })?;
    let mut rows = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        // A header line, if the author wrote one.
        if number == 1
            && fields
                .last()
                .is_some_and(|f| f.eq_ignore_ascii_case("ref_energy"))
        {
            continue;
        }
        if fields.len() < 3 || fields.len().is_multiple_of(2) {
            return Err(GxtbError::InvalidInput(format!(
                "{}:{number}: a reaction is (system, coefficient) pairs followed by the \
                 reference energy, so the field count is ODD and at least 3; this row has {}",
                path.display(),
                fields.len()
            )));
        }
        let mut terms = Vec::with_capacity(fields.len() / 2);
        for pair in fields[..fields.len() - 1].chunks(2) {
            let system = pair[0];
            if system.is_empty() {
                return Err(GxtbError::InvalidInput(format!(
                    "{}:{number}: empty system name",
                    path.display()
                )));
            }
            // INTEGER, parsed as one: `0.5` must fail here rather than
            // truncate into a reaction that is half the one the author wrote.
            let coefficient: i32 = pair[1].parse().map_err(|_| {
                GxtbError::InvalidInput(format!(
                    "{}:{number}: stoichiometric coefficient '{}' for '{system}' is not an \
                     integer. A fractional coefficient read from a CSV silently rescales the \
                     reaction and nothing downstream can see it",
                    path.display(),
                    pair[1]
                ))
            })?;
            if coefficient == 0 {
                return Err(GxtbError::InvalidInput(format!(
                    "{}:{number}: '{system}' has coefficient 0; a species that does not take \
                     part is a typo, not a term",
                    path.display()
                )));
            }
            terms.push((system.to_string(), coefficient));
        }
        if terms.len() < 2 {
            return Err(GxtbError::InvalidInput(format!(
                "{}:{number}: a reaction needs at least two species",
                path.display()
            )));
        }
        let reference_field = fields[fields.len() - 1];
        let reference: f64 = reference_field.parse().map_err(|_| {
            GxtbError::InvalidInput(format!(
                "{}:{number}: reference energy '{reference_field}' is not a number",
                path.display()
            ))
        })?;
        if !reference.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "{}:{number}: reference energy {reference} is not finite",
                path.display()
            )));
        }
        rows.push(ReactionRow {
            line: number,
            terms,
            reference,
        });
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// What `dataset check` found.
#[derive(Clone, Debug)]
pub struct CheckReport {
    /// Dataset name.
    pub name: String,
    /// Frame or reaction.
    pub kind: DatasetKind,
    /// Structures.
    pub structures: usize,
    /// Elements present, ascending.
    pub elements: Vec<u8>,
    /// How many structures carry each reference kind.
    pub labels: BTreeMap<&'static str, usize>,
    /// Charges that appear, with counts.
    pub charges: BTreeMap<i32, usize>,
    /// Multiplicities that appear, with counts.
    pub multiplicities: BTreeMap<u8, usize>,
    /// The WTMAD-2 reference summary, for a reaction dataset.
    pub wtmad2: Option<Wtmad2Report>,
}

impl CheckReport {
    /// The block `dataset check` prints.
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "dataset '{}' ({:?}): {} structures\n",
            self.name, self.kind, self.structures
        ));
        let symbols: Vec<String> = self
            .elements
            .iter()
            .map(|z| {
                crate::molecule::element_symbol(*z)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("Z{z}"))
            })
            .collect();
        out.push_str(&format!(
            "  elements ({}): {}\n",
            self.elements.len(),
            symbols.join(" ")
        ));
        out.push_str(&format!(
            "  charges: {}\n",
            self.charges
                .iter()
                .map(|(charge, count)| format!("{charge} x{count}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        out.push_str(&format!(
            "  multiplicities: {}\n",
            self.multiplicities
                .iter()
                .map(|(m, count)| format!("{m} x{count}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        if self.labels.is_empty() {
            out.push_str("  per-structure references: none (reaction dataset)\n");
        } else {
            out.push_str("  per-structure references:\n");
            for (name, count) in &self.labels {
                out.push_str(&format!(
                    "    {name:<16} {count} / {} structures\n",
                    self.structures
                ));
            }
        }
        if let Some(report) = &self.wtmad2 {
            out.push_str("  reactions, per subset:\n");
            out.push_str(&report.render());
        }
        out
    }
}

/// Validate a loaded dataset and summarise it.
///
/// Everything that would otherwise fail on frame 947 of an overnight run fails
/// here instead, naming the offending row.
pub fn check(set: &TrainingSet) -> Result<CheckReport> {
    if set.samples.is_empty() {
        return Err(GxtbError::InvalidInput(format!(
            "dataset '{}' contains no structures",
            set.name
        )));
    }
    let mut labels: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut charges: BTreeMap<i32, usize> = BTreeMap::new();
    let mut multiplicities: BTreeMap<u8, usize> = BTreeMap::new();
    for sample in &set.samples {
        for (name, present) in [
            ("energy", sample.energy.is_some()),
            ("forces", sample.forces.is_some()),
            ("dipole", sample.dipole.is_some()),
            ("polarizability", sample.polarizability.is_some()),
            ("magnetizability", sample.magnetizability.is_some()),
        ] {
            if present {
                *labels.entry(name).or_insert(0) += 1;
            }
        }
        if let Some(energy) = sample.energy
            && !energy.is_finite()
        {
            return Err(GxtbError::InvalidInput(format!(
                "{}: the reference energy is {energy}",
                sample.label
            )));
        }
        let molecule = &sample.molecule;
        *charges.entry(molecule.total_charge()).or_insert(0) += 1;
        *multiplicities
            .entry(molecule.spin_multiplicity())
            .or_insert(0) += 1;
        // Electron count and multiplicity must agree in PARITY. An odd-electron
        // species labelled as a singlet is a dataset that will train the model
        // against a closed-shell calculation of a radical.
        let electrons: i64 = molecule
            .atomic_numbers()
            .iter()
            .map(|z| i64::from(*z))
            .sum::<i64>()
            - i64::from(molecule.total_charge());
        if electrons <= 0 {
            return Err(GxtbError::InvalidInput(format!(
                "{}: charge {} leaves {electrons} electrons",
                sample.label,
                molecule.total_charge()
            )));
        }
        let unpaired = i64::from(molecule.spin_multiplicity()) - 1;
        if (electrons - unpaired) % 2 != 0 {
            return Err(GxtbError::InvalidInput(format!(
                "{}: {electrons} electrons with multiplicity {} — the parities disagree, so one \
                 of charge= and multiplicity= is wrong. Training would fit the model to a \
                 calculation of a different species",
                sample.label,
                molecule.spin_multiplicity()
            )));
        }
    }

    let wtmad2_report = if set.has_reactions() {
        for reaction in &set.reactions {
            for &(index, _) in &reaction.terms {
                if index >= set.samples.len() {
                    return Err(GxtbError::InvalidInput(format!(
                        "reaction {}: species index {index} is outside the structure list",
                        reaction.label
                    )));
                }
            }
            if !reaction.reference.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "reaction {}: the reference energy is {}",
                    reaction.label, reaction.reference
                )));
            }
        }
        let grouped = set.subset_references();
        let entries: Vec<SubsetEnergies<'_>> = grouped
            .iter()
            .map(|(name, reference)| SubsetEnergies {
                name: name.as_str(),
                reference: reference.as_slice(),
                predicted: None,
            })
            .collect();
        Some(wtmad2(&entries)?)
    } else {
        None
    };

    Ok(CheckReport {
        name: set.name.clone(),
        kind: if set.has_reactions() {
            DatasetKind::Reaction
        } else {
            DatasetKind::Frame
        },
        structures: set.samples.len(),
        elements: set.elements(),
        labels,
        charges,
        multiplicities,
        wtmad2: wtmad2_report,
    })
}

// ---------------------------------------------------------------------------
// Building a dataset directory
// ---------------------------------------------------------------------------

/// Write a frame dataset (manifest + `frames.xyz`) from an existing extended
/// XYZ file.
///
/// The frames are PARSED and re-emitted rather than copied, so a file that
/// would fail at training time fails here, and the emitted file is in the exact
/// dialect the loader reads.
pub fn build_frames_from_extxyz(
    input: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    name: &str,
) -> Result<PathBuf> {
    let samples = load_extxyz(input.as_ref())?;
    write_frame_dataset(&samples, out_dir.as_ref(), name)
}

/// Write a frame dataset from a directory of `.xyz` files plus a CSV of
/// energies (`system,energy`).
///
/// A structure with no row in the CSV is an ERROR: silently dropping it would
/// shrink the dataset without a word, and silently keeping it would train on a
/// frame with no reference.
pub fn build_frames_from_xyz_dir(
    xyz_dir: impl AsRef<Path>,
    energies_csv: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    name: &str,
    unit: EnergyUnit,
) -> Result<PathBuf> {
    let xyz_dir = xyz_dir.as_ref();
    let energies = read_energy_table(energies_csv.as_ref())?;
    let mut stems: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(xyz_dir)
        .map_err(|e| GxtbError::InvalidInput(format!("cannot list {}: {e}", xyz_dir.display())))?
    {
        let entry = entry.map_err(|e| GxtbError::InvalidInput(format!("{e}")))?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("xyz") {
            continue;
        }
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            stems.push(stem.to_string());
        }
    }
    stems.sort();
    if stems.is_empty() {
        return Err(GxtbError::InvalidInput(format!(
            "{} contains no .xyz files",
            xyz_dir.display()
        )));
    }
    let mut samples = Vec::with_capacity(stems.len());
    for stem in &stems {
        let energy = energies.get(stem).copied().ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "{}/{stem}.xyz has no row in the energy CSV. Label it or remove the structure — \
                 a frame with no reference cannot be trained on, and dropping it quietly would \
                 shrink the dataset without a word",
                xyz_dir.display()
            ))
        })?;
        let molecule = Molecule::from_xyz_file(
            xyz_dir.join(format!("{stem}.xyz")),
            CoordinateUnit::Angstrom,
        )?;
        samples.push(Sample {
            molecule,
            energy: Some(energy * unit.to_hartree()),
            forces: None,
            dipole: None,
            polarizability: None,
            magnetizability: None,
            label: stem.clone(),
        });
    }
    for key in energies.keys() {
        if !stems.contains(key) {
            return Err(GxtbError::InvalidInput(format!(
                "the energy CSV names '{key}', which has no {}/{key}.xyz",
                xyz_dir.display()
            )));
        }
    }
    write_frame_dataset(&samples, out_dir.as_ref(), name)
}

/// Write a reaction dataset (manifest + one subset directory) from a directory
/// of `.xyz` files plus a reactions CSV.
pub fn build_reactions(
    xyz_dir: impl AsRef<Path>,
    reactions_csv: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    name: &str,
    subset: &str,
    unit: EnergyUnit,
) -> Result<PathBuf> {
    let xyz_dir = xyz_dir.as_ref();
    let out_dir = out_dir.as_ref();
    let rows = read_reaction_rows(reactions_csv.as_ref())?;
    if rows.is_empty() {
        return Err(GxtbError::InvalidInput(format!(
            "{} contains no reactions",
            reactions_csv.as_ref().display()
        )));
    }
    let structures = out_dir.join(subset).join("structures");
    std::fs::create_dir_all(&structures).map_err(|e| {
        GxtbError::InvalidInput(format!("cannot create {}: {e}", structures.display()))
    })?;
    let mut needed: Vec<String> = rows
        .iter()
        .flat_map(|row| row.terms.iter().map(|(system, _)| system.clone()))
        .collect();
    needed.sort();
    needed.dedup();
    for system in &needed {
        let source = xyz_dir.join(format!("{system}.xyz"));
        // Parsed, not copied: a structure that would fail at training time
        // fails here.
        Molecule::from_xyz_file(&source, CoordinateUnit::Angstrom).map_err(|e| {
            GxtbError::InvalidInput(format!(
                "the reactions name '{system}', whose structure {} could not be read: {e}",
                source.display()
            ))
        })?;
        let text = std::fs::read_to_string(&source)
            .map_err(|e| GxtbError::InvalidInput(format!("{}: {e}", source.display())))?;
        std::fs::write(structures.join(format!("{system}.xyz")), text)
            .map_err(|e| GxtbError::InvalidInput(format!("{e}")))?;
    }
    let mut csv = String::from("# system,coeff,system,coeff,...,ref_energy\n");
    for row in &rows {
        for (system, coefficient) in &row.terms {
            csv.push_str(&format!("{system},{coefficient},"));
        }
        csv.push_str(&format!("{}\n", row.reference));
    }
    std::fs::write(out_dir.join(subset).join("reactions.csv"), csv)
        .map_err(|e| GxtbError::InvalidInput(format!("{e}")))?;

    let manifest = format!(
        "# Written by `gxtb-rs-train dataset build reactions`.\n\
         [dataset]\n\
         name = \"{name}\"\n\
         kind = \"reaction\"\n\
         energy_unit = \"{}\"\n\
         \n\
         [[subset]]\n\
         name = \"{subset}\"\n\
         structures = \"{subset}/structures\"\n\
         reactions = \"{subset}/reactions.csv\"\n",
        unit.name()
    );
    let path = out_dir.join("manifest.toml");
    std::fs::write(&path, manifest).map_err(|e| GxtbError::InvalidInput(format!("{e}")))?;
    Ok(path)
}

fn write_frame_dataset(samples: &[Sample], out_dir: &Path, name: &str) -> Result<PathBuf> {
    std::fs::create_dir_all(out_dir).map_err(|e| {
        GxtbError::InvalidInput(format!("cannot create {}: {e}", out_dir.display()))
    })?;
    let mut text = String::new();
    for sample in samples {
        let molecule = &sample.molecule;
        text.push_str(&format!("{}\n", molecule.len()));
        let mut comment = String::new();
        if let Some(energy) = sample.energy {
            comment.push_str(&format!("energy={energy} "));
        }
        if molecule.total_charge() != 0 {
            comment.push_str(&format!("charge={} ", molecule.total_charge()));
        }
        if molecule.spin_multiplicity() != 1 {
            comment.push_str(&format!("multiplicity={} ", molecule.spin_multiplicity()));
        }
        if let Some(dipole) = sample.dipole {
            comment.push_str(&format!(
                "dipole=\"{} {} {}\" ",
                dipole[0], dipole[1], dipole[2]
            ));
        }
        for (tag, tensor) in [
            ("polarizability", sample.polarizability),
            ("magnetizability", sample.magnetizability),
        ] {
            if let Some(t) = tensor {
                comment.push_str(&format!(
                    "{tag}=\"{} {} {} {} {} {}\" ",
                    t[0][0], t[1][1], t[2][2], t[0][1], t[0][2], t[1][2]
                ));
            }
        }
        text.push_str(comment.trim_end());
        text.push('\n');
        for (index, atom) in molecule.atoms().iter().enumerate() {
            let symbol = crate::molecule::element_symbol(atom.atomic_number).ok_or_else(|| {
                GxtbError::InvalidInput(format!("element Z={} has no symbol", atom.atomic_number))
            })?;
            // Positions are stored in bohr and extended XYZ is written in
            // angstrom, which is the one unit boundary of this writer.
            let scale = 1.0 / crate::molecule::BOHR_PER_ANGSTROM;
            text.push_str(&format!(
                "{symbol} {} {} {}",
                atom.position[0] * scale,
                atom.position[1] * scale,
                atom.position[2] * scale
            ));
            if let Some(forces) = &sample.forces {
                let force = forces[index];
                text.push_str(&format!(" {} {} {}", force[0], force[1], force[2]));
            }
            text.push('\n');
        }
    }
    std::fs::write(out_dir.join("frames.xyz"), text)
        .map_err(|e| GxtbError::InvalidInput(format!("{e}")))?;
    let manifest = format!(
        "# Written by `gxtb-rs-train dataset build frames`.\n\
         [dataset]\n\
         name = \"{name}\"\n\
         kind = \"frame\"\n\
         frames = \"frames.xyz\"\n"
    );
    let path = out_dir.join("manifest.toml");
    std::fs::write(&path, manifest).map_err(|e| GxtbError::InvalidInput(format!("{e}")))?;
    Ok(path)
}

fn read_energy_table(path: &Path) -> Result<BTreeMap<String, f64>> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        GxtbError::InvalidInput(format!("cannot read energies {}: {e}", path.display()))
    })?;
    let mut table = BTreeMap::new();
    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if number == 1 && fields.len() == 2 && fields[1].eq_ignore_ascii_case("energy") {
            continue;
        }
        if fields.len() != 2 {
            return Err(GxtbError::InvalidInput(format!(
                "{}:{number}: an energy row is `system,energy`, got {} fields",
                path.display(),
                fields.len()
            )));
        }
        let energy: f64 = fields[1].parse().map_err(|_| {
            GxtbError::InvalidInput(format!(
                "{}:{number}: energy '{}' is not a number",
                path.display(),
                fields[1]
            ))
        })?;
        if !energy.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "{}:{number}: energy {energy} is not finite",
                path.display()
            )));
        }
        if table.insert(fields[0].to_string(), energy).is_some() {
            return Err(GxtbError::InvalidInput(format!(
                "{}:{number}: '{}' appears twice; one of the two energies would silently win",
                path.display(),
                fields[0]
            )));
        }
    }
    Ok(table)
}

/// The predicted reaction energies of a dataset at a model's shifts, grouped by
/// subset — what `eval` hands to [`wtmad2`].
pub fn predicted_by_subset(
    set: &TrainingSet,
    energies: &[f64],
) -> Result<Vec<(String, Vec<f64>, Vec<f64>)>> {
    set.predicted_by_subset(energies)
}

/// kcal/mol, for a printer that wants the conventional unit.
pub fn kcal(value: f64) -> f64 {
    hartree_to_kcal(value)
}

#[cfg(test)]
mod tests;
