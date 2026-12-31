// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Training on STORED electronic responses.
//!
//! # Why
//!
//! The direct loop ([`super::train`]) converges one SCF per structure and per
//! optimizer step, so the electronic structure is recomputed every time the
//! weights move a little, and a small network trains no faster than a large
//! one. But the energy reaches the network only through the bounded shifts
//! `B`, and near an ANCHOR `B₀` it is
//!
//! ```text
//! E(B) = E(B₀) + E_B(B₀) · (B − B₀) + O(|B − B₀|²)
//! ```
//!
//! `E(B₀)` and the whole slope vector `E_B(B₀)` come from ONE SCF (the closed
//! forms of design §11). This module stores them once per structure and then
//! trains the network on the stored linear energies: an epoch costs network
//! passes only, and every architecture shares the same store.
//!
//! # What keeps it honest
//!
//! * At the anchor the gradient is the exact one, not an approximation: the
//!   weight gradient of the stored-energy loss equals the direct loop's
//!   (`the_stored_slope_is_the_derivative_of_the_converged_energy`,
//!   `the_weight_gradient_is_the_derivative_of_the_loss`).
//! * The quadratic remainder is removed by RE-ANCHORING: the responses are
//!   recomputed at the shifts of the current model and training continues.
//!   A fixed point of that iteration is a stationary point of the exact loss.
//! * [`linearization_error`] measures the remainder with real SCFs, and every
//!   accuracy figure belongs to `gxtb-rs-train eval`, which never uses a store.
//!
//! # Forces
//!
//! A force label along a unit direction `d` is a reaction between two displaced
//! copies of the structure:
//!
//! ```text
//! d·g = [E(R + h d) − E(R − h d)] / 2h + O(h²),
//! ```
//!
//! and each copy takes the network's OWN shifts at its geometry, so the
//! difference contains `E_B · B_R d` — the DEPLOYED force, not the fixed-shift
//! part. The `O(h²)` of the baseline is known (its analytic gradient is
//! available) and is moved into the reference; only the correction's own
//! remainder is left. For a random unit `d`, `(d·r)²` averages to the mean
//! square of the force components.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::molecule::{Atom, Molecule};

use super::adjoint_contracted::CONTRACTED_CLASSES;
use super::bound::{bounded_shift, bounded_shift_derivative};
use super::density::DENSITY_BOUND;
use super::fit_state::FitProgress;
use super::layers::SplitMix64;
use super::model::{DensityPoint, NnModel, SHELLS_PER_ATOM};
use super::registry::{NnParameterClass, implemented_classes};
use super::shifts::NnParameterShifts;
use super::train::{Sample, TrainOptions, TrainingSet, is_convergence_failure};

/// Hartree in kcal/mol, for the reports.
const KCAL: f64 = 627.509_474_063_1;

/// The stored response of one structure.
#[derive(Clone, Debug, PartialEq)]
pub struct Response {
    /// Total energy at the anchor (Hartree).
    pub energy: f64,
    /// `∂E/∂R` at fixed shifts, flattened `3N` (Eh/bohr).
    pub gradient: Vec<f64>,
    /// `E_B`, one entry per slot in [`slot_classes`] order.
    pub slope: Vec<f64>,
    /// `B₀`; EMPTY for the baseline anchor `B₀ = 0`.
    pub anchor: Vec<f64>,
    /// Mulliken charge of every atom at the anchor.
    pub charges: Vec<f64>,
    /// Spin moment (`α − β` electrons) of every atom at the anchor.
    pub moments: Vec<f64>,
    /// The part of [`Self::energy`] that the density head of the anchor's
    /// model contributed; zero at the baseline.
    pub density_energy: f64,
}

/// One residual of the fit: `Σ_k c_k E_k − reference`.
#[derive(Clone, Debug)]
pub struct Row {
    /// Where it came from.
    pub label: String,
    /// Index into [`FitSet::subsets`].
    pub subset: usize,
    /// `(structure, coefficient)`.
    pub terms: Vec<(usize, f64)>,
    /// The reference value of the sum, in the residual's own unit.
    pub reference: f64,
    /// The residual's scale: the loss sees `residual / scale`.
    pub scale: f64,
    /// Relative weight of this row in the objective.
    pub weight: f64,
    /// Whether the residual is a directional force (Eh/bohr) and not an energy.
    pub force: bool,
}

/// Structures, their responses and the rows that combine them.
#[derive(Clone, Debug, Default)]
pub struct FitSet {
    /// The geometries.
    pub molecules: Vec<Molecule>,
    /// Labels for messages.
    pub labels: Vec<String>,
    /// `None` where the SCF did not converge; every row using it is dropped.
    pub responses: Vec<Option<Arc<Response>>>,
    /// Subset names of the rows.
    pub subsets: Vec<String>,
    /// The residuals.
    pub rows: Vec<Row>,
    /// Where the force rows come from.
    directions: Vec<Direction>,
    /// Baseline g-xTB energies, kept across re-anchoring.
    baseline: Vec<Option<f64>>,
}

/// One directional force row and the structure it belongs to.
#[derive(Clone, Debug)]
struct Direction {
    row: usize,
    center: usize,
    d: Vec<f64>,
}

/// The classes of the slot vector, in the order every stored vector uses.
pub fn slot_classes() -> Vec<&'static NnParameterClass> {
    implemented_classes().collect()
}

/// The length of the slot vector of a structure of `atoms` atoms.
pub fn slot_count(atoms: usize) -> usize {
    slot_classes()
        .iter()
        .map(|entry| entry.layout.width(atoms, SHELLS_PER_ATOM))
        .sum()
}

/// The bounded shifts `B(x)` of a raw output table, as a slot vector.
pub fn bounded_slots(shifts: &NnParameterShifts) -> Vec<f64> {
    let mut out = Vec::with_capacity(slot_count(shifts.atom_count()));
    for entry in slot_classes() {
        match shifts.raw(entry.id) {
            Some(raw) => out.extend(raw.iter().map(|&x| bounded_shift(x, entry.bound))),
            None => out.resize(
                out.len() + entry.layout.width(shifts.atom_count(), SHELLS_PER_ATOM),
                0.0,
            ),
        }
    }
    out
}

/// One SCF at the raw shifts `x`, and everything the store keeps of it.
///
/// # Errors
/// An SCF that does not converge, or anything the slope routes refuse.
pub fn structure_response(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    label: &str,
    scf_options: &GeneratedScfOptions,
    shifts: Option<&NnParameterShifts>,
) -> Result<Response> {
    let _scope = crate::profiler::profile_scope("nn.response");
    let zero;
    let x = match shifts {
        Some(shifts) => shifts,
        None => {
            zero = NnParameterShifts::zeros(molecule.len(), SHELLS_PER_ATOM);
            &zero
        }
    };
    let sample = Sample {
        molecule: molecule.clone(),
        energy: None,
        forces: None,
        dipole: None,
        polarizability: None,
        magnetizability: None,
        label: label.to_string(),
    };
    let options = TrainOptions {
        energy_weight: 0.0,
        force_weight: 1.0,
        ..TrainOptions::default()
    };
    let (values, slopes, (charges, moments)) = super::train::values_and_slopes(
        calculator,
        &sample,
        scf_options,
        &options,
        x,
        CONTRACTED_CLASSES,
    )?;
    let mut slope = Vec::with_capacity(slot_count(molecule.len()));
    for entry in slot_classes() {
        let column = slopes.raw(entry.id).ok_or_else(|| {
            GxtbError::InvalidInput(format!("{label}: no energy slope of class {}", entry.id))
        })?;
        let raw = x.raw(entry.id);
        for (slot, &g) in column.iter().enumerate() {
            // The adjoints return `E_x = E_B B'(x)`; the store is in `B`.
            let point = raw.map_or(0.0, |raw| raw[slot]);
            let d = bounded_shift_derivative(point, entry.bound);
            slope.push(if d > 0.0 { g / d } else { 0.0 });
        }
    }
    if ![values.energy]
        .iter()
        .chain(&slope)
        .chain(&charges)
        .chain(&moments)
        .all(|v| v.is_finite())
    {
        return Err(GxtbError::InvalidInput(format!(
            "{label}: the response is not finite"
        )));
    }
    Ok(Response {
        energy: values.energy,
        gradient: values.gradient,
        slope,
        anchor: shifts.map(bounded_slots).unwrap_or_default(),
        density_energy: match shifts.and_then(NnParameterShifts::density) {
            Some(density) => density.evaluate(&charges, &moments)?.energy,
            None => 0.0,
        },
        charges,
        moments,
    })
}

/// A 128-bit identity of a geometry with its charge and multiplicity.
pub fn molecule_key(molecule: &Molecule) -> u128 {
    let mut hash = Fnv::new();
    hash.write(&molecule.total_charge().to_le_bytes());
    hash.write(&u64::from(molecule.spin_multiplicity()).to_le_bytes());
    for atom in molecule.atoms() {
        hash.write(&[atom.atomic_number]);
        for coordinate in atom.position {
            hash.write(&coordinate.to_bits().to_le_bytes());
        }
    }
    hash.0
}

/// FNV-1a, 128 bits: an identity for cache files, not a cryptographic digest.
struct Fnv(u128);

impl Fnv {
    fn new() -> Self {
        Self(0x6c62_272e_07bb_0142_62b8_2175_6295_c58d)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u128::from(byte);
            self.0 = self
                .0
                .wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
        }
    }
}

/// The identity of a text or a file.
pub(crate) fn fingerprint(bytes: &[u8]) -> u128 {
    let mut hash = Fnv::new();
    hash.write(bytes);
    hash.0
}

// ---------------------------------------------------------------------------
// The store
// ---------------------------------------------------------------------------

const STORE_MAGIC: &[u8; 8] = b"GXRSP002";

/// Baseline responses on disk, keyed by geometry. The file belongs to one
/// parameter set, one class table and one SCF threshold (`contract`); another
/// contract is refused, never mixed. Records are appended as they are
/// computed, so an interrupted run continues where it stopped.
pub struct ResponseStore {
    path: std::path::PathBuf,
    contract: u128,
    records: HashMap<u128, Option<Arc<Response>>>,
}

impl ResponseStore {
    /// The identity of what a baseline response depends on besides geometry.
    pub fn contract(parameter_identity: &str, scf: &GeneratedScfOptions) -> u128 {
        let mut hash = Fnv::new();
        hash.write(parameter_identity.as_bytes());
        for value in [
            scf.scf.energy_tolerance,
            scf.scf.density_tolerance,
            scf.scf.residual_tolerance,
        ] {
            hash.write(&value.to_bits().to_le_bytes());
        }
        for entry in slot_classes() {
            hash.write(entry.id.as_bytes());
        }
        hash.0
    }

    /// Open (or start) the store at `path`.
    ///
    /// # Errors
    /// A file of another contract, or one that is not a store.
    pub fn open(path: &Path, contract: u128) -> Result<Self> {
        let mut store = Self {
            path: path.to_path_buf(),
            contract,
            records: HashMap::new(),
        };
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let mut header = STORE_MAGIC.to_vec();
                header.extend_from_slice(&contract.to_le_bytes());
                write_file(path, &header)?;
                return Ok(store);
            }
            Err(error) => {
                return Err(GxtbError::InvalidInput(format!(
                    "cannot read the response store {}: {error}",
                    path.display()
                )));
            }
        };
        let mut cursor = Cursor(&bytes);
        if cursor.take(8) != Some(STORE_MAGIC) {
            return Err(GxtbError::InvalidInput(format!(
                "{} is not a response store",
                path.display()
            )));
        }
        if cursor.u128() != Some(contract) {
            return Err(GxtbError::InvalidInput(format!(
                "the response store {} was computed with other parameters or SCF thresholds; \
                 choose another file",
                path.display()
            )));
        }
        let mut valid = bytes.len() - cursor.0.len();
        // A record cut short by an interruption ends the file; it is dropped.
        while let Some((key, response)) = cursor.record() {
            if let Some(r) = &response
                && !std::iter::once(&r.energy)
                    .chain(&r.gradient)
                    .chain(&r.slope)
                    .chain(&r.charges)
                    .chain(&r.moments)
                    .all(|value| value.is_finite())
            {
                return Err(GxtbError::InvalidInput(format!(
                    "the response store {} is damaged: record {} holds a value that is not finite",
                    path.display(),
                    store.records.len()
                )));
            }
            store.records.insert(key, response.map(Arc::new));
            valid = bytes.len() - cursor.0.len();
        }
        if valid < bytes.len() {
            write_file(path, &bytes[..valid])?;
        }
        Ok(store)
    }

    /// Number of geometries stored.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether nothing is stored yet.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    fn append(&mut self, fresh: Vec<(u128, Option<Response>)>) -> Result<()> {
        use std::io::Write;
        let mut bytes = Vec::new();
        for (key, response) in &fresh {
            bytes.extend_from_slice(&key.to_le_bytes());
            match response {
                None => bytes.push(0),
                Some(r) => {
                    bytes.push(1);
                    bytes.extend_from_slice(&r.energy.to_bits().to_le_bytes());
                    for block in [&r.gradient, &r.slope, &r.charges, &r.moments] {
                        bytes.extend_from_slice(&(block.len() as u32).to_le_bytes());
                        for value in block.iter() {
                            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                        }
                    }
                }
            }
        }
        std::fs::OpenOptions::new()
            .append(true)
            .open(&self.path)
            .and_then(|mut file| file.write_all(&bytes))
            .map_err(|error| {
                GxtbError::InvalidInput(format!("cannot extend {}: {error}", self.path.display()))
            })?;
        for (key, response) in fresh {
            self.records.insert(key, response.map(Arc::new));
        }
        Ok(())
    }

    /// The baseline response of every molecule, computing and storing the
    /// missing ones. `None` marks a structure whose SCF did not converge.
    ///
    /// # Errors
    /// Any failure that is not a convergence failure.
    pub fn responses(
        &mut self,
        calculator: &GxtbCalculator,
        molecules: &[Molecule],
        labels: &[String],
        scf: &GeneratedScfOptions,
        report: &mut dyn FnMut(usize, usize),
    ) -> Result<Vec<Option<Arc<Response>>>> {
        let keys: Vec<u128> = molecules.iter().map(molecule_key).collect();
        let mut seen = std::collections::HashSet::new();
        let mut missing: Vec<usize> = (0..molecules.len())
            .filter(|&i| !self.records.contains_key(&keys[i]) && seen.insert(keys[i]))
            .collect();
        // Similar sizes together keep every worker busy to the end of a block.
        missing.sort_by_key(|&i| (molecules[i].len(), i));
        let block = 32 * rayon::current_num_threads();
        for (done, chunk) in missing.chunks(block).enumerate() {
            let fresh: Vec<Result<(u128, Option<Response>)>> = chunk
                .par_iter()
                .with_max_len(1)
                .map(|&i| {
                    match structure_response(calculator, &molecules[i], &labels[i], scf, None) {
                        Ok(response) => Ok((keys[i], Some(response))),
                        Err(error) if is_convergence_failure(&error) => Ok((keys[i], None)),
                        Err(error) => Err(error),
                    }
                })
                .collect();
            self.append(fresh.into_iter().collect::<Result<Vec<_>>>()?)?;
            report(
                (done * block + chunk.len()).min(missing.len()),
                missing.len(),
            );
        }
        Ok(keys.iter().map(|key| self.records[key].clone()).collect())
    }

    /// The contract the file was opened with.
    pub fn identity(&self) -> u128 {
        self.contract
    }
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|error| {
            GxtbError::InvalidInput(format!("cannot create {}: {error}", parent.display()))
        })?;
    }
    std::fs::write(path, bytes).map_err(|error| {
        GxtbError::InvalidInput(format!("cannot write {}: {error}", path.display()))
    })
}

struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        if self.0.len() < count {
            return None;
        }
        let (head, tail) = self.0.split_at(count);
        self.0 = tail;
        Some(head)
    }

    fn u128(&mut self) -> Option<u128> {
        self.take(16)
            .map(|b| u128::from_le_bytes(b.try_into().expect("16 bytes")))
    }

    fn f64(&mut self) -> Option<f64> {
        self.take(8)
            .map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")))
    }

    fn block(&mut self) -> Option<Vec<f64>> {
        let count = u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")) as usize;
        let bytes = self.take(count.checked_mul(8)?)?;
        Some(
            bytes
                .chunks_exact(8)
                .map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")))
                .collect(),
        )
    }

    fn record(&mut self) -> Option<(u128, Option<Response>)> {
        let key = self.u128()?;
        if self.take(1)?[0] == 0 {
            return Some((key, None));
        }
        let energy = self.f64()?;
        let gradient = self.block()?;
        let slope = self.block()?;
        let charges = self.block()?;
        let moments = self.block()?;
        Some((
            key,
            Some(Response {
                energy,
                gradient,
                slope,
                anchor: Vec::new(),
                charges,
                moments,
                density_energy: 0.0,
            }),
        ))
    }
}

// ---------------------------------------------------------------------------
// Building the rows
// ---------------------------------------------------------------------------

/// How the residuals are scaled and which force directions are drawn.
#[derive(Clone, Debug, PartialEq)]
pub struct RowOptions {
    /// Energy residual scale: `energy_floor + energy_relative · |reference|`,
    /// capped at `energy_cap` (all in Hartree). A weak interaction asks for
    /// tenths of a kcal/mol, an atomization energy for a few.
    pub energy_floor: f64,
    /// See [`Self::energy_floor`].
    pub energy_relative: f64,
    /// See [`Self::energy_floor`].
    pub energy_cap: f64,
    /// Force residual scale, Eh/bohr.
    pub force_scale: f64,
    /// Random unit directions per force frame; each costs two structures.
    pub force_directions: usize,
    /// RMS displacement per atom of a directional pair, bohr.
    pub force_step: f64,
    /// Total weight of the force rows relative to the energy rows' 1.
    pub force_weight: f64,
    /// A subset of `n` rows counts as `n^power` in the objective: 1 weighs
    /// rows equally, 0 weighs subsets equally.
    pub subset_power: f64,
    /// Seed of the directions.
    pub seed: u64,
}

impl Default for RowOptions {
    fn default() -> Self {
        Self {
            energy_floor: 0.2 / KCAL,
            energy_relative: 0.02,
            energy_cap: 4.0 / KCAL,
            force_scale: 2.0e-3,
            force_directions: 2,
            force_step: 0.02,
            force_weight: 0.5,
            subset_power: 0.5,
            seed: 2026,
        }
    }
}

/// A dataset's structures and energy rows, and the displaced copies its force
/// labels need. Identical geometries are kept once. The responses are NOT
/// computed here ([`FitSet::attach_baseline`]).
///
/// # Errors
/// An empty dataset, or a periodic structure.
pub fn build_rows(set: &TrainingSet, options: &RowOptions) -> Result<FitSet> {
    let mut fit = FitSet::default();
    let mut index: HashMap<u128, usize> = HashMap::new();
    let mut place = |fit: &mut FitSet, molecule: &Molecule, label: &str| -> Result<usize> {
        if molecule.cell().is_some() {
            return Err(GxtbError::InvalidInput(format!(
                "{label}: the response fit is molecular; train a cell with `gxtb-rs-train train`"
            )));
        }
        Ok(*index.entry(molecule_key(molecule)).or_insert_with(|| {
            fit.molecules.push(molecule.clone());
            fit.labels.push(label.to_string());
            fit.molecules.len() - 1
        }))
    };
    for subset in &set.subsets {
        fit.subsets.push(subset.name.clone());
    }
    for reaction in &set.reactions {
        let mut terms = Vec::with_capacity(reaction.terms.len());
        for &(k, c) in &reaction.terms {
            let sample = &set.samples[k];
            terms.push((
                place(&mut fit, &sample.molecule, &sample.label)?,
                f64::from(c),
            ));
        }
        fit.rows.push(Row {
            label: reaction.label.clone(),
            subset: reaction.subset,
            terms,
            reference: reaction.reference,
            scale: (options.energy_floor + options.energy_relative * reaction.reference.abs())
                .min(options.energy_cap),
            weight: 1.0,
            force: false,
        });
    }
    let force_subset = fit.subsets.len();
    let mut any_force = false;
    if options.force_weight > 0.0 && options.force_directions > 0 {
        for sample in &set.samples {
            let Some(forces) = &sample.forces else {
                continue;
            };
            let center = place(&mut fit, &sample.molecule, &sample.label)?;
            // The directions belong to the geometry, so a store built for one
            // configuration serves every other.
            let mut rng = SplitMix64::new(options.seed ^ (molecule_key(&sample.molecule) as u64));
            let n = sample.molecule.len();
            for draw in 0..options.force_directions {
                let mut d: Vec<f64> = (0..3 * n).map(|_| rng.next_normal()).collect();
                let norm = d.iter().map(|v| v * v).sum::<f64>().sqrt();
                d.iter_mut().for_each(|v| *v /= norm);
                let h = options.force_step * (n as f64).sqrt();
                let copy = |sign: f64| -> Result<Molecule> {
                    let atoms = sample
                        .molecule
                        .atoms()
                        .iter()
                        .zip(d.chunks_exact(3))
                        .map(|(atom, step)| Atom {
                            position: std::array::from_fn(|k| {
                                atom.position[k] + sign * h * step[k]
                            }),
                            ..atom.clone()
                        })
                        .collect();
                    Molecule::with_charge_and_multiplicity(
                        atoms,
                        sample.molecule.total_charge(),
                        sample.molecule.spin_multiplicity(),
                    )
                };
                let label = format!("{}#d{draw}", sample.label);
                let plus = place(&mut fit, &copy(1.0)?, &format!("{label}+"))?;
                let minus = place(&mut fit, &copy(-1.0)?, &format!("{label}-"))?;
                let g_ref: f64 = forces.iter().flatten().zip(&d).map(|(f, d)| -f * d).sum();
                fit.rows.push(Row {
                    label,
                    subset: force_subset,
                    terms: vec![(plus, 0.5 / h), (minus, -0.5 / h)],
                    reference: g_ref,
                    scale: options.force_scale,
                    weight: options.force_weight,
                    force: true,
                });
                any_force = true;
                fit.directions.push(Direction {
                    row: fit.rows.len() - 1,
                    center,
                    d,
                });
            }
        }
    }
    if any_force {
        fit.subsets.push("forces".to_string());
    }
    if fit.rows.is_empty() {
        return Err(GxtbError::InvalidInput(
            "the dataset gives the response fit neither a reaction nor a force label".into(),
        ));
    }
    Ok(fit)
}

impl FitSet {
    /// Attach the baseline responses from the store, move the baseline's own
    /// `O(h²)` difference error of every force row into its reference, and
    /// drop the rows of structures that did not converge. Returns the number
    /// of dropped rows.
    ///
    /// # Errors
    /// As [`ResponseStore::responses`].
    pub fn attach_baseline(
        &mut self,
        calculator: &GxtbCalculator,
        store: &mut ResponseStore,
        scf: &GeneratedScfOptions,
        report: &mut dyn FnMut(usize, usize),
    ) -> Result<usize> {
        self.responses = store.responses(calculator, &self.molecules, &self.labels, scf, report)?;
        self.baseline = self
            .responses
            .iter()
            .map(|r| r.as_ref().map(|r| r.energy))
            .collect();
        for direction in std::mem::take(&mut self.directions) {
            let Some(center) = &self.responses[direction.center] else {
                // Without the analytic baseline gradient the row keeps its
                // plain central difference.
                continue;
            };
            let row = &mut self.rows[direction.row];
            let mut difference = 0.0;
            let mut complete = true;
            for &(k, c) in &row.terms {
                match &self.responses[k] {
                    Some(response) => difference += c * response.energy,
                    None => complete = false,
                }
            }
            if complete {
                let analytic: f64 = center
                    .gradient
                    .iter()
                    .zip(&direction.d)
                    .map(|(g, d)| g * d)
                    .sum();
                row.reference += difference - analytic;
            }
        }
        let before = self.rows.len();
        let responses = &self.responses;
        self.rows
            .retain(|row| row.terms.iter().all(|&(k, _)| responses[k].is_some()));
        Ok(before - self.rows.len())
    }

    /// The set restricted to the rows `keep` selects; structures are shared.
    pub fn subset(&self, keep: impl Fn(usize, &Row) -> bool) -> Self {
        Self {
            rows: self
                .rows
                .iter()
                .enumerate()
                .filter(|&(i, row)| keep(i, row))
                .map(|(_, row)| row.clone())
                .collect(),
            molecules: self.molecules.clone(),
            labels: self.labels.clone(),
            responses: self.responses.clone(),
            subsets: self.subsets.clone(),
            directions: Vec::new(),
            baseline: self.baseline.clone(),
        }
    }

    /// The residuals of uncorrected g-xTB, whatever the current anchor is.
    pub fn baseline_residuals(&self) -> Vec<f64> {
        self.rows
            .iter()
            .map(|row| {
                row.terms
                    .iter()
                    .map(|&(k, c)| c * self.baseline[k].unwrap_or(f64::NAN))
                    .sum::<f64>()
                    - row.reference
            })
            .collect()
    }

    /// Multiply the weight of every energy row whose subset name starts with
    /// `prefix` by `factor`; returns how many rows that were. Call it before
    /// [`Self::balance`].
    pub fn emphasize(&mut self, prefix: &str, factor: f64) -> usize {
        let mut touched = 0;
        for row in &mut self.rows {
            if !row.force && self.subsets[row.subset].starts_with(prefix) {
                row.weight *= factor;
                touched += 1;
            }
        }
        touched
    }

    /// Give a subset of `n` rows the total weight `n^power` (times its rows'
    /// own weight), normalized so that the energy rows' weights sum to their
    /// count.
    pub fn balance(&mut self, power: f64) {
        let mut counts = vec![0usize; self.subsets.len()];
        for row in &self.rows {
            counts[row.subset] += 1;
        }
        let share = |row: &Row| (counts[row.subset] as f64).powf(power - 1.0);
        let energy: Vec<f64> = self.rows.iter().filter(|r| !r.force).map(share).collect();
        let energy_rows = energy.len().max(1) as f64;
        let energy_scale = if energy.is_empty() {
            1.0
        } else {
            energy_rows / energy.iter().sum::<f64>()
        };
        let force_rows = self.rows.iter().filter(|r| r.force).count().max(1) as f64;
        for row in &mut self.rows {
            row.weight *= if row.force {
                // The force block weighs `force_weight` times the energies.
                energy_rows / force_rows
            } else {
                energy_scale * (counts[row.subset] as f64).powf(power - 1.0)
            };
        }
    }

    /// Recompute the responses of every structure the rows use at the shifts
    /// `model` predicts. A structure whose SCF fails there keeps its previous
    /// response. Returns how many kept it.
    ///
    /// # Errors
    /// Any failure that is not a convergence failure.
    pub fn reanchor(
        &mut self,
        calculator: &GxtbCalculator,
        model: &NnModel,
        scf: &GeneratedScfOptions,
        report: &mut dyn FnMut(usize, usize),
    ) -> Result<usize> {
        let used = self.used_structures();
        let mut kept = 0;
        let block = 32 * rayon::current_num_threads();
        for (done, chunk) in used.chunks(block).enumerate() {
            let fresh: Vec<Result<Option<Response>>> = chunk
                .par_iter()
                .with_max_len(1)
                .map(|&k| {
                    let shifts = model.predict(&self.molecules[k])?;
                    let result = structure_response(
                        calculator,
                        &self.molecules[k],
                        &self.labels[k],
                        scf,
                        Some(&shifts),
                    );
                    match result {
                        Ok(response) => Ok(Some(response)),
                        Err(error) if is_convergence_failure(&error) => Ok(None),
                        Err(error) => Err(error),
                    }
                })
                .collect();
            for (&k, response) in chunk.iter().zip(fresh) {
                match response? {
                    Some(response) => self.responses[k] = Some(Arc::new(response)),
                    None => kept += 1,
                }
            }
            report((done * block + chunk.len()).min(used.len()), used.len());
        }
        Ok(kept)
    }

    /// A fingerprint of the structures and the rows, weights included.
    pub fn fingerprint(&self) -> u128 {
        let mut hash = Fnv::new();
        for molecule in &self.molecules {
            hash.write(&molecule_key(molecule).to_le_bytes());
        }
        for row in &self.rows {
            hash.write(row.label.as_bytes());
            hash.write(&[0, u8::from(row.force)]);
            for &(structure, coefficient) in &row.terms {
                hash.write(&(structure as u64).to_le_bytes());
                hash.write(&coefficient.to_bits().to_le_bytes());
            }
            for value in [row.reference, row.scale, row.weight] {
                hash.write(&value.to_bits().to_le_bytes());
            }
        }
        hash.0
    }

    /// The structures the rows use, ascending.
    pub fn used_structures(&self) -> Vec<usize> {
        let mut used: Vec<usize> = self
            .rows
            .iter()
            .flat_map(|row| row.terms.iter().map(|t| t.0))
            .collect();
        used.sort_unstable();
        used.dedup();
        used
    }

    /// The stored energy at the shifts `slots` and, for a model with a density
    /// head, that head's correction of every atom at the stored populations.
    ///
    /// The populations are the anchor's: the energy is stationary in the
    /// density, so their change enters at second order, as the shifts do.
    fn stored_energy(
        &self,
        k: usize,
        shifts: &NnParameterShifts,
        slots: &[f64],
    ) -> Result<(f64, Vec<f64>)> {
        let response = self.responses[k].as_ref().expect("a row's structure");
        let density = match shifts.density() {
            Some(density) => {
                density
                    .evaluate(&response.charges, &response.moments)?
                    .atoms
            }
            None => Vec::new(),
        };
        let change: f64 = if response.anchor.is_empty() {
            response.slope.iter().zip(slots).map(|(g, b)| g * b).sum()
        } else {
            response
                .slope
                .iter()
                .zip(slots.iter().zip(&response.anchor))
                .map(|(g, (b, b0))| g * (b - b0))
                .sum()
        };
        let correction = density.iter().sum::<f64>() - response.density_energy;
        Ok((response.energy + change + correction, density))
    }

    /// The residual of every row with the stored responses at `model`'s shifts.
    ///
    /// # Errors
    /// As the network's forward pass.
    pub fn residuals(&self, model: &NnModel) -> Result<Vec<f64>> {
        let used = self.used_structures();
        let energies: Vec<Result<(usize, f64)>> = used
            .par_iter()
            .with_max_len(4)
            .map(|&k| {
                let shifts = model.predict(&self.molecules[k])?;
                let (energy, _) = self.stored_energy(k, &shifts, &bounded_slots(&shifts))?;
                Ok((k, energy))
            })
            .collect();
        let mut energy = vec![0.0; self.molecules.len()];
        for item in energies {
            let (k, e) = item?;
            energy[k] = e;
        }
        Ok(self
            .rows
            .iter()
            .map(|row| row.terms.iter().map(|&(k, c)| c * energy[k]).sum::<f64>() - row.reference)
            .collect())
    }
}

/// Mean absolute deviations of a residual vector.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FitScore {
    /// Energy rows, kcal/mol.
    pub energy_mad: f64,
    /// Mean over subsets of `MAD_i / mean scale_i`: every subset counts once,
    /// in units of the accuracy asked of it.
    pub balanced: f64,
    /// Directional force rows, Eh/bohr.
    pub force_mad: f64,
    /// `(name, rows, MAD)`, kcal/mol (Eh/bohr for the force subset).
    pub subsets: Vec<(String, usize, f64)>,
}

/// Score `residuals` of `set`.
pub fn score(set: &FitSet, residuals: &[f64]) -> FitScore {
    let mut sums = vec![(0usize, 0.0f64, 0.0f64, false); set.subsets.len()];
    let (mut energy, mut force) = ((0usize, 0.0f64), (0usize, 0.0f64));
    for (row, r) in set.rows.iter().zip(residuals) {
        let slot = &mut sums[row.subset];
        slot.0 += 1;
        slot.1 += r.abs();
        slot.2 += row.scale;
        slot.3 = row.force;
        let total = if row.force { &mut force } else { &mut energy };
        total.0 += 1;
        total.1 += r.abs();
    }
    let mean = |(n, sum): (usize, f64)| if n == 0 { 0.0 } else { sum / n as f64 };
    let mut balanced = (0usize, 0.0f64);
    let mut subsets = Vec::new();
    for (name, &(n, sum, scale, is_force)) in set.subsets.iter().zip(&sums) {
        if n == 0 {
            continue;
        }
        if !is_force {
            balanced.0 += 1;
            balanced.1 += sum / scale;
        }
        let unit = if is_force { 1.0 } else { KCAL };
        subsets.push((name.clone(), n, unit * sum / n as f64));
    }
    FitScore {
        energy_mad: KCAL * mean(energy),
        balanced: mean(balanced),
        force_mad: mean(force),
        subsets,
    }
}

// ---------------------------------------------------------------------------
// The optimizer
// ---------------------------------------------------------------------------

/// The fit's hyperparameters.
#[derive(Clone, Debug, PartialEq)]
pub struct FitOptions {
    /// Passes over the rows.
    pub epochs: usize,
    /// Rows per optimizer step.
    pub batch_rows: usize,
    /// Adam's rate at the start; it follows a half cosine to `final_rate`.
    pub learning_rate: f64,
    /// The rate at the last step.
    pub final_rate: f64,
    /// Decoupled weight decay (per unit rate).
    pub weight_decay: f64,
    /// Clip of the global gradient norm; 0 disables.
    pub clip_norm: f64,
    /// Coefficient of the mean over structures of `Σ_slots (B/s)² / N_atoms`:
    /// the price of leaving baseline g-xTB. It decides what happens where the
    /// data say nothing.
    pub shift_penalty: f64,
    /// Residuals beyond this many scales count linearly (pseudo-Huber).
    pub huber: f64,
    /// Decay of the running average of the weights; the average is the
    /// result. 0 returns the last weights.
    pub average_decay: f64,
    /// The classes the model may shift; the heads of every other class are
    /// held at exactly zero. `None` trains them all.
    ///
    /// Leaving out the four classes that move the basis or an integral
    /// operator gives a model whose force under a periodic cell needs one SCF
    /// ([`NnModel::class_is_rigid`]).
    pub classes: Option<Vec<String>>,
    /// Seed of the shuffles.
    pub seed: u64,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            epochs: 100,
            batch_rows: 64,
            learning_rate: 2.0e-3,
            final_rate: 2.0e-5,
            weight_decay: 1.0e-2,
            clip_norm: 10.0,
            shift_penalty: 1.0e-2,
            huber: 3.0,
            average_decay: 0.999,
            classes: None,
            seed: 2026,
        }
    }
}

/// The loss and its weight gradient over `rows` (indices into `set.rows`),
/// averaged over the rows. `grad` is overwritten.
///
/// The structures are split into a fixed number of parts whose sums are added
/// in order, so the result does not depend on the thread count.
///
/// # Errors
/// As the network's passes.
pub fn loss_and_gradient(
    set: &FitSet,
    rows: &[usize],
    model: &NnModel,
    options: &FitOptions,
    grad: &mut [f64],
) -> Result<f64> {
    const PARTS: usize = 16;
    let mut used: Vec<usize> = rows
        .iter()
        .flat_map(|&r| set.rows[r].terms.iter().map(|t| t.0))
        .collect();
    used.sort_unstable();
    used.dedup();
    let place: HashMap<usize, usize> = used.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    type Pass = (
        NnParameterShifts,
        super::model::ForwardCache,
        Vec<f64>,
        (f64, Vec<f64>),
    );
    let passes: Vec<Pass> = used
        .par_iter()
        .with_max_len(1)
        .map(|&k| {
            let (shifts, cache) = model.forward(&set.molecules[k], true)?;
            let slots = bounded_slots(&shifts);
            let energy = set.stored_energy(k, &shifts, &slots)?;
            Ok((shifts, cache, slots, energy))
        })
        .collect::<Result<_>>()?;
    let count = rows.len().max(1) as f64;
    let mut loss = 0.0;
    let mut de = vec![0.0; used.len()];
    for &r in rows {
        let row = &set.rows[r];
        let value: f64 = row
            .terms
            .iter()
            .map(|&(k, c)| c * passes[place[&k]].3.0)
            .sum();
        let z = (value - row.reference) / row.scale;
        // Pseudo-Huber: z²/2 near zero, δ|z| far out, smooth in between.
        let root = (1.0 + (z / options.huber).powi(2)).sqrt();
        loss += row.weight * options.huber * options.huber * (root - 1.0) / count;
        let slope = row.weight * z / (root * row.scale * count);
        for &(k, c) in &row.terms {
            de[place[&k]] += slope * c;
        }
    }
    let classes = slot_classes();
    let share = options.shift_penalty / used.len().max(1) as f64;
    let parts: Vec<Result<(Vec<f64>, f64)>> = (0..PARTS)
        .into_par_iter()
        .with_max_len(1)
        .map(|part| {
            let mut sum = vec![0.0; model.parameters.len()];
            let mut penalty = 0.0;
            for i in (part..used.len()).step_by(PARTS) {
                let (shifts, cache, slots, (_, density)) = &passes[i];
                let k = used[i];
                let response = set.responses[k].as_ref().expect("a row's structure");
                let slope = &response.slope;
                let atoms = set.molecules[k].len();
                let per_atom = share / atoms as f64;
                let mut cotangent = shifts.clone();
                let mut cursor = 0;
                for entry in &classes {
                    let width = entry.layout.width(atoms, SHELLS_PER_ATOM);
                    if let Some(raw) = cotangent.raw_mut(entry.id) {
                        for (offset, x) in raw.iter_mut().enumerate() {
                            let b = slots[cursor + offset];
                            let u = b / entry.bound;
                            penalty += per_atom * u * u;
                            *x = bounded_shift_derivative(*x, entry.bound)
                                * (de[i] * slope[cursor + offset]
                                    + 2.0 * per_atom * u / entry.bound);
                        }
                    }
                    cursor += width;
                }
                let factors: Vec<f64> = density
                    .iter()
                    .map(|e| {
                        let u = e / DENSITY_BOUND;
                        penalty += per_atom * u * u;
                        de[i] + 2.0 * per_atom * u / DENSITY_BOUND
                    })
                    .collect();
                let point = shifts.density().map(|functional| DensityPoint {
                    functional,
                    charges: &response.charges,
                    moments: &response.moments,
                    factors: Some(&factors),
                });
                model.backward_at(&set.molecules[k], cache, &cotangent, point, &mut sum)?;
            }
            Ok((sum, penalty))
        })
        .collect();
    grad.fill(0.0);
    for part in parts {
        let (sum, penalty) = part?;
        loss += penalty;
        for (g, s) in grad.iter_mut().zip(sum) {
            *g += s;
        }
    }
    Ok(loss)
}

/// Adam over the network's weights, each in its natural unit.
///
/// The bounded map starts with the slope `c = 1e-4`, so a head must reach raw
/// outputs of order `s/c ~ 10³` to use its range. With one rate for every
/// weight that takes tens of thousands of steps. Here the last map of every
/// head is stepped as if its output were `x c / s` — the `tanh` argument
/// itself — i.e. its rate is multiplied by `s/c`. Adam's step does not depend
/// on the scale of the gradient, so this is a change of variables and nothing
/// is rescaled in the model. The unit of a held head's last map is zero.
#[derive(Clone, Debug, PartialEq)]
pub struct FitOptimizer {
    pub(super) first: Vec<f64>,
    pub(super) second: Vec<f64>,
    pub(super) average: Vec<f64>,
    pub(super) unit: Vec<f64>,
    pub(super) step: usize,
}

impl FitOptimizer {
    /// A fresh optimizer for `model`; the last maps of the classes that
    /// `classes` leaves out are set to zero and stay there.
    ///
    /// # Errors
    /// A name in `classes` that no head of the model carries.
    pub fn new(model: &mut NnModel, classes: Option<&[String]>) -> Result<Self> {
        if let Some(unknown) = classes.into_iter().flatten().find(|id| !model.predicts(id)) {
            return Err(GxtbError::InvalidInput(format!(
                "[fit] classes: this model has no head for '{unknown}'"
            )));
        }
        let mut unit = vec![1.0; model.parameters.len()];
        for tensor in model.tensor_layout() {
            let parts: Vec<&str> = tensor.name.split('.').collect();
            // `readout.<layer>.<class>.<shell>.2.*`, `global.<class>.<slot>.2.*`
            // and `density.2.*`, which is no class of its own.
            let class = match parts.as_slice() {
                ["density", "2", _] => {
                    unit[tensor.offset..tensor.offset + tensor.len]
                        .fill(DENSITY_BOUND / super::bound::INNER_SCALE);
                    continue;
                }
                ["readout", _, class, _, "2", _] | ["global", class, _, "2", _] => class,
                _ => continue,
            };
            let range = tensor.offset..tensor.offset + tensor.len;
            if classes.is_some_and(|wanted| !wanted.iter().any(|id| id == class)) {
                unit[range.clone()].fill(0.0);
                model.parameters[range].fill(0.0);
            } else if let Some(entry) = slot_classes().into_iter().find(|entry| entry.id == *class)
            {
                unit[range].fill(entry.bound / super::bound::INNER_SCALE);
            }
        }
        Ok(Self {
            first: vec![0.0; model.parameters.len()],
            second: vec![0.0; model.parameters.len()],
            average: model.parameters.clone(),
            unit,
            step: 0,
        })
    }

    /// The running average of the weights (bias-free: it starts at the
    /// initial weights and warms its decay up).
    pub fn average(&self) -> &[f64] {
        &self.average
    }

    /// One step at `rate`. Returns the gradient norm in the natural units.
    pub fn update(
        &mut self,
        parameters: &mut [f64],
        gradient: &[f64],
        rate: f64,
        options: &FitOptions,
    ) -> f64 {
        const BETA1: f64 = 0.9;
        const BETA2: f64 = 0.999;
        self.step += 1;
        let t = self.step as i32;
        let norm = gradient
            .iter()
            .zip(&self.unit)
            .map(|(g, u)| (g * u) * (g * u))
            .sum::<f64>()
            .sqrt();
        let clip = if options.clip_norm > 0.0 && norm > options.clip_norm {
            options.clip_norm / norm
        } else {
            1.0
        };
        let (c1, c2) = (1.0 - BETA1.powi(t), 1.0 - BETA2.powi(t));
        let decay = 1.0 - rate * options.weight_decay;
        let keep = options
            .average_decay
            .min((1.0 + self.step as f64) / (10.0 + self.step as f64));
        for i in 0..parameters.len() {
            let g = clip * gradient[i] * self.unit[i];
            self.first[i] = BETA1 * self.first[i] + (1.0 - BETA1) * g;
            self.second[i] = BETA2 * self.second[i] + (1.0 - BETA2) * g * g;
            let direction = (self.first[i] / c1) / ((self.second[i] / c2).sqrt() + 1.0e-12);
            parameters[i] = parameters[i] * decay - rate * self.unit[i] * direction;
            self.average[i] = keep * self.average[i] + (1.0 - keep) * parameters[i];
        }
        norm
    }
}

/// What the callback of [`fit`] sees after an epoch.
pub struct EpochReport<'a> {
    /// Epochs completed.
    pub epoch: usize,
    /// Mean loss of the epoch's steps.
    pub loss: f64,
    /// The rate of the last step.
    pub rate: f64,
    /// The averaged model.
    pub model: &'a NnModel,
    /// What [`fit_from`] needs to go on from here.
    pub progress: &'a FitProgress,
}

/// Train `model` on the stored responses of `set`; the averaged weights are
/// installed at the end.
///
/// # Errors
/// As [`loss_and_gradient`], a non-finite loss, or what `each_epoch` returns.
pub fn fit(
    set: &FitSet,
    model: &mut NnModel,
    options: &FitOptions,
    each_epoch: &mut dyn FnMut(EpochReport<'_>) -> Result<()>,
) -> Result<()> {
    fit_from(set, model, options, None, each_epoch)
}

/// [`fit`], going on from `progress` if there is one: the same `set`, `model`
/// and `options` then give the weights of an uninterrupted fit, bit for bit.
///
/// # Errors
/// As [`fit`], and a `progress` that does not match the set or the model.
pub fn fit_from(
    set: &FitSet,
    model: &mut NnModel,
    options: &FitOptions,
    progress: Option<FitProgress>,
    each_epoch: &mut dyn FnMut(EpochReport<'_>) -> Result<()>,
) -> Result<()> {
    if set.rows.is_empty() {
        return Err(GxtbError::InvalidInput(
            "the response fit has no rows left".into(),
        ));
    }
    if options.batch_rows == 0 || !(options.huber > 0.0) {
        return Err(GxtbError::InvalidInput(
            "batch_rows and huber must be positive".into(),
        ));
    }
    let fresh = FitOptimizer::new(model, options.classes.as_deref())?;
    let mut progress = match progress {
        Some(mut progress) => {
            if progress.order.len() != set.rows.len()
                || progress.weights.len() != model.parameters.len()
                || progress.epoch > options.epochs
            {
                return Err(GxtbError::InvalidInput(
                    "the state of the stopped fit does not match its data, model or epochs".into(),
                ));
            }
            progress.optimizer.unit = fresh.unit;
            model.parameters.copy_from_slice(&progress.weights);
            progress
        }
        None => FitProgress {
            epoch: 0,
            weights: model.parameters.clone(),
            optimizer: fresh,
            order: (0..set.rows.len()).collect(),
            rng: SplitMix64::new(options.seed ^ 0x5bd1_e995),
        },
    };
    let mut grad = vec![0.0; model.parameters.len()];
    let batches = set.rows.len().div_ceil(options.batch_rows);
    let total = (options.epochs * batches).max(1) as f64;
    let mut averaged = model.clone();
    let install = |averaged: &mut NnModel, progress: &FitProgress| {
        averaged
            .parameters
            .copy_from_slice(if options.average_decay > 0.0 {
                progress.optimizer.average()
            } else {
                &progress.weights
            });
    };
    install(&mut averaged, &progress);
    while progress.epoch < options.epochs {
        for i in (1..progress.order.len()).rev() {
            let other = (progress.rng.next_u64() % (i as u64 + 1)) as usize;
            progress.order.swap(i, other);
        }
        let mut sum = 0.0;
        let mut rate = options.learning_rate;
        for batch in progress.order.chunks(options.batch_rows) {
            let step = progress.optimizer.step;
            let phase = std::f64::consts::PI * step as f64 / total;
            // A short warm-up: Adam's first steps have no second moment yet.
            let warm = ((step + 1) as f64 / 100.0).min(1.0);
            rate = warm
                * (options.final_rate
                    + 0.5 * (options.learning_rate - options.final_rate) * (1.0 + phase.cos()));
            let loss = loss_and_gradient(set, batch, model, options, &mut grad)?;
            if !loss.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "the fit diverged in epoch {} (loss {loss})",
                    progress.epoch + 1
                )));
            }
            progress
                .optimizer
                .update(&mut model.parameters, &grad, rate, options);
            sum += loss * batch.len() as f64;
        }
        progress.epoch += 1;
        progress.weights.copy_from_slice(&model.parameters);
        install(&mut averaged, &progress);
        each_epoch(EpochReport {
            epoch: progress.epoch,
            loss: sum / set.rows.len() as f64,
            rate,
            model: &averaged,
            progress: &progress,
        })?;
    }
    model.parameters.copy_from_slice(&averaged.parameters);
    Ok(())
}

/// Stored against real: the SCF energy at `model`'s shifts minus the stored
/// linear energy, for the structures `which` (Hartree). A failed SCF is `None`.
///
/// # Errors
/// Any failure that is not a convergence failure.
pub fn linearization_error(
    calculator: &GxtbCalculator,
    set: &FitSet,
    model: &NnModel,
    which: &[usize],
    scf: &GeneratedScfOptions,
) -> Result<Vec<Option<f64>>> {
    which
        .par_iter()
        .with_max_len(1)
        .map(|&k| {
            let shifts = model.predict(&set.molecules[k])?;
            let mut options = scf.clone();
            options.include_derivative_buffers = false;
            options.nn_shifts = Some(Arc::new(shifts.clone()));
            match calculator.calculate_with_generated_scf(&set.molecules[k], options) {
                Ok(result) => Ok(Some(
                    result.energy.total() - set.stored_energy(k, &shifts, &bounded_slots(&shifts))?.0,
                )),
                Err(error) if is_convergence_failure(&error) => Ok(None),
                Err(error) => Err(error),
            }
        })
        .collect()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::nn::model::Architecture;
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn water(bend: f64) -> Molecule {
        let atoms = [
            (8, [0.0, 0.02, -0.143]),
            (1, [0.1, 1.49 + bend, 1.137]),
            (1, [0.0, -1.45, 1.10]),
        ]
        .into_iter()
        .map(|(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .collect();
        Molecule::new(atoms, 0).expect("water")
    }

    pub(crate) fn small_model(seed: u64) -> NnModel {
        NnModel::with_species(
            Architecture {
                channels: 8,
                correlation: 2,
                radial_hidden: 8,
                radial_depth: 2,
                readout_hidden: 8,
                ..Architecture::lite()
            },
            &[1, 8],
            seed,
        )
        .expect("model")
    }

    /// A set whose responses are made up: the loss and its weight gradient do
    /// not need a real SCF to be tested against each other.
    pub(crate) fn synthetic() -> FitSet {
        let molecules = vec![water(0.0), water(0.12), water(-0.08)];
        let mut rng = SplitMix64::new(11);
        let responses = molecules
            .iter()
            .map(|molecule| {
                Some(Arc::new(Response {
                    energy: -5.0 + 0.01 * rng.next_symmetric(),
                    gradient: vec![0.0; 3 * molecule.len()],
                    slope: (0..slot_count(molecule.len()))
                        .map(|_| 0.1 * rng.next_symmetric())
                        .collect(),
                    anchor: Vec::new(),
                    charges: (0..molecule.len()).map(|_| rng.next_symmetric()).collect(),
                    moments: (0..molecule.len()).map(|_| rng.next_symmetric()).collect(),
                    density_energy: 0.0,
                }))
            })
            .collect();
        let row = |terms: Vec<(usize, f64)>, reference: f64, scale: f64, force: bool| Row {
            label: "row".into(),
            subset: 0,
            terms,
            reference,
            scale,
            weight: 1.0,
            force,
        };
        FitSet {
            labels: vec!["w".into(); molecules.len()],
            baseline: vec![Some(-5.0); molecules.len()],
            molecules,
            responses,
            subsets: vec!["all".into()],
            rows: vec![
                row(vec![(0, -1.0), (1, 1.0)], 3.0e-3, 2.0e-3, false),
                row(vec![(1, 2.0), (2, -2.0)], -5.0e-3, 1.0e-3, false),
                row(vec![(0, 10.0), (2, -10.0)], 0.02, 2.0e-3, true),
            ],
            directions: Vec::new(),
        }
    }

    /// `E_B` is the derivative of the re-converged energy along the bounded
    /// shifts: every slot moved at once, at the baseline and at a shifted
    /// anchor.
    #[test]
    fn the_stored_slope_is_the_derivative_of_the_converged_energy() {
        let calculator = calculator();
        let molecule = water(0.0);
        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1.0e-11;
        scf.scf.density_tolerance = 1.0e-9;
        let table = |scale: f64| {
            let mut rng = SplitMix64::new(5);
            let mut shifts = NnParameterShifts::zeros(molecule.len(), SHELLS_PER_ATOM);
            for entry in slot_classes() {
                let width = entry.layout.width(molecule.len(), SHELLS_PER_ATOM);
                let values = (0..width)
                    .map(|_| scale * entry.bound * rng.next_symmetric())
                    .collect();
                shifts.set(entry.id, values).expect("table");
            }
            shifts
        };
        for center in [0.0, 3.0e3] {
            let h = 200.0;
            let at = |scale: f64| {
                structure_response(&calculator, &molecule, "w", &scf, Some(&table(scale)))
                    .expect("response")
            };
            let (middle, plus, minus) = (at(center), at(center + h), at(center - h));
            let measured = plus.energy - minus.energy;
            let predicted: f64 = middle
                .slope
                .iter()
                .zip(plus.anchor.iter().zip(&minus.anchor))
                .map(|(g, (p, m))| g * (p - m))
                .sum();
            assert!(measured.abs() > 1.0e-4, "nothing moved: {measured:.3e}");
            assert!(
                (measured - predicted).abs() < 2.0e-3 * measured.abs(),
                "center {center}: {measured:.8e} against {predicted:.8e}"
            );
        }
    }

    /// The loss's weight gradient against a central difference, penalty and
    /// pseudo-Huber included; with and without a density head.
    #[test]
    fn the_weight_gradient_is_the_derivative_of_the_loss() {
        check_weight_gradient(small_model(3));
        check_weight_gradient(with_density_head(3));
    }

    /// [`small_model`] with a density head whose last layer is random, of the
    /// size that uses the bound.
    fn with_density_head(seed: u64) -> NnModel {
        let mut architecture = small_model(seed).architecture;
        architecture.density_head = true;
        let mut model = NnModel::with_species(architecture, &[1, 8], seed).expect("model");
        let mut rng = SplitMix64::new(seed + 1);
        for tensor in model.tensor_layout() {
            if tensor.name.starts_with("density.2") {
                for value in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
                    *value = 500.0 * rng.next_symmetric();
                }
            }
        }
        model
    }

    /// The stored energy of a model with a density head is right to first
    /// order in the head: against re-converged SCFs of a radical cation the
    /// error falls fourfold when the head is halved (small enough that the
    /// bound is linear), and at an anchor that carries the head it vanishes.
    #[test]
    fn the_stored_energy_of_a_density_head_is_exact_to_first_order() {
        let calculator = calculator();
        let molecule = Molecule::with_charge_and_multiplicity(water(0.0).atoms().to_vec(), 1, 2)
            .expect("cation");
        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1.0e-12;
        scf.scf.density_tolerance = 1.0e-10;
        let scaled = |factor: f64| {
            let mut model = with_density_head(3);
            for tensor in model.tensor_layout() {
                if tensor.name.starts_with("density.2") {
                    for value in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
                        *value *= factor;
                    }
                }
            }
            model
        };
        let response = |model: Option<&NnModel>| {
            let shifts = model.map(|m| m.predict(&molecule).expect("shifts"));
            structure_response(&calculator, &molecule, "w+", &scf, shifts.as_ref())
                .expect("response")
        };
        let mut set = synthetic();
        set.molecules = vec![molecule.clone()];
        set.responses = vec![Some(Arc::new(response(None)))];
        let stored = |set: &FitSet, model: &NnModel| {
            let shifts = model.predict(&molecule).expect("shifts");
            let (energy, _) = set
                .stored_energy(0, &shifts, &bounded_slots(&shifts))
                .expect("stored");
            energy
        };
        let error = |factor: f64| {
            let model = scaled(factor);
            let real = response(Some(&model)).energy;
            assert!((real - set.responses[0].as_ref().expect("r").energy).abs() > 1.0e-5);
            real - stored(&set, &model)
        };
        let ratio = error(0.1) / error(0.05);
        assert!((3.6..4.4).contains(&ratio), "error ratio {ratio}");
        let model = scaled(1.0);
        let anchored = response(Some(&model));
        let energy = anchored.energy;
        set.responses = vec![Some(Arc::new(anchored))];
        assert!((stored(&set, &model) - energy).abs() < 1.0e-12);
    }

    fn check_weight_gradient(mut model: NnModel) {
        let set = synthetic();
        let mut rng = SplitMix64::new(17);
        for value in &mut model.parameters {
            *value += 0.3 * rng.next_symmetric();
        }
        // The bounded map starts with the slope 1e-4: give the outputs reach.
        for tensor in model.tensor_layout() {
            if tensor.name.contains(".2.") && tensor.name.starts_with("readout") {
                for value in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
                    *value *= 500.0;
                }
            }
        }
        let options = FitOptions {
            shift_penalty: 0.5,
            ..FitOptions::default()
        };
        let rows = [0, 1, 2];
        let mut grad = vec![0.0; model.parameters.len()];
        loss_and_gradient(&set, &rows, &model, &options, &mut grad).expect("gradient");
        let direction: Vec<f64> = (0..grad.len()).map(|_| rng.next_symmetric()).collect();
        let predicted: f64 = grad.iter().zip(&direction).map(|(g, d)| g * d).sum();
        let mut scratch = grad.clone();
        let mut at = |t: f64| {
            let mut moved = model.clone();
            for (value, d) in moved.parameters.iter_mut().zip(&direction) {
                *value += t * d;
            }
            loss_and_gradient(&set, &rows, &moved, &options, &mut scratch).expect("loss")
        };
        let h = 1.0e-5;
        let measured = (at(h) - at(-h)) / (2.0 * h);
        assert!(measured.abs() > 1.0e-3, "flat loss: {measured:.3e}");
        assert!(
            (measured - predicted).abs() < 1.0e-6 * measured.abs(),
            "{measured:.10e} against {predicted:.10e}"
        );
    }

    /// Training lowers the loss, and a class left out of `classes` keeps
    /// predicting exactly zero.
    #[test]
    fn a_fit_reduces_the_loss_and_leaves_excluded_classes_at_zero() {
        let set = synthetic();
        let mut model = small_model(3);
        let options = FitOptions {
            epochs: 600,
            batch_rows: 3,
            learning_rate: 1.0e-2,
            final_rate: 1.0e-3,
            shift_penalty: 1.0e-4,
            classes: Some(vec!["increment".into(), "hubbard".into()]),
            ..FitOptions::default()
        };
        let mut losses = Vec::new();
        fit(&set, &mut model, &options, &mut |report| {
            losses.push(report.loss);
            Ok(())
        })
        .expect("fit");
        assert!(
            losses[losses.len() - 1] < 0.1 * losses[0],
            "{} from {}",
            losses[losses.len() - 1],
            losses[0]
        );
        let shifts = model.predict(&set.molecules[0]).expect("shifts");
        for entry in slot_classes() {
            let moved = shifts
                .raw(entry.id)
                .is_some_and(|raw| raw.iter().any(|&x| x != 0.0));
            let wanted = ["increment", "hubbard"].contains(&entry.id);
            assert_eq!(moved, wanted, "{}", entry.id);
            assert_eq!(model.class_is_rigid(entry.id), !wanted, "{}", entry.id);
        }

        let unknown = FitOptions {
            classes: Some(vec!["no_such_class".into()]),
            ..options
        };
        let error = fit(&set, &mut model, &unknown, &mut |_| Ok(()))
            .expect_err("unknown class")
            .to_string();
        assert!(error.contains("no_such_class"), "{error}");
    }

    /// The rate multiplier of every weight, from the bounds of the registry:
    /// `s/c` for the last map of a head, zero for a head that is left out,
    /// one for the rest.
    fn units(model: &NnModel, classes: Option<&[String]>) -> Vec<f64> {
        let mut unit = vec![1.0; model.parameters.len()];
        for tensor in model.tensor_layout() {
            let bound = if tensor.name.starts_with("density.2.") {
                DENSITY_BOUND
            } else {
                match slot_classes().iter().find(|entry| {
                    let head =
                        tensor.name.starts_with("readout.") || tensor.name.starts_with("global.");
                    head && tensor.name.contains(&format!(".{}.", entry.id))
                        && tensor.name.rsplit('.').nth(1) == Some("2")
                }) {
                    Some(entry)
                        if classes
                            .is_some_and(|wanted| !wanted.iter().any(|id| id == entry.id)) =>
                    {
                        0.0
                    }
                    Some(entry) => entry.bound,
                    None => continue,
                }
            };
            unit[tensor.offset..tensor.offset + tensor.len].fill(bound / 1.0e-4);
        }
        unit
    }

    /// Adam with decoupled decay, clipping and the running average, written
    /// from the definition: the moments are summed anew over all gradients.
    struct Replay {
        unit: Vec<f64>,
        weights: Vec<f64>,
        average: Vec<f64>,
        history: Vec<Vec<f64>>,
    }

    impl Replay {
        fn step(&mut self, gradient: &[f64], rate: f64, options: &FitOptions) {
            let natural: Vec<f64> = gradient
                .iter()
                .zip(&self.unit)
                .map(|(g, u)| g * u)
                .collect();
            let norm = natural.iter().map(|g| g * g).sum::<f64>().sqrt();
            let clip = if options.clip_norm > 0.0 {
                (options.clip_norm / norm).min(1.0)
            } else {
                1.0
            };
            self.history
                .push(natural.iter().map(|g| g * clip).collect());
            let t = self.history.len();
            let keep = options.average_decay.min((1 + t) as f64 / (10 + t) as f64);
            for i in 0..self.weights.len() {
                let moment = |beta: f64, power: i32| -> f64 {
                    self.history
                        .iter()
                        .rev()
                        .enumerate()
                        .map(|(age, g)| (1.0 - beta) * beta.powi(age as i32) * g[i].powi(power))
                        .sum::<f64>()
                        / (1.0 - beta.powi(t as i32))
                };
                let direction = moment(0.9, 1) / (moment(0.999, 2).sqrt() + 1.0e-12);
                let old = self.weights[i];
                self.weights[i] =
                    old - rate * options.weight_decay * old - rate * self.unit[i] * direction;
                self.average[i] = keep * self.average[i] + (1.0 - keep) * self.weights[i];
            }
        }
    }

    fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs() / (1.0 + a.abs()))
            .fold(0.0, f64::max)
    }

    /// Every step of the optimizer, for each way clipping, decay and the
    /// average can act, and for a model with and without the density head.
    #[test]
    fn every_step_of_the_fit_optimizer_is_the_defined_update() {
        let one = vec!["increment".to_string()];
        for (model, clip_norm, weight_decay, average_decay, classes) in [
            (small_model(3), 0.0, 0.0, 0.0, None),
            (small_model(3), 1.0e9, 0.3, 0.999, None),
            (small_model(3), 0.5, 0.0, 0.3, None),
            (small_model(3), 0.5, 0.3, 0.999, Some(one.as_slice())),
            (with_density_head(4), 0.5, 0.3, 0.999, None),
        ] {
            let mut model = model;
            let options = FitOptions {
                clip_norm,
                weight_decay,
                average_decay,
                ..FitOptions::default()
            };
            let mut optimizer = FitOptimizer::new(&mut model, classes).expect("optimizer");
            let mut replay = Replay {
                unit: units(&model, classes),
                weights: model.parameters.clone(),
                average: model.parameters.clone(),
                history: Vec::new(),
            };
            assert!(replay.unit.iter().any(|&u| u > 1.0));
            assert_eq!(replay.unit.contains(&0.0), classes.is_some());
            let mut rng = SplitMix64::new(8);
            for step in 0..12 {
                // Large and small steps, so that the clip acts on some of them only.
                let size = [1.0, 1.0e-7, 0.0, 1.0e-3][step % 4];
                let gradient: Vec<f64> = model
                    .parameters
                    .iter()
                    .map(|_| size * rng.next_symmetric())
                    .collect();
                let rate = 1.0e-3 * (1.0 + step as f64);
                optimizer.update(&mut model.parameters, &gradient, rate, &options);
                replay.step(&gradient, rate, &options);
                let (weights, average) = (
                    largest_difference(&model.parameters, &replay.weights),
                    largest_difference(optimizer.average(), &replay.average),
                );
                assert!(
                    weights < 1.0e-11 && average < 1.0e-11,
                    "clip {clip_norm}, decay {weight_decay}, average {average_decay}, step {step}: {weights:e}, {average:e}"
                );
            }
        }
    }

    /// The whole fit step by step: the warm-up and the cosine of the rate, the
    /// loss of every epoch and the averaged weights it hands out.
    #[test]
    fn every_epoch_of_a_fit_is_the_replayed_epoch() {
        let set = synthetic();
        for average_decay in [0.999, 0.0] {
            let options = FitOptions {
                epochs: 130,
                batch_rows: set.rows.len(),
                learning_rate: 1.0e-2,
                final_rate: 1.0e-3,
                average_decay,
                ..FitOptions::default()
            };
            let mut model = small_model(3);
            let mut current = model.clone();
            let mut replay = Replay {
                unit: units(&model, None),
                weights: model.parameters.clone(),
                average: model.parameters.clone(),
                history: Vec::new(),
            };
            let rows: Vec<usize> = (0..set.rows.len()).collect();
            let mut gradient = vec![0.0; model.parameters.len()];
            let mut seen = 0usize;
            fit(&set, &mut model, &options, &mut |report| {
                let progress = seen as f64 / 130.0;
                let cosine = (std::f64::consts::PI * progress).cos();
                let rate = (0.01 * (seen + 1) as f64).min(1.0) * (0.0055 + 0.0045 * cosine);
                assert!(
                    (report.rate - rate).abs() < 1.0e-15,
                    "epoch {}: rate {}, not {rate}",
                    report.epoch,
                    report.rate
                );
                current.parameters.copy_from_slice(&replay.weights);
                let loss = loss_and_gradient(&set, &rows, &current, &options, &mut gradient)?;
                assert!(
                    (report.loss - loss).abs() < 1.0e-7 * loss,
                    "epoch {}: loss {}, not {loss}",
                    report.epoch,
                    report.loss
                );
                replay.step(&gradient, rate, &options);
                let expected = if average_decay > 0.0 {
                    &replay.average
                } else {
                    &replay.weights
                };
                let difference = largest_difference(&report.model.parameters, expected);
                assert!(
                    difference < 1.0e-6,
                    "epoch {}: weights differ by {difference:e}",
                    report.epoch
                );
                seen += 1;
                Ok(())
            })
            .expect("fit");
            assert_eq!(seen, 130);
        }
    }

    /// With the weights held still, every epoch must show the mean loss of all
    /// rows, whatever the batches and the order: each row once, none twice.
    #[test]
    fn every_epoch_uses_every_row_once() {
        let mut set = synthetic();
        for k in 0..4 {
            let mut row = set.rows[k % 3].clone();
            row.reference += 1.0e-3 * (k + 1) as f64;
            set.rows.push(row);
        }
        let mut gradient = vec![0.0; small_model(3).parameters.len()];
        for batch_rows in 1..=8 {
            let options = FitOptions {
                epochs: 5,
                batch_rows,
                learning_rate: 0.0,
                final_rate: 0.0,
                ..FitOptions::default()
            };
            let mut model = small_model(3);
            let all: Vec<usize> = (0..set.rows.len()).collect();
            let single = FitOptions {
                shift_penalty: 0.0,
                ..options.clone()
            };
            let loss = loss_and_gradient(&set, &all, &model, &single, &mut gradient).expect("loss");
            fit(&set, &mut model, &single, &mut |report| {
                assert!(
                    (report.loss - loss).abs() < 1.0e-12 * loss,
                    "batches of {batch_rows}, epoch {}: {} is not {loss}",
                    report.epoch,
                    report.loss
                );
                Ok(())
            })
            .expect("fit");
        }
    }

    /// The store continues after an interruption, drops a torn last record
    /// and refuses the file of another setting.
    #[test]
    fn the_response_store_resumes_and_refuses_another_contract() {
        let directory = std::env::temp_dir().join(format!(
            "gxtb-response-store-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let path = directory.join("store.responses");
        let calculator = calculator();
        let scf = GeneratedScfOptions::default();
        let contract = ResponseStore::contract("tables", &scf);
        let molecules = [water(0.0), water(0.1)];
        let labels = ["a".to_string(), "b".to_string()];
        let first = {
            let mut store = ResponseStore::open(&path, contract).expect("fresh");
            assert!(store.is_empty());
            store
                .responses(&calculator, &molecules, &labels, &scf, &mut |_, _| {})
                .expect("responses")
        };
        let bytes = std::fs::read(&path).expect("file");
        std::fs::write(&path, &bytes[..bytes.len() - 5]).expect("tear");
        let mut store = ResponseStore::open(&path, contract).expect("reopen");
        assert_eq!(store.len(), 1);
        let mut computed = 0;
        let second = store
            .responses(&calculator, &molecules, &labels, &scf, &mut |_, total| {
                computed = total;
            })
            .expect("resumed");
        assert_eq!(computed, 1, "only the torn record is computed again");
        for (a, b) in first.iter().zip(&second) {
            let (a, b) = (a.as_ref().expect("a"), b.as_ref().expect("b"));
            assert!((a.energy - b.energy).abs() < 1.0e-9);
        }

        let mut tighter = scf.clone();
        tighter.scf.energy_tolerance *= 0.1;
        let error = ResponseStore::open(&path, ResponseStore::contract("tables", &tighter))
            .err()
            .expect("another threshold")
            .to_string();
        assert!(
            error.contains("other parameters or SCF thresholds"),
            "{error}"
        );

        // A value that is not a number, in the first and in the last record
        // (the energy follows the 24-byte header, the key and a flag).
        let good = std::fs::read(&path).expect("file");
        for at in [24 + 17, good.len() - 8] {
            let mut damaged = good.clone();
            damaged[at..at + 8].copy_from_slice(&f64::NAN.to_le_bytes());
            std::fs::write(&path, &damaged).expect("damage");
            let error = ResponseStore::open(&path, contract)
                .err()
                .expect("a damaged store")
                .to_string();
            assert!(error.contains("not finite"), "{error}");
        }
        // The format without the populations, and a file of another kind.
        for magic in [b"GXRSP001", b"GXNNv005"] {
            let mut other = good.clone();
            other[..8].copy_from_slice(magic);
            std::fs::write(&path, &other).expect("write");
            let error = ResponseStore::open(&path, contract)
                .err()
                .expect("another format")
                .to_string();
            assert!(error.contains("is not a response store"), "{error}");
        }
        std::fs::remove_file(&path).expect("clean up");
        std::fs::remove_dir(&directory).expect("clean up");
    }
}
