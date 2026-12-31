// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Training machinery for NN-xTB models: dataset, loss, optimizer, loop.
//!
//! # What the v0.4.0 loop trains, honestly
//!
//! The loss is the per-atom ENERGY error against reference energies from an
//! extended-XYZ dataset. The gradient chain is
//!
//! ```text
//! ∂L/∂θ = Σ_molecules (∂L/∂E) · (∂E/∂Δp) · (∂Δp/∂θ)
//!                                 ↑ adjoint          ↑ NnModel::backward
//! ```
//!
//! `∂E/∂Δp` is analytic for all seventeen classes through
//! [`super::adjoint_analytic`] and [`super::adjoint_jet`]. The differences in
//! [`super::adjoint`] are validation references and fallbacks for unsupported
//! loss factors or parameter points, not the default energy training path.
//!
//! FORCE and DIPOLE losses: the finite difference probes the WHOLE weighted
//! scalar loss (each probe is a converged SCF whose gradient and dipole are
//! read alongside its energy), so `∂L/∂Δp` covers every enabled term at once
//! — which is why it remains the fallback for every class without a closed
//! form. Since design §11 (the analytic force-loss adjoint) the FORCE term also has an analytic route for the
//! all seventeen classes through [`mod@super::force_adjoint`] and
//! [`mod@super::force_adjoint_jet`], subject to parameter-point guards:
//!
//! ```text
//! dL/dx = (∂L/∂E)(∂E/∂x)  +  Σ_c (∂L/∂g_c)(∂²E/∂x ∂R_c)
//!          └── analytic NN parameter adjoints                  └── the analytic force-loss adjoint (`3N` CPHF solves, not `2·slots` SCFs)
//! ```
//!
//! The DIPOLE term has no analytic factor (`∂μ/∂Δp`), so a loss carrying one
//! keeps the difference for every class except `increment`.
//!
//! WHICH force the force term compares is [`TrainOptions::force_target`]. The
//! default is the DEPLOYED force `g = E_R + E_x x_R` (what inference reports),
//! whose weight gradient is [`super::force_training`]'s: one directional
//! derivative of the slopes `μ` (one path Fock, one CPHF solve, one frozen
//! path-Hessian row) plus the network's `∇_θ[E_x · (x_R r)]` (one dual sweep),
//! `r = ∂L/∂g`. The fixed-shift surrogate `g = E_R` (the `E_{xR}` tables
//! above) stays for what the deployed route does not serve: the narrow
//! widths and periodic cells.
//!
//! # Determinism
//!
//! Every stochastic choice (initialization, shuffling) comes from the config's
//! seed through [`super::layers::SplitMix64`], so a training run reproduces
//! from its config file exactly. A checkpoint that cannot be reproduced from
//! its recorded configuration is a checkpoint nobody can debug.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::{Atom, Molecule};

use super::adjoint;
use super::layers::SplitMix64;
use super::model::NnModel;
use super::registry::implemented_classes;
use super::shifts::NnParameterShifts;

/// One labelled structure.
///
/// Every reference is OPTIONAL, including the energy: a structure that appears
/// only as a species in a reaction has no absolute reference energy of its own,
/// and demanding one would make reaction datasets unrepresentable. A term of
/// the objective is evaluated for a sample only when its own reference is
/// present; a weight without a reference is an error naming the frame, never a
/// silently skipped term.
#[derive(Clone, Debug)]
pub struct Sample {
    /// The structure (positions in bohr; charge and multiplicity from the
    /// file's `charge=` / `multiplicity=` tags).
    pub molecule: Molecule,
    /// Reference total energy (Hartree), from the `energy=` tag.
    pub energy: Option<f64>,
    /// Reference forces (Eh/bohr, the force = -dE/dR), when the frame
    /// carries them as columns 5-7 of the atom lines.
    pub forces: Option<Vec<[f64; 3]>>,
    /// Reference dipole (a.u.), when the comment line carries
    /// `dipole="x y z"`.
    pub dipole: Option<[f64; 3]>,
    /// Reference static polarizability (a.u., bohr³), when the comment line
    /// carries `polarizability="xx yy zz xy xz yz"`. Stored as the full
    /// symmetric tensor.
    pub polarizability: Option<[[f64; 3]; 3]>,
    /// Reference magnetizability (a.u.), when the comment line carries
    /// `magnetizability="xx yy zz xy xz yz"`.
    pub magnetizability: Option<[[f64; 3]; 3]>,
    /// Where it came from, for error messages.
    pub label: String,
}

impl Sample {
    /// Whether the structure carries any reference of its own (a FRAME); a
    /// reaction dataset's structures carry none — their references belong to
    /// the reactions.
    pub fn is_labeled(&self) -> bool {
        self.energy.is_some()
            || self.forces.is_some()
            || self.dipole.is_some()
            || self.polarizability.is_some()
            || self.magnetizability.is_some()
    }

    /// The reference energy, or an error naming the frame.
    fn require_energy(&self) -> Result<f64> {
        self.energy.ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "{}: energy_weight > 0 but the frame carries no energy= tag",
                self.label
            ))
        })
    }
}

/// One subset of a reaction dataset — a GMTKN55 "benchmark" in the WTMAD-2
/// sense.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Subset {
    /// The name the manifest gives it; the WTMAD-2 report keys on it.
    pub name: String,
}

/// One reaction: a signed combination of structures with a reference energy.
///
/// `ΔE = Σ_k coeff_k · E(structure_k)`, compared against [`Self::reference`].
/// The coefficients are INTEGERS (checked at ingestion): a stoichiometry of
/// `0.5` is a dataset that has silently halved a reaction, and a
/// floating-point coefficient read from a CSV is exactly how that happens.
#[derive(Clone, Debug, PartialEq)]
pub struct Reaction {
    /// Where it came from, for error messages.
    pub label: String,
    /// Index into [`TrainingSet::subsets`].
    pub subset: usize,
    /// `(index into TrainingSet::samples, stoichiometric coefficient)`.
    pub terms: Vec<(usize, i32)>,
    /// Reference reaction energy in HARTREE (converted once, at ingestion).
    pub reference: f64,
}

/// A dataset as the training loop sees it: structures, and optionally the
/// reactions built from them.
///
/// A FRAME dataset has samples with their own references and no reactions; a
/// REACTION dataset has samples that may carry no absolute energy at all and a
/// reaction list that does. Both are the same type because the loss is the same
/// loss — the reaction term just distributes one residual over several
/// structures.
#[derive(Clone, Debug, Default)]
pub struct TrainingSet {
    /// Dataset name, for reports.
    pub name: String,
    /// Every structure, in ingestion order.
    pub samples: Vec<Sample>,
    /// Subsets, in manifest order. Empty for a frame dataset.
    pub subsets: Vec<Subset>,
    /// Reactions, grouped by subset in manifest order. Empty for a frame
    /// dataset.
    pub reactions: Vec<Reaction>,
    /// The WTMAD-2 subset weights of the FULL dataset this set came from, one
    /// per entry of `subsets`. Empty means "compute them from my own
    /// reactions".
    ///
    /// # Why a split has to carry them
    ///
    /// The weights are `|ΔE|_avg,total / |ΔE|_avg,i` over the whole dataset.
    /// Recomputing them from a HALF gives different numbers — a subset the
    /// holdout drew no reaction from would not even be defined — and then the
    /// training loss and the holdout loss are weighted sums with DIFFERENT
    /// weights, so the gap between them is partly bookkeeping. Carrying the
    /// full-dataset basis keeps them one comparable scalar and keeps the
    /// weights the dataset constants the adjoints assume they are.
    pub subset_weights: Vec<f64>,
}

impl TrainingSet {
    /// A frame dataset: structures only.
    pub fn from_samples(name: impl Into<String>, samples: Vec<Sample>) -> Self {
        Self {
            name: name.into(),
            samples,
            subsets: Vec::new(),
            reactions: Vec::new(),
            subset_weights: Vec::new(),
        }
    }

    /// The per-subset WTMAD-2 weights this set's reaction term uses: the
    /// full-dataset basis when it carries one, otherwise computed from its own
    /// references.
    fn weight_basis(&self) -> Result<Vec<f64>> {
        if self.subset_weights.len() == self.subsets.len() && !self.subset_weights.is_empty() {
            return Ok(self.subset_weights.clone());
        }
        let grouped = self.subset_references();
        let entries: Vec<super::metrics::SubsetEnergies<'_>> = grouped
            .iter()
            .map(|(name, reference)| super::metrics::SubsetEnergies {
                name: name.as_str(),
                reference: reference.as_slice(),
                predicted: None,
            })
            .collect();
        Ok(super::metrics::wtmad2(&entries)?
            .subsets
            .iter()
            .map(|subset| subset.weight)
            .collect())
    }

    /// Whether this set carries reactions.
    pub fn has_reactions(&self) -> bool {
        !self.reactions.is_empty()
    }

    /// The reference reaction energies grouped by subset, in manifest order —
    /// what [`super::metrics::wtmad2`] consumes.
    pub fn subset_references(&self) -> Vec<(String, Vec<f64>)> {
        let mut grouped: Vec<(String, Vec<f64>)> = self
            .subsets
            .iter()
            .map(|subset| (subset.name.clone(), Vec::new()))
            .collect();
        for reaction in &self.reactions {
            if let Some(row) = grouped.get_mut(reaction.subset) {
                row.1.push(reaction.reference);
            }
        }
        grouped
    }

    /// Split into `(train, holdout)` deterministically from `seed`.
    ///
    /// # The two shapes split differently, and they have to
    ///
    /// A FRAME dataset splits its STRUCTURES: each carries its own references,
    /// so a held-out structure is a complete held-out example.
    ///
    /// A REACTION dataset splits its REACTIONS and keeps every structure in
    /// both halves. Splitting the structures would break every reaction that
    /// spans the two — a held-out `h2o_dimer` with a trained `h2o` is not a
    /// held-out reaction, it is a missing species — while splitting the
    /// reactions gives exactly what a holdout is for: reference reaction
    /// energies the optimizer never saw. The structures are shared because
    /// they carry no references of their own; being able to compute `E(h2o)`
    /// is not knowing any answer.
    ///
    /// `fraction <= 0` gives an empty holdout, which the reports name as such
    /// rather than scoring as zero.
    pub fn split(&self, fraction: f64, seed: u64) -> (Self, Self) {
        // The weight basis is computed ONCE, here, from the whole dataset, and
        // stamped into both halves.
        let basis = self.weight_basis().unwrap_or_default();
        let empty = |set: &Self| Self {
            name: set.name.clone(),
            samples: set.samples.clone(),
            subsets: set.subsets.clone(),
            reactions: Vec::new(),
            subset_weights: basis.clone(),
        };
        if !(fraction > 0.0) {
            let mut whole = self.clone();
            whole.subset_weights = basis.clone();
            return (
                whole,
                if self.has_reactions() {
                    empty(self)
                } else {
                    Self::from_samples(self.name.clone(), Vec::new())
                },
            );
        }
        if self.has_reactions() {
            let (train, held) = shuffled_split(self.reactions.len(), fraction, seed);
            let pick = |indices: &[usize]| Self {
                name: self.name.clone(),
                samples: self.samples.clone(),
                subsets: self.subsets.clone(),
                reactions: indices
                    .iter()
                    .map(|index| self.reactions[*index].clone())
                    .collect(),
                subset_weights: basis.clone(),
            };
            (pick(&train), pick(&held))
        } else {
            let (train, held) = shuffled_split(self.samples.len(), fraction, seed);
            let pick = |indices: &[usize]| {
                Self::from_samples(
                    self.name.clone(),
                    indices
                        .iter()
                        .map(|index| self.samples[*index].clone())
                        .collect(),
                )
            };
            (pick(&train), pick(&held))
        }
    }

    /// `(subset name, reference reaction energies, predicted reaction
    /// energies)` from per-structure energies — what
    /// [`super::metrics::wtmad2`] consumes.
    ///
    /// # Errors
    /// An energy list that is not one per structure: zipping a short list
    /// would score the reactions that happened to be computed.
    pub fn predicted_by_subset(
        &self,
        energies: &[f64],
    ) -> Result<Vec<(String, Vec<f64>, Vec<f64>)>> {
        if energies.len() != self.samples.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "predicted reaction energies".to_string(),
                expected: format!("{} structure energies", self.samples.len()),
                actual: format!("{} energies", energies.len()),
            });
        }
        let mut grouped: Vec<(String, Vec<f64>, Vec<f64>)> = self
            .subsets
            .iter()
            .map(|subset| (subset.name.clone(), Vec::new(), Vec::new()))
            .collect();
        for reaction in &self.reactions {
            let mut computed = 0.0;
            for &(index, coefficient) in &reaction.terms {
                computed += coefficient as f64 * energies[index];
            }
            let row = grouped.get_mut(reaction.subset).ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "reaction {} names subset {} which the manifest does not list",
                    reaction.label, reaction.subset
                ))
            })?;
            row.1.push(reaction.reference);
            row.2.push(computed);
        }
        Ok(grouped)
    }

    /// Several datasets as ONE training set: the samples concatenated, every
    /// reaction's structure indices and subset index offset to the merged
    /// lists. Frames (labeled samples) and reaction structures (unlabeled)
    /// may come from different manifests; the objective applies each frame
    /// term to the frames carrying its label and the reaction term to the
    /// reactions. The WTMAD-2 basis is recomputed over the merged subsets.
    ///
    /// # Errors
    /// No set, or a subset name that two sets share (their reactions would be
    /// weighted as one subset).
    pub fn merge(name: impl Into<String>, sets: Vec<TrainingSet>) -> Result<Self> {
        if sets.is_empty() {
            return Err(GxtbError::InvalidInput("no dataset to merge".to_string()));
        }
        let mut merged = Self {
            name: name.into(),
            ..Self::default()
        };
        let mut names = std::collections::BTreeSet::new();
        for set in sets {
            let sample_offset = merged.samples.len();
            let subset_offset = merged.subsets.len();
            for subset in &set.subsets {
                if !names.insert(subset.name.clone()) {
                    return Err(GxtbError::InvalidInput(format!(
                        "subset '{}' appears in two merged datasets; its reactions would be \
                         weighted as one subset",
                        subset.name
                    )));
                }
            }
            merged.samples.extend(set.samples);
            merged.subsets.extend(set.subsets);
            merged
                .reactions
                .extend(set.reactions.into_iter().map(|mut reaction| {
                    reaction.subset += subset_offset;
                    for term in &mut reaction.terms {
                        term.0 += sample_offset;
                    }
                    reaction
                }));
        }
        Ok(merged)
    }

    /// One WTMAD-2 basis for a training set and its separately supplied
    /// holdout: the weights of the UNION of their reactions by subset name,
    /// stamped into both, so the two losses are weighted sums with the same
    /// weights (the basis [`Self::split`] carries for a split).
    ///
    /// # Errors
    /// As the WTMAD-2 weights.
    pub fn share_weight_basis(train: &mut Self, held: &mut Self) -> Result<()> {
        if !train.has_reactions() && !held.has_reactions() {
            return Ok(());
        }
        let mut union: Vec<(String, Vec<f64>)> = Vec::new();
        for set in [&*train, &*held] {
            for (name, references) in set.subset_references() {
                match union.iter_mut().find(|(known, _)| *known == name) {
                    Some((_, list)) => list.extend(references),
                    None => union.push((name, references)),
                }
            }
        }
        let entries: Vec<super::metrics::SubsetEnergies<'_>> = union
            .iter()
            .filter(|(_, reference)| !reference.is_empty())
            .map(|(name, reference)| super::metrics::SubsetEnergies {
                name: name.as_str(),
                reference: reference.as_slice(),
                predicted: None,
            })
            .collect();
        let report = super::metrics::wtmad2(&entries)?;
        let weight_of = |name: &str| {
            report
                .subsets
                .iter()
                .find(|subset| subset.name == name)
                .map_or(0.0, |subset| subset.weight)
        };
        for set in [train, held] {
            set.subset_weights = set
                .subsets
                .iter()
                .map(|subset| weight_of(&subset.name))
                .collect();
        }
        Ok(())
    }

    /// The minibatch of step `step` (module docs of [`train_on`]): `frames`
    /// labeled samples and `reactions` reactions, each drawn from a per-epoch
    /// permutation seeded by `seed` and the epoch, with the reactions'
    /// structures; `0` takes the whole pool. Returns the batch (reaction
    /// indices remapped, the subsets and the weight basis kept) and the two
    /// scale factors `N_frames / B_frames`, `N_reactions / B_reactions` that
    /// make its loss an unbiased estimate of the full-batch objective.
    fn batch(
        &self,
        frames: usize,
        reactions: usize,
        frame_position: usize,
        reaction_position: usize,
        seed: u64,
    ) -> Result<(Self, f64, f64)> {
        let frame_pool: Vec<usize> = (0..self.samples.len())
            .filter(|&i| self.samples[i].is_labeled())
            .collect();
        let picked_frames =
            epoch_batch_at(frame_pool.len(), frames, frame_position, seed ^ 0xF4A3_E5C1);
        let picked_reactions = epoch_batch_at(
            self.reactions.len(),
            reactions,
            reaction_position,
            seed ^ 0x5EAC_7104,
        );
        let mut keep: Vec<usize> = picked_frames.iter().map(|&i| frame_pool[i]).collect();
        for &r in &picked_reactions {
            keep.extend(self.reactions[r].terms.iter().map(|term| term.0));
        }
        keep.sort_unstable();
        keep.dedup();
        let position: std::collections::HashMap<usize, usize> = keep
            .iter()
            .enumerate()
            .map(|(new, &old)| (old, new))
            .collect();
        let batch = Self {
            name: self.name.clone(),
            samples: keep.iter().map(|&i| self.samples[i].clone()).collect(),
            subsets: self.subsets.clone(),
            reactions: picked_reactions
                .iter()
                .map(|&r| {
                    let mut reaction = self.reactions[r].clone();
                    for term in &mut reaction.terms {
                        term.0 = position[&term.0];
                    }
                    reaction
                })
                .collect(),
            subset_weights: self.weight_basis().unwrap_or_default(),
        };
        let scale = |pool: usize, picked: usize| {
            if picked == 0 {
                1.0
            } else {
                pool as f64 / picked as f64
            }
        };
        Ok((
            batch,
            scale(frame_pool.len(), picked_frames.len()),
            scale(self.reactions.len(), picked_reactions.len()),
        ))
    }

    /// This set without the structures `dropped` (ascending indices) and
    /// without every reaction that uses one of them; the rest remapped, the
    /// subsets and the weight basis kept.
    fn without(&self, dropped: &[usize]) -> Self {
        let keep: Vec<usize> = (0..self.samples.len())
            .filter(|i| dropped.binary_search(i).is_err())
            .collect();
        let position: std::collections::HashMap<usize, usize> = keep
            .iter()
            .enumerate()
            .map(|(new, &old)| (old, new))
            .collect();
        Self {
            name: self.name.clone(),
            samples: keep.iter().map(|&i| self.samples[i].clone()).collect(),
            subsets: self.subsets.clone(),
            reactions: self
                .reactions
                .iter()
                .filter(|reaction| {
                    reaction
                        .terms
                        .iter()
                        .all(|term| position.contains_key(&term.0))
                })
                .map(|reaction| {
                    let mut reaction = reaction.clone();
                    for term in &mut reaction.terms {
                        term.0 = position[&term.0];
                    }
                    reaction
                })
                .collect(),
            subset_weights: self.weight_basis().unwrap_or_default(),
        }
    }

    /// Every element the structures contain, ascending.
    pub fn elements(&self) -> Vec<u8> {
        let mut seen: Vec<u8> = self
            .samples
            .iter()
            .flat_map(|sample| sample.molecule.atoms().iter().map(|a| a.atomic_number))
            .collect();
        seen.sort_unstable();
        seen.dedup();
        seen
    }
}

/// Parse an extended-XYZ file into samples.
///
/// The format is the ASE convention: a count line, a comment line carrying
/// `energy=<value>` (Hartree here — this is a Hartree-native code and the
/// config documents it), then `symbol x y z` lines in ÅNGSTRÖM, as extxyz
/// files conventionally are. Multiple frames concatenate.
///
/// Two optional labels ride along: three extra columns per atom line are
/// read as reference FORCES in Eh/bohr (deliberately NOT unit-converted —
/// the mixed convention, positions Å / forces Eh/bohr, is stated in the
/// docs precisely because it is unusual), and a `dipole="x y z"` tag on
/// the comment line is read as a reference dipole in atomic units.
pub fn load_extxyz(path: impl AsRef<Path>) -> Result<Vec<Sample>> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).map_err(|e| {
        GxtbError::InvalidInput(format!("cannot read dataset {}: {e}", path.display()))
    })?;
    let mut lines = text.lines().enumerate().peekable();
    let mut samples = Vec::new();
    while let Some((line_number, count_line)) = lines.next() {
        let trimmed = count_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let count: usize = trimmed.parse().map_err(|_| {
            GxtbError::InvalidInput(format!(
                "{}:{}: expected an atom count, got '{trimmed}'",
                path.display(),
                line_number + 1
            ))
        })?;
        let (comment_number, comment) = lines.next().ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "{}:{}: truncated frame (no comment line)",
                path.display(),
                line_number + 1
            ))
        })?;
        let context = |message: String| {
            GxtbError::InvalidInput(format!(
                "{}:{}: {message}",
                path.display(),
                comment_number + 1
            ))
        };
        let energy = parse_energy(comment)
            .map(|energy_field| {
                energy_field.parse::<f64>().map_err(|_| {
                    GxtbError::InvalidInput(format!(
                        "{}:{}: bad energy value '{energy_field}' — a malformed label must \
                         fail here, not demote the frame to unlabelled",
                        path.display(),
                        comment_number + 1
                    ))
                })
            })
            .transpose()?;
        let dipole = parse_vector_tag(comment, "dipole").map_err(&context)?;
        let polarizability = parse_tensor_tag(comment, "polarizability").map_err(&context)?;
        let magnetizability = parse_tensor_tag(comment, "magnetizability").map_err(&context)?;
        // A tag the objective does not know is a labelling mistake, and the
        // frame would otherwise train on fewer references than its author
        // believed. Checked here, where the comment line is still in hand.
        reject_unknown_reference_tags(comment).map_err(&context)?;
        let (charge, multiplicity) = parse_charge_and_multiplicity(comment).map_err(&context)?;
        let mut atoms = Vec::with_capacity(count);
        let mut forces: Vec<[f64; 3]> = Vec::new();
        for _ in 0..count {
            let (atom_line_number, atom_line) = lines.next().ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "{}:{}: truncated frame (expected {count} atoms)",
                    path.display(),
                    line_number + 1
                ))
            })?;
            let mut fields = atom_line.split_whitespace();
            let symbol = fields.next().ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "{}:{}: empty atom line",
                    path.display(),
                    atom_line_number + 1
                ))
            })?;
            let mut position = [0.0f64; 3];
            for slot in position.iter_mut() {
                let field = fields.next().ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "{}:{}: atom line has fewer than 3 coordinates",
                        path.display(),
                        atom_line_number + 1
                    ))
                })?;
                *slot = field.parse::<f64>().map_err(|_| {
                    GxtbError::InvalidInput(format!(
                        "{}:{}: bad coordinate '{field}'",
                        path.display(),
                        atom_line_number + 1
                    ))
                })? * crate::molecule::BOHR_PER_ANGSTROM;
            }
            let atomic_number = crate::molecule::atomic_number(symbol).ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "{}:{}: unknown element '{symbol}'",
                    path.display(),
                    atom_line_number + 1
                ))
            })?;
            atoms.push(Atom {
                atomic_number,
                position,
            });
            let force_fields: Vec<&str> = fields.collect();
            match force_fields.len() {
                0 => {}
                3 => {
                    let mut force = [0.0f64; 3];
                    for (slot, field) in force.iter_mut().zip(force_fields.iter()) {
                        *slot = field.parse::<f64>().map_err(|_| {
                            GxtbError::InvalidInput(format!(
                                "{}:{}: bad force component '{field}'",
                                path.display(),
                                atom_line_number + 1
                            ))
                        })?;
                    }
                    forces.push(force);
                }
                other => {
                    return Err(GxtbError::InvalidInput(format!(
                        "{}:{}: expected 3 coordinates or 3 coordinates + 3 \
                         force components, got {other} extra fields",
                        path.display(),
                        atom_line_number + 1
                    )));
                }
            }
        }
        if !forces.is_empty() && forces.len() != count {
            return Err(GxtbError::InvalidInput(format!(
                "{}: frame {}: {} of {count} atoms carry forces — label all \
                 atoms or none",
                path.display(),
                samples.len(),
                forces.len()
            )));
        }
        if energy.is_none()
            && forces.is_empty()
            && dipole.is_none()
            && polarizability.is_none()
            && magnetizability.is_none()
        {
            return Err(context("frame carries no reference: supply energy=<Hartree>, complete force columns, or a response-property tag".into()));
        }
        samples.push(Sample {
            molecule: Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity)?,
            energy,
            forces: (!forces.is_empty()).then_some(forces),
            dipole,
            polarizability,
            magnetizability,
            label: format!("{}#frame{}", path.display(), samples.len()),
        });
    }
    if samples.is_empty() {
        return Err(GxtbError::InvalidInput(format!(
            "{} contains no frames",
            path.display()
        )));
    }
    Ok(samples)
}

/// Every reference tag the objective understands, plus the structural tags the
/// molecule parser owns.
///
/// A comment line carrying anything else is REFUSED. The alternative — ignore
/// what we do not recognise — turns a typo (`polarisability=`, the British
/// spelling; `dipol=`) into a frame that trains on one reference fewer than its
/// author intended, with no symptom at all.
const KNOWN_REFERENCE_TAGS: &[&str] = &[
    "energy",
    "dipole",
    "polarizability",
    "magnetizability",
    "forces",
];

/// Tags owned by the structure layer rather than by the objective.
const KNOWN_STRUCTURAL_TAGS: &[&str] = &[
    "charge",
    "q",
    "total_charge",
    "multiplicity",
    "mult",
    "spin_multiplicity",
    "uhf",
    "lattice",
    "pbc",
    "properties",
    "comment",
    "name",
    "label",
    "subset",
];

/// Split an extended-XYZ comment line into `key=value` pairs, honouring
/// double-quoted values. The same convention
/// [`crate::molecule`] parses its own metadata with.
fn comment_tags(comment: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let mut chars = comment.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        let mut key = String::new();
        let mut has_value = false;
        for c in chars.by_ref() {
            if c == '=' {
                has_value = true;
                break;
            }
            if c.is_whitespace() {
                break;
            }
            key.push(c);
        }
        if !has_value {
            continue;
        }
        let mut value = String::new();
        if chars.peek() == Some(&'"') {
            chars.next();
            for c in chars.by_ref() {
                if c == '"' {
                    break;
                }
                value.push(c);
            }
        } else {
            while let Some(&c) = chars.peek() {
                if c.is_whitespace() {
                    break;
                }
                value.push(c);
                chars.next();
            }
        }
        pairs.push((key, value));
    }
    pairs
}

/// Refuse a comment tag the loss does not know.
fn reject_unknown_reference_tags(comment: &str) -> std::result::Result<(), String> {
    for (key, _) in comment_tags(comment) {
        let lower = key.trim().to_ascii_lowercase();
        if KNOWN_REFERENCE_TAGS.contains(&lower.as_str())
            || KNOWN_STRUCTURAL_TAGS.contains(&lower.as_str())
        {
            continue;
        }
        return Err(format!(
            "unknown reference tag '{key}'. The objective knows {KNOWN_REFERENCE_TAGS:?}; a tag \
             it does not know would leave the frame training on one reference fewer than its \
             author intended, with no other symptom"
        ));
    }
    Ok(())
}

/// `charge=` and `multiplicity=` off the comment line, defaulting to a neutral
/// singlet.
fn parse_charge_and_multiplicity(comment: &str) -> std::result::Result<(i32, u8), String> {
    let mut charge = 0i32;
    let mut multiplicity = 1u8;
    for (key, value) in comment_tags(comment) {
        match key.trim().to_ascii_lowercase().as_str() {
            "charge" | "q" | "total_charge" => {
                charge = value
                    .parse()
                    .map_err(|_| format!("invalid total charge '{value}'"))?;
            }
            "multiplicity" | "mult" | "spin_multiplicity" => {
                multiplicity = value
                    .parse()
                    .map_err(|_| format!("invalid spin multiplicity '{value}'"))?;
                if multiplicity == 0 {
                    return Err("spin multiplicity must be at least 1".to_string());
                }
            }
            _ => {}
        }
    }
    Ok((charge, multiplicity))
}

/// A `key="x y z"` tag. Absent → `Ok(None)`; present but malformed → `Err`,
/// because a mislabelled frame demoting itself to "unlabelled" would silently
/// drop its reference (the caller adds file/line context).
fn parse_vector_tag(comment: &str, key: &str) -> std::result::Result<Option<[f64; 3]>, String> {
    let Some(fields) = tag_fields(comment, key)? else {
        return Ok(None);
    };
    if fields.len() != 3 {
        return Err(format!(
            "the {key} tag must carry exactly 3 components, got {}",
            fields.len()
        ));
    }
    let mut vector = [0.0f64; 3];
    for (slot, field) in vector.iter_mut().zip(&fields) {
        *slot = field
            .parse()
            .map_err(|_| format!("bad {key} component '{field}'"))?;
    }
    Ok(Some(vector))
}

/// A `key="xx yy zz xy xz yz"` tag, expanded into the full symmetric tensor.
///
/// Six components, VOIGT-like order with the diagonal first. A symmetric rank-2
/// tensor has six independent entries and writing all nine invites a file whose
/// off-diagonal halves disagree — which is a reference that is not a
/// polarizability at all.
fn parse_tensor_tag(
    comment: &str,
    key: &str,
) -> std::result::Result<Option<[[f64; 3]; 3]>, String> {
    let Some(fields) = tag_fields(comment, key)? else {
        return Ok(None);
    };
    if fields.len() != 6 {
        return Err(format!(
            "the {key} tag must carry exactly 6 components (xx yy zz xy xz yz), got {}",
            fields.len()
        ));
    }
    let mut values = [0.0f64; 6];
    for (slot, field) in values.iter_mut().zip(&fields) {
        *slot = field
            .parse()
            .map_err(|_| format!("bad {key} component '{field}'"))?;
    }
    let tensor = [
        [values[0], values[3], values[4]],
        [values[3], values[1], values[5]],
        [values[4], values[5], values[2]],
    ];
    Ok(Some(tensor))
}

/// The whitespace-split contents of a `key="..."` tag.
fn tag_fields(comment: &str, key: &str) -> std::result::Result<Option<Vec<String>>, String> {
    let needle = format!("{key}=\"");
    let Some(start) = comment.find(&needle) else {
        // A bare `key=value` with no quotes is a single field; accept it so a
        // one-component tag does not have to be quoted.
        if let Some((_, value)) = comment_tags(comment)
            .into_iter()
            .find(|(k, _)| k.trim().eq_ignore_ascii_case(key))
        {
            return Ok(Some(value.split_whitespace().map(str::to_string).collect()));
        }
        return Ok(None);
    };
    let rest = &comment[start + needle.len()..];
    let Some(end) = rest.find('"') else {
        return Err(format!("unterminated {key}=\"...\" tag"));
    };
    Ok(Some(
        rest[..end].split_whitespace().map(str::to_string).collect(),
    ))
}

/// The raw value of the `energy=` tag, or `None` when the tag is absent.
/// Parsing happens at the caller so a malformed value gets its own honest
/// error instead of reading as a missing tag.
fn parse_energy(comment: &str) -> Option<&str> {
    comment
        .split_whitespace()
        .find_map(|token| token.strip_prefix("energy="))
        .map(|value| value.trim_matches('"'))
}

/// Which force the force loss compares with the reference forces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForceTarget {
    /// The deployed model's `g = E_R + E_x x_R` — what inference reports —
    /// trained through [`super::force_training`]: the wide network widths,
    /// molecular, closed shell, no field, no solvation, and no term whose
    /// column is a finite difference (dipole, polarizability,
    /// magnetizability).
    Deployed,
    /// The fixed-shift component `g = E_R` alone, trained through the
    /// `E_{xR}` tables (the narrow widths and periodic cells).
    FixedShift,
}

impl ForceTarget {
    /// The config spelling.
    pub fn name(self) -> &'static str {
        match self {
            Self::Deployed => "deployed",
            Self::FixedShift => "fixed_shift",
        }
    }

    /// Parse the config spelling.
    ///
    /// # Errors
    /// Anything but `deployed` or `fixed_shift`.
    pub fn parse(text: &str) -> Result<Self> {
        match text {
            "deployed" => Ok(Self::Deployed),
            "fixed_shift" => Ok(Self::FixedShift),
            other => Err(GxtbError::InvalidInput(format!(
                "force_target must be \"deployed\" or \"fixed_shift\", got \"{other}\""
            ))),
        }
    }
}

/// Training hyperparameters. Everything a run needs; the `gxtb-rs-train` binary
/// fills this from its TOML file and every field has the config's name.
#[derive(Clone, Debug)]
pub struct TrainOptions {
    /// Class ids to train. Empty = every implemented class. Ids are validated
    /// against the registry so a typo is an error, not a silently-untrained
    /// head.
    pub classes: Vec<String>,
    /// Optimizer steps (each walks the full dataset).
    pub steps: usize,
    /// AdamW learning rate.
    pub learning_rate: f64,
    /// AdamW decoupled weight decay.
    pub weight_decay: f64,
    /// Epsilon denominator (historical) or stable epsilon-free log-RMS state.
    pub adam_denominator: AdamDenominator,
    /// Gradient-norm clip; 0 disables. The default 0.5 is the global
    /// gradient-norm clip of the paper's reference implementation (CodeOcean
    /// capsule 1479726, `train_unified.yaml`, MIT), the value gfn2-rs records
    /// having adopted from it; the paper's text itself states no clip.
    pub clip_norm: f64,
    /// Reduce-on-plateau learning-rate schedule (NN-xTB Methods: patience
    /// 10, factor 0.5, minimum 1e-9, training stopped when the minimum is
    /// reached and the monitored loss still does not improve). `None` keeps
    /// the learning rate constant.
    pub lr_schedule: Option<PlateauSchedule>,
    /// Auto monitors holdout loss when available; TrainEma observes complete
    /// training batches without additional model evaluations.
    pub lr_monitor: PlateauMonitor,
    /// Seed for every stochastic choice (initialization, shuffling).
    pub seed: u64,
    /// FD fraction for the loss adjoint (see [`adjoint::DEFAULT_RAW_STEP`]).
    pub adjoint_fraction: f64,
    /// Weight of the per-atom energy MSE ((Eh/atom)²). Zero disables the
    /// term and skips its evaluation.
    pub energy_weight: f64,
    /// Weight of the per-component force MSE ((Eh/bohr)²). Zero disables
    /// the term and skips the (expensive) gradient SCF. Which force it
    /// compares is [`Self::force_target`].
    pub force_weight: f64,
    /// The force the force term compares with the reference (module docs).
    pub force_target: ForceTarget,
    /// Labeled structures (frames) per step; `0` walks every frame each step.
    pub batch_frames: usize,
    /// Reactions per step (with their structures); `0` walks every reaction.
    pub batch_reactions: usize,
    /// Weight of the dipole squared-norm error (a.u.²). Zero disables the
    /// term.
    ///
    /// NO ANALYTIC ROUTE: `∂μ/∂Δp` does not exist in this crate, so a dipole
    /// weight puts every class on the exact central difference OVER `Δp` of
    /// the whole scalar loss. That is a directed difference of a converged
    /// quantity — not an approximation of the loss, but `2·slots` SCF solves
    /// per sample per step. Named here and in `docs/nn-xtb.md`.
    pub dipole_weight: f64,
    /// Weight of the static-polarizability squared Frobenius error (a.u.²,
    /// i.e. bohr⁶). Zero disables the term and skips the three field CPHF
    /// solves.
    ///
    /// NO ANALYTIC ROUTE: `∂α/∂Δp` would be a third derivative `(F, F, Δp)`
    /// and does not exist; same directed difference as the dipole.
    pub polarizability_weight: f64,
    /// Weight of the magnetizability squared Frobenius error (a.u.²). Zero
    /// disables the term.
    ///
    /// The production entry point [`crate::magnetic::susceptibility::magnetizability`] is
    /// itself a typed refusal (the imaginary response and magnetizability), so a non-zero weight here surfaces
    /// THAT refusal by name rather than inventing a number. See the objective
    /// table in `docs/nn-xtb.md`.
    pub magnetizability_weight: f64,
    /// Weight of the reaction-energy squared error ((Eh)²), for a dataset that
    /// carries reactions. Zero disables the term.
    ///
    /// The reaction energy is a signed sum of total energies, so this term's
    /// adjoint IS the energy adjoint — design §11 (analytic NN parameter adjoints) — with a per-structure
    /// cotangent `2·w·residual·coeff_k`.
    pub reaction_weight: f64,
    /// How the reaction term's residuals are weighted across subsets.
    pub normalization: Normalization,
    /// Structure mean (historical) or separate force/energy reference means.
    pub loss_averaging: LossAveraging,
    /// Fixed force residual scale in Eh/bohr for force_energy_mean.
    pub force_loss_scale: f64,
    /// Fixed weighted energy residual scale in Eh for force_energy_mean.
    pub reaction_loss_scale: f64,
    /// Coefficient of the smooth saturation barrier (see
    /// [`saturation_penalty_and_gradient`]). Zero (the default) disables it.
    pub saturation_penalty: f64,
    /// Where the barrier starts, in units of the `tanh` argument
    /// `u = c·x/s`. `0.9` is the default diagnostic threshold: `tanh(0.9) =
    /// 0.716`, so a slot past it has spent 72% of its bound and its gradient
    /// has fallen to `sech²(0.9) = 0.49` of its value at the origin.
    pub saturation_warn: f64,
    /// Print every N steps (0 = silent).
    pub report_every: usize,
    /// Evaluate the HOLDOUT every N steps (0 = never).
    ///
    /// A holdout pass is a full SCF per held-out structure — plus the field
    /// CPHF solves when the polarizability term is on — so the cadence is the
    /// user's choice and its cost is stated in `docs/nn-xtb.md`. The
    /// default is every step, which is right for the dataset sizes this loop
    /// is built for and wrong for a large one.
    pub eval_every: usize,
    /// How many structures are converged at once (0 = one per worker thread).
    ///
    /// An EXECUTION knob, not part of the objective: the structures of a step
    /// are independent, their results are collected in sample order and the
    /// shared gradient is accumulated serially in that order, so every value
    /// — loss, gradient, checkpoint — is bit for bit the serial one at any
    /// setting (`the_parallel_step_is_the_serial_step_bit_for_bit`). What it
    /// does change is peak memory: each structure in flight holds its own SCF
    /// state, including the `3N`-long derivative families when the force term
    /// is on. `1` is the serial loop.
    pub parallel_structures: usize,
}

/// How reaction residuals are weighted across subsets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Normalization {
    /// Every reaction counts the same.
    #[default]
    None,
    /// Each subset's residuals are scaled by the WTMAD-2 weight
    /// `w_i = |ΔE|_avg,total / |ΔE|_avg,i` — large-reaction subsets down,
    /// small-reaction subsets up, so a conformer set is not drowned out by an
    /// atomisation set.
    ///
    /// The weights are DATASET CONSTANTS (they read only the references), so
    /// every design §11 parameter and force-loss adjoint is unchanged by this choice: the loss
    /// picks up a constant factor per reaction and `∂L/∂Δp` picks up the same
    /// one. Asserted by
    /// `super::metrics::tests::the_subset_weights_do_not_depend_on_the_predictions`.
    Wtmad2,
}

/// The outer normalization of the objective, independent of subset weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LossAveraging {
    /// Sum the enabled terms and divide by the number of structure views.
    #[default]
    StructureMean,
    /// Average force frames and energy references separately, normalize by
    /// fixed residual scales and combine with normalized task weights.
    ForceEnergyMean,
}

/// Numerically distinct representations of Adam's adaptive moments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AdamDenominator {
    /// Historical m_hat / (sqrt(v_hat) + 1e-8).
    #[default]
    Epsilon,
    /// Store q=m/sqrt(v) and log(sqrt(v/beta2^step)); no-history updates are zero.
    /// No epsilon, direct tiny squares or division by a vanishing RMS.
    LogRms,
}

impl AdamDenominator {
    /// Parse the TOML spelling.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "epsilon" => Ok(Self::Epsilon),
            "log_rms" => Ok(Self::LogRms),
            _ => Err(GxtbError::InvalidInput(format!(
                "unknown adam_denominator '{name}'; implemented: epsilon, log_rms"
            ))),
        }
    }

    /// The TOML spelling.
    pub fn name(self) -> &'static str {
        match self {
            Self::Epsilon => "epsilon",
            Self::LogRms => "log_rms",
        }
    }
}

impl LossAveraging {
    /// Parse the TOML spelling.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "structure_mean" => Ok(Self::StructureMean),
            "force_energy_mean" => Ok(Self::ForceEnergyMean),
            _ => Err(GxtbError::InvalidInput(format!(
                "unknown loss_averaging '{name}'; implemented: structure_mean, force_energy_mean"
            ))),
        }
    }

    /// The TOML spelling.
    pub fn name(self) -> &'static str {
        match self {
            Self::StructureMean => "structure_mean",
            Self::ForceEnergyMean => "force_energy_mean",
        }
    }
}

impl Normalization {
    /// Parse a config string.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "none" => Ok(Self::None),
            "wtmad2" | "wtmad-2" => Ok(Self::Wtmad2),
            other => Err(GxtbError::InvalidInput(format!(
                "unknown normalization '{other}'; implemented: none, wtmad2"
            ))),
        }
    }

    /// The config spelling.
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Wtmad2 => "wtmad2",
        }
    }
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            classes: Vec::new(),
            steps: 100,
            learning_rate: 1.0e-3,
            weight_decay: 1.0e-4,
            adam_denominator: AdamDenominator::Epsilon,
            clip_norm: 0.5,
            lr_schedule: Some(PlateauSchedule::default()),
            lr_monitor: PlateauMonitor::Auto,
            seed: 2026,
            adjoint_fraction: adjoint::DEFAULT_RAW_STEP,
            energy_weight: 1.0,
            force_weight: 0.0,
            force_target: ForceTarget::Deployed,
            batch_frames: 0,
            batch_reactions: 0,
            dipole_weight: 0.0,
            polarizability_weight: 0.0,
            magnetizability_weight: 0.0,
            reaction_weight: 0.0,
            normalization: Normalization::None,
            loss_averaging: LossAveraging::StructureMean,
            force_loss_scale: 1.0,
            reaction_loss_scale: 1.0,
            saturation_penalty: 0.0,
            saturation_warn: DEFAULT_SATURATION_WARN,
            report_every: 10,
            eval_every: 1,
            parallel_structures: 0,
        }
    }
}

/// Where the saturation diagnostic and the optional barrier start, in units of
/// `u = c·x/s`.
///
/// `tanh(0.9) = 0.716` and `sech²(0.9) = 0.49`: a slot past this has committed
/// 72% of its bound and lost half its gradient, which is the point at which a
/// head is on its way to stopping learning. It is a REPORTING threshold by
/// default — nothing is clamped, and the map stays `C^∞`.
pub const DEFAULT_SATURATION_WARN: f64 = 0.9;

impl TrainOptions {
    /// Resolve task means into constant weights for the shared scalar and
    /// adjoint helpers. The existing outer structure mean then cancels out:
    /// L = a_f mean_frames(MSE_F / scale_F^2)
    ///   + a_e mean_references(w_subset residual_E^2 / scale_E^2).
    ///
    /// Neither scales nor weights depend on the current predictions.
    pub(crate) fn objective_options(&self, set: &TrainingSet) -> Result<Self> {
        let mut resolved = self.clone();
        if self.loss_averaging == LossAveraging::StructureMean {
            if self.force_loss_scale != 1.0 || self.reaction_loss_scale != 1.0 {
                return Err(GxtbError::InvalidInput(
                    "residual scales require loss_averaging = \"force_energy_mean\"".into(),
                ));
            }
            return Ok(resolved);
        }
        for (name, value) in [
            ("force_loss_scale", self.force_loss_scale),
            ("reaction_loss_scale", self.reaction_loss_scale),
        ] {
            if !value.is_finite()
                || value <= 0.0
                || !(value * value).is_finite()
                || value * value == 0.0
            {
                return Err(GxtbError::InvalidInput(format!(
                    "{name} must have a finite positive square"
                )));
            }
        }
        if !self.force_weight.is_finite()
            || self.force_weight <= 0.0
            || !self.reaction_weight.is_finite()
            || self.reaction_weight <= 0.0
            || self.energy_weight != 0.0
            || self.dipole_weight != 0.0
            || self.polarizability_weight != 0.0
            || self.magnetizability_weight != 0.0
        {
            return Err(GxtbError::InvalidInput(
                "force_energy_mean requires positive force/reaction weights and no other property terms".into(),
            ));
        }
        let forces = set.samples.iter().filter(|s| s.forces.is_some()).count();
        let energies = set.reactions.len();
        if forces == 0 || energies == 0 {
            return Err(GxtbError::InvalidInput(
                "force_energy_mean requires both force frames and reaction/interaction-energy references".into(),
            ));
        }
        let sum = self.force_weight + self.reaction_weight;
        resolved.force_weight = (self.force_weight / sum) * set.samples.len() as f64
            / (forces as f64 * self.force_loss_scale.powi(2));
        resolved.reaction_weight = (self.reaction_weight / sum) * set.samples.len() as f64
            / (energies as f64 * self.reaction_loss_scale.powi(2));
        if !sum.is_finite()
            || !resolved.force_weight.is_finite()
            || !resolved.reaction_weight.is_finite()
            || resolved.force_weight <= 0.0
            || resolved.reaction_weight <= 0.0
        {
            return Err(GxtbError::InvalidInput(
                "task normalization weights are not finite and positive".into(),
            ));
        }
        // The low-level helpers now see ordinary constant weights. The
        // original options must be used to resolve a different evaluation set.
        resolved.loss_averaging = LossAveraging::StructureMean;
        resolved.force_loss_scale = 1.0;
        resolved.reaction_loss_scale = 1.0;
        Ok(resolved)
    }

    /// The set of trained class ids, validated against the registry.
    pub fn trained_classes(&self) -> Result<Vec<&'static str>> {
        if self.classes.is_empty() {
            return Ok(implemented_classes().map(|entry| entry.id).collect());
        }
        self.classes
            .iter()
            .map(|id| super::registry::class(id).map(|entry| entry.id))
            .collect()
    }

    /// [`Self::trained_classes`] for `model`: the default set is every class
    /// the model PREDICTS (the global classes only when it carries global
    /// heads — a model without them has no weights behind those columns), and
    /// an explicit list naming a class the model does not predict is refused
    /// by name rather than trained as a column no weight can move.
    pub fn trained_classes_for(&self, model: &NnModel) -> Result<Vec<&'static str>> {
        let classes = self.trained_classes()?;
        if self.classes.is_empty() {
            return Ok(classes
                .into_iter()
                .filter(|id| model.predicts(id))
                .collect());
        }
        if let Some(id) = classes.iter().find(|id| !model.predicts(id)) {
            return Err(GxtbError::InvalidInput(format!(
                "[train] classes lists '{id}', which this model does not predict (a global \
                 class needs [model] global_heads = true; a checkpoint written before the \
                 global heads can be grown into one with them)"
            )));
        }
        Ok(classes)
    }

    /// Which trained classes take the ANALYTIC gradient column under these
    /// loss weights, and which fall back to [`super::adjoint`]'s exact
    /// full-SCF difference.
    ///
    /// The routing rule, in one place because [`train`] and the `gxtb-rs-train`
    /// binary both need it and two copies of it would drift: a class is
    /// analytic when EVERY factor its loss terms need is analytic.
    ///
    ///  * `∂E/∂x` — design §11 (analytic NN parameter adjoints) — exists for every class
    ///    ([`super::adjoint_analytic::ANALYTIC_CLASSES`] for mechanism A,
    ///    [`super::adjoint_jet::JET_ADJOINT_CLASSES`] for mechanism B/C).
    ///  * `∂²E/∂x∂R_c` — design §11 (the analytic force-loss adjoint) — exists for
    ///    [`super::force_adjoint::FORCE_ADJOINT_CLASSES`] only, so a loss with
    ///    a force term restricts to that set.
    ///  * `∂μ/∂x` has no analytic route at all, so a loss with a dipole term
    ///    restricts to `increment`, whose per-atom offset moves neither the
    ///    forces nor the dipole.
    ///
    /// `shifts`, when given, is the parameter point the columns will be taken
    /// at: a point the geometry CPHF cannot see
    /// ([`super::force_adjoint::shift_invisible_to_the_geometry_cphf`]) takes
    /// EVERY class off the analytic route under a force loss, because
    /// `P^{(R)}` is shared and a class that never touched the offending
    /// parameter still inherits its error.
    ///
    /// Returns `(analytic, finite_difference)`, both in `trained` order.
    pub fn gradient_routes(
        &self,
        trained: &[&'static str],
        shifts: Option<&NnParameterShifts>,
    ) -> (Vec<&'static str>, Vec<&'static str>) {
        let force_loss = self.force_weight > 0.0;
        // Every term whose factor `∂(property)/∂Δp` has NO analytic route in
        // this crate. One of them anywhere puts the whole column on the exact
        // difference, because the difference probes the WHOLE scalar loss and
        // cannot be split per term.
        let dipole_loss = self.dipole_weight > 0.0
            || self.polarizability_weight > 0.0
            || self.magnetizability_weight > 0.0;
        let energy_only_loss = !force_loss && !dipole_loss;
        // The deployed-force route differentiates the slopes of EVERY class
        // along one path; with no finite-difference term beside it every
        // first-order class is analytic.
        let deployed_force =
            force_loss && self.force_target == ForceTarget::Deployed && !dipole_loss;
        let cphf_blind = shifts
            .and_then(super::force_adjoint::shift_invisible_to_the_geometry_cphf)
            .is_some();
        let analytic: Vec<&'static str> = trained
            .iter()
            .copied()
            .filter(|id| {
                if *id == "increment" {
                    return true;
                }
                let first_order = super::adjoint_analytic::ANALYTIC_CLASSES.contains(id)
                    || super::adjoint_jet::JET_ADJOINT_CLASSES.contains(id);
                if !first_order {
                    return false;
                }
                if energy_only_loss || deployed_force {
                    return true;
                }
                !dipole_loss
                    && force_loss
                    && !cphf_blind
                    && super::force_adjoint::FORCE_ADJOINT_CLASSES.contains(id)
            })
            .collect();
        let difference: Vec<&'static str> = trained
            .iter()
            .copied()
            .filter(|id| !analytic.contains(id))
            .collect();
        (analytic, difference)
    }
}

/// Reduce-on-plateau learning-rate schedule — PyTorch's `ReduceLROnPlateau`
/// in `mode = "min"`, `threshold_mode = "rel"`, `cooldown = 0`, with the
/// NN-xTB settings as defaults (Methods, "Training": initial rate 1e-3,
/// "a reduce-on-plateau scheduling scheme, with a patience parameter of 10
/// and a decay factor of 0.5", stopped "when the learning rate scheduler
/// reaches the minimum learning rate of 1e-9, and the validation loss does not
/// improve").
///
/// The monitored quantity is the HOLDOUT loss when the run has a holdout —
/// consulted only at the steps where it is evaluated (`eval_every`) — and the
/// training loss otherwise. An evaluation counts as an improvement when it is
/// below `best·(1 − threshold)`; after more than `patience` evaluations
/// without one the rate is multiplied by `factor` (never below `min_lr`) and
/// the count restarts. With `stop_at_min_lr`, a further `patience + 1`
/// evaluations without improvement AT the minimum end the run.
#[derive(Clone, Debug, PartialEq)]
pub struct PlateauSchedule {
    pub factor: f64,
    pub patience: usize,
    pub threshold: f64,
    pub min_lr: f64,
    pub stop_at_min_lr: bool,
}

impl Default for PlateauSchedule {
    fn default() -> Self {
        Self {
            factor: 0.5,
            patience: 10,
            threshold: 1.0e-4,
            min_lr: 1.0e-9,
            stop_at_min_lr: true,
        }
    }
}

impl PlateauSchedule {
    /// Refuse settings under which the schedule is not a schedule.
    pub fn validate(&self) -> Result<()> {
        if !(self.factor > 0.0 && self.factor < 1.0) {
            return Err(GxtbError::InvalidInput(format!(
                "lr_factor must lie in (0, 1), got {}",
                self.factor
            )));
        }
        if !(self.threshold >= 0.0) || !self.threshold.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "lr_threshold must be a finite non-negative number, got {}",
                self.threshold
            )));
        }
        if !(self.min_lr >= 0.0) || !self.min_lr.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "lr_min must be a finite non-negative number, got {}",
                self.min_lr
            )));
        }
        Ok(())
    }
}

/// What one schedule evaluation did.
#[derive(Clone, Debug, PartialEq)]
pub enum PlateauEvent {
    /// Nothing changed (an improvement, or a bad evaluation within patience).
    None,
    /// The rate was reduced.
    Reduced { from: f64, to: f64 },
    /// At the minimum rate with no improvement past patience: stop the run.
    Stop,
}

/// Which loss controls the learning rate. Holdout reporting is independent.
#[derive(Clone, Debug, PartialEq)]
pub enum PlateauMonitor {
    Auto,
    TrainEma(TrainEmaOptions),
}

/// Smooth training loss, compare with one span earlier, and require sustained
/// insufficient relative decay. Warmup and cooldown count complete batches.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainEmaOptions {
    pub span: usize,
    pub warmup: usize,
    pub cooldown: usize,
}

impl Default for TrainEmaOptions {
    fn default() -> Self {
        Self {
            span: 30,
            warmup: 30,
            cooldown: 30,
        }
    }
}

impl TrainEmaOptions {
    pub fn validate(&self) -> Result<()> {
        if self.span < 2 || self.warmup < self.span || self.warmup.checked_add(self.span).is_none()
        {
            return Err(GxtbError::InvalidInput("training EMA requires lr_ema_span >= 2, lr_ema_warmup >= span and a finite observation window".into()));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct TrainEmaState {
    options: TrainEmaOptions,
    observations: usize,
    value: f64,
    history: std::collections::VecDeque<f64>,
    bad: usize,
    cooldown_left: usize,
}

/// AdamW with decoupled weight decay, on the model's flat parameter vector.
///
/// Hand-rolled for the same reason the backward passes are: it is thirty lines
/// against a fixed data layout, and a dependency would not be smaller.
pub struct AdamW {
    denominator: AdamDenominator,
    last_adaptive_step_norm: f64,
    first_moment: Vec<f64>,
    second_moment: Vec<f64>,
    step: usize,
    /// The CONFIGURED (initial) rate; the resume check compares this one.
    pub learning_rate: f64,
    pub weight_decay: f64,
    /// The rate the next update uses — the configured one until a
    /// [`PlateauSchedule`] reduces it.
    current_learning_rate: f64,
    /// Reduce-on-plateau state: the best monitored loss so far and the
    /// evaluations since it.
    plateau_best: f64,
    plateau_bad: usize,
    train_ema: Option<TrainEmaState>,
    /// Nominal positions in the shuffled frame and reaction streams.
    /// Legacy checkpoints derive these from step * original batch size.
    sampler_positions: Option<(usize, usize)>,
}

impl AdamW {
    const BETA1: f64 = 0.9;
    const BETA2: f64 = 0.999;
    const EPSILON: f64 = 1.0e-8;

    /// A fresh optimizer for `count` parameters.
    pub fn new(count: usize, learning_rate: f64, weight_decay: f64) -> Self {
        Self::with_denominator(count, learning_rate, weight_decay, AdamDenominator::Epsilon)
    }

    /// Construct the requested state representation. LogRms stores the ratio
    /// q=m/sqrt(v) in the first vector and log(sqrt(v/beta2^step)) in the
    /// second. The undecayed accumulator is unchanged on a zero gradient,
    /// avoiding repeated additions to a large negative logarithm.
    pub fn with_denominator(
        count: usize,
        learning_rate: f64,
        weight_decay: f64,
        denominator: AdamDenominator,
    ) -> Self {
        Self {
            denominator,
            last_adaptive_step_norm: 0.0,
            first_moment: vec![0.0; count],
            second_moment: vec![
                if denominator == AdamDenominator::LogRms {
                    f64::NEG_INFINITY
                } else {
                    0.0
                };
                count
            ],
            step: 0,
            learning_rate,
            weight_decay,
            current_learning_rate: learning_rate,
            plateau_best: f64::INFINITY,
            plateau_bad: 0,
            train_ema: None,
            sampler_positions: None,
        }
    }

    /// Start a new objective with fresh moments and schedule, keeping the
    /// existing shuffled-stream positions when they were recorded.
    pub(crate) fn reset_with_sampler(
        count: usize,
        options: &TrainOptions,
        metadata: &super::checkpoint::CheckpointMetadata,
    ) -> Result<Self> {
        let mut fresh = Self::with_denominator(
            count,
            options.learning_rate,
            options.weight_decay,
            options.adam_denominator,
        );
        fresh.sampler_positions = match (
            metadata.get("sampler.frames"),
            metadata.get("sampler.reactions"),
        ) {
            (None, None) => None,
            (Some(frames), Some(reactions)) => Some((
                frames
                    .parse()
                    .map_err(|_| GxtbError::InvalidInput("invalid sampler.frames".into()))?,
                reactions
                    .parse()
                    .map_err(|_| GxtbError::InvalidInput("invalid sampler.reactions".into()))?,
            )),
            _ => {
                return Err(GxtbError::InvalidInput(
                    "incomplete sampler positions".into(),
                ));
            }
        };
        Ok(fresh)
    }

    /// The rate the next update uses.
    pub fn current_learning_rate(&self) -> f64 {
        self.current_learning_rate
    }

    /// Norm of the last adaptive parameter step, excluding decoupled decay.
    pub fn last_adaptive_step_norm(&self) -> f64 {
        self.last_adaptive_step_norm
    }

    /// Change monitoring policy without altering Adam moments, update count,
    /// shuffled-stream positions or the current rate.
    pub(crate) fn reset_schedule_state(&mut self) {
        self.plateau_best = f64::INFINITY;
        self.plateau_bad = 0;
        self.train_ema = None;
    }

    /// Apply an explicitly authenticated rate change. Moments, their encoding,
    /// bias-correction step and sampler positions remain exact. Monitoring is
    /// restarted because its observations belong to the previous rate.
    pub(crate) fn migrate_learning_rate(&mut self, rate: f64) -> Result<f64> {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(GxtbError::InvalidInput(
                "learning-rate migration requires a finite positive rate".into(),
            ));
        }
        let previous = self.current_learning_rate;
        self.learning_rate = rate;
        self.current_learning_rate = rate;
        self.reset_schedule_state();
        Ok(previous)
    }

    /// Observe one complete batch's pre-update loss. Compare the EMA with its
    /// value `span` complete batches earlier after both windows are warm.
    pub fn train_ema_step(
        &mut self,
        schedule: &PlateauSchedule,
        options: &TrainEmaOptions,
        metric: f64,
    ) -> Result<PlateauEvent> {
        options.validate()?;
        schedule.validate()?;
        if !metric.is_finite() || metric < 0.0 {
            return Err(GxtbError::InvalidInput(
                "training EMA requires a finite non-negative loss".into(),
            ));
        }
        if self
            .train_ema
            .as_ref()
            .is_some_and(|state| state.options != *options)
        {
            return Err(GxtbError::InvalidInput(
                "training EMA settings changed without an explicit schedule migration".into(),
            ));
        }
        let state = self.train_ema.get_or_insert_with(|| TrainEmaState {
            options: options.clone(),
            observations: 0,
            value: metric,
            history: std::collections::VecDeque::new(),
            bad: 0,
            cooldown_left: 0,
        });
        if state.observations > 0 {
            let alpha = 2.0 / (options.span as f64 + 1.0);
            state.value = alpha.mul_add(metric - state.value, state.value);
        }
        state.observations = state.observations.checked_add(1).ok_or_else(|| {
            GxtbError::InvalidInput("training EMA observation count overflow".into())
        })?;
        state.history.push_back(state.value);
        let reference = if state.history.len() > options.span {
            state.history.pop_front()
        } else {
            None
        };
        if state.cooldown_left > 0 {
            state.cooldown_left -= 1;
            state.bad = 0;
            return Ok(PlateauEvent::None);
        }
        if state.observations < options.warmup + options.span {
            return Ok(PlateauEvent::None);
        }
        let Some(reference) = reference else {
            return Ok(PlateauEvent::None);
        };
        if state.value < reference * (1.0 - schedule.threshold) {
            state.bad = 0;
            return Ok(PlateauEvent::None);
        }
        state.bad = state.bad.saturating_add(1);
        if state.bad <= schedule.patience {
            return Ok(PlateauEvent::None);
        }
        state.bad = 0;
        state.cooldown_left = options.cooldown;
        Ok(self.reduce_learning_rate(schedule))
    }

    fn reduce_learning_rate(&mut self, schedule: &PlateauSchedule) -> PlateauEvent {
        let from = self.current_learning_rate;
        let to = (from * schedule.factor).max(schedule.min_lr);
        if to < from {
            self.current_learning_rate = to;
            PlateauEvent::Reduced { from, to }
        } else if schedule.stop_at_min_lr {
            PlateauEvent::Stop
        } else {
            PlateauEvent::None
        }
    }

    /// One reduce-on-plateau evaluation of `metric` (PyTorch semantics, see
    /// [`PlateauSchedule`]).
    pub fn plateau_step(&mut self, schedule: &PlateauSchedule, metric: f64) -> PlateauEvent {
        if metric < self.plateau_best * (1.0 - schedule.threshold)
            || self.plateau_best.is_infinite()
        {
            self.plateau_best = metric;
            self.plateau_bad = 0;
            return PlateauEvent::None;
        }
        self.plateau_bad += 1;
        if self.plateau_bad <= schedule.patience {
            return PlateauEvent::None;
        }
        self.plateau_bad = 0;
        self.reduce_learning_rate(schedule)
    }

    /// Exact optimizer state carried in optional GXNN v002 metadata. Legacy
    /// model files remain inference-compatible and start with fresh moments.
    pub fn store(&self, metadata: &mut super::checkpoint::CheckpointMetadata) {
        self.store_summary(metadata);
        for (key, values) in [
            ("adam.first", &self.first_moment),
            ("adam.second", &self.second_moment),
        ] {
            let encoded: String = values
                .iter()
                .map(|v| format!("{:016x}", v.to_bits()))
                .collect();
            metadata.set(key, &encoded);
        }
    }

    /// Save the exact optimizer and model using bounded write buffers.
    /// The file is byte-compatible with `store` plus `save_with_metadata`.
    pub fn save_checkpoint(
        &self,
        model: &NnModel,
        metadata: &super::checkpoint::CheckpointMetadata,
        path: impl AsRef<std::path::Path>,
    ) -> Result<()> {
        let mut summary = super::checkpoint::CheckpointMetadata::default();
        for (key, value) in metadata.entries() {
            if key != "adam.first" && key != "adam.second" {
                summary.set(key, value);
            }
        }
        self.store_summary(&mut summary);
        super::checkpoint::save_with_hex_vectors(
            model,
            &summary,
            &[
                ("adam.first", &self.first_moment),
                ("adam.second", &self.second_moment),
            ],
            path.as_ref(),
        )
    }

    pub(crate) fn store_summary(&self, metadata: &mut super::checkpoint::CheckpointMetadata) {
        if self.denominator == AdamDenominator::LogRms {
            metadata.set("adam.denominator", self.denominator.name());
            metadata.set("adam.second_encoding", "log_undecayed_rms_v1");
        } else {
            metadata.remove("adam.denominator");
            metadata.remove("adam.second_encoding");
        }
        metadata.set("adam.step", &self.step.to_string());
        metadata.set_number("adam.learning_rate", self.learning_rate);
        metadata.set_number("adam.weight_decay", self.weight_decay);
        metadata.set_number("adam.current_learning_rate", self.current_learning_rate);
        metadata.set_number("plateau.best", self.plateau_best);
        metadata.set("plateau.bad", &self.plateau_bad.to_string());
        if let Some(state) = &self.train_ema {
            metadata.set("plateau.train_ema.version", "1");
            metadata.set("plateau.train_ema.span", &state.options.span.to_string());
            metadata.set(
                "plateau.train_ema.warmup",
                &state.options.warmup.to_string(),
            );
            metadata.set(
                "plateau.train_ema.cooldown",
                &state.options.cooldown.to_string(),
            );
            metadata.set(
                "plateau.train_ema.observations",
                &state.observations.to_string(),
            );
            metadata.set_number("plateau.train_ema.value", state.value);
            metadata.set("plateau.train_ema.bad", &state.bad.to_string());
            metadata.set(
                "plateau.train_ema.cooldown_left",
                &state.cooldown_left.to_string(),
            );
            metadata.set(
                "plateau.train_ema.history",
                &state
                    .history
                    .iter()
                    .map(|v| format!("{:016x}", v.to_bits()))
                    .collect::<String>(),
            );
        } else {
            for key in [
                "version",
                "span",
                "warmup",
                "cooldown",
                "observations",
                "value",
                "bad",
                "cooldown_left",
                "history",
            ] {
                metadata.remove(&format!("plateau.train_ema.{key}"));
            }
        }
        if let Some((frames, reactions)) = self.sampler_positions {
            metadata.set("sampler.frames", &frames.to_string());
            metadata.set("sampler.reactions", &reactions.to_string());
        }
    }

    pub fn restore(
        count: usize,
        options: &TrainOptions,
        metadata: &super::checkpoint::CheckpointMetadata,
    ) -> Result<Self> {
        let mut optimizer = Self::with_denominator(
            count,
            options.learning_rate,
            options.weight_decay,
            options.adam_denominator,
        );
        let Some(step) = metadata.get("adam.step") else {
            return Ok(optimizer);
        };
        let bad =
            || GxtbError::InvalidInput("invalid or incompatible AdamW checkpoint metadata".into());
        if AdamDenominator::parse(metadata.get("adam.denominator").unwrap_or("epsilon"))?
            != options.adam_denominator
        {
            return Err(bad());
        }
        if optimizer.denominator == AdamDenominator::LogRms
            && metadata.get("adam.second_encoding") != Some("log_undecayed_rms_v1")
        {
            return Err(bad());
        }
        optimizer.step = step.parse().map_err(|_| bad())?;
        optimizer.sampler_positions = match (
            metadata.get("sampler.frames"),
            metadata.get("sampler.reactions"),
        ) {
            (None, None) => None,
            (Some(frames), Some(reactions)) => Some((
                frames.parse().map_err(|_| bad())?,
                reactions.parse().map_err(|_| bad())?,
            )),
            _ => return Err(bad()),
        };
        if metadata.get_number("adam.learning_rate") != Some(options.learning_rate)
            || metadata.get_number("adam.weight_decay") != Some(options.weight_decay)
        {
            return Err(bad());
        }
        // The schedule state (absent in checkpoints written before the
        // schedule existed: those resume at the configured rate).
        if let Some(current) = metadata.get_number("adam.current_learning_rate") {
            if !(current > 0.0) || !current.is_finite() || current > options.learning_rate {
                return Err(bad());
            }
            optimizer.current_learning_rate = current;
        }
        if let Some(best) = metadata.get_number("plateau.best") {
            optimizer.plateau_best = best;
        }
        if let Some(bad_count) = metadata.get("plateau.bad") {
            optimizer.plateau_bad = bad_count.parse().map_err(|_| bad())?;
        }
        if metadata.get("plateau.train_ema.version").is_some() {
            if metadata.get("plateau.train_ema.version") != Some("1") {
                return Err(bad());
            }
            let PlateauMonitor::TrainEma(settings) = &options.lr_monitor else {
                return Err(bad());
            };
            settings.validate()?;
            let integer = |name: &str| -> Result<usize> {
                metadata
                    .get(&format!("plateau.train_ema.{name}"))
                    .ok_or_else(bad)?
                    .parse()
                    .map_err(|_| bad())
            };
            if (integer("span")?, integer("warmup")?, integer("cooldown")?)
                != (settings.span, settings.warmup, settings.cooldown)
            {
                return Err(bad());
            }
            let observations = integer("observations")?;
            let value = metadata
                .get_number("plateau.train_ema.value")
                .ok_or_else(bad)?;
            let bad_count = integer("bad")?;
            let cooldown_left = integer("cooldown_left")?;
            let encoded = metadata.get("plateau.train_ema.history").ok_or_else(bad)?;
            if observations == 0
                || !value.is_finite()
                || value < 0.0
                || cooldown_left > settings.cooldown
                || options
                    .lr_schedule
                    .as_ref()
                    .is_none_or(|plan| bad_count > plan.patience)
                || encoded.len() != observations.min(settings.span).saturating_mul(16)
                || !encoded.is_ascii()
            {
                return Err(bad());
            }
            let mut history = std::collections::VecDeque::new();
            for chunk in encoded.as_bytes().chunks_exact(16) {
                let number = f64::from_bits(
                    u64::from_str_radix(std::str::from_utf8(chunk).map_err(|_| bad())?, 16)
                        .map_err(|_| bad())?,
                );
                if !number.is_finite() || number < 0.0 {
                    return Err(bad());
                }
                history.push_back(number);
            }
            if history.back().map(|v| v.to_bits()) != Some(value.to_bits()) {
                return Err(bad());
            }
            optimizer.train_ema = Some(TrainEmaState {
                options: settings.clone(),
                observations,
                value,
                history,
                bad: bad_count,
                cooldown_left,
            });
        } else if metadata
            .entries()
            .iter()
            .any(|(key, _)| key.starts_with("plateau.train_ema."))
        {
            return Err(bad());
        }
        for (key, values) in [
            ("adam.first", &mut optimizer.first_moment),
            ("adam.second", &mut optimizer.second_moment),
        ] {
            let encoded = metadata.get(key).ok_or_else(bad)?;
            if encoded.len() != count * 16 || !encoded.is_ascii() {
                return Err(bad());
            }
            for (i, value) in values.iter_mut().enumerate() {
                *value = f64::from_bits(
                    u64::from_str_radix(&encoded[i * 16..(i + 1) * 16], 16).map_err(|_| bad())?,
                );
                let valid = if key == "adam.first" {
                    value.is_finite()
                } else if optimizer.denominator == AdamDenominator::Epsilon {
                    value.is_finite() && *value >= 0.0
                } else {
                    value.is_finite() || *value == f64::NEG_INFINITY
                };
                if !valid {
                    return Err(bad());
                }
            }
        }
        if optimizer.denominator == AdamDenominator::LogRms
            && optimizer
                .first_moment
                .iter()
                .zip(&optimizer.second_moment)
                .any(|(&q, &log_rms)| log_rms == f64::NEG_INFINITY && q != 0.0)
        {
            return Err(bad());
        }
        Ok(optimizer)
    }

    /// One update. Decay applies to EVERY parameter, the readout's
    /// zero-initialized last layer included — a zero parameter decays to
    /// zero, so no special-casing is needed there.
    pub fn update(&mut self, parameters: &mut [f64], gradient: &[f64]) {
        debug_assert_eq!(parameters.len(), gradient.len());
        self.step += 1;
        let bias1 = 1.0 - Self::BETA1.powi(self.step as i32);
        let bias2 = 1.0 - Self::BETA2.powi(self.step as i32);
        let mut adaptive_squared = 0.0;
        if self.denominator == AdamDenominator::LogRms {
            let beta2_root = Self::BETA2.sqrt();
            let new_root = (1.0 - Self::BETA2).sqrt();
            let log_decay = 0.5 * Self::BETA2.ln();
            let log_new = new_root.ln();
            // expm1 retains the small bias-correction difference accurately.
            let log_bias1 = -((self.step as f64) * Self::BETA1.ln()).exp_m1();
            let log_bias2 = -((self.step as f64) * Self::BETA2.ln()).exp_m1();
            let bias = log_bias2.sqrt() / log_bias1;
            for index in 0..parameters.len() {
                let g = gradient[index];
                let q = self.first_moment[index];
                let log_accumulator = self.second_moment[index];
                let (next_q, next_log_rms) = if g == 0.0 {
                    if log_accumulator == f64::NEG_INFINITY {
                        (0.0, f64::NEG_INFINITY)
                    } else {
                        (Self::BETA1 / beta2_root * q, log_accumulator)
                    }
                } else if log_accumulator == f64::NEG_INFINITY {
                    (
                        (1.0 - Self::BETA1) * g.signum() / new_root,
                        g.abs().ln() + log_new - self.step as f64 * log_decay,
                    )
                } else {
                    // z_t = v_t/beta2^t = z_(t-1)+(1-beta2) g_t^2/beta2^t.
                    // Normalize both square roots by their larger log magnitude.
                    // One scaled input is exactly one, so hypot stays finite.
                    let log_increment = g.abs().ln() + log_new - self.step as f64 * log_decay;
                    let scale = log_accumulator.max(log_increment);
                    let old_scaled = (log_accumulator - scale).exp();
                    let new_scaled = g.signum() * (log_increment - scale).exp();
                    let rms = old_scaled.hypot(new_scaled);
                    (
                        (Self::BETA1 / beta2_root).mul_add(
                            q * (old_scaled / rms),
                            (1.0 - Self::BETA1) / new_root * (new_scaled / rms),
                        ),
                        scale + rms.ln(),
                    )
                };
                self.first_moment[index] = next_q;
                self.second_moment[index] = next_log_rms;
                let adaptive = bias * next_q;
                adaptive_squared += adaptive * adaptive;
                parameters[index] -=
                    self.current_learning_rate * (adaptive + self.weight_decay * parameters[index]);
            }
            self.last_adaptive_step_norm = self.current_learning_rate * adaptive_squared.sqrt();
            return;
        }
        for index in 0..parameters.len() {
            let g = gradient[index];
            self.first_moment[index] =
                Self::BETA1 * self.first_moment[index] + (1.0 - Self::BETA1) * g;
            self.second_moment[index] =
                Self::BETA2 * self.second_moment[index] + (1.0 - Self::BETA2) * g * g;
            let corrected1 = self.first_moment[index] / bias1;
            let corrected2 = self.second_moment[index] / bias2;
            let adaptive = corrected1 / (corrected2.sqrt() + Self::EPSILON);
            adaptive_squared += adaptive * adaptive;
            // Decoupled decay: applied to the PARAMETER, not folded into the
            // gradient — folding it in is Adam-with-L2, a different optimizer
            // that behaves differently under the adaptive scaling.
            parameters[index] -=
                self.current_learning_rate * (adaptive + self.weight_decay * parameters[index]);
        }
        self.last_adaptive_step_norm = self.current_learning_rate * adaptive_squared.sqrt();
    }
}

/// What one objective term was worth at one step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TermSummary {
    /// Term name, as the config spells its weight.
    pub name: &'static str,
    /// The unit the MAD is in — printed next to every number, because a
    /// dimensionless loss says nothing about whether it is small.
    pub unit: &'static str,
    /// How many references this term was evaluated against.
    pub count: usize,
    /// The term's own mean absolute deviation, in `unit`.
    pub mad: f64,
    /// Weighted squared-error sum before the outer structure mean,
    /// including task normalization and minibatch population factors.
    pub contribution: f64,
    /// `contribution / loss`, so a term that dominates is visible.
    pub share: f64,
}

/// One epoch-style report.
#[derive(Clone, Debug)]
pub struct StepReport {
    /// 0-based optimizer step.
    pub step: usize,
    /// Mean weighted loss over the dataset. The units are whatever the
    /// enabled terms carry — pure energy training keeps the historical
    /// Eh²/atom² reading.
    pub loss: f64,
    /// Every enabled term's own MAD and contribution.
    pub terms: Vec<TermSummary>,
    /// How far the bounded shifts have pushed into the `tanh` plateau.
    pub saturation: SaturationReport,
    /// The saturation barrier's contribution to the loss (0 when off).
    pub penalty: f64,
    /// The HOLDOUT evaluation, when one was due at this step.
    ///
    /// `None` means the cadence did not call for it OR there is no holdout at
    /// all. The two are different and the report distinguishes them: a run
    /// with `validation_fraction = 0` says "no holdout", never a validation
    /// loss of zero.
    pub validation: Option<SetEvaluation>,
    /// The learning rate this step's update used.
    pub learning_rate: f64,
    /// What the learning-rate schedule did after this step.
    pub schedule: PlateauEvent,
}

impl StepReport {
    /// The one line a per-epoch log wants: train and holdout side by side,
    /// with the saturation on the SAME line.
    ///
    /// A long run that diverges has to be diagnosable from the log alone —
    /// learning rate, or slot saturation — without re-running anything, and
    /// that means the three numbers have to be printed together.
    pub fn line(&self) -> String {
        let mut out = format!("step {:>5}: train loss {:.6e}", self.step, self.loss);
        for term in &self.terms {
            out.push_str(&format!(
                " {} {:.3e} {} (loss {:.1}%)",
                term.name,
                term.mad,
                term.unit,
                100.0 * term.share
            ));
        }
        match &self.validation {
            Some(validation) => {
                out.push_str(&format!(" || holdout {}", validation.summary()));
            }
            None => out.push_str(" || holdout -"),
        }
        out.push_str(&format!(
            " || sat {:.1}% past |u|>{:.2}, worst {:.3} ({})",
            100.0 * self.saturation.fraction,
            self.saturation.warn,
            self.saturation.worst,
            self.saturation.worst_class
        ));
        if self.penalty > 0.0 {
            out.push_str(&format!(" barrier {:.3e}", self.penalty));
        }
        out
    }
}

/// Everything the objective reads off ONE converged calculation.
///
/// Assembled by [`evaluate_sample`] from a single SCF, so a run that trains on
/// energies and forces does not converge the same molecule twice.
#[derive(Clone, Debug)]
pub struct SampleValues {
    /// Total energy (Hartree).
    pub energy: f64,
    /// `dE/dR`, flattened `3N`; empty when no term needs it.
    pub gradient: Vec<f64>,
    /// Dipole (a.u.). `None` for a periodic frame, where `Σ q_A r_A` is the
    /// position operator and not a property of the cell (see
    /// [`crate::calculator::CalculationResult::dipole`]); a dipole term on
    /// such a frame is a typed refusal in [`super::train::sample_loss`]
    /// rather than a fit to a lattice-gauge artefact.
    pub dipole: Option<[f64; 3]>,
    /// Static polarizability (a.u.), when a term asked for it.
    pub polarizability: Option<[[f64; 3]; 3]>,
    /// Magnetizability (a.u.), when a term asked for it.
    pub magnetizability: Option<[[f64; 3]; 3]>,
}

/// `f` over `items`, at most `width` at once (0 = one per worker thread),
/// with the results IN ITEM ORDER and the first error in that order returned
/// — what the serial loop `for item in items { f(item)? }` produces, since
/// the items are independent. Bounded in chunks rather than handed to one
/// `par_iter` so that nested parallelism inside `f` (every SCF is itself
/// parallel) cannot put more than `width` structures, and their states, in
/// flight at once.
fn map_structures<T, R, F>(items: &[T], width: usize, f: F) -> Result<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> Result<R> + Sync,
{
    use rayon::prelude::*;
    let width = if width == 0 {
        rayon::current_num_threads()
    } else {
        width
    }
    .max(1);
    let mut out = Vec::with_capacity(items.len());
    for chunk in items.chunks(width) {
        let results: Vec<Result<R>> = if width == 1 {
            chunk.iter().map(&f).collect()
        } else {
            chunk.par_iter().map(&f).collect()
        };
        for result in results {
            out.push(result?);
        }
    }
    Ok(out)
}

/// Converge `sample` at `shifts` and read off exactly the properties the
/// enabled terms need.
///
/// # Routes
///
/// * energy, gradient, dipole — the production assembly, one SCF.
/// * polarizability — [`crate::response::static_polarizability_from_state`] on
///   THAT state (three field CPHF solves, analytic), refusing when a solve did
///   not converge rather than training on an unconverged tensor.
/// * magnetizability — [`crate::magnetic::susceptibility::magnetizability`], which is itself a
///   typed refusal (the imaginary response and magnetizability) in this build; the refusal is propagated with the
///   frame named, never replaced by a number.
pub fn evaluate_sample(
    calculator: &GxtbCalculator,
    sample: &Sample,
    scf_options: &GeneratedScfOptions,
    options: &TrainOptions,
    shifts: &NnParameterShifts,
) -> Result<SampleValues> {
    Ok(evaluate_sample_state(calculator, sample, scf_options, options, shifts, false)?.0)
}

/// Evaluate the deployed model, including the coordinate dependence of its
/// shifts. This is distinct from the current fixed-shift training surrogate.
/// Reuses the converged SCF for the analytic energy slopes; no second SCF.
pub fn evaluate_model_sample(
    calculator: &GxtbCalculator,
    sample: &Sample,
    model: &NnModel,
    scf_options: &GeneratedScfOptions,
    options: &TrainOptions,
) -> Result<SampleValues> {
    let forces = options.force_weight > 0.0;
    if forces && sample.molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "NN-consistent periodic force evaluation is not validated; fixed-shift forces \
             must not be reported as the deployed model's forces"
                .into(),
        ));
    }
    let (shifts, cache) = model.forward(&sample.molecule, forces)?;
    let (mut values, kept) =
        evaluate_sample_state(calculator, sample, scf_options, options, &shifts, forces)?;
    if let Some((state_options, state, captured)) = kept {
        let slopes = match &captured {
            // The streamed state: the mechanism-A closed forms plus the
            // contracted B/C columns — every implemented class (the route was
            // only taken when that holds).
            Some(captured) => energy_slopes(
                calculator,
                &sample.molecule,
                &state_options,
                &state,
                Some(captured),
                &shifts,
                super::adjoint_contracted::CONTRACTED_CLASSES,
            )?,
            None => super::adjoint_analytic::energy_gradient_hybrid_from_state(
                calculator,
                &sample.molecule,
                &state_options,
                &state,
                &shifts,
                super::adjoint::DEFAULT_RAW_STEP,
            )?,
        };
        let mut correction = vec![[0.0; 3]; sample.molecule.len()];
        super::driver::network_chain(
            model,
            &sample.molecule,
            &cache,
            &slopes,
            &shifts,
            &state,
            &mut correction,
            &mut [[0.0; 3]; 3],
        )?;
        for (g, chain) in values.gradient.iter_mut().zip(correction.iter().flatten()) {
            *g += chain;
        }
    }
    Ok(values)
}

/// What phase 1 of a training step keeps per structure: the raw outputs, the
/// forward cache, the values, the analytic slopes (when a column needs them)
/// and the deployed-force slope derivative (force frames under that loss).
type PhaseOne = (
    NnParameterShifts,
    super::model::ForwardCache,
    SampleValues,
    Option<NnParameterShifts>,
    Option<super::force_training::DeployedForceGradient>,
);

/// One sample of the DEPLOYED force loss at the model's current weights: the
/// forward pass, a tight materialized SCF, every class's slopes `E_x`, and
/// the values with the deployed `g = E_R + E_x x_R`
/// ([`super::force_training`]); the state is returned for the gradient route.
struct DeployedSample {
    shifts: NnParameterShifts,
    cache: super::model::ForwardCache,
    values: SampleValues,
    slopes: NnParameterShifts,
    state_options: GeneratedScfOptions,
    state: GeneratedScfState,
}

fn deployed_sample(
    calculator: &GxtbCalculator,
    sample: &Sample,
    model: &NnModel,
    scf_options: &GeneratedScfOptions,
) -> Result<DeployedSample> {
    use super::force_training::{
        all_energy_slopes, deployed_force_refusal, deployed_force_scf_options, deployed_gradient,
    };
    let mut scf = deployed_force_scf_options(scf_options);
    if let Some(why) = deployed_force_refusal(model, &sample.molecule, &scf) {
        return Err(GxtbError::InvalidInput(format!(
            "{}: the deployed-force loss cannot take this frame ({why}); set \
             force_target = \"fixed_shift\" to train the fixed-shift force component instead",
            sample.label
        )));
    }
    let (shifts, cache) = model.forward(&sample.molecule, true)?;
    scf.nn_shifts = Some(Arc::new(shifts.clone()));
    let (result, state) =
        calculator.calculate_with_generated_state(&sample.molecule, scf.clone())?;
    let slopes = all_energy_slopes(calculator, &sample.molecule, &scf, &state, &shifts)?;
    let gradient = deployed_gradient(model, &sample.molecule, &cache, &slopes, &result.gradient)?;
    let values = SampleValues {
        energy: result.energy.total(),
        gradient: gradient.iter().flatten().copied().collect(),
        dipole: result.dipole,
        polarizability: None,
        magnetizability: None,
    };
    Ok(DeployedSample {
        shifts,
        cache,
        values,
        slopes,
        state_options: scf,
        state,
    })
}

/// What [`evaluate_sample_state`] keeps for the analytic `∂E/∂x` columns: the
/// options the state was converged with, the state, and — when the SCF took
/// the streamed route — the adjoints its gradient traced, from which the
/// mechanism-B/C columns are contracted (design §12 (NN-xTB performance)) instead of evaluated
/// slot by slot.
type KeptState = (
    GeneratedScfOptions,
    GeneratedScfState,
    Option<crate::calculator::CapturedAdjoints>,
);

/// Whether a sample whose analytic columns are wanted takes the STREAMED SCF:
/// no property term reads the materialized state, the streamed gradient's
/// screens and the contracted slopes' screens pass (with the derivative
/// buffers the streamed route turns on), and every implemented class is
/// served by the analytic or the contracted half.
fn streams_for_slopes(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &TrainOptions,
) -> bool {
    if options.polarizability_weight > 0.0 || options.magnetizability_weight > 0.0 {
        return false;
    }
    let mut probe = scf.clone();
    probe.include_derivative_buffers = true;
    crate::calculator::streams_by_default(molecule, &probe)
        && super::adjoint_contracted::contracted_route_refusal(calculator, molecule, &probe)
            .is_none()
        && super::registry::implemented_classes().all(|entry| {
            super::adjoint_analytic::ANALYTIC_CLASSES.contains(&entry.id)
                || super::adjoint_contracted::CONTRACTED_CLASSES.contains(&entry.id)
        })
}

/// [`evaluate_sample`], also returning the converged state and the options it
/// was converged with when `keep_state` — so the training loop can take the
/// analytic `∂E/∂x` columns from the SCF it already paid for.
fn evaluate_sample_state(
    calculator: &GxtbCalculator,
    sample: &Sample,
    scf_options: &GeneratedScfOptions,
    options: &TrainOptions,
    shifts: &NnParameterShifts,
    keep_state: bool,
) -> Result<(SampleValues, Option<KeptState>)> {
    let mut scf = scf_options.clone();
    scf.nn_shifts = Some(Arc::new(shifts.clone()));
    // Only the force term reads the geometry gradient. Without it the `3N`
    // derivative families — most of a gradient's cost — are not built; the
    // energy is the one the energy-only SCF converges to (it differs from the
    // buffered route's by the re-convergence of its final pass, ~1e-12
    // relative: `the_energy_only_route_matches_the_buffered_one`).
    let forces = options.force_weight > 0.0;
    scf.include_derivative_buffers = forces;
    let needs_state =
        keep_state || options.polarizability_weight > 0.0 || options.magnetizability_weight > 0.0;
    let (result, mut state, captured) = if keep_state
        && streams_for_slopes(calculator, &sample.molecule, &scf, options)
    {
        // The streamed gradient is paid for even on an energy-only loss: its
        // traced adjoints are what the contracted B/C columns read, and they
        // cost one gradient pass against one frozen-functional evaluation per
        // slot. Its energy is the buffered route's (the final-pass
        // re-convergence, ~1e-12 relative, as above).
        let mut streamed = scf.clone();
        streamed.include_derivative_buffers = true;
        let (result, state, _, captured) =
            crate::calculator::streamed_gradient_captured(calculator, &sample.molecule, streamed)?;
        (result, Some(state), Some(captured))
    } else if needs_state {
        let (result, state) =
            calculator.calculate_with_generated_state(&sample.molecule, scf.clone())?;
        (result, Some(state), None)
    } else {
        (
            calculator.calculate_with_generated_scf(&sample.molecule, scf.clone())?,
            None,
            None,
        )
    };

    let gradient: Vec<f64> = if forces {
        result
            .gradient
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect()
    } else {
        Vec::new()
    };

    let polarizability = if options.polarizability_weight > 0.0 {
        let state = state.as_mut().expect("state requested");
        let alpha = crate::response::static_polarizability_from_state(state, &scf)?;
        // design §2.2: an unconverged response is RETURNED with its warnings by
        // the solver; training on it would fit the network to the residual.
        if !alpha.converged {
            return Err(GxtbError::InvalidInput(format!(
                "{}: the polarizability CPHF did not converge (max residual {:.3e}); training on \
                 an unconverged alpha fits the network to the solver's leftovers. Warnings: {:?}",
                sample.label, alpha.max_cg_residual, alpha.warnings
            )));
        }
        Some(alpha.tensor)
    } else {
        None
    };

    let magnetizability = if options.magnetizability_weight > 0.0 {
        let state = state.as_ref().expect("state requested");
        if state.electronic_state.alpha_density.is_some() {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "the magnetizability objective term on the OPEN-SHELL frame '{}' (the \
                     imaginary CPSCF's open-shell branch)",
                    sample.label
                ),
                stage: "the imaginary response and magnetizability (design §8.2 imaginary-perturbation response and chi)".to_string(),
            });
        }
        let chi = crate::magnetic::susceptibility::magnetizability(
            state,
            &scf,
            crate::magnetic::MagneticModel::LondonPhasePlusTmag,
            crate::magnetic::ExchangeAntisym::TracePairing,
        )?;
        if !chi.converged {
            return Err(GxtbError::InvalidInput(format!(
                "{}: the magnetizability CPSCF did not converge; training on an unconverged \
                 chi fits the network to the solver leftovers",
                sample.label
            )));
        }
        Some(chi.chi)
    } else {
        None
    };

    let values = SampleValues {
        energy: result.energy.total(),
        gradient,
        dipole: result.dipole,
        polarizability,
        magnetizability,
    };
    let kept = if keep_state {
        state.map(|state| (scf, state, captured))
    } else {
        None
    };
    Ok((values, kept))
}

/// Mulliken charge and spin moment (`α − β` electrons) of every atom of a
/// converged state: what the density head of a network reads. A closed shell
/// has zero moments.
///
/// # Errors
/// A state without the populations.
pub(crate) fn atomic_populations(state: &GeneratedScfState) -> Result<(Vec<f64>, Vec<f64>)> {
    let electronic = &state.electronic_state;
    let missing = || GxtbError::InvalidInput("the SCF state carries no atomic populations".into());
    let charges = electronic.atomic_charges.clone().ok_or_else(missing)?;
    let mut moments = vec![0.0; charges.len()];
    if let Some(shells) = &electronic.spin_moments {
        let atoms = electronic.charge_shell_atoms.as_ref().ok_or_else(missing)?;
        if atoms.len() != shells.len() {
            return Err(missing());
        }
        for (&atom, &moment) in atoms.iter().zip(shells) {
            moments[atom] += moment;
        }
    }
    Ok((charges, moments))
}

/// One SCF at `shifts`: the enabled values, every class's `E_x`, and the
/// atomic charges and spin moments, all from it.
#[allow(clippy::type_complexity)]
pub(crate) fn values_and_slopes(
    calculator: &GxtbCalculator,
    sample: &Sample,
    scf_options: &GeneratedScfOptions,
    options: &TrainOptions,
    shifts: &NnParameterShifts,
    classes: &[&'static str],
) -> Result<(SampleValues, NnParameterShifts, (Vec<f64>, Vec<f64>))> {
    let (values, kept) =
        evaluate_sample_state(calculator, sample, scf_options, options, shifts, true)?;
    let (state_options, state, captured) =
        kept.ok_or_else(|| GxtbError::InvalidInput("the SCF state was not kept".into()))?;
    let slopes = energy_slopes(
        calculator,
        &sample.molecule,
        &state_options,
        &state,
        captured.as_ref(),
        shifts,
        classes,
    )?;
    let populations = atomic_populations(&state)?;
    Ok((values, slopes, populations))
}

/// `∂E/∂(raw output)` of the analytic energy classes from a state converged
/// at `shifts`: the mechanism-A closed forms, with the density-Jet columns of
/// the basis-affecting / operator classes (design §11 (analytic NN parameter adjoints) mechanisms B/C)
/// written over the zero `analytic_energy_gradient` leaves for them — a
/// frozen-density adjoint on a basis-affecting class would be missing
/// `−Tr(W ∂S/∂Δp)`.
fn energy_slopes(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    state_options: &GeneratedScfOptions,
    state: &GeneratedScfState,
    captured: Option<&crate::calculator::CapturedAdjoints>,
    shifts: &NnParameterShifts,
    analytic_classes: &[&'static str],
) -> Result<NnParameterShifts> {
    let mut slopes = super::adjoint_analytic::analytic_energy_gradient_from_state_traced(
        calculator, molecule, state, shifts, captured,
    )?;
    let jet_classes: Vec<&'static str> = analytic_classes
        .iter()
        .copied()
        .filter(|id| super::adjoint_jet::JET_ADJOINT_CLASSES.contains(id))
        .collect();
    if !jet_classes.is_empty() {
        // A streamed state carries its traced adjoints: the same four columns
        // by contraction (design §12 (NN-xTB performance), gated against the Jet route).
        let jet = match captured {
            Some(captured) => super::adjoint_contracted::contracted_energy_gradient_from_state(
                calculator, molecule, state, captured, shifts,
            )?,
            None => super::adjoint_jet::jet_energy_gradient_from_state(
                calculator,
                molecule,
                state_options,
                state,
                shifts,
            )?,
        };
        for id in &jet_classes {
            if let Some(values) = jet.raw(id) {
                slopes.set(id, values.to_vec())?;
            }
        }
    }
    Ok(slopes)
}

/// The weighted scalar loss for ONE sample at a given shift table.
///
/// This is THE per-frame loss definition: the training adjoint
/// finite-differences exactly this scalar (plus the sample's share of the
/// reaction term), so a term added here is automatically trained on — and a
/// term computed anywhere else would be silently untrained. The validation
/// report calls it too, for the same reason.
pub fn sample_loss(
    calculator: &GxtbCalculator,
    sample: &Sample,
    scf_options: &GeneratedScfOptions,
    options: &TrainOptions,
    shifts: &NnParameterShifts,
) -> Result<f64> {
    let values = evaluate_sample(calculator, sample, scf_options, options, shifts)?;
    Ok(frame_terms(sample, &values, options)?.value)
}

/// The loss, plus the two cotangents the ANALYTIC adjoint routes need.
///
/// `dl_de` is `∂L/∂E` (design §11 (analytic NN parameter adjoints)'s chain) and `dl_dgradient` is
/// `∂L/∂g_c` for every Cartesian coordinate (the analytic force-loss adjoint's). Both are properties of
/// the LOSS, not of the physics, so they are produced here — where the loss is
/// defined — rather than reconstructed at the call site from the residuals,
/// which is how a factor of two survives a refactor.
#[derive(Clone, Debug, Default)]
pub(crate) struct LossParts {
    pub(crate) value: f64,
    pub(crate) dl_de: f64,
    /// `∂L/∂g_c`, empty when the force term is off.
    pub(crate) dl_dgradient: Vec<f64>,
    /// Per-term absolute residuals, for the per-term MAD report. Terms that
    /// are off contribute nothing.
    pub(crate) residuals: TermResiduals,
}

impl LossParts {
    /// Scale the scalar and cotangents together, retaining physical MADs.
    fn scale(&mut self, factor: f64) {
        self.value *= factor;
        self.dl_de *= factor;
        for value in &mut self.dl_dgradient {
            *value *= factor;
        }
        for (_, contribution) in [
            &mut self.residuals.energy,
            &mut self.residuals.force,
            &mut self.residuals.dipole,
            &mut self.residuals.polarizability,
            &mut self.residuals.magnetizability,
        ]
        .into_iter()
        .flatten()
        {
            *contribution *= factor;
        }
    }
}

/// Per objective term: `(absolute residual in the term's own unit, the term's
/// own contribution to the loss)`.
///
/// Both, because they are not the same number and neither can be recovered
/// from the other: the force term's residual is a MEAN absolute deviation
/// while its contribution is a SUM of squares, so `w·residual²` is not its
/// share of the loss. Deriving one from the other is how a report ends up
/// claiming a term is 172% of the loss.
type Term = Option<(f64, f64)>;

/// What each objective term was worth on one sample.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TermResiduals {
    /// `|E − E_ref| / atoms` (Eh/atom).
    pub(crate) energy: Term,
    /// Mean `|−g − f|` over the `3N` components (Eh/bohr).
    pub(crate) force: Term,
    /// `‖μ − μ_ref‖` (a.u.).
    pub(crate) dipole: Term,
    /// `‖α − α_ref‖_F` (a.u.).
    pub(crate) polarizability: Term,
    /// `‖χ − χ_ref‖_F` (a.u.).
    pub(crate) magnetizability: Term,
}

/// The FRAME half of the objective: every term whose reference belongs to one
/// structure.
///
/// The reaction term is not here — it belongs to a set of structures, so it is
/// assembled by the caller and folded into `dl_de` (see [`train`]).
pub(crate) fn frame_terms(
    sample: &Sample,
    values: &SampleValues,
    options: &TrainOptions,
) -> Result<LossParts> {
    let atoms = sample.molecule.len() as f64;
    let mut loss = 0.0;
    let mut dl_de = 0.0;
    let mut dl_dgradient = Vec::new();
    let mut residuals = TermResiduals::default();
    // A reaction structure (no reference of its own) has no frame terms; the
    // caller refuses a weighted term that no structure carries.
    if !sample.is_labeled() {
        return Ok(LossParts {
            value: 0.0,
            dl_de: 0.0,
            dl_dgradient,
            residuals,
        });
    }

    if options.energy_weight > 0.0 {
        let reference = sample.require_energy()?;
        let residual = (values.energy - reference) / atoms;
        loss += options.energy_weight * residual * residual;
        // The per-atom normalization appears twice — once in the residual,
        // once from d(residual)/dE.
        dl_de = 2.0 * options.energy_weight * residual / atoms;
        residuals.energy = Some((residual.abs(), options.energy_weight * residual * residual));
    }
    if options.force_weight > 0.0 {
        let reference = sample.forces.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "{}: force_weight > 0 but the frame carries no forces",
                sample.label
            ))
        })?;
        if reference.len() != sample.molecule.len() {
            return Err(GxtbError::DimensionMismatch {
                context: format!("{}: reference forces", sample.label),
                expected: format!("{} atoms", sample.molecule.len()),
                actual: format!("{} force rows", reference.len()),
            });
        }
        let mut sum = 0.0;
        let mut absolute = 0.0;
        dl_dgradient = vec![0.0; 3 * sample.molecule.len()];
        for (atom, wanted) in reference.iter().enumerate() {
            for axis in 0..3 {
                // The reference is a FORCE; `gradient` is +dE/dR.
                let difference = -values.gradient[3 * atom + axis] - wanted[axis];
                sum += difference * difference;
                absolute += difference.abs();
                // `L ⊃ w_f/(3N) Σ (−g − f)²`, so `∂L/∂g = −2 w_f (−g − f)/(3N)`
                // — the minus from `∂(−g)/∂g`, kept here rather than folded
                // into the caller's sign.
                dl_dgradient[3 * atom + axis] =
                    -2.0 * options.force_weight * difference / (3.0 * atoms);
            }
        }
        let contribution = options.force_weight * sum / (3.0 * atoms);
        loss += contribution;
        residuals.force = Some((absolute / (3.0 * atoms), contribution));
    }
    if options.dipole_weight > 0.0 {
        let reference = sample.dipole.ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "{}: dipole_weight > 0 but the frame carries no dipole= tag",
                sample.label
            ))
        })?;
        let computed = values.dipole.ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "{}: dipole_weight > 0 on a PERIODIC frame. Sum q_A r_A is the position \
                 operator, which under PBC is i d/dk, so the computed side of this loss \
                 would be a lattice-gauge artefact — it changes when a basis atom is \
                 written one lattice vector away. Drop dipole_weight for cells",
                sample.label
            ))
        })?;
        let mut sum = 0.0;
        for axis in 0..3 {
            let difference = computed[axis] - reference[axis];
            sum += difference * difference;
        }
        loss += options.dipole_weight * sum;
        residuals.dipole = Some((sum.sqrt(), options.dipole_weight * sum));
    }
    if options.polarizability_weight > 0.0 {
        let reference = sample.polarizability.ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "{}: polarizability_weight > 0 but the frame carries no polarizability= tag",
                sample.label
            ))
        })?;
        let computed = values.polarizability.ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "{}: the polarizability term is on but no tensor was computed",
                sample.label
            ))
        })?;
        let sum = frobenius_square(&computed, &reference);
        loss += options.polarizability_weight * sum;
        residuals.polarizability = Some((sum.sqrt(), options.polarizability_weight * sum));
    }
    if options.magnetizability_weight > 0.0 {
        let reference = sample.magnetizability.ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "{}: magnetizability_weight > 0 but the frame carries no magnetizability= tag",
                sample.label
            ))
        })?;
        let computed = values.magnetizability.ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "{}: the magnetizability term is on but no tensor was computed",
                sample.label
            ))
        })?;
        let sum = frobenius_square(&computed, &reference);
        loss += options.magnetizability_weight * sum;
        residuals.magnetizability = Some((sum.sqrt(), options.magnetizability_weight * sum));
    }
    Ok(LossParts {
        value: loss,
        dl_de,
        dl_dgradient,
        residuals,
    })
}

/// `‖A − B‖_F²` for two 3×3 tensors.
fn frobenius_square(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
    let mut sum = 0.0;
    for row in 0..3 {
        for column in 0..3 {
            let difference = a[row][column] - b[row][column];
            sum += difference * difference;
        }
    }
    sum
}

// ---------------------------------------------------------------------------
// Saturation of the bounded shift
// ---------------------------------------------------------------------------

/// How far one class has pushed into the `tanh` plateau.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassSaturation {
    /// Class id.
    pub class: &'static str,
    /// Slots inspected.
    pub slots: usize,
    /// Slots with `|u| > warn`, `u = c·x/s`.
    pub saturated: usize,
    /// `saturated / slots`.
    pub fraction: f64,
    /// Largest `|u|` seen.
    pub worst: f64,
    /// The bound `s` the class was measured against.
    pub bound: f64,
}

/// The saturation of a whole shift table.
///
/// # Why this is reported rather than clamped
///
/// `B(x) = s·tanh(c·x/s)` is `C^∞` on purpose: the potential energy surface
/// stays twice differentiable, so the learned FORCES are consistent with the
/// learned energies. A `clamp` would put a kink exactly where a saturated head
/// sits, and the force at that geometry would be wrong on one side of it —
/// silently, because the energy would still look fine. So nothing here caps
/// anything. What it does is MEASURE, because a head out on the plateau has
/// `sech²(u) → 0` and has stopped learning while the loss curve still moves.
#[derive(Clone, Debug, PartialEq)]
pub struct SaturationReport {
    /// Per class, in shift-table order.
    pub classes: Vec<ClassSaturation>,
    /// Largest `|u|` over every class.
    pub worst: f64,
    /// Which class carried it.
    pub worst_class: String,
    /// Fraction of ALL slots past the threshold.
    pub fraction: f64,
    /// The threshold used.
    pub warn: f64,
}

impl SaturationReport {
    /// A one-line summary for a step report.
    pub fn summary(&self) -> String {
        format!(
            "saturation {:.1}% of slots past |u| > {:.2}, worst |u| = {:.3} ({}) -> |B|/s = \
             {:.3}",
            100.0 * self.fraction,
            self.warn,
            self.worst,
            self.worst_class,
            self.worst.tanh()
        )
    }

    /// Whether anything is past the threshold.
    pub fn is_saturated(&self) -> bool {
        self.worst > self.warn
    }

    /// The per-class block, for the end-of-run report.
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str("  class                          slots   past |u|>warn   fraction   worst |u|   |B|/s\n");
        for class in &self.classes {
            out.push_str(&format!(
                "  {:<28} {:>6}   {:>13}   {:>8.1}%   {:>9.4}   {:>5.3}\n",
                class.class,
                class.slots,
                class.saturated,
                100.0 * class.fraction,
                class.worst,
                class.worst.tanh()
            ));
        }
        out
    }
}

/// Measure the saturation of `shifts` against `warn`.
///
/// `u = c·x/s` is the `tanh` argument, so `|B|/s = tanh(|u|)` is the fraction
/// of the bound the slot has spent and `sech²(u)` is what is left of its
/// gradient.
pub fn saturation_of(shifts: &NnParameterShifts, warn: f64) -> SaturationReport {
    let mut classes = Vec::new();
    let mut worst = 0.0f64;
    let mut worst_class = String::from("(none)");
    let mut total = 0usize;
    let mut total_saturated = 0usize;
    for entry in implemented_classes() {
        let Some(values) = shifts.raw(entry.id) else {
            continue;
        };
        if values.is_empty() || entry.bound <= 0.0 {
            continue;
        }
        let mut class_worst = 0.0f64;
        let mut saturated = 0usize;
        for &x in values {
            // Through `nn::bound`, so the predicate the report counts and the
            // predicate the barrier acts on are the same expression.
            if super::bound::is_saturated(x, entry.bound, warn) {
                saturated += 1;
            }
            class_worst = class_worst.max(super::bound::saturation_argument(x, entry.bound).abs());
        }
        if class_worst > worst {
            worst = class_worst;
            worst_class = entry.id.to_string();
        }
        total += values.len();
        total_saturated += saturated;
        classes.push(ClassSaturation {
            class: entry.id,
            slots: values.len(),
            saturated,
            fraction: saturated as f64 / values.len() as f64,
            worst: class_worst,
            bound: entry.bound,
        });
    }
    SaturationReport {
        classes,
        worst,
        worst_class,
        fraction: if total == 0 {
            0.0
        } else {
            total_saturated as f64 / total as f64
        },
        warn,
    }
}

/// How sharply the saturation barrier turns on.
///
/// The barrier's arm is `softplus(k·z)/k`, which tends to `max(z, 0)` as
/// `k → ∞` and is `C^∞` for every finite `k`. `k` matters: at `k = 1` the arm
/// is still `0.34` at `z = −0.9`, so a barrier meant to be OFF inside the
/// threshold would in fact contribute `2·0.34² = 0.23` there — a broad pull on
/// every slot rather than a barrier on the saturated ones. At `k = 10` the same
/// point is `1.2e-5` and the contribution is `3e-10`, while a slot at
/// `u = 1.2·w` gets `0.038`: eight orders of separation, with the smoothness
/// intact.
const SATURATION_SHARPNESS: f64 = 10.0;

/// `softplus(k·z)/k` — a smooth hinge, overflow-safe.
fn softplus(z: f64) -> f64 {
    let scaled = SATURATION_SHARPNESS * z;
    let value = if scaled > 30.0 {
        scaled
    } else {
        scaled.exp().ln_1p()
    };
    value / SATURATION_SHARPNESS
}

/// `d/dz [softplus(k·z)/k] = logistic(k·z)`.
fn softplus_derivative(z: f64) -> f64 {
    1.0 / (1.0 + (-SATURATION_SHARPNESS * z).exp())
}

/// The smooth saturation barrier and its gradient with respect to the RAW
/// network output `x`.
///
/// ```text
/// u    = c·x/s
/// P(u) = softplus(u − w)² + softplus(−u − w)²
/// ```
///
/// Two one-sided softplus arms rather than one `softplus(|u| − w)`: `|u|` has
/// a kink at the origin, and `d/du softplus(|u|−w)²` jumps by
/// `4·softplus(−w)·logistic(−w)` there — about `0.33` at `w = 0.9`, which is
/// not small and would put a discontinuous force right where most of the slots
/// sit early in training. The two-arm form is `C^∞` everywhere and has
/// derivative EXACTLY zero at `u = 0` by symmetry.
///
/// Returns `(penalty, dP/dx)`; `dP/dx = (dP/du)·(c/s)`.
pub fn saturation_penalty_and_gradient(x: f64, bound: f64, warn: f64) -> (f64, f64) {
    if bound <= 0.0 {
        return (0.0, 0.0);
    }
    let scale = super::bound::INNER_SCALE / bound;
    let u = scale * x;
    let plus = softplus(u - warn);
    let minus = softplus(-u - warn);
    let penalty = plus * plus + minus * minus;
    let dp_du =
        2.0 * plus * softplus_derivative(u - warn) - 2.0 * minus * softplus_derivative(-u - warn);
    (penalty, dp_du * scale)
}

/// Train `model` on a frame dataset. See [`train_on`] for the general form.
pub fn train(
    calculator: &GxtbCalculator,
    samples: &[Sample],
    model: &mut NnModel,
    scf_options: &GeneratedScfOptions,
    options: &TrainOptions,
) -> Result<Vec<StepReport>> {
    let set = TrainingSet::from_samples("(frames)", samples.to_vec());
    train_on(calculator, &set, None, model, scf_options, options)
}

/// Train `model` on `set` by the weighted objective of [`TrainOptions`].
///
/// # The objective
///
/// ```text
/// L = Σ_frames [ w_E (ΔE/N)² + w_F Σ|−g−f|²/3N + w_μ |Δμ|² + w_α ‖Δα‖_F² + w_χ ‖Δχ‖_F² ]
///   + Σ_reactions w_r (Σ_k c_k E_k − ΔE_ref)²
///   + λ_sat Σ_slots [ softplus(u−w)² + softplus(−u−w)² ]
/// ```
///
/// Each term is off unless its weight is positive AND its reference is present;
/// a weight without a reference is an error naming the frame.
///
/// # The two loss formulas, and why they differ
///
/// The REPORTED loss adds every reaction once. The scalar each structure's
/// adjoint differentiates adds that structure's own frame terms plus the WHOLE
/// of every reaction it takes part in — because `∂/∂Δp_k` of a reaction only
/// sees structure `k`, and splitting the residual between participants would
/// give each of them a fraction of its own gradient. Two formulas, two
/// purposes; conflating them is a factor that no loss curve shows.
///
/// # Routes (design §11)
///
/// The energy and reaction terms reach the network through analytic NN parameter adjoints's analytic
/// `∂E/∂Δp`; the force term additionally through the analytic force-loss adjoint's `∂²E/∂Δp∂R`. The
/// dipole, polarizability and magnetizability terms have NO analytic factor in
/// this crate, so any of them puts the whole column on the exact central
/// difference over `Δp` of the scalar above. [`TrainOptions::gradient_routes`]
/// is the one place that decides, and the binary prints its verdict.
///
/// # Minibatches
///
/// With `batch_frames` / `batch_reactions` at `0` the set is walked in full
/// every step. Otherwise each step draws that many frames (labeled
/// structures) and reactions (with their structures) from per-epoch seeded
/// permutations of the optimizer step (`epoch_batch`); the frame terms are
/// scaled by `N_frames / B_frames`, the reaction terms by
/// `N_reactions / B_reactions`, the saturation barrier by
/// `N_structures / n_batch`, and the sum is divided by the FULL set's
/// structure count — so a step's loss and gradient are unbiased estimates of
/// the full-batch objective whatever the batch sizes, and a resumed run
/// draws the same batches. A set may mix frames and reaction structures
/// ([`TrainingSet::merge`]).
pub fn train_on(
    calculator: &GxtbCalculator,
    set: &TrainingSet,
    validation: Option<&TrainingSet>,
    model: &mut NnModel,
    scf_options: &GeneratedScfOptions,
    options: &TrainOptions,
) -> Result<Vec<StepReport>> {
    let mut optimizer = AdamW::with_denominator(
        model.parameter_count(),
        options.learning_rate,
        options.weight_decay,
        options.adam_denominator,
    );
    train_on_with_optimizer(
        calculator,
        set,
        validation,
        model,
        scf_options,
        options,
        &mut optimizer,
        &mut |_, _, _| Ok(()),
    )
}

/// Resumable training with a checkpoint hook after each completed step.
/// The dataset is traversed deterministically without shuffling: optimizer
/// step and model weights are the complete evolving numerical state.
pub fn train_on_with_optimizer(
    calculator: &GxtbCalculator,
    set: &TrainingSet,
    validation: Option<&TrainingSet>,
    model: &mut NnModel,
    scf_options: &GeneratedScfOptions,
    options: &TrainOptions,
    optimizer: &mut AdamW,
    checkpoint: &mut dyn FnMut(&NnModel, &AdamW, &StepReport) -> Result<()>,
) -> Result<Vec<StepReport>> {
    let samples = &set.samples;
    // An EMPTY holdout is not a holdout. Treating it as one would put a
    // validation loss of 0 in every report, which reads as a perfect model.
    // What "empty" means differs by shape: a frame holdout holds STRUCTURES, a
    // reaction holdout holds REACTIONS over structures it shares with the
    // training half.
    let validation = validation.filter(|held| {
        if set.has_reactions() {
            !held.reactions.is_empty()
        } else {
            !held.samples.is_empty()
        }
    });
    if samples.is_empty() {
        return Err(GxtbError::InvalidInput("empty training set".to_string()));
    }
    let original_options = options;
    let resolved_options = options.objective_options(set)?;
    let options = &resolved_options;
    let trained = options.trained_classes_for(model)?;
    for (name, value) in [
        ("energy_weight", options.energy_weight),
        ("force_weight", options.force_weight),
        ("dipole_weight", options.dipole_weight),
        ("polarizability_weight", options.polarizability_weight),
        ("magnetizability_weight", options.magnetizability_weight),
        ("reaction_weight", options.reaction_weight),
        ("saturation_penalty", options.saturation_penalty),
    ] {
        if !(value >= 0.0) || !value.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "{name} must be a finite non-negative number, got {value}"
            )));
        }
    }
    if !(options.saturation_warn > 0.0) || !options.saturation_warn.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "saturation_warn must be a finite positive number, got {}",
            options.saturation_warn
        )));
    }
    let objective_weight = options.energy_weight
        + options.force_weight
        + options.dipole_weight
        + options.polarizability_weight
        + options.magnetizability_weight
        + options.reaction_weight;
    if objective_weight == 0.0 {
        return Err(GxtbError::InvalidInput(
            "every loss weight is zero; there is nothing to train on".to_string(),
        ));
    }
    if options.reaction_weight > 0.0 && !set.has_reactions() {
        return Err(GxtbError::InvalidInput(format!(
            "reaction_weight = {} but the dataset '{}' carries no reactions; a reaction term \
             over an empty reaction list trains on nothing while the loss curve still moves",
            options.reaction_weight, set.name
        )));
    }
    if set.has_reactions() && options.reaction_weight == 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "the dataset '{}' carries {} reactions but reaction_weight is zero, so none of them \
             is trained on. Set [train] reaction_weight, or point at a frame dataset",
            set.name,
            set.reactions.len()
        )));
    }
    // Missing labels fail HERE, before any SCF time is spent — not on frame
    // 947 of an overnight run. A set with reactions may also hold unlabeled
    // reaction structures; the frame terms apply to its labeled frames, and a
    // weighted term no structure carries at all is refused.
    let mixed = set.has_reactions();
    for (weight, carried, tag) in [
        (
            options.energy_weight,
            samples.iter().any(|s| s.energy.is_some()),
            "energy=",
        ),
        (
            options.force_weight,
            samples.iter().any(|s| s.forces.is_some()),
            "force columns",
        ),
        (
            options.dipole_weight,
            samples.iter().any(|s| s.dipole.is_some()),
            "dipole=",
        ),
    ] {
        if mixed && weight > 0.0 && !carried {
            return Err(GxtbError::InvalidInput(format!(
                "the objective weights the {tag} term but no structure of '{}' carries it",
                set.name
            )));
        }
    }
    for sample in samples
        .iter()
        .filter(|sample| !mixed || sample.is_labeled())
    {
        for (weight, present, tag) in [
            (options.energy_weight, sample.energy.is_some(), "energy="),
            (
                options.force_weight,
                sample.forces.is_some(),
                "force columns",
            ),
            (options.dipole_weight, sample.dipole.is_some(), "dipole="),
            (
                options.polarizability_weight,
                sample.polarizability.is_some(),
                "polarizability=",
            ),
            (
                options.magnetizability_weight,
                sample.magnetizability.is_some(),
                "magnetizability=",
            ),
        ] {
            if weight > 0.0 && !present {
                return Err(GxtbError::InvalidInput(format!(
                    "{}: the objective weights this term but the frame carries no {tag} \
                     reference — label every frame or drop the term",
                    sample.label
                )));
            }
        }
    }
    let reaction_weights = subset_weights(set, options)?;

    // WHICH classes take an analytic column, and under which loss, is
    // [`TrainOptions::gradient_routes`] — written there once because the
    // `gxtb-rs-train` binary reports the same decision and two copies of the
    // rule would drift. It is applied per SAMPLE below, because it depends on
    // the parameter point the model predicts for that sample and not only on
    // the configuration.
    let force_loss = options.force_weight > 0.0;
    let deployed_force = force_loss && options.force_target == ForceTarget::Deployed;
    if deployed_force
        && (options.dipole_weight > 0.0
            || options.polarizability_weight > 0.0
            || options.magnetizability_weight > 0.0)
    {
        return Err(GxtbError::InvalidInput(
            "the deployed-force loss cannot share a step with a dipole, polarizability or \
             magnetizability term: their columns are finite differences over the outputs, which \
             do not move the deployed force's own output tangent. Drop those terms or set \
             force_target = \"fixed_shift\""
                .to_string(),
        ));
    }
    if optimizer.first_moment.len() != model.parameter_count() {
        return Err(GxtbError::InvalidInput(
            "optimizer/model dimension mismatch".into(),
        ));
    }
    if optimizer.denominator != options.adam_denominator {
        return Err(GxtbError::InvalidInput(
            "optimizer denominator differs from training options".into(),
        ));
    }
    if let Some(schedule) = &options.lr_schedule {
        schedule.validate()?;
    }
    if let PlateauMonitor::TrainEma(settings) = &options.lr_monitor {
        settings.validate()?;
        if options.lr_schedule.is_none() {
            return Err(GxtbError::InvalidInput(
                "training EMA monitoring requires a plateau schedule".into(),
            ));
        }
    }
    let mut reports = Vec::with_capacity(options.steps);
    let start_step = optimizer.step;
    let (mut frame_position, mut reaction_position) = optimizer.sampler_positions.unwrap_or((
        start_step * options.batch_frames,
        start_step * options.batch_reactions,
    ));
    // The full-batch objective's normalization; a minibatch estimates it.
    let full_samples = samples.len() as f64;
    let batched = options.batch_frames > 0 || options.batch_reactions > 0;
    let whole = set;
    // An unlabeled reaction structure of a mixed set needs its energy (and
    // slopes) only: no gradient SCF, no force route, no force tables.
    let energy_only = TrainOptions {
        force_weight: 0.0,
        ..options.clone()
    };
    let options_for = |sample: &Sample| -> &TrainOptions {
        if mixed && !sample.is_labeled() {
            &energy_only
        } else {
            options
        }
    };
    for local_step in 0..options.steps {
        let step = start_step + local_step;
        let step_started = std::time::Instant::now();
        let show_progress = options.report_every > 0
            && (step.is_multiple_of(options.report_every) || local_step + 1 == options.steps);
        let mut gradient = vec![0.0f64; model.parameter_count()];
        // This step's structures: the whole set, or the minibatch with its
        // scale factors (`TrainingSet::batch`).
        let (batch_set, frame_scale, reaction_scale) = if batched {
            let (batch, frames, reactions) = whole.batch(
                options.batch_frames,
                options.batch_reactions,
                frame_position,
                reaction_position,
                options.seed,
            )?;
            (Some(batch), frames, reactions)
        } else {
            (None, 1.0, 1.0)
        };
        let set: &TrainingSet = batch_set.as_ref().unwrap_or(whole);
        let samples = &set.samples;
        let sample_scale = full_samples / samples.len() as f64;
        if show_progress {
            eprintln!(
                "gxtb-rs-train progress step {step}: starting {} structures ({} force frames, {} energy references)",
                samples.len(),
                samples
                    .iter()
                    .filter(|sample| sample.forces.is_some())
                    .count(),
                set.reactions.len(),
            );
        }
        let forward_started = std::time::Instant::now();
        let forward_completed = std::sync::atomic::AtomicUsize::new(0);

        // --- phase 1: one forward pass and one SCF per structure ----------
        // The structures are independent, so they are converged
        // `parallel_structures` at a time and collected IN SAMPLE ORDER:
        // every value is the serial one and the first failing structure's
        // error is the one returned.
        let forward_model: &NnModel = model;
        // Where the analytic `∂E/∂x` columns will be needed, they are taken
        // from THIS SCF's state (it is converged at the same shifts with the
        // same options phase 3 would use) and the state is dropped at once;
        // phase 3 then needs no SCF of its own for them.
        let evaluate_one = |sample: &Sample| -> Result<PhaseOne> {
            if deployed_force && sample.forces.is_some() {
                let force_started = std::time::Instant::now();
                if show_progress {
                    eprintln!(
                        "gxtb-rs-train progress step {step}: force start {} ({} atoms, multiplicity {})",
                        sample.label,
                        sample.molecule.len(),
                        sample.molecule.spin_multiplicity(),
                    );
                }
                // The deployed force and, since `r = ∂L/∂g` is this frame's
                // own, its slope derivative `μ` at once — the state is dropped
                // here. The network's `∇_θ[E_x·(x_R r)]` joins in phase 3's
                // serial sweep.
                let mut point = deployed_sample(calculator, sample, forward_model, scf_options)?;
                let parts = frame_terms(sample, &point.values, options)?;
                // `r = ∂L/∂g` of the SCALED frame term (the batch estimate).
                let force_cotangent: Vec<[f64; 3]> = parts
                    .dl_dgradient
                    .chunks_exact(3)
                    .map(|c| [frame_scale * c[0], frame_scale * c[1], frame_scale * c[2]])
                    .collect();
                let force = super::force_training::deployed_force_slope_derivative(
                    super::force_training::DeployedForceInputs {
                        calculator,
                        model: forward_model,
                        molecule: &sample.molecule,
                        options: &point.state_options,
                        values: &point.shifts,
                        slopes: &point.slopes,
                        force_cotangent: &force_cotangent,
                    },
                    &mut point.state,
                )?;
                if show_progress {
                    eprintln!(
                        "gxtb-rs-train progress step {step}: force complete {} in {:.2}s",
                        sample.label,
                        force_started.elapsed().as_secs_f64(),
                    );
                }
                return Ok((
                    point.shifts,
                    point.cache,
                    point.values,
                    Some(point.slopes),
                    Some(force),
                ));
            }
            let (shifts, cache) = forward_model.forward(&sample.molecule, true)?;
            let sample_options = options_for(sample);
            let (analytic_classes, _) = sample_options.gradient_routes(&trained, Some(&shifts));
            let wants_slopes = analytic_classes.iter().any(|id| *id != "increment");
            let (values, kept) = evaluate_sample_state(
                calculator,
                sample,
                scf_options,
                sample_options,
                &shifts,
                wants_slopes,
            )?;
            let slopes = match kept {
                Some((state_options, state, captured)) => Some(energy_slopes(
                    calculator,
                    &sample.molecule,
                    &state_options,
                    &state,
                    captured.as_ref(),
                    &shifts,
                    &analytic_classes,
                )?),
                None => None,
            };
            Ok((shifts, cache, values, slopes, None))
        };
        let phase_one = map_structures(samples, options.parallel_structures, |sample| {
            let result = match evaluate_one(sample) {
                Ok(result) => Ok(Ok(result)),
                Err(error) if is_convergence_failure(&error) => Ok(Err(error.to_string())),
                Err(error) => Err(error),
            };
            if show_progress {
                let count =
                    forward_completed.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if count == 1 || count.is_multiple_of(16) || count == samples.len() {
                    eprintln!(
                        "gxtb-rs-train progress step {step}: forward/SCF processed {count}/{} structures",
                        samples.len()
                    );
                }
            }
            result
        })?;
        if show_progress {
            eprintln!(
                "gxtb-rs-train progress step {step}: forward/SCF/force columns complete in {:.2}s; assembling the weight gradient",
                forward_started.elapsed().as_secs_f64(),
            );
        }
        // Structures whose SCF did not converge are DROPPED from this step,
        // with every reaction that uses them (`is_convergence_failure`).
        let dropped: Vec<usize> = phase_one
            .iter()
            .enumerate()
            .filter_map(|(i, r)| r.is_err().then_some(i))
            .collect();
        let reduced = if dropped.is_empty() {
            None
        } else {
            let without = set.without(&dropped);
            eprintln!(
                "gxtb-rs-train step {step}: dropped {} structure(s) whose SCF did not converge, \
                 and the {} reaction(s) that use them:",
                dropped.len(),
                set.reactions.len() - without.reactions.len()
            );
            for (&index, outcome) in dropped.iter().zip(phase_one.iter().filter(|r| r.is_err())) {
                if let Err(reason) = outcome {
                    eprintln!(
                        "  {}: {}",
                        samples[index].label,
                        reason.lines().next().unwrap_or("")
                    );
                }
            }
            Some(without)
        };
        let set: &TrainingSet = reduced.as_ref().unwrap_or(set);
        let samples = &set.samples;
        if samples.is_empty() {
            eprintln!(
                "gxtb-rs-train step {step}: no structure of the batch converged; step skipped"
            );
            continue;
        }
        let phase_one: Vec<PhaseOne> = phase_one.into_iter().filter_map(|r| r.ok()).collect();
        let mut shifts_all = Vec::with_capacity(samples.len());
        let mut caches = Vec::with_capacity(samples.len());
        let mut values_all = Vec::with_capacity(samples.len());
        let mut slopes_all = Vec::with_capacity(samples.len());
        let mut deployed_all = Vec::with_capacity(samples.len());
        if crate::diagnostics::flag("DIAG_NN_SAMPLE_ENERGIES") {
            for (sample, (shifts, _, values, _, _)) in samples.iter().zip(&phase_one) {
                eprintln!(
                    "NN sample energy step {step} {}: E = {:.10} Eh, max |raw| = {:.4e}",
                    sample.label,
                    values.energy,
                    shifts.max_abs()
                );
            }
        }
        for (shifts, cache, values, slopes, deployed) in phase_one {
            shifts_all.push(shifts);
            caches.push(cache);
            values_all.push(values);
            slopes_all.push(slopes);
            deployed_all.push(deployed);
        }
        let energies_all: Vec<f64> = values_all.iter().map(|values| values.energy).collect();

        // --- phase 2: the loss, the per-structure cotangents, the MADs ----
        let mut loss = 0.0;
        let mut accumulator = TermAccumulator::default();
        let mut frame_parts = Vec::with_capacity(samples.len());
        for (sample, values) in samples.iter().zip(values_all.iter()) {
            let mut parts = frame_terms(sample, values, options)?;
            // The MADs are the frame's own; the loss and its cotangents carry
            // the batch scale (1 for the full batch).
            if frame_scale != 1.0 {
                parts.scale(frame_scale);
            }
            accumulator.absorb(&parts);
            loss += parts.value;
            frame_parts.push(parts);
        }
        // The reaction term: one residual per reaction, distributed onto the
        // participating structures as an additional `∂L/∂E_k`.
        let mut reaction_shares: Vec<Vec<ReactionShare>> = vec![Vec::new(); samples.len()];
        if options.reaction_weight > 0.0 {
            for reaction in &set.reactions {
                let weight = reaction_scale
                    * options.reaction_weight
                    * reaction_weights
                        .get(reaction.subset)
                        .copied()
                        .unwrap_or(1.0);
                // Through the shared helper, so the loop, the holdout and
                // `--verify-gradient` cannot compute three different reaction
                // energies.
                let (residual, contribution) = reaction_terms(
                    reaction,
                    &energies_all,
                    options.reaction_weight,
                    &reaction_weights,
                );
                let contribution = reaction_scale * contribution;
                loss += contribution;
                accumulator.reaction(residual.abs(), contribution);
                // `∂L/∂E_k = 2 w (ΔE − ΔE_ref) c_k`. A structure appearing
                // twice in one reaction contributes the SUM of its
                // coefficients, which is why this collapses them first.
                let mut per_structure: BTreeMap<usize, i32> = BTreeMap::new();
                for &(index, coefficient) in &reaction.terms {
                    *per_structure.entry(index).or_insert(0) += coefficient;
                }
                for (index, coefficient) in per_structure {
                    frame_parts[index].dl_de += 2.0 * weight * residual * coefficient as f64;
                    reaction_shares[index].push(ReactionShare {
                        weight,
                        coefficient: coefficient as f64,
                        // The residual with THIS structure's energy removed,
                        // so the probe below only has to add `c_k · E_probe`.
                        rest: residual - coefficient as f64 * energies_all[index],
                    });
                }
            }
        }
        // The saturation barrier: an explicit, analytic function of the raw
        // outputs, so it never touches an SCF.
        let mut penalty_total = 0.0;

        // --- phase 3: the adjoint, per structure --------------------------
        // The expensive half — the SCF-bearing columns `dL/dΔp` — runs
        // `parallel_structures` at a time; the cheap half (the saturation
        // barrier and the backward pass into the ONE shared gradient) stays
        // serial and in sample order below, so the accumulation order, and
        // with it every bit of the gradient, is the serial loop's. Warnings
        // are carried back and printed in that order too.
        let adjoint_columns = |index: usize,
                               warnings: &mut Vec<String>|
         -> Result<NnParameterShifts> {
            let sample = &samples[index];
            let shifts = &shifts_all[index];
            let parts = &frame_parts[index];
            let shares = &reaction_shares[index];
            let dl_de = parts.dl_de;
            // The routing is decided AT THE PARAMETER POINT, per sample: a
            // point the geometry CPHF cannot see takes the whole force-loss
            // column back to the exact difference (see `gradient_routes`).
            let sample_options = options_for(sample);
            let (analytic_classes, fd_classes) =
                sample_options.gradient_routes(&trained, Some(shifts));
            if let Some(force) = deployed_all[index].as_ref() {
                // The deployed force: `dL/dx = (∂L/∂E) E_x + μ` for every
                // trained class (no difference column: see `gradient_routes`).
                warnings.extend(force.warnings.iter().cloned());
                let slopes = slopes_all[index]
                    .as_ref()
                    .expect("deployed samples keep slopes");
                let mut full =
                    NnParameterShifts::zeros(sample.molecule.len(), super::model::SHELLS_PER_ATOM);
                for id in &trained {
                    let (Some(slope), Some(mu)) = (slopes.raw(id), force.cotangent.raw(id)) else {
                        continue;
                    };
                    full.set(
                        id,
                        slope.iter().zip(mu).map(|(e, m)| dl_de * e + m).collect(),
                    )?;
                }
                return Ok(full);
            }
            // The classes whose analytic column needs the analytic force-loss adjoint force term as
            // well as the analytic NN parameter adjoints energy term. `increment` is NOT one of them: its
            // ∂²E/∂Δp∂R is a structural zero, so its column is complete without
            // the table and asking for it would buy a `3N` CPHF solve to
            // confirm a zero.
            let force_adjoint_classes: Vec<&'static str> = if force_loss && sample.forces.is_some()
            {
                analytic_classes
                    .iter()
                    .copied()
                    .filter(|id| {
                        *id != "increment"
                            && super::force_adjoint::FORCE_ADJOINT_CLASSES.contains(id)
                    })
                    .collect()
            } else {
                Vec::new()
            };
            // dL/dΔp, restricted to the trained classes — exact, not an
            // approximation: an untrained class would receive a zero cotangent
            // anyway (its head stays at the zero initialization), so probing
            // it would spend SCF solves on derivatives that are then
            // discarded. Each probe evaluates this structure's WHOLE share of
            // the scalar loss, so the dipole, polarizability and reaction
            // terms ride the same difference as the energy term.
            let mut full = adjoint::loss_gradient_with(
                shifts,
                options.adjoint_fraction,
                &fd_classes,
                |probe| {
                    let values =
                        evaluate_sample(calculator, sample, scf_options, sample_options, probe)?;
                    let mut total = frame_scale * frame_terms(sample, &values, options)?.value;
                    for share in shares {
                        let residual = share.rest + share.coefficient * values.energy;
                        total += share.weight * residual * residual;
                    }
                    Ok(total)
                },
            )?;
            // The ANALYTIC columns, chained through dL/dE. `increment`'s own
            // closed form is used whenever it is trained (it is valid under any
            // loss weights); the design §11 (analytic NN parameter adjoints) classes join it only for an
            // energy-only loss, which is what `analytic_classes` already
            // decided. Exact where the FD is approximate, and free where the FD
            // would cost 2·slots SCF solves per sample per step.
            if trained.contains(&"increment") && shifts.raw("increment").is_some() {
                let analytic: Vec<f64> = adjoint::increment_energy_gradient(shifts)?
                    .iter()
                    .map(|v| dl_de * v)
                    .collect();
                full.set("increment", analytic)?;
            }
            if analytic_classes.iter().any(|id| *id != "increment") {
                // The mechanism-A and density-Jet columns of phase 1's state.
                let slopes = slopes_all[index].as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "{}: phase 1 kept no analytic columns for a sample routed to them",
                        sample.label
                    ))
                })?;
                // design §11 (the analytic force-loss adjoint): `∂²E/∂Δp∂R` for the classes that have it, so
                // the FORCE term of the loss reaches the network analytically
                // instead of through `2·slots` gradient-bearing SCF solves.
                let force_tables = if force_adjoint_classes.is_empty() {
                    None
                } else {
                    let report = super::force_adjoint::force_adjoint(
                        calculator,
                        &sample.molecule,
                        scf_options,
                        shifts,
                        &force_adjoint_classes,
                    )?;
                    warnings.extend(report.warnings.iter().cloned());
                    // design §2.2: a 2n+1 assembly REFUSES on a non-converged
                    // response by default rather than returning a number that
                    // looks like a derivative. The warnings above are preserved
                    // whichever way this goes.
                    if !report.converged {
                        return Err(GxtbError::InvalidInput(format!(
                            "{}: the geometry CPHF behind the analytic ∂²E/∂Δp∂R did not \
                             converge (residual {:.3e}); design §2.2 refuses a 2n+1 assembly on an \
                             unconverged response. Drop the affected classes from `classes` to \
                             fall back to the exact finite difference",
                            sample.label, report.max_residual
                        )));
                    }
                    Some(report.tables)
                };
                for id in &analytic_classes {
                    if *id == "increment" {
                        continue;
                    }
                    let Some(values) = slopes.raw(id) else {
                        continue;
                    };
                    let force_table = force_tables.as_ref().and_then(|tables| tables.get(id));
                    let column: Vec<f64> = values
                        .iter()
                        .enumerate()
                        .map(|(slot, value)| {
                            let mut total = dl_de * value;
                            if let Some(rows) = force_table
                                && let Some(row) = rows.get(slot)
                            {
                                for (component, second) in row.iter().enumerate() {
                                    total += parts.dl_dgradient[component] * second;
                                }
                            }
                            total
                        })
                        .collect();
                    full.set(id, column)?;
                }
            }
            Ok(full)
        };
        let indices: Vec<usize> = (0..samples.len()).collect();
        let columns = map_structures(&indices, options.parallel_structures, |&index| {
            let mut warnings = Vec::new();
            let full = adjoint_columns(index, &mut warnings);
            Ok((warnings, full))
        })?;
        for (index, (warnings, full)) in columns.into_iter().enumerate() {
            for warning in &warnings {
                eprintln!("{warning}");
            }
            let full = full?;
            let sample = &samples[index];
            let shifts = &shifts_all[index];
            let mut cotangent =
                NnParameterShifts::zeros(sample.molecule.len(), super::model::SHELLS_PER_ATOM);
            for id in &trained {
                let Some(values) = full.raw(id) else { continue };
                let mut column = values.to_vec();
                // The saturation barrier's own gradient — analytic, and the
                // only term here that never touches an SCF.
                if options.saturation_penalty > 0.0 {
                    let entry = super::registry::class(id)?;
                    let raw = shifts.raw(id).unwrap_or(&[]);
                    for (slot, target) in column.iter_mut().enumerate() {
                        let Some(&x) = raw.get(slot) else { continue };
                        let (penalty, derivative) = saturation_penalty_and_gradient(
                            x,
                            entry.bound,
                            options.saturation_warn,
                        );
                        penalty_total += sample_scale * options.saturation_penalty * penalty;
                        *target += sample_scale * options.saturation_penalty * derivative;
                    }
                }
                cotangent.set(id, column)?;
            }
            model.backward(&sample.molecule, &caches[index], &cotangent, &mut gradient)?;
            if deployed_all[index].is_some() {
                // `∇_θ[E_x·(x_R r)]` over the TRAINED classes' slopes (an
                // untrained head stays at its zero initialization), in sample
                // order like every other share of the gradient.
                let slopes = slopes_all[index]
                    .as_ref()
                    .expect("deployed samples keep slopes");
                let mut seeds =
                    NnParameterShifts::zeros(sample.molecule.len(), super::model::SHELLS_PER_ATOM);
                for id in &trained {
                    if let Some(values) = slopes.raw(id) {
                        seeds.set(id, values.to_vec())?;
                    }
                }
                let force_cotangent: Vec<[f64; 3]> = frame_parts[index]
                    .dl_dgradient
                    .chunks_exact(3)
                    .map(|c| [c[0], c[1], c[2]])
                    .collect();
                model.tangent_weight_gradient(
                    &sample.molecule,
                    &seeds,
                    &force_cotangent,
                    &mut gradient,
                )?;
            }
        }
        loss += penalty_total;
        let saturation = saturation_of(
            shifts_all.last().expect("at least one sample"),
            options.saturation_warn,
        );
        let terms = accumulator.summaries(&loss);
        loss /= full_samples;

        // Differentiate the REPORTED mean loss before clipping. Previously
        // the sum gradient was paired with a mean scalar, changing clipping
        // and Adam's epsilon/decay balance when a dataset was duplicated.
        for value in &mut gradient {
            *value /= full_samples;
        }

        let norm = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
        if !norm.is_finite() {
            return Err(GxtbError::InvalidInput(
                "non-finite training gradient norm; optimizer update refused".into(),
            ));
        }
        let mut clip_scale = 1.0;
        if options.clip_norm > 0.0 && norm > options.clip_norm {
            let scale = options.clip_norm / norm;
            clip_scale = scale;
            for g in gradient.iter_mut() {
                *g *= scale;
            }
        }
        let learning_rate = optimizer.current_learning_rate();
        optimizer.update(&mut model.parameters, &gradient);
        if show_progress {
            eprintln!(
                "gxtb-rs-train progress step {step}: gradient norm {norm:.6e}; clip multiplier {clip_scale:.6e}; adaptive step norm {:.6e}",
                optimizer.last_adaptive_step_norm()
            );
            eprintln!(
                "gxtb-rs-train progress step {step}: Adam update complete; training loss {loss:.6e}; {:.2}s elapsed",
                step_started.elapsed().as_secs_f64(),
            );
        }
        frame_position += options.batch_frames;
        reaction_position += options.batch_reactions;
        optimizer.sampler_positions = Some((frame_position, reaction_position));

        // These work buffers no longer contribute to this update. Release
        // them before holdout evaluation and checkpoint serialization.
        drop(gradient);
        drop(caches);
        drop(values_all);
        drop(slopes_all);
        drop(deployed_all);
        drop(shifts_all);

        // --- phase 4: the HOLDOUT -----------------------------------------
        //
        // After the optimizer step, so the reported holdout belongs to the
        // weights the next step starts from and the checkpoint at the end of
        // the run is the one the last holdout scored.
        let due = options.eval_every > 0
            && (step.is_multiple_of(options.eval_every) || local_step + 1 == options.steps);
        let validation_report = match (validation, due) {
            (Some(held), true) => {
                if show_progress {
                    eprintln!(
                        "gxtb-rs-train progress step {step}: evaluating the full holdout ({} structures)",
                        held.samples.len()
                    );
                }
                Some(evaluate_set(
                    calculator,
                    held,
                    model,
                    scf_options,
                    original_options,
                )?)
            }
            _ => None,
        };

        // --- phase 5: the learning-rate schedule --------------------------
        //
        // The HOLDOUT loss when there is a holdout (only at the steps where
        // it was evaluated), the training loss otherwise.
        let schedule = match (&options.lr_schedule, &options.lr_monitor) {
            (Some(plan), PlateauMonitor::TrainEma(settings)) if dropped.is_empty() => {
                let event = optimizer.train_ema_step(plan, settings, loss)?;
                if show_progress {
                    let state = optimizer
                        .train_ema
                        .as_ref()
                        .expect("observed complete batch");
                    eprintln!(
                        "gxtb-rs-train progress step {step}: training EMA {:.6e}; observations {}; bad steps {}/{}; cooldown {}; effective next learning rate {:.3e}",
                        state.value,
                        state.observations,
                        state.bad,
                        plan.patience,
                        state.cooldown_left,
                        optimizer.current_learning_rate()
                    );
                }
                event
            }
            (Some(_), PlateauMonitor::TrainEma(_)) => {
                if show_progress {
                    eprintln!(
                        "gxtb-rs-train progress step {step}: training EMA skipped: incomplete SCF batch"
                    );
                }
                PlateauEvent::None
            }
            (Some(plan), PlateauMonitor::Auto) => {
                let monitored = match (validation, &validation_report) {
                    (Some(_), Some(held)) => Some(held.loss),
                    (Some(_), None) => None,
                    (None, _) => Some(loss),
                };
                match monitored {
                    Some(metric) if metric.is_finite() => optimizer.plateau_step(plan, metric),
                    _ => PlateauEvent::None,
                }
            }
            (None, _) => PlateauEvent::None,
        };
        let report = StepReport {
            step,
            loss,
            terms,
            saturation,
            penalty: penalty_total,
            validation: validation_report,
            learning_rate,
            schedule: schedule.clone(),
        };
        let stop = schedule == PlateauEvent::Stop;
        if options.report_every > 0
            && (step.is_multiple_of(options.report_every)
                || local_step + 1 == options.steps
                || stop)
        {
            eprintln!("gxtb-rs-train {}", report.line());
        }
        match &schedule {
            PlateauEvent::Reduced { from, to } => eprintln!(
                "gxtb-rs-train: step {step}: the monitored loss did not improve for more than {} \
                 evaluations; learning rate {from:.3e} -> {to:.3e}",
                options.lr_schedule.as_ref().map_or(0, |plan| plan.patience)
            ),
            PlateauEvent::Stop => eprintln!(
                "gxtb-rs-train: step {step}: the learning rate is at its minimum {:.3e} and the \
                 monitored loss did not improve for more than {} evaluations; training stops \
                 here (NN-xTB's stopping rule)",
                optimizer.current_learning_rate(),
                options.lr_schedule.as_ref().map_or(0, |plan| plan.patience)
            ),
            PlateauEvent::None => {}
        }
        checkpoint(model, optimizer, &report)?;
        reports.push(report);
        if stop {
            break;
        }
    }
    Ok(reports)
}

/// The objective evaluated over a whole dataset at a model's own predictions.
///
/// This is what a HOLDOUT report is: the same weighted scalar the optimizer
/// descends on, plus each term's own MAD in its own unit, plus WTMAD-2 when
/// there are reactions to compute it from.
#[derive(Clone, Debug)]
pub struct SetEvaluation {
    /// Structures scored.
    pub structures: usize,
    /// Reactions scored (0 for a frame dataset).
    pub reactions: usize,
    /// The weighted loss, MEAN over structures — the same normalization the
    /// training loop reports.
    pub loss: f64,
    /// Per enabled term, its own MAD and contribution.
    pub terms: Vec<TermSummary>,
    /// WTMAD-2 in Hartree, when the set carries reactions.
    pub wtmad2: Option<f64>,
}

impl SetEvaluation {
    /// A compact one-line rendering for the per-epoch report.
    pub fn summary(&self) -> String {
        let mut out = format!("loss {:.6e}", self.loss);
        for term in &self.terms {
            out.push_str(&format!(
                " | {} MAD {:.4e} {} (loss {:.1}%)",
                term.name,
                term.mad,
                term.unit,
                100.0 * term.share
            ));
        }
        if let Some(value) = self.wtmad2 {
            out.push_str(&format!(
                " | WTMAD-2 {:.4} kcal/mol",
                super::metrics::hartree_to_kcal(value)
            ));
        }
        out
    }
}

/// Evaluate `set` at `model`'s own predictions.
///
/// # Why this is the training scalar and not a second formula
///
/// The frame half goes through [`sample_loss`] — literally the function the
/// adjoint finite-differences — and the reaction half through
/// `reaction_terms`, the same helper the training loop assembles its
/// residuals with. A holdout number computed by a separately written formula
/// would drift from what is being trained, and the drift would look like a
/// generalization gap. `the_holdout_evaluation_is_the_training_scalar` asserts
/// the two agree on the SAME set.
pub fn evaluate_set(
    calculator: &GxtbCalculator,
    set: &TrainingSet,
    model: &NnModel,
    scf_options: &GeneratedScfOptions,
    options: &TrainOptions,
) -> Result<SetEvaluation> {
    if set.samples.is_empty() {
        return Err(GxtbError::InvalidInput(
            "cannot evaluate an empty set".to_string(),
        ));
    }
    options.objective_options(set)?;
    let mut accumulator = TermAccumulator::default();
    let mut loss = 0.0;
    let mut energies = Vec::with_capacity(set.samples.len());
    let evaluation_started = std::time::Instant::now();
    let evaluation_completed = std::sync::atomic::AtomicUsize::new(0);
    let show_progress = options.report_every > 0;
    if show_progress {
        eprintln!(
            "gxtb-rs-train evaluation progress: 0/{} structures",
            set.samples.len()
        );
    }
    // The SCFs in parallel, the accumulation serial and in sample order (see
    // `TrainOptions::parallel_structures`).
    // The deployed-force loss scores the deployed force
    // (`evaluate_model_sample`, which serves every model width the
    // inference does).
    let deployed_force =
        options.force_weight > 0.0 && options.force_target == ForceTarget::Deployed;
    // A mixed set's unlabeled reaction structures are scored energy-only.
    let energy_only = TrainOptions {
        force_weight: 0.0,
        ..options.clone()
    };
    let mixed = set.has_reactions();
    let same_training_routes = options.loss_averaging == LossAveraging::ForceEnergyMean;
    let trained = options.trained_classes_for(model)?;
    let evaluate_one = |sample: &Sample| -> Result<(NnParameterShifts, SampleValues)> {
        let sample_options = if mixed && !sample.is_labeled() {
            &energy_only
        } else {
            options
        };
        if same_training_routes && deployed_force && sample.forces.is_some() {
            // A force objective needs the same tight SCF and analytic slope
            // route as the training scalar, without computing its adjoint.
            let point = deployed_sample(calculator, sample, model, scf_options)?;
            return Ok((point.shifts, point.values));
        }
        let shifts = model.predict(&sample.molecule)?;
        let values = if deployed_force && sample_options.force_weight > 0.0 {
            evaluate_model_sample(calculator, sample, model, scf_options, sample_options)?
        } else if same_training_routes {
            // The slopes-ready training route has a final SCF pass that the
            // energy-only route may omit. Keep its values for scalar parity,
            // then drop the state; no parameter adjoint is evaluated here.
            let (analytic, _) = sample_options.gradient_routes(&trained, Some(&shifts));
            let wants_slopes = analytic.iter().any(|id| *id != "increment");
            evaluate_sample_state(
                calculator,
                sample,
                scf_options,
                sample_options,
                &shifts,
                wants_slopes,
            )?
            .0
        } else {
            evaluate_sample(calculator, sample, scf_options, sample_options, &shifts)?
        };
        Ok((shifts, values))
    };
    let evaluated = map_structures(&set.samples, options.parallel_structures, |sample| {
        let result = match evaluate_one(sample) {
            Ok(result) => Ok(Some(result)),
            Err(error) if is_convergence_failure(&error) => Ok(None),
            Err(error) => Err(error),
        };
        if show_progress {
            let count = evaluation_completed.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if count == 1 || count.is_multiple_of(100) || count == set.samples.len() {
                eprintln!(
                    "gxtb-rs-train evaluation progress: {count}/{} structures processed; {:.2}s elapsed",
                    set.samples.len(),
                    evaluation_started.elapsed().as_secs_f64(),
                );
            }
        }
        result
    })?;
    // Structures whose SCF did not converge are dropped from the pass, with
    // the reactions that use them (as in training).
    let dropped: Vec<usize> = evaluated
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.is_none().then_some(i))
        .collect();
    let reduced = (!dropped.is_empty()).then(|| {
        let without = set.without(&dropped);
        eprintln!(
            "gxtb-rs-train holdout: dropped {} structure(s) whose SCF did not converge ({}), and the \
             {} reaction(s) that use them",
            dropped.len(),
            dropped.iter().map(|&i| set.samples[i].label.as_str()).collect::<Vec<_>>().join(", "),
            set.reactions.len() - without.reactions.len()
        );
        without
    });
    let set: &TrainingSet = reduced.as_ref().unwrap_or(set);
    if set.samples.is_empty() {
        return Err(GxtbError::InvalidInput(
            "no structure of the evaluated set converged".to_string(),
        ));
    }
    let evaluated: Vec<(NnParameterShifts, SampleValues)> =
        evaluated.into_iter().flatten().collect();
    let resolved_options = options.objective_options(set)?;
    let options = &resolved_options;
    for (sample, (shifts, values)) in set.samples.iter().zip(evaluated) {
        let parts = frame_terms(sample, &values, options)?;
        // Through `sample_loss` as well, and asserted equal: the loop above
        // needs the per-term residuals, and this is what pins that the scalar
        // it produces IS the one the adjoint differentiates (the fixed-shift
        // scalar; the deployed one is phase 1's own `deployed_sample`).
        debug_assert!(
            deployed_force
                || (parts.value - sample_loss(calculator, sample, scf_options, options, &shifts)?)
                    .abs()
                    <= 1.0e-12 * parts.value.abs().max(1.0)
        );
        loss += parts.value;
        accumulator.absorb(&parts);
        energies.push(values.energy);
    }
    let mut wtmad2_value = None;
    if set.has_reactions() && options.reaction_weight > 0.0 {
        let weights = subset_weights(set, options)?;
        for reaction in &set.reactions {
            let (residual, contribution) =
                reaction_terms(reaction, &energies, options.reaction_weight, &weights);
            loss += contribution;
            accumulator.reaction(residual.abs(), contribution);
        }
        // WTMAD-2 over exactly the reactions this set carries. A subset the
        // holdout did not draw any reaction from is DROPPED rather than scored
        // as a zero-reaction subset, which WTMAD-2 refuses by definition.
        let grouped = set.predicted_by_subset(&energies)?;
        let entries: Vec<super::metrics::SubsetEnergies<'_>> = grouped
            .iter()
            .filter(|(_, reference, _)| !reference.is_empty())
            .map(
                |(name, reference, predicted)| super::metrics::SubsetEnergies {
                    name: name.as_str(),
                    reference: reference.as_slice(),
                    predicted: Some(predicted.as_slice()),
                },
            )
            .collect();
        if !entries.is_empty() {
            wtmad2_value = super::metrics::wtmad2(&entries)?.value;
        }
    }
    let terms = accumulator.summaries(&loss);
    Ok(SetEvaluation {
        structures: set.samples.len(),
        reactions: set.reactions.len(),
        loss: loss / set.samples.len() as f64,
        terms,
        wtmad2: wtmad2_value,
    })
}

/// One reaction's `(residual, weighted contribution to the loss)`.
///
/// The single definition of the reaction term: the training loop, the holdout
/// evaluation and `--verify-gradient` all call it, so none of them can be
/// computing a different reaction energy than the others.
pub(crate) fn reaction_terms(
    reaction: &Reaction,
    energies: &[f64],
    weight: f64,
    subset_weights: &[f64],
) -> (f64, f64) {
    let scale = weight * subset_weights.get(reaction.subset).copied().unwrap_or(1.0);
    let mut computed = 0.0;
    for &(index, coefficient) in &reaction.terms {
        computed += coefficient as f64 * energies[index];
    }
    let residual = computed - reaction.reference;
    (residual, scale * residual * residual)
}

/// What `--verify-gradient` measured.
#[derive(Clone, Debug)]
pub struct GradientCheck {
    /// The structure it ran on.
    pub label: String,
    /// Per class, one row.
    pub classes: Vec<ClassGradientCheck>,
    /// Worst relative disagreement against the ARBITRATED reference.
    pub worst_relative: f64,
    /// Which class carried it.
    pub worst_class: String,
}

/// One class's row of the gradient verification.
#[derive(Clone, Copy, Debug)]
pub struct ClassGradientCheck {
    /// Class id.
    pub class: &'static str,
    /// Largest `|dL/dx|` in the column, over both routes.
    pub scale: f64,
    /// Worst `|analytic − D_h|` at the coarse step.
    pub coarse: f64,
    /// Worst `|analytic − D_{h/2}|` at the halved step.
    pub fine: f64,
    /// Worst `|analytic − Richardson(D_h, D_{h/2})|`.
    pub arbitrated: f64,
    /// `coarse / fine`. A difference in its `O(h²)` regime gives 4.
    pub ratio: f64,
    /// `arbitrated / scale`.
    pub relative: f64,
}

impl GradientCheck {
    /// The block the binary prints.
    pub fn render(&self) -> String {
        let mut out = format!(
            "gradient verification on '{}': the ANALYTIC dL/dx against the exact central \
             difference of the same scalar loss over dp, arbitrated by step halving\n",
            self.label
        );
        out.push_str(
            "  class                          column scale     |a-D_h|   |a-D_h/2|       ratio  \
             arbitrated   relative\n",
        );
        for row in &self.classes {
            out.push_str(&format!(
                "  {:<28} {:>14.6e}  {:>10.3e}  {:>10.3e}  {:>10.4}  {:>10.3e}  {:>9.3e}\n",
                row.class, row.scale, row.coarse, row.fine, row.ratio, row.arbitrated, row.relative
            ));
        }
        out.push_str(&format!(
            "  worst relative disagreement against the arbitrated reference: {:.3e} ({}).\n",
            self.worst_relative, self.worst_class
        ));
        out.push_str(
            "  A `ratio` near 4 says the difference is in its O(h^2) regime and the \
             `arbitrated` column is the honest comparison; a ratio far from 4 says the step is \
             too wide (or the SCF too loose) for the difference to be a reference at all, and \
             the disagreement is the REFERENCE's, not the analytic route's.\n",
        );
        out
    }
}

/// Measure the analytic gradient column against the exact difference of the
/// loss, on the first structure of `set`.
///
/// This is design §11 (the NN property table)'s opt-in verification: training DEFAULTS to the
/// analytic adjoints, and at a loose SCF threshold — where the adjoint is
/// evaluated at a density that is not quite converged — a user wants to see
/// the two routes agree before spending the run. It does not change training;
/// it prints.
pub fn verify_gradient(
    calculator: &GxtbCalculator,
    set: &TrainingSet,
    model: &NnModel,
    scf_options: &GeneratedScfOptions,
    options: &TrainOptions,
) -> Result<GradientCheck> {
    let resolved_options = options.objective_options(set)?;
    let options = &resolved_options;
    let sample = set.samples.first().ok_or_else(|| {
        GxtbError::InvalidInput("gradient verification needs at least one structure".to_string())
    })?;
    if options.force_weight > 0.0 && options.force_target == ForceTarget::Deployed {
        return Err(GxtbError::InvalidInput(
            "--verify-gradient differences the loss over the raw outputs at fixed geometry \
             derivatives, which is the fixed-shift force's column; the deployed force's weight \
             gradient is gated at the weight level (nn::force_training). Set force_target = \
             \"fixed_shift\" to verify that route's columns"
                .to_string(),
        ));
    }
    let trained = options.trained_classes_for(model)?;
    let shifts = model.predict(&sample.molecule)?;
    // The scalar this structure's adjoint differentiates: its own frame terms
    // plus the whole of every reaction it takes part in, with the other
    // species held at their current energies — exactly what `train_on` builds.
    let mut others: Vec<(f64, f64, f64)> = Vec::new();
    if options.reaction_weight > 0.0 && set.has_reactions() {
        let weights = subset_weights(set, options)?;
        let mut energies = Vec::with_capacity(set.samples.len());
        for other in &set.samples {
            let other_shifts = model.predict(&other.molecule)?;
            energies.push(
                evaluate_sample(calculator, other, scf_options, options, &other_shifts)?.energy,
            );
        }
        for reaction in &set.reactions {
            let mut coefficient = 0.0;
            let mut rest = -reaction.reference;
            for &(index, c) in &reaction.terms {
                if std::ptr::eq(&set.samples[index], sample) {
                    coefficient += c as f64;
                } else {
                    rest += c as f64 * energies[index];
                }
            }
            if coefficient != 0.0 {
                others.push((
                    options.reaction_weight * weights[reaction.subset],
                    coefficient,
                    rest,
                ));
            }
        }
    }
    let scalar = |probe: &NnParameterShifts| -> Result<f64> {
        let values = evaluate_sample(calculator, sample, scf_options, options, probe)?;
        let mut total = frame_terms(sample, &values, options)?.value;
        for (weight, coefficient, rest) in &others {
            let residual = rest + coefficient * values.energy;
            total += weight * residual * residual;
        }
        Ok(total)
    };

    // TWO step sizes: a central difference of a re-converged SCF carries its
    // own `O(h²)` truncation, and without a second step there is no way to
    // tell that truncation from a wrong analytic route. The halved step gives
    // both a Richardson-extrapolated reference and the ratio that says whether
    // the difference is in its `O(h²)` regime at all.
    let coarse_difference =
        adjoint::loss_gradient_with(&shifts, options.adjoint_fraction, &trained, &scalar)?;
    let fine_difference =
        adjoint::loss_gradient_with(&shifts, 0.5 * options.adjoint_fraction, &trained, &scalar)?;

    // The analytic side, assembled exactly as the loop assembles it.
    let values = evaluate_sample(calculator, sample, scf_options, options, &shifts)?;
    let mut parts = frame_terms(sample, &values, options)?;
    for (weight, coefficient, rest) in &others {
        let residual = rest + coefficient * values.energy;
        parts.dl_de += 2.0 * weight * residual * coefficient;
    }
    let (analytic_classes, _) = options.gradient_routes(&trained, Some(&shifts));
    let mut slopes = super::adjoint_analytic::analytic_energy_gradient(
        calculator,
        &sample.molecule,
        scf_options,
        &shifts,
    )?;
    let jet_classes: Vec<&'static str> = analytic_classes
        .iter()
        .copied()
        .filter(|id| super::adjoint_jet::JET_ADJOINT_CLASSES.contains(id))
        .collect();
    if !jet_classes.is_empty() {
        let jet = super::adjoint_jet::jet_energy_gradient(
            calculator,
            &sample.molecule,
            scf_options,
            &shifts,
        )?;
        for id in &jet_classes {
            if let Some(column) = jet.raw(id) {
                slopes.set(id, column.to_vec())?;
            }
        }
    }
    let force_classes: Vec<&'static str> = if options.force_weight > 0.0 {
        analytic_classes
            .iter()
            .copied()
            .filter(|id| {
                *id != "increment" && super::force_adjoint::FORCE_ADJOINT_CLASSES.contains(id)
            })
            .collect()
    } else {
        Vec::new()
    };
    let force_tables = if force_classes.is_empty() {
        None
    } else {
        Some(
            super::force_adjoint::force_adjoint(
                calculator,
                &sample.molecule,
                scf_options,
                &shifts,
                &force_classes,
            )?
            .tables,
        )
    };

    let mut classes = Vec::new();
    let mut worst_relative = 0.0f64;
    let mut worst_class = String::from("(none)");
    for id in &analytic_classes {
        let Some(values) = slopes.raw(id) else {
            continue;
        };
        let (Some(coarse_column), Some(fine_column)) =
            (coarse_difference.raw(id), fine_difference.raw(id))
        else {
            continue;
        };
        let force_table = force_tables.as_ref().and_then(|tables| tables.get(id));
        let mut scale = 0.0f64;
        let mut coarse = 0.0f64;
        let mut fine = 0.0f64;
        let mut arbitrated = 0.0f64;
        for (slot, value) in values.iter().enumerate() {
            let mut total = parts.dl_de * value;
            if let Some(rows) = force_table
                && let Some(row) = rows.get(slot)
            {
                for (component, second) in row.iter().enumerate() {
                    total += parts.dl_dgradient[component] * second;
                }
            }
            // Richardson on a central difference: `(4 D_{h/2} − D_h)/3`
            // cancels the `O(h²)` term.
            let richardson = (4.0 * fine_column[slot] - coarse_column[slot]) / 3.0;
            scale = scale.max(total.abs()).max(richardson.abs());
            coarse = coarse.max((total - coarse_column[slot]).abs());
            fine = fine.max((total - fine_column[slot]).abs());
            arbitrated = arbitrated.max((total - richardson).abs());
        }
        let relative = if scale > 0.0 { arbitrated / scale } else { 0.0 };
        if relative > worst_relative {
            worst_relative = relative;
            worst_class = (*id).to_string();
        }
        classes.push(ClassGradientCheck {
            class: id,
            scale,
            coarse,
            fine,
            arbitrated,
            ratio: if fine > 0.0 { coarse / fine } else { f64::NAN },
            relative,
        });
    }
    Ok(GradientCheck {
        label: sample.label.clone(),
        classes,
        worst_relative,
        worst_class,
    })
}

/// One structure's share of one reaction, precomputed so the finite-difference
/// probe does not have to re-sum the other species' energies.
#[derive(Clone, Copy, Debug)]
struct ReactionShare {
    /// The reaction's weight, subset normalization included.
    weight: f64,
    /// This structure's total stoichiometric coefficient in the reaction.
    coefficient: f64,
    /// The residual with this structure's own contribution removed.
    rest: f64,
}

/// The per-subset multiplier the reaction term applies.
///
/// `Normalization::None` gives every reaction 1. `Normalization::Wtmad2` gives
/// subset `i` the GMTKN55 weight `|ΔE|_avg,total / |ΔE|_avg,i`, computed from
/// the REFERENCES alone — which is what makes it a constant that leaves every
/// adjoint untouched.
fn subset_weights(set: &TrainingSet, options: &TrainOptions) -> Result<Vec<f64>> {
    match options.normalization {
        Normalization::None => Ok(vec![1.0; set.subsets.len().max(1)]),
        Normalization::Wtmad2 => {
            if !set.has_reactions() {
                return Err(GxtbError::InvalidInput(format!(
                    "normalization = \"wtmad2\" needs a REACTION dataset: the weights are \
                     per-subset ratios of mean absolute reference reaction energies, and the \
                     frame dataset '{}' has no subsets and no reactions",
                    set.name
                )));
            }
            // From the FULL dataset's basis when this set is a split half, so
            // the training and holdout losses are weighted the same way.
            set.weight_basis()
        }
    }
}

/// Per-term absolute-deviation accumulator, so every step can report what each
/// term is actually worth.
#[derive(Clone, Debug, Default)]
struct TermAccumulator {
    energy: (usize, f64, f64),
    force: (usize, f64, f64),
    dipole: (usize, f64, f64),
    polarizability: (usize, f64, f64),
    magnetizability: (usize, f64, f64),
    reaction: (usize, f64, f64),
}

impl TermAccumulator {
    fn absorb(&mut self, parts: &LossParts) {
        for (slot, term) in [
            (&mut self.energy, parts.residuals.energy),
            (&mut self.force, parts.residuals.force),
            (&mut self.dipole, parts.residuals.dipole),
            (&mut self.polarizability, parts.residuals.polarizability),
            (&mut self.magnetizability, parts.residuals.magnetizability),
        ] {
            if let Some((residual, contribution)) = term {
                slot.0 += 1;
                slot.1 += residual;
                slot.2 += contribution;
            }
        }
    }

    fn reaction(&mut self, residual: f64, contribution: f64) {
        self.reaction.0 += 1;
        self.reaction.1 += residual;
        self.reaction.2 += contribution;
    }

    fn summaries(&self, loss: &f64) -> Vec<TermSummary> {
        let mut out = Vec::new();
        for (name, unit, slot) in [
            ("energy", "Eh/atom", &self.energy),
            ("force", "Eh/bohr", &self.force),
            ("dipole", "a.u.", &self.dipole),
            ("polarizability", "a.u.", &self.polarizability),
            ("magnetizability", "a.u.", &self.magnetizability),
            ("reaction", "Eh", &self.reaction),
        ] {
            if slot.0 == 0 {
                continue;
            }
            out.push(TermSummary {
                name,
                unit,
                count: slot.0,
                mad: slot.1 / slot.0 as f64,
                contribution: slot.2,
                share: if *loss > 0.0 { slot.2 / loss } else { 0.0 },
            });
        }
        out
    }
}

/// Deterministically split samples into (train, validation) by the seed.
pub fn split_samples(
    samples: Vec<Sample>,
    validation_fraction: f64,
    seed: u64,
) -> (Vec<Sample>, Vec<Sample>) {
    let (train, validation) = shuffled_split(samples.len(), validation_fraction, seed);
    let mut samples: Vec<Option<Sample>> = samples.into_iter().map(Some).collect();
    let take = |samples: &mut Vec<Option<Sample>>, indices: &[usize]| -> Vec<Sample> {
        indices
            .iter()
            .map(|index| samples[*index].take().expect("each index visited once"))
            .collect()
    };
    let validation = take(&mut samples, &validation);
    let train = take(&mut samples, &train);
    (train, validation)
}

/// Whether `error` is a structure's SCF (or its deployed-force CPHF) failing
/// to converge: the trainer DROPS such a structure — with every reaction that
/// uses it — from the step or the holdout pass instead of aborting the run
/// (training policy). The drivers report it only by message
/// (`build_generated_cycle`: "generated restricted/unrestricted SCF did not
/// converge", `generate_scf_state`: "generated q-vSZP SCC did not converge";
/// `nn::force_training`: "… deployed-force path did not converge").
pub(crate) fn is_convergence_failure(error: &GxtbError) -> bool {
    matches!(error, GxtbError::InvalidInput(message)
        if message.contains("SCF did not converge")
            || message.contains("SCC did not converge")
            || message.contains("deployed-force path did not converge"))
}

/// `batch` distinct indices of `0..pool` for step `step`: consecutive windows
/// of per-epoch permutations (Fisher–Yates on a SplitMix64 stream seeded by
/// `seed` and the epoch), so every index is visited once per epoch and a
/// resumed run draws the same batches. `0` or `batch >= pool` is the whole
/// pool in order.
#[cfg(test)]
fn epoch_batch(pool: usize, batch: usize, step: usize, seed: u64) -> Vec<usize> {
    epoch_batch_at(pool, batch, step * batch, seed)
}

/// Start at an explicit stream position so changing batch sizes does not
/// skip data by recomputing the position from the global optimizer step.
fn epoch_batch_at(pool: usize, batch: usize, mut position: usize, seed: u64) -> Vec<usize> {
    if batch == 0 || batch >= pool {
        return (0..pool).collect();
    }
    let permutation = |epoch: usize| {
        let mut rng = SplitMix64::new(seed ^ (epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut order: Vec<usize> = (0..pool).collect();
        for i in (1..pool).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        order
    };
    let mut out = Vec::with_capacity(batch);
    while out.len() < batch {
        let (epoch, offset) = (position / pool, position % pool);
        let take = (batch - out.len()).min(pool - offset);
        for &index in &permutation(epoch)[offset..offset + take] {
            if !out.contains(&index) {
                out.push(index);
            }
        }
        position += take;
    }
    out
}

/// `(train indices, holdout indices)` over `0..count`, shuffled
/// deterministically from `seed`.
///
/// The one place the split is decided, so a frame dataset's structures and a
/// reaction dataset's reactions are divided by the same rule and a run
/// reproduces from its config exactly.
fn shuffled_split(count: usize, fraction: f64, seed: u64) -> (Vec<usize>, Vec<usize>) {
    let mut indices: Vec<usize> = (0..count).collect();
    let mut rng = SplitMix64::new(seed);
    // Fisher–Yates with the deterministic stream.
    for i in (1..indices.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        indices.swap(i, j);
    }
    // `as usize` saturates (NaN → 0, negative → 0), and the `.min` clamps a
    // fraction > 1: without it `count - held` underflows and panics instead of
    // reporting the out-of-range fraction gracefully.
    let held = (((count as f64) * fraction).round() as usize).min(count);
    let holdout = indices[..held].to_vec();
    let train = indices[held..].to_vec();
    (train, holdout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::model::Architecture;
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        let store = ParameterStore::from_path("data/parameters").expect("parameters");
        GxtbCalculator::new(store)
    }

    #[test]
    fn evaluation_uses_the_deployed_force_instead_of_the_fixed_shift_surrogate() {
        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.3, 0.2, 1.4],
                },
            ],
            0,
        )
        .unwrap();
        let mut model = NnModel::new(tiny_architecture(), 19).unwrap();
        let mut rng = SplitMix64::new(73);
        for w in &mut model.parameters {
            *w = 0.8 * rng.next_symmetric();
        }
        let sample = Sample {
            molecule,
            energy: None,
            forces: None,
            dipole: None,
            polarizability: None,
            magnetizability: None,
            label: "force-evaluation".into(),
        };
        let scf = GeneratedScfOptions::default();
        let options = TrainOptions {
            force_weight: 1.0,
            ..TrainOptions::default()
        };
        let actual = evaluate_model_sample(&calc, &sample, &model, &scf, &options).unwrap();
        let (deployed, _, _, chain) = super::super::driver::consistent_calculate(
            &calc,
            &model,
            &sample.molecule,
            scf.clone(),
        )
        .unwrap();
        assert!(chain > 1e-8, "vacuous force correction: {chain}");
        for (a, b) in actual
            .gradient
            .iter()
            .zip(deployed.gradient.iter().flatten())
        {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
        let shifts = model.predict(&sample.molecule).unwrap();
        let fixed = evaluate_sample(&calc, &sample, &scf, &options, &shifts).unwrap();
        assert!(
            actual
                .gradient
                .iter()
                .zip(&fixed.gradient)
                .any(|(a, b)| (a - b).abs() > 1e-8)
        );
    }

    fn tiny_architecture() -> Architecture {
        Architecture {
            layers: 1,
            lmax: 1,
            hidden_lmax: 1,
            correlation: 2,
            channels: 4,
            radial_basis: 4,
            cutoff: 8.0,
            radial_hidden: 5,
            radial_depth: 1,
            readout_hidden: 6,
            readout_mode: crate::nn::model::ReadoutMode::FinalIndependent,
            avg_neighbors: 4.0,
            global_heads: true,
            density_head: false,
        }
    }

    /// A model WITHOUT global heads trains its per-atom classes by default and
    /// refuses an explicit global class by name; a model WITH them trains every
    /// implemented class by default.
    #[test]
    fn the_trained_classes_follow_what_the_model_predicts() {
        let with = NnModel::with_species(tiny_architecture(), &[1, 8], 1).expect("model");
        let without = NnModel::with_species(
            Architecture {
                global_heads: false,
                density_head: false,
                ..tiny_architecture()
            },
            &[1, 8],
            1,
        )
        .expect("model");
        let defaults = TrainOptions::default();
        let all: Vec<&'static str> = implemented_classes().map(|entry| entry.id).collect();
        assert_eq!(defaults.trained_classes_for(&with).expect("with"), all);
        let per_atom = defaults.trained_classes_for(&without).expect("without");
        assert!(
            per_atom.iter().all(|id| !id.ends_with("kshell")),
            "{per_atom:?}"
        );
        assert_eq!(per_atom.len(), all.len() - 2);
        let explicit = TrainOptions {
            classes: vec!["increment".to_string(), "h0_kshell".to_string()],
            ..TrainOptions::default()
        };
        let error = explicit
            .trained_classes_for(&without)
            .expect_err("refused")
            .to_string();
        assert!(
            error.contains("h0_kshell") && error.contains("global_heads"),
            "{error}"
        );
        assert_eq!(
            explicit.trained_classes_for(&with).expect("with"),
            vec!["increment", "h0_kshell"]
        );
    }

    /// The gradient routing rule, stated per loss shape.
    ///
    /// This is the decision that makes an analytic run analytic, and it is
    /// invisible at run time: a class wrongly routed to the analytic column
    /// under a loss whose factor is missing receives a gradient that is wrong
    /// by exactly that term, and the loss still descends. A class wrongly
    /// routed to the difference is merely slow. Both directions are asserted.
    #[test]
    fn the_gradient_routing_follows_the_loss_terms() {
        let all: Vec<&'static str> = super::super::registry::implemented_classes()
            .map(|entry| entry.id)
            .collect();
        let with = |energy: f64, force: f64, dipole: f64| TrainOptions {
            energy_weight: energy,
            force_weight: force,
            force_target: ForceTarget::FixedShift,
            dipole_weight: dipole,
            ..TrainOptions::default()
        };

        // Energy-only: every class has `∂E/∂Δp` since analytic NN parameter adjoints closed mechanism
        // B/C, so NOTHING takes the full-SCF difference.
        let (analytic, difference) = with(1.0, 0.0, 0.0).gradient_routes(&all, None);
        assert!(
            difference.is_empty(),
            "an energy-only loss still differences {difference:?}, but every registered class \
             has a closed-form ∂E/∂Δp"
        );
        assert_eq!(analytic.len(), all.len());

        // Force loss: restricted to the classes with `∂²E/∂Δp∂R` as well.
        let (analytic, difference) = with(1.0, 1.0, 0.0).gradient_routes(&all, None);
        for id in &analytic {
            assert!(
                super::super::force_adjoint::FORCE_ADJOINT_CLASSES.contains(id),
                "class '{id}' takes the analytic column under a FORCE loss but has no \
                 ∂²E/∂Δp∂R; its gradient would be missing that term entirely"
            );
        }
        for id in super::super::force_adjoint::FORCE_ADJOINT_CLASSES {
            assert!(
                analytic.contains(id),
                "class '{id}' has ∂E/∂Δp and ∂²E/∂Δp∂R but is still differenced under a force \
                 loss"
            );
        }
        // the spin-scale force adjoint: NOTHING is differenced under a force loss any more —
        // all fifteen classes have `∂²E/∂Δp∂R`. This assertion used to demand
        // the opposite (that the fallback set be non-empty, so the path was
        // exercised); the demand was right and the way of meeting it is what
        // changed, so the path is exercised below on an id the registry does
        // not know rather than on a class that is merely still missing.
        assert!(
            difference.is_empty(),
            "a force loss still differences {difference:?}, but every registered class has a \
             closed-form ∂²E/∂Δp∂R since the spin-scale force adjoint"
        );
        let (analytic_unknown, difference_unknown) =
            with(1.0, 1.0, 0.0).gradient_routes(&["not_a_registered_class"], None);
        assert!(
            analytic_unknown.is_empty() && difference_unknown == vec!["not_a_registered_class"],
            "the force-loss fallback path is untested: an unregistered class must route to the \
             full-SCF difference rather than silently taking an analytic column that does not \
             exist (analytic {analytic_unknown:?}, difference {difference_unknown:?})"
        );

        // Dipole loss: `∂μ/∂Δp` has no analytic route at all, so only
        // `increment` — which moves neither the forces nor the dipole —
        // survives.
        let (analytic, _) = with(1.0, 0.0, 1.0).gradient_routes(&all, None);
        assert_eq!(analytic, vec!["increment"]);
        let (analytic, _) = with(1.0, 1.0, 1.0).gradient_routes(&all, None);
        assert_eq!(analytic, vec!["increment"]);

        // An earlier change made `hessian::fock_geometry` shift-aware, so no parameter
        // point is CPHF-blind any more: the guard's list is empty and a point
        // that used to be routed around now takes the analytic route like any
        // other. The rule the guard encodes is still live — a class it names
        // takes the WHOLE force-loss column back to the difference, because
        // `P^{(R)}` is shared — and `force_adjoint`'s own tests keep the
        // measurement that decides what belongs on the list.
        let mut previously_blind = NnParameterShifts::zeros(2, 4);
        previously_blind
            .set("cn_covalent_radius", vec![25.0, -13.0])
            .expect("set");
        assert_eq!(
            super::super::force_adjoint::shift_invisible_to_the_geometry_cphf(&previously_blind),
            None,
            "the geometry Fock derivative reads the shifted tables since an earlier change"
        );
        let (analytic, _) = with(1.0, 1.0, 0.0).gradient_routes(&all, Some(&previously_blind));
        assert!(
            analytic.len() > 1 && analytic.contains(&"cn_covalent_radius"),
            "a shifted point of a class the guard no longer names must take the ANALYTIC \
             route, got {analytic:?}"
        );
        let clean = NnParameterShifts::zeros(2, 4);
        assert_eq!(
            super::super::force_adjoint::shift_invisible_to_the_geometry_cphf(&clean),
            None
        );
        let (analytic_clean, _) = with(1.0, 1.0, 0.0).gradient_routes(&all, Some(&clean));
        assert!(analytic_clean.len() > 1);
    }

    /// The HOLDOUT evaluation computes the SAME scalar the optimizer descends
    /// on.
    ///
    /// Run on the TRAINING set, where the two must agree exactly: the loop's
    /// own reported loss and `evaluate_set`'s loss are then two computations of
    /// one number. A holdout scored by a separately written formula would
    /// drift from the objective, and the drift would read as a generalization
    /// gap — the exact failure `sample_loss`'s doc comment warns about.
    #[test]
    fn the_holdout_evaluation_is_the_training_scalar() {
        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.21, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.37, -1.612, 0.97],
                },
            ],
            0,
        )
        .expect("water");
        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1.0e-11;
        let baseline = calc
            .calculate_with_generated_scf(&molecule, scf.clone())
            .expect("baseline");
        let forces: Vec<[f64; 3]> = baseline
            .gradient
            .iter()
            .map(|g| [-g[0] + 1.0e-3, -g[1], -g[2] - 5.0e-4])
            .collect();
        let samples = vec![Sample {
            molecule: molecule.clone(),
            energy: Some(baseline.energy.total() - 2.0e-3),
            forces: Some(forces),
            dipole: Some([0.0, 0.0, 0.5]),
            polarizability: None,
            magnetizability: None,
            label: "water".to_string(),
        }];
        let set = TrainingSet::from_samples("water", samples);
        // A mixed objective, so a term dropped on one side of the comparison
        // shows up rather than cancelling.
        let options = TrainOptions {
            steps: 1,
            energy_weight: 1.0,
            force_weight: 0.37,
            force_target: ForceTarget::FixedShift,
            dipole_weight: 0.11,
            report_every: 0,
            eval_every: 1,
            ..TrainOptions::default()
        };
        // A model with non-zero weights, so the comparison is not baseline
        // against baseline.
        let mut model = NnModel::new(super::super::model::Architecture::lite(), 5).expect("model");
        let mut rng = SplitMix64::new(3);
        for slot in model.parameters.iter_mut() {
            *slot = rng.next_symmetric() * 0.3;
        }
        model.covered_elements = vec![1, 8];

        let evaluated = evaluate_set(&calc, &set, &model, &scf, &options).expect("evaluate");
        // The loop's step-0 loss is computed from the SAME weights (the
        // optimizer step happens after), so the two are the same number.
        let mut trained = model.clone();
        let reports =
            train_on(&calc, &set, Some(&set), &mut trained, &scf, &options).expect("train");
        let step = &reports[0];
        println!(
            "holdout scalar {:.15e} vs the training loop's step-0 loss {:.15e} (difference \
             {:.3e})",
            evaluated.loss,
            step.loss,
            (evaluated.loss - step.loss).abs()
        );
        assert!(
            (evaluated.loss - step.loss).abs() <= 1.0e-12 * step.loss.abs(),
            "the holdout evaluation and the training loop disagree on the same set: {:.17e} vs \
             {:.17e}",
            evaluated.loss,
            step.loss
        );
        // And the per-term MADs match term by term.
        assert_eq!(evaluated.terms.len(), step.terms.len());
        for (a, b) in evaluated.terms.iter().zip(step.terms.iter()) {
            assert_eq!(a.name, b.name);
            assert!(
                (a.mad - b.mad).abs() <= 1.0e-12 * b.mad.abs().max(1.0e-300),
                "term '{}': holdout MAD {:.6e} vs training {:.6e}",
                a.name,
                a.mad,
                b.mad
            );
        }
        // The step report carries the holdout, and it is not silently zero.
        let validation = step.validation.as_ref().expect("a holdout was supplied");
        assert!(
            validation.loss > 0.0,
            "a holdout loss of exactly 0 is a bug"
        );
        println!("step line: {}", step.line());
        assert!(
            step.line().contains("holdout") && step.line().contains("sat "),
            "the per-epoch line must carry the holdout AND the saturation: {}",
            step.line()
        );
    }

    /// The schedule is PyTorch's `ReduceLROnPlateau(mode="min",
    /// threshold_mode="rel", cooldown=0)`: an improvement resets the count,
    /// the rate drops after MORE than `patience` bad evaluations, never below
    /// the minimum, and a plateau AT the minimum stops the run.
    #[test]
    fn the_plateau_schedule_reduces_after_patience_and_stops_at_the_minimum() {
        let plan = PlateauSchedule {
            factor: 0.5,
            patience: 2,
            threshold: 1.0e-4,
            min_lr: 0.25,
            stop_at_min_lr: true,
        };
        let mut optimizer = AdamW::new(1, 1.0, 0.0);
        // First evaluation sets the best; an improvement within the relative
        // threshold does not count.
        assert_eq!(optimizer.plateau_step(&plan, 1.0), PlateauEvent::None);
        assert_eq!(optimizer.plateau_step(&plan, 0.99995), PlateauEvent::None);
        assert_eq!(
            optimizer.plateau_bad, 1,
            "0.99995 is inside the 1e-4 relative threshold"
        );
        assert_eq!(optimizer.plateau_step(&plan, 1.0), PlateauEvent::None);
        assert_eq!(
            optimizer.plateau_step(&plan, 1.0),
            PlateauEvent::Reduced { from: 1.0, to: 0.5 },
            "the third bad evaluation exceeds patience 2"
        );
        assert_eq!(optimizer.current_learning_rate(), 0.5);
        // A real improvement resets the count.
        assert_eq!(optimizer.plateau_step(&plan, 0.5), PlateauEvent::None);
        for _ in 0..2 {
            assert_eq!(optimizer.plateau_step(&plan, 0.6), PlateauEvent::None);
        }
        assert_eq!(
            optimizer.plateau_step(&plan, 0.6),
            PlateauEvent::Reduced {
                from: 0.5,
                to: 0.25
            }
        );
        for _ in 0..2 {
            assert_eq!(optimizer.plateau_step(&plan, 0.6), PlateauEvent::None);
        }
        assert_eq!(
            optimizer.plateau_step(&plan, 0.6),
            PlateauEvent::Stop,
            "plateau at the minimum"
        );
        assert_eq!(optimizer.current_learning_rate(), 0.25);

        // The state survives a checkpoint round trip, and the update uses
        // the REDUCED rate.
        let mut metadata = super::super::checkpoint::CheckpointMetadata::default();
        optimizer.store(&mut metadata);
        let options = TrainOptions {
            learning_rate: 1.0,
            weight_decay: 0.0,
            ..TrainOptions::default()
        };
        let restored = AdamW::restore(1, &options, &metadata).expect("restore");
        assert_eq!(restored.current_learning_rate(), 0.25);
        assert_eq!(restored.plateau_best, optimizer.plateau_best);
        assert_eq!(restored.plateau_bad, optimizer.plateau_bad);
        let mut fresh = AdamW::new(1, 1.0, 0.0);
        let mut reduced = AdamW::new(1, 1.0, 0.0);
        reduced.current_learning_rate = 0.25;
        let (mut a, mut b) = (vec![0.0], vec![0.0]);
        fresh.update(&mut a, &[1.0]);
        reduced.update(&mut b, &[1.0]);
        assert!(
            (b[0] / a[0] - 0.25).abs() < 1e-15,
            "the update scales with the current rate"
        );
    }

    /// With no holdout the report says so, rather than scoring zero.
    #[test]
    fn an_empty_holdout_is_reported_as_none() {
        let set = TrainingSet::from_samples("empty", Vec::new());
        let (train_half, holdout) = set.split(0.5, 7);
        assert!(train_half.samples.is_empty() && holdout.samples.is_empty());

        // A frame set with a zero fraction: everything trains, nothing is held.
        let one = TrainingSet::from_samples(
            "one",
            vec![Sample {
                molecule: Molecule::new(
                    vec![Atom {
                        atomic_number: 1,
                        position: [0.0, 0.0, 0.0],
                    }],
                    0,
                )
                .expect("h"),
                energy: Some(-0.5),
                forces: None,
                dipole: None,
                polarizability: None,
                magnetizability: None,
                label: "h".to_string(),
            }],
        );
        let (train_half, holdout) = one.split(0.0, 7);
        assert_eq!(train_half.samples.len(), 1);
        assert!(holdout.samples.is_empty(), "fraction 0 holds nothing back");
        let report = StepReport {
            step: 0,
            loss: 1.0,
            terms: Vec::new(),
            saturation: saturation_of(
                &NnParameterShifts::zeros(1, super::super::model::SHELLS_PER_ATOM),
                0.9,
            ),
            penalty: 0.0,
            validation: None,
            learning_rate: 1.0e-3,
            schedule: PlateauEvent::None,
        };
        let line = report.line();
        println!("no-holdout line: {line}");
        assert!(
            line.contains("holdout -"),
            "an absent holdout must be printed as absent: {line}"
        );
    }

    /// A REACTION dataset splits its reactions and shares its structures.
    #[test]
    fn a_reaction_dataset_holds_out_reactions_not_structures() {
        let sample = |label: &str| Sample {
            molecule: Molecule::new(
                vec![Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                }],
                0,
            )
            .expect("h"),
            energy: None,
            forces: None,
            dipole: None,
            polarizability: None,
            magnetizability: None,
            label: label.to_string(),
        };
        let set = TrainingSet {
            name: "rxn".to_string(),
            samples: vec![sample("a"), sample("b"), sample("c")],
            subset_weights: Vec::new(),
            subsets: vec![Subset {
                name: "S".to_string(),
            }],
            reactions: (0..4)
                .map(|index| Reaction {
                    label: format!("r{index}"),
                    subset: 0,
                    terms: vec![(0, -1), (1, 1)],
                    reference: 1.0 + index as f64,
                })
                .collect(),
        };
        let (train_half, holdout) = set.split(0.5, 2026);
        println!(
            "reaction split: {} train / {} holdout reactions, {} / {} structures",
            train_half.reactions.len(),
            holdout.reactions.len(),
            train_half.samples.len(),
            holdout.samples.len()
        );
        assert_eq!(train_half.reactions.len(), 2);
        assert_eq!(holdout.reactions.len(), 2);
        assert_eq!(
            train_half.samples.len(),
            3,
            "every structure stays in the training half"
        );
        assert_eq!(
            holdout.samples.len(),
            3,
            "and in the holdout, because a reaction needs all of its species"
        );
        // No reaction appears on both sides.
        for held in &holdout.reactions {
            assert!(
                !train_half.reactions.iter().any(|r| r.label == held.label),
                "reaction {} is in both halves",
                held.label
            );
        }
        // Deterministic from the seed.
        let (again, _) = set.split(0.5, 2026);
        assert_eq!(
            again
                .reactions
                .iter()
                .map(|r| r.label.clone())
                .collect::<Vec<_>>(),
            train_half
                .reactions
                .iter()
                .map(|r| r.label.clone())
                .collect::<Vec<_>>()
        );
    }

    /// The saturation BARRIER is smooth, symmetric, and has EXACTLY zero
    /// derivative at the origin.
    ///
    /// The obvious spelling — `softplus(|u| − w)²` — has a kink at `u = 0`
    /// whose derivative jump is `4·softplus(−w)·logistic(−w)`, about `0.33` at
    /// `w = 0.9`. That is not small, and it would sit exactly where most slots
    /// are early in training: a discontinuous contribution to `dL/dx` at the
    /// point every head starts from. The two-arm form has none of it, and this
    /// is what pins that.
    #[test]
    fn the_saturation_barrier_is_smooth_at_the_origin() {
        let bound = 0.15;
        let warn = 0.9;
        let (penalty_zero, gradient_zero) = saturation_penalty_and_gradient(0.0, bound, warn);
        assert_eq!(
            gradient_zero, 0.0,
            "the barrier's derivative at x = 0 is {gradient_zero:.3e}, not exactly zero; the \
             |u| form would give a kink here"
        );
        // Symmetric in x.
        for x in [1.0e3, 5.0e3, 2.0e4] {
            let (plus, dplus) = saturation_penalty_and_gradient(x, bound, warn);
            let (minus, dminus) = saturation_penalty_and_gradient(-x, bound, warn);
            assert!((plus - minus).abs() <= 1.0e-12 * plus.abs().max(1.0));
            assert!((dplus + dminus).abs() <= 1.0e-12 * dplus.abs().max(1.0));
        }
        // And the gradient is the derivative of the penalty, measured.
        let step = 1.0e-2;
        let mut worst = 0.0f64;
        for x in [-4.0e3, -1.5e3, -200.0, 0.0, 200.0, 1.5e3, 4.0e3] {
            let (_, analytic) = saturation_penalty_and_gradient(x, bound, warn);
            let numerical = (saturation_penalty_and_gradient(x + step, bound, warn).0
                - saturation_penalty_and_gradient(x - step, bound, warn).0)
                / (2.0 * step);
            let error = (analytic - numerical).abs() / analytic.abs().max(1.0e-12);
            worst = worst.max(error);
        }
        println!(
            "saturation barrier: P(0) = {penalty_zero:.6e}, dP/dx(0) = {gradient_zero:.3e}, \
             worst relative dP/dx vs a central difference {worst:.3e}"
        );
        assert!(
            worst <= 1.0e-6,
            "dP/dx disagrees with a difference by {worst:.3e}"
        );
        // INSIDE the threshold the barrier must be essentially absent, and
        // OUTSIDE it must grow and push back toward the origin. The ratio is
        // what `SATURATION_SHARPNESS` buys: a soft hinge at k = 1 would leave
        // a comparable penalty on every unsaturated slot.
        let x_out = 1.2 * warn * bound / super::super::bound::INNER_SCALE;
        let (penalty_out, gradient_out) = saturation_penalty_and_gradient(x_out, bound, warn);
        println!(
            "saturation barrier: P(u=0) = {penalty_zero:.3e}, P(u=1.2w) = {penalty_out:.3e} \
             (ratio {:.3e}), dP/dx(u=1.2w) = {gradient_out:.3e}",
            penalty_out / penalty_zero.max(f64::MIN_POSITIVE)
        );
        assert!(
            penalty_zero < 1.0e-8,
            "the barrier is {penalty_zero:.3e} at the ORIGIN; it must be off inside the \
             threshold, or it is a pull on every slot rather than a barrier on saturated ones"
        );
        assert!(
            penalty_out > 1.0e6 * penalty_zero && gradient_out > 0.0,
            "at u = 1.2*warn the barrier is {penalty_out:.3e} with gradient {gradient_out:.3e}; \
             it must grow and push back toward the origin"
        );
    }

    /// The saturation DIAGNOSTIC fires on a table that is out on the plateau,
    /// and the numbers it reports are the ones the docs define.
    #[test]
    fn the_saturation_diagnostic_fires_on_a_saturated_table() {
        let entry = crate::nn::registry::class("hubbard").expect("registered");
        let warn = 0.9;
        // |u| = 1.2 on one atom, and well inside on the others.
        let saturated = 1.2 * entry.bound / super::super::bound::INNER_SCALE;
        let mut shifts = NnParameterShifts::zeros(3, super::super::model::SHELLS_PER_ATOM);
        shifts
            .set("hubbard", vec![saturated, 10.0, -20.0])
            .expect("set");
        let report = saturation_of(&shifts, warn);
        println!("{}", report.summary());
        print!("{}", report.render());
        assert!(report.is_saturated(), "the diagnostic did not fire");
        assert!(
            (report.worst - 1.2).abs() <= 1.0e-9,
            "worst |u| = {}, expected 1.2",
            report.worst
        );
        assert_eq!(report.worst_class, "hubbard");
        let row = report
            .classes
            .iter()
            .find(|c| c.class == "hubbard")
            .expect("row");
        assert_eq!(row.saturated, 1, "one of the three slots is past the warn");
        assert!((row.fraction - 1.0 / 3.0).abs() <= 1.0e-12);
        // A zero table is not saturated, and says so.
        let clean = NnParameterShifts::zeros(3, super::super::model::SHELLS_PER_ATOM);
        assert!(!saturation_of(&clean, warn).is_saturated());
    }

    /// The penalty PULLS A SATURATED RUN BACK: from the same start, the same
    /// number of steps ends less saturated with the barrier on than without.
    ///
    /// Run end to end through the training loop rather than on the barrier
    /// alone, because what has to be true is that the barrier's gradient
    /// survives the cotangent assembly and the optimizer — not just that the
    /// function has the right shape.
    #[test]
    fn the_saturation_penalty_pulls_a_saturated_model_back() {
        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 1.4],
                },
            ],
            0,
        )
        .expect("H2");
        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1.0e-10;
        let baseline = calc
            .calculate_with_generated_scf(&molecule, scf.clone())
            .expect("baseline");
        let samples = vec![Sample {
            molecule: molecule.clone(),
            energy: Some(baseline.energy.total()),
            forces: None,
            dipole: None,
            polarizability: None,
            magnetizability: None,
            label: "h2".to_string(),
        }];

        // Drive `hubbard` out onto the plateau by putting a large constant on
        // its readout bias, then train the SAME start twice.
        let saturated_model = || {
            let mut model =
                NnModel::new(super::super::model::Architecture::lite(), 11).expect("model");
            model.covered_elements = vec![1];
            let layout = model.tensor_layout();
            let bias = layout
                .iter()
                .find(|spec| spec.name.ends_with(".hubbard.0.2.bias"))
                .expect("the Hubbard head's output bias");
            let entry = crate::nn::registry::class("hubbard").expect("registered");
            model.parameters[bias.offset] = 1.3 * entry.bound / super::super::bound::INNER_SCALE;
            model
        };

        let options = |penalty: f64| TrainOptions {
            classes: vec!["hubbard".to_string()],
            steps: 6,
            learning_rate: 5.0e-2,
            energy_weight: 1.0,
            saturation_penalty: penalty,
            saturation_warn: 0.9,
            report_every: 0,
            ..TrainOptions::default()
        };

        let mut without = saturated_model();
        let start = saturation_of(&without.predict(&molecule).expect("predict"), 0.9);
        assert!(
            start.is_saturated() && (start.worst - 1.3).abs() <= 1.0e-6,
            "the fixture must START saturated, got worst |u| = {:.4}",
            start.worst
        );
        let plain = train(&calc, &samples, &mut without, &scf, &options(0.0)).expect("train");

        let mut with = saturated_model();
        // A penalty large enough to matter next to a loss of order 1e-8: the
        // barrier is dimensionless and the energy term is Eh^2/atom^2, so the
        // coefficient carries the unit mismatch and has to be scaled to it.
        let barrier = train(&calc, &samples, &mut with, &scf, &options(1.0e-4)).expect("train");

        let plain_worst = plain.last().expect("steps").saturation.worst;
        let barrier_worst = barrier.last().expect("steps").saturation.worst;
        println!(
            "saturation after 6 steps: without the barrier |u| = {plain_worst:.6}, with it \
             {barrier_worst:.6} (started at {:.6}); barrier contribution to the final loss \
             {:.3e}",
            start.worst,
            barrier.last().expect("steps").penalty
        );
        assert!(
            barrier.last().expect("steps").penalty > 0.0,
            "the barrier contributed nothing to the loss, so it cannot have pulled anything"
        );
        assert!(
            barrier_worst < plain_worst,
            "with the barrier the worst |u| is {barrier_worst:.6} and without it \
             {plain_worst:.6}; the penalty did not pull the saturated head back"
        );
        assert!(
            barrier_worst < start.worst,
            "the barrier left the head at |u| = {barrier_worst:.6}, no better than the \
             {:.6} it started at",
            start.worst
        );
    }

    /// A FRESHLY INITIALIZED model leaves the baseline energy alone — exactly.
    ///
    /// The readout's last layer starts at zero, so every raw output is zero, so
    /// every bounded shift is `tanh(0) = 0`, so every parameter lookup returns
    /// its baseline `f64` untouched. "To 1e-12" understates it: the gate is bit
    /// equality, because the bit-parity fixtures compare byte patterns and a
    /// `--nn` path that moved the default surface by one ulp would fail them.
    #[test]
    fn a_fresh_model_reproduces_the_baseline_energy_exactly() {
        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.21, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.37, -1.612, 0.97],
                },
            ],
            0,
        )
        .expect("water");
        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1.0e-12;
        let baseline = calc
            .calculate_with_generated_scf(&molecule, scf.clone())
            .expect("baseline");

        for seed in [0u64, 1, 2026, 999_983] {
            let mut model =
                NnModel::new(super::super::model::Architecture::lite(), seed).expect("model");
            model.covered_elements = vec![1, 8];
            let shifts = model.predict(&molecule).expect("predict");
            assert_eq!(
                shifts.max_abs(),
                0.0,
                "seed {seed}: a fresh model predicted a non-zero raw output"
            );
            let mut with = scf.clone();
            with.nn_shifts = Some(Arc::new(shifts));
            let energy = calc
                .calculate_with_generated_scf(&molecule, with)
                .expect("scf")
                .energy
                .total();
            let difference = (energy - baseline.energy.total()).abs();
            println!(
                "zero-shift identity, seed {seed}: {energy:.15} Eh vs baseline {:.15} Eh \
                 (difference {difference:.3e} Eh)",
                baseline.energy.total()
            );
            assert_eq!(
                energy.to_bits(),
                baseline.energy.total().to_bits(),
                "seed {seed}: a fresh model moved the energy by {difference:.3e} Eh"
            );
        }
    }

    /// The extxyz loader round-trips a two-frame file and REFUSES an
    /// unlabelled frame.
    ///
    /// Silently skipping a frame without any references would shrink the dataset
    /// with no symptom other than slightly different training — the exact kind
    /// of quiet data loss that makes runs irreproducible between people.
    #[test]
    fn the_extxyz_loader_parses_and_refuses_unlabelled_frames() {
        let directory = std::env::temp_dir().join("gxtb_nn_train_extxyz");
        std::fs::create_dir_all(&directory).expect("scratch");
        let good = directory.join("good.xyz");
        std::fs::write(
            &good,
            "3\nenergy=-76.4 pbc=\"F F F\"\nO 0.0 0.0 0.0\nH 0.0 0.76 0.59\nH 0.0 -0.76 0.59\n\
             2\nenergy=-1.17 dipole=\"0.1 0.0 -0.2\"\nH 0.0 0.0 0.0 0.0 0.0 0.01\n\
             H 0.0 0.0 0.74 0.0 0.0 -0.01\n",
        )
        .expect("write");
        let samples = load_extxyz(&good).expect("load");
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].molecule.len(), 3);
        assert!((samples[0].energy.expect("energy") + 76.4).abs() < 1e-12);
        // Optional labels: absent stays None, present parses verbatim (forces
        // are Eh/bohr and must NOT get the Å conversion the positions get).
        assert!(samples[0].forces.is_none() && samples[0].dipole.is_none());
        let forces = samples[1].forces.as_ref().expect("frame 2 carries forces");
        assert!((forces[0][2] - 0.01).abs() < 1e-12 && (forces[1][2] + 0.01).abs() < 1e-12);
        let dipole = samples[1].dipole.expect("frame 2 carries a dipole");
        assert!((dipole[0] - 0.1).abs() < 1e-12 && (dipole[2] + 0.2).abs() < 1e-12);
        // Coordinates were converted to bohr.
        let d = samples[1].molecule.atoms()[1].position[2];
        assert!(
            (d - 0.74 * crate::molecule::BOHR_PER_ANGSTROM).abs() < 1e-12,
            "extxyz coordinates must be read as Angstrom and stored as bohr; got {d}"
        );

        let bad = directory.join("bad.xyz");
        std::fs::write(&bad, "1\nno label here\nH 0.0 0.0 0.0\n").expect("write");
        let error = load_extxyz(&bad).expect_err("unlabelled frame").to_string();
        assert!(
            error.contains("energy="),
            "the refusal must say what is missing: {error}"
        );
        // Half-labelled forces are refused, not half-read: a frame where only
        // some atoms carry force columns is a malformed label, and training on
        // it would silently mix real and missing references.
        let partial = directory.join("partial.xyz");
        std::fs::write(
            &partial,
            "2\nenergy=-1.0\nH 0.0 0.0 0.0 0.0 0.0 0.01\nH 0.0 0.0 0.74\n",
        )
        .expect("write");
        let error = load_extxyz(&partial)
            .expect_err("partial forces")
            .to_string();
        assert!(
            error.contains("all"),
            "partial force labelling must be refused, not half-read: {error}"
        );
        // Zero-force targets have no absolute energy. Never manufacture an
        // energy=0 label merely to pass ingestion.
        let force_only = directory.join("force_only.xyz");
        std::fs::write(
            &force_only,
            "2\ncharge=0 multiplicity=1\nH 0 0 0 0 0 0\nH 0 0 0.74 0 0 0\n",
        )
        .expect("write");
        let frames = load_extxyz(&force_only).expect("force-only frame");
        assert!(frames[0].energy.is_none());
        assert_eq!(frames[0].forces.as_ref().unwrap(), &vec![[0.0; 3]; 2]);
        assert!(frames[0].is_labeled());
        assert!(frames[0].require_energy().is_err());
        let values = SampleValues {
            energy: 123.0,
            gradient: vec![0.3; 6],
            dipole: None,
            polarizability: None,
            magnetizability: None,
        };
        let options = TrainOptions {
            energy_weight: 0.0,
            force_weight: 1.0,
            ..TrainOptions::default()
        };
        let loss = frame_terms(&frames[0], &values, &options).expect("force-only loss");
        assert!((loss.value - 0.09).abs() < 1e-14);
        assert_eq!(loss.dl_de, 0.0);
        let _ = std::fs::remove_file(&force_only);
        let _ = std::fs::remove_file(&partial);
        let _ = std::fs::remove_file(&good);
        let _ = std::fs::remove_file(&bad);
    }

    /// A malformed label is an ERROR, not a silent demotion to "unlabelled".
    ///
    /// `energy=abc` and a bad `dipole="..."` tag used to parse to None — the
    /// energy case then failed with a message claiming the tag was ABSENT,
    /// and the dipole case silently dropped the reference. Both must name the
    /// actual defect.
    #[test]
    fn malformed_labels_are_refused_with_honest_messages() {
        let directory = std::env::temp_dir().join("gxtb_nn_train_extxyz_malformed");
        std::fs::create_dir_all(&directory).expect("scratch");

        let bad_energy = directory.join("bad_energy.xyz");
        std::fs::write(&bad_energy, "1\nenergy=abc\nH 0.0 0.0 0.0\n").expect("write");
        let error = load_extxyz(&bad_energy)
            .expect_err("bad energy")
            .to_string();
        assert!(
            error.contains("bad energy value 'abc'"),
            "the refusal must name the malformed value, not claim the tag is \
             missing: {error}"
        );

        let bad_dipole = directory.join("bad_dipole.xyz");
        std::fs::write(
            &bad_dipole,
            "1\nenergy=-0.5 dipole=\"0.1 oops 0.2\"\nH 0.0 0.0 0.0\n",
        )
        .expect("write");
        let error = load_extxyz(&bad_dipole)
            .expect_err("bad dipole")
            .to_string();
        assert!(
            error.contains("bad dipole component 'oops'"),
            "a malformed dipole tag must be refused, not silently dropped: {error}"
        );

        let short_dipole = directory.join("short_dipole.xyz");
        std::fs::write(
            &short_dipole,
            "1\nenergy=-0.5 dipole=\"0.1 0.2\"\nH 0.0 0.0 0.0\n",
        )
        .expect("write");
        let error = load_extxyz(&short_dipole)
            .expect_err("short dipole")
            .to_string();
        assert!(
            error.contains("exactly 3 components"),
            "a 2-component dipole tag must be refused: {error}"
        );

        let _ = std::fs::remove_file(&bad_energy);
        let _ = std::fs::remove_file(&bad_dipole);
        let _ = std::fs::remove_file(&short_dipole);
    }

    /// AdamW moves parameters against the gradient and decays them.
    #[test]
    fn adamw_checkpoint_resumes_exactly() {
        let options = TrainOptions::default();
        let mut uninterrupted = AdamW::new(2, options.learning_rate, options.weight_decay);
        let mut weights = vec![0.7, -0.2];
        uninterrupted.update(&mut weights, &[0.3, -0.4]);
        uninterrupted.sampler_positions = Some((8, 16));
        let mut metadata = super::super::checkpoint::CheckpointMetadata::default();
        uninterrupted.store(&mut metadata);
        let mut resumed = AdamW::restore(2, &options, &metadata).expect("restore");
        assert_eq!(resumed.sampler_positions, Some((8, 16)));
        let mut restored_weights = weights.clone();
        for gradient in [[-0.1, 0.9], [0.2, 0.1], [0.0, -0.2]] {
            uninterrupted.update(&mut weights, &gradient);
            resumed.update(&mut restored_weights, &gradient);
            assert_eq!(weights, restored_weights);
        }
        assert!(AdamW::restore(3, &options, &metadata).is_err());
        metadata.set("adam.second", "ffffffffffffffff0000000000000000");
        assert!(AdamW::restore(2, &options, &metadata).is_err());
    }

    #[test]
    fn batch_migration_preserves_the_next_stream_window() {
        let mut expected = epoch_batch(64, 8, 2, 7);
        expected.extend(epoch_batch(64, 8, 3, 7));
        assert_eq!(epoch_batch_at(64, 16, 16, 7), expected);
        assert_ne!(epoch_batch_at(64, 16, 16, 7), epoch_batch(64, 16, 2, 7));
        // Reaction stream advances independently at its original batch size.
        let mut expected = epoch_batch(128, 16, 2, 11);
        expected.extend(epoch_batch(128, 16, 3, 11));
        assert_eq!(epoch_batch_at(128, 32, 32, 11), expected);
        let options = TrainOptions::default();
        let optimizer = AdamW::new(1, options.learning_rate, options.weight_decay);
        let mut metadata = super::super::checkpoint::CheckpointMetadata::default();
        optimizer.store(&mut metadata);
        assert_eq!(
            AdamW::restore(1, &options, &metadata)
                .unwrap()
                .sampler_positions,
            None
        );
        metadata.set("sampler.frames", "16");
        assert!(AdamW::restore(1, &options, &metadata).is_err());
        metadata.set("sampler.reactions", "invalid");
        assert!(AdamW::restore(1, &options, &metadata).is_err());
    }

    #[test]
    fn adamw_descends_and_decays() {
        let mut parameters = vec![1.0f64, -1.0];
        let mut optimizer = AdamW::new(2, 0.1, 0.0);
        optimizer.update(&mut parameters, &[1.0, -1.0]);
        assert!(
            parameters[0] < 1.0 && parameters[1] > -1.0,
            "a positive gradient must lower the parameter: {parameters:?}"
        );
        // Pure decay: zero gradient, non-zero weight decay shrinks toward 0.
        let mut decayed = vec![1.0f64];
        let mut decay_optimizer = AdamW::new(1, 0.1, 0.5);
        decay_optimizer.update(&mut decayed, &[0.0]);
        assert!(
            decayed[0] < 1.0 && decayed[0] > 0.0,
            "decoupled decay must shrink the parameter toward zero: {decayed:?}"
        );
    }

    /// A single-molecule overfit: the energy loss must DROP substantially.
    ///
    /// This is the end-to-end gate on the whole training chain — forward,
    /// SCF, energy adjoint, cotangent assembly, backward, optimizer. Any sign
    /// error or dropped term in that chain either stalls the loss or makes it
    /// climb. Trained on ONE class (`increment` — a pure per-atom energy
    /// offset, so the target is exactly representable) to keep the SCF count
    /// small enough for a test.
    /// H₂, not water: the fixture's only job is to exercise the chain, and
    /// each training step costs `2·slots + 1` SCF solves — the smallest
    /// molecule with a bond keeps the whole gate at seconds instead of the
    /// minutes the water version measured (142 s).
    #[test]
    fn a_single_molecule_energy_overfit_reduces_the_loss() {
        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 1.4],
                },
            ],
            0,
        )
        .expect("H2");
        let scf = GeneratedScfOptions::default();
        let baseline = calc
            .calculate_with_generated_scf(&molecule, scf.clone())
            .expect("baseline")
            .energy
            .total();
        // Target: baseline shifted by −1.5 mEh/atom — reachable through the
        // increment class alone.
        let samples = vec![Sample {
            molecule,
            energy: Some(baseline - 3.0e-3),
            forces: None,
            dipole: None,
            polarizability: None,
            magnetizability: None,
            label: "H2".to_string(),
        }];

        let mut model = NnModel::new(tiny_architecture(), 7).expect("model");
        let options = TrainOptions {
            classes: vec!["increment".to_string()],
            steps: 20,
            learning_rate: 0.08,
            weight_decay: 0.0,
            clip_norm: 0.0,
            report_every: 0,
            ..TrainOptions::default()
        };
        let reports = train(&calc, &samples, &mut model, &scf, &options).expect("train");

        let first = reports.first().expect("steps").loss;
        let last = reports.last().expect("steps").loss;
        assert!(
            first > 1.0e-7,
            "the initial loss {first:.3e} is already ~zero; the fixture tests nothing"
        );
        assert!(
            last < first / 5.0,
            "20 steps of single-molecule overfitting only moved the loss {first:.3e} -> \
             {last:.3e}; the training chain is not descending"
        );
    }

    /// `parallel_structures` is an execution knob: two steps over three
    /// frames with the structures converged one at a time and three at a
    /// time give the same losses and the same weights, BIT FOR BIT. The
    /// classes put every route of phase 3 to work — `increment`'s closed
    /// form, the mechanism-A columns of `hubbard` / `h0_selfenergy` and the
    /// density-Jet column of `qvszp_exponent_scale`, the last two on one
    /// shared converged state — and the holdout pass rides the same helper.
    #[test]
    fn the_parallel_step_is_the_serial_step_bit_for_bit() {
        let calc = calculator();
        let atom = |atomic_number: u8, position: [f64; 3]| Atom {
            atomic_number,
            position,
        };
        let molecules = [
            Molecule::new(vec![atom(1, [0.0, 0.0, 0.0]), atom(1, [0.0, 0.0, 1.4])], 0),
            Molecule::new(vec![atom(3, [0.0, 0.0, 0.0]), atom(1, [0.0, 0.0, 3.1])], 0),
            Molecule::new(
                vec![
                    atom(8, [0.0, 0.0, 0.0]),
                    atom(1, [0.0, 1.43, 1.1]),
                    atom(1, [0.0, -1.43, 1.1]),
                ],
                0,
            ),
        ];
        let scf = GeneratedScfOptions::default();
        let samples: Vec<Sample> = molecules
            .into_iter()
            .enumerate()
            .map(|(index, molecule)| {
                let molecule = molecule.expect("molecule");
                let baseline = calc
                    .calculate_with_generated_scf(&molecule, scf.clone())
                    .expect("baseline")
                    .energy
                    .total();
                Sample {
                    molecule,
                    energy: Some(baseline - 1.0e-3 * (index as f64 + 1.0)),
                    forces: None,
                    dipole: None,
                    polarizability: None,
                    magnetizability: None,
                    label: format!("frame{index}"),
                }
            })
            .collect();
        let set = TrainingSet::from_samples("(frames)", samples.clone());
        let holdout = TrainingSet::from_samples("(holdout)", samples[..2].to_vec());
        let run = |parallel_structures: usize| {
            let mut model = NnModel::new(tiny_architecture(), 11).expect("model");
            let options = TrainOptions {
                classes: [
                    "increment",
                    "hubbard",
                    "h0_selfenergy",
                    "qvszp_exponent_scale",
                ]
                .iter()
                .map(|id| id.to_string())
                .collect(),
                steps: 2,
                learning_rate: 0.05,
                report_every: 0,
                parallel_structures,
                ..TrainOptions::default()
            };
            let reports =
                train_on(&calc, &set, Some(&holdout), &mut model, &scf, &options).expect("train");
            (reports, model.parameters)
        };
        let (serial_reports, serial_weights) = run(1);
        let (parallel_reports, parallel_weights) = run(3);
        assert!(
            serial_weights.iter().any(|w| *w != 0.0),
            "the fixture moved nothing"
        );
        for (serial, parallel) in serial_reports.iter().zip(&parallel_reports) {
            assert_eq!(
                serial.loss.to_bits(),
                parallel.loss.to_bits(),
                "step {}",
                serial.step
            );
            let held = |report: &StepReport| report.validation.as_ref().map(|v| v.loss.to_bits());
            assert!(held(serial).is_some(), "the holdout was evaluated");
            assert_eq!(
                held(serial),
                held(parallel),
                "holdout, step {}",
                serial.step
            );
        }
        assert_eq!(serial_weights.len(), parallel_weights.len());
        for (index, (a, b)) in serial_weights.iter().zip(&parallel_weights).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "weight {index}");
        }
    }

    /// The energy-only SCF the loop now uses when no force term is on (no
    /// `3N` derivative families) gives the energy and the analytic
    /// mechanism-A and density-Jet columns of the buffered route, to the
    /// re-convergence of the buffered route's final pass. Bars set before the
    /// first run: energy 1e-10 relative, every adjoint column 1e-7 of the
    /// largest column entry. Water with nonzero shifts on every class.
    #[test]
    fn the_energy_only_route_matches_the_buffered_one() {
        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water");
        let mut model = NnModel::new(tiny_architecture(), 5).expect("model");
        let mut rng = SplitMix64::new(404);
        for slot in model.parameters.iter_mut() {
            *slot = 0.5 * rng.next_symmetric();
        }
        let shifts = model.predict(&molecule).expect("predict");
        assert!(shifts.max_abs() > 1.0e-3, "vacuous shifts");
        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1.0e-11;
        scf.scf.density_tolerance = 1.0e-9;
        scf.scf.residual_tolerance = 1.0e-9;
        scf.nn_shifts = Some(Arc::new(shifts.clone()));
        let columns = |buffers: bool| {
            let mut options = scf.clone();
            options.include_derivative_buffers = buffers;
            let (result, state) = calc
                .calculate_with_generated_state(&molecule, options.clone())
                .expect("scf");
            let analytic = super::super::adjoint_analytic::analytic_energy_gradient_from_state(
                &calc, &molecule, &state, &shifts,
            )
            .expect("analytic");
            let jet = super::super::adjoint_jet::jet_energy_gradient_from_state(
                &calc, &molecule, &options, &state, &shifts,
            )
            .expect("jet");
            (result.energy.total(), analytic, jet)
        };
        let (e_buffered, a_buffered, j_buffered) = columns(true);
        let (e_plain, a_plain, j_plain) = columns(false);
        assert!(
            (e_buffered - e_plain).abs() <= 1.0e-10 * e_buffered.abs(),
            "energy {e_buffered} vs {e_plain}"
        );
        for (label, buffered, plain) in [
            ("analytic", &a_buffered, &a_plain),
            ("jet", &j_buffered, &j_plain),
        ] {
            let mut scale = 0.0f64;
            let mut worst = 0.0f64;
            for id in buffered.class_ids() {
                let (Some(x), Some(y)) = (buffered.raw(id), plain.raw(id)) else {
                    continue;
                };
                for (a, b) in x.iter().zip(y) {
                    scale = scale.max(a.abs());
                    worst = worst.max((a - b).abs());
                }
            }
            assert!(scale > 0.0, "{label}: vacuous");
            assert!(
                worst <= 1.0e-7 * scale,
                "{label}: {worst:.3e} on a scale {scale:.3e}"
            );
        }
    }

    /// Force-loss descent on H₂ through the repulsion exponent.
    ///
    /// The reference forces are the baseline forces with an antisymmetric
    /// offset along the bond — a target the repulsion_alpha class can move
    /// toward, since a scaled repulsion exponent changes the bond force
    /// directly. The gate is descent, not attainment: a sign error in the
    /// force residual, in the FD-over-Δp of the force term, or in the
    /// cotangent chain makes the loss climb instead of fall.
    #[test]
    fn a_force_loss_descends_on_h2() {
        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 1.4],
                },
            ],
            0,
        )
        .expect("H2");
        let scf = GeneratedScfOptions::default();
        let baseline = calc
            .calculate_with_generated_scf(&molecule, scf.clone())
            .expect("baseline");
        let mut forces: Vec<[f64; 3]> = baseline
            .gradient
            .iter()
            .map(|g| [-g[0], -g[1], -g[2]])
            .collect();
        forces[0][2] -= 5.0e-3;
        forces[1][2] += 5.0e-3;
        let samples = vec![Sample {
            molecule,
            energy: Some(baseline.energy.total()),
            forces: Some(forces),
            dipole: None,
            polarizability: None,
            magnetizability: None,
            label: "H2-forces".to_string(),
        }];

        let mut model = NnModel::new(tiny_architecture(), 11).expect("model");
        let options = TrainOptions {
            classes: vec!["repulsion_alpha".to_string()],
            // The identity-scaled head (c = 1e-4) needs the raw output to grow
            // to O(10³) before the parameter moves at the percent level, so
            // this fixture runs hotter and longer than the energy overfit.
            steps: 40,
            learning_rate: 0.3,
            weight_decay: 0.0,
            clip_norm: 0.0,
            energy_weight: 0.0,
            force_weight: 1.0,
            force_target: ForceTarget::FixedShift,
            report_every: 0,
            ..TrainOptions::default()
        };
        let reports = train(&calc, &samples, &mut model, &scf, &options).expect("train");
        let first = reports.first().expect("steps").loss;
        let last = reports.last().expect("steps").loss;
        assert!(
            first > 1.0e-7,
            "the initial force loss {first:.3e} is already ~zero; the fixture tests nothing"
        );
        assert!(
            last < first / 3.0,
            "40 steps of force-loss training only moved the loss {first:.3e} -> {last:.3e}; \
             the force-loss chain is not descending"
        );
    }

    /// The ANALYTIC force-loss column equals the exact finite difference of
    /// the whole loss (design §11 (the analytic force-loss adjoint)'s wiring gate).
    ///
    /// This is the statement that lets the loop swap routes: the analytic
    /// column `(∂L/∂E)(∂E/∂x) + Σ_c (∂L/∂g_c)(∂²E/∂x∂R_c)` must be the same
    /// number the finite difference of the WHOLE weighted loss produces, or the
    /// optimizer is minimizing something different depending on which route it
    /// took. Both terms have to be right AND their cotangents have to be right:
    /// a sign slip in `∂L/∂g` is invisible to the `nn_force_adjoint` gate,
    /// which never sees the loss.
    ///
    /// Deliberately a mixed loss (energy AND force at different weights), so a
    /// missing or duplicated term shows as a factor rather than cancelling.
    #[test]
    fn the_analytic_force_loss_column_matches_the_finite_difference_of_the_loss() {
        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.21, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.37, -1.612, 0.97],
                },
            ],
            0,
        )
        .expect("distorted water");
        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1.0e-13;
        scf.scf.density_tolerance = 1.0e-11;
        let baseline = calc
            .calculate_with_generated_scf(&molecule, scf.clone())
            .expect("baseline");
        let mut forces: Vec<[f64; 3]> = baseline
            .gradient
            .iter()
            .map(|g| [-g[0], -g[1], -g[2]])
            .collect();
        // A reference the model is NOT already at, so `∂L/∂g` is non-zero.
        forces[0][2] -= 4.0e-3;
        forces[1][0] += 2.5e-3;
        let sample = Sample {
            molecule: molecule.clone(),
            energy: Some(baseline.energy.total() - 2.0e-3),
            forces: Some(forces),
            dipole: None,
            polarizability: None,
            magnetizability: None,
            label: "distorted-water-forces".to_string(),
        };
        let options = TrainOptions {
            energy_weight: 1.0,
            force_weight: 0.37,
            force_target: ForceTarget::FixedShift,
            dipole_weight: 0.0,
            ..TrainOptions::default()
        };

        // Both mechanisms in one gate: `hubbard_derivs` rides
        // `adjoint_analytic` + `force_adjoint`, `qvszp_exponent_scale` and
        // `acp_projector_exponent` ride `adjoint_jet` + `force_adjoint_jet`.
        // `cn_covalent_radius` and `eeqbc_chi` are deliberately absent: the
        // geometry CPHF is blind to their shift
        // (`force_adjoint::shift_invisible_to_the_geometry_cphf`), so the
        // analytic route REFUSES at such a point and the loop differences
        // instead — which `the_gradient_routing_follows_the_loss_terms` pins.
        const GATED: &[&str] = &[
            "hubbard_derivs",
            "qvszp_exponent_scale",
            "acp_projector_exponent",
        ];
        let per_atom = crate::parameters::G_XTB_MAX_SHELLS;
        let mut shifts = NnParameterShifts::zeros(molecule.len(), per_atom);
        shifts
            .set("hubbard_derivs", vec![150.0, -85.0, 40.0])
            .expect("set");
        let inner = super::super::bound::INNER_SCALE;
        for (id, slots) in [
            ("qvszp_exponent_scale", vec![0usize, 1, per_atom]),
            ("acp_projector_exponent", vec![0, 1]),
        ] {
            let entry = crate::nn::registry::class(id).expect("registered");
            let raw = shifts.raw_mut(id).expect("slots");
            for (k, slot) in slots.into_iter().enumerate() {
                raw[slot] = (0.3 - 0.1 * k as f64) * entry.bound / inner;
            }
        }
        let values = evaluate_sample(&calc, &sample, &scf, &options, &shifts).expect("evaluate");
        let parts = frame_terms(&sample, &values, &options).expect("loss");
        assert!(
            parts.dl_dgradient.iter().any(|v| v.abs() > 1.0e-6),
            "the force cotangent ∂L/∂g is ~0, so this gate would not see the analytic force-loss adjoint term at all"
        );

        let mut slopes = super::super::adjoint_analytic::analytic_energy_gradient(
            &calc, &molecule, &scf, &shifts,
        )
        .expect("energy adjoint");
        let jet = super::super::adjoint_jet::jet_energy_gradient(&calc, &molecule, &scf, &shifts)
            .expect("Jet energy adjoint");
        for id in super::super::adjoint_jet::JET_ADJOINT_CLASSES {
            if let Some(values) = jet.raw(id) {
                slopes.set(id, values.to_vec()).expect("set");
            }
        }
        let report =
            super::super::force_adjoint::force_adjoint(&calc, &molecule, &scf, &shifts, GATED)
                .expect("force adjoint");
        assert!(report.converged, "CPHF: {:?}", report.warnings);
        println!(
            "the analytic force-loss adjoint loss column: CPHF max residual {:.3e}, charge conservation {:.3e}, W = ½PFP \
             {:.3e}, F_R vs the frozen functional {:.3e}",
            report.max_residual,
            report.charge_conservation_residual,
            report.weighted_density_residual,
            report.fock_geometry_residual
        );

        // The assembled analytic column, exactly as the loop assembles it.
        let mut analytic: Vec<(&str, usize, f64)> = Vec::new();
        for id in GATED {
            let table = report.tables.get(id).expect("class present");
            let values = slopes.raw(id).expect("column");
            for (slot, value) in values.iter().enumerate() {
                let mut total = parts.dl_de * value;
                for (component, second) in table[slot].iter().enumerate() {
                    total += parts.dl_dgradient[component] * second;
                }
                analytic.push((id, slot, total));
            }
        }

        // The exact finite difference of the WHOLE loss, arbitrated by step
        // halving. Each probe is a converged SCF whose gradient is read
        // alongside its energy, so it carries every enabled term.
        let difference = |fraction: f64| -> Vec<f64> {
            let table = adjoint::loss_gradient_with(&shifts, fraction, GATED, |probe| {
                sample_loss(&calc, &sample, &scf, &options, probe)
            })
            .expect("fd");
            GATED
                .iter()
                .flat_map(|id| table.raw(id).expect("class").to_vec())
                .collect()
        };
        // Fractions of the class's own linear range, calibrated the same way
        // `tests/nn_force_adjoint.rs` calibrates its stencil: at 0.2/0.1/0.05
        // the step-halving ratio measures 3.944 — visibly not 4 — and the
        // residual `O(h⁴)` truncation of the `tanh` chain leaves 3.1e-6
        // relative, which would be read as a disagreement. A quarter of that
        // step brings the ratio to 4.00 and the truncation two orders down,
        // while the loss's own round-off floor (~1e-21 against a 1e-10 signal)
        // stays irrelevant.
        let coarse = difference(0.05);
        let medium = difference(0.025);
        let fine = difference(0.0125);

        // NON-VACUITY per class: a class whose whole column is at round-off on
        // this fixture is a class the gate does not exercise.
        for id in GATED {
            let scale = analytic
                .iter()
                .filter(|(class_id, ..)| class_id == id)
                .fold(0.0f64, |acc, (.., v)| acc.max(v.abs()));
            println!(
                "the analytic force-loss adjoint loss column {id:>24}: |dL/dx|max = {scale:.6e}"
            );
            assert!(
                scale > 1.0e-12,
                "class '{id}': the analytic force-loss column is {scale:.3e}; the comparison \
                 would be 0 == 0"
            );
        }
        let mut exercised = 0usize;
        for (index, (id, slot, value)) in analytic.iter().enumerate() {
            let ratio = (coarse[index] - medium[index]) / (medium[index] - fine[index]);
            let richardson = (4.0 * fine[index] - medium[index]) / 3.0;
            let residual = (value - richardson).abs();
            let relative = residual / richardson.abs().max(1.0e-300);
            // A slot the basis does not carry has an exactly-zero column on
            // both routes; its three stencils are noise and a step-halving
            // ratio of them means nothing.
            if *value == 0.0 {
                assert!(
                    richardson.abs() <= 1.0e-12,
                    "class '{id}' slot {slot}: the analytic column is an exact zero but the \
                     difference of the whole loss says {richardson:.6e}"
                );
                continue;
            }
            println!(
                "the analytic force-loss adjoint loss column {id}[{slot}]: analytic {value:+.9e}  FD-of-loss \
                 {richardson:+.9e}  rel {relative:.3e}  abs {residual:.3e}  ratio {ratio:.4}"
            );
            assert!(
                (3.5..=4.5).contains(&ratio),
                "class '{id}' slot {slot}: step-halving ratio {ratio:.4} outside [3.5, 4.5] (D = \
                 {:.9e}/{:.9e}/{:.9e}); the reference is not in its O(h²) regime",
                coarse[index],
                medium[index],
                fine[index]
            );
            assert!(
                relative <= 1.0e-6,
                "class '{id}' slot {slot}: the analytic force-loss column is {value:.12e} and \
                 the finite difference of the whole loss is {richardson:.12e} (relative \
                 {relative:.3e} > 1e-6). The training loop would minimize a different function \
                 depending on which route it took"
            );
            exercised += 1;
        }
        println!(
            "the analytic force-loss adjoint loss column: {exercised} slots gated across {} classes",
            GATED.len()
        );
        assert!(
            exercised >= 8,
            "only {exercised} slots carried a resolvable reference"
        );
    }

    /// Dipole-loss descent on LiH through the on-site H0 levels.
    ///
    /// LiH, not H₂: a homonuclear dipole is pinned to zero by symmetry, so a
    /// dipole loss on it would probe an invariant and gate nothing (the
    /// eeqbc_chi gauge-mode lesson). The class is h0_selfenergy, not
    /// eeqbc_chi, for a sensitivity reason found the empirical way: χ shifts
    /// reach the dipole only through the q-vSZP basis charges (measured
    /// ~0.1% loss movement), while shifting the Li vs H on-site levels drives
    /// the SCF charge transfer — and with it the bond dipole — directly.
    #[test]
    fn a_dipole_loss_descends_on_lih() {
        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 3,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 3.0],
                },
            ],
            0,
        )
        .expect("LiH");
        let scf = GeneratedScfOptions::default();
        let baseline = calc
            .calculate_with_generated_scf(&molecule, scf.clone())
            .expect("baseline");
        let baseline_dipole = baseline
            .dipole
            .expect("LiH is molecular, so it has a length-gauge dipole");
        assert!(
            baseline_dipole[2].abs() > 1.0e-2,
            "the LiH baseline dipole is {:.3e} a.u. — the dipole is not wired \
             through the calculation result, so this fixture cannot gate the \
             dipole loss",
            baseline_dipole[2]
        );
        let mut dipole = baseline_dipole;
        dipole[2] += 2.0e-2;
        let samples = vec![Sample {
            molecule,
            energy: Some(baseline.energy.total()),
            forces: None,
            dipole: Some(dipole),
            polarizability: None,
            magnetizability: None,
            label: "LiH-dipole".to_string(),
        }];

        let mut model = NnModel::new(tiny_architecture(), 13).expect("model");
        let options = TrainOptions {
            classes: vec!["h0_selfenergy".to_string()],
            // Independent three-layer heads amplify updates differently from
            // the legacy summed readout; 0.3 overshoots this fixture.
            // Keep the same threefold loss-reduction requirement at 0.1.
            steps: 40,
            learning_rate: 0.1,
            weight_decay: 0.0,
            clip_norm: 0.0,
            energy_weight: 0.0,
            dipole_weight: 1.0,
            report_every: 0,
            ..TrainOptions::default()
        };
        let reports = train(&calc, &samples, &mut model, &scf, &options).expect("train");
        let first = reports.first().expect("steps").loss;
        let last = reports.last().expect("steps").loss;
        assert!(
            first > 1.0e-7,
            "the initial dipole loss {first:.3e} is already ~zero; the fixture tests nothing"
        );
        assert!(
            last < first / 3.0,
            "40 steps of dipole-loss training only moved the loss {first:.3e} -> {last:.3e}; \
             the dipole-loss chain is not descending"
        );
    }

    /// The split is deterministic in the seed and loses no samples.
    #[test]
    fn the_split_is_deterministic_and_lossless() {
        let make = |n: usize| -> Vec<Sample> {
            (0..n)
                .map(|i| Sample {
                    molecule: Molecule::new(
                        vec![Atom {
                            atomic_number: 1,
                            position: [i as f64, 0.0, 0.0],
                        }],
                        0,
                    )
                    .expect("atom"),
                    energy: Some(i as f64),
                    forces: None,
                    dipole: None,
                    polarizability: None,
                    magnetizability: None,
                    label: format!("s{i}"),
                })
                .collect()
        };
        let (train_a, val_a) = split_samples(make(10), 0.3, 42);
        let (train_b, val_b) = split_samples(make(10), 0.3, 42);
        assert_eq!(val_a.len(), 3);
        assert_eq!(train_a.len(), 7);
        let ids = |set: &[Sample]| -> Vec<String> { set.iter().map(|s| s.label.clone()).collect() };
        assert_eq!(ids(&train_a), ids(&train_b), "same seed, same split");
        assert_eq!(ids(&val_a), ids(&val_b));
        let mut all: Vec<String> = ids(&train_a).into_iter().chain(ids(&val_a)).collect();
        all.sort();
        let mut expected: Vec<String> = (0..10).map(|i| format!("s{i}")).collect();
        expected.sort();
        assert_eq!(all, expected, "every sample lands in exactly one side");
    }

    /// The minibatch sampler visits every index exactly once per epoch, in
    /// batches of the requested size, and is a pure function of the step.
    #[test]
    fn epoch_batches_cover_each_epoch_once_and_are_deterministic() {
        let (pool, batch) = (23usize, 5usize);
        let steps_per_epoch = pool.div_ceil(batch);
        for epoch in 0..3 {
            let mut seen: Vec<usize> = Vec::new();
            let first = epoch * pool / batch;
            let last = ((epoch + 1) * pool).div_ceil(batch);
            for step in first..last {
                let drawn = epoch_batch(pool, batch, step, 7);
                assert_eq!(drawn.len(), batch, "step {step}");
                assert_eq!(drawn, epoch_batch(pool, batch, step, 7), "deterministic");
                seen.extend(drawn);
            }
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(
                seen.len(),
                pool,
                "epoch {epoch} covers the pool ({steps_per_epoch} steps)"
            );
        }
        assert_eq!(epoch_batch(pool, 0, 3, 7), (0..pool).collect::<Vec<_>>());
        assert_eq!(epoch_batch(pool, pool, 3, 7), (0..pool).collect::<Vec<_>>());
    }

    fn atom_sample(z: u8, x: f64, energy: Option<f64>, label: &str) -> Sample {
        Sample {
            molecule: Molecule::new(
                vec![Atom {
                    atomic_number: z,
                    position: [x, 0.0, 0.0],
                }],
                0,
            )
            .expect("atom"),
            energy,
            forces: None,
            dipole: None,
            polarizability: None,
            magnetizability: None,
            label: label.to_string(),
        }
    }

    /// `merge` offsets every reaction's structures and subset; `batch` keeps
    /// exactly the drawn frames and the drawn reactions' structures, remaps
    /// the reactions onto them, and returns the pool/batch scale factors.
    #[test]
    fn merged_sets_batch_their_frames_and_reactions_consistently() {
        let frames = TrainingSet::from_samples(
            "frames",
            (0..4)
                .map(|i| atom_sample(1, i as f64, Some(-0.5), &format!("f{i}")))
                .collect(),
        );
        let reactions = TrainingSet {
            name: "reactions".into(),
            samples: (0..3)
                .map(|i| atom_sample(8, 10.0 + i as f64, None, &format!("s{i}")))
                .collect(),
            subsets: vec![Subset { name: "R".into() }],
            reactions: vec![
                Reaction {
                    label: "r0".into(),
                    subset: 0,
                    terms: vec![(0, 1), (1, -1)],
                    reference: 0.01,
                },
                Reaction {
                    label: "r1".into(),
                    subset: 0,
                    terms: vec![(1, 1), (2, -1)],
                    reference: 0.02,
                },
            ],
            subset_weights: Vec::new(),
        };
        let merged = TrainingSet::merge("m", vec![frames, reactions]).expect("merge");
        assert_eq!(merged.samples.len(), 7);
        assert_eq!(
            merged.reactions[1].terms,
            vec![(5, 1), (6, -1)],
            "offset by the frames"
        );
        let (batch, frame_scale, reaction_scale) = merged.batch(2, 1, 0, 0, 11).expect("batch");
        let labeled = batch.samples.iter().filter(|s| s.is_labeled()).count();
        assert_eq!(labeled, 2, "two frames drawn");
        assert_eq!(batch.reactions.len(), 1);
        assert_eq!(
            batch.samples.len(),
            4,
            "two frames + the drawn reaction's two structures"
        );
        assert_eq!((frame_scale, reaction_scale), (2.0, 2.0));
        let drawn = &batch.reactions[0];
        let original = merged
            .reactions
            .iter()
            .find(|r| r.label == drawn.label)
            .expect("reaction");
        for (&(new, c_new), &(old, c_old)) in drawn.terms.iter().zip(&original.terms) {
            assert_eq!(c_new, c_old);
            assert_eq!(
                batch.samples[new].label, merged.samples[old].label,
                "remapped onto the same structure"
            );
        }
    }

    /// Non-convergence is recognized by the drivers' wording (and nothing
    /// else is), and dropping a structure drops exactly the reactions that
    /// use it, the rest remapped.
    #[test]
    fn unconverged_structures_drop_with_their_reactions() {
        let failure =
            |text: &str| is_convergence_failure(&GxtbError::InvalidInput(text.to_string()));
        assert!(failure(
            "generated restricted SCF did not converge in 500 cycles"
        ));
        assert!(failure(
            "generated unrestricted SCF did not converge in 500 cycles"
        ));
        assert!(failure(
            "generated q-vSZP SCC did not converge in 60 cycles"
        ));
        assert!(failure(
            "the CPHF along the deployed-force path did not converge (residual 1e-3)"
        ));
        assert!(!failure("the frame carries no forces"));
        assert!(!is_convergence_failure(&GxtbError::MissingParameter(
            "x".into()
        )));
        let set = TrainingSet {
            name: "r".into(),
            samples: (0..4)
                .map(|i| atom_sample(1, i as f64, None, &format!("s{i}")))
                .collect(),
            subsets: vec![Subset { name: "R".into() }],
            reactions: vec![
                Reaction {
                    label: "r0".into(),
                    subset: 0,
                    terms: vec![(0, 1), (1, -1)],
                    reference: 0.1,
                },
                Reaction {
                    label: "r1".into(),
                    subset: 0,
                    terms: vec![(2, 1), (3, -1)],
                    reference: 0.2,
                },
            ],
            subset_weights: Vec::new(),
        };
        let reduced = set.without(&[1]);
        assert_eq!(
            reduced
                .samples
                .iter()
                .map(|s| s.label.as_str())
                .collect::<Vec<_>>(),
            ["s0", "s2", "s3"]
        );
        assert_eq!(reduced.reactions.len(), 1);
        assert_eq!(reduced.reactions[0].label, "r1");
        assert_eq!(reduced.reactions[0].terms, vec![(1, 1), (2, -1)]);
    }

    /// A MIXED run (reactions + deployed-force frames) with minibatches: the
    /// batch loss is an unbiased estimate of the full-batch objective. At a
    /// zero learning rate the weights do not move, so over one epoch of
    /// one-frame batches (every reaction each step) the MEAN reported loss IS
    /// the full-batch loss. Bar (set before the run): 1e-10 relative (the
    /// same SCFs, summed in a different order).
    #[test]
    fn minibatch_losses_average_to_the_full_batch_objective() {
        let calculator = calculator();
        // This additional training/evaluation equality check must compare
        // converged SCFs, rather than loose-solver error between legacy routes.
        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1e-13;
        scf.scf.density_tolerance = 1e-11;
        scf.scf.residual_tolerance = 1e-11;
        let water = |shift: f64, label: &str| -> Sample {
            let molecule = Molecule::new(
                vec![
                    Atom {
                        atomic_number: 8,
                        position: [0.0, 0.0, -0.14],
                    },
                    Atom {
                        atomic_number: 1,
                        position: [0.0, 1.49 + shift, 1.13],
                    },
                    Atom {
                        atomic_number: 1,
                        position: [0.0, -1.49, 1.13 - shift],
                    },
                ],
                0,
            )
            .expect("water");
            Sample {
                molecule,
                energy: None,
                forces: Some(vec![
                    [0.0, 0.01, -0.02],
                    [0.0, -0.03, 0.01],
                    [0.0, 0.02, 0.01],
                ]),
                dipole: None,
                polarizability: None,
                magnetizability: None,
                label: label.to_string(),
            }
        };
        let hydrogen = |r: f64, label: &str| Sample {
            molecule: Molecule::new(
                vec![
                    Atom {
                        atomic_number: 1,
                        position: [0.0, 0.0, 0.0],
                    },
                    Atom {
                        atomic_number: 1,
                        position: [0.0, 0.0, r],
                    },
                ],
                0,
            )
            .expect("H2"),
            energy: None,
            forces: None,
            dipole: None,
            polarizability: None,
            magnetizability: None,
            label: label.to_string(),
        };
        let frames =
            TrainingSet::from_samples("frames", vec![water(0.05, "w0"), water(-0.04, "w1")]);
        let reactions = TrainingSet {
            name: "reactions".into(),
            samples: vec![hydrogen(1.40, "h_a"), hydrogen(1.60, "h_b")],
            subsets: vec![Subset { name: "H2".into() }],
            reactions: vec![Reaction {
                label: "stretch".into(),
                subset: 0,
                terms: vec![(1, 1), (0, -1)],
                reference: 0.005,
            }],
            subset_weights: Vec::new(),
        };
        let set = TrainingSet::merge("mixed", vec![frames, reactions]).expect("merge");
        let architecture = Architecture {
            channels: 32,
            readout_hidden: 32,
            ..Architecture::unified()
        };
        let base = NnModel::with_species(architecture, &[1, 8], 5).expect("model");
        let mut model = base.clone();
        let mut rng = SplitMix64::new(9);
        for tensor in model.tensor_layout() {
            if tensor.name.starts_with("readout.") && tensor.name.ends_with(".2.weight") {
                for w in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
                    *w = 0.01 * rng.next_symmetric();
                }
            }
        }
        let options = |batch_frames: usize, steps: usize, averaging: LossAveraging| TrainOptions {
            steps,
            learning_rate: 0.0,
            weight_decay: 0.0,
            clip_norm: 0.0,
            lr_schedule: None,
            energy_weight: 0.0,
            force_weight: 1.0,
            reaction_weight: 1.0,
            loss_averaging: averaging,
            force_loss_scale: if averaging == LossAveraging::ForceEnergyMean {
                0.02
            } else {
                1.0
            },
            reaction_loss_scale: if averaging == LossAveraging::ForceEnergyMean {
                0.01
            } else {
                1.0
            },
            batch_frames,
            batch_reactions: 0,
            report_every: 0,
            eval_every: 0,
            ..TrainOptions::default()
        };
        let run = |batch_frames: usize, steps: usize, averaging: LossAveraging| -> Vec<f64> {
            let mut trained = model.clone();
            train_on(
                &calculator,
                &set,
                Some(&set),
                &mut trained,
                &scf,
                &TrainOptions {
                    eval_every: 1,
                    ..options(batch_frames, steps, averaging)
                },
            )
            .expect("training")
            .iter()
            .map(|report| {
                assert!((report.terms.iter().map(|t| t.share).sum::<f64>() - 1.0).abs() < 1e-12);
                report.loss
            })
            .collect()
        };
        for averaging in [LossAveraging::StructureMean, LossAveraging::ForceEnergyMean] {
            let full = run(0, 1, averaging)[0];
            let evaluated =
                evaluate_set(&calculator, &set, &model, &scf, &options(0, 1, averaging)).unwrap();
            assert!(
                (evaluated.loss - full).abs() <= 1e-10 * full,
                "holdout normalization differs: {averaging:?}"
            );
            let batched = run(1, 2, averaging);
            let mean = batched.iter().sum::<f64>() / batched.len() as f64;
            eprintln!(
                "{averaging:?}: full-batch loss {full:.12e}; one-frame batches {batched:?}, mean {mean:.12e}"
            );
            assert!(full > 0.0 && full.is_finite());
            assert!(
                (batched[0] - batched[1]).abs() > 1e-12 * full,
                "the two batches differ (non-vacuous)"
            );
            assert!((mean - full).abs() <= 1e-10 * full, "{mean:e} vs {full:e}");
        }
    }

    /// Different units, atom counts and population sizes do not choose the
    /// task ratio. Independent finite differences pin both cotangents.
    #[test]
    fn force_energy_task_means_balance_units_counts_and_cotangents() {
        let sample = |atoms: usize| Sample {
            molecule: Molecule::new(
                (0..atoms)
                    .map(|i| Atom {
                        atomic_number: 1,
                        position: [i as f64, 0.0, 0.0],
                    })
                    .collect(),
                0,
            )
            .unwrap(),
            energy: None,
            forces: Some(vec![[2.0; 3]; atoms]),
            dipole: None,
            polarizability: None,
            magnetizability: None,
            label: format!("f{atoms}"),
        };
        let set = TrainingSet {
            name: "balanced".into(),
            samples: vec![sample(2), sample(4)],
            subsets: vec![Subset { name: "E".into() }],
            subset_weights: vec![4.0],
            reactions: (0..5)
                .map(|i| Reaction {
                    label: format!("e{i}"),
                    subset: 0,
                    terms: vec![(0, 1)],
                    reference: -1.5,
                })
                .collect(),
        };
        let options = TrainOptions {
            energy_weight: 0.0,
            force_weight: 1.0,
            reaction_weight: 1.0,
            loss_averaging: LossAveraging::ForceEnergyMean,
            force_loss_scale: 2.0,
            reaction_loss_scale: 3.0,
            ..TrainOptions::default()
        };
        let resolved = options.objective_options(&set).unwrap();
        let values = |s: &Sample| SampleValues {
            energy: 0.0,
            gradient: vec![0.0; 3 * s.molecule.len()],
            dipole: None,
            polarizability: None,
            magnetizability: None,
        };
        let mut force = 0.0;
        for s in &set.samples {
            force +=
                frame_terms(s, &values(s), &resolved).unwrap().value / set.samples.len() as f64;
        }
        let energy: f64 = set
            .reactions
            .iter()
            .map(|r| {
                reaction_terms(r, &[0.0, 0.0], resolved.reaction_weight, &[4.0]).1
                    / set.samples.len() as f64
            })
            .sum();
        assert!((force - 0.5).abs() < 1e-14 && (energy - 0.5).abs() < 1e-14);
        let parts = frame_terms(&set.samples[0], &values(&set.samples[0]), &resolved).unwrap();
        let h = 1e-5;
        let scalar = |g: f64| {
            let mut v = values(&set.samples[0]);
            v.gradient[0] = g;
            frame_terms(&set.samples[0], &v, &resolved).unwrap().value / set.samples.len() as f64
        };
        let fd_force = (scalar(h) - scalar(-h)) / (2.0 * h);
        assert!((fd_force - parts.dl_dgradient[0] / set.samples.len() as f64).abs() < 1e-10);
        let scalar_e = |e: f64| {
            set.reactions
                .iter()
                .map(|r| {
                    reaction_terms(r, &[e, 0.0], resolved.reaction_weight, &[4.0]).1
                        / set.samples.len() as f64
                })
                .sum::<f64>()
        };
        let fd_energy = (scalar_e(h) - scalar_e(-h)) / (2.0 * h);
        let analytic = 5.0 * 2.0 * resolved.reaction_weight * 4.0 * 1.5 / set.samples.len() as f64;
        assert!((fd_energy - analytic).abs() < 1e-10);
        let mut repeated = set.clone();
        repeated.reactions = set.reactions.iter().cycle().take(50).cloned().collect();
        let repeated_options = options.objective_options(&repeated).unwrap();
        let repeated_energy: f64 = repeated
            .reactions
            .iter()
            .map(|r| {
                reaction_terms(r, &[0.0, 0.0], repeated_options.reaction_weight, &[4.0]).1
                    / repeated.samples.len() as f64
            })
            .sum();
        assert!(
            (repeated_energy - energy).abs() < 1e-14,
            "reference count must not choose the task ratio"
        );
        for scale in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-300] {
            assert!(
                TrainOptions {
                    force_loss_scale: scale,
                    ..options.clone()
                }
                .objective_options(&set)
                .is_err()
            );
        }
        assert!(
            TrainOptions {
                loss_averaging: LossAveraging::StructureMean,
                ..options.clone()
            }
            .objective_options(&set)
            .is_err()
        );
        assert!(
            options
                .objective_options(&TrainingSet::from_samples("forces", set.samples))
                .is_err()
        );
    }

    #[test]
    fn optimizer_reset_retains_sampler_and_discards_moments_and_schedule() {
        let options = TrainOptions {
            learning_rate: 0.001,
            ..TrainOptions::default()
        };
        let mut old = AdamW::new(2, options.learning_rate, options.weight_decay);
        old.update(&mut [1.0, -1.0], &[0.1, -0.3]);
        old.sampler_positions = Some((528, 1056));
        old.current_learning_rate = 0.0005;
        old.plateau_best = 0.123;
        old.plateau_bad = 7;
        let mut metadata = super::super::checkpoint::CheckpointMetadata::default();
        old.store(&mut metadata);
        let fresh = AdamW::reset_with_sampler(2, &options, &metadata).unwrap();
        assert_eq!(fresh.sampler_positions, Some((528, 1056)));
        assert_eq!(fresh.step, 0);
        assert_eq!(fresh.first_moment, [0.0, 0.0]);
        assert_eq!(fresh.second_moment, [0.0, 0.0]);
        assert_eq!(fresh.current_learning_rate, options.learning_rate);
        assert_eq!(fresh.plateau_best, f64::INFINITY);
        assert_eq!(fresh.plateau_bad, 0);
        metadata.remove("sampler.reactions");
        assert!(AdamW::reset_with_sampler(2, &options, &metadata).is_err());
    }

    #[test]
    fn training_ema_detects_sustained_stalling_and_respects_cooldown() {
        let settings = TrainEmaOptions {
            span: 4,
            warmup: 4,
            cooldown: 3,
        };
        let plan = PlateauSchedule {
            patience: 2,
            threshold: 0.01,
            stop_at_min_lr: false,
            min_lr: 0.25,
            ..PlateauSchedule::default()
        };
        let mut optimizer = AdamW::new(1, 1.0, 0.0);
        for t in 1..=30 {
            let event = optimizer.train_ema_step(&plan, &settings, 1.0).unwrap();
            if t == 10 {
                assert_eq!(event, PlateauEvent::Reduced { from: 1.0, to: 0.5 });
            } else if t == 16 {
                assert_eq!(
                    event,
                    PlateauEvent::Reduced {
                        from: 0.5,
                        to: 0.25
                    }
                );
            } else {
                assert_eq!(
                    event,
                    PlateauEvent::None,
                    "unexpected event at observation {t}"
                );
            }
        }
        assert_eq!(optimizer.current_learning_rate(), 0.25);
        assert_eq!(optimizer.train_ema.as_ref().unwrap().history.len(), 4);
    }

    #[test]
    fn training_ema_preserves_decreasing_noisy_loss_and_ignores_an_isolated_spike() {
        let settings = TrainEmaOptions {
            span: 7,
            warmup: 7,
            cooldown: 7,
        };
        let plan = PlateauSchedule {
            patience: 12,
            threshold: 0.01,
            ..PlateauSchedule::default()
        };
        let mut optimizer = AdamW::new(1, 0.001, 0.0);
        for t in 0..300 {
            let noise = if t % 2 == 0 { 1.15 } else { 0.85 };
            let loss = (-0.005 * t as f64).exp() * noise * if t == 100 { 50.0 } else { 1.0 };
            assert_eq!(
                optimizer.train_ema_step(&plan, &settings, loss).unwrap(),
                PlateauEvent::None,
                "false reduction at {t}"
            );
        }
        assert_eq!(optimizer.current_learning_rate(), 0.001);
    }

    #[test]
    fn training_ema_resume_reproduces_future_rates_and_adam_updates_exactly() {
        let settings = TrainEmaOptions {
            span: 4,
            warmup: 4,
            cooldown: 3,
        };
        let plan = PlateauSchedule {
            patience: 2,
            threshold: 0.01,
            stop_at_min_lr: false,
            ..PlateauSchedule::default()
        };
        let options = TrainOptions {
            learning_rate: 0.003,
            adam_denominator: AdamDenominator::LogRms,
            lr_monitor: PlateauMonitor::TrainEma(settings.clone()),
            lr_schedule: Some(plan.clone()),
            ..TrainOptions::default()
        };
        for cut in [1, 7, 9, 10, 14] {
            let mut original = AdamW::with_denominator(
                2,
                options.learning_rate,
                options.weight_decay,
                options.adam_denominator,
            );
            let mut weights = [0.1, -0.2];
            for t in 0..cut {
                original.update(&mut weights, &[0.2 + t as f64 * 0.001, -0.1]);
                original.train_ema_step(&plan, &settings, 1.0).unwrap();
            }
            let mut saved = super::super::checkpoint::CheckpointMetadata::default();
            original.store(&mut saved);
            let mut restored = AdamW::restore(2, &options, &saved).unwrap();
            let mut replay = weights;
            for t in cut..40 {
                let g = [0.2 + t as f64 * 0.001, -0.1];
                original.update(&mut weights, &g);
                restored.update(&mut replay, &g);
                let loss = if t < 25 { 1.0 } else { 0.8 };
                assert_eq!(
                    original.train_ema_step(&plan, &settings, loss).unwrap(),
                    restored.train_ema_step(&plan, &settings, loss).unwrap()
                );
                assert_eq!(weights.map(f64::to_bits), replay.map(f64::to_bits));
                assert_eq!(
                    original.current_learning_rate().to_bits(),
                    restored.current_learning_rate().to_bits()
                );
            }
            let mut left = super::super::checkpoint::CheckpointMetadata::default();
            let mut right = super::super::checkpoint::CheckpointMetadata::default();
            original.store(&mut left);
            restored.store(&mut right);
            assert_eq!(left.entries(), right.entries());
        }
    }

    #[test]
    fn training_ema_rejects_corruption_and_schedule_migration_preserves_adam() {
        let options = TrainOptions {
            lr_monitor: PlateauMonitor::TrainEma(TrainEmaOptions::default()),
            ..TrainOptions::default()
        };
        let plan = options.lr_schedule.as_ref().unwrap();
        let settings = match &options.lr_monitor {
            PlateauMonitor::TrainEma(v) => v,
            _ => unreachable!(),
        };
        let mut optimizer = AdamW::new(2, options.learning_rate, options.weight_decay);
        optimizer.update(&mut [0.0, 0.0], &[0.1, -0.3]);
        optimizer.sampler_positions = Some((16, 32));
        optimizer.train_ema_step(plan, settings, 1.0).unwrap();
        for value in [f64::NAN, f64::INFINITY, -1.0] {
            assert!(optimizer.train_ema_step(plan, settings, value).is_err());
        }
        assert_eq!(optimizer.train_ema.as_ref().unwrap().observations, 1);
        let mut saved = super::super::checkpoint::CheckpointMetadata::default();
        optimizer.store(&mut saved);
        for (key, value) in [
            ("plateau.train_ema.value", "NaN"),
            ("plateau.train_ema.history", "00"),
            ("plateau.train_ema.cooldown_left", "31"),
            ("plateau.train_ema.observations", "0"),
        ] {
            let mut corrupt = saved.clone();
            corrupt.set(key, value);
            assert!(
                AdamW::restore(2, &options, &corrupt).is_err(),
                "accepted corrupt {key}"
            );
        }
        assert!(AdamW::restore(2, &TrainOptions::default(), &saved).is_err());
        let moments = (
            optimizer.first_moment.clone(),
            optimizer.second_moment.clone(),
            optimizer.step,
            optimizer.sampler_positions,
            optimizer.current_learning_rate(),
        );
        optimizer.reset_schedule_state();
        assert_eq!(
            (
                optimizer.first_moment.clone(),
                optimizer.second_moment.clone(),
                optimizer.step,
                optimizer.sampler_positions,
                optimizer.current_learning_rate()
            ),
            moments
        );
        assert!(optimizer.train_ema.is_none());
    }

    #[test]
    fn training_ema_observes_steps_between_sparse_holdout_evaluations() {
        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 1.4],
                },
            ],
            0,
        )
        .unwrap();
        let sample = Sample {
            molecule,
            energy: Some(-1.0),
            forces: None,
            dipole: None,
            polarizability: None,
            magnetizability: None,
            label: "ema-loop".into(),
        };
        let set = TrainingSet::from_samples("ema-loop", vec![sample]);
        let options = TrainOptions {
            steps: 5,
            classes: vec!["increment".into()],
            eval_every: 100,
            report_every: 0,
            lr_monitor: PlateauMonitor::TrainEma(TrainEmaOptions::default()),
            ..TrainOptions::default()
        };
        let mut model = NnModel::new(tiny_architecture(), 2026).unwrap();
        let mut optimizer = AdamW::new(
            model.parameter_count(),
            options.learning_rate,
            options.weight_decay,
        );
        let reports = train_on_with_optimizer(
            &calc,
            &set,
            Some(&set),
            &mut model,
            &GeneratedScfOptions::default(),
            &options,
            &mut optimizer,
            &mut |_, _, _| Ok(()),
        )
        .unwrap();
        assert_eq!(
            reports.iter().filter(|r| r.validation.is_some()).count(),
            2,
            "only initial/final scheduled holdouts"
        );
        assert_eq!(
            optimizer.train_ema.as_ref().unwrap().observations,
            5,
            "every complete training update observed"
        );
    }

    #[test]
    fn authenticated_learning_rate_change_retains_adam_history_and_next_update() {
        for denominator in [AdamDenominator::Epsilon, AdamDenominator::LogRms] {
            let old_options = TrainOptions {
                learning_rate: 1e-5,
                adam_denominator: denominator,
                ..TrainOptions::default()
            };
            let mut original = AdamW::with_denominator(
                3,
                old_options.learning_rate,
                old_options.weight_decay,
                denominator,
            );
            let mut parameters = [0.1, -0.3, 0.7];
            for gradient in [
                [0.0, 0.2, 1e-250],
                [0.0, -0.07, -2e-250],
                [0.0, 0.15, 1e-250],
            ] {
                original.update(&mut parameters, &gradient);
            }
            original.sampler_positions = Some((48, 96));
            let mut saved = super::super::checkpoint::CheckpointMetadata::default();
            original.store(&mut saved);
            let mut migrated = AdamW::restore(3, &old_options, &saved).unwrap();
            let history = (
                migrated.first_moment.clone(),
                migrated.second_moment.clone(),
                migrated.step,
                migrated.sampler_positions,
                migrated.denominator,
            );
            for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
                assert!(migrated.migrate_learning_rate(rate).is_err());
                assert_eq!(migrated.learning_rate, 1e-5);
                assert_eq!(migrated.current_learning_rate(), 1e-5);
            }
            assert_eq!(migrated.migrate_learning_rate(5e-4).unwrap(), 1e-5);
            assert_eq!(
                (
                    migrated.first_moment.clone(),
                    migrated.second_moment.clone(),
                    migrated.step,
                    migrated.sampler_positions,
                    migrated.denominator
                ),
                history
            );
            let new_options = TrainOptions {
                learning_rate: 5e-4,
                ..old_options.clone()
            };
            migrated.store(&mut saved);
            assert!(AdamW::restore(3, &old_options, &saved).is_err());
            let mut restored = AdamW::restore(3, &new_options, &saved).unwrap();
            assert_eq!(restored.current_learning_rate(), 5e-4);
            let mut actual = parameters;
            original.learning_rate = 5e-4;
            original.current_learning_rate = 5e-4;
            original.update(&mut parameters, &[0.0, -0.11, 3e-250]);
            restored.update(&mut actual, &[0.0, -0.11, 3e-250]);
            assert_eq!(actual, parameters);
            assert_eq!(restored.step, 4);
            assert_eq!(restored.sampler_positions, Some((48, 96)));
            assert_eq!(restored.migrate_learning_rate(1e-5).unwrap(), 5e-4);
            assert_eq!(restored.step, 4);
            assert_eq!(restored.sampler_positions, Some((48, 96)));
        }
    }

    /// Independent closed-form weighted gradient histories, with no epsilon,
    /// pin the log representation and its bias correction at ordinary scales.
    #[test]
    fn log_rms_adam_matches_independent_history_and_resumes_exactly() {
        let options = TrainOptions {
            learning_rate: 0.003,
            weight_decay: 0.07,
            adam_denominator: AdamDenominator::LogRms,
            ..TrainOptions::default()
        };
        let mut optimizer = AdamW::with_denominator(
            3,
            options.learning_rate,
            options.weight_decay,
            options.adam_denominator,
        );
        let mut actual = [0.3, -0.1, 1.0];
        let mut expected = actual;
        let mut history: Vec<[f64; 3]> = Vec::new();
        for step in 1..=20 {
            let gradient = [
                if step % 4 == 0 {
                    0.0
                } else {
                    0.02 * (step as f64).sin()
                },
                if step == 1 { -0.01 } else { 0.0 },
                0.0,
            ];
            history.push(gradient);
            for i in 0..3 {
                let m: f64 = history
                    .iter()
                    .enumerate()
                    .map(|(k, g)| 0.1 * 0.9_f64.powi((step - 1 - k) as i32) * g[i])
                    .sum();
                let v: f64 = history
                    .iter()
                    .enumerate()
                    .map(|(k, g)| 0.001 * 0.999_f64.powi((step - 1 - k) as i32) * g[i] * g[i])
                    .sum();
                let adaptive = if v == 0.0 {
                    0.0
                } else {
                    m / (1.0 - 0.9_f64.powi(step as i32))
                        / (v / (1.0 - 0.999_f64.powi(step as i32))).sqrt()
                };
                expected[i] -=
                    options.learning_rate * (adaptive + options.weight_decay * expected[i]);
            }
            optimizer.update(&mut actual, &gradient);
            for i in 0..3 {
                assert!(
                    (actual[i] - expected[i]).abs() < 64.0 * f64::EPSILON,
                    "step {step}, coordinate {i}: {} vs {}",
                    actual[i],
                    expected[i]
                );
            }
        }
        let mut metadata = super::super::checkpoint::CheckpointMetadata::default();
        optimizer.store(&mut metadata);
        let mut resumed = AdamW::restore(3, &options, &metadata).unwrap();
        let mut continued = actual;
        optimizer.update(&mut actual, &[0.0, -1e-250, 1e-300]);
        resumed.update(&mut continued, &[0.0, -1e-250, 1e-300]);
        assert_eq!(actual, continued);
        assert_eq!(optimizer.first_moment, resumed.first_moment);
        assert_eq!(optimizer.second_moment, resumed.second_moment);
        assert!(
            AdamW::restore(
                3,
                &TrainOptions {
                    adam_denominator: AdamDenominator::Epsilon,
                    ..options
                },
                &metadata
            )
            .is_err()
        );
    }

    /// The default denominator against the same closed form, at every step:
    /// `m` and `v` are summed anew over the whole history of gradients.
    #[test]
    fn epsilon_adam_matches_independent_history_and_resumes_exactly() {
        for weight_decay in [0.0, 0.07] {
            let options = TrainOptions {
                learning_rate: 0.003,
                weight_decay,
                adam_denominator: AdamDenominator::Epsilon,
                ..TrainOptions::default()
            };
            let mut optimizer = AdamW::with_denominator(
                4,
                options.learning_rate,
                options.weight_decay,
                options.adam_denominator,
            );
            // The last gradient is as small as the epsilon in the denominator.
            let mut actual = [0.3, -0.1, 1.0, 0.2];
            let mut expected = actual;
            let mut history: Vec<[f64; 4]> = Vec::new();
            for step in 1..=20 {
                let wave = (step as f64).sin();
                let gradient = [
                    if step % 4 == 0 { 0.0 } else { 0.02 * wave },
                    if step == 1 { -0.01 } else { 0.0 },
                    0.0,
                    3.0e-8 * wave,
                ];
                history.push(gradient);
                for i in 0..4 {
                    let sum = |beta: f64, power: i32| -> f64 {
                        history
                            .iter()
                            .rev()
                            .enumerate()
                            .map(|(age, g)| (1.0 - beta) * beta.powi(age as i32) * g[i].powi(power))
                            .sum::<f64>()
                            / (1.0 - beta.powi(step))
                    };
                    let direction = sum(0.9, 1) / (sum(0.999, 2).sqrt() + 1.0e-8);
                    expected[i] -= options.learning_rate * (direction + weight_decay * expected[i]);
                }
                optimizer.update(&mut actual, &gradient);
                for i in 0..4 {
                    assert!(
                        (actual[i] - expected[i]).abs() < 1.0e-14,
                        "decay {weight_decay}, step {step}, coordinate {i}: {} vs {}",
                        actual[i],
                        expected[i]
                    );
                }
            }
            let mut metadata = super::super::checkpoint::CheckpointMetadata::default();
            optimizer.store(&mut metadata);
            let mut resumed = AdamW::restore(4, &options, &metadata).unwrap();
            let mut continued = actual;
            for gradient in [[0.0, -0.5, 1e-9, 2.0], [0.1, 0.0, 0.0, -1.0]] {
                optimizer.update(&mut actual, &gradient);
                resumed.update(&mut continued, &gradient);
                assert_eq!(actual, continued);
            }
        }
    }

    /// Include the smallest subnormal and near-MAX finite gradient: a raw
    /// square would underflow/overflow, but the ratio remains finite. Zeros
    /// retain history; all-zero history gives zero adaptive motion plus decay.
    #[test]
    fn log_rms_adam_is_scale_invariant_at_extreme_gradients_and_zero_history() {
        let run = |scale: f64| {
            let mut optimizer = AdamW::with_denominator(2, 0.001, 0.0, AdamDenominator::LogRms);
            let mut parameters = [0.0, 0.0];
            for sign in [1.0, -1.0, 0.0, 1.0, 0.0, 0.0, -1.0] {
                optimizer.update(&mut parameters, &[sign * scale, 0.0]);
                assert!(parameters.iter().all(|x| x.is_finite()));
                assert_eq!(parameters[1], 0.0);
                assert_eq!(optimizer.first_moment[1], 0.0);
                assert_eq!(optimizer.second_moment[1], f64::NEG_INFINITY);
            }
            parameters[0]
        };
        let ordinary = run(1.0);
        assert!(ordinary.abs() > 1e-4);
        for scale in [1e-300, f64::from_bits(1), 1e300, f64::MAX] {
            assert!(
                (run(scale) - ordinary).abs() < 64.0 * f64::EPSILON,
                "scale {scale:e}"
            );
        }
        let mut optimizer = AdamW::with_denominator(1, 0.01, 0.2, AdamDenominator::LogRms);
        let mut p = [2.0];
        optimizer.update(&mut p, &[0.0]);
        assert_eq!(p[0], 2.0 - 0.01 * 0.2 * 2.0);
        let mut metadata = super::super::checkpoint::CheckpointMetadata::default();
        optimizer.store(&mut metadata);
        let options = TrainOptions {
            learning_rate: 0.01,
            weight_decay: 0.2,
            adam_denominator: AdamDenominator::LogRms,
            ..TrainOptions::default()
        };
        let mut restored = AdamW::restore(1, &options, &metadata).unwrap();
        let mut copied = p;
        restored.update(&mut copied, &[f64::from_bits(1)]);
        optimizer.update(&mut p, &[f64::from_bits(1)]);
        assert_eq!(p, copied);
        let mut cancel = AdamW::with_denominator(1, 0.001, 0.0, AdamDenominator::LogRms);
        let mut p = [0.0];
        cancel.update(&mut p, &[1e-300]);
        let before = p[0];
        cancel.update(&mut p, &[-0.9e-300]);
        assert!(
            (p[0] - before).abs() < 2.0 * f64::EPSILON,
            "cancelling history must not create appreciable motion"
        );
        let accumulator = cancel.second_moment[0];
        for _ in 0..1000 {
            cancel.update(&mut p, &[0.0]);
        }
        assert_eq!(
            cancel.second_moment[0], accumulator,
            "zero steps must not accumulate log rounding drift"
        );
    }
}
