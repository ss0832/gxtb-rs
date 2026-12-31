// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Divide-and-conquer spatial partitioning (DC-g-xTB, the divide-and-conquer track).
//!
//! The molecule is covered by overlapping subsystems. Each has a CENTRAL
//! region — the atoms it is responsible for — and a BUFFER of surrounding atoms
//! that are included in its diagonalization but whose density is claimed by
//! their own subsystem. Central regions tile the molecule exactly, so every
//! atom's density comes from exactly one subsystem (hard partitioning) or from
//! a normalized blend (smooth partitioning).
//!
//! # Hard is the default, and smooth carries warnings
//!
//! The reference paper measures two failure modes for smooth partitioning that
//! do not go away with a better implementation:
//!
//! - **interaction energies are biased**, and the bias does NOT cancel between
//!   a complex and its fragments, so a smooth-partitioned binding energy is
//!   wrong in a way a difference cannot fix;
//! - **NVE molecular dynamics breaks down** — energy is injected and the system
//!   comes apart.
//!
//! Both are reported at runtime rather than left in a paper, because a user who
//! turns smoothing on to help an SCF converge has no reason to suspect either.

use crate::error::{GxtbError, Result};
use crate::molecule::Molecule;

/// Ångström → bohr, for the user-facing radii.
pub const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.52917726;

/// How an atom's density is claimed by the subsystems that contain it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PartitionKind {
    /// Exactly one subsystem owns each atom. DEFAULT.
    Hard,
    /// Becke-style smooth weights with stiffness `k` (higher = sharper).
    Becke { stiffness: usize },
    /// Error-function weights of width `sigma` (bohr).
    Erf { sigma: f64 },
}

impl PartitionKind {
    /// Whether this kind carries the paper's applicability warnings.
    pub fn is_smooth(&self) -> bool {
        !matches!(self, PartitionKind::Hard)
    }
}

/// Partitioning controls.
#[derive(Clone, Debug)]
pub struct PartitionOptions {
    /// Central-region radius (bohr). The paper's calibrated default is 7 Å.
    pub central_radius: f64,
    /// Buffer thickness beyond the central region (bohr). Default 5 Å.
    pub buffer_radius: f64,
    /// How atoms' densities are claimed (hard or smooth).
    pub kind: PartitionKind,
}

impl Default for PartitionOptions {
    fn default() -> Self {
        Self {
            central_radius: 7.0 * ANGSTROM_TO_BOHR,
            buffer_radius: 5.0 * ANGSTROM_TO_BOHR,
            kind: PartitionKind::Hard,
        }
    }
}

impl PartitionOptions {
    /// The paper's conservative preset: a thicker buffer.
    pub fn conservative() -> Self {
        Self {
            central_radius: 7.0 * ANGSTROM_TO_BOHR,
            buffer_radius: 6.0 * ANGSTROM_TO_BOHR,
            kind: PartitionKind::Hard,
        }
    }

    /// The paper's delocalized preset: smooth weights, a larger central region,
    /// and (at the caller) a high electronic temperature.
    pub fn delocalized() -> Self {
        Self {
            central_radius: 8.0 * ANGSTROM_TO_BOHR,
            buffer_radius: 5.0 * ANGSTROM_TO_BOHR,
            kind: PartitionKind::Becke { stiffness: 3 },
        }
    }
}

/// One subsystem: its central atoms, its buffer atoms, and the per-atom weight
/// with which it claims density.
#[derive(Clone, Debug)]
pub struct Subsystem {
    /// Atoms this subsystem is RESPONSIBLE for (the central region).
    pub central: Vec<usize>,
    /// All atoms in the diagonalization: central ∪ buffer, ascending.
    pub atoms: Vec<usize>,
    /// `weight[i]` for `atoms[i]`: how much of that atom's density this
    /// subsystem contributes. Zero on buffer atoms under hard partitioning.
    pub weights: Vec<f64>,
}

impl Subsystem {
    /// Number of atoms in the diagonalization (central plus buffer).
    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    /// Whether the subsystem contains no atoms at all.
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }
}

/// The full partitioning.
#[derive(Clone, Debug)]
pub struct Partition {
    /// The overlapping subsystems whose central regions tile the molecule.
    pub subsystems: Vec<Subsystem>,
    /// Diagnostics worth surfacing to the user; see [`Partition::warnings`].
    warnings: Vec<String>,
}

impl Partition {
    /// Applicability warnings gathered while building (empty for hard
    /// partitioning).
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Total weight each atom receives across all subsystems.
    ///
    /// Must be 1 for every atom — that is what makes the pieces add up to one
    /// molecule. It is checked rather than assumed because the smooth
    /// normalization sum runs only over the subsystems that CONTAIN the atom,
    /// so the buffer radius doubles as a truncation radius for the weights: an
    /// atom whose significant weight lies in a subsystem that does not reach it
    /// loses that weight silently, and the energy drifts with `buffer_radius`
    /// for no visible reason.
    pub fn weight_sums(&self, natoms: usize) -> Vec<f64> {
        let mut sums = vec![0.0f64; natoms];
        for subsystem in &self.subsystems {
            for (index, &atom) in subsystem.atoms.iter().enumerate() {
                sums[atom] += subsystem.weights[index];
            }
        }
        sums
    }
}

/// The distance the partition sees: Cartesian for a molecule, the
/// MINIMUM-IMAGE distance on a periodic cell (the periodic torus partition: the torus partitioning —
/// a central region and its buffer are sets of home-cell atoms, and an
/// atom belongs to a region by its nearest image, exactly as the folded Γ
/// Fock couples it).
fn distance(molecule: &Molecule, i: usize, j: usize) -> f64 {
    let a = molecule.atoms()[i].position;
    let b = molecule.atoms()[j].position;
    let displacement = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    match molecule.cell() {
        Some(cell) => cell.minimum_image_distance(displacement),
        None => {
            (displacement[0].powi(2) + displacement[1].powi(2) + displacement[2].powi(2)).sqrt()
        }
    }
}

/// A subsystem and its translated copy are separated when the shortest
/// nonzero periodic translation reaches the subsystem diameter. A single
/// subsystem covers the folded cell and needs no separation test.
fn check_periodic_image_separation(
    molecule: &Molecule,
    options: &PartitionOptions,
    subsystems: usize,
) -> Result<()> {
    let Some(cell) = molecule.cell() else {
        return Ok(());
    };
    if subsystems <= 1 {
        return Ok(());
    }
    use crate::periodic::lattice::norm3;
    use crate::periodic::neighbors::lattice_translations_iter;

    let needed = 2.0 * (options.central_radius + options.buffer_radius);
    let mut conflict = cell.periodicity().periodic_axes().into_iter()
        .map(|axis| norm3(cell.vectors()[axis]))
        .find(|&distance| distance < needed);
    if conflict.is_none() {
        conflict = lattice_translations_iter(cell, needed, 0.0)?
            .filter(|image| !image.is_home())
            .map(|image| norm3(image.translation))
            .find(|&distance| distance < needed);
    }
    if let Some(distance) = conflict {
        return Err(GxtbError::InvalidInput(format!(
            "DC on a periodic cell: a lattice translation of {distance:.2} bohr is shorter \
             than the subsystem extent 2·(central + buffer) = {needed:.2} bohr, so a buffer \
             could overlap its own periodic image; use a larger supercell or smaller radii"
        )));
    }
    Ok(())
}

/// Becke's iterated switching polynomial, `k` times.
fn becke_switch(mu: f64, stiffness: usize) -> f64 {
    let mut value = mu;
    for _ in 0..stiffness.max(1) {
        value = 1.5 * value - 0.5 * value * value * value;
    }
    0.5 * (1.0 - value)
}

/// Build the partitioning by clustering atoms into central regions of radius
/// `central_radius`, then adding a buffer.
///
/// Seeds are chosen greedily: the atom furthest from every existing centre
/// starts a new region. That is deterministic (no randomness, no dependence on
/// input order beyond the tie-break) and gives roughly equal-sized regions,
/// which matters because the cost is cubic in the largest subsystem.
pub fn partition(molecule: &Molecule, options: &PartitionOptions) -> Result<Partition> {
    let natoms = molecule.len();
    if natoms == 0 {
        return Err(GxtbError::InvalidInput(
            "divide-and-conquer partitioning: no atoms".to_string(),
        ));
    }
    if !(options.central_radius > 0.0) || !(options.buffer_radius >= 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "DC radii must be positive (central {} bohr, buffer {} bohr)",
            options.central_radius, options.buffer_radius
        )));
    }

    // --- seeds: greedy farthest-point ------------------------------------
    let mut seeds: Vec<usize> = vec![0];
    loop {
        let mut best_atom = None;
        let mut best_distance = 0.0f64;
        for atom in 0..natoms {
            let nearest = seeds
                .iter()
                .map(|&seed| distance(molecule, atom, seed))
                .fold(f64::INFINITY, f64::min);
            if nearest > best_distance {
                best_distance = nearest;
                best_atom = Some(atom);
            }
        }
        match best_atom {
            Some(atom) if best_distance > options.central_radius => seeds.push(atom),
            _ => break,
        }
    }

    // --- central assignment ----------------------------------------------
    // Every atom joins the region of its NEAREST seed, so central regions tile
    // the molecule exactly and no atom is unclaimed.
    let mut central: Vec<Vec<usize>> = vec![Vec::new(); seeds.len()];
    for atom in 0..natoms {
        let (best, _) = seeds
            .iter()
            .enumerate()
            .map(|(index, &seed)| (index, distance(molecule, atom, seed)))
            .fold((0usize, f64::INFINITY), |best, candidate| {
                if candidate.1 < best.1 {
                    candidate
                } else {
                    best
                }
            });
        central[best].push(atom);
    }
    central.retain(|region| !region.is_empty());

    // --- buffers ----------------------------------------------------------
    let mut subsystems = Vec::with_capacity(central.len());
    for region in &central {
        let mut atoms: Vec<usize> = (0..natoms)
            .filter(|&atom| {
                region.contains(&atom)
                    || region
                        .iter()
                        .any(|&centre| distance(molecule, atom, centre) <= options.buffer_radius)
            })
            .collect();
        atoms.sort_unstable();
        subsystems.push(Subsystem {
            central: region.clone(),
            atoms,
            weights: Vec::new(),
        });
    }

    check_periodic_image_separation(molecule, options, subsystems.len())?;

    // --- weights ----------------------------------------------------------
    let mut warnings = Vec::new();
    match options.kind {
        PartitionKind::Hard => {
            for subsystem in subsystems.iter_mut() {
                subsystem.weights = subsystem
                    .atoms
                    .iter()
                    .map(|atom| {
                        if subsystem.central.contains(atom) {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
            }
        }
        PartitionKind::Becke { .. } | PartitionKind::Erf { .. } => {
            // Unnormalized cell function for atom `a` in subsystem `s`, from
            // the distance to `s`'s nearest central atom relative to every
            // other subsystem's.
            let nearest_central = |subsystem: &Subsystem, atom: usize| -> f64 {
                subsystem
                    .central
                    .iter()
                    .map(|&centre| distance(molecule, atom, centre))
                    .fold(f64::INFINITY, f64::min)
            };
            let raw: Vec<Vec<f64>> = subsystems
                .iter()
                .map(|subsystem| {
                    subsystem
                        .atoms
                        .iter()
                        .map(|&atom| {
                            let own = nearest_central(subsystem, atom);
                            let best_other = subsystems
                                .iter()
                                .filter(|other| !std::ptr::eq(*other, subsystem))
                                .map(|other| nearest_central(other, atom))
                                .fold(f64::INFINITY, f64::min);
                            if !best_other.is_finite() {
                                return 1.0;
                            }
                            let denominator = own + best_other;
                            if denominator <= 0.0 {
                                return 1.0;
                            }
                            let mu = (own - best_other) / denominator;
                            match options.kind {
                                PartitionKind::Becke { stiffness } => becke_switch(mu, stiffness),
                                PartitionKind::Erf { sigma } => {
                                    let width = (sigma / denominator).max(1.0e-12);
                                    0.5 * (1.0 - erf(mu / width))
                                }
                                PartitionKind::Hard => unreachable!(),
                            }
                        })
                        .collect()
                })
                .collect();

            // Normalize per atom over the subsystems that CONTAIN it.
            let mut totals = vec![0.0f64; natoms];
            for (subsystem, weights) in subsystems.iter().zip(raw.iter()) {
                for (index, &atom) in subsystem.atoms.iter().enumerate() {
                    totals[atom] += weights[index];
                }
            }
            for (subsystem, weights) in subsystems.iter_mut().zip(raw.iter()) {
                subsystem.weights = subsystem
                    .atoms
                    .iter()
                    .enumerate()
                    .map(|(index, &atom)| {
                        if totals[atom] > 0.0 {
                            weights[index] / totals[atom]
                        } else {
                            0.0
                        }
                    })
                    .collect();
            }

            warnings.push(
                "SMOOTH partitioning is selected. The reference work measures two failure \
                 modes that a better implementation does not remove: interaction energies \
                 carry an over-binding bias that does NOT cancel between a complex and its \
                 fragments, and NVE molecular dynamics injects energy until the system comes \
                 apart. Use it only to stabilize the SCF of a delocalized small-gap system; \
                 hard partitioning is the default for everything else."
                    .to_string(),
            );
        }
    }

    let partition = Partition {
        subsystems,
        warnings,
    };

    // --- diagnostics -------------------------------------------------------
    let sums = partition.weight_sums(natoms);
    let mut worst = 0.0f64;
    for (atom, &sum) in sums.iter().enumerate() {
        let deviation = (sum - 1.0).abs();
        if deviation > worst {
            worst = deviation;
        }
        if deviation > 1.0e-8 {
            return Err(GxtbError::InvalidInput(format!(
                "DC partitioning: atom {atom} receives total weight {sum}, not 1. For smooth \
                 partitioning this means the normalization sum is TRUNCATED — the buffer \
                 radius also bounds which subsystems can claim an atom, so weight that \
                 belongs to a subsystem not reaching this atom is silently lost. Increase \
                 --dc-buf."
            )));
        }
    }
    Ok(partition)
}

/// The error function. The Abramowitz–Stegun 7.1.26 rational fit used before
/// v0.6.0 (|error| < 1.5e-7) is replaced by the crate's full-precision `erf`:
/// the exact DC gradient differentiates the weight in closed form
/// (`2/√π e^{−x²}`), which is the derivative of the true function and not of
/// a fit, so the energy has to use the true function too.
fn erf(x: f64) -> f64 {
    crate::formula::special::erf(x)
}

/// The derivative of one subsystem weight `w^α_A`: a sparse Cartesian
/// gradient over the atoms it depends on, and its affine-strain derivative
/// `∂w/∂ε_ab` (the same `x → (1+ε)x` convention as the stress).
#[derive(Clone, Debug, Default)]
pub(crate) struct WeightGradient {
    /// `(atom, ∂w/∂R_atom)`.
    pub(crate) atoms: Vec<(usize, [f64; 3])>,
    /// `∂w/∂ε_ab`.
    pub(crate) strain: [[f64; 3]; 3],
}

impl WeightGradient {
    fn add_distance(&mut self, molecule: &Molecule, a: usize, c: usize, coefficient: f64) {
        if a == c || coefficient == 0.0 {
            return;
        }
        let pa = molecule.atoms()[a].position;
        let pc = molecule.atoms()[c].position;
        let raw = [pa[0] - pc[0], pa[1] - pc[1], pa[2] - pc[2]];
        let v = match molecule.cell() {
            Some(cell) => cell.minimum_image_displacement(raw),
            None => raw,
        };
        let d = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if d == 0.0 {
            return;
        }
        let unit = [v[0] / d, v[1] / d, v[2] / d];
        self.atoms.push((a, std::array::from_fn(|k| coefficient * unit[k])));
        self.atoms.push((c, std::array::from_fn(|k| -coefficient * unit[k])));
        for x in 0..3 {
            for y in 0..3 {
                self.strain[x][y] += coefficient * v[x] * v[y] / d;
            }
        }
    }

    fn add_scaled(&mut self, other: &WeightGradient, scale: f64) {
        for &(atom, g) in &other.atoms {
            self.atoms.push((atom, std::array::from_fn(|k| scale * g[k])));
        }
        for x in 0..3 {
            for y in 0..3 {
                self.strain[x][y] += scale * other.strain[x][y];
            }
        }
    }
}

/// `∂w^α_A` for every subsystem `α` and member `A` of a SMOOTH partition, in
/// the order of `subsystem.atoms`. Hard partitions return all zeros (their
/// weights are locally constant). The subsystem membership and the argmin
/// central atoms are held at the reference geometry: the weight is smooth
/// wherever they do not switch, which is where a derivative exists at all.
pub(crate) fn weight_gradients(
    molecule: &Molecule,
    options: &PartitionOptions,
    partition: &Partition,
) -> Vec<Vec<WeightGradient>> {
    let subsystems = &partition.subsystems;
    let empty = || {
        subsystems
            .iter()
            .map(|s| vec![WeightGradient::default(); s.atoms.len()])
            .collect::<Vec<_>>()
    };
    if matches!(options.kind, PartitionKind::Hard) {
        return empty();
    }
    // nearest central atom of a subsystem: (distance, atom)
    let nearest = |subsystem: &Subsystem, atom: usize| -> (f64, usize) {
        subsystem
            .central
            .iter()
            .map(|&c| (distance(molecule, atom, c), c))
            .fold((f64::INFINITY, usize::MAX), |a, b| if b.0 < a.0 { b } else { a })
    };
    // raw r^α_A and its gradient
    let raw: Vec<Vec<(f64, WeightGradient)>> = subsystems
        .iter()
        .enumerate()
        .map(|(index, subsystem)| {
            subsystem
                .atoms
                .iter()
                .map(|&atom| {
                    let (own, own_atom) = nearest(subsystem, atom);
                    let (best_other, other_atom) = subsystems
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != index)
                        .map(|(_, other)| nearest(other, atom))
                        .fold((f64::INFINITY, usize::MAX), |a, b| if b.0 < a.0 { b } else { a });
                    let mut gradient = WeightGradient::default();
                    if !best_other.is_finite() {
                        return (1.0, gradient);
                    }
                    let denominator = own + best_other;
                    if denominator <= 0.0 {
                        return (1.0, gradient);
                    }
                    let mu = (own - best_other) / denominator;
                    let dmu_down = 2.0 * best_other / (denominator * denominator);
                    let dmu_db = -2.0 * own / (denominator * denominator);
                    let (value, dr_down, dr_db) = match options.kind {
                        PartitionKind::Becke { stiffness } => {
                            let mut v = mu;
                            let mut dv = 1.0;
                            for _ in 0..stiffness.max(1) {
                                dv *= 1.5 - 1.5 * v * v;
                                v = 1.5 * v - 0.5 * v * v * v;
                            }
                            (0.5 * (1.0 - v), -0.5 * dv * dmu_down, -0.5 * dv * dmu_db)
                        }
                        PartitionKind::Erf { sigma } => {
                            let width = sigma / denominator;
                            if width <= 1.0e-12 {
                                let w = (sigma / denominator).max(1.0e-12);
                                (0.5 * (1.0 - erf(mu / w)), 0.0, 0.0)
                            } else {
                                // mu / width = (own − best_other) / sigma.
                                let arg = (own - best_other) / sigma;
                                let slope = -(-arg * arg).exp()
                                    / (crate::formula::special::SQRT_PI * sigma);
                                (0.5 * (1.0 - erf(mu / width)), slope, -slope)
                            }
                        }
                        PartitionKind::Hard => unreachable!(),
                    };
                    gradient.add_distance(molecule, atom, own_atom, dr_down);
                    gradient.add_distance(molecule, atom, other_atom, dr_db);
                    (value, gradient)
                })
                .collect()
        })
        .collect();
    let natoms = molecule.len();
    let mut totals = vec![0.0f64; natoms];
    let mut total_gradients = vec![WeightGradient::default(); natoms];
    for (subsystem, row) in subsystems.iter().zip(raw.iter()) {
        for (index, &atom) in subsystem.atoms.iter().enumerate() {
            totals[atom] += row[index].0;
            total_gradients[atom].add_scaled(&row[index].1, 1.0);
        }
    }
    subsystems
        .iter()
        .zip(raw.iter())
        .map(|(subsystem, row)| {
            subsystem
                .atoms
                .iter()
                .enumerate()
                .map(|(index, &atom)| {
                    let mut g = WeightGradient::default();
                    let total = totals[atom];
                    if total > 0.0 {
                        g.add_scaled(&row[index].1, 1.0 / total);
                        g.add_scaled(&total_gradients[atom], -row[index].0 / (total * total));
                    }
                    g
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;

    fn chain(count: usize, spacing: f64) -> Molecule {
        Molecule::new(
            (0..count)
                .map(|index| Atom {
                    atomic_number: 1,
                    position: [index as f64 * spacing, 0.0, 0.0],
                })
                .collect(),
            0,
        )
        .expect("chain")
    }

    /// Central regions must TILE the molecule: every atom in exactly one.
    ///
    /// An atom in none loses its density entirely; an atom in two has it
    /// counted twice. Either shows up as an energy that looks plausible.
    #[test]
    fn central_regions_tile_the_molecule() {
        let molecule = chain(40, 2.0);
        let partition = partition(&molecule, &PartitionOptions::default()).expect("partition");
        let mut seen = vec![0usize; molecule.len()];
        for subsystem in &partition.subsystems {
            for &atom in &subsystem.central {
                seen[atom] += 1;
            }
        }
        for (atom, &count) in seen.iter().enumerate() {
            assert_eq!(count, 1, "atom {atom} is in {count} central regions, not 1");
        }
    }

    /// Buffers must actually surround the central region.
    #[test]
    fn buffers_extend_beyond_the_central_region() {
        let molecule = chain(60, 2.0);
        let mut options = PartitionOptions::default();
        options.central_radius = 8.0;
        options.buffer_radius = 8.0;
        let partition = partition(&molecule, &options).expect("partition");
        assert!(
            partition.subsystems.len() > 1,
            "the fixture must actually be partitioned, got {} subsystem(s)",
            partition.subsystems.len()
        );
        for subsystem in &partition.subsystems {
            for &atom in &subsystem.central {
                assert!(
                    subsystem.atoms.contains(&atom),
                    "a central atom must be in the diagonalization"
                );
            }
            assert!(
                subsystem.atoms.len() > subsystem.central.len(),
                "subsystem has no buffer at all: {} atoms, {} central",
                subsystem.atoms.len(),
                subsystem.central.len()
            );
        }
    }

    /// PARTITION OF UNITY, hard and smooth. This is the invariant that makes
    /// the subsystem densities add up to one molecule.
    #[test]
    fn weights_sum_to_one_per_atom() {
        let molecule = chain(50, 2.0);
        for kind in [
            PartitionKind::Hard,
            PartitionKind::Becke { stiffness: 3 },
            PartitionKind::Erf { sigma: 1.5 },
        ] {
            let mut options = PartitionOptions::default();
            options.central_radius = 8.0;
            options.buffer_radius = 12.0;
            options.kind = kind;
            let partition = partition(&molecule, &options).expect("partition");
            for (atom, &sum) in partition.weight_sums(molecule.len()).iter().enumerate() {
                assert!(
                    (sum - 1.0).abs() < 1.0e-14,
                    "{kind:?}: atom {atom} weight sum {sum}"
                );
            }
        }
    }

    /// A molecule smaller than one central region must give exactly ONE
    /// subsystem containing everything — the single-subsystem limit the
    /// identity gates rely on.
    #[test]
    fn a_small_molecule_is_a_single_subsystem() {
        let molecule = chain(4, 2.0);
        let partition = partition(&molecule, &PartitionOptions::default()).expect("partition");
        assert_eq!(partition.subsystems.len(), 1);
        assert_eq!(partition.subsystems[0].atoms.len(), molecule.len());
        assert_eq!(partition.subsystems[0].central.len(), molecule.len());
        assert!(partition.subsystems[0].weights.iter().all(|&w| w == 1.0));
    }

    /// Smooth partitioning must WARN, every time.
    #[test]
    fn smooth_partitioning_carries_the_applicability_warning() {
        let molecule = chain(50, 2.0);
        let mut options = PartitionOptions::default();
        options.central_radius = 8.0;
        options.buffer_radius = 12.0;
        options.kind = PartitionKind::Becke { stiffness: 3 };
        let partition = partition(&molecule, &options).expect("partition");
        assert_eq!(partition.warnings().len(), 1);
        let warning = &partition.warnings()[0];
        for required in [
            "interaction energies",
            "NVE",
            "hard partitioning is the default",
        ] {
            assert!(warning.contains(required), "warning omits {required:?}");
        }

        let hard = partition_with_kind(&molecule, PartitionKind::Hard);
        assert!(
            hard.warnings().is_empty(),
            "hard partitioning must not warn"
        );
    }

    fn partition_with_kind(molecule: &Molecule, kind: PartitionKind) -> Partition {
        let mut options = PartitionOptions::default();
        options.central_radius = 8.0;
        options.buffer_radius = 12.0;
        options.kind = kind;
        partition(molecule, &options).expect("partition")
    }

    /// Becke weights must approach hard partitioning as the stiffness grows —
    /// the WEIGHT MATRIX is compared, not an energy, because that is the thing
    /// that actually converges and an energy comparison would also fold in the
    /// SCF's own tolerance.
    #[test]
    fn becke_weights_approach_the_hard_limit_with_stiffness() {
        let molecule = chain(50, 2.0);
        let hard = partition_with_kind(&molecule, PartitionKind::Hard);
        let mut previous = f64::INFINITY;
        for stiffness in [1usize, 3, 6, 10] {
            let smooth = partition_with_kind(&molecule, PartitionKind::Becke { stiffness });
            let mut worst = 0.0f64;
            for (hard_subsystem, smooth_subsystem) in
                hard.subsystems.iter().zip(smooth.subsystems.iter())
            {
                for (index, _) in hard_subsystem.atoms.iter().enumerate() {
                    worst = worst.max(
                        (hard_subsystem.weights[index] - smooth_subsystem.weights[index]).abs(),
                    );
                }
            }
            assert!(
                worst <= previous + 1.0e-12,
                "stiffness {stiffness}: weight difference {worst} did not decrease from \
                 {previous}"
            );
            previous = worst;
        }
        assert!(
            previous < 0.05,
            "at high stiffness the Becke weights should be close to hard: {previous}"
        );
    }
}

/// Parse a `becke:K` / `erf:SIGMA_ANGSTROM` smoothing spec into a
/// [`PartitionKind`] (the CLI's `--dc-smooth`, and the `smooth=` keyword of
/// the Python/ASE surfaces — one parser, so the three cannot disagree about
/// what `erf:0.5` means).
///
/// `sigma` is given in ANGSTROM and stored in bohr, exactly as the radii are.
pub fn parse_partition_kind(spec: &str) -> Result<PartitionKind> {
    let (kind, value) = spec.split_once(':').ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "the divide-and-conquer smoothing spec '{spec}' must be 'becke:K' or 'erf:SIGMA' \n\
             (sigma in Angstrom); it is the CLI's --dc-smooth and the smooth= keyword of the \n\
             Python/ASE surfaces"
        ))
    })?;
    match kind {
        "becke" => {
            let stiffness: usize = value.parse().map_err(|_| {
                GxtbError::InvalidInput(format!(
                    "the smoothing spec 'becke:K' needs an integer iteration count, got '{value}' \n\
                     (--dc-smooth on the CLI, smooth= on the Python/ASE surfaces)"
                ))
            })?;
            Ok(PartitionKind::Becke { stiffness })
        }
        "erf" => {
            let sigma: f64 = value.parse().map_err(|_| {
                GxtbError::InvalidInput(format!(
                    "the smoothing spec 'erf:SIGMA' needs a width in Angstrom, got '{value}' \n\
                     (--dc-smooth on the CLI, smooth= on the Python/ASE surfaces)"
                ))
            })?;
            Ok(PartitionKind::Erf {
                sigma: sigma * ANGSTROM_TO_BOHR,
            })
        }
        other => Err(GxtbError::InvalidInput(format!(
            "unknown smoothing kind '{other}'; expected 'becke' or 'erf' (--dc-smooth on the \n\
             CLI, smooth= on the Python/ASE surfaces)"
        ))),
    }
}

#[cfg(test)]
mod weight_gradient_tests {
    use super::*;
    use crate::molecule::Atom;

    #[test]
    fn smooth_weight_gradients_match_finite_differences() {
        let mut atoms = Vec::new();
        // Irregular spacing: an evenly spaced chain puts each oxygen at EXACTLY
        // the same distance from its two neighbours' oxygens, a tie in the
        // nearest-central argmin where the weight has a kink.
        for index in 0..4 {
            let x = index as f64 * 5.2 + 0.37 * (index * index) as f64;
            atoms.push(Atom { atomic_number: 8, position: [x, 0.05 * index as f64, -0.143225] });
            atoms.push(Atom { atomic_number: 1, position: [x + 0.1, 1.489554, 1.136548] });
            atoms.push(Atom { atomic_number: 1, position: [x, -1.489554, 1.036548] });
        }
        let molecule = Molecule::new(atoms, 0).unwrap();
        let options = PartitionOptions {
            central_radius: 2.0 * ANGSTROM_TO_BOHR,
            buffer_radius: 6.0 * ANGSTROM_TO_BOHR,
            kind: PartitionKind::Erf { sigma: 8.0 },
        };
        let base = partition(&molecule, &options).unwrap();
        let grads = weight_gradients(&molecule, &options, &base);
        let h = 1e-5;
        let mut worst = 0.0f64;
        for coordinate in 0..3 * molecule.len() {
            let shift = |s: f64| {
                let mut a = molecule.atoms().to_vec();
                a[coordinate / 3].position[coordinate % 3] += s;
                partition(&Molecule::new(a, 0).unwrap(), &options).unwrap()
            };
            let (p, m) = (shift(h), shift(-h));
            for (sub, subsystem) in base.subsystems.iter().enumerate() {
                assert_eq!(p.subsystems[sub].atoms, subsystem.atoms);
                for k in 0..subsystem.atoms.len() {
                    let fd = (p.subsystems[sub].weights[k] - m.subsystems[sub].weights[k]) / (2.0 * h);
                    let analytic: f64 = grads[sub][k]
                        .atoms
                        .iter()
                        .filter(|(atom, _)| *atom == coordinate / 3)
                        .map(|(_, g)| g[coordinate % 3])
                        .sum();
                    if (fd - analytic).abs() > 1e-7 {
                        eprintln!("subsystem {sub} member {k} (atom {}) coordinate {coordinate}: fd {fd:.10e} analytic {analytic:.10e}", subsystem.atoms[k]);
                    }
                    worst = worst.max((fd - analytic).abs());
                }
            }
        }
        eprintln!("worst weight-gradient error {worst:.3e}");
        assert!(worst < 1e-7);
    }
}
