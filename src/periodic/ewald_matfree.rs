// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §12 (the Ewald structure-factor route): the reciprocal Ewald sum through the structure factor
//! `|S(G)|²`, and a MATRIX-FREE application of the monopole Ewald kernel to a
//! charge vector.
//!
//! [`super::ewald`] evaluates `Γ_per` one PAIR at a time, so every contracted
//! quantity built from it pays the pair loop times the reciprocal set:
//! [`EwaldSummation::coulomb_matrix`] is `O(N²·N_G)` in time and `O(N²)` in
//! memory, and every consumer that only ever needs `Γ_per·q` (the SCC charge
//! potential, the CPHF charge-sector kernel) pays that price to obtain a
//! matrix it then contracts away.
//!
//! Both costs come from the same place — the reciprocal sum is SEPARABLE:
//!
//! ```text
//!   Σ_G A_G cos(G·r_ij) contracted with q_j
//!     = Σ_G A_G [cos(G·r_i)·Re S(G) + sin(G·r_i)·Im S(G)],
//!   S(G) = Σ_j q_j e^{iG·r_j}                                    (O(N·N_G))
//!   E_recip = ½ Σ_G A_G |S(G)|²                                  (O(N·N_G))
//! ```
//!
//! so the charge vector enters the reciprocal sum ONCE, as `S(G)`, instead of
//! once per pair. The real-space half is already short-ranged (`erfc` at the
//! tolerance cutoff): [`EwaldKernelOperator`] enumerates its non-negligible
//! `(i, j, T)` triples through a cell-linked grid and keeps the image-summed
//! per-pair weights as sparse rows, never an `N×N` array.
//!
//! ## What this changes, and what it does not
//!
//! * **Order**: `O(N·N_G)` reciprocal instead of `O(N²·N_G)`. With the
//!   work-balanced `α = √π(N/V²)^{1/6}` of [`EwaldSummation::new`] and a
//!   volume proportional to `N`, `α ∝ N^{−1/6}`, so `N_G ∝ V·(αx)³ ∝ N^{1/2}`
//!   and the real-space neighbour count `∝ (x/α)³ ∝ N^{1/2}`: one
//!   [`EwaldKernelOperator::apply`] is `O(N^{3/2})` against the dense route's
//!   `O(N^{5/2})` build plus an `O(N²)` matrix.
//! * **Arithmetic**: the summation ORDER differs from the pair route (the
//!   reciprocal sum is refactored, and the real-space rows are accumulated in
//!   grid order rather than image order), so this is NOT bit-identical to
//!   [`EwaldSummation::coulomb_matrix`]. It is the same mathematical object to
//!   rounding, and the gates in
//!   this module's `#[cfg(test)]` gates measure the actual agreement. Every use
//!   is therefore OPT-IN
//!   ([`crate::GeneratedScfOptions::periodic_matrix_free_ewald`]), and the
//!   default molecular and periodic paths are arithmetically untouched.
//! * **Not addressed here**: the real-space enumeration of the SHORT-RANGE
//!   `γ_model − 1/r` correction of the SCC charge kernel — that is
//!   [`crate::integrals::PeriodicGamma2Operator`]'s half of the Ewald structure-factor route, and its
//!   60-bohr cutoff is what sets the crossover size.

use std::collections::HashMap;

use rayon::prelude::*;

use super::ewald::EwaldSummation;
use crate::error::{GxtbError, Result};
use crate::formula::special::erfc;

/// The complex structure factor `S(G) = Σ_i q_i e^{iG·r_i}` for every `G` of
/// an [`EwaldSummation`]'s reciprocal set, in that set's order.
#[derive(Clone, Debug, PartialEq)]
pub struct StructureFactors {
    real: Vec<f64>,
    imaginary: Vec<f64>,
}

/// How many pieces the reciprocal `G` sum is split into for its parallel
/// accumulation.
///
/// FIXED, not derived from the thread count: the grouping of a floating-point
/// sum is part of its value, so a partition that follows the machine makes the
/// result follow the machine. 32 is the same figure
/// `hessian::frozen_h0aniso_analytic` uses, and it keeps enough pieces to fill
/// a large box while bounding the extra residency at 32 atom-length vectors.
const RECIPROCAL_REDUCTION_CHUNKS: usize = 32;

impl StructureFactors {
    /// `Re S(G)` in the reciprocal set's order.
    pub fn real(&self) -> &[f64] {
        &self.real
    }

    /// `Im S(G)` in the reciprocal set's order.
    pub fn imaginary(&self) -> &[f64] {
        &self.imaginary
    }

    /// `|S(G)|²` in the reciprocal set's order.
    pub fn intensity(&self) -> Vec<f64> {
        self.real
            .iter()
            .zip(self.imaginary.iter())
            .map(|(re, im)| re * re + im * im)
            .collect()
    }
}

/// One sparse real-space row entry: the partner atom and the accumulated
/// `Σ_T erfc(α|r_ij+T|)/|r_ij+T|` over every image of that pair inside the
/// real cutoff (the `i = j`, `T = 0` singular term excluded).
#[derive(Clone, Copy, Debug, PartialEq)]
struct RealEntry {
    partner: u32,
    weight: f64,
}

/// A matrix-free monopole Ewald kernel at a FIXED geometry: `q ↦ Γ_per·q`
/// without ever forming `Γ_per`.
///
/// Built once per geometry (the real-space neighbour enumeration and the
/// reciprocal set are geometry-fixed), then applied as often as the caller
/// needs — which is what makes it worth building for an SCF or a CPHF
/// iteration sequence.
///
/// The kernel realised is EXACTLY [`EwaldSummation::coulomb_matrix`]'s, term
/// for term: real-space `erfc` images, the reciprocal sum, the `−2α/√π` self
/// term on the diagonal, the `−π/(α²V)` uniform background on every entry and,
/// for a slab, its `−(2π/V)(z_i − z_j)²`.
/// See the [module documentation](self) for the ordering caveat.
#[derive(Clone, Debug)]
pub struct EwaldKernelOperator {
    alpha: f64,
    real_cutoff: f64,
    self_term: f64,
    background: f64,
    /// `(G, A_G)` — the evaluator's reciprocal set, flattened.
    reciprocal: Vec<([f64; 3], f64)>,
    /// The evaluator's real-space image translations, home first-flagged.
    images: Vec<([f64; 3], bool)>,
    positions: Vec<[f64; 3]>,
    /// Sparse real-space rows (one per atom), image-summed per partner.
    real_rows: Vec<Vec<RealEntry>>,
    /// `cos(G·r_i)` and `sin(G·r_i)` for every `(G, atom)`, laid out
    /// `[g·natoms + atom]` so both passes of an application read contiguously.
    ///
    /// The geometry is fixed for the operator's lifetime and an SCF applies it
    /// dozens of times, so the transcendentals are paid ONCE here instead of
    /// twice per application. The table is `O(N·N_G) = O(N^{3/2})` — below the
    /// `O(N²)` dense matrix it replaces, which is the point; at 128 NaCl atoms
    /// it is 1.9 MB against the dense kernel's 0.5 MB, and the exponents cross
    /// over in the table's favour from there.
    phase_cos: Vec<f64>,
    phase_sin: Vec<f64>,
    /// The slab term of the evaluator, for a slab.
    slab: Option<SlabMoments>,
}

/// The slab term `−(2π/V)(z_i − z_j)²` of every pair through the moments of
/// the charges along the normal.
#[derive(Clone, Debug)]
struct SlabMoments {
    normal: [f64; 3],
    /// `4π/V`.
    strength: f64,
    /// `z_i = n̂·r_i` of the atoms as given.
    heights: Vec<f64>,
}

impl SlabMoments {
    /// `Σ q`, `Σ q z`, `Σ q z²`.
    fn moments(&self, charges: &[f64]) -> [f64; 3] {
        let mut out = [0.0; 3];
        for (q, z) in charges.iter().zip(&self.heights) {
            out[0] += q;
            out[1] += q * z;
            out[2] += q * z * z;
        }
        out
    }

    fn add_potential(&self, charges: &[f64], potential: &mut [f64]) {
        let [charge, first, second] = self.moments(charges);
        for (value, z) in potential.iter_mut().zip(&self.heights) {
            *value -= 0.5 * self.strength * (z * (z * charge - 2.0 * first) + second);
        }
    }

    fn add_forces(&self, charges: &[f64], forces: &mut [[f64; 3]]) {
        let [charge, first, _] = self.moments(charges);
        for ((force, q), z) in forces.iter_mut().zip(charges).zip(&self.heights) {
            let scale = self.strength * q * (z * charge - first);
            for (value, n) in force.iter_mut().zip(self.normal) {
                *value += scale * n;
            }
        }
    }
}

impl EwaldKernelOperator {
    /// Enumerate the real-space neighbours of `positions` through a cell-linked
    /// grid and capture the evaluator's reciprocal set.
    ///
    /// Positions are reduced to compact representatives of the bulk Ewald
    /// cell before building real-space rows and reciprocal phases.
    pub fn new(ewald: &EwaldSummation, positions: &[[f64; 3]]) -> Result<Self> {
        for (atom, position) in positions.iter().enumerate() {
            if !position.iter().all(|value| value.is_finite()) {
                return Err(GxtbError::InvalidInput(format!(
                    "matrix-free Ewald: atom {atom} has a non-finite position {position:?}"
                )));
            }
        }
        let real_cutoff = ewald.real_cutoff();
        if !(real_cutoff.is_finite() && real_cutoff > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "matrix-free Ewald: real cutoff must be positive and finite, got {real_cutoff}"
            )));
        }
        let reciprocal: Vec<([f64; 3], f64)> = ewald
            .reciprocal_terms()
            .iter()
            .map(|term| (term.g, term.coefficient))
            .collect();
        let images: Vec<([f64; 3], bool)> = ewald
            .real_images()
            .iter()
            .map(|image| (image.translation, image.is_home()))
            .collect();
        let alpha = ewald.alpha();
        let slab = ewald.slab_term().map(|(normal, strength)| SlabMoments {
            normal,
            strength,
            heights: positions
                .iter()
                .map(|r| r[0] * normal[0] + r[1] * normal[1] + r[2] * normal[2])
                .collect(),
        });
        let positions = ewald.bulk_representatives(positions);
        let mut real_rows = vec![Vec::new(); positions.len()];
        let grid = NeighborGrid::new(&images, &positions, real_cutoff);
        real_rows
            .par_iter_mut()
            .enumerate()
            .for_each(|(atom, row)| {
                let mut weights: HashMap<u32, f64> = HashMap::new();
                grid.for_each_neighbor(positions[atom], atom, |partner, _shifted, radius| {
                    *weights.entry(partner).or_insert(0.0) += erfc(alpha * radius) / radius;
                });
                let mut entries: Vec<RealEntry> = weights
                    .into_iter()
                    .map(|(partner, weight)| RealEntry { partner, weight })
                    .collect();
                entries.sort_unstable_by_key(|entry| entry.partner);
                *row = entries;
            });
        let natoms = positions.len();
        let mut phase_cos = vec![0.0; reciprocal.len() * natoms];
        let mut phase_sin = vec![0.0; reciprocal.len() * natoms];
        phase_cos
            .par_chunks_mut(natoms.max(1))
            .zip(phase_sin.par_chunks_mut(natoms.max(1)))
            .zip(reciprocal.par_iter())
            .for_each(|((cosines, sines), (g, _))| {
                for (slot, position) in positions.iter().enumerate() {
                    let phase = g[0] * position[0] + g[1] * position[1] + g[2] * position[2];
                    cosines[slot] = phase.cos();
                    sines[slot] = phase.sin();
                }
            });
        Ok(Self {
            alpha,
            real_cutoff,
            self_term: ewald.self_term(),
            background: ewald.background(),
            reciprocal,
            images,
            positions,
            real_rows,
            phase_cos,
            phase_sin,
            slab,
        })
    }

    /// The number of atoms this operator was built for.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// `true` when the operator carries no atoms.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// The number of reciprocal vectors (`N_G`).
    pub fn reciprocal_len(&self) -> usize {
        self.reciprocal.len()
    }

    /// The number of stored sparse real-space entries — the memory this
    /// operator holds in place of the `N²` dense matrix.
    pub fn real_entries(&self) -> usize {
        self.real_rows.iter().map(Vec::len).sum()
    }

    /// `Γ_per[i][i]` for every atom — the kernel diagonal, assembled from the
    /// self-pair real-space images, the full reciprocal sum, the uniform
    /// background and the `−2α/√π` self term.
    ///
    /// Consumers that need the same-atom block of a shell-resolved kernel
    /// (the offsite SCC terms) read the Ewald half of it from here rather than
    /// re-deriving it.
    pub fn diagonal(&self) -> Vec<f64> {
        let reciprocal_sum: f64 = self
            .reciprocal
            .iter()
            .map(|(_, coefficient)| *coefficient)
            .sum();
        (0..self.positions.len())
            .map(|atom| {
                let real: f64 = self.real_rows[atom]
                    .iter()
                    .filter(|entry| entry.partner as usize == atom)
                    .map(|entry| entry.weight)
                    .sum();
                real + reciprocal_sum - self.background - self.self_term
            })
            .collect()
    }

    /// `S(G) = Σ_i q_i e^{iG·r_i}` — `O(N·N_G)`, off the cached phase table.
    pub fn structure_factors(&self, charges: &[f64]) -> Result<StructureFactors> {
        self.check_len(charges, "structure factors")?;
        let natoms = self.positions.len().max(1);
        let pairs: Vec<(f64, f64)> = self
            .phase_cos
            .par_chunks(natoms)
            .zip(self.phase_sin.par_chunks(natoms))
            .map(|(cosines, sines)| {
                let mut real = 0.0;
                let mut imaginary = 0.0;
                for (slot, &charge) in charges.iter().enumerate() {
                    real += charge * cosines[slot];
                    imaginary += charge * sines[slot];
                }
                (real, imaginary)
            })
            .collect();
        let (real, imaginary) = pairs.into_iter().unzip();
        Ok(StructureFactors { real, imaginary })
    }

    /// The reciprocal-space energy `½ Σ_G A_G |S(G)|²` — `O(N·N_G)`, the
    /// design §12 (the Ewald structure-factor route) (a) path.
    pub fn reciprocal_energy(&self, charges: &[f64]) -> Result<f64> {
        let factors = self.structure_factors(charges)?;
        Ok(self
            .reciprocal
            .iter()
            .zip(factors.real.iter().zip(factors.imaginary.iter()))
            .map(|((_, coefficient), (re, im))| 0.5 * coefficient * (re * re + im * im))
            .sum())
    }

    /// The reciprocal-space potential
    /// `v_i = Σ_G A_G [cos(G·r_i)·Re S + sin(G·r_i)·Im S]` — `O(N·N_G)`.
    pub fn reciprocal_potential(&self, charges: &[f64]) -> Result<Vec<f64>> {
        let factors = self.structure_factors(charges)?;
        Ok(self.reciprocal_potential_from(&factors))
    }

    /// The second pass: `v_i = Σ_G A_G[cos(G·r_i)ReS + sin(G·r_i)ImS]`,
    /// accumulated over `G` (the table's contiguous axis) with a per-chunk
    /// atom-length accumulator so both passes stay cache-linear.
    ///
    /// # Why a FIXED partition and not `fold`/`reduce`
    ///
    /// `f64` addition is not associative, so the grouping of this sum is part
    /// of the answer. A rayon `fold`/`reduce` groups by whatever the
    /// work-stealing pipeline produced, which follows the thread count and the
    /// machine load — so the last bits of the reciprocal potential, and with
    /// them the Fermi level and the ~1e-16 gradient components of every
    /// periodic run, moved from one run to the next. That was measured: the
    /// `bands_dos` CLI golden regenerated with `fermi_level_Eh
    /// -0.19094372543763088` against a recorded `...066`, on an unchanged
    /// binary. This is the same defect, and the same fix, as
    /// `hessian::frozen_h0aniso_analytic`: a fixed number of chunks, the
    /// partials collected IN ORDER, and the final sum taken in that order, so
    /// the grouping depends only on [`RECIPROCAL_REDUCTION_CHUNKS`].
    fn reciprocal_potential_from(&self, factors: &StructureFactors) -> Vec<f64> {
        let natoms = self.positions.len();
        if natoms == 0 {
            return Vec::new();
        }
        let vectors = self.reciprocal.len();
        let chunk_len = vectors.div_ceil(RECIPROCAL_REDUCTION_CHUNKS).max(1);
        let partials: Vec<Vec<f64>> = (0..vectors)
            .collect::<Vec<usize>>()
            .par_chunks(chunk_len)
            .map(|chunk| {
                let mut accumulator = vec![0.0; natoms];
                for &index in chunk {
                    let coefficient = self.reciprocal[index].1;
                    let real = coefficient * factors.real[index];
                    let imaginary = coefficient * factors.imaginary[index];
                    let base = index * natoms;
                    let cosines = &self.phase_cos[base..base + natoms];
                    let sines = &self.phase_sin[base..base + natoms];
                    for (slot, value) in accumulator.iter_mut().enumerate() {
                        *value += real * cosines[slot] + imaginary * sines[slot];
                    }
                }
                accumulator
            })
            .collect();
        let mut total = vec![0.0; natoms];
        for partial in &partials {
            for (a, b) in total.iter_mut().zip(partial.iter()) {
                *a += b;
            }
        }
        total
    }

    /// `v = Γ_per·q`, matrix-free: the sparse real-space rows, the
    /// structure-factor reciprocal sum, the diagonal self term and the uniform
    /// background.
    pub fn apply(&self, charges: &[f64]) -> Result<Vec<f64>> {
        self.check_len(charges, "kernel application")?;
        let mut potential = self.reciprocal_potential(charges)?;
        let charge_sum: f64 = charges.iter().sum();
        let background = self.background * charge_sum;
        potential
            .par_iter_mut()
            .enumerate()
            .for_each(|(atom, value)| {
                let mut real = 0.0;
                for entry in &self.real_rows[atom] {
                    real += entry.weight * charges[entry.partner as usize];
                }
                *value += real - background - self.self_term * charges[atom];
            });
        if let Some(slab) = &self.slab {
            slab.add_potential(charges, &mut potential);
        }
        Ok(potential)
    }

    /// `E = ½ qᵀ Γ_per q`, matrix-free.
    pub fn energy(&self, charges: &[f64]) -> Result<f64> {
        let potential = self.apply(charges)?;
        Ok(0.5
            * charges
                .iter()
                .zip(potential.iter())
                .map(|(charge, value)| charge * value)
                .sum::<f64>())
    }

    /// `−∂E/∂r_i` for `E = ½ qᵀ Γ_per q` at FIXED charges — the monopole
    /// Ewald force, matrix-free (real-space images plus the structure-factor
    /// reciprocal term). The self and background terms are position-free, so
    /// they carry no force.
    ///
    /// The real-space half re-walks the neighbour grid rather than reading the
    /// stored rows: the rows hold IMAGE-SUMMED weights, and a derivative needs
    /// the individual displacements. Forces are asked for once per geometry,
    /// so the re-walk is the right trade against storing them.
    pub fn forces(&self, charges: &[f64]) -> Result<Vec<[f64; 3]>> {
        self.check_len(charges, "kernel forces")?;
        let factors = self.structure_factors(charges)?;
        let inv_sqrt_pi = 1.0 / std::f64::consts::PI.sqrt();
        let alpha = self.alpha;
        let grid = NeighborGrid::new(&self.images, &self.positions, self.real_cutoff);
        let mut forces: Vec<[f64; 3]> = self
            .positions
            .par_iter()
            .enumerate()
            .map(|(atom, position)| {
                let mut gradient = [0.0; 3];
                grid.for_each_neighbor(*position, atom, |partner, shifted, radius| {
                    // d/dr[erfc(αr)/r] through ∇r = r̂, as in
                    // `EwaldSummation::field_kernel`.
                    let gaussian = (-alpha * alpha * radius * radius).exp();
                    let radial = -(erfc(alpha * radius) / (radius * radius * radius)
                        + 2.0 * alpha * inv_sqrt_pi * gaussian / (radius * radius));
                    let scale = charges[atom] * charges[partner as usize] * radial;
                    for (axis, value) in gradient.iter_mut().enumerate() {
                        *value += scale * shifted[axis];
                    }
                });
                let natoms = self.positions.len();
                for (index, (g, coefficient)) in self.reciprocal.iter().enumerate() {
                    let slot = index * natoms + atom;
                    let weight = coefficient
                        * charges[atom]
                        * (factors.imaginary[index] * self.phase_cos[slot]
                            - factors.real[index] * self.phase_sin[slot]);
                    for (axis, value) in gradient.iter_mut().enumerate() {
                        *value += weight * g[axis];
                    }
                }
                [-gradient[0], -gradient[1], -gradient[2]]
            })
            .collect();
        if let Some(slab) = &self.slab {
            slab.add_forces(charges, &mut forces);
        }
        Ok(forces)
    }

    fn check_len(&self, charges: &[f64], context: &str) -> Result<()> {
        if charges.len() != self.positions.len() {
            return Err(GxtbError::DimensionMismatch {
                context: format!("matrix-free Ewald {context}"),
                expected: format!("{} charges", self.positions.len()),
                actual: format!("{} charges", charges.len()),
            });
        }
        Ok(())
    }
}

/// A cell-linked grid over the `(atom, image)` ghost sites, with an edge equal
/// to the query cutoff so a query only ever scans the 27 surrounding buckets.
///
/// Shared with [`crate::integrals::PeriodicGamma2Operator`], whose short-range
/// `γ_model − 1/r` correction needs the same enumeration at a different cutoff
/// and over a different image set.
pub(crate) struct NeighborGrid {
    /// Bucket edge AND query radius: with the two equal, everything within the
    /// cutoff of a point lies in the 27 buckets around that point's own.
    cutoff: f64,
    buckets: HashMap<[i64; 3], Vec<GhostSite>>,
}

#[derive(Clone, Copy)]
struct GhostSite {
    atom: u32,
    position: [f64; 3],
    home: bool,
}

impl NeighborGrid {
    /// Bucket every `(atom, image)` ghost site. `images` carries the
    /// translation and whether it is the home cell.
    pub(crate) fn new(images: &[([f64; 3], bool)], positions: &[[f64; 3]], cutoff: f64) -> Self {
        let mut buckets: HashMap<[i64; 3], Vec<GhostSite>> = HashMap::new();
        for &(translation, home) in images {
            for (atom, position) in positions.iter().enumerate() {
                let site = [
                    position[0] + translation[0],
                    position[1] + translation[1],
                    position[2] + translation[2],
                ];
                buckets
                    .entry(bucket_of(site, cutoff))
                    .or_default()
                    .push(GhostSite {
                        atom: atom as u32,
                        position: site,
                        home,
                    });
            }
        }
        Self { cutoff, buckets }
    }

    /// Call `visit(partner, r_i − r_site, |r_i − r_site|)` for every ghost site
    /// inside the cutoff of `position`, skipping the singular `(i, i, T=0)`
    /// term. This reproduces exactly the set the pair route's image loop keeps.
    pub(crate) fn for_each_neighbor<F>(&self, position: [f64; 3], atom: usize, mut visit: F)
    where
        F: FnMut(u32, [f64; 3], f64),
    {
        let key = bucket_of(position, self.cutoff);
        for dx in -1..=1i64 {
            for dy in -1..=1i64 {
                for dz in -1..=1i64 {
                    let Some(sites) = self.buckets.get(&[key[0] + dx, key[1] + dy, key[2] + dz])
                    else {
                        continue;
                    };
                    for site in sites {
                        if site.home && site.atom as usize == atom {
                            continue;
                        }
                        let shifted = [
                            position[0] - site.position[0],
                            position[1] - site.position[1],
                            position[2] - site.position[2],
                        ];
                        let radius = (shifted[0] * shifted[0]
                            + shifted[1] * shifted[1]
                            + shifted[2] * shifted[2])
                            .sqrt();
                        if radius <= 1.0e-14 || radius > self.cutoff {
                            continue;
                        }
                        visit(site.atom, shifted, radius);
                    }
                }
            }
        }
    }
}

/// The cell-linked grid index of a point at the given cell edge.
#[inline]
fn bucket_of(point: [f64; 3], edge: f64) -> [i64; 3] {
    [
        (point[0] / edge).floor() as i64,
        (point[1] / edge).floor() as i64,
        (point[2] / edge).floor() as i64,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::periodic::Lattice;

    /// Triclinic, orthorhombic, strongly skewed and rocksalt cells — the same
    /// four shapes the periodic and strain Jet seeds Ewald bit grid uses, so a cell that stresses the
    /// image enumerator also stresses the grid bucketing.
    fn cells() -> Vec<(&'static str, [[f64; 3]; 3])> {
        let h = 0.5 * 10.66;
        vec![
            (
                "triclinic",
                [[6.90, 0.31, -0.47], [0.83, 6.10, 0.22], [-0.41, 0.57, 7.70]],
            ),
            (
                "orthorhombic",
                [[7.30, 0.0, 0.0], [0.0, 8.10, 0.0], [0.0, 0.0, 9.50]],
            ),
            (
                "skewed",
                [[6.0, 0.0, 0.0], [3.0, 5.2, 0.0], [1.0, 1.3, 7.5]],
            ),
            ("nacl-fcc", [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]),
        ]
    }

    /// A deterministic set of fractional sites inside the cell, mapped to
    /// Cartesian through the lattice rows.
    fn sites(rows: &[[f64; 3]; 3], count: usize) -> Vec<[f64; 3]> {
        let fractional: [[f64; 3]; 6] = [
            [0.05, 0.11, 0.07],
            [0.52, 0.23, 0.81],
            [0.31, 0.74, 0.45],
            [0.88, 0.62, 0.19],
            [0.17, 0.38, 0.63],
            [0.71, 0.09, 0.34],
        ];
        fractional
            .iter()
            .take(count)
            .map(|f| {
                let mut position = [0.0; 3];
                for (axis, value) in position.iter_mut().enumerate() {
                    *value = f[0] * rows[0][axis] + f[1] * rows[1][axis] + f[2] * rows[2][axis];
                }
                position
            })
            .collect()
    }

    /// A NEUTRAL charge set (the physical case) and a CHARGED one (which
    /// activates the uniform background).
    fn charge_sets(count: usize) -> Vec<(&'static str, Vec<f64>)> {
        let base: Vec<f64> = (0..count)
            .map(|i| 0.37 - 0.19 * (i as f64) + 0.06 * ((i * i) as f64))
            .collect();
        let mean: f64 = base.iter().sum::<f64>() / (count as f64);
        let neutral: Vec<f64> = base.iter().map(|q| q - mean).collect();
        vec![("neutral", neutral), ("charged", base)]
    }

    fn relative(a: f64, b: f64) -> f64 {
        let scale = a.abs().max(b.abs()).max(1.0e-30);
        (a - b).abs() / scale
    }

    /// The Ewald structure-factor route gate 1: the matrix-free application reproduces the DENSE
    /// `coulomb_matrix · q` potential and its energy. The summation order
    /// differs (the reciprocal sum is refactored through `S(G)` and the
    /// real-space rows accumulate in grid order), so this is a rounding gate,
    /// not a bit gate.
    #[test]
    fn lattice_representatives_preserve_the_ewald_value_and_derivatives() {
        use crate::jet::Jet;
        use crate::periodic::ewald::ReciprocalPhase;

        let rows = [[10.0, 0.0, 0.0], [2.0, 8.0, 0.0], [-1.0, 1.0, 9.0]];
        let lattice = Lattice::new(rows).unwrap();
        let ewald = EwaldSummation::new(&lattice, 3, 1.0e-12).unwrap();
        let fixed = [[0.0; 3], [0.625, -0.375, 0.3125], [3.5, 2.0, -1.5]];
        let charges = [0.31, -0.23, 0.04];
        let mut shifted = fixed;
        let shifts = [[10, 0, 0], [0, -13, 4], [-9, 5, -16]];
        for (position, shift) in shifted.iter_mut().zip(shifts) {
            for (value, offset) in position.iter_mut().zip(lattice.translation(shift)) {
                *value += offset;
            }
        }
        let dense = ewald.coulomb_matrix(&fixed);
        let shifted_dense = ewald.coulomb_matrix(&shifted);
        let mut error = [0.0_f64; 8];
        let expected: Vec<f64> = dense.iter().map(|row| {
            row.iter().zip(charges).map(|(&a, q)| a * q).sum()
        }).collect();
        let compact = EwaldKernelOperator::new(&ewald, &fixed).unwrap();
        let displaced = EwaldKernelOperator::new(&ewald, &shifted).unwrap();
        let compact_potential = compact.apply(&charges).unwrap();
        let displaced_potential = displaced.apply(&charges).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                error[0] = error[0].max((dense[i][j] - shifted_dense[i][j]).abs());
            }
            error[1] = error[1].max((compact_potential[i] - expected[i]).abs());
            error[1] = error[1].max((displaced_potential[i] - expected[i]).abs());
        }
        assert!(dense[0][1].abs() > 0.5);
        let compare = |a: &[f64], b: &[f64]| {
            a.iter().zip(b).fold(0.0_f64, |worst, (&x, &y)| worst.max((x - y).abs()))
        };
        let compact_force = compact.forces(&charges).unwrap();
        let displaced_force = displaced.forces(&charges).unwrap();
        error[2] = compare(compact_force.as_flattened(), displaced_force.as_flattened());
        let (stress, displaced_stress) = (
            ewald.stress(&fixed, &charges, lattice.volume()),
            ewald.stress(&shifted, &charges, lattice.volume()),
        );
        error[3] = compare(stress.as_flattened(), displaced_stress.as_flattened());
        let displacement = |xyz: [[f64; 3]; 3]| std::array::from_fn(|i| xyz[1][i] - xyz[0][i]);
        let (base, alt) = (displacement(fixed), displacement(shifted));
        error[4] = compare(
            ewald.field_gradient_kernel(base, false).as_flattened(),
            ewald.field_gradient_kernel(alt, false).as_flattened(),
        );
        error[5] = compare(
            ewald.field_hessian_kernel(base, false).as_flattened().as_flattened(),
            ewald.field_hessian_kernel(alt, false).as_flattened().as_flattened(),
        );
        let strain_leg = ewald.pair_potential_strain(base, false);
        error[6] = compare(
            strain_leg.as_flattened(),
            ewald.pair_potential_strain(alt, false).as_flattened(),
        );
        type SecondJet = Jet<1, 2, 3>;
        let stretch = |point: [f64; 3]| {
            let mut seeded = point.map(SecondJet::constant);
            seeded[0] = SecondJet::seeded(point[0], &[point[0]]);
            seeded
        };
        let lifted = ewald.lift(&rows.map(stretch), ReciprocalPhase::StrainInvariant);
        let (jet_base, jet_alt) = (
            lifted.pair_potential(stretch(base), false),
            lifted.pair_potential(stretch(alt), false),
        );
        assert!((jet_base.derivative(&[1]).unwrap() - strain_leg[0][0]).abs() < 2.0e-13);
        assert!(jet_base.derivative(&[1]).unwrap().abs() > 0.1);
        error[7] = (0..=2).map(|order| {
            (jet_base.derivative(&[order]).unwrap() - jet_alt.derivative(&[order]).unwrap()).abs()
        }).fold(0.0_f64, f64::max);
        assert!(error.into_iter().all(|value| value < 2.0e-13), "{error:?}");
        eprintln!("alternate Ewald representative errors [dense, operator, force, stress, field gradient, field Hessian, strain, Jet 0–2]: {error:?}");
    }

    #[test]
    fn matrix_free_apply_matches_the_dense_coulomb_matrix() {
        let mut worst_potential = 0.0_f64;
        let mut worst_energy = 0.0_f64;
        let mut compared = 0usize;
        for (name, rows) in cells() {
            let cell = Lattice::new(rows).expect("cell");
            let positions = sites(&rows, 6);
            let ewald = EwaldSummation::new(&cell, positions.len(), 1.0e-10).expect("ewald");
            let dense = ewald.coulomb_matrix(&positions);
            let operator = EwaldKernelOperator::new(&ewald, &positions).expect("operator");
            for (label, charges) in charge_sets(positions.len()) {
                let reference: Vec<f64> = (0..positions.len())
                    .map(|i| {
                        (0..positions.len())
                            .map(|j| dense[i][j] * charges[j])
                            .sum::<f64>()
                    })
                    .collect();
                let potential = operator.apply(&charges).expect("apply");
                for (i, (value, expected)) in potential.iter().zip(reference.iter()).enumerate() {
                    let delta = relative(*value, *expected);
                    assert!(
                        delta <= 1.0e-12,
                        "{name}/{label}: matrix-free potential[{i}] {value:.17e} vs dense \
                         {expected:.17e} (relative {delta:.3e})"
                    );
                    worst_potential = worst_potential.max(delta);
                    compared += 1;
                }
                let energy = operator.energy(&charges).expect("energy");
                let expected = ewald.energy(&positions, &charges).expect("dense energy");
                let delta = relative(energy, expected);
                assert!(
                    delta <= 1.0e-12,
                    "{name}/{label}: matrix-free energy {energy:.17e} vs dense \
                     {expected:.17e} (relative {delta:.3e})"
                );
                worst_energy = worst_energy.max(delta);
            }
        }
        assert!(compared >= 48, "only {compared} potential comparisons");
        println!(
            "the Ewald structure-factor route gate1 matrix-free vs dense: {compared} potentials, worst relative \
             {worst_potential:.3e}; worst energy relative {worst_energy:.3e}"
        );
    }

    /// The Ewald structure-factor route gate 2: the structure-factor reciprocal energy `½ Σ_G A_G |S(G)|²`
    /// equals the pairwise reciprocal double sum
    /// `½ Σ_ij q_i q_j Σ_G A_G cos(G·r_ij)` — the O(N·N_G) vs O(N²·N_G)
    /// identity itself.
    #[test]
    fn structure_factor_reciprocal_energy_matches_the_pair_double_sum() {
        let mut worst = 0.0_f64;
        let mut compared = 0usize;
        for (name, rows) in cells() {
            let cell = Lattice::new(rows).expect("cell");
            let positions = sites(&rows, 6);
            let ewald = EwaldSummation::new(&cell, positions.len(), 1.0e-10).expect("ewald");
            let operator = EwaldKernelOperator::new(&ewald, &positions).expect("operator");
            for (label, charges) in charge_sets(positions.len()) {
                let mut pairwise = 0.0;
                for (i, position_i) in positions.iter().enumerate() {
                    for (j, position_j) in positions.iter().enumerate() {
                        let displacement = [
                            position_i[0] - position_j[0],
                            position_i[1] - position_j[1],
                            position_i[2] - position_j[2],
                        ];
                        let mut value = 0.0;
                        for term in ewald.reciprocal_terms() {
                            let phase = term.g[0] * displacement[0]
                                + term.g[1] * displacement[1]
                                + term.g[2] * displacement[2];
                            value += term.coefficient * phase.cos();
                        }
                        pairwise += 0.5 * charges[i] * charges[j] * value;
                    }
                }
                let factored = operator.reciprocal_energy(&charges).expect("reciprocal");
                let delta = relative(factored, pairwise);
                assert!(
                    delta <= 1.0e-12,
                    "{name}/{label}: |S(G)|^2 energy {factored:.17e} vs pair double sum \
                     {pairwise:.17e} (relative {delta:.3e})"
                );
                worst = worst.max(delta);
                compared += 1;
                assert!(
                    factored.abs() > 1.0e-8,
                    "{name}/{label}: vacuous reciprocal energy {factored:.3e}"
                );
            }
        }
        println!(
            "the Ewald structure-factor route gate2 |S(G)|^2 vs pair double sum: {compared} cases, worst relative {worst:.3e}"
        );
    }

    /// The Ewald structure-factor route gate 3: the matrix-free force equals the dense route built from
    /// `EwaldSummation::field_kernel`, which is the exact position derivative
    /// of `Γ_per` the production AES/gradient path already consumes.
    #[test]
    fn matrix_free_forces_match_the_field_kernel_route() {
        let mut worst = 0.0_f64;
        let mut largest = 0.0_f64;
        let mut compared = 0usize;
        for (name, rows) in cells() {
            let cell = Lattice::new(rows).expect("cell");
            let positions = sites(&rows, 6);
            let ewald = EwaldSummation::new(&cell, positions.len(), 1.0e-10).expect("ewald");
            let operator = EwaldKernelOperator::new(&ewald, &positions).expect("operator");
            for (label, charges) in charge_sets(positions.len()) {
                // Dense reference: F_i = −Σ_j q_i q_j ∂Γ_ij/∂r_i.
                let mut reference = vec![[0.0; 3]; positions.len()];
                for (i, position_i) in positions.iter().enumerate() {
                    for (j, position_j) in positions.iter().enumerate() {
                        let displacement = [
                            position_i[0] - position_j[0],
                            position_i[1] - position_j[1],
                            position_i[2] - position_j[2],
                        ];
                        let field = ewald.field_kernel(displacement, i == j);
                        for axis in 0..3 {
                            reference[i][axis] -= charges[i] * charges[j] * field[axis];
                        }
                    }
                }
                let forces = operator.forces(&charges).expect("forces");
                for (i, (force, expected)) in forces.iter().zip(reference.iter()).enumerate() {
                    for axis in 0..3 {
                        let delta = relative(force[axis], expected[axis]);
                        assert!(
                            delta <= 1.0e-12,
                            "{name}/{label}: force[{i}][{axis}] {:.17e} vs field-kernel \
                             route {:.17e} (relative {delta:.3e})",
                            force[axis],
                            expected[axis]
                        );
                        worst = worst.max(delta);
                        largest = largest.max(expected[axis].abs());
                        compared += 1;
                    }
                }
            }
        }
        assert!(
            largest > 1.0e-4,
            "force gate is vacuous: largest reference component {largest:.3e}"
        );
        println!(
            "the Ewald structure-factor route gate3 matrix-free forces vs field_kernel: {compared} components, worst \
             relative {worst:.3e}, largest component {largest:.3e}"
        );
    }

    #[test]
    fn a_slab_has_the_dense_matrix_and_forces() {
        let rows = [[7.0, 0.3, 0.0], [1.1, 6.4, 0.2], [0.5, -0.4, 24.0]];
        for (rows, mask) in [
            (rows, [true, true, false]),
            ([rows[2], rows[0], rows[1]], [false, true, true]),
        ] {
            let mask = crate::periodic::Periodicity::new(mask).unwrap();
            let cell = Lattice::with_periodicity(rows, mask).unwrap();
            // One atom outside the home cell, one below the plane.
            let positions = [
                [0.1, 0.2, 0.3],
                [3.0, 2.0, 5.5],
                [-9.0, 13.5, -4.0],
                [2.0, 5.0, 1.0],
            ];
            let ewald = EwaldSummation::new(&cell, positions.len(), 1.0e-12).unwrap();
            let operator = EwaldKernelOperator::new(&ewald, &positions).unwrap();
            let dense = ewald.coulomb_matrix(&positions);
            for charges in [[0.4, -0.7, 0.5, -0.2], [0.4, 0.7, 0.5, -0.2]] {
                let potential = operator.apply(&charges).unwrap();
                let forces = operator.forces(&charges).unwrap();
                for i in 0..positions.len() {
                    let expected: f64 = (0..4).map(|j| dense[i][j] * charges[j]).sum();
                    assert!((potential[i] - expected).abs() < 1.0e-12);
                    for c in 0..3 {
                        let expected: f64 = (0..4)
                            .filter(|&j| j != i)
                            .map(|j| {
                                let r = std::array::from_fn(|c| positions[i][c] - positions[j][c]);
                                -charges[i] * charges[j] * ewald.field_kernel(r, false)[c]
                            })
                            .sum();
                        assert!((forces[i][c] - expected).abs() < 1.0e-12);
                    }
                }
            }
            for (i, value) in operator.diagonal().into_iter().enumerate() {
                assert!((value - dense[i][i]).abs() < 1.0e-12);
            }
        }
    }

    /// The Ewald structure-factor route gate 4: the operator is LINEAR in the charges (the property the
    /// CPHF kernel closure relies on), and its real-space storage is the
    /// sparse neighbour count rather than `N²`.
    #[test]
    fn the_operator_is_linear_and_stores_no_dense_matrix() {
        let rows = [[7.30, 0.0, 0.0], [0.0, 8.10, 0.0], [0.0, 0.0, 9.50]];
        let cell = Lattice::new(rows).expect("cell");
        let positions = sites(&rows, 6);
        let ewald = EwaldSummation::new(&cell, positions.len(), 1.0e-10).expect("ewald");
        let operator = EwaldKernelOperator::new(&ewald, &positions).expect("operator");
        let a: Vec<f64> = vec![0.31, -0.22, 0.47, -0.18, 0.09, -0.47];
        let b: Vec<f64> = vec![-0.13, 0.28, -0.36, 0.41, -0.25, 0.05];
        let mixed: Vec<f64> = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| 2.5 * x - 1.75 * y)
            .collect();
        let va = operator.apply(&a).expect("apply a");
        let vb = operator.apply(&b).expect("apply b");
        let vm = operator.apply(&mixed).expect("apply mixed");
        let mut worst = 0.0_f64;
        for i in 0..positions.len() {
            let expected = 2.5 * va[i] - 1.75 * vb[i];
            worst = worst.max(relative(vm[i], expected));
        }
        assert!(worst <= 1.0e-13, "linearity defect {worst:.3e}");
        let entries = operator.real_entries();
        println!(
            "the Ewald structure-factor route gate4 linearity {worst:.3e}; N={} N_G={} sparse real entries={entries}",
            operator.len(),
            operator.reciprocal_len()
        );
        assert!(entries > 0, "no real-space neighbours were enumerated");
    }

    /// The Ewald structure-factor route gate 5: a dimension mismatch is a typed error, not a panic.
    #[test]
    fn a_wrong_length_charge_vector_is_a_typed_error() {
        let rows = [[7.30, 0.0, 0.0], [0.0, 8.10, 0.0], [0.0, 0.0, 9.50]];
        let cell = Lattice::new(rows).expect("cell");
        let positions = sites(&rows, 6);
        let ewald = EwaldSummation::new(&cell, positions.len(), 1.0e-10).expect("ewald");
        let operator = EwaldKernelOperator::new(&ewald, &positions).expect("operator");
        let error = operator.apply(&[1.0, 2.0]).expect_err("must refuse");
        assert!(
            matches!(error, GxtbError::DimensionMismatch { .. }),
            "expected a typed dimension mismatch, got {error:?}"
        );
    }
}
