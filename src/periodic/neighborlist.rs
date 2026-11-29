// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Cell (Verlet) list for the crate's real-space pair loops — design §12 (neighbour lists),
//! first increment.
//!
//! # The one rule this module exists to obey
//!
//! design §12 (neighbour lists) asks for the pair enumeration to become `O(N)` plus cutoff
//! **while keeping the enumeration order as before**, so that wiring it into a
//! production loop is BIT-IDENTICAL — not "agrees to 1e-12". Every pair sum in
//! the crate is a floating-point reduction, and reordering a reduction changes
//! its last bits; the strict bit-parity snapshots would see that immediately.
//!
//! So this is a cell list that **re-sorts**. For each `i` the grid produces the
//! candidate `(j, image)` pairs in whatever order the cells happen to hold
//! them, and they are then ordered by `(j, image_index)` before being handed
//! out. That is exactly the order
//!
//! ```text
//!   for i in 0..nat { for j in <range> { for image in images { … } } }
//! ```
//!
//! visits them in, because `images` is a slice and `image_index` is its
//! position. The reduction therefore sums the same products in the same
//! sequence, and the result is identical to the last bit.
//!
//! # What the grid actually does
//!
//! Positions are binned into a uniform grid over their own bounding box, with
//! a cell edge of at least `cutoff` along every axis (so the `3×3×3`
//! neighbourhood of a cell contains every point within `cutoff`). The number
//! of cells per axis is `floor(extent / cutoff)`, clamped to `≥ 1` and
//! coarsened uniformly if the product would exceed [`MAX_CELLS_PER_ATOM`]
//! times the atom count — a grid with far more cells than atoms costs more to
//! walk than it saves.
//!
//! **Periodic systems** are handled without ever binning an image: the images
//! are the ones [`super::lattice_translations_within`] enumerates today (the
//! caller passes that slice verbatim, so the image SET and its order are
//! unchanged), and for each `(i, image)` the query point `r_i + T` is looked
//! up in the HOME-cell grid. An image whose query point lies more than
//! `cutoff` outside the home bounding box clamps to an empty cell range and is
//! rejected in `O(1)` — which is where the periodic saving comes from, since
//! the image count grows as `(2⌊cutoff/h⌋+1)³` while only `O(1)` of them can
//! reach any given atom.
//!
//! # What is guaranteed
//!
//! The enumerated set is EXACTLY `{(i, j, T) : 1e-14 < |r_i − r_j + T| ≤
//! cutoff}` restricted by [`PairOrder`] / [`SelfPairs`] — the same two tests,
//! spelled with the same arithmetic (`(r_i − r_j) + T`, then
//! [`crate::molecule::norm`]), so the comparisons are bit-for-bit the ones the
//! `O(N²)` loop makes. `tests::the_cell_list_reproduces_the_brute_force_order`
//! asserts set AND order against a brute-force enumerator on a random 60-atom
//! molecule and a 3×2×2 NaCl supercell.
//!
//! # Wired consumers (this increment)
//!
//! - [`crate::formula::repulsion_matrix_images`],
//!   [`crate::formula::repulsion_gradient_images`],
//!   [`crate::formula::repulsion_energy_potential_gradient`] — the classical
//!   repulsion pair energy / gradient, periodic and molecular.
//! - [`crate::formula::d4srev_pairwise_scf_energy_potential_images`] and
//!   [`crate::formula::d4srev_pairwise_scf_energy_potential`] — the D4 pairwise
//!   SCF-charge energy / potential, periodic and molecular.
//!
//! NOT wired (recorded as the next increment): the coordination-number loops
//! (`crate::coordination`), the γ2/AES short-range halves, τ3, the exchange
//! softmin, EEQ-BC and the ACP projector enumeration — design §12 (neighbour lists) lists all
//! of them.

use super::lattice::Lattice;
use super::neighbors::LatticeImage;
use crate::error::{GxtbError, Result};
use crate::molecule::norm;

/// The home image `T = 0`, for molecular consumers: a one-element slice makes
/// the molecular and periodic code paths literally the same loop.
pub const HOME_IMAGE: [LatticeImage; 1] = [LatticeImage {
    n: [0, 0, 0],
    translation: [0.0, 0.0, 0.0],
}];

/// Cap on the grid size, as a multiple of the atom count. A grid with many
/// more cells than atoms spends its time walking empty cells; above this the
/// grid is coarsened uniformly (correctness is unaffected — a coarser grid
/// just returns more candidates).
pub const MAX_CELLS_PER_ATOM: usize = 8;

/// The `j` range of the enumeration, named after the loop it reproduces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairOrder {
    /// `for i in 0..nat { for j in (i + 1)..nat { … } }` — the molecular
    /// repulsion energy/gradient loop (each unordered pair once).
    UpperStrict,
    /// `for i in 0..nat { for j in i..nat { … } }` — the periodic repulsion
    /// MATRIX loop (the `i == j` diagonal carries the self-images).
    UpperInclusive,
    /// `for i in 0..nat { for j in 0..nat { … } }` — the periodic repulsion
    /// gradient/stress and both D4 pairwise loops (each ordered pair, `½` per
    /// term).
    FullOrdered,
}

/// What happens at `i == j`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfPairs {
    /// `i == j` is never enumerated — the molecular convention (`r = 0` is the
    /// self-interaction).
    Excluded,
    /// `i == j` is enumerated for every image EXCEPT the home cell — the
    /// periodic convention (`Σ_{T≠0} k(|T|)` on the diagonal).
    ImagesExceptHome,
}

/// One in-range image of one ordered pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeighborImage {
    /// Index into the `images` slice the list was built with (so a consumer
    /// that needs `n` or the translation reads them from its own slice).
    pub image: usize,
    /// `r_i − r_j + T`, computed as `(r_i − r_j) + T` — the same expression,
    /// in the same order, the `O(N²)` loops use.
    pub delta: [f64; 3],
    /// `|delta|` via [`crate::molecule::norm`].
    pub distance: f64,
}

/// One enumerated `(i, j, image)` triple — the flat form
/// ([`PairNeighborList::pairs`]) the gates compare against brute force.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeighborPair {
    /// Row atom.
    pub i: usize,
    /// Column atom.
    pub j: usize,
    /// The image.
    pub neighbor: NeighborImage,
}

/// The uniform bin grid over the atoms' own bounding box.
#[derive(Debug)]
struct CellGrid {
    origin: [f64; 3],
    inv_size: [f64; 3],
    counts: [usize; 3],
    /// `starts[c]..starts[c + 1]` indexes `order` for cell `c`.
    starts: Vec<usize>,
    /// Atom indices, grouped by cell and ASCENDING within each cell (which is
    /// what lets the per-row sort be cheap, though the sort does not rely on
    /// it).
    order: Vec<u32>,
}

impl CellGrid {
    fn build(positions: &[[f64; 3]], cutoff: f64) -> Self {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for position in positions {
            for axis in 0..3 {
                min[axis] = min[axis].min(position[axis]);
                max[axis] = max[axis].max(position[axis]);
            }
        }
        if positions.is_empty() {
            min = [0.0; 3];
            max = [0.0; 3];
        }
        // Cell edge >= cutoff along every axis, so the 3x3x3 neighbourhood of
        // a cell covers every point within `cutoff` of anything in it.
        let mut counts = [1usize; 3];
        if cutoff.is_finite() && cutoff > 0.0 {
            for axis in 0..3 {
                let extent = max[axis] - min[axis];
                let n = (extent / cutoff).floor();
                counts[axis] = if n.is_finite() && n >= 1.0 {
                    // `n` is bounded by extent/cutoff; clamp before the cast so
                    // a pathological geometry cannot produce a huge grid.
                    (n as usize).min(1 << 20)
                } else {
                    1
                };
            }
        }
        // Coarsen uniformly if the grid would dwarf the atom count.
        let cap = positions.len().max(1).saturating_mul(MAX_CELLS_PER_ATOM);
        while counts[0]
            .saturating_mul(counts[1])
            .saturating_mul(counts[2])
            > cap
        {
            let axis = (0..3).max_by_key(|&a| counts[a]).unwrap_or(0);
            if counts[axis] <= 1 {
                break;
            }
            counts[axis] = counts[axis].div_ceil(2);
        }
        let mut size = [1.0f64; 3];
        for axis in 0..3 {
            let extent = max[axis] - min[axis];
            // A degenerate axis (all atoms coplanar) keeps one cell; the size
            // is then irrelevant but must not be zero.
            size[axis] = if counts[axis] > 1 {
                extent / counts[axis] as f64
            } else {
                extent.max(1.0)
            };
        }
        let total = counts[0] * counts[1] * counts[2];
        let mut population = vec![0usize; total + 1];
        let inv_size = [1.0 / size[0], 1.0 / size[1], 1.0 / size[2]];
        let cell_of = |position: &[f64; 3]| -> usize {
            let mut index = 0usize;
            for axis in 0..3 {
                let raw = ((position[axis] - min[axis]) * inv_size[axis]).floor();
                let clamped = if raw.is_finite() {
                    (raw as i64).clamp(0, counts[axis] as i64 - 1) as usize
                } else {
                    0
                };
                index = index * counts[axis] + clamped;
            }
            index
        };
        for position in positions {
            population[cell_of(position) + 1] += 1;
        }
        for c in 0..total {
            population[c + 1] += population[c];
        }
        let starts = population.clone();
        let mut cursor = population;
        let mut order = vec![0u32; positions.len()];
        for (atom, position) in positions.iter().enumerate() {
            let cell = cell_of(position);
            order[cursor[cell]] = atom as u32;
            cursor[cell] += 1;
        }
        Self {
            origin: min,
            inv_size,
            counts,
            starts,
            order,
        }
    }

    /// The inclusive cell-index range along `axis` that can hold a point
    /// within `cutoff` of `coordinate`, or `None` when the whole band lies
    /// outside the grid (the `O(1)` image rejection).
    ///
    /// # Why the band is widened by one cell
    ///
    /// The band must never EXCLUDE a cell that holds an in-range atom, or the
    /// enumeration silently loses a pair. Two things make the exact band
    /// fragile at its edges:
    ///
    /// 1. The grid's last cell is CLOSED at the top — [`CellGrid::build`]
    ///    clamps a point sitting exactly on `max` into it — while a band
    ///    computed from `floor` treats every cell as half-open. A separation
    ///    of exactly `cutoff` then falls off the end, and that is not a
    ///    hypothetical: the strict bit-parity water crystal is a `10 bohr`
    ///    cubic cell with a `50 bohr` repulsion cutoff, so `|T| = 50.0`
    ///    EXACTLY at `T = (±5, 0, 0)` and the `r ≤ cutoff` test accepts it.
    ///    Two self-image pairs went missing before this was widened.
    /// 2. `fl(coordinate − cutoff)` rounds, so the band edge can land a
    ///    fraction of an ulp on the wrong side of an atom that the exact
    ///    comparison keeps.
    ///
    /// One cell of slack removes both, at the price of scanning `3×3×3`
    /// instead of `2×2×2` cells; the exact `distance ≤ cutoff` test
    /// downstream is what actually decides membership, so slack can only cost
    /// time, never change the answer.
    fn axis_range(&self, axis: usize, coordinate: f64, cutoff: f64) -> Option<(usize, usize)> {
        let last = self.counts[axis] as i64 - 1;
        let lo_raw = ((coordinate - cutoff - self.origin[axis]) * self.inv_size[axis]).floor();
        let hi_raw = ((coordinate + cutoff - self.origin[axis]) * self.inv_size[axis]).floor();
        if !(lo_raw.is_finite() && hi_raw.is_finite()) {
            return Some((0, last.max(0) as usize));
        }
        // `lo_raw`/`hi_raw` are bounded by the grid geometry; the saturating
        // casts keep a pathological magnitude from wrapping.
        let lo = (lo_raw.max(-4.0e18) as i64).saturating_sub(1);
        let hi = (hi_raw.min(4.0e18) as i64).saturating_add(1);
        if hi < 0 || lo > last {
            return None;
        }
        Some((lo.max(0) as usize, hi.min(last) as usize))
    }

    /// Every atom in the cells that can hold a point within `cutoff` of
    /// `query`, in cell order (the caller re-sorts).
    fn visit<F: FnMut(usize)>(&self, query: [f64; 3], cutoff: f64, mut visitor: F) {
        let Some((x0, x1)) = self.axis_range(0, query[0], cutoff) else {
            return;
        };
        let Some((y0, y1)) = self.axis_range(1, query[1], cutoff) else {
            return;
        };
        let Some((z0, z1)) = self.axis_range(2, query[2], cutoff) else {
            return;
        };
        for x in x0..=x1 {
            for y in y0..=y1 {
                let row = (x * self.counts[1] + y) * self.counts[2];
                for z in z0..=z1 {
                    let cell = row + z;
                    for &atom in &self.order[self.starts[cell]..self.starts[cell + 1]] {
                        visitor(atom as usize);
                    }
                }
            }
        }
    }
}

/// The cell list over one atom set, one image set and one cutoff.
///
/// Build it once per pair term (the grid is `O(N)` to build) and walk it with
/// [`Self::for_each_pair`]; see the module docs for the order guarantee.
#[derive(Debug)]
pub struct PairNeighborList<'a> {
    positions: &'a [[f64; 3]],
    images: &'a [LatticeImage],
    cutoff: f64,
    order: PairOrder,
    self_pairs: SelfPairs,
    grid: CellGrid,
}

impl<'a> PairNeighborList<'a> {
    /// A PERIODIC list over the images the caller already enumerated with
    /// [`super::lattice_translations_within`] — pass that slice verbatim so
    /// the image set and its order are exactly today's.
    ///
    /// # Errors
    ///
    /// [`GxtbError::InvalidInput`] for a negative or NaN cutoff (an infinite
    /// cutoff IS allowed: it is how the molecular D4 loop, which applies none,
    /// is expressed).
    pub fn new(
        positions: &'a [[f64; 3]],
        images: &'a [LatticeImage],
        cutoff: f64,
        order: PairOrder,
        self_pairs: SelfPairs,
    ) -> Result<Self> {
        if cutoff.is_nan() || cutoff < 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "neighbour-list cutoff must be non-negative (infinite is allowed), got {cutoff}"
            )));
        }
        for position in positions {
            if !position.iter().all(|value| value.is_finite()) {
                return Err(GxtbError::InvalidInput(
                    "neighbour list requires finite atom positions".to_string(),
                ));
            }
        }
        let grid = CellGrid::build(positions, cutoff);
        Ok(Self {
            positions,
            images,
            cutoff,
            order,
            self_pairs,
            grid,
        })
    }

    /// A MOLECULAR list: the home image only, `i == j` excluded.
    pub fn molecular(
        positions: &'a [[f64; 3]],
        cutoff: f64,
        order: PairOrder,
    ) -> Result<PairNeighborList<'a>> {
        Self::new(positions, &HOME_IMAGE, cutoff, order, SelfPairs::Excluded)
    }

    /// The atom count the list was built over.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether the list is over zero atoms.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Whether column `j` belongs to row `i` under this list's [`PairOrder`] —
    /// the ONE place the `j` range is spelled, read by both the cell walk and
    /// the brute-force reference so they cannot disagree about it.
    fn accepts_column(&self, i: usize, j: usize) -> bool {
        match self.order {
            PairOrder::UpperStrict => j > i,
            PairOrder::UpperInclusive => j >= i,
            PairOrder::FullOrdered => true,
        }
    }

    /// Walk the pairs in the `O(N²)` loops' exact order, handing each ordered
    /// `(i, j)` its in-range images as one slice (ascending image index).
    ///
    /// Pairs with NO image in range are not visited at all — that is the whole
    /// point — so a consumer that must do something for every `(i, j)`
    /// regardless of distance (a parameter validation, say) keeps its own
    /// loop.
    pub fn for_each_pair<F>(&self, mut on_pair: F) -> Result<()>
    where
        F: FnMut(usize, usize, &[NeighborImage]) -> Result<()>,
    {
        let nat = self.positions.len();
        // Reused across rows so the walk allocates O(max row) once.
        let mut candidates: Vec<(u32, u32, NeighborImage)> = Vec::new();
        for i in 0..nat {
            candidates.clear();
            let ri = self.positions[i];
            for (image_index, image) in self.images.iter().enumerate() {
                let t = image.translation;
                let query = [ri[0] + t[0], ri[1] + t[1], ri[2] + t[2]];
                self.grid.visit(query, self.cutoff, |j| {
                    if !self.accepts_column(i, j) {
                        return;
                    }
                    if i == j {
                        match self.self_pairs {
                            SelfPairs::Excluded => return,
                            SelfPairs::ImagesExceptHome => {
                                if image.is_home() {
                                    return;
                                }
                            }
                        }
                    }
                    // EXACTLY the production arithmetic: `(r_i − r_j) + T`,
                    // then `norm`. Anything else risks a different last bit in
                    // the comparison below.
                    let rj = self.positions[j];
                    let delta = [
                        (ri[0] - rj[0]) + t[0],
                        (ri[1] - rj[1]) + t[1],
                        (ri[2] - rj[2]) + t[2],
                    ];
                    let distance = norm(delta);
                    if distance <= 1.0e-14 || distance > self.cutoff {
                        return;
                    }
                    candidates.push((
                        j as u32,
                        image_index as u32,
                        NeighborImage {
                            image: image_index,
                            delta,
                            distance,
                        },
                    ));
                });
            }
            // The ORDER guarantee: `(j, image_index)` ascending is exactly the
            // sequence `for j { for image { } }` produces, and the key is
            // unique per candidate so the sort is total.
            candidates.sort_unstable_by_key(|(j, image, _)| (*j, *image));
            let mut start = 0usize;
            while start < candidates.len() {
                let j = candidates[start].0;
                let mut end = start + 1;
                while end < candidates.len() && candidates[end].0 == j {
                    end += 1;
                }
                // A short-lived contiguous view of this pair's images. The
                // tuple layout forces a copy; it is `end − start` entries, i.e.
                // the images of ONE pair, never `3N`-scaling.
                let row: Vec<NeighborImage> = candidates[start..end]
                    .iter()
                    .map(|(_, _, neighbor)| *neighbor)
                    .collect();
                on_pair(i, j as usize, &row)?;
                start = end;
            }
        }
        Ok(())
    }

    /// The flat `(i, j, image)` list, in enumeration order — the form the
    /// gates compare against brute force. Allocates the whole pair list, so
    /// production code walks [`Self::for_each_pair`] instead.
    pub fn pairs(&self) -> Result<Vec<NeighborPair>> {
        let mut out = Vec::new();
        self.for_each_pair(|i, j, images| {
            for neighbor in images {
                out.push(NeighborPair {
                    i,
                    j,
                    neighbor: *neighbor,
                });
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// The BRUTE-FORCE enumeration this list must reproduce — the `O(N²·n_T)`
    /// triple loop, written once, kept as the gate reference (design §12 (neighbour lists):
    /// "keep the `O(N²)` loops as the gate reference").
    #[cfg(test)]
    pub(crate) fn brute_force(&self) -> Vec<NeighborPair> {
        let nat = self.positions.len();
        let mut out = Vec::new();
        for i in 0..nat {
            for j in (0..nat).filter(|j| self.accepts_column(i, *j)) {
                let ri = self.positions[i];
                let rj = self.positions[j];
                for (image_index, image) in self.images.iter().enumerate() {
                    if i == j {
                        match self.self_pairs {
                            SelfPairs::Excluded => continue,
                            SelfPairs::ImagesExceptHome => {
                                if image.is_home() {
                                    continue;
                                }
                            }
                        }
                    }
                    let t = image.translation;
                    let delta = [
                        (ri[0] - rj[0]) + t[0],
                        (ri[1] - rj[1]) + t[1],
                        (ri[2] - rj[2]) + t[2],
                    ];
                    let distance = norm(delta);
                    if distance <= 1.0e-14 || distance > self.cutoff {
                        continue;
                    }
                    out.push(NeighborPair {
                        i,
                        j,
                        neighbor: NeighborImage {
                            image: image_index,
                            delta,
                            distance,
                        },
                    });
                }
            }
        }
        out
    }
}

/// The images a periodic pair term needs, for callers that hold a
/// [`Lattice`] and the atoms — the same call
/// [`super::lattice_translations_within`] + [`super::pair_margin`] pair every
/// consumer makes today, kept together so the neighbour list and the loop it
/// replaces can never be built over different image sets.
pub fn pair_images(
    lattice: &Lattice,
    positions: &[[f64; 3]],
    cutoff: f64,
) -> Result<Vec<LatticeImage>> {
    let margin = super::neighbors::pair_margin_positions(lattice, positions);
    super::lattice_translations_within(lattice, cutoff, margin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::CoordinateUnit;

    /// A deterministic pseudo-random 60-atom cloud (xorshift64*, so the
    /// fixture is reproducible from the seed alone).
    fn random_cloud(n: usize, box_bohr: f64, seed: u64) -> Vec<[f64; 3]> {
        let mut state = seed | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| [next() * box_bohr, next() * box_bohr, next() * box_bohr])
            .collect()
    }

    fn assert_same_order(label: &str, list: &PairNeighborList<'_>) {
        let fast = list.pairs().expect("cell-list pairs");
        let slow = list.brute_force();
        println!(
            "{label}: cell list {} pairs, brute force {} pairs",
            fast.len(),
            slow.len()
        );
        assert!(
            !slow.is_empty(),
            "{label}: the brute-force enumeration is empty — the gate would be vacuous"
        );
        assert_eq!(
            fast.len(),
            slow.len(),
            "{label}: pair COUNT differs (cell list {} vs brute force {})",
            fast.len(),
            slow.len()
        );
        for (index, (a, b)) in fast.iter().zip(slow.iter()).enumerate() {
            assert_eq!((a.i, a.j), (b.i, b.j), "{label}: pair {index} atoms differ");
            assert_eq!(
                a.neighbor.image, b.neighbor.image,
                "{label}: pair {index} ({}, {}) image differs",
                a.i, a.j
            );
            // Bit equality, not a tolerance: the two routes evaluate the SAME
            // expression, so anything else means the arithmetic drifted.
            for axis in 0..3 {
                assert_eq!(
                    a.neighbor.delta[axis].to_bits(),
                    b.neighbor.delta[axis].to_bits(),
                    "{label}: pair {index} delta[{axis}] differs"
                );
            }
            assert_eq!(
                a.neighbor.distance.to_bits(),
                b.neighbor.distance.to_bits(),
                "{label}: pair {index} distance differs"
            );
        }
    }

    /// design §12 (neighbour lists) gate (c): every pair, every image, SAME ORDER as the
    /// `O(N²)` loop — on a random 60-atom molecule and on a 3×2×2 NaCl
    /// supercell, over all three `j` ranges.
    #[test]
    fn the_cell_list_reproduces_the_brute_force_order() {
        // --- molecular: 60 atoms in a 30-bohr box ---------------------------
        let cloud = random_cloud(60, 30.0, 0x9E3779B97F4A7C15);
        for cutoff in [4.0_f64, 10.0, 50.0] {
            for order in [
                PairOrder::UpperStrict,
                PairOrder::UpperInclusive,
                PairOrder::FullOrdered,
            ] {
                let list =
                    PairNeighborList::new(&cloud, &HOME_IMAGE, cutoff, order, SelfPairs::Excluded)
                        .expect("molecular list");
                assert_same_order(&format!("60-atom cloud, cutoff {cutoff}, {order:?}"), &list);
            }
        }
        // An infinite cutoff (the molecular D4 convention: no cutoff at all)
        // must still enumerate every ordered pair, in order.
        let all = PairNeighborList::new(
            &cloud,
            &HOME_IMAGE,
            f64::INFINITY,
            PairOrder::FullOrdered,
            SelfPairs::Excluded,
        )
        .expect("unbounded list");
        assert_same_order("60-atom cloud, unbounded", &all);
        assert_eq!(all.pairs().expect("pairs").len(), 60 * 59);

        // --- periodic: a 3x2x2 NaCl supercell -------------------------------
        let conventional = nacl_conventional().expect("NaCl fixture");
        let supercell = crate::periodic::supercell(&conventional, [3, 2, 2]).expect("3x2x2");
        let positions: Vec<[f64; 3]> = supercell.atoms().iter().map(|atom| atom.position).collect();
        let cell = supercell.cell().expect("periodic");
        for cutoff in [8.0_f64, 20.0] {
            let images = pair_images(cell, &positions, cutoff).expect("images");
            for (order, self_pairs) in [
                (PairOrder::UpperInclusive, SelfPairs::ImagesExceptHome),
                (PairOrder::FullOrdered, SelfPairs::ImagesExceptHome),
                (PairOrder::UpperStrict, SelfPairs::Excluded),
            ] {
                let list = PairNeighborList::new(&positions, &images, cutoff, order, self_pairs)
                    .expect("periodic list");
                assert_same_order(
                    &format!(
                        "NaCl 3x2x2 ({} atoms, {} images), cutoff {cutoff}, {order:?}",
                        positions.len(),
                        images.len()
                    ),
                    &list,
                );
            }
        }
    }

    /// The 8-atom conventional rocksalt NaCl cube at `a = 10.6586 bohr` — the
    /// same lattice constant `tools/scaling_probe.rs` builds its periodic
    /// fixtures from (that one lives in the example crate, which the library
    /// cannot depend on).
    fn nacl_conventional() -> crate::error::Result<crate::molecule::Molecule> {
        use crate::molecule::Atom;
        use crate::periodic::Lattice;
        let a = 10.658_6_f64;
        let h = a / 2.0;
        let mut atoms = Vec::new();
        for (z, base) in [(11u8, [0.0, 0.0, 0.0]), (17u8, [h, 0.0, 0.0])] {
            for shift in [[0.0, 0.0, 0.0], [0.0, h, h], [h, 0.0, h], [h, h, 0.0]] {
                atoms.push(Atom {
                    atomic_number: z,
                    position: [base[0] + shift[0], base[1] + shift[1], base[2] + shift[2]],
                });
            }
        }
        Ok(
            crate::molecule::Molecule::new(atoms, 0)?.with_cell(Lattice::new([
                [a, 0.0, 0.0],
                [0.0, a, 0.0],
                [0.0, 0.0, a],
            ])?),
        )
    }

    /// The regime the strict bit-parity fixtures live in and the NaCl sweep
    /// above does not reach: FEW atoms, a SMALL cell and a cutoff many cells
    /// wide, so the image list is thousands long while only a handful of
    /// images can reach anything. This is where an over-eager image rejection
    /// would drop the far `1/r⁶` tail of the D4 sum — the water-crystal
    /// fixture's `10 bohr` cell with the production 50/60-bohr cutoffs.
    #[test]
    fn many_images_over_a_small_cell_reproduce_the_brute_force_order() {
        let water =
            crate::molecule::Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom)
                .expect("water");
        let crystal = water.with_cell(
            Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).expect("cell"),
        );
        let positions: Vec<[f64; 3]> = crystal.atoms().iter().map(|a| a.position).collect();
        let cell = crystal.cell().expect("periodic");
        for cutoff in [50.0_f64, 60.0] {
            let images = pair_images(cell, &positions, cutoff).expect("images");
            for (order, self_pairs) in [
                (PairOrder::UpperInclusive, SelfPairs::ImagesExceptHome),
                (PairOrder::FullOrdered, SelfPairs::ImagesExceptHome),
            ] {
                let list = PairNeighborList::new(&positions, &images, cutoff, order, self_pairs)
                    .expect("list");
                assert_same_order(
                    &format!(
                        "water crystal (3 atoms, {} images), cutoff {cutoff}, {order:?}",
                        images.len()
                    ),
                    &list,
                );
            }
        }
    }

    /// The grid must not change the answer when it degenerates to one cell
    /// (cutoff larger than the box) — the regime the production 50-bohr
    /// repulsion cutoff puts a small molecule in.
    #[test]
    fn a_cutoff_larger_than_the_box_degenerates_to_the_full_loop() {
        let water =
            crate::molecule::Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom)
                .expect("water");
        let positions: Vec<[f64; 3]> = water.atoms().iter().map(|a| a.position).collect();
        let list =
            PairNeighborList::molecular(&positions, 50.0, PairOrder::UpperStrict).expect("list");
        let pairs = list.pairs().expect("pairs");
        assert_eq!(pairs.len(), 3, "water has 3 unordered pairs");
        assert_same_order("water, 50 bohr", &list);
    }

    /// Zero atoms and a zero cutoff are enumerations, not errors; a NaN or
    /// negative cutoff is refused as a statement about the ARGUMENT.
    #[test]
    fn degenerate_inputs_are_handled_explicitly() {
        let empty: Vec<[f64; 3]> = Vec::new();
        let list = PairNeighborList::molecular(&empty, 5.0, PairOrder::FullOrdered).expect("empty");
        assert!(list.is_empty());
        assert!(list.pairs().expect("pairs").is_empty());

        let two = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let zero = PairNeighborList::molecular(&two, 0.0, PairOrder::UpperStrict).expect("zero");
        assert!(zero.pairs().expect("pairs").is_empty());

        assert!(PairNeighborList::molecular(&two, -1.0, PairOrder::UpperStrict).is_err());
        assert!(PairNeighborList::molecular(&two, f64::NAN, PairOrder::UpperStrict).is_err());
    }
}
