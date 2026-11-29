// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Lattice-translation enumeration for real-space lattice sums
//! (`src/periodic/THEORY.md` §2).
//!
//! Every periodic pair term is written as
//! `Σ_T Σ_{ij} kernel(|r_i − r_j + T|)` with a per-pair distance check
//! downstream; this module supplies the FINITE set of translations `T` that
//! can possibly satisfy `|r_i − r_j + T| ≤ cutoff` for HOME-CELL (wrapped)
//! positions. Bound: with fractional separations in `(−1, 1)³`,
//! `|Σ_i (Δf_i + n_i) a_i| ≥ h_i (|n_i| − 1)` for each axis (`h_i` the
//! perpendicular cell widths), so `|n_i| ≤ floor(cutoff / h_i) + 1` is
//! rigorous. Consumers must wrap positions into the home cell (or pass an
//! explicit `margin` covering the spread outside it).

use super::lattice::Lattice;
use crate::error::{GxtbError, Result};
use crate::molecule::Atom;

/// One lattice image: the integer triple and its Cartesian translation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatticeImage {
    pub n: [i32; 3],
    pub translation: [f64; 3],
}

impl LatticeImage {
    /// The home cell `T = 0`.
    pub fn is_home(&self) -> bool {
        self.n == [0, 0, 0]
    }
}

/// All lattice translations that can bring a wrapped-position pair within
/// `cutoff` (Bohr). `margin` widens the bound for positions that stray
/// outside the home cell (pass `0.0` for wrapped positions). The home cell
/// `T = 0` is always FIRST; the remaining images follow in a deterministic
/// lexicographic order (reproducible reductions).
///
/// Honours the lattice's [`Periodicity`](super::lattice::Periodicity): a
/// non-periodic axis contributes only `n = 0` (THEORY.md §13.1), so every
/// real-space lattice sum in the crate — repulsion, CN, D4, the SR halves of
/// the γ2/AES Ewald splits, EEQ-BC, the band folds, ACP, H0-anisotropy, the
/// Hessian image walks — sees a slab as a slab through this one function. The
/// Ewald evaluators are the deliberate exception and call
/// [`lattice_translations_within_bulk`].
pub fn lattice_translations_within(
    lattice: &Lattice,
    cutoff: f64,
    margin: f64,
) -> Result<Vec<LatticeImage>> {
    translations_within_mask(lattice, cutoff, margin, lattice.periodicity().axes())
}

/// [`lattice_translations_within`] over ALL three axes regardless of the
/// lattice's periodicity mask. For the Ewald real-space sums ONLY: an Ewald
/// split is one identity `Σ_T 1/|r+T| = Σ_T erfc(α|r+T|)/|r+T| + (reciprocal)`
/// whose two halves must run over the same lattice, and the reciprocal half is
/// built on the 3D reciprocal cell. Masking the real-space half alone would
/// drop `erfc(α|r+T|)/|r+T|` for the stack images while the reciprocal half
/// keeps their Gaussian-smeared charges — an `O(erfc(α L_vac))` error that is
/// NOT the slab answer either. The 3D stack this produces is what
/// [`super::reduced`] measures and gates.
pub fn lattice_translations_within_bulk(
    lattice: &Lattice,
    cutoff: f64,
    margin: f64,
) -> Result<Vec<LatticeImage>> {
    translations_within_mask(lattice, cutoff, margin, [true; 3])
}

fn translations_within_mask(
    lattice: &Lattice,
    cutoff: f64,
    margin: f64,
    periodic: [bool; 3],
) -> Result<Vec<LatticeImage>> {
    let enumeration = translations_iter_with_mask(lattice, cutoff, margin, periodic)?;
    let capacity = enumeration.len();
    let mut images = Vec::new();
    images.try_reserve_exact(capacity).map_err(|error| {
        GxtbError::InvalidInput(format!(
            "cannot allocate {capacity} lattice translations: {error}"
        ))
    })?;
    images.extend(enumeration);
    Ok(images)
}

/// Allocation-free enumeration in the same home-first, lexicographic order
/// as [`lattice_translations_within`]. Cloning restarts a remaining iterator
/// without copying an image array; each yielded translation uses the same
/// lattice arithmetic as the collected API.
#[derive(Clone)]
pub struct LatticeTranslations<'a> {
    lattice: &'a Lattice,
    bounds: [i32; 3],
    index: usize,
    count: usize,
    home_index: usize,
}

impl Iterator for LatticeTranslations<'_> {
    type Item = LatticeImage;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index == self.count {
            return None;
        }
        let index = self.index;
        self.index += 1;
        if index == 0 {
            return Some(LatticeImage {
                n: [0; 3],
                translation: [0.0; 3],
            });
        }
        let mut flat = index - 1;
        if flat >= self.home_index {
            flat += 1;
        }
        let mut n = [0; 3];
        for axis in (0..3).rev() {
            let width = 2 * self.bounds[axis] as usize + 1;
            n[axis] = (flat % width) as i32 - self.bounds[axis];
            flat /= width;
        }
        Some(LatticeImage {
            n,
            translation: self.lattice.translation(n),
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.count - self.index;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for LatticeTranslations<'_> {}
impl std::iter::FusedIterator for LatticeTranslations<'_> {}

/// Stream translations with the lattice's periodicity mask and the same
/// range validation as the collected API.
pub fn lattice_translations_iter(
    lattice: &Lattice,
    cutoff: f64,
    margin: f64,
) -> Result<LatticeTranslations<'_>> {
    translations_iter_with_mask(lattice, cutoff, margin, lattice.periodicity().axes())
}

/// Stream all three periodic axes for the real-space Ewald half.
pub fn lattice_translations_iter_bulk(
    lattice: &Lattice,
    cutoff: f64,
    margin: f64,
) -> Result<LatticeTranslations<'_>> {
    translations_iter_with_mask(lattice, cutoff, margin, [true; 3])
}

fn translations_iter_with_mask(
    lattice: &Lattice,
    cutoff: f64,
    margin: f64,
    periodic: [bool; 3],
) -> Result<LatticeTranslations<'_>> {
    if !(cutoff.is_finite() && cutoff >= 0.0 && margin.is_finite() && margin >= 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "lattice translation cutoff/margin must be finite and non-negative, got {cutoff}/{margin}"
        )));
    }
    let widths = lattice.perpendicular_widths();
    let reach = cutoff + margin;
    let mut bounds = [0i32; 3];
    for axis in 0..3 {
        if !periodic[axis] {
            // A vacuum axis has no images: only n = 0 (THEORY.md §13.1).
            bounds[axis] = 0;
            continue;
        }
        let extent = (reach / widths[axis]).floor() + 1.0;
        if !extent.is_finite() || extent > i32::MAX as f64 {
            return Err(GxtbError::InvalidInput(format!(
                "lattice translation range overflow: cutoff {reach} bohr vs cell width {}",
                widths[axis]
            )));
        }
        bounds[axis] = extent as i32;
    }

    let capacity = bounds
        .iter()
        .try_fold(1_usize, |count, &bound| {
            count.checked_mul(2 * bound as usize + 1)
        })
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "lattice translation count exceeds the addressable range".to_string(),
            )
        })?;
    // A pathological unwrapped geometry or nearly collapsed cell can request
    // billions of images. Refuse that enumeration before allocating; never
    // truncate a lattice sum or abort the process on an oversized request.
    if capacity > 10_000_000 {
        return Err(GxtbError::InvalidInput(format!(
            "lattice translation enumeration requires {capacity} images (limit 10000000); \
             check the cell widths, cutoff and unwrapped coordinate spread"
        )));
    }
    Ok(LatticeTranslations {
        lattice,
        bounds,
        index: 0,
        count: capacity,
        home_index: capacity / 2,
    })
}

/// Cartesian margin covering atom positions that stray outside the home
/// cell, for [`lattice_translations_within`]: with per-axis fractional spans
/// `S_a = max_i f_a(i) − min_i f_a(i)`, pair separations obey
/// `Δf_a ∈ [−S_a, S_a]`, so any span beyond the wrapped bound `S_a ≤ 1`
/// widens the translation range by `(S_a − 1)·h_a`. Wrapped (or single-cell)
/// geometries give `0.0`.
pub fn pair_margin(lattice: &Lattice, atoms: &[Atom]) -> f64 {
    pair_margin_iter(lattice, atoms.iter().map(|atom| atom.position))
}

/// [`pair_margin`] for raw position arrays. Only PERIODIC axes contribute:
/// along a vacuum axis there are no images to reach, so the atoms' spread
/// there (which may well exceed the cell — a chain's transverse extent is
/// unrelated to its padding) must not widen the in-plane ranges.
pub fn pair_margin_positions(lattice: &Lattice, positions: &[[f64; 3]]) -> f64 {
    pair_margin_iter(lattice, positions.iter().copied())
}

fn pair_margin_iter(lattice: &Lattice, positions: impl Iterator<Item = [f64; 3]>) -> f64 {
    let mut min_f = [f64::INFINITY; 3];
    let mut max_f = [f64::NEG_INFINITY; 3];
    for position in positions {
        let f = lattice.fractional_from_cartesian(position);
        for axis in 0..3 {
            min_f[axis] = min_f[axis].min(f[axis]);
            max_f[axis] = max_f[axis].max(f[axis]);
        }
    }
    let widths = lattice.perpendicular_widths();
    let periodic = lattice.periodicity().axes();
    let mut margin = 0.0_f64;
    for axis in 0..3 {
        if !periodic[axis] {
            continue;
        }
        let span = (max_f[axis] - min_f[axis]).max(0.0);
        margin = margin.max((span - 1.0).max(0.0) * widths[axis]);
    }
    margin
}

/// TEST SUPPORT: the smallest `| |r_ij + T| − r_c |` over every HARD real-space
/// cutoff `r_c` of the periodic production sums and every image pair joining
/// a MOVING atom to a static one — the widest displacement window (per moving
/// atom, `|dr/dx| ≤ 1`) in which no pair enters or leaves any of those sums.
///
/// History: previously the AES short-range image sum kept its `1/r⁴` /
/// `1/r⁵` channels undamped up to a hard 40-bohr cutoff, and the AES moment
/// blocks and the band `S`/`H0` images stopped at fixed 25 / 40 bohr inside
/// the overlap-screen radius of diffuse shells, so the PES jumped at a
/// crossing (~1e-8 / ~1e-7) and a central difference across one read
/// `jump / h`. An earlier change took those three out of this list: the short-range
/// difference is switched to zero (C⁴, `formula::multipole::aes_sr_switch`)
/// and the two image caps sit at the basis's overlap-screen radius
/// (`integrals::periodic_band::overlap_screen_radius`), where a pair crossing
/// moves a value by at most the screen tolerance. What remains are the
/// cutoffs of the EEQ-BC, q-vSZP basis CN and g-xTB erf CN pair sums, whose
/// kernels are below 1e-100 there — listed so that a gate can still prove it
/// crosses nothing, not because they are known to move anything.
/// Pairs between two moving atoms (images of one atom moved together) keep
/// their distance and are skipped. `moving` lists atom indices of
/// `molecule`, which must carry a cell.
#[cfg(test)]
pub(crate) fn hard_cutoff_crossing_margin(
    molecule: &crate::molecule::Molecule,
    moving: &[usize],
) -> f64 {
    let cutoffs = [
        crate::formula::eeqbc::EEQBC_PERIODIC_CUTOFF,
        crate::integrals::QVSZP_BASIS_CN_PERIODIC_CUTOFF,
        crate::coordination::GXTB_ERF_CN_CUTOFF,
    ];
    let reach = cutoffs.iter().copied().fold(0.0f64, f64::max) + 1.0;
    let cell = molecule
        .cell()
        .expect("the crossing margin is a periodic notion");
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let images = lattice_translations_within(cell, reach, pair_margin_positions(cell, &positions))
        .expect("images");
    let mut margin = f64::INFINITY;
    for &atom in moving {
        for other in 0..molecule.len() {
            if moving.contains(&other) {
                continue;
            }
            for image in &images {
                let t = image.translation;
                let d: f64 = (0..3)
                    .map(|k| {
                        let x = positions[atom][k] - positions[other][k] + t[k];
                        x * x
                    })
                    .sum::<f64>()
                    .sqrt();
                for cutoff in cutoffs {
                    margin = margin.min((d - cutoff).abs());
                }
            }
        }
    }
    margin
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::norm;

    fn cubic(a: f64) -> Lattice {
        Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic")
    }

    #[test]
    fn home_cell_first_and_unique() {
        let images = lattice_translations_within(&cubic(8.0), 20.0, 0.0).expect("images");
        assert!(images[0].is_home());
        let homes = images.iter().filter(|image| image.is_home()).count();
        assert_eq!(homes, 1);
    }

    #[test]
    fn streamed_images_match_independent_nested_loops_including_reduced_axes() {
        for axes in [[true; 3], [true, true, false], [true, false, false]] {
            let lattice = Lattice::with_periodicity(
                *cubic(8.0).vectors(),
                crate::periodic::Periodicity::new(axes).unwrap(),
            )
            .unwrap();
            let mut expected = vec![LatticeImage {
                n: [0; 3],
                translation: [0.0; 3],
            }];
            let b = axes.map(|periodic| if periodic { 3 } else { 0 });
            for i in -b[0]..=b[0] {
                for j in -b[1]..=b[1] {
                    for k in -b[2]..=b[2] {
                        let n = [i, j, k];
                        if n != [0; 3] {
                            expected.push(LatticeImage {
                                n,
                                translation: lattice.translation(n),
                            });
                        }
                    }
                }
            }
            let stream = lattice_translations_iter(&lattice, 20.0, 0.0).unwrap();
            assert_eq!(stream.len(), expected.len());
            assert_eq!(stream.collect::<Vec<_>>(), expected);
        }
        assert!(std::mem::size_of::<LatticeTranslations<'_>>() <= 64);
        assert!(lattice_translations_iter(&cubic(8.0), f64::MAX, f64::MAX).is_err());
    }

    #[test]
    fn cubic_range_matches_bound() {
        let a = 8.0;
        let cutoff = 20.0;
        let images = lattice_translations_within(&cubic(a), cutoff, 0.0).expect("images");
        // floor(20/8)+1 = 3 per axis -> (2*3+1)^3 images.
        assert_eq!(images.len(), 7 * 7 * 7);
    }

    /// The rigorous claim: every excluded translation T satisfies
    /// |Δr + T| > cutoff for ALL wrapped in-cell separations Δr — checked by
    /// brute force against a wider enumeration on a skewed cell.
    #[test]
    fn excluded_images_cannot_reach_cutoff() {
        let lattice =
            Lattice::new([[6.0, 0.0, 0.0], [3.0, 5.2, 0.0], [1.0, 1.3, 7.5]]).expect("triclinic");
        let cutoff = 14.0;
        let images = lattice_translations_within(&lattice, cutoff, 0.0).expect("images");
        let included: std::collections::HashSet<[i32; 3]> =
            images.iter().map(|image| image.n).collect();

        // Sample wrapped separations Δf ∈ (−1,1)³ on a grid; any translation
        // outside the included set must keep |Δr + T| > cutoff.
        let grid = [-0.99, -0.5, 0.0, 0.5, 0.99];
        for n1 in -6..=6 {
            for n2 in -6..=6 {
                for n3 in -6..=6 {
                    let n = [n1, n2, n3];
                    if included.contains(&n) {
                        continue;
                    }
                    let t = lattice.translation(n);
                    for &f1 in &grid {
                        for &f2 in &grid {
                            for &f3 in &grid {
                                let dr = lattice.cartesian_from_fractional([f1, f2, f3]);
                                let total = [dr[0] + t[0], dr[1] + t[1], dr[2] + t[2]];
                                assert!(
                                    norm(total) > cutoff,
                                    "excluded image {n:?} reaches within cutoff"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn margin_widens_range() {
        let a = 8.0;
        let no_margin = lattice_translations_within(&cubic(a), 8.1, 0.0).expect("images");
        let with_margin = lattice_translations_within(&cubic(a), 8.1, 8.0).expect("images");
        assert!(with_margin.len() > no_margin.len());
    }

    #[test]
    fn pathological_translation_counts_return_an_error_before_allocation() {
        let error = lattice_translations_within(&cubic(8.0), 20.0, 10000.0).unwrap_err();
        assert!(error.to_string().contains("enumeration requires"));
    }

    /// A vacuum axis contributes only `n = 0`; the bulk enumerator of the
    /// same rows ignores the mask; and the bulk mask reproduces the
    /// historical list exactly (same images, same order).
    #[test]
    fn vacuum_axes_emit_only_the_home_index() {
        use crate::molecule::Periodicity;
        let rows = [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]];
        let bulk = Lattice::new(rows).expect("bulk");
        let slab = Lattice::with_periodicity(rows, Periodicity::new([true, true, false]).unwrap())
            .expect("slab");
        let chain =
            Lattice::with_periodicity(rows, Periodicity::new([false, true, false]).unwrap())
                .expect("chain");
        let cutoff = 20.0;
        let bulk_images = lattice_translations_within(&bulk, cutoff, 0.0).expect("bulk");
        let slab_images = lattice_translations_within(&slab, cutoff, 0.0).expect("slab");
        let chain_images = lattice_translations_within(&chain, cutoff, 0.0).expect("chain");
        assert_eq!(bulk_images.len(), 7 * 7 * 7);
        assert_eq!(slab_images.len(), 7 * 7);
        assert_eq!(chain_images.len(), 7);
        assert!(slab_images.iter().all(|image| image.n[2] == 0));
        assert!(
            chain_images
                .iter()
                .all(|image| image.n[0] == 0 && image.n[2] == 0)
        );
        assert!(slab_images[0].is_home() && chain_images[0].is_home());
        // The bulk enumerator of a slab is the bulk list, image for image.
        let forced = lattice_translations_within_bulk(&slab, cutoff, 0.0).expect("forced");
        assert_eq!(forced, bulk_images);
        // The slab list is the bulk list filtered to n3 == 0, in the same order.
        let filtered: Vec<_> = bulk_images
            .iter()
            .copied()
            .filter(|image| image.n[2] == 0)
            .collect();
        assert_eq!(slab_images, filtered);
        // The margin ignores the spread along the vacuum axis.
        let spread = [[0.0, 0.0, -30.0], [1.0, 1.0, 30.0]];
        assert_eq!(pair_margin_positions(&slab, &spread), 0.0);
        assert!(pair_margin_positions(&bulk, &spread) > 0.0);
    }
}
