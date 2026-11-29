// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Band structure along a k path, and the density of states (PBC P3).
//!
//! # Where the bands come from
//!
//! The k-point SCF is a Born–von-Kármán SUPERCELL engine: the Fock matrix is
//! assembled at supercell size and only the diagonalization is k-split. Its
//! converged supercell Fock is block-circulant, so the home row of blocks
//! `F(T) = F_super[0, T]` (and likewise `S(T)`) is the complete real-space
//! representation on the torus. From those,
//!
//! ```text
//!   F(k) = Σ_T F(T) e^{i k·T},    S(k) = Σ_T S(T) e^{i k·T}
//! ```
//!
//! reproduce the SCF pencil on its folding grid. A finite placement of overlap
//! image sums need not remain positive definite between grid points. The
//! library report therefore unfolds the converged Gaussian overlap family
//! for off-grid metrics while retaining the torus Fock interpolation. The
//! explicit block interpolation functions use the supplied image family.
//!
//! # Sampling resolution
//!
//! Off the folding grid this is FOURIER INTERPOLATION on the torus, not an
//! independent calculation. Its resolution is set by the supercell: `T` runs
//! only over the `N₁×N₂×N₃` torus translations, so features finer than that
//! grid can resolve are not recovered by sampling k more densely — a 100-point
//! path through a `[2,2,2]` run shows smooth curves that carry no more
//! information than the 8 grid points do. The fix is a larger `--kpoints` grid,
//! never a finer path. This is stated in the CLI output as well, because a
//! smooth-looking band plot is exactly the kind of result that invites more
//! confidence than it earns.
//!
//! # High-symmetry labels
//!
//! Only `G`/`GAMMA` is accepted as a named point. Every other conventional
//! label (`X`, `M`, `K`, `L`, …) means DIFFERENT fractional coordinates
//! depending on the Bravais lattice and even on the cell setting, so accepting
//! them without a lattice-type analysis would silently plot the wrong path.
//! Explicit fractional coordinates are always accepted, with an optional label
//! purely for the axis ticks.

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::periodic::complex::{bloch_matrix, generalized_hermitian_eigen};
use crate::periodic::lattice::Lattice;

/// One vertex of a requested k path.
#[derive(Clone, Debug, PartialEq)]
pub struct KPathVertex {
    /// Axis-tick label, if the user supplied one.
    pub label: Option<String>,
    /// Coordinates in units of the reciprocal primitive vectors.
    pub fractional: [f64; 3],
}

/// A sampled k path: Cartesian k points plus the cumulative path length used as
/// the plot abscissa.
#[derive(Clone, Debug)]
pub struct KPath {
    pub kpoints_cartesian: Vec<[f64; 3]>,
    pub kpoints_fractional: Vec<[f64; 3]>,
    /// Cumulative |Δk| along the path (bohr⁻¹), same length as the points.
    pub distances: Vec<f64>,
    /// `(index into the point list, label)` for each labelled vertex.
    pub ticks: Vec<(usize, String)>,
}

/// Bands evaluated along a [`KPath`].
#[derive(Clone, Debug)]
pub struct BandStructure {
    pub path: KPath,
    /// `energies[point][band]`, ascending within a point (Eh).
    pub energies: Vec<Vec<f64>>,
    /// The SCF's BZ-global Fermi level (Eh); `NaN` if it was undefined.
    pub fermi_level: f64,
}

/// A broadened density of states on the SCF k grid.
#[derive(Clone, Debug)]
pub struct DensityOfStates {
    /// Energy grid (Eh).
    pub energies: Vec<f64>,
    /// States per Hartree per PRIMITIVE cell, spin-summed (so the integral over
    /// the occupied range is the electron count per primitive cell).
    pub values: Vec<f64>,
    pub fermi_level: f64,
}

/// Parse a k-path specification: vertices separated by `:`, each either
/// `f1,f2,f3` or `LABEL=f1,f2,f3`, with the bare label `G` (or `GAMMA`)
/// standing for the zone centre.
///
/// Example: `G:0.5,0,0:M=0.5,0.5,0:G`.
pub fn parse_k_path(spec: &str) -> Result<Vec<KPathVertex>> {
    let mut vertices = Vec::new();
    for (position, raw) in spec.split(':').enumerate() {
        let piece = raw.trim();
        if piece.is_empty() {
            return Err(GxtbError::InvalidInput(format!(
                "k path: empty vertex at position {} in '{spec}'",
                position + 1
            )));
        }
        let (label, coordinate_text) = match piece.split_once('=') {
            Some((label, rest)) => (Some(label.trim().to_string()), rest.trim()),
            None => (None, piece),
        };
        // A bare `G`/`GAMMA` is the one label whose coordinates are
        // lattice-independent, so it is the one we may resolve ourselves.
        let upper = coordinate_text.to_ascii_uppercase();
        if label.is_none() && (upper == "G" || upper == "GAMMA") {
            vertices.push(KPathVertex {
                label: Some("G".to_string()),
                fractional: [0.0; 3],
            });
            continue;
        }
        let numbers: Vec<&str> = coordinate_text.split(',').map(str::trim).collect();
        if numbers.len() != 3 {
            return Err(GxtbError::InvalidInput(format!(
                "k path vertex '{piece}': expected three comma-separated fractional \
                 coordinates (or the label G); conventional names like X / M / L are \
                 REFUSED because their coordinates depend on the Bravais lattice and \
                 cell setting, so accepting them would silently plot a different path"
            )));
        }
        let mut fractional = [0.0f64; 3];
        for (slot, text) in fractional.iter_mut().zip(numbers.iter()) {
            *slot = text.parse().map_err(|_| {
                GxtbError::InvalidInput(format!(
                    "k path vertex '{piece}': '{text}' is not a number"
                ))
            })?;
        }
        vertices.push(KPathVertex { label, fractional });
    }
    if vertices.len() < 2 {
        return Err(GxtbError::InvalidInput(format!(
            "k path '{spec}': at least two vertices are required"
        )));
    }
    Ok(vertices)
}

/// Sample a k path with `points_per_segment` points per segment (segment
/// endpoints included once; the shared vertex is not duplicated).
pub fn sample_k_path(
    lattice: &Lattice,
    vertices: &[KPathVertex],
    points_per_segment: usize,
) -> Result<KPath> {
    if points_per_segment < 2 {
        return Err(GxtbError::InvalidInput(
            "k path: at least 2 points per segment are required".to_string(),
        ));
    }
    // A slab or chain has no reciprocal extent along its vacuum axes: a path
    // component there would be interpolated from a single k point (the Fourier
    // torus has one point along that axis), i.e. a constant dressed up as
    // dispersion. Refuse rather than plot it.
    for axis in lattice.periodicity().vacuum_axes() {
        if let Some(vertex) = vertices
            .iter()
            .find(|vertex| vertex.fractional[axis].abs() > 1.0e-12)
        {
            return Err(GxtbError::InvalidInput(format!(
                "k path vertex {:?} has a component {} along reciprocal vector b{}, but lattice \
                 vector a{} is not periodic (pbc {}) — a slab/chain band path must stay in the \
                 periodic reciprocal subspace (set that coordinate to 0)",
                vertex.label.as_deref().unwrap_or("(unlabelled)"),
                vertex.fractional[axis],
                axis + 1,
                axis + 1,
                lattice.periodicity()
            )));
        }
    }
    let reciprocal = lattice.reciprocal();
    let to_cartesian = |fractional: [f64; 3]| {
        let mut cartesian = [0.0f64; 3];
        for (axis, row) in reciprocal.iter().enumerate() {
            for component in 0..3 {
                cartesian[component] += fractional[axis] * row[component];
            }
        }
        cartesian
    };

    let mut kpoints_cartesian = Vec::new();
    let mut kpoints_fractional = Vec::new();
    let mut distances = Vec::new();
    let mut ticks = Vec::new();
    let mut travelled = 0.0f64;

    for (segment, window) in vertices.windows(2).enumerate() {
        let (start, end) = (&window[0], &window[1]);
        let start_cartesian = to_cartesian(start.fractional);
        let end_cartesian = to_cartesian(end.fractional);
        // The first segment emits its start point; later segments skip it so
        // the shared vertex appears once.
        let first = if segment == 0 { 0 } else { 1 };
        for step in first..points_per_segment {
            let t = step as f64 / (points_per_segment - 1) as f64;
            let mut fractional = [0.0f64; 3];
            let mut cartesian = [0.0f64; 3];
            for axis in 0..3 {
                fractional[axis] =
                    start.fractional[axis] + t * (end.fractional[axis] - start.fractional[axis]);
                cartesian[axis] =
                    start_cartesian[axis] + t * (end_cartesian[axis] - start_cartesian[axis]);
            }
            if let Some(previous) = kpoints_cartesian.last() {
                let previous: &[f64; 3] = previous;
                let mut delta = 0.0;
                for axis in 0..3 {
                    let d = cartesian[axis] - previous[axis];
                    delta += d * d;
                }
                travelled += delta.sqrt();
            }
            if step == 0
                && let Some(label) = &start.label
            {
                ticks.push((kpoints_cartesian.len(), label.clone()));
            }
            if step == points_per_segment - 1
                && let Some(label) = &end.label
            {
                ticks.push((kpoints_cartesian.len(), label.clone()));
            }
            kpoints_cartesian.push(cartesian);
            kpoints_fractional.push(fractional);
            distances.push(travelled);
        }
    }
    Ok(KPath {
        kpoints_cartesian,
        kpoints_fractional,
        distances,
        ticks,
    })
}

/// Fourier-interpolate the bands along `path` from the converged real-space
/// blocks (see the module docs for what that does and does not buy).
///
/// `hamiltonian_blocks` and `overlap_blocks` are the home-row blocks `F(T)` /
/// `S(T)` in the same order as `translations`.
pub fn interpolate_bands(
    hamiltonian_blocks: &[Matrix],
    overlap_blocks: &[Matrix],
    translations: &[[f64; 3]],
    path: &KPath,
    fermi_level: f64,
) -> Result<BandStructure> {
    if hamiltonian_blocks.len() != overlap_blocks.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "band interpolation blocks".to_string(),
            expected: format!("{} overlap blocks", hamiltonian_blocks.len()),
            actual: format!("{} overlap blocks", overlap_blocks.len()),
        });
    }
    let mut energies = Vec::with_capacity(path.kpoints_cartesian.len());
    for &k in &path.kpoints_cartesian {
        let fock_k = bloch_matrix(hamiltonian_blocks, translations, k)?;
        let overlap_k = bloch_matrix(overlap_blocks, translations, k)?;
        let solved = generalized_hermitian_eigen(&fock_k, &overlap_k)?;
        energies.push(solved.values);
    }
    Ok(BandStructure {
        path: path.clone(),
        energies,
        fermi_level,
    })
}

/// The minimum-image (Wigner–Seitz) translations of every torus block, per
/// home-atom pair (0.4.1).
///
/// The torus translations `T_c` of the k-point run are the cell-major offsets
/// `0 ≤ n_i < N_i`. On the folding grid `e^{ik·(T_c + L)} = e^{ik·T_c}` for
/// every supercell lattice vector `L`, so any representative reproduces the
/// SCF's own fold. Between grid points it does not: the block between home
/// atom `i` and atom `j` of cell `c` has to be placed at the image
/// `T_c + L` that brings `j` CLOSEST to `i` (split equally over images tied
/// at that distance), which is Wannier interpolation's rule. With the raw
/// offsets a neighbour one cell to the left is summed as if it sat `N − 1`
/// cells to the right; on a compact cell `S(k)` between grid points then
/// stops being positive definite (NaCl on a 4x4x4 grid: eig(S) down to
/// −0.99, measured), while a sparse molecular crystal, whose
/// off-cell blocks vanish, never shows it.
pub struct MinimumImageBlocks {
    n_atoms: usize,
    n_cells: usize,
    /// `images[(i·n_atoms + j)·n_cells + c]`: the tied minimum images.
    images: Vec<Vec<[f64; 3]>>,
}

impl MinimumImageBlocks {
    /// The images of every `(i, j, c)`: `positions` are the HOME cell's atom
    /// positions, `translations` the torus offsets `T_c`, `supercell` the
    /// BvK supercell's lattice vectors (rows). Reciprocal bounds enclose all
    /// tied shortest images, including in nonreduced cells.
    ///
    /// # Errors
    /// An empty torus.
    pub fn new(
        translations: &[[f64; 3]],
        supercell: &[[f64; 3]; 3],
        positions: &[[f64; 3]],
    ) -> Result<Self> {
        if translations.is_empty() {
            return Err(GxtbError::InvalidInput(
                "minimum-image blocks: the torus has no translations".to_string(),
            ));
        }
        let lattice = Lattice::new(*supercell)?;
        let n_atoms = positions.len();
        let n_cells = translations.len();
        let mut images = Vec::new();
        for ri in positions {
            for rj in positions {
                for tc in translations {
                    let separation = std::array::from_fn(|i| rj[i] - ri[i] + tc[i]);
                    let shifts = lattice.nearest_shifts(separation, |d| 1.0e-6 * d.max(1.0));
                    if shifts.is_empty() {
                        return Err(GxtbError::InvalidInput(
                            "band interpolation needs finite image separations".to_string(),
                        ));
                    }
                    images.push(
                        shifts
                            .into_iter()
                            .map(|n| {
                                let shift = lattice.cartesian_from_fractional(n.map(|x| x as f64));
                                std::array::from_fn(|i| tc[i] + shift[i])
                            })
                            .collect(),
                    );
                }
            }
        }
        Ok(Self {
            n_atoms,
            n_cells,
            images,
        })
    }

    /// `M(k)_{μν} = Σ_c Σ_{L ∈ I(a(μ), a(ν), c)} M_c(μ, ν) e^{ik·(T_c + L)} / |I|`,
    /// `ao_atoms[μ]` the home atom of AO `μ`.
    ///
    /// # Errors
    /// A block count that is not the torus size, or an AO map that does not
    /// match the blocks.
    pub fn bloch_matrix(
        &self,
        blocks: &[Matrix],
        ao_atoms: &[usize],
        k: [f64; 3],
    ) -> Result<faer::Mat<faer::c64>> {
        if blocks.len() != self.n_cells {
            return Err(GxtbError::DimensionMismatch {
                context: "minimum-image Bloch fold".to_string(),
                expected: format!("{} blocks", self.n_cells),
                actual: format!("{} blocks", blocks.len()),
            });
        }
        let n = blocks.first().map(Matrix::nrows).unwrap_or(0);
        if blocks.iter().any(|m| m.nrows() != n || m.ncols() != n) {
            return Err(GxtbError::InvalidInput(
                "minimum-image Bloch blocks must all have the same square shape".to_string(),
            ));
        }
        if ao_atoms.len() != n || ao_atoms.iter().any(|&atom| atom >= self.n_atoms) {
            return Err(GxtbError::DimensionMismatch {
                context: "minimum-image Bloch fold: the AO -> home atom map".to_string(),
                expected: format!("{n} AOs on {} home atoms", self.n_atoms),
                actual: format!("{} entries", ao_atoms.len()),
            });
        }
        // The phase sum of every (i, j, c) once.
        let mut phases = Vec::with_capacity(self.images.len());
        for set in &self.images {
            let mut sum = faer::c64::new(0.0, 0.0);
            for shift in set {
                let angle = k[0] * shift[0] + k[1] * shift[1] + k[2] * shift[2];
                sum += faer::c64::new(angle.cos(), angle.sin());
            }
            phases.push(sum * faer::c64::new(1.0 / set.len() as f64, 0.0));
        }
        let mut folded = faer::Mat::<faer::c64>::zeros(n, n);
        for (c, block) in blocks.iter().enumerate() {
            for row in 0..n {
                for col in 0..n {
                    let value = block[(row, col)];
                    if value != 0.0 {
                        let phase = phases
                            [(ao_atoms[row] * self.n_atoms + ao_atoms[col]) * self.n_cells + c];
                        folded[(row, col)] += phase * faer::c64::new(value, 0.0);
                    }
                }
            }
        }
        Ok(folded)
    }
}

/// [`interpolate_bands`] with the minimum-image placement of every block
/// ([`MinimumImageBlocks`]): identical on the folding grid. Off-grid metric
/// positivity is not guaranteed by this finite interpolation. `ao_atoms[μ]` is the home atom
/// of AO `μ`.
///
/// # Errors
/// As [`interpolate_bands`], plus a mismatched AO map.
pub fn interpolate_bands_minimum_image(
    hamiltonian_blocks: &[Matrix],
    overlap_blocks: &[Matrix],
    images: &MinimumImageBlocks,
    ao_atoms: &[usize],
    path: &KPath,
    fermi_level: f64,
) -> Result<BandStructure> {
    if hamiltonian_blocks.len() != overlap_blocks.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "band interpolation blocks".to_string(),
            expected: format!("{} overlap blocks", hamiltonian_blocks.len()),
            actual: format!("{} overlap blocks", overlap_blocks.len()),
        });
    }
    let mut energies = Vec::with_capacity(path.kpoints_cartesian.len());
    for &k in &path.kpoints_cartesian {
        let fock_k = images.bloch_matrix(hamiltonian_blocks, ao_atoms, k)?;
        let overlap_k = images.bloch_matrix(overlap_blocks, ao_atoms, k)?;
        let solved = generalized_hermitian_eigen(&fock_k, &overlap_k)?;
        energies.push(solved.values);
    }
    Ok(BandStructure {
        path: path.clone(),
        energies,
        fermi_level,
    })
}

/// Band path from the same matched interpolant used by band response and Berry transport.
pub(crate) fn interpolate_bands_matched_metric(
    images: &crate::dfpt::dk_sternheimer::BlochImages,
    path: &KPath,
    fermi_level: f64,
) -> Result<BandStructure> {
    let mut energies = Vec::with_capacity(path.kpoints_cartesian.len());
    for &k in &path.kpoints_cartesian {
        energies.push(images.solve_at(images.fractional_step(k))?.values);
    }
    Ok(BandStructure {
        path: path.clone(),
        energies,
        fermi_level,
    })
}

/// Gaussian-broadened density of states from the SCF grid's band energies.
///
/// `broadening` is the Gaussian σ in Hartree. `weights` are the k weights
/// (they must sum to 1) and `states_per_band` is the spin degeneracy of one
/// band (2 for a closed-shell restricted run), so the integral of the result
/// over the occupied range is the electron count per primitive cell.
///
/// The resolution is the SCF grid's, not the energy grid's: a dense energy axis
/// over a coarse k grid produces a smooth curve made of a handful of Gaussians.
/// Choosing `broadening` below the typical level spacing therefore does not
/// reveal structure, it reveals the individual sampled levels.
pub fn density_of_states(
    band_energies: &[Vec<f64>],
    weights: &[f64],
    states_per_band: f64,
    fermi_level: f64,
    grid_points: usize,
    broadening: f64,
    margin: f64,
) -> Result<DensityOfStates> {
    if band_energies.len() != weights.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "density of states k weights".to_string(),
            expected: format!("{} weights", band_energies.len()),
            actual: format!("{} weights", weights.len()),
        });
    }
    if weights.is_empty()
        || weights.iter().any(|w| !w.is_finite() || *w < 0.)
        || (weights.iter().sum::<f64>() - 1.).abs() > 1e-10
    {
        return Err(GxtbError::InvalidInput(
            "DOS k weights must be finite, nonnegative and sum to one".into(),
        ));
    }
    if !states_per_band.is_finite() || states_per_band <= 0. || states_per_band.fract() != 0. {
        return Err(GxtbError::InvalidInput(
            "DOS spin multiplicity must be a positive integer".into(),
        ));
    }
    if !fermi_level.is_finite() || !margin.is_finite() || margin < 0. {
        return Err(GxtbError::InvalidInput(
            "DOS needs a finite Fermi level and finite nonnegative energy margin".into(),
        ));
    }
    let n_bands = band_energies[0].len();
    if n_bands == 0
        || band_energies
            .iter()
            .any(|row| row.len() != n_bands || row.iter().any(|e| !e.is_finite()))
    {
        return Err(GxtbError::InvalidInput(
            "every DOS k point must have the same positive number of finite band energies".into(),
        ));
    }
    if !(broadening > 0.0) || !broadening.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "density of states: broadening must be a positive width in Hartree, got {broadening}"
        )));
    }
    if grid_points < 2 {
        return Err(GxtbError::InvalidInput(
            "density of states: at least 2 energy grid points are required".to_string(),
        ));
    }
    let mut lowest = f64::INFINITY;
    let mut highest = f64::NEG_INFINITY;
    for energies in band_energies {
        for &energy in energies {
            lowest = lowest.min(energy);
            highest = highest.max(energy);
        }
    }
    if !lowest.is_finite() || !highest.is_finite() {
        return Err(GxtbError::InvalidInput(
            "density of states: no band energies to broaden".to_string(),
        ));
    }
    let low = lowest - margin;
    let high = highest + margin;
    let step = (high - low) / (grid_points - 1) as f64;
    let norm = (1.0 / (2.0 * std::f64::consts::PI).sqrt()) / broadening;
    if !step.is_finite() || step <= 0. || !norm.is_finite() {
        return Err(GxtbError::InvalidInput(
            "DOS energy spacing and Gaussian normalisation must be finite and positive".into(),
        ));
    }
    let mut energies = Vec::new();
    let mut values = Vec::new();
    for buffer in [&mut energies, &mut values] {
        buffer.try_reserve_exact(grid_points).map_err(|err| {
            GxtbError::InvalidInput(format!("DOS energy grid is too large: {err}"))
        })?;
    }
    values.resize(grid_points, 0.0);
    for index in 0..grid_points {
        let energy = if index == grid_points - 1 {
            high
        } else {
            low + step * index as f64
        };
        if !energy.is_finite() || energies.last().is_some_and(|last| *last >= energy) {
            return Err(GxtbError::InvalidInput(
                "DOS energies must form a strictly increasing finite axis".into(),
            ));
        }
        energies.push(energy);
    }
    for (k_index, bands) in band_energies.iter().enumerate() {
        let weight = weights[k_index] * states_per_band;
        for &level in bands {
            for (slot, &energy) in values.iter_mut().zip(energies.iter()) {
                let x = (energy - level) / broadening;
                // Gaussians decay fast; 8σ is already below f64 noise relative
                // to the peak, and skipping beyond it keeps this O(n_k·nao)
                // rather than O(n_k·nao·grid) in practice.
                if x.abs() < 8.0 {
                    *slot += weight * norm * (-0.5 * x * x).exp();
                }
            }
        }
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "DOS values exceed the finite representable range".into(),
        ));
    }
    Ok(DensityOfStates {
        energies,
        values,
        fermi_level,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_path_parses_labels_and_coordinates() {
        let vertices = parse_k_path("G:0.5,0,0:M=0.5,0.5,0").expect("path");
        assert_eq!(vertices.len(), 3);
        assert_eq!(vertices[0].label.as_deref(), Some("G"));
        assert_eq!(vertices[0].fractional, [0.0, 0.0, 0.0]);
        assert_eq!(vertices[1].label, None);
        assert_eq!(vertices[1].fractional, [0.5, 0.0, 0.0]);
        assert_eq!(vertices[2].label.as_deref(), Some("M"));
        assert_eq!(vertices[2].fractional, [0.5, 0.5, 0.0]);
    }

    /// Conventional high-symmetry names must be REFUSED, not guessed.
    ///
    /// `X` is `(0.5,0,0)` for simple cubic but `(0,0.5,0.5)` for fcc in the
    /// standard setting — a wrong guess produces a plausible band plot of the
    /// wrong path, which no downstream check would catch.
    #[test]
    fn unlabelled_high_symmetry_names_are_refused() {
        let error = parse_k_path("G:X:M").expect_err("X must not be guessed");
        assert!(
            error.to_string().contains("Bravais lattice"),
            "unexpected message: {error}"
        );
    }

    #[test]
    fn k_path_requires_two_vertices() {
        assert!(parse_k_path("G").is_err());
        assert!(parse_k_path("G::0.5,0,0").is_err());
    }

    /// The sampled path must not duplicate a shared vertex, and its abscissa
    /// must be the true cumulative |Δk| — a plot whose x axis is the point
    /// INDEX silently stretches short segments, which is the usual way band
    /// plots come out subtly wrong.
    #[test]
    fn sampled_path_is_continuous_and_metric() {
        let lattice =
            Lattice::new([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 12.0]]).expect("lattice");
        let vertices = parse_k_path("G:0.5,0,0:0.5,0,0.5").expect("path");
        let path = sample_k_path(&lattice, &vertices, 5).expect("sampled");
        // 5 + 4 (shared vertex not repeated).
        assert_eq!(path.kpoints_cartesian.len(), 9);
        assert_eq!(path.distances.len(), 9);
        assert!(path.distances[0] == 0.0);
        for window in path.distances.windows(2) {
            assert!(window[1] >= window[0], "abscissa must be non-decreasing");
        }
        // The second segment runs along c*, which is HALF the length of the
        // first (along a*) because the cell is twice as long in z. An
        // index-based abscissa would make them equal.
        let first = path.distances[4] - path.distances[0];
        let second = path.distances[8] - path.distances[4];
        assert!(
            (first / second - 2.0).abs() < 1.0e-12,
            "segment lengths must be metric: {first} vs {second}"
        );
    }

    /// The DOS must integrate to the number of states it was given — the one
    /// property that catches a wrong normalization, and the reason `norm`,
    /// `weights` and `states_per_band` are separate arguments rather than one
    /// fudge factor.
    #[test]
    fn density_of_states_integrates_to_the_state_count() {
        let band_energies = vec![
            vec![-0.6, -0.35, 0.1],
            vec![-0.58, -0.30, 0.15],
            vec![-0.55, -0.28, 0.2],
            vec![-0.61, -0.33, 0.05],
        ];
        let weights = vec![0.25; 4];
        let dos =
            density_of_states(&band_energies, &weights, 2.0, -0.2, 4001, 0.01, 0.3).expect("dos");
        let step = dos.energies[1] - dos.energies[0];
        let integral: f64 = dos.values.iter().sum::<f64>() * step;
        // 3 bands x 2 states each = 6 states per primitive cell.
        assert!(
            (integral - 6.0).abs() < 1.0e-6,
            "DOS must integrate to 6 states, got {integral:.9}"
        );
    }

    #[test]
    fn density_of_states_rejects_a_non_positive_broadening() {
        let bands = vec![vec![-0.5, 0.1]];
        assert!(density_of_states(&bands, &[1.0], 2.0, 0.0, 101, 0.0, 0.2).is_err());
        assert!(density_of_states(&bands, &[1.0], 2.0, 0.0, 101, -0.01, 0.2).is_err());
    }
}
