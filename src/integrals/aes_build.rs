// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! AES moment blocks, atomic multipoles, and their derivative machinery.

use super::*;

/// Cached spherical AES moment-integral blocks for one shell pair. The integrals
/// are geometry/basis-fixed within a q-vSZP cycle, so they are computed once and
/// reused across all inner SCF iterations (previously the dominant SCF hot spot:
/// ~94% of the Fock build for UF6).
#[derive(Clone, Debug)]
pub(crate) struct AesShellPairMomentBlocks {
    /// 9 spherical blocks (3 dipole + 6 quad) with the gauge on the LEFT atom.
    pub(crate) left_gauge: Vec<Matrix>,
    /// Same 9 blocks with the gauge on the RIGHT atom (offsite pairs only).
    pub(crate) right_gauge: Option<Vec<Matrix>>,
}

pub(crate) type AesMomentBlockCache =
    std::collections::HashMap<(usize, usize), AesShellPairMomentBlocks>;

/// Transpose parity of a channel of a Hermitian AO operator.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AesMomentParity {
    Symmetric,
    Antisymmetric,
}

impl AesMomentParity {
    fn transpose_sign(self) -> f64 {
        match self {
            Self::Symmetric => 1.0,
            Self::Antisymmetric => -1.0,
        }
    }
}

pub(crate) fn aes_moment_blocks_at_origin(
    left: &ShellBasis,
    right: &ShellBasis,
    origin: [f64; 3],
) -> Result<Vec<Matrix>> {
    // All 9 Cartesian moment blocks of the shell pair from one tabulated pass
    // (each entry bit for bit the per-function `moment_cgto_multi` of
    // `cartesian_functions(coefficients)` on both sides).
    let values = crate::formula::overlap::moment_blocks_shells_sets(
        shell_side(left, &left.exponents),
        shell_side(right, &right.exponents),
        origin,
        &AES_MOMENT_POWERS,
        &[(&left.coefficients, &right.coefficients)],
    )?;
    let rows = crate::formula::cartesian_angular_tuples(left.angular_momentum).len();
    let cols = crate::formula::cartesian_angular_tuples(right.angular_momentum).len();
    let mut blocks = Vec::with_capacity(AES_MOMENT_POWERS.len());
    for power in 0..AES_MOMENT_POWERS.len() {
        blocks.push(spherical_overlap_from_cartesian(
            &flat_block_matrix(&values, power, rows, cols)?,
            left.angular_momentum,
            right.angular_momentum,
        )?);
    }
    Ok(blocks)
}

/// Image cutoff (bohr) for the PERIODIC AES moment blocks of the basis
/// `shells`: the overlap-screen radius of the basis
/// ([`crate::integrals::periodic_band::overlap_screen_radius`]), so the
/// inclusion of every pair is decided by the overlap screen alone. These are
/// overlap-type integrals `⟨μ@0|(r−o)^n|ν@T⟩` with Gaussian (overlap) decay.
///
/// The cutoff was a fixed 25 bohr previously on the claim that the
/// tightest q-vSZP overlap there is ~1e-13. It is not for diffuse shells: the
/// screen's bound at 25 bohr is 4e-10 for H–H and far larger for Li or Na, so
/// a pair crossing 25 bohr moved the PES (a Li–H pair at 25.004 bohr moved the
/// AES `F_R` by ~1e-7). `GXTB_AES_MOMENT_CUTOFF` overrides for validation
/// sweeps.
///
/// `pub(crate)` since the periodic Jet seed: the Jet matrix builder's periodic
/// `MatrixKind::Moment` fold must run over exactly this image set, and a
/// second copy of the default / env name is precisely the kind of convention
/// drift the single-owner rule exists to prevent.
pub(crate) fn aes_moment_image_cutoff(shells: &[ShellBasis]) -> f64 {
    crate::diagnostics::env_parse_or(
        "GXTB_AES_MOMENT_CUTOFF",
        crate::integrals::periodic_band::overlap_screen_radius(shells),
    )
}

/// Γ-folded AES moment blocks (PBC Phase 6, periodic/THEORY.md §8). For the
/// image pair `(l@0, r@T)` the LEFT-gauge blocks keep the home gauge
/// `l.center`; the RIGHT-gauge attribution translates to the image position
/// (shell center AND gauge at `r.center + T`), which keeps the atomic
/// moments translation-covariant. The l ≤ r storage stays valid because the
/// folded `(r,l)` left-gauge block is EXACTLY the transpose of the folded
/// `(l,r)` right-gauge block (translate the integral by −T; the ±T image set
/// is closed), so the molecular mirror logic in the consumers reconstructs
/// the full operator. Same-atom pairs average the two gauges — both
/// attributions target the same home atom and the weight-1.0 consumers stay
/// unchanged (at T = 0 the gauges coincide and this reduces to the molecular
/// block exactly).
/// Whether a shell-pair block at squared separation `r2` is negligible: the
/// most diffuse primitive-pair Gaussian overlap `exp(−μ r²)` (μ from the
/// smallest exponent of each shell — the slowest-decaying pair) is below
/// `exp(ln_tol)`. Conservative by construction (nothing above the tolerance
/// is dropped), it prunes the far periodic image pairs that dominate the
/// cost for CONTRACTED d/f shells (the moment/overlap integrals there are
/// ~1e-14 already). Returns false if an exponent is missing/non-finite.
pub(crate) fn shell_pair_overlap_negligible(
    left: &ShellBasis,
    right: &ShellBasis,
    r2: f64,
    ln_tol: f64,
) -> bool {
    let a = left.exponents.iter().copied().fold(f64::INFINITY, f64::min);
    let b = right
        .exponents
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !(a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0) {
        return false;
    }
    let mu = a * b / (a + b);
    -mu * r2 < ln_tol
}

/// `ln(1e-16)` — the overlap-screen tolerance for the pure-overlap moment
/// blocks (no prefactor amplification, unlike the band H0).
pub(crate) const AES_SCREEN_LN_TOL: f64 = -36.8;

fn build_aes_moment_block_cache_periodic(
    shells: &[ShellBasis],
    lattice: &crate::periodic::Lattice,
) -> Result<AesMomentBlockCache> {
    use rayon::prelude::*;
    let cutoff = aes_moment_image_cutoff(shells);
    let centers: Vec<[f64; 3]> = shells.iter().map(|shell| shell.center).collect();
    let images = crate::periodic::lattice_translations_within(
        lattice,
        cutoff,
        crate::periodic::neighbors::pair_margin_positions(lattice, &centers),
    )?;
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|left| (left..shells.len()).map(move |right| (left, right)))
        .collect();
    let general_route = super::image_folds::general_route_requested();
    let entries = pairs
        .into_par_iter()
        .map(|(left_index, right_index)| {
            let left = &shells[left_index];
            let right = &shells[right_index];
            if !general_route
                && let Some(blocks) = fold_aes_moment_blocks(left, right, &images, cutoff)?
            {
                return Ok(((left_index, right_index), blocks));
            }
            // Sums are seeded from the first contributing image (the blocks
            // are SPHERICAL — their dimensions differ from the cartesian
            // function counts for d/f shells).
            let mut left_gauge_sum: Option<Vec<Matrix>> = None;
            let mut right_gauge_sum: Option<Vec<Matrix>> = None;
            // Track the nearest image so pairs whose minimum-image separation
            // exceeds the cutoff (possible when the cell half-diagonal is
            // larger than the cutoff) still get a valid — negligible — block
            // instead of erroring.
            let mut nearest_translation = [0.0; 3];
            let mut nearest_separation = f64::INFINITY;
            for image in &images {
                let t = image.translation;
                let separation: f64 = (0..3)
                    .map(|axis| {
                        let d = left.center[axis] - (right.center[axis] + t[axis]);
                        d * d
                    })
                    .sum::<f64>()
                    .sqrt();
                if separation < nearest_separation {
                    nearest_separation = separation;
                    nearest_translation = t;
                }
                if separation > cutoff
                    || shell_pair_overlap_negligible(
                        left,
                        right,
                        separation * separation,
                        AES_SCREEN_LN_TOL,
                    )
                {
                    continue;
                }
                let [image_left, image_right] = aes_image_blocks(left, right, t)?;
                match left_gauge_sum.as_mut() {
                    Some(sum) => {
                        for (total, block) in sum.iter_mut().zip(image_left.iter()) {
                            total.add_assign(block)?;
                        }
                    }
                    None => left_gauge_sum = Some(image_left),
                }
                match right_gauge_sum.as_mut() {
                    Some(sum) => {
                        for (total, block) in sum.iter_mut().zip(image_right.iter()) {
                            total.add_assign(block)?;
                        }
                    }
                    None => right_gauge_sum = Some(image_right),
                }
            }
            let (left_sum, right_sum) = match (left_gauge_sum, right_gauge_sum) {
                (Some(left_sum), Some(right_sum)) => (left_sum, right_sum),
                _ => {
                    // No image within the cutoff: the moment integrals are
                    // ~1e-14 at this range. Use the single nearest (minimum)
                    // image so the block structure and gauge stay exact.
                    let [left_sum, right_sum] = aes_image_blocks(left, right, nearest_translation)?;
                    (left_sum, right_sum)
                }
            };
            let blocks = gauge_pair_blocks(left, right, left_sum, right_sum)?;
            Ok(((left_index, right_index), blocks))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(entries.into_iter().collect())
}

/// The stored form of a pair's folded blocks. Shells of one atom attribute
/// both gauges to the same home atom, so the ½(left + right) average goes into
/// the single block their weight-1.0 consumers read.
fn gauge_pair_blocks(
    left: &ShellBasis,
    right: &ShellBasis,
    left_sum: Vec<Matrix>,
    right_sum: Vec<Matrix>,
) -> Result<AesShellPairMomentBlocks> {
    if left.atom_index != right.atom_index {
        return Ok(AesShellPairMomentBlocks {
            left_gauge: left_sum,
            right_gauge: Some(right_sum),
        });
    }
    let mut averaged = Vec::with_capacity(left_sum.len());
    for (left_block, right_block) in left_sum.iter().zip(right_sum.iter()) {
        let mut block = left_block.clone();
        block.add_assign(right_block)?;
        averaged.push(block.scaled(0.5));
    }
    Ok(AesShellPairMomentBlocks {
        left_gauge: averaged,
        right_gauge: None,
    })
}

/// `f` of every shell pair `left ≤ right` with the displacements its moment
/// blocks contain, in pair order. A molecule has the home image.
fn map_moment_pairs<T: Send>(
    molecule: &Molecule,
    shells: &[ShellBasis],
    f: impl Fn([&ShellBasis; 2], &[[f64; 3]]) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    use rayon::prelude::*;
    let cutoff = aes_moment_image_cutoff(shells);
    let images = match molecule.cell() {
        Some(cell) => crate::periodic::lattice_translations_within(
            cell,
            cutoff,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?,
        None => crate::periodic::HOME_IMAGE.to_vec(),
    };
    let pairs: Vec<_> = (0..shells.len())
        .flat_map(|left| (left..shells.len()).map(move |right| [left, right]))
        .collect();
    pairs
        .into_par_iter()
        .map(|pair| {
            let pair = pair.map(|shell| &shells[shell]);
            f(pair, &aes_moment_displacements(pair[0], pair[1], &images, cutoff))
        })
        .collect()
}

/// `P_μν + P_νμ` over the block of a pair, `P_μν` for a shell with itself.
fn pair_density_weight([left, right]: [&ShellBasis; 2], density: &Matrix) -> Vec<f64> {
    let same_shell = left.ao_offset == right.ao_offset;
    let mut weight = Vec::with_capacity(left.ao_count * right.ao_count);
    for row in left.ao_offset..left.ao_offset + left.ao_count {
        for col in right.ao_offset..right.ao_offset + right.ao_count {
            weight.push(if same_shell {
                density[(row, col)]
            } else {
                density[(row, col)] + density[(col, row)]
            });
        }
    }
    weight
}

/// `∂E/∂` the nine moments of an atom from its potentials; the quadrupole ones
/// act on the second moments through the traceless projection.
pub(crate) fn moment_adjoint(dipole: [f64; 3], quadrupole: [[f64; 3]; 3]) -> [f64; 9] {
    let mut out = [0.0; 9];
    out[..3].copy_from_slice(&dipole);
    for (value, (row, col)) in out[3..].iter_mut().zip(AES_QUAD_ROWCOL) {
        *value = quadrupole_second_moment_adjoint(quadrupole, row, col);
    }
    out
}

/// The displacements of the images that the moment blocks of a pair contain:
/// within the separation cap and not negligible by the overlap screen. When
/// no image passes, the nearest one, so that a value and its derivatives read
/// the same image.
pub(crate) fn aes_moment_displacements(
    left: &ShellBasis,
    right: &ShellBasis,
    images: &[crate::periodic::LatticeImage],
    cutoff: f64,
) -> Vec<[f64; 3]> {
    let mut selected = Vec::new();
    let mut nearest = ([0.0; 3], f64::INFINITY);
    for (_, displacement, r2) in
        super::image_folds::image_displacements(left.center, right.center, images)
    {
        if r2 < nearest.1 {
            nearest = (displacement, r2);
        }
        if r2.sqrt() <= cutoff
            && !shell_pair_overlap_negligible(left, right, r2, AES_SCREEN_LN_TOL)
        {
            selected.push(displacement);
        }
    }
    if selected.is_empty() && nearest.1.is_finite() {
        selected.push(nearest.0);
    }
    selected
}

/// The folded blocks of a pair on the image kernels.
fn fold_aes_moment_blocks(
    left: &ShellBasis,
    right: &ShellBasis,
    images: &[crate::periodic::LatticeImage],
    cutoff: f64,
) -> Result<Option<AesShellPairMomentBlocks>> {
    let displacements = aes_moment_displacements(left, right, images, cutoff);
    super::image_folds::fold_moments(left, right, displacements.into_iter())
        .map(|[left_sum, right_sum]| gauge_pair_blocks(left, right, left_sum, right_sum))
        .transpose()
}

/// The two gauges of one image of a shell pair, the right shell shifted by
/// the lattice translation.
fn aes_image_blocks(
    left: &ShellBasis,
    right: &ShellBasis,
    translation: [f64; 3],
) -> Result<[Vec<Matrix>; 2]> {
    let mut shifted = right.clone();
    for axis in 0..3 {
        shifted.center[axis] += translation[axis];
    }
    Ok([
        aes_moment_blocks_at_origin(left, &shifted, left.center)?,
        aes_moment_blocks_at_origin(left, &shifted, shifted.center)?,
    ])
}

/// The folded blocks of [`build_aes_moment_block_cache`] on a cell with a
/// unit phase `[cos, sin]` on every image, as the real and imaginary parts of
/// a Hermitian operator. `phase(left, right, image)` belongs to the pair of
/// home shells `left <= right`, the right one displaced by the image; the
/// opposite pair must carry the conjugate phase.
pub(crate) fn build_phased_aes_moment_block_caches(
    shells: &[ShellBasis],
    lattice: &crate::periodic::Lattice,
    phase: &(dyn Fn(usize, usize, [i32; 3]) -> [f64; 2] + Sync),
) -> Result<[AesMomentBlockCache; 2]> {
    use rayon::prelude::*;
    let cutoff = aes_moment_image_cutoff(shells);
    let centers: Vec<[f64; 3]> = shells.iter().map(|shell| shell.center).collect();
    let images = crate::periodic::lattice_translations_within(
        lattice,
        cutoff,
        crate::periodic::neighbors::pair_margin_positions(lattice, &centers),
    )?;
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|left| (left..shells.len()).map(move |right| (left, right)))
        .collect();
    let entries = pairs
        .into_par_iter()
        .map(|(left_index, right_index)| {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let zero =
                || vec![Matrix::zeros(left.ao_count, right.ao_count); AES_MOMENT_POWERS.len()];
            // [real, imaginary][left gauge, right gauge]
            let mut sums = [[zero(), zero()], [zero(), zero()]];
            for image in &images {
                let r2: f64 = (0..3)
                    .map(|axis| {
                        (left.center[axis] - right.center[axis] - image.translation[axis]).powi(2)
                    })
                    .sum();
                if r2.sqrt() > cutoff
                    || shell_pair_overlap_negligible(left, right, r2, AES_SCREEN_LN_TOL)
                {
                    continue;
                }
                let blocks = aes_image_blocks(left, right, image.translation)?;
                for (part, weight) in sums.iter_mut().zip(phase(left_index, right_index, image.n)) {
                    for (gauge, blocks) in part.iter_mut().zip(&blocks) {
                        for (total, block) in gauge.iter_mut().zip(blocks) {
                            total.add_scaled_assign(block, weight)?;
                        }
                    }
                }
            }
            let same_atom = left.atom_index == right.atom_index;
            let mut finished = Vec::with_capacity(2);
            for [mut left_gauge, right_gauge] in sums {
                finished.push(if same_atom {
                    // The gauge average the single-block consumers read.
                    for (total, other) in left_gauge.iter_mut().zip(&right_gauge) {
                        total.add_assign(other)?;
                        *total = total.scaled(0.5);
                    }
                    AesShellPairMomentBlocks {
                        left_gauge,
                        right_gauge: None,
                    }
                } else {
                    AesShellPairMomentBlocks {
                        left_gauge,
                        right_gauge: Some(right_gauge),
                    }
                });
            }
            let imaginary = finished.pop().expect("two parts");
            let real = finished.pop().expect("two parts");
            Ok(((left_index, right_index), [real, imaginary]))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut caches = [AesMomentBlockCache::new(), AesMomentBlockCache::new()];
    for (key, parts) in entries {
        for (cache, part) in caches.iter_mut().zip(parts) {
            cache.insert(key, part);
        }
    }
    Ok(caches)
}

/// Precompute the AES moment-integral blocks for every shell pair once (per
/// q-vSZP cycle); reused across all inner SCF iterations. With a cell the
/// blocks are the Γ-folded image sums (see
/// [`build_aes_moment_block_cache_periodic`]); the molecular path is
/// bit-identical.
pub(crate) fn build_aes_moment_block_cache(
    shells: &[ShellBasis],
    cell: Option<&crate::periodic::Lattice>,
) -> Result<AesMomentBlockCache> {
    use rayon::prelude::*;
    if let Some(lattice) = cell {
        return build_aes_moment_block_cache_periodic(shells, lattice);
    }
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|left| (left..shells.len()).map(move |right| (left, right)))
        .collect();
    // Shell pairs are independent, so the integral builds run in parallel; the
    // per-pair results are deterministic and merged into the map afterwards.
    let images = super::image_folds::kernel_images(None, |_| Ok(Vec::new()))?;
    let entries = pairs
        .into_par_iter()
        .map(|(left_index, right_index)| {
            let left = &shells[left_index];
            let right = &shells[right_index];
            if let Some(images) = &images
                && let Some(blocks) = fold_aes_moment_blocks(left, right, images, f64::INFINITY)?
            {
                return Ok(((left_index, right_index), blocks));
            }
            let left_gauge = aes_moment_blocks_at_origin(left, right, left.center)?;
            let right_gauge = if left.atom_index == right.atom_index {
                None
            } else {
                Some(aes_moment_blocks_at_origin(left, right, right.center)?)
            };
            Ok((
                (left_index, right_index),
                AesShellPairMomentBlocks {
                    left_gauge,
                    right_gauge,
                },
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(entries.into_iter().collect())
}

pub(crate) fn aes_pair_blocks(
    cache: &AesMomentBlockCache,
    left_index: usize,
    right_index: usize,
) -> Result<&AesShellPairMomentBlocks> {
    cache.get(&(left_index, right_index)).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "missing AES moment-block cache entry for shell pair ({left_index}, {right_index})"
        ))
    })
}

fn add_aes_cached_block_to_fock(
    left: &ShellBasis,
    right: &ShellBasis,
    same_shell: bool,
    coefficient: f64,
    block: &Matrix,
    fock: &mut Matrix,
    parity: AesMomentParity,
) {
    if coefficient == 0.0 {
        return;
    }
    for row in 0..left.ao_count {
        let ao_row = left.ao_offset + row;
        for col in 0..right.ao_count {
            let ao_col = right.ao_offset + col;
            let value = coefficient * block[(row, col)];
            fock[(ao_row, ao_col)] += value;
            if !same_shell {
                fock[(ao_col, ao_row)] += parity.transpose_sign() * value;
            }
        }
    }
}

pub(crate) fn aes_multipole_fock_from_potential(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    cache: &AesMomentBlockCache,
    potential: &AesAtomicMultipolePotential,
) -> Result<Matrix> {
    aes_multipole_fock_with_parity(view, shells, cache, potential, AesMomentParity::Symmetric)
}

pub(crate) fn aes_multipole_fock_with_parity(
    view: &GxtbParameterView<'_>,
    shells: &[ShellBasis],
    cache: &AesMomentBlockCache,
    potential: &AesAtomicMultipolePotential,
    parity: AesMomentParity,
) -> Result<Matrix> {
    let nat = potential.charge_potential.len();
    if potential.dipole_potential.len() != nat || potential.quadrupole_potential.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "AES multipole potential".to_string(),
            expected: format!("{nat} charge, dipole, and quadrupole potentials"),
            actual: format!(
                "{} charge, {} dipole, {} quadrupole potentials",
                potential.charge_potential.len(),
                potential.dipole_potential.len(),
                potential.quadrupole_potential.len()
            ),
        });
    }
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    let mut fock = Matrix::zeros(nao, nao);

    for left_index in 0..shells.len() {
        for right_index in left_index..shells.len() {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let blocks = aes_pair_blocks(cache, left_index, right_index)?;
            if left.atom_index == right.atom_index {
                accumulate_aes_shell_pair_potential_fock_with_parity(
                    view,
                    left,
                    right,
                    left_index == right_index,
                    left.atom_index,
                    left.atomic_number,
                    &blocks.left_gauge,
                    1.0,
                    potential,
                    &mut fock,
                    parity,
                )?;
            } else {
                accumulate_aes_shell_pair_potential_fock_with_parity(
                    view,
                    left,
                    right,
                    false,
                    left.atom_index,
                    left.atomic_number,
                    &blocks.left_gauge,
                    0.5,
                    potential,
                    &mut fock,
                    parity,
                )?;
                let right_gauge = blocks.right_gauge.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "offsite AES shell pair missing right-gauge moment blocks".to_string(),
                    )
                })?;
                accumulate_aes_shell_pair_potential_fock_with_parity(
                    view,
                    left,
                    right,
                    false,
                    right.atom_index,
                    right.atomic_number,
                    right_gauge,
                    0.5,
                    potential,
                    &mut fock,
                    parity,
                )?;
            }
        }
    }
    if parity == AesMomentParity::Symmetric {
        fock.symmetrize();
    }
    Ok(fock)
}

pub(crate) fn accumulate_aes_shell_pair_potential_fock(
    view: &GxtbParameterView<'_>,
    left: &ShellBasis,
    right: &ShellBasis,
    same_shell: bool,
    target_atom: usize,
    target_atomic_number: u8,
    blocks: &[Matrix],
    partition_weight: f64,
    potential: &AesAtomicMultipolePotential,
    fock: &mut Matrix,
) -> Result<()> {
    accumulate_aes_shell_pair_potential_fock_with_parity(
        view,
        left,
        right,
        same_shell,
        target_atom,
        target_atomic_number,
        blocks,
        partition_weight,
        potential,
        fock,
        AesMomentParity::Symmetric,
    )
}

#[allow(clippy::too_many_arguments)]
fn accumulate_aes_shell_pair_potential_fock_with_parity(
    view: &GxtbParameterView<'_>,
    left: &ShellBasis,
    right: &ShellBasis,
    same_shell: bool,
    target_atom: usize,
    target_atomic_number: u8,
    blocks: &[Matrix],
    partition_weight: f64,
    potential: &AesAtomicMultipolePotential,
    fock: &mut Matrix,
    parity: AesMomentParity,
) -> Result<()> {
    let signed_weight = -partition_weight;
    // AES dipole moments are RAW (no pa_aes_dip_scale; SI Eq. 112b / tblite), so the
    // Fock applies the raw dipole integral with unit scale to stay variational with
    // the raw moment build. DIAG_AES_FOCK_DIPSCALE restores the legacy scale path.
    let dip_scale = if crate::diagnostics::flag("DIAG_AES_FOCK_DIPSCALE") {
        view.aes_dip_scale_for_atom(target_atomic_number, target_atom)?
    } else {
        1.0
    };
    for axis in 0..3 {
        let coefficient = signed_weight * dip_scale * potential.dipole_potential[target_atom][axis];
        add_aes_cached_block_to_fock(
            left,
            right,
            same_shell,
            coefficient,
            &blocks[axis],
            fock,
            parity,
        );
    }

    let quadrupole_potential = potential.quadrupole_potential[target_atom];
    for (k, (row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
        let coefficient =
            signed_weight * quadrupole_second_moment_adjoint(quadrupole_potential, *row, *col);
        add_aes_cached_block_to_fock(
            left,
            right,
            same_shell,
            coefficient,
            &blocks[3 + k],
            fock,
            parity,
        );
    }
    Ok(())
}

pub(crate) fn quadrupole_second_moment_adjoint(
    potential: [[f64; 3]; 3],
    row: usize,
    col: usize,
) -> f64 {
    if row == col {
        let trace = potential[0][0] + potential[1][1] + potential[2][2];
        1.5 * potential[row][row] - 0.5 * trace
    } else {
        1.5 * (potential[row][col] + potential[col][row])
    }
}

pub(crate) fn build_aes_atomic_multipoles(
    aes_parameters: &GeneratedAesMultipoleParameters,
    molecule: &Molecule,
    shells: &[ShellBasis],
    cache: &AesMomentBlockCache,
    density: &Matrix,
    atomic_charges: &[f64],
) -> Result<crate::formula::AesAtomicMultipoles> {
    build_aes_atomic_multipoles_with_parity(
        aes_parameters,
        molecule,
        shells,
        cache,
        density,
        atomic_charges,
        AesMomentParity::Symmetric,
    )
}

pub(crate) fn build_aes_atomic_multipoles_with_parity(
    aes_parameters: &GeneratedAesMultipoleParameters,
    molecule: &Molecule,
    shells: &[ShellBasis],
    cache: &AesMomentBlockCache,
    density: &Matrix,
    atomic_charges: &[f64],
    parity: AesMomentParity,
) -> Result<crate::formula::AesAtomicMultipoles> {
    let nat = molecule.len();
    if atomic_charges.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "AES atomic charge multipoles".to_string(),
            expected: format!("{nat} atomic charges"),
            actual: format!("{} atomic charges", atomic_charges.len()),
        });
    }
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    if density.nrows() != nao || density.ncols() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "AES density contraction".to_string(),
            expected: format!("{nao}x{nao} density"),
            actual: format!("{}x{} density", density.nrows(), density.ncols()),
        });
    }

    let mut dipoles = vec![[0.0; 3]; nat];
    let mut second_moments = vec![[[0.0; 3]; 3]; nat];
    for left_index in 0..shells.len() {
        for right_index in left_index..shells.len() {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let blocks = aes_pair_blocks(cache, left_index, right_index)?;
            if left.atom_index == right.atom_index {
                accumulate_aes_shell_pair_moments(
                    left,
                    right,
                    density,
                    left_index == right_index,
                    left.atom_index,
                    &blocks.left_gauge,
                    1.0,
                    &mut dipoles,
                    &mut second_moments,
                    parity,
                )?;
            } else {
                accumulate_aes_shell_pair_moments(
                    left,
                    right,
                    density,
                    false,
                    left.atom_index,
                    &blocks.left_gauge,
                    0.5,
                    &mut dipoles,
                    &mut second_moments,
                    parity,
                )?;
                let right_gauge = blocks.right_gauge.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "offsite AES shell pair missing right-gauge moment blocks".to_string(),
                    )
                })?;
                accumulate_aes_shell_pair_moments(
                    left,
                    right,
                    density,
                    false,
                    right.atom_index,
                    right_gauge,
                    0.5,
                    &mut dipoles,
                    &mut second_moments,
                    parity,
                )?;
            }
        }
    }

    let mut quadrupoles = vec![[[0.0; 3]; 3]; nat];
    for atom_index in 0..nat {
        let trace = second_moments[atom_index][0][0]
            + second_moments[atom_index][1][1]
            + second_moments[atom_index][2][2];
        for row in 0..3 {
            for col in 0..3 {
                quadrupoles[atom_index][row][col] = 1.5 * second_moments[atom_index][row][col];
                if row == col {
                    quadrupoles[atom_index][row][col] -= 0.5 * trace;
                }
            }
        }

        // SI Eq. 112b defines the atomic dipole as the standard gauge-on-A moment
        // (alpha_A is the atom coordinate, NOT a per-element scale), and EAES (Eq. 116)
        // is purely off-site; tblite likewise uses raw atomic moments. Scaling the
        // moment by pa_aes_dip_scale over-polarizes water (O -0.668 vs the reference -0.655);
        // raw moments give O -0.654. DIAG_AES_MOMENT_DIPSCALE restores the legacy scale.
        let dip_scale = if crate::diagnostics::flag("DIAG_AES_MOMENT_DIPSCALE") {
            aes_parameters.dipole_scales[atom_index]
        } else {
            1.0
        };
        for axis in 0..3 {
            dipoles[atom_index][axis] *= dip_scale;
        }
    }

    if crate::diagnostics::flag("DIAG_DUMP_AES_MOM") {
        for a in 0..nat {
            eprintln!(
                "AESMOM {} dip=[{:.8},{:.8},{:.8}] qdiag=[{:.8},{:.8},{:.8}]",
                a,
                dipoles[a][0],
                dipoles[a][1],
                dipoles[a][2],
                quadrupoles[a][0][0],
                quadrupoles[a][1][1],
                quadrupoles[a][2][2]
            );
        }
    }

    Ok(crate::formula::AesAtomicMultipoles {
        charges: atomic_charges.to_vec(),
        dipoles,
        quadrupoles,
        damping: aes_parameters.damping,
        radii: aes_parameters.radii.clone(),
        pair_radii: Some(aes_parameters.pair_radii.clone()),
        // S_mu(A) per-atom dipole-leg scale (V132 reference spec, CN-dependent).
        dipole_kernel_scale: Some(aes_parameters.dipole_kernel_scale.clone()),
    })
}

pub(crate) fn build_mulliken_atomic_charge_derivatives(
    density: &Matrix,
    overlap_derivatives: &[Matrix],
    ao_shell: &[usize],
    shell_atoms: &[usize],
    nat: usize,
) -> Result<Vec<Vec<f64>>> {
    if density.nrows() != density.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "Mulliken charge derivative density".to_string(),
            expected: "square density matrix".to_string(),
            actual: format!("{}x{} density", density.nrows(), density.ncols()),
        });
    }
    let nao = density.nrows();
    if ao_shell.len() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "Mulliken charge derivative AO-shell map".to_string(),
            expected: format!("{nao} AO shell indices"),
            actual: format!("{} AO shell indices", ao_shell.len()),
        });
    }
    for (shell, &atom) in shell_atoms.iter().enumerate() {
        if atom >= nat {
            return Err(GxtbError::InvalidInput(format!(
                "shell {shell} references atom {atom}, but only {nat} atoms were provided"
            )));
        }
    }

    let mut out = Vec::with_capacity(overlap_derivatives.len());
    for (component, d_overlap) in overlap_derivatives.iter().enumerate() {
        if d_overlap.nrows() != nao || d_overlap.ncols() != nao {
            return Err(GxtbError::DimensionMismatch {
                context: format!("Mulliken charge overlap derivative component {component}"),
                expected: format!("{nao}x{nao} derivative matrix"),
                actual: format!(
                    "{}x{} derivative matrix",
                    d_overlap.nrows(),
                    d_overlap.ncols()
                ),
            });
        }
        let mut shell_population_derivs = vec![0.0; shell_atoms.len()];
        for mu in 0..nao {
            let shell = ao_shell[mu];
            if shell >= shell_atoms.len() {
                return Err(GxtbError::InvalidInput(format!(
                    "AO {mu} references shell {shell}, but only {} shells were provided",
                    shell_atoms.len()
                )));
            }
            for nu in 0..nao {
                shell_population_derivs[shell] += density[(mu, nu)] * d_overlap[(mu, nu)];
            }
        }
        let mut atomic_charge_derivs = vec![0.0; nat];
        for (shell, &atom) in shell_atoms.iter().enumerate() {
            atomic_charge_derivs[atom] -= shell_population_derivs[shell];
        }
        out.push(atomic_charge_derivs);
    }
    Ok(out)
}

pub(crate) fn charge_component_derivatives_to_atom_axes(
    components: &[Vec<f64>],
    nat: usize,
) -> Result<Vec<Vec<[f64; 3]>>> {
    let expected = 3 * nat;
    if components.len() != expected {
        return Err(GxtbError::DimensionMismatch {
            context: "Mulliken atomic charge derivative components".to_string(),
            expected: format!("{expected} Cartesian charge-derivative components"),
            actual: format!(
                "{} Cartesian charge-derivative components",
                components.len()
            ),
        });
    }
    let mut out = vec![vec![[0.0; 3]; nat]; nat];
    for moved_atom in 0..nat {
        for axis in 0..3 {
            let component = 3 * moved_atom + axis;
            if components[component].len() != nat {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("Mulliken atomic charge derivative component {component}"),
                    expected: format!("{nat} atomic charge derivatives"),
                    actual: format!("{} atomic charge derivatives", components[component].len()),
                });
            }
            for target_atom in 0..nat {
                out[target_atom][moved_atom][axis] = components[component][target_atom];
            }
        }
    }
    Ok(out)
}

/// The AES moments' q-vSZP basis-coefficient response, aggregated per
/// (driver atom, gauge/target atom) over the moment-derivative work items:
/// `Σ_items −w · ∂m/∂q_driver` (and the same for the basis CN), `m` the nine
/// raw moments (three dipole components, then the six second moments in
/// [`AES_QUAD_ROWCOL`] order). The state keeps it so a consumer that later
/// needs `∂E_AES/∂q_A` — the NN-xTB `eeqbc_chi` slope — contracts it with
/// the AES potential instead of re-evaluating the response integrals
/// ([`aes_moment_basis_driver_adjoint`] is that re-evaluation, and its gate).
#[derive(Clone, Debug, Default)]
pub struct AesBasisResponse {
    charge: std::collections::BTreeMap<(usize, usize), [f64; 9]>,
    coordination: std::collections::BTreeMap<(usize, usize), [f64; 9]>,
}

impl AesBasisResponse {
    fn absorb(
        &mut self,
        shells: &[ShellBasis],
        item: &AesDerivativeWorkItem,
        response: &[Option<[f64; 9]>; 4],
    ) {
        let signed_weight = -item.weight;
        let left = shells[item.left_index].atom_index;
        let right = shells[item.right_index].atom_index;
        let target = item.target_atom;
        for (index, (driver, is_charge)) in
            [(left, true), (left, false), (right, true), (right, false)]
                .into_iter()
                .enumerate()
        {
            let Some(moments) = response[index] else {
                continue;
            };
            let table = if is_charge {
                &mut self.charge
            } else {
                &mut self.coordination
            };
            let slot = table.entry((driver, target)).or_insert([0.0; 9]);
            for (value, moment) in slot.iter_mut().zip(moments) {
                *value += signed_weight * moment;
            }
        }
    }

    /// `(∂E_AES/∂q_A, ∂E_AES/∂CN^{basis}_A)` for every atom: the aggregated
    /// response contracted with the dipole potential and the quadrupole
    /// potential mapped onto the raw second moments.
    pub(crate) fn contract(
        &self,
        nat: usize,
        dipole_potential: &[[f64; 3]],
        quadrupole_potential: &[[[f64; 3]; 3]],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        if dipole_potential.len() != nat || quadrupole_potential.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "AES basis response contraction".to_string(),
                expected: format!("{nat} dipole and quadrupole potentials"),
                actual: format!(
                    "{} dipole and {} quadrupole potentials",
                    dipole_potential.len(),
                    quadrupole_potential.len()
                ),
            });
        }
        let effective: Vec<[f64; 9]> = (0..nat)
            .map(|target| {
                let mut effective = [0.0; 9];
                effective[..3].copy_from_slice(&dipole_potential[target]);
                for (k, &(row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
                    effective[3 + k] =
                        quadrupole_second_moment_adjoint(quadrupole_potential[target], row, col);
                }
                effective
            })
            .collect();
        let fold =
            |table: &std::collections::BTreeMap<(usize, usize), [f64; 9]>| -> Result<Vec<f64>> {
                let mut out = vec![0.0; nat];
                for (&(driver, target), moments) in table {
                    if driver >= nat || target >= nat {
                        return Err(GxtbError::InvalidInput(format!(
                            "AES basis response names atom {driver}/{target} of {nat}"
                        )));
                    }
                    out[driver] += effective[target]
                        .iter()
                        .zip(moments)
                        .map(|(v, m)| v * m)
                        .sum::<f64>();
                }
                Ok(out)
            };
        Ok((fold(&self.charge)?, fold(&self.coordination)?))
    }
}

pub(crate) fn build_aes_atomic_multipoles_with_derivatives(
    aes_parameters: &GeneratedAesMultipoleParameters,
    molecule: &Molecule,
    shells: &[ShellBasis],
    moment_cache: Option<&AesMomentBlockCache>,
    density: &Matrix,
    atomic_charges: &[f64],
    charge_derivatives: Option<&[Vec<f64>]>,
    coordination: &[f64],
    coordination_derivatives: &[Vec<[f64; 3]>],
    basis_coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
    include_derivatives: bool,
) -> Result<(
    crate::formula::AesAtomicMultipoles,
    Option<Vec<crate::formula::AesMultipoleDerivative>>,
)> {
    build_aes_atomic_multipoles_with_derivatives_capturing(
        aes_parameters,
        molecule,
        shells,
        moment_cache,
        density,
        atomic_charges,
        charge_derivatives,
        coordination,
        coordination_derivatives,
        basis_coordination_derivatives,
        options,
        include_derivatives,
        None,
    )
}

/// [`build_aes_atomic_multipoles_with_derivatives`] that also aggregates the
/// moments' basis response into `basis_response` (see [`AesBasisResponse`])
/// from the per-item data it computes anyway.
pub(crate) fn build_aes_atomic_multipoles_with_derivatives_capturing(
    aes_parameters: &GeneratedAesMultipoleParameters,
    molecule: &Molecule,
    shells: &[ShellBasis],
    // The moment-block cache from the SCF potential (same shells/basis); passing
    // it avoids rebuilding the full shell-pair integral set a second time.
    moment_cache: Option<&AesMomentBlockCache>,
    density: &Matrix,
    atomic_charges: &[f64],
    charge_derivatives: Option<&[Vec<f64>]>,
    coordination: &[f64],
    coordination_derivatives: &[Vec<[f64; 3]>],
    // The q-vSZP basis-coefficient response of the AES moment integrals depends on
    // the q-vSZP basis CN (via `shell.response.dcoeff_dcn`), NOT the general g-xTB
    // erf CN that drives the S_mu dipole-kernel scale. Both are needed here.
    basis_coordination_derivatives: &[Vec<[f64; 3]>],
    options: &GeneratedScfOptions,
    include_derivatives: bool,
    mut basis_response: Option<&mut AesBasisResponse>,
) -> Result<(
    crate::formula::AesAtomicMultipoles,
    Option<Vec<crate::formula::AesMultipoleDerivative>>,
)> {
    let built_cache;
    let cache = match moment_cache {
        Some(cache) => cache,
        None => {
            built_cache = build_aes_moment_block_cache(shells, molecule.cell())?;
            &built_cache
        }
    };
    let multipoles = {
        let _scope = profiler::profile_scope("aes_mult.base");
        build_aes_atomic_multipoles(
            aes_parameters,
            molecule,
            shells,
            cache,
            density,
            atomic_charges,
        )?
    };
    if !include_derivatives {
        return Ok((multipoles, None));
    }
    let _scope = profiler::profile_scope("aes_mult.derivatives");

    let nat = molecule.len();
    let ncomp = 3 * nat;
    if coordination.len() != nat || coordination_derivatives.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "AES dipole-kernel scale coordination derivatives".to_string(),
            expected: format!("{nat} coordination values and derivative rows"),
            actual: format!(
                "{} coordination values and {} derivative rows",
                coordination.len(),
                coordination_derivatives.len()
            ),
        });
    }
    if let Some(charge_derivatives) = charge_derivatives {
        if charge_derivatives.len() != ncomp {
            return Err(GxtbError::DimensionMismatch {
                context: "AES atomic charge derivative components".to_string(),
                expected: format!("{ncomp} derivative charge vectors"),
                actual: format!("{} derivative charge vectors", charge_derivatives.len()),
            });
        }
        for (component, charges) in charge_derivatives.iter().enumerate() {
            if charges.len() != nat {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("AES atomic charge derivative component {component}"),
                    expected: format!("{nat} atomic charge derivatives"),
                    actual: format!("{} atomic charge derivatives", charges.len()),
                });
            }
        }
    }
    for (atom, derivatives) in coordination_derivatives.iter().enumerate() {
        if derivatives.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: format!("AES coordination derivative row {atom}"),
                expected: format!("{nat} moved-atom derivatives"),
                actual: format!("{} moved-atom derivatives", derivatives.len()),
            });
        }
    }

    let zero_charges = vec![0.0; nat];
    let zero_dipoles = vec![[0.0; 3]; nat];
    let zero_quadrupoles = vec![[[0.0; 3]; 3]; nat];
    let mut derivatives = (0..ncomp)
        .map(|component| {
            let moved_atom = component / 3;
            let moved_axis = component % 3;
            let dipole_kernel_scale = if crate::diagnostics::flag("DIAG_AES_NO_SMU") {
                vec![0.0; nat]
            } else {
                (0..nat)
                    .map(|atom| {
                        let denom = (coordination[atom] + 1.0e-12).sqrt();
                        if denom <= 0.0 {
                            0.0
                        } else {
                            0.5 * aes_parameters.dipole_scales[atom] / denom
                                * coordination_derivatives[atom][moved_atom][moved_axis]
                        }
                    })
                    .collect()
            };
            // Moments only: the base `multipoles` above keep the geometry
            // (design §12 (response caching and streaming (iv)) increment 3 — the former per-block
            // `pair_radii` clone was an `nat²·3N` object nobody read).
            crate::formula::AesMultipoleDerivative {
                charges: charge_derivatives
                    .and_then(|items| items.get(component).cloned())
                    .unwrap_or_else(|| zero_charges.clone()),
                dipoles: zero_dipoles.clone(),
                quadrupoles: zero_quadrupoles.clone(),
                dipole_kernel_scale: Some(dipole_kernel_scale),
            }
        })
        .collect::<Vec<_>>();
    let mut second_moment_derivatives = vec![zero_quadrupoles; ncomp];

    // Work items: one per (shell pair, gauge/target atom). The heavy integral
    // contractions per item are independent and run in parallel (chunked); the
    // small per-item results are then merged IN ITEM ORDER, so the accumulation
    // order — and therefore the result — is deterministic and identical to the
    // former sequential loop.
    let images = super::image_folds::kernel_images(molecule.cell(), |cell| {
        crate::periodic::lattice_translations_within(
            cell,
            aes_moment_image_cutoff(shells),
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )
    })?;
    #[cfg(test)]
    let images = images.filter(|_| !FORCE_INDEPENDENT_GAUGES.with(std::cell::Cell::get));
    let mut general_pairs: Option<Vec<(usize, usize)>> = None;
    if let Some(images) = images {
        general_pairs = Some(merge_folded_aes_derivatives(
            &images,
            shells,
            density,
            options,
            basis_coordination_derivatives,
            &mut derivatives,
            &mut second_moment_derivatives,
            basis_response.as_deref_mut(),
        )?);
    }
    if general_pairs.as_ref().is_none_or(|pairs| !pairs.is_empty()) {
        use rayon::prelude::*;
        let mut items = aes_moment_derivative_work_items(molecule, shells)?;
        if let Some(pairs) = &general_pairs {
            items.retain(|item| pairs.contains(&(item.left_index, item.right_index)));
        }
        // The two gauge items of a pair (weight ½ each, pushed consecutively)
        // are one unit: one shell-pair pass at the left gauge serves both.
        let mut units: Vec<std::ops::Range<usize>> = Vec::new();
        let mut index = 0;
        while index < items.len() {
            let width = if items[index].weight == 1.0 { 1 } else { 2 };
            units.push(index..index + width);
            index += width;
        }
        #[cfg(test)]
        let independent_gauges = FORCE_INDEPENDENT_GAUGES.with(std::cell::Cell::get);
        #[cfg(not(test))]
        let independent_gauges = false;
        for unit_chunk in units.chunks(64) {
            let chunk = &items[unit_chunk[0].start..unit_chunk[unit_chunk.len() - 1].end];
            let chunk_data: Vec<AesPairDerivativeData> = {
                let _scope = profiler::profile_scope("aes_mult.deriv_compute");
                let per_unit = unit_chunk
                    .par_iter()
                    .map(|unit| -> Result<Vec<AesPairDerivativeData>> {
                        match &items[unit.clone()] {
                            [item] => Ok(vec![compute_aes_pair_derivative_data(
                                shells, density, options, item,
                            )?]),
                            [left, right] if independent_gauges => Ok(vec![
                                compute_aes_pair_derivative_data(shells, density, options, left)?,
                                compute_aes_pair_derivative_data(shells, density, options, right)?,
                            ]),
                            [left, right] => {
                                let (a, b) = compute_aes_pair_derivative_data_gauges(
                                    shells, density, options, left, right,
                                )?;
                                Ok(vec![a, b])
                            }
                            _ => unreachable!("a unit is one or two items"),
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                per_unit.into_iter().flatten().collect()
            };
            let _scope = profiler::profile_scope("aes_mult.deriv_merge");
            for (item, data) in chunk.iter().zip(&chunk_data) {
                merge_aes_pair_derivative_data(
                    shells,
                    options,
                    basis_coordination_derivatives,
                    item,
                    data,
                    &mut derivatives,
                    &mut second_moment_derivatives,
                )?;
                if let Some(response) = basis_response.as_deref_mut() {
                    response.absorb(shells, item, &data.response);
                }
            }
        }
    }

    for component in 0..ncomp {
        for atom_index in 0..nat {
            // Match the raw-moment convention above (SI Eq. 112b / tblite): no
            // per-element pa_aes_dip_scale on the AES dipole derivatives.
            let dip_scale = if crate::diagnostics::flag("DIAG_AES_MOMENT_DIPSCALE") {
                aes_parameters.dipole_scales[atom_index]
            } else {
                1.0
            };
            for axis in 0..3 {
                derivatives[component].dipoles[atom_index][axis] *= dip_scale;
            }

            let trace = second_moment_derivatives[component][atom_index][0][0]
                + second_moment_derivatives[component][atom_index][1][1]
                + second_moment_derivatives[component][atom_index][2][2];
            for row in 0..3 {
                for col in 0..3 {
                    derivatives[component].quadrupoles[atom_index][row][col] =
                        1.5 * second_moment_derivatives[component][atom_index][row][col];
                    if row == col {
                        derivatives[component].quadrupoles[atom_index][row][col] -= 0.5 * trace;
                    }
                }
            }
        }
    }

    Ok((multipoles, Some(derivatives)))
}

/// The moment derivatives, one unit per shell pair with its
/// images already summed ([`super::image_folds::fold_moment_derivatives`]).
/// Returns the pairs that have to take the general route.
#[allow(clippy::too_many_arguments)]
fn merge_folded_aes_derivatives(
    images: &[crate::periodic::LatticeImage],
    shells: &[ShellBasis],
    density: &Matrix,
    options: &GeneratedScfOptions,
    basis_coordination_derivatives: &[Vec<[f64; 3]>],
    derivatives: &mut [crate::formula::AesMultipoleDerivative],
    second_moment_derivatives: &mut [Vec<[[f64; 3]; 3]>],
    mut basis_response: Option<&mut AesBasisResponse>,
) -> Result<Vec<(usize, usize)>> {
    use rayon::prelude::*;
    let cutoff = aes_moment_image_cutoff(shells);
    let have_dq = options.initial_charge_derivatives.is_some();
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|left| (left..shells.len()).map(move |right| (left, right)))
        .collect();
    let mut general = Vec::new();
    for chunk in pairs.chunks(1024) {
        let compute_scope = profiler::profile_scope("aes_mult.deriv_compute");
        let folded: Vec<_> = chunk
            .par_iter()
            .map(|&(left_index, right_index)| {
                let (left, right) = (&shells[left_index], &shells[right_index]);
                super::image_folds::fold_moment_derivatives(
                    left,
                    right,
                    &super::image_folds::response_sets(left, right, have_dq, false),
                    super::image_folds::Motion::centre(left.atom_index != right.atom_index),
                    &pair_density_weight([left, right], density),
                    aes_moment_displacements(left, right, images, cutoff).into_iter(),
                )
            })
            .collect();
        drop(compute_scope);
        let _scope = profiler::profile_scope("aes_mult.deriv_merge");
        for (&(left_index, right_index), folded) in chunk.iter().zip(folded) {
            let Some(gauges) = folded else {
                general.push((left_index, right_index));
                continue;
            };
            let atoms = [shells[left_index].atom_index, shells[right_index].atom_index];
            for (target_atom, moments) in atoms.into_iter().zip(gauges) {
                let item = AesDerivativeWorkItem {
                    left_index,
                    right_index,
                    same_shell: left_index == right_index,
                    target_atom,
                    // The gradients below include the gauge, which moves with
                    // its atom.
                    origin: shells[left_index].center,
                    weight: 0.5,
                    translation: [0.0; 3],
                };
                let gradient = |power: usize| AesMomentContractionGradient {
                    d_center_a: moments.gradient[power],
                    d_center_b: moments.gradient[power].map(|value| -value),
                    d_origin: [0.0; 3],
                };
                let data = AesPairDerivativeData {
                    dipole_gradients: std::array::from_fn(gradient),
                    second_moment_gradients: std::array::from_fn(|k| gradient(3 + k)),
                    response: moments.responses,
                };
                merge_aes_pair_derivative_data(
                    shells,
                    options,
                    basis_coordination_derivatives,
                    &item,
                    &data,
                    derivatives,
                    second_moment_derivatives,
                )?;
                if let Some(response) = basis_response.as_deref_mut() {
                    response.absorb(shells, &item, &data.response);
                }
            }
        }
    }
    Ok(general)
}

/// Enumerate the AES multipole-derivative work items (one per shell pair ×
/// lattice image × gauge/target atom) with the PBC Phase-7 folding convention:
/// left gauge home, right gauge translated; the same-atom HOME pair is one
/// weight-1.0 item, every other pair (different atom OR image) is two
/// weight-0.5 items (a gauge on each side). Shared by the Cartesian
/// moment-derivative build ([`build_aes_atomic_multipoles_with_derivatives`])
/// and the strain (stress) leg ([`aes_moment_value_stress_periodic`]) so the
/// two enumerations can never drift.
///
/// # The image set is the value cache's, image for image
///
/// Under a cell every image — the HOME one included — passes the SAME screen
/// the value cache ([`build_aes_moment_block_cache`]) applies: the separation
/// cap [`aes_moment_image_cutoff`] and the overlap screen; a shell pair none of
/// whose images passes contributes its NEAREST image, as the cache's fallback
/// does. Until the home pair was never screened here: in a
/// supercell longer than the cap a home pair beyond it (a Li–H pair of the
/// LiH chain on the `[4,1,1]` torus, whose diffuse blocks are ~1e-8 there) was
/// differentiated although the value did not contain it, while its
/// translation-equivalent image pair was screened out — so the derivative was
/// not the derivative of the value, and the `F_R` columns of equivalent cells
/// differed by ~1e-7 (measured: the q-phased kernel's q-symmetry check of
/// `tests/dynmat_q.rs` at `q = 1/4`, relative defect 8.7e-8 against 1e-8).
pub(crate) fn aes_moment_derivative_work_items(
    molecule: &Molecule,
    shells: &[ShellBasis],
) -> Result<Vec<AesDerivativeWorkItem>> {
    let mut items = Vec::new();
    let moment_cutoff = aes_moment_image_cutoff(shells);
    let image_translations: Vec<(bool, [f64; 3])> = match molecule.cell() {
        Some(cell) => crate::periodic::lattice_translations_within(
            cell,
            moment_cutoff,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?
        .iter()
        .map(|image| (image.is_home(), image.translation))
        .collect(),
        None => vec![(true, [0.0; 3])],
    };
    let periodic = molecule.cell().is_some();
    for left_index in 0..shells.len() {
        for right_index in left_index..shells.len() {
            let left = &shells[left_index];
            let right = &shells[right_index];
            // The value cache's selection (module doc above): every image that
            // passes the cap and the overlap screen, or the nearest image when
            // none does. A molecule has the home image only, unscreened.
            let mut selected: Vec<(bool, [f64; 3])> = Vec::new();
            let mut nearest = (true, [0.0; 3]);
            let mut nearest_separation = f64::INFINITY;
            for &(is_home, t) in &image_translations {
                if !periodic {
                    selected.push((is_home, t));
                    continue;
                }
                // The separation exactly as the cache forms it (the square
                // root of the sum), so the cap and the nearest-image choice
                // are decided on the same f64 value.
                let separation: f64 = (0..3)
                    .map(|axis| {
                        let d = left.center[axis] - (right.center[axis] + t[axis]);
                        d * d
                    })
                    .sum::<f64>()
                    .sqrt();
                if separation < nearest_separation {
                    nearest_separation = separation;
                    nearest = (is_home, t);
                }
                if separation > moment_cutoff
                    || shell_pair_overlap_negligible(
                        left,
                        right,
                        separation * separation,
                        AES_SCREEN_LN_TOL,
                    )
                {
                    continue;
                }
                selected.push((is_home, t));
            }
            if selected.is_empty() {
                selected.push(nearest);
            }
            for &(is_home, t) in &selected {
                let shifted_center = [
                    right.center[0] + t[0],
                    right.center[1] + t[1],
                    right.center[2] + t[2],
                ];
                if left.atom_index == right.atom_index && is_home {
                    items.push(AesDerivativeWorkItem {
                        left_index,
                        right_index,
                        same_shell: left_index == right_index,
                        target_atom: left.atom_index,
                        origin: left.center,
                        weight: 1.0,
                        translation: t,
                    });
                } else {
                    // The value fold contracts diagonal (l == r) image blocks
                    // single-direction (same_shell = true); image items must
                    // match or the response channel doubles.
                    let same_shell = left_index == right_index;
                    items.push(AesDerivativeWorkItem {
                        left_index,
                        right_index,
                        same_shell,
                        target_atom: left.atom_index,
                        origin: left.center,
                        weight: 0.5,
                        translation: t,
                    });
                    items.push(AesDerivativeWorkItem {
                        left_index,
                        right_index,
                        same_shell,
                        target_atom: right.atom_index,
                        origin: shifted_center,
                        weight: 0.5,
                        translation: t,
                    });
                }
            }
        }
    }
    Ok(items)
}

/// MOMENT-VALUE strain leg of the periodic AES multipole electrostatics: the
/// contribution to the stress from the atomic multipole moments THEMSELVES
/// responding to strain (the overlap-moment integrals move with the atoms),
/// contracted with the frozen AES multipole potential `∂E/∂μ`
/// (`dipole_potential`/`quadrupole_potential`, as produced by
/// [`crate::formula::aes_atomic_multipole_energy_potential_periodic`]). It is
/// the strain sibling of the geometric moment-derivative leg built by
/// [`build_aes_atomic_multipoles_with_derivatives`] (the `d_center_a`/
/// `d_center_b`/`d_origin` scatter): reusing the SAME work-item enumeration and
/// the SAME per-pair moment gradients
/// ([`contract_aes_shell_pair_moment_gradients`]), each Cartesian scatter
/// `signed_weight · d_center` becomes the virial
/// `signed_weight · d_center_α · position_β`, where the RIGHT shell carries the
/// image-shifted center and the traceless-quadrupole gauge uses `origin`.
///
/// ★Self-image rule: the Cartesian derivative SKIPS same-atom pairs (home AND
/// image) because all three centers ride the one atom and move rigidly ⇒ zero
/// force. Under STRAIN a same-atom IMAGE pair (`i@0 × i@T`, `T ≠ 0`) is NOT
/// rigid — `T` scales — so it DOES contribute; only the same-atom HOME pair
/// (all centers coincident, `δ = 0`) stays strain-invariant and is skipped (its
/// `d_center_a + d_center_b + d_origin` sum is zero anyway). Hence this calls
/// [`contract_aes_shell_pair_moment_gradients`] directly rather than
/// `compute_aes_pair_derivative_data` (which zeroes every same-atom pair).
///
/// Frozen density/charges/CN/coefficients: the charge/CN/basis-coefficient
/// response channels of the moments ride their own strain foundations
/// (`dq_EEQ/dε`, `dCN/dε`) at assembly. Caller forms `σ = W/V`.
pub(crate) fn aes_moment_value_stress_periodic(
    molecule: &Molecule,
    shells: &[ShellBasis],
    density: &Matrix,
    dipole_potential: &[[f64; 3]],
    quadrupole_potential: &[[[f64; 3]; 3]],
) -> Result<[[f64; 3]; 3]> {
    let nat = molecule.len();
    if dipole_potential.len() != nat || quadrupole_potential.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "AES moment-value stress potential".to_string(),
            expected: format!("{nat} dipole and quadrupole potentials"),
            actual: format!(
                "{} dipole and {} quadrupole potentials",
                dipole_potential.len(),
                quadrupole_potential.len()
            ),
        });
    }
    let legs = map_moment_pairs(molecule, shells, |pair, displacements| {
        let weight = pair_density_weight(pair, density);
        let Some(gauges) = super::image_folds::fold_moment_derivatives(
            pair[0],
            pair[1],
            &[None; 4],
            super::image_folds::Motion::Strain,
            &weight,
            displacements.iter().copied(),
        ) else {
            return Err(super::periodic_band::invalid_shell(pair));
        };
        let mut leg = [0.0; 9];
        for (shell, moments) in pair.into_iter().zip(gauges) {
            let atom = shell.atom_index;
            let adjoint = moment_adjoint(dipole_potential[atom], quadrupole_potential[atom]);
            for (strain, adjoint) in moments.strain.iter().zip(adjoint) {
                for (sum, value) in leg.iter_mut().zip(strain) {
                    *sum -= 0.5 * adjoint * value;
                }
            }
        }
        Ok(leg)
    })?;
    Ok(super::periodic_band::sum_strain_legs(&legs))
}

/// AES moment-value BASIS strain leg (leg 5 of the analytic AES stress
/// sector). The q-vSZP coefficients respond to strain through the basis CN
/// and the EEQ-BC charges, so the atomic multipole moments carry a term
/// `dμ/dε = Σ_sides (∂μ/∂coeff_side)·(dcoeff_dcn·dCN_side/dε +
/// dcoeff_dq·dq_side/dε)` — the strain sibling of
/// `merge_aes_pair_response_moments` (which the production Cartesian force
/// path has always included), contracted with the effective dipole/quadrupole
/// potentials like [`aes_moment_value_stress_periodic`] (same-atom pairs
/// KEPT: geometric derivative zero, response nonzero).
///
/// ★History (revised): a displaced-AgCl total-FD experiment
/// originally read this leg as a double count and left it unwired. The
/// frozen-density strain probes (`aes_frozen_density_strain_probe*` in
/// `calculator::periodic_stress`) later showed the leg IS part of the
/// explicit ∂E_AES/∂ε|_P on every fixture — on today's code its AgCl size is
/// σ ≈ 3e-8 (below that gate's 1e-7 floor, so AgCl never could arbitrate),
/// while on short-bond cells it is the dominant term the assembly was
/// missing (σ 1.39e-5 at full default physics on the compact water cell).
pub(crate) fn aes_moment_basis_strain_stress_periodic(
    molecule: &Molecule,
    shells: &[ShellBasis],
    density: &Matrix,
    dipole_potential: &[[f64; 3]],
    quadrupole_potential: &[[[f64; 3]; 3]],
    cn_strain: &[[[f64; 3]; 3]],
    q_strain: &[[[f64; 3]; 3]],
) -> Result<[[f64; 3]; 3]> {
    let nat = molecule.len();
    if cn_strain.len() != nat || q_strain.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "AES basis-strain stress foundations".to_string(),
            expected: format!("{nat} per-atom strain tensors"),
            actual: format!(
                "{} CN and {} q strain tensors",
                cn_strain.len(),
                q_strain.len()
            ),
        });
    }
    let legs = map_moment_pairs(molecule, shells, |pair, displacements| {
        let weight = pair_density_weight(pair, density);
        let Some(gauges) = super::image_folds::fold_moment_derivatives(
            pair[0],
            pair[1],
            &super::image_folds::response_sets(pair[0], pair[1], true, false),
            super::image_folds::Motion::None,
            &weight,
            displacements.iter().copied(),
        ) else {
            return Err(super::periodic_band::invalid_shell(pair));
        };
        let mut leg = [0.0; 4];
        for (shell, moments) in pair.into_iter().zip(gauges) {
            let atom = shell.atom_index;
            let adjoint = moment_adjoint(dipole_potential[atom], quadrupole_potential[atom]);
            for (sum, response) in leg.iter_mut().zip(moments.responses) {
                for (value, adjoint) in response.iter().flatten().zip(adjoint) {
                    *sum -= 0.5 * adjoint * value;
                }
            }
        }
        Ok((pair.map(|shell| shell.atom_index), leg))
    })?;
    Ok(super::periodic_band::sum_chain_legs(
        &legs,
        super::image_folds::StrainChains {
            charge: Some(q_strain),
            coordination: cn_strain,
        },
    ))
}

/// The AES energy's derivative with respect to each atom's q-vSZP basis
/// DRIVERS through the moment integrals: `(∂E_AES/∂q_A, ∂E_AES/∂CN^{basis}_A)`
/// at fixed density, the two per-atom adjoints an NN-xTB `eeqbc_chi` (and,
/// under the global basis-CN form, `cn_covalent_radius`) slope contracts with
/// `∂q/∂χ` / `∂CN/∂r_cov` (design §12 (NN-xTB performance)).
///
/// The per-atom sibling of [`aes_moment_basis_strain_stress_periodic`]: the
/// SAME enumeration ([`aes_moment_derivative_work_items`]), the SAME per-pair
/// coefficient-response moments ([`aes_pair_response_moments_gated`]) and the
/// SAME effective potential at the gauge atom (the dipole potential, and the
/// quadrupole potential mapped onto the raw second moments by
/// [`quadrupole_second_moment_adjoint`] — the traceless `1.5 M − 0.5 tr M`
/// the moments are stored as), with the strain tensors replaced by a unit
/// driver on the shell's own atom. A same-atom pair is kept (its geometric
/// derivative is zero, its coefficient response is not).
///
/// The Mulliken MONOPOLES are not here: they move with `S` and reach `q_EEQ`
/// through the charge-potential fold of the `∂S` adjoint.
///
/// # Errors
/// A potential table whose length is not the atom count; any per-pair
/// integral failure.
pub(crate) fn aes_moment_basis_driver_adjoint(
    molecule: &Molecule,
    shells: &[ShellBasis],
    density: &Matrix,
    dipole_potential: &[[f64; 3]],
    quadrupole_potential: &[[[f64; 3]; 3]],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let nat = molecule.len();
    if dipole_potential.len() != nat || quadrupole_potential.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "AES basis-driver adjoint potentials".to_string(),
            expected: format!("{nat} dipole and quadrupole potentials"),
            actual: format!(
                "{} dipole and {} quadrupole potentials",
                dipole_potential.len(),
                quadrupole_potential.len()
            ),
        });
    }
    let items = aes_moment_derivative_work_items(molecule, shells)?;
    use rayon::prelude::*;
    // Per item: (left atom, right atom, [left_dq, left_dcn, right_dq,
    // right_dcn] contracted with the effective potential).
    let partials = items
        .par_iter()
        .map(|item| -> Result<(usize, usize, [f64; 4])> {
            let left = &shells[item.left_index];
            let right_home = &shells[item.right_index];
            let translated;
            let right = if item.translation == [0.0; 3] {
                right_home
            } else {
                let mut shifted = right_home.clone();
                for axis in 0..3 {
                    shifted.center[axis] += item.translation[axis];
                }
                translated = shifted;
                &translated
            };
            let response = aes_pair_response_moments_gated(
                left,
                right,
                density,
                item.same_shell,
                item.origin,
                true,
            )?;
            let target = item.target_atom;
            let signed_weight = -item.weight;
            let vquad = quadrupole_potential[target];
            let mut effective = [0.0; 9];
            effective[..3].copy_from_slice(&dipole_potential[target]);
            for (k, &(row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
                effective[3 + k] = quadrupole_second_moment_adjoint(vquad, row, col);
            }
            let mut out = [0.0; 4];
            for (slot, moments) in out.iter_mut().zip(response.iter()) {
                if let Some(values) = moments {
                    let mut sum = 0.0;
                    for (veff, value) in effective.iter().zip(values.iter()) {
                        sum += veff * value;
                    }
                    *slot = signed_weight * sum;
                }
            }
            Ok((left.atom_index, right_home.atom_index, out))
        })
        .collect::<Result<Vec<_>>>()?;
    // Summed in item order (see `aes_moment_basis_strain_stress_periodic`):
    // the result depends on the enumeration only, not on the thread schedule.
    let mut charge = vec![0.0; nat];
    let mut coordination = vec![0.0; nat];
    for (left_atom, right_atom, [left_dq, left_dcn, right_dq, right_dcn]) in partials {
        charge[left_atom] += left_dq;
        coordination[left_atom] += left_dcn;
        charge[right_atom] += right_dq;
        coordination[right_atom] += right_dcn;
    }
    Ok((charge, coordination))
}

/// The nine `∂y_A/∂ε_αβ|_P` of the AES atomic multipoles (the periodic Jet seed) — the
/// UNCONTRACTED strain sibling of the Cartesian derivative buffers
/// [`build_aes_atomic_multipoles_with_derivatives`] returns, and the `dy` the
/// strain Fock derivative's `T·dy/dε` half consumes through the potential's
/// linearity in the multipoles.
///
/// It runs the SAME enumeration ([`aes_moment_derivative_work_items`]) over
/// the SAME two per-pair carriers the two contracted stress legs use, with
/// the effective-potential contraction left out:
///
/// - the GEOMETRIC moment response of [`aes_moment_value_stress_periodic`],
///   each Cartesian scatter `signed_weight · d_center_α` virial-recombined as
///   `signed_weight · d_center_α · position_β` (right shell at its
///   image-shifted centre, quadrupole gauge at `origin`). The same-atom HOME
///   pair is skipped: all three centres ride the one atom, so
///   `d_center_a + d_center_b + d_origin = 0` multiplies one position and the
///   leg is identically zero. Same-atom IMAGE pairs are KEPT — `T` scales
///   under strain, so they are not rigid.
/// - the q-vSZP COEFFICIENT response of
///   [`aes_moment_basis_strain_stress_periodic`] through `dq_EEQ/dε`
///   (`q_strain`) and `dCN_basis/dε` (`cn_strain`), same-atom pairs kept
///   (geometric derivative zero, response non-zero).
///
/// The monopole slot carries the Mulliken atomic-charge strain response
/// `dq_A/dε|_P` the caller supplies (`charge_strain`), so a returned block is
/// a complete `dy` multipole set: `damping`, `radii`, `pair_radii` and the
/// stored `dipole_kernel_scale` are copied from `base`, which makes it valid
/// input to `aes_atomic_multipole_energy_potential_periodic` (whose kernel
/// `T` must be the base one — the `S_mu(CN)` chain is the OTHER half, and
/// belongs to `jet::builder::aes_interaction`).
///
/// Returns nine blocks in the component order `3α+β`.
///
/// # Errors
/// A per-atom strain table whose length is not the atom count; any per-pair
/// integral failure.
pub(crate) fn aes_atomic_multipole_strain_derivatives(
    molecule: &Molecule,
    shells: &[ShellBasis],
    density: &Matrix,
    base: &crate::formula::AesAtomicMultipoles,
    dipole_scales: &[f64],
    charge_strain: &[[[f64; 3]; 3]],
    cn_strain: &[[[f64; 3]; 3]],
    q_strain: &[[[f64; 3]; 3]],
) -> Result<Vec<crate::formula::AesAtomicMultipoles>> {
    let nat = molecule.len();
    if charge_strain.len() != nat
        || cn_strain.len() != nat
        || q_strain.len() != nat
        || dipole_scales.len() != nat
    {
        return Err(GxtbError::DimensionMismatch {
            context: "AES atomic multipole strain derivatives".to_string(),
            expected: format!("{nat} per-atom strain tensors and dipole scales"),
            actual: format!(
                "{} charge, {} CN, {} q strain tensors and {} dipole scales",
                charge_strain.len(),
                cn_strain.len(),
                q_strain.len(),
                dipole_scales.len()
            ),
        });
    }
    let items = aes_moment_derivative_work_items(molecule, shells)?;
    // [component 3α+β][atom] accumulators. The heavy per-item integral
    // contractions run in parallel chunks and are merged IN ITEM ORDER, so the
    // accumulation order — and the result — is deterministic (the production
    // `build_aes_atomic_multipoles_with_derivatives` pattern).
    let mut dipoles = vec![vec![[0.0f64; 3]; nat]; 9];
    let mut second_moments = vec![vec![[[0.0f64; 3]; 3]; nat]; 9];
    {
        use rayon::prelude::*;
        for chunk in items.chunks(128) {
            let chunk_data = chunk
                .par_iter()
                .map(|item| aes_pair_strain_moment_carriers(shells, density, item))
                .collect::<Result<Vec<_>>>()?;
            for (item, (gradients, response)) in chunk.iter().zip(&chunk_data) {
                let left = &shells[item.left_index];
                let right_home = &shells[item.right_index];
                let r_left = left.center;
                let r_right = [
                    right_home.center[0] + item.translation[0],
                    right_home.center[1] + item.translation[1],
                    right_home.center[2] + item.translation[2],
                ];
                let r_origin = item.origin;
                let target = item.target_atom;
                let signed_weight = -item.weight;
                let [left_dq, left_dcn, right_dq, right_dcn] = response;
                for a in 0..3 {
                    for b in 0..3 {
                        let component = 3 * a + b;
                        let mut moments = [0.0f64; 9];
                        for (power, gradient) in gradients.iter().enumerate() {
                            moments[power] += signed_weight
                                * (gradient.d_center_a[a] * r_left[b]
                                    + gradient.d_center_b[a] * r_right[b]
                                    + gradient.d_origin[a] * r_origin[b]);
                        }
                        let mut add = |vector: &Option<[f64; 9]>, scalar: f64| {
                            if let Some(values) = vector
                                && scalar != 0.0
                            {
                                for (slot, value) in moments.iter_mut().zip(values.iter()) {
                                    *slot += signed_weight * scalar * value;
                                }
                            }
                        };
                        add(left_dq, q_strain[left.atom_index][a][b]);
                        add(left_dcn, cn_strain[left.atom_index][a][b]);
                        add(right_dq, q_strain[right_home.atom_index][a][b]);
                        add(right_dcn, cn_strain[right_home.atom_index][a][b]);
                        for axis in 0..3 {
                            dipoles[component][target][axis] += moments[axis];
                        }
                        for (index, &(row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
                            let value = moments[3 + index];
                            second_moments[component][target][row][col] += value;
                            if row != col {
                                second_moments[component][target][col][row] += value;
                            }
                        }
                    }
                }
            }
        }
    }

    let moment_dipscale = crate::diagnostics::flag("DIAG_AES_MOMENT_DIPSCALE");
    let mut out = Vec::with_capacity(9);
    for component in 0..9 {
        let alpha = component / 3;
        let beta = component % 3;
        let mut block = crate::formula::AesAtomicMultipoles {
            charges: (0..nat)
                .map(|atom| charge_strain[atom][alpha][beta])
                .collect(),
            dipoles: vec![[0.0; 3]; nat],
            quadrupoles: vec![[[0.0; 3]; 3]; nat],
            damping: base.damping,
            radii: base.radii.clone(),
            pair_radii: base.pair_radii.clone(),
            dipole_kernel_scale: base.dipole_kernel_scale.clone(),
        };
        for atom in 0..nat {
            // Match the raw-moment convention (SI Eq. 112b / tblite): no
            // per-element pa_aes_dip_scale on the AES dipole derivatives.
            let dip_scale = if moment_dipscale {
                dipole_scales[atom]
            } else {
                1.0
            };
            for axis in 0..3 {
                block.dipoles[atom][axis] = dip_scale * dipoles[component][atom][axis];
            }
            let trace = second_moments[component][atom][0][0]
                + second_moments[component][atom][1][1]
                + second_moments[component][atom][2][2];
            for row in 0..3 {
                for col in 0..3 {
                    block.quadrupoles[atom][row][col] =
                        1.5 * second_moments[component][atom][row][col];
                    if row == col {
                        block.quadrupoles[atom][row][col] -= 0.5 * trace;
                    }
                }
            }
        }
        out.push(block);
    }
    Ok(out)
}

/// The two per-item carriers of [`aes_atomic_multipole_strain_derivatives`]:
/// the density-contracted geometric moment gradients (zero for the rigid
/// same-atom HOME pair) and the q-vSZP coefficient-response moments.
fn aes_pair_strain_moment_carriers(
    shells: &[ShellBasis],
    density: &Matrix,
    item: &AesDerivativeWorkItem,
) -> Result<([AesMomentContractionGradient; 9], [Option<[f64; 9]>; 4])> {
    let left = &shells[item.left_index];
    let right_home = &shells[item.right_index];
    let translated;
    let right = if item.translation == [0.0; 3] {
        right_home
    } else {
        let mut shifted = right_home.clone();
        for axis in 0..3 {
            shifted.center[axis] += item.translation[axis];
        }
        translated = shifted;
        &translated
    };
    let rigid_home = left.atom_index == right_home.atom_index && item.translation == [0.0; 3];
    let gradients = if rigid_home {
        [AesMomentContractionGradient {
            d_center_a: [0.0; 3],
            d_center_b: [0.0; 3],
            d_origin: [0.0; 3],
        }; 9]
    } else {
        contract_aes_shell_pair_moment_gradients(
            left,
            right,
            density,
            item.same_shell,
            item.origin,
        )?
    };
    let response =
        aes_pair_response_moments_gated(left, right, density, item.same_shell, item.origin, true)?;
    Ok((gradients, response))
}

/// The nine AO matrices `Σ_A V_A · ∂D^A_μν/∂ε_αβ` (the periodic Jet seed): the
/// `map_deriv(V)` half of the AES strain Fock derivative at a FIXED atomic
/// multipole potential `V`.
///
/// This is the strain sibling of the Cartesian
/// `hessian::fock_geometry::aes_fock_from_potential_geometry_derivative`, and
/// the PERIODIC form production has never had — its Cartesian AES `F_R` under
/// PBC is a cell-preserving finite-difference row (the `fock_geometry` module
/// ledger), because the analytic Cartesian chain is a home-cell pair loop with
/// no image sum. Here the image sum is the work-item enumeration itself, so
/// there is nothing to add: each Cartesian moment-block derivative channel
/// (`d_center_a` / `d_center_b` / `d_origin`, uncontracted, from
/// `moment_grad_cgto_multi`) enters as the virial `d_center_α · position_β`
/// with the right shell at its image-shifted centre, and the q-vSZP
/// coefficient-response channels are the four substituted-coefficient blocks
/// scaled by `dq_EEQ/dε` (`q_strain`) and `dCN_basis/dε` (`cn_strain`).
/// Blocks are contracted through the SAME production accumulator
/// [`accumulate_aes_shell_pair_potential_fock`] at the SAME gauge weights the
/// map uses, and symmetrized like it.
///
/// The enumeration matches [`build_aes_moment_block_cache`]'s image fold
/// except that the cache also screens the HOME image pair; a home pair below
/// that screen contributes a block of order `1e-16`, so the two agree to well
/// below any gate here (the same property the production
/// [`aes_moment_value_stress_periodic`] leg has, which meets a `1e-6` FD gate).
///
/// # Errors
/// A per-atom strain table whose length is not the atom count; a potential
/// whose per-atom arrays disagree; any per-pair integral failure.
pub(crate) fn aes_fock_from_potential_strain_derivative(
    view: &GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[ShellBasis],
    potential: &crate::formula::AesAtomicMultipolePotential,
    cn_strain: &[[[f64; 3]; 3]],
    q_strain: &[[[f64; 3]; 3]],
) -> Result<Vec<Matrix>> {
    let nat = molecule.len();
    if cn_strain.len() != nat || q_strain.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "AES strain Fock map derivative".to_string(),
            expected: format!("{nat} per-atom strain tensors"),
            actual: format!(
                "{} CN and {} q strain tensors",
                cn_strain.len(),
                q_strain.len()
            ),
        });
    }
    if potential.charge_potential.len() != nat
        || potential.dipole_potential.len() != nat
        || potential.quadrupole_potential.len() != nat
    {
        return Err(GxtbError::DimensionMismatch {
            context: "AES strain Fock map derivative potential".to_string(),
            expected: format!("{nat} charge, dipole and quadrupole potentials"),
            actual: format!(
                "{} charge, {} dipole, {} quadrupole potentials",
                potential.charge_potential.len(),
                potential.dipole_potential.len(),
                potential.quadrupole_potential.len()
            ),
        });
    }
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    let items = aes_moment_derivative_work_items(molecule, shells)?;
    let mut out = vec![Matrix::zeros(nao, nao); 9];
    {
        use rayon::prelude::*;
        for chunk in items.chunks(64) {
            let chunk_blocks = chunk
                .par_iter()
                .map(|item| {
                    aes_pair_moment_block_strain_derivative(shells, item, cn_strain, q_strain)
                })
                .collect::<Result<Vec<_>>>()?;
            for (item, blocks) in chunk.iter().zip(&chunk_blocks) {
                let left = &shells[item.left_index];
                let right = &shells[item.right_index];
                let target_z = molecule.atoms()[item.target_atom].atomic_number;
                for (component, matrix) in out.iter_mut().enumerate() {
                    accumulate_aes_shell_pair_potential_fock(
                        view,
                        left,
                        right,
                        item.same_shell,
                        item.target_atom,
                        target_z,
                        &blocks[component],
                        item.weight,
                        potential,
                        matrix,
                    )?;
                }
            }
        }
    }
    for matrix in &mut out {
        matrix.symmetrize();
    }
    Ok(out)
}

/// The nine strain derivatives of one work item's 9 spherical AES moment
/// blocks, `[component 3α+β][power]` — the uncontracted per-pair carrier of
/// [`aes_fock_from_potential_strain_derivative`].
fn aes_pair_moment_block_strain_derivative(
    shells: &[ShellBasis],
    item: &AesDerivativeWorkItem,
    cn_strain: &[[[f64; 3]; 3]],
    q_strain: &[[[f64; 3]; 3]],
) -> Result<Vec<Vec<Matrix>>> {
    let left = &shells[item.left_index];
    let right_home = &shells[item.right_index];
    let translated;
    let right = if item.translation == [0.0; 3] {
        right_home
    } else {
        let mut shifted = right_home.clone();
        for axis in 0..3 {
            shifted.center[axis] += item.translation[axis];
        }
        translated = shifted;
        &translated
    };
    let n_powers = AES_MOMENT_POWERS.len();
    let left_tuples = crate::formula::cartesian_angular_tuples(left.angular_momentum);
    let right_tuples = crate::formula::cartesian_angular_tuples(right.angular_momentum);
    let mut cartesian: Vec<Vec<Matrix>> = (0..9)
        .map(|_| {
            (0..n_powers)
                .map(|_| Matrix::zeros(left_tuples.len(), right_tuples.len()))
                .collect()
        })
        .collect();

    let r_left = left.center;
    let r_right = right.center;
    let r_origin = item.origin;
    // The rigid same-atom HOME pair (see the value-stress leg): all three
    // centres are one position and the three channels sum to zero.
    let rigid_home = left.atom_index == right_home.atom_index && item.translation == [0.0; 3];
    if !rigid_home {
        // Every Cartesian pair's batch from one tabulated shell-pair pass (bit
        // for bit the per-pair `moment_grad_cgto_multi`).
        let batches = crate::formula::overlap::moment_grad_blocks_shells(
            &left.shell_functions(&left.coefficients),
            &right.shell_functions(&right.coefficients),
            r_origin,
            &AES_MOMENT_POWERS,
        )?;
        for row in 0..left_tuples.len() {
            for col in 0..right_tuples.len() {
                let batch = &batches[row * right_tuples.len() + col];
                for power in 0..n_powers {
                    for a in 0..3 {
                        let da = batch.d_center_a[power][a];
                        let db = batch.d_center_b[power][a];
                        let dorigin = batch.d_origin[power][a];
                        for b in 0..3 {
                            cartesian[3 * a + b][power][(row, col)] +=
                                da * r_left[b] + db * r_right[b] + dorigin * r_origin[b];
                        }
                    }
                }
            }
        }
    }

    // COEFFICIENT-response channels: the four `(side, dq|dcn)` substituted
    // blocks, each scaled by that side's atom's strain driver.
    let mut sets: Vec<(&[f64], &[f64])> = Vec::with_capacity(4);
    let mut tags: [Option<usize>; 4] = [None; 4];
    if left.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
        tags[0] = Some(sets.len());
        sets.push((&left.response.dcoeff_dq, &right.coefficients));
    }
    if left.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
        tags[1] = Some(sets.len());
        sets.push((&left.response.dcoeff_dcn, &right.coefficients));
    }
    if right.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
        tags[2] = Some(sets.len());
        sets.push((&left.coefficients, &right.response.dcoeff_dq));
    }
    if right.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
        tags[3] = Some(sets.len());
        sets.push((&left.coefficients, &right.response.dcoeff_dcn));
    }
    if !sets.is_empty() {
        let left_atom = left.atom_index;
        let right_atom = right_home.atom_index;
        // Every set's Cartesian blocks from one tabulated pass (each entry bit
        // for bit the per-function `moment_cgto_multi_sets`).
        let (count_a, count_b) = (left_tuples.len(), right_tuples.len());
        let values = crate::formula::overlap::moment_blocks_shells_sets(
            shell_side(left, &left.exponents),
            shell_side(right, &right.exponents),
            r_origin,
            &AES_MOMENT_POWERS,
            &sets,
        )?;
        let at = |set: usize, power: usize, row: usize, col: usize| {
            values[((set * n_powers + power) * count_a + row) * count_b + col]
        };
        for row in 0..count_a {
            for col in 0..count_b {
                for a in 0..3 {
                    for b in 0..3 {
                        let scalars = [
                            q_strain[left_atom][a][b],
                            cn_strain[left_atom][a][b],
                            q_strain[right_atom][a][b],
                            cn_strain[right_atom][a][b],
                        ];
                        for (slot, tag) in tags.iter().enumerate() {
                            let Some(set) = tag else { continue };
                            let scalar = scalars[slot];
                            if scalar == 0.0 {
                                continue;
                            }
                            for power in 0..n_powers {
                                cartesian[3 * a + b][power][(row, col)] +=
                                    scalar * at(*set, power, row, col);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(9);
    for component in cartesian.iter() {
        let mut blocks = Vec::with_capacity(n_powers);
        for cart in component {
            blocks.push(crate::formula::spherical_overlap_from_cartesian(
                cart,
                left.angular_momentum,
                right.angular_momentum,
            )?);
        }
        out.push(blocks);
    }
    Ok(out)
}

/// One (shell pair, gauge/target atom) unit of the AES multipole-derivative
/// build; see the chunked parallel loop in
/// `build_aes_atomic_multipoles_with_derivatives`.
pub(crate) struct AesDerivativeWorkItem {
    pub(crate) left_index: usize,
    pub(crate) right_index: usize,
    pub(crate) same_shell: bool,
    pub(crate) target_atom: usize,
    pub(crate) origin: [f64; 3],
    pub(crate) weight: f64,
    /// Lattice translation of the RIGHT shell (PBC Phase 7); zero for
    /// molecules and home images. The gauge `origin` already carries any
    /// image shift, matching the Phase 6 folded moment blocks.
    pub(crate) translation: [f64; 3],
}

/// Heavy per-item integral contractions (parallel-safe, read-only inputs):
/// the geometric moment gradients for the 3 dipole + 6 second-moment powers
/// and the density-contracted q-vSZP response moments.
pub(crate) struct AesPairDerivativeData {
    dipole_gradients: [AesMomentContractionGradient; 3],
    second_moment_gradients: [AesMomentContractionGradient; 6],
    response: [Option<[f64; 9]>; 4],
}

pub(crate) fn compute_aes_pair_derivative_data(
    shells: &[ShellBasis],
    density: &Matrix,
    options: &GeneratedScfOptions,
    item: &AesDerivativeWorkItem,
) -> Result<AesPairDerivativeData> {
    let left = &shells[item.left_index];
    let translated;
    let right = if item.translation == [0.0; 3] {
        &shells[item.right_index]
    } else {
        let mut shifted = shells[item.right_index].clone();
        for axis in 0..3 {
            shifted.center[axis] += item.translation[axis];
        }
        translated = shifted;
        &translated
    };
    // Same-atom pairs (home onsite AND image) have EXACTLY zero geometric
    // moment derivative: the left shell, right shell, and gauge origin all
    // ride the one atom, so moving it translates the whole integrand and the
    // moment (an intrinsic atomic property) is invariant — the d_center_a +
    // d_center_b + d_origin scatter lands entirely on that atom and cancels.
    // Only the q-vSZP coefficient response survives, so skip the expensive
    // 9-power moment-gradient build for these pairs. (Different-atom pairs
    // genuinely move only one side and need it.)
    let same_atom = left.atom_index == right.atom_index;
    let zero = AesMomentContractionGradient {
        d_center_a: [0.0; 3],
        d_center_b: [0.0; 3],
        d_origin: [0.0; 3],
    };
    let gradients = if same_atom {
        [zero; 9]
    } else {
        contract_aes_shell_pair_moment_gradients(
            left,
            right,
            density,
            item.same_shell,
            item.origin,
        )?
    };
    let mut dipole_gradients = [AesMomentContractionGradient {
        d_center_a: [0.0; 3],
        d_center_b: [0.0; 3],
        d_origin: [0.0; 3],
    }; 3];
    dipole_gradients.copy_from_slice(&gradients[..3]);
    let mut second_moment_gradients = [AesMomentContractionGradient {
        d_center_a: [0.0; 3],
        d_center_b: [0.0; 3],
        d_origin: [0.0; 3],
    }; 6];
    second_moment_gradients.copy_from_slice(&gradients[3..]);
    Ok(AesPairDerivativeData {
        dipole_gradients,
        second_moment_gradients,
        response: aes_pair_response_moments(
            left,
            right,
            density,
            item.same_shell,
            item.origin,
            options,
        )?,
    })
}

/// The powers of the two-gauge unit: the overlap `[0, 0, 0]`, then the nine
/// AES powers in `AES_MOMENT_POWERS` order.
const GAUGE_SHIFT_POWERS: [[usize; 3]; 10] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [2, 0, 0],
    [1, 1, 0],
    [0, 2, 0],
    [1, 0, 1],
    [0, 1, 1],
    [0, 0, 2],
];

/// The index in [`GAUGE_SHIFT_POWERS`] of a power `|p| ≤ 2`.
fn gauge_shift_index(power: [usize; 3]) -> usize {
    GAUGE_SHIFT_POWERS
        .iter()
        .position(|p| *p == power)
        .expect("a power of order at most two")
}

/// `c_p(O₂)` from the moments `c(O₁)` of orders `≤ |p|` about another origin,
/// `δ = O₁ − O₂`: `(r − O₂)ᵖ = Π_k ((r − O₁)_k + δ_k)^{p_k}`, exact for any
/// `|p| ≤ 2` (the binomial expansion, one or two shifted factors).
fn gauge_shifted(values: &[f64; 10], power: [usize; 3], delta: [f64; 3]) -> f64 {
    let order: usize = power.iter().sum();
    let at = |p: [usize; 3]| values[gauge_shift_index(p)];
    match order {
        0 => at(power),
        1 => {
            let i = power.iter().position(|&x| x == 1).expect("order one");
            at(power) + delta[i] * at([0, 0, 0])
        }
        _ => {
            // p = e_i + e_j (i == j allowed).
            let (i, j) = match power.iter().position(|&x| x == 2) {
                Some(i) => (i, i),
                None => {
                    let i = power.iter().position(|&x| x == 1).expect("order two");
                    let j = power.iter().rposition(|&x| x == 1).expect("order two");
                    (i, j)
                }
            };
            let mut e_i = [0usize; 3];
            e_i[i] = 1;
            let mut e_j = [0usize; 3];
            e_j[j] = 1;
            at(power)
                + delta[i] * at(e_j)
                + delta[j] * at(e_i)
                + delta[i] * delta[j] * at([0, 0, 0])
        }
    }
}

/// [`compute_aes_pair_derivative_data`] for BOTH gauge items of one pair —
/// `left` about the left shell's centre, `right` about the (image-shifted)
/// right shell's centre — from one shell-pair pass at the left gauge with the
/// overlap power added. The left item's data are that pass's, bit for bit;
/// the right item's follow from the binomial gauge shift of the values and
/// the centre partial derivatives at FIXED, independent origins O1 and O2.
/// The coordinate scatter later adds the moving-origin leg exactly once;
/// differentiating the shift again there would double-count it. Its origin derivative is
/// `∂c_p/∂O₂,k = −p_k c_{p−e_k}(O₂)`.
pub(crate) fn compute_aes_pair_derivative_data_gauges(
    shells: &[ShellBasis],
    density: &Matrix,
    options: &GeneratedScfOptions,
    left_item: &AesDerivativeWorkItem,
    right_item: &AesDerivativeWorkItem,
) -> Result<(AesPairDerivativeData, AesPairDerivativeData)> {
    debug_assert_eq!(left_item.left_index, right_item.left_index);
    debug_assert_eq!(left_item.right_index, right_item.right_index);
    debug_assert_eq!(left_item.translation, right_item.translation);
    debug_assert_eq!(left_item.same_shell, right_item.same_shell);
    debug_assert_eq!((left_item.weight, right_item.weight), (0.5, 0.5));
    let left = &shells[left_item.left_index];
    let translated;
    let right = if left_item.translation == [0.0; 3] {
        &shells[left_item.right_index]
    } else {
        let mut shifted = shells[left_item.right_index].clone();
        for axis in 0..3 {
            shifted.center[axis] += left_item.translation[axis];
        }
        translated = shifted;
        &translated
    };
    let origin_left = left_item.origin;
    let origin_right = right_item.origin;
    let delta: [f64; 3] = std::array::from_fn(|axis| origin_left[axis] - origin_right[axis]);
    let same_shell = left_item.same_shell;
    let zero = AesMomentContractionGradient {
        d_center_a: [0.0; 3],
        d_center_b: [0.0; 3],
        d_origin: [0.0; 3],
    };
    // Values and gradients about the left gauge for the ten powers.
    let same_atom = left.atom_index == right.atom_index;
    let (values, gradients) = if same_atom {
        ([0.0; 10], [zero; 10])
    } else {
        contract_shell_pair_moment_values_gradients(left, right, density, same_shell, origin_left)?
    };
    let mut left_gradients = [zero; 9];
    left_gradients.copy_from_slice(&gradients[1..]);
    let mut right_gradients = [zero; 9];
    if !same_atom {
        let component = |field: fn(&AesMomentContractionGradient) -> [f64; 3], axis: usize| {
            let table: [f64; 10] = std::array::from_fn(|k| field(&gradients[k])[axis]);
            table
        };
        let da: [[f64; 10]; 3] = std::array::from_fn(|axis| component(|g| g.d_center_a, axis));
        let db: [[f64; 10]; 3] = std::array::from_fn(|axis| component(|g| g.d_center_b, axis));
        // The right-gauge values the origin derivative reads.
        let shifted: [f64; 10] =
            std::array::from_fn(|k| gauge_shifted(&values, GAUGE_SHIFT_POWERS[k], delta));
        for (index, power) in AES_MOMENT_POWERS.iter().enumerate() {
            let gradient = &mut right_gradients[index];
            for axis in 0..3 {
                gradient.d_center_a[axis] = gauge_shifted(&da[axis], *power, delta);
                gradient.d_center_b[axis] = gauge_shifted(&db[axis], *power, delta);
                if power[axis] > 0 {
                    let mut lower = *power;
                    lower[axis] -= 1;
                    gradient.d_origin[axis] =
                        -(power[axis] as f64) * shifted[gauge_shift_index(lower)];
                }
            }
        }
    }
    // The q-vSZP response moments of both gauges from the same pass.
    let response = aes_pair_response_moments_powers(
        left,
        right,
        density,
        same_shell,
        origin_left,
        options.initial_charge_derivatives.is_some(),
        &GAUGE_SHIFT_POWERS,
    )?;
    let left_response = response.clone().map(|set| {
        set.map(|values| {
            let out: [f64; 9] = std::array::from_fn(|k| values[1 + k]);
            out
        })
    });
    let right_response = response.map(|set| {
        set.map(|values| {
            let table: [f64; 10] = std::array::from_fn(|k| values[k]);
            let out: [f64; 9] =
                std::array::from_fn(|k| gauge_shifted(&table, AES_MOMENT_POWERS[k], delta));
            out
        })
    });
    let split = |gradients: [AesMomentContractionGradient; 9], response| {
        let mut dipole_gradients = [zero; 3];
        dipole_gradients.copy_from_slice(&gradients[..3]);
        let mut second_moment_gradients = [zero; 6];
        second_moment_gradients.copy_from_slice(&gradients[3..]);
        AesPairDerivativeData {
            dipole_gradients,
            second_moment_gradients,
            response,
        }
    };
    Ok((
        split(left_gradients, left_response),
        split(right_gradients, right_response),
    ))
}

/// [`contract_aes_shell_pair_moment_gradients`] for [`GAUGE_SHIFT_POWERS`]
/// with the density-contracted VALUES as well (each power's gradient is the
/// nine-power pass's, bit for bit: the powers accumulate independently).
fn contract_shell_pair_moment_values_gradients(
    left: &ShellBasis,
    right: &ShellBasis,
    density: &Matrix,
    same_shell: bool,
    origin: [f64; 3],
) -> Result<([f64; 10], [AesMomentContractionGradient; 10])> {
    let left_count = crate::formula::cartesian_angular_tuples(left.angular_momentum).len();
    let right_count = crate::formula::cartesian_angular_tuples(right.angular_momentum).len();
    let n_powers = GAUGE_SHIFT_POWERS.len();
    let batches = crate::formula::overlap::moment_grad_blocks_shells(
        &crate::formula::overlap::ShellFunctions {
            angular_momentum: left.angular_momentum,
            center: left.center,
            exponents: &left.exponents,
            coefficients: &left.coefficients,
        },
        &crate::formula::overlap::ShellFunctions {
            angular_momentum: right.angular_momentum,
            center: right.center,
            exponents: &right.exponents,
            coefficients: &right.coefficients,
        },
        origin,
        &GAUGE_SHIFT_POWERS,
    )?;
    let contract =
        |pick: &dyn Fn(&crate::formula::overlap::MomentGradBatch) -> f64| -> Result<f64> {
            let mut cartesian = Matrix::zeros(left_count, right_count);
            for row in 0..left_count {
                for col in 0..right_count {
                    cartesian[(row, col)] = pick(&batches[row * right_count + col]);
                }
            }
            let spherical = spherical_overlap_from_cartesian(
                &cartesian,
                left.angular_momentum,
                right.angular_momentum,
            )?;
            contract_shell_pair_block_with_density(left, right, density, same_shell, &spherical)
        };
    let mut values = [0.0; 10];
    let mut out = [AesMomentContractionGradient {
        d_center_a: [0.0; 3],
        d_center_b: [0.0; 3],
        d_origin: [0.0; 3],
    }; 10];
    for power in 0..n_powers {
        values[power] = contract(&|batch| batch.moment[power])?;
        for axis in 0..3 {
            out[power].d_center_a[axis] = contract(&|batch| batch.d_center_a[power][axis])?;
            out[power].d_center_b[axis] = contract(&|batch| batch.d_center_b[power][axis])?;
            out[power].d_origin[axis] = contract(&|batch| batch.d_origin[power][axis])?;
        }
    }
    Ok((values, out))
}

pub(crate) fn merge_aes_pair_derivative_data(
    shells: &[ShellBasis],
    options: &GeneratedScfOptions,
    coordination_derivatives: &[Vec<[f64; 3]>],
    item: &AesDerivativeWorkItem,
    data: &AesPairDerivativeData,
    derivatives: &mut [crate::formula::AesMultipoleDerivative],
    second_moment_derivatives: &mut [Vec<[[f64; 3]; 3]>],
) -> Result<()> {
    let left = &shells[item.left_index];
    let right = &shells[item.right_index];
    let target_atom = item.target_atom;
    let signed_weight = -item.weight;

    for (axis, gradient) in data.dipole_gradients.iter().enumerate() {
        add_aes_moment_derivative_to_components(
            left,
            right,
            target_atom,
            signed_weight,
            *gradient,
            |component, value| derivatives[component].dipoles[target_atom][axis] += value,
        );
    }
    for (index, gradient) in data.second_moment_gradients.iter().enumerate() {
        let (row, col) = AES_QUAD_ROWCOL[index];
        add_aes_moment_derivative_to_components(
            left,
            right,
            target_atom,
            signed_weight,
            *gradient,
            |component, value| {
                second_moment_derivatives[component][target_atom][row][col] += value;
                if row != col {
                    second_moment_derivatives[component][target_atom][col][row] += value;
                }
            },
        );
    }

    merge_aes_pair_response_moments(
        left,
        right,
        target_atom,
        signed_weight,
        &data.response,
        options,
        coordination_derivatives,
        derivatives,
        second_moment_derivatives,
    )
}

/// Density-contracted q-vSZP response moments for one shell pair and gauge
/// origin. The coefficient response of a shell is LINEAR in two fixed vectors:
/// dcoeff(component k) = dcoeff_dq * s_dq(k) + dcoeff_dcn * s_dcn(k), so the
/// response moments are computed ONCE per (side, vector) — up to 4 blocks of 9
/// powers, order [left_dq, left_dcn, right_dq, right_dcn] — and each of the
/// 3*nat components is a scalar combination (the previous per-component
/// integral rebuild was an O(nat) redundancy dominating the analytic-gradient
/// wall time on 50+ atom systems).
pub(crate) fn aes_pair_response_moments(
    left: &ShellBasis,
    right: &ShellBasis,
    density: &Matrix,
    same_shell: bool,
    origin: [f64; 3],
    options: &GeneratedScfOptions,
) -> Result<[Option<[f64; 9]>; 4]> {
    aes_pair_response_moments_gated(
        left,
        right,
        density,
        same_shell,
        origin,
        options.initial_charge_derivatives.is_some(),
    )
}

/// [`aes_pair_response_moments`] with the dq-channel gate made EXPLICIT: the
/// Cartesian buffer path keys it on `options.initial_charge_derivatives`,
/// but the analytic-stress route supplies `dq_EEQ/dε` directly (that options
/// flag is unset there — same trap as the ACP strain builder).
pub(crate) fn aes_pair_response_moments_gated(
    left: &ShellBasis,
    right: &ShellBasis,
    density: &Matrix,
    same_shell: bool,
    origin: [f64; 3],
    have_dq: bool,
) -> Result<[Option<[f64; 9]>; 4]> {
    let values = aes_pair_response_moments_powers(
        left,
        right,
        density,
        same_shell,
        origin,
        have_dq,
        &AES_MOMENT_POWERS,
    )?;
    Ok(values.map(|set| {
        set.map(|values| {
            let out: [f64; 9] = std::array::from_fn(|k| values[k]);
            out
        })
    }))
}

/// [`aes_pair_response_moments_gated`] for any power list (each set's
/// contracted value per power, in `powers` order).
fn aes_pair_response_moments_powers(
    left: &ShellBasis,
    right: &ShellBasis,
    density: &Matrix,
    same_shell: bool,
    origin: [f64; 3],
    have_dq: bool,
    powers: &[[usize; 3]],
) -> Result<[Option<Vec<f64>>; 4]> {
    // All active response contractions share the primitive-pair 1D integrals,
    // so they are evaluated together in one `moment_cgto_multi_sets` sweep
    // (bit-identical per set to independent block builds).
    let mut sets: Vec<(&[f64], &[f64])> = Vec::with_capacity(4);
    let mut tags = [None; 4];
    if have_dq && left.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
        tags[0] = Some(sets.len());
        sets.push((&left.response.dcoeff_dq, &right.coefficients));
    }
    if left.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
        tags[1] = Some(sets.len());
        sets.push((&left.response.dcoeff_dcn, &right.coefficients));
    }
    if have_dq && right.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
        tags[2] = Some(sets.len());
        sets.push((&left.coefficients, &right.response.dcoeff_dq));
    }
    if right.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
        tags[3] = Some(sets.len());
        sets.push((&left.coefficients, &right.response.dcoeff_dcn));
    }
    if sets.is_empty() {
        return Ok([None, None, None, None]);
    }

    let rows = crate::formula::cartesian_angular_tuples(left.angular_momentum).len();
    let cols = crate::formula::cartesian_angular_tuples(right.angular_momentum).len();
    let n_powers = powers.len();
    // Every set's Cartesian blocks from one tabulated pass (each entry bit
    // for bit the per-function `moment_cgto_multi_sets`).
    let values = crate::formula::overlap::moment_blocks_shells_sets(
        shell_side(left, &left.exponents),
        shell_side(right, &right.exponents),
        origin,
        powers,
        &sets,
    )?;

    let mut contracted: Vec<Vec<f64>> = Vec::with_capacity(sets.len());
    for set in 0..sets.len() {
        let mut out = vec![0.0; n_powers];
        for (index, slot) in out.iter_mut().enumerate() {
            let spherical = spherical_overlap_from_cartesian(
                &flat_block_matrix(&values, set * n_powers + index, rows, cols)?,
                left.angular_momentum,
                right.angular_momentum,
            )?;
            *slot = contract_shell_pair_block_with_density(
                left, right, density, same_shell, &spherical,
            )?;
        }
        contracted.push(out);
    }
    Ok(tags.map(|tag| tag.map(|index| contracted[index].clone())))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_aes_pair_response_moments(
    left: &ShellBasis,
    right: &ShellBasis,
    target_atom: usize,
    signed_weight: f64,
    response: &[Option<[f64; 9]>; 4],
    options: &GeneratedScfOptions,
    coordination_derivatives: &[Vec<[f64; 3]>],
    derivatives: &mut [crate::formula::AesMultipoleDerivative],
    second_moment_derivatives: &mut [Vec<[[f64; 3]; 3]>],
) -> Result<()> {
    let nat = derivatives.len() / 3;
    if derivatives.len() != second_moment_derivatives.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "AES q-vSZP coefficient-response derivative buffers".to_string(),
            expected: format!("{} second-moment derivative buffers", derivatives.len()),
            actual: format!(
                "{} second-moment derivative buffers",
                second_moment_derivatives.len()
            ),
        });
    }
    let [left_dq, left_dcn, right_dq, right_dcn] = response;
    if left_dq.is_none() && left_dcn.is_none() && right_dq.is_none() && right_dcn.is_none() {
        return Ok(());
    }

    for moved_atom in 0..nat {
        for moved_axis in 0..3 {
            let component = 3 * moved_atom + moved_axis;
            let mut moments = [0.0; 9];
            let mut active = false;
            let mut add = |vector: &Option<[f64; 9]>, scalar: f64| {
                if let Some(values) = vector
                    && scalar != 0.0
                {
                    for (slot, value) in moments.iter_mut().zip(values.iter()) {
                        *slot += scalar * value;
                    }
                    active = true;
                }
            };
            add(
                left_dq,
                response_scalar_dq(left, moved_atom, moved_axis, options),
            );
            add(
                left_dcn,
                response_scalar_dcn(left, moved_atom, moved_axis, coordination_derivatives),
            );
            add(
                right_dq,
                response_scalar_dq(right, moved_atom, moved_axis, options),
            );
            add(
                right_dcn,
                response_scalar_dcn(right, moved_atom, moved_axis, coordination_derivatives),
            );
            if !active {
                continue;
            }
            for moment_axis in 0..3 {
                derivatives[component].dipoles[target_atom][moment_axis] +=
                    signed_weight * moments[moment_axis];
            }
            for (index, &(row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
                let value = signed_weight * moments[3 + index];
                second_moment_derivatives[component][target_atom][row][col] += value;
                if row != col {
                    second_moment_derivatives[component][target_atom][col][row] += value;
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AesMomentContractionGradient {
    pub(crate) d_center_a: [f64; 3],
    pub(crate) d_center_b: [f64; 3],
    pub(crate) d_origin: [f64; 3],
}

pub(crate) fn add_aes_moment_derivative_to_components<F>(
    left: &ShellBasis,
    right: &ShellBasis,
    target_atom: usize,
    signed_weight: f64,
    gradient: AesMomentContractionGradient,
    mut add: F,
) where
    F: FnMut(usize, f64),
{
    for axis in 0..3 {
        let left_component = 3 * left.atom_index + axis;
        add(left_component, signed_weight * gradient.d_center_a[axis]);

        let right_component = 3 * right.atom_index + axis;
        add(right_component, signed_weight * gradient.d_center_b[axis]);

        let origin_component = 3 * target_atom + axis;
        add(origin_component, signed_weight * gradient.d_origin[axis]);
    }
}

/// Density-contracted moment gradients for ALL 9 AES powers in one batched
/// primitive-pair pass (`moment_grad_cgto_multi`); per power the cartesian
/// blocks, spherical transforms, and density contractions replicate the former
/// per-power path exactly.
pub(crate) fn contract_aes_shell_pair_moment_gradients(
    left: &ShellBasis,
    right: &ShellBasis,
    density: &Matrix,
    same_shell: bool,
    origin: [f64; 3],
) -> Result<[AesMomentContractionGradient; 9]> {
    // Cartesian function counts of the two shells (`cartesian_functions` order).
    let left_count = crate::formula::cartesian_angular_tuples(left.angular_momentum).len();
    let right_count = crate::formula::cartesian_angular_tuples(right.angular_momentum).len();
    let n_powers = AES_MOMENT_POWERS.len();
    let mut cartesian_da: Vec<[Matrix; 3]> = (0..n_powers)
        .map(|_| std::array::from_fn(|_| Matrix::zeros(left_count, right_count)))
        .collect();
    let mut cartesian_db: Vec<[Matrix; 3]> = (0..n_powers)
        .map(|_| std::array::from_fn(|_| Matrix::zeros(left_count, right_count)))
        .collect();
    let mut cartesian_do: Vec<[Matrix; 3]> = (0..n_powers)
        .map(|_| std::array::from_fn(|_| Matrix::zeros(left_count, right_count)))
        .collect();
    // Every Cartesian pair's batch from one tabulated shell-pair pass (bit for
    // bit the per-pair `moment_grad_cgto_multi`).
    let batches = crate::formula::overlap::moment_grad_blocks_shells(
        &crate::formula::overlap::ShellFunctions {
            angular_momentum: left.angular_momentum,
            center: left.center,
            exponents: &left.exponents,
            coefficients: &left.coefficients,
        },
        &crate::formula::overlap::ShellFunctions {
            angular_momentum: right.angular_momentum,
            center: right.center,
            exponents: &right.exponents,
            coefficients: &right.coefficients,
        },
        origin,
        &AES_MOMENT_POWERS,
    )?;
    for row in 0..left_count {
        for col in 0..right_count {
            let batch = &batches[row * right_count + col];
            for power in 0..n_powers {
                for axis in 0..3 {
                    cartesian_da[power][axis][(row, col)] = batch.d_center_a[power][axis];
                    cartesian_db[power][axis][(row, col)] = batch.d_center_b[power][axis];
                    cartesian_do[power][axis][(row, col)] = batch.d_origin[power][axis];
                }
            }
        }
    }

    let mut out = [AesMomentContractionGradient {
        d_center_a: [0.0; 3],
        d_center_b: [0.0; 3],
        d_origin: [0.0; 3],
    }; 9];
    for (power, gradient) in out.iter_mut().enumerate() {
        for axis in 0..3 {
            let sph_da = spherical_overlap_from_cartesian(
                &cartesian_da[power][axis],
                left.angular_momentum,
                right.angular_momentum,
            )?;
            let sph_db = spherical_overlap_from_cartesian(
                &cartesian_db[power][axis],
                left.angular_momentum,
                right.angular_momentum,
            )?;
            let sph_do = spherical_overlap_from_cartesian(
                &cartesian_do[power][axis],
                left.angular_momentum,
                right.angular_momentum,
            )?;
            gradient.d_center_a[axis] =
                contract_shell_pair_block_with_density(left, right, density, same_shell, &sph_da)?;
            gradient.d_center_b[axis] =
                contract_shell_pair_block_with_density(left, right, density, same_shell, &sph_db)?;
            gradient.d_origin[axis] =
                contract_shell_pair_block_with_density(left, right, density, same_shell, &sph_do)?;
        }
    }
    Ok(out)
}

pub(crate) fn contract_shell_pair_block_with_density(
    left: &ShellBasis,
    right: &ShellBasis,
    density: &Matrix,
    same_shell: bool,
    block: &Matrix,
) -> Result<f64> {
    contract_shell_pair_block_with_density_with_parity(
        left,
        right,
        density,
        same_shell,
        block,
        AesMomentParity::Symmetric,
    )
}

fn contract_shell_pair_block_with_density_with_parity(
    left: &ShellBasis,
    right: &ShellBasis,
    density: &Matrix,
    same_shell: bool,
    block: &Matrix,
    parity: AesMomentParity,
) -> Result<f64> {
    if block.nrows() != left.ao_count || block.ncols() != right.ao_count {
        return Err(GxtbError::DimensionMismatch {
            context: "AES moment derivative spherical block".to_string(),
            expected: format!("{}x{} spherical block", left.ao_count, right.ao_count),
            actual: format!("{}x{} spherical block", block.nrows(), block.ncols()),
        });
    }
    let mut value = 0.0;
    for row in 0..left.ao_count {
        let ao_row = left.ao_offset + row;
        for col in 0..right.ao_count {
            let ao_col = right.ao_offset + col;
            let density_weight = if same_shell {
                density[(ao_row, ao_col)]
            } else {
                density[(ao_row, ao_col)] + parity.transpose_sign() * density[(ao_col, ao_row)]
            };
            value += density_weight * block[(row, col)];
        }
    }
    Ok(value)
}

#[allow(clippy::too_many_arguments)]
fn accumulate_aes_shell_pair_moments(
    left: &ShellBasis,
    right: &ShellBasis,
    density: &Matrix,
    same_shell: bool,
    target_atom: usize,
    blocks: &[Matrix],
    partition_weight: f64,
    dipoles: &mut [[f64; 3]],
    second_moments: &mut [[[f64; 3]; 3]],
    parity: AesMomentParity,
) -> Result<()> {
    let signed_weight = -partition_weight;
    for axis in 0..3 {
        dipoles[target_atom][axis] += signed_weight
            * contract_shell_pair_block_with_density_with_parity(
                left,
                right,
                density,
                same_shell,
                &blocks[axis],
                parity,
            )?;
    }

    for (k, (row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
        let value = signed_weight
            * contract_shell_pair_block_with_density_with_parity(
                left,
                right,
                density,
                same_shell,
                &blocks[3 + k],
                parity,
            )?;
        second_moments[target_atom][*row][*col] += value;
        if row != col {
            second_moments[target_atom][*col][*row] += value;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
std::thread_local! {
    static FORCE_INDEPENDENT_GAUGES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
