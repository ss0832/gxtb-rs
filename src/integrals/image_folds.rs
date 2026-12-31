// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Image sums of one shell pair for the matrices of a periodic cell, on the
//! kernels of [`super::image_kernel`].
//!
//! Every periodic matrix builder folds a two-centre operator over the lattice
//! images of its right shell. Here the images are summed in the contracted
//! Cartesian buffer, and the spherical transform, the response sets and the
//! derivatives are read from the sum once per pair. Only the EHT overlap,
//! whose diatomic frame turns with each image, is finished image by image.
//!
//! The image selection stays with the callers: which images belong to a matrix
//! is a convention of the model, and every derivative order must share it.
//!
//! Each fold returns `None` when the pair has to take the general route of the
//! caller (see [`PairKernel::new`]); [`general_route_requested`] sends every
//! pair there.

use super::derivative_sink::ChainKey;
use super::image_kernel::*;
use super::*;

/// Whether the environment asks for the general integral route: directly, or
/// through a diagnostic that changes the EHT basis.
pub(crate) fn general_route_requested() -> bool {
    #[cfg(test)]
    if FORCE_GENERAL_ROUTE.with(std::cell::Cell::get) {
        FORCED_DECISIONS.with(|count| count.set(count.get() + 1));
        return true;
    }
    [
        "DIAG_GENERAL_IMAGE_INTEGRALS",
        "DIAG_H0_PLAIN_BASIS",
        "DIAG_F_PLAIN_H0",
    ]
    .iter()
    .any(|name| crate::diagnostics::flag(name))
}

#[cfg(test)]
thread_local! {
    static FORCE_GENERAL_ROUTE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FORCED_DECISIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `f` with every matrix builder that this thread calls on the general route.
///
/// The switch belongs to the thread: a builder that asks for the route on a
/// worker of the pool does not see it. A run in which no builder saw it compares
/// a route with itself, so it panics.
#[track_caller]
#[cfg(test)]
pub(crate) fn with_general_route<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCE_GENERAL_ROUTE.with(|flag| flag.set(self.0));
        }
    }
    let _restore = Restore(FORCE_GENERAL_ROUTE.with(|flag| flag.replace(true)));
    let before = FORCED_DECISIONS.with(std::cell::Cell::get);
    let value = f();
    assert!(
        FORCED_DECISIONS.with(std::cell::Cell::get) > before,
        "no builder of this run asked for the general route"
    );
    value
}

/// Whether molecules take the kernels of the periodic folds, with their pair at
/// one displacement.
pub(crate) fn molecules_on_kernels() -> bool {
    !general_route_requested()
}

/// The images a matrix of `molecule` is folded over on the image kernels: those
/// of `periodic` in a cell, the home image alone for a molecule; `None` for
/// the general route.
pub(crate) fn kernel_images(
    cell: Option<&crate::periodic::Lattice>,
    periodic: impl FnOnce(&crate::periodic::Lattice) -> Result<Vec<crate::periodic::LatticeImage>>,
) -> Result<Option<Vec<crate::periodic::LatticeImage>>> {
    if general_route_requested() {
        return Ok(None);
    }
    match cell {
        Some(cell) => periodic(cell).map(Some),
        None if molecules_on_kernels() => {
            Ok(Some(crate::periodic::HOME_IMAGE.to_vec()))
        }
        None => Ok(None),
    }
}

/// `[left_dq, left_dcn, right_dq, right_dcn]`: the coefficient pair of each
/// response, where it is needed and does not vanish.
pub(crate) type ResponseSets<'a> = [Option<(&'a [f64], &'a [f64])>; 4];

/// The response coefficient pairs of a shell pair in the regular basis or, with
/// `h0`, in that of the EHT; the charge responses only with `charge`.
pub(crate) fn response_sets<'a>(
    left: &'a ShellBasis,
    right: &'a ShellBasis,
    charge: bool,
    h0: bool,
) -> ResponseSets<'a> {
    overlap_response_requests(left, right, charge, h0)
        .map(|set| set.map(|(a, b)| (a.as_slice(), b.as_slice())))
}

/// The geometry derivative a fold carries at fixed coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Motion {
    None,
    /// By the left centre; by the right one it is the negative.
    Centre,
    /// By the strain `ε_αβ`: every image is weighted with its displacement,
    /// `Σ_T ∂/∂A_α · (A − B − T)_β`. A home pair at one place gives nothing,
    /// the images of a site with itself do.
    Strain,
}

impl Motion {
    pub(crate) fn centre(wanted: bool) -> Self {
        if wanted { Self::Centre } else { Self::None }
    }
}

/// Weights of one block sum: `[3α + β]` for a strain derivative.
type StrainBlocks = [SphericalBlock; 9];

/// An operator on the pair: the powers of `(r − A)` and `(r − B)` it carries.
/// The derivative by `A` moves the left function and its powers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Raise {
    left: usize,
    right: usize,
}

/// The image sum of one pair in the Cartesian buffer.
struct PairFold {
    kernel: PairKernel,
    blocks: Vec<Block>,
    buffer: Vec<f64>,
    /// The buffer of one image and, for each axis `β`, the images weighted
    /// with their displacement along it.
    strained: Option<Box<[Vec<f64>; 4]>>,
    /// The kernel set of each response.
    response_sets: [Option<usize>; 4],
    left: usize,
    right: usize,
}

impl PairFold {
    /// The base set with `responses` behind it, for the operators `raises`;
    /// `motion` adds what its derivative of the base set needs.
    fn new(
        left: KernelShell<'_>,
        right: KernelShell<'_>,
        base: (&[f64], &[f64]),
        responses: &ResponseSets<'_>,
        raises: &[Raise],
        motion: Motion,
    ) -> Option<Self> {
        let mut sets = vec![base];
        let response_sets = responses.map(|set| {
            set.map(|set| {
                sets.push(set);
                sets.len() - 1
            })
        });
        let (la, lb) = (left.angular_momentum, right.angular_momentum);
        let mut blocks = Vec::new();
        for raise in raises {
            for set in 0..sets.len() {
                blocks.push(Block {
                    set,
                    zeta: Zeta::One,
                    left: la + raise.left,
                    right: lb + raise.right,
                });
            }
        }
        if motion != Motion::None {
            for raise in raises {
                let order = la + raise.left;
                let mut need = |zeta, left| {
                    let block = Block {
                        set: 0,
                        zeta,
                        left,
                        right: lb + raise.right,
                    };
                    if !blocks.contains(&block) {
                        blocks.push(block);
                    }
                };
                need(Zeta::TwoLeft, order + 1);
                if order > 0 {
                    need(Zeta::One, order - 1);
                }
            }
        }
        let strain = motion == Motion::Strain;
        let kernel = PairKernel::new(left, right, &sets, &blocks, !strain)?;
        Some(Self {
            buffer: kernel.buffer(),
            strained: strain.then(|| Box::new(std::array::from_fn(|_| kernel.buffer()))),
            kernel,
            blocks,
            response_sets,
            left: la,
            right: lb,
        })
    }

    fn add(&mut self, displacements: &[[f64; 3]]) {
        let Some(strained) = &mut self.strained else {
            self.kernel.add(displacements, &mut self.buffer);
            return;
        };
        let [image, weighted @ ..] = &mut **strained;
        for displacement in displacements {
            image.fill(0.0);
            self.kernel.add(std::slice::from_ref(displacement), image);
            for (sum, &value) in self.buffer.iter_mut().zip(image.iter()) {
                *sum += value;
            }
            for (sums, factor) in weighted.iter_mut().zip(displacement) {
                for (sum, &value) in sums.iter_mut().zip(image.iter()) {
                    *sum += factor * value;
                }
            }
        }
    }

    fn overlaps<'b>(
        &self,
        buffer: &'b [f64],
        set: usize,
        zeta: Zeta,
        left: usize,
        right: usize,
    ) -> &'b [f64] {
        let wanted = Block {
            set,
            zeta,
            left,
            right,
        };
        let index = self
            .blocks
            .iter()
            .position(|block| *block == wanted)
            .expect("the fold was built for this operator");
        self.kernel.block(buffer, index)
    }

    /// `out += factor · ⟨left form | right form⟩` of coefficient set `set`.
    fn value(&self, set: usize, left: &Form, right: &Form, factor: f64, out: &mut SphericalBlock) {
        let overlaps = self.overlaps(&self.buffer, set, Zeta::One, left.order, right.order);
        transform_add(overlaps, left, right, factor, out);
    }

    /// `out += factor · ∂/∂A_axis` of the base set.
    fn derivative(
        &self,
        axis: usize,
        left: &FormFamily,
        right: &Form,
        factor: f64,
        out: &mut SphericalBlock,
    ) {
        self.derivative_of(&self.buffer, axis, left, right, factor, out);
    }

    /// `out[3α + β] += factor · ∂/∂ε_αβ` of the base set, for a fold that
    /// carries [`Motion::Strain`].
    fn strain(&self, left: &FormFamily, right: &Form, factor: f64, out: &mut StrainBlocks) {
        let Some(strained) = &self.strained else {
            return;
        };
        for alpha in 0..3 {
            for beta in 0..3 {
                self.derivative_of(
                    &strained[1 + beta],
                    alpha,
                    left,
                    right,
                    factor,
                    &mut out[3 * alpha + beta],
                );
            }
        }
    }

    fn derivative_of(
        &self,
        buffer: &[f64],
        axis: usize,
        left: &FormFamily,
        right: &Form,
        factor: f64,
        out: &mut SphericalBlock,
    ) {
        let raised = &left.raised[axis];
        let overlaps = self.overlaps(buffer, 0, Zeta::TwoLeft, raised.order, right.order);
        transform_add(overlaps, raised, right, factor, out);
        if let Some(lowered) = &left.lowered[axis] {
            let overlaps = self.overlaps(buffer, 0, Zeta::One, lowered.order, right.order);
            transform_add(overlaps, lowered, right, factor, out);
        }
    }

    fn matrix(&self, block: &SphericalBlock) -> Matrix {
        block_matrix(block, 2 * self.left + 1, 2 * self.right + 1)
    }
}

const ZERO: SphericalBlock = [0.0; MAX_AO * MAX_AO];

/// One operator of a pair summed over its images, with the derivative by the
/// left centre (the derivative by the right one is its negative) and the
/// response of the contraction coefficients.
pub(crate) struct FoldedOperator {
    pub value: Matrix,
    pub direct: Option<[Matrix; 3]>,
    /// `∂/∂ε_αβ` at `3α + β`.
    pub strain: Option<[Matrix; 9]>,
    pub responses: [Option<Matrix>; 4],
}

impl FoldedOperator {
    /// The component `∂/∂R(atom, axis)` for atoms `left ≠ right`, the response
    /// scaled by `scalars`; `None` when nothing depends on it.
    pub(crate) fn component(
        &self,
        moved_atom: usize,
        axis: usize,
        atoms: [usize; 2],
        scalars: [f64; 4],
    ) -> Result<Option<Matrix>> {
        let mut out: Option<Matrix> = None;
        let mut add = |block: &Matrix, factor: f64| -> Result<()> {
            if factor != 0.0 {
                out.get_or_insert_with(|| Matrix::zeros(block.nrows(), block.ncols()))
                    .add_scaled_assign(block, factor)?;
            }
            Ok(())
        };
        if let Some(direct) = &self.direct
            && atoms[0] != atoms[1]
        {
            if moved_atom == atoms[0] {
                add(&direct[axis], 1.0)?;
            } else if moved_atom == atoms[1] {
                add(&direct[axis], -1.0)?;
            }
        }
        for (block, scalar) in self.responses.iter().zip(scalars) {
            if let Some(block) = block {
                add(block, scalar)?;
            }
        }
        Ok(out)
    }

    /// The strain derivatives `3α + β`, the coefficients following the strain
    /// of the basis charges and coordination numbers of `atoms`.
    pub(crate) fn strain_components(
        &self,
        atoms: [usize; 2],
        chains: StrainChains<'_>,
    ) -> Result<[Matrix; 9]> {
        let mut out: [Matrix; 9] = match &self.strain {
            Some(strain) => strain.clone(),
            None => std::array::from_fn(|_| Matrix::zeros(self.value.nrows(), self.value.ncols())),
        };
        for (component, block) in out.iter_mut().enumerate() {
            for (response, factor) in self.responses.iter().zip(chains.scalars(atoms, component)) {
                if let Some(response) = response
                    && factor != 0.0
                {
                    block.add_scaled_assign(response, factor)?;
                }
            }
        }
        Ok(out)
    }

    /// The response blocks by the chain row each is scaled with.
    pub(crate) fn chains(self, atoms: [usize; 2]) -> Vec<(ChainKey, Matrix)> {
        [
            ChainKey::Charge(atoms[0]),
            ChainKey::Coordination(atoms[0]),
            ChainKey::Charge(atoms[1]),
            ChainKey::Coordination(atoms[1]),
        ]
        .into_iter()
        .zip(self.responses)
        .filter_map(|(key, block)| block.map(|block| (key, block)))
        .collect()
    }
}

/// `dq/dε` and `dCN/dε` of the q-vSZP basis, by atom.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StrainChains<'a> {
    pub charge: Option<&'a [[[f64; 3]; 3]]>,
    pub coordination: &'a [[[f64; 3]; 3]],
}

impl StrainChains<'_> {
    /// The factors of the four responses in component `3α + β`.
    pub(crate) fn scalars(&self, atoms: [usize; 2], component: usize) -> [f64; 4] {
        let (alpha, beta) = (component / 3, component % 3);
        let charge = |atom: usize| self.charge.map_or(0.0, |rows| rows[atom][alpha][beta]);
        let coordination = |atom: usize| self.coordination[atom][alpha][beta];
        [
            charge(atoms[0]),
            coordination(atoms[0]),
            charge(atoms[1]),
            coordination(atoms[1]),
        ]
    }
}

fn subtract(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The sum of a plain two-centre overlap over the displacements `A − B`.
pub(crate) fn fold_overlap(
    left: KernelShell<'_>,
    right: KernelShell<'_>,
    base: (&[f64], &[f64]),
    responses: &ResponseSets<'_>,
    motion: Motion,
    displacements: impl Iterator<Item = [f64; 3]>,
) -> Option<FoldedOperator> {
    let none = Raise { left: 0, right: 0 };
    let mut fold = PairFold::new(left, right, base, responses, &[none], motion)?;
    fold.add(&displacements.collect::<Vec<_>>());
    let forms = [left, right].map(|shell| &shell_forms(shell.angular_momentum).shell);
    let finish = |set: usize| {
        let mut out = ZERO;
        fold.value(set, &forms[0].value, &forms[1].value, 1.0, &mut out);
        fold.matrix(&out)
    };
    Some(FoldedOperator {
        value: finish(0),
        direct: (motion == Motion::Centre).then(|| {
            std::array::from_fn(|axis| {
                let mut out = ZERO;
                fold.derivative(axis, forms[0], &forms[1].value, 1.0, &mut out);
                fold.matrix(&out)
            })
        }),
        strain: (motion == Motion::Strain).then(|| {
            let mut out = [ZERO; 9];
            fold.strain(forms[0], &forms[1].value, 1.0, &mut out);
            std::array::from_fn(|component| fold.matrix(&out[component]))
        }),
        responses: fold.response_sets.map(|set| set.map(finish)),
    })
}

/// The EHT prefactor of one image and its derivatives.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EhtPrefactor {
    pub value: f64,
    /// `∂/∂|A − B|`.
    pub slope: f64,
    /// `∂/∂level` of either shell.
    pub level_slope: f64,
}

/// The diatomic-scaled overlap of a pair and the EHT Hamiltonian built on it,
/// summed over the images.
pub(crate) struct FoldedEht {
    pub overlap: FoldedOperator,
    pub hamiltonian: FoldedOperator,
    /// `∂H/∂level` of either shell, without the diagonal of the home pair.
    pub level: Option<Matrix>,
}

/// See [`FoldedEht`]. `prefactor(distance)` is asked once per image. For a
/// shell with itself, `diagonal_level` replaces the diagonal of the home image.
/// `level` asks for [`FoldedEht::level`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold_eht(
    left: &ShellBasis,
    right: &ShellBasis,
    scales: DiatomicChannelScales,
    responses: &ResponseSets<'_>,
    motion: Motion,
    level: bool,
    diagonal_level: Option<f64>,
    displacements: impl Iterator<Item = [f64; 3]>,
    prefactor: impl Fn(f64) -> EhtPrefactor,
) -> Option<FoldedEht> {
    let moves = motion != Motion::None;
    let shells = [left, right].map(|shell| KernelShell {
        angular_momentum: shell.angular_momentum,
        exponents: &shell.h0_exponents,
    });
    let none = Raise { left: 0, right: 0 };
    let mut fold = PairFold::new(
        shells[0],
        shells[1],
        (&left.h0_response.coeff, &right.h0_response.coeff),
        responses,
        &[none],
        // The image loop below weights the turned blocks itself.
        Motion::centre(moves),
    )?;
    let (la, lb) = (left.angular_momentum, right.angular_momentum);
    let (rows, columns) = (2 * la + 1, 2 * lb + 1);
    let size = rows * columns;
    let forms = [la, lb].map(|l| &shell_forms(l).shell);
    let same_atom = left.atom_index == right.atom_index;
    let channel_scales = pair_diatomic_scales(left, right, scales);
    // [overlap, hamiltonian]
    let mut value = [ZERO; 2];
    // `[axis]` for a centre derivative, `[3α + β]` for a strain.
    let mut gradient = [[ZERO; 9]; 2];
    let mut response_sum = [[ZERO; 2]; 4];
    let mut level_sum = ZERO;
    for displacement in displacements {
        let distance = displacement.iter().map(|x| x * x).sum::<f64>().sqrt();
        // As the molecular rule: the same atom at the same place.
        let onsite = same_atom && distance < 1.0e-10;
        let home_diagonal = if onsite { diagonal_level } else { None };
        fold.buffer.fill(0.0);
        fold.add(&[displacement]);
        let frame = (!onsite).then(|| DiatomicFrame::new(la, lb, displacement, channel_scales));
        let scaled = |block: &SphericalBlock| match &frame {
            Some(frame) => frame.scale(block),
            None => *block,
        };
        let EhtPrefactor {
            value: factor,
            slope,
            level_slope,
        } = prefactor(distance);
        // `out[overlap] += block`, `out[hamiltonian] += factor · block`.
        let add = |block: &SphericalBlock, out: &mut [SphericalBlock; 2]| {
            for (index, &element) in block.iter().enumerate().take(size) {
                out[0][index] += element;
                if home_diagonal.is_none() || index / columns != index % columns {
                    out[1][index] += factor * element;
                }
            }
        };
        let mut raw = ZERO;
        fold.value(0, &forms[0].value, &forms[1].value, 1.0, &mut raw);
        let overlap = scaled(&raw);
        add(&overlap, &mut value);
        if let Some(diagonal) = home_diagonal {
            for index in 0..rows {
                value[1][index * columns + index] += diagonal;
            }
        }
        if moves {
            let mut raw_gradient = [ZERO; 3];
            for (axis, out) in raw_gradient.iter_mut().enumerate() {
                fold.derivative(axis, forms[0], &forms[1].value, 1.0, out);
            }
            let turned = match &frame {
                Some(frame) => frame.scale_derivatives(&raw, &raw_gradient, &overlap),
                None => raw_gradient,
            };
            for axis in 0..3 {
                let radial = if distance > 1.0e-12 {
                    slope * displacement[axis] / distance
                } else {
                    0.0
                };
                let (first, weights): (usize, &[f64]) = match motion {
                    Motion::Strain => (3 * axis, &displacement),
                    _ => (axis, &[1.0]),
                };
                for (offset, weight) in weights.iter().enumerate() {
                    for index in 0..size {
                        let slope = turned[axis][index];
                        gradient[0][first + offset][index] += weight * slope;
                        gradient[1][first + offset][index] +=
                            weight * (factor * slope + radial * overlap[index]);
                    }
                }
            }
        }
        for (sum, set) in response_sum.iter_mut().zip(fold.response_sets) {
            if let Some(set) = set {
                let mut raw = ZERO;
                fold.value(set, &forms[0].value, &forms[1].value, 1.0, &mut raw);
                add(&scaled(&raw), sum);
            }
        }
        if level {
            for index in 0..size {
                if home_diagonal.is_none() || index / columns != index % columns {
                    level_sum[index] += level_slope * overlap[index];
                }
            }
        }
    }
    let operator = |which: usize| FoldedOperator {
        value: fold.matrix(&value[which]),
        direct: (motion == Motion::Centre)
            .then(|| std::array::from_fn(|axis| fold.matrix(&gradient[which][axis]))),
        strain: (motion == Motion::Strain)
            .then(|| std::array::from_fn(|index| fold.matrix(&gradient[which][index]))),
        responses: std::array::from_fn(|slot| {
            fold.response_sets[slot].map(|_| fold.matrix(&response_sum[slot][which]))
        }),
    };
    Some(FoldedEht {
        overlap: operator(0),
        hamiltonian: operator(1),
        level: level.then(|| fold.matrix(&level_sum)),
    })
}

/// `S` and `S̃` of a pair of a molecule, with the derivatives by the left
/// centre and the responses of the coefficients.
pub(crate) fn home_overlap_families(
    left: &ShellBasis,
    right: &ShellBasis,
    options: &GeneratedScfOptions,
    derivatives: bool,
    responses: bool,
) -> Option<(OverlapFamilyBlocks, OverlapFamilyBlocks)> {
    let sets = |h0| {
        if responses {
            response_sets(left, right, options.initial_charge_derivatives.is_some(), h0)
        } else {
            [None; 4]
        }
    };
    let displacement = [subtract(left.center, right.center)];
    let motion = Motion::centre(derivatives);
    let raw = fold_overlap(
        base_shell(left),
        base_shell(right),
        (&left.coefficients, &right.coefficients),
        &sets(false),
        motion,
        displacement.into_iter(),
    )?;
    let scaled = fold_eht(
        left,
        right,
        options.diatomic_scales,
        &sets(true),
        motion,
        false,
        None,
        displacement.into_iter(),
        |_| EhtPrefactor {
            value: 0.0,
            slope: 0.0,
            level_slope: 0.0,
        },
    )?;
    let family = |operator: FoldedOperator| {
        let [left_dq, left_dcn, right_dq, right_dcn] = operator.responses;
        OverlapFamilyBlocks {
            value: operator.value,
            derivs: operator.direct,
            responses: BasisPairResponseBlocks {
                left_dq,
                left_dcn,
                right_dq,
                right_dcn,
            },
        }
    };
    Some((family(raw), family(scaled.overlap)))
}

pub(crate) fn base_shell(shell: &ShellBasis) -> KernelShell<'_> {
    KernelShell {
        angular_momentum: shell.angular_momentum,
        exponents: &shell.exponents,
    }
}

const MOMENT_RAISES: [Raise; 4] = [
    Raise { left: 1, right: 0 },
    Raise { left: 2, right: 0 },
    Raise { left: 0, right: 1 },
    Raise { left: 0, right: 2 },
];

/// The nine AES moment blocks about the left centre and about the right one
/// (which moves with its image), summed over the displacements.
pub(crate) fn fold_moments(
    left: &ShellBasis,
    right: &ShellBasis,
    displacements: impl Iterator<Item = [f64; 3]>,
) -> Option<[Vec<Matrix>; 2]> {
    let mut fold = PairFold::new(
        base_shell(left),
        base_shell(right),
        (&left.coefficients, &right.coefficients),
        &[None; 4],
        &MOMENT_RAISES,
        Motion::None,
    )?;
    fold.add(&displacements.collect::<Vec<_>>());
    let (a, b) = (
        shell_forms(left.angular_momentum),
        shell_forms(right.angular_momentum),
    );
    let block = |left: &Form, right: &Form| {
        let mut out = ZERO;
        fold.value(0, left, right, 1.0, &mut out);
        fold.matrix(&out)
    };
    Some([
        a.moments
            .iter()
            .map(|moment| block(&moment.value, &b.shell.value))
            .collect(),
        b.moments
            .iter()
            .map(|moment| block(&a.shell.value, &moment.value))
            .collect(),
    ])
}

/// The traces of a weight with the derivatives and responses of the moment
/// blocks of one gauge, by AES power.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ContractedMoments {
    /// `∂/∂A` at a gauge that moves with its own atom; `∂/∂B` is the negative.
    pub gradient: [[f64; 3]; 9],
    /// `∂/∂ε_αβ` at `3α + β`.
    pub strain: [[f64; 9]; 9],
    pub responses: [Option<[f64; 9]>; 4],
}

/// [`ContractedMoments`] about the left centre and about the right one.
/// `weight` is stored `[left function · right.ao_count + right function]`;
/// The entries of `gradient` and `strain` are zero unless `motion` asks for
/// them.
pub(crate) fn fold_moment_derivatives(
    left: &ShellBasis,
    right: &ShellBasis,
    responses: &ResponseSets<'_>,
    motion: Motion,
    weight: &[f64],
    displacements: impl Iterator<Item = [f64; 3]>,
) -> Option<[ContractedMoments; 2]> {
    let mut fold = PairFold::new(
        base_shell(left),
        base_shell(right),
        (&left.coefficients, &right.coefficients),
        responses,
        &MOMENT_RAISES,
        motion,
    )?;
    fold.add(&displacements.collect::<Vec<_>>());
    let (a, b) = (
        shell_forms(left.angular_momentum),
        shell_forms(right.angular_momentum),
    );
    let size = left.ao_count * right.ao_count;
    let trace = |block: &SphericalBlock| -> f64 {
        block[..size].iter().zip(weight).map(|(x, w)| x * w).sum()
    };
    Some([0, 1].map(|gauge| {
        let forms = |power: usize| {
            if gauge == 0 {
                (&a.moments[power], &b.shell)
            } else {
                (&a.shell, &b.moments[power])
            }
        };
        ContractedMoments {
            gradient: std::array::from_fn(|power| {
                let (left, right) = forms(power);
                std::array::from_fn(|axis| {
                    if motion != Motion::Centre {
                        return 0.0;
                    }
                    let mut out = ZERO;
                    fold.derivative(axis, left, &right.value, 1.0, &mut out);
                    trace(&out)
                })
            }),
            strain: std::array::from_fn(|power| {
                if motion != Motion::Strain {
                    return [0.0; 9];
                }
                let (left, right) = forms(power);
                let mut out = [ZERO; 9];
                fold.strain(left, &right.value, 1.0, &mut out);
                out.each_ref().map(trace)
            }),
            responses: fold.response_sets.map(|set| {
                set.map(|set| {
                    std::array::from_fn(|power| {
                        let (left, right) = forms(power);
                        let mut out = ZERO;
                        fold.value(set, &left.value, &right.value, 1.0, &mut out);
                        trace(&out)
                    })
                })
            }),
        }
    }))
}

/// `Σ_k (a_k M_k(A) + b_k M_k(B))` of a pair, summed over its images, for the
/// moments `M_k(C) = ⟨μ| (r − C)^k |ν⟩` of the AES powers about either centre
/// and the weights `[a, b]`; with the derivative by the left centre where `motion`
/// is [`Motion::Centre`] (each moment moves with its own centre).
pub(crate) fn fold_moment_operator(
    left: &ShellBasis,
    right: &ShellBasis,
    responses: &ResponseSets<'_>,
    motion: Motion,
    weights: &[[f64; 9]; 2],
    displacements: impl Iterator<Item = [f64; 3]>,
) -> Option<FoldedOperator> {
    let mut fold = PairFold::new(
        base_shell(left),
        base_shell(right),
        (&left.coefficients, &right.coefficients),
        responses,
        &MOMENT_RAISES,
        motion,
    )?;
    fold.add(&displacements.collect::<Vec<_>>());
    let (a, b) = (
        shell_forms(left.angular_momentum),
        shell_forms(right.angular_momentum),
    );
    let terms: Vec<(&FormFamily, &Form, f64)> = (0..9)
        .flat_map(|k| {
            [
                (&a.moments[k], &b.shell.value, weights[0][k]),
                (&a.shell, &b.moments[k].value, weights[1][k]),
            ]
        })
        .filter(|term| term.2 != 0.0)
        .collect();
    let value = |set: usize| {
        let mut out = ZERO;
        for (left, right, weight) in &terms {
            fold.value(set, &left.value, right, *weight, &mut out);
        }
        fold.matrix(&out)
    };
    Some(FoldedOperator {
        value: value(0),
        direct: (motion == Motion::Centre).then(|| {
            std::array::from_fn(|axis| {
                let mut out = ZERO;
                for (left, right, weight) in &terms {
                    fold.derivative(axis, left, right, *weight, &mut out);
                }
                fold.matrix(&out)
            })
        }),
        strain: None,
        responses: fold.response_sets.map(|set| set.map(value)),
    })
}

/// The H0 anisotropy of one pair, `−½ (F_A · D_A + F_B · D_B)` with the dipole
/// blocks `D` about each centre, summed over the images.
pub(crate) struct FoldedAnisotropy {
    pub operator: FoldedOperator,
    /// `D_A` and `D_B`: `∂/∂F` of either field is `−½ D`.
    pub dipoles: [[Matrix; 3]; 2],
}

pub(crate) fn fold_anisotropy(
    left: &ShellBasis,
    right: &ShellBasis,
    fields: [[f64; 3]; 2],
    responses: &ResponseSets<'_>,
    motion: Motion,
    displacements: impl Iterator<Item = [f64; 3]>,
) -> Option<FoldedAnisotropy> {
    let mut fold = PairFold::new(
        base_shell(left),
        base_shell(right),
        (&left.coefficients, &right.coefficients),
        responses,
        &[Raise { left: 1, right: 0 }, Raise { left: 0, right: 1 }],
        motion,
    )?;
    fold.add(&displacements.collect::<Vec<_>>());
    let (a, b) = (
        shell_forms(left.angular_momentum),
        shell_forms(right.angular_momentum),
    );
    let combine = |set: usize| {
        let mut out = ZERO;
        for axis in 0..3 {
            let (fa, fb) = (-0.5 * fields[0][axis], -0.5 * fields[1][axis]);
            fold.value(set, &a.moments[axis].value, &b.shell.value, fa, &mut out);
            fold.value(set, &a.shell.value, &b.moments[axis].value, fb, &mut out);
        }
        fold.matrix(&out)
    };
    let dipole = |left: &Form, right: &Form| {
        let mut out = ZERO;
        fold.value(0, left, right, 1.0, &mut out);
        fold.matrix(&out)
    };
    Some(FoldedAnisotropy {
        operator: FoldedOperator {
            value: combine(0),
            strain: (motion == Motion::Strain).then(|| {
                let mut out = [ZERO; 9];
                for axis in 0..3 {
                    let (fa, fb) = (-0.5 * fields[0][axis], -0.5 * fields[1][axis]);
                    fold.strain(&a.moments[axis], &b.shell.value, fa, &mut out);
                    fold.strain(&a.shell, &b.moments[axis].value, fb, &mut out);
                }
                std::array::from_fn(|component| fold.matrix(&out[component]))
            }),
            direct: (motion == Motion::Centre).then(|| {
                std::array::from_fn(|moved| {
                    let mut out = ZERO;
                    for axis in 0..3 {
                        let (fa, fb) = (-0.5 * fields[0][axis], -0.5 * fields[1][axis]);
                        fold.derivative(moved, &a.moments[axis], &b.shell.value, fa, &mut out);
                        fold.derivative(moved, &a.shell, &b.moments[axis].value, fb, &mut out);
                    }
                    fold.matrix(&out)
                })
            }),
            responses: fold.response_sets.map(|set| set.map(combine)),
        },
        dipoles: [
            std::array::from_fn(|axis| dipole(&a.moments[axis].value, &b.shell.value)),
            std::array::from_fn(|axis| dipole(&a.shell.value, &b.moments[axis].value)),
        ],
    })
}

/// The displacements `A − (B + T)` of a pair over `images`, with the index of
/// each image.
pub(crate) fn image_displacements<'a>(
    left: [f64; 3],
    right: [f64; 3],
    images: &'a [crate::periodic::LatticeImage],
) -> impl Iterator<Item = (&'a crate::periodic::LatticeImage, [f64; 3], f64)> {
    let home = subtract(left, right);
    images.iter().map(move |image| {
        let d = subtract(home, image.translation);
        (image, d, d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};
    use crate::periodic::{Lattice, Periodicity};

    fn cell(atoms: &[(u8, [f64; 3])], rows: [[f64; 3]; 3], mask: [bool; 3]) -> Molecule {
        let atoms = atoms
            .iter()
            .map(|&(atomic_number, position)| Atom { atomic_number, position })
            .collect();
        let lattice = Lattice::with_periodicity(rows, Periodicity::new(mask).unwrap()).unwrap();
        Molecule::new(atoms, 0).unwrap().with_cell(lattice)
    }

    fn systems() -> Vec<(&'static str, Molecule)> {
        vec![
            // d shells on Cl, a diffuse Na basis with many images, skew.
            (
                "NaCl",
                cell(
                    &[(11, [0.0, 0.0, 0.0]), (17, [5.5, 5.2, 5.3])],
                    [[0.0, 5.33, 5.33], [5.33, 0.2, 5.33], [5.33, 5.33, 0.0]],
                    [true; 3],
                ),
            ),
            // One O-H bond along z, where the azimuth of a bond frame is
            // undefined, and two atoms of one element.
            (
                "water",
                cell(
                    &[(8, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 1.81]), (1, [1.75, 0.0, -0.45])],
                    [[7.1, 0.0, 0.0], [0.3, 6.8, 0.0], [0.0, -0.4, 7.4]],
                    [true; 3],
                ),
            ),
            // Molecules: one image. The second has d shells and a heavy atom.
            (
                "peroxide",
                Molecule::new(
                    [
                        (8, [0.0, 1.38, 0.0]),
                        (8, [0.0, -1.38, 0.0]),
                        (1, [1.55, 1.72, 0.9]),
                        (1, [-1.55, -1.72, 0.9]),
                    ]
                    .map(|(atomic_number, position)| Atom { atomic_number, position })
                    .to_vec(),
                    0,
                )
                .unwrap(),
            ),
            (
                "cisplatin",
                Molecule::from_xyz_file(
                    "validation/oracle/parity_cases/cisplatin.xyz",
                    crate::molecule::CoordinateUnit::Angstrom,
                )
                .unwrap(),
            ),
            // A planar layer: images in the plane only.
            (
                "BN layer",
                cell(
                    &[(5, [0.0, 0.0, 0.0]), (7, [2.37, 1.37, 0.0])],
                    [[4.74, 0.0, 0.0], [2.37, 4.105, 0.0], [0.0, 0.0, 60.0]],
                    [true, true, false],
                ),
            ),
        ]
    }

    fn state(molecule: &Molecule) -> crate::integrals::GeneratedScfState {
        calculator()
            .generate_scf_state(molecule, options())
            .unwrap()
    }

    fn calculator() -> crate::GxtbCalculator {
        crate::GxtbCalculator::new(
            crate::parameters::ParameterStore::from_path("data/parameters").unwrap(),
        )
    }

    fn options() -> GeneratedScfOptions {
        GeneratedScfOptions {
            include_derivative_buffers: true,
            derivative_streaming: false,
            ..GeneratedScfOptions::default()
        }
    }

    fn close(what: &str, folded: &[Matrix], general: &[Matrix], tolerance: f64) {
        assert_eq!(folded.len(), general.len(), "{what}");
        let scale = general.iter().fold(0.0_f64, |m, x| m.max(x.max_abs()));
        assert!(scale > 1.0e-8, "{what}: nothing to compare");
        for (index, (a, b)) in folded.iter().zip(general).enumerate() {
            let worst = a.sub(b).unwrap().max_abs();
            assert!(
                worst <= tolerance * scale,
                "{what} {index}: {worst:e} of {scale:e}"
            );
        }
    }

    #[test]
    fn every_folded_matrix_and_derivative_matches_the_general_route() {
        for (system, molecule) in systems() {
            let folded = state(&molecule).electronic_state;
            let general = with_general_route(|| state(&molecule)).electronic_state;
            let mut absent = Vec::new();
            macro_rules! compare {
                ($($field:ident),*) => {$(
                    let what = format!("{system} {}", stringify!($field));
                    match (&folded.$field, &general.$field) {
                        (Some(a), Some(b)) => {
                            close(&what, std::slice::from_ref(a), std::slice::from_ref(b), 1.0e-13);
                        }
                        (None, None) => absent.push(stringify!($field)),
                        _ => panic!("{what}: kept on one route only"),
                    }
                )*};
                (family $($field:ident),*) => {$(
                    let what = format!("{system} {}", stringify!($field));
                    match (&folded.$field, &general.$field) {
                        (Some(a), Some(b)) => close(&what, a, b, 1.0e-12),
                        (None, None) => absent.push(stringify!($field)),
                        _ => panic!("{what}: kept on one route only"),
                    }
                )*};
            }
            compare!(overlap, h0_scaled_overlap, h0_hamiltonian, h0_anisotropy, acp_projector_overlap);
            compare!(family
                overlap_derivatives,
                h0_scaled_overlap_derivatives,
                h0_hamiltonian_derivatives,
                h0_anisotropy_derivatives,
                acp_projector_overlap_derivatives
            );
            // A molecule forms its Hamiltonian derivatives in the gradient.
            let expected: &[&str] = if molecule.cell().is_some() {
                &[]
            } else {
                &["h0_hamiltonian_derivatives"]
            };
            assert_eq!(absent, expected, "{system}");
            // The potential matrices and the moments follow the density too.
            close(
                &format!("{system} fock"),
                std::slice::from_ref(folded.fock.as_ref().unwrap()),
                std::slice::from_ref(general.fock.as_ref().unwrap()),
                1.0e-9,
            );
            let moments = |state: &crate::calculator::ElectronicState| {
                let base = state.aes_atomic_multipoles.as_ref().unwrap();
                let flat = |charges: &[f64], dipoles: &[[f64; 3]], quadrupoles: &[[[f64; 3]; 3]]| {
                    let mut all = charges.to_vec();
                    all.extend(dipoles.iter().flatten());
                    all.extend(quadrupoles.iter().flatten().flatten());
                    Matrix::from_vec(1, all.len(), all).unwrap()
                };
                let mut out = vec![flat(&base.charges, &base.dipoles, &base.quadrupoles)];
                for d in state.aes_atomic_multipole_derivatives.as_ref().unwrap() {
                    out.push(flat(&d.charges, &d.dipoles, &d.quadrupoles));
                }
                out
            };
            close(&format!("{system} moments"), &moments(&folded), &moments(&general), 1.0e-9);
        }
    }

    #[test]
    fn the_streamed_gradient_matches_the_general_route() {
        for (system, molecule) in systems() {
            let run = |streaming: bool| {
                let result = if streaming {
                    let (result, _, report) =
                        crate::streamed_gradient(&calculator(), &molecule, options()).unwrap();
                    assert!(report.families.len() > 3, "{:?}", report.families);
                    result
                } else {
                    calculator().calculate(&molecule, &state(&molecule).electronic_state).unwrap()
                };
                let flat = result.gradient.iter().flatten().copied().collect::<Vec<f64>>();
                Matrix::from_vec(1, flat.len(), flat).unwrap()
            };
            let general = with_general_route(|| run(false));
            for streaming in [false, true] {
                close(
                    &format!("{system} gradient, streaming {streaming}"),
                    &[run(streaming)],
                    std::slice::from_ref(&general),
                    1.0e-9,
                );
            }
        }
    }
}
