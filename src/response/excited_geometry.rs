// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The geometry contractions of the excited-state Lagrangian read from ONE
//! frozen functional, on a molecule or a periodic cell.
//!
//! At a stationary excited-state Lagrangian (module header of
//! [`super::gradient`]) the excitation-energy gradient is
//!
//! ```text
//!   ω_a = ⟨Y, F_R,a⟩ − ⟨W, S_R,a⟩ + ∂_a c_ω,     Y = T + 2Z_s,   c_ω = ⟨D, 𝒦[D]⟩,
//! ```
//!
//! all at frozen densities. Every piece is a mixed derivative of the frozen
//! ground-state functional `E[P; R]` (`strain_frozen`), which has the lattice
//! images, the Ewald sums and the reciprocal terms of a cell in every sector:
//!
//! ```text
//!   ⟨Y, F_R⟩ = ∂_R⟨Y, ∂E/∂P⟩,     c_ω = m ⟨D, K[D]⟩,     −⟨W, S_R⟩ = ∂_R E_Pulay[W],
//! ```
//!
//! with `K = ∂²E/∂P²`. The factor `m` belongs to the density direction:
//! `m = 2` for a closed-shell singlet (`𝒦 = 2K`), `m = 1` for the per-spin
//! directions of an open shell, and `m = ½` for a closed-shell triplet, whose
//! direction `(+D, −D)` on the `(P/2, P/2)` split counts the triplet coupling
//! once per spin.
//!
//! The first two pieces are ONE second derivative along the density path
//!
//! ```text
//!   P(t) = P + t D + t² Y/(2m):     m d²E/dt²|₀ = m⟨D, K[D]⟩ + ⟨Y, F⟩,
//! ```
//!
//! so `ω_a = ∂_a (m ∂²_t E + E_Pulay)` and
//! `∂²_ab(m ∂²_t E + E_Pulay)` is the frozen part of `d²ω/dR_a dR_b`.
//!
//! The closed-form routes of [`super::kernel_geometry`] and the streamed
//! `F_R` contraction give the same numbers on a molecule at lower cost and
//! remain its production path; they evaluate home-image pairs only.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::jet::Jet;
use crate::jet::builder::JetDirections;
use crate::jet::seed::Direction;
use crate::matrix::Matrix;
use crate::molecule::Molecule;

use super::quartic_force::{frozen_parallel_concurrency, ordered_parallel_map};
use super::strain_frozen::{FrozenBlocks, FrozenContext, FrozenEnergy, JetMat};

/// The density directions of an excited-state Lagrangian: `Y` and `D`.
pub(crate) enum LagrangianDirections<'a> {
    /// A closed-shell singlet.
    Singlet { y: &'a Matrix, d: &'a Matrix },
    /// A closed-shell triplet (`Y` is a charge density).
    Triplet { y: &'a Matrix, d: &'a Matrix },
    /// An open shell, `[α, β]`.
    Unrestricted {
        y: [&'a Matrix; 2],
        d: [&'a Matrix; 2],
    },
}

impl LagrangianDirections<'_> {
    /// The factor `m` between `⟨D, K[D]⟩` and the coupling `c_ω`.
    pub(crate) fn coupling_factor(&self) -> f64 {
        match self {
            Self::Singlet { .. } => 2.0,
            Self::Triplet { .. } => 0.5,
            Self::Unrestricted { .. } => 1.0,
        }
    }
}

/// A closed-shell state carrying its density as the exact spin split
/// `(P/2, P/2)`, which lets the frozen functional take the triplet direction.
pub(crate) fn spin_split_state(
    generated: &GeneratedScfState,
    density: &Matrix,
) -> GeneratedScfState {
    let mut split = generated.clone();
    let half = density.scaled(0.5);
    split.electronic_state.alpha_density = Some(half.clone());
    split.electronic_state.beta_density = Some(half);
    split
}

/// The frozen functional of an excited-state Lagrangian: the converged
/// density `P`, the multiplier `W` in its Pulay sector, and the density
/// directions `D` and `Y`.
pub(crate) struct LagrangianFunctional<'a> {
    context: FrozenContext<'a>,
    /// `m`.
    factor: f64,
    /// `P`, `D` and `Y`: one block (closed shell) or two (per spin).
    blocks: Vec<[Matrix; 3]>,
    atoms: usize,
    nao: usize,
}

impl<'a> LagrangianFunctional<'a> {
    /// `generated` is the converged state, or [`spin_split_state`] of it for
    /// a [`LagrangianDirections::Triplet`]; `density` is the TOTAL density.
    pub(crate) fn new(
        calculator: &'a GxtbCalculator,
        molecule: &'a Molecule,
        options: &'a GeneratedScfOptions,
        generated: &'a GeneratedScfState,
        density: &'a Matrix,
        weighted: Matrix,
        directions: &LagrangianDirections<'_>,
    ) -> Result<Self> {
        let factor = directions.coupling_factor();
        let spin = |density: &Option<Matrix>| {
            density.clone().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "excited-state functional: the state carries no spin densities".to_string(),
                )
            })
        };
        let state = &generated.electronic_state;
        let blocks = match directions {
            LagrangianDirections::Singlet { y, d } => {
                vec![[density.clone(), (*d).clone(), (*y).clone()]]
            }
            LagrangianDirections::Triplet { y, d } => vec![
                [spin(&state.alpha_density)?, (*d).clone(), y.scaled(0.5)],
                [spin(&state.beta_density)?, d.scaled(-1.0), y.scaled(0.5)],
            ],
            LagrangianDirections::Unrestricted { y, d } => vec![
                [spin(&state.alpha_density)?, d[0].clone(), y[0].clone()],
                [spin(&state.beta_density)?, d[1].clone(), y[1].clone()],
            ],
        };
        Ok(Self {
            context: FrozenContext::gather_with_weighted(
                calculator, molecule, options, generated, density, weighted,
            )?,
            factor,
            blocks,
            atoms: molecule.len(),
            nao: density.nrows(),
        })
    }

    /// The functional on the `GD` directions of `geometry`, differentiated to
    /// order `GO` in them, at the density `P + d D + y Y` for the Jets
    /// `[d, y]` = `path` of the variables beyond `GD`. `pairs` are the AO-pair
    /// factors on the same directions.
    fn energy<
        const GD: usize,
        const GO: usize,
        const GN: usize,
        const D: usize,
        const O: usize,
        const N: usize,
    >(
        &self,
        geometry: Vec<Direction>,
        pairs: &FrozenBlocks<Jet<GD, GO, GN>>,
        path: [Jet<D, O, N>; 2],
    ) -> Result<FrozenEnergy<Jet<D, O, N>>> {
        let seed = self.context.seed();
        let mut all = geometry.clone();
        all.resize(D, Direction::Field([0.0; 3]));
        let factors = seed.seed_route_a::<GD, GO, GN>(&JetDirections::new(geometry, GO)?)?;
        let seeded = seed.seed_route_a::<D, O, N>(&JetDirections::new(all, O)?)?;
        let blocks: Vec<JetMat<Jet<D, O, N>>> = self
            .blocks
            .iter()
            .map(|[p, d, y]| {
                (0..self.nao)
                    .map(|i| {
                        (0..self.nao)
                            .map(|j| path[0] * d[(i, j)] + path[1] * y[(i, j)] + p[(i, j)])
                            .collect()
                    })
                    .collect()
            })
            .collect();
        match blocks.as_slice() {
            [density] => self.context
                .on_seeds(&factors, pairs, &seeded, density, None),
            [alpha, beta] => {
                let total = alpha
                    .iter()
                    .zip(beta)
                    .map(|(a, b)| a.iter().zip(b).map(|(&x, &y)| x + y).collect())
                    .collect();
                self.context
                    .on_seeds(&factors, pairs, &seeded, &total, Some((alpha, beta)))
            }
            _ => Err(GxtbError::InvalidInput(
                "excited-state functional: one or two density blocks".to_string(),
            )),
        }
    }

    fn unit(&self, coordinate: usize) -> Direction {
        let mut pattern = vec![[0.0; 3]; self.atoms];
        pattern[coordinate / 3][coordinate % 3] = 1.0;
        Direction::Cartesian(pattern)
    }

    /// The AO-pair factors on `coordinates`.
    fn pairs<const D: usize, const O: usize, const N: usize>(
        &self,
        coordinates: [usize; D],
    ) -> Result<FrozenBlocks<Jet<D, O, N>>> {
        let directions = coordinates.map(|coordinate| self.unit(coordinate)).to_vec();
        let geometry = self
            .context
            .seed()
            .seed_route_a::<D, O, N>(&JetDirections::new(directions, O)?)?;
        self.context.blocks(&geometry)
    }

    /// `dω/dR_a = ⟨Y, F_R,a⟩ + ∂_a c_ω − ⟨W, S_R,a⟩` over the `3N` Cartesian
    /// coordinates, the first two along the one path of the module docs.
    pub(crate) fn gradient(&self) -> Result<Vec<f64>> {
        let t = Jet::<2, 3, 10>::variable(0.0, 1);
        let path = [t, t * t * (0.5 / self.factor)];
        let mut gradient = Vec::with_capacity(3 * self.atoms);
        for atom in 0..self.atoms {
            let pairs = self.pairs::<3, 1, 4>([0, 1, 2].map(|axis| 3 * atom + axis))?;
            gradient.extend(ordered_parallel_map(
                &[0, 1, 2],
                frozen_parallel_concurrency(self.nao, GRADIENT_WORK_BYTES_PER_AO_PAIR),
                |&axis| {
                    let energy = self.energy::<1, 1, 2, 2, 3, 10>(
                        vec![self.unit(3 * atom + axis)],
                        &pairs.along([axis]),
                        path,
                    )?;
                    Ok(self.factor * slot(&energy.total, &[1, 2])?
                        + slot(pulay(&energy)?, &[1, 0])?)
                },
            )?);
        }
        Ok(gradient)
    }

    /// The frozen parts `[⟨Y, F^{(ab)}⟩, ∂_a∂_b c_ω, −⟨W, S^{(ab)}⟩]` of
    /// `d²ω/dR_a dR_b` for every unordered pair of Cartesian coordinates. The
    /// AO-pair factors are built once per pair of atoms, on its six
    /// coordinates.
    pub(crate) fn second_order(&self) -> Result<Vec<((usize, usize), [f64; 3])>> {
        let path = [
            Jet::<4, 4, 70>::variable(0.0, 3),
            Jet::<4, 4, 70>::variable(0.0, 2),
        ];
        let last = self.atoms.saturating_sub(1);
        let mut values = Vec::new();
        for first in 0..self.atoms {
            for second in first..self.atoms {
                // The pairs of coordinates of one atom go with its next
                // neighbour, those of the last atom with the pair before it.
                let single = |atom: usize| {
                    (0..3).flat_map(move |i| (i..3).map(move |j| (3 * atom + i, 3 * atom + j)))
                };
                let mut coordinates: Vec<(usize, usize)> = Vec::new();
                if first == second {
                    if last > 0 {
                        continue;
                    }
                    coordinates.extend(single(first));
                } else {
                    coordinates.extend(
                        (0..3).flat_map(|i| (0..3).map(move |j| (3 * first + i, 3 * second + j))),
                    );
                    if second == first + 1 {
                        coordinates.extend(single(first));
                    }
                    if first + 1 == last {
                        coordinates.extend(single(last));
                    }
                }
                let pairs = self.pairs::<6, 2, 28>(std::array::from_fn(|k| {
                    3 * [first, second][k / 3] + k % 3
                }))?;
                let slot_of = |coordinate: usize| {
                    coordinate % 3 + if coordinate / 3 == first { 0 } else { 3 }
                };
                values.extend(
                    coordinates.iter().copied().zip(ordered_parallel_map(
                        &coordinates,
                        frozen_parallel_concurrency(self.nao, HESSIAN_WORK_BYTES_PER_AO_PAIR),
                        |&(a, b)| {
                            let energy = self.energy::<2, 2, 6, 4, 4, 70>(
                                vec![self.unit(a), self.unit(b)],
                                &pairs.along([slot_of(a), slot_of(b)]),
                                path,
                            )?;
                            Ok([
                                slot(&energy.total, &[1, 1, 1, 0])?,
                                self.factor * slot(&energy.total, &[1, 1, 0, 2])?,
                                slot(pulay(&energy)?, &[1, 1, 0, 0])?,
                            ])
                        },
                    )?),
                );
            }
        }
        Ok(values)
    }
}

/// [`GRADIENT_WORK_BYTES_PER_AO_PAIR`] of one coordinate pair's
/// `Jet<4, 4, 70>` (560 bytes an entry): the densities, one promoted matrix
/// and the `Jet<2, 2, 6>` factors.
const HESSIAN_WORK_BYTES_PER_AO_PAIR: usize = 12 * 1024;

/// Bytes per AO pair one gradient coordinate holds at its peak: a dozen
/// `Jet<2, 3, 10>` matrices (80 bytes an entry), twice over for two spins.
const GRADIENT_WORK_BYTES_PER_AO_PAIR: usize = 24 * 80;

fn slot<const D: usize, const O: usize, const N: usize>(
    energy: &Jet<D, O, N>,
    index: &[u8; D],
) -> Result<f64> {
    energy.derivative(index).ok_or_else(|| {
        GxtbError::InvalidInput(format!("excited-state functional: no {index:?} derivative"))
    })
}

fn pulay<J>(energy: &FrozenEnergy<J>) -> Result<&J> {
    energy
        .sectors
        .iter()
        .find(|sector| sector.name == "overlap.pulay")
        .map(|sector| &sector.energy)
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "excited-state functional: the frozen functional has no overlap.pulay sector"
                    .to_string(),
            )
        })
}
