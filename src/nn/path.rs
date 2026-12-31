// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Shifts that follow the geometry: the NN-xTB energy as one function of the
//! nuclei and the cell.
//!
//! # What it is for
//!
//! A network's shifts are a function of the structure, `x(R)`, and the NN-xTB
//! energy is `E(R) = E_g-xTB(R, x(R))`. A derivative taken with the shifts of
//! the input geometry held fixed is the derivative of another function.
//! [`NnParameterShifts`](super::NnParameterShifts) built by
//! [`following`](super::NnParameterShifts::following) carry a [`NnPath`], which
//! knows how they move, and the engines ask it:
//!
//! * the Taylor seed of the frozen functional and of the frozen Fock
//!   (`jet::builder::CartesianOverlapSeed`) adds, to every direction that moves
//!   a nucleus or the cell, the Taylor increments of all parameters along it.
//!   Every derivative read off such a seed, of whatever order, is then a
//!   derivative along the network's path;
//! * the first-order operators `F^(R)` and `S^(R)` of the response equations
//!   are taken from that seed;
//! * a calculation at another geometry predicts the shifts again there.
//!
//! # The increments
//!
//! With `B` the bounded map and `x(t)` the outputs along the directions `t_d`,
//! an additive class moves by `B(x(t)) − B(x(0))` and a multiplicative one by
//! the factor `exp(B(x(t)) − B(x(0)))`. The derivatives of `B(x)` along a list
//! of directions come from [`super::model::NnModel`]'s exact arithmetic
//! (`model::taylor`) and are kept per list, so the pairs, triples and
//! quadruples of a force-constant tensor share them.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::jet::Jet;
use crate::jet::builder::{JetDirections, MaterializeMask, MatrixKind, materialize};
use crate::jet::seed::Direction;
use crate::matrix::Matrix;
use crate::molecule::Molecule;

use super::bound::{INNER_SCALE, Parameterization};
use super::density::DensityMoves;
use super::model::{MAX_NETWORK_ORDER, NetworkDirection, NnModel, TaylorNetwork};
use super::registry::class;
use super::shifts::NnParameterShifts;

/// The class that shifts the energy itself and no matrix element.
pub(crate) const PARAM_INCREMENT: &str = "increment";

/// Bytes of derivative lists one path keeps.
const CACHE_BYTES: usize = 1 << 29;

/// One output of the network.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PathSlot {
    /// The registry's class id.
    pub class: &'static str,
    /// The slot within the class.
    pub slot: usize,
    /// Whether the seed carries the class as a factor (`exp(ΔB) − 1`).
    pub multiplicative: bool,
    bound: f64,
}

/// [`NnPath::coordinate_derivatives`].
pub(crate) struct CoordinateDerivatives {
    pub slots: Vec<PathSlot>,
    /// `∂B/∂R`, `[slot][3N]`.
    pub first: Matrix,
    /// `∂²B/∂R∂R` of every slot.
    pub second: Vec<Matrix>,
    /// `∂f/∂R`, `[feature][3N]`.
    pub features: Matrix,
    /// `Σ_f (∂E/∂f) ∂²f/∂R∂R`.
    pub feature_curvature: Matrix,
}

#[derive(Default)]
struct Cache {
    lists: HashMap<Vec<u32>, Arc<Vec<f64>>>,
    bytes: usize,
}

/// How a set of shifts moves with the structure it was predicted for.
pub struct NnPath {
    model: Arc<NnModel>,
    molecule: Molecule,
    slots: Vec<PathSlot>,
    network: OnceLock<TaylorNetwork>,
    directions: Mutex<Vec<NetworkDirection>>,
    cache: Mutex<Cache>,
}

impl std::fmt::Debug for NnPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NnPath")
            .field("atoms", &self.molecule.len())
            .field("outputs", &self.slots.len())
            .finish_non_exhaustive()
    }
}

impl NnPath {
    pub(super) fn new(model: Arc<NnModel>, molecule: &Molecule) -> Result<Self> {
        let mut slots = Vec::new();
        for (id, count) in model.output_layout(molecule.len()) {
            let entry = class(id)?;
            slots.extend((0..count).map(|slot| PathSlot {
                class: entry.id,
                slot,
                multiplicative: entry.parameterization == Parameterization::Multiplicative,
                bound: entry.bound,
            }));
        }
        Ok(Self {
            model,
            molecule: molecule.clone(),
            slots,
            network: OnceLock::new(),
            directions: Mutex::new(Vec::new()),
            cache: Mutex::new(Cache::default()),
        })
    }

    /// The network.
    pub fn model(&self) -> &Arc<NnModel> {
        &self.model
    }

    /// The structure the shifts were predicted for.
    pub fn molecule(&self) -> &Molecule {
        &self.molecule
    }

    fn network(&self) -> Result<&TaylorNetwork> {
        if self.network.get().is_none() {
            let built = self.model.taylor_network(&self.molecule)?;
            let _ = self.network.set(built);
        }
        Ok(self.network.get().expect("the network was just prepared"))
    }

    /// The identifier of a direction, registering a new one.
    fn direction_id(&self, direction: &NetworkDirection) -> u32 {
        let mut known = self.directions.lock().expect("the direction table");
        if let Some(index) = known.iter().position(|held| held == direction) {
            return index as u32;
        }
        known.push(direction.clone());
        (known.len() - 1) as u32
    }

    fn cached(&self, key: &[u32]) -> Option<Arc<Vec<f64>>> {
        self.cache
            .lock()
            .expect("the derivative cache")
            .lists
            .get(key)
            .cloned()
    }

    fn store(&self, key: Vec<u32>, value: &Arc<Vec<f64>>) {
        let mut cache = self.cache.lock().expect("the derivative cache");
        let bytes = value.len() * std::mem::size_of::<f64>();
        if cache.bytes + bytes > CACHE_BYTES || cache.lists.contains_key(&key) {
            return;
        }
        cache.bytes += bytes;
        cache.lists.insert(key, value.clone());
    }

    /// `(position in the Jet, directions in ascending order)` of every
    /// derivative that moves the network along `dirs`, highest orders first:
    /// evaluating a list leaves its parts in the cache.
    fn moving_terms<const D: usize, const ORDER: usize, const N: usize>(
        &self,
        dirs: &[Direction],
    ) -> Result<Vec<(usize, Vec<u32>)>> {
        let ids: Vec<Option<u32>> = dirs
            .iter()
            .map(|direction| network_direction(direction).map(|moving| self.direction_id(&moving)))
            .collect();
        let mut terms: Vec<(usize, Vec<u32>)> = Vec::new();
        'positions: for (position, alpha) in Jet::<D, ORDER, N>::MULTI_INDEX.iter().enumerate() {
            let mut key = Vec::new();
            for (d, &power) in alpha.iter().enumerate() {
                if power == 0 {
                    continue;
                }
                let Some(id) = ids[d] else {
                    continue 'positions;
                };
                key.extend(std::iter::repeat_n(id, power as usize));
            }
            if key.is_empty() {
                continue;
            }
            if key.len() > MAX_NETWORK_ORDER {
                return Err(GxtbError::InvalidInput(format!(
                    "the network's derivatives stop at order {MAX_NETWORK_ORDER}"
                )));
            }
            key.sort_unstable();
            terms.push((position, key));
        }
        terms.sort_by_key(|(_, key)| std::cmp::Reverse(key.len()));
        Ok(terms)
    }

    /// How the features of the density head move along the seed directions
    /// `dirs`; `None` without a density head, or when nothing moves.
    pub(crate) fn density_moves<const D: usize, const ORDER: usize, const N: usize>(
        &self,
        dirs: &[Direction],
    ) -> Result<Option<DensityMoves<Jet<D, ORDER, N>>>> {
        if !self.model.has_density_head() {
            return Ok(None);
        }
        let terms = self.moving_terms::<D, ORDER, N>(dirs)?;
        if terms.is_empty() {
            return Ok(None);
        }
        let (scalars, rows) = self.model.density_feature_counts(self.network()?);
        let mut coefficients = vec![[0.0f64; N]; scalars + rows];
        for (position, key) in &terms {
            let list = self.derivative_of(key)?;
            let factor = 1.0 / Jet::<D, ORDER, N>::FACTORIAL[*position];
            for (coefficient, &value) in coefficients.iter_mut().zip(&list[self.slots.len()..]) {
                coefficient[*position] = value * factor;
            }
        }
        let mut moves: Vec<Jet<D, ORDER, N>> =
            coefficients.into_iter().map(Jet::from_taylor).collect();
        let rows = moves.split_off(scalars);
        Ok(Some(DensityMoves {
            scalars: moves,
            rows,
        }))
    }

    /// The mixed derivative of every bounded output `B(x)` (additive classes:
    /// the parameter's shift; multiplicative ones: its logarithm) along the
    /// directions whose identifiers are listed in ascending order.
    fn derivative_of(&self, key: &[u32]) -> Result<Arc<Vec<f64>>> {
        if let Some(found) = self.cached(key) {
            return Ok(found);
        }
        let order = key.len();
        let held: Vec<NetworkDirection> = {
            let known = self.directions.lock().expect("the direction table");
            key.iter().map(|&id| known[id as usize].clone()).collect()
        };
        let directions: Vec<&NetworkDirection> = held.iter().collect();
        let raw = self
            .model
            .network_derivatives(self.network()?, &directions)?;
        let width = 1usize << order;
        let mut lists = vec![vec![0.0f64; raw.len() / width]; width];
        for (index, values) in raw.chunks_exact(width).enumerate() {
            let Some(slot) = self.slots.get(index) else {
                // The features of the density head have no bound.
                for (list, &value) in lists.iter_mut().zip(values) {
                    list[index] = value;
                }
                continue;
            };
            let mut bounded = [0.0f64; 1 << MAX_NETWORK_ORDER];
            super::model::compose_multilinear(
                values,
                &bounded_derivatives(values[0], slot.bound),
                &mut bounded[..width],
            );
            for (list, value) in lists.iter_mut().zip(bounded) {
                list[index] = value;
            }
        }
        let mut result = None;
        for (mask, list) in lists.into_iter().enumerate().skip(1) {
            let sub: Vec<u32> = (0..order)
                .filter(|bit| mask >> bit & 1 == 1)
                .map(|bit| key[bit])
                .collect();
            let list = Arc::new(list);
            self.store(sub, &list);
            if mask + 1 == width {
                result = Some(list);
            }
        }
        result.ok_or_else(|| {
            GxtbError::InvalidInput("a network derivative needs at least one direction".into())
        })
    }

    /// The first and second derivatives of every bounded output and of the
    /// density head's features along the `3N` Cartesian coordinates.
    /// `feature_slopes` (`∂E/∂f`, empty without a density head) contracts the
    /// features' second derivatives.
    pub(crate) fn coordinate_derivatives(
        &self,
        feature_slopes: &[f64],
    ) -> Result<CoordinateDerivatives> {
        use rayon::prelude::*;
        let _scope = crate::profiler::profile_scope("nn.path.coordinate_derivatives");
        let n = 3 * self.molecule.len();
        let outputs = self.slots.len();
        let ids: Vec<u32> = (0..n)
            .map(|coordinate| {
                self.direction_id(&NetworkDirection {
                    pattern: Some(unit_pattern(self.molecule.len(), coordinate)),
                    strain: None,
                })
            })
            .collect();
        let pairs: Vec<(usize, usize)> = (0..n).flat_map(|a| (a..n).map(move |b| (a, b))).collect();
        let lists: Vec<(Vec<f64>, f64)> = pairs
            .par_iter()
            .map(|&(a, b)| {
                let mut key = vec![ids[a], ids[b]];
                key.sort_unstable();
                let list = self.derivative_of(&key)?;
                let (values, features) = list.split_at(outputs);
                if features.len() != feature_slopes.len() {
                    return Err(GxtbError::DimensionMismatch {
                        context: "the slopes of the density head's features".into(),
                        expected: features.len().to_string(),
                        actual: feature_slopes.len().to_string(),
                    });
                }
                let bent = features
                    .iter()
                    .zip(feature_slopes)
                    .map(|(f, slope)| f * slope)
                    .sum();
                Ok((values.to_vec(), bent))
            })
            .collect::<Result<_>>()?;
        let mut second = vec![Matrix::zeros(n, n); outputs];
        let mut feature_curvature = Matrix::zeros(n, n);
        for (&(a, b), (values, bent)) in pairs.iter().zip(&lists) {
            for (matrix, &value) in second.iter_mut().zip(values) {
                matrix[(a, b)] = value;
                matrix[(b, a)] = value;
            }
            feature_curvature[(a, b)] = *bent;
            feature_curvature[(b, a)] = *bent;
        }
        let mut first = Matrix::zeros(outputs, n);
        let mut features = Matrix::zeros(feature_slopes.len(), n);
        for (c, &id) in ids.iter().enumerate() {
            let list = self.derivative_of(&[id])?;
            let (values, moves) = list.split_at(outputs);
            for (row, &value) in values.iter().enumerate() {
                first[(row, c)] = value;
            }
            for (row, &value) in moves.iter().enumerate() {
                features[(row, c)] = value;
            }
        }
        Ok(CoordinateDerivatives {
            slots: self.slots.clone(),
            first,
            second,
            features,
            feature_curvature,
        })
    }

    /// The Taylor increments of every parameter along the seed directions
    /// `dirs`, in the convention of
    /// `CartesianOverlapSeed::seed_route_a_with_parameters`; the energy offset
    /// comes under the class `increment`.
    pub(crate) fn increments<const D: usize, const ORDER: usize, const N: usize>(
        &self,
        dirs: &[Direction],
    ) -> Result<Vec<(PathSlot, Jet<D, ORDER, N>)>> {
        let _scope = crate::profiler::profile_scope("nn.path.increments");
        let terms = self.moving_terms::<D, ORDER, N>(dirs)?;
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let mut coefficients = vec![[0.0f64; N]; self.slots.len()];
        let mut moves = vec![false; self.slots.len()];
        for (position, key) in &terms {
            let list = self.derivative_of(key)?;
            let factor = 1.0 / Jet::<D, ORDER, N>::FACTORIAL[*position];
            for ((coefficient, moved), &value) in
                coefficients.iter_mut().zip(&mut moves).zip(list.iter())
            {
                if value != 0.0 {
                    coefficient[*position] = value * factor;
                    *moved = true;
                }
            }
        }
        Ok(self
            .slots
            .iter()
            .zip(coefficients)
            .zip(moves)
            .filter(|(_, moved)| *moved)
            .map(|((slot, coefficient), _)| {
                let shift = Jet::<D, ORDER, N>::from_taylor(coefficient);
                let increment = if slot.multiplicative {
                    shift.exp() - 1.0
                } else {
                    shift
                };
                (*slot, increment)
            })
            .collect())
    }
}

/// The network's view of a seed direction; `None` when nothing it reads moves.
fn network_direction(direction: &Direction) -> Option<NetworkDirection> {
    match direction {
        Direction::Cartesian(pattern) if pattern.iter().flatten().any(|&v| v != 0.0) => {
            Some(NetworkDirection {
                pattern: Some(pattern.clone()),
                strain: None,
            })
        }
        Direction::Strain(strain) if strain.iter().flatten().any(|&v| v != 0.0) => {
            Some(NetworkDirection {
                pattern: None,
                strain: Some(*strain),
            })
        }
        _ => None,
    }
}

/// `B(x) = s tanh(c x / s)` and its first four derivatives.
fn bounded_derivatives(x: f64, bound: f64) -> [f64; MAX_NETWORK_ORDER + 1] {
    if bound <= 0.0 {
        return [0.0; MAX_NETWORK_ORDER + 1];
    }
    let rate = INNER_SCALE / bound;
    let t = (INNER_SCALE * x / bound).tanh();
    let t1 = 1.0 - t * t;
    let slopes = [
        t,
        t1,
        -2.0 * t * t1,
        t1 * (6.0 * t * t - 2.0),
        t * t1 * (16.0 - 24.0 * t * t),
    ];
    let mut factor = bound;
    slopes.map(|slope| {
        let value = factor * slope;
        factor *= rate;
        value
    })
}

/// Refuse shifts that follow the geometry in `what`, a derivative that holds
/// them fixed.
pub(crate) fn refuse_moving(shifts: Option<&NnParameterShifts>, what: &str) -> Result<()> {
    if shifts.is_some_and(|shifts| shifts.path().is_some()) {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "{what} with an NN-xTB model: the shifts of the network change with the \
                 geometry, and this derivative would hold them fixed"
            ),
            stage: "NN-xTB (design §11)".to_string(),
        });
    }
    Ok(())
}

/// `options` with the shifts predicted for `molecule`, when they follow the
/// geometry and were predicted for another one; `None` when `options` already
/// fit.
pub(crate) fn retarget(
    options: &GeneratedScfOptions,
    molecule: &Molecule,
) -> Result<Option<GeneratedScfOptions>> {
    let Some(path) = options.nn_path() else {
        return Ok(None);
    };
    if path.molecule == *molecule {
        return Ok(None);
    }
    let mut moved = options.clone();
    moved.nn_shifts = Some(Arc::new(NnParameterShifts::following(
        path.model.clone(),
        molecule,
    )?));
    Ok(Some(moved))
}

/// Refuse shifts that follow the structure but were predicted for another one.
///
/// Every frozen functional starts here, so a driver that hands on the options
/// of an earlier structure stops instead of differentiating with its shifts.
pub(crate) fn require_fitted(options: &GeneratedScfOptions, molecule: &Molecule) -> Result<()> {
    match options.nn_path() {
        Some(path) if path.molecule != *molecule => Err(GxtbError::InvalidInput(
            "the NN-xTB shifts were predicted for another structure than the one being \
             differentiated"
                .to_string(),
        )),
        _ => Ok(()),
    }
}

/// The first-order frozen Fock along the Cartesian `coordinates` with the
/// parameters following: `F^(R) + Σ_p F^(p) dp/dR` at the fixed `density`.
pub(crate) fn fock_columns(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    coordinates: &[usize],
) -> Result<Vec<Matrix>> {
    use rayon::prelude::*;
    let engine = crate::response::kernel_jet::FrozenKernelJet::new(
        calculator, molecule, options, generated, density,
    );
    coordinates
        .par_iter()
        .map(|&coordinate| {
            engine
                .fock_first_order_along_path(&unit_pattern(molecule.len(), coordinate), &[])
                .map(|(fock, _)| fock)
        })
        .collect()
}

/// [`fock_columns`] of each spin channel.
pub(crate) fn spin_fock_columns(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    coordinates: &[usize],
) -> Result<Vec<(Matrix, Matrix)>> {
    use rayon::prelude::*;
    let engine = crate::response::kernel_jet::FrozenKernelJet::new(
        calculator, molecule, options, generated, density,
    );
    coordinates
        .par_iter()
        .map(|&coordinate| {
            engine
                .spin_focks_first_order_along_path(&unit_pattern(molecule.len(), coordinate), &[])
                .map(|(alpha, beta, _)| (alpha, beta))
        })
        .collect()
}

/// `options` with shifts that follow the structure fitted to `molecule`.
///
/// A driver that builds another structure (a supercell, a strained cell) and
/// hands its options on beside the state of that structure takes these.
pub(crate) fn fitted(
    options: &GeneratedScfOptions,
    molecule: &Molecule,
) -> Result<GeneratedScfOptions> {
    Ok(retarget(options, molecule)?.unwrap_or_else(|| options.clone()))
}

/// The nine unit strains `ε_ab = 1`, `(a, b)` in row-major order.
fn unit_strains() -> Vec<Direction> {
    (0..9)
        .map(|index| {
            let mut strain = [[0.0; 3]; 3];
            strain[index / 3][index % 3] = 1.0;
            Direction::Strain(strain)
        })
        .collect()
}

/// `∂F/∂ε_ab` at the fixed `density` of a closed shell with the parameters
/// following, row-major in `(a, b)`.
pub(crate) fn strain_fock_columns(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
) -> Result<Vec<Matrix>> {
    use rayon::prelude::*;
    let engine = crate::response::kernel_jet::FrozenKernelJet::new(
        calculator, molecule, options, generated, density,
    );
    unit_strains()
        .par_iter()
        .map(|strain| engine.fock_first_order_along_direction(strain))
        .collect()
}

/// `∂S/∂ε_ab` with the parameters following, row-major in `(a, b)`.
pub(crate) fn strain_overlap_columns(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<Vec<Matrix>> {
    overlap_along(calculator, molecule, options, unit_strains())
}

/// `dS/dR` of every Cartesian coordinate with the parameters following. The
/// metric reads one class only, the electronegativity of the basis charges.
pub(crate) fn overlap_columns(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<Vec<Matrix>> {
    let directions = (0..3 * molecule.len())
        .map(|coordinate| Direction::Cartesian(unit_pattern(molecule.len(), coordinate)))
        .collect();
    overlap_along(calculator, molecule, options, directions)
}

fn overlap_along(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    directions: Vec<Direction>,
) -> Result<Vec<Matrix>> {
    use rayon::prelude::*;
    let seed = crate::jet::builder::CartesianOverlapSeed::build(
        &calculator.parameters,
        molecule,
        options,
    )?;
    directions
        .into_par_iter()
        .map(|direction| {
            let dirs = JetDirections::new(vec![direction], 1)?;
            let geometry = seed.seed_route_a::<1, 1, 2>(&dirs)?;
            materialize(
                &seed.builder(&geometry, MatrixKind::RawOverlap)?,
                &MaterializeMask::<1>::exactly(vec![[1]])?,
            )?
            .into_derivative(&[1])
            .ok_or_else(|| GxtbError::InvalidInput("the overlap derivative is missing".into()))
        })
        .collect()
}

/// Whether the metric moves with the parameters at all.
pub(crate) fn metric_follows(path: &NnPath) -> bool {
    !path
        .model
        .class_is_rigid(crate::jet::seed::PARAM_EEQBC_CHI)
}

fn unit_pattern(atoms: usize, coordinate: usize) -> Vec<[f64; 3]> {
    let mut pattern = vec![[0.0; 3]; atoms];
    pattern[coordinate / 3][coordinate % 3] = 1.0;
    pattern
}
