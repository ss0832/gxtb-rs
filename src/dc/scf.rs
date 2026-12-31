// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The divide-and-conquer density step (DC-g-xTB, the divide-and-conquer track).
//!
//! [`DcSolver`] is a drop-in replacement for ONE step of the production SCF:
//! where the molecular driver diagonalizes the whole Fock and fills it, the DC
//! solver diagonalizes each subsystem's AO block, finds ONE Fermi level across
//! every subsystem's spectrum weighted by the central-region orbital norms, and
//! reassembles
//!
//! ```text
//! P = Σ_α p^α ∘ D^α,   p^α_μν = ½(w^α_A + w^α_B)   for μ ∈ A, ν ∈ B.
//! ```
//!
//! That weight is a partition of unity by construction: `Σ_α w^α_A = 1` for
//! every atom, so `Σ_α p^α_μν = 1` for every AO pair. It is what makes the
//! subsystem densities add up to one molecule rather than to something close to
//! it.
//!
//! # Why this is a STEP and not its own SCF loop
//!
//! An earlier version of this module ran its own outer loop — its own Fock
//! build, its own mixing, its own stop rule. It converged, and the
//! single-subsystem limit agreed with production to 1.8e-15 Eh. It was still
//! the wrong shape, because everything downstream of the SCF — the SCC charges,
//! the q-vSZP effective charges, the gradient assembly, the stress — is derived
//! inside the production state builder from whatever density the SCF produced.
//! A parallel loop would have had to reproduce all of it, or hand the assembly
//! a density whose cached companions came from somewhere else.
//!
//! Substituting only the density step means the DC density flows into every one
//! of those consumers with no further wiring, and the plan's requirement that
//! the single-subsystem limit run through the SAME CODE PATH as production
//! becomes literally true rather than approximately so.
//!
//! # The energy-weighted density
//!
//! `W` cannot be recovered from the converged Fock under DC the way
//! [`crate::scf::energy_weighted_density`] recovers it molecularly, because
//! there is no global eigenproblem to recover it from. The solver returns it
//! explicitly, assembled with the SAME pair weights as `P` but with the
//! occupation factor `2f_p` replaced by `2f_p·ε_p`, and it reaches the Pulay
//! leg through [`crate::calculator::ElectronicState`]'s override field. A
//! `W` rebuilt from the DC Fock would be the molecular `W` of a density that
//! was never computed, and the Pulay force would be silently wrong.
//!
//! # Convergence
//!
//! DC SCFs are known to fall into LIMIT CYCLES — the charges oscillate with a
//! stable period instead of converging. That reports as "did not converge in N
//! cycles", which is exactly the message that sends a user to raise
//! `max_cycles`, the one remedy that cannot work. The solver records the charge
//! history so [`DcSolver::limit_cycle`] can name the period, and the DC driver
//! turns that into an error message pointing at `--etemp` and `--dc-smooth`.

use std::sync::Mutex;

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;

use super::fermi::{WeightedSpectrum, global_filling};
use super::partition::Partition;

/// AO index sets and pair weights for one subsystem.
#[derive(Clone, Debug, PartialEq)]
pub struct SubsystemBlocks {
    /// Global AO indices in this subsystem, ascending.
    pub aos: Vec<usize>,
    /// `pair_weight[i][j]` for `aos[i]`, `aos[j]`: `½(w_A + w_B)`.
    pub pair_weight: Vec<Vec<f64>>,
}

/// What one DC density step produces.
#[derive(Clone, Debug)]
pub struct DcStep {
    /// The reassembled density matrix.
    pub density: Matrix,
    /// The reassembled ENERGY-weighted density, for the Pulay force.
    pub energy_weighted_density: Matrix,
    /// The one chemical potential shared by every subsystem (Eh).
    pub fermi_level: f64,
    /// `−T·S_el` (Eh, non-positive), central-region weighted.
    pub entropy_term: f64,
    /// Every subsystem's eigenvalues pooled and sorted.
    ///
    /// This is a DENSITY OF STATES, not a molecular orbital spectrum: there are
    /// more entries than the molecule has orbitals, buffer regions contribute
    /// levels that the central-region weights largely discard, and no Aufbau
    /// reading of the list is meaningful. It is carried so the SCF result has
    /// something honest in `orbital_energies` and so the final cycle does not
    /// have to diagonalize the whole Fock just to fill that field — which would
    /// put back the very `O(N³)` step DC removed.
    pub pooled_orbital_energies: Vec<f64>,
}

/// The DC density step, installed on [`crate::scf::ScfOptions`].
#[derive(Debug)]
pub struct DcSolver {
    blocks: Vec<SubsystemBlocks>,
    electronic_kt: f64,
    /// Mulliken charges seen at each step, for limit-cycle detection.
    charge_history: Mutex<Vec<Vec<f64>>>,
    /// AO → atom, for those charges.
    ao_atom: Vec<usize>,
}

impl PartialEq for DcSolver {
    /// Structural, not by identity: two solvers with the same partition and
    /// the same temperature describe the same calculation. The charge history
    /// is scratch and is deliberately excluded.
    fn eq(&self, other: &Self) -> bool {
        self.blocks == other.blocks
            && self.electronic_kt == other.electronic_kt
            && self.ao_atom == other.ao_atom
    }
}

impl DcSolver {
    /// Build the AO-level blocks from an atom-level partition.
    pub fn new(partition: &Partition, ao_atom: &[usize], electronic_kt: f64) -> Result<Self> {
        let blocks: Vec<SubsystemBlocks> = partition
            .subsystems
            .iter()
            .map(|subsystem| {
                let mut atom_weight = std::collections::HashMap::new();
                for (index, &atom) in subsystem.atoms.iter().enumerate() {
                    atom_weight.insert(atom, subsystem.weights[index]);
                }
                let aos: Vec<usize> = ao_atom
                    .iter()
                    .enumerate()
                    .filter(|(_, atom)| atom_weight.contains_key(atom))
                    .map(|(ao, _)| ao)
                    .collect();
                let pair_weight = aos
                    .iter()
                    .map(|&mu| {
                        let weight_mu = atom_weight[&ao_atom[mu]];
                        aos.iter()
                            .map(|&nu| 0.5 * (weight_mu + atom_weight[&ao_atom[nu]]))
                            .collect()
                    })
                    .collect();
                SubsystemBlocks { aos, pair_weight }
            })
            .collect();
        if blocks.iter().any(|block| block.aos.is_empty()) {
            return Err(GxtbError::InvalidInput(
                "DC: a subsystem has no atomic orbitals — the central region is smaller than \
                 one atom's basis"
                    .to_string(),
            ));
        }
        Ok(Self {
            blocks,
            electronic_kt,
            charge_history: Mutex::new(Vec::new()),
            ao_atom: ao_atom.to_vec(),
        })
    }

    /// The AO blocks and pair weights, one per subsystem.
    pub(crate) fn blocks(&self) -> &[SubsystemBlocks] {
        &self.blocks
    }

    /// Number of subsystems the solver diagonalizes per step.
    pub fn subsystem_count(&self) -> usize {
        self.blocks.len()
    }

    /// Orbitals per subsystem — the number the cubic diagonalization cost is
    /// actually paid on.
    pub fn subsystem_orbital_counts(&self) -> Vec<usize> {
        self.blocks.iter().map(|block| block.aos.len()).collect()
    }

    /// The electronic temperature (Hartree) the filling runs at.
    pub fn electronic_kt(&self) -> f64 {
        self.electronic_kt
    }

    /// One RESTRICTED DC density step: doubly-occupied orbitals.
    pub fn step(&self, fock: &Matrix, overlap: &Matrix, electrons: f64) -> Result<DcStep> {
        self.step_with_occupancy(fock, overlap, electrons, 2.0)
    }

    /// One DC density step: local eigenproblems, one Fermi level over all of
    /// them, weighted reassembly of `P` and `W`.
    ///
    /// `max_occupation` is 2 for a restricted fill and 1 for ONE spin channel of
    /// an unrestricted one. It scales the density, the energy-weighted density,
    /// the electron bookkeeping and the entropy together — the four places the
    /// spin factor has to appear, and the reason they are not four separate
    /// arguments. An unrestricted run calls this twice, once per spin, with that
    /// spin's own electron count and its own resulting Fermi level: the two
    /// channels are filled independently, exactly as they are molecularly.
    pub fn step_with_occupancy(
        &self,
        fock: &Matrix,
        overlap: &Matrix,
        electrons: f64,
        max_occupation: f64,
    ) -> Result<DcStep> {
        Ok(self
            .solve_and_fill(fock, overlap, electrons, max_occupation)?
            .0)
    }

    /// [`Self::step_with_occupancy`] with the EXACT derivative of the DC map
    /// at this Hamiltonian (theory §29.11), for the Newton–Krylov Jacobian of
    /// the auxiliary-Hamiltonian engine.
    pub(crate) fn step_with_derivative(
        &self,
        fock: &Matrix,
        overlap: &Matrix,
        electrons: f64,
        max_occupation: f64,
    ) -> Result<(DcStep, DcDensityDerivative)> {
        let (step, solutions, occupations) =
            self.solve_and_fill(fock, overlap, electrons, max_occupation)?;
        let central_weights = self
            .blocks
            .iter()
            .map(|block| {
                let mut weighted = extract_block(overlap, &block.aos);
                for (i, row) in block.pair_weight.iter().enumerate() {
                    for (j, &weight) in row.iter().enumerate() {
                        weighted[(i, j)] *= weight;
                    }
                }
                weighted
            })
            .collect();
        let rule = crate::integrals::density_derivative::FillingRule {
            origin: 0.0,
            level: step.fermi_level,
            kt: self.electronic_kt,
            cutoff: false,
        };
        Ok((
            step,
            DcDensityDerivative {
                nao: overlap.nrows(),
                solutions,
                occupations,
                central_weights,
                max_occupation,
                rule,
            },
        ))
    }

    /// `dP = Σ_α p^α ∘ f_s U_α [L_α ∘ Ṽ_α − dμ diag(L_α,pp)] U_αᵀ` for the
    /// direction `V` (theory §29.11): the Löwner derivative of every
    /// subsystem's filling with ONE level shift, fixed by the central-region
    /// weighted count `Σ_α Tr((p^α ∘ S_α) dD_α) = 0`,
    /// `dμ = Σ_α ⟨L_α ∘ M̃_α, Ṽ_α⟩ / Σ_α Σ_p M̃_α,pp L_α,pp`,
    /// `M̃_α = U_αᵀ (p^α ∘ S_α) U_α`.
    pub(crate) fn apply_derivative(
        &self,
        derivative: &DcDensityDerivative,
        direction: &Matrix,
    ) -> Result<Matrix> {
        let mut parts = Vec::with_capacity(self.blocks.len());
        let (mut numerator, mut denominator) = (0.0, 0.0);
        // At zero temperature the fractional frontier has one shared
        // occupation. The derivative of that occupation cancels the charge
        // change from the rotations, using the sum of its Mulliken weights.
        let aufbau = derivative.rule.kt <= 0.0;
        let mut frontier_norm = 0.0;
        let mut frontier_shift: Option<f64> = None;
        let mut frontier_splitting = 0.0_f64;
        let mut projection_scale = 0.0_f64;
        for (index, block) in self.blocks.iter().enumerate() {
            let solved = &derivative.solutions[index];
            let u = &solved.vectors;
            let projected = u
                .transpose()
                .mul(&extract_block(direction, &block.aos))?
                .mul(u)?;
            let central = u
                .transpose()
                .mul(&derivative.central_weights[index])?
                .mul(u)?;
            let lowner = derivative
                .rule
                .matrix(&solved.values, &derivative.occupations[index]);
            let count = block.aos.len();
            if aufbau {
                projection_scale = projection_scale.max(projected.max_abs());
                let fractional: Vec<_> = derivative.occupations[index]
                    .iter()
                    .enumerate()
                    .filter_map(|(index, &f)| (f > 0.0 && f < 1.0).then_some(index))
                    .collect();
                for (position, &p) in fractional.iter().enumerate() {
                    frontier_norm += central[(p, p)];
                    let reference = *frontier_shift.get_or_insert(projected[(p, p)]);
                    frontier_splitting =
                        frontier_splitting.max((projected[(p, p)] - reference).abs());
                    for &q in &fractional[..position] {
                        frontier_splitting = frontier_splitting.max(projected[(p, q)].abs());
                    }
                }
            }
            for p in 0..count {
                denominator += central[(p, p)] * lowner[(p, p)];
                for q in 0..count {
                    numerator += central[(p, q)] * lowner[(p, q)] * projected[(p, q)];
                }
            }
            parts.push((projected, lowner));
        }
        if frontier_splitting > 128.0 * f64::EPSILON * projection_scale {
            return Err(GxtbError::InvalidInput(
                "the zero-temperature DC fractional frontier splits under this perturbation; \
                 use a positive electronic temperature for a differentiable response"
                    .into(),
            ));
        }
        let frontier_correction = if let Some(norm) = frontier_shift.map(|_| frontier_norm) {
            if norm <= 0.0 {
                return Err(GxtbError::InvalidInput(
                    "the zero-temperature DC frontier has no positive combined Mulliken weight"
                        .into(),
                ));
            }
            numerator / norm
        } else {
            0.0
        };
        let shift = if denominator != 0.0 {
            numerator / denominator
        } else {
            0.0
        };
        let mut response = Matrix::zeros(derivative.nao, derivative.nao);
        for (index, ((block, (projected, lowner)), solved)) in self
            .blocks
            .iter()
            .zip(parts.iter())
            .zip(derivative.solutions.iter())
            .enumerate()
        {
            let count = block.aos.len();
            let mut inner = Matrix::zeros(count, count);
            for p in 0..count {
                for q in 0..count {
                    inner[(p, q)] = lowner[(p, q)] * projected[(p, q)];
                }
                inner[(p, p)] -= shift * lowner[(p, p)];
                let occupation = derivative.occupations[index][p];
                if aufbau && occupation > 0.0 && occupation < 1.0 {
                    inner[(p, p)] -= frontier_correction;
                }
            }
            let u = &solved.vectors;
            let local = u.mul(&inner)?.mul(&u.transpose())?;
            for (i, &row) in block.aos.iter().enumerate() {
                for (j, &col) in block.aos.iter().enumerate() {
                    response[(row, col)] +=
                        derivative.max_occupation * block.pair_weight[i][j] * local[(i, j)];
                }
            }
        }
        response.symmetrize();
        Ok(response)
    }

    /// The one implementation behind [`Self::step_with_occupancy`]: the step,
    /// the subsystem eigenpairs and their occupations.
    fn solve_and_fill(
        &self,
        fock: &Matrix,
        overlap: &Matrix,
        electrons: f64,
        max_occupation: f64,
    ) -> Result<(DcStep, Vec<crate::scf::EigenDecomposition>, Vec<Vec<f64>>)> {
        let nao = overlap.nrows();
        if fock.nrows() != nao
            || fock.ncols() != nao
            || overlap.ncols() != nao
            || self.ao_atom.len() != nao
        {
            return Err(GxtbError::DimensionMismatch {
                context: "DC density step".into(),
                expected: format!("{nao}x{nao} Fock and overlap with one atom index per AO"),
                actual: format!(
                    "{}x{} Fock, {}x{} overlap, {} atom indices",
                    fock.nrows(),
                    fock.ncols(),
                    overlap.nrows(),
                    overlap.ncols(),
                    self.ao_atom.len()
                ),
            });
        }
        if !electrons.is_finite()
            || electrons < 0.0
            || !max_occupation.is_finite()
            || max_occupation <= 0.0
        {
            return Err(GxtbError::InvalidInput(
                "DC filling requires a nonnegative finite electron count and a positive finite spin weight".into(),
            ));
        }

        let mut solutions = Vec::with_capacity(self.blocks.len());
        let mut spectra = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let local_fock = extract_block(fock, &block.aos);
            let local_overlap = extract_block(overlap, &block.aos);
            let solved = crate::scf::generalized_symmetric_eigen(&local_fock, &local_overlap)?;
            // The central-region norm of orbital p, using the SAME pair weight
            // the density reassembly uses. Anything else fills the levels under
            // one condition and builds the density under another, and the
            // resulting electron-count error is small enough to look like noise.
            let count = block.aos.len();
            let whole_system = self.blocks.len() == 1
                && count == nao
                && (0..count).all(|i| block.pair_weight[i][i] == 1.0);
            let mut central_norm = vec![1.0; count];
            if !whole_system {
                for (orbital, norm) in central_norm.iter_mut().enumerate() {
                    *norm = 0.0;
                    for i in 0..count {
                        let left = solved.vectors[(i, orbital)];
                        if left == 0.0 {
                            continue;
                        }
                        for j in 0..count {
                            *norm += block.pair_weight[i][j]
                                * left
                                * local_overlap[(i, j)]
                                * solved.vectors[(j, orbital)];
                        }
                    }
                }
            }
            // For one unweighted subsystem the metric normalization gives a
            // unit population exactly. Its roundoff otherwise dominates the
            // dilute electron and hole populations that fix the Fermi level.
            spectra.push(WeightedSpectrum {
                energies: solved.values.clone(),
                central_norm,
            });
            solutions.push(solved);
        }

        let filling = global_filling(&spectra, electrons, max_occupation, self.electronic_kt);
        if !filling.electron_residual.is_finite()
            || filling.electron_residual.abs() > 1.0e-10 * electrons.max(1.0)
        {
            return Err(GxtbError::InvalidInput(format!(
                "DC filling does not conserve the requested electron count {electrons}: \
                 residual {:+.6e} electrons",
                filling.electron_residual
            )));
        }

        let mut density = Matrix::zeros(nao, nao);
        let mut energy_weighted = Matrix::zeros(nao, nao);
        for ((block, solved), occupations) in self
            .blocks
            .iter()
            .zip(solutions.iter())
            .zip(filling.occupations.iter())
        {
            let count = block.aos.len();
            for (orbital, &occupation) in occupations.iter().enumerate() {
                if occupation <= 0.0 {
                    continue;
                }
                let scale = max_occupation * occupation;
                let energy_scale = scale * solved.values[orbital];
                for i in 0..count {
                    let left = solved.vectors[(i, orbital)];
                    if left == 0.0 {
                        continue;
                    }
                    let row = block.aos[i];
                    for j in 0..count {
                        let pair = block.pair_weight[i][j] * left * solved.vectors[(j, orbital)];
                        density[(row, block.aos[j])] += scale * pair;
                        energy_weighted[(row, block.aos[j])] += energy_scale * pair;
                    }
                }
            }
        }
        density.symmetrize();
        energy_weighted.symmetrize();

        let charges = mulliken_charges(&density, overlap, &self.ao_atom);
        self.charge_history().push(charges);

        let mut pooled_orbital_energies: Vec<f64> = spectra
            .iter()
            .flat_map(|spectrum| spectrum.energies.iter().copied())
            .collect();
        pooled_orbital_energies
            .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        Ok((
            DcStep {
                density,
                energy_weighted_density: energy_weighted,
                fermi_level: filling.fermi_level,
                entropy_term: filling.entropy_term,
                pooled_orbital_energies,
            },
            solutions,
            filling.occupations,
        ))
    }

    /// The period of a detected charge limit cycle, if the charges settled into
    /// one instead of converging.
    pub fn limit_cycle(&self) -> Option<usize> {
        detect_limit_cycle(&self.charge_history())
    }

    /// The charges of the steps so far. A push is whole or absent, so a panic
    /// of another holder leaves them usable.
    fn charge_history(&self) -> std::sync::MutexGuard<'_, Vec<Vec<f64>>> {
        self.charge_history.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// The solved subsystem eigenproblems and occupations of one DC step, for its
/// exact derivative ([`DcSolver::apply_derivative`], theory §29.11).
#[derive(Clone, Debug)]
pub(crate) struct DcDensityDerivative {
    nao: usize,
    solutions: Vec<crate::scf::EigenDecomposition>,
    occupations: Vec<Vec<f64>>,
    /// `p^α ∘ S_α`, the central-region weight of the count.
    central_weights: Vec<Matrix>,
    max_occupation: f64,
    rule: crate::integrals::density_derivative::FillingRule,
}

impl DcDensityDerivative {
    /// The subsystem eigenpairs of the step.
    pub(crate) fn solutions(&self) -> &[crate::scf::EigenDecomposition] {
        &self.solutions
    }
}

fn extract_block(matrix: &Matrix, aos: &[usize]) -> Matrix {
    let n = aos.len();
    let mut block = Matrix::zeros(n, n);
    for (i, &mu) in aos.iter().enumerate() {
        for (j, &nu) in aos.iter().enumerate() {
            block[(i, j)] = matrix[(mu, nu)];
        }
    }
    block
}

fn mulliken_charges(density: &Matrix, overlap: &Matrix, ao_atom: &[usize]) -> Vec<f64> {
    let nao = overlap.nrows();
    let natoms = ao_atom.iter().copied().max().map_or(0, |m| m + 1);
    let mut charges = vec![0.0f64; natoms];
    for mu in 0..nao {
        let mut population = 0.0;
        for nu in 0..nao {
            population += density[(mu, nu)] * overlap[(mu, nu)];
        }
        charges[ao_atom[mu]] -= population;
    }
    charges
}

fn rms_difference(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return f64::INFINITY;
    }
    (a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        / a.len() as f64)
        .sqrt()
}

/// Detect a repeating charge pattern.
///
/// Periods up to 8 are checked against the last few repeats. Only called after
/// the SCF has already failed to converge, so reporting a converged series as a
/// period-1 fixed point costs nothing.
pub(crate) fn detect_limit_cycle(history: &[Vec<f64>]) -> Option<usize> {
    const MAX_PERIOD: usize = 8;
    const REPEATS: usize = 3;
    const TOLERANCE: f64 = 1.0e-6;
    for period in 1..=MAX_PERIOD {
        if history.len() < period * (REPEATS + 1) {
            continue;
        }
        let mut matches = true;
        'outer: for repeat in 1..=REPEATS {
            for offset in 0..period {
                let recent = &history[history.len() - 1 - offset];
                let earlier = &history[history.len() - 1 - offset - repeat * period];
                if rms_difference(recent, earlier) > TOLERANCE {
                    matches = false;
                    break 'outer;
                }
            }
        }
        if matches {
            return Some(period);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_common_frontier_occupation_has_a_number_conserving_derivative() {
        use crate::dc::partition::{PartitionKind, PartitionOptions, partition};
        use crate::molecule::{Atom, Molecule};

        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0., 0., 0.],
                },
                Atom {
                    atomic_number: 1,
                    position: [2., 0., 0.],
                },
            ],
            0,
        )
        .unwrap();
        let options = PartitionOptions {
            central_radius: 1.,
            buffer_radius: 3.,
            kind: PartitionKind::Hard,
        };
        let blocks = partition(&molecule, &options).unwrap();
        let overlap = Matrix::from_vec(2, 2, vec![1., 0.8, 0.8, 1.]).unwrap();
        let coefficients = Matrix::from_vec(2, 2, vec![-2., 1., 1., -2.])
            .unwrap()
            .scaled(1.8_f64.sqrt().recip());
        let orbital_fock = Matrix::from_vec(2, 2, vec![-1., 0., 0., 1.]).unwrap();
        let sc = overlap.mul(&coefficients).unwrap();
        let fock = sc.mul(&orbital_fock).unwrap().mul(&sc.transpose()).unwrap();
        let direction = Matrix::from_vec(2, 2, vec![0.2, -0.1, -0.1, -0.3]).unwrap();
        let solver = DcSolver::new(&blocks, &[0, 1], 0.).unwrap();
        let (_, derivative) = solver
            .step_with_derivative(&fock, &overlap, 1., 2.)
            .unwrap();
        let analytic = solver.apply_derivative(&derivative, &direction).unwrap();
        let product = analytic.mul(&overlap).unwrap();
        assert!((product[(0, 0)] + product[(1, 1)]).abs() < 1e-13);
        assert!(analytic.max_abs() > 1e-3);
        for h in [4e-4, 2e-4, 1e-4, 5e-5] {
            let mut plus = fock.clone();
            plus.add_scaled_assign(&direction, h).unwrap();
            let minus = fock.sub(&direction.scaled(h)).unwrap();
            let positive = solver.step(&plus, &overlap, 1.).unwrap();
            let negative = solver.step(&minus, &overlap, 1.).unwrap();
            let reference = positive
                .density
                .sub(&negative.density)
                .unwrap()
                .scaled(0.5 / h);
            assert!(analytic.sub(&reference).unwrap().max_abs() < 2e-8);
        }

        let separated = partition(
            &molecule,
            &PartitionOptions {
                buffer_radius: 0.,
                ..options
            },
        )
        .unwrap();
        let solver = DcSolver::new(&separated, &[0, 1], 0.).unwrap();
        let overlap = Matrix::identity(2);
        let fock = Matrix::zeros(2, 2);
        let (_, derivative) = solver
            .step_with_derivative(&fock, &overlap, 1., 2.)
            .unwrap();
        let error = solver
            .apply_derivative(&derivative, &direction)
            .unwrap_err();
        assert!(error.to_string().contains("fractional frontier splits"));
    }

    /// A genuine period-3 oscillation must be recognized, and an aperiodic
    /// series must NOT be.
    ///
    /// The false positive matters as much as the true one: telling a user their
    /// slowly-converging SCF is stuck in a limit cycle would send them to raise
    /// the temperature for no reason.
    #[test]
    fn limit_cycles_are_detected_and_noise_is_not_mistaken_for_one() {
        let pattern = [vec![0.1, -0.1], vec![0.2, -0.2], vec![0.15, -0.15]];
        let oscillating: Vec<Vec<f64>> = (0..24).map(|i| pattern[i % 3].clone()).collect();
        assert_eq!(detect_limit_cycle(&oscillating), Some(3));

        let noisy: Vec<Vec<f64>> = (0..24)
            .map(|i| vec![0.1 + 0.01 * (i as f64).sin(), -0.1])
            .collect();
        assert_eq!(
            detect_limit_cycle(&noisy),
            None,
            "an aperiodic series is not a limit cycle"
        );

        let settled: Vec<Vec<f64>> = (0..24).map(|_| vec![0.1, -0.1]).collect();
        assert_eq!(detect_limit_cycle(&settled), Some(1));
    }

    /// `W` must be `P` with `2f_p` replaced by `2f_p·ε_p`, which for a single
    /// unit-weight subsystem means `W = F P S⁻¹`-consistent — checked here by
    /// the trace identity `Tr(W S) = Σ_p 2f_p ε_p`, the band-structure energy.
    ///
    /// The Pulay force is `−Tr(W ∂S/∂R)`, so an error in `W`'s scale shows up
    /// as a force that is wrong by a constant factor — a failure that looks
    /// like a bad parameter rather than a bug.
    #[test]
    fn the_energy_weighted_density_carries_the_band_structure_energy() {
        use crate::dc::partition::{PartitionKind, PartitionOptions};
        use crate::molecule::{Atom, Molecule};

        // Two atoms, one subsystem covering both with unit weights.
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.4, 0.0, 0.0],
                },
            ],
            0,
        )
        .expect("H2");
        let options = PartitionOptions {
            central_radius: 50.0,
            buffer_radius: 10.0,
            kind: PartitionKind::Hard,
        };
        let partition = super::super::partition::partition(&molecule, &options).expect("partition");
        assert_eq!(partition.subsystems.len(), 1);

        // A tiny model Fock/overlap on two AOs, one per atom.
        let mut fock = Matrix::zeros(2, 2);
        fock[(0, 0)] = -0.5;
        fock[(1, 1)] = -0.4;
        fock[(0, 1)] = -0.2;
        fock[(1, 0)] = -0.2;
        let mut overlap = Matrix::zeros(2, 2);
        overlap[(0, 0)] = 1.0;
        overlap[(1, 1)] = 1.0;
        overlap[(0, 1)] = 0.3;
        overlap[(1, 0)] = 0.3;

        let solver = DcSolver::new(&partition, &[0, 1], 0.0).expect("solver");
        let step = solver.step(&fock, &overlap, 2.0).expect("step");

        let band = step
            .energy_weighted_density
            .trace_product(&overlap)
            .expect("trace");
        // Two electrons in the lowest orbital: Tr(W S) = 2·ε_0.
        let eigen = crate::scf::generalized_symmetric_eigen(&fock, &overlap).expect("eigen");
        let expected = 2.0 * eigen.values[0];
        assert!(
            (band - expected).abs() < 1.0e-12,
            "Tr(W S) = {band:.12} but the band-structure energy is {expected:.12}"
        );
        // And the density carries the electrons.
        let electrons = step.density.trace_product(&overlap).expect("trace");
        assert!(
            (electrons - 2.0).abs() < 1.0e-12,
            "Tr(P S) = {electrons:.12}, expected 2"
        );
    }

    /// The charges of the steps stay readable, and grow, after a panic of a
    /// holder of their lock.
    #[test]
    fn a_limit_cycle_is_still_seen_after_a_panic_under_the_history_lock() {
        use crate::dc::partition::{PartitionKind, PartitionOptions, partition};
        use crate::molecule::{Atom, Molecule};
        let hydrogen = Atom {
            atomic_number: 1,
            position: [0.0; 3],
        };
        let options = PartitionOptions {
            central_radius: 1.0,
            buffer_radius: 3.0,
            kind: PartitionKind::Hard,
        };
        let blocks = partition(&Molecule::new(vec![hydrogen], 0).unwrap(), &options).unwrap();
        let solver = DcSolver::new(&blocks, &[0], 0.0).unwrap();
        let panicked = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _held = solver.charge_history.lock().unwrap();
                    panic!("a holder of the charge history");
                })
                .join()
        });
        assert!(panicked.is_err() && solver.charge_history.is_poisoned());
        for step in 0..8 {
            assert_eq!(solver.limit_cycle(), None, "after {step} steps");
            solver.charge_history().push(vec![if step % 2 == 0 { 0.1 } else { -0.1 }]);
        }
        assert_eq!(solver.limit_cycle(), Some(2));
    }
}
