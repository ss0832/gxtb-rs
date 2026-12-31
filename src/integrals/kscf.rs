// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! k-point SCF driver — the BvK supercell engine (PBC Phase 5b,
//! periodic/THEORY.md §6).
//!
//! The molecule handed to this driver IS an `N₁×N₂×N₃` Born–von-Kármán
//! supercell (cell-major replica ordering, as produced by
//! [`crate::periodic::supercell`]). Every SCC Fock channel (charge maps,
//! exchange, ACP, Ewald electrostatics) is assembled by the UNCHANGED
//! production machinery on the supercell; only the diagonalization step is
//! replaced:
//!
//! 1. extract the home-row image blocks `F(T) = F_super[block 0, block T]`
//!    (the supercell Γ fold plus the torus k fold reproduce the EXACT
//!    infinite-lattice Bloch matrix at the folding k set — the BvK identity),
//! 2. fold `F(k) = Σ_T F(T) e^{ik·T}` per Γ-centered grid point and solve the
//!    complex Hermitian pencil `F(k) C = S(k) C ε`,
//! 3. kt=0 BZ-GLOBAL aufbau: one Fermi level across all `(n, k)` states
//!    (`GXTB_ELECTRONIC_KT`-style smearing supported as the same numerical
//!    aid as the molecular path),
//! 4. `P(T) = Σ_k w_k Re[e^{−ik·T} P(k)]` (real by the k ↔ −k symmetry of the
//!    grid), reconstruct the block-circulant supercell density, and hand it
//!    back to the production Fock/mixer loop.
//!
//! The eigensolve cost drops from `(N_k·nao)³` to `N_k·nao³`; the Fock build
//! stays supercell-sized (block-compressed per-term assembly is the later
//! optimization phase). Correctness gates: a `[1,1,1]` grid must match the
//! Γ-point real path, and an `[N,1,1]` grid must match the real supercell
//! eigensolve exactly (pure linear algebra on a block-circulant pencil —
//! tested here on synthetic tori and end-to-end in `tests/pbc_kscf.rs`).

use std::cmp::Ordering;

use faer::{Mat, c64};

use super::*;
use crate::periodic::torus::TorusAlgebra;
use crate::periodic::complex::{
    ComplexEigenDecomposition, ComplexMetric, bloch_matrix, bloch_matrix_with_phases,
    generalized_hermitian_eigen, unit_phase,
};
use crate::periodic::kpoints::{KGridKind, KPoint, kpoint_grid};
use crate::periodic::lattice::Lattice;
use crate::spin::noncollinear::ComplexBlock;

/// Torus geometry + k grid for a BvK supercell run. `translations[c]` is the
/// Cartesian primitive-lattice translation of replica `c` in the SAME
/// cell-major lexicographic order as [`crate::periodic::supercell`].
#[derive(Clone)]
pub(crate) struct KpointSpec {
    pub factors: [usize; 3],
    pub nao_prim: usize,
    pub translations: Vec<[f64; 3]>,
    pub kpoints: Vec<KPoint>,
}

/// Per-k band energies and occupations of the FINAL converged Fock,
/// k order matching `KpointSpec::kpoints`.
#[derive(Clone, Debug)]
pub struct KscfBands {
    pub kpoints: Vec<KPoint>,
    pub band_energies: Vec<Vec<f64>>,
    pub occupations: Vec<Vec<f64>>,
    /// The BZ-global Fermi level (Eh) of the converged filling — the Newton
    /// level at `kt > 0`, the HOMO–LUMO midpoint at `kt = 0`, `NaN` with no
    /// electrons. Needed to place the zero of a density of states and to report
    /// `E_F`; it used to be computed inside the filling routine and discarded.
    pub fermi_level: f64,
}

impl KscfBands {
    /// All (n, k) band energies ascending — the k analogue of the molecular
    /// orbital-energy list (downstream HOMO/LUMO reporting).
    pub(crate) fn ascending_energies(&self) -> Vec<f64> {
        let mut values: Vec<f64> = self.band_energies.iter().flatten().copied().collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        values
    }

    /// Electronic entropy contribution in Eh per primitive cell for a mesh
    /// filled with nonuniform weights at `degeneracy` electrons per orbital.
    /// A uniform mesh uses the molecular compatibility filling on its full
    /// spectrum.
    pub(crate) fn nonuniform_entropy_term(&self, degeneracy: usize, kt: f64) -> Option<f64> {
        if self.kpoints.windows(2).all(|pair| pair[0].weight == pair[1].weight) {
            return None;
        }
        Some(degeneracy as f64 * self.kpoints.iter().zip(&self.band_energies).zip(&self.occupations)
            .map(|((point, energies), occupations)| {
                point.weight * crate::scf::thermal::spectrum_entropy(
                    energies, occupations, self.fermi_level, kt, false,
                )
            })
            .sum::<f64>())
    }
}

impl GeneratedScfState {
    /// The Mermin term `−T·S_el` (Eh) of the whole cell or supercell this
    /// state was converged on. Zero at `kt = 0`. A mesh folded by time
    /// reversal is summed with its own weights, per channel.
    pub(crate) fn electronic_entropy_term(&self, kt: f64) -> Result<f64> {
        let electronic = &self.electronic_state;
        let degeneracy = if self.unrestricted_scf.is_some() { 1 } else { 2 };
        let channels = [self.kpoint_bands.as_ref(), self.kpoint_bands_beta.as_ref()];
        let reduced: Vec<f64> = channels
            .into_iter()
            .flatten()
            .filter_map(|bands| bands.nonuniform_entropy_term(degeneracy, kt))
            .collect();
        if !reduced.is_empty() {
            let copies: usize = self
                .scc_options
                .kpoint_grid
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "a reduced k-point entropy needs the supercell mesh".into(),
                    )
                })?
                .iter()
                .product();
            return Ok(reduced.iter().sum::<f64>() * copies as f64);
        }
        Ok(match self.unrestricted_scf.as_ref() {
            Some(unrestricted) => unrestricted.electronic_entropy_term(
                electronic.alpha_electron_count.unwrap_or_default(),
                electronic.beta_electron_count.unwrap_or_default(),
                kt,
            ),
            None => self
                .scf
                .electronic_entropy_term(electronic.electron_count.unwrap_or_default(), kt),
        })
    }
}

/// Historical occupation cutoff retained for users that inspect Fermi tails.
pub const OCCUPIED_FLOOR: f64 = 1.0e-8;

mod edges;
pub use edges::{BandCharacter, SpectralEdges};

impl KpointSpec {
    /// Build the spec from the SUPERCELL lattice: primitive vectors are the
    /// supercell rows divided per axis by the factors, the k grid is the
    /// Γ-centered folding set of the torus (the only grid for which the BvK
    /// block-circulant identity holds — Monkhorst–Pack even grids are
    /// phase-twisted supercells and are not supported here).
    pub(crate) fn from_supercell(
        cell: &Lattice,
        factors: [usize; 3],
        nao_super: usize,
    ) -> Result<Self> {
        Self::from_supercell_with_symmetry(cell, factors, nao_super, false)
    }

    /// [`Self::from_supercell`] with optional time-reversal folding of the k
    /// set. The TRANSLATIONS are untouched: the reduction is a statement about
    /// how the Brillouin zone is sampled, not about the real-space torus, and
    /// `P(T) = Σ_k w_k Re[e^{−ik·T} P(k)]` still runs over every `T`.
    pub(crate) fn from_supercell_with_symmetry(
        cell: &Lattice,
        factors: [usize; 3],
        nao_super: usize,
        time_reversal: bool,
    ) -> Result<Self> {
        let mut spec = Self::build(cell, factors, nao_super)?;
        if time_reversal {
            spec.kpoints = crate::periodic::time_reversal_reduce(&spec.kpoints, factors);
        }
        Ok(spec)
    }

    fn build(cell: &Lattice, factors: [usize; 3], nao_super: usize) -> Result<Self> {
        if factors.contains(&0) {
            return Err(GxtbError::InvalidInput(format!(
                "k grid factors must be positive, got {factors:?}"
            )));
        }
        let n_cells = crate::periodic::kpoints::grid_points(factors)?;
        if nao_super == 0 || !nao_super.is_multiple_of(n_cells) {
            return Err(GxtbError::InvalidInput(format!(
                "k-point SCF: {nao_super} supercell AOs are not divisible by {n_cells} replicas"
            )));
        }
        let vectors = cell.vectors();
        let mut prim = [[0.0; 3]; 3];
        for axis in 0..3 {
            for component in 0..3 {
                prim[axis][component] = vectors[axis][component] / factors[axis] as f64;
            }
        }
        let prim_lattice = Lattice::new(prim)?;
        let mut translations = Vec::with_capacity(n_cells);
        for n1 in 0..factors[0] {
            for n2 in 0..factors[1] {
                for n3 in 0..factors[2] {
                    let mut tau = [0.0; 3];
                    for (n, row) in [(n1, prim[0]), (n2, prim[1]), (n3, prim[2])] {
                        for axis in 0..3 {
                            tau[axis] += n as f64 * row[axis];
                        }
                    }
                    translations.push(tau);
                }
            }
        }
        let kpoints = kpoint_grid(&prim_lattice, factors, KGridKind::GammaCentered)?;
        Ok(Self {
            factors,
            nao_prim: nao_super / n_cells,
            translations,
            kpoints,
        })
    }

    /// Check that the supercell AO layout really is cell-major with identical
    /// replicas (each replica atom carries the same AO count as its cell-0
    /// original), so block extraction at multiples of `nao_prim` is valid.
    pub(crate) fn validate_ao_layout(
        &self,
        ao_shell: &[usize],
        shell_atoms: &[usize],
        nat_super: usize,
    ) -> Result<()> {
        let n_cells = self.n_cells();
        if !nat_super.is_multiple_of(n_cells) {
            return Err(GxtbError::InvalidInput(format!(
                "k-point SCF: {nat_super} supercell atoms are not divisible by {n_cells} replicas"
            )));
        }
        let nat_prim = nat_super / n_cells;
        let mut ao_counts = vec![0usize; nat_super];
        for &shell in ao_shell {
            let atom = *shell_atoms.get(shell).ok_or_else(|| {
                GxtbError::InvalidInput("AO references a shell without an atom".to_string())
            })?;
            if atom >= nat_super {
                return Err(GxtbError::InvalidInput(
                    "shell references an atom outside the supercell".to_string(),
                ));
            }
            ao_counts[atom] += 1;
        }
        let mut offset = 0usize;
        for (atom, &count) in ao_counts.iter().enumerate() {
            let cell = atom / nat_prim;
            let original = atom % nat_prim;
            if count != ao_counts[original] {
                return Err(GxtbError::InvalidInput(format!(
                    "k-point SCF: replica atom {atom} carries {count} AOs but its cell-0 \
                     original {original} carries {} — non-uniform replica basis",
                    ao_counts[original]
                )));
            }
            if original == 0 && offset != cell * self.nao_prim {
                return Err(GxtbError::InvalidInput(format!(
                    "k-point SCF: replica {cell} starts at AO {offset}, expected {} — \
                     atom ordering is not cell-major",
                    cell * self.nao_prim
                )));
            }
            offset += count;
        }
        Ok(())
    }

    pub(crate) fn n_cells(&self) -> usize {
        self.factors[0] * self.factors[1] * self.factors[2]
    }

    fn cell_indices(&self, cell: usize) -> [usize; 3] {
        let n3 = cell % self.factors[2];
        let n2 = (cell / self.factors[2]) % self.factors[1];
        let n1 = cell / (self.factors[1] * self.factors[2]);
        [n1, n2, n3]
    }

    /// Torus block index of `τ(to) − τ(from)` (mod the BvK torus).
    pub(crate) fn torus_difference(&self, from: usize, to: usize) -> usize {
        let a = self.cell_indices(from);
        let b = self.cell_indices(to);
        let mut d = [0usize; 3];
        for axis in 0..3 {
            d[axis] = (b[axis] + self.factors[axis] - a[axis]) % self.factors[axis];
        }
        (d[0] * self.factors[1] + d[1]) * self.factors[2] + d[2]
    }
}

/// Home-row image blocks `M(T_c) = M_super[rows of cell 0, cols of cell c]`.
pub(crate) fn extract_home_row_blocks(
    matrix: &Matrix,
    nao_prim: usize,
    n_cells: usize,
) -> Vec<Matrix> {
    let mut blocks = Vec::with_capacity(n_cells);
    for cell in 0..n_cells {
        let mut block = Matrix::zeros(nao_prim, nao_prim);
        for row in 0..nao_prim {
            for col in 0..nao_prim {
                block[(row, col)] = matrix[(row, cell * nao_prim + col)];
            }
        }
        blocks.push(block);
    }
    blocks
}

/// The exact derivative `∂P/∂H` of the `k`-split filling at one supercell
/// Hamiltonian (theory §29.10): the Löwner formula of
/// `integrals::density_derivative` per `k` on the Bloch-folded direction,
/// ONE level shift for the whole grid (the count is global), and the same
/// back-fold and block-circulant assembly as the filling itself. It reads the
/// direction's home-row blocks only, as the filling reads the Hamiltonian's.
pub(crate) struct KpointDensityDerivative {
    spec: KpointSpec,
    solves: Vec<ComplexEigenDecomposition>,
    occupations: Vec<Vec<f64>>,
    /// Electrons per orbital: 2 for a closed shell, 1 per spin channel.
    degeneracy: usize,
    rule: super::density_derivative::FillingRule,
}

impl KpointDensityDerivative {
    pub(crate) fn weighted_entropy(&self) -> f64 {
        self.solves.iter().zip(&self.occupations).zip(&self.spec.kpoints)
            .map(|((solve, occupations), k)| {
                k.weight * self.rule.entropy(&solve.values, occupations)
            })
            .sum()
    }

    pub(crate) fn apply(&self, direction: &Matrix) -> Result<Matrix> {
        let spec = &self.spec;
        let n_cells = spec.n_cells();
        let nao_p = spec.nao_prim;
        let blocks = extract_home_row_blocks(direction, nao_p, n_cells);
        let mut projected = Vec::with_capacity(spec.kpoints.len());
        let (mut numerator, mut denominator) = (0.0, 0.0);
        for (k_index, k) in spec.kpoints.iter().enumerate() {
            let folded = bloch_matrix(&blocks, &spec.translations, k.cartesian)?;
            let vectors = &self.solves[k_index].vectors;
            let left = vectors.adjoint() * folded.as_ref();
            let inner = left.as_ref() * vectors.as_ref();
            let lowner = self
                .rule
                .matrix(&self.solves[k_index].values, &self.occupations[k_index]);
            for band in 0..nao_p {
                numerator += k.weight * lowner[(band, band)] * inner[(band, band)].re;
                denominator += k.weight * lowner[(band, band)];
            }
            projected.push((inner, lowner));
        }
        let shift = if denominator != 0.0 {
            numerator / denominator
        } else {
            0.0
        };
        let mut response_super = Matrix::zeros(n_cells * nao_p, n_cells * nao_p);
        for (k_index, k) in spec.kpoints.iter().enumerate() {
            let (inner, lowner) = &projected[k_index];
            let mut response = Mat::<c64>::zeros(nao_p, nao_p);
            for p in 0..nao_p {
                for q in 0..nao_p {
                    response[(p, q)] = inner[(p, q)] * c64::new(lowner[(p, q)], 0.0);
                }
                response[(p, p)] -= c64::new(shift * lowner[(p, p)], 0.0);
            }
            let vectors = &self.solves[k_index].vectors;
            let half = vectors.as_ref() * response.as_ref();
            let density_k = half.as_ref() * vectors.adjoint();
            let weight = self.degeneracy as f64 * k.weight;
            accumulate_home_density(&mut response_super, &density_k, spec, k, weight);
        }
        expand_home_density(&mut response_super, spec);
        response_super.symmetrize();
        Ok(response_super)
    }
}

/// Accumulate the inverse Bloch transform in the first primitive row of the
/// eventual dense matrix. The complex phase convention is the adjoint of
/// the forward transform, as in periodic/THEORY.md, section 6.
fn accumulate_home_density(
    output: &mut Matrix,
    density_k: &Mat<c64>,
    spec: &KpointSpec,
    k: &KPoint,
    weight: f64,
) {
    let n = spec.nao_prim;
    let stride = output.ncols();
    let values = output.data_mut();
    for (cell, tau) in spec.translations.iter().enumerate() {
        let angle = -crate::molecule::dot(k.cartesian, *tau);
        let phase = c64::new(angle.cos(), angle.sin());
        for row in 0..n {
            let start = stride * row + cell * n;
            for (col, entry) in values[start..start + n].iter_mut().enumerate() {
                *entry += weight * (phase * density_k[(row, col)]).re;
            }
        }
    }
}

/// All off-home row blocks are translations of the accumulated home row.
fn expand_home_density(output: &mut Matrix, spec: &KpointSpec) {
    let n = spec.nao_prim;
    let stride = output.ncols();
    let values = output.data_mut();
    for from in 1..spec.n_cells() {
        for to in 0..spec.n_cells() {
            let relative = spec.torus_difference(from, to);
            for row in 0..n {
                let source = row * stride + relative * n;
                let target = (from * n + row) * stride + to * n;
                values.copy_within(source..source + n, target);
            }
        }
    }
}

/// Fixed translations, grid and metric for one geometry. Starting another
/// SCF rebuilds the factors, including when its AO dimension is unchanged.
pub(super) struct PreparedKpointMetric<'a> {
    pub(super) spec: &'a KpointSpec,
    overlap: &'a Matrix,
    points: Vec<(Vec<c64>, ComplexMetric)>,
}

impl<'a> PreparedKpointMetric<'a> {
    pub(super) fn new(overlap: &'a Matrix, spec: &'a KpointSpec) -> Result<Self> {
        let _scope = crate::profiler::profile_scope("kscf.prepare.bloch_metrics");
        let n = spec.n_cells() * spec.nao_prim;
        if overlap.nrows() != n || overlap.ncols() != n {
            return Err(GxtbError::DimensionMismatch {
                context: "k-point overlap".into(),
                expected: format!("{n}x{n}"),
                actual: format!("{}x{}", overlap.nrows(), overlap.ncols()),
            });
        }
        let blocks = extract_home_row_blocks(overlap, spec.nao_prim, spec.n_cells());
        let mut points = Vec::with_capacity(spec.kpoints.len());
        for k in &spec.kpoints {
            let phases: Vec<_> = spec.translations.iter()
                .map(|&t| unit_phase(crate::molecule::dot(k.cartesian, t)))
                .collect();
            let folded = bloch_matrix_with_phases(&blocks, phases.iter().copied())?;
            let metric = {
                let _scope = crate::profiler::profile_scope("kscf.diagonalize.metric_factorization");
                ComplexMetric::new(&folded)?
            };
            points.push((phases, metric));
        }
        Ok(Self { spec, overlap, points })
    }

    /// The supercell density of `electrons` at `degeneracy` electrons per
    /// orbital (2 for a closed shell, 1 per spin channel), and the bands.
    pub(super) fn density_step(
        &self, fock: &Matrix, electrons: usize, degeneracy: usize, kt: f64,
    ) -> Result<(Matrix, KscfBands)> {
        let (density, bands, _, _) = kpoint_density_core(fock, self, electrons, degeneracy, kt)?;
        Ok((density, bands))
    }
    /// Exact derivative of the filling map for the auxiliary Hamiltonian.
    pub(super) fn density_with_derivative(
        &self, fock: &Matrix, electrons: usize, degeneracy: usize, kt: f64,
    ) -> Result<(Matrix, KpointDensityDerivative)> {
        let (density, bands, solves, rule) =
            kpoint_density_core(fock, self, electrons, degeneracy, kt)?;
        let derivative = KpointDensityDerivative {
            spec: self.spec.clone(),
            occupations: bands.occupations,
            solves,
            degeneracy,
            rule,
        };
        Ok((density, derivative))
    }

}

fn kpoint_density_core(
    fock_super: &Matrix,
    metric: &PreparedKpointMetric<'_>,
    electrons: usize,
    degeneracy: usize,
    kt: f64,
) -> Result<(
    Matrix,
    KscfBands,
    Vec<ComplexEigenDecomposition>,
    super::density_derivative::FillingRule,
)> {
    let spec = metric.spec;
    let n_cells = spec.n_cells();
    let nao_p = spec.nao_prim;
    let nao_super = fock_super.nrows();
    if nao_super != n_cells * nao_p || fock_super.ncols() != nao_super {
        return Err(GxtbError::DimensionMismatch {
            context: "k-point density step".to_string(),
            expected: format!("{} supercell AOs", n_cells * nao_p),
            actual: format!("{}x{} Fock matrix", fock_super.nrows(), fock_super.ncols()),
        });
    }
    let fock_blocks = extract_home_row_blocks(fock_super, nao_p, n_cells);

    // design §12 PERF instrumentation. `--kpoints` runs the
    // production Fock assembly on the EXPLICIT supercell and k-splits only the
    // diagonalization, so a converged mesh costs like ATOMS and not like k
    // points (measured on rock-salt NaCl: 9.3 s at 2 atoms, 70.6 s at 16,
    // 184.1 s at 54). These two scopes are what lets that be stated rather
    // than argued: `kscf.diagonalize` against `generated_scf.cycle` separates
    // the eigensolve from the assembly it is folded out of, and design §12 (the scaling survey)
    // already records the Γ answer (the diagonalization is 5 % of the run).
    let mut solves = Vec::with_capacity(spec.kpoints.len());
    let _profile = crate::profiler::profile_scope("kscf.diagonalize");
    for (phases, factor) in &metric.points {
        let fock_k = {
            let _fold = crate::profiler::profile_scope("kscf.diagonalize.bloch_fold");
            bloch_matrix_with_phases(&fock_blocks, phases.iter().copied())?
        };
        let eigen = {
            let _eig = crate::profiler::profile_scope("kscf.diagonalize.eigensolve");
            factor.solve(&fock_k)?
        };
        for value in &eigen.values {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(
                    "non-finite band energy in the k-point eigensolve".to_string(),
                ));
            }
        }
        solves.push(eigen);
    }

    // BZ-global aufbau/Fermi: ONE level across all (band, k) states. Sort a
    // (k, band) index list ascending by ε (deterministic tie-break on the
    // indices), occupy through the molecular filling routine, scatter back.
    let mut order: Vec<(usize, usize)> = Vec::with_capacity(spec.kpoints.len() * nao_p);
    for (k_index, solve) in solves.iter().enumerate() {
        for band in 0..solve.values.len() {
            order.push((k_index, band));
        }
    }
    order.sort_by(|a, b| {
        solves[a.0].values[a.1]
            .partial_cmp(&solves[b.0].values[b.1])
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.cmp(b))
    });
    let sorted_values: Vec<f64> = order
        .iter()
        .map(|&(k_index, band)| solves[k_index].values[band])
        .collect();
    // UNIFORM weights (the full grid) conserve a plain COUNT of states, so the
    // unweighted routine is exactly right and is kept verbatim — this is the
    // default path and the one the bit-parity fixtures run. A SYMMETRY-REDUCED
    // set has a ±k pair folded into one point with double weight, where the
    // count is no longer the conserved quantity; filling that with the
    // unweighted routine misplaces the Fermi level and gives a density with the
    // wrong electron count, and the SCF converges regardless.
    let uniform = spec
        .kpoints
        .windows(2)
        .all(|pair| pair[0].weight == pair[1].weight);
    let (sorted_occupations, fermi_level, rule) = if uniform {
        let filling = crate::scf::fermi_filling_detail(
            &sorted_values, electrons as f64 / degeneracy as f64, kt,
        );
        let rule = filling.rule(kt);
        (filling.occupations, filling.level, rule)
    } else {
        let sorted_weights: Vec<f64> = order
            .iter()
            .map(|&(k_index, _)| spec.kpoints[k_index].weight)
            .collect();
        // Target is per PRIMITIVE cell: `Σ_k w_k Σ_n f = N_el/(g n_cells)`
        // at `g` electrons per orbital, since the weights sum to 1 while
        // `electrons` counts the supercell.
        let target = electrons as f64 / (degeneracy as f64 * n_cells as f64);
        let (occupations, level) = crate::scf::weighted_fermi_occupations_with_level(
            &sorted_values,
            &sorted_weights,
            target,
            kt,
        )?;
        let rule = super::density_derivative::FillingRule {
            origin: 0.0,
            level,
            kt,
            cutoff: false,
        };
        (occupations, level, rule)
    };
    let mut occupations = vec![vec![0.0; nao_p]; spec.kpoints.len()];
    for (rank, &(k_index, band)) in order.iter().enumerate() {
        occupations[k_index][band] = sorted_occupations[rank];
    }

    // P(T_c) = Σ_k w_k Re[e^{−ik·T_c} P(k)], P(k) = g Σ_n f_nk C_n C_nᴴ.
    let mut density_super = Matrix::zeros(nao_super, nao_super);
    let mut density_k = Mat::<c64>::zeros(nao_p, nao_p);
    for (k_index, k) in spec.kpoints.iter().enumerate() {
        if k_index > 0 {
            density_k.as_mut().fill(c64::new(0.0, 0.0));
        }
        for band in 0..nao_p {
            let filling = occupations[k_index][band];
            if filling == 0.0 {
                continue;
            }
            let scale = c64::new(degeneracy as f64 * filling, 0.0);
            for row in 0..nao_p {
                let coeff_row = solves[k_index].vectors[(row, band)] * scale;
                for col in 0..nao_p {
                    density_k[(row, col)] +=
                        coeff_row * solves[k_index].vectors[(col, band)].conj();
                }
            }
        }
        accumulate_home_density(&mut density_super, &density_k, spec, k, k.weight);
    }
    expand_home_density(&mut density_super, spec);
    density_super.symmetrize();

    // Electron-count invariant: tr(P S) must give back the supercell electron
    // number (closed shell ⇒ the Fermi filling conserves the integer count).
    let traced = density_super.trace_product(metric.overlap)?;
    if (traced - electrons as f64).abs() > 1.0e-6 * (electrons as f64).max(1.0) {
        return Err(GxtbError::InvalidInput(format!(
            "k-point density lost electrons: tr(PS) = {traced}, expected {electrons}"
        )));
    }

    let bands = KscfBands {
        kpoints: spec.kpoints.clone(),
        band_energies: solves.iter().map(|solve| solve.values.clone()).collect(),
        occupations,
        fermi_level,
    };
    Ok((density_super, bands, solves, rule))
}

/// The k-point sibling of [`run_generated_density_mixed_scf`]: identical
/// production Fock assembly, mixing (Fock DIIS + reference stop rule), and
/// convergence bookkeeping on the SUPERCELL — only the diagonalization step
/// is the k-split [`PreparedKpointMetric::density_step`]. A `[1,1,1]` spec must reproduce
/// the real Γ path (gate A); larger grids must reproduce the real supercell
/// eigensolve (gate B).
pub(crate) fn run_generated_kpoint_scf(
    input: &ScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    initial_variables: GeneratedSccVariables,
    spec: &KpointSpec,
) -> Result<(ScfResult, KscfBands)> {
    let n = input.h_core.nrows();
    let mut density = match &input.initial_density {
        Some(initial) => initial.clone(),
        None => Matrix::zeros(n, n),
    };
    density.symmetrize();

    // The k-split driver mixes the REAL supercell Fock, so it takes exactly
    // the restricted driver's accelerator (closed-shell resolved default =
    // the ADIIS→CDIIS hybrid). Keeping the mixer identical on both sides is
    // what preserves the k-fold ↔ real-supercell identity gates to FP noise:
    // with different mixers the two fixed points agree only to the SCC stop
    // tolerance (~4e-6 charges), which the 1e-6 identity gates reject.
    let kind = options.mixer.unwrap_or(crate::accel::MixerKind::AdiisCdiis);
    if let Some(plan) = super::direct_minimization::direct_plan(kind) {
        return super::direct_minimization::run_generated_kpoint_direct_minimization(
            input, potential, options, initial_variables, spec, plan,
        );
    }
    let torus = std::sync::Arc::new(TorusAlgebra::new(spec.factors, n)?);
    potential.torus = Some(torus.clone());
    let result =
        kpoint_scf_cycles(input, potential, options, density, initial_variables, spec, &torus, kind);
    potential.torus = None;
    result
}

/// The cycles of [`run_generated_kpoint_scf`], with the products of their
/// matrices taken per k point.
#[allow(clippy::too_many_arguments)]
fn kpoint_scf_cycles(
    input: &ScfInput,
    potential: &mut GeneratedSccPotential,
    options: &ScfOptions,
    mut density: Matrix,
    mut variables: GeneratedSccVariables,
    spec: &KpointSpec,
    torus: &TorusAlgebra,
    kind: crate::accel::MixerKind,
) -> Result<(ScfResult, KscfBands)> {
    let n = input.h_core.nrows();
    let mut fock_diis = DensityDiisMixer::new(options.diis_size);
    let mut mixed_fock: Option<Matrix> = None;
    let mut history = Vec::new();
    let mut previous_energy = None;
    let kt = options.resolved_electronic_kt();
    let metric = PreparedKpointMetric::new(&input.overlap, spec)?;
    // `S^{−1/2}`: the inner products of the orthonormal residuals, all the
    // accelerator reads, do not depend on the orthonormal basis.
    let orthonormal = torus.inverse_square_root(&input.overlap)?;
    let mut accelerator = make_fock_accelerator(kind, options)?;
    // `F P S − S P F`, whose second term is the transpose of the first.
    let commutator = |fock: &Matrix, density: &Matrix| -> Result<Matrix> {
        let mut residual = torus.mul(fock, &torus.mul(density, &input.overlap)?)?;
        crate::matrix::antisymmetrize(&mut residual);
        Ok(residual)
    };

    for cycle in 1..=options.max_cycles {
        print_generated_scc_variables("input", cycle, &variables);

        let (target_fock, _) =
            build_generated_fock_for_variables(input, potential, &density, &variables)?;

        let mut fock_mixer_error = f64::INFINITY;
        let (next_mixed_fock, residual_rms) = if let Some(accelerator) = accelerator.as_mut() {
            let raw_commutator = commutator(&target_fock, &density)?;
            let residual_rms = raw_commutator.rms();
            let residual = torus.mul(&torus.mul(&orthonormal, &raw_commutator)?, &orthonormal)?;
            if cycle > 1 {
                let current_fock = mixed_fock.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput("missing previous mixed Fock".to_string())
                })?;
                fock_mixer_error = target_fock.sub(current_fock)?.rms();
            }
            let mixed = accelerator.advance(crate::accel::MixInput {
                fock: target_fock.data(),
                density: density.data(),
                residual: residual.data(),
            })?;
            let mut mixed = Matrix::from_vec(n, n, mixed)?;
            mixed.symmetrize();
            (mixed, residual_rms)
        } else {
            let residual_rms = commutator(&target_fock, &density)?.rms();
            // Reference convergence metric (V172): the Fock-mixer residual RMS.
            let next_mixed_fock = if cycle == 1 {
                target_fock
            } else {
                let mut simple = mixed_fock.take().ok_or_else(|| {
                    GxtbError::InvalidInput("missing previous mixed Fock".to_string())
                })?;
                let fock_residual = target_fock.sub(&simple)?;
                fock_mixer_error = fock_residual.rms();
                if cycle + 1 >= options.diis_start_cycle && options.diis_size > 1 {
                    let _scope = crate::profiler::profile_scope("kscf.mix.legacy_diis_history");
                    let mut history = target_fock;
                    // Keep the historical floating-point sum F_old + (F_target - F_old).
                    // Transfer both buffers to DIIS after forming the fallback in place.
                    for ((value, mixed), &delta) in history.data_mut().iter_mut()
                        .zip(simple.data_mut()).zip(fock_residual.data())
                    {
                        *value = *mixed + delta;
                        *mixed += options.damping * delta;
                    }
                    fock_diis.push(history.into_data(), fock_residual.into_data())?;
                    if cycle >= options.diis_start_cycle
                        && let Some(extrapolated) = fock_diis.extrapolate()?
                    {
                        simple = Matrix::from_vec(n, n, extrapolated)?;
                    }
                } else {
                    simple.add_scaled_assign(&fock_residual, options.damping)?;
                }
                simple
            };
            (next_mixed_fock, residual_rms)
        };

        // The level shift acts on the supercell Fock BEFORE block extraction:
        // the occupied projector is block-circulant (built from the circulant
        // density), so the shifted Fock stays block-circulant and the k split
        // remains exact.
        let mut shifted;
        let diagonalization_fock = if options.level_shift <= 0.0 {
            &next_mixed_fock
        } else {
            let _scope = crate::profiler::profile_scope("kscf.diagonalize.level_shift");
            shifted = next_mixed_fock.clone();
            if kt > 0.0 {
                let (canonical, _) =
                    metric.density_step(&next_mixed_fock, input.electrons, 2, kt)?;
                crate::scf::apply_thermal_level_shift_to_fock(
                    &mut shifted, &input.overlap, &density, &canonical, 2.0,
                    options.level_shift, kt,
                )?;
            } else {
                apply_generated_level_shift_to_fock(
                    &mut shifted, &input.overlap, &density, 2.0, options.level_shift,
                )?;
            }
            &shifted
        };
        let (mut next_density, _bands) =
            metric.density_step(diagonalization_fock, input.electrons, 2, kt)?;
        next_density.symmetrize();

        let density_delta = next_density.sub(&density)?.rms();
        let next_variables = potential.scc_variables_from_density(&next_density)?;
        print_generated_scc_variables("output", cycle, &next_variables);
        let (_, energy) =
            build_generated_fock_for_variables(input, potential, &next_density, &next_variables)?;
        let energy_delta = previous_energy
            .map(|previous| f64::abs(energy - previous))
            .unwrap_or(f64::INFINITY);

        history.push(ScfCycleInfo {
            cycle,
            energy,
            energy_delta,
            density_rms: density_delta,
            residual_rms,
        });
        if options.verbose {
            let (shell_rms, atom_rms, dipole_rms, quadrupole_rms) =
                generated_scc_variable_component_rms(&variables, &next_variables)?;
            eprintln!(
                "kscf {:>4} energy={:>18.10e} dE={:>12.4e} dP={:>12.4e} residual={:>12.4e} dQ_shell={:>12.4e} dQ_atom={:>12.4e} dQ_dip={:>12.4e} dQ_quad={:>12.4e}",
                cycle,
                energy,
                energy_delta,
                density_delta,
                residual_rms,
                shell_rms,
                atom_rms,
                dipole_rms,
                quadrupole_rms
            );
        }

        // At positive temperature the unshifted bands must also reproduce
        // the density, including the Fermi occupations on the same mesh.
        if energy_delta <= options.energy_tolerance && fock_mixer_error <= options.density_tolerance
        {
            let (final_fock, final_energy) = build_generated_fock_for_variables(
                input,
                potential,
                &next_density,
                &next_variables,
            )?;
            let (canonical, bands) =
                metric.density_step(&final_fock, input.electrons, 2, kt)?;
            if kt <= 0.0 || canonical.sub(&next_density)?.max_abs() <= options.density_tolerance {
                return Ok((
                    ScfResult {
                        energy_electronic: final_energy,
                        density: next_density,
                        fock: final_fock,
                        orbital_energies: bands.ascending_energies(),
                        cycles: cycle,
                        converged: true,
                        history,
                        dc: None,
                    },
                    bands,
                ));
            }
        }

        density = next_density;
        variables = next_variables;
        mixed_fock = Some(next_mixed_fock);
        previous_energy = Some(energy);
    }

    let (final_fock, final_energy) =
        build_generated_fock_for_variables(input, potential, &density, &variables)?;
    let (_, bands) = metric.density_step(&final_fock, input.electrons, 2, kt)?;
    Ok((
        ScfResult {
            energy_electronic: final_energy,
            density,
            fock: final_fock,
            orbital_energies: bands.ascending_energies(),
            cycles: options.max_cycles,
            converged: false,
            history,
            dc: None,
        },
        bands,
    ))
}

// ===========================================================================
// Spinor band stack (design §9.3 (the commensurate lab-frame spin spiral), theory §15.5 "solver consequence")
// ===========================================================================

/// A SPINOR operator on the BvK torus: the 2×2 spin block `M^{στ}(T)` for each
/// lattice translation, laid out `blocks[σ][τ][cell]`.
///
/// The k-SCF above carries NO spin at all — it folds ONE real image set per k
/// — so this is the object a non-collinear band structure needs and the
/// smallest honest step towards design §9.3 (the commensurate lab-frame spin spiral). The `Hermiticity` the pencil
/// needs is `M(−T) = M(T)†` blockwise with the SPIN transpose,
/// `M^{στ}(−T) = (M^{τσ}(T))†` (theory §15.5 item 15: for complex blocks the
/// condition is the conjugate transpose, not `M(−T) = M(T)ᵀ`).
///
/// # Why this is not yet called from a driver
///
/// It is the SOLVER half of design §9.3 (the commensurate lab-frame spin
/// spiral). The mesh reference that exists is the collinear one of the
/// unrestricted k-point SCF, one real image set per spin; a spinor mesh SCF
/// that fills this pencil is not wired.
#[derive(Clone, Debug)]
// The commensurate lab-frame spin spiral solver surface; see the note above. Its only readers are this
// module's own gates, which is exactly what `not(test)` records.
#[cfg_attr(not(test), allow(dead_code))]
pub struct SpinorImageOperator {
    /// `blocks[σ][τ][cell]` — one complex AO block per translation.
    pub blocks: [[Vec<ComplexBlock>; 2]; 2],
}

#[cfg_attr(not(test), allow(dead_code))] // See `SpinorImageOperator`'s note.
impl SpinorImageOperator {
    /// The COLLINEAR embedding: two real image sets on the spin diagonal, the
    /// transverse blocks exactly zero.
    ///
    /// # Errors
    ///
    /// [`GxtbError::DimensionMismatch`] when the two channels differ in length
    /// or block shape.
    pub fn from_collinear(alpha: &[Matrix], beta: &[Matrix]) -> Result<Self> {
        if alpha.len() != beta.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "spinor image operator from a collinear pair".to_string(),
                expected: format!("{} beta image blocks", alpha.len()),
                actual: format!("{} beta image blocks", beta.len()),
            });
        }
        let n = alpha.first().map_or(0, Matrix::nrows);
        for block in alpha.iter().chain(beta.iter()) {
            if block.nrows() != n || block.ncols() != n {
                return Err(GxtbError::DimensionMismatch {
                    context: "spinor image block".to_string(),
                    expected: format!("{n}x{n}"),
                    actual: format!("{}x{}", block.nrows(), block.ncols()),
                });
            }
        }
        let zeros: Vec<ComplexBlock> = (0..alpha.len()).map(|_| ComplexBlock::zeros(n)).collect();
        Ok(Self {
            blocks: [
                [
                    alpha
                        .iter()
                        .map(|m| ComplexBlock::real(m.clone()))
                        .collect(),
                    zeros.clone(),
                ],
                [
                    zeros,
                    beta.iter().map(|m| ComplexBlock::real(m.clone())).collect(),
                ],
            ],
        })
    }

    /// AO dimension of ONE spin block (the pencil is `2 nao`).
    pub fn nao(&self) -> usize {
        self.blocks[0][0]
            .first()
            .map_or(0, |block| block.re.nrows())
    }

    /// Number of image translations.
    pub fn images(&self) -> usize {
        self.blocks[0][0].len()
    }

    /// Every block square, of one size, and every spin channel the same length.
    ///
    /// # Errors
    ///
    /// [`GxtbError::DimensionMismatch`] on any violation.
    pub fn validate(&self) -> Result<()> {
        let n = self.nao();
        let images = self.images();
        for (s, row) in self.blocks.iter().enumerate() {
            for (t, channel) in row.iter().enumerate() {
                if channel.len() != images {
                    return Err(GxtbError::DimensionMismatch {
                        context: format!("spinor image channel {s}{t}"),
                        expected: format!("{images} image blocks"),
                        actual: format!("{} image blocks", channel.len()),
                    });
                }
                for block in channel {
                    if block.re.nrows() != n
                        || block.re.ncols() != n
                        || block.im.nrows() != n
                        || block.im.ncols() != n
                    {
                        return Err(GxtbError::DimensionMismatch {
                            context: format!("spinor image block {s}{t}"),
                            expected: format!("{n}x{n}"),
                            actual: format!("{}x{}", block.re.nrows(), block.re.ncols()),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// `true` when every transverse block and every imaginary part is EXACTLY
    /// zero — the manifold on which the two spin channels are independent.
    pub fn is_exactly_collinear(&self) -> bool {
        let zero = |m: &Matrix| m.data().iter().all(|v| *v == 0.0);
        let channel_zero =
            |channel: &Vec<ComplexBlock>| channel.iter().all(|b| zero(&b.re) && zero(&b.im));
        channel_zero(&self.blocks[0][1])
            && channel_zero(&self.blocks[1][0])
            && self.blocks[0][0].iter().all(|b| zero(&b.im))
            && self.blocks[1][1].iter().all(|b| zero(&b.im))
    }

    /// `max |M^{στ}(−T) − (M^{τσ}(T))†|` over the image set, given the map
    /// `cell → the cell holding −T`.
    ///
    /// MEASURED, not imposed: a Bloch fold of a set that fails this is
    /// non-Hermitian at `k`, and the eigensolver would hermitize it silently.
    ///
    /// # Errors
    ///
    /// [`GxtbError::InvalidInput`] when `negated` is not a permutation of the
    /// image indices.
    pub fn hermiticity_residual(&self, negated: &[usize]) -> Result<f64> {
        self.validate()?;
        if negated.len() != self.images() {
            return Err(GxtbError::InvalidInput(format!(
                "the -T map has {} entries for {} images",
                negated.len(),
                self.images()
            )));
        }
        let n = self.nao();
        let mut worst = 0.0_f64;
        for (cell, &minus) in negated.iter().enumerate() {
            if minus >= self.images() {
                return Err(GxtbError::InvalidInput(format!(
                    "the -T map sends image {cell} to {minus}, out of {} images",
                    self.images()
                )));
            }
            for s in 0..2 {
                for t in 0..2 {
                    let here = &self.blocks[s][t][minus];
                    let there = &self.blocks[t][s][cell];
                    for row in 0..n {
                        for col in 0..n {
                            worst = worst.max((here.re[(row, col)] - there.re[(col, row)]).abs());
                            worst = worst.max((here.im[(row, col)] + there.im[(col, row)]).abs());
                        }
                    }
                }
            }
        }
        Ok(worst)
    }
}

/// Bloch fold of a spinor image operator to the `2 nao × 2 nao` matrix at `k`,
/// SPIN-MAJOR (`I = σ·nao + μ`), CONV-BLOCH `M(k) = Σ_T M(T) e^{+ik·T}`.
///
/// # Errors
///
/// [`GxtbError::DimensionMismatch`] when the image set and the translation
/// list disagree.
#[cfg_attr(not(test), allow(dead_code))] // See `SpinorImageOperator`'s note.
pub fn spinor_bloch_matrix(
    operator: &SpinorImageOperator,
    translations: &[[f64; 3]],
    k: [f64; 3],
) -> Result<Mat<c64>> {
    operator.validate()?;
    if operator.images() != translations.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "spinor Bloch fold".to_string(),
            expected: format!("{} translations", operator.images()),
            actual: format!("{} translations", translations.len()),
        });
    }
    let n = operator.nao();
    let mut folded = Mat::<c64>::zeros(2 * n, 2 * n);
    for (cell, translation) in translations.iter().enumerate() {
        let angle = crate::molecule::dot(k, *translation);
        let phase = c64::new(angle.cos(), angle.sin());
        for s in 0..2 {
            for t in 0..2 {
                let block = &operator.blocks[s][t][cell];
                for row in 0..n {
                    for col in 0..n {
                        let value = c64::new(block.re[(row, col)], block.im[(row, col)]);
                        if value != c64::new(0.0, 0.0) {
                            folded[(s * n + row, t * n + col)] += phase * value;
                        }
                    }
                }
            }
        }
    }
    Ok(folded)
}

/// The SPINOR BAND STACK: `F̂(k) C = Ŝ(k) C ε` at every `k`, with the metric
/// `Ŝ(k) = S(k) ⊗ 1₂` (design §9.3 "solver: a 2n complex pencil `S ⊗ 1₂`").
///
/// # The metric is the LABORATORY-frame one, and that is a choice, not a default
///
/// `S ⊗ 1₂` is correct in the LAB frame only. In the ROTATING frame of a spiral
/// the crystal overlap becomes 2×2-VALUED, `Ŝ(T) = S(T) ⊗ R(q_s·T)`, and the
/// pencil's metric is `diag(S(k − q_s/2), S(k + q_s/2))` (theory 15.38–15.39).
/// Passing a lab-frame `S(T)` here and calling the result a spiral band
/// structure is the single easiest way to produce a plausible and wrong magnon
/// spectrum, which is why
/// [`crate::spin::noncollinear::RotatingFrameOverlap`] exists as a value and
/// why this routine takes the SPIN-FREE overlap explicitly rather than
/// accepting a spinor one it would have to trust.
///
/// # Errors
///
/// Shape mismatches; a `S(k)` that is not positive definite (reported with its
/// spectrum edge by the complex solver).
#[cfg_attr(not(test), allow(dead_code))] // See `SpinorImageOperator`'s note.
pub fn spinor_band_stack(
    fock: &SpinorImageOperator,
    overlap: &[Matrix],
    translations: &[[f64; 3]],
    kpoints: &[KPoint],
) -> Result<Vec<ComplexEigenDecomposition>> {
    fock.validate()?;
    let n = fock.nao();
    if overlap.len() != translations.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "spinor band stack overlap image set".to_string(),
            expected: format!("{} translations", translations.len()),
            actual: format!("{} overlap blocks", overlap.len()),
        });
    }
    let metric_images = SpinorImageOperator::from_collinear(overlap, overlap)?;
    if metric_images.nao() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "spinor band stack overlap".to_string(),
            expected: format!("{n} AOs"),
            actual: format!("{} AOs", metric_images.nao()),
        });
    }
    let mut out = Vec::with_capacity(kpoints.len());
    for k in kpoints {
        let hamiltonian = spinor_bloch_matrix(fock, translations, k.cartesian)?;
        let metric = spinor_bloch_matrix(&metric_images, translations, k.cartesian)?;
        let eigen = generalized_hermitian_eigen(&hamiltonian, &metric)?;
        for value in &eigen.values {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(
                    "non-finite band energy in the spinor k-point eigensolve".to_string(),
                ));
            }
        }
        out.push(eigen);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::{density_from_orbitals_fermi, generalized_symmetric_eigen};

    fn cubic_supercell(a: f64, factors: [usize; 3]) -> Lattice {
        Lattice::new([
            [a * factors[0] as f64, 0.0, 0.0],
            [0.0, a * factors[1] as f64, 0.0],
            [0.0, 0.0, a * factors[2] as f64],
        ])
        .expect("cubic supercell")
    }

    fn xorshift(seed: &mut u64) -> f64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed as f64 / u64::MAX as f64) - 0.5
    }

    fn random_matrix(n: usize, scale: f64, seed: &mut u64) -> Matrix {
        let mut matrix = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                matrix[(i, j)] = scale * xorshift(seed);
            }
        }
        matrix
    }

    fn symmetrized(matrix: &Matrix) -> Matrix {
        let mut out = matrix.clone();
        out.symmetrize();
        out
    }

    /// Random block-circulant symmetric (H, S) pair on the torus: blocks obey
    /// B(−T) = B(T)ᵀ, S is diagonally dominant (positive definite).
    fn synthetic_torus(spec: &KpointSpec, seed: &mut u64) -> (Matrix, Matrix) {
        let n_cells = spec.n_cells();
        let nao_p = spec.nao_prim;
        let mut h_blocks = vec![Matrix::zeros(nao_p, nao_p); n_cells];
        let mut s_blocks = vec![Matrix::zeros(nao_p, nao_p); n_cells];
        let mut assigned = vec![false; n_cells];
        for cell in 0..n_cells {
            if assigned[cell] {
                continue;
            }
            // −T on the torus = torus_difference(cell, 0).
            let negated = spec.torus_difference(cell, 0);
            let h_random = random_matrix(nao_p, 0.3, seed);
            let s_random = random_matrix(nao_p, 0.05, seed);
            if negated == cell {
                h_blocks[cell] = symmetrized(&h_random);
                s_blocks[cell] = symmetrized(&s_random);
            } else {
                h_blocks[cell] = h_random.clone();
                h_blocks[negated] = h_random.transpose();
                s_blocks[cell] = s_random.clone();
                s_blocks[negated] = s_random.transpose();
                assigned[negated] = true;
            }
            assigned[cell] = true;
        }
        for i in 0..nao_p {
            s_blocks[0][(i, i)] = 1.0;
        }
        // Assemble the block-circulant supercell matrices.
        let n_super = n_cells * nao_p;
        let mut h_super = Matrix::zeros(n_super, n_super);
        let mut s_super = Matrix::zeros(n_super, n_super);
        for from in 0..n_cells {
            for to in 0..n_cells {
                let block = spec.torus_difference(from, to);
                for i in 0..nao_p {
                    for j in 0..nao_p {
                        h_super[(from * nao_p + i, to * nao_p + j)] = h_blocks[block][(i, j)];
                        s_super[(from * nao_p + i, to * nao_p + j)] = s_blocks[block][(i, j)];
                    }
                }
            }
        }
        h_super.symmetrize();
        s_super.symmetrize();
        (h_super, s_super)
    }

    /// Electron count at the widest mid-spectrum gap (avoids degenerate-Fermi
    /// ambiguity between the two diagonalization routes).
    fn gapped_electron_count(values: &[f64]) -> usize {
        let n = values.len();
        let lo = n / 4;
        let hi = 3 * n / 4;
        let mut best_cut = lo.max(1);
        let mut best_gap = -1.0;
        for cut in lo.max(1)..hi.min(n - 1) {
            let gap = values[cut] - values[cut - 1];
            if gap > best_gap {
                best_gap = gap;
                best_cut = cut;
            }
        }
        assert!(
            best_gap > 1.0e-6,
            "synthetic spectrum has no usable mid-gap ({best_gap:.3e})"
        );
        2 * best_cut
    }

    /// THE pure linear-algebra gate: on a block-circulant pencil, the k-split
    /// step (extract → Bloch fold → c64 solve → BZ-global aufbau → P(T) →
    /// reconstruction) must reproduce the direct real supercell eigensolve
    /// density to machine precision. Runs [1,1,1] (Γ identity), [2,1,1],
    /// [3,1,1] (complex k), and [2,2,1] (multi-axis torus index math).
    #[test]
    fn kpoint_density_step_matches_real_supercell_eigensolve() {
        let mut seed = 0x5eed_5eed_u64;
        for factors in [[1, 1, 1], [2, 1, 1], [3, 1, 1], [2, 2, 1]] {
            let cell = cubic_supercell(6.0, factors);
            let nao_p = 5;
            let n_cells = factors[0] * factors[1] * factors[2];
            let spec = KpointSpec::from_supercell(&cell, factors, n_cells * nao_p).expect("spec");
            let (h_super, s_super) = synthetic_torus(&spec, &mut seed);

            let (next_h, _) = synthetic_torus(&spec, &mut seed);
            for s_super in [s_super.clone(), s_super.scaled(1.2)] {
                let metric = PreparedKpointMetric::new(&s_super, &spec).expect("Bloch metric");
                for h_super in [&h_super, &next_h] {
                    let real = generalized_symmetric_eigen(h_super, &s_super).expect("real eigen");
                    let electrons = gapped_electron_count(&real.values);
                    let reference =
                        density_from_orbitals_fermi(&real.vectors, &real.values, electrons, 0.0)
                            .expect("reference density");

                    let (density, bands) =
                        metric.density_step(h_super, electrons, 2, 0.0).expect("k density");

                    let mut max_diff = 0.0_f64;
                    for i in 0..density.nrows() {
                        for j in 0..density.ncols() {
                            max_diff = max_diff.max((density[(i, j)] - reference[(i, j)]).abs());
                        }
                    }
                    assert!(
                        max_diff < 1.0e-10,
                        "k-split density deviates from the real supercell eigensolve by \
                         {max_diff:.3e} for factors {factors:?}"
                    );

                    // The folded band energies are exactly the supercell spectrum.
                    let mut folded: Vec<f64> = bands
                        .band_energies
                        .iter()
                        .flat_map(|band| band.iter().copied())
                        .collect();
                    folded.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
                    for (folded_value, real_value) in folded.iter().zip(real.values.iter()) {
                        assert!(
                            (folded_value - real_value).abs() < 1.0e-10,
                            "band fold mismatch for factors {factors:?}: {folded_value} vs {real_value}"
                        );
                    }

                    // Occupation bookkeeping: total filling = electron pairs.
                    let total: f64 = bands
                        .occupations
                        .iter()
                        .flat_map(|occ| occ.iter())
                        .sum::<f64>();
                    assert!(
                        (total - electrons as f64 / 2.0).abs() < 1.0e-12,
                        "occupations sum to {total}, expected {}",
                        electrons as f64 / 2.0
                    );
                }
            }
        }
    }

    #[test]
    fn spec_rejects_indivisible_ao_counts() {
        let cell = cubic_supercell(6.0, [2, 1, 1]);
        assert!(KpointSpec::from_supercell(&cell, [2, 1, 1], 7).is_err());
        assert!(KpointSpec::from_supercell(&cell, [0, 1, 1], 8).is_err());
    }

    #[test]
    fn torus_difference_is_group_inverse_consistent() {
        let cell = cubic_supercell(5.0, [2, 3, 2]);
        let spec = KpointSpec::from_supercell(&cell, [2, 3, 2], 12).expect("spec");
        let n_cells = spec.n_cells();
        for from in 0..n_cells {
            for to in 0..n_cells {
                let forward = spec.torus_difference(from, to);
                let backward = spec.torus_difference(to, from);
                // d(from→to) + d(to→from) ≡ 0 on the torus.
                let zero = spec.torus_difference(0, 0);
                let f = spec.cell_indices(forward);
                let b = spec.cell_indices(backward);
                for axis in 0..3 {
                    assert_eq!((f[axis] + b[axis]) % spec.factors[axis], 0);
                }
                assert_eq!(zero, 0);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Spinor band stack (design §9.3 (the commensurate lab-frame spin spiral))
    // -----------------------------------------------------------------------

    /// A synthetic `N = 4` one-dimensional BvK torus with `nao = 2` per cell.
    ///
    /// Returns `(translations, kpoints, negated, S(T), F_α(T), F_β(T))`. The
    /// image sets satisfy `M(−T) = M(T)ᵀ`, which is what makes every Bloch
    /// fold Hermitian.
    fn synthetic_spin_torus() -> (
        Vec<[f64; 3]>,
        Vec<KPoint>,
        Vec<usize>,
        Vec<Matrix>,
        Vec<Matrix>,
        Vec<Matrix>,
    ) {
        let a = 2.5_f64;
        let cells = 4usize;
        let translations: Vec<[f64; 3]> = (0..cells).map(|c| [a * c as f64, 0.0, 0.0]).collect();
        let kpoints: Vec<KPoint> = (0..cells)
            .map(|index| {
                let fraction = index as f64 / cells as f64;
                KPoint {
                    fractional: [fraction, 0.0, 0.0],
                    cartesian: [2.0 * std::f64::consts::PI * fraction / a, 0.0, 0.0],
                    weight: 1.0 / cells as f64,
                }
            })
            .collect();
        // −T on a 4-cell torus: 0→0, 1→3, 2→2, 3→1.
        let negated = vec![0usize, 3, 2, 1];

        let matrix = |values: [f64; 4]| Matrix::from_vec(2, 2, values.to_vec()).expect("2x2");
        let symmetric = |d0: f64, off: f64, d1: f64| matrix([d0, off, off, d1]);

        let overlap = vec![
            Matrix::identity(2),
            symmetric(0.10, 0.04, 0.08),
            symmetric(0.03, 0.01, 0.02),
            symmetric(0.10, 0.04, 0.08),
        ];
        let alpha = vec![
            symmetric(-0.60, 0.12, -0.35),
            matrix([-0.20, 0.07, -0.05, -0.13]),
            symmetric(-0.04, 0.01, -0.02),
            matrix([-0.20, -0.05, 0.07, -0.13]),
        ];
        let beta = vec![
            symmetric(-0.42, 0.09, -0.21),
            matrix([-0.15, 0.03, -0.08, -0.11]),
            symmetric(-0.02, 0.005, -0.01),
            matrix([-0.15, -0.08, 0.03, -0.11]),
        ];
        (translations, kpoints, negated, overlap, alpha, beta)
    }

    /// The COLLINEAR limit of the spinor band stack is the UNION of the two
    /// per-spin band structures the existing (spin-free) k-SCF machinery
    /// produces — the gate that says the `2n` pencil is the right object and
    /// not merely a bigger one.
    ///
    /// Measured on the synthetic 4-cell torus:
    ///
    /// ```text
    ///   max |ε_spinor − sort(ε_α ∪ ε_β)| = 2.220e-16   (gate ≤ 1e-12)
    ///   band spread                       = 1.0546e0    (non-vacuity: the
    ///                                                    spectrum is not a
    ///                                                    single degenerate
    ///                                                    level)
    ///   Hermiticity of the image set      = 0.0 exactly
    /// ```
    ///
    /// Without the spread assert this would pass on an operator whose bands
    /// are all identical (e.g. an all-zero Fock).
    #[test]
    fn the_collinear_spinor_band_stack_is_the_union_of_the_two_spin_channels() {
        let (translations, kpoints, negated, overlap, alpha, beta) = synthetic_spin_torus();
        let fock = SpinorImageOperator::from_collinear(&alpha, &beta).expect("collinear embedding");
        assert!(fock.is_exactly_collinear());
        let hermiticity = fock
            .hermiticity_residual(&negated)
            .expect("Hermiticity residual");
        println!("spinor image set Hermiticity: {hermiticity:.3e}");
        assert!(
            hermiticity <= 1.0e-14,
            "the synthetic image set is not Hermitian ({hermiticity:e}) — the pencil would be \
             silently hermitized"
        );

        let stack =
            spinor_band_stack(&fock, &overlap, &translations, &kpoints).expect("spinor band stack");
        let mut worst = 0.0_f64;
        let mut minimum = f64::INFINITY;
        let mut maximum = f64::NEG_INFINITY;
        for (index, k) in kpoints.iter().enumerate() {
            let overlap_k = bloch_matrix(&overlap, &translations, k.cartesian).expect("S(k)");
            let alpha_k = bloch_matrix(&alpha, &translations, k.cartesian).expect("F_alpha(k)");
            let beta_k = bloch_matrix(&beta, &translations, k.cartesian).expect("F_beta(k)");
            let mut reference = generalized_hermitian_eigen(&alpha_k, &overlap_k)
                .expect("alpha bands")
                .values;
            reference.extend(
                generalized_hermitian_eigen(&beta_k, &overlap_k)
                    .expect("beta bands")
                    .values,
            );
            reference.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            assert_eq!(reference.len(), stack[index].values.len());
            for (mine, theirs) in stack[index].values.iter().zip(reference.iter()) {
                worst = worst.max((mine - theirs).abs());
                minimum = minimum.min(*mine);
                maximum = maximum.max(*mine);
            }
        }
        let spread = maximum - minimum;
        println!("spinor vs per-spin bands: {worst:.3e}; band spread {spread:.4e}");
        assert!(
            spread > 1.0e-3,
            "the band structure is degenerate ({spread:e}) — the comparison above would pass on \
             an all-zero Fock"
        );
        // Threshold: 1e-12 absolute. The two routes are different eigensolves
        // (one 2n pencil vs two n pencils), so this is a value gate, not a
        // bit-identity, and it must not claim to be one.
        assert!(
            worst <= 1.0e-12,
            "the spinor band stack is not the union of the two spin channels ({worst:e})"
        );
    }

    /// A genuinely NON-COLLINEAR image set moves the bands — so the collinear
    /// gate above is not testing a construction that can only ever be block
    /// diagonal — and its Bloch fold is Hermitian for the SPIN-transposed
    /// image condition `M^{στ}(−T) = (M^{τσ}(T))†` (theory §15.5 item 15),
    /// which is NOT `M(−T) = M(T)ᵀ`.
    ///
    /// Measured on the same torus with a transverse coupling of `max |F^{αβ}|
    /// = 6.0e-2`:
    ///
    /// ```text
    ///   Hermiticity of the image set = 0.0 exactly
    ///   max |ε_NC − ε_collinear|     = 2.6304e-2   (the bands really moved)
    /// ```
    #[test]
    fn a_transverse_image_block_moves_the_spinor_bands_and_stays_hermitian() {
        let (translations, kpoints, negated, overlap, alpha, beta) = synthetic_spin_torus();
        let collinear =
            SpinorImageOperator::from_collinear(&alpha, &beta).expect("collinear embedding");
        let mut fock = collinear.clone();
        // A transverse channel with `M^{αβ}(−T) = (M^{βα}(T))†` imposed by
        // construction: pick `βα` freely, then define `αβ` at −T as its
        // adjoint.
        let transverse = |scale: f64, twist: f64| ComplexBlock {
            re: Matrix::from_vec(2, 2, vec![scale, 0.5 * scale, -0.3 * scale, 0.2 * scale])
                .expect("2x2"),
            im: Matrix::from_vec(2, 2, vec![twist, -0.4 * twist, 0.6 * twist, twist]).expect("2x2"),
        };
        let ba = [
            transverse(0.06, 0.02),
            transverse(0.03, -0.01),
            transverse(0.01, 0.005),
            transverse(0.02, 0.015),
        ];
        for (cell, block) in ba.iter().enumerate() {
            fock.blocks[1][0][cell] = block.clone();
        }
        for (cell, block) in ba.iter().enumerate() {
            fock.blocks[0][1][negated[cell]] = ComplexBlock {
                re: block.re.transpose(),
                im: block.im.transpose().scaled(-1.0),
            };
        }
        assert!(!fock.is_exactly_collinear());
        let hermiticity = fock
            .hermiticity_residual(&negated)
            .expect("Hermiticity residual");
        println!("non-collinear image set Hermiticity: {hermiticity:.3e}");
        assert!(
            hermiticity <= 1.0e-14,
            "the transverse image set is not Hermitian ({hermiticity:e})"
        );

        let reference = spinor_band_stack(&collinear, &overlap, &translations, &kpoints)
            .expect("collinear bands");
        let moved = spinor_band_stack(&fock, &overlap, &translations, &kpoints)
            .expect("non-collinear bands");
        let mut shift = 0.0_f64;
        for (a, b) in reference.iter().zip(moved.iter()) {
            for (x, y) in a.values.iter().zip(b.values.iter()) {
                shift = shift.max((x - y).abs());
            }
        }
        println!("transverse band shift: {shift:.4e}");
        assert!(
            shift > 1.0e-4,
            "the transverse block did not move the bands ({shift:e}) — the spinor stack would \
             then be block diagonal by accident and the collinear gate vacuous"
        );
    }

    /// The spinor stack refuses a mis-shaped image set rather than folding a
    /// wrong matrix, and the `−T` map is validated as a permutation.
    #[test]
    fn the_spinor_band_stack_validates_its_image_sets() {
        let (translations, kpoints, _negated, overlap, alpha, beta) = synthetic_spin_torus();
        let fock = SpinorImageOperator::from_collinear(&alpha, &beta).expect("embedding");
        // One translation too few.
        let error = match spinor_band_stack(&fock, &overlap, &translations[..3], &kpoints) {
            Ok(_) => panic!("a short translation list must be refused"),
            Err(error) => error,
        };
        assert!(
            matches!(error, GxtbError::DimensionMismatch { .. }),
            "expected DimensionMismatch, got {error:?}"
        );
        // A `-T` map that leaves the image range.
        let error = fock.hermiticity_residual(&[0, 3, 2, 9]).unwrap_err();
        assert!(
            matches!(error, GxtbError::InvalidInput(_)),
            "expected InvalidInput, got {error:?}"
        );
        // A collinear pair of different lengths.
        let error = SpinorImageOperator::from_collinear(&alpha[..3], &beta).unwrap_err();
        assert!(matches!(error, GxtbError::DimensionMismatch { .. }));
    }
}

/// The converged real-space torus blocks of a k-point run: `(F(T), S(T),
/// translations)`, the home row of the block-circulant supercell matrices.
///
/// This is the input to band interpolation (`periodic::interpolate_bands`) and
/// the only supported way out of the crate, because `KpointSpec` itself stays
/// internal. `factors` must be the SAME `kpoint_grid` the run used — the torus
/// geometry is not recorded on the state, and a mismatched grid would extract
/// blocks at the wrong stride and silently produce a plausible wrong band
/// structure, so the layout validation below is not optional.
///
/// `molecule` must be the SUPERCELL the SCF actually ran on.
pub fn kpoint_realspace_blocks(
    state: &GeneratedScfState,
    molecule: &crate::molecule::Molecule,
    factors: [usize; 3],
) -> Result<(Vec<Matrix>, Vec<Matrix>, Vec<[f64; 3]>)> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "k-point real-space blocks require a periodic molecule (cell)".to_string(),
        )
    })?;
    let spec = KpointSpec::from_supercell(cell, factors, state.overlap.nrows())?;
    spec.validate_ao_layout(
        &state.scc_potential.ao_shell,
        &state.shell_atoms,
        molecule.len(),
    )?;
    let fock = state.electronic_state.fock.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("k-point blocks: missing converged Fock".to_string())
    })?;
    let n_cells = spec.n_cells();
    Ok((
        extract_home_row_blocks(fock, spec.nao_prim, n_cells),
        extract_home_row_blocks(&state.overlap, spec.nao_prim, n_cells),
        spec.translations.clone(),
    ))
}

/// Unaliased Gaussian overlap for off-grid band evaluation. The finite BvK
/// overlap blocks contain sums over congruent images; moving each sum to its
/// shortest image preserves grid values but need not preserve positivity
/// between them. Rebuild only the metric from the converged home-cell basis.
/// The Fock interpolation retains the resolution of the SCF grid.
pub(crate) fn kpoint_unaliased_overlap(
    state: &GeneratedScfState,
    molecule: &Molecule,
    factors: [usize; 3],
) -> Result<(Vec<Matrix>, Vec<[f64; 3]>)> {
    let supercell = molecule
        .cell()
        .ok_or_else(|| GxtbError::InvalidInput("unaliased overlap requires a cell".into()))?;
    let spec = KpointSpec::from_supercell(supercell, factors, state.overlap.nrows())?;
    spec.validate_ao_layout(
        &state.scc_potential.ao_shell,
        &state.shell_atoms,
        molecule.len(),
    )?;
    let rows = std::array::from_fn(|a| supercell.vectors()[a].map(|x| x / factors[a] as f64));
    let cell = Lattice::with_periodicity(rows, supercell.periodicity())?;
    let home = Molecule::new(
        molecule.atoms()[..molecule.len() / spec.n_cells()].to_vec(),
        0,
    )?
    .with_cell(cell.clone());
    let shells: Vec<_> = state
        .scc_potential
        .shells
        .iter()
        .filter(|s| s.ao_offset < spec.nao_prim)
        .cloned()
        .collect();
    let blocks =
        build_periodic_overlap_blocks(&home, &cell, &shells, periodic_band_cutoff(&shells))?;
    let mut overlap = blocks.raw_overlap;
    let translations: Vec<_> = blocks.images.iter().map(|i| i.translation).collect();
    let torus = extract_home_row_blocks(&state.overlap, spec.nao_prim, spec.n_cells());
    // Recover the actual diagonal regularizer from this state (including
    // nondefault options), then verify the entire metric on every SCF point.
    let raw_gamma = bloch_matrix(&overlap, &translations, [0.0; 3])?;
    let torus_gamma = bloch_matrix(&torus, &spec.translations, [0.0; 3])?;
    let home_image = blocks
        .images
        .iter()
        .position(|i| i.is_home())
        .ok_or_else(|| GxtbError::InvalidInput("overlap image family has no home cell".into()))?;
    for mu in 0..spec.nao_prim {
        let shift = torus_gamma[(mu, mu)].re - raw_gamma[(mu, mu)].re;
        if !shift.is_finite() || shift < -1.0e-9 {
            return Err(GxtbError::InvalidInput(
                "unaliased overlap does not match the reference metric".into(),
            ));
        }
        overlap[home_image][(mu, mu)] += shift;
    }
    let mut error = 0.0f64;
    for point in &spec.kpoints {
        let exact = bloch_matrix(&overlap, &translations, point.cartesian)?;
        let reference = bloch_matrix(&torus, &spec.translations, point.cartesian)?;
        for row in 0..spec.nao_prim {
            for col in 0..spec.nao_prim {
                error = error.max((exact[(row, col)] - reference[(row, col)]).norm());
            }
        }
    }
    if error > 1.0e-8 {
        return Err(GxtbError::InvalidInput(format!(
            "unaliased overlap differs from the SCF grid metric by {error:.3e}"
        )));
    }
    Ok((overlap, translations))
}

/// [`kpoint_realspace_blocks`] over an EXPLICIT supercell Fock.
///
/// Same validation, same translations, same overlap extraction; the only
/// difference is that the Hamiltonian is supplied rather than read off
/// `electronic_state.fock`. The collinear open-shell response (design §6 stage
/// the periodic open-shell response) needs the `α` and `β` Focks of one state as two block families, and
/// re-implementing the extraction for them would be a second copy of the
/// stride arithmetic that the `validate_ao_layout` check exists to protect.
///
/// `fock` must be the SUPERCELL matrix of the same state and layout —
/// its dimension is checked against the overlap.
///
/// # Errors
/// Everything [`kpoint_realspace_blocks`] refuses, plus a `fock` whose shape
/// does not match the state's overlap.
pub fn kpoint_realspace_blocks_of(
    state: &GeneratedScfState,
    molecule: &crate::molecule::Molecule,
    factors: [usize; 3],
    fock: &Matrix,
) -> Result<(Vec<Matrix>, Vec<Matrix>, Vec<[f64; 3]>)> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "k-point real-space blocks require a periodic molecule (cell)".to_string(),
        )
    })?;
    if fock.nrows() != state.overlap.nrows() || fock.ncols() != state.overlap.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "k-point blocks: supplied Fock".to_string(),
            expected: format!("{}x{}", state.overlap.nrows(), state.overlap.ncols()),
            actual: format!("{}x{}", fock.nrows(), fock.ncols()),
        });
    }
    let spec = KpointSpec::from_supercell(cell, factors, state.overlap.nrows())?;
    spec.validate_ao_layout(
        &state.scc_potential.ao_shell,
        &state.shell_atoms,
        molecule.len(),
    )?;
    let n_cells = spec.n_cells();
    Ok((
        extract_home_row_blocks(fock, spec.nao_prim, n_cells),
        extract_home_row_blocks(&state.overlap, spec.nao_prim, n_cells),
        spec.translations.clone(),
    ))
}
