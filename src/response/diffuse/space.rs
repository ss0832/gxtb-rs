// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The added space, the response operator and its solution.

use super::integrals::{OPERATORS, Shell, matrices};
use super::{DiffuseOptions, DiffuseParameters, invalid};
use crate::formula::{CoulombShell, boys_function_table};
use crate::hessian::cpscf::{OccVirtResponsePropagator, PreparedCpscfKernel};
use crate::integrals::GeneratedScfState;
use crate::matrix::Matrix;
use crate::response::ResponseSolverConfig;
use crate::scf::{EigenDecomposition, generalized_symmetric_eigen};
use crate::{Molecule, Result};
use rayon::prelude::*;
use std::f64::consts::PI;

/// Added combinations whose norm outside the span of the other functions is
/// below this fraction of the largest are dropped.
const METRIC_CUTOFF: f64 = 1.0e-7;

/// Charge (first entry) and dipole of an atom.
pub(super) type Moments = [f64; 4];

/// A response vector: parent virtual by occupied, added by occupied.
#[derive(Clone)]
pub(super) struct Amplitude {
    pub(super) x: Matrix,
    pub(super) z: Matrix,
}

impl Amplitude {
    pub(super) fn dot(&self, other: &Self) -> f64 {
        let part = |a: &Matrix, b: &Matrix| -> f64 {
            a.data().iter().zip(b.data()).map(|(x, y)| x * y).sum()
        };
        part(&self.x, &other.x) + part(&self.z, &other.z)
    }

    pub(super) fn scaled(&self, scale: f64) -> Self {
        Self {
            x: self.x.scaled(scale),
            z: self.z.scaled(scale),
        }
    }

    pub(super) fn add_scaled(&mut self, other: &Self, scale: f64) -> Result<()> {
        self.x.add_scaled_assign(&other.x, scale)?;
        self.z.add_scaled_assign(&other.z, scale)
    }
}

/// Solutions for several right-hand sides.
pub(super) struct Solutions {
    pub(super) amplitudes: Vec<Amplitude>,
    pub(super) iterations: usize,
    pub(super) max_residual: f64,
    pub(super) converged: bool,
}

/// Fixed quantities of the response at one geometry.
pub(super) struct Space {
    pub(super) parent: Vec<Shell>,
    pub(super) added_shells: Vec<Shell>,
    pub(super) origin: [f64; 3],
    pub(super) centers: Vec<[f64; 3]>,
    /// Atom of each parent function.
    pub(super) atom_of: Vec<usize>,
    /// Occupied and virtual orbitals and their energies.
    pub(super) occupied: Matrix,
    pub(super) virtuals: Matrix,
    pub(super) occupied_energies: Vec<f64>,
    pub(super) virtual_energies: Vec<f64>,
    /// Overlap, kinetic and position matrices of the parent functions.
    pub(super) parent_matrices: [Matrix; OPERATORS],
    /// `S_pp⁻¹ S_pd`.
    pub(super) projection: Matrix,
    /// `S_pp^{-1/2}`.
    pub(super) inverse_root: Matrix,
    /// Kinetic and position matrices between the parent and `d⊥`.
    pub(super) kinetic: Matrix,
    pub(super) position: [Matrix; 3],
    /// `κ` of the atom of each parent function.
    pub(super) coupling: Vec<f64>,
    /// `√λ` of each added function.
    pub(super) scale: Vec<f64>,
    /// `S⊥`.
    pub(super) added_metric: Matrix,
    /// Columns that diagonalise the scaled kinetic energy in the metric `S⊥`,
    /// with their energies.
    pub(super) transform: Matrix,
    pub(super) added_energies: Vec<f64>,
    /// Squared widths of the parent and of the added moments by atom.
    pub(super) parent_width2: Vec<f64>,
    pub(super) added_width2: Vec<f64>,
    pub(super) parent_coulomb: f64,
    sources: Vec<Amplitude>,
}

impl Space {
    pub(super) fn new(
        state: &GeneratedScfState,
        options: &DiffuseOptions,
        nuclear: bool,
    ) -> Result<Self> {
        let molecule = &state.scc_potential.molecule;
        let parameters = &options.parameters;
        let parent_shells =
            crate::formula::coulomb::coulomb_basis_from_potential(&state.scc_potential)?;
        let atoms: Vec<usize> = state
            .scc_potential
            .shells
            .iter()
            .map(|s| s.atom_index)
            .collect();
        let parent = parent_shells
            .iter()
            .zip(&atoms)
            .map(|(s, &atom)| Shell::new(s, atom))
            .collect::<Result<Vec<_>>>()?;
        let (added_shells, scale) = added_shells(molecule, parameters)?;
        let n = state.overlap.nrows();
        let m = scale.len();
        let electrons = state
            .electronic_state
            .electron_count
            .ok_or_else(|| invalid("the converged state carries no electron count"))?;
        if electrons == 0 || electrons % 2 != 0 || electrons / 2 > n {
            return Err(invalid(format!(
                "the diffuse response needs doubly occupied orbitals, got {electrons} \
                 electrons in {n} parent functions"
            )));
        }
        crate::memory::admit(
            "the diffuse response",
            required_bytes(n, m, electrons / 2, nuclear),
            options.memory_limit_bytes,
        )?;
        let centers: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
        // The result does not depend on the origin; the middle of the molecule
        // keeps the position integrals small.
        let origin: [f64; 3] = std::array::from_fn(|k| {
            centers.iter().map(|c| c[k]).sum::<f64>() / centers.len() as f64
        });
        let fock = state
            .electronic_state
            .fock
            .as_ref()
            .ok_or_else(|| invalid("the converged state carries no Fock matrix"))?;
        let orbitals =
            OccVirtResponsePropagator::from_converged_restricted(fock, &state.overlap, electrons)?;
        let no = electrons / 2;
        let columns = |range: std::ops::Range<usize>| {
            let mut out = Matrix::zeros(n, range.len());
            for i in 0..n {
                for (j, source) in range.clone().enumerate() {
                    out[(i, j)] = orbitals.orbital_coefficients[(i, source)];
                }
            }
            out
        };
        let occupied = columns(0..no);
        let virtuals = columns(no..n);
        let energies = &orbitals.orbital_energies;

        let mut parent_matrices: [Matrix; OPERATORS] = matrices(&parent, &parent, origin)?;
        // The orbitals are orthonormal in the g-xTB metric, which carries a
        // small constant on the diagonal. Placing the same weight at the
        // nuclei keeps the position matrices independent of the origin.
        let mut function = 0;
        for shell in &parent {
            for _ in shell.functions() {
                let at = (function, function);
                let excess = state.overlap[at] - parent_matrices[0][at];
                for k in 0..3 {
                    parent_matrices[2 + k][at] += excess * (centers[shell.atom][k] - origin[k]);
                }
                function += 1;
            }
        }
        parent_matrices[0] = state.overlap.clone();
        let mixed: [Matrix; OPERATORS] = matrices(&parent, &added_shells, origin)?;
        let (inverse_root, _) = inverse_root(&parent_matrices[0], 0.0)?;
        let projection = inverse_root.mul(&inverse_root.mul(&mixed[0])?)?;
        let outside =
            |k: usize| -> Result<Matrix> { mixed[k].sub(&parent_matrices[k].mul(&projection)?) };
        let kinetic = outside(1)?;
        let position = [outside(2)?, outside(3)?, outside(4)?];
        let [mut metric, mut energy]: [Matrix; 2] = matrices(&added_shells, &added_shells, origin)?;
        // S⊥ = S_dd − S_dp c;  T⊥ = T_dd − T_dp c − cᵀ T_{p⊥}.
        metric.add_scaled_assign(&mixed[0].transpose().mul(&projection)?, -1.0)?;
        energy.add_scaled_assign(&mixed[1].transpose().mul(&projection)?, -1.0)?;
        energy.add_scaled_assign(&projection.transpose().mul(&kinetic)?, -1.0)?;
        for i in 0..m {
            for j in 0..m {
                energy[(i, j)] *= scale[i] * scale[j];
            }
        }
        metric.symmetrize();
        energy.symmetrize();
        let (transform, added_energies) = added_orbitals(&metric, &energy)?;

        let atom_of: Vec<usize> = parent
            .iter()
            .flat_map(|s| s.functions().map(|_| s.atom))
            .collect();
        let element = |atom: usize| parameters.element(molecule.atoms()[atom].atomic_number);
        let coupling = atom_of
            .iter()
            .map(|&a| Ok(element(a)?.coupling))
            .collect::<Result<Vec<_>>>()?;
        let added_width2 = (0..centers.len())
            .map(|a| Ok(element(a)?.width.powi(2)))
            .collect::<Result<Vec<_>>>()?;
        let ratio2 = parameters.parent_width_ratio.powi(2);
        let parent_width2 = added_width2.iter().map(|w| w * ratio2).collect();
        let mut space = Self {
            parent,
            added_shells,
            origin,
            centers,
            atom_of,
            occupied_energies: energies[..no].to_vec(),
            virtual_energies: energies[no..].to_vec(),
            occupied,
            virtuals,
            parent_matrices,
            projection,
            inverse_root,
            kinetic,
            position,
            coupling,
            scale,
            added_metric: metric,
            transform,
            added_energies,
            parent_width2,
            added_width2,
            parent_coulomb: parameters.parent_coulomb,
            sources: Vec::new(),
        };
        space.sources = (0..3)
            .map(|k| {
                space.project(
                    &space.parent_matrices[2 + k].mul(&space.occupied)?,
                    &space.position[k].transpose().mul(&space.occupied)?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(space)
    }

    pub(super) fn added(&self) -> usize {
        self.scale.len()
    }

    /// Shell of each added function.
    pub(super) fn added_shell_of(&self) -> Vec<usize> {
        self.added_shells
            .iter()
            .enumerate()
            .flat_map(|(index, shell)| shell.functions().map(move |_| index))
            .collect()
    }

    /// `S⊥^½ U`, the added orbitals in the symmetrically orthogonalized
    /// functions. Its columns are orthonormal.
    pub(super) fn added_frame(&self) -> Result<Matrix> {
        let m = self.added();
        if m == 0 {
            return Ok(self.transform.clone());
        }
        let eigen = generalized_symmetric_eigen(&self.added_metric, &Matrix::identity(m))?;
        let mut coefficients = eigen.vectors.transpose().mul(&self.transform)?;
        for (row, value) in eigen.values.iter().enumerate() {
            for column in 0..coefficients.ncols() {
                coefficients[(row, column)] *= value.max(0.0).sqrt();
            }
        }
        eigen.vectors.mul(&coefficients)
    }

    pub(super) fn dropped(&self) -> usize {
        self.scale.len() - self.added_energies.len()
    }

    /// Right-hand side of the field along `axis`.
    pub(super) fn source(&self, axis: usize) -> &Amplitude {
        &self.sources[axis]
    }

    /// `4 (Vᵀ parent, Uᵀ added)` of gradients in the function frames.
    pub(super) fn project(&self, parent: &Matrix, added: &Matrix) -> Result<Amplitude> {
        Ok(Amplitude {
            x: self.virtuals.transpose().mul(parent)?.scaled(4.0),
            z: self.transform.transpose().mul(added)?.scaled(4.0),
        })
    }

    /// `Ψ = V X` and `Y = U Z`, the amplitudes in the function frames.
    pub(super) fn expand(&self, amplitude: &Amplitude) -> Result<(Matrix, Matrix)> {
        Ok((
            self.virtuals.mul(&amplitude.x)?,
            self.transform.mul(&amplitude.z)?,
        ))
    }

    /// `P1 = 2 (Ψ C_oᵀ + C_o Ψᵀ)`.
    pub(super) fn density(&self, psi: &Matrix) -> Result<Matrix> {
        let half = psi.mul(&self.occupied.transpose())?;
        let mut out = half.scaled(2.0);
        out.add_scaled_assign(&half.transpose(), 2.0)?;
        Ok(out)
    }

    /// Induced charges and dipoles of the atoms: a parent pair is shared
    /// equally by its two atoms, a parent-added pair belongs to the atom of
    /// the parent function. The dipoles are measured from the nuclei and carry
    /// the sign of the electron.
    pub(super) fn moments(
        &self,
        density: &Matrix,
        transition: &Matrix,
    ) -> (Vec<Moments>, Vec<Moments>) {
        let nat = self.centers.len();
        let mut parent = vec![[0.0; 4]; nat];
        let mut added = vec![[0.0; 4]; nat];
        for (row, &atom) in self.atom_of.iter().enumerate() {
            for column in 0..density.ncols() {
                let p = density[(row, column)];
                let overlap = self.parent_matrices[0][(row, column)] * p;
                parent[atom][0] -= overlap;
                for k in 0..3 {
                    parent[atom][k + 1] -= self.parent_matrices[2 + k][(row, column)] * p
                        - (self.centers[atom][k] - self.origin[k]) * overlap;
                }
            }
            for column in 0..transition.ncols() {
                let q = transition[(row, column)];
                for k in 0..3 {
                    added[atom][k + 1] -= 4.0 * self.position[k][(row, column)] * q;
                }
            }
        }
        (parent, added)
    }

    /// Potentials and field components that the moments create at the parent
    /// and at the added moments.
    pub(super) fn potentials(
        &self,
        parent: &[Moments],
        added: &[Moments],
    ) -> Result<(Vec<Moments>, Vec<Moments>)> {
        let nat = self.centers.len();
        let mut at_parent = vec![[0.0; 4]; nat];
        let mut at_added = vec![[0.0; 4]; nat];
        for a in 0..nat {
            for b in 0..nat {
                let r = std::array::from_fn(|k| self.centers[a][k] - self.centers[b][k]);
                let add = |target: &mut Moments, width2: f64, source: &Moments, scale: f64| {
                    if scale == 0.0 {
                        return Ok(());
                    }
                    let value = potential(&r, &gaussian_coulomb(&r, width2)?, source);
                    for (t, v) in target.iter_mut().zip(value) {
                        *t += scale * v;
                    }
                    Ok::<(), crate::GxtbError>(())
                };
                let (pa, pb) = (self.parent_width2[a], self.parent_width2[b]);
                let (da, db) = (self.added_width2[a], self.added_width2[b]);
                add(&mut at_parent[a], pa + pb, &parent[b], self.parent_coulomb)?;
                add(&mut at_parent[a], pa + db, &added[b], 1.0)?;
                add(&mut at_added[a], da + pb, &parent[b], 1.0)?;
                add(&mut at_added[a], da + db, &added[b], 1.0)?;
            }
            // The added moments have no charge.
            at_added[a][0] = 0.0;
        }
        Ok((at_parent, at_added))
    }

    /// The matrix of the moment potential in the parent functions.
    pub(super) fn parent_potential(&self, potential: &[Moments]) -> Matrix {
        let n = self.atom_of.len();
        // Value of the potential expansion of an atom at the common origin.
        let shifted: Vec<f64> = potential
            .iter()
            .zip(&self.centers)
            .map(|(v, c)| {
                v[0] - (0..3)
                    .map(|k| v[k + 1] * (c[k] - self.origin[k]))
                    .sum::<f64>()
            })
            .collect();
        let mut out = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let (a, b) = (self.atom_of[i], self.atom_of[j]);
                let mut value = (shifted[a] + shifted[b]) * self.parent_matrices[0][(i, j)];
                for k in 0..3 {
                    value += (potential[a][k + 1] + potential[b][k + 1])
                        * self.parent_matrices[2 + k][(i, j)];
                }
                out[(i, j)] = -0.5 * value;
            }
        }
        out
    }

    /// `−Σ_k v_k ∘ r^k_{p⊥}`, the potential between parent and added functions.
    pub(super) fn mixed_potential(&self, potential: &[Moments]) -> Matrix {
        let mut out = Matrix::zeros(self.atom_of.len(), self.added());
        for (row, &atom) in self.atom_of.iter().enumerate() {
            for column in 0..self.added() {
                out[(row, column)] = -(0..3)
                    .map(|k| potential[atom][k + 1] * self.position[k][(row, column)])
                    .sum::<f64>();
            }
        }
        out
    }

    /// `κ ∘ T_{p⊥} Y`.
    pub(super) fn coupled(&self, y: &Matrix) -> Result<Matrix> {
        let mut out = self.kinetic.mul(y)?;
        for (row, k) in self.coupling.iter().enumerate() {
            for column in 0..out.ncols() {
                out[(row, column)] *= k;
            }
        }
        Ok(out)
    }

    /// `T_{⊥p} κ Ψ`.
    fn coupled_back(&self, psi: &Matrix) -> Result<Matrix> {
        let mut weighted = psi.clone();
        for (row, k) in self.coupling.iter().enumerate() {
            for column in 0..weighted.ncols() {
                weighted[(row, column)] *= k;
            }
        }
        self.kinetic.transpose().mul(&weighted)
    }

    fn apply_diagonal(&self, v: &Amplitude, out: &mut Amplitude) {
        for (energies, source, target) in [
            (&self.virtual_energies, &v.x, &mut out.x),
            (&self.added_energies, &v.z, &mut out.z),
        ] {
            for (a, e) in energies.iter().enumerate() {
                for (i, occupied) in self.occupied_energies.iter().enumerate() {
                    target[(a, i)] += 4.0 * (e - occupied) * source[(a, i)];
                }
            }
        }
    }

    /// The one-electron part of `G v`.
    pub(super) fn one_electron(&self, v: &Amplitude) -> Result<Amplitude> {
        let (psi, y) = self.expand(v)?;
        let mut out = self.project(&self.coupled(&y)?, &self.coupled_back(&psi)?)?;
        self.apply_diagonal(v, &mut out);
        Ok(out)
    }

    /// The interaction of the induced density of `Ψ` and `Y`, on the occupied
    /// orbitals: a gradient in the parent and one in the added functions.
    pub(super) fn interaction(
        &self,
        kernel: &PreparedCpscfKernel,
        psi: &Matrix,
        y: &Matrix,
    ) -> Result<(Matrix, Matrix)> {
        let density = self.density(psi)?;
        let (parent, added) = self.moments(&density, &self.occupied.mul(&y.transpose())?);
        let (at_parent, at_added) = self.potentials(&parent, &added)?;
        let mut fock = kernel.apply(&density)?;
        fock.add_assign(&self.parent_potential(&at_parent))?;
        let lower = self
            .mixed_potential(&at_added)
            .transpose()
            .mul(&self.occupied)?;
        Ok((fock.mul(&self.occupied)?, lower))
    }

    /// `G v`.
    pub(super) fn apply(&self, kernel: &PreparedCpscfKernel, v: &Amplitude) -> Result<Amplitude> {
        let (psi, y) = self.expand(v)?;
        let (mut upper, mut lower) = self.interaction(kernel, &psi, &y)?;
        upper.add_assign(&self.coupled(&y)?)?;
        lower.add_assign(&self.coupled_back(&psi)?)?;
        let mut out = self.project(&upper, &lower)?;
        self.apply_diagonal(v, &mut out);
        Ok(out)
    }

    /// The g-xTB response operator alone, on `v.x`.
    pub(super) fn apply_parent(
        &self,
        kernel: &PreparedCpscfKernel,
        v: &Amplitude,
    ) -> Result<Amplitude> {
        let density = self.density(&self.virtuals.mul(&v.x)?)?;
        let mut out = Amplitude {
            x: self
                .virtuals
                .transpose()
                .mul(&kernel.apply(&density)?.mul(&self.occupied)?)?
                .scaled(4.0),
            z: v.z.scaled(0.0),
        };
        self.apply_diagonal(v, &mut out);
        Ok(out)
    }

    pub(super) fn field_responses(
        &self,
        kernel: &PreparedCpscfKernel,
        config: &ResponseSolverConfig,
    ) -> Result<Solutions> {
        self.solve(&self.sources, config, |v| self.apply(kernel, v))
    }

    fn precondition(&self, r: &Amplitude, floor: f64) -> Amplitude {
        let mut out = r.clone();
        for (energies, block) in [
            (&self.virtual_energies, &mut out.x),
            (&self.added_energies, &mut out.z),
        ] {
            for (a, e) in energies.iter().enumerate() {
                for (i, occupied) in self.occupied_energies.iter().enumerate() {
                    block[(a, i)] /= (4.0 * (e - occupied)).max(floor);
                }
            }
        }
        out
    }

    /// Preconditioned conjugate gradients for each right-hand side.
    pub(super) fn solve(
        &self,
        sources: &[Amplitude],
        config: &ResponseSolverConfig,
        operator: impl Fn(&Amplitude) -> Result<Amplitude> + Sync,
    ) -> Result<Solutions> {
        let lowest = self
            .virtual_energies
            .iter()
            .chain(&self.added_energies)
            .copied()
            .fold(f64::INFINITY, f64::min);
        let gap = lowest - self.occupied_energies.last().copied().unwrap_or(0.0);
        if !(gap >= config.min_denominator) {
            return Err(invalid(format!(
                "the diffuse response needs an orbital gap of at least {} Eh, got {gap}",
                config.min_denominator
            )));
        }
        let solved = sources
            .par_iter()
            .map(|b| self.conjugate_gradients(b, config, &operator))
            .collect::<Result<Vec<_>>>()?;
        let mut out = Solutions {
            amplitudes: Vec::with_capacity(solved.len()),
            iterations: 0,
            max_residual: 0.0,
            converged: true,
        };
        for (amplitude, iterations, residual) in solved {
            out.amplitudes.push(amplitude);
            out.iterations += iterations;
            out.max_residual = out.max_residual.max(residual);
            out.converged &= residual < config.tolerance;
        }
        if !out.converged {
            crate::diagnostics::warning_sink::emit(&format!(
                "WARNING [cpscf]: the diffuse response stopped at a relative residual of {:.3e} \
                 (requested {:.1e})",
                out.max_residual, config.tolerance
            ));
        }
        Ok(out)
    }

    fn conjugate_gradients(
        &self,
        b: &Amplitude,
        config: &ResponseSolverConfig,
        operator: &(impl Fn(&Amplitude) -> Result<Amplitude> + Sync),
    ) -> Result<(Amplitude, usize, f64)> {
        let norm = b.dot(b).sqrt();
        let mut solution = b.clone();
        solution.add_scaled(b, -1.0)?;
        // A direction that symmetry forbids leaves rounding noise only.
        if norm < 1.0e-12 {
            return Ok((solution, 0, 0.0));
        }
        let mut residual = b.clone();
        let mut step = self.precondition(&residual, config.preconditioner_floor);
        let mut product = residual.dot(&step);
        let mut relative = 1.0;
        let mut iterations = 0;
        while iterations < config.max_iterations && !(relative < config.tolerance) {
            let image = operator(&step)?;
            let curvature = step.dot(&image);
            if !(curvature > 0.0) {
                return Err(invalid(format!(
                    "the diffuse response of this molecule is not stable: the response operator \
                     has the curvature {curvature:.3e} along a search direction"
                )));
            }
            let length = product / curvature;
            solution.add_scaled(&step, length)?;
            residual.add_scaled(&image, -length)?;
            relative = residual.dot(&residual).sqrt() / norm;
            iterations += 1;
            if !(relative <= config.divergence_factor) {
                return Err(invalid(format!(
                    "the diffuse response diverged: relative residual {relative:.3e} after \
                     {iterations} steps"
                )));
            }
            let conditioned = self.precondition(&residual, config.preconditioner_floor);
            let next = residual.dot(&conditioned);
            let mut direction = conditioned;
            direction.add_scaled(&step, next / product)?;
            step = direction;
            product = next;
        }
        Ok((solution, iterations, relative))
    }
}

/// Bytes of the matrices that are alive together, `None` on overflow.
pub(super) fn required_bytes(n: usize, m: usize, no: usize, nuclear: bool) -> Option<u64> {
    let (n, m, no) = (n as u128, m as u128, no as u128);
    let total = |[nn, nm, mm, vectors]: [u128; 4]| -> Option<u128> {
        let area = |factor: u128, a: u128, b: u128| a.checked_mul(b)?.checked_mul(factor);
        area(nn, n, n)?
            .checked_add(area(nm, n, m)?)?
            .checked_add(area(mm, m, m)?)?
            .checked_add(area(vectors, n + m, no)?)?
            .checked_mul(8)
    };
    let bytes = if nuclear {
        // Also the weights of the six field pairs and the density-like matrices.
        total([68, 50, 22, 48])?
    } else {
        total([20, 14, 8, 24])?
    };
    u64::try_from(bytes).ok()
}

fn added_shells(
    molecule: &Molecule,
    parameters: &DiffuseParameters,
) -> Result<(Vec<Shell>, Vec<f64>)> {
    let mut shells = Vec::new();
    let mut scale = Vec::new();
    for (atom, site) in molecule.atoms().iter().enumerate() {
        for shell in &parameters.element(site.atomic_number)?.shells {
            let gaussian = CoulombShell {
                angular_momentum: shell.angular_momentum,
                center: site.position,
                exponents: vec![shell.exponent],
                coefficients: vec![1.0],
                ao_offset: scale.len(),
            };
            shells.push(Shell::new(&gaussian, atom)?);
            scale.extend(vec![
                shell.kinetic_scale.sqrt();
                2 * shell.angular_momentum + 1
            ]);
        }
    }
    Ok((shells, scale))
}

fn symmetric_eigen(matrix: &Matrix) -> Result<EigenDecomposition> {
    generalized_symmetric_eigen(matrix, &Matrix::identity(matrix.nrows()))
}

/// Symmetric `S^{-1/2}`, and the number of dropped directions.
fn inverse_root(metric: &Matrix, cutoff: f64) -> Result<(Matrix, usize)> {
    let eigen = symmetric_eigen(metric)?;
    let largest = eigen.values.iter().copied().fold(0.0, f64::max);
    let n = metric.nrows();
    let mut scaled = eigen.vectors.clone();
    let mut dropped = 0;
    for (k, &value) in eigen.values.iter().enumerate() {
        let factor = if value > cutoff * largest && value > 0.0 {
            value.powf(-0.25)
        } else {
            dropped += 1;
            0.0
        };
        for i in 0..n {
            scaled[(i, k)] *= factor;
        }
    }
    if cutoff == 0.0 && dropped > 0 {
        return Err(invalid(
            "the parent overlap matrix is not positive definite",
        ));
    }
    Ok((scaled.mul(&scaled.transpose())?, dropped))
}

/// Columns `U` with `Uᵀ S⊥ U = 1` and `Uᵀ E U` diagonal.
fn added_orbitals(metric: &Matrix, energy: &Matrix) -> Result<(Matrix, Vec<f64>)> {
    let m = metric.nrows();
    if m == 0 {
        return Ok((Matrix::zeros(0, 0), Vec::new()));
    }
    let eigen = symmetric_eigen(metric)?;
    let largest = eigen.values.iter().copied().fold(0.0, f64::max);
    let kept: Vec<usize> = (0..m)
        .filter(|&k| eigen.values[k] > METRIC_CUTOFF * largest)
        .collect();
    let mut root = Matrix::zeros(m, kept.len());
    for (column, &k) in kept.iter().enumerate() {
        let factor = eigen.values[k].sqrt().recip();
        for i in 0..m {
            root[(i, column)] = eigen.vectors[(i, k)] * factor;
        }
    }
    let mut reduced = root.transpose().mul(&energy.mul(&root)?)?;
    reduced.symmetrize();
    let levels = symmetric_eigen(&reduced)?;
    Ok((root.mul(&levels.vectors)?, levels.values))
}

/// `B_0 = erf(g r)/r` with `g² = 1/width2`, and `B_{n+1} = −(1/r) dB_n/dr`.
pub(super) fn gaussian_coulomb(r: &[f64; 3], width2: f64) -> Result<[f64; 4]> {
    let g2 = width2.recip();
    let distance2: f64 = r.iter().map(|x| x * x).sum();
    let mut boys = [0.0; 4];
    boys_function_table(3, g2 * distance2, &mut boys)?;
    let mut factor = 2.0 * (g2 / PI).sqrt();
    Ok(boys.map(|f| {
        let value = factor * f;
        factor *= 2.0 * g2;
        value
    }))
}

/// Potential at `r` from the source, and its gradient.
pub(super) fn potential(r: &[f64; 3], b: &[f64; 4], source: &Moments) -> Moments {
    let along: f64 = (0..3).map(|k| source[k + 1] * r[k]).sum();
    let mut out = [source[0] * b[0] + along * b[1], 0.0, 0.0, 0.0];
    for k in 0..3 {
        out[k + 1] = (source[k + 1] - source[0] * r[k]) * b[1] - along * b[2] * r[k];
    }
    out
}
