// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Length-gauge residues of a moving London basis.
//! Its RPA magnetic pole vertex has the static magnetic drive and a frequency
//! times the basis connection. See [Pecul, Ruud and Helgaker](https://doi.org/10.1016/j.cplett.2004.03.008)
//! and [Thorvaldsen et al.](https://doi.org/10.1063/1.2996351).
//!
//! In the pair-midpoint model the anti-Hermitian metric derivative fixes
//! the antisymmetric part of the real connection divided by i. The
//! symmetric part is the symmetric average of the London ket derivative
//! evaluated with the AO dipole integrals. At a pole of the variational
//! RPA the magnetic vertex is `D·g − omega Z·T`, where `T` is that full
//! connection. A coordinate translation changes the two terms oppositely
//! by `omega Z·Lambda` and leaves an electric-dipole cross product whose
//! isotropic contraction vanishes.

use super::{GiaoEcdSpectrum, GiaoEcdState};
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, cpscf_analytic_kernel_apply};
use crate::hessian::cpscf_uhf::{PreparedUcphfKernel, UcphfSystem};
use crate::hessian::metallic::MolecularSmearedState;
use crate::integrals::GeneratedScfState;
use crate::magnetic::field::{LondonPhase, LondonPhaseModel};
use crate::magnetic::full_phase::{FullOperatorFirstOrder, full_operator_first_order};
use crate::magnetic::giao::{MagneticModel, SPEED_OF_LIGHT_AU};
use crate::magnetic::susceptibility::{
    MagneticOperators, ReferenceDensities, antisym_kernel_or_zero,
};
use crate::matrix::Matrix;
use crate::response::dipole::ao_dipole_matrices;
use crate::response::kernel::apply_triplet_kernel;
use crate::response::{TdMethod, TdOptions, TdSpin};
use crate::scf::generalized_symmetric_eigen;
#[cfg(test)]
use faer::Mat;
#[cfg(test)]
use faer::linalg::solvers::Solve;

#[cfg(test)]
mod tests;

#[derive(Debug)]
struct Pole {
    state: GiaoEcdState,
    #[cfg(test)]
    static_vertex_only: f64,
    #[cfg(test)]
    static_weight: [f64; 3],
}

#[cfg(test)]
struct LondonDiagnostics {
    poles: Vec<Pole>,
    /// Cross-check with the static imaginary CPHF on all three field axes.
    static_sum_rule_error: f64,
    detunings: [f64; 4],
    pole_errors: [f64; 4],
    extrapolated_pole_error: f64,
}

struct LondonProblem {
    even: Matrix,
    odd: Matrix,
    electric: [Vec<f64>; 3],
    magnetic: [Vec<f64>; 3],
    connection: [Vec<f64>; 3],
    /// Orbital energy differences of the transitions.
    gaps: Vec<f64>,
    transition_scale: f64,
}

fn expect_symmetric(matrix: &Matrix, name: &str) -> Result<()> {
    let defect = matrix.sub(&matrix.transpose())?.max_abs();
    if defect > 1.0e-10 * matrix.max_abs().max(1.0) {
        return Err(GxtbError::InvalidInput(format!(
            "London ECD {name} is asymmetric by {defect:.6e}"
        )));
    }
    Ok(())
}

fn positive_square_root(matrix: &Matrix, name: &str) -> Result<Matrix> {
    let eig = generalized_symmetric_eigen(matrix, &Matrix::identity(matrix.nrows()))?;
    if eig.values[0] <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "London ECD {name} must be positive, got lowest eigenvalue {:.6e}",
            eig.values[0]
        )));
    }
    let mut scaled = eig.vectors.clone();
    for row in 0..scaled.nrows() {
        for (col, value) in eig.values.iter().enumerate() {
            scaled[(row, col)] *= value.sqrt();
        }
    }
    scaled.mul_transpose(&eig.vectors)
}

// Independent off-resonant linear response in the two parity components.
// Inverting the coupled matrix avoids the square-root transformation and
// its eigenvectors. Near an isolated pole, multiplying by omega_n² - w²
// extracts its residue with smooth contamination from the other poles.
#[cfg(test)]
fn direct_response(
    even: &Matrix,
    odd: &Matrix,
    electric: &[Vec<f64>; 3],
    magnetic: &[Vec<f64>; 3],
    connection: &[Vec<f64>; 3],
    omega: f64,
) -> f64 {
    let n = even.nrows();
    let matrix = Mat::from_fn(2 * n, 2 * n, |row, column| match (row < n, column < n) {
        (true, true) => even[(row, column)],
        (false, false) => odd[(row - n, column - n)],
        _ if row == column + n || column == row + n => -omega,
        _ => 0.0,
    });
    let rhs = Mat::from_fn(2 * n, 3, |row, axis| {
        if row < n {
            -omega * connection[axis][row]
        } else {
            magnetic[axis][row - n]
        }
    });
    let response = matrix.partial_piv_lu().solve(&rhs);
    let mut trace = 0.0;
    for axis in 0..3 {
        for row in 0..n {
            trace += electric[axis][row] * response[(row, axis)];
        }
    }
    2.0 * trace / omega
}

fn ecd_operators(
    state: &GeneratedScfState,
    reference: &ReferenceDensities<'_>,
    phase: LondonPhaseModel,
) -> Result<FullOperatorFirstOrder> {
    match phase {
        LondonPhaseModel::FullOperator => full_operator_first_order(state, reference),
        LondonPhaseModel::PairMidpoint => {
            let operators = MagneticOperators::build(
                state,
                &state.scc_options,
                MagneticModel::LondonPhasePlusTmag,
                reference,
            )?;
            Ok(FullOperatorFirstOrder {
                sigma: operators.sigma,
                phi: operators.phi,
                shell_charges: operators.shell_charges,
            })
        }
    }
}

/// The orbitals of one spin channel with the occupations of its ensemble.
struct Channel {
    coefficients: Matrix,
    energies: Vec<f64>,
    occupations: Vec<f64>,
}

impl Channel {
    fn to_mo(&self, matrix: &Matrix) -> Result<Matrix> {
        self.coefficients
            .transpose_mul(&matrix.mul(&self.coefficients)?)
    }

    fn to_ao(&self, matrix: &Matrix) -> Result<Matrix> {
        self.coefficients
            .mul(matrix)?
            .mul_transpose(&self.coefficients)
    }
}

impl From<OccVirtResponsePropagator> for Channel {
    fn from(state: OccVirtResponsePropagator) -> Self {
        Self {
            occupations: state.occupations.iter().copied().collect(),
            coefficients: state.orbital_coefficients,
            energies: state.orbital_energies,
        }
    }
}

impl From<&MolecularSmearedState> for Channel {
    fn from(state: &MolecularSmearedState) -> Self {
        Self {
            coefficients: state.coefficients().clone(),
            energies: state.energies().to_vec(),
            occupations: state.occupations().to_vec(),
        }
    }
}

/// One transition `lower -> upper` of the reference ensemble.
struct Pair {
    channel: usize,
    lower: usize,
    upper: usize,
    /// `sqrt((f_lower - f_upper) / f_max)`: one for an occupied-virtual pair.
    weight: f64,
    gap: f64,
}

/// Transitions carrying less than this fraction of a full occupation
/// difference are left out: they are the numerical tail of the Fermi filling
/// and would only add dark poles at orbital energy differences.
const OCCUPATION_FLOOR: f64 = 1.0e-10;

fn channels(state: &GeneratedScfState) -> Result<Vec<Channel>> {
    let electronic = &state.electronic_state;
    let missing =
        |what: &str| GxtbError::InvalidInput(format!("London ECD needs the converged {what}"));
    let overlap = &state.scc_potential.overlap;
    let kt = state.scc_options.resolved_electronic_kt();
    if state.unrestricted_scf.is_some() {
        let alpha = electronic
            .alpha_fock
            .as_ref()
            .ok_or_else(|| missing("alpha Fock"))?;
        let beta = electronic
            .beta_fock
            .as_ref()
            .ok_or_else(|| missing("beta Fock"))?;
        let counts = [
            electronic
                .alpha_electron_count
                .ok_or_else(|| missing("alpha electron count"))?,
            electronic
                .beta_electron_count
                .ok_or_else(|| missing("beta electron count"))?,
        ];
        if kt != 0.0 {
            return [(alpha, counts[0]), (beta, counts[1])]
                .into_iter()
                .map(|(fock, electrons)| {
                    Ok(Channel::from(&MolecularSmearedState::from_converged_spin(
                        fock, overlap, electrons, kt,
                    )?))
                })
                .collect();
        }
        let system = UcphfSystem::from_converged(alpha, beta, overlap, counts[0], counts[1])?;
        Ok(vec![system.alpha.into(), system.beta.into()])
    } else {
        let fock = electronic.fock.as_ref().ok_or_else(|| missing("Fock"))?;
        let electrons = electronic
            .electron_count
            .ok_or_else(|| missing("electron count"))?;
        Ok(vec![if kt != 0.0 {
            Channel::from(&MolecularSmearedState::from_converged_restricted(
                fock, overlap, electrons, kt,
            )?)
        } else {
            OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electrons)?.into()
        }])
    }
}

fn ensemble_pairs(channels: &[Channel], capacity: f64, minimum_gap: f64) -> Result<Vec<Pair>> {
    let mut pairs = Vec::new();
    for (channel, orbitals) in channels.iter().enumerate() {
        // Occupied index first, so a cold reference keeps the ordinary
        // occupied-virtual layout.
        for (lower, &f) in orbitals.occupations.iter().enumerate() {
            for (upper, &g) in orbitals.occupations.iter().enumerate().skip(lower + 1) {
                let fraction = (f - g) / capacity;
                if fraction <= OCCUPATION_FLOOR {
                    continue;
                }
                let gap = orbitals.energies[upper] - orbitals.energies[lower];
                if !(gap.is_finite() && gap > minimum_gap) {
                    let spin = match (channels.len(), channel) {
                        (1, _) => "orbital",
                        (_, 0) => "alpha",
                        _ => "beta",
                    };
                    return Err(GxtbError::InvalidInput(format!(
                        "London ECD needs a resolved {spin} gap; found {gap:.6e} hartree"
                    )));
                }
                pairs.push(Pair {
                    channel,
                    lower,
                    upper,
                    weight: fraction.sqrt(),
                    gap,
                });
            }
        }
    }
    if pairs.is_empty() {
        return Err(GxtbError::InvalidInput(
            "London ECD needs occupied and virtual orbitals".into(),
        ));
    }
    Ok(pairs)
}

/// The response matrices and drives over the ensemble transitions.
///
/// With occupations `f`, a transition `q -> p` of weight `n = f_q - f_p`
/// carries the density amplitude `n V_pq`, where `V` is the rotation of the
/// ket orbital `q`. The moving metric fixes the remaining part
/// `-f_p Sigma_pq`. Scaling the amplitudes by `sqrt(n)` makes both parity
/// blocks symmetric, `gap + sqrt(n) K sqrt(n)`. At zero temperature these are
/// the usual occupied-virtual equations.
fn assemble(
    state: &mut GeneratedScfState,
    phase: LondonPhaseModel,
    spin: TdSpin,
    minimum_gap: f64,
) -> Result<LondonProblem> {
    let options = state.scc_options.clone();
    let open = state.unrestricted_scf.is_some();
    let base = if open {
        let electronic = &state.electronic_state;
        let missing =
            |what: &str| GxtbError::InvalidInput(format!("London ECD needs the converged {what}"));
        vec![
            electronic
                .alpha_density
                .clone()
                .ok_or_else(|| missing("alpha density"))?,
            electronic
                .beta_density
                .clone()
                .ok_or_else(|| missing("beta density"))?,
        ]
    } else {
        vec![state.scf.density.clone()]
    };
    let reference = match base.as_slice() {
        [alpha, beta] => ReferenceDensities::Unrestricted { alpha, beta },
        _ => ReferenceDensities::Restricted(&base[0]),
    };
    let operators = ecd_operators(state, &reference, phase)?;
    let channels = channels(state)?;
    // Occupation capacity of an orbital, and the factor of the same-spin
    // exchange functional `2 E_x[P^sigma]` in the open-shell energy.
    let (capacity, exchange_scale) = if open { (1.0, 2.0) } else { (2.0, 1.0) };
    let pairs = ensemble_pairs(&channels, capacity, minimum_gap)?;
    let n = pairs.len();
    let project = |pairs: &[Pair], images: &[Matrix]| -> Vec<f64> {
        pairs
            .iter()
            .map(|p| p.weight * images[p.channel][(p.upper, p.lower)])
            .collect()
    };
    let transition = |pair: &Pair, parity: f64| -> Result<Matrix> {
        let orbitals = &channels[pair.channel];
        let size = orbitals.energies.len();
        let mut density = Matrix::zeros(size, size);
        density[(pair.upper, pair.lower)] = capacity * pair.weight;
        density[(pair.lower, pair.upper)] = parity * capacity * pair.weight;
        orbitals.to_ao(&density)
    };

    // The imaginary sector carries the exchange alone and is spin diagonal.
    let odd_kernel = |density: &Matrix| -> Result<Matrix> {
        Ok(
            antisym_kernel_or_zero(&state.scc_potential, &operators.shell_charges, density)?
                .scaled(exchange_scale),
        )
    };
    let mut odd = Matrix::zeros(n, n);
    for (column, pair) in pairs.iter().enumerate() {
        let image = channels[pair.channel].to_mo(&odd_kernel(&transition(pair, -1.0)?)?)?;
        for (row, target) in pairs.iter().enumerate() {
            if target.channel == pair.channel {
                odd[(row, column)] = target.weight * image[(target.upper, target.lower)];
            }
        }
        odd[(column, column)] += pair.gap;
    }

    let (electric_ao, connection_ao) = electric_connection(state, &operators.sigma)?;
    let mut electric = [(); 3].map(|_| vec![0.0; n]);
    let mut magnetic = [(); 3].map(|_| vec![0.0; n]);
    let mut connection = [(); 3].map(|_| vec![0.0; n]);
    // `r` and `L` do not act on spin, so a triplet has no moments at all.
    if spin == TdSpin::Singlet {
        for axis in 0..3 {
            let mut drives = Vec::with_capacity(channels.len());
            for (index, orbitals) in channels.iter().enumerate() {
                let sigma = orbitals.to_mo(&operators.sigma[axis])?;
                let size = orbitals.energies.len();
                let mut metric = Matrix::zeros(size, size);
                for p in 0..size {
                    for q in 0..p {
                        let value = -orbitals.occupations[p] * sigma[(p, q)];
                        metric[(p, q)] = value;
                        metric[(q, p)] = -value;
                    }
                }
                let mut drive = operators.phi[index][axis].clone();
                drive.add_assign(&odd_kernel(&orbitals.to_ao(&metric)?)?)?;
                let mut drive = orbitals.to_mo(&drive)?;
                for p in 0..size {
                    for q in 0..p {
                        drive[(p, q)] -= orbitals.energies[q] * sigma[(p, q)];
                    }
                }
                drives.push(drive);
            }
            let images = |operator: &Matrix| -> Result<Vec<Matrix>> {
                channels.iter().map(|c| c.to_mo(operator)).collect()
            };
            magnetic[axis] = project(&pairs, &drives);
            electric[axis] = project(&pairs, &images(&electric_ao[axis])?);
            connection[axis] = project(&pairs, &images(&connection_ao[axis])?);
        }
    }

    let mut even = Matrix::zeros(n, n);
    let densities = pairs
        .iter()
        .map(|pair| transition(pair, 1.0))
        .collect::<Result<Vec<_>>>()?;
    let mut fill = |column: usize, images: &[Matrix]| -> Result<()> {
        let images = channels
            .iter()
            .zip(images)
            .map(|(c, image)| c.to_mo(image))
            .collect::<Result<Vec<_>>>()?;
        for (row, value) in project(&pairs, &images).into_iter().enumerate() {
            even[(row, column)] = value;
        }
        even[(column, column)] += pairs[column].gap;
        Ok(())
    };
    if let [alpha, beta] = base.as_slice() {
        let kernel = PreparedUcphfKernel::new(
            &state.electronic_state,
            &mut state.scc_potential,
            &options,
            alpha,
            beta,
        )?;
        let zero = Matrix::zeros(alpha.nrows(), alpha.ncols());
        for (column, (pair, density)) in pairs.iter().zip(&densities).enumerate() {
            let (a, b) = if pair.channel == 0 {
                kernel.apply(density, &zero)?
            } else {
                kernel.apply(&zero, density)?
            };
            fill(column, &[a, b])?;
        }
    } else {
        for (column, density) in densities.iter().enumerate() {
            let image = match spin {
                TdSpin::Singlet => cpscf_analytic_kernel_apply(
                    &state.electronic_state,
                    &mut state.scc_potential,
                    &options,
                    density,
                )?,
                TdSpin::Triplet => {
                    apply_triplet_kernel(&state.electronic_state, &state.scc_potential, density)?
                        .scaled(0.5)
                }
            };
            fill(column, &[image])?;
        }
    }
    expect_symmetric(&even, "even-sector matrix")?;
    expect_symmetric(&odd, "odd-sector matrix")?;
    even.symmetrize();
    odd.symmetrize();
    Ok(LondonProblem {
        even,
        odd,
        gaps: pairs.iter().map(|p| p.gap).collect(),
        electric,
        magnetic,
        connection,
        transition_scale: capacity.sqrt(),
    })
}

fn electric_connection(
    state: &GeneratedScfState,
    sigma: &[Matrix; 3],
) -> Result<([Matrix; 3], [Matrix; 3])> {
    // The shared dipole builder already shifts each pair moment using
    // the SCF overlap, including its diagonal regularization.
    let electric = ao_dipole_matrices(&state.scc_potential)?;
    let centres = LondonPhase::new(
        &state.scc_potential,
        [0.0; 3],
        LondonPhaseModel::PairMidpoint,
    )?
    .ao_center;
    let mut connection = sigma.clone();
    for (axis, tau) in connection.iter_mut().enumerate() {
        let b = (axis + 1) % 3;
        let c = (axis + 2) % 3;
        *tau = tau.scaled(0.5);
        for (mu, left) in centres.iter().enumerate() {
            for (nu, right) in centres.iter().enumerate() {
                let centre_b = 0.5 * (left[b] + right[b]);
                let centre_c = 0.5 * (left[c] + right[c]);
                tau[(mu, nu)] -= (centre_b * electric[c][(mu, nu)]
                    - centre_c * electric[b][(mu, nu)])
                    / (2.0 * SPEED_OF_LIGHT_AU);
            }
        }
    }
    Ok((electric, connection))
}

fn solve(problem: &LondonProblem, requested: usize) -> Result<(Vec<Pole>, f64)> {
    let LondonProblem {
        even,
        odd,
        electric,
        magnetic,
        connection,
        ..
    } = problem;
    let n = even.nrows();
    let sqrt_odd = positive_square_root(odd, "odd-sector matrix")?;
    let omega2 = sqrt_odd.mul(even)?.mul(&sqrt_odd)?;
    let solution = generalized_symmetric_eigen(&omega2, &Matrix::identity(n))?;
    if solution.values[0] <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "London ECD RPA instability: smallest omega² = {:.6e}",
            solution.values[0]
        )));
    }
    let z_vectors = sqrt_odd.mul(&solution.vectors)?;
    let d_vectors = even.mul(&z_vectors)?;
    let mut max_residual = 0.0_f64;
    let mut poles = Vec::with_capacity(requested.min(n));
    for (root, &value) in solution.values.iter().take(requested).enumerate() {
        let omega = value.sqrt();
        let mut electric_dipole = [0.0; 3];
        let mut magnetic_vertex = [0.0; 3];
        #[cfg(test)]
        let mut static_vertex_only = 0.0;
        #[cfg(test)]
        let mut static_weight = [0.0; 3];
        for axis in 0..3 {
            let x = (0..n)
                .map(|p| electric[axis][p] * z_vectors[(p, root)])
                .sum::<f64>()
                / omega.sqrt();
            let y = (0..n)
                .map(|p| magnetic[axis][p] * d_vectors[(p, root)])
                .sum::<f64>()
                / (omega * omega.sqrt());
            let t = (0..n)
                .map(|p| connection[axis][p] * z_vectors[(p, root)])
                .sum::<f64>()
                / omega.sqrt();
            electric_dipole[axis] = problem.transition_scale * x;
            magnetic_vertex[axis] = problem.transition_scale * (y - omega * t);
            #[cfg(test)]
            {
                static_weight[axis] = y * y / omega;
                static_vertex_only += problem.transition_scale.powi(2) * x * y;
            }
        }
        // D = (A+B) Z / omega by construction. Reconstruct the other
        // equation in the original parity basis to measure the pole residual.
        let mut residual_squared = 0.0;
        let mut norm_squared = 0.0;
        for row in 0..n {
            let lhs = (0..n)
                .map(|col| odd[(row, col)] * d_vectors[(col, root)])
                .sum::<f64>()
                / omega;
            residual_squared += (lhs - omega * z_vectors[(row, root)]).powi(2);
            norm_squared +=
                z_vectors[(row, root)].powi(2) + (d_vectors[(row, root)] / omega).powi(2);
        }
        max_residual = max_residual.max((residual_squared / norm_squared).sqrt());
        poles.push(Pole {
            state: GiaoEcdState::new(omega, electric_dipole, magnetic_vertex),
            #[cfg(test)]
            static_vertex_only,
            #[cfg(test)]
            static_weight,
        });
    }
    Ok((poles, max_residual))
}

/// Poles of the Tamm-Dancoff matrix with the gauge-covariant magnetic moment.
///
/// The exact transition moment obeys
/// `<n|dH/dB|0> = -omega <n|d0/dB>`. The right-hand side is
/// `-omega X.(V + T)`: `V` is the static rotation, `(A - B) V = -g`, and `T`
/// is the AO connection. In the full RPA this is identical to `D.g - omega
/// Z.T` with `X + Y` in place of `X`. The left-hand side `X.g` is not
/// equivalent once `B` is dropped: a translation of the molecule adds
/// `X.(A - B - omega) Lambda` to it, whereas `V + T` only gains an
/// electric-dipole cross product that is orthogonal to the electric moment.
fn solve_tda(
    problem: &LondonProblem,
    requested: usize,
    antisymmetric_exchange: bool,
) -> Result<(Vec<Pole>, f64)> {
    let n = problem.even.nrows();
    let mut matrix = problem.even.clone();
    if antisymmetric_exchange {
        matrix.add_assign(&problem.odd)?;
    } else {
        for (index, gap) in problem.gaps.iter().enumerate() {
            matrix[(index, index)] += gap;
        }
    }
    let matrix = matrix.scaled(0.5);
    let rotation = static_rotation(problem)?;
    let solution = generalized_symmetric_eigen(&matrix, &Matrix::identity(n))?;
    if solution.values[0] <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "London ECD TDA instability: lowest excitation = {:.6e}",
            solution.values[0]
        )));
    }
    let mut poles = Vec::with_capacity(requested.min(n));
    let mut max_residual = 0.0_f64;
    for (root, &omega) in solution.values.iter().take(requested).enumerate() {
        let vector: Vec<f64> = (0..n).map(|p| solution.vectors[(p, root)]).collect();
        let residual = (0..n)
            .map(|p| {
                let image: f64 = (0..n).map(|q| matrix[(p, q)] * vector[q]).sum();
                (image - omega * vector[p]).powi(2)
            })
            .sum::<f64>()
            .sqrt();
        max_residual = max_residual.max(residual);
        let contract = |values: &[f64]| -> f64 {
            problem.transition_scale * values.iter().zip(&vector).map(|(a, x)| a * x).sum::<f64>()
        };
        let electric_dipole = std::array::from_fn(|axis| contract(&problem.electric[axis]));
        let magnetic_vertex = std::array::from_fn(|axis| {
            -omega * (contract(&rotation[axis]) + contract(&problem.connection[axis]))
        });
        poles.push(Pole {
            state: GiaoEcdState::new(omega, electric_dipole, magnetic_vertex),
            #[cfg(test)]
            static_vertex_only: 0.0,
            #[cfg(test)]
            static_weight: [0.0; 3],
        });
    }
    Ok((poles, max_residual))
}

/// `V` of `(A - B) V = -g` for the three field axes.
fn static_rotation(problem: &LondonProblem) -> Result<[Vec<f64>; 3]> {
    let n = problem.odd.nrows();
    let eigen = generalized_symmetric_eigen(&problem.odd, &Matrix::identity(n))?;
    if eigen.values[0] <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "London ECD odd-sector matrix must be positive, got lowest eigenvalue {:.6e}",
            eigen.values[0]
        )));
    }
    Ok(problem.magnetic.each_ref().map(|drive| {
        let mut out = vec![0.0; n];
        for (root, value) in eigen.values.iter().enumerate() {
            let weight = -(0..n)
                .map(|p| eigen.vectors[(p, root)] * drive[p])
                .sum::<f64>()
                / value;
            for (p, x) in out.iter_mut().enumerate() {
                *x += weight * eigen.vectors[(p, root)];
            }
        }
        out
    }))
}

/// All triplet roots of a closed-shell reference and their residual.
pub(in crate::magnetic) fn triplet_roots(
    state: &mut GeneratedScfState,
    method: TdMethod,
    antisymmetric_exchange: bool,
) -> Result<(Vec<f64>, f64)> {
    let problem = assemble(state, LondonPhaseModel::PairMidpoint, TdSpin::Triplet, 0.0)?;
    let n = problem.even.nrows();
    let (poles, residual) = match method {
        TdMethod::Rpa => solve(&problem, n)?,
        TdMethod::Tda => solve_tda(&problem, n, antisymmetric_exchange)?,
    };
    Ok((
        poles.into_iter().map(|pole| pole.state.omega).collect(),
        residual,
    ))
}

pub(super) fn spectrum(
    state: &mut GeneratedScfState,
    td: &TdOptions,
    phase: LondonPhaseModel,
) -> Result<GiaoEcdSpectrum> {
    let open = state.unrestricted_scf.is_some();
    let minimum_gap = if open {
        crate::response::ResponseSolverConfig::default().min_denominator
    } else {
        0.0
    };
    let problem = assemble(state, phase, td.spin, minimum_gap)?;
    let (poles, max_residual) = match td.method {
        TdMethod::Rpa => solve(&problem, td.n_states)?,
        TdMethod::Tda => solve_tda(&problem, td.n_states, td.include_antisym_exchange)?,
    };
    let converged = max_residual <= td.tolerance;
    let mut warnings = Vec::new();
    if !converged {
        warnings.push(format!(
            "WARNING [london-ecd]: {} pole residual {max_residual:.3e} exceeds the requested tolerance {:.3e}",
            match td.method {
                TdMethod::Rpa => "RPA",
                TdMethod::Tda => "TDA",
            },
            td.tolerance
        ));
    }
    if td.spin == TdSpin::Triplet {
        warnings.push(
            "MODEL [london-ecd] triplet roots: r and L do not act on spin, so every moment and \
             rotatory strength is an exact spin-selection zero"
                .into(),
        );
    }
    let kt = state.scc_options.resolved_electronic_kt();
    if kt != 0.0 {
        warnings.push(format!(
            "MODEL [london-ecd] response at the fixed Fermi occupations of kT = {kt:.6e} Eh; \
             transitions between partly filled orbitals are included"
        ));
    }
    Ok(GiaoEcdSpectrum {
        reference: match (open, td.spin) {
            (true, _) => "collinear spin-conserving",
            (false, TdSpin::Singlet) => "singlet",
            (false, TdSpin::Triplet) => "triplet",
        },
        method: td.method,
        phase_model: match phase {
            LondonPhaseModel::PairMidpoint => "pair-midpoint",
            LondonPhaseModel::FullOperator => "full-operator",
        },
        states: poles.into_iter().map(|pole| pole.state).collect(),
        converged,
        max_residual,
        excitation_space_dim: problem.even.nrows(),
        warnings,
    })
}

/// `-g.V` from the iterative imaginary CPHF on the three field axes.
#[cfg(test)]
fn static_sum(state: &GeneratedScfState, problem: &LondonProblem) -> Result<[f64; 3]> {
    use crate::magnetic::susceptibility::ImaginarySector;
    use crate::response::tda::OvSpace;
    let operators = ecd_operators(
        state,
        &ReferenceDensities::Restricted(&state.scf.density),
        LondonPhaseModel::PairMidpoint,
    )?;
    let config = crate::response::ResponseSolverConfig {
        tolerance: 1.0e-12,
        ..Default::default()
    };
    let sector = ImaginarySector::new(state, operators.shell_charges, config)?;
    let space = OvSpace::from_propagator(sector.propagator());
    let mut out = [0.0; 3];
    for axis in 0..3 {
        let response = sector.solve(
            &operators.phi[0][axis],
            Some(&operators.sigma[axis]),
            "London ECD static sum rule",
        )?;
        assert!(response.converged, "{:?}", response.warnings);
        out[axis] = -problem.magnetic[axis]
            .iter()
            .zip(space.flatten(&response.amplitude))
            .map(|(lhs, rhs)| lhs * rhs)
            .sum::<f64>();
    }
    Ok(out)
}

#[cfg(test)]
fn london_poles(state: &mut GeneratedScfState) -> Result<LondonDiagnostics> {
    let problem = assemble(state, LondonPhaseModel::PairMidpoint, TdSpin::Singlet, 0.0)?;
    let (poles, _) = solve(&problem, problem.even.nrows())?;
    let static_response = static_sum(state, &problem)?;
    let static_sum = std::array::from_fn::<_, 3, _>(|axis| {
        poles
            .iter()
            .map(|pole| pole.static_weight[axis])
            .sum::<f64>()
    });
    let static_sum_rule_error = static_sum
        .iter()
        .zip(static_response)
        .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0e-16))
        .fold(0.0, f64::max);
    let dominant = poles[..4]
        .iter()
        .max_by(|a, b| {
            a.state
                .rotatory_length_giao
                .abs()
                .total_cmp(&b.state.rotatory_length_giao.abs())
        })
        .expect("four states on the fixture");
    let spacing = poles
        .iter()
        .filter(|other| !std::ptr::eq(*other, dominant))
        .map(|other| (dominant.state.omega - other.state.omega).abs())
        .fold(dominant.state.omega, f64::min);
    let detunings = [0.05, 0.025, 0.0125, 0.00625].map(|factor| factor * spacing);
    let estimates = detunings.map(|step| {
        let estimate = |sign| {
            let omega = dominant.state.omega + sign * step;
            (dominant.state.omega.powi(2) - omega * omega)
                * direct_response(
                    &problem.even,
                    &problem.odd,
                    &problem.electric,
                    &problem.magnetic,
                    &problem.connection,
                    omega,
                )
        };
        (estimate(1.0) + estimate(-1.0)) * 0.5
    });
    let scale = dominant.state.rotatory_length_giao.abs();
    let pole_errors = estimates.map(|r| (r - dominant.state.rotatory_length_giao).abs() / scale);
    let extrapolated_pole_error =
        ((4.0 * estimates[3] - estimates[2]) / 3.0 - dominant.state.rotatory_length_giao).abs()
            / scale;
    Ok(LondonDiagnostics {
        poles,
        static_sum_rule_error,
        detunings,
        pole_errors,
        extrapolated_pole_error,
    })
}

#[cfg(test)]
#[test]
fn time_dependent_london_connection_makes_the_scalar_residue_covariant() {
    use crate::GxtbCalculator;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule = super::tests::hydrogen_peroxide_90();
    let mut options = crate::GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = 1e-13;
    options.scf.density_tolerance = 1e-11;
    options.scf.residual_tolerance = 1e-11;
    let calculate = |molecule: &Molecule| {
        let mut state = calculator
            .generate_scf_state(molecule, options.clone())
            .unwrap();
        london_poles(&mut state).unwrap()
    };
    let base = calculate(&molecule);
    let scale = base.poles[..4]
        .iter()
        .map(|p| p.state.rotatory_length_giao.abs())
        .fold(0.0, f64::max);
    assert!(scale > 1.0e-6);
    assert!(
        base.static_sum_rule_error < 1.0e-8,
        "{}",
        base.static_sum_rule_error
    );
    println!(
        "London ECD direct parity resolvent detunings {:?} Eh, relative errors {:?}, Richardson {:.3e}",
        base.detunings, base.pole_errors, base.extrapolated_pole_error
    );
    assert!((3.5..=4.5).contains(&(base.pole_errors[0] / base.pole_errors[1])));
    assert!(base.extrapolated_pole_error < 1.0e-6);
    for shift in [[0.37, -1.21, 0.83], [1.3, 0.27, -0.42]] {
        let atoms: Vec<Atom> = molecule
            .atoms()
            .iter()
            .cloned()
            .map(|mut atom| {
                for (r, delta) in atom.position.iter_mut().zip(shift) {
                    *r += delta;
                }
                atom
            })
            .collect();
        let moved = calculate(&Molecule::new(atoms, 0).unwrap());
        let mut worst = 0.0_f64;
        let mut static_worst = 0.0_f64;
        for (a, b) in base.poles[..4].iter().zip(&moved.poles) {
            assert!((a.state.omega - b.state.omega).abs() < 1.0e-8);
            worst = worst
                .max((a.state.rotatory_length_giao - b.state.rotatory_length_giao).abs() / scale);
            static_worst =
                static_worst.max((a.static_vertex_only - b.static_vertex_only).abs() / scale);
        }
        println!(
            "London ECD H2O2 shift {shift:?}, scale {scale:.6e}, relative {worst:.6e}, \
                  static vertex only {static_worst:.6e}, static sum-rule relative error {:.3e}",
            base.static_sum_rule_error
        );
        assert!(worst < 1.0e-8);
        assert!(static_worst > 1.0e-3);
    }
    let reflected = molecule
        .atoms()
        .iter()
        .cloned()
        .map(|mut atom| {
            atom.position[1] = -atom.position[1];
            atom
        })
        .collect();
    let mirror = calculate(&Molecule::new(reflected, 0).unwrap());
    let reflection_error = base.poles[..4]
        .iter()
        .zip(&mirror.poles)
        .map(|(a, b)| (a.state.rotatory_length_giao + b.state.rotatory_length_giao).abs() / scale)
        .fold(0.0, f64::max);
    println!("London ECD H2O2 reflection residual {reflection_error:.6e}");
    assert!(reflection_error < 1.0e-8);
}
