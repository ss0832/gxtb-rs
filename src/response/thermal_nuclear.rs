// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Second Cartesian derivatives of the equilibrated conductor density.
//!
//! In the reference MO basis the displaced metric is M = C^T S(R) C.
//! The symmetric inverse square root U = M^(-1/2) puts the displaced
//! Fock in an orthonormal frame. The matrix Fermi function is differentiated
//! there at fixed spin particle numbers, then the two U factors return the
//! result to the moving AO basis.
//! [Mermin](https://doi.org/10.1103/PhysRev.137.A1441) ·
//! [Rubensson](https://doi.org/10.1137/23M1580589) ·
//! [Gerratt and Mills](https://doi.org/10.1063/1.1670299).

use super::{Channel, DensityFunctional, Known, MolecularFunctional, Reference, missing_state};
use crate::hessian::fock_geometry::{
    analytic_fock_geometry_derivatives_all, analytic_spin_fock_geometry_derivatives,
};
use crate::jet::builder::CartesianOverlapSeed;
use crate::matrix::Matrix;
use crate::response::ResponseSolverConfig;
use crate::response::kernel_jet::FrozenKernelJet;
use crate::response::solver::{ResponseReport, SolveSummary};
use crate::{GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Molecule, Result};

struct SpinReference {
    c: Matrix,
    cts: Matrix,
    occupation: Matrix,
    fock: Matrix,
}

struct SpinLeg {
    fock: Matrix,
    reduced_fock: Matrix,
    inverse_root: Matrix,
    density: Matrix,
}

struct NuclearLeg {
    ao: Vec<Matrix>,
    orthonormal: Vec<SpinLeg>,
}

/// The known terms of one second-order density, per spin.
struct PairSources {
    /// Second-order density terms fixed by the first-order response (AO).
    known: Vec<Matrix>,
    /// Frozen second-order Fock source without the kernel image of `known`.
    fock: Vec<Matrix>,
    overlap: Matrix,
}

/// `P^λ = χ[h]` for a fixed one-electron operator, with `h + K[P^λ]`.
pub(crate) struct AdjointResponse {
    density: Vec<Matrix>,
    dressed: Vec<Matrix>,
    pub summary: SolveSummary,
    pub warnings: Vec<String>,
}

pub(crate) struct NuclearResponse {
    density: Matrix,
    spin_density: Vec<Matrix>,
    zero: Matrix,
    seed: CartesianOverlapSeed,
    patterns: Vec<Vec<[f64; 3]>>,
    reference: Reference,
    channels: Vec<Channel>,
    spins: Vec<SpinReference>,
    legs: Vec<NuclearLeg>,
    pub density_derivatives: Vec<Matrix>,
    pub report: ResponseReport,
}

fn add_anticommutator(target: &mut Matrix, left: &Matrix, right: &Matrix) -> Result<()> {
    target.add_assign(&left.mul(right)?)?;
    target.add_assign(&right.mul(left)?)
}

fn sum_spins(mut values: Vec<Matrix>) -> Result<Matrix> {
    let mut total = values.remove(0);
    for spin in values {
        total.add_assign(&spin)?;
    }
    Ok(total)
}

fn transform(operator: &Matrix, basis: &Matrix) -> Result<Matrix> {
    basis.transpose().mul(operator)?.mul(basis)
}

fn diagonal(values: &[f64]) -> Matrix {
    let mut matrix = Matrix::zeros(values.len(), values.len());
    for (i, &value) in values.iter().enumerate() {
        matrix[(i, i)] = value;
    }
    matrix
}

impl NuclearResponse {
    pub(crate) fn new(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        generated: &mut GeneratedScfState,
        kt: f64,
        config: &ResponseSolverConfig,
    ) -> Result<Self> {
        let electronic = &generated.electronic_state;
        let density = electronic
            .density
            .clone()
            .ok_or_else(|| missing_state("the reference density"))?;
        let spin_density = match (&electronic.alpha_density, &electronic.beta_density) {
            (Some(a), Some(b)) => vec![a.clone(), b.clone()],
            (None, None) => Vec::new(),
            _ => return Err(missing_state("both collinear spin densities")),
        };
        let coordinate_count = 3 * molecule.len();
        let overlap_derivatives = electronic
            .overlap_derivatives
            .clone()
            .filter(|derivatives| derivatives.len() == coordinate_count)
            .ok_or_else(|| missing_state("all overlap derivative buffers"))?;
        let fock_derivatives: Vec<Vec<Matrix>> = if spin_density.is_empty() {
            analytic_fock_geometry_derivatives_all(
                calculator, molecule, options, generated, &density,
            )?
            .into_iter()
            .map(|fock| vec![fock])
            .collect()
        } else {
            (0..coordinate_count)
                .map(|coordinate| {
                    let (a, b) = analytic_spin_fock_geometry_derivatives(
                        calculator,
                        molecule,
                        options,
                        generated,
                        &spin_density[0],
                        &spin_density[1],
                        coordinate,
                    )?;
                    Ok(vec![a, b])
                })
                .collect::<Result<_>>()?
        };
        let seed = CartesianOverlapSeed::build(calculator.parameters(), molecule, options)?;
        let patterns = (0..coordinate_count)
            .map(|coordinate| {
                let mut pattern = vec![[0.0; 3]; molecule.len()];
                pattern[coordinate / 3][coordinate % 3] = 1.0;
                pattern
            })
            .collect();
        let zero = Matrix::zeros(density.nrows(), density.ncols());
        let reference = Reference::new(generated, kt)?;
        let channels = reference
            .channels()
            .into_iter()
            .map(Channel::new)
            .collect::<Result<Vec<_>>>()?;
        let spins = reference
            .channels()
            .into_iter()
            .map(|spin| {
                let c = spin.coefficients().clone();
                let cts = c.transpose().mul(&generated.overlap)?;
                Ok(SpinReference {
                    c,
                    cts,
                    occupation: diagonal(spin.occupations()),
                    fock: diagonal(spin.energies()),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut functional = MolecularFunctional {
            state: generated,
            options,
            base: spin_density.clone(),
        };
        let mut report = ResponseReport::new();
        let mut legs = Vec::with_capacity(coordinate_count);
        let mut density_derivatives = Vec::with_capacity(coordinate_count);
        for (coordinate, (mut fock, metric)) in fock_derivatives
            .into_iter()
            .zip(overlap_derivatives)
            .enumerate()
        {
            let label = format!("equilibrium thermal nuclear coordinate {coordinate}");
            let (ao, status, warnings) =
                reference.solve(&mut functional, &fock, &metric, &label, config)?;
            report.absorb_summary(
                SolveSummary {
                    perturbation: label,
                    residual: status.max_residual,
                    iterations: status.iterations,
                    converged: status.converged,
                },
                &warnings,
            );
            let image = functional.kernel(&ao)?;
            let mut orthonormal = Vec::with_capacity(spins.len());
            for (channel, spin) in spins.iter().enumerate() {
                fock[channel].add_assign(&image[channel])?;
                let fock = transform(&fock[channel], &spin.c)?;
                let inverse_root = transform(&metric, &spin.c)?.scaled(-0.5);
                let mut normalized_fock = fock.clone();
                add_anticommutator(&mut normalized_fock, &inverse_root, &spin.fock)?;
                let reduced_fock = channels[channel].shifted_fock(normalized_fock, 0.0);
                let mut density = transform(&ao[channel], &spin.cts.transpose())?;
                add_anticommutator(&mut density, &inverse_root.scaled(-1.0), &spin.occupation)?;
                orthonormal.push(SpinLeg {
                    fock,
                    reduced_fock,
                    inverse_root,
                    density,
                });
            }
            density_derivatives.push(sum_spins(ao.clone())?);
            legs.push(NuclearLeg { ao, orthonormal });
        }
        Ok(Self {
            density,
            spin_density,
            zero,
            seed,
            patterns,
            reference,
            channels,
            spins,
            legs,
            density_derivatives,
            report,
        })
    }

    fn pair_sources(
        &self,
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        generated: &GeneratedScfState,
        axes: [usize; 2],
    ) -> Result<PairSources> {
        let [a, b] = axes;
        let first = &self.legs[a];
        let second = &self.legs[b];
        let (explicit, overlap) =
            FrozenKernelJet::new(calculator, molecule, options, generated, &self.density)
                .with_seed(&self.seed)
                .fock_taylor_nuclear_pair(
                    [&self.patterns[a], &self.patterns[b]],
                    [&first.ao, &second.ao],
                )?;
        let mut known = Vec::with_capacity(self.spins.len());
        let mut rhs = Vec::with_capacity(self.spins.len());
        for (channel, spin) in self.spins.iter().enumerate() {
            let first = &first.orthonormal[channel];
            let second = &second.orthonormal[channel];
            let mut inverse_root = transform(&overlap, &spin.c)?.scaled(-0.5);
            // U_ab = -M_ab/2 + 3(M_a M_b + M_b M_a)/8.
            add_anticommutator(
                &mut inverse_root,
                &first.inverse_root.scaled(1.5),
                &second.inverse_root,
            )?;
            let mut normalized_fock = transform(&explicit[channel], &spin.c)?;
            add_anticommutator(&mut normalized_fock, &inverse_root, &spin.fock)?;
            add_anticommutator(&mut normalized_fock, &first.inverse_root, &second.fock)?;
            add_anticommutator(&mut normalized_fock, &second.inverse_root, &first.fock)?;
            let cross = first
                .inverse_root
                .mul(&spin.fock)?
                .mul(&second.inverse_root)?;
            normalized_fock.add_assign(&cross)?;
            normalized_fock.add_assign(&cross.transpose())?;
            rhs.push(transform(&normalized_fock, &spin.cts)?);

            let fermi = &self.channels[channel];
            let mut terms = Known {
                density: Matrix::zeros(fermi.weights.len(), fermi.weights.len()),
                scaled_trace: 0.0,
            };
            fermi.pair(&mut terms, &first.reduced_fock, &second.reduced_fock);
            fermi.project(&mut terms);
            add_anticommutator(&mut terms.density, &inverse_root, &spin.occupation)?;
            add_anticommutator(&mut terms.density, &first.inverse_root, &second.density)?;
            add_anticommutator(&mut terms.density, &second.inverse_root, &first.density)?;
            let cross = first
                .inverse_root
                .mul(&spin.occupation)?
                .mul(&second.inverse_root)?;
            terms.density.add_assign(&cross)?;
            terms.density.add_assign(&cross.transpose())?;
            known.push(transform(&terms.density, &spin.c.transpose())?);
        }
        Ok(PairSources {
            known,
            fock: rhs,
            overlap,
        })
    }

    /// The coupled isothermal response to a fixed spin-free operator. It is
    /// the adjoint state of every pair contraction with that operator.
    pub(crate) fn adjoint(
        &self,
        options: &GeneratedScfOptions,
        generated: &mut GeneratedScfState,
        operator: &Matrix,
        config: &ResponseSolverConfig,
    ) -> Result<AdjointResponse> {
        let mut functional = MolecularFunctional {
            state: generated,
            options,
            base: self.spin_density.clone(),
        };
        let label = "equilibrium thermal response to the restoring potential";
        let rhs = vec![operator.clone(); self.spins.len()];
        let (density, status, warnings) =
            self.reference
                .solve(&mut functional, &rhs, &self.zero, label, config)?;
        let mut dressed = functional.kernel(&density)?;
        for image in &mut dressed {
            image.add_assign(operator)?;
        }
        Ok(AdjointResponse {
            density,
            dressed,
            summary: SolveSummary {
                perturbation: label.into(),
                residual: status.max_residual,
                iterations: status.iterations,
                converged: status.converged,
            },
            warnings,
        })
    }

    /// `Tr(h P^(ab))` and `S^(ab)` without a pair solve. With
    /// `P^(ab) = known + χ[fock + K[known]]` and symmetric `χ` and `K`, the
    /// trace is `Tr((h + K[P^λ]) known) + Tr(P^λ fock)`.
    pub(crate) fn pair_trace(
        &self,
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        generated: &GeneratedScfState,
        axes: [usize; 2],
        adjoint: &AdjointResponse,
    ) -> Result<(f64, Matrix)> {
        let sources = self.pair_sources(calculator, molecule, options, generated, axes)?;
        let mut trace = 0.0;
        for spin in 0..self.spins.len() {
            trace += adjoint.dressed[spin].trace_product(&sources.known[spin])?;
            trace += adjoint.density[spin].trace_product(&sources.fock[spin])?;
        }
        Ok((trace, sources.overlap))
    }

    pub(crate) fn pair(
        &self,
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        generated: &mut GeneratedScfState,
        axes: [usize; 2],
        config: &ResponseSolverConfig,
    ) -> Result<(Matrix, Matrix, SolveSummary, Vec<String>)> {
        let PairSources {
            known,
            fock: mut rhs,
            overlap,
        } = self.pair_sources(calculator, molecule, options, generated, axes)?;
        let mut functional = MolecularFunctional {
            state: generated,
            options,
            base: self.spin_density.clone(),
        };
        for (target, image) in rhs.iter_mut().zip(functional.kernel(&known)?) {
            target.add_assign(&image)?;
        }
        let label = format!("equilibrium thermal nuclear pair {axes:?}");
        let (mut response, status, warnings) =
            self.reference
                .solve(&mut functional, &rhs, &self.zero, &label, config)?;
        for (target, source) in response.iter_mut().zip(known) {
            target.add_assign(&source)?;
        }
        let summary = SolveSummary {
            perturbation: label,
            residual: status.max_residual,
            iterations: status.iterations,
            converged: status.converged,
        };
        Ok((sum_spins(response)?, overlap, summary, warnings))
    }
}
