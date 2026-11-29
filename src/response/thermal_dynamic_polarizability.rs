// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Collisionless linear response on the converged molecular ensemble.
//!
//! For each same-spin pair, let d = f_i - f_a, Δ = ε_a - ε_i, and
//! s = sqrt(d Δ). In the symmetric density channel, δP_ai = s x_ai and
//! (Ω - z²) x = -s V, with Ω x = Δ² x + s K[δP]_ai. Eliminating the
//! antisymmetric channel retains both poles of the retarded response.
//! The occupations are fixed by the reference ensemble. The isothermal
//! derivative is a separate fixed-particle-number calculation. See
//! [Kubo](https://doi.org/10.1143/JPSJ.12.570) and
//! [Casida](https://doi.org/10.1142/9789812830586_0005).

use faer::c64;

use crate::calculator::ElectronicState;
use crate::dfpt::generalized::screened::gmres;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::OccVirtResponsePropagator;
use crate::hessian::metallic::{MolecularSmearedState, UnrestrictedSmearedState};
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;

use super::{
    DynamicPolarizability, DynamicPolarizabilityOptions, PolarizabilityRegime, finish,
    frequency_label, missing,
};
use crate::response::assembly_2np1::{restricted_system, unrestricted_system};
use crate::response::davidson::{DavidsonOptions, davidson_lowest};
use crate::response::polarizability::{
    Polarizability, field_coupling_operators, static_polarizability_with_config,
};
use crate::response::solver::{ResponseReport, SolveSummary};
use crate::response::solver_config::ResponseSolverConfig;

struct Channel {
    coefficients: Matrix,
    energies: Vec<f64>,
    occupations: Vec<f64>,
}

impl From<MolecularSmearedState> for Channel {
    fn from(state: MolecularSmearedState) -> Self {
        Self {
            coefficients: state.coefficients().clone(),
            energies: state.energies().to_vec(),
            occupations: state.occupations().to_vec(),
        }
    }
}

impl From<OccVirtResponsePropagator> for Channel {
    fn from(state: OccVirtResponsePropagator) -> Self {
        Self {
            coefficients: state.orbital_coefficients,
            energies: state.orbital_energies,
            occupations: state.occupations.iter().copied().collect(),
        }
    }
}

fn ensemble_channels(generated: &GeneratedScfState, kt: Option<f64>) -> Result<Vec<Channel>> {
    let state = &generated.electronic_state;
    let open = state.alpha_density.is_some();
    let Some(kt) = kt else {
        if open {
            let system = unrestricted_system(generated)?;
            return Ok(vec![system.alpha.into(), system.beta.into()]);
        }
        return Ok(vec![restricted_system(generated)?.0.into()]);
    };
    let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    if open {
        let spin = UnrestrictedSmearedState::from_converged(
            state
                .alpha_fock
                .as_ref()
                .ok_or_else(|| missing("alpha Fock"))?,
            state
                .beta_fock
                .as_ref()
                .ok_or_else(|| missing("beta Fock"))?,
            overlap,
            state
                .alpha_electron_count
                .ok_or_else(|| missing("alpha electron count"))?,
            state
                .beta_electron_count
                .ok_or_else(|| missing("beta electron count"))?,
            kt,
        )?;
        Ok(vec![spin.alpha.into(), spin.beta.into()])
    } else {
        Ok(vec![
            MolecularSmearedState::from_converged_restricted(
                state.fock.as_ref().ok_or_else(|| missing("Fock"))?,
                overlap,
                state
                    .electron_count
                    .ok_or_else(|| missing("electron count"))?,
                kt,
            )?
            .into(),
        ])
    }
}

pub(in crate::response) fn thermal_propagators(
    generated: &GeneratedScfState,
    kt: f64,
) -> Result<Vec<OccVirtResponsePropagator>> {
    Ok(ensemble_channels(generated, Some(kt))?
        .into_iter()
        .map(|channel| OccVirtResponsePropagator {
            orbital_coefficients: channel.coefficients,
            orbital_energies: channel.energies,
            occupations: channel.occupations.into(),
        })
        .collect())
}

struct Pair {
    spin: usize,
    lower: usize,
    upper: usize,
    gap_squared: f64,
    weight: f64,
}

struct Ensemble {
    coefficients: Vec<Matrix>,
    pairs: Vec<Pair>,
    rhs: [Vec<f64>; 3],
}

impl Ensemble {
    fn new(channels: Vec<Channel>, field: &[Matrix; 3]) -> Result<Self> {
        let mut pairs = Vec::new();
        for (spin, channel) in channels.iter().enumerate() {
            for (lower, &energy) in channel.energies.iter().enumerate() {
                for upper in (lower + 1)..channel.energies.len() {
                    let difference = channel.occupations[lower] - channel.occupations[upper];
                    if difference == 0.0 {
                        continue;
                    }
                    let gap = channel.energies[upper] - energy;
                    if !(gap > 0.0 && gap.is_finite() && difference > 0.0 && difference.is_finite())
                    {
                        return Err(GxtbError::InvalidInput(
                            "molecular ensemble response requires monotone occupations and positive gaps between unequal occupations".into(),
                        ));
                    }
                    let gap_squared = gap * gap;
                    if !(gap_squared > 0.0 && gap_squared.is_finite()) {
                        return Err(GxtbError::InvalidInput(
                            "an ensemble transition gap cannot be represented in squared Hartree"
                                .into(),
                        ));
                    }
                    pairs.push(Pair {
                        spin,
                        lower,
                        upper,
                        gap_squared,
                        weight: difference.sqrt() * gap.sqrt(),
                    });
                }
            }
        }
        let mut rhs = std::array::from_fn(|_| Vec::with_capacity(pairs.len()));
        for (axis, operator) in field.iter().enumerate() {
            let transformed = channels
                .iter()
                .map(|channel| {
                    let cx = operator.mul(&channel.coefficients)?;
                    channel.coefficients.transpose_mul(&cx)
                })
                .collect::<Result<Vec<_>>>()?;
            rhs[axis].extend(
                pairs
                    .iter()
                    .map(|p| -p.weight * transformed[p.spin][(p.upper, p.lower)]),
            );
        }
        Ok(Self {
            coefficients: channels.into_iter().map(|s| s.coefficients).collect(),
            pairs,
            rhs,
        })
    }

    fn omega_action(
        &self,
        values: &[f64],
        kernel: &mut impl FnMut(&[Matrix]) -> Result<Vec<Matrix>>,
    ) -> Result<Vec<f64>> {
        let mut density_mo: Vec<_> = self
            .coefficients
            .iter()
            .map(|c| Matrix::zeros(c.ncols(), c.ncols()))
            .collect();
        for (pair, &value) in self.pairs.iter().zip(values) {
            let matrix = &mut density_mo[pair.spin];
            matrix[(pair.upper, pair.lower)] = pair.weight * value;
            matrix[(pair.lower, pair.upper)] = pair.weight * value;
        }
        let density_ao = self
            .coefficients
            .iter()
            .zip(&density_mo)
            .map(|(c, p)| c.mul(p)?.mul_transpose(c))
            .collect::<Result<Vec<_>>>()?;
        let image_ao = kernel(&density_ao)?;
        let image_mo = self
            .coefficients
            .iter()
            .zip(&image_ao)
            .map(|(c, f)| c.transpose_mul(&f.mul(c)?))
            .collect::<Result<Vec<_>>>()?;
        Ok(self
            .pairs
            .iter()
            .zip(values)
            .map(|(p, &x)| p.gap_squared * x + p.weight * image_mo[p.spin][(p.upper, p.lower)])
            .collect())
    }

    fn lowest(
        &self,
        options: &DynamicPolarizabilityOptions,
        kernel: &mut impl FnMut(&[Matrix]) -> Result<Vec<Matrix>>,
    ) -> Result<f64> {
        let dimension = self.pairs.len();
        if dimension == 0 {
            return Ok(f64::INFINITY);
        }
        let diagonal: Vec<_> = self.pairs.iter().map(|pair| pair.gap_squared).collect();
        let mut order: Vec<_> = (0..dimension).collect();
        order.sort_by(|&a, &b| diagonal[a].total_cmp(&diagonal[b]));
        let options = DavidsonOptions {
            n_states: 1,
            tolerance: options.excitation_tolerance,
            max_iterations: options.excitation_max_iterations,
            max_subspace: 32,
            block_size: if dimension <= 32 { dimension } else { 4 },
        };
        let mut guess: Vec<_> = order
            .iter()
            .take(options.block_size)
            .map(|&index| {
                let mut vector = vec![0.0; dimension];
                vector[index] = 1.0;
                vector
            })
            .collect();
        if options.block_size < dimension {
            // A global seed probes symmetry sectors that can be disjoint
            // from the lowest bare transitions.
            guess[options.block_size - 1] = (0..dimension)
                .map(|i| ((i as f64 + 1.0) * std::f64::consts::SQRT_2).sin())
                .collect();
        }
        let mut precondition = |residual: &[f64], ritz: f64| {
            residual
                .iter()
                .zip(&diagonal)
                .map(|(&r, &d)| {
                    let shift = d - ritz;
                    r / if shift.abs() > 1.0e-10 {
                        shift
                    } else {
                        1.0e-10_f64.copysign(shift)
                    }
                })
                .collect()
        };
        let root = davidson_lowest(
            dimension,
            &mut |x| self.omega_action(x, kernel),
            &mut precondition,
            guess,
            &options,
        )?;
        if !root.converged {
            return Err(GxtbError::InvalidInput(format!(
                "molecular ensemble excitation search did not converge (residual {:.3e})",
                root.max_residual
            )));
        }
        let lambda = root.eigenvalues[0];
        if !(lambda.is_finite() && lambda > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "the molecular ensemble has a nonpositive squared response pole ({lambda:.6e} Eh²)"
            )));
        }
        Ok(lambda.sqrt())
    }

    fn driven(
        &self,
        omega: f64,
        damping: Option<f64>,
        pole: f64,
        config: &ResponseSolverConfig,
        kernel: &mut impl FnMut(&[Matrix]) -> Result<Vec<Matrix>>,
    ) -> Result<DynamicPolarizability> {
        let z = c64::new(omega, damping.unwrap_or(0.0));
        let shift = z * z;
        let mut real = [[0.0; 3]; 3];
        let mut imaginary = [[0.0; 3]; 3];
        let mut report = ResponseReport::new();
        for (axis, source) in self.rhs.iter().enumerate() {
            if source.iter().all(|&x| x == 0.0) {
                continue;
            }
            let mut applications = 0;
            let mut action = |vector: &[c64]| -> Result<Vec<c64>> {
                applications += 1;
                let re = vector.iter().map(|v| v.re).collect::<Vec<_>>();
                let re = self.omega_action(&re, kernel)?;
                let im = if vector.iter().any(|v| v.im != 0.0) {
                    let im = vector.iter().map(|v| v.im).collect::<Vec<_>>();
                    self.omega_action(&im, kernel)?
                } else {
                    vec![0.0; re.len()]
                };
                Ok(vector
                    .iter()
                    .zip(re.into_iter().zip(im))
                    .map(|(&x, (re, im))| c64::new(re, im) - shift * x)
                    .collect())
            };
            let rhs: Vec<_> = source.iter().map(|&value| c64::new(value, 0.0)).collect();
            let (response, residual, _) = gmres(&rhs, config, 24.min(rhs.len()), &mut action)?;
            let label = frequency_label(axis, omega);
            let warnings = if residual > config.tolerance {
                vec![format!(
                    "WARNING [cpscf] {label}: GMRES met acceptance at residual {residual:.3e}"
                )]
            } else {
                Vec::new()
            };
            report.absorb_summary(
                SolveSummary {
                    perturbation: label,
                    residual,
                    iterations: applications,
                    converged: residual <= config.accept_residual,
                },
                &warnings,
            );
            for (observed, dipole) in self.rhs.iter().enumerate() {
                let value = 2.0
                    * response
                        .iter()
                        .zip(dipole)
                        .map(|(&x, &v)| x * v)
                        .sum::<c64>();
                real[observed][axis] = value.re;
                imaginary[observed][axis] = value.im;
            }
        }
        report.emit();
        let mut result = finish(omega, pole, real, report)?;
        result.regime = PolarizabilityRegime::Collisionless;
        if damping.is_some() {
            if imaginary.iter().flatten().any(|v| !v.is_finite()) {
                return Err(GxtbError::InvalidInput(
                    "nonfinite absorptive polarizability".into(),
                ));
            }
            result.tensor_imaginary = Some(imaginary);
            result.damping = damping;
        }
        Ok(result)
    }
}

fn prepare_ensemble(
    generated: &mut GeneratedScfState,
    scf: &GeneratedScfOptions,
) -> Result<Ensemble> {
    if !generated.scc_converged {
        return Err(GxtbError::InvalidInput(
            "molecular ensemble polarizability requires a converged SCF reference".into(),
        ));
    }
    if generated.magnetic_field.is_some() || scf.magnetic_field.is_some() {
        return Err(GxtbError::InvalidInput(
            "molecular ensemble polarizability requires a real collinear reference. A magnetic field produces a complex Fock".into(),
        ));
    }
    let state = &generated.electronic_state;
    let channels = ensemble_channels(generated, state.electronic_kt.filter(|&kt| kt > 0.0))?;
    let density = state
        .density
        .as_ref()
        .ok_or_else(|| missing("converged density"))?;
    let field = field_coupling_operators(&mut generated.scc_potential, density)?;
    Ensemble::new(channels, &field)
}

fn density_kernel(
    state: &ElectronicState,
    potential: &mut GeneratedSccPotential,
    scf: &GeneratedScfOptions,
    dp: &[Matrix],
) -> Result<Vec<Matrix>> {
    if let Some(alpha) = &state.alpha_density {
        let beta = state
            .beta_density
            .as_ref()
            .ok_or_else(|| missing("beta density"))?;
        let (va, vb) = crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
            state, potential, scf, alpha, beta, &dp[0], &dp[1],
        )?;
        Ok(vec![va, vb])
    } else {
        Ok(vec![crate::hessian::cpscf::cpscf_analytic_kernel_apply(
            state, potential, scf, &dp[0],
        )?])
    }
}

pub(in crate::response) fn lowest_excitation(
    generated: &mut GeneratedScfState,
    scf: &GeneratedScfOptions,
    options: &DynamicPolarizabilityOptions,
) -> Result<f64> {
    let ensemble = prepare_ensemble(generated, scf)?;
    ensemble.lowest(options, &mut |dp| {
        density_kernel(
            &generated.electronic_state,
            &mut generated.scc_potential,
            scf,
            dp,
        )
    })
}

pub(super) fn solve(
    generated: &mut GeneratedScfState,
    scf: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    frequencies: &[f64],
    options: &DynamicPolarizabilityOptions,
    damping: Option<f64>,
) -> Result<Vec<DynamicPolarizability>> {
    let ensemble = prepare_ensemble(generated, scf)?;
    let equilibrium = if damping.is_none() && frequencies.contains(&0.0) {
        Some(static_polarizability_with_config(generated, scf, config)?)
    } else {
        None
    };
    let mut kernel = |dp: &[Matrix]| {
        density_kernel(
            &generated.electronic_state,
            &mut generated.scc_potential,
            scf,
            dp,
        )
    };
    let pole = ensemble.lowest(options, &mut kernel)?;
    let window = options.near_resonance_window;
    if damping.is_none()
        && let Some(omega) = frequencies
            .iter()
            .copied()
            .find(|&w| w > 0.0 && pole - w < window)
    {
        return Err(GxtbError::InvalidInput(format!(
            "the real frequency {omega:.8} Eh must be at least {window:.3e} Eh below the \
             lowest ensemble excitation ({pole:.8} Eh)"
        )));
    }
    frequencies
        .iter()
        .map(|&omega| match (omega, &equilibrium) {
            (0.0, Some(result)) => equilibrium_result(result, pole),
            _ => ensemble.driven(omega, damping, pole, config, &mut kernel),
        })
        .collect()
}

fn equilibrium_result(result: &Polarizability, pole: f64) -> Result<DynamicPolarizability> {
    let report = ResponseReport {
        converged: result.converged,
        max_residual: result.max_cg_residual,
        iterations: result.iterations,
        warnings: result.warnings.clone(),
        ..Default::default()
    };
    let mut output = finish(0.0, pole, result.tensor, report)?;
    output.regime = PolarizabilityRegime::Isothermal;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{Mat, linalg::solvers::Solve};

    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::dynamic_polarizability::{
        dynamic_polarizability_with_damping, dynamic_polarizability_with_options,
    };

    /// Solve the full first-order commutator equation, before eliminating
    /// either orientation of an orbital pair. The dense oracle uses ordered
    /// pairs and bare Kubo denominators rather than the squared Casida matrix.
    fn commutator_alpha(
        generated: &mut GeneratedScfState,
        scf: &GeneratedScfOptions,
        z: c64,
    ) -> Result<[[c64; 3]; 3]> {
        let state = &generated.electronic_state;
        let channels = ensemble_channels(generated, state.electronic_kt)?;
        let field = field_coupling_operators(
            &mut generated.scc_potential,
            state.density.as_ref().unwrap(),
        )?;
        let sources = channels
            .iter()
            .map(|channel| {
                let c = &channel.coefficients;
                field
                    .iter()
                    .map(|v| c.transpose_mul(&v.mul(c)?))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut ordered = Vec::new();
        for (spin, channel) in channels.iter().enumerate() {
            for (i, &fi) in channel.occupations.iter().enumerate() {
                for (j, &fj) in channel.occupations.iter().enumerate() {
                    if fi != fj {
                        let denominator =
                            z - c64::new(channel.energies[i] - channel.energies[j], 0.0);
                        ordered.push((spin, i, j, c64::new(fj - fi, 0.0) / denominator));
                    }
                }
            }
        }
        let dims = ordered.len();
        let mut operator = Mat::<c64>::identity(dims, dims);
        let rhs = Mat::from_fn(dims, 3, |row, axis| {
            let (s, i, j, chi0) = ordered[row];
            chi0 * sources[s][axis][(i, j)]
        });
        for (col, &(s, i, j, _)) in ordered.iter().enumerate() {
            // Only the symmetric part contributes to the adiabatic
            // collinear kernel. An ordered basis element has weight 1/2
            // in each orientation after this projection.
            let mut dp = channels
                .iter()
                .map(|channel| {
                    Matrix::zeros(channel.coefficients.nrows(), channel.coefficients.nrows())
                })
                .collect::<Vec<_>>();
            let c = &channels[s].coefficients;
            for a in 0..c.nrows() {
                for b in 0..c.nrows() {
                    dp[s][(a, b)] = 0.5 * (c[(a, i)] * c[(b, j)] + c[(a, j)] * c[(b, i)]);
                }
            }
            let fock = if let Some(alpha) = &state.alpha_density {
                let result = crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
                    state,
                    &mut generated.scc_potential,
                    scf,
                    alpha,
                    state.beta_density.as_ref().unwrap(),
                    &dp[0],
                    &dp[1],
                )?;
                vec![result.0, result.1]
            } else {
                vec![crate::hessian::cpscf::cpscf_analytic_kernel_apply(
                    state,
                    &mut generated.scc_potential,
                    scf,
                    &dp[0],
                )?]
            };
            let images = channels
                .iter()
                .zip(&fock)
                .map(|(channel, f)| {
                    let c = &channel.coefficients;
                    c.transpose_mul(&f.mul(c)?)
                })
                .collect::<Result<Vec<_>>>()?;
            for (row, &(s, i, j, chi0)) in ordered.iter().enumerate() {
                operator[(row, col)] -= chi0 * images[s][(i, j)];
            }
        }
        let solved = operator.partial_piv_lu().solve(&rhs);
        Ok(std::array::from_fn(|row| {
            std::array::from_fn(|col| {
                ordered
                    .iter()
                    .enumerate()
                    .map(|(index, &(s, i, j, _))| -solved[(index, col)] * sources[s][row][(j, i)])
                    .sum()
            })
        }))
    }

    #[test]
    fn real_fractional_molecular_ensembles_match_the_ordered_pair_resolvent() {
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let mut scf = GeneratedScfOptions {
            electric_field: Some([0.002, -0.001, 0.004]),
            ..Default::default()
        };
        scf.scf.electronic_kt = Some(20_000.0 * crate::scf::KT_PER_KELVIN);
        scf.scf.energy_tolerance = 1e-12;
        scf.scf.density_tolerance = 1e-10;
        scf.scf.residual_tolerance = 1e-10;
        let config = ResponseSolverConfig::default();
        let dynamic = DynamicPolarizabilityOptions {
            near_resonance_window: 1e-6,
            ..Default::default()
        };
        for (label, central, multiplicity) in [("H2O", 8, 1), ("NH2", 7, 2)] {
            let molecule = Molecule::with_charge_and_multiplicity(
                [
                    (central, [0.0, 0.0, 0.0]),
                    (1, [1.46, 1.08, 0.0]),
                    (1, [-1.43, 1.12, 0.03]),
                ]
                .into_iter()
                .map(|(atomic_number, position)| Atom {
                    atomic_number,
                    position,
                })
                .collect(),
                0,
                multiplicity,
            )
            .unwrap();
            let mut state = calculator
                .generate_scf_state(&molecule, scf.clone())
                .unwrap();
            assert!(state.scc_converged);
            let channels = ensemble_channels(&state, state.electronic_state.electronic_kt).unwrap();
            let cap = 2.0 / channels.len() as f64;
            assert!(channels.iter().any(|channel| {
                channel
                    .occupations
                    .iter()
                    .any(|&f| f > 1e-3 && f < cap - 1e-3)
            }));
            let scf_densities = match &state.electronic_state.alpha_density {
                Some(alpha) => vec![alpha, state.electronic_state.beta_density.as_ref().unwrap()],
                None => vec![state.electronic_state.density.as_ref().unwrap()],
            };
            for (channel, density) in channels.iter().zip(scf_densities) {
                let sc = state.overlap.mul(&channel.coefficients).unwrap();
                let mo = sc.transpose_mul(&density.mul(&sc).unwrap()).unwrap();
                let error = channel
                    .occupations
                    .iter()
                    .enumerate()
                    .map(|(i, f)| (f - mo[(i, i)]).abs())
                    .fold(0.0, f64::max);
                assert!(error < 1e-7, "{label}: occupation mismatch {error:e}");
            }
            let damped = dynamic_polarizability_with_damping(
                &mut state,
                &scf,
                &config,
                &[0.031],
                &dynamic,
                0.0082,
            )
            .unwrap()
            .remove(0);
            let omega = damped.lowest_excitation * 0.25;
            assert!(omega > dynamic.near_resonance_window);
            let results = dynamic_polarizability_with_options(
                &mut state,
                &scf,
                &config,
                &[0.0, omega],
                &dynamic,
            )
            .unwrap();
            let static_result =
                static_polarizability_with_config(&mut state, &scf, &config).unwrap();
            assert_eq!(results[0].regime, PolarizabilityRegime::Isothermal);
            assert_eq!(results[0].tensor, static_result.tensor);
            let cold_limit = dynamic_polarizability_with_damping(
                &mut state,
                &scf,
                &config,
                &[0.0],
                &dynamic,
                1e-6,
            )
            .unwrap()
            .remove(0);
            assert_eq!(cold_limit.regime, PolarizabilityRegime::Collisionless);
            let thermal_change = (cold_limit.isotropic() - static_result.isotropic()).abs();
            assert!(
                thermal_change > 1e-4,
                "{label}: missing occupation contribution {thermal_change:e}"
            );
            for (actual, z) in [
                (&results[1], c64::new(omega, 0.0)),
                (&damped, c64::new(0.031, 0.0082)),
            ] {
                let expected = commutator_alpha(&mut state, &scf, z).unwrap();
                assert!(actual.converged);
                assert_eq!(
                    actual.provenance,
                    crate::response::perturbation::Provenance::Analytic
                );
                let im = actual.tensor_imaginary.unwrap_or([[0.0; 3]; 3]);
                let mut error = 0.0_f64;
                for i in 0..3 {
                    for j in 0..3 {
                        let result = c64::new(actual.tensor[i][j], im[i][j]);
                        error = error.max(
                            (result.re - expected[i][j].re).hypot(result.im - expected[i][j].im),
                        );
                    }
                }
                println!(
                    "{label} alpha at {:.6}+i{:.6} Eh: maximum tensor error {error:.3e} bohr^3, isothermal population contribution {thermal_change:.6e} bohr^3",
                    z.re, z.im
                );
                assert!(error < 1e-7);
                if z.im > 0.0 {
                    assert!(im.iter().flatten().any(|&value| value.abs() > 1e-5));
                    assert!((0..3).all(|i| im[i][i] >= 0.0));
                }
            }
            assert!(
                dynamic_polarizability_with_options(
                    &mut state,
                    &scf,
                    &config,
                    &[damped.lowest_excitation],
                    &dynamic,
                )
                .unwrap_err()
                .to_string()
                .contains("lowest ensemble excitation")
            );
        }
    }
}
