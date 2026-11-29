// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Length-gauge residues of a moving London basis.
//! Its magnetic pole vertex has the static magnetic drive and a frequency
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

use super::{GiaoEcdSpectrum, GiaoEcdState, ROTATORY_AU_TO_CGS_1E40};
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::cpscf_analytic_kernel_apply;
use crate::integrals::GeneratedScfState;
use crate::magnetic::field::{LondonPhase, LondonPhaseModel};
use crate::magnetic::full_phase::{FullOperatorFirstOrder, full_operator_first_order};
use crate::magnetic::giao::{MagneticModel, SPEED_OF_LIGHT_AU};
use crate::magnetic::susceptibility::{ImaginarySector, MagneticOperators, ReferenceDensities};
use crate::matrix::Matrix;
use crate::response::ResponseSolverConfig;
use crate::response::dipole::ao_dipole_matrices;
use crate::response::tda::OvSpace;
use crate::scf::generalized_symmetric_eigen;
#[cfg(test)]
use faer::Mat;
#[cfg(test)]
use faer::linalg::solvers::Solve;

mod unrestricted;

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
    transition_scale: f64,
    #[cfg(test)]
    static_response: [f64; 3],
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

fn assemble(state: &mut GeneratedScfState, phase: LondonPhaseModel) -> Result<LondonProblem> {
    let options = state.scc_options.clone();
    let operators = ecd_operators(
        state,
        &ReferenceDensities::Restricted(&state.scf.density),
        phase,
    )?;
    let config = ResponseSolverConfig {
        tolerance: 1.0e-12,
        ..Default::default()
    };
    let (prop, space, mut odd, magnetic, _static_response) = {
        let sector = ImaginarySector::new(state, operators.shell_charges, config)?;
        let prop = sector.propagator();
        let space = OvSpace::from_propagator(prop);
        if space.dim() == 0 {
            return Err(GxtbError::InvalidInput(
                "London ECD needs occupied and virtual orbitals".into(),
            ));
        }
        let mut odd = Matrix::zeros(space.dim(), space.dim());
        let c = &prop.orbital_coefficients;
        let norb = prop.num_orbitals();
        for (col, (&i, &a)) in space
            .occupied
            .iter()
            .flat_map(|i| space.virtuals.iter().map(move |a| (i, a)))
            .enumerate()
        {
            let mut core = Matrix::zeros(norb, norb);
            core[(a, i)] = prop.occupations[i];
            core[(i, a)] = -prop.occupations[i];
            let ao = c.mul(&core)?.mul_transpose(c)?;
            let image = prop.fock_to_mo(&sector.kernel(&ao)?)?;
            for (row, value) in space.flatten(&image).into_iter().enumerate() {
                odd[(row, col)] = value;
            }
            odd[(col, col)] += space.gaps[col];
        }
        let mut magnetic = [(); 3].map(|_| Vec::new());
        #[cfg(test)]
        let mut static_response = [0.0; 3];
        #[cfg(not(test))]
        let static_response = [0.0; 3];
        for axis in 0..3 {
            let phi = &operators.phi[0][axis];
            let sigma = &operators.sigma[axis];
            let mut gradient = phi.clone();
            let metric = prop.metric_density_response(sigma)?;
            gradient.add_assign(&sector.kernel(&metric)?)?;
            let sigma_mo = prop.fock_to_mo(sigma)?;
            let mut g = prop.fock_to_mo(&gradient)?;
            for &i in &space.occupied {
                for &a in &space.virtuals {
                    g[(a, i)] -= prop.orbital_energies[i] * sigma_mo[(a, i)];
                }
            }
            magnetic[axis] = space.flatten(&g);
            #[cfg(test)]
            {
                let response = sector.solve(phi, Some(sigma), "London ECD static sum rule")?;
                assert!(response.converged, "{:?}", response.warnings);
                static_response[axis] = -magnetic[axis]
                    .iter()
                    .zip(space.flatten(&response.amplitude))
                    .map(|(lhs, rhs)| lhs * rhs)
                    .sum::<f64>();
            }
        }
        (prop.clone(), space, odd, magnetic, static_response)
    };
    let n = space.dim();
    let mut even = Matrix::zeros(n, n);
    for (col, (&i, &a)) in space
        .occupied
        .iter()
        .flat_map(|i| space.virtuals.iter().map(move |a| (i, a)))
        .enumerate()
    {
        let mut unit = Matrix::zeros(prop.num_orbitals(), prop.num_orbitals());
        unit[(a, i)] = 1.0;
        let density = prop.amplitudes_to_ao_density(&unit)?;
        let image = cpscf_analytic_kernel_apply(
            &state.electronic_state,
            &mut state.scc_potential,
            &options,
            &density,
        )?;
        for (row, value) in space
            .flatten(&prop.fock_to_mo(&image)?)
            .into_iter()
            .enumerate()
        {
            even[(row, col)] = value;
        }
        even[(col, col)] += space.gaps[col];
    }
    expect_symmetric(&even, "even-sector matrix")?;
    expect_symmetric(&odd, "odd-sector matrix")?;
    even.symmetrize();
    odd.symmetrize();
    let (electric_ao, connection_ao) = electric_connection(state, &operators.sigma)?;
    let mut electric = [(); 3].map(|_| Vec::new());
    let mut connection = [(); 3].map(|_| Vec::new());
    for axis in 0..3 {
        electric[axis] = space.flatten(&prop.fock_to_mo(&electric_ao[axis])?);
        connection[axis] = space.flatten(&prop.fock_to_mo(&connection_ao[axis])?);
    }
    Ok(LondonProblem {
        even,
        odd,
        electric,
        magnetic,
        connection,
        transition_scale: std::f64::consts::SQRT_2,
        #[cfg(test)]
        static_response: _static_response,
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
        let mut rotatory_strength = 0.0;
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
            rotatory_strength += electric_dipole[axis] * magnetic_vertex[axis];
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
        let oscillator_strength =
            (2.0 / 3.0) * omega * electric_dipole.iter().map(|x| x * x).sum::<f64>();
        let omega_ev = omega * crate::response::HARTREE_TO_EV;
        poles.push(Pole {
            state: GiaoEcdState {
                omega,
                omega_ev,
                oscillator_strength,
                electric_dipole,
                magnetic_vertex,
                rotatory_length_giao: rotatory_strength,
                rotatory_length_giao_cgs: rotatory_strength * ROTATORY_AU_TO_CGS_1E40,
            },
            #[cfg(test)]
            static_vertex_only,
            #[cfg(test)]
            static_weight,
        });
    }
    Ok((poles, max_residual))
}

pub(super) fn spectrum(
    state: &mut GeneratedScfState,
    td: &crate::response::TdOptions,
    phase: LondonPhaseModel,
) -> Result<GiaoEcdSpectrum> {
    let (problem, reference) = if state.unrestricted_scf.is_some() {
        let config = ResponseSolverConfig {
            tolerance: td.tolerance.min(1e-12),
            ..Default::default()
        };
        (
            unrestricted::assemble(state, &config, phase)?,
            "collinear spin-conserving",
        )
    } else {
        (assemble(state, phase)?, "singlet")
    };
    let (poles, max_residual) = solve(&problem, td.n_states)?;
    let converged = max_residual <= td.tolerance;
    let warnings = if converged {
        Vec::new()
    } else {
        vec![format!(
            "WARNING [london-ecd]: RPA pole residual {max_residual:.3e} exceeds the requested tolerance {:.3e}",
            td.tolerance
        )]
    };
    Ok(GiaoEcdSpectrum {
        reference,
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

#[cfg(test)]
fn london_poles(state: &mut GeneratedScfState) -> Result<LondonDiagnostics> {
    let problem = assemble(state, LondonPhaseModel::PairMidpoint)?;
    let (poles, _) = solve(&problem, problem.even.nrows())?;
    let static_sum = std::array::from_fn::<_, 3, _>(|axis| {
        poles
            .iter()
            .map(|pole| pole.static_weight[axis])
            .sum::<f64>()
    });
    let static_sum_rule_error = static_sum
        .iter()
        .zip(problem.static_response)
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
