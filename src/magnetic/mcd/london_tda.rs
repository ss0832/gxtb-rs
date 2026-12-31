// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! First magnetic derivatives of the spin-adapted TDA projected singlet kernel.
//!
//! The field extension uses the pair-midpoint London phase `Theta`, the
//! orbital kinetic extension and the covariant projection
//! `Q_B(D) = Theta * Sym(conj(Theta) * D)` (`*` is elementwise and `Sym`
//! is a transpose average). The symmetric Hessian bilinear form pulled
//! back through `Q_B` is even in B by time reversal, so only the transition
//! vectors and orbital Fock blocks contribute to its first derivative.
//!
//! The spectral decomposition follows Stephens, J. Chem. Phys. **52**,
//! 3489 (1970), DOI 10.1063/1.1673514. The use of magnetic-field response
//! functions for MCD follows Kjærgaard et al. (2009), DOI
//! 10.1021/ct9001625. Here the sign and prefactors
//! are defined directly by the difference of circular dipole strengths,
//! `I_+ − I_-`, and the finite-field SCF uses Gaussian atomic units.

use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfState;
use crate::magnetic::giao::MagneticModel;
use crate::magnetic::susceptibility::{
    ImaginaryResponse, ImaginarySector, MagneticOperators, ReferenceDensities,
};
use crate::matrix::Matrix;
use crate::response::ResponseSolverConfig;
use crate::response::dipole::ao_moment_matrices;
use crate::response::kernel::apply_singlet_kernel;
use crate::scf::generalized_symmetric_eigen;

use super::{McdSpectrum, McdState};

pub(in crate::magnetic) mod rpa;

struct FieldLeg {
    theta: Matrix,
    sigma: Matrix,
    density: Matrix,
    rotation: Matrix,
    fock: Matrix,
}

struct GroundResponse {
    coefficients: Matrix,
    occupied: Vec<usize>,
    virtuals: Vec<usize>,
    energies: Vec<f64>,
    fields: Vec<FieldLeg>,
    shell_charges: Vec<f64>,
    converged: bool,
    max_residual: f64,
    warnings: Vec<String>,
}

fn transport_field(
    occupied: &[usize],
    virtuals: &[usize],
    energies: &[f64],
    theta: Matrix,
    sigma_ao: Matrix,
    response: ImaginaryResponse,
) -> Result<FieldLeg> {
    let sigma = response.sigma_mo.ok_or_else(|| {
        GxtbError::InvalidInput(
            "MCD orbital transport requires the London overlap derivative".into(),
        )
    })?;
    let mut rotation = response.amplitude;
    // Metric parallel transport within each projector, with the remaining
    // off-diagonal block fixed by U - U^T = -Sigma.
    for &a in virtuals {
        for &i in occupied {
            rotation[(i, a)] = rotation[(a, i)] + sigma[(a, i)];
        }
        for &b in virtuals {
            rotation[(b, a)] = -0.5 * sigma[(b, a)];
        }
    }
    let mut fock = response.total_fock_mo;
    for (p, &ep) in energies.iter().enumerate() {
        for (q, &eq) in energies.iter().enumerate() {
            fock[(p, q)] += ep * rotation[(p, q)] - eq * rotation[(q, p)];
        }
    }
    Ok(FieldLeg {
        theta,
        sigma: sigma_ao,
        density: response.density,
        rotation,
        fock,
    })
}

fn centred_dipoles(state: &GeneratedScfState) -> Result<[Matrix; 3]> {
    let atoms = state.scc_potential.molecule.atoms();
    let origin = std::array::from_fn(|axis| {
        atoms.iter().map(|atom| atom.position[axis]).sum::<f64>() / atoms.len() as f64
    });
    ao_moment_matrices(&state.scc_potential, origin)
}

/// Project the ordinary operator and the derivative of its phase-dressed
/// transition moment into the reference orbital basis.
fn transition_operator(
    operator: &Matrix,
    coefficients: &Matrix,
    coefficients_t: &Matrix,
    fields: &[FieldLeg],
) -> Result<(Matrix, Vec<Matrix>)> {
    let ordinary = coefficients_t.mul(operator)?.mul(coefficients)?;
    let mut derivatives = Vec::with_capacity(fields.len());
    for field in fields {
        let mut phase = operator.clone();
        for (value, theta) in phase.data_mut().iter_mut().zip(field.theta.data()) {
            *value *= theta;
        }
        let mut derivative = field.rotation.transpose().mul(&ordinary)?;
        derivative.add_scaled_assign(&ordinary.mul(&field.rotation)?, -1.0)?;
        derivative.add_scaled_assign(&coefficients_t.mul(&phase)?.mul(coefficients)?, -1.0)?;
        derivatives.push(derivative);
    }
    Ok((ordinary, derivatives))
}

fn ground_response(
    state: &GeneratedScfState,
    config: &ResponseSolverConfig,
) -> Result<GroundResponse> {
    let model = MagneticModel::LondonPhasePlusTmag;
    let mut warnings = Vec::new();
    let mut converged = state.scc_converged;
    let mut max_residual = 0.0_f64;
    let operators = MagneticOperators::build(
        state,
        &state.scc_options,
        model,
        &ReferenceDensities::Restricted(&state.scf.density),
    )?;
    let (coefficients, occupied, virtuals, energies, fields) = {
        let sector = ImaginarySector::new(state, operators.shell_charges.clone(), config.clone())?;
        let propagator = sector.propagator();
        let occupied = propagator.occupied_indices();
        let virtuals = propagator.virtual_indices();
        let energies = propagator.orbital_energies.clone();
        let (Some(&homo), Some(&lumo)) = (occupied.last(), virtuals.first()) else {
            return Err(GxtbError::InvalidInput(
                "MCD needs occupied and virtual orbitals".into(),
            ));
        };
        let gap = energies[lumo] - energies[homo];
        let floor = 64.0 * f64::EPSILON * energies[homo].abs().max(energies[lumo].abs()).max(1.0);
        if gap <= floor {
            return Err(GxtbError::InvalidInput(format!(
                "MCD needs a nondegenerate closed-shell reference with a resolved orbital gap, got {gap:.6e} Eh"
            )));
        }
        let mut fields = Vec::with_capacity(3);
        for (axis, theta) in operators.theta.into_iter().enumerate() {
            let mut response = sector.solve(
                &operators.phi[0][axis],
                Some(&operators.sigma[axis]),
                "MCD ground-state orbital response",
            )?;
            warnings.append(&mut response.warnings);
            converged &= response.converged;
            max_residual = max_residual.max(response.residual);
            fields.push(transport_field(
                &occupied,
                &virtuals,
                &energies,
                theta,
                operators.sigma[axis].clone(),
                response,
            )?);
        }
        (
            propagator.orbital_coefficients.clone(),
            occupied,
            virtuals,
            energies,
            fields,
        )
    };
    Ok(GroundResponse {
        coefficients,
        occupied,
        virtuals,
        energies,
        fields,
        shell_charges: operators.shell_charges,
        converged,
        max_residual,
        warnings,
    })
}

pub(super) fn spectrum(
    state: &mut GeneratedScfState,
    n_states: usize,
    config: &ResponseSolverConfig,
) -> Result<McdSpectrum> {
    let GroundResponse {
        coefficients,
        occupied,
        virtuals,
        energies,
        fields,
        converged,
        max_residual,
        mut warnings,
        ..
    } = ground_response(state, config)?;
    warnings.insert(
        0,
        format!(
            "MODEL [mcd] restricted singlet TDA with the pair-midpoint London phase and a \
         symmetric transition-density kernel. {}. Faraday A and B are isotropic circular \
         dipole-strength coefficients per field in Gaussian atomic units. The electric \
         dipole is centred on the geometric centroid. The reference is a nondegenerate \
         closed-shell ground state. [experimental]",
            MagneticModel::LondonPhasePlusTmag.declaration(),
        ),
    );
    let pairs: Vec<_> = occupied
        .iter()
        .flat_map(|&i| virtuals.iter().map(move |&a| (a, i)))
        .collect();
    let n = pairs.len();
    let coefficients_t = coefficients.transpose();
    let nao = coefficients.nrows();
    let mut hamiltonian = Matrix::zeros(n, n);
    let mut interactions = [(); 3].map(|_| Matrix::zeros(n, n));
    let mut transition = Matrix::zeros(3, n);
    let mut transition_derivative = [(); 3].map(|_| Matrix::zeros(3, n));

    let dipoles = centred_dipoles(state)?;
    for (axis, dipole) in dipoles.iter().enumerate() {
        let (ordinary, derivatives) =
            transition_operator(dipole, &coefficients, &coefficients_t, &fields)?;
        for (p, &(a, i)) in pairs.iter().enumerate() {
            transition[(axis, p)] = std::f64::consts::SQRT_2 * ordinary[(a, i)];
            for field in 0..3 {
                transition_derivative[field][(axis, p)] =
                    std::f64::consts::SQRT_2 * derivatives[field][(a, i)];
            }
        }
    }
    let mut density = Matrix::zeros(nao, nao);
    for (q, &(b, j)) in pairs.iter().enumerate() {
        for mu in 0..nao {
            for nu in 0..nao {
                density[(mu, nu)] = coefficients[(mu, b)] * coefficients[(nu, j)];
            }
        }
        let kernel = apply_singlet_kernel(
            &state.electronic_state,
            &mut state.scc_potential,
            &state.scc_options,
            &density,
        )?;
        let (ordinary, derivatives) =
            transition_operator(&kernel, &coefficients, &coefficients_t, &fields)?;
        for (p, &(a, i)) in pairs.iter().enumerate() {
            hamiltonian[(p, q)] = ordinary[(a, i)];
            for axis in 0..3 {
                interactions[axis][(p, q)] = derivatives[axis][(a, i)];
            }
        }
        hamiltonian[(q, q)] += energies[b] - energies[j];
    }
    hamiltonian.symmetrize();
    let eigen = generalized_symmetric_eigen(&hamiltonian, &Matrix::identity(n))?;
    if eigen.values[0] <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "MCD needs a stable singlet TDA reference; the lowest excitation is {:.8e} Eh",
            eigen.values[0],
        )));
    }
    let vectors_t = eigen.vectors.transpose();
    let transition = transition.mul(&eigen.vectors)?;
    let mut hamiltonian_derivative = Vec::with_capacity(3);
    let mut moment_derivative = Vec::with_capacity(3);
    for (axis, interaction) in interactions.into_iter().enumerate() {
        let mut derivative = interaction.transpose().sub(&interaction)?;
        let fock = &fields[axis].fock;
        for (p, &(a, i)) in pairs.iter().enumerate() {
            for (q, &(b, j)) in pairs.iter().enumerate() {
                if i == j {
                    derivative[(p, q)] += fock[(a, b)];
                }
                if a == b {
                    derivative[(p, q)] -= fock[(j, i)];
                }
            }
        }
        hamiltonian_derivative.push(vectors_t.mul(&derivative)?.mul(&eigen.vectors)?);
        moment_derivative.push(transition_derivative[axis].mul(&eigen.vectors)?);
    }
    let states = faraday_lines(
        &eigen.values,
        n_states,
        &transition,
        &moment_derivative,
        &hamiltonian_derivative,
    );
    Ok(McdSpectrum {
        states,
        converged,
        max_residual,
        warnings,
    })
}

/// `r` and the orbital field operator do not act on spin, so a closed-shell
/// ground state has no dipole strength into a triplet at any orbital field.
/// The roots are those of the same excitation model; every Faraday term is an
/// exact zero.
pub(super) fn triplet_spectrum(
    state: &mut GeneratedScfState,
    td: &crate::response::TdOptions,
) -> Result<McdSpectrum> {
    let (energies, max_residual) =
        crate::magnetic::ecd::triplet_roots(state, td.method, td.include_antisym_exchange)?;
    let states = dark_lines(&energies, td.n_states);
    Ok(McdSpectrum {
        states,
        converged: state.scc_converged && max_residual <= td.tolerance,
        max_residual,
        warnings: vec![
            "MODEL [mcd] triplet roots of a closed-shell reference: the electric dipole and the \
             orbital field do not act on spin, so A, B and C are exact spin-selection zeros \
             (no spin-orbit coupling in this model)"
                .into(),
        ],
    })
}

/// Bands of ascending roots with no dipole strength at any field.
pub(in crate::magnetic) fn dark_lines(energies: &[f64], n_states: usize) -> Vec<McdState> {
    let tolerance = degeneracy_tolerance(energies);
    let mut states = Vec::new();
    let mut start = 0;
    while start < energies.len().min(n_states) {
        let stop = start
            + energies[start..].partition_point(|energy| energy - energies[start] <= tolerance);
        states.push(McdState {
            omega: energies[start..stop].iter().sum::<f64>() / (stop - start) as f64,
            degeneracy: stop - start,
            faraday_a: (stop - start > 1).then_some(0.0),
            faraday_b: 0.0,
            faraday_c: 0.0,
        });
        start = stop;
    }
    states
}

fn degeneracy_tolerance(energies: &[f64]) -> f64 {
    let n = energies.len();
    128.0 * f64::EPSILON * n as f64 * energies[n - 1].max(1.0)
}

/// With `I_+ - I_- = -2 Im(conj(d_x) d_y)`, the positive-field
/// derivative of a band is `-A f' + B f`. Resolvent sums omit the entire
/// degenerate cluster. Keeping its projector in the A coefficient makes
/// the result invariant under rotations within a degenerate eigenspace.
pub(in crate::magnetic) fn faraday_lines(
    energies: &[f64],
    n_states: usize,
    dipoles: &Matrix,
    dipole_derivatives: &[Matrix],
    hamiltonian_derivatives: &[Matrix],
) -> Vec<McdState> {
    let n = energies.len();
    let degeneracy_tolerance = degeneracy_tolerance(energies);
    let mut lines = Vec::new();
    let mut start = 0;
    while start < n.min(n_states) {
        let stop = start
            + energies[start..]
                .partition_point(|energy| energy - energies[start] <= degeneracy_tolerance);
        let mut faraday_a = 0.0;
        let mut faraday_b = 0.0;
        for axis in 0..3 {
            let x = (axis + 1) % 3;
            let y = (axis + 2) % 3;
            let h_prime = &hamiltonian_derivatives[axis];
            let d_prime = &dipole_derivatives[axis];
            for p in start..stop {
                let mut dx_prime = d_prime[(x, p)];
                let mut dy_prime = d_prime[(y, p)];
                for q in (0..start).chain(stop..n) {
                    let mix = h_prime[(q, p)] / (energies[p] - energies[q]);
                    dx_prime += dipoles[(x, q)] * mix;
                    dy_prime += dipoles[(y, q)] * mix;
                }
                faraday_b -= 2.0 * (dipoles[(x, p)] * dy_prime - dx_prime * dipoles[(y, p)]);
                for q in start..stop {
                    faraday_a -= 2.0 * dipoles[(y, q)] * h_prime[(q, p)] * dipoles[(x, p)];
                }
            }
        }
        lines.push(McdState {
            omega: energies[start..stop].iter().sum::<f64>() / (stop - start) as f64,
            degeneracy: stop - start,
            faraday_a: (stop - start > 1).then_some(faraday_a / 3.0),
            faraday_b: faraday_b / 3.0,
            // The spin-conserving orbital model has no population term.
            faraday_c: 0.0,
        });
        start = stop;
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::magnetic::field::imaginary_fd_reference::restricted_fock_evaluator;
    use crate::magnetic::field::{LondonPhase, MagneticFieldOptions, magnetic_field_scf};
    use crate::magnetic::scf_complex::ComplexMatrix;
    use crate::molecule::{Atom, CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;
    use crate::periodic::complex::generalized_hermitian_eigen;
    use crate::response::{TdOptions, excitations_from_state};
    use crate::{GeneratedScfOptions, GxtbCalculator};
    use faer::{Mat, c64};

    #[test]
    fn complete_the_requested_doublet_and_preserve_circular_sign() {
        let magnetic_moment = 0.07;
        let electric_moment = 0.53;
        let transition = Matrix::from_vec(
            3,
            2,
            vec![electric_moment, 0.0, 0.0, electric_moment, 0.0, 0.0],
        )
        .unwrap();
        let transition_derivatives = [(); 3].map(|_| Matrix::zeros(3, 2));
        let mut hamiltonian_derivatives = [(); 3].map(|_| Matrix::zeros(2, 2));
        hamiltonian_derivatives[2][(0, 1)] = -magnetic_moment;
        hamiltonian_derivatives[2][(1, 0)] = magnetic_moment;
        let lines = faraday_lines(
            &[0.4, 0.4],
            1,
            &transition,
            &transition_derivatives,
            &hamiltonian_derivatives,
        );
        // The +m and -m circular states have dipole-strength differences
        // -d^2 and +d^2, respectively. The other field axes have no splitting.
        let analytic = -2.0 * magnetic_moment * electric_moment.powi(2) / 3.0;
        assert_eq!(lines.len(), 1);
        assert!((lines[0].faraday_a.unwrap() - analytic).abs() < 1e-16);
        assert_eq!(lines[0].faraday_b, 0.0);
        assert_eq!(lines[0].faraday_c, 0.0);
    }

    // Independently diagonalize the complex singlet TDA matrix built from
    // reconverged finite-B orbitals and numerical density derivatives of
    // the finite-B SCF Fock. The kernel probes are real symmetric after
    // stripping the London phase, as specified by the projected model.
    fn circular_strengths(
        state: &GeneratedScfState,
        axis: usize,
        field: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let options = &state.scc_options;
        let mut config = MagneticFieldOptions::default();
        config.include_zero_field_reference = false;
        config.scf.energy_tolerance = 1e-14;
        config.scf.residual_tolerance = 1e-12;
        let mut b = [0.0; 3];
        b[axis] = field;
        let scf = magnetic_field_scf(state, options, b, &config).expect("complex SCF");
        assert!(scf.converged, "finite-B SCF residual {}", scf.residual);
        let phase = LondonPhase::new(&state.scc_potential, b, config.phase_model).unwrap();
        let overlap = phase.apply(&state.scc_potential.overlap).to_faer();
        let mos = generalized_hermitian_eigen(&scf.fock.to_faer(), &overlap).unwrap();
        let s = overlap.nrows();
        let occ = state.electronic_state.electron_count.unwrap() / 2;
        let excitations: Vec<_> = (0..occ)
            .flat_map(|i| (occ..s).map(move |a| (a, i)))
            .collect();
        let projected: Vec<_> = excitations
            .iter()
            .map(|&(a, i)| {
                let mut t = ComplexMatrix::zeros(s, s);
                for mu in 0..s {
                    for nu in 0..s {
                        let value = mos.vectors[(mu, a)] * mos.vectors[(nu, i)].conj();
                        t.re[(mu, nu)] = value.re;
                        t.im[(mu, nu)] = value.im;
                    }
                }
                let mut re = phase.effective_real_density(&t);
                let mut im = phase.effective_imaginary_density(&t);
                re.symmetrize();
                im.symmetrize();
                phase.apply_pair(&re, &im)
            })
            .collect();
        let mut evaluate = restricted_fock_evaluator(state, b, &config).unwrap();
        let mut difference = |probe: &ComplexMatrix| {
            let step = 2e-4;
            let mut fock = |scale| {
                let mut p = scf.density.clone();
                p.add_assign(&probe.scaled(scale * step)).unwrap();
                evaluate(&p).unwrap()
            };
            let up = fock(1.0);
            let down = fock(-1.0);
            // The factor of two spin-adapts the ordinary density kernel.
            ComplexMatrix {
                re: up.re.sub(&down.re).unwrap().scaled(1.0 / step),
                im: up.im.sub(&down.im).unwrap().scaled(1.0 / step),
            }
        };
        let n = excitations.len();
        let mut tda = Mat::<c64>::zeros(n, n);
        for (q, (t, &(a, i))) in projected.iter().zip(&excitations).enumerate() {
            let mut t_pull_re = phase.effective_real_density(t);
            let mut t_pull_im = phase.effective_imaginary_density(t);
            t_pull_re.symmetrize();
            t_pull_im.symmetrize();
            let k_re = difference(&phase.apply(&t_pull_re));
            let k_im = difference(&phase.apply(&t_pull_im));
            let image = ComplexMatrix {
                re: k_re.re.sub(&k_im.im).unwrap(),
                im: {
                    let mut im = k_re.im;
                    im.add_assign(&k_im.re).unwrap();
                    im
                },
            };
            for (p, probe) in projected.iter().enumerate() {
                tda[(p, q)] = c64::new(
                    probe.trace_product_real(&image).unwrap(),
                    probe.trace_product_imaginary(&image).unwrap(),
                );
            }
            tda[(q, q)].re += mos.values[a] - mos.values[i];
        }
        let skew_defect = (0..n)
            .flat_map(|p| (0..p).map(move |q| (p, q)))
            .map(|(p, q)| (tda[(p, q)] - tda[(q, p)].conj()).norm_sqr().sqrt())
            .fold(0.0_f64, f64::max);
        assert!(
            skew_defect < 1e-7,
            "finite-TDA Hermiticity defect {skew_defect}"
        );
        let eigen = generalized_hermitian_eigen(&tda, &Mat::<c64>::identity(n, n)).unwrap();
        let dipole_ops = centred_dipoles(state).unwrap();
        let transition = |polarization: usize| {
            let operator = phase.apply(&dipole_ops[polarization]).to_faer();
            let mo = mos.vectors.adjoint() * operator * &mos.vectors;
            (0..n)
                .map(|root| {
                    excitations
                        .iter()
                        .enumerate()
                        .map(|(q, &(a, i))| {
                            mo[(i, a)] * eigen.vectors[(q, root)] * std::f64::consts::SQRT_2
                        })
                        .sum::<c64>()
                })
                .collect::<Vec<_>>()
        };
        let x = transition((axis + 1) % 3);
        let y = transition((axis + 2) % 3);
        let circular = x
            .iter()
            .zip(y)
            .map(|(x, y)| {
                let iy = c64::new(0.0, 1.0) * y;
                ((*x + iy).norm_sqr() - (*x - iy).norm_sqr()) * 0.5
            })
            .collect();
        (eigen.values, circular)
    }

    #[test]
    fn carbon_monoxide_faraday_a_matches_complex_finite_field() {
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, -1.066],
                },
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 1.066],
                },
            ],
            0,
        )
        .unwrap();
        check_faraday_lines(&molecule, "CO");
    }

    #[test]
    fn water_faraday_b_matches_complex_finite_field() {
        let molecule = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
        check_faraday_lines(&molecule, "H2O");
    }

    fn check_faraday_lines(molecule: &Molecule, label: &str) {
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.scf.energy_tolerance = 1e-14;
        options.scf.density_tolerance = 1e-12;
        options.scf.residual_tolerance = 1e-12;
        let config = ResponseSolverConfig {
            tolerance: 1e-12,
            ..Default::default()
        };
        let n_states = 6;
        let mut state = calculator
            .generate_scf_state(molecule, options.clone())
            .unwrap();
        let td = excitations_from_state(
            &mut state,
            &options,
            &TdOptions {
                n_states: n_states + 2,
                tolerance: 1e-10,
                ..Default::default()
            },
        )
        .unwrap();
        let analytic = spectrum(&mut state, n_states, &config).unwrap();
        assert!(analytic.converged, "{:?}", analytic.warnings);
        println!("{label} analytic Faraday bands {:?}", analytic.states);
        if label == "CO" {
            // On the molecular axis the phase vanishes. The bright Π
            // poles have orbital angular momentum ±1 and Zeeman slopes
            // ±1/(2c). Transverse fields do not split that pair to
            // first order. Averaging the signed strengths over the field
            // axes therefore gives −(d_x² + d_y²)/(3c) for either real
            // member, up to the AO overlap regularizer.
            let dipole = td.states[0].transition_dipole;
            let speed_of_light = crate::magnetic::giao::SPEED_OF_LIGHT_AU;
            let expected = -(dipole[0].powi(2) + dipole[1].powi(2)) / (3.0 * speed_of_light);
            let observed = analytic.states[0].faraday_a.unwrap();
            println!("CO lowest Π band A {observed:.8e}, axial closed form {expected:.8e}");
            assert!((observed - expected).abs() < 1e-6 * expected.abs());
        }
        let translated = Molecule::new(
            molecule
                .atoms()
                .iter()
                .cloned()
                .map(|mut atom| {
                    for (value, shift) in atom.position.iter_mut().zip([1.12, -0.41, 0.67]) {
                        *value += shift;
                    }
                    atom
                })
                .collect(),
            0,
        )
        .unwrap();
        let mut other = calculator
            .generate_scf_state(&translated, options.clone())
            .unwrap();
        let translated = spectrum(&mut other, n_states, &config).unwrap();
        assert_eq!(analytic.states.len(), translated.states.len());
        let mut translation_errors = [0.0_f64; 3];
        for (a, b) in analytic.states.iter().zip(&translated.states) {
            assert_eq!(a.faraday_a.is_some(), b.faraday_a.is_some());
            translation_errors[0] = translation_errors[0].max((a.omega - b.omega).abs());
            translation_errors[1] = translation_errors[1]
                .max((a.faraday_a.unwrap_or_default() - b.faraday_a.unwrap_or_default()).abs());
            translation_errors[2] = translation_errors[2].max((a.faraday_b - b.faraday_b).abs());
        }
        println!(
            "{label} MCD rigid translation maximum differences (energy, A, B): {translation_errors:?}"
        );
        assert!(translation_errors.iter().all(|&value| value < 1e-9));
        let mut start = 0;
        let segments: Vec<_> = analytic
            .states
            .iter()
            .map(|line| {
                let begin = start;
                while start < td.states.len() && (td.states[start].omega - line.omega).abs() < 1e-8
                {
                    start += 1;
                }
                assert!(start > begin, "unmatched zero-field pole {}", line.omega);
                begin..start
            })
            .collect();
        let expected: Vec<_> = analytic
            .states
            .iter()
            .flat_map(|line| {
                assert_eq!(line.faraday_c, 0.0);
                [line.faraday_a.unwrap_or_default(), line.faraday_b]
            })
            .collect();
        let steps = [0.24, 0.12, 0.06, 0.03];
        let estimates = steps.map(|h| {
            let mut values = vec![0.0; expected.len()];
            for axis in 0..3 {
                let (up, up_strength) = circular_strengths(&state, axis, h);
                let (down, down_strength) = circular_strengths(&state, axis, -h);
                for (line, cluster) in segments.iter().enumerate() {
                    let base = analytic.states[line].omega;
                    for root in cluster.clone() {
                        values[2 * line] += (up_strength[root] * (up[root] - base)
                            - down_strength[root] * (down[root] - base))
                            / (6.0 * h);
                        values[2 * line + 1] +=
                            (up_strength[root] - down_strength[root]) / (6.0 * h);
                    }
                }
            }
            println!("{label}: finite field {h} a.u. A and B per band {values:?}");
            values
        });
        for (term, name) in ["A", "B"].into_iter().enumerate() {
            let indices = (term..expected.len()).step_by(2);
            let scale = indices
                .clone()
                .map(|i| expected[i].abs())
                .fold(0.0_f64, f64::max);
            let raw = estimates.each_ref().map(|estimate| {
                indices
                    .clone()
                    .map(|i| (expected[i] - estimate[i]).abs())
                    .fold(0.0_f64, f64::max)
            });
            let richardson = indices
                .map(|i| (expected[i] - (4.0 * estimates[3][i] - estimates[2][i]) / 3.0).abs())
                .fold(0.0_f64, f64::max);
            println!(
                "{label} MCD {name} scale {scale:.8e}, field steps {steps:?}, \
                          absolute errors {raw:?}, Richardson {richardson:.3e}"
            );
            if (label, name) == ("CO", "A") || (label, name) == ("H2O", "B") {
                assert!(scale > 1e-6);
                assert!((3.5..=4.5).contains(&(raw[0] / raw[1])));
            }
            assert!(richardson < (1e-5 * scale).max(1e-9));
        }
    }
}
