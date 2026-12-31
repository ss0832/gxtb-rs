// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Difference references and general-basis fallbacks for periodic frozen rows.
//!
//! Default geometry-only EEQ basis calculations use analytic ACP, H0-anisotropy
//! and AES second derivatives in `frozen_total`. These central differences of
//! analytic frozen-P gradients remain independent validation references and
//! fallbacks for externally supplied or iterated basis charges. Their callers
//! must report `FiniteDifference` provenance when using a fallback.
//!
//! # The cell-preservation trap (root-caused here)
//!
//! These blocks displace one coordinate and rebuild the required operators
//! (or the full SCF state on the general fallback). Building the displaced `Molecule` with
//! `Molecule::with_charge_and_multiplicity` DROPS THE LATTICE, so the row is
//! silently differentiated along the MOLECULAR branch and the block comes back
//! plausible-looking but wrong. That bug was found twice in this codebase (the
//! `fock_geometry` channel fallback, and both molecular semi-analytic modules).
//! [`displaced_preserving_cell`] is now the SINGLE owner of that displacement,
//! and the molecular row modules call it too, so the trap cannot be re-entered
//! by writing a fourth copy. It now lives in the NEUTRAL
//! `crate::hessian::frozen_row` module, since it is not periodic and a
//! molecular caller reaching into a periodic module is how a duplicate starts.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::frozen_row::{frozen_row_fd_hessian, symmetrize};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;

/// The analytic frozen-`P` ACP gradient row.
///
/// `E_acp = Tr(P · H_acp)` with `H_acp = S_projᵀ W S_proj` a density-INDEPENDENT
/// operator (`dF/dP = 0`), so the whole row is `Tr(P0 · dH_acp/dR)` — the same
/// two calls the production assembly makes, with `P0` in place of the SCF
/// density. (`acp_hamiltonian_adjoint` is never populated on a production state,
/// so the assembly's second ACP block has no frozen counterpart; a state that
/// carried one would be a study configuration outside this path.)
pub(crate) fn acp_frozen_gradient_row(
    molecule: &Molecule,
    generated: &GeneratedScfState,
    density: &Matrix,
) -> Result<Vec<f64>> {
    let state = &generated.electronic_state;
    let missing = |what: &str| GxtbError::InvalidInput(format!("ACP frozen row: missing {what}"));
    let projector_overlap = state
        .acp_projector_overlap
        .as_ref()
        .ok_or_else(|| missing("projector overlap"))?;
    let derivatives = state
        .acp_projector_overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("projector overlap derivatives"))?;
    let acp = match state.acp_projector_weights.as_ref() {
        Some(weights) => {
            crate::formula::acp_energy_fock_weighted(projector_overlap, weights, density)?
        }
        None => crate::formula::acp_energy_fock(projector_overlap, density)?,
    };
    let gradient = crate::formula::acp_cartesian_gradient_from_derivatives(
        &acp.projector_overlap_adjoint,
        molecule.len(),
        derivatives,
    )?;
    Ok(gradient.iter().flat_map(|g| g.iter().copied()).collect())
}

/// SEMI-ANALYTIC periodic frozen-density ACP Hessian.
pub(crate) fn acp_periodic_frozen_density_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
    fd_step: f64,
) -> Result<Matrix> {
    if geometry_only_basis(options) {
        return geometry_row_hessian(molecule, fd_step, &|mol| {
            acp_geometry_row(calculator, mol, options, density)
        });
    }
    let raw = frozen_row_fd_hessian(
        calculator,
        molecule,
        options,
        fd_step,
        &|mol: &Molecule, generated: &GeneratedScfState| {
            acp_frozen_gradient_row(mol, generated, density)
        },
    )?;
    symmetrize(&raw)
}

/// SEMI-ANALYTIC periodic frozen-density AES Hessian.
pub(crate) fn aes_periodic_frozen_density_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
    fd_step: f64,
) -> Result<Matrix> {
    // With the default EEQ basis the frozen-P AES row is geometry-explicit
    // (shells, overlap and EEQ drivers rebuilt at the displaced geometry and
    // contracted with the reference density), so the displaced SCF states
    // this row discards are pure overhead. Preserve the general route for
    // iterated/externally supplied basis charges and diagnostic overrides.
    if geometry_only_basis(options) {
        return geometry_row_hessian(molecule, fd_step, &|mol| {
            aes_geometry_row(calculator, mol, options, density)
        });
    }
    let raw = frozen_row_fd_hessian(
        calculator,
        molecule,
        options,
        fd_step,
        &|mol: &Molecule, generated: &GeneratedScfState| {
            crate::hessian::frozen_aes_row::aes_frozen_gradient_row(
                calculator, mol, options, generated, density,
            )
        },
    )?;
    symmetrize(&raw)
}

/// SEMI-ANALYTIC periodic frozen-density H0-anisotropy Hessian.
pub(crate) fn h0_anisotropy_periodic_frozen_density_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
    fd_step: f64,
) -> Result<Matrix> {
    // With the default EEQ basis the operator is geometry-only. Rebuilding
    // every SCF and every unrelated 3N derivative family for each displaced
    // H0 row dominates a phonon calculation. Preserve the general route for
    // iterated/externally supplied basis charges and diagnostic overrides.
    if geometry_only_basis(options) {
        return geometry_row_hessian(molecule, fd_step, &|mol| {
            h0_geometry_row(calculator, mol, options, density)
        });
    }
    let raw = frozen_row_fd_hessian(
        calculator,
        molecule,
        options,
        fd_step,
        &|_mol: &Molecule, generated: &GeneratedScfState| {
            crate::hessian::frozen_h0aniso_molecular::h0_anisotropy_frozen_gradient_row(
                generated, density,
            )
        },
    )?;
    symmetrize(&raw)
}

/// Rebuild the same geometry drivers and H0 operator as state generation,
/// without converging a density that this frozen-density contraction discards.
fn h0_geometry_row(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
) -> Result<Vec<f64>> {
    use crate::integrals::resolve_generated_h0_anisotropy;
    let GeometryRowBasis {
        local,
        shells,
        basis_cn,
        ..
    } = geometry_row_basis(calculator, molecule, options)?;
    let parameters = calculator.parameters();
    let nao = shells.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);
    let (_, derivatives) = resolve_generated_h0_anisotropy(
        parameters,
        molecule,
        &shells,
        &basis_cn.derivatives,
        &local,
        nao,
    )?
    .ok_or_else(|| GxtbError::InvalidInput("H0-anisotropy frozen row: operator disabled".into()))?;
    derivatives
        .iter()
        .map(|d| density.trace_product(d))
        .collect()
}

pub(crate) fn geometry_only_basis(options: &GeneratedScfOptions) -> bool {
    !options.iterate_qvszp_basis_charges
        && options.initial_charge_derivatives.is_none()
        && crate::diagnostics::env_value("DIAG_FORCE_BASIS_CHARGES").is_none()
}

fn geometry_row_hessian(
    molecule: &Molecule,
    step: f64,
    row: &dyn Fn(&Molecule) -> Result<Vec<f64>>,
) -> Result<Matrix> {
    let ndof = 3 * molecule.len();
    let mut raw = Matrix::zeros(ndof, ndof);
    for b in 0..ndof {
        let plus = crate::hessian::frozen_row::displaced_preserving_cell(molecule, b, step)?;
        let minus = crate::hessian::frozen_row::displaced_preserving_cell(molecule, b, -step)?;
        let plus = row(&plus)?;
        let minus = row(&minus)?;
        if plus.len() != ndof || minus.len() != ndof {
            return Err(GxtbError::InvalidInput(
                "frozen geometry row length mismatch".into(),
            ));
        }
        for a in 0..ndof {
            raw[(a, b)] = (plus[a] - minus[a]) / (2.0 * step);
        }
    }
    symmetrize(&raw)
}

struct GeometryRowBasis {
    local: GeneratedScfOptions,
    shells: Vec<crate::integrals::ShellBasis>,
    basis_cn: crate::coordination::CoordinationResult,
    erf_cn: crate::coordination::CoordinationResult,
}

fn geometry_row_basis(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<GeometryRowBasis> {
    use crate::integrals::*;
    let parameters = calculator.parameters();
    let mut local = options.clone();
    local.include_derivative_buffers = true;
    let shifts = local.nn_shift_view();
    let cn = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
        parameters, molecule, shifts,
    )?;
    let basis_cn = if local.use_mctc_erf_coordination_for_qvszp_basis_cn {
        qvszp_mctc_erf_coordination_numbers(parameters, molecule)?
    } else if local.use_global_coordination_for_qvszp_basis_cn {
        cn.clone()
    } else {
        qvszp_basis_coordination_numbers(
            parameters,
            molecule,
            local.coordination_steepness,
            local.qvszp_basis_cn_pair_cutoff,
        )?
    };
    let charges = match local.initial_charges.as_ref() {
        Some(values) => values.clone(),
        None => eeqbc2025_basis_charges_with_shifts(parameters, molecule, shifts)?,
    };
    if local.initial_charge_derivatives.is_none() && local.initial_charges.is_none() {
        local.initial_charge_derivatives = Some(
            eeqbc2025_basis_charge_derivatives_analytic_with_shifts(parameters, molecule, shifts)?,
        );
    }
    let shells = build_shell_basis(
        parameters,
        molecule,
        &basis_cn.values,
        &cn.values,
        &charges,
        &local,
    )?;
    Ok(GeometryRowBasis {
        local,
        shells,
        basis_cn,
        erf_cn: cn,
    })
}

fn acp_geometry_row(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
) -> Result<Vec<f64>> {
    let GeometryRowBasis {
        local,
        shells,
        basis_cn,
        ..
    } = geometry_row_basis(calculator, molecule, options)?;
    let view = calculator
        .parameters()
        .gxtb_with_shifts(local.nn_shift_view());
    let (overlap, weights, derivatives) = crate::integrals::build_acp_projector_overlap(
        &view,
        molecule,
        &shells,
        &basis_cn.derivatives,
        &local,
        true,
    )?;
    let overlap = overlap
        .ok_or_else(|| GxtbError::InvalidInput("ACP frozen row: no projector overlap".into()))?;
    let derivatives = derivatives
        .ok_or_else(|| GxtbError::InvalidInput("ACP frozen row: no derivatives".into()))?;
    let acp = match weights {
        Some(weights) => crate::formula::acp_energy_fock_weighted(&overlap, &weights, density)?,
        None => crate::formula::acp_energy_fock(&overlap, density)?,
    };
    let gradient = crate::formula::acp_cartesian_gradient_from_derivatives(
        &acp.projector_overlap_adjoint,
        molecule.len(),
        &derivatives,
    )?;
    Ok(gradient.into_iter().flatten().collect())
}

/// Rebuild the same geometry drivers, shells and overlap as state
/// generation for the frozen-P AES row, without converging a density that
/// this frozen-density contraction discards. The overlap (and its
/// derivatives) feeds the frozen-P Mulliken charges of the reference
/// density; the band fold, the overlap diagonal shift and the
/// streaming-aware band options replicate the state assembly exactly, and
/// the row assembly is the shared
/// [`crate::hessian::frozen_aes_row::aes_frozen_gradient_row_with_inputs`]
/// body with the caller's options, so every branch matches the full-state
/// row by construction.
fn aes_geometry_row(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
) -> Result<Vec<f64>> {
    use crate::integrals::{
        build_ao_shell_map, build_overlap_matrices, build_periodic_band_matrices,
        periodic_band_cutoff,
    };
    let GeometryRowBasis {
        local,
        shells,
        basis_cn,
        erf_cn,
    } = geometry_row_basis(calculator, molecule, options)?;
    let (overlap, overlap_derivatives) = match molecule.cell() {
        Some(cell) => {
            // design §12 (response caching and streaming (iv)): the streamed gradient driver contracts the
            // band derivative families itself, so a streamed state carries no
            // parked families; the row rebuild mirrors the assembly switch.
            let band_options_storage;
            let band_options: &GeneratedScfOptions = if local.derivative_streaming {
                let mut streamed = local.clone();
                streamed.include_derivative_buffers = false;
                band_options_storage = streamed;
                &band_options_storage
            } else {
                &local
            };
            let band = build_periodic_band_matrices(
                molecule,
                cell,
                &shells,
                &erf_cn.derivatives,
                &basis_cn.derivatives,
                band_options,
                periodic_band_cutoff(&shells),
            )?;
            (band.raw_overlap, band.raw_overlap_derivatives)
        }
        None => {
            let (overlap, overlap_derivatives, _, _) =
                build_overlap_matrices(molecule, &shells, &basis_cn.derivatives, &local)?;
            (overlap, overlap_derivatives)
        }
    };
    let mut overlap = overlap;
    for i in 0..overlap.nrows() {
        overlap[(i, i)] += local.overlap_diagonal_shift;
    }
    let ao_shell = build_ao_shell_map(&shells);
    let inputs = crate::hessian::frozen_aes_row::AesFrozenRowInputs {
        shells: &shells,
        ao_shell: &ao_shell,
        overlap: &overlap,
        overlap_derivatives: &overlap_derivatives,
    };
    crate::hessian::frozen_aes_row::aes_frozen_gradient_row_with_inputs(
        calculator, molecule, options, &inputs, density,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    #[test]
    fn iterated_basis_is_not_silently_differentiated_as_cold_eeq() {
        let parameters = ParameterStore::from_path("data/parameters").unwrap();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.5, 0.0, 0.0],
                },
            ],
            0,
        )
        .unwrap();
        let mut options = GeneratedScfOptions::default();
        options.iterate_qvszp_basis_charges = true;
        let result = crate::hessian::overlap::RawOverlapHessianContext::build(
            &parameters,
            &molecule,
            &options,
            1e-3,
        );
        assert!(matches!(result, Err(GxtbError::NotImplemented { .. })));
    }

    #[test]
    fn constant_h0_override_has_zero_analytic_curvature() {
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.5, 0.1, 0.0],
                },
            ],
            0,
        )
        .unwrap()
        .with_cell(Lattice::new([[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]]).unwrap());
        let mut options = GeneratedScfOptions::default();
        let state = calculator
            .generate_scf_state(&molecule, options.clone())
            .unwrap();
        let density = state.electronic_state.density.as_ref().unwrap();
        let nao = density.nrows();
        let mut operator = Matrix::zeros(nao, nao);
        operator[(0, 0)] = 0.123;
        options.h0_anisotropy = Some(
            crate::integrals::GeneratedH0AnisotropyInput::with_derivatives(
                operator,
                vec![Matrix::zeros(nao, nao); 6],
            ),
        );
        let context = crate::hessian::overlap::RawOverlapHessianContext::build(
            calculator.parameters(),
            &molecule,
            &options,
            1e-3,
        )
        .unwrap();
        let analytic =
            crate::hessian::frozen_h0aniso_analytic::h0_anisotropy_frozen_density_hessian_analytic(
                &context,
                calculator.parameters(),
                &molecule,
                &options,
                density,
            )
            .unwrap();
        assert!(analytic.data().iter().all(|&x| x == 0.0));
        for step in [1e-3, 2e-3] {
            let reference = geometry_row_hessian(&molecule, step, &|mol| {
                h0_geometry_row(&calculator, mol, &options, density)
            })
            .unwrap();
            assert_eq!(analytic, reference);
        }
    }

    #[test]
    fn periodic_operator_analytic_matches_richardson_rows() {
        check_operator_rows(false);
    }

    #[test]
    fn periodic_operator_fixed_charges_match_richardson_rows() {
        check_operator_rows(true);
    }

    fn check_operator_rows(fixed_charges: bool) {
        use crate::hessian::frozen_acp_molecular::acp_molecular_frozen_density_hessian;
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let atoms = vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.13, 1.43, 1.06],
            },
            Atom {
                atomic_number: 1,
                position: [-0.17, -1.4, 1.05],
            },
        ];
        let cell = Lattice::new([[7., 0., 0.], [0.3, 7.1, 0.], [-0.2, 0.25, 6.9]]).unwrap();
        let water = Molecule::new(atoms.clone(), 0)
            .unwrap()
            .with_cell(cell.clone());
        let oh = Molecule::with_charge_and_multiplicity(atoms[..2].to_vec(), 0, 2)
            .unwrap()
            .with_cell(cell);

        let difference = |a: &Matrix, b: &Matrix| {
            a.data()
                .iter()
                .zip(b.data())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max)
        };
        // Predeclared: Richardson absolute 2e-8 Eh/bohr^2, symmetry and ASR
        // 2e-10; both steps must show the expected second-order convergence.
        for molecule in [water, oh] {
            let mut options = GeneratedScfOptions::default();
            crate::hessian::apply_periodic_hessian_reference_mixer(&molecule, &mut options);
            if fixed_charges {
                options.initial_charges = Some(if molecule.len() == 3 {
                    vec![-0.4, 0.2, 0.2]
                } else {
                    vec![-0.3, 0.3]
                });
            }
            let state = calculator
                .generate_scf_state(&molecule, options.clone())
                .unwrap();
            assert!(state.scf.converged);
            let density = state.electronic_state.density.as_ref().unwrap();
            for sector in ["ACP", "H0 anisotropy"] {
                let analytic_at = |mol: &Molecule| {
                    if sector == "ACP" {
                        let context = crate::hessian::overlap::RawOverlapHessianContext::build(
                            calculator.parameters(),
                            mol,
                            &options,
                            1e-3,
                        )
                        .unwrap();
                        acp_molecular_frozen_density_hessian(
                            &context,
                            calculator.parameters(),
                            mol,
                            &options,
                            density,
                        )
                        .unwrap()
                    } else {
                        let context = crate::hessian::overlap::RawOverlapHessianContext::build(
                            calculator.parameters(),
                            mol,
                            &options,
                            1e-3,
                        )
                        .unwrap();
                        crate::hessian::frozen_h0aniso_analytic::h0_anisotropy_frozen_density_hessian_analytic(&context, calculator.parameters(), mol, &options, density).unwrap()
                    }
                };
                let compute = || analytic_at(&molecule);
                let row = |mol: &Molecule| {
                    if sector == "ACP" {
                        acp_geometry_row(&calculator, mol, &options, density)
                    } else {
                        h0_geometry_row(&calculator, mol, &options, density)
                    }
                };
                let one = rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap()
                    .install(compute);
                let analytic = rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .build()
                    .unwrap()
                    .install(compute);
                assert_eq!(
                    one.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    analytic
                        .data()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                let coarse = geometry_row_hessian(&molecule, 2e-3, &row).unwrap();
                let fine = geometry_row_hessian(&molecule, 1e-3, &row).unwrap();
                let richardson = fine.scaled(4.0).sub(&coarse).unwrap().scaled(1.0 / 3.0);
                let error = difference(&analytic, &richardson);
                let ec = difference(&analytic, &coarse);
                let ef = difference(&analytic, &fine);
                eprintln!(
                    "{sector} periodic fixed_q={fixed_charges} nat={} coarse={ec:.3e} fine={ef:.3e} Richardson={error:.3e}",
                    molecule.len()
                );
                assert!(error < 2e-8, "Richardson error {error}");
                assert!(ef < 0.4 * ec + 2e-10, "no step convergence: {ec} -> {ef}");
                assert!(analytic.data().iter().any(|v| v.abs() > 1e-5));
                for a in 0..analytic.nrows() {
                    for b in 0..analytic.ncols() {
                        assert!((analytic[(a, b)] - analytic[(b, a)]).abs() < 2e-10);
                    }
                    for axis in 0..3 {
                        let sum: f64 = (0..molecule.len())
                            .map(|atom| analytic[(a, 3 * atom + axis)])
                            .sum();
                        assert!(sum.abs() < 2e-10, "ASR {sum}");
                    }
                }
                let isolated = Molecule::with_charge_and_multiplicity(
                    molecule.atoms().to_vec(),
                    0,
                    molecule.spin_multiplicity(),
                )
                .unwrap();
                let molecular = analytic_at(&isolated);
                assert!(
                    difference(&analytic, &molecular) > 1e-5,
                    "periodic image contribution is vacuous"
                );
            }
        }
    }

    #[test]
    fn periodic_aes_analytic_matches_richardson_rows() {
        check_aes_rows(false);
    }

    #[test]
    fn periodic_aes_fixed_charges_match_richardson_rows() {
        check_aes_rows(true);
    }

    fn check_aes_rows(fixed_charges: bool) {
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let atoms = vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.13, 1.43, 1.06],
            },
            Atom {
                atomic_number: 1,
                position: [-0.17, -1.4, 1.05],
            },
        ];
        let cell = Lattice::new([[7., 0., 0.], [0.3, 7.1, 0.], [-0.2, 0.25, 6.9]]).unwrap();
        let water = Molecule::new(atoms.clone(), 0)
            .unwrap()
            .with_cell(cell.clone());
        let oh = Molecule::with_charge_and_multiplicity(atoms[..2].to_vec(), 0, 2)
            .unwrap()
            .with_cell(cell);

        let difference = |a: &Matrix, b: &Matrix| {
            a.data()
                .iter()
                .zip(b.data())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max)
        };
        // Predeclared: Richardson absolute 2e-8 Eh/bohr^2, symmetry and ASR
        // 2e-10; both steps must show the expected second-order convergence.
        for molecule in [water, oh] {
            let mut options = GeneratedScfOptions::default();
            crate::hessian::apply_periodic_hessian_reference_mixer(&molecule, &mut options);
            if fixed_charges {
                options.initial_charges = Some(if molecule.len() == 3 {
                    vec![-0.4, 0.2, 0.2]
                } else {
                    vec![-0.3, 0.3]
                });
            }
            let state = calculator
                .generate_scf_state(&molecule, options.clone())
                .unwrap();
            assert!(state.scf.converged);
            let density = state.electronic_state.density.as_ref().unwrap();
            {
                let sector = "AES";
                let analytic_at = |mol: &Molecule| {
                    crate::response::strain_frozen::aes_cartesian_hessian_jet(
                        &calculator,
                        mol,
                        &options,
                        density,
                        state
                            .electronic_state
                            .aes_atomic_multipoles
                            .as_ref()
                            .unwrap(),
                    )
                    .unwrap()
                };
                let compute = || analytic_at(&molecule);
                let row = |mol: &Molecule| aes_geometry_row(&calculator, mol, &options, density);
                let one = rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap()
                    .install(compute);
                let analytic = rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .build()
                    .unwrap()
                    .install(compute);
                assert_eq!(
                    one.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    analytic
                        .data()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                let coarse = geometry_row_hessian(&molecule, 2e-3, &row).unwrap();
                let fine = geometry_row_hessian(&molecule, 1e-3, &row).unwrap();
                let richardson = fine.scaled(4.0).sub(&coarse).unwrap().scaled(1.0 / 3.0);
                let error = difference(&analytic, &richardson);
                let ec = difference(&analytic, &coarse);
                let ef = difference(&analytic, &fine);
                eprintln!(
                    "{sector} periodic fixed_q={fixed_charges} nat={} coarse={ec:.3e} fine={ef:.3e} Richardson={error:.3e}",
                    molecule.len()
                );
                assert!(error < 2e-8, "Richardson error {error}");
                assert!(ef < 0.4 * ec + 2e-10, "no step convergence: {ec} -> {ef}");
                assert!(analytic.data().iter().any(|v| v.abs() > 1e-5));
                for a in 0..analytic.nrows() {
                    for b in 0..analytic.ncols() {
                        assert!((analytic[(a, b)] - analytic[(b, a)]).abs() < 2e-10);
                    }
                    for axis in 0..3 {
                        let sum: f64 = (0..molecule.len())
                            .map(|atom| analytic[(a, 3 * atom + axis)])
                            .sum();
                        assert!(sum.abs() < 2e-10, "ASR {sum}");
                    }
                }
                // The production route, by the chain rule through the moments.
                let context = crate::hessian::overlap::RawOverlapHessianContext::build(
                    calculator.parameters(),
                    &molecule,
                    &options,
                    1.0e-3,
                )
                .unwrap();
                let electronic = &state.electronic_state;
                let chain = || {
                    super::super::aes_second::aes_periodic_hessian(
                        calculator.parameters(),
                        &molecule,
                        &options,
                        &context,
                        density,
                        electronic.aes_atomic_multipoles.as_ref().unwrap(),
                        electronic.aes_atomic_multipole_derivatives.as_ref().unwrap(),
                    )
                    .unwrap()
                    .expect("the chain-rule route")
                };
                let on = |threads: usize| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap()
                        .install(chain)
                };
                let (one, four) = (on(1), on(4));
                assert_eq!(difference(&one, &four), 0.0, "depends on the thread count");
                let against_jet = difference(&one, &analytic);
                let against_rows = difference(&one, &richardson);
                eprintln!("chain rule: jet {against_jet:.3e} Richardson {against_rows:.3e}");
                assert!(against_jet < 1e-10, "chain rule against the jet: {against_jet}");
                assert!(against_rows < 2e-8, "chain rule against the rows: {against_rows}");
                let isolated = Molecule::with_charge_and_multiplicity(
                    molecule.atoms().to_vec(),
                    0,
                    molecule.spin_multiplicity(),
                )
                .unwrap();
                let molecular = analytic_at(&isolated);
                assert!(
                    difference(&analytic, &molecular) > 1e-5,
                    "periodic image contribution is vacuous"
                );
            }
        }
    }

    #[test]
    fn geometry_only_operator_rows_match_full_periodic_state() {
        check_geometry_rows(false);
    }

    #[test]
    fn fixed_charge_geometry_rows_match_full_periodic_state() {
        check_geometry_rows(true);
    }

    fn check_geometry_rows(fixed_charges: bool) {
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.4, 1.05],
                },
            ],
            0,
        )
        .unwrap()
        .with_cell(Lattice::new([[12., 0., 0.], [0., 13., 0.], [0., 0., 14.]]).unwrap());
        let mut options = GeneratedScfOptions::default();
        if fixed_charges {
            options.initial_charges = Some(vec![-0.4, 0.2, 0.2]);
        }
        let base = calculator
            .generate_scf_state(&molecule, options.clone())
            .unwrap();
        let density = base.electronic_state.density.as_ref().unwrap();
        for delta in [0.0, 1e-3, -5e-4] {
            let displaced =
                crate::hessian::frozen_row::displaced_preserving_cell(&molecule, 4, delta).unwrap();
            let generated = calculator
                .generate_scf_state(&displaced, options.clone())
                .unwrap();
            let reference =
                crate::hessian::frozen_h0aniso_molecular::h0_anisotropy_frozen_gradient_row(
                    &generated, density,
                )
                .unwrap();
            let fast = h0_geometry_row(&calculator, &displaced, &options, density).unwrap();
            let acp_reference = acp_frozen_gradient_row(&displaced, &generated, density).unwrap();
            let acp_fast = acp_geometry_row(&calculator, &displaced, &options, density).unwrap();
            assert!(
                acp_reference.iter().any(|v| v.abs() > 1e-8),
                "vacuous ACP row"
            );
            for (a, b) in acp_fast.iter().zip(&acp_reference) {
                assert!((a - b).abs() < 2e-11, "ACP {a} vs {b}");
            }
            let aes_reference = crate::hessian::frozen_aes_row::aes_frozen_gradient_row(
                &calculator,
                &displaced,
                &options,
                &generated,
                density,
            )
            .unwrap();
            let aes_fast = aes_geometry_row(&calculator, &displaced, &options, density).unwrap();
            assert_eq!(aes_fast.len(), aes_reference.len());
            assert!(
                aes_reference.iter().any(|v| v.abs() > 1e-8),
                "vacuous AES row"
            );
            for (a, b) in aes_fast.iter().zip(&aes_reference) {
                assert!((a - b).abs() < 2e-11, "AES {a} vs {b}");
            }
            assert_eq!(fast.len(), reference.len());
            assert!(reference.iter().any(|v| v.abs() > 1e-8), "vacuous row");
            for (a, b) in fast.iter().zip(&reference) {
                assert!((a - b).abs() < 2e-11, "{a} vs {b}");
            }
        }
    }
}
