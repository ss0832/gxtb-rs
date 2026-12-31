// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use crate::calculator::ElectronicState;
use crate::coordination::{
    CoordinationResult, coordination_threshold, d4_erf_coordination_numbers, logistic_coordination,
    logistic_coordination_radial_derivative,
};
use crate::error::{GxtbError, Result};
use crate::formula::{
    AesAtomicMultipolePotential, CartesianGaussianPrimitive, ContractedGaussian,
    D4ElementReferenceTable, D4ModelUpdateOptions, D4ReferenceState, D4SRevBundle,
    D4TanhParameters, DiatomicChannelScales, DispersionModel, DispersionSpec, Eeqbc2025Input,
    EhtShell, QvszpCoefficientResponse, acp_energy_with_hamiltonian, acp_hamiltonian,
    acp_hamiltonian_weighted, aes_atomic_multipole_energy_potential,
    aes_atomic_multipole_energy_potential_fock, bocorr_energy_fock_dual,
    bocorr_energy_fock_overlap, build_eht_hamiltonian, cartesian_angular_tuples,
    diatomic_frame_scaled_overlap, eeqbc2025_charge_derivatives_analytic, eeqbc2025_solve, erf,
    first_order_offsite_energy_potential_gradient_with_atoms, first_order_onsite_energy_potential,
    fourth_order_charge_energy_potential, gbocorr_kernel, gbocorr_kernel_deriv_r,
    gbocorr_pair_prefactor, gbocorr_pair_radius, gxtb_effective_coulomb_eta,
    gxtb_effective_coulomb_eta_deriv_cn, gxtb_effective_coulomb_gamma,
    gxtb_effective_coulomb_gamma_deriv_eta_i, gxtb_effective_coulomb_gamma_deriv_r,
    h0_anisotropy_dipole_field, h0_anisotropy_matrix_from_dipole_field, h0_multipole_integral_cgto,
    h0_shell_level, h0_shell_level_deriv_cn, h0_shift_multipole_integrals,
    h0_shift_multipole_integrals_derivative, mfx_energy_fock, mfx_energy_fock_overlap_post_scaled,
    mfx_offsite_gamma, mfx_offsite_gamma_deriv_r, mfx_shell_weight,
    ofx_dual_density_overlap_derivatives, ofx_symmetric_dual_fock_to_ao, ofx_symv_work_vectors,
    onsite_ofx_energy_fock_adjoint, overlap_cgto, primitive_overlap, qvszp_dynamic_coefficients,
    qvszp_dynamic_coefficients_from_qeff, reference_offsite_energy_potential_gradient_with_atoms,
    spherical_overlap_from_cartesian, spherical_shell_size, spin_energy_potential_gradient,
    symmetric_dual_density, third_order_onsite_shell_energy_potential,
    third_order_twobody_energy_potential,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::{GxtbParameterView, ParameterStore};
use crate::profiler;
use crate::scf::{
    ScfCycleInfo, ScfInput, ScfOptions, ScfPotential, ScfResult, UnrestrictedScfInput,
    UnrestrictedScfPotential, UnrestrictedScfResult, add_shell_population_potential_to_ao,
    add_shell_potential_to_ao, density_from_orbitals_fermi, generalized_symmetric_eigen,
    mulliken_atomic_charges, mulliken_shell_charges, mulliken_shell_populations,
    run_density_mixed_scf_with_potential, run_scf_with_potential,
    run_unrestricted_scf_with_potential, spin_density_from_orbitals_fermi,
    updown_to_total_magnet_values,
};

const DEFAULT_COORDINATION_STEEPNESS: f64 = 2.0;
const DEFAULT_OVERLAP_SHIFT: f64 = 1.0e-8;
const DEFAULT_DERIVATIVE_STEP: f64 = 1.0e-5;
const DEFAULT_QVSZP_BASIS_CN_PAIR_CUTOFF: f64 = 5.0e-2;
pub(crate) const QVSZP_BASIS_CN_KCN: f64 = 3.75;
pub(crate) const QVSZP_BASIS_CN_NORM_EXP: f64 = 1.0;
/// Real-space image cutoff for the PERIODIC q-vSZP basis CN (mctc ncoord
/// default; the erf kernel is < 1e-100 there for any element pair).
pub(crate) const QVSZP_BASIS_CN_PERIODIC_CUTOFF: f64 = 40.0;
const MAX_SUPPORTED_ANGULAR_MOMENTUM: usize = 4;
const GXTB_FIRST_ORDER_SWITCH_KDIS: f64 = 0.025;
const GXTB_FIRST_ORDER_SWITCH_KX: f64 = 1.0;
const GXTB_FIRST_ORDER_SWITCH_KS: f64 = 0.666_666_666;
const GXTB_EFFECTIVE_CHARGE_GEXP: f64 = 1.0;

// Module layout (split from the former single-file integrals.rs; the glob
// re-exports below preserve the original flat `crate::integrals::*` API).
//
// Data flow of a single-point calculation:
//   state_generation::generate_qvszp_scf_state   (outer q-vSZP loop)
//     └─ cycle_build::build_generated_cycle      (one outer iteration)
//          ├─ basis            q-vSZP shells + overlap matrices
//          ├─ term_parameters  first-order switch / anisotropy / AES params
//          ├─ h0_anisotropy    H0 dipole-field matrix
//          ├─ charge_kernels   gamma2/3/4, mu, tau3, MFX/BOCORR/OFX kernels
//          ├─ aes_build        AES moment blocks + atomic multipoles
//          ├─ aux_build        D4 tables, ACP projector, distances
//          └─ potential        GeneratedSccPotential (per-cycle energy/Fock)
//               └─ scf_drivers (+ mixers)  inner SCF to self-consistency
//   options   run options + result containers
//   support   shared validation/small helpers
//
// Adding a new energy term: add its kernel builder to charge_kernels (or a
// new sibling), wire it into cycle_build, and evaluate it inside
// potential::nonlinear_energy_and_fock_inner_with_variables (register a
// `record_energy!`/`record_shell_tf!` entry so the term shows up in the
// diagnostics and the per-term parity tooling).
mod aes_build;
mod aes_geometry_periodic;
mod aux_build;
mod basis;
mod charge_kernels;
mod charge_pair_sums;
mod charge_kernels_matfree;
mod charge_stage;
mod cycle_build;
pub(crate) mod density_derivative;
mod derivative_sink;
mod direct_aux;
pub(crate) mod direct_minimization;
mod h0_anisotropy;
pub(crate) mod image_folds;
pub(crate) mod pair_curvature;
pub(crate) mod image_kernel;
pub(crate) mod kscf;
mod mixers;
mod options;
mod orbital_filling;
mod periodic_band;
mod potential;
pub mod registry;
pub(crate) mod roks;
mod scf_drivers;
mod state_generation;
mod support;
mod term_parameters;

pub(crate) use aes_build::*;
pub(crate) use aes_geometry_periodic::*;
pub use aux_build::AcpProjectorDerivativePieces;
pub(crate) use aux_build::*;
pub(crate) use basis::*;
pub use charge_kernels::*;
pub use charge_kernels_matfree::PeriodicGamma2Operator;
pub(crate) use charge_stage::*;
pub(crate) use cycle_build::*;
pub(crate) use derivative_sink::*;
pub(crate) use h0_anisotropy::*;
#[cfg(test)]
pub(crate) use image_folds::with_general_route;
pub(crate) use kscf::*;
pub use kscf::{BandCharacter, SpectralEdges, KscfBands, OCCUPIED_FLOOR, kpoint_realspace_blocks, kpoint_realspace_blocks_of};
pub(crate) use mixers::*;
pub use options::*;
pub(crate) use orbital_filling::*;
pub(crate) use periodic_band::*;
pub use roks::{
    PeriodicRoks, PeriodicRoksRequest, RoksDriver, RoksGradient, RoksReference, periodic_roks,
    restricted_open_shell_gradient, restricted_open_shell_reference,
};
/// How much TRANSIENT one parallel batch of a shell-pair loop may hold live.
///
/// Three loops in this crate stage per-pair blocks, run them through the
/// thread pool, and scatter the results: the overlap family
/// (`integrals::basis`), the ACP projector family (`integrals::aux_build`)
/// and the AO moment integrals (`multipole`). Each one was chunked by a FIXED
/// PAIR COUNT (64, 16 and 1024), which bounds the memory only at the size the
/// constant was chosen for and otherwise buys a pool-wide barrier per chunk.
///
/// MEASURED (survey): 53 % of `setup.overlap` and 26.7 % of
/// `setup.acp` were barrier/imbalance, and the moment loop paid 6.656 s
/// against 3.267 s unchunked at 192 atoms / 8 threads while the peak RSS over
/// the whole sweep moved by 0.2 %.
///
/// So the policy is stated in BYTES and the batch size is derived from it.
/// The documented invariant of each loop — "the live staging is bounded" — is
/// unchanged and is now enforced in the units it was always about; where a
/// system's transient is small the derived batch exceeds the pair list and
/// the loop runs as one batch, which is where the time comes back.
pub(crate) const PAIR_BATCH_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// The batch size that spends at most [`PAIR_BATCH_BUDGET_BYTES`], given the
/// transient ONE pair stages.
///
/// At least one pair is always allowed: a budget that rounded to zero would
/// stop the loop rather than bound it.
pub(crate) fn pair_batch_size(bytes_per_pair: usize) -> usize {
    (PAIR_BATCH_BUDGET_BYTES / bytes_per_pair.max(1)).max(1)
}

pub use potential::*;
pub(crate) use scf_drivers::*;
pub use state_generation::*;
pub(crate) use support::*;
pub use term_parameters::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;

    fn water_like_molecule() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.7, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.4, 1.6, 0.0],
                },
            ],
            0,
        )
        .unwrap()
    }

    fn magnesium_sulfide_molecule() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 12,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 16,
                    position: [2.8, 0.1, 0.0],
                },
            ],
            0,
        )
        .unwrap()
    }

    fn test_parameters() -> ParameterStore {
        ParameterStore::from_path("data/parameters").unwrap()
    }

    fn generated_unit_subset_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.max_cycles = 24;
        options.scf.energy_tolerance = 1.0e2;
        options.scf.density_tolerance = 1.0e2;
        options.scf.residual_tolerance = 1.0e2;
        options.scc_max_cycles = 2;
        options.scc_charge_tolerance = 1.0e2;
        options.include_derivative_buffers = false;
        options.include_first_order_charge = false;
        options.include_second_order_charge = false;
        options.include_third_order_charge = false;
        options.include_fourth_order_charge = false;
        options.include_acp = false;
        options.include_aes = false;
        options.include_mfx = false;
        options.include_ofx = false;
        options.include_d4 = false;
        options.include_h0_anisotropy = false;
        options
    }

    /// PBC Phase 5b regression: the q-vSZP BASIS CN must be built with
    /// lattice images. The old molecular pair loop on a supercell gave every
    /// replica a different edge-truncated CN (O(1) errors on dense crystals),
    /// desymmetrizing the charge-dependent basis and breaking the
    /// block-circulant structure of the k-point SCF.
    #[test]
    fn qvszp_basis_cn_periodic_replica_and_supercell_invariant() {
        use crate::periodic::{Lattice, supercell};
        let parameters = test_parameters();
        // Dense NaCl-like rock-salt primitive cell (a = 5.64 Å in bohr).
        let h = 5.64 * 1.889_726_124_626_2 / 2.0;
        let primitive = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h, h, h],
                },
            ],
            0,
        )
        .unwrap()
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).unwrap());

        let cn_primitive = qvszp_mctc_erf_coordination_numbers(&parameters, &primitive).unwrap();
        // Non-vacuous: lattice images must contribute (the bare 2-atom
        // molecule has CN < 1, the crystal is ~6-coordinated).
        let bare = Molecule::new(primitive.atoms().to_vec(), 0).unwrap();
        let cn_bare = qvszp_mctc_erf_coordination_numbers(&parameters, &bare).unwrap();
        for (crystal, molecular) in cn_primitive.values.iter().zip(cn_bare.values.iter()) {
            assert!(
                (crystal - molecular).abs() > 1.0,
                "periodic basis CN indistinguishable from the molecular loop: \
                 {crystal} vs {molecular}"
            );
        }

        // Replica + supercell invariance on a 2×1×1 torus.
        let doubled = supercell(&primitive, [2, 1, 1]).unwrap();
        let cn_doubled = qvszp_mctc_erf_coordination_numbers(&parameters, &doubled).unwrap();
        let nat = primitive.len();
        for atom in 0..doubled.len() {
            let original = atom % nat;
            assert!(
                (cn_doubled.values[atom] - cn_primitive.values[original]).abs() < 1.0e-10,
                "q-vSZP basis CN not supercell/replica invariant at atom {atom}: \
                 {} vs {}",
                cn_doubled.values[atom],
                cn_primitive.values[original]
            );
        }
    }

    #[test]
    fn generated_default_includes_second_order_reference_branch() {
        let options = GeneratedScfOptions::default();
        assert!(options.include_second_order_reference);
    }

    #[test]
    fn generated_second_order_reference_uses_reference_shell_charge() {
        let molecule = water_like_molecule();
        let parameters = test_parameters();
        let mut options = generated_unit_subset_options();
        options.include_second_order_charge = true;
        let generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();

        let reference = generated
            .electronic_state
            .charge_first_order_delta_reference
            .as_ref()
            .expect("second-order reference shell charge");
        let view = parameters.gxtb();
        let expected = [
            view.reference_shell_charge(8, 0).unwrap(),
            view.reference_shell_charge(8, 1).unwrap(),
            view.reference_shell_charge(1, 0).unwrap(),
            view.reference_shell_charge(1, 0).unwrap(),
        ];
        assert_eq!(reference.len(), expected.len());
        for (actual, expected) in reference.iter().zip(expected.iter()) {
            assert!((actual - expected).abs() < 1.0e-14);
        }
    }

    #[test]
    fn generated_default_reproduction_requires_analytic_derivatives() {
        let molecule = water_like_molecule();
        let parameters = test_parameters();
        let mut options = generated_unit_subset_options();
        options.include_derivative_buffers = true;
        let _generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();
    }

    #[test]
    fn generated_qvszp_h0_basis_matches_reference_active_shells() {
        let molecule = water_like_molecule();
        let parameters = test_parameters();
        let options = generated_unit_subset_options();
        let generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();

        assert_eq!(generated.shell_count, 4);
        assert_eq!(generated.ao_count, 6);
        assert_eq!(generated.shell_charges.len(), 4);
        assert_eq!(generated.shell_atoms, vec![0, 0, 1, 2]);
    }

    #[test]
    fn generated_qvszp_h0_basis_probe_can_include_zero_reference_polarization_shells() {
        let molecule = water_like_molecule();
        let parameters = test_parameters();
        let mut options = generated_unit_subset_options();
        options.include_zero_reference_basis_shells = true;
        let generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();

        assert_eq!(generated.shell_count, 7);
        assert_eq!(generated.ao_count, 17);
        assert_eq!(generated.shell_charges.len(), 7);
        assert_eq!(generated.shell_atoms, vec![0, 0, 0, 1, 1, 2, 2]);
    }

    #[test]
    fn generated_scf_charge_trace_records_isolated_charge_components() {
        let molecule = water_like_molecule();
        let parameters = test_parameters();
        let mut options = generated_unit_subset_options();
        options.trace_charge_iterations = true;
        options.include_first_order_charge = true;
        options.include_second_order_charge = true;
        options.include_third_order_charge = true;
        options.include_fourth_order_charge = true;

        let generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();

        assert!(!generated.charge_trace.is_empty());
        for (index, frame) in generated.charge_trace.iter().enumerate() {
            assert_eq!(frame.evaluation, index + 1);
            assert_eq!(frame.shell_charges.len(), generated.shell_count);
            assert_eq!(frame.atomic_charges.len(), molecule.len());
            assert!(frame.first_order_energy.is_finite());
            assert!(frame.second_order_energy.is_finite());
            assert!(frame.third_order_energy.is_finite());
            assert!(frame.fourth_order_energy.is_finite());
        }
    }

    #[test]
    fn generated_open_shell_reproduction_builds_spin_container() {
        let molecule =
            Molecule::with_charge_and_multiplicity(water_like_molecule().atoms().to_vec(), 1, 2)
                .unwrap();
        let parameters = test_parameters();
        let mut options = generated_unit_subset_options();
        options.include_aes = false;
        let generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();
        assert!(generated.unrestricted_scf.is_some());
        assert!(generated.electronic_state.alpha_density.is_some());
        assert!(generated.electronic_state.beta_density.is_some());
        let moments = generated.electronic_state.spin_moments.unwrap();
        let coupling = generated.electronic_state.spin_coupling.unwrap();
        assert_eq!(moments.len(), generated.shell_count);
        assert_eq!(
            coupling.len(),
            generated.shell_count * generated.shell_count
        );
        assert!(moments.iter().any(|value| value.abs() > 0.0));
        assert!(coupling.iter().any(|value| value.abs() > 0.0));
    }

    #[test]
    fn h0_anisotropy_pair_parameters_are_built_from_parameter_tables() {
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 1.8],
                },
            ],
            0,
        )
        .unwrap();
        let parameters = test_parameters();
        let view = parameters.gxtb();
        let pair = build_h0_anisotropy_pair_parameters(&molecule, &view).unwrap();
        let expected_scale = view.h0_anisotropy_dipole_scale_pair(1, 8).unwrap();
        let expected_r0 = view.h0_anisotropy_reference_distance(1, 8).unwrap();
        assert!((pair.alpha - 1.5).abs() < 1.0e-14);
        assert!((view.h0_anisotropy_radius(1).unwrap() - 0.761559557447).abs() < 1.0e-12);
        assert!(
            (expected_r0 - 2.263872).abs() < 1.0e-9,
            "reference get_anisotropy O-H r0 {expected_r0}"
        );
        assert!((pair.dipole_scales[(0, 1)] - expected_scale).abs() < 1.0e-14);
        assert!((pair.reference_distances[(0, 1)] - expected_r0).abs() < 1.0e-14);
        assert_eq!(pair.dipole_scales[(0, 1)], pair.dipole_scales[(1, 0)]);
        assert_eq!(
            pair.reference_distances[(0, 1)],
            pair.reference_distances[(1, 0)]
        );
    }

    #[test]
    fn generated_aes_and_h0_anisotropy_share_pair_radii_but_not_dipole_scales() {
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 1.8],
                },
            ],
            0,
        )
        .unwrap();
        let parameters = test_parameters();
        let view = parameters.gxtb();
        let aes = build_aes_multipole_parameters(&molecule, &view).unwrap();
        let h0 = build_h0_anisotropy_pair_parameters(&molecule, &view).unwrap();

        assert_eq!(aes.dipole_scales.len(), molecule.len());
        assert_eq!(aes.radii.len(), molecule.len());
        assert_eq!(aes.pair_radii.len(), molecule.len() * molecule.len());
        assert!((aes.damping.amplitude[0]).is_finite());
        assert!(
            (aes.dipole_scales[0] - h0.dipole_scales[(0, 0)]).abs() > 1.0e-12,
            "AES dipole scaling must not be substituted with H0 anisotropy scaling"
        );
        assert!(
            (aes.pair_radii[1] - h0.reference_distances[(0, 1)]).abs() < 1.0e-14,
            "H0 anisotropy r0 follows the same packed VDW pair-radius path"
        );
    }

    #[test]
    fn generated_h0_anisotropy_input_validates_matrix_dimensions() {
        let input = GeneratedH0AnisotropyInput::new(Matrix::zeros(3, 3));
        let error = validate_generated_h0_anisotropy(Some(&input), 2, 1, true).unwrap_err();
        match error {
            GxtbError::DimensionMismatch { context, .. } => {
                assert!(context.contains("H0 anisotropy matrix"));
            }
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn generated_h0_anisotropy_input_keeps_derivatives_only_when_requested() {
        let matrix = Matrix::zeros(2, 2);
        let derivatives = vec![
            Matrix::zeros(2, 2),
            Matrix::zeros(2, 2),
            Matrix::zeros(2, 2),
        ];
        let input = GeneratedH0AnisotropyInput::with_derivatives(matrix.clone(), derivatives);
        let without = validate_generated_h0_anisotropy(Some(&input), 2, 1, false)
            .unwrap()
            .unwrap();
        assert_eq!(without.0, matrix);
        assert!(without.1.is_empty());
        let with = validate_generated_h0_anisotropy(Some(&input), 2, 1, true)
            .unwrap()
            .unwrap();
        assert_eq!(with.1.len(), 3);
    }

    #[test]
    fn generated_unit_subset_carries_qvszp_scf_without_derivative_buffers() {
        let molecule = water_like_molecule();
        let parameters = test_parameters();
        let options = generated_unit_subset_options();
        let generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();
        assert!(generated.ao_count > molecule.len());
        assert_eq!(generated.overlap.nrows(), generated.ao_count);
        assert_eq!(generated.h0.nrows(), generated.ao_count);
        assert!(generated.electronic_state.density.is_some());
        assert!(generated.scc_cycles >= 1);
        assert_eq!(generated.shell_charges.len(), generated.shell_count);
        assert_eq!(generated.atomic_charges.len(), molecule.len());
        assert!(generated.electronic_state.charge_first_order_mu.is_none());
        assert!(
            generated
                .electronic_state
                .charge_first_order_delta_reference
                .is_none()
        );
        assert!(generated.electronic_state.charge_gamma2.is_none());
        assert!(generated.electronic_state.charge_gamma3_shell.is_none());
        assert!(generated.electronic_state.charge_tau3.is_none());
        assert!(generated.electronic_state.acp_projector_overlap.is_none());
        assert!(generated.electronic_state.aes_kernel.is_none());
        assert_eq!(
            generated
                .electronic_state
                .h0_scaled_overlap_derivatives
                .as_ref()
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            generated
                .electronic_state
                .h0_shell_level_derivatives
                .as_ref()
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn generated_h0_anisotropy_is_built_from_parameter_tables() {
        let molecule = water_like_molecule();
        let parameters = test_parameters();
        let mut options = generated_unit_subset_options();
        options.include_h0_anisotropy = true;
        options.include_derivative_buffers = true;
        let generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();
        let anisotropy = generated.electronic_state.h0_anisotropy.unwrap();
        assert_eq!(anisotropy.nrows(), generated.ao_count);
        assert_eq!(anisotropy.ncols(), generated.ao_count);
        assert!(anisotropy.max_abs() > 0.0);
        let derivatives = generated
            .electronic_state
            .h0_anisotropy_derivatives
            .unwrap();
        assert_eq!(derivatives.len(), 3 * molecule.len());
        assert!(derivatives.iter().any(|matrix| matrix.max_abs() > 0.0));
    }

    #[test]
    fn generated_h0_anisotropy_matrix_is_carried_through_scf_state() {
        let molecule = water_like_molecule();
        let parameters = test_parameters();
        let options = generated_unit_subset_options();
        let base = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();

        let mut anisotropy = Matrix::zeros(base.ao_count, base.ao_count);
        anisotropy[(0, 0)] = 0.01;
        let mut shifted_options = generated_unit_subset_options();
        shifted_options.include_derivative_buffers = true;
        shifted_options.h0_anisotropy = Some(GeneratedH0AnisotropyInput::with_derivatives(
            anisotropy.clone(),
            vec![Matrix::zeros(base.ao_count, base.ao_count); 3 * molecule.len()],
        ));
        let generated = generate_qvszp_scf_state(&parameters, &molecule, &shifted_options).unwrap();
        assert_eq!(
            generated.electronic_state.h0_anisotropy.unwrap(),
            anisotropy
        );
        assert_eq!(
            generated
                .electronic_state
                .h0_anisotropy_derivatives
                .unwrap()
                .len(),
            3 * molecule.len()
        );
    }

    #[test]
    fn generated_aes_builds_real_multipole_integrals() {
        let molecule = water_like_molecule();
        let parameters = test_parameters();
        let mut options = generated_unit_subset_options();
        options.include_aes = true;
        let generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();
        let aes = generated.electronic_state.aes_atomic_multipoles.unwrap();
        assert_eq!(aes.radii.len(), molecule.len());
        assert_eq!(
            aes.pair_radii.as_ref().unwrap().len(),
            molecule.len() * molecule.len()
        );
        assert!(aes.damping.beta.iter().all(|value| *value > 0.0));
        assert!(aes.dipoles.iter().flatten().any(|value| value.abs() > 0.0));
    }

    #[test]
    fn generated_aes_derivative_buffers_include_moment_derivatives() {
        let molecule = water_like_molecule();
        let parameters = test_parameters();
        let mut options = generated_unit_subset_options();
        options.include_aes = true;
        options.include_derivative_buffers = true;
        let generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();
        let derivatives = generated
            .electronic_state
            .aes_atomic_multipole_derivatives
            .unwrap();
        assert_eq!(derivatives.len(), 3 * molecule.len());
        let max_dipole = derivatives
            .iter()
            .flat_map(|item| item.dipoles.iter())
            .flat_map(|dipole| dipole.iter())
            .map(|value| value.abs())
            .fold(0.0, f64::max);
        let max_quadrupole = derivatives
            .iter()
            .flat_map(|item| item.quadrupoles.iter())
            .flat_map(|quadrupole| quadrupole.iter())
            .flat_map(|row| row.iter())
            .map(|value| value.abs())
            .fold(0.0, f64::max);
        assert!(max_dipole > 0.0 || max_quadrupole > 0.0);
    }

    #[test]
    fn generated_aes_derivatives_include_qvszp_coefficient_response() {
        let molecule = water_like_molecule();
        let nat = molecule.len();
        let parameters = test_parameters();

        let mut base_options = generated_unit_subset_options();
        base_options.include_aes = true;
        base_options.include_derivative_buffers = true;
        let base = generate_qvszp_scf_state(&parameters, &molecule, &base_options).unwrap();
        let base_derivatives = base
            .electronic_state
            .aes_atomic_multipole_derivatives
            .unwrap();

        let mut response_options = base_options.clone();
        let mut charge_derivatives = vec![vec![[0.0; 3]; nat]; nat];
        for target_atom in 0..nat {
            charge_derivatives[target_atom][0][0] = 1.0;
        }
        response_options.initial_charge_derivatives = Some(charge_derivatives);
        let response = generate_qvszp_scf_state(&parameters, &molecule, &response_options).unwrap();
        let response_derivatives = response
            .electronic_state
            .aes_atomic_multipole_derivatives
            .unwrap();

        let mut difference = 0.0;
        for (left, right) in base_derivatives.iter().zip(response_derivatives.iter()) {
            for atom in 0..nat {
                for axis in 0..3 {
                    difference += (left.dipoles[atom][axis] - right.dipoles[atom][axis]).abs();
                }
                for row in 0..3 {
                    for col in 0..3 {
                        difference += (left.quadrupoles[atom][row][col]
                            - right.quadrupoles[atom][row][col])
                            .abs();
                    }
                }
            }
        }
        assert!(difference > 0.0);
    }

    #[test]
    fn generated_mfx_uses_reference_exchange_globals() {
        let molecule = magnesium_sulfide_molecule();
        let parameters = test_parameters();
        let mut options = generated_unit_subset_options();
        options.include_mfx = true;
        let generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();
        let globals = parameters.gxtb().exchange_globals().unwrap();
        assert_eq!(globals.alpha, 0.15);
        assert_eq!(globals.omega, 0.2);
        assert_eq!(globals.one_minus_alpha, 0.85);
        assert!(generated.electronic_state.mfx_gamma.is_some());
        assert!(
            generated
                .electronic_state
                .mfx_gamma
                .as_ref()
                .unwrap()
                .max_abs()
                > 0.0
        );
    }

    #[test]
    fn generated_d4_uses_reference_default_parameters() {
        let molecule = water_like_molecule();
        let parameters = test_parameters();
        let d4 = parameters.gxtb().d4srev_parameters().unwrap();
        assert_eq!(d4.selector, 2);
        assert!((d4.base.s6 - 1.0).abs() < 1.0e-14);
        assert!(d4.base.s8.abs() < 1.0e-14);
        assert!((d4.base.s9 - 1.826410691).abs() < 1.0e-14);
        assert!(d4.base.a1.abs() < 1.0e-14);
        assert!((d4.base.a2 - 8.5302496868).abs() < 1.0e-14);
        assert!((d4.a3 - 0.5395219242).abs() < 1.0e-14);
        assert!((d4.a4 - 0.654).abs() < 1.0e-14);
        assert!((d4.kcn - 16.0).abs() < 1.0e-14);
        assert!((d4.ncoord_cutoff - 7.5).abs() < 1.0e-14);
        let mut options = generated_unit_subset_options();
        options.include_d4 = true;
        let generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();
        assert!(generated.scc_cycles >= 1);
        let bundle = generated.electronic_state.d4srev().unwrap();
        let reference_tables = bundle.reference_tables.as_ref().unwrap();
        let oxygen = reference_tables
            .iter()
            .find(|table| table.atomic_number == 8)
            .unwrap();
        assert!((oxygen.states[2].charge + 0.611).abs() < 1.0e-14);
        assert!((oxygen.states[2].r4r2 - 2.5936168242020377).abs() < 1.0e-14);
        assert!((oxygen.states[1].weight.cn_width - 4.395535714).abs() < 1.0e-12);
        assert!((oxygen.states[1].weight.a0 - 1.89932711).abs() < 1.0e-12);
        assert!((oxygen.states[1].weight.a1 + 1.89932711).abs() < 1.0e-12);
        assert!((oxygen.states[1].weight.k - 0.188509812).abs() < 1.0e-12);
        assert!((oxygen.states[1].weight.x0 - 0.514569333).abs() < 1.0e-12);
    }

    /// Analytic-stress gate for the periodic D4 2-body dispersion: the direct
    /// virial + CN chain (`d4srev_pairwise_stress_images`) matches central FD
    /// of `d4srev_pairwise_scf_energy_potential_images` under a single-component
    /// strain, with a SYNTHETIC linear `CN(ε)` model and FIXED charges (the
    /// charge channel is variational). The FD strains the FIXED integer image
    /// set (n·A(ε)) so no image crosses the hard cutoff (D4's slow 1/r⁶ tail
    /// would otherwise kink the FD). Reference tables + frequencies come from a
    /// generated D4 state (element data, geometry-independent).
    #[test]
    fn periodic_d4_two_body_stress_matches_finite_differences() {
        use crate::formula::d4srev::{
            d4srev_pairwise_scf_energy_potential_images, d4srev_pairwise_stress_images,
        };
        use crate::periodic::{Lattice, LatticeImage, lattice_translations_within};

        let parameters = test_parameters();
        let mut options = generated_unit_subset_options();
        options.include_d4 = true;
        let seed = Molecule::new(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 6,
                    position: [2.6, 0.0, 0.0],
                },
            ],
            0,
        )
        .unwrap();
        let state = generate_qvszp_scf_state(&parameters, &seed, &options).unwrap();
        let bundle = state.electronic_state.d4srev().unwrap();
        let tables = bundle.reference_tables.clone().unwrap();
        let frequencies = bundle.frequencies.clone().unwrap();
        let d4params = parameters.gxtb().d4srev_parameters().unwrap();

        let atomic_numbers = [6u8, 6u8];
        let charges = [0.05, -0.05];
        let base_cn = [3.0, 3.2];
        let base_positions = [[0.0, 0.0, 0.0], [2.6, 1.2, 0.9]];
        // Large cell + moderate cutoff so no image distance sits near the
        // boundary (with the fixed-integer-image FD this is belt-and-braces).
        let base_rows = [[15.0, 0.0, 0.0], [0.5, 15.0, 0.0], [-0.3, 0.4, 15.0]];
        let cutoff = 25.0;
        let margin = 6.0;
        let dcn_strain: Vec<[[f64; 3]; 3]> = vec![
            [
                [0.04, -0.01, 0.02],
                [-0.01, 0.03, 0.005],
                [0.02, 0.005, -0.02],
            ],
            [
                [-0.02, 0.01, -0.005],
                [0.01, 0.015, 0.008],
                [-0.005, 0.008, 0.01],
            ],
        ];
        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let base_lattice = Lattice::new(base_rows).unwrap();
        let base_images = lattice_translations_within(&base_lattice, cutoff, margin).unwrap();

        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let cn: Vec<f64> = (0..2)
                .map(|i| {
                    let mut c = base_cn[i];
                    for a in 0..3 {
                        for b in 0..3 {
                            c += dcn_strain[i][a][b] * eps[a][b];
                        }
                    }
                    c
                })
                .collect();
            let positions: Vec<[f64; 3]> = base_positions
                .iter()
                .map(|&p| strain_apply(eps, p))
                .collect();
            let sr = [
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ];
            let images: Vec<LatticeImage> = base_images
                .iter()
                .map(|img| {
                    let n = [img.n[0] as f64, img.n[1] as f64, img.n[2] as f64];
                    let t = [
                        n[0] * sr[0][0] + n[1] * sr[1][0] + n[2] * sr[2][0],
                        n[0] * sr[0][1] + n[1] * sr[1][1] + n[2] * sr[2][1],
                        n[0] * sr[0][2] + n[1] * sr[1][2] + n[2] * sr[2][2],
                    ];
                    LatticeImage {
                        n: img.n,
                        translation: t,
                    }
                })
                .collect();
            d4srev_pairwise_scf_energy_potential_images(
                &atomic_numbers,
                &positions,
                &charges,
                &cn,
                &frequencies,
                &tables,
                d4params,
                &images,
                cutoff,
            )
            .unwrap()
            .energy
        };

        let virial = d4srev_pairwise_stress_images(
            &atomic_numbers,
            &base_positions,
            &charges,
            &base_cn,
            &frequencies,
            &tables,
            d4params,
            &base_images,
            cutoff,
            &dcn_strain,
        )
        .unwrap();

        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let analytic = virial[a_ax][b_ax];
                assert!(
                    (analytic - fd).abs() < 1.0e-7,
                    "D4 2-body stress mismatch at ({a_ax},{b_ax}): analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// Analytic-stress gate: the periodic ATM three-body virial + CN chain
    /// (`d4_xtb_atm_stress_images`) matches central FD of
    /// `d4_xtb_atm_energy_gradient_images` under a single-component strain. The
    /// ATM energy takes `c6` (not `CN`), so the synthetic linear `CN(ε)` is fed
    /// through the `c6 = c6₀ + dc6_dcn·Δcn` response; the FD strains the FIXED
    /// integer image set (n·A(ε)) so no triple edge crosses the 25-bohr cutoff
    /// (the `1/r⁹` ATM tail would otherwise kink it). Three carbons give real
    /// triples; `r4r2` is element-constant (geometry-frozen).
    #[test]
    fn periodic_d4_atm_stress_matches_finite_differences() {
        use crate::formula::d4srev::{
            D4ModelUpdateOptions, d4_update_model_from_references,
            d4_xtb_atm_energy_gradient_images, d4_xtb_atm_stress_images,
            d4srev_pairwise_c6_matrices,
        };
        use crate::periodic::{Lattice, LatticeImage, lattice_translations_within};

        let parameters = test_parameters();
        let mut options = generated_unit_subset_options();
        options.include_d4 = true;
        let seed = Molecule::new(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 6,
                    position: [2.6, 0.0, 0.0],
                },
            ],
            0,
        )
        .unwrap();
        let state = generate_qvszp_scf_state(&parameters, &seed, &options).unwrap();
        let bundle = state.electronic_state.d4srev().unwrap();
        let tables = bundle.reference_tables.clone().unwrap();
        let frequencies = bundle.frequencies.clone().unwrap();
        let d4params = parameters.gxtb().d4srev_parameters().unwrap();

        let numbers = [6u8, 6u8, 6u8];
        let charges = [0.0, 0.0, 0.0];
        let base_cn = [3.0, 3.2, 2.8];
        let base_positions = [[0.0, 0.0, 0.0], [2.7, 0.3, -0.2], [1.3, 2.5, 0.6]];
        let base_rows = [[15.0, 0.0, 0.0], [0.5, 15.0, 0.0], [-0.3, 0.4, 15.0]];
        let cutoff = 25.0;
        let margin = 6.0;
        let dcn_strain: Vec<[[f64; 3]; 3]> = vec![
            [
                [0.04, -0.01, 0.02],
                [-0.01, 0.03, 0.005],
                [0.02, 0.005, -0.02],
            ],
            [
                [-0.02, 0.01, -0.005],
                [0.01, 0.015, 0.008],
                [-0.005, 0.008, 0.01],
            ],
            [
                [0.015, -0.008, 0.006],
                [-0.008, -0.02, 0.004],
                [0.006, 0.004, 0.012],
            ],
        ];

        let r4r2: Vec<f64> = d4_update_model_from_references(
            &numbers,
            &base_positions,
            &charges,
            &base_cn,
            &frequencies,
            &tables,
            D4ModelUpdateOptions::default()
                .with_srev_damping(d4params)
                .with_pairwise_reference_charge_scaling(),
        )
        .unwrap()
        .atom_models
        .iter()
        .map(|m| m.r4r2)
        .collect();
        let (base_c6, dc6_dcn) =
            d4srev_pairwise_c6_matrices(&numbers, &charges, &base_cn, &frequencies, &tables)
                .unwrap();

        let strain_apply = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let base_lattice = Lattice::new(base_rows).unwrap();
        let base_images = lattice_translations_within(&base_lattice, cutoff, margin).unwrap();

        let energy_at = |eps: [[f64; 3]; 3]| -> f64 {
            let dcn: Vec<f64> = (0..3)
                .map(|i| {
                    let mut c = 0.0;
                    for a in 0..3 {
                        for b in 0..3 {
                            c += dcn_strain[i][a][b] * eps[a][b];
                        }
                    }
                    c
                })
                .collect();
            let c6: Vec<Vec<f64>> = (0..3)
                .map(|i| {
                    (0..3)
                        .map(|j| {
                            base_c6[i][j] + dc6_dcn[i][j][0] * dcn[i] + dc6_dcn[i][j][1] * dcn[j]
                        })
                        .collect()
                })
                .collect();
            let positions: Vec<[f64; 3]> = base_positions
                .iter()
                .map(|&p| strain_apply(eps, p))
                .collect();
            let sr = [
                strain_apply(eps, base_rows[0]),
                strain_apply(eps, base_rows[1]),
                strain_apply(eps, base_rows[2]),
            ];
            let images: Vec<LatticeImage> = base_images
                .iter()
                .map(|img| {
                    let n = [img.n[0] as f64, img.n[1] as f64, img.n[2] as f64];
                    let t = [
                        n[0] * sr[0][0] + n[1] * sr[1][0] + n[2] * sr[2][0],
                        n[0] * sr[0][1] + n[1] * sr[1][1] + n[2] * sr[2][1],
                        n[0] * sr[0][2] + n[1] * sr[1][2] + n[2] * sr[2][2],
                    ];
                    LatticeImage {
                        n: img.n,
                        translation: t,
                    }
                })
                .collect();
            let dcn_zero = vec![vec![[0.0; 3]; 3]; 3];
            d4_xtb_atm_energy_gradient_images(
                &positions, &r4r2, &c6, &dc6_dcn, &dcn_zero, d4params, &images, cutoff,
            )
            .unwrap()
            .energy
        };

        let virial = d4_xtb_atm_stress_images(
            &base_positions,
            &r4r2,
            &base_c6,
            &dc6_dcn,
            &dcn_strain,
            d4params,
            &base_images,
            cutoff,
        )
        .unwrap();

        let step = 1.0e-6;
        for a_ax in 0..3 {
            for b_ax in 0..3 {
                let mut ep = [[0.0; 3]; 3];
                let mut em = [[0.0; 3]; 3];
                ep[a_ax][b_ax] = step;
                em[a_ax][b_ax] = -step;
                let fd = (energy_at(ep) - energy_at(em)) / (2.0 * step);
                let analytic = virial[a_ax][b_ax];
                assert!(
                    (analytic - fd).abs() < 1.0e-7,
                    "D4 ATM stress mismatch at ({a_ax},{b_ax}): analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    #[test]
    fn generated_ofx_loads_one_center_exchange_table() {
        let molecule = water_like_molecule();
        let parameters = test_parameters();
        let mut options = generated_unit_subset_options();
        options.include_ofx = true;
        let generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();
        let view = parameters.gxtb();
        // The base coupling alpha*onecx(s,s)=0 for oxygen, and the stored dynamic
        // lambda carries the (1 - 1/2(q_i kq_i + q_j kq_j)) shell-charge factor.
        let lambda = generated.electronic_state.ofx_lambda.as_ref().unwrap();
        assert_eq!(lambda.nrows(), generated.ao_count);
        assert!(lambda.max_abs() > 0.0);
        // O(s)-O(p) coupling is nonzero and symmetric.
        assert!(lambda[(0, 1)].abs() > 0.0);
        assert!((lambda[(0, 1)] - lambda[(1, 0)]).abs() < 1.0e-14);
        // kq vector is stored separately for the dynamic rebuild.
        let kq = generated.electronic_state.ofx_kq.as_ref().unwrap();
        assert_eq!(kq.len(), generated.ao_count);
        assert!((kq[0] - view.charge_exchange_fraction_scaling(0).unwrap()).abs() < 1.0e-14);
    }

    #[test]
    fn generated_ofx_records_symv_work_vectors() {
        let molecule = water_like_molecule();
        let parameters = test_parameters();
        let mut options = generated_unit_subset_options();
        options.include_ofx = true;
        let generated = generate_qvszp_scf_state(&parameters, &molecule, &options).unwrap();
        let pdual = generated
            .electronic_state
            .ofx_dual_density
            .as_ref()
            .unwrap();
        let overlap = generated.electronic_state.overlap.as_ref().unwrap();
        let expected = ofx_symv_work_vectors(pdual, overlap).unwrap();
        let actual = generated
            .electronic_state
            .ofx_symv_work_vectors
            .as_ref()
            .unwrap();

        assert_eq!(actual, &expected);
        assert_eq!(actual.pdual_diag.len(), generated.ao_count);
        assert!(actual.overlap_pdual_overlap_diag.iter().any(|v| *v > 0.0));
    }

    #[test]
    fn cartesian_overlap_gradient_still_matches_pair_kernel() {
        let shell = ShellBasis {
            atom_index: 0,
            atomic_number: 1,
            shell0: 0,
            angular_momentum: 1,
            center: [0.0, 0.0, 0.0],
            exponents: vec![0.7],
            coefficients: vec![1.0],
            response: QvszpCoefficientResponse {
                qeff: 0.0,
                dqeff_dq: 0.0,
                dqeff_dcn: 0.0,
                raw: vec![1.0],
                coeff: vec![1.0],
                dcoeff_dqeff: vec![0.0],
                dcoeff_dq: vec![0.0],
                dcoeff_dcn: vec![0.0],
            },
            second_response: None,
            h0_exponents: vec![0.7],
            h0_response: QvszpCoefficientResponse {
                qeff: 0.0,
                dqeff_dq: 0.0,
                dqeff_dcn: 0.0,
                raw: vec![1.0],
                coeff: vec![1.0],
                dcoeff_dqeff: vec![0.0],
                dcoeff_dq: vec![0.0],
                dcoeff_dcn: vec![0.0],
            },
            h0_second_response: None,
            ao_offset: 0,
            ao_count: 3,
            h0_shell: EhtShell {
                atom: 0,
                angular_momentum: 1,
                level: -0.5,
                wolfsberg: 1.0,
                shpoly_element: 0.0,
                shpoly_shell: 0.0,
                covalent_radius: 1.0,
                hamiltonian_scale: 1.0,
            },
            shell_level_derivative_factor: 0.0,
            reference_occupation: 1.0,
            diatomic_channels: [1.0, 1.0, 1.0],
        };
        let mut shifted = shell.clone();
        shifted.atom_index = 1;
        shifted.center = [1.2, 0.1, -0.1];
        let left = shell.cartesian_functions(&shell.coefficients);
        let right = shifted.cartesian_functions(&shifted.coefficients);
        let gradient = crate::formula::overlap_grad_cgto(&left[0], &right[0]).unwrap();

        // WHAT THE NAME PROMISES. Until the only assertion here
        // was `gradient.overlap.is_finite()`, and no pair kernel was
        // evaluated at all: a sign-flipped, mis-scaled or permuted overlap
        // gradient passed. Two legs now, both against the PAIR KERNEL
        // `overlap_cgto` this routine is supposed to agree with.
        //
        // Leg 1: the VALUE the gradient routine returns alongside the
        // derivative is the pair kernel's own value. Same summation order
        // over the same primitives, so this is exact.
        let reference = crate::formula::overlap_cgto(&left[0], &right[0]).unwrap();
        assert!(
            reference.abs() > 1.0e-3,
            "the fixture's overlap is {reference:e} — too small for the \
             comparison below to mean anything"
        );
        assert_eq!(
            gradient.overlap.to_bits(),
            reference.to_bits(),
            "overlap_grad_cgto's value leg ({:e}) is not the pair kernel's \
             ({reference:e})",
            gradient.overlap
        );

        // Leg 2: the derivative against a central difference of that same
        // pair kernel under a rigid shift of centre A. This is a TEST
        // cross-gate, not a production value.
        const STEP: f64 = 1.0e-5;
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for axis in 0..3 {
            let displaced = |delta: f64| {
                let mut moved = left[0].clone();
                moved.center[axis] += delta;
                crate::formula::overlap_cgto(&moved, &right[0]).unwrap()
            };
            let fd = (displaced(STEP) - displaced(-STEP)) / (2.0 * STEP);
            worst = worst.max((gradient.d_center_a[axis] - fd).abs());
            scale = scale.max(fd.abs());
        }
        assert!(
            scale > 1.0e-3,
            "every dS/dA component is {scale:e}: the fixture has no \
             derivative to check"
        );
        assert!(
            worst <= 1.0e-7 * scale.max(1.0e-3),
            "dS/dA disagrees with the finite difference of overlap_cgto by \
             {worst:e} (largest component {scale:e})"
        );

        // Translation invariance: shifting BOTH centres cannot move the
        // overlap, so the two gradients must cancel componentwise. This is
        // what catches a permuted or half-applied derivative, which leg 2
        // alone would not if both sides shared the mistake.
        let mut worst_sum = 0.0_f64;
        for axis in 0..3 {
            worst_sum =
                worst_sum.max((gradient.d_center_a[axis] + gradient.d_center_b[axis]).abs());
        }
        assert!(
            worst_sum <= 1.0e-13 * scale,
            "dS/dA + dS/dB = {worst_sum:e} (largest component {scale:e}): the \
             overlap of two Gaussians depends only on their separation"
        );
    }
}
