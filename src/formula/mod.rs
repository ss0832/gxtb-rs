// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

pub mod acp;
pub mod charge;
pub mod coulomb;
pub mod d4srev;
pub mod diatomic;
pub mod diatomic_grad;
pub(crate) mod diatomic_projectors;
pub mod dispersion_model;
pub mod eeqbc;
pub mod eeqbc_data;
pub mod fock;
pub(crate) mod forward2;
pub mod h0;
pub mod multipole;
pub mod overlap;
pub mod qvszp;
pub mod repulsion;
pub mod special;
pub mod thirdorder;

pub use eeqbc::{
    Eeqbc2025Input, Eeqbc2025Solution, eeqbc_en_normalized, eeqbc_vdw_rad_pair,
    eeqbc2025_charge_derivatives_analytic, eeqbc2025_charge_mixed_strain_derivatives_periodic,
    eeqbc2025_charge_strain_derivatives_periodic,
    eeqbc2025_charge_strain_second_derivatives_periodic, eeqbc2025_solve,
};

pub use coulomb::{
    AoPointEvaluator, BOYS_SERIES_LIMIT, CoulombShell, DsoMatrices, HermiteCoulomb, MAX_BOYS_ORDER,
    MAX_HERMITE_PRIMITIVE_ANGULAR, MAX_HERMITE_TOTAL_ORDER, MAX_SHELL_ANGULAR_MOMENTUM,
    NuclearAttractionCenterDerivatives, SPIN_DIPOLE_CONTACT_WEIGHT, antisymmetry_defect,
    ao_gradients_at_point, ao_values_at_point, boys_function, boys_function_table,
    coulomb_basis_ao_count, delta_function_matrix, dso_matrices, field_gradient_matrices,
    hermite_expansion_coefficients, hermiticity_defect, nuclear_attraction_center_derivatives,
    nuclear_attraction_matrix, nuclear_field_matrices, primitive_nuclear_attraction_raw,
    production_coulomb_basis, pso_matrices, spin_dipole_matrices,
};

pub use acp::{
    AcpCartesianGradientResult, AcpGradientResult, AcpHamiltonianGradientResult, AcpResult,
    acp_cartesian_gradient_from_derivatives, acp_energy_cartesian_gradient,
    acp_energy_cartesian_gradient_weighted, acp_energy_fock, acp_energy_fock_weighted,
    acp_energy_gradient, acp_energy_gradient_weighted, acp_energy_with_hamiltonian,
    acp_gradient_from_derivatives, acp_hamiltonian, acp_hamiltonian_adjoint,
    acp_hamiltonian_adjoint_weighted, acp_hamiltonian_derivative,
    acp_hamiltonian_potential_gradient, acp_hamiltonian_potential_gradient_weighted,
    acp_hamiltonian_weighted,
};
pub use charge::{
    ChargeResponseResult, ChargeSolveResult, EnChargesResult, FirstOrderOffsiteResult,
    FirstOrderOnsiteGradientResult, FirstOrderOnsiteResult, FourthOrderChargeResult,
    GxtbCoulombGammaSecondDerivatives, IncrementResult, SecondOrderChargeGradientResult,
    SecondOrderChargeResult, SpinGradientResult, aes_damping, aes_damping_deriv_r,
    aes_damping_deriv2_r, d_scaled_rep_alpha_dcn, d_scaled_zeff_dq, d2switch_first_order_dq,
    d3switch_first_order_dq, d4_dzeta_tanh_dx, d4_encharges_supported, d4_weight_cn, d4_zeta_tanh,
    dqeff_dcn, dqeff_dq, dswitch_first_order_dq, e_fourth, e_increment, e_increment_gradient,
    e_increment_per_atom, e_spin, eeqbc_charge_energy, eeqbc_charge_potential,
    eeqbc_charge_response, eeqbc_cpair, eeqbc_dcpair_dr, effective_charge_gamma,
    effective_charge_gamma_deriv_eta_i, effective_charge_gamma_deriv_r,
    first_order_offsite_energy_potential_gradient,
    first_order_offsite_energy_potential_gradient_with_atoms,
    first_order_offsite_potential_gradient_with_atoms,
    first_order_onsite_cn_energy_potential_gradient, first_order_onsite_energy_potential,
    first_order_onsite_energy_potential_gradient_with_mu_derivatives,
    first_order_onsite_potential_gradient_with_mu_derivatives, first_order_switch,
    fourth_order_charge_energy_potential, fourth_order_charge_potential_gradient,
    fourth_order_charge_response_gradient, gamma2_paper, gamma2_paper_deriv_eta_i,
    gamma2_paper_deriv_r, gxtb_effective_coulomb_eta, gxtb_effective_coulomb_eta_deriv_cn,
    gxtb_effective_coulomb_eta_deriv2_cn, gxtb_effective_coulomb_gamma,
    gxtb_effective_coulomb_gamma_deriv_eta_i, gxtb_effective_coulomb_gamma_deriv_r,
    gxtb_effective_coulomb_gamma_deriv2_r, gxtb_effective_coulomb_gamma_second_derivatives,
    h_fourth, harmonic_hubbard_average, harmonic_hubbard_average_deriv_eta_i, qvszp_qeff,
    reference_offsite_energy_potential_gradient_with_atoms,
    reference_offsite_potential_gradient_with_atoms, scaled_rep_alpha, scaled_zeff,
    second_order_charge_energy_potential, second_order_charge_energy_potential_gradient,
    second_order_charge_potential_gradient, solve_d4_en_charges, solve_eeqbc_charges,
    spin_energy_potential_gradient, spin_potential, v_fourth,
};
pub use d4srev::{
    AtmTripleGeometryHessian, D4AtomModel, D4C6SecondDerivatives, D4ElementReferenceTable,
    D4ModelUpdate, D4ModelUpdateOptions, D4PairCoefficients, D4PolarizabilityDerivatives,
    D4ReferenceState, D4ReferenceWeight, D4ReferenceWeightSecond, D4RevGradientResult,
    D4RevParameters, D4SRevPairwiseScfResult, D4SRevParameters, D4TanhParameters,
    D4ThreeBodyC9SecondDerivatives, D4ThreeBodyCoefficient, D4ThreeBodyGradientResult,
    D4ThreeBodyTriple, D4TwoBodyEnergy, D4TwoBodyGradientResult, D4TwoBodyPair,
    D4TwoBodyPairEnergyHessian, D4TwoBodyRationalRadial, D4XtbTwoBodyDispersionResult,
    d4_atm_energy, d4_atom_polarizability_derivatives, d4_c6_second_derivatives,
    d4_cut_coordination_to_reference_max, d4_d2weight_cn_dcn2, d4_d2zeta_tanh_dx2,
    d4_dweight_cn_dcn, d4_dynamic_polarizability_integral, d4_pair_coefficients,
    d4_reference_weights, d4_reference_weights_second_derivatives,
    d4_revd4_energy_potential_gradient, d4_three_body_atm_energy_gradient, d4_three_body_c9,
    d4_three_body_c9_second_derivatives, d4_two_body_energy_potential_gradient,
    d4_two_body_pair_energy_second_derivatives, d4_two_body_rational_energy,
    d4_two_body_rational_radial_second_derivatives, d4_two_body_screened_energy,
    d4_update_atom_model, d4_update_atom_model_second, d4_update_model_from_references,
    d4_weight_cn as d4srev_weight_cn, d4_xtb_atm_energy_gradient,
    d4_xtb_atm_energy_gradient_images, d4_xtb_atm_stress_images,
    d4_xtb_two_body_dispersion_energy_gradient, d4_xtb_zero_damped_atm_energy_gradient,
    d4_zeta_tanh as d4srev_zeta_tanh, d4srev_charge_zeta, d4srev_d2charge_zeta_dq2,
    d4srev_dcharge_zeta_dq, d4srev_effective_charge, d4srev_energy_potential_gradient,
    d4srev_hardness, d4srev_pairwise_c6_matrices, d4srev_pairwise_reference_weights,
    d4srev_pairwise_scf_energy_potential, d4srev_pairwise_scf_energy_potential_images,
    d4srev_pairwise_stress_images, d4srev_xtb_scf_energy_potential,
    xtb_screened_atm_triple_geometry_hessian,
};
pub(crate) use dispersion_model::{D4_ATM_TRIPLE_CUTOFF, D4_SCF_PAIR_CUTOFF};
pub use dispersion_model::{
    D4SRevBundle, DispersionEnergyGradient, DispersionGradients, DispersionModel,
    DispersionScfContribution, DispersionSecondDerivatives, DispersionSpec,
    DispersionThirdDerivatives,
};

pub use diatomic::{
    DiatomicChannelScales, cartesian_angular_tuples, cartesian_rotation_matrix,
    cartesian_shell_size, cartesian_to_spherical_transform, diatomic_frame,
    diatomic_frame_scaled_overlap, diatomic_frame_spherical_overlap, spherical_channel_abs_m,
    spherical_overlap_from_cartesian, spherical_shell_size,
};
pub use diatomic_grad::{
    cartesian_rotation_matrix_derivs, diatomic_frame_derivatives,
    diatomic_frame_scaled_overlap_derivs,
};
pub use fock::{
    BocorrCartesianGradientResult, BocorrGradientResult, BocorrResult, MfxCartesianGradientResult,
    MfxFockPotentialAdjointResult, MfxFockPotentialCartesianGradientResult,
    MfxFockPotentialGradientResult, MfxGradientResult, MfxResult, OfxCartesianGradientResult,
    OfxGradientResult, OfxResult, OfxSymvWorkVectors, avg_mfx_hardness,
    bocorr_energy_cartesian_gradient, bocorr_energy_fock_dual, bocorr_energy_fock_overlap,
    bocorr_energy_gradient, dual_density_from_overlap, dual_density_from_overlap_derivative,
    dual_density_from_overlap_derivatives, gbocorr_kernel, gbocorr_kernel_deriv_r,
    gbocorr_kernel_deriv2_r, gbocorr_pair_prefactor, gbocorr_pair_radius,
    kfock_unified_with_adjoint, mfx_energy_fock, mfx_energy_fock_cartesian_gradient,
    mfx_energy_fock_cartesian_gradient_post_scaled, mfx_energy_fock_gradient,
    mfx_energy_fock_gradient_post_scaled, mfx_energy_fock_overlap,
    mfx_energy_fock_overlap_post_scaled, mfx_fock_potential_adjoint,
    mfx_fock_potential_cartesian_gradient, mfx_fock_potential_gradient,
    mfx_gamma_distance_gradient, mfx_offsite_gamma, mfx_offsite_gamma_deriv_r,
    mfx_offsite_gamma_deriv2_r, mfx_shell_weight, ofx_dual_density_overlap_derivative,
    ofx_dual_density_overlap_derivatives, ofx_symmetric_dual_fock_to_ao, ofx_symv_work_vectors,
    onsite_ofx_energy_cartesian_gradient, onsite_ofx_energy_fock, onsite_ofx_energy_fock_adjoint,
    onsite_ofx_energy_gradient, symmetric_dual_density,
};
pub use h0::{
    EhtCartesianGradientResult, EhtEnergyGradientResult, EhtOffdiagonal, EhtPrefactorHessian,
    EhtShell, H0_ANISOTROPY_ALPHA, H0_MULTIPOLE_POWERS, H0_SHPOLY4_SCALE, H0AnisotropyDamping,
    H0AnisotropyDipoleField, H0MultipoleIntegral, H0MultipoleIntegralDerivative,
    H0MultipoleIntegralGradient, H0ShiftedMultipoleIntegrals, MatrixEnergyCartesianGradientResult,
    MatrixEnergyGradientResult, PairDistanceDerivatives, build_eht_hamiltonian,
    eht_energy_cartesian_gradient, eht_energy_gradient_components, eht_offdiagonal,
    eht_offdiagonal_with_derivatives, eht_overlap_adjoint, eht_prefactor_second_derivatives,
    h0_anisotropy_damping, h0_anisotropy_dipole_field,
    h0_anisotropy_dipole_field_directional_derivative, h0_anisotropy_matrix_deriv_displacement,
    h0_anisotropy_matrix_directional_derivative, h0_anisotropy_matrix_from_dipole_field,
    h0_anisotropy_matrix_from_scaled_pair, h0_anisotropy_pair_reference_distance_from_atomic_radii,
    h0_energy, h0_matrix_energy_cartesian_gradient, h0_matrix_energy_gradient_components,
    h0_multipole_integral_cgto, h0_multipole_integral_grad_cgto, h0_shell_level,
    h0_shell_level_deriv_cn, h0_shift_multipole_integrals,
    h0_shift_multipole_integrals_deriv_shift, h0_shift_multipole_integrals_derivative,
    h0_shift_operator, h0_shift_operator_deriv_shift, h0_shift_operator_derivative,
    shell_polynomial, shell_polynomial_deriv_r, shell_polynomial_deriv2_r,
};
pub use multipole::{
    AesAtomicMultipolePotential, AesAtomicMultipoleResult, AesAtomicMultipoles,
    AesMultipoleCartesianGradientResult, AesMultipoleDerivative, AesMultipoleGradientResult,
    DampingDerivatives, MultipoleChannels, MultipoleDamping, MultipoleMatrixResult,
    MultipolePairEnergy, aes_atomic_multipole_dipole_scale_adjoint,
    aes_atomic_multipole_dipole_scale_adjoint_periodic, aes_atomic_multipole_energy,
    aes_atomic_multipole_energy_gradient, aes_atomic_multipole_energy_gradient_periodic,
    aes_atomic_multipole_energy_potential, aes_atomic_multipole_energy_potential_fock,
    aes_atomic_multipole_energy_potential_periodic, aes_atomic_multipole_potential_gradient,
    aes_atomic_multipole_stress_periodic, aes_multipole_energy_cartesian_gradient,
    aes_multipole_energy_potential_gradient, aes_multipole_potential_cartesian_gradient,
    aes_multipole_potential_gradient, aes_pair_atomic_geometry_hessian,
    aes_pair_energy_rvec_derivatives, multipole_matrix_energy_potential_gradient,
    multipole_matrix_potential_gradient, multipole_pair_energy,
};
pub use overlap::{
    CartesianGaussianPrimitive, CartesianGaussianPrimitiveT, ContractedGaussian,
    ContractedGaussianT, MomentGradBatch, MomentGradient, MomentSecondDerivatives, OverlapGradient,
    cartesian_primitive_normalization, moment_block_second_derivatives, moment_cgto,
    moment_cgto_multi, moment_cgto_multi_sets, moment_grad_cgto, moment_grad_cgto_multi,
    overlap_cgto, overlap_grad_cgto, primitive_moment, primitive_moment_second_derivatives,
    primitive_overlap, primitive_overlap_deriv_center_a,
};
pub use qvszp::{
    QvszpCoefficientResponse, QvszpScalarAdjoint, qvszp_basis_response_gradient,
    qvszp_coefficient_scalar_adjoint, qvszp_dqeff_dcn, qvszp_dqeff_dq, qvszp_dynamic_coefficients,
    qvszp_dynamic_coefficients_from_qeff, qvszp_qeff_value,
};
pub use repulsion::{
    RepulsionElement, RepulsionEnergyGradient, RepulsionMatrixEnergy, RepulsionPair,
    RepulsionPairDerivatives, RepulsionPairEnergyHessian, RepulsionPairSecondDerivatives,
    RepulsionScaledAlpha, RepulsionScaledZeff, pair_kernel, pair_kernel_dalpha_i,
    pair_kernel_dalpha_j, pair_kernel_derivatives, pair_kernel_dr, pair_kernel_second_derivatives,
    repulsion_energy_potential_gradient, repulsion_gradient_images, repulsion_matrix,
    repulsion_matrix_energy_potential, repulsion_matrix_images,
    repulsion_pair_energy_second_derivatives, repulsion_scaled_alpha,
    repulsion_scaled_alpha_second_derivative, repulsion_scaled_zeff, repulsion_stress_images,
};
pub use special::{erf, erfc};
pub use thirdorder::{
    ThirdOrderOnsiteShellResult, ThirdOrderTwobodyGradientResult, ThirdOrderTwobodyResult,
    gamma3_offsite, gamma3_offsite_deriv_r, gamma3_offsite_deriv2_r, gamma3_onsite, tau3_i_offsite,
    tau3_i_onsite, tau3_j_offsite, tau3_j_onsite, third_order_onsite_energy,
    third_order_onsite_potential, third_order_onsite_potential_deriv,
    third_order_onsite_shell_energy_potential, third_order_onsite_shell_gradient,
    third_order_twobody_energy, third_order_twobody_energy_potential,
    third_order_twobody_energy_potential_gradient, third_order_twobody_potential_gradient,
};
