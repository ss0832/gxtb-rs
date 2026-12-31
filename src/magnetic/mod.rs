// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Magnetic response properties (design §8 (magnetic-field response)).
//!
//! HONESTY NOTE (track-wide): g-xTB is NOT parameterized for magnetic
//! response — no gauge-including AOs, no core polarization, no relativistic
//! corrections, and a valence-only minimal-ish basis with no Gaussian cusp.
//! Everything in this module therefore verifies the FUNCTIONAL FORM exactly
//! (internal identities, closed forms, invariances, units), while the absolute
//! accuracy of the numbers against experiment is expressly experimental. Each
//! submodule states its own known systematic deficiencies next to the formula
//! they come from.
//!
//! A second honesty rule applies to everything that is not yet derived: a
//! quantity this track cannot compute is a TYPED, STAGE-NAMED
//! [`crate::error::GxtbError::NotImplemented`], never a zero and never a
//! partial term reported under the full name. "The diamagnetic part only",
//! returned as a shielding, would pass every structural test in the crate.
//!
//! # Layout
//!
//! | module | design | item | state |
//! |---|---|---|---|
//! | [`hyperfine`] | — | NMR integral families | landed (Fermi contact + the dipolar tensor from the `formula::coulomb` spin-dipole integrals; periodic input keeps a typed deferral) |
//! | [`j_coupling`] | §9.2 | nuclear-moment perturbations and J coupling | `J_NN'` reporting over [`crate::spin::coupling`], including FC, SD, PSO, DSO and the FC–SD cross term for restricted and collinear unrestricted molecules. The unrestricted response holds the total spin direction fixed along Cartesian z. |
//! | [`giao`] | §8.1 | molecular GIAO conventions | London moments, the scaled overlap derivative and the two-origin derivative of generated H0 anisotropy |
//! | [`london`] | §8.1 | molecular GIAO conventions | landed — the operator-valued London phase in closed form (complex Gaussian product centre) |
//! | [`full_phase`] | §8.1 | molecular GIAO conventions | Operator-valued overlap, band, ACP and AES integrals for restricted and collinear unrestricted SCF |
//! | [`field`] | §8.1 | molecular GIAO conventions | landed — the static uniform external `B`: both London-phase evaluations, the declared `T^mag` model extension, the finite-`B` energy breakdown, and the driver option |
//! | [`scf_complex`] | §8.2 (iii) | the imaginary response and magnetizability | landed — the `c64` Hermitian SCF the finite-`B` state converges in (restricted AND collinear-unrestricted), the London-phased exchange/ACP blocks, and the exchange's GEOMETRY adjoints (`∂E_x/∂S(B)`, `∂E_x/∂γ`, `∂E_x/∂κ`) |
//! | [`gradient`] | §8.2 | the imaginary response and magnetizability | landed — `dE(B)/dR` under both London phase models, RESTRICTED and collinear OPEN-SHELL: the `∂θ/∂R` phase legs (per spin channel), `T^mag`'s pair-midpoint integral derivatives, the corrections that turn production's gradient at `P_eff` into the finite-`B` one, the spin-Zeeman block's explicit and Pulay legs, and the nuclear derivatives of the operator factors |
//! | [`susceptibility`] | §8.2 | the imaginary response and magnetizability | landed — the anti-Hermitian sector, its exchange kernel, the static magnetizability `χ` analytic through the imaginary CPSCF for a CLOSED SHELL and, a COLLINEAR OPEN SHELL (solved per spin; the channels decouple in this sector; the spin-Zeeman block excluded), the finite-`B` complex-SCF oracle (restricted and UHF) that SELECTED the exchange sign, and the London MAGNETIC PROPERTY GRADIENT the GIAO ECD leg reuses. `∂χ/∂R` is refused by name |
//! | [`periodic`] | §8.4–§8.6 | Periodic orbital magnetization and uniform-field response | Projected orbital magnetization and converse shielding, and in the star-product form of the London phase the susceptibility, the fourth-order hypermagnetizability, the direct shielding, MCD and ECD of insulators. |
//! | [`commensurate`] | §8.8 | Magnetic supercell and commensurate orbital response | Magnetic Bloch bands and Hall manifold, frozen Peierls derivatives with optional Gaussian kinetic terms, and the self-consistent field of the complete model on a magnetic momentum mesh at any commensurate flux. |
//! | [`quadrature`] | §8.3 | NMR integral families; nuclear-moment perturbations | landed — the Becke-partitioned molecular grid (product sphere, fixed-partition reductions) for the integrals with no McMurchie–Davidson form: the two-centre DSO of `J_NN'` |
//! | [`ecd`] | §8 follow-up | ECD rotatory strengths | landed — ECD rotatory strengths of the TD states in BOTH gauges from one GLOBAL gauge origin: `R^len = −(1/2c) d·ℓ`, `R^vel = +(1/2cω) w·ℓ`, the closed-form origin shift `ΔR^len = (1/2c) d·(e×w)` with `R^vel` origin invariant STRUCTURALLY, closed and open shell, a.u. plus 10⁻⁴⁰ esu²cm²; a crystal has no gauge origin and uses [`ecd::td_ecd_giao`] |
//! | [`synthetic_tb`] | §8.4–§8.6 | PBC orbital magnetization and the periodic susceptibility §8.6 step 1 — **PASSED** | the SYNTHETIC (`K = 0`, Peierls, orthogonal, point-orbital) certificate: the modern-theory `M` evaluator (Chern / gauge / isolated-cluster gates), the exact Hofstadter/Harper `E(φ = p/q)` with a two-level Richardson arbitration, and the covariant k-space star-product `χ` and `M`, which agree with it (χ 2.3e-9 / 6.3e-9, M 1.6e-14). **No g-xTB physics and no production path** — §8.6 step 2 (exchange kernel on a complex `P(T)`, design §12 (the primitive-cell Fock)) and 8.3 are not built, so nothing here lifts [`periodic`]'s refusals |
//! | [`ecd::td_ecd_giao`] | §8 follow-up | London length-gauge ECD | Spin-conserving RPA and TDA with pair-midpoint or operator-valued London phases for restricted and collinear references at zero field, integer occupation and no solvent. A crystal uses the pair-midpoint phase. |
//! | [`cotton_mouton`] | §13 | The Cotton-Mouton hypermagnetizability | REFUSED by name — the hypermagnetizability `η(B,B,F,F)`; theory §33 derives the two-imaginary-leg term table, and its mixed pair `U^{(BF)}` (the Cotton-Mouton mixed pair) IS built in `mixed_pair` |
//! | [`mcd`] | §13 | Magnetic circular dichroism | Faraday A and B for spin-conserving TDA and RPA of molecules and periodic insulators. Ground-multiplet populations give Faraday C in the atomic ionic-core and molecular active-space CI models. |
//!
//! The one statement that binds the track together lives in
//! [`giao::MagneticModel`]: g-xTB's `H0` is a parameterized two-centre form,
//! so inheriting the London phase produces only `r`-moment terms, and the
//! paramagnetic `L·B/2c` and diamagnetic `A²/8c²` couplings come from an
//! EXPLICIT MODEL EXTENSION `T^mag` that a caller must see, not from "the
//! convention".

pub mod cd_spectrum;
pub mod commensurate;
pub mod cotton_mouton;
pub mod cotton_mouton_uhf;
pub mod ecd;
pub mod field;
pub mod full_phase;
pub mod giao;
pub mod gradient;
pub mod hyperfine;
pub mod hypermagnetizability;
pub mod magnetizability_gradient;
pub mod j_coupling;
pub mod london;
pub mod mcd;
pub(crate) mod mixed_pair;
pub mod moment_geometry;
pub mod nmr_spectrum;
pub mod optical_activity;
pub mod periodic;
pub mod quadrature;
pub mod restoring;
pub mod roa;
pub mod scf_complex;
pub mod shielding;
pub mod susceptibility;
pub mod synthetic_tb;
pub mod vcd;

pub use cd_spectrum::{
    CdAxis, CdBroadening, CdLineShape, ContinuousCdSpectrum, EcdGauge, broaden_cd, broaden_ecd,
};
pub use commensurate::{
    AdmissibleFlux, CommensurateField, CommensurateFlux, DEFAULT_FLUX_TOLERANCE,
    DEFAULT_MAX_DENOMINATOR, FLUX_QUANTUM_AU, FluxOrientation, FluxRequest, MAG_PBC_STAGE,
    MagneticBands, MagneticCell, MagneticFluxRequest, MagneticGammaScf,
    MagneticGammaUnrestrictedScf, MagneticManifold, MagneticMeshOptions, MagneticMeshScf,
    MagneticMeshSolution, MagneticSupercell, SUPERCELL_HERMITICITY_TOLERANCE,
    crystal_magnetic_cell, field_from_flux, flux_per_cell_quanta, magnetic_bands,
    nearest_admissible, periodic_magnetic_gamma_scf, periodic_magnetic_gamma_unrestricted_scf,
    periodic_magnetic_scf, quantize_flux,
};
pub use cotton_mouton::{
    CottonMouton, CottonMoutonConstant, ETA_AU_TO_CM3_PER_GAUSS2, MOLAR_COTTON_MOUTON_PREFACTOR,
    cotton_mouton_constant, cotton_mouton_hypermagnetizability, delta_alpha_chi_of,
    so3_product_quadrature,
};
pub use cotton_mouton_uhf::{
    MixedPairChannelReport, MixedPairReportUnrestricted, mixed_magnetic_field_pairs_unrestricted,
};
pub use ecd::{
    EcdOptions, EcdSpectrum, EcdState, GiaoEcdSpectrum, GiaoEcdState,
    ROTATORY_AU_TO_CGS_1E40, rotatory_strengths, td_ecd, td_ecd_from_state, td_ecd_giao,
    td_ecd_giao_from_state, td_ecd_giao_from_state_with_phase, td_ecd_giao_with_options,
    td_ecd_giao_with_phase,
};
pub use field::{
    BOHR_MAGNETON_AU, ELECTRON_G_FACTOR, LondonPhase, LondonPhaseModel, MagneticExchangeSeeds,
    MagneticFieldBreakdown, MagneticFieldOptions, MagneticFieldRequest, MagneticFieldScf,
    MagneticGeometrySeeds, MagneticOperatorSeeds, MagneticSpinChannels, MagneticSpinSeeds, TESLA_PER_ATOMIC_UNIT,
    TmagBlocks, density_second_moments, induced_angular_momentum, magnetic_energy_and_fock,
    magnetic_field_scf, magnetic_geometry_seeds, magnetic_unrestricted_geometry_seeds,
    spin_zeeman_operator, spin_zeeman_shift, tmag_blocks,
};
pub use full_phase::{FullOperatorBlocks, FullOperatorDefect};
pub use giao::{
    MagneticModel, MomentOrigin, SecondMoment, angular_momentum_matrices,
    diamagnetic_second_moment, h0_first_derivative, london_overlap_first_derivative,
    london_overlap_second_derivative, moment_velocity_matrices, pair_midpoint_second_moments,
};
pub use gradient::{
    MagneticGradient, TmagIntegralGradient, acp_phase_angles, acp_phase_gradient,
    acp_projector_overlap_adjoint, ao_atom_map, electronic_state_at_density,
    electronic_state_at_spin_densities, magnetic_field_gradient,
    magnetic_field_unrestricted_gradient, phase_adjoint, phase_angle_gradient, pulay_phase_adjoint,
    tmag_integral_gradient,
};
pub use hyperfine::{
    AtomDipolarHyperfine, AtomHyperfine, DIPOLAR_PERIODIC_DEFERRED_REASON, DipolarPart,
    HyperfineResult, Isotope, a_iso_mhz, default_isotope, dipolar_hyperfine_tensors,
    dipolar_prefactor_mhz, hyperfine_couplings, hyperfine_couplings_from_state, spin_density_at_nuclei,
    spin_density_at_nuclei_from_orbital_sets,
};
pub use magnetizability_gradient::{
    MagnetizabilityGradient, magnetizability_geometry_gradient,
    magnetizability_geometry_gradient_with_config,
};
pub use hypermagnetizability::{
    Hypermagnetizability, MagneticFourthTensor, fourth_directional, hypermagnetizability,
    hypermagnetizability_with_config,
};
pub use mcd::{
    CURIE_MODEL, MCD_STAGE, MOLECULAR_CURIE_MODEL, McdCurieSpectrum, McdCurieState,
    McdSpectrum, McdState, MolecularCurieBand, MolecularCurieOptions, MolecularCurieSpectrum,
    faraday_curie_with_options, faraday_terms, faraday_terms_from_state, faraday_terms_with_options,
    molecular_faraday_curie,
};
pub use nmr_spectrum::{NmrSpectrum, NmrSpectrumOptions, broaden_nmr};
pub use optical_activity::{OpticalActivity, OpticalActivityAtFrequency, optical_activity};
pub use periodic::{
    ConverseNmr, OrbitalMagnetization, OrbitalMagnetizationRoute, PeriodicSusceptibility,
    orbital_angular_momentum_trace, orbital_magnetization,
};
pub use restoring::{add_restoring_magnetizability, add_restoring_shieldings};
pub use roa::{
    RamanOpticalActivity, RoaMode, RoaTensorDerivatives, raman_optical_activity,
    roa_tensor_derivatives,
};
pub use scf_complex::{
    ComplexMatrix, ComplexScfOptions, ComplexScfResult, ComplexUnrestrictedScfResult,
    complex_unified_exchange, run_complex_scf, run_complex_unrestricted_scf,
};
pub use shielding::{
    AtomShielding, SHIELDING_PPM_PER_AU, ShieldingBreakdown, ShieldingResult,
    finite_field_shielding_oracle, inverse_distance_hessian, nmr_shieldings,
    nmr_shieldings_with_config, traceless_spin_dipole_operator,
};
pub use susceptibility::{
    CM3_PER_MOL_PER_AU, ExchangeAntisym, Magnetizability, MagnetizabilityReference,
    SpinChannelReference, antisymmetric_exchange_kernel, antisymmetric_exchange_kernel_raw,
    antisymmetry_defect, finite_field_susceptibility_oracle, hydrogen_langevin_susceptibility,
    imaginary_sector_exchange_kernel, magnetizability, magnetizability_unrestricted_channels,
    magnetizability_with_config,
};
pub use synthetic_tb::{
    FoldedBlocks, HarperEnergy, HofstadterMagnetizability, OccupiedGauge, PeierlsBond,
    PeierlsLattice, PeierlsSite, StarProductMagnetizability, SyntheticOrbitalMagnetization,
    TightBindingModel, TrigonometricGauge, band_energies, checkerboard_lattice, chern_number_tb,
    cluster_density, cluster_orbital_moment, doubled_haldane_lattice, flux_triangle,
    haldane_lattice, harper_energy, hofstadter_magnetizability, in_gap_chemical_potential,
    orbital_magnetization_tb, star_product_magnetizability,
};
pub use vcd::{VcdMode, VcdOptions, VcdSpectrum, broaden_vcd, vibrational_circular_dichroism};


/// Compensated accumulation of signed observable contributions.
pub(crate) fn compensated_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut remainder = 0.0_f64;
    for value in values {
        let next = sum + value;
        remainder += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + remainder
}
