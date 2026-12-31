// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! NN-xTB: environment-dependent parameters from a learned atomic descriptor
//! (EXPERIMENTAL).
//!
//! Xia, Thie, Soon and Barca, *Nature Communications* **17**, 7302 (2026),
//! DOI 10.1038/s41467-026-73184-z.
//!
//! Semi-empirical tight binding fixes one parameter set per ELEMENT. NN-xTB
//! keeps the g-xTB functional form exactly as it is and learns a per-ATOM shift
//! to those parameters from the atom's environment, so a carbonyl carbon and a
//! methyl carbon no longer have to share a hardness. Nothing about the physics
//! changes; what changes is where the numbers come from.
//!
//! # The shape of the thing
//!
//! * [`registry`] — the table of shiftable parameter classes. Everything else
//!   enumerates it: the network's output head, the checkpoint format, the
//!   injection sites, the training loop. Adding a parameter is a row plus an
//!   application site.
//! * [`bound`] — the bounded parameterization `B(x) = s·tanh(c·x/s)` that turns
//!   an unbounded network output into a shift that cannot leave a physically
//!   sensible window, cannot cross zero for sign-constrained parameters, and is
//!   `O(1e-4)` for an untrained network so training starts from the baseline
//!   surface.
//! * [`shifts`] — the per-atom shift table and the view that parameter lookups
//!   consult. Absent means bit-identical.
//!
//! # No model means no change, exactly
//!
//! With no checkpoint loaded, every lookup returns its baseline f64 untouched —
//! not `baseline + 0.0`. The default molecular path has to stay byte-for-byte
//! what it was, and the bit-parity fixtures check the bytes.
//!
//! # Mechanism coverage, honestly
//!
//! All three mechanisms are injected and trained: A (Fock-level,
//! basis-independent), B (basis-affecting — q-vSZP exponent scales, CN radii,
//! EEQ-BC χ — threaded through the shift-aware CN/EEQ/basis builders), and C
//! (integral-operator: ACP projector exponents).
//!
//! `∂E/∂Δp` is ANALYTIC for ALL FIFTEEN classes. Eleven of them — every
//! mechanism-A class — go through [`adjoint_analytic`] (design §11 (analytic NN parameter adjoints)): closed
//! form at the converged density, from one SCF, riding the geometry gradient's
//! own adjoint buffers, with the three KERNEL classes (`hubbard`,
//! `shell_hubbard`, `fock_cscale`) chained through [`kernel_hubbard`]. The
//! three mechanism-B classes and the one mechanism-C class go through
//! [`adjoint_jet`], the density-Jet frozen functional on a Route-A parameter
//! seed, which carries the Pulay term `−Tr(W ∂S/∂Δp)` a frozen-density adjoint
//! would be missing. The registry's `analytic_adjoint` flag tracks the
//! mechanism-A half only and is kept in step with that module by a test, so a
//! row cannot claim a route that does not exist, and both analytic routes'
//! gates compare every column against the exact full-SCF difference.
//!
//! `∂²E/∂Δp∂R` — the FORCE-loss adjoint, design §11 (the analytic force-loss adjoint) — is analytic for
//! ALL FIFTEEN classes. `increment` and `hubbard_derivs` go through
//! [`mod@force_adjoint`]'s own mechanism-A route; the other thirteen ride the
//! mixed `(R, Δp)` Jet of [`force_adjoint_jet`] on
//! [`crate::jet::seed::SEEDED_PARAM_CLASSES`], which the analytic force-loss adjoint extended from
//! the four mechanism-B/C classes to five mechanism-A ones as well
//! (`h0_selfenergy`, `h0_selfenergy_cn`, `shell_hubbard`, `repulsion_alpha`,
//! `repulsion_zeff`).
//!
//! The later the remaining force-adjoint classes stages also closed `hubbard`, `fock_cscale`,
//! `aes_dipole_scale` and open-shell `spin_scale`. Parameter-point guards
//! remain; see [`force_adjoint::shift_invisible_to_the_geometry_cphf`].
//! These derivatives treat the parameter slots as independent. The current
//! force trainer fits `E_R|p`; inference uses `E_R + E_p p_R`. The extra
//! weight derivative `E_pp[p_R,p_theta] + E_p p_Rtheta` of that descriptor
//! chain is separate work, not a missing `E_Rp` class (docs/nn-xtb.md §5.3).
//!
//! Every DFT-D4S parameter is excluded by instruction, and there is no injection
//! hook on the dispersion side at all — so the exclusion cannot be defeated by
//! adding a registry row.

pub mod adjoint;
pub mod adjoint_analytic;
pub mod adjoint_contracted;
pub mod adjoint_jet;
pub mod bound;
pub mod checkpoint;
pub mod clebsch;
/// The `gxtb-rs-train` command line, included in standard builds.
pub mod cli;
/// Dataset preparation, validation and ingestion with TOML manifests.
pub mod dataset;
pub mod density;
pub mod driver;
pub mod following;
pub mod force_adjoint;
pub mod force_adjoint_jet;
pub mod force_training;
pub mod hessian;
pub mod kernel_hubbard;
pub mod layers;
pub mod metrics;
pub mod model;
pub mod path;
pub(crate) mod path_hessian;
pub mod radial;
pub mod registry;
pub mod fit_state;
pub mod response_fit;
pub mod shifts;
pub(crate) mod simd;
pub mod spectra;
pub mod spherical;
pub mod symmetric;
pub mod train;
pub mod unverified;
pub mod weights;

pub use adjoint::{
    DEFAULT_RAW_STEP, energy_at, energy_gradient, energy_gradient_with, loss_gradient_with,
};
pub use adjoint_analytic::{
    ANALYTIC_CLASSES, analytic_class, analytic_energy_gradient,
    analytic_energy_gradient_from_state, energy_gradient_hybrid, energy_gradient_hybrid_from_state,
    kernel_parameter_legs,
};
pub use adjoint_jet::{JET_ADJOINT_CLASSES, jet_energy_gradient, jet_energy_gradient_from_state};
pub use bound::{Parameterization, apply, apply_derivative, bounded_shift};
pub use checkpoint::{
    CheckpointMetadata, load as load_model, load_with_metadata as load_model_with_metadata,
    save as save_model, save_with_metadata as save_model_with_metadata,
};
pub use density::{DensityEnergy, DensityFunctional};
pub use driver::{
    PreparedForward, consistent_calculate, consistent_calculate_materialized,
    ConsistentPoint, consistent_energy, consistent_periodic_calculate, consistent_periodic_stress,
    consistent_periodic_stress_numerical,
    consistent_calculate_prepared, consistent_roks_calculate, coverage_warning, install_shifts,
    prepare_forward,
    uncovered_atoms, with_model,
};
pub use force_adjoint::{
    FORCE_ADJOINT_CLASSES, ForceAdjointReport, force_adjoint, force_adjoint_class,
};
pub use force_adjoint_jet::JET_FORCE_ADJOINT_CLASSES;
pub use hessian::{NnHessianReport, consistent_analytic_hessian, consistent_hessian};
pub use kernel_hubbard::{KernelCertification, KernelParameterLegs};
pub use metrics::{Deviation, SubsetEnergies, Wtmad2Report, wtmad2};
pub use model::{Architecture, NnModel};
pub use path::NnPath;
pub use registry::{
    Layout, Mechanism, NN_PARAMETER_CLASSES, NnParameterClass, class, implemented_classes,
};
pub use shifts::{NnParameterShifts, ShiftView};
pub use spectra::{consistent_vibrational_analysis, consistent_vibrational_analysis_from_report};
