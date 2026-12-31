// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Orbital magnetization and nuclear magnetic response in periodic g-xTB.
//!
//! The Gaussian connection follows
//! [`crate::response::conventions::CONV_POS`].
//! Its image matrix is `X^α(T) = ⟨μ,0|(r−T)_α|ν,T⟩`, with
//! `X(k) = Σ_T exp(ik·T) X(T)` and `∂_k S(k) = i(X(k)† − X(k))`.
//! The same unfolded basis provides the local kinetic angular momentum
//! and the basis-complement curvature of the Berry metric.
//!
//! The occupied-space trace follows
//! [Ceresoli et al.](https://doi.org/10.1103/PhysRevB.74.024408).
//! The parameterized Fock defines the self-circulation part in the finite
//! g-xTB orbital space. The Berry part uses the full Gaussian metric and
//! the kinetic contribution comes from the magnetic Hamiltonian.
//!
//! A nuclear dipole repeated in every cell is a lattice-periodic
//! perturbation in the converse method of
//! [Thonhauser et al.](https://doi.org/10.1063/1.3216028).
//! A uniform magnetic field uses magnetic translations. Its response gives
//! the magnetic susceptibility and the direct shielding.

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedSccPotential, GeneratedScfState};
use crate::magnetic::giao::{MomentOrigin, SecondMoment, angular_momentum_matrices};
use crate::matrix::Matrix;
use crate::response::perturbation::Provenance;

mod circular;
mod converse;
mod fourth;
mod gaussian_moment;
mod nuclear_dipole;
pub mod nuclear_dipole_bloch;
pub(in crate::magnetic) use circular::cell_circular_dichroism;
pub(in crate::magnetic) use fourth::cell_hypermagnetizability;
pub use fourth::{PeriodicHypermagnetizability, periodic_hypermagnetizability};
pub use nuclear_dipole::{
    NuclearDipoleImage, PeriodicNuclearDensityResponse, periodic_nuclear_dipole_operators,
    periodic_nuclear_dipole_response,
};
mod optical_activity;
pub(in crate::magnetic) use optical_activity::cell_rotatory_strengths;
mod orbital_derivative;
mod orbital_reference;
mod projected_direct;
pub(crate) mod spinor_orbital;
mod star;
mod susceptibility_gradient;
pub(in crate::magnetic) use susceptibility_gradient::cell_magnetizability_gradient;
mod uniform_field;
pub use orbital_derivative::{
    PeriodicMagneticBlochMoment, PeriodicMagneticBlochPoint, PeriodicMagneticBlochVariation,
    projected_orbital_moment_at_k,
};
pub use projected_direct::{ProjectedDirectNmr, projected_direct_nmr_shieldings};
pub use spinor_orbital::SpinorOrbitalMagnetization;
pub(in crate::magnetic) use uniform_field::cell_magnetizability;
pub use uniform_field::{
    PeriodicShielding, PeriodicSusceptibility, UniformFieldOptions, direct_nmr_shieldings,
    direct_nmr_shieldings_with_options, periodic_susceptibility,
    periodic_susceptibility_with_options,
};

/// How an orbital magnetization was obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrbitalMagnetizationRoute {
    /// **An exact identity, not a computation.**
    ///
    /// The zero-field scalar and collinear model has real Hamiltonian and
    /// overlap image blocks, without spin–orbit coupling. In each spin
    /// channel, `H(−k) = H(k)*` forces the orbital magnetization to vanish:
    ///
    /// ```text
    ///   M ≡ 0   for a real-orbital g-xTB state (RHF or collinear UHF), exactly.
    /// ```
    ///
    /// design §8.4 uses exactly this as a FIXTURE: `M = 0` on a real state is an
    /// identity gate, and a non-zero result is a bug. A physically non-zero
    /// `M` first appears at first order in the nuclear moments (§8.5) or in
    /// `B` (§8.6), or with the SOC layer (§8.7) — never in the unperturbed
    /// state.
    ///
    /// The result carries a WARNING saying this, so a caller cannot mistake
    /// the exact zero for "the modern-theory evaluator ran and returned a
    /// small number".
    TimeReversalIdentity,
    /// The modern-theory k-space evaluator
    /// `M = (1/2c) Im Σ_n ∫[dk] ⟨∂̃_k u_n|×(H_k+ε_n−2μ)|∂̃_k u_n⟩ + M_kin`
    /// with `∂̃ = Q_k ∂_k`. The projected route uses the insulating
    /// occupied-to-virtual momentum response and the Gaussian kinetic term.
    ModernTheory,
}

/// Orbital magnetization, with the design §2.2 reporting contract.
#[derive(Clone, Debug, PartialEq)]
pub struct OrbitalMagnetization {
    /// `M` in atomic units (magnetization = moment per cell volume).
    pub m: [f64; 3],
    /// Which route produced it — an identity or an evaluator.
    pub route: OrbitalMagnetizationRoute,
    /// Which second moment the assembly used (design §8.4: molecular gates must
    /// compare like with like).
    pub second_moment: SecondMoment,
    /// Whether every response solve behind it converged. `true` for the
    /// identity route, which solves nothing.
    pub converged: bool,
    /// Warnings, including the identity disclaimer.
    pub warnings: Vec<String>,
    /// Where the value came from.
    pub provenance: Provenance,
}

/// Orbital magnetization by the requested route (design §8.4).
///
/// [`OrbitalMagnetizationRoute::TimeReversalIdentity`] returns an EXACT zero
/// with the identity recorded in `warnings`; it is not a placeholder and not a
/// truncation. [`OrbitalMagnetizationRoute::ModernTheory`] evaluates the
/// Brillouin-zone trace for the projected, integer-filled g-xTB reference.
/// Its Gaussian position, angular momentum and overlap use unfolded images,
/// while the Fock momentum derivative uses the fixed-geometry interpolation
/// of the actual SCF grid. Time reversal makes the integrated moment vanish
/// for this real reference. An external magnetic or nuclear field requires a
/// different self-consistent Bloch state.
pub fn orbital_magnetization(
    state: &GeneratedScfState,
    route: OrbitalMagnetizationRoute,
    second_moment: SecondMoment,
) -> Result<OrbitalMagnetization> {
    match route {
        OrbitalMagnetizationRoute::TimeReversalIdentity => {
            if state.magnetic_field.is_some() {
                return Err(GxtbError::InvalidInput(
                    "the time-reversal orbital identity is unavailable for a finite-field state"
                        .into(),
                ));
            }
            crate::calculator::require_converged_probe(state, "time-reversal orbital moment")?;
            Ok(OrbitalMagnetization {
            m: [0.0; 3],
            route,
            second_moment,
            converged: true,
            warnings: vec![
                "orbital magnetization M = 0 EXACTLY by time reversal: every g-xTB real-space \
                 block is real (no spin-orbit coupling, no complex hopping), so H(-k) = H(k)* \
                 and the orbital magnetization of the unperturbed state vanishes identically. \
                 This is an identity, NOT the output of the modern-theory evaluator; a \
                 physically non-zero M requires first order in m_N (design §8.5), in B (design §8.6), \
                 or the SOC layer (design §8.7)"
                    .to_string(),
            ],
            provenance: Provenance::Analytic,
            })
        }
        OrbitalMagnetizationRoute::ModernTheory => {
            if second_moment != SecondMoment::Projected {
                return Err(GxtbError::InvalidInput(
                    "the modern-theory orbital magnetization has no exact second moment: the \
                     parameterized Fock operator is defined on the AO space only, so the part \
                     of a momentum derivative outside that space has no energy. Use \
                     SecondMoment::Projected"
                        .into(),
                ));
            }
            Ok(OrbitalMagnetization {
                m: orbital_reference::orbital_magnetization_of_reference(state)?,
                route,
                second_moment,
                converged: true,
                warnings: vec![
                    "The projected orbital magnetization uses the SCF-grid Fock interpolation, +                     with unfolded Gaussian AO position and kinetic contributions."
                        .into(),
                ],
                provenance: Provenance::Analytic,
            })
        }
    }
}

/// The molecular counterpart of the `M = 0` identity: the orbital magnetic
/// moment `⟨L⟩/2c` of a real-orbital state, as an actually computed number.
///
/// `Tr(P M_α)` with `P` real SYMMETRIC and `M_α` real ANTISYMMETRIC
/// ([`crate::magnetic::giao::angular_momentum_matrices`]) is exactly zero, so
/// this routine measures the same physics the PBC identity asserts, on a real
/// fixture, with real integrals — which is what turns "M = 0 by time reversal"
/// from a claim into a gate.
///
/// Returns the three Cartesian components of the Frobenius pairing
/// `⟨P, M_α⟩ = Σ_{μν} P_{μν} M_{α,μν}`, which for the symmetric `P` is
/// `Tr(P M_α)`. The moment itself is `−(1/2c)` times this; the GATE is that
/// the pairing vanishes, so the raw pairing is what is reported.
pub fn orbital_angular_momentum_trace(
    potential: &GeneratedSccPotential,
    density: &Matrix,
    origin: MomentOrigin,
) -> Result<[f64; 3]> {
    let l = angular_momentum_matrices(potential, origin)?;
    let mut out = [0.0; 3];
    for (axis, matrix) in l.iter().enumerate() {
        out[axis] = density.trace_product(matrix)?;
    }
    Ok(out)
}

/// Converse-NMR shieldings, with the design §2.2 reporting contract.
#[derive(Clone, Debug, PartialEq)]
pub struct ConverseNmr {
    /// `σ_{N,αβ} = −V ∂M_α/∂m_{N,β}` in ppm, per nucleus.
    pub sigma_ppm: Vec<[[f64; 3]; 3]>,
    /// Cell volume the `−V` factor used (bohr³) — reported because the whole
    /// method is a `1/V` statement and the large-box gate is on that scaling.
    pub cell_volume: f64,
    /// Whether each coupled nuclear-moment response converged.
    pub converged: bool,
    /// Largest relative residual among the coupled nuclear-moment solves.
    pub residual: f64,
    /// Number of response operator applications across all moments.
    pub iterations: usize,
    /// Warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// Where the derivative came from.
    pub provenance: Provenance,
}

/// Numerical controls of the periodic nuclear-moment operator and response.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConverseNmrOptions {
    /// Maximum Gaussian pair separation retained in the nuclear operator, in bohr.
    pub real_cutoff: f64,
    /// Radius of the reciprocal sum in inverse bohr. It divides the work
    /// between that sum and nearby nuclear images, not the accuracy.
    pub reciprocal_cutoff: f64,
    /// Controls of the coupled orbital response.
    pub solver: crate::response::ResponseSolverConfig,
}

impl Default for ConverseNmrOptions {
    fn default() -> Self {
        Self {
            real_cutoff: 18.0,
            reciprocal_cutoff: 8.0,
            solver: crate::response::ResponseSolverConfig::default(),
        }
    }
}

/// Orbital converse NMR with default numerical cutoffs.
pub fn converse_nmr_shieldings(state: &GeneratedScfState) -> Result<ConverseNmr> {
    converse_nmr_shieldings_with_options(state, &ConverseNmrOptions::default())
}

/// Projected valence converse shielding `σ_αβ = -V ∂M_α/∂m_β` in ppm.
///
/// The corrected dipole operator repeats once per primitive cell with the
/// macroscopic reciprocal term omitted. The orbital magnetization contains
/// the projected Bloch contribution and the local Gaussian kinetic term.
/// The mixed momentum response differentiates the explicit nuclear PSO and
/// the self-consistent, SCF-grid-interpolated exchange Fock. The calculation
/// uses a converged bulk, zero-field, integer-filled scalar or collinear
/// insulating reference. Converge the real and reciprocal cutoffs and the
/// SCF grid separately for the material of interest.
pub fn converse_nmr_shieldings_with_options(
    state: &GeneratedScfState,
    options: &ConverseNmrOptions,
) -> Result<ConverseNmr> {
    converse::projected_converse_shielding(state, options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;

    fn water() -> GeneratedScfState {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        calculator
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("water SCF")
    }

    /// The IDENTITY GATE of design §8.4, in the form that can be measured on a
    /// molecular fixture with real integrals: `Tr(P L_α) = 0` for a
    /// real-orbital state.
    ///
    /// `P` is real symmetric, `L_α` (with the `−i` factored out) is real
    /// antisymmetric, and the trace of a symmetric against an antisymmetric
    /// matrix vanishes. A non-zero result would mean either that the angular
    /// momentum matrices are not antisymmetric (a `d_origin` leak or an `ε`
    /// sign, caught in `crate::magnetic::giao`) or that the density is not
    /// symmetric — both bugs. This is the molecular shadow of "M = 0 exactly
    /// without SOC".
    #[test]
    fn a_real_orbital_state_has_zero_orbital_magnetic_moment() {
        let state = water();
        let density = state
            .electronic_state
            .density
            .as_ref()
            .expect("a converged RHF density");
        for origin in [MomentOrigin::Global([0.0; 3]), MomentOrigin::PairMidpoint] {
            let trace = orbital_angular_momentum_trace(&state.scc_potential, density, origin)
                .expect("angular momentum trace");
            let worst = trace.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
            // Threshold: 1e-12 absolute. The trace is an exact algebraic
            // cancellation over ~n^2 terms of order 1, so this is a few
            // hundred ulp; a genuine orbital moment would be O(1).
            assert!(
                worst <= 1.0e-12,
                "{origin:?}: Tr(P L) = {trace:?}, but a real-orbital state must have zero \
                 orbital magnetic moment"
            );
        }
    }

    /// The identity route returns an exact, labelled zero. The Bloch
    /// evaluator requires a periodic reference.
    #[test]
    fn the_orbital_magnetization_identity_is_exact_and_labelled() {
        let state = water();
        let identity = orbital_magnetization(
            &state,
            OrbitalMagnetizationRoute::TimeReversalIdentity,
            SecondMoment::Exact,
        )
        .expect("the identity route always succeeds");
        assert_eq!(identity.m, [0.0; 3]);
        assert!(identity.converged);
        assert_eq!(identity.provenance, Provenance::Analytic);
        assert!(
            identity.warnings.iter().any(|w| w.contains("identity")),
            "the exact zero must be labelled as an identity, not presented as a computation"
        );

        let error = orbital_magnetization(
            &state,
            OrbitalMagnetizationRoute::ModernTheory,
            SecondMoment::Projected,
        )
        .unwrap_err();
        assert!(
            matches!(error, GxtbError::InvalidInput(message) if message.contains("periodic cell"))
        );
    }

    #[test]
    fn the_orbital_time_reversal_identity_refuses_a_converged_finite_field() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let options = GeneratedScfOptions {
            magnetic_field: Some(crate::magnetic::MagneticFieldRequest::new([0.3, -0.2, 0.5])),
            include_derivative_buffers: false,
            ..Default::default()
        };
        let state = calculator
            .generate_scf_state(&molecule, options)
            .expect("water finite-field SCF");
        let field = state.magnetic_field.as_ref().expect("complex SCF state");
        assert!(field.converged && field.density.im.max_abs() > 1e-5);
        let error = orbital_magnetization(
            &state,
            OrbitalMagnetizationRoute::TimeReversalIdentity,
            SecondMoment::Exact,
        )
        .unwrap_err();
        assert!(
            matches!(error, GxtbError::InvalidInput(message) if message.contains("finite-field"))
        );
    }

    /// The position-operator convention is REUSED, not re-derived: the name
    /// the PBC electric field already gates is the one this module cites.
    #[test]
    fn the_position_operator_convention_is_the_existing_one() {
        assert_eq!(crate::response::conventions::CONV_POS, "CONV-POS");
    }
}
