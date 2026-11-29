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
//! A uniform magnetic field uses magnetic translations and needs a
//! separate uniform-field response for direct shielding and GZ-X susceptibility.

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedSccPotential, GeneratedScfState};
use crate::magnetic::giao::{MomentOrigin, SecondMoment, angular_momentum_matrices};
use crate::matrix::Matrix;
use crate::response::perturbation::Provenance;

mod converse;
mod gaussian_moment;
mod nuclear_dipole;
pub mod nuclear_dipole_bloch;
pub use nuclear_dipole::{
    NuclearDipoleImage, PeriodicNuclearDensityResponse, periodic_nuclear_dipole_operators,
    periodic_nuclear_dipole_response,
};
mod orbital_derivative;
mod orbital_reference;
mod projected_direct;
pub(crate) mod spinor_orbital;
pub use spinor_orbital::SpinorOrbitalMagnetization;
pub use orbital_derivative::{
    PeriodicMagneticBlochMoment, PeriodicMagneticBlochPoint, PeriodicMagneticBlochVariation,
    projected_orbital_moment_at_k,
};
pub use projected_direct::{ProjectedDirectNmr, projected_direct_nmr_shieldings};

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
                return Err(GxtbError::NotImplemented {
                    feature: "the exact second moment of the parameterized periodic Fock operator"
                        .into(),
                    stage: "PBC orbital magnetization (design §8.4)".into(),
                });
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

/// The DIRECT periodic shielding result (THEORY §16.6).
///
/// Deliberately NOT [`ConverseNmr`]: that type's `sigma_ppm` is defined as
/// `−V ∂M/∂m_N` and its `cell_volume` exists because the converse method IS a
/// `1/V` statement. Here `σ = ∂²E/∂B∂m_N` carries no `−V` factor, and the
/// volume means something else — the size of the periodic MOMENT ARRAY whose
/// `1/V` finite-size error THEORY (16.33) makes a required gate.
#[derive(Clone, Debug, PartialEq)]
pub struct PeriodicShielding {
    /// `σ_{N,αβ} = ∂²E/∂B_α∂m_{N,β}` in ppm, per nucleus, ORBITAL channel only
    /// (the Fermi-contact and spin-dipolar channels are outside this object —
    /// THEORY OPEN 16.6(d)).
    pub sigma_ppm: Vec<[[f64; 3]; 3]>,
    /// Cell volume (bohr³) the value belongs to. Reported because the periodic
    /// array of nuclear moments makes `σ` a `1/V` quantity that no `k`-mesh
    /// refines: a value without its volume cannot be extrapolated.
    pub cell_volume: f64,
    /// Whether every `U^{(B_α)}` solve converged.
    pub converged: bool,
    /// Warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// Where the derivative came from.
    pub provenance: Provenance,
}

/// The DIRECT periodic shielding `σ_{N,αβ} = ∂²E/∂B_α∂m_{N,β}` — DEFERRED, and
/// the route a caller should watch instead of the converse one.
///
/// # Why this exists beside [`converse_nmr_shieldings`]
///
/// THEORY §16.6 derives the direct route in §16's covariant representation and
/// finds it strictly cheaper. The `m_N` leg is LATTICE PERIODIC — its vector
/// potential is the same `A_N^per = −m_N × ∇Γ_per(r − R_N)` the converse route
/// uses — so only the `B` leg needs the covariant machinery, and by 2n+1 the
/// assembly
///
/// ```text
///   σ = E^{(α,m_β)}_frozen + ⟨R^{(m_β)}, U^{(α)}⟩_g + Tr(F^{(m_β)} P^{S,(α)})
/// ```
///
/// stands on the SAME three `U^{(B_α)}` solves design §8.6's `χ` already needs.
/// It therefore needs NEITHER the §8.4 orbital-magnetization evaluator NOR the
/// mixed `U^{(k,m_N)}` — the two objects [`converse_nmr_shieldings`] waits
/// for. After §8.6 this costs ONE contraction per nucleus.
///
/// [`periodic_nuclear_dipole_operators`] provides the periodic PSO and DSO
/// integrals. The uniform-field response and the mixed assembly are pending.
///
/// Only the SECOND metric term vanishes (`S^{(m)} = 0`, because the nuclear
/// phase rides inside `T^mag` rather than redefining the basis);
/// `Tr(F^{(m_β)} P^{S,(α)})` survives, since the London phase makes the
/// overlap depend on `B`. That is THEORY OPEN 16.6(b).
///
/// # What it is not
///
/// Orbital shielding only: the Fermi-contact and spin-dipolar channels are
/// outside `σ` here (THEORY OPEN 16.6(d)). And the periodic array of nuclear
/// moments makes the computed value a `1/V` finite-size quantity that no
/// `k`-mesh refines (THEORY (16.33)) — the supercell scaling is a required
/// gate, not a convergence courtesy. The absence of core shells is unchanged
/// by PBC, so the reportable quantity is a shift between sites at one level of
/// theory, never an absolute `σ`.
pub fn direct_nmr_shieldings(_state: &GeneratedScfState) -> Result<PeriodicShielding> {
    Err(GxtbError::NotImplemented {
        feature: "the DIRECT periodic NMR shielding sigma = d2E/dB dm_N (THEORY 16.6): the \
                  nuclear-moment leg is lattice periodic and needs nothing new, but the B leg \
                  is the design §8.6 GZ-X response U^(B) -- the covariant Sternheimer with the \
                  density-matrix exchange kernel -- which is not built. This route needs \
                  NEITHER the 8.4 orbital-magnetization evaluator NOR U^(k,m_N), which is what \
                  distinguishes it from the converse route"
            .to_string(),
        stage: "the direct periodic NMR route (design §8.5 direct route; prerequisite §8.6 GZ-X, THEORY §16.6)"
            .to_string(),
    })
}

/// Numerical controls of the periodic nuclear-moment operator and response.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConverseNmrOptions {
    /// Maximum Gaussian pair separation retained in the nuclear operator, in bohr.
    pub real_cutoff: f64,
    /// Maximum nonzero reciprocal vector magnitude, in inverse bohr.
    pub reciprocal_cutoff: f64,
    /// Controls of the coupled orbital response.
    pub solver: crate::response::ResponseSolverConfig,
}

impl Default for ConverseNmrOptions {
    fn default() -> Self {
        Self {
            real_cutoff: 18.0,
            reciprocal_cutoff: 28.0,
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

/// How far the GZ-X periodic-susceptibility programme has been VERIFIED
/// (design §8.6's staged go/no-go).
///
/// the design notes are explicit that "a no-go means reporting 'the GZ-X k-space assembly
/// is unverified' and shipping nothing". Encoding the stage as a type is what
/// makes that reportable instead of rhetorical: a periodic `χ` may only be
/// returned together with the stage it reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GzxStage {
    /// Nothing has been verified; no periodic χ may be reported.
    Unverified,
    /// 8.1 — non-interacting (`K = 0`), Peierls, orthogonal TB, gated against
    /// the Hofstadter/Harper closed form. The magnetic supercell is `q × 1`
    /// (times a two-site basis), NOT `q × q`, and the fixture must be a GAPPED
    /// two-sublattice (checkerboard) model: a single band is undefined at
    /// `∂²E/∂φ²|₀` at partial filling (de Haas–van Alphen oscillations) and
    /// vacuous at full filling. Rational flux quantizes the step at `1/q`, so
    /// reaching 1e-6 needs a `q` sweep with Richardson arbitration.
    NonInteractingHofstadter,
    /// 8.2 — the exchange kernel `K_x[δP(k)]` added to the Sternheimer
    /// equation (GZ presumes a local xc; g-xTB's density-matrix-functional
    /// exchange is the extension HF-GIAO needs too). Gated against the coupled
    /// molecular χ in the large-box limit.
    PlusExchangeKernel,
    /// 8.3 — g-xTB Si/NaCl: gauge invariance under occupied rotations, k
    /// convergence, and the literature order of magnitude `[experimental]`.
    GxtbProduction,
}

impl GzxStage {
    /// `Ok(())` only when the stage is high enough to report a number at all.
    ///
    /// # Errors
    ///
    /// [`GxtbError::NotImplemented`] naming the periodic susceptibility for anything below
    /// [`GzxStage::GxtbProduction`] — the design §8.6 rule that an unverified
    /// assembly ships nothing.
    pub fn require_shippable(self) -> Result<()> {
        if self == Self::GxtbProduction {
            return Ok(());
        }
        Err(GxtbError::NotImplemented {
            feature: format!(
                "a periodic magnetic susceptibility whose GZ-X verification only reaches \
                 {self:?} (design §8.6 stages the programme 8.1 -> 8.2 -> 8.3 and requires that a \
                 no-go report 'the GZ-X k-space assembly is unverified' and ship nothing)"
            ),
            stage: "the periodic susceptibility (design §8.6 PBC magnetic susceptibility, GZ-X)"
                .to_string(),
        })
    }
}

/// Periodic magnetic susceptibility, with its verification stage attached.
#[derive(Clone, Debug, PartialEq)]
pub struct PeriodicSusceptibility {
    /// `χ_αβ` per cell, atomic units.
    pub chi: [[f64; 3]; 3],
    /// How far the GZ-X programme has been verified for this run.
    pub stage_reached: GzxStage,
    /// Which second moment the assembly used.
    pub second_moment: SecondMoment,
    /// Whether every Sternheimer solve converged.
    pub converged: bool,
    /// Warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// Where the derivative came from.
    pub provenance: Provenance,
}

/// The GZ-X periodic susceptibility of a g-xTB state — DEFERRED (the periodic susceptibility),
/// with §8.6 step 1 of its go/no-go now PASSED and §8.6 step 2 the blocker.
///
/// **§8.6 step 1 is certified**: the covariant k-space machinery —
/// the exact star product of theory (16.3) with the intracell connection
/// inside `𝒟`, on the k stack — reproduces the Hofstadter/Harper `χ_φ` to
/// 2.3e-9 / 6.3e-9 relative on a synthetic `K = 0`, `S = 1`, point-orbital
/// model ([`crate::magnetic::synthetic_tb::star_product_magnetizability`]).
///
/// **What a g-xTB number still needs (§8.6 step 2, then 8.3)**: the exchange
/// kernel `K_x[δP(k)]` on the imaginary first-order density, which requires a
/// COMPLEX real-space `P(T)` through the Hadamard passes while the current
/// k-SCF assembles a real symmetric one (theory OPEN 16.5(i), design §12 (the primitive-cell Fock));
/// the metric star terms of a NON-orthogonal basis (`𝒯_α[𝒫, S]`, the `U_oo`
/// feed-through of OPEN 16.5(h)); the projected position `r̂ = S⁻¹X` (OPEN
/// 16.5(a)); and `T^mag` under periodicity. The model velocity is no longer
/// among the uncertainties: the covariant `𝒟_βH = i∂_kH + [τ_β, H]`
/// (theory (16.16)) — equivalently `∂_kH − i(X†H − HX)` for point orbitals —
/// is the one both the star product and the modern-theory evaluator use, and
/// they agree on `M` to 1.6e-14; design §8.6's written `∂_kH + i(X†H − HX)` has
/// the opposite commutator sign.
pub fn periodic_susceptibility(_state: &GeneratedScfState) -> Result<PeriodicSusceptibility> {
    Err(GxtbError::NotImplemented {
        feature: "the GZ-X periodic magnetic susceptibility of a g-xTB state. §8.6 step 1 of \
                  design §8.6's go/no-go PASSED (the covariant k-space star-product chi matches \
                  the Hofstadter reference to 2.3e-9 on a K = 0, S = 1 point-orbital model); \
                  §8.6 step 2 needs the exchange kernel K_x[dP(k)] on a COMPLEX real-space \
                  density (design §12 (the primitive-cell Fock), theory OPEN 16.5(i)) and the non-orthogonal metric star \
                  terms, and 8.3 is the g-xTB number itself, which ships only after both"
            .to_string(),
        stage: "the periodic susceptibility (design §8.6 PBC magnetic susceptibility, GZ-X; §8.6 step 1 passed, 8.2 blocked \
                on design §12 (the primitive-cell Fock))"
            .to_string(),
    })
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

    /// The two PBC entry points refuse with typed, stage-named deferrals.
    #[test]
    fn the_pbc_magnetic_entry_points_name_their_stages() {
        let state = water();
        let cases: [(GxtbError, &str); 2] = [
            (
                direct_nmr_shieldings(&state).unwrap_err(),
                "the direct periodic NMR route ",
            ),
            (
                periodic_susceptibility(&state).unwrap_err(),
                "the periodic susceptibility ",
            ),
        ];
        for (error, prefix) in cases {
            let GxtbError::NotImplemented { stage, .. } = &error else {
                panic!("expected a typed deferral, got {error:?}");
            };
            assert!(stage.starts_with(prefix), "unexpected stage {stage:?}");
        }
    }

    /// The go/no-go ladder is ORDERED and only the top rung ships.
    #[test]
    fn only_the_top_gzx_stage_may_ship_a_number() {
        assert!(GzxStage::Unverified < GzxStage::NonInteractingHofstadter);
        assert!(GzxStage::NonInteractingHofstadter < GzxStage::PlusExchangeKernel);
        assert!(GzxStage::PlusExchangeKernel < GzxStage::GxtbProduction);
        for stage in [
            GzxStage::Unverified,
            GzxStage::NonInteractingHofstadter,
            GzxStage::PlusExchangeKernel,
        ] {
            let error = stage.require_shippable().unwrap_err();
            let GxtbError::NotImplemented { stage: named, .. } = &error else {
                panic!("expected a typed deferral, got {error:?}");
            };
            assert!(
                named.starts_with("the periodic susceptibility "),
                "unexpected stage {named:?}"
            );
        }
        GzxStage::GxtbProduction
            .require_shippable()
            .expect("the verified stage ships");
    }

    /// The position-operator convention is REUSED, not re-derived: the name
    /// the PBC electric field already gates is the one this module cites.
    #[test]
    fn the_position_operator_convention_is_the_existing_one() {
        assert_eq!(crate::response::conventions::CONV_POS, "CONV-POS");
    }
}
