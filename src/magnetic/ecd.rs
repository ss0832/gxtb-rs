// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Electronic circular dichroism: the rotatory strength `R_n` of every TD
//! excited state, in BOTH gauges (design §8 magnetic follow-up, ECD rotatory strengths).
//!
//! # What this module computes
//!
//! For each converged TD state `n` this is the scalar
//!
//! ```text
//!   R_n = Im( ⟨0|μ̂|n⟩ · ⟨n|m̂|0⟩ )
//! ```
//!
//! with the ELECTRIC dipole operator `μ̂ = −e r̂ = −r̂` and the MAGNETIC dipole
//! operator `m̂ = (q/2m_e c) L̂ = −(1/2c) L̂` (electron charge `q = −e = −1`,
//! `m_e = 1`, `c = 1/α` = [`crate::magnetic::giao::SPEED_OF_LIGHT_AU`]). The
//! electron charge is carried EXPLICITLY here and nowhere else: the crate's
//! [`crate::response::TdState::transition_dipole`] is documented as
//! `√2·Σ X_ai ⟨i|r|a⟩`, i.e. the CHARGE-FREE `⟨0|r̂|n⟩`, and this module
//! reuses that array verbatim rather than rebuilding it. The two minus signs
//! (one from `μ̂`, one from `m̂`) cancel in the product, which is why a sign
//! error in the charge convention alone cannot be seen in `R` — the signs that
//! CAN be seen are pinned by the gates listed at the end of these docs.
//!
//! # The three transition moments, in the crate's conventions
//!
//! AO operators (all real):
//!
//! | object | routine | symmetry |
//! |---|---|---|
//! | `D_α = ⟨μ|r_α|ν⟩` | [`crate::response::dipole::ao_dipole_matrices`] | symmetric |
//! | `V_α = ⟨μ|∂_α|ν⟩` | [`crate::response::dipole::ao_velocity_matrices`] | ANTIsymmetric |
//! | `M_α = ε_αβγ⟨μ|(r−O)_β ∂_γ|ν⟩` | [`angular_momentum_matrices`] | ANTIsymmetric |
//!
//! with `⟨μ|L̂_{O,α}|ν⟩ = −i M_α` (theory §14: `p = −i∇` ⇒
//! `L_α = −i ε_αβγ (r−O)_β ∂_γ`). The origin is ONE GLOBAL gauge origin,
//! [`MomentOrigin::Global`] — NOT [`MomentOrigin::PairMidpoint`]. The
//! pair-midpoint convention exists so that the `T^mag` model extension stays
//! translation-covariant under a London phase; ECD asks a different question
//! ("what is the magnetic moment of this transition about the point `O`"), and
//! its answer is origin DEPENDENT in a finite basis by a closed form that this
//! module derives and its gate measures.
//!
//! Projected onto the occupied→virtual block in the flat `k = i·n_virt + a`
//! layout of `response/THEORY.md` §1 (`project_occ_virt` returns the `(a, i)`
//! block, so `d_ov[α][k] = ⟨a|r_α|i⟩ = ⟨i|r_α|a⟩`, `v_ov[α][k] = ⟨a|∂_α|i⟩ =
//! −⟨i|∂_α|a⟩`, `m_ov[α][k] = (CᵀM_αC)_{ai} = −(CᵀM_αC)_{ia}`), and contracted
//! with the state's amplitudes — the PROPERTY vector `p` (`X` for TDA, `X+Y`
//! for RPA) for the electric moment, the VELOCITY vector `q` (`X` for TDA,
//! `X−Y` for RPA) for the two anti-Hermitian ones:
//!
//! ```text
//!   d_α = √2 Σ_k p_k d_ov[α][k]      (= TdState::transition_dipole)
//!   w_α = √2 Σ_k q_k v_ov[α][k]      (pinned by f_vel = (2/3ω)|w|²)
//!   ℓ_α = √2 Σ_k q_k m_ov[α][k]
//! ```
//!
//! (open shell: no `√2`, and the sum runs over the concatenated α⊕β space,
//! each channel projected with its own MO coefficients). `X−Y` is recovered
//! from the stored `X+Y` exactly as [`crate::response::TdState::amplitudes`]
//! documents, `X−Y = ω·Δε⁻¹·(X+Y)` elementwise, which is `rpa.rs`'s
//! `X−Y = √ω Δ^{−½}Z`, `X+Y = ω^{−½}Δ^{½}Z` rearranged.
//!
//! The physical moments then are, with real orbitals and real amplitudes,
//!
//! ```text
//!   ⟨0|r̂_α|n⟩ = d_α                         (real)
//!   ⟨0|∇_α|n⟩ = √2 Σ_k q_k ⟨i|∂_α|a⟩ = −w_α
//!   ⟨0|p̂_α|n⟩ = −i ⟨0|∇_α|n⟩ = +i w_α  ⇒  ⟨n|p̂_α|0⟩ = −i w_α
//!   ⟨0|L̂_α|n⟩ = −i √2 Σ_k q_k (CᵀM_αC)_{ia} = +i ℓ_α  ⇒  ⟨n|L̂_α|0⟩ = −i ℓ_α
//! ```
//!
//! so `⟨0|μ̂|n⟩ = −d` and `⟨n|m̂|0⟩ = −(1/2c)(−i ℓ) = +i ℓ/(2c)` — the magnetic
//! transition moment is purely IMAGINARY, and [`EcdState::magnetic_dipole`]
//! stores its imaginary part `ℓ/(2c)` rather than stating that it is real.
//!
//! # The two gauges
//!
//! ```text
//!   R^length   = Im( (−d)·(i ℓ/2c) )            = −(1/2c) d·ℓ
//! ```
//!
//! The velocity gauge replaces the length-gauge electric moment by the
//! momentum one through the exact-state relation `p̂ = i[Ĥ, r̂]`, i.e.
//! `⟨0|p̂|n⟩ = −i ω_n ⟨0|r̂|n⟩` ⇒ `⟨0|r̂|n⟩ → ⟨0|p̂|n⟩/(−i ω_n) = −w/ω_n`, so
//!
//! ```text
//!   R^velocity = Im( (+w/ω)·(i ℓ/2c) )          = +(1/(2c ω)) w·ℓ
//! ```
//!
//! **Why these two signs are consistent and not a coincidence.** In a complete
//! basis `⟨a|∇|i⟩ = −Δε ⟨a|r|i⟩`, hence `w → −ω d` and `R^velocity → R^length`
//! with a `+1` ratio. A flipped sign anywhere in the `w` or `ℓ` chain would
//! make the measured ratio `≈ −1` instead of `≈ +1`, which is what gate (e)
//! reads.
//!
//! # Gauge-origin dependence, in closed form
//!
//! Shifting the gauge origin `O → O + e` shifts `(r − O) → (r − O) − e`, so
//! `L̂ → L̂ − e × p̂` and, at the level of the real matrices,
//! `M_α(O+e) = M_α(O) − (e × V)_α` exactly. Therefore
//!
//! ```text
//!   ℓ(O + e) = ℓ(O) − (e × w)
//!   ΔR^length   = −(1/2c) d·(−(e × w)) = +(1/2c) d·(e × w)
//!   ΔR^velocity = +(1/(2cω)) w·(−(e × w)) ≡ 0
//! ```
//!
//! The velocity gauge is origin invariant STRUCTURALLY (`w·(e×w) = 0` for any
//! `e`), not merely in the complete-basis limit — that is the sharpest single
//! statement this module can make, and gate (b) measures it at `1e-12` while
//! measuring the length-gauge shift against the `+(1/2c) d·(e×w)` closed form.
//!
//! **The consequence for symmetry, stated because it surprises people.** An
//! achiral molecule has `R_n ≡ 0` because `d` is polar and `ℓ` axial — but
//! `L̂ = (r − O) × p̂` is covariant under an improper operation only when the
//! gauge origin `O` lies ON the symmetry element. Put `O` off the mirror plane
//! and `R^length` of an achiral molecule becomes NON-ZERO, by exactly the
//! shift above (measured at `3.3e-4` a.u. on planar trans-H₂O₂ for an origin
//! `0.72` bohr off its plane — signal, not noise). `R^velocity` stays zero
//! there, because it is origin invariant. Neither number is wrong: the
//! length-gauge rotatory strength of a finite-basis state simply is an
//! origin-dependent quantity, and [`EcdOptions::origin`] is therefore part of
//! the answer, reported on every surface. `tests/td_ecd.rs` gate (c) asserts
//! all three statements rather than quietly choosing the origin that makes the
//! first one true.
//!
//! # Units, derived rather than pasted
//!
//! `R` is returned in ATOMIC UNITS of the convention above (`m̂` carrying its
//! `1/2c`). In Gaussian units the electric and magnetic dipole share one
//! dimension (`esu·cm = erg/G`), and a magnetic moment written as `−L̂/2c` with
//! `L̂` in `ħ` is measured in the SAME atomic unit as the electric dipole,
//! `e·a₀` (for `L = ħ`: `m = 1/(2c) = 3.6485e-3` a.u. and `μ_B = 9.274e-21
//! erg/G`, so the unit is `μ_B/(1/2c) = 2.5417e-18 erg/G = e a₀`). Hence
//!
//! ```text
//!   R[esu² cm²] = R[a.u.] · (e a₀)²,
//!   e  = 1.602176634e-19 C × 2.99792458e9 (esu/C) = 4.80320471257e-10 esu
//!   a₀ = 1e-8 cm / BOHR_PER_ANGSTROM       = 5.29177210903e-9 cm
//!   (e a₀)² = 6.460475e-36 esu² cm²  ⇒  R[10⁻⁴⁰ cgs] = R[a.u.] × 64604.7
//! ```
//!
//! ([`ROTATORY_AU_TO_CGS_1E40`], computed from those two constants rather than
//! typed in.) The 471.44 quoted throughout the ECD literature is the SAME
//! physical conversion in the c-FREE atomic convention `R̃ := Im(⟨0|r̂|n⟩ ·
//! ⟨n|(−L̂/2)|0⟩)`, whose magnetic unit is `eħ/(m_e c) = 2μ_B`; `R̃ = c·R`, and
//! `471.443 × c = 64604.7`. The two conventions differ by a factor `c` in the
//! a.u. column and agree exactly in the cgs column, which is why the cgs
//! number is the one to compare against other programs.
//!
//! # What is refused, by name
//!
//! - **Periodic input** to the moment layer: [`crate::error::GxtbError::InvalidInput`].
//!   It contracts `r` and `(r − O) × p` about one origin, and a crystal has
//!   none. [`td_ecd_giao_with_options`] serves a periodic insulator.
//! - **Triplet excitations**: `R_n ≡ 0` by SPIN selection, not by deferral —
//!   `r̂` and `L̂` are spin-free, so `⟨0|r̂|³n⟩ = ⟨0|L̂|³n⟩ = 0`. It is reported
//!   as a message, and the zeros are the correct answer.
//!
//! Open-shell (UHF-TDA) references ARE supported: the spin-orbital amplitudes
//! make it a straight generalization (drop the `√2`, sum the α and β blocks
//! with their own propagators), so refusing it would have been a deferral of
//! something already derived.
//!
//! # Honesty note (track-wide, see [`crate::magnetic`])
//!
//! g-xTB is parameterized for ground-state properties and the TD layer is its
//! exact adiabatic linear response, not a spectroscopy-calibrated method. The
//! SIGNS and the SHAPE of an ECD spectrum computed here are the model's honest
//! answer; the absolute magnitudes are `[experimental]`. The length/velocity
//! ratio is reported per state precisely because it is the one internal number
//! that says how far the valence basis is from the completeness both gauges
//! assume.

use crate::calculator::{ElectronicState, GxtbCalculator};
use crate::error::{GxtbError, Result};
use crate::features::ReportLog;
use crate::hessian::cpscf::OccVirtResponsePropagator;
use crate::hessian::cpscf_uhf::UcphfSystem;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::magnetic::giao::{MomentOrigin, SPEED_OF_LIGHT_AU, angular_momentum_matrices};
use crate::matrix::Matrix;
use crate::molecule::{BOHR_PER_ANGSTROM, Molecule};
use crate::response::dipole::ao_velocity_matrices;
use crate::response::kernel::project_occ_virt;
use crate::response::tda::OvSpace;
use crate::response::{HARTREE_TO_EV, NM_PER_HARTREE, TdMethod, TdOptions, TdResult, TdSpin};

/// Elementary charge in electrostatic units (statcoulomb).
///
/// `e[esu] = e[C] × 10 · c[m/s] / 1` with the two EXACT SI definitions
/// `e = 1.602176634e-19 C` and `c = 299792458 m/s`; written as the product so
/// the chain is visible rather than copied from a table.
const ELEMENTARY_CHARGE_ESU: f64 = 1.602_176_634e-19 * 2.997_924_58e9;

/// Bohr radius in centimetres, from the crate's single length constant
/// [`BOHR_PER_ANGSTROM`] (1 Å = 1e-8 cm).
const BOHR_RADIUS_CM: f64 = 1.0e-8 / BOHR_PER_ANGSTROM;

/// `R[10⁻⁴⁰ esu² cm²] = R[a.u.] × ROTATORY_AU_TO_CGS_1E40`, derived in the
/// module docs: the atomic unit of this module's `R` is `(e a₀)²` because the
/// Gaussian magnetic moment `−L̂/2c` is measured in `e a₀` just like the
/// electric one.
///
/// Numerically `6.460475e-36 / 1e-40 = 64604.75`, which is the literature's
/// `471.443 × c` — see the module docs for why the c-free convention quotes
/// the smaller number for the same physical quantity.
pub const ROTATORY_AU_TO_CGS_1E40: f64 =
    (ELEMENTARY_CHARGE_ESU * BOHR_RADIUS_CM) * (ELEMENTARY_CHARGE_ESU * BOHR_RADIUS_CM) / 1.0e-40;

/// Caller-visible options for an ECD calculation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EcdOptions {
    /// The single GLOBAL gauge origin `O` (bohr) that `L̂ = (r − O) × p̂` is
    /// referred to. The default is the coordinate origin, which is also where
    /// [`crate::response::dipole::ao_dipole_matrices`] puts the position
    /// operator, so the two moments share one reference point.
    ///
    /// `R^velocity` does not depend on this at all (module docs); `R^length`
    /// does, by `+(1/2c) d·(e × w)` for a shift `e`, and the difference is a
    /// measure of the basis incompleteness rather than a choice to be tuned.
    pub origin: [f64; 3],
}

impl Default for EcdOptions {
    fn default() -> Self {
        Self {
            origin: [0.0, 0.0, 0.0],
        }
    }
}

/// One excited state's ECD data.
#[derive(Clone, Debug)]
pub struct EcdState {
    /// Vertical excitation energy `ω_n` (Eh) — copied from the TD state.
    pub omega: f64,
    /// `ω_n` in eV.
    pub omega_ev: f64,
    /// Excitation wavelength (nm).
    pub wavelength_nm: f64,
    /// Length-gauge rotatory strength `−(1/2c) d·ℓ`, ATOMIC UNITS.
    pub rotatory_length: f64,
    /// Velocity-gauge rotatory strength `+(1/2cω) w·ℓ`, ATOMIC UNITS.
    pub rotatory_velocity: f64,
    /// [`EcdState::rotatory_length`] in 10⁻⁴⁰ esu² cm² (the unit other
    /// programs print), via [`ROTATORY_AU_TO_CGS_1E40`].
    pub rotatory_length_cgs: f64,
    /// [`EcdState::rotatory_velocity`] in 10⁻⁴⁰ esu² cm².
    pub rotatory_velocity_cgs: f64,
    /// `⟨0|r̂|n⟩` (a.u., NO electron charge) — the crate's
    /// [`crate::response::TdState::transition_dipole`], reused verbatim.
    pub electric_dipole: [f64; 3],
    /// The IMAGINARY PART of `⟨n|m̂|0⟩`, i.e. `ℓ/(2c)` with
    /// `⟨n|m̂|0⟩ = i · magnetic_dipole` (a.u.). The magnetic transition moment
    /// of a real-orbital state is purely imaginary; storing the imaginary part
    /// under its own name is the alternative to storing a "real magnetic
    /// dipole" that would be off by a factor `i` in any downstream product.
    pub magnetic_dipole: [f64; 3],
    /// `w = √2 Σ_k q_k ⟨a|∂|i⟩` — the velocity-gauge transition moment
    /// (a.u.), related to the momentum one by `⟨0|p̂|n⟩ = +i w`. In a complete
    /// basis `w = −ω·electric_dipole`.
    pub velocity_dipole: [f64; 3],
    /// Length-gauge oscillator strength (copied from the TD state).
    pub oscillator_strength: f64,
    /// Velocity-gauge oscillator strength (copied from the TD state).
    pub oscillator_strength_velocity: f64,
    /// `R^velocity / R^length` when `|R^length|` is meaningfully above zero,
    /// `None` otherwise. `[experimental]`: the two gauges agree only in a
    /// complete basis, so this is a basis diagnostic, never a gate.
    pub gauge_ratio: Option<f64>,
}

/// The ECD spectrum of one TD calculation.
#[derive(Clone, Debug)]
pub struct EcdSpectrum {
    /// One entry per TD state, in the TD result's order (ascending `ω`).
    pub states: Vec<EcdState>,
    /// The gauge origin the angular momentum was referred to (bohr).
    pub origin: [f64; 3],
    /// TD method the amplitudes came from.
    pub method: TdMethod,
    /// Spin symmetry of the TD states (`Triplet` ⇒ every `R_n` is an exact
    /// spin-selection zero).
    pub spin: TdSpin,
    /// `true` when the reference was unrestricted (UHF-TDA).
    pub unrestricted: bool,
    /// design §2.2: the TD eigensolve's convergence verdict, propagated rather
    /// than dropped — an ECD spectrum of unconverged amplitudes is wrong in a
    /// way no ECD-level gate can see.
    pub converged: bool,
    /// The TD eigensolver's worst residual (the number behind `converged`).
    pub max_residual: f64,
    /// Dimension of the full occupied→virtual excitation space (both spin
    /// blocks for an open-shell reference).
    pub excitation_space_dim: usize,
    /// `states.len() == excitation_space_dim`: only then is
    /// [`EcdSpectrum::sum_rotatory_length`] the COMPLETE-manifold sum the
    /// Condon sum rule talks about.
    pub manifold_complete: bool,
    /// `Σ_n R_n^{length}` over the states in THIS result (a.u.). Meaningful as
    /// a sum rule only when [`EcdSpectrum::manifold_complete`]; a partial sum
    /// is just a partial sum.
    pub sum_rotatory_length: f64,
    /// `max_n |R_n^{length}|` (a.u.) — the scale every ECD residual should be
    /// read against.
    pub max_abs_rotatory_length: f64,
    /// Ordered diagnostics, printed verbatim by the CLI.
    pub messages: Vec<String>,
    /// The subset of [`EcdSpectrum::messages`] that crossed a threshold.
    pub warnings: Vec<String>,
}

/// Run an SCF, solve the TD problem, and compute the ECD rotatory strengths.
/// Mirrors [`crate::response::excitations`].
pub fn td_ecd(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    td: &TdOptions,
    ecd: &EcdOptions,
) -> Result<(TdResult, EcdSpectrum)> {
    // Refused BEFORE the SCF: a periodic run would spend a k-point SCF only to
    // be told the position operator is ill-defined.
    if molecule.cell().is_some() {
        return Err(periodic_refusal());
    }
    let mut options = crate::nn::path::fitted(scf_options, molecule)?;
    options.include_derivative_buffers = false;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    td_ecd_from_state(&mut generated, &options, td, ecd)
}

/// ECD rotatory strengths from an already-converged SCF state: solves the TD
/// problem with [`crate::response::excitations_from_state`] and hands its
/// result to [`rotatory_strengths`].
pub fn td_ecd_from_state(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    td: &TdOptions,
    ecd: &EcdOptions,
) -> Result<(TdResult, EcdSpectrum)> {
    if generated.scc_potential.molecule.cell().is_some() {
        return Err(periodic_refusal());
    }
    let td_result = crate::response::excitations_from_state(generated, scf_options, td)?;
    let spectrum = rotatory_strengths(generated, &td_result, td.tolerance, ecd)?;
    Ok((td_result, spectrum))
}

/// One pole of the London-basis length-gauge ECD spectrum.
#[derive(Clone, Debug)]
pub struct GiaoEcdState {
    /// Vertical excitation energy in hartree.
    pub omega: f64,
    pub omega_ev: f64,
    pub oscillator_strength: f64,
    /// Electric transition position in bohr.
    pub electric_dipole: [f64; 3],
    /// Magnetic vertex including the time-dependent London basis connection.
    /// Its scalar product with the electric transition position is the
    /// rotatory strength. Individual vector components depend on the origin.
    pub magnetic_vertex: [f64; 3],
    /// Length-gauge rotatory strength in (e bohr)^2.
    pub rotatory_length_giao: f64,
    /// Rotatory strength in 10^-40 esu^2 cm^2.
    pub rotatory_length_giao_cgs: f64,
    /// Coefficient of the negative energy derivative of the line shape, in
    /// (e bohr)^2 hartree. A crystal has it where a wave vector splits a
    /// degenerate level to first order; it is zero in a molecule.
    pub rotatory_derivative: f64,
}

impl GiaoEcdState {
    pub(in crate::magnetic) fn new(omega: f64, electric_dipole: [f64; 3], magnetic_vertex: [f64; 3]) -> Self {
        let rotatory = dot(&electric_dipole, &magnetic_vertex);
        Self {
            omega,
            omega_ev: omega * HARTREE_TO_EV,
            oscillator_strength: (2.0 / 3.0) * omega * dot(&electric_dipole, &electric_dipole),
            electric_dipole,
            magnetic_vertex,
            rotatory_length_giao: rotatory,
            rotatory_length_giao_cgs: rotatory * ROTATORY_AU_TO_CGS_1E40,
            rotatory_derivative: 0.0,
        }
    }
}

/// Length-gauge London ECD with the residual of the original pole equations.
#[derive(Clone, Debug)]
pub struct GiaoEcdSpectrum {
    /// The restricted singlet or triplet, or the collinear spin-conserving
    /// excitation sector.
    pub reference: &'static str,
    /// The variational RPA or its Tamm-Dancoff part.
    pub method: TdMethod,
    /// The phase model of the Gaussian magnetic perturbation.
    pub phase_model: &'static str,
    pub states: Vec<GiaoEcdState>,
    pub converged: bool,
    pub max_residual: f64,
    pub excitation_space_dim: usize,
    pub warnings: Vec<String>,
}

pub(crate) fn validate_giao_request(molecule: &Molecule, td: &TdOptions) -> Result<()> {
    if td.n_states == 0 || !td.tolerance.is_finite() || td.tolerance <= 0.0 {
        return Err(GxtbError::InvalidInput(
            "London-orbital ECD needs a positive state count and a positive finite tolerance"
                .into(),
        ));
    }
    if td.spin == TdSpin::Triplet && molecule.spin_multiplicity() > 1 {
        return Err(unrestricted_triplet_refusal());
    }
    Ok(())
}

fn unrestricted_triplet_refusal() -> GxtbError {
    GxtbError::InvalidInput(
        "London-orbital ECD: spin selection applies to closed-shell references; an unrestricted \
         reference returns spin-conserving excitations (leave spin at the singlet default)"
            .into(),
    )
}

/// Every matrix of a crystal is written in the bonds of orbital pairs, which
/// only the pair-midpoint phase allows.
pub(crate) fn validate_giao_phase(
    molecule: &Molecule,
    phase: crate::magnetic::field::LondonPhaseModel,
) -> Result<()> {
    if molecule.cell().is_some() && phase != crate::magnetic::field::LondonPhaseModel::PairMidpoint
    {
        return Err(GxtbError::InvalidInput(
            "London-orbital ECD of a crystal uses the pair-midpoint phase; the full-operator \
             phase is a molecular model"
                .into(),
        ));
    }
    Ok(())
}

fn validate_giao_options(options: &GeneratedScfOptions) -> Result<()> {
    if options.magnetic_field.is_some() || options.scf.dc.is_some() {
        return Err(GxtbError::InvalidInput(
            "London-orbital ECD needs global molecular orbitals at zero magnetic field".into(),
        ));
    }
    Ok(())
}

/// Solve the pair-midpoint London ECD with standard parameters.
pub fn td_ecd_giao(molecule: &Molecule, td: &TdOptions) -> Result<GiaoEcdSpectrum> {
    validate_giao_request(molecule, td)?;
    let calculator =
        GxtbCalculator::new(crate::parameters::ParameterSource::resolve(None)?.load()?);
    td_ecd_giao_with_options(&calculator, molecule, &GeneratedScfOptions::default(), td)
}

/// Solve the London ECD with explicit SCF settings. A periodic insulator gives
/// its vertical excitations on the SCF mesh, per primitive cell.
pub fn td_ecd_giao_with_options(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    td: &TdOptions,
) -> Result<GiaoEcdSpectrum> {
    td_ecd_giao_with_phase(
        calculator,
        molecule,
        scf,
        td,
        crate::magnetic::field::LondonPhaseModel::PairMidpoint,
    )
}

/// Select the mixer for the unrestricted molecular London ECD reference.
pub(crate) fn apply_london_ecd_reference_mixer(
    molecule: &Molecule,
    options: &mut GeneratedScfOptions,
) {
    if molecule.spin_multiplicity() > 1 || options.force_unrestricted {
        options
            .scf
            .mixer
            .get_or_insert(crate::accel::MixerKind::Cdiis);
    }
}

/// Solve length-gauge ECD with the requested London phase model.
pub fn td_ecd_giao_with_phase(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    td: &TdOptions,
    phase: crate::magnetic::field::LondonPhaseModel,
) -> Result<GiaoEcdSpectrum> {
    validate_giao_request(molecule, td)?;
    validate_giao_phase(molecule, phase)?;
    validate_giao_options(scf)?;
    let mut options = scf.clone();
    options.include_derivative_buffers = false;
    apply_london_ecd_reference_mixer(molecule, &mut options);
    let mut state = calculator.generate_scf_state(molecule, options)?;
    td_ecd_giao_from_state_with_phase(&mut state, td, phase)
}

/// London ECD on an existing restricted or collinear SCF reference.
pub fn td_ecd_giao_from_state(
    state: &mut GeneratedScfState,
    td: &TdOptions,
) -> Result<GiaoEcdSpectrum> {
    td_ecd_giao_from_state_with_phase(
        state,
        td,
        crate::magnetic::field::LondonPhaseModel::PairMidpoint,
    )
}

/// Resolve the requested London representation using an existing state.
pub fn td_ecd_giao_from_state_with_phase(
    state: &mut GeneratedScfState,
    td: &TdOptions,
    phase: crate::magnetic::field::LondonPhaseModel,
) -> Result<GiaoEcdSpectrum> {
    validate_giao_request(&state.scc_potential.molecule, td)?;
    validate_giao_phase(&state.scc_potential.molecule, phase)?;
    validate_giao_options(&state.scc_options)?;
    crate::calculator::require_converged_probe(state, "London-orbital ECD")?;
    if state.unrestricted_scf.is_some() && td.spin == TdSpin::Triplet {
        return Err(unrestricted_triplet_refusal());
    }
    if state.unrestricted_scf.is_none()
        && state
            .electronic_state
            .electron_count
            .is_none_or(|electrons| !electrons.is_multiple_of(2))
    {
        return Err(GxtbError::InvalidInput(
            "London-orbital ECD requires paired electrons in a restricted reference".into(),
        ));
    }
    if state.scc_potential.molecule.cell().is_some() {
        return crate::magnetic::periodic::cell_rotatory_strengths(state, td);
    }
    london_rpa::spectrum(state, td, phase)
}

/// The moment layer: rotatory strengths of an ALREADY SOLVED [`TdResult`] on
/// the same converged state it was solved from.
///
/// `td_tolerance` is the residual threshold the TD solve was asked for; it is
/// what turns [`TdResult::max_residual`] into the propagated
/// [`EcdSpectrum::converged`] verdict (design §2.2).
pub fn rotatory_strengths(
    generated: &GeneratedScfState,
    td: &TdResult,
    td_tolerance: f64,
    options: &EcdOptions,
) -> Result<EcdSpectrum> {
    if generated.scc_potential.molecule.cell().is_some() {
        return Err(periodic_refusal());
    }
    let potential = &generated.scc_potential;
    let state = &generated.electronic_state;
    let angular = angular_momentum_matrices(potential, MomentOrigin::Global(options.origin))?;
    let velocity = ao_velocity_matrices(potential)?;

    let contractions = if td.unrestricted {
        unrestricted_contractions(state, &velocity, &angular)?
    } else {
        restricted_contractions(state, &velocity, &angular)?
    };

    spectrum_from_contractions(td, td_tolerance, options, &contractions)
}

fn validate_moment_layout(td: &TdResult, dimension: usize) -> Result<()> {
    for (index, state) in td.states.iter().enumerate() {
        for actual in [state.amplitudes.len(), state.velocity_amplitudes.len()] {
            if actual != dimension {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("ECD transition amplitudes for root {}", index + 1),
                    expected: format!("{dimension} occupied–virtual entries"),
                    actual: format!("{actual} entries"),
                });
            }
        }
    }
    Ok(())
}

fn spectrum_from_contractions(
    td: &TdResult,
    td_tolerance: f64,
    options: &EcdOptions,
    contractions: &Contractions,
) -> Result<EcdSpectrum> {
    validate_moment_layout(td, contractions.dim)?;
    let mut log = ReportLog::new();
    log.say(format!(
        "ecd: gauge origin O = ({:.6}, {:.6}, {:.6}) bohr; R in a.u. (m = -L/2c) and in \
         10^-40 esu^2 cm^2 (factor {:.4})",
        options.origin[0], options.origin[1], options.origin[2], ROTATORY_AU_TO_CGS_1E40
    ));
    log.say(
        "ecd: [experimental] g-xTB is ground-state parameterized and carries no \
         gauge-including AOs; the SIGNS and the shape are its honest linear response, the \
         absolute magnitudes are not calibrated"
            .to_string(),
    );

    let spin_allowed = td.spin == TdSpin::Singlet;
    if !spin_allowed {
        log.say(
            "ecd: triplet excitations — r and L are spin-free operators, so every rotatory \
             strength is an exact SPIN-SELECTION zero (not a deferral)"
                .to_string(),
        );
    }

    let mut states = Vec::with_capacity(td.states.len());
    for td_state in &td.states {
        let mut w = [0.0; 3];
        let mut l = [0.0; 3];
        if spin_allowed {
            for axis in 0..3 {
                let mut acc_v = 0.0;
                let mut acc_l = 0.0;
                for (k, amplitude) in td_state.velocity_amplitudes.iter().enumerate() {
                    acc_v += amplitude * contractions.velocity[axis][k];
                    acc_l += amplitude * contractions.angular[axis][k];
                }
                w[axis] = contractions.scale * acc_v;
                l[axis] = contractions.scale * acc_l;
            }
        }
        // The crate's transition_dipole is REUSED, never recomputed.
        let d = td_state.transition_dipole;
        let inverse_two_c = 0.5 / SPEED_OF_LIGHT_AU;
        let rotatory_length = -inverse_two_c * dot(&d, &l);
        let rotatory_velocity = if td_state.omega > 0.0 {
            inverse_two_c * dot(&w, &l) / td_state.omega
        } else {
            0.0
        };
        states.push(EcdState {
            omega: td_state.omega,
            omega_ev: td_state.omega * HARTREE_TO_EV,
            wavelength_nm: if td_state.omega > 0.0 {
                NM_PER_HARTREE / td_state.omega
            } else {
                f64::INFINITY
            },
            rotatory_length,
            rotatory_velocity,
            rotatory_length_cgs: rotatory_length * ROTATORY_AU_TO_CGS_1E40,
            rotatory_velocity_cgs: rotatory_velocity * ROTATORY_AU_TO_CGS_1E40,
            electric_dipole: d,
            magnetic_dipole: [
                inverse_two_c * l[0],
                inverse_two_c * l[1],
                inverse_two_c * l[2],
            ],
            velocity_dipole: w,
            oscillator_strength: td_state.oscillator_strength,
            oscillator_strength_velocity: td_state.oscillator_strength_velocity,
            gauge_ratio: None,
        });
    }

    let sum_rotatory_length: f64 = states.iter().map(|s| s.rotatory_length).sum();
    let max_abs_rotatory_length = states
        .iter()
        .fold(0.0f64, |acc, s| acc.max(s.rotatory_length.abs()));
    // The gauge ratio is a diagnostic, so its denominator is floored against
    // the SPECTRUM's scale rather than against zero: a state whose length-gauge
    // R is six decades under the strongest one is a numerical zero, and a ratio
    // built on it would be noise printed as a number.
    let ratio_floor = 1.0e-6 * max_abs_rotatory_length;
    for state in states.iter_mut() {
        if state.rotatory_length.abs() > ratio_floor && ratio_floor > 0.0 {
            state.gauge_ratio = Some(state.rotatory_velocity / state.rotatory_length);
        }
    }
    let manifold_complete = states.len() == contractions.dim;
    if manifold_complete {
        log.say(format!(
            "ecd: COMPLETE TDA/RPA manifold ({} states = n_occ*n_virt); sum_n R_n(length) = \
             {:+.6e} a.u. against max|R_n| = {:.6e} a.u.",
            contractions.dim, sum_rotatory_length, max_abs_rotatory_length
        ));
    } else {
        log.say(format!(
            "ecd: {} of {} states — the Condon sum rule sum_n R_n = 0 needs the COMPLETE \
             manifold, so the reported sum ({:+.6e} a.u.) is a partial sum, not a residual",
            states.len(),
            contractions.dim,
            sum_rotatory_length
        ));
    }
    let converged = td.max_residual <= td_tolerance;
    if !converged {
        log.warn(format!(
            "WARNING [ecd]: the TD eigensolve did not reach its tolerance (residual {:.3e} > \
             {:.3e}); the rotatory strengths below are built on UNCONVERGED amplitudes",
            td.max_residual, td_tolerance
        ));
    }
    let (messages, warnings) = log.into_parts();
    Ok(EcdSpectrum {
        states,
        origin: options.origin,
        method: td.method,
        spin: td.spin,
        unrestricted: td.unrestricted,
        converged,
        max_residual: td.max_residual,
        excitation_space_dim: contractions.dim,
        manifold_complete,
        sum_rotatory_length,
        max_abs_rotatory_length,
        messages,
        warnings,
    })
}

mod london_rpa;
pub(in crate::magnetic) use london_rpa::triplet_roots;

/// The original single-kernel London ECD prototype and its covariance tests.
#[cfg(test)]
pub(crate) mod london {
    use super::*;
    use crate::magnetic::field::{LondonPhase, LondonPhaseModel};
    use crate::magnetic::giao::MagneticModel;
    use crate::magnetic::susceptibility::{ReferenceDensities, magnetic_property_gradient};

    /// The London-orbital property-gradient contraction vectors, in the flat
    /// amplitude layout (`α` block then `β` block for an open shell).
    pub(crate) struct GiaoContractions {
        /// `√2` closed shell, `1` per spin orbital.
        pub(crate) scale: f64,
        /// Flat-space dimension.
        pub(crate) dim: usize,
        /// `gradient[axis][k] = G_{ai,axis}` of theory (22.1), WITHOUT the
        /// metric-density exchange image (the reading whose sector operator is
        /// the crate's RPA `A − B = Δε`).
        pub(crate) gradient: [Vec<f64>; 3],
        /// `dipole[axis][k] = (Cᵀ D^M_axis C)_{ai}` with `D^M_μν = S_μν (R_ν)_axis`
        /// — the London-consistent (ket-centre Mulliken) position
        /// representation of theory (22.2d).
        pub(crate) dipole: [Vec<f64>; 3],
    }

    /// One state's London moments: `(R^{len,GIAO}, ℓ^{GIAO}, d^M)`.
    pub(crate) struct LondonState {
        pub(crate) rotatory: f64,
        pub(crate) angular: [f64; 3],
        pub(crate) dipole: [f64; 3],
    }

    /// `D^M_γ,μν = S_μν (R_ν)_γ` — the ket-centre Mulliken position matrices,
    /// from the SAME AO centres and overlap the London phase table uses.
    /// Ket-centre, because the gauge rotation of the orbitals under a rigid
    /// translation is `U^g = −iCᵀSφ̂C` (theory (22.2a)): the diagonal gauge
    /// multiplies the AO on the ket side of `S`, so the residue contracts
    /// `(CᵀSφ̂C)_{ai}`. The symmetrized midpoint form differs by the
    /// antisymmetric part of `φ̃` and was measured to leave 4.4e-2 behind.
    pub(crate) fn london_dipole_matrices(
        potential: &crate::integrals::GeneratedSccPotential,
    ) -> Result<[Matrix; 3]> {
        let centers =
            LondonPhase::new(potential, [0.0; 3], LondonPhaseModel::PairMidpoint)?.ao_center;
        let overlap = &potential.overlap;
        let n = overlap.nrows();
        let mut out: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(n, n));
        for mu in 0..n {
            for nu in 0..n {
                let s = overlap[(mu, nu)];
                for axis in 0..3 {
                    out[axis][(mu, nu)] = centers[nu][axis] * s;
                }
            }
        }
        Ok(out)
    }

    /// The `(a, i)` block of `−2c·[Cᵀ F C − ε_i Cᵀ Σ C]` for one channel and axis.
    pub(crate) fn giao_ov_block(
        propagator: &OccVirtResponsePropagator,
        fock_ao: &Matrix,
        sigma_ao: &Matrix,
    ) -> Result<Matrix> {
        let fock_ov = project_occ_virt(propagator, fock_ao)?;
        let sigma_ov = project_occ_virt(propagator, sigma_ao)?;
        let scale = -2.0 * SPEED_OF_LIGHT_AU;
        let norb = propagator.num_orbitals();
        let mut out = Matrix::zeros(norb, norb);
        for &i in propagator.occupied() {
            let eps_i = propagator.orbital_energies[i];
            for &a in propagator.virtuals() {
                out[(a, i)] = scale * (fock_ov[(a, i)] - eps_i * sigma_ov[(a, i)]);
            }
        }
        Ok(out)
    }

    pub(crate) fn giao_contractions_restricted(
        generated: &GeneratedScfState,
        scf_options: &GeneratedScfOptions,
        model: MagneticModel,
    ) -> Result<GiaoContractions> {
        let state = &generated.electronic_state;
        let fock = state
            .fock
            .as_ref()
            .ok_or_else(|| missing("converged Fock"))?;
        let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
        let density = state
            .density
            .as_ref()
            .ok_or_else(|| missing("converged density"))?;
        let electrons = state
            .electron_count
            .ok_or_else(|| missing("electron count"))?;
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electrons)?;
        let space = OvSpace::from_propagator(&propagator);
        let gradient = magnetic_property_gradient(
            generated,
            scf_options,
            model,
            &ReferenceDensities::Restricted(density),
            &[&propagator],
            false,
        )?;
        let dipole = london_dipole_matrices(&generated.scc_potential)?;
        let mut out = GiaoContractions {
            scale: std::f64::consts::SQRT_2,
            dim: space.dim(),
            gradient: std::array::from_fn(|_| Vec::new()),
            dipole: std::array::from_fn(|_| Vec::new()),
        };
        for axis in 0..3 {
            let block = giao_ov_block(&propagator, &gradient.fock[0][axis], &gradient.sigma[axis])?;
            out.gradient[axis] = space.flatten(&block);
            out.dipole[axis] = space.flatten(&project_occ_virt(&propagator, &dipole[axis])?);
        }
        Ok(out)
    }

    pub(crate) fn giao_contractions_unrestricted(
        generated: &GeneratedScfState,
        scf_options: &GeneratedScfOptions,
        model: MagneticModel,
    ) -> Result<GiaoContractions> {
        let state = &generated.electronic_state;
        let alpha_fock = state
            .alpha_fock
            .as_ref()
            .ok_or_else(|| missing("alpha Fock"))?;
        let beta_fock = state
            .beta_fock
            .as_ref()
            .ok_or_else(|| missing("beta Fock"))?;
        let alpha_density = state
            .alpha_density
            .as_ref()
            .ok_or_else(|| missing("alpha density"))?;
        let beta_density = state
            .beta_density
            .as_ref()
            .ok_or_else(|| missing("beta density"))?;
        let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
        let na = state
            .alpha_electron_count
            .ok_or_else(|| missing("alpha electron count"))?;
        let nb = state
            .beta_electron_count
            .ok_or_else(|| missing("beta electron count"))?;
        let system = UcphfSystem::from_converged(alpha_fock, beta_fock, overlap, na, nb)?;
        let alpha_space = OvSpace::from_propagator(&system.alpha);
        let beta_space = OvSpace::from_propagator(&system.beta);
        let gradient = magnetic_property_gradient(
            generated,
            scf_options,
            model,
            &ReferenceDensities::Unrestricted {
                alpha: alpha_density,
                beta: beta_density,
            },
            &[&system.alpha, &system.beta],
            false,
        )?;
        let dipole = london_dipole_matrices(&generated.scc_potential)?;
        let mut out = GiaoContractions {
            scale: 1.0,
            dim: alpha_space.dim() + beta_space.dim(),
            gradient: std::array::from_fn(|_| Vec::new()),
            dipole: std::array::from_fn(|_| Vec::new()),
        };
        for axis in 0..3 {
            let mut flat = alpha_space.flatten(&giao_ov_block(
                &system.alpha,
                &gradient.fock[0][axis],
                &gradient.sigma[axis],
            )?);
            flat.extend(beta_space.flatten(&giao_ov_block(
                &system.beta,
                &gradient.fock[1][axis],
                &gradient.sigma[axis],
            )?));
            out.gradient[axis] = flat;
            let mut flat_d = alpha_space.flatten(&project_occ_virt(&system.alpha, &dipole[axis])?);
            flat_d.extend(beta_space.flatten(&project_occ_virt(&system.beta, &dipole[axis])?));
            out.dipole[axis] = flat_d;
        }
        Ok(out)
    }

    /// `R^{len,GIAO}_n = −(1/2c)·d^M_n·ℓ^{GIAO}_n` per state (theory (22.2)),
    /// on an already solved [`TdResult`].
    pub(crate) fn london_rotatory_strengths(
        generated: &GeneratedScfState,
        scf_options: &GeneratedScfOptions,
        td: &TdResult,
    ) -> Result<Vec<LondonState>> {
        let giao = if td.unrestricted {
            giao_contractions_unrestricted(
                generated,
                scf_options,
                MagneticModel::LondonPhasePlusTmag,
            )?
        } else {
            giao_contractions_restricted(
                generated,
                scf_options,
                MagneticModel::LondonPhasePlusTmag,
            )?
        };
        validate_moment_layout(td, giao.dim)?;
        let spin_allowed = td.spin == TdSpin::Singlet;
        let inverse_two_c = 0.5 / SPEED_OF_LIGHT_AU;
        let mut out = Vec::with_capacity(td.states.len());
        for td_state in &td.states {
            let amplitudes = &td_state.velocity_amplitudes;
            let mut l = [0.0; 3];
            let mut d_london = [0.0; 3];
            if spin_allowed {
                for axis in 0..3 {
                    let mut acc = 0.0;
                    let mut acc_d = 0.0;
                    for (k, amplitude) in amplitudes.iter().enumerate() {
                        acc += amplitude * giao.gradient[axis][k];
                    }
                    for (k, amplitude) in td_state.amplitudes.iter().enumerate() {
                        acc_d += amplitude * giao.dipole[axis][k];
                    }
                    l[axis] = giao.scale * acc;
                    d_london[axis] = giao.scale * acc_d;
                }
            }
            out.push(LondonState {
                rotatory: -inverse_two_c * dot(&d_london, &l),
                angular: l,
                dipole: d_london,
            });
        }
        Ok(out)
    }
}

/// The occupied→virtual contraction vectors an ECD state needs, in the flat
/// amplitude layout of the `TdResult` they will be contracted with.
struct Contractions {
    /// `√2` for a spin-adapted closed-shell state, `1` for the spin-orbital
    /// (UHF-TDA) amplitudes.
    scale: f64,
    /// Flat-space dimension (`n_occ·n_virt`, α block then β block).
    dim: usize,
    /// `v_ov[axis][k] = ⟨a|∂_axis|i⟩`.
    velocity: [Vec<f64>; 3],
    /// `angular[axis][k] = (CᵀM_axis C)_{ai}`.
    angular: [Vec<f64>; 3],
}

fn restricted_contractions(
    state: &ElectronicState,
    velocity: &[Matrix; 3],
    angular: &[Matrix; 3],
) -> Result<Contractions> {
    let fock = state
        .fock
        .as_ref()
        .ok_or_else(|| missing("converged Fock"))?;
    let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let electrons = state
        .electron_count
        .ok_or_else(|| missing("electron count"))?;
    if electrons % 2 != 0 {
        return Err(GxtbError::InvalidInput(
            "ecd: odd electron count on the restricted path".to_string(),
        ));
    }
    let propagator =
        OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electrons)?;
    let space = OvSpace::from_propagator(&propagator);
    let mut out = Contractions {
        scale: std::f64::consts::SQRT_2,
        dim: space.dim(),
        velocity: std::array::from_fn(|_| Vec::new()),
        angular: std::array::from_fn(|_| Vec::new()),
    };
    for axis in 0..3 {
        out.velocity[axis] = space.flatten(&project_occ_virt(&propagator, &velocity[axis])?);
        out.angular[axis] = space.flatten(&project_occ_virt(&propagator, &angular[axis])?);
    }
    // No dipole projection here on purpose: the electric transition moment is
    // TdState::transition_dipole, REUSED rather than rebuilt.
    Ok(out)
}

fn unrestricted_contractions(
    state: &ElectronicState,
    velocity: &[Matrix; 3],
    angular: &[Matrix; 3],
) -> Result<Contractions> {
    let alpha_fock = state
        .alpha_fock
        .as_ref()
        .ok_or_else(|| missing("alpha Fock"))?;
    let beta_fock = state
        .beta_fock
        .as_ref()
        .ok_or_else(|| missing("beta Fock"))?;
    let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let na = state
        .alpha_electron_count
        .ok_or_else(|| missing("alpha electron count"))?;
    let nb = state
        .beta_electron_count
        .ok_or_else(|| missing("beta electron count"))?;
    let system = UcphfSystem::from_converged(alpha_fock, beta_fock, overlap, na, nb)?;
    let alpha_space = OvSpace::from_propagator(&system.alpha);
    let beta_space = OvSpace::from_propagator(&system.beta);
    let mut out = Contractions {
        scale: 1.0,
        dim: alpha_space.dim() + beta_space.dim(),
        velocity: std::array::from_fn(|_| Vec::new()),
        angular: std::array::from_fn(|_| Vec::new()),
    };
    for axis in 0..3 {
        let mut v = alpha_space.flatten(&project_occ_virt(&system.alpha, &velocity[axis])?);
        v.extend(beta_space.flatten(&project_occ_virt(&system.beta, &velocity[axis])?));
        let mut l = alpha_space.flatten(&project_occ_virt(&system.alpha, &angular[axis])?);
        l.extend(beta_space.flatten(&project_occ_virt(&system.beta, &angular[axis])?));
        out.velocity[axis] = v;
        out.angular[axis] = l;
    }
    Ok(out)
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("ecd requires the {what} on the converged state"))
}

/// The moment layer needs `r` and `(r − O) × p` of a finite system. The CLI
/// fronts this refusal beside its other periodic checks.
pub(crate) fn periodic_refusal() -> GxtbError {
    GxtbError::InvalidInput(
        "these ECD rotatory strengths contract the position and the angular momentum about one \
         origin, which a crystal does not have; use the London ECD (td_ecd_giao, --td-ecd-giao)"
            .into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::response::dipole::ao_dipole_matrices;
    use crate::response::excitations_from_state;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// H2O2 at a 90 degree HOOH dihedral (bohr): O-O = 1.475 A along z, O-H =
    /// 0.95 A at an O-O-H angle of 100 degrees — the smallest chiral closed
    /// shell (C2), and the SAME geometry `tests/td_ecd.rs` gates on.
    pub(super) fn hydrogen_peroxide_90() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 1.393_673],
                },
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -1.393_673],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.767_968, 0.0, 1.705_407],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.767_968, -1.705_407],
                },
            ],
            0,
        )
        .expect("H2O2 geometry")
    }

    fn scf_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options
    }

    /// The cgs conversion, re-derived from the two SI definitions rather than
    /// trusted: the module's factor must be the literature `471.443 × c`.
    fn td_moment_fixture(method: TdMethod, dipoles: [[f64; 3]; 2]) -> TdResult {
        TdResult {
            method,
            unrestricted: false,
            spin: TdSpin::Singlet,
            states: (0..2)
                .map(|root| crate::response::TdState {
                    omega: 0.5,
                    transition_dipole: dipoles[root],
                    oscillator_strength: 0.0,
                    oscillator_strength_velocity: 0.0,
                    dominant: vec![],
                    amplitudes: (0..3).map(|i| if i == root { 1.0 } else { 0.0 }).collect(),
                    velocity_amplitudes: (0..3)
                        .map(|i| if i == root { 1.0 } else { 0.0 })
                        .collect(),
                })
                .collect(),
            iterations: 0,
            max_residual: 0.0,
            matvec_count: 0,
            n_occupied: 1,
            n_virtual: 3,
            n_occupied_beta: None,
            n_virtual_beta: None,
        }
    }

    fn moment_contractions_fixture() -> Contractions {
        Contractions {
            scale: 1.0,
            dim: 3,
            angular: [
                vec![1.0, 0.0, 0.2],
                vec![0.0, 1.0, -0.1],
                vec![1.0, 1.0, 0.3],
            ],
            velocity: [
                vec![0.2, 0.1, 0.3],
                vec![-0.1, 0.3, -0.2],
                vec![0.4, -0.2, 0.1],
            ],
        }
    }

    #[test]
    fn each_ecd_root_must_match_the_transition_space_before_contraction() {
        let contractions = moment_contractions_fixture();
        for method in [TdMethod::Tda, TdMethod::Rpa] {
            let valid = td_moment_fixture(method, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
            let result =
                spectrum_from_contractions(&valid, 1e-9, &EcdOptions::default(), &contractions)
                    .unwrap();
            assert_eq!(result.states.len(), 2);
            assert!(
                result
                    .states
                    .iter()
                    .all(|state| state.rotatory_length != 0.0)
            );
            for root in 0..2 {
                for length in [2, 4] {
                    let mut bad = valid.clone();
                    bad.states[root].amplitudes.resize(length, 0.25);
                    let error = spectrum_from_contractions(
                        &bad,
                        1e-9,
                        &EcdOptions::default(),
                        &contractions,
                    )
                    .unwrap_err();
                    let GxtbError::DimensionMismatch {
                        context,
                        expected,
                        actual,
                    } = error
                    else {
                        panic!("unexpected error {error}");
                    };
                    assert!(context.ends_with(&format!("root {}", root + 1)));
                    assert!(
                        expected.starts_with("3 ") && actual.starts_with(&format!("{length} "))
                    );
                }
            }
        }
    }

    #[test]
    fn the_sum_of_degenerate_ecd_strengths_is_a_cluster_invariant() {
        let contractions = moment_contractions_fixture();
        let dipoles = [[1.0, 0.5, -0.25], [0.25, -0.5, 1.0]];
        let mut moved = 0.0_f64;
        let mut length_error = 0.0_f64;
        let mut velocity_error = 0.0_f64;
        let baseline = td_moment_fixture(TdMethod::Tda, dipoles);
        for rotation in [
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.6, -0.8], [0.8, 0.6]],
            [[0.0, -1.0], [1.0, 0.0]],
        ] {
            let mut td = baseline.clone();
            for (root, weights) in rotation.into_iter().enumerate() {
                let component = |i: usize| weights[0] * dipoles[0][i] + weights[1] * dipoles[1][i];
                td.states[root].transition_dipole = std::array::from_fn(component);
                td.states[root].amplitudes = vec![weights[0], weights[1], 0.0];
                td.states[root].velocity_amplitudes = td.states[root].amplitudes.clone();
            }
            let result =
                spectrum_from_contractions(&td, 1e-9, &EcdOptions::default(), &contractions)
                    .unwrap();
            assert!(!result.manifold_complete && result.excitation_space_dim == 3);
            let sum_velocity = result
                .states
                .iter()
                .map(|s| s.rotatory_velocity)
                .sum::<f64>();
            let alpha = 0.0072973525643;
            length_error = length_error.max((result.sum_rotatory_length + 0.625 * alpha).abs());
            velocity_error = velocity_error.max((sum_velocity - 0.7 * alpha).abs());
            moved = moved.max((result.states[0].rotatory_length + 0.375 * alpha).abs());
        }
        assert!(length_error < 1.0e-14 && velocity_error < 1.0e-14 && moved > 1.0e-4);
        println!(
            "ECD cluster length {length_error:.3e}, velocity {velocity_error:.3e}, individual change {moved:.3e} a.u."
        );
    }

    #[test]
    fn cgs_conversion_matches_the_c_free_literature_factor() {
        let c_free = ROTATORY_AU_TO_CGS_1E40 / SPEED_OF_LIGHT_AU;
        assert!(
            (c_free - 471.443).abs() < 1.0e-2,
            "c-free factor {c_free} should be the literature 471.443"
        );
        assert!(
            (ROTATORY_AU_TO_CGS_1E40 - 64_604.7).abs() < 1.0,
            "factor {ROTATORY_AU_TO_CGS_1E40}"
        );
    }

    /// Gate (a), the EXACT half: over the complete TDA manifold the amplitudes
    /// are an orthonormal basis of the ov space, so
    ///
    /// ```text
    ///   sum_n R_n^length = -(1/2c) sum_alpha sum_n d_n,alpha l_n,alpha
    ///                    = -(1/2c) * 2 * sum_alpha sum_k d_ov[a][k] m_ov[a][k]
    /// ```
    ///
    /// (the 2 = sqrt(2)*sqrt(2)). That closed form is a property of the
    /// INTEGRALS alone; matching it pins (i) that the requested manifold really
    /// is complete, (ii) that the amplitude layout, the sqrt(2) and the (a,i)
    /// vs (i,a) index choices are consistent between the dipole the crate
    /// computed and the angular momentum this module computed.
    ///
    /// The SECOND half — whether that trace is itself zero — is the Condon sum
    /// rule, and it is NOT exact here: the operator identity r.(r x p) = 0
    /// survives only with a resolution of the identity between the two
    /// factors, and a finite valence basis inserts S^-1 instead. The test
    /// therefore MEASURES the defect against the scale instead of asserting a
    /// zero it cannot have.
    #[test]
    fn complete_manifold_sum_equals_the_ov_trace_closed_form() {
        let calculator = calculator();
        let molecule = hydrogen_peroxide_90();
        let options = scf_options();
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("H2O2 SCF");
        let dim = {
            let state = &generated.electronic_state;
            let fock = state.fock.as_ref().expect("fock");
            let overlap = state.overlap.as_ref().expect("overlap");
            let electrons = state.electron_count.expect("electrons");
            let propagator =
                OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electrons)
                    .expect("propagator");
            OvSpace::from_propagator(&propagator).dim()
        };
        let td = TdOptions {
            n_states: dim,
            method: TdMethod::Tda,
            spin: TdSpin::Singlet,
            tolerance: 1.0e-8,
            max_iterations: 200,
            include_antisym_exchange: false,
        };
        let td_result =
            excitations_from_state(&mut generated, &options, &td).expect("full TDA manifold");
        assert_eq!(td_result.states.len(), dim, "the manifold must be complete");
        let ecd = EcdOptions {
            origin: [0.3, -0.7, 0.45],
        };
        let spectrum = rotatory_strengths(&generated, &td_result, td.tolerance, &ecd)
            .expect("rotatory strengths");
        assert!(spectrum.manifold_complete);

        // The closed form, from the integrals alone.
        let potential = &generated.scc_potential;
        let state = &generated.electronic_state;
        let fock = state.fock.as_ref().expect("fock");
        let overlap = state.overlap.as_ref().expect("overlap");
        let electrons = state.electron_count.expect("electrons");
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electrons)
                .expect("propagator");
        let space = OvSpace::from_propagator(&propagator);
        let dipole = ao_dipole_matrices(potential).expect("dipole");
        let angular = angular_momentum_matrices(potential, MomentOrigin::Global(ecd.origin))
            .expect("angular momentum");
        let mut trace = 0.0;
        for axis in 0..3 {
            let d = space.flatten(&project_occ_virt(&propagator, &dipole[axis]).expect("d_ov"));
            let m = space.flatten(&project_occ_virt(&propagator, &angular[axis]).expect("m_ov"));
            for k in 0..space.dim() {
                trace += d[k] * m[k];
            }
        }
        let closed_form = -(0.5 / SPEED_OF_LIGHT_AU) * 2.0 * trace;
        let scale = spectrum.max_abs_rotatory_length;
        assert!(
            scale > 1.0e-6,
            "the fixture must be non-vacuously chiral: max|R| = {scale:e} a.u."
        );
        let deviation = (spectrum.sum_rotatory_length - closed_form).abs();
        println!(
            "ecd sum rule: dim = {dim}, sum_n R_n = {:+.6e}, ov-trace closed form = {:+.6e}, \
             deviation = {:.3e}, max|R_n| = {:.6e} (all a.u.); \
             |closed form| / max|R_n| = {:.3e} (the finite-basis Condon defect)",
            spectrum.sum_rotatory_length,
            closed_form,
            deviation,
            scale,
            closed_form.abs() / scale
        );
        assert!(
            deviation <= 1.0e-10 * scale,
            "sum_n R_n = {:+.6e} vs the ov-trace closed form {:+.6e}: deviation {deviation:.3e} \
             exceeds 1e-10 * max|R| = {:.3e}",
            spectrum.sum_rotatory_length,
            closed_form,
            1.0e-10 * scale
        );
    }

    /// A crystal has no origin for the moment layer.
    #[test]
    fn the_moment_layer_refuses_a_crystal() {
        use crate::periodic::Lattice;
        let calculator = calculator();
        let lattice =
            Lattice::new([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]).expect("lattice");
        let molecule = hydrogen_peroxide_90().with_cell(lattice);
        let options = scf_options();
        let td = TdOptions {
            n_states: 2,
            tolerance: 1.0e-6,
            ..TdOptions::default()
        };
        let error = td_ecd(
            &calculator,
            &molecule,
            &options,
            &td,
            &EcdOptions::default(),
        )
        .expect_err("periodic ECD must refuse");
        match error {
            GxtbError::InvalidInput(message) => {
                assert!(message.contains("td_ecd_giao"), "message {message:?}");
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    fn giao_td_options(n_states: usize, method: TdMethod) -> TdOptions {
        TdOptions {
            n_states,
            method,
            spin: TdSpin::Singlet,
            tolerance: 1.0e-8,
            max_iterations: 200,
            include_antisym_exchange: false,
        }
    }

    fn translated_atoms(molecule: &Molecule, shift: [f64; 3]) -> Vec<Atom> {
        molecule
            .atoms()
            .iter()
            .map(|atom| Atom {
                atomic_number: atom.atomic_number,
                position: [
                    atom.position[0] + shift[0],
                    atom.position[1] + shift[1],
                    atom.position[2] + shift[2],
                ],
            })
            .collect()
    }

    /// The London rotatory strengths of `molecule` (test-only construction),
    /// with the ordinary spectrum beside them.
    fn london_spectrum(
        molecule: &Molecule,
        td: &TdOptions,
    ) -> (EcdSpectrum, Vec<london::LondonState>) {
        let calculator = calculator();
        let options = scf_options();
        let mut generated = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        let td_result = excitations_from_state(&mut generated, &options, td).expect("TD");
        let spectrum =
            rotatory_strengths(&generated, &td_result, td.tolerance, &EcdOptions::default())
                .expect("rotatory strengths");
        let london = london::london_rotatory_strengths(&generated, &options, &td_result)
            .expect("London rotatory strengths");
        (spectrum, london)
    }

    /// One translation comparison of the TEST-ONLY London construction:
    /// returns `(max |ΔR^{GIAO}| / scale, max |ΔR^{len}|, scale)` over the
    /// states, every state printed.
    fn london_translation_change(
        label: &str,
        base_molecule: &Molecule,
        moved_molecule: &Molecule,
        td: &TdOptions,
    ) -> (f64, f64, f64) {
        let (base, base_london) = london_spectrum(base_molecule, td);
        let (moved, moved_london) = london_spectrum(moved_molecule, td);
        assert!(base.converged && moved.converged, "[{label}] TD converged");
        assert_eq!(base.states.len(), td.n_states, "[{label}] state count");
        let scale = base_london
            .iter()
            .map(|s| s.rotatory.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            scale > 1.0e-8,
            "[{label}] the London rotatory strengths collapsed ({scale:e})"
        );
        let mut worst_giao = 0.0_f64;
        let mut largest_plain_shift = 0.0_f64;
        // The ket-centre Mulliken transition dipole `d^M` of an
        // occupied→virtual transition is translation INVARIANT: the shift adds
        // `(Cᵀ S C)_{ai}·d`, and `CᵀSC = 1` has no ov block. Compared through
        // its NORM, because a TD eigenvector's overall sign is arbitrary and
        // may differ between the two solves.
        let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let dipole_scale = base_london
            .iter()
            .map(|s| norm(s.dipole))
            .fold(0.0_f64, f64::max);
        let mut worst_dipole = 0.0_f64;
        for (bl, ml) in base_london.iter().zip(moved_london.iter()) {
            worst_dipole = worst_dipole.max((norm(bl.dipole) - norm(ml.dipole)).abs());
        }
        println!(
            "[{label}] London position representation: max ||d^M| change| = {worst_dipole:.3e} on \
             a scale of {dipole_scale:.3e}"
        );
        assert!(
            dipole_scale > 1.0e-6,
            "[{label}] the transition dipoles collapsed"
        );
        assert!(
            worst_dipole <= 1.0e-8 * dipole_scale,
            "[{label}] the ket-centre Mulliken transition dipole moved by {worst_dipole:e} under \
             a rigid translation; its ov block cannot see the origin"
        );
        for (n, ((b, m), (bl, ml))) in base
            .states
            .iter()
            .zip(moved.states.iter())
            .zip(base_london.iter().zip(moved_london.iter()))
            .enumerate()
        {
            worst_giao = worst_giao.max((bl.rotatory - ml.rotatory).abs());
            largest_plain_shift =
                largest_plain_shift.max((b.rotatory_length - m.rotatory_length).abs());
            println!(
                "[{label}] state {} ({:.3} eV): R(len) {:+.6e} -> {:+.6e} | R(len,London) \
                 {:+.6e} -> {:+.6e} | R(vel) {:+.6e}",
                n + 1,
                b.omega_ev,
                b.rotatory_length,
                m.rotatory_length,
                bl.rotatory,
                ml.rotatory,
                b.rotatory_velocity
            );
            assert!(
                (b.omega - m.omega).abs() <= 1.0e-9,
                "[{label}] state {} moved in energy under translation",
                n + 1
            );
        }
        println!(
            "[{label}] N1 (London): max |R(len,London) change| = {worst_giao:.3e} on a scale of \
             {scale:.3e} ({:.3e} relative); the global-origin R(len) moved by up to \
             {largest_plain_shift:.3e}",
            worst_giao / scale
        );
        (worst_giao / scale, largest_plain_shift, scale)
    }

    /// THE HONEST NEGATIVE that refuses London-orbital ECD (theory §22.1,
    /// (22.2a)–(22.2e)): with the crate's RPA (`A − B = Δε`) the London
    /// length-gauge residue is NOT invariant under a rigid translation — the
    /// gauge change of the explicit exchange Fock carries
    /// `−K_x^{anti}[[φ̂, P]]`, which only an RPA whose `A − B` contains the
    /// anti-Hermitian kernel could cancel. This test PINS the measured
    /// non-invariance (so the refusal quotes a number, and so that the day the
    /// RPA carries `K̃_anti` this test turns red and the refusal is lifted),
    /// and shows the non-vacuity: the global-origin `R(len)` moves too, by the
    /// closed form. Expected magnitude: ~1e-2 relative on H₂O₂ (RPA, 4
    /// states), far above both the gate (1e-8) and round-off.
    #[test]
    fn the_london_length_gauge_is_measurably_not_translation_invariant_with_this_rpa() {
        let shift = [0.37, -1.21, 0.83];
        let base = Molecule::new(hydrogen_peroxide_90().atoms().to_vec(), 0).expect("H2O2");
        let moved = Molecule::new(translated_atoms(&hydrogen_peroxide_90(), shift), 0)
            .expect("H2O2 translated");
        let (relative, plain_shift, scale) = london_translation_change(
            "H2O2 (closed shell), RPA",
            &base,
            &moved,
            &giao_td_options(4, TdMethod::Rpa),
        );
        assert!(
            plain_shift > 1.0e-3 * scale,
            "the global-origin R(len) barely moved ({plain_shift:e} on {scale:e}); the \
             comparison would be vacuous"
        );
        // The refusal quotes ~9.3e-3; the assert brackets it loosely so that a
        // change of the RPA operator (the thing that would lift the refusal)
        // is what turns this red, not round-off drift.
        assert!(
            (1.0e-4..1.0e-1).contains(&relative),
            "the London residue's translation change is {relative:e}: if it dropped below 1e-4 \
             the RPA operator changed and London-orbital ECD must be re-gated (and lifted if it \
             reaches 1e-8); if it grew above 1e-1 the construction itself moved"
        );
        // TDA, for the record: not covariant either (theory (22.2c)).
        let (tda_relative, _, _) = london_translation_change(
            "H2O2 (closed shell), TDA",
            &base,
            &moved,
            &giao_td_options(4, TdMethod::Tda),
        );
        assert!(
            tda_relative > 1.0e-4,
            "TDA came out invariant ({tda_relative:e}), unexpectedly"
        );
    }

    /// The structural reduction of theory §22.1 on the test-only seam: the
    /// ONLY difference between the property gradient with the declared
    /// `T^mag` extension and without it is `T^mag`'s first-order block
    /// `−(1/2c)·M_mid`, so `G(PlusTmag) − G(Inheritance) = M_mid` (the
    /// pair-midpoint angular momentum, projected and flattened exactly as
    /// `ecd.rs` projects its global-origin `M`). Pins the sign and the `−2c`
    /// normalization of the London contraction against the module's own
    /// angular-momentum convention.
    #[test]
    fn the_london_property_gradient_reduces_to_the_pair_midpoint_angular_momentum_under_tmag_alone()
    {
        use crate::magnetic::giao::MagneticModel;
        let calculator = calculator();
        let options = scf_options();
        let generated = calculator
            .generate_scf_state(&hydrogen_peroxide_90(), options.clone())
            .expect("H2O2 SCF");
        let plus = london::giao_contractions_restricted(
            &generated,
            &options,
            MagneticModel::LondonPhasePlusTmag,
        )
        .expect("London with T^mag");
        let bare = london::giao_contractions_restricted(
            &generated,
            &options,
            MagneticModel::LondonPhaseInheritance,
        )
        .expect("London without T^mag");
        let state = &generated.electronic_state;
        let propagator = OccVirtResponsePropagator::from_converged_restricted(
            state.fock.as_ref().expect("fock"),
            state.overlap.as_ref().expect("overlap"),
            state.electron_count.expect("electrons"),
        )
        .expect("propagator");
        let space = OvSpace::from_propagator(&propagator);
        let midpoint =
            angular_momentum_matrices(&generated.scc_potential, MomentOrigin::PairMidpoint)
                .expect("pair-midpoint L");
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for axis in 0..3 {
            let reference =
                space.flatten(&project_occ_virt(&propagator, &midpoint[axis]).expect("ov"));
            for k in 0..plus.dim {
                let difference = plus.gradient[axis][k] - bare.gradient[axis][k];
                worst = worst.max((difference - reference[k]).abs());
                scale = scale.max(reference[k].abs());
            }
        }
        println!(
            "London reduction: max |G(T^mag) - G(inheritance) - M_mid| = {worst:.3e} on a scale \
             of {scale:.3e}"
        );
        assert!(
            scale > 1.0e-6,
            "the pair-midpoint angular momentum collapsed ({scale:e})"
        );
        assert!(
            worst <= 1.0e-12 * scale,
            "the T^mag leg of the property gradient is not the pair-midpoint angular momentum: \
             {worst:e}"
        );
    }

    /// Completeness of the TDA manifold turns the contraction inside out:
    /// `Σ_n X_{n,k} ℓ^{London}_{n,α} = √2·G_{α,k}` for every flat index `k`,
    /// so the property gradient is RECOVERED from the per-state London
    /// moments. Pins the amplitude layout, the `√2` and the `(a, i)` index
    /// choice of the contraction without any dipole integral; EXACT (an
    /// orthonormal complete basis of the ov space), so the threshold is
    /// round-off.
    #[test]
    fn the_london_moments_over_the_complete_manifold_recover_the_property_gradient() {
        use crate::magnetic::giao::MagneticModel;
        let calculator = calculator();
        let options = scf_options();
        let mut generated = calculator
            .generate_scf_state(&hydrogen_peroxide_90(), options.clone())
            .expect("H2O2 SCF");
        let giao = london::giao_contractions_restricted(
            &generated,
            &options,
            MagneticModel::LondonPhasePlusTmag,
        )
        .expect("London contractions");
        let td = giao_td_options(giao.dim, TdMethod::Tda);
        let td_result =
            excitations_from_state(&mut generated, &options, &td).expect("full TDA manifold");
        assert_eq!(
            td_result.states.len(),
            giao.dim,
            "the manifold must be complete"
        );
        let london = london::london_rotatory_strengths(&generated, &options, &td_result)
            .expect("London rotatory strengths");
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for axis in 0..3 {
            for k in 0..giao.dim {
                let mut acc = 0.0;
                for (td_state, state) in td_result.states.iter().zip(london.iter()) {
                    acc += td_state.amplitudes[k] * state.angular[axis];
                }
                let expected = std::f64::consts::SQRT_2 * giao.gradient[axis][k];
                worst = worst.max((acc - expected).abs());
                scale = scale.max(expected.abs());
            }
        }
        println!(
            "London completeness: max |sum_n X_nk l_n - sqrt2 G_k| = {worst:.3e} on a scale of \
             {scale:.3e}"
        );
        assert!(
            scale > 1.0e-6,
            "the property gradient collapsed ({scale:e})"
        );
        assert!(
            worst <= 1.0e-10 * scale,
            "the London moments do not resolve the property gradient: {worst:e}"
        );
    }
}
