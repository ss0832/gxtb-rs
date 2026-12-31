// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The STATIC UNIFORM EXTERNAL MAGNETIC FIELD — a self-consistent field that
//! converges IN a finite `B`, its energy, and the field's contribution to the
//! energy breakdown (design §8.1, the magnetic counterpart of the external
//! electric field of `integrals::GeneratedScfOptions::electric_field`).
//!
//! # The Hamiltonian, stated in full
//!
//! ```text
//!   H(B)_μν = Θ_μν(B) · [ H_gxtb ]_μν  +  T^mag_μν(B) ,
//!   Θ_μν(B) = exp( (i/2c) B · (R_μ × R_ν) ) ,
//!   T^mag(B) = Θ(B) ∘ [ (1/2c) B·⟨μ|L_mid|ν⟩ + (1/8c²) ⟨μ|(B×(r−R_mid))²|ν⟩ ] .
//! ```
//!
//! `Θ` is the London pair phase `exp((i/2c) B·(R_μν × r))` EVALUATED AT THE
//! PAIR MIDPOINT (`r → R_mid`, so `R_μν × R_mid = R_μ × R_ν`) — the Peierls
//! evaluation. It is a scalar per AO pair, and that is what makes the whole
//! g-xTB stack reusable (next section). It is the DEFAULT, not the only
//! model: [`LondonPhaseModel::FullOperator`] takes the phase INSIDE every
//! block in closed form ([`super::london`], [`super::full_phase`]), which is a
//! different Hamiltonian and costs the `P_eff` factorisation. The difference
//! between the two is reported as design §8.1's N2 diagnostic — by
//! [`LondonPhase::peierls_vs_full_overlap_defect`] on the metric response and
//! by [`super::full_phase::FullOperatorDefect`] per block family — never
//! hidden. MEASURED on water at `B = (0, 0.5, 0)` a.u. (the `FullOperator`
//! fixture, `include_h0_anisotropy = include_aes = false`), the field's
//! contribution `E(B) − E(0)` is `+1.279633e-5` Eh under the Peierls
//! evaluation and `+1.676797e-5` Eh under the full operator-valued one — 31%
//! apart, so the choice is not a rounding-level convention.
//!
//! ## How good the Peierls evaluation is — measured, not asserted
//!
//! It is EXACT on every `s`–`s` block and only there. The first-order defect
//! is `(1/2c) R_μν × [⟨μ|r|ν⟩ − R_mid S_μν]`, and for two `s` Gaussians the
//! bracket is `(P − R_mid) S` with `P` the Gaussian product centre, which
//! lies ON the `R_μν` axis — so the cross product removes it identically.
//! (More sharply: `u · R = θ_μν` for EVERY point `R` on that axis, `u` being
//! `(1/2c)(B × R_μν)`, so the choice of reference point on the axis is not an
//! approximation at all.) What the evaluation drops is the part of
//! `⟨μ|r|ν⟩` PERPENDICULAR to `R_μν`, which exists only when the two
//! functions carry different angular momenta.
//!
//! MEASURED on water (`gxtb` q-vSZP, `data/water.xyz`), `Λ^{(α)} = ∂S/∂B_α/i`:
//!
//! ```text
//!   max |Λ_full − Λ_Peierls| = [1.207e-3, 1.816e-3, 1.816e-3]
//!   max |Λ_full|             = [1.207e-3, 1.940e-3, 1.816e-3]
//!   the same defect restricted to s–s blocks = 0.0 exactly
//! ```
//!
//! i.e. on this fixture the dropped part is the SAME SIZE as the kept part on
//! the `x` and `z` axes (water is planar in `xz`, so `R_μ × R_ν` has only a
//! `y` component and the Peierls `Λ_x`, `Λ_z` are identically zero while the
//! London ones are not). This is a large approximation and it is stated here
//! rather than buried: the finite-`B` energy shipped by DEFAULT is the energy
//! of the PAIR-MIDPOINT Hamiltonian, and [`LondonPhaseModel::FullOperator`] is
//! the one that closes the gap.
//! It does NOT affect the `T^mag` (Langevin/paramagnetic) leg, which dominates
//! the energy — MEASURED on water at `B = (0, 0.5, 0)` a.u.,
//! `E(B) − E(0)` is `+1.2325e-5` Eh with `T^mag` and `−1.8234e-7` Eh from
//! phase inheritance alone, a factor of 68.
//!
//! # `T^mag` is a MODEL EXTENSION, not a consequence of the phase (design §8.1)
//!
//! g-xTB's `H0` is `prefactor × S̃`, a parametrised two-centre form, NOT an
//! operator integral. Inheriting the London phase therefore produces ONLY
//! `r`-moment terms: there is no `p²` in the model to expand, so neither the
//! paramagnetic `L·B/2c` nor the diamagnetic `A²/8c²` piece of `½(p + A/c)²`
//! is generated ANYWHERE. `T^mag` is ADDED, and the addition is declared —
//! [`MagneticModel`] travels on every result this module returns, and
//! [`MagneticModel::LondonPhaseInheritance`] (the extension switched OFF) is
//! selectable precisely so the difference is measurable rather than assumed.
//! Without `T^mag` a one-centre system has `χ ≡ 0` and the hydrogen Langevin
//! closed form `χ = −⟨r²⟩/6c²` fails IDENTICALLY, which is the non-vacuity
//! check on the extension (`tmag_reproduces_the_hydrogen_langevin_closed_form`).
//!
//! Two further consequences, recorded next to the code that depends on them:
//!
//! - the extension is written in the PHASED form `Θ ∘ (t⁽¹⁾ + t⁽²⁾)` rather
//!   than as the bare sum. Theory §14 lists `t⁽¹⁾` and `t⁽²⁾` as the first and
//!   second `B` orders; a rigid translation requires the second order to pick
//!   up `i(φ_μ−φ_ν) t⁽¹⁾_μν` on top of the (translation-invariant) Langevin
//!   block, and that term is exactly the `O(B²)` part of `Θ ∘ t⁽¹⁾` — the design notes
//!   §8.1's "the phase × L cross term". The bare sum is NOT N1-covariant; the
//!   phased product is, exactly and at every order.
//! - `⟨μ|L_mid|ν⟩` is taken about the PAIR MIDPOINT, the same point the
//!   Peierls evaluation of `Θ` refers to, so the extension and the convention
//!   share one reference point instead of two.
//!
//! # The per-term phase assignment (design §8.1: the convention is PER TERM)
//!
//! | family | behaviour under the London phase | how it is realised |
//! |---|---|---|
//! | `H0`, `H0` anisotropy | `Θ ∘ H0` (both are `prefactor ∘ S̃`-type) | `P_eff` theorem |
//! | Mulliken shell/atom charges | `q = Σ Re[(P S(B))_μμ]` (symmetric dual) | `P_eff` theorem |
//! | 1st/2nd/3rd/4th-order charge, `λ(q)`, D4, repulsion, solvation, external `E` | functions of the phased populations only | `P_eff` theorem |
//! | AES atomic multipoles and their Fock | `Θ ∘ (moment blocks)` | `P_eff` theorem |
//! | shell-potential channels (`vsh`, the OFX `λ` response) | `½(v_μ+v_ν) (Θ∘S)_μν` | `P_eff` theorem |
//! | unified exchange (`S·P·S` chains) | every `S` slot phased, closed with `stage + stage†` | genuinely complex, [`super::scf_complex::complex_unified_exchange`] |
//! | ACP projector | `Θ_{μP} Θ_{Pν}` (a THREE-centre phase) | genuinely complex, [`super::scf_complex::PhasedAcpProjectors`] |
//! | `T^mag` | `Θ ∘ (t⁽¹⁾ + t⁽²⁾)` | this module |
//!
//! ## The `P_eff` theorem (why the first six rows need no new code)
//!
//! Let `X` be any REAL SYMMETRIC block and `O(B) = Θ ∘ X` its phased form.
//! For a complex Hermitian `P`, write `P̃ := P ∘ Θ̄`. Then `Θ̄_μν = Θ_νμ`, so
//!
//! ```text
//!   tr(P O(B)) = Σ_μν P_μν Θ_νμ X_νμ = Σ_μν P̃_μν X_νμ = tr(P̃ X) ,
//! ```
//!
//! and likewise `(P S(B))_μμ = (P̃ S)_μμ`. `P̃` is Hermitian, so its real part
//! is symmetric and its imaginary part antisymmetric; contracted with the
//! symmetric `X` the imaginary part drops and
//!
//! ```text
//!   tr(P O(B)) = tr(P_eff X) ,   P_eff := Re(P ∘ Θ̄) = Re(P)∘cos θ + Im(P)∘sin θ ,
//! ```
//! with `P_eff` REAL SYMMETRIC. Differentiating, the matching Fock block is
//! `Θ ∘ F(P_eff)` with `F` the production real Fock. So the ENTIRE pair-local
//! g-xTB functional at finite `B` is the production functional evaluated at
//! `P_eff`, phased back on the way out — no re-derivation, and at `B = 0`
//! (`cos θ ≡ 1`, `sin θ ≡ 0`) `P_eff` is the production density BITWISE.
//!
//! `P_eff` is also INVARIANT under the N1 gauge `D = diag(e^{iφ_μ})`, which is
//! why those six rows are covariant by construction; the two complex rows are
//! covariant because their phase chains telescope (`Θ_{μP}Θ_{Pν}` and the
//! `S(B)·P·S(B)` slots each carry `D…D†`). N1 is therefore a live test of the
//! COMPLEX rows, of the eigensolve, and of `T^mag` — the parts a mistake can
//! actually live in.
//!
//! # What is production and what is not
//!
//! Everything here is production-shaped — typed refusals, convergence
//! reporting, asserted Hermiticity — and it IS reachable from the ordinary
//! entry points: [`crate::integrals::GeneratedScfOptions::magnetic_field`]
//! carries a [`MagneticFieldRequest`], and the generated SCF driver runs this
//! module on the converged zero-field state and attaches the result to
//! [`crate::integrals::GeneratedScfState::magnetic_field`]
//! (`integrals::attach_magnetic_field`). `None` there is a literal no-op, so
//! every existing path is bit-identical. The direct entry point remains
//! [`magnetic_field_scf`].
//!
//! The GEOMETRY GRADIENT `dE(B)/dR` is wired too, in [`super::gradient`], and
//! `GxtbCalculator::calculate_with_generated_state` returns it — the refusal
//! that used to stand there ("the exchange adjoints are not rebuilt in complex
//! form") is gone, and [`MagneticGeometrySeeds`] is the seam it goes through.
//!
//! The orbital magnetic extension is carried in
//! `calculator::EnergyBreakdown::magnetic_orbital`, separately from the
//! electric interaction and spin-Zeeman term. Simultaneous molecular electric
//! and magnetic fields share the phased SCC functional. The library contract is
//! [`MagneticFieldRequest`] in and
//! [`MagneticFieldScf`] (whose `breakdown.magnetic` IS the field's
//! contribution, alongside `converged` / `residual` / `warnings`) out.
//!
//! A periodic cell is refused here: a uniform `B` of arbitrary strength breaks
//! lattice translation (the magnetic translation group). A commensurate flux
//! is served by `commensurate::periodic_magnetic_scf`.
//!
//! ## Conventions CHOSEN here (named, because a gate does not pin them)
//!
//! - **The ACP projector carries its own London phase**, so its
//!   Hamiltonian is `Σ_P w_P Θ_{μP} Θ_{Pν} V_{Pμ} V_{Pν}` — a THREE-centre
//!   phase, not `Θ_{μν} Σ_P w_P V V`. Theory §14 puts the projector overlaps
//!   in the "phased likewise (they are moment integrals)" class, and the
//!   three-centre form is the one that follows from giving the projector the
//!   London phase of ITS OWN centre. N1 does NOT separate the two (both
//!   transform by `D … D†`); what N1 catches is an UNPHASED projector.
//! - **The onsite `symv` inputs of the exchange stage are `Re diag(·)`**, the
//!   symmetric dual `½ diag(XY + YX)` of theory §15.5 item 9 — the only
//!   reading under which those inputs stay real, and the same projection the
//!   Mulliken channel uses. `diag(P)` and `diag(½ S P S)` are real anyway;
//!   only `diag(S(B) P)` needs it.
//! - **The `γ`, `bocorr` and overlap adjoints of the exchange stage are built
//!   ONLY on request.** The SCF differentiates with respect to `P` (the Fock)
//!   and `λ`/`RI` (the dynamic-OFX shell potential), which is everything it
//!   needs, and does not pay for the rest per cycle. The finite-`B` GEOMETRY
//!   gradient does need the rest, and takes it through
//!   [`super::scf_complex::complex_unified_exchange_with_geometry_adjoints`]
//!   and [`MagneticGeometrySeeds`] — one evaluation, at the converged density.
//!
//! ## What the gates here do NOT pin
//!
//! Stated so the next reader does not assume more than was measured:
//!
//! - the OVERALL SIGN of the paramagnetic leg `t⁽¹⁾ = −i (1/2c) B·M`. The
//!   sign of `Θ` IS pinned — the `s`–`s` Peierls defect against
//!   [`super::giao::london_overlap_first_derivative`] is exactly 0.0, and a
//!   flipped `Θ` would make it `2|Λ|` — but a flip of `t⁽¹⁾` alone changes
//!   only cross terms that no gate here isolates. Theory §14 records that
//!   this sign was wrong in its own first draft (`+i` for `−i`, compliance
//!   a review finding) and that "a global sign flip … cancels in χ but flips σ";
//!   the gate that sees it is the §8.3 shielding closed form
//!   `σ_dia = (α²/3)⟨1/r⟩`, which is a different track.
//! - anything about ABSOLUTE ACCURACY. No number here is compared to
//!   experiment, and the honesty note below applies in full.
//!
//! # The OPEN-SHELL branch and the spin-Zeeman coupling
//!
//! A collinear UHF reference converges in a finite `B` through the same entry
//! point (`magnetic_field_unrestricted_scf`, reached automatically), with
//! the two channels sharing the charge stage, differing in the same-spin
//! exchange and the spin-polarization term, and carrying the SPIN-ZEEMAN shift
//! `g_e μ_B B·S` ([`spin_zeeman_operator`], built on `src/spin`'s own
//! [`crate::spin::shell_spin_field_ao_operator`]).
//!
//! Two facts about that term are worth stating here because they shape what
//! the module can and cannot show. It is a MULTIPLE OF THE METRIC, so at fixed
//! `(N_α, N_β)` it shifts each channel's spectrum rigidly and moves no density
//! — the α/β crossover a strong field drives is a change of MULTIPLICITY and
//! is read off by comparing two converged runs, not by watching one deform.
//! And the field is in GAUSSIAN atomic units (`μ_B = 1/(2c)`, 1 a.u. =
//! 1715.3 T), which the whole track's `1/2c` and `1/8c²` prefactors fix; see
//! [`BOHR_MAGNETON_AU`], where the choice is derived and cross-checked against
//! the hydrogen Langevin susceptibility in `cm³/mol`.
//!
//! # Honesty note (track-wide, see [`crate::magnetic`])
//!
//! g-xTB is not parameterised for magnetic response. What is verified here is
//! the FUNCTIONAL FORM — the zero-field bit-identity, N1 covariance, the
//! Langevin closed form, Hermiticity, units — and absolute accuracy against
//! experiment is `[experimental]`.

use crate::error::{GxtbError, Result};
use crate::formula::diatomic::spherical_shell_size;
use crate::integrals::{
    AesMomentBlockCache, AesMomentParity, GeneratedSccPotential, GeneratedSccVariables,
    GeneratedScfOptions, GeneratedScfState, build_aes_atomic_multipoles_with_parity,
};
use crate::magnetic::full_phase::{FullOperatorBlocks, FullOperatorDefect};

#[path = "electric_response.rs"]
mod electric_response;
pub(crate) use electric_response::static_polarizability_in_field;
#[path = "field/operator_unrestricted.rs"]
mod operator_unrestricted;
use crate::magnetic::giao::{MagneticModel, SPEED_OF_LIGHT_AU};
use crate::magnetic::scf_complex::{
    ComplexFockBuilder, ComplexMatrix, ComplexScfOptions, ComplexUnrestrictedFockBuilder,
    PhasedAcpProjectors, complex_unified_exchange, exchange_inputs,
    exchange_lambda_response_potential, run_complex_scf, run_complex_unrestricted_scf,
};
use crate::matrix::Matrix;

/// WHICH EVALUATION of the London pair phase a finite-`B` Hamiltonian used.
///
/// The two are different Hamiltonians, not two accuracies of one, so the
/// choice travels on the result (design §8.1 N2 asks for the difference to be
/// reported as a diagnostic).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LondonPhaseModel {
    /// `Θ_μν = exp((i/2c) B·(R_μ × R_ν))` — the London pair phase
    /// `exp((i/2c) B·(R_μν × r))` with `r` at the PAIR MIDPOINT (the Peierls
    /// evaluation). A scalar per pair, exactly `D Θ D†`-covariant under a
    /// rigid translation, and the only form under which every parametrised
    /// g-xTB block inherits the phase without its own moment expansion.
    PairMidpoint,
    /// The full operator-valued phase: `exp((i/2c) B·(R_μν × r))` taken
    /// INSIDE each block — the AO overlap `S`, the scaled overlap `S̃` that
    /// `H0` is built from, the AES moment blocks and the ACP projector
    /// overlaps — to ALL orders in `B`, in closed form
    /// ([`super::london`], [`super::full_phase`]).
    ///
    /// It is a DIFFERENT HAMILTONIAN, not a more accurate evaluation of the
    /// same one: the scalar phase still factors out (`u·P = u·R_mid`
    /// exactly), but the factor it multiplies is complex Hermitian instead of
    /// the production real symmetric block, so the `P_eff` theorem is gone and
    /// every pair-local term needs TWO real contractions
    /// (`P_eff` against `Re W`, `P_eff′ = Im(P∘Θ̄)` against `Im W`). See
    /// [`super::full_phase`] for the table of which family goes which way.
    ///
    /// A generated molecular H0 anisotropy is evaluated with both site
    /// origins. See the module for the current AES scope.
    FullOperator,
}

/// A finite-`B` request as it travels on
/// [`crate::integrals::GeneratedScfOptions::magnetic_field`] — the magnetic
/// counterpart of `GeneratedScfOptions::electric_field`.
///
/// It carries the CONTROLS as well as the field because, unlike the electric
/// field, a finite `B` selects a different Hamiltonian and a different solver:
/// which London-phase evaluation ([`LondonPhaseModel`]), whether the declared
/// `T^mag` model extension is in ([`MagneticModel`]), and the complex SCF's own
/// thresholds. Putting them on the request keeps that visible at the call site
/// instead of hiding a model choice in a default.
///
/// `None` on the options is the ONLY zero-cost state: the driver's branch is a
/// `match` on the `Option`, so a run without a field executes exactly the code
/// it executed before this field existed. `Some` with `field = [0,0,0]` is NOT
/// the same thing — it runs the complex SCF at zero field, which converges to
/// the same fixed point but through a different iteration.
#[derive(Clone, Debug, PartialEq)]
pub struct MagneticFieldRequest {
    /// The uniform external field (a.u.).
    pub field: [f64; 3],
    /// Controls for the finite-`B` complex SCF.
    pub options: MagneticFieldOptions,
}

impl MagneticFieldRequest {
    /// A request for `field` with the default controls (pair-midpoint phase,
    /// `T^mag` on, zero-field reference on).
    pub fn new(field: [f64; 3]) -> Self {
        Self {
            field,
            options: MagneticFieldOptions::default(),
        }
    }
}

/// Controls for [`magnetic_field_scf`].
#[derive(Clone, Debug, PartialEq)]
pub struct MagneticFieldOptions {
    /// Which London-phase evaluation to use.
    pub phase_model: LondonPhaseModel,
    /// Whether the declared `T^mag` model extension is part of `H(B)`.
    pub model: MagneticModel,
    /// Complex-SCF controls.
    pub scf: ComplexScfOptions,
    /// Also run the SAME driver at `B = 0`, so the breakdown can report the
    /// field's contribution `E(B) − E(0)` as a difference of two numbers
    /// produced by one code path (rather than against the production SCF,
    /// whose iteration is a different one).
    pub include_zero_field_reference: bool,
    /// Whether the SPIN-ZEEMAN coupling `g_e μ_B B·S` is part of `H(B)`.
    ///
    /// Selectable for the same reason [`MagneticModel`] is: it is a separate
    /// physical term with a separate declared convention (see
    /// [`spin_zeeman_operator`]), and switching it off is what makes its
    /// effect MEASURABLE rather than assumed. It is identically zero for a
    /// restricted reference (`N_α = N_β`), so the flag only matters open-shell.
    pub include_spin_zeeman: bool,
}

impl Default for MagneticFieldOptions {
    fn default() -> Self {
        Self {
            phase_model: LondonPhaseModel::PairMidpoint,
            // The physical default: without `T^mag` there is no p²-derived
            // magnetic coupling at all (an atom would have chi ≡ 0). The
            // extension is DECLARED, not hidden — `MagneticModel` is on
            // every result.
            model: MagneticModel::LondonPhasePlusTmag,
            scf: ComplexScfOptions::default(),
            include_zero_field_reference: true,
            include_spin_zeeman: true,
        }
    }
}

impl MagneticFieldOptions {
    /// The field gradient currently reports the derivative of the internal
    /// energy at integer occupations.
    pub(crate) fn require_zero_temperature_for_gradient(&self) -> Result<()> {
        let kt = self.scf.electronic_kt;
        if kt == 0.0 {
            return Ok(());
        }
        if !kt.is_finite() || kt < 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "the magnetic SCF electronic kT must be nonnegative and finite; supplied {kt} hartree"
            )));
        }
        Err(GxtbError::InvalidInput(format!(
            "a finite magnetic field energy gradient needs magnetic SCF electronic kT = 0 hartree. \
             Supplied {kt:.3e} hartree. Fractional occupations at finite B require reporting \
             the Mermin free energy and its gradient together"
        )))
    }
}

/// The free-electron `g` factor (CODATA 2022, `g_e = 2.002 319 304 360 92`).
///
/// Carried as a named constant because the spin-Zeeman shift is `g_e μ_B |B|/2`
/// per electron and `g_e ≈ 2` is the approximation this module does NOT make:
/// the difference is 1.16e-3 relative, which is larger than every threshold in
/// this file.
pub const ELECTRON_G_FACTOR: f64 = 2.002_319_304_360_92;

/// The Bohr magneton in the atomic units THIS TRACK uses:
/// `μ_B = eħ/2m_e c = 1/(2c) = α/2 ≈ 3.6486e-3`.
///
/// # Which atomic units, and how that is pinned
///
/// This is NOT the `μ_B = 1/2` of SI-based Hartree atomic units, and the
/// difference is a factor of `c = 137.036` — large enough to move a crossover
/// field by two orders of magnitude, so it is derived rather than assumed.
///
/// The whole track writes the vector-potential coupling as
/// `½(p + A/c)²` with `A = ½ B × r`, i.e. the GAUSSIAN convention: the London
/// phase carries `1/2c` ([`super::giao`]), `T^mag`'s paramagnetic leg carries
/// `1/2c` and its Langevin leg `1/8c²` ([`tmag_blocks`]), and the closed form
/// the Langevin gate checks is `χ = −⟨r²⟩/6c²`
/// ([`super::susceptibility::hydrogen_langevin_susceptibility`]) — the
/// Gaussian-atomic-unit form. In those units the ORBITAL Zeeman energy is
/// `(1/2c) B·L`, so the coefficient `1/2c` IS `μ_B`, and the SPIN Zeeman
/// energy `g_e μ_B B·S` must use the SAME one or the two couplings would be
/// `c` apart from each other.
///
/// Cross-check against experiment (the reason to trust the choice rather than
/// the algebra alone): the hydrogen-atom Langevin susceptibility
/// `−⟨r²⟩/6c²` at the exact `⟨r²⟩ = 3` bohr² is `−2.664e-5` in these units,
/// and `× N_A a₀³ = 0.089236 cm³/mol` gives `−2.377e-6 cm³/mol` against the
/// literature `−2.36e-6 cm³/mol` `[experimental]`. With `μ_B = 1/2` the field
/// unit would be `c` times larger and that agreement would fail by `c²`.
pub const BOHR_MAGNETON_AU: f64 = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);

/// Tesla per atomic unit of magnetic field, in the GAUSSIAN atomic units of
/// [`BOHR_MAGNETON_AU`]: `B₀ = e/a₀² = 1.71526e3 T`.
///
/// Written as the SI-based Hartree unit `ħ/(e a₀²) = 2.3505175e5 T` divided by
/// `c`, because that is the relation between the two conventions and stating
/// it that way makes the factor visible instead of hiding it in a literal.
/// Used ONLY to report probe fields in Tesla; no energy goes through it.
pub const TESLA_PER_ATOMIC_UNIT: f64 = 2.350_517_570e5 / SPEED_OF_LIGHT_AU;

/// The SPIN-ZEEMAN one-electron operator of the ALPHA channel,
/// `h^α = −(g_e μ_B/2) |B| · S(B)` (the β channel is its negation).
///
/// # The derivation, and the two conventions it fixes
///
/// The Zeeman coupling is `H_Z = g_e μ_B B·S` (the electron's moment is
/// `μ = −g_e μ_B S`, so `E = −μ·B = +g_e μ_B B·S`). For a COLLINEAR reference
/// the spin quantization axis is a choice, and the physical one is `B̂`: then
/// `B·S = |B| S_z` and each electron contributes `± g_e μ_B |B| / 2`.
///
/// **Convention 1 (the quantization axis).** Only `|B|` enters, not the field
/// direction — a collinear reference cannot represent a spin density that is
/// not parallel to one axis, so tilting `B` away from that axis is a
/// NON-COLLINEAR problem (`src/spin/noncollinear`), not this one.
///
/// **Convention 2 (which channel is lowered).** This crate's UHF labels the
/// MAJORITY channel `α` (`N_α ≥ N_β`). The state that a field selects is the
/// one whose MAGNETIC MOMENT is parallel to `B`, i.e. whose SPIN is
/// antiparallel; so `α` is taken to be the lowered channel and the shift is
/// `−(g_e μ_B/2)|B|` on `α`, `+` on `β`. The opposite labelling is the same
/// physics with `α ↔ β` and shows up only in the sign of `⟨S_z⟩`.
///
/// # Why this is the metric, and what follows from that
///
/// The operator is a multiple of the OVERLAP: it is built by
/// [`crate::spin::shell_spin_field_ao_operator`] with the same shell field on
/// every shell, which that routine documents as returning EXACTLY the overlap
/// (`½(h+h)·S = h·S`, and a multiply by one is exact). Two consequences:
///
/// - at finite `B` it must carry the London phase like every other pair-local
///   block, so the returned operator is `Θ ∘ (h S)` — or, under
///   [`LondonPhaseModel::FullOperator`], `Θ ∘ (h W^S)`, i.e. the same
///   `S(B)` the metric of the generalized eigenproblem uses;
/// - being a multiple of the metric, it shifts EVERY orbital energy of its
///   channel by exactly `∓(g_e μ_B/2)|B|` and leaves the eigenvectors
///   untouched. At FIXED `(N_α, N_β)` it therefore changes the energy by
///   exactly `−(g_e μ_B/2)|B|(N_α − N_β)` and does not move the density at
///   all. That is not a defect of the implementation — it is the statement
///   that the uniform spin susceptibility of a gapped system at fixed filling
///   is exactly zero (`crate::spin::collinear`'s module docs), and it is why
///   the α/β crossover is read off by COMPARING multiplicities rather than by
///   watching one solve deform.
///
/// The machinery is REUSED from `src/spin`, not re-derived here.
///
/// # The SCALAR is [`spin_zeeman_shift`]
///
/// The operator is `shift · S(B)` with `shift = −(g_e μ_B/2)|B|`, and the
/// geometry gradient needs that scalar on its own (it contracts it against
/// `∂S/∂R` and `∂θ/∂R`). Recovering it from the returned operator would mean
/// dividing by the metric, whose entries include zeros, so the scalar has its
/// own function and this one calls it — there is exactly ONE place the
/// convention is written down.
pub fn spin_zeeman_operator(
    potential: &GeneratedSccPotential,
    metric: &ComplexMatrix,
    field: [f64; 3],
) -> Result<ComplexMatrix> {
    let shift = spin_zeeman_shift(field);
    let shell_field = vec![shift; potential.shells.len()];
    // Real channel and imaginary channel of the phased metric, each through
    // the SAME `src/spin` AO map — the operator is `shift · S(B)`, and the map
    // is linear in its overlap argument.
    let real =
        crate::spin::shell_spin_field_ao_operator(&metric.re, &potential.ao_shell, &shell_field)?;
    let imaginary =
        crate::spin::shell_spin_field_ao_operator(&metric.im, &potential.ao_shell, &shell_field)?;
    Ok(ComplexMatrix {
        re: real,
        im: imaginary,
    })
}

/// `shift = −(g_e μ_B/2)|B|` — the SCALAR multiple of the phased metric that
/// [`spin_zeeman_operator`] is, on the ALPHA (majority) channel.
///
/// Only `|B|` enters, because a collinear reference quantizes spin along `B`
/// (convention 1 of [`spin_zeeman_operator`]), and the sign is negative
/// because this crate labels the MAJORITY channel `α` and a field lowers the
/// channel whose moment is parallel to it (convention 2). The `β` shift is the
/// negation.
pub fn spin_zeeman_shift(field: [f64; 3]) -> f64 {
    let magnitude = (field[0] * field[0] + field[1] * field[1] + field[2] * field[2]).sqrt();
    -0.5 * ELECTRON_G_FACTOR * BOHR_MAGNETON_AU * magnitude
}

/// The London pair-phase table for ONE field, plus the AO centres it was
/// built from.
#[derive(Clone, Debug)]
pub struct LondonPhase {
    /// `cos θ_μν`, real SYMMETRIC (`θ` is antisymmetric).
    pub cos: Matrix,
    /// `sin θ_μν`, real ANTISYMMETRIC.
    pub sin: Matrix,
    /// `θ_μν = (1/2c) B·(R_μ × R_ν)`.
    pub angle: Matrix,
    /// The field this table was built for (a.u.).
    pub field: [f64; 3],
    /// Centre of each AO (bohr).
    pub ao_center: Vec<[f64; 3]>,
    /// Which evaluation produced it.
    pub model: LondonPhaseModel,
}

impl LondonPhase {
    /// Build the SCALAR pair-phase table for `field` over the potential's AO
    /// centres.
    ///
    /// The table is the SAME for both phase models, and that is a theorem, not
    /// a convenience: [`super::london`] shows that the Gaussian product centre
    /// `P` of every primitive pair lies on the `R_μν` axis while `u ⊥ R_μν`,
    /// so `u·P = u·R_mid` EXACTLY and the scalar `Θ_μν = exp(i u·R_mid)`
    /// factors out of the full operator-valued phase as well. What
    /// [`LondonPhaseModel::FullOperator`] adds is the midpoint-referred
    /// operator FACTOR `W` that `Θ` multiplies
    /// ([`super::full_phase::FullOperatorBlocks`]), which is complex Hermitian
    /// rather than the production real symmetric block.
    pub fn new(
        potential: &GeneratedSccPotential,
        field: [f64; 3],
        model: LondonPhaseModel,
    ) -> Result<Self> {
        let ao_center = ao_centers(potential);
        let n = ao_center.len();
        let mut angle = Matrix::zeros(n, n);
        let mut cos = Matrix::zeros(n, n);
        let mut sin = Matrix::zeros(n, n);
        let scale = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);
        for mu in 0..n {
            for nu in 0..n {
                let a = ao_center[mu];
                let b = ao_center[nu];
                // B · (R_mu x R_nu)
                let cross = [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ];
                let theta =
                    scale * (field[0] * cross[0] + field[1] * cross[1] + field[2] * cross[2]);
                angle[(mu, nu)] = theta;
                cos[(mu, nu)] = theta.cos();
                sin[(mu, nu)] = theta.sin();
            }
        }
        Ok(Self {
            cos,
            sin,
            angle,
            field,
            ao_center,
            model,
        })
    }

    /// AO count.
    pub fn len(&self) -> usize {
        self.ao_center.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.ao_center.is_empty()
    }

    /// `P_eff = Re(P ∘ Θ̄) = Re(P)∘cos θ + Im(P)∘sin θ` — the REAL SYMMETRIC
    /// density every pair-local g-xTB term sees (module docs, the `P_eff`
    /// theorem).
    ///
    /// At `B = 0` this is `Re(P) * 1.0 + Im(P) * 0.0`, i.e. the production
    /// density bitwise.
    pub fn effective_real_density(&self, density: &ComplexMatrix) -> Matrix {
        let n = self.len();
        let mut out = Matrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                out[(mu, nu)] = density.re[(mu, nu)] * self.cos[(mu, nu)]
                    + density.im[(mu, nu)] * self.sin[(mu, nu)];
            }
        }
        out
    }

    /// `P_eff′ = Im(P ∘ Θ̄) = Im(P)∘cos θ − Re(P)∘sin θ` — real ANTISYMMETRIC.
    ///
    /// The SECOND effective density of the full-operator route: under
    /// [`LondonPhaseModel::FullOperator`] a phased block is `Θ ∘ W` with `W`
    /// complex Hermitian, and
    /// `tr(P (Θ∘W)) = ⟨P_eff, Re W⟩_F + ⟨P_eff′, Im W⟩_F`
    /// ([`super::full_phase`]). Identically zero at `B = 0`
    /// (`Im P = 0`, `sin 0 = 0`), which is why the zero-field path is
    /// unaffected by its existence.
    pub fn effective_imaginary_density(&self, density: &ComplexMatrix) -> Matrix {
        let n = self.len();
        let mut out = Matrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                out[(mu, nu)] = density.im[(mu, nu)] * self.cos[(mu, nu)]
                    - density.re[(mu, nu)] * self.sin[(mu, nu)];
            }
        }
        out
    }

    /// `Θ ∘ (real + i·imaginary)` for two REAL blocks — the full-operator
    /// route's way back from the two real channels to one complex block.
    pub fn apply_pair(&self, real: &Matrix, imaginary: &Matrix) -> ComplexMatrix {
        let n = self.len();
        let mut out = ComplexMatrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                let (c, s) = (self.cos[(mu, nu)], self.sin[(mu, nu)]);
                let (re, im) = (real[(mu, nu)], imaginary[(mu, nu)]);
                out.re[(mu, nu)] = re * c - im * s;
                out.im[(mu, nu)] = re * s + im * c;
            }
        }
        out
    }

    /// `Θ ∘ X` for a real block `X` — the phased form of any pair-local
    /// operator.
    pub fn apply(&self, block: &Matrix) -> ComplexMatrix {
        let n = self.len();
        let mut out = ComplexMatrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                out.re[(mu, nu)] = block[(mu, nu)] * self.cos[(mu, nu)];
                out.im[(mu, nu)] = block[(mu, nu)] * self.sin[(mu, nu)];
            }
        }
        out
    }

    /// `Θ ∘ Y` for a COMPLEX block `Y` (used by `T^mag`, whose core is
    /// already complex).
    pub fn apply_complex(&self, block: &ComplexMatrix) -> ComplexMatrix {
        let n = self.len();
        let mut out = ComplexMatrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                let (c, s) = (self.cos[(mu, nu)], self.sin[(mu, nu)]);
                let (re, im) = (block.re[(mu, nu)], block.im[(mu, nu)]);
                out.re[(mu, nu)] = re * c - im * s;
                out.im[(mu, nu)] = re * s + im * c;
            }
        }
        out
    }

    /// The rigid-translation gauge `φ_μ = (1/2c) B·(R_μ × d)` of gate N1
    /// (theory §14).
    ///
    /// Exposed because the gate asserts a STATEMENT about this vector — that
    /// translating the molecule by `d` acts on every phased block as
    /// `D = diag(e^{iφ_μ})` — rather than merely re-running the calculation.
    pub fn translation_gauge(&self, displacement: [f64; 3]) -> Vec<f64> {
        let scale = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);
        self.ao_center
            .iter()
            .map(|r| {
                let cross = [
                    r[1] * displacement[2] - r[2] * displacement[1],
                    r[2] * displacement[0] - r[0] * displacement[2],
                    r[0] * displacement[1] - r[1] * displacement[0],
                ];
                scale
                    * (self.field[0] * cross[0]
                        + self.field[1] * cross[1]
                        + self.field[2] * cross[2])
            })
            .collect()
    }

    /// design §8.1 N2: `max_{μν} |Λ^{(α)}_full − Λ^{(α)}_Peierls|` over the
    /// three field axes, where `Λ^{(α)} = ∂S/∂B_α / i`.
    ///
    /// The Peierls evaluation replaces `⟨μ|r|ν⟩` by `R_mid S_μν` in
    /// `Λ^{(α)}_μν = (1/2c) (R_μν × ⟨μ|r|ν⟩)_α`, and
    /// `R_μν × R_mid = R_μ × R_ν` exactly — so this defect IS the
    /// Full-minus-Peierls difference of the convention, measured on the one
    /// block where the full London moments are available in closed form
    /// ([`super::giao::london_overlap_first_derivative`]).
    ///
    /// Reported, never used to correct anything: the shipped Hamiltonian is
    /// the Peierls one, and this number says how far that is from the full
    /// convention on the metric.
    pub fn peierls_vs_full_overlap_defect(
        &self,
        potential: &GeneratedSccPotential,
        overlap: &Matrix,
    ) -> Result<[f64; 3]> {
        let full = super::giao::london_overlap_first_derivative(potential)?;
        let scale = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);
        let n = self.len();
        let mut out = [0.0_f64; 3];
        for (axis, defect) in out.iter_mut().enumerate() {
            for mu in 0..n {
                for nu in 0..n {
                    let a = self.ao_center[mu];
                    let b = self.ao_center[nu];
                    let cross = [
                        a[1] * b[2] - a[2] * b[1],
                        a[2] * b[0] - a[0] * b[2],
                        a[0] * b[1] - a[1] * b[0],
                    ];
                    let peierls = scale * cross[axis] * overlap[(mu, nu)];
                    *defect = defect.max((full[axis][(mu, nu)] - peierls).abs());
                }
            }
        }
        Ok(out)
    }
}

/// Centre of every AO, expanded from the shell list.
fn ao_centers(potential: &GeneratedSccPotential) -> Vec<[f64; 3]> {
    let n = potential
        .shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    let mut centers = vec![[0.0; 3]; n];
    for shell in &potential.shells {
        for index in 0..shell.ao_count {
            centers[shell.ao_offset + index] = shell.center;
        }
    }
    centers
}

/// The `T^mag` model extension for ONE field, BEFORE the pair phase:
/// `t⁽¹⁾ + t⁽²⁾` of theory §14.
///
/// - `paramagnetic` is the REAL ANTISYMMETRIC `(1/2c) Σ_α B_α M_α` with
///   `M_α = Σ ε_αβγ ⟨μ|(r−R_mid)_β ∂_γ|ν⟩`
///   ([`super::giao::angular_momentum_matrices`], pair-midpoint origin).
///   `⟨μ|L_α|ν⟩ = −i M_α`, so `t⁽¹⁾ = −i · paramagnetic` — purely imaginary
///   and Hermitian.
/// - `diamagnetic` is the REAL SYMMETRIC Langevin block
///   `(1/8c²) Σ_αβ (|B|²δ_αβ − B_αB_β) ⟨μ|(r−R_mid)_α(r−R_mid)_β|ν⟩`,
///   from `(B×r')² = |B|²|r'|² − (B·r')²`.
#[derive(Clone, Debug)]
pub struct TmagBlocks {
    /// `(1/2c) B·M`, real antisymmetric. `t⁽¹⁾ = −i` times this.
    pub paramagnetic: Matrix,
    /// The Langevin block, real symmetric.
    pub diamagnetic: Matrix,
}

impl TmagBlocks {
    /// `t⁽¹⁾ + t⁽²⁾` as one complex Hermitian block.
    pub fn to_complex(&self) -> ComplexMatrix {
        ComplexMatrix {
            re: self.diamagnetic.clone(),
            im: self.paramagnetic.scaled(-1.0),
        }
    }
}

/// Build [`TmagBlocks`] for `field`.
///
/// This is the DECLARED MODEL EXTENSION of design §8.1 — it is added to
/// `H`, it is not implied by the London phase, and a caller sees which model
/// produced its number through [`MagneticModel`].
pub fn tmag_blocks(potential: &GeneratedSccPotential, field: [f64; 3]) -> Result<TmagBlocks> {
    let angular =
        super::giao::angular_momentum_matrices(potential, super::giao::MomentOrigin::PairMidpoint)?;
    let n = angular[0].nrows();
    let mut paramagnetic = Matrix::zeros(n, n);
    let scale = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);
    for (axis, block) in angular.iter().enumerate() {
        if field[axis] != 0.0 {
            paramagnetic.add_scaled_assign(block, scale * field[axis])?;
        }
    }

    let seconds = super::giao::pair_midpoint_second_moments(potential)?;
    let field_square = field[0] * field[0] + field[1] * field[1] + field[2] * field[2];
    let diamagnetic_scale = 1.0 / (8.0 * SPEED_OF_LIGHT_AU * SPEED_OF_LIGHT_AU);
    let mut diamagnetic = Matrix::zeros(n, n);
    for alpha in 0..3 {
        for beta in 0..3 {
            let weight = if alpha == beta {
                field_square - field[alpha] * field[beta]
            } else {
                -field[alpha] * field[beta]
            };
            if weight != 0.0 {
                diamagnetic.add_scaled_assign(&seconds[alpha][beta], diamagnetic_scale * weight)?;
            }
        }
    }
    Ok(TmagBlocks {
        paramagnetic,
        diamagnetic,
    })
}

/// The ACP projector CENTRES, one per projector row.
///
/// Mirrors the row enumeration of
/// `crate::integrals::build_acp_projector_overlap` (atom-major, then
/// projector shell, `spherical_shell_size(l)` rows each) and ASSERTS that the
/// reconstructed row count equals the stored projector-overlap's, so a drift
/// in either enumeration is an error rather than a silently mis-phased block.
fn acp_projector_centers(
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    rows: usize,
) -> Result<Vec<[f64; 3]>> {
    Ok(acp_projector_row_owners(potential, options, rows)?
        .into_iter()
        .map(|(_, center)| center)
        .collect())
}

/// [`acp_projector_centers`] with the OWNING ATOM of each projector row as
/// well as its position.
///
/// The geometry gradient needs both: the three-centre phase
/// `φ_{Pμ} = (1/2c) B·(R_P × R_μ)` differentiates with respect to the
/// projector's atom AND the AO's, so a row's position is not enough to say
/// which gradient component it lands on.
pub(crate) fn acp_projector_row_owners(
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    rows: usize,
) -> Result<Vec<(usize, [f64; 3])>> {
    let view = potential.parameters.gxtb();
    let mut centers = Vec::new();
    for (atom_index, atom) in potential.molecule.atoms().iter().enumerate() {
        for projector0 in 0..crate::parameters::G_XTB_MAX_SHELLS {
            let Ok(projector) =
                view.acp_projector_for_atom(atom.atomic_number, projector0, atom_index)
            else {
                continue;
            };
            let Ok(angular) = usize::try_from(projector.angular_momentum) else {
                continue;
            };
            if angular > options.max_angular_momentum
                || projector.exponent <= 0.0
                || !projector.exponent.is_finite()
                || !projector.level.is_finite()
                || projector.level.abs() <= 1.0e-14
            {
                continue;
            }
            for _ in 0..spherical_shell_size(angular) {
                centers.push((atom_index, atom.position));
            }
        }
    }
    if centers.len() != rows {
        return Err(GxtbError::InvalidInput(format!(
            "the finite-B ACP row-centre mirror produced {} rows but the stored projector \
             overlap has {rows}; the ACP projector enumeration in integrals::aux_build has \
             drifted from this mirror and the projector blocks would be phased against the \
             wrong centres",
            centers.len()
        )));
    }
    Ok(centers)
}

/// The per-term energy breakdown of a finite-`B` SCF, with the FIELD's
/// contribution named.
#[derive(Clone, Debug, PartialEq)]
pub struct MagneticFieldBreakdown {
    /// `tr(P_eff H_core)` — the `H0` (plus `H0`-anisotropy) energy.
    pub h0: f64,
    /// The charge-stage terms, under production's own names
    /// (`charge.first_onsite`, `charge.second`, `aes`, `charge.repulsion`,
    /// `charge.d4`, …).
    pub charge_terms: Vec<(String, f64)>,
    /// The London-phased ACP energy.
    pub acp: f64,
    /// The London-phased unified exchange energy.
    pub exchange: f64,
    /// `Re tr(P T^mag(B))` — the DECLARED MODEL EXTENSION's own energy. Zero
    /// by construction under [`MagneticModel::LondonPhaseInheritance`].
    pub tmag: f64,
    /// The g-xTB SPIN-POLARIZATION term. Structurally zero for a restricted
    /// reference (there is no magnetization to couple to).
    pub spin: f64,
    /// The SPIN-ZEEMAN energy `−(g_e μ_B/2)|B|(N_α − N_β)`
    /// ([`spin_zeeman_operator`]). Structurally zero for a restricted
    /// reference and under `include_spin_zeeman = false`.
    pub spin_zeeman: f64,
    /// The total electronic energy `E(B)`, on the footing of
    /// [`crate::scf::ScfResult::energy_electronic`].
    pub total: f64,
    /// `E(0)` from the SAME driver, when it was requested.
    pub zero_field_total: Option<f64>,
    /// `E(B) − E(0)` — THE FIELD'S CONTRIBUTION, the magnetic counterpart of
    /// `EnergyBreakdown::magnetic_orbital`. `None` when the zero-field
    /// reference was not requested (it is a second SCF, so it is opt-out).
    pub magnetic: Option<f64>,
}

/// A finite-`B` self-consistent field: the state, its energy breakdown, and
/// everything a consumer needs to know about how it was produced.
#[derive(Clone, Debug)]
pub struct MagneticFieldScf {
    /// The field (a.u.).
    pub field: [f64; 3],
    /// Which Hamiltonian — phase inheritance alone, or plus `T^mag`.
    pub model: MagneticModel,
    /// Which evaluation of the London phase.
    pub phase_model: LondonPhaseModel,
    /// The energy breakdown, with the field's contribution named.
    pub breakdown: MagneticFieldBreakdown,
    /// The converged complex Hermitian density.
    pub density: ComplexMatrix,
    /// The converged complex Hermitian Fock `H(B)`.
    pub fock: ComplexMatrix,
    /// The complex Hermitian ENERGY-WEIGHTED density of the converged
    /// solution, on the same occupations `density` carries — the Pulay force's
    /// `W`.
    ///
    /// On the OPEN-SHELL branch this is `W^α + W^β`, which is the object the
    /// Pulay leg `−Re tr(W dS(B)/dR)` contracts (production's real UHF path
    /// builds the same sum). The channels themselves are on
    /// [`Self::spin`], because the spin-Zeeman shift enters the two `ε` sets
    /// with opposite signs and the sum alone cannot show it.
    ///
    /// `Option` rather than a bare value because a future branch may not
    /// produce one; both shipped branches do.
    pub energy_weighted_density: Option<ComplexMatrix>,
    /// Orbital energies (real, ascending).
    pub orbital_energies: Vec<f64>,
    /// Whether the finite-`B` SCF met BOTH stop criteria (design §2.2).
    pub converged: bool,
    /// Cycles run.
    pub cycles: usize,
    /// Final commutator-residual RMS.
    pub residual: f64,
    /// Final `|ΔE|` between cycles.
    pub energy_delta: f64,
    /// Largest Hermiticity defect of `H(B)` over the iteration — a MEASURED
    /// number a caller asserts on (design §8.1 N3).
    pub hermiticity_defect: f64,
    /// design §8.1 N2: the Full-minus-Peierls defect of `∂S/∂B_α / i`, per
    /// axis.
    pub peierls_defect: [f64; 3],
    /// The MEASURED per-family size of the operator-valued phase's correction
    /// — `Some` only under [`LondonPhaseModel::FullOperator`], where it is the
    /// N2 diagnostic of the block families themselves rather than of the
    /// metric response alone.
    pub full_operator_defect: Option<FullOperatorDefect>,
    /// The two SPIN CHANNELS — `Some` only for an open-shell (UHF) reference.
    pub spin: Option<MagneticSpinChannels>,
    /// Solver and model warnings, propagated verbatim.
    pub warnings: Vec<String>,
}

/// The collinear open-shell finite-`B` state's spin-resolved outputs.
#[derive(Clone, Debug)]
pub struct MagneticSpinChannels {
    /// Electrons in the α (majority) channel.
    pub alpha_electrons: usize,
    /// Electrons in the β channel.
    pub beta_electrons: usize,
    /// The converged α density (complex Hermitian).
    pub alpha_density: ComplexMatrix,
    /// The converged β density.
    pub beta_density: ComplexMatrix,
    /// α orbital energies (real, ascending).
    pub alpha_orbital_energies: Vec<f64>,
    /// β orbital energies (real, ascending).
    pub beta_orbital_energies: Vec<f64>,
    /// Shell magnetization `m_A = pop_A(P^α) − pop_A(P^β)`.
    pub shell_magnetization: Vec<f64>,
    /// `W^α = Σ_i f_i ε^α_i C C†` — the α channel's ENERGY-WEIGHTED density,
    /// the Pulay force's `W` for that channel.
    ///
    /// The two are reported per channel and not only as the sum
    /// [`MagneticFieldScf::energy_weighted_density`] carries, because the
    /// SPIN-ZEEMAN shift sits inside `ε^α` and `ε^β` with OPPOSITE signs: the
    /// geometry gradient's Zeeman legs are read off these.
    pub alpha_energy_weighted_density: ComplexMatrix,
    /// `W^β`.
    pub beta_energy_weighted_density: ComplexMatrix,
}

impl MagneticSpinChannels {
    /// `⟨S_z⟩ = ½(N_α − N_β)` in units of `ħ` — the reference's own spin,
    /// which the spin-Zeeman term couples to.
    pub fn spin_z(&self) -> f64 {
        0.5 * (self.alpha_electrons as f64 - self.beta_electrons as f64)
    }

    /// The α/β HOMO–LUMO asymmetry
    /// `(ε^α_LUMO − ε^α_HOMO) − (ε^β_LUMO − ε^β_HOMO)`, or `None` when either
    /// channel has no virtual orbital.
    pub fn gap_asymmetry(&self) -> Option<f64> {
        let gap = |energies: &[f64], occupied: usize| -> Option<f64> {
            if occupied == 0 || occupied >= energies.len() {
                return None;
            }
            Some(energies[occupied] - energies[occupied - 1])
        };
        Some(
            gap(&self.alpha_orbital_energies, self.alpha_electrons)?
                - gap(&self.beta_orbital_energies, self.beta_electrons)?,
        )
    }
}

impl MagneticFieldScf {
    /// The energy `E(B)`.
    pub fn energy(&self) -> f64 {
        self.breakdown.total
    }
}

/// Everything a finite-`B` GEOMETRY GRADIENT needs out of ONE evaluation of
/// `H(B)` at a fixed density — the seeds of every adjoint leg, taken from the
/// SAME evaluation that produced the energy so the two cannot drift.
///
/// # Why the "real-slot Fock" is the object, and what it is
///
/// Under the pair-midpoint phase the Hamiltonian splits as
///
/// ```text
///   H(B) = Θ ∘ F_pl  +  H^ACP(B)  +  K_x(B)  +  T^mag(B) ,
/// ```
///
/// where `F_pl` is REAL SYMMETRIC and is exactly `∂E/∂P_eff`: the production
/// charge-stage Fock, plus `H0`, plus the dynamic-OFX `λ`-response AO
/// potential (the exchange's only dependence on `P_eff`, through the shell
/// charges). Every pair-local family sees the phase ONLY through `P_eff`, so
/// its whole phase derivative is
///
/// ```text
///   ∂E_pairlocal/∂θ_μν = F_pl,μν · P_eff′_μν ,
/// ```
///
/// because `∂P_eff/∂θ_μν = P_eff′_μν` termwise (differentiate
/// `P_eff = Re P ∘ cos θ + Im P ∘ sin θ`). The three families that are NOT of
/// the form `Θ ∘ (real block)` carry their own phase legs and their own seeds,
/// which is why they travel separately here.
#[derive(Clone, Debug)]
pub struct MagneticGeometrySeeds {
    /// `F_pl = ∂E/∂P_eff` — the REAL-slot Fock (module note above).
    pub pair_local_fock: Matrix,
    /// `P_eff = Re(P ∘ Θ̄)`, the real symmetric density production sees.
    pub effective_density: Matrix,
    /// `P_eff′ = Im(P ∘ Θ̄)`, real antisymmetric — the `∂/∂θ` of `P_eff`.
    pub effective_imaginary_density: Matrix,
    /// The pair-phase table the evaluation used.
    pub phase: LondonPhase,
    /// The SCC variables at `P_eff` (shell/atomic charges, AES moments).
    ///
    /// Crate-visible rather than `pub`: `GeneratedSccVariables` is an internal
    /// seam of the SCC stage, and re-exporting it here would widen it.
    pub(crate) variables: GeneratedSccVariables,
    /// The phased exchange's geometry adjoints — `None` when the state has no
    /// unified exchange (a structural statement, not a deferral).
    pub exchange: Option<MagneticExchangeSeeds>,
    /// `t⁽¹⁾ + t⁽²⁾` BEFORE the pair phase, `None` under
    /// [`MagneticModel::LondonPhaseInheritance`] (the extension switched off,
    /// so there is no block and no leg — a structural zero).
    pub tmag: Option<TmagBlocks>,
    /// The London-phased ACP projector rows, `None` when the state has no ACP.
    pub acp: Option<PhasedAcpProjectors>,
    /// The phased ACP energy `Re tr(P H^ACP(B))` of this evaluation.
    pub acp_energy: f64,
    /// `E(B)` at this density, from the same evaluation (the SCF's electronic
    /// footing).
    pub energy: f64,
    /// The OPEN-SHELL half — `None` for a restricted evaluation, where the
    /// single [`Self::pair_local_fock`] describes the whole pair-local
    /// derivative.
    pub spin: Option<MagneticSpinSeeds>,
    /// The second operator channel of [`LondonPhaseModel::FullOperator`],
    /// `None` under the pair-midpoint phase.
    pub full_operator: Option<MagneticOperatorSeeds>,
}

/// The seeds that only the operator-valued London phase has.
///
/// Its pair-local energy depends on BOTH effective densities,
/// `E = ⟨P_eff, Re W⟩ + ⟨P_eff′, Im W⟩ + …`, so there is a second real-slot
/// Fock `F^I = ∂E/∂P_eff′` next to [`MagneticGeometrySeeds::pair_local_fock`],
/// and with `∂P_eff′/∂θ = −P_eff` the pair-local phase adjoint is
/// `F^R ∘ P_eff′ − F^I ∘ P_eff`. The operator factors `W` themselves move with
/// the nuclei. Their energy adjoint is the shell-potential map
/// [`Self::shell_map`] applied to the effective densities, the multipole
/// potentials, and the exchange and ACP adjoints of the common seeds.
#[derive(Clone, Debug)]
pub struct MagneticOperatorSeeds {
    /// `F^I = ∂E/∂P_eff′`, real antisymmetric, of the shared pair-local part.
    pub imaginary_fock: Matrix,
    /// `∂E/∂P_eff′^σ` for the two spin channels of an open-shell evaluation.
    pub spin_imaginary_focks: Option<[Matrix; 2]>,
    /// The operator factors `W` of this evaluation.
    pub blocks: FullOperatorBlocks,
    /// `C_μν`, with `C ∘ W^S` the shared shell-potential Fock.
    pub(crate) shell_map: Matrix,
    /// The α and β spin-polarization counterparts of [`Self::shell_map`].
    pub(crate) spin_shell_maps: Option<[Matrix; 2]>,
    /// Atomic multipole potentials acting on the AES moment factors.
    pub(crate) aes_potentials: Vec<crate::formula::AesAtomicMultipolePotential>,
    /// Shell magnetization from both operator channels.
    pub(crate) shell_magnetization: Option<Vec<f64>>,
}

/// Add `−½(v_μ + v_ν)`, the coefficient of the metric in a shell-potential
/// Fock.
fn add_shell_map(map: &mut Matrix, ao_shell: &[usize], shell: &[f64]) -> Result<()> {
    let n = map.nrows();
    let ones = Matrix::from_vec(n, n, vec![1.0; n * n])?;
    crate::scf::add_shell_potential_to_ao(map, &ones, ao_shell, shell)
}

/// `∂E_x/∂λ` with the onsite `RI` channel folded onto its diagonal.
fn folded_lambda_adjoint(
    inputs: &crate::magnetic::scf_complex::ExchangeInputs,
    exchange: &crate::magnetic::scf_complex::ComplexExchange,
) -> Matrix {
    let mut out = exchange.lambda_adjoint.clone();
    for (shell, &lang) in inputs.shell_angular.iter().enumerate() {
        out[(shell, shell)] += exchange.ri_adjoint[shell] / (2.0 * (2.0 * lang + 1.0));
    }
    out
}

/// The charge stage read as a linear map on the operator factors: the shell
/// potentials as a Hadamard coefficient of the metric, and the multipole
/// potentials.
fn charge_stage_maps(
    potential: &mut GeneratedSccPotential,
    variables: &GeneratedSccVariables,
) -> Result<(Matrix, Vec<crate::formula::AesAtomicMultipolePotential>)> {
    let n = potential.overlap.nrows();
    let ones = Matrix::from_vec(n, n, vec![1.0; n * n])?;
    let stage = potential.charge_stage(variables, false)?;
    let mut map = Matrix::zeros(n, n);
    let mut multipoles = Vec::new();
    for operation in stage.ops {
        match operation {
            crate::integrals::ChargeFockOp::ShellPopulationPotential { potential: shell } => {
                crate::scf::add_shell_population_potential_to_ao(
                    &mut map, &ones, &potential.ao_shell, &shell,
                )?;
            }
            crate::integrals::ChargeFockOp::AesMultipoleFock { potential: aes, .. } => {
                multipoles.push(aes);
            }
            crate::integrals::ChargeFockOp::DumpOnly { .. } => {}
        }
    }
    if potential.use_population_sign_for_charge_potential_ao_mapping {
        crate::scf::add_shell_population_potential_to_ao(
            &mut map, &ones, &potential.ao_shell, &stage.shell_potential,
        )?;
    } else {
        crate::scf::add_shell_potential_to_ao(
            &mut map, &ones, &potential.ao_shell, &stage.shell_potential,
        )?;
    }
    Ok((map, multipoles))
}

/// The COLLINEAR OPEN-SHELL half of [`MagneticGeometrySeeds`].
///
/// # Why one real-slot Fock is not enough, and what replaces it
///
/// The restricted identity `∂E_pairlocal/∂θ_μν = F_pl,μν P_eff′_μν` follows
/// from `P_eff` being the ONLY way the phase reaches a pair-local family. An
/// open-shell state has THREE effective densities — `P_eff` (the charge stage,
/// `H0`, the `λ` response), `P_eff^α` and `P_eff^β` (the spin-polarization
/// shell potential and the spin-Zeeman block) — so the chain rule is
///
/// ```text
///   ∂E_pairlocal/∂θ_μν = Σ_σ F^σ_pl,μν · P_eff′^σ_μν ,
///   F^σ_pl := ∂E/∂P_eff^σ = F_shared + V^σ_spin ± h_Zeeman ,
/// ```
///
/// which collapses to the restricted form when the two channels are equal
/// (`Σ_σ F ∘ P_eff′^σ = F ∘ P_eff′`) — mathematically, not bitwise, because
/// the sum is taken in a different order.
///
/// # The spin-Zeeman block is not a constant shift
///
/// `h^α = −(g_e μ_B/2)|B| · S(B)` is a MULTIPLE OF THE PHASED METRIC
/// ([`spin_zeeman_operator`]), so it enters the geometry derivative twice and
/// with opposite signs:
///
/// - EXPLICITLY, as `shift·⟨P_eff^α − P_eff^β, ∂S/∂R⟩` plus its own
///   `∂θ/∂R` leg (the `± h` rows of `F^σ_pl` above);
/// - IMPLICITLY, through `W`: the shift is inside every `ε^σ`, so
///   `W = W^α + W^β` carries `shift·(P^α − P^β)` and the Pulay leg
///   `−⟨W_eff, ∂S/∂R⟩` carries its negative.
///
/// The two cancel EXACTLY, which is the statement that
/// `E_Z = shift·(N_α − N_β)` is geometry-independent. That is exactly why the
/// term is dangerous: an implementation that keeps the Pulay half (which the
/// solver produces whether or not anyone asked for it) and drops the explicit
/// half is wrong by the full size of the leg while still passing translational
/// invariance, the sum rule and the `B = 0` reduction. Both halves are
/// therefore built explicitly and MEASURED against each other
/// (`MagneticGradient::zeeman_integral_leg` / `zeeman_pulay_leg`).
#[derive(Clone, Debug)]
pub struct MagneticSpinSeeds {
    /// `F^α_pl = ∂E/∂P_eff^α` — the α channel's FULL real-slot Fock, the
    /// shared pair-local part included.
    pub alpha_pair_local_fock: Matrix,
    /// `F^β_pl = ∂E/∂P_eff^β`.
    pub beta_pair_local_fock: Matrix,
    /// `P_eff^α = Re(P^α ∘ Θ̄)`.
    pub alpha_effective_density: Matrix,
    /// `P_eff^β = Re(P^β ∘ Θ̄)`.
    pub beta_effective_density: Matrix,
    /// `P_eff′^α = Im(P^α ∘ Θ̄)`, real antisymmetric.
    pub alpha_effective_imaginary_density: Matrix,
    /// `P_eff′^β = Im(P^β ∘ Θ̄)`.
    pub beta_effective_imaginary_density: Matrix,
    /// The spin-Zeeman shift on the α channel, `−(g_e μ_B/2)|B|`. `None` when
    /// [`MagneticFieldOptions::include_spin_zeeman`] is off — a STRUCTURAL
    /// zero (there is no block), not a dropped term.
    pub zeeman_shift: Option<f64>,
    /// The g-xTB SPIN-POLARIZATION energy of this evaluation.
    pub spin_energy: f64,
    /// The SPIN-ZEEMAN energy `shift·(N_α − N_β)` of this evaluation.
    pub zeeman_energy: f64,
    /// `E_x[P^α]` — the α channel's own phased exchange energy, BEFORE the
    /// open-shell combination `E_x = 2(E_x[P^α] + E_x[P^β])`. Reported so a
    /// reader can see the combination rather than take it on trust; `0.0` when
    /// the state has no unified exchange.
    pub alpha_exchange_energy: f64,
    /// `E_x[P^β]`.
    pub beta_exchange_energy: f64,
}

/// The exchange half of [`MagneticGeometrySeeds`].
#[derive(Clone, Debug)]
pub struct MagneticExchangeSeeds {
    /// `∂E_x/∂(Re S(B)) + i ∂E_x/∂(Im S(B))`.
    pub overlap: ComplexMatrix,
    /// `∂E_x/∂γ_ab`, shell-resolved.
    pub gamma: Matrix,
    /// `∂E_x/∂κ_AB`, atom-resolved.
    pub bocorr: Matrix,
    /// `∂E_x/∂λ_ab` with the `RI` channel already folded onto the diagonal, in
    /// the SAME combination `calculator::assembly` folds it.
    pub lambda_total: Matrix,
    /// The dynamic-OFX `λ`-response SHELL potential — the `∂E_x/∂q_shell` the
    /// Mulliken overlap-response leg contracts.
    pub shell_response: Vec<f64>,
    /// The phased exchange energy of this evaluation.
    pub energy: f64,
}

/// The finite-`B` Fock builder: the `P_eff` route for every pair-local term,
/// the complex route for the exchange and the ACP, plus `T^mag`.
struct MagneticFock<'a> {
    /// A clone with the exchange and ACP channels REMOVED, so the pair-local
    /// part can be taken from production untouched and the two complex
    /// families added exactly once.
    ///
    /// Under [`LondonPhaseModel::FullOperator`] this clone additionally carries
    /// the REAL channel of the operator factor (`overlap = Re W^S`, AES cache
    /// `Re W^{AES}`), so the production call it makes is the `⟨P_eff, Re W⟩`
    /// leg of the two-contraction identity.
    pair_local: GeneratedSccPotential,
    /// [`LondonPhaseModel::FullOperator`] only: the same clone with the
    /// IMAGINARY channel of the operator factor installed, for the
    /// `⟨P_eff′, Im W⟩` leg.
    pair_local_imaginary: Option<GeneratedSccPotential>,
    /// The full potential, for the (charge-dependent) exchange kernel inputs
    /// and the ACP projector overlap.
    full: &'a GeneratedSccPotential,
    h_core: Matrix,
    /// [`LondonPhaseModel::FullOperator`] only: the midpoint-referred operator
    /// factors `W` of every block family.
    full_operator: Option<FullOperatorBlocks>,
    phase: LondonPhase,
    /// `S(B)` — `Θ ∘ S` under the Peierls evaluation, `Θ ∘ W^S` under the full
    /// operator one. Field-fixed, so it is built once instead of per cycle.
    metric: ComplexMatrix,
    tmag: ComplexMatrix,
    /// `t⁽¹⁾ + t⁽²⁾` BEFORE the phase — the same blocks [`Self::tmag`] is the
    /// phased form of, kept because the geometry gradient differentiates the
    /// UNPHASED cores and the phase separately. `None` when the declared
    /// extension is switched off, which is a structural zero and not a
    /// dropped term.
    tmag_blocks: Option<TmagBlocks>,
    acp: Option<PhasedAcpProjectors>,
    /// The last breakdown, kept so the converged cycle's per-term energies
    /// can be reported without a re-evaluation at a different density.
    last: Option<TermEnergies>,
    /// The last SCC variables (full-operator route only), so the per-term
    /// breakdown is taken at the SAME two-contraction populations the
    /// iteration used rather than at a re-derived single-contraction set.
    last_variables: Option<GeneratedSccVariables>,
    /// Whether to record [`MagneticGeometrySeeds`]. `false` on the SCF
    /// iteration — the extra exchange backward sweep is not paid for per cycle
    /// — and `true` for the single evaluation a geometry gradient makes. It
    /// selects a DIFFERENT ENTRY POINT into the exchange, not a different
    /// exchange: the two agree bitwise on energy, Fock and `λ`/`RI`
    /// (`the_complex_exchange_geometry_adjoints_reduce_to_production_bitwise_at_zero_field`).
    collect_geometry: bool,
    /// The seeds of the last evaluation, when they were asked for.
    geometry: Option<MagneticGeometrySeeds>,
}

#[derive(Clone, Debug, Default)]
struct TermEnergies {
    h0: f64,
    acp: f64,
    exchange: f64,
    tmag: f64,
}

impl ComplexFockBuilder for MagneticFock<'_> {
    fn energy_and_fock(&mut self, density: &ComplexMatrix) -> Result<(f64, ComplexMatrix)> {
        if self.full_operator.is_some() {
            return self.full_operator_energy_and_fock(density);
        }
        self.peierls_energy_and_fock(density)
    }
}

impl MagneticFock<'_> {
    /// The PAIR-MIDPOINT (Peierls) Hamiltonian: the `P_eff` route for every
    /// pair-local term, the complex route for the exchange and the ACP, plus
    /// `T^mag`.
    fn peierls_energy_and_fock(&mut self, density: &ComplexMatrix) -> Result<(f64, ComplexMatrix)> {
        let n = density.nrows();
        let effective = self.phase.effective_real_density(density);

        // (1) Every PAIR-LOCAL term, from production, at P_eff. The clone has
        //     no exchange and no ACP, so this is exactly the charge stage.
        //     `nonlinear_energy_and_fock` (not the `_breakdown` form) is the
        //     call the production SCF makes, so the zero-field reduction is
        //     bit-identical to production's own numbers rather than to a
        //     diagnostic variant of them.
        let (pair_local_energy, pair_local_fock) =
            self.pair_local.nonlinear_energy_and_fock(&effective)?;
        // The SCC variables (shell charges, atomic charges, AES multipoles)
        // depend on the density and the overlap only, so the stripped clone
        // returns exactly what the full potential would; the exchange `λ`
        // below needs them and production computes them from the same call.
        let variables = self.pair_local.scc_variables_from_density(&effective)?;

        // Accumulation order below mirrors
        // `nonlinear_energy_and_fock_inner_with_variables` exactly (charge
        // stage, ACP, exchange, the OFX lambda-response shell potential) so
        // the zero-field reduction is bit-identical, not merely close.
        let mut energy = pair_local_energy;
        let mut fock = self.phase.apply(&pair_local_fock);

        // (2) ACP — a THREE-centre phase, so genuinely complex.
        let acp_energy = match &self.acp {
            Some(projectors) => {
                let hamiltonian = projectors.hamiltonian();
                let acp_energy = density.trace_product_real(&hamiltonian)?;
                energy += acp_energy;
                fock.add_assign(&hamiltonian)?;
                acp_energy
            }
            None => 0.0,
        };

        // The REAL-SLOT Fock `F_pl = ∂E/∂P_eff` accumulates alongside, in a
        // buffer nothing else reads, so recording it cannot move an f64 word of
        // the Hamiltonian. It is the seed of the pair-local PHASE leg of the
        // geometry gradient ([`MagneticGeometrySeeds`]).
        let mut real_slot = if self.collect_geometry {
            Some(pair_local_fock.clone())
        } else {
            None
        };

        // (3) The unified exchange with every `S` slot phased.
        let mut exchange_seeds = None;
        let exchange_energy = match exchange_inputs(self.full, &variables.shell_charges) {
            Some(inputs) => {
                let overlap = &self.metric;
                let evaluate = if self.collect_geometry {
                    crate::magnetic::scf_complex::complex_unified_exchange_with_geometry_adjoints
                } else {
                    complex_unified_exchange
                };
                let exchange = evaluate(
                    density,
                    overlap,
                    &inputs.kernel.g_shell,
                    &inputs.kernel.k_atom,
                    &inputs.kernel.shell_lambda,
                    &inputs.kernel.ri,
                    &self.full.ao_shell,
                    &inputs.kernel.ao_atom,
                )?;
                energy += exchange.energy;
                fock.add_assign(&exchange.fock)?;
                // The dynamic-OFX lambda response is a SHELL POTENTIAL, i.e.
                // pair-local, so it is phased like every other one.
                let vsh = exchange_lambda_response_potential(&inputs, &exchange);
                let mut vsh_ao = Matrix::zeros(n, n);
                crate::scf::add_shell_potential_to_ao(
                    &mut vsh_ao,
                    &self.full.overlap,
                    &self.full.ao_shell,
                    &vsh,
                )?;
                fock.add_assign(&self.phase.apply(&vsh_ao))?;
                if let (Some(slot), Some(geometry)) =
                    (real_slot.as_mut(), exchange.geometry.as_ref())
                {
                    slot.add_assign(&vsh_ao)?;
                    // The `RI` channel folded onto the `λ` diagonal exactly as
                    // `calculator::assembly` folds it, so the gradient leg
                    // contracts the same object production's does.
                    let mut lambda_total = exchange.lambda_adjoint.clone();
                    for (shell, &lang) in inputs.shell_angular.iter().enumerate() {
                        lambda_total[(shell, shell)] +=
                            exchange.ri_adjoint[shell] / (2.0 * (2.0 * lang + 1.0));
                    }
                    exchange_seeds = Some(MagneticExchangeSeeds {
                        overlap: geometry.overlap.clone(),
                        gamma: geometry.gamma.clone(),
                        bocorr: geometry.bocorr.clone(),
                        lambda_total,
                        shell_response: vsh,
                        energy: exchange.energy,
                    });
                }
                exchange.energy
            }
            None => 0.0,
        };

        // (4) H0 (+ anisotropy), pair-local.
        let h0_energy = effective.trace_product(&self.h_core)?;
        let mut total = self.phase.apply(&self.h_core);
        total.add_assign(&fock)?;

        // (5) The DECLARED MODEL EXTENSION.
        let tmag_energy = density.trace_product_real(&self.tmag)?;
        total.add_assign(&self.tmag)?;

        let total_energy = h0_energy + energy + tmag_energy;
        self.last = Some(TermEnergies {
            h0: h0_energy,
            acp: acp_energy,
            exchange: exchange_energy,
            tmag: tmag_energy,
        });
        if let Some(mut slot) = real_slot {
            slot.add_assign(&self.h_core)?;
            self.geometry = Some(MagneticGeometrySeeds {
                pair_local_fock: slot,
                effective_density: effective,
                effective_imaginary_density: self.phase.effective_imaginary_density(density),
                phase: self.phase.clone(),
                variables,
                exchange: exchange_seeds,
                tmag: self.tmag_blocks.clone(),
                acp: self.acp.clone(),
                acp_energy,
                energy: total_energy,
                spin: None,
                full_operator: None,
            });
        }
        Ok((total_energy, total))
    }
}

impl MagneticFock<'_> {
    /// The SCC variables of the FULL-OPERATOR route: the two-contraction
    /// populations and AES multipoles.
    ///
    /// Both are LINEAR in `(density, block)`, so
    /// `⟨P, Θ∘W⟩ = ⟨P_eff, Re W⟩ + ⟨P_eff′, Im W⟩` applies term by term and
    /// the two legs simply ADD:
    ///
    /// - populations: production's own `mulliken_shell_charges` twice — once
    ///   with the reference populations against `(P_eff, Re W^S)`, once with a
    ///   ZERO reference against `(P_eff′, Im W^S)` so the reference is counted
    ///   exactly once and the second call contributes `−pop′`;
    /// - AES atomic dipoles/quadrupoles: production's own
    ///   `build_aes_atomic_multipoles` twice, on the `Re`/`Im` moment caches;
    ///   the traceless quadrupole combination is linear, so adding the two
    ///   outputs is exact.
    ///
    /// Nothing about the g-xTB charge functional is re-derived — production is
    /// entered at these variables unchanged.
    fn full_operator_variables(
        &self,
        effective: &Matrix,
        effective_imaginary: &Matrix,
    ) -> Result<GeneratedSccVariables> {
        Self::assemble_full_operator_variables(
            &self.pair_local,
            self.pair_local_imaginary.as_ref().expect("full London imaginary channel"),
            effective,
            effective_imaginary,
        )
    }

    fn assemble_full_operator_variables(
        potential: &GeneratedSccPotential,
        imag: &GeneratedSccPotential,
        effective: &Matrix,
        effective_imaginary: &Matrix,
    ) -> Result<GeneratedSccVariables> {
        let shell_count = potential.reference_shell_populations.len();
        let real_charges = crate::scf::mulliken_shell_charges(
            &potential.reference_shell_populations,
            effective,
            &potential.overlap,
            &potential.ao_shell,
        )?;
        let imaginary_charges = crate::scf::mulliken_shell_charges(
            &vec![0.0; shell_count],
            effective_imaginary,
            &imag.overlap,
            &potential.ao_shell,
        )?;
        let shell_charges: Vec<f64> = real_charges
            .iter()
            .zip(imaginary_charges.iter())
            .map(|(a, b)| a + b)
            .collect();
        let nat = potential.molecule.len();
        let atomic_charges =
            crate::scf::mulliken_atomic_charges(&shell_charges, &potential.shell_atoms, nat)?;

        let mut variables = GeneratedSccVariables {
            shell_charges,
            atomic_charges,
            dipoles: vec![[0.0; 3]; nat],
            quadrupoles: vec![[[0.0; 3]; 3]; nat],
        };
        if let Some(parameters) = &potential.aes_multipole_parameters
            && potential.aes_enabled
        {
            let channels = [
                (potential, effective, AesMomentParity::Symmetric),
                (imag, effective_imaginary, AesMomentParity::Antisymmetric),
            ];
            for (channel, density, parity) in channels {
                let moments = build_aes_atomic_multipoles_with_parity(
                    parameters, &potential.molecule, &potential.shells,
                    channel.aes_moment_block_cache.as_ref().expect("full London AES moments"),
                    density, &variables.atomic_charges, parity,
                )?;
                for (target, moment) in variables.dipoles.iter_mut().zip(&moments.dipoles) {
                    for (entry, value) in target.iter_mut().zip(moment) {
                        *entry += value;
                    }
                }
                for (target, moment) in variables.quadrupoles.iter_mut().zip(&moments.quadrupoles) {
                    for (row, source) in target.iter_mut().zip(moment) {
                        for (entry, value) in row.iter_mut().zip(source) {
                            *entry += value;
                        }
                    }
                }
            }
        }
        Ok(variables)
    }

    /// The FULL-OPERATOR Hamiltonian.
    ///
    /// Same term order as [`Self::peierls_energy_and_fock`], with every
    /// pair-local family entered TWICE — once per real channel of the operator
    /// factor `W` — and recombined as `Θ ∘ (F_re + i F_im)`. The Fock's
    /// Hermiticity is the live check on that recombination: a channel mixed up
    /// (or an antisymmetric block silently symmetrized inside a production
    /// assembly) makes `Im H(B)` symmetric, and the SCF asserts Hermiticity
    /// rather than symmetrizing.
    fn full_operator_energy_and_fock(
        &mut self,
        density: &ComplexMatrix,
    ) -> Result<(f64, ComplexMatrix)> {
        let n = density.nrows();
        let effective = self.phase.effective_real_density(density);
        let effective_imaginary = self.phase.effective_imaginary_density(density);
        let imaginary_channel = self.pair_local_imaginary.as_mut()
            .expect("the full-operator route carries an imaginary-channel clone");
        let (mut energy, mut slots, variables) = Self::full_operator_charge_stage(
            &mut self.pair_local, imaginary_channel, &effective, &effective_imaginary,
        )?;
        let mut fock = self.phase.apply_pair(&slots[0], &slots[1]);
        let mut maps = if self.collect_geometry {
            Some(charge_stage_maps(&mut self.pair_local, &variables)?)
        } else {
            None
        };
        let mut exchange_seeds = None;

        // (2) ACP — the three-centre phase times the operator factor `W^V`.
        let acp_energy = match &self.acp {
            Some(projectors) => {
                let hamiltonian = projectors.hamiltonian();
                let acp_energy = density.trace_product_real(&hamiltonian)?;
                energy += acp_energy;
                fock.add_assign(&hamiltonian)?;
                acp_energy
            }
            None => 0.0,
        };

        // (3) The unified exchange, with `S(B) = Θ ∘ W^S` in every slot.
        let exchange_energy = match exchange_inputs(self.full, &variables.shell_charges) {
            Some(inputs) => {
                let evaluate = if self.collect_geometry {
                    crate::magnetic::scf_complex::complex_unified_exchange_with_geometry_adjoints
                } else {
                    complex_unified_exchange
                };
                let exchange = evaluate(
                    density,
                    &self.metric,
                    &inputs.kernel.g_shell,
                    &inputs.kernel.k_atom,
                    &inputs.kernel.shell_lambda,
                    &inputs.kernel.ri,
                    &self.full.ao_shell,
                    &inputs.kernel.ao_atom,
                )?;
                energy += exchange.energy;
                fock.add_assign(&exchange.fock)?;
                // The dynamic-OFX lambda response is a SHELL POTENTIAL, so it
                // maps through the metric — which is now the complex `W^S`,
                // hence one AO map per channel.
                let vsh = exchange_lambda_response_potential(&inputs, &exchange);
                let blocks = self.full_operator.as_ref().expect("full-operator route");
                let mut vsh_re = Matrix::zeros(n, n);
                crate::scf::add_shell_potential_to_ao(
                    &mut vsh_re,
                    &blocks.overlap.re,
                    &self.full.ao_shell,
                    &vsh,
                )?;
                let mut vsh_im = Matrix::zeros(n, n);
                crate::scf::add_shell_potential_to_ao(
                    &mut vsh_im,
                    &blocks.overlap.im,
                    &self.full.ao_shell,
                    &vsh,
                )?;
                fock.add_assign(&self.phase.apply_pair(&vsh_re, &vsh_im))?;
                if let (Some((map, _)), Some(geometry)) =
                    (maps.as_mut(), exchange.geometry.as_ref())
                {
                    slots[0].add_assign(&vsh_re)?;
                    slots[1].add_assign(&vsh_im)?;
                    add_shell_map(map, &self.full.ao_shell, &vsh)?;
                    exchange_seeds = Some(MagneticExchangeSeeds {
                        overlap: geometry.overlap.clone(),
                        gamma: geometry.gamma.clone(),
                        bocorr: geometry.bocorr.clone(),
                        lambda_total: folded_lambda_adjoint(&inputs, &exchange),
                        shell_response: vsh,
                        energy: exchange.energy,
                    });
                }
                exchange.energy
            }
            None => 0.0,
        };

        // (4) H0 = prefactor ∘ S̃(B), i.e. `Θ ∘ W^{H0}`.
        let h_core = self
            .full_operator
            .as_ref()
            .expect("full-operator route")
            .h_core
            .clone();
        let h0_energy =
            effective.trace_product(&h_core.re)? + effective_imaginary.trace_product(&h_core.im)?;
        let mut total = self.phase.apply_complex(&h_core);
        total.add_assign(&fock)?;

        // (5) The DECLARED MODEL EXTENSION, unchanged by the phase model
        //     (theory §14 defines it as `Θ ∘ (t⁽¹⁾+t⁽²⁾)`).
        let tmag_energy = density.trace_product_real(&self.tmag)?;
        total.add_assign(&self.tmag)?;

        let total_energy = h0_energy + energy + tmag_energy;
        self.last = Some(TermEnergies {
            h0: h0_energy,
            acp: acp_energy,
            exchange: exchange_energy,
            tmag: tmag_energy,
        });
        if let Some((shell_map, aes_potentials)) = maps {
            let [mut real, mut imaginary_fock] = slots;
            real.add_assign(&h_core.re)?;
            imaginary_fock.add_assign(&h_core.im)?;
            self.geometry = Some(MagneticGeometrySeeds {
                pair_local_fock: real,
                effective_density: effective,
                effective_imaginary_density: effective_imaginary,
                phase: self.phase.clone(),
                variables: variables.clone(),
                exchange: exchange_seeds,
                tmag: self.tmag_blocks.clone(),
                acp: self.acp.clone(),
                acp_energy,
                energy: total_energy,
                spin: None,
                full_operator: Some(MagneticOperatorSeeds {
                    imaginary_fock,
                    spin_imaginary_focks: None,
                    blocks: self.full_operator.clone().expect("full-operator route"),
                    shell_map,
                    spin_shell_maps: None,
                    aes_potentials,
                    shell_magnetization: None,
                }),
            });
        }
        self.last_variables = Some(variables);
        Ok((total_energy, total))
    }

    fn full_operator_charge_stage(
        real: &mut GeneratedSccPotential,
        imaginary: &mut GeneratedSccPotential,
        effective: &Matrix,
        effective_imaginary: &Matrix,
    ) -> Result<(f64, [Matrix; 2], GeneratedSccVariables)> {
        let variables = Self::assemble_full_operator_variables(real, imaginary, effective, effective_imaginary)?;
        let real = real.nonlinear_energy_and_fock_inner_with_variables(effective, &variables, false)?;
        let imaginary = imaginary.nonlinear_energy_and_fock_with_aes_parity(
            effective_imaginary, &variables, false, AesMomentParity::Antisymmetric,
        )?;
        Ok((real.energy, [real.fock, imaginary.fock], variables))
    }

    /// The CHARGE-STAGE per-term energies at a converged density, under
    /// production's own term names.
    ///
    /// A separate call (and a separate evaluation) on purpose: the SCF loop
    /// runs the `collect_terms = false` path production runs, so nothing in
    /// the iteration depends on the diagnostic bookkeeping.
    fn charge_term_energies(&mut self, density: &ComplexMatrix) -> Result<Vec<(String, f64)>> {
        let effective = self.phase.effective_real_density(density);
        let breakdown = match self.last_variables.clone() {
            // Full-operator route: the variables the iteration actually used
            // (two contractions), never a re-derived single-contraction set.
            Some(variables) => self
                .pair_local
                .nonlinear_energy_and_fock_inner_with_variables(&effective, &variables, true)?,
            None => self
                .pair_local
                .nonlinear_energy_fock_breakdown(&effective)?,
        };
        Ok(breakdown
            .energy_terms
            .iter()
            .map(|term| (term.name.clone(), term.energy))
            .collect())
    }
}

/// The COLLINEAR OPEN-SHELL finite-`B` Fock builder.
///
/// Term for term the complex sibling of
/// `integrals::build_generated_unrestricted_focks_impl`, in the same order:
/// the charge stage at the TOTAL effective density (shared by both channels),
/// the ACP, the unified exchange in its open-shell combination
/// `−K[P] + 2K[P^σ]`, the spin-polarization term, `H0`, `T^mag`, and the
/// spin-Zeeman shift. Everything pair-local goes through the `P_eff` theorem
/// exactly as the restricted builder does; nothing is re-derived.
struct MagneticUnrestrictedFock<'a> {
    pair_local: GeneratedSccPotential,
    pair_local_imaginary: Option<GeneratedSccPotential>,
    full: &'a GeneratedSccPotential,
    h_core: Matrix,
    full_operator: Option<FullOperatorBlocks>,
    phase: LondonPhase,
    metric: ComplexMatrix,
    tmag: ComplexMatrix,
    /// `t⁽¹⁾ + t⁽²⁾` BEFORE the phase, kept for the same reason the restricted
    /// builder keeps it: the geometry gradient differentiates the UNPHASED
    /// cores and the phase separately.
    tmag_blocks: Option<TmagBlocks>,
    acp: Option<PhasedAcpProjectors>,
    /// The α-channel spin-Zeeman operator (`None` when switched off).
    zeeman: Option<ComplexMatrix>,
    /// The α-channel spin-Zeeman SHIFT `−(g_e μ_B/2)|B|` — the scalar
    /// [`Self::zeeman`] is `shift · S(B)` for. Carried separately because the
    /// geometry gradient contracts the shift against `∂S/∂R` and `∂θ/∂R`, and
    /// recovering it by dividing the operator by the metric would be a
    /// division by the metric's zeros.
    zeeman_shift: Option<f64>,
    last: Option<UnrestrictedTermEnergies>,
    last_variables: Option<GeneratedSccVariables>,
    /// Whether to record [`MagneticGeometrySeeds`] — `false` on the SCF
    /// iteration, `true` for the single evaluation a geometry gradient makes.
    collect_geometry: bool,
    /// The seeds of the last evaluation, when they were asked for.
    geometry: Option<MagneticGeometrySeeds>,
}

#[derive(Clone, Debug, Default)]
struct UnrestrictedTermEnergies {
    h0: f64,
    acp: f64,
    exchange: f64,
    tmag: f64,
    spin: f64,
    zeeman: f64,
    magnetization: Vec<f64>,
}

impl ComplexUnrestrictedFockBuilder for MagneticUnrestrictedFock<'_> {
    fn energy_and_focks(
        &mut self,
        alpha: &ComplexMatrix,
        beta: &ComplexMatrix,
    ) -> Result<(f64, ComplexMatrix, ComplexMatrix)> {
        if self.full_operator.is_some() {
            return self.operator_energy_and_focks(alpha, beta);
        }
        let n = alpha.nrows();
        let mut total = alpha.clone();
        total.add_assign(beta)?;
        let effective = self.phase.effective_real_density(&total);
        let effective_alpha = self.phase.effective_real_density(alpha);
        let effective_beta = self.phase.effective_real_density(beta);

        // (1) The charge stage, at the TOTAL effective density — identical for
        //     the two channels, exactly as production's UHF builds it.
        let (charge_energy, charge_fock) = self.pair_local.nonlinear_energy_and_fock(&effective)?;
        let variables = self.pair_local.scc_variables_from_density(&effective)?;
        let mut energy = charge_energy;
        let shared = self.phase.apply(&charge_fock);
        let mut alpha_fock = shared.clone();
        let mut beta_fock = shared;

        // The SHARED real-slot Fock `∂E/∂P_eff` at fixed magnetization
        // accumulates alongside, in a buffer nothing else reads, so recording
        // it cannot move an f64 word of either Hamiltonian. The two CHANNEL
        // slots `∂E/∂P_eff^σ` are built from it at the end
        // ([`MagneticSpinSeeds`]).
        let mut shared_slot = if self.collect_geometry {
            Some(charge_fock.clone())
        } else {
            None
        };

        // (2) ACP — spin-independent.
        let acp_energy = match &self.acp {
            Some(projectors) => {
                let hamiltonian = projectors.hamiltonian();
                let acp_energy = total.trace_product_real(&hamiltonian)?;
                energy += acp_energy;
                alpha_fock.add_assign(&hamiltonian)?;
                beta_fock.add_assign(&hamiltonian)?;
                acp_energy
            }
            None => 0.0,
        };

        // (3) The unified exchange in its open-shell form.
        //
        // Production writes this as a CORRECTION to the restricted stage it
        // has already evaluated: `energy += 2(E^α + E^β) − E[P]` and
        // `F^σ += −K[P] + 2K[P^σ]`, because its `breakdown` still carries the
        // closed-shell `E[P]` and `K[P]`. This module's charge-stage clone has
        // the exchange channels STRIPPED, so the `−E[P]` / `−K[P]` legs would
        // subtract a term that was never added — the same-spin form is written
        // out directly instead. (That was a real bug here: with the correction
        // form the zero-field UHF energy came out 1.038 Eh ABOVE production's,
        // exactly `−E_x[P]` on the water cation.)
        let mut exchange_seeds = None;
        let mut channel_exchange = (0.0_f64, 0.0_f64);
        let exchange_energy = match exchange_inputs(self.full, &variables.shell_charges) {
            Some(inputs) => {
                let evaluate = |density: &ComplexMatrix| {
                    // The SAME selection the restricted builder makes: a
                    // different ENTRY POINT into the exchange when the geometry
                    // adjoints are wanted, not a different exchange (energy,
                    // Fock and the `λ`/`RI` adjoints agree bitwise).
                    let route = if self.collect_geometry {
                        crate::magnetic::scf_complex::complex_unified_exchange_with_geometry_adjoints
                    } else {
                        complex_unified_exchange
                    };
                    route(
                        density,
                        &self.metric,
                        &inputs.kernel.g_shell,
                        &inputs.kernel.k_atom,
                        &inputs.kernel.shell_lambda,
                        &inputs.kernel.ri,
                        &self.full.ao_shell,
                        &inputs.kernel.ao_atom,
                    )
                };
                let exchange_alpha = evaluate(alpha)?;
                let exchange_beta = evaluate(beta)?;
                channel_exchange = (exchange_alpha.energy, exchange_beta.energy);
                let exchange_energy = 2.0 * (exchange_alpha.energy + exchange_beta.energy);
                energy += exchange_energy;
                alpha_fock.add_assign(&exchange_alpha.fock.scaled(2.0))?;
                beta_fock.add_assign(&exchange_beta.fock.scaled(2.0))?;

                // The dynamic-OFX lambda response is COMMON to both channels
                // (production's `common_lambda_response`, `2(vsh^α + vsh^β)`),
                // and is pair-local, so it inherits the London phase.
                let shell_potential =
                    |exchange: &crate::magnetic::scf_complex::ComplexExchange| -> Result<Matrix> {
                        let vsh = exchange_lambda_response_potential(&inputs, exchange);
                        let mut ao = Matrix::zeros(n, n);
                        crate::scf::add_shell_potential_to_ao(
                            &mut ao,
                            &self.full.overlap,
                            &self.full.ao_shell,
                            &vsh,
                        )?;
                        Ok(ao)
                    };
                let mut lambda_ao = shell_potential(&exchange_alpha)?;
                lambda_ao.add_assign(&shell_potential(&exchange_beta)?)?;
                let lambda_ao = lambda_ao.scaled(2.0);
                let phased = self.phase.apply(&lambda_ao);
                alpha_fock.add_assign(&phased)?;
                beta_fock.add_assign(&phased)?;
                if let (Some(slot), Some(alpha_geometry), Some(beta_geometry)) = (
                    shared_slot.as_mut(),
                    exchange_alpha.geometry.as_ref(),
                    exchange_beta.geometry.as_ref(),
                ) {
                    // The `λ` response is a SHARED pair-local potential, so it
                    // belongs to the shared slot at the SAME `2(vsh^α + vsh^β)`
                    // weight the Fock got it at.
                    slot.add_assign(&lambda_ao)?;
                    // The OPEN-SHELL combination of every exchange adjoint:
                    // `E_x = 2(E_x[P^α] + E_x[P^β])` is linear in each
                    // channel's adjoint set, so the geometry adjoints combine
                    // as `2(A^α + A^β)` — the same combination
                    // `calculator::assembly`'s real UHF path forms.
                    let combine = |a: &Matrix, b: &Matrix| -> Result<Matrix> {
                        let mut out = a.scaled(2.0);
                        out.add_scaled_assign(b, 2.0)?;
                        Ok(out)
                    };
                    let mut overlap_adjoint = alpha_geometry.overlap.scaled(2.0);
                    overlap_adjoint.add_assign(&beta_geometry.overlap.scaled(2.0))?;
                    let channel_lambda =
                        |exchange: &crate::magnetic::scf_complex::ComplexExchange| {
                            let mut lambda_total = exchange.lambda_adjoint.clone();
                            for (shell, &lang) in inputs.shell_angular.iter().enumerate() {
                                lambda_total[(shell, shell)] +=
                                    exchange.ri_adjoint[shell] / (2.0 * (2.0 * lang + 1.0));
                            }
                            lambda_total
                        };
                    let lambda_total = combine(
                        &channel_lambda(&exchange_alpha),
                        &channel_lambda(&exchange_beta),
                    )?;
                    // From the COMBINED `λ` adjoint, not as `2(vsh^α + vsh^β)`.
                    // The two are equal in real arithmetic and NOT in f64:
                    // `vsh` multiplies by `base·kq`, and
                    // `fl((x+y)c) ≠ fl(xc) + fl(yc)`. `calculator::assembly`'s
                    // real UHF path takes the combined form, so this one has
                    // to as well — otherwise the finite-`B` correction
                    // `complex_leg − real_leg` does not vanish at `B = 0` and
                    // the bitwise reduction is lost. MEASURED before the fix:
                    // the exchange correction came out at −4.337e-19 Eh/bohr
                    // at zero field instead of `+0.0`.
                    let shell_response = crate::integrals::dynamic_ofx_lambda_response_potential(
                        &lambda_total,
                        &inputs.base_shell_lambda,
                        &inputs.kq_shell,
                    );
                    exchange_seeds = Some(MagneticExchangeSeeds {
                        overlap: overlap_adjoint,
                        gamma: combine(&alpha_geometry.gamma, &beta_geometry.gamma)?,
                        bocorr: combine(&alpha_geometry.bocorr, &beta_geometry.bocorr)?,
                        lambda_total,
                        shell_response,
                        energy: exchange_energy,
                    });
                }
                exchange_energy
            }
            None => 0.0,
        };

        // (4) The spin-polarization term — a SHELL potential on the
        //     magnetization, so pair-local and phased like every other one.
        //     It is the FIRST family whose real-slot potential differs between
        //     the channels, so it is where the two channel slots part company.
        let mut channel_slots: Option<(Matrix, Matrix)> = None;
        let magnetization = if self.pair_local.reads_magnetization() {
            self.pair_local
                .shell_magnetization(&effective_alpha, &effective_beta)?
        } else {
            Vec::new()
        };
        let spin_terms = if magnetization.is_empty() {
            None
        } else {
            self.pair_local
                .spin_terms(&variables.shell_charges, &magnetization)?
        };
        let spin_energy = match spin_terms {
            Some((spin_energy, spin_alpha, spin_beta)) => {
                energy += spin_energy;
                alpha_fock.add_assign(&self.phase.apply(&spin_alpha))?;
                beta_fock.add_assign(&self.phase.apply(&spin_beta))?;
                if let Some(slot) = shared_slot.as_ref() {
                    let mut alpha_slot = slot.clone();
                    alpha_slot.add_assign(&spin_alpha)?;
                    let mut beta_slot = slot.clone();
                    beta_slot.add_assign(&spin_beta)?;
                    channel_slots = Some((alpha_slot, beta_slot));
                }
                spin_energy
            }
            None => 0.0,
        };
        if let (Some(slot), None) = (shared_slot.as_ref(), channel_slots.as_ref()) {
            channel_slots = Some((slot.clone(), slot.clone()));
        }

        // (5) H0 (+ anisotropy), from the TOTAL density.
        let h0_energy = effective.trace_product(&self.h_core)?;
        let phased_core = self.phase.apply(&self.h_core);
        let mut alpha_total = phased_core.clone();
        alpha_total.add_assign(&alpha_fock)?;
        let mut beta_total = phased_core;
        beta_total.add_assign(&beta_fock)?;

        // (6) `T^mag` — an ORBITAL operator, so it acts on the total density
        //     and enters both channels identically.
        let tmag_energy = total.trace_product_real(&self.tmag)?;
        alpha_total.add_assign(&self.tmag)?;
        beta_total.add_assign(&self.tmag)?;

        // (7) The SPIN-ZEEMAN shift: `+h` on α, `−h` on β.
        let zeeman_energy = match &self.zeeman {
            Some(operator) => {
                let zeeman_energy =
                    alpha.trace_product_real(operator)? - beta.trace_product_real(operator)?;
                alpha_total.add_assign(operator)?;
                beta_total.add_assign(&operator.scaled(-1.0))?;
                zeeman_energy
            }
            None => 0.0,
        };

        let total_energy = h0_energy + energy + tmag_energy + zeeman_energy;
        self.last = Some(UnrestrictedTermEnergies {
            h0: h0_energy,
            acp: acp_energy,
            exchange: exchange_energy,
            tmag: tmag_energy,
            spin: spin_energy,
            zeeman: zeeman_energy,
            magnetization,
        });
        if let (Some(shared), Some((mut alpha_slot, mut beta_slot))) = (shared_slot, channel_slots)
        {
            // `H0` closes every slot, exactly as the restricted builder closes
            // its one.
            let mut shared = shared;
            shared.add_assign(&self.h_core)?;
            alpha_slot.add_assign(&self.h_core)?;
            beta_slot.add_assign(&self.h_core)?;
            // The spin-Zeeman real slot: the UNPHASED block whose phased form
            // the Fock used, rebuilt through the SAME `src/spin` map so the
            // two cannot disagree about the `½(h_μ+h_ν)` convention.
            if let Some(shift) = self.zeeman_shift {
                let block = crate::spin::shell_spin_field_ao_operator(
                    &self.full.overlap,
                    &self.full.ao_shell,
                    &vec![shift; self.full.shells.len()],
                )?;
                alpha_slot.add_assign(&block)?;
                beta_slot.add_scaled_assign(&block, -1.0)?;
            }
            self.geometry = Some(MagneticGeometrySeeds {
                pair_local_fock: shared,
                effective_density: effective,
                effective_imaginary_density: self.phase.effective_imaginary_density(&total),
                phase: self.phase.clone(),
                variables,
                exchange: exchange_seeds,
                tmag: self.tmag_blocks.clone(),
                acp: self.acp.clone(),
                acp_energy,
                energy: total_energy,
                spin: Some(MagneticSpinSeeds {
                    alpha_pair_local_fock: alpha_slot,
                    beta_pair_local_fock: beta_slot,
                    alpha_effective_density: effective_alpha,
                    beta_effective_density: effective_beta,
                    alpha_effective_imaginary_density: self
                        .phase
                        .effective_imaginary_density(alpha),
                    beta_effective_imaginary_density: self.phase.effective_imaginary_density(beta),
                    zeeman_shift: self.zeeman_shift,
                    spin_energy,
                    zeeman_energy,
                    alpha_exchange_energy: channel_exchange.0,
                    beta_exchange_energy: channel_exchange.1,
                }),
                full_operator: None,
            });
        }
        Ok((total_energy, alpha_total, beta_total))
    }
}

/// Strip the exchange and ACP channels from a potential clone, so the
/// pair-local (Hadamard) part can be evaluated on its own.
///
/// Every exchange path in `nonlinear_energy_and_fock_inner_with_variables` is
/// guarded by one of these five `Option`s (the unified stage needs all four
/// of `mfx_gamma`, `mfx_bocorr`, `ofx_lambda`, `ofx_kq`; the split MFX/OFX
/// fallbacks need `mfx_overlap`/`mfx_gamma` and `ofx_angular_momenta`/
/// `ofx_lambda`/`ofx_kq`), so clearing all of them removes exchange without
/// enabling the split path by accident.
pub(in crate::magnetic) fn strip_complex_channels(
    potential: &GeneratedSccPotential,
) -> GeneratedSccPotential {
    let mut stripped = potential.clone();
    stripped.mfx_gamma = None;
    stripped.mfx_overlap = None;
    stripped.mfx_bocorr = None;
    stripped.ofx_lambda = None;
    stripped.ofx_kq = None;
    stripped.ofx_angular_momenta = None;
    stripped.acp_projector_overlap = None;
    stripped.acp_projector_weights = None;
    // The memo belongs to the two inputs just cleared: keeping it would leave
    // a cache of a Hamiltonian that nothing may use, and the SCC path reads
    // the memo rather than the inputs.
    stripped.acp_hamiltonian_memo = None;
    stripped
}

/// Restricted complex SCC with a metric and core already assembled in
/// the desired magnetic gauge. Their complex channels feed the same
/// production variables and exchange terms as the molecular operator route.
pub(super) fn magnetic_gamma_cycle(
    state: &GeneratedScfState,
    metric: ComplexMatrix,
    core: ComplexMatrix,
    aes: Option<[AesMomentBlockCache; 2]>,
) -> Result<impl ComplexFockBuilder + '_> {
    magnetic_gamma_fock(state, metric, core, aes)
}

pub(super) fn magnetic_gamma_unrestricted_cycle(
    state: &GeneratedScfState,
    metric: ComplexMatrix,
    core: ComplexMatrix,
    aes: Option<[AesMomentBlockCache; 2]>,
) -> Result<impl ComplexUnrestrictedFockBuilder + '_> {
    Ok(unrestricted_fock_from_base(
        magnetic_gamma_fock(state, metric, core, aes)?,
        None,
        None,
    ))
}

fn magnetic_gamma_fock(
    state: &GeneratedScfState,
    metric: ComplexMatrix,
    core: ComplexMatrix,
    aes: Option<[AesMomentBlockCache; 2]>,
) -> Result<MagneticFock<'_>> {
    let potential = &state.scc_potential;
    let phase = LondonPhase::new(potential, [0.0; 3], LondonPhaseModel::FullOperator)?;
    let mut pair_local = strip_complex_channels(potential);
    let mut imaginary = pair_local.clone();
    pair_local.overlap = metric.re.clone();
    imaginary.overlap = metric.im.clone();
    // The atomic multipoles use the same magnetic translations as the metric.
    if let Some([real, imag]) = aes {
        pair_local.aes_moment_block_cache = Some(real);
        imaginary.aes_moment_block_cache = Some(imag);
    }
    let n = metric.nrows();
    Ok(MagneticFock {
        pair_local,
        pair_local_imaginary: Some(imaginary),
        full: potential,
        h_core: core.re.clone(),
        full_operator: Some(FullOperatorBlocks {
            overlap: metric.clone(),
            h_core: core,
            scaled_delta: ComplexMatrix::zeros(n, n),
            acp_rows: None,
            aes: None,
            defect: FullOperatorDefect::default(),
        }),
        phase,
        metric,
        tmag: ComplexMatrix::zeros(n, n),
        tmag_blocks: None,
        acp: None,
        last: None,
        last_variables: None,
        collect_geometry: false,
        geometry: None,
    })
}

/// Assemble the COLLINEAR OPEN-SHELL finite-`B` Fock builder.
///
/// Reuses [`build_magnetic_fock`] for everything the two references share —
/// the phase table, the metric `S(B)`, `T^mag`, the phased ACP projector and
/// the stripped charge-stage clone — and adds the spin-Zeeman operator.
///
fn build_magnetic_unrestricted_fock<'a>(
    state: &'a GeneratedScfState,
    options: &GeneratedScfOptions,
    field: [f64; 3],
    config: &MagneticFieldOptions,
) -> Result<MagneticUnrestrictedFock<'a>> {
    let base = build_magnetic_fock(state, options, field, config)?;
    let zeeman = if config.include_spin_zeeman {
        Some(spin_zeeman_operator(
            &state.scc_potential,
            &base.metric,
            field,
        )?)
    } else {
        None
    };
    let zeeman_shift = zeeman.as_ref().map(|_| spin_zeeman_shift(field));
    Ok(unrestricted_fock_from_base(base, zeeman, zeeman_shift))
}

fn unrestricted_fock_from_base(
    base: MagneticFock<'_>,
    zeeman: Option<ComplexMatrix>,
    zeeman_shift: Option<f64>,
) -> MagneticUnrestrictedFock<'_> {
    MagneticUnrestrictedFock {
        pair_local: base.pair_local,
        pair_local_imaginary: base.pair_local_imaginary,
        full: base.full,
        h_core: base.h_core,
        full_operator: base.full_operator,
        phase: base.phase,
        metric: base.metric,
        tmag: base.tmag,
        tmag_blocks: base.tmag_blocks,
        acp: base.acp,
        zeeman,
        zeeman_shift,
        last: None,
        last_variables: None,
        collect_geometry: false,
        geometry: None,
    }
}

/// Zero-field complex density-dependent Fock operator for molecular time evolution.
pub(crate) fn zero_field_complex_fock<'a>(
    state: &'a GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<impl ComplexFockBuilder + 'a> {
    build_magnetic_fock(state, options, [0.0; 3], &MagneticFieldOptions {
        model: MagneticModel::LondonPhaseInheritance,
        phase_model: LondonPhaseModel::PairMidpoint,
        ..MagneticFieldOptions::default()
    })
}

/// Assemble the finite-`B` Fock builder.
fn build_magnetic_fock<'a>(
    state: &'a GeneratedScfState,
    options: &GeneratedScfOptions,
    field: [f64; 3],
    config: &MagneticFieldOptions,
) -> Result<MagneticFock<'a>> {
    let potential = &state.scc_potential;
    let phase = LondonPhase::new(potential, field, config.phase_model)?;
    let n = phase.len();

    let mut h_core = state.h0.clone();
    if let Some(anisotropy) = state.electronic_state.h0_anisotropy.as_ref() {
        h_core.add_assign(anisotropy)?;
    }

    let (tmag, tmag_cores) = match config.model {
        MagneticModel::LondonPhasePlusTmag => {
            let blocks = tmag_blocks(potential, field)?;
            let phased = phase.apply_complex(&blocks.to_complex());
            (phased, Some(blocks))
        }
        MagneticModel::LondonPhaseInheritance => (ComplexMatrix::zeros(n, n), None),
    };

    // The FULL operator-valued factors, when that model was asked for. Built
    // once per field: they depend on the geometry, the basis and `B` only.
    let mut full_operator = match config.phase_model {
        LondonPhaseModel::PairMidpoint => None,
        LondonPhaseModel::FullOperator => Some(FullOperatorBlocks::build(state, options, field)?),
    };

    let acp = match (
        potential.acp_projector_overlap.as_ref(),
        potential.acp_projector_weights.as_ref(),
    ) {
        (Some(overlap), weights) => {
            let centers = acp_projector_centers(potential, options, overlap.nrows())?;
            let scale = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);
            let mut rows = ComplexMatrix::zeros(overlap.nrows(), overlap.ncols());
            // The projector-row FACTOR: the production overlap under the
            // Peierls evaluation, its operator-valued `W^V` under the full one.
            let factor = full_operator
                .as_ref()
                .and_then(|blocks| blocks.acp_rows.as_ref());
            for (projector, center) in centers.iter().enumerate() {
                for mu in 0..overlap.ncols() {
                    let ao = phase.ao_center[mu];
                    let cross = [
                        center[1] * ao[2] - center[2] * ao[1],
                        center[2] * ao[0] - center[0] * ao[2],
                        center[0] * ao[1] - center[1] * ao[0],
                    ];
                    let theta =
                        scale * (field[0] * cross[0] + field[1] * cross[1] + field[2] * cross[2]);
                    match factor {
                        None => {
                            let value = overlap[(projector, mu)];
                            rows.re[(projector, mu)] = value * theta.cos();
                            rows.im[(projector, mu)] = value * theta.sin();
                        }
                        Some(w) => {
                            let (re, im) = (w.re[(projector, mu)], w.im[(projector, mu)]);
                            let (sin, cos) = theta.sin_cos();
                            rows.re[(projector, mu)] = re * cos - im * sin;
                            rows.im[(projector, mu)] = re * sin + im * cos;
                        }
                    }
                }
            }
            Some(PhasedAcpProjectors {
                rows,
                weights: match weights {
                    Some(weights) => weights.clone(),
                    None => vec![1.0; overlap.nrows()],
                },
            })
        }
        (None, _) => None,
    };

    // `S(B)`: `Θ ∘ S` (Peierls) or `Θ ∘ W^S` (full operator).
    let metric = match full_operator.as_ref() {
        None => phase.apply(&potential.overlap),
        Some(blocks) => phase.apply_complex(&blocks.overlap),
    };

    let mut pair_local = strip_complex_channels(potential);
    let mut pair_local_imaginary = None;
    if let Some(blocks) = full_operator.as_mut() {
        // The REAL channel clone carries `Re W`; the IMAGINARY one carries
        // `Im W`. Production's assemblies are LINEAR in the overlap and in the
        // AES moment blocks at fixed variables, so the two calls reproduce the
        // real and imaginary parts of the phased Fock exactly.
        let mut imaginary = pair_local.clone();
        pair_local.overlap = blocks.overlap.re.clone();
        imaginary.overlap = blocks.overlap.im.clone();
        if let Some([real, imag]) = blocks.aes.take() {
            pair_local.aes_moment_block_cache = Some(real);
            imaginary.aes_moment_block_cache = Some(imag);
        }
        pair_local_imaginary = Some(imaginary);
    }

    Ok(MagneticFock {
        pair_local,
        pair_local_imaginary,
        full: potential,
        h_core,
        full_operator,
        phase,
        metric,
        tmag,
        tmag_blocks: tmag_cores,
        acp,
        last: None,
        last_variables: None,
        collect_geometry: false,
        geometry: None,
    })
}

/// `H(B)` and `E(B)` at a GIVEN density — the Hamiltonian without the SCF.
///
/// This is the seam the zero-field gate measures: at `B = 0` and the
/// production converged density it returns the production Fock and energy
/// BITWISE (`f64::to_bits`), because every pair-local term is production's
/// own call at `P_eff = P` and the two complex families reduce to their
/// production call sequences with an identically zero imaginary channel.
pub fn magnetic_energy_and_fock(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    field: [f64; 3],
    config: &MagneticFieldOptions,
    density: &ComplexMatrix,
) -> Result<(f64, ComplexMatrix)> {
    refuse_periodic(state)?;
    let mut builder = build_magnetic_fock(state, options, field, config)?;
    builder.energy_and_fock(density)
}

/// The GEOMETRY SEEDS of `H(B)` at a GIVEN density — one evaluation of the
/// same Hamiltonian [`magnetic_energy_and_fock`] evaluates, with every adjoint
/// a nuclear displacement needs recorded on the way through
/// ([`MagneticGeometrySeeds`]).
///
/// Taking the seeds from ONE evaluation rather than from several is the point:
/// the real-slot Fock, the effective densities, the phase table, the SCC
/// variables and the exchange adjoints are then guaranteed to belong to the
/// same density and the same field, and the energy returned alongside them is
/// the energy they are the derivative of.
///
/// # Errors
///
/// - [`GxtbError::NotImplemented`] the periodic magnetism stages for a periodic cell;
/// - [`GxtbError::InvalidInput`] for an OPEN-SHELL reference — a ROUTING
///   statement, not a deferral (design §15(h2)): the alternative route
///   [`magnetic_unrestricted_geometry_seeds`] actually works, and it is the
///   one the caller wants. The check lives HERE rather than at the gradient
///   assembly because it is a statement about what THIS entry point builds:
///   `build_magnetic_fock` would happily assemble a RESTRICTED Hamiltonian
///   from an unrestricted state, producing seeds that describe a Hamiltonian
///   the state was never converged in.
pub fn magnetic_geometry_seeds(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    field: [f64; 3],
    config: &MagneticFieldOptions,
    density: &ComplexMatrix,
) -> Result<MagneticGeometrySeeds> {
    refuse_periodic(state)?;
    if state.unrestricted_scf.is_some() {
        return Err(GxtbError::InvalidInput(
            "this state carries an OPEN-SHELL (collinear UHF) SCF, and magnetic_geometry_seeds is \
             the RESTRICTED entry point: it would build a restricted H(B) from it and return the \
             seeds of a Hamiltonian the state was never converged in. Call \
             magnetic::magnetic_unrestricted_geometry_seeds with the two channel densities \
             instead — it carries a real-slot Fock dE/dP_eff^sigma per channel, the combined \
             -K[P] + 2K[P^sigma] exchange adjoints, and the spin-Zeeman block"
                .to_string(),
        ));
    }
    let mut builder = build_magnetic_fock(state, options, field, config)?;
    builder.collect_geometry = true;
    builder.energy_and_fock(density)?;
    builder.geometry.take().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the finite-B Hamiltonian evaluation did not record its geometry seeds; \
             collect_geometry was set, so reaching here means the recording block was skipped"
                .to_string(),
        )
    })
}

/// The GEOMETRY SEEDS of the COLLINEAR OPEN-SHELL `H(B)` at a GIVEN pair of
/// channel densities (design §8.2 (the imaginary response and magnetizability)).
///
/// The open-shell sibling of [`magnetic_geometry_seeds`], and the same
/// contract: ONE evaluation of the Hamiltonian the open-shell branch of
/// [`magnetic_field_scf`] converges in, with every adjoint a
/// nuclear displacement needs recorded on the way through. What it adds is
/// [`MagneticSpinSeeds`] — a real-slot Fock `∂E/∂P_eff^σ` per channel, the
/// exchange adjoints already combined as `2(A^α + A^β)`, and the spin-Zeeman
/// scalar.
///
/// # It does NOT require an unrestricted state
///
/// Deliberately: handing it `P^α = P^β = P/2` from a RESTRICTED solve is how
/// the closed-shell limit is gated
/// (`the_open_shell_gradient_reproduces_the_restricted_one_on_a_closed_shell_state`),
/// and a guard on `unrestricted_scf` would make that comparison
/// unconstructible. What the caller must guarantee is that the two densities
/// are the ones the Hamiltonian was converged at — the same obligation the
/// restricted entry point has.
///
/// # Errors
///
/// [`GxtbError::NotImplemented`] the periodic magnetism stages for a periodic cell.
pub fn magnetic_unrestricted_geometry_seeds(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    field: [f64; 3],
    config: &MagneticFieldOptions,
    alpha_density: &ComplexMatrix,
    beta_density: &ComplexMatrix,
) -> Result<MagneticGeometrySeeds> {
    refuse_periodic(state)?;
    let mut builder = build_magnetic_unrestricted_fock(state, options, field, config)?;
    builder.collect_geometry = true;
    builder.energy_and_focks(alpha_density, beta_density)?;
    builder.geometry.take().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the open-shell finite-B Hamiltonian evaluation did not record its geometry seeds; \
             collect_geometry was set, so reaching here means the recording block was skipped"
                .to_string(),
        )
    })
}

/// A field of arbitrary strength has no Bloch Hamiltonian on a primitive cell:
/// the magnetic translations commute only for a rational flux per cell. The
/// periodic entry points take the flux instead of the field.
fn refuse_periodic(state: &GeneratedScfState) -> Result<()> {
    if state.scc_potential.molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "a static uniform magnetic field of arbitrary strength breaks the translations of a \
             cell (the magnetic translation group). Use a commensurate flux \
             (magnetic::commensurate::periodic_magnetic_scf, response kind \
             \"magnetic-gamma-scf\") for the self-consistent state, or the magnetizability, the \
             hypermagnetizability, the NMR shielding and the MCD of the crystal for its response"
                .into(),
        ));
    }
    Ok(())
}

/// Run the self-consistent field IN a finite uniform magnetic field.
///
/// `state` supplies the converged zero-field geometry/basis (the q-vSZP cycle
/// is NOT re-run: the basis-coefficient response to `B` is zero at this
/// order, since the q-vSZP drivers are the charges and the coordination
/// numbers and both are real and `B`-even). The complex SCF starts from the
/// production density and converges the complex Hermitian one.
///
/// # Errors
///
/// - [`GxtbError::InvalidInput`] for a periodic cell (a uniform `B` of
///   arbitrary strength has no Bloch Hamiltonian);
/// - [`GxtbError::NotImplemented`] (molecular GIAO conventions) for
///   [`LondonPhaseModel::FullOperator`];
/// - [`GxtbError::InvalidInput`] for a non-finite field or a state whose
///   electron count is missing (statements about the INPUT, not deferrals).
pub fn magnetic_field_scf(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    field: [f64; 3],
    config: &MagneticFieldOptions,
) -> Result<MagneticFieldScf> {
    refuse_periodic(state)?;
    if field.iter().any(|value| !value.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "the external magnetic field must be finite, got {field:?}"
        )));
    }
    let electrons = state.electronic_state.electron_count.ok_or_else(|| {
        GxtbError::InvalidInput(
            "the finite-B SCF needs the state's electron count, which this state does not carry"
                .to_string(),
        )
    })?;
    if state.unrestricted_scf.is_some() {
        return magnetic_field_unrestricted_scf(state, options, field, config);
    }

    let mut builder = build_magnetic_fock(state, options, field, config)?;
    let overlap = builder.metric.clone();
    let full_operator_defect = builder.full_operator.as_ref().map(|blocks| blocks.defect);
    let peierls_defect = builder
        .phase
        .peierls_vs_full_overlap_defect(&state.scc_potential, &state.scc_potential.overlap)?;
    let initial = ComplexMatrix::from_real(state.scf.density.clone());
    let result = run_complex_scf(&mut builder, &overlap, initial, electrons, &config.scf)?;
    let terms = builder.last.clone().unwrap_or_default();
    let charge_terms = builder.charge_term_energies(&result.density)?;

    let zero_field_total = if config.include_zero_field_reference && field != [0.0; 3] {
        let mut zero_config = config.clone();
        zero_config.include_zero_field_reference = false;
        let zero = magnetic_field_scf(state, options, [0.0; 3], &zero_config)?;
        if !zero.converged {
            return Err(GxtbError::InvalidInput(format!(
                "the zero-field reference SCF (same driver) did not converge in {} cycles \
                 (residual {:.3e}); the field contribution E(B) - E(0) would be a difference of \
                 an unconverged number",
                zero.cycles, zero.residual
            )));
        }
        Some(zero.breakdown.total)
    } else if field == [0.0; 3] {
        Some(result.energy)
    } else {
        None
    };

    let mut warnings = result.warnings;
    warnings.push(format!("MODEL [bfield] {}", config.model.declaration()));
    if config.phase_model == LondonPhaseModel::PairMidpoint {
        warnings.push(format!(
            "MODEL [bfield] the London pair phase is evaluated at the PAIR MIDPOINT (Peierls): \
             Theta_munu = exp((i/2c) B.(R_mu x R_nu)). design §8.1 N2 Full-minus-Peierls defect of \
             dS/dB_alpha/i = [{:.3e}, {:.3e}, {:.3e}]",
            peierls_defect[0], peierls_defect[1], peierls_defect[2]
        ));
    }
    if let Some(defect) = full_operator_defect {
        warnings.push(format!(
            "MODEL [bfield] the London phase is the FULL OPERATOR-VALUED one: every block is \
             Theta o W with W = <mu| X exp(i u.(r - R_mid)) |nu> in closed form, so the P_eff \
             theorem no longer applies and every pair-local family is entered TWICE (P_eff \
             against Re W, Im(P.Theta-bar) against Im W). Measured |Im W| / |block|: \
             S {:.3e}/{:.3e}, S-tilde {:.3e}/{:.3e}, ACP {:.3e}; the second-order \
             (Gaussian-damping) part max|Re W - block| is S {:.3e}, S-tilde {:.3e}. T^mag keeps \
             its declared Theta o (t1+t2) form. The anisotropic H0 and AES multipoles \
             use atom-centred operator integrals in both channels.",
            defect.overlap_imaginary,
            defect.overlap_scale,
            defect.scaled_overlap_imaginary,
            defect.scaled_overlap_scale,
            defect.acp_imaginary,
            defect.overlap_real,
            defect.scaled_overlap_real,
        ));
    }

    let breakdown = MagneticFieldBreakdown {
        h0: terms.h0,
        charge_terms,
        acp: terms.acp,
        exchange: terms.exchange,
        tmag: terms.tmag,
        // Structural zeros for a restricted reference: there is no
        // magnetization for the spin-polarization term to couple to, and the
        // spin-Zeeman shift is `−(g/2)μ_B|B|(N_α − N_β) = 0`.
        spin: 0.0,
        spin_zeeman: 0.0,
        total: result.energy,
        zero_field_total,
        magnetic: zero_field_total.map(|zero| result.energy - zero),
    };

    Ok(MagneticFieldScf {
        field,
        model: config.model,
        phase_model: config.phase_model,
        breakdown,
        density: result.density,
        fock: result.fock,
        energy_weighted_density: Some(result.energy_weighted_density),
        orbital_energies: result.orbital_energies,
        converged: result.converged,
        cycles: result.cycles,
        residual: result.residual,
        energy_delta: result.energy_delta,
        hermiticity_defect: result.hermiticity_defect,
        peierls_defect,
        full_operator_defect,
        spin: None,
        warnings,
    })
}

/// The finite-`B` self-consistent field for a COLLINEAR OPEN-SHELL (UHF)
/// reference (design §8.2 (the imaginary response and magnetizability) — the refusal this replaces).
///
/// # What the two references share and what they do not
///
/// Everything orbital is identical: the same London pair phase, the same
/// `P_eff` theorem on the TOTAL density, the same phased ACP, the same
/// `T^mag`. What is new is (i) the exchange's open-shell combination
/// `−K[P] + 2K[P^σ]` evaluated with the phased metric in every slot,
/// (ii) the g-xTB spin-polarization term, which is a shell potential on the
/// magnetization and therefore phased like every other pair-local block, and
/// (iii) the SPIN-ZEEMAN shift ([`spin_zeeman_operator`]).
///
/// # What the spin-Zeeman term does, and what it cannot do
///
/// Being a multiple of the metric it shifts every orbital energy of its channel
/// rigidly and moves NO density at fixed `(N_α, N_β)`. The α/β crossover a
/// strong field drives is therefore not something one solve can show: it is a
/// change of `(N_α, N_β)`, i.e. of multiplicity, and it is read off by
/// comparing two converged runs. `MagneticFieldBreakdown::spin_zeeman` carries
/// the term so that comparison is a subtraction of reported numbers rather
/// than a re-derivation.
fn magnetic_field_unrestricted_scf(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    field: [f64; 3],
    config: &MagneticFieldOptions,
) -> Result<MagneticFieldScf> {
    let unrestricted = state
        .unrestricted_scf
        .as_ref()
        .expect("the open-shell route is only reached with an unrestricted state");
    let electrons = state.electronic_state.electron_count.ok_or_else(|| {
        GxtbError::InvalidInput(
            "the finite-B UHF SCF needs the state's electron count, which this state does not \
             carry"
                .to_string(),
        )
    })?;
    // The STATE is the authority on how its channels are filled, not the
    // molecule: `force_unrestricted` fills a multiplicity-1 closed shell
    // `N/2, N/2` on purpose (the broken-symmetry `M_s = 0` basin), and asking
    // the multiplicity would refuse a state that is sitting right there with
    // its counts recorded. The multiplicity route stays as the fallback for
    // states written before the counts were carried, and the refusal stays for
    // the case it was written for: an unrestricted SCF with no counts at all,
    // which nobody can fill.
    let recorded = match (
        state.electronic_state.alpha_electron_count,
        state.electronic_state.beta_electron_count,
    ) {
        (Some(alpha), Some(beta)) => Some((alpha, beta)),
        _ => None,
    };
    let (alpha_electrons, beta_electrons) = match recorded {
        Some(counts) => counts,
        None => crate::integrals::unrestricted_electron_counts(
            electrons,
            state.scc_potential.molecule.spin_multiplicity(),
        )?
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "the state carries an unrestricted SCF, a closed-shell multiplicity and no \
                 recorded alpha/beta electron counts; the finite-B UHF route cannot tell how \
                 to fill the two channels"
                    .to_string(),
            )
        })?,
    };
    if alpha_electrons + beta_electrons != electrons {
        return Err(GxtbError::InvalidInput(format!(
            "the finite-B UHF route was handed {alpha_electrons} + {beta_electrons} electrons \
             for a state carrying {electrons}"
        )));
    }

    let mut builder = build_magnetic_unrestricted_fock(state, options, field, config)?;
    let overlap = builder.metric.clone();
    let peierls_defect = builder
        .phase
        .peierls_vs_full_overlap_defect(&state.scc_potential, &state.scc_potential.overlap)?;
    let result = run_complex_unrestricted_scf(
        &mut builder,
        &overlap,
        ComplexMatrix::from_real(unrestricted.alpha_density.clone()),
        ComplexMatrix::from_real(unrestricted.beta_density.clone()),
        alpha_electrons,
        beta_electrons,
        &config.scf,
    )?;
    let terms = builder.last.clone().unwrap_or_default();

    let mut total_density = result.alpha_density.clone();
    total_density.add_assign(&result.beta_density)?;
    let charge_terms = {
        let effective = builder.phase.effective_real_density(&total_density);
        let breakdown = match &builder.last_variables {
            Some(variables) => builder.pair_local.nonlinear_energy_and_fock_inner_with_variables(
                &effective, variables, true,
            )?,
            None => builder.pair_local.nonlinear_energy_fock_breakdown(&effective)?,
        };
        breakdown
            .energy_terms
            .iter()
            .map(|term| (term.name.clone(), term.energy))
            .collect::<Vec<_>>()
    };

    let zero_field_total = if config.include_zero_field_reference && field != [0.0; 3] {
        let mut zero_config = config.clone();
        zero_config.include_zero_field_reference = false;
        let zero = magnetic_field_unrestricted_scf(state, options, [0.0; 3], &zero_config)?;
        if !zero.converged {
            return Err(GxtbError::InvalidInput(format!(
                "the zero-field UHF reference SCF (same driver) did not converge in {} cycles \
                 (residual {:.3e}); the field contribution E(B) - E(0) would be a difference of \
                 an unconverged number",
                zero.cycles, zero.residual
            )));
        }
        Some(zero.breakdown.total)
    } else if field == [0.0; 3] {
        Some(result.energy)
    } else {
        None
    };

    let mut warnings = result.warnings;
    warnings.push(format!("MODEL [bfield] {}", config.model.declaration()));
    warnings.push(format!(
        "MODEL [bfield] OPEN-SHELL (collinear UHF) finite-B state at fixed (N_alpha, N_beta) = \
         ({alpha_electrons}, {beta_electrons}). The SPIN-ZEEMAN coupling g_e mu_B B.S is {}: it \
         quantizes spin along B (a collinear reference cannot tilt), lowers the MAJORITY channel \
         (the moment aligns with B), and is a multiple of the metric, so at fixed fillings it \
         shifts every orbital energy of its channel rigidly and moves no density. A spontaneous \
         spin flip is a change of (N_alpha, N_beta) and is read off by COMPARING multiplicities",
        if config.include_spin_zeeman {
            "ON"
        } else {
            "OFF"
        }
    ));
    if config.phase_model == LondonPhaseModel::PairMidpoint {
        warnings.push(format!(
            "MODEL [bfield] the London pair phase is evaluated at the PAIR MIDPOINT (Peierls): \
             Theta_munu = exp((i/2c) B.(R_mu x R_nu)). design §8.1 N2 Full-minus-Peierls defect of \
             dS/dB_alpha/i = [{:.3e}, {:.3e}, {:.3e}]",
            peierls_defect[0], peierls_defect[1], peierls_defect[2]
        ));
    } else if let Some(blocks) = &builder.full_operator {
        warnings.push(format!(
            "MODEL [bfield] the London phase is FULL OPERATOR-VALUED. H0 anisotropy and AES use \
             both moment channels. Spin magnetization uses the complex overlap. Largest imaginary \
             operator factor is {:.3e} for S, {:.3e} for S-tilde, and {:.3e} for ACP.",
            blocks.defect.overlap_imaginary,
            blocks.defect.scaled_overlap_imaginary,
            blocks.defect.acp_imaginary,
        ));
    }

    let breakdown = MagneticFieldBreakdown {
        h0: terms.h0,
        charge_terms,
        acp: terms.acp,
        exchange: terms.exchange,
        tmag: terms.tmag,
        spin: terms.spin,
        spin_zeeman: terms.zeeman,
        total: result.energy,
        zero_field_total,
        magnetic: zero_field_total.map(|zero| result.energy - zero),
    };

    // The Pulay force's `W` is the SUM over channels — the same combination
    // production's real UHF path forms — and the channels stay on `spin`.
    let mut energy_weighted_density = result.alpha_energy_weighted_density.clone();
    energy_weighted_density.add_assign(&result.beta_energy_weighted_density)?;

    // The reported Fock and orbital energies are the ALPHA channel's; the beta
    // channel travels on `spin`, so nothing is silently averaged.
    Ok(MagneticFieldScf {
        field,
        model: config.model,
        phase_model: config.phase_model,
        breakdown,
        density: total_density,
        fock: result.alpha_fock.clone(),
        energy_weighted_density: Some(energy_weighted_density),
        orbital_energies: result.alpha_orbital_energies.clone(),
        converged: result.converged,
        cycles: result.cycles,
        residual: result.residual,
        energy_delta: result.energy_delta,
        hermiticity_defect: result.hermiticity_defect,
        peierls_defect,
        full_operator_defect: builder.full_operator.as_ref().map(|blocks| blocks.defect),
        spin: Some(MagneticSpinChannels {
            alpha_electrons,
            beta_electrons,
            alpha_density: result.alpha_density,
            beta_density: result.beta_density,
            alpha_orbital_energies: result.alpha_orbital_energies,
            beta_orbital_energies: result.beta_orbital_energies,
            shell_magnetization: terms.magnetization,
            alpha_energy_weighted_density: result.alpha_energy_weighted_density,
            beta_energy_weighted_density: result.beta_energy_weighted_density,
        }),
        warnings,
    })
}

/// The INDUCED ORBITAL ANGULAR MOMENTUM `⟨L_α⟩ = Re tr[P · Θ∘(−i M_α)]`, the
/// ring-current observable of a finite-`B` state.
///
/// `M_α` is [`super::giao::angular_momentum_matrices`]'s pair-midpoint `ε`
/// contraction, so `⟨μ|L_α|ν⟩ = −i M_α` and the operator here is exactly the
/// one `T^mag`'s paramagnetic leg `t⁽¹⁾ = (1/2c) B·⟨L⟩` couples to — i.e. this
/// is the quantity CONJUGATE to the field in the shipped Hamiltonian, not a
/// separately-defined current.
///
/// It is identically zero at `B = 0` for a real ground state (`M` is real
/// antisymmetric and `P` real symmetric), so a non-zero value IS the induced
/// circulation.
pub fn induced_angular_momentum(
    potential: &GeneratedSccPotential,
    phase: &LondonPhase,
    density: &ComplexMatrix,
) -> Result<[f64; 3]> {
    let angular =
        super::giao::angular_momentum_matrices(potential, super::giao::MomentOrigin::PairMidpoint)?;
    let mut out = [0.0_f64; 3];
    for (axis, block) in angular.iter().enumerate() {
        let operator = phase.apply_complex(&ComplexMatrix {
            re: Matrix::zeros(block.nrows(), block.ncols()),
            im: block.scaled(-1.0),
        });
        out[axis] = density.trace_product_real(&operator)?;
    }
    Ok(out)
}

/// `⟨r_α r_β⟩ = Re tr(P Q_αβ)` about the PAIR MIDPOINT — the shape of the
/// density, for the strong-field deformation probe.
///
/// For a ONE-CENTRE system the pair midpoint IS the nucleus and every pair has
/// `R_μν = 0`, so the moments are the exact atomic second moments AND the
/// London phase is identically one on every block; the number is then a
/// statement about the atom and not about a convention. On a molecule it is a
/// pair-midpoint-referred diagnostic, which is stated rather than implied.
pub fn density_second_moments(
    potential: &GeneratedSccPotential,
    density: &ComplexMatrix,
) -> Result<[[f64; 3]; 3]> {
    let seconds = super::giao::pair_midpoint_second_moments(potential)?;
    let mut out = [[0.0_f64; 3]; 3];
    for alpha in 0..3 {
        for beta in 0..3 {
            // `Q` is real symmetric, so only the real channel of `P` survives
            // the Frobenius pairing.
            out[alpha][beta] = density.re.trace_product(&seconds[alpha][beta])?;
        }
    }
    Ok(out)
}

/// The FINITE-IMAGINARY-FIELD reference the anti-Hermitian sector's
/// consumers are cross-checked against (design §9.2's PSO channel).
///
/// `#[cfg(test)]` on purpose: design §15 forbids production finite differences,
/// so this module vanishes from a release build. It is `pub(crate)` rather
/// than buried inside `mod tests` because [`crate::spin::coupling`] needs it,
/// and it lives HERE rather than there because the `B = 0` complex Fock
/// builder is private to this module — the point of the oracle is that it
/// perturbs exactly the Hamiltonian the production SCF converges, which only
/// this module can hand out.
#[cfg(test)]
pub(crate) mod imaginary_fd_reference {
    use super::*;

    /// Reuse the field operators across independent density probes at fixed B.
    pub(crate) fn restricted_fock_evaluator<'a>(
        state: &'a GeneratedScfState,
        field: [f64; 3],
        config: &MagneticFieldOptions,
    ) -> Result<impl FnMut(&ComplexMatrix) -> Result<ComplexMatrix> + use<'a>> {
        let mut builder = build_magnetic_fock(state, &state.scc_options, field, config)?;
        Ok(move |density: &ComplexMatrix| {
            builder.energy_and_fock(density).map(|(_, fock)| fock)
        })
    }

    /// Reuse finite-field operators for independent spin-density probes.
    pub(crate) fn unrestricted_fock_evaluator<'a>(
        state: &'a GeneratedScfState,
        field: [f64; 3],
        config: &MagneticFieldOptions,
    ) -> Result<
        impl FnMut(&[ComplexMatrix; 2]) -> Result<[ComplexMatrix; 2]> + use<'a>,
    > {
        let mut builder =
            build_magnetic_unrestricted_fock(state, &state.scc_options, field, config)?;
        Ok(move |density: &[ComplexMatrix; 2]| {
            builder
                .energy_and_focks(&density[0], &density[1])
                .map(|(_, alpha, beta)| [alpha, beta])
        })
    }

    /// The `B = 0` complex Fock with a fixed anti-Hermitian one-electron
    /// operator `i·O` added, `O` real ANTISYMMETRIC.
    ///
    /// `i·O` is Hermitian for antisymmetric real `O` (`(iO)† = −iOᵀ = iO`), so
    /// the perturbed Hamiltonian is a legitimate one and the complex SCF
    /// converges it without any change to the driver.
    struct PerturbedImaginaryFock<'a> {
        inner: MagneticFock<'a>,
        operator: Matrix,
    }

    impl ComplexFockBuilder for PerturbedImaginaryFock<'_> {
        fn energy_and_fock(&mut self, density: &ComplexMatrix) -> Result<(f64, ComplexMatrix)> {
            let (mut energy, mut fock) = self.inner.energy_and_fock(density)?;
            // The energy pairing of this driver is
            // `Re⟨P, H⟩_F = ⟨P_re, H_re⟩_F + ⟨P_im, H_im⟩_F`
            // (`ComplexMatrix::trace_product_real`), so with `H_pert = iO` the
            // added energy is `⟨P_im, O⟩_F` and its gradient is `H_pert`
            // itself — the Fock below.
            energy += density.im.trace_product(&self.operator)?;
            fock.im.add_assign(&self.operator)?;
            Ok((energy, fock))
        }
    }

    struct PerturbedUnrestrictedImaginaryFock<'a> {
        inner: MagneticUnrestrictedFock<'a>,
        operator: &'a Matrix,
    }

    impl ComplexUnrestrictedFockBuilder for PerturbedUnrestrictedImaginaryFock<'_> {
        fn energy_and_focks(
            &mut self,
            alpha: &ComplexMatrix,
            beta: &ComplexMatrix,
        ) -> Result<(f64, ComplexMatrix, ComplexMatrix)> {
            let (mut energy, mut fock_alpha, mut fock_beta) =
                self.inner.energy_and_focks(alpha, beta)?;
            energy += alpha.im.trace_product(self.operator)? + beta.im.trace_product(self.operator)?;
            fock_alpha.im.add_assign(self.operator)?;
            fock_beta.im.add_assign(self.operator)?;
            Ok((energy, fock_alpha, fock_beta))
        }
    }

    /// Converge the `B = 0` complex SCF with `i·operator` added and return the
    /// IMAGINARY part of the converged density.
    ///
    /// For a perturbation `c·iΦ` the imaginary response of the anti-Hermitian
    /// sector is `δP = i·c·A`, so the returned matrix IS `c·A + O(c³)` — the
    /// object [`crate::magnetic::susceptibility::ImaginarySector::solve`]
    /// returns as `density`, reached by a full SCF instead of by linearizing
    /// one.
    ///
    /// # Panics
    ///
    /// If the displaced SCF does not converge: an unconverged finite-field
    /// reference would make the gate that uses it meaningless.
    pub(crate) fn displaced_imaginary_density(
        state: &GeneratedScfState,
        options: &GeneratedScfOptions,
        scf: &ComplexScfOptions,
        operator: &Matrix,
    ) -> Result<Matrix> {
        let config = MagneticFieldOptions {
            include_zero_field_reference: false,
            include_spin_zeeman: false,
            scf: scf.clone(),
            ..MagneticFieldOptions::default()
        };
        if let Some(uhf) = &state.unrestricted_scf {
            let electronic = &state.electronic_state;
            let n_alpha = electronic.alpha_electron_count.expect("alpha count");
            let n_beta = electronic.beta_electron_count.expect("beta count");
            let inner = build_magnetic_unrestricted_fock(state, options, [0.0; 3], &config)?;
            let overlap = inner.metric.clone();
            let mut builder = PerturbedUnrestrictedImaginaryFock { inner, operator };
            let result = run_complex_unrestricted_scf(
                &mut builder,
                &overlap,
                ComplexMatrix::from_real(uhf.alpha_density.clone()),
                ComplexMatrix::from_real(uhf.beta_density.clone()),
                n_alpha,
                n_beta,
                scf,
            )?;
            assert!(
                result.converged && result.hermiticity_defect <= 1.0e-10,
                "finite-imaginary-field UHF residual {:.3e}, Hermiticity defect {:.3e}",
                result.residual,
                result.hermiticity_defect
            );
            let mut density = result.alpha_density.im;
            density.add_assign(&result.beta_density.im)?;
            return Ok(density);
        }
        let electrons = state.electronic_state.electron_count.ok_or_else(|| {
            GxtbError::InvalidInput(
                "the finite-imaginary-field reference needs the state's electron count".to_string(),
            )
        })?;
        let inner = build_magnetic_fock(state, options, [0.0; 3], &config)?;
        let overlap = inner.metric.clone();
        let mut builder = PerturbedImaginaryFock {
            inner,
            operator: operator.clone(),
        };
        let initial = ComplexMatrix::from_real(state.scf.density.clone());
        let result = run_complex_scf(&mut builder, &overlap, initial, electrons, &config.scf)?;
        assert!(
            result.converged,
            "the finite-imaginary-field reference did not converge in {} cycles (residual {:.3e})",
            result.cycles, result.residual
        );
        Ok(result.density.im)
    }

    /// The complex-SCF stop rules of the FD reference: the production driver's
    /// with the thresholds tightened, for the same reason
    /// [`crate::spin::collinear::fd_reference::tight_scf_options`] tightens the
    /// real ones — the difference quotient divides by a small step, so SCF
    /// noise is amplified by `1/c`.
    pub(crate) fn tight_complex_scf_options() -> ComplexScfOptions {
        ComplexScfOptions {
            max_cycles: 400,
            energy_tolerance: 1.0e-13,
            residual_tolerance: 1.0e-11,
            ..ComplexScfOptions::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::magnetic::full_phase::FullOperatorBlocks;
    use crate::magnetic::susceptibility::hydrogen_langevin_susceptibility;
    use crate::molecule::{Atom, CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn water_molecule() -> Molecule {
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water")
    }

    fn translated(molecule: &Molecule, displacement: [f64; 3]) -> Molecule {
        let atoms: Vec<Atom> = molecule
            .atoms()
            .iter()
            .map(|atom| Atom {
                atomic_number: atom.atomic_number,
                position: [
                    atom.position[0] + displacement[0],
                    atom.position[1] + displacement[1],
                    atom.position[2] + displacement[2],
                ],
            })
            .collect();
        Molecule::new(atoms, molecule.total_charge()).expect("translated molecule")
    }

    fn state_for(molecule: &Molecule) -> (GeneratedScfOptions, GeneratedScfState) {
        let options = GeneratedScfOptions::default();
        let state = calculator()
            .generate_scf_state(molecule, options.clone())
            .expect("SCF state");
        (options, state)
    }

    /// `D X D†` with `D = diag(e^{iφ})`.
    fn gauge_transform(matrix: &ComplexMatrix, gauge: &[f64]) -> ComplexMatrix {
        let n = matrix.nrows();
        let mut out = ComplexMatrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                let angle = gauge[mu] - gauge[nu];
                let (sin, cos) = angle.sin_cos();
                let (re, im) = (matrix.re[(mu, nu)], matrix.im[(mu, nu)]);
                out.re[(mu, nu)] = re * cos - im * sin;
                out.im[(mu, nu)] = re * sin + im * cos;
            }
        }
        out
    }

    /// THE gate: at `B = 0` the finite-`B` Hamiltonian IS the production
    /// Hamiltonian, `to_bits` for `to_bits`.
    ///
    /// The comparison is against production's own assembly of the same two
    /// objects at the same (converged) density —
    /// `fock = h_core + nonlinear_energy_and_fock(P).1`,
    /// `energy = tr(P h_core) + nonlinear_energy_and_fock(P).0`, i.e.
    /// `integrals::build_generated_fock_for_variables` without its final
    /// `symmetrize` — so the gate says "the same numbers", not "close
    /// numbers".
    ///
    /// It is the single most important gate in this module: `B = 0` must not
    /// perturb ANY existing number, and the mechanism that guarantees it is
    /// structural rather than accidental (`cos 0 = 1.0` and `sin 0 = 0.0` are
    /// exact, so `P_eff` is the production density bitwise and every phased
    /// block is its unphased self bitwise; the complex channels of the
    /// exchange and the ACP are identically zero and their real channels are
    /// the production call sequences).
    #[test]
    fn the_zero_field_hamiltonian_is_the_production_hamiltonian_bitwise() {
        let molecule = water_molecule();
        let (options, mut state) = state_for(&molecule);
        let density = state.scf.density.clone();

        let mut h_core = state.h0.clone();
        if let Some(anisotropy) = state.electronic_state.h0_anisotropy.as_ref() {
            h_core.add_assign(anisotropy).expect("h0 anisotropy shape");
        }
        let (scc_energy, scc_fock) = state
            .scc_potential
            .nonlinear_energy_and_fock(&density)
            .expect("production Fock");
        let mut reference_fock = h_core.clone();
        reference_fock.add_assign(&scc_fock).expect("shape");
        let reference_energy = density.trace_product(&h_core).expect("shape") + scc_energy;

        let config = MagneticFieldOptions::default();
        let (energy, fock) = magnetic_energy_and_fock(
            &state,
            &options,
            [0.0; 3],
            &config,
            &ComplexMatrix::from_real(density.clone()),
        )
        .expect("zero-field Hamiltonian");

        assert_eq!(
            energy.to_bits(),
            reference_energy.to_bits(),
            "zero-field energy {energy:.17e} is not bitwise the production energy \
             {reference_energy:.17e}"
        );
        for row in 0..fock.nrows() {
            for col in 0..fock.ncols() {
                assert_eq!(
                    fock.im[(row, col)],
                    0.0,
                    "H(0) has an imaginary part at ({row},{col})"
                );
                assert_eq!(
                    fock.re[(row, col)].to_bits(),
                    reference_fock[(row, col)].to_bits(),
                    "H(0) differs from the production Fock at ({row},{col}): {:.17e} vs {:.17e}",
                    fock.re[(row, col)],
                    reference_fock[(row, col)]
                );
            }
        }
        // ...and the production SCF's own reported energy is that number, so
        // the gate is anchored to a shipped quantity and not only to a
        // re-assembly of one.
        assert_eq!(
            energy.to_bits(),
            state.scf.energy_electronic.to_bits(),
            "zero-field energy is not the production SCF's energy_electronic"
        );
    }

    /// The zero-field SCF converges back to the production energy.
    ///
    /// Bit-identity is NOT claimed for the ITERATION: the complex path
    /// diagonalizes with `generalized_hermitian_eigen` (a different routine
    /// from the real `generalized_symmetric_eigen`) and mixes with its own
    /// DIIS, so the two iterations visit different points and stop at
    /// different last bits. What IS claimed — and gated — is that the fixed
    /// point is the same one.
    ///
    /// MEASURED on water: 2 cycles, final residual 1.975e-10, and
    /// |E_complex(0) − E_production| = 3.553e-15 Eh.
    #[test]
    fn the_zero_field_complex_scf_converges_to_the_production_energy() {
        let molecule = water_molecule();
        let (options, state) = state_for(&molecule);
        let run = magnetic_field_scf(&state, &options, [0.0; 3], &MagneticFieldOptions::default())
            .expect("zero-field SCF");
        assert!(
            run.converged,
            "the zero-field complex SCF did not converge: {:?}",
            run.warnings
        );
        let drift = (run.energy() - state.scf.energy_electronic).abs();
        // Threshold 1e-12 Eh, two decades under the production SCF's own
        // 1e-10 Eh energy tolerance and three above the MEASURED 3.553e-15.
        assert!(
            drift <= 1.0e-12,
            "the zero-field complex SCF settled {drift:e} Eh away from production"
        );
        assert_eq!(run.breakdown.magnetic, Some(0.0));
    }

    /// design §8.1 gate N1 — RIGID-TRANSLATION covariance.
    ///
    /// The literal "shift the gauge origin `R_G`" test is VACUOUS: `R_G`
    /// cancels in every pair integral (theory §14). The test that is not
    /// vacuous is the translation one: move the molecule by `d` at fixed `B`
    /// and every phased block picks up the diagonal gauge
    /// `D = diag(e^{iφ_μ})`, `φ_μ = (1/2c) B·(R_μ × d)`, so a SESQUILINEAR
    /// energy is invariant.
    ///
    /// Two things are asserted, in order:
    ///
    /// 1. the phase table itself transforms as `Θ' = D Θ D†` (this pins the
    ///    gauge formula, and it is exact algebra — no SCF involved);
    /// 2. the FIELD'S CONTRIBUTION `E(B) − E(0)` at the gauge-transformed
    ///    density is invariant. The density is TRANSPORTED rather than
    ///    re-converged on purpose: re-solving would fold the SCF's own
    ///    ~1e-10 Eh stopping noise into a ~1e-5 Eh quantity and the gate
    ///    would measure the mixer instead of the conventions.
    ///
    /// This is the net design §8.1 describes: it catches an unphased `S` in a
    /// `PSP` chain, a non-conjugated pairing, or a forgotten projector phase,
    /// because the pair-local terms are covariant BY CONSTRUCTION (they see
    /// only the gauge-invariant `P_eff`) while the exchange, the ACP and
    /// `T^mag` are not — they are covariant only if every phase in them is
    /// right.
    ///
    /// MEASURED on water with `B = (0.3, −0.2, 0.5)` a.u. and
    /// `d = (1.7, −2.3, 0.9)` bohr: phase-table defect 0.0 rad; magnetic
    /// energy 1.314486e-5 Eh; `E(B)` drift 0.0 Eh against a `B = 0` floor of
    /// 8.88e-16 Eh. The gate has TEETH — applying the same gauge to the
    /// density WITHOUT moving the molecule (so nothing recomputes the phase
    /// table) moves `E(B)` by 1.180e-5 Eh, 0.898× the magnetic energy itself.
    #[test]
    fn n1_rigid_translation_covariance_holds_for_the_field_contribution() {
        let field = [0.3, -0.2, 0.5];
        let displacement = [1.7, -2.3, 0.9];
        let molecule = water_molecule();
        let (options, state) = state_for(&molecule);
        let shifted_molecule = translated(&molecule, displacement);
        let (shifted_options, shifted_state) = state_for(&shifted_molecule);

        let phase = LondonPhase::new(&state.scc_potential, field, LondonPhaseModel::PairMidpoint)
            .expect("phase");
        let shifted_phase = LondonPhase::new(
            &shifted_state.scc_potential,
            field,
            LondonPhaseModel::PairMidpoint,
        )
        .expect("shifted phase");
        let gauge = phase.translation_gauge(displacement);

        // (1) Theta' = D Theta D^dagger, i.e. theta'_mn = theta_mn + phi_m - phi_n.
        let mut phase_defect = 0.0_f64;
        for mu in 0..phase.len() {
            for nu in 0..phase.len() {
                let expected = phase.angle[(mu, nu)] + gauge[mu] - gauge[nu];
                phase_defect = phase_defect.max((shifted_phase.angle[(mu, nu)] - expected).abs());
            }
        }
        // Threshold 1e-13 rad: the identity (R+d)x(R'+d) = RxR' + Rxd + dxR'
        // is exact, so only the f64 rounding of the cross products enters.
        assert!(
            phase_defect <= 1.0e-13,
            "the translation gauge does not reproduce the phase table: {phase_defect:e} rad"
        );

        // (2) Transport the converged density with the gauge and compare the
        //     field contribution at fixed densities.
        let run = magnetic_field_scf(&state, &options, field, &MagneticFieldOptions::default())
            .expect("finite-B SCF");
        assert!(run.converged, "finite-B SCF: {:?}", run.warnings);
        let transported = gauge_transform(&run.density, &gauge);

        let config = MagneticFieldOptions::default();
        let energy = |st: &GeneratedScfState,
                      op: &GeneratedScfOptions,
                      b: [f64; 3],
                      density: &ComplexMatrix| {
            magnetic_energy_and_fock(st, op, b, &config, density)
                .expect("H(B)")
                .0
        };
        // `E(B)` is the covariant object: the field's contribution
        // `E(B) − E(0)` at a FIXED density is NOT, because the `B = 0`
        // evaluation has no phase to undo the gauge (`Re(D P D†) ≠ Re(P)`).
        // So `E(B)` is compared directly, against the drift the SAME pair of
        // geometries already shows at `B = 0` with an UNGAUGED density —
        // which is pure Gaussian-integral re-evaluation noise and is the
        // floor any translation test has.
        let here_b = energy(&state, &options, field, &run.density);
        let there_b = energy(&shifted_state, &shifted_options, field, &transported);
        let here_zero = energy(&state, &options, [0.0; 3], &run.density);
        let there_zero = energy(&shifted_state, &shifted_options, [0.0; 3], &run.density);

        let magnetic = here_b - here_zero;
        assert!(
            magnetic.abs() > 1.0e-6,
            "the field contribution collapsed to {magnetic:e} Eh — the gate would be vacuous"
        );
        let baseline = (there_zero - here_zero).abs();
        let drift = (there_b - here_b).abs();
        let allowance = baseline + 1.0e-8 * magnetic.abs();
        // The design §8.1 N1 number (1e-8 relative) applied to the MAGNETIC
        // energy, on top of the integral floor. Stated this way the gate says
        // what it means: the phase sector adds no non-invariance of its own
        // beyond a 1e-8 slice of the quantity it produces.
        assert!(
            drift <= allowance,
            "N1: E(B) moved by {drift:e} Eh under a rigid translation \
             ({here_b:.12e} -> {there_b:.12e}); the B = 0 floor for the same pair of geometries \
             is {baseline:e} Eh and the magnetic energy is {magnetic:e} Eh"
        );

        // TEETH. The cancellation above is only meaningful if the gauge
        // actually does something: apply the SAME gauge to the density
        // WITHOUT moving the molecule, so nothing recomputes the phase table,
        // and the energy must move by an amount comparable to the magnetic
        // energy itself. MEASURED: 1.180e-5 Eh, 0.898x the magnetic energy.
        let ungauged = energy(&state, &options, field, &transported);
        let teeth = (ungauged - here_b).abs();
        assert!(
            teeth > 0.1 * magnetic.abs(),
            "the N1 gauge barely moves the energy when the geometry is NOT moved ({teeth:e} Eh \
             vs a magnetic energy of {magnetic:e} Eh) — the covariance gate would be vacuous"
        );
    }

    /// design §8.2 gate (iv): the hydrogen Langevin closed form
    /// `χ = −⟨r²⟩ / 6c²` — the NON-VACUITY check on the declared `T^mag`
    /// extension.
    ///
    /// Taken on a HYDROGEN s-Gaussian contraction: water's H `1s` AO. For a
    /// one-centre diagonal block the pair midpoint IS the atom centre, so
    /// this is exactly the one-centre integral the design notes asks about, and every
    /// OTHER magnetic block in the crate vanishes on it identically
    /// (`R_μν = 0` removes `S^(B)`, `S^(BB)` and the `(R_μν×r)⊗(R_μν×r)`
    /// diamagnetic moment, and `⟨s|L|s⟩ = 0`). A missing or mis-normalized
    /// `T^mag` therefore gives 0 here, not a small error.
    ///
    /// With `B = (0,0,B)` the Langevin block is
    /// `(1/8c²) B² (⟨x²⟩ + ⟨y²⟩) = (1/8c²) B² (2/3)⟨r²⟩` for a spherical `s`
    /// function, so the one-electron energy gives
    /// `χ = −2 t⁽²⁾/B² = −⟨r²⟩/6c²` exactly.
    ///
    /// MEASURED on the water-H `1s` contraction: `⟨r²⟩ = 1.5949106` bohr²,
    /// `χ = −1.415519187e-5` a.u. against a closed form of
    /// `−1.415519187e-5`, 2.394e-16 relative apart.
    #[test]
    fn tmag_reproduces_the_hydrogen_langevin_closed_form() {
        let molecule = water_molecule();
        let (_options, state) = state_for(&molecule);
        // The first AO of the first hydrogen s shell.
        let hydrogen_shell = state
            .scc_potential
            .shells
            .iter()
            .find(|shell| shell.atomic_number == 1 && shell.angular_momentum == 0)
            .expect("water has a hydrogen s shell");
        let ao = hydrogen_shell.ao_offset;

        let seconds = crate::magnetic::giao::pair_midpoint_second_moments(&state.scc_potential)
            .expect("second moments");
        let overlap_diagonal =
            state.overlap[(ao, ao)] - GeneratedScfOptions::default().overlap_diagonal_shift;
        let mean_square =
            (seconds[0][0][(ao, ao)] + seconds[1][1][(ao, ao)] + seconds[2][2][(ao, ao)])
                / overlap_diagonal;
        assert!(
            mean_square > 0.5 && mean_square < 20.0,
            "an implausible hydrogen <r^2> = {mean_square:e} bohr^2"
        );

        let strength = 1.0e-2;
        let blocks = tmag_blocks(&state.scc_potential, [0.0, 0.0, strength]).expect("T^mag");
        let langevin = blocks.diamagnetic[(ao, ao)] / overlap_diagonal;
        // One electron in this orbital: E = t^(2), chi = -d^2E/dB^2.
        let chi = -2.0 * langevin / (strength * strength);
        let closed_form = hydrogen_langevin_susceptibility(mean_square);
        let relative = (chi - closed_form).abs() / closed_form.abs();
        // Threshold 1e-12 relative, the design §8.2 (iv) number. Both sides are
        // closed forms of the same contracted moments, so the residual is
        // pure f64 rounding.
        assert!(
            relative <= 1.0e-12,
            "the Langevin closed form is off by {relative:e} \
             (T^mag {chi:e} vs -<r^2>/6c^2 {closed_form:e}, <r^2> = {mean_square:e})"
        );
        assert!(chi < 0.0, "the Langevin susceptibility must be diamagnetic");

        // Non-vacuity, stated as an assertion rather than as prose: the
        // paramagnetic leg of T^mag vanishes on this block (an s function has
        // no angular momentum about its own centre), so what the closed form
        // just verified is the ADDED diamagnetic term and nothing else.
        assert_eq!(
            blocks.paramagnetic[(ao, ao)],
            0.0,
            "<s|L|s> about its own centre must vanish"
        );
    }

    /// The declared model extension is not decorative: switching it off
    /// changes the finite-`B` energy, and switching it ON is what makes the
    /// molecule diamagnetic.
    ///
    /// The field is along `y` ON PURPOSE. Water is planar in `xz`, so
    /// `R_μ × R_ν` has only a `y` component and a field along `z` leaves the
    /// pair phase IDENTICALLY 1 — MEASURED: the phase-inheritance-only
    /// contribution at `B = (0,0,0.5)` is exactly 0.0 Eh, which would make
    /// this comparison vacuous rather than favourable.
    ///
    /// MEASURED at `B = (0, 0.5, 0)` a.u.: `E(B) − E(0)` is `+1.2325e-5` Eh
    /// with `T^mag` and `−1.8234e-7` Eh without it — a factor of 68, and of
    /// the OPPOSITE SIGN, exactly as design §8.1 says (phase inheritance
    /// alone carries no diamagnetism at all).
    #[test]
    fn the_tmag_extension_dominates_the_finite_field_energy() {
        let field = [0.0, 0.5, 0.0];
        let molecule = water_molecule();
        let (options, state) = state_for(&molecule);

        let with = MagneticFieldOptions {
            model: MagneticModel::LondonPhasePlusTmag,
            ..MagneticFieldOptions::default()
        };
        let without = MagneticFieldOptions {
            model: MagneticModel::LondonPhaseInheritance,
            ..MagneticFieldOptions::default()
        };

        let a = magnetic_field_scf(&state, &options, field, &with).expect("with T^mag");
        let b = magnetic_field_scf(&state, &options, field, &without).expect("without T^mag");
        assert!(
            a.converged && b.converged,
            "both finite-B SCFs must converge"
        );
        let with_tmag = a.breakdown.magnetic.expect("field contribution");
        let without_tmag = b.breakdown.magnetic.expect("field contribution");
        assert!(
            with_tmag > 0.0,
            "a closed-shell molecule must be diamagnetic (E rises with B): {with_tmag:e}"
        );
        assert!(
            without_tmag != 0.0,
            "the field direction must make the pair phase live, or this comparison is vacuous"
        );
        assert!(
            with_tmag.abs() > 10.0 * without_tmag.abs(),
            "the T^mag extension ({with_tmag:e}) does not dominate phase inheritance \
             ({without_tmag:e}) — one of the two is mis-scaled"
        );
        assert_eq!(
            b.breakdown.tmag, 0.0,
            "LondonPhaseInheritance must carry no T^mag energy at all"
        );
        assert!(
            a.breakdown.tmag != 0.0,
            "LondonPhasePlusTmag must carry a non-zero T^mag energy"
        );
    }

    /// `E(B) − E(0)` is QUADRATIC in `B`: there is no first-order magnetic
    /// energy for a real closed-shell ground state, so the finite-field
    /// susceptibility `χ = −2[E(B) − E(0)]/B²` must be the same at two field
    /// strengths.
    ///
    /// This is the physics-level non-vacuity check on the whole assembly: a
    /// spurious linear term (a non-Hermitian block, a mis-conjugated pairing)
    /// would show up as a `1/B` drift between the two.
    ///
    /// Along `y`, so the pair phase is live (water is planar in `xz`).
    /// MEASURED: `χ_yy(B=0.25) = −9.860042e-5`, `χ_yy(B=0.5) = −9.860035e-5`
    /// a.u., 6.70e-7 apart.
    #[test]
    fn the_field_energy_is_quadratic_in_b() {
        let molecule = water_molecule();
        let (options, state) = state_for(&molecule);
        let config = MagneticFieldOptions::default();
        let chi = |strength: f64| {
            let run = magnetic_field_scf(&state, &options, [0.0, strength, 0.0], &config)
                .expect("finite-B SCF");
            assert!(run.converged, "finite-B SCF: {:?}", run.warnings);
            -2.0 * run.breakdown.magnetic.expect("field contribution") / (strength * strength)
        };
        let small = chi(0.25);
        let large = chi(0.5);
        assert!(small < 0.0, "water must be diamagnetic, got {small:e}");
        let relative = (large - small).abs() / small.abs();
        // Threshold 1e-3 relative. The residual is the genuine B^4 term of
        // the model (the phase resummation and the density response are not
        // exactly quadratic), which scales as B^2 and is therefore ~4x larger
        // at the doubled field; a spurious LINEAR term would instead grow as
        // 1/B and put the two ~100% apart.
        assert!(
            relative <= 1.0e-3,
            "chi drifted {relative:e} between B = 0.25 and B = 0.5 a.u. \
             ({small:e} vs {large:e}) — the energy is not quadratic in B"
        );
    }

    /// `H(B)` is Hermitian — ASSERTED over the whole iteration, never
    /// symmetrized (design §8.1 N3).
    ///
    /// MEASURED on water at `B = (0.3, −0.2, 0.5)` a.u.: the largest
    /// Hermiticity defect over the 5 SCF cycles is 1.110e-16, and the state
    /// really is complex — `max |Im H(B)| = 2.029e-3`,
    /// `max |Im P| = 5.085e-3`.
    #[test]
    fn the_finite_field_hamiltonian_is_hermitian_over_the_whole_iteration() {
        let molecule = water_molecule();
        let (options, state) = state_for(&molecule);
        let run = magnetic_field_scf(
            &state,
            &options,
            [0.3, -0.2, 0.5],
            &MagneticFieldOptions::default(),
        )
        .expect("finite-B SCF");
        // Threshold 1e-12 absolute on a Fock whose entries are order 1: the
        // construction is exactly Hermitian (each block is Theta o (Hermitian)
        // or an X^dagger ... X chain), so only rounding survives.
        assert!(
            run.hermiticity_defect <= 1.0e-12,
            "H(B) Hermiticity defect {:e}",
            run.hermiticity_defect
        );
        assert!(
            run.density.hermiticity_defect() <= 1.0e-12,
            "the converged density is not Hermitian: {:e}",
            run.density.hermiticity_defect()
        );
        // The state is genuinely complex — otherwise the gate above would be
        // a statement about a real symmetric matrix.
        assert!(
            run.fock.im.max_abs() > 1.0e-8,
            "H(B) has no imaginary part ({:e}) — the London phase did not reach the Fock",
            run.fock.im.max_abs()
        );
        assert!(
            run.density.im.max_abs() > 1.0e-10,
            "the converged density is real ({:e}) — the field did not reach the state",
            run.density.im.max_abs()
        );
    }

    /// Convergence reporting (design §2.2): an artificially starved cycle
    /// budget returns its numbers WITH `converged = false` and a warning.
    #[test]
    fn an_unconverged_finite_field_scf_reports_itself() {
        let molecule = water_molecule();
        let (options, state) = state_for(&molecule);
        let config = MagneticFieldOptions {
            include_zero_field_reference: false,
            scf: ComplexScfOptions {
                max_cycles: 1,
                ..ComplexScfOptions::default()
            },
            ..MagneticFieldOptions::default()
        };
        let run = magnetic_field_scf(&state, &options, [0.0, 0.0, 0.5], &config)
            .expect("a starved SCF still returns its numbers");
        assert!(!run.converged, "one cycle cannot be converged");
        assert!(
            run.warnings
                .iter()
                .any(|line| line.starts_with("WARNING [bfield-scf]")),
            "an unconverged run must carry its warning: {:?}",
            run.warnings
        );
        assert!(run.residual.is_finite());
        assert!(run.breakdown.magnetic.is_none());
    }

    /// The energy breakdown NAMES the field's contribution and adds up.
    ///
    /// MEASURED on water at `B = (0, 0.5, 0)` a.u.: total −7.005072644941 Eh,
    /// term sum 8.88e-16 Eh away from it, `T^mag` leg 7.0151e-6 Eh, ACP
    /// −2.432961 Eh, exchange −1.237574 Eh, and the field's contribution
    /// `E(B) − E(0)` = +1.2325e-5 Eh.
    #[test]
    fn the_energy_breakdown_names_the_field_contribution_and_adds_up() {
        let molecule = water_molecule();
        let (options, state) = state_for(&molecule);
        let run = magnetic_field_scf(
            &state,
            &options,
            [0.0, 0.5, 0.0],
            &MagneticFieldOptions::default(),
        )
        .expect("finite-B SCF");
        let charge_sum: f64 = run.breakdown.charge_terms.iter().map(|(_, e)| e).sum();
        let assembled = run.breakdown.h0
            + charge_sum
            + run.breakdown.acp
            + run.breakdown.exchange
            + run.breakdown.tmag;
        let residual = (assembled - run.breakdown.total).abs();
        // Threshold 1e-12 Eh on a ~-7 Eh total: the two sums differ only in
        // summation order (production accumulates the charge terms inside its
        // own stage). MEASURED 8.88e-16 Eh.
        assert!(
            residual <= 1.0e-12,
            "the breakdown does not add up: {assembled:.15e} vs {:.15e} ({residual:e})",
            run.breakdown.total
        );
        let magnetic = run.breakdown.magnetic.expect("the field's contribution");
        assert!(magnetic > 0.0, "a diamagnetic molecule raises its energy");
        assert!(
            run.breakdown
                .charge_terms
                .iter()
                .any(|(name, _)| name == "charge.second"),
            "production's own charge-term names must survive into the breakdown"
        );
        assert!(
            run.warnings
                .iter()
                .any(|line| line.contains("MODEL EXTENSION")),
            "the T^mag declaration must reach the caller: {:?}",
            run.warnings
        );
    }

    /// PBC is refused BY NAME with a real roadmap stage — never a plausible
    /// number (design §8.4: a uniform `B` breaks lattice translation, so there
    /// is no Bloch Hamiltonian at all).
    #[test]
    fn a_periodic_cell_is_refused_by_name() {
        let cell =
            crate::periodic::Lattice::new([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]])
                .expect("cell");
        let molecule = water_molecule().with_cell(cell);
        let options = GeneratedScfOptions::default();
        let state = calculator()
            .generate_scf_state(&molecule, options.clone())
            .expect("periodic SCF state");
        let error = magnetic_field_scf(
            &state,
            &options,
            [0.0, 0.0, 0.1],
            &MagneticFieldOptions::default(),
        )
        .unwrap_err();
        let GxtbError::InvalidInput(message) = &error else {
            panic!("expected InvalidInput, got {error:?}");
        };
        assert!(
            message.contains("magnetic translation group")
                && message.contains("periodic_magnetic_scf"),
            "{message}"
        );
    }

    /// The shipped pair-midpoint evaluation reports its distance from the full
    /// operator-valued phase rather than hiding it (design §8.1 N2).
    ///
    /// The size of that distance is the module's main known limitation, so
    /// the gate LOCKS IN the two facts that bound it rather than leaving them
    /// as prose:
    ///
    /// - the defect is EXACTLY zero on every `s`–`s` block (the reference
    ///   point may be moved anywhere along the `R_μν` axis without
    ///   approximation);
    /// - it is NOT small elsewhere — MEASURED on water,
    ///   `max|Λ_full − Λ_Peierls| = [1.207e-3, 1.816e-3, 1.816e-3]` against
    ///   `max|Λ_full| = [1.207e-3, 1.940e-3, 1.816e-3]`.
    #[test]
    fn the_peierls_distance_from_the_full_operator_phase_is_reported() {
        let molecule = water_molecule();
        let (options, state) = state_for(&molecule);

        let run = magnetic_field_scf(
            &state,
            &options,
            [0.0, 0.0, 0.5],
            &MagneticFieldOptions::default(),
        )
        .expect("finite-B SCF");
        assert!(
            run.peierls_defect.iter().all(|value| value.is_finite()),
            "the N2 diagnostic must be a number"
        );
        assert!(
            run.warnings.iter().any(|line| line.contains("Peierls")),
            "the N2 diagnostic must reach the caller: {:?}",
            run.warnings
        );

        // The s-s claim, asserted: restricted to `s`-`s` blocks the defect is
        // EXACTLY zero, so what the diagnostic above measures lives entirely
        // on blocks carrying angular momentum.
        let phase = LondonPhase::new(
            &state.scc_potential,
            [0.0, 0.0, 0.5],
            LondonPhaseModel::PairMidpoint,
        )
        .expect("phase");
        let full = crate::magnetic::giao::london_overlap_first_derivative(&state.scc_potential)
            .expect("full London metric response");
        let scale = 1.0 / (2.0 * crate::magnetic::giao::SPEED_OF_LIGHT_AU);
        let mut ss_defect = 0.0_f64;
        let mut ss_pairs = 0usize;
        for left in &state.scc_potential.shells {
            for right in &state.scc_potential.shells {
                if left.angular_momentum != 0 || right.angular_momentum != 0 {
                    continue;
                }
                ss_pairs += 1;
                let (mu, nu) = (left.ao_offset, right.ao_offset);
                let a = phase.ao_center[mu];
                let b = phase.ao_center[nu];
                let cross = [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ];
                for axis in 0..3 {
                    let peierls = scale * cross[axis] * state.scc_potential.overlap[(mu, nu)];
                    ss_defect = ss_defect.max((full[axis][(mu, nu)] - peierls).abs());
                }
            }
        }
        assert!(ss_pairs > 1, "the water fixture must have s-s pairs");
        // Threshold 1e-15 absolute: the identity is exact, so this is the
        // rounding of a cross product times an overlap. MEASURED 0.0.
        assert!(
            ss_defect <= 1.0e-15,
            "the Peierls phase is supposed to be EXACT on s-s blocks, defect {ss_defect:e}"
        );
        let worst = run
            .peierls_defect
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(*value));
        assert!(
            worst > 1.0e-6,
            "the N2 diagnostic collapsed to {worst:e} — the fixture cannot show the limitation \
             the module documents"
        );
    }

    /// The complex exchange REDUCES to production's, bitwise, at zero field —
    /// the piece of the zero-field gate that is easiest to break silently,
    /// isolated so a failure names the exchange rather than the whole Fock.
    #[test]
    fn the_complex_exchange_reduces_to_production_bitwise_at_zero_field() {
        let molecule = water_molecule();
        let (_options, state) = state_for(&molecule);
        let density = state.scf.density.clone();
        let inputs = crate::magnetic::scf_complex::exchange_inputs(
            &state.scc_potential,
            &state.shell_charges,
        )
        .expect("the water fixture has the unified exchange enabled");
        let reference = crate::formula::fock::kfock_unified_with_adjoint(
            &density,
            &state.scc_potential.overlap,
            &inputs.kernel.g_shell,
            &inputs.kernel.k_atom,
            &inputs.kernel.shell_lambda,
            &inputs.kernel.ri,
            &state.scc_potential.ao_shell,
            &inputs.kernel.ao_atom,
        )
        .expect("production exchange");
        let complex = complex_unified_exchange(
            &ComplexMatrix::from_real(density.clone()),
            &ComplexMatrix::from_real(state.scc_potential.overlap.clone()),
            &inputs.kernel.g_shell,
            &inputs.kernel.k_atom,
            &inputs.kernel.shell_lambda,
            &inputs.kernel.ri,
            &state.scc_potential.ao_shell,
            &inputs.kernel.ao_atom,
        )
        .expect("complex exchange");
        assert_eq!(
            complex.energy.to_bits(),
            reference.energy.to_bits(),
            "exchange energy {:.17e} vs {:.17e}",
            complex.energy,
            reference.energy
        );
        for row in 0..density.nrows() {
            for col in 0..density.ncols() {
                assert_eq!(complex.fock.im[(row, col)], 0.0);
                assert_eq!(
                    complex.fock.re[(row, col)].to_bits(),
                    reference.fock[(row, col)].to_bits(),
                    "exchange Fock at ({row},{col})"
                );
            }
        }
        for row in 0..inputs.kernel.shell_lambda.nrows() {
            for col in 0..inputs.kernel.shell_lambda.ncols() {
                assert_eq!(
                    complex.lambda_adjoint[(row, col)].to_bits(),
                    reference.lambda_adjoint[(row, col)].to_bits(),
                    "lambda adjoint at ({row},{col})"
                );
            }
        }
        for shell in 0..inputs.kernel.ri.len() {
            assert_eq!(
                complex.ri_adjoint[shell].to_bits(),
                reference.ri_adjoint[shell].to_bits(),
                "RI adjoint at shell {shell}"
            );
        }
    }

    /// The GEOMETRY adjoints of the phased exchange — `∂E_x/∂S(B)`,
    /// `∂E_x/∂γ`, `∂E_x/∂κ` — reduce to production's at `B = 0`, BITWISE.
    ///
    /// This is the gate on the backward sweep the finite-`B` geometry gradient
    /// is built from. The chain rule with `ᵀ → †` is not checked by the SCF
    /// (which never reads these three), so without this test a transposed
    /// factor or a dropped `k1` back-substitution would surface only as an FD
    /// mismatch several layers up.
    ///
    /// It also asserts that asking for the geometry adjoints does not move the
    /// energy, Fock or `λ`/`RI` words — the buffers are disjoint, and this is
    /// the measurement that says so.
    #[test]
    fn the_complex_exchange_geometry_adjoints_reduce_to_production_bitwise_at_zero_field() {
        let molecule = water_molecule();
        let (_options, state) = state_for(&molecule);
        let density = state.scf.density.clone();
        let inputs = crate::magnetic::scf_complex::exchange_inputs(
            &state.scc_potential,
            &state.shell_charges,
        )
        .expect("the water fixture has the unified exchange enabled");
        let reference = crate::formula::fock::kfock_unified_with_adjoint(
            &density,
            &state.scc_potential.overlap,
            &inputs.kernel.g_shell,
            &inputs.kernel.k_atom,
            &inputs.kernel.shell_lambda,
            &inputs.kernel.ri,
            &state.scc_potential.ao_shell,
            &inputs.kernel.ao_atom,
        )
        .expect("production exchange");
        let complex_density = ComplexMatrix::from_real(density.clone());
        let complex_overlap = ComplexMatrix::from_real(state.scc_potential.overlap.clone());
        let evaluate = |geometry: bool| {
            let call = if geometry {
                crate::magnetic::scf_complex::complex_unified_exchange_with_geometry_adjoints
            } else {
                complex_unified_exchange
            };
            call(
                &complex_density,
                &complex_overlap,
                &inputs.kernel.g_shell,
                &inputs.kernel.k_atom,
                &inputs.kernel.shell_lambda,
                &inputs.kernel.ri,
                &state.scc_potential.ao_shell,
                &inputs.kernel.ao_atom,
            )
            .expect("complex exchange")
        };
        let plain = evaluate(false);
        let full = evaluate(true);
        assert!(plain.geometry.is_none());
        let geometry = full
            .geometry
            .as_ref()
            .expect("the geometry entry point returns the adjoints");

        // (1) The SCF-facing outputs are untouched by the extra sweep.
        assert_eq!(full.energy.to_bits(), plain.energy.to_bits());
        for row in 0..density.nrows() {
            for col in 0..density.ncols() {
                assert_eq!(
                    full.fock.re[(row, col)].to_bits(),
                    plain.fock.re[(row, col)].to_bits(),
                    "Fock re at ({row},{col})"
                );
                assert_eq!(
                    full.fock.im[(row, col)].to_bits(),
                    plain.fock.im[(row, col)].to_bits(),
                    "Fock im at ({row},{col})"
                );
            }
        }
        for row in 0..inputs.kernel.shell_lambda.nrows() {
            for col in 0..inputs.kernel.shell_lambda.ncols() {
                assert_eq!(
                    full.lambda_adjoint[(row, col)].to_bits(),
                    plain.lambda_adjoint[(row, col)].to_bits(),
                    "lambda adjoint at ({row},{col})"
                );
            }
        }
        for shell in 0..inputs.kernel.ri.len() {
            assert_eq!(
                full.ri_adjoint[shell].to_bits(),
                plain.ri_adjoint[shell].to_bits()
            );
        }

        // (2) The three geometry adjoints ARE production's, bitwise.
        for row in 0..density.nrows() {
            for col in 0..density.ncols() {
                assert_eq!(
                    geometry.overlap.im[(row, col)],
                    0.0,
                    "the metric adjoint's imaginary channel at zero field ({row},{col})"
                );
                assert_eq!(
                    geometry.overlap.re[(row, col)].to_bits(),
                    reference.overlap_adjoint[(row, col)].to_bits(),
                    "metric adjoint at ({row},{col}): {:.17e} vs {:.17e}",
                    geometry.overlap.re[(row, col)],
                    reference.overlap_adjoint[(row, col)]
                );
            }
        }
        for row in 0..inputs.kernel.g_shell.nrows() {
            for col in 0..inputs.kernel.g_shell.ncols() {
                assert_eq!(
                    geometry.gamma[(row, col)].to_bits(),
                    reference.gamma_adjoint[(row, col)].to_bits(),
                    "gamma adjoint at ({row},{col})"
                );
            }
        }
        for row in 0..inputs.kernel.k_atom.nrows() {
            for col in 0..inputs.kernel.k_atom.ncols() {
                assert_eq!(
                    geometry.bocorr[(row, col)].to_bits(),
                    reference.bocorr_adjoint[(row, col)].to_bits(),
                    "bocorr adjoint at ({row},{col})"
                );
            }
        }

        // (3) NON-VACUITY: none of the three is a zero matrix, so the
        //     bit-identity above is a statement about real numbers rather than
        //     about three agreeing zeros. MEASURED on this fixture (water,
        //     `gxtb` q-vSZP): max|∂E_x/∂S| = 1.0527e0,
        //     max|∂E_x/∂γ| = 2.0471e0, max|∂E_x/∂κ| = 4.4235e-1. The `1e-1`
        //     floors below are two orders under the smallest of the three.
        assert!(
            geometry.overlap.re.max_abs() > 1.0e-1,
            "metric adjoint max|.| = {:.3e}",
            geometry.overlap.re.max_abs()
        );
        assert!(
            geometry.gamma.max_abs() > 1.0e-1,
            "gamma adjoint max|.| = {:.3e}",
            geometry.gamma.max_abs()
        );
        assert!(
            geometry.bocorr.max_abs() > 1.0e-1,
            "bocorr adjoint max|.| = {:.3e}",
            geometry.bocorr.max_abs()
        );
    }

    // ---------------------------------------------------------------------
    // The FULL OPERATOR-VALUED phase (LondonPhaseModel::FullOperator).
    // ---------------------------------------------------------------------

    /// The `FullOperator` fixture: the two families the model REFUSES (the H0
    /// anisotropy and the AES multipoles, see [`super::super::full_phase`]) are
    /// turned off explicitly, rather than the model appearing to cover them.
    /// Everything else — `H0` through `S̃`, the metric, the charge stage, the
    /// unified exchange and the ACP projector — carries the full operator
    /// phase.
    fn state_without_anisotropy(molecule: &Molecule) -> (GeneratedScfOptions, GeneratedScfState) {
        let options = GeneratedScfOptions {
            include_h0_anisotropy: false,
            include_aes: false,
            ..GeneratedScfOptions::default()
        };
        let state = calculator()
            .generate_scf_state(molecule, options.clone())
            .expect("SCF state");
        (options, state)
    }

    fn full_operator_config() -> MagneticFieldOptions {
        MagneticFieldOptions {
            phase_model: LondonPhaseModel::FullOperator,
            ..MagneticFieldOptions::default()
        }
    }

    #[test]
    fn the_full_operator_phase_converges_with_generated_h0_anisotropy() {
        let molecule = water_molecule();
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let options = GeneratedScfOptions {
            include_aes: false,
            ..Default::default()
        };
        let state = calculator.generate_scf_state(&molecule, options.clone()).unwrap();
        assert!(state.electronic_state.h0_anisotropy.as_ref().unwrap().max_abs() > 1e-4);
        let field = [0.3, -0.2, 0.5];
        let result = magnetic_field_scf(&state, &options, field, &full_operator_config())
            .unwrap();
        println!("H2O full London with H0 anisotropy: SCF residual {:.9e}, Hermiticity {:.9e}",
            result.residual, result.hermiticity_defect);
        assert!(result.converged && result.hermiticity_defect < 1e-12);
    }

    /// THE scale-and-sign gate on the new closed-form engine: the imaginary
    /// part of the full operator-valued metric, differentiated at `B = 0`,
    /// must be the INDEPENDENT closed form
    /// [`super::super::giao::london_overlap_first_derivative`].
    ///
    /// This is what pins the engine's absolute normalization (the `Δ`
    /// formulation of [`super::super::london`] guarantees only that `B = 0`
    /// reduces to production, not that the correction has the right size) and
    /// its SIGN. Nothing else in the module compares the two.
    ///
    /// MEASURED on the `FullOperator` water fixture at `B = (0, 0, 1e-4)`
    /// a.u.: `max |Im S(B)/B_z − Λ^{(z)}| = 1.7607e-16` against
    /// `max |Λ^{(z)}| = 1.815643e-3` — 9.6976e-14 relative.
    #[test]
    fn the_full_operator_metric_reproduces_the_closed_form_london_first_derivative() {
        let molecule = water_molecule();
        let (options, state) = state_without_anisotropy(&molecule);
        let strength = 1.0e-4;
        let field = [0.0, 0.0, strength];
        let blocks = FullOperatorBlocks::build(&state, &options, field).expect("full blocks");
        let phase = LondonPhase::new(&state.scc_potential, field, LondonPhaseModel::FullOperator)
            .expect("phase");
        let metric = phase.apply_complex(&blocks.overlap);
        let reference =
            crate::magnetic::giao::london_overlap_first_derivative(&state.scc_potential)
                .expect("closed-form London metric response");

        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for row in 0..metric.nrows() {
            for col in 0..metric.ncols() {
                let ratio = metric.im[(row, col)] / strength;
                worst = worst.max((ratio - reference[2][(row, col)]).abs());
                scale = scale.max(reference[2][(row, col)].abs());
            }
        }
        println!(
            "MEASURED metric-vs-closed-form: worst {worst:.6e}, scale {scale:.6e}, relative {:.6e}",
            worst / scale
        );
        assert!(
            scale > 1.0e-6,
            "the closed-form response collapsed to {scale:e} — the gate would be vacuous"
        );
        // Threshold 1e-9 absolute. The residual is the O(B^2) truncation of a
        // ONE-SIDED ratio (the exponential's third-order term), measured at
        // 5.98e-13; a normalization or sign error in the new engine would put
        // the two 2|Lambda| = 3.6e-3 apart.
        assert!(
            worst <= 1.0e-9,
            "the full operator-valued metric does not reproduce the closed-form London first \
             derivative: {worst:e} against a scale of {scale:e}"
        );
    }

    /// The `s`–`s` ANCHOR, as an EXACT algebraic statement rather than a
    /// tolerance.
    ///
    /// For two `s` functions the Cartesian powers are all zero, so every
    /// complex shift `P′ − A`, `P′ − B`, `P′ − o` enters at power zero and
    /// DROPS OUT: the operator factor `W` is real, `exp(−|u|²/4p) S`. Hence
    /// the full operator-valued phase equals the Peierls one on `s`–`s` blocks
    /// at first order in `B` exactly — `Im W ≡ 0.0`, not "≈ 0" — and differs
    /// only by the real `O(B²)` Gaussian damping.
    ///
    /// MEASURED on the `FullOperator` water fixture at
    /// `B = (0.3, −0.2, 0.5)` a.u.: `max |Im W^S|` over `s`–`s` blocks is
    /// **0.0 exactly**, while over ALL blocks it is 1.269902e-3 (against
    /// `max |S| = 1.0`); the `s`–`s` real damping `max |Re W^S − S|` is
    /// 2.396077e-6, a factor 530 below the `O(B)` correction it is being
    /// distinguished from.
    #[test]
    fn the_full_operator_phase_is_exact_on_s_s_blocks() {
        let molecule = water_molecule();
        let (options, state) = state_without_anisotropy(&molecule);
        let field = [0.3, -0.2, 0.5];
        let blocks = FullOperatorBlocks::build(&state, &options, field).expect("full blocks");
        let potential = &state.scc_potential;

        let mut ss_imaginary = 0.0_f64;
        let mut ss_real = 0.0_f64;
        let mut ss_pairs = 0usize;
        for left in &potential.shells {
            for right in &potential.shells {
                if left.angular_momentum != 0 || right.angular_momentum != 0 {
                    continue;
                }
                ss_pairs += 1;
                let (mu, nu) = (left.ao_offset, right.ao_offset);
                ss_imaginary = ss_imaginary.max(blocks.overlap.im[(mu, nu)].abs());
                ss_real =
                    ss_real.max((blocks.overlap.re[(mu, nu)] - potential.overlap[(mu, nu)]).abs());
            }
        }
        assert!(ss_pairs > 1, "the water fixture must have s-s pairs");
        println!(
            "MEASURED s-s: Im {ss_imaginary:.6e}, Re-damping {ss_real:.6e}, all-block Im {:.6e}, |S| {:.6e}",
            blocks.defect.overlap_imaginary, blocks.defect.overlap_scale
        );
        assert_eq!(
            ss_imaginary, 0.0,
            "the operator-valued phase must be REAL on s-s blocks (the complex product-centre \
             shift enters only at non-zero Cartesian power), got {ss_imaginary:e}"
        );
        // ...and the correction is genuinely non-zero somewhere else, or the
        // statement above would be a statement about a zero matrix.
        assert!(
            blocks.defect.overlap_imaginary > 1.0e-6,
            "the full-minus-Peierls metric correction collapsed to {:e}",
            blocks.defect.overlap_imaginary
        );
        // The remaining s-s difference is the REAL Gaussian damping
        // `exp(−|u|²/4p)`, which is O(B²) and must therefore be far below the
        // O(B) imaginary correction the same field produces off the s-s
        // blocks. MEASURED: 2.396e-6 against an off-block |Im W| of 1.270e-3,
        // a factor of 530.
        assert!(
            ss_real > 0.0 && ss_real < 0.02 * blocks.defect.overlap_imaginary,
            "the s-s difference must be the O(B^2) Gaussian damping only, got {ss_real:e} \
             against an O(B) correction of {:e}",
            blocks.defect.overlap_imaginary
        );
    }

    /// The zero-field bit-identity survives the full operator-valued phase.
    ///
    /// It is structural, not lucky: at `B = 0` every pair wave vector is zero,
    /// so `Δ` is skipped entirely and `W` is the production block; `P_eff′` is
    /// identically zero; and the imaginary-channel production call runs
    /// against a zero overlap and a zero density, contributing an exact `0.0`.
    #[test]
    fn the_zero_field_full_operator_hamiltonian_is_the_production_hamiltonian_bitwise() {
        let molecule = water_molecule();
        let (options, mut state) = state_without_anisotropy(&molecule);
        let density = state.scf.density.clone();

        let h_core = state.h0.clone();
        let (scc_energy, scc_fock) = state
            .scc_potential
            .nonlinear_energy_and_fock(&density)
            .expect("production Fock");
        let mut reference_fock = h_core.clone();
        reference_fock.add_assign(&scc_fock).expect("shape");
        let reference_energy = density.trace_product(&h_core).expect("shape") + scc_energy;

        let (energy, fock) = magnetic_energy_and_fock(
            &state,
            &options,
            [0.0; 3],
            &full_operator_config(),
            &ComplexMatrix::from_real(density.clone()),
        )
        .expect("zero-field full-operator Hamiltonian");

        assert_eq!(
            energy.to_bits(),
            reference_energy.to_bits(),
            "zero-field full-operator energy {energy:.17e} is not bitwise the production energy \
             {reference_energy:.17e}"
        );
        for row in 0..fock.nrows() {
            for col in 0..fock.ncols() {
                assert_eq!(fock.im[(row, col)], 0.0);
                assert_eq!(
                    fock.re[(row, col)].to_bits(),
                    reference_fock[(row, col)].to_bits(),
                    "H(0) differs from the production Fock at ({row},{col}): {:.17e} vs {:.17e}",
                    fock.re[(row, col)],
                    reference_fock[(row, col)]
                );
            }
        }
        assert_eq!(
            energy.to_bits(),
            state.scf.energy_electronic.to_bits(),
            "zero-field energy is not the production SCF's energy_electronic"
        );
    }

    /// design §8.1 gate N1 under the FULL operator-valued phase.
    ///
    /// The covariance is structural here too and the gate says which part is
    /// which: the operator FACTOR `W` is translation INVARIANT (both `r` and
    /// `R_mid` move with the molecule and `u` depends only on `R_μν`), and the
    /// whole gauge lives in the scalar `Θ`, which transforms as `D Θ D†`. A
    /// wrong reference point inside `W` — the one mistake this construction
    /// could make — would break exactly this.
    ///
    /// MEASURED on the `FullOperator` water fixture with
    /// `B = (0.3, −0.2, 0.5)` a.u. and `d = (1.7, −2.3, 0.9)` bohr:
    /// `max |W′ − W| = 4.7649e-16` (the invariance — exact algebra up to
    /// the rounding of the integrals), `E(B)` drift 1.7764e-15 Eh against a
    /// `B = 0` floor of 0.0 Eh and a magnetic energy of 2.835762e-5 Eh. The
    /// gate has TEETH: the same gauge applied WITHOUT moving the molecule
    /// moves `E(B)` by 1.320716e-5 Eh, 0.466× the magnetic energy.
    #[test]
    fn n1_rigid_translation_covariance_holds_under_the_full_operator_phase() {
        let field = [0.3, -0.2, 0.5];
        let displacement = [1.7, -2.3, 0.9];
        let molecule = water_molecule();
        let (options, state) = state_without_anisotropy(&molecule);
        let shifted_molecule = translated(&molecule, displacement);
        let (shifted_options, shifted_state) = state_without_anisotropy(&shifted_molecule);

        // (1) The operator factor `W` is translation INVARIANT.
        let here = FullOperatorBlocks::build(&state, &options, field).expect("blocks");
        let there =
            FullOperatorBlocks::build(&shifted_state, &shifted_options, field).expect("blocks");
        let mut invariance = 0.0_f64;
        for row in 0..here.overlap.nrows() {
            for col in 0..here.overlap.ncols() {
                invariance = invariance
                    .max((here.overlap.re[(row, col)] - there.overlap.re[(row, col)]).abs())
                    .max((here.overlap.im[(row, col)] - there.overlap.im[(row, col)]).abs());
            }
        }
        println!("MEASURED N1 full-operator: W invariance {invariance:.6e}");
        // Threshold 1e-12: the invariance is exact algebra, so only the
        // re-evaluation rounding of the Gaussian integrals survives.
        assert!(
            invariance <= 1.0e-12,
            "the operator factor W is not translation invariant: {invariance:e}"
        );
        assert!(
            here.defect.overlap_imaginary > 1.0e-6,
            "W must actually be complex, or (1) is a statement about the overlap"
        );

        // (2) `E(B)` at the gauge-transported density, exactly as the
        //     pair-midpoint N1 gate does it.
        let config = full_operator_config();
        let run = magnetic_field_scf(&state, &options, field, &config).expect("finite-B SCF");
        assert!(run.converged, "finite-B SCF: {:?}", run.warnings);
        let phase = LondonPhase::new(&state.scc_potential, field, LondonPhaseModel::FullOperator)
            .expect("phase");
        let gauge = phase.translation_gauge(displacement);
        let transported = gauge_transform(&run.density, &gauge);

        let energy = |st: &GeneratedScfState,
                      op: &GeneratedScfOptions,
                      b: [f64; 3],
                      density: &ComplexMatrix| {
            magnetic_energy_and_fock(st, op, b, &config, density)
                .expect("H(B)")
                .0
        };
        let here_b = energy(&state, &options, field, &run.density);
        let there_b = energy(&shifted_state, &shifted_options, field, &transported);
        let here_zero = energy(&state, &options, [0.0; 3], &run.density);
        let there_zero = energy(&shifted_state, &shifted_options, [0.0; 3], &run.density);

        let magnetic = here_b - here_zero;
        assert!(
            magnetic.abs() > 1.0e-6,
            "the field contribution collapsed to {magnetic:e} Eh — the gate would be vacuous"
        );
        let baseline = (there_zero - here_zero).abs();
        let drift = (there_b - here_b).abs();
        let allowance = baseline + 1.0e-8 * magnetic.abs();
        println!(
            "MEASURED N1 full-operator: drift {drift:.6e}, floor {baseline:.6e}, \
             magnetic {magnetic:.6e}"
        );
        assert!(
            drift <= allowance,
            "N1: E(B) moved by {drift:e} Eh under a rigid translation \
             ({here_b:.12e} -> {there_b:.12e}); the B = 0 floor is {baseline:e} Eh and the \
             magnetic energy is {magnetic:e} Eh"
        );

        // TEETH: the same gauge applied WITHOUT moving the molecule must move
        // the energy by an amount comparable to the magnetic energy itself.
        let ungauged = energy(&state, &options, field, &transported);
        let teeth = (ungauged - here_b).abs();
        println!("MEASURED N1 full-operator teeth: {teeth:.6e}");
        assert!(
            teeth > 0.1 * magnetic.abs(),
            "the N1 gauge barely moves the energy when the geometry is NOT moved ({teeth:e} Eh \
             vs {magnetic:e} Eh)"
        );
    }

    /// THE headline measurement of molecular GIAO conventions: how far the two Hamiltonians
    /// actually are apart, at the level of the quantity a caller consumes.
    ///
    /// Both models are run on the SAME fixture (`include_h0_anisotropy =
    /// false`, so `FullOperator` is not refused), at the same field, and the
    /// field's contribution `E(B) − E(0)` is compared. The point is that the
    /// difference is REPORTED, not assumed small — the module's own docs say
    /// the dropped perpendicular moment is the same size as the kept part on
    /// two of three axes.
    ///
    /// MEASURED on the `FullOperator` water fixture at `B = (0, 0.5, 0)`
    /// a.u.: Peierls `E(B) − E(0) = +1.279633e-5` Eh, full operator
    /// `+1.676797e-5` Eh — **3.1037e-1 relative apart**. The operator-valued
    /// phase is NOT a small correction to this quantity: it changes `χ_yy` by
    /// 31%, which is the energy-level statement of the module's own metric
    /// measurement (the dropped perpendicular moment is the same size as the
    /// kept part). The per-family `max |Im W|` behind it: `S` 9.0782e-4,
    /// `S̃` 8.6542e-4, ACP 1.4805e-3; the `O(B²)` real damping is
    /// `S` 1.9952e-6, `S̃` 8.4263e-6.
    ///
    /// The full-operator energy is still QUADRATIC in `B`, which is what says
    /// the 31% is a change of Hamiltonian and not a spurious linear term:
    /// MEASURED `χ_yy(B=0.25) = −1.341440e-4`, `χ_yy(B=0.5) = −1.341438e-4`,
    /// 1.5e-6 apart.
    #[test]
    fn the_full_operator_and_peierls_hamiltonians_are_measurably_different() {
        let molecule = water_molecule();
        let (options, state) = state_without_anisotropy(&molecule);
        let field = [0.0, 0.5, 0.0];

        let peierls = magnetic_field_scf(&state, &options, field, &MagneticFieldOptions::default())
            .expect("Peierls finite-B SCF");
        let full = magnetic_field_scf(&state, &options, field, &full_operator_config())
            .expect("full-operator finite-B SCF");
        assert!(
            peierls.converged && full.converged,
            "both finite-B SCFs must converge: {:?} / {:?}",
            peierls.warnings,
            full.warnings
        );

        // The full-operator Hamiltonian is Hermitian too — ASSERTED, never
        // symmetrized. This is the live check on the two-channel Fock
        // recombination: an antisymmetric channel silently symmetrized inside
        // a production assembly would make Im H(B) symmetric.
        assert!(
            full.hermiticity_defect <= 1.0e-12,
            "the full-operator H(B) Hermiticity defect is {:e}",
            full.hermiticity_defect
        );
        assert!(
            full.fock.im.max_abs() > 1.0e-8 && full.density.im.max_abs() > 1.0e-10,
            "the full-operator state must be genuinely complex"
        );

        let defect = full
            .full_operator_defect
            .expect("the full-operator run must report its per-family defect");
        assert!(
            defect.overlap_imaginary > 1.0e-6
                && defect.scaled_overlap_imaginary > 1.0e-6
                && defect.acp_imaginary > 1.0e-6,
            "every phased family must carry a non-zero operator correction: {defect:?}"
        );

        let a = peierls.breakdown.magnetic.expect("field contribution");
        let b = full.breakdown.magnetic.expect("field contribution");
        println!(
            "MEASURED E(B)-E(0) at B=(0,0.5,0): Peierls {a:.6e} Eh, full operator {b:.6e} Eh, \
             relative {:.4e}; defect {defect:?}",
            (b - a).abs() / a.abs()
        );
        assert!(
            a > 0.0 && b > 0.0,
            "water must stay diamagnetic: {a:e} / {b:e}"
        );
        let relative = (b - a).abs() / a.abs();
        // NOT a tolerance: a lower bound that the two Hamiltonians really do
        // differ, so a future change that silently routed FullOperator back to
        // the Peierls blocks would fail here.
        assert!(
            relative > 1.0e-6,
            "the two phase models gave the same field energy ({a:e} vs {b:e}) — the full \
             operator-valued phase is not reaching the Hamiltonian"
        );

        // The full-operator field energy must still be QUADRATIC in `B`: a
        // real closed-shell ground state has no first-order magnetic energy,
        // so `χ = −2[E(B)−E(0)]/B²` must be field-independent. This is the
        // check that the (large) difference above is a genuine change of
        // Hamiltonian rather than a spurious linear term let in by the second
        // contraction — a mis-signed `Im W` channel would show up as a `1/B`
        // drift.
        let config = full_operator_config();
        let chi = |strength: f64| {
            let run = magnetic_field_scf(&state, &options, [0.0, strength, 0.0], &config)
                .expect("finite-B SCF");
            assert!(run.converged, "finite-B SCF: {:?}", run.warnings);
            -2.0 * run.breakdown.magnetic.expect("field contribution") / (strength * strength)
        };
        let small = chi(0.25);
        let large = chi(0.5);
        println!("MEASURED full-operator chi_yy: B=0.25 {small:.6e}, B=0.5 {large:.6e}");
        assert!(small < 0.0, "water must be diamagnetic, got {small:e}");
        let drift = (large - small).abs() / small.abs();
        // Threshold 1e-3 relative, the same the pair-midpoint gate uses; the
        // residual is the model's genuine B^4 term.
        assert!(
            drift <= 1.0e-3,
            "the full-operator chi drifted {drift:e} between B = 0.25 and B = 0.5 a.u. \
             ({small:e} vs {large:e}) — the energy is not quadratic in B"
        );
    }

    #[test]
    fn full_operator_aes_fock_is_the_gradient_at_complex_density() {
        let molecule = water_molecule();
        let (options, state) = state_for(&molecule);
        assert!(state.scc_potential.aes_enabled);
        let field = [0.3, -0.2, 0.5];
        let config = full_operator_config();
        let mut builder = build_magnetic_fock(&state, &options, field, &config).unwrap();
        let solution = magnetic_field_scf(&state, &options, field, &config).unwrap();
        assert!(solution.converged, "{:?}", solution.warnings);
        assert!(solution.hermiticity_defect < 1e-12);
        let (_, fock) = builder.energy_and_fock(&solution.density).unwrap();
        let blocks = FullOperatorBlocks::build(&state, &options, field).unwrap();
        let [_, imaginary] = blocks.aes.unwrap();
        let max_moment = imaginary.values().flat_map(|entry| {
            entry.left_gauge.iter().chain(entry.right_gauge.iter().flatten())
        }).map(Matrix::max_abs).fold(0.0_f64, f64::max);
        assert!(max_moment > 1e-5);
        let n = fock.nrows();
        let mut errors = [0.0_f64; 4];
        let mut extrapolated = 0.0_f64;
        for i in 0..n {
            for j in i..n {
                for imaginary in [false, true] {
                    if i == j && imaginary {
                        continue;
                    }
                    let mut direction = ComplexMatrix::zeros(n, n);
                    if imaginary {
                        direction.im[(i, j)] = 1.0;
                        direction.im[(j, i)] = -1.0;
                    } else {
                        direction.re[(i, j)] = 1.0;
                        direction.re[(j, i)] = 1.0;
                    }
                    let expected = direction.trace_product_real(&fock).unwrap();
                    let mut derivative = [0.0; 4];
                    for (k, width) in [0.008, 0.004, 0.002, 0.001].into_iter().enumerate() {
                        let at = |builder: &mut MagneticFock<'_>, sign| {
                            let mut density = solution.density.clone();
                            density.add_assign(&direction.scaled(sign * width)).unwrap();
                            builder.energy_and_fock(&density).unwrap().0
                        };
                        derivative[k] = (at(&mut builder, 1.0) - at(&mut builder, -1.0)) / (2.0 * width);
                        errors[k] = errors[k].max((derivative[k] - expected).abs());
                    }
                    extrapolated = extrapolated.max(
                        ((4.0 * derivative[3] - derivative[2]) / 3.0 - expected).abs(),
                    );
                }
            }
        }
        println!(
            "H2O full London AES max |Im W| {max_moment:.9e}, residual {:.9e}, Hermiticity {:.9e}, finite-density Fock differences {errors:?}, Richardson {extrapolated:.9e}",
            solution.residual, solution.hermiticity_defect,
        );
        assert!((3.5..=4.5).contains(&(errors[0] / errors[1])));
        assert!(extrapolated < 1e-8);
    }

    // ---------------------------------------------------------------------
    // The DRIVER option (GeneratedScfOptions::magnetic_field).
    // ---------------------------------------------------------------------

    /// THE binding gate of the driver wiring: a caller reaches a finite-`B`
    /// state through the ORDINARY entry point, and `magnetic_field = None`
    /// leaves every existing number BITWISE unchanged.
    ///
    /// The bit-identity is what makes the branch safe, and it is structural:
    /// `attach_magnetic_field` returns on the `None` immediately, after the
    /// state is already complete, so nothing about the real SCF can depend on
    /// the option existing. The gate compares the two runs' converged energy,
    /// density and orbital energies `to_bits`.
    ///
    /// MEASURED on water at `B = (0, 0.5, 0)` a.u. through
    /// `generate_scf_state`: the zero-field energy, density and orbital
    /// energies are bit-identical, and the attached finite-`B` state reports
    /// `converged = true` in 5 cycles at residual 7.868e-8 with
    /// `E(B) − E(0) = +1.232504e-5` Eh.
    #[test]
    fn the_driver_option_reaches_a_finite_b_state_and_none_is_bit_identical() {
        let molecule = water_molecule();
        let plain = GeneratedScfOptions::default();
        let plain_state = calculator()
            .generate_scf_state(&molecule, plain.clone())
            .expect("plain SCF state");
        assert!(
            plain_state.magnetic_field.is_none(),
            "a run without the option must not carry a finite-B state"
        );

        let with_field = GeneratedScfOptions {
            magnetic_field: Some(MagneticFieldRequest::new([0.0, 0.5, 0.0])),
            ..GeneratedScfOptions::default()
        };
        let field_state = calculator()
            .generate_scf_state(&molecule, with_field)
            .expect("finite-B SCF state");

        // (1) The REAL state is untouched, bit for bit.
        assert_eq!(
            field_state.scf.energy_electronic.to_bits(),
            plain_state.scf.energy_electronic.to_bits(),
            "the magnetic option perturbed the zero-field electronic energy"
        );
        for row in 0..plain_state.scf.density.nrows() {
            for col in 0..plain_state.scf.density.ncols() {
                assert_eq!(
                    field_state.scf.density[(row, col)].to_bits(),
                    plain_state.scf.density[(row, col)].to_bits(),
                    "the magnetic option perturbed the zero-field density at ({row},{col})"
                );
            }
        }
        for (a, b) in field_state
            .scf
            .orbital_energies
            .iter()
            .zip(plain_state.scf.orbital_energies.iter())
        {
            assert_eq!(a.to_bits(), b.to_bits(), "orbital energies moved");
        }

        // (2) ...and the finite-`B` state IS there, with its reporting
        //     contract intact (design §2.2) and the field's contribution named.
        let run = field_state
            .magnetic_field
            .as_ref()
            .expect("the driver must attach the finite-B state");
        assert_eq!(run.field, [0.0, 0.5, 0.0]);
        assert!(run.converged, "finite-B SCF: {:?}", run.warnings);
        assert!(run.residual.is_finite() && run.residual <= 1.0e-7);
        assert!(run.hermiticity_defect <= 1.0e-12);
        let magnetic = run
            .breakdown
            .magnetic
            .expect("the energy breakdown must carry the field's contribution");
        println!(
            "MEASURED driver-wired finite-B: cycles {} residual {:.3e} E(B)-E(0) {:.6e} Eh",
            run.cycles, run.residual, magnetic
        );
        assert!(
            magnetic > 0.0,
            "a diamagnetic molecule raises its energy in a field: {magnetic:e}"
        );
        assert!(
            run.warnings
                .iter()
                .any(|line| line.contains("MODEL EXTENSION")),
            "the T^mag declaration must survive the driver: {:?}",
            run.warnings
        );
    }

    /// A typed refusal from the finite-`B` Hamiltonian propagates OUT of the
    /// ordinary entry point rather than leaving `magnetic_field` silently
    /// `None` — the failure mode a `let _ = ...` in the driver would create.
    #[test]
    fn a_driver_level_magnetic_refusal_is_not_swallowed() {
        let cell =
            crate::periodic::Lattice::new([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]])
                .expect("cell");
        let molecule = water_molecule().with_cell(cell);
        let options = GeneratedScfOptions {
            magnetic_field: Some(MagneticFieldRequest::new([0.0, 0.0, 0.1])),
            ..GeneratedScfOptions::default()
        };
        let error = calculator()
            .generate_scf_state(&molecule, options)
            .unwrap_err();
        let GxtbError::InvalidInput(message) = &error else {
            panic!("expected the refusal to reach the caller, got {error:?}");
        };
        assert!(message.contains("magnetic translation group"));
    }

    // ---------------------------------------------------------------------
    // OPEN SHELL: the spin-Zeeman coupling and the finite-`B` UHF reference.
    // ---------------------------------------------------------------------

    fn diatomic(z: u8, separation: f64, multiplicity: u8) -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: z,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: z,
                    position: [0.0, 0.0, separation],
                },
            ],
            0,
            multiplicity,
        )
        .expect("diatomic")
    }

    fn single_atom(z: u8, multiplicity: u8) -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![Atom {
                atomic_number: z,
                position: [0.0, 0.0, 0.0],
            }],
            0,
            multiplicity,
        )
        .expect("atom")
    }

    /// The open-shell water CATION — a real doublet fixture, not a toy.
    fn water_cation() -> Molecule {
        let neutral = water_molecule();
        Molecule::with_charge_and_multiplicity(neutral.atoms().to_vec(), 1, 2)
            .expect("water cation")
    }

    /// THE hard gate of the open-shell branch: at `B = 0` the finite-`B` UHF
    /// Hamiltonian IS production's unrestricted Hamiltonian.
    ///
    /// Compared against `integrals::build_generated_unrestricted_focks_for_variables`
    /// at the production converged α/β densities — the same object, assembled
    /// by production's own code. The energy is compared `to_bits`; the Focks
    /// are compared to 1e-14 absolute rather than bitwise because production
    /// applies a final `symmetrize()` this module deliberately does NOT (the design notes
    /// §8.1 N3: assert Hermiticity, never impose it), and that averaging moves
    /// the last bit of an already-symmetric matrix.
    ///
    /// MEASURED on the water cation: the energy is bit-identical and the
    /// largest Fock deviation is 1.110223e-16 — one ulp of the symmetrize.
    #[test]
    fn the_zero_field_open_shell_hamiltonian_is_the_production_uhf_hamiltonian() {
        let molecule = water_cation();
        let (options, state) = state_for(&molecule);
        let unrestricted = state
            .unrestricted_scf
            .as_ref()
            .expect("the water cation must take the unrestricted path");

        let mut builder = build_magnetic_unrestricted_fock(
            &state,
            &options,
            [0.0; 3],
            &MagneticFieldOptions::default(),
        )
        .expect("open-shell builder");
        let (energy, alpha_fock, beta_fock) = builder
            .energy_and_focks(
                &ComplexMatrix::from_real(unrestricted.alpha_density.clone()),
                &ComplexMatrix::from_real(unrestricted.beta_density.clone()),
            )
            .expect("H(0)");

        let mut h_core = state.h0.clone();
        if let Some(anisotropy) = state.electronic_state.h0_anisotropy.as_ref() {
            h_core.add_assign(anisotropy).expect("shape");
        }
        let electrons = state
            .electronic_state
            .electron_count
            .expect("electron count");
        let (alpha_electrons, beta_electrons) =
            crate::integrals::unrestricted_electron_counts(electrons, molecule.spin_multiplicity())
                .expect("counts")
                .expect("open shell");
        let input = crate::scf::UnrestrictedScfInput {
            h_core: h_core.clone(),
            overlap: state.scc_potential.overlap.clone(),
            alpha_electrons,
            beta_electrons,
            initial_alpha_density: None,
            initial_beta_density: None,
        };
        let mut potential = state.scc_potential.clone();
        let total = crate::integrals::summed_spin_density(
            &unrestricted.alpha_density,
            &unrestricted.beta_density,
        )
        .expect("total density");
        let variables = potential
            .scc_variables_from_density(&total)
            .expect("variables");
        let (reference_alpha, reference_beta, reference_energy) =
            crate::integrals::build_generated_unrestricted_focks_for_variables(
                &input,
                &mut potential,
                &unrestricted.alpha_density,
                &unrestricted.beta_density,
                &variables,
            )
            .expect("production UHF Fock");

        assert_eq!(
            energy.to_bits(),
            reference_energy.to_bits(),
            "zero-field UHF energy {energy:.17e} is not bitwise production's {reference_energy:.17e}"
        );
        let mut worst = 0.0_f64;
        for row in 0..alpha_fock.nrows() {
            for col in 0..alpha_fock.ncols() {
                assert_eq!(alpha_fock.im[(row, col)], 0.0);
                assert_eq!(beta_fock.im[(row, col)], 0.0);
                worst = worst
                    .max((alpha_fock.re[(row, col)] - reference_alpha[(row, col)]).abs())
                    .max((beta_fock.re[(row, col)] - reference_beta[(row, col)]).abs());
            }
        }
        println!("MEASURED zero-field UHF Fock deviation: {worst:.6e}");
        assert!(
            worst <= 1.0e-14,
            "the zero-field UHF Fock differs from production by {worst:e}"
        );
    }

    /// The open-shell finite-`B` SCF converges, is Hermitian (ASSERTED, never
    /// symmetrized) and carries a genuinely complex state — the design §8.1 N3
    /// identity, now on two channels.
    ///
    /// MEASURED on the water cation at `B = (0.3, −0.2, 0.5)` a.u.:
    /// converged in 49 cycles at residual 8.787e-8, Hermiticity defect
    /// 1.110e-16, `max |Im P^α| = 1.881e-3`, `max |Im P^β| = 1.344e-2`,
    /// spin-Zeeman energy −2.251803e-3 Eh and spin-polarization energy
    /// −3.154560e-2 Eh.
    #[test]
    fn the_open_shell_finite_field_scf_is_hermitian_and_complex() {
        let molecule = water_cation();
        let (options, state) = state_for(&molecule);
        let run = magnetic_field_scf(
            &state,
            &options,
            [0.3, -0.2, 0.5],
            &MagneticFieldOptions::default(),
        )
        .expect("open-shell finite-B SCF");
        let spin = run.spin.as_ref().expect("the open-shell channels");
        println!(
            "MEASURED open-shell finite-B: converged={} cycles={} residual={:.3e} \
             herm={:.3e} ImPa={:.3e} ImPb={:.3e} spin_zeeman={:.6e} spin={:.6e}",
            run.converged,
            run.cycles,
            run.residual,
            run.hermiticity_defect,
            spin.alpha_density.im.max_abs(),
            spin.beta_density.im.max_abs(),
            run.breakdown.spin_zeeman,
            run.breakdown.spin
        );
        assert!(run.converged, "open-shell finite-B SCF: {:?}", run.warnings);
        assert!(
            run.hermiticity_defect <= 1.0e-12,
            "H(B) Hermiticity defect {:e}",
            run.hermiticity_defect
        );
        assert!(
            spin.alpha_density.im.max_abs() > 1.0e-10 && spin.beta_density.im.max_abs() > 1.0e-10,
            "both channels must be genuinely complex"
        );
        assert_eq!(spin.alpha_electrons, spin.beta_electrons + 1);
        assert!(
            spin.spin_z() > 0.0,
            "the doublet must carry S_z = +1/2, got {}",
            spin.spin_z()
        );
    }

    /// The spin-Zeeman term IS the metric shift it claims to be — the exact
    /// statement that makes the reuse of
    /// [`crate::spin::shell_spin_field_ao_operator`] correct.
    ///
    /// Being `∓(g_e μ_B/2)|B| S(B)`, it must (i) move every orbital energy of
    /// its channel by exactly that constant, in opposite directions, and
    /// (ii) leave the converged density untouched at fixed `(N_α, N_β)`. Both
    /// are asserted against the SAME run with `include_spin_zeeman = false`,
    /// so the gate compares two shipped Hamiltonians rather than a formula
    /// against itself.
    ///
    /// MEASURED on the water cation at `B = (0, 0, 40)` a.u. = 6.86e4 T
    /// (`shift = −1.461163e-1` Eh): the largest orbital-energy deviation from
    /// the predicted rigid shift is 1.304512e-15 Eh in the α channel and
    /// 1.249001e-15 Eh in the β channel, the density is unchanged to
    /// 5.551115e-16, and the reported spin-Zeeman energy is −1.461163e-1 Eh
    /// against a predicted `shift·(N_α−N_β)` of −1.461163e-1 Eh. The
    /// field's contribution `E(B) − E(0)` is −1.441764e-1 Eh with the term
    /// and +1.939929e-3 Eh without it — the Zeeman leg is 74× the orbital one
    /// and of the OPPOSITE sign.
    #[test]
    fn the_spin_zeeman_term_is_a_rigid_metric_shift() {
        let molecule = water_cation();
        let (options, state) = state_for(&molecule);
        let field = [0.0, 0.0, 40.0];
        let with = MagneticFieldOptions::default();
        let without = MagneticFieldOptions {
            include_spin_zeeman: false,
            ..MagneticFieldOptions::default()
        };
        let a = magnetic_field_scf(&state, &options, field, &with).expect("with Zeeman");
        let b = magnetic_field_scf(&state, &options, field, &without).expect("without Zeeman");
        assert!(a.converged && b.converged, "both runs must converge");
        let sa = a.spin.as_ref().expect("channels");
        let sb = b.spin.as_ref().expect("channels");

        let magnitude = field[2];
        let shift = -0.5 * ELECTRON_G_FACTOR * BOHR_MAGNETON_AU * magnitude;
        let mut worst_alpha = 0.0_f64;
        let mut worst_beta = 0.0_f64;
        for (x, y) in sa
            .alpha_orbital_energies
            .iter()
            .zip(sb.alpha_orbital_energies.iter())
        {
            worst_alpha = worst_alpha.max((x - y - shift).abs());
        }
        for (x, y) in sa
            .beta_orbital_energies
            .iter()
            .zip(sb.beta_orbital_energies.iter())
        {
            worst_beta = worst_beta.max((x - y + shift).abs());
        }
        let mut density_move = 0.0_f64;
        for row in 0..sa.alpha_density.nrows() {
            for col in 0..sa.alpha_density.ncols() {
                density_move = density_move
                    .max((sa.alpha_density.re[(row, col)] - sb.alpha_density.re[(row, col)]).abs())
                    .max((sa.alpha_density.im[(row, col)] - sb.alpha_density.im[(row, col)]).abs());
            }
        }
        let predicted = shift * (sa.alpha_electrons as f64 - sa.beta_electrons as f64);
        println!(
            "MEASURED spin-Zeeman: shift {shift:.6e} Eh, alpha dev {worst_alpha:.6e}, \
             beta dev {worst_beta:.6e}, density move {density_move:.6e}, energy {:.6e} vs \
             predicted {predicted:.6e}, E(B)-E(0) with {:.6e} without {:.6e}",
            a.breakdown.spin_zeeman,
            a.breakdown.magnetic.expect("field contribution"),
            b.breakdown.magnetic.expect("field contribution")
        );
        // Threshold 1e-10 Eh on a ~0.4 Eh shift: the statement is exact
        // algebra (`H + cS` has the same eigenvectors and shifted eigenvalues),
        // so only the SCF's own stopping noise and f64 rounding survive.
        assert!(
            worst_alpha <= 1.0e-10 && worst_beta <= 1.0e-10,
            "the spin-Zeeman term is not a rigid metric shift: alpha {worst_alpha:e}, \
             beta {worst_beta:e} against a predicted shift of {shift:e} Eh"
        );
        assert!(
            density_move <= 1.0e-10,
            "the spin-Zeeman term moved the density by {density_move:e} at fixed fillings"
        );
        assert!(
            (a.breakdown.spin_zeeman - predicted).abs() <= 1.0e-10,
            "the reported spin-Zeeman energy {:e} is not shift*(N_a-N_b) = {predicted:e}",
            a.breakdown.spin_zeeman
        );
        assert_eq!(
            b.breakdown.spin_zeeman, 0.0,
            "include_spin_zeeman = false must carry no Zeeman energy at all"
        );
    }

    /// design §8.1 gate N1 for the OPEN-SHELL assembly.
    ///
    /// The restricted N1 gate cannot see the three things the open-shell Fock
    /// adds: the SAME-SPIN exchange (three phased `S·P·S` chains instead of
    /// one), the spin-polarization shell potential, and the spin-Zeeman
    /// operator built on the phased metric. Each of those is covariant only if
    /// every phase in it is right, so this is a live test of exactly the new
    /// code — the pair-local charge stage is covariant by construction.
    ///
    /// Both channels' densities are transported by the same diagonal gauge
    /// `D = diag(e^{iφ_μ})`, and `E(B)` is compared at fixed densities (the
    /// restricted gate's reasoning: re-converging would fold the SCF's own
    /// stopping noise into the comparison).
    ///
    /// MEASURED on the water cation with `B = (0.3, −0.2, 0.5)` a.u. and
    /// `d = (1.7, −2.3, 0.9)` bohr: `E(B)` drift 1.776357e-15 Eh against a
    /// `B = 0` floor of 0.0 Eh and a magnetic energy of −4.361651e-5 Eh. The
    /// gate has TEETH: the same gauge WITHOUT moving the molecule moves
    /// `E(B)` by 1.916912e-5 Eh, 0.44× the magnetic energy.
    #[test]
    fn n1_rigid_translation_covariance_holds_for_the_open_shell_assembly() {
        let field = [0.3, -0.2, 0.5];
        let displacement = [1.7, -2.3, 0.9];
        let molecule = water_cation();
        let (options, state) = state_for(&molecule);
        let shifted_molecule = Molecule::with_charge_and_multiplicity(
            translated(&molecule, displacement).atoms().to_vec(),
            1,
            2,
        )
        .expect("shifted cation");
        let (shifted_options, shifted_state) = state_for(&shifted_molecule);
        // The spin-Zeeman term is switched OFF, and that is not a weakening.
        // It is `c·S(B)` with `c` a constant, so its energy is
        // `c·(N_α − N_β)` — invariant under ANY diagonal gauge, exactly and
        // trivially. Leaving it in would only inflate `E(B) − E(0)` by
        // 2.25e-3 Eh of gauge-invariant constant and make the TEETH check
        // (which divides by that number) weaker, not stronger.
        let config = MagneticFieldOptions {
            include_spin_zeeman: false,
            ..MagneticFieldOptions::default()
        };

        let run = magnetic_field_scf(&state, &options, field, &config).expect("finite-B UHF");
        assert!(run.converged, "finite-B UHF: {:?}", run.warnings);
        let channels = run.spin.as_ref().expect("channels");
        let phase = LondonPhase::new(&state.scc_potential, field, LondonPhaseModel::PairMidpoint)
            .expect("phase");
        let gauge = phase.translation_gauge(displacement);
        let transported_alpha = gauge_transform(&channels.alpha_density, &gauge);
        let transported_beta = gauge_transform(&channels.beta_density, &gauge);

        let energy = |st: &GeneratedScfState,
                      op: &GeneratedScfOptions,
                      b: [f64; 3],
                      alpha: &ComplexMatrix,
                      beta: &ComplexMatrix| {
            let mut builder =
                build_magnetic_unrestricted_fock(st, op, b, &config).expect("builder");
            builder.energy_and_focks(alpha, beta).expect("H(B)").0
        };
        let here_b = energy(
            &state,
            &options,
            field,
            &channels.alpha_density,
            &channels.beta_density,
        );
        let there_b = energy(
            &shifted_state,
            &shifted_options,
            field,
            &transported_alpha,
            &transported_beta,
        );
        let here_zero = energy(
            &state,
            &options,
            [0.0; 3],
            &channels.alpha_density,
            &channels.beta_density,
        );
        let there_zero = energy(
            &shifted_state,
            &shifted_options,
            [0.0; 3],
            &channels.alpha_density,
            &channels.beta_density,
        );
        let magnetic = here_b - here_zero;
        let baseline = (there_zero - here_zero).abs();
        let drift = (there_b - here_b).abs();
        let ungauged = energy(
            &state,
            &options,
            field,
            &transported_alpha,
            &transported_beta,
        );
        let teeth = (ungauged - here_b).abs();
        println!(
            "MEASURED open-shell N1: drift {drift:.6e}, floor {baseline:.6e}, \
             magnetic {magnetic:.6e}, teeth {teeth:.6e}"
        );
        assert!(
            magnetic.abs() > 1.0e-6,
            "the field contribution collapsed to {magnetic:e} Eh"
        );
        assert!(
            drift <= baseline + 1.0e-8 * magnetic.abs(),
            "N1 (open shell): E(B) moved by {drift:e} Eh under a rigid translation; the B = 0 \
             floor is {baseline:e} Eh and the magnetic energy is {magnetic:e} Eh"
        );
        assert!(
            teeth > 0.1 * magnetic.abs(),
            "the N1 gauge barely moves the open-shell energy when the geometry is NOT moved \
             ({teeth:e} Eh vs {magnetic:e} Eh)"
        );
    }

    /// The declared `T^mag` extension dominates the OPEN-SHELL field energy
    /// too — the off/on contrast, on the branch that has a second magnetic
    /// term (the spin-Zeeman one) competing with it.
    ///
    /// Run with the spin-Zeeman term OFF so the contrast isolates the orbital
    /// extension. The field is along `y` for the same reason the restricted
    /// gate uses it: water is planar in `xz`, so a field along `z` leaves the
    /// pair phase identically 1 and the comparison would be vacuous.
    ///
    /// MEASURED on the water cation at `B = (0, 0.5, 0)` a.u.:
    /// `E(B) − E(0)` is `+9.480844e-6` Eh with `T^mag` and `−1.978818e-7` Eh
    /// from phase inheritance alone — a factor of 48, and of the OPPOSITE
    /// sign.
    #[test]
    fn the_tmag_extension_dominates_the_open_shell_field_energy() {
        let molecule = water_cation();
        let (options, state) = state_for(&molecule);
        let field = [0.0, 0.5, 0.0];
        let base = MagneticFieldOptions {
            include_spin_zeeman: false,
            ..MagneticFieldOptions::default()
        };
        let with = MagneticFieldOptions {
            model: MagneticModel::LondonPhasePlusTmag,
            ..base.clone()
        };
        let without = MagneticFieldOptions {
            model: MagneticModel::LondonPhaseInheritance,
            ..base
        };
        let a = magnetic_field_scf(&state, &options, field, &with).expect("with T^mag");
        let b = magnetic_field_scf(&state, &options, field, &without).expect("without T^mag");
        assert!(a.converged && b.converged, "both runs must converge");
        let with_tmag = a.breakdown.magnetic.expect("field contribution");
        let without_tmag = b.breakdown.magnetic.expect("field contribution");
        println!(
            "MEASURED open-shell T^mag contrast: with {with_tmag:.6e} Eh, without \
             {without_tmag:.6e} Eh"
        );
        assert!(
            without_tmag != 0.0,
            "the field direction must make the pair phase live, or this is vacuous"
        );
        assert!(
            with_tmag.abs() > 10.0 * without_tmag.abs(),
            "the T^mag extension ({with_tmag:e}) does not dominate phase inheritance \
             ({without_tmag:e})"
        );
        assert_eq!(b.breakdown.tmag, 0.0);
        assert!(a.breakdown.tmag != 0.0);
        assert_eq!(
            a.breakdown.spin_zeeman, 0.0,
            "the spin-Zeeman term was switched off for this contrast"
        );
    }

    #[test]
    fn the_open_shell_full_operator_phase_converges_and_reverses() {
        let molecule = water_cation();
        let options = GeneratedScfOptions::default();
        let state = calculator()
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF state");
        let config = MagneticFieldOptions {
            include_spin_zeeman: false,
            ..full_operator_config()
        };
        let field = [0.3, -0.2, 0.5];
        let plus = magnetic_field_scf(&state, &options, field, &config).unwrap();
        let minus = magnetic_field_scf(&state, &options, field.map(|x| -x), &config).unwrap();
        let zero = magnetic_field_scf(&state, &options, [0.0; 3], &config).unwrap();
        let pair_zero = magnetic_field_scf(&state, &options, [0.0; 3], &MagneticFieldOptions {
            phase_model: LondonPhaseModel::PairMidpoint,
            ..config.clone()
        }).unwrap();
        assert!(plus.converged && minus.converged && zero.converged && pair_zero.converged);
        assert!(plus.hermiticity_defect < 1e-12);
        assert!(plus.full_operator_defect.unwrap().overlap_imaginary > 1e-5);
        assert!(plus.density.im.max_abs() > 1e-6);
        assert!((plus.breakdown.total - minus.breakdown.total).abs() < 1e-10);
        assert!((zero.breakdown.total - pair_zero.breakdown.total).abs() < 1e-10);
        let alpha_beta_plus = plus.spin.as_ref().unwrap();
        let alpha_beta_minus = minus.spin.as_ref().unwrap();
        for (a, b) in [
            (&alpha_beta_plus.alpha_density, &alpha_beta_minus.alpha_density),
            (&alpha_beta_plus.beta_density, &alpha_beta_minus.beta_density),
        ] {
            assert!(a.re.sub(&b.re).unwrap().max_abs() < 1e-9);
            let mut reversed_imaginary = a.im.clone();
            reversed_imaginary.add_assign(&b.im).unwrap();
            assert!(reversed_imaginary.max_abs() < 1e-9);
        }
    }

    // ---------------------------------------------------------------------
    // The PHYSICS the finite-`B` state is supposed to show. These are
    // MEASURED OBSERVATIONS reported with lower bounds on the effect, not
    // accuracy gates: g-xTB is not parameterized for magnetic response
    // (module docs), so what is asserted is that the mechanism is present and
    // has the right sign and scaling, never that a number is right.
    // ---------------------------------------------------------------------

    /// One converged finite-`B` electronic energy, without the second
    /// (zero-field) solve the breakdown would otherwise run.
    fn field_energy(
        molecule: &Molecule,
        field: [f64; 3],
        config: &MagneticFieldOptions,
    ) -> Option<f64> {
        let options = GeneratedScfOptions::default();
        let state = calculator()
            .generate_scf_state(molecule, options.clone())
            .ok()?;
        let mut config = config.clone();
        config.include_zero_field_reference = false;
        let run = magnetic_field_scf(&state, &options, field, &config).ok()?;
        run.converged.then_some(run.breakdown.total)
    }

    /// The SPIN-ZEEMAN term drags a closed-shell system toward an open-shell
    /// solution: the triplet–singlet gap closes linearly in `|B|` and CROSSES.
    ///
    /// H₂ at 1.4 bohr, scanned in `|B|`. The singlet is the restricted
    /// finite-`B` state (whose spin-Zeeman energy is structurally zero,
    /// `N_α = N_β`); the triplet is the collinear UHF one, which the field
    /// lowers by `−(g_e μ_B/2)|B|(N_α − N_β) = −1.0012 |B|` Eh. The crossing
    /// is the physical statement: above it the ground state is spin-polarized.
    ///
    /// MEASURED (`B` in the GAUSSIAN atomic units of [`BOHR_MAGNETON_AU`],
    /// 1 a.u. = 1715.3 T):
    ///
    /// ```text
    ///   B (a.u.)     B (T)      E_singlet      E_triplet        gap (Eh)
    ///      0        0          −1.163052589   −0.483236017    +6.798166e-1
    ///     30        5.146e4    −1.143174485   −0.686516375    +4.566581e-1
    ///     60        1.029e5    −1.083540174   −0.858008553    +2.255316e-1
    ///     90        1.544e5    −0.984149655   −0.997712550    −1.356289e-2
    ///    120        2.058e5    −0.845002929   −1.105628366    −2.606254e-1
    ///    150        2.573e5    −0.666099996   −1.181756001    −5.156560e-1
    /// ```
    ///
    /// The crossover is at **88.30 a.u. = 1.5145e5 T**. At that field the
    /// spin-Zeeman leg of the gap is −6.450904e-1 Eh and the ORBITAL leg
    /// −5.863021e-2 Eh — 9.09% of it, so the crossing is driven by the spin
    /// term, which is what the gate asserts.
    #[test]
    fn the_spin_zeeman_drags_a_closed_shell_system_toward_an_open_shell_solution() {
        let config = MagneticFieldOptions::default();
        let singlet = diatomic(1, 1.4, 1);
        let triplet = diatomic(1, 1.4, 3);
        let mut table = Vec::new();
        for strength in [0.0, 30.0, 60.0, 90.0, 120.0, 150.0] {
            let field = [0.0, 0.0, strength];
            let (Some(a), Some(b)) = (
                field_energy(&singlet, field, &config),
                field_energy(&triplet, field, &config),
            ) else {
                continue;
            };
            println!(
                "MEASURED crossover B={strength:.2} a.u. ({:.3e} T): E_singlet {a:.9} Eh, \
                 E_triplet {b:.9} Eh, gap {:.6e} Eh",
                strength * TESLA_PER_ATOMIC_UNIT,
                b - a
            );
            table.push((strength, b - a));
        }
        assert!(table.len() >= 5, "the scan must produce a table");
        let zero_gap = table[0].1;
        assert!(
            zero_gap > 0.0,
            "H2 must be a closed-shell singlet at B = 0, gap {zero_gap:e} Eh"
        );
        for window in table.windows(2) {
            assert!(
                window[1].1 < window[0].1,
                "the triplet-singlet gap must fall with |B|: {:?} -> {:?}",
                window[0],
                window[1]
            );
        }
        let last = table.last().expect("table");
        assert!(
            last.1 < 0.0,
            "the gap never crossed within the scan (final {:e} Eh at B = {:.2} a.u.) — the \
             spin-Zeeman term is not driving the system open",
            last.1,
            last.0
        );
        // WHICH term closes the gap: the spin-Zeeman leg is exactly
        // `−g_e μ_B |B| (N_α−N_β)/2 · 2` and can be subtracted, leaving the
        // ORBITAL contribution. The gate is that the crossing is driven by the
        // spin term — otherwise the test would be reporting a diamagnetic
        // accident under a spin-Zeeman name.
        let crossing = table
            .windows(2)
            .find(|w| w[0].1 > 0.0 && w[1].1 <= 0.0)
            .map(|w| w[0].0 + (w[1].0 - w[0].0) * w[0].1 / (w[0].1 - w[1].1))
            .expect("the gap crossed, so a bracketing pair exists");
        let zeeman_leg = -ELECTRON_G_FACTOR * BOHR_MAGNETON_AU * crossing;
        let orbital_leg = (last.1 - zero_gap) / last.0 * crossing - zeeman_leg;
        println!(
            "MEASURED crossover field {crossing:.4} a.u. = {:.4e} T; at that field the \
             spin-Zeeman leg of the gap is {zeeman_leg:.6e} Eh and the orbital leg \
             {orbital_leg:.6e} Eh ({:.2}% of it)",
            crossing * TESLA_PER_ATOMIC_UNIT,
            100.0 * orbital_leg.abs() / zeeman_leg.abs()
        );
        assert!(
            orbital_leg.abs() < 0.25 * zeeman_leg.abs(),
            "the gap is not being closed by the SPIN-ZEEMAN term: its leg is {zeeman_leg:e} Eh \
             and the orbital leg is {orbital_leg:e} Eh"
        );
    }

    /// The ORBITAL terms induce a circulation and shift the two spin channels'
    /// orbital energies ASYMMETRICALLY.
    ///
    /// Two measurements, both with the spin-Zeeman term switched OFF so what
    /// is seen is the orbital sector alone:
    ///
    /// 1. the induced angular momentum `⟨L⟩ = Re tr[P Θ∘(−iM)]`
    ///    ([`induced_angular_momentum`]) — identically zero at `B = 0` for a
    ///    real ground state, so a non-zero value IS the induced circulation;
    ///    it must be ODD in `B`;
    /// 2. the α/β orbital-energy shifts of an open-shell reference, which the
    ///    orbital terms move by DIFFERENT amounts because the two channels see
    ///    different densities.
    ///
    /// MEASURED on the water cation at `B = (0, 0.5, 0)` a.u. (spin-Zeeman
    /// off): `⟨L⟩ = (1.111e-17, −4.210169e-3, 1.165e-18)` a.u. — along the
    /// field, as it must be — exactly odd in `B` (residual 0.0) and exactly
    /// zero at `B = 0` (0.0). The largest α orbital-energy shift is
    /// 4.945278e-4 Eh and the largest β one 2.617579e-4 Eh, an asymmetry of
    /// 2.327699e-4 Eh — **47% of the α shift itself**, with the spin-Zeeman
    /// term switched off, so it is the orbital sector alone.
    #[test]
    fn the_orbital_terms_induce_a_circulation_and_split_the_channels() {
        let molecule = water_cation();
        let (options, state) = state_for(&molecule);
        let config = MagneticFieldOptions {
            include_spin_zeeman: false,
            ..MagneticFieldOptions::default()
        };
        let field = [0.0, 0.5, 0.0];
        let run = magnetic_field_scf(&state, &options, field, &config).expect("finite-B SCF");
        let flipped =
            magnetic_field_scf(&state, &options, [-field[0], -field[1], -field[2]], &config)
                .expect("finite-B SCF at -B");
        let zero = magnetic_field_scf(&state, &options, [0.0; 3], &config).expect("B = 0");
        assert!(
            run.converged && flipped.converged && zero.converged,
            "all three runs must converge"
        );

        let phase = LondonPhase::new(&state.scc_potential, field, LondonPhaseModel::PairMidpoint)
            .expect("phase");
        let angular =
            induced_angular_momentum(&state.scc_potential, &phase, &run.density).expect("<L>");
        let flipped_phase = LondonPhase::new(
            &state.scc_potential,
            [-field[0], -field[1], -field[2]],
            LondonPhaseModel::PairMidpoint,
        )
        .expect("phase");
        let angular_flipped =
            induced_angular_momentum(&state.scc_potential, &flipped_phase, &flipped.density)
                .expect("<L>");
        let zero_phase = LondonPhase::new(
            &state.scc_potential,
            [0.0; 3],
            LondonPhaseModel::PairMidpoint,
        )
        .expect("phase");
        let angular_zero =
            induced_angular_momentum(&state.scc_potential, &zero_phase, &zero.density)
                .expect("<L>");

        let magnitude = angular.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let parity = (0..3).fold(0.0_f64, |acc, axis| {
            acc.max((angular[axis] + angular_flipped[axis]).abs())
        });
        let residual = angular_zero.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        println!(
            "MEASURED induced <L> at B=(0,0.5,0): [{:.6e}, {:.6e}, {:.6e}] a.u.; \
             odd-in-B residual {parity:.6e}; at B=0 {residual:.6e}",
            angular[0], angular[1], angular[2]
        );
        assert!(
            magnitude > 1.0e-8,
            "no circulation was induced ({magnitude:e}) — the orbital sector is not reaching \
             the density"
        );
        assert!(
            residual <= 1.0e-12,
            "the B = 0 state carries a circulation of {residual:e}, which a real ground state \
             cannot"
        );
        assert!(
            parity <= 1.0e-6 * magnitude.max(1.0e-30) + 1.0e-14,
            "the induced circulation is not ODD in B: {parity:e} against {magnitude:e}"
        );

        // (2) The α/β asymmetry of the orbital-only shifts.
        let spin = run.spin.as_ref().expect("channels");
        let spin_zero = zero.spin.as_ref().expect("channels");
        let worst = |a: &[f64], b: &[f64]| -> f64 {
            a.iter()
                .zip(b.iter())
                .fold(0.0_f64, |acc, (x, y)| acc.max((x - y).abs()))
        };
        let alpha_shift = worst(
            &spin.alpha_orbital_energies,
            &spin_zero.alpha_orbital_energies,
        );
        let beta_shift = worst(
            &spin.beta_orbital_energies,
            &spin_zero.beta_orbital_energies,
        );
        println!(
            "MEASURED orbital-only shifts: alpha {alpha_shift:.6e} Eh, beta {beta_shift:.6e} Eh, \
             asymmetry {:.6e} Eh",
            (alpha_shift - beta_shift).abs()
        );
        assert!(
            alpha_shift > 1.0e-8 && beta_shift > 1.0e-8,
            "the orbital terms must move both channels"
        );
        assert!(
            (alpha_shift - beta_shift).abs() > 1.0e-12,
            "the two channels moved by the SAME amount — with the spin-Zeeman term off, an \
             asymmetry can only come from the orbital sector seeing two different densities"
        );
    }

    /// ULTRA-STRONG FIELDS (`~10⁵ T` and above): the two effects the
    /// literature expects, PROBED — and, where the model does not show them,
    /// said so plainly.
    ///
    /// # Probe 1 — cigar-shaped atomic deformation
    ///
    /// A hydrogen atom in `B ∥ z`, second moments `⟨x²⟩, ⟨y²⟩, ⟨z²⟩` from
    /// [`density_second_moments`] (exact for a one-centre system: the pair
    /// midpoint IS the nucleus and every pair has `R_μν = 0`, so the London
    /// phase is identically one and the whole field coupling is `T^mag`).
    ///
    /// MEASURED at `B = 0, 50, 100, 200` a.u. = up to **3.431e5 T**:
    /// `⟨x²⟩ + ⟨y²⟩ = 1.755831161` bohr² and `⟨z²⟩ = 0.877915580` bohr² at
    /// EVERY field, to the last bit. **The model shows NO cigar deformation
    /// at all** — not a small one, an exactly zero one.
    ///
    /// **Why, and it is not a bug.** Two reasons, and the first is decisive:
    ///
    /// 1. **Parity.** The Langevin operator `(1/8c²)B²(x²+y²)` is EVEN, so it
    ///    cannot couple hydrogen's occupied `s` orbital to the `p` shell
    ///    (`⟨s|x²|p_x⟩ = 0`, the integrand is odd). It could only couple
    ///    `s ↔ s′` or `s ↔ d`, and the q-vSZP hydrogen basis has ONE `s`
    ///    shell and no `d`. The perturbation is therefore diagonal in the
    ///    occupied block: it shifts the orbital energy and leaves the
    ///    eigenvector — hence the density, hence every moment — untouched
    ///    EXACTLY. That is why the change is 0.0 and not merely small.
    /// 2. **The basis exponents.** Even with a richer basis, a genuine
    ///    Landau-type confinement needs the perpendicular exponent to grow
    ///    like `B/2`, i.e. a `B`-DEPENDENT basis. The q-vSZP drivers are the
    ///    charges and the coordination numbers, both real and `B`-even, which
    ///    is precisely this module's own stated assumption ("the
    ///    basis-coefficient response to `B` is zero at this order").
    ///
    /// Task-1's dropped perpendicular moment is NOT the cause: a one-centre
    /// system has `R_μν = 0`, so the Peierls and full-operator phases are
    /// identical there and both are exactly one.
    ///
    /// # Probe 2 — perpendicular paramagnetic bonding
    ///
    /// Triplet H₂ with `B ⊥` the bond, scanned in `R`. The literature
    /// signature is a MINIMUM appearing at finite `R` in a state that is
    /// repulsive at `B = 0` (an antibonding orbital tightened into a bond by
    /// Lorentz confinement).
    ///
    /// MEASURED `E(R) − E(6.5 bohr)` in Eh:
    ///
    /// ```text
    ///   R (bohr)        1.4         2.0         2.6         3.2         4.0         5.0     6.5
    ///   B⊥ = 0     +5.088529e-1 +1.835703e-1 +7.485187e-2 +3.247208e-2 +1.088455e-2 +2.661927e-3  0
    ///   B⊥ = 150   +3.521128e-1 +9.660101e-2 +1.534129e-2 −5.862974e-3 −8.452947e-3 −4.085330e-3  0
    /// ```
    ///
    /// At `B = 0` the triplet curve is monotonically repulsive, as it must be.
    /// At `B⊥ = 150` a.u. = **2.573e5 T** an INTERIOR MINIMUM appears at
    /// `R ≈ 4.0` bohr, 8.453e-3 Eh (0.23 eV) below the `R = 6.5` bohr
    /// reference. **The model DOES show perpendicular paramagnetic bonding**,
    /// which was not expected given the negative cigar result above.
    ///
    /// The mechanism is consistent: the binding here does NOT need the atomic
    /// density to deform (which probe 1 shows it cannot). It comes from the
    /// `T^mag` Langevin block `(1/8c²)⟨(B×(r−R_mid))²⟩`, whose weight on a
    /// pair block grows with the pair's extent PERPENDICULAR to `B` — with
    /// `B ⊥` the bond that is the bond direction itself, so the term is a
    /// transverse confinement acting on the INTERATOMIC blocks. Two honesty
    /// notes: the depth is `[experimental]` (g-xTB is not parameterized for
    /// magnetic response, and nothing here is compared to a reference), and
    /// the Langevin block is referred to the PAIR MIDPOINT — the
    /// GIAO-consistent, translation-invariant choice this module declares —
    /// so the confinement it produces is pair-local by construction.
    #[test]
    fn the_ultra_strong_field_probes_report_what_the_model_does_and_does_not_show() {
        let config = MagneticFieldOptions {
            include_zero_field_reference: false,
            ..MagneticFieldOptions::default()
        };

        // Probe 1: the cigar.
        let atom = single_atom(1, 2);
        let options = GeneratedScfOptions::default();
        let state = calculator()
            .generate_scf_state(&atom, options.clone())
            .expect("H atom state");
        let mut moments = Vec::new();
        for strength in [0.0, 50.0, 100.0, 200.0] {
            let run = magnetic_field_scf(&state, &options, [0.0, 0.0, strength], &config)
                .expect("H atom finite-B SCF");
            assert!(
                run.converged,
                "H atom at B = {strength}: {:?}",
                run.warnings
            );
            let second =
                density_second_moments(&state.scc_potential, &run.density).expect("moments");
            let perpendicular = second[0][0] + second[1][1];
            println!(
                "MEASURED H atom B={strength:.1} a.u. ({:.3e} T): <x2>+<y2> = {perpendicular:.9} \
                 bohr^2, <z2> = {:.9} bohr^2",
                strength * TESLA_PER_ATOMIC_UNIT,
                second[2][2]
            );
            moments.push((strength, perpendicular, second[2][2]));
        }
        let (_, perpendicular_zero, parallel_zero) = moments[0];
        let (strongest, perpendicular_strong, parallel_strong) = *moments.last().expect("moments");
        let perpendicular_change = (perpendicular_strong - perpendicular_zero) / perpendicular_zero;
        let parallel_change = (parallel_strong - parallel_zero) / parallel_zero;
        println!(
            "MEASURED cigar probe at B={strongest:.1} a.u.: perpendicular {perpendicular_change:.4e} \
             relative, parallel {parallel_change:.4e} relative"
        );
        // The SIGN is asserted (a perpendicular EXPANSION would be wrong
        // physics); the SIZE is only reported, because it is the negative
        // result this test exists to record.
        assert!(
            perpendicular_change <= 0.0,
            "a magnetic field cannot EXPAND the density perpendicular to itself: \
             {perpendicular_change:e}"
        );
        assert!(
            perpendicular_change.abs() < 1.0e-2,
            "the perpendicular compression is {perpendicular_change:e}; if this ever becomes an \
             O(1) effect the doc comment above (which says the fixed-exponent basis cannot show \
             the cigar) has stopped being true and must be rewritten"
        );

        // Probe 2: perpendicular paramagnetic bonding in triplet H2.
        for strength in [0.0, 150.0] {
            let field = [strength, 0.0, 0.0]; // perpendicular to the z bond
            let mut curve = Vec::new();
            for separation in [1.4, 2.0, 2.6, 3.2, 4.0, 5.0, 6.5] {
                let molecule = diatomic(1, separation, 3);
                let Some(energy) = field_energy(&molecule, field, &config) else {
                    continue;
                };
                curve.push((separation, energy));
            }
            let reference = curve.last().map(|(_, e)| *e).unwrap_or(0.0);
            let rendered: Vec<String> = curve
                .iter()
                .map(|(r, e)| format!("{r:.1}:{:+.6e}", e - reference))
                .collect();
            println!(
                "MEASURED triplet H2, B_perp = {strength:.1} a.u. ({:.3e} T), E(R)-E(6.5) Eh: {}",
                strength * TESLA_PER_ATOMIC_UNIT,
                rendered.join("  ")
            );
            let bound = curve.windows(3).any(|w| w[1].1 < w[0].1 && w[1].1 < w[2].1);
            println!(
                "MEASURED triplet H2 at B_perp = {strength:.1} a.u.: interior minimum present = \
                 {bound}"
            );
            assert!(
                curve.len() >= 5,
                "the R scan must produce a curve at B = {strength}"
            );
        }
    }

    /// A non-finite field is a statement about the INPUT, so it is
    /// [`GxtbError::InvalidInput`] and not a deferral (design §15(h2)).
    #[test]
    fn a_non_finite_field_is_an_input_error() {
        let molecule = water_molecule();
        let (options, state) = state_for(&molecule);
        let error = magnetic_field_scf(
            &state,
            &options,
            [0.0, f64::NAN, 0.0],
            &MagneticFieldOptions::default(),
        )
        .unwrap_err();
        assert!(
            matches!(error, GxtbError::InvalidInput(_)),
            "expected an input error, got {error:?}"
        );
    }
}
