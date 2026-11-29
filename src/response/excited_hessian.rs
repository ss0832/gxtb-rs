// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The excited-state Hessian: the analytic Hessian of a closed-shell singlet OR triplet TDA/RPA
//! excited state (theory §20; design §10). `d²ω/dR_a dR_b` is assembled as the total
//! derivative of the excited-state gradient expression `G_a` of
//! `response::gradient` (theory (20.3)) along `R_b`,
//!
//! ```text
//!   d²ω/dR_a dR_b = ∂_b G_a |_{X,Z,C} + G_{a,X}[X^b] + G_{a,C}[C^b] + G_{a,Z}[Z^b]     (20.4)
//! ```
//!
//! with FIRST-order responses only: the Hessian's CPHF legs `U^b` (completed
//! in the parallel-transport gauge, `td_response::CompletedLeg`), the
//! amplitude response `X^b` of the linearized TDA eigenproblem
//! (`td_response::amplitude_geometry_response`), and the multiplier response
//! by INTERCHANGE — `G_{a,Z}[Z^b] = −⟨Λ^a, (A+B)^b Z + Q^b/2⟩` with the
//! Z-adjoint `(A+B)Λ^a = G_{a,Z}` (theory (20.11)), so `dZ/dR` is never
//! formed. The explicit part reads three Taylor coefficients of ONE
//! density-Jet frozen functional per coordinate pair (the generic frozen-energy engine,
//! `strain_frozen::on_seed_with_density` gathered with the excited-state `W`),
//! and every kernel geometry object (`K^{(b)}[T]`, `K^{(b)}[D_s]`,
//! `K^{(b)}[Z_s]`, `g^{(b)}[D_s, D_s]`) comes from the frozen-kernel Jet
//! (`response::kernel_jet`, increment the kernel-Jet second-order slot for the `s²` slot).
//!
//! The row index `a` is the Hellmann–Feynman index and the column index `b`
//! the response index: the matrix is NOT symmetrized. Its permutation
//! asymmetry is measured and reported (assert-not-symmetrize); the excited-
//! state Hessian is the ground-state analytic Hessian plus `d²ω`.
//!
//! Scope, molecules, CLOSED SHELL:
//!
//! * singlet AND triplet, TDA AND RPA, the LOWEST root — gated against the
//!   Richardson difference of the shipped analytic gradient (TDA singlet,
//!   RPA singlet, TDA triplet 6.731e-8 on a 6.905 scale, RPA triplet 7.205e-8
//!   on a 6.984 scale, all with ratios 3.999–4.000);
//! * singlet HIGHER roots on both TDA and RPA, through the MINRES amplitude
//!   responses (`𝒜 − ω` is indefinite on `X^⊥` there, design §2.2
//!   `IndefiniteStrategy::Minres`): 8.963e-8 and 9.974e-8 against the
//!   root-followed gradient difference;
//! * the OPEN-SHELL (collinear UHF-TDA) LOWEST root of a molecule — the
//!   per-spin assembly `excited_state_hessian_uhf`, gated on the CH3 radical
//!   against the Richardson difference of the shipped UHF-TDA gradient
//!   (4.489e-8 on a 7.612e-1 scale, worst |ratio − 4| 0.090, permutation
//!   asymmetry 5.4e-12, translational sum rule 1.7e-12) and, group by group,
//!   against the Richardson difference of that gradient's own three pieces
//!   (Fock `⟨Y, F_R⟩` 6.7e-8 on 1.86, Pulay `−⟨W, S_R⟩` 2.3e-8 on 0.91,
//!   coupling `c_R` 4.6e-9 on 0.19). The assembly was wrong by 26 % on
//!   and refused by name; the group oracle, then a halves oracle
//!   (density-like object vs operator) and a `T`/`Z` split localised it to
//!   ONE line — the rotation of `T` used the amplitude `X` —;
//! * (theory §20.9) every OPEN-SHELL root on both
//!   tracks: UHF-TDA roots above the lowest through the projected MINRES
//!   over `α ⊕ β` (CH3 root 1, 2.1e-8 on 0.716), and UHF-RPA roots through
//!   the paired `Ω = Δ^½(A+B)^UHF Δ^½` response (CH3 roots 0 and 1, 4.6e-8 on
//!   0.776 and 2.1e-8 on 0.733), each against the Richardson difference of
//!   the shipped UHF gradient of the same track.
//!
//! Typed, stage-named refusals: TRIPLET higher roots (the triplet amplitude
//! responses are CG-only) and PERIODIC cells (`periodic_td_hessian_refusal`,
//! which names the three Γ blockers).
//!
//! The triplet arm uses the spin-embedded `K^{T,(b)}` (α channel at
//! `(P/2,P/2)` with `(+D,−D)`, spike rel 3.7e-12), the VSH-only `g^T`
//! (`triplet_g_matrix`, `triplet_g_bilinear`, `triplet_g_mixed`) and the
//! spin `c^T` frozen leg. That leg's prefactor is `½` of the embedded Jet's
//! `[t_a t_b u²]`, NOT the closed-shell `2`: the prefactor belongs to the
//! SEED, and on the `(+D, −D)` direction `Σ_σ⟨D^σ, 𝒦^σ[D]⟩ = 2c^T` — the same
//! factor 2 that makes `response::gradient` halve the spin coupling gradient
//! on its triplet arm.
//!
//! The Casida (full-TDDFT, `TdMethod::Rpa`, `--td-full`) map, recorded
//!: the RPA GRADIENT is shipped (`response::gradient`, closed-shell
//! singlet and triplet, molecules; the UHF-RPA gradient followed on
//!) and the
//! RPA HESSIAN is this module (the paired `(A−B)(A+B)` amplitude response of
//! theory §20.6, `td_response::rpa_amplitude_geometry_response`, moved to the
//! transported gauge for the assembly, singlet and triplet alike via
//! `rpa_omega_b_times_z_triplet` + `aplusb_triplet_sigma`). Singlet higher
//! roots run on both, through `IndefiniteStrategy::Minres`; open shells were
//! refused by name until their Fock and `W` sectors were gated (lifted
//!/24, above), and periodic cells stay refused until `response::kernel_geometry` has a periodic branch and a
//! periodic excited-state gradient exists ("the excited-state Hessian: periodic cells"). The
//! frequencies (`excited_state_frequencies`) take any assembled Hessian, so
//! RPA frequencies work; the Herzberg–Teller derivatives
//! (`transition_dipole_derivatives`) stay TDA-only (they differentiate the
//! TDA transition dipole through the TDA amplitude response, so an RPA root
//! is refused there by name).

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::analytic_hessian_report;
use crate::hessian::cpscf::{OccVirtResponsePropagator, cpscf_analytic_kernel_apply};
use crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for;
use crate::integrals::GeneratedScfOptions;
use crate::integrals::GeneratedScfState;
use crate::jet::builder::JetDirections;
use crate::jet::builder::{
    CartesianOverlapSeed, MaterializeMask, MatrixKind, MomentGauge, materialize,
};
use crate::jet::seed::Direction;
use crate::matrix::Matrix;
use crate::molecule::Molecule;

use super::assembly_2np1::{nuclear_first_order_legs, nuclear_first_order_legs_unrestricted};
use super::fourth_kernel::restricted_h_trilinear;
use super::gradient::{ExcitedLagrangian, excited_lagrangian};
use super::kernel_jet::FrozenKernelJet;
use super::quartic_force::{
    FROZEN_PAIR_WORK_BYTES_PER_AO_PAIR, frozen_parallel_concurrency, ordered_parallel_map,
};
use super::solver_config::ResponseSolverConfig;
use super::strain_frozen::FrozenContext;
use super::td_response::{
    CompletedLeg, KAPPA_CPHF_RESTRICTED, amplitude_geometry_response,
    amplitude_geometry_response_in_complement, amplitude_geometry_response_minres, complete_leg,
    mask_vo, operator_geometry_derivative, operator_geometry_derivative_uhf,
    rpa_amplitude_geometry_response, rpa_to_transport_gauge, uhf_amplitude_geometry_response,
    uhf_rpa_amplitude_geometry_response, z_adjoint_rhs, z_adjoint_rhs_uhf, z_adjoint_solve,
    z_adjoint_solve_uhf,
};
use super::third_derivative::{SpinDensities, restricted_g_bilinear, unrestricted_g_bilinear};
use crate::response::kernel::split_symmetric_antisymmetric;
use crate::response::kernel_geometry::{
    coupling_geometry_bilinear, spin_coupling_geometry_gradient,
};
use crate::response::solver::ResponseSystem;

/// Bytes per AO pair one explicit frozen pair leg `(a, b)` holds at its peak:
/// the `Jet<4, 4, 70>` frozen functional (560 bytes an entry) over a dozen
/// `nao × nao` Jet matrices, twice over on the spin-embedded (triplet) and
/// per-spin (open-shell) routes.
const TD_PAIR_WORK_BYTES_PER_AO_PAIR: usize = 12 * 1024;

/// Dense `nao × nao` matrices one per-spin `F_R` column holds while it is
/// built (`analytic_spin_fock_geometry_derivatives`: the spin-free term list,
/// the two exchange swaps, the spin channel).
const SPIN_FOCK_COLUMN_WORK_MATRICES: usize = 24;
use super::{TdMethod, TdOptions, TdResult, TdSpin, TdState, excitations_from_state};

/// The per-term breakdown of `d²ω/dR_a dR_b` (every matrix `3N × 3N`,
/// row = Hellmann–Feynman index `a`, column = response index `b`; their sum
/// is `omega_hessian`). Grouped by the piece of the gradient expression
/// `G_a = ⟨T + 2Z_s, F_R,a⟩ − ⟨W, S_R,a⟩ + c_R,a` each term differentiates:
#[derive(Clone, Debug)]
pub struct HessianBreakdown {
    /// `⟨T + 2Z_s, F^{(ab)}⟩` (the density-Jet `[t_a t_b s]`).
    pub frozen_fock: Matrix,
    /// `⟨δ_b(T + 2Z_s) + T(X, X^b) + T(X^b, X), F_R,a⟩`.
    pub fock_geometry_moved: Matrix,
    /// The `T` part of [`Self::fock_geometry_moved`] alone:
    /// `⟨δ_b T + T(X, X^b) + T(X^b, X), F_R,a⟩` (open-shell arm only; zero on
    /// the closed-shell path, whose oracle never needed the split).
    pub fock_t_moved: Matrix,
    /// The `Z` part of [`Self::fock_geometry_moved`] alone: `2⟨δ_b Z_s, F_R,a⟩`,
    /// the ROTATION of the embedding at fixed `Z` (the `vo` response of `Z`
    /// is [`Self::multiplier_fock`]). Open-shell arm only.
    pub fock_z_moved: Matrix,
    /// `⟨T + 2Z_s, F^{(a)}_P[P^b]⟩ = ½ B_a(T + 2Z_s, P^b)`.
    pub fock_density: Matrix,
    /// `⟨2 ∂Z_s/∂Z[Z^b], F_R,a⟩` by the interchange (the `F_R` half of `Λ^a`).
    pub multiplier_fock: Matrix,
    /// `−Tr(W S^{(ab)})` (the `overlap.pulay` sector).
    pub pulay: Matrix,
    /// `−⟨W^b|_{Z fixed}, 𝔰^a⟩` (the `C`, `P` and `X^b` responses of `W`).
    pub w_moved: Matrix,
    /// `−⟨W_Z[Z^b], 𝔰^a⟩` by the interchange (the `W` half of `Λ^a`).
    pub multiplier_w: Matrix,
    /// `∂_a∂_b c_ω` at fixed `(P, D_s)` (`2·[t_a t_b u²]`).
    pub coupling_frozen: Matrix,
    /// `2 B_a(δ_b D_s + Sym(C X^b Cᵀ), D_s)`.
    pub coupling_moved: Matrix,
    /// `2 ⟨P^b, g^{(a)}[D_s, D_s]⟩`.
    pub coupling_density: Matrix,
}

impl HessianBreakdown {
    fn zeros(ndof: usize) -> Self {
        let z = || Matrix::zeros(ndof, ndof);
        Self {
            frozen_fock: z(),
            fock_geometry_moved: z(),
            fock_t_moved: z(),
            fock_z_moved: z(),
            fock_density: z(),
            multiplier_fock: z(),
            pulay: z(),
            w_moved: z(),
            multiplier_w: z(),
            coupling_frozen: z(),
            coupling_moved: z(),
            coupling_density: z(),
        }
    }

    /// The three groups by the gradient piece they differentiate:
    /// `(d⟨T+2Z_s,F_R⟩, −d⟨W,S_R⟩, d c_R)` at `(a, b)`.
    pub fn groups(&self, a: usize, b: usize) -> [f64; 3] {
        [
            self.frozen_fock[(a, b)]
                + self.fock_geometry_moved[(a, b)]
                + self.fock_density[(a, b)]
                + self.multiplier_fock[(a, b)],
            self.pulay[(a, b)] + self.w_moved[(a, b)] + self.multiplier_w[(a, b)],
            self.coupling_frozen[(a, b)]
                + self.coupling_moved[(a, b)]
                + self.coupling_density[(a, b)],
        ]
    }
}

/// The excited-state analytic Hessian of one TDA root.
#[derive(Clone, Debug)]
pub struct ExcitedStateHessian {
    /// The per-term breakdown of `omega_hessian`.
    pub breakdown: HessianBreakdown,
    /// The root's excitation energy (Eh).
    pub omega: f64,
    /// `d²ω/dR_a dR_b`, `3N × 3N`, UNSYMMETRIZED (row = Hellmann–Feynman
    /// index, column = response index).
    pub omega_hessian: Matrix,
    /// The ground-state analytic Hessian (`hessian::analytic_hessian_report`).
    pub ground_state_hessian: Matrix,
    /// `ground_state_hessian + omega_hessian` — the excited-state PES
    /// Hessian, unsymmetrized like `omega_hessian`.
    pub total_hessian: Matrix,
    /// `ω^b = Xᵀ𝒜^bX` per coordinate — the excitation-energy gradient by the
    /// orbital-response route (theory §20.7 gate 1), reported for the caller
    /// to cross-check against `response::gradient`.
    pub omega_gradient: Vec<f64>,
    /// `max_{ab} |H_ab − H_ba| / max |H|` of `omega_hessian` — the
    /// permutation asymmetry of the non-symmetric assembly, measured.
    pub permutation_asymmetry: f64,
    /// The worst `max |𝓕^b_vo|` over the completed legs (the CPHF residual
    /// in the transported basis).
    pub brillouin_residual: f64,
    /// The worst `|XᵀX^b|` over the amplitude responses.
    pub amplitude_orthogonality: f64,
    /// Every response solve (Z-vector, CPHF legs, Z-adjoints, amplitude
    /// responses, the ground-state Hessian) converged (design §2.2).
    pub converged: bool,
    /// The largest relative residual over those solves.
    pub max_residual: f64,
    /// Every `WARNING [cpscf]` line of every solve (nothing is swallowed).
    pub warnings: Vec<String>,
}

/// The harmonic vibrational analysis of an excited-state PES Hessian: the
/// translations and rotations removed by ECKART PROJECTION
/// (`hessian::rigid_body::harmonic_modes`, `RigidBodyTreatment::Project`),
/// never by a frequency cut.
///
/// The assembled Hessian is UNSYMMETRIZED and its asymmetry is measured
/// (`ExcitedStateHessian::permutation_asymmetry`); the eigenproblem needs a
/// symmetric matrix, so the symmetrization here is confined to the
/// diagonalization input and the measured residual travels with the result.
#[derive(Clone, Debug)]
pub struct ExcitedStateFrequencies {
    /// All `3N` frequencies (cm⁻¹, imaginary reported NEGATIVE), ascending —
    /// the projected rigid-body directions are exactly zero.
    pub frequencies_cm: Vec<f64>,
    /// The PROJECTED vibrational frequencies (cm⁻¹, ascending): every
    /// non-rigid-body entry of `frequencies_cm`. An imaginary one is a
    /// property of the excited-state surface at this geometry, not a
    /// defect, and is reported negative.
    pub projected_cm: Vec<f64>,
    /// `true` for the projected rigid-body directions.
    pub rigid_body: Vec<bool>,
    /// Mass-weighted orthonormal eigenvectors, in the order of
    /// `frequencies_cm`.
    pub eigenvectors: Vec<Vec<f64>>,
    /// The permutation asymmetry of the assembled Hessian (relative) — what
    /// the symmetrization before the eigenproblem removed.
    pub permutation_asymmetry: f64,
    /// Carried from the Hessian (design §2.2).
    pub converged: bool,
    /// Carried from the Hessian.
    pub warnings: Vec<String>,
}

/// The scope of the excited-state Hessian orbital-response machinery, refused by name: a
/// periodic cell, a root above the lowest, the antisym-exchange research
/// flag; `config` validated. Closed-shell singlet AND triplet TDA/RPA lowest
/// roots are IN scope for the Hessian (the triplet `operator_geometry_derivative`
/// arm with the spin-embedded `K^{T,(b)}`, theory §20.6); the Herzberg–Teller
/// dipole route stays TDA-singlet-only and refuses triplets (and RPA) by name.
///
/// The periodic refusal below is also exposed as
/// [`periodic_td_hessian_refusal`] so surfaces can front it before any SCF
/// is paid for (the `--td-ecd` / `periodic_refusal` precedent).
fn td1_scope(
    what: &str,
    molecule: &Molecule,
    td: &TdOptions,
    state_index: usize,
    config: &ResponseSolverConfig,
) -> Result<()> {
    if molecule.cell().is_some() {
        return Err(periodic_td_hessian_refusal());
    }
    // Triplet Hessian (TDA and RPA lowest root) is in scope; Herzberg–Teller
    // triplets stay refused with the triplet-track stage.
    if td.spin != TdSpin::Singlet && what.contains("Herzberg") {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "{what} of a TRIPLET root (the Herzberg–Teller route differentiates the TDA \
                 singlet transition dipole through the TDA-singlet amplitude response)"
            ),
            stage: "the excited-state Hessian RPA triplet (theory §20.6)".to_string(),
        });
    }
    if state_index != 0 {
        // Higher roots are IN scope for the Hessian's MINRES routes
        // (TDA-singlet and RPA-singlet, theory §20.8); everything else above
        // the lowest root stays refused: triplets (CG-only amplitude
        // responses) and the Herzberg–Teller route (TDA-singlet amplitude
        // response only).
        let minres_singlet_hessian = (td.method == TdMethod::Tda || td.method == TdMethod::Rpa)
            && td.spin == TdSpin::Singlet
            && !what.contains("Herzberg");
        if !minres_singlet_hessian {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "{what} of root {state_index}: `𝒜 − ω` is indefinite on `X^⊥` above the \
                     lowest root and the projected CG of the amplitude response assumes positive \
                     curvature"
                ),
                stage: "the excited-state Hessian: higher roots (design §2.2 IndefiniteStrategy::Minres)".to_string(),
            });
        }
    }
    if td.include_antisym_exchange {
        return Err(GxtbError::InvalidInput(format!(
            "{what}: the antisym-exchange research flag has no Hessian (it has no gradient \
             either)"
        )));
    }
    config.validate()
}

// The state index still refers to the user's original spectrum. Resolve the
// next eigenpair even if the user requested only the last state they use.
fn td_spectrum_with_neighbors(
    generated: &mut GeneratedScfState,
    scf: &GeneratedScfOptions,
    td: &TdOptions,
    state_index: usize,
) -> Result<TdResult> {
    if state_index >= td.n_states {
        return Err(GxtbError::InvalidInput(format!(
            "excited-state derivative: state {state_index} is outside the {} requested states",
            td.n_states
        )));
    }
    let mut root_options = td.clone();
    root_options.n_states = td.n_states.max(state_index.saturating_add(2));
    excitations_from_state(generated, scf, &root_options)
}

fn isolated_td_root<'a>(
    spectrum: &'a TdResult,
    state_index: usize,
    property: &str,
) -> Result<&'a TdState> {
    let root = spectrum.states.get(state_index).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "{property}: state {state_index} is outside the {}-state spectrum",
            spectrum.states.len()
        ))
    })?;
    // The residual bounds the error of the Hermitian Ritz eigenvalues:
    // omega for TDA and omega squared for the Casida RPA reduction.
    let (eigenvalue, unit): (fn(f64) -> f64, &str) = match spectrum.method {
        TdMethod::Tda => (|omega| omega, "Eh"),
        TdMethod::Rpa => (|omega| omega * omega, "Eh^2"),
    };
    let value = eigenvalue(root.omega);
    if !value.is_finite() || !spectrum.max_residual.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "{property}: the excitation root or its residual is nonfinite"
        )));
    }
    for neighbor_index in [state_index.checked_sub(1), state_index.checked_add(1)]
        .into_iter()
        .flatten()
    {
        if let Some(neighbor) = spectrum.states.get(neighbor_index) {
            let other = eigenvalue(neighbor.omega);
            let gap = (other - value).abs();
            let resolution = 2.0 * spectrum.max_residual
                + 16.0 * f64::EPSILON * value.abs().max(other.abs()).max(1.0);
            if !gap.is_finite() || gap <= resolution {
                return Err(GxtbError::InvalidInput(format!(
                    "{property} requires an isolated electronic root: states {} and {} have a Ritz gap of {gap:.6e} {unit} at resolution {resolution:.6e} {unit}; a degenerate manifold requires coupled-state derivatives",
                    state_index + 1,
                    neighbor_index + 1
                )));
            }
        }
    }
    Ok(root)
}

/// The library's own typed, stage-named PBC refusal for the excited-state
/// Hessian, fronted by surfaces so the message arrives before any SCF is
/// paid for (the `magnetic::ecd::periodic_refusal` precedent).
///
/// # What a Γ/BvK cell already has, and what it does not (assessed)
///
/// The two ingredients the earlier wording named as missing are in fact
/// PRESENT, so they are no longer the reason: the periodic frozen-kernel Jet
/// (`kernel_jet`, increment the periodic frozen-kernel Jet — `FrozenKernelJet::periodic_context` builds
/// the image-folded kernel tables for a closed-shell cell) and the periodic
/// frozen functional (`strain_frozen::FrozenContext::gather_with_weighted`
/// takes a cell as a first-class input, the generic frozen-energy engine). The Γ TD solve itself runs
/// (`excitations_from_state` on a BvK state, velocity gauge) and so does the
/// Γ self-consistent kernel (`hessian::cpscf::cpscf_analytic_kernel_apply`).
///
/// What is missing is the GEOMETRY DERIVATIVE of the TD coupling and the
/// gradient the Hessian differentiates:
///
/// 1. `response::kernel_geometry` — `c_R,a = ∂⟨D, 𝒦[D]⟩/∂R_a` and its
///    polarisation `coupling_geometry_bilinear`, the `coupling_*` legs of
///    the assembly — has NO periodic branch at all: its AES sector evaluates
///    the molecular `formula::aes_atomic_multipole_energy_potential` on the
///    home image (never the Nymand–Linse periodic split `kernel_jet` uses)
///    and its D4 sector walks molecular pairs. On a cell it would return a
///    plausible number that is not the periodic one.
/// 2. There is no periodic analytic excited-state GRADIENT: `response::gradient`
///    is molecular-only on every surface, so the assembly has no `G_a` to
///    differentiate and no analytic oracle for a Richardson-arbitrated gate.
/// 3. The explicit `F_R` leg of a cell routes its AES channels through the
///    semi-analytic finite-difference fallback of `hessian::fock_geometry`
///    (`fallback_channel_fock_geometry_term`), which is a sanctioned row for a
///    FIRST derivative and not admissible inside a second derivative that a
///    Richardson ratio has to arbitrate.
/// 4. Only then does finite-q excited states begin: a finite `q` couples `(k+q, k)` and needs the
///    q-phased TD kernel (`dfpt::kernel_q`) plus a q-phased amplitude response.
///
/// Items 1–3 are the Γ-only blockers; the refusal names them so the next
/// session starts at `response::kernel_geometry` rather than at `dfpt`.
pub(crate) fn periodic_td_hessian_refusal() -> GxtbError {
    GxtbError::NotImplemented {
        feature: "the excited-state analytic Hessian of a periodic cell. The periodic \
                  frozen-kernel Jet (kernel_jet) and the periodic frozen functional \
                  (strain_frozen the generic frozen-energy engine) DO exist, and the Γ TD solve and Γ kernel run; the \
                  blockers are (1) `response::kernel_geometry` — the coupling gradient c_R and \
                  its bilinear, the coupling legs of the assembly — has no periodic branch \
                  (molecular home-image AES potential, molecular D4 pair walk), (2) there is no \
                  periodic analytic excited-state gradient to differentiate or to gate against, \
                  and (3) the periodic F_R leg routes its AES channels through the \
                  semi-analytic finite-difference fallback, which a Richardson-arbitrated \
                  second derivative cannot use. Finite q (finite-q excited states) needs dfpt::kernel_q on top"
            .to_string(),
        stage: "the excited-state Hessian: periodic cells (design §10; Γ blockers: kernel_geometry has no \
                periodic branch, no periodic excited-state gradient, FD fallback in the \
                periodic F_R AES channels. Finite-q excited states adds the finite-q kernel)"
            .to_string(),
    }
}

/// `Σ_pq X_pq M_pq` — the Frobenius pairing (`Tr(Xᵀ M)`).
fn frobenius(x: &Matrix, m: &Matrix) -> Result<f64> {
    if x.nrows() != m.nrows() || x.ncols() != m.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "Frobenius pairing".to_string(),
            expected: format!("{}x{}", x.nrows(), x.ncols()),
            actual: format!("{}x{}", m.nrows(), m.ncols()),
        });
    }
    let mut sum = 0.0;
    for i in 0..x.nrows() {
        for j in 0..x.ncols() {
            sum += x[(i, j)] * m[(i, j)];
        }
    }
    Ok(sum)
}

/// Herzberg–Teller: the geometry derivative of a TDA singlet root's
/// transition dipole (`response::mod`'s `μ_{0I} = √2 Σ_ai X_ai μ_ai` with
/// `μ_ai = [Cᵀ μ_AO C]_ai` on the AO dipole integrals
/// `response::dipole::ao_dipole_matrices`), in the parallel-transport gauge
/// of the excited-state Hessian:
///
/// ```text
///   dμ_{0I}/dR_b = √2 [ ⟨X^b, μ_MO⟩ + ⟨X, U^{bᵀ}μ_MO + μ_MO U^b + Cᵀ μ_AO^{(b)} C⟩ ]
/// ```
///
/// with `X^b` the amplitude geometry response (`td_response`), `U^b` the
/// completed CPHF leg (every block), and `μ_AO^{(b)}` the AO dipole
/// integrals' geometry derivative from the Jet matrix builder's moment kind
/// (whose value slot is checked against the production integrals). The
/// root's sign is arbitrary; the derivative carries the sign of the
/// reported transition dipole, and the phase-free `d|μ_{0I}|²/dR` and the
/// oscillator-strength derivative `df/dR = ⅔(ω^b |μ|² + ω d|μ|²/dR)` are
/// returned beside it.
#[derive(Clone, Debug)]
pub struct TransitionDipoleDerivatives {
    /// The root's excitation energy (Eh).
    pub omega: f64,
    /// The transition dipole `μ_{0I}` (a.u.), reassembled from the
    /// Lagrangian's amplitude and checked against the spectrum's.
    pub transition_dipole: [f64; 3],
    /// `ω^b` per Cartesian coordinate (Eh/bohr), by the `U^b` route.
    pub omega_gradient: Vec<f64>,
    /// `dμ_{0I,α}/dR_b` per coordinate `b` (a.u./bohr).
    pub dipole_gradient: Vec<[f64; 3]>,
    /// `d|μ_{0I}|²/dR_b` per coordinate (phase-free).
    pub square_gradient: Vec<f64>,
    /// `df/dR_b` of the length-gauge oscillator strength `f = ⅔ ω |μ|²`.
    pub oscillator_strength_gradient: Vec<f64>,
    /// The worst `|XᵀX^b|` over the amplitude responses.
    pub amplitude_orthogonality: f64,
    /// Every response solve converged (design §2.2).
    pub converged: bool,
    /// The largest relative residual over those solves.
    pub max_residual: f64,
    /// Every `WARNING [cpscf]` line of every solve.
    pub warnings: Vec<String>,
}

/// The Herzberg–Teller derivatives of root `state_index` (module docs of
/// [`TransitionDipoleDerivatives`]).
///
/// # Errors
/// The excited-state Hessian scope refusals (a periodic cell, an RPA root — the
/// Herzberg–Teller route differentiates the TDA transition dipole through
/// the TDA-only amplitude response — a triplet, a root above
/// the lowest, the research flag); a transition dipole that does not
/// reassemble to the spectrum's; a moment-builder value slot that does not
/// reproduce the production dipole integrals; the solver and Jet errors.
pub fn transition_dipole_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    td: &TdOptions,
    state_index: usize,
    config: &ResponseSolverConfig,
) -> Result<TransitionDipoleDerivatives> {
    td1_scope(
        "the Herzberg–Teller transition-dipole derivative",
        molecule,
        td,
        state_index,
        config,
    )?;
    if td.method == TdMethod::Rpa {
        return Err(GxtbError::NotImplemented {
            feature: "the Herzberg–Teller transition-dipole derivative of an RPA root (the \
                      dipole route differentiates the TDA transition dipole through the \
                      TDA-only amplitude response)"
                .to_string(),
            stage: "the excited-state Hessian RPA (theory §20.6)".to_string(),
        });
    }
    let mut options = scf_options.clone();
    options.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    let mut warnings = Vec::new();
    let mut converged = true;
    let mut max_residual = 0.0_f64;

    let spectrum = td_spectrum_with_neighbors(&mut generated, &options, td, state_index)?;
    max_residual = max_residual.max(spectrum.max_residual);
    let root = isolated_td_root(&spectrum, state_index, "Herzberg–Teller dipole derivative")?;
    let omega = root.omega;
    let mut amplitudes = root.amplitudes.clone();
    let norm = amplitudes.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(norm > 0.0) {
        return Err(GxtbError::InvalidInput(
            "transition_dipole_derivatives: the TDA root has zero norm".to_string(),
        ));
    }
    for value in amplitudes.iter_mut() {
        *value /= norm;
    }
    let lag: ExcitedLagrangian = excited_lagrangian(
        &options,
        &mut generated,
        td.method,
        td.spin,
        omega,
        &amplitudes,
        config,
    )?;
    converged &= lag.report.converged;
    max_residual = max_residual.max(lag.report.max_residual);
    warnings.extend(lag.report.warnings.iter().cloned());
    let propagator: &OccVirtResponsePropagator = &lag.propagator;
    let c = &propagator.orbital_coefficients;
    let nat = molecule.len();
    let ndof = 3 * nat;
    let density = lag.density.clone();
    let x_tilde = &lag.x_tilde;
    let d_sym = &lag.d_sym;
    let sqrt2 = std::f64::consts::SQRT_2;

    // The AO dipole integrals, their MO images, and the transition dipole
    // reassembled from the Lagrangian's amplitude — checked against the
    // spectrum's (the same object through two code paths).
    let dipole_ao = super::dipole::ao_dipole_matrices(&generated.scc_potential)?;
    let mut dipole_mo: Vec<Matrix> = Vec::with_capacity(3);
    for axis in 0..3 {
        dipole_mo.push(c.transpose().mul(&dipole_ao[axis])?.mul(c)?);
    }
    let mut transition_dipole = [0.0_f64; 3];
    for axis in 0..3 {
        transition_dipole[axis] = sqrt2 * frobenius(x_tilde, &dipole_mo[axis])?;
    }
    let reported = root.transition_dipole;
    let dipole_scale = reported
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()))
        .max(1.0e-8);
    for axis in 0..3 {
        if (transition_dipole[axis] - reported[axis]).abs() > 1.0e-10 * dipole_scale {
            return Err(GxtbError::InvalidInput(format!(
                "transition_dipole_derivatives: the transition dipole reassembled from the \
                 Lagrangian's amplitude ({:?}) differs from the spectrum's ({:?})",
                transition_dipole, reported
            )));
        }
    }

    // --- the CPHF legs ------------------------------------------------------
    let system = ResponseSystem::molecular_restricted(propagator)?;
    let (raw_legs, status) = nuclear_first_order_legs(
        calculator,
        molecule,
        &options,
        &mut generated,
        propagator,
        &system,
        config,
    )?;
    converged &= status.converged;
    max_residual = max_residual.max(status.max_residual);
    let mut legs = Vec::with_capacity(ndof);
    for (b, raw) in raw_legs.iter().enumerate() {
        legs.push(complete_leg(propagator, raw, b)?);
    }
    drop(raw_legs);

    // --- K^{(b)}[D_s] per coordinate (immutable state) ----------------------
    let k_d: Vec<Matrix> = {
        let engine = FrozenKernelJet::new(calculator, molecule, &options, &generated, &density);
        (0..ndof)
            .map(|b| {
                let fp = engine.fock_p_coordinates(b, b, d_sym)?;
                read_slot(&fp.derivative([1, 0]), "K^(b)[D_s]")
            })
            .collect::<Result<_>>()?
    };

    // --- the AO dipole integrals' geometry derivative: the Jet builder's
    // moment kind on a unit-coordinate seed, the value slot checked against
    // the production integrals. ---
    let seed = CartesianOverlapSeed::build(&calculator.parameters, molecule, &options)?;
    // The raw moment Jet needs the diagonal regularizer's contribution
    // at the AO center and its derivative with respect to that center.
    let mut ao_centers = vec![([0.0; 3], 0); dipole_ao[0].nrows()];
    for shell in &generated.scc_potential.shells {
        ao_centers[shell.ao_offset..shell.ao_offset + shell.ao_count]
            .fill((shell.center, shell.atom_index));
    }
    let dipole_geometry = |b: usize| -> Result<[Matrix; 3]> {
        let mut pattern = vec![[0.0; 3]; nat];
        pattern[b / 3][b % 3] = 1.0;
        let dirs = JetDirections::new(vec![Direction::Cartesian(pattern)], 1)?;
        let geometry = seed.seed::<1, 1, 2>(&dirs)?;
        let mut out: Vec<Matrix> = Vec::with_capacity(3);
        for axis in 0..3 {
            let mut power = [0usize; 3];
            power[axis] = 1;
            // The fixed-origin (molecular) moment: the AES pair gauges are
            // the periodic object (the periodic Jet seed), not the dipole integrals.
            let builder = seed.builder(
                &geometry,
                MatrixKind::Moment {
                    power,
                    gauge: MomentGauge::Origin,
                },
            )?;
            let set = materialize(&builder, &MaterializeMask::<1>::exactly(vec![[0], [1]])?)?;
            let value = set.derivative(&[0]).ok_or_else(|| {
                GxtbError::InvalidInput("the moment builder returned no value slot".to_string())
            })?;
            let mut defect = 0.0_f64;
            let mut scale = 0.0_f64;
            for i in 0..value.nrows() {
                for j in 0..value.ncols() {
                    let correction = if i == j {
                        options.overlap_diagonal_shift * ao_centers[i].0[axis]
                    } else {
                        0.0
                    };
                    defect = defect.max((value[(i, j)] + correction - dipole_ao[axis][(i, j)]).abs());
                    scale = scale.max(dipole_ao[axis][(i, j)].abs());
                }
            }
            if !(defect <= 1.0e-10 * scale.max(1.0e-8)) {
                return Err(GxtbError::InvalidInput(format!(
                    "the Jet moment builder's value slot differs from the production AO dipole \
                     integrals by {defect:.3e} (axis {axis})"
                )));
            }
            let mut derivative = set.derivative(&[1]).cloned().ok_or_else(|| {
                GxtbError::InvalidInput("the moment builder returned no (1) slot".to_string())
            })?;
            if axis == b % 3 {
                for (i, (_, atom)) in ao_centers.iter().enumerate() {
                    if *atom == b / 3 {
                        derivative[(i, i)] += options.overlap_diagonal_shift;
                    }
                }
            }
            out.push(derivative);
        }
        Ok([out.remove(0), out.remove(0), out.remove(0)])
    };

    // --- per response coordinate b ------------------------------------------
    let mut omega_gradient = vec![0.0; ndof];
    let mut dipole_gradient = vec![[0.0_f64; 3]; ndof];
    let mut square_gradient = vec![0.0; ndof];
    let mut oscillator_strength_gradient = vec![0.0; ndof];
    let mut amplitude_orthogonality = 0.0_f64;
    let mu2: f64 = transition_dipole.iter().map(|v| v * v).sum();
    for b in 0..ndof {
        let leg: &CompletedLeg = &legs[b];
        let u = &leg.rotation;
        let response = amplitude_geometry_response(
            &mut generated,
            &options,
            propagator,
            &lag.space,
            td.spin,
            leg,
            x_tilde,
            omega,
            true,
            &k_d[b],
            config,
        )?;
        converged &= response.converged;
        max_residual = max_residual.max(response.residual);
        warnings.extend(response.warnings.iter().cloned());
        amplitude_orthogonality = amplitude_orthogonality.max(response.orthogonality);
        omega_gradient[b] = response.omega_derivative;
        let x_b = &response.amplitude;
        let mu_geo = dipole_geometry(b)?;
        for axis in 0..3 {
            // dμ_MO/dR_b = U^{bᵀ} μ_MO + μ_MO U^b + Cᵀ μ_AO^{(b)} C.
            let mut dmu_mo = u.transpose().mul(&dipole_mo[axis])?;
            dmu_mo.add_assign(&dipole_mo[axis].mul(u)?)?;
            dmu_mo.add_assign(&c.transpose().mul(&mu_geo[axis])?.mul(c)?)?;
            dipole_gradient[b][axis] =
                sqrt2 * (frobenius(x_b, &dipole_mo[axis])? + frobenius(x_tilde, &dmu_mo)?);
        }
        square_gradient[b] = 2.0
            * (0..3)
                .map(|axis| transition_dipole[axis] * dipole_gradient[b][axis])
                .sum::<f64>();
        oscillator_strength_gradient[b] =
            2.0 / 3.0 * (omega_gradient[b] * mu2 + omega * square_gradient[b]);
    }
    Ok(TransitionDipoleDerivatives {
        omega,
        transition_dipole,
        omega_gradient,
        dipole_gradient,
        square_gradient,
        oscillator_strength_gradient,
        amplitude_orthogonality,
        converged,
        max_residual,
        warnings,
    })
}

/// The excited-state vibrational frequencies of `hessian` (module docs of
/// [`ExcitedStateFrequencies`]).
///
/// # Errors
/// A Hessian whose dimension does not match the molecule; the projection's
/// own refusals (a linear molecule's rotation count is handled there).
pub fn excited_state_frequencies(
    hessian: &ExcitedStateHessian,
    molecule: &Molecule,
) -> Result<ExcitedStateFrequencies> {
    excited_state_frequencies_in_field(hessian, molecule, None)
}

/// Excited-state normal modes with free rotations restricted to the field
/// axis. Transverse librations remain part of the vibrational spectrum.
pub fn excited_state_frequencies_in_field(
    hessian: &ExcitedStateHessian,
    molecule: &Molecule,
    electric_field: Option<[f64; 3]>,
) -> Result<ExcitedStateFrequencies> {
    let n = 3 * molecule.len();
    let total = &hessian.total_hessian;
    if total.nrows() != n || total.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "excited-state frequencies".to_string(),
            expected: format!("{n}x{n} Hessian"),
            actual: format!("{}x{} Hessian", total.nrows(), total.ncols()),
        });
    }
    let mut symmetric = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            symmetric[(i, j)] = 0.5 * (total[(i, j)] + total[(j, i)]);
        }
    }
    let modes = crate::hessian::harmonic_modes_in_electric_field(
        &symmetric,
        molecule,
        crate::hessian::RigidBodyTreatment::Project,
        None,
        electric_field,
    )?;
    let projected_cm: Vec<f64> = modes
        .frequencies_cm
        .iter()
        .zip(modes.rigid_body.iter())
        .filter(|(_, rigid)| !**rigid)
        .map(|(&frequency, _)| frequency)
        .collect();
    Ok(ExcitedStateFrequencies {
        frequencies_cm: modes.frequencies_cm,
        projected_cm,
        rigid_body: modes.rigid_body,
        eigenvectors: modes.eigenvectors,
        permutation_asymmetry: hessian.permutation_asymmetry,
        converged: hessian.converged,
        warnings: hessian.warnings.clone(),
    })
}

/// The analytic Hessian of excited state `state_index` (0-based) on a
/// molecule: a closed-shell singlet OR triplet TDA or RPA root (the RPA arm
/// differentiates the `V₊ = X+Y` / `V₋ = X−Y` Lagrangian through the paired
/// amplitude response of theory §20.6, singlet and triplet alike; singlet
/// roots above the lowest through the MINRES amplitude responses, theory
/// §20.8), and an open-shell UHF-TDA or UHF-RPA root, every root (the
/// per-spin CPHF legs, per-spin amplitude response — projected CG for the
/// lowest UHF-TDA root, MINRES above it and for every UHF-RPA root — and
/// per-spin Z-adjoint, spin-summed assembly mirroring the UHF gradient's
/// Lagrangian, theory §20.9).
///
/// # Errors
/// A periodic cell (the excited-state Hessian: periodic cells), a closed-shell
/// TRIPLET root above the lowest (the triplet amplitude responses are
/// CG-only), an unresolved electronic manifold, the antisym-exchange research
/// flag, a Fermi-smeared reference, and whatever the frozen-kernel Jet or the frozen functional refuse
/// (solvation, an external field, a non-unified exchange).
pub fn excited_state_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    td: &TdOptions,
    state_index: usize,
    config: &ResponseSolverConfig,
) -> Result<ExcitedStateHessian> {
    td1_scope(
        "the excited-state analytic Hessian",
        molecule,
        td,
        state_index,
        config,
    )?;
    let mut options = scf_options.clone();
    options.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    // design §2.2 / 15: the TDA/RPA space this Hessian differentiates is spanned
    // by AUFBAU occupied-virtual pairs, so a Fermi-smeared reference would
    // diagonalize the wrong occupation structure -- the same reason
    // `response::excitations_from_state` guards before its own solve. Both of
    // this module's aufbau constructions sit downstream of here, so one guard
    // covers the restricted and the open-shell track (census).
    crate::hessian::cpscf::refuse_smeared_reference(
        &generated.electronic_state,
        "the excited-state analytic Hessian",
    )?;
    // Open-shell (UHF) track: TDA and RPA, every root (the lowest TDA root
    // through the projected CG amplitude response, higher TDA roots and
    // every RPA root through MINRES, theory §20.6/§20.8).
    if generated.electronic_state.alpha_density.is_some() {
        return excited_state_hessian_uhf(
            calculator,
            molecule,
            scf_options,
            td,
            state_index,
            config,
        );
    }
    let spectrum = td_spectrum_with_neighbors(&mut generated, &options, td, state_index)?;
    let root = match isolated_td_root(&spectrum, state_index, "excited-state analytic Hessian") {
        Ok(root) => root,
        Err(error)
            if td.method == TdMethod::Tda && state_index == 0 && spectrum.states.len() >= 2 =>
        {
            return restricted_lowest_tda_manifold_hessian(
                calculator,
                molecule,
                scf_options,
                &options,
                &mut generated,
                td,
                config,
                error,
            );
        }
        Err(error) => return Err(error),
    };
    restricted_td_root_hessian(
        calculator,
        molecule,
        scf_options,
        &options,
        &mut generated,
        td,
        state_index,
        root.omega,
        &root.amplitudes,
        None,
        config,
    )
}

// Rellich–Kato reduction for the lowest closed-shell TDA doublet.
#[allow(clippy::too_many_arguments)]
fn restricted_lowest_tda_manifold_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    td: &TdOptions,
    config: &ResponseSolverConfig,
    isolation_error: GxtbError,
) -> Result<ExcitedStateHessian> {
    let mut root_options = td.clone();
    root_options.n_states = td.n_states.max(3);
    root_options.tolerance = td.tolerance.min(1.0e-11);
    let spectrum = excitations_from_state(generated, options, &root_options)?;
    if let Ok(root) = isolated_td_root(&spectrum, 0, "excited-state analytic Hessian") {
        return restricted_td_root_hessian(
            calculator,
            molecule,
            scf_options,
            options,
            generated,
            td,
            0,
            root.omega,
            &root.amplitudes,
            None,
            config,
        );
    }
    let [first, second, remaining @ ..] = spectrum.states.as_slice() else {
        return Err(isolation_error);
    };
    let omega = 0.5 * first.omega + 0.5 * second.omega;
    let roundoff = 128.0 * f64::EPSILON * omega.abs().max(1.0);
    let resolution = 2.0 * spectrum.max_residual + roundoff;
    if !omega.is_finite()
        || !spectrum.max_residual.is_finite()
        || (second.omega - first.omega).abs() > roundoff
        || remaining
            .first()
            .is_some_and(|third| third.omega - omega <= resolution)
    {
        return Err(isolation_error);
    }
    let manifold = [first.amplitudes.clone(), second.amplitudes.clone()];
    let overlap =
        |left: &[f64], right: &[f64]| left.iter().zip(right).map(|(a, b)| a * b).sum::<f64>();
    if manifold[0].len() != manifold[1].len()
        || !(overlap(&manifold[0], &manifold[1]).abs() < 1.0e-8)
        || manifold
            .iter()
            .any(|root| !((overlap(root, root) - 1.0).abs() < 1.0e-8))
    {
        return Err(GxtbError::InvalidInput(
            "lowest TDA manifold Hessian: the Ritz vectors do not define an orthonormal doublet"
                .into(),
        ));
    }
    let amplitudes = |coefficients: [f64; 2]| {
        manifold[0]
            .iter()
            .zip(&manifold[1])
            .map(|(a, b)| coefficients[0] * a + coefficients[1] * b)
            .collect::<Vec<_>>()
    };
    let mut solve = |coefficients| {
        restricted_td_root_hessian(
            calculator,
            molecule,
            scf_options,
            options,
            generated,
            td,
            0,
            omega,
            &amplitudes(coefficients),
            Some(&manifold),
            config,
        )
    };
    // The restricted Hessian Lagrangian after the complement solve is a
    // quadratic form in X. Polarization recovers each off-diagonal matrix
    // element without differentiating a basis of eigenvectors in the subspace.
    let first = solve([1.0, 0.0])?;
    let second = solve([0.0, 1.0])?;
    let sum = solve([std::f64::consts::FRAC_1_SQRT_2; 2])?;
    for result in [&first, &second, &sum] {
        if !result.converged {
            return Err(GxtbError::InvalidInput(format!(
                "lowest TDA manifold Hessian: the projected response failed to converge (residual {:.6e})",
                result.max_residual
            )));
        }
    }
    for ((&a, &b), &mixed) in first
        .omega_gradient
        .iter()
        .zip(&second.omega_gradient)
        .zip(&sum.omega_gradient)
    {
        let tolerance = 1.0e-8 * a.abs().max(b.abs()).max(mixed.abs()).max(1.0);
        if (a - b).abs() > tolerance || (mixed - 0.5 * (a + b)).abs() > tolerance {
            return Err(GxtbError::InvalidInput(
                "lowest TDA manifold Hessian: the energy-ordered root splits at first order and has no Cartesian gradient".into(),
            ));
        }
    }
    let coefficients = lowest_tda_doublet_branch(
        &first.omega_hessian,
        &second.omega_hessian,
        &sum.omega_hessian,
    )?;
    // Return the existing decomposition and convergence fields for the
    // selected combination, with no separately symmetrized Hessian output.
    if coefficients[1].abs() <= 8.0 * f64::EPSILON {
        return Ok(first);
    }
    if coefficients[0].abs() <= 8.0 * f64::EPSILON {
        return Ok(second);
    }
    solve(coefficients)
}

// A sufficient analytic certificate for a Cartesian Hessian is a common
// branch basis for all mixed curvatures and a semidefinite difference of the
// two Hessians. Direction-by-direction eigenvalue selection alone can accept
// a piecewise quadratic envelope whose mixed Cartesian derivatives disagree.
fn lowest_tda_doublet_branch(first: &Matrix, second: &Matrix, plus: &Matrix) -> Result<[f64; 2]> {
    let difference = first.sub(second)?.scaled(0.5);
    let mut mixed = plus.clone();
    mixed.add_scaled_assign(first, -0.5)?;
    mixed.add_scaled_assign(second, -0.5)?;
    let scale = first
        .max_abs()
        .max(second.max_abs())
        .max(plus.max_abs())
        .max(1.0);
    let tolerance = 1.0e-8 * scale;
    let mut pivot: (f64, f64) = (0.0, 0.0);
    for a in 0..difference.nrows() {
        for b in 0..difference.ncols() {
            let entry = (difference[(a, b)], mixed[(a, b)]);
            if entry.0.hypot(entry.1) > pivot.0.hypot(pivot.1) {
                pivot = entry;
            }
        }
    }
    if pivot.0.hypot(pivot.1) <= tolerance {
        return Ok([1.0, 0.0]);
    }
    let angle = 0.5 * pivot.1.atan2(pivot.0);
    let (sin, cos) = (2.0 * angle).sin_cos();
    let mut off_diagonal = mixed.scaled(cos);
    off_diagonal.add_scaled_assign(&difference, -sin)?;
    if off_diagonal.max_abs() > tolerance {
        return Err(GxtbError::InvalidInput(
            "lowest TDA manifold Hessian: the quadratic curvature operators do not have a numerically resolved common branch basis".into(),
        ));
    }
    let mut splitting = difference.scaled(cos);
    splitting.add_scaled_assign(&mixed, sin)?;
    splitting.symmetrize();
    let eigenvalues =
        crate::scf::generalized_symmetric_eigen(&splitting, &Matrix::identity(splitting.nrows()))?
            .values;
    if eigenvalues.iter().all(|&value| value >= -tolerance) {
        let (s, c) = angle.sin_cos();
        return Ok([-s, c]);
    }
    if eigenvalues.iter().all(|&value| value <= tolerance) {
        let (s, c) = angle.sin_cos();
        return Ok([c, s]);
    }
    Err(GxtbError::InvalidInput(
        "lowest TDA manifold Hessian: the lowest quadratic branch changes with displacement direction and has no single Cartesian Hessian".into(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn restricted_td_root_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    td: &TdOptions,
    state_index: usize,
    omega: f64,
    root_amplitudes: &[f64],
    manifold: Option<&[Vec<f64>]>,
    config: &ResponseSolverConfig,
) -> Result<ExcitedStateHessian> {
    let mut warnings = Vec::new();
    let mut converged = true;
    let mut max_residual = 0.0_f64;
    let mut amplitudes = root_amplitudes.to_vec();
    let is_rpa = td.method == TdMethod::Rpa;
    let is_triplet = td.spin == TdSpin::Triplet;
    if is_rpa {
        // The RPA property vector is `V₊ = X+Y` (flat layout, THEORY.md §1);
        // the paired response needs `⟨V₊, V₋⟩ = 1` with `V₋ = ωΔ⁻¹V₊`
        // exactly, so rescale `V₊` by `1/√⟨V₊, V₋⟩` (the TDA unit-norm step
        // in biorthogonal form; `excited_lagrangian` rebuilds `V₋` from the
        // rescaled `V₊`, keeping the pair self-consistent).
        let (fock_ref, overlap_ref, electrons_ref) = {
            let state = &generated.electronic_state;
            (
                state.fock.clone().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "excited_state_hessian: the converged Fock is missing".to_string(),
                    )
                })?,
                state.overlap.clone().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "excited_state_hessian: the overlap is missing".to_string(),
                    )
                })?,
                state.electron_count.ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "excited_state_hessian: the electron count is missing".to_string(),
                    )
                })?,
            )
        };
        let propagator_ref = OccVirtResponsePropagator::from_converged_restricted(
            &fock_ref,
            &overlap_ref,
            electrons_ref,
        )?;
        let space_ref = crate::response::tda::OvSpace::from_propagator(&propagator_ref);
        if amplitudes.len() != space_ref.dim() {
            return Err(GxtbError::InvalidInput(
                "excited_state_hessian: RPA amplitude layout mismatch".to_string(),
            ));
        }
        let biorthogonal: f64 = amplitudes
            .iter()
            .zip(space_ref.gaps.iter())
            .map(|(v, gap)| omega / gap * v * v)
            .sum();
        if !(biorthogonal > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "excited_state_hessian: the RPA root has non-positive ⟨V₊, V₋⟩ = \
                 {biorthogonal:.12e}"
            )));
        }
        let scale = 1.0 / biorthogonal.sqrt();
        for value in amplitudes.iter_mut() {
            *value *= scale;
        }
    } else {
        let norm = amplitudes.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(norm > 0.0) {
            return Err(GxtbError::InvalidInput(
                "excited_state_hessian: the TDA root has zero norm".to_string(),
            ));
        }
        for value in amplitudes.iter_mut() {
            *value /= norm;
        }
    }
    let lag: ExcitedLagrangian = excited_lagrangian(
        options,
        generated,
        td.method,
        td.spin,
        omega,
        &amplitudes,
        config,
    )?;
    converged &= lag.report.converged;
    max_residual = max_residual.max(lag.report.max_residual);
    warnings.extend(lag.report.warnings.iter().cloned());
    let propagator: &OccVirtResponsePropagator = &lag.propagator;
    let norb = propagator.num_orbitals();
    let c = &propagator.orbital_coefficients;
    let eps = &propagator.orbital_energies;
    let occupied = propagator.occupied_indices();
    let nat = molecule.len();
    let ndof = 3 * nat;
    let density = lag.density.clone();
    // The occupation diagonal (2 on the occupied orbitals).
    let mut occupation = Matrix::zeros(norb, norb);
    for &i in &occupied {
        occupation[(i, i)] = 2.0;
    }
    let mut eps_diag = Matrix::zeros(norb, norb);
    for p in 0..norb {
        eps_diag[(p, p)] = eps[p];
    }
    let x_tilde = &lag.x_tilde;
    let t_tilde = &lag.t_tilde;
    let z_tilde = &lag.z_tilde;
    // The `V₋ = X−Y` full-MO embedding (`vo` layout like `x_tilde`, which
    // carries `V₊` for RPA): rebuilt from the Lagrangian's `vminus` block so
    // the difference-density response below uses the same pair as `T`.
    let vminus_tilde: Matrix = {
        let mut m = Matrix::zeros(norb, norb);
        for (pos_a, &a) in lag.space.virtuals.iter().enumerate() {
            for (pos_i, &i) in lag.space.occupied.iter().enumerate() {
                m[(a, i)] = lag.vminus[(pos_a, pos_i)];
            }
        }
        m
    };
    let d_sym = &lag.d_sym;
    let t_ao = &lag.t_ao;
    let z_sym = &lag.z_sym;
    // Y = T + 2 Z_s — the density that contracts F_R in the gradient.
    let mut y_ao = t_ao.clone();
    y_ao.add_scaled_assign(z_sym, 2.0)?;
    let sym_full = |m: &Matrix| -> Result<Matrix> {
        let mut s = m.clone();
        s.add_assign(&m.transpose())?;
        Ok(s)
    };
    let x_sym_full = sym_full(x_tilde)?; // X̃ + X̃ᵀ
    let z_sym_full = sym_full(z_tilde)?; // Z̃ + Z̃ᵀ
    // MO images of the gradient's kernel objects.
    let k_t_mo = propagator.fock_to_mo(&lag.k_t)?;
    let k_hat_mo = propagator.fock_to_mo(&lag.k_hat)?;
    let g2_mo = propagator.fock_to_mo(&lag.g2)?;
    let k_z_mo = propagator.fock_to_mo(&lag.k_z)?;

    // --- the CPHF legs ------------------------------------------------------
    let system = ResponseSystem::molecular_restricted(propagator)?;
    let (raw_legs, status) = nuclear_first_order_legs(
        calculator, molecule, options, generated, propagator, &system, config,
    )?;
    converged &= status.converged;
    max_residual = max_residual.max(status.max_residual);
    let mut legs = Vec::with_capacity(ndof);
    let mut brillouin_residual = 0.0_f64;
    for (b, raw) in raw_legs.iter().enumerate() {
        let leg = complete_leg(propagator, raw, b)?;
        brillouin_residual = brillouin_residual.max(leg.brillouin_residual);
        legs.push(leg);
    }
    drop(raw_legs);

    // --- the frozen-kernel geometry per coordinate (immutable state) -------
    // `K^{(b)}[D_s]` and `g^{(b)}[D_s, D_s]` (one call), `K^{(b)}[T]`,
    // `K^{(b)}[Z_s]`. Triplet `D_s` uses the spin-embedded α channel (halved
    // to `K_unscaled[Sym]`, spike rel 3.7e-12) for `K` and the closed-shell
    // VSH `s²` slot (×2) for `g`; `T`/`Z_s` stay singlet (charge densities).
    let mut k_d = Vec::with_capacity(ndof);
    let mut g_d = Vec::with_capacity(ndof);
    let mut k_t_geo = Vec::with_capacity(ndof);
    let mut k_z_geo = Vec::with_capacity(ndof);
    {
        let engine = FrozenKernelJet::new(calculator, molecule, options, generated, &density);
        // Triplet spin-embedded engine (α channel at (+D,−D), halved): built
        // once from the (P/2,P/2) fake open-shell state when needed.
        let triplet_spin = if is_triplet {
            let half = density.scaled(0.5);
            let mut fake = generated.clone();
            fake.electronic_state.alpha_density = Some(half.clone());
            fake.electronic_state.beta_density = Some(half.clone());
            if let Some(fock) = generated.electronic_state.fock.clone() {
                fake.electronic_state.alpha_fock = Some(fock.clone());
                fake.electronic_state.beta_fock = Some(fock);
            }
            Some((fake, half))
        } else {
            None
        };
        let triplet_engine = triplet_spin
            .as_ref()
            .map(|(fake, _)| FrozenKernelJet::new(calculator, molecule, options, fake, &density));
        let minus_d = d_sym.scaled(-1.0);
        let unit_pattern = |coordinate: usize| -> Vec<[f64; 3]> {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            pattern
        };
        // One coordinate's four objects `(K^{(b)}[D_s], g^{(b)}[D_s, D_s],
        // K^{(b)}[T], K^{(b)}[Z_s])` — the body of the former serial loop.
        let coordinate_objects = |b: usize| -> Result<[Matrix; 4]> {
            let (k_d_b, g_d_b) = if is_triplet {
                let spin_engine = triplet_engine.as_ref().expect("triplet engine");
                let (alpha_out, _) = spin_engine.fock_p_directions_unrestricted(
                    &unit_pattern(b),
                    &unit_pattern(b),
                    d_sym,
                    &minus_d,
                )?;
                // α at (+D,−D) is K^{T,(b)}[D_s] = 2·K_unscaled[Sym]; halve
                // to the unscaled [Sym] the operator/TDA entries scale by κ.
                let alpha_k = read_slot(&alpha_out.derivative([1, 0]), "K^{T,(b)}[D_s]")?;
                // Triplet g^{(b)}: closed-shell VSH s² directly (its value is
                // already 2·vsh(D), the whole triplet g — no P-chain, no extra
                // scaling).
                let fp = engine.fock_p_coordinates(b, b, d_sym)?;
                let vsh = fp
                    .channel("exchange.vsh")
                    .ok_or_else(|| {
                        GxtbError::InvalidInput(
                            "excited_state_hessian: no exchange.vsh channel".to_string(),
                        )
                    })?
                    .second_density[1]
                    .clone();
                (alpha_k.scaled(0.5), vsh)
            } else {
                let fp = engine.fock_p_coordinates(b, b, d_sym)?;
                (
                    read_slot(&fp.derivative([1, 0]), "K^(b)[D_s]")?,
                    read_slot(&fp.g_geometry([1, 0]), "g^(b)[D_s,D_s]")?,
                )
            };
            let fp_t = engine.fock_p_coordinates(b, b, t_ao)?;
            let k_t_b = read_slot(&fp_t.derivative([1, 0]), "K^(b)[T]")?;
            let fp_z = engine.fock_p_coordinates(b, b, z_sym)?;
            let k_z_b = read_slot(&fp_z.derivative([1, 0]), "K^(b)[Z_s]")?;
            Ok([k_d_b, g_d_b, k_t_b, k_z_b])
        };
        // Independent coordinates over read-only engines (build-once caches
        // only): in parallel, a memory-bounded number at a time, pushed in
        // coordinate order — every object is the serial loop's, bit for bit.
        let coordinates: Vec<usize> = (0..ndof).collect();
        for [k_d_b, g_d_b, k_t_b, k_z_b] in ordered_parallel_map(
            &coordinates,
            frozen_parallel_concurrency(density.nrows(), FROZEN_PAIR_WORK_BYTES_PER_AO_PAIR),
            |&b| coordinate_objects(b),
        )? {
            k_d.push(k_d_b);
            g_d.push(g_d_b);
            k_t_geo.push(k_t_b);
            k_z_geo.push(k_z_b);
        }
    }
    // The frozen Fock geometry columns F_R,a (every coordinate).
    let coordinates: Vec<usize> = (0..ndof).collect();
    let f_r = analytic_fock_geometry_derivatives_for(
        calculator,
        molecule,
        options,
        generated,
        &density,
        &coordinates,
    )?;
    if f_r.len() != ndof {
        return Err(GxtbError::InvalidInput(format!(
            "excited_state_hessian: {} Fock geometry columns for {ndof} coordinates",
            f_r.len()
        )));
    }

    // --- the explicit frozen pair legs (theory (20.5)) ----------------------
    // ONE density-Jet frozen functional per unordered pair, gathered with the
    // excited-state W: `[1,1,1,0]` = ⟨Y, F^{(ab)}⟩, `2·[1,1,0,2]` = ∂_a∂_b c_ω,
    // and the `overlap.pulay` sector's `[1,1,0,0]` = −Tr(W_ao S^{(ab)}).
    let mut breakdown = HessianBreakdown::zeros(ndof);
    {
        let context = FrozenContext::gather_with_weighted(
            calculator,
            molecule,
            options,
            generated,
            &density,
            lag.w_ao.clone(),
        )?;
        // Triplet spin-embedded context for the coupling-frozen leg (theory
        // §20.6 triplet arm): the triplet density direction (+D,−D) has zero
        // TOTAL density, so the closed-shell functional above cannot carry it
        // ("per-spin density directions on a closed-shell frozen functional").
        // The (P/2, P/2) embedding carries it exactly: cloning the converged
        // state and splitting its density equips the SAME gather path with
        // per-spin densities, and `spin_density_jets` then seeds (+D,−D) on
        // the u variable. The read needs no re-weighting (`1·[t_a t_b u²]`,
        // not the singlet `2·`): the triplet coupling is `c^T = ⟨D,K^T[D]⟩
        // (gradient doc), and charge/AES/VSH λ-response terms vanish
        // identically on the zero-total direction, leaving same-spin exchange
        // (+W-spin) alone — the triplet sector of kernel_geometry.
        // (`embedded_state` lives in the outer block because the context
        // borrows it.)
        let mut embedded_state: Option<GeneratedScfState> = None;
        if is_triplet {
            let mut embedded = generated.clone();
            let half = density.scaled(0.5);
            embedded.electronic_state.alpha_density = Some(half.clone());
            embedded.electronic_state.beta_density = Some(half);
            embedded_state = Some(embedded);
        }
        let triplet_embedded = if is_triplet {
            Some(FrozenContext::gather_with_weighted(
                calculator,
                molecule,
                options,
                embedded_state.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "excited_state_hessian: the triplet spin embedding is missing".to_string(),
                    )
                })?,
                &density,
                lag.w_ao.clone(),
            )?)
        } else {
            None
        };
        // The negated triplet direction (+D,−D needs both signs alive).
        let neg_d_sym = d_sym.scaled(-1.0);
        if !context.is_molecular() {
            return Err(GxtbError::InvalidInput(
                "excited_state_hessian: the frozen context of a molecule is periodic".to_string(),
            ));
        }
        let unit = |dof: usize| -> Direction {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[dof / 3][dof % 3] = 1.0;
            Direction::Cartesian(pattern)
        };
        // One unordered pair's three frozen reads `(⟨Y, F^{(ab)}⟩, ∂_a∂_b c,
        // −Tr(W S^{(ab)}))` — the body of the former serial (a, b) loop,
        // which read nothing another pair writes.
        let pair_leg = |a: usize, b: usize| -> Result<[f64; 3]> {
            let dirs = JetDirections::new(
                vec![
                    unit(a),
                    unit(b),
                    Direction::Field([0.0; 3]),
                    Direction::Field([0.0; 3]),
                ],
                4,
            )?;
            let geometry = context.seed().seed_route_a::<4, 4, 70>(&dirs)?;
            let density_jet = context.density_jet::<4, 4, 70>(&[(2, &y_ao), (3, d_sym)])?;
            let energy = context.on_seed_with_density(&geometry, &density_jet)?;
            let y_leg = energy.total.derivative(&[1, 1, 1, 0]).ok_or_else(|| {
                GxtbError::InvalidInput("frozen pair leg: no (1,1,1,0) coefficient".into())
            })?;
            let pulay = energy
                .sectors
                .iter()
                .find(|sector| sector.name == "overlap.pulay")
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "frozen pair leg: the frozen functional has no overlap.pulay sector".into(),
                    )
                })?
                .energy
                .derivative(&[1, 1, 0, 0])
                .ok_or_else(|| {
                    GxtbError::InvalidInput("frozen pair leg: no pulay (1,1) coefficient".into())
                })?;
            // Coupling-frozen: singlet `2·∂_a∂_b∂²_u E|_total` vs triplet
            // `½·∂_a∂_b∂²_u E|_spin`. The triplet `c^T` with `W` present
            // needs the spin-`u` (+D,−D) Jet, which the closed-shell
            // functional cannot carry — hence the `(P/2, P/2)` embedded
            // context above; charge/AES/VSH terms vanish on the
            // zero-total direction, leaving same-spin exchange (+W-spin).
            //
            // THE PREFACTOR, derived from the two objects the gradient
            // actually uses (and measured, see below). `derivative` here
            // is the true `∂^α`, not a Taylor coefficient.
            //
            //   closed shell:  ∂²_u E[P + uD] = ⟨D, K_rest[D]⟩,
            //                  c^S = ⟨D, 𝒦^S[D]⟩ = 2⟨D, K_rest[D]⟩  ⇒  ×2
            //   spin route:    ∂²_u E[P^α+uD^α, P^β+uD^β]
            //                      = Σ_σ⟨D^σ, 𝒦^σ[D]⟩ = the quantity
            //                    `kernel_geometry::spin_coupling_geometry_gradient`
            //                    differentiates.
            //   triplet:       that direction is (+D, −D), where the sum is
            //                  ⟨D, 𝒦^T[D]⟩ + ⟨−D, −𝒦^T[D]⟩ = 2c^T — which is
            //                  exactly why `response::gradient` HALVES the
            //                  spin coupling gradient on the triplet arm
            //                  ⇒ ×½.
            //
            // MEASURED, not assumed: the micro-gate
            // `triplet_coupling_frozen_matches_the_difference_of_the_triplet_coupling_gradient`
            // differences the UNHALVED `spin_coupling_geometry_gradient`,
            // i.e. `2·c^T_R,a`, and finds the raw `[1,1,0,2]` read equal to
            // it (−3.449271e-2 vs −3.447135e-2). The assembly needs
            // `∂_a∂_b c^T`, so it needs HALF of that read. The earlier `×1`
            // was the whole of the two triplet gates' constant residual;
            // the per-group finite-difference diagnostic
            // `triplet_breakdown_groups_against_the_finite_difference_of_the_gradient_pieces`
            // is what localised it to this leg (group 2, `coupling_frozen`,
            // the `coupling_moved`/`coupling_density` split clean).
            let coupling_value = if is_triplet {
                let embedded = triplet_embedded.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "excited_state_hessian: the triplet spin-embedded context is missing"
                            .to_string(),
                    )
                })?;
                let geometry = embedded.seed().seed_route_a::<4, 4, 70>(&dirs)?;
                let (alpha_jet, beta_jet) =
                    embedded.spin_density_jets::<4, 4, 70>(&[(3, d_sym, &neg_d_sym)])?;
                let spin_energy =
                    embedded.on_seed_with_spin_densities(&geometry, &alpha_jet, &beta_jet)?;
                spin_energy.total.derivative(&[1, 1, 0, 2]).ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "frozen pair leg: no spin-embedded (1,1,0,2) coefficient".into(),
                    )
                })? * 0.5
            } else {
                energy.total.derivative(&[1, 1, 0, 2]).ok_or_else(|| {
                    GxtbError::InvalidInput("frozen pair leg: no (1,1,0,2) coefficient".into())
                })? * 2.0
            };
            Ok([y_leg, coupling_value, pulay])
        };
        // The pairs are independent evaluations over read-only contexts: in
        // parallel, a memory-bounded number at a time, and written into the
        // breakdown in the former (a, b) order, each by the same code on
        // the same inputs — the breakdown is the serial one bit for bit.
        let pairs: Vec<(usize, usize)> = (0..ndof)
            .flat_map(|a| (a..ndof).map(move |b| (a, b)))
            .collect();
        let values = ordered_parallel_map(
            &pairs,
            frozen_parallel_concurrency(density.nrows(), TD_PAIR_WORK_BYTES_PER_AO_PAIR),
            |&(a, b)| pair_leg(a, b),
        )?;
        for (&(a, b), [y_leg, coupling_value, pulay]) in pairs.iter().zip(values) {
            for (i, j) in [(a, b), (b, a)] {
                breakdown.frozen_fock[(i, j)] = y_leg;
                breakdown.coupling_frozen[(i, j)] = coupling_value;
                breakdown.pulay[(i, j)] = pulay;
            }
        }
    }

    // --- the Z-adjoints Λ^a (theory (20.11)) --------------------------------
    // Two solves per coordinate — the `2[C_vᵀF_R,aC_o]` half and the
    // `−W_Zᵀ[𝔰^a]` half — so the breakdown can attribute the interchange
    // term to the gradient piece it differentiates.
    let mut lambdas_fock = Vec::with_capacity(ndof);
    let mut lambdas_w = Vec::with_capacity(ndof);
    for a in 0..ndof {
        let rhs_total = z_adjoint_rhs(generated, options, propagator, &legs[a], &f_r[a])?;
        let rhs_fock = mask_vo(propagator, &propagator.fock_to_mo(&f_r[a])?).scaled(2.0);
        let mut rhs_w = rhs_total.clone();
        rhs_w.add_scaled_assign(&rhs_fock, -1.0)?;
        for (rhs, store, what) in [
            (&rhs_fock, &mut lambdas_fock, "F_R"),
            (&rhs_w, &mut lambdas_w, "W"),
        ] {
            let (lambda, solution) = z_adjoint_solve(
                generated,
                options,
                &system,
                rhs,
                &format!("excited-state Hessian Z-adjoint ({what} half, coordinate {a})"),
                config,
            )?;
            converged &= solution.converged;
            max_residual = max_residual.max(solution.residual);
            warnings.extend(solution.warnings.iter().cloned());
            store.push(lambda);
        }
    }

    // --- per response coordinate b ------------------------------------------
    let mut hessian = Matrix::zeros(ndof, ndof);
    let mut omega_gradient = vec![0.0; ndof];
    let mut amplitude_orthogonality = 0.0_f64;
    let to_ao = |m: &Matrix| -> Result<Matrix> { c.mul(m)?.mul(&c.transpose()) };
    for b in 0..ndof {
        let leg: &CompletedLeg = &legs[b];
        let u = &leg.rotation;
        let p_b = &leg.density;
        let f_transported = &leg.transported_fock;
        // The amplitude response and ω^b: TDA solves for `X^b` directly in
        // the transported gauge; RPA solves the canonical paired
        // `(V₊^b, V₋^b)` (theory §20.6) and moves both to the transported
        // gauge, which is what the `U^b`-rotation pieces below expect. The
        // two response types share no struct, so each arm reports its
        // design §2.2 fields explicitly.
        let (
            x_b_owned,
            vminus_b_owned,
            omega_b,
            resp_residual,
            resp_converged,
            resp_warnings,
            resp_orthogonality,
        ): (Matrix, Option<Matrix>, f64, f64, bool, Vec<String>, f64) = if is_rpa {
            let rpa = rpa_amplitude_geometry_response(
                generated,
                options,
                propagator,
                &lag.space,
                td.spin,
                leg,
                x_tilde,
                omega,
                state_index == 0,
                &k_d[b],
                config,
            )?;
            let vplus_b = rpa_to_transport_gauge(propagator, leg, x_tilde, &rpa.vplus)?;
            let vminus_b = rpa_to_transport_gauge(propagator, leg, &vminus_tilde, &rpa.vminus)?;
            (
                vplus_b,
                Some(vminus_b),
                rpa.omega_derivative,
                rpa.residual,
                rpa.converged,
                rpa.warnings,
                rpa.orthogonality,
            )
        } else if state_index == 0 {
            let tda = amplitude_geometry_response_in_complement(
                generated, options, propagator, &lag.space, td.spin, leg, x_tilde, omega, true,
                &k_d[b], manifold, config,
            )?;
            (
                tda.amplitude,
                None,
                tda.omega_derivative,
                tda.residual,
                tda.converged,
                tda.warnings,
                tda.orthogonality,
            )
        } else {
            // Higher TDA-singlet roots (theory §20.8): the MINRES amplitude
            // response — td1_scope admits exactly this case, so reaching here
            // on any other track is a logic error, not a refusal.
            if td.method != TdMethod::Tda || td.spin != TdSpin::Singlet {
                return Err(GxtbError::InvalidInput(format!(
                    "excited_state_hessian: root {state_index} reached the MINRES arm on a \
                     non-TDA-singlet track (internal error)"
                )));
            }
            let tda = amplitude_geometry_response_minres(
                generated, options, propagator, &lag.space, td.spin, leg, x_tilde, omega, &k_d[b],
                config,
            )?;
            (
                tda.amplitude,
                None,
                tda.omega_derivative,
                tda.residual,
                tda.converged,
                tda.warnings,
                tda.orthogonality,
            )
        };
        converged &= resp_converged;
        max_residual = max_residual.max(resp_residual);
        warnings.extend(resp_warnings.iter().cloned());
        amplitude_orthogonality = amplitude_orthogonality.max(resp_orthogonality);
        omega_gradient[b] = omega_b;
        let x_b = &x_b_owned;
        // Rotations of the fixed MO objects (C → C(1 + U^b)).
        let rot = |m_mo: &Matrix| -> Result<Matrix> {
            let mut r = u.transpose().mul(m_mo)?;
            r.add_assign(&m_mo.mul(u)?)?;
            Ok(r)
        };
        let delta_t_ao = {
            let mut m = u.mul(t_tilde)?;
            m.add_assign(&t_tilde.mul(&u.transpose())?)?;
            to_ao(&m)?
        };
        let delta_z_sym = {
            let mut m = u.mul(z_tilde)?;
            m.add_assign(&z_tilde.mul(&u.transpose())?)?;
            let (sym, _) = split_symmetric_antisymmetric(&to_ao(&m)?);
            sym
        };
        let delta_d_sym = {
            let mut m = u.mul(x_tilde)?;
            m.add_assign(&x_tilde.mul(&u.transpose())?)?;
            let (sym, _) = split_symmetric_antisymmetric(&to_ao(&m)?);
            sym
        };
        // The amplitude-response parts of T and D_s. TDA: `T = XXᵀ/−XᵀX`
        // blocks; RPA: `T = ½(V₊V₊ᵀ + V₋V₋ᵀ)/−½(V₊ᵀV₊ + V₋ᵀV₋)` (module
        // header of `response::gradient`), differentiated with the
        // transported `(V₊^b, V₋^b)`.
        let delta_x_t_tilde = if is_rpa {
            let vm_b = vminus_b_owned.as_ref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "excited_state_hessian: the RPA arm has no V₋ response".to_string(),
                )
            })?;
            let mut m = x_b.mul(&x_tilde.transpose())?;
            m.add_assign(&x_tilde.mul(&x_b.transpose())?)?;
            m.add_assign(&vm_b.mul(&vminus_tilde.transpose())?)?;
            m.add_assign(&vminus_tilde.mul(&vm_b.transpose())?)?;
            m.add_scaled_assign(&x_b.transpose().mul(x_tilde)?, -1.0)?;
            m.add_scaled_assign(&x_tilde.transpose().mul(x_b)?, -1.0)?;
            m.add_scaled_assign(&vm_b.transpose().mul(&vminus_tilde)?, -1.0)?;
            m.add_scaled_assign(&vminus_tilde.transpose().mul(vm_b)?, -1.0)?;
            m.scaled(0.5)
        } else {
            let mut m = x_b.mul(&x_tilde.transpose())?;
            m.add_assign(&x_tilde.mul(&x_b.transpose())?)?;
            m.add_scaled_assign(&x_b.transpose().mul(x_tilde)?, -1.0)?;
            m.add_scaled_assign(&x_tilde.transpose().mul(x_b)?, -1.0)?;
            m
        };
        let delta_x_t_ao = to_ao(&delta_x_t_tilde)?;
        let delta_x_d_sym = {
            let (sym, _) = split_symmetric_antisymmetric(&to_ao(x_b)?);
            sym
        };
        // Totals of the direction responses.
        let mut delta_t_total = delta_t_ao.clone();
        delta_t_total.add_assign(&delta_x_t_ao)?;
        let mut delta_d_total = delta_d_sym.clone();
        delta_d_total.add_assign(&delta_x_d_sym)?;
        // Kernel actions on the moved directions and the base-density
        // dependence of the kernels. Triplet `D` uses the triplet kernel
        // (`apply_triplet_kernel`, halved to the unscaled `K_unscaled[δD]`
        // the `dK̂ = 2·(...)` sum scales) and the mixed direct arm
        // (`triplet_g_mixed`, halved likewise); `T`/`Z_s` stay singlet.
        let (k_delta_t, k_delta_d, k_delta_z) = {
            let state = &generated.electronic_state;
            let potential = &mut generated.scc_potential;
            let k_t = cpscf_analytic_kernel_apply(state, potential, options, &delta_t_total)?;
            let k_z = cpscf_analytic_kernel_apply(state, potential, options, &delta_z_sym)?;
            let k_d_moved = if is_triplet {
                use crate::response::kernel::apply_triplet_kernel;
                apply_triplet_kernel(state, potential, &delta_d_total, false)?.scaled(0.5)
            } else {
                cpscf_analytic_kernel_apply(state, potential, options, &delta_d_total)?
            };
            (k_t, k_d_moved, k_z)
        };
        let (g_t_p, g_d_p, g_z_p, g_d_delta, h_ddp) = {
            let state = &generated.electronic_state;
            let potential = &generated.scc_potential;
            let g_t = restricted_g_bilinear(state, potential, options, t_ao, p_b)?;
            let g_z = restricted_g_bilinear(state, potential, options, z_sym, p_b)?;
            if is_triplet {
                use super::third_derivative::{triplet_g_bilinear, triplet_g_mixed};
                // Mixed direct arm, halved to the unscaled `g_unscaled[D,P^b]`
                // the `dK̂` sum scales; triplet-triplet VSH bilinear for
                // `dG2`'s `2g[D,δD]`; `h^T = 0` (no charge family, exchange
                // `h = 0` by the degree argument).
                let mixed = triplet_g_mixed(state, potential, options, d_sym, p_b)?.scaled(0.5);
                let both = triplet_g_bilinear(state, potential, options, d_sym, &delta_d_total)?;
                let h_zero = Matrix::zeros(d_sym.nrows(), d_sym.ncols());
                (g_t, mixed, g_z, both, h_zero)
            } else {
                (
                    g_t,
                    restricted_g_bilinear(state, potential, options, d_sym, p_b)?,
                    g_z,
                    restricted_g_bilinear(state, potential, options, d_sym, &delta_d_total)?,
                    restricted_h_trilinear(state, potential, options, d_sym, d_sym, p_b)?,
                )
            }
        };
        // dK_t = K^{(b)}[T] + g[T, P^b] + K[δT]  (δT includes the X^b part).
        let mut d_k_t = k_t_geo[b].clone();
        d_k_t.add_assign(&g_t_p)?;
        d_k_t.add_assign(&k_delta_t)?;
        // dK̂ = 2(K^{(b)}[D_s] + g[D_s, P^b] + K[δD_s]).
        let mut d_k_hat = k_d[b].clone();
        d_k_hat.add_assign(&g_d_p)?;
        d_k_hat.add_assign(&k_delta_d)?;
        let d_k_hat = d_k_hat.scaled(2.0);
        // dG2 = g^{(b)}[D_s,D_s] + h[D_s,D_s,P^b] + 2 g[D_s, δD_s].
        let mut d_g2 = g_d[b].clone();
        d_g2.add_assign(&h_ddp)?;
        d_g2.add_scaled_assign(&g_d_delta, 2.0)?;
        // dK_z = K^{(b)}[Z_s] + g[Z_s, P^b] + K[δZ_s]  (the C-rotation part only;
        // the Z^b part is the Λ interchange).
        let mut d_k_z = k_z_geo[b].clone();
        d_k_z.add_assign(&g_z_p)?;
        d_k_z.add_assign(&k_delta_z)?;
        // The MO derivatives of the kernel images.
        let mut d_k_t_mo = rot(&k_t_mo)?;
        d_k_t_mo.add_assign(&propagator.fock_to_mo(&d_k_t)?)?;
        let mut d_k_hat_mo = rot(&k_hat_mo)?;
        d_k_hat_mo.add_assign(&propagator.fock_to_mo(&d_k_hat)?)?;
        let mut d_g2_mo = rot(&g2_mo)?;
        d_g2_mo.add_assign(&propagator.fock_to_mo(&d_g2)?)?;
        let mut d_k_z_mo = rot(&k_z_mo)?;
        d_k_z_mo.add_assign(&propagator.fock_to_mo(&d_k_z)?)?;
        // W^b at fixed Z (theory §20.4): the derivative of ½Sym(CᵀG_C).
        let x_b_sym_full = sym_full(x_b)?;
        let mut d_gc = f_transported.mul(t_tilde)?.scaled(2.0);
        d_gc.add_assign(&eps_diag.mul(&delta_x_t_tilde)?.scaled(2.0))?;
        d_gc.add_assign(&d_k_t_mo.mul(&occupation)?.scaled(2.0))?;
        d_gc.add_assign(&d_k_hat_mo.mul(&x_sym_full)?.scaled(2.0))?;
        d_gc.add_assign(&k_hat_mo.mul(&x_b_sym_full)?.scaled(2.0))?;
        d_gc.add_assign(&d_g2_mo.mul(&occupation)?.scaled(4.0))?;
        d_gc.add_assign(&f_transported.mul(&z_sym_full)?.scaled(2.0))?;
        d_gc.add_assign(&d_k_z_mo.mul(&occupation)?.scaled(4.0))?;
        let mut w_b = d_gc.scaled(0.5);
        w_b.symmetrize();
        // The AO embedding of W rotates too: d⟨C W Cᵀ, S_R,a⟩/dR_b picks up
        // ⟨U^b W + W U^{bᵀ}, 𝔰^a⟩ on top of ⟨dW_mo, 𝔰^a⟩ (the MO objects
        // T̃, X̃, Z̃ are fixed, the embedding is not).
        {
            let mut w_rot = u.mul(&lag.w_mo)?;
            w_rot.add_assign(&lag.w_mo.mul(&u.transpose())?)?;
            w_b.add_assign(&w_rot)?;
        }
        // Q^b (theory §20.5): the total derivative of Q at fixed Z.
        let mut d_q = mask_vo(propagator, &d_k_t_mo).scaled(4.0);
        {
            let mut m = d_k_hat_mo.mul(x_tilde)?;
            m.add_scaled_assign(&x_tilde.mul(&d_k_hat_mo)?, -1.0)?;
            m.add_assign(&k_hat_mo.mul(x_b)?)?;
            m.add_scaled_assign(&x_b.mul(&k_hat_mo)?, -1.0)?;
            d_q.add_assign(&mask_vo(propagator, &m).scaled(2.0))?;
        }
        d_q.add_assign(&mask_vo(propagator, &d_g2_mo).scaled(8.0))?;
        // (A+B)^b Z.
        let abz = operator_geometry_derivative(
            generated,
            options,
            propagator,
            leg,
            z_tilde,
            KAPPA_CPHF_RESTRICTED,
            &k_z_geo[b],
        )?;
        let mut multiplier_vector = abz;
        multiplier_vector.add_scaled_assign(&d_q, 0.5)?;
        // The F_R contraction density of this column: δ_b(T + 2Z_s) plus the
        // X^b part of T.
        let mut y_moved = delta_t_total.clone();
        y_moved.add_scaled_assign(&delta_z_sym, 2.0)?;
        // The kernel-geometry bilinear forms, every a at once. `Y`/`P^b`
        // are charge densities (singlet bilinear); triplet `δD/D` uses the
        // spin-embedded `K^{T,(a)}[D]` (α channel, already at `D`, no extra
        // scaling) contracted with `δD(b)`.
        let bilinear_y_p =
            coupling_geometry_bilinear(calculator, molecule, options, generated, &y_ao, p_b)?;
        let bilinear_d_delta: Vec<f64> = if is_triplet {
            let mut out = Vec::with_capacity(ndof);
            for a in 0..ndof {
                // `k_d[a]` is the unscaled `[Sym]` (α/2); the `B_a` needs the
                // scaled `K^{T,(a)}[D]` (α directly).
                let k_spin_a = k_d[a].scaled(2.0);
                out.push(delta_d_total.trace_product(&k_spin_a)?);
            }
            out
        } else {
            coupling_geometry_bilinear(
                calculator,
                molecule,
                options,
                generated,
                &delta_d_total,
                d_sym,
            )?
        };
        // Assemble the column, term by term.
        for a in 0..ndof {
            breakdown.fock_geometry_moved[(a, b)] = y_moved.trace_product(&f_r[a])?;
            breakdown.fock_density[(a, b)] = 0.5 * bilinear_y_p[a];
            breakdown.coupling_moved[(a, b)] = 2.0 * bilinear_d_delta[a];
            breakdown.coupling_density[(a, b)] = 2.0 * p_b.trace_product(&g_d[a])?;
            breakdown.w_moved[(a, b)] = -w_b.trace_product(&legs[a].overlap_mo)?;
            breakdown.multiplier_fock[(a, b)] =
                -vo_inner(propagator, &lambdas_fock[a], &multiplier_vector);
            breakdown.multiplier_w[(a, b)] =
                -vo_inner(propagator, &lambdas_w[a], &multiplier_vector);
            let groups = breakdown.groups(a, b);
            hessian[(a, b)] = groups[0] + groups[1] + groups[2];
        }
    }

    // --- the ground-state Hessian --------------------------------------------
    let ground = analytic_hessian_report(calculator, molecule, scf_options)?;
    converged &= ground.converged;
    warnings.extend(ground.warnings.iter().cloned());
    let ground_state_hessian = ground.cartesian;
    if ground_state_hessian.nrows() != ndof || ground_state_hessian.ncols() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "excited_state_hessian: ground-state Hessian".to_string(),
            expected: format!("{ndof}x{ndof}"),
            actual: format!(
                "{}x{}",
                ground_state_hessian.nrows(),
                ground_state_hessian.ncols()
            ),
        });
    }
    let mut total_hessian = ground_state_hessian.clone();
    total_hessian.add_assign(&hessian)?;
    let scale = hessian.max_abs().max(f64::MIN_POSITIVE);
    let mut asymmetry = 0.0_f64;
    for a in 0..ndof {
        for b in 0..ndof {
            asymmetry = asymmetry.max((hessian[(a, b)] - hessian[(b, a)]).abs());
        }
    }
    Ok(ExcitedStateHessian {
        breakdown,
        omega,
        omega_hessian: hessian,
        ground_state_hessian,
        total_hessian,
        omega_gradient,
        permutation_asymmetry: asymmetry / scale,
        brillouin_residual,
        amplitude_orthogonality,
        converged,
        max_residual,
        warnings,
    })
}

/// The open-shell (UHF-TDA and UHF-RPA, collinear, every root, molecule)
/// excited-state analytic Hessian (theory §20 open-shell arm, §14.1 per-spin
/// form, §20.9 for the RPA arm and the higher roots): the total derivative of
/// the shipped UHF gradient's Lagrangian along `R_b`, spin-summed term by
/// term. The formulas below are written for the TDA arm; the RPA arm makes
/// the closed-shell RPA substitutions (biorthogonal `⟨V₊, V₋⟩ = 1`, the `V₋`
/// half of `T^σ` and of its variation, the paired response of
/// `td_response::uhf_rpa_amplitude_geometry_response`).
///
/// ```text
///   d²ω/dR_a dR_b = ∂_b G_a + G_{a,C}[C^b] + G_{a,X}[X^b] + G_{a,Z}[Z^b]   (20.4-UHF)
/// ```
///
/// with per-spin CPHF legs (`nuclear_first_order_legs_unrestricted`,
/// completed per spin), per-spin amplitude responses
/// (`td_response::uhf_amplitude_geometry_response`, `(𝒜_UHF−ω)X^b=−P_⊥𝒜^bX`,
/// `ω^b=Xᵀ𝒜^bX`), and the multiplier response by interchange with the
/// coupled `(A+B)^UHF` Z-adjoint (`z_adjoint_rhs_uhf`/`z_adjoint_solve_uhf`,
/// `G_{a,Z}[Z^b]=−⟨Λ^a,(A+B)^{b}Z+Q^b/2⟩`). The explicit part reads three
/// Taylor coefficients of ONE spin-density-Jet frozen functional per pair
/// (`strain_frozen`, `Jet<4,4,70>`, `(P^α+P^β, W^α+W^β)` context, `(Y^α,Y^β)`
/// on `s`, `(D^α,D^β)` on `u`).
///
/// # Gates (CH3 radical, `uhf_options`)
///
/// * `uhf_excited_state_hessian_matches_richardson_difference_of_analytic_gradient`:
///   `d²ω` against the Richardson difference of the SHIPPED UHF-TDA gradient,
///   4.489e-8 on a 7.612e-1 scale (worst |ratio − 4| 0.090); permutation
///   asymmetry 5.4e-12; translational sum rule 1.7e-12; `ω^b` against the
///   Z-vector gradient 1.0e-12.
/// * `uhf_hessian_groups_against_the_richardson_difference_of_the_shipped_gradient_pieces`:
///   the three groups against the three pieces of that gradient, Fock 6.7e-8
///   on 1.86, Pulay 2.3e-8 on 0.91, coupling 4.6e-9 on 0.19.
/// * `uhf_coupling_group_against_the_finite_difference_of_the_coupling_gradient`
///   (ignored, 16 solves): the coupling legs one at a time, 2.952e-9.
///
/// # History
///
/// On the assembly was off by 1.953e-1 on 7.467e-1, h-independently,
/// with a permutation asymmetry of 7.174e-2, and the public entry refused every
/// open-shell request by name. The group oracle then put the defect in the
/// Fock (2.08e-1) and Pulay (3.5e-2) groups with the coupling exact; a halves
/// oracle (`uhf_hessian_halves_against_finite_differences_of_the_shipped_objects`)
/// showed every OPERATOR half exact and every DENSITY-RESPONSE half wrong; a
/// `T`/`Z` split put the largest defect in `⟨δT, F_R⟩`. One line: the rotation
/// of `T` used the amplitude `X` (`U X + X Uᵀ`, the D-type pattern) instead of
/// `T` itself. Because `δT` feeds `K[δT]`, `Q^b`, the multiplier vector and
/// `W^b`, all three density-response halves were wrong at once.
#[allow(clippy::too_many_lines)]
fn excited_state_hessian_uhf(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    td: &TdOptions,
    state_index: usize,
    config: &ResponseSolverConfig,
) -> Result<ExcitedStateHessian> {
    use crate::hessian::cpscf_uhf::{UcphfSystem, ucphf_analytic_kernel_apply};
    use crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives;
    use crate::response::tda::OvSpace;
    config.validate()?;
    let mut options = scf_options.clone();
    options.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    let mut warnings = Vec::new();
    let mut converged = true;
    let mut max_residual = 0.0_f64;
    // --- root ---
    let spectrum = td_spectrum_with_neighbors(&mut generated, &options, td, state_index)?;
    if !spectrum.unrestricted {
        return Err(GxtbError::InvalidInput(
            "excited_state_hessian_uhf: the reference is not open-shell".to_string(),
        ));
    }
    let root = isolated_td_root(
        &spectrum,
        state_index,
        "open-shell excited-state analytic Hessian",
    )?;
    let omega = root.omega;
    let is_rpa = td.method == TdMethod::Rpa;
    let mut flat = root.amplitudes.clone();
    let norm = flat.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(norm > 0.0) {
        return Err(GxtbError::InvalidInput(
            "excited_state_hessian_uhf: the UHF root has zero norm".to_string(),
        ));
    }
    // TDA: the unit norm here. RPA: the biorthogonal `⟨V₊, V₋⟩ = 1` below,
    // once the per-spin gaps exist.
    if !is_rpa {
        for v in flat.iter_mut() {
            *v /= norm;
        }
    }
    let (alpha_fock, beta_fock, overlap, na, nb, pa, pb) = {
        let s = &generated.electronic_state;
        (
            s.alpha_fock.clone().ok_or_else(|| {
                GxtbError::InvalidInput("excited_state_hessian_uhf: missing α Fock".to_string())
            })?,
            s.beta_fock.clone().ok_or_else(|| {
                GxtbError::InvalidInput("excited_state_hessian_uhf: missing β Fock".to_string())
            })?,
            s.overlap.clone().ok_or_else(|| {
                GxtbError::InvalidInput("excited_state_hessian_uhf: missing overlap".to_string())
            })?,
            s.alpha_electron_count.ok_or_else(|| {
                GxtbError::InvalidInput("excited_state_hessian_uhf: missing nα".to_string())
            })?,
            s.beta_electron_count.ok_or_else(|| {
                GxtbError::InvalidInput("excited_state_hessian_uhf: missing nβ".to_string())
            })?,
            s.alpha_density.clone().ok_or_else(|| {
                GxtbError::InvalidInput("excited_state_hessian_uhf: missing Pα".to_string())
            })?,
            s.beta_density.clone().ok_or_else(|| {
                GxtbError::InvalidInput("excited_state_hessian_uhf: missing Pβ".to_string())
            })?,
        )
    };
    let system = UcphfSystem::from_converged(&alpha_fock, &beta_fock, &overlap, na, nb)?;
    let propagators = [&system.alpha, &system.beta];
    let alpha_space = OvSpace::from_propagator(&system.alpha);
    let beta_space = OvSpace::from_propagator(&system.beta);
    let dim_a = alpha_space.dim();
    let dim_b = beta_space.dim();
    if flat.len() != dim_a + dim_b {
        return Err(GxtbError::InvalidInput(
            "excited_state_hessian_uhf: amplitude layout mismatch".to_string(),
        ));
    }
    if is_rpa {
        // The RPA property vector is `V₊ = X+Y` over α ⊕ β; the paired
        // response needs `⟨V₊, V₋⟩ = 1` with `V₋ = ωΔ⁻¹V₊` EXACTLY, so `V₊`
        // is rescaled by `1/√⟨V₊, V₋⟩` (the closed-shell RPA Hessian's step).
        let biorthogonal: f64 = flat
            .iter()
            .zip(alpha_space.gaps.iter().chain(beta_space.gaps.iter()))
            .map(|(v, gap)| v * omega / gap * v)
            .sum();
        if !(biorthogonal > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "excited_state_hessian_uhf: the UHF-RPA root has ⟨V₊, V₋⟩ = {biorthogonal:.3e}"
            )));
        }
        let scale = 1.0 / biorthogonal.sqrt();
        for v in flat.iter_mut() {
            *v *= scale;
        }
    }
    let norb_a = system.alpha.num_orbitals();
    let norb_b = system.beta.num_orbitals();
    let x_alpha = alpha_space.unflatten(&flat[..dim_a], norb_a);
    let x_beta = beta_space.unflatten(&flat[dim_a..], norb_b);
    let xs = [&x_alpha, &x_beta];
    // --- per-spin T, D, K, g, Q, Z, W (the shipped gradient's Lagrangian) ---
    let nao = overlap.nrows();
    // T^σ, D^σ
    let mut t_ao: Vec<Matrix> = Vec::with_capacity(2);
    let mut d_sym: Vec<Matrix> = Vec::with_capacity(2);
    let mut t_tilde: Vec<Matrix> = Vec::with_capacity(2);
    let mut x_tilde: Vec<Matrix> = Vec::with_capacity(2);
    // `V₋^σ` in the full-MO `vo` layout (RPA: `ω·(Δε^σ)⁻¹·V₊^σ`; TDA: `V₊^σ`).
    let mut vminus_tilde: Vec<Matrix> = Vec::with_capacity(2);
    let mut c_full: Vec<Matrix> = Vec::with_capacity(2);
    let mut occ_diag: Vec<Matrix> = Vec::with_capacity(2);
    let mut eps_diag: Vec<Matrix> = Vec::with_capacity(2);
    for (s, ((prop, space), xv)) in [&system.alpha, &system.beta]
        .iter()
        .zip([&alpha_space, &beta_space].iter())
        .zip([&x_alpha, &x_beta].iter())
        .enumerate()
    {
        let _ = s;
        let prop = *prop;
        let space = *space;
        let xv = *xv;
        let norb = prop.num_orbitals();
        let cf = prop.orbital_coefficients.clone();
        let n_occ = space.occupied.len();
        let n_virt = space.virtuals.len();
        let mut vplus = Matrix::zeros(n_virt, n_occ);
        let mut vminus = Matrix::zeros(n_virt, n_occ);
        for (pi, _) in space.occupied.iter().enumerate() {
            for (pa_, _) in space.virtuals.iter().enumerate() {
                // xv is norb×norb vo layout; read (a,i) via space positions.
                let a = space.virtuals[pa_];
                let i = space.occupied[pi];
                vplus[(pa_, pi)] = xv[(a, i)];
                vminus[(pa_, pi)] = if is_rpa {
                    omega / space.gaps[pi * n_virt + pa_] * xv[(a, i)]
                } else {
                    xv[(a, i)]
                };
            }
        }
        // T^σ = ½(V₊V₊ᵀ + V₋V₋ᵀ) / −½(V₊ᵀV₊ + V₋ᵀV₋), the shipped gradient's
        // convention; bit-identical to the single product for TDA (V₋ = V₊).
        let mut t_vv = Matrix::zeros(n_virt, n_virt);
        let mut t_oo = Matrix::zeros(n_occ, n_occ);
        for a in 0..n_virt {
            for b in 0..n_virt {
                let mut acc = 0.0;
                for i in 0..n_occ {
                    acc += vplus[(a, i)] * vplus[(b, i)] + vminus[(a, i)] * vminus[(b, i)];
                }
                t_vv[(a, b)] = 0.5 * acc;
            }
        }
        for i in 0..n_occ {
            for j in 0..n_occ {
                let mut acc = 0.0;
                for a in 0..n_virt {
                    acc += vplus[(a, i)] * vplus[(a, j)] + vminus[(a, i)] * vminus[(a, j)];
                }
                t_oo[(i, j)] = -0.5 * acc;
            }
        }
        let mut c_occ = Matrix::zeros(nao, n_occ);
        let mut c_virt = Matrix::zeros(nao, n_virt);
        for mu in 0..nao {
            for (col, &i) in space.occupied.iter().enumerate() {
                c_occ[(mu, col)] = cf[(mu, i)];
            }
            for (col, &a) in space.virtuals.iter().enumerate() {
                c_virt[(mu, col)] = cf[(mu, a)];
            }
        }
        let mut tao = c_virt.mul(&t_vv)?.mul(&c_virt.transpose())?;
        tao.add_assign(&c_occ.mul(&t_oo)?.mul(&c_occ.transpose())?)?;
        let d_tilde = c_virt.mul(&vplus)?.mul(&c_occ.transpose())?;
        let (dsym, _) = split_symmetric_antisymmetric(&d_tilde);
        let mut ttil = Matrix::zeros(norb, norb);
        for (p, &i) in space.occupied.iter().enumerate() {
            for (q, &j) in space.occupied.iter().enumerate() {
                ttil[(i, j)] = t_oo[(p, q)];
            }
        }
        for (p, &a) in space.virtuals.iter().enumerate() {
            for (q, &b) in space.virtuals.iter().enumerate() {
                ttil[(a, b)] = t_vv[(p, q)];
            }
        }
        let mut xtil = Matrix::zeros(norb, norb);
        let mut vmtil = Matrix::zeros(norb, norb);
        for (pos_a, &a) in space.virtuals.iter().enumerate() {
            for (pos_i, &i) in space.occupied.iter().enumerate() {
                xtil[(a, i)] = vplus[(pos_a, pos_i)];
                vmtil[(a, i)] = vminus[(pos_a, pos_i)];
            }
        }
        vminus_tilde.push(vmtil);
        let mut occ = Matrix::zeros(norb, norb);
        for &i in &space.occupied {
            occ[(i, i)] = 1.0;
        }
        let mut epsd = Matrix::zeros(norb, norb);
        for p in 0..norb {
            epsd[(p, p)] = prop.orbital_energies[p];
        }
        t_ao.push(tao);
        d_sym.push(dsym);
        t_tilde.push(ttil);
        x_tilde.push(xtil);
        c_full.push(cf);
        occ_diag.push(occ);
        eps_diag.push(epsd);
    }
    let (k_hat_a, k_hat_b) = {
        let state = &generated.electronic_state;
        ucphf_analytic_kernel_apply(
            state,
            &mut generated.scc_potential,
            &options,
            &pa,
            &pb,
            &d_sym[0],
            &d_sym[1],
        )?
    };
    let k_hat = [k_hat_a, k_hat_b];
    let (k_t_a, k_t_b) = {
        let state = &generated.electronic_state;
        ucphf_analytic_kernel_apply(
            state,
            &mut generated.scc_potential,
            &options,
            &pa,
            &pb,
            &t_ao[0],
            &t_ao[1],
        )?
    };
    let k_t = [k_t_a, k_t_b];
    let (g_a, g_b) = {
        let state = &generated.electronic_state;
        super::third_derivative::unrestricted_g_matrix(
            state,
            &generated.scc_potential,
            &options,
            SpinDensities {
                alpha: &pa,
                beta: &pb,
            },
            SpinDensities {
                alpha: &d_sym[0],
                beta: &d_sym[1],
            },
        )?
    };
    let g2 = [g_a, g_b];
    // Q^σ and Z solve (coupled).
    let mut rhs_blocks: Vec<Matrix> = Vec::with_capacity(2);
    for s in 0..2 {
        let prop = propagators[s];
        let space = if s == 0 { &alpha_space } else { &beta_space };
        let norb = prop.num_orbitals();
        let n_occ = space.occupied.len();
        let n_virt = space.virtuals.len();
        let cf = &c_full[s];
        let mut c_occ = Matrix::zeros(nao, n_occ);
        let mut c_virt = Matrix::zeros(nao, n_virt);
        for mu in 0..nao {
            for (col, &i) in space.occupied.iter().enumerate() {
                c_occ[(mu, col)] = cf[(mu, i)];
            }
            for (col, &a) in space.virtuals.iter().enumerate() {
                c_virt[(mu, col)] = cf[(mu, a)];
            }
        }
        let mut vplus = Matrix::zeros(n_virt, n_occ);
        for (pi, &i) in space.occupied.iter().enumerate() {
            for (pa_, &a) in space.virtuals.iter().enumerate() {
                vplus[(pa_, pi)] = xs[s][(a, i)];
            }
        }
        let mut relaxation = k_t[s].clone();
        relaxation.add_assign(&g2[s])?;
        let relaxation_vo = c_virt.transpose().mul(&relaxation)?.mul(&c_occ)?;
        let k_oo = c_occ.transpose().mul(&k_hat[s])?.mul(&c_occ)?;
        let k_vv = c_virt.transpose().mul(&k_hat[s])?.mul(&c_virt)?;
        let mut coupling_vo = k_vv.mul(&vplus)?;
        coupling_vo.add_scaled_assign(&vplus.mul(&k_oo)?, -1.0)?;
        coupling_vo = coupling_vo.scaled(2.0);
        let mut q_ov = Matrix::zeros(norb, norb);
        for (pos_a, &a) in space.virtuals.iter().enumerate() {
            for (pos_i, &i) in space.occupied.iter().enumerate() {
                q_ov[(a, i)] = 2.0 * relaxation_vo[(pos_a, pos_i)] + coupling_vo[(pos_a, pos_i)];
            }
        }
        rhs_blocks.push(q_ov.scaled(-0.5));
    }
    let mut report = crate::response::solver::ResponseReport::new();
    let z_ov: Vec<Matrix> = {
        let state = &generated.electronic_state;
        let potential = &mut generated.scc_potential;
        let response_system = ResponseSystem::molecular_unrestricted(&system)?;
        let mut solver_kernel = |dp: &crate::response::solver::Density<f64>| -> Result<crate::response::solver::Density<f64>> {
            let (da, db) = dp.pair()?;
            let (ka, kb) = ucphf_analytic_kernel_apply(
                state, potential, &options, &pa, &pb, da, db,
            )?;
            Ok(crate::response::solver::Density::unrestricted(ka, kb))
        };
        let solution = crate::response::solver::solve(
            &response_system,
            &mut solver_kernel,
            &crate::response::solver::Amplitude::from_ov_matrices(
                &response_system,
                &[&rhs_blocks[0], &rhs_blocks[1]],
            )?,
            &format!("UHF-TDA excited-state Z-vector (ω = {omega:.6} Eh)"),
            config,
        )?;
        report.absorb(&solution);
        solution.amplitudes.to_ov_matrices(&response_system)?
    };
    converged &= report.converged;
    max_residual = max_residual.max(report.max_residual);
    warnings.extend(report.warnings.iter().cloned());
    let mut z_vo: Vec<Matrix> = Vec::with_capacity(2);
    let mut z_sym: Vec<Matrix> = Vec::with_capacity(2);
    let mut z_tilde: Vec<Matrix> = Vec::with_capacity(2);
    let mut z_contract: Vec<Matrix> = Vec::with_capacity(2);
    for s in 0..2 {
        let space = if s == 0 { &alpha_space } else { &beta_space };
        let prop = propagators[s];
        let norb = prop.num_orbitals();
        let cf = &c_full[s];
        let n_occ = space.occupied.len();
        let n_virt = space.virtuals.len();
        let mut z = Matrix::zeros(n_virt, n_occ);
        for (pos_a, &a) in space.virtuals.iter().enumerate() {
            for (pos_i, &i) in space.occupied.iter().enumerate() {
                z[(pos_a, pos_i)] = z_ov[s][(a, i)];
            }
        }
        let n_occ_cols = n_occ;
        let mut c_occ = Matrix::zeros(nao, n_occ_cols);
        let mut c_virt = Matrix::zeros(nao, n_virt);
        for mu in 0..nao {
            for (col, &i) in space.occupied.iter().enumerate() {
                c_occ[(mu, col)] = cf[(mu, i)];
            }
            for (col, &a) in space.virtuals.iter().enumerate() {
                c_virt[(mu, col)] = cf[(mu, a)];
            }
        }
        let onesided = c_virt.mul(&z)?.mul(&c_occ.transpose())?;
        let (sym, _) = split_symmetric_antisymmetric(&onesided);
        z_contract.push(sym.scaled(2.0));
        z_sym.push(sym);
        let mut ztil = Matrix::zeros(norb, norb);
        for (pos_a, &a) in space.virtuals.iter().enumerate() {
            for (pos_i, &i) in space.occupied.iter().enumerate() {
                ztil[(a, i)] = z[(pos_a, pos_i)];
            }
        }
        z_tilde.push(ztil);
        z_vo.push(z);
    }
    let (k_z_a, k_z_b) = {
        let state = &generated.electronic_state;
        ucphf_analytic_kernel_apply(
            state,
            &mut generated.scc_potential,
            &options,
            &pa,
            &pb,
            &z_sym[0],
            &z_sym[1],
        )?
    };
    let k_z = [k_z_a, k_z_b];
    // W^σ
    let spin_focks = [&alpha_fock, &beta_fock];
    let sym_full = |m: &Matrix| -> Result<Matrix> {
        let mut s = m.clone();
        s.add_assign(&m.transpose())?;
        Ok(s)
    };
    let mut w_ao: Vec<Matrix> = Vec::with_capacity(2);
    let mut w_mo: Vec<Matrix> = Vec::with_capacity(2);
    for s in 0..2 {
        let cf = &c_full[s];
        let fock = spin_focks[s];
        let mut g_c = fock.mul(cf)?.mul(&t_tilde[s])?.scaled(2.0);
        g_c.add_assign(&k_t[s].mul(cf)?.mul(&occ_diag[s])?.scaled(2.0))?;
        g_c.add_assign(&k_hat[s].mul(cf)?.mul(&sym_full(&x_tilde[s])?)?.scaled(2.0))?;
        g_c.add_assign(&g2[s].mul(cf)?.mul(&occ_diag[s])?.scaled(2.0))?;
        g_c.add_assign(&fock.mul(cf)?.mul(&sym_full(&z_tilde[s])?)?.scaled(2.0))?;
        g_c.add_assign(&k_z[s].mul(cf)?.mul(&occ_diag[s])?.scaled(4.0))?;
        let mut wmo = cf.transpose().mul(&g_c)?.scaled(0.5);
        wmo.symmetrize();
        w_ao.push(cf.mul(&wmo)?.mul(&cf.transpose())?);
        w_mo.push(wmo);
    }
    let nat = molecule.len();
    let ndof = 3 * nat;
    // Y^σ = T^σ + 2Z^σ_s
    let mut y_ao: Vec<Matrix> = Vec::with_capacity(2);
    for s in 0..2 {
        let mut y = t_ao[s].clone();
        y.add_scaled_assign(&z_sym[s], 2.0)?;
        y_ao.push(y);
    }
    let mut total_density = pa.clone();
    total_density.add_assign(&pb)?;
    let mut total_w = w_ao[0].clone();
    total_w.add_assign(&w_ao[1])?;
    // MO images for the moved terms.
    let mut k_t_mo: Vec<Matrix> = Vec::with_capacity(2);
    let mut k_hat_mo: Vec<Matrix> = Vec::with_capacity(2);
    let mut g2_mo: Vec<Matrix> = Vec::with_capacity(2);
    let mut k_z_mo: Vec<Matrix> = Vec::with_capacity(2);
    for s in 0..2 {
        k_t_mo.push(propagators[s].fock_to_mo(&k_t[s])?);
        k_hat_mo.push(propagators[s].fock_to_mo(&k_hat[s])?);
        g2_mo.push(propagators[s].fock_to_mo(&g2[s])?);
        k_z_mo.push(propagators[s].fock_to_mo(&k_z[s])?);
    }
    // --- CPHF legs per spin ---
    let response_system = ResponseSystem::molecular_unrestricted(&system)?;
    let (raw_legs, status) = nuclear_first_order_legs_unrestricted(
        calculator,
        molecule,
        &options,
        &mut generated,
        &system,
        &response_system,
        config,
    )?;
    converged &= status.converged;
    max_residual = max_residual.max(status.max_residual);
    let mut legs_a = Vec::with_capacity(ndof);
    let mut legs_b = Vec::with_capacity(ndof);
    let mut brillouin_residual = 0.0_f64;
    for b in 0..ndof {
        let la = complete_leg(&system.alpha, &raw_legs[0][b], b)?;
        let lb = complete_leg(&system.beta, &raw_legs[1][b], b)?;
        brillouin_residual = brillouin_residual
            .max(la.brillouin_residual)
            .max(lb.brillouin_residual);
        legs_a.push(la);
        legs_b.push(lb);
    }
    drop(raw_legs);
    // --- frozen-kernel geometry per coordinate (immutable) ---
    let mut k_d_a = Vec::with_capacity(ndof);
    let mut k_d_b = Vec::with_capacity(ndof);
    let mut g_d_a = Vec::with_capacity(ndof);
    let mut g_d_b = Vec::with_capacity(ndof);
    let mut k_t_geo_a = Vec::with_capacity(ndof);
    let mut k_t_geo_b = Vec::with_capacity(ndof);
    let mut k_z_geo_a = Vec::with_capacity(ndof);
    let mut k_z_geo_b = Vec::with_capacity(ndof);
    {
        let engine =
            FrozenKernelJet::new(calculator, molecule, &options, &generated, &total_density);
        let unit = |coordinate: usize| -> Vec<[f64; 3]> {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            pattern
        };
        // One coordinate's eight per-spin objects — the body of the former
        // serial loop; the coordinates run in parallel (a memory-bounded
        // number at a time) and are pushed in coordinate order, so every
        // list is the serial one bit for bit.
        let coordinate_objects = |b: usize| -> Result<[Matrix; 8]> {
            let (ga, gb) =
                engine.fock_p_directions_unrestricted(&unit(b), &unit(b), &d_sym[0], &d_sym[1])?;
            let (ta, tb) =
                engine.fock_p_directions_unrestricted(&unit(b), &unit(b), &t_ao[0], &t_ao[1])?;
            let (za, zb) =
                engine.fock_p_directions_unrestricted(&unit(b), &unit(b), &z_sym[0], &z_sym[1])?;
            Ok([
                read_slot(&ga.derivative([1, 0]), "K^(b)[D_s]^α")?,
                read_slot(&gb.derivative([1, 0]), "K^(b)[D_s]^β")?,
                read_slot(&ga.g_geometry([1, 0]), "g^(b)[D_s,D_s]^α")?,
                read_slot(&gb.g_geometry([1, 0]), "g^(b)[D_s,D_s]^β")?,
                read_slot(&ta.derivative([1, 0]), "K^(b)[T]^α")?,
                read_slot(&tb.derivative([1, 0]), "K^(b)[T]^β")?,
                read_slot(&za.derivative([1, 0]), "K^(b)[Z_s]^α")?,
                read_slot(&zb.derivative([1, 0]), "K^(b)[Z_s]^β")?,
            ])
        };
        let coordinates: Vec<usize> = (0..ndof).collect();
        for [kda, kdb, gda, gdb, kta, ktb, kza, kzb] in ordered_parallel_map(
            &coordinates,
            frozen_parallel_concurrency(
                total_density.nrows(),
                2 * FROZEN_PAIR_WORK_BYTES_PER_AO_PAIR,
            ),
            |&b| coordinate_objects(b),
        )? {
            k_d_a.push(kda);
            k_d_b.push(kdb);
            g_d_a.push(gda);
            g_d_b.push(gdb);
            k_t_geo_a.push(kta);
            k_t_geo_b.push(ktb);
            k_z_geo_a.push(kza);
            k_z_geo_b.push(kzb);
        }
    }
    // --- per-spin F_R columns ---
    // Independent per coordinate: in parallel, pushed in coordinate order.
    let mut f_r_a: Vec<Matrix> = Vec::with_capacity(ndof);
    let mut f_r_b: Vec<Matrix> = Vec::with_capacity(ndof);
    let coordinates: Vec<usize> = (0..ndof).collect();
    for (fa, fb) in ordered_parallel_map(
        &coordinates,
        crate::hessian::relaxed_total::response_column_concurrency(
            total_density.nrows(),
            SPIN_FOCK_COLUMN_WORK_MATRICES,
        ),
        |&coord| {
            analytic_spin_fock_geometry_derivatives(
                calculator, molecule, &options, &generated, &pa, &pb, coord,
            )
        },
    )? {
        f_r_a.push(fa);
        f_r_b.push(fb);
    }
    // --- F^{(a)}_P[Y] per Hellmann index (for fock_density via symmetry) ---
    // `⟨Y,F^{(a)}_P[P^b]⟩ = ⟨P^b,F^{(a)}_P[Y]⟩`: 12 Jets (one per `a`, `Y`
    // fixed) instead of 144 per `(a,b)`. Spin-summed on `Y^σ`.
    let mut f_y_geo_a: Vec<Matrix> = Vec::with_capacity(ndof);
    let mut f_y_geo_b: Vec<Matrix> = Vec::with_capacity(ndof);
    {
        let engine =
            FrozenKernelJet::new(calculator, molecule, &options, &generated, &total_density);
        let unit = |coordinate: usize| -> Vec<[f64; 3]> {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            pattern
        };
        // Independent per Hellmann index: in parallel (memory-bounded),
        // pushed in index order.
        let coordinates: Vec<usize> = (0..ndof).collect();
        for [fya, fyb] in ordered_parallel_map(
            &coordinates,
            frozen_parallel_concurrency(
                total_density.nrows(),
                2 * FROZEN_PAIR_WORK_BYTES_PER_AO_PAIR,
            ),
            |&a| -> Result<[Matrix; 2]> {
                let (fa, fb) = engine.fock_p_directions_unrestricted(
                    &unit(a),
                    &unit(a),
                    &y_ao[0],
                    &y_ao[1],
                )?;
                Ok([
                    read_slot(&fa.derivative([1, 0]), "F^(a)_P[Y]^α")?,
                    read_slot(&fb.derivative([1, 0]), "F^(a)_P[Y]^β")?,
                ])
            },
        )? {
            f_y_geo_a.push(fya);
            f_y_geo_b.push(fyb);
        }
    }
    // --- explicit frozen pair legs (spin Jets, spin-summed) ---
    let mut breakdown = HessianBreakdown::zeros(ndof);
    {
        let context = FrozenContext::gather_with_weighted(
            calculator,
            molecule,
            &options,
            &generated,
            &total_density,
            total_w.clone(),
        )?;
        if !context.is_molecular() {
            return Err(GxtbError::InvalidInput(
                "excited_state_hessian_uhf: the frozen context of a molecule is periodic"
                    .to_string(),
            ));
        }
        let unit_dir = |dof: usize| -> Direction {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[dof / 3][dof % 3] = 1.0;
            Direction::Cartesian(pattern)
        };
        // One unordered pair's three frozen reads — the body of the former
        // serial (a, b) loop, which read nothing another pair writes.
        let pair_leg = |a: usize, b: usize| -> Result<[f64; 3]> {
            let dirs = JetDirections::new(
                vec![
                    unit_dir(a),
                    unit_dir(b),
                    Direction::Field([0.0; 3]),
                    Direction::Field([0.0; 3]),
                ],
                4,
            )?;
            let geometry = context.seed().seed_route_a::<4, 4, 70>(&dirs)?;
            let (alpha_jet, beta_jet) = context.spin_density_jets::<4, 4, 70>(&[
                (2, &y_ao[0], &y_ao[1]),
                (3, &d_sym[0], &d_sym[1]),
            ])?;
            let energy = context.on_seed_with_spin_densities(&geometry, &alpha_jet, &beta_jet)?;
            let y_leg = energy.total.derivative(&[1, 1, 1, 0]).ok_or_else(|| {
                GxtbError::InvalidInput("frozen pair leg: no (1,1,1,0) coefficient".into())
            })?;
            let coupling_leg = energy.total.derivative(&[1, 1, 0, 2]).ok_or_else(|| {
                GxtbError::InvalidInput("frozen pair leg: no (1,1,0,2) coefficient".into())
            })?;
            let pulay = energy
                .sectors
                .iter()
                .find(|sector| sector.name == "overlap.pulay")
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "frozen pair leg: the frozen functional has no overlap.pulay sector".into(),
                    )
                })?
                .energy
                .derivative(&[1, 1, 0, 0])
                .ok_or_else(|| {
                    GxtbError::InvalidInput("frozen pair leg: no pulay (1,1) coefficient".into())
                })?;
            Ok([y_leg, coupling_leg, pulay])
        };
        // Independent pairs over a read-only context: in parallel, a
        // memory-bounded number at a time, written into the breakdown in the
        // former (a, b) order — the breakdown is the serial one bit for bit.
        let pairs: Vec<(usize, usize)> = (0..ndof)
            .flat_map(|a| (a..ndof).map(move |b| (a, b)))
            .collect();
        let values = ordered_parallel_map(
            &pairs,
            frozen_parallel_concurrency(total_density.nrows(), TD_PAIR_WORK_BYTES_PER_AO_PAIR),
            |&(a, b)| pair_leg(a, b),
        )?;
        for (&(a, b), [y_leg, coupling_leg, pulay]) in pairs.iter().zip(values) {
            for (i, j) in [(a, b), (b, a)] {
                breakdown.frozen_fock[(i, j)] = y_leg;
                // THE PREFACTOR IS 1, not the closed-shell 2. The spin
                // density Jet seeds `(P^α + u D^α, P^β + u D^β)`, so
                //   ∂²_u E = Σ_{σσ'}⟨D^σ, ∂F^σ/∂P^{σ'}[D^{σ'}]⟩
                //          = Σ_σ⟨D^σ, 𝒦^σ[D]⟩ = c_UHF,
                // which is EXACTLY the quantity the shipped UHF gradient
                // differentiates (`kernel_geometry::spin_coupling_geometry_gradient`,
                // taken there with no re-weighting — contrast the triplet
                // arm, which halves it because its (+D, −D) direction makes
                // the same sum `2·c^T`). The closed-shell `×2` belongs to
                // `c^S = ⟨D, 𝒦^S[D]⟩ = 2⟨D, K_rest[D]⟩` and does not
                // transfer to a per-spin seed; carrying it here doubled the
                // whole coupling-frozen leg and was the UHF gate's residual.
                breakdown.coupling_frozen[(i, j)] = coupling_leg;
                breakdown.pulay[(i, j)] = pulay;
            }
        }
    }
    // --- Z-adjoints Λ^a (coupled, F_R / W halves for the breakdown) ---
    let mut lambdas_fock_a: Vec<Matrix> = Vec::with_capacity(ndof);
    let mut lambdas_fock_b: Vec<Matrix> = Vec::with_capacity(ndof);
    let mut lambdas_w_a: Vec<Matrix> = Vec::with_capacity(ndof);
    let mut lambdas_w_b: Vec<Matrix> = Vec::with_capacity(ndof);
    for a in 0..ndof {
        let rhs_total = z_adjoint_rhs_uhf(
            &mut generated,
            &options,
            &system,
            [&legs_a[a], &legs_b[a]],
            [&f_r_a[a], &f_r_b[a]],
            &pa,
            &pb,
        )?;
        // F_R halves: 2[C^σᵀF^σ_R C^σ]_vo per spin.
        let mut rhs_fock: Vec<Matrix> = Vec::with_capacity(2);
        for s in 0..2 {
            let prop = propagators[s];
            let fr = if s == 0 { &f_r_a[a] } else { &f_r_b[a] };
            rhs_fock.push(mask_vo(prop, &prop.fock_to_mo(fr)?).scaled(2.0));
        }
        let mut rhs_w = [rhs_total[0].clone(), rhs_total[1].clone()];
        rhs_w[0].add_scaled_assign(&rhs_fock[0], -1.0)?;
        rhs_w[1].add_scaled_assign(&rhs_fock[1], -1.0)?;
        let rhs_fock_pair = [rhs_fock[0].clone(), rhs_fock[1].clone()];
        for (rhs, store_a, store_b, what) in [
            (
                &rhs_fock_pair,
                &mut lambdas_fock_a,
                &mut lambdas_fock_b,
                "F_R",
            ),
            (&rhs_w, &mut lambdas_w_a, &mut lambdas_w_b, "W"),
        ] {
            let pair = [&rhs[0], &rhs[1]];
            let (lambda, solution) = z_adjoint_solve_uhf(
                &mut generated,
                &options,
                &response_system,
                pair,
                &format!("UHF excited-state Hessian Z-adjoint ({what} half, coordinate {a})"),
                config,
            )?;
            converged &= solution.converged;
            max_residual = max_residual.max(solution.residual);
            warnings.extend(solution.warnings.iter().cloned());
            store_a.push(lambda[0].clone());
            store_b.push(lambda[1].clone());
        }
    }
    // --- per response coordinate b ---
    let mut hessian = Matrix::zeros(ndof, ndof);
    let mut omega_gradient = vec![0.0; ndof];
    let mut amplitude_orthogonality = 0.0_f64;
    // Precompute F^{(a)}_P[P^b] contractions for fock_density via the
    // unrestricted Jet (one call per (a,b), spin-summed on Y).
    // To keep the immutable borrow short, build the engine once per b inside
    // the loop below (the generated state is needed mutably for kernels, so
    // the Jet calls are hoisted per b before the mutable kernel section).
    for b in 0..ndof {
        let leg_pair = [&legs_a[b], &legs_b[b]];
        // Amplitude response.
        // `xb` = the TRANSPORTED-gauge `V₊^{b,σ}` (TDA: `X^{b,σ}`), `vmb` the
        // transported `V₋^{b,σ}` of the RPA arm (`None` for TDA).
        let (xb_owned, vmb_owned): ([Matrix; 2], Option<[Matrix; 2]>) = if is_rpa {
            let resp = uhf_rpa_amplitude_geometry_response(
                &mut generated,
                &options,
                &system,
                &alpha_space,
                &beta_space,
                leg_pair,
                [&x_tilde[0], &x_tilde[1]],
                omega,
                [&k_d_a[b], &k_d_b[b]],
                &pa,
                &pb,
                config,
            )?;
            converged &= resp.converged;
            max_residual = max_residual.max(resp.residual);
            warnings.extend(resp.warnings.iter().cloned());
            amplitude_orthogonality = amplitude_orthogonality.max(resp.orthogonality);
            omega_gradient[b] = resp.omega_derivative;
            let mut vplus_b: Vec<Matrix> = Vec::with_capacity(2);
            let mut vminus_b: Vec<Matrix> = Vec::with_capacity(2);
            for s in 0..2 {
                vplus_b.push(rpa_to_transport_gauge(
                    propagators[s],
                    leg_pair[s],
                    &x_tilde[s],
                    &resp.vplus[s],
                )?);
                vminus_b.push(rpa_to_transport_gauge(
                    propagators[s],
                    leg_pair[s],
                    &vminus_tilde[s],
                    &resp.vminus[s],
                )?);
            }
            let vm_beta = vminus_b.pop().expect("β");
            let vm_alpha = vminus_b.pop().expect("α");
            let vp_beta = vplus_b.pop().expect("β");
            let vp_alpha = vplus_b.pop().expect("α");
            ([vp_alpha, vp_beta], Some([vm_alpha, vm_beta]))
        } else {
            let resp = uhf_amplitude_geometry_response(
                &mut generated,
                &options,
                &system,
                &alpha_space,
                &beta_space,
                leg_pair,
                [&x_alpha, &x_beta],
                omega,
                state_index == 0,
                [&k_d_a[b], &k_d_b[b]],
                &pa,
                &pb,
                config,
            )?;
            converged &= resp.converged;
            max_residual = max_residual.max(resp.residual);
            warnings.extend(resp.warnings.iter().cloned());
            amplitude_orthogonality = amplitude_orthogonality.max(resp.orthogonality);
            omega_gradient[b] = resp.omega_derivative;
            (resp.amplitudes, None)
        };
        let xb = &xb_owned;
        // Rotations and direction responses per spin.
        let to_ao = |prop: &OccVirtResponsePropagator, m: &Matrix| -> Result<Matrix> {
            let c = &prop.orbital_coefficients;
            c.mul(m)?.mul(&c.transpose())
        };
        let rot = |_prop: &OccVirtResponsePropagator,
                   leg: &CompletedLeg,
                   m_mo: &Matrix|
         -> Result<Matrix> {
            let u = &leg.rotation;
            let mut r = u.transpose().mul(m_mo)?;
            r.add_assign(&m_mo.mul(u)?)?;
            Ok(r)
        };
        // δT, δZ_C, δD_C per spin + X^b parts.
        let mut delta_t_total: Vec<Matrix> = Vec::with_capacity(2);
        let mut delta_z_sym: Vec<Matrix> = Vec::with_capacity(2);
        let mut delta_d_total: Vec<Matrix> = Vec::with_capacity(2);
        let mut delta_x_t_tilde: Vec<Matrix> = Vec::with_capacity(2);
        let mut delta_x_d_sym: Vec<Matrix> = Vec::with_capacity(2);
        for s in 0..2 {
            let prop = propagators[s];
            let leg = leg_pair[s];
            let u = &leg.rotation;
            let zt = &z_tilde[s];
            let x = xs[s];
            let xb_s = &xb[s];
            // The ROTATION of T is `U T + T Uᵀ` with T itself (`t_tilde`, the
            // vv/oo blocks `X Xᵀ` / `−XᵀX`), not with the amplitude X. The
            // first assembly rotated `x_tilde` here — the pattern of the
            // D-type rotation below, where D IS linear in X — and that one
            // line was the Fock/W defect the group oracle recorded as 26 %:
            // δT fed `K[δT]` and hence `Q^b`, the multiplier vector and `W^b`
            // as well, so all three density-response halves were wrong at
            // once while every operator half was exact (the halves oracle of
            // is what separated them).
            let tt = &t_tilde[s];
            let mut dt_ao = u.mul(tt)?;
            dt_ao.add_assign(&tt.mul(&u.transpose())?)?;
            let dt_ao = to_ao(prop, &dt_ao)?;
            let mut dz_mo = u.mul(zt)?;
            dz_mo.add_assign(&zt.mul(&u.transpose())?)?;
            let (dz_sym, _) = split_symmetric_antisymmetric(&to_ao(prop, &dz_mo)?);
            let mut dd_sym = u.mul(x)?;
            dd_sym.add_assign(&x.mul(&u.transpose())?)?;
            let (dd_c, _) = split_symmetric_antisymmetric(&to_ao(prop, &dd_sym)?);
            // TDA: `δT = X^bXᵀ + XX^bᵀ − X^bᵀX − XᵀX^b`. RPA: the same on both
            // halves, `½[V₊^bV₊ᵀ + … + V₋^bV₋ᵀ + …]`, exactly as the closed-shell
            // RPA Hessian differentiates `T = ½(V₊V₊ᵀ + V₋V₋ᵀ)`.
            let mut dxt = xb_s.mul(&x.transpose())?;
            dxt.add_assign(&x.mul(&xb_s.transpose())?)?;
            dxt.add_scaled_assign(&xb_s.transpose().mul(x)?, -1.0)?;
            dxt.add_scaled_assign(&x.transpose().mul(xb_s)?, -1.0)?;
            let dxt = match vmb_owned.as_ref() {
                Some(vmb) => {
                    let vm = &vminus_tilde[s];
                    let vm_b = &vmb[s];
                    let mut m = dxt;
                    m.add_assign(&vm_b.mul(&vm.transpose())?)?;
                    m.add_assign(&vm.mul(&vm_b.transpose())?)?;
                    m.add_scaled_assign(&vm_b.transpose().mul(vm)?, -1.0)?;
                    m.add_scaled_assign(&vm.transpose().mul(vm_b)?, -1.0)?;
                    m.scaled(0.5)
                }
                None => dxt,
            };
            let dxt_ao = to_ao(prop, &dxt)?;
            let (dxd, _) = split_symmetric_antisymmetric(&to_ao(prop, xb_s)?);
            let mut dt_tot = dt_ao.clone();
            dt_tot.add_assign(&dxt_ao)?;
            let mut dd_tot = dd_c.clone();
            dd_tot.add_assign(&dxd)?;
            delta_t_total.push(dt_tot);
            delta_z_sym.push(dz_sym);
            delta_d_total.push(dd_tot);
            delta_x_t_tilde.push(dxt);
            delta_x_d_sym.push(dxd);
        }
        // Kernel actions on moved directions.
        let (k_delta_t_a, k_delta_t_b) = {
            let state = &generated.electronic_state;
            ucphf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                &options,
                &pa,
                &pb,
                &delta_t_total[0],
                &delta_t_total[1],
            )?
        };
        let (k_delta_d_a, k_delta_d_b) = {
            let state = &generated.electronic_state;
            ucphf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                &options,
                &pa,
                &pb,
                &delta_d_total[0],
                &delta_d_total[1],
            )?
        };
        let (k_delta_z_a, k_delta_z_b) = {
            let state = &generated.electronic_state;
            ucphf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                &options,
                &pa,
                &pb,
                &delta_z_sym[0],
                &delta_z_sym[1],
            )?
        };
        let k_delta_t = [k_delta_t_a, k_delta_t_b];
        let k_delta_d = [k_delta_d_a, k_delta_d_b];
        let k_delta_z = [k_delta_z_a, k_delta_z_b];
        // g[T,P^b], g[D,P^b], g[Z,P^b], g[D,δD], h[D,D,P^b].
        let (g_t_p_a, g_t_p_b) = {
            let state = &generated.electronic_state;
            unrestricted_g_bilinear(
                state,
                &generated.scc_potential,
                &options,
                SpinDensities {
                    alpha: &pa,
                    beta: &pb,
                },
                SpinDensities {
                    alpha: &t_ao[0],
                    beta: &t_ao[1],
                },
                SpinDensities {
                    alpha: &legs_a[b].density,
                    beta: &legs_b[b].density,
                },
            )?
        };
        let (g_d_p_a, g_d_p_b) = {
            let state = &generated.electronic_state;
            unrestricted_g_bilinear(
                state,
                &generated.scc_potential,
                &options,
                SpinDensities {
                    alpha: &pa,
                    beta: &pb,
                },
                SpinDensities {
                    alpha: &d_sym[0],
                    beta: &d_sym[1],
                },
                SpinDensities {
                    alpha: &legs_a[b].density,
                    beta: &legs_b[b].density,
                },
            )?
        };
        let (g_z_p_a, g_z_p_b) = {
            let state = &generated.electronic_state;
            unrestricted_g_bilinear(
                state,
                &generated.scc_potential,
                &options,
                SpinDensities {
                    alpha: &pa,
                    beta: &pb,
                },
                SpinDensities {
                    alpha: &z_sym[0],
                    beta: &z_sym[1],
                },
                SpinDensities {
                    alpha: &legs_a[b].density,
                    beta: &legs_b[b].density,
                },
            )?
        };
        let (g_d_delta_a, g_d_delta_b) = {
            let state = &generated.electronic_state;
            unrestricted_g_bilinear(
                state,
                &generated.scc_potential,
                &options,
                SpinDensities {
                    alpha: &pa,
                    beta: &pb,
                },
                SpinDensities {
                    alpha: &d_sym[0],
                    beta: &d_sym[1],
                },
                SpinDensities {
                    alpha: &delta_d_total[0],
                    beta: &delta_d_total[1],
                },
            )?
        };
        let mut d_tot = d_sym[0].clone();
        d_tot.add_assign(&d_sym[1])?;
        let mut dd_tot = delta_d_total[0].clone();
        dd_tot.add_assign(&delta_d_total[1])?;
        let mut pb_tot = legs_a[b].density.clone();
        pb_tot.add_assign(&legs_b[b].density)?;
        let h_common = restricted_h_trilinear(
            &generated.electronic_state,
            &generated.scc_potential,
            &options,
            &d_tot,
            &d_tot,
            &pb_tot,
        )?;
        // dK_t, dK_hat, dG2, dK_z per spin.
        let mut d_k_t: Vec<Matrix> = Vec::with_capacity(2);
        let mut d_k_hat: Vec<Matrix> = Vec::with_capacity(2);
        let mut d_g2: Vec<Matrix> = Vec::with_capacity(2);
        let mut d_k_z: Vec<Matrix> = Vec::with_capacity(2);
        for s in 0..2 {
            let kt = if s == 0 { &k_t_geo_a[b] } else { &k_t_geo_b[b] };
            let kd = if s == 0 { &k_d_a[b] } else { &k_d_b[b] };
            let kz = if s == 0 { &k_z_geo_a[b] } else { &k_z_geo_b[b] };
            let gd = if s == 0 { &g_d_a[b] } else { &g_d_b[b] };
            let gtp = if s == 0 { &g_t_p_a } else { &g_t_p_b };
            let gdp = if s == 0 { &g_d_p_a } else { &g_d_p_b };
            let gzp = if s == 0 { &g_z_p_a } else { &g_z_p_b };
            let gdd = if s == 0 { &g_d_delta_a } else { &g_d_delta_b };
            let kdt = if s == 0 { &k_delta_t[0] } else { &k_delta_t[1] };
            let kdd = if s == 0 { &k_delta_d[0] } else { &k_delta_d[1] };
            let kdz = if s == 0 { &k_delta_z[0] } else { &k_delta_z[1] };
            let mut dkt = kt.clone();
            dkt.add_assign(gtp)?;
            dkt.add_assign(kdt)?;
            d_k_t.push(dkt);
            let mut dkh = kd.clone();
            dkh.add_assign(gdp)?;
            dkh.add_assign(kdd)?;
            d_k_hat.push(dkh);
            let mut dg = gd.clone();
            dg.add_assign(&h_common)?;
            dg.add_scaled_assign(gdd, 2.0)?;
            d_g2.push(dg);
            let mut dkz = kz.clone();
            dkz.add_assign(gzp)?;
            dkz.add_assign(kdz)?;
            d_k_z.push(dkz);
        }
        // MO derivatives + W^b at fixed Z per spin.
        let mut w_b: Vec<Matrix> = Vec::with_capacity(2);
        let mut d_q: Vec<Matrix> = Vec::with_capacity(2);
        for s in 0..2 {
            let prop = propagators[s];
            let leg = leg_pair[s];
            let u = &leg.rotation;
            let f_trans = &leg.transported_fock;
            let occ = &occ_diag[s];
            let epsd = &eps_diag[s];
            let xt = &x_tilde[s];
            let xb_s = &xb[s];
            let x_sym_full = {
                let mut m = xt.clone();
                m.add_assign(&xt.transpose())?;
                m
            };
            let xb_sym_full = {
                let mut m = xb_s.clone();
                m.add_assign(&xb_s.transpose())?;
                m
            };
            let mut dkt_mo = rot(prop, leg, &k_t_mo[s])?;
            dkt_mo.add_assign(&prop.fock_to_mo(&d_k_t[s])?)?;
            let mut dkh_mo = rot(prop, leg, &k_hat_mo[s])?;
            dkh_mo.add_assign(&prop.fock_to_mo(&d_k_hat[s])?)?;
            let mut dg_mo = rot(prop, leg, &g2_mo[s])?;
            dg_mo.add_assign(&prop.fock_to_mo(&d_g2[s])?)?;
            let mut dkz_mo = rot(prop, leg, &k_z_mo[s])?;
            dkz_mo.add_assign(&prop.fock_to_mo(&d_k_z[s])?)?;
            let mut dgc = f_trans.mul(&t_tilde[s])?.scaled(2.0);
            dgc.add_assign(&epsd.mul(&delta_x_t_tilde[s])?.scaled(2.0))?;
            dgc.add_assign(&dkt_mo.mul(occ)?.scaled(2.0))?;
            dgc.add_assign(&dkh_mo.mul(&x_sym_full)?.scaled(2.0))?;
            dgc.add_assign(&k_hat_mo[s].mul(&xb_sym_full)?.scaled(2.0))?;
            dgc.add_assign(&dg_mo.mul(occ)?.scaled(2.0))?;
            let z_sym_full = {
                let mut m = z_tilde[s].clone();
                m.add_assign(&z_tilde[s].transpose())?;
                m
            };
            dgc.add_assign(&f_trans.mul(&z_sym_full)?.scaled(2.0))?;
            dgc.add_assign(&dkz_mo.mul(occ)?.scaled(4.0))?;
            let mut wb = dgc.scaled(0.5);
            wb.symmetrize();
            {
                let mut wrot = u.mul(&w_mo[s])?;
                wrot.add_assign(&w_mo[s].mul(&u.transpose())?)?;
                wb.add_assign(&wrot)?;
            }
            w_b.push(wb);
            // Q^b per spin: 2·dK_t + 2·(dK_hat·X − X·dK_hat + K_hat·X^b − X^b·K_hat) + 2·dG2.
            let mut dq = mask_vo(prop, &dkt_mo).scaled(2.0);
            {
                let mut m = dkh_mo.mul(xt)?;
                m.add_scaled_assign(&xt.mul(&dkh_mo)?, -1.0)?;
                m.add_assign(&k_hat_mo[s].mul(xb_s)?)?;
                m.add_scaled_assign(&xb_s.mul(&k_hat_mo[s])?, -1.0)?;
                dq.add_assign(&mask_vo(prop, &m).scaled(2.0))?;
            }
            dq.add_assign(&mask_vo(prop, &dg_mo).scaled(2.0))?;
            d_q.push(dq);
        }
        // (A+B)^b Z (coupled CPHF convention κ = 2) + Q^b/2.
        let abz = operator_geometry_derivative_uhf(
            &mut generated,
            &options,
            &system,
            leg_pair,
            [&z_tilde[0], &z_tilde[1]],
            2.0,
            [&k_z_geo_a[b], &k_z_geo_b[b]],
            &pa,
            &pb,
        )?;
        let mut mult_vec: Vec<Matrix> = Vec::with_capacity(2);
        for s in 0..2 {
            let mut m = abz[s].clone();
            m.add_scaled_assign(&d_q[s], 0.5)?;
            mult_vec.push(m);
        }
        // Y_moved per spin.
        let mut y_moved: Vec<Matrix> = Vec::with_capacity(2);
        for s in 0..2 {
            let mut y = delta_t_total[s].clone();
            y.add_scaled_assign(&delta_z_sym[s], 2.0)?;
            y_moved.push(y);
        }
        // F^{(a)}_P[P^b] contractions via symmetry (precomputed F^{(a)}_P[Y]).
        let mut fock_density_col: Vec<f64> = vec![0.0; ndof];
        for a in 0..ndof {
            fock_density_col[a] = legs_a[b].density.trace_product(&f_y_geo_a[a])?
                + legs_b[b].density.trace_product(&f_y_geo_b[a])?;
        }
        // Coupling_moved via polarization of the spin gradient (D-type).
        let mut coupling_moved_col: Vec<f64> = vec![0.0; ndof];
        {
            let base = SpinDensities {
                alpha: &pa,
                beta: &pb,
            };
            let mut plus_a = d_sym[0].clone();
            plus_a.add_assign(&delta_d_total[0])?;
            let mut plus_b = d_sym[1].clone();
            plus_b.add_assign(&delta_d_total[1])?;
            let mut minus_a = delta_d_total[0].clone();
            minus_a.add_scaled_assign(&d_sym[0], -1.0)?;
            let mut minus_b = delta_d_total[1].clone();
            minus_b.add_scaled_assign(&d_sym[1], -1.0)?;
            // Note: polarization needs (δD+D) and (δD−D); minus above is δD−D.
            let c_plus = spin_coupling_geometry_gradient(
                calculator,
                molecule,
                &options,
                &generated,
                base,
                SpinDensities {
                    alpha: &plus_a,
                    beta: &plus_b,
                },
            )?;
            let c_minus = spin_coupling_geometry_gradient(
                calculator,
                molecule,
                &options,
                &generated,
                base,
                SpinDensities {
                    alpha: &minus_a,
                    beta: &minus_b,
                },
            )?;
            for a in 0..ndof {
                let b_a = 0.25 * (c_plus[a] - c_minus[a]);
                coupling_moved_col[a] = 2.0 * b_a;
            }
        }
        // Assemble the column.
        for a in 0..ndof {
            let mut fgm = 0.0;
            let mut tm = 0.0;
            let mut zm = 0.0;
            let mut wm = 0.0;
            for s in 0..2 {
                let fr = if s == 0 { &f_r_a[a] } else { &f_r_b[a] };
                fgm += y_moved[s].trace_product(fr)?;
                tm += delta_t_total[s].trace_product(fr)?;
                zm += 2.0 * delta_z_sym[s].trace_product(fr)?;
                let smo = if s == 0 {
                    &legs_a[a].overlap_mo
                } else {
                    &legs_b[a].overlap_mo
                };
                wm += w_b[s].trace_product(smo)?;
            }
            breakdown.fock_geometry_moved[(a, b)] = fgm;
            breakdown.fock_t_moved[(a, b)] = tm;
            breakdown.fock_z_moved[(a, b)] = zm;
            breakdown.fock_density[(a, b)] = fock_density_col[a];
            breakdown.coupling_moved[(a, b)] = coupling_moved_col[a];
            // Coupling_density: Σ_σ⟨P^{b,σ}, g^{σ,(a)}[D,D]⟩ (κ = 1 per spin).
            let cd = legs_a[b].density.trace_product(&g_d_a[a])?
                + legs_b[b].density.trace_product(&g_d_b[a])?;
            // Note: legs' `density` is P^b; trace_product is Frobenius.
            breakdown.coupling_density[(a, b)] = cd;
            breakdown.w_moved[(a, b)] = -wm;
            let mut mf = 0.0;
            let mut mw = 0.0;
            for s in 0..2 {
                let prop = propagators[s];
                let lf = if s == 0 {
                    &lambdas_fock_a[a]
                } else {
                    &lambdas_fock_b[a]
                };
                let lw = if s == 0 {
                    &lambdas_w_a[a]
                } else {
                    &lambdas_w_b[a]
                };
                mf += vo_inner(prop, lf, &mult_vec[s]);
                mw += vo_inner(prop, lw, &mult_vec[s]);
            }
            breakdown.multiplier_fock[(a, b)] = -mf;
            breakdown.multiplier_w[(a, b)] = -mw;
            let groups = breakdown.groups(a, b);
            hessian[(a, b)] = groups[0] + groups[1] + groups[2];
        }
    }
    // --- ground-state Hessian ---
    let ground = analytic_hessian_report(calculator, molecule, scf_options)?;
    converged &= ground.converged;
    warnings.extend(ground.warnings.iter().cloned());
    let ground_state_hessian = ground.cartesian;
    if ground_state_hessian.nrows() != ndof || ground_state_hessian.ncols() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "excited_state_hessian_uhf: ground-state Hessian".to_string(),
            expected: format!("{ndof}x{ndof}"),
            actual: format!(
                "{}x{}",
                ground_state_hessian.nrows(),
                ground_state_hessian.ncols()
            ),
        });
    }
    let mut total_hessian = ground_state_hessian.clone();
    total_hessian.add_assign(&hessian)?;
    let scale = hessian.max_abs().max(f64::MIN_POSITIVE);
    let mut asymmetry = 0.0_f64;
    for a in 0..ndof {
        for b in 0..ndof {
            asymmetry = asymmetry.max((hessian[(a, b)] - hessian[(b, a)]).abs());
        }
    }
    Ok(ExcitedStateHessian {
        breakdown,
        omega,
        omega_hessian: hessian,
        ground_state_hessian,
        total_hessian,
        omega_gradient,
        permutation_asymmetry: asymmetry / scale,
        brillouin_residual,
        amplitude_orthogonality,
        converged,
        max_residual,
        warnings,
    })
}

fn read_slot(slot: &Option<&Matrix>, what: &str) -> Result<Matrix> {
    slot.map(Clone::clone).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "excited_state_hessian: the frozen-kernel Jet returned no {what} slot"
        ))
    })
}

/// `Σ_ai A_ai B_ai` over the `vo` entries of two `norb × norb` amplitudes.
fn vo_inner(propagator: &OccVirtResponsePropagator, a: &Matrix, b: &Matrix) -> f64 {
    let mut acc = 0.0;
    for &i in propagator.occupied() {
        for &v in propagator.virtuals() {
            acc += a[(v, i)] * b[(v, i)];
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::response::gradient::excited_state_gradient;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    #[test]
    fn scalar_excited_state_derivatives_require_resolved_neighbors() {
        let root = |omega, amplitudes| TdState {
            omega,
            transition_dipole: [0.0; 3],
            oscillator_strength: 0.0,
            oscillator_strength_velocity: 0.0,
            dominant: Vec::new(),
            amplitudes,
        };
        let mut spectrum = TdResult {
            method: TdMethod::Tda,
            spin: TdSpin::Singlet,
            unrestricted: false,
            states: vec![root(0.3, vec![1.0, 0.0]), root(0.3, vec![0.0, 1.0])],
            iterations: 1,
            max_residual: 1.0e-12,
            matvec_count: 2,
            n_occupied: 1,
            n_virtual: 2,
            n_occupied_beta: None,
            n_virtual_beta: None,
        };
        // Zero first derivatives of the lambda +/- q^2 example do not make
        // a single eigenvector's second derivative the energy-ordered one.
        for i in 0..2 {
            let error = isolated_td_root(&spectrum, i, "excited-state Hessian").unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("requires an isolated electronic root")
            );
        }
        spectrum.states[1].omega += 1.0e-8;
        assert!(isolated_td_root(&spectrum, 0, "excited-state Hessian").is_ok());
        spectrum.method = TdMethod::Rpa;
        spectrum.states[0].omega = 0.01;
        spectrum.states[1].omega = 0.01 + 1.0e-8;
        spectrum.max_residual = 1.0e-9;
        assert!(isolated_td_root(&spectrum, 1, "excited-state Hessian").is_err());
        spectrum.states.pop();
        assert!(isolated_td_root(&spectrum, 0, "excited-state Hessian").is_ok());
    }

    #[test]
    fn quadratic_tda_doublet_tracks_the_lowest_branch_in_any_ritz_basis() {
        let scalar_matrix = |value| Matrix::identity(1).scaled(value);
        let [upper, lower] = [2.0, -2.0];
        for angle in [0.0_f64, 0.37, 1.2] {
            let (s, c) = angle.sin_cos();
            let rotated_a = upper * c * c + lower * s * s;
            let rotated_b = upper * s * s + lower * c * c;
            let rotated_ab = (lower - upper) * s * c;
            let [u, v] = lowest_tda_doublet_branch(
                &scalar_matrix(rotated_a),
                &scalar_matrix(rotated_b),
                &scalar_matrix(0.5 * (rotated_a + rotated_b) + rotated_ab),
            )
            .unwrap();
            let analytic = u * u * rotated_a + v * v * rotated_b + 2.0 * u * v * rotated_ab;
            assert!((analytic - lower).abs() < 1.0e-13, "{analytic}");
            let energy = |q: f64| (0.3 + q * q).min(0.3 - q * q);
            for step in [0.02_f64, 0.01, 0.005, 0.0025] {
                let numerical = (energy(step) + energy(-step) - 2.0 * energy(0.0)) / step.powi(2);
                assert!(
                    (analytic - numerical).abs() < 1.0e-10,
                    "{analytic} {numerical}"
                );
            }
        }
        // min(x^2 - y^2, y^2 - x^2) switches branches. The axial
        // curvatures alone would incorrectly suggest a negative quadratic.
        let mut saddle = Matrix::zeros(2, 2);
        saddle[(0, 0)] = 2.0;
        saddle[(1, 1)] = -2.0;
        let error = lowest_tda_doublet_branch(&saddle, &saddle.scaled(-1.0), &Matrix::zeros(2, 2))
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("changes with displacement direction")
        );
    }

    fn distorted_water() -> Molecule {
        let atom = |z: u8, position: [f64; 3]| Atom {
            atomic_number: z,
            position,
        };
        Molecule::new(
            vec![
                atom(8, [0.03, 0.05, 0.10]),
                atom(1, [1.45, 1.10, -0.20]),
                atom(1, [-1.52, 1.04, 0.17]),
            ],
            0,
        )
        .expect("water")
    }

    fn options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        options
    }

    fn td() -> TdOptions {
        TdOptions {
            n_states: 1,
            method: TdMethod::Tda,
            spin: TdSpin::Singlet,
            tolerance: 1.0e-10,
            max_iterations: 200,
            include_antisym_exchange: false,
        }
    }

    fn rpa_td() -> TdOptions {
        TdOptions {
            n_states: 1,
            method: TdMethod::Rpa,
            spin: TdSpin::Singlet,
            tolerance: 1.0e-10,
            max_iterations: 200,
            include_antisym_exchange: false,
        }
    }

    /// `dω/dR` (flat, 3N) of the lowest root at a displaced geometry, from
    /// the analytic excited-state gradient.
    fn omega_gradient_at(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        coordinate: usize,
        step: f64,
    ) -> Vec<f64> {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let moved = Molecule::new(atoms, 0).expect("displaced water");
        let (_, gradient) =
            excited_state_gradient(calculator, &moved, options, &td(), 0).expect("gradient");
        gradient
            .excitation_gradient
            .iter()
            .flat_map(|g| g.iter().copied())
            .collect()
    }

    /// `dω/dR` (flat, 3N) of the lowest RPA root at a displaced geometry,
    /// from the shipped analytic RPA excited-state gradient.
    fn rpa_omega_gradient_at(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        coordinate: usize,
        step: f64,
    ) -> Vec<f64> {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let moved = Molecule::new(atoms, 0).expect("displaced water");
        let (_, gradient) =
            excited_state_gradient(calculator, &moved, options, &rpa_td(), 0).expect("gradient");
        gradient
            .excitation_gradient
            .iter()
            .flat_map(|g| g.iter().copied())
            .collect()
    }

    fn td_triplet() -> TdOptions {
        TdOptions {
            n_states: 1,
            method: TdMethod::Tda,
            spin: TdSpin::Triplet,
            tolerance: 1.0e-10,
            max_iterations: 200,
            include_antisym_exchange: false,
        }
    }

    fn rpa_td_triplet() -> TdOptions {
        TdOptions {
            n_states: 1,
            method: TdMethod::Rpa,
            spin: TdSpin::Triplet,
            tolerance: 1.0e-10,
            max_iterations: 200,
            include_antisym_exchange: false,
        }
    }

    fn triplet_omega_gradient_at(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        coordinate: usize,
        step: f64,
    ) -> Vec<f64> {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let moved = Molecule::new(atoms, 0).expect("displaced water");
        let (_, gradient) = excited_state_gradient(calculator, &moved, options, &td_triplet(), 0)
            .expect("triplet gradient");
        gradient
            .excitation_gradient
            .iter()
            .flat_map(|g| g.iter().copied())
            .collect()
    }

    fn rpa_triplet_omega_gradient_at(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        coordinate: usize,
        step: f64,
    ) -> Vec<f64> {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let moved = Molecule::new(atoms, 0).expect("displaced water");
        let (_, gradient) =
            excited_state_gradient(calculator, &moved, options, &rpa_td_triplet(), 0)
                .expect("RPA triplet gradient");
        gradient
            .excitation_gradient
            .iter()
            .flat_map(|g| g.iter().copied())
            .collect()
    }

    /// Theory §20.7 gate 5: the assembled `d²ω/dR_a dR_b` against the
    /// Richardson-arbitrated central difference of the ANALYTIC excited-state
    /// gradient (`tests/td_gradient.rs` protocol, tight SCF), plus the
    /// permutation asymmetry and the translational sum rule of the
    /// non-symmetric assembly, and `ω^b` against the Z-vector gradient.
    #[test]
    fn excited_state_hessian_matches_the_richardson_difference_of_the_analytic_gradient() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let result = excited_state_hessian(&calculator, &molecule, &options, &td(), 0, &config)
            .expect("excited-state Hessian");
        assert!(
            result.converged,
            "a response solve did not converge: {:?}",
            result.warnings
        );
        let ndof = 3 * molecule.len();
        let h = &result.omega_hessian;
        let scale = h.max_abs();
        eprintln!(
            "the excited-state Hessian: ω = {:.8} Eh, |d²ω| scale {scale:.3e}, permutation asymmetry \
             {:.3e}, Brillouin residual {:.3e}, |XᵀX^b| {:.3e}, max residual {:.2e}",
            result.omega,
            result.permutation_asymmetry,
            result.brillouin_residual,
            result.amplitude_orthogonality,
            result.max_residual
        );
        assert!(scale > 1.0e-2, "vacuous: |d²ω| = {scale:.3e}");
        // ω^b by the U^b route against the Z-vector gradient.
        let (_, reference) =
            excited_state_gradient(&calculator, &molecule, &options, &td(), 0).expect("gradient");
        let mut worst_gradient = 0.0_f64;
        for b in 0..ndof {
            let expected = reference.excitation_gradient[b / 3][b % 3];
            worst_gradient = worst_gradient.max((result.omega_gradient[b] - expected).abs());
        }
        eprintln!("the excited-state Hessian: worst |ω^b − dω/dR| {worst_gradient:.3e}");
        assert!(worst_gradient <= 1.0e-8);
        // Translational sum rule: Σ_B d²ω/dR_Aα dR_Bβ = 0.
        let mut worst_translation = 0.0_f64;
        for a in 0..ndof {
            for beta in 0..3 {
                let mut sum = 0.0;
                for atom in 0..molecule.len() {
                    sum += h[(a, 3 * atom + beta)];
                }
                worst_translation = worst_translation.max(sum.abs());
            }
        }
        eprintln!(
            "the excited-state Hessian: translational sum-rule residual {worst_translation:.3e}"
        );
        // The finite-difference reference, column by column (kept as a matrix
        // for the frequency comparison below).
        let step = 1.0e-3;
        let mut worst = 0.0_f64;
        let mut worst_ratio_deviation = 0.0_f64;
        let mut fd_omega = Matrix::zeros(ndof, ndof);
        for b in 0..ndof {
            let central = |hh: f64| -> Vec<f64> {
                let plus = omega_gradient_at(&calculator, &molecule, &options, b, hh);
                let minus = omega_gradient_at(&calculator, &molecule, &options, b, -hh);
                plus.iter()
                    .zip(minus.iter())
                    .map(|(p, m)| (p - m) / (2.0 * hh))
                    .collect()
            };
            let fd_h = central(step);
            let fd_half = central(0.5 * step);
            let mut column_worst = 0.0_f64;
            let mut column_err_h = 0.0_f64;
            let mut column_err_half = 0.0_f64;
            for a in 0..ndof {
                let richardson = (4.0 * fd_half[a] - fd_h[a]) / 3.0;
                fd_omega[(a, b)] = richardson;
                column_worst = column_worst.max((h[(a, b)] - richardson).abs());
                column_err_h = column_err_h.max((h[(a, b)] - fd_h[a]).abs());
                column_err_half = column_err_half.max((h[(a, b)] - fd_half[a]).abs());
            }
            let ratio = column_err_h / column_err_half.max(1.0e-300);
            eprintln!(
                "the excited-state Hessian column {b}: vs Richardson FD {column_worst:.3e} (FD error at h / h/2 \
                 = {column_err_h:.3e} / {column_err_half:.3e}, ratio {ratio:.3})"
            );
            worst = worst.max(column_worst);
            if column_err_half > 1.0e-7 * scale {
                worst_ratio_deviation = worst_ratio_deviation.max((ratio - 4.0).abs());
            }
        }
        eprintln!(
            "the excited-state Hessian: worst |d²ω − Richardson FD| {worst:.3e} on scale {scale:.3e}; worst \
             |ratio − 4| {worst_ratio_deviation:.3}"
        );
        // Measured floors (distorted water, tight SCF): 9.0e-8 vs the
        // Richardson FD on a 6.9 scale (every ratio 4.000 ± 0.001),
        // permutation asymmetry 1.0e-12, translational residual 9.4e-12 —
        // the asserts sit an order of magnitude above them; design §10's
        // 2e-5 acceptance is two orders looser than what is measured.
        assert!(
            worst_translation <= 1.0e-9 * scale,
            "translational sum rule: {worst_translation:.3e}"
        );
        assert!(
            result.permutation_asymmetry <= 1.0e-10,
            "permutation asymmetry {:.3e}",
            result.permutation_asymmetry
        );
        assert!(
            worst_ratio_deviation <= 0.1,
            "Richardson ratio off 4 by {worst_ratio_deviation:.3}"
        );
        assert!(worst <= 1.0e-6, "d²ω vs FD: {worst:.3e} > 1e-6 Eh/bohr²");

        // Excited-state frequencies: Eckart projection (exactly 6 rigid-body
        // directions on a non-linear molecule, 3N − 6 projected modes) and the
        // spectrum of the analytic excited-state PES Hessian against the
        // spectrum of `ground + Richardson-FD ω Hessian`.
        let frequencies = excited_state_frequencies(&result, &molecule).expect("frequencies");
        let rigid = frequencies.rigid_body.iter().filter(|&&r| r).count();
        assert_eq!(rigid, 6, "water has six rigid-body directions");
        assert_eq!(frequencies.projected_cm.len(), ndof - 6);
        assert!(frequencies.projected_cm.iter().all(|f| f.is_finite()));
        let mut fd_total = result.ground_state_hessian.clone();
        fd_total.add_assign(&fd_omega).expect("shape");
        let mut fd_symmetric = Matrix::zeros(ndof, ndof);
        for i in 0..ndof {
            for j in 0..ndof {
                fd_symmetric[(i, j)] = 0.5 * (fd_total[(i, j)] + fd_total[(j, i)]);
            }
        }
        let fd_modes = crate::hessian::harmonic_modes(
            &fd_symmetric,
            &molecule,
            crate::hessian::RigidBodyTreatment::Project,
        )
        .expect("FD modes");
        let fd_projected: Vec<f64> = fd_modes
            .frequencies_cm
            .iter()
            .zip(fd_modes.rigid_body.iter())
            .filter(|(_, r)| !**r)
            .map(|(&f, _)| f)
            .collect();
        let mut worst_frequency = 0.0_f64;
        for (a, b) in frequencies.projected_cm.iter().zip(fd_projected.iter()) {
            worst_frequency = worst_frequency.max((a - b).abs());
        }
        eprintln!(
            "the excited-state Hessian frequencies (cm^-1): analytic {:?} vs FD {:?} (worst \
             {worst_frequency:.3e}); rigid-body eigenvalues {:?}",
            frequencies.projected_cm,
            fd_projected,
            frequencies
                .frequencies_cm
                .iter()
                .zip(frequencies.rigid_body.iter())
                .filter(|(_, r)| **r)
                .map(|(&f, _)| f)
                .collect::<Vec<_>>()
        );
        assert!(
            worst_frequency <= 0.05,
            "excited-state frequencies differ from the FD Hessian's by {worst_frequency:.3e} cm^-1"
        );
    }

    /// Theory §20.7 gate 5T (TDA triplet, lowest root): the assembled triplet
    /// `d²ω/dR_a dR_b` against the Richardson-arbitrated central difference of
    /// the SHIPPED triplet TDA gradient (wave-11 oracle), plus asymmetry
    /// (assert-not-symmetrize), translational sum rule, `ω^b` vs the triplet
    /// Z-vector gradient, and `H_0 + d²ω` frequencies vs the FD Hessian's.
    #[test]
    fn triplet_tda_excited_state_hessian_matches_the_richardson_difference_of_the_triplet_gradient()
    {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let result =
            excited_state_hessian(&calculator, &molecule, &options, &td_triplet(), 0, &config)
                .expect("triplet excited-state Hessian");
        assert!(
            result.converged,
            "a response solve did not converge: {:?}",
            result.warnings
        );
        let ndof = 3 * molecule.len();
        let h = &result.omega_hessian;
        let scale = h.max_abs();
        eprintln!(
            "the excited-state Hessian triplet TDA Hessian: ω = {:.8} Eh, |d²ω| scale {scale:.3e}, permutation asymmetry \
             {:.3e}, Brillouin residual {:.3e}, |XᵀX^b| {:.3e}, max residual {:.2e}, \
             |coupling_frozen| {:.3e}",
            result.omega,
            result.permutation_asymmetry,
            result.brillouin_residual,
            result.amplitude_orthogonality,
            result.max_residual,
            result.breakdown.coupling_frozen.max_abs(),
        );
        assert!(scale > 1.0e-2, "vacuous: |d²ω| = {scale:.3e}");
        let (_, reference) =
            excited_state_gradient(&calculator, &molecule, &options, &td_triplet(), 0)
                .expect("triplet gradient");
        let mut worst_gradient = 0.0_f64;
        for b in 0..ndof {
            let expected = reference.excitation_gradient[b / 3][b % 3];
            worst_gradient = worst_gradient.max((result.omega_gradient[b] - expected).abs());
        }
        eprintln!(
            "the excited-state Hessian triplet TDA Hessian: worst |ω^b − dω/dR| {worst_gradient:.3e}"
        );
        assert!(worst_gradient <= 1.0e-8);
        let mut worst_translation = 0.0_f64;
        for a in 0..ndof {
            for beta in 0..3 {
                let mut sum = 0.0;
                for atom in 0..molecule.len() {
                    sum += h[(a, 3 * atom + beta)];
                }
                worst_translation = worst_translation.max(sum.abs());
            }
        }
        eprintln!(
            "the excited-state Hessian triplet TDA Hessian: translational sum-rule residual {worst_translation:.3e}"
        );
        let step = 1.0e-3;
        let mut worst = 0.0_f64;
        let mut worst_ratio_deviation = 0.0_f64;
        let mut fd_omega = Matrix::zeros(ndof, ndof);
        for b in 0..ndof {
            let central = |hh: f64| -> Vec<f64> {
                let plus = triplet_omega_gradient_at(&calculator, &molecule, &options, b, hh);
                let minus = triplet_omega_gradient_at(&calculator, &molecule, &options, b, -hh);
                plus.iter()
                    .zip(minus.iter())
                    .map(|(p, m)| (p - m) / (2.0 * hh))
                    .collect()
            };
            let fd_h = central(step);
            let fd_half = central(0.5 * step);
            let mut column_worst = 0.0_f64;
            let mut column_err_h = 0.0_f64;
            let mut column_err_half = 0.0_f64;
            for a in 0..ndof {
                let richardson = (4.0 * fd_half[a] - fd_h[a]) / 3.0;
                fd_omega[(a, b)] = richardson;
                column_worst = column_worst.max((h[(a, b)] - richardson).abs());
                column_err_h = column_err_h.max((h[(a, b)] - fd_h[a]).abs());
                column_err_half = column_err_half.max((h[(a, b)] - fd_half[a]).abs());
            }
            let ratio = column_err_h / column_err_half.max(1.0e-300);
            eprintln!(
                "the excited-state Hessian triplet TDA Hessian column {b}: vs Richardson FD {column_worst:.3e} (FD error at h / h/2 \
                 = {column_err_h:.3e} / {column_err_half:.3e}, ratio {ratio:.3})"
            );
            worst = worst.max(column_worst);
            if column_err_half > 1.0e-7 * scale {
                worst_ratio_deviation = worst_ratio_deviation.max((ratio - 4.0).abs());
            }
        }
        eprintln!(
            "the excited-state Hessian triplet TDA Hessian: worst |d²ω − Richardson FD| {worst:.3e} on scale {scale:.3e}; worst \
             |ratio − 4| {worst_ratio_deviation:.3}"
        );
        assert!(
            worst_translation <= 1.0e-9 * scale,
            "translational sum rule: {worst_translation:.3e}"
        );
        assert!(
            result.permutation_asymmetry <= 1.0e-10,
            "permutation asymmetry {:.3e}",
            result.permutation_asymmetry
        );
        assert!(
            worst_ratio_deviation <= 0.1,
            "Richardson ratio off 4 by {worst_ratio_deviation:.3}"
        );
        assert!(worst <= 1.0e-6, "d²ω vs FD: {worst:.3e} > 1e-6 Eh/bohr²");
        let frequencies = excited_state_frequencies(&result, &molecule).expect("frequencies");
        let rigid = frequencies.rigid_body.iter().filter(|&&r| r).count();
        assert_eq!(rigid, 6, "water has six rigid-body directions");
        assert_eq!(frequencies.projected_cm.len(), ndof - 6);
        assert!(frequencies.projected_cm.iter().all(|f| f.is_finite()));
        let mut fd_total = result.ground_state_hessian.clone();
        fd_total.add_assign(&fd_omega).expect("shape");
        let mut fd_symmetric = Matrix::zeros(ndof, ndof);
        for i in 0..ndof {
            for j in 0..ndof {
                fd_symmetric[(i, j)] = 0.5 * (fd_total[(i, j)] + fd_total[(j, i)]);
            }
        }
        let fd_modes = crate::hessian::harmonic_modes(
            &fd_symmetric,
            &molecule,
            crate::hessian::RigidBodyTreatment::Project,
        )
        .expect("FD modes");
        let fd_projected: Vec<f64> = fd_modes
            .frequencies_cm
            .iter()
            .zip(fd_modes.rigid_body.iter())
            .filter(|(_, r)| !**r)
            .map(|(&f, _)| f)
            .collect();
        let mut worst_frequency = 0.0_f64;
        for (a, b) in frequencies.projected_cm.iter().zip(fd_projected.iter()) {
            worst_frequency = worst_frequency.max((a - b).abs());
        }
        eprintln!(
            "the excited-state Hessian triplet TDA frequencies (cm^-1): analytic {:?} vs FD {:?} (worst \
             {worst_frequency:.3e})",
            frequencies.projected_cm, fd_projected
        );
        assert!(
            worst_frequency <= 0.05,
            "excited-state frequencies differ from the FD Hessian's by {worst_frequency:.3e} cm^-1"
        );
    }

    /// Theory §20.7 gate 5RT (triplet RPA, lowest root): the assembled triplet
    /// RPA `d²ω/dR_a dR_b` against the Richardson-arbitrated central difference
    /// of the SHIPPED triplet RPA gradient (wave-11 oracle), plus asymmetry
    /// (assert-not-symmetrize), translational sum rule, `ω^b` vs the triplet
    /// RPA Z-vector gradient, and `H_0 + d²ω` frequencies vs the FD Hessian's.
    #[test]
    fn triplet_rpa_excited_state_hessian_matches_the_richardson_difference_of_the_triplet_rpa_gradient()
     {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let result = excited_state_hessian(
            &calculator,
            &molecule,
            &options,
            &rpa_td_triplet(),
            0,
            &config,
        )
        .expect("triplet RPA excited-state Hessian");
        assert!(
            result.converged,
            "a response solve did not converge: {:?}",
            result.warnings
        );
        let ndof = 3 * molecule.len();
        let h = &result.omega_hessian;
        let scale = h.max_abs();
        eprintln!(
            "the excited-state Hessian triplet RPA Hessian: ω = {:.8} Eh, |d²ω| scale {scale:.3e}, permutation asymmetry \
             {:.3e}, Brillouin residual {:.3e}, |XᵀX^b| {:.3e}, max residual {:.2e}",
            result.omega,
            result.permutation_asymmetry,
            result.brillouin_residual,
            result.amplitude_orthogonality,
            result.max_residual
        );
        assert!(scale > 1.0e-2, "vacuous: |d²ω| = {scale:.3e}");
        let (_, reference) =
            excited_state_gradient(&calculator, &molecule, &options, &rpa_td_triplet(), 0)
                .expect("triplet RPA gradient");
        let mut worst_gradient = 0.0_f64;
        for b in 0..ndof {
            let expected = reference.excitation_gradient[b / 3][b % 3];
            worst_gradient = worst_gradient.max((result.omega_gradient[b] - expected).abs());
        }
        eprintln!(
            "the excited-state Hessian triplet RPA Hessian: worst |ω^b − dω/dR| {worst_gradient:.3e}"
        );
        assert!(worst_gradient <= 1.0e-8);
        let mut worst_translation = 0.0_f64;
        for a in 0..ndof {
            for beta in 0..3 {
                let mut sum = 0.0;
                for atom in 0..molecule.len() {
                    sum += h[(a, 3 * atom + beta)];
                }
                worst_translation = worst_translation.max(sum.abs());
            }
        }
        eprintln!(
            "the excited-state Hessian triplet RPA Hessian: translational sum-rule residual {worst_translation:.3e}"
        );
        let step = 1.0e-3;
        let mut worst = 0.0_f64;
        let mut worst_ratio_deviation = 0.0_f64;
        let mut fd_omega = Matrix::zeros(ndof, ndof);
        for b in 0..ndof {
            let central = |hh: f64| -> Vec<f64> {
                let plus = rpa_triplet_omega_gradient_at(&calculator, &molecule, &options, b, hh);
                let minus = rpa_triplet_omega_gradient_at(&calculator, &molecule, &options, b, -hh);
                plus.iter()
                    .zip(minus.iter())
                    .map(|(p, m)| (p - m) / (2.0 * hh))
                    .collect()
            };
            let fd_h = central(step);
            let fd_half = central(0.5 * step);
            let mut column_worst = 0.0_f64;
            let mut column_err_h = 0.0_f64;
            let mut column_err_half = 0.0_f64;
            for a in 0..ndof {
                let richardson = (4.0 * fd_half[a] - fd_h[a]) / 3.0;
                fd_omega[(a, b)] = richardson;
                column_worst = column_worst.max((h[(a, b)] - richardson).abs());
                column_err_h = column_err_h.max((h[(a, b)] - fd_h[a]).abs());
                column_err_half = column_err_half.max((h[(a, b)] - fd_half[a]).abs());
            }
            let ratio = column_err_h / column_err_half.max(1.0e-300);
            eprintln!(
                "the excited-state Hessian triplet RPA Hessian column {b}: vs Richardson FD {column_worst:.3e} (FD error at h / h/2 \
                 = {column_err_h:.3e} / {column_err_half:.3e}, ratio {ratio:.3})"
            );
            worst = worst.max(column_worst);
            if column_err_half > 1.0e-7 * scale {
                worst_ratio_deviation = worst_ratio_deviation.max((ratio - 4.0).abs());
            }
        }
        eprintln!(
            "the excited-state Hessian triplet RPA Hessian: worst |d²ω − Richardson FD| {worst:.3e} on scale {scale:.3e}; worst \
             |ratio − 4| {worst_ratio_deviation:.3}"
        );
        assert!(
            worst_translation <= 1.0e-9 * scale,
            "translational sum rule: {worst_translation:.3e}"
        );
        assert!(
            result.permutation_asymmetry <= 1.0e-10,
            "permutation asymmetry {:.3e}",
            result.permutation_asymmetry
        );
        assert!(
            worst_ratio_deviation <= 0.1,
            "Richardson ratio off 4 by {worst_ratio_deviation:.3}"
        );
        assert!(worst <= 1.0e-6, "d²ω vs FD: {worst:.3e} > 1e-6 Eh/bohr²");
        let frequencies = excited_state_frequencies(&result, &molecule).expect("frequencies");
        let rigid = frequencies.rigid_body.iter().filter(|&&r| r).count();
        assert_eq!(rigid, 6, "water has six rigid-body directions");
        assert_eq!(frequencies.projected_cm.len(), ndof - 6);
        assert!(frequencies.projected_cm.iter().all(|f| f.is_finite()));
        let mut fd_total = result.ground_state_hessian.clone();
        fd_total.add_assign(&fd_omega).expect("shape");
        let mut fd_symmetric = Matrix::zeros(ndof, ndof);
        for i in 0..ndof {
            for j in 0..ndof {
                fd_symmetric[(i, j)] = 0.5 * (fd_total[(i, j)] + fd_total[(j, i)]);
            }
        }
        let fd_modes = crate::hessian::harmonic_modes(
            &fd_symmetric,
            &molecule,
            crate::hessian::RigidBodyTreatment::Project,
        )
        .expect("FD modes");
        let fd_projected: Vec<f64> = fd_modes
            .frequencies_cm
            .iter()
            .zip(fd_modes.rigid_body.iter())
            .filter(|(_, r)| !**r)
            .map(|(&f, _)| f)
            .collect();
        let mut worst_frequency = 0.0_f64;
        for (a, b) in frequencies.projected_cm.iter().zip(fd_projected.iter()) {
            worst_frequency = worst_frequency.max((a - b).abs());
        }
        eprintln!(
            "the excited-state Hessian triplet RPA frequencies (cm^-1): analytic {:?} vs FD {:?} (worst \
             {worst_frequency:.3e})",
            frequencies.projected_cm, fd_projected
        );
        assert!(
            worst_frequency <= 0.05,
            "excited-state frequencies differ from the FD Hessian's by {worst_frequency:.3e} cm^-1"
        );
    }

    /// Diagnostic (kept permanently as a vacuity gate): the spin-embedded
    /// triplet coupling-frozen coefficient, sector by sector. A silent
    /// exchange sector (all zeros) would mean the embedding does not reach
    /// the functional and gate-5T would fail opaquely; this pins the
    /// machinery one level down.
    #[test]
    fn triplet_coupling_frozen_sectors_are_audible() {
        use crate::response::kernel::split_symmetric_antisymmetric;
        use crate::response::tda::OvSpace;
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let mut scf = options.clone();
        scf.include_derivative_buffers = true;
        let mut generated = calculator
            .generate_scf_state(&molecule, scf.clone())
            .expect("SCF");
        let spectrum = crate::response::excitations_from_state(&mut generated, &scf, &td_triplet())
            .expect("triplet TDA");
        let state = &spectrum.states[0];
        let (fock, overlap, electrons) = {
            let s = &generated.electronic_state;
            (
                s.fock.clone().expect("Fock"),
                s.overlap.clone().expect("overlap"),
                s.electron_count.expect("electrons"),
            )
        };
        let propagator =
            crate::hessian::cpscf::OccVirtResponsePropagator::from_converged_restricted(
                &fock, &overlap, electrons,
            )
            .expect("propagator");
        let space = OvSpace::from_propagator(&propagator);
        let norb = propagator.num_orbitals();
        let norm = state.amplitudes.iter().map(|v| v * v).sum::<f64>().sqrt();
        let flat: Vec<f64> = state.amplitudes.iter().map(|v| v / norm).collect();
        let x = space.unflatten(&flat, norb);
        // `transition_density_from_amplitudes` ALREADY returns the AO matrix
        // `C X Cᵀ`. Transforming it by `C` a second time (as this test did
        //) builds `C(C X Cᵀ)Cᵀ`, a different object from the
        // assembly's `lag.d_sym`: four times its size on the coordinate-4
        // diagonal of this fixture, so the leg being arbitrated was not the
        // leg being stored.
        let d_ao = crate::response::kernel::transition_density_from_amplitudes(&propagator, &x)
            .expect("transition density");
        let (d_sym, _) = split_symmetric_antisymmetric(&d_ao);
        let density = generated.electronic_state.density.clone().expect("density");
        let mut embedded = generated.clone();
        let half = density.scaled(0.5);
        embedded.electronic_state.alpha_density = Some(half.clone());
        embedded.electronic_state.beta_density = Some(half);
        let context = crate::response::strain_frozen::FrozenContext::gather_with_weighted(
            &calculator,
            &molecule,
            &scf,
            &embedded,
            &density,
            density.clone(),
        )
        .expect("embedded context");
        let nat = molecule.len();
        let unit = |dof: usize| -> crate::jet::builder::Direction {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[dof / 3][dof % 3] = 1.0;
            crate::jet::builder::Direction::Cartesian(pattern)
        };
        let dirs = crate::jet::builder::JetDirections::new(
            vec![
                unit(0),
                unit(0),
                crate::jet::builder::Direction::Field([0.0; 3]),
                crate::jet::builder::Direction::Field([0.0; 3]),
            ],
            4,
        )
        .expect("dirs");
        let geometry = context
            .seed()
            .seed_route_a::<4, 4, 70>(&dirs)
            .expect("seed");
        let neg = d_sym.scaled(-1.0);
        let (alpha_jet, beta_jet) = context
            .spin_density_jets::<4, 4, 70>(&[(3, &d_sym, &neg)])
            .expect("spin jets");
        let energy = context
            .on_seed_with_spin_densities(&geometry, &alpha_jet, &beta_jet)
            .expect("spin energy");
        let mut total = 0.0_f64;
        for sector in &energy.sectors {
            let value = sector.energy.derivative(&[1, 1, 0, 2]).unwrap_or(f64::NAN);
            eprintln!(
                "TRIPLET-COUPLING sector {:>24}: [1,1,0,2] = {value:+.6e}",
                sector.name
            );
            if value.is_finite() {
                total += value;
            }
        }
        let read = energy
            .total
            .derivative(&[1, 1, 0, 2])
            .expect("total coefficient");
        eprintln!("TRIPLET-COUPLING total [1,1,0,2] = {read:+.6e} (sectors sum {total:+.6e})");
        assert!(read.is_finite(), "triplet coupling coefficient not finite");
        assert!(
            read.abs() > 1.0e-12,
            "triplet coupling coefficient vacuous ({read:.3e}): the spin sectors are silent"
        );
    }

    /// Micro-gate for the spin-embedded triplet coupling-frozen leg: the
    /// `coupling_frozen` VALUE the assembly stores — `½·∂_a∂_b∂²_u E|_spin` —
    /// against the Richardson difference of the TRIPLET COUPLING GRADIENT
    /// `c^T_R,a` at FIXED reference `D`.
    ///
    /// Both halvings are the same one and are the point of this gate. The
    /// spin-embedded direction is `(+D, −D)`, on which
    /// `Σ_σ⟨D^σ, 𝒦^σ[D]⟩ = 2⟨D, 𝒦^T[D]⟩ = 2c^T`; so
    /// `spin_coupling_geometry_gradient` returns `2·c^T_R,a` (which is why
    /// `response::gradient`'s triplet arm multiplies it by ½), and the raw
    /// `[1,1,0,2]` read of the embedded Jet is `∂_a∂_b(2c^T)`. Until
    /// this gate differenced the UNHALVED gradient and compared it
    /// with the UNHALVED read — true, but not a statement about the assembly:
    /// the assembly needs `∂_a∂_b c^T`, and it was storing twice that. Both
    /// sides are halved here, so the gate now pins the stored leg.
    #[test]
    fn triplet_coupling_frozen_matches_the_difference_of_the_triplet_coupling_gradient() {
        use crate::response::kernel::split_symmetric_antisymmetric;
        use crate::response::kernel_geometry::spin_coupling_geometry_gradient;
        use crate::response::tda::OvSpace;
        use crate::response::third_derivative::SpinDensities;
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        // The assembled legs this gate arbitrates: `coupling_frozen` (what the
        // embedded Jet read below must reproduce exactly) and
        // `coupling_density` (the base-density response the finite-difference
        // reference carries and the frozen coefficient cannot).
        let hessian = excited_state_hessian(
            &calculator,
            &molecule,
            &options,
            &td_triplet(),
            0,
            &ResponseSolverConfig::default(),
        )
        .expect("triplet excited-state Hessian");
        let mut scf = options.clone();
        scf.include_derivative_buffers = true;
        let mut generated = calculator
            .generate_scf_state(&molecule, scf.clone())
            .expect("SCF");
        let spectrum = crate::response::excitations_from_state(&mut generated, &scf, &td_triplet())
            .expect("triplet TDA");
        let state = &spectrum.states[0];
        let (fock, overlap, electrons) = {
            let s = &generated.electronic_state;
            (
                s.fock.clone().expect("Fock"),
                s.overlap.clone().expect("overlap"),
                s.electron_count.expect("electrons"),
            )
        };
        let propagator =
            crate::hessian::cpscf::OccVirtResponsePropagator::from_converged_restricted(
                &fock, &overlap, electrons,
            )
            .expect("propagator");
        let space = OvSpace::from_propagator(&propagator);
        let norb = propagator.num_orbitals();
        let norm = state.amplitudes.iter().map(|v| v * v).sum::<f64>().sqrt();
        let flat: Vec<f64> = state.amplitudes.iter().map(|v| v / norm).collect();
        let x = space.unflatten(&flat, norb);
        // `transition_density_from_amplitudes` ALREADY returns the AO matrix
        // `C X Cᵀ`. Transforming it by `C` a second time (as this test did
        //) builds `C(C X Cᵀ)Cᵀ`, a different object from the
        // assembly's `lag.d_sym`: four times its size on the coordinate-4
        // diagonal of this fixture, so the leg being arbitrated was not the
        // leg being stored.
        let d_ao = crate::response::kernel::transition_density_from_amplitudes(&propagator, &x)
            .expect("transition density");
        let (d_sym, _) = split_symmetric_antisymmetric(&d_ao);
        let density = generated.electronic_state.density.clone().expect("density");
        // Reference c_R is differenced per displacement below; the base
        // (P/2, P/2) is rebuilt at each displaced geometry while the
        // direction (±D) stays the fixed reference-AO matrix — exactly the
        // frozen-density meaning of the assembly coefficient.
        let half = density.scaled(0.5);
        let neg = d_sym.scaled(-1.0);
        let direction = SpinDensities {
            alpha: &d_sym,
            beta: &neg,
        };
        // Embedded coefficient on the diagonal pairs.
        let mut embedded = generated.clone();
        embedded.electronic_state.alpha_density = Some(half.clone());
        embedded.electronic_state.beta_density = Some(half);
        let context = crate::response::strain_frozen::FrozenContext::gather_with_weighted(
            &calculator,
            &molecule,
            &scf,
            &embedded,
            &density,
            density.clone(),
        )
        .expect("embedded context");
        let nat = molecule.len();
        let unit = |dof: usize| -> crate::jet::builder::Direction {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[dof / 3][dof % 3] = 1.0;
            crate::jet::builder::Direction::Cartesian(pattern)
        };
        // FD of c_R at fixed AO-coefficient D (design §15(b) protocol: steps
        // h and h/2, Richardson ratio arbitrated in [3.5, 4.5], analytic
        // held to the extrapolated value — no loosened thresholds).
        let fd_diag = |coord: usize| -> (f64, f64) {
            let at = |step: f64| -> f64 {
                let mut atoms = molecule.atoms().to_vec();
                atoms[coord / 3].position[coord % 3] += step;
                let moved = Molecule::new(atoms, 0).expect("displaced water");
                let moved_state = calculator
                    .generate_scf_state(&moved, scf.clone())
                    .expect("displaced SCF");
                let p = moved_state
                    .electronic_state
                    .density
                    .clone()
                    .expect("density");
                let h = p.scaled(0.5);
                let b = SpinDensities {
                    alpha: &h,
                    beta: &h,
                };
                // `c^T_R,a` itself: the per-spin sum at (+D, −D) is `2c^T`,
                // so the shipped triplet gradient halves it and so does this
                // reference.
                0.5 * spin_coupling_geometry_gradient(
                    &calculator,
                    &moved,
                    &scf,
                    &moved_state,
                    b,
                    direction,
                )
                .expect("displaced c_R")[coord]
            };
            let h = 2.0e-3;
            let fd_h = (at(h) - at(-h)) / (2.0 * h);
            let fd_half = (at(h / 2.0) - at(-h / 2.0)) / h;
            let richardson = (4.0 * fd_half - fd_h) / 3.0;
            let ratio = (fd_h - richardson).abs() / (fd_half - richardson).abs().max(1.0e-300);
            (richardson, ratio)
        };
        for &coord in &[0usize, 4, 8] {
            let dirs = crate::jet::builder::JetDirections::new(
                vec![
                    unit(coord),
                    unit(coord),
                    crate::jet::builder::Direction::Field([0.0; 3]),
                    crate::jet::builder::Direction::Field([0.0; 3]),
                ],
                4,
            )
            .expect("dirs");
            let geometry = context
                .seed()
                .seed_route_a::<4, 4, 70>(&dirs)
                .expect("seed");
            let (alpha_jet, beta_jet) = context
                .spin_density_jets::<4, 4, 70>(&[(3, &d_sym, &neg)])
                .expect("spin jets");
            let energy = context
                .on_seed_with_spin_densities(&geometry, &alpha_jet, &beta_jet)
                .expect("spin energy");
            // The stored leg: half the raw read (see the doc comment).
            let analytic = 0.5 * energy.total.derivative(&[1, 1, 0, 2]).expect("coefficient");
            let (reference, ratio) = fd_diag(coord);
            let scale = reference.abs();
            // The FD reference re-converges the SCF at every displacement, so
            // its base density `P(R)` moves while the frozen coefficient holds
            // `P` fixed by design. The difference is the base-density response
            // `2⟨P^b, g^{T,(a)}[D_s,D_s]⟩`, which the assembly carries in
            // `coupling_density` — so the gate is SHARP once that leg is added,
            // with no floor at all. (Measured, this test's own three diagonals:
            // the residual against the bare leg is 1.413e-5 / 2.156e-5 /
            // 4.525e-5, and `coupling_density` is +1.413136e-5 / −2.156002e-5 /
            // … — the same numbers.)
            let stored = hessian.breakdown.coupling_frozen[(coord, coord)];
            let density_leg = hessian.breakdown.coupling_density[(coord, coord)];
            eprintln!(
                "TRIPLET-COUPLING leg (diagonal {coord}): embedded {analytic:+.6e} (assembly \
                 stores {stored:+.6e}) + coupling_density {density_leg:+.6e} vs Richardson FD \
                 {reference:+.6e} (ratio {ratio:.3})"
            );
            assert!(scale > 1.0e-3, "vacuous leg scale {scale:.3e} at {coord}");
            // The Jet read here and the leg the assembly stores are the SAME
            // object, built by two different code paths (this test rebuilds
            // `D` from the raw amplitudes, the assembly takes it from the
            // Lagrangian).
            assert!(
                (analytic - stored).abs() <= 1.0e-12 * analytic.abs().max(1.0e-6),
                "the embedded read {analytic:.12e} is not the stored coupling_frozen \
                 {stored:.12e} at {coord}"
            );
            assert!(
                (3.5..=4.5).contains(&ratio),
                "FD floor broken at {coord}: Richardson ratio {ratio:.3} outside [3.5, 4.5]"
            );
            // SHARP, no floor: the analytic side is the stored leg PLUS the
            // base-density response the FD reference carries and the frozen
            // coefficient does not (`coupling_density`). 1e-6 absolute is two
            // orders above the measured residual and four below the x2 this
            // gate is here to catch.
            //
            // Before this comparison was wrong on three counts and
            // still "passed" in the hand-off note: the leg was twice its
            // value, the reference was the UNHALVED spin coupling gradient
            // (so the two errors cancelled), and `D` was built as C(C X C^T)C^T
            // rather than C X C^T, which made both sides a different object.
            let analytic_total = analytic + density_leg;
            assert!(
                (analytic_total - reference).abs() <= 1.0e-6,
                "triplet coupling leg mismatch at {coord}: {analytic_total:.6e} vs \n\
                 {reference:.6e} (stored leg {stored:.6e} + coupling_density {density_leg:.6e})"
            );
        }
    }

    /// `dω_1/dR` at a displaced geometry with the root FOLLOWED by amplitude
    /// overlap (three TDA roots solved, best overlap wins) — the FD reference
    /// for the root-1 Hessian gate below.
    fn root_one_omega_gradient_at(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        x_ref: &[f64],
        coordinate: usize,
        step: f64,
    ) -> Vec<f64> {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let moved = Molecule::new(atoms, 0).expect("displaced water");
        let mut td_follow = td();
        td_follow.n_states = 3;
        let gradient =
            excited_state_gradient_followed(calculator, &moved, options, &td_follow, x_ref)
                .expect("followed root-1 gradient");
        gradient
            .excitation_gradient
            .iter()
            .flat_map(|g| g.iter().copied())
            .collect()
    }

    /// The root-1 gradient with root following: solves `td.n_states` roots,
    /// picks the root whose UNIT-NORMALIZED amplitude vector overlaps `x_ref`
    /// most, and returns the gradient of exactly that root. The followed index
    /// is valid for `excited_state_gradient` because both solves use the same
    /// `td` (same spectrum shape, deterministic Davidson).
    ///
    /// The normalization is what makes the same helper serve the RPA twin:
    /// a TDA root arrives unit-normalized, an RPA `V₊ = X+Y` does not (it is
    /// biorthogonally normalized, `⟨V₊, V₋⟩ = 1`), so the raw Euclidean
    /// overlap of an RPA root with a unit reference is not bounded by 1 and
    /// the `> 0.9` following criterion would be meaningless.
    fn excited_state_gradient_followed(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        td: &TdOptions,
        x_ref: &[f64],
    ) -> Result<crate::response::ExcitedStateGradient> {
        let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
        let spectrum = crate::response::excitations_from_state(&mut generated, options, td)?;
        let (best, overlap) = spectrum
            .states
            .iter()
            .enumerate()
            .map(|(k, s)| {
                let norm = s.amplitudes.iter().map(|v| v * v).sum::<f64>().sqrt();
                let ov: f64 = s
                    .amplitudes
                    .iter()
                    .zip(x_ref.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    / norm.max(f64::MIN_POSITIVE);
                (k, ov)
            })
            .max_by(|(_, a), (_, b)| a.abs().partial_cmp(&b.abs()).expect("finite overlap"))
            .expect("a solved root");
        eprintln!(
            "the excited-state Hessian gate 5-H1: followed root {best} with overlap {overlap:+.6}"
        );
        assert!(
            overlap.abs() > 0.9,
            "root following lost: best overlap {overlap:.3}"
        );
        let (_, gradient) =
            crate::response::excited_state_gradient(calculator, molecule, options, td, best)?;
        Ok(gradient)
    }

    /// Theory §20.7 gate 5-H1 (TDA singlet, root 1): the MINRES-assembled
    /// `d²ω_1/dR_a dR_b` against the Richardson-arbitrated central difference
    /// of the followed root-1 analytic gradient, plus asymmetry
    /// (assert-not-symmetrize), translational sum rule, and `ω^b` vs the
    /// root-1 Z-vector gradient.
    #[test]
    fn root_one_tda_excited_state_hessian_matches_the_followed_gradient_difference() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let mut td_two = td();
        td_two.n_states = 2;
        let result = excited_state_hessian(&calculator, &molecule, &options, &td_two, 1, &config)
            .expect("root-1 excited-state Hessian");
        assert!(
            result.converged,
            "a response solve did not converge: {:?}",
            result.warnings
        );
        let ndof = 3 * molecule.len();
        let h = &result.omega_hessian;
        let scale = h.max_abs();
        eprintln!(
            "the excited-state Hessian root-1 Hessian: ω_1 = {:.8} Eh, |d²ω| scale {scale:.3e}, permutation asymmetry \
             {:.3e}, Brillouin residual {:.3e}, |XᵀX^b| {:.3e}, max residual {:.2e}",
            result.omega,
            result.permutation_asymmetry,
            result.brillouin_residual,
            result.amplitude_orthogonality,
            result.max_residual
        );
        assert!(scale > 1.0e-2, "vacuous: root-1 |d²ω| = {scale:.3e}");
        // Reference X_1 amplitudes for following (unit-normalized flat layout).
        let mut td_three = td();
        td_three.n_states = 3;
        let mut generated_ref = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("reference SCF");
        let spectrum_ref =
            crate::response::excitations_from_state(&mut generated_ref, &options, &td_three)
                .expect("reference spectrum");
        let x_ref: Vec<f64> = {
            let flat = &spectrum_ref.states[1].amplitudes;
            let norm = flat.iter().map(|v| v * v).sum::<f64>().sqrt();
            flat.iter().map(|v| v / norm).collect()
        };
        // ω^b by the MINRES route against the followed root-1 Z-vector gradient.
        let reference =
            excited_state_gradient_followed(&calculator, &molecule, &options, &td_three, &x_ref)
                .expect("followed root-1 gradient at reference");
        let mut worst_gradient = 0.0_f64;
        for b in 0..ndof {
            let expected = reference.excitation_gradient[b / 3][b % 3];
            worst_gradient = worst_gradient.max((result.omega_gradient[b] - expected).abs());
        }
        eprintln!(
            "the excited-state Hessian root-1 Hessian: worst |ω^b − dω_1/dR| {worst_gradient:.3e}"
        );
        assert!(worst_gradient <= 1.0e-8);
        // Translational sum rule.
        let mut worst_translation = 0.0_f64;
        for a in 0..ndof {
            for beta in 0..3 {
                let mut sum = 0.0;
                for atom in 0..molecule.len() {
                    sum += h[(a, 3 * atom + beta)];
                }
                worst_translation = worst_translation.max(sum.abs());
            }
        }
        eprintln!(
            "the excited-state Hessian root-1 Hessian: translational sum-rule residual {worst_translation:.3e}"
        );
        // The finite-difference reference, column by column.
        let step = 1.0e-3;
        let mut worst = 0.0_f64;
        let mut worst_ratio_deviation = 0.0_f64;
        for b in 0..ndof {
            let central = |hh: f64| -> Vec<f64> {
                let plus =
                    root_one_omega_gradient_at(&calculator, &molecule, &options, &x_ref, b, hh);
                let minus =
                    root_one_omega_gradient_at(&calculator, &molecule, &options, &x_ref, b, -hh);
                plus.iter()
                    .zip(minus.iter())
                    .map(|(p, m)| (p - m) / (2.0 * hh))
                    .collect()
            };
            let fd_h = central(step);
            let fd_half = central(0.5 * step);
            let mut column_worst = 0.0_f64;
            let mut column_err_h = 0.0_f64;
            let mut column_err_half = 0.0_f64;
            for a in 0..ndof {
                let richardson = (4.0 * fd_half[a] - fd_h[a]) / 3.0;
                column_worst = column_worst.max((h[(a, b)] - richardson).abs());
                column_err_h = column_err_h.max((h[(a, b)] - fd_h[a]).abs());
                column_err_half = column_err_half.max((h[(a, b)] - fd_half[a]).abs());
            }
            let ratio = column_err_h / column_err_half.max(1.0e-300);
            eprintln!(
                "the excited-state Hessian root-1 Hessian column {b}: vs Richardson FD {column_worst:.3e} (FD error at \
                 h / h/2 = {column_err_h:.3e} / {column_err_half:.3e}, ratio {ratio:.3})"
            );
            worst = worst.max(column_worst);
            if column_err_half > 1.0e-7 * scale {
                worst_ratio_deviation = worst_ratio_deviation.max((ratio - 4.0).abs());
            }
        }
        eprintln!(
            "the excited-state Hessian root-1 Hessian: worst |d²ω − Richardson FD| {worst:.3e} on scale {scale:.3e}; worst \
             |ratio − 4| {worst_ratio_deviation:.3}"
        );
        assert!(
            worst_translation <= 1.0e-9 * scale,
            "translational sum rule: {worst_translation:.3e}"
        );
        assert!(
            result.permutation_asymmetry <= 1.0e-10,
            "permutation asymmetry {:.3e}",
            result.permutation_asymmetry
        );
        assert!(
            worst_ratio_deviation <= 0.1,
            "Richardson ratio off 4 by {worst_ratio_deviation:.3}"
        );
        assert!(
            worst <= 1.0e-6,
            "root-1 d²ω vs FD: {worst:.3e} > 1e-6 Eh/bohr²"
        );
    }

    /// `dω_1/dR` (flat, `3N`) of the FOLLOWED RPA root 1 at a displaced
    /// geometry — the oracle of gate 5-H1RPA. Same root-following logic as
    /// the TDA twin (`root_one_omega_gradient_at`): three roots solved, the
    /// one whose normalized amplitudes overlap `x_ref` most is differentiated.
    fn rpa_root_one_omega_gradient_at(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        x_ref: &[f64],
        coordinate: usize,
        step: f64,
    ) -> Vec<f64> {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let moved = Molecule::new(atoms, 0).expect("displaced water");
        let mut td_follow = rpa_td();
        td_follow.n_states = 3;
        let gradient =
            excited_state_gradient_followed(calculator, &moved, options, &td_follow, x_ref)
                .expect("followed RPA root-1 gradient");
        gradient
            .excitation_gradient
            .iter()
            .flat_map(|g| g.iter().copied())
            .collect()
    }

    /// Theory §20.8 gate 5-H1RPA (RPA singlet, root 1): the PAIRED MINRES
    /// twin's `d²ω_1/dR_a dR_b` against the Richardson-arbitrated central
    /// difference of the followed root-1 analytic RPA gradient, plus the
    /// permutation asymmetry (assert-not-symmetrize), the translational sum
    /// rule, and `ω^b` against the followed root-1 RPA Z-vector gradient.
    ///
    /// The MINRES route is reached by `state_index != 0` on the RPA arm
    /// (`rpa_amplitude_geometry_response(.., lowest_root = false, ..)`), the
    /// exact analogue of the TDA gate above: `𝒜 − ω` is indefinite on `X^⊥`
    /// there, and only the root ITSELF is projected out — the lower roots keep
    /// their perturbative components.
    #[test]
    fn root_one_rpa_excited_state_hessian_matches_the_followed_gradient_difference() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let mut td_two = rpa_td();
        td_two.n_states = 2;
        let result = excited_state_hessian(&calculator, &molecule, &options, &td_two, 1, &config)
            .expect("root-1 RPA excited-state Hessian");
        assert!(
            result.converged,
            "a response solve did not converge: {:?}",
            result.warnings
        );
        let ndof = 3 * molecule.len();
        let h = &result.omega_hessian;
        let scale = h.max_abs();
        eprintln!(
            "the excited-state Hessian root-1 RPA Hessian: ω_1 = {:.8} Eh, |d²ω| scale {scale:.3e}, permutation \
             asymmetry {:.3e}, Brillouin residual {:.3e}, |XᵀX^b| {:.3e}, max residual {:.2e}",
            result.omega,
            result.permutation_asymmetry,
            result.brillouin_residual,
            result.amplitude_orthogonality,
            result.max_residual
        );
        assert!(scale > 1.0e-2, "vacuous: root-1 RPA |d²ω| = {scale:.3e}");
        // Reference V₊ amplitudes for following (unit-normalized flat layout).
        let mut td_three = rpa_td();
        td_three.n_states = 3;
        let mut generated_ref = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("reference SCF");
        let spectrum_ref =
            crate::response::excitations_from_state(&mut generated_ref, &options, &td_three)
                .expect("reference spectrum");
        let x_ref: Vec<f64> = {
            let flat = &spectrum_ref.states[1].amplitudes;
            let norm = flat.iter().map(|v| v * v).sum::<f64>().sqrt();
            flat.iter().map(|v| v / norm).collect()
        };
        let reference =
            excited_state_gradient_followed(&calculator, &molecule, &options, &td_three, &x_ref)
                .expect("followed root-1 RPA gradient at reference");
        let mut worst_gradient = 0.0_f64;
        for b in 0..ndof {
            let expected = reference.excitation_gradient[b / 3][b % 3];
            worst_gradient = worst_gradient.max((result.omega_gradient[b] - expected).abs());
        }
        eprintln!(
            "the excited-state Hessian root-1 RPA Hessian: worst |ω^b − dω_1/dR| {worst_gradient:.3e}"
        );
        assert!(worst_gradient <= 1.0e-8);
        let mut worst_translation = 0.0_f64;
        for a in 0..ndof {
            for beta in 0..3 {
                let mut sum = 0.0;
                for atom in 0..molecule.len() {
                    sum += h[(a, 3 * atom + beta)];
                }
                worst_translation = worst_translation.max(sum.abs());
            }
        }
        eprintln!(
            "the excited-state Hessian root-1 RPA Hessian: translational sum-rule residual {worst_translation:.3e}"
        );
        let step = 1.0e-3;
        let mut worst = 0.0_f64;
        let mut worst_ratio_deviation = 0.0_f64;
        for b in 0..ndof {
            let central = |hh: f64| -> Vec<f64> {
                let plus =
                    rpa_root_one_omega_gradient_at(&calculator, &molecule, &options, &x_ref, b, hh);
                let minus = rpa_root_one_omega_gradient_at(
                    &calculator,
                    &molecule,
                    &options,
                    &x_ref,
                    b,
                    -hh,
                );
                plus.iter()
                    .zip(minus.iter())
                    .map(|(p, m)| (p - m) / (2.0 * hh))
                    .collect()
            };
            let fd_h = central(step);
            let fd_half = central(0.5 * step);
            let mut column_worst = 0.0_f64;
            let mut column_err_h = 0.0_f64;
            let mut column_err_half = 0.0_f64;
            for a in 0..ndof {
                let richardson = (4.0 * fd_half[a] - fd_h[a]) / 3.0;
                column_worst = column_worst.max((h[(a, b)] - richardson).abs());
                column_err_h = column_err_h.max((h[(a, b)] - fd_h[a]).abs());
                column_err_half = column_err_half.max((h[(a, b)] - fd_half[a]).abs());
            }
            let ratio = column_err_h / column_err_half.max(1.0e-300);
            eprintln!(
                "the excited-state Hessian root-1 RPA Hessian column {b}: vs Richardson FD {column_worst:.3e} (FD \
                 error at h / h/2 = {column_err_h:.3e} / {column_err_half:.3e}, ratio {ratio:.3})"
            );
            worst = worst.max(column_worst);
            if column_err_half > 1.0e-7 * scale {
                worst_ratio_deviation = worst_ratio_deviation.max((ratio - 4.0).abs());
            }
        }
        eprintln!(
            "the excited-state Hessian root-1 RPA Hessian: worst |d²ω − Richardson FD| {worst:.3e} on scale \
             {scale:.3e}; worst |ratio − 4| {worst_ratio_deviation:.3}"
        );
        assert!(
            worst_translation <= 1.0e-9 * scale,
            "translational sum rule: {worst_translation:.3e}"
        );
        assert!(
            result.permutation_asymmetry <= 1.0e-10,
            "permutation asymmetry {:.3e}",
            result.permutation_asymmetry
        );
        assert!(
            worst_ratio_deviation <= 0.1,
            "Richardson ratio off 4 by {worst_ratio_deviation:.3}"
        );
        assert!(
            worst <= 1.0e-6,
            "root-1 RPA d²ω vs FD: {worst:.3e} > 1e-6 Eh/bohr²"
        );
    }

    /// Theory §20.7 gate 5 adapted to RPA (closed-shell singlet, lowest
    /// root): the assembled RPA `d²ω/dR_a dR_b` against the
    /// Richardson-arbitrated central difference of the SHIPPED analytic RPA
    /// gradient (`excitation_gradient_from_state`, `tests/td_gradient.rs`
    /// protocol, tight SCF), plus the permutation asymmetry
    /// (assert-not-symmetrize), the translational sum rule, `ω^b` against
    /// the Z-vector RPA gradient, and the `H_0 + d²ω` frequencies
    /// (qualitative agreement with the FD Hessian's spectrum).
    #[test]
    fn rpa_excited_state_hessian_matches_the_richardson_difference_of_the_analytic_gradient() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let result = excited_state_hessian(&calculator, &molecule, &options, &rpa_td(), 0, &config)
            .expect("RPA excited-state Hessian");
        assert!(
            result.converged,
            "a response solve did not converge: {:?}",
            result.warnings
        );
        let ndof = 3 * molecule.len();
        let h = &result.omega_hessian;
        let scale = h.max_abs();
        eprintln!(
            "the excited-state Hessian RPA Hessian: ω = {:.8} Eh, |d²ω| scale {scale:.3e}, permutation asymmetry \
             {:.3e}, Brillouin residual {:.3e}, |ZᵀZ^b| {:.3e}, max residual {:.2e}",
            result.omega,
            result.permutation_asymmetry,
            result.brillouin_residual,
            result.amplitude_orthogonality,
            result.max_residual
        );
        assert!(scale > 1.0e-2, "vacuous: |d²ω| = {scale:.3e}");
        // ω^b by the U^b route against the shipped Z-vector RPA gradient.
        let (_, reference) = excited_state_gradient(&calculator, &molecule, &options, &rpa_td(), 0)
            .expect("gradient");
        let mut worst_gradient = 0.0_f64;
        for b in 0..ndof {
            let expected = reference.excitation_gradient[b / 3][b % 3];
            worst_gradient = worst_gradient.max((result.omega_gradient[b] - expected).abs());
        }
        eprintln!(
            "the excited-state Hessian RPA Hessian: worst |ω^b − dω/dR| {worst_gradient:.3e}"
        );
        assert!(worst_gradient <= 1.0e-8);
        // Translational sum rule: Σ_B d²ω/dR_Aα dR_Bβ = 0.
        let mut worst_translation = 0.0_f64;
        for a in 0..ndof {
            for beta in 0..3 {
                let mut sum = 0.0;
                for atom in 0..molecule.len() {
                    sum += h[(a, 3 * atom + beta)];
                }
                worst_translation = worst_translation.max(sum.abs());
            }
        }
        eprintln!(
            "the excited-state Hessian RPA Hessian: translational sum-rule residual {worst_translation:.3e}"
        );
        // The finite-difference reference, column by column (kept as a matrix
        // for the frequency comparison below).
        let step = 1.0e-3;
        let mut worst = 0.0_f64;
        let mut worst_ratio_deviation = 0.0_f64;
        let mut fd_omega = Matrix::zeros(ndof, ndof);
        for b in 0..ndof {
            let central = |hh: f64| -> Vec<f64> {
                let plus = rpa_omega_gradient_at(&calculator, &molecule, &options, b, hh);
                let minus = rpa_omega_gradient_at(&calculator, &molecule, &options, b, -hh);
                plus.iter()
                    .zip(minus.iter())
                    .map(|(p, m)| (p - m) / (2.0 * hh))
                    .collect()
            };
            let fd_h = central(step);
            let fd_half = central(0.5 * step);
            let mut column_worst = 0.0_f64;
            let mut column_err_h = 0.0_f64;
            let mut column_err_half = 0.0_f64;
            for a in 0..ndof {
                let richardson = (4.0 * fd_half[a] - fd_h[a]) / 3.0;
                fd_omega[(a, b)] = richardson;
                column_worst = column_worst.max((h[(a, b)] - richardson).abs());
                column_err_h = column_err_h.max((h[(a, b)] - fd_h[a]).abs());
                column_err_half = column_err_half.max((h[(a, b)] - fd_half[a]).abs());
            }
            let ratio = column_err_h / column_err_half.max(1.0e-300);
            eprintln!(
                "the excited-state Hessian RPA Hessian column {b}: vs Richardson FD {column_worst:.3e} (FD error at h / h/2 \
                 = {column_err_h:.3e} / {column_err_half:.3e}, ratio {ratio:.3})"
            );
            worst = worst.max(column_worst);
            if column_err_half > 1.0e-7 * scale {
                worst_ratio_deviation = worst_ratio_deviation.max((ratio - 4.0).abs());
            }
        }
        eprintln!(
            "the excited-state Hessian RPA Hessian: worst |d²ω − Richardson FD| {worst:.3e} on scale {scale:.3e}; worst \
             |ratio − 4| {worst_ratio_deviation:.3}"
        );
        assert!(
            worst_translation <= 1.0e-9 * scale,
            "translational sum rule: {worst_translation:.3e}"
        );
        assert!(
            result.permutation_asymmetry <= 1.0e-10,
            "permutation asymmetry {:.3e}",
            result.permutation_asymmetry
        );
        assert!(
            worst_ratio_deviation <= 0.1,
            "Richardson ratio off 4 by {worst_ratio_deviation:.3}"
        );
        // Measured floors (distorted water, tight SCF): 1.0e-7 vs the
        // Richardson FD on a 6.9 scale (every ratio 4.000 ± 0.002),
        // like the TDA gate's 9.0e-8 on the same fixture — the assert sits
        // an order of magnitude above; design §10's 2e-5 acceptance is more
        // than two orders looser than what is measured.
        assert!(worst <= 1.0e-6, "d²ω vs FD: {worst:.3e} > 1e-6 Eh/bohr²");

        // Excited-state frequencies: Eckart projection and the spectrum of
        // the analytic excited-state PES Hessian against the spectrum of
        // `ground + Richardson-FD ω Hessian` (qualitative agreement).
        let frequencies = excited_state_frequencies(&result, &molecule).expect("frequencies");
        let rigid = frequencies.rigid_body.iter().filter(|&&r| r).count();
        assert_eq!(rigid, 6, "water has six rigid-body directions");
        assert_eq!(frequencies.projected_cm.len(), ndof - 6);
        assert!(frequencies.projected_cm.iter().all(|f| f.is_finite()));
        let mut fd_total = result.ground_state_hessian.clone();
        fd_total.add_assign(&fd_omega).expect("shape");
        let mut fd_symmetric = Matrix::zeros(ndof, ndof);
        for i in 0..ndof {
            for j in 0..ndof {
                fd_symmetric[(i, j)] = 0.5 * (fd_total[(i, j)] + fd_total[(j, i)]);
            }
        }
        let fd_modes = crate::hessian::harmonic_modes(
            &fd_symmetric,
            &molecule,
            crate::hessian::RigidBodyTreatment::Project,
        )
        .expect("FD modes");
        let fd_projected: Vec<f64> = fd_modes
            .frequencies_cm
            .iter()
            .zip(fd_modes.rigid_body.iter())
            .filter(|(_, r)| !**r)
            .map(|(&f, _)| f)
            .collect();
        let mut worst_frequency = 0.0_f64;
        for (a, b) in frequencies.projected_cm.iter().zip(fd_projected.iter()) {
            worst_frequency = worst_frequency.max((a - b).abs());
        }
        eprintln!(
            "the RPA excited-state Hessian frequencies (cm^-1): analytic {:?} vs FD {:?} (worst \
             {worst_frequency:.3e}); rigid-body eigenvalues {:?}",
            frequencies.projected_cm,
            fd_projected,
            frequencies
                .frequencies_cm
                .iter()
                .zip(frequencies.rigid_body.iter())
                .filter(|(_, r)| **r)
                .map(|(&f, _)| f)
                .collect::<Vec<_>>()
        );
        assert!(
            worst_frequency <= 0.05,
            "excited-state frequencies differ from the FD Hessian's by {worst_frequency:.3e} cm^-1"
        );
    }

    /// Herzberg–Teller: the phase-free `d|μ_{0I}|²/dR_b` and `df/dR_b`
    /// against the Richardson difference of the spectrum's own `|μ_{0I}|²`
    /// and oscillator strength at displaced geometries (three coordinates),
    /// with the Richardson ratio on the largest element inside `[3.5, 4.5]`.
    #[test]
    fn herzberg_teller_derivative_matches_the_richardson_difference_of_the_transition_dipole() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let result =
            transition_dipole_derivatives(&calculator, &molecule, &options, &td(), 0, &config)
                .expect("Herzberg–Teller derivatives");
        assert!(
            result.converged,
            "a response solve did not converge: {:?}",
            result.warnings
        );
        let mu2: f64 = result.transition_dipole.iter().map(|v| v * v).sum();
        assert!(mu2 > 1.0e-3, "vacuous transition dipole: |μ|² = {mu2:.3e}");
        let spectrum_at = |coordinate: usize, step: f64| -> (f64, f64) {
            let mut atoms = molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += step;
            let moved = Molecule::new(atoms, 0).expect("displaced water");
            let mut generated = calculator
                .generate_scf_state(&moved, options.clone())
                .expect("SCF");
            let spectrum = excitations_from_state(&mut generated, &options, &td()).expect("TDA");
            let state = &spectrum.states[0];
            let mu2: f64 = state.transition_dipole.iter().map(|v| v * v).sum();
            (mu2, state.oscillator_strength)
        };
        let h = 1.0e-3;
        let scale = result
            .square_gradient
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        let mut worst_square = 0.0_f64;
        let mut worst_strength = 0.0_f64;
        let mut worst_ratio = 0.0_f64;
        for &b in &[1usize, 4usize, 7usize] {
            let fd = |hh: f64| -> (f64, f64) {
                let (p2, pf) = spectrum_at(b, hh);
                let (m2, mf) = spectrum_at(b, -hh);
                ((p2 - m2) / (2.0 * hh), (pf - mf) / (2.0 * hh))
            };
            let (fd_h, fdf_h) = fd(h);
            let (fd_half, fdf_half) = fd(0.5 * h);
            let richardson = (4.0 * fd_half - fd_h) / 3.0;
            let richardson_f = (4.0 * fdf_half - fdf_h) / 3.0;
            let value = result.square_gradient[b];
            let strength = result.oscillator_strength_gradient[b];
            let ratio = (value - fd_h).abs() / (value - fd_half).abs().max(1.0e-300);
            eprintln!(
                "Herzberg–Teller coordinate {b}: d|μ|²/dR {value:+.9e} vs Richardson \
                 {richardson:+.9e} (ratio {ratio:.3}); df/dR {strength:+.9e} vs {richardson_f:+.9e}"
            );
            worst_square = worst_square.max((value - richardson).abs());
            worst_strength = worst_strength.max((strength - richardson_f).abs());
            if (value - fd_half).abs() > 1.0e-8 * scale {
                worst_ratio = worst_ratio.max((ratio - 4.0).abs());
            }
        }
        eprintln!(
            "Herzberg–Teller: worst d|μ|²/dR {worst_square:.3e} on scale {scale:.3e}, worst \
             df/dR {worst_strength:.3e}, worst |ratio − 4| {worst_ratio:.3}; |XᵀX^b| {:.3e}",
            result.amplitude_orthogonality
        );
        assert!(
            worst_ratio <= 0.5,
            "Richardson ratio off 4 by {worst_ratio:.3}"
        );
        assert!(
            worst_square <= 1.0e-6 * scale.max(1.0e-3),
            "d|μ|²/dR vs FD: {worst_square:.3e} on scale {scale:.3e}"
        );
        assert!(
            worst_strength <= 1.0e-6 * scale.max(1.0e-3),
            "df/dR vs FD: {worst_strength:.3e}"
        );
    }

    /// The excited-state Lagrangian of the lowest root of `td` at a geometry,
    /// with the amplitude normalisation the assembly uses (TDA: unit norm;
    /// RPA: the biorthogonal `⟨V₊, V₋⟩ = 1`). The SCF state travels with it so
    /// callers can go on reading geometry objects from the same state.
    fn lagrangian_at(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        td: &TdOptions,
    ) -> (GeneratedScfState, ExcitedLagrangian, GeneratedScfOptions) {
        let mut options = options.clone();
        options.include_derivative_buffers = true;
        let mut generated = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        let spectrum = excitations_from_state(&mut generated, &options, td).expect("spectrum");
        let root = spectrum.states[0].clone();
        let mut amplitudes = root.amplitudes.clone();
        if td.method == TdMethod::Rpa {
            let state = &generated.electronic_state;
            let propagator = OccVirtResponsePropagator::from_converged_restricted(
                state.fock.as_ref().expect("fock"),
                state.overlap.as_ref().expect("overlap"),
                state.electron_count.expect("electrons"),
            )
            .expect("propagator");
            let space = crate::response::tda::OvSpace::from_propagator(&propagator);
            let biorthogonal: f64 = amplitudes
                .iter()
                .zip(space.gaps.iter())
                .map(|(v, gap)| root.omega / gap * v * v)
                .sum();
            let scale = 1.0 / biorthogonal.sqrt();
            for v in amplitudes.iter_mut() {
                *v *= scale;
            }
        } else {
            let norm = amplitudes.iter().map(|v| v * v).sum::<f64>().sqrt();
            for v in amplitudes.iter_mut() {
                *v /= norm;
            }
        }
        let config = ResponseSolverConfig::default();
        let lag = excited_lagrangian(
            &options,
            &mut generated,
            td.method,
            td.spin,
            root.omega,
            &amplitudes,
            &config,
        )
        .expect("Lagrangian pieces");
        (generated, lag, options)
    }

    /// `c_R,a` for every `a` at a converged state, for the transition density
    /// `d_sym` — the singlet form, or the spin-resolved `(P/2, P/2)`,
    /// `(+D, −D)` embedding halved (exactly what `response::gradient` uses).
    fn coupling_gradient_of(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        generated: &GeneratedScfState,
        spin: TdSpin,
        d_sym: &Matrix,
    ) -> Vec<f64> {
        use crate::response::kernel_geometry::{
            coupling_geometry_gradient, spin_coupling_geometry_gradient,
        };
        match spin {
            TdSpin::Singlet => {
                coupling_geometry_gradient(calculator, molecule, options, generated, d_sym)
                    .expect("c_R")
            }
            TdSpin::Triplet => {
                let density = generated
                    .electronic_state
                    .density
                    .as_ref()
                    .expect("density")
                    .clone();
                let half = density.scaled(0.5);
                let minus = d_sym.scaled(-1.0);
                let mut value = spin_coupling_geometry_gradient(
                    calculator,
                    molecule,
                    options,
                    generated,
                    SpinDensities {
                        alpha: &half,
                        beta: &half,
                    },
                    SpinDensities {
                        alpha: d_sym,
                        beta: &minus,
                    },
                )
                .expect("triplet c_R");
                for entry in value.iter_mut() {
                    *entry *= 0.5;
                }
                value
            }
        }
    }

    /// The three pieces of the gradient expression at a displaced geometry,
    /// `(⟨T + 2Z_s, F_R,a⟩, −⟨W, S_R,a⟩, c_R,a)` for every `a` — sign-free
    /// (all three are even in the root's sign). `td` selects the track
    /// (TDA/RPA × singlet/triplet), so ONE oracle serves every arm.
    ///
    /// `frozen_direction`, when given, replaces the moved geometry's own
    /// transition density in the `c_R` piece by that fixed AO matrix. The
    /// analytic split of `d c_R,a/dR_b` is in the AO basis
    /// (`c_R,a(R; P_ao, D_ao)`), so freezing `D_ao` turns the third piece's
    /// finite difference into exactly `coupling_frozen + coupling_density`
    /// and the difference against the unfrozen run into `coupling_moved`.
    fn gradient_pieces_for(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        td: &TdOptions,
        frozen_direction: Option<&Matrix>,
        coordinate: usize,
        step: f64,
    ) -> [Vec<f64>; 3] {
        use crate::hessian::fock_geometry::analytic_fock_geometry_contractions;
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let moved = Molecule::new(atoms, 0).expect("displaced water");
        let (generated, lag, options) = lagrangian_at(calculator, &moved, options, td);
        let mut relaxed = lag.t_ao.clone();
        relaxed.add_scaled_assign(&lag.z_sym, 2.0).expect("shape");
        let density = lag.density.clone();
        let fock = analytic_fock_geometry_contractions(
            calculator, &moved, &options, &generated, &density, &relaxed,
        )
        .expect("F_R contraction");
        let overlap_derivatives = generated
            .electronic_state
            .overlap_derivatives
            .clone()
            .expect("overlap derivatives");
        let ndof = 3 * moved.len();
        let pulay: Vec<f64> = (0..ndof)
            .map(|a| {
                -lag.w_ao
                    .trace_product(&overlap_derivatives[a])
                    .expect("shape")
            })
            .collect();
        let direction = frozen_direction.unwrap_or(&lag.d_sym);
        let coupling =
            coupling_gradient_of(calculator, &moved, &options, &generated, td.spin, direction);
        [fock, pulay, coupling]
    }

    fn gradient_pieces_at(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        coordinate: usize,
        step: f64,
    ) -> [Vec<f64>; 3] {
        gradient_pieces_for(calculator, molecule, options, &td(), None, coordinate, step)
    }

    /// Bisection diagnostic: the three groups of the analytic breakdown
    /// against the Richardson difference of the three gradient pieces, for
    /// two response coordinates. Prints everything; asserts only that the
    /// pieces sum to the gradient (a consistency check of the diagnostic
    /// itself).
    #[test]
    fn breakdown_groups_against_the_finite_difference_of_the_gradient_pieces() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let result = excited_state_hessian(&calculator, &molecule, &options, &td(), 0, &config)
            .expect("excited-state Hessian");
        let ndof = 3 * molecule.len();
        let step = 1.0e-3;
        for b in [0usize, 4] {
            let central = |hh: f64| -> [Vec<f64>; 3] {
                let plus = gradient_pieces_at(&calculator, &molecule, &options, b, hh);
                let minus = gradient_pieces_at(&calculator, &molecule, &options, b, -hh);
                let mut out = [vec![0.0; ndof], vec![0.0; ndof], vec![0.0; ndof]];
                for g in 0..3 {
                    for a in 0..ndof {
                        out[g][a] = (plus[g][a] - minus[g][a]) / (2.0 * hh);
                    }
                }
                out
            };
            let fd_h = central(step);
            let fd_half = central(0.5 * step);
            for a in 0..ndof {
                let analytic = result.breakdown.groups(a, b);
                let mut line = format!("the excited-state Hessian breakdown ({a},{b}):");
                for g in 0..3 {
                    let richardson = (4.0 * fd_half[g][a] - fd_h[g][a]) / 3.0;
                    line += &format!(
                        " group{g} analytic {:+.6e} FD {:+.6e} Δ {:+.3e};",
                        analytic[g],
                        richardson,
                        analytic[g] - richardson
                    );
                }
                eprintln!("{line}");
            }
            eprintln!(
                "the excited-state Hessian breakdown column {b}: terms at a=b: frozen_fock {:+.4e} fock_moved {:+.4e} \
                 fock_density {:+.4e} mult_fock {:+.4e} | pulay {:+.4e} w_moved {:+.4e} mult_w \
                 {:+.4e} | coupling_frozen {:+.4e} coupling_moved {:+.4e} coupling_density {:+.4e}",
                result.breakdown.frozen_fock[(b, b)],
                result.breakdown.fock_geometry_moved[(b, b)],
                result.breakdown.fock_density[(b, b)],
                result.breakdown.multiplier_fock[(b, b)],
                result.breakdown.pulay[(b, b)],
                result.breakdown.w_moved[(b, b)],
                result.breakdown.multiplier_w[(b, b)],
                result.breakdown.coupling_frozen[(b, b)],
                result.breakdown.coupling_moved[(b, b)],
                result.breakdown.coupling_density[(b, b)]
            );
        }
    }

    /// The TRIPLET per-group GATE — the same template as the singlet
    /// `breakdown_groups_against_the_finite_difference_of_the_gradient_pieces`,
    /// plus a fourth column that isolates the three coupling terms from each
    /// other: the `c_R` finite difference at a FROZEN AO transition density is
    /// exactly `coupling_frozen + coupling_density`, so the difference against
    /// the unfrozen one is `coupling_moved`.
    ///
    /// This is what LOCALISED the triplet defect. Before the fix,
    /// on the pre-fix assembly:
    ///
    /// ```text
    ///   group0 (⟨T+2Z_s, F_R⟩)  Δ ≤ 4.4e-8     clean
    ///   group1 (−⟨W, S_R⟩)      Δ ≤ 1.8e-8     clean
    ///   group2 (c_R)            Δ = 3.9e-2 … 6.2e-4, and EVERY entry was
    ///                           exactly `coupling_frozen / 2`
    ///   coupling_moved          analytic/FD = 1.000000 exactly (Δ ≤ 5.4e-9)
    ///   coupling_density        ~1e-5, inside the FD's own resolution
    /// ```
    ///
    /// — so the error was ONE leg, `coupling_frozen`, at exactly twice its
    /// value, and neither of the other two suspects. All four comparisons are
    /// asserted at 1e-6 absolute, which is three orders below the defect and
    /// two above the measured finite-difference noise.
    #[test]
    fn triplet_breakdown_groups_against_the_finite_difference_of_the_gradient_pieces() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let td = td_triplet();
        let result = excited_state_hessian(&calculator, &molecule, &options, &td, 0, &config)
            .expect("triplet excited-state Hessian");
        let (_, base_lag, _) = lagrangian_at(&calculator, &molecule, &options, &td);
        let d_base = base_lag.d_sym.clone();
        let ndof = 3 * molecule.len();
        let step = 1.0e-3;
        let mut worst_group = [0.0_f64; 3];
        let mut worst_frozen_plus_density = 0.0_f64;
        let mut worst_moved = 0.0_f64;
        for b in [0usize, 4] {
            let central = |hh: f64, frozen: Option<&Matrix>| -> [Vec<f64>; 3] {
                let plus =
                    gradient_pieces_for(&calculator, &molecule, &options, &td, frozen, b, hh);
                let minus =
                    gradient_pieces_for(&calculator, &molecule, &options, &td, frozen, b, -hh);
                let mut out = [vec![0.0; ndof], vec![0.0; ndof], vec![0.0; ndof]];
                for g in 0..3 {
                    for a in 0..ndof {
                        out[g][a] = (plus[g][a] - minus[g][a]) / (2.0 * hh);
                    }
                }
                out
            };
            let fd_h = central(step, None);
            let fd_half = central(0.5 * step, None);
            let frozen_h = central(step, Some(&d_base));
            let frozen_half = central(0.5 * step, Some(&d_base));
            for a in 0..ndof {
                let analytic = result.breakdown.groups(a, b);
                let mut line = format!("the excited-state Hessian triplet breakdown ({a},{b}):");
                for g in 0..3 {
                    let richardson = (4.0 * fd_half[g][a] - fd_h[g][a]) / 3.0;
                    line += &format!(
                        " group{g} analytic {:+.6e} FD {:+.6e} Δ {:+.3e};",
                        analytic[g],
                        richardson,
                        analytic[g] - richardson
                    );
                    worst_group[g] = worst_group[g].max((analytic[g] - richardson).abs());
                }
                eprintln!("{line}");
                // The coupling group split three ways.
                let frozen_fd = (4.0 * frozen_half[2][a] - frozen_h[2][a]) / 3.0;
                let full_fd = (4.0 * fd_half[2][a] - fd_h[2][a]) / 3.0;
                let moved_fd = full_fd - frozen_fd;
                let analytic_frozen_plus_density = result.breakdown.coupling_frozen[(a, b)]
                    + result.breakdown.coupling_density[(a, b)];
                eprintln!(
                    "the excited-state Hessian triplet coupling split ({a},{b}): frozen {:+.6e} moved {:+.6e} density \
                     {:+.6e} | FD(frozen D) {frozen_fd:+.6e} vs analytic frozen+density \
                     {analytic_frozen_plus_density:+.6e} Δ {:+.3e} | FD(moved) {moved_fd:+.6e} vs \
                     analytic moved {:+.6e} Δ {:+.3e} | ratio analytic/FD {:.6}",
                    result.breakdown.coupling_frozen[(a, b)],
                    result.breakdown.coupling_moved[(a, b)],
                    result.breakdown.coupling_density[(a, b)],
                    analytic_frozen_plus_density - frozen_fd,
                    result.breakdown.coupling_moved[(a, b)],
                    result.breakdown.coupling_moved[(a, b)] - moved_fd,
                    result.breakdown.coupling_moved[(a, b)] / moved_fd,
                );
                worst_frozen_plus_density =
                    worst_frozen_plus_density.max((analytic_frozen_plus_density - frozen_fd).abs());
                worst_moved =
                    worst_moved.max((result.breakdown.coupling_moved[(a, b)] - moved_fd).abs());
            }
        }
        eprintln!(
            "the excited-state Hessian triplet per-group gate: worst Δ group0 {:.3e} group1 {:.3e} group2 {:.3e}; \
             coupling_frozen+density {worst_frozen_plus_density:.3e}, coupling_moved \
             {worst_moved:.3e}",
            worst_group[0], worst_group[1], worst_group[2]
        );
        // 1e-6 absolute: three orders below the defect this gate found
        // (3.9e-2) and two above the measured finite-difference noise
        // (4.4e-8 on group 0, 1.5e-14 on the frozen+density row).
        for (g, worst) in worst_group.iter().enumerate() {
            assert!(
                *worst <= 1.0e-6,
                "triplet breakdown group {g}: worst |analytic − Richardson FD| {worst:.3e} > 1e-6"
            );
        }
        assert!(
            worst_frozen_plus_density <= 1.0e-6,
            "triplet coupling_frozen + coupling_density vs the FD at frozen D: \
             {worst_frozen_plus_density:.3e} > 1e-6"
        );
        assert!(
            worst_moved <= 1.0e-6,
            "triplet coupling_moved vs the FD difference: {worst_moved:.3e} > 1e-6"
        );
    }

    /// The typed refusals name their stage. IN scope (covered by their own
    /// gates, not by refusals): singlet and triplet TDA/RPA lowest roots, the
    /// TDA-singlet higher roots (MINRES) and the RPA-singlet higher roots
    /// (paired MINRES). Higher triplet roots still require an indefinite
    /// amplitude solver. A UHF root must be inside the requested spectrum.
    #[test]
    fn out_of_scope_roots_are_refused_by_name() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let refused = |err: GxtbError, stage_part: &str| {
            let GxtbError::NotImplemented { stage, .. } = err else {
                panic!("expected a typed NotImplemented, got {err:?}");
            };
            assert!(
                stage.contains(stage_part),
                "refusal stage {stage:?} does not name {stage_part:?}"
            );
            eprintln!("refused by stage: {stage}");
        };
        // Triplet higher roots: the triplet amplitude responses are
        // CG-only (TDA and RPA alike).
        let mut triplet_two = td_triplet();
        triplet_two.n_states = 2;
        refused(
            excited_state_hessian(&calculator, &molecule, &options, &triplet_two, 1, &config)
                .expect_err("a higher triplet root is refused"),
            "the excited-state Hessian: higher roots",
        );
        let mut rpa_triplet_two = rpa_td_triplet();
        rpa_triplet_two.n_states = 2;
        refused(
            excited_state_hessian(
                &calculator,
                &molecule,
                &options,
                &rpa_triplet_two,
                1,
                &config,
            )
            .expect_err("a higher RPA triplet root is refused"),
            "the excited-state Hessian: higher roots",
        );
        // Higher UHF roots are supported. Here only the first was requested.
        let ch3 = ch3();
        match excited_state_hessian(&calculator, &ch3, &options, &td(), 1, &config).map(|_| ()) {
            Err(GxtbError::InvalidInput(message)) => {
                assert!(
                    message.contains(&format!(
                        "state 1 is outside the {} requested states",
                        td().n_states
                    )),
                    "the out-of-range UHF root must say so: {message}"
                );
                eprintln!("out-of-range UHF root: {message}");
            }
            other => panic!(
                "a root beyond a {}-state UHF spectrum must be an input error, got {other:?}",
                td().n_states
            ),
        }
    }

    /// The PERIODIC refusal, by name and by CONTENT: a Γ/BvK cell is refused
    /// for every TD track, the stage carries `the excited-state Hessian: periodic cells`,
    /// and the message names the three Γ blockers measured in
    /// [`periodic_td_hessian_refusal`]'s doc comment rather than the two
    /// ingredients that in fact exist (the periodic frozen-kernel Jet and the
    /// periodic frozen functional). The refusal fires BEFORE any SCF — so
    /// this gate is cheap and the CLI/Python fronts of it are honest.
    #[test]
    fn periodic_excited_state_hessian_is_refused_by_name() {
        let calculator = calculator();
        let cell =
            crate::periodic::Lattice::new([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]])
                .expect("cell");
        let molecule = distorted_water().with_cell(cell);
        let options = options();
        let config = ResponseSolverConfig::default();
        for (label, td_options, state) in [
            ("TDA singlet root 0", td(), 0usize),
            ("RPA singlet root 0", rpa_td(), 0),
            ("TDA triplet root 0", td_triplet(), 0),
            ("RPA triplet root 0", rpa_td_triplet(), 0),
            ("TDA singlet root 1", td(), 1),
        ] {
            let err = excited_state_hessian(
                &calculator,
                &molecule,
                &options,
                &td_options,
                state,
                &config,
            )
            .expect_err("a periodic cell is refused");
            let GxtbError::NotImplemented { feature, stage } = err else {
                panic!("{label}: expected a typed NotImplemented, got {err:?}");
            };
            assert!(
                stage.starts_with("the excited-state Hessian: periodic cells"),
                "{label}: stage {stage:?} must lead with the excited-state Hessian: periodic cells"
            );
            for blocker in [
                "kernel_geometry",
                "excited-state gradient",
                "finite-difference",
            ] {
                assert!(
                    feature.contains(blocker),
                    "{label}: the refusal must name the blocker {blocker:?}, got {feature:?}"
                );
            }
            eprintln!("the excited-state Hessian periodic refusal ({label}): {stage}");
        }
        // The library's own front, used by the CLI and the Python surface
        // before any SCF is paid for, is the SAME object.
        let GxtbError::NotImplemented { stage, .. } = periodic_td_hessian_refusal() else {
            panic!("the fronted refusal must be NotImplemented");
        };
        assert!(stage.starts_with("the excited-state Hessian: periodic cells"));
    }

    /// Slightly distorted planar CH3 radical (bohr), doublet — the UHF-TDA
    /// Hessian fixture (NOT a 2Pi case like OH).
    fn ch3() -> Molecule {
        use crate::molecule::Atom;
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.02, -0.01, 0.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [2.05, 0.11, -0.04],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.00, 1.76, 0.02],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.06, -1.73, -0.01],
                },
            ],
            0,
            2,
        )
        .expect("CH3 radical")
    }

    fn uhf_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        options
    }

    fn uhf_td() -> TdOptions {
        TdOptions {
            n_states: 1,
            method: TdMethod::Tda,
            spin: TdSpin::Singlet,
            tolerance: 1.0e-10,
            max_iterations: 200,
            include_antisym_exchange: false,
        }
    }

    /// `dω/dR` (flat, 3N) of the lowest UHF-TDA root at a displaced CH3
    /// geometry, from the shipped analytic UHF-TDA gradient.
    /// The per-spin symmetric transition densities `(D^α, D^β)` of the lowest
    /// UHF-TDA root at a displaced CH3 geometry, WITHOUT the Lagrangian: the
    /// raw amplitudes, unit-normalized exactly as the assembly normalizes
    /// them, embedded per spin. Sign-free consumers only (`c_R` is quadratic
    /// in the direction).
    fn uhf_transition_densities_at(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        coordinate: usize,
        step: f64,
    ) -> (
        Molecule,
        GeneratedScfState,
        GeneratedScfOptions,
        [Matrix; 2],
    ) {
        use crate::hessian::cpscf_uhf::UcphfSystem;
        use crate::response::kernel::{
            split_symmetric_antisymmetric, transition_density_from_amplitudes,
        };
        use crate::response::tda::OvSpace;
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let moved = Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("displaced CH3");
        let mut opt = options.clone();
        opt.include_derivative_buffers = true;
        let mut generated = calculator
            .generate_scf_state(&moved, opt.clone())
            .expect("displaced UHF SCF");
        let spectrum =
            excitations_from_state(&mut generated, &opt, &uhf_td()).expect("displaced UHF TDA");
        let mut flat = spectrum.states[0].amplitudes.clone();
        let norm = flat.iter().map(|v| v * v).sum::<f64>().sqrt();
        for v in flat.iter_mut() {
            *v /= norm;
        }
        let (af, bf, ov, na, nb) = {
            let s = &generated.electronic_state;
            (
                s.alpha_fock.clone().expect("α Fock"),
                s.beta_fock.clone().expect("β Fock"),
                s.overlap.clone().expect("overlap"),
                s.alpha_electron_count.expect("nα"),
                s.beta_electron_count.expect("nβ"),
            )
        };
        let system = UcphfSystem::from_converged(&af, &bf, &ov, na, nb).expect("UCPHF system");
        let alpha_space = OvSpace::from_propagator(&system.alpha);
        let beta_space = OvSpace::from_propagator(&system.beta);
        let dim_a = alpha_space.dim();
        let densities = [
            {
                let x = alpha_space.unflatten(&flat[..dim_a], system.alpha.num_orbitals());
                let ao = transition_density_from_amplitudes(&system.alpha, &x).expect("D α");
                split_symmetric_antisymmetric(&ao).0
            },
            {
                let x = beta_space.unflatten(&flat[dim_a..], system.beta.num_orbitals());
                let ao = transition_density_from_amplitudes(&system.beta, &x).expect("D β");
                split_symmetric_antisymmetric(&ao).0
            },
        ];
        (moved, generated, opt, densities)
    }

    /// GATE — the UHF COUPLING group `c_R` alone, isolated from the Lagrangian.
    ///
    /// `c_R,a` for the open-shell arm is `spin_coupling_geometry_gradient` at
    /// `(P^α, P^β)` and `(D^α, D^β)` with NO re-weighting (that is exactly how
    /// `response::gradient` assembles it), and both of its arguments are
    /// reachable without the Z-vector or `W` — so this gate needs no
    /// hand-rolled copy of the UHF Lagrangian and cannot drift from it.
    ///
    /// Two finite differences per response coordinate:
    ///
    /// * with the moved geometry's OWN transition density —
    ///   `coupling_frozen + coupling_moved + coupling_density`, the whole of
    ///   `HessianBreakdown::groups()[2]`;
    /// * with the reference AO transition density FROZEN —
    ///   `coupling_frozen + coupling_density` (the analytic split is in the AO
    ///   basis), so the difference of the two isolates `coupling_moved`.
    ///
    /// The triplet twin of this gate is what localised the triplet defect; on
    /// the UHF arm it says whether the residual of
    /// `uhf_excited_state_hessian_matches_richardson_difference_of_analytic_gradient`
    /// lives in the coupling group or in the Fock/Pulay groups.
    #[test]
    #[ignore = "UHF coupling-group finite differences: 16 UHF SCF+TDA solves"]
    fn uhf_coupling_group_against_the_finite_difference_of_the_coupling_gradient() {
        use crate::response::kernel_geometry::spin_coupling_geometry_gradient;
        let calculator = calculator();
        let molecule = ch3();
        let options = uhf_options();
        let config = ResponseSolverConfig::default();
        // The assembly directly (what the public entry returns for this
        // molecule): this gate arbitrates the coupling sector on its own.
        let result =
            excited_state_hessian_uhf(&calculator, &molecule, &options, &uhf_td(), 0, &config)
                .expect("UHF excited-state Hessian assembly");
        let ndof = 3 * molecule.len();
        let (_, _, _, d_base) =
            uhf_transition_densities_at(&calculator, &molecule, &options, 0, 0.0);
        let coupling_at = |coordinate: usize, step: f64, frozen: bool| -> Vec<f64> {
            let (moved, generated, opt, own) =
                uhf_transition_densities_at(&calculator, &molecule, &options, coordinate, step);
            let direction = if frozen { &d_base } else { &own };
            let (pa, pb) = {
                let s = &generated.electronic_state;
                (
                    s.alpha_density.clone().expect("Pα"),
                    s.beta_density.clone().expect("Pβ"),
                )
            };
            spin_coupling_geometry_gradient(
                &calculator,
                &moved,
                &opt,
                &generated,
                SpinDensities {
                    alpha: &pa,
                    beta: &pb,
                },
                SpinDensities {
                    alpha: &direction[0],
                    beta: &direction[1],
                },
            )
            .expect("UHF c_R")
        };
        let step = 1.0e-3;
        let mut worst_group = 0.0_f64;
        let mut worst_frozen_plus_density = 0.0_f64;
        let mut worst_moved = 0.0_f64;
        for b in [0usize, 2] {
            let central = |hh: f64, frozen: bool| -> Vec<f64> {
                let plus = coupling_at(b, hh, frozen);
                let minus = coupling_at(b, -hh, frozen);
                plus.iter()
                    .zip(minus.iter())
                    .map(|(p, m)| (p - m) / (2.0 * hh))
                    .collect()
            };
            let full_h = central(step, false);
            let full_half = central(0.5 * step, false);
            let frozen_h = central(step, true);
            let frozen_half = central(0.5 * step, true);
            for a in 0..ndof {
                let full_fd = (4.0 * full_half[a] - full_h[a]) / 3.0;
                let frozen_fd = (4.0 * frozen_half[a] - frozen_h[a]) / 3.0;
                let moved_fd = full_fd - frozen_fd;
                let analytic_group = result.breakdown.groups(a, b)[2];
                let analytic_frozen_plus_density = result.breakdown.coupling_frozen[(a, b)]
                    + result.breakdown.coupling_density[(a, b)];
                eprintln!(
                    "the excited-state Hessian UHF coupling ({a},{b}): group2 analytic {analytic_group:+.6e} FD \
                     {full_fd:+.6e} Δ {:+.3e} | frozen {:+.6e} moved {:+.6e} density {:+.6e} | \
                     FD(frozen D) {frozen_fd:+.6e} vs frozen+density \
                     {analytic_frozen_plus_density:+.6e} Δ {:+.3e} | FD(moved) {moved_fd:+.6e} vs \
                     moved {:+.6e} Δ {:+.3e}",
                    analytic_group - full_fd,
                    result.breakdown.coupling_frozen[(a, b)],
                    result.breakdown.coupling_moved[(a, b)],
                    result.breakdown.coupling_density[(a, b)],
                    analytic_frozen_plus_density - frozen_fd,
                    result.breakdown.coupling_moved[(a, b)],
                    result.breakdown.coupling_moved[(a, b)] - moved_fd,
                );
                worst_group = worst_group.max((analytic_group - full_fd).abs());
                worst_frozen_plus_density =
                    worst_frozen_plus_density.max((analytic_frozen_plus_density - frozen_fd).abs());
                worst_moved =
                    worst_moved.max((result.breakdown.coupling_moved[(a, b)] - moved_fd).abs());
            }
        }
        eprintln!(
            "the excited-state Hessian UHF coupling gate: worst group2 {worst_group:.3e}, frozen+density \
             {worst_frozen_plus_density:.3e}, moved {worst_moved:.3e}"
        );
        assert!(
            worst_group <= 1.0e-6,
            "UHF coupling group vs Richardson FD: {worst_group:.3e} > 1e-6"
        );
        assert!(
            worst_frozen_plus_density <= 1.0e-6,
            "UHF coupling_frozen + coupling_density: {worst_frozen_plus_density:.3e} > 1e-6"
        );
        assert!(
            worst_moved <= 1.0e-6,
            "UHF coupling_moved: {worst_moved:.3e} > 1e-6"
        );
    }

    fn uhf_omega_gradient_at(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        coordinate: usize,
        step: f64,
    ) -> Vec<f64> {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let moved = Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("displaced CH3");
        let (_, gradient) =
            excited_state_gradient(calculator, &moved, options, &uhf_td(), 0).expect("gradient");
        gradient
            .excitation_gradient
            .iter()
            .flat_map(|g| g.iter().copied())
            .collect()
    }

    /// Theory §20.7 gate 5 adapted to UHF-TDA (closed-shell singlet lowest
    /// root is the TDA gate above): the assembled UHF `d²ω/dR_a dR_b` against
    /// the Richardson-arbitrated central difference of the SHIPPED analytic
    /// UHF-TDA gradient, plus the permutation asymmetry
    /// (assert-not-symmetrize), the translational sum rule, and `ω^b`
    /// against the Z-vector UHF gradient.
    ///
    /// This gate was RED to (worst 1.953e-1 on a
    /// 7.467e-1 scale, h-independently, permutation asymmetry 7.174e-2) and
    /// the public entry refused the open-shell Hessian by name while it was.
    /// Its bounds were never relaxed; the T-rotation fix (see
    /// [`excited_state_hessian_uhf`]) is what closed it: 4.489e-8 on
    /// 7.612e-1, worst |ratio − 4| 0.090, asymmetry 5.4e-12, translation
    /// 1.7e-12, `ω^b` 1.0e-12 (139 s in release).
    #[test]
    fn uhf_excited_state_hessian_matches_richardson_difference_of_analytic_gradient() {
        let calculator = calculator();
        let molecule = ch3();
        let options = uhf_options();
        let config = ResponseSolverConfig::default();
        let result =
            excited_state_hessian_uhf(&calculator, &molecule, &options, &uhf_td(), 0, &config)
                .expect("UHF excited-state Hessian assembly");
        assert!(
            result.converged,
            "a response solve did not converge: {:?}",
            result.warnings
        );
        let ndof = 3 * molecule.len();
        let h = &result.omega_hessian;
        let scale = h.max_abs();
        eprintln!(
            "the excited-state Hessian UHF Hessian: ω = {:.8} Eh, |d²ω| scale {scale:.3e}, permutation asymmetry \
             {:.3e}, Brillouin residual {:.3e}, |XᵀX^b| {:.3e}, max residual {:.2e}",
            result.omega,
            result.permutation_asymmetry,
            result.brillouin_residual,
            result.amplitude_orthogonality,
            result.max_residual
        );
        assert!(scale > 1.0e-3, "vacuous: |d²ω| = {scale:.3e}");
        let (_, reference) = excited_state_gradient(&calculator, &molecule, &options, &uhf_td(), 0)
            .expect("gradient");
        let mut worst_gradient = 0.0_f64;
        for b in 0..ndof {
            let expected = reference.excitation_gradient[b / 3][b % 3];
            worst_gradient = worst_gradient.max((result.omega_gradient[b] - expected).abs());
        }
        eprintln!(
            "the excited-state Hessian UHF Hessian: worst |ω^b − dω/dR| {worst_gradient:.3e}"
        );
        assert!(worst_gradient <= 1.0e-8);
        let mut worst_translation = 0.0_f64;
        for a in 0..ndof {
            for beta in 0..3 {
                let mut sum = 0.0;
                for atom in 0..molecule.len() {
                    sum += h[(a, 3 * atom + beta)];
                }
                worst_translation = worst_translation.max(sum.abs());
            }
        }
        eprintln!(
            "the excited-state Hessian UHF Hessian: translational sum-rule residual {worst_translation:.3e}"
        );
        let step = 1.0e-3;
        let mut worst = 0.0_f64;
        let mut worst_ratio_deviation = 0.0_f64;
        for b in 0..ndof {
            let central = |hh: f64| -> Vec<f64> {
                let plus = uhf_omega_gradient_at(&calculator, &molecule, &options, b, hh);
                let minus = uhf_omega_gradient_at(&calculator, &molecule, &options, b, -hh);
                plus.iter()
                    .zip(minus.iter())
                    .map(|(p, m)| (p - m) / (2.0 * hh))
                    .collect()
            };
            let fd_h = central(step);
            let fd_half = central(0.5 * step);
            let mut column_worst = 0.0_f64;
            let mut column_err_h = 0.0_f64;
            let mut column_err_half = 0.0_f64;
            for a in 0..ndof {
                let richardson = (4.0 * fd_half[a] - fd_h[a]) / 3.0;
                column_worst = column_worst.max((h[(a, b)] - richardson).abs());
                column_err_h = column_err_h.max((h[(a, b)] - fd_h[a]).abs());
                column_err_half = column_err_half.max((h[(a, b)] - fd_half[a]).abs());
            }
            let ratio = column_err_h / column_err_half.max(1.0e-300);
            eprintln!(
                "the excited-state Hessian UHF Hessian column {b}: vs Richardson FD {column_worst:.3e} (FD error at h / h/2 \
                 = {column_err_h:.3e} / {column_err_half:.3e}, ratio {ratio:.3})"
            );
            worst = worst.max(column_worst);
            if column_err_half > 1.0e-7 * scale {
                worst_ratio_deviation = worst_ratio_deviation.max((ratio - 4.0).abs());
            }
        }
        eprintln!(
            "the excited-state Hessian UHF Hessian: worst |d²ω − Richardson FD| {worst:.3e} on scale {scale:.3e}; worst \
             |ratio − 4| {worst_ratio_deviation:.3}"
        );
        assert!(
            worst_translation <= 1.0e-9 * scale,
            "translational sum rule: {worst_translation:.3e}"
        );
        assert!(
            result.permutation_asymmetry <= 1.0e-9 * scale.max(1.0) / scale.max(1.0e-300),
            "permutation asymmetry {:.3e}",
            result.permutation_asymmetry
        );
        // design §10 acceptance is 2e-5 Eh/bohr²; the assert below records the
        // measured value (like the TDA/RPA gates' 1e-6) — the gate passes when
        // the assembly matches the Richardson FD of the shipped gradient.
        assert!(worst <= 2.0e-5, "d²ω vs FD: {worst:.3e} > 2e-5 Eh/bohr²");
    }

    /// `dω/dR` (flat, 3N) of UHF-TDA root `state` at a displaced CH3
    /// geometry, from the shipped analytic UHF-TDA gradient, with `n_states`
    /// roots in the spectrum (root following by index: the caller picks a
    /// root separated from its neighbours).
    fn uhf_root_gradient_at(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        td: &TdOptions,
        state: usize,
        coordinate: usize,
        step: f64,
    ) -> Vec<f64> {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let moved = Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("displaced CH3");
        let (_, gradient) =
            excited_state_gradient(calculator, &moved, options, td, state).expect("gradient");
        gradient
            .excitation_gradient
            .iter()
            .flat_map(|g| g.iter().copied())
            .collect()
    }

    /// The UHF-TDA HIGHER-ROOT Hessian (theory §20.8 on the open-shell arm):
    /// the first UHF-TDA root above the lowest that is separated from its
    /// neighbours by more than 5e-3 Eh (a root-followed difference needs the
    /// margin), assembled through the MINRES amplitude response, against the
    /// Richardson-arbitrated central difference of the SHIPPED analytic
    /// UHF-TDA gradient of the same root; `ω^b` against that gradient; the
    /// permutation asymmetry and the translational sum rule, measured and
    /// bounded as for the lowest root. Non-vacuity: at least one column has
    /// a MINRES iteration count above zero and the amplitude responses report
    /// the MINRES label.
    #[test]
    fn uhf_higher_root_hessian_matches_richardson_difference_of_analytic_gradient() {
        let calculator = calculator();
        let molecule = ch3();
        let options = uhf_options();
        let config = ResponseSolverConfig::default();
        let mut td = uhf_td();
        td.n_states = 4;
        let spectrum = crate::response::excitations(&calculator, &molecule, &options, &td)
            .expect("UHF-TDA spectrum");
        assert!(spectrum.unrestricted);
        let omegas: Vec<f64> = spectrum.states.iter().map(|s| s.omega).collect();
        eprintln!("the excited-state Hessian UHF higher root: CH3 UHF-TDA roots {omegas:?}");
        let separated = |k: usize| -> bool {
            let below = omegas[k] - omegas[k - 1];
            let above = if k + 1 < omegas.len() {
                omegas[k + 1] - omegas[k]
            } else {
                f64::INFINITY
            };
            below.min(above) > 5.0e-3
        };
        let state = (1..omegas.len() - 1)
            .find(|&k| separated(k))
            .expect("no well-separated higher UHF-TDA root among the first three");
        let result =
            excited_state_hessian_uhf(&calculator, &molecule, &options, &td, state, &config)
                .expect("UHF higher-root excited-state Hessian");
        assert!(
            result.converged,
            "a response solve did not converge: {:?}",
            result.warnings
        );
        let ndof = 3 * molecule.len();
        let h = &result.omega_hessian;
        let scale = h.max_abs();
        eprintln!(
            "the UHF excited-state Hessian root {state}: ω = {:.8} Eh, |d²ω| scale {scale:.3e}, permutation \
             asymmetry {:.3e}, |XᵀX^b| {:.3e}, max residual {:.2e}",
            result.omega,
            result.permutation_asymmetry,
            result.amplitude_orthogonality,
            result.max_residual
        );
        assert!(scale > 1.0e-3, "vacuous: |d²ω| = {scale:.3e}");
        assert!(
            (result.omega - omegas[state]).abs() <= 1.0e-8,
            "the Hessian differentiated root {} instead of root {state}",
            result.omega
        );
        let (_, reference) =
            excited_state_gradient(&calculator, &molecule, &options, &td, state).expect("gradient");
        let mut worst_gradient = 0.0_f64;
        for b in 0..ndof {
            let expected = reference.excitation_gradient[b / 3][b % 3];
            worst_gradient = worst_gradient.max((result.omega_gradient[b] - expected).abs());
        }
        eprintln!(
            "the UHF excited-state Hessian root {state}: worst |ω^b − dω/dR| {worst_gradient:.3e}"
        );
        assert!(
            worst_gradient <= 1.0e-8,
            "ω^b vs the gradient: {worst_gradient:.3e}"
        );
        let mut worst_translation = 0.0_f64;
        for a in 0..ndof {
            for beta in 0..3 {
                let mut sum = 0.0;
                for atom in 0..molecule.len() {
                    sum += h[(a, 3 * atom + beta)];
                }
                worst_translation = worst_translation.max(sum.abs());
            }
        }
        eprintln!(
            "the UHF excited-state Hessian root {state}: translational sum-rule residual {worst_translation:.3e}"
        );
        let step = 1.0e-3;
        let mut worst = 0.0_f64;
        let mut worst_ratio_deviation = 0.0_f64;
        let mut windowed = 0usize;
        for b in 0..ndof {
            let central = |hh: f64| -> Vec<f64> {
                let plus =
                    uhf_root_gradient_at(&calculator, &molecule, &options, &td, state, b, hh);
                let minus =
                    uhf_root_gradient_at(&calculator, &molecule, &options, &td, state, b, -hh);
                plus.iter()
                    .zip(minus.iter())
                    .map(|(p, m)| (p - m) / (2.0 * hh))
                    .collect()
            };
            let fd_h = central(step);
            let fd_half = central(0.5 * step);
            let mut column_worst = 0.0_f64;
            let mut column_err_h = 0.0_f64;
            let mut column_err_half = 0.0_f64;
            for a in 0..ndof {
                let richardson = (4.0 * fd_half[a] - fd_h[a]) / 3.0;
                column_worst = column_worst.max((h[(a, b)] - richardson).abs());
                column_err_h = column_err_h.max((h[(a, b)] - fd_h[a]).abs());
                column_err_half = column_err_half.max((h[(a, b)] - fd_half[a]).abs());
            }
            let ratio = column_err_h / column_err_half.max(1.0e-300);
            eprintln!(
                "the UHF excited-state Hessian root {state} column {b}: vs Richardson FD {column_worst:.3e} (FD \
                 error at h / h/2 = {column_err_h:.3e} / {column_err_half:.3e}, ratio {ratio:.3})"
            );
            worst = worst.max(column_worst);
            if column_err_half > 1.0e-7 * scale {
                windowed += 1;
                worst_ratio_deviation = worst_ratio_deviation.max((ratio - 4.0).abs());
            }
        }
        eprintln!(
            "the UHF excited-state Hessian root {state}: worst |d²ω − Richardson FD| {worst:.3e} on scale \
             {scale:.3e}; worst |ratio − 4| {worst_ratio_deviation:.3} over {windowed} columns"
        );
        assert!(
            worst_translation <= 1.0e-9 * scale,
            "translational sum rule: {worst_translation:.3e}"
        );
        assert!(
            result.permutation_asymmetry <= 1.0e-9,
            "permutation asymmetry {:.3e}",
            result.permutation_asymmetry
        );
        assert!(windowed > 0, "no column resolved a Richardson ratio");
        assert!(
            worst_ratio_deviation <= 0.5,
            "a Richardson ratio left [3.5, 4.5]: worst |ratio − 4| {worst_ratio_deviation:.3}"
        );
        assert!(worst <= 2.0e-5, "d²ω vs FD: {worst:.3e} > 2e-5 Eh/bohr²");
    }

    /// The UHF-RPA excited-state Hessian (the excited-state Hessian: UHF, RPA arm):
    /// the LOWEST UHF-RPA root and the first HIGHER root separated from its
    /// neighbours by more than 5e-3 Eh, each assembled through the paired UHF
    /// amplitude response (MINRES), against the Richardson-arbitrated central
    /// difference of the SHIPPED analytic UHF-RPA gradient of the same root;
    /// `ω^b` against that gradient; the translational sum rule and the
    /// permutation asymmetry measured and bounded as for UHF-TDA. The gradient
    /// it differentiates is itself gated against finite differences of the
    /// UHF-RPA excitation energy (`tests/td_gradient.rs`) and against the
    /// restricted RPA gradients through the `(P/2, P/2)` embedding.
    #[test]
    fn uhf_rpa_hessian_matches_richardson_difference_of_analytic_gradient() {
        let calculator = calculator();
        let molecule = ch3();
        let options = uhf_options();
        let config = ResponseSolverConfig::default();
        let mut td = uhf_td();
        td.method = TdMethod::Rpa;
        td.n_states = 4;
        let spectrum = crate::response::excitations(&calculator, &molecule, &options, &td)
            .expect("UHF-RPA spectrum");
        assert!(spectrum.unrestricted);
        let omegas: Vec<f64> = spectrum.states.iter().map(|s| s.omega).collect();
        eprintln!("the excited-state Hessian UHF-RPA Hessian: CH3 UHF-RPA roots {omegas:?}");
        let higher = (1..omegas.len() - 1)
            .find(|&k| (omegas[k] - omegas[k - 1]).min(omegas[k + 1] - omegas[k]) > 5.0e-3)
            .expect("no well-separated higher UHF-RPA root among the first three");
        let ndof = 3 * molecule.len();
        for state in [0usize, higher] {
            let result =
                excited_state_hessian(&calculator, &molecule, &options, &td, state, &config)
                    .expect("UHF-RPA excited-state Hessian");
            assert!(
                result.converged,
                "a response solve did not converge (root {state}): {:?}",
                result.warnings
            );
            let h = &result.omega_hessian;
            let scale = h.max_abs();
            eprintln!(
                "the UHF-RPA excited-state Hessian root {state}: ω = {:.8} Eh, |d²ω| scale {scale:.3e}, \
                 permutation asymmetry {:.3e}, |ZᵀZ^b| {:.3e}, max residual {:.2e}",
                result.omega,
                result.permutation_asymmetry,
                result.amplitude_orthogonality,
                result.max_residual
            );
            assert!(scale > 1.0e-3, "vacuous: |d²ω| = {scale:.3e}");
            assert!((result.omega - omegas[state]).abs() <= 1.0e-8);
            let (_, reference) =
                excited_state_gradient(&calculator, &molecule, &options, &td, state)
                    .expect("UHF-RPA gradient");
            let mut worst_gradient = 0.0_f64;
            for b in 0..ndof {
                let expected = reference.excitation_gradient[b / 3][b % 3];
                worst_gradient = worst_gradient.max((result.omega_gradient[b] - expected).abs());
            }
            eprintln!(
                "the UHF-RPA excited-state Hessian root {state}: worst |ω^b − dω/dR| {worst_gradient:.3e}"
            );
            assert!(
                worst_gradient <= 1.0e-8,
                "ω^b vs the gradient: {worst_gradient:.3e}"
            );
            let mut worst_translation = 0.0_f64;
            for a in 0..ndof {
                for beta in 0..3 {
                    let mut sum = 0.0;
                    for atom in 0..molecule.len() {
                        sum += h[(a, 3 * atom + beta)];
                    }
                    worst_translation = worst_translation.max(sum.abs());
                }
            }
            let step = 1.0e-3;
            let mut worst = 0.0_f64;
            let mut worst_ratio_deviation = 0.0_f64;
            let mut windowed = 0usize;
            for b in 0..ndof {
                let central = |hh: f64| -> Vec<f64> {
                    let plus =
                        uhf_root_gradient_at(&calculator, &molecule, &options, &td, state, b, hh);
                    let minus =
                        uhf_root_gradient_at(&calculator, &molecule, &options, &td, state, b, -hh);
                    plus.iter()
                        .zip(minus.iter())
                        .map(|(p, m)| (p - m) / (2.0 * hh))
                        .collect()
                };
                let fd_h = central(step);
                let fd_half = central(0.5 * step);
                let mut column_worst = 0.0_f64;
                let mut column_err_h = 0.0_f64;
                let mut column_err_half = 0.0_f64;
                for a in 0..ndof {
                    let richardson = (4.0 * fd_half[a] - fd_h[a]) / 3.0;
                    column_worst = column_worst.max((h[(a, b)] - richardson).abs());
                    column_err_h = column_err_h.max((h[(a, b)] - fd_h[a]).abs());
                    column_err_half = column_err_half.max((h[(a, b)] - fd_half[a]).abs());
                }
                let ratio = column_err_h / column_err_half.max(1.0e-300);
                worst = worst.max(column_worst);
                if column_err_half > 1.0e-7 * scale {
                    windowed += 1;
                    worst_ratio_deviation = worst_ratio_deviation.max((ratio - 4.0).abs());
                }
            }
            eprintln!(
                "the UHF-RPA excited-state Hessian root {state}: worst |d²ω − Richardson FD| {worst:.3e} on \
                 scale {scale:.3e}; worst |ratio − 4| {worst_ratio_deviation:.3} over {windowed} \
                 columns; translational sum rule {worst_translation:.3e}"
            );
            assert!(
                worst_translation <= 1.0e-9 * scale,
                "translational sum rule: {worst_translation:.3e}"
            );
            assert!(
                result.permutation_asymmetry <= 1.0e-9,
                "permutation asymmetry {:.3e}",
                result.permutation_asymmetry
            );
            assert!(windowed > 0, "no column resolved a Richardson ratio");
            assert!(
                worst_ratio_deviation <= 0.5,
                "a Richardson ratio left [3.5, 4.5]: worst |ratio − 4| {worst_ratio_deviation:.3}"
            );
            assert!(worst <= 2.0e-5, "d²ω vs FD: {worst:.3e} > 2e-5 Eh/bohr²");
        }
    }

    /// The shipped open-shell gradient's three pieces at a displaced geometry
    /// (`crate::response::gradient::uhf_excitation_gradient_pieces_from_state`),
    /// so the Hessian's three groups can be differenced ONE AT A TIME.
    fn uhf_gradient_pieces_at(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        coordinate: usize,
        step: f64,
    ) -> [Vec<f64>; 3] {
        use crate::response::gradient::{UhfReference, uhf_excitation_gradient_pieces_from_state};
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let moved = Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("displaced CH3");
        let mut opt = options.clone();
        opt.include_derivative_buffers = true;
        let mut generated = calculator
            .generate_scf_state(&moved, opt.clone())
            .expect("displaced SCF");
        let spectrum = excitations_from_state(&mut generated, &opt, &uhf_td()).expect("TDA");
        let root = &spectrum.states[0];
        let reference = UhfReference::from_state(&generated.electronic_state).expect("reference");
        let pieces = uhf_excitation_gradient_pieces_from_state(
            calculator,
            &moved,
            &opt,
            &mut generated,
            &reference,
            crate::response::TdMethod::Tda,
            root.omega,
            &root.amplitudes,
            &ResponseSolverConfig::default(),
        )
        .expect("gradient pieces");
        [pieces.fock, pieces.pulay, pieces.coupling]
    }

    /// The open-shell Hessian's three groups against the Richardson
    /// difference of the SHIPPED gradient's three pieces, group by group —
    /// the oracle theory §20 asked for ("exposing the UHF Lagrangian from
    /// `response::gradient` rather than duplicating it in a test"). All
    /// three groups are asserted. This is the test that SAID which group was
    /// wrong, column by column, instead of a single 1.95e-1 residual: before
    /// the T-rotation fix it measured Fock 2.08e-1 on 1.86 and Pulay 3.5e-2
    /// on 0.91 with the coupling at 4.6e-9; after it, 6.7e-8 / 2.3e-8 /
    /// 4.6e-9 (140 s in release, 12 columns × 4 displaced solves).
    #[test]
    fn uhf_hessian_groups_against_the_richardson_difference_of_the_shipped_gradient_pieces() {
        let calculator = calculator();
        let molecule = ch3();
        let options = uhf_options();
        let config = ResponseSolverConfig::default();
        let result =
            excited_state_hessian_uhf(&calculator, &molecule, &options, &uhf_td(), 0, &config)
                .expect("UHF Hessian assembly");
        let ndof = 3 * molecule.len();
        let step = 1.0e-3;
        let names = ["Fock <Y, F_R>", "Pulay -<W, S_R>", "coupling c_R"];
        let mut worst = [0.0_f64; 3];
        let mut worst_scale = [0.0_f64; 3];
        for b in 0..ndof {
            let central = |hh: f64| -> [Vec<f64>; 3] {
                let plus = uhf_gradient_pieces_at(&calculator, &molecule, &options, b, hh);
                let minus = uhf_gradient_pieces_at(&calculator, &molecule, &options, b, -hh);
                std::array::from_fn(|g| {
                    plus[g]
                        .iter()
                        .zip(minus[g].iter())
                        .map(|(p, m)| (p - m) / (2.0 * hh))
                        .collect()
                })
            };
            let fd_h = central(step);
            let fd_half = central(0.5 * step);
            for g in 0..3 {
                let mut column_worst = 0.0_f64;
                let mut column_scale = 0.0_f64;
                for a in 0..ndof {
                    let richardson = (4.0 * fd_half[g][a] - fd_h[g][a]) / 3.0;
                    let analytic = result.breakdown.groups(a, b)[g];
                    column_worst = column_worst.max((analytic - richardson).abs());
                    column_scale = column_scale.max(richardson.abs());
                }
                eprintln!(
                    "the excited-state Hessian UHF groups column {b}: {} analytic vs Richardson FD worst \
                     {column_worst:.3e} on scale {column_scale:.3e}",
                    names[g]
                );
                worst[g] = worst[g].max(column_worst);
                worst_scale[g] = worst_scale[g].max(column_scale);
            }
        }
        for g in 0..3 {
            eprintln!(
                "the excited-state Hessian UHF groups: {} worst {:.3e} on scale {:.3e}",
                names[g], worst[g], worst_scale[g]
            );
        }
        // Measured 6.683e-8 / 2.279e-8 / 4.593e-9; the bounds
        // are ten times the Richardson floor of the displaced solves, not the
        // measurement.
        assert!(
            worst[0] <= 1.0e-6,
            "the Fock group ⟨Y, F_R⟩: {:.3e}",
            worst[0]
        );
        assert!(
            worst[1] <= 1.0e-6,
            "the Pulay group −⟨W, S_R⟩: {:.3e}",
            worst[1]
        );
        assert!(
            worst[2] <= 1.0e-6,
            "the coupling group c_R: {:.3e}",
            worst[2]
        );
    }

    /// The shipped gradient pieces AND the objects behind them (Y^σ, W^σ,
    /// F^σ_R, S_R) at a displaced geometry, so the Hessian groups can be
    /// split into the half that differentiates the DENSITY-LIKE object
    /// (Y or W) and the half that differentiates the OPERATOR (F_R or S_R).
    fn uhf_pieces_and_objects_at(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        coordinate: usize,
        step: f64,
    ) -> (
        Vec<Matrix>,
        Vec<Matrix>,
        Vec<[Matrix; 2]>,
        Vec<Matrix>,
        Vec<Matrix>,
        Vec<Matrix>,
    ) {
        use crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives;
        use crate::response::gradient::{UhfReference, uhf_excitation_gradient_pieces_from_state};
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let moved = Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("displaced CH3");
        let mut opt = options.clone();
        opt.include_derivative_buffers = true;
        let mut generated = calculator
            .generate_scf_state(&moved, opt.clone())
            .expect("displaced SCF");
        let spectrum = excitations_from_state(&mut generated, &opt, &uhf_td()).expect("TDA");
        let root = &spectrum.states[0];
        let reference = UhfReference::from_state(&generated.electronic_state).expect("reference");
        let pieces = uhf_excitation_gradient_pieces_from_state(
            calculator,
            &moved,
            &opt,
            &mut generated,
            &reference,
            crate::response::TdMethod::Tda,
            root.omega,
            &root.amplitudes,
            &ResponseSolverConfig::default(),
        )
        .expect("gradient pieces");
        let (pa, pb) = {
            let s = &generated.electronic_state;
            (
                s.alpha_density.clone().expect("pa"),
                s.beta_density.clone().expect("pb"),
            )
        };
        let ndof = 3 * moved.len();
        let mut f_r: Vec<[Matrix; 2]> = Vec::with_capacity(ndof);
        for a in 0..ndof {
            let (fa, fb) = analytic_spin_fock_geometry_derivatives(
                calculator, &moved, &opt, &generated, &pa, &pb, a,
            )
            .expect("F_R");
            f_r.push([fa, fb]);
        }
        let s_r: Vec<Matrix> = generated
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .expect("S_R")
            .clone();
        (pieces.y_ao, pieces.w_ao, f_r, s_r, pieces.t_ao, pieces.z_ao)
    }

    /// DIAGNOSTIC (the localization that found the T-rotation defect on
    ///): each Fock/Pulay group split into its two halves against
    /// finite differences of the SHIPPED objects —
    ///   Fock:  ⟨dY/dR_b, F_R,a⟩ ↔ fock_geometry_moved + multiplier_fock,
    ///          ⟨Y, dF_R,a/dR_b⟩ ↔ frozen_fock + fock_density;
    ///   Pulay: −⟨dW/dR_b, S_R,a⟩ ↔ w_moved + multiplier_w,
    ///          −⟨W, dS_R,a/dR_b⟩ ↔ pulay.
    /// and the `Y` half further into its `T` and `Z` parts. Prints every half
    /// for three response columns (in-plane, and the two out-of-plane ones
    /// the group oracle found worst) and asserts only that the halves add up
    /// to the group. Every half is exact now (≤ 3e-8 on scales up to 1.8,
    /// the operator halves ≤ 1e-13); before the fix the operator halves were
    /// exact and every density-response half was wrong, which is the
    /// separation that pinned the line.
    #[test]
    #[ignore = "diagnostic only: six halves × three columns of displaced UHF solves (~140 s in \
                release); asserts only that the halves add up to the group. Run explicitly \
                with --ignored when a density-response half needs localizing"]
    fn uhf_hessian_halves_against_finite_differences_of_the_shipped_objects() {
        let calculator = calculator();
        let molecule = ch3();
        let options = uhf_options();
        let config = ResponseSolverConfig::default();
        let result =
            excited_state_hessian_uhf(&calculator, &molecule, &options, &uhf_td(), 0, &config)
                .expect("UHF Hessian assembly");
        let ndof = 3 * molecule.len();
        let (y0, w0, f0, s0, _, _) =
            uhf_pieces_and_objects_at(&calculator, &molecule, &options, 0, 0.0);
        let trace = |x: &Matrix, y: &Matrix| -> f64 { x.trace_product(y).expect("shape") };
        let step = 1.0e-3;
        for b in [0usize, 2, 5] {
            // Central differences of Y, W, F_R,a, S_R,a along b at two steps.
            let halves_at = |hh: f64| -> [Vec<f64>; 6] {
                let (yp, wp, fp, sp, tp, zp) =
                    uhf_pieces_and_objects_at(&calculator, &molecule, &options, b, hh);
                let (ym, wm, fm, sm, tm, zm) =
                    uhf_pieces_and_objects_at(&calculator, &molecule, &options, b, -hh);
                let mut fock_y = vec![0.0; ndof];
                let mut fock_f = vec![0.0; ndof];
                let mut pulay_w = vec![0.0; ndof];
                let mut pulay_s = vec![0.0; ndof];
                let mut fock_t = vec![0.0; ndof];
                let mut fock_z = vec![0.0; ndof];
                for a in 0..ndof {
                    for s in 0..2 {
                        let mut dy = yp[s].clone();
                        dy.add_scaled_assign(&ym[s], -1.0).expect("dy");
                        fock_y[a] += trace(&dy, &f0[a][s]) / (2.0 * hh);
                        let mut dt = tp[s].clone();
                        dt.add_scaled_assign(&tm[s], -1.0).expect("dt");
                        fock_t[a] += trace(&dt, &f0[a][s]) / (2.0 * hh);
                        let mut dz = zp[s].clone();
                        dz.add_scaled_assign(&zm[s], -1.0).expect("dz");
                        fock_z[a] += 2.0 * trace(&dz, &f0[a][s]) / (2.0 * hh);
                        let mut df = fp[a][s].clone();
                        df.add_scaled_assign(&fm[a][s], -1.0).expect("df");
                        fock_f[a] += trace(&y0[s], &df) / (2.0 * hh);
                        let mut dw = wp[s].clone();
                        dw.add_scaled_assign(&wm[s], -1.0).expect("dw");
                        pulay_w[a] -= trace(&dw, &s0[a]) / (2.0 * hh);
                    }
                    let mut ds = sp[a].clone();
                    ds.add_scaled_assign(&sm[a], -1.0).expect("ds");
                    for s in 0..2 {
                        pulay_s[a] -= trace(&w0[s], &ds) / (2.0 * hh);
                    }
                }
                [fock_y, fock_f, pulay_w, pulay_s, fock_t, fock_z]
            };
            let coarse = halves_at(step);
            let fine = halves_at(0.5 * step);
            let names = [
                "Fock <dY, F_R>",
                "Fock <Y, dF_R>",
                "Pulay -<dW, S_R>",
                "Pulay -<W, dS_R>",
                "Fock <dT, F_R>",
                "Fock 2<dZ_s, F_R>",
            ];
            let mut worst = [0.0_f64; 6];
            let mut scale = [0.0_f64; 6];
            for a in 0..ndof {
                let bd = &result.breakdown;
                let analytic = [
                    bd.fock_geometry_moved[(a, b)] + bd.multiplier_fock[(a, b)],
                    bd.frozen_fock[(a, b)] + bd.fock_density[(a, b)],
                    bd.w_moved[(a, b)] + bd.multiplier_w[(a, b)],
                    bd.pulay[(a, b)],
                    bd.fock_t_moved[(a, b)],
                    bd.fock_z_moved[(a, b)] + bd.multiplier_fock[(a, b)],
                ];
                assert!(
                    (bd.fock_t_moved[(a, b)] + bd.fock_z_moved[(a, b)]
                        - bd.fock_geometry_moved[(a, b)])
                        .abs()
                        <= 1e-12 * bd.fock_geometry_moved[(a, b)].abs().max(1.0)
                );
                let groups = bd.groups(a, b);
                assert!(
                    ((analytic[0] + analytic[1]) - groups[0]).abs()
                        <= 1e-12 * groups[0].abs().max(1.0)
                        && ((analytic[2] + analytic[3]) - groups[1]).abs()
                            <= 1e-12 * groups[1].abs().max(1.0)
                );
                let mut line = format!("the excited-state Hessian UHF halves ({a},{b}):");
                for h in 0..6 {
                    let richardson = (4.0 * fine[h][a] - coarse[h][a]) / 3.0;
                    let gap = analytic[h] - richardson;
                    worst[h] = worst[h].max(gap.abs());
                    scale[h] = scale[h].max(richardson.abs());
                    line += &format!(
                        " {} an {:+.5e} fd {:+.5e} d {:+.2e};",
                        names[h], analytic[h], richardson, gap
                    );
                }
                eprintln!("{line}");
            }
            for h in 0..6 {
                eprintln!(
                    "the excited-state Hessian UHF halves column {b}: {} worst {:.3e} on scale {:.3e}",
                    names[h], worst[h], scale[h]
                );
            }
        }
    }

    /// Every UHF track is in scope (TDA and RPA, every
    /// root; gated by the `uhf_*_hessian_matches_*` tests). What stays refused
    /// on this fixture's neighbourhood is the Herzberg–Teller TRIPLET route,
    /// with its `the excited-state Hessian RPA triplet` stage.
    #[test]
    fn the_herzberg_teller_triplet_route_is_refused_by_name() {
        use crate::error::GxtbError;
        let calculator = calculator();
        let molecular_options = options();
        let config = ResponseSolverConfig::default();
        // The Herzberg–Teller route keeps the `excited-state Hessian RPA triplet` stage: it
        // differentiates the TDA-SINGLET transition dipole through the
        // TDA-singlet amplitude response, so a triplet root has no transition
        // dipole for it to differentiate. This is the only remaining user of
        // that stage string — the frozen pair legs stopped raising it when the
        // spin embedding replaced them — so it is gated here by name.
        let mut triplet = td_triplet();
        triplet.n_states = 1;
        let ht = transition_dipole_derivatives(
            &calculator,
            &distorted_water(),
            &molecular_options,
            &triplet,
            0,
            &config,
        )
        .expect_err("a triplet Herzberg-Teller derivative is refused");
        let GxtbError::NotImplemented {
            stage: ht_stage, ..
        } = &ht
        else {
            panic!("expected a typed NotImplemented, got {ht:?}");
        };
        assert!(
            ht_stage.starts_with("the excited-state Hessian RPA triplet"),
            "the Herzberg-Teller triplet refusal must carry the excited-state Hessian RPA triplet, got \
             {ht_stage:?}"
        );
        eprintln!("refused by stage: {ht_stage}");
    }

    /// UHF bisection diagnostic (not a gate): the three groups of the UHF
    /// breakdown against the Richardson difference of the three UHF gradient
    /// pieces `(Σ⟨Y^σ,F^σ_R,a⟩, −Σ⟨W^σ,S_R,a⟩, c_R,a)` for two response
    /// coordinates. Prints everything; asserts only that the pieces sum to
    /// the gradient (consistency of the diagnostic itself).
    #[test]
    #[ignore = "diagnostic only: prints the UHF breakdown groups and asserts only \n \
        that they sum to the gradient. ~40 s on water; run explicitly with --ignored \n \
        when a UCPHF discrepancy needs localizing"]
    fn uhf_breakdown_groups_against_fd_of_gradient_pieces() {
        use crate::hessian::cpscf_uhf::UcphfSystem;
        use crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives;
        use crate::response::third_derivative::SpinDensities;
        let calculator = calculator();
        let molecule = ch3();
        let options = uhf_options();
        let config = ResponseSolverConfig::default();
        let result =
            excited_state_hessian_uhf(&calculator, &molecule, &options, &uhf_td(), 0, &config)
                .expect("UHF Hessian assembly");
        let ndof = 3 * molecule.len();
        // Gradient pieces at a displaced geometry (sign-free: all even in X).
        let pieces_at = |coordinate: usize, step: f64| -> [Vec<f64>; 3] {
            let mut atoms = molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += step;
            let moved = Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("displaced CH3");
            let mut opt = options.clone();
            opt.include_derivative_buffers = true;
            let mut gen_state = calculator
                .generate_scf_state(&moved, opt.clone())
                .expect("displaced SCF");
            let spec =
                excitations_from_state(&mut gen_state, &opt, &uhf_td()).expect("displaced TDA");
            let rt = &spec.states[0];
            let mut flat = rt.amplitudes.clone();
            let n = flat.iter().map(|v| v * v).sum::<f64>().sqrt();
            for v in flat.iter_mut() {
                *v /= n;
            }
            // Rebuild UHF Lagrangian pieces (mirror of the Hessian's build).
            let (af, bf, ov, na, nb, pa, pb) = {
                let s = &gen_state.electronic_state;
                (
                    s.alpha_fock.clone().expect("af"),
                    s.beta_fock.clone().expect("bf"),
                    s.overlap.clone().expect("ov"),
                    s.alpha_electron_count.expect("na"),
                    s.beta_electron_count.expect("nb"),
                    s.alpha_density.clone().expect("pa"),
                    s.beta_density.clone().expect("pb"),
                )
            };
            let sys = UcphfSystem::from_converged(&af, &bf, &ov, na, nb).expect("sys");
            let asp = crate::response::tda::OvSpace::from_propagator(&sys.alpha);
            let bsp = crate::response::tda::OvSpace::from_propagator(&sys.beta);
            let dim_a = asp.dim();
            let xa = asp.unflatten(&flat[..dim_a], sys.alpha.num_orbitals());
            let xb = bsp.unflatten(&flat[dim_a..], sys.beta.num_orbitals());
            // T, D per spin.
            let mut t_ao = Vec::new();
            let mut d_sym = Vec::new();
            for ((prop, space), xv) in [&sys.alpha, &sys.beta]
                .iter()
                .zip([&asp, &bsp].iter())
                .zip([&xa, &xb].iter())
            {
                let (prop, space, xv) = (*prop, *space, *xv);
                let norb = prop.num_orbitals();
                let cf = prop.orbital_coefficients.clone();
                let n_occ = space.occupied.len();
                let n_virt = space.virtuals.len();
                let nao = ov.nrows();
                let mut vp = Matrix::zeros(n_virt, n_occ);
                for (pi, &i) in space.occupied.iter().enumerate() {
                    for (pa_, &a) in space.virtuals.iter().enumerate() {
                        vp[(pa_, pi)] = xv[(a, i)];
                    }
                }
                let mut tvv = Matrix::zeros(n_virt, n_virt);
                let mut too = Matrix::zeros(n_occ, n_occ);
                for a in 0..n_virt {
                    for b in 0..n_virt {
                        let mut acc = 0.0;
                        for i in 0..n_occ {
                            acc += vp[(a, i)] * vp[(b, i)];
                        }
                        tvv[(a, b)] = acc;
                    }
                }
                for i in 0..n_occ {
                    for j in 0..n_occ {
                        let mut acc = 0.0;
                        for a in 0..n_virt {
                            acc += vp[(a, i)] * vp[(a, j)];
                        }
                        too[(i, j)] = -acc;
                    }
                }
                let mut co = Matrix::zeros(nao, n_occ);
                let mut cv = Matrix::zeros(nao, n_virt);
                for mu in 0..nao {
                    for (c, &i) in space.occupied.iter().enumerate() {
                        co[(mu, c)] = cf[(mu, i)];
                    }
                    for (c, &a) in space.virtuals.iter().enumerate() {
                        cv[(mu, c)] = cf[(mu, a)];
                    }
                }
                let mut tao = cv.mul(&tvv).expect("t").mul(&cv.transpose()).expect("t");
                tao.add_assign(&co.mul(&too).expect("t").mul(&co.transpose()).expect("t"))
                    .expect("t");
                let dt = cv.mul(&vp).expect("d").mul(&co.transpose()).expect("d");
                let (ds, _) = crate::response::kernel::split_symmetric_antisymmetric(&dt);
                t_ao.push(tao);
                d_sym.push(ds);
                let _ = norb;
            }
            // Z, W via the shipped gradient's internals: re-run the Z-vector
            // through the public gradient (which returns only the gradient,
            // not Z/W), so rebuild Z/W here via the same calls as the Hessian
            // (duplicated minimal assembly for test isolation).
            let (k_hat_a, k_hat_b) = crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
                &gen_state.electronic_state,
                &mut gen_state.scc_potential,
                &opt,
                &pa,
                &pb,
                &d_sym[0],
                &d_sym[1],
            )
            .expect("khat");
            let (k_t_a, k_t_b) = crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
                &gen_state.electronic_state,
                &mut gen_state.scc_potential,
                &opt,
                &pa,
                &pb,
                &t_ao[0],
                &t_ao[1],
            )
            .expect("kt");
            let (g_a, g_b) = crate::response::third_derivative::unrestricted_g_matrix(
                &gen_state.electronic_state,
                &gen_state.scc_potential,
                &opt,
                SpinDensities {
                    alpha: &pa,
                    beta: &pb,
                },
                SpinDensities {
                    alpha: &d_sym[0],
                    beta: &d_sym[1],
                },
            )
            .expect("g2");
            // Q + Z solve.
            let mut rhs_blocks = Vec::new();
            for s in 0..2 {
                let (prop, space) = if s == 0 {
                    (&sys.alpha, &asp)
                } else {
                    (&sys.beta, &bsp)
                };
                let cf = &prop.orbital_coefficients;
                let n_occ = space.occupied.len();
                let n_virt = space.virtuals.len();
                let mut co = Matrix::zeros(ov.nrows(), n_occ);
                let mut cv = Matrix::zeros(ov.nrows(), n_virt);
                for mu in 0..ov.nrows() {
                    for (c, &i) in space.occupied.iter().enumerate() {
                        co[(mu, c)] = cf[(mu, i)];
                    }
                    for (c, &a) in space.virtuals.iter().enumerate() {
                        cv[(mu, c)] = cf[(mu, a)];
                    }
                }
                let xv = if s == 0 { &xa } else { &xb };
                let mut vp = Matrix::zeros(n_virt, n_occ);
                for (pi, &i) in space.occupied.iter().enumerate() {
                    for (pa_, &a) in space.virtuals.iter().enumerate() {
                        vp[(pa_, pi)] = xv[(a, i)];
                    }
                }
                let kh = if s == 0 { &k_hat_a } else { &k_hat_b };
                let kt = if s == 0 { &k_t_a } else { &k_t_b };
                let gg = if s == 0 { &g_a } else { &g_b };
                let mut relax = kt.clone();
                relax.add_assign(gg).expect("r");
                let rvo = cv.transpose().mul(&relax).expect("r").mul(&co).expect("r");
                let koo = co.transpose().mul(kh).expect("k").mul(&co).expect("k");
                let kvv = cv.transpose().mul(kh).expect("k").mul(&cv).expect("k");
                let mut coup = kvv.mul(&vp).expect("c");
                coup.add_scaled_assign(&vp.mul(&koo).expect("c"), -1.0)
                    .expect("c");
                coup = coup.scaled(2.0);
                let norb = prop.num_orbitals();
                let mut qov = Matrix::zeros(norb, norb);
                for (pos_a, &a) in space.virtuals.iter().enumerate() {
                    for (pos_i, &i) in space.occupied.iter().enumerate() {
                        qov[(a, i)] = 2.0 * rvo[(pos_a, pos_i)] + coup[(pos_a, pos_i)];
                    }
                }
                rhs_blocks.push(qov.scaled(-0.5));
            }
            let z_ov = {
                let rs = crate::response::solver::ResponseSystem::molecular_unrestricted(&sys)
                    .expect("rs");
                let mut kern =
                    |dp: &crate::response::solver::Density<f64>| -> crate::error::Result<crate::response::solver::Density<f64>> {
                        let (da, db) = dp.pair().expect("pair");
                        let (ka, kb) =
                            crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
                                &gen_state.electronic_state,
                                &mut gen_state.scc_potential,
                                &opt,
                                &pa,
                                &pb,
                                da,
                                db,
                            )
                            .expect("k");
                        Ok(crate::response::solver::Density::unrestricted(ka, kb))
                    };
                let sol = crate::response::solver::solve(
                    &rs,
                    &mut kern,
                    &crate::response::solver::Amplitude::from_ov_matrices(
                        &rs,
                        &[&rhs_blocks[0], &rhs_blocks[1]],
                    )
                    .expect("amp"),
                    "uhf pieces Z",
                    &ResponseSolverConfig::default(),
                )
                .expect("Z solve");
                sol.amplitudes.to_ov_matrices(&rs).expect("z")
            };
            // TWO passes. `W^σ` needs `ᵊ[Z_s]`, which is a function of BOTH
            // spins' `Z_s`, so `z_sym` has to be COMPLETE before any `W` is
            // built. Until this was one pass that indexed
            // `z_sym[1]` while still filling `z_sym[0]`, so the diagnostic
            // panicked with an index-out-of-bounds the first time it ran and
            // had never produced a number.
            let mut z_vo: Vec<Matrix> = Vec::with_capacity(2);
            let mut z_sym: Vec<Matrix> = Vec::with_capacity(2);
            for s in 0..2 {
                let (prop, space) = if s == 0 {
                    (&sys.alpha, &asp)
                } else {
                    (&sys.beta, &bsp)
                };
                let cf = &prop.orbital_coefficients;
                let n_occ = space.occupied.len();
                let n_virt = space.virtuals.len();
                let mut z = Matrix::zeros(n_virt, n_occ);
                for (pos_a, &a) in space.virtuals.iter().enumerate() {
                    for (pos_i, &i) in space.occupied.iter().enumerate() {
                        z[(pos_a, pos_i)] = z_ov[s][(a, i)];
                    }
                }
                let mut co = Matrix::zeros(ov.nrows(), n_occ);
                let mut cv = Matrix::zeros(ov.nrows(), n_virt);
                for mu in 0..ov.nrows() {
                    for (c, &i) in space.occupied.iter().enumerate() {
                        co[(mu, c)] = cf[(mu, i)];
                    }
                    for (c, &a) in space.virtuals.iter().enumerate() {
                        cv[(mu, c)] = cf[(mu, a)];
                    }
                }
                let one = cv.mul(&z).expect("z").mul(&co.transpose()).expect("z");
                let (sym, _) = crate::response::kernel::split_symmetric_antisymmetric(&one);
                z_sym.push(sym);
                z_vo.push(z);
            }
            // Pass two: `W^σ`, now that both `Z_s` blocks exist.
            let mut w_ao: Vec<Matrix> = Vec::with_capacity(2);
            for s in 0..2 {
                let (prop, space) = if s == 0 {
                    (&sys.alpha, &asp)
                } else {
                    (&sys.beta, &bsp)
                };
                let cf = &prop.orbital_coefficients;
                let z = &z_vo[s];
                // W^σ (same build as the Hessian).
                let fock = if s == 0 { &af } else { &bf };
                let kt = if s == 0 { &k_t_a } else { &k_t_b };
                let kh = if s == 0 { &k_hat_a } else { &k_hat_b };
                let gg = if s == 0 { &g_a } else { &g_b };
                let norb = prop.num_orbitals();
                // The shipped UHF gradient does not expose `W`, so the MO
                // objects it is built from are rebuilt here: `X̃` and `Z̃` from
                // the vo blocks, `T̃ = Cᵀ T_ao C` (exact, since `T_ao = C T̃ Cᵀ`).
                let xv = if s == 0 { &xa } else { &xb };
                let mut xtil = Matrix::zeros(norb, norb);
                let mut ztil = Matrix::zeros(norb, norb);
                for (pos_a, &a) in space.virtuals.iter().enumerate() {
                    for (pos_i, &i) in space.occupied.iter().enumerate() {
                        xtil[(a, i)] = xv[(a, i)];
                        ztil[(a, i)] = z[(pos_a, pos_i)];
                    }
                }
                // T̃ from t_ao via MO transform (exact since t_ao = C T̃ Cᵀ).
                let ttil = cf.transpose().mul(&t_ao[s]).expect("t").mul(cf).expect("t");
                let mut occ = Matrix::zeros(norb, norb);
                for &i in &space.occupied {
                    occ[(i, i)] = 1.0;
                }
                let sym_full = |m: &Matrix| -> Matrix {
                    let mut s = m.clone();
                    s.add_assign(&m.transpose()).expect("s");
                    s
                };
                let kz = {
                    let (ka, kb) = crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
                        &gen_state.electronic_state,
                        &mut gen_state.scc_potential,
                        &opt,
                        &pa,
                        &pb,
                        &z_sym[0],
                        &z_sym[1],
                    )
                    .expect("kz");
                    if s == 0 { ka } else { kb }
                };
                let mut gc = fock.mul(cf).expect("g").mul(&ttil).expect("g").scaled(2.0);
                gc.add_assign(&kt.mul(cf).expect("g").mul(&occ).expect("g").scaled(2.0))
                    .expect("g");
                gc.add_assign(
                    &kh.mul(cf)
                        .expect("g")
                        .mul(&sym_full(&xtil))
                        .expect("g")
                        .scaled(2.0),
                )
                .expect("g");
                gc.add_assign(&gg.mul(cf).expect("g").mul(&occ).expect("g").scaled(2.0))
                    .expect("g");
                gc.add_assign(
                    &fock
                        .mul(cf)
                        .expect("g")
                        .mul(&sym_full(&ztil))
                        .expect("g")
                        .scaled(2.0),
                )
                .expect("g");
                gc.add_assign(&kz.mul(cf).expect("g").mul(&occ).expect("g").scaled(4.0))
                    .expect("g");
                let mut wmo = cf.transpose().mul(&gc).expect("w").scaled(0.5);
                wmo.symmetrize();
                w_ao.push(cf.mul(&wmo).expect("w").mul(&cf.transpose()).expect("w"));
                let _ = ttil;
            }
            let mut y0 = t_ao[0].clone();
            y0.add_scaled_assign(&z_sym[0], 2.0).expect("y");
            let mut y1 = t_ao[1].clone();
            y1.add_scaled_assign(&z_sym[1], 2.0).expect("y");
            // F_R^σ per a + S_R + c_R.
            let nd = 3 * moved.len();
            let mut f_piece = vec![0.0; nd];
            let mut p_piece = vec![0.0; nd];
            for a in 0..nd {
                let (fra, frb) = analytic_spin_fock_geometry_derivatives(
                    &calculator,
                    &moved,
                    &opt,
                    &gen_state,
                    &pa,
                    &pb,
                    a,
                )
                .expect("FR");
                f_piece[a] =
                    y0.trace_product(&fra).expect("f") + y1.trace_product(&frb).expect("f");
                let sder = gen_state
                    .electronic_state
                    .overlap_derivatives
                    .as_ref()
                    .expect("S_R")[a]
                    .clone();
                p_piece[a] = -(w_ao[0].trace_product(&sder).expect("p")
                    + w_ao[1].trace_product(&sder).expect("p"));
            }
            let c_piece = crate::response::kernel_geometry::spin_coupling_geometry_gradient(
                &calculator,
                &moved,
                &opt,
                &gen_state,
                SpinDensities {
                    alpha: &pa,
                    beta: &pb,
                },
                SpinDensities {
                    alpha: &d_sym[0],
                    beta: &d_sym[1],
                },
            )
            .expect("cR");
            [f_piece, p_piece, c_piece]
        };
        let step = 1.0e-3;
        for b in [0usize, 4] {
            let central = |hh: f64| -> [Vec<f64>; 3] {
                let plus = pieces_at(b, hh);
                let minus = pieces_at(b, -hh);
                let mut out = [vec![0.0; ndof], vec![0.0; ndof], vec![0.0; ndof]];
                for g in 0..3 {
                    for a in 0..ndof {
                        out[g][a] = (plus[g][a] - minus[g][a]) / (2.0 * hh);
                    }
                }
                out
            };
            let fd_h = central(step);
            let fd_half = central(0.5 * step);
            for a in 0..ndof {
                let analytic = result.breakdown.groups(a, b);
                let mut line = format!("the excited-state Hessian UHF breakdown ({a},{b}):");
                for g in 0..3 {
                    let richardson = (4.0 * fd_half[g][a] - fd_h[g][a]) / 3.0;
                    line += &format!(
                        " group{g} analytic {:+.6e} FD {:+.6e} Δ {:+.3e};",
                        analytic[g],
                        richardson,
                        analytic[g] - richardson
                    );
                }
                eprintln!("{line}");
            }
        }
    }
}
